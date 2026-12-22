/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * based in part on asahi driver which is:
 * Copyright 2022 Alyssa Rosenzweig
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

/**
 * \file pco_ra.c
 *
 * \brief PCO register allocator.
 */

#include "hwdef/rogue_hw_utils.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/register_allocate.h"
#include "util/sparse_array.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/** Live range of an SSA variable. */
struct live_range {
   unsigned start;
   unsigned end;
};

static int
compare_range_starts(const void *a, const void *b)
{
   uint64_t left = *(const uint64_t *)a;
   uint64_t right = *(const uint64_t *)b;
   return (left > right) - (left < right);
}

static void
add_live_range_interference(struct ra_graph *graph,
                            const struct live_range *ranges,
                            unsigned count)
{
   uint64_t *starts = ralloc_array(graph, uint64_t, count);
   unsigned *active = ralloc_array(starts, unsigned, count);
   unsigned num_starts = 0;
   unsigned num_active = 0;

   /* Order by start position, breaking ties by node number. */
   for (unsigned node = 0; node < count; ++node) {
      if (ranges[node].start != ~0U)
         starts[num_starts++] = ((uint64_t)ranges[node].start << 32) | node;
   }
   qsort(starts, num_starts, sizeof(*starts), compare_range_starts);

   for (unsigned i = 0; i < num_starts; ++i) {
      unsigned node = (uint32_t)starts[i];
      const struct live_range range = ranges[node];
      unsigned retained = 0;

      for (unsigned j = 0; j < num_active; ++j) {
         unsigned other = active[j];
         if (ranges[other].end <= range.start)
            continue;

         active[retained++] = other;
         if (ranges[other].start < range.end &&
             ranges[MAX2(other, node)].end != ~0U)
            ra_add_node_interference(graph, other, node);
      }

      /* A zero-length range may conflict with a range spanning it, but
       * cannot reach any later start position.
       */
      if (range.start < range.end)
         active[retained++] = node;
      num_active = retained;
   }

   ralloc_free(starts);
}

/** Vector override information. */
struct vec_override {
   pco_ref ref;
   unsigned offset;
};

typedef struct _pco_ra_ctx {
   unsigned allocable_temps;
   unsigned allocable_vtxins;
   unsigned allocable_interns;

   unsigned temp_alloc_offset;

   bool spilling_setup;
   pco_ref spill_inst_addr_comps[2];
   pco_ref spill_addr_comps[2];
   pco_ref spill_addr;
   pco_ref spill_data;
   struct hash_table *spill_defs;
   unsigned spilled_temps;
   unsigned spill_channels;

   bool done;
   bool separate_vectors;
   bool remat_done;
} pco_ra_ctx;

/**
 * \brief Checks if a vec source is the first reference to its ssa value.
 *
 * \param[in] vec Vec instruction.
 * \param[in] psrc Source of the vec.
 * \return True if no earlier source of the vec refers to the same value.
 */
static bool vec_src_is_first_use(pco_instr *vec, pco_ref *psrc)
{
   assert(vec->op == PCO_OP_VEC);

   pco_foreach_instr_src_ssa (pother, vec) {
      if (pother == psrc)
         return true;
      if (pother->val == psrc->val)
         return false;
   }

   UNREACHABLE("source not in vector");
}

static void pco_extend_live_range(pco_ref origin,
                                  pco_ref current_ref,
                                  pco_instr *current_instr,
                                  struct hash_table_u64 *overrides,
                                  struct live_range *live_ranges)
{
   pco_foreach_instr_in_func_from (instr, current_instr) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (current_ref.val != psrc->val)
            continue;

         pco_foreach_instr_dest_ssa (pdest, instr) {
            struct vec_override *override =
               _mesa_hash_table_u64_search(overrides, pdest->val);

            if (override && instr->op == PCO_OP_COMP) {
               live_ranges[origin.val].end =
                  MAX2(live_ranges[origin.val].end,
                       live_ranges[override->ref.val].end);
               break;
            }

            live_ranges[origin.val].end =
               MAX2(live_ranges[origin.val].end, instr->index);
         }

         break;
      }
   }
}

typedef struct _pco_use {
   pco_instr *instr;
   pco_ref *ref;
} pco_use;

static void preproc_vecs(pco_func *func)
{
   unsigned num_ssas = func->next_ssa;

   void *mem_ctx = ralloc_context(NULL);
   BITSET_WORD *multi_use_elems = rzalloc_array_size(mem_ctx,
                                                     sizeof(*multi_use_elems),
                                                     BITSET_WORDS(num_ssas));
   struct hash_table_u64 *elem_uses = _mesa_hash_table_u64_create(mem_ctx);

   bool needs_reindex = false;
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct util_dynarray *uses =
            _mesa_hash_table_u64_search(elem_uses, psrc->val);
         if (!uses) {
            uses = rzalloc_size(elem_uses, sizeof(*uses));
            util_dynarray_init(uses, uses);
            _mesa_hash_table_u64_insert(elem_uses, psrc->val, uses);
         }

         if (uses->size > 0)
            BITSET_SET(multi_use_elems, psrc->val);

         pco_use use = {
            .instr = instr,
            .ref = psrc,
         };
         util_dynarray_append(uses, use);
      }
   }

   unsigned b;
   BITSET_FOREACH_SET (b, multi_use_elems, num_ssas) {
      struct util_dynarray *uses = _mesa_hash_table_u64_search(elem_uses, b);

      pco_instr *producer = NULL;
      pco_ref var;
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            if (pdest->val == b) {
               producer = instr;
               var = *pdest;
               break;
            }
         }

         if (producer)
            break;
      }
      assert(producer);

      pco_builder b =
         pco_builder_create(func, pco_cursor_after_instr(producer));

      /* A value repeated within a single vector can still be coalesced
       * with its producer at its first use; only the others need copies.
       * Values shared by several vectors are all copied, so that no vector
       * is held live from an earlier producer. */
      bool single_vec = true;
      util_dynarray_foreach (uses, pco_use, use)
         single_vec &= use->instr == ((pco_use *)util_dynarray_begin(uses))->instr;

      util_dynarray_foreach (uses, pco_use, use) {
         b.cursor = pco_cursor_before_instr(use->instr);
         if (single_vec && pco_ref_get_chans(var) <= 4 &&
             use == util_dynarray_begin(uses))
            continue;

         if (pco_ref_get_chans(var) <= 4) {
            pco_ref dest = pco_ref_new_ssa_clone(func, var);
            pco_mbyp(&b,
                     dest,
                     var,
                     .exec_cnd = pco_instr_has_exec_cnd(producer)
                                    ? pco_instr_get_exec_cnd(producer)
                                    : PCO_EXEC_CND_E1_ZX,
                     .rpt = pco_ref_get_chans(var));
            *use->ref = dest;
            /* The copy gets a fresh index past the end of the function:
             * without reindexing, liveness sees it after its own use and
             * the allocator hands its register to a value still live
             * (D2D's blur pass read a texture coordinate from the copy's
             * register, A7Z 2026-12-11). */
            needs_reindex = true;
         } else {
            assert(use->instr->op == PCO_OP_VEC && producer->op == PCO_OP_VEC);

            pco_instr *instr =
               pco_instr_create(func,
                                1,
                                use->instr->num_srcs + producer->num_srcs - 1);
            instr->op = PCO_OP_VEC;

            instr->dest[0] = use->instr->dest[0];

            unsigned num_srcs = 0;
            for (unsigned s = 0; s < use->instr->num_srcs; ++s) {
               if (&use->instr->src[s] != use->ref) {
                  instr->src[num_srcs++] = use->instr->src[s];
               } else {
                  for (unsigned t = 0; t < producer->num_srcs; ++t)
                     instr->src[num_srcs++] = producer->src[t];
               }
            }

            pco_instr_set_exec_cnd(instr, pco_instr_get_exec_cnd(use->instr));
            pco_builder_insert_instr(&b, instr);

            pco_instr_delete(use->instr);
            needs_reindex = true;
         }
      }
   }

   ralloc_free(mem_ctx);

   if (needs_reindex)
      pco_index(func->parent_shader, false);
}

typedef struct _pco_copy {
   pco_ref src;
   pco_ref dest;
   bool s1;

   bool done;
} pco_copy;

static inline bool copy_refs_same_reg(pco_ref a, pco_ref b)
{
   return pco_ref_is_reg(a) && pco_ref_is_reg(b) &&
          pco_ref_get_reg_class(a) == pco_ref_get_reg_class(b) &&
          a.val == b.val;
}

static inline bool copy_blocked(const pco_copy *copy,
                                struct util_dynarray *copies)
{
   util_dynarray_foreach (copies, pco_copy, other) {
      if (!other->done && other != copy &&
          copy_refs_same_reg(other->src, copy->dest))
         return true;
   }

   return false;
}

static inline void
do_copy(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   if (copy->s1)
      pco_movs1(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
   else
      pco_mbyp(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
}

static inline void
do_swap(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   assert(!copy->s1);

   pco_mbyp2(b,
             copy->dest,
             pco_ref_reset_mods(copy->src),
             copy->src,
             copy->dest,
             .exec_cnd = exec_cnd);
}

static void emit_copies(pco_builder *b,
                        struct util_dynarray *copies,
                        enum pco_exec_cnd exec_cnd)
{
   if (!util_dynarray_num_elements(copies, pco_copy))
      return;

   bool progress = true;
   while (progress) {
      progress = false;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (copy->done)
            continue;

         if (pco_refs_are_equal(copy->src, copy->dest, true)) {
            copy->done = true;
            progress = true;
            continue;
         }

         if (!copy_blocked(copy, copies)) {
            copy->done = true;
            progress = true;
            do_copy(b, exec_cnd, copy);
         }
      }

      if (progress)
         continue;

      /* Every remaining copy's destination is still read by another remaining
       * copy; since destinations are unique, the remaining copies form
       * disjoint cycles over TEMP/VTXIN registers. Break one cycle via swap.
       */
      util_dynarray_foreach (copies, pco_copy, copy) {
         if (copy->done)
            continue;

         pco_ref old_dest = copy->dest;
         pco_ref new_loc = pco_ref_reset_mods(copy->src);
         assert(pco_ref_is_temp(old_dest) || pco_ref_is_vtxin(old_dest));
         assert(pco_ref_is_temp(new_loc) || pco_ref_is_vtxin(new_loc));

         do_swap(b, exec_cnd, copy);
         copy->done = true;

         util_dynarray_foreach (copies, pco_copy, other) {
            if (!other->done && copy_refs_same_reg(other->src, old_dest)) {
               other->src.reg_class = new_loc.reg_class;
               other->src.val = new_loc.val;
            }
         }

         progress = true;
         break;
      }
   }

   util_dynarray_foreach (copies, pco_copy, copy) {
      assert(copy->done);
   }
}

static void setup_spill_base(pco_shader *shader,
                             pco_ref spill_inst_addr_comps[2])
{
   pco_func *entry = pco_entrypoint(shader);
   pco_block *first_block = pco_func_first_block(entry);
   pco_builder b =
      pco_builder_create(entry, pco_cursor_before_block(first_block));

   assert(shader->data.common.spill_info.count > 0);
   unsigned base_addr_lo_idx = shader->data.common.spill_info.start;
   unsigned base_addr_hi_idx = shader->data.common.spill_info.start + 1;
   unsigned block_size_idx = shader->data.common.spill_info.start + 2;

   pco_ref base_addr_lo = pco_ref_hwreg(base_addr_lo_idx, PCO_REG_CLASS_SHARED);
   pco_ref base_addr_hi = pco_ref_hwreg(base_addr_hi_idx, PCO_REG_CLASS_SHARED);
   pco_ref block_size = pco_ref_hwreg(block_size_idx, PCO_REG_CLASS_SHARED);
   pco_ref local_addr_inst_num =
      pco_ref_hwreg(PCO_SR_LOCAL_ADDR_INST_NUM, PCO_REG_CLASS_SPEC);

   pco_imadd64(&b,
               spill_inst_addr_comps[0],
               spill_inst_addr_comps[1],
               block_size,
               local_addr_inst_num,
               base_addr_lo,
               base_addr_hi,
               pco_ref_null());
}

/* The address is dead after each transfer. Keep it out of the allocation
 * graph; only the separately loaded values need distinct SSA temporaries.
 */
static void
spill_address(pco_builder *b, const pco_ra_ctx *ctx, unsigned offset)
{
   pco_movi32(b, ctx->spill_data, pco_ref_imm32(offset));
   pco_imadd64(b, ctx->spill_addr_comps[0], ctx->spill_addr_comps[1],
                ctx->spill_data, pco_4, ctx->spill_inst_addr_comps[0],
                ctx->spill_inst_addr_comps[1], pco_ref_null());
}

static void
spill(unsigned spill_index, unsigned channels, pco_func *func, pco_ra_ctx *ctx)
{
   const unsigned offset = ctx->spilled_temps;
   ctx->spilled_temps += channels;

   /* Keep the consecutive address and store data in the reserved registers.
    * A wider spill may require more staging registers on the next allocation.
    */
   if (channels > ctx->spill_channels) {
      unsigned extra = channels - ctx->spill_channels;
      ctx->allocable_temps -= extra;
      ctx->temp_alloc_offset += extra;
      ctx->spill_channels = channels;
   }

   pco_foreach_instr_in_func_safe (instr, func) {
      pco_foreach_instr_dest_ssa (dest, instr) {
         if (dest->val != spill_index)
            continue;

         /* Keep the definition in a short-lived vector before its store. */
         pco_ref value = pco_ref_new_ssa(func, 32, channels);
         if (instr->op == PCO_OP_VEC) {
            pco_vec_info *info =
               _mesa_hash_table_u64_search(func->vec_infos, dest->val);
            if (info) {
               _mesa_hash_table_u64_remove(func->vec_infos, dest->val);
               _mesa_hash_table_u64_insert(func->vec_infos, value.val, info);
            }
         }
         dest->val = value.val;
         _mesa_hash_table_insert(ctx->spill_defs, instr, instr);

         pco_instr *after = pco_next_instr(instr);
         if (!after || after->op != PCO_OP_WDF)
            after = instr;
         pco_builder b =
            pco_builder_create(func, pco_cursor_after_instr(after));
         spill_address(&b, ctx, offset);
         pco_ref addr_data = pco_ref_chans(ctx->spill_addr, 2 + channels);
         pco_ref data = pco_ref_chans(ctx->spill_data, channels);
         pco_mbyp(&b, data, value, .rpt = channels);
         pco_st32(&b, data, pco_ref_drc(PCO_DRC_0), pco_ref_imm8(channels),
                  addr_data, pco_ref_null(),
                  .mcu_cache_mode_st = PCO_MCU_CACHE_MODE_ST_WRITE_BACK);
         pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
         break;
      }

      pco_ref reload = pco_ref_null();
      pco_foreach_instr_src_ssa (src, instr) {
         if (src->val != spill_index)
            continue;

         if (pco_ref_is_null(reload)) {
            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(instr));
            spill_address(&b, ctx, offset);

            reload = pco_ref_new_ssa(func, 32, channels);
            pco_instr *load = pco_ld(&b, reload, pco_ref_drc(PCO_DRC_0),
                                    pco_ref_imm8(channels), ctx->spill_addr,
                                    .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_NORMAL);
            _mesa_hash_table_insert(ctx->spill_defs, load, load);
            pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
         }

         src->val = reload.val;
      }
   }
}

static void
spill_vreg(unsigned vreg_index, pco_func *func, pco_ra_ctx *ctx)
{
   const unsigned offset = ctx->spilled_temps;
   ctx->spilled_temps += 1;

   pco_foreach_instr_in_func_safe (instr, func) {
      pco_ref reload = pco_ref_null();
      pco_foreach_instr_src_vreg (src, instr) {
         if (src->val != vreg_index)
            continue;

         if (pco_ref_is_null(reload)) {
            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(instr));
            spill_address(&b, ctx, offset);

            reload = pco_ref_new_ssa(func, 32, 1);
            pco_instr *load = pco_ld(&b, reload, pco_ref_drc(PCO_DRC_0),
                                     pco_ref_imm8(1), ctx->spill_addr,
                                     .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_NORMAL);
            _mesa_hash_table_insert(ctx->spill_defs, load, load);
            pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
         }

         pco_ref new_src = reload;
         new_src.dtype = src->dtype;
         pco_ref_xfer_mods(&new_src, src, false);
         *src = new_src;
      }

      pco_foreach_instr_dest_vreg (dest, instr) {
         if (dest->val != vreg_index)
            continue;

         pco_ref value = pco_ref_new_ssa(func, 32, 1);
         pco_ref new_dest = value;
         new_dest.dtype = dest->dtype;
         pco_ref_xfer_mods(&new_dest, dest, false);
         *dest = new_dest;
         _mesa_hash_table_insert(ctx->spill_defs, instr, instr);

         pco_instr *after = pco_next_instr(instr);
         if (!after || after->op != PCO_OP_WDF)
            after = instr;
         pco_builder b =
            pco_builder_create(func, pco_cursor_after_instr(after));
         spill_address(&b, ctx, offset);
         pco_ref addr_data = pco_ref_chans(ctx->spill_addr, 3);
         pco_ref data = pco_ref_chans(ctx->spill_data, 1);
         pco_mbyp(&b, data, value, .rpt = 1);
         pco_st32(&b, data, pco_ref_drc(PCO_DRC_0), pco_ref_imm8(1),
                  addr_data, pco_ref_null(),
                  .mcu_cache_mode_st = PCO_MCU_CACHE_MODE_ST_WRITE_BACK);
         pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
         break;
      }
   }
}

static unsigned
block_loop_depth(const pco_block *block)
{
   unsigned depth = 0;
   for (const pco_cf_node *p = block->cf_node.parent;
        p && p->type != PCO_CF_NODE_TYPE_FUNC; p = p->parent) {
      if (p->type == PCO_CF_NODE_TYPE_LOOP)
         ++depth;
   }
   return depth;
}

static bool
remat_cheap_ssas_for_ra(pco_func *func,
                        const struct live_range *live_ranges,
                        struct hash_table_u64 *overrides,
                        void *mem_ctx)
{
   const unsigned num_ssas = func->next_ssa;
   if (!num_ssas)
      return false;

   bool writes_shared = false;
   BITSET_WORD *blocked =
      rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(num_ssas));
   pco_instr **defs = rzalloc_array_size(mem_ctx, sizeof(*defs), num_ssas);

   pco_foreach_if_in_func (pif, func) {
      if (pco_ref_is_ssa(pif->cond) && pif->cond.val < num_ssas)
         BITSET_SET(blocked, pif->cond.val);
   }

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest (dest, instr) {
         if (pco_ref_is_reg(*dest) && dest->reg_class == PCO_REG_CLASS_SHARED)
            writes_shared = true;
      }

      if (instr->op == PCO_OP_COMP || !pco_instr_has_default_exec(instr)) {
         pco_foreach_instr_src_ssa (src, instr) {
            if (src->val < num_ssas)
               BITSET_SET(blocked, src->val);
         }
      }

      if (instr->num_dests == 1 && pco_ref_is_ssa(instr->dest[0])) {
         unsigned val = instr->dest[0].val;
         if (val < num_ssas) {
            if (defs[val] || pco_ref_get_chans(instr->dest[0]) != 1 ||
                pco_ref_get_bits(instr->dest[0]) != 32 ||
                !pco_instr_has_default_exec(instr) ||
                _mesa_hash_table_u64_search(overrides, val))
               BITSET_SET(blocked, val);
            else
               defs[val] = instr;
         }
      }
   }

   bool progress = false;
   for (unsigned val = 0; val < num_ssas; ++val) {
      pco_instr *def = defs[val];
      if (!def || BITSET_TEST(blocked, val))
         continue;
      if (live_ranges[val].start == ~0U || live_ranges[val].end == ~0U ||
          live_ranges[val].end <= live_ranges[val].start + 2)
         continue;

      bool can_remat = false;
      if (def->op == PCO_OP_MOVI32 && def->num_srcs == 1) {
         can_remat = true;
      } else if ((def->op == PCO_OP_MBYP || def->op == PCO_OP_MOV) &&
                 def->num_srcs == 1 &&
                 (!pco_instr_has_rpt(def) || pco_instr_get_rpt(def) <= 1) &&
                 pco_ref_is_reg(def->src[0]) &&
                 (def->src[0].reg_class == PCO_REG_CLASS_CONST ||
                  (!writes_shared &&
                   def->src[0].reg_class == PCO_REG_CLASS_SHARED))) {
         can_remat = true;
      }
      if (!can_remat)
         continue;

      bool replaced = false;
      pco_foreach_instr_in_func_safe (use, func) {
         if (use == def)
            continue;
         pco_ref clone = pco_ref_null();
         pco_foreach_instr_src_ssa (src, use) {
            if (src->val != val)
               continue;
            if (pco_ref_is_null(clone)) {
               pco_builder b =
                  pco_builder_create(func, pco_cursor_before_instr(use));
               clone = pco_ref_new_ssa_clone(func, def->dest[0]);
               if (def->op == PCO_OP_MOVI32)
                  pco_movi32(&b, clone, def->src[0]);
               else if (def->op == PCO_OP_MBYP)
                  pco_mbyp(&b, clone, def->src[0]);
               else
                  pco_mov(&b, clone, def->src[0]);
            }
            src->val = clone.val;
            replaced = true;
         }
      }
      if (replaced) {
         pco_instr_delete(def);
         progress = true;
      }
   }

   return progress;
}

struct spill_candidate {
   unsigned node;
   unsigned uses;
   unsigned width;
};

static int
compare_spill_costs(const void *a, const void *b)
{
   const struct spill_candidate *left = a;
   const struct spill_candidate *right = b;
   uint64_t left_cost = (uint64_t)left->uses * right->width;
   uint64_t right_cost = (uint64_t)right->uses * left->width;

   if (left_cost != right_cost)
      return left_cost < right_cost ? -1 : 1;
   return (left->node > right->node) - (left->node < right->node);
}

static bool
spill_excess_live_values(pco_func *func, pco_ra_ctx *ctx,
                        const struct live_range *ranges,
                        const unsigned *widths, const unsigned *uses,
                        BITSET_WORD *batchable, void *mem_ctx)
{
   unsigned capacity = ctx->allocable_temps + ctx->allocable_vtxins;
   const unsigned num_ssas = func->next_ssa;
   const unsigned count = num_ssas + func->next_vreg;
   unsigned positions = func->next_instr;
   int64_t *changes = rzalloc_array(mem_ctx, int64_t, positions);

   /* This counts only spillable values, so it understates total pressure. */
   for (unsigned node = 0; node < count; ++node) {
      struct live_range range = ranges[node];
      if (!BITSET_TEST(batchable, node) || range.start >= range.end ||
          range.end >= positions)
         continue;

      changes[range.start] += widths[node];
      changes[range.end] -= widths[node];
   }

   int64_t pressure = 0;
   int64_t peak_pressure = 0;
   unsigned peak = 0;
   for (unsigned i = 0; i < positions; ++i) {
      pressure += changes[i];
      if (pressure > peak_pressure) {
         peak_pressure = pressure;
         peak = i;
      }
   }
   if (peak_pressure <= (int64_t)capacity + 1)
      return false;

   /* The reload/store must stay outside the gap where we need to free registers. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->index == peak || instr->index == peak + 1) {
         pco_foreach_instr_src_ssa (src, instr)
            BITSET_CLEAR(batchable, src->val);
         pco_foreach_instr_src_vreg (src, instr)
            BITSET_CLEAR(batchable, num_ssas + src->val);
         pco_foreach_instr_dest_vreg (dest, instr)
            BITSET_CLEAR(batchable, num_ssas + dest->val);
      }
   }
   pco_foreach_if_in_func (pif, func) {
      if (pco_ref_is_ssa(pif->cond))
         BITSET_CLEAR(batchable, pif->cond.val);
      else if (pco_ref_is_vreg(pif->cond))
         BITSET_CLEAR(batchable, num_ssas + pif->cond.val);
   }

   struct spill_candidate *candidates =
      ralloc_array(mem_ctx, struct spill_candidate, count);
   unsigned num_candidates = 0;
   for (unsigned node = 0; node < count; ++node) {
      if (BITSET_TEST(batchable, node) && uses[node] &&
          ranges[node].start < peak && ranges[node].end > peak + 1 &&
          ranges[node].end < positions) {
         candidates[num_candidates++] =
            (struct spill_candidate){ node, uses[node], widths[node] };
      }
   }
   if (num_candidates < 2)
      return false;

   qsort(candidates, num_candidates, sizeof(*candidates), compare_spill_costs);
   int64_t remaining = peak_pressure - capacity;
   bool progress = false;
   for (unsigned i = 0; i < num_candidates && remaining; ++i) {
      struct spill_candidate candidate = candidates[i];
      if (candidate.width > remaining)
         continue;

      if (candidate.node < num_ssas)
         spill(candidate.node, candidate.width, func, ctx);
      else
         spill_vreg(candidate.node - num_ssas, func, ctx);
      remaining -= candidate.width;
      progress = true;
   }

   return progress;
}

/**
 * \brief Performs register allocation on a function.
 *
 * \param[in,out] func PCO shader.
 * \param[in] allocable_temps Number of allocatable temp registers.
 * \param[in] allocable_vtxins Number of allocatable vertex input registers.
 * \param[in] allocable_interns Number of allocatable internal registers.
 * \return True if registers were allocated.
 */
static bool pco_ra_func(pco_func *func, pco_ra_ctx *ctx)
{
   /* TODO: support multiple functions and calls. */
   assert(func->type == PCO_FUNC_TYPE_ENTRYPOINT);

   /* TODO: loop lifetime extension.
    * TODO: track successors/predecessors.
    */

   preproc_vecs(func);

   unsigned num_rsvd_vtxins = func->parent_shader->data.common.vtxins;
   unsigned num_ssas = func->next_ssa;
   unsigned num_vregs = func->next_vreg;
   unsigned num_vars = num_ssas + num_vregs + num_rsvd_vtxins;

   /* Collect used bit sizes. */
   uint8_t used_bits = 0;
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         used_bits |= (1 << pdest->bits);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      used_bits |= (1 << PCO_BITS_32);
   }

   /* No registers to allocate. */
   if (!used_bits) {
      ctx->done = true;
      return false;
   }

   /* 64-bit vars should've been lowered by now. */
   assert(!(used_bits & (1 << PCO_BITS_64)));

   /* TODO: support multiple bit sizes. */
   bool only_32bit = used_bits == (1 << PCO_BITS_32);
   assert(only_32bit);

   struct ra_regs *ra_regs =
      ra_alloc_reg_set(func,
                       ctx->allocable_temps + ctx->allocable_vtxins,
                       !only_32bit);

   /* Overrides for vector coalescing. */
   struct hash_table_u64 *overrides = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func_rev (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

      if (ctx->separate_vectors)
         continue;

      pco_ref dest = instr->dest[0];
      unsigned offset = 0;

      struct vec_override *src_override =
         _mesa_hash_table_u64_search(overrides, dest.val);

      if (src_override) {
         dest = src_override->ref;
         offset += src_override->offset;
      }

      pco_foreach_instr_src (psrc, instr) {
         /* TODO: skip if vector producer is used by multiple things in a way
          * that doesn't allow coalescing. */
         /* TODO: can NIR scalarise things so that the only remaining vectors
          * can be used in this way? */

         /* A value repeated in this vector lives in its first component.
          * The others are copied from there when the vector is built. */
         if (pco_ref_is_ssa(*psrc) && !vec_src_is_first_use(instr, psrc)) {
            offset += pco_ref_get_chans(*psrc);
            continue;
         }

         if (pco_ref_is_ssa(*psrc)) {
            /* A value already placed in another vector is copied. The
             * following components keep their positions. */
            if (_mesa_hash_table_u64_search(overrides, psrc->val)) {
               offset += pco_ref_get_chans(*psrc);
               continue;
            }

            struct vec_override *src_override =
               rzalloc_size(overrides, sizeof(*src_override));
            src_override->ref = dest;
            src_override->offset = offset;

            _mesa_hash_table_u64_insert(overrides, psrc->val, src_override);
         }

         offset += pco_ref_get_chans(*psrc);
      }
   }

   /* Overrides for vector component uses. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src = instr->src[0];
      unsigned offset = pco_ref_get_imm(instr->src[1]);

      assert(pco_ref_is_ssa(src));
      assert(pco_ref_is_ssa(dest));

      struct vec_override *vec_override =
         _mesa_hash_table_u64_search(overrides, src.val);

      if (vec_override) {
         src = vec_override->ref;
         offset += vec_override->offset;
      }

      struct vec_override *src_override =
         rzalloc_size(overrides, sizeof(*src_override));
      src_override->ref = src;
      src_override->offset = offset;
      _mesa_hash_table_u64_insert(overrides, dest.val, src_override);
   }

   /* Allocate classes. */
   struct hash_table_u64 *ra_classes = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         unsigned chans = pco_ref_get_chans(*pdest);
         /* TODO: bitset instead of search? */
         if (_mesa_hash_table_u64_search(ra_classes, chans))
            continue;

         /* Skip if collated. */
         if (_mesa_hash_table_u64_search(overrides, pdest->val))
            continue;

         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, chans);
         _mesa_hash_table_u64_insert(ra_classes, chans, ra_class);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      if (!_mesa_hash_table_u64_search(ra_classes, 1)) {
         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, 1);
         _mesa_hash_table_u64_insert(ra_classes, 1, ra_class);
      }
   }

   /* Assign registers to classes. */
   hash_table_u64_foreach (ra_classes, entry) {
      const unsigned stride = entry.key;
      struct ra_class *ra_class = entry.data;

      for (unsigned t = 0; t < ctx->allocable_temps - (stride - 1); ++t)
         ra_class_add_reg(ra_class, t);

      for (unsigned t = ctx->allocable_temps;
           t < ctx->allocable_temps + ctx->allocable_vtxins - (stride - 1);
           ++t)
         ra_class_add_reg(ra_class, t);
   }

   ra_set_finalize(ra_regs, NULL);

   struct ra_graph *ra_graph = ra_alloc_interference_graph(ra_regs, num_vars);
   ralloc_steal(ra_regs, ra_graph);

   /* Allocate and calculate live ranges. */
   struct live_range *live_ranges =
      rzalloc_array_size(ra_regs, sizeof(*live_ranges), num_vars);
   unsigned *var_chans =
      rzalloc_array_size(ra_regs, sizeof(*var_chans), num_vars);

   for (unsigned u = 0; u < num_vars; ++u)
      live_ranges[u].start = ~0U;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_ref dest = *pdest;
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, dest.val);

         if (override)
            dest = override->ref;

         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         if (override)
            continue;

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);

         var_chans[dest.val] = chans;
         ra_set_node_class(ra_graph, dest.val, ra_class);
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         pco_ref src = *psrc;
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, src.val);

         if (override)
            src = override->ref;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         pco_ref dest = *pdest;

         /* Place vregs after ssa vars. */
         dest.val += num_ssas;

         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);

         var_chans[dest.val] = chans;
         ra_set_node_class(ra_graph, dest.val, ra_class);
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         pco_ref src = *psrc;

         /* Place vregs after ssa vars. */
         src.val += num_ssas;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      /* Ensure that vertex input registers with pre-initialised data are not
       * clobbered too early.
       */
      if (ctx->allocable_vtxins > 0) {
         pco_foreach_instr_src_vtxin_reg (psrc, instr) {
            pco_ref src = *psrc;

            /* Place vtxin regs after ssa vars and vregs. */
            src.val += num_ssas + num_vregs;

            live_ranges[src.val].end =
               MAX2(live_ranges[src.val].end, instr->index);
            live_ranges[src.val].start = 0;

            ra_set_node_reg(ra_graph,
                            src.val,
                            psrc->val + ctx->allocable_temps);
         }
      }
   }

   /* Extend lifetimes of non-overriden vecs that have comp instructions. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src_vec = instr->src[0];

      struct vec_override *vec_override =
         _mesa_hash_table_u64_search(overrides, src_vec.val);

      /* Already taken care of. */
      if (vec_override) {
         assert(live_ranges[src_vec.val].start == ~0U &&
                live_ranges[src_vec.val].end == 0);
         continue;
      }

      pco_extend_live_range(src_vec, dest, instr, overrides, live_ranges);
   }

   /* Extend lifetimes of vars in loops. */
   pco_foreach_loop_in_func (loop, func) {
      pco_block *prologue_block =
         pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));

      pco_block *epilogue_block =
         pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));

      pco_instr *first = pco_first_instr(prologue_block);
      if (!first) {
         pco_block *b = pco_next_block_nonempty(prologue_block);
         first = b ? pco_first_instr(b) : NULL;
      }
      pco_instr *last = pco_last_instr(epilogue_block);
      if (!last) {
         pco_block *interlogue_block =
            pco_cf_node_as_block(pco_cf_node_tail(&loop->interlogue));
         last = interlogue_block ? pco_last_instr(interlogue_block) : NULL;
      }
      if (!first || !last || first->index >= last->index)
         continue;

      unsigned loop_start_index = first->index;
      unsigned loop_end_index = last->index;

      /* If a var is defined before a loop and stops being used during it,
       * extend its lifetime to the end of the loop.
       */

      for (unsigned var = 0; var < num_vars; ++var) {
         if (live_ranges[var].start < loop_start_index &&
             live_ranges[var].end >= loop_start_index &&
             live_ranges[var].end < loop_end_index) {
            live_ranges[var].end = loop_end_index;
         }
      }
   }

   /* If there are instructions left with any unused dests that aren't/couldn't
    * be DCEd (e.g. because of side effects), ensure their range ends are setup
    * to avoid missing overlaps and clobbering regs.
    */
   for (unsigned var = 0; var < num_vars; ++var)
      if (live_ranges[var].start != ~0U && live_ranges[var].end == 0)
         live_ranges[var].end = live_ranges[var].start;

   add_live_range_interference(ra_graph, live_ranges, num_vars);

   pco_foreach_instr_in_func_rev (vec, func) {
      if (vec->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, vec) {
         ra_add_node_interference(ra_graph, vec->dest[0].val, psrc->val);
      }
   }

   /* Keep back-to-back independent texture samples exposed by
    * pair_ssa_texture_reads from creating a WAR conflict on the first
    * sample's coordinate span when the second result fits in its own
    * coordinate span. */
   pco_foreach_instr_in_func (first, func) {
      if (first->op != PCO_OP_SMP || !pco_ref_is_ssa(first->src[2]) ||
          !pco_ref_is_ssa(first->dest[0]))
         continue;
      pco_instr *wait = pco_next_instr(first);
      if (!wait || wait->parent_block != first->parent_block ||
          wait->op != PCO_OP_WDF ||
          !pco_refs_are_equal(wait->src[0], first->src[0], false))
         continue;
      pco_instr *second = pco_next_instr(wait);
      if (!second || second->parent_block != first->parent_block ||
          second->op != PCO_OP_SMP || !pco_ref_is_ssa(second->src[2]) ||
          !pco_ref_is_ssa(second->dest[0]))
         continue;
      if (pco_ref_get_chans(second->dest[0]) > pco_ref_get_chans(second->src[2]))
         continue;

      struct vec_override *first_coords_ov =
         _mesa_hash_table_u64_search(overrides, first->src[2].val);
      unsigned first_coords_node =
         first_coords_ov ? first_coords_ov->ref.val : first->src[2].val;
      struct vec_override *second_coords_ov =
         _mesa_hash_table_u64_search(overrides, second->src[2].val);
      unsigned second_coords_node =
         second_coords_ov ? second_coords_ov->ref.val : second->src[2].val;
      struct vec_override *first_dest_ov =
         _mesa_hash_table_u64_search(overrides, first->dest[0].val);
      unsigned first_dest_node =
         first_dest_ov ? first_dest_ov->ref.val : first->dest[0].val;
      struct vec_override *second_dest_ov =
         _mesa_hash_table_u64_search(overrides, second->dest[0].val);
      unsigned second_dest_node =
         second_dest_ov ? second_dest_ov->ref.val : second->dest[0].val;

      if (second_coords_node == first_dest_node ||
          second_dest_node == first_coords_node ||
          second_dest_node == first_dest_node)
         continue;
      /* Only constrain when second's own coordinates die at second, so
       * second's destination has a zero-cost placement available. */
      if (live_ranges[second_coords_node].end > second->index)
         continue;
      ra_add_node_interference(ra_graph, second_dest_node, first_coords_node);
   }

   /* Keep a single fragment SMP's dead coordinate span from being reused as the
    * destination of immediately following independent scalar ops, so post-RA
    * schedule_sample_waits can sink its WDF across them without a WAR conflict.
    * Guarded by the existing peak live-register USRM bucket.
    */
   if (func->parent_shader->stage == MESA_SHADER_FRAGMENT &&
       !func->parent_shader->is_internal && list_is_singular(&func->body)) {
      unsigned max_idx = 0;
      bool has_single_smp = false;
      pco_foreach_instr_in_func (instr, func) {
         if (instr->index > max_idx)
            max_idx = instr->index;
         if (instr->op == PCO_OP_SMP) {
            pco_instr *w = pco_next_instr(instr);
            if (w && w->parent_block == instr->parent_block &&
                w->op == PCO_OP_WDF &&
                pco_refs_are_equal(w->src[0], instr->src[0], false)) {
               pco_instr *after = pco_next_instr(w);
               if (after && after->parent_block == instr->parent_block &&
                   after->op != PCO_OP_SMP)
                  has_single_smp = true;
            }
         }
      }
      if (has_single_smp && max_idx < 4096) {
         unsigned *live_at = rzalloc_array_size(ra_regs, sizeof(*live_at), max_idx + 2);
         for (unsigned v = 0; v < num_ssas + num_vregs; ++v) {
            if (!var_chans[v] || live_ranges[v].start == ~0U ||
                live_ranges[v].end < live_ranges[v].start ||
                live_ranges[v].end > max_idx)
               continue;
            for (unsigned idx = live_ranges[v].start; idx <= live_ranges[v].end; ++idx)
               live_at[idx] += var_chans[v];
         }
         unsigned block_max_live = 0;
         for (unsigned idx = 0; idx <= max_idx; ++idx)
            block_max_live = MAX2(block_max_live, live_at[idx]);
         unsigned budget =
            ALIGN_POT(block_max_live, ROGUE_USRM_GRANULARITY_IN_REGISTERS);

         pco_foreach_instr_in_func (smp, func) {
            if (smp->op != PCO_OP_SMP || !pco_ref_is_ssa(smp->src[2]) ||
                !pco_ref_is_ssa(smp->dest[0]))
               continue;
            pco_instr *wait = pco_next_instr(smp);
            if (!wait || wait->parent_block != smp->parent_block ||
                wait->op != PCO_OP_WDF ||
                !pco_refs_are_equal(wait->src[0], smp->src[0], false))
               continue;
            pco_instr *after = pco_next_instr(wait);
            if (!after || after->parent_block != smp->parent_block ||
                after->op == PCO_OP_SMP)
               continue;

            struct vec_override *coords_ov =
               _mesa_hash_table_u64_search(overrides, smp->src[2].val);
            unsigned coords_node = coords_ov ? coords_ov->ref.val : smp->src[2].val;
            struct vec_override *dest_ov =
               _mesa_hash_table_u64_search(overrides, smp->dest[0].val);
            unsigned smp_dest_node = dest_ov ? dest_ov->ref.val : smp->dest[0].val;
            if (coords_node == smp_dest_node || !var_chans[coords_node] ||
                live_ranges[coords_node].end > smp->index)
               continue;

            unsigned coords_chans = var_chans[coords_node];
            pco_instr *indep[28];
            unsigned indep_count = 0;
            unsigned last_fit_idx = smp->index;
            pco_instr *cur = after;
            for (unsigned n = 0; n < ARRAY_SIZE(indep) && cur && cur->parent_block == smp->parent_block;
                 ++n, cur = pco_next_instr(cur)) {
               if (cur->op == PCO_OP_COMP) {
                  if (cur->num_srcs >= 1 && pco_ref_is_ssa(cur->src[0])) {
                     struct vec_override *sov =
                        _mesa_hash_table_u64_search(overrides, cur->src[0].val);
                     unsigned snode = sov ? sov->ref.val : cur->src[0].val;
                     if (snode == smp_dest_node)
                        break;
                  }
                  if (cur->index <= max_idx &&
                      live_at[cur->index] + coords_chans <= budget) {
                     last_fit_idx = cur->index;
                     continue;
                  }
                  break;
               }
               bool scalar_ok = false;
               switch (cur->op) {
               case PCO_OP_FADD: case PCO_OP_FMUL: case PCO_OP_FMAD:
               case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG: case PCO_OP_FEXP:
               case PCO_OP_MIN: case PCO_OP_MAX: case PCO_OP_MBYP: case PCO_OP_MOV:
               case PCO_OP_MOVI32: case PCO_OP_BCMP: case PCO_OP_SCMP:
               case PCO_OP_BCSEL: case PCO_OP_CSEL: case PCO_OP_ISNAN_CSEL:
               case PCO_OP_FADD_CSEL:
               case PCO_OP_BCMP_ZSEL_TRUE: case PCO_OP_BCMP_ZSEL_FALSE:
                  scalar_ok = cur->num_dests == 1 && pco_ref_is_ssa(cur->dest[0]);
                  break;
               default:
                  break;
               }
               if (!scalar_ok || cur->index > max_idx)
                  break;

               bool uses_smp = false;
               pco_foreach_instr_src_ssa (psrc, cur) {
                  struct vec_override *sov =
                     _mesa_hash_table_u64_search(overrides, psrc->val);
                  unsigned snode = sov ? sov->ref.val : psrc->val;
                  if (snode == smp_dest_node) {
                     uses_smp = true;
                     break;
                  }
               }
               if (uses_smp)
                  break;
               if (live_at[cur->index] + coords_chans > budget)
                  break;

               indep[indep_count++] = cur;
               last_fit_idx = cur->index;
            }

            if (indep_count > 0 && last_fit_idx > smp->index) {
               for (unsigned i = 0; i < indep_count; ++i) {
                  struct vec_override *dov =
                     _mesa_hash_table_u64_search(overrides, indep[i]->dest[0].val);
                  unsigned dnode = dov ? dov->ref.val : indep[i]->dest[0].val;
                  if (dnode != coords_node && dnode != smp_dest_node)
                     ra_add_node_interference(ra_graph, dnode, coords_node);
               }
               for (unsigned idx = smp->index + 1; idx <= last_fit_idx; ++idx)
                  live_at[idx] += coords_chans;
            }
         }
      }
   }

   /* Make srcs and dests interfere for instructions with repeat > 1. */
   pco_foreach_instr_in_func_rev (instr, func) {
      if (!pco_instr_has_rpt(instr))
         continue;

      if (pco_instr_get_rpt(instr) < 2)
         continue;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         struct vec_override *dest_override =
            _mesa_hash_table_u64_search(overrides, pdest->val);
         unsigned dest_node =
            dest_override ? dest_override->ref.val : pdest->val;

         pco_foreach_instr_src_ssa (psrc, instr) {
            struct vec_override *src_override =
               _mesa_hash_table_u64_search(overrides, psrc->val);
            unsigned src_node =
               src_override ? src_override->ref.val : psrc->val;

            /* COMP and coalesced VEC references share their backing node's
             * allocation. An edge on their unused SSA nodes cannot prevent
             * an early repeated write from clobbering a later source read.
             */
            if (dest_node != src_node) {
               ra_add_node_interference(ra_graph, dest_node, src_node);
            } else {
               /* A single backing vector can contain both ranges only when
                * they occupy disjoint components; self-edges cannot fix an
                * invalid coalescing decision.
                */
               ASSERTED unsigned dest_offset =
                  dest_override ? dest_override->offset : 0;
               ASSERTED unsigned src_offset =
                  src_override ? src_override->offset : 0;
               assert(dest_offset + pco_ref_get_chans(*pdest) <= src_offset ||
                      src_offset + pco_ref_get_chans(*psrc) <= dest_offset);
            }
         }
      }
   }

   bool allocated = ra_allocate(ra_graph);
   bool force_spill = false;
   if (!allocated || force_spill) {
      /* Joining vector lifetimes can prevent a legal assignment. Retry
       * with independent values and explicit copies before spilling. */
      if (!ctx->separate_vectors && _mesa_hash_table_u64_num_entries(overrides)) {
         ctx->separate_vectors = true;
         /* COMP normally aliases its entire input. Materialize extracted
          * slices into independent values so multi-channel results do not
          * hold contiguous ranges until their last component use or turn
          * spilled vector reloads back into unspillable wide live ranges. */
         pco_foreach_instr_in_func_safe (instr, func) {
            if (instr->op != PCO_OP_COMP)
               continue;
            pco_ref dest = instr->dest[0];
            unsigned chans = pco_ref_get_chans(dest);
            if (chans > 4 || chans >= pco_ref_get_chans(instr->src[0]))
               continue;
            instr->dest[0] = pco_ref_new_ssa_clone(func, dest);
            pco_builder b = pco_builder_create(func, pco_cursor_after_instr(instr));
            pco_mbyp(&b, dest, instr->dest[0], .rpt = chans);
         }
         pco_index(func->parent_shader, false);
         ralloc_free(ra_regs);
         return false;
      }
      if (!ctx->remat_done) {
         ctx->remat_done = true;
         if (remat_cheap_ssas_for_ra(func, live_ranges, overrides, ra_regs)) {
            pco_index(func->parent_shader, false);
            ralloc_free(ra_regs);
            return false;
         }
      }
      if (!ctx->spilling_setup) {
         ctx->spill_inst_addr_comps[0] = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
         ctx->spill_inst_addr_comps[1] = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);

         ctx->spill_addr_comps[0] = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
         ctx->spill_addr_comps[1] = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);
         ctx->spill_addr = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 2);
         ctx->spill_data = pco_ref_hwreg(4, PCO_REG_CLASS_TEMP);
         ctx->allocable_temps -= 5;
         ctx->temp_alloc_offset = 5;
         ctx->spill_channels = 1;
         ctx->spill_defs = _mesa_pointer_hash_table_create(func);

         setup_spill_base(func->parent_shader, ctx->spill_inst_addr_comps);
         ctx->spilling_setup = true;
      }

      const unsigned total_nodes = num_ssas + num_vregs;
      unsigned *uses = rzalloc_array_size(ra_regs, sizeof(*uses), total_nodes);
      unsigned *widths = rzalloc_array_size(ra_regs, sizeof(*widths), total_nodes);
      BITSET_WORD *batchable =
         rzalloc_array(ra_regs, BITSET_WORD, BITSET_WORDS(total_nodes));
      unsigned *vreg_defs =
         num_vregs ? rzalloc_array_size(ra_regs, sizeof(*vreg_defs), num_vregs) : NULL;
      bool *vreg_blocked =
         num_vregs ? rzalloc_array_size(ra_regs, sizeof(*vreg_blocked), num_vregs) : NULL;
      if (num_vregs && !pco_ref_is_null(func->emc) && func->emc.val < num_vregs)
         vreg_blocked[func->emc.val] = true;
      if (num_vregs) {
         pco_foreach_if_in_func (pif, func) {
            if (pco_ref_is_vreg(pif->cond) && pif->cond.val < num_vregs)
               vreg_blocked[pif->cond.val] = true;
         }
      }
      pco_foreach_instr_in_func (instr, func) {
         unsigned weight = 1U << MIN2(block_loop_depth(instr->parent_block) * 3U, 15U);

         if (!_mesa_hash_table_search(ctx->spill_defs, instr)) {
            pco_foreach_instr_dest_ssa (dest, instr) {
               unsigned channels = pco_ref_get_chans(*dest);
               if (channels <= 4 && !_mesa_hash_table_u64_search(overrides, dest->val)) {
                  widths[dest->val] = channels;
                  if (instr->num_dests == 1 &&
                      live_ranges[dest->val].start != ~0U &&
                      live_ranges[dest->val].end != ~0U &&
                      live_ranges[dest->val].end > live_ranges[dest->val].start + 2)
                     BITSET_SET(batchable, dest->val);
               }
            }
         }
         pco_foreach_instr_src_ssa (src, instr)
            uses[src->val] = MIN2(uses[src->val] + weight, 1U << 24);

         if (num_vregs) {
            pco_foreach_instr_dest_vreg (dest, instr) {
               unsigned v = dest->val;
               vreg_defs[v] = MIN2(vreg_defs[v] + weight, 1U << 24);
               if (_mesa_hash_table_search(ctx->spill_defs, instr) ||
                   instr->num_dests != 1 ||
                   instr->op == PCO_OP_VEC || instr->op == PCO_OP_COMP ||
                   (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
                   (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1) ||
                   !pco_instr_has_exec_cnd(instr) ||
                   !pco_instr_has_default_exec(instr))
                  vreg_blocked[v] = true;
            }
            pco_foreach_instr_src_vreg (src, instr)
               uses[num_ssas + src->val] =
                  MIN2(uses[num_ssas + src->val] + weight, 1U << 24);
         }
      }
      for (unsigned v = 0; v < num_vregs; ++v) {
         if (!vreg_blocked[v] && vreg_defs[v] && uses[num_ssas + v]) {
            widths[num_ssas + v] = 1;
            uses[num_ssas + v] = MIN2((uses[num_ssas + v] + vreg_defs[v]) * 2u, 1U << 24);
            BITSET_SET(batchable, num_ssas + v);
         }
      }

      if (!spill_excess_live_values(func, ctx, live_ranges, widths, uses,
                                   batchable, ra_regs)) {
         for (unsigned u = 0; u < total_nodes; ++u) {
            float cost = (float)(uses[u] * widths[u]);
            if (u < num_ssas &&
                (live_ranges[u].start == ~0U || live_ranges[u].end == ~0U ||
                 live_ranges[u].end <= live_ranges[u].start + 2))
               cost += 1e9f;
            ra_set_node_spill_cost(ra_graph, u, cost);
         }

         unsigned spill_index = ra_get_best_spill_node(ra_graph);
         if (spill_index == ~0) {
            fprintf(stderr, "PowerVR register allocation exhausted in %s shader (%u temporary registers, %u SSA values, %u vregs).\n",
                    mesa_shader_stage_name(func->parent_shader->stage), ctx->allocable_temps, num_ssas, num_vregs);
            func->parent_shader->ra_failed = true;
            ctx->done = true;
            ralloc_free(ra_regs);
            return false;
         }

         if (spill_index < num_ssas)
            spill(spill_index, widths[spill_index], func, ctx);
         else
            spill_vreg(spill_index - num_ssas, func, ctx);
      }

      /* Keep the selected SSA IDs stable until all spills are inserted. */
      pco_index(func->parent_shader, false);
      ralloc_free(ra_regs);
      return false;
   }

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf("RA live ranges:\n");
      for (unsigned u = 0; u < num_vars; ++u)
         printf("  %c%u: %u, %u\n",
                u >= num_ssas ? '$' : '%',
                u >= num_ssas ? u - num_ssas : u,
                live_ranges[u].start,
                live_ranges[u].end);

      if (_mesa_hash_table_u64_num_entries(overrides)) {
         printf("RA overrides:\n");
         hash_table_u64_foreach (overrides, entry) {
            struct vec_override *override = entry.data;
            printf("  %%%" PRIu64 ": ref = ", entry.key);
            pco_print_ref(func->parent_shader, override->ref);
            printf(", offset = %u\n", override->offset);
         }
         printf("\n");
      }
   }

   /* Replace vars with allocated registers. */
   unsigned temps = 0;
   unsigned vtxins = 0;
   unsigned interns = 0;
   pco_foreach_instr_in_func_safe (instr, func) {
#if 1
      if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA))
         pco_print_shader(func->parent_shader, stdout, "ra debug");
#endif

      /* Insert movs for scalar components of super vecs. */
      if (instr->op == PCO_OP_VEC) {
         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));

         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, instr->dest[0].val);

         unsigned offset = override ? override->offset : 0;

         unsigned temp_dest_base =
            override ? ra_get_node_reg(ra_graph, override->ref.val)
                     : ra_get_node_reg(ra_graph, instr->dest[0].val);

         struct util_dynarray copies = UTIL_DYNARRAY_INIT;

         enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
         pco_foreach_instr_src (psrc, instr) {
            /* Copy each component that is not already in place. */
            struct vec_override *placed =
               pco_ref_is_ssa(*psrc)
                  ? _mesa_hash_table_u64_search(overrides, psrc->val)
                  : NULL;
            if (!placed ||
                ra_get_node_reg(ra_graph, placed->ref.val) + placed->offset !=
                   temp_dest_base + offset) {
               unsigned chans = pco_ref_get_chans(*psrc);

               unsigned temp_src_base = ~0U;
               if (pco_ref_is_ssa(*psrc)) {
                  temp_src_base = ra_get_node_reg(ra_graph, psrc->val);

                  struct vec_override *src_override =
                     _mesa_hash_table_u64_search(overrides, psrc->val);
                  if (src_override) {
                     temp_src_base =
                        ra_get_node_reg(ra_graph, src_override->ref.val);
                     temp_src_base += src_override->offset;
                  }
               } else if (pco_ref_is_vreg(*psrc)) {
                  temp_src_base =
                     ra_get_node_reg(ra_graph, psrc->val + num_ssas);
               }

               for (unsigned u = 0; u < chans; ++u) {
                  pco_ref dest;
                  unsigned dest_index = temp_dest_base + offset + u;
                  if (dest_index >= ctx->allocable_temps) {
                     dest_index -= ctx->allocable_temps;
                     dest = pco_ref_hwreg(dest_index, PCO_REG_CLASS_VTXIN);
                     vtxins = MAX2(vtxins, dest_index + 1);
                  } else {
                     dest_index += ctx->temp_alloc_offset;
                     dest = pco_ref_hwreg(dest_index, PCO_REG_CLASS_TEMP);
                     temps = MAX2(temps, dest_index + 1);
                  }

                  pco_ref src;
                  if (pco_ref_is_ssa(*psrc) || pco_ref_is_vreg(*psrc)) {
                     if (temp_src_base >= ctx->allocable_temps) {
                        src =
                           pco_ref_hwreg(temp_src_base - ctx->allocable_temps,
                                         PCO_REG_CLASS_VTXIN);
                     } else {
                        src = pco_ref_hwreg(temp_src_base + ctx->temp_alloc_offset,
                                            PCO_REG_CLASS_TEMP);
                     }
                  } else {
                     src = pco_ref_chans(*psrc, 1);
                  }

                  src = pco_ref_offset(src, u);

                  pco_ref_xfer_mods(&src, psrc, false);

                  /* if (!pco_refs_are_equal(src, dest, true)) */ {
                     pco_copy copy = {
                        .src = src,
                        .dest = dest,
                        .s1 = pco_ref_is_reg(src) &&
                              pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC,
                     };

                     /*
                     if (pco_ref_is_reg(src) &&
                         pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC) {
                        pco_movs1(&b, dest, src, .exec_cnd = exec_cnd);
                     } else {
                        pco_mbyp(&b, dest, src, .exec_cnd = exec_cnd);
                     }
                     */

                     util_dynarray_append(&copies, copy);
                  }
               }
            }

            offset += pco_ref_get_chans(*psrc);
         }

         /* Emit copies. */
         emit_copies(&b, &copies, exec_cnd);

         util_dynarray_fini(&copies);

         pco_instr_delete(instr);
         continue;
      } else if (instr->op == PCO_OP_COMP) {
         pco_instr_delete(instr);
         continue;
      }

      pco_foreach_instr_dest_ssa (pdest, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, pdest->val);

         unsigned val = ra_get_node_reg(ra_graph, pdest->val);
         unsigned dest_temps = val + pco_ref_get_chans(*pdest);
         if (override) {
            val = ra_get_node_reg(ra_graph, override->ref.val);
            dest_temps = val + pco_ref_get_chans(override->ref);
            val += override->offset;
         }

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, psrc->val);

         unsigned val =
            override
               ? ra_get_node_reg(ra_graph, override->ref.val) + override->offset
               : ra_get_node_reg(ra_graph, psrc->val);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         unsigned val = ra_get_node_reg(ra_graph, pdest->val + num_ssas);
         unsigned dest_temps = val + 1;

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         unsigned val = ra_get_node_reg(ra_graph, psrc->val + num_ssas);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      /* Drop no-ops after registers have been assigned. */
      if (instr->op == PCO_OP_MBYP &&
          pco_instr_has_default_exec(instr) && pco_instr_get_rpt(instr) == 1 &&
          !pco_instr_get_olchk(instr) && !pco_instr_get_atom(instr) &&
          !pco_instr_get_end(instr) &&
          pco_ref_is_reg(instr->src[0]) && pco_ref_is_reg(instr->dest[0]) &&
          pco_refs_are_equal(instr->src[0], instr->dest[0], true)) {
         pco_instr_delete(instr);
      }
   }

   ralloc_free(ra_regs);

   func->temps = temps;
   func->vtxins = vtxins;

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf(
         "RA allocated %u temps, %u vtxins, %u interns from %u SSA vars, %u vregs.\n",
         temps,
         vtxins,
         interns,
         num_ssas,
         num_vregs);
   }

   ctx->done = true;
   return true;
}

/**
 * \brief Register allocation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_ra(pco_shader *shader)
{
   assert(!shader->is_grouped);

   /* Instruction indices need to be ordered for live ranges. */
   pco_index(shader, false);

   unsigned hw_temps = rogue_get_temps(shader->ctx->dev_info);
   /* TODO:
    * unsigned opt_temps = rogue_get_optimal_temps(shader->ctx->dev_info);
    */

   /* If any vertex input registers are already used, round up to the nearest
    * multiple of 4 as vertex input registers are allocated in blocks of 4.
    *
    * This number is used by default as the maximum safe number of vertex input
    * registers that can be used is not currently known.
    */
   unsigned hw_vtxins = ALIGN_POT(shader->data.common.vtxins,
                                  ROGUE_USRM_GRANULARITY_IN_REGISTERS);

   if (shader->stage != MESA_SHADER_FRAGMENT && !shader->is_internal) {
      if (PCO_DEBUG(ALLOC_EXTRA_VTXINS)) {
         hw_vtxins = MAX2(hw_vtxins, rogue_get_vtxins());
      }
   }

   /* TODO: different number of temps available if preamble/phase change. */
   /* TODO: different number of temps available if barriers are in use. */
   /* TODO: support for internal registers. */
   pco_ra_ctx ctx = {
      .allocable_temps = hw_temps,
      .allocable_vtxins = hw_vtxins,
      .allocable_interns = 0,
   };

   if (shader->stage == MESA_SHADER_FRAGMENT && shader->data.fs.is_phase1_blend &&
       shader->data.fs.phase1_commontmp > 0) {
      unsigned ct = shader->data.fs.phase1_commontmp;
      assert(ct < ctx.allocable_temps);
      ctx.temp_alloc_offset = ct;
      ctx.allocable_temps -= ct;
   }

   if (shader->stage == MESA_SHADER_COMPUTE) {
      unsigned wg_size = shader->data.cs.workgroup_size[0] *
                         shader->data.cs.workgroup_size[1] *
                         shader->data.cs.workgroup_size[2];
      ctx.allocable_temps =
         rogue_max_wg_temps(shader->ctx->dev_info,
                            ctx.allocable_temps,
                            wg_size,
                            shader->data.common.uses.barriers);
   }

   /* Perform register allocation for each function. */
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      ctx.done = false;
      while (!ctx.done)
         progress |= pco_ra_func(func, &ctx);
      if (shader->ra_failed)
         return false;

      shader->data.common.temps = MAX2(shader->data.common.temps, func->temps);
      if (shader->stage == MESA_SHADER_FRAGMENT && shader->data.fs.is_phase1_blend)
         shader->data.common.temps = MAX2(shader->data.common.temps,
                                          shader->data.fs.phase1_commontmp);
      shader->data.common.vtxins =
         MAX2(shader->data.common.vtxins, func->vtxins);
   }

   shader->data.common.spilled_temps = ctx.spilled_temps;
   return progress;
}
