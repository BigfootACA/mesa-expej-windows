/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

/**
 * \file pco_ir.c
 *
 * \brief PCO IR-specific functions.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/u_math.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static bool direct_sample_state(pco_ref ref)
{
   return pco_ref_is_reg(ref) && pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SHARED &&
          pco_ref_get_bits(ref) == 32 && pco_ref_get_chans(ref) == 4 &&
          !pco_ref_has_mods_set(ref) && pco_ref_get_reg_index(ref) <= 252 &&
          !(pco_ref_get_reg_index(ref) % 4);
}

static bool direct_coefficients(pco_ref ref)
{
   return pco_ref_is_reg(ref) && pco_ref_get_reg_class(ref) == PCO_REG_CLASS_COEFF &&
          pco_ref_get_bits(ref) == 32 && !pco_ref_has_mods_set(ref);
}

static const pco_instr *interpolated_component(pco_instr **defs, pco_ref ref,
                                               unsigned *component)
{
   while (pco_ref_is_ssa(ref) && !pco_ref_has_mods_set(ref) &&
          pco_ref_get_bits(ref) == 32 && *component < pco_ref_get_chans(ref)) {
      const pco_instr *def = defs[ref.val];
      if (!def || (pco_instr_has_exec_cnd(def) && pco_instr_mod_is_set(def, PCO_OP_MOD_EXEC_CND)))
         return NULL;
      switch (def->op) {
      case PCO_OP_DITR:
      case PCO_OP_DITRP:
         return def;
      case PCO_OP_COMP:
         if (!pco_ref_is_imm(def->src[1]))
            return NULL;
         *component += pco_ref_get_imm(def->src[1]);
         ref = def->src[0];
         break;
      case PCO_OP_VEC: {
         unsigned index = 0;
         for (; index < def->num_srcs; index++) {
            unsigned channels = pco_ref_get_chans(def->src[index]);
            if (*component < channels)
               break;
            *component -= channels;
         }
         if (index == def->num_srcs)
            return NULL;
         ref = def->src[index];
         break;
      }
      case PCO_OP_MOV:
         ref = def->src[0];
         break;
      default:
         return NULL;
      }
   }
   return NULL;
}

static pco_func *native_interpolation_func(pco_shader *shader, bool entry_only)
{
   if (shader->stage != MESA_SHADER_FRAGMENT ||
       !shader->data.fs.allow_iterated_sampling ||
       shader->data.fs.rasterization_samples != 1 ||
       !PVR_HAS_FEATURE(shader->ctx->dev_info, usc_itrsmp) ||
       !list_is_singular(&shader->funcs))
      return NULL;
   pco_func *func = pco_entrypoint(shader);
   if (list_is_empty(&func->body) || (!entry_only && !list_is_singular(&func->body)) ||
       pco_cf_node_head(&func->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return NULL;
   return func;
}

/* A pair of immutable SSA words needs to be packed only once. Restrict
 * reuse to the same basic block so its first definition dominates the read.
 */
static bool reuse_sample_xy(pco_instr **defs, pco_ref *coord,
                            const pco_instr **previous)
{
   if (!pco_ref_is_ssa(*coord) || pco_ref_has_mods_set(*coord))
      return false;

   const pco_instr *vec = defs[coord->val];
   if (!vec || vec->op != PCO_OP_VEC || vec->num_srcs != 2 ||
       !pco_refs_are_equal(*coord, vec->dest[0], true) ||
       pco_ref_get_bits(*coord) != 32 || pco_ref_get_chans(*coord) != 2 ||
       pco_instr_mod_is_set(vec, PCO_OP_MOD_EXEC_CND))
      return false;

   for (unsigned i = 0; i < 2; i++) {
      pco_ref src = vec->src[i];
      if (!pco_ref_is_ssa(src) || pco_ref_has_mods_set(src) ||
          pco_ref_get_bits(src) != 32 || pco_ref_get_chans(src) != 1)
         return false;
   }

   const pco_instr *first = *previous;
   if (first && pco_refs_are_equal(first->src[0], vec->src[0], false) &&
       pco_refs_are_equal(first->src[1], vec->src[1], false)) {
      if (coord->val == first->dest[0].val)
         return false;
      coord->val = first->dest[0].val;
      return true;
   }

   *previous = vec;
   return false;
}

/* Reuse packed coordinates or fuse direct interpolation into the read. */
static bool pco_fuse_iterated_sampling(pco_shader *shader)
{
   pco_func *func = native_interpolation_func(shader, true);
   if (!func)
      return false;

   pco_instr **defs = rzalloc_array(NULL, pco_instr *, func->next_ssa);
   const pco_instr *previous_xy = NULL;
   bool progress = false;
   /* Both interpolation and sampling precede any branch. The first block's
    * local SSA definitions also dominate every use considered for XY reuse. */
   pco_block *entry = pco_cf_node_as_block(pco_cf_node_head(&func->body));
   unsigned total_smps = 0;
   pco_foreach_instr_in_block (instr, entry) {
      if (instr->op == PCO_OP_SMP)
         ++total_smps;
   }
   bool seen_smp = false;
   pco_foreach_instr_in_block_safe (sample, entry) {
      pco_foreach_instr_dest_ssa (dest, sample)
         defs[dest->val] = sample;
      if (sample->op != PCO_OP_SMP ||
          pco_instr_mod_is_set(sample, PCO_OP_MOD_EXEC_CND) ||
          pco_instr_get_atom(sample) || pco_instr_get_olchk(sample) || pco_instr_get_end(sample) ||
          pco_instr_get_dim(sample) != PCO_DIM_2D ||
          !pco_instr_get_fcnorm(sample) || pco_instr_get_proj(sample) ||
          pco_instr_get_nncoords(sample) || pco_instr_get_lod_mode(sample) != PCO_LOD_MODE_NORMAL ||
          pco_instr_get_pplod(sample) || pco_instr_get_tao(sample) || pco_instr_get_soo(sample) ||
          pco_instr_get_sno(sample) || pco_instr_get_wrt(sample) ||
          pco_instr_get_array(sample) || pco_instr_get_integer(sample) || pco_instr_get_f16(sample) ||
          pco_instr_get_sb_mode(sample) != PCO_SB_MODE_NONE ||
          pco_instr_get_mcu_cache_mode_ld(sample) != PCO_MCU_CACHE_MODE_LD_NORMAL ||
          pco_instr_get_schedswap(sample) != PCO_SCHEDSWAP_NONE || !pco_ref_is_null(sample->src[4]) ||
          !direct_sample_state(sample->src[1]) || !direct_sample_state(sample->src[3]) ||
          pco_ref_get_bits(sample->dest[0]) != 32 || pco_ref_has_mods_set(sample->dest[0]) ||
          pco_ref_get_chans(sample->src[2]) != 2) {
         if (sample->op == PCO_OP_SMP)
            seen_smp = true;
         continue;
      }

      progress |= reuse_sample_xy(defs, &sample->src[2], &previous_xy);
      unsigned x = 0, y = 1;
      const pco_instr *iter = interpolated_component(defs, sample->src[2], &x);
      if (!iter || interpolated_component(defs, sample->src[2], &y) != iter || y != x + 1 ||
          pco_instr_get_itr_mode(iter) != PCO_ITR_MODE_PIXEL ||
          pco_instr_get_f16(iter) || pco_instr_get_sat(iter) ||
          !direct_coefficients(iter->src[1])) {
         seen_smp = true;
         continue;
      }
      const bool persp = iter->op == PCO_OP_DITRP;
      if (persp && !direct_coefficients(iter->src[2])) {
         seen_smp = true;
         continue;
      }
      if (pco_ref_get_coeff(iter->src[1]) + x * 4 > 248 ||
          (persp && pco_ref_get_coeff(iter->src[2]) > 252)) {
         seen_smp = true;
         continue;
      }
      /* Avoid mid-shader ITRSMP fusion inside large multi-sample kernels where
       * the originating DITRP stays live for many offset samples; a mid-shader
       * ITRSMP after prior SMPs triggers a register-reuse br.next fence that
       * disables dual-DRC wait pipelining and unread-alpha trimming. */
      if (seen_smp && total_smps >= 7) {
         seen_smp = true;
         continue;
      }
      pco_ref coeff = pco_ref_chans(pco_ref_offset(iter->src[1], x * 4), 8);
      pco_ref wcoeff = persp ? iter->src[2]
                             : pco_ref_chans(pco_ref_hwreg(0, PCO_REG_CLASS_COEFF), 4);

      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(sample));
      pco_instr *fused = pco_itrsmp(&b, sample->dest[0], sample->src[0], coeff, wcoeff,
                                   sample->src[1], sample->src[3], sample->src[5],
                                   .sched = PCO_SCHED_WDF,
                                   .persp = persp ? PCO_PERSP_ITER_MUL : PCO_PERSP_NONE);
      if (pco_ref_is_ssa(sample->dest[0]))
         defs[sample->dest[0].val] = fused;
      pco_instr_delete(sample);
      progress = true;
   }
   ralloc_free(defs);
   return progress;
}

/* Trim leading/trailing dead channels of DITR/DITRP vectors (for example,
 * texture UVs whose COMP extractions were DCE'd after pco_fuse_iterated_sampling).
 */
static bool pco_trim_unused_ditr_channels(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal)
      return false;

   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      struct util_dynarray dead_comps = UTIL_DYNARRAY_INIT;
      pco_foreach_instr_in_func (ditr, func) {
         if (ditr->op != PCO_OP_DITRP && ditr->op != PCO_OP_DITR)
            continue;
         if (ditr->num_dests != 1 || !pco_ref_is_ssa(ditr->dest[0]) ||
             pco_ref_get_bits(ditr->dest[0]) != 32 ||
             pco_ref_has_mods_set(ditr->dest[0]) ||
             pco_instr_get_f16(ditr))
            continue;

         unsigned old_chans = pco_ref_get_chans(ditr->dest[0]);
         if (old_chans <= 1 || old_chans > 16)
            continue;

         unsigned count_idx = ditr->op == PCO_OP_DITRP ? 3 : 2;
         pco_ref coeff = ditr->src[1];
         if (!pco_ref_is_imm(ditr->src[count_idx]) ||
             pco_ref_get_imm(ditr->src[count_idx]) != old_chans ||
             !pco_ref_is_reg(coeff) ||
             pco_ref_get_reg_class(coeff) != PCO_REG_CLASS_COEFF ||
             pco_ref_is_idx_reg(coeff) || pco_ref_has_mods_set(coeff) ||
             pco_ref_get_chans(coeff) != old_chans * 4)
            continue;

         unsigned dest_ssa = ditr->dest[0].val;
         bool ok = true;
         unsigned min_ch = old_chans, max_ch = 0;
         unsigned num_comps = 0;

         pco_foreach_ssa_if_in_func (pif, func) {
            if (pif->cond.val == dest_ssa)
               ok = false;
         }
         pco_foreach_instr_in_func (instr, func) {
            if (!ok)
               break;
            pco_foreach_phi_src_in_instr (phi_src, instr) {
               if (pco_ref_is_ssa(phi_src->ref) && phi_src->ref.val == dest_ssa) {
                  ok = false;
                  break;
               }
            }
            pco_foreach_instr_src_ssa (psrc, instr) {
               if (psrc->val != dest_ssa)
                  continue;
               if (instr->op != PCO_OP_COMP || instr->num_dests != 1 ||
                   instr->num_srcs != 2 || psrc != &instr->src[0] ||
                   !pco_ref_is_ssa(instr->dest[0]) ||
                   !pco_ref_is_scalar(instr->dest[0]) ||
                   pco_ref_get_bits(instr->dest[0]) != 32 ||
                   pco_ref_has_mods_set(instr->dest[0]) ||
                   pco_ref_has_mods_set(*psrc) ||
                   !pco_ref_is_imm(instr->src[1]) ||
                   pco_ref_has_mods_set(instr->src[1])) {
                  ok = false;
                  break;
               }
               unsigned ch = pco_ref_get_imm(instr->src[1]);
               if (ch >= old_chans) {
                  ok = false;
                  break;
               }
               min_ch = MIN2(min_ch, ch);
               max_ch = MAX2(max_ch, ch);
               ++num_comps;
            }
         }

         if (!ok || !num_comps || min_ch > max_ch)
            continue;
         unsigned new_chans = max_ch - min_ch + 1;
         if (new_chans >= old_chans)
            continue;
         if (pco_ref_get_coeff(coeff) + (max_ch + 1) * 4 > 256)
            continue;

         ditr->dest[0] = pco_ref_chans(ditr->dest[0], new_chans);
         ditr->src[1] = pco_ref_chans(pco_ref_offset(coeff, min_ch * 4), new_chans * 4);
         ditr->src[count_idx] = pco_ref_val16(new_chans);

         if (new_chans > 1) {
            pco_foreach_instr_in_func (instr, func) {
               if (instr->op != PCO_OP_COMP || !pco_ref_is_ssa(instr->src[0]) ||
                   instr->src[0].val != dest_ssa)
                  continue;
               unsigned ch = pco_ref_get_imm(instr->src[1]);
               instr->src[0] = pco_ref_chans(instr->src[0], new_chans);
               instr->src[1] = pco_ref_val16(ch - min_ch);
            }
         } else {
            pco_foreach_instr_in_func (comp, func) {
               if (comp->op != PCO_OP_COMP || !pco_ref_is_ssa(comp->src[0]) ||
                   comp->src[0].val != dest_ssa)
                  continue;
               unsigned old_ssa = comp->dest[0].val;
               pco_foreach_ssa_if_in_func (pif, func) {
                  if (pif->cond.val == old_ssa)
                     pif->cond.val = dest_ssa;
               }
               pco_foreach_instr_in_func (use, func) {
                  pco_foreach_instr_src_ssa (psrc, use) {
                     if (psrc->val == old_ssa)
                        psrc->val = dest_ssa;
                  }
                  pco_foreach_phi_src_in_instr (phi_src, use) {
                     if (pco_ref_is_ssa(phi_src->ref) && phi_src->ref.val == old_ssa)
                        phi_src->ref.val = dest_ssa;
                  }
               }
               util_dynarray_append(&dead_comps, comp);
            }
         }
         progress = true;
      }
      util_dynarray_foreach (&dead_comps, pco_instr *, pcomp)
         pco_instr_delete(*pcomp);
      util_dynarray_fini(&dead_comps);
   }
   return progress;
}

/* Accept only scalar UBO and literal reads initialized by the draw's PDS. */
static bool pco_is_draw_uniform_word(const pco_common_data *data, pco_ref ref)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_SHARED ||
       pco_ref_get_bits(ref) != 32 || pco_ref_get_chans(ref) != 1 ||
       !pco_ref_mods_are_equal(ref, pco_ref_null()))
      return false;

   const unsigned index = pco_ref_get_reg_index(ref);
   const pco_range literals = data->fs_literals;
   if (index >= literals.start && index - literals.start < literals.count)
      return true;

   for (unsigned i = 0; i < data->num_ubo_preloads; ++i) {
      const pco_ubo_preload *range = &data->ubo_preloads[i];
      if (index >= range->start && index - range->start < range->count)
         return true;
   }

   return false;
}

/* The descriptor PDS uploads each UBO range before launching the
 * secondary USC. Reuse a loaded word only when its sole reader is the
 * product that replaces it and no SHARED write exists in the main shader.
 */
static bool
can_overwrite_product_inputs(const pco_common_data *data, pco_block *block,
                             pco_instr *const *products, const pco_ref *inputs,
                             unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      unsigned word = pco_ref_get_reg_index(inputs[i]);
      bool loaded = false;
      for (unsigned j = 0; j < data->num_ubo_preloads; ++j) {
         const pco_ubo_preload *range = &data->ubo_preloads[j];
         if (word >= range->start && word - range->start < range->count) {
            loaded = true;
            break;
         }
      }
      if (!loaded)
         return false;

      pco_foreach_instr_in_block (instr, block) {
         if (instr == products[i])
            continue;
         pco_foreach_instr_src (src, instr) {
            if ((pco_ref_is_reg(*src) || pco_ref_is_idx_reg(*src)) &&
                pco_ref_get_reg_class(*src) == PCO_REG_CLASS_SHARED &&
                ((pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1) ||
                 pco_refs_are_overlapping_regs(*src, inputs[i])))
               return false;
         }
      }
   }
   return true;
}

static bool pco_extract_uniform_products(pco_shader *shader)
{
   enum { product_count = 3 };
   pco_common_data *data = &shader->data.common;
   const pco_fs_data *fs = &shader->data.fs;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !data->num_ubo_preloads || data->shareds > 128 - product_count ||
       fs->rasterization_samples != 1 || fs->uses.phase_change ||
       shader->nir->info.float_controls_execution_mode ||
       !list_is_singular(&shader->funcs))
      return false;

   pco_func *entry = pco_entrypoint(shader);
   pco_block *block = pco_func_first_block(entry);
   if (!block || !list_is_singular(&entry->body))
      return false;

   pco_instr *products[product_count];
   unsigned count = 0;
   pco_foreach_instr_in_block (instr, block) {
      pco_foreach_instr_dest (dest, instr) {
         if ((pco_ref_is_reg(*dest) || pco_ref_is_idx_reg(*dest)) &&
             pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED)
            return false;
      }

      if (instr->op != PCO_OP_FMUL || !pco_instr_has_default_exec(instr) ||
          pco_instr_get_rpt(instr) != 1 || pco_instr_get_olchk(instr) ||
          pco_instr_get_atom(instr) || pco_instr_get_end(instr) ||
          pco_instr_get_sat(instr) || !pco_ref_is_ssa(instr->dest[0]) ||
          pco_ref_get_chans(instr->dest[0]) != 1 ||
          pco_ref_get_bits(instr->dest[0]) != 32 ||
          !pco_is_draw_uniform_word(data, instr->src[0]) ||
          !pco_is_draw_uniform_word(data, instr->src[1]))
         continue;

      if (count == product_count)
         return false;
      products[count++] = instr;
   }
   if (count != product_count)
      return false;

   pco_ref shared;
   unsigned common_index[product_count];
   unsigned matched = 0;
   for (int slot = 1; slot >= 0; --slot) {
      shared = products[0]->src[slot];
      for (matched = 0; matched < count; ++matched) {
         if (pco_refs_are_equal(products[matched]->src[1], shared, true))
            common_index[matched] = 1;
         else if (pco_refs_are_equal(products[matched]->src[0], shared, true))
            common_index[matched] = 0;
         else
            break;
      }
      if (matched == count)
         break;
   }
   if (matched != count)
      return false;

   const bool shared_rhs = common_index[0] == 1 && common_index[1] == 1 &&
                           common_index[2] == 1;

   pco_ref inputs[product_count];
   for (unsigned i = 0; i < count; ++i)
      inputs[i] = products[i]->src[1 - common_index[i]];
   bool overwrite = can_overwrite_product_inputs(data, block, products,
                                                  inputs, count);

   pco_shader *preamble = pco_shader_create(shader->ctx, shader->nir, shader);
   preamble->is_internal = true;
   pco_func *func = pco_func_create(preamble, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *preamble_block = pco_block_create(func);
   preamble_block->cf_node.parent = &func->cf_node;
   list_addtail(&preamble_block->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(preamble_block));
   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   pco_ref sources[product_count][2];
   pco_ref outputs[product_count];
   for (unsigned i = 0; i < count; ++i) {
      pco_instr *product = products[i];
      sources[i][0] = product->src[0];
      sources[i][1] = product->src[1];
      pco_ref dest = overwrite ? inputs[i] :
         pco_ref_hwreg(data->shareds++, PCO_REG_CLASS_SHARED);
      outputs[i] = dest;

      pco_foreach_instr_in_block (instr, block) {
         pco_foreach_instr_src_ssa (src, instr) {
            if (src->val == product->dest[0].val) {
               src->type = dest.type;
               src->reg_class = dest.reg_class;
               src->val = dest.val;
            }
         }
      }
      pco_instr_delete(product);
   }

   /* SHARED uses S0/S3 and INTL0 uses S1/S4. When the right operand
    * varies, copy each one in turn and keep both FP32 operand positions.
    */
   if (shared_rhs) {
      pco_mbyp(&b, internal, shared);
      pco_fmul_pair(&b, outputs[0], outputs[1],
                    sources[0][0], internal, sources[1][0], internal);
      pco_fmul(&b, outputs[2], sources[2][0], internal, .end = true);
   } else {
      for (unsigned i = 0; i < count; ++i) {
         pco_mbyp(&b, internal, sources[i][1]);
         pco_fmul(&b, outputs[i], sources[i][0], internal, .end = i + 1 == count);
      }
   }

   shader->uniform_preamble = preamble;
   return true;
}

static bool pco_is_coordinate_scale_literal(const pco_common_data *data, pco_ref ref)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_bits(ref) != 32 ||
       !pco_ref_is_scalar(ref) ||
       ref.abs || ref.flr || ref.oneminus || ref.clamp || ref.elem)
      return false;
   if (pco_ref_get_reg_class(ref) == PCO_REG_CLASS_CONST)
      return true;
   if (ref.neg)
      return false;
   const pco_range literals = data->fs_literals;
   return pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SHARED &&
          ref.val >= literals.start && ref.val - literals.start < literals.count;
}

static pco_ref *coordinate_scale_use(pco_block *block, pco_instr *product)
{
   pco_instr *sum = NULL;
   pco_ref *use = NULL;
   pco_foreach_instr_in_block (i, block) {
      pco_foreach_instr_src_ssa (src, i) {
         if (src->val != product->dest[0].val)
            continue;
         if (use || i->op != PCO_OP_FADD || !pco_ref_is_ssa(i->dest[0]))
            return NULL;
         sum = i;
         use = src;
      }
   }
   if (!sum)
      return NULL;

   pco_foreach_instr_in_block (i, block) {
      if (i->op != PCO_OP_VEC || i->num_srcs != 2 || !pco_ref_is_ssa(i->dest[0]))
         continue;
      pco_foreach_instr_src_ssa (src, i) {
         if (src->val != sum->dest[0].val)
            continue;
         pco_foreach_instr_in_block (sample, block)
            if (sample->op == PCO_OP_SMP && pco_ref_is_ssa(sample->src[2]) &&
                sample->src[2].val == i->dest[0].val)
               return use;
      }
   }
   return NULL;
}

/* Preserve separately rounded arithmetic while moving two scales that
 * share the same preloaded coefficient out of the fragment program.
 */
static bool pco_extract_coordinate_scales(pco_shader *shader)
{
   enum { scale_count = 2 };
   pco_common_data *data = &shader->data.common;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       shader->uniform_preamble || !data->num_ubo_preloads ||
       data->shareds > 128 - scale_count || shader->data.fs.rasterization_samples != 1 ||
       shader->data.fs.uses.phase_change || shader->nir->info.float_controls_execution_mode ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183) ||
       !list_is_singular(&shader->funcs))
      return false;

   pco_func *entry = pco_entrypoint(shader);
   pco_block *block = pco_func_first_block(entry);
   if (!block || entry->next_ssa > 1024 || !list_is_singular(&entry->body))
      return false;

   pco_instr *products[scale_count];
   pco_ref *uses[scale_count];
   unsigned count = 0;
   pco_foreach_instr_in_block (i, block) {
      pco_foreach_instr_dest (dest, i)
         if ((pco_ref_is_reg(*dest) || pco_ref_is_idx_reg(*dest)) &&
             pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED)
            return false;
      if (i->op != PCO_OP_FMUL || !pco_instr_has_default_exec(i) ||
          pco_instr_get_rpt(i) != 1 || pco_instr_get_atom(i) ||
          pco_instr_get_end(i) || pco_instr_get_olchk(i) || pco_instr_get_sat(i) ||
          !pco_ref_is_ssa(i->dest[0]) || !pco_ref_is_scalar(i->dest[0]) ||
          pco_ref_get_bits(i->dest[0]) != 32 ||
          !pco_is_coordinate_scale_literal(data, i->src[0]) ||
          pco_is_coordinate_scale_literal(data, i->src[1]) ||
          !pco_is_draw_uniform_word(data, i->src[1]))
         continue;
      pco_ref *use = coordinate_scale_use(block, i);
      if (!use)
         continue;
      if (count == scale_count ||
          (count && !pco_refs_are_equal(i->src[1], products[0]->src[1], true)))
         return false;
      uses[count] = use;
      products[count++] = i;
   }
   if (count != scale_count)
      return false;

   pco_shader *preamble = pco_shader_create(shader->ctx, shader->nir, shader);
   preamble->is_internal = true;
   pco_func *func = pco_func_create(preamble, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *preamble_block = pco_block_create(func);
   preamble_block->cf_node.parent = &func->cf_node;
   list_addtail(&preamble_block->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(preamble_block));
   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   pco_mbyp(&b, internal, products[0]->src[1]);
   for (unsigned i = 0; i < count; ++i) {
      const pco_ref dest = pco_ref_hwreg(data->shareds++, PCO_REG_CLASS_SHARED);
      pco_fmul(&b, dest, products[i]->src[0], internal, .end = i + 1 == count);
      uses[i]->type = dest.type;
      uses[i]->reg_class = dest.reg_class;
      uses[i]->val = dest.val;
      pco_instr_delete(products[i]);
   }

   /* Plain FP32 addition is commutative. The shared bank is available
    * directly at S0, while placing it at S1 would require a TEMP copy.
    */
   pco_foreach_instr_in_block (i, block) {
      if (i->op != PCO_OP_FADD || !pco_ref_is_ssa(i->src[0]) ||
          pco_ref_get_bits(i->src[0]) != 32 || !pco_ref_is_scalar(i->src[0]) ||
          !pco_ref_is_reg(i->src[1]) || !pco_ref_is_scalar(i->src[1]) ||
          pco_ref_get_bits(i->src[1]) != 32 ||
          pco_ref_get_reg_class(i->src[1]) != PCO_REG_CLASS_SHARED ||
          pco_ref_has_mods_set(i->src[0]) || pco_ref_has_mods_set(i->src[1]))
         continue;
      pco_ref vary = i->src[0];
      i->src[0] = i->src[1];
      i->src[1] = vary;
   }
   shader->uniform_preamble = preamble;
   return true;
}

/* The PDS and both USC phases must agree on moved SHARED indices. */
static bool relocate_uniform_word(pco_ref *ref, unsigned start, unsigned end,
                                  unsigned limit, unsigned repeat, bool apply)
{
   if ((!pco_ref_is_reg(*ref) && !pco_ref_is_idx_reg(*ref)) ||
       pco_ref_get_reg_class(*ref) != PCO_REG_CLASS_SHARED)
      return true;

   if (pco_ref_is_idx_reg(*ref) || repeat != 1)
      return false;
   unsigned first = pco_ref_get_reg_index(*ref);
   unsigned words = pco_ref_get_chans(*ref);
   if (first < start)
      return words <= start - first;
   if (first < end || first >= limit || words != 1 || pco_ref_get_bits(*ref) != 32)
      return false;

   if (apply)
      ref->val -= end - start;
   return true;
}

static bool relocate_uniform_words(pco_shader *shader, unsigned start,
                                   unsigned end, unsigned limit, bool apply)
{
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         unsigned repeat = pco_instr_has_rpt(instr) ? pco_instr_get_rpt(instr) : 1;
         pco_foreach_instr_src (src, instr)
            if (!relocate_uniform_word(src, start, end, limit, repeat, apply))
               return false;
         pco_foreach_instr_dest (dest, instr)
            if (!relocate_uniform_word(dest, start, end, limit, repeat, apply))
               return false;
      }
   }
   return true;
}

static void compact_uniform_spill_reservation(pco_shader *shader)
{
   pco_common_data *data = &shader->data.common;
   pco_range spill = data->spill_info;
   pco_range *literals = &data->fs_literals;
   if (!data->num_ubo_preloads || data->spilled_temps ||
       data->scratch_info.count || !spill.count ||
       data->shareds != literals->start + literals->count)
      return;

   const unsigned end = spill.start + spill.count;
   unsigned next = end;
   for (unsigned i = 0; i < data->num_ubo_preloads; ++i) {
      const pco_ubo_preload *range = &data->ubo_preloads[i];
      if (range->start != next)
         return;
      next += range->count;
   }
   if (next != literals->start)
      return;

   pco_shader *preamble = shader->uniform_preamble;
   if (!relocate_uniform_words(shader, spill.start, end, data->shareds, false) ||
       !relocate_uniform_words(preamble, spill.start, end, data->shareds, false))
      return;

   relocate_uniform_words(shader, spill.start, end, data->shareds, true);
   relocate_uniform_words(preamble, spill.start, end, data->shareds, true);
   for (unsigned i = 0; i < data->num_ubo_preloads; ++i)
      data->ubo_preloads[i].start -= spill.count;
   if (shader->data.fs.uniform_inputs.count &&
       shader->data.fs.uniform_inputs.start >= spill.start + spill.count)
      shader->data.fs.uniform_inputs.start -= spill.count;
   if (shader->data.fs.uniform_results.count &&
       shader->data.fs.uniform_results.start >= spill.start + spill.count)
      shader->data.fs.uniform_results.start -= spill.count;
   literals->start -= spill.count;
   data->shareds -= spill.count;
   data->spill_info = (pco_range){ 0 };
}

static bool uniform_program_uses_range(pco_shader *shader, pco_range range)
{
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src (src, instr) {
            if ((!pco_ref_is_reg(*src) && !pco_ref_is_idx_reg(*src)) ||
                pco_ref_get_reg_class(*src) != PCO_REG_CLASS_SHARED)
               continue;
            if (pco_ref_is_idx_reg(*src) || pco_ref_get_bits(*src) != 32 ||
                (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1))
               return true;
            unsigned first = pco_ref_get_reg_index(*src);
            if (first < range.start + range.count &&
                range.start < first + pco_ref_get_chans(*src))
               return true;
         }
      }
   }
   return false;
}

/* The UBO DOUTD still uses the command buffer's descriptor metadata.
 * The separate static descriptor DMA is only needed for USC readers.
 */
static void prune_uniform_descriptor_uploads(pco_shader *shader)
{
   pco_common_data *data = &shader->data.common;
   for (unsigned i = 0; i < data->num_ubo_preloads; ++i) {
      pco_descriptor_set_data *set =
         &data->desc_sets[data->ubo_preloads[i].desc_set];
      if (set->range.count && !set->dynamic_range.count &&
          !uniform_program_uses_range(shader, set->range) &&
          !uniform_program_uses_range(shader->uniform_preamble, set->range))
         set->range.count = 0;
   }
}

static pco_instr *local_ssa_definition(pco_instr *before, pco_ref ref)
{
   assert(pco_ref_is_ssa(ref));
   for (pco_instr *i = pco_prev_instr(before); i; i = pco_prev_instr(i)) {
      pco_foreach_instr_dest_ssa (dest, i)
         if (dest->val == ref.val)
            return i;
   }
   return NULL;
}

static bool is_interpolated_coord(pco_instr *alu, pco_ref src)
{
   pco_instr *comp = local_ssa_definition(alu, src);
   if (!comp || comp->op != PCO_OP_COMP || !pco_ref_is_ssa(comp->src[0]))
      return false;
   const pco_instr *iter = local_ssa_definition(comp, comp->src[0]);
   return iter && (iter->op == PCO_OP_DITR || iter->op == PCO_OP_DITRP);
}

/* Give each sample its own pair of coordinate definitions. Contiguous SSA
 * destinations can coalesce into the sample's input before allocation.
 */
static bool pco_rematerialize_sample_coordinates(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !list_is_singular(&shader->funcs) ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return false;
   pco_func *func = pco_entrypoint(shader);
   if (func->next_ssa > 1024 || !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;
   pco_block *block = pco_func_first_block(func);
   pco_foreach_instr_in_block (i, block) {
      pco_foreach_instr_dest (dest, i)
         if (pco_ref_is_idx_reg(*dest) ||
             (pco_ref_is_reg(*dest) && pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED))
            return false;
   }

   bool progress = false;
   pco_foreach_instr_in_block (sample, block) {
      if (sample->op != PCO_OP_SMP || !pco_instr_has_default_exec(sample) ||
          pco_instr_get_dim(sample) != PCO_DIM_2D || !pco_instr_get_fcnorm(sample) ||
          !pco_ref_is_ssa(sample->src[2]))
         continue;

      pco_instr *vec = pco_prev_instr(sample);
      if (!vec || vec->op != PCO_OP_VEC || vec->num_srcs != 2 ||
          !pco_ref_is_ssa(vec->dest[0]) || vec->dest[0].val != sample->src[2].val)
         continue;
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(vec));
      pco_foreach_instr_src_ssa (coord, vec) {
         pco_instr *alu = local_ssa_definition(vec, *coord);
         if (!alu || alu->op != PCO_OP_FADD ||
             !pco_instr_has_default_exec(alu) || pco_instr_get_rpt(alu) != 1 ||
             pco_instr_get_atom(alu) || pco_instr_get_end(alu) || pco_instr_get_olchk(alu) ||
             pco_ref_get_bits(alu->dest[0]) != 32 || !pco_ref_is_scalar(alu->dest[0]))
            continue;

         bool safe = true;
         pco_foreach_instr_src (src, alu) {
            if (pco_ref_is_ssa(*src)) {
               safe &= is_interpolated_coord(alu, *src);
            } else {
               safe &= pco_ref_is_reg(*src) &&
                       (pco_ref_get_reg_class(*src) == PCO_REG_CLASS_SHARED ||
                        pco_ref_get_reg_class(*src) == PCO_REG_CLASS_CONST);
            }
         }
         if (!safe)
            continue;

         pco_instr *clone = pco_instr_create(func, 1, alu->num_srcs);
         clone->op = alu->op;
         memcpy(clone->mod, alu->mod, sizeof(clone->mod));
         memcpy(clone->src, alu->src, alu->num_srcs * sizeof(*alu->src));
         clone->dest[0] = pco_ref_new_ssa_clone(func, alu->dest[0]);
         coord->val = clone->dest[0].val;
         pco_builder_insert_instr(&b, clone);
         progress = true;
      }
   }
   return progress;
}

static bool pairable_texture_read(const pco_instr *i)
{
   return i->op == PCO_OP_SMP && pco_instr_has_default_exec(i) &&
          pco_ref_is_ssa(i->dest[0]) && pco_instr_get_dim(i) == PCO_DIM_2D &&
          pco_instr_get_fcnorm(i) && !pco_instr_get_atom(i) &&
          !pco_instr_get_olchk(i) && !pco_instr_get_end(i) &&
          !pco_instr_get_wrt(i) && !pco_instr_get_sno(i) &&
          pco_instr_get_sb_mode(i) == PCO_SB_MODE_NONE &&
          pco_instr_get_mcu_cache_mode_ld(i) == PCO_MCU_CACHE_MODE_LD_NORMAL;
}

static bool pure_sample_arithmetic(const pco_instr *i)
{
   switch (i->op) {
   case PCO_OP_MOV: case PCO_OP_MBYP: case PCO_OP_MOVI32:
   case PCO_OP_COMP: case PCO_OP_VEC:
   case PCO_OP_FABS: case PCO_OP_FNEG: case PCO_OP_FADD:
   case PCO_OP_FMUL: case PCO_OP_FMAD:
   case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG: case PCO_OP_FEXP:
   case PCO_OP_MIN: case PCO_OP_MAX:
   case PCO_OP_BCMP: case PCO_OP_BCSEL:
      break;
   default:
      return false;
   }
   if (i->num_dests != 1 || !pco_ref_is_ssa(i->dest[0]) ||
       !pco_instr_has_default_exec(i) ||
       (pco_instr_has_rpt(i) && pco_instr_get_rpt(i) != 1) ||
       (pco_instr_has_atom(i) && pco_instr_get_atom(i)) ||
       (pco_instr_has_olchk(i) && pco_instr_get_olchk(i)) ||
       (pco_instr_has_end(i) && pco_instr_get_end(i)))
      return false;
   pco_foreach_instr_src (src, i) {
      if (!pco_ref_is_ssa(*src) && !pco_ref_is_imm(*src) &&
          !(pco_ref_is_reg(*src) && (pco_ref_get_reg_class(*src) == PCO_REG_CLASS_CONST ||
                                     pco_ref_get_reg_class(*src) == PCO_REG_CLASS_SHARED)))
         return false;
   }
   return true;
}

/* Expose two independent reads before RA assigns physical registers to their
 * coordinates and results. For multi-channel reads, placing second's coord
 * prep after first preserves coalescing of first's result onto first's dead
 * coordinates; for 1-channel reads (which only overwrite one coord word),
 * hoisting second's coord prep before first keeps both coord spans disjoint.
 * The backend still allocates both DRCs and checks physical hazards. */
static bool pair_ssa_texture_reads(pco_shader *shader)
{
   enum { max_ssa = 4096, window = 48, max_coord_prep = 8 };
   if (shader->data.fs.rematerialized_sample_coords)
      return false;
   pco_func *func = native_interpolation_func(shader, false);
   if (!func || func->next_ssa > max_ssa)
      return false;

   pco_instr *first = NULL, *between[window];
   unsigned count = 0;
   bool progress = false;
   pco_foreach_instr_in_func_safe (i, func) {
      if (!pairable_texture_read(i)) {
         if (first && count < window && pure_sample_arithmetic(i))
            between[count++] = i;
         else
            first = NULL;
         continue;
      }
      if (first) {
         BITSET_DECLARE(needed, max_ssa);
         BITSET_ZERO(needed);
         pco_foreach_instr_src_ssa (src, i)
            BITSET_SET(needed, src->val);
         bool move[window];
         unsigned move_count = 0;
         bool consumes_first = false;
         for (unsigned n = count; n-- > 0;) {
            pco_instr *alu = between[n];
            move[n] = BITSET_TEST(needed, alu->dest[0].val);
            if (move[n])
               ++move_count;
            pco_foreach_instr_src_ssa (src, alu) {
               if (move[n])
                  BITSET_SET(needed, src->val);
               else if (src->val == first->dest[0].val)
                  consumes_first = true;
            }
         }
         if (!BITSET_TEST(needed, first->dest[0].val)) {
            bool single_chan = pco_ref_get_chans(first->dest[0]) == 1;
            if (single_chan && move_count > 0 && move_count <= max_coord_prep) {
               struct list_head *before_first = first->link.prev;
               for (unsigned n = 0; n < count; ++n) {
                  if (move[n]) {
                     list_del(&between[n]->link);
                     list_add(&between[n]->link, before_first);
                     before_first = &between[n]->link;
                  }
               }
               list_del(&i->link);
               list_add(&i->link, &first->link);
               progress = true;
            } else if (consumes_first) {
               pco_instr *after = first;
               for (unsigned n = 0; n < count; ++n) {
                  if (move[n]) {
                     list_del(&between[n]->link);
                     list_add(&between[n]->link, &after->link);
                     after = between[n];
                  }
               }
               list_del(&i->link);
               list_add(&i->link, &after->link);
               progress = true;
            }
            first = NULL;
            continue;
         }
      }
      first = i;
      count = 0;
   }
   return progress;
}

struct uniform_value {
   pco_instr *instruction;
   pco_instr *trig[3]; /* Optional fred.a, fred.b, fsinc feeding psel_trig */
   pco_ref secondary;
   bool exported;
};

static bool vertex_uniform_alu(const pco_instr *i, const struct uniform_value *values,
                               unsigned input_words, pco_range literals)
{
   switch (i->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
      break;
   default:
      return false;
   }
   if (!pco_instr_has_default_exec(i) || pco_instr_get_rpt(i) != 1 ||
       pco_instr_get_end(i) || pco_instr_get_atom(i) || pco_instr_get_olchk(i) ||
       i->num_dests != 1 || !pco_ref_is_ssa(i->dest[0]) ||
       !pco_ref_is_scalar(i->dest[0]) || pco_ref_get_bits(i->dest[0]) != 32)
      return false;
   pco_foreach_instr_src (src, i) {
      if (!pco_ref_is_scalar(*src) || pco_ref_get_bits(*src) != 32)
         return false;
      if (pco_ref_is_ssa(*src) && values[src->val].instruction)
         continue;
      if (pco_ref_is_reg(*src) &&
          (pco_ref_get_reg_class(*src) == PCO_REG_CLASS_CONST ||
           (pco_ref_get_reg_class(*src) == PCO_REG_CLASS_SHARED &&
            (src->val < input_words ||
             (literals.count && src->val >= literals.start &&
              src->val < literals.start + literals.count)))))
         continue;
      return false;
   }
   return true;
}

/* Keep the original USC operations and operand modifiers, including fused
 * operations and hardware reciprocal square root. Only the values crossing
 * into the per-vertex computation need new common-store words. */
static bool extract_vertex_uniform_math(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_VERTEX || shader->is_internal ||
       !shader->data.vs.uniform_input_words || !list_is_singular(&shader->funcs) ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return false;
   pco_func *main = pco_entrypoint(shader);
   if (!list_is_singular(&main->body) || main->next_ssa > 2048 ||
       pco_cf_node_head(&main->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;
   pco_block *block = pco_func_first_block(main);
   struct uniform_value *values = rzalloc_array(NULL, struct uniform_value, main->next_ssa);
   if (!values)
      return false;
   unsigned operations = 0, outputs = 0;
   pco_foreach_instr_in_block (i, block) {
      pco_foreach_instr_dest (dest, i) {
         if (pco_ref_is_idx_reg(*dest) ||
             (pco_ref_is_reg(*dest) && pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED))
            goto skip;
      }
      if (vertex_uniform_alu(i, values, shader->data.vs.uniform_input_words,
                             shader->data.common.fs_literals)) {
         values[i->dest[0].val].instruction = i;
         ++operations;
      } else {
         pco_foreach_instr_src_ssa (src, i) {
            struct uniform_value *value = &values[src->val];
            if (value->instruction && !value->exported) {
               value->exported = true;
               ++outputs;
            }
         }
      }
   }
   /* Bound secondary-program register pressure and reserve the finite
    * common store only when several scalar operations share each result. */
   unsigned first = shader->data.common.shareds;
   if (operations < 8 || operations > 64 || outputs == 0 ||
       operations < 2 * outputs || first + outputs > 128)
      goto skip;

   pco_shader *pre = pco_shader_create(shader->ctx, shader->nir, shader);
   if (!pre)
      goto skip;
   pre->is_internal = true;
   pre->data.vs.writes_uvs_inputs = true; /* No vertex emission from a secondary task. */
   pco_func *func = pco_func_create(pre, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *work = pco_block_create(func);
   work->cf_node.parent = &func->cf_node;
   list_addtail(&work->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(work));
   unsigned word = first;
   pco_foreach_instr_in_block (i, block) {
      if (i->num_dests != 1 || !pco_ref_is_ssa(i->dest[0]))
         continue;
      struct uniform_value *v = &values[i->dest[0].val];
      if (v->instruction != i)
         continue;
      pco_instr *copy = pco_instr_create(func, 1, i->num_srcs);
      copy->op = i->op;
      memcpy(copy->mod, i->mod, sizeof(copy->mod));
      memcpy(copy->src, i->src, i->num_srcs * sizeof(*i->src));
      pco_foreach_instr_src_ssa (src, copy)
         src->val = values[src->val].secondary.val;
      v->secondary = copy->dest[0] = pco_ref_new_ssa_clone(func, i->dest[0]);
      pco_builder_insert_instr(&b, copy);
      if (v->exported)
         pco_mov(&b, pco_ref_hwreg(word++, PCO_REG_CLASS_SHARED), v->secondary);
   }
   pco_pre_ra_legalize(pre);
   pco_ra(pre);
   if (pre->ra_failed || pre->data.common.spilled_temps || pre->data.common.temps > 32) {
      ralloc_free(pre);
      goto skip;
   }
   pco_post_ra_legalize(pre);
   pco_end(pre);

   word = first;
   pco_foreach_instr_in_block_safe (i, block) {
      if (i->num_dests != 1 || !pco_ref_is_ssa(i->dest[0]))
         continue;
      struct uniform_value *v = &values[i->dest[0].val];
      if (v->instruction != i)
         continue;
      if (v->exported) {
         pco_builder at = pco_builder_create(main, pco_cursor_before_instr(i));
         pco_mov(&at, i->dest[0], pco_ref_hwreg(word++, PCO_REG_CLASS_SHARED));
      }
      pco_instr_delete(i);
   }
   assert(word == first + outputs);
   shader->uniform_preamble = pre;
   shader->data.vs.uniform_results = (pco_range){.start = first, .count = outputs};
   shader->data.vs.uniform_preamble_temps = pre->data.common.temps;
   shader->data.common.shareds = word;
   ralloc_free(values);
   return true;

skip:
   ralloc_free(values);
   return false;
}

static bool fragment_uniform_alu(const pco_instr *i, const struct uniform_value *values,
                                 pco_range inputs, pco_range literals,
                                 bool *is_sfu, bool *is_dual_shared)
{
   bool sfu = false;
   switch (i->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FNEG:
   case PCO_OP_FABS:
   case PCO_OP_FSIGN:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_BCMP:
   case PCO_OP_SCMP:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
      break;
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FLOG:
   case PCO_OP_FEXP:
      sfu = true;
      break;
   default:
      return false;
   }
   if (!pco_instr_has_default_exec(i) ||
       (pco_instr_has_rpt(i) && pco_instr_get_rpt(i) != 1) ||
       (pco_instr_has_end(i) && pco_instr_get_end(i)) ||
       (pco_instr_has_atom(i) && pco_instr_get_atom(i)) ||
       (pco_instr_has_olchk(i) && pco_instr_get_olchk(i)) ||
       i->num_dests != 1 || !pco_ref_is_ssa(i->dest[0]) ||
       !pco_ref_is_scalar(i->dest[0]) || pco_ref_get_bits(i->dest[0]) != 32 ||
       pco_ref_has_mods_set(i->dest[0]))
      return false;

   unsigned shared_srcs = 0;
   pco_foreach_instr_src (src, i) {
      if (pco_ref_is_idx_reg(*src) || !pco_ref_is_scalar(*src) ||
          pco_ref_get_bits(*src) != 32)
         return false;
      if (pco_ref_is_ssa(*src) && values[src->val].instruction)
         continue;
      if (pco_ref_is_reg(*src)) {
         enum pco_reg_class cls = pco_ref_get_reg_class(*src);
         if (cls == PCO_REG_CLASS_CONST)
            continue;
         if (cls == PCO_REG_CLASS_SHARED &&
             ((inputs.count && src->val >= inputs.start &&
               src->val - inputs.start < inputs.count) ||
              (literals.count && src->val >= literals.start &&
               src->val - literals.start < literals.count))) {
            ++shared_srcs;
            continue;
         }
      }
      return false;
   }
   *is_sfu = sfu;
   *is_dual_shared = shared_srcs >= 2;
   return true;
}

/* Reassociate uniform-multiplied scalar chains: sh_a * (sh_b * x) -> (sh_a * sh_b) * x
 * when every use of (sh_b * x) is a uniform multiply and default FP controls apply.
 * The newly exposed pure-uniform products are then hoisted by extract_fragment_uniform_math,
 * deleting the inner per-pixel multiply and freeing live temporaries.
 */
static bool fragment_uniform_operand_ex(pco_ref ref, const struct uniform_value *values,
                                        unsigned nssa, pco_range inputs,
                                        pco_range literals, bool allow_sign_abs)
{
   if (pco_ref_is_idx_reg(ref) || !pco_ref_is_scalar(ref) ||
       pco_ref_get_bits(ref) != 32)
      return false;
   if (allow_sign_abs) {
      if (ref.flr || ref.clamp || ref.oneminus || ref.elem)
         return false;
   } else if (pco_ref_has_mods_set(ref)) {
      return false;
   }
   if (pco_ref_is_ssa(ref))
      return ref.val < nssa && values[ref.val].instruction != NULL;
   if (!pco_ref_is_reg(ref))
      return false;
   enum pco_reg_class cls = pco_ref_get_reg_class(ref);
   if (cls == PCO_REG_CLASS_CONST)
      return true;
   if (cls == PCO_REG_CLASS_SHARED) {
      return (inputs.count && ref.val >= inputs.start &&
              ref.val - inputs.start < inputs.count) ||
             (literals.count && ref.val >= literals.start &&
              ref.val - literals.start < literals.count);
   }
   return false;
}

static bool fragment_uniform_operand(pco_ref ref, const struct uniform_value *values,
                                     unsigned nssa, pco_range inputs,
                                     pco_range literals)
{
   return fragment_uniform_operand_ex(ref, values, nssa, inputs, literals, false);
}

static bool fragment_uniform_operand_mods(pco_ref ref, const struct uniform_value *values,
                                          unsigned nssa, pco_range inputs,
                                          pco_range literals)
{
   return fragment_uniform_operand_ex(ref, values, nssa, inputs, literals, true);
}

static bool plain_scalar_fmul(const pco_instr *i)
{
   return i->op == PCO_OP_FMUL && pco_instr_has_default_exec(i) &&
          (!pco_instr_has_rpt(i) || pco_instr_get_rpt(i) == 1) &&
          (!pco_instr_has_end(i) || !pco_instr_get_end(i)) &&
          (!pco_instr_has_atom(i) || !pco_instr_get_atom(i)) &&
          (!pco_instr_has_olchk(i) || !pco_instr_get_olchk(i)) &&
          (!pco_instr_has_sat(i) || !pco_instr_get_sat(i)) &&
          i->num_dests == 1 && i->num_srcs == 2 &&
          pco_ref_is_ssa(i->dest[0]) && pco_ref_is_scalar(i->dest[0]) &&
          pco_ref_get_bits(i->dest[0]) == 32 &&
          !pco_ref_has_mods_set(i->dest[0]);
}

static bool plain_scalar_fadd(const pco_instr *i)
{
   return i->op == PCO_OP_FADD && pco_instr_has_default_exec(i) &&
          (!pco_instr_has_rpt(i) || pco_instr_get_rpt(i) == 1) &&
          (!pco_instr_has_end(i) || !pco_instr_get_end(i)) &&
          (!pco_instr_has_atom(i) || !pco_instr_get_atom(i)) &&
          (!pco_instr_has_olchk(i) || !pco_instr_get_olchk(i)) &&
          (!pco_instr_has_sat(i) || !pco_instr_get_sat(i)) &&
          i->num_dests == 1 && i->num_srcs == 2 &&
          pco_ref_is_ssa(i->dest[0]) && pco_ref_is_scalar(i->dest[0]) &&
          pco_ref_get_bits(i->dest[0]) == 32 &&
          !pco_ref_has_mods_set(i->dest[0]);
}

static bool plain_scalar_fmad(const pco_instr *i)
{
   return i->op == PCO_OP_FMAD && pco_instr_has_default_exec(i) &&
          (!pco_instr_has_rpt(i) || pco_instr_get_rpt(i) == 1) &&
          (!pco_instr_has_end(i) || !pco_instr_get_end(i)) &&
          (!pco_instr_has_atom(i) || !pco_instr_get_atom(i)) &&
          (!pco_instr_has_olchk(i) || !pco_instr_get_olchk(i)) &&
          (!pco_instr_has_sat(i) || !pco_instr_get_sat(i)) &&
          (!pco_instr_has_lp(i) || !pco_instr_get_lp(i)) &&
          i->num_dests == 1 && i->num_srcs == 3 &&
          pco_ref_is_ssa(i->dest[0]) && pco_ref_is_scalar(i->dest[0]) &&
          pco_ref_get_bits(i->dest[0]) == 32 &&
          !pco_ref_has_mods_set(i->dest[0]);
}

static pco_instr *match_fragment_uniform_trig(pco_instr *i0,
                                              const struct uniform_value *values,
                                              const unsigned *ssa_uses,
                                              unsigned nssa,
                                              pco_range inputs,
                                              pco_range literals);

/* Split fmad(u_a, u_b, x) into fmul(u_a, u_b) + x when both multiplicative
 * inputs are draw-uniform and x is per-pixel, so u_a * u_b hoists into the
 * fragment preamble and adjacent uniform offsets can reassociate and fold.
 */
static bool split_fragment_uniform_fmads(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       shader->uniform_preamble || !shader->data.fs.uniform_inputs.count ||
       shader->data.fs.uses.phase_change ||
       shader->data.fs.rasterization_samples != 1 ||
       shader->nir->info.float_controls_execution_mode ||
       !list_is_singular(&shader->funcs) ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return false;

   pco_func *main = pco_entrypoint(shader);
   if (main->next_ssa > 2048 || list_is_empty(&main->body) ||
       pco_cf_node_head(&main->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;

   unsigned nssa = main->next_ssa;
   struct uniform_value *values = rzalloc_array(NULL, struct uniform_value, nssa);
   unsigned *ssa_uses = rzalloc_array(values, unsigned, nssa);
   if (!values || !ssa_uses) {
      ralloc_free(values);
      return false;
   }

   bool abort_pass = false;
   pco_foreach_instr_in_func (i, main) {
      pco_foreach_instr_dest (dest, i) {
         if (pco_ref_is_idx_reg(*dest) ||
             (pco_ref_is_reg(*dest) &&
              pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED)) {
            abort_pass = true;
            break;
         }
      }
      if (abort_pass)
         break;
      pco_foreach_instr_src_ssa (src, i) {
         if (src->val < nssa)
            ssa_uses[src->val]++;
      }
      pco_foreach_phi_src_in_instr (ps, i) {
         if (pco_ref_is_ssa(ps->ref) && ps->ref.val < nssa)
            ssa_uses[ps->ref.val]++;
      }
   }
   pco_foreach_if_in_func (pif, main) {
      if (pco_ref_is_ssa(pif->cond) && pif->cond.val < nssa)
         ssa_uses[pif->cond.val]++;
   }
   if (abort_pass) {
      ralloc_free(values);
      return false;
   }

   unsigned existing_ops = 0, existing_outputs = 0;
   pco_foreach_block_in_func (blk, main) {
      pco_foreach_instr_in_block (i, blk) {
         pco_instr *trig_end = match_fragment_uniform_trig(
            i, values, ssa_uses, nssa,
            shader->data.fs.uniform_inputs, shader->data.common.fs_literals);
         if (trig_end) {
            values[trig_end->dest[0].val].instruction = trig_end;
            existing_ops += 4;
            i = trig_end;
            continue;
         }
         bool is_sfu = false, is_dual = false;
         if (fragment_uniform_alu(i, values, shader->data.fs.uniform_inputs,
                                  shader->data.common.fs_literals,
                                  &is_sfu, &is_dual)) {
            values[i->dest[0].val].instruction = i;
            ++existing_ops;
         } else {
            pco_foreach_instr_src_ssa (src, i) {
               if (src->val < nssa && values[src->val].instruction &&
                   !values[src->val].exported) {
                  values[src->val].exported = true;
                  ++existing_outputs;
               }
            }
         }
      }
   }

   const pco_range uin = shader->data.fs.uniform_inputs;
   const pco_range ulit = shader->data.common.fs_literals;
   unsigned budget_shared = shader->data.common.shareds + existing_outputs < 128 ?
      128 - (shader->data.common.shareds + existing_outputs) : 0;
   unsigned budget_ops = existing_ops < 64 ? 64 - existing_ops : 0;
   unsigned budget = MIN2(budget_shared, budget_ops);
   bool progress = false;

   pco_foreach_block_in_func (blk, main) {
      pco_foreach_instr_in_block_safe (i, blk) {
         if (!budget || !plain_scalar_fmad(i))
            continue;
         if (!fragment_uniform_operand_mods(i->src[0], values, nssa, uin, ulit) ||
             !fragment_uniform_operand_mods(i->src[1], values, nssa, uin, ulit) ||
             fragment_uniform_operand_mods(i->src[2], values, nssa, uin, ulit))
            continue;
         pco_ref x = i->src[2];
         if (!pco_ref_is_ssa(x) || !pco_ref_is_scalar(x) || pco_ref_get_bits(x) != 32 ||
             x.flr || x.clamp || x.oneminus || x.elem)
            continue;

         pco_ref a = i->src[0], b_op = i->src[1];
         if (b_op.neg) {
            if (a.flr)
               continue;
            a.neg = !a.neg;
            b_op.neg = false;
         }
         pco_builder b_i = pco_builder_create(main, pco_cursor_before_instr(i));
         pco_ref prod = pco_ref_new_ssa32(main);
         pco_fmul(&b_i, prod, a, b_op);
         pco_fadd(&b_i, i->dest[0], x, prod);
         pco_instr_delete(i);
         --budget;
         progress = true;
      }
   }

   ralloc_free(values);
   return progress;
}

static bool reassociate_fragment_uniform_muls(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       shader->uniform_preamble || !shader->data.fs.uniform_inputs.count ||
       shader->data.fs.uses.phase_change ||
       shader->data.fs.rasterization_samples != 1 ||
       shader->nir->info.float_controls_execution_mode ||
       !list_is_singular(&shader->funcs) ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return false;

   pco_func *main = pco_entrypoint(shader);
   if (main->next_ssa > 2048 || list_is_empty(&main->body) ||
       pco_cf_node_head(&main->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;

   pco_block *entry_block = pco_func_first_block(main);
   unsigned nssa = main->next_ssa;
   struct uniform_value *values = rzalloc_array(NULL, struct uniform_value, nssa);
   pco_instr **defs = rzalloc_array(NULL, pco_instr *, nssa);
   unsigned *use_count = rzalloc_array(NULL, unsigned, nssa);
   unsigned *ufmul_uses = rzalloc_array(NULL, unsigned, nssa);
   unsigned *ufadd_uses = rzalloc_array(NULL, unsigned, nssa);
   if (!values || !defs || !use_count || !ufmul_uses || !ufadd_uses) {
      ralloc_free(values);
      ralloc_free(defs);
      ralloc_free(use_count);
      ralloc_free(ufmul_uses);
      ralloc_free(ufadd_uses);
      return false;
   }

   unsigned existing_ops = 0, existing_outputs = 0;
   bool abort_pass = false;
   bool progress = false;
   pco_foreach_instr_in_func (i, main) {
      pco_foreach_instr_dest (dest, i) {
         if (pco_ref_is_idx_reg(*dest) ||
             (pco_ref_is_reg(*dest) &&
              pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED)) {
            abort_pass = true;
            break;
         }
      }
      if (abort_pass)
         break;
   }
   if (abort_pass)
      goto done;

   pco_foreach_block_in_func (blk, main) {
      pco_foreach_instr_in_block (i, blk) {
         pco_foreach_instr_dest (dest, i) {
            if (pco_ref_is_ssa(*dest) && dest->val < nssa)
               defs[dest->val] = i;
         }

         bool is_sfu = false, is_dual = false;
         if (fragment_uniform_alu(i, values, shader->data.fs.uniform_inputs,
                                  shader->data.common.fs_literals,
                                  &is_sfu, &is_dual)) {
            values[i->dest[0].val].instruction = i;
            ++existing_ops;
         } else {
            pco_foreach_instr_src_ssa (src, i) {
               if (src->val < nssa && values[src->val].instruction &&
                   !values[src->val].exported) {
                  values[src->val].exported = true;
                  ++existing_outputs;
               }
            }
         }
      }
   }

   const pco_range uin = shader->data.fs.uniform_inputs;
   const pco_range ulit = shader->data.common.fs_literals;
   pco_foreach_instr_in_func (i, main) {
      pco_foreach_instr_src_ssa (src, i) {
         if (src->val < nssa)
            ++use_count[src->val];
      }
      if (i->parent_block == entry_block && plain_scalar_fmul(i)) {
         for (unsigned s = 0; s < 2; ++s) {
            pco_ref v = i->src[s], u = i->src[1 - s];
            if (pco_ref_is_ssa(v) && v.val < nssa && !pco_ref_has_mods_set(v) &&
                !values[v.val].instruction &&
                fragment_uniform_operand(u, values, nssa, uin, ulit)) {
               ++ufmul_uses[v.val];
               break;
            }
         }
      }
      if (plain_scalar_fadd(i)) {
         for (unsigned s = 0; s < 2; ++s) {
            pco_ref v = i->src[s], u = i->src[1 - s];
            if (pco_ref_is_ssa(v) && v.val < nssa &&
                !v.abs && !v.flr && !v.clamp && !v.oneminus && !v.elem &&
                !values[v.val].instruction &&
                fragment_uniform_operand_mods(u, values, nssa, uin, ulit)) {
               ++ufadd_uses[v.val];
               break;
            }
         }
      }
   }
   pco_foreach_if_in_func (pif, main) {
      if (pco_ref_is_ssa(pif->cond) && pif->cond.val < nssa)
         ++use_count[pif->cond.val];
   }
   pco_foreach_instr_in_func (i, main) {
      pco_foreach_phi_src_in_instr (ps, i) {
         if (pco_ref_is_ssa(ps->ref) && ps->ref.val < nssa)
            ++use_count[ps->ref.val];
      }
   }

   unsigned budget_shared = shader->data.common.shareds + existing_outputs < 128 ?
      128 - (shader->data.common.shareds + existing_outputs) : 0;
   unsigned budget_ops = existing_ops < 64 ? 64 - existing_ops : 0;
   unsigned budget = MIN2(budget_shared, budget_ops);

   pco_foreach_instr_in_block_safe (m, entry_block) {
      if (!plain_scalar_fmul(m))
         continue;
      unsigned id = m->dest[0].val;
      if (id >= nssa || values[id].instruction || !use_count[id] ||
          ufmul_uses[id] != use_count[id] || use_count[id] > budget)
         continue;

      int u_slot = -1;
      for (unsigned s = 0; s < 2; ++s) {
         pco_ref cand_u = m->src[s], cand_x = m->src[1 - s];
         if (fragment_uniform_operand(cand_u, values, nssa, uin, ulit) &&
             pco_ref_is_ssa(cand_x) && cand_x.val < nssa &&
             !values[cand_x.val].instruction &&
             pco_ref_is_scalar(cand_x) && pco_ref_get_bits(cand_x) == 32 &&
             !pco_ref_has_mods_set(cand_x)) {
            u_slot = (int)s;
            break;
         }
      }
      if (u_slot < 0)
         continue;

      pco_ref u1 = m->src[u_slot];
      pco_ref x = m->src[1 - u_slot];

      pco_foreach_instr_in_block (user, entry_block) {
         if (!plain_scalar_fmul(user))
            continue;
         int m_slot = -1;
         if (pco_ref_is_ssa(user->src[0]) && user->src[0].val == id)
            m_slot = 0;
         else if (pco_ref_is_ssa(user->src[1]) && user->src[1].val == id)
            m_slot = 1;
         if (m_slot < 0)
            continue;

         pco_ref u2 = user->src[1 - m_slot];
         pco_builder b = pco_builder_create(main, pco_cursor_before_instr(user));
         pco_ref prod = pco_ref_new_ssa32(main);
         pco_fmul(&b, prod, u2, u1);
         user->src[0] = prod;
         user->src[1] = x;
      }
      budget -= use_count[id];
      pco_instr_delete(m);
      progress = true;
   }

   /* Distribute a uniform multiply over a single-use affine fadd(x, u_b) or
    * fmad(u_a, x, u_b) in the entry block so the uniform products hoist into
    * the fragment preamble and the per-pixel path collapses to a single fmad.
    */
   pco_foreach_instr_in_block_safe (user, entry_block) {
      if (!plain_scalar_fmul(user) || budget < 1)
         continue;
      int u_slot = -1;
      for (unsigned s = 0; s < 2; ++s) {
         pco_ref cand_u = user->src[s], cand_v = user->src[1 - s];
         if (fragment_uniform_operand(cand_u, values, nssa, uin, ulit) &&
             pco_ref_is_ssa(cand_v) && cand_v.val < nssa &&
             !pco_ref_has_mods_set(cand_v) && !values[cand_v.val].instruction &&
             use_count[cand_v.val] == 1 && defs[cand_v.val] &&
             defs[cand_v.val]->parent_block == entry_block) {
            u_slot = (int)s;
            break;
         }
      }
      if (u_slot < 0)
         continue;

      pco_ref u = user->src[u_slot];
      pco_instr *inner = defs[user->src[1 - u_slot].val];
      if (plain_scalar_fadd(inner) && budget >= 1) {
         int ub_slot = -1;
         for (unsigned s = 0; s < 2; ++s) {
            pco_ref cand_ub = inner->src[s], cand_x = inner->src[1 - s];
            if (fragment_uniform_operand(cand_ub, values, nssa, uin, ulit) &&
                pco_ref_is_ssa(cand_x) && cand_x.val < nssa &&
                !values[cand_x.val].instruction &&
                pco_ref_is_scalar(cand_x) && pco_ref_get_bits(cand_x) == 32 &&
                !pco_ref_has_mods_set(cand_x)) {
               ub_slot = (int)s;
               break;
            }
         }
         if (ub_slot < 0)
            continue;

         pco_ref ub = inner->src[ub_slot];
         pco_ref x = inner->src[1 - ub_slot];
         pco_builder b = pco_builder_create(main, pco_cursor_before_instr(user));
         pco_ref prod_b = pco_ref_new_ssa32(main);
         pco_fmul(&b, prod_b, u, ub);
         pco_fmad(&b, user->dest[0], u, x, prod_b);
         defs[inner->dest[0].val] = NULL;
         use_count[inner->dest[0].val] = 0;
         if (user->dest[0].val < nssa)
            defs[user->dest[0].val] = NULL;
         pco_instr_delete(user);
         pco_instr_delete(inner);
         budget -= 1;
         progress = true;
      } else if (plain_scalar_fmad(inner) && budget >= 2) {
         pco_ref ub = inner->src[2];
         if (!fragment_uniform_operand(ub, values, nssa, uin, ulit))
            continue;
         int ua_slot = -1;
         for (unsigned s = 0; s < 2; ++s) {
            pco_ref cand_ua = inner->src[s], cand_x = inner->src[1 - s];
            if (fragment_uniform_operand(cand_ua, values, nssa, uin, ulit) &&
                pco_ref_is_ssa(cand_x) && cand_x.val < nssa &&
                !values[cand_x.val].instruction &&
                pco_ref_is_scalar(cand_x) && pco_ref_get_bits(cand_x) == 32 &&
                !pco_ref_has_mods_set(cand_x)) {
               ua_slot = (int)s;
               break;
            }
         }
         if (ua_slot < 0)
            continue;

         pco_ref ua = inner->src[ua_slot];
         pco_ref x = inner->src[1 - ua_slot];
         pco_builder b = pco_builder_create(main, pco_cursor_before_instr(user));
         pco_ref prod_a = pco_ref_new_ssa32(main);
         pco_ref prod_b = pco_ref_new_ssa32(main);
         pco_fmul(&b, prod_a, u, ua);
         pco_fmul(&b, prod_b, u, ub);
         pco_fmad(&b, user->dest[0], prod_a, x, prod_b);
         defs[inner->dest[0].val] = NULL;
         use_count[inner->dest[0].val] = 0;
         if (user->dest[0].val < nssa)
            defs[user->dest[0].val] = NULL;
         pco_instr_delete(user);
         pco_instr_delete(inner);
         budget -= 2;
         progress = true;
      }
   }

   /* Reassociate fadd(fadd(x, u1), u2) -> fadd(x, fadd(u1, u2)) whenever every
    * use of the inner fadd is a uniform fadd (single-use in any block, or
    * multi-use from the entry block), deleting the inner per-pixel add and
    * hoisting the uniform offset sums into the fragment preamble. */
   pco_foreach_block_in_func (blk, main) {
      pco_foreach_instr_in_block_safe (inner, blk) {
         if (!plain_scalar_fadd(inner))
            continue;
         unsigned id = inner->dest[0].val;
         if (id >= nssa || values[id].instruction || !use_count[id] ||
             ufadd_uses[id] != use_count[id] || use_count[id] > budget)
            continue;
         if (blk != entry_block && use_count[id] != 1)
            continue;

         int u1_slot = -1;
         for (unsigned s = 0; s < 2; ++s) {
            pco_ref cand_u1 = inner->src[s], cand_x = inner->src[1 - s];
            if (fragment_uniform_operand_mods(cand_u1, values, nssa, uin, ulit) &&
                pco_ref_is_ssa(cand_x) && cand_x.val < nssa &&
                !values[cand_x.val].instruction &&
                pco_ref_is_scalar(cand_x) && pco_ref_get_bits(cand_x) == 32 &&
                !cand_x.flr && !cand_x.clamp && !cand_x.oneminus && !cand_x.elem) {
               u1_slot = (int)s;
               break;
            }
         }
         if (u1_slot < 0)
            continue;

         /* Verify every user is a valid plain_scalar_fadd in an eligible block. */
         unsigned found_users = 0;
         pco_foreach_instr_in_func (user, main) {
            if (!plain_scalar_fadd(user))
               continue;
            int v_slot = -1;
            for (unsigned s = 0; s < 2; ++s) {
               if (pco_ref_is_ssa(user->src[s]) && user->src[s].val == id) {
                  v_slot = (int)s;
                  break;
               }
            }
            if (v_slot < 0)
               continue;
            if (blk != entry_block && user->parent_block != blk) {
               found_users = UINT_MAX;
               break;
            }
            pco_ref v = user->src[v_slot];
            pco_ref u2 = user->src[1 - v_slot];
            if (v.abs || v.flr || v.clamp || v.oneminus || v.elem ||
                !fragment_uniform_operand_mods(u2, values, nssa, uin, ulit)) {
               found_users = UINT_MAX;
               break;
            }
            pco_ref u1_chk = inner->src[u1_slot];
            pco_ref x_chk = inner->src[1 - u1_slot];
            if (v.neg && (u1_chk.flr || x_chk.flr)) {
               found_users = UINT_MAX;
               break;
            }
            bool u1_s0_only = (u1_chk.neg ^ v.neg) || u1_chk.flr;
            bool u2_s0_only = u2.neg || u2.flr;
            if (u1_s0_only && u2_s0_only) {
               found_users = UINT_MAX;
               break;
            }
            ++found_users;
         }
         if (found_users != use_count[id])
            continue;

         pco_ref u1_base = inner->src[u1_slot];
         pco_ref x_base = inner->src[1 - u1_slot];
         pco_foreach_block_in_func (ublk, main) {
            pco_foreach_instr_in_block_safe (user, ublk) {
               if (!plain_scalar_fadd(user))
                  continue;
               int v_slot = -1;
               for (unsigned s = 0; s < 2; ++s) {
                  if (pco_ref_is_ssa(user->src[s]) && user->src[s].val == id) {
                     v_slot = (int)s;
                     break;
                  }
               }
               if (v_slot < 0)
                  continue;
               pco_ref v = user->src[v_slot];
               pco_ref u2 = user->src[1 - v_slot];
               pco_ref u1 = u1_base;
               pco_ref x = x_base;
               if (v.neg) {
                  u1.neg = !u1.neg;
                  x.neg = !x.neg;
               }
               pco_builder b = pco_builder_create(main, pco_cursor_before_instr(user));
               pco_ref u_sum = pco_ref_new_ssa32(main);
               if (u2.neg || u2.flr)
                  pco_fadd(&b, u_sum, u2, u1);
               else
                  pco_fadd(&b, u_sum, u1, u2);
               user->src[0] = x;
               user->src[1] = u_sum;
            }
         }
         budget -= use_count[id];
         defs[id] = NULL;
         use_count[id] = 0;
         pco_instr_delete(inner);
         progress = true;
      }
   }

done:
   ralloc_free(values);
   ralloc_free(defs);
   ralloc_free(use_count);
   ralloc_free(ufmul_uses);
   ralloc_free(ufadd_uses);
   return progress;
}

static bool pco_instr_plain_uniform_trig(const pco_instr *i)
{
   return pco_instr_has_default_exec(i) &&
          (!pco_instr_has_rpt(i) || pco_instr_get_rpt(i) == 1) &&
          (!pco_instr_has_end(i) || !pco_instr_get_end(i)) &&
          (!pco_instr_has_atom(i) || !pco_instr_get_atom(i)) &&
          (!pco_instr_has_olchk(i) || !pco_instr_get_olchk(i));
}

static pco_instr *match_fragment_uniform_trig(pco_instr *i0,
                                              const struct uniform_value *values,
                                              const unsigned *ssa_uses,
                                              unsigned nssa,
                                              pco_range inputs,
                                              pco_range literals)
{
   if (i0->op != PCO_OP_FRED ||
       pco_instr_get_fred_part(i0) != PCO_FRED_PART_A ||
       !pco_instr_plain_uniform_trig(i0) ||
       i0->num_dests < 2 || i0->num_srcs < 3 ||
       !pco_ref_is_ssa(i0->dest[1]) || i0->dest[1].val >= nssa ||
       !fragment_uniform_operand_mods(i0->src[0], values, nssa, inputs, literals))
      return NULL;

   pco_instr *i1 = pco_next_instr(i0);
   if (!i1 || i1->op != PCO_OP_FRED ||
       pco_instr_get_fred_part(i1) != PCO_FRED_PART_B ||
       pco_instr_get_fred_type(i1) != pco_instr_get_fred_type(i0) ||
       !pco_instr_plain_uniform_trig(i1) ||
       i1->num_dests < 1 || i1->num_srcs < 3 ||
       !pco_ref_is_ssa(i1->dest[0]) || i1->dest[0].val >= nssa ||
       !pco_refs_are_equal(i1->src[0], i0->src[0], false) ||
       !pco_refs_are_equal(i1->src[1], i0->dest[1], false) ||
       ssa_uses[i0->dest[1].val] != 1)
      return NULL;

   pco_instr *i2 = pco_next_instr(i1);
   if (!i2 || i2->op != PCO_OP_FSINC ||
       !pco_instr_plain_uniform_trig(i2) ||
       i2->num_dests < 2 || i2->num_srcs < 1 ||
       !pco_ref_is_ssa(i2->dest[0]) || i2->dest[0].val >= nssa ||
       !pco_ref_is_pred(i2->dest[1]) ||
       !pco_refs_are_equal(i2->src[0], i1->dest[0], false) ||
       ssa_uses[i2->dest[0].val] != 1)
      return NULL;

   pco_instr *i3 = pco_next_instr(i2);
   if (!i3 || i3->op != PCO_OP_PSEL_TRIG ||
       !pco_instr_plain_uniform_trig(i3) ||
       i3->num_dests != 1 || i3->num_srcs < 3 ||
       !pco_ref_is_ssa(i3->dest[0]) || i3->dest[0].val >= nssa ||
       !pco_ref_is_scalar(i3->dest[0]) || pco_ref_get_bits(i3->dest[0]) != 32 ||
       pco_ref_has_mods_set(i3->dest[0]) ||
       !pco_refs_are_equal(i3->src[0], i2->dest[1], false) ||
       !pco_refs_are_equal(i3->src[1], i2->dest[0], false) ||
       !pco_refs_are_equal(i3->src[2], i1->dest[0], false) ||
       ssa_uses[i1->dest[0].val] != 2)
      return NULL;

   return i3;
}

/* Extract pure draw-uniform fragment arithmetic into a per-draw secondary USC
 * preamble (DOUTD+DOUTU), avoiding redundant evaluation across every pixel.
 */
static bool extract_fragment_uniform_math(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       shader->uniform_preamble || !shader->data.fs.uniform_inputs.count ||
       shader->data.fs.uses.phase_change ||
       shader->data.fs.rasterization_samples != 1 ||
       shader->nir->info.float_controls_execution_mode ||
       !list_is_singular(&shader->funcs) ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return false;

   pco_func *main = pco_entrypoint(shader);
   if (main->next_ssa > 2048 || list_is_empty(&main->body) ||
       pco_cf_node_head(&main->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;

   struct uniform_value *values =
      rzalloc_array(NULL, struct uniform_value, main->next_ssa);
   unsigned *ssa_uses = rzalloc_array(NULL, unsigned, main->next_ssa);
   if (!values || !ssa_uses) {
      ralloc_free(values);
      ralloc_free(ssa_uses);
      return false;
   }

   pco_foreach_instr_in_func (i, main) {
      pco_foreach_instr_dest (dest, i) {
         if (pco_ref_is_idx_reg(*dest) ||
             (pco_ref_is_reg(*dest) &&
              pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED))
            goto skip;
      }
      pco_foreach_instr_src_ssa (src, i) {
         if (src->val < main->next_ssa)
            ssa_uses[src->val]++;
      }
      pco_foreach_phi_src_in_instr (ps, i) {
         if (pco_ref_is_ssa(ps->ref) && ps->ref.val < main->next_ssa)
            ssa_uses[ps->ref.val]++;
      }
   }
   pco_foreach_if_in_func (pif, main) {
      if (pco_ref_is_ssa(pif->cond) && pif->cond.val < main->next_ssa)
         ssa_uses[pif->cond.val]++;
   }

   unsigned operations = 0, outputs = 0, sfu_ops = 0, dual_shared_ops = 0;
   pco_foreach_block_in_func (blk, main) {
      pco_foreach_instr_in_block (i, blk) {
         pco_instr *trig_end = match_fragment_uniform_trig(
            i, values, ssa_uses, main->next_ssa,
            shader->data.fs.uniform_inputs, shader->data.common.fs_literals);
         if (trig_end) {
            struct uniform_value *tv = &values[trig_end->dest[0].val];
            tv->instruction = trig_end;
            tv->trig[0] = i;
            tv->trig[1] = pco_next_instr(i);
            tv->trig[2] = pco_next_instr(tv->trig[1]);
            operations += 4;
            sfu_ops += 3;
            i = trig_end;
            continue;
         }
         bool is_sfu = false, is_dual_shared = false;
         if (fragment_uniform_alu(i, values, shader->data.fs.uniform_inputs,
                                  shader->data.common.fs_literals,
                                  &is_sfu, &is_dual_shared)) {
            values[i->dest[0].val].instruction = i;
            ++operations;
            sfu_ops += is_sfu;
            dual_shared_ops += is_dual_shared;
         } else {
            pco_foreach_instr_src_ssa (src, i) {
               struct uniform_value *value = &values[src->val];
               if (value->instruction && !value->exported) {
                  value->exported = true;
                  ++outputs;
               }
            }
            pco_foreach_phi_src_in_instr (ps, i) {
               if (pco_ref_is_ssa(ps->ref)) {
                  struct uniform_value *value = &values[ps->ref.val];
                  if (value->instruction && !value->exported) {
                     value->exported = true;
                     ++outputs;
                  }
               }
            }
         }
      }
   }
   pco_foreach_if_in_func (pif, main) {
      if (pco_ref_is_ssa(pif->cond)) {
         struct uniform_value *value = &values[pif->cond.val];
         if (value->instruction && !value->exported) {
            value->exported = true;
            ++outputs;
         }
      }
   }

   unsigned first = shader->data.common.shareds;
   if (!outputs || operations > 64 || first + outputs > 128 ||
       (operations < 3 && !sfu_ops) ||
       (!sfu_ops && operations + dual_shared_ops < outputs + 2))
      goto skip;

   pco_shader *pre = pco_shader_create(shader->ctx, shader->nir, shader);
   if (!pre)
      goto skip;
   pre->is_internal = true;
   pco_func *func = pco_func_create(pre, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *work = pco_block_create(func);
   work->cf_node.parent = &func->cf_node;
   list_addtail(&work->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(work));
   unsigned word = first;
   pco_foreach_block_in_func (blk, main) {
      pco_foreach_instr_in_block (i, blk) {
         if (i->num_dests != 1 || !pco_ref_is_ssa(i->dest[0]))
            continue;
         struct uniform_value *v = &values[i->dest[0].val];
         if (v->instruction != i)
            continue;
         if (v->trig[0]) {
            pco_ref src_u = v->trig[0]->src[0];
            if (pco_ref_is_ssa(src_u))
               src_u.val = values[src_u.val].secondary.val;
            enum pco_fred_type ftype = pco_instr_get_fred_type(v->trig[0]);
            pco_ref fa = pco_ref_new_ssa32(func);
            pco_ref fb = pco_ref_new_ssa32(func);
            pco_ref tr = pco_ref_new_ssa32(func);
            pco_ref rs = pco_ref_new_ssa_clone(func, i->dest[0]);
            pco_fred(&b, pco_ref_null(), fa, pco_ref_null(),
                     src_u, pco_ref_null(), pco_ref_imm8(0),
                     .fred_type = ftype, .fred_part = PCO_FRED_PART_A);
            pco_fred(&b, fb, pco_ref_null(), pco_ref_null(),
                     src_u, fa, pco_ref_imm8(0),
                     .fred_type = ftype, .fred_part = PCO_FRED_PART_B);
            pco_fsinc(&b, tr, pco_ref_pred(PCO_PRED_P0), fb);
            pco_psel_trig(&b, rs, pco_ref_pred(PCO_PRED_P0), tr, fb);
            v->secondary = rs;
         } else {
            pco_instr *copy = pco_instr_create(func, 1, i->num_srcs);
            copy->op = i->op;
            memcpy(copy->mod, i->mod, sizeof(copy->mod));
            memcpy(copy->src, i->src, i->num_srcs * sizeof(*i->src));
            pco_foreach_instr_src_ssa (src, copy)
               src->val = values[src->val].secondary.val;
            v->secondary = copy->dest[0] = pco_ref_new_ssa_clone(func, i->dest[0]);
            pco_builder_insert_instr(&b, copy);
         }
         if (v->exported)
            pco_mov(&b, pco_ref_hwreg(word++, PCO_REG_CLASS_SHARED), v->secondary);
      }
   }
   pco_pre_ra_legalize(pre);
   pco_ra(pre);
   if (pre->ra_failed || pre->data.common.spilled_temps ||
       pre->data.common.temps > 32) {
      ralloc_free(pre);
      goto skip;
   }
   pco_post_ra_legalize(pre);
   pco_end(pre);

   word = first;
   pco_foreach_block_in_func (blk, main) {
      pco_foreach_instr_in_block_safe (i, blk) {
         if (i->num_dests != 1 || !pco_ref_is_ssa(i->dest[0]))
            continue;
         struct uniform_value *v = &values[i->dest[0].val];
         if (v->instruction != i)
            continue;
         if (v->exported) {
            pco_builder at = pco_builder_create(main, pco_cursor_before_instr(i));
            pco_mov(&at, i->dest[0], pco_ref_hwreg(word++, PCO_REG_CLASS_SHARED));
         }
         if (v->trig[0]) {
            pco_instr_delete(v->trig[0]);
            pco_instr_delete(v->trig[1]);
            pco_instr_delete(v->trig[2]);
         }
         pco_instr_delete(i);
      }
   }
   assert(word == first + outputs);
   shader->uniform_preamble = pre;
   shader->data.fs.uniform_results = (pco_range){ .start = first, .count = outputs };
   shader->data.fs.uniform_preamble_temps = pre->data.common.temps;
   shader->data.common.shareds = word;
   ralloc_free(values);
   ralloc_free(ssa_uses);
   return true;

skip:
   ralloc_free(values);
   ralloc_free(ssa_uses);
   return false;
}

/**
 * \brief Runs passes on a PCO shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] shader PCO shader.
 */
bool pco_process_ir(pco_ctx *ctx, pco_shader *shader)
{
   pco_validate_shader(shader, "before passes");

   PCO_PASS(_, shader, pco_const_imms);
   PCO_PASS(_, shader, pco_opt);

   bool progress;
   do {
      progress = false;
      PCO_PASS(progress, shader, pco_dce);
   } while (progress);

   PCO_PASS(_, shader, pco_bool);
   PCO_PASS(_, shader, pco_cf);

   PCO_PASS(_, shader, pco_shrink_vecs);

   PCO_PASS(_, shader, pco_const_imms);
   PCO_PASS(_, shader, pco_opt_comp_only_vecs);
   PCO_PASS(_, shader, pco_opt);
   if (!PCO_DEBUG(NO_ITRSMP))
      PCO_PASS(_, shader, pco_fuse_iterated_sampling);

   do {
      progress = false;
      PCO_PASS(progress, shader, pco_dce);
   } while (progress);
   PCO_PASS(_, shader, pco_trim_unused_ditr_channels);

   /* TODO: schedule after RA instead as e.g. vecs may no longer be the first
    * time a drc result is used.
    */
   if (extract_vertex_uniform_math(shader)) {
      PCO_PASS(_, shader, pco_opt);
      PCO_PASS(_, shader, pco_dce);
   }
   PCO_PASS(_, shader, pco_extract_uniform_products);
   bool coordinate_scales = false;
   PCO_PASS(coordinate_scales, shader, pco_extract_coordinate_scales);
   if (coordinate_scales) {
      bool remat = false;
      PCO_PASS(remat, shader, pco_rematerialize_sample_coordinates);
      shader->data.fs.rematerialized_sample_coords = remat;
      PCO_PASS(_, shader, pco_dce);
   }
   split_fragment_uniform_fmads(shader);
   reassociate_fragment_uniform_muls(shader);
   if (extract_fragment_uniform_math(shader)) {
      PCO_PASS(_, shader, pco_opt);
      PCO_PASS(_, shader, pco_dce);
   }
   PCO_PASS(_, shader, pair_ssa_texture_reads);
   PCO_PASS(_, shader, pco_schedule);
   PCO_PASS(_, shader, pco_pre_ra_legalize);
   PCO_PASS(_, shader, pco_ra);
   if (shader->ra_failed)
      return false;
   PCO_PASS(_, shader, pco_post_ra_legalize);
   PCO_PASS(_, shader, pco_end);
   if (shader->uniform_preamble) {
      if (shader->stage == MESA_SHADER_FRAGMENT) {
         compact_uniform_spill_reservation(shader);
         prune_uniform_descriptor_uploads(shader);
      }
      if (pco_before_group_instrs)
         pco_before_group_instrs(shader->uniform_preamble);
      pco_group_instrs(shader->uniform_preamble);
      if (pco_should_print_shader(shader))
         pco_print_shader(shader->uniform_preamble, stdout, "uniform product preamble");
   }
   if (pco_before_group_instrs)
      pco_before_group_instrs(shader);
   PCO_PASS(_, shader, pco_group_instrs);

   pco_validate_shader(shader, "after passes");

   if (pco_should_print_shader(shader))
      pco_print_shader(shader, stdout, "after passes");
   return true;
}
