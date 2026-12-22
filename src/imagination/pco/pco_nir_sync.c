/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

/**
 * \file pco_nir_sync.c
 *
 * \brief PCO NIR sync-related passes.
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_usclib.h"
#include "util/macros.h"

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>

struct lower_barrier_state {
   bool *uses_usclib;
   bool has_counter;
   unsigned counter_offset;
};

/**
 * \brief Lowers a barrier instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] instr NIR instruction.
 * \param[in] cb_data User callback data.
 * \return The replacement/lowered def.
 */
static nir_def *lower_barrier(nir_builder *b, nir_instr *instr, void *cb_data)
{
   struct shader_info *info = &b->shader->info;
   struct lower_barrier_state *st = cb_data;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   mesa_scope exec_scope = nir_intrinsic_execution_scope(intr);

   unsigned wg_size = info->workgroup_size[0] * info->workgroup_size[1] *
                      info->workgroup_size[2];

   if (wg_size <= ROGUE_MAX_INSTANCES_PER_TASK || exec_scope == SCOPE_NONE ||
       exec_scope == SCOPE_SUBGROUP)
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;

   /* Reuse one epoch-tagged 32-bit barrier counter across all barriers in the
    * workgroup and zero only that dword unless full shmem zeroing was requested.
    */
   if (!st->has_counter) {
      st->counter_offset = ALIGN_POT(info->shared_size, sizeof(uint32_t));
      info->shared_size = st->counter_offset + sizeof(uint32_t);
      st->has_counter = true;
   }

   *st->uses_usclib = true;

   unsigned num_slots = DIV_ROUND_UP(wg_size, ROGUE_MAX_INSTANCES_PER_TASK);

   b->cursor = nir_before_instr(instr);
   usclib_barrier(b, nir_imm_int(b, num_slots), nir_imm_int(b, st->counter_offset));

   return NIR_LOWER_INSTR_PROGRESS_REPLACE;
}

/**
 * \brief Filters barrier instructions.
 *
 * \param[in] instr NIR instruction.
 * \param[in] cb_data User callback data.
 * \return True if the instruction matches the filter.
 */
static bool is_barrier(const nir_instr *instr, UNUSED const void *cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   return nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier;
}

static bool shift_shared_offsets(nir_builder *b,
                                 nir_intrinsic_instr *intr,
                                 void *cb_data)
{
   const unsigned delta = *(const unsigned *)cb_data;
   nir_src *offset_src;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      offset_src = &intr->src[0];
      break;
   case nir_intrinsic_store_shared:
      offset_src = &intr->src[1];
      break;
   default:
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(offset_src, nir_iadd_imm(b, offset_src->ssa, delta));
   if (nir_intrinsic_has_align_mul(intr)) {
      unsigned align_mul = nir_intrinsic_align_mul(intr);
      if (align_mul > sizeof(uint32_t)) {
         nir_intrinsic_set_align_mul(intr, sizeof(uint32_t));
         nir_intrinsic_set_align_offset(intr, 0);
      }
   }
   return true;
}

static bool has_multislot_barrier(const nir_shader *shader)
{
   unsigned wg_size = shader->info.workgroup_size[0] *
                      shader->info.workgroup_size[1] *
                      shader->info.workgroup_size[2];
   if (wg_size <= ROGUE_MAX_INSTANCES_PER_TASK)
      return false;

   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (!is_barrier(instr, NULL))
               continue;
            mesa_scope exec_scope =
               nir_intrinsic_execution_scope(nir_instr_as_intrinsic(instr));
            if (exec_scope != SCOPE_NONE && exec_scope != SCOPE_SUBGROUP)
               return true;
         }
      }
   }
   return false;
}

/**
 * \brief Barrier lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_barriers(nir_shader *shader, pco_data *data)
{
   struct lower_barrier_state st = {
      .uses_usclib = &data->common.uses.usclib,
   };

   /* Keep the barrier counter within direct common-store register range
    * (< 256 dwords) to avoid per-barrier idx1 setup and indexed cf accesses.
    */
   if (data->cs.local_mem_dwords != 0 &&
       shader->info.shared_size >= 240U * sizeof(uint32_t) &&
       has_multislot_barrier(shader)) {
      unsigned delta = sizeof(uint32_t);
      nir_shader_intrinsics_pass(shader,
                                 shift_shared_offsets,
                                 nir_metadata_control_flow,
                                 &delta);
      shader->info.shared_size =
         ALIGN_POT(shader->info.shared_size, sizeof(uint32_t)) + delta;
      st.counter_offset = 0;
      st.has_counter = true;
   }

   bool progress = nir_shader_lower_instructions(shader,
                                                 is_barrier,
                                                 lower_barrier,
                                                 &st);

   if (st.has_counter) {
      data->cs.has_barrier_counter = true;
      data->cs.barrier_counter_dw = st.counter_offset >> 2;
   }
   data->common.uses.barriers |= progress;

   return progress;
}

static nir_def *
lower_usclib_atomic(nir_builder *b, nir_instr *instr, void *cb_data)
{
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   bool *uses_usclib = cb_data;

   b->cursor = nir_before_instr(instr);

   if (intr->intrinsic == nir_intrinsic_ssbo_atomic_swap) {
      nir_def *buffer = intr->src[0].ssa;
      nir_def *offset = intr->src[1].ssa;
      nir_def *value = intr->src[2].ssa;
      nir_def *value_swap = intr->src[3].ssa;

      ASSERTED enum gl_access_qualifier access = nir_intrinsic_access(intr);
      ASSERTED unsigned num_components = intr->def.num_components;
      ASSERTED unsigned bit_size = intr->def.bit_size;
      assert(access == ACCESS_COHERENT);
      assert(num_components == 1 && bit_size == 32);

      *uses_usclib = true;
      return usclib_emu_ssbo_atomic_comp_swap(b,
                                              buffer,
                                              offset,
                                              value,
                                              value_swap);
   }

   nir_def *addr_data = intr->src[0].ssa;
   nir_def *addr = nir_channels(b, addr_data, BITFIELD_RANGE(0, 2));
   nir_def *value = nir_channel(b, addr_data, 2);
   nir_def *value_swap = nir_channel(b, addr_data, 3);

   ASSERTED unsigned num_components = intr->def.num_components;
   ASSERTED unsigned bit_size = intr->def.bit_size;
   assert(num_components == 1 && bit_size == 32);

   *uses_usclib = true;
   return usclib_emu_global_atomic_comp_swap(b, addr, value, value_swap);
}

static bool lower_global_atomic_intrinsic(nir_builder *b,
                                          nir_intrinsic_instr *intrin,
                                          UNUSED void *data)
{
   nir_intrinsic_op op;
   bool is_swap = false;
   switch (intrin->intrinsic) {
   case nir_intrinsic_global_atomic_2x32:
      op = nir_intrinsic_global_atomic_pco;
      break;
   case nir_intrinsic_global_atomic_swap_2x32:
      op = nir_intrinsic_global_atomic_swap_pco;
      is_swap = true;
      break;
   default:
      return false;
   }

   nir_src *addr_src = &intrin->src[0];
   nir_src *data_src = &intrin->src[1];
   nir_src *data2_src;
   if (is_swap)
      data2_src = &intrin->src[2];

   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *new_src = nir_pad_vector(b, addr_src->ssa, is_swap ? 4 : 3);
   new_src = nir_vector_insert_imm(b, new_src, data_src->ssa, 2);
   if (is_swap)
      new_src = nir_vector_insert_imm(b, new_src, data2_src->ssa, 3);

   nir_intrinsic_instr *new_intrin = nir_intrinsic_instr_create(b->shader, op);
   new_intrin->num_components = intrin->num_components;
   nir_def_init(&new_intrin->instr,
                &new_intrin->def,
                intrin->def.num_components,
                intrin->def.bit_size);
   new_intrin->src[0] = nir_src_for_ssa(new_src);
   assert(nir_intrinsic_has_atomic_op(intrin));
   nir_intrinsic_set_atomic_op(new_intrin, nir_intrinsic_atomic_op(intrin));

   nir_builder_instr_insert(b, &new_intrin->instr);
   nir_def_rewrite_uses(&intrin->def, &new_intrin->def);
   nir_instr_remove(&intrin->instr);

   return true;
}

/**
 * \brief Filters atomic instructions emulated with usclib.
 *
 * \param[in] instr NIR instruction.
 * \param[in] cb_data User callback data.
 * \return True if the instruction matches the filter.
 */
static bool atomic_uses_usclib(const nir_instr *instr,
                               UNUSED const void *cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   return intr->intrinsic == nir_intrinsic_ssbo_atomic_swap ||
          intr->intrinsic == nir_intrinsic_global_atomic_swap_pco;
}

/**
 * \brief Atomics lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_atomics(nir_shader *shader, pco_data *data)
{
   bool progress = false;

   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_global_atomic_intrinsic,
                                          nir_metadata_none,
                                          NULL);
   progress |= nir_shader_lower_instructions(shader,
                                             atomic_uses_usclib,
                                             lower_usclib_atomic,
                                             &data->common.uses.usclib);

   if (progress) {
      data->common.uses.atomics = true;
      data->common.uses.side_effects = true;
   }

   return progress;
}

static nir_def *
scalar_exclusive_scan_identity(nir_builder *b, nir_op op, unsigned bit_size, unsigned num_components)
{
   nir_def *c = NULL;
   switch (op) {
   case nir_op_iadd:
   case nir_op_ior:
   case nir_op_ixor:
      c = nir_imm_intN_t(b, 0, bit_size);
      break;
   case nir_op_fadd:
      c = nir_imm_floatN_t(b, 0.0, bit_size);
      break;
   case nir_op_imul:
      c = nir_imm_intN_t(b, 1, bit_size);
      break;
   case nir_op_fmul:
      c = nir_imm_floatN_t(b, 1.0, bit_size);
      break;
   case nir_op_iand:
      c = nir_imm_intN_t(b, ~0ULL, bit_size);
      break;
   case nir_op_umin:
      c = nir_imm_intN_t(b, ~0ULL, bit_size);
      break;
   case nir_op_umax:
      c = nir_imm_intN_t(b, 0, bit_size);
      break;
   case nir_op_imin:
      c = nir_imm_intN_t(b, (1ULL << (bit_size - 1)) - 1ULL, bit_size);
      break;
   case nir_op_imax:
      c = nir_imm_intN_t(b, 1ULL << (bit_size - 1), bit_size);
      break;
   case nir_op_fmin:
      c = nir_imm_floatN_t(b, INFINITY, bit_size);
      break;
   case nir_op_fmax:
      c = nir_imm_floatN_t(b, -INFINITY, bit_size);
      break;
   default:
      c = nir_imm_intN_t(b, 0, bit_size);
      break;
   }
   if (num_components > 1) {
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < num_components; i++)
         comps[i] = c;
      return nir_vec(b, comps, num_components);
   }
   return c;
}

static nir_def *
lower_subgroup_intrinsic(nir_builder *b, nir_instr *instr, void *cb_data)
{
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_rotate:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_as_uniform:
      /* In a scalar subgroup the only participating lane is the input lane. */
      return intr->src[0].ssa;

   case nir_intrinsic_vote_feq:
   case nir_intrinsic_vote_ieq:
      return nir_imm_true(b);

   case nir_intrinsic_exclusive_scan:
      return scalar_exclusive_scan_identity(b,
                                            nir_intrinsic_reduction_op(intr),
                                            intr->def.bit_size,
                                            intr->def.num_components);

   case nir_intrinsic_ballot:
   case nir_intrinsic_ballot_relaxed: {
      nir_def *components[NIR_MAX_VEC_COMPONENTS];
      components[0] = nir_b2iN(b, intr->src[0].ssa, intr->def.bit_size);
      for (unsigned i = 1; i < intr->def.num_components; i++)
         components[i] = nir_imm_intN_t(b, 0, intr->def.bit_size);
      return nir_vec(b, components, intr->def.num_components);
   }

   case nir_intrinsic_inverse_ballot:
      return nir_test_mask(b, nir_channel(b, intr->src[0].ssa, 0), 1);

   case nir_intrinsic_ballot_bitfield_extract: {
      nir_def *ballot = intr->src[0].ssa;
      nir_def *idx = intr->src[1].ssa;
      nir_def *word = nir_vector_extract(b, ballot,
                                         nir_udiv_imm(b, idx, ballot->bit_size));
      return nir_test_mask(b, nir_ushr(b, word, idx), 1);
   }

   case nir_intrinsic_ballot_bit_count_reduce:
      return nir_bit_count(b, nir_channel(b, intr->src[0].ssa, 0));

   case nir_intrinsic_ballot_bit_count_inclusive:
      return nir_iand_imm(b, nir_channel(b, intr->src[0].ssa, 0), 1);

   case nir_intrinsic_ballot_bit_count_exclusive:
      return nir_imm_int(b, 0);

   case nir_intrinsic_ballot_find_lsb:
      return nir_find_lsb(b, nir_channel(b, intr->src[0].ssa, 0));

   case nir_intrinsic_ballot_find_msb:
      return nir_ufind_msb(b, nir_channel(b, intr->src[0].ssa, 0));

   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_le_mask:
      return nir_imm_ivec4(b, 1, 0, 0, 0);

   case nir_intrinsic_load_subgroup_ge_mask:
      return nir_imm_ivec4(b, ~0, 0, 0, 0);

   case nir_intrinsic_load_subgroup_lt_mask:
      return nir_imm_ivec4(b, 0, 0, 0, 0);

   case nir_intrinsic_load_subgroup_gt_mask:
      return nir_imm_ivec4(b, ~1, 0, 0, 0);

   case nir_intrinsic_load_subgroup_size:
      return nir_imm_int(b, ROGUE_MAX_INSTANCES_PER_TASK);

   case nir_intrinsic_load_subgroup_invocation:
      return nir_imm_int(b, 0);

   case nir_intrinsic_load_num_subgroups:
      return nir_imm_int(b,
                         b->shader->info.workgroup_size[0] *
                            b->shader->info.workgroup_size[1] *
                            b->shader->info.workgroup_size[2]);

   case nir_intrinsic_load_subgroup_id:
      return nir_load_local_invocation_index(b);

   case nir_intrinsic_first_invocation:
      return nir_imm_int(b, 0);

   case nir_intrinsic_elect:
      return nir_imm_true(b);

   default:
      break;
   }

   UNREACHABLE("");
}

static bool is_subgroup_intrinsic(const nir_instr *instr,
                                  UNUSED const void *cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_rotate:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_vote_feq:
   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_as_uniform:
   case nir_intrinsic_ballot:
   case nir_intrinsic_ballot_relaxed:
   case nir_intrinsic_inverse_ballot:
   case nir_intrinsic_ballot_bitfield_extract:
   case nir_intrinsic_ballot_bit_count_reduce:
   case nir_intrinsic_ballot_bit_count_inclusive:
   case nir_intrinsic_ballot_bit_count_exclusive:
   case nir_intrinsic_ballot_find_lsb:
   case nir_intrinsic_ballot_find_msb:
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_num_subgroups:
   case nir_intrinsic_load_subgroup_id:
   case nir_intrinsic_first_invocation:
   case nir_intrinsic_elect:
      return true;

   default:
      break;
   }

   return false;
}

static bool is_cs_subgroup_sysval(const nir_instr *instr,
                                  UNUSED const void *cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_subgroup_id:
   case nir_intrinsic_load_num_subgroups:
   case nir_intrinsic_as_uniform:
      return true;
   default:
      return false;
   }
}

static nir_def *
lower_cs_subgroup_sysval(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
      return nir_imm_int(b, ROGUE_MAX_INSTANCES_PER_TASK);

   case nir_intrinsic_load_subgroup_invocation:
      return nir_iand_imm(b,
                          nir_load_local_invocation_index(b),
                          ROGUE_MAX_INSTANCES_PER_TASK - 1);

   case nir_intrinsic_load_subgroup_id:
      return nir_ushr_imm(b, nir_load_local_invocation_index(b), 5);

   case nir_intrinsic_load_num_subgroups:
      if (!b->shader->info.workgroup_size_variable) {
         unsigned wg_size = b->shader->info.workgroup_size[0] *
                            b->shader->info.workgroup_size[1] *
                            b->shader->info.workgroup_size[2];
         return nir_imm_int(b, DIV_ROUND_UP(wg_size, ROGUE_MAX_INSTANCES_PER_TASK));
      } else {
         nir_def *ls = nir_load_workgroup_size(b);
         nir_def *wg = nir_imul(b,
                                nir_imul(b, nir_channel(b, ls, 0),
                                         nir_channel(b, ls, 1)),
                                nir_channel(b, ls, 2));
         return nir_ushr_imm(b,
                             nir_iadd_imm(b, wg, ROGUE_MAX_INSTANCES_PER_TASK - 1),
                             5);
      }

   case nir_intrinsic_as_uniform:
      /* PCO has no separate scalar register file; each lane keeps its own
       * temp copy of uniform values, so as_uniform is an identity pass-through.
       */
      return intr->src[0].ssa;

   default:
      UNREACHABLE("");
   }
}

bool pco_nir_lower_subgroups(nir_shader *shader)
{
   shader->info.api_subgroup_size = ROGUE_MAX_INSTANCES_PER_TASK;
   shader->info.min_subgroup_size = ROGUE_MAX_INSTANCES_PER_TASK;
   shader->info.max_subgroup_size = ROGUE_MAX_INSTANCES_PER_TASK;

   if (shader->info.stage != MESA_SHADER_COMPUTE) {
      return nir_shader_lower_instructions(shader,
                                           is_subgroup_intrinsic,
                                           lower_subgroup_intrinsic,
                                           NULL);
   }

   const nir_lower_subgroups_options opts = {
      .subgroup_size = ROGUE_MAX_INSTANCES_PER_TASK,
      .ballot_bit_size = 32,
      .ballot_components = 1,
      .lower_to_scalar = true,
      .lower_vote = true,
      .lower_vote_feq = true,
      .lower_vote_ieq = true,
      .lower_vote_bool_eq = true,
      .lower_first_invocation_to_ballot = true,
      .lower_read_first_invocation = true,
      .lower_subgroup_masks = true,
      .lower_relative_shuffle = true,
      .lower_shuffle_to_32bit = true,
      .lower_quad = true,
      .lower_quad_vote = true,
      .lower_elect = true,
      .lower_rotate_to_shuffle = true,
      .lower_rotate_clustered_to_shuffle = true,
      .lower_inverse_ballot = true,
      .lower_reduce = true,
      .lower_boolean_reduce = true,
      .lower_boolean_shuffle = true,
   };

   bool total_progress = false;
   bool progress;
   do {
      progress = nir_lower_subgroups(shader, &opts);
      total_progress |= progress;
   } while (progress);

   total_progress |= nir_shader_lower_instructions(shader,
                                                   is_cs_subgroup_sysval,
                                                   lower_cs_subgroup_sysval,
                                                   NULL);

   return total_progress;
}

struct subgroup_cross_lane_state {
   unsigned base;
   unsigned ballot_stride;
   unsigned stride;
   unsigned num_subgroups;
};

static bool is_cs_subgroup_cross_lane(const nir_instr *instr,
                                      UNUSED const void *cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_ballot:
   case nir_intrinsic_ballot_relaxed:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_read_invocation:
      return true;
   default:
      return false;
   }
}

static nir_def *
lower_cs_subgroup_shuffle_word(nir_builder *b,
                               nir_def *data_base,
                               nir_def *lane,
                               nir_def *target,
                               nir_def *word)
{
   nir_def *write_off = nir_iadd(b, data_base, nir_ishl_imm(b, lane, 2));
   nir_store_shared(b, word, write_off, .write_mask = 1, .align_mul = 4);

   nir_def *read_off = nir_iadd(b, data_base, nir_ishl_imm(b, target, 2));
   return nir_load_shared(b, 1, 32, read_off, .align_mul = 4);
}

static nir_def *
lower_cs_subgroup_cross_lane_instr(nir_builder *b,
                                   nir_instr *instr,
                                   void *cb_data)
{
   const struct subgroup_cross_lane_state *st = cb_data;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   nir_def *local_idx = nir_load_local_invocation_index(b);
   nir_def *lane = nir_iand_imm(b, local_idx, ROGUE_MAX_INSTANCES_PER_TASK - 1);
   nir_def *sg_base;
   if (st->num_subgroups == 1) {
      sg_base = nir_imm_int(b, st->base);
   } else {
      nir_def *sg_id = nir_ushr_imm(b, local_idx, 5);
      sg_base = nir_iadd_imm(b, nir_imul_imm(b, sg_id, st->stride), st->base);
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_ballot:
   case nir_intrinsic_ballot_relaxed: {
      nir_def *bit = nir_ishl(b, nir_b2i32(b, intr->src[0].ssa), lane);
      nir_shared_atomic(b, 32, sg_base, bit, .atomic_op = nir_atomic_op_ior);
      nir_def *res = nir_load_shared(b, 1, 32, sg_base, .align_mul = 4);
      nir_store_shared(b, nir_imm_int(b, 0), sg_base, .write_mask = 1, .align_mul = 4);

      if (intr->def.num_components == 1 && intr->def.bit_size == 32)
         return res;

      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      comps[0] = nir_u2uN(b, res, intr->def.bit_size);
      for (unsigned i = 1; i < intr->def.num_components; i++)
         comps[i] = nir_imm_intN_t(b, 0, intr->def.bit_size);
      return nir_vec(b, comps, intr->def.num_components);
   }

   case nir_intrinsic_shuffle:
   case nir_intrinsic_read_invocation: {
      nir_def *val = intr->src[0].ssa;
      nir_def *target = nir_iand_imm(b, intr->src[1].ssa,
                                     ROGUE_MAX_INSTANCES_PER_TASK - 1);
      nir_def *data_base = st->ballot_stride
                              ? nir_iadd_imm(b, sg_base, st->ballot_stride)
                              : sg_base;

      assert(val->num_components == 1);
      unsigned bits = val->bit_size;
      if (bits == 64) {
         nir_def *pair = nir_unpack_64_2x32(b, val);
         nir_def *lo = lower_cs_subgroup_shuffle_word(
            b, data_base, lane, target, nir_channel(b, pair, 0));
         nir_def *hi = lower_cs_subgroup_shuffle_word(
            b, data_base, lane, target, nir_channel(b, pair, 1));
         return nir_pack_64_2x32(b, nir_vec2(b, lo, hi));
      }

      nir_def *word = bits == 32 ? val
                      : bits == 1 ? nir_b2i32(b, val)
                                  : nir_u2u32(b, val);
      nir_def *loaded = lower_cs_subgroup_shuffle_word(b, data_base, lane,
                                                       target, word);
      if (bits == 32)
         return loaded;
      if (bits == 1)
         return nir_i2b(b, loaded);
      return nir_u2uN(b, loaded, bits);
   }

   default:
      UNREACHABLE("");
   }
}

bool pco_nir_lower_subgroup_cross_lane(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE)
      return false;

   bool has_ballot = false;
   bool has_shuffle = false;
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_ballot:
            case nir_intrinsic_ballot_relaxed:
               has_ballot = true;
               break;
            case nir_intrinsic_shuffle:
            case nir_intrinsic_read_invocation:
               has_shuffle = true;
               break;
            default:
               break;
            }
         }
      }
   }

   if (!has_ballot && !has_shuffle)
      return false;

   unsigned num_subgroups = 8;
   if (!shader->info.workgroup_size_variable) {
      unsigned wg_size = shader->info.workgroup_size[0] *
                         shader->info.workgroup_size[1] *
                         shader->info.workgroup_size[2];
      if (wg_size > 0)
         num_subgroups = DIV_ROUND_UP(wg_size, ROGUE_MAX_INSTANCES_PER_TASK);
   }

   struct subgroup_cross_lane_state st = {
      .base = ALIGN_POT(shader->info.shared_size, 4),
      .ballot_stride = has_ballot ? sizeof(uint32_t) : 0,
      .stride = (has_ballot ? sizeof(uint32_t) : 0) +
                (has_shuffle ? ROGUE_MAX_INSTANCES_PER_TASK * sizeof(uint32_t) : 0),
      .num_subgroups = num_subgroups,
   };

   shader->info.shared_size = st.base + st.num_subgroups * st.stride;
   if (has_ballot)
      shader->info.zero_initialize_shared_memory = true;

   return nir_shader_lower_instructions(shader,
                                        is_cs_subgroup_cross_lane,
                                        lower_cs_subgroup_cross_lane_instr,
                                        &st);
}
