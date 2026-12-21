/* Copyright (c) 2026 Shawn Chain */
/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_io.c
 *
 * \brief PCO NIR I/O lowering pass.
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

/**
 * \brief Lowers an I/O instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] instr NIR instruction.
 * \param[in] cb_data User callback data.
 * \return The replacement/lowered def.
 */
static nir_def *lower_io(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   b->cursor = nir_before_instr(instr);

   ASSERTED unsigned base = nir_intrinsic_base(intr);
   assert(!base);

   nir_src *offset_src;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      offset_src = &intr->src[0];
      break;

   case nir_intrinsic_store_shared:
      offset_src = &intr->src[1];
      break;

   default:
      UNREACHABLE("");
   }

   /* Byte offset to DWORD offset. */
   nir_src_rewrite(offset_src, nir_ushr_imm(b, offset_src->ssa, 2));

   return NIR_LOWER_INSTR_PROGRESS;
}

/**
 * \brief Filters I/O instructions that need lowering.
 *
 * \param[in] instr NIR instruction.
 * \param[in] cb_data User callback data.
 * \return True if the instruction matches the filter.
 */
static bool is_lowerable_io(const nir_instr *instr, UNUSED const void *cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      return true;

   default:
      break;
   }

   return false;
}

/**
 * \brief I/O lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_io(nir_shader *shader)
{
   bool progress = false;

   progress |=
      nir_shader_lower_instructions(shader, is_lowerable_io, lower_io, NULL);

   return progress;
}

/* The CDM isolates multi-slot workgroups on a cluster when spilling. A
 * workgroup that fits in one slot can use a separate allocation per slot.
 */
nir_def *pco_shared_spill_offset(nir_builder *b, unsigned stride, unsigned usc_slots)
{
   const uint16_t *size = b->shader->info.workgroup_size;
   nir_def *index = nir_load_cluster_num_pco(b);
   if (size[0] * size[1] * size[2] <= ROGUE_MAX_INSTANCES_PER_TASK) {
      index = nir_imul_imm(b, index, usc_slots);
      index = nir_iadd(b, index, nir_load_slot_num_pco(b));
   }
   return nir_imul_imm(b, index, stride);
}

static nir_def *
pco_shared_spill_cluster_base(nir_builder *b, unsigned base,
                              unsigned stride, unsigned pool_slots)
{
   const unsigned cluster_stride =
      PCO_GLOBAL_SHMEM_POOL_HEADER_BYTES + stride * pool_slots;
   nir_def *base_ptr = nir_load_preamble(b, 2, 32, .base = base);
   nir_def *cluster_off =
      nir_imul_imm(b, nir_load_cluster_num_pco(b), cluster_stride);
   return nir_uadd64_32(b, nir_channel(b, base_ptr, 0),
                        nir_channel(b, base_ptr, 1), cluster_off);
}

void pco_shared_spill_acquire_and_zero(nir_builder *b,
                                       const pco_cs_data *cs,
                                       unsigned usc_slots)
{
   for (unsigned i = 0; i < ARRAY_SIZE(cs->workgroup_size); i++)
      b->shader->info.workgroup_size[i] = cs->workgroup_size[i];

   nir_def *address = NULL;
   if (cs->global_shmem_pool_slots > 0) {
      nir_def *header_addr =
         pco_shared_spill_cluster_base(b, cs->global_shmem_base,
                                       cs->global_shmem_bytes,
                                       cs->global_shmem_pool_slots);
      nir_variable *slot_var =
         nir_local_variable_create(b->impl, glsl_uint_type(), "pool_slot");
      nir_variable *acquired =
         nir_local_variable_create(b->impl, glsl_bool_type(), "pool_acquired");
      nir_store_var(b, slot_var, nir_imm_int(b, 0), 1);

      nir_push_loop(b);
      {
         nir_def *mask = nir_load_global_2x32(b, 1, 32, header_addr,
                                              .access = ACCESS_COHERENT |
                                                        ACCESS_VOLATILE,
                                              .align_mul = 4);
         nir_def *free_bits = nir_inot(b, mask);
         if (cs->global_shmem_pool_slots < 32) {
            free_bits = nir_iand_imm(b, free_bits,
                                     BITFIELD_MASK(cs->global_shmem_pool_slots));
         }
         nir_store_var(b, acquired, nir_imm_false(b), 1);
         nir_push_if(b, nir_ine_imm(b, free_bits, 0));
         {
            nir_def *cand = nir_ufind_msb(b, free_bits);
            nir_def *bit = nir_ishl(b, nir_imm_int(b, 1), cand);
            nir_def *prev = nir_global_atomic_2x32(b, 32, header_addr, bit,
                                                   .atomic_op = nir_atomic_op_ior);
            nir_store_var(b, slot_var, cand, 1);
            nir_store_var(b, acquired, nir_ieq_imm(b, nir_iand(b, prev, bit), 0), 1);
         }
         nir_pop_if(b, NULL);
         nir_break_if(b, nir_load_var(b, acquired));
      }
      nir_pop_loop(b, NULL);

      nir_def *slot_idx = nir_load_var(b, slot_var);
      nir_store_shared(b, slot_idx, nir_imm_int(b, 0),
                       .write_mask = 1, .align_mul = 4);

      if (cs->zero_global_shmem) {
         nir_def *slot_off =
            nir_iadd_imm(b, nir_imul_imm(b, slot_idx, cs->global_shmem_bytes),
                         PCO_GLOBAL_SHMEM_POOL_HEADER_BYTES);
         address = nir_uadd64_32(b, nir_channel(b, header_addr, 0),
                                 nir_channel(b, header_addr, 1), slot_off);
      }
   } else if (cs->zero_global_shmem) {
      nir_def *slot = pco_shared_spill_offset(b, cs->global_shmem_bytes, usc_slots);
      nir_def *base = nir_load_preamble(b, 2, 32, .base = cs->global_shmem_base);
      address = nir_uadd64_32(b, nir_channel(b, base, 0),
                              nir_channel(b, base, 1), slot);
   }

   if (!address)
      return;

   nir_def *zero = nir_imm_zero(b, 4, 32);
   nir_variable *index =
      nir_local_variable_create(b->impl, glsl_uint_type(), "shared_clear_offset");
   nir_store_var(b, index, nir_imm_int(b, 0), 1);

   nir_push_loop(b);
   nir_def *offset = nir_load_var(b, index);
   nir_break_if(b, nir_uge_imm(b, offset, cs->global_shmem_bytes));
   nir_def *addr = nir_uadd64_32(b, nir_channel(b, address, 0),
                                 nir_channel(b, address, 1), offset);
   nir_store_global_2x32(b, zero, addr,
                         .write_mask = 0xf,
                         .access = ACCESS_COHERENT,
                         .align_mul = 16);
   nir_store_var(b, index, nir_iadd_imm(b, offset, 16), 1);
   nir_pop_loop(b, NULL);
}

struct shared_spill {
   unsigned base;
   unsigned usc_slots;
   nir_def *wg_base;
};

static bool lower_shared_io_to_global(nir_builder *b, nir_intrinsic_instr *intr,
                                      void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      break;
   default:
      return false;
   }

   const struct shared_spill *spill = cb_data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *offset = nir_get_io_offset_src(intr)->ssa;
   offset = nir_iadd_imm(b, offset, nir_intrinsic_base(intr));
   nir_def *addr;
   if (spill->wg_base) {
      addr = nir_uadd64_32(b, nir_channel(b, spill->wg_base, 0),
                           nir_channel(b, spill->wg_base, 1), offset);
   } else {
      nir_def *slot = pco_shared_spill_offset(b, b->shader->info.shared_size,
                                              spill->usc_slots);
      nir_def *base = nir_load_preamble(b, 2, 32, .base = spill->base);
      addr = nir_uadd64_32(b, nir_channel(b, base, 0), nir_channel(b, base, 1),
                           nir_iadd(b, slot, offset));
   }
   nir_def *result = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
      result = nir_load_global_2x32(b, intr->def.num_components, intr->def.bit_size,
                                     addr, .access = nir_intrinsic_access(intr) | ACCESS_COHERENT,
                                     .align_mul = nir_intrinsic_align_mul(intr),
                                     .align_offset = nir_intrinsic_align_offset(intr));
      break;
   case nir_intrinsic_store_shared:
      nir_store_global_2x32(b, intr->src[0].ssa, addr,
                             .write_mask = nir_intrinsic_write_mask(intr),
                             .access = nir_intrinsic_access(intr) | ACCESS_COHERENT,
                             .align_mul = nir_intrinsic_align_mul(intr),
                             .align_offset = nir_intrinsic_align_offset(intr));
      break;
   case nir_intrinsic_shared_atomic:
      result = nir_global_atomic_2x32(b, intr->def.bit_size, addr, intr->src[1].ssa,
                                      .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   case nir_intrinsic_shared_atomic_swap:
      result = nir_global_atomic_swap_2x32(b, intr->def.bit_size, addr,
                                           intr->src[1].ssa, intr->src[2].ssa,
                                           .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   default:
      UNREACHABLE("Invalid shared memory instruction");
   }

   if (result)
      nir_def_replace(&intr->def, result);
   else
      nir_instr_remove(&intr->instr);
   return true;
}

bool pco_nir_lower_shared_io_to_global(nir_shader *shader, unsigned base,
                                      unsigned usc_slots, unsigned pool_slots)
{
   struct shared_spill spill = {
      .base = base,
      .usc_slots = usc_slots,
   };

   if (!pool_slots) {
      return nir_shader_intrinsics_pass(shader, lower_shared_io_to_global,
                                        nir_metadata_control_flow, &spill);
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *placeholder = nir_undef(&b, 2, 32);
   spill.wg_base = placeholder;

   bool progress = nir_shader_intrinsics_pass(shader, lower_shared_io_to_global,
                                              nir_metadata_control_flow, &spill);

   const unsigned stride = shader->info.shared_size;
   b.cursor = nir_before_instr(nir_def_instr(placeholder));
   nir_def *cluster_base =
      pco_shared_spill_cluster_base(&b, base, stride, pool_slots);
   nir_def *slot_idx =
      nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *slot_off =
      nir_iadd_imm(&b, nir_imul_imm(&b, slot_idx, stride),
                   PCO_GLOBAL_SHMEM_POOL_HEADER_BYTES);
   nir_def *wg_base =
      nir_uadd64_32(&b, nir_channel(&b, cluster_base, 0),
                    nir_channel(&b, cluster_base, 1), slot_off);
   nir_def_rewrite_uses(placeholder, wg_base);
   nir_instr_remove(nir_def_instr(placeholder));

   const uint16_t *size = shader->info.workgroup_size;
   const unsigned threads = size[0] * size[1] * size[2];
   const unsigned num_slots = DIV_ROUND_UP(threads, ROGUE_MAX_INSTANCES_PER_TASK);

   /* Release the workgroup's pool slot once the final USC task finishes.
    * Reload coeff[0] and cluster_base inside the epilogue so neither stays
    * live across the shader body.
    */
   b.cursor = nir_after_block_before_jump(nir_impl_last_block(impl));
   nir_push_if(&b, nir_ieq_imm(&b, nir_load_instance_num_pco(&b), 0));
   {
      nir_def *prev = nir_shared_atomic(&b, 32, nir_imm_int(&b, 4),
                                        nir_imm_int(&b, 1),
                                        .atomic_op = nir_atomic_op_iadd);
      nir_push_if(&b, nir_ieq_imm(&b, prev, num_slots - 1));
      {
         nir_def *rel_slot =
            nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
         nir_def *rel_header =
            pco_shared_spill_cluster_base(&b, base, stride, pool_slots);
         nir_def *clear_mask =
            nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, 1), rel_slot));
         nir_global_atomic_2x32(&b, 32, rel_header, clear_mask,
                                .atomic_op = nir_atomic_op_iand);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_progress(true, impl, nir_metadata_none);
   return progress || true;
}
