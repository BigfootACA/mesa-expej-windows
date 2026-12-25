/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

/**
 * \file pco_group_instrs.c
 *
 * \brief PCO instruction grouping pass.
 */

#include "hwdef/rogue_hw_defs.h"
#include "pco.h"
#include "pco_builder.h"
#include "util/half_float.h"
#include "util/u_math.h"

#include <fenv.h>
#include <math.h>
#include "pco_map.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_debug.h"

#include <stdbool.h>

/**
 * \brief Calculates the decode-assist value for an instruction group.
 *
 * \param[in] igrp PCO instruction group.
 * \return The decode-assist value.
 */
static inline unsigned calc_da(pco_igrp *igrp)
{
   unsigned da = igrp->enc.len.hdr;
   bool no_srcs_dests = !igrp->enc.len.lower_srcs &&
                        !igrp->enc.len.upper_srcs && !igrp->enc.len.dests;

   switch (igrp->hdr.alutype) {
   case PCO_ALUTYPE_MAIN:
   case PCO_ALUTYPE_BITWISE: {
      pco_foreach_phase_rev (p) {
         if (igrp->hdr.alutype == PCO_ALUTYPE_BITWISE || p > PCO_OP_PHASE_1)
            da += igrp->enc.len.instrs[p];
      }
      break;
   }

   case PCO_ALUTYPE_CONTROL:
      if (no_srcs_dests)
         return 0;

      da += igrp->enc.len.instrs[PCO_OP_PHASE_CTRL];
      break;

   default:
      UNREACHABLE("");
   }

   return da;
}

/**
 * \brief Calculates the lengths for an instruction group.
 *
 * \param[in,out] igrp PCO instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_lengths(pco_igrp *igrp, unsigned *offset_bytes)
{
   unsigned total_length = 0;

   igrp->enc.len.hdr = pco_igrp_hdr_bytes(igrp->variant.hdr);
   total_length += igrp->enc.len.hdr;

   igrp->enc.len.lower_srcs = pco_src_bytes(igrp->variant.lower_src);
   total_length += igrp->enc.len.lower_srcs;

   igrp->enc.len.upper_srcs = pco_src_bytes(igrp->variant.upper_src);
   total_length += igrp->enc.len.upper_srcs;

   igrp->enc.len.iss = pco_iss_bytes(igrp->variant.iss);
   total_length += igrp->enc.len.iss;

   igrp->enc.len.dests = pco_dst_bytes(igrp->variant.dest);
   total_length += igrp->enc.len.dests;

   pco_foreach_phase_in_igrp (igrp, phase) {
      switch (igrp->hdr.alutype) {
      case PCO_ALUTYPE_MAIN:
         if (phase == PCO_OP_PHASE_BACKEND) {
            igrp->enc.len.instrs[phase] =
               pco_backend_bytes(igrp->variant.instr[phase].backend);
         } else {
            igrp->enc.len.instrs[phase] =
               pco_main_bytes(igrp->variant.instr[phase].main);
         }
         break;

      case PCO_ALUTYPE_BITWISE:
         igrp->enc.len.instrs[phase] =
            pco_bitwise_bytes(igrp->variant.instr[phase].bitwise);
         break;

      case PCO_ALUTYPE_CONTROL:
         igrp->enc.len.instrs[phase] =
            pco_ctrl_bytes(igrp->variant.instr[phase].control);
         break;

      default:
         UNREACHABLE("");
      }

      total_length += igrp->enc.len.instrs[phase];
   }

   igrp->enc.len.word_padding = total_length % 2;
   total_length += igrp->enc.len.word_padding;

   igrp->enc.len.total = total_length;

   /* Set igrp header length and decode-assist. */
   igrp->hdr.length = igrp->enc.len.total / 2;
   igrp->hdr.da = calc_da(igrp);

   /* Set offset and update running offset byte count. */
   igrp->enc.offset = *offset_bytes;
   *offset_bytes += igrp->enc.len.total;
}

/**
 * \brief Calculates the alignment padding to be applied to
 *        the last instruction group in the shader.
 *
 * \param[in,out] last_igrp The last instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_align_padding(pco_igrp *last_igrp,
                                      unsigned *offset_bytes)
{
   /* We should never end up with a completely empty shader. */
   assert(last_igrp);

   unsigned total_align = last_igrp->enc.len.total % ROGUE_ICACHE_ALIGN;
   unsigned offset_align = last_igrp->enc.offset % ROGUE_ICACHE_ALIGN;

   if (total_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - total_align;
      *offset_bytes += padding;

      /* Pad the size of the last igrp. */
      last_igrp->enc.len.align_padding += padding;
      last_igrp->enc.len.total += padding;

      /* Update the last igrp header length. */
      last_igrp->hdr.length = last_igrp->enc.len.total / 2;
   }

   if (offset_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - offset_align;
      *offset_bytes += padding;

      /* Pad the size of the penultimate igrp. */
      pco_igrp *penultimate_igrp = pco_prev_igrp(last_igrp);

      /* If we only have one igrp then its offset will be zero. */
      assert(penultimate_igrp);

      penultimate_igrp->enc.len.align_padding += padding;
      penultimate_igrp->enc.len.total += padding;

      /* Update the penultimate igrp header length. */
      penultimate_igrp->hdr.length = penultimate_igrp->enc.len.total / 2;

      /* Update the offset of the last igrp. */
      last_igrp->enc.offset += padding;
   }
}

/**
 * \brief Converts a PCO instruction to an instruction group.
 *
 * \param[in] b PCO builder.
 * \param[in] instr PCO instruction.
 * \param[out] igrp PCO instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static bool can_bypass_copy_pair(const pco_instr *instr);

static void pco_instr_to_igrp(pco_builder *b,
                              pco_instr *instr,
                              pco_igrp *igrp,
                              unsigned *offset_bytes)
{
   /* Both original scalar writes remain in this group. One value uses P0's
    * MBYP and the other uses the existing external feedthrough. Preserve the
    * old two-ALU mapping for any form not covered by the physical guards.
    */
   bool copy_pair = can_bypass_copy_pair(instr);
   pco_ref second_source = pco_ref_null(), second_dest = pco_ref_null();
   if (copy_pair) {
      second_source = instr->src[1];
      second_dest = instr->dest[1];
      instr->op = PCO_OP_MBYP;
      instr->num_srcs = instr->num_dests = 1;
   }
   unsigned flush_id = instr->op == PCO_OP_FLUSH_P0 ? instr->reuse_fence_id : 0;
   /* Many map functions (pco_mbyp2_map_igrp and 75 others) replace the
    * instruction and pco_instr_delete() it: never touch instr after mapping. */
   const enum pco_op op = instr->op;
   pco_map_igrp(igrp, instr);
   instr = NULL;
   if (op == PCO_OP_F16SOP_SRC_ALPHA_SCALE ||
       op == PCO_OP_F16SOP_SRC_ALPHA_STORE) {
      /* Both recipes read only S0; the source RGB comes from the fixed
       * selection in the operation itself. */
      igrp->variant.upper_src = PCO_SRC_NONE;
      igrp->variant.iss = PCO_ISS_NONE;
   }
   if (flush_id)
      igrp->instrs[PCO_OP_PHASE_0]->reuse_fence_id = flush_id;
   if (copy_pair) {
      assert(igrp->hdr.oporg == PCO_OPORG_P0 && !igrp->hdr.w1p);
      igrp->hdr.w1p = true;
      igrp->dests.w[1] = igrp->dests.w[0];
      igrp->dests.w[0] = second_dest;
      igrp->srcs.s[2] = second_source;
      igrp->iss.is[0] = pco_ref_io(PCO_IO_S2);
      igrp->iss.is[4] = pco_ref_io(PCO_IO_FTE);
      igrp->iss.is[5] = pco_ref_io(PCO_IO_FT0);
      igrp->variant.hdr = pco_igrp_hdr_variant(igrp);
      igrp->variant.lower_src = pco_igrp_src_variant(igrp, false);
      igrp->variant.upper_src = pco_igrp_src_variant(igrp, true);
      igrp->variant.iss = pco_igrp_iss_variant(igrp);
      igrp->variant.dest = pco_igrp_dest_variant(igrp);
   }
   calc_lengths(igrp, offset_bytes);
   pco_builder_insert_igrp(b, igrp);
}

/* Pair only already legal scalar instructions. No arithmetic is combined and
 * no source is reordered: each operation keeps its own SAT and rounding point.
 */
static bool is_pairable_scalar_alu(pco_instr *instr, unsigned phase)
{
   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
      if (instr->num_srcs != 2)
         return false;
      break;

   case PCO_OP_FMAD:
      if (instr->num_srcs != 3 || pco_instr_get_lp(instr))
         return false;
      break;

   default:
      return false;
   }

   if (instr->num_dests != 1 ||
       pco_instr_get_rpt(instr) != 1 ||
       pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX ||
       pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
       pco_instr_get_end(instr))
      return false;

   pco_ref dest = instr->dest[0];
   if (!pco_ref_is_temp(dest) || pco_ref_get_chans(dest) != 1 ||
       pco_ref_get_bits(dest) != 32 || pco_ref_has_mods_set(dest))
      return false;

   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      pco_ref src = instr->src[s];
      if (!pco_ref_is_reg(src) || pco_ref_get_chans(src) != 1 ||
          pco_ref_get_bits(src) != 32)
         return false;

      /* These direct banks contain ordinary values, unlike mutable SPEC state.
       * Slot legality must still be checked after moving the second operation
       * to phase 1, particularly a SHARED input at FMAD S2 -> S5.
       */
      enum pco_reg_class reg_class = pco_ref_get_reg_class(src);
      bool immutable_pixel_coord = reg_class == PCO_REG_CLASS_SPEC &&
         (src.val == PCO_SR_X_P || src.val == PCO_SR_Y_P ||
          src.val == PCO_SR_X_S || src.val == PCO_SR_Y_S);
      if (reg_class != PCO_REG_CLASS_TEMP && reg_class != PCO_REG_CLASS_CONST &&
          reg_class != PCO_REG_CLASS_SHARED && reg_class != PCO_REG_CLASS_COEFF &&
          reg_class != PCO_REG_CLASS_VTXIN && !immutable_pixel_coord)
         return false;

      if (src.oneminus || src.clamp || src.elem ||
          (src.abs && !pco_instr_src_has_abs(instr, s)) ||
          (src.neg && !pco_instr_src_has_neg(instr, s)) ||
          (src.flr && !pco_instr_src_has_flr(instr, s)))
         return false;

      enum pco_io io = PCO_IO_S0 + 3 * phase + s;
      if (!ref_src_map_valid(src, io, NULL))
         return false;
   }

   return true;
}

/* Scalar physical-register reuse, after RA and before grouping. This keeps the
 * instruction sequence and every arithmetic/conversion operation unchanged.
 */
static unsigned reuse_pack_channels(pco_instr *instr)
{
   switch (pco_instr_get_pck_fmt(instr)) {
   case PCO_PCK_FMT_U8888:
   case PCO_PCK_FMT_S8888:
   case PCO_PCK_FMT_U1010102:
   case PCO_PCK_FMT_S1010102:
      return 4;
   case PCO_PCK_FMT_U111110:
   case PCO_PCK_FMT_S111110:
   case PCO_PCK_FMT_F111110:
      return 3;
   case PCO_PCK_FMT_U1616:
   case PCO_PCK_FMT_S1616:
   case PCO_PCK_FMT_F16F16:
      return 2;
   case PCO_PCK_FMT_U32:
   case PCO_PCK_FMT_S32:
   case PCO_PCK_FMT_F32:
      return 1;
   default:
      return 0;
   }
}

static bool is_reuse_tail_instr(pco_instr *instr)
{
   if (is_pairable_scalar_alu(instr, 0))
      return true;

   /* A packed pixel-output write has no hidden TEMP destination. It may end
    * the shader and retain OLCHK; neither is moved or modified by this pass.
    */
   return instr->op == PCO_OP_PCK && instr->num_dests == 1 &&
          instr->num_srcs == 1 && pco_ref_is_reg(instr->dest[0]) &&
          pco_ref_get_reg_class(instr->dest[0]) == PCO_REG_CLASS_PIXOUT &&
          pco_ref_get_chans(instr->dest[0]) == 1 &&
          pco_ref_get_bits(instr->dest[0]) == 32 &&
          !pco_ref_has_mods_set(instr->dest[0]) &&
          pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX &&
          !pco_instr_get_atom(instr) && pco_ref_is_temp(instr->src[0]) &&
          pco_ref_get_bits(instr->src[0]) == 32 &&
          !pco_ref_has_mods_set(instr->src[0]) &&
          reuse_pack_channels(instr) != 0 &&
          pco_ref_get_chans(instr->src[0]) == reuse_pack_channels(instr) &&
          pco_instr_get_rpt(instr) == reuse_pack_channels(instr);
}

/* In this first implementation every admitted TEMP span is explicit and
 * full-width. Reject modes with additional/packed/implicit result registers,
 * rather than shrinking the allocation based on an incomplete span model.
 */
static bool known_register_spans(pco_instr *instr, bool vertex_sample)
{
   if (is_reuse_tail_instr(instr))
      return true;

   switch (instr->op) {
   case PCO_OP_WDF:
      /* O_WDF has no modifiers; its group map hardcodes cc = e1_zx. */
      return instr->num_dests == 0 && instr->num_srcs == 1 &&
             pco_ref_is_drc(instr->src[0]);

   case PCO_OP_MBYP:
   case PCO_OP_MOVI32:
      return instr->num_dests == 1 && instr->num_srcs == 1 &&
             pco_instr_get_rpt(instr) == 1 &&
             pco_ref_is_temp(instr->dest[0]) &&
             pco_ref_get_chans(instr->dest[0]) == 1 &&
             !pco_ref_has_mods_set(instr->dest[0]) &&
             pco_ref_get_chans(instr->src[0]) == 1;

   case PCO_OP_DITR:
   case PCO_OP_DITRP: {
      unsigned count_src = instr->op == PCO_OP_DITR ? 2 : 3;
      if (instr->num_dests != 1 || instr->num_srcs != count_src + 1 ||
          pco_instr_get_f16(instr) || !pco_ref_is_temp(instr->dest[0]) ||
          !pco_ref_is_drc(instr->src[0]) ||
          !pco_ref_is_imm(instr->src[count_src]))
         return false;
      unsigned chans = pco_ref_get_imm(instr->src[count_src]);
      if (!chans || chans > 4 || pco_ref_get_chans(instr->dest[0]) != chans)
         return false;
      for (unsigned s = 1; s < count_src; ++s) {
         if (!pco_ref_is_reg(instr->src[s]) ||
             pco_ref_get_reg_class(instr->src[s]) != PCO_REG_CLASS_COEFF)
            return false;
      }
      return true;
   }

   case PCO_OP_ITRSMP: {
      if (instr->num_dests != 1 || instr->num_srcs != 6 ||
          !pco_ref_is_temp(instr->dest[0]) || !pco_ref_is_drc(instr->src[0]) ||
          !pco_ref_is_imm(instr->src[5]) ||
          pco_ref_get_chans(instr->dest[0]) != pco_ref_get_imm(instr->src[5]) ||
          pco_instr_get_sched(instr) != PCO_SCHED_WDF)
         return false;
      for (unsigned s = 1; s < 5; s++) {
         pco_ref src = instr->src[s];
         if (!pco_ref_is_reg(src) || pco_ref_has_mods_set(src) ||
             pco_ref_get_reg_class(src) != (s < 3 ? PCO_REG_CLASS_COEFF : PCO_REG_CLASS_SHARED))
            return false;
      }
      return true;
   }

   case PCO_OP_SMP: {
      if (instr->num_dests != 1 || instr->num_srcs != 6 ||
          pco_instr_get_f16(instr) || pco_instr_get_wrt(instr) ||
          pco_instr_get_sb_mode(instr) != PCO_SB_MODE_NONE ||
          pco_instr_get_proj(instr) || pco_instr_get_array(instr) ||
          pco_instr_get_lod_mode(instr) != (vertex_sample ? PCO_LOD_MODE_REPLACE : PCO_LOD_MODE_NORMAL) ||
          pco_instr_get_pplod(instr) != vertex_sample || pco_instr_get_tao(instr) ||
          pco_instr_get_soo(instr) || pco_instr_get_sno(instr) ||
          !pco_ref_is_temp(instr->dest[0]) ||
          !pco_ref_is_drc(instr->src[0]) ||
          !pco_ref_is_imm(instr->src[5]) ||
          !pco_ref_is_null(instr->src[4]))
         return false;
      unsigned chans = pco_ref_get_imm(instr->src[5]);
      if (!chans || chans > 4 || pco_ref_get_chans(instr->dest[0]) != chans)
         return false;
      for (unsigned s = 1; s <= 3; s += 2) {
         if (!pco_ref_is_reg(instr->src[s]) ||
             pco_ref_get_reg_class(instr->src[s]) != PCO_REG_CLASS_SHARED ||
             pco_ref_get_chans(instr->src[s]) != 4)
            return false;
      }
      unsigned coords;
      switch (pco_instr_get_dim(instr)) {
      case PCO_DIM_1D: coords = 1; break;
      case PCO_DIM_2D: coords = 2; break;
      case PCO_DIM_3D: coords = 3; break;
      default: return false;
      }
      return pco_ref_is_temp(instr->src[2]) &&
             pco_ref_get_chans(instr->src[2]) == coords + vertex_sample;
   }

   default:
      return false;
   }
}

static bool has_known_reuse_spans(pco_instr *instr)
{
   return known_register_spans(instr, false);
}

static bool overlaps_temp(pco_ref ref, pco_ref temp)
{
   return pco_ref_is_temp(ref) && pco_refs_are_overlapping_regs(ref, temp);
}

static bool can_pair_scalar_alu(pco_instr *first, pco_instr *second);
static bool can_pair_mixed_scalar_alu(pco_instr *first, pco_instr *second);

/* Adjacent instructions that the homogeneous pass, or with mixed set also the
 * mixed pass in either phase order, may issue in one group. */
static bool adjacent_pair_legal(pco_instr *first, pco_instr *second, bool mixed)
{
   return can_pair_scalar_alu(first, second) ||
          (mixed && (can_pair_mixed_scalar_alu(first, second) ||
                     can_pair_mixed_scalar_alu(second, first)));
}

/* Preserve every currently legal adjacent dual-ALU pair. Reuse can otherwise
 * introduce a physical WAR between two consumers sharing the same old value.
 * These stack copies are inspected only; no list links or real IR are changed.
 */
static bool reuse_preserves_pairing(pco_instr *producer, pco_ref replacement, bool mixed)
{
   pco_ref original = producer->dest[0];
   bool original_live = false;
   bool past_overwrite = false;
   pco_instr *prev = NULL;
   pco_instr projected_prev;
   pco_ref prev_src[3], prev_dest[1];

   pco_instr *start = pco_prev_instr(producer);
   if (!start || start->parent_block != producer->parent_block)
      start = producer;

   for (pco_instr *instr = start;
        instr && instr->parent_block == producer->parent_block;
        instr = pco_next_instr(instr)) {
      if (!is_pairable_scalar_alu(instr, 0)) {
         if (original_live) {
            pco_foreach_instr_dest (dest, instr)
               if (overlaps_temp(*dest, original)) {
                  original_live = false;
                  past_overwrite = true;
               }
         }
         if (past_overwrite)
            break;
         prev = NULL;
         continue;
      }
      pco_instr projected = *instr;
      pco_ref src[3], dest[1];
      projected.src = src;
      projected.dest = dest;
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         src[s] = instr->src[s];
         if (original_live && overlaps_temp(src[s], original))
            src[s].val = replacement.val;
      }
      dest[0] = instr->dest[0];
      bool overwrote_here = false;
      if (instr == producer) {
         dest[0].val = replacement.val;
         original_live = true;
      } else if (original_live && overlaps_temp(dest[0], original)) {
         original_live = false;
         overwrote_here = true;
      }

      if (prev && adjacent_pair_legal(prev, instr, mixed) &&
          !adjacent_pair_legal(&projected_prev, &projected, mixed))
         return false;

      if (past_overwrite)
         break;
      if (overwrote_here)
         past_overwrite = true;

      projected_prev = projected;
      projected_prev.src = prev_src;
      projected_prev.dest = prev_dest;
      for (unsigned s = 0; s < instr->num_srcs; ++s)
         prev_src[s] = src[s];
      prev_dest[0] = dest[0];
      prev = instr;
   }
   return true;
}

/* The old value of replacement must be dead at producer. The replacement
 * cannot be overwritten before the last use of producer's result. Only scalar
 * ALU uses may be rewritten: a component of a vector source cannot be renamed
 * independently without breaking the contiguous-register constraint.
 */
static bool can_reuse_scalar_temp_pairs(pco_instr *producer, pco_ref replacement,
                                        bool explicit_scalar_users, bool mixed)
{
   pco_ref original = producer->dest[0];
   if (!pco_ref_is_temp(replacement) ||
       pco_ref_get_chans(replacement) != 1 ||
       pco_ref_get_bits(replacement) != 32 || replacement.val == original.val)
      return false;

   bool original_live = true;
   bool replacement_written = false;
   bool used = false;
   for (pco_instr *instr = pco_next_instr(producer);
        instr && instr->parent_block == producer->parent_block;
        instr = pco_next_instr(instr)) {
      pco_foreach_instr_src (psrc, instr) {
         if (!replacement_written && overlaps_temp(*psrc, replacement))
            return false;

         if (!original_live || !overlaps_temp(*psrc, original))
            continue;

         if (replacement_written || (!explicit_scalar_users && !is_pairable_scalar_alu(instr, 0)) ||
             pco_ref_get_chans(*psrc) != 1 ||
             pco_ref_get_bits(*psrc) != 32)
            return false;
         used = true;
      }

      pco_foreach_instr_dest (pdest, instr) {
         if (overlaps_temp(*pdest, original))
            original_live = false;
         if (overlaps_temp(*pdest, replacement))
            replacement_written = true;
      }
      if (!original_live && replacement_written)
         break;
   }

   return used && reuse_preserves_pairing(producer, replacement, mixed);
}

static bool can_reuse_scalar_temp(pco_instr *producer, pco_ref replacement,
                                  bool explicit_scalar_users)
{
   return can_reuse_scalar_temp_pairs(producer, replacement, explicit_scalar_users, false);
}

static void reuse_scalar_temp(pco_instr *producer, pco_ref replacement)
{
   pco_ref original = producer->dest[0];
   producer->dest[0].val = replacement.val;

   for (pco_instr *instr = pco_next_instr(producer);
        instr && instr->parent_block == producer->parent_block;
        instr = pco_next_instr(instr)) {
      pco_foreach_instr_src (psrc, instr) {
         if (overlaps_temp(*psrc, original))
            psrc->val = replacement.val;
      }

      /* Read/modify/write uses the old value before producing the new one. */
      bool overwritten = false;
      pco_foreach_instr_dest (dest, instr)
         overwritten |= overlaps_temp(*dest, original);
      if (overwritten)
         break;
   }
}

static bool reuse_scalar_temps_in_tail(pco_instr *first)
{
   bool progress = false;
   for (pco_instr *instr = first;
        instr && instr->parent_block == first->parent_block;
        instr = pco_next_instr(instr)) {
      if (!is_pairable_scalar_alu(instr, 0))
         continue;

      pco_foreach_instr_src (psrc, instr) {
         if (psrc->val >= instr->dest[0].val || !can_reuse_scalar_temp(instr, *psrc, false))
            continue;

         reuse_scalar_temp(instr, *psrc);
         progress = true;
         break;
      }
   }
   return progress;
}

/* A new value can reuse a register that its neighbor still reads. Keep the
 * ordinary dual-ALU alias rules and place the new value in an already
 * allocated, dead scalar register when that makes the pair legal. Different
 * FADD/FMUL/FMAD operations use the mixed pair rules, and the renaming must
 * then also keep every other adjacent mixed pair legal. */
static bool reassign_pair_dest(pco_instr *first, pco_instr *second)
{
   if (!second || first->parent_block != second->parent_block ||
       !is_pairable_scalar_alu(first, 0) ||
       !is_pairable_scalar_alu(second, 1) ||
       pco_instr_get_sat(first) != pco_instr_get_sat(second))
      return false;
   bool mixed = first->op != second->op;
   bool aliases_read = false;
   pco_foreach_instr_src (src, first)
      aliases_read |= overlaps_temp(*src, second->dest[0]);
   if (!aliases_read || overlaps_temp(first->dest[0], second->dest[0]))
      return false;

   pco_ref dest = second->dest[0];
   pco_instr projected = *second;
   projected.dest = &dest;
   pco_func *func = first->parent_func;
   pco_shader *shader = func->parent_shader;
   unsigned allocated =
      func->temps == shader->data.common.temps
         ? MIN2(ALIGN_POT(func->temps, ROGUE_USRM_GRANULARITY_IN_REGISTERS),
                rogue_get_temps(shader->ctx->dev_info))
         : func->temps;
   for (unsigned reg = 0; reg < allocated; ++reg) {
      dest.val = reg;
      bool legal = mixed ? can_pair_mixed_scalar_alu(first, &projected) :
                           can_pair_scalar_alu(first, &projected);
      if (legal && can_reuse_scalar_temp_pairs(second, dest, true, mixed)) {
         reuse_scalar_temp(second, dest);
         if (reg >= func->temps)
            func->temps = shader->data.common.temps = reg + 1;
         return true;
      }
   }
   return false;
}

static void scalar_pair_update_drc(const pco_instr *instr, unsigned *pending)
{
   if (instr->op == PCO_OP_SMP)
      *pending |= BITFIELD_BIT(pco_ref_get_drc(instr->src[0]));
   else if (instr->op == PCO_OP_WDF)
      *pending &= ~BITFIELD_BIT(pco_ref_get_drc(instr->src[0]));
}

static void reassign_block_pair_dests(pco_block *block)
{
   unsigned pending = 0;
   pco_instr *first = pco_first_instr(block);
   while (first && first->parent_block == block) {
      scalar_pair_update_drc(first, &pending);
      pco_instr *second = pco_next_instr(first);
      if (!pending &&
          (can_pair_scalar_alu(first, second) || reassign_pair_dest(first, second))) {
         if (second && second->parent_block == block)
            scalar_pair_update_drc(second, &pending);
         first = pco_next_instr(second);
      } else {
         first = second;
      }
   }
}

/* Restrict the first implementation to one entry block, no indexed register
 * accesses, no spill reservations, and a final pure ALU/pixel-pack tail entered
 * with no pending DRC operations. Thus no new lifetime crosses control flow,
 * output sources stay contiguous, and asynchronous reads cannot observe a
 * source TEMP being overwritten earlier than before.
 */
static void reuse_scalar_temps(pco_shader *shader)
{
   if (shader->is_internal || shader->data.common.spilled_temps ||
       !list_is_singular(&shader->funcs))
      return;

   pco_foreach_func_in_shader (func, shader) {
      if (func->num_params || !list_is_singular(&func->body))
         return;
      pco_cf_node *node = pco_cf_node_head(&func->body);
      if (node->type != PCO_CF_NODE_TYPE_BLOCK)
         return;

      pco_block *block = pco_cf_node_as_block(node);
      pco_instr *tail = NULL;
      unsigned pending_drcs = 0;
      pco_foreach_instr_in_block (instr, block) {
         if (!has_known_reuse_spans(instr))
            return;

         pco_foreach_instr_dest (pdest, instr) {
            if (pco_ref_is_idx_reg(*pdest) ||
                (pco_ref_is_reg(*pdest) && pco_ref_get_bits(*pdest) != 32))
               return;
         }
         pco_foreach_instr_src (psrc, instr) {
            if (pco_ref_is_idx_reg(*psrc) ||
                (pco_ref_is_reg(*psrc) && pco_ref_get_bits(*psrc) != 32))
               return;
            if (!pco_ref_is_drc(*psrc))
               continue;
            if (psrc->val >= 32)
               return;

            unsigned bit = 1U << psrc->val;
            if (instr->op == PCO_OP_WDF ||
                ((instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP ||
                  instr->op == PCO_OP_ITRSMP) &&
                 pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX &&
                 pco_instr_get_sched(instr) == PCO_SCHED_WDF))
               pending_drcs &= ~bit;
            else
               pending_drcs |= bit;
         }

         if (!is_reuse_tail_instr(instr) || pending_drcs)
            tail = NULL;
         else if (!tail)
            tail = instr;
      }

      if (!tail || !reuse_scalar_temps_in_tail(tail))
         return;

      unsigned temps = 0;
      pco_foreach_instr_in_block (instr, block) {
         pco_foreach_instr_dest (pdest, instr) {
            if (pco_ref_is_temp(*pdest))
               temps = MAX2(temps, pdest->val + pco_ref_get_chans(*pdest));
         }
         pco_foreach_instr_src (psrc, instr) {
            if (pco_ref_is_temp(*psrc))
               temps = MAX2(temps, psrc->val + pco_ref_get_chans(*psrc));
         }
      }
      assert(temps <= func->temps);
      func->temps = temps;
      shader->data.common.temps = temps;
   }
}

/* The broader pairing census still has no hidden accesses. Interpolation
 * is complete before any ordinary instruction, and every later TEMP span
 * is directly encoded, synchronous, and independent of P0. */
static bool scalar_pair_block_safe(pco_block *block)
{
   bool scalar_started = false;
   pco_foreach_instr_in_block (instr, block) {
      if (pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr))
         return false;
      if (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP) {
         if (scalar_started || pco_instr_get_sched(instr) != PCO_SCHED_WDF ||
             !has_known_reuse_spans(instr))
            return false;
      } else {
         scalar_started = true;
         if (!is_reuse_tail_instr(instr)) {
            switch (instr->op) {
            case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG: case PCO_OP_FEXP:
            case PCO_OP_MIN: case PCO_OP_MAX: case PCO_OP_MBYP:
            case PCO_OP_BCMP: case PCO_OP_SCMP:
            case PCO_OP_BCMP_ZSEL_TRUE: case PCO_OP_BCMP_ZSEL_FALSE:
            case PCO_OP_BCSEL: case PCO_OP_CSEL: case PCO_OP_ISNAN_CSEL:
            case PCO_OP_FADD_CSEL:
               if (instr->num_dests != 1 || !pco_ref_is_temp(instr->dest[0]) ||
                   pco_ref_get_chans(instr->dest[0]) != 1 || pco_instr_get_rpt(instr) != 1)
                  return false;
               break;
            case PCO_OP_SCMP_COMPLEMENTS:
            case PCO_OP_MINMAX:
               if (instr->num_dests != 2 || !pco_ref_is_temp(instr->dest[0]) ||
                   pco_ref_get_chans(instr->dest[0]) != 1 ||
                   !pco_ref_is_temp(instr->dest[1]) ||
                   pco_ref_get_chans(instr->dest[1]) != 1 ||
                   pco_instr_get_rpt(instr) != 1)
                  return false;
               break;
            case PCO_OP_SMP: case PCO_OP_WDF: case PCO_OP_ITRSMP:
               if (!has_known_reuse_spans(instr) ||
                   instr->src[0].val >= _PCO_DRC_COUNT)
                  return false;
               break;
            case PCO_OP_UNPCK:
               /* A synchronous read of the packed pixel output, such as the
                * destination color for shader blending. Each repeat writes
                * one explicit TEMP of the destination span. */
               if (instr->num_dests != 1 || instr->num_srcs != 1 ||
                   !pco_ref_is_temp(instr->dest[0]) ||
                   pco_ref_has_mods_set(instr->dest[0]) ||
                   !pco_ref_is_reg(instr->src[0]) ||
                   pco_ref_get_reg_class(instr->src[0]) != PCO_REG_CLASS_PIXOUT ||
                   pco_ref_get_chans(instr->src[0]) != 1 ||
                   pco_ref_has_mods_set(instr->src[0]) || pco_instr_get_atom(instr) ||
                   pco_instr_get_end(instr) || !reuse_pack_channels(instr) ||
                   pco_instr_get_rpt(instr) != reuse_pack_channels(instr) ||
                   pco_ref_get_chans(instr->dest[0]) != pco_instr_get_rpt(instr))
                  return false;
               break;
            case PCO_OP_UVSW_WRITE:
               if (instr->num_dests || instr->num_srcs != 2 ||
                   !pco_ref_is_temp(instr->src[0]) ||
                   pco_ref_get_bits(instr->src[0]) != 32 ||
                   pco_ref_has_mods_set(instr->src[0]) ||
                   pco_ref_get_chans(instr->src[0]) != pco_instr_get_rpt(instr) ||
                   !pco_ref_is_imm(instr->src[1]))
                  return false;
               break;
            case PCO_OP_UVSW_EMIT_ENDTASK:
               if (instr->num_dests || instr->num_srcs)
                  return false;
               break;
            case PCO_OP_UVSW_WRITE_EMIT_ENDTASK:
               if (instr->num_dests || instr->num_srcs != 2 ||
                   !pco_ref_is_temp(instr->src[0]) ||
                   pco_ref_get_bits(instr->src[0]) != 32 ||
                   pco_ref_get_chans(instr->src[0]) != 1 ||
                   pco_ref_has_mods_set(instr->src[0]) ||
                   !pco_ref_is_imm(instr->src[1]))
                  return false;
               break;
            default:
               return false;
            }
         }
      }
      pco_foreach_instr_src (ref, instr)
         if (pco_ref_is_pred(*ref) || pco_ref_is_idx_reg(*ref) ||
             (pco_ref_is_reg(*ref) && pco_ref_get_bits(*ref) != 32))
            return false;
      pco_foreach_instr_dest (ref, instr)
         if (pco_ref_is_pred(*ref) || pco_ref_is_idx_reg(*ref) ||
             (pco_ref_is_reg(*ref) && pco_ref_get_bits(*ref) != 32))
            return false;
   }
   return true;
}

/* These additional explicit spans are used only to prove an unread result
 * lane. They do not authorize moving any wait or instruction.
 */
static bool sample_alpha_span_known(pco_instr *instr)
{
   if (instr->num_dests != 1 || !pco_ref_is_temp(instr->dest[0]))
      return false;

   unsigned srcs;
   switch (instr->op) {
   case PCO_OP_MBYP: {
      unsigned rpt = pco_instr_get_rpt(instr);
      return instr->num_srcs == 1 && rpt >= 2 && rpt <= 4 &&
             pco_ref_is_reg(instr->src[0]) &&
             pco_ref_get_chans(instr->dest[0]) == rpt &&
             pco_ref_get_chans(instr->src[0]) == rpt &&
             !pco_ref_has_mods_set(instr->src[0]);
   }
   case PCO_OP_BCMP: srcs = 2; break;
   case PCO_OP_BCSEL: srcs = 3; break;
   case PCO_OP_LOGICAL: srcs = 4; break;
   default: return false;
   }

   if (instr->num_srcs != srcs || pco_instr_get_rpt(instr) != 1 ||
       pco_ref_get_chans(instr->dest[0]) != 1)
      return false;

   for (unsigned s = 0; s < srcs; ++s) {
      pco_ref ref = instr->src[s];
      if (instr->op == PCO_OP_LOGICAL && !(s & 1) && pco_ref_is_null(ref))
         continue;
      if (!pco_ref_is_reg(ref) || pco_ref_get_chans(ref) != 1)
         return false;
   }
   return true;
}

/* rogue_get_temps() caps the hardware allocation at 248 TEMP words. */
enum { SAMPLE_ALPHA_TEMP_LIMIT = 248 };

static bool sample_alpha_temp_valid(pco_ref ref, unsigned temps)
{
   if (!pco_ref_is_temp(ref))
      return true;
   unsigned base = pco_ref_get_reg_index(ref);
   return base < temps && pco_ref_get_chans(ref) <= temps - base;
}

static bool ordinary_tagged_sample(pco_instr *instr)
{
   /* The shared preflight already checks the full-word spans, DRC, ordinary
    * result mode and lack of extra addressing operands.
    */
   return instr->op == PCO_OP_SMP && pco_instr_get_dim(instr) == PCO_DIM_2D &&
          pco_instr_get_fcnorm(instr) && !pco_instr_get_integer(instr) &&
          !pco_instr_get_nncoords(instr) &&
          pco_ref_get_imm(instr->src[5]) == 4;
}

/* Admit a single fragment block whose DRC operations have already been drained
 * by the existing scheduler. Reuse the explicit full-width span model above;
 * unfamiliar opcodes, packed/implicit sample results, stores, spills, indexed
 * accesses and control flow retain the original scheduling.
 *
 * This preflight happens before any list mutation. In particular, a matching
 * SMP/WDF pair must not conceal an older outstanding operation on either DRC.
 */
enum sample_block_check { CHECK_WAITS, CHECK_ALPHA, CHECK_LOCAL_WAITS };

static pco_block *checked_sample_wait_block(pco_shader *shader, enum sample_block_check check)
{
   const bool alpha_proof = check == CHECK_ALPHA;
   const bool local = check == CHECK_LOCAL_WAITS;
   const bool vertex = shader->stage == MESA_SHADER_VERTEX && !alpha_proof &&
                       shader->data.common.native_texture_fetch;
   if (shader->is_internal || (!vertex && shader->stage != MESA_SHADER_FRAGMENT) ||
       shader->data.common.spilled_temps || !list_is_singular(&shader->funcs))
      return NULL;

   pco_func *func = pco_entrypoint(shader);
   if (!func || func->num_params ||
       (!local && !list_is_singular(&func->body)) ||
       list_is_empty(&func->body))
      return NULL;
   pco_cf_node *node = pco_cf_node_head(&func->body);
   if (node->type != PCO_CF_NODE_TYPE_BLOCK)
      return NULL;
   pco_block *block = pco_cf_node_as_block(node);
   unsigned pending = 0;
   unsigned temps = func->temps;
   bool tagged = false;
   if (alpha_proof && temps > SAMPLE_ALPHA_TEMP_LIMIT)
      return NULL;

   pco_foreach_instr_in_block (instr, block) {
      if (local && (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP ||
                    instr->op == PCO_OP_ITRSMP)) {
         /* A self-waiting iterator is a boundary even if it interpolates
          * more channels than the scalar register-span model represents.
          */
         if (pending || !pco_instr_has_default_exec(instr) ||
             pco_instr_get_sched(instr) != PCO_SCHED_WDF)
            return NULL;
         continue;
      }
      if ((vertex || local) && instr->op != PCO_OP_SMP && instr->op != PCO_OP_WDF) {
         /* Other instructions are boundaries unless sample_wait_scalar()
          * proves them safe. No implicit or outstanding DRC may cross one. */
         if (pending || pco_op_info[instr->op].has_target_cf_node)
            return NULL;
         pco_foreach_instr_src (src, instr) {
            if (pco_ref_is_drc(*src))
               return NULL;
         }
         continue;
      }
      if ((!known_register_spans(instr, vertex) &&
           !(alpha_proof && sample_alpha_span_known(instr))) ||
          (pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr)))
         return NULL;

      if (alpha_proof) {
         if ((pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
             (instr->op != PCO_OP_PCK &&
              ((pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
               (pco_instr_has_end(instr) && pco_instr_get_end(instr)))))
            return NULL;
         if (instr->omit_sample_alpha) {
            if (!ordinary_tagged_sample(instr))
               return NULL;
            tagged = true;
         }
      }

      pco_foreach_instr_dest (pdest, instr) {
         if (!pco_ref_is_reg(*pdest) || pco_ref_get_bits(*pdest) != 32 ||
             pco_ref_has_mods_set(*pdest) ||
             (alpha_proof && !sample_alpha_temp_valid(*pdest, temps)))
            return NULL;
      }
      unsigned drcs = 0, bit = 0;
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_idx_reg(*psrc) ||
             (pco_ref_is_reg(*psrc) && pco_ref_get_bits(*psrc) != 32))
            return NULL;
         if (alpha_proof &&
             ((!pco_ref_is_reg(*psrc) && !pco_ref_is_null(*psrc) &&
               !pco_ref_is_imm(*psrc) && !pco_ref_is_drc(*psrc)) ||
              !sample_alpha_temp_valid(*psrc, temps)))
            return NULL;
         if (!pco_ref_is_drc(*psrc))
            continue;
         if (psrc->val >= _PCO_DRC_COUNT || pco_ref_has_mods_set(*psrc))
            return NULL;
         bit = 1U << psrc->val;
         ++drcs;
      }

      if (instr->op == PCO_OP_WDF) {
         if (drcs != 1 || pending != bit)
            return NULL;
         pending = 0;
      } else if (pending) {
         /* Require an immediate matching WDF in the input to this pass. */
         return NULL;
      } else if (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP ||
                 instr->op == PCO_OP_ITRSMP) {
         if (drcs != 1 || pco_instr_get_sched(instr) != PCO_SCHED_WDF)
            return NULL;
      } else if (instr->op == PCO_OP_SMP) {
         if (drcs != 1 || pco_instr_get_olchk(instr) ||
             pco_instr_get_atom(instr) || pco_instr_get_end(instr) ||
             pco_instr_get_schedswap(instr) != PCO_SCHEDSWAP_NONE)
            return NULL;
         pco_foreach_instr_src (psrc, instr) {
            if (pco_ref_has_mods_set(*psrc))
               return NULL;
         }
         pending = bit;
      } else if (drcs) {
         return NULL;
      }
   }

   return pending || (alpha_proof && !tagged) ? NULL : block;
}

/* The preflight establishes straight-line default execution, explicit
 * full-word TEMP spans and immediate matching waits. Inspect the live physical
 * version of the fourth word, not every later occurrence of its register
 * number. In reverse order: inspect the new result, kill writes, then add
 * reads (including an SMP that uses its own destination as coords).
 */
static void retain_unread_sample_alpha(pco_block *block)
{
   BITSET_DECLARE(live, SAMPLE_ALPHA_TEMP_LIMIT);
   BITSET_ZERO(live);
   pco_foreach_instr_in_block_rev (instr, block) {
      if (instr->omit_sample_alpha &&
          BITSET_TEST(live, pco_ref_get_reg_index(instr->dest[0]) + 3))
         instr->omit_sample_alpha = false;

      pco_foreach_instr_dest (dest, instr) {
         if (pco_ref_is_temp(*dest)) {
            unsigned base = pco_ref_get_reg_index(*dest);
            for (unsigned c = 0; c < pco_ref_get_chans(*dest); ++c)
               BITSET_CLEAR(live, base + c);
         }
      }
      pco_foreach_instr_src (src, instr) {
         if (pco_ref_is_temp(*src)) {
            unsigned base = pco_ref_get_reg_index(*src);
            for (unsigned c = 0; c < pco_ref_get_chans(*src); ++c)
               BITSET_SET(live, base + c);
         }
      }
   }
}

static pco_block *mark_unread_sample_alpha(pco_shader *shader)
{
   pco_block *block = checked_sample_wait_block(shader, CHECK_ALPHA);
   if (block)
      retain_unread_sample_alpha(block);
   return block;
}

static void trim_unread_sample_alpha(pco_instr *instr, bool allow_scheduled)
{
   if (!instr->omit_sample_alpha)
      return;

   assert(ordinary_tagged_sample(instr));
   instr->omit_sample_alpha = false;
   /* This BVNC also supports RGB results on normal SCHEDSWAP requests. */
   enum pco_schedswap swap = pco_instr_get_schedswap(instr);
   if (swap != PCO_SCHEDSWAP_NONE &&
       (!allow_scheduled || swap != PCO_SCHEDSWAP_SWAP ||
        pco_instr_get_mcu_cache_mode_ld(instr) != PCO_MCU_CACHE_MODE_LD_NORMAL))
      return;

   instr->dest[0] = pco_ref_chans(instr->dest[0], 3);
   instr->src[5] = pco_ref_imm8(3);
}

/* Only ordinary scalar operations may run while the sample is pending. Keep
 * arithmetic, source modifiers, rounding and the order among these operations
 * intact. All memory, DRC, derivative, predicate, output and end/repeat/atomic
 * boundaries stop the window, including the next SMP even on a different DRC.
 */
static bool sample_wait_unary(const pco_instr *instr)
{
   if (!pco_instr_has_default_exec(instr) || pco_instr_get_rpt(instr) != 1 ||
       pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
       pco_instr_get_end(instr) || instr->num_dests != 1 || instr->num_srcs != 1)
      return false;

   pco_ref dest = instr->dest[0], src = instr->src[0];
   if (!pco_ref_is_temp(dest) || pco_ref_get_bits(dest) != 32 ||
       pco_ref_get_chans(dest) != 1 || pco_ref_has_mods_set(dest) ||
       pco_ref_get_bits(src) != 32 || pco_ref_get_chans(src) != 1)
      return false;
   if (instr->op == PCO_OP_MOVI32)
      return pco_ref_is_imm(src) && !pco_ref_has_mods_set(src);
   if (!pco_ref_is_reg(src) || src.oneminus || src.clamp || src.flr || src.elem)
      return false;
   enum pco_reg_class cls = pco_ref_get_reg_class(src);
   return cls == PCO_REG_CLASS_TEMP || cls == PCO_REG_CLASS_CONST ||
          cls == PCO_REG_CLASS_SHARED || cls == PCO_REG_CLASS_VTXIN;
}

static bool sample_wait_scalar(pco_instr *instr)
{
   return is_pairable_scalar_alu(instr, 0) ||
          ((instr->op == PCO_OP_MBYP || instr->op == PCO_OP_MOVI32) &&
           sample_wait_unary(instr));
}

static bool sample_wait_pure_select(const pco_instr *instr)
{
   if (!pco_instr_has_default_exec(instr) ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1) ||
       (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
       instr->num_dests != 1)
      return false;

   pco_ref dest = instr->dest[0];
   if (!pco_ref_is_temp(dest) || pco_ref_get_bits(dest) != 32 ||
       pco_ref_get_chans(dest) != 1 || pco_ref_has_mods_set(dest))
      return false;

   pco_foreach_instr_src (psrc, instr) {
      pco_ref src = *psrc;
      if (instr->op == PCO_OP_LOGICAL && pco_ref_is_null(src))
         continue;
      if (!pco_ref_is_reg(src) || pco_ref_is_idx_reg(src) ||
          pco_ref_get_bits(src) != 32 || pco_ref_get_chans(src) != 1 ||
          src.oneminus || src.clamp || src.elem)
         return false;
      enum pco_reg_class cls = pco_ref_get_reg_class(src);
      if (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_CONST &&
          cls != PCO_REG_CLASS_SHARED && cls != PCO_REG_CLASS_VTXIN)
         return false;
   }
   return true;
}

/* Unary arithmetic and side-effect-free scalar compare/select have explicit
 * scalar registers and consume no DRC or P0 state. Keep these instructions in
 * order while sinking the original wait. Later passes that move the arithmetic
 * itself retain their own admissible set.
 */
static bool sample_wait_step(pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG: case PCO_OP_FEXP:
   case PCO_OP_FDSX: case PCO_OP_FDSY:
      return sample_wait_unary(instr);
   case PCO_OP_MIN: case PCO_OP_MAX:
   case PCO_OP_BCMP: case PCO_OP_BCSEL:
   case PCO_OP_CSEL: case PCO_OP_ISNAN_CSEL: case PCO_OP_FADD_CSEL:
   case PCO_OP_BCMP_ZSEL_TRUE: case PCO_OP_BCMP_ZSEL_FALSE:
      return sample_wait_pure_select(instr);
   case PCO_OP_LOGICAL:
      return instr->num_srcs == 4 &&
             pco_ref_is_null(instr->src[0]) && pco_ref_is_null(instr->src[2]) &&
             sample_wait_pure_select(instr);
   default:
      return sample_wait_scalar(instr);
   }
}

static bool independent_of_sample(pco_instr *instr, const pco_instr *sample)
{
   /* Pending sample writes must not race with any group read or write. */
   pco_foreach_instr_dest (dest, instr) {
      if (pco_refs_are_overlapping_regs(*dest, sample->dest[0]))
         return false;
      /* Keep the complete sample input spans intact until its WDF. */
      pco_foreach_instr_src (src, sample) {
         if (pco_ref_is_reg(*src) && pco_refs_are_overlapping_regs(*dest, *src))
            return false;
      }
   }
   pco_foreach_instr_src (src, instr) {
      if (pco_ref_is_reg(*src) &&
          pco_refs_are_overlapping_regs(*src, sample->dest[0]))
         return false;
   }
   return true;
}

/* One request on each DRC, with no cross-request physical RAW/WAR/WAW.
 * Protect all inputs until both original waits have completed; do not assume
 * that sample coordinates/descriptors have been latched when the SMP issues.
 */
static bool independent_sample_pair(const pco_instr *first, const pco_instr *second)
{
   if (pco_refs_are_overlapping_regs(first->dest[0], second->dest[0]))
      return false;
   pco_foreach_instr_src (src, first) {
      if (pco_ref_is_reg(*src) &&
          pco_refs_are_overlapping_regs(second->dest[0], *src))
         return false;
   }
   pco_foreach_instr_src (src, second) {
      if (pco_ref_is_reg(*src) &&
          pco_refs_are_overlapping_regs(first->dest[0], *src))
         return false;
   }
   return true;
}

static void pack_sample_coord_copies(pco_block *block, bool forward_only);

static bool checked_local_sample_wait_in_block(pco_block *block)
{
   unsigned pending = 0;
   bool has_smp = false;

   pco_foreach_instr_in_block (instr, block) {
      if (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP ||
          instr->op == PCO_OP_ITRSMP) {
         if (pending || !pco_instr_has_default_exec(instr) ||
             pco_instr_get_sched(instr) != PCO_SCHED_WDF)
            return false;
         continue;
      }
      if (instr->op != PCO_OP_SMP && instr->op != PCO_OP_WDF) {
         if (pending || pco_op_info[instr->op].has_target_cf_node)
            return false;
         pco_foreach_instr_src (src, instr) {
            if (pco_ref_is_drc(*src))
               return false;
         }
         continue;
      }
      if (!known_register_spans(instr, false) ||
          (pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr)))
         return false;

      pco_foreach_instr_dest (pdest, instr) {
         if (!pco_ref_is_reg(*pdest) || pco_ref_get_bits(*pdest) != 32 ||
             pco_ref_has_mods_set(*pdest))
            return false;
      }
      unsigned drcs = 0, bit = 0;
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_idx_reg(*psrc) ||
             (pco_ref_is_reg(*psrc) && pco_ref_get_bits(*psrc) != 32))
            return false;
         if (!pco_ref_is_drc(*psrc))
            continue;
         if (psrc->val >= _PCO_DRC_COUNT || pco_ref_has_mods_set(*psrc))
            return false;
         bit = 1U << psrc->val;
         ++drcs;
      }

      if (instr->op == PCO_OP_WDF) {
         if (drcs != 1 || pending != bit)
            return false;
         pending = 0;
      } else if (pending) {
         return false;
      } else if (instr->op == PCO_OP_SMP) {
         if (drcs != 1 || pco_instr_get_olchk(instr) ||
             pco_instr_get_atom(instr) || pco_instr_get_end(instr) ||
             pco_instr_get_schedswap(instr) != PCO_SCHEDSWAP_NONE)
            return false;
         pco_foreach_instr_src (psrc, instr) {
            if (pco_ref_has_mods_set(*psrc))
               return false;
         }
         pending = bit;
         has_smp = true;
      }
   }

   return !pending && has_smp;
}

static bool schedule_sample_waits_in_block(pco_block *block, bool local, bool *paired_out)
{
   bool any_paired = false;
   if (local)
      pack_sample_coord_copies(block, true);

   pco_instr *sample = pco_first_instr(block);
   while (sample && sample->parent_block == block) {
      if (sample->op != PCO_OP_SMP) {
         sample = pco_next_instr(sample);
         continue;
      }
      pco_instr *wait = pco_next_instr(sample);
      assert(wait && wait->op == PCO_OP_WDF);
      assert(pco_refs_are_equal(wait->src[0], sample->src[0], false));
      pco_instr *last = wait;
      pco_instr *next = pco_next_instr(last);
      /* Bound the search for independent work before the original wait. */
      for (unsigned n = 0; n < 96 && next && next->parent_block == block; ++n) {
         if (!sample_wait_step(next) || !independent_of_sample(next, sample))
            break;
         last = next;
         next = pco_next_instr(next);
      }
      if (next && next->parent_block == block && next->op == PCO_OP_SMP &&
          independent_sample_pair(sample, next)) {
         pco_instr *second_wait = pco_next_instr(next);
         assert(second_wait && second_wait->op == PCO_OP_WDF);
         assert(pco_refs_are_equal(second_wait->src[0], next->src[0], false));
         /* The block preflight established no older request on either DRC and
          * an immediate matching wait after each original SMP. Issue the second
          * request on the other DRC, then retain both waits before allowing any
          * consumer, register reuse, third request, output or block exit.
          */
         enum pco_drc other = pco_ref_get_drc(sample->src[0]) == PCO_DRC_0 ?
                                PCO_DRC_1 : PCO_DRC_0;
         next->src[0] = pco_ref_drc(other);
         second_wait->src[0] = pco_ref_drc(other);
         list_del(&wait->link);
         list_add(&wait->link, &next->link);
         any_paired = true;
         /* Both counters are drained before processing another candidate.
          * Skipping the paired SMP also avoids treating the newly inserted
          * first wait as its original matching wait.
          */
         sample = pco_next_instr(second_wait);
         continue;
      }
      if (last != wait) {
         list_del(&wait->link);
         list_add(&wait->link, &last->link);
      }
      sample = pco_next_instr(sample);
   }

   if (paired_out)
      *paired_out = any_paired;
   return true;
}

static pco_block *schedule_sample_waits(pco_shader *shader, bool *paired,
                                        pco_block **local_blocks,
                                        bool *local_paired,
                                        unsigned *num_local_blocks,
                                        unsigned max_local_blocks)
{
   *paired = false;
   *num_local_blocks = 0;
   pco_block *block = checked_sample_wait_block(shader, CHECK_WAITS);
   if (block) {
      bool p = false;
      schedule_sample_waits_in_block(block, false, &p);
      *paired = p;
      return shader->stage == MESA_SHADER_VERTEX ? NULL : block;
   }

   if (shader->is_internal || shader->stage != MESA_SHADER_FRAGMENT ||
       !shader->data.common.native_texture_fetch ||
       shader->data.common.spilled_temps || !list_is_singular(&shader->funcs))
      return NULL;

   pco_func *func = pco_entrypoint(shader);
   if (!func || func->num_params || list_is_empty(&func->body))
      return NULL;

   pco_foreach_block_in_func (blk, func) {
      if (*num_local_blocks >= max_local_blocks)
         break;
      if (!checked_local_sample_wait_in_block(blk))
         continue;
      bool p = false;
      schedule_sample_waits_in_block(blk, true, &p);
      local_blocks[*num_local_blocks] = blk;
      local_paired[*num_local_blocks] = p;
      ++(*num_local_blocks);
   }

   return NULL;
}

static bool compute_mem_block_safe(pco_block *block)
{
   unsigned pending = 0;

   pco_foreach_instr_in_block (instr, block) {
      pco_foreach_instr_dest (pdest, instr) {
         if (pco_ref_is_idx_reg(*pdest) ||
             (pco_ref_is_reg(*pdest) && pco_ref_get_bits(*pdest) != 32))
            return false;
      }

      unsigned drcs = 0, bit = 0;
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_idx_reg(*psrc) ||
             (pco_ref_is_reg(*psrc) && pco_ref_get_bits(*psrc) != 32))
            return false;
         if (!pco_ref_is_drc(*psrc))
            continue;
         if (psrc->val >= _PCO_DRC_COUNT || pco_ref_has_mods_set(*psrc))
            return false;
         bit = 1U << psrc->val;
         ++drcs;
      }

      if (instr->op == PCO_OP_WDF) {
         if (drcs != 1 || pending != bit)
            return false;
         pending = 0;
      } else if (instr->op == PCO_OP_IDF) {
         if (drcs != 1 || pending != bit)
            return false;
      } else if (pending) {
         return false;
      } else if (drcs) {
         if (drcs != 1)
            return false;
         if ((instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP ||
              instr->op == PCO_OP_ITRSMP) &&
             pco_instr_get_sched(instr) == PCO_SCHED_WDF)
            continue;
         pending = bit;
      }
   }

   return pending == 0;
}

static bool compute_wait_step(const pco_instr *instr)
{
   if (pco_op_info[instr->op].has_target_cf_node)
      return false;
   if (pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr))
      return false;
   if (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1)
      return false;
   if (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr))
      return false;
   if (pco_instr_has_atom(instr) && pco_instr_get_atom(instr))
      return false;
   if (pco_instr_has_end(instr) && pco_instr_get_end(instr))
      return false;

   switch (instr->op) {
   case PCO_OP_MBYP:
   case PCO_OP_MOVI32:
   case PCO_OP_MBYP2:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_ADD64_32:
   case PCO_OP_IMADD64:
   case PCO_OP_UADD_CARRY:
   case PCO_OP_UADD_SAT:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_MINMAX:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FLOG:
   case PCO_OP_FEXP:
   case PCO_OP_BCMP:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
   case PCO_OP_ISNAN_CSEL:
   case PCO_OP_FADD_CSEL:
   case PCO_OP_BCMP_ZSEL_TRUE:
   case PCO_OP_BCMP_ZSEL_FALSE:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_CBS:
   case PCO_OP_FTB:
   case PCO_OP_REV:
   case PCO_OP_SHUFFLE:
   case PCO_OP_COPYSIGN:
   case PCO_OP_IBFE:
   case PCO_OP_UBFE:
   case PCO_OP_BFI:
   case PCO_OP_PCK:
   case PCO_OP_UNPCK:
      break;
   default:
      return false;
   }

   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_null(*pdest))
         continue;
      if (!pco_ref_is_temp(*pdest) || pco_ref_is_idx_reg(*pdest) ||
          pco_ref_get_bits(*pdest) != 32 || pco_ref_get_chans(*pdest) != 1)
         return false;
   }

   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_null(*psrc) || pco_ref_is_imm(*psrc))
         continue;
      if (!pco_ref_is_reg(*psrc) || pco_ref_is_idx_reg(*psrc) ||
          pco_ref_get_bits(*psrc) != 32 || pco_ref_get_chans(*psrc) != 1)
         return false;
      enum pco_reg_class cls = pco_ref_get_reg_class(*psrc);
      if (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_CONST &&
          cls != PCO_REG_CLASS_SHARED && cls != PCO_REG_CLASS_VTXIN &&
          cls != PCO_REG_CLASS_COEFF)
         return false;
   }

   return true;
}

static bool valid_compute_ld(const pco_instr *instr)
{
   if (instr->op != PCO_OP_LD || instr->num_dests != 1 || instr->num_srcs != 3)
      return false;
   if ((pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr)) ||
       pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
       pco_instr_get_end(instr))
      return false;
   return pco_ref_is_temp(instr->dest[0]) && pco_ref_is_drc(instr->src[0]) &&
          pco_ref_is_imm(instr->src[1]) && pco_ref_is_temp(instr->src[2]) &&
          pco_ref_get_chans(instr->dest[0]) == pco_ref_get_imm(instr->src[1]) &&
          pco_ref_get_chans(instr->src[2]) == 2;
}

static bool valid_compute_st32(const pco_instr *instr)
{
   if (instr->op != PCO_OP_ST32 || instr->num_dests != 0 || instr->num_srcs != 5)
      return false;
   if ((pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr)) ||
       pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
       pco_instr_get_end(instr) || pco_instr_get_idf(instr))
      return false;
   return pco_ref_is_temp(instr->src[0]) && pco_ref_is_drc(instr->src[1]) &&
          pco_ref_is_imm(instr->src[2]) && pco_ref_is_temp(instr->src[3]);
}

static bool independent_of_compute_mem(const pco_instr *instr,
                                       const pco_instr *mem_op)
{
   if (mem_op->op == PCO_OP_LD) {
      pco_foreach_instr_dest (dest, instr) {
         if (pco_ref_is_null(*dest))
            continue;
         if (pco_refs_are_overlapping_regs(*dest, mem_op->dest[0]) ||
             pco_refs_are_overlapping_regs(*dest, mem_op->src[2]))
            return false;
      }
      pco_foreach_instr_src (src, instr) {
         if (pco_ref_is_reg(*src) &&
             pco_refs_are_overlapping_regs(*src, mem_op->dest[0]))
            return false;
      }
      return true;
   }

   /* PCO_OP_ST32: protect all addr/data/mask source registers until WDF. */
   pco_foreach_instr_dest (dest, instr) {
      if (pco_ref_is_null(*dest))
         continue;
      pco_foreach_instr_src (src, mem_op) {
         if (pco_ref_is_reg(*src) && pco_refs_are_overlapping_regs(*dest, *src))
            return false;
      }
   }
   return true;
}

static bool independent_ld_pair(const pco_instr *first, const pco_instr *second)
{
   if (pco_refs_are_overlapping_regs(first->dest[0], second->dest[0]))
      return false;
   if (pco_refs_are_overlapping_regs(first->dest[0], second->src[2]))
      return false;
   if (pco_refs_are_overlapping_regs(second->dest[0], first->src[2]))
      return false;
   return true;
}

static void schedule_compute_mem_waits(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_COMPUTE ||
       shader->data.common.spilled_temps)
      return;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         if (!compute_mem_block_safe(block))
            continue;

         pco_instr *op = pco_first_instr(block);
         while (op && op->parent_block == block) {
            if (valid_compute_ld(op)) {
               pco_instr *wait = pco_next_instr(op);
               if (!wait || wait->parent_block != block ||
                   wait->op != PCO_OP_WDF) {
                  op = pco_next_instr(op);
                  continue;
               }

               pco_instr *last = wait;
               pco_instr *next = pco_next_instr(last);
               for (unsigned n = 0; n < 64 && next && next->parent_block == block;
                    ++n) {
                  if (!compute_wait_step(next) ||
                      !independent_of_compute_mem(next, op))
                     break;
                  last = next;
                  next = pco_next_instr(next);
               }

               if (next && next->parent_block == block &&
                   valid_compute_ld(next) && independent_ld_pair(op, next)) {
                  pco_instr *second_wait = pco_next_instr(next);
                  if (second_wait && second_wait->parent_block == block &&
                      second_wait->op == PCO_OP_WDF) {
                     enum pco_drc other =
                        pco_ref_get_drc(op->src[0]) == PCO_DRC_0 ? PCO_DRC_1
                                                                 : PCO_DRC_0;
                     next->src[0] = pco_ref_drc(other);
                     second_wait->src[0] = pco_ref_drc(other);

                     /* Defer both WDFs past any pure ALU independent of both LDs. */
                     pco_instr *pair_last = second_wait;
                     pco_instr *after = pco_next_instr(second_wait);
                     for (unsigned n = 0;
                          n < 64 && after && after->parent_block == block;
                          ++n) {
                        if (!compute_wait_step(after) ||
                            !independent_of_compute_mem(after, op) ||
                            !independent_of_compute_mem(after, next))
                           break;
                        pair_last = after;
                        after = pco_next_instr(after);
                     }

                     list_del(&wait->link);
                     if (pair_last == second_wait) {
                        list_add(&wait->link, &next->link);
                     } else {
                        list_del(&second_wait->link);
                        list_add(&wait->link, &pair_last->link);
                        list_add(&second_wait->link, &wait->link);
                     }
                     op = pco_next_instr(second_wait);
                     continue;
                  }
               }

               if (last != wait) {
                  list_del(&wait->link);
                  list_add(&wait->link, &last->link);
               }
               op = pco_next_instr(op);
               continue;
            }

            if (valid_compute_st32(op)) {
               pco_instr *wait = pco_next_instr(op);
               if (!wait || wait->parent_block != block ||
                   wait->op != PCO_OP_WDF) {
                  op = pco_next_instr(op);
                  continue;
               }

               pco_instr *last = wait;
               pco_instr *next = pco_next_instr(last);
               for (unsigned n = 0; n < 64 && next && next->parent_block == block;
                    ++n) {
                  if (!compute_wait_step(next) ||
                      !independent_of_compute_mem(next, op))
                     break;
                  last = next;
                  next = pco_next_instr(next);
               }

               if (last != wait) {
                  list_del(&wait->link);
                  list_add(&wait->link, &last->link);
               }
               op = pco_next_instr(op);
               continue;
            }

            op = pco_next_instr(op);
         }
      }
   }
}

static bool can_pair_scalar_alu(pco_instr *first, pco_instr *second)
{
   if (!second || first->parent_block != second->parent_block ||
       first->op != second->op || !is_pairable_scalar_alu(first, 0) ||
       !is_pairable_scalar_alu(second, 1) ||
       pco_instr_get_sat(first) != pco_instr_get_sat(second))
      return false;

   /* Check physical aliases after RA. In particular, a dead source of first
    * may have been reused as second's destination (WAR).
    */
   if (pco_refs_are_overlapping_regs(first->dest[0], second->dest[0]))
      return false;

   for (unsigned s = 0; s < first->num_srcs; ++s) {
      if (pco_refs_are_overlapping_regs(first->dest[0], second->src[s]) ||
          pco_refs_are_overlapping_regs(second->dest[0], first->src[s]))
         return false;
   }

   return true;
}

/* The selection remains in the same execution mask as the immediately
 * preceding ALU. No predicate is written, no control/derivative/helper policy
 * changes, and the original arithmetic operation stays in P0 unchanged.
 */
static bool select_value_ref(pco_ref ref)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_bits(ref) != 32 ||
       pco_ref_get_chans(ref) != 1 || pco_ref_has_mods_set(ref))
      return false;

   enum pco_reg_class cls = pco_ref_get_reg_class(ref);
   return cls == PCO_REG_CLASS_TEMP || cls == PCO_REG_CLASS_CONST ||
          cls == PCO_REG_CLASS_SHARED || cls == PCO_REG_CLASS_VTXIN;
}

static bool is_plain_bcsel(pco_instr *instr)
{
   if (!instr || instr->op != PCO_OP_BCSEL || instr->num_srcs != 3 ||
       instr->num_dests != 1 || !pco_ref_is_temp(instr->dest[0]) ||
       !select_value_ref(instr->dest[0]))
      return false;
   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if (pco_instr_mod_is_set(instr, mod))
         return false;
   }
   for (unsigned s = 0; s < 3; ++s) {
      if (!select_value_ref(instr->src[s]))
         return false;
   }
   return true;
}

/* If the select writes another register, removing the intermediate ALU write
 * requires its old result to be dead. Inspect only the existing fully modelled
 * synchronous scalar/output tail, and reject anything opaque or conditional.
 */
static bool select_raw_result_dead(pco_instr *select, pco_ref raw)
{
   if (pco_refs_are_equal(select->dest[0], raw, true))
      return true;
   if (!list_is_singular(&select->parent_func->body))
      return false;

   for (pco_instr *instr = pco_next_instr(select);
        instr && instr->parent_block == select->parent_block;
        instr = pco_next_instr(instr)) {
      if (!is_reuse_tail_instr(instr) &&
          instr->op != PCO_OP_MBYP && instr->op != PCO_OP_MOVI32)
         return false;
      if (!has_known_reuse_spans(instr) ||
          (pco_instr_has_exec_cnd(instr) &&
           pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX) ||
          (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)))
         return false;

      pco_foreach_instr_src (src, instr) {
         if (overlaps_temp(*src, raw))
            return false;
      }
      pco_foreach_instr_dest (dest, instr) {
         if (!overlaps_temp(*dest, raw))
            continue;
         return pco_refs_are_equal(*dest, raw, true) &&
                (!pco_instr_has_rpt(instr) || pco_instr_get_rpt(instr) == 1) &&
                !pco_ref_has_mods_set(*dest);
      }
   }
   return true;
}

static bool can_pack_alu_select(pco_instr *alu, pco_instr *select,
                                bool preserve_dual, unsigned *arm)
{
   if (!is_pairable_scalar_alu(alu, 0) || !is_plain_bcsel(select) ||
       alu->parent_block != select->parent_block)
      return false;

   pco_instr *prev = pco_prev_instr(alu);
   if (preserve_dual && prev && prev->parent_block == alu->parent_block &&
       can_pair_scalar_alu(prev, alu))
      return false;

   pco_ref raw = alu->dest[0];
   bool first = pco_refs_are_equal(select->src[1], raw, true);
   bool second = pco_refs_are_equal(select->src[2], raw, true);
   if (first == second || overlaps_temp(select->src[0], raw))
      return false;
   *arm = first ? 1 : 2;
   pco_ref other = select->src[3 - *arm];
   if (overlaps_temp(other, raw) ||
       !ref_src_map_valid(other, PCO_IO_S3, NULL) ||
       !ref_src_map_valid(select->src[0], PCO_IO_S4, NULL))
      return false;

   return select_raw_result_dead(select, raw);
}

static void pack_scalar_alu_selects(pco_block *block, bool preserve_dual)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (shader->is_internal || shader->data.common.spilled_temps ||
       !list_is_singular(&shader->funcs) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params)
      return;

   for (pco_instr *alu = pco_first_instr(block);
        alu && alu->parent_block == block;) {
      pco_instr *select = pco_next_instr(alu);
      unsigned arm;
      if (!can_pack_alu_select(alu, select, preserve_dual, &arm)) {
         alu = select;
         continue;
      }
      pco_instr *next = pco_next_instr(select);
      unsigned n = alu->num_srcs;
      pco_instr *pair = pco_instr_create(func, 1, n + 2);
      switch (alu->op) {
      case PCO_OP_FADD:
         pair->op = arm == 1 ? PCO_OP_FADD_BCSEL : PCO_OP_FADD_BCSEL_REV;
         break;
      case PCO_OP_FMUL:
         pair->op = arm == 1 ? PCO_OP_FMUL_BCSEL : PCO_OP_FMUL_BCSEL_REV;
         break;
      case PCO_OP_FMAD:
         pair->op = arm == 1 ? PCO_OP_FMAD_BCSEL : PCO_OP_FMAD_BCSEL_REV;
         break;
      default: UNREACHABLE("unpairable ALU/select");
      }
      pair->dest[0] = select->dest[0];
      for (unsigned s = 0; s < n; ++s)
         pair->src[s] = alu->src[s];
      pair->src[n] = select->src[3 - arm];
      pair->src[n + 1] = select->src[0];
      pco_instr_set_sat(pair, pco_instr_get_sat(alu));
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(alu));
      pco_builder_insert_instr(&b, pair);
      pco_instr_delete(alu);
      pco_instr_delete(select);
      alu = next;
   }
}

static enum pco_op mixed_scalar_pair_op(enum pco_op first, enum pco_op second);

static void pair_scalar_alu(pco_instr *first, pco_instr *second)
{
   pco_instr *pair =
      pco_instr_create(first->parent_func, 2, first->num_srcs + second->num_srcs);
   if (first->op != second->op) {
      pair->op = mixed_scalar_pair_op(first->op, second->op);
   } else {
      switch (first->op) {
      case PCO_OP_FADD: pair->op = PCO_OP_FADD_PAIR; break;
      case PCO_OP_FMUL: pair->op = PCO_OP_FMUL_PAIR; break;
      case PCO_OP_FMAD: pair->op = PCO_OP_FMAD_PAIR; break;
      default: UNREACHABLE("unpairable ALU opcode");
      }
   }

   pair->dest[0] = first->dest[0];
   pair->dest[1] = second->dest[0];
   for (unsigned s = 0; s < first->num_srcs; ++s)
      pair->src[s] = first->src[s];
   for (unsigned s = 0; s < second->num_srcs; ++s)
      pair->src[first->num_srcs + s] = second->src[s];
   pco_instr_set_sat(pair, pco_instr_get_sat(first));

   pco_builder b =
      pco_builder_create(first->parent_func, pco_cursor_before_instr(first));
   pco_builder_insert_instr(&b, pair);
   pco_instr_delete(first);
   pco_instr_delete(second);
}

static void pair_scalar_alu_in_block(pco_block *block)
{
   pco_instr *first = pco_first_instr(block);
   while (first && first->parent_block == block) {
      pco_instr *second = pco_next_instr(first);
      pco_instr *phase0 = first, *phase1 = second;
      if (!can_pair_scalar_alu(first, second)) {
         if (!second || !can_pair_scalar_alu(second, first)) {
            first = second;
            continue;
         }
         /* The dependency checks are symmetric. An otherwise independent
          * operation may require P0 because its source bank cannot use S4/S5.
          */
         phase0 = second;
         phase1 = first;
      }

      /* Save the continuation before deleting either instruction. A safe
       * foreach would cache second, which is deleted by this transformation.
       */
      pco_instr *next = pco_next_instr(second);
      pair_scalar_alu(phase0, phase1);
      first = next;
   }
}

/* Preserve all existing homogeneous pairs. Among the remaining adjacent
 * scalars, allow different floating-point ALU opcodes to share phases 0/1.
 * No instruction moves past another instruction, async operation or barrier.
 */
static bool can_pair_mixed_scalar_alu(pco_instr *first, pco_instr *second)
{
   if (!second || first->parent_block != second->parent_block ||
       first->op == second->op || !is_pairable_scalar_alu(first, 0) ||
       !is_pairable_scalar_alu(second, 1) ||
       pco_instr_get_sat(first) != pco_instr_get_sat(second))
      return false;

   if (pco_refs_are_overlapping_regs(first->dest[0], second->dest[0]))
      return false;

   /* Different opcodes can have different arities. Check all physical source
    * ranges, including FMAD's third source, in both directions.
    */
   for (unsigned s = 0; s < second->num_srcs; ++s) {
      if (pco_refs_are_overlapping_regs(first->dest[0], second->src[s]))
         return false;
   }
   for (unsigned s = 0; s < first->num_srcs; ++s) {
      if (pco_refs_are_overlapping_regs(second->dest[0], first->src[s]))
         return false;
   }
   return true;
}

static enum pco_op mixed_scalar_pair_op(enum pco_op first, enum pco_op second)
{
   switch (first) {
   case PCO_OP_FADD:
      switch (second) {
      case PCO_OP_FMUL: return PCO_OP_FADD_FMUL_PAIR;
      case PCO_OP_FMAD: return PCO_OP_FADD_FMAD_PAIR;
      default: UNREACHABLE("invalid second mixed scalar opcode");
      }
   case PCO_OP_FMUL:
      switch (second) {
      case PCO_OP_FADD: return PCO_OP_FMUL_FADD_PAIR;
      case PCO_OP_FMAD: return PCO_OP_FMUL_FMAD_PAIR;
      default: UNREACHABLE("invalid second mixed scalar opcode");
      }
   case PCO_OP_FMAD:
      switch (second) {
      case PCO_OP_FADD: return PCO_OP_FMAD_FADD_PAIR;
      case PCO_OP_FMUL: return PCO_OP_FMAD_FMUL_PAIR;
      default: UNREACHABLE("invalid second mixed scalar opcode");
      }
   default: UNREACHABLE("invalid first mixed scalar opcode");
   }
}

static void pair_mixed_scalar_alu_in_block(pco_block *block)
{
   pco_instr *first = pco_first_instr(block);
   while (first && first->parent_block == block) {
      pco_instr *second = pco_next_instr(first);
      pco_instr *phase0 = first, *phase1 = second;
      if (!can_pair_mixed_scalar_alu(first, second)) {
         if (!second || !can_pair_mixed_scalar_alu(second, first)) {
            first = second;
            continue;
         }
         /* The dependency checks are symmetric. An otherwise independent
          * operation may require P0 because its source bank cannot use S4/S5.
          */
         phase0 = second;
         phase1 = first;
      }

      pco_instr *next = pco_next_instr(second);
      pair_scalar_alu(phase0, phase1);
      first = next;
   }
}

/* A bounded post-RA schedule: A, COPY, B -> COPY, A, B. Only A moves.
 * COPY remains before B, including when B consumes the copied value. Existing
 * homogeneous/mixed pairs and ALU/select packing run first. Arithmetic, refs,
 * modifiers and per-instruction FP rounding points remain unchanged.
 */
static bool is_plain_alu_gap_copy(pco_instr *copy)
{
   if (!copy || copy->op != PCO_OP_MBYP || copy->num_dests != 1 ||
       copy->num_srcs != 1)
      return false;
   u_foreach_bit64 (mod, pco_op_info[copy->op].mods) {
      if (pco_instr_mod_is_set(copy, mod))
         return false;
   }
   pco_ref dest = copy->dest[0], src = copy->src[0];
   if (!pco_ref_is_temp(dest) || pco_ref_get_bits(dest) != 32 ||
       pco_ref_get_chans(dest) != 1 || pco_ref_has_mods_set(dest) ||
       !pco_ref_is_reg(src) || pco_ref_get_bits(src) != 32 ||
       pco_ref_get_chans(src) != 1 || pco_ref_has_mods_set(src))
      return false;
   return pco_ref_get_reg_class(src) == PCO_REG_CLASS_TEMP ||
          pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED;
}

static bool copy_sink_prefix_drained(pco_instr *first)
{
   unsigned pending = 0;
   pco_foreach_instr_in_block (instr, first->parent_block) {
      if (instr == first)
         return !pending;
      unsigned drcs = 0;
      pco_foreach_instr_src (src, instr) {
         if (!pco_ref_is_drc(*src))
            continue;
         if (src->val >= _PCO_DRC_COUNT || pco_ref_has_mods_set(*src))
            return false;
         drcs |= 1U << src->val;
      }
      if (!drcs)
         continue;
      if (!pco_instr_has_default_exec(instr))
         return false;
      switch (instr->op) {
      case PCO_OP_WDF:
         pending &= ~drcs;
         break;
      case PCO_OP_DITR:
      case PCO_OP_DITRP:
         if (pco_instr_get_sched(instr) == PCO_SCHED_WDF) {
            pending &= ~drcs;
            break;
         }
         FALLTHROUGH;
      case PCO_OP_SMP:
         if (pending & drcs)
            return false;
         pending |= drcs;
         break;
      default:
         return false;
      }
   }
   return false;
}

static bool can_pair_any_scalar_alu(pco_instr *first, pco_instr *second)
{
   return first && second &&
          (can_pair_scalar_alu(first, second) ||
           can_pair_mixed_scalar_alu(first, second));
}

static bool can_sink_alu_across_copy(pco_instr *first,
                                     pco_instr *copy,
                                     pco_instr *second)
{
   if (!first || !copy || !second || !first->parent_block ||
       first->parent_block != copy->parent_block ||
       first->parent_block != second->parent_block ||
       pco_next_instr(first) != copy || pco_next_instr(copy) != second ||
       !is_plain_alu_gap_copy(copy) || !can_pair_any_scalar_alu(first, second))
      return false;

   pco_func *func = first->parent_func;
   pco_shader *shader = func->parent_shader;
   if (shader->is_internal || shader->stage != MESA_SHADER_FRAGMENT ||
       shader->data.common.spilled_temps ||
       !list_is_singular(&shader->funcs) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body) != &first->parent_block->cf_node ||
       !copy_sink_prefix_drained(first))
      return false;

   /* The admitted SHARED bank must be read-only in this function, including
    * indexed writes that could address the source. No application data read.
    */
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest (dest, instr) {
         if ((pco_ref_is_reg(*dest) || pco_ref_is_idx_reg(*dest)) &&
             pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED)
            return false;
      }
   }

   /* Never steal a component of an existing pair or ALU/select opportunity,
    * even if this helper is called before the normal priority passes.
    */
   pco_instr *prev = pco_prev_instr(first), *next = pco_next_instr(second);
   unsigned arm;
   if (can_pair_any_scalar_alu(prev, first) ||
       can_pair_any_scalar_alu(second, next) ||
       (next && can_pack_alu_select(second, next, true, &arm)))
      return false;

   /* These are precisely the edges changed by moving A below COPY. B stays
    * after COPY. A/B independence and phase-bank legality were checked above.
    */
   if (pco_refs_are_overlapping_regs(first->dest[0], copy->dest[0]) ||
       pco_refs_are_overlapping_regs(first->dest[0], copy->src[0]))
      return false;
   pco_foreach_instr_src (src, first) {
      if (pco_refs_are_overlapping_regs(copy->dest[0], *src))
         return false;
   }
   return true;
}

static bool sink_scalar_alu_across_copy_in_block(pco_block *block)
{
   bool progress = false;
   pco_instr *first = pco_first_instr(block);
   while (first && first->parent_block == block) {
      pco_instr *copy = pco_next_instr(first);
      pco_instr *second = copy ? pco_next_instr(copy) : NULL;
      if (!can_sink_alu_across_copy(first, copy, second)) {
         first = copy;
         continue;
      }
      pco_instr *next = pco_next_instr(second);
      list_del(&first->link);
      list_add(&first->link, &copy->link);
      progress = true;
      first = next;
   }
   return progress;
}


/* Fold terminal scalar or complete paired outputs. All plans are checked
 * against the original physical layout before any reference or modifier changes.
 */
#define OUTPUT_SAT_WINDOW 64

/* Protected coordinate adds stay untouched by the output fold. Require
 * every use to lead directly to a texture coordinate through copies.
 */
static bool output_sat_coordinate_only(nir_def *def, unsigned depth)
{
   bool used = false;
   nir_foreach_use_including_if (use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *instr = nir_src_parent_instr(use);
      bool coordinate = false;
      if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         for (unsigned i = 0; i < tex->num_srcs; ++i)
            coordinate |= &tex->src[i].src == use &&
                          tex->src[i].src_type == nir_tex_src_coord;
      } else if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         coordinate = intr->intrinsic == nir_intrinsic_smp_pco && &intr->src[0] == use;
      } else if (depth && instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         coordinate = nir_op_is_vec_or_mov(alu->op) &&
                      output_sat_coordinate_only(&alu->def, depth - 1);
      }
      if (!coordinate)
         return false;
      used = true;
   }
   return used;
}

static bool check_output_fp_controls(const pco_shader *shader, bool allow_coordinate_adds)
{
   if ((shader->stage != MESA_SHADER_FRAGMENT &&
        shader->stage != MESA_SHADER_VERTEX) ||
       (shader->is_internal && !shader->data.fs.is_phase1_blend) ||
       shader->is_grouped || !shader->is_legalized || !shader->nir ||
       shader->nir->info.float_controls_execution_mode ||
       shader->data.common.spilled_temps || !list_is_singular(&shader->funcs))
      return false;
   nir_foreach_function_with_impl (_, impl, shader->nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            switch (alu->op) {
            case nir_op_fadd:
               if (allow_coordinate_adds && alu->def.bit_size == 32 &&
                   (alu->fp_math_ctrl & ~nir_fp_preserve_inf) ==
                      (nir_fp_no_contract | nir_fp_no_transform) &&
                   output_sat_coordinate_only(&alu->def, 3))
                  break;
               FALLTHROUGH;
            case nir_op_fsub:
            case nir_op_fmul:
            case nir_op_ffma:
               if (alu->fp_math_ctrl & ~nir_fp_preserve_inf)
                  return false;
               break;
            default: break;
            }
         }
      }
   }
   return true;
}

static bool output_sat_fp_allowed(const pco_shader *shader)
{
   return shader->allows_output_fp_rewrites;
}

static bool output_sat_temp(pco_ref ref, unsigned chans)
{
   return pco_ref_is_temp(ref) && !pco_ref_is_idx_reg(ref) &&
          pco_ref_get_bits(ref) == 32 && pco_ref_get_chans(ref) == chans &&
          !pco_ref_has_mods_set(ref);
}

/* A fragment shader that only writes one smooth RGBA input to an RGBA8
 * target with RGB source-alpha blending and the destination alpha kept
 * (pco_data::fs.native_packed_color_blend) is an iteration into r0..3
 * followed by the blend and the final pack. Replace the blend with the
 * packed U8 sum-of-products form: one operation scales the source and one
 * blends it into the tile colour, both under the overlap check.
 */
static void pack_native_src_alpha_blend(pco_block *block)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (!shader->data.fs.native_packed_color_blend || !shader->data.fs.uses.fbfetch ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return;
   pco_instr *input = pco_first_instr(block), *output = pco_last_instr(block);
   if (!input || !output || !pco_instr_has_default_exec(input) ||
       pco_instr_get_sched(input) != PCO_SCHED_WDF ||
       !output_sat_temp(input->dest[0], 4) || input->dest[0].val != 0 ||
       output->op != PCO_OP_PCK || pco_instr_get_pck_fmt(output) != PCO_PCK_FMT_U8888 ||
       !pco_instr_get_end(output) ||
       !pco_refs_are_equal(output->dest[0], pco_ref_hwreg(0, PCO_REG_CLASS_PIXOUT), true))
      return;
   if (input->op == PCO_OP_DITRP) {
      if (!pco_instr_get_sat(input) ||
          pco_instr_get_itr_mode(input) != PCO_ITR_MODE_PIXEL ||
          pco_instr_get_f16(input))
         return;
   } else if (input->op != PCO_OP_ITRSMP) {
      return;
   }

   for (pco_instr *i = pco_next_instr(input); i; i = pco_next_instr(input))
      pco_instr_delete(i);
   pco_builder b = pco_builder_create(func, pco_cursor_after_instr(input));
   pco_ref alpha = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);
   pco_f16sop_src_alpha_scale(&b, pco_ref_hwreg(0, PCO_REG_CLASS_INTERN), alpha, .olchk = true);
   pco_f16sop_src_alpha_store(&b, pco_ref_hwreg(0, PCO_REG_CLASS_PIXOUT), alpha, .olchk = true, .end = true);
   func->temps = shader->data.common.temps = 4;
   shader->data.common.interns = MAX2(shader->data.common.interns, 1);
}

static bool output_sat_pair_arity(enum pco_op op, unsigned n[2])
{
   switch (op) {
   case PCO_OP_FADD_PAIR:
   case PCO_OP_FMUL_PAIR:
   case PCO_OP_FADD_FMUL_PAIR:
   case PCO_OP_FMUL_FADD_PAIR: n[0] = 2; n[1] = 2; return true;
   case PCO_OP_FMAD_PAIR: n[0] = 3; n[1] = 3; return true;
   case PCO_OP_FADD_FMAD_PAIR:
   case PCO_OP_FMUL_FMAD_PAIR: n[0] = 2; n[1] = 3; return true;
   case PCO_OP_FMAD_FADD_PAIR:
   case PCO_OP_FMAD_FMUL_PAIR: n[0] = 3; n[1] = 2; return true;
   default: return false;
   }
}

static bool output_sat_default_mods(const pco_instr *instr, bool sat, bool pack)
{
   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if ((sat && mod == PCO_OP_MOD_SAT) ||
          (pack && (mod == PCO_OP_MOD_PCK_FMT || mod == PCO_OP_MOD_RPT ||
                    mod == PCO_OP_MOD_OLCHK || mod == PCO_OP_MOD_END ||
                    mod == PCO_OP_MOD_ROUNDZERO || mod == PCO_OP_MOD_SCALE)))
         continue;
      if (pco_instr_mod_is_set(instr, mod))
         return false;
   }
   return true;
}

static bool output_sat_pair(const pco_instr *instr)
{
   unsigned n[2];
   if (!output_sat_pair_arity(instr->op, n) || instr->num_dests != 2 ||
       instr->num_srcs != n[0] + n[1] ||
       !output_sat_default_mods(instr, true, false))
      return false;
   for (unsigned d = 0; d < 2; ++d) {
      if (!output_sat_temp(instr->dest[d], 1))
         return false;
   }
   pco_foreach_instr_src (src, instr) {
      if (!pco_ref_is_reg(*src) || pco_ref_is_idx_reg(*src) ||
          pco_ref_get_bits(*src) != 32 || pco_ref_get_chans(*src) != 1 ||
          src->elem || src->clamp || src->oneminus)
         return false;
      enum pco_reg_class cls = pco_ref_get_reg_class(*src);
      if (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_SHARED &&
          cls != PCO_REG_CLASS_CONST && cls != PCO_REG_CLASS_VTXIN)
         return false;
   }
   return !pco_refs_are_overlapping_regs(instr->dest[0], instr->dest[1]);
}

static bool output_sat_plain_clamp(const pco_instr *instr)
{
   return instr->op == PCO_OP_FADD_PAIR && output_sat_pair(instr) &&
          pco_instr_get_sat(instr) &&
          output_sat_temp(instr->src[0], 1) && output_sat_temp(instr->src[2], 1) &&
          pco_refs_are_equal(instr->src[1], pco_zero, true) &&
          pco_refs_are_equal(instr->src[3], pco_zero, true);
}

static bool output_sat_pack(const pco_instr *instr)
{
   return instr->op == PCO_OP_PCK && instr->num_dests == 1 &&
          instr->num_srcs == 1 && output_sat_temp(instr->src[0], 2) &&
          pco_ref_is_reg(instr->dest[0]) && !pco_ref_is_idx_reg(instr->dest[0]) &&
          pco_ref_get_reg_class(instr->dest[0]) == PCO_REG_CLASS_PIXOUT &&
          pco_ref_get_bits(instr->dest[0]) == 32 &&
          pco_ref_get_chans(instr->dest[0]) == 1 &&
          !pco_ref_has_mods_set(instr->dest[0]) &&
          pco_instr_get_pck_fmt(instr) == PCO_PCK_FMT_F16F16 &&
          pco_instr_get_rpt(instr) == 2 &&
          output_sat_default_mods(instr, false, true);
}

/* A narrow pure output window: no FT, predicates, indexed registers, async,
 * derivative, control or memory operations. Output writes remain in place.
 */
static bool output_sat_window_instr(const pco_instr *instr)
{
   if (output_sat_pair(instr) || output_sat_pack(instr))
      return true;
   if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL &&
       instr->op != PCO_OP_FMAD && instr->op != PCO_OP_MOV &&
       instr->op != PCO_OP_MBYP)
      return false;
   if (instr->num_dests != 1 || !output_sat_temp(instr->dest[0], 1) ||
       !output_sat_default_mods(instr, true, false) ||
       (instr->op == PCO_OP_FMAD && pco_instr_get_lp(instr)))
      return false;
   pco_foreach_instr_src (src, instr) {
      if (!pco_ref_is_reg(*src) || pco_ref_is_idx_reg(*src) ||
          pco_ref_get_bits(*src) != 32 || pco_ref_get_chans(*src) != 1 ||
          src->elem || src->clamp || src->oneminus)
         return false;
      enum pco_reg_class cls = pco_ref_get_reg_class(*src);
      if (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_SHARED &&
          cls != PCO_REG_CLASS_CONST && cls != PCO_REG_CLASS_VTXIN)
         return false;
   }
   return true;
}

static bool output_sat_scalar_clamp(const pco_instr *instr, pco_ref lane)
{
   return instr && instr->op == PCO_OP_FADD && instr->num_srcs == 2 &&
          output_sat_window_instr(instr) && pco_instr_get_sat(instr) &&
          pco_refs_are_equal(instr->dest[0], lane, true) &&
          output_sat_temp(instr->src[0], 1) &&
          pco_refs_are_equal(instr->src[1], pco_zero, true);
}

static bool output_sat_reads(const pco_instr *instr, pco_ref ref)
{
   pco_foreach_instr_src (src, instr) {
      if (pco_refs_are_overlapping_regs(*src, ref))
         return true;
   }
   return false;
}

static bool output_sat_writes(const pco_instr *instr, pco_ref ref)
{
   pco_foreach_instr_dest (dest, instr) {
      if (pco_refs_are_overlapping_regs(*dest, ref))
         return true;
   }
   return false;
}

static pco_instr *output_sat_previous_write(pco_instr *at, pco_ref ref)
{
   pco_instr *instr = pco_prev_instr(at);
   for (unsigned n = 0; n < OUTPUT_SAT_WINDOW && instr &&
                        instr->parent_block == at->parent_block; ++n) {
      if (!output_sat_window_instr(instr))
         return NULL;
      if (output_sat_writes(instr, ref))
         return instr;
      instr = pco_prev_instr(instr);
   }
   return NULL;
}

/* Follow this physical definition, not the register name after its next write.
 * A producer's own reads precede its write and are deliberately not examined.
 */
static bool output_sat_only_use(pco_instr *writer, pco_ref value,
                                pco_instr *user, unsigned src_index)
{
   unsigned reads = 0;
   pco_instr *instr = pco_next_instr(writer);
   for (unsigned n = 0; n < OUTPUT_SAT_WINDOW; ++n) {
      if (!instr || instr->parent_block != writer->parent_block)
         return reads == 1;
      if (!output_sat_window_instr(instr))
         return false;
      pco_foreach_instr_src (src, instr) {
         if (!pco_refs_are_overlapping_regs(*src, value))
            continue;
         if (instr != user || (unsigned)(src - instr->src) != src_index)
            return false;
         ++reads;
      }
      if (output_sat_writes(instr, value))
         return reads == 1;
      instr = pco_next_instr(instr);
   }
   return false;
}

static bool output_sat_clear_until(pco_instr *producer, pco_instr *pack,
                                   pco_instr *clamp, pco_instr *other_clamp, pco_ref value,
                                   bool forbid_early_reads)
{
   bool before_clamp = true;
   pco_instr *instr = pco_next_instr(producer);
   for (unsigned n = 0; n < OUTPUT_SAT_WINDOW && instr &&
                        instr->parent_block == producer->parent_block; ++n) {
      if (instr == pack)
         return true;
      if (!output_sat_window_instr(instr))
         return false;
      if (instr == clamp) {
         before_clamp = false;
      } else if ((instr != other_clamp && output_sat_writes(instr, value)) ||
                 (forbid_early_reads && before_clamp && output_sat_reads(instr, value))) {
         return false;
      }
      instr = pco_next_instr(instr);
   }
   return false;
}

static bool output_sat_pair_dests_valid(pco_instr *pair, const pco_ref dest[2])
{
   unsigned n[2];
   if (!output_sat_pair_arity(pair->op, n) ||
       pco_refs_are_overlapping_regs(dest[0], dest[1]))
      return false;
   for (unsigned s = 0; s < n[1]; ++s) {
      if (pco_refs_are_overlapping_regs(dest[0], pair->src[n[0] + s]))
         return false;
   }
   for (unsigned s = 0; s < n[0]; ++s) {
      if (pco_refs_are_overlapping_regs(dest[1], pair->src[s]))
         return false;
   }
   return true;
}

static bool output_sat_try_pack(pco_instr *pack)
{
   if (!output_sat_pack(pack))
      return false;
   pco_ref lane[2] = { pco_ref_chans(pack->src[0], 1),
                       pco_ref_offset(pco_ref_chans(pack->src[0], 1), 1) };
   pco_instr *clamp[2] = { output_sat_previous_write(pack, lane[0]),
                          output_sat_previous_write(pack, lane[1]) };
   if (!clamp[0] || !clamp[1])
      return false;

   bool paired = clamp[0] == clamp[1];
   if (paired && !output_sat_plain_clamp(clamp[0]))
      return false;
   pco_ref value[2];
   unsigned src_index[2] = {0};
   for (unsigned l = 0; l < 2; ++l) {
      if (paired) {
         unsigned slot = pco_refs_are_equal(clamp[l]->dest[0], lane[l], true) ? 0 : 1;
         if (!pco_refs_are_equal(clamp[l]->dest[slot], lane[l], true))
            return false;
         src_index[l] = 2 * slot;
      } else if (!output_sat_scalar_clamp(clamp[l], lane[l])) {
         return false;
      }
      value[l] = clamp[l]->src[src_index[l]];
   }
   if (paired && src_index[0] == src_index[1])
      return false;
   pco_instr *producer = output_sat_previous_write(clamp[0], value[0]);
   if (!producer || producer != output_sat_previous_write(clamp[1], value[1]) ||
       !output_sat_pair(producer) || pco_instr_get_sat(producer))
      return false;
   unsigned d[2];
   for (unsigned l = 0; l < 2; ++l) {
      d[l] = pco_refs_are_equal(producer->dest[0], value[l], true) ? 0 : 1;
      if (!pco_refs_are_equal(producer->dest[d[l]], value[l], true) ||
          !output_sat_only_use(producer, value[l], clamp[l], src_index[l]) ||
          !output_sat_only_use(clamp[l], lane[l], pack, 0))
         return false;
   }
   if (d[0] == d[1])
      return false;

   /* First keep the original producer destinations and retain channel order.
    * Otherwise use the existing FSAT destinations, provided no earlier value
    * or other phase is clobbered. Same-phase read-modify-write remains legal.
    */
   pco_ref source = pack->src[0];
   source.val = value[0].val;
   bool keep = value[1].val == value[0].val + 1 &&
               ref_src_map_valid(source, PCO_IO_S2, NULL) &&
               output_sat_clear_until(producer, pack, clamp[0], clamp[1], value[0], false) &&
               output_sat_clear_until(producer, pack, clamp[1], clamp[0], value[1], false);
   pco_ref dest[2] = {producer->dest[0], producer->dest[1]};
   if (!keep) {
      if (!paired)
         return false;
      dest[d[0]] = lane[0];
      dest[d[1]] = lane[1];
      if (!output_sat_pair_dests_valid(producer, dest) ||
          !output_sat_clear_until(producer, pack, clamp[0], NULL, lane[0], true) ||
          !output_sat_clear_until(producer, pack, clamp[1], NULL, lane[1], true))
         return false;
   }

   /* Whole-plan commit: no allocation, instruction move, format change, or
    * half-pair SAT. Each original clamp is now redundant.
    */
   pco_instr_set_sat(producer, true);
   if (keep)
      pack->src[0] = source;
   else {
      producer->dest[0] = dest[0];
      producer->dest[1] = dest[1];
   }
   if (!paired)
      pco_instr_delete(clamp[1]);
   pco_instr_delete(clamp[0]);
   return true;
}

/* The other lane of an output pack may be a constant or already saturated.
 * Fold an independently clamped scalar into its producer. Use the clamp's
 * destination if its earlier definition is dead before the producer.
 */
static bool output_sat_try_scalar_pack(pco_instr *pack)
{
   pco_instr *producers[2] = {0}, *clamps[2] = {0};
   for (unsigned l = 0; l < 2; ++l) {
      pco_ref lane = pco_ref_offset(pco_ref_chans(pack->src[0], 1), l);
      pco_instr *clamp = output_sat_previous_write(pack, lane);
      if (!output_sat_scalar_clamp(clamp, lane))
         continue;

      pco_ref value = clamp->src[0];
      pco_instr *producer = output_sat_previous_write(clamp, value);
      if (!producer || (producer->op != PCO_OP_FADD &&
                        producer->op != PCO_OP_FMUL &&
                        producer->op != PCO_OP_FMAD) ||
          producer->num_dests != 1 ||
          producer->num_srcs != (producer->op == PCO_OP_FMAD ? 3 : 2) ||
          !output_sat_window_instr(producer) || pco_instr_get_sat(producer) ||
          !pco_refs_are_equal(producer->dest[0], value, true) ||
          !output_sat_only_use(producer, value, clamp, 0) ||
          !output_sat_only_use(clamp, lane, pack, 0) ||
          (!pco_refs_are_equal(lane, value, true) &&
           !output_sat_clear_until(producer, pack, clamp, NULL, lane, true)))
         continue;
      producers[l] = producer;
      clamps[l] = clamp;
   }

   /* The final pack still reads the same two adjacent words. */
   bool progress = false;
   for (unsigned l = 0; l < 2; ++l) {
      if (!producers[l])
         continue;
      producers[l]->dest[0] = clamps[l]->dest[0];
      pco_instr_set_sat(producers[l], true);
      pco_instr_delete(clamps[l]);
      progress = true;
   }
   return progress;
}

/* One prefix census tracks both DRCs. A narrow whitelist makes unknown
 * asynchronous, fixed-register, indexed and control paths keep their code.
 */
static bool output_sat_prefix_step(const pco_instr *instr, unsigned *pending)
{
   if (pco_op_info[instr->op].has_target_cf_node ||
       !list_is_empty(&instr->phi_srcs))
      return false;
   if (instr->op == PCO_OP_FRED || instr->op == PCO_OP_FSINC ||
       instr->op == PCO_OP_PSEL_TRIG) {
      pco_foreach_instr_dest (dest, instr) {
         if (pco_ref_is_idx_reg(*dest) || pco_ref_is_drc(*dest))
            return false;
      }
      pco_foreach_instr_src (src, instr) {
         if (pco_ref_is_idx_reg(*src) || pco_ref_is_drc(*src))
            return false;
      }
      return true;
   }
   unsigned unused[2];
   if (!output_sat_pair_arity(instr->op, unused)) {
      switch (instr->op) {
      case PCO_OP_FADD: case PCO_OP_FMUL: case PCO_OP_FMAD:
      case PCO_OP_MOV: case PCO_OP_MBYP:
      case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG: case PCO_OP_FEXP:
      case PCO_OP_FDSX: case PCO_OP_FDSY:
      case PCO_OP_MIN: case PCO_OP_MAX: case PCO_OP_MINMAX:
      case PCO_OP_BCMP: case PCO_OP_SCMP: case PCO_OP_SCMP_COMPLEMENTS:
      case PCO_OP_BCSEL:
      case PCO_OP_CSEL: case PCO_OP_ISNAN_CSEL: case PCO_OP_FADD_CSEL:
      case PCO_OP_BCMP_ZSEL_TRUE: case PCO_OP_BCMP_ZSEL_FALSE:
      case PCO_OP_LOGICAL: case PCO_OP_PCK: case PCO_OP_UNPCK:
      case PCO_OP_DITR: case PCO_OP_DITRP: case PCO_OP_ITRSMP:
      case PCO_OP_SMP: case PCO_OP_WDF:
      case PCO_OP_UVSW_WRITE: case PCO_OP_UVSW_EMIT_ENDTASK:
      case PCO_OP_UVSW_WRITE_EMIT_ENDTASK:
         break;
      default: return false;
      }
   }
   pco_foreach_instr_dest (dest, instr) {
      if (!pco_ref_is_reg(*dest) || pco_ref_is_idx_reg(*dest) ||
          pco_ref_get_bits(*dest) != 32 ||
          (pco_ref_get_reg_class(*dest) != PCO_REG_CLASS_TEMP &&
           pco_ref_get_reg_class(*dest) != PCO_REG_CLASS_PIXOUT))
         return false;
   }
   unsigned drcs = 0;
   pco_foreach_instr_src (src, instr) {
      if (pco_ref_is_idx_reg(*src) ||
          (pco_ref_is_reg(*src) && pco_ref_get_bits(*src) != 32))
         return false;
      if (pco_ref_is_reg(*src)) {
         enum pco_reg_class cls = pco_ref_get_reg_class(*src);
         bool immutable_pixel_coord = cls == PCO_REG_CLASS_SPEC &&
            (src->val == PCO_SR_X_P || src->val == PCO_SR_Y_P ||
             src->val == PCO_SR_X_S || src->val == PCO_SR_Y_S);
         if (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_SHARED &&
             cls != PCO_REG_CLASS_CONST && cls != PCO_REG_CLASS_VTXIN &&
             cls != PCO_REG_CLASS_COEFF && cls != PCO_REG_CLASS_PIXOUT &&
             !immutable_pixel_coord)
            return false;
      }
      if (pco_ref_is_drc(*src)) {
         if (src->val >= _PCO_DRC_COUNT || pco_ref_has_mods_set(*src))
            return false;
         drcs |= 1U << src->val;
      } else if (!pco_ref_is_reg(*src) && !pco_ref_is_imm(*src) &&
                 !pco_ref_is_null(*src)) {
         return false;
      }
   }
   bool async = instr->op == PCO_OP_SMP || instr->op == PCO_OP_DITR ||
                instr->op == PCO_OP_DITRP || instr->op == PCO_OP_ITRSMP ||
                instr->op == PCO_OP_WDF;
   if (async && (!instr->num_srcs || !pco_ref_is_drc(instr->src[0]) ||
                 drcs != (1U << instr->src[0].val)))
      return false;
   if (!drcs)
      return true;
   if (!pco_instr_has_default_exec(instr))
      return false;
   switch (instr->op) {
   case PCO_OP_WDF: *pending &= ~drcs; return true;
   case PCO_OP_DITR:
   case PCO_OP_DITRP:
   case PCO_OP_ITRSMP:
      if (pco_instr_get_sched(instr) == PCO_SCHED_WDF) {
         *pending &= ~drcs;
         return true;
      }
      FALLTHROUGH;
   case PCO_OP_SMP:
      if (*pending & drcs)
         return false;
      *pending |= drcs;
      return true;
   default: return false;
   }
}

static bool fold_output_sat_in_block(pco_shader *shader, pco_block *block)
{
   pco_func *func = block->parent_func;
   if (shader->stage != MESA_SHADER_FRAGMENT ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body) != &block->cf_node ||
       !check_output_fp_controls(shader, true))
      return false;
   bool progress = false;
   unsigned pending = 0;
   pco_foreach_instr_in_block (instr, block) {
      if (!output_sat_prefix_step(instr, &pending))
         break;
      if (!pending && output_sat_pack(instr)) {
         progress |= output_sat_try_pack(instr);
         progress |= output_sat_try_scalar_pack(instr);
      }
   }
   return progress;
}

static bool is_packable_sample_coord_copy(pco_instr *copy, enum pco_io slot)
{
   /* S0 and S3 each have a single-source form with an 11-bit index.
    * W0 and W1 also both have an 11-bit dual-destination form.
    */
   return is_plain_alu_gap_copy(copy) && pco_ref_is_temp(copy->src[0]) &&
          ref_src_map_valid(copy->src[0], slot, NULL) &&
          pco_map_reg_index_bits(copy->src[0]) <= 11 &&
          pco_map_reg_index_bits(copy->dest[0]) <= 11;
}

static bool can_pack_sample_coord_copies(pco_instr *sample, pco_instr *first,
                                         pco_instr *second)
{
   if (sample->op != PCO_OP_SMP || !has_known_reuse_spans(sample) ||
       pco_instr_get_dim(sample) != PCO_DIM_2D ||
       pco_instr_get_nncoords(sample) || pco_instr_get_integer(sample) ||
       !pco_instr_has_default_exec(sample) || pco_instr_get_end(sample) ||
       pco_instr_get_olchk(sample) || pco_instr_get_atom(sample) ||
       pco_instr_get_schedswap(sample) != PCO_SCHEDSWAP_NONE ||
       !is_packable_sample_coord_copy(first, PCO_IO_S0) ||
       !is_packable_sample_coord_copy(second, PCO_IO_S3) ||
       first->parent_block != sample->parent_block ||
       second->parent_block != sample->parent_block ||
       pco_next_instr(first) != second || pco_next_instr(second) != sample)
      return false;

   pco_ref coords = sample->src[2];
   pco_ref first_dest = first->dest[0], second_dest = second->dest[0];
   return pco_ref_get_bits(coords) == 32 && !pco_ref_has_mods_set(coords) &&
          pco_refs_are_overlapping_regs(first_dest, coords) &&
          pco_refs_are_overlapping_regs(second_dest, coords) &&
          !pco_refs_are_overlapping_regs(first_dest, second_dest) &&
          !pco_refs_are_overlapping_regs(first_dest, second->src[0]) &&
          !pco_refs_are_overlapping_regs(second_dest, first->src[0]);
}

/* Keep the forwarded input intact until its own WDF. Until then, the old
 * coordinate writes must also be unobservable under the sample result span.
 */
static bool sample_coord_forward_window(pco_instr *sample, pco_ref coords,
                                        const pco_instr *other_pending)
{
   pco_ref result = sample->dest[0];
   unsigned own = 1U << pco_ref_get_drc(sample->src[0]);
   unsigned pending = own;
   if (other_pending) {
      if (!independent_sample_pair(other_pending, sample) ||
          pco_refs_are_overlapping_regs(coords, other_pending->dest[0]))
         return false;
      pending |= 1U << pco_ref_get_drc(other_pending->src[0]);
   }

   pco_instr *instr = pco_next_instr(sample);
   for (unsigned n = 0; n < 64 && instr &&
                        instr->parent_block == sample->parent_block;
        ++n, instr = pco_next_instr(instr)) {
      if (instr->op == PCO_OP_SMP || instr->op == PCO_OP_WDF) {
         if (!has_known_reuse_spans(instr) || instr->src[0].val >= _PCO_DRC_COUNT ||
             pco_ref_has_mods_set(instr->src[0]))
            return false;
         unsigned bit = 1U << pco_ref_get_drc(instr->src[0]);
         if (instr->op == PCO_OP_WDF) {
            if (!(pending & bit))
               return false;
            if (bit == own)
               return true;
            pending &= ~bit;
            continue;
         }
         if ((pending & bit) || !pco_instr_has_default_exec(instr) ||
             pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
             pco_instr_get_end(instr) ||
             pco_instr_get_schedswap(instr) != PCO_SCHEDSWAP_NONE)
            return false;
         pending |= bit;
      } else if (!sample_wait_scalar(instr) && !output_sat_pair(instr)) {
         return false;
      }

      if (output_sat_writes(instr, coords) || output_sat_writes(instr, result))
         return false;
      pco_foreach_instr_src (src, instr) {
         if (pco_ref_is_reg(*src) && pco_refs_are_overlapping_regs(*src, result))
            return false;
      }
   }
   return false;
}

static bool try_forward_sample_coords(pco_instr *sample, pco_instr *first,
                                     pco_instr *second,
                                     const pco_instr *other_pending)
{
   pco_ref old_coords = sample->src[2], result = sample->dest[0];
   unsigned old_base = pco_ref_get_temp(old_coords);
   unsigned result_base = pco_ref_get_temp(result);
   /* The original two coordinate writes are dead after the complete result
    * arrives. Both the copies and the admitted SMP have default execution.
    */
   if (pco_ref_get_bits(result) != 32 || pco_ref_has_mods_set(result) ||
       old_base < result_base ||
       old_base + 2 > result_base + pco_ref_get_chans(result))
      return false;

   bool first_is_low = pco_ref_get_temp(first->dest[0]) == old_base;
   pco_instr *low = first_is_low ? first : second;
   pco_instr *high = first_is_low ? second : first;
   pco_ref coords = old_coords;
   coords.val = pco_ref_get_temp(low->src[0]);
   if (pco_ref_get_temp(high->src[0]) != coords.val + 1 ||
       !ref_src_map_valid(coords, PCO_IO_S1, NULL) ||
       /* All three-source lower mappings have at least seven S1 bits. */
       pco_map_reg_index_bits(coords) > MAX2(7, pco_map_reg_index_bits(old_coords)) ||
       pco_refs_are_overlapping_regs(coords, result) ||
       !sample_coord_forward_window(sample, coords, other_pending))
      return false;

   sample->src[2] = coords;
   /* Preserve the covering write if the removed copies used the alpha slot. */
   if (old_base + 2 > result_base + 3)
      sample->omit_sample_alpha = false;
   return true;
}

/* Use the already validated sample schedule. Two adjacent copies have the
 * same pending requests. Forward a complete coordinate when possible and
 * otherwise form the original copy pair. Neither changes the sample schedule.
 */
static void pack_sample_coord_copies(pco_block *block, bool forward_only)
{
   const pco_instr *pending[_PCO_DRC_COUNT] = {0};
   pco_foreach_instr_in_block (sample, block) {
      if (sample->op != PCO_OP_SMP && sample->op != PCO_OP_WDF)
         continue;

      enum pco_drc drc = pco_ref_get_drc(sample->src[0]);
      if (sample->op == PCO_OP_WDF) {
         pending[drc] = NULL;
         continue;
      }
      enum pco_drc other = drc == PCO_DRC_0 ? PCO_DRC_1 : PCO_DRC_0;
      bool counter_free = !pending[drc];
      pending[drc] = sample;

      pco_instr *second = pco_prev_instr(sample);
      pco_instr *first = pco_prev_instr(second);
      if (!can_pack_sample_coord_copies(sample, first, second))
         continue;

      if (!counter_free || !try_forward_sample_coords(sample, first, second, pending[other])) {
         if (forward_only)
            continue;
         pco_builder b =
            pco_builder_create(sample->parent_func, pco_cursor_before_instr(first));
         pco_mbyp2(&b, first->dest[0], second->dest[0], first->src[0], second->src[0]);
      }
      pco_instr_delete(first);
      pco_instr_delete(second);
   }
}

/* Sink waits from the already-validated sample schedule after all ALU pairing
 * and other physical rewrites. Each candidate is an entire group. The first
 * wait of an adjacent pair stops at the second wait, and we visit it only once.
 */
static bool is_sample_schedswap_prep(pco_instr *instr);

static void schedule_late_sample_waits_impl(pco_block *block, bool coordinate_only)
{
   for (unsigned pass = 0; pass < (coordinate_only ? 1u : 6u); ++pass) {
      bool moved = false;
      pco_instr *pending[_PCO_DRC_COUNT] = {0};

      pco_foreach_instr_in_block (instr, block) {
         if (instr->op == PCO_OP_SMP) {
            enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
            assert(!pending[drc]);
            pending[drc] = instr;
            continue;
         }
         if (instr->op != PCO_OP_WDF)
            continue;

         enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
         enum pco_drc other = drc == PCO_DRC_0 ? PCO_DRC_1 : PCO_DRC_0;
         pco_instr *sample = pending[drc];
         assert(sample);

         /* The final traversal only opens windows blocked by a paired copy.
          * All other waits keep the result of the original scheduling pass.
          */
         if (coordinate_only) {
            pco_instr *next = pco_next_instr(instr);
            if (!next || next->parent_block != block || next->op != PCO_OP_MBYP2) {
               pending[drc] = NULL;
               continue;
            }
         }

         pco_instr *scan = instr;
         pco_instr *best_last = instr;
         pco_instr *other_live = pending[other];
         pco_instr *crossed_other_smp = NULL;
         bool crossed_other_wdf = false;
         for (unsigned n = 0; n < 96; ++n) {
            pco_instr *next = pco_next_instr(scan);
            if (!next || next->parent_block != block)
               break;

            if (next->op == PCO_OP_WDF) {
               if (!coordinate_only && other_live && !crossed_other_smp &&
                   pco_ref_get_drc(next->src[0]) == other) {
                  other_live = NULL;
                  crossed_other_wdf = true;
                  scan = next;
                  continue;
               }
               break;
            } else if (next->op == PCO_OP_SMP) {
               if (crossed_other_wdf || pco_ref_get_drc(next->src[0]) != other ||
                   other_live || !independent_sample_pair(sample, next))
                  break;
               other_live = next;
               crossed_other_smp = next;
            } else {
               bool scalar = next->op != PCO_OP_MOVI32 &&
                             (coordinate_only ? sample_wait_scalar(next)
                                              : sample_wait_step(next));
               bool coordinate = coordinate_only && next->op == PCO_OP_MBYP2 &&
                                 is_sample_schedswap_prep(next);
               if ((!scalar && !output_sat_pair(next) && !coordinate) ||
                   !independent_of_sample(next, sample) ||
                   (other_live && !independent_of_sample(next, other_live)))
                  break;
            }
            scan = next;
            best_last = next;
         }

         if (best_last != instr) {
            list_del(&instr->link);
            list_add(&instr->link, &best_last->link);
            moved = true;
            if (crossed_other_wdf)
               break;
            pending[drc] = NULL;
            if (crossed_other_smp)
               pending[other] = crossed_other_smp;
         } else {
            pending[drc] = NULL;
         }
      }
      if (!moved || coordinate_only)
         break;
   }
}

/* Redirect a pair of scalar coordinate definitions immediately preceding one
 * or more 2D SMPs into a dead contiguous TEMP pair when later independent
 * instructions overwrite the original coordinate registers before the last
 * SMP's result is read, thereby unblocking WDF sinking without extra regs.
 */
static void redirect_dead_smp_coords(pco_block *block)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   unsigned temps = func->temps;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       shader->data.common.spilled_temps ||
       temps != shader->data.common.temps || temps < 4 || temps > 64)
      return;

   const bool multi_block = !list_is_singular(&func->body);
   uint64_t cross_live = 0;
   if (multi_block) {
      pco_foreach_block_in_func (other, func) {
         if (other == block)
            continue;
         uint64_t def = 0;
         pco_foreach_instr_in_block (instr, other) {
            pco_foreach_instr_src (s, instr) {
               if (pco_ref_is_idx_reg(*s))
                  return;
               if (pco_ref_is_temp(*s) && s->val < 64) {
                  unsigned w = pco_ref_get_chans(*s);
                  cross_live |= BITFIELD64_RANGE(s->val, MIN2(w, 64u - s->val)) & ~def;
               }
            }
            if (pco_instr_has_default_exec(instr)) {
               pco_foreach_instr_dest (d, instr) {
                  if (pco_ref_is_idx_reg(*d))
                     return;
                  if (pco_ref_is_temp(*d) && d->val < 64) {
                     unsigned w = pco_ref_get_chans(*d);
                     def |= BITFIELD64_RANGE(d->val, MIN2(w, 64u - d->val));
                  }
               }
            }
         }
      }
   }

   unsigned pending_drcs = 0;
   pco_foreach_instr_in_block (first_smp, block) {
      if (first_smp->op == PCO_OP_WDF) {
         pending_drcs &= ~BITFIELD_BIT(pco_ref_get_drc(first_smp->src[0]));
         continue;
      }
      if (first_smp->op != PCO_OP_SMP)
         continue;
      bool idle_before = pending_drcs == 0;
      pending_drcs |= BITFIELD_BIT(pco_ref_get_drc(first_smp->src[0]));
      if (!idle_before || !has_known_reuse_spans(first_smp) ||
          !output_sat_temp(first_smp->src[2], 2))
         continue;

      pco_ref coords = first_smp->src[2];
      unsigned c0 = coords.val;
      if (c0 + 2 > func->temps || (cross_live & BITFIELD64_RANGE(c0, 2)))
         continue;

      pco_instr *def_b = pco_prev_instr(first_smp);
      pco_instr *def_a = def_b ? pco_prev_instr(def_b) : NULL;
      bool paired_def = false;
      bool a_is_high = false;
      if (def_b && def_b->parent_block == block && output_sat_pair(def_b)) {
         unsigned d0 = def_b->dest[0].val, d1 = def_b->dest[1].val;
         if ((d0 == c0 && d1 == c0 + 1) || (d0 == c0 + 1 && d1 == c0)) {
            bool bad_def = false;
            pco_foreach_instr_src (s, def_b)
               bad_def |= pco_ref_is_idx_reg(*s);
            if (!bad_def) {
               paired_def = true;
               a_is_high = d0 == c0 + 1;
            }
         }
      }
      if (!paired_def) {
         if (!def_a || !def_b || def_a->parent_block != block ||
             def_b->parent_block != block)
            continue;
         if ((!is_pairable_scalar_alu(def_a, 0) && !is_plain_alu_gap_copy(def_a)) ||
             (!is_pairable_scalar_alu(def_b, 0) && !is_plain_alu_gap_copy(def_b)))
            continue;
         if (!output_sat_temp(def_a->dest[0], 1) || !output_sat_temp(def_b->dest[0], 1))
            continue;
         unsigned da = def_a->dest[0].val, db = def_b->dest[0].val;
         if (!((da == c0 && db == c0 + 1) || (da == c0 + 1 && db == c0)))
            continue;
         a_is_high = da == c0 + 1;
         bool bad_def = false;
         pco_foreach_instr_src (s, def_a)
            bad_def |= pco_ref_is_idx_reg(*s);
         pco_foreach_instr_src (s, def_b)
            bad_def |= pco_ref_is_idx_reg(*s) || overlaps_temp(*s, def_a->dest[0]);
         if (bad_def)
            continue;
      }

      /* Collect all consecutive SMPs sharing coords before coords is killed,
       * confirm no non-SMP reads coords while live, and locate the first
       * consumer of the last SMP's result. */
      pco_instr *smps[8];
      unsigned num_smps = 0;
      unsigned c_live = 0x3;
      bool ok = true;
      for (pco_instr *i = first_smp; i && i->parent_block == block;
           i = pco_next_instr(i)) {
         if (pco_op_info[i->op].has_target_cf_node || !list_is_empty(&i->phi_srcs)) {
            ok = false;
            break;
         }
         pco_foreach_instr_src (s, i)
            ok &= !pco_ref_is_idx_reg(*s);
         pco_foreach_instr_dest (d, i)
            ok &= !pco_ref_is_idx_reg(*d);
         if (!ok)
            break;

         if (c_live) {
            bool is_shared_smp = i->op == PCO_OP_SMP && has_known_reuse_spans(i) &&
               pco_refs_are_equal(i->src[2], coords, true) &&
               !overlaps_temp(i->dest[0], coords);
            if (is_shared_smp) {
               if (c_live != 0x3 || num_smps >= ARRAY_SIZE(smps)) {
                  ok = false;
                  break;
               }
               for (unsigned s = 0; s < i->num_srcs; ++s) {
                  if (s != 2 && overlaps_temp(i->src[s], coords))
                     ok = false;
               }
               if (!ok)
                  break;
               smps[num_smps++] = i;
            } else {
               pco_foreach_instr_src (s, i) {
                  if (!pco_ref_is_temp(*s))
                     continue;
                  unsigned mask = BITFIELD_RANGE(s->val, pco_ref_get_chans(*s));
                  if ((mask & BITFIELD_BIT(c0)) && (c_live & 1))
                     ok = false;
                  if ((mask & BITFIELD_BIT(c0 + 1)) && (c_live & 2))
                     ok = false;
               }
               if (!ok)
                  break;
            }
            if (pco_instr_has_default_exec(i)) {
               pco_foreach_instr_dest (d, i) {
                  if (!pco_ref_is_temp(*d))
                     continue;
                  unsigned mask = BITFIELD_RANGE(d->val, pco_ref_get_chans(*d));
                  if (mask & BITFIELD_BIT(c0))
                     c_live &= ~1u;
                  if (mask & BITFIELD_BIT(c0 + 1))
                     c_live &= ~2u;
               }
            }
         }
      }
      if (!ok || !num_smps)
         continue;

      /* Find the first consumer of last_smp->dest[0] after last_smp, and
       * check whether coords is overwritten before that consumer (WAR). */
      pco_instr *last_smp = smps[num_smps - 1];
      pco_instr *first_cons = NULL;
      bool war_blocks = false;
      for (pco_instr *i = pco_next_instr(last_smp); i && i->parent_block == block;
           i = pco_next_instr(i)) {
         bool reads_result = false;
         pco_foreach_instr_src (s, i)
            reads_result |= overlaps_temp(*s, last_smp->dest[0]);
         if (reads_result) {
            first_cons = i;
            break;
         }
         pco_foreach_instr_dest (d, i)
            war_blocks |= overlaps_temp(*d, coords);
      }
      if (!war_blocks || (!first_cons && !multi_block))
         continue;

      /* Compute dead registers from first_smp onward that are also completely
       * untouched (neither read nor written) before first_cons. */
      uint64_t blocked = BITFIELD64_RANGE(c0, 2) | cross_live;
      uint64_t written = 0;
      bool past_cons = false;
      for (pco_instr *i = first_smp; i && i->parent_block == block;
           i = pco_next_instr(i)) {
         if (i == first_cons)
            past_cons = true;
         uint64_t rmask = 0, wmask = 0;
         pco_foreach_instr_src (s, i) {
            if (pco_ref_is_temp(*s) && s->val < 64) {
               unsigned w = pco_ref_get_chans(*s);
               rmask |= BITFIELD64_RANGE(s->val, MIN2(w, 64u - s->val));
            }
         }
         pco_foreach_instr_dest (d, i) {
            if (pco_ref_is_temp(*d) && d->val < 64) {
               unsigned w = pco_ref_get_chans(*d);
               wmask |= BITFIELD64_RANGE(d->val, MIN2(w, 64u - d->val));
            }
         }
         if (!past_cons) {
            blocked |= rmask | wmask;
         } else {
            blocked |= rmask & ~written;
            if (i->op == PCO_OP_DITR || i->op == PCO_OP_DITRP ||
                i->op == PCO_OP_ITRSMP)
               blocked |= wmask;
         }
         if (pco_instr_has_default_exec(i))
            written |= wmask;
      }

      unsigned allocated =
         MIN2(ALIGN_POT(func->temps, ROGUE_USRM_GRANULARITY_IN_REGISTERS),
              MIN2(64u, rogue_get_temps(shader->ctx->dev_info)));
      unsigned chosen = UINT_MAX;
      for (unsigned d = 0; d + 2 <= allocated; ++d) {
         if (blocked & BITFIELD64_RANGE(d, 2))
            continue;
         pco_ref new_a = paired_def ? def_b->dest[0] : def_a->dest[0];
         pco_ref new_b = paired_def ? def_b->dest[1] : def_b->dest[0];
         new_a.val = a_is_high ? d + 1 : d;
         new_b.val = a_is_high ? d : d + 1;
         if (!paired_def) {
            bool b_reads_new_a = false;
            pco_foreach_instr_src (s, def_b)
               b_reads_new_a |= overlaps_temp(*s, new_a);
            if (b_reads_new_a)
               continue;
         }
         pco_ref new_coords = coords;
         new_coords.val = d;
         if (!ref_src_map_valid(new_coords, PCO_IO_S1, NULL) ||
             pco_map_reg_index_bits(new_coords) > MAX2(7, pco_map_reg_index_bits(coords)) ||
             pco_map_reg_index_bits(new_a) > 11 ||
             pco_map_reg_index_bits(new_b) > 11)
            continue;
         chosen = d;
         break;
      }
      if (chosen == UINT_MAX)
         continue;

      if (paired_def) {
         def_b->dest[0].val = a_is_high ? chosen + 1 : chosen;
         def_b->dest[1].val = a_is_high ? chosen : chosen + 1;
      } else {
         def_a->dest[0].val = a_is_high ? chosen + 1 : chosen;
         def_b->dest[0].val = a_is_high ? chosen : chosen + 1;
      }
      for (unsigned m = 0; m < num_smps; ++m)
         smps[m]->src[2].val = chosen;
      if (chosen + 2 > func->temps)
         func->temps = shader->data.common.temps = chosen + 2;
   }
}

static void schedule_late_sample_waits(pco_block *block)
{
   schedule_late_sample_waits_impl(block, false);
}

static bool is_sample_schedswap_prep(pco_instr *instr)
{
   if (instr->op != PCO_OP_MBYP2)
      return sample_wait_scalar(instr) || output_sat_pair(instr);

   return instr->num_dests == 2 && instr->num_srcs == 2 &&
          output_sat_default_mods(instr, false, false) &&
          output_sat_temp(instr->src[0], 1) && output_sat_temp(instr->src[1], 1) &&
          output_sat_temp(instr->dest[0], 1) && output_sat_temp(instr->dest[1], 1);
}

/* Full physical RAW/WAR/WAW, using each complete selected result span. */
static bool ready_issue_commutes(const pco_instr *a, const pco_instr *b)
{
   pco_foreach_instr_dest (dest, a) {
      pco_foreach_instr_dest (other, b) {
         if (pco_refs_are_overlapping_regs(*dest, *other))
            return false;
      }
      pco_foreach_instr_src (src, b) {
         if (pco_ref_is_reg(*src) &&
             pco_refs_are_overlapping_regs(*dest, *src))
            return false;
      }
   }
   pco_foreach_instr_dest (dest, b) {
      pco_foreach_instr_src (src, a) {
         if (pco_ref_is_reg(*src) &&
             pco_refs_are_overlapping_regs(*dest, *src))
            return false;
      }
   }
   return true;
}

static bool ready_issue_pure(pco_instr *instr)
{
   if (!is_sample_schedswap_prep(instr) || instr->op == PCO_OP_MOVI32)
      return false;
   pco_foreach_instr_src (src, instr) {
      if (!pco_ref_is_reg(*src) || pco_ref_is_idx_reg(*src))
         return false;
   }
   return true;
}

/* A ready first lane may release registers needed by the next request while
 * the second lane still needs the pending request. Split only if a complete
 * dependency-closed issue window can actually move before the existing wait.
 * No IR changes occur until the entire transaction has been checked.
 */
static pco_instr *try_ready_sample_issue(pco_instr *wait, pco_instr *pending)
{
   pco_block *block = wait->parent_block;
   pco_instr *pair = pco_next_instr(wait);
   if (!pair || pair->parent_block != block ||
       pair->op != PCO_OP_FADD_PAIR || !output_sat_pair(pair) ||
       !output_sat_default_mods(pair, false, false))
      return NULL;
   pco_foreach_instr_src (src, pair) {
      if (!output_sat_temp(*src, 1) || pco_map_reg_index_bits(*src) > 8)
         return NULL;
   }
   pco_foreach_instr_dest (dest, pair) {
      if (pco_map_reg_index_bits(*dest) > 8)
         return NULL;
   }

   pco_instr ready = *pair, late = *pair;
   ready.op = late.op = PCO_OP_FADD;
   memset(ready.mod, 0, sizeof(ready.mod));
   memset(late.mod, 0, sizeof(late.mod));
   pco_instr_set_rpt(&ready, 1);
   pco_instr_set_rpt(&late, 1);
   ready.num_dests = late.num_dests = 1;
   ready.num_srcs = late.num_srcs = 2;
   late.dest = pair->dest + 1;
   late.src = pair->src + 2;
   if (!is_pairable_scalar_alu(&ready, 0) ||
       !is_pairable_scalar_alu(&late, 0) ||
       !ready_issue_commutes(&ready, &late) ||
       !independent_of_sample(&ready, pending) ||
       independent_of_sample(&late, pending))
      return NULL;

   pco_instr *window[16];
   bool move[16] = {0};
   unsigned count = 0;
   pco_instr *next = pco_next_instr(pair), *sample = NULL;
   while (next && next->parent_block == block && count < ARRAY_SIZE(window)) {
      window[count++] = next;
      if (next->op == PCO_OP_SMP) {
         sample = next;
         break;
      }
      if (!ready_issue_pure(next))
         return NULL;
      next = pco_next_instr(next);
   }
   if (!sample || !has_known_reuse_spans(sample) ||
       pco_instr_get_dim(sample) != PCO_DIM_2D ||
       !pco_instr_get_fcnorm(sample) || pco_instr_get_integer(sample) ||
       pco_instr_get_nncoords(sample) ||
       (pco_ref_get_imm(sample->src[5]) != 3 &&
        pco_ref_get_imm(sample->src[5]) != 4) ||
       !pco_instr_has_default_exec(sample) || pco_instr_get_atom(sample) ||
       pco_instr_get_olchk(sample) || pco_instr_get_end(sample) ||
       pco_ref_get_drc(sample->src[0]) == pco_ref_get_drc(wait->src[0]) ||
       !independent_sample_pair(pending, sample))
      return NULL;

   /* A predecessor which cannot commute with any selected successor must
    * accompany it. The original order of selected instructions is retained.
    */
   move[count - 1] = true;
   for (int i = count - 2; i >= 0; --i) {
      for (unsigned j = i + 1; j < count; ++j) {
         if (move[j] && !ready_issue_commutes(window[i], window[j]))
            move[i] = true;
      }
   }
   for (unsigned i = 0; i < count; ++i) {
      if (!move[i])
         continue;
      if (!ready_issue_commutes(&late, window[i]) ||
          (window[i] != sample && !independent_of_sample(window[i], pending)))
         return NULL;
   }

   pco_builder b = pco_builder_create(block->parent_func,
                                     pco_cursor_before_instr(wait));
   pco_instr *last = pco_fadd(&b, ready.dest[0], ready.src[0], ready.src[1]);
   for (unsigned i = 0; i < count; ++i) {
      if (move[i]) {
         list_del(&window[i]->link);
         list_add(&window[i]->link, &last->link);
         last = window[i];
      }
   }
   b = pco_builder_create(block->parent_func, pco_cursor_before_instr(pair));
   pco_fadd(&b, late.dest[0], late.src[0], late.src[1]);
   pco_instr_delete(pair);
   return sample;
}

static void schedule_ready_sample_issues(pco_block *block)
{
   pco_instr *pending[_PCO_DRC_COUNT] = {0};
   pco_foreach_instr_in_block (instr, block) {
      if (instr->op != PCO_OP_SMP && instr->op != PCO_OP_WDF)
         continue;
      enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
      if (instr->op == PCO_OP_SMP) {
         assert(!pending[drc]);
         pending[drc] = instr;
         continue;
      }
      assert(pending[drc]);
      enum pco_drc other = drc == PCO_DRC_0 ? PCO_DRC_1 : PCO_DRC_0;
      if (!pending[other])
         pending[other] = try_ready_sample_issue(instr, pending[drc]);
      pending[drc] = NULL;
   }
}

/* This pass renames a drained-to-drained suffix, not individual fence bits.
 * Prove the original request/wait pairing and physical lifetimes first.
 */
static bool free_counter_sample(pco_instr *instr)
{
   bool ordinary = instr->op == PCO_OP_SMP && has_known_reuse_spans(instr) &&
          pco_instr_get_dim(instr) == PCO_DIM_2D &&
          pco_instr_get_fcnorm(instr) && !pco_instr_get_integer(instr) &&
          !pco_instr_get_nncoords(instr) &&
          (pco_ref_get_imm(instr->src[5]) == 3 ||
           pco_ref_get_imm(instr->src[5]) == 4) &&
          pco_instr_has_default_exec(instr) && !pco_instr_get_atom(instr) &&
          !pco_instr_get_olchk(instr) && !pco_instr_get_end(instr) &&
          pco_instr_get_schedswap(instr) == PCO_SCHEDSWAP_NONE &&
          instr->src[0].val <= PCO_DRC_1 &&
          !pco_ref_has_mods_set(instr->src[0]);
   if (!ordinary || !output_sat_temp(instr->dest[0],
                                      pco_ref_get_imm(instr->src[5])))
      return false;
   for (unsigned s = 1; s <= 3; ++s) {
      if (pco_ref_is_idx_reg(instr->src[s]) ||
          pco_ref_get_bits(instr->src[s]) != 32 ||
          pco_ref_has_mods_set(instr->src[s]))
         return false;
   }
   return true;
}

static bool free_counter_pure(pco_instr *instr)
{
   if (!ready_issue_pure(instr))
      return false;
   pco_foreach_instr_dest (dest, instr) {
      if (!output_sat_temp(*dest, 1))
         return false;
   }
   return true;
}

static bool free_counter_suffix(pco_instr *first)
{
   pco_instr *active[_PCO_DRC_COUNT] = {0};
   for (pco_instr *i = first; i && i->parent_block == first->parent_block;
        i = pco_next_instr(i)) {
      if (i->op == PCO_OP_WDF) {
         if (!has_known_reuse_spans(i) || i->src[0].val > PCO_DRC_1 ||
             pco_ref_has_mods_set(i->src[0]) || !active[i->src[0].val])
            return false;
         active[i->src[0].val] = NULL;
         continue;
      }
      if (i->op == PCO_OP_SMP) {
         if (!free_counter_sample(i) || active[i->src[0].val])
            return false;
      } else {
         pco_foreach_instr_src (src, i) {
            if (pco_ref_is_drc(*src))
               return false;
         }
         if (!free_counter_pure(i) &&
             ((active[0] || active[1]) || !is_reuse_tail_instr(i)))
            return false;
      }
      for (unsigned d = 0; d < _PCO_DRC_COUNT; ++d) {
         if (active[d] && !independent_of_sample(i, active[d]))
            return false;
      }
      if (i->op == PCO_OP_SMP)
         active[i->src[0].val] = i;
   }
   return !active[0] && !active[1];
}

static bool free_counter_split(pco_instr *pair, pco_instr lane[2])
{
   if (pair->op != PCO_OP_FADD_PAIR || !output_sat_pair(pair) ||
       !output_sat_default_mods(pair, false, false))
      return false;
   pco_foreach_instr_src (src, pair) {
      enum pco_reg_class cls = pco_ref_get_reg_class(*src);
      if (pco_ref_has_mods_set(*src) || pco_map_reg_index_bits(*src) > 8 ||
          (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_SHARED))
         return false;
   }
   for (unsigned n = 0; n < 2; ++n) {
      if (pco_map_reg_index_bits(pair->dest[n]) > 8)
         return false;
      lane[n] = *pair;
      lane[n].op = PCO_OP_FADD;
      memset(lane[n].mod, 0, sizeof(lane[n].mod));
      pco_instr_set_rpt(&lane[n], 1);
      lane[n].num_srcs = 2;
      lane[n].num_dests = 1;
      lane[n].src = pair->src + n * 2;
      lane[n].dest = pair->dest + n;
      if (!is_pairable_scalar_alu(&lane[n], 0))
         return false;
   }
   return ready_issue_commutes(&lane[0], &lane[1]);
}

static bool free_counter_reads_result(const pco_instr *instr,
                                      const pco_instr *pending)
{
   pco_foreach_instr_src (src, instr) {
      if (pco_ref_is_reg(*src) &&
          pco_refs_are_overlapping_regs(*src, pending->dest[0]))
         return true;
   }
   return false;
}

/* Move the next request and its independent predecessors before the wait.
 * A mixed-ready add pair can be split when its ready lane prepares the
 * request. Keep each request's wait by renaming both counters in the suffix.
 */
static pco_instr *try_free_counter_issue(pco_instr *wait, pco_instr *pending)
{
   if (wait->op != PCO_OP_WDF || !has_known_reuse_spans(wait) ||
       wait->src[0].val > PCO_DRC_1 || pco_ref_has_mods_set(wait->src[0]) ||
       !free_counter_sample(pending) ||
       !pco_refs_are_equal(wait->src[0], pending->src[0], false))
      return NULL;
   pco_instr *window[17], *pair = NULL, *sample = NULL;
   pco_instr lane[2];
   bool move[17] = {0};
   unsigned count = 0, ready = 0, pair_at = 0;
   pco_instr *next = pco_next_instr(wait);
   for (unsigned n = 0; n < 16 && next &&
                        next->parent_block == wait->parent_block;
        ++n, next = pco_next_instr(next)) {
      if (next->op == PCO_OP_SMP) {
         window[count++] = sample = next;
         break;
      }
      if (!free_counter_pure(next))
         return NULL;
      if (!pair && free_counter_split(next, lane)) {
         bool first = independent_of_sample(&lane[0], pending);
         bool second = independent_of_sample(&lane[1], pending);
         /* A write to the pending result must also stay after the wait. */
         if (first != second) {
            pair = next;
            ready = first ? 0 : 1;
            pair_at = count;
            window[count++] = &lane[0];
            window[count++] = &lane[1];
            continue;
         }
      }
      window[count++] = next;
   }
   if (!sample || !free_counter_sample(sample) ||
       pco_ref_get_drc(sample->src[0]) != pco_ref_get_drc(wait->src[0]) ||
       !independent_sample_pair(pending, sample) || !free_counter_suffix(sample))
      return NULL;
   move[count - 1] = true;
   for (int i = count - 2; i >= 0; --i) {
      for (unsigned j = i + 1; j < count; ++j) {
         if (move[j] && !ready_issue_commutes(window[i], window[j]))
            move[i] = true;
      }
   }
   if (pair && (!move[pair_at + ready] || move[pair_at + (ready ^ 1)]))
      return NULL;
   bool overlaps_result_use = false;
   for (unsigned i = 0; i < count; ++i) {
      if (move[i] && !independent_of_sample(window[i], pending))
         return NULL;
      if (!move[i] && free_counter_reads_result(window[i], pending))
         overlaps_result_use = true;
   }
   if (!overlaps_result_use)
      return NULL;

   /* The original wait drains the only prefix request. Everything from the
    * next SMP onward had a verified empty-entry/empty-exit pairing, so swap
    * both counter names across the entire suffix, including every WDF.
    */
   for (pco_instr *i = sample; i && i->parent_block == wait->parent_block;
        i = pco_next_instr(i)) {
      if (i->op == PCO_OP_SMP || i->op == PCO_OP_WDF)
         i->src[0] = pco_ref_drc(pco_ref_get_drc(i->src[0]) ^ 1);
   }
   for (unsigned i = 0; i < count; ++i) {
      if (!move[i])
         continue;
      if (pair && window[i] == &lane[ready]) {
         pco_builder b = pco_builder_create(wait->parent_block->parent_func,
                                            pco_cursor_before_instr(wait));
         pco_fadd(&b, lane[ready].dest[0], lane[ready].src[0], lane[ready].src[1]);
      } else {
         list_del(&window[i]->link);
         list_add(&window[i]->link, wait->link.prev);
      }
   }
   if (pair) {
      pco_instr *late = &lane[ready ^ 1];
      pco_builder b = pco_builder_create(wait->parent_block->parent_func,
                                         pco_cursor_before_instr(pair));
      pco_fadd(&b, late->dest[0], late->src[0], late->src[1]);
      pco_instr_delete(pair);
   }
   return sample;
}

static void schedule_free_counter_issues(pco_block *block)
{
   pco_instr *pending[_PCO_DRC_COUNT] = {0};
   pco_foreach_instr_in_block (instr, block) {
      if (instr->op != PCO_OP_SMP && instr->op != PCO_OP_WDF)
         continue;
      enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
      if (instr->op == PCO_OP_SMP) {
         assert(!pending[drc]);
         pending[drc] = instr;
      } else {
         assert(pending[drc]);
         enum pco_drc other = drc == PCO_DRC_0 ? PCO_DRC_1 : PCO_DRC_0;
         if (!pending[other])
            pending[other] = try_free_counter_issue(instr, pending[drc]);
         pending[drc] = NULL;
      }
   }
}

static bool is_sample_schedswap_mode(const pco_instr *sample)
{
   return pco_instr_get_dim(sample) == PCO_DIM_2D &&
          pco_instr_get_fcnorm(sample) && !pco_instr_get_nncoords(sample) &&
          !pco_instr_get_integer(sample) &&
          pco_instr_get_mcu_cache_mode_ld(sample) == PCO_MCU_CACHE_MODE_LD_NORMAL;
}

static bool is_matching_sample_wait(pco_instr *wait, const pco_instr *sample)
{
   return wait && wait->parent_block == sample->parent_block &&
          wait->op == PCO_OP_WDF && has_known_reuse_spans(wait) &&
          pco_refs_are_equal(wait->src[0], sample->src[0], false);
}

static uint64_t group_temp_mask(const pco_ref *refs, unsigned count);

/* Protect an earlier outstanding request and every TEMP touched through
 * this request's WDF. After WDF, also protect incoming values that are read
 * before their next unconditional definition.
 */
static uint64_t coordinate_scratch_busy(pco_instr *copy, pco_instr *sample,
                                        const pco_instr *other)
{
   uint64_t busy = other ? group_temp_mask(other->src, other->num_srcs) |
                           group_temp_mask(other->dest, other->num_dests) : 0;
   uint64_t defined = 0;
   bool drained = false;
   unsigned steps = 0;
   for (pco_instr *i = copy; i && i->parent_block == copy->parent_block;
        i = pco_next_instr(i)) {
      if (++steps > 128)
         return UINT64_MAX;
      drained |= is_matching_sample_wait(i, sample);
      uint64_t reads = group_temp_mask(i->src, i->num_srcs);
      uint64_t writes = group_temp_mask(i->dest, i->num_dests);
      busy |= drained ? reads & ~defined : reads | writes;
      if (drained && pco_instr_has_default_exec(i))
         defined |= writes;
   }
   return drained ? busy : UINT64_MAX;
}

/* Find the last scalar definition of each lane. A read before finding its
 * definition means that the sample is not the only consumer. Keep the search
 * within the current wait interval so any earlier outstanding request is
 * still represented in the caller's pending state.
 */
static pco_instr *sample_coordinate_defs(pco_instr *sample, pco_ref coords,
                                         pco_ref *defs[2])
{
   uint64_t missing = BITFIELD64_RANGE(coords.val, 2);
   pco_instr *instr = sample;
   for (unsigned steps = 0; steps < 4; ++steps) {
      instr = pco_prev_instr(instr);
      if (!instr || instr->parent_block != sample->parent_block)
         break;

      bool prep = is_sample_schedswap_prep(instr);
      if (!prep && (instr->op != PCO_OP_SMP || !has_known_reuse_spans(instr)))
         break;

      pco_foreach_instr_dest (dest, instr) {
         uint64_t written = group_temp_mask(dest, 1) & missing;
         if (!written)
            continue;
         if (!prep || !output_sat_temp(*dest, 1))
            return NULL;
         defs[dest->val - coords.val] = dest;
         missing &= ~written;
      }

      if (group_temp_mask(instr->src, instr->num_srcs) & missing)
         break;
      if (!missing)
         return instr;
   }
   return NULL;
}

/* Redirect dedicated coordinate definitions within the existing TEMP allocation.
 * The sample replaces both original coordinate registers before their next
 * observable use.
 */
static void separate_sample_coordinates(pco_block *block)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   unsigned temps = func->temps;
   if (temps != shader->data.common.temps || temps > 32 ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) !=
          PVR_BVNC_PACK(36, 56, 104, 183))
      return;
   const unsigned allocation = ALIGN_POT(temps, ROGUE_USRM_GRANULARITY_IN_REGISTERS);
   const pco_instr *pending[2] = { NULL, NULL };

   pco_foreach_instr_in_block (sample, block) {
      if (sample->op != PCO_OP_SMP && sample->op != PCO_OP_WDF)
         continue;
      enum pco_drc drc = pco_ref_get_drc(sample->src[0]);
      if (sample->op == PCO_OP_WDF) {
         pending[drc] = NULL;
         continue;
      }
      pending[drc] = sample;
      if (!is_sample_schedswap_mode(sample))
         continue;

      pco_ref coords = sample->src[2], result = sample->dest[0];
      unsigned channels = pco_ref_get_chans(result);
      if (!output_sat_temp(coords, 2) || !output_sat_temp(result, channels) ||
          coords.val < result.val || coords.val + 2 > result.val + channels)
         continue;

      pco_ref *defs[2] = { NULL, NULL };
      pco_instr *first_def = sample_coordinate_defs(sample, coords, defs);
      if (!first_def)
         continue;

      uint64_t busy = coordinate_scratch_busy(first_def, sample, pending[drc ^ 1]);
      unsigned scratch = 0;
      while (scratch + 2 <= allocation && (busy & BITFIELD64_RANGE(scratch, 2)))
         scratch++;
      if (scratch + 2 > allocation)
         continue;
      coords.val = scratch;
      if (!ref_src_map_valid(coords, PCO_IO_S1, NULL))
         continue;

      defs[0]->val = scratch;
      defs[1]->val = scratch + 1;
      sample->src[2] = coords;
      temps = MAX2(temps, scratch + 2);
   }
   func->temps = shader->data.common.temps = temps;
}

/* Put each coordinate add and copy in one group. The add for the second
 * request can move across the first issue only if all physical refs commute.
 */
static pco_instr *try_pair_sample_coordinate_prepares(pco_instr *pair)
{
   if (pair->op != PCO_OP_FADD_PAIR || !output_sat_pair(pair) ||
       !output_sat_default_mods(pair, false, false))
      return NULL;

   pco_instr *copy[2], *sample[2];
   pco_instr *prev = pair;
   for (unsigned n = 0; n < 2; ++n) {
      copy[n] = pco_next_instr(prev);
      if (!is_plain_alu_gap_copy(copy[n]) ||
          copy[n]->parent_block != pair->parent_block ||
          pco_ref_is_idx_reg(copy[n]->src[0]) ||
          !ref_src_map_valid(copy[n]->src[0], PCO_IO_S3, NULL))
         return NULL;
      sample[n] = pco_next_instr(copy[n]);
      if (!sample[n] || sample[n]->parent_block != pair->parent_block ||
          !free_counter_sample(sample[n]) ||
          !is_sample_schedswap_mode(sample[n]))
         return NULL;
      prev = sample[n];
   }
   if (pco_refs_are_equal(sample[0]->src[0], sample[1]->src[0], false))
      return NULL;

   unsigned first = overlaps_temp(pair->dest[1], sample[0]->src[2]);
   pco_instr add[2] = { *pair, *pair };
   for (unsigned n = 0; n < 2; ++n) {
      unsigned lane = first ^ n;
      add[n].op = PCO_OP_FADD;
      add[n].num_dests = 1;
      add[n].num_srcs = 2;
      add[n].dest = &pair->dest[lane];
      add[n].src = &pair->src[2 * lane];
      memset(add[n].mod, 0, sizeof(add[n].mod));
      pco_instr_set_rpt(&add[n], 1);

      uint64_t writes = group_temp_mask(add[n].dest, 1) |
                        group_temp_mask(copy[n]->dest, 1);
      if (writes != group_temp_mask(&sample[n]->src[2], 1) ||
          !is_pairable_scalar_alu(&add[n], 0) ||
          !ready_issue_commutes(&add[n], copy[n]))
         return NULL;
   }
   if (!ready_issue_commutes(&add[0], &add[1]) ||
       !ready_issue_commutes(&add[1], copy[0]) ||
       !independent_of_sample(&add[1], sample[0]))
      return NULL;

   pco_instr *insert[2] = { pair, copy[1] };
   for (unsigned n = 0; n < 2; ++n) {
      pco_builder b = pco_builder_create(pair->parent_block->parent_func,
                                        pco_cursor_before_instr(insert[n]));
      pco_fadd_mbyp(&b, add[n].dest[0], copy[n]->dest[0],
                   add[n].src[0], add[n].src[1], copy[n]->src[0]);
      pco_instr_delete(copy[n]);
   }
   pco_instr_delete(pair);
   return sample[1];
}

/* Two adjacent, independent definitions can feed the sample in one group. */
static pco_instr *try_pair_adjacent_sample_coordinates(pco_instr *add)
{
   if (add->op != PCO_OP_FADD || !is_pairable_scalar_alu(add, 0) ||
       pco_instr_get_sat(add))
      return NULL;

   pco_instr *copy = pco_next_instr(add);
   if (!is_plain_alu_gap_copy(copy) || copy->parent_block != add->parent_block ||
       !ref_src_map_valid(copy->src[0], PCO_IO_S3, NULL) ||
       !ready_issue_commutes(add, copy))
      return NULL;

   pco_instr *sample = pco_next_instr(copy);
   if (!sample || sample->parent_block != add->parent_block ||
       !free_counter_sample(sample) || !is_sample_schedswap_mode(sample))
      return NULL;

   pco_ref coords = sample->src[2];
   if (!output_sat_temp(coords, 2) || !overlaps_temp(add->dest[0], coords) ||
       !overlaps_temp(copy->dest[0], coords))
      return NULL;

   pco_builder b = pco_builder_create(add->parent_block->parent_func,
                                      pco_cursor_before_instr(add));
   pco_fadd_mbyp(&b, add->dest[0], copy->dest[0], add->src[0], add->src[1],
                copy->src[0]);
   pco_instr_delete(add);
   pco_instr_delete(copy);
   return sample;
}

static void pair_sample_coordinate_prepares(pco_block *block)
{
   pco_instr *instr = pco_first_instr(block);
   while (instr && instr->parent_block == block) {
      pco_instr *last = try_pair_sample_coordinate_prepares(instr);
      if (!last)
         last = try_pair_adjacent_sample_coordinates(instr);
      instr = pco_next_instr(last ? last : instr);
   }
}

/* Wait scheduling can leave two originally separate additions adjacent.
 * Group just the two physical definitions of the next sample's coords.
 */
static void pair_final_sample_coordinate_adds(pco_block *block)
{
   pco_foreach_instr_in_block (sample, block) {
      if (sample->op != PCO_OP_SMP || !free_counter_sample(sample) ||
          !is_sample_schedswap_mode(sample) || !output_sat_temp(sample->src[2], 2))
         continue;
      pco_instr *second = pco_prev_instr(sample);
      pco_instr *first = pco_prev_instr(second);
      if (!first || first->parent_block != block || first->op != PCO_OP_FADD ||
          !can_pair_scalar_alu(first, second))
         continue;
      const uint64_t coords = group_temp_mask(&sample->src[2], 1);
      const uint64_t writes = group_temp_mask(first->dest, 1) |
                              group_temp_mask(second->dest, 1);
      if (writes != coords)
         continue;

      pco_builder b = pco_builder_create(block->parent_func, pco_cursor_before_instr(first));
      pco_fadd_pair(&b, first->dest[0], second->dest[0], first->src[0], first->src[1],
                    second->src[0], second->src[1], .sat = pco_instr_get_sat(first));
      pco_instr_delete(first);
      pco_instr_delete(second);
   }
}

static void pair_reused_coordinate_add(pco_instr *add)
{
   pco_instr *prev = pco_prev_instr(add);
   for (unsigned gap = 0; prev && prev->parent_block == add->parent_block && gap < 2;
        ++gap, prev = pco_prev_instr(prev)) {
      if (can_pair_scalar_alu(prev, add) || can_pair_scalar_alu(add, prev)) {
         bool prev_first = can_pair_scalar_alu(prev, add);
         list_del(&add->link);
         list_add(&add->link, prev->link.prev);
         pair_scalar_alu(prev_first ? prev : add, prev_first ? add : prev);
         return;
      }
      if (!is_sample_schedswap_prep(prev) || !ready_issue_commutes(add, prev))
         return;
   }
}

struct sample_coordinate_value {
   pco_ref src[2];
   uint64_t inputs;
};

static bool sample_coordinate_values(pco_instr *i, struct sample_coordinate_value value[2])
{
   bool copy = i->op == PCO_OP_FADD_MBYP && i->num_dests == 2 && i->num_srcs == 3;
   bool adds = i->op == PCO_OP_FADD_PAIR && output_sat_pair(i);
   if ((!copy && !adds) || !output_sat_default_mods(i, false, false) ||
       !output_sat_temp(i->dest[0], 1) || !output_sat_temp(i->dest[1], 1))
      return false;
   pco_instr *sample = pco_next_instr(i);
   if (!sample || sample->parent_block != i->parent_block || sample->op != PCO_OP_SMP ||
       !has_known_reuse_spans(sample) ||
       !output_sat_temp(sample->src[2], 2) ||
       group_temp_mask(i->dest, 2) != group_temp_mask(&sample->src[2], 1))
      return false;

   value[0].src[0] = i->src[0];
   value[0].src[1] = i->src[1];
   value[1].src[0] = i->src[2];
   value[1].src[1] = adds ? i->src[3] : pco_ref_null();
   for (unsigned lane = 0; lane < 2; ++lane) {
      for (unsigned s = 0; s < 2; ++s) {
         pco_ref ref = value[lane].src[s];
         if (!pco_ref_is_null(ref) &&
             (!pco_ref_is_reg(ref) || pco_ref_is_idx_reg(ref) ||
              pco_ref_get_bits(ref) != 32 || !pco_ref_is_scalar(ref) ||
              !ref_src_map_valid(ref, PCO_IO_S0 + s, NULL)))
            return false;
      }
      value[lane].inputs = group_temp_mask(value[lane].src, 2);
   }
   return true;
}

/* Reuse a physical coordinate value when both operands still have
 * their original bits. Treat sample destinations as undefined until
 * the explicit wait completes.
 */
static void reuse_sample_coordinate_values(pco_block *block)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (func->temps > 32 ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return;

   uint64_t pending[2] = {0};
   uint64_t defined = 0;
   struct sample_coordinate_value previous[32];
   pco_foreach_instr_in_block_safe (i, block) {
      struct sample_coordinate_value value[2];
      bool coords = sample_coordinate_values(i, value);
      if (!coords && !has_known_reuse_spans(i) && !is_sample_schedswap_prep(i))
         return;
      if (pco_instr_has_exec_cnd(i) && !pco_instr_has_default_exec(i))
         return;
      if ((i->op == PCO_OP_DITR || i->op == PCO_OP_DITRP) &&
          pco_instr_get_sched(i) != PCO_SCHED_WDF)
         return;

      uint64_t writes = group_temp_mask(i->dest, i->num_dests);
      if (i->op == PCO_OP_SMP || i->op == PCO_OP_WDF) {
         if (!has_known_reuse_spans(i) || i->src[0].val > PCO_DRC_1)
            return;
         enum pco_drc drc = pco_ref_get_drc(i->src[0]);
         if (i->op == PCO_OP_SMP)
            pending[drc] |= writes;
         else
            pending[drc] = 0;
      }

      unsigned reusable = 0, redundant = 0;
      if (coords) {
         for (unsigned lane = 0; lane < 2; ++lane) {
            unsigned dest = i->dest[lane].val;
            if (dest >= func->temps)
               return;
            uint64_t bit = BITFIELD64_BIT(dest);
            if (((pending[0] | pending[1]) & (bit | value[lane].inputs)) ||
                (writes & value[lane].inputs))
               continue;
            reusable |= BITFIELD_BIT(lane);
            if ((defined & bit) &&
                pco_refs_are_equal(value[lane].src[0], previous[dest].src[0], true) &&
                pco_refs_are_equal(value[lane].src[1], previous[dest].src[1], true)) {
               redundant |= BITFIELD_BIT(lane);
               writes &= ~bit;
            }
         }
      }
      u_foreach_bit64 (reg, defined) {
         if (writes & (BITFIELD64_BIT(reg) | previous[reg].inputs))
            defined &= ~BITFIELD64_BIT(reg);
      }
      u_foreach_bit (lane, reusable) {
         unsigned dest = i->dest[lane].val;
         previous[dest] = value[lane];
         defined |= BITFIELD64_BIT(dest);
      }
      if (!redundant)
         continue;
      if (redundant != 3) {
         unsigned kept = redundant == 1 ? 1 : 0;
         pco_builder b = pco_builder_create(func, pco_cursor_before_instr(i));
         pco_ref *src = value[kept].src;
         if (pco_ref_is_null(src[1])) {
            pco_mbyp(&b, i->dest[kept], src[0]);
         } else {
            pco_instr *add = pco_fadd(&b, i->dest[kept], src[0], src[1]);
            pair_reused_coordinate_add(add);
         }
      }
      pco_instr_delete(i);
   }
}

/* Leave both requests' physical sources intact until the retained wait. */
/* Change an RGB accumulation's physical inputs without changing the add
 * order or the grouping of its first two lanes.
 */
static bool rgb_sample_sum(pco_instr *pair, pco_instr *blue,
                           const pco_ref left[3], const pco_ref right[3],
                           const pco_ref new_left[3], const pco_ref new_right[3],
                           bool apply)
{
   if (pair->op != PCO_OP_FADD_PAIR || !output_sat_pair(pair) ||
       !output_sat_default_mods(pair, false, false) ||
       blue->op != PCO_OP_FADD || !is_pairable_scalar_alu(blue, 0) ||
       !output_sat_default_mods(blue, false, false))
      return false;

   for (unsigned lane = 0; lane < 3; ++lane) {
      pco_ref *src = lane < 2 ? pair->src + 2 * lane : blue->src;
      if (pco_ref_has_mods_set(src[0]) || pco_ref_has_mods_set(src[1]))
         return false;
      unsigned slot = pco_refs_are_equal(src[0], left[lane], true) ? 0 : 1;
      if (!pco_refs_are_equal(src[slot], left[lane], true) ||
          !pco_refs_are_equal(src[slot ^ 1], right[lane], true))
         return false;
      if (apply) {
         src[slot].val = new_left[lane].val;
         src[slot ^ 1].val = new_right[lane].val;
      }
   }
   return true;
}

static bool sample_dead_temps(pco_instr *first, uint64_t dead)
{
   for (pco_instr *i = first; i && dead; i = pco_next_instr(i)) {
      struct sample_coordinate_value values[2];
      if (i->parent_block != first->parent_block ||
          (!has_known_reuse_spans(i) && !output_sat_pair(i) &&
           !sample_coordinate_values(i, values)) ||
          !pco_instr_has_default_exec(i) ||
          (pco_instr_has_rpt(i) && pco_instr_get_rpt(i) != 1 &&
           !is_reuse_tail_instr(i)))
         return false;
      pco_foreach_instr_src (src, i) {
         if (pco_ref_is_idx_reg(*src) || (group_temp_mask(src, 1) & dead))
            return false;
      }
      pco_foreach_instr_dest (dest, i) {
         if (pco_ref_is_idx_reg(*dest))
            return false;
         dead &= ~group_temp_mask(dest, 1);
      }
   }
   return true;
}

/* Four independent samples can share two fences if each coordinate pair
 * fits inside its own return span. Use the first pair's dead channels
 * for the initial sum and preserve every arithmetic edge.
 */
static void batch_first_sample_quartet(pco_block *block)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183) ||
       !func->temps || func->temps > 32)
      return;

   pco_instr *sample[5], *prep[5], *wait = NULL;
   unsigned count = 0;
   pco_foreach_instr_in_block (instr, block) {
      if (instr->op == PCO_OP_WDF) {
         wait = instr;
         break;
      }
      if (instr->op == PCO_OP_SMP) {
         if (count == 3)
            return;
         sample[count] = instr;
         prep[count++] = pco_prev_instr(instr);
         continue;
      }
      if (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP) {
         if (count || pco_instr_get_sched(instr) != PCO_SCHED_WDF ||
             !pco_instr_has_default_exec(instr))
            return;
      } else {
         struct sample_coordinate_value values[2];
         if (!sample_coordinate_values(instr, values))
            return;
      }
   }
   if (count != 3 || !wait)
      return;

   pco_instr *window[12];
   pco_instr *i = wait;
   for (unsigned n = 0; n < ARRAY_SIZE(window); ++n) {
      i = pco_next_instr(i);
      if (!i || i->parent_block != block)
         return;
      window[n] = i;
   }
   pco_instr *wait_second = window[0], *wait_fourth = window[9];
   pco_instr *pair[] = { window[1], window[5], window[10] };
   pco_instr *blue[] = { window[2], window[6], window[11] };
   prep[3] = window[3];
   sample[3] = window[4];
   prep[4] = window[7];
   sample[4] = window[8];

   if (sample[3]->op != PCO_OP_SMP || sample[4]->op != PCO_OP_SMP ||
       !is_matching_sample_wait(wait, sample[1]) ||
       !is_matching_sample_wait(wait_second, sample[0]) ||
       !is_matching_sample_wait(wait_fourth, sample[3]) ||
       !pco_refs_are_equal(sample[0]->src[0], sample[2]->src[0], false) ||
       !pco_refs_are_equal(sample[0]->src[0], sample[4]->src[0], false) ||
       !pco_refs_are_equal(sample[1]->src[0], sample[3]->src[0], false) ||
       pco_refs_are_equal(sample[0]->src[0], sample[1]->src[0], false))
      return;

   pco_ref result[5][3], coord[5];
   for (unsigned n = 0; n < ARRAY_SIZE(sample); ++n) {
      struct sample_coordinate_value values[2];
      if (!prep[n] || !free_counter_sample(sample[n]) ||
          sample[n]->num_srcs != 6 ||
          pco_ref_get_imm(sample[n]->src[5]) != 3 ||
          !sample_coordinate_values(prep[n], values))
         return;
      coord[n] = sample[n]->src[2];
      for (unsigned lane = 0; lane < 3; ++lane)
         result[n][lane] = pco_ref_offset(pco_ref_chans(sample[n]->dest[0], 1), lane);
   }

   pco_ref sum[3][3];
   for (unsigned n = 0; n < ARRAY_SIZE(pair); ++n) {
      if (pair[n]->num_dests != 2 || blue[n]->num_dests != 1)
         return;
      sum[n][0] = pair[n]->dest[0];
      sum[n][1] = pair[n]->dest[1];
      sum[n][2] = blue[n]->dest[0];
   }
   pco_ref initial[] = { result[0][0], result[0][1], result[1][2] };
   if (coord[1].val + 3 > func->temps ||
       !rgb_sample_sum(pair[0], blue[0], result[0], result[1], result[0], result[1], false) ||
       !rgb_sample_sum(pair[1], blue[1], result[2], sum[0], result[2], initial, false) ||
       !rgb_sample_sum(pair[2], blue[2], result[3], sum[1], result[3], sum[1], false) ||
       (group_temp_mask(initial, 2) & (group_temp_mask(&result[0][2], 1) |
                                     group_temp_mask(&result[1][2], 1))))
      return;

   /* Prepare the rewrites in local instructions so the same independence
    * proof used elsewhere can check the proposed pending spans.
    */
   pco_instr pending[5], coordinates[5];
   pco_ref sources[5][6], destinations[5], coord_dests[5][2];
   const unsigned new_base[] = { coord[0].val, result[1][0].val, coord[2].val,
                                 coord[1].val, result[4][0].val };
   for (unsigned n = 0; n < ARRAY_SIZE(sample); ++n) {
      pending[n] = *sample[n];
      coordinates[n] = *prep[n];
      memcpy(sources[n], sample[n]->src, sizeof(sources[n]));
      destinations[n] = sample[n]->dest[0];
      if (n == 3)
         destinations[n].val = new_base[n];
      sources[n][2].val = new_base[n];
      pending[n].src = sources[n];
      pending[n].dest = &destinations[n];
      for (unsigned d = 0; d < 2; ++d) {
         coord_dests[n][d] = prep[n]->dest[d];
         coord_dests[n][d].val = new_base[n] + prep[n]->dest[d].val - coord[n].val;
      }
      coordinates[n].dest = coord_dests[n];
      for (unsigned old = 0; n < 4 && old < n; ++old) {
         if (!independent_of_sample(&coordinates[n], &pending[old]) ||
             !independent_sample_pair(&pending[old], &pending[n]))
            return;
      }
   }

   uint64_t deferred = group_temp_mask(&destinations[2], 2) |
                       group_temp_mask(&sources[2][2], 1) |
                       group_temp_mask(&sources[3][2], 1);
   if ((group_temp_mask(initial, 3) & deferred) ||
       (group_temp_mask(prep[3]->src, prep[3]->num_srcs) &
        (group_temp_mask(sum[0], 3) | group_temp_mask(initial, 3))) ||
       !independent_of_sample(pair[1], sample[3]) ||
       !independent_of_sample(blue[1], sample[3]) ||
       !independent_of_sample(prep[4], sample[3]) ||
       !independent_sample_pair(sample[3], sample[4]))
      return;

   /* Check that the renamed values have no unseen consumer outside the
    * three additions, including coordinate expressions reused by later SMPs.
    */
   uint64_t discarded = group_temp_mask(coord + 1, 1) |
                        group_temp_mask(coord + 3, 2) |
                        group_temp_mask(&destinations[3], 1) |
                        group_temp_mask(result[3], 3) |
                        group_temp_mask(sum[0], 3) |
                        group_temp_mask(initial, 3);
   discarded &= ~group_temp_mask(sum[2], 3);
   if (!sample_dead_temps(pco_next_instr(blue[2]), discarded) ||
       !sample_dead_temps(pco_next_instr(sample[1]), group_temp_mask(coord + 1, 1)) ||
       (group_temp_mask(coord_dests[4], 2) &
        (group_temp_mask(sum[1], 3) | group_temp_mask(sum[2], 3) |
         group_temp_mask(&destinations[3], 1))))
      return;

   pco_ref relocated[3];
   for (unsigned lane = 0; lane < 3; ++lane) {
      relocated[lane] = result[3][lane];
      relocated[lane].val = new_base[3] + lane;
   }
   rgb_sample_sum(pair[1], blue[1], result[2], sum[0], result[2], initial, true);
   rgb_sample_sum(pair[2], blue[2], result[3], sum[1], relocated, sum[1], true);
   pair[0]->dest[0].val = initial[0].val;
   pair[0]->dest[1].val = initial[1].val;
   blue[0]->dest[0].val = initial[2].val;
   for (unsigned n = 1; n < ARRAY_SIZE(sample); ++n) {
      sample[n]->src[2] = sources[n][2];
      sample[n]->dest[0] = destinations[n];
      for (unsigned d = 0; d < 2; ++d)
         prep[n]->dest[d] = coord_dests[n][d];
   }
   sample[1]->src[0] = sample[0]->src[0];
   sample[2]->src[0] = sample[3]->src[0];
   for (unsigned n = 0; n < 4; ++n)
      pco_instr_set_schedswap(sample[n], PCO_SCHEDSWAP_SWAP);
   list_del(&prep[3]->link);
   list_add(&prep[3]->link, wait->link.prev);
   list_del(&sample[3]->link);
   list_add(&sample[3]->link, wait->link.prev);
   list_del(&wait->link);
   list_add(&wait->link, &blue[0]->link);
   pco_instr_delete(wait_fourth);
}

static bool try_share_sample_wait(pco_instr *wait, pco_instr *first)
{
   if (!free_counter_sample(first) || !is_sample_schedswap_mode(first) ||
       pco_ref_get_imm(first->src[5]) != 3)
      return false;

   pco_instr *second = NULL, *first_use = NULL;
   pco_instr *instr = wait;
   for (unsigned steps = 0; steps < 16; ++steps) {
      instr = pco_next_instr(instr);
      if (!instr || instr->parent_block != wait->parent_block)
         return false;
      if (is_matching_sample_wait(instr, first)) {
         if (!second)
            return false;
         if (first_use) {
            list_del(&instr->link);
            list_add(&instr->link, first_use->link.prev);
         }
         pco_instr_delete(wait);
         return true;
      }
      if (instr->op == PCO_OP_WDF)
         continue;

      if (instr->op == PCO_OP_SMP) {
         if (!has_known_reuse_spans(instr) ||
             pco_instr_get_schedswap(instr) != PCO_SCHEDSWAP_NONE)
            return false;
         if (pco_refs_are_equal(instr->src[0], first->src[0], false)) {
            if (second || !free_counter_sample(instr) ||
                !is_sample_schedswap_mode(instr) ||
                pco_ref_get_imm(instr->src[5]) != 3 ||
                !independent_sample_pair(first, instr))
               return false;
            second = instr;
         }
      } else if (!is_sample_schedswap_prep(instr)) {
         return false;
      }

      if (!independent_of_sample(instr, first)) {
         if (!second)
            return false;
         if (!first_use)
            first_use = instr;
      }
   }
   return false;
}

static void share_sample_wait(pco_block *block)
{
   pco_shader *shader = block->parent_func->parent_shader;
   if (pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return;

   pco_instr *pending[_PCO_DRC_COUNT] = {0};
   pco_foreach_instr_in_block (instr, block) {
      if (instr->op != PCO_OP_SMP && instr->op != PCO_OP_WDF)
         continue;
      enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
      if (instr->op == PCO_OP_SMP) {
         pending[drc] = instr;
      } else {
         /* Keep the overlap window of an explicitly hinted request. */
         pco_instr *other = pending[drc ^ 1];
         if (pending[drc] &&
             (!other || pco_instr_get_schedswap(other) == PCO_SCHEDSWAP_NONE) &&
             try_share_sample_wait(instr, pending[drc]))
            return;
         pending[drc] = NULL;
      }
   }
}

/* Independent requests with adjacent waits can share a completion counter. */
static void merge_adjacent_sample_waits(pco_block *block)
{
   const pco_shader *shader = block->parent_func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT ||
       !(shader->data.fs.native_iterated_sampling ||
         shader->data.fs.allow_iterated_sampling) ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return;

   unsigned requests = 0;
   pco_foreach_instr_in_block (instr, block)
      requests += instr->op == PCO_OP_SMP;
   if (requests < 8)
      return;

   unsigned pending = 0;
   pco_foreach_instr_in_block (first, block) {
      if (!first->num_srcs || !pco_ref_is_drc(first->src[0]))
         continue;

      unsigned bit = BITFIELD_BIT(pco_ref_get_drc(first->src[0]));
      if (first->op == PCO_OP_WDF ||
          ((first->op == PCO_OP_DITR || first->op == PCO_OP_DITRP ||
            first->op == PCO_OP_ITRSMP) && pco_instr_get_sched(first) == PCO_SCHED_WDF)) {
         pending &= ~bit;
         continue;
      }

      bool drained = !pending;
      pending |= bit;
      if (!drained || !free_counter_sample(first) || !is_sample_schedswap_mode(first))
         continue;

      pco_instr *second = pco_next_instr(first);
      while (second && second->parent_block == block &&
             is_sample_schedswap_prep(second) && independent_of_sample(second, first))
         second = pco_next_instr(second);
      if (!second || second->parent_block != block || second->op != PCO_OP_SMP ||
          !has_known_reuse_spans(second) || !is_sample_schedswap_mode(second) ||
          !pco_instr_has_default_exec(second) || pco_instr_get_atom(second) ||
          pco_instr_get_olchk(second) || pco_instr_get_end(second) ||
          pco_refs_are_equal(first->src[0], second->src[0], false) ||
          !independent_sample_pair(first, second))
         continue;

      pco_instr *first_wait = pco_next_instr(second);
      if (!is_matching_sample_wait(first_wait, first))
         continue;
      pco_instr *second_wait = pco_next_instr(first_wait);
      if (!is_matching_sample_wait(second_wait, second))
         continue;

      second->src[0] = second_wait->src[0] = first->src[0];
      pco_instr_set_schedswap(second, PCO_SCHEDSWAP_NONE);
      pco_instr_delete(first_wait);
   }
}

/* Preserve both original waits. Only the second issue of a drained-to-drained
 * sample pair gets the hint, after all other physical rewrites are complete.
 */
static void set_paired_sample_schedswap(pco_block *block)
{
   const pco_instr *pending[2] = {0};
   pco_foreach_instr_in_block (instr, block) {
      if (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP) {
         if (pending[0] || pending[1] || !has_known_reuse_spans(instr) ||
             instr->src[0].val > PCO_DRC_1 || pco_ref_has_mods_set(instr->src[0]) ||
             !pco_instr_has_default_exec(instr) ||
             pco_instr_get_sched(instr) != PCO_SCHED_WDF)
            return;
         continue;
      }
      if (instr->op != PCO_OP_SMP && instr->op != PCO_OP_WDF) {
         if (!is_sample_schedswap_prep(instr) ||
             (pending[0] && !independent_of_sample(instr, pending[0])) ||
             (pending[1] && !independent_of_sample(instr, pending[1])))
            return;
         continue;
      }
      if (!has_known_reuse_spans(instr) || instr->src[0].val > PCO_DRC_1 ||
          pco_ref_has_mods_set(instr->src[0]))
         return;

      enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
      if (instr->op == PCO_OP_WDF) {
         if (!pending[drc])
            return;
         pending[drc] = NULL;
         continue;
      }
      if (pending[drc] || !pco_instr_has_default_exec(instr) ||
          pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
          pco_instr_get_end(instr) ||
          pco_instr_get_schedswap(instr) != PCO_SCHEDSWAP_NONE)
         return;

      enum pco_drc other = drc == PCO_DRC_0 ? PCO_DRC_1 : PCO_DRC_0;
      const pco_instr *first = pending[other];
      if (first) {
         pco_instr *first_wait = pco_next_instr(instr);
         pco_instr *second_wait = pco_next_instr(first_wait);
         pco_instr *after_waits = pco_next_instr(second_wait);
         if (!is_matching_sample_wait(first_wait, first) ||
             !is_matching_sample_wait(second_wait, instr) ||
             (after_waits && after_waits->parent_block == block &&
              after_waits->op == PCO_OP_WDF))
            return;

         if (is_sample_schedswap_mode(first) &&
             is_sample_schedswap_mode(instr) && independent_sample_pair(first, instr))
            pco_instr_set_schedswap(instr, PCO_SCHEDSWAP_SWAP);
      }
      pending[drc] = instr;
   }
}


/**
 * \brief Groups PCO instructions into instruction groups.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
static bool can_bypass_copy_refs(const pco_ref dest[2], const pco_ref src[2])
{
   for (unsigned i = 0; i < 2; ++i) {
      if (!output_sat_temp(dest[i], 1) || !select_value_ref(src[i]) ||
          !ref_src_map_valid(src[i], i ? PCO_IO_S2 : PCO_IO_S0, NULL) ||
          pco_map_reg_index_bits(src[i]) > 11 || pco_map_reg_index_bits(dest[i]) > 11)
         return false;
   }
   return !pco_refs_are_overlapping_regs(dest[0], dest[1]) &&
          !pco_refs_are_overlapping_regs(dest[0], src[1]) &&
          !pco_refs_are_overlapping_regs(dest[1], src[0]);
}

static bool can_bypass_copy_pair(const pco_instr *instr)
{
   if (instr->op != PCO_OP_MBYP2 || instr->num_dests != 2 ||
       instr->num_srcs != 2)
      return false;
   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if (pco_instr_mod_is_set(instr, mod))
         return false;
   }
   return can_bypass_copy_refs(instr->dest, instr->src);
}

/* Both halves of the existing output pack may be staged by independent raw
 * copies. Issue the copies together with the same writeback and lane order. */
static void pair_output_copies(pco_block *block)
{
   pco_foreach_instr_in_block (pack, block) {
      if (!output_sat_pack(pack))
         continue;
      pco_instr *second = pco_prev_instr(pack);
      /* Another packed color word may be emitted first. The paired
       * copies stay in place ahead of both output writes. */
      if (second && second->parent_block == block && output_sat_pack(second))
         second = pco_prev_instr(second);
      pco_instr *first = pco_prev_instr(second);
      if (!first || first->parent_block != block ||
          first->op != PCO_OP_MBYP || second->op != PCO_OP_MBYP ||
          !output_sat_default_mods(first, false, false) ||
          !output_sat_default_mods(second, false, false))
         continue;

      pco_ref dest[2] = { first->dest[0], second->dest[0] };
      pco_ref src[2] = { first->src[0], second->src[0] };
      if (!can_bypass_copy_refs(dest, src) ||
          !pco_refs_are_overlapping_regs(dest[0], pack->src[0]) ||
          !pco_refs_are_overlapping_regs(dest[1], pack->src[0]))
         continue;

      pco_builder b = pco_builder_create(block->parent_func, pco_cursor_before_instr(first));
      pco_mbyp2(&b, dest[0], dest[1], src[0], src[1]);
      pco_instr_delete(first);
      pco_instr_delete(second);
   }
}

/* Keep a scalar arithmetic result inside its group when its sole use is an
 * F32 comparison followed by a zero-arm bit selection. Arithmetic is neither
 * reassociated nor contracted: the original operation executes in P0, the
 * other comparison input is bypassed in P1, and TST/PCK/MOVC execute in P2.
 * Only a small synchronous physical-register window may be crossed.
 */
static bool alu_zsel_compare(pco_instr *instr, bool zero_select)
{
   if (zero_select ? (instr->op != PCO_OP_BCMP_ZSEL_TRUE &&
                      instr->op != PCO_OP_BCMP_ZSEL_FALSE) :
                     instr->op != PCO_OP_BCMP)
      return false;
   if (instr->num_dests != 1 || instr->num_srcs != (zero_select ? 3 : 2) ||
       !output_sat_temp(instr->dest[0], 1) ||
       pco_instr_get_tst_type_main(instr) != PCO_TST_TYPE_MAIN_F32)
      return false;
   switch (pco_instr_get_tst_op_main(instr)) {
   case PCO_TST_OP_MAIN_EQUAL: case PCO_TST_OP_MAIN_NOTEQUAL:
   case PCO_TST_OP_MAIN_LESS: case PCO_TST_OP_MAIN_LEQUAL:
   case PCO_TST_OP_MAIN_GREATER: case PCO_TST_OP_MAIN_GEQUAL:
      break;
   default: return false;
   }
   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if (mod != PCO_OP_MOD_TST_OP_MAIN && mod != PCO_OP_MOD_TST_TYPE_MAIN &&
          pco_instr_mod_is_set(instr, mod))
         return false;
   }
   pco_foreach_instr_src (src, instr) {
      if (!select_value_ref(*src) || pco_ref_is_idx_reg(*src))
         return false;
   }
   return true;
}

static bool alu_zsel_crossable(pco_instr *instr)
{
   if (is_pairable_scalar_alu(instr, 0))
      return output_sat_default_mods(instr, false, false);
   if (is_plain_bcsel(instr) || alu_zsel_compare(instr, false) ||
       alu_zsel_compare(instr, true))
      return true;
   return instr->op == PCO_OP_MBYP && instr->num_dests == 1 &&
          instr->num_srcs == 1 && output_sat_temp(instr->dest[0], 1) &&
          select_value_ref(instr->src[0]) &&
          output_sat_default_mods(instr, false, false);
}

static enum pco_tst_op_main alu_zsel_swap(enum pco_tst_op_main op)
{
   /* Operand exchange, not predicate complement: unordered/NaN stays
    * unordered, and the chosen zero arm does not change.
    */
   switch (op) {
   case PCO_TST_OP_MAIN_LESS: return PCO_TST_OP_MAIN_GREATER;
   case PCO_TST_OP_MAIN_LEQUAL: return PCO_TST_OP_MAIN_GEQUAL;
   case PCO_TST_OP_MAIN_GREATER: return PCO_TST_OP_MAIN_LESS;
   case PCO_TST_OP_MAIN_GEQUAL: return PCO_TST_OP_MAIN_LEQUAL;
   case PCO_TST_OP_MAIN_EQUAL: case PCO_TST_OP_MAIN_NOTEQUAL: return op;
   default: UNREACHABLE("unsupported comparison");
   }
}

static pco_instr *try_pack_alu_zsel(pco_instr *alu)
{
   if (!is_pairable_scalar_alu(alu, 0) ||
       !output_sat_default_mods(alu, false, false) ||
       !output_sat_temp(alu->dest[0], 1) ||
       pco_map_reg_index_bits(alu->dest[0]) > 11)
      return NULL;
   for (unsigned s = 0; s < alu->num_srcs; ++s) {
      if (pco_ref_is_idx_reg(alu->src[s]) ||
          pco_map_reg_index_bits(alu->src[s]) > (s == 1 ? 8 : 11))
         return NULL;
   }
   pco_instr *select = pco_next_instr(alu);
   for (unsigned gap = 0; select && select->parent_block == alu->parent_block;
        ++gap, select = pco_next_instr(select)) {
      if (alu_zsel_compare(select, true)) {
         pco_ref raw = alu->dest[0];
         bool left = pco_refs_are_equal(select->src[0], raw, true);
         bool right = pco_refs_are_equal(select->src[1], raw, true);
         if (left != right) {
            pco_ref other = select->src[left ? 1 : 0];
            if (overlaps_temp(select->src[2], raw) ||
                !ref_src_map_valid(other, PCO_IO_S3, NULL) ||
                !ref_src_map_valid(select->src[2], PCO_IO_S4, NULL) ||
                pco_map_reg_index_bits(other) > 11 ||
                pco_map_reg_index_bits(select->src[2]) > 8 ||
                pco_map_reg_index_bits(select->dest[0]) > 11 ||
                !select_raw_result_dead(select, raw))
               return NULL;
            unsigned n = alu->num_srcs;
            bool zero_true = select->op == PCO_OP_BCMP_ZSEL_TRUE;
            enum pco_tst_op_main cmp = pco_instr_get_tst_op_main(select);
            pco_instr *pair = pco_instr_create(alu->parent_func, 1, n + 2);
            switch (alu->op) {
            case PCO_OP_FADD:
               pair->op = zero_true ? PCO_OP_FADD_ZSEL_TRUE : PCO_OP_FADD_ZSEL_FALSE;
               break;
            case PCO_OP_FMUL:
               pair->op = zero_true ? PCO_OP_FMUL_ZSEL_TRUE : PCO_OP_FMUL_ZSEL_FALSE;
               break;
            case PCO_OP_FMAD:
               pair->op = zero_true ? PCO_OP_FMAD_ZSEL_TRUE : PCO_OP_FMAD_ZSEL_FALSE;
               break;
            default: UNREACHABLE("unpairable arithmetic");
            }
            pair->dest[0] = select->dest[0];
            for (unsigned s = 0; s < n; ++s)
               pair->src[s] = alu->src[s];
            pair->src[n] = other;
            pair->src[n + 1] = select->src[2];
            pco_instr_set_tst_op_main(pair, left ? cmp : alu_zsel_swap(cmp));
            pco_builder b = pco_builder_create(alu->parent_func,
                                              pco_cursor_before_instr(select));
            pco_builder_insert_instr(&b, pair);
            pco_instr_delete(alu);
            pco_instr_delete(select);
            return pair;
         }
         if (!left && !right &&
             (alu->op == PCO_OP_FADD || alu->op == PCO_OP_FMUL) &&
             pco_instr_get_tst_op_main(select) == PCO_TST_OP_MAIN_EQUAL &&
             pco_refs_are_equal(select->src[2], raw, true)) {
            bool s0_zero = pco_refs_are_equal(select->src[0], pco_zero, true) &&
                           !pco_ref_has_mods_set(select->src[0]);
            bool s1_zero = pco_refs_are_equal(select->src[1], pco_zero, true) &&
                           !pco_ref_has_mods_set(select->src[1]);
            if (s0_zero != s1_zero) {
               pco_ref cmp_x = s0_zero ? select->src[1] : select->src[0];
               if (!overlaps_temp(cmp_x, raw) &&
                   !pco_ref_has_mods_set(cmp_x) &&
                   ref_src_map_valid(cmp_x, PCO_IO_S2, NULL) &&
                   pco_map_reg_index_bits(cmp_x) <= 11 &&
                   pco_map_reg_index_bits(select->dest[0]) <= 11 &&
                   select_raw_result_dead(select, raw)) {
                  bool zero_true = select->op == PCO_OP_BCMP_ZSEL_TRUE;
                  pco_instr *pair = pco_instr_create(alu->parent_func, 1, 3);
                  if (alu->op == PCO_OP_FADD) {
                     pair->op = zero_true ? PCO_OP_FADD_ZSEL_VAL_TRUE
                                          : PCO_OP_FADD_ZSEL_VAL_FALSE;
                  } else {
                     pair->op = zero_true ? PCO_OP_FMUL_ZSEL_VAL_TRUE
                                          : PCO_OP_FMUL_ZSEL_VAL_FALSE;
                  }
                  pair->dest[0] = select->dest[0];
                  pair->src[0] = alu->src[0];
                  pair->src[1] = alu->src[1];
                  pair->src[2] = cmp_x;
                  pco_builder b = pco_builder_create(alu->parent_func,
                                                    pco_cursor_before_instr(select));
                  pco_builder_insert_instr(&b, pair);
                  pco_instr_delete(alu);
                  pco_instr_delete(select);
                  return pair;
               }
            }
         }
      }
      if (gap == 4 || !alu_zsel_crossable(select) ||
          !ready_issue_commutes(alu, select))
         break;
   }
   return NULL;
}

static void pack_alu_zero_selects(pco_block *block)
{
   pco_func *func = block->parent_func;
   if (!output_sat_fp_allowed(func->parent_shader) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->parent_shader->funcs))
      return;
   unsigned pending = 0;
   for (pco_instr *instr = pco_first_instr(block);
        instr && instr->parent_block == block;) {
      if (!pending) {
         pco_instr *pair = try_pack_alu_zsel(instr);
         if (pair) {
            instr = pco_next_instr(pair);
            continue;
         }
      }
      if (!output_sat_prefix_step(instr, &pending))
         break;
      instr = pco_next_instr(instr);
   }
}

/* A MIN/MAX may move only across known synchronous scalar operations.
 * All refs are direct and their complete physical spans are checked below.
 * SFUs, memory, asynchronous requests/waits and control remain barriers.
 */
static bool alu_minmax_plain(const pco_instr *instr)
{
   if ((instr->op != PCO_OP_MIN && instr->op != PCO_OP_MAX) ||
       instr->num_srcs != 2 || instr->num_dests != 1 ||
       !output_sat_temp(instr->dest[0], 1) ||
       pco_map_reg_index_bits(instr->dest[0]) > 11 ||
       pco_instr_get_tst_type_main(instr) != PCO_TST_TYPE_MAIN_F32 ||
       !output_sat_default_mods(instr, false, false))
      return false;
   pco_foreach_instr_src (src, instr) {
      if (!select_value_ref(*src) || pco_ref_is_idx_reg(*src))
         return false;
   }
   return true;
}

static bool alu_minmax_crossable(pco_instr *instr)
{
   if (pco_op_info[instr->op].has_target_cf_node ||
       !list_is_empty(&instr->phi_srcs))
      return false;
   if (is_pairable_scalar_alu(instr, 0))
      return output_sat_default_mods(instr, false, false);
   if (output_sat_pair(instr) || alu_minmax_plain(instr))
      return true;
   return (instr->op == PCO_OP_MBYP || instr->op == PCO_OP_FRCP ||
           instr->op == PCO_OP_FRSQ || instr->op == PCO_OP_FLOG ||
           instr->op == PCO_OP_FEXP) && instr->num_dests == 1 &&
          instr->num_srcs == 1 && output_sat_temp(instr->dest[0], 1) &&
          select_value_ref(instr->src[0]) &&
          !pco_ref_is_idx_reg(instr->src[0]) &&
          output_sat_default_mods(instr, false, false);
}

/* Hoist a MIN/MAX consumer to its arithmetic producer; never move the
 * producer, whose operands may be overwritten by the intervening code.
 * Retain both original writes when they address different registers.
 * The adjacent case uses exactly the existing FT0/FT1/TST/MOVC mapping.
 */
static pco_instr *try_pack_alu_minmax(pco_instr *alu)
{
   if (!is_pairable_scalar_alu(alu, 0) ||
       !output_sat_default_mods(alu, false, false) ||
       !output_sat_temp(alu->dest[0], 1) ||
       pco_map_reg_index_bits(alu->dest[0]) > 11)
      return NULL;
   for (unsigned s = 0; s < alu->num_srcs; ++s) {
      if (pco_ref_is_idx_reg(alu->src[s]) ||
          pco_map_reg_index_bits(alu->src[s]) > (s == 1 ? 8 : 11))
         return NULL;
   }
   pco_ref raw = alu->dest[0];
   pco_instr *select = pco_next_instr(alu);
   bool left = false, right = false;
   /* Bound search cost without using shader identities or input values. */
   for (unsigned gap = 0; ; ++gap, select = pco_next_instr(select)) {
      if (!select || select->parent_block != alu->parent_block)
         return NULL;
      if (alu_minmax_plain(select)) {
         left = pco_refs_are_equal(select->src[0], raw, true);
         right = pco_refs_are_equal(select->src[1], raw, true);
         if (left != right)
            break;
      }
      if (gap == 8 || !alu_minmax_crossable(select))
         return NULL;
   }
   /* Hoisting the consumer must preserve every RAW/WAR/WAW relation. This
    * also proves that its raw input is still the original producer value,
    * its other input was already available, and no old destination use is
    * clobbered. The producer and every crossed instruction stay in order.
    */
   for (pco_instr *cross = pco_next_instr(alu); cross != select;
        cross = pco_next_instr(cross)) {
      if (!ready_issue_commutes(select, cross))
         return NULL;
   }
   pco_ref other = select->src[left ? 1 : 0];
   if (!ref_src_map_valid(other, PCO_IO_S3, NULL) ||
       pco_map_reg_index_bits(other) > 11)
      return NULL;
   /* Canonicalize max(+0.0, x) to LEFT/GREATER (x > +0.0 ? x : +0.0) when
    * output_sat_fp_allowed holds (pack_alu_minmax guard). This returns +0.0
    * on -0.0 and NaN (matching IEEE fmax(NaN, +0.0)) and lets downstream
    * clamp/lighting/power pairing passes match both argument orders.
    */
   if (select->op == PCO_OP_MAX && right &&
       pco_refs_are_equal(other, pco_zero, true))
      right = false;
   bool keep = !pco_refs_are_equal(select->dest[0], raw, true);
   unsigned n = alu->num_srcs;
   pco_instr *pair = pco_instr_create(alu->parent_func, keep ? 2 : 1, n + 1);
   switch (alu->op) {
   case PCO_OP_FADD:
      pair->op = right ? (keep ? PCO_OP_FADD_MINMAX_RIGHT_KEEP : PCO_OP_FADD_MINMAX_RIGHT)
                       : (keep ? PCO_OP_FADD_MINMAX_LEFT_KEEP : PCO_OP_FADD_MINMAX_LEFT);
      break;
   case PCO_OP_FMUL:
      pair->op = right ? (keep ? PCO_OP_FMUL_MINMAX_RIGHT_KEEP : PCO_OP_FMUL_MINMAX_RIGHT)
                       : (keep ? PCO_OP_FMUL_MINMAX_LEFT_KEEP : PCO_OP_FMUL_MINMAX_LEFT);
      break;
   case PCO_OP_FMAD:
      pair->op = right ? (keep ? PCO_OP_FMAD_MINMAX_RIGHT_KEEP : PCO_OP_FMAD_MINMAX_RIGHT)
                       : (keep ? PCO_OP_FMAD_MINMAX_LEFT_KEEP : PCO_OP_FMAD_MINMAX_LEFT);
      break;
   default: UNREACHABLE("unpairable arithmetic");
   }
   pair->dest[0] = select->dest[0];
   if (keep)
      pair->dest[1] = raw;
   for (unsigned s = 0; s < n; ++s)
      pair->src[s] = alu->src[s];
   pair->src[n] = other;
   enum pco_tst_op_main cmp = select->op == PCO_OP_MIN ?
      PCO_TST_OP_MAIN_LESS : PCO_TST_OP_MAIN_GREATER;
   /* Exchanging operands keeps unordered false and preserves which operand
    * is returned on ties; complementing the predicate would not do so.
    */
   pco_instr_set_tst_op_main(pair, right ? alu_zsel_swap(cmp) : cmp);
   pco_builder b = pco_builder_create(alu->parent_func,
                                     pco_cursor_before_instr(alu));
   pco_builder_insert_instr(&b, pair);
   pco_instr_delete(alu);
   pco_instr_delete(select);
   return pair;
}

static bool alu_minmax_prefix_step(pco_instr *instr, unsigned *pending)
{
   /* The preceding zero-select pass produces only synchronous direct scalar
    * operations; their source, destination and header checks already passed.
    */
   switch (instr->op) {
   case PCO_OP_FADD_ZSEL_TRUE: case PCO_OP_FADD_ZSEL_FALSE:
   case PCO_OP_FMUL_ZSEL_TRUE: case PCO_OP_FMUL_ZSEL_FALSE:
   case PCO_OP_FMAD_ZSEL_TRUE: case PCO_OP_FMAD_ZSEL_FALSE:
   case PCO_OP_FADD_ZSEL_VAL_TRUE: case PCO_OP_FADD_ZSEL_VAL_FALSE:
   case PCO_OP_FMUL_ZSEL_VAL_TRUE: case PCO_OP_FMUL_ZSEL_VAL_FALSE:
      return true;
   default: return output_sat_prefix_step(instr, pending);
   }
}

static void pack_alu_minmax(pco_block *block)
{
   pco_func *func = block->parent_func;
   if (!output_sat_fp_allowed(func->parent_shader) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->parent_shader->funcs))
      return;
   unsigned pending = 0;
   for (pco_instr *instr = pco_first_instr(block);
        instr && instr->parent_block == block;) {
      if (!pending) {
         pco_instr *pair = try_pack_alu_minmax(instr);
         if (pair) {
            instr = pco_next_instr(pair);
            continue;
         }
      }
      if (!alu_minmax_prefix_step(instr, &pending))
         break;
      instr = pco_next_instr(instr);
   }
}

static bool scalar_pair_window_step(pco_instr *instr)
{
   if (alu_zsel_crossable(instr) || output_sat_pair(instr))
      return true;
   if (is_pairable_scalar_alu(instr, 0) &&
       output_sat_default_mods(instr, true, false))
      return true;
   if ((instr->op == PCO_OP_FRCP || instr->op == PCO_OP_FRSQ ||
        instr->op == PCO_OP_FLOG || instr->op == PCO_OP_FEXP) &&
       instr->num_dests == 1 && instr->num_srcs == 1 &&
       output_sat_temp(instr->dest[0], 1) && select_value_ref(instr->src[0]) &&
       output_sat_default_mods(instr, false, false))
      return true;
   if ((instr->op == PCO_OP_SCMP && instr->num_dests == 1) ||
       ((instr->op == PCO_OP_SCMP_COMPLEMENTS || instr->op == PCO_OP_MINMAX) &&
        instr->num_dests == 2)) {
      if (instr->num_srcs != 2 || !output_sat_default_mods(instr, false, false))
         return false;
      pco_foreach_instr_dest (dest, instr)
         if (!output_sat_temp(*dest, 1))
            return false;
      pco_foreach_instr_src (src, instr)
         if (!select_value_ref(*src))
            return false;
      return true;
   }
   return false;
}

static bool mixed_pair_window_step(pco_instr *instr)
{
   /* These compound scalar selects were just validated and formed by
    * pack_alu_zero_selects, with explicit, synchronous scalar spans.
    */
   switch (instr->op) {
   case PCO_OP_FADD_ZSEL_TRUE: case PCO_OP_FADD_ZSEL_FALSE:
   case PCO_OP_FMUL_ZSEL_TRUE: case PCO_OP_FMUL_ZSEL_FALSE:
   case PCO_OP_FMAD_ZSEL_TRUE: case PCO_OP_FMAD_ZSEL_FALSE:
   case PCO_OP_FADD_ZSEL_VAL_TRUE: case PCO_OP_FADD_ZSEL_VAL_FALSE:
   case PCO_OP_FMUL_ZSEL_VAL_TRUE: case PCO_OP_FMUL_ZSEL_VAL_FALSE:
      return true;
   default:
      return scalar_pair_window_step(instr);
   }
}

/* Hoist one independent scalar into the anchor's instruction group. An
 * unmodified destination needs only the local physical dependency checks.
 * Renaming additionally requires a complete, synchronous register census.
 * Returns the next instruction to visit (or anchor itself if unchanged).
 */
static pco_instr *try_pair_across_scalar_window(pco_instr *anchor, bool mixed,
                                                bool can_rename,
                                                unsigned allocated)
{
   pco_block *block = anchor->parent_block;
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   unsigned temps = func->temps;
   if ((!is_pairable_scalar_alu(anchor, 0) && !is_pairable_scalar_alu(anchor, 1)) ||
       !output_sat_default_mods(anchor, true, false))
      return anchor;
   pco_instr *first_after = pco_next_instr(anchor);
   pco_instr *later = first_after;
   for (unsigned gap = 0; later && gap <= 8;
        ++gap, later = pco_next_instr(later)) {
      if (later->parent_block != block ||
          !(mixed ? mixed_pair_window_step(later) : scalar_pair_window_step(later)))
         break;
      bool indirect = false;
      pco_foreach_instr_src (src, later)
         indirect |= pco_ref_is_idx_reg(*src);
      pco_foreach_instr_dest (dest, later)
         indirect |= pco_ref_is_idx_reg(*dest);
      if (indirect)
         break;
      if ((later->op != anchor->op) != mixed)
         continue;

      pco_ref orig_dest = later->dest[0];
      pco_ref dest = orig_dest;
      pco_instr projected = *later;
      projected.dest = &dest;

      /* First try the original destination directly. */
      bool later_first = can_pair_any_scalar_alu(&projected, anchor);
      bool legal = later_first || can_pair_any_scalar_alu(anchor, &projected);
      for (pco_instr *cross = first_after; legal && cross != later;
           cross = pco_next_instr(cross))
         legal = ready_issue_commutes(&projected, cross);
      if (legal) {
         pco_instr *resume = (later == first_after) ? pco_next_instr(later) : first_after;
         list_del(&later->link);
         list_add(&later->link, anchor->link.prev);
         pair_scalar_alu(later_first ? later : anchor,
                         later_first ? anchor : later);
         return resume;
      }

      if (!can_rename || !pco_ref_is_temp(orig_dest) ||
          pco_ref_get_chans(orig_dest) != 1 || pco_ref_get_bits(orig_dest) != 32)
         continue;

      /* If any intervening instruction writes a source of later, no destination
       * rename can allow later to commute past cross. Collect cross's temp mask
       * for O(1) rejection of conflicting candidates. */
      bool src_blocked = false;
      uint64_t cross_rw = 0;
      for (pco_instr *cross = first_after; cross != later; cross = pco_next_instr(cross)) {
         pco_foreach_instr_dest (cdest, cross) {
            if (!pco_ref_is_temp(*cdest))
               continue;
            unsigned c = pco_ref_get_chans(*cdest);
            if (cdest->val < 64)
               cross_rw |= BITFIELD64_RANGE(cdest->val, MIN2(c, 64u - cdest->val));
            pco_foreach_instr_src (lsrc, later) {
               if (overlaps_temp(*cdest, *lsrc)) {
                  src_blocked = true;
                  break;
               }
            }
            if (src_blocked)
               break;
         }
         if (src_blocked)
            break;
         pco_foreach_instr_src (csrc, cross) {
            if (!pco_ref_is_temp(*csrc))
               continue;
            unsigned c = pco_ref_get_chans(*csrc);
            if (csrc->val < 64)
               cross_rw |= BITFIELD64_RANGE(csrc->val, MIN2(c, 64u - csrc->val));
         }
      }
      if (src_blocked)
         continue;

      /* Single forward pass to compute the exact bitmask of dead scalar temp
       * registers (< 64) that can replace orig_dest without hazard. */
      uint64_t alloc_mask = allocated >= 64 ? ~UINT64_C(0) : BITFIELD64_MASK(allocated);
      uint64_t repl_blocked = cross_rw;
      if (orig_dest.val < 64)
         repl_blocked |= BITFIELD64_BIT(orig_dest.val);
      bool orig_used = false;
      bool orig_ok = true;
      bool orig_live = true;
      uint64_t written = 0;
      for (pco_instr *scan = pco_next_instr(later);
           scan && scan->parent_block == block;
           scan = pco_next_instr(scan)) {
         pco_foreach_instr_src (psrc, scan) {
            if (pco_ref_is_temp(*psrc) && psrc->val < 64) {
               unsigned c = pco_ref_get_chans(*psrc);
               uint64_t m = BITFIELD64_RANGE(psrc->val, MIN2(c, 64u - psrc->val));
               repl_blocked |= m & ~written;
            }
            if (!orig_live || !overlaps_temp(*psrc, orig_dest))
               continue;
            if (pco_ref_get_chans(*psrc) != 1 || pco_ref_get_bits(*psrc) != 32) {
               orig_ok = false;
               break;
            }
            orig_used = true;
            /* Any register already written before this use of orig_dest cannot be reused. */
            repl_blocked |= written;
         }
         if (!orig_ok)
            break;
         pco_foreach_instr_dest (pdest, scan) {
            if (overlaps_temp(*pdest, orig_dest))
               orig_live = false;
            if (pco_ref_is_temp(*pdest) && pdest->val < 64) {
               unsigned c = pco_ref_get_chans(*pdest);
               written |= BITFIELD64_RANGE(pdest->val, MIN2(c, 64u - pdest->val));
            }
         }
         if (!orig_live && ((repl_blocked | written) & alloc_mask) == alloc_mask)
            break;
      }
      if (!orig_ok || !orig_used)
         continue;

      /* Try dead scalar temps < temps, then spare regs up to allocated. */
      for (unsigned cand = 0; cand < allocated; ++cand) {
         if (cand == orig_dest.val)
            continue;
         if (cand < 64 && (repl_blocked & BITFIELD64_BIT(cand)))
            continue;
         dest = orig_dest;
         dest.val = cand;
         if (pco_map_reg_index_bits(dest) > 11)
            continue;
         later_first = can_pair_any_scalar_alu(&projected, anchor);
         legal = later_first || can_pair_any_scalar_alu(anchor, &projected);
         for (pco_instr *cross = first_after; legal && cross != later;
              cross = pco_next_instr(cross))
            legal = ready_issue_commutes(&projected, cross);
         if (legal &&
             (cand < 64 ? reuse_preserves_pairing(later, dest, mixed) :
                          can_reuse_scalar_temp_pairs(later, dest, true, mixed))) {
            pco_instr *resume = (later == first_after) ? pco_next_instr(later) : first_after;
            reuse_scalar_temp(later, dest);
            if (dest.val + 1 > temps)
               func->temps = shader->data.common.temps = dest.val + 1;
            list_del(&later->link);
            list_add(&later->link, anchor->link.prev);
            pair_scalar_alu(later_first ? later : anchor,
                            later_first ? anchor : later);
            return resume;
         }
      }
   }
   return anchor;
}

/* These compound operations are constructed by the preceding arithmetic
 * passes. They have no async requests and do not alter the pending counters.
 */
static bool scalar_window_prefix_step(pco_instr *instr, unsigned *pending)
{
   switch (instr->op) {
   case PCO_OP_ITRSMP:
      if (!has_known_reuse_spans(instr) || !pco_instr_has_default_exec(instr) ||
          instr->src[0].val >= _PCO_DRC_COUNT)
         return false;
      /* has_known_reuse_spans requires the synchronous SCHED_WDF form. */
      *pending &= ~(1U << instr->src[0].val);
      return true;
   case PCO_OP_MOVI32:
   case PCO_OP_FADD_MINMAX_LEFT: case PCO_OP_FADD_MINMAX_RIGHT:
   case PCO_OP_FMUL_MINMAX_LEFT: case PCO_OP_FMUL_MINMAX_RIGHT:
   case PCO_OP_FMAD_MINMAX_LEFT: case PCO_OP_FMAD_MINMAX_RIGHT:
   case PCO_OP_FADD_MINMAX_LEFT_KEEP: case PCO_OP_FADD_MINMAX_RIGHT_KEEP:
   case PCO_OP_FMUL_MINMAX_LEFT_KEEP: case PCO_OP_FMUL_MINMAX_RIGHT_KEEP:
   case PCO_OP_FMAD_MINMAX_LEFT_KEEP: case PCO_OP_FMAD_MINMAX_RIGHT_KEEP:
      return true;
   default:
      return alu_minmax_prefix_step(instr, pending);
   }
}

static void pair_across_scalar_window(pco_block *block, bool mixed,
                                      bool can_rename)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       (can_rename && !list_is_singular(&func->body)) ||
       !list_is_singular(&shader->funcs) ||
       !shader->nir || shader->nir->info.float_controls_execution_mode ||
       shader->data.common.spilled_temps || func->temps != shader->data.common.temps)
      return;

   /* Direct pairs use the same phase encoding as adjacent independent ALU.
    * They do not fuse, reassociate, change an input modifier or rename an
    * output. Independent precise expressions keep each rounding point.
    */
   can_rename &= output_sat_fp_allowed(shader);
   unsigned allocated = can_rename ?
      MIN2(ALIGN_POT(func->temps, ROGUE_USRM_GRANULARITY_IN_REGISTERS),
           rogue_get_temps(shader->ctx->dev_info)) : func->temps;
   unsigned pending = 0;
   for (pco_instr *anchor = pco_first_instr(block);
        anchor && anchor->parent_block == block;) {
      if (can_rename)
         scalar_pair_update_drc(anchor, &pending);
      else if (!scalar_window_prefix_step(anchor, &pending))
         break;
      pco_instr *next = pco_next_instr(anchor);
      if (!pending) {
         pco_instr *resume = try_pair_across_scalar_window(anchor, mixed, can_rename, allocated);
         if (resume != anchor) {
            anchor = resume;
            continue;
         }
      }
      anchor = next;
   }
}

/* Replace a temporary multiply result by its Boolean test when the only
 * consumers are the comparison and then an in-place Boolean select.
 * Both arithmetic operations still issue together. The FMA keeps its
 * writeback and the F32 test observes the same multiply result in FT0.
 */
static void fold_dual_alu_compare(pco_block *block)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (!output_sat_fp_allowed(shader))
      return;
   const pco_common_data *common = &shader->data.common;

   pco_foreach_instr_in_block (pair, block) {
      if (pair->op != PCO_OP_FMAD_FMUL_PAIR || !output_sat_pair(pair) ||
          pco_instr_get_sat(pair))
         continue;
      pco_ref raw = pair->dest[1];
      pco_instr *cmp = pco_next_instr(pair);
      unsigned gap = 0;
      for (; cmp && cmp->parent_block == block && gap <= 8;
           ++gap, cmp = pco_next_instr(cmp)) {
         if (!scalar_pair_window_step(cmp))
            break;
         bool accesses_raw = output_sat_reads(cmp, raw);
         pco_foreach_instr_dest (dest, cmp)
            accesses_raw |= overlaps_temp(*dest, raw);
         if (accesses_raw)
            break;
      }
      if (gap > 8 || !cmp || cmp->parent_block != block || !alu_zsel_compare(cmp, false))
         continue;

      bool left = pco_refs_are_equal(cmp->src[0], raw, true);
      if (left == pco_refs_are_equal(cmp->src[1], raw, true))
         continue;
      pco_ref threshold = cmp->src[left ? 1 : 0];
      if (pco_ref_get_reg_class(threshold) != PCO_REG_CLASS_SHARED ||
          threshold.val < common->fs_literals.start)
         continue;
      unsigned literal = threshold.val - common->fs_literals.start;
      if (literal >= common->fs_literals.count)
         continue;
      uint32_t exp = common->fs_literal_values[literal] & 0x7f800000;
      if (!exp || exp == 0x7f800000)
         continue;

      pco_instr *select = pco_next_instr(cmp);
      pco_ref flag = cmp->dest[0];
      if (!is_plain_bcsel(select) || select->parent_block != block ||
          !pco_refs_are_equal(select->src[0], flag, true) ||
          !pco_refs_are_equal(select->dest[0], flag, true) ||
          overlaps_temp(select->src[1], flag) || overlaps_temp(select->src[2], flag) ||
          !can_reuse_scalar_temp(cmp, raw, true))
         continue;

      /* The multiply moves to P0, leaving S2 free for the threshold.
       * P1 takes the three original FMA operands in their original order.
       */
      pco_ref src[] = { pair->src[3], pair->src[4], pair->src[0],
                        pair->src[1], pair->src[2], threshold };
      const enum pco_io io[] = { PCO_IO_S0, PCO_IO_S1, PCO_IO_S3,
                                 PCO_IO_S4, PCO_IO_S5, PCO_IO_S2 };
      bool encodable = true;
      for (unsigned s = 0; s < ARRAY_SIZE(src); ++s)
         encodable &= select_value_ref(src[s]) &&
                      ref_src_map_valid(src[s], io[s], NULL) &&
                      pco_map_reg_index_bits(src[s]) <=
                         (io[s] == PCO_IO_S1 || io[s] >= PCO_IO_S4 ? 8 : 11);
      if (!encodable)
         continue;

      enum pco_tst_op_main op = pco_instr_get_tst_op_main(cmp);
      pco_instr *folded = pco_instr_create(func, 2, ARRAY_SIZE(src));
      folded->op = PCO_OP_FMUL_FMAD_TEST_PAIR;
      folded->dest[0] = pair->dest[0];
      folded->dest[1] = raw;
      for (unsigned s = 0; s < ARRAY_SIZE(src); ++s)
         folded->src[s] = src[s];
      pco_instr_set_tst_op_main(folded, left ? op : alu_zsel_swap(op));
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(pair));
      pco_builder_insert_instr(&b, folded);
      reuse_scalar_temp(cmp, raw);
      pco_instr_delete(cmp);
      pco_instr_delete(pair);
      return;
   }
}

/* In a straight-line shader with an unused P0, a comparison can predicate
 * the log/multiply/exp that feeds a masked threshold. If the comparison is
 * false, either arm of the final select returns the same +0 bits. The final
 * select overwrites the only temporary modified by the predicated chain.
 */
static void predicate_masked_sfu(pco_block *block)
{
   pco_func *func = block->parent_func;
   if (!output_sat_fp_allowed(func->parent_shader) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return;

   pco_foreach_instr_in_block (instr, block) {
      if (pco_op_info[instr->op].has_target_cf_node ||
          instr->op == PCO_OP_FLUSH_P0 ||
          (pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr)))
         return;
      pco_foreach_instr_src (src, instr)
         if (pco_ref_is_pred(*src))
            return;
      pco_foreach_instr_dest (dest, instr)
         if (pco_ref_is_pred(*dest))
            return;
   }

   unsigned pending = 0;
   pco_foreach_instr_in_block (log, block) {
      bool uses_drc = false;
      pco_foreach_instr_src (src, log)
         uses_drc |= pco_ref_is_drc(*src);
      if (uses_drc && !output_sat_prefix_step(log, &pending))
         return;
      if (pending || log->op != PCO_OP_FLOG ||
          !output_sat_default_mods(log, false, false) ||
          !output_sat_temp(log->dest[0], 1) ||
          !pco_refs_are_equal(log->dest[0], log->src[0], true))
         continue;

      pco_ref value = log->dest[0];
      pco_instr *mul = pco_next_instr(log);
      if (!mul || mul->op != PCO_OP_FMUL ||
          !output_sat_default_mods(mul, false, false) ||
          !pco_refs_are_equal(mul->dest[0], value, true) ||
          !select_value_ref(mul->src[0]) || !select_value_ref(mul->src[1]) ||
          (!pco_refs_are_equal(mul->src[0], value, true) &&
           !pco_refs_are_equal(mul->src[1], value, true)))
         continue;

      pco_instr *exp = pco_next_instr(mul);
      if (!exp || exp->op != PCO_OP_FEXP ||
          !output_sat_default_mods(exp, false, false) ||
          !pco_refs_are_equal(exp->dest[0], value, true) ||
          !pco_refs_are_equal(exp->src[0], value, true))
         continue;

      pco_instr *mask = pco_next_instr(exp);
      if (!mask || !alu_zsel_compare(mask, false) ||
          !ready_issue_commutes(mask, log) || !ready_issue_commutes(mask, mul) ||
          !ready_issue_commutes(mask, exp))
         continue;

      pco_instr *select = pco_next_instr(mask);
      if (!select ||
          (select->op != PCO_OP_FMUL_ZSEL_FALSE &&
           select->op != PCO_OP_FMUL_ZSEL_TRUE) ||
          !pco_refs_are_equal(select->dest[0], value, true) ||
          !pco_refs_are_equal(select->src[3], mask->dest[0], true) ||
          (!pco_refs_are_equal(select->src[0], value, true) &&
           !pco_refs_are_equal(select->src[1], value, true)))
         continue;

      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(log));
      pco_bcmp_p0(&b,
                  mask->dest[0],
                  pco_p0,
                  mask->src[0],
                  mask->src[1],
                  .tst_op_main = pco_instr_get_tst_op_main(mask),
                  .tst_type_main = pco_instr_get_tst_type_main(mask));
      pco_instr_delete(mask);
      pco_instr_set_exec_cnd(log, PCO_EXEC_CND_E1_Z1);
      pco_instr_set_exec_cnd(mul, PCO_EXEC_CND_E1_Z1);
      pco_instr_set_exec_cnd(exp, PCO_EXEC_CND_E1_Z1);
      return;
   }
}

static bool initial_pixel_ditrp(pco_instr *instr)
{
   if (!instr || instr->op != PCO_OP_DITRP ||
       !has_known_reuse_spans(instr) || !pco_instr_has_default_exec(instr) ||
       pco_instr_get_itr_mode(instr) != PCO_ITR_MODE_PIXEL ||
       pco_instr_get_sched(instr) != PCO_SCHED_WDF || pco_instr_get_sat(instr))
      return false;

   unsigned count = pco_ref_get_imm(instr->src[3]);
   return output_sat_temp(instr->dest[0], count) &&
          pco_ref_get_bits(instr->src[1]) == 32 &&
          !pco_ref_has_mods_set(instr->src[1]) &&
          pco_ref_get_chans(instr->src[1]) == 4 * count &&
          pco_ref_get_bits(instr->src[2]) == 32 &&
          !pco_ref_has_mods_set(instr->src[2]) &&
          pco_ref_get_chans(instr->src[2]) == 4;
}

/* Combine adjacent perspective interpolations at entry. At this point the
 * assigned coefficient and destination spans are known, and there is no
 * earlier operation whose result would require the first wait.
 */
static void merge_initial_pixel_ditrp(pco_block *block)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body))
      return;

   pco_instr *first = pco_first_instr(block);
   if (!initial_pixel_ditrp(first))
      return;
   pco_instr *second = pco_next_instr(first);
   if (!initial_pixel_ditrp(second) ||
       !pco_refs_are_equal(first->src[0], second->src[0], true) ||
       !pco_refs_are_equal(first->src[2], second->src[2], true))
      return;

   unsigned count = pco_ref_get_imm(first->src[3]);
   if (pco_ref_get_temp(second->dest[0]) !=
          pco_ref_get_temp(first->dest[0]) + count ||
       pco_ref_get_coeff(second->src[1]) !=
          pco_ref_get_coeff(first->src[1]) + 4 * count)
      return;

   count += pco_ref_get_imm(second->src[3]);
   first->dest[0] = pco_ref_chans(first->dest[0], count);
   first->src[1] = pco_ref_chans(first->src[1], 4 * count);
   first->src[3] = pco_ref_val16(count);
   pco_instr_delete(second);
}

/* Consecutive synchronous pixel iterators can share the same 1/W. Keep the
 * dependency local to one block, after instruction scheduling and merging.
 */
static void reuse_native_perspective(pco_block *block)
{
   const pco_shader *shader = block->parent_func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT || !shader->data.fs.allow_iterated_sampling ||
       shader->data.fs.rasterization_samples != 1)
      return;

   pco_instr *first = NULL;
   pco_foreach_instr_in_block (instr, block) {
      if (instr->op == PCO_OP_FENCE || instr->op == PCO_OP_WDF ||
          instr->op == PCO_OP_SMP || free_counter_pure(instr))
         continue;

      const bool pixel_iterator =
         (instr->op == PCO_OP_ITRSMP && pco_instr_get_persp(instr) != PCO_PERSP_NONE) ||
         (instr->op == PCO_OP_DITRP && pco_instr_get_itr_mode(instr) == PCO_ITR_MODE_PIXEL &&
          !pco_instr_get_f16(instr) && !pco_instr_get_sat(instr));
      if (!pixel_iterator || !pco_instr_has_default_exec(instr) ||
          pco_instr_get_sched(instr) != PCO_SCHED_WDF ||
          !pco_ref_is_reg(instr->src[2]) || pco_ref_has_mods_set(instr->src[2])) {
         first = NULL;
         continue;
      }

      if (!first || !pco_refs_are_equal(first->src[2], instr->src[2], true)) {
         first = instr;
         continue;
      }

      pco_instr_set_persp(first, PCO_PERSP_ITER_MUL_STORE);
      pco_instr_set_persp(instr, PCO_PERSP_MUL_STORED);
   }
}

/* Co-issue two copies across an independent add, keeping the sample order. */
static void pair_native_coordinate_copies(pco_block *block)
{
   for (pco_instr *first = pco_first_instr(block); first && first->parent_block == block;) {
      pco_instr *add = pco_next_instr(first);
      pco_instr *second = pco_next_instr(add);
      if (!second || second->parent_block != block)
         break;

      if (is_plain_alu_gap_copy(first) && is_plain_alu_gap_copy(second) &&
          pco_ref_is_temp(first->src[0]) && pco_ref_is_temp(second->src[0]) &&
          (add->op == PCO_OP_FADD || add->op == PCO_OP_FADD_PAIR) &&
          free_counter_pure(add) && ready_issue_commutes(add, second)) {
         pco_ref dest[] = { first->dest[0], second->dest[0] };
         pco_ref src[] = { first->src[0], second->src[0] };
         if (can_bypass_copy_refs(dest, src)) {
            pco_builder b = pco_builder_create(block->parent_func, pco_cursor_before_instr(first));
            pco_mbyp2(&b, dest[0], dest[1], src[0], src[1]);
            pco_instr_delete(first);
            pco_instr_delete(second);
         }
      }
      first = add;
   }
}

static bool iterated_prefix_alu(pco_instr *instr)
{
   if (free_counter_pure(instr))
      return true;
   if (instr->op != PCO_OP_FADD_MBYP || !output_sat_default_mods(instr, false, false))
      return false;
   pco_foreach_instr_dest (dest, instr)
      if (!output_sat_temp(*dest, 1))
         return false;
   pco_foreach_instr_src (src, instr)
      if (!pco_ref_is_reg(*src) || pco_ref_is_idx_reg(*src))
         return false;
   return true;
}

static void overlap_native_iterated_sample(pco_block *block)
{
   pco_shader *shader = block->parent_func->parent_shader;
   if (pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return;

   unsigned pending[_PCO_DRC_COUNT] = {0};
   pco_foreach_instr_in_block (iterated, block) {
      if (iterated->op == PCO_OP_WDF) {
         pending[pco_ref_get_drc(iterated->src[0])] = 0;
         continue;
      }
      if (iterated->op == PCO_OP_SMP ||
          (iterated->op == PCO_OP_ITRSMP &&
           pco_instr_get_sched(iterated) == PCO_SCHED_NONE)) {
         if (++pending[pco_ref_get_drc(iterated->src[0])] > 1)
            return;
         continue;
      }
      if (iterated->op != PCO_OP_ITRSMP || !has_known_reuse_spans(iterated) ||
          !pco_instr_has_default_exec(iterated) ||
          pco_instr_get_persp(iterated) != PCO_PERSP_MUL_STORED ||
          pending[pco_ref_get_drc(iterated->src[0])])
         continue;

      pco_ref counter = iterated->src[0];
      bool drained = false;
      pco_instr *i = pco_prev_instr(iterated);
      for (unsigned n = 0; i && i->parent_block == block && n < 16; ++n, i = pco_prev_instr(i)) {
         if (i->op == PCO_OP_WDF && has_known_reuse_spans(i)) {
            if (pco_refs_are_equal(i->src[0], counter, true)) {
               if (drained)
                  break;
               drained = true;
            }
            continue;
         }
         if (i->op == PCO_OP_SMP && has_known_reuse_spans(i) &&
             pco_instr_has_default_exec(i) && !pco_instr_get_olchk(i) &&
             !pco_instr_get_atom(i) && !pco_instr_get_end(i) &&
             independent_sample_pair(i, iterated)) {
            if (!pco_refs_are_equal(i->src[0], counter, true))
               continue;
            if (drained && free_counter_sample(i)) {
               pco_instr_set_sched(iterated, PCO_SCHED_NONE);
               list_del(&iterated->link);
               list_add(&iterated->link, i->link.prev);
               return;
            }
            break;
         }
         if (!free_counter_pure(i) || !independent_of_sample(i, iterated))
            break;
      }
   }
}

/* A native sample already protected by the final shared WDF can issue
 * before unrelated interpolation and arithmetic. Recompute its perspective
 * factor and keep the synchronous interpolators on the other DRC.
 */
static void hoist_native_iterated_sample(pco_block *block)
{
   pco_instr *first = pco_first_instr(block);
   pco_instr *alu = first;
   while (alu && alu->parent_block == block && alu->op == PCO_OP_DITRP)
      alu = pco_next_instr(alu);
   if (alu == first)
      return;

   pco_instr *iterated = alu;
   for (unsigned gap = 0; gap < 4 && iterated && iterated->parent_block == block &&
                          iterated_prefix_alu(iterated); gap++)
      iterated = pco_next_instr(iterated);
   if (!iterated || iterated->parent_block != block || iterated->op != PCO_OP_ITRSMP ||
       pco_instr_get_sched(iterated) != PCO_SCHED_NONE ||
       pco_instr_get_persp(iterated) != PCO_PERSP_MUL_STORED ||
       pco_ref_get_drc(iterated->src[0]) != PCO_DRC_0)
      return;

   for (pco_instr *i = first; i != alu; i = pco_next_instr(i)) {
      if (!pco_instr_has_default_exec(i) || pco_instr_get_f16(i) ||
          pco_instr_get_itr_mode(i) != PCO_ITR_MODE_PIXEL ||
          pco_instr_get_sched(i) != PCO_SCHED_WDF ||
          !pco_refs_are_equal(i->src[2], iterated->src[2], false) ||
          !independent_of_sample(i, iterated))
         return;
   }
   for (pco_instr *i = alu; i != iterated; i = pco_next_instr(i)) {
      if (!independent_of_sample(i, iterated))
         return;
   }
   for (pco_instr *i = first; i != alu; i = pco_next_instr(i))
      i->src[0] = pco_ref_drc(PCO_DRC_1);
   pco_instr_set_persp(iterated, PCO_PERSP_ITER_MUL);
   list_del(&iterated->link);
   list_add(&iterated->link, first->link.prev);
}

static bool internal_temp_span(pco_ref ref, unsigned limit)
{
   return pco_ref_is_temp(ref) &&
          pco_ref_get_temp(ref) + pco_ref_get_chans(ref) > limit;
}

static bool internal_temp_alias(pco_ref ref)
{
   return pco_ref_is_idx_reg(ref) ||
          (pco_ref_is_reg(ref) &&
           pco_map_reg_bank(ref) == PCO_REGBANK_SPECIAL &&
           pco_map_reg_index(ref) <= PCO_SR_INTL7 &&
           pco_map_reg_index(ref) + pco_ref_get_chans(ref) > PCO_SR_INTL0);
}

static bool internal_temp_group_safe(const pco_igrp *group, unsigned limit)
{
   if (group->hdr.alutype == PCO_ALUTYPE_CONTROL) {
      const pco_instr *itr = group->instrs[PCO_OP_PHASE_CTRL];
      return (itr->op == PCO_OP_DITR || itr->op == PCO_OP_DITRP) &&
             pco_instr_get_sched(itr) == PCO_SCHED_WDF &&
             !pco_instr_get_f16(itr) &&
             !internal_temp_span(itr->dest[0], limit);
   }

   if (group->hdr.alutype != PCO_ALUTYPE_MAIN || group->hdr.atom)
      return false;

   pco_foreach_phase_in_igrp (group, phase) {
      pco_instr *instr = group->instrs[phase];
      switch (instr->op) {
      case PCO_OP_FADD: case PCO_OP_FMUL: case PCO_OP_FMAD: case PCO_OP_MBYP:
      case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG: case PCO_OP_FEXP:
      case PCO_OP_MIN: case PCO_OP_MAX: case PCO_OP_TST: case PCO_OP_PCK:
      case PCO_OP_MOVC:
         break;
      default:
         return false;
      }

      /* All accesses to a promoted value must go through the explicit
       * source/destination slots, never a directly encoded operand.
       */
      pco_foreach_instr_src (ref, instr) {
         if (internal_temp_alias(*ref) || internal_temp_span(*ref, limit))
            return false;
      }
      pco_foreach_instr_dest (ref, instr) {
         if (internal_temp_alias(*ref) || internal_temp_span(*ref, limit))
            return false;
      }
   }

   return true;
}

static void recalculate_group_layout(pco_block *block, unsigned *offset_bytes)
{
   *offset_bytes = pco_first_igrp(block)->enc.offset;
   pco_foreach_igrp_in_block (group, block) {
      group->variant.hdr = pco_igrp_hdr_variant(group);
      group->variant.lower_src = pco_igrp_src_variant(group, false);
      const pco_instr *p0 = group->instrs[PCO_OP_PHASE_0];
      if (p0 && (p0->op == PCO_OP_F16SOP_SRC_ALPHA_SCALE ||
                 p0->op == PCO_OP_F16SOP_SRC_ALPHA_STORE)) {
         group->variant.upper_src = PCO_SRC_NONE;
         group->variant.iss = PCO_ISS_NONE;
      } else {
         group->variant.upper_src = pco_igrp_src_variant(group, true);
      }
      group->variant.dest = pco_igrp_dest_variant(group);
      calc_lengths(group, offset_bytes);
   }
}

static void recalculate_func_group_layout(pco_func *func,
                                          unsigned start_offset,
                                          unsigned *offset_bytes,
                                          pco_igrp **last_igrp)
{
   *offset_bytes = start_offset;
   pco_igrp *last = NULL;
   pco_foreach_block_in_func (blk, func) {
      pco_igrp *first = pco_first_igrp(blk);
      if (!first)
         continue;
      first->enc.offset = *offset_bytes;
      recalculate_group_layout(blk, offset_bytes);
      last = pco_last_igrp(blk);
   }
   if (last_igrp)
      *last_igrp = last;
}

static uint64_t group_temp_mask(const pco_ref *refs, unsigned count)
{
   uint64_t mask = 0;
   for (unsigned i = 0; i < count; ++i) {
      if (pco_ref_is_temp(refs[i]))
         mask |= BITFIELD64_RANGE(refs[i].val, pco_ref_get_chans(refs[i]));
   }
   return mask;
}

static bool mask_slice_group(const pco_igrp *group, unsigned temps)
{
   if (group->hdr.alutype != PCO_ALUTYPE_MAIN ||
       group->hdr.cc != PCO_CC_E1_ZX ||
       !internal_temp_group_safe(group, temps))
      return false;

   for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
      if (internal_temp_alias(group->srcs.s[s]) ||
          internal_temp_span(group->srcs.s[s], temps))
         return false;

   for (unsigned d = 0; d < ARRAY_SIZE(group->dests.w); ++d)
      if (internal_temp_alias(group->dests.w[d]) ||
          internal_temp_span(group->dests.w[d], temps))
         return false;

   return true;
}

static bool mask_prefix_group(const pco_igrp *group, unsigned temps)
{
   if (!mask_slice_group(group, temps) || group->hdr.rpt != 1 ||
       group->hdr.end || group->hdr.olchk)
      return false;
   for (unsigned d = 0; d < ARRAY_SIZE(group->dests.w); ++d)
      if (!pco_ref_is_null(group->dests.w[d]) &&
          !output_sat_temp(group->dests.w[d], 1))
         return false;
   pco_foreach_phase_in_igrp (group, phase) {
      pco_instr *instr = group->instrs[phase];
      pco_foreach_instr_src (src, instr)
         if (pco_ref_is_pred(*src))
            return false;
      pco_foreach_instr_dest (dest, instr)
         if (pco_ref_is_pred(*dest))
            return false;
   }
   return true;
}

/* Extend an already proven masked power chain to its independent prefix.
 * On masked lanes the select still writes +0. No value written by the
 * skipped prefix may be live beyond the select.
 */
static void extend_masked_sfu_slice(pco_igrp *cmp, unsigned *offset_bytes)
{
   if (!cmp)
      return;

   pco_block *block = cmp->parent_block;
   unsigned temps = cmp->parent_func->temps;
   if (!temps || temps > 64 || !output_sat_temp(cmp->dests.w[0], 1) ||
       cmp->dests.w[0].val >= temps)
      return;

   /* The comparison marker is emitted only by predicate_masked_sfu,
    * with three power groups followed by the fused zero-select.
    */
   pco_igrp *chain = pco_next_igrp(cmp);
   pco_igrp *select = pco_next_igrp(pco_next_igrp(pco_next_igrp(chain)));
   pco_ref mask = cmp->dests.w[0];
   if (!pco_refs_are_equal(select->srcs.s[4], mask, true))
      return;

   uint64_t overwritten = 0;
   uint64_t live = 0;
   for (pco_igrp *group = pco_next_igrp(select); group;
        group = pco_next_igrp(group)) {
      if (!mask_slice_group(group, temps))
         return;
      live |= group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) &
              ~overwritten;
      overwritten |= group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
   }

   uint64_t old_mask = BITFIELD64_BIT(mask.val);
   uint64_t select_reads = group_temp_mask(select->srcs.s, 4);
   if ((live | select_reads) & old_mask)
      return;

   uint64_t select_writes =
      group_temp_mask(select->dests.w, ARRAY_SIZE(select->dests.w));
   uint64_t cmp_reads = group_temp_mask(cmp->srcs.s, ARRAY_SIZE(cmp->srcs.s));
   uint64_t busy = live | cmp_reads | select_reads | select_writes;
   for (pco_igrp *group = chain; group != select; group = pco_next_igrp(group)) {
      busy |= group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      busy |= group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
   }
   pco_igrp *start = cmp;
   unsigned scratch = mask.val;

   pco_igrp *group = pco_prev_igrp(cmp);
   for (unsigned crossed = 0; group && crossed < 12;
        ++crossed, group = pco_prev_igrp(group)) {
      if (!mask_prefix_group(group, temps))
         break;
      uint64_t writes =
         group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if (writes & (cmp_reads | (live & ~select_writes)))
         break;
      busy |= writes | group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      uint64_t free = BITFIELD64_MASK(temps) & ~busy;
      if (free) {
         start = group;
         scratch = u_bit_scan64(&free);
      }
   }

   if (start == cmp)
      return;
   unsigned start_offset = pco_first_igrp(block)->enc.offset;
   cmp->dests.w[0].val = scratch;
   select->srcs.s[4].val = scratch;
   list_del(&cmp->link);
   list_addtail(&cmp->link, &start->link);
   for (group = start; group != chain; group = pco_next_igrp(group))
      group->hdr.cc = PCO_CC_E1_Z1;
   pco_first_igrp(block)->enc.offset = start_offset;
   unsigned index = 0;
   pco_foreach_igrp_in_block (ordered, block)
      ordered->index = index++;
   recalculate_group_layout(block, offset_bytes);
}

static bool group_io_is(pco_ref ref, enum pco_io io)
{
   return pco_ref_is_io(ref) && pco_ref_get_io(ref) == io;
}

static pco_ref group_source_reg(const pco_igrp *group, pco_ref ref)
{
   if (pco_ref_is_io(ref) && pco_ref_get_io(ref) >= PCO_IO_IS0 &&
       pco_ref_get_io(ref) <= PCO_IO_IS5)
      ref = group->iss.is[pco_ref_get_io(ref) - PCO_IO_IS0];
   if (group_io_is(ref, PCO_IO_FTE))
      ref = group->iss.is[0];
   if (pco_ref_is_io(ref) && pco_ref_get_io(ref) >= PCO_IO_S0 &&
       pco_ref_get_io(ref) <= PCO_IO_S5)
      ref = group->srcs.s[pco_ref_get_io(ref) - PCO_IO_S0];
   return ref;
}

static bool movc_writes_full_word(const pco_instr *instr)
{
   /* The MOVC encoder maps an unspecified element mask to all four bytes. */
   return instr && instr->op == PCO_OP_MOVC &&
          (!instr->dest[0].elem || instr->dest[0].elem == 0xf);
}

/* Reuse the slot for two adjacent adds feeding another reciprocal square
 * root. The first add still reads the previous TEMP value, and FRSQ
 * restores the final result to that TEMP.
 */
static pco_igrp *promote_following_length_accumulator(pco_igrp *group, unsigned temps,
                                                      pco_ref internal)
{
   for (; group; group = pco_next_igrp(group)) {
      pco_igrp *add[2] = { group, pco_next_igrp(group) };
      pco_ref accum = group->dests.w[0];
      if (!output_sat_temp(accum, 1))
         continue;

      bool valid = true;
      for (unsigned n = 0; n < ARRAY_SIZE(add); ++n) {
         pco_igrp *step = add[n];
         if (!step || !mask_prefix_group(step, temps) ||
             step->hdr.oporg != PCO_OPORG_P0 ||
             !pco_ref_is_null(step->dests.w[1]) ||
             !pco_refs_are_equal(step->dests.w[0], accum, true) ||
             !pco_refs_are_equal(step->srcs.s[2], accum, true) ||
             !group_io_is(step->iss.is[4], PCO_IO_FT0) ||
             !step->instrs[PCO_OP_PHASE_0] ||
             step->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FMAD ||
             pco_instr_get_lp(step->instrs[PCO_OP_PHASE_0])) {
            valid = false;
            break;
         }
         for (unsigned s = 0; s < ARRAY_SIZE(step->srcs.s); ++s)
            if (s != 2 && overlaps_temp(step->srcs.s[s], accum))
               valid = false;
      }
      if (!valid)
         continue;

      pco_igrp *rsq = pco_next_igrp(add[1]);
      if (!rsq || !mask_prefix_group(rsq, temps) ||
          rsq->hdr.oporg != PCO_OPORG_P0 ||
          !pco_ref_is_null(rsq->dests.w[1]) ||
          !pco_refs_are_equal(rsq->dests.w[0], accum, true) ||
          !pco_refs_are_equal(rsq->srcs.s[0], accum, true) ||
          !rsq->instrs[PCO_OP_PHASE_0] ||
          !group_io_is(rsq->instrs[PCO_OP_PHASE_0]->dest[0], PCO_IO_W0) ||
          rsq->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FRSQ ||
          (group_temp_mask(rsq->srcs.s + 1, ARRAY_SIZE(rsq->srcs.s) - 1) &
           BITFIELD64_BIT(accum.val)))
         continue;

      add[0]->dests.w[0] = internal;
      add[1]->srcs.s[2] = internal;
      add[1]->dests.w[0] = internal;
      rsq->srcs.s[0] = internal;
      return rsq;
   }
   return NULL;
}

/* Keep the reciprocal in INTL0 through two consumer groups when they
 * execute on the same lanes and the original TEMP is dead afterward.
 */
static void forward_short_internal_rsq(pco_igrp *rsq, unsigned temps,
                                         pco_ref internal)
{
   pco_ref result = rsq->dests.w[0];
   if (!group_io_is(rsq->instrs[PCO_OP_PHASE_0]->dest[0], PCO_IO_W0))
      return;

   pco_igrp *first = pco_next_igrp(rsq);
   pco_igrp *last = first ? pco_next_igrp(first) : NULL;
   if (!last || !mask_prefix_group(first, temps) ||
       !mask_prefix_group(last, temps) ||
       overlaps_temp(first->dests.w[0], result) ||
       overlaps_temp(first->dests.w[1], result) ||
       overlaps_temp(last->dests.w[0], result) ||
       !last->hdr.w1p || !group_io_is(last->iss.is[5], PCO_IO_FT1))
      return;

   if (!pco_refs_are_equal(last->dests.w[1], result, true)) {
      if (overlaps_temp(last->dests.w[1], result))
         return;
      uint64_t bit = BITFIELD64_BIT(result.val);
      for (pco_igrp *group = pco_next_igrp(last); group; group = pco_next_igrp(group))
         if (group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) & bit)
            return;
   }

   pco_igrp *users[] = { first, last };
   for (unsigned n = 0; n < ARRAY_SIZE(users); ++n) {
      pco_igrp *user = users[n];
      if (user->hdr.oporg != PCO_OPORG_P0_P1)
         return;
      const pco_instr *p0 = user->instrs[PCO_OP_PHASE_0];
      const pco_instr *p1 = user->instrs[PCO_OP_PHASE_1];
      if (!p0 || (p0->op != PCO_OP_FMUL && p0->op != PCO_OP_FMAD) ||
          !p1 || p1->op != PCO_OP_FMUL)
         return;

      unsigned reads = 0;
      for (unsigned s = 0; s < ARRAY_SIZE(user->srcs.s); ++s) {
         if (!overlaps_temp(user->srcs.s[s], result))
            continue;
         if (!pco_refs_are_equal(user->srcs.s[s], result, true) ||
             (s != 0 && s != 1 && s != 3 && s != 4))
            return;
         ++reads;
      }
      if (!reads)
         return;
   }

   rsq->dests.w[0] = internal;
   for (unsigned n = 0; n < ARRAY_SIZE(users); ++n) {
      pco_igrp *user = users[n];
      for (unsigned s = 0; s < ARRAY_SIZE(user->srcs.s); ++s)
         if (pco_refs_are_equal(user->srcs.s[s], result, true))
            user->srcs.s[s] = internal;
   }
}

static bool predicate_clamped_mask_select(pco_igrp *select, pco_ref mask,
                                          unsigned temps);
static void add_movc_writeback(pco_igrp *group, pco_instr *move,
                               pco_ref dest, pco_ref on_true, pco_ref on_false);

static bool power_positive_literal(const pco_common_data *common, pco_ref value)
{
   if (!pco_ref_is_reg(value) || pco_ref_is_idx_reg(value) ||
       pco_ref_get_reg_class(value) != PCO_REG_CLASS_SHARED ||
       pco_ref_get_bits(value) != 32 || pco_ref_get_chans(value) != 1 ||
       pco_ref_has_mods_set(value) || value.val < common->fs_literals.start)
      return false;
   unsigned i = value.val - common->fs_literals.start;
   if (i >= common->fs_literals.count)
      return false;
   uint32_t bits = common->fs_literal_values[i];
   uint32_t exponent = bits & 0x7f800000;
   return !(bits & 0x80000000) && exponent && exponent != 0x7f800000;
}

/* Skip pow(+0, positive) on lanes where the producer clamps to zero.
 * The only consumer is an ordered positive threshold that overwrites
 * the value. Unordered input and either signed zero also fail that test.
 */
static void narrow_positive_power_mask(pco_igrp *log, pco_igrp *mul, pco_igrp *exp,
                                       unsigned mul_slot, unsigned temps,
                                       pco_igrp *clamp_select)
{
   pco_igrp *clamp = pco_prev_igrp(log);
   pco_igrp *select = pco_next_igrp(exp);
   pco_func *func = log->parent_func;
   pco_ref value = log->dests.w[0];
   if (!clamp || !select || !output_sat_fp_allowed(func->parent_shader) ||
       !power_positive_literal(&func->parent_shader->data.common,
                               mul->srcs.s[1 - mul_slot]) ||
       clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 || clamp->hdr.cc != PCO_CC_E1_Z1 ||
       clamp->hdr.rpt != 1 || clamp->hdr.end || clamp->hdr.olchk ||
       !internal_temp_group_safe(clamp, temps) ||
       !pco_refs_are_equal(clamp->dests.w[0], value, true) ||
       !pco_ref_is_null(clamp->dests.w[1]) ||
       !pco_refs_are_equal(clamp->srcs.s[3], pco_zero, true) ||
       clamp->instrs[PCO_OP_PHASE_2_PCK])
      return;

   const pco_instr *multiply = mul->instrs[PCO_OP_PHASE_0];
   if (pco_instr_get_sat(multiply) ||
       pco_ref_has_mods_set(log->instrs[PCO_OP_PHASE_0]->src[0]) ||
       pco_ref_has_mods_set(multiply->src[0]) || pco_ref_has_mods_set(multiply->src[1]) ||
       pco_ref_has_mods_set(exp->instrs[PCO_OP_PHASE_0]->src[0]))
      return;

   const pco_instr *fma = clamp->instrs[PCO_OP_PHASE_0];
   const pco_instr *zero = clamp->instrs[PCO_OP_PHASE_1];
   pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
   if (!fma || fma->op != PCO_OP_FMAD || !zero || zero->op != PCO_OP_MBYP ||
       !group_io_is(zero->src[0], PCO_IO_S3) || pco_ref_has_mods_set(zero->src[0]) ||
       !test || test->op != PCO_OP_TST || !pco_ref_is_null(test->dest[1]) ||
       pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
       !group_io_is(test->src[0], PCO_IO_IS1) || !group_io_is(test->src[1], PCO_IO_IS2) ||
       !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(clamp->iss.is[2], PCO_IO_FT1) ||
       !movc_writes_full_word(move) || !group_io_is(move->src[2], PCO_IO_IS4))
      return;
   enum pco_tst_op_main clamp_tst = pco_instr_get_tst_op_main(test);
   bool clamp_ok =
      (clamp_tst == PCO_TST_OP_MAIN_LESS &&
       group_io_is(move->src[1], PCO_IO_FT1) &&
       group_io_is(clamp->iss.is[4], PCO_IO_FT0)) ||
      (clamp_tst == PCO_TST_OP_MAIN_GREATER &&
       group_io_is(move->src[1], PCO_IO_FT0) &&
       group_io_is(clamp->iss.is[4], PCO_IO_FT1));
   if (!clamp_ok)
      return;

   const pco_instr *final_mul = select->instrs[PCO_OP_PHASE_0];
   const pco_instr *threshold = select->instrs[PCO_OP_PHASE_1];
   const pco_instr *cmp = select->instrs[PCO_OP_PHASE_2_TST];
   const pco_instr *final_move = select->instrs[PCO_OP_PHASE_2_MOV];
   const pco_instr *pack = select->instrs[PCO_OP_PHASE_2_PCK];
   if (!mask_prefix_group(select, temps) ||
       select->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       !pco_refs_are_equal(select->dests.w[0], value, true) ||
       !pco_ref_is_null(select->dests.w[1]) ||
       !pco_refs_are_equal(select->srcs.s[1], value, true) ||
       !pco_refs_are_equal(select->srcs.s[3], pco_ref_hwreg(75, PCO_REG_CLASS_CONST), true) ||
       !final_mul || final_mul->op != PCO_OP_FMUL || pco_instr_get_sat(final_mul) ||
       pco_ref_has_mods_set(final_mul->src[0]) || pco_ref_has_mods_set(final_mul->src[1]) ||
       !threshold || threshold->op != PCO_OP_MBYP ||
       !group_io_is(threshold->src[0], PCO_IO_S3) || pco_ref_has_mods_set(threshold->src[0]) ||
       !cmp || cmp->op != PCO_OP_TST ||
       pco_instr_get_tst_type_main(cmp) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_tst_op_main(cmp) != PCO_TST_OP_MAIN_GREATER ||
       !group_io_is(cmp->src[0], PCO_IO_IS1) || !group_io_is(cmp->src[1], PCO_IO_IS2) ||
       !group_io_is(select->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(select->iss.is[2], PCO_IO_FT1) ||
       !pack || pack->op != PCO_OP_PCK || pco_instr_get_pck_fmt(pack) != PCO_PCK_FMT_ZERO ||
       !movc_writes_full_word(final_move) ||
       !group_io_is(final_move->src[1], PCO_IO_FTE) ||
       !group_io_is(final_move->src[2], PCO_IO_IS4) ||
       !group_io_is(select->iss.is[4], PCO_IO_FT2))
      return;
   for (unsigned s = 0; s < ARRAY_SIZE(select->srcs.s); ++s)
      if (s != 1 && overlaps_temp(select->srcs.s[s], value))
         return;

   for (pco_igrp *group = pco_next_igrp(select); group; group = pco_next_igrp(group)) {
      if (!mask_slice_group(group, temps))
         return;
      pco_foreach_phase_in_igrp (group, phase) {
         pco_instr *instr = group->instrs[phase];
         pco_foreach_instr_src (src, instr)
            if (pco_ref_is_pred(*src))
               return;
      }
   }

   pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_GREATER);
   test->dest[1] = pco_p0;
   move->src[1] = pco_ref_io(PCO_IO_FT0);
   clamp->iss.is[4] = pco_ref_io(PCO_IO_FT1);

   /* The earlier clamp already wrote +0 for lanes outside its P0.
    * Clear its mask on the newly disabled lanes as well. The terminal
    * compare can then write only for lanes still selected by P0.
    */
   pco_ref mask = select->srcs.s[4];
   if (select == clamp_select && output_sat_temp(mask, 1) &&
       !overlaps_temp(mask, value) &&
       pco_ref_is_null(clamp->srcs.s[4]) &&
       pco_ref_is_null(clamp->iss.is[0]) && pco_ref_is_null(clamp->iss.is[5]) &&
       pco_ref_is_null(move->dest[1]) &&
       ref_src_map_valid(mask, PCO_IO_S4, NULL) &&
       pco_map_reg_index_bits(mask) <= 8 &&
       predicate_clamped_mask_select(select, mask, temps)) {
      clamp->srcs.s[4] = mask;
      clamp->iss.is[0] = pco_ref_io(PCO_IO_S4);
      add_movc_writeback(clamp, move, mask, pco_ref_io(PCO_IO_FTE),
                         pco_ref_io(PCO_IO_FT1));
   }

   clamp->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
   clamp->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
   clamp->variant.iss = pco_igrp_iss_variant(clamp);
}

/* Forward the intermediates of a predicated log/multiply/exp chain.
 * All three groups execute under the same P0. FEXP keeps the original
 * writeback, including the untouched TEMP value on masked lanes.
 */
static bool group_writes_predicate(pco_igrp *group);

/* Keep the masked reflected-dot partial sum in the existing internal
 * slot. The final compare consumes it before the logarithm reuses it.
 */
static void forward_reflected_dot_accumulator(pco_igrp *log,
                                              pco_igrp *select,
                                              pco_ref internal,
                                              unsigned temps)
{
   pco_igrp *clamp = pco_prev_igrp(log);
   pco_igrp *add = clamp ? pco_prev_igrp(clamp) : NULL;
   pco_igrp *product = add ? pco_prev_igrp(add) : NULL;
   if (!product || !select || select->hdr.cc != PCO_CC_E1_Z1 ||
       clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       add->hdr.oporg != PCO_OPORG_P0 ||
       product->hdr.oporg != PCO_OPORG_P0_P1 ||
       !ref_src_map_valid(internal, PCO_IO_S2, NULL))
      return;

   pco_ref accum = product->dests.w[1];
   if (!output_sat_temp(accum, 1) ||
       !pco_refs_are_equal(add->dests.w[0], accum, true) ||
       !group_io_is(product->iss.is[5], PCO_IO_FT1) ||
       !group_io_is(add->iss.is[4], PCO_IO_FT0))
      return;

   pco_igrp *steps[] = { product, add, clamp };
   for (unsigned i = 0; i < ARRAY_SIZE(steps); ++i) {
      pco_igrp *group = steps[i];
      if (group->hdr.cc != PCO_CC_E1_Z1 || group->hdr.rpt != 1 ||
          group->hdr.end || group->hdr.olchk ||
          !internal_temp_group_safe(group, temps))
         return;
      const pco_instr *op = group->instrs[i ? PCO_OP_PHASE_0 : PCO_OP_PHASE_1];
      if (!op || op->op != (i ? PCO_OP_FMAD : PCO_OP_FMUL) ||
          (i && (!group_io_is(op->src[2], PCO_IO_S2) ||
                 !pco_refs_are_equal(group->srcs.s[2], accum, true))))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
         if (internal_temp_alias(group->srcs.s[s]) ||
             (i && s != 2 && overlaps_temp(group->srcs.s[s], accum)))
            return;
      for (unsigned w = 0; w < ARRAY_SIZE(group->dests.w); ++w)
         if (internal_temp_alias(group->dests.w[w]) ||
             ((i > 1 || w != (i == 0)) &&
              overlaps_temp(group->dests.w[w], accum)))
            return;
   }
   const pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   if (!test || test->op != PCO_OP_TST ||
       !pco_refs_are_equal(test->dest[1], pco_p0, true) ||
       group_writes_predicate(product) || group_writes_predicate(add))
      return;

   for (pco_igrp *group = log; group; group = pco_next_igrp(group)) {
      if (!internal_temp_group_safe(group, temps))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
         if (pco_ref_is_idx_reg(group->srcs.s[s]) ||
             overlaps_temp(group->srcs.s[s], accum))
            return;
   }

   product->dests.w[1] = internal;
   add->srcs.s[2] = internal;
   add->dests.w[0] = internal;
   clamp->srcs.s[2] = internal;
}

/* Keep the reflection scale in INTL0 until the paired dot product
 * overwrites that slot. All later reads are on lanes initialized by
 * that product, even after the subsequent P0 tests narrow the mask.
 */
static void forward_reflection_scale(pco_igrp *select, unsigned temps,
                                     pco_ref internal)
{
   pco_igrp *exp = select ? pco_prev_igrp(select) : NULL;
   pco_igrp *power = exp ? pco_prev_igrp(exp) : NULL;
   pco_igrp *log = power ? pco_prev_igrp(power) : NULL;
   if (!log || !log->instrs[PCO_OP_PHASE_0] ||
       log->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FLOG ||
       !exp->instrs[PCO_OP_PHASE_0] ||
       exp->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FEXP)
      return;

   pco_igrp *clamp = pco_prev_igrp(log);
   pco_igrp *add = clamp ? pco_prev_igrp(clamp) : NULL;
   pco_igrp *dot = add ? pco_prev_igrp(add) : NULL;
   pco_igrp *reflect = dot ? pco_prev_igrp(dot) : NULL;
   if (!reflect || !pco_refs_are_equal(dot->dests.w[1], internal, true) ||
       !ref_src_map_valid(internal, PCO_IO_S1, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S4, NULL))
      return;

   pco_ref scale = dot->srcs.s[1];
   if (!output_sat_temp(scale, 1) ||
       !pco_refs_are_equal(reflect->srcs.s[1], scale, true) ||
       !pco_refs_are_equal(reflect->srcs.s[4], scale, true))
      return;

   pco_igrp *producer = reflect;
   for (unsigned n = 0; n < 4; ++n) {
      producer = pco_prev_igrp(producer);
      if (!producer || !mask_prefix_group(producer, temps) ||
          group_writes_predicate(producer))
         return;
      if (pco_refs_are_equal(producer->dests.w[0], scale, true))
         break;
   }
   const pco_instr *mul = producer->instrs[PCO_OP_PHASE_0];
   if (!pco_refs_are_equal(producer->dests.w[0], scale, true) ||
       !group_io_is(producer->iss.is[4], PCO_IO_FT0) ||
       !mul || mul->op != PCO_OP_FMUL)
      return;

   bool from_dot = false;
   bool same_lanes = true;
   for (pco_igrp *group = producer; group; group = pco_next_igrp(group)) {
      if (!internal_temp_group_safe(group, temps) ||
          (group->hdr.cc != PCO_CC_E1_ZX && group->hdr.cc != PCO_CC_E1_Z1))
         return;
      if (from_dot && group->hdr.cc == PCO_CC_E1_ZX && group_writes_predicate(group))
         same_lanes = false;

      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         pco_ref ref = group->srcs.s[s];
         bool replaces_scale = (s == 1 && (group == reflect || group == dot)) ||
                               (s == 4 && group == reflect);
         if (pco_ref_is_idx_reg(ref) ||
             (!replaces_scale && overlaps_temp(ref, scale)) ||
             (internal_temp_alias(ref) && (!from_dot || !same_lanes ||
                                          group->hdr.cc != PCO_CC_E1_Z1)))
            return;
      }
      for (unsigned w = 0; w < ARRAY_SIZE(group->dests.w); ++w) {
         pco_ref ref = group->dests.w[w];
         if (pco_ref_is_idx_reg(ref) ||
             ((group != producer || w != 0) && overlaps_temp(ref, scale)) ||
             (!from_dot && group != dot && internal_temp_alias(ref)))
            return;
      }
      if (group == dot) {
         if (group->hdr.cc != PCO_CC_E1_Z1 || group_writes_predicate(group))
            return;
         from_dot = true;
      } else if (!from_dot && group_writes_predicate(group)) {
         return;
      }
   }

   producer->dests.w[0] = internal;
   reflect->srcs.s[1] = internal;
   reflect->srcs.s[4] = internal;
   dot->srcs.s[1] = internal;
}

/* The narrowed clamp can write its single SFU input directly to the
 * internal slot. FEXP restores the original TEMP before its only use.
 */
static void forward_clamp_to_log(pco_igrp *log, pco_igrp *select,
                                 pco_ref value, pco_ref internal, unsigned temps)
{
   pco_igrp *clamp = pco_prev_igrp(log);
   if (!select || select->hdr.cc != PCO_CC_E1_Z1 || !clamp ||
       clamp->hdr.cc != PCO_CC_E1_Z1 || clamp->hdr.rpt != 1 ||
       clamp->hdr.end || clamp->hdr.olchk ||
       clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       !pco_refs_are_equal(clamp->dests.w[0], value, true) ||
       !pco_refs_are_equal(clamp->dests.w[1], select->dests.w[0], true) ||
       !pco_refs_are_equal(log->srcs.s[0], value, true) ||
       !ref_src_map_valid(internal, PCO_IO_S0, NULL))
      return;
   const pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   const pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
   if (!test || test->op != PCO_OP_TST ||
       !pco_refs_are_equal(test->dest[1], pco_p0, true) ||
       !movc_writes_full_word(move))
      return;
   for (pco_igrp *g = pco_next_igrp(select); g; g = pco_next_igrp(g)) {
      if (!mask_slice_group(g, temps))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
         if (overlaps_temp(g->srcs.s[s], value))
            return;
   }

   clamp->dests.w[0] = internal;
   log->srcs.s[0] = internal;
}

static void forward_predicated_power(pco_igrp *group, unsigned temps,
                                     pco_ref internal, pco_igrp *clamp_select)
{
   for (; group; group = pco_next_igrp(group)) {
      pco_igrp *mul = pco_next_igrp(group);
      pco_igrp *exp = mul ? pco_next_igrp(mul) : NULL;
      if (!exp)
         return;
      pco_igrp *chain[] = { group, mul, exp };
      const enum pco_op ops[] = { PCO_OP_FLOG, PCO_OP_FMUL, PCO_OP_FEXP };
      pco_ref value = group->dests.w[0];
      if (!output_sat_temp(value, 1))
         continue;

      bool valid = true;
      unsigned mul_slot = 0;
      for (unsigned n = 0; n < ARRAY_SIZE(chain); ++n) {
         pco_igrp *step = chain[n];
         const pco_instr *op = step->instrs[PCO_OP_PHASE_0];
         if (step->hdr.alutype != PCO_ALUTYPE_MAIN ||
             step->hdr.oporg != PCO_OPORG_P0 || step->hdr.cc != PCO_CC_E1_Z1 ||
             step->hdr.rpt != 1 || step->hdr.end || step->hdr.olchk ||
             !internal_temp_group_safe(step, temps) || !op || op->op != ops[n] ||
             !pco_ref_is_null(step->dests.w[1]) ||
             !pco_refs_are_equal(step->dests.w[0], value, true) ||
             (n == 1 ? !group_io_is(step->iss.is[4], PCO_IO_FT0) :
                       !group_io_is(op->dest[0], PCO_IO_W0))) {
            valid = false;
            break;
         }

         unsigned slot = n == 1 && !pco_refs_are_equal(step->srcs.s[0], value, true);
         if (!pco_refs_are_equal(step->srcs.s[slot], value, true)) {
            valid = false;
            break;
         }
         for (unsigned s = 0; s < ARRAY_SIZE(step->srcs.s); ++s)
            if (s != slot && overlaps_temp(step->srcs.s[s], value))
               valid = false;
         if (n == 1)
            mul_slot = slot;
      }
      if (!valid)
         continue;

      narrow_positive_power_mask(group, mul, exp, mul_slot, temps, clamp_select);
      if (pco_next_igrp(exp) == clamp_select) {
         forward_reflected_dot_accumulator(group, clamp_select, internal, temps);
         forward_clamp_to_log(group, clamp_select, value, internal, temps);
      }
      group->dests.w[0] = internal;
      mul->srcs.s[mul_slot] = internal;
      mul->dests.w[0] = internal;
      exp->srcs.s[0] = internal;
      return;
   }
}

/* Reuse the internal slot for a P1 length accumulator. The middle
 * group's compare may select the other writeback but always sends FT1
 * to the accumulator. The reciprocal restores the original TEMP.
 */
static void promote_p1_length_accumulator(pco_igrp *first, unsigned temps,
                                          pco_ref internal)
{
   for (; first; first = pco_next_igrp(first)) {
      pco_igrp *middle = pco_next_igrp(first);
      pco_igrp *last = middle ? pco_next_igrp(middle) : NULL;
      pco_igrp *rsq = last ? pco_next_igrp(last) : NULL;
      if (!rsq)
         return;
      if (!mask_prefix_group(first, temps) || !mask_prefix_group(middle, temps) ||
          !mask_prefix_group(last, temps) || !mask_prefix_group(rsq, temps) ||
          first->hdr.oporg != PCO_OPORG_P0_P1 ||
          middle->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
          last->hdr.oporg != PCO_OPORG_P0_P1 || rsq->hdr.oporg != PCO_OPORG_P0)
         continue;

      pco_ref value = first->dests.w[1];
      if (!output_sat_temp(value, 1) ||
          !pco_refs_are_equal(middle->dests.w[0], value, true) ||
          !pco_refs_are_equal(last->dests.w[1], value, true) ||
          !pco_refs_are_equal(rsq->dests.w[0], value, true) ||
          !pco_refs_are_equal(middle->srcs.s[5], value, true) ||
          !pco_refs_are_equal(last->srcs.s[5], value, true) ||
          !pco_refs_are_equal(rsq->srcs.s[0], value, true) ||
          !group_io_is(first->iss.is[5], PCO_IO_FT1) ||
          !group_io_is(last->iss.is[5], PCO_IO_FT1))
         continue;

      const pco_instr *mul = first->instrs[PCO_OP_PHASE_1];
      const pco_instr *add1 = middle->instrs[PCO_OP_PHASE_1];
      const pco_instr *add2 = last->instrs[PCO_OP_PHASE_1];
      const pco_instr *move = middle->instrs[PCO_OP_PHASE_2_MOV];
      const pco_instr *reciprocal = rsq->instrs[PCO_OP_PHASE_0];
      if (!mul || mul->op != PCO_OP_FMUL || !add1 || add1->op != PCO_OP_FMAD ||
          !add2 || add2->op != PCO_OP_FMAD ||
          !group_io_is(add1->src[2], PCO_IO_S5) ||
          !group_io_is(add2->src[2], PCO_IO_S5) ||
          !reciprocal || reciprocal->op != PCO_OP_FRSQ ||
          !group_io_is(reciprocal->dest[0], PCO_IO_W0) ||
          !movc_writes_full_word(move) ||
          !group_io_is(move->dest[0], PCO_IO_W0) ||
          !group_io_is(move->src[1], PCO_IO_FT1) ||
          !group_io_is(move->src[2], PCO_IO_IS4) ||
          !group_io_is(middle->iss.is[4], PCO_IO_FT1))
         continue;

      pco_igrp *chain[] = { first, middle, last, rsq };
      const unsigned input[] = { ARRAY_SIZE(first->srcs.s), 5, 5, 0 };
      const unsigned write[] = { 1, 0, 1, 0 };
      bool exclusive = true;
      for (unsigned n = 0; n < ARRAY_SIZE(chain); ++n) {
         for (unsigned s = 0; s < ARRAY_SIZE(chain[n]->srcs.s); ++s)
            if (s != input[n] && overlaps_temp(chain[n]->srcs.s[s], value))
               exclusive = false;
         if (overlaps_temp(chain[n]->dests.w[1 - write[n]], value))
            exclusive = false;
      }
      if (!exclusive)
         continue;

      first->dests.w[1] = internal;
      middle->srcs.s[5] = internal;
      middle->dests.w[0] = internal;
      last->srcs.s[5] = internal;
      last->dests.w[1] = internal;
      rsq->srcs.s[0] = internal;
      forward_short_internal_rsq(rsq, temps, internal);
      return;
   }
}

static bool group_writes_predicate(pco_igrp *group)
{
   pco_foreach_phase_in_igrp (group, phase) {
      pco_instr *instr = group->instrs[phase];
      pco_foreach_instr_dest (dest, instr)
         if (pco_ref_is_pred(*dest))
            return true;
   }
   return false;
}

static void attach_phase1_mul(pco_igrp *group, pco_ref dest,
                              pco_ref a, pco_ref b)
{
   pco_instr *mul = pco_fmul_(group->parent_func, pco_ref_io(PCO_IO_FT1),
                              pco_ref_io(PCO_IO_S3), pco_ref_io(PCO_IO_S4));
   mul->phase = PCO_OP_PHASE_1;
   mul->parent_igrp = group;
   ralloc_steal(group, mul);
   group->instrs[PCO_OP_PHASE_1] = mul;
   group->variant.instr[PCO_OP_PHASE_1].main = pco_fmul_variant(mul);
   group->srcs.s[3] = a;
   group->srcs.s[4] = b;
   group->dests.w[1] = dest;
   group->hdr.w1p = true;
   group->iss.is[5] = pco_ref_io(PCO_IO_FT1);
   group->variant.iss = pco_igrp_iss_variant(group);
}

static bool plain_phase_add(const pco_instr *add, enum pco_io a, enum pco_io b,
                            enum pco_io result)
{
   return add && add->op == PCO_OP_FADD && !pco_instr_get_sat(add) &&
          group_io_is(add->src[0], a) && group_io_is(add->src[1], b) &&
          group_io_is(add->dest[0], result) &&
          !pco_ref_has_mods_set(add->src[0]) && !pco_ref_has_mods_set(add->src[1]);
}

static bool plain_phase_mul(const pco_instr *mul, enum pco_io a, enum pco_io b,
                            enum pco_io result)
{
   return mul && mul->op == PCO_OP_FMUL && !pco_instr_get_sat(mul) &&
          group_io_is(mul->src[0], a) && group_io_is(mul->src[1], b) &&
          group_io_is(mul->dest[0], result) &&
          !pco_ref_has_mods_set(mul->src[0]) && !pco_ref_has_mods_set(mul->src[1]);
}

static bool plain_phase_fma(pco_instr *op, enum pco_io a, enum pco_io b,
                            enum pco_io c, enum pco_io result)
{
   return op && op->op == PCO_OP_FMAD && !pco_instr_get_lp(op) &&
          !pco_instr_get_sat(op) && group_io_is(op->src[0], a) &&
          group_io_is(op->src[1], b) && group_io_is(op->src[2], c) &&
          group_io_is(op->dest[0], result) && !pco_ref_has_mods_set(op->src[0]) &&
          !pco_ref_has_mods_set(op->src[1]) && !pco_ref_has_mods_set(op->src[2]);
}

static void attach_phase1_length_add(pco_igrp *group, pco_ref value, pco_ref input)
{
   pco_instr *op = pco_fmad_(group->parent_func, pco_ref_io(PCO_IO_FT1),
                             pco_ref_io(PCO_IO_S3), pco_ref_io(PCO_IO_S4),
                             pco_ref_io(PCO_IO_S5));
   op->phase = PCO_OP_PHASE_1;
   op->parent_igrp = group;
   ralloc_steal(group, op);
   group->instrs[PCO_OP_PHASE_1] = op;
   group->variant.instr[PCO_OP_PHASE_1].main = pco_fmad_variant(op);
   group->srcs.s[3] = input;
   group->srcs.s[4] = input;
   group->srcs.s[5] = value;
   group->dests.w[1] = value;
   group->hdr.w1p = true;
   group->iss.is[5] = pco_ref_io(PCO_IO_FT1);
   group->variant.iss = pco_igrp_iss_variant(group);
}

static bool empty_phase1_accumulator(pco_igrp *group, pco_ref carry)
{
   return group && group->hdr.oporg == PCO_OPORG_P0 &&
          group->hdr.cc == PCO_CC_E1_ZX && group->hdr.rpt == 1 &&
          !group->hdr.end && !group->hdr.olchk &&
          pco_refs_are_equal(group->dests.w[0], carry, true) &&
          plain_phase_fma(group->instrs[PCO_OP_PHASE_0],
                          PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0);
}

/* Move the independent length calculation to three available P1 slots.
 * This leaves the two remaining threshold computations independent and
 * pairable, with their original comparison inputs and destinations.
 */
static void schedule_view_length_earlier(pco_igrp *clamp, pco_igrp *sum,
                                         pco_ref scratch, pco_ref carry)
{
   pco_igrp *finish = pco_next_igrp(sum);
   pco_igrp *rsq = finish ? pco_next_igrp(finish) : NULL;
   if (!rsq || finish->hdr.oporg != PCO_OPORG_P0_P1 ||
       finish->hdr.cc != PCO_CC_E1_ZX || finish->hdr.rpt != 1 ||
       rsq->hdr.oporg != PCO_OPORG_P0 || rsq->hdr.cc != PCO_CC_E1_ZX ||
       rsq->hdr.rpt != 1 || !rsq->instrs[PCO_OP_PHASE_0] ||
       rsq->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FRSQ ||
       !pco_refs_are_equal(rsq->srcs.s[0], carry, true) ||
       !pco_refs_are_equal(finish->dests.w[1], carry, true) ||
       !pco_refs_are_equal(finish->srcs.s[5], carry, true) ||
       !pco_refs_are_equal(finish->srcs.s[2], sum->srcs.s[2], true) ||
       !pco_refs_are_equal(sum->srcs.s[5], scratch, true) ||
       !group_io_is(sum->iss.is[0], PCO_IO_S2) ||
       !group_io_is(sum->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(sum->iss.is[2], PCO_IO_FTE) ||
       !group_io_is(sum->iss.is[4], PCO_IO_FT1) ||
       !group_io_is(sum->iss.is[5], PCO_IO_FT2) ||
       !plain_phase_fma(finish->instrs[PCO_OP_PHASE_0],
                        PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
       !plain_phase_fma(finish->instrs[PCO_OP_PHASE_1],
                        PCO_IO_S3, PCO_IO_S4, PCO_IO_S5, PCO_IO_FT1) ||
       !plain_phase_fma(sum->instrs[PCO_OP_PHASE_1],
                        PCO_IO_S3, PCO_IO_S4, PCO_IO_S5, PCO_IO_FT1) ||
       !plain_phase_mul(sum->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0))
      return;

   pco_instr *select = sum->instrs[PCO_OP_PHASE_2_MOV];
   pco_instr *compare = sum->instrs[PCO_OP_PHASE_2_TST];
   if (!movc_writes_full_word(select) || !group_io_is(select->dest[0], PCO_IO_W0) ||
       !group_io_is(select->src[1], PCO_IO_FT1) ||
       !group_io_is(select->src[2], PCO_IO_IS4) ||
       !compare || compare->op != PCO_OP_TST ||
       pco_instr_get_tst_type_main(compare) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_tst_op_main(compare) != PCO_TST_OP_MAIN_GEQUAL ||
       !group_io_is(compare->src[0], PCO_IO_IS1) ||
       !group_io_is(compare->src[1], PCO_IO_IS2))
      return;

   pco_ref inputs[] = { clamp->srcs.s[3], sum->srcs.s[3], finish->srcs.s[3] };
   pco_igrp *old_steps[] = { clamp, sum, finish };
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i)
      if (!output_sat_temp(inputs[i], 1) ||
          !pco_refs_are_equal(inputs[i], old_steps[i]->srcs.s[4], true))
         return;

   pco_igrp *a = pco_prev_igrp(clamp);
   pco_igrp *b = NULL;
   for (unsigned n = 0; a && n < 10; ++n, a = pco_prev_igrp(a)) {
      pco_igrp *next = pco_next_igrp(a);
      pco_igrp *reciprocal = next ? pco_next_igrp(next) : NULL;
      if (empty_phase1_accumulator(a, carry) && empty_phase1_accumulator(next, carry) &&
          pco_refs_are_equal(next->srcs.s[2], carry, true) &&
          reciprocal && reciprocal->hdr.oporg == PCO_OPORG_P0 &&
          reciprocal->instrs[PCO_OP_PHASE_0] &&
          reciprocal->instrs[PCO_OP_PHASE_0]->op == PCO_OP_FRSQ &&
          pco_refs_are_equal(reciprocal->srcs.s[0], carry, true)) {
         b = next;
         break;
      }
   }
   if (!b)
      return;

   uint64_t scratch_bit = BITFIELD64_BIT(scratch.val);
   uint64_t protected = scratch_bit | group_temp_mask(inputs, ARRAY_SIZE(inputs));
   for (pco_igrp *g = a; g != clamp; g = pco_next_igrp(g)) {
      if ((group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w)) & protected) ||
          (group_temp_mask(g->srcs.s, ARRAY_SIZE(g->srcs.s)) & scratch_bit))
         return;
   }
   pco_ref scale = sum->srcs.s[0];
   pco_ref dot = sum->srcs.s[1];
   pco_ref threshold = finish->dests.w[0];
   pco_ref flag = sum->dests.w[1];
   for (unsigned i = 0; i < 3; ++i)
      if (internal_temp_alias(finish->srcs.s[i]))
         return;
   if (!output_sat_temp(threshold, 1) || overlaps_temp(threshold, scratch) ||
       overlaps_temp(threshold, scale) || overlaps_temp(threshold, dot) ||
       overlaps_temp(threshold, flag) ||
       !ref_src_map_valid(scale, PCO_IO_S3, NULL) ||
       !ref_src_map_valid(dot, PCO_IO_S4, NULL) ||
       (group_temp_mask(clamp->dests.w, 1) & protected) ||
       (group_temp_mask(sum->dests.w, ARRAY_SIZE(sum->dests.w)) &
        (protected | group_temp_mask(finish->srcs.s, 3))) ||
       (group_temp_mask(finish->srcs.s, ARRAY_SIZE(finish->srcs.s)) & scratch_bit))
      return;

   a->hdr.oporg = PCO_OPORG_P0_P1;
   attach_phase1_mul(a, scratch, inputs[0], inputs[0]);
   b->hdr.oporg = PCO_OPORG_P0_P1;
   attach_phase1_length_add(b, scratch, inputs[1]);
   ralloc_free(clamp->instrs[PCO_OP_PHASE_1]);
   attach_phase1_length_add(clamp, scratch, inputs[2]);

   pco_instr *zero = pco_pck_(clamp->parent_func, pco_ref_io(PCO_IO_FT2),
                             pco_ref_null(), .pck_fmt = PCO_PCK_FMT_ZERO);
   zero->phase = PCO_OP_PHASE_2_PCK;
   zero->parent_igrp = clamp;
   ralloc_steal(clamp, zero);
   clamp->instrs[PCO_OP_PHASE_2_PCK] = zero;
   clamp->variant.instr[PCO_OP_PHASE_2_PCK].main = pco_pck_variant(zero);
   pco_instr *clamp_test = clamp->instrs[PCO_OP_PHASE_2_TST];
   pco_instr_set_phase2end(clamp_test, false);
   clamp->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(clamp_test);
   clamp->iss.is[0] = pco_ref_null();
   clamp->iss.is[4] = pco_ref_io(PCO_IO_FT2);
   clamp->variant.iss = pco_igrp_iss_variant(clamp);

   ralloc_free(sum->instrs[PCO_OP_PHASE_0]);
   pco_instr *outline = finish->instrs[PCO_OP_PHASE_0];
   ralloc_steal(sum, outline);
   outline->parent_igrp = sum;
   sum->instrs[PCO_OP_PHASE_0] = outline;
   sum->variant.instr[PCO_OP_PHASE_0] = finish->variant.instr[PCO_OP_PHASE_0];
   for (unsigned s = 0; s < 3; ++s)
      sum->srcs.s[s] = finish->srcs.s[s];

   ralloc_free(sum->instrs[PCO_OP_PHASE_1]);
   attach_phase1_mul(sum, flag, scale, dot);
   sum->dests.w[0] = threshold;
   sum->srcs.s[5] = pco_ref_null();
   /* IS1 can read FTE and IS2 can read FT1. Swap the ordered
    * comparison along with the inputs to keep its result identical.
    */
   sum->iss.is[1] = pco_ref_io(PCO_IO_FTE);
   sum->iss.is[2] = pco_ref_io(PCO_IO_FT1);
   pco_instr_set_tst_op_main(compare, PCO_TST_OP_MAIN_LEQUAL);
   sum->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(compare);
   sum->iss.is[4] = pco_ref_io(PCO_IO_FT0);
   sum->iss.is[5] = pco_ref_io(PCO_IO_FT2);
   select->src[1] = pco_ref_io(PCO_IO_FT0);
   sum->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(select);
   sum->variant.iss = pco_igrp_iss_variant(sum);

   rsq->srcs.s[0] = scratch;
   list_del(&finish->link);
   ralloc_free(finish);
}

/* The preceding FMA can issue the independent scale. The clamp tests
 * against implicit zero, freeing P1 for the square. Reuse the just-dead
 * raw TEMP for that square until the next group consumes it.
 */
static void fold_length_products_into_clamp(pco_igrp *clamp, pco_ref scratch)
{
   pco_igrp *previous = pco_prev_igrp(clamp);
   pco_igrp *products = pco_next_igrp(clamp);
   pco_igrp *sum = products ? pco_next_igrp(products) : NULL;
   if (!previous || !sum || previous->hdr.oporg != PCO_OPORG_P0 ||
       products->hdr.oporg != PCO_OPORG_P0_P1 ||
       sum->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       sum->hdr.cc != PCO_CC_E1_ZX || sum->hdr.rpt != 1 ||
       products->hdr.cc != PCO_CC_E1_ZX || products->hdr.rpt != 1 ||
       products->hdr.end || products->hdr.olchk ||
       !pco_ref_is_null(previous->dests.w[1]) ||
       !pco_ref_is_null(previous->srcs.s[3]) || !pco_ref_is_null(previous->srcs.s[4]) ||
       !pco_ref_is_null(previous->srcs.s[5]) || !pco_ref_is_null(previous->iss.is[5]) ||
       !pco_ref_is_null(clamp->srcs.s[4]) || !pco_ref_is_null(clamp->srcs.s[5]) ||
       !pco_ref_is_null(clamp->iss.is[0]) || clamp->instrs[PCO_OP_PHASE_2_PCK])
      return;

   pco_ref scale = products->dests.w[0];
   pco_ref constant = products->srcs.s[0];
   pco_ref carry = products->dests.w[1];
   const pco_instr *add = sum->instrs[PCO_OP_PHASE_1];
   if (!output_sat_temp(scale, 1) ||
       !pco_refs_are_equal(scale, products->srcs.s[1], true) ||
       !pco_ref_is_reg(constant) || pco_ref_is_idx_reg(constant) ||
       (pco_ref_get_reg_class(constant) != PCO_REG_CLASS_CONST &&
        pco_ref_get_reg_class(constant) != PCO_REG_CLASS_SHARED) ||
       !ref_src_map_valid(constant, PCO_IO_S3, NULL) ||
       !pco_refs_are_equal(carry, clamp->srcs.s[2], true) ||
       !internal_temp_alias(carry) || !add || add->op != PCO_OP_FMAD ||
       !group_io_is(add->src[2], PCO_IO_S5) ||
       !pco_refs_are_equal(carry, sum->srcs.s[5], true) ||
       !pco_refs_are_equal(carry, sum->dests.w[0], true) ||
       !group_io_is(products->iss.is[4], PCO_IO_FT0) ||
       !group_io_is(products->iss.is[5], PCO_IO_FT1) ||
       !plain_phase_mul(products->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
       !plain_phase_mul(products->instrs[PCO_OP_PHASE_1], PCO_IO_S3, PCO_IO_S4, PCO_IO_FT1) ||
       overlaps_temp(products->srcs.s[3], scale) ||
       overlaps_temp(products->srcs.s[4], scale))
      return;

   uint64_t scale_bit = BITFIELD64_BIT(scale.val);
   pco_igrp *crossed[] = { previous, clamp };
   for (unsigned i = 0; i < ARRAY_SIZE(crossed); ++i) {
      pco_igrp *group = crossed[i];
      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if ((reads | writes) & scale_bit)
         return;
   }
   for (unsigned s = 0; s < 5; ++s)
      if (internal_temp_alias(sum->srcs.s[s]))
         return;

   pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
   if (!pco_instr_get_phase2end(test))
      return;

   previous->hdr.oporg = PCO_OPORG_P0_P1;
   attach_phase1_mul(previous, scale, constant, scale);

   ralloc_free(clamp->instrs[PCO_OP_PHASE_1]);
   attach_phase1_mul(clamp, scratch, products->srcs.s[3], products->srcs.s[4]);
   clamp->srcs.s[5] = pco_zero;
   clamp->iss.is[0] = pco_ref_io(PCO_IO_S5);
   clamp->iss.is[2] = pco_ref_null();
   clamp->iss.is[4] = pco_ref_io(PCO_IO_FTE);
   test->src[1] = pco_ref_null();
   pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_GZERO);
   clamp->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
   add_movc_writeback(clamp, move, scratch, pco_ref_io(PCO_IO_FT1),
                      pco_ref_io(PCO_IO_FT1));
   clamp->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
   sum->srcs.s[5] = scratch;

   pco_block *block = products->parent_block;
   list_del(&products->link);
   ralloc_free(products);
   schedule_view_length_earlier(clamp, sum, scratch, carry);
   unsigned index = 0;
   pco_foreach_igrp_in_block (group, block)
      group->index = index++;
}

/* The clamp and the raw dot have the same bits under P0. The raw
 * dot can be dropped when its sole multiply only feeds that P0.
 */
static void reuse_positive_dot_for_masked_product(pco_igrp *clamp, pco_ref raw)
{
   pco_ref positive = clamp->dests.w[0];
   pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
   const pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   const pco_instr *zero = clamp->instrs[PCO_OP_PHASE_1];
   if (!output_sat_temp(positive, 1) || overlaps_temp(positive, raw) ||
       !movc_writes_full_word(move) ||
       !group_io_is(move->dest[0], PCO_IO_W0) ||
       !group_io_is(move->src[1], PCO_IO_FT0) ||
       !group_io_is(move->src[2], PCO_IO_IS4) ||
       !group_io_is(clamp->iss.is[4], PCO_IO_FT1) ||
       !test || test->op != PCO_OP_TST ||
       pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_tst_op_main(test) != PCO_TST_OP_MAIN_GREATER ||
       !pco_refs_are_equal(test->dest[1], pco_p0, true) ||
       !group_io_is(test->src[0], PCO_IO_IS1) ||
       !group_io_is(test->src[1], PCO_IO_IS2) ||
       !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(clamp->iss.is[2], PCO_IO_FT1) ||
       !zero || zero->op != PCO_OP_MBYP ||
       !group_io_is(zero->src[0], PCO_IO_S3) || pco_ref_has_mods_set(zero->src[0]) ||
       !pco_refs_are_equal(clamp->srcs.s[3], pco_zero, true))
      return;

   uint64_t raw_bit = BITFIELD64_BIT(raw.val);
   uint64_t positive_bit = BITFIELD64_BIT(positive.val);
   pco_igrp *product = NULL;
   unsigned raw_slot = 0;
   for (pco_igrp *group = pco_next_igrp(clamp); group; group = pco_next_igrp(group)) {
      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if (reads & raw_bit) {
         if (product)
            return;
         for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
            if (!overlaps_temp(group->srcs.s[s], raw))
               continue;
            if (product || s > 1 || !pco_refs_are_equal(group->srcs.s[s], raw, true))
               return;
            product = group;
            raw_slot = s;
         }
      }
      if (!product && ((writes & positive_bit) || group_writes_predicate(group)))
         return;
      /* Keep scanning for further reads even if a later write might kill raw. */
   }
   if (!product || product->hdr.cc != PCO_CC_E1_ZX || product->hdr.rpt != 1 ||
       (product->hdr.oporg != PCO_OPORG_P0 && product->hdr.oporg != PCO_OPORG_P0_P1) ||
       !group_io_is(product->iss.is[4], PCO_IO_FT0) ||
       !product->instrs[PCO_OP_PHASE_0] ||
       product->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FMUL)
      return;

   pco_ref scratch = product->dests.w[0];
   if (!output_sat_temp(scratch, 1) || overlaps_temp(scratch, positive) ||
       overlaps_temp(scratch, raw) || overlaps_temp(product->dests.w[1], scratch))
      return;
   uint64_t scratch_bit = BITFIELD64_BIT(scratch.val);
   bool original_predicate = !group_writes_predicate(product);
   bool has_consumer = false;
   for (pco_igrp *group = pco_next_igrp(product); group; group = pco_next_igrp(group)) {
      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if ((writes & scratch_bit) || ((reads & scratch_bit) &&
          (!original_predicate || group->hdr.cc != PCO_CC_E1_Z1)))
         return;
      has_consumer |= (reads & scratch_bit) != 0;
      original_predicate &= !group_writes_predicate(group);
   }
   if (!has_consumer || !ref_src_map_valid(positive, PCO_IO_S0 + raw_slot, NULL))
      return;

   product->srcs.s[raw_slot] = positive;
   move->dest[1] = pco_ref_null();
   move->src[3] = pco_ref_null();
   move->src[4] = pco_ref_null();
   clamp->iss.is[5] = pco_ref_null();
   clamp->dests.w[1] = pco_ref_null();
   clamp->hdr.w1p = false;
   clamp->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
   clamp->variant.iss = pco_igrp_iss_variant(clamp);
   fold_length_products_into_clamp(clamp, raw);
}

/* Keep the first two dot-product results internal if the last FMA
 * unconditionally restores the raw value through its second writeback.
 */
static void forward_dot_to_clamp(pco_igrp *first, unsigned temps, pco_ref internal)
{
   for (; first; first = pco_next_igrp(first)) {
      pco_igrp *add = pco_next_igrp(first);
      pco_igrp *last = add ? pco_next_igrp(add) : NULL;
      if (!last)
         return;
      if (!mask_prefix_group(first, temps) || !mask_prefix_group(add, temps) ||
          !mask_slice_group(last, temps) || last->hdr.rpt != 1 ||
          last->hdr.end || last->hdr.olchk ||
          first->hdr.oporg != PCO_OPORG_P0_P1 || add->hdr.oporg != PCO_OPORG_P0 ||
          last->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
          !group_io_is(first->iss.is[5], PCO_IO_FT1) ||
          !group_io_is(add->iss.is[4], PCO_IO_FT0))
         continue;

      pco_ref value = first->dests.w[1];
      const pco_instr *mul = first->instrs[PCO_OP_PHASE_1];
      const pco_instr *fma = add->instrs[PCO_OP_PHASE_0];
      const pco_instr *clamp_fma = last->instrs[PCO_OP_PHASE_0];
      const pco_instr *move = last->instrs[PCO_OP_PHASE_2_MOV];
      if (!output_sat_temp(value, 1) || !mul || mul->op != PCO_OP_FMUL ||
          !fma || fma->op != PCO_OP_FMAD || !clamp_fma || clamp_fma->op != PCO_OP_FMAD ||
          !pco_refs_are_equal(add->dests.w[0], value, true) ||
          !pco_refs_are_equal(last->dests.w[1], value, true) ||
          !pco_refs_are_equal(add->srcs.s[2], value, true) ||
          !pco_refs_are_equal(last->srcs.s[2], value, true) ||
          !move || move->op != PCO_OP_MOVC ||
          !group_io_is(move->dest[1], PCO_IO_W1) ||
          (move->dest[1].elem && move->dest[1].elem != 0xf) ||
          !group_io_is(move->src[3], PCO_IO_FT0) ||
          !group_io_is(move->src[4], PCO_IO_IS5) ||
          !group_io_is(last->iss.is[5], PCO_IO_FT0) ||
          overlaps_temp(first->dests.w[0], value) ||
          overlaps_temp(last->dests.w[0], value))
         continue;

      uint64_t bit = BITFIELD64_BIT(value.val);
      if (group_temp_mask(first->srcs.s, ARRAY_SIZE(first->srcs.s)) & bit)
         continue;
      bool exclusive = true;
      for (unsigned s = 0; s < ARRAY_SIZE(add->srcs.s); ++s)
         if (s != 2 && (overlaps_temp(add->srcs.s[s], value) ||
                        overlaps_temp(last->srcs.s[s], value)))
            exclusive = false;
      if (!exclusive)
         continue;

      first->dests.w[1] = internal;
      add->srcs.s[2] = internal;
      add->dests.w[0] = internal;
      last->srcs.s[2] = internal;
      reuse_positive_dot_for_masked_product(last, value);
      return;
   }
}

/* Move a short reciprocal to INTL0 and put the independent product in
 * its vacated TEMP. The final pair restores both original destinations.
 */
static void rotate_reciprocal_dot_slots(pco_igrp *rsq, unsigned temps,
                                       pco_ref internal)
{
   pco_ref recip = rsq->dests.w[0];
   if (!output_sat_temp(recip, 1) || !ref_src_map_valid(recip, PCO_IO_S2, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S1, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S4, NULL))
      return;

   pco_igrp *steps[3];
   static const unsigned reciprocal_reads[] = {
      BITFIELD_BIT(1) | BITFIELD_BIT(4), BITFIELD_BIT(1), BITFIELD_BIT(4)
   };
   pco_igrp *group = rsq;
   for (unsigned i = 0; i < ARRAY_SIZE(steps); ++i) {
      group = pco_next_igrp(group);
      if (!group || !internal_temp_group_safe(group, temps) ||
          group->hdr.cc != PCO_CC_E1_ZX || group->hdr.rpt != 1 ||
          group->hdr.end || group->hdr.olchk ||
          group->hdr.oporg != PCO_OPORG_P0_P1 ||
          !group->hdr.w0p || !group->hdr.w1p)
         return;
      const pco_instr *p0 = group->instrs[PCO_OP_PHASE_0];
      const pco_instr *p1 = group->instrs[PCO_OP_PHASE_1];
      if (!p0 || !p1 || p0->op != (i < 2 ? PCO_OP_FMUL : PCO_OP_FMAD) ||
          p1->op != PCO_OP_FMUL ||
          !group_io_is(group->iss.is[4], PCO_IO_FT0) ||
          !group_io_is(group->iss.is[5], PCO_IO_FT1))
         return;

      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         pco_ref ref = group->srcs.s[s];
         if ((reciprocal_reads[i] & BITFIELD_BIT(s)) ?
             !pco_refs_are_equal(ref, recip, true) : overlaps_temp(ref, recip))
            return;
         if ((i == 2 && s == 2) ?
             !pco_refs_are_equal(ref, internal, true) : internal_temp_alias(ref))
            return;
      }
      for (unsigned w = 0; w < ARRAY_SIZE(group->dests.w); ++w) {
         pco_ref ref = group->dests.w[w];
         if ((i == 2 && w == 1) ?
             !pco_refs_are_equal(ref, recip, true) : overlaps_temp(ref, recip))
            return;
         if (((i == 1 && w == 1) || (i == 2 && w == 0)) ?
             !pco_refs_are_equal(ref, internal, true) : internal_temp_alias(ref))
            return;
      }
      steps[i] = group;
   }

   rsq->dests.w[0] = internal;
   steps[0]->srcs.s[1] = internal;
   steps[0]->srcs.s[4] = internal;
   steps[1]->srcs.s[1] = internal;
   steps[1]->dests.w[1] = recip;
   steps[2]->srcs.s[2] = recip;
   steps[2]->srcs.s[4] = internal;
}

/* Issue two independent scalar operations immediately after the RSQ.
 * The dependent products still read the reciprocal before INTL0 is reused.
 */
static void fill_initial_rsq_latency_slot(pco_igrp *rsq, unsigned temps,
                                          pco_ref internal)
{
   pco_igrp *products = pco_next_igrp(rsq);
   pco_igrp *prep = products ? pco_next_igrp(products) : NULL;
   pco_igrp *partial = prep ? pco_next_igrp(prep) : NULL;
   if (!partial || !pco_refs_are_equal(rsq->dests.w[0], internal, true))
      return;

   pco_igrp *steps[] = { products, prep, partial };
   for (unsigned i = 0; i < ARRAY_SIZE(steps); ++i) {
      pco_igrp *group = steps[i];
      if (!internal_temp_group_safe(group, temps) ||
          group->hdr.cc != PCO_CC_E1_ZX || group->hdr.rpt != 1 ||
          group->hdr.end || group->hdr.olchk ||
          group->hdr.oporg != PCO_OPORG_P0_P1 ||
          !group->hdr.w0p || !group->hdr.w1p ||
          !group_io_is(group->iss.is[4], PCO_IO_FT0) ||
          !group_io_is(group->iss.is[5], PCO_IO_FT1))
         return;
      const pco_instr *p0 = group->instrs[PCO_OP_PHASE_0];
      const pco_instr *p1 = group->instrs[PCO_OP_PHASE_1];
      if (!p0 || !p1 || p0->op != (i ? PCO_OP_FMAD : PCO_OP_FMUL) ||
          p1->op != PCO_OP_FMUL || !group_io_is(p1->src[0], PCO_IO_S3) ||
          !group_io_is(p1->src[1], PCO_IO_S4) ||
          !pco_ref_is_null(group->srcs.s[5]) ||
          !output_sat_temp(group->dests.w[1], 1))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         bool reads_rsq = (!i && (s == 1 || s == 4)) || (i == 1 && s == 4);
         pco_ref ref = group->srcs.s[s];
         if (reads_rsq) {
            if (!pco_refs_are_equal(ref, internal, true))
               return;
         } else if (!pco_ref_is_null(ref) &&
                    (!pco_ref_is_reg(ref) ||
                     (pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP &&
                      pco_ref_get_reg_class(ref) != PCO_REG_CLASS_SHARED &&
                      pco_ref_get_reg_class(ref) != PCO_REG_CLASS_CONST))) {
            return;
         }
      }
      if (i == 2 ? !pco_refs_are_equal(group->dests.w[0], internal, true) :
                   !output_sat_temp(group->dests.w[0], 1))
         return;
   }

   uint64_t products_reads = group_temp_mask(products->srcs.s, 5);
   uint64_t products_writes = group_temp_mask(products->dests.w, 2);
   uint64_t prep_reads = group_temp_mask(prep->srcs.s, 3);
   uint64_t prep_writes = group_temp_mask(prep->dests.w, 1);
   uint64_t square_reads = group_temp_mask(&partial->srcs.s[3], 2);
   uint64_t square_writes = group_temp_mask(&partial->dests.w[1], 1);
   uint64_t delayed_reads = group_temp_mask(&prep->srcs.s[3], 2);
   uint64_t delayed_writes = group_temp_mask(&prep->dests.w[1], 1);
   uint64_t partial_reads = group_temp_mask(partial->srcs.s, 3);
   if ((products_writes & (prep_reads | square_reads | prep_writes | square_writes)) ||
       (products_reads & (prep_writes | square_writes)) ||
       (prep_writes & (square_reads | square_writes)) ||
       (prep_reads & square_writes) ||
       (delayed_writes & (square_reads | square_writes | partial_reads)) ||
       (delayed_reads & square_writes))
      return;

   pco_instr *delayed = prep->instrs[PCO_OP_PHASE_1];
   pco_instr *square = partial->instrs[PCO_OP_PHASE_1];
   prep->instrs[PCO_OP_PHASE_1] = square;
   partial->instrs[PCO_OP_PHASE_1] = delayed;
   square->parent_igrp = prep;
   delayed->parent_igrp = partial;
   ralloc_steal(prep, square);
   ralloc_steal(partial, delayed);
   SWAP(prep->variant.instr[PCO_OP_PHASE_1], partial->variant.instr[PCO_OP_PHASE_1]);
   SWAP(prep->enc.len.instrs[PCO_OP_PHASE_1], partial->enc.len.instrs[PCO_OP_PHASE_1]);
   SWAP(prep->srcs.s[3], partial->srcs.s[3]);
   SWAP(prep->srcs.s[4], partial->srcs.s[4]);
   SWAP(prep->dests.w[1], partial->dests.w[1]);
   list_del(&prep->link);
   list_addtail(&prep->link, &products->link);
   SWAP(prep->index, products->index);
}

/* Move only the synchronous product/add/add input of an initial reciprocal
 * square root to INTL0. The FRSQ writes the original TEMP, so no internal
 * value crosses interpolation, a control edge, or the rest of the shader.
 */
static void promote_initial_length_accumulator(pco_igrp *last, pco_igrp *clamp_select,
                                              unsigned *offset_bytes)
{
   pco_func *func = last->parent_func;
   pco_common_data *common = &func->parent_shader->data.common;
   unsigned temps = func->temps;
   if (!temps || temps > 64 || common->interns || common->spilled_temps)
      return;
   pco_block *block = last->parent_block;
   pco_igrp *first = pco_first_igrp(block);
   if (first->hdr.alutype != PCO_ALUTYPE_CONTROL ||
       !internal_temp_group_safe(first, temps))
      return;
   first = pco_next_igrp(first);
   if (!first || !mask_prefix_group(first, temps))
      return;
   pco_ref accum = first->dests.w[0];
   if (!output_sat_temp(accum, 1))
      return;
   uint64_t bit = BITFIELD64_BIT(accum.val);

   pco_igrp *steps[3];
   pco_igrp *group = first;
   for (unsigned n = 0; n < ARRAY_SIZE(steps); ++n, group = pco_next_igrp(group)) {
      if (!group || !mask_prefix_group(group, temps) ||
          (group->hdr.oporg != PCO_OPORG_P0 && group->hdr.oporg != PCO_OPORG_P0_P1) ||
          !pco_refs_are_equal(group->dests.w[0], accum, true) ||
          overlaps_temp(group->dests.w[1], accum) ||
          !group_io_is(group->iss.is[4], PCO_IO_FT0))
         return;
      const pco_instr *op = group->instrs[PCO_OP_PHASE_0];
      if (!op || op->op != (n ? PCO_OP_FMAD : PCO_OP_FMUL) ||
          (n && (pco_instr_get_lp(op) ||
                 !pco_refs_are_equal(group->srcs.s[2], accum, true))))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
         if (!(n && s == 2) && overlaps_temp(group->srcs.s[s], accum))
            return;
      steps[n] = group;
   }

   if (!group || !mask_prefix_group(group, temps) ||
       group->hdr.oporg != PCO_OPORG_P0 ||
       !pco_ref_is_null(group->dests.w[1]) ||
       !pco_refs_are_equal(group->dests.w[0], accum, true) ||
       !pco_refs_are_equal(group->srcs.s[0], accum, true) ||
       !group->instrs[PCO_OP_PHASE_0] || group->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FRSQ)
      return;
   if (group_temp_mask(group->srcs.s + 1, ARRAY_SIZE(group->srcs.s) - 1) & bit)
      return;

   /* Ensure no instruction in this block already uses an internal slot. */
   pco_foreach_igrp_in_block (check, block) {
      if (!internal_temp_group_safe(check, temps))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(check->srcs.s); ++s)
         if (internal_temp_alias(check->srcs.s[s]))
            return;
      for (unsigned d = 0; d < ARRAY_SIZE(check->dests.w); ++d)
         if (internal_temp_alias(check->dests.w[d]))
            return;
   }

   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   for (unsigned n = 0; n < ARRAY_SIZE(steps); ++n) {
      steps[n]->dests.w[0] = internal;
      if (n)
         steps[n]->srcs.s[2] = internal;
   }
   group->srcs.s[0] = internal;
   pco_igrp *next_rsq =
      promote_following_length_accumulator(pco_next_igrp(group), temps, internal);
   forward_short_internal_rsq(group, temps, internal);
   forward_predicated_power(pco_next_igrp(group), temps, internal, clamp_select);
   promote_p1_length_accumulator(pco_next_igrp(group), temps, internal);
   forward_dot_to_clamp(pco_next_igrp(group), temps, internal);
   forward_reflection_scale(clamp_select, temps, internal);
   if (next_rsq)
      rotate_reciprocal_dot_slots(next_rsq, temps, internal);
   fill_initial_rsq_latency_slot(group, temps, internal);
   common->interns = 1;
   recalculate_group_layout(block, offset_bytes);
}

static bool terminal_f16_pack(pco_igrp *group, unsigned temps)
{
   if (!group || !mask_slice_group(group, temps) || group->hdr.rpt != 2)
      return false;
   const pco_instr *pack = group->instrs[PCO_OP_PHASE_2_PCK];
   return pack && pack->op == PCO_OP_PCK &&
          pco_instr_get_pck_fmt(pack) == PCO_PCK_FMT_F16F16;
}

static void add_movc_writeback(pco_igrp *group, pco_instr *move,
                               pco_ref dest, pco_ref on_true, pco_ref on_false)
{
   move->dest[1] = pco_ref_io(PCO_IO_W1);
   move->src[3] = on_true;
   move->src[4] = pco_ref_io(PCO_IO_IS5);
   group->iss.is[5] = on_false;
   group->dests.w[1] = dest;
   group->hdr.w1p = true;
   group->variant.iss = pco_igrp_iss_variant(group);
}

/* Give each of the two adjacent color selections a second writeback.
 * One repeats its exact selected bits and one supplies the existing +1.
 * This removes the paired copy immediately before the final output packs.
 */
static void fold_terminal_color_copy(pco_igrp *last, unsigned *offset_bytes)
{
   unsigned temps = last->parent_func->temps;
   if (!temps || temps > 64 || !terminal_f16_pack(last, temps))
      return;
   pco_igrp *pack = pco_prev_igrp(last);
   if (!terminal_f16_pack(pack, temps))
      return;
   pco_igrp *copy = pco_prev_igrp(pack);
   if (!copy || !mask_prefix_group(copy, temps) ||
       copy->hdr.oporg != PCO_OPORG_P0 || !copy->hdr.w0p || !copy->hdr.w1p ||
       !pco_refs_are_equal(copy->srcs.s[2], pco_fone, true) ||
       !group_io_is(copy->iss.is[0], PCO_IO_S2) ||
       !group_io_is(copy->iss.is[4], PCO_IO_FTE) ||
       !group_io_is(copy->iss.is[5], PCO_IO_FT0))
      return;
   const pco_instr *bypass = copy->instrs[PCO_OP_PHASE_0];
   if (!bypass || bypass->op != PCO_OP_MBYP ||
       !group_io_is(bypass->dest[0], PCO_IO_FT0) ||
       !group_io_is(bypass->src[0], PCO_IO_S0) ||
       pco_ref_has_mods_set(bypass->src[0]))
      return;

   pco_igrp *late = pco_prev_igrp(copy);
   pco_igrp *early = late ? pco_prev_igrp(late) : NULL;
   if (!early || !mask_prefix_group(early, temps) ||
       !mask_prefix_group(late, temps) || early->hdr.w1p || late->hdr.w1p ||
       !early->hdr.w0p || !late->hdr.w0p ||
       !pco_ref_is_null(early->iss.is[5]) || !pco_ref_is_null(late->iss.is[5]) ||
       !pco_refs_are_equal(early->dests.w[0], copy->srcs.s[0], true) ||
       late->instrs[PCO_OP_PHASE_2_PCK])
      return;
   pco_instr *early_move = early->instrs[PCO_OP_PHASE_2_MOV];
   pco_instr *late_move = late->instrs[PCO_OP_PHASE_2_MOV];
   pco_instr *late_test = late->instrs[PCO_OP_PHASE_2_TST];
   if (!movc_writes_full_word(early_move) || !movc_writes_full_word(late_move) ||
       !late_test || late_test->op != PCO_OP_TST ||
       !group_io_is(early_move->dest[0], PCO_IO_W0) ||
       !group_io_is(late_move->dest[0], PCO_IO_W0) ||
       !group_io_is(early_move->src[2], PCO_IO_IS4) ||
       group_io_is(late_move->src[1], PCO_IO_FT2) ||
       group_io_is(late->iss.is[4], PCO_IO_FT2))
      return;

   pco_ref one = copy->dests.w[0];
   pco_ref duplicate = copy->dests.w[1];
   if (!output_sat_temp(one, 1) || !output_sat_temp(duplicate, 1) ||
       overlaps_temp(one, duplicate))
      return;
   uint64_t writes = BITFIELD64_BIT(one.val) | BITFIELD64_BIT(duplicate.val);
   for (pco_igrp *group = early; group != copy; group = pco_next_igrp(group)) {
      if ((group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) |
           group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w))) & writes)
         return;
   }

   add_movc_writeback(early, early_move, duplicate, early_move->src[1], early->iss.is[4]);
   pco_ref ft2 = pco_ref_io(PCO_IO_FT2);
   pco_instr *constant = pco_pck_(late->parent_func, ft2, pco_ref_null(),
                                 .pck_fmt = PCO_PCK_FMT_ONE);
   constant->phase = PCO_OP_PHASE_2_PCK;
   constant->parent_igrp = late;
   ralloc_steal(late, constant);
   late->instrs[PCO_OP_PHASE_2_PCK] = constant;
   late->variant.instr[PCO_OP_PHASE_2_PCK].main = pco_pck_variant(constant);
   /* Match existing TST/PCK/MOVC groups, with PCK active in phase 2. */
   pco_instr_set_phase2end(late_test, false);
   late->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(late_test);
   add_movc_writeback(late, late_move, one, ft2, ft2);
   pco_block *block = copy->parent_block;
   list_del(&copy->link);
   ralloc_free(copy);
   unsigned index = 0;
   pco_foreach_igrp_in_block (group, block)
      group->index = index++;
   recalculate_group_layout(block, offset_bytes);
}

/* Every use of the selected result must interpret it as a scalar Boolean. */
static bool only_used_for_zero_test(pco_igrp *select, unsigned temps)
{
   pco_ref value = select->dests.w[0];
   if (!output_sat_temp(value, 1))
      return false;
   for (pco_igrp *group = pco_next_igrp(select); group; group = pco_next_igrp(group)) {
      if (!mask_slice_group(group, temps))
         return false;
      bool tested = false;
      pco_foreach_phase_in_igrp (group, phase) {
         pco_instr *instr = group->instrs[phase];
         pco_foreach_instr_src (src, instr) {
            if (!overlaps_temp(group_source_reg(group, *src), value))
               continue;
            if (instr->op != PCO_OP_TST || src != instr->src ||
                pco_ref_has_mods_set(*src) ||
                pco_instr_get_tst_type_main(instr) != PCO_TST_TYPE_MAIN_U32 ||
                pco_instr_get_tst_op_main(instr) != PCO_TST_OP_MAIN_ZERO ||
                !pco_ref_is_null(instr->src[1]))
               return false;
            tested = true;
         }
      }
      /* Reject an input slot whose use the routing above did not explain. */
      if ((group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) &
           BITFIELD64_BIT(value.val)) && !tested)
         return false;
      if (group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w)) &
          BITFIELD64_BIT(value.val))
         break;
   }
   return true;
}

/* The clamp's result is already +0 when P0 is false. Keeping the final
 * mask in that register lets those lanes skip the multiply and comparison.
 * This also requires that the old destination only feeds exact zero tests.
 */
static bool predicate_clamped_mask_select(pco_igrp *select, pco_ref mask,
                                          unsigned temps)
{
   pco_ref old = select->dests.w[0];
   const pco_instr *mul = select->instrs[PCO_OP_PHASE_0];
   const pco_instr *bypass = select->instrs[PCO_OP_PHASE_1];
   const pco_instr *test = select->instrs[PCO_OP_PHASE_2_TST];
   if (overlaps_temp(old, mask) || select->hdr.end || select->hdr.olchk ||
       !mul || mul->op != PCO_OP_FMUL || !bypass || bypass->op != PCO_OP_MBYP ||
       !test || test->op != PCO_OP_TST || !pco_ref_is_null(test->dest[1]))
      return false;

   uint64_t mask_bit = BITFIELD64_BIT(mask.val);
   uint64_t old_bit = BITFIELD64_BIT(old.val);
   bool old_live = true;
   for (pco_igrp *group = pco_next_igrp(select); group; group = pco_next_igrp(group)) {
      if (!mask_slice_group(group, temps))
         return false;
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      if ((reads | writes) & mask_bit)
         return false;
      if (!old_live)
         continue;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         pco_ref src = group->srcs.s[s];
         if (overlaps_temp(src, old) &&
             (pco_ref_has_mods_set(src) || !pco_refs_are_equal(src, old, true)))
            return false;
      }
      old_live = !(writes & old_bit);
   }

   select->hdr.cc = PCO_CC_E1_Z1;
   select->dests.w[0] = mask;
   for (pco_igrp *group = pco_next_igrp(select); group; group = pco_next_igrp(group)) {
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
         if (pco_refs_are_equal(group->srcs.s[s], old, true))
            group->srcs.s[s] = mask;
      if (group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w)) & old_bit)
         break;
   }
   return true;
}

/* MAX(+0,x) can supply both the existing clamp value and the same predicate
 * as an ordered 0<x test. Its positive result is interchangeable with the
 * comparison mask only along a chain of zero selections and Boolean tests. */
static pco_igrp *reuse_clamp_predicate(pco_igrp *cmp, unsigned *offset_bytes)
{
   if (!cmp)
      return NULL;
   unsigned temps = cmp->parent_func->temps;
   pco_ref mask = cmp->dests.w[0], raw = cmp->srcs.s[3];
   if (!temps || temps > 64 || !output_sat_temp(mask, 1) ||
       !output_sat_temp(raw, 1) || mask.val >= temps || raw.val >= temps ||
       !pco_refs_are_equal(cmp->srcs.s[0], pco_zero, true))
      return NULL;
   const pco_instr *test = cmp->instrs[PCO_OP_PHASE_2_TST];
   if (!test || test->op != PCO_OP_TST ||
       pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_tst_op_main(test) != PCO_TST_OP_MAIN_LESS)
      return NULL;

   uint64_t mask_bit = BITFIELD64_BIT(mask.val);
   pco_igrp *select = NULL;
   for (pco_igrp *group = pco_next_igrp(cmp); group; group = pco_next_igrp(group)) {
      if (!internal_temp_group_safe(group, temps))
         return NULL;
      for (unsigned i = 0; i < ARRAY_SIZE(group->srcs.s); ++i)
         if (internal_temp_alias(group->srcs.s[i]) || internal_temp_span(group->srcs.s[i], temps))
            return NULL;
      for (unsigned i = 0; i < ARRAY_SIZE(group->dests.w); ++i)
         if (internal_temp_alias(group->dests.w[i]) || internal_temp_span(group->dests.w[i], temps))
            return NULL;
      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      if (reads & mask_bit) {
         if (select || !pco_refs_are_equal(group->srcs.s[4], mask, true) ||
             (group_temp_mask(group->srcs.s, 4) & mask_bit) ||
             overlaps_temp(group->srcs.s[5], mask))
            return NULL;
         select = group;
      }
      if (group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w)) & mask_bit)
         break;
   }
   if (!select || !mask_slice_group(select, temps) || select->hdr.rpt != 1 ||
       !pco_ref_is_null(select->dests.w[1]))
      return NULL;
   pco_instr *zero = select->instrs[PCO_OP_PHASE_2_PCK];
   pco_instr *move = select->instrs[PCO_OP_PHASE_2_MOV];
   if (!zero || zero->op != PCO_OP_PCK || pco_instr_get_pck_fmt(zero) != PCO_PCK_FMT_ZERO ||
       !movc_writes_full_word(move) ||
       !group_io_is(select->iss.is[0], PCO_IO_S4) ||
       !group_io_is(select->iss.is[4], PCO_IO_FT2) ||
       !group_io_is(move->src[1], PCO_IO_FTE) || !group_io_is(move->src[2], PCO_IO_IS4) ||
       !only_used_for_zero_test(select, temps))
      return NULL;
   pco_foreach_phase_in_igrp (select, phase) {
      pco_instr *instr = select->instrs[phase];
      pco_foreach_instr_src (src, instr)
         if (overlaps_temp(group_source_reg(select, *src), mask) &&
             (instr != move || src != &move->src[1]))
            return NULL;
   }

   uint64_t raw_bit = BITFIELD64_BIT(raw.val);
   uint64_t guarded = mask_bit | raw_bit;
   pco_igrp *clobber = NULL;
   bool multi_clobber = false;
   for (pco_igrp *group = pco_prev_igrp(cmp); group; group = pco_prev_igrp(group)) {
      if (!mask_prefix_group(group, temps))
         return NULL;
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if (!(writes & guarded))
         continue;
      if (!(writes & raw_bit)) {
         if (clobber)
            multi_clobber = true;
         else
            clobber = group;
         continue;
      }
      pco_instr *clamp = group->instrs[PCO_OP_PHASE_2_TST];
      pco_instr *write = group->instrs[PCO_OP_PHASE_2_MOV];
      if (!pco_refs_are_equal(group->dests.w[0], mask, true) ||
          !pco_refs_are_equal(group->dests.w[1], raw, true) ||
          !pco_refs_are_equal(group->srcs.s[3], pco_zero, true) ||
          !clamp || clamp->op != PCO_OP_TST || !pco_ref_is_null(clamp->dest[1]) ||
          pco_instr_get_tst_type_main(clamp) != PCO_TST_TYPE_MAIN_F32 ||
          pco_instr_get_tst_op_main(clamp) != PCO_TST_OP_MAIN_GREATER ||
          !group_io_is(clamp->src[0], PCO_IO_IS1) || !group_io_is(clamp->src[1], PCO_IO_IS2) ||
          !group_io_is(group->iss.is[1], PCO_IO_FT0) || !group_io_is(group->iss.is[2], PCO_IO_FT1) ||
          !group_io_is(group->iss.is[4], PCO_IO_FT1) || !group_io_is(group->iss.is[5], PCO_IO_FT0) ||
          !movc_writes_full_word(write) ||
          !group_io_is(write->src[1], PCO_IO_FT0) ||
          !group_io_is(write->src[2], PCO_IO_IS4) || !group_io_is(write->src[3], PCO_IO_FT0) ||
          !group_io_is(write->src[4], PCO_IO_IS5))
         return NULL;
      pco_instr *bypass = group->instrs[PCO_OP_PHASE_1];
      if (!bypass || bypass->op != PCO_OP_MBYP ||
          !group_io_is(bypass->src[0], PCO_IO_S3) || pco_ref_has_mods_set(bypass->src[0]))
         return NULL;

      if (clobber) {
         if (multi_clobber || temps >= 64)
            return NULL;
         /* Evict a single intervening overwrite of mask whose web dies before
          * cmp unconditionally rewrites mask, restoring the clamped value to
          * select; post-grouping compact_temps reclaims the temporary slot.
          */
         if (clobber->instrs[PCO_OP_PHASE_2_MOV] &&
             !movc_writes_full_word(clobber->instrs[PCO_OP_PHASE_2_MOV]))
            return NULL;
         unsigned clobber_w = ARRAY_SIZE(clobber->dests.w);
         for (unsigned w = 0; w < ARRAY_SIZE(clobber->dests.w); ++w) {
            if (!overlaps_temp(clobber->dests.w[w], mask))
               continue;
            if (clobber_w < ARRAY_SIZE(clobber->dests.w) ||
                !pco_refs_are_equal(clobber->dests.w[w], mask, true))
               return NULL;
            clobber_w = w;
         }
         if (clobber_w >= ARRAY_SIZE(clobber->dests.w))
            return NULL;
         pco_foreach_instr_in_igrp (op, clobber) {
            pco_foreach_instr_dest (dst, op)
               if (overlaps_temp(*dst, mask))
                  return NULL;
         }
         pco_ref fresh = pco_ref_hwreg(temps, PCO_REG_CLASS_TEMP);
         if (pco_map_reg_index_bits(fresh) > 8)
            return NULL;
         for (pco_igrp *u = pco_next_igrp(clobber); u != cmp; u = pco_next_igrp(u)) {
            for (unsigned s = 0; s < ARRAY_SIZE(u->srcs.s); ++s) {
               if (!overlaps_temp(u->srcs.s[s], mask))
                  continue;
               if (!pco_refs_are_equal(u->srcs.s[s], mask, true) ||
                   !ref_src_map_valid(fresh, PCO_IO_S0 + s, NULL))
                  return NULL;
            }
            pco_foreach_instr_in_igrp (op, u) {
               pco_foreach_instr_src (src, op)
                  if (overlaps_temp(*src, mask))
                     return NULL;
               pco_foreach_instr_dest (dst, op)
                  if (overlaps_temp(*dst, mask))
                     return NULL;
            }
         }
         clobber->dests.w[clobber_w] = fresh;
         for (pco_igrp *u = pco_next_igrp(clobber); u != cmp; u = pco_next_igrp(u)) {
            for (unsigned s = 0; s < ARRAY_SIZE(u->srcs.s); ++s)
               if (pco_refs_are_equal(u->srcs.s[s], mask, true))
                  u->srcs.s[s] = fresh;
         }
         cmp->parent_func->temps = temps + 1;
         cmp->parent_func->parent_shader->data.common.temps =
            MAX2(cmp->parent_func->parent_shader->data.common.temps, temps + 1);
      }

      clamp->dest[1] = pco_p0;
      pco_block *block = cmp->parent_block;
      list_del(&cmp->link);
      ralloc_free(cmp);
      unsigned index = 0;
      pco_foreach_igrp_in_block (ordered, block)
         ordered->index = index++;
      recalculate_group_layout(block, offset_bytes);
      return select;
   }
   return NULL;
}

static bool terminal_half_pair(pco_igrp *pack, pco_ref lo, pco_ref hi,
                               unsigned temps)
{
   return terminal_f16_pack(pack, temps) && pack->hdr.olchk &&
          pack->hdr.oporg == PCO_OPORG_P2 && pack->hdr.w0p && !pack->hdr.w1p &&
          output_sat_temp(lo, 1) && output_sat_temp(hi, 1) &&
          lo.val + 1 == hi.val &&
          pco_refs_are_equal(pack->srcs.s[2], pco_ref_chans(lo, 2), true) &&
          group_io_is(pack->iss.is[0], PCO_IO_S2) &&
          group_io_is(pack->iss.is[3], PCO_IO_FTE) &&
          group_io_is(pack->iss.is[4], PCO_IO_FT2) &&
          pco_ref_is_reg(pack->dests.w[0]) &&
          pco_ref_get_reg_class(pack->dests.w[0]) == PCO_REG_CLASS_PIXOUT;
}

static bool terminal_zero_test(pco_instr *test)
{
   return test && test->op == PCO_OP_TST &&
          pco_instr_get_tst_type_main(test) == PCO_TST_TYPE_MAIN_U32 &&
          pco_instr_get_tst_op_main(test) == PCO_TST_OP_MAIN_ZERO &&
          group_io_is(test->src[0], PCO_IO_IS1) &&
          pco_ref_is_null(test->src[1]) && pco_ref_is_null(test->dest[1]);
}

/* The terminal threshold is already gated by the positive power mask.
 * Updating P0 there gives the final color predicate. The earlier full
 * write supplies base green when the final FMA is skipped.
 */
static void predicate_packed_green(pco_igrp *select, pco_igrp *green,
                                   unsigned temps)
{
   pco_instr *threshold = select->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *fma = green->instrs[PCO_OP_PHASE_0];
   pco_instr *bypass = green->instrs[PCO_OP_PHASE_1];
   pco_instr *move = green->instrs[PCO_OP_PHASE_2_MOV];
   pco_ref base = green->srcs.s[1];
   pco_ref output = green->dests.w[0];
   if (!threshold || threshold->op != PCO_OP_TST ||
       !pco_ref_is_null(threshold->dest[1]) ||
       !fma || fma->op != PCO_OP_FMAD ||
       !group_io_is(fma->dest[0], PCO_IO_FT0) ||
       !group_io_is(fma->src[1], PCO_IO_S1) ||
       !bypass || bypass->op != PCO_OP_MBYP ||
       !group_io_is(bypass->src[0], PCO_IO_S3) ||
       pco_ref_has_mods_set(bypass->src[0]) ||
       !pco_refs_are_equal(green->srcs.s[3], base, true) ||
       !output_sat_temp(base, 1) || overlaps_temp(base, output) ||
       !group_io_is(green->iss.is[4], PCO_IO_FT0) ||
       !movc_writes_full_word(move) ||
       !group_io_is(move->src[1], PCO_IO_FT1) ||
       !group_io_is(move->src[2], PCO_IO_IS4))
      return;

   pco_igrp *producer = NULL;
   uint64_t base_bit = BITFIELD64_BIT(base.val);
   uint64_t output_bit = BITFIELD64_BIT(output.val);
   unsigned crossed = 0;
   for (pco_igrp *group = select; group && crossed++ < 12;
        group = pco_prev_igrp(group)) {
      if (group->hdr.alutype != PCO_ALUTYPE_MAIN ||
          !internal_temp_group_safe(group, temps))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
         if (pco_ref_is_idx_reg(group->srcs.s[s]))
            return;
      for (unsigned w = 0; w < ARRAY_SIZE(group->dests.w); ++w)
         if (pco_ref_is_idx_reg(group->dests.w[w]))
            return;

      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if ((reads | writes) & output_bit)
         return;
      if (writes & base_bit) {
         if (!mask_prefix_group(group, temps) ||
             !pco_refs_are_equal(group->dests.w[0], base, true) ||
             !pco_ref_is_null(group->dests.w[1]) ||
             !movc_writes_full_word(group->instrs[PCO_OP_PHASE_2_MOV]))
            return;
         producer = group;
         break;
      }
      if (reads & base_bit)
         return;
   }
   if (!producer)
      return;

   pco_igrp *rg = pco_next_igrp(green);
   pco_igrp *ba = rg ? pco_next_igrp(rg) : NULL;
   if (!ba || pco_next_igrp(ba) ||
       (group_temp_mask(rg->srcs.s, ARRAY_SIZE(rg->srcs.s)) & base_bit) ||
       (group_temp_mask(ba->srcs.s, ARRAY_SIZE(ba->srcs.s)) & base_bit))
      return;

   producer->dests.w[0] = output;
   threshold->dest[1] = pco_p0;
   select->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(threshold);
   green->hdr.oporg = PCO_OPORG_P0;
   green->hdr.cc = PCO_CC_E1_Z1;
   green->srcs.s[1] = output;
   green->srcs.s[3] = pco_ref_null();
   green->srcs.s[4] = pco_ref_null();
   green->iss.is[0] = pco_ref_null();
   green->iss.is[1] = pco_ref_null();
   const enum pco_op_phase removed[] = {
      PCO_OP_PHASE_1, PCO_OP_PHASE_2_TST, PCO_OP_PHASE_2_MOV,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(removed); ++i) {
      enum pco_op_phase phase = removed[i];
      ralloc_free(green->instrs[phase]);
      green->instrs[phase] = NULL;
      green->enc.len.instrs[phase] = 0;
   }
   green->variant.iss = pco_igrp_iss_variant(green);
}

/* If R and B use the same literal zero-select and A is one, select
 * the packed BA word directly. The preceding masked threshold can
 * leave the exact selected R value in its existing mask register.
 */
static pco_igrp *fold_packed_blue_alpha(pco_igrp *last, pco_igrp *select,
                                       unsigned *offset_bytes)
{
   if (!select || select->hdr.cc != PCO_CC_E1_Z1 ||
       select->hdr.oporg != PCO_OPORG_P0_P1_P2 || select->hdr.rpt != 1 ||
       select->hdr.olchk || select->hdr.end || select->hdr.w1p ||
       fegetround() != FE_TONEAREST)
      return NULL;

   pco_func *func = last->parent_func;
   pco_shader *shader = func->parent_shader;
   unsigned temps = func->temps;
   if (!output_sat_fp_allowed(shader) || !temps || temps > 64 ||
       !only_used_for_zero_test(select, temps))
      return NULL;

   pco_ref mask = select->dests.w[0];
   pco_igrp *red = pco_next_igrp(select);
   pco_igrp *green = red ? pco_next_igrp(red) : NULL;
   pco_igrp *rg = green ? pco_next_igrp(green) : NULL;
   if (!rg || pco_next_igrp(rg) != last ||
       !mask_prefix_group(red, temps) || !mask_prefix_group(green, temps) ||
       red->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       green->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       !red->hdr.w0p || !red->hdr.w1p || !green->hdr.w0p || !green->hdr.w1p ||
       rg->hdr.end || !last->hdr.end ||
       !terminal_half_pair(rg, red->dests.w[0], green->dests.w[0], temps) ||
       !terminal_half_pair(last, red->dests.w[1], green->dests.w[1], temps) ||
       pco_refs_are_equal(rg->dests.w[0], last->dests.w[0], true))
      return NULL;

   pco_instr *threshold = select->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *select_move = select->instrs[PCO_OP_PHASE_2_MOV];
   if (!threshold || threshold->op != PCO_OP_TST ||
       !pco_ref_is_null(threshold->dest[1]) ||
       !group_io_is(select->iss.is[0], PCO_IO_S4) ||
       !group_io_is(select->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(select->iss.is[2], PCO_IO_FT1) ||
       !pco_refs_are_equal(select->srcs.s[4], mask, true) ||
       !movc_writes_full_word(select_move) ||
       !group_io_is(select_move->src[1], PCO_IO_FTE) ||
       !group_io_is(select_move->src[2], PCO_IO_IS4))
      return NULL;

   const pco_instr *red_on = red->instrs[PCO_OP_PHASE_0];
   const pco_instr *red_off = red->instrs[PCO_OP_PHASE_1];
   pco_instr *red_move = red->instrs[PCO_OP_PHASE_2_MOV];
   pco_instr *green_test = green->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *green_move = green->instrs[PCO_OP_PHASE_2_MOV];
   pco_instr *one = green->instrs[PCO_OP_PHASE_2_PCK];
   if (!terminal_zero_test(red->instrs[PCO_OP_PHASE_2_TST]) ||
       !terminal_zero_test(green_test) ||
       !pco_refs_are_equal(red->srcs.s[1], mask, true) ||
       !pco_refs_are_equal(green->srcs.s[4], mask, true) ||
       !group_io_is(red->iss.is[0], PCO_IO_S1) ||
       !group_io_is(green->iss.is[0], PCO_IO_S4) ||
       !group_io_is(red->iss.is[1], PCO_IO_FTE) ||
       !group_io_is(green->iss.is[1], PCO_IO_FTE) ||
       !group_io_is(red->iss.is[4], PCO_IO_FT0) ||
       !group_io_is(red->iss.is[5], PCO_IO_FT0) ||
       !group_io_is(green->iss.is[5], PCO_IO_FT2) ||
       !red_on || red_on->op != PCO_OP_MBYP ||
       !group_io_is(red_on->src[0], PCO_IO_S0) ||
       pco_ref_has_mods_set(red_on->src[0]) ||
       !red_off || red_off->op != PCO_OP_MBYP ||
       !group_io_is(red_off->src[0], PCO_IO_S3) ||
       pco_ref_has_mods_set(red_off->src[0]) ||
       !pco_refs_are_equal(red->srcs.s[3], pco_zero, true) ||
       !movc_writes_full_word(red_move) || !movc_writes_full_word(green_move) ||
       !group_io_is(red_move->src[1], PCO_IO_FT1) ||
       !group_io_is(red_move->src[2], PCO_IO_IS4) ||
       !group_io_is(red_move->src[3], PCO_IO_FT1) ||
       !group_io_is(red_move->src[4], PCO_IO_IS5) ||
       !group_io_is(green_move->src[3], PCO_IO_FT2) ||
       !group_io_is(green_move->src[4], PCO_IO_IS5) ||
       !one || one->op != PCO_OP_PCK || pco_instr_get_pck_fmt(one) != PCO_PCK_FMT_ONE)
      return NULL;

   uint64_t red_output = BITFIELD64_BIT(red->dests.w[0].val);
   if (mask.val + 1 >= temps ||
       (group_temp_mask(green->srcs.s, ARRAY_SIZE(green->srcs.s)) &
        (red_output | BITFIELD64_BIT(mask.val + 1))) ||
       overlaps_temp(green->dests.w[0], mask))
      return NULL;
   pco_ref green_temp = pco_ref_hwreg(mask.val + 1, PCO_REG_CLASS_TEMP);

   pco_common_data *common = &shader->data.common;
   pco_ref literal = red->srcs.s[0];
   if (!power_positive_literal(common, literal) ||
       common->shareds != common->fs_literals.start + common->fs_literals.count ||
       common->fs_literals.count >= MIN2(common->fs_literal_capacity, PCO_MAX_FS_LITERAL_DWORDS))
      return NULL;
   uint32_t color = common->fs_literal_values[literal.val - common->fs_literals.start];
   if (color < 0x38800000 || color > 0x3f800000)
      return NULL;
   pco_ref packed_on = pco_ref_hwreg(common->shareds, PCO_REG_CLASS_SHARED);
   /* This constant register holds half(1) in the high half and zero below. */
   pco_ref packed_off = pco_ref_hwreg(81, PCO_REG_CLASS_CONST);
   if (!ref_src_map_valid(packed_on, PCO_IO_S0, NULL) ||
       !ref_src_map_valid(packed_off, PCO_IO_S3, NULL) ||
       !pco_ref_is_null(select->srcs.s[2]) ||
       !ref_src_map_valid(literal, PCO_IO_S2, NULL))
      return NULL;

   common->fs_literal_values[common->fs_literals.count++] =
      0x3c000000 | _mesa_float_to_half(uif(color));
   ++common->shareds;
   select->srcs.s[2] = literal;
   select->srcs.s[4] = pco_ref_null();
   select->iss.is[0] = pco_ref_io(PCO_IO_S2);
   select->variant.iss = pco_igrp_iss_variant(select);

   red->srcs.s[0] = packed_on;
   red->srcs.s[3] = packed_off;
   red->dests.w[0] = last->dests.w[0];
   red->dests.w[1] = pco_ref_null();
   red->hdr.olchk = true;
   red->hdr.end = true;
   red->hdr.w1p = false;
   red->iss.is[5] = pco_ref_null();
   red_move->dest[1] = pco_ref_null();
   red_move->src[3] = pco_ref_null();
   red_move->src[4] = pco_ref_null();
   red->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(red_move);
   red->variant.iss = pco_igrp_iss_variant(red);

   green->dests.w[0] = green_temp;
   green->hdr.w1p = false;
   green->dests.w[1] = pco_ref_null();
   green->iss.is[5] = pco_ref_null();
   green_move->dest[1] = pco_ref_null();
   green_move->src[3] = pco_ref_null();
   green_move->src[4] = pco_ref_null();
   green->instrs[PCO_OP_PHASE_2_PCK] = NULL;
   /* Decode assist sums phase lengths, including a removed phase. */
   green->enc.len.instrs[PCO_OP_PHASE_2_PCK] = 0;
   green->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(green_move);
   ralloc_free(one);
   pco_instr_set_phase2end(green_test, true);
   green->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(green_test);
   green->variant.iss = pco_igrp_iss_variant(green);

   pco_block *block = last->parent_block;
   rg->srcs.s[2] = pco_ref_chans(mask, 2);
   list_del(&red->link);
   list_addtail(&red->link, &last->link);
   list_del(&last->link);
   ralloc_free(last);
   predicate_packed_green(select, green, temps);
   unsigned index = 0;
   pco_foreach_igrp_in_block (group, block)
      group->index = index++;
   recalculate_group_layout(block, offset_bytes);
   return red;
}

static unsigned read_parity_cost(uint64_t reads)
{
   const uint64_t even = UINT64_C(0x5555555555555555);
   unsigned a = util_bitcount64(reads & even);
   unsigned b = util_bitcount64(reads & ~even);
   return a * (a ? a - 1 : 0) + b * (b ? b - 1 : 0);
}

/* Try up to four physical TEMP color swaps within the existing allocation.
 * Balance simultaneous scalar reads by index parity. Preserve every
 * interpolation, backend, bitwise, and repeated operand span and all
 * instruction order.
 */
static bool balance_scalar_read_parity(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   uint64_t fixed = 0;
   uint64_t used = 0;
   unsigned groups = 0;
   pco_foreach_igrp_in_block (group, block) {
      if (++groups > 128)
         return false;
      if (group->hdr.alutype == PCO_ALUTYPE_CONTROL) {
         const pco_instr *itr = group->instrs[PCO_OP_PHASE_CTRL];
         if (!itr)
            return false;
         pco_foreach_instr_dest (dst, itr) {
            if (pco_ref_is_idx_reg(*dst))
               return false;
            if (!pco_ref_is_temp(*dst))
               continue;
            unsigned span = pco_ref_get_chans(*dst);
            if (!span || span > temps || dst->val > temps - span)
               return false;
            fixed |= BITFIELD64_RANGE(dst->val, span);
         }
         pco_foreach_instr_src (src, itr) {
            if (pco_ref_is_idx_reg(*src))
               return false;
            if (!pco_ref_is_temp(*src))
               continue;
            unsigned span = pco_ref_get_chans(*src);
            if (!span || span > temps || src->val > temps - span)
               return false;
            fixed |= BITFIELD64_RANGE(src->val, span);
         }
         continue;
      }
      bool pin_all = group->hdr.alutype != PCO_ALUTYPE_MAIN ||
                     group->instrs[PCO_OP_PHASE_BACKEND] != NULL;
      if (group->hdr.alutype == PCO_ALUTYPE_MAIN) {
         pco_foreach_phase_in_igrp (group, phase) {
            const pco_instr *op = group->instrs[phase];
            pco_foreach_instr_src (src, op)
               if (pco_ref_is_temp(*src) || pco_ref_is_idx_reg(*src))
                  return false;
            pco_foreach_instr_dest (dst, op)
               if (pco_ref_is_temp(*dst) || pco_ref_is_idx_reg(*dst))
                  return false;
         }
      }
      const pco_ref *sets[] = { group->srcs.s, group->dests.w };
      const unsigned count[] = { ARRAY_SIZE(group->srcs.s), ARRAY_SIZE(group->dests.w) };
      for (unsigned set = 0; set < ARRAY_SIZE(sets); ++set) {
         for (unsigned i = 0; i < count[set]; ++i) {
            pco_ref ref = sets[set][i];
            if (pco_ref_is_idx_reg(ref))
               return false;
            if (!pco_ref_is_temp(ref))
               continue;
            unsigned span = MAX2(pco_ref_get_chans(ref), group->hdr.rpt);
            if (span > temps || ref.val > temps - span)
               return false;
            uint64_t bits = BITFIELD64_RANGE(ref.val, span);
            used |= bits;
            if (pin_all || span > 1 || pco_ref_get_bits(ref) != 32)
               fixed |= bits;
         }
      }
   }

   bool progress = false;
   uint64_t movable = used & ~fixed;
   for (unsigned iter = 0; iter < 4; ++iter) {
      int best = 0;
      unsigned first = 0, second = 0;
      u_foreach_bit64 (a, movable & UINT64_C(0x5555555555555555)) {
         u_foreach_bit64 (b, movable & UINT64_C(0xaaaaaaaaaaaaaaaa)) {
            uint64_t pair = BITFIELD64_BIT(a) | BITFIELD64_BIT(b);
            int benefit = 0;
            pco_foreach_igrp_in_block (group, block) {
               if (group->hdr.alutype != PCO_ALUTYPE_MAIN || group->hdr.rpt != 1 ||
                   (group->hdr.oporg != PCO_OPORG_P0_P1 &&
                    group->hdr.oporg != PCO_OPORG_P0_P1_P2))
                  continue;
               uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
               if ((reads & pair) && (reads & pair) != pair)
                  benefit += (int)read_parity_cost(reads) - (int)read_parity_cost(reads ^ pair);
            }
            if (benefit > best) {
               best = benefit;
               first = a;
               second = b;
            }
         }
      }
      if (!best)
         break;

      pco_foreach_igrp_in_block (group, block) {
         if (group->hdr.alutype != PCO_ALUTYPE_MAIN)
            continue;
         pco_ref *sets[] = { group->srcs.s, group->dests.w };
         const unsigned count[] = { ARRAY_SIZE(group->srcs.s), ARRAY_SIZE(group->dests.w) };
         for (unsigned set = 0; set < ARRAY_SIZE(sets); ++set)
            for (unsigned i = 0; i < count[set]; ++i) {
               pco_ref *ref = &sets[set][i];
               if (!pco_ref_is_temp(*ref))
                  continue;
               if (ref->val == first)
                  ref->val = second;
               else if (ref->val == second)
                  ref->val = first;
            }
      }
      progress = true;
   }
   return progress;
}

/* Issue a ready reciprocal before the independent scalar selection
 * immediately preceding it. The selection can then cover SFU latency.
 */
static void advance_ready_rsq(pco_block *block, unsigned temps)
{
   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   pco_foreach_igrp_in_block (rsq, block) {
      const pco_instr *op = rsq->instrs[PCO_OP_PHASE_0];
      if (!op || op->op != PCO_OP_FRSQ || rsq->hdr.oporg != PCO_OPORG_P0 ||
          rsq->hdr.cc != PCO_CC_E1_ZX || rsq->hdr.rpt != 1 ||
          rsq->hdr.atom || rsq->hdr.end || rsq->hdr.olchk ||
          !group_io_is(op->src[0], PCO_IO_S0) ||
          !group_io_is(op->dest[0], PCO_IO_W0) ||
          !pco_refs_are_equal(rsq->dests.w[0], internal, true) ||
          !pco_ref_is_null(rsq->dests.w[1]) ||
          !output_sat_temp(rsq->srcs.s[0], 1))
         continue;

      pco_igrp *select = pco_prev_igrp(rsq);
      pco_igrp *consumer = pco_next_igrp(rsq);
      if (!select || !consumer || !mask_prefix_group(select, temps) ||
          select->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
          !select->instrs[PCO_OP_PHASE_2_TST] ||
          !movc_writes_full_word(select->instrs[PCO_OP_PHASE_2_MOV]) ||
          overlaps_temp(select->dests.w[0], rsq->srcs.s[0]) ||
          overlaps_temp(select->dests.w[1], rsq->srcs.s[0]))
         continue;

      bool uses_reciprocal = false;
      for (unsigned s = 0; s < ARRAY_SIZE(consumer->srcs.s); ++s)
         uses_reciprocal |= pco_refs_are_equal(consumer->srcs.s[s], internal, true);
      if (!uses_reciprocal)
         continue;

      list_del(&rsq->link);
      list_addtail(&rsq->link, &select->link);
      SWAP(rsq->index, select->index);
      return;
   }
}

static uint64_t igrp_temp_access_mask(const pco_igrp *g, bool writes, bool *unknown_op);

static bool shared_addend_fmad_ok(const pco_igrp *g, unsigned temps)
{
   if (!g || g->hdr.oporg != PCO_OPORG_P0 || !g->hdr.w0p || g->hdr.w1p ||
       g->hdr.atom || g->hdr.end || g->hdr.olchk || g->hdr.rpt != 1 ||
       !mask_prefix_group(g, temps) ||
       !pco_ref_is_null(g->srcs.s[3]) || !pco_ref_is_null(g->srcs.s[4]) ||
       !pco_ref_is_null(g->srcs.s[5]) ||
       !group_io_is(g->iss.is[4], PCO_IO_FT0) || !pco_ref_is_null(g->iss.is[5]) ||
       !output_sat_temp(g->dests.w[0], 1))
      return false;

   const pco_instr *op = g->instrs[PCO_OP_PHASE_0];
   if (!op || op->op != PCO_OP_FMAD || op->num_srcs != 3 ||
       pco_instr_get_lp(op) || !group_io_is(op->dest[0], PCO_IO_FT0))
      return false;

   for (unsigned s = 0; s < 3; ++s) {
      pco_ref sr = op->src[s];
      if (!pco_ref_is_io(sr) || sr.val != PCO_IO_S0 + s ||
          sr.oneminus || sr.clamp || sr.elem || sr.flr ||
          (sr.abs && !pco_instr_src_has_abs(op, s)) ||
          (sr.neg && !pco_instr_src_has_neg(op, s)))
         return false;
   }
   return true;
}

/* On Rogue, P1's S5 cannot read a SHARED register, forcing 3+ independent FMAs
 * that share a SHARED addend (e.g., RGB polynomial Horner levels) to issue
 * serially in P0. Copy the shared addend into one reusable scratch TEMP in
 * group 0's free P1 slot so groups 1 and 2 dual-issue in P0 + P1.
 */
static bool pair_shared_addend_fmas(pco_block *block, pco_func *func)
{
   pco_shader *shader = func->parent_shader;
   unsigned temps = func->temps;
   if (!temps || temps >= 63 || shader->data.common.spilled_temps ||
       func->temps != shader->data.common.temps)
      return false;

   unsigned max_temps = MIN2(
      MAX2(16u, ALIGN_POT(temps, ROGUE_USRM_GRANULARITY_IN_REGISTERS)),
      MIN2(64u, rogue_get_temps(shader->ctx->dev_info)));

   /* Check for an existing temp < func->temps that is completely unused in
    * this block and not upward-exposed in any other block of an acyclic
    * function, avoiding unnecessary USRM register bucket bumps. */
   uint64_t free_mask = 0;
   {
      bool has_loops = false;
      pco_foreach_block_in_func (b, func) {
         for (pco_cf_node *n = b->cf_node.parent; n; n = n->parent) {
            if (n->type == PCO_CF_NODE_TYPE_LOOP) {
               has_loops = true;
               break;
            }
         }
         if (has_loops)
            break;
      }
      if (!has_loops) {
         bool unk = false;
         uint64_t block_used = 0;
         uint64_t other_reads = 0;
         pco_foreach_igrp_in_block (g, block) {
            block_used |= igrp_temp_access_mask(g, false, &unk);
            block_used |= igrp_temp_access_mask(g, true, &unk);
            if (unk)
               break;
         }
         if (!unk) {
            pco_foreach_block_in_func (b, func) {
               if (b == block)
                  continue;
               uint64_t b_killed = 0;
               pco_foreach_igrp_in_block (g, b) {
                  uint64_t gr = igrp_temp_access_mask(g, false, &unk);
                  uint64_t gw = igrp_temp_access_mask(g, true, &unk);
                  if (unk)
                     break;
                  other_reads |= gr & ~b_killed;
                  if (g->hdr.cc == PCO_CC_E1_ZX)
                     b_killed |= gw;
               }
               if (unk)
                  break;
            }
         }
         if (!unk)
            free_mask = BITFIELD64_MASK(temps) & ~(block_used | other_reads);
      }
   }
   if (temps >= max_temps && !free_mask)
      return false;

   unsigned scratch_idx = ~0u;
   bool changed = false;

   for (pco_igrp *g0 = pco_first_igrp(block); g0 && g0->parent_block == block;) {
      if (!shared_addend_fmad_ok(g0, temps)) {
         g0 = pco_next_igrp(g0);
         continue;
      }

      pco_ref sh = g0->srcs.s[2];
      if (!pco_ref_is_reg(sh) || pco_ref_get_reg_class(sh) != PCO_REG_CLASS_SHARED ||
          !pco_ref_is_scalar(sh) || pco_ref_get_bits(sh) != 32 ||
          pco_ref_has_mods_set(sh) || !ref_src_map_valid(sh, PCO_IO_S3, NULL)) {
         g0 = pco_next_igrp(g0);
         continue;
      }

      /* Find two more independent shared-addend FMAs (g1, g2) within a small
       * lookahead window that can safely hoist immediately after g0. */
      pco_igrp *found[2] = {NULL, NULL};
      unsigned n_found = 0;
      uint64_t barrier_r = 0, barrier_w = 0;
      bool win_ok = true;
      unsigned steps = 0;
      for (pco_igrp *cand = pco_next_igrp(g0);
           cand && cand->parent_block == block && steps < 6 && n_found < 2;
           cand = pco_next_igrp(cand), ++steps) {
         if (cand->hdr.alutype != PCO_ALUTYPE_MAIN || cand->instrs[PCO_OP_PHASE_BACKEND] ||
             cand->hdr.atom || cand->hdr.end || cand->hdr.olchk || cand->hdr.cc != g0->hdr.cc)
            break;
         bool unk = false;
         uint64_t cr = igrp_temp_access_mask(cand, false, &unk);
         uint64_t cw = igrp_temp_access_mask(cand, true, &unk);
         if (unk)
            break;
         bool match = shared_addend_fmad_ok(cand, temps) &&
                      pco_refs_are_equal(cand->srcs.s[2], sh, true) &&
                      !(cr & barrier_w) && !(cw & (barrier_r | barrier_w));
         if (match && n_found == 1) {
            /* g2 must also be pairwise independent of g1 (found[0]). */
            pco_igrp *f0 = found[0];
            if (overlaps_temp(f0->dests.w[0], cand->dests.w[0]))
               match = false;
            for (unsigned s = 0; match && s < 3; ++s) {
               if (overlaps_temp(f0->dests.w[0], cand->srcs.s[s]) ||
                   overlaps_temp(cand->dests.w[0], f0->srcs.s[s]))
                  match = false;
            }
         }
         if (match) {
            found[n_found++] = cand;
         } else {
            barrier_r |= cr;
            barrier_w |= cw;
         }
      }
      if (n_found < 2 || !win_ok) {
         g0 = pco_next_igrp(g0);
         continue;
      }
      pco_igrp *g1 = found[0];
      pco_igrp *g2 = found[1];

      /* Ensure g2's multiply operands map cleanly to S3 and S4 (commuting if needed). */
      bool swap_g2_mul = false;
      if (!ref_src_map_valid(g2->srcs.s[0], PCO_IO_S3, NULL) ||
          !ref_src_map_valid(g2->srcs.s[1], PCO_IO_S4, NULL)) {
         if (ref_src_map_valid(g2->srcs.s[1], PCO_IO_S3, NULL) &&
             ref_src_map_valid(g2->srcs.s[0], PCO_IO_S4, NULL)) {
            swap_g2_mul = true;
         } else {
            g0 = pco_next_igrp(g0);
            continue;
         }
      }

      if (scratch_idx == ~0u) {
         unsigned chosen = ~0u;
         unsigned want_parity = (g0->dests.w[0].val & 1u) ^ 1u;
         for (unsigned pass = 0; pass < 2 && chosen == ~0u; ++pass) {
            uint64_t mask = free_mask;
            while (mask) {
               unsigned r = u_bit_scan64(&mask);
               if (pass == 0 && (r & 1u) != want_parity)
                  continue;
               if (ref_src_map_valid(pco_ref_hwreg(r, PCO_REG_CLASS_TEMP), PCO_IO_S5, NULL)) {
                  chosen = r;
                  break;
               }
            }
         }
         if (chosen != ~0u) {
            scratch_idx = chosen;
         } else if (temps < max_temps) {
            scratch_idx = func->temps++;
            shader->data.common.temps = func->temps;
            temps = func->temps;
         } else {
            g0 = pco_next_igrp(g0);
            continue;
         }
      }
      pco_ref scratch = pco_ref_hwreg(scratch_idx, PCO_REG_CLASS_TEMP);
      if (!ref_src_map_valid(scratch, PCO_IO_S5, NULL)) {
         g0 = pco_next_igrp(g0);
         continue;
      }

      /* Hoist g1 immediately after g0 so scratch is live only across g0->g1. */
      if (pco_next_igrp(g0) != g1) {
         list_del(&g1->link);
         list_add(&g1->link, &g0->link);
      }

      /* Pair g0 (P0: fmad) with P1: mbyp scratch, sh. */
      pco_instr *bypass = pco_mbyp_(func, pco_ref_io(PCO_IO_FT1), pco_ref_io(PCO_IO_S3));
      bypass->phase = PCO_OP_PHASE_1;
      bypass->parent_igrp = g0;
      ralloc_steal(g0, bypass);
      g0->instrs[PCO_OP_PHASE_1] = bypass;
      g0->variant.instr[PCO_OP_PHASE_1].main = pco_mbyp_variant(bypass);
      g0->srcs.s[3] = sh;
      g0->dests.w[1] = scratch;
      g0->hdr.oporg = PCO_OPORG_P0_P1;
      g0->hdr.w1p = true;
      g0->iss.is[5] = pco_ref_io(PCO_IO_FT1);
      g0->variant.iss = pco_igrp_iss_variant(g0);
      g0->variant.upper_src = pco_igrp_src_variant(g0, true);
      g0->variant.dest = pco_igrp_dest_variant(g0);

      /* Move g2's fmad into g1's P1, reading scratch in S5. */
      pco_instr *op2 = g2->instrs[PCO_OP_PHASE_0];
      g2->instrs[PCO_OP_PHASE_0] = NULL;
      pco_ref m0_reg = swap_g2_mul ? g2->srcs.s[1] : g2->srcs.s[0];
      pco_ref m1_reg = swap_g2_mul ? g2->srcs.s[0] : g2->srcs.s[1];
      pco_ref m0_io = swap_g2_mul ? op2->src[1] : op2->src[0];
      pco_ref m1_io = swap_g2_mul ? op2->src[0] : op2->src[1];
      pco_ref a_io = op2->src[2];
      m0_io.val = PCO_IO_S3;
      m1_io.val = PCO_IO_S4;
      a_io.val = PCO_IO_S5;
      op2->src[0] = m0_io;
      op2->src[1] = m1_io;
      op2->src[2] = a_io;
      op2->dest[0] = pco_ref_io(PCO_IO_FT1);
      op2->phase = PCO_OP_PHASE_1;
      op2->parent_igrp = g1;
      ralloc_steal(g1, op2);
      g1->instrs[PCO_OP_PHASE_1] = op2;
      g1->variant.instr[PCO_OP_PHASE_1].main = pco_fmad_variant(op2);
      g1->srcs.s[3] = m0_reg;
      g1->srcs.s[4] = m1_reg;
      g1->srcs.s[5] = scratch;
      g1->dests.w[1] = g2->dests.w[0];
      g1->hdr.oporg = PCO_OPORG_P0_P1;
      g1->hdr.w1p = true;
      g1->iss.is[5] = pco_ref_io(PCO_IO_FT1);
      g1->variant.iss = pco_igrp_iss_variant(g1);
      g1->variant.upper_src = pco_igrp_src_variant(g1, true);
      g1->variant.dest = pco_igrp_dest_variant(g1);

      list_del(&g2->link);
      ralloc_free(g2);
      changed = true;
      g0 = pco_next_igrp(g1);
   }

   if (changed) {
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
   }
   return changed;
}

/* Pair a shared word copy with a preceding FMA or independent copy.
 * When moving across a paired multiply, its reads and writes must be
 * independent of the later copy's result.
 */
static bool pair_shared_copy(pco_block *block, unsigned temps, bool across_dual_mul)
{
   if (!temps || temps > 64)
      return false;

   pco_foreach_igrp_in_block (first, block) {
      if (first->hdr.oporg != PCO_OPORG_P0 || !first->hdr.w0p || first->hdr.w1p ||
          !mask_prefix_group(first, temps) ||
          !pco_ref_is_null(first->srcs.s[3]) ||
          !group_io_is(first->iss.is[4], PCO_IO_FT0) ||
          !pco_ref_is_null(first->iss.is[5]))
         continue;

      pco_igrp *copy = pco_next_igrp(first);
      pco_igrp *crossed = NULL;
      if (across_dual_mul) {
         const pco_instr *anchor = first->instrs[PCO_OP_PHASE_0];
         if (!anchor || anchor->op != PCO_OP_MBYP ||
             !group_io_is(anchor->src[0], PCO_IO_S0) ||
             !group_io_is(anchor->dest[0], PCO_IO_FT0) ||
             !copy || copy->parent_block != block ||
             copy->hdr.oporg != PCO_OPORG_P0_P1 || !mask_prefix_group(copy, temps) ||
             !plain_phase_mul(copy->instrs[PCO_OP_PHASE_0],
                              PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
             !plain_phase_mul(copy->instrs[PCO_OP_PHASE_1],
                              PCO_IO_S3, PCO_IO_S4, PCO_IO_FT1))
            continue;
         crossed = copy;
         copy = pco_next_igrp(crossed);
      } else if (!plain_phase_fma(first->instrs[PCO_OP_PHASE_0],
                                  PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0)) {
         continue;
      }
      if (!copy || copy->parent_block != block || copy->hdr.oporg != PCO_OPORG_P0 ||
          !copy->hdr.w0p || copy->hdr.w1p || !mask_prefix_group(copy, temps))
         continue;

      const pco_instr *op = copy->instrs[PCO_OP_PHASE_0];
      pco_ref src = copy->srcs.s[0], dest = copy->dests.w[0];
      if (!op || op->op != PCO_OP_MBYP ||
          !group_io_is(op->src[0], PCO_IO_S0) ||
          !group_io_is(op->dest[0], PCO_IO_FT0) ||
          !group_io_is(copy->iss.is[4], PCO_IO_FT0) ||
          pco_ref_has_mods_set(op->src[0]) ||
          !pco_ref_is_reg(src) || pco_ref_get_reg_class(src) != PCO_REG_CLASS_SHARED ||
          !pco_ref_is_scalar(src) || pco_ref_get_bits(src) != 32 ||
          !ref_src_map_valid(src, PCO_IO_S3, NULL) ||
          !output_sat_temp(dest, 1) ||
          !output_sat_temp(first->dests.w[0], 1) ||
          overlaps_temp(first->dests.w[0], dest) ||
          (group_temp_mask(first->srcs.s, ARRAY_SIZE(first->srcs.s)) & BITFIELD64_BIT(dest.val)))
         continue;
      if (crossed &&
          ((group_temp_mask(crossed->srcs.s, ARRAY_SIZE(crossed->srcs.s)) |
            group_temp_mask(crossed->dests.w, ARRAY_SIZE(crossed->dests.w))) &
           BITFIELD64_BIT(dest.val)))
         continue;

      pco_instr *bypass = pco_mbyp_(first->parent_func, pco_ref_io(PCO_IO_FT1),
                                  pco_ref_io(PCO_IO_S3));
      bypass->phase = PCO_OP_PHASE_1;
      bypass->parent_igrp = first;
      ralloc_steal(first, bypass);
      first->instrs[PCO_OP_PHASE_1] = bypass;
      first->variant.instr[PCO_OP_PHASE_1].main = pco_mbyp_variant(bypass);
      first->srcs.s[3] = src;
      first->dests.w[1] = dest;
      first->hdr.oporg = PCO_OPORG_P0_P1;
      first->hdr.w1p = true;
      first->iss.is[5] = pco_ref_io(PCO_IO_FT1);
      first->variant.iss = pco_igrp_iss_variant(first);
      list_del(&copy->link);
      ralloc_free(copy);
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
      return true;
   }
   return false;
}

static bool pco_single_copy_group(pco_igrp *group, unsigned temps);
static bool group_src_may_read(const pco_igrp *group, pco_ref src, pco_ref temp);

/* Whether a group may write temp, including the registers that a repeated
 * group steps through. */
static bool group_may_write(const pco_igrp *group, pco_ref temp)
{
   for (unsigned d = 0; d < ARRAY_SIZE(group->dests.w); ++d) {
      pco_ref dest = group->dests.w[d];
      if (!pco_ref_is_temp(dest))
         continue;
      if (group->hdr.rpt > 1)
         dest = pco_ref_chans(dest, MAX2(pco_ref_get_chans(dest), group->hdr.rpt));
      if (pco_refs_are_overlapping_regs(dest, temp))
         return true;
   }
   return false;
}

static bool group_may_read(const pco_igrp *group, pco_ref temp)
{
   for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
      if (group_src_may_read(group, group->srcs.s[s], temp))
         return true;
   return false;
}

/* A P0-only floating-point group whose P1 bypass, S3 and second writeback
 * are unused. */
static bool spare_phase1_group(pco_igrp *group, unsigned temps)
{
   const pco_instr *op = group->instrs[PCO_OP_PHASE_0];
   if (group->hdr.oporg != PCO_OPORG_P0 || !group->hdr.w0p || group->hdr.w1p ||
       !mask_prefix_group(group, temps) || !op ||
       !group_io_is(op->dest[0], PCO_IO_FT0) ||
       !group_io_is(group->iss.is[4], PCO_IO_FT0) ||
       !pco_ref_is_null(group->iss.is[5]) ||
       !pco_ref_is_null(group->srcs.s[3]) || !pco_ref_is_null(group->srcs.s[4]) ||
       !pco_ref_is_null(group->srcs.s[5]) || !output_sat_temp(group->dests.w[0], 1))
      return false;
   switch (op->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
      return group_io_is(op->src[0], PCO_IO_S0) && group_io_is(op->src[1], PCO_IO_S1);
   case PCO_OP_FMAD:
      return !pco_instr_get_lp(op) && group_io_is(op->src[0], PCO_IO_S0) &&
             group_io_is(op->src[1], PCO_IO_S1) && group_io_is(op->src[2], PCO_IO_S2);
   default:
      return false;
   }
}

/* Drop one half of a copy pair, or a single copy group entirely. Returns
 * false if the remaining half cannot be issued alone. */
static bool remove_copy_half(pco_igrp *copy, bool phase1)
{
   if (copy->hdr.oporg == PCO_OPORG_P0) {
      list_del(&copy->link);
      ralloc_free(copy);
      return true;
   }
   if (!phase1) {
      /* The remaining P1 copy moves to P0, reading through S0. */
      if (!ref_src_map_valid(copy->srcs.s[3], PCO_IO_S0, NULL))
         return false;
      copy->srcs.s[0] = copy->srcs.s[3];
      copy->dests.w[0] = copy->dests.w[1];
   }
   ralloc_free(copy->instrs[PCO_OP_PHASE_1]);
   copy->instrs[PCO_OP_PHASE_1] = NULL;
   copy->srcs.s[3] = pco_ref_null();
   copy->dests.w[1] = pco_ref_null();
   copy->hdr.oporg = PCO_OPORG_P0;
   copy->hdr.w1p = false;
   copy->iss.is[5] = pco_ref_null();
   copy->variant.hdr = pco_igrp_hdr_variant(copy);
   copy->variant.iss = pco_igrp_iss_variant(copy);
   copy->variant.dest = pco_igrp_dest_variant(copy);
   return true;
}

/* A two-way copy group with plain MBYPs in P0 (S0) and P1 (S3). */
static bool plain_copy_pair_group(pco_igrp *group, unsigned temps)
{
   const pco_instr *a = group->instrs[PCO_OP_PHASE_0];
   const pco_instr *b = group->instrs[PCO_OP_PHASE_1];
   return group->hdr.alutype == PCO_ALUTYPE_MAIN && group->hdr.oporg == PCO_OPORG_P0_P1 &&
          group->hdr.w0p && group->hdr.w1p && mask_prefix_group(group, temps) &&
          a && a->op == PCO_OP_MBYP && b && b->op == PCO_OP_MBYP &&
          group_io_is(a->src[0], PCO_IO_S0) && group_io_is(a->dest[0], PCO_IO_FT0) &&
          group_io_is(b->src[0], PCO_IO_S3) && group_io_is(b->dest[0], PCO_IO_FT1) &&
          !pco_ref_has_mods_set(a->src[0]) && !pco_ref_has_mods_set(b->src[0]) &&
          group_io_is(group->iss.is[4], PCO_IO_FT0) && group_io_is(group->iss.is[5], PCO_IO_FT1) &&
          pco_ref_is_null(group->srcs.s[1]) && pco_ref_is_null(group->srcs.s[2]) &&
          output_sat_temp(group->dests.w[0], 1) && output_sat_temp(group->dests.w[1], 1);
}

static bool movc_io_valid(pco_ref ref)
{
   return group_io_is(ref, PCO_IO_FT0) || group_io_is(ref, PCO_IO_FT1) ||
          group_io_is(ref, PCO_IO_FT2) || group_io_is(ref, PCO_IO_FTE);
}

/* A single-writeback MOVC group whose second writeback (w1 / is5) is unused. */
static bool spare_movc_group(pco_igrp *group, unsigned temps)
{
   const pco_instr *move = group->instrs[PCO_OP_PHASE_2_MOV];
   return group->hdr.alutype == PCO_ALUTYPE_MAIN &&
          group->hdr.w0p && !group->hdr.w1p &&
          !group->hdr.end && !group->hdr.olchk && !group->hdr.atom &&
          group->hdr.rpt == 1 && group->hdr.cc == PCO_CC_E1_ZX &&
          mask_prefix_group(group, temps) &&
          movc_writes_full_word(move) &&
          group_io_is(move->dest[0], PCO_IO_W0) && pco_ref_is_null(move->dest[1]) &&
          group_io_is(move->src[0], PCO_IO_FTT) && movc_io_valid(move->src[1]) &&
          group_io_is(move->src[2], PCO_IO_IS4) && movc_io_valid(group->iss.is[4]) &&
          pco_ref_is_null(move->src[3]) && pco_ref_is_null(move->src[4]) &&
          pco_ref_is_null(group->iss.is[5]) && output_sat_temp(group->dests.w[0], 1);
}

/* A P0-only floating-point group or single-writeback MOVC group writes its
 * result once. Its second writeback can store the same result to a register
 * that a later copy fills from it, removing that copy. Groups in between must
 * neither write the result nor access the copy's destination. The two
 * writebacks use temps of different index parity. Reading one register through
 * two sources of a copy pair is avoided this way as well.
 */
/* Redirect a single-write P0 producer directly into the destination of a
 * subsequent copy when the original temp is completely dead after that copy
 * (across both this block and all other blocks in func). Unlike dual_write,
 * this keeps P1 free for ALU pairing and works regardless of register parity. */
static bool retire_dead_single_copy(pco_func *func, pco_block *block, unsigned temps)
{
   if (!temps || temps > 64 || func->parent_shader->data.common.spilled_temps)
      return false;
   for (pco_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == PCO_CF_NODE_TYPE_LOOP)
         return false;
   }

   pco_foreach_block_in_func (b, func) {
      for (pco_cf_node *n = b->cf_node.parent; n; n = n->parent) {
         if (n->type == PCO_CF_NODE_TYPE_LOOP)
            return false;
      }
   }

   uint64_t other_reads = 0;
   bool unk = false;
   pco_foreach_block_in_func (b, func) {
      if (b == block)
         continue;
      uint64_t b_killed = 0;
      pco_foreach_igrp_in_block (g, b) {
         uint64_t gr = igrp_temp_access_mask(g, false, &unk);
         uint64_t gw = igrp_temp_access_mask(g, true, &unk);
         if (unk)
            return false;
         other_reads |= gr & ~b_killed;
         if (g->hdr.cc == PCO_CC_E1_ZX)
            b_killed |= gw;
      }
   }

   bool progress = false;
   pco_foreach_igrp_in_block (producer, block) {
      if (!spare_phase1_group(producer, temps))
         continue;
      pco_ref value = producer->dests.w[0];
      if (!output_sat_temp(value, 1) || value.val >= 64)
         continue;
      uint64_t val_bit = BITFIELD64_BIT(value.val);
      if (other_reads & val_bit)
         continue;

      unsigned steps = 0;
      for (pco_igrp *g = pco_next_igrp(producer); g && g->parent_block == block && steps < 8;
           g = pco_next_igrp(g), ++steps) {
         if (!mask_slice_group(g, temps))
            break;
         int half = -1;
         if (pco_single_copy_group(g, temps) && pco_refs_are_equal(g->srcs.s[0], value, true))
            half = 0;
         else if (plain_copy_pair_group(g, temps)) {
            if (pco_refs_are_equal(g->srcs.s[0], value, true))
               half = 0;
            else if (pco_refs_are_equal(g->srcs.s[3], value, true))
               half = 1;
         }
         if (half >= 0) {
            pco_ref dest = g->dests.w[half];
            if (!output_sat_temp(dest, 1) || dest.val >= 64 || overlaps_temp(dest, value))
               break;
            /* Verify neither value nor dest is read/written between producer and g,
             * and value is not read by the other half of g or anywhere after g. */
            bool clear = true;
            for (pco_igrp *h = pco_next_igrp(producer); clear && h != g; h = pco_next_igrp(h)) {
               if (group_may_read(h, value) || group_may_write(h, value) ||
                   group_may_read(h, dest) || group_may_write(h, dest))
                  clear = false;
            }
            if (clear && g->hdr.oporg == PCO_OPORG_P0_P1) {
               pco_ref other_s = g->srcs.s[half ? 0 : 3];
               pco_ref other_d = g->dests.w[half ? 0 : 1];
               if (pco_refs_are_overlapping_regs(other_s, dest) ||
                   pco_refs_are_overlapping_regs(other_s, value) ||
                   pco_refs_are_overlapping_regs(other_d, dest))
                  clear = false;
            }
            for (pco_igrp *h = pco_next_igrp(g); clear && h && h->parent_block == block;
                 h = pco_next_igrp(h)) {
               uint64_t hr = igrp_temp_access_mask(h, false, &unk);
               uint64_t hw = igrp_temp_access_mask(h, true, &unk);
               if (unk || (hr & val_bit))
                  clear = false;
               else if (hw & val_bit)
                  break; /* Value overwritten before any read. */
            }
            if (clear && remove_copy_half(g, half)) {
               producer->dests.w[0] = dest;
               producer->variant.dest = pco_igrp_dest_variant(producer);
               progress = true;
            }
            break;
         }
         if (group_may_read(g, value) || group_may_write(g, value))
            break;
      }
   }
   if (progress) {
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
   }
   return progress;
}

static bool dual_write_single_copy(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   bool progress = false;
   pco_foreach_igrp_in_block (producer, block) {
      bool is_movc = false;
      if (!spare_phase1_group(producer, temps)) {
         if (!spare_movc_group(producer, temps))
            continue;
         is_movc = true;
      }
      pco_ref value = producer->dests.w[0];

      unsigned steps = 0;
      for (pco_igrp *g = pco_next_igrp(producer); g && g->parent_block == block && steps < 8;
           g = pco_next_igrp(g), ++steps) {
         if (!mask_slice_group(g, temps))
            break;
         int half = -1;
         if (pco_single_copy_group(g, temps) && pco_refs_are_equal(g->srcs.s[0], value, true))
            half = 0;
         else if (plain_copy_pair_group(g, temps)) {
            if (pco_refs_are_equal(g->srcs.s[0], value, true))
               half = 0;
            else if (pco_refs_are_equal(g->srcs.s[3], value, true))
               half = 1;
         }
         if (half >= 0) {
            pco_ref dest = g->dests.w[half];
            bool clear = !overlaps_temp(dest, value) &&
                         (dest.val & 1) != (value.val & 1) &&
                         !overlaps_temp(producer->dests.w[0], dest);
            for (pco_igrp *h = pco_next_igrp(producer); clear && h != g; h = pco_next_igrp(h))
               clear = !group_may_read(h, dest) && !group_may_write(h, dest);
            /* The other half of a pair reads before it writes. */
            if (clear && g->hdr.oporg == PCO_OPORG_P0_P1 &&
                pco_refs_are_overlapping_regs(g->srcs.s[half ? 0 : 3], dest))
               clear = false;
            if (clear && remove_copy_half(g, half)) {
               if (is_movc) {
                  pco_instr *move = producer->instrs[PCO_OP_PHASE_2_MOV];
                  add_movc_writeback(producer, move, dest, move->src[1], producer->iss.is[4]);
                  producer->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
                  producer->variant.hdr = pco_igrp_hdr_variant(producer);
                  producer->variant.dest = pco_igrp_dest_variant(producer);
               } else {
                  producer->dests.w[1] = dest;
                  producer->hdr.oporg = PCO_OPORG_P0;
                  producer->hdr.w1p = true;
                  producer->iss.is[5] = pco_ref_io(PCO_IO_FT0);
                  producer->variant.hdr = pco_igrp_hdr_variant(producer);
                  producer->variant.iss = pco_igrp_iss_variant(producer);
                  producer->variant.dest = pco_igrp_dest_variant(producer);
               }
               progress = true;
            }
            break;
         }
         if (group_may_write(g, value))
            break;
      }
   }
   if (progress) {
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
   }
   return progress;
}

/* Issue a single copy in the unused P1 bypass of an earlier floating-point
 * group. The copy then reads its source and writes its result with that
 * group, so neither that group nor any group in between may write the
 * source, and no group in between may access the result. The earlier
 * group's own reads still see the previous result.
 */
static bool fill_spare_phase1_with_copy(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   bool progress = false;
   pco_igrp *copy = pco_first_igrp(block);
   while (copy && copy->parent_block == block) {
      pco_igrp *next = pco_next_igrp(copy);
      pco_ref src = copy->srcs.s[0], dest = copy->dests.w[0];
      /* Only temps are written in the block. Shared and constant registers
       * keep their values. */
      if (!pco_single_copy_group(copy, temps) || !pco_ref_is_reg(src) ||
          (pco_ref_get_reg_class(src) != PCO_REG_CLASS_TEMP &&
           pco_ref_get_reg_class(src) != PCO_REG_CLASS_SHARED &&
           pco_ref_get_reg_class(src) != PCO_REG_CLASS_CONST &&
           pco_ref_get_reg_class(src) != PCO_REG_CLASS_VTXIN) ||
          !ref_src_map_valid(src, PCO_IO_S3, NULL)) {
         copy = next;
         continue;
      }

      pco_igrp *target = NULL;
      unsigned steps = 0;
      for (pco_igrp *g = pco_prev_igrp(copy); g && g->parent_block == block && steps < 8;
           g = pco_prev_igrp(g), ++steps) {
         if (!mask_slice_group(g, temps) || group_may_write(g, src))
            break;
         /* Two writebacks to temps of the same index parity do not issue
          * as fast as a single one. */
         if (spare_phase1_group(g, temps) && !overlaps_temp(g->dests.w[0], dest) &&
             (g->dests.w[0].val & 1) != (dest.val & 1)) {
            target = g;
            break;
         }
         if (group_may_read(g, dest) || group_may_write(g, dest))
            break;
      }
      if (!target) {
         copy = next;
         continue;
      }

      pco_instr *bypass = pco_mbyp_(target->parent_func, pco_ref_io(PCO_IO_FT1),
                                    pco_ref_io(PCO_IO_S3));
      bypass->phase = PCO_OP_PHASE_1;
      bypass->parent_igrp = target;
      ralloc_steal(target, bypass);
      target->instrs[PCO_OP_PHASE_1] = bypass;
      target->variant.instr[PCO_OP_PHASE_1].main = pco_mbyp_variant(bypass);
      target->srcs.s[3] = src;
      target->dests.w[1] = dest;
      target->hdr.oporg = PCO_OPORG_P0_P1;
      target->hdr.w1p = true;
      target->iss.is[5] = pco_ref_io(PCO_IO_FT1);
      target->variant.iss = pco_igrp_iss_variant(target);
      list_del(&copy->link);
      ralloc_free(copy);
      progress = true;
      copy = next;
   }
   if (progress) {
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
   }
   return progress;
}

/* Two adjacent groups that each only copy one 32-bit value through P0 can
 * share a group, the second copy taking the P1 bypass. The second copy must
 * not read the first one's result, the two destinations must differ, and
 * the second source must be readable through S3.
 */
static bool pco_single_copy_group(pco_igrp *group, unsigned temps)
{
   const pco_instr *op = group->instrs[PCO_OP_PHASE_0];
   return group->hdr.alutype == PCO_ALUTYPE_MAIN &&
          group->hdr.oporg == PCO_OPORG_P0 && group->hdr.w0p && !group->hdr.w1p &&
          !group->hdr.end && !group->hdr.olchk && !group->hdr.atom &&
          group->hdr.rpt == 1 && group->hdr.cc == PCO_CC_E1_ZX &&
          mask_prefix_group(group, temps) &&
          op && op->op == PCO_OP_MBYP &&
          group_io_is(op->src[0], PCO_IO_S0) && group_io_is(op->dest[0], PCO_IO_FT0) &&
          !pco_ref_has_mods_set(op->src[0]) &&
          group_io_is(group->iss.is[4], PCO_IO_FT0) && pco_ref_is_null(group->iss.is[5]) &&
          pco_ref_is_null(group->srcs.s[1]) && pco_ref_is_null(group->srcs.s[2]) &&
          pco_ref_is_null(group->srcs.s[3]) &&
          pco_ref_is_scalar(group->srcs.s[0]) && pco_ref_get_bits(group->srcs.s[0]) == 32 &&
          output_sat_temp(group->dests.w[0], 1);
}

static bool pair_adjacent_copies(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   bool progress = false;
   for (pco_igrp *first = pco_first_igrp(block), *second;
        first && first->parent_block == block;
        first = pco_next_igrp(first)) {
      second = pco_next_igrp(first);
      if (!second || second->parent_block != block ||
          !pco_single_copy_group(first, temps) || !pco_single_copy_group(second, temps))
         continue;
      pco_ref src = second->srcs.s[0], dest = second->dests.w[0];
      if (overlaps_temp(first->dests.w[0], dest) ||
          overlaps_temp(first->dests.w[0], src) ||
          !ref_src_map_valid(src, PCO_IO_S3, NULL))
         continue;

      pco_instr *bypass = pco_mbyp_(first->parent_func, pco_ref_io(PCO_IO_FT1),
                                    pco_ref_io(PCO_IO_S3));
      bypass->phase = PCO_OP_PHASE_1;
      bypass->parent_igrp = first;
      ralloc_steal(first, bypass);
      first->instrs[PCO_OP_PHASE_1] = bypass;
      first->variant.instr[PCO_OP_PHASE_1].main = pco_mbyp_variant(bypass);
      first->srcs.s[3] = src;
      first->dests.w[1] = dest;
      first->hdr.oporg = PCO_OPORG_P0_P1;
      first->hdr.w1p = true;
      first->iss.is[5] = pco_ref_io(PCO_IO_FT1);
      first->variant.iss = pco_igrp_iss_variant(first);
      list_del(&second->link);
      ralloc_free(second);
      progress = true;
   }
   if (progress) {
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
   }
   return progress;
}

/* Whether a group source may read temp, including the registers that a
 * repeated group steps through. */
static bool group_src_may_read(const pco_igrp *group, pco_ref src, pco_ref temp)
{
   if (!pco_ref_is_temp(src))
      return false;
   if (group->hdr.rpt > 1)
      src = pco_ref_chans(src, MAX2(pco_ref_get_chans(src), group->hdr.rpt));
   return pco_refs_are_overlapping_regs(src, temp);
}

/* A phase 0 result immediately copied twice, by both phases of the next
 * group, is written to both copies by the producing group through its two
 * writebacks. Later reads of the original register, up to its last use,
 * read the first copy instead. The original value must then be dead.
 */
static bool dual_write_copied_result(pco_block *block, unsigned temps)
{
   pco_func *func = block->parent_func;
   if (!temps || temps > 64 || !list_is_singular(&func->body))
      return false;

   bool progress = false;
   for (pco_igrp *producer = pco_first_igrp(block); producer;
        producer = pco_next_igrp(producer)) {
      pco_igrp *copy = pco_next_igrp(producer);
      const pco_instr *op = producer->instrs[PCO_OP_PHASE_0];
      if (!copy || copy->parent_block != block ||
          producer->hdr.oporg != PCO_OPORG_P0 || !producer->hdr.w0p || producer->hdr.w1p ||
          !mask_prefix_group(producer, temps) || !op ||
          !group_io_is(op->dest[0], PCO_IO_FT0) ||
          !group_io_is(producer->iss.is[4], PCO_IO_FT0) ||
          !pco_ref_is_null(producer->iss.is[5]))
         continue;

      const pco_instr *first = copy->instrs[PCO_OP_PHASE_0];
      const pco_instr *second = copy->instrs[PCO_OP_PHASE_1];
      pco_ref value = producer->dests.w[0];
      pco_ref d1 = copy->dests.w[0], d2 = copy->dests.w[1];
      if (copy->hdr.oporg != PCO_OPORG_P0_P1 || !copy->hdr.w0p || !copy->hdr.w1p ||
          !mask_prefix_group(copy, temps) ||
          !first || first->op != PCO_OP_MBYP || !second || second->op != PCO_OP_MBYP ||
          !group_io_is(first->src[0], PCO_IO_S0) || !group_io_is(first->dest[0], PCO_IO_FT0) ||
          !group_io_is(second->src[0], PCO_IO_S3) || !group_io_is(second->dest[0], PCO_IO_FT1) ||
          pco_ref_has_mods_set(first->src[0]) || pco_ref_has_mods_set(second->src[0]) ||
          !group_io_is(copy->iss.is[4], PCO_IO_FT0) || !group_io_is(copy->iss.is[5], PCO_IO_FT1) ||
          !pco_refs_are_equal(copy->srcs.s[0], value, true) ||
          !pco_refs_are_equal(copy->srcs.s[3], value, true) ||
          !output_sat_temp(value, 1) || !output_sat_temp(d1, 1) || !output_sat_temp(d2, 1) ||
          overlaps_temp(d1, d2) || overlaps_temp(d1, value) || overlaps_temp(d2, value))
         continue;
      bool clean = true;
      for (unsigned s = 0; s < ARRAY_SIZE(copy->srcs.s); ++s)
         clean &= s == 0 || s == 3 || pco_ref_is_null(copy->srcs.s[s]);
      for (unsigned s = 0; s < ARRAY_SIZE(producer->srcs.s); ++s)
         clean &= !overlaps_temp(producer->srcs.s[s], d1) &&
                  !overlaps_temp(producer->srcs.s[s], d2);
      if (!clean)
         continue;

      /* Every later read of the value until it is overwritten must be a
       * scalar source that can read the first copy in the same slot, and
       * the first copy must keep its value until then. */
      pco_igrp *last_read = NULL;
      bool dead = false, legal = true;
      for (pco_igrp *g = pco_next_igrp(copy); g && legal; g = pco_next_igrp(g)) {
         if (g->parent_block != block || !mask_slice_group(g, temps)) {
            legal = false;
            break;
         }
         for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
            if (!group_src_may_read(g, g->srcs.s[s], value))
               continue;
            legal &= g->hdr.rpt == 1 && pco_refs_are_equal(g->srcs.s[s], value, true) &&
                     ref_src_map_valid(d1, PCO_IO_S0 + s, NULL) &&
                     pco_map_reg_index_bits(d1) <=
                        (s == 1 || s >= 4 ? 8 : 11);
            last_read = g;
         }
         bool writes_value = false, writes_copy = false;
         for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d) {
            writes_value |= overlaps_temp(g->dests.w[d], value);
            writes_copy |= overlaps_temp(g->dests.w[d], d1);
         }
         if (writes_value) {
            /* A full scalar write ends the old value's lifetime. */
            dead = g->hdr.rpt == 1;
            break;
         }
         if (writes_copy) {
            /* Sources are read before writeback, so this group's reads were
             * checked above. No later group may read the value. */
            for (pco_igrp *h = pco_next_igrp(g); h && legal; h = pco_next_igrp(h)) {
               bool rewrites = false;
               if (h->parent_block != block || !mask_slice_group(h, temps))
                  legal = false;
               for (unsigned s = 0; s < ARRAY_SIZE(h->srcs.s); ++s)
                  legal &= !group_src_may_read(h, h->srcs.s[s], value);
               for (unsigned d = 0; d < ARRAY_SIZE(h->dests.w); ++d)
                  rewrites |= overlaps_temp(h->dests.w[d], value);
               if (rewrites)
                  break;
            }
            dead = legal;
            break;
         }
         if (!pco_next_igrp(g))
            dead = true;
      }
      if (!legal || !dead)
         continue;

      for (pco_igrp *g = pco_next_igrp(copy); last_read && g; g = pco_next_igrp(g)) {
         for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
            if (pco_refs_are_equal(g->srcs.s[s], value, true))
               g->srcs.s[s] = d1;
         g->variant.lower_src = pco_igrp_src_variant(g, false);
         g->variant.upper_src = pco_igrp_src_variant(g, true);
         if (g == last_read)
            break;
      }
      producer->dests.w[0] = d1;
      producer->dests.w[1] = d2;
      producer->hdr.w1p = true;
      producer->iss.is[5] = pco_ref_io(PCO_IO_FT0);
      producer->variant.hdr = pco_igrp_hdr_variant(producer);
      producer->variant.iss = pco_igrp_iss_variant(producer);
      producer->variant.dest = pco_igrp_dest_variant(producer);
      list_del(&copy->link);
      ralloc_free(copy);
      progress = true;
   }
   if (progress) {
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
   }
   return progress;
}

/* Put the existing alpha +1 copy in the spare phase of the preceding
 * saturated color arithmetic, keeping both TEMP writebacks.
 */
static bool pair_terminal_alpha_copy(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   pco_foreach_igrp_in_block (fma, block) {
      const pco_instr *color = fma->instrs[PCO_OP_PHASE_0];
      if (fma->hdr.oporg != PCO_OPORG_P0 || fma->hdr.w1p ||
          !mask_prefix_group(fma, temps) ||
          !color || (color->op != PCO_OP_FMAD && color->op != PCO_OP_FMUL) ||
          !pco_instr_get_sat(color) ||
          !group_io_is(color->src[0], PCO_IO_S0) ||
          !group_io_is(color->src[1], PCO_IO_S1) ||
          (color->op == PCO_OP_FMAD &&
           (pco_instr_get_lp(color) || !group_io_is(color->src[2], PCO_IO_S2))) ||
          !group_io_is(color->dest[0], PCO_IO_FT0) ||
          !group_io_is(fma->iss.is[4], PCO_IO_FT0) ||
          !pco_ref_is_null(fma->iss.is[5]))
         continue;

      pco_igrp *copy = pco_next_igrp(fma);
      if (!copy || copy->parent_block != block || copy->hdr.oporg != PCO_OPORG_P0 ||
          !copy->hdr.w0p || copy->hdr.w1p || !mask_prefix_group(copy, temps))
         continue;

      pco_igrp *rg = pco_next_igrp(copy);
      pco_igrp *ba = pco_next_igrp(rg);
      if (!terminal_f16_pack(rg, temps) || !terminal_f16_pack(ba, temps) || !ba->hdr.end ||
          !pco_refs_are_equal(ba->srcs.s[2], pco_ref_chans(fma->dests.w[0], 2), true))
         continue;

      const pco_instr *op = copy->instrs[PCO_OP_PHASE_0];
      pco_ref src = copy->srcs.s[0], dest = copy->dests.w[0];
      if (!op || op->op != PCO_OP_MBYP ||
          !group_io_is(op->src[0], PCO_IO_S0) ||
          !group_io_is(op->dest[0], PCO_IO_FT0) ||
          !group_io_is(copy->iss.is[4], PCO_IO_FT0) ||
          pco_ref_has_mods_set(op->src[0]) ||
          !pco_refs_are_equal(src, pco_fone, true) ||
          dest.val != fma->dests.w[0].val + 1 ||
          !ref_src_map_valid(src, PCO_IO_S3, NULL) ||
          !output_sat_temp(dest, 1) ||
          !output_sat_temp(fma->dests.w[0], 1) ||
          overlaps_temp(fma->dests.w[0], dest) ||
          (group_temp_mask(fma->srcs.s, ARRAY_SIZE(fma->srcs.s)) & BITFIELD64_BIT(dest.val)))
         continue;

      pco_instr *bypass = pco_mbyp_(fma->parent_func, pco_ref_io(PCO_IO_FT1),
                                  pco_ref_io(PCO_IO_S3));
      bypass->phase = PCO_OP_PHASE_1;
      bypass->parent_igrp = fma;
      ralloc_steal(fma, bypass);
      fma->instrs[PCO_OP_PHASE_1] = bypass;
      fma->variant.instr[PCO_OP_PHASE_1].main = pco_mbyp_variant(bypass);
      fma->srcs.s[3] = src;
      fma->dests.w[1] = dest;
      fma->hdr.oporg = PCO_OPORG_P0_P1;
      fma->hdr.w1p = true;
      fma->iss.is[5] = pco_ref_io(PCO_IO_FT1);
      fma->variant.iss = pco_igrp_iss_variant(fma);
      list_del(&copy->link);
      ralloc_free(copy);
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
      return true;
   }
   return false;
}

static bool lighting_groups_commute(pco_igrp *left, pco_igrp *right);
static bool lighting_phase1_inputs(pco_igrp *group, unsigned count);

/* Match a standalone 32-bit float zero-clamp group:
 *   is_min=false, swapped=false: max(x, +0) -> s0=x, s3=+0, tst.f32.g
 *   is_min=false, swapped=true:  max(+0, x) -> s0=+0, s3=x, tst.f32.g
 *   is_min=true,  swapped=false: min(x, +0) -> s0=x, s3=+0, tst.f32.l
 *   is_min=true,  swapped=true:  min(+0, x) -> s0=+0, s3=x, tst.f32.l
 */
static bool match_standalone_zero_clamp_ex(pco_igrp *clamp, unsigned temps,
                                           pco_ref *raw_out, bool *swapped_out,
                                           bool *is_min_out)
{
   if (!clamp || !mask_prefix_group(clamp, temps) ||
       clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 || !clamp->hdr.w0p || clamp->hdr.w1p ||
       !output_sat_temp(clamp->dests.w[0], 1) ||
       !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(clamp->iss.is[2], PCO_IO_FT1) ||
       !group_io_is(clamp->iss.is[4], PCO_IO_FT1) ||
       clamp->instrs[PCO_OP_PHASE_2_PCK])
      return false;

   bool normal = output_sat_temp(clamp->srcs.s[0], 1) &&
                 pco_refs_are_equal(clamp->srcs.s[3], pco_zero, true);
   bool swapped = !normal && pco_refs_are_equal(clamp->srcs.s[0], pco_zero, true) &&
                  output_sat_temp(clamp->srcs.s[3], 1);
   if (!normal && !swapped)
      return false;

   const pco_instr *p0 = clamp->instrs[PCO_OP_PHASE_0];
   const pco_instr *p1 = clamp->instrs[PCO_OP_PHASE_1];
   const pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   const pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
   if (!p0 || p0->op != PCO_OP_MBYP || !group_io_is(p0->src[0], PCO_IO_S0) ||
       !group_io_is(p0->dest[0], PCO_IO_FT0) || pco_ref_has_mods_set(p0->src[0]) ||
       !p1 || p1->op != PCO_OP_MBYP || !group_io_is(p1->src[0], PCO_IO_S3) ||
       !group_io_is(p1->dest[0], PCO_IO_FT1) || pco_ref_has_mods_set(p1->src[0]) ||
       !test || test->op != PCO_OP_TST || !pco_ref_is_null(test->dest[1]) ||
       pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
       !group_io_is(test->src[0], PCO_IO_IS1) || !group_io_is(test->src[1], PCO_IO_IS2) ||
       pco_ref_has_mods_set(test->src[0]) || pco_ref_has_mods_set(test->src[1]) ||
       !movc_writes_full_word(move) || !group_io_is(move->dest[0], PCO_IO_W0) ||
       !pco_ref_is_null(move->dest[1]) ||
       !group_io_is(move->src[0], PCO_IO_FTT) || !group_io_is(move->src[1], PCO_IO_FT0) ||
       !group_io_is(move->src[2], PCO_IO_IS4))
      return false;

   enum pco_tst_op_main tst_op = pco_instr_get_tst_op_main(test);
   if (tst_op != PCO_TST_OP_MAIN_GREATER && tst_op != PCO_TST_OP_MAIN_LESS)
      return false;

   *raw_out = swapped ? clamp->srcs.s[3] : clamp->srcs.s[0];
   *swapped_out = swapped;
   if (is_min_out)
      *is_min_out = (tst_op == PCO_TST_OP_MAIN_LESS);
   return true;
}

static bool match_standalone_zero_clamp(pco_igrp *clamp, unsigned temps,
                                        pco_ref *raw_out, bool *swapped_out)
{
   bool is_min = false;
   return match_standalone_zero_clamp_ex(clamp, temps, raw_out, swapped_out, &is_min) && !is_min;
}

static bool temp_dead_after_igrp(pco_igrp *after, pco_ref temp)
{
   const uint64_t bit = BITFIELD64_BIT(temp.val);
   for (pco_igrp *g = pco_next_igrp(after); g; g = pco_next_igrp(g)) {
      if (group_temp_mask(g->srcs.s, ARRAY_SIZE(g->srcs.s)) & bit)
         return false;
      pco_foreach_instr_in_igrp (op, g) {
         pco_foreach_instr_src (src, op)
            if (overlaps_temp(*src, temp))
               return false;
      }
      if (g->hdr.cc == PCO_CC_E1_ZX &&
          (group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w)) & bit))
         return true;
      pco_foreach_instr_in_igrp (op, g) {
         if (op->op == PCO_OP_SMP || op->op == PCO_OP_LD)
            return false;
      }
   }
   return true;
}

/* Keep P1's original result and fold a following max(x, +0) or max(+0, x)
 * into the spare P2 slots. max(x, +0) uses PCK.ZERO + tst.f32.gzero without
 * touching P1; max(+0, x) uses FTE(+0) + tst.f32.less whenever S4/S5 is free
 * (bit-exact for NaN and -0.0), or falls back to PCK.ZERO + tst.f32.gzero
 * when shader FP controls allow standard maxNum semantics.
 */
static bool fold_clamp_into_paired_fma(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   bool progress = false;
   pco_foreach_igrp_in_block (fma, block) {
      pco_instr *p0 = fma->instrs[PCO_OP_PHASE_0];
      if (fma->hdr.oporg != PCO_OPORG_P0_P1 || !fma->hdr.w0p || !fma->hdr.w1p ||
          !mask_prefix_group(fma, temps) ||
          !(plain_phase_fma(p0, PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
            plain_phase_mul(p0, PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
            plain_phase_add(p0, PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0)) ||
          !group_io_is(fma->iss.is[4], PCO_IO_FT0) ||
          !group_io_is(fma->iss.is[5], PCO_IO_FT1) ||
          !pco_ref_is_null(fma->iss.is[1]) || !pco_ref_is_null(fma->iss.is[2]) ||
          !output_sat_temp(fma->dests.w[0], 1) ||
          overlaps_temp(fma->dests.w[0], fma->dests.w[1]))
         continue;

      pco_igrp *clamp = NULL;
      bool swapped = false;
      pco_igrp *cand = pco_next_igrp(fma);
      for (unsigned gap = 0; gap <= 2 && cand && cand->parent_block == block;
           ++gap, cand = pco_next_igrp(cand)) {
         pco_ref raw;
         bool is_swapped = false;
         if (match_standalone_zero_clamp(cand, temps, &raw, &is_swapped) &&
             pco_refs_are_equal(raw, fma->dests.w[0], true)) {
            clamp = cand;
            swapped = is_swapped;
            break;
         }
         if (!mask_prefix_group(cand, temps) || group_writes_predicate(cand))
            break;
      }
      if (!clamp)
         continue;

      const pco_ref raw = fma->dests.w[0];
      const pco_ref dst = clamp->dests.w[0];
      const bool redirect = !pco_refs_are_equal(dst, raw, true);
      if (redirect && (overlaps_temp(dst, fma->dests.w[1]) || !temp_dead_after_igrp(clamp, raw)))
         continue;

      bool ok = true;
      for (pco_igrp *g = pco_next_igrp(fma); g != clamp; g = pco_next_igrp(g)) {
         if (!mask_prefix_group(g, temps) || group_writes_predicate(g) ||
             !lighting_groups_commute(clamp, g) ||
             (redirect && (group_temp_mask(g->srcs.s, ARRAY_SIZE(g->srcs.s)) & BITFIELD64_BIT(raw.val)))) {
            ok = false;
            break;
         }
      }
      if (!ok)
         continue;

      const bool use_fte_less = swapped && pco_ref_is_null(fma->iss.is[0]) &&
                                pco_ref_is_null(fma->srcs.s[5]);
      if (swapped && !use_fte_less && !block->parent_func->parent_shader->allows_output_fp_rewrites)
         continue;

      pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
      pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
      ralloc_steal(fma, test);
      ralloc_steal(fma, move);
      test->parent_igrp = fma;
      move->parent_igrp = fma;
      fma->instrs[PCO_OP_PHASE_2_TST] = test;
      fma->instrs[PCO_OP_PHASE_2_MOV] = move;
      clamp->instrs[PCO_OP_PHASE_2_TST] = NULL;
      clamp->instrs[PCO_OP_PHASE_2_MOV] = NULL;

      fma->iss.is[1] = pco_ref_io(PCO_IO_FT0);
      if (use_fte_less) {
         unsigned zero_slot = pco_ref_is_null(fma->srcs.s[4]) ? 4 : 5;
         fma->srcs.s[zero_slot] = pco_zero;
         fma->iss.is[0] = pco_ref_io(zero_slot == 4 ? PCO_IO_S4 : PCO_IO_S5);
         fma->iss.is[2] = pco_ref_io(PCO_IO_FTE);
         fma->iss.is[4] = pco_ref_io(PCO_IO_FT0);
         pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_LESS);
         pco_instr_set_phase2end(test, true);
         test->src[1] = pco_ref_io(PCO_IO_IS2);
         move->src[1] = pco_ref_io(PCO_IO_FTE);
         move->src[2] = pco_ref_io(PCO_IO_IS4);
      } else {
         pco_instr *pack = pco_pck_(fma->parent_func, pco_ref_io(PCO_IO_FT2),
                                    pco_ref_null(), .pck_fmt = PCO_PCK_FMT_ZERO);
         pack->phase = PCO_OP_PHASE_2_PCK;
         pack->parent_igrp = fma;
         ralloc_steal(fma, pack);
         fma->instrs[PCO_OP_PHASE_2_PCK] = pack;
         fma->variant.instr[PCO_OP_PHASE_2_PCK].main = pco_pck_variant(pack);
         pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_GZERO);
         pco_instr_set_phase2end(test, false);
         test->src[1] = pco_ref_null();
         fma->iss.is[2] = pco_ref_null();
         fma->iss.is[4] = pco_ref_io(PCO_IO_FT2);
         move->src[1] = pco_ref_io(PCO_IO_FT0);
         move->src[2] = pco_ref_io(PCO_IO_IS4);
      }
      if (redirect)
         fma->dests.w[0] = dst;
      fma->hdr.oporg = PCO_OPORG_P0_P1_P2;
      fma->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
      /* Once MOVC is present, route the P1 result explicitly through its
       * second writeback on both sides of the comparison. */
      pco_ref ft1 = pco_ref_io(PCO_IO_FT1);
      add_movc_writeback(fma, move, fma->dests.w[1], ft1, ft1);
      fma->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);

      list_del(&clamp->link);
      ralloc_free(clamp);
      progress = true;
   }
   if (progress) {
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
   }
   return progress;
}

static bool single_alu_group_for_phase1(pco_igrp *alu, unsigned temps)
{
   if (!alu || alu->hdr.oporg != PCO_OPORG_P0 || !alu->hdr.w0p || alu->hdr.w1p ||
       !mask_prefix_group(alu, temps) || !internal_temp_group_safe(alu, 0) ||
       !output_sat_temp(alu->dests.w[0], 1) ||
       !group_io_is(alu->iss.is[4], PCO_IO_FT0) ||
       !pco_ref_is_null(alu->iss.is[0]) ||
       !pco_ref_is_null(alu->iss.is[5]) ||
       !pco_ref_is_null(alu->srcs.s[3]) ||
       !pco_ref_is_null(alu->srcs.s[4]) ||
       !pco_ref_is_null(alu->srcs.s[5]))
      return false;
   pco_instr *op = alu->instrs[PCO_OP_PHASE_0];
   if (!op)
      return false;
   unsigned n = 0;
   if (op->op == PCO_OP_MBYP && group_io_is(op->src[0], PCO_IO_S0) &&
       group_io_is(op->dest[0], PCO_IO_FT0) && !pco_ref_has_mods_set(op->src[0]))
      n = 1;
   else if (plain_phase_add(op, PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
            plain_phase_mul(op, PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0))
      n = 2;
   else if (plain_phase_fma(op, PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0))
      n = 3;
   else
      return false;
   return lighting_phase1_inputs(alu, n);
}

/* Pair any standalone max(x, +0) / max(+0, x) / min(x, +0) / min(+0, x) with a
 * nearby single-phase ALU group by moving the ALU to P1 and placing the zero-
 * clamp in P0/P2 with PCK.ZERO (requiring no P1 or S5 slot for +0).
 * Co-issuing allows TEMP WAR (earlier reads r, later writes r) because Rogue
 * latches all S0..S5 inputs before W0/W1 writebacks.
 */
static bool pair_zero_clamp_with_single_alu(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   bool progress = false;
   pco_igrp *next_clamp = NULL;
   for (pco_igrp *clamp = pco_first_igrp(block);
        clamp && clamp->parent_block == block;
        clamp = next_clamp) {
      next_clamp = pco_next_igrp(clamp);
      if (clamp == pco_first_igrp(block))
         continue;
      pco_ref raw;
      bool swapped = false, is_min = false;
      if (!match_standalone_zero_clamp_ex(clamp, temps, &raw, &swapped, &is_min) ||
          !ref_src_map_valid(raw, PCO_IO_S0, NULL) ||
          (is_min && !ref_src_map_valid(raw, PCO_IO_S1, NULL)))
         continue;

      const bool allow_gzero_swap = block->parent_func->parent_shader->allows_output_fp_rewrites;
      const uint64_t clamp_r = group_temp_mask(clamp->srcs.s, ARRAY_SIZE(clamp->srcs.s));
      const uint64_t clamp_w = group_temp_mask(clamp->dests.w, ARRAY_SIZE(clamp->dests.w));
      pco_igrp *target = NULL;
      /* Search backward first (hoist clamp into an earlier spare P0 ALU). */
      pco_igrp *cur = pco_prev_igrp(clamp);
      for (unsigned dist = 0; dist < 6 && cur && cur->parent_block == block;
           ++dist, cur = pco_prev_igrp(cur)) {
         if (!mask_prefix_group(cur, temps) || group_writes_predicate(cur))
            break;
         uint64_t cur_w = group_temp_mask(cur->dests.w, ARRAY_SIZE(cur->dests.w));
         if (single_alu_group_for_phase1(cur, temps) &&
             !(cur_w & (clamp_r | clamp_w)) &&
             (is_min || !swapped || cur->instrs[PCO_OP_PHASE_0]->num_srcs < 3 || allow_gzero_swap)) {
            target = cur;
            break;
         }
         if (!lighting_groups_commute(clamp, cur))
            break;
      }
      /* Otherwise search forward (sink clamp into a later spare P0 ALU). */
      if (!target) {
         cur = pco_next_igrp(clamp);
         for (unsigned dist = 0; dist < 6 && cur && cur->parent_block == block;
              ++dist, cur = pco_next_igrp(cur)) {
            if (!mask_prefix_group(cur, temps) || group_writes_predicate(cur))
               break;
            uint64_t cur_r = group_temp_mask(cur->srcs.s, ARRAY_SIZE(cur->srcs.s));
            uint64_t cur_w = group_temp_mask(cur->dests.w, ARRAY_SIZE(cur->dests.w));
            if (single_alu_group_for_phase1(cur, temps) &&
                !(clamp_w & (cur_r | cur_w)) &&
                (is_min || !swapped || cur->instrs[PCO_OP_PHASE_0]->num_srcs < 3 || allow_gzero_swap)) {
               target = cur;
               break;
            }
            if (!lighting_groups_commute(clamp, cur))
               break;
         }
      }
      if (!target) {
         /* Canonicalize standalone min(+0, x) -> min(x, +0) so runtime NaN selects +0. */
         if (is_min && swapped && !block->parent_func->parent_shader->nir->info.float_controls_execution_mode) {
            clamp->srcs.s[0] = raw;
            clamp->srcs.s[3] = pco_zero;
            progress = true;
         }
         continue;
      }

      pco_instr *op = target->instrs[PCO_OP_PHASE_0];
      const pco_ref alu_dest = target->dests.w[0];
      const unsigned n = op->num_srcs;
      for (unsigned s = 0; s < n; ++s) {
         op->src[s] = pco_ref_io(PCO_IO_S3 + s);
         target->srcs.s[3 + s] = target->srcs.s[s];
      }
      for (unsigned s = n; s < 3; ++s)
         target->srcs.s[3 + s] = pco_ref_null();
      op->dest[0] = pco_ref_io(PCO_IO_FT1);
      op->phase = PCO_OP_PHASE_1;
      target->instrs[PCO_OP_PHASE_1] = op;
      switch (op->op) {
      case PCO_OP_MBYP: target->variant.instr[PCO_OP_PHASE_1].main = pco_mbyp_variant(op); break;
      case PCO_OP_FADD: target->variant.instr[PCO_OP_PHASE_1].main = pco_fadd_variant(op); break;
      case PCO_OP_FMUL: target->variant.instr[PCO_OP_PHASE_1].main = pco_fmul_variant(op); break;
      case PCO_OP_FMAD: target->variant.instr[PCO_OP_PHASE_1].main = pco_fmad_variant(op); break;
      default: UNREACHABLE("Cannot move this opcode to phase 1");
      }

      pco_ref p0_src = pco_ref_io(PCO_IO_S0);
      if (is_min)
         p0_src = pco_ref_neg(p0_src);
      pco_instr *value = pco_mbyp_(target->parent_func, pco_ref_io(PCO_IO_FT0), p0_src);
      value->phase = PCO_OP_PHASE_0;
      value->parent_igrp = target;
      ralloc_steal(target, value);
      target->instrs[PCO_OP_PHASE_0] = value;
      target->variant.instr[PCO_OP_PHASE_0].main = pco_mbyp_variant(value);
      target->srcs.s[0] = raw;
      target->srcs.s[1] = is_min ? raw : pco_ref_null();
      target->srcs.s[2] = pco_ref_null();
      target->dests.w[0] = clamp->dests.w[0];

      const bool use_fte_less = !is_min && swapped && n < 3;
      pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
      pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
      ralloc_steal(target, test);
      ralloc_steal(target, move);
      test->parent_igrp = target;
      move->parent_igrp = target;
      target->instrs[PCO_OP_PHASE_2_TST] = test;
      target->instrs[PCO_OP_PHASE_2_MOV] = move;
      clamp->instrs[PCO_OP_PHASE_2_TST] = NULL;
      clamp->instrs[PCO_OP_PHASE_2_MOV] = NULL;

      target->iss.is[1] = pco_ref_io(PCO_IO_FT0);
      if (use_fte_less) {
         unsigned zero_slot = 3 + n;
         target->srcs.s[zero_slot] = pco_zero;
         target->iss.is[0] = pco_ref_io(zero_slot == 4 ? PCO_IO_S4 : PCO_IO_S5);
         target->iss.is[2] = pco_ref_io(PCO_IO_FTE);
         target->iss.is[4] = pco_ref_io(PCO_IO_FT0);
         pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_LESS);
         pco_instr_set_phase2end(test, true);
         test->src[1] = pco_ref_io(PCO_IO_IS2);
         move->src[1] = pco_ref_io(PCO_IO_FTE);
         move->src[2] = pco_ref_io(PCO_IO_IS4);
      } else {
         pco_instr *pack = pco_pck_(target->parent_func, pco_ref_io(PCO_IO_FT2),
                                    pco_ref_null(), .pck_fmt = PCO_PCK_FMT_ZERO);
         pack->phase = PCO_OP_PHASE_2_PCK;
         pack->parent_igrp = target;
         ralloc_steal(target, pack);
         target->instrs[PCO_OP_PHASE_2_PCK] = pack;
         target->variant.instr[PCO_OP_PHASE_2_PCK].main = pco_pck_variant(pack);
         pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_GZERO);
         pco_instr_set_phase2end(test, false);
         test->src[1] = pco_ref_null();
         target->iss.is[0] = is_min ? pco_ref_io(PCO_IO_S1) : pco_ref_null();
         target->iss.is[2] = pco_ref_null();
         target->iss.is[4] = pco_ref_io(PCO_IO_FT2);
         move->src[1] = pco_ref_io(is_min ? PCO_IO_FTE : PCO_IO_FT0);
         move->src[2] = pco_ref_io(PCO_IO_IS4);
      }
      target->hdr.oporg = PCO_OPORG_P0_P1_P2;
      target->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
      pco_ref ft1 = pco_ref_io(PCO_IO_FT1);
      add_movc_writeback(target, move, alu_dest, ft1, ft1);
      target->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);

      list_del(&clamp->link);
      ralloc_free(clamp);
      progress = true;
   }
   if (progress) {
      unsigned index = 0;
      pco_foreach_igrp_in_block (g, block)
         g->index = index++;
   }
   return progress;
}

/* The admitted groups use only direct inputs and scalar TEMP writebacks. */
static bool lighting_groups_commute(pco_igrp *left, pco_igrp *right)
{
   uint64_t lread = group_temp_mask(left->srcs.s, ARRAY_SIZE(left->srcs.s));
   uint64_t lwrite = group_temp_mask(left->dests.w, ARRAY_SIZE(left->dests.w));
   uint64_t rread = group_temp_mask(right->srcs.s, ARRAY_SIZE(right->srcs.s));
   uint64_t rwrite = group_temp_mask(right->dests.w, ARRAY_SIZE(right->dests.w));
   return !(lwrite & (rread | rwrite)) && !(rwrite & lread);
}

static bool lighting_phase1_inputs(pco_igrp *group, unsigned count)
{
   for (unsigned s = 0; s < count; ++s) {
      pco_ref src = group->srcs.s[s];
      if (!pco_ref_is_reg(src) || pco_ref_get_bits(src) != 32 ||
          !pco_ref_is_scalar(src) ||
          !ref_src_map_valid(src, PCO_IO_S3 + s, NULL))
         return false;
      enum pco_reg_class bank = pco_ref_get_reg_class(src);
      if (bank != PCO_REG_CLASS_TEMP && bank != PCO_REG_CLASS_SHARED &&
          bank != PCO_REG_CLASS_CONST)
         return false;
   }
   return true;
}

static void move_lighting_phase1(pco_igrp *into, pco_igrp *from)
{
   const pco_ref dest = from->dests.w[0];
   const pco_ref ft1 = pco_ref_io(PCO_IO_FT1);
   pco_instr *op = from->instrs[PCO_OP_PHASE_0];
   for (unsigned s = 0; s < op->num_srcs; ++s) {
      op->src[s].val = PCO_IO_S3 + s;
      into->srcs.s[3 + s] = from->srcs.s[s];
   }
   op->dest[0] = ft1;
   op->phase = PCO_OP_PHASE_1;
   op->parent_igrp = into;
   ralloc_steal(into, op);
   ralloc_free(into->instrs[PCO_OP_PHASE_1]);
   into->instrs[PCO_OP_PHASE_1] = op;
   switch (op->op) {
   case PCO_OP_MBYP: into->variant.instr[PCO_OP_PHASE_1].main = pco_mbyp_variant(op); break;
   case PCO_OP_FADD: into->variant.instr[PCO_OP_PHASE_1].main = pco_fadd_variant(op); break;
   case PCO_OP_FMUL: into->variant.instr[PCO_OP_PHASE_1].main = pco_fmul_variant(op); break;
   case PCO_OP_FMAD: into->variant.instr[PCO_OP_PHASE_1].main = pco_fmad_variant(op); break;
   default: UNREACHABLE("Cannot move this opcode to phase 1");
   }

   pco_instr *test = into->instrs[PCO_OP_PHASE_2_TST];
   if (test) {
      pco_instr *move = into->instrs[PCO_OP_PHASE_2_MOV];
      pco_instr *pack = pco_pck_(into->parent_func, pco_ref_io(PCO_IO_FT2),
                                pco_ref_null(), .pck_fmt = PCO_PCK_FMT_ZERO);
      pack->phase = PCO_OP_PHASE_2_PCK;
      pack->parent_igrp = into;
      ralloc_steal(into, pack);
      into->instrs[PCO_OP_PHASE_2_PCK] = pack;
      into->variant.instr[PCO_OP_PHASE_2_PCK].main = pco_pck_variant(pack);
      pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_GZERO);
      pco_instr_set_phase2end(test, false);
      test->src[1] = pco_ref_null();
      into->iss.is[2] = pco_ref_null();
      into->iss.is[4] = pco_ref_io(PCO_IO_FT2);
      into->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
      add_movc_writeback(into, move, dest, ft1, ft1);
      into->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
   } else {
      into->hdr.oporg = PCO_OPORG_P0_P1;
      into->hdr.w1p = true;
      into->dests.w[1] = dest;
      into->iss.is[5] = ft1;
   }
   into->variant.iss = pco_igrp_iss_variant(into);

   list_del(&from->link);
   ralloc_free(from);
}

/* The first FMA's destination is dead until that FMA. Reuse it for the
 * first shared input so both copies, and then both FMAs, can co-issue.
 */
static bool pair_fmas_with_shared_inputs(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   pco_foreach_igrp_in_block (copy, block) {
      const pco_instr *bypass = copy->instrs[PCO_OP_PHASE_0];
      if (!bypass || bypass->op != PCO_OP_MBYP)
         continue;

      pco_igrp *first = pco_next_igrp(copy);
      pco_igrp *other_copy = pco_next_igrp(first);
      pco_igrp *second = pco_next_igrp(other_copy);
      if (!second || second->parent_block != block)
         continue;

      pco_igrp *window[] = { copy, first, other_copy, second };
      bool valid = true;
      for (unsigned i = 0; i < ARRAY_SIZE(window); ++i) {
         pco_igrp *group = window[i];
         valid &= group->hdr.oporg == PCO_OPORG_P0 && group->hdr.w0p && !group->hdr.w1p &&
                  mask_prefix_group(group, temps) && output_sat_temp(group->dests.w[0], 1) &&
                  group_io_is(group->iss.is[4], PCO_IO_FT0) &&
                  pco_ref_is_null(group->iss.is[5]) && pco_ref_is_null(group->srcs.s[3]) &&
                  pco_ref_is_null(group->srcs.s[4]) && pco_ref_is_null(group->srcs.s[5]);
      }
      const pco_instr *other_bypass = other_copy->instrs[PCO_OP_PHASE_0];
      if (!valid || !other_bypass || other_bypass->op != PCO_OP_MBYP ||
          !group_io_is(bypass->src[0], PCO_IO_S0) || !group_io_is(bypass->dest[0], PCO_IO_FT0) ||
          !group_io_is(other_bypass->src[0], PCO_IO_S0) ||
          !group_io_is(other_bypass->dest[0], PCO_IO_FT0) ||
          pco_ref_has_mods_set(bypass->src[0]) || pco_ref_has_mods_set(other_bypass->src[0]) ||
          !pco_ref_is_reg(copy->srcs.s[0]) || !pco_ref_is_reg(other_copy->srcs.s[0]) ||
          pco_ref_get_reg_class(copy->srcs.s[0]) != PCO_REG_CLASS_SHARED ||
          pco_ref_get_reg_class(other_copy->srcs.s[0]) != PCO_REG_CLASS_SHARED ||
          !plain_phase_fma(first->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
          !plain_phase_fma(second->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
          !lighting_phase1_inputs(other_copy, 1) || !lighting_phase1_inputs(second, 3) ||
          !lighting_groups_commute(first, second))
         continue;

      pco_ref input = copy->dests.w[0];
      pco_ref scratch = first->dests.w[0];
      if (!pco_refs_are_equal(input, other_copy->dests.w[0], true) ||
          !pco_refs_are_equal(input, first->srcs.s[1], true) ||
          !pco_refs_are_equal(input, second->srcs.s[1], true) ||
          overlaps_temp(scratch, input) ||
          overlaps_temp(first->srcs.s[0], input) || overlaps_temp(first->srcs.s[2], input) ||
          overlaps_temp(first->srcs.s[0], scratch) || overlaps_temp(first->srcs.s[2], scratch) ||
          !ref_src_map_valid(scratch, PCO_IO_S1, NULL))
         continue;

      copy->dests.w[0] = scratch;
      first->srcs.s[1] = scratch;
      move_lighting_phase1(copy, other_copy);
      move_lighting_phase1(first, second);
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
      return true;
   }
   return false;
}

/* Keep both F32 dot products in their original accumulation order:
 * A; clamp(FMA(A)); B; FMA(B) -> A+B; clamp(FMA(A))+FMA(B).
 */
static bool pair_lighting_accumulators(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   pco_foreach_igrp_in_block (first, block) {
      pco_igrp *clamp = pco_next_igrp(first);
      pco_igrp *mul = pco_next_igrp(clamp);
      pco_igrp *second = pco_next_igrp(mul);
      if (!second || second->parent_block != block)
         return false;
      pco_igrp *groups[] = { first, clamp, mul, second };
      bool legal = true;
      for (unsigned i = 0; i < ARRAY_SIZE(groups); ++i) {
         pco_igrp *group = groups[i];
         legal &= mask_prefix_group(group, temps) && group->hdr.w0p &&
                  !group->hdr.w1p && !group->hdr.atom &&
                  group->hdr.oporg == (i == 1 ? PCO_OPORG_P0_P1_P2 : PCO_OPORG_P0);
      }
      if (!legal ||
          !plain_phase_fma(first->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
          !plain_phase_fma(clamp->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
          !plain_phase_mul(mul->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
          !plain_phase_fma(second->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
          !group_io_is(first->iss.is[4], PCO_IO_FT0) ||
          !group_io_is(mul->iss.is[4], PCO_IO_FT0) ||
          !group_io_is(second->iss.is[4], PCO_IO_FT0) ||
          !pco_refs_are_equal(first->dests.w[0], clamp->srcs.s[2], true) ||
          !pco_refs_are_equal(mul->dests.w[0], second->srcs.s[2], true) ||
          !lighting_phase1_inputs(mul, 2) || !lighting_phase1_inputs(second, 3) ||
          !lighting_groups_commute(first, mul) ||
          !lighting_groups_commute(clamp, mul) ||
          !lighting_groups_commute(clamp, second))
         continue;

      const pco_instr *zero = clamp->instrs[PCO_OP_PHASE_1];
      const pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
      const pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
      if (!zero || zero->op != PCO_OP_MBYP ||
          !group_io_is(zero->src[0], PCO_IO_S3) ||
          !group_io_is(zero->dest[0], PCO_IO_FT1) ||
          pco_ref_has_mods_set(zero->src[0]) ||
          !pco_refs_are_equal(clamp->srcs.s[3], pco_zero, true) ||
          !test || test->op != PCO_OP_TST ||
          pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
          pco_instr_get_tst_op_main(test) != PCO_TST_OP_MAIN_GREATER ||
          !pco_ref_is_null(test->dest[1]) ||
          !group_io_is(test->src[0], PCO_IO_IS1) ||
          !group_io_is(test->src[1], PCO_IO_IS2) ||
          pco_ref_has_mods_set(test->src[0]) || pco_ref_has_mods_set(test->src[1]) ||
          !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
          !group_io_is(clamp->iss.is[2], PCO_IO_FT1) ||
          !group_io_is(clamp->iss.is[4], PCO_IO_FT1) ||
          clamp->instrs[PCO_OP_PHASE_2_PCK] ||
          !movc_writes_full_word(move) ||
          !group_io_is(move->dest[0], PCO_IO_W0) ||
          !pco_ref_is_null(move->dest[1]) ||
          !group_io_is(move->src[0], PCO_IO_FTT) ||
          !group_io_is(move->src[1], PCO_IO_FT0) ||
          !group_io_is(move->src[2], PCO_IO_IS4))
         continue;

      move_lighting_phase1(first, mul);
      move_lighting_phase1(clamp, second);
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
      return true;
   }
   return false;
}

static bool packed_zero_ft2(pco_igrp *g)
{
   const pco_instr *pck = g->instrs[PCO_OP_PHASE_2_PCK];
   return pck && pck->op == PCO_OP_PCK &&
          pco_instr_get_pck_fmt(pck) == PCO_PCK_FMT_ZERO &&
          group_io_is(pck->dest[0], PCO_IO_FT2);
}

static bool packed_mask_writeback(pco_igrp *g, enum pco_io yes)
{
   const pco_instr *mov = g->instrs[PCO_OP_PHASE_2_MOV];
   return movc_writes_full_word(mov) &&
          group_io_is(mov->src[1], yes) && group_io_is(mov->src[2], PCO_IO_IS4) &&
          group_io_is(g->iss.is[4], PCO_IO_FT2) && packed_zero_ft2(g);
}

static bool packed_p0_write(pco_igrp *g)
{
   const pco_instr *test = g->instrs[PCO_OP_PHASE_2_TST];
   return test && test->op == PCO_OP_TST &&
          pco_refs_are_equal(test->dest[1], pco_p0, true);
}

/* The initial diffuse clamp initializes masked lanes to +0. The
 * narrowed clamp also clears lanes that will skip the terminal test.
 */
static bool packed_zero_or_spec_mask(pco_igrp *select, pco_igrp *clamp,
                                     pco_ref mask, pco_ref spec)
{
   const pco_instr *mov = clamp->instrs[PCO_OP_PHASE_2_MOV];
   const pco_instr *zero = clamp->instrs[PCO_OP_PHASE_1];
   if (select->hdr.cc != PCO_CC_E1_Z1 || !packed_p0_write(select) ||
       !packed_mask_writeback(select, PCO_IO_FTE) ||
       !group_io_is(select->iss.is[0], PCO_IO_S2) ||
       !pco_refs_are_equal(select->srcs.s[2], spec, true) ||
       clamp->hdr.cc != PCO_CC_E1_Z1 || !packed_p0_write(clamp) ||
       !pco_refs_are_equal(clamp->dests.w[1], mask, true) ||
       !pco_refs_are_equal(clamp->srcs.s[4], mask, true) ||
       !group_io_is(clamp->iss.is[0], PCO_IO_S4) ||
       !group_io_is(clamp->iss.is[5], PCO_IO_FT1) ||
       !movc_writes_full_word(mov) ||
       !group_io_is(mov->src[3], PCO_IO_FTE) ||
       !group_io_is(mov->src[4], PCO_IO_IS5) ||
       !zero || zero->op != PCO_OP_MBYP || !group_io_is(zero->dest[0], PCO_IO_FT1) ||
       !group_io_is(zero->src[0], PCO_IO_S3) || pco_ref_has_mods_set(zero->src[0]) ||
       !pco_refs_are_equal(clamp->srcs.s[3], pco_zero, true))
      return false;

   uint64_t bit = BITFIELD64_BIT(mask.val);
   for (pco_igrp *g = pco_next_igrp(clamp); g != select; g = pco_next_igrp(g))
      if (g->hdr.cc != PCO_CC_E1_Z1 || group_writes_predicate(g) ||
          (group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w)) & bit))
         return false;

   for (pco_igrp *g = pco_prev_igrp(clamp); g; g = pco_prev_igrp(g)) {
      if (!group_writes_predicate(g) &&
          !(group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w)) & bit))
         continue;
      const pco_instr *test = g->instrs[PCO_OP_PHASE_2_TST];
      return g->hdr.cc == PCO_CC_E1_ZX && packed_p0_write(g) &&
             pco_refs_are_equal(g->dests.w[0], mask, true) &&
             !overlaps_temp(g->dests.w[1], mask) &&
             packed_mask_writeback(g, PCO_IO_FT0) &&
             pco_instr_get_tst_type_main(test) == PCO_TST_TYPE_MAIN_F32 &&
             pco_instr_get_tst_op_main(test) == PCO_TST_OP_MAIN_GZERO &&
             group_io_is(g->iss.is[1], PCO_IO_FT0) &&
             group_io_is(test->src[0], PCO_IO_IS1) &&
             pco_ref_is_null(test->src[1]);
   }
   return false;
}

static bool packed_literal_bypass(const pco_instr *op, enum pco_io src,
                                  enum pco_io dst)
{
   return op && op->op == PCO_OP_MBYP && group_io_is(op->src[0], src) &&
          !pco_ref_has_mods_set(op->src[0]) && group_io_is(op->dest[0], dst);
}

static void attach_packed_phase1_fma(pco_igrp *g, pco_ref dest,
                                     pco_ref a, pco_ref b, pco_ref c)
{
   pco_instr *fma = pco_fmad_(g->parent_func, pco_ref_io(PCO_IO_FT1),
                             pco_ref_io(PCO_IO_S3), pco_ref_io(PCO_IO_S4),
                             pco_ref_io(PCO_IO_S5));
   fma->phase = PCO_OP_PHASE_1;
   fma->parent_igrp = g;
   ralloc_steal(g, fma);
   g->instrs[PCO_OP_PHASE_1] = fma;
   g->variant.instr[PCO_OP_PHASE_1].main = pco_fmad_variant(fma);
   g->hdr.oporg = PCO_OPORG_P0_P1;
   g->hdr.w1p = true;
   g->srcs.s[3] = a;
   g->srcs.s[4] = b;
   g->srcs.s[5] = c;
   g->dests.w[1] = dest;
   g->iss.is[5] = pco_ref_io(PCO_IO_FT1);
   g->variant.iss = pco_igrp_iss_variant(g);
}

/* Initialize the mask at the last unconditional color selection, using
 * its existing zero pack. The reflection slice then only writes its dot.
 */
static bool initialize_mask_before_reflection(pco_igrp *clamp, pco_ref mask)
{
   const uint64_t bit = BITFIELD64_BIT(mask.val);
   const unsigned temps = clamp->parent_func->temps;
   for (pco_igrp *group = pco_prev_igrp(clamp); group; group = pco_prev_igrp(group)) {
      if ((group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) |
           group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w))) & bit)
         return false;
      pco_foreach_instr_in_igrp (op, group) {
         pco_foreach_instr_src (src, op)
            if (overlaps_temp(*src, mask))
               return false;
         pco_foreach_instr_dest (dst, op)
            if (overlaps_temp(*dst, mask))
               return false;
      }
      if (group->hdr.cc == PCO_CC_E1_Z1 && !group_writes_predicate(group))
         continue;

      pco_instr *move = group->instrs[PCO_OP_PHASE_2_MOV];
      if (!mask_prefix_group(group, temps) || group->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
          !packed_zero_ft2(group) || !movc_writes_full_word(move) ||
          !pco_ref_is_null(move->dest[1]) || !pco_ref_is_null(group->dests.w[1]) ||
          !pco_ref_is_null(group->iss.is[5]) || group->hdr.w1p)
         return false;

      pco_ref zero = pco_ref_io(PCO_IO_FT2);
      add_movc_writeback(group, move, mask, zero, zero);
      group->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
      return true;
   }
   return false;
}

/* The final threshold overwrites the mask wherever this test succeeds.
 * Everywhere else the mask must be zero. Forward the two phase results
 * directly and leave the ordered positive test in P2.
 */
static void simplify_packed_mask_clamp(pco_igrp *clamp, pco_igrp *select, pco_ref mask)
{
   pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   if (clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       !pco_refs_are_equal(clamp->dests.w[0], internal, true) ||
       !test || test->op != PCO_OP_TST ||
       pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_tst_op_main(test) != PCO_TST_OP_MAIN_GREATER ||
       !group_io_is(test->src[0], PCO_IO_IS1) ||
       !group_io_is(test->src[1], PCO_IO_IS2) ||
       !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(clamp->iss.is[2], PCO_IO_FT1) ||
       !move || !group_io_is(move->src[1], PCO_IO_FT0) ||
       !group_io_is(move->src[2], PCO_IO_IS4) ||
       !group_io_is(clamp->iss.is[4], PCO_IO_FT1))
      return;

   for (pco_igrp *group = pco_next_igrp(clamp); group; group = pco_next_igrp(group)) {
      if (group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) & BITFIELD64_BIT(mask.val))
         return;
      pco_foreach_instr_in_igrp (op, group)
         pco_foreach_instr_src (src, op)
            if (overlaps_temp(*src, mask))
               return;
      if (group == select)
         break;
   }

   clamp->srcs.s[4] = pco_ref_null();
   clamp->iss.is[0] = pco_ref_null();
   clamp->iss.is[2] = pco_ref_null();
   clamp->iss.is[4] = pco_ref_io(PCO_IO_FT0);
   clamp->variant.iss = pco_igrp_iss_variant(clamp);
   test->src[1] = pco_ref_null();
   pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_GZERO);
   pco_instr_set_phase2end(test, true);
   clamp->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
   clamp->instrs[PCO_OP_PHASE_2_MOV] = NULL;
   clamp->enc.len.instrs[PCO_OP_PHASE_2_MOV] = 0;
   ralloc_free(move);

   if (initialize_mask_before_reflection(clamp, mask)) {
      pco_instr *zero = clamp->instrs[PCO_OP_PHASE_1];
      clamp->instrs[PCO_OP_PHASE_1] = NULL;
      clamp->enc.len.instrs[PCO_OP_PHASE_1] = 0;
      ralloc_free(zero);
      clamp->srcs.s[3] = pco_ref_null();
      clamp->iss.is[5] = pco_ref_null();
      clamp->variant.iss = pco_igrp_iss_variant(clamp);
      clamp->hdr.oporg = PCO_OPORG_P0_P2;
      clamp->hdr.w1p = false;
      clamp->dests.w[1] = pco_ref_null();
   }
}

/* Form the packed BA word and the selected green together. A spare
 * phase computes the green coefficient for lanes that can take specular.
 * In all other lanes the zero mask preserves the original base green.
 */
static pco_igrp *fuse_packed_color_arithmetic(pco_igrp *ba, pco_igrp *select)
{
   pco_func *func = ba->parent_func;
   unsigned temps = func->temps;
   pco_common_data *common = &func->parent_shader->data.common;
   if (!select || !temps || temps > 64 || fegetround() != FE_TONEAREST ||
       common->shareds != common->fs_literals.start + common->fs_literals.count ||
       common->fs_literals.count >= MIN2(common->fs_literal_capacity, PCO_MAX_FS_LITERAL_DWORDS))
      return ba;

   pco_igrp *green = pco_next_igrp(select);
   pco_igrp *rg = green ? pco_next_igrp(green) : NULL;
   pco_igrp *clamp = select;
   for (unsigned i = 0; clamp && i < 4; ++i)
      clamp = pco_prev_igrp(clamp);
   pco_igrp *coef = clamp ? pco_prev_igrp(clamp) : NULL;
   if (!rg || !coef || pco_next_igrp(rg) != ba || !ba->hdr.end || !ba->hdr.olchk ||
       ba->hdr.oporg != PCO_OPORG_P0_P1_P2 || ba->hdr.cc != PCO_CC_E1_ZX ||
       ba->hdr.rpt != 1 || !pco_ref_is_null(ba->dests.w[1]) ||
       !terminal_zero_test(ba->instrs[PCO_OP_PHASE_2_TST]) ||
       !group_io_is(ba->iss.is[0], PCO_IO_S1) ||
       !group_io_is(ba->iss.is[1], PCO_IO_FTE) ||
       !group_io_is(ba->iss.is[4], PCO_IO_FT0) ||
       !packed_literal_bypass(ba->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_FT0) ||
       !packed_literal_bypass(ba->instrs[PCO_OP_PHASE_1], PCO_IO_S3, PCO_IO_FT1))
      return ba;

   pco_ref mask = select->dests.w[0], g = green->dests.w[0], spec = green->srcs.s[2];
   pco_ref gscale = green->srcs.s[0], packed_on = ba->srcs.s[0];
   pco_ref packed_off = pco_ref_hwreg(81, PCO_REG_CLASS_CONST);
   pco_instr *bmov = ba->instrs[PCO_OP_PHASE_2_MOV];
   if (!terminal_half_pair(rg, mask, g, temps) || rg->hdr.end ||
       !pco_refs_are_equal(mask, ba->srcs.s[1], true) ||
       !pco_refs_are_equal(g, green->srcs.s[1], true) ||
       !pco_refs_are_equal(packed_off, ba->srcs.s[3], true) ||
       !movc_writes_full_word(bmov) ||
       !group_io_is(bmov->src[1], PCO_IO_FT1) ||
       !group_io_is(bmov->src[2], PCO_IO_IS4) ||
       green->hdr.oporg != PCO_OPORG_P0 || green->hdr.cc != PCO_CC_E1_Z1 ||
       green->hdr.rpt != 1 || green->hdr.end || green->hdr.olchk ||
       !plain_phase_fma(green->instrs[PCO_OP_PHASE_0],
                         PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
       !power_positive_literal(common, spec) || !power_positive_literal(common, gscale) ||
       !power_positive_literal(common, packed_on) ||
       coef->hdr.oporg != PCO_OPORG_P0 || coef->hdr.cc != PCO_CC_E1_Z1 ||
       coef->hdr.rpt != 1 || coef->hdr.end || coef->hdr.olchk ||
       !pco_ref_is_null(coef->dests.w[1]) ||
       !coef->instrs[PCO_OP_PHASE_0] || coef->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FMAD ||
       !group_io_is(coef->iss.is[4], PCO_IO_FT0) ||
       !packed_zero_or_spec_mask(select, clamp, mask, spec))
      return ba;

   uint64_t gbit = BITFIELD64_BIT(g.val);
   pco_igrp *base = pco_prev_igrp(coef);
   for (; base; base = pco_prev_igrp(base))
      if (group_temp_mask(base->dests.w, ARRAY_SIZE(base->dests.w)) & gbit)
         break;
   pco_igrp *choice = base ? pco_prev_igrp(base) : NULL;
   const pco_instr *bsel = base ? base->instrs[PCO_OP_PHASE_2_MOV] : NULL;
   if (!choice || !mask_prefix_group(base, temps) || !mask_prefix_group(choice, temps) ||
       !pco_refs_are_equal(base->dests.w[0], g, true) ||
       !movc_writes_full_word(bsel) || !packed_zero_ft2(base) ||
       !group_io_is(bsel->src[1], PCO_IO_FT2) || !group_io_is(bsel->src[2], PCO_IO_IS4) ||
       !group_io_is(base->iss.is[4], PCO_IO_FTE) ||
       !group_io_is(base->iss.is[0], PCO_IO_S4) ||
       !pco_refs_are_equal(base->srcs.s[4], choice->dests.w[0], true) ||
       !packed_literal_bypass(choice->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_FT0) ||
       !packed_literal_bypass(choice->instrs[PCO_OP_PHASE_1], PCO_IO_S3, PCO_IO_FT1))
      return ba;

   pco_ref lo = choice->srcs.s[0], hi = choice->srcs.s[3], flag = choice->srcs.s[1];
   pco_instr *cmov = choice->instrs[PCO_OP_PHASE_2_MOV];
   if (!power_positive_literal(common, lo) || !power_positive_literal(common, hi) ||
       !output_sat_temp(flag, 1) || overlaps_temp(flag, g) || overlaps_temp(flag, mask) ||
       overlaps_temp(choice->dests.w[1], flag) ||
       !movc_writes_full_word(cmov) ||
       !group_io_is(cmov->src[1], PCO_IO_FT1) ||
       !group_io_is(cmov->src[2], PCO_IO_IS4) ||
       !group_io_is(choice->iss.is[4], PCO_IO_FT0))
      return ba;

   uint64_t flag_bit = BITFIELD64_BIT(flag.val);
   pco_igrp *flag_init = pco_prev_igrp(choice);
   for (; flag_init; flag_init = pco_prev_igrp(flag_init))
      if (group_temp_mask(flag_init->dests.w, ARRAY_SIZE(flag_init->dests.w)) & flag_bit)
         break;
   const pco_instr *fm = flag_init ? flag_init->instrs[PCO_OP_PHASE_2_MOV] : NULL;
   if (!flag_init || !mask_prefix_group(flag_init, temps) ||
       !pco_refs_are_equal(flag_init->dests.w[1], flag, true) ||
       !movc_writes_full_word(fm) || !packed_zero_ft2(flag_init) ||
       !group_io_is(fm->src[3], PCO_IO_FTE) || !group_io_is(fm->src[4], PCO_IO_IS5) ||
       !group_io_is(flag_init->iss.is[5], PCO_IO_FT2) ||
       !group_io_is(flag_init->iss.is[0], PCO_IO_S2) ||
       !power_positive_literal(common, flag_init->srcs.s[2]))
      return ba;

   pco_foreach_igrp_in_block (gcheck, ba->parent_block) {
      if (!internal_temp_group_safe(gcheck, temps))
         return ba;
      for (unsigned s = 0; s < ARRAY_SIZE(gcheck->srcs.s); ++s) {
         pco_ref src = gcheck->srcs.s[s];
         if (pco_ref_is_idx_reg(src) ||
             (gcheck != ba && pco_ref_is_reg(src) &&
              pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED &&
              src.val <= packed_on.val && packed_on.val - src.val < pco_ref_get_chans(src)))
            return ba;
      }
      for (unsigned w = 0; w < ARRAY_SIZE(gcheck->dests.w); ++w)
         if (pco_ref_is_idx_reg(gcheck->dests.w[w]))
            return ba;
      if (gcheck != ba) {
         pco_foreach_instr_in_igrp (op, gcheck)
            pco_foreach_instr_src (ref, op)
               if (pco_ref_is_reg(*ref) &&
                   pco_ref_get_reg_class(*ref) == PCO_REG_CLASS_SHARED &&
                   ref->val <= packed_on.val && packed_on.val - ref->val < pco_ref_get_chans(*ref))
                  return ba;
      }
   }
   bool reuse_flag = !overlaps_temp(choice->dests.w[0], flag);
   for (pco_igrp *q = base; q; q = pco_next_igrp(q)) {
      if ((group_temp_mask(q->srcs.s, ARRAY_SIZE(q->srcs.s)) |
           group_temp_mask(q->dests.w, ARRAY_SIZE(q->dests.w))) & flag_bit)
         reuse_flag = false;
      if (q != base && q != green &&
          (group_temp_mask(q->dests.w, ARRAY_SIZE(q->dests.w)) & gbit))
         return ba;
   }

   pco_ref weight_reg = flag;
   if (!reuse_flag) {
      if (choice->hdr.w1p || !pco_ref_is_null(choice->dests.w[1]) ||
          !pco_ref_is_null(choice->iss.is[5]) || !pco_ref_is_null(cmov->dest[1]))
         return ba;
      uint64_t busy = gbit | BITFIELD64_BIT(mask.val) |
                      group_temp_mask(choice->srcs.s, ARRAY_SIZE(choice->srcs.s)) |
                      group_temp_mask(choice->dests.w, ARRAY_SIZE(choice->dests.w));
      for (pco_igrp *q = pco_next_igrp(choice); q; q = pco_next_igrp(q)) {
         busy |= group_temp_mask(q->srcs.s, ARRAY_SIZE(q->srcs.s)) |
                 group_temp_mask(q->dests.w, ARRAY_SIZE(q->dests.w));
      }
      bool found = false;
      for (unsigned r = 0; r < temps; ++r) {
         if (busy & BITFIELD64_BIT(r))
            continue;
         pco_ref cand = pco_ref_hwreg(r, PCO_REG_CLASS_TEMP);
         if (ref_src_map_valid(cand, PCO_IO_S4, NULL)) {
            weight_reg = cand;
            found = true;
            break;
         }
      }
      if (!found)
         return ba;
   }

   unsigned start = common->fs_literals.start;
   const uint32_t *pool = common->fs_literal_values;
   float s = uif(pool[spec.val - start]), a = uif(pool[gscale.val - start]);
   float k = (a - 1.0f) / s;
   float base_values[] = { 0.0f, uif(pool[lo.val - start]), uif(pool[hi.val - start]) };
   for (unsigned i = 0; i < ARRAY_SIZE(base_values); ++i) {
      float c = base_values[i], weight = fmaf(k, c, 1.0f);
      if (!isfinite(weight) || fui(fmaf(s, weight, c)) != fui(fmaf(a, c, s)) ||
          fui(fmaf(0.0f, weight, c)) != fui(c))
         return ba;
   }
   uint32_t packed = pool[packed_on.val - start];
   float bias = uif(0x3c000000), m = (uif(packed) - bias) / s;
   pco_ref weight_scale = pco_ref_hwreg(common->shareds, PCO_REG_CLASS_SHARED);
   pco_ref one = pco_ref_hwreg(64, PCO_REG_CLASS_CONST);
   if (!isnormal(k) || !isnormal(m) ||
       fui(fmaf(m, s, bias)) != packed || fui(fmaf(m, 0.0f, bias)) != 0x3c000000 ||
       !ref_src_map_valid(weight_scale, PCO_IO_S3, NULL) ||
       !ref_src_map_valid(g, PCO_IO_S4, NULL) || !ref_src_map_valid(one, PCO_IO_S5, NULL) ||
       !ref_src_map_valid(packed_off, PCO_IO_S2, NULL) ||
       !ref_src_map_valid(mask, PCO_IO_S3, NULL) || !ref_src_map_valid(weight_reg, PCO_IO_S4, NULL) ||
       !ref_src_map_valid(g, PCO_IO_S5, NULL))
      return ba;

   common->fs_literal_values[packed_on.val - start] = fui(m);
   common->fs_literal_values[common->fs_literals.count++] = fui(k);
   ++common->shareds;
   if (!reuse_flag) {
      /* Initialize weight_reg on all lanes with the finite literal lo (ft0), so
       * fmad(+0.0, weight_reg, g) stays exact on lanes where coef is skipped.
       */
      add_movc_writeback(choice, cmov, weight_reg,
                         pco_ref_io(PCO_IO_FT0), pco_ref_io(PCO_IO_FT0));
      choice->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(cmov);
   }
   attach_packed_phase1_fma(coef, weight_reg, weight_scale, g, one);

   green->hdr.cc = PCO_CC_E1_ZX;
   green->hdr.olchk = true;
   green->srcs.s[0] = packed_on;
   green->srcs.s[1] = mask;
   green->srcs.s[2] = packed_off;
   green->dests.w[0] = ba->dests.w[0];
   attach_packed_phase1_fma(green, g, mask, weight_reg, g);
   simplify_packed_mask_clamp(clamp, select, mask);
   list_del(&ba->link);
   ralloc_free(ba);
   rg->hdr.end = true;
   return rg;
}

/* Keep the reciprocal in the same internal register as the squared
 * length. Keep each input in its original multiplication position.
 * The old TEMP must be dead after those uses, and the old internal value
 * must have no later use.
 */
static bool forward_normalization_reciprocal(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64 ||
       !output_sat_fp_allowed(block->parent_func->parent_shader))
      return false;
   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   if (!ref_src_map_valid(internal, PCO_IO_S1, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S4, NULL))
      return false;

   pco_foreach_igrp_in_block (rsq, block) {
      const pco_instr *op = rsq->instrs[PCO_OP_PHASE_0];
      pco_ref old = rsq->dests.w[0];
      if (!op || op->op != PCO_OP_FRSQ || rsq->hdr.alutype != PCO_ALUTYPE_MAIN ||
          rsq->hdr.oporg != PCO_OPORG_P0 || rsq->hdr.cc != PCO_CC_E1_ZX ||
          rsq->hdr.rpt != 1 || rsq->hdr.atom || rsq->hdr.end || rsq->hdr.olchk ||
          !rsq->hdr.w0p || rsq->hdr.w1p || !output_sat_temp(old, 1) || old.val >= temps ||
          !pco_refs_are_equal(rsq->srcs.s[0], internal, true) ||
          !group_io_is(op->src[0], PCO_IO_S0) ||
          pco_ref_has_mods_set(op->src[0]) ||
          !group_io_is(op->dest[0], PCO_IO_W0))
         continue;

      pco_igrp *first = pco_next_igrp(rsq);
      pco_igrp *second = pco_next_igrp(first);
      if (!second || second->parent_block != block ||
          !mask_prefix_group(first, temps) || !mask_prefix_group(second, temps) ||
          first->hdr.oporg != PCO_OPORG_P0_P1 ||
          second->hdr.oporg != PCO_OPORG_P0_P1 ||
          !plain_phase_mul(first->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
          !plain_phase_mul(first->instrs[PCO_OP_PHASE_1], PCO_IO_S3, PCO_IO_S4, PCO_IO_FT1) ||
          !plain_phase_mul(second->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
          !pco_refs_are_equal(first->srcs.s[1], old, true) ||
          !pco_refs_are_equal(first->srcs.s[4], old, true) ||
          !pco_refs_are_equal(second->srcs.s[1], old, true) ||
          !output_sat_temp(first->srcs.s[0], 1) ||
          !output_sat_temp(first->srcs.s[3], 1) ||
          !output_sat_temp(second->srcs.s[0], 1))
         continue;

      bool valid = true;
      for (unsigned i = 0; i < ARRAY_SIZE(first->srcs.s); ++i) {
         if (i != 1 && i != 4 && overlaps_temp(first->srcs.s[i], old))
            valid = false;
         if (i != 1 && overlaps_temp(second->srcs.s[i], old))
            valid = false;
      }
      uint64_t old_bit = BITFIELD64_BIT(old.val);
      if (group_temp_mask(first->dests.w, ARRAY_SIZE(first->dests.w)) & old_bit)
         valid = false;
      bool overwritten = group_temp_mask(second->dests.w, ARRAY_SIZE(second->dests.w)) & old_bit;
      for (pco_igrp *next = pco_next_igrp(second); valid && next; next = pco_next_igrp(next)) {
         if (!mask_slice_group(next, temps) ||
             (!overwritten && (group_temp_mask(next->srcs.s, ARRAY_SIZE(next->srcs.s)) & old_bit)))
            valid = false;
         overwritten |= group_temp_mask(next->dests.w, ARRAY_SIZE(next->dests.w)) & old_bit;
      }
      if (!valid)
         continue;

      rsq->dests.w[0] = internal;
      first->srcs.s[1] = internal;
      first->srcs.s[4] = internal;
      second->srcs.s[1] = internal;
      return true;
   }
   return false;
}

static void replace_terminal_f16_packs(pco_igrp *first, pco_igrp *last,
                                       pco_ref blue, pco_ref alpha,
                                       pco_ref red, pco_ref green,
                                       pco_ref ba_dest, pco_ref rg_dest,
                                       bool variable_alpha)
{
   pco_instr *op = variable_alpha ?
      pco_f16sop_rgba_var_alpha_(last->parent_func,
                                    pco_ref_io(PCO_IO_FT0),
                                    pco_ref_io(PCO_IO_FT1),
                                    pco_ref_io(PCO_IO_S0),
                                    pco_ref_io(PCO_IO_S1),
                                    pco_ref_io(PCO_IO_S2),
                                    pco_ref_io(PCO_IO_S3)) :
      pco_f16sop_rgba_(last->parent_func,
                                    pco_ref_io(PCO_IO_FT0),
                                    pco_ref_io(PCO_IO_FT1),
                                    pco_ref_io(PCO_IO_S0),
                                    pco_ref_io(PCO_IO_S1),
                                    pco_ref_io(PCO_IO_S2),
                                    pco_ref_io(PCO_IO_S3));
   op->phase = PCO_OP_PHASE_0;
   op->parent_igrp = last;
   ralloc_steal(last, op);
   ralloc_free(last->instrs[PCO_OP_PHASE_2_PCK]);
   last->instrs[PCO_OP_PHASE_2_PCK] = NULL;
   last->enc.len.instrs[PCO_OP_PHASE_2_PCK] = 0;
   last->instrs[PCO_OP_PHASE_0] = op;
   last->variant.instr[PCO_OP_PHASE_0].main =
      variable_alpha ? pco_f16sop_rgba_var_alpha_variant(op) :
                       pco_f16sop_rgba_variant(op);
   memset(&last->iss, 0, sizeof(last->iss));
   last->iss.is[0] = pco_ref_io(PCO_IO_S0);
   last->variant.iss = PCO_ISS_NONE;
   last->srcs.s[0] = blue;
   last->srcs.s[1] = alpha;
   last->srcs.s[2] = red;
   last->srcs.s[3] = green;
   last->dests.w[0] = ba_dest;
   last->dests.w[1] = rg_dest;
   last->hdr.oporg = PCO_OPORG_P0;
   last->hdr.w1p = true;
   last->hdr.rpt = 1;

   list_del(&first->link);
   ralloc_free(first);
   last->index--;
}

/* Give the packed output one fewer TEMP read when the preceding FMA
 * produces its blue channel and INTL0 is free through the shader end.
 */
static bool forward_packed_blue(pco_igrp *pack, unsigned temps)
{
   const pco_instr *convert = pack->instrs[PCO_OP_PHASE_0];
   pco_igrp *producer = pco_prev_igrp(pack);
   if (!convert || convert->op != PCO_OP_F16SOP_RGBA_VAR_ALPHA || !pack->hdr.end ||
       !producer || producer->parent_block != pack->parent_block ||
       !mask_prefix_group(producer, temps) || !producer->hdr.w0p ||
       !group_io_is(producer->iss.is[4], PCO_IO_FT0) ||
       !producer->instrs[PCO_OP_PHASE_0] ||
       producer->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FMAD)
      return false;

   pco_ref blue = producer->dests.w[0];
   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   if (!output_sat_temp(blue, 1) ||
       !pco_refs_are_equal(pack->srcs.s[0], blue, true) ||
       !ref_src_map_valid(internal, PCO_IO_S0, NULL))
      return false;
   for (unsigned i = 1; i < ARRAY_SIZE(pack->srcs.s); ++i)
      if (internal_temp_alias(pack->srcs.s[i]) ||
          overlaps_temp(pack->srcs.s[i], blue))
         return false;

   producer->dests.w[0] = internal;
   pack->srcs.s[0] = internal;
   return true;
}

/* Keep an unpredicated sample accumulation in INTL0 through its final
 * color operation. The arithmetic phases, operands and rounding stay fixed.
 * Sample and wait groups may be crossed only with explicit disjoint spans.
 */
static bool forward_sample_sum(pco_igrp *pack, unsigned temps)
{
   pco_block *block = pack->parent_block;
   pco_shader *shader = block->parent_func->parent_shader;
   const pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   const pco_instr *convert = pack->instrs[PCO_OP_PHASE_0];
   pco_igrp *scale = pco_prev_igrp(pack);
   const pco_ref color = pack->srcs.s[0];
   if (pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183) ||
       !convert || convert->op != PCO_OP_F16SOP_RGBA || !pack->hdr.end ||
       (!output_sat_temp(color, 1) && !pco_refs_are_equal(color, internal, true)) ||
       !ref_src_map_valid(internal, PCO_IO_S0, NULL) ||
       !scale || scale->parent_block != block || !internal_temp_group_safe(scale, temps) ||
       scale->hdr.oporg != PCO_OPORG_P0 || scale->hdr.cc != PCO_CC_E1_ZX ||
       scale->hdr.rpt != 1 || scale->hdr.end || scale->hdr.olchk ||
       !pco_refs_are_equal(scale->dests.w[0], color, true) ||
       !group_io_is(scale->iss.is[4], PCO_IO_FT0))
      return false;

   const pco_instr *op = scale->instrs[PCO_OP_PHASE_0];
   if (!op || (op->op != PCO_OP_FMUL && op->op != PCO_OP_FMAD) ||
       (op->op == PCO_OP_FMAD && pco_instr_get_lp(op)) ||
       !pco_instr_get_sat(op) || !group_io_is(op->dest[0], PCO_IO_FT0))
      return false;
   unsigned slot = op->num_srcs - 1;
   pco_ref sum = scale->srcs.s[slot];
   if (!output_sat_temp(sum, 1) || !ref_src_map_valid(internal, PCO_IO_S0 + slot, NULL))
      return false;
   for (unsigned i = 0; i <= slot; ++i) {
      if (!group_io_is(op->src[i], PCO_IO_S0 + i) ||
          (i != slot && (internal_temp_alias(scale->srcs.s[i]) ||
                         overlaps_temp(scale->srcs.s[i], sum))))
         return false;
   }
   for (unsigned i = 1; i < ARRAY_SIZE(pack->srcs.s); ++i) {
      pco_ref ref = pack->srcs.s[i];
      if (internal_temp_alias(ref) || overlaps_temp(ref, color) || overlaps_temp(ref, sum))
         return false;
   }

   struct {
      pco_ref *write;
      pco_ref *read;
   } updates[32];
   unsigned count = 0, groups = 0;
   bool sampled = false, waited = false;
   for (pco_igrp *g = pco_prev_igrp(scale); g; g = pco_prev_igrp(g)) {
      if (g->parent_block != block || ++groups > 128)
         return false;
      if (g->hdr.alutype == PCO_ALUTYPE_CONTROL) {
         pco_instr *ctrl = g->instrs[PCO_OP_PHASE_CTRL];
         if (!ctrl || ctrl->op != PCO_OP_WDF || !has_known_reuse_spans(ctrl))
            return false;
         waited = true;
         continue;
      }

      const pco_instr *sample = g->instrs[PCO_OP_PHASE_BACKEND];
      bool sample_group = g->hdr.alutype == PCO_ALUTYPE_MAIN &&
                          g->hdr.oporg == PCO_OPORG_BE && g->hdr.cc == PCO_CC_E1_ZX &&
                          g->hdr.rpt == 1 && !g->hdr.atom && !g->hdr.end && !g->hdr.olchk &&
                          sample && sample->op == PCO_OP_SMP;
      if (!sample_group && !mask_prefix_group(g, temps))
         return false;
      sampled |= sample_group;

      int read = -1, write = -1;
      for (unsigned i = 0; i < ARRAY_SIZE(g->srcs.s); ++i) {
         pco_ref ref = g->srcs.s[i];
         if (internal_temp_alias(ref))
            return false;
         if (!overlaps_temp(ref, sum))
            continue;
         if (read >= 0 || !pco_refs_are_equal(ref, sum, true))
            return false;
         read = i;
      }
      for (unsigned i = 0; i < ARRAY_SIZE(g->dests.w); ++i) {
         pco_ref ref = g->dests.w[i];
         if (internal_temp_alias(ref))
            return false;
         if (!overlaps_temp(ref, sum))
            continue;
         if (write >= 0)
            return false;
         write = i;
      }
      if (write < 0) {
         if (read >= 0)
            return false;
         continue;
      }
      if (sample_group || count == ARRAY_SIZE(updates) ||
          (g->hdr.oporg != PCO_OPORG_P0 && g->hdr.oporg != PCO_OPORG_P0_P1))
         return false;
      const pco_instr *add = g->instrs[write ? PCO_OP_PHASE_1 : PCO_OP_PHASE_0];
      enum pco_io result = write ? PCO_IO_FT1 : PCO_IO_FT0;
      if (!add || (add->op != PCO_OP_FADD && add->op != PCO_OP_FMAD) ||
          (add->op == PCO_OP_FMAD && pco_instr_get_lp(add)) || pco_instr_get_sat(add) ||
          !pco_refs_are_equal(g->dests.w[write], sum, true) ||
          !group_io_is(add->dest[0], result) || !group_io_is(g->iss.is[4 + write], result))
         return false;
      if (read >= 0 &&
          (read < 3 * write || (unsigned)(read - 3 * write) >= add->num_srcs ||
           !group_io_is(add->src[read - 3 * write], PCO_IO_S0 + read) ||
           !ref_src_map_valid(internal, PCO_IO_S0 + read, NULL)))
         return false;
      updates[count].write = &g->dests.w[write];
      updates[count++].read = read >= 0 ? &g->srcs.s[read] : NULL;
      if (read >= 0)
         continue;

      if (count < 3 || !sampled || !waited)
         return false;
      for (unsigned i = 0; i < count; ++i) {
         *updates[i].write = internal;
         if (updates[i].read)
            *updates[i].read = internal;
      }
      scale->srcs.s[slot] = internal;
      scale->dests.w[0] = pack->srcs.s[0] = internal;
      return true;
   }
   return false;
}

static bool terminal_colors_saturated(pco_igrp *first, const pco_ref *colors,
                                     unsigned count, unsigned temps)
{
   unsigned remaining = BITFIELD_MASK(count);
   pco_igrp *g = pco_prev_igrp(first);
   for (unsigned i = 0; i < 4 && g && remaining; ++i, g = pco_prev_igrp(g)) {
      if (g->parent_block != first->parent_block || !mask_prefix_group(g, temps) ||
          (g->hdr.oporg != PCO_OPORG_P0 && g->hdr.oporg != PCO_OPORG_P0_P1))
         return false;

      for (unsigned slot = 0; slot < 2; ++slot) {
         for (unsigned channel = 0; channel < count; ++channel) {
            if (!(remaining & BITFIELD_BIT(channel)) ||
                !pco_refs_are_equal(g->dests.w[slot], colors[channel], true))
               continue;
            const pco_instr *op =
               g->instrs[slot == 0 ? PCO_OP_PHASE_0 : PCO_OP_PHASE_1];
            if (!op || (op->op != PCO_OP_FMAD && op->op != PCO_OP_FMUL &&
                        op->op != PCO_OP_FADD) ||
                !pco_instr_get_sat(op) ||
                !group_io_is(g->iss.is[4 + slot], slot == 0 ? PCO_IO_FT0 : PCO_IO_FT1))
               return false;
            remaining &= ~BITFIELD_BIT(channel);
         }
      }
   }
   return !remaining;
}

/* Sink a separated terminal RG pck.f16f16 down to right before the BA
 * pck.f16f16 when intervening groups are pure main ALU that do not overwrite
 * the RG source registers or touch pixel outputs.
 */
static pco_igrp *find_and_sink_first_f16_pack(pco_igrp *last, unsigned temps)
{
   pco_igrp *prev = pco_prev_igrp(last);
   if (!prev || prev->parent_block != last->parent_block)
      return NULL;
   if (terminal_f16_pack(prev, temps))
      return prev;

   pco_igrp *cand = prev;
   for (unsigned dist = 1; dist <= 8 && cand && cand->parent_block == last->parent_block;
        ++dist, cand = pco_prev_igrp(cand)) {
      if (terminal_f16_pack(cand, temps)) {
         if (cand->hdr.end || !cand->hdr.olchk ||
             !pco_ref_is_temp(cand->srcs.s[2]) ||
             pco_ref_get_chans(cand->srcs.s[2]) != 2 ||
             !pco_ref_is_reg(cand->dests.w[0]) ||
             pco_ref_get_reg_class(cand->dests.w[0]) != PCO_REG_CLASS_PIXOUT)
            return NULL;
         unsigned cand_po = cand->dests.w[0].val;
         unsigned last_po = last->dests.w[0].val;
         if (!((cand_po + 1 == last_po && (cand_po & 1) == 0) ||
               (last_po + 1 == cand_po && (last_po & 1) == 0)))
            return NULL;
         uint64_t rg_mask = group_temp_mask(&cand->srcs.s[2], 1);
         bool ok = true;
         for (pco_igrp *g = pco_next_igrp(cand); g && g != last; g = pco_next_igrp(g)) {
            if (!mask_prefix_group(g, temps) ||
                (group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w)) & rg_mask)) {
               ok = false;
               break;
            }
            for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
               if (pco_ref_is_reg(g->srcs.s[s]) &&
                   pco_ref_get_reg_class(g->srcs.s[s]) == PCO_REG_CLASS_PIXOUT)
                  ok = false;
            for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d)
               if (pco_ref_is_reg(g->dests.w[d]) &&
                   pco_ref_get_reg_class(g->dests.w[d]) == PCO_REG_CLASS_PIXOUT)
                  ok = false;
            if (!ok)
               break;
         }
         if (!ok)
            return NULL;
         list_del(&cand->link);
         list_addtail(&cand->link, &last->link);
         unsigned index = 0;
         pco_foreach_igrp_in_block (g, last->parent_block)
            g->index = index++;
         return cand;
      }
      if (!mask_prefix_group(cand, temps))
         return NULL;
   }
   return NULL;
}

/* Forward dead trailing register-to-register MBYP copies (or constant +1.0
 * alpha copy) directly into the terminal f16sop.rgba instruction.
 */
static void forward_f16sop_copies(pco_igrp *pack, unsigned temps)
{
   if (!pack || !pack->hdr.end || !temps || temps > 64)
      return;
   pco_instr *convert = pack->instrs[PCO_OP_PHASE_0];
   if (!convert || (convert->op != PCO_OP_F16SOP_RGBA &&
                    convert->op != PCO_OP_F16SOP_RGBA_VAR_ALPHA))
      return;

   bool progress = true;
   for (unsigned iter = 0; progress && iter < 6; ++iter) {
      progress = false;
      uint64_t read_after = 0;
      uint64_t written_after = 0;
      pco_igrp *g = pco_prev_igrp(pack);
      for (unsigned dist = 0; dist < 4 && g && g->parent_block == pack->parent_block;
           ++dist, g = pco_prev_igrp(g)) {
         if (!mask_prefix_group(g, temps) || !internal_temp_group_safe(g, 0) ||
             (g->hdr.oporg != PCO_OPORG_P0 && g->hdr.oporg != PCO_OPORG_P0_P1))
            break;

         bool deleted_group = false;
         /* Also handle dual-write P0 groups where w0 = fte(s2) and w1 = mbyp(s0). */
         if (g->hdr.oporg == PCO_OPORG_P0 && g->hdr.w1p) {
            pco_instr *op0 = g->instrs[PCO_OP_PHASE_0];
            pco_ref d0 = g->dests.w[0], d1 = g->dests.w[1];
            pco_ref s0 = g->srcs.s[2], s1 = g->srcs.s[0];
            if (op0 && op0->op == PCO_OP_MBYP &&
                group_io_is(op0->dest[0], PCO_IO_FT0) &&
                group_io_is(op0->src[0], PCO_IO_S0) &&
                !pco_ref_has_mods_set(op0->src[0]) &&
                group_io_is(g->iss.is[0], PCO_IO_S2) &&
                group_io_is(g->iss.is[4], PCO_IO_FTE) &&
                group_io_is(g->iss.is[5], PCO_IO_FT0) &&
                output_sat_temp(d0, 1) && d0.val < temps &&
                output_sat_temp(d1, 1) && d1.val < temps &&
                d0.val != d1.val &&
                !(read_after & (BITFIELD64_BIT(d0.val) | BITFIELD64_BIT(d1.val)))) {
               pco_ref dsts[2] = { d0, d1 };
               pco_ref srcs[2] = { s0, s1 };
               unsigned masks[2] = { 0, 0 };
               bool const_alpha[2] = { false, false };
               bool ok = true;
               for (unsigned k = 0; k < 2; ++k) {
                  for (unsigned slot = 0; slot < 4; ++slot)
                     if (pco_refs_are_equal(pack->srcs.s[slot], dsts[k], true))
                        masks[k] |= BITFIELD_BIT(slot);
                  if (!masks[k]) {
                     ok = false;
                     break;
                  }
                  const_alpha[k] = masks[k] == BITFIELD_BIT(1) &&
                     convert->op == PCO_OP_F16SOP_RGBA_VAR_ALPHA &&
                     pco_refs_are_equal(srcs[k], pco_fone, true);
                  bool temp_ok = output_sat_temp(srcs[k], 1) && srcs[k].val < temps &&
                     !(written_after & BITFIELD64_BIT(srcs[k].val));
                  if (!const_alpha[k] && !temp_ok) {
                     ok = false;
                     break;
                  }
                  u_foreach_bit (slot, masks[k])
                     if (!ref_src_map_valid(srcs[k], PCO_IO_S0 + slot, NULL))
                        ok = false;
               }
               if (ok) {
                  for (unsigned k = 0; k < 2; ++k) {
                     u_foreach_bit (slot, masks[k])
                        pack->srcs.s[slot] = srcs[k];
                     if (const_alpha[k]) {
                        pco_instr *new_op = pco_f16sop_rgba_(pack->parent_func,
                                                             pco_ref_io(PCO_IO_FT0),
                                                             pco_ref_io(PCO_IO_FT1),
                                                             pco_ref_io(PCO_IO_S0),
                                                             pco_ref_io(PCO_IO_S1),
                                                             pco_ref_io(PCO_IO_S2),
                                                             pco_ref_io(PCO_IO_S3));
                        new_op->phase = PCO_OP_PHASE_0;
                        new_op->parent_igrp = pack;
                        ralloc_steal(pack, new_op);
                        ralloc_free(convert);
                        pack->instrs[PCO_OP_PHASE_0] = convert = new_op;
                        pack->variant.instr[PCO_OP_PHASE_0].main = pco_f16sop_rgba_variant(new_op);
                     }
                  }
                  list_del(&g->link);
                  ralloc_free(g);
                  progress = true;
                  break;
               }
            }
            read_after |= group_temp_mask(g->srcs.s, ARRAY_SIZE(g->srcs.s));
            written_after |= group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w));
            continue;
         }
         for (unsigned phase = 0; phase < 2; ++phase) {
            if (phase == 1 && g->hdr.oporg != PCO_OPORG_P0_P1)
               break;
            pco_instr *op = g->instrs[phase == 0 ? PCO_OP_PHASE_0 : PCO_OP_PHASE_1];
            enum pco_io s_io = phase == 0 ? PCO_IO_S0 : PCO_IO_S3;
            enum pco_io ft_io = phase == 0 ? PCO_IO_FT0 : PCO_IO_FT1;
            pco_ref dst = g->dests.w[phase];
            pco_ref src = g->srcs.s[phase == 0 ? 0 : 3];
            if (!op || op->op != PCO_OP_MBYP ||
                !group_io_is(op->dest[0], ft_io) ||
                !group_io_is(op->src[0], s_io) ||
                pco_ref_has_mods_set(op->src[0]) ||
                !group_io_is(g->iss.is[4 + phase], ft_io) ||
                !output_sat_temp(dst, 1) || dst.val >= temps)
               continue;

            uint64_t dst_bit = BITFIELD64_BIT(dst.val);
            if (read_after & dst_bit)
               continue;

            /* If dual-phase, ensure the other phase doesn't read/write dst or overwrite src. */
            if (g->hdr.oporg == PCO_OPORG_P0_P1) {
               unsigned other_w = 1 - phase;
               if (overlaps_temp(g->dests.w[other_w], dst))
                  continue;
            }

            unsigned match_mask = 0;
            for (unsigned slot = 0; slot < 4; ++slot) {
               if (pco_refs_are_equal(pack->srcs.s[slot], dst, true))
                  match_mask |= BITFIELD_BIT(slot);
            }
            if (!match_mask)
               continue;

            bool is_const_one_alpha =
               match_mask == BITFIELD_BIT(1) &&
               convert->op == PCO_OP_F16SOP_RGBA_VAR_ALPHA &&
               pco_refs_are_equal(src, pco_fone, true);
            bool is_temp_src =
               output_sat_temp(src, 1) && src.val < temps &&
               !(written_after & BITFIELD64_BIT(src.val));
            if (is_temp_src && g->hdr.oporg == PCO_OPORG_P0_P1 &&
                overlaps_temp(g->dests.w[1 - phase], src))
               is_temp_src = false;
            if (!is_const_one_alpha && !is_temp_src)
               continue;

            bool valid_slots = true;
            u_foreach_bit (slot, match_mask) {
               if (!ref_src_map_valid(src, PCO_IO_S0 + slot, NULL))
                  valid_slots = false;
            }
            if (!valid_slots)
               continue;

            u_foreach_bit (slot, match_mask)
               pack->srcs.s[slot] = src;

            if (is_const_one_alpha) {
               pco_instr *new_op = pco_f16sop_rgba_(pack->parent_func,
                                                    pco_ref_io(PCO_IO_FT0),
                                                    pco_ref_io(PCO_IO_FT1),
                                                    pco_ref_io(PCO_IO_S0),
                                                    pco_ref_io(PCO_IO_S1),
                                                    pco_ref_io(PCO_IO_S2),
                                                    pco_ref_io(PCO_IO_S3));
               new_op->phase = PCO_OP_PHASE_0;
               new_op->parent_igrp = pack;
               ralloc_steal(pack, new_op);
               ralloc_free(convert);
               pack->instrs[PCO_OP_PHASE_0] = convert = new_op;
               pack->variant.instr[PCO_OP_PHASE_0].main = pco_f16sop_rgba_variant(new_op);
            }

            if (g->hdr.oporg == PCO_OPORG_P0) {
               list_del(&g->link);
               ralloc_free(g);
               deleted_group = true;
            } else if (phase == 1) {
               ralloc_free(op);
               g->instrs[PCO_OP_PHASE_1] = NULL;
               g->enc.len.instrs[PCO_OP_PHASE_1] = 0;
               g->srcs.s[3] = pco_ref_null();
               g->dests.w[1] = pco_ref_null();
               g->iss.is[5] = pco_ref_null();
               g->hdr.oporg = PCO_OPORG_P0;
               g->hdr.w1p = false;
               g->variant.iss = pco_igrp_iss_variant(g);
            } else {
               /* Phase 0 dead in P0_P1: promote phase 1 if it is also an MBYP. */
               pco_instr *op1 = g->instrs[PCO_OP_PHASE_1];
               if (op1 && op1->op == PCO_OP_MBYP &&
                   group_io_is(op1->dest[0], PCO_IO_FT1) &&
                   group_io_is(op1->src[0], PCO_IO_S3) &&
                   !pco_ref_has_mods_set(op1->src[0]) &&
                   group_io_is(g->iss.is[5], PCO_IO_FT1) &&
                   ref_src_map_valid(g->srcs.s[3], PCO_IO_S0, NULL)) {
                  ralloc_free(op);
                  op1->phase = PCO_OP_PHASE_0;
                  op1->dest[0] = pco_ref_io(PCO_IO_FT0);
                  op1->src[0] = pco_ref_io(PCO_IO_S0);
                  g->instrs[PCO_OP_PHASE_0] = op1;
                  g->instrs[PCO_OP_PHASE_1] = NULL;
                  g->enc.len.instrs[PCO_OP_PHASE_1] = 0;
                  g->variant.instr[PCO_OP_PHASE_0].main = pco_mbyp_variant(op1);
                  g->srcs.s[0] = g->srcs.s[3];
                  g->srcs.s[3] = pco_ref_null();
                  g->dests.w[0] = g->dests.w[1];
                  g->dests.w[1] = pco_ref_null();
                  g->iss.is[4] = pco_ref_io(PCO_IO_FT0);
                  g->iss.is[5] = pco_ref_null();
                  g->hdr.oporg = PCO_OPORG_P0;
                  g->hdr.w1p = false;
                  g->variant.iss = pco_igrp_iss_variant(g);
               } else {
                  /* Restore if we cannot cleanly drop phase 0 alone. */
                  u_foreach_bit (slot, match_mask)
                     pack->srcs.s[slot] = dst;
                  continue;
               }
            }
            progress = true;
            break;
         }
         if (progress)
            break;
         if (!deleted_group) {
            read_after |= group_temp_mask(g->srcs.s, ARRAY_SIZE(g->srcs.s));
            written_after |= group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w));
         }
      }
   }
}

/* Use the fixed four-channel F32-to-F16 conversion with the same
 * two PIXOUT words as the original terminal packs.
 */
static bool pack_f16sop_output(pco_igrp *last, unsigned temps, bool lighting,
                               bool allow_variable_alpha)
{
   if (!terminal_f16_pack(last, temps) || !last->hdr.end || !last->hdr.olchk)
      return false;
   pco_igrp *first = find_and_sink_first_f16_pack(last, temps);
   if (!first || first->parent_block != last->parent_block ||
       !terminal_f16_pack(first, temps) || !terminal_f16_pack(last, temps) ||
       first->hdr.end || !last->hdr.end ||
       !first->hdr.olchk || !last->hdr.olchk ||
       !pco_ref_is_temp(first->srcs.s[2]) ||
       !pco_ref_is_temp(last->srcs.s[2]) ||
       pco_ref_get_chans(first->srcs.s[2]) != 2 ||
       pco_ref_get_chans(last->srcs.s[2]) != 2 ||
       !pco_ref_is_reg(first->dests.w[0]) ||
       !pco_ref_is_reg(last->dests.w[0]) ||
       pco_ref_get_reg_class(first->dests.w[0]) != PCO_REG_CLASS_PIXOUT ||
       pco_ref_get_reg_class(last->dests.w[0]) != PCO_REG_CLASS_PIXOUT)
      return false;

   unsigned first_po = first->dests.w[0].val;
   unsigned last_po = last->dests.w[0].val;
   bool reversed = first_po == last_po + 1;
   if ((!reversed && first_po + 1 != last_po) ||
       (MIN2(first_po, last_po) & 1) != 0)
      return false;

   pco_igrp *rg_igrp = reversed ? last : first;
   pco_igrp *ba_igrp = reversed ? first : last;
   pco_ref rg_dest = rg_igrp->dests.w[0];
   pco_ref ba_dest = ba_igrp->dests.w[0];

   pco_shader *shader = last->parent_func->parent_shader;
   enum pipe_format out_fmt = shader->data.fs.output_formats[FRAG_RESULT_DATA0];
   bool normalized_f16_out = shader->data.fs.f16_unorm8_outputs ||
                             util_format_is_srgb(out_fmt);

   const pco_instr *rg_pack = rg_igrp->instrs[PCO_OP_PHASE_2_PCK];
   const pco_instr *ba_pack = ba_igrp->instrs[PCO_OP_PHASE_2_PCK];
   if (pco_instr_get_roundzero(rg_pack) || pco_instr_get_scale(rg_pack) ||
       pco_instr_get_roundzero(ba_pack) || pco_instr_get_scale(ba_pack))
      return false;

   pco_ref red = pco_ref_chans(rg_igrp->srcs.s[2], 1);
   pco_ref green = pco_ref_hwreg(red.val + 1, PCO_REG_CLASS_TEMP);
   pco_ref blue = pco_ref_chans(ba_igrp->srcs.s[2], 1);
   pco_ref alpha = pco_ref_hwreg(blue.val + 1, PCO_REG_CLASS_TEMP);
   pco_igrp *producer = pco_prev_igrp(first);
   pco_instr *alpha_op = producer ? producer->instrs[PCO_OP_PHASE_1] : NULL;
   if (!producer || producer->parent_block != last->parent_block ||
       !mask_prefix_group(producer, temps) || producer->hdr.oporg != PCO_OPORG_P0_P1 ||
       !pco_refs_are_equal(producer->dests.w[1], alpha, true) ||
       !group_io_is(producer->iss.is[5], PCO_IO_FT1) ||
       !alpha_op || alpha_op->op != PCO_OP_MBYP ||
       !group_io_is(alpha_op->dest[0], PCO_IO_FT1) ||
       !group_io_is(alpha_op->src[0], PCO_IO_S3) ||
       pco_ref_has_mods_set(alpha_op->src[0]) ||
       !pco_refs_are_equal(producer->srcs.s[3], pco_fone, true)) {
      const pco_ref colors[] = { blue, alpha, red, green };
      if (!allow_variable_alpha ||
          (!normalized_f16_out &&
           !terminal_colors_saturated(first, colors, ARRAY_SIZE(colors), temps)))
         return false;
      for (unsigned i = 0; i < ARRAY_SIZE(colors); ++i)
         if (!ref_src_map_valid(colors[i], PCO_IO_S0 + i, NULL))
            return false;
      replace_terminal_f16_packs(first, last, blue, alpha, red, green,
                                 ba_dest, rg_dest, true);
      forward_f16sop_copies(last, temps);
      return true;
   }

   if (!producer->hdr.w0p ||
       !pco_refs_are_equal(producer->dests.w[0], blue, true) ||
       !group_io_is(producer->iss.is[4], PCO_IO_FT0))
      return false;
   pco_ref blue_word = blue;
   if (lighting) {
      blue_word = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
      if (!ref_src_map_valid(blue_word, PCO_IO_S0, NULL))
         return false;
   } else {
      const pco_ref colors[] = { blue, red, green };
      if (!normalized_f16_out &&
          !terminal_colors_saturated(first, colors, ARRAY_SIZE(colors), temps))
         return false;
   }

   replace_terminal_f16_packs(first, last, blue_word, pco_fone, red, green,
                              ba_dest, rg_dest, false);

   /* The lighting path keeps its existing forwarding through INTL0. */
   producer->dests.w[0] = blue_word;
   /* The conversion reads +1 directly and the old alpha TEMP is dead. */
   ralloc_free(alpha_op);
   producer->instrs[PCO_OP_PHASE_1] = NULL;
   producer->enc.len.instrs[PCO_OP_PHASE_1] = 0;
   producer->srcs.s[3] = pco_ref_null();
   producer->dests.w[1] = pco_ref_null();
   producer->iss.is[5] = pco_ref_null();
   producer->hdr.oporg = PCO_OPORG_P0;
   producer->hdr.w1p = false;
   producer->variant.iss = pco_igrp_iss_variant(producer);

   if (!lighting)
      forward_f16sop_copies(last, temps);
   return true;
}

static void move_lighting_phase(pco_igrp *dst, pco_igrp *src,
                                enum pco_op_phase phase)
{
   pco_instr *op = src->instrs[phase];
   ralloc_steal(dst, op);
   op->parent_igrp = dst;
   dst->instrs[phase] = op;
   dst->variant.instr[phase] = src->variant.instr[phase];
   src->instrs[phase] = NULL;
   src->enc.len.instrs[phase] = 0;
}

/* Schedule the independent max(0, x) alongside the power multiply.
 * Preserve the original ordered 0 > x test as x < 0, including NaNs
 * and the signed-zero path. Pass the exponent product through W1.
 */
static bool pair_diffuse_clamp_with_exponent(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   pco_foreach_igrp_in_block (log, block) {
      const pco_instr *log_op = log->instrs[PCO_OP_PHASE_0];
      if (!log_op || log_op->op != PCO_OP_FLOG)
         continue;

      pco_igrp *clamp = pco_prev_igrp(log);
      pco_igrp *scale = pco_next_igrp(log);
      pco_igrp *exp = pco_next_igrp(scale);
      if (!clamp || !exp)
         continue;

      pco_igrp *window[] = { clamp, log, scale, exp };
      bool valid = true;
      for (unsigned i = 0; i < ARRAY_SIZE(window); ++i) {
         pco_igrp *g = window[i];
         if (g->parent_block != block || !g->hdr.w0p || g->hdr.w1p ||
             !mask_prefix_group(g, temps) || !internal_temp_group_safe(g, 0) ||
             !output_sat_temp(g->dests.w[0], 1))
            valid = false;
      }

      const pco_instr *exp_op = exp->instrs[PCO_OP_PHASE_0];
      const pco_instr *zero = clamp->instrs[PCO_OP_PHASE_0];
      const pco_instr *copy = clamp->instrs[PCO_OP_PHASE_1];
      pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
      pco_instr *select = clamp->instrs[PCO_OP_PHASE_2_MOV];
      if (!valid || clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
          log->hdr.oporg != PCO_OPORG_P0 || scale->hdr.oporg != PCO_OPORG_P0 ||
          exp->hdr.oporg != PCO_OPORG_P0 || !exp_op || exp_op->op != PCO_OP_FEXP ||
          !zero || zero->op != PCO_OP_MBYP || !copy || copy->op != PCO_OP_MBYP ||
          !group_io_is(zero->src[0], PCO_IO_S0) ||
          !group_io_is(copy->src[0], PCO_IO_S3) ||
          !group_io_is(zero->dest[0], PCO_IO_FT0) ||
          !group_io_is(copy->dest[0], PCO_IO_FT1) ||
          pco_ref_has_mods_set(zero->src[0]) || pco_ref_has_mods_set(copy->src[0]) ||
          !pco_refs_are_equal(clamp->srcs.s[0], pco_zero, true) ||
          !output_sat_temp(clamp->srcs.s[3], 1) ||
          !test || test->op != PCO_OP_TST || !pco_ref_is_null(test->dest[1]) ||
          pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
          pco_instr_get_tst_op_main(test) != PCO_TST_OP_MAIN_GREATER ||
          !group_io_is(test->src[0], PCO_IO_IS1) ||
          !group_io_is(test->src[1], PCO_IO_IS2) ||
          !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
          !group_io_is(clamp->iss.is[2], PCO_IO_FT1) ||
          !group_io_is(clamp->iss.is[4], PCO_IO_FT1) ||
          clamp->instrs[PCO_OP_PHASE_2_PCK] ||
          !movc_writes_full_word(select) ||
          !group_io_is(select->dest[0], PCO_IO_W0) ||
          !pco_ref_is_null(select->dest[1]) ||
          !group_io_is(select->src[0], PCO_IO_FTT) ||
          !group_io_is(select->src[1], PCO_IO_FT0) ||
          !group_io_is(select->src[2], PCO_IO_IS4) ||
          !pco_refs_are_equal(log->dests.w[0], scale->srcs.s[1], true) ||
          !pco_refs_are_equal(scale->dests.w[0], exp->srcs.s[0], true) ||
          !plain_phase_mul(scale->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
          !lighting_phase1_inputs(scale, 2) ||
          !lighting_groups_commute(clamp, log) ||
          !lighting_groups_commute(clamp, scale))
         continue;

      const pco_ref exponent = scale->dests.w[0];
      const pco_ref a = scale->srcs.s[0], b = scale->srcs.s[1];
      pco_instr *value = pco_mbyp_(scale->parent_func, pco_ref_io(PCO_IO_FT0),
                                   pco_ref_io(PCO_IO_S0));
      value->phase = PCO_OP_PHASE_0;
      value->parent_igrp = scale;
      ralloc_steal(scale, value);
      ralloc_free(scale->instrs[PCO_OP_PHASE_0]);
      scale->instrs[PCO_OP_PHASE_0] = value;
      scale->variant.instr[PCO_OP_PHASE_0].main = pco_mbyp_variant(value);
      scale->srcs.s[0] = clamp->srcs.s[3];
      scale->srcs.s[1] = pco_ref_null();
      scale->srcs.s[5] = pco_zero;
      scale->dests.w[0] = clamp->dests.w[0];
      scale->hdr.oporg = PCO_OPORG_P0_P1_P2;
      scale->iss.is[0] = pco_ref_io(PCO_IO_S5);
      scale->iss.is[1] = pco_ref_io(PCO_IO_FT0);
      scale->iss.is[2] = pco_ref_io(PCO_IO_FTE);
      scale->iss.is[4] = pco_ref_io(PCO_IO_FT0);
      attach_phase1_mul(scale, exponent, a, b);
      move_lighting_phase(scale, clamp, PCO_OP_PHASE_2_TST);
      move_lighting_phase(scale, clamp, PCO_OP_PHASE_2_MOV);
      pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_LESS);
      select->src[1] = pco_ref_io(PCO_IO_FTE);
      add_movc_writeback(scale, select, exponent,
                         pco_ref_io(PCO_IO_FT1), pco_ref_io(PCO_IO_FT1));
      scale->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
      scale->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(select);
      list_del(&clamp->link);
      ralloc_free(clamp);
      unsigned index = 0;
      pco_foreach_igrp_in_block (g, block)
         g->index = index++;
      return true;
   }
   return false;
}

/* Fill the spare P1 slot of an independent clamped FMA with the power
 * multiply. Preserve the P0/P2 data path and write the product on both
 * paths of the existing select.
 */
static bool pair_fma_clamp_with_exponent(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   pco_foreach_igrp_in_block (log, block) {
      const pco_instr *log_op = log->instrs[PCO_OP_PHASE_0];
      if (!log_op || log_op->op != PCO_OP_FLOG)
         continue;

      pco_igrp *clamp = pco_prev_igrp(log);
      pco_igrp *scale = pco_next_igrp(log);
      pco_igrp *exp = pco_next_igrp(scale);
      /* Layout recalculation starts at the original first group's offset. */
      if (!clamp || clamp == pco_first_igrp(block) || !exp)
         continue;

      pco_igrp *window[] = { clamp, log, scale, exp };
      bool valid = true;
      for (unsigned i = 0; i < ARRAY_SIZE(window); ++i) {
         pco_igrp *g = window[i];
         if (g->parent_block != block || !g->hdr.w0p || g->hdr.w1p ||
             !mask_prefix_group(g, temps) ||
             !output_sat_temp(g->dests.w[0], 1) || !pco_ref_is_null(g->dests.w[1]))
            valid = false;
      }

      const pco_instr *exp_op = exp->instrs[PCO_OP_PHASE_0];
      const pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
      pco_instr *select = clamp->instrs[PCO_OP_PHASE_2_MOV];
      if (!valid || clamp->hdr.oporg != PCO_OPORG_P0_P2 ||
          clamp->instrs[PCO_OP_PHASE_1] ||
          !pco_ref_is_null(clamp->srcs.s[3]) || !pco_ref_is_null(clamp->srcs.s[4]) ||
          !pco_ref_is_null(clamp->iss.is[5]) ||
          !plain_phase_fma(clamp->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
          !test || test->op != PCO_OP_TST || !pco_ref_is_null(test->dest[1]) ||
          pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
          pco_instr_get_tst_op_main(test) != PCO_TST_OP_MAIN_GZERO ||
          !group_io_is(test->dest[0], PCO_IO_FTT) ||
          !group_io_is(test->src[0], PCO_IO_IS1) || !pco_ref_is_null(test->src[1]) ||
          !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
          !packed_mask_writeback(clamp, PCO_IO_FT0) ||
          !group_io_is(select->dest[0], PCO_IO_W0) || !pco_ref_is_null(select->dest[1]) ||
          !group_io_is(select->src[0], PCO_IO_FTT) ||
          !pco_ref_is_null(select->src[3]) || !pco_ref_is_null(select->src[4]) ||
          log->hdr.oporg != PCO_OPORG_P0 || scale->hdr.oporg != PCO_OPORG_P0 ||
          exp->hdr.oporg != PCO_OPORG_P0 || !exp_op || exp_op->op != PCO_OP_FEXP ||
          !group_io_is(log_op->dest[0], PCO_IO_W0) ||
          !group_io_is(exp_op->src[0], PCO_IO_S0) ||
          !pco_refs_are_equal(log->dests.w[0], scale->srcs.s[1], true) ||
          !pco_refs_are_equal(scale->dests.w[0], exp->srcs.s[0], true) ||
          !plain_phase_mul(scale->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
          !group_io_is(scale->iss.is[4], PCO_IO_FT0) ||
          !lighting_phase1_inputs(scale, 2) ||
          !lighting_groups_commute(clamp, log) ||
          !lighting_groups_commute(clamp, scale))
         continue;

      clamp->hdr.oporg = PCO_OPORG_P0_P1_P2;
      const pco_ref exponent = scale->dests.w[0];
      attach_phase1_mul(clamp, exponent, scale->srcs.s[0], scale->srcs.s[1]);
      add_movc_writeback(clamp, select, exponent,
                         pco_ref_io(PCO_IO_FT1), pco_ref_io(PCO_IO_FT1));
      clamp->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(select);
      list_del(&clamp->link);
      list_add(&clamp->link, &log->link);
      list_del(&scale->link);
      ralloc_free(scale);
      unsigned index = 0;
      pco_foreach_igrp_in_block (g, block)
         g->index = index++;
      return true;
   }
   return false;
}

/* A later unconditional full-word overwrite proves that the earlier
 * value is dead if no intervening group reads the word.
 */
static pco_ref find_overwritten_temp(pco_igrp *use, unsigned temps, uint64_t available)
{
   for (pco_igrp *g = pco_next_igrp(use); g && available; g = pco_next_igrp(g)) {
      if (g->parent_block != use->parent_block || !mask_prefix_group(g, temps))
         break;

      available &= ~group_temp_mask(g->srcs.s, ARRAY_SIZE(g->srcs.s));
      uint64_t writes = group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w));
      if (g->hdr.oporg == PCO_OPORG_P0 || g->hdr.oporg == PCO_OPORG_P0_P1) {
         u_foreach_bit64 (slot, writes & available) {
            pco_ref scratch = pco_ref_hwreg(slot, PCO_REG_CLASS_TEMP);
            if (ref_src_map_valid(scratch, PCO_IO_S2, NULL))
               return scratch;
         }
      }
      available &= ~writes;
   }
   return pco_ref_null();
}

/* Co-issue adjacent multiplies that otherwise have a physical WAR hazard.
 * The clamped FMA consumes the renamed result and replaces the old
 * destination in the next group, so no other group needs to change.
 */
static bool pair_multiplies_before_clamp(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   pco_foreach_igrp_in_block (first, block) {
      pco_igrp *second = pco_next_igrp(first);
      pco_igrp *use = pco_next_igrp(second);
      if (!use || use->parent_block != block ||
          first->hdr.oporg != PCO_OPORG_P0 || second->hdr.oporg != PCO_OPORG_P0 ||
          use->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
          !mask_prefix_group(first, temps) || !mask_prefix_group(second, temps) ||
          !mask_prefix_group(use, temps) ||
          !first->hdr.w0p || first->hdr.w1p || !second->hdr.w0p || second->hdr.w1p ||
          !use->hdr.w0p || !output_sat_temp(first->dests.w[0], 1) ||
          !output_sat_temp(second->dests.w[0], 1) ||
          !pco_ref_is_null(first->srcs.s[3]) || !pco_ref_is_null(first->srcs.s[4]) ||
          !pco_ref_is_null(first->iss.is[5]) ||
          !plain_phase_mul(first->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
          !plain_phase_mul(second->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
          !group_io_is(first->iss.is[4], PCO_IO_FT0) ||
          !group_io_is(second->iss.is[4], PCO_IO_FT0) ||
          !lighting_phase1_inputs(second, 2) ||
          !plain_phase_fma(use->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
          !packed_mask_writeback(use, PCO_IO_FT0) ||
          !group_io_is(use->instrs[PCO_OP_PHASE_2_MOV]->dest[0], PCO_IO_W0))
         continue;

      const pco_ref intermediate = second->dests.w[0];
      const pco_ref first_dest = first->dests.w[0];
      if ((!overlaps_temp(first->srcs.s[0], intermediate) &&
           !overlaps_temp(first->srcs.s[1], intermediate)) ||
          overlaps_temp(first_dest, intermediate) ||
          overlaps_temp(second->srcs.s[0], first_dest) ||
          overlaps_temp(second->srcs.s[1], first_dest) ||
          !pco_refs_are_equal(use->dests.w[0], intermediate, true) ||
          !pco_refs_are_equal(use->srcs.s[2], intermediate, true) ||
          overlaps_temp(use->dests.w[1], intermediate))
         continue;

      uint64_t available = BITFIELD64_MASK(temps);
      pco_igrp *window[] = { first, second, use };
      for (unsigned i = 0; i < ARRAY_SIZE(window); ++i) {
         pco_igrp *g = window[i];
         available &= ~group_temp_mask(g->srcs.s, ARRAY_SIZE(g->srcs.s));
         available &= ~group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w));
      }
      for (unsigned s = 0; s < ARRAY_SIZE(use->srcs.s); ++s)
         if (s != 2 && overlaps_temp(use->srcs.s[s], intermediate))
            available = 0;

      pco_ref scratch = find_overwritten_temp(use, temps, available);
      if (pco_ref_is_null(scratch))
         continue;

      first->hdr.oporg = PCO_OPORG_P0_P1;
      attach_phase1_mul(first, scratch, second->srcs.s[0], second->srcs.s[1]);
      use->srcs.s[2] = scratch;
      list_del(&second->link);
      ralloc_free(second);
      unsigned index = 0;
      pco_foreach_igrp_in_block (g, block)
         g->index = index++;
      return true;
   }
   return false;
}

/* Pair the two independent bias operations and then the final B/A
 * arithmetic. Both bias operations read the original power before
 * either phase writes back; each saturated color keeps its operands.
 */
static bool pair_dynamic_alpha_arithmetic(pco_igrp *pack, unsigned temps)
{
   const pco_instr *convert = pack->instrs[PCO_OP_PHASE_0];
   if (!convert || convert->op != PCO_OP_F16SOP_RGBA_VAR_ALPHA || !pack->hdr.end)
      return false;

   pco_igrp *alpha = pco_prev_igrp(pack);
   pco_igrp *add = pco_prev_igrp(alpha);
   pco_igrp *blue = pco_prev_igrp(add);
   pco_igrp *rg = pco_prev_igrp(blue);
   pco_igrp *sum = pco_prev_igrp(rg);
   if (!sum || sum->parent_block != pack->parent_block)
      return false;

   pco_igrp *region[] = { sum, rg, blue, add, alpha };
   for (unsigned i = 0; i < ARRAY_SIZE(region); ++i) {
      pco_igrp *g = region[i];
      if (g->parent_block != pack->parent_block ||
          g->hdr.oporg != (g == rg ? PCO_OPORG_P0_P1 : PCO_OPORG_P0) ||
          !g->hdr.w0p || (g != rg && g->hdr.w1p) ||
          !mask_prefix_group(g, temps) || !internal_temp_group_safe(g, 0) ||
          !group_io_is(g->iss.is[4], PCO_IO_FT0))
         return false;
   }

   const pco_instr *bias = add->instrs[PCO_OP_PHASE_0];
   const pco_instr *a = alpha->instrs[PCO_OP_PHASE_0];
   const pco_instr *b = blue->instrs[PCO_OP_PHASE_0];
   if (!bias || bias->op != PCO_OP_FADD || pco_instr_get_sat(bias) ||
       !group_io_is(bias->dest[0], PCO_IO_FT0) ||
       !group_io_is(bias->src[0], PCO_IO_S0) ||
       !group_io_is(bias->src[1], PCO_IO_S1) ||
       pco_ref_has_mods_set(bias->src[0]) || pco_ref_has_mods_set(bias->src[1]) ||
       !a || a->op != PCO_OP_FMAD || !pco_instr_get_sat(a) ||
       !group_io_is(a->dest[0], PCO_IO_FT0) ||
       !b || b->op != PCO_OP_FMAD || !pco_instr_get_sat(b) ||
       !plain_phase_fma(sum->instrs[PCO_OP_PHASE_0],
                        PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
       !pco_refs_are_equal(add->srcs.s[0], sum->srcs.s[1], true) ||
       !pco_refs_are_equal(add->srcs.s[1], pco_fone, true) ||
       !pco_refs_are_equal(add->dests.w[0], alpha->srcs.s[2], true) ||
       !pco_refs_are_equal(alpha->dests.w[0], pack->srcs.s[1], true) ||
       !pco_refs_are_equal(blue->dests.w[0], pack->srcs.s[0], true) ||
       !output_sat_temp(sum->dests.w[0], 1) ||
       !output_sat_temp(add->dests.w[0], 1) ||
       overlaps_temp(sum->dests.w[0], add->srcs.s[0]) ||
       overlaps_temp(sum->dests.w[0], add->dests.w[0]) ||
       !lighting_phase1_inputs(add, 2) || !lighting_phase1_inputs(alpha, 3) ||
       !lighting_groups_commute(add, rg) || !lighting_groups_commute(add, blue) ||
       !lighting_groups_commute(blue, alpha))
      return false;

   for (unsigned i = 0; i < 3; ++i)
      if (!group_io_is(a->src[i], PCO_IO_S0 + i) ||
          pco_ref_has_mods_set(a->src[i]))
         return false;

   pco_instr *paired = pco_fadd_(sum->parent_func, pco_ref_io(PCO_IO_FT1),
                                 pco_ref_io(PCO_IO_S3), pco_ref_io(PCO_IO_S4));
   paired->phase = PCO_OP_PHASE_1;
   paired->parent_igrp = sum;
   ralloc_steal(sum, paired);
   sum->instrs[PCO_OP_PHASE_1] = paired;
   sum->variant.instr[PCO_OP_PHASE_1].main = pco_fadd_variant(paired);
   sum->srcs.s[3] = add->srcs.s[0];
   sum->srcs.s[4] = add->srcs.s[1];
   sum->dests.w[1] = add->dests.w[0];
   sum->hdr.w1p = true;
   sum->hdr.oporg = PCO_OPORG_P0_P1;
   sum->iss.is[5] = pco_ref_io(PCO_IO_FT1);
   sum->variant.iss = pco_igrp_iss_variant(sum);

   list_del(&add->link);
   ralloc_free(add);
   move_lighting_phase1(blue, alpha);
   unsigned index = 0;
   pco_foreach_igrp_in_block (g, pack->parent_block)
      g->index = index++;
   return true;
}

/* Pair two adjacent single-phase FADD/FMUL/FMAD groups exposed right before
 * an f16sop terminal conversion after pack_f16sop_output removes the
 * intermediate pck.f16f16 group. Preserves source modifiers and .sat.
 */
static bool terminal_f16sop_alu_ok(pco_igrp *g, unsigned temps)
{
   if (!g || !mask_prefix_group(g, temps) || !internal_temp_group_safe(g, 0) ||
       g->hdr.oporg != PCO_OPORG_P0 || !g->hdr.w0p || g->hdr.w1p ||
       !group_io_is(g->iss.is[4], PCO_IO_FT0) ||
       !output_sat_temp(g->dests.w[0], 1))
      return false;
   const pco_instr *op = g->instrs[PCO_OP_PHASE_0];
   if (!op ||
       (op->op != PCO_OP_FADD && op->op != PCO_OP_FMUL && op->op != PCO_OP_FMAD) ||
       (op->op == PCO_OP_FMAD && pco_instr_get_lp(op)) ||
       !group_io_is(op->dest[0], PCO_IO_FT0))
      return false;
   for (unsigned s = 0; s < op->num_srcs; ++s) {
      pco_ref sr = op->src[s];
      if (!pco_ref_is_io(sr) || sr.val != PCO_IO_S0 + s ||
          sr.oneminus || sr.clamp || sr.elem ||
          (sr.abs && !pco_instr_src_has_abs(op, s)) ||
          (sr.neg && !pco_instr_src_has_neg(op, s)) ||
          (sr.flr && !pco_instr_src_has_flr(op, s)))
         return false;
   }
   return true;
}

static bool pair_terminal_f16sop_alu(pco_igrp *pack, unsigned temps)
{
   const pco_instr *convert = pack ? pack->instrs[PCO_OP_PHASE_0] : NULL;
   if (!convert || !pack->hdr.end ||
       (convert->op != PCO_OP_F16SOP_RGBA &&
        convert->op != PCO_OP_F16SOP_RGBA_VAR_ALPHA))
      return false;

   pco_igrp *b = pco_prev_igrp(pack);
   pco_igrp *a = b ? pco_prev_igrp(b) : NULL;
   if (!a || a->parent_block != pack->parent_block ||
       b->parent_block != pack->parent_block ||
       !terminal_f16sop_alu_ok(a, temps) || !terminal_f16sop_alu_ok(b, temps) ||
       pco_instr_get_sat(a->instrs[PCO_OP_PHASE_0]) !=
          pco_instr_get_sat(b->instrs[PCO_OP_PHASE_0]) ||
       !lighting_groups_commute(a, b))
      return false;

   if (lighting_phase1_inputs(b, b->instrs[PCO_OP_PHASE_0]->num_srcs)) {
      move_lighting_phase1(a, b);
   } else if (lighting_phase1_inputs(a, a->instrs[PCO_OP_PHASE_0]->num_srcs)) {
      move_lighting_phase1(b, a);
   } else {
      return false;
   }

   unsigned index = 0;
   pco_foreach_igrp_in_block (g, pack->parent_block)
      g->index = index++;
   return true;
}

/* Carry the power chain in INTL0, including the zero established by the
 * cutoff for lanes where FLOG/FEXP are masked. The final paired bias
 * still writes the separate alpha result back to the original TEMP.
 */
static bool forward_paired_power_through_internal(pco_igrp *pack, unsigned temps)
{
   if (!temps || temps > 64 || !pack->instrs[PCO_OP_PHASE_0] ||
       pack->instrs[PCO_OP_PHASE_0]->op != PCO_OP_F16SOP_RGBA_VAR_ALPHA)
      return false;

   pco_igrp *ba = pco_prev_igrp(pack);
   pco_igrp *rg = pco_prev_igrp(ba);
   pco_igrp *bias = pco_prev_igrp(rg);
   pco_igrp *exp = pco_prev_igrp(bias);
   pco_igrp *scale = pco_prev_igrp(exp);
   pco_igrp *log = pco_prev_igrp(scale);
   pco_igrp *clamp = pco_prev_igrp(log);
   if (!clamp || clamp->parent_block != pack->parent_block)
      return false;

   const pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   const pco_ref power = log->dests.w[0];
   if (!output_sat_temp(power, 1) ||
       !ref_src_map_valid(internal, PCO_IO_S0, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S1, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S3, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S4, NULL) ||
       !pco_refs_are_equal(clamp->dests.w[0], power, true) ||
       !pco_refs_are_equal(log->srcs.s[0], power, true) ||
       !pco_refs_are_equal(scale->srcs.s[4], power, true) ||
       !pco_refs_are_equal(scale->dests.w[1], power, true) ||
       !pco_refs_are_equal(exp->srcs.s[0], power, true) ||
       !pco_refs_are_equal(exp->dests.w[0], power, true) ||
       !pco_refs_are_equal(bias->srcs.s[1], power, true) ||
       !pco_refs_are_equal(bias->srcs.s[3], power, true) ||
       !pco_refs_are_equal(bias->dests.w[1], power, true))
      return false;

   for (pco_igrp *g = clamp; g; g = pco_next_igrp(g)) {
      if (g->parent_block != pack->parent_block ||
          (g != pack && !internal_temp_group_safe(g, 0)))
         return false;
      for (unsigned i = 0; i < ARRAY_SIZE(g->srcs.s); ++i)
         if (internal_temp_alias(g->srcs.s[i]))
            return false;
      for (unsigned i = 0; i < ARRAY_SIZE(g->dests.w); ++i)
         if (internal_temp_alias(g->dests.w[i]))
            return false;
      if (g == pack)
         break;
   }

   const pco_instr *log_op = log->instrs[PCO_OP_PHASE_0];
   const pco_instr *exp_op = exp->instrs[PCO_OP_PHASE_0];
   const pco_instr *alpha = bias->instrs[PCO_OP_PHASE_1];
   const pco_instr *select = scale->instrs[PCO_OP_PHASE_2_MOV];
   if (clamp->hdr.oporg != PCO_OPORG_P0_P2 || !clamp->hdr.w0p || clamp->hdr.w1p ||
       clamp->hdr.cc != PCO_CC_E1_ZX || clamp->hdr.rpt != 1 ||
       log->hdr.oporg != PCO_OPORG_P0 || exp->hdr.oporg != PCO_OPORG_P0 ||
       log->hdr.rpt != 1 || exp->hdr.rpt != 1 ||
       log->hdr.cc != PCO_CC_E1_Z0 || exp->hdr.cc != PCO_CC_E1_Z0 ||
       !log_op || log_op->op != PCO_OP_FLOG || !exp_op || exp_op->op != PCO_OP_FEXP ||
       !group_io_is(log_op->src[0], PCO_IO_S0) ||
       !group_io_is(exp_op->src[0], PCO_IO_S0) ||
       !group_io_is(log_op->dest[0], PCO_IO_W0) ||
       !group_io_is(exp_op->dest[0], PCO_IO_W0) ||
       scale->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       scale->hdr.cc != PCO_CC_E1_ZX || scale->hdr.rpt != 1 ||
       !plain_phase_mul(scale->instrs[PCO_OP_PHASE_1],
                        PCO_IO_S3, PCO_IO_S4, PCO_IO_FT1) ||
       !movc_writes_full_word(select) ||
       !group_io_is(select->dest[1], PCO_IO_W1) ||
       !group_io_is(select->src[3], PCO_IO_FT1) ||
       !group_io_is(select->src[4], PCO_IO_IS5) ||
       !group_io_is(scale->iss.is[5], PCO_IO_FT1) ||
       overlaps_temp(scale->dests.w[0], power) ||
       bias->hdr.oporg != PCO_OPORG_P0_P1 ||
       bias->hdr.cc != PCO_CC_E1_ZX || bias->hdr.rpt != 1 ||
       !plain_phase_fma(bias->instrs[PCO_OP_PHASE_0],
                        PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
       !alpha || alpha->op != PCO_OP_FADD ||
       !group_io_is(alpha->src[0], PCO_IO_S3))
      return false;

   for (unsigned i = 0; i < ARRAY_SIZE(scale->srcs.s); ++i) {
      if ((i != 4 && overlaps_temp(scale->srcs.s[i], power)) ||
          (i != 1 && i != 3 && overlaps_temp(bias->srcs.s[i], power)))
         return false;
   }

   clamp->dests.w[0] = internal;
   log->srcs.s[0] = log->dests.w[0] = internal;
   scale->srcs.s[4] = scale->dests.w[1] = internal;
   exp->srcs.s[0] = exp->dests.w[0] = internal;
   bias->srcs.s[1] = bias->srcs.s[3] = internal;
   return true;
}

/* Preserve the normalized component in the TEMP released by the
 * reflection chain. The final diffuse FMA can then replace the
 * bypass feeding the ordered clamp alongside the exponent multiply.
 */
static void pair_diffuse_fma_with_power(pco_igrp *dot, pco_igrp *pack,
                                       pco_ref scratch, unsigned temps)
{
   pco_igrp *middle = pco_prev_igrp(dot);
   pco_igrp *norm = middle ? pco_prev_igrp(middle) : NULL;
   pco_igrp *clamp = pack;
   for (unsigned i = 0; clamp && i < 5; ++i)
      clamp = pco_prev_igrp(clamp);
   if (!norm || !clamp || norm->parent_block != pack->parent_block)
      return;

   pco_instr *fma = dot->instrs[PCO_OP_PHASE_1];
   const pco_instr *bypass = clamp->instrs[PCO_OP_PHASE_0];
   pco_ref x = dot->srcs.s[3], factor = dot->srcs.s[4], diffuse = dot->srcs.s[5];
   if (dot->hdr.oporg != PCO_OPORG_P0_P1 ||
       clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       norm->hdr.cc != PCO_CC_E1_ZX || dot->hdr.cc != PCO_CC_E1_ZX ||
       clamp->hdr.cc != PCO_CC_E1_ZX ||
       !plain_phase_fma(fma, PCO_IO_S3, PCO_IO_S4, PCO_IO_S5, PCO_IO_FT1) ||
       !plain_phase_mul(norm->instrs[PCO_OP_PHASE_0],
                        PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
       !bypass || bypass->op != PCO_OP_MBYP ||
       !group_io_is(bypass->dest[0], PCO_IO_FT0) ||
       !group_io_is(bypass->src[0], PCO_IO_S0) ||
       pco_ref_has_mods_set(bypass->src[0]) ||
       !output_sat_temp(x, 1) || !output_sat_temp(factor, 1) ||
       !output_sat_temp(diffuse, 1) ||
       !pco_refs_are_equal(norm->dests.w[0], x, true) ||
       !pco_refs_are_equal(dot->dests.w[1], diffuse, true) ||
       !pco_refs_are_equal(clamp->srcs.s[0], diffuse, true) ||
       overlaps_temp(scratch, x) || overlaps_temp(scratch, diffuse) ||
       overlaps_temp(scratch, factor) || overlaps_temp(x, diffuse) ||
       overlaps_temp(x, factor) || overlaps_temp(factor, diffuse) ||
       !ref_src_map_valid(scratch, PCO_IO_S0, NULL) ||
       !ref_src_map_valid(factor, PCO_IO_S1, NULL) ||
       !ref_src_map_valid(diffuse, PCO_IO_S2, NULL))
      return;

   pco_igrp *x_end = NULL;
   for (pco_igrp *g = norm; ; g = pco_next_igrp(g)) {
      if (!internal_temp_group_safe(g, 0) || g->hdr.rpt != 1)
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
         const pco_ref ref = g->srcs.s[s];
         if (pco_ref_is_idx_reg(ref) || overlaps_temp(ref, scratch) ||
             (g->index > dot->index && !(g == clamp && !s) &&
              overlaps_temp(ref, diffuse)) ||
             (g != norm && !x_end && overlaps_temp(ref, x) &&
              (!pco_refs_are_equal(ref, x, true) ||
               !ref_src_map_valid(scratch, PCO_IO_S0 + s, NULL))))
            return;
      }
      for (unsigned w = 0; w < ARRAY_SIZE(g->dests.w); ++w) {
         const pco_ref ref = g->dests.w[w];
         if (pco_ref_is_idx_reg(ref) || overlaps_temp(ref, scratch) ||
             (g->index >= dot->index && overlaps_temp(ref, factor)) ||
             (g->index > dot->index && g != clamp && overlaps_temp(ref, diffuse)))
            return;
         if (g != norm && !x_end && overlaps_temp(ref, x)) {
            if (g->index <= dot->index || !pco_refs_are_equal(ref, x, true) ||
                g->hdr.cc != PCO_CC_E1_ZX ||
                (g->hdr.oporg != PCO_OPORG_P0 && g->hdr.oporg != PCO_OPORG_P0_P1))
               return;
            x_end = g;
         }
      }
      if (g == clamp)
         break;
   }
   if (!x_end)
      return;

   uint64_t live = BITFIELD64_BIT(scratch.val);
   if (!overlaps_temp(clamp->dests.w[0], diffuse))
      live |= BITFIELD64_BIT(diffuse.val);
   for (pco_igrp *g = pco_next_igrp(clamp); g && live; g = pco_next_igrp(g)) {
      if (!internal_temp_group_safe(g, 0) || g->hdr.rpt != 1)
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
         if (pco_ref_is_idx_reg(g->srcs.s[s]))
            return;
      if (group_temp_mask(g->srcs.s, ARRAY_SIZE(g->srcs.s)) & live)
         return;
      if (mask_prefix_group(g, temps) &&
          (g->hdr.oporg == PCO_OPORG_P0 || g->hdr.oporg == PCO_OPORG_P0_P1))
         live &= ~group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w));
   }
   if (live)
      return;

   norm->dests.w[0] = scratch;
   for (pco_igrp *g = pco_next_igrp(norm); ; g = pco_next_igrp(g)) {
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
         if (pco_refs_are_equal(g->srcs.s[s], x, true))
            g->srcs.s[s] = scratch;
      if (g == x_end)
         break;
   }
   dot->hdr.oporg = PCO_OPORG_P0;
   dot->hdr.w1p = false;
   dot->dests.w[1] = pco_ref_null();
   dot->iss.is[5] = pco_ref_null();
   for (unsigned s = 3; s < 6; ++s)
      dot->srcs.s[s] = pco_ref_null();
   dot->variant.iss = pco_igrp_iss_variant(dot);
   dot->instrs[PCO_OP_PHASE_1] = NULL;
   dot->enc.len.instrs[PCO_OP_PHASE_1] = 0;
   ralloc_free(clamp->instrs[PCO_OP_PHASE_0]);
   ralloc_steal(clamp, fma);
   fma->parent_igrp = clamp;
   clamp->instrs[PCO_OP_PHASE_0] = fma;
   fma->phase = PCO_OP_PHASE_0;
   fma->dest[0] = pco_ref_io(PCO_IO_FT0);
   for (unsigned s = 0; s < 3; ++s)
      fma->src[s] = pco_ref_io(PCO_IO_S0 + s);
   clamp->srcs.s[0] = scratch;
   clamp->srcs.s[1] = factor;
   clamp->srcs.s[2] = diffuse;
   clamp->variant.instr[PCO_OP_PHASE_0].main = pco_fmad_variant(fma);
}

/* The last reflection FMA consumes the scale before the power cutoff
 * initializes INTL0 again.
 */
static bool forward_paired_reflection_scale(pco_igrp *pack, unsigned temps)
{
   pco_igrp *cutoff = pack;
   for (unsigned n = 0; n < 7 && cutoff; ++n)
      cutoff = pco_prev_igrp(cutoff);
   pco_igrp *partial = cutoff ? pco_prev_igrp(cutoff) : NULL;
   pco_igrp *dot = partial ? pco_prev_igrp(partial) : NULL;
   pco_igrp *reflect = dot ? pco_prev_igrp(dot) : NULL;
   pco_igrp *mul = reflect ? pco_prev_igrp(reflect) : NULL;
   if (!mul || mul->parent_block != pack->parent_block)
      return false;

   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   pco_ref scale = mul->dests.w[0];
   if (!output_sat_temp(scale, 1) ||
       !plain_phase_mul(mul->instrs[PCO_OP_PHASE_0],
                        PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
       mul->hdr.oporg != PCO_OPORG_P0 || !mul->hdr.w0p ||
       !group_io_is(mul->iss.is[4], PCO_IO_FT0) ||
       !pco_refs_are_equal(reflect->srcs.s[1], scale, true) ||
       !pco_refs_are_equal(reflect->srcs.s[4], scale, true) ||
       !pco_refs_are_equal(dot->srcs.s[1], scale, true) ||
       !pco_refs_are_equal(cutoff->dests.w[0], internal, true) ||
       !ref_src_map_valid(internal, PCO_IO_S1, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S4, NULL))
      return false;

   for (pco_igrp *g = mul; g != cutoff; g = pco_next_igrp(g)) {
      if (!mask_prefix_group(g, temps) || !internal_temp_group_safe(g, 0))
         return false;
   }

   bool overwritten = false;
   for (pco_igrp *g = pco_next_igrp(mul); g != pack; g = pco_next_igrp(g)) {
      if (!internal_temp_group_safe(g, 0))
         return false;
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
         const bool replaced = (s == 1 && (g == reflect || g == dot)) ||
                               (s == 4 && g == reflect);
         if (pco_ref_is_idx_reg(g->srcs.s[s]) ||
             (!replaced && overlaps_temp(g->srcs.s[s], scale)))
            return false;
      }
      for (unsigned w = 0; w < ARRAY_SIZE(g->dests.w); ++w) {
         pco_ref dest = g->dests.w[w];
         if (pco_ref_is_idx_reg(dest))
            return false;
         if (!overlaps_temp(dest, scale))
            continue;
         if (!pco_refs_are_equal(dest, scale, true) || !mask_prefix_group(g, temps) ||
             (g->hdr.oporg != PCO_OPORG_P0 && g->hdr.oporg != PCO_OPORG_P0_P1))
            return false;
         overwritten = true;
      }
      if (overwritten)
         break;
   }
   if (!overwritten)
      return false;

   pco_igrp *last_add = pco_prev_igrp(mul);
   pco_igrp *first_add = last_add ? pco_prev_igrp(last_add) : NULL;
   bool forwarded_dot = false;
   if (first_add && first_add->parent_block == pack->parent_block &&
       pco_refs_are_equal(mul->srcs.s[0], scale, true) &&
       ref_src_map_valid(internal, PCO_IO_S0, NULL) &&
       ref_src_map_valid(internal, PCO_IO_S2, NULL)) {
      pco_igrp *adds[] = {first_add, last_add};
      bool forward = pco_refs_are_equal(last_add->srcs.s[2], scale, true);
      for (unsigned i = 0; i < ARRAY_SIZE(adds); ++i) {
         pco_igrp *g = adds[i];
         const pco_instr *op = g->instrs[PCO_OP_PHASE_0];
         if (!mask_prefix_group(g, temps) || !internal_temp_group_safe(g, 0) ||
             g->hdr.oporg != PCO_OPORG_P0_P1 || !g->hdr.w0p ||
             !op || op->op != PCO_OP_FMAD ||
             !group_io_is(op->dest[0], PCO_IO_FT0) ||
             !group_io_is(g->iss.is[4], PCO_IO_FT0) ||
             !pco_refs_are_equal(g->dests.w[0], scale, true) ||
             overlaps_temp(g->dests.w[1], scale))
            forward = false;
         for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
            if (pco_ref_is_idx_reg(g->srcs.s[s]) ||
                (overlaps_temp(g->srcs.s[s], scale) && (i != 1 || s != 2)))
               forward = false;
      }
      if (forward) {
         first_add->dests.w[0] = last_add->dests.w[0] = internal;
         last_add->srcs.s[2] = mul->srcs.s[0] = internal;
         forwarded_dot = true;
      }
   }

   mul->dests.w[0] = internal;
   reflect->srcs.s[1] = reflect->srcs.s[4] = dot->srcs.s[1] = internal;
   if (forwarded_dot)
      pair_diffuse_fma_with_power(last_add, pack, scale, temps);
   return true;
}

/* Keep the first reciprocal in INTL0 while the two independent
 * light-vector FMAs consume the two scalar normalization products in P1.
 * This retains the original FMA and normalization operand order.
 */
static bool pair_normalization_with_light_vector(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   const pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   if (!ref_src_map_valid(internal, PCO_IO_S1, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S4, NULL))
      return false;

   pco_foreach_igrp_in_block (rsq, block) {
      const pco_instr *op = rsq->instrs[PCO_OP_PHASE_0];
      const pco_ref old = rsq->dests.w[0];
      if (!op || op->op != PCO_OP_FRSQ || rsq->hdr.alutype != PCO_ALUTYPE_MAIN ||
          rsq->hdr.oporg != PCO_OPORG_P0 || rsq->hdr.cc != PCO_CC_E1_ZX ||
          rsq->hdr.rpt != 1 || rsq->hdr.atom || rsq->hdr.end || rsq->hdr.olchk ||
          !rsq->hdr.w0p || rsq->hdr.w1p || !output_sat_temp(old, 1) || old.val >= temps ||
          !pco_refs_are_equal(rsq->srcs.s[0], internal, true) ||
          !group_io_is(op->src[0], PCO_IO_S0) ||
          !group_io_is(op->dest[0], PCO_IO_W0))
         continue;

      pco_igrp *other_rsq = pco_next_igrp(rsq);
      pco_igrp *pair = pco_next_igrp(other_rsq);
      pco_igrp *normal_x = pco_next_igrp(pair);
      pco_igrp *rcp = pco_next_igrp(normal_x);
      pco_igrp *light_x = pco_next_igrp(rcp);
      pco_igrp *eye_yz = pco_next_igrp(light_x);
      pco_igrp *light_z = pco_next_igrp(eye_yz);
      if (!light_z || light_z->parent_block != block)
         continue;

      pco_igrp *region[] = { other_rsq, pair, normal_x, rcp, light_x, eye_yz, light_z };
      bool valid = true;
      for (unsigned i = 0; i < ARRAY_SIZE(region); ++i) {
         pco_igrp *g = region[i];
         if (g->parent_block != block || !mask_prefix_group(g, temps) ||
             !internal_temp_group_safe(g, 0))
            valid = false;
      }
      if (!valid || !other_rsq->instrs[PCO_OP_PHASE_0] ||
          other_rsq->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FRSQ ||
          !rcp->instrs[PCO_OP_PHASE_0] ||
          rcp->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FRCP ||
          pair->hdr.oporg != PCO_OPORG_P0_P1 || !pair->hdr.w0p || !pair->hdr.w1p ||
          normal_x->hdr.oporg != PCO_OPORG_P0_P1 || !normal_x->hdr.w0p ||
          !plain_phase_mul(pair->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
          !plain_phase_mul(pair->instrs[PCO_OP_PHASE_1],
                           PCO_IO_S3, PCO_IO_S4, PCO_IO_FT1) ||
          !plain_phase_mul(normal_x->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
          !group_io_is(pair->iss.is[4], PCO_IO_FT0) ||
          !group_io_is(pair->iss.is[5], PCO_IO_FT1) ||
          !pco_refs_are_equal(pair->srcs.s[1], old, true) ||
          !pco_refs_are_equal(pair->srcs.s[4], old, true) ||
          !pco_refs_are_equal(normal_x->srcs.s[1], old, true) ||
          !pco_refs_are_equal(normal_x->dests.w[0], old, true) ||
          !output_sat_temp(pair->srcs.s[0], 1) ||
          !output_sat_temp(pair->srcs.s[3], 1) ||
          !output_sat_temp(pair->dests.w[0], 1) ||
          !output_sat_temp(pair->dests.w[1], 1) ||
          !ref_src_map_valid(pair->srcs.s[0], PCO_IO_S3, NULL) ||
          !ref_src_map_valid(pair->srcs.s[3], PCO_IO_S3, NULL) ||
          !lighting_groups_commute(light_z, eye_yz))
         continue;

      pco_igrp *lights[] = { light_x, light_z };
      for (unsigned i = 0; i < ARRAY_SIZE(lights); ++i) {
         pco_igrp *g = lights[i];
         const pco_instr *fma = g->instrs[PCO_OP_PHASE_0];
         if (g->hdr.oporg != PCO_OPORG_P0 || !g->hdr.w0p || g->hdr.w1p ||
             !fma || fma->op != PCO_OP_FMAD ||
             !group_io_is(g->iss.is[4], PCO_IO_FT0))
            valid = false;
      }

      uint64_t old_bit = BITFIELD64_BIT(old.val);
      const uint64_t nr = group_temp_mask(pair->srcs.s, ARRAY_SIZE(pair->srcs.s)) & ~old_bit;
      const uint64_t nw = group_temp_mask(pair->dests.w, ARRAY_SIZE(pair->dests.w));
      if ((nw & old_bit) ||
          (group_temp_mask(other_rsq->srcs.s, ARRAY_SIZE(other_rsq->srcs.s)) & old_bit) ||
          (group_temp_mask(other_rsq->dests.w, ARRAY_SIZE(other_rsq->dests.w)) & old_bit))
         valid = false;
      for (unsigned i = 0; i < ARRAY_SIZE(normal_x->srcs.s); ++i)
         if (i != 1 && overlaps_temp(normal_x->srcs.s[i], old))
            valid = false;
      pco_igrp *crossed[] = { normal_x, rcp, light_x, light_z };
      for (unsigned i = 0; i < ARRAY_SIZE(crossed); ++i) {
         pco_igrp *g = crossed[i];
         const uint64_t reads = group_temp_mask(g->srcs.s, ARRAY_SIZE(g->srcs.s));
         const uint64_t writes = group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w));
         if ((nw & (reads | writes)) || (nr & writes))
            valid = false;
      }

      for (pco_igrp *g = pco_next_igrp(light_z); valid && g; g = pco_next_igrp(g)) {
         if (g->parent_block != block || !internal_temp_group_safe(g, 0) ||
             g->hdr.cc != PCO_CC_E1_ZX || g->hdr.rpt != 1) {
            valid = false;
            break;
         }
         for (unsigned i = 0; i < ARRAY_SIZE(g->srcs.s); ++i)
            if (internal_temp_alias(g->srcs.s[i]))
               valid = false;
         if (pco_refs_are_equal(g->dests.w[0], internal, true) ||
             pco_refs_are_equal(g->dests.w[1], internal, true))
            break;
      }
      if (!valid)
         continue;

      rsq->dests.w[0] = internal;
      normal_x->srcs.s[1] = internal;
      light_x->hdr.oporg = light_z->hdr.oporg = PCO_OPORG_P0_P1;
      attach_phase1_mul(light_x, pair->dests.w[0], pair->srcs.s[0], internal);
      attach_phase1_mul(light_z, pair->dests.w[1], pair->srcs.s[3], internal);
      list_del(&light_z->link);
      list_addtail(&light_z->link, &eye_yz->link);
      list_del(&pair->link);
      ralloc_free(pair);
      unsigned index = 0;
      pco_foreach_igrp_in_block (g, block)
         g->index = index++;
      return true;
   }
   return false;
}

/* Reuse the dead reciprocal input when its result is the only value in
 * the highest TEMP word. All readers before the next input definition
 * must use explicit scalar slots under the same execution mask.
 */
static bool reuse_reciprocal_input(pco_block *block)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   const unsigned temps = func->temps;
   if (!temps || temps > 64 || temps != shader->data.common.temps ||
       shader->data.common.spilled_temps ||
       temps % ROGUE_USRM_GRANULARITY_IN_REGISTERS != 1)
      return false;

   pco_ref high = pco_ref_hwreg(temps - 1, PCO_REG_CLASS_TEMP);
   pco_ref input = pco_ref_null();
   pco_igrp *rcp = NULL;
   pco_igrp *end = NULL;
   bool read = false;
   pco_foreach_igrp_in_block (group, block) {
      const pco_instr *op = group->instrs[PCO_OP_PHASE_0];
      const bool terminal_pack = group->hdr.end && op &&
         (op->op == PCO_OP_F16SOP_RGBA || op->op == PCO_OP_F16SOP_RGBA_VAR_ALPHA);
      if (!terminal_pack && !internal_temp_group_safe(group, temps - 1))
         return false;

      const bool live = rcp && !end;
      if (live && (group->hdr.alutype != PCO_ALUTYPE_MAIN ||
                   group->hdr.cc != rcp->hdr.cc || group->hdr.rpt != 1 ||
                   (group->hdr.oporg != PCO_OPORG_P0 &&
                    group->hdr.oporg != PCO_OPORG_P0_P1) ||
                   group_writes_predicate(group)))
         return false;
      if (live) {
         pco_foreach_phase_in_igrp (group, phase) {
            pco_instr *instr = group->instrs[phase];
            pco_foreach_instr_src (ref, instr)
               if (overlaps_temp(*ref, input))
                  return false;
            pco_foreach_instr_dest (ref, instr)
               if (overlaps_temp(*ref, input))
                  return false;
         }
      }

      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         pco_ref ref = group->srcs.s[s];
         if (pco_ref_is_idx_reg(ref) || (live && overlaps_temp(ref, input)))
            return false;
         if (overlaps_temp(ref, high)) {
            if (!live || !pco_refs_are_equal(ref, high, true) ||
                !ref_src_map_valid(input, PCO_IO_S0 + s, NULL))
               return false;
            read = true;
         }
      }
      for (unsigned w = 0; w < ARRAY_SIZE(group->dests.w); ++w) {
         pco_ref ref = group->dests.w[w];
         if (pco_ref_is_idx_reg(ref))
            return false;
         if (live && overlaps_temp(ref, input)) {
            if (!pco_refs_are_equal(ref, input, true))
               return false;
            end = group;
         }
         if (!overlaps_temp(ref, high))
            continue;
         if (rcp || w || !pco_refs_are_equal(ref, high, true) ||
             !mask_prefix_group(group, temps) || group->hdr.oporg != PCO_OPORG_P0 ||
             !group->hdr.w0p || group->hdr.w1p || !op || op->op != PCO_OP_FRCP ||
             !group_io_is(op->src[0], PCO_IO_S0) ||
             !group_io_is(op->dest[0], PCO_IO_W0) ||
             !output_sat_temp(group->srcs.s[0], 1))
            return false;
         rcp = group;
         input = group->srcs.s[0];
      }
   }
   if (!read || !end)
      return false;

   rcp->dests.w[0] = input;
   for (pco_igrp *group = pco_next_igrp(rcp); ; group = pco_next_igrp(group)) {
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
         if (pco_refs_are_equal(group->srcs.s[s], high, true))
            group->srcs.s[s] = input;
      if (group == end)
         break;
   }
   func->temps = shader->data.common.temps = temps - 1;
   return true;
}

/* Reuse the last reciprocal input and the pending second product's
 * destination for the two light values. This keeps both original
 * normalization operands alive across light reconstruction.
 */
static bool pair_products_with_length(pco_block *block, unsigned temps)
{
   const pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   pco_foreach_igrp_in_block (products, block) {
      pco_igrp *light = pco_next_igrp(products);
      pco_igrp *length_y = light ? pco_next_igrp(light) : NULL;
      pco_igrp *length_x = length_y ? pco_next_igrp(length_y) : NULL;
      pco_igrp *rsq = length_x ? pco_next_igrp(length_x) : NULL;
      pco_igrp *normalize = rsq ? pco_next_igrp(rsq) : NULL;
      if (!normalize || normalize->parent_block != block)
         return false;

      if (products->hdr.oporg != PCO_OPORG_P0_P1 ||
          light->hdr.oporg != PCO_OPORG_P0_P1 ||
          length_y->hdr.oporg != PCO_OPORG_P0 ||
          length_x->hdr.oporg != PCO_OPORG_P0 ||
          rsq->hdr.oporg != PCO_OPORG_P0 ||
          normalize->hdr.oporg != PCO_OPORG_P0_P1 ||
          !plain_phase_mul(products->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
          !plain_phase_mul(products->instrs[PCO_OP_PHASE_1],
                           PCO_IO_S3, PCO_IO_S4, PCO_IO_FT1) ||
          !plain_phase_fma(length_y->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
          !plain_phase_fma(length_x->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
          !rsq->instrs[PCO_OP_PHASE_0] ||
          rsq->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FRSQ ||
          !plain_phase_mul(normalize->instrs[PCO_OP_PHASE_1],
                           PCO_IO_S3, PCO_IO_S4, PCO_IO_FT1) ||
          !pco_refs_are_equal(length_y->dests.w[0], internal, true) ||
          !pco_refs_are_equal(length_x->srcs.s[2], internal, true) ||
          !pco_refs_are_equal(length_x->dests.w[0], internal, true) ||
          !pco_refs_are_equal(rsq->srcs.s[0], internal, true) ||
          !pco_refs_are_equal(rsq->dests.w[0], internal, true) ||
          !pco_refs_are_equal(normalize->srcs.s[4], internal, true))
         continue;

      pco_ref y = light->dests.w[0], square = light->dests.w[1];
      pco_ref recip = light->srcs.s[1];
      pco_ref a = products->dests.w[0], b = products->dests.w[1];
      pco_ref scale = products->srcs.s[1];
      pco_ref refs[] = {y, square, recip, a, b, scale};
      uint64_t used = 0;
      bool valid = true;
      for (unsigned i = 0; i < ARRAY_SIZE(refs); ++i) {
         if (!output_sat_temp(refs[i], 1) || refs[i].val >= temps ||
             (used & BITFIELD64_BIT(refs[i].val))) {
            valid = false;
            break;
         }
         used |= BITFIELD64_BIT(refs[i].val);
      }
      if (!valid ||
          !pco_refs_are_equal(products->srcs.s[0], square, true) ||
          !pco_refs_are_equal(products->srcs.s[3], y, true) ||
          !pco_refs_are_equal(products->srcs.s[4], scale, true) ||
          !pco_refs_are_equal(length_y->srcs.s[0], y, true) ||
          !pco_refs_are_equal(length_y->srcs.s[1], y, true) ||
          !pco_refs_are_equal(length_y->srcs.s[2], square, true) ||
          !pco_refs_are_equal(normalize->srcs.s[3], y, true) ||
          !pco_refs_are_equal(normalize->dests.w[1], y, true) ||
          !ref_src_map_valid(square, PCO_IO_S3, NULL) ||
          !ref_src_map_valid(y, PCO_IO_S3, NULL) ||
          !ref_src_map_valid(scale, PCO_IO_S4, NULL) ||
          !ref_src_map_valid(recip, PCO_IO_S1, NULL) ||
          !ref_src_map_valid(recip, PCO_IO_S3, NULL) ||
          !ref_src_map_valid(b, PCO_IO_S2, NULL))
         continue;

      for (pco_igrp *g = products; g != pco_next_igrp(normalize); g = pco_next_igrp(g)) {
         if (g->hdr.cc != PCO_CC_E1_ZX || g->hdr.rpt != 1 ||
             g->hdr.end || g->hdr.olchk || !g->hdr.w0p ||
             !internal_temp_group_safe(g, 0) ||
             (g->hdr.oporg == PCO_OPORG_P0_P1 &&
              (!g->hdr.w1p || !group_io_is(g->iss.is[5], PCO_IO_FT1))))
            valid = false;
         for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
            if (pco_ref_is_idx_reg(g->srcs.s[s]))
               valid = false;
         for (unsigned w = 0; w < ARRAY_SIZE(g->dests.w); ++w)
            if (pco_ref_is_idx_reg(g->dests.w[w]))
               valid = false;
      }
      if (length_y->hdr.w1p || length_x->hdr.w1p)
         valid = false;
      const uint64_t moved_products = BITFIELD64_BIT(a.val) | BITFIELD64_BIT(b.val);
      for (pco_igrp *g = light; g != rsq; g = pco_next_igrp(g)) {
         if ((group_temp_mask(g->srcs.s, ARRAY_SIZE(g->srcs.s)) |
              group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w))) & moved_products)
            valid = false;
      }
      if (!valid)
         continue;

      uint64_t live = BITFIELD64_BIT(y.val) | BITFIELD64_BIT(square.val) |
                      BITFIELD64_BIT(recip.val);
      for (pco_igrp *g = length_y; g && live; g = pco_next_igrp(g)) {
         if (g->parent_block != block || !internal_temp_group_safe(g, 0) ||
             g->hdr.cc != PCO_CC_E1_ZX || g->hdr.rpt != 1 ||
             (g->hdr.oporg != PCO_OPORG_P0 && g->hdr.oporg != PCO_OPORG_P0_P1)) {
            valid = false;
            break;
         }
         for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
            const bool replaced = (g == length_y && s < 3) ||
                                  (g == normalize && s == 3);
            pco_ref src = g->srcs.s[s];
            if (pco_ref_is_idx_reg(src) ||
                (!replaced && (group_temp_mask(&src, 1) & live)))
               valid = false;
         }
         for (unsigned w = 0; w < ARRAY_SIZE(g->dests.w); ++w) {
            pco_ref dest = g->dests.w[w];
            const uint64_t writes = group_temp_mask(&dest, 1) & live;
            if (pco_ref_is_idx_reg(dest) ||
                (writes && (!output_sat_temp(dest, 1) ||
                            (g != normalize && g->index <= normalize->index))))
               valid = false;
            live &= ~writes;
         }
      }
      if (!valid || live)
         continue;

      light->dests.w[0] = recip;
      light->dests.w[1] = b;
      length_y->srcs.s[0] = length_y->srcs.s[1] = recip;
      length_y->srcs.s[2] = b;
      normalize->srcs.s[3] = recip;
      length_y->hdr.oporg = length_x->hdr.oporg = PCO_OPORG_P0_P1;
      attach_phase1_mul(length_y, a, square, scale);
      attach_phase1_mul(length_x, b, y, scale);
      list_del(&products->link);
      ralloc_free(products);
      unsigned index = 0;
      pco_foreach_igrp_in_block (g, block)
         g->index = index++;
      return true;
   }
   return false;
}

/* The multiply's other phase can still read the old INTL0. Its W1
 * write then feeds one or two consecutive FMAs that already replace
 * INTL0 at the end of the chain.
 */
static bool forward_dot_product(pco_igrp *mul, pco_igrp *pack, unsigned temps)
{
   const pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   const pco_ref part = mul->dests.w[1];
   const pco_instr *product = mul->instrs[PCO_OP_PHASE_1];
   if (!output_sat_temp(part, 1) || part.val >= temps ||
       mul->hdr.oporg != PCO_OPORG_P0_P1 || !mul->hdr.w1p ||
       mul->hdr.cc != PCO_CC_E1_ZX || mul->hdr.rpt != 1 ||
       !internal_temp_group_safe(mul, 0) ||
       !plain_phase_mul(product, PCO_IO_S3, PCO_IO_S4, PCO_IO_FT1) ||
       !group_io_is(mul->iss.is[5], PCO_IO_FT1) ||
       internal_temp_alias(mul->dests.w[0]) ||
       overlaps_temp(mul->dests.w[0], part) ||
       !ref_src_map_valid(internal, PCO_IO_S2, NULL))
      return false;

   pco_igrp *first = pco_next_igrp(mul);
   pco_igrp *last = first;
   if (first && pco_refs_are_equal(first->dests.w[0], part, true))
      last = pco_next_igrp(first);
   if (!last || last->parent_block != pack->parent_block ||
       !pco_refs_are_equal(last->dests.w[0], internal, true))
      return false;

   for (pco_igrp *g = first; ; g = pco_next_igrp(g)) {
      const pco_instr *add = g->instrs[PCO_OP_PHASE_0];
      if (g->hdr.cc != PCO_CC_E1_ZX || g->hdr.rpt != 1 || !g->hdr.w0p ||
          !internal_temp_group_safe(g, 0) || !add || add->op != PCO_OP_FMAD ||
          !group_io_is(add->src[2], PCO_IO_S2) ||
          !pco_refs_are_equal(g->srcs.s[2], part, true) ||
          internal_temp_alias(g->dests.w[1]) || overlaps_temp(g->dests.w[1], part) ||
          (g != last && (g->hdr.oporg != PCO_OPORG_P0 ||
                         !group_io_is(add->dest[0], PCO_IO_FT0) ||
                         !group_io_is(g->iss.is[4], PCO_IO_FT0))))
         return false;
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
         const pco_ref src = g->srcs.s[s];
         if (internal_temp_alias(src) ||
             (s != 2 && overlaps_temp(src, part) &&
              (g != last || g != first || s != 5 ||
               !pco_refs_are_equal(src, part, true) ||
               !ref_src_map_valid(internal, PCO_IO_S5, NULL))))
            return false;
      }
      if (g == last)
         break;
   }

   for (pco_igrp *g = pco_next_igrp(last); g; g = pco_next_igrp(g)) {
      if (g != pack && !internal_temp_group_safe(g, 0))
         return false;
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
         if (pco_ref_is_idx_reg(g->srcs.s[s]) || overlaps_temp(g->srcs.s[s], part))
            return false;
      bool killed = false;
      for (unsigned w = 0; w < ARRAY_SIZE(g->dests.w); ++w) {
         pco_ref dest = g->dests.w[w];
         if (pco_ref_is_idx_reg(dest))
            return false;
         if (!overlaps_temp(dest, part))
            continue;
         const pco_instr *move = g->instrs[PCO_OP_PHASE_2_MOV];
         if (!pco_refs_are_equal(dest, part, true) || g->hdr.cc != PCO_CC_E1_ZX ||
             g->hdr.rpt != 1 || (move && (w || !movc_writes_full_word(move))))
            return false;
         killed = true;
      }
      if (g == pack || killed)
         break;
   }

   mul->dests.w[1] = internal;
   first->srcs.s[2] = internal;
   if (first != last) {
      first->dests.w[0] = internal;
      last->srcs.s[2] = internal;
   } else if (pco_refs_are_equal(first->srcs.s[5], part, true)) {
      first->srcs.s[5] = internal;
   }
   return true;
}

static void forward_dot_products(pco_igrp *pack, unsigned temps)
{
   pco_igrp *cutoff = pack;
   for (unsigned i = 0; cutoff && i < 7; ++i)
      cutoff = pco_prev_igrp(cutoff);
   pco_igrp *specular = cutoff ? pco_prev_igrp(cutoff) : NULL;
   specular = specular ? pco_prev_igrp(specular) : NULL;
   if (!specular || specular->parent_block != pack->parent_block)
      return;
   pco_igrp *diffuse = specular;
   for (unsigned i = 0; diffuse && i < 5; ++i)
      diffuse = pco_prev_igrp(diffuse);
   if (diffuse)
      forward_dot_product(diffuse, pack, temps);
   forward_dot_product(specular, pack, temps);
}

/* Issue an independent reciprocal before the first reads of two
 * square-root reciprocals. Preserve both product lanes and their inputs.
 */
static bool fill_normalization_rsq_latency(pco_block *block, unsigned temps)
{
   pco_foreach_igrp_in_block (rcp, block) {
      const pco_instr *op = rcp->instrs[PCO_OP_PHASE_0];
      if (!op || op->op != PCO_OP_FRCP || rcp->hdr.oporg != PCO_OPORG_P0 ||
          !mask_prefix_group(rcp, temps))
         continue;
      pco_igrp *products = pco_prev_igrp(rcp);
      pco_igrp *last_rsq = products ? pco_prev_igrp(products) : NULL;
      pco_igrp *first_rsq = last_rsq ? pco_prev_igrp(last_rsq) : NULL;
      if (!first_rsq || first_rsq->parent_block != block ||
          products->hdr.oporg != PCO_OPORG_P0_P1 ||
          products->hdr.cc != rcp->hdr.cc || products->hdr.rpt != 1 ||
          products->hdr.olchk || products->hdr.end ||
          !internal_temp_group_safe(products, 0) ||
          !lighting_groups_commute(products, rcp))
         continue;
      const pco_instr *a = first_rsq->instrs[PCO_OP_PHASE_0];
      const pco_instr *b = last_rsq->instrs[PCO_OP_PHASE_0];
      if (!a || a->op != PCO_OP_FRSQ || !b || b->op != PCO_OP_FRSQ ||
          !plain_phase_mul(products->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
          !plain_phase_mul(products->instrs[PCO_OP_PHASE_1],
                           PCO_IO_S3, PCO_IO_S4, PCO_IO_FT1) ||
          !pco_refs_are_equal(first_rsq->dests.w[0], products->srcs.s[1], true) ||
          !pco_refs_are_equal(last_rsq->dests.w[0], products->srcs.s[4], true))
         continue;

      list_del(&rcp->link);
      list_addtail(&rcp->link, &products->link);
      SWAP(rcp->index, products->index);
      return true;
   }
   return false;
}

static bool vertex_output_temp_dead_after(pco_igrp *write, pco_ref value)
{
   unsigned temps = write->parent_func->temps;
   for (pco_igrp *g = pco_next_igrp(write); g; g = pco_next_igrp(g)) {
      const pco_instr *be = g->instrs[PCO_OP_PHASE_BACKEND];
      bool direct_output = g->hdr.oporg == PCO_OPORG_BE && be &&
                           (be->op == PCO_OP_UVSW_WRITE ||
                            be->op == PCO_OP_UVSW_EMIT_ENDTASK ||
                            be->op == PCO_OP_UVSW_WRITE_EMIT_ENDTASK);
      if (!direct_output &&
          (g->hdr.rpt != 1 || !internal_temp_group_safe(g, temps)))
         return false;

      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
         pco_ref src = g->srcs.s[s];
         if (pco_ref_is_idx_reg(src) || overlaps_temp(src, value))
            return false;
      }

      if (g->hdr.cc != PCO_CC_E1_ZX)
         continue;
      for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d)
         if (output_sat_temp(g->dests.w[d], 1) &&
             pco_refs_are_equal(g->dests.w[d], value, true))
            return true;
   }
   return true;
}

static bool plain_phase_alu(pco_instr *op, enum pco_io a, enum pco_io b,
                            enum pco_io c, enum pco_io dest)
{
   return plain_phase_fma(op, a, b, c, dest) ||
          plain_phase_add(op, a, b, dest) ||
          plain_phase_mul(op, a, b, dest);
}

/* Forward the final lane of a repeated UVSW write through MOVWM. The
 * other lanes may issue first only if neither ALU writes their TEMP span.
 */
static pco_igrp *forward_vertex_output_lane(pco_igrp *write, pco_igrp *end)
{
   pco_igrp *alu = pco_prev_igrp(write);
   if (!alu || alu == pco_first_igrp(write->parent_block) ||
       write->hdr.oporg != PCO_OPORG_BE || write->hdr.rpt < 2 ||
       write->hdr.cc != PCO_CC_E1_ZX || write->hdr.end ||
       alu->hdr.rpt != 1 ||
       alu->hdr.cc != PCO_CC_E1_ZX || alu->hdr.end || alu->hdr.atom ||
       alu->hdr.olchk || !alu->hdr.w0p ||
       !group_io_is(alu->iss.is[4], PCO_IO_FT0) ||
       !plain_phase_alu(alu->instrs[PCO_OP_PHASE_0],
                        PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0))
      return NULL;

   bool dual = alu->hdr.oporg == PCO_OPORG_P0_P1;
   if (dual) {
      if (!alu->hdr.w1p || !group_io_is(alu->iss.is[5], PCO_IO_FT1) ||
          !plain_phase_alu(alu->instrs[PCO_OP_PHASE_1],
                           PCO_IO_S3, PCO_IO_S4, PCO_IO_S5, PCO_IO_FT1) ||
          !output_sat_temp(alu->dests.w[1], 1))
         return NULL;
   } else if (alu->hdr.oporg != PCO_OPORG_P0 || alu->hdr.w1p) {
      return NULL;
   }

   const pco_instr *store = write->instrs[PCO_OP_PHASE_BACKEND];
   unsigned prefix = write->hdr.rpt - 1;
   pco_ref lanes = write->srcs.s[0];
   if (!store || store->op != PCO_OP_UVSW_WRITE ||
       !output_sat_temp(lanes, write->hdr.rpt) ||
       !output_sat_temp(alu->dests.w[0], 1) ||
       pco_ref_get_imm(store->src[1]) + prefix > UINT8_MAX)
      return NULL;

   pco_ref earlier = pco_ref_chans(lanes, prefix);
   pco_ref final = pco_ref_hwreg(lanes.val + prefix, PCO_REG_CLASS_TEMP);
   bool from_second = dual && pco_refs_are_equal(alu->dests.w[1], final, true);
   if ((!from_second && !pco_refs_are_equal(alu->dests.w[0], final, true)) ||
       overlaps_temp(alu->dests.w[0], earlier) ||
       (dual && overlaps_temp(alu->dests.w[1], earlier)) ||
       (!end && !vertex_output_temp_dead_after(write, final)))
      return NULL;

   pco_func *func = alu->parent_func;
   pco_ref addr = pco_ref_imm32(pco_ref_get_imm(store->src[1]) + prefix);
   pco_ref w0 = pco_ref_io(PCO_IO_W0);
   pco_ref source = pco_ref_io(from_second ? PCO_IO_FT1 : PCO_IO_FT0);
   pco_instr *move = pco_movwm_(func, w0, source,
                              pco_ref_io(PCO_IO_IS4), .phase2end = true);
   pco_instr *output = end ? pco_uvsw_write_emit_endtask_(func, w0, addr, .end = true)
                           : pco_uvsw_write_(func, w0, addr);
   move->phase = PCO_OP_PHASE_2_MOV;
   move->parent_igrp = alu;
   output->phase = PCO_OP_PHASE_BACKEND;
   output->parent_igrp = alu;
   ralloc_steal(alu, move);
   ralloc_steal(alu, output);

   write->hdr.rpt = prefix;
   write->srcs.s[0] = earlier;
   list_del(&write->link);
   list_addtail(&write->link, &alu->link);
   SWAP(write->index, alu->index);

   alu->hdr.oporg = dual ? PCO_OPORG_P0_P1_P2_BE : PCO_OPORG_P0_P2_BE;
   alu->hdr.end = end != NULL;
   alu->hdr.w0p = false;
   if (from_second) {
      alu->dests.w[1] = alu->dests.w[0];
      alu->iss.is[5] = pco_ref_io(PCO_IO_FT0);
   }
   alu->dests.w[0] = pco_ref_null();
   alu->iss.is[4] = pco_ref_null();
   alu->variant.iss = pco_igrp_iss_variant(alu);
   alu->instrs[PCO_OP_PHASE_2_MOV] = move;
   alu->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movwm_variant(move);
   alu->instrs[PCO_OP_PHASE_BACKEND] = output;
   alu->variant.instr[PCO_OP_PHASE_BACKEND].backend =
      end ? pco_uvsw_write_emit_endtask_variant(output)
          : pco_uvsw_write_variant(output);
   if (end) {
      list_del(&end->link);
      ralloc_free(end);
   }
   return alu;
}

static pco_igrp *forward_vertex_outputs(pco_igrp *last, unsigned *offset_bytes)
{
   pco_block *block = last->parent_block;
   pco_igrp *terminal_write = pco_prev_igrp(last);
   const pco_instr *emit = last->instrs[PCO_OP_PHASE_BACKEND];
   bool changed = false;
   for (pco_igrp *write = pco_first_igrp(block); write && write != last;) {
      pco_igrp *next = pco_next_igrp(write);
      bool ends_task = write == terminal_write && last->hdr.end &&
                       emit && emit->op == PCO_OP_UVSW_EMIT_ENDTASK;
      pco_igrp *output = forward_vertex_output_lane(write, ends_task ? last : NULL);
      if (output && ends_task) {
         last = output;
         changed = true;
         break;
      }
      changed |= output != NULL;
      write = next;
   }
   if (changed)
      recalculate_group_layout(block, offset_bytes);
   return last;
}

/* Reuse the upper words of the existing VTXIN allocation after their
 * original inputs die. Preserve each repeated UVSW source as a span.
 */
static bool reuse_dead_vertex_inputs(pco_igrp *last, unsigned *offset_bytes)
{
   pco_func *func = last->parent_func;
   pco_shader *shader = func->parent_shader;
   unsigned temps = func->temps;
   unsigned vtxins = ALIGN_POT(shader->data.common.vtxins, 4);
   if (pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183) ||
       shader->data.common.spilled_temps || temps != shader->data.common.temps ||
       temps <= 4 || temps > 8 || vtxins < temps || vtxins > 8)
      return false;

   pco_block *block = last->parent_block;
   unsigned written = 0;
   pco_foreach_igrp_in_block (g, block) {
      const pco_instr *be = g->instrs[PCO_OP_PHASE_BACKEND];
      if (g->hdr.alutype != PCO_ALUTYPE_MAIN || g->hdr.cc != PCO_CC_E1_ZX ||
          g->hdr.atom ||
          (g->hdr.rpt > 1 && (!be || be->op != PCO_OP_UVSW_WRITE ||
                             g->hdr.oporg != PCO_OPORG_BE)))
         return false;
      pco_foreach_phase_in_igrp (g, phase) {
         pco_instr *op = g->instrs[phase];
         switch (op->op) {
         case PCO_OP_FADD: case PCO_OP_FMUL: case PCO_OP_FMAD: case PCO_OP_FRSQ:
         case PCO_OP_MBYP: case PCO_OP_MOVWM: case PCO_OP_UVSW_WRITE:
         case PCO_OP_UVSW_EMIT_ENDTASK: case PCO_OP_UVSW_WRITE_EMIT_ENDTASK:
            break;
         default:
            return false;
         }
         pco_foreach_instr_src (src, op)
            if (pco_ref_is_idx_reg(*src) || pco_ref_is_temp(*src) ||
                pco_ref_is_vtxin(*src))
               return false;
         pco_foreach_instr_dest (dest, op)
            if (pco_ref_is_idx_reg(*dest) || pco_ref_is_temp(*dest) ||
                pco_ref_is_vtxin(*dest))
               return false;
      }

      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
         pco_ref src = g->srcs.s[s];
         if (pco_ref_is_idx_reg(src))
            return false;
         if (!pco_ref_is_temp(src) && !pco_ref_is_vtxin(src))
            continue;
         unsigned chans = pco_ref_get_chans(src);
         if (src.val + chans > (pco_ref_is_temp(src) ? temps : vtxins))
            return false;
         unsigned mask = BITFIELD_RANGE(src.val, chans);
         if (pco_ref_is_vtxin(src)) {
            if (written & mask)
               return false;
         } else if (src.val + chans > 4) {
            if (src.val < 4 || pco_ref_get_bits(src) != 32 || (mask & ~written))
               return false;
            src.reg_class = PCO_REG_CLASS_VTXIN;
            if (!ref_src_map_valid(src, PCO_IO_S0 + s, NULL))
               return false;
         }
      }
      for (unsigned w = 0; w < ARRAY_SIZE(g->dests.w); ++w) {
         pco_ref dest = g->dests.w[w];
         if (pco_ref_is_idx_reg(dest) || pco_ref_is_vtxin(dest))
            return false;
         if (!pco_ref_is_temp(dest))
            continue;
         unsigned chans = pco_ref_get_chans(dest);
         if (dest.val + chans > temps)
            return false;
         if (dest.val + chans > 4) {
            if (dest.val < 4 || pco_ref_get_bits(dest) != 32)
               return false;
            written |= BITFIELD_RANGE(dest.val, chans);
         }
      }
   }
   if (!written)
      return false;

   pco_foreach_igrp_in_block (g, block) {
      pco_ref *sets[] = { g->srcs.s, g->dests.w };
      const unsigned counts[] = { ARRAY_SIZE(g->srcs.s), ARRAY_SIZE(g->dests.w) };
      for (unsigned set = 0; set < ARRAY_SIZE(sets); ++set)
         for (unsigned i = 0; i < counts[set]; ++i)
            if (pco_ref_is_temp(sets[set][i]) && sets[set][i].val >= 4)
               sets[set][i].reg_class = PCO_REG_CLASS_VTXIN;
   }
   func->temps = shader->data.common.temps = 4;
   recalculate_group_layout(block, offset_bytes);
   return true;
}

/* A destination fence can be removed when the iterator writes previously
 * unused physical registers. Do the rename on the final groups: an earlier
 * pass cannot predict which scratch words a later scheduler will reuse.
 */
static bool below_iterator_padding(pco_ref ref, unsigned first)
{
   return !pco_ref_is_idx_reg(ref) &&
          (!pco_ref_is_temp(ref) ||
           (pco_ref_get_bits(ref) == 32 && ref.val + pco_ref_get_chans(ref) <= first));
}

static bool iterator_prefix_group(pco_igrp *g, unsigned first)
{
   for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
      if (!below_iterator_padding(g->srcs.s[s], first))
         return false;
   for (unsigned w = 0; w < ARRAY_SIZE(g->dests.w); ++w)
      if (!below_iterator_padding(g->dests.w[w], first))
         return false;
   if (g->hdr.alutype != PCO_ALUTYPE_CONTROL && (g->hdr.rpt != 1 || g->hdr.atom))
      return false;

   pco_foreach_phase_in_igrp (g, phase) {
      pco_instr *i = g->instrs[phase];
      pco_foreach_instr_src (src, i)
         if (!below_iterator_padding(*src, first))
            return false;
      pco_foreach_instr_dest (dst, i)
         if (!below_iterator_padding(*dst, first))
            return false;
      switch (i->op) {
      case PCO_OP_DITR: case PCO_OP_DITRP: {
         unsigned count = i->op == PCO_OP_DITR ? 2 : 3;
         if (pco_instr_get_f16(i) || !pco_ref_is_imm(i->src[count]) ||
             !output_sat_temp(i->dest[0], pco_ref_get_imm(i->src[count])))
            return false;
         break;
      }
      case PCO_OP_SMP: {
         /* The group backend routes the result through S4. Reuse the SMP
          * mode/width checks with the actual routed physical operands.
          */
         pco_instr sample = *i;
         pco_ref src[] = { i->src[0], g->srcs.s[0], g->srcs.s[1], g->srcs.s[2],
                           g->srcs.s[3], i->src[5] };
         sample.src = src;
         sample.dest = &g->srcs.s[4];
         if (!has_known_reuse_spans(&sample))
            return false;
         break;
      }
      case PCO_OP_ITRSMP:
         if (!has_known_reuse_spans(i))
            return false;
         break;
      case PCO_OP_WDF: case PCO_OP_FADD: case PCO_OP_FMUL: case PCO_OP_FMAD:
      case PCO_OP_MBYP: case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG:
      case PCO_OP_FEXP: case PCO_OP_TST: case PCO_OP_MOVC: case PCO_OP_PCK:
      case PCO_OP_BBYP0BM_IMM32:
         break;
      default:
         return false;
      }
   }
   return true;
}

/* Old words stop referring to the result after the first unconditional
 * scalar write. Group sources are read before either writeback. Keep a
 * packed or repeated operand intact if it contains any still-live word.
 */
static bool rename_iterator_suffix(pco_igrp *target, pco_ref old, unsigned first,
                                   bool apply)
{
   unsigned live = BITFIELD_MASK(pco_ref_get_chans(old));
   for (pco_igrp *g = pco_next_igrp(target); g; g = pco_next_igrp(g)) {
      /* After the last old word is overwritten, later operations cannot
       * reference the relocated result. Its padding was outside the whole
       * function's original allocation, including repeated pixel loads. */
      if (!live)
         return true;
      if (g->hdr.alutype != PCO_ALUTYPE_MAIN || g->hdr.cc != PCO_CC_E1_ZX || g->hdr.atom)
         return false;
      pco_foreach_phase_in_igrp (g, phase) {
         pco_instr *i = g->instrs[phase];
         switch (i->op) {
         case PCO_OP_FADD: case PCO_OP_FMUL: case PCO_OP_FMAD: case PCO_OP_MBYP:
         case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG: case PCO_OP_FEXP:
            if (g->hdr.rpt != 1)
               return false;
            break;
         case PCO_OP_F16SOP_RGBA:
         case PCO_OP_F16SOP_RGBA_VAR_ALPHA:
            if (g->hdr.rpt != 1)
               return false;
            break;
         case PCO_OP_UNPCK:
            if (!pco_ref_is_reg(g->srcs.s[0]) ||
                pco_ref_get_reg_class(g->srcs.s[0]) != PCO_REG_CLASS_PIXOUT ||
                !pco_ref_is_null(g->dests.w[1]) ||
                !output_sat_temp(g->dests.w[0], g->hdr.rpt))
               return false;
            break;
         case PCO_OP_PCK:
            if (g->hdr.rpt != 1 && (!g->hdr.end ||
                !pco_ref_is_reg(g->dests.w[0]) ||
                pco_ref_get_reg_class(g->dests.w[0]) != PCO_REG_CLASS_PIXOUT ||
                !pco_ref_is_null(g->dests.w[1])))
               return false;
            break;
         default:
            return false;
         }
         pco_foreach_instr_src (src, i)
            if (pco_ref_is_temp(*src) || pco_ref_is_idx_reg(*src) || pco_ref_is_pred(*src))
               return false;
         pco_foreach_instr_dest (dst, i)
            if (pco_ref_is_temp(*dst) || pco_ref_is_idx_reg(*dst) || pco_ref_is_pred(*dst))
               return false;
      }
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
         pco_ref *src = &g->srcs.s[s];
         if (!below_iterator_padding(*src, first))
            return false;
         if (!pco_ref_is_temp(*src))
            continue;
         if (pco_ref_get_chans(*src) < g->hdr.rpt)
            return false;
         for (unsigned c = 0; c < pco_ref_get_chans(old); ++c) {
            pco_ref word = pco_ref_hwreg(old.val + c, PCO_REG_CLASS_TEMP);
            if (!(live & BITFIELD_BIT(c)) || !overlaps_temp(*src, word))
               continue;
            if (pco_ref_get_chans(*src) != 1 || g->hdr.rpt != 1)
               return false;
            if (apply)
               src->val = first + c;
            break;
         }
      }
      for (unsigned w = 0; w < ARRAY_SIZE(g->dests.w); ++w) {
         pco_ref dst = g->dests.w[w];
         if (!below_iterator_padding(dst, first))
            return false;
         if (overlaps_temp(dst, old)) {
            if (!output_sat_temp(dst, g->hdr.rpt))
               return false;
            for (unsigned r = 0; r < g->hdr.rpt; ++r) {
               unsigned reg = dst.val + r;
               if (reg >= old.val && reg < old.val + pco_ref_get_chans(old))
                  live &= ~BITFIELD_BIT(reg - old.val);
            }
         }
      }
   }
   return true;
}

/* The renamed destination is unused throughout the checked prefix. An
 * ordinary pixel iterator only reads coefficients and shared descriptors.
 * Move its issue between two drains of its counter and reuse the later
 * drain, allowing at most one other request on that counter.
 */
static void fill_iterator_wait(pco_igrp *first, pco_igrp *second)
{
   pco_instr *a = first->instrs[PCO_OP_PHASE_CTRL], *b = second->instrs[PCO_OP_PHASE_CTRL];
   pco_func *func = first->parent_func;
   if (func->temps > 64 || internal_temp_span(a->dest[0], 64) || internal_temp_span(b->dest[0], 64))
      return;
   uint64_t pending = group_temp_mask(a->dest, 1) | group_temp_mask(b->dest, 1);
   pco_igrp *group = pco_next_igrp(second), *first_alu = group;
   while (group && group->parent_block == first->parent_block && mask_prefix_group(group, func->temps) &&
          internal_temp_group_safe(group, 0)) {
      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if ((reads | writes) & pending)
         break;
      group = pco_next_igrp(group);
   }
   if (!group || group == first_alu || group->parent_block != first->parent_block)
      return;
   /* Both results are still pending. A physical read or write of either
    * span, ordered operation or control group ends the scheduling window. */
   pco_builder builder = pco_builder_create(func, pco_cursor_before_igrp(group));
   pco_instr *wait = pco_wdf_(func, b->src[0]);
   list_inithead(&wait->link);
   unsigned offset = 0;
   pco_instr_to_igrp(&builder, wait, pco_igrp_create(func), &offset);
   pco_instr_set_sched(b, PCO_SCHED_NONE);
   second->variant.instr[PCO_OP_PHASE_CTRL].control = pco_itrsmp_variant(b);
}

static void schedule_renamed_iterator(pco_igrp *target)
{
   pco_instr *iter = target->instrs[PCO_OP_PHASE_CTRL];
   const pco_shader *shader = target->parent_block->parent_func->parent_shader;
   if (pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183) ||
       pco_instr_get_persp(iter) != PCO_PERSP_ITER_MUL ||
       iter->src[0].val > PCO_DRC_1)
      return;

   bool found_drain = false, shared_request = false;
   for (pco_igrp *g = pco_prev_igrp(target); g; g = pco_prev_igrp(g)) {
      if (g->parent_block != target->parent_block || g->hdr.cc != PCO_CC_E1_ZX ||
          g->hdr.olchk)
         return;
      if (g->hdr.alutype == PCO_ALUTYPE_CONTROL) {
         pco_instr *ctrl = g->instrs[PCO_OP_PHASE_CTRL];
         /* A preceding synchronous texture request drains the same DRC.
          * Issue this independent result first, on its unused padding, and
          * keep the preceding request's wait ahead of every consumer. Both
          * operations read only coefficients and shared descriptors. */
         if (((!found_drain && !shared_request) || (found_drain && shared_request)) &&
             ctrl->op == PCO_OP_ITRSMP &&
             has_known_reuse_spans(ctrl) && pco_instr_has_default_exec(ctrl) &&
             pco_instr_get_sched(ctrl) == PCO_SCHED_WDF &&
             pco_refs_are_equal(ctrl->src[0], iter->src[0], true) &&
             (pco_instr_get_persp(ctrl) == PCO_PERSP_ITER_MUL ||
              pco_instr_get_persp(ctrl) == PCO_PERSP_MUL_STORED)) {
            pco_igrp *previous = pco_prev_igrp(g);
            pco_instr *drain = previous && previous->hdr.alutype == PCO_ALUTYPE_CONTROL ?
                               previous->instrs[PCO_OP_PHASE_CTRL] : NULL;
            if (drain && (drain->op == PCO_OP_DITRP || drain->op == PCO_OP_DITR) &&
                pco_instr_get_sched(drain) == PCO_SCHED_WDF &&
                pco_refs_are_equal(drain->src[0], iter->src[0], true)) {
               list_del(&target->link);
               list_add(&target->link, g->link.prev);
               pco_instr_set_sched(iter, PCO_SCHED_NONE);
               if (pco_instr_get_persp(ctrl) == PCO_PERSP_MUL_STORED &&
                   pco_refs_are_equal(ctrl->src[2], iter->src[2], true))
                  pco_instr_set_persp(iter, PCO_PERSP_MUL_STORED);
               target->variant.instr[PCO_OP_PHASE_CTRL].control = pco_itrsmp_variant(iter);
               fill_iterator_wait(target, g);
            }
            return;
         }
         if (ctrl->op != PCO_OP_WDF || !has_known_reuse_spans(ctrl))
            return;
         if (!pco_refs_are_equal(ctrl->src[0], iter->src[0], true))
            continue;
         if (found_drain) {
            list_del(&target->link);
            list_add(&target->link, &g->link);
            pco_instr_set_sched(iter, PCO_SCHED_NONE);
            target->variant.instr[PCO_OP_PHASE_CTRL].control = pco_itrsmp_variant(iter);
            return;
         }
         found_drain = true;
         continue;
      }

      if (g->hdr.end || g->hdr.atom || g->hdr.rpt != 1)
         return;
      for (unsigned w = 0; w < ARRAY_SIZE(g->dests.w); ++w)
         if (!pco_ref_is_null(g->dests.w[w]) && !pco_ref_is_temp(g->dests.w[w]))
            return;
      /* The prefix check admits only the immediate move in a bitwise group. */
      if (g->hdr.alutype == PCO_ALUTYPE_BITWISE && g->hdr.opcnt == PCO_OPCNT_P0 &&
          g->instrs[PCO_OP_PHASE_0] && g->instrs[PCO_OP_PHASE_0]->op == PCO_OP_BBYP0BM_IMM32)
         continue;
      if (g->hdr.alutype != PCO_ALUTYPE_MAIN)
         return;
      pco_instr *be = g->instrs[PCO_OP_PHASE_BACKEND];
      if (!be)
         continue;
      if (g->hdr.oporg != PCO_OPORG_BE || be->op != PCO_OP_SMP)
         return;
      pco_instr sample = *be;
      pco_ref src[] = { be->src[0], g->srcs.s[0], g->srcs.s[1], g->srcs.s[2],
                        g->srcs.s[3], be->src[5] };
      sample.src = src;
      sample.dest = &g->srcs.s[4];
      bool sample_3d_ok = sample.op == PCO_OP_SMP && has_known_reuse_spans(&sample) &&
         pco_instr_get_dim(&sample) == PCO_DIM_3D && pco_instr_get_fcnorm(&sample) &&
         !pco_instr_get_integer(&sample) && !pco_instr_get_nncoords(&sample) &&
         (pco_ref_get_imm(sample.src[5]) == 3 || pco_ref_get_imm(sample.src[5]) == 4) &&
         pco_instr_has_default_exec(&sample) && !pco_instr_get_atom(&sample) &&
         !pco_instr_get_olchk(&sample) && !pco_instr_get_end(&sample) &&
         pco_instr_get_schedswap(&sample) == PCO_SCHEDSWAP_NONE &&
         sample.src[0].val <= PCO_DRC_1 && !pco_ref_has_mods_set(sample.src[0]) &&
         output_sat_temp(sample.dest[0], pco_ref_get_imm(sample.src[5]));
      if (!free_counter_sample(&sample) && !sample_3d_ok)
         return;
      if (pco_refs_are_equal(be->src[0], iter->src[0], true)) {
         if (!found_drain || shared_request)
            return;
         shared_request = true;
      }
   }
}

static void rename_final_iterator_result(pco_block *block, unsigned *offset)
{
   pco_func *func = block->parent_func;
   unsigned first = func->temps;
   unsigned max_bucket = MAX2(ALIGN_POT(first, 4), 16u);
   if (first >= max_bucket || first >= 64 || func->num_params ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->parent_shader->data.common.spilled_temps)
      return;
   pco_foreach_igrp_in_block (flush, block) {
      pco_instr *alu = flush->instrs[PCO_OP_PHASE_0];
      unsigned id = alu ? alu->reuse_fence_id : 0;
      if (!id || alu->op != PCO_OP_IMADD32) {
         if (!iterator_prefix_group(flush, first))
            return;
         continue;
      }
      pco_igrp *yes = pco_next_igrp(flush), *no = pco_next_igrp(yes);
      pco_igrp *target = pco_next_igrp(no);
      if (!target || target->hdr.alutype != PCO_ALUTYPE_CONTROL ||
          yes->hdr.alutype != PCO_ALUTYPE_CONTROL || no->hdr.alutype != PCO_ALUTYPE_CONTROL ||
          yes->hdr.cc != PCO_CC_E1_Z1 || no->hdr.cc != PCO_CC_E1_Z0)
         return;
      pco_instr *br1 = yes->instrs[PCO_OP_PHASE_CTRL], *br2 = no->instrs[PCO_OP_PHASE_CTRL];
      pco_instr *iter = target->instrs[PCO_OP_PHASE_CTRL];
      if (br1->op != PCO_OP_BR_NEXT || br2->op != PCO_OP_BR_NEXT ||
          br1->reuse_fence_id != id || br2->reuse_fence_id != id || iter->reuse_fence_id != id ||
          iter->op != PCO_OP_ITRSMP || !pco_instr_has_default_exec(iter) ||
          !has_known_reuse_spans(iter) ||
          flush->hdr.alutype != PCO_ALUTYPE_MAIN || flush->hdr.oporg != PCO_OPORG_P0_P2 ||
          flush->hdr.end || flush->hdr.atom || flush->hdr.olchk || flush->hdr.rpt != 1 ||
          flush->hdr.cc != PCO_CC_E1_ZX || flush->hdr.w0p || flush->hdr.w1p ||
          !flush->instrs[PCO_OP_PHASE_2_TST] ||
          flush->instrs[PCO_OP_PHASE_2_TST]->op != PCO_OP_TST)
         return;
      pco_foreach_phase_in_igrp (flush, phase)
         if (phase != PCO_OP_PHASE_0 && phase != PCO_OP_PHASE_2_TST)
            return;

      pco_ref old = iter->dest[0];
      unsigned count = pco_ref_get_chans(old);
      if (!output_sat_temp(old, count) || old.val + count > first ||
          first + count > max_bucket ||
          !rename_iterator_suffix(target, old, first, false))
         return;
      rename_iterator_suffix(target, old, first, true);
      iter->dest[0].val = first;
      target->variant.instr[PCO_OP_PHASE_CTRL].control = pco_itrsmp_variant(iter);
      func->temps = func->parent_shader->data.common.temps = first + count;
      unsigned start_offset = pco_first_igrp(block)->enc.offset;
      pco_igrp *fence[] = { flush, yes, no };
      for (unsigned n = 0; n < ARRAY_SIZE(fence); ++n) {
         list_del(&fence[n]->link);
         ralloc_free(fence[n]);
      }
      schedule_renamed_iterator(target);
      unsigned index = 0;
      pco_foreach_igrp_in_block (g, block)
         g->index = index++;
      pco_first_igrp(block)->enc.offset = start_offset;
      recalculate_group_layout(block, offset);
      return;
   }
}

/* A completed entry iterator drains the request counter and records W.
 * Two subsequent texture instructions that only read this W and write
 * disjoint result registers can share the second instruction's drain. */
static void batch_entry_samples(pco_block *block, unsigned *offset)
{
   pco_igrp *entry = pco_first_igrp(block);
   if (!entry || pvr_get_packed_bvnc(block->parent_func->parent_shader->ctx->dev_info) !=
                     PVR_BVNC_PACK(36, 56, 104, 183) ||
       entry->hdr.alutype != PCO_ALUTYPE_CONTROL || entry->hdr.cc != PCO_CC_E1_ZX)
      return;
   pco_instr *d = entry->instrs[PCO_OP_PHASE_CTRL];
   if ((d->op != PCO_OP_DITRP && d->op != PCO_OP_DITR) ||
       !pco_instr_has_default_exec(d) || pco_instr_get_sched(d) != PCO_SCHED_WDF)
      return;
   /* Advance past any consecutive leading synchronous pixel interpolators. */
   pco_igrp *one = pco_next_igrp(entry);
   while (one && one->parent_block == block &&
          one->hdr.alutype == PCO_ALUTYPE_CONTROL && one->hdr.cc == PCO_CC_E1_ZX) {
      pco_instr *di = one->instrs[PCO_OP_PHASE_CTRL];
      if ((di->op != PCO_OP_DITRP && di->op != PCO_OP_DITR) ||
          !pco_instr_has_default_exec(di) || pco_instr_get_sched(di) != PCO_SCHED_WDF ||
          !pco_refs_are_equal(di->src[0], d->src[0], true))
         break;
      one = pco_next_igrp(one);
   }
   pco_igrp *two = (one && one->parent_block == block) ? pco_next_igrp(one) : NULL;
   if (!two || two->parent_block != block ||
       one->hdr.alutype != PCO_ALUTYPE_CONTROL || two->hdr.alutype != PCO_ALUTYPE_CONTROL ||
       one->hdr.cc != PCO_CC_E1_ZX || two->hdr.cc != PCO_CC_E1_ZX)
      return;
   pco_instr *a = one->instrs[PCO_OP_PHASE_CTRL];
   pco_instr *b = two->instrs[PCO_OP_PHASE_CTRL];
   if (a->op != PCO_OP_ITRSMP || b->op != PCO_OP_ITRSMP ||
       !pco_instr_has_default_exec(a) || !pco_instr_has_default_exec(b) ||
       pco_instr_get_sched(a) != PCO_SCHED_WDF || pco_instr_get_sched(b) != PCO_SCHED_WDF ||
       pco_instr_get_persp(a) != PCO_PERSP_MUL_STORED ||
       pco_instr_get_persp(b) != PCO_PERSP_MUL_STORED ||
       !has_known_reuse_spans(a) || !has_known_reuse_spans(b) ||
       !pco_refs_are_equal(a->src[0], b->src[0], true) || !pco_refs_are_equal(a->src[0], d->src[0], true) ||
       overlaps_temp(a->dest[0], b->dest[0]))
      return;
   pco_foreach_instr_src(src, b)
      if (overlaps_temp(*src, a->dest[0]))
         return;
   pco_instr_set_sched(a, PCO_SCHED_NONE);
   one->variant.instr[PCO_OP_PHASE_CTRL].control = pco_itrsmp_variant(a);
   recalculate_group_layout(block, offset);
}

/* Compact TEMP registers in a single-block fragment shader after grouping
 * when exact per-register live webs fit into a strictly smaller 4-register
 * USRM allocation bucket. Preserves contiguous vector/sample spans, async
 * DRC in-flight intervals, repeat hazards, and iterator pre-fence exclusions.
 */
enum {
   COMPACT_MAX_GROUPS = 1536,
   COMPACT_MAX_TEMPS = 64,
   COMPACT_MAX_WEBS = 4096,
   COMPACT_MAX_REFS = 12288,
};

struct compact_op_ref {
   pco_ref *ref;
   unsigned group;
   unsigned web;
   unsigned width;
   unsigned src_slot;
   bool is_write;
   bool pinned;
};

struct compact_web {
   unsigned start;
   unsigned prefence_start;
   unsigned end;
   unsigned async_end;
   unsigned orig_reg;
   unsigned uf_parent;
   unsigned cluster;
   unsigned delta;
   bool pinned;
   uint64_t forbidden;
};

struct compact_cluster {
   unsigned orig_base;
   unsigned span_len;
   unsigned min_start;
   unsigned max_end;
   unsigned first_web;
   unsigned num_webs;
   unsigned degree;
   bool pinned;
   uint64_t forbidden_bases;
   unsigned placed;
   bool is_placed;
};

static unsigned compact_uf_find(struct compact_web *webs, unsigned u)
{
   while (webs[u].uf_parent != u) {
      webs[u].uf_parent = webs[webs[u].uf_parent].uf_parent;
      u = webs[u].uf_parent;
   }
   return u;
}

static void compact_uf_union(struct compact_web *webs, unsigned a, unsigned b)
{
   a = compact_uf_find(webs, a);
   b = compact_uf_find(webs, b);
   if (a != b)
      webs[b].uf_parent = a;
}

struct compact_occ {
   uint64_t *start;
   uint64_t *rpt_start;
   uint64_t *halfopen;
   uint64_t *closed_end;
   uint64_t *closed_async;
   uint64_t *prefence;
};

static inline uint64_t compact_web_conflict_mask(const struct compact_web *u,
                                                 const bool *is_rpt,
                                                 const struct compact_occ *occ)
{
   uint64_t bad = occ->start[u->start] | occ->halfopen[u->start];
   if (is_rpt[u->start])
      bad |= occ->closed_end[u->start];
   for (unsigned g = u->start; g <= u->end; ++g)
      bad |= occ->rpt_start[g];
   for (unsigned g = u->start + 1; g < u->async_end; ++g)
      bad |= occ->start[g] | occ->halfopen[g];
   for (unsigned g = u->prefence_start; g < u->start; ++g)
      bad |= occ->closed_async[g];
   for (unsigned g = u->start; g <= u->async_end; ++g)
      bad |= occ->prefence[g];
   return bad;
}

static inline void compact_place_cluster_occ(const struct compact_cluster *c,
                                             unsigned base,
                                             const struct compact_web *webs,
                                             const unsigned *cluster_webs,
                                             const bool *is_rpt,
                                             struct compact_occ *occ)
{
   for (unsigned i = 0; i < c->num_webs; ++i) {
      const struct compact_web *w = &webs[cluster_webs[c->first_web + i]];
      uint64_t bit = BITFIELD64_BIT(base + w->delta);
      occ->start[w->start] |= bit;
      if (is_rpt[w->start])
         occ->rpt_start[w->start] |= bit;
      for (unsigned g = w->start; g < w->async_end; ++g)
         occ->halfopen[g] |= bit;
      for (unsigned g = w->start; g <= w->end; ++g)
         occ->closed_end[g] |= bit;
      for (unsigned g = w->start; g <= w->async_end; ++g)
         occ->closed_async[g] |= bit;
      for (unsigned g = w->prefence_start; g < w->start; ++g)
         occ->prefence[g] |= bit;
   }
}

static bool compact_cluster_skipped(unsigned cid, const int *skip_clusters,
                                    unsigned num_skip)
{
   for (unsigned i = 0; i < num_skip; ++i)
      if (skip_clusters[i] == (int)cid)
         return true;
   return false;
}

static bool compact_try_color(unsigned num_clusters,
                              struct compact_cluster *clusters,
                              const unsigned *order,
                              unsigned target,
                              const struct compact_web *webs,
                              const unsigned *cluster_webs,
                              const bool *is_rpt,
                              const int (*group_w_web)[2],
                              unsigned num_groups,
                              bool orig_bias,
                              bool high_first,
                              const int *skip_clusters,
                              unsigned num_skip,
                              struct compact_occ *occ)
{
   size_t occ_bytes = (size_t)(num_groups + 1) * sizeof(uint64_t);
   memset(occ->start, 0, occ_bytes);
   memset(occ->rpt_start, 0, occ_bytes);
   memset(occ->halfopen, 0, occ_bytes);
   memset(occ->closed_end, 0, occ_bytes);
   memset(occ->closed_async, 0, occ_bytes);
   memset(occ->prefence, 0, occ_bytes);

   for (unsigned i = 0; i < num_clusters; ++i)
      clusters[i].is_placed = false;

   /* Place pinned clusters first at their original base. */
   for (unsigned i = 0; i < num_clusters; ++i) {
      if (compact_cluster_skipped(i, skip_clusters, num_skip))
         continue;
      if (!clusters[i].pinned)
         continue;
      if (clusters[i].orig_base + clusters[i].span_len > target)
         return false;
      clusters[i].placed = clusters[i].orig_base;
      clusters[i].is_placed = true;
      compact_place_cluster_occ(&clusters[i], clusters[i].placed,
                                webs, cluster_webs, is_rpt, occ);
   }

   for (unsigned step = 0; step < num_clusters; ++step) {
      unsigned cid = order[step];
      if (compact_cluster_skipped(cid, skip_clusters, num_skip))
         continue;
      struct compact_cluster *c = &clusters[cid];
      if (c->is_placed)
         continue;
      if (c->span_len > target)
         return false;

      /* Check if this scalar cluster has a dual-writeback partner already placed. */
      int preferred_parity = -1;
      if (c->span_len == 1 && c->num_webs == 1) {
         unsigned w = cluster_webs[c->first_web];
         unsigned g = webs[w].start;
         if (g < num_groups) {
            int other = -1;
            if (group_w_web[g][0] == (int)w)
               other = group_w_web[g][1];
            else if (group_w_web[g][1] == (int)w)
               other = group_w_web[g][0];
            if (other >= 0) {
               unsigned oc = webs[other].cluster;
               if (clusters[oc].is_placed) {
                  unsigned oreg = clusters[oc].placed + webs[other].delta;
                  preferred_parity = (oreg & 1) ^ 1;
               }
            }
         }
      }

      uint64_t bad_bases = c->forbidden_bases;
      for (unsigned ia = 0; ia < c->num_webs; ++ia) {
         const struct compact_web *wa = &webs[cluster_webs[c->first_web + ia]];
         uint64_t web_bad = compact_web_conflict_mask(wa, is_rpt, occ);
         bad_bases |= web_bad >> wa->delta;
      }

      unsigned limit = target - c->span_len + 1;
      uint64_t valid_bases = (limit >= 64 ? ~UINT64_C(0) : BITFIELD64_MASK(limit)) & ~bad_bases;
      if (!valid_bases)
         return false;

      int best_base = -1;
      int best_score = INT_MIN;
      u_foreach_bit64 (base, valid_bases) {
         int score = 0;
         if (preferred_parity >= 0 && (int)(base & 1) == preferred_parity)
            score += 1000;
         if (orig_bias && base == c->orig_base)
            score += 100;
         score += high_first ? (int)base : -(int)base;
         if (score > best_score) {
            best_score = score;
            best_base = (int)base;
         }
      }
      c->placed = (unsigned)best_base;
      c->is_placed = true;
      compact_place_cluster_occ(c, c->placed, webs, cluster_webs, is_rpt, occ);
   }
   return true;
}

static bool compact_cluster_eligible_for_i0(unsigned cid,
                                            const struct compact_cluster *clusters,
                                            const struct compact_web *webs,
                                            const unsigned *cluster_webs,
                                            pco_igrp **groups,
                                            const bool *web_refs_i0_ok)
{
   const struct compact_cluster *c = &clusters[cid];
   if (c->pinned || c->span_len != 1 || c->num_webs != 1)
      return false;
   unsigned wid = cluster_webs[c->first_web];
   if (!web_refs_i0_ok[wid])
      return false;
   const struct compact_web *w = &webs[wid];
   if (w->prefence_start < w->start)
      return false;

   /* Keep i0 strictly within synchronous non-stalling main ALU groups. */
   for (unsigned gi = w->start; gi <= w->end; ++gi) {
      pco_igrp *g = groups[gi];
      if (g->hdr.alutype != PCO_ALUTYPE_MAIN || g->hdr.rpt != 1 ||
          g->hdr.atom || g->hdr.olchk || g->instrs[PCO_OP_PHASE_BACKEND])
         return false;
      if (gi == w->start) {
         for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d) {
            pco_ref dst = g->dests.w[d];
            if (!pco_ref_is_null(dst) && !pco_ref_is_temp(dst))
               return false;
         }
      }
   }
   return true;
}

static void compact_build_orders(unsigned num_clusters,
                                 const struct compact_cluster *clusters,
                                 unsigned *orders[4])
{
   for (unsigned strat = 0; strat < 4; ++strat) {
      unsigned *order = orders[strat];
      for (unsigned i = 0; i < num_clusters; ++i)
         order[i] = i;
      for (unsigned i = 1; i < num_clusters; ++i) {
         unsigned key = order[i];
         const struct compact_cluster *ck = &clusters[key];
         unsigned j = i;
         while (j > 0) {
            const struct compact_cluster *cp = &clusters[order[j - 1]];
            bool better = false;
            if (strat == 0) {
               /* Wide spans first, then earliest start. */
               if ((ck->span_len > 1) != (cp->span_len > 1))
                  better = ck->span_len > 1;
               else if (ck->span_len != cp->span_len)
                  better = ck->span_len > cp->span_len;
               else if (ck->min_start != cp->min_start)
                  better = ck->min_start < cp->min_start;
               else
                  better = ck->orig_base < cp->orig_base;
            } else if (strat == 1) {
               /* Wide spans first, then highest overlap degree. */
               if ((ck->span_len > 1) != (cp->span_len > 1))
                  better = ck->span_len > 1;
               else if (ck->span_len != cp->span_len)
                  better = ck->span_len > cp->span_len;
               else if (ck->degree != cp->degree)
                  better = ck->degree > cp->degree;
               else
                  better = ck->min_start < cp->min_start;
            } else if (strat == 2) {
               /* Pure linear-scan start order. */
               if (ck->min_start != cp->min_start)
                  better = ck->min_start < cp->min_start;
               else if (ck->span_len != cp->span_len)
                  better = ck->span_len > cp->span_len;
               else
                  better = ck->orig_base < cp->orig_base;
            } else {
               /* Longest live span first (avoids late wide spans trapping peak scalars). */
               unsigned lk = ck->max_end - ck->min_start;
               unsigned lp = cp->max_end - cp->min_start;
               if (lk != lp)
                  better = lk > lp;
               else if (ck->span_len != cp->span_len)
                  better = ck->span_len > cp->span_len;
               else if (ck->min_start != cp->min_start)
                  better = ck->min_start < cp->min_start;
               else
                  better = ck->orig_base < cp->orig_base;
            }
            if (!better)
               break;
            order[j] = order[j - 1];
            --j;
         }
         order[j] = key;
      }
   }
}

static bool compact_run_strategies(unsigned num_clusters,
                                   struct compact_cluster *clusters,
                                   unsigned *const orders[4],
                                   unsigned target,
                                   const struct compact_web *webs,
                                   const unsigned *cluster_webs,
                                   const bool *is_rpt,
                                   const int (*group_w_web)[2],
                                   unsigned num_groups,
                                   const int *skip_clusters,
                                   unsigned num_skip,
                                   struct compact_occ *occ)
{
   static const unsigned order_idx[5] = { 0, 1, 2, 3, 0 };
   for (unsigned strat = 0; strat < 5; ++strat) {
      bool orig_bias = strat < 3;
      bool high_first = strat == 4;
      if (compact_try_color(num_clusters, clusters, orders[order_idx[strat]], target,
                            webs, cluster_webs, is_rpt,
                            group_w_web, num_groups,
                            orig_bias, high_first, skip_clusters, num_skip, occ))
         return true;
   }
   return false;
}

static bool match_inplace_const_select(const pco_igrp *g, unsigned temps,
                                       enum pco_pck_fmt *out_pck_fmt,
                                       enum pco_tst_op_main *out_tst_op,
                                       enum pco_tst_type_main *out_tst_type,
                                       pco_ref *out_lhs, pco_ref *out_rhs,
                                       pco_ref *out_dest)
{
   if (!g || g->hdr.alutype != PCO_ALUTYPE_MAIN ||
       g->hdr.oporg != PCO_OPORG_P0_P1_P2 || g->hdr.cc != PCO_CC_E1_ZX ||
       g->hdr.rpt != 1 || g->hdr.atom || g->hdr.end || g->hdr.olchk ||
       !g->hdr.w0p || g->hdr.w1p)
      return false;

   const pco_instr *p0 = g->instrs[PCO_OP_PHASE_0];
   const pco_instr *p1 = g->instrs[PCO_OP_PHASE_1];
   const pco_instr *pck = g->instrs[PCO_OP_PHASE_2_PCK];
   const pco_instr *tst = g->instrs[PCO_OP_PHASE_2_TST];
   const pco_instr *mov = g->instrs[PCO_OP_PHASE_2_MOV];
   if (!p0 || !p1 || !pck || !tst || !mov ||
       p0->op != PCO_OP_MBYP || p1->op != PCO_OP_MBYP ||
       pck->op != PCO_OP_PCK || tst->op != PCO_OP_TST ||
       !movc_writes_full_word(mov) || !pco_ref_is_null(tst->dest[1]) ||
       !group_io_is(p0->dest[0], PCO_IO_FT0) || !group_io_is(p0->src[0], PCO_IO_S0) ||
       pco_ref_has_mods_set(p0->src[0]) ||
       !group_io_is(p1->dest[0], PCO_IO_FT1) || !group_io_is(p1->src[0], PCO_IO_S3) ||
       pco_ref_has_mods_set(p1->src[0]) ||
       !group_io_is(tst->src[0], PCO_IO_IS1) || !group_io_is(tst->src[1], PCO_IO_IS2) ||
       !group_io_is(g->iss.is[1], PCO_IO_FT0) || !group_io_is(g->iss.is[2], PCO_IO_FT1) ||
       !group_io_is(g->iss.is[0], PCO_IO_S1) || !group_io_is(g->iss.is[4], PCO_IO_FTE) ||
       !group_io_is(mov->dest[0], PCO_IO_W0) || !group_io_is(mov->src[1], PCO_IO_FT2) ||
       !group_io_is(mov->src[2], PCO_IO_IS4))
      return false;

   enum pco_pck_fmt pck_fmt = pco_instr_get_pck_fmt(pck);
   if (pck_fmt != PCO_PCK_FMT_ZERO && pck_fmt != PCO_PCK_FMT_ONE)
      return false;

   pco_ref dest = g->dests.w[0];
   if (!output_sat_temp(dest, 1) || dest.val >= temps ||
       !pco_refs_are_equal(g->srcs.s[1], dest, true) ||
       overlaps_temp(g->srcs.s[0], dest) || overlaps_temp(g->srcs.s[3], dest) ||
       pco_ref_is_idx_reg(g->srcs.s[0]) || pco_ref_is_idx_reg(g->srcs.s[3]))
      return false;

   *out_pck_fmt = pck_fmt;
   *out_tst_op = pco_instr_get_tst_op_main(tst);
   *out_tst_type = pco_instr_get_tst_type_main(tst);
   *out_lhs = g->srcs.s[0];
   *out_rhs = g->srcs.s[3];
   *out_dest = dest;
   return true;
}

static bool p0_dead_after_group(pco_igrp *start)
{
   pco_block *block = start->parent_block;
   for (pco_igrp *g = pco_next_igrp(start); g && g->parent_block == block;
        g = pco_next_igrp(g)) {
      if (g->hdr.alutype == PCO_ALUTYPE_CONTROL) {
         const pco_instr *ctrl = g->instrs[PCO_OP_PHASE_CTRL];
         if (!ctrl)
            return false;
         if (pco_op_info[ctrl->op].has_target_cf_node ||
             (pco_instr_has_exec_cnd(ctrl) &&
              pco_instr_get_exec_cnd(ctrl) != PCO_EXEC_CND_E1_ZX))
            return false;
         pco_foreach_instr_src (s, ctrl)
            if (pco_ref_is_pred(*s))
               return false;
         continue;
      }
      if (g->hdr.cc != PCO_CC_E1_ZX)
         return false;
      bool overwrites_p0 = false;
      pco_foreach_phase_in_igrp (g, phase) {
         const pco_instr *op = g->instrs[phase];
         if (op->op == PCO_OP_FLUSH_P0)
            return false;
         pco_foreach_instr_src (s, op)
            if (pco_ref_is_pred(*s))
               return false;
         if (op->op == PCO_OP_TST && op->num_dests >= 2 &&
             pco_ref_is_pred(op->dest[1]) && op->dest[1].val == PCO_PRED_P0)
            overwrites_p0 = true;
      }
      if (overwrites_p0)
         return true;
   }
   return true;
}

/* Collapse adjacent identical in-place constant selects (such as repeated
 * `rX = (rY < 0) ? 0.0 : rX` groups) by emitting p0 from the first test
 * and folding subsequent targets into paired predicated `if(p0) mbyp`.
 */
static bool merge_repeated_zero_selects(pco_block *block, unsigned *offset_bytes)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !list_is_singular(&shader->funcs) || !list_is_singular(&func->body) ||
       !func->temps || func->temps > COMPACT_MAX_TEMPS)
      return false;

   bool progress = false;
   pco_igrp *g = pco_first_igrp(block);
   while (g && g->parent_block == block) {
      enum pco_pck_fmt fmt0;
      enum pco_tst_op_main op0;
      enum pco_tst_type_main type0;
      pco_ref lhs0, rhs0, dst0;
      if (!match_inplace_const_select(g, func->temps, &fmt0, &op0, &type0,
                                      &lhs0, &rhs0, &dst0)) {
         g = pco_next_igrp(g);
         continue;
      }

      pco_igrp *run[8];
      pco_ref dests[8];
      run[0] = g;
      dests[0] = dst0;
      unsigned n = 1;
      for (pco_igrp *cur = pco_next_igrp(g);
           cur && cur->parent_block == block && n < ARRAY_SIZE(run);
           cur = pco_next_igrp(cur)) {
         enum pco_pck_fmt fmt;
         enum pco_tst_op_main op;
         enum pco_tst_type_main type;
         pco_ref lhs, rhs, dst;
         if (!match_inplace_const_select(cur, func->temps, &fmt, &op, &type,
                                         &lhs, &rhs, &dst) ||
             fmt != fmt0 || op != op0 || type != type0 ||
             !pco_refs_are_equal(lhs, lhs0, true) ||
             !pco_refs_are_equal(rhs, rhs0, true))
            break;
         bool dup = false;
         for (unsigned j = 0; j < n; ++j)
            dup |= overlaps_temp(dests[j], dst);
         if (dup)
            break;
         run[n] = cur;
         dests[n] = dst;
         ++n;
      }

      pco_igrp *resume = pco_next_igrp(run[n - 1]);
      if (n < 2 || !p0_dead_after_group(run[n - 1])) {
         g = resume;
         continue;
      }

      pco_instr *test = run[0]->instrs[PCO_OP_PHASE_2_TST];
      test->dest[1] = pco_p0;
      run[0]->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);

      pco_ref val_const = fmt0 == PCO_PCK_FMT_ZERO ? pco_zero : pco_fone;
      for (unsigned k = 1; k < n; k += 2) {
         pco_instr *copy_op = pco_mbyp_(func, dests[k], val_const);
         list_inithead(&copy_op->link);
         pco_igrp *ng = pco_igrp_create(func);
         pco_map_igrp(ng, copy_op);
         ng->hdr.cc = PCO_CC_E1_Z1;
         if (k + 1 < n) {
            ng->dests.w[1] = dests[k + 1];
            ng->hdr.w1p = true;
            ng->iss.is[5] = pco_ref_io(PCO_IO_FT0);
         }
         ng->variant.hdr = pco_igrp_hdr_variant(ng);
         ng->variant.lower_src = pco_igrp_src_variant(ng, false);
         ng->variant.upper_src = pco_igrp_src_variant(ng, true);
         ng->variant.iss = pco_igrp_iss_variant(ng);
         ng->variant.dest = pco_igrp_dest_variant(ng);
         ng->parent_block = block;
         list_addtail(&ng->link, &run[k]->link);

         list_del(&run[k]->link);
         ralloc_free(run[k]);
         if (k + 1 < n) {
            list_del(&run[k + 1]->link);
            ralloc_free(run[k + 1]);
         }
      }
      progress = true;
      g = resume;
   }

   if (progress)
      recalculate_group_layout(block, offset_bytes);
   return progress;
}

static bool compact_temps(pco_block *block, unsigned *offset_bytes)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   unsigned old_temps = func->temps;
   if (old_temps <= 4 || old_temps > COMPACT_MAX_TEMPS ||
       old_temps != shader->data.common.temps ||
       func->num_params || func->type != PCO_FUNC_TYPE_ENTRYPOINT ||
       shader->data.common.spilled_temps)
      return false;

   bool has_tex = false;
   uint8_t used_intern_mask = 0;
   unsigned num_groups = 0;
   unsigned num_smps = 0;
   unsigned num_itrsmp = 0;
   unsigned drc_smps[2] = {0, 0};
   unsigned max_concurrent_smps = 0;
   pco_foreach_igrp_in_block (g, block) {
      if (g->hdr.alutype == PCO_ALUTYPE_CONTROL &&
          g->instrs[PCO_OP_PHASE_CTRL]) {
         pco_instr *ctrl = g->instrs[PCO_OP_PHASE_CTRL];
         if (ctrl->op == PCO_OP_ITRSMP) {
            has_tex = true;
            ++num_itrsmp;
         }
         if ((ctrl->op == PCO_OP_WDF ||
              ((ctrl->op == PCO_OP_ITRSMP || ctrl->op == PCO_OP_DITR ||
                ctrl->op == PCO_OP_DITRP) &&
               pco_instr_has_sched(ctrl) &&
               pco_instr_get_sched(ctrl) == PCO_SCHED_WDF)) &&
             pco_ref_is_drc(ctrl->src[0]) && ctrl->src[0].val < 2) {
            drc_smps[ctrl->src[0].val] = 0;
         }
      } else if (g->hdr.alutype == PCO_ALUTYPE_MAIN &&
                 g->instrs[PCO_OP_PHASE_BACKEND]) {
         pco_instr *be = g->instrs[PCO_OP_PHASE_BACKEND];
         if (be->op != PCO_OP_UVSW_WRITE &&
             be->op != PCO_OP_UVSW_EMIT_ENDTASK &&
             be->op != PCO_OP_UVSW_WRITE_EMIT_ENDTASK) {
            has_tex = true;
            ++num_smps;
            if (be->op == PCO_OP_SMP && pco_ref_is_drc(be->src[0]) &&
                be->src[0].val < 2) {
               ++drc_smps[be->src[0].val];
               max_concurrent_smps = MAX2(max_concurrent_smps,
                                          drc_smps[0] + drc_smps[1]);
            } else {
               max_concurrent_smps = MAX2(max_concurrent_smps, 2u);
            }
         }
      }
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
         pco_ref r = g->srcs.s[s];
         if (pco_ref_is_idx_reg(r)) {
            used_intern_mask = 0xff;
         } else if (pco_ref_is_reg(r) && pco_map_reg_bank(r) == PCO_REGBANK_SPECIAL) {
            unsigned idx = pco_map_reg_index(r);
            unsigned ch = pco_ref_get_chans(r);
            for (unsigned c = 0; c < ch; ++c)
               if (idx + c >= PCO_SR_INTL0 && idx + c <= PCO_SR_INTL7)
                  used_intern_mask |= (uint8_t)BITFIELD_BIT(idx + c - PCO_SR_INTL0);
         }
      }
      for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d) {
         pco_ref r = g->dests.w[d];
         if (pco_ref_is_idx_reg(r)) {
            used_intern_mask = 0xff;
         } else if (pco_ref_is_reg(r) && pco_map_reg_bank(r) == PCO_REGBANK_SPECIAL) {
            unsigned idx = pco_map_reg_index(r);
            unsigned ch = pco_ref_get_chans(r);
            for (unsigned c = 0; c < ch; ++c)
               if (idx + c >= PCO_SR_INTL0 && idx + c <= PCO_SR_INTL7)
                  used_intern_mask |= (uint8_t)BITFIELD_BIT(idx + c - PCO_SR_INTL0);
         }
      }
      ++num_groups;
   }
   /* Avoid compacting TPU-bound concurrent multi-SMP shaders where higher USC
    * occupancy thrashes BXM-4-64 TPU L1 caches; count ITRSMP alongside SMP in
    * multi-texture shaders when evaluating the ALU-to-texture ratio. */
   unsigned num_tex = num_smps + num_itrsmp;
   bool alu_heavy_smp = num_smps && num_groups >= 20 * num_tex &&
      (old_temps >= 24 || (max_concurrent_smps <= 1 && old_temps >= 20));
   bool allow_smp = !num_smps || alu_heavy_smp ||
      (max_concurrent_smps <= 1 &&
       (old_temps % ROGUE_USRM_GRANULARITY_IN_REGISTERS) != 0 &&
       old_temps >= 13 && num_groups >= 10 * num_tex);
   bool allow_aligned_tex = !has_tex || (num_smps == 0 && num_itrsmp <= 1) || alu_heavy_smp;
   if (!num_groups || num_groups > COMPACT_MAX_GROUPS || !allow_smp ||
       (!(old_temps % ROGUE_USRM_GRANULARITY_IN_REGISTERS) && !allow_aligned_tex))
      return false;

   unsigned target = (old_temps - 1) & ~(ROGUE_USRM_GRANULARITY_IN_REGISTERS - 1);

   void *mem = ralloc_context(NULL);
   if (!mem)
      return false;

   bool progress = false;
   pco_igrp **groups = ralloc_array(mem, pco_igrp *, num_groups);
   uint64_t *read_mask = rzalloc_array(mem, uint64_t, num_groups);
   uint64_t *write_mask = rzalloc_array(mem, uint64_t, num_groups);
   uint64_t *live_in = rzalloc_array(mem, uint64_t, num_groups);
   bool *pred = rzalloc_array(mem, bool, num_groups);
   bool *is_fence = rzalloc_array(mem, bool, num_groups);
   bool *is_rpt = rzalloc_array(mem, bool, num_groups + 1);
   int *async_drc = ralloc_array(mem, int, num_groups);
   int *async_drain = ralloc_array(mem, int, num_groups);
   int *prefence_lo = ralloc_array(mem, int, num_groups);
   int *prefence_hi = ralloc_array(mem, int, num_groups);
   int (*group_w_web)[2] =
      ralloc_array_size(mem, sizeof(*group_w_web), num_groups);
   struct compact_op_ref *op_refs =
      ralloc_array(mem, struct compact_op_ref, COMPACT_MAX_REFS);
   unsigned *grp_ref_start = rzalloc_array(mem, unsigned, num_groups + 1);
   struct compact_web *webs =
      rzalloc_array(mem, struct compact_web, COMPACT_MAX_WEBS);
   if (!groups || !read_mask || !write_mask || !live_in || !pred ||
       !is_fence || !is_rpt || !async_drc || !async_drain ||
       !prefence_lo || !prefence_hi || !group_w_web || !op_refs ||
       !grp_ref_start || !webs)
      goto out;

   unsigned num_refs = 0;
   unsigned gi = 0;
   pco_foreach_igrp_in_block (g, block) {
      groups[gi] = g;
      async_drc[gi] = -1;
      async_drain[gi] = -1;
      prefence_lo[gi] = 1;
      prefence_hi[gi] = 0;
      group_w_web[gi][0] = group_w_web[gi][1] = -1;
      grp_ref_start[gi] = num_refs;

      if (g->hdr.alutype == PCO_ALUTYPE_CONTROL) {
         pco_instr *ctrl = g->instrs[PCO_OP_PHASE_CTRL];
         if (!ctrl)
            goto out;
         if (ctrl->op == PCO_OP_BR_NEXT) {
            is_fence[gi] = true;
         } else if (ctrl->op == PCO_OP_WDF) {
            if (!pco_instr_has_default_exec(ctrl) ||
                !pco_ref_is_drc(ctrl->src[0]) || ctrl->src[0].val >= 2)
               goto out;
            int drc = (int)ctrl->src[0].val;
            for (unsigned k = 0; k < gi; ++k) {
               if (async_drc[k] == drc && async_drain[k] < 0)
                  async_drain[k] = (int)gi;
            }
         } else if (ctrl->op == PCO_OP_DITR || ctrl->op == PCO_OP_DITRP ||
                    ctrl->op == PCO_OP_ITRSMP) {
            if (!pco_instr_has_default_exec(ctrl) ||
                (pco_instr_has_f16(ctrl) && pco_instr_get_f16(ctrl)) ||
                !pco_instr_has_sched(ctrl) ||
                !pco_ref_is_drc(ctrl->src[0]) || ctrl->src[0].val >= 2)
               goto out;
            unsigned width = 0;
            if (ctrl->op == PCO_OP_ITRSMP) {
               enum pco_sched sched = pco_instr_get_sched(ctrl);
               if (ctrl->num_dests != 1 || ctrl->num_srcs != 6 ||
                   !pco_ref_is_temp(ctrl->dest[0]) ||
                   !pco_ref_is_imm(ctrl->src[5]) ||
                   pco_ref_get_chans(ctrl->dest[0]) != pco_ref_get_imm(ctrl->src[5]) ||
                   (sched != PCO_SCHED_WDF && sched != PCO_SCHED_NONE))
                  goto out;
               for (unsigned s = 1; s < 5; ++s) {
                  pco_ref src = ctrl->src[s];
                  if (!pco_ref_is_reg(src) || pco_ref_has_mods_set(src) ||
                      pco_ref_get_reg_class(src) !=
                         (s < 3 ? PCO_REG_CLASS_COEFF : PCO_REG_CLASS_SHARED))
                     goto out;
               }
               width = pco_ref_get_chans(ctrl->dest[0]);
            } else {
               unsigned cidx = ctrl->op == PCO_OP_DITR ? 2 : 3;
               if (!pco_ref_is_imm(ctrl->src[cidx]))
                  goto out;
               width = pco_ref_get_imm(ctrl->src[cidx]);
            }
            if (!width || !output_sat_temp(ctrl->dest[0], width) ||
                ctrl->dest[0].val + width > old_temps)
               goto out;
            if (num_refs >= COMPACT_MAX_REFS)
               goto out;
            op_refs[num_refs++] = (struct compact_op_ref){
               .ref = &ctrl->dest[0],
               .group = gi,
               .width = width,
               .src_slot = UINT_MAX,
               .is_write = true,
               .pinned = false,
            };
            write_mask[gi] |= BITFIELD64_RANGE(ctrl->dest[0].val, width);
            int drc = (int)ctrl->src[0].val;
            if (pco_instr_get_sched(ctrl) == PCO_SCHED_WDF) {
               for (unsigned k = 0; k < gi; ++k) {
                  if (async_drc[k] == drc && async_drain[k] < 0)
                     async_drain[k] = (int)gi;
               }
            } else {
               async_drc[gi] = drc;
            }
            if (gi > 0) {
               int lo = (int)gi;
               for (int k = (int)gi - 1; k >= 0; --k) {
                  if (is_fence[k])
                     break;
                  lo = k;
               }
               if (lo < (int)gi) {
                  prefence_lo[gi] = lo;
                  prefence_hi[gi] = (int)gi - 1;
               }
            }
         } else {
            goto out;
         }
      } else if (g->hdr.alutype == PCO_ALUTYPE_BITWISE) {
         pco_instr *op = g->instrs[PCO_OP_PHASE_0];
         if (g->hdr.opcnt != PCO_OPCNT_P0 || g->hdr.rpt != 1 || g->hdr.atom ||
             g->hdr.cc != PCO_CC_E1_ZX || !op || op->op != PCO_OP_BBYP0BM_IMM32 ||
             !pco_ref_is_null(g->dests.w[1]))
            goto out;
         for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
            if (pco_ref_is_temp(g->srcs.s[s]) || pco_ref_is_idx_reg(g->srcs.s[s]))
               goto out;
         pco_ref dst = g->dests.w[0];
         if (pco_ref_is_idx_reg(dst))
            goto out;
         if (pco_ref_is_temp(dst)) {
            if (!output_sat_temp(dst, 1) || dst.val >= old_temps ||
                num_refs >= COMPACT_MAX_REFS)
               goto out;
            op_refs[num_refs++] = (struct compact_op_ref){
               .ref = &g->dests.w[0],
               .group = gi,
               .width = 1,
               .src_slot = UINT_MAX,
               .is_write = true,
            };
            write_mask[gi] |= BITFIELD64_BIT(dst.val);
         }
      } else if (g->hdr.alutype == PCO_ALUTYPE_MAIN) {
         if (g->hdr.atom ||
             (g->hdr.cc != PCO_CC_E1_ZX && g->hdr.cc != PCO_CC_E1_Z1 &&
              g->hdr.cc != PCO_CC_E1_Z0))
            goto out;
         pred[gi] = g->hdr.cc != PCO_CC_E1_ZX;
         pco_instr *be = g->instrs[PCO_OP_PHASE_BACKEND];
         if (be && be->op == PCO_OP_SMP) {
            if (g->hdr.oporg != PCO_OPORG_BE ||
                g->hdr.rpt != 1 || pred[gi] || g->hdr.olchk || g->hdr.end ||
                !pco_instr_has_default_exec(be) ||
                !pco_ref_is_drc(be->src[0]) || be->src[0].val >= 2 ||
                !pco_ref_is_imm(be->src[5]) ||
                !pco_ref_is_null(g->dests.w[0]) || !pco_ref_is_null(g->dests.w[1]) ||
                !pco_ref_is_null(g->srcs.s[5]))
               goto out;
            pco_foreach_phase_in_igrp (g, phase) {
               if (phase != PCO_OP_PHASE_BACKEND)
                  goto out;
            }
            pco_foreach_instr_src (src, be)
               if (pco_ref_is_temp(*src) || pco_ref_is_idx_reg(*src))
                  goto out;
            pco_foreach_instr_dest (dst, be)
               if (pco_ref_is_temp(*dst) || pco_ref_is_idx_reg(*dst))
                  goto out;

            for (unsigned s = 0; s < 4; ++s) {
               pco_ref ref = g->srcs.s[s];
               if (pco_ref_is_idx_reg(ref))
                  goto out;
               if (!pco_ref_is_temp(ref))
                  continue;
               unsigned w = pco_ref_get_chans(ref);
               if (pco_ref_get_bits(ref) != 32 || !w || ref.val + w > old_temps ||
                   pco_ref_has_mods_set(ref) || num_refs >= COMPACT_MAX_REFS)
                  goto out;
               op_refs[num_refs++] = (struct compact_op_ref){
                  .ref = &g->srcs.s[s],
                  .group = gi,
                  .width = w,
                  .src_slot = s,
                  .is_write = false,
               };
               read_mask[gi] |= BITFIELD64_RANGE(ref.val, w);
            }

            pco_ref dst = g->srcs.s[4];
            unsigned dw = pco_ref_get_imm(be->src[5]);
            if (!dw || !output_sat_temp(dst, dw) || dst.val + dw > old_temps ||
                num_refs >= COMPACT_MAX_REFS)
               goto out;
            op_refs[num_refs++] = (struct compact_op_ref){
               .ref = &g->srcs.s[4],
               .group = gi,
               .width = dw,
               .src_slot = 4,
               .is_write = true,
            };
            write_mask[gi] |= BITFIELD64_RANGE(dst.val, dw);
            async_drc[gi] = (int)be->src[0].val;
         } else {
            bool has_rpt_op = false;
            pco_foreach_phase_in_igrp (g, phase) {
               pco_instr *op = g->instrs[phase];
               pco_foreach_instr_src (src, op)
                  if (pco_ref_is_temp(*src) || pco_ref_is_idx_reg(*src))
                     goto out;
               pco_foreach_instr_dest (dst, op)
                  if (pco_ref_is_temp(*dst) || pco_ref_is_idx_reg(*dst))
                     goto out;
               switch (op->op) {
               case PCO_OP_FADD: case PCO_OP_FMUL: case PCO_OP_FMAD:
               case PCO_OP_MBYP: case PCO_OP_FRCP: case PCO_OP_FRSQ:
               case PCO_OP_FLOG: case PCO_OP_FEXP: case PCO_OP_MIN:
               case PCO_OP_MAX: case PCO_OP_TST: case PCO_OP_MOVC:
               case PCO_OP_IMADD32: case PCO_OP_IMADD64:
               case PCO_OP_FRED: case PCO_OP_FSINC: case PCO_OP_MOVWM:
               case PCO_OP_F16SOP_RGBA: case PCO_OP_F16SOP_RGBA_VAR_ALPHA:
               case PCO_OP_UVSW_EMIT_ENDTASK:
               case PCO_OP_UVSW_WRITE_EMIT_ENDTASK:
                  if (g->hdr.rpt != 1)
                     goto out;
                  break;
               case PCO_OP_UVSW_WRITE:
                  if (g->hdr.rpt > 1 && g->hdr.oporg != PCO_OPORG_BE)
                     goto out;
                  has_rpt_op = true;
                  break;
               case PCO_OP_PCK:
               case PCO_OP_UNPCK:
                  has_rpt_op = true;
                  break;
               default:
                  goto out;
               }
            }
            if (g->hdr.rpt > 1) {
               if (!has_rpt_op || pred[gi])
                  goto out;
               is_rpt[gi] = true;
            }
            for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
               pco_ref ref = g->srcs.s[s];
               if (pco_ref_is_idx_reg(ref))
                  goto out;
               if (!pco_ref_is_temp(ref))
                  continue;
               unsigned w = pco_ref_get_chans(ref);
               if (pco_ref_get_bits(ref) != 32 || !w || ref.val + w > old_temps ||
                   (g->hdr.rpt > 1 && w != g->hdr.rpt &&
                    !(g->instrs[PCO_OP_PHASE_0] &&
                      g->instrs[PCO_OP_PHASE_0]->op == PCO_OP_UNPCK && w == 1)) ||
                   num_refs >= COMPACT_MAX_REFS)
                  goto out;
               op_refs[num_refs++] = (struct compact_op_ref){
                  .ref = &g->srcs.s[s],
                  .group = gi,
                  .width = w,
                  .src_slot = s,
                  .is_write = false,
               };
               read_mask[gi] |= BITFIELD64_RANGE(ref.val, w);
            }
            for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d) {
               pco_ref ref = g->dests.w[d];
               if (pco_ref_is_idx_reg(ref))
                  goto out;
               if (!pco_ref_is_temp(ref))
                  continue;
               unsigned w = pco_ref_get_chans(ref);
               if (pco_ref_get_bits(ref) != 32 || !w || ref.val + w > old_temps ||
                   (g->hdr.rpt > 1 && w != g->hdr.rpt) ||
                   num_refs >= COMPACT_MAX_REFS)
                  goto out;
               op_refs[num_refs++] = (struct compact_op_ref){
                  .ref = &g->dests.w[d],
                  .group = gi,
                  .width = w,
                  .src_slot = UINT_MAX,
                  .is_write = true,
               };
               write_mask[gi] |= BITFIELD64_RANGE(ref.val, w);
            }
         }
      } else {
         goto out;
      }
      ++gi;
   }
   grp_ref_start[num_groups] = num_refs;

   for (unsigned i = 0; i < num_groups; ++i)
      if (async_drc[i] >= 0 && async_drain[i] < 0)
         goto out;

   /* Backward liveness to handle predicated writes safely. */
   uint64_t live = 0;
   for (unsigned i = num_groups; i-- > 0;) {
      if (!pred[i])
         live &= ~write_mask[i];
      live |= read_mask[i];
      live_in[i] = live;
   }
   if (live != 0)
      goto out;

   /* Forward web construction and span union-find. */
   int cur_web[COMPACT_MAX_TEMPS];
   for (unsigned r = 0; r < COMPACT_MAX_TEMPS; ++r)
      cur_web[r] = -1;
   unsigned num_webs = 0;

   for (unsigned i = 0; i < num_groups; ++i) {
      /* Process reads first. */
      for (unsigned ri = grp_ref_start[i]; ri < grp_ref_start[i + 1]; ++ri) {
         struct compact_op_ref *op = &op_refs[ri];
         if (op->is_write)
            continue;
         unsigned base = op->ref->val;
         /* When WDF immediately follows SMP (no intervening instructions), the
          * SMP reads its coordinate span before writing its own destination, so
          * dead coordinates need not be held live past issue.
          */
         unsigned r_end = (async_drain[i] >= 0 && async_drain[i] > (int)i + 1) ?
            (unsigned)async_drain[i] : i;
         for (unsigned k = 0; k < op->width; ++k) {
            int wb = cur_web[base + k];
            if (wb < 0)
               goto out;
            webs[wb].end = MAX2(webs[wb].end, r_end);
            webs[wb].async_end = MAX2(webs[wb].async_end, r_end);
         }
         op->web = (unsigned)cur_web[base];
         for (unsigned k = 1; k < op->width; ++k)
            compact_uf_union(webs, cur_web[base], cur_web[base + k]);
      }

      /* Process writes next. */
      unsigned wslot = 0;
      for (unsigned ri = grp_ref_start[i]; ri < grp_ref_start[i + 1]; ++ri) {
         struct compact_op_ref *op = &op_refs[ri];
         if (!op->is_write)
            continue;
         unsigned base = op->ref->val;
         unsigned pf_start = prefence_lo[i] <= prefence_hi[i] ? (unsigned)prefence_lo[i] : i;
         for (unsigned k = 0; k < op->width; ++k) {
            unsigned reg = base + k;
            bool reuse = pred[i] && (live_in[i] & BITFIELD64_BIT(reg)) &&
                         cur_web[reg] >= 0;
            int wb;
            if (reuse) {
               wb = cur_web[reg];
               webs[wb].end = MAX2(webs[wb].end, i + 1);
               webs[wb].async_end = MAX2(webs[wb].async_end, i + 1);
               webs[wb].prefence_start = MIN2(webs[wb].prefence_start, pf_start);
               if (op->pinned)
                  webs[wb].pinned = true;
            } else {
               if (num_webs >= COMPACT_MAX_WEBS)
                  goto out;
               wb = (int)num_webs++;
               unsigned drain = async_drain[i] >= 0 ? (unsigned)async_drain[i] : i;
               webs[wb] = (struct compact_web){
                  .start = i,
                  .prefence_start = pf_start,
                  .end = drain,
                  .async_end = drain,
                  .orig_reg = reg,
                  .uf_parent = (unsigned)wb,
                  .pinned = op->pinned,
               };
               cur_web[reg] = wb;
            }
         }
         op->web = (unsigned)cur_web[base];
         for (unsigned k = 1; k < op->width; ++k)
            compact_uf_union(webs, cur_web[base], cur_web[base + k]);
         if (op->width == 1 && !op->pinned && op->src_slot == UINT_MAX && wslot < 2)
            group_w_web[i][wslot++] = cur_web[base];
      }
   }

   if (!num_webs)
      goto out;

   /* Build span clusters from Union-Find components. */
   int *root_to_cluster = ralloc_array(mem, int, num_webs);
   struct compact_cluster *clusters =
      rzalloc_array(mem, struct compact_cluster, num_webs);
   unsigned *cluster_webs = ralloc_array(mem, unsigned, num_webs);
   if (!root_to_cluster || !clusters || !cluster_webs)
      goto out;
   for (unsigned w = 0; w < num_webs; ++w)
      root_to_cluster[w] = -1;

   unsigned num_clusters = 0;
   for (unsigned w = 0; w < num_webs; ++w) {
      unsigned root = compact_uf_find(webs, w);
      int cid = root_to_cluster[root];
      if (cid < 0) {
         cid = (int)num_clusters++;
         root_to_cluster[root] = cid;
         clusters[cid] = (struct compact_cluster){
            .orig_base = webs[w].orig_reg,
            .min_start = webs[w].prefence_start,
            .max_end = webs[w].async_end,
         };
      }
      struct compact_cluster *c = &clusters[cid];
      webs[w].cluster = (unsigned)cid;
      c->orig_base = MIN2(c->orig_base, webs[w].orig_reg);
      c->min_start = MIN2(c->min_start, webs[w].prefence_start);
      c->max_end = MAX2(c->max_end, webs[w].async_end);
      c->pinned |= webs[w].pinned;
      ++c->num_webs;
   }

   unsigned cursor = 0;
   for (unsigned cid = 0; cid < num_clusters; ++cid) {
      clusters[cid].first_web = cursor;
      cursor += clusters[cid].num_webs;
      clusters[cid].num_webs = 0;
   }
   for (unsigned w = 0; w < num_webs; ++w) {
      struct compact_cluster *c = &clusters[webs[w].cluster];
      webs[w].delta = webs[w].orig_reg - c->orig_base;
      c->span_len = MAX2(c->span_len, webs[w].delta + 1);
      cluster_webs[c->first_web + c->num_webs++] = w;
   }

   /* Verify every multi-reg operand maps cleanly inside its cluster. */
   unsigned max_span = 0;
   for (unsigned cid = 0; cid < num_clusters; ++cid) {
      if (!clusters[cid].span_len || clusters[cid].span_len > target)
         goto out;
      max_span = MAX2(max_span, clusters[cid].span_len);
   }
   for (unsigned ri = 0; ri < num_refs; ++ri) {
      const struct compact_op_ref *op = &op_refs[ri];
      if (op->width <= 1)
         continue;
      unsigned base = op->ref->val;
      unsigned cid = webs[op->web].cluster;
      unsigned d0 = webs[op->web].delta;
      if (d0 + op->width > clusters[cid].span_len)
         goto out;
      if (clusters[cid].orig_base + d0 != base)
         goto out;
   }

   /* Estimate cluster overlap degree for degree-ordered fallback. */
   for (unsigned a = 0; a < num_clusters; ++a) {
      for (unsigned b = a + 1; b < num_clusters; ++b) {
         if (clusters[a].min_start < clusters[b].max_end &&
             clusters[b].min_start < clusters[a].max_end) {
            ++clusters[a].degree;
            ++clusters[b].degree;
         }
      }
   }

   unsigned *orders[4];
   for (unsigned s = 0; s < 4; ++s)
      orders[s] = ralloc_array(mem, unsigned, num_clusters);
   unsigned *best_placed = ralloc_array(mem, unsigned, num_clusters);
   unsigned *halfopen_live = rzalloc_array(mem, unsigned, num_groups + 1);
   struct compact_occ occ = {
      .start = ralloc_array(mem, uint64_t, num_groups + 1),
      .rpt_start = ralloc_array(mem, uint64_t, num_groups + 1),
      .halfopen = ralloc_array(mem, uint64_t, num_groups + 1),
      .closed_end = ralloc_array(mem, uint64_t, num_groups + 1),
      .closed_async = ralloc_array(mem, uint64_t, num_groups + 1),
      .prefence = ralloc_array(mem, uint64_t, num_groups + 1),
   };
   if (!orders[0] || !orders[1] || !orders[2] || !orders[3] ||
       !best_placed || !halfopen_live ||
       !occ.start || !occ.rpt_start || !occ.halfopen ||
       !occ.closed_end || !occ.closed_async || !occ.prefence)
      goto out;

   /* Exact clique lower bound: every pair of webs covering [g, g+1) interferes. */
   for (unsigned w = 0; w < num_webs; ++w) {
      for (unsigned g = webs[w].start; g < webs[w].async_end; ++g)
         ++halfopen_live[g];
   }
   unsigned min_needed = max_span;
   for (unsigned g = 0; g < num_groups; ++g)
      min_needed = MAX2(min_needed, halfopen_live[g]);

   bool allow_i0 = shader->stage == MESA_SHADER_FRAGMENT && !used_intern_mask &&
      pvr_get_packed_bvnc(shader->ctx->dev_info) == PVR_BVNC_PACK(36, 56, 104, 183);

   if (min_needed > target + (allow_i0 ? 1u : 0u))
      goto out;

   compact_build_orders(num_clusters, clusters, orders);

   unsigned i0_cands[16];
   unsigned i0_ncands = 0;
   bool i0_cands_built = false;

   bool colored = false;
   unsigned best_target = target;
   int best_i0_cid = -1;

   /* Try target, then step down by 4-register USRM buckets while it still fits. */
   for (unsigned try_t = target; try_t >= ALIGN_POT(MAX2(max_span, 4u), 4u); ) {
      if (min_needed > try_t + (allow_i0 ? 1u : 0u))
         break;
      int cur_i0 = -1;
      bool fit = (min_needed <= try_t) &&
         compact_run_strategies(num_clusters, clusters, orders, try_t,
                                webs, cluster_webs, is_rpt,
                                group_w_web, num_groups, NULL, 0, &occ);
      if (!fit && allow_i0 && min_needed <= try_t + 1u) {
         if (!i0_cands_built) {
            i0_cands_built = true;
            bool *web_refs_i0_ok = ralloc_array(mem, bool, num_webs);
            if (web_refs_i0_ok) {
               memset(web_refs_i0_ok, 1, num_webs * sizeof(*web_refs_i0_ok));
               pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
               for (unsigned ri = 0; ri < num_refs; ++ri) {
                  const struct compact_op_ref *op = &op_refs[ri];
                  if (op->width != 1 || op->pinned) {
                     web_refs_i0_ok[op->web] = false;
                  } else if (!op->is_write) {
                     if (op->src_slot >= 6 ||
                         !ref_src_map_valid(internal, PCO_IO_S0 + op->src_slot, NULL))
                        web_refs_i0_ok[op->web] = false;
                  } else if (op->src_slot != UINT_MAX) {
                     web_refs_i0_ok[op->web] = false;
                  }
               }
               /* Pick up to 16 highest-degree/longest-span scalar ALU clusters to try in i0. */
               for (unsigned cid = 0; cid < num_clusters; ++cid) {
                  if (!compact_cluster_eligible_for_i0(cid, clusters, webs, cluster_webs,
                                                       groups, web_refs_i0_ok))
                     continue;
                  unsigned score = clusters[cid].degree * 4 +
                     (clusters[cid].max_end - clusters[cid].min_start);
                  unsigned pos = i0_ncands;
                  while (pos > 0) {
                     unsigned pc = i0_cands[pos - 1];
                     unsigned pscore = clusters[pc].degree * 4 +
                        (clusters[pc].max_end - clusters[pc].min_start);
                     if (pscore >= score)
                        break;
                     if (pos < ARRAY_SIZE(i0_cands))
                        i0_cands[pos] = pc;
                     --pos;
                  }
                  if (pos < ARRAY_SIZE(i0_cands)) {
                     i0_cands[pos] = cid;
                     if (i0_ncands < ARRAY_SIZE(i0_cands))
                        ++i0_ncands;
                  }
               }
            }
         }
         for (unsigned ci = 0; ci < i0_ncands && !fit; ++ci) {
            int skip = (int)i0_cands[ci];
            if (compact_run_strategies(num_clusters, clusters, orders, try_t,
                                       webs, cluster_webs, is_rpt,
                                       group_w_web, num_groups, &skip, 1, &occ)) {
               fit = true;
               cur_i0 = skip;
            }
         }
      }
      if (!fit)
         break;
      colored = true;
      best_target = try_t;
      best_i0_cid = cur_i0;
      for (unsigned cid = 0; cid < num_clusters; ++cid)
         best_placed[cid] = clusters[cid].placed;
      if (try_t <= ROGUE_USRM_GRANULARITY_IN_REGISTERS ||
          (num_smps && !alu_heavy_smp))
         break;
      try_t -= ROGUE_USRM_GRANULARITY_IN_REGISTERS;
   }
   if (!colored)
      goto out;

   /* Verify final encoding validity and USRM bucket improvement before mutating. */
   unsigned new_temps = 0;
   for (unsigned ri = 0; ri < num_refs; ++ri) {
      const struct compact_op_ref *op = &op_refs[ri];
      const struct compact_web *w = &webs[op->web];
      if ((int)w->cluster == best_i0_cid) {
         if (op->src_slot < ARRAY_SIZE(groups[op->group]->srcs.s)) {
            pco_ref test = *op->ref;
            test.reg_class = PCO_REG_CLASS_INTERN;
            test.val = 0;
            if (!ref_src_map_valid(test, PCO_IO_S0 + op->src_slot, NULL))
               goto out;
         }
         continue;
      }
      unsigned new_val = best_placed[w->cluster] + w->delta;
      if (new_val + op->width > best_target)
         goto out;
      if (op->src_slot < ARRAY_SIZE(groups[op->group]->srcs.s)) {
         pco_ref test = *op->ref;
         test.val = new_val;
         if (!ref_src_map_valid(test, PCO_IO_S0 + op->src_slot, NULL))
            goto out;
      }
      new_temps = MAX2(new_temps, new_val + op->width);
   }
   if (!new_temps ||
       ALIGN_POT(new_temps, ROGUE_USRM_GRANULARITY_IN_REGISTERS) >=
       ALIGN_POT(old_temps, ROGUE_USRM_GRANULARITY_IN_REGISTERS))
      goto out;

   for (unsigned ri = 0; ri < num_refs; ++ri) {
      const struct compact_op_ref *op = &op_refs[ri];
      const struct compact_web *w = &webs[op->web];
      if ((int)w->cluster == best_i0_cid) {
         op->ref->reg_class = PCO_REG_CLASS_INTERN;
         op->ref->val = 0;
      } else {
         op->ref->val = best_placed[w->cluster] + w->delta;
      }
      pco_igrp *g = groups[op->group];
      if (g->hdr.alutype == PCO_ALUTYPE_CONTROL &&
          g->instrs[PCO_OP_PHASE_CTRL] &&
          g->instrs[PCO_OP_PHASE_CTRL]->op == PCO_OP_ITRSMP) {
         g->variant.instr[PCO_OP_PHASE_CTRL].control =
            pco_itrsmp_variant(g->instrs[PCO_OP_PHASE_CTRL]);
      }
   }
   func->temps = shader->data.common.temps = new_temps;
   if (best_i0_cid >= 0)
      shader->data.common.interns = MAX2(shader->data.common.interns, 1);
   recalculate_group_layout(block, offset_bytes);
   progress = true;

out:
   ralloc_free(mem);
   return progress;
}

static bool power_positive_const(const pco_common_data *common, pco_ref value)
{
   if (power_positive_literal(common, value))
      return true;
   if (!pco_ref_is_reg(value) || pco_ref_is_idx_reg(value) ||
       pco_ref_get_reg_class(value) != PCO_REG_CLASS_CONST ||
       pco_ref_get_bits(value) != 32 || pco_ref_get_chans(value) != 1 ||
       pco_ref_has_mods_set(value))
      return false;
   unsigned idx = value.val;
   return (idx >= 64 && idx <= 95) || (idx >= 128 && idx <= 140) ||
          idx == 145 || idx == 146 || (idx >= 148 && idx <= 159);
}

/* Skip pow(+0.0, positive_const) = +0.0 on lanes where an unconditional
 * max(+0.0, x) clamp already produced +0.0 in the same destination register.
 * Requires a single-block fragment shader with no pre-existing predicate usage.
 */
static bool predicate_zero_clamped_power(pco_block *block, unsigned *offset_bytes)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !list_is_singular(&shader->funcs) || !list_is_singular(&func->body) ||
       !output_sat_fp_allowed(shader))
      return false;

   /* Verify the shader uses no control flow anywhere in the block. */
   pco_foreach_igrp_in_block (g, block) {
      pco_foreach_phase_in_igrp (g, phase) {
         pco_instr *op = g->instrs[phase];
         if (pco_op_info[op->op].has_target_cf_node)
            return false;
      }
   }

   const pco_common_data *common = &shader->data.common;
   bool progress = false;

   pco_foreach_igrp_in_block (clamp, block) {
      enum pco_cc chain_cc = clamp->hdr.cc;
      if (clamp->hdr.alutype != PCO_ALUTYPE_MAIN ||
          (clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 &&
           clamp->hdr.oporg != PCO_OPORG_P0_P2) ||
          (chain_cc != PCO_CC_E1_ZX && chain_cc != PCO_CC_E1_Z1) ||
          clamp->hdr.rpt != 1 ||
          clamp->hdr.atom || clamp->hdr.end || clamp->hdr.olchk ||
          !output_sat_temp(clamp->dests.w[0], 1))
         continue;

      pco_ref value = clamp->dests.w[0];
      pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
      pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
      const pco_instr *pack = clamp->instrs[PCO_OP_PHASE_2_PCK];
      if (!test || test->op != PCO_OP_TST ||
          !pco_ref_is_null(test->dest[1]) ||
          pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
          !group_io_is(test->dest[0], PCO_IO_FTT) ||
          !group_io_is(test->src[0], PCO_IO_IS1) ||
          !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
          !move || !movc_writes_full_word(move) ||
          !group_io_is(move->dest[0], PCO_IO_W0) ||
          !group_io_is(move->src[0], PCO_IO_FTT) ||
          !group_io_is(move->src[2], PCO_IO_IS4))
         continue;

      enum pco_tst_op_main tst_op = pco_instr_get_tst_op_main(test);
      enum pco_tst_op_main new_tst_op = tst_op;
      enum pco_io x_io = PCO_IO_FT0, z_io = PCO_IO_FT1;
      bool clamp_gzero = false;
      bool clamp_ok = false;

      /* Form 1: P0_P1_P2 max(+0.0, x) with zero in P0 or P1. */
      if (clamp->hdr.oporg == PCO_OPORG_P0_P1_P2 && !pack &&
          pco_ref_is_null(clamp->dests.w[1]) &&
          clamp->instrs[PCO_OP_PHASE_0] && clamp->instrs[PCO_OP_PHASE_1] &&
          group_io_is(test->src[1], PCO_IO_IS2) &&
          group_io_is(clamp->iss.is[2], PCO_IO_FT1)) {
         const pco_instr *p0 = clamp->instrs[PCO_OP_PHASE_0];
         const pco_instr *p1 = clamp->instrs[PCO_OP_PHASE_1];
         bool zero_in_p1 =
            p1->op == PCO_OP_MBYP && group_io_is(p1->src[0], PCO_IO_S3) &&
            !pco_ref_has_mods_set(p1->src[0]) &&
            pco_refs_are_equal(clamp->srcs.s[3], pco_zero, true);
         bool zero_in_p0 =
            !zero_in_p1 && p0->op == PCO_OP_MBYP &&
            group_io_is(p0->src[0], PCO_IO_S0) &&
            !pco_ref_has_mods_set(p0->src[0]) &&
            pco_refs_are_equal(clamp->srcs.s[0], pco_zero, true);
         if (zero_in_p1) {
            x_io = PCO_IO_FT0;
            z_io = PCO_IO_FT1;
            clamp_ok =
               (tst_op == PCO_TST_OP_MAIN_LESS &&
                group_io_is(move->src[1], PCO_IO_FT1) &&
                group_io_is(clamp->iss.is[4], PCO_IO_FT0)) ||
               (tst_op == PCO_TST_OP_MAIN_GREATER &&
                group_io_is(move->src[1], PCO_IO_FT0) &&
                group_io_is(clamp->iss.is[4], PCO_IO_FT1));
            new_tst_op = PCO_TST_OP_MAIN_GREATER;
         } else if (zero_in_p0) {
            x_io = PCO_IO_FT1;
            z_io = PCO_IO_FT0;
            clamp_ok =
               (tst_op == PCO_TST_OP_MAIN_GREATER &&
                group_io_is(move->src[1], PCO_IO_FT0) &&
                group_io_is(clamp->iss.is[4], PCO_IO_FT1)) ||
               (tst_op == PCO_TST_OP_MAIN_LESS &&
                group_io_is(move->src[1], PCO_IO_FT1) &&
                group_io_is(clamp->iss.is[4], PCO_IO_FT0));
            new_tst_op = PCO_TST_OP_MAIN_LESS;
         }
      }

      /* Form 2: P0_P2 / P0_P1_P2 max(+0.0, ft0) using tst.f32.gz with pck.zero
       * or s4/s5 = +0.0, or tst.f32.lt/gt against fte = s4/s5 (+0.0). */
      if (!clamp_ok && chain_cc == PCO_CC_E1_ZX &&
          (pco_ref_is_null(clamp->dests.w[1]) || !overlaps_temp(clamp->dests.w[1], value))) {
         bool fte_zero =
            !pack &&
            ((group_io_is(clamp->iss.is[0], PCO_IO_S5) &&
              pco_refs_are_equal(clamp->srcs.s[5], pco_zero, true)) ||
             (group_io_is(clamp->iss.is[0], PCO_IO_S4) &&
              pco_refs_are_equal(clamp->srcs.s[4], pco_zero, true)));
         bool pck_zero =
            pack && pack->op == PCO_OP_PCK &&
            pco_instr_get_pck_fmt(pack) == PCO_PCK_FMT_ZERO &&
            group_io_is(pack->dest[0], PCO_IO_FT2);
         if (tst_op == PCO_TST_OP_MAIN_GZERO && pco_ref_is_null(test->src[1]) &&
             group_io_is(move->src[1], PCO_IO_FT0) &&
             ((pck_zero && group_io_is(clamp->iss.is[4], PCO_IO_FT2)) ||
              (fte_zero && group_io_is(clamp->iss.is[4], PCO_IO_FTE)))) {
            clamp_gzero = true;
            clamp_ok = true;
         } else if (fte_zero && group_io_is(test->src[1], PCO_IO_IS2) &&
                    group_io_is(clamp->iss.is[2], PCO_IO_FTE) &&
                    ((tst_op == PCO_TST_OP_MAIN_LESS &&
                      group_io_is(move->src[1], PCO_IO_FTE) &&
                      group_io_is(clamp->iss.is[4], PCO_IO_FT0)) ||
                     (tst_op == PCO_TST_OP_MAIN_GREATER &&
                      group_io_is(move->src[1], PCO_IO_FT0) &&
                      group_io_is(clamp->iss.is[4], PCO_IO_FTE)))) {
            x_io = PCO_IO_FT0;
            z_io = PCO_IO_FTE;
            new_tst_op = PCO_TST_OP_MAIN_GREATER;
            clamp_ok = true;
         }
      }
      if (!clamp_ok)
         continue;

      pco_igrp *log = pco_next_igrp(clamp);
      pco_igrp *mul = log ? pco_next_igrp(log) : NULL;
      pco_igrp *exp = mul ? pco_next_igrp(mul) : NULL;
      if (!log || !mul || !exp)
         continue;

      pco_igrp *sfu[2] = { log, exp };
      bool chain_ok = true;
      for (unsigned i = 0; i < 2; ++i) {
         pco_igrp *g = sfu[i];
         if (g->hdr.alutype != PCO_ALUTYPE_MAIN ||
             g->hdr.oporg != PCO_OPORG_P0 || g->hdr.cc != chain_cc ||
             g->hdr.rpt != 1 || g->hdr.atom || g->hdr.end || g->hdr.olchk ||
             !pco_refs_are_equal(g->dests.w[0], value, true) ||
             !pco_ref_is_null(g->dests.w[1]) || !g->instrs[PCO_OP_PHASE_0]) {
            chain_ok = false;
            break;
         }
      }
      if (!chain_ok)
         continue;

      const pco_instr *log_op = log->instrs[PCO_OP_PHASE_0];
      const pco_instr *exp_op = exp->instrs[PCO_OP_PHASE_0];
      if (log_op->op != PCO_OP_FLOG ||
          !group_io_is(log_op->dest[0], PCO_IO_W0) ||
          !group_io_is(log_op->src[0], PCO_IO_S0) ||
          !pco_refs_are_equal(log->srcs.s[0], value, true) ||
          pco_ref_has_mods_set(log_op->src[0]) ||
          exp_op->op != PCO_OP_FEXP ||
          !group_io_is(exp_op->dest[0], PCO_IO_W0) ||
          !group_io_is(exp_op->src[0], PCO_IO_S0) ||
          !pco_refs_are_equal(exp->srcs.s[0], value, true) ||
          pco_ref_has_mods_set(exp_op->src[0]))
         continue;

      if (mul->hdr.alutype != PCO_ALUTYPE_MAIN || mul->hdr.cc != chain_cc ||
          mul->hdr.rpt != 1 || mul->hdr.atom || mul->hdr.end || mul->hdr.olchk)
         continue;

      bool mul_paired = false;
      if (mul->hdr.oporg == PCO_OPORG_P0 &&
          pco_refs_are_equal(mul->dests.w[0], value, true) &&
          pco_ref_is_null(mul->dests.w[1]) &&
          mul->instrs[PCO_OP_PHASE_0]) {
         const pco_instr *mul_op = mul->instrs[PCO_OP_PHASE_0];
         if (mul_op->op != PCO_OP_FMUL || pco_instr_get_sat(mul_op) ||
             pco_ref_has_mods_set(mul_op->src[0]) ||
             pco_ref_has_mods_set(mul_op->src[1]))
            continue;
         int val_slot = -1;
         if (pco_refs_are_equal(mul->srcs.s[0], value, true))
            val_slot = 0;
         else if (pco_refs_are_equal(mul->srcs.s[1], value, true))
            val_slot = 1;
         if (val_slot < 0 || !power_positive_const(common, mul->srcs.s[1 - val_slot]))
            continue;
      } else if (chain_cc == PCO_CC_E1_ZX &&
                 (mul->hdr.oporg == PCO_OPORG_P0_P1 ||
                  mul->hdr.oporg == PCO_OPORG_P0_P1_P2) &&
                 pco_refs_are_equal(mul->dests.w[1], value, true) &&
                 !overlaps_temp(mul->dests.w[0], value) &&
                 mul->instrs[PCO_OP_PHASE_1]) {
         /* Paired P1 power multiply (e.g. alongside diffuse clamp): keep mul
          * unconditional (finite_pos * +0.0 = +0.0) and predicate log & exp. */
         const pco_instr *mul_op = mul->instrs[PCO_OP_PHASE_1];
         if (mul_op->op != PCO_OP_FMUL || pco_instr_get_sat(mul_op) ||
             pco_ref_has_mods_set(mul_op->src[0]) ||
             pco_ref_has_mods_set(mul_op->src[1]) ||
             !group_io_is(mul_op->dest[0], PCO_IO_FT1) ||
             !group_io_is(mul_op->src[0], PCO_IO_S3) ||
             !group_io_is(mul_op->src[1], PCO_IO_S4))
            continue;
         int val_slot = -1;
         if (pco_refs_are_equal(mul->srcs.s[3], value, true))
            val_slot = 3;
         else if (pco_refs_are_equal(mul->srcs.s[4], value, true))
            val_slot = 4;
         if (val_slot < 0 || !power_positive_const(common, mul->srcs.s[7 - val_slot]))
            continue;
         bool reads_value_elsewhere = false;
         for (unsigned si = 0; si < ARRAY_SIZE(mul->srcs.s); ++si) {
            if ((int)si != val_slot && overlaps_temp(mul->srcs.s[si], value)) {
               reads_value_elsewhere = true;
               break;
            }
         }
         if (reads_value_elsewhere)
            continue;
         if (mul->hdr.oporg == PCO_OPORG_P0_P1_P2) {
            const pco_instr *mul_mov = mul->instrs[PCO_OP_PHASE_2_MOV];
            if (!mul_mov || !movc_writes_full_word(mul_mov) ||
                !group_io_is(mul_mov->dest[1], PCO_IO_W1) ||
                !group_io_is(mul_mov->src[3], PCO_IO_FT1) ||
                !group_io_is(mul_mov->src[4], PCO_IO_IS5) ||
                !group_io_is(mul->iss.is[5], PCO_IO_FT1))
               continue;
         }
         mul_paired = true;
      } else {
         continue;
      }

      /* Ensure clamp..exp neither reads/writes p0 nor clobbers a live p0. */
      bool p0_safe = p0_dead_after_group(exp);
      pco_igrp *window[4] = { clamp, log, mul, exp };
      for (unsigned wi = 0; p0_safe && wi < 4; ++wi) {
         pco_foreach_phase_in_igrp (window[wi], phase) {
            const pco_instr *op = window[wi]->instrs[phase];
            if (op->op == PCO_OP_FLUSH_P0)
               p0_safe = false;
            pco_foreach_instr_dest (d, op)
               if (pco_ref_is_pred(*d))
                  p0_safe = false;
            pco_foreach_instr_src (s, op)
               if (pco_ref_is_pred(*s))
                  p0_safe = false;
         }
      }
      if (!p0_safe)
         continue;

      if (clamp_gzero) {
         test->dest[1] = pco_p0;
         clamp->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
      } else {
         pco_instr_set_tst_op_main(test, new_tst_op);
         test->dest[1] = pco_p0;
         move->src[1] = pco_ref_io(x_io);
         clamp->iss.is[4] = pco_ref_io(z_io);
         clamp->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
         clamp->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
         clamp->variant.iss = pco_igrp_iss_variant(clamp);
      }

      log->hdr.cc = PCO_CC_E1_Z1;
      if (!mul_paired)
         mul->hdr.cc = PCO_CC_E1_Z1;
      exp->hdr.cc = PCO_CC_E1_Z1;
      progress = true;
   }

   if (progress)
      recalculate_group_layout(block, offset_bytes);
   return progress;
}

struct compact_pair_rw {
   uint64_t temps;
   uint8_t interns;
};

static inline bool compact_pair_rw_overlap(struct compact_pair_rw a,
                                           struct compact_pair_rw b)
{
   return (a.temps & b.temps) != 0 || (a.interns & b.interns) != 0;
}

static inline struct compact_pair_rw compact_pair_rw_or(struct compact_pair_rw a,
                                                        struct compact_pair_rw b)
{
   return (struct compact_pair_rw){
      .temps = a.temps | b.temps,
      .interns = (uint8_t)(a.interns | b.interns),
   };
}

static inline bool compact_pair_commutes(struct compact_pair_rw ra,
                                         struct compact_pair_rw wa,
                                         struct compact_pair_rw rb,
                                         struct compact_pair_rw wb)
{
   return !compact_pair_rw_overlap(wa, rb) &&
          !compact_pair_rw_overlap(wa, wb) &&
          !compact_pair_rw_overlap(ra, wb);
}

static bool compact_pair_add_ref(pco_ref ref, unsigned temps, unsigned width,
                                 struct compact_pair_rw *rw)
{
   if (pco_ref_is_null(ref))
      return true;
   if (pco_ref_is_idx_reg(ref) || !pco_ref_is_reg(ref))
      return false;
   unsigned w = width ? width : pco_ref_get_chans(ref);
   if (!w)
      return false;
   enum pco_reg_class cls = pco_ref_get_reg_class(ref);
   if (cls == PCO_REG_CLASS_TEMP) {
      if (ref.val >= temps || w > temps - ref.val)
         return false;
      rw->temps |= BITFIELD64_RANGE(ref.val, w);
   } else if (cls == PCO_REG_CLASS_INTERN) {
      if (ref.val >= 8 || w > 8 - ref.val)
         return false;
      rw->interns |= (uint8_t)BITFIELD_RANGE(ref.val, w);
   }
   return true;
}

struct compact_pair_op {
   pco_instr *instr;
   unsigned num_srcs;
   pco_ref srcs[3];
   pco_ref dest;
   struct compact_pair_rw r;
   struct compact_pair_rw w;
};

static bool compact_pair_extract_op(pco_igrp *g, unsigned phase_idx,
                                    unsigned temps,
                                    struct compact_pair_op *out)
{
   enum pco_op_phase ph = phase_idx ? PCO_OP_PHASE_1 : PCO_OP_PHASE_0;
   enum pco_io base_io = phase_idx ? PCO_IO_S3 : PCO_IO_S0;
   enum pco_io ft_io = phase_idx ? PCO_IO_FT1 : PCO_IO_FT0;
   unsigned base_s = phase_idx ? 3 : 0;

   pco_instr *op = g->instrs[ph];
   if (!op || op->num_dests != 1 || !group_io_is(op->dest[0], ft_io) ||
       pco_ref_has_mods_set(op->dest[0]))
      return false;

   switch (op->op) {
   case PCO_OP_MBYP:
      if (op->num_srcs != 1)
         return false;
      break;
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
      if (op->num_srcs != 2)
         return false;
      break;
   case PCO_OP_FMAD:
      if (op->num_srcs != 3 || pco_instr_get_lp(op))
         return false;
      break;
   default:
      return false;
   }

   pco_ref dest = g->dests.w[phase_idx];
   if (!pco_ref_is_reg(dest) || pco_ref_is_idx_reg(dest) ||
       pco_ref_get_bits(dest) != 32 || pco_ref_get_chans(dest) != 1 ||
       pco_ref_has_mods_set(dest))
      return false;
   enum pco_reg_class dcls = pco_ref_get_reg_class(dest);
   if (dcls != PCO_REG_CLASS_TEMP && dcls != PCO_REG_CLASS_INTERN)
      return false;

   struct compact_pair_rw r = {0}, w = {0};
   if (!compact_pair_add_ref(dest, temps, 1, &w))
      return false;

   for (unsigned s = 0; s < op->num_srcs; ++s) {
      if (!pco_ref_is_io(op->src[s]) || op->src[s].val != base_io + s)
         return false;
      pco_ref src = g->srcs.s[base_s + s];
      if (!pco_ref_is_reg(src) || pco_ref_is_idx_reg(src) ||
          pco_ref_get_bits(src) != 32 || pco_ref_get_chans(src) != 1 ||
          pco_ref_has_mods_set(src))
         return false;
      enum pco_reg_class scls = pco_ref_get_reg_class(src);
      if (scls != PCO_REG_CLASS_TEMP && scls != PCO_REG_CLASS_SHARED &&
          scls != PCO_REG_CLASS_COEFF && scls != PCO_REG_CLASS_CONST &&
          scls != PCO_REG_CLASS_INTERN && scls != PCO_REG_CLASS_VTXIN)
         return false;
      if (!compact_pair_add_ref(src, temps, 1, &r))
         return false;
      out->srcs[s] = src;
   }
   for (unsigned s = op->num_srcs; s < 3; ++s) {
      if (!pco_ref_is_null(g->srcs.s[base_s + s]))
         return false;
      out->srcs[s] = pco_ref_null();
   }

   out->instr = op;
   out->num_srcs = op->num_srcs;
   out->dest = dest;
   out->r = r;
   out->w = w;
   return true;
}

static bool compact_pair_op_fits_phase(const struct compact_pair_op *op,
                                       unsigned phase_idx)
{
   unsigned base = phase_idx ? 3 : 0;
   for (unsigned s = 0; s < op->num_srcs; ++s) {
      enum pco_io io = PCO_IO_S0 + base + s;
      if (!ref_src_map_valid(op->srcs[s], io, NULL))
         return false;
      unsigned max_bits = (io == PCO_IO_S1 || io >= PCO_IO_S4) ? 8 : 11;
      if (pco_map_reg_index_bits(op->srcs[s]) > max_bits)
         return false;
   }
   if (pco_map_reg_index_bits(op->dest) > 8)
      return false;
   return true;
}

/* Check whether two ops (a preceding b in program order) can legally co-issue
 * in a single P0_P1 group. On Rogue all S0..S5 source reads occur before W0/W1
 * writebacks, so TEMP WAR (a reads r, b writes r) is legal in the same group;
 * RAW, WAW, and INTERN WAR remain forbidden. Sets *swap_phases = true if opB
 * must occupy P0 and opA must occupy P1.
 */
static bool compact_pair_can_combine(const struct compact_pair_op *a,
                                     const struct compact_pair_op *b,
                                     bool *swap_phases)
{
   if (compact_pair_rw_overlap(a->w, b->r) ||
       compact_pair_rw_overlap(a->w, b->w) ||
       (a->r.interns & b->w.interns))
      return false;
   if (compact_pair_op_fits_phase(a, 0) && compact_pair_op_fits_phase(b, 1)) {
      *swap_phases = false;
      return true;
   }
   if (compact_pair_op_fits_phase(b, 0) && compact_pair_op_fits_phase(a, 1)) {
      *swap_phases = true;
      return true;
   }
   return false;
}

static void compact_pair_place_op(pco_igrp *g, unsigned phase_idx,
                                  const struct compact_pair_op *op)
{
   enum pco_op_phase ph = phase_idx ? PCO_OP_PHASE_1 : PCO_OP_PHASE_0;
   enum pco_io base_io = phase_idx ? PCO_IO_S3 : PCO_IO_S0;
   enum pco_io ft_io = phase_idx ? PCO_IO_FT1 : PCO_IO_FT0;
   unsigned base_s = phase_idx ? 3 : 0;

   pco_instr *instr = op->instr;
   for (unsigned s = 0; s < op->num_srcs; ++s) {
      instr->src[s].val = base_io + s;
      g->srcs.s[base_s + s] = op->srcs[s];
   }
   for (unsigned s = op->num_srcs; s < 3; ++s)
      g->srcs.s[base_s + s] = pco_ref_null();

   instr->dest[0] = pco_ref_io(ft_io);
   instr->phase = ph;
   instr->parent_igrp = g;
   ralloc_steal(g, instr);
   g->instrs[ph] = instr;
   switch (instr->op) {
   case PCO_OP_MBYP: g->variant.instr[ph].main = pco_mbyp_variant(instr); break;
   case PCO_OP_FADD: g->variant.instr[ph].main = pco_fadd_variant(instr); break;
   case PCO_OP_FMUL: g->variant.instr[ph].main = pco_fmul_variant(instr); break;
   case PCO_OP_FMAD: g->variant.instr[ph].main = pco_fmad_variant(instr); break;
   default: UNREACHABLE("Unexpected opcode in compact_single_phase_pairs");
   }
   g->dests.w[phase_idx] = op->dest;
}

static void compact_pair_write_dual(pco_igrp *g,
                                    const struct compact_pair_op *p0,
                                    const struct compact_pair_op *p1)
{
   compact_pair_place_op(g, 0, p0);
   compact_pair_place_op(g, 1, p1);
   g->hdr.oporg = PCO_OPORG_P0_P1;
   g->hdr.w0p = true;
   g->hdr.w1p = true;
   g->iss.is[4] = pco_ref_io(PCO_IO_FT0);
   g->iss.is[5] = pco_ref_io(PCO_IO_FT1);
   g->variant.iss = pco_igrp_iss_variant(g);
}

enum compact_pair_grp_kind {
   COMPACT_PAIR_BARRIER = 0,
   COMPACT_PAIR_SINGLE,
   COMPACT_PAIR_DUAL,
   COMPACT_PAIR_WDF,
   COMPACT_PAIR_RW_ONLY,
   COMPACT_PAIR_P0_P2,
};

struct compact_pair_grp {
   pco_igrp *igrp;
   enum compact_pair_grp_kind kind;
   struct compact_pair_op ops[2];
   struct compact_pair_rw r;
   struct compact_pair_rw w;
   /* For WDF: registers that cannot be read/written across this wait. */
   struct compact_pair_rw wdf_block_r;
   struct compact_pair_rw wdf_block_w;
};

static bool compact_pair_op_crosses_grp(const struct compact_pair_op *op,
                                        const struct compact_pair_grp *g,
                                        bool can_cross_wdf)
{
   if (g->kind == COMPACT_PAIR_BARRIER)
      return false;
   if (g->kind == COMPACT_PAIR_WDF) {
      if (!can_cross_wdf || op->r.interns || op->w.interns)
         return false;
      return !compact_pair_rw_overlap(op->r, g->wdf_block_r) &&
             !compact_pair_rw_overlap(op->w, g->wdf_block_w);
   }
   return compact_pair_commutes(op->r, op->w, g->r, g->w);
}

/* Post-grouping single-phase ALU pair compactor. Strictly reduces instruction
 * group count by merging nearby single-phase plain main ALU groups via direct
 * pull/push, 1-hop dual-group split, or bounded ripple-shift chains, optionally
 * hoisting independent ops across WDF to also hide texture latency.
 */
/* Hoist independent pure single-phase ALU ops above a PIXOUT unpck.olchk so
 * the overlap-check critical section shrinks and pre-unpck pairing can fire. */
static bool hoist_alu_before_unpck(pco_block *block, unsigned temps)
{
   bool progress = false;
   pco_foreach_igrp_in_block (u, block) {
      if (u->hdr.alutype != PCO_ALUTYPE_MAIN || u->hdr.end || u->hdr.atom ||
          u->hdr.cc != PCO_CC_E1_ZX || !u->hdr.w0p || u->hdr.w1p ||
          !u->instrs[PCO_OP_PHASE_0] ||
          u->instrs[PCO_OP_PHASE_0]->op != PCO_OP_UNPCK ||
          u->instrs[PCO_OP_PHASE_1] || u->instrs[PCO_OP_PHASE_2_TST] ||
          u->instrs[PCO_OP_PHASE_2_PCK] || u->instrs[PCO_OP_PHASE_2_MOV] ||
          u->instrs[PCO_OP_PHASE_BACKEND] ||
          !pco_ref_is_reg(u->srcs.s[0]) ||
          pco_ref_get_reg_class(u->srcs.s[0]) != PCO_REG_CLASS_PIXOUT ||
          !pco_ref_is_temp(u->dests.w[0]) || pco_ref_is_idx_reg(u->dests.w[0]))
         continue;
      unsigned uw = MAX2(pco_ref_get_chans(u->dests.w[0]), MAX2(u->hdr.rpt, 1u));
      struct compact_pair_rw u_rw = {0};
      if (!compact_pair_add_ref(u->dests.w[0], temps, uw, &u_rw))
         continue;

      struct compact_pair_rw stay_r = u_rw, stay_w = u_rw;
      pco_igrp *g = pco_next_igrp(u);
      for (unsigned steps = 0; steps < 6 && g && g->parent_block == block; ++steps) {
         pco_igrp *next_g = pco_next_igrp(g);
         struct compact_pair_op op;
         if (g->hdr.alutype != PCO_ALUTYPE_MAIN || g->hdr.oporg != PCO_OPORG_P0 ||
             g->hdr.rpt != 1 || g->hdr.atom || g->hdr.end || g->hdr.olchk ||
             g->hdr.cc != PCO_CC_E1_ZX || !g->hdr.w0p || g->hdr.w1p ||
             g->instrs[PCO_OP_PHASE_1] || g->instrs[PCO_OP_PHASE_2_TST] ||
             g->instrs[PCO_OP_PHASE_2_PCK] || g->instrs[PCO_OP_PHASE_2_MOV] ||
             g->instrs[PCO_OP_PHASE_BACKEND] || !pco_ref_is_null(g->iss.is[0]) ||
             !group_io_is(g->iss.is[4], PCO_IO_FT0) || !pco_ref_is_null(g->iss.is[5]) ||
             !pco_ref_is_null(g->srcs.s[3]) || !pco_ref_is_null(g->srcs.s[4]) ||
             !pco_ref_is_null(g->srcs.s[5]) || !pco_ref_is_null(g->dests.w[1]) ||
             !compact_pair_extract_op(g, 0, temps, &op))
            break;
         if (!compact_pair_rw_overlap(op.r, stay_w) &&
             !compact_pair_rw_overlap(op.w, stay_r) &&
             !compact_pair_rw_overlap(op.w, stay_w)) {
            list_del(&g->link);
            list_addtail(&g->link, &u->link);
            progress = true;
         } else {
            stay_r = compact_pair_rw_or(stay_r, op.r);
            stay_w = compact_pair_rw_or(stay_w, op.w);
         }
         g = next_g;
      }
   }
   return progress;
}

static bool compact_single_phase_pairs(pco_block *block, unsigned temps,
                                       unsigned *offset_bytes, bool allow_cross_wdf)
{
   if (!temps || temps > 64)
      return false;

   enum { MAX_COMPACT_GRPS = 512, MAX_WINDOW = 8, MAX_CHAIN = 5 };
   bool any_progress = hoist_alu_before_unpck(block, temps);

   struct compact_pair_grp *grps =
      ralloc_array(NULL, struct compact_pair_grp, MAX_COMPACT_GRPS);
   if (!grps)
      return any_progress;

   for (unsigned iter = 0; iter < 96; ++iter) {
      unsigned n = 0;
      struct compact_pair_rw pending_r[2] = {{0}, {0}};
      struct compact_pair_rw pending_w[2] = {{0}, {0}};
      bool can_cross_wdf = allow_cross_wdf;

      pco_foreach_igrp_in_block (g, block) {
         if (n >= MAX_COMPACT_GRPS) {
            ralloc_free(grps);
            return any_progress;
         }
         struct compact_pair_grp *cg = &grps[n++];
         memset(cg, 0, sizeof(*cg));
         cg->igrp = g;
         cg->kind = COMPACT_PAIR_BARRIER;

         if (g->hdr.alutype == PCO_ALUTYPE_CONTROL) {
            pco_instr *ctrl = g->instrs[PCO_OP_PHASE_CTRL];
            if (!ctrl) {
               ralloc_free(grps);
               return any_progress;
            }
            if (pco_op_info[ctrl->op].has_target_cf_node) {
               can_cross_wdf = false;
               continue;
            }
            if (ctrl->op == PCO_OP_WDF) {
               if (pco_instr_has_default_exec(ctrl) &&
                   pco_ref_is_drc(ctrl->src[0]) && ctrl->src[0].val < 2) {
                  unsigned drc = ctrl->src[0].val;
                  cg->kind = COMPACT_PAIR_WDF;
                  cg->wdf_block_r = pending_w[drc];
                  cg->wdf_block_w = compact_pair_rw_or(pending_r[drc], pending_w[drc]);
                  pending_r[drc] = (struct compact_pair_rw){0};
                  pending_w[drc] = (struct compact_pair_rw){0};
               } else {
                  can_cross_wdf = false;
               }
            } else if (ctrl->op == PCO_OP_DITR || ctrl->op == PCO_OP_DITRP ||
                       ctrl->op == PCO_OP_ITRSMP) {
               if (pco_instr_has_default_exec(ctrl) && pco_instr_has_sched(ctrl) &&
                   pco_ref_is_drc(ctrl->src[0]) && ctrl->src[0].val < 2) {
                  unsigned drc = ctrl->src[0].val;
                  if (pco_instr_get_sched(ctrl) == PCO_SCHED_WDF) {
                     pending_r[drc] = (struct compact_pair_rw){0};
                     pending_w[drc] = (struct compact_pair_rw){0};
                  } else {
                     unsigned w = ctrl->op == PCO_OP_ITRSMP
                        ? pco_ref_get_chans(ctrl->dest[0])
                        : (pco_ref_is_imm(ctrl->src[ctrl->op == PCO_OP_DITR ? 2 : 3])
                           ? pco_ref_get_imm(ctrl->src[ctrl->op == PCO_OP_DITR ? 2 : 3]) : 0);
                     if (!w || !compact_pair_add_ref(ctrl->dest[0], temps, w, &pending_w[drc]))
                        can_cross_wdf = false;
                  }
               } else {
                  can_cross_wdf = false;
               }
            } else {
               can_cross_wdf = false;
            }
            continue;
         }

         if (g->hdr.alutype != PCO_ALUTYPE_MAIN)
            continue;

         pco_instr *be = g->instrs[PCO_OP_PHASE_BACKEND];
         if (be) {
            if (be->op == PCO_OP_SMP && pco_instr_has_default_exec(be) &&
                pco_ref_is_drc(be->src[0]) && be->src[0].val < 2 &&
                pco_ref_is_imm(be->src[5])) {
               unsigned drc = be->src[0].val;
               unsigned dw = pco_ref_get_imm(be->src[5]);
               for (unsigned s = 0; s < 4; ++s) {
                  if (!compact_pair_add_ref(g->srcs.s[s], temps, 0, &pending_r[drc]))
                     can_cross_wdf = false;
               }
               if (!dw || !compact_pair_add_ref(g->srcs.s[4], temps, dw, &pending_w[drc]))
                  can_cross_wdf = false;
            } else if (be->op != PCO_OP_UVSW_WRITE &&
                       be->op != PCO_OP_UVSW_EMIT_ENDTASK &&
                       be->op != PCO_OP_UVSW_WRITE_EMIT_ENDTASK) {
               can_cross_wdf = false;
            }
            continue;
         }

         if (g->hdr.rpt != 1 || g->hdr.atom || g->hdr.end || g->hdr.olchk ||
             g->hdr.cc != PCO_CC_E1_ZX)
            continue;

         if (g->instrs[PCO_OP_PHASE_2_TST] || g->instrs[PCO_OP_PHASE_2_PCK] ||
             g->instrs[PCO_OP_PHASE_2_MOV] || !pco_ref_is_null(g->iss.is[0])) {
            pco_instr *tst = g->instrs[PCO_OP_PHASE_2_TST];
            if (tst && !pco_ref_is_null(tst->dest[1]))
               continue;
            if (g->hdr.oporg != PCO_OPORG_P0_P2 && g->hdr.oporg != PCO_OPORG_P0_P1_P2)
               continue;
            struct compact_pair_rw r = {0}, w = {0};
            bool rw_ok = true;
            for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s) && rw_ok; ++s) {
               pco_ref sr = g->srcs.s[s];
               if (pco_ref_is_null(sr))
                  continue;
               if (!pco_ref_is_reg(sr) || pco_ref_is_idx_reg(sr) ||
                   pco_ref_get_bits(sr) != 32 || pco_ref_get_chans(sr) != 1) {
                  rw_ok = false;
                  break;
               }
               enum pco_reg_class scls = pco_ref_get_reg_class(sr);
               if (scls != PCO_REG_CLASS_TEMP && scls != PCO_REG_CLASS_SHARED &&
                   scls != PCO_REG_CLASS_COEFF && scls != PCO_REG_CLASS_CONST &&
                   scls != PCO_REG_CLASS_INTERN && scls != PCO_REG_CLASS_VTXIN) {
                  rw_ok = false;
                  break;
               }
               rw_ok = compact_pair_add_ref(sr, temps, 1, &r);
            }
            for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w) && rw_ok; ++d) {
               pco_ref dr = g->dests.w[d];
               if (pco_ref_is_null(dr))
                  continue;
               if (!pco_ref_is_reg(dr) || pco_ref_is_idx_reg(dr) ||
                   pco_ref_get_bits(dr) != 32 || pco_ref_get_chans(dr) != 1) {
                  rw_ok = false;
                  break;
               }
               enum pco_reg_class dcls = pco_ref_get_reg_class(dr);
               if (dcls != PCO_REG_CLASS_TEMP && dcls != PCO_REG_CLASS_INTERN) {
                  rw_ok = false;
                  break;
               }
               rw_ok = compact_pair_add_ref(dr, temps, 1, &w);
            }
            if (!rw_ok)
               continue;
            cg->r = r;
            cg->w = w;
            pco_instr *mov = g->instrs[PCO_OP_PHASE_2_MOV];
            if (g->hdr.oporg == PCO_OPORG_P0_P2 && g->hdr.w0p && !g->hdr.w1p &&
                !g->instrs[PCO_OP_PHASE_1] &&
                pco_ref_is_null(g->srcs.s[3]) && pco_ref_is_null(g->srcs.s[4]) &&
                pco_ref_is_null(g->srcs.s[5]) && pco_ref_is_null(g->dests.w[1]) &&
                pco_ref_is_null(g->iss.is[5]) && mov && mov->op == PCO_OP_MOVC &&
                pco_ref_is_null(mov->dest[1]) && pco_ref_is_null(mov->src[3]) &&
                pco_ref_is_null(mov->src[4])) {
               cg->kind = COMPACT_PAIR_P0_P2;
            } else {
               cg->kind = COMPACT_PAIR_RW_ONLY;
            }
            continue;
         }

         if (g->hdr.oporg == PCO_OPORG_P0 && g->hdr.w0p && !g->hdr.w1p &&
             !g->instrs[PCO_OP_PHASE_1] && pco_ref_is_null(g->dests.w[1]) &&
             group_io_is(g->iss.is[4], PCO_IO_FT0) && pco_ref_is_null(g->iss.is[5]) &&
             pco_ref_is_null(g->srcs.s[3]) && pco_ref_is_null(g->srcs.s[4]) &&
             pco_ref_is_null(g->srcs.s[5]) &&
             compact_pair_extract_op(g, 0, temps, &cg->ops[0])) {
            cg->kind = COMPACT_PAIR_SINGLE;
            cg->r = cg->ops[0].r;
            cg->w = cg->ops[0].w;
         } else if (g->hdr.oporg == PCO_OPORG_P0 && g->hdr.w0p && !g->hdr.w1p &&
                    !g->instrs[PCO_OP_PHASE_1] && pco_ref_is_null(g->dests.w[1]) &&
                    g->instrs[PCO_OP_PHASE_0] &&
                    pco_ref_is_null(g->srcs.s[1]) && pco_ref_is_null(g->srcs.s[2]) &&
                    pco_ref_is_null(g->srcs.s[3]) && pco_ref_is_null(g->srcs.s[4]) &&
                    pco_ref_is_null(g->srcs.s[5]) && pco_ref_is_null(g->iss.is[5])) {
            enum pco_op p0_op = g->instrs[PCO_OP_PHASE_0]->op;
            if (p0_op == PCO_OP_FDSX || p0_op == PCO_OP_FDSY ||
                p0_op == PCO_OP_FRCP || p0_op == PCO_OP_FRSQ ||
                p0_op == PCO_OP_FLOG || p0_op == PCO_OP_FEXP) {
               pco_ref s0 = g->srcs.s[0];
               pco_ref w0 = g->dests.w[0];
               if (pco_ref_is_reg(s0) && pco_ref_is_reg(w0)) {
                  enum pco_reg_class scls = pco_ref_get_reg_class(s0);
                  enum pco_reg_class dcls = pco_ref_get_reg_class(w0);
                  if ((scls == PCO_REG_CLASS_TEMP || scls == PCO_REG_CLASS_SHARED ||
                       scls == PCO_REG_CLASS_COEFF || scls == PCO_REG_CLASS_CONST ||
                       scls == PCO_REG_CLASS_INTERN || scls == PCO_REG_CLASS_VTXIN) &&
                      (dcls == PCO_REG_CLASS_TEMP || dcls == PCO_REG_CLASS_INTERN) &&
                      compact_pair_add_ref(s0, temps, 1, &cg->r) &&
                      compact_pair_add_ref(w0, temps, 1, &cg->w)) {
                     cg->kind = COMPACT_PAIR_RW_ONLY;
                  }
               }
            }
         } else if (g->hdr.oporg == PCO_OPORG_P0_P1 && g->hdr.w0p && g->hdr.w1p &&
                    group_io_is(g->iss.is[4], PCO_IO_FT0) &&
                    group_io_is(g->iss.is[5], PCO_IO_FT1) &&
                    compact_pair_extract_op(g, 0, temps, &cg->ops[0]) &&
                    compact_pair_extract_op(g, 1, temps, &cg->ops[1])) {
            cg->kind = COMPACT_PAIR_DUAL;
            cg->r = compact_pair_rw_or(cg->ops[0].r, cg->ops[1].r);
            cg->w = compact_pair_rw_or(cg->ops[0].w, cg->ops[1].w);
         }
      }

      bool step_done = false;
      /* 0. Pack a single-phase scalar into an adjacent/windowed P0_P2 group's
       * free P1 slot (using MOVC W1 writeback). */
      for (unsigned i = 0; i < n && !step_done; ++i) {
         if (grps[i].kind != COMPACT_PAIR_SINGLE)
            continue;
         const struct compact_pair_op *opA = &grps[i].ops[0];
         if (!compact_pair_op_fits_phase(opA, 1))
            continue;
         /* Try pushing opA forward into a later P0_P2 group. */
         unsigned j_max = MIN2(n, i + MAX_WINDOW + 1);
         for (unsigned p = i + 1; p < j_max && !step_done; ++p) {
            if (grps[p].kind == COMPACT_PAIR_BARRIER)
               break;
            if (grps[p].kind != COMPACT_PAIR_P0_P2)
               continue;
            if (compact_pair_rw_overlap(opA->w, grps[p].r) ||
                compact_pair_rw_overlap(opA->w, grps[p].w) ||
                (opA->r.interns & grps[p].w.interns))
               continue;
            bool ok = true;
            for (unsigned k = i + 1; k < p && ok; ++k)
               ok = compact_pair_op_crosses_grp(opA, &grps[k], can_cross_wdf);
            if (!ok)
               continue;
            pco_igrp *dst_g = grps[p].igrp;
            compact_pair_place_op(dst_g, 1, opA);
            pco_instr *move = dst_g->instrs[PCO_OP_PHASE_2_MOV];
            pco_ref ft1 = pco_ref_io(PCO_IO_FT1);
            add_movc_writeback(dst_g, move, opA->dest, ft1, ft1);
            dst_g->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
            dst_g->hdr.oporg = PCO_OPORG_P0_P1_P2;
            dst_g->variant.hdr = pco_igrp_hdr_variant(dst_g);
            dst_g->variant.iss = pco_igrp_iss_variant(dst_g);
            list_del(&grps[i].igrp->link);
            ralloc_free(grps[i].igrp);
            step_done = true;
         }
         if (step_done)
            break;
         /* Try pulling opA backward into an earlier P0_P2 group. */
         unsigned p_min = i > MAX_WINDOW ? i - MAX_WINDOW : 0;
         for (int p = (int)i - 1; p >= (int)p_min && !step_done; --p) {
            if (grps[p].kind == COMPACT_PAIR_BARRIER)
               break;
            if (grps[p].kind != COMPACT_PAIR_P0_P2)
               continue;
            if (compact_pair_rw_overlap(grps[p].w, opA->r) ||
                compact_pair_rw_overlap(grps[p].w, opA->w) ||
                (grps[p].r.interns & opA->w.interns))
               continue;
            bool ok = true;
            for (unsigned k = (unsigned)p + 1; k < i && ok; ++k)
               ok = compact_pair_op_crosses_grp(opA, &grps[k], can_cross_wdf);
            if (!ok)
               continue;
            pco_igrp *dst_g = grps[p].igrp;
            compact_pair_place_op(dst_g, 1, opA);
            pco_instr *move = dst_g->instrs[PCO_OP_PHASE_2_MOV];
            pco_ref ft1 = pco_ref_io(PCO_IO_FT1);
            add_movc_writeback(dst_g, move, opA->dest, ft1, ft1);
            dst_g->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
            dst_g->hdr.oporg = PCO_OPORG_P0_P1_P2;
            dst_g->variant.hdr = pco_igrp_hdr_variant(dst_g);
            dst_g->variant.iss = pco_igrp_iss_variant(dst_g);
            list_del(&grps[i].igrp->link);
            ralloc_free(grps[i].igrp);
            step_done = true;
         }
      }

      for (unsigned i = 0; i < n && !step_done; ++i) {
         if (grps[i].kind != COMPACT_PAIR_SINGLE)
            continue;
         unsigned j_max = MIN2(n, i + MAX_WINDOW + 1);
         for (unsigned j = i + 1; j < j_max && !step_done; ++j) {
            if (grps[j].kind == COMPACT_PAIR_BARRIER)
               break;
            if (grps[j].kind != COMPACT_PAIR_SINGLE)
               continue;

            const struct compact_pair_op *opA = &grps[i].ops[0];
            const struct compact_pair_op *opB = &grps[j].ops[0];
            bool swap = false;

            /* 1. Direct pull (B -> A) or direct push (A -> B). */
            if (compact_pair_can_combine(opA, opB, &swap)) {
               bool pull_ok = true;
               for (unsigned k = i + 1; k < j && pull_ok; ++k)
                  pull_ok = compact_pair_op_crosses_grp(opB, &grps[k], can_cross_wdf);
               if (pull_ok) {
                  compact_pair_write_dual(grps[i].igrp, swap ? opB : opA,
                                          swap ? opA : opB);
                  list_del(&grps[j].igrp->link);
                  ralloc_free(grps[j].igrp);
                  step_done = true;
                  break;
               }
               bool push_ok = true;
               for (unsigned k = i + 1; k < j && push_ok; ++k)
                  push_ok = compact_pair_op_crosses_grp(opA, &grps[k], can_cross_wdf);
               if (push_ok) {
                  compact_pair_write_dual(grps[j].igrp, swap ? opB : opA,
                                          swap ? opA : opB);
                  list_del(&grps[i].igrp->link);
                  ralloc_free(grps[i].igrp);
                  step_done = true;
                  break;
               }
            }

            /* 2. 1-hop split: lift one phase of a dual group M in (i, j) up
             * into A, then merge M's remaining phase with B.
             */
            for (unsigned m = i + 1; m < j && !step_done; ++m) {
               if (grps[m].kind != COMPACT_PAIR_DUAL)
                  continue;
               for (unsigned p = 0; p < 2 && !step_done; ++p) {
                  const struct compact_pair_op *opM = &grps[m].ops[p];
                  const struct compact_pair_op *opRem = &grps[m].ops[1 - p];
                  bool swap1 = false, swap2 = false;
                  if (compact_pair_rw_overlap(opRem->r, opM->w) ||
                      !compact_pair_can_combine(opA, opM, &swap1) ||
                      !compact_pair_can_combine(opRem, opB, &swap2))
                     continue;
                  bool up_ok = true;
                  for (unsigned k = i + 1; k < m && up_ok; ++k)
                     up_ok = compact_pair_op_crosses_grp(opM, &grps[k], can_cross_wdf);
                  if (!up_ok)
                     continue;

                  bool pull_b_ok = true;
                  for (unsigned k = m + 1; k < j && pull_b_ok; ++k)
                     pull_b_ok = compact_pair_op_crosses_grp(opB, &grps[k], can_cross_wdf);
                  if (pull_b_ok) {
                     compact_pair_write_dual(grps[i].igrp, swap1 ? opM : opA,
                                             swap1 ? opA : opM);
                     compact_pair_write_dual(grps[m].igrp, swap2 ? opB : opRem,
                                             swap2 ? opRem : opB);
                     list_del(&grps[j].igrp->link);
                     ralloc_free(grps[j].igrp);
                     step_done = true;
                     break;
                  }
                  bool push_rem_ok = true;
                  for (unsigned k = m + 1; k < j && push_rem_ok; ++k)
                     push_rem_ok = compact_pair_op_crosses_grp(opRem, &grps[k], can_cross_wdf);
                  if (push_rem_ok) {
                     compact_pair_write_dual(grps[i].igrp, swap1 ? opM : opA,
                                             swap1 ? opA : opM);
                     compact_pair_write_dual(grps[j].igrp, swap2 ? opB : opRem,
                                             swap2 ? opRem : opB);
                     list_del(&grps[m].igrp->link);
                     ralloc_free(grps[m].igrp);
                     step_done = true;
                     break;
                  }
               }
            }
            if (step_done)
               break;

            /* 3. Bounded ripple-shift chain: A -> M_0 -> ... -> M_{k-1} -> B
             * where every intervening group in (i, j) is DUAL or WDF.
             */
            unsigned duals[MAX_CHAIN];
            unsigned nduals = 0;
            bool chain_only = true;
            for (unsigned k = i + 1; k < j; ++k) {
               if (grps[k].kind == COMPACT_PAIR_DUAL) {
                  if (nduals >= MAX_CHAIN) {
                     chain_only = false;
                     break;
                  }
                  duals[nduals++] = k;
               } else if (grps[k].kind != COMPACT_PAIR_WDF &&
                          grps[k].kind != COMPACT_PAIR_RW_ONLY &&
                          grps[k].kind != COMPACT_PAIR_P0_P2) {
                  chain_only = false;
                  break;
               }
            }
            if (!chain_only || nduals < 2)
               continue;

            /* Dry-run chain: pick one liftable phase from each M_t. */
            unsigned pick[MAX_CHAIN];
            bool swaps[MAX_CHAIN + 1];
            unsigned cur_pos = i;
            const struct compact_pair_op *cur_op = opA;
            bool chain_ok = true;
            for (unsigned t = 0; t < nduals; ++t) {
               unsigned m = duals[t];
               bool found = false;
               for (unsigned p = 0; p < 2; ++p) {
                  const struct compact_pair_op *cand = &grps[m].ops[p];
                  const struct compact_pair_op *rem = &grps[m].ops[1 - p];
                  bool sw = false;
                  if (compact_pair_rw_overlap(rem->r, cand->w) ||
                      !compact_pair_can_combine(cur_op, cand, &sw))
                     continue;
                  bool wdf_ok = true;
                  for (unsigned k = cur_pos + 1; k < m && wdf_ok; ++k)
                     wdf_ok = compact_pair_op_crosses_grp(cand, &grps[k], can_cross_wdf);
                  if (!wdf_ok)
                     continue;
                  pick[t] = p;
                  swaps[t] = sw;
                  cur_pos = m;
                  cur_op = &grps[m].ops[1 - p];
                  found = true;
                  break;
               }
               if (!found) {
                  chain_ok = false;
                  break;
               }
            }
            if (chain_ok) {
               bool sw_last = false;
               if (!compact_pair_can_combine(cur_op, opB, &sw_last))
                  chain_ok = false;
               for (unsigned k = cur_pos + 1; k < j && chain_ok; ++k)
                  chain_ok = compact_pair_op_crosses_grp(opB, &grps[k], can_cross_wdf);
               swaps[nduals] = sw_last;
            }
            if (!chain_ok)
               continue;

            /* Commit entire ripple-shift chain (strictly deletes group j). */
            unsigned dst_pos = i;
            const struct compact_pair_op *stay = opA;
            for (unsigned t = 0; t < nduals; ++t) {
               unsigned m = duals[t];
               const struct compact_pair_op *lifted = &grps[m].ops[pick[t]];
               compact_pair_write_dual(grps[dst_pos].igrp,
                                       swaps[t] ? lifted : stay,
                                       swaps[t] ? stay : lifted);
               dst_pos = m;
               stay = &grps[m].ops[1 - pick[t]];
            }
            compact_pair_write_dual(grps[dst_pos].igrp,
                                    swaps[nduals] ? opB : stay,
                                    swaps[nduals] ? stay : opB);
            list_del(&grps[j].igrp->link);
            ralloc_free(grps[j].igrp);
            step_done = true;
            break;
         }
      }

      if (!step_done)
         break;
      any_progress = true;
   }

   ralloc_free(grps);

   if (any_progress) {
      unsigned index = 0;
      pco_foreach_igrp_in_block (g, block)
         g->index = index++;
      recalculate_group_layout(block, offset_bytes);
   }
   return any_progress;
}

static bool post_ra_plain_copy(const pco_instr *instr)
{
   return instr && instr->op == PCO_OP_MBYP &&
          instr->num_dests == 1 && instr->num_srcs == 1 &&
          pco_instr_has_default_exec(instr) && pco_instr_get_rpt(instr) == 1 &&
          !pco_instr_get_olchk(instr) && !pco_instr_get_atom(instr) &&
          !pco_instr_get_end(instr) &&
          output_sat_temp(instr->dest[0], 1) &&
          output_sat_temp(instr->src[0], 1);
}

static bool post_ra_redirectable_alu(const pco_instr *instr)
{
   if (!instr || instr->num_dests != 1)
      return false;
   switch (instr->op) {
   case PCO_OP_FADD: case PCO_OP_FMUL: case PCO_OP_FMAD:
   case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG: case PCO_OP_FEXP:
   case PCO_OP_MIN: case PCO_OP_MAX:
   case PCO_OP_IADD32: case PCO_OP_IMUL32: case PCO_OP_IMADD32:
   case PCO_OP_BCMP: case PCO_OP_BCSEL: case PCO_OP_CSEL: case PCO_OP_ISNAN_CSEL:
      break;
   default:
      return false;
   }
   return pco_instr_has_default_exec(instr) &&
          (!pco_instr_has_rpt(instr) || pco_instr_get_rpt(instr) == 1) &&
          (!pco_instr_has_olchk(instr) || !pco_instr_get_olchk(instr)) &&
          (!pco_instr_has_atom(instr) || !pco_instr_get_atom(instr)) &&
          (!pco_instr_has_end(instr) || !pco_instr_get_end(instr)) &&
          output_sat_temp(instr->dest[0], 1);
}

static uint64_t post_ra_ref_temp_mask(pco_ref ref)
{
   if (!pco_ref_is_temp(ref))
      return 0;
   unsigned chans = pco_ref_get_chans(ref);
   if (ref.val >= 64 || chans == 0 || ref.val + chans > 64)
      return UINT64_MAX;
   return BITFIELD64_RANGE(ref.val, chans);
}

static bool post_ra_instr_async_or_indexed(const pco_instr *instr)
{
   if (instr->op == PCO_OP_SMP || instr->op == PCO_OP_ITRSMP ||
       instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP ||
       instr->op == PCO_OP_LD || instr->op == PCO_OP_ST32 ||
       instr->op == PCO_OP_ST32_REGBL || instr->op == PCO_OP_SPILL ||
       instr->op == PCO_OP_UNSPILL)
      return true;
   pco_foreach_instr_src (src, instr)
      if (pco_ref_is_drc(*src) ||
          (pco_ref_is_idx_reg(*src) && pco_ref_get_reg_class(*src) == PCO_REG_CLASS_TEMP))
         return true;
   pco_foreach_instr_dest (dst, instr)
      if (pco_ref_is_idx_reg(*dst) && pco_ref_get_reg_class(*dst) == PCO_REG_CLASS_TEMP)
         return true;
   return false;
}

/* Eliminate redundant post-RA register-to-register MBYP copies within basic
 * blocks (especially virtual-register copies around loops). Any temp read
 * before unconditional definition in any block is conservatively treated as
 * live across every block exit, guaranteeing soundness on arbitrary CFGs.
 */
static void eliminate_block_temp_copies(pco_func *func)
{
   pco_shader *shader = func->parent_shader;
   if (shader->is_internal || func->type != PCO_FUNC_TYPE_ENTRYPOINT ||
       !list_is_singular(&shader->funcs) || func->num_params ||
       !func->temps || func->temps > 64)
      return;

   /* Reject functions with indexed TEMP accesses. Async-touched temps are
    * pinned per-block because DRC operations never stay live across blocks. */
   pco_foreach_block_in_func (block, func) {
      pco_foreach_instr_in_block (instr, block) {
         pco_foreach_instr_src (src, instr)
            if (pco_ref_is_idx_reg(*src) && pco_ref_get_reg_class(*src) == PCO_REG_CLASS_TEMP)
               return;
         pco_foreach_instr_dest (dst, instr)
            if (pco_ref_is_idx_reg(*dst) && pco_ref_get_reg_class(*dst) == PCO_REG_CLASS_TEMP)
               return;
      }
   }

   bool changed;
   do {
      changed = false;
      /* Conservative cross-block live-out: union of upward-exposed temp uses
       * across all blocks in func (empty for single-block functions). */
      uint64_t live_out = 0;
      if (!list_is_singular(&func->body)) {
         pco_foreach_block_in_func (block, func) {
            uint64_t def = 0;
            pco_foreach_instr_in_block (instr, block) {
               pco_foreach_instr_src (src, instr)
                  live_out |= post_ra_ref_temp_mask(*src) & ~def;
               bool uncond = pco_instr_has_default_exec(instr) &&
                             !post_ra_instr_async_or_indexed(instr);
               if (uncond) {
                  pco_foreach_instr_dest (dst, instr)
                     def |= post_ra_ref_temp_mask(*dst);
               }
            }
         }
      }

      pco_foreach_block_in_func (block, func) {
         uint64_t pinned = 0;
         pco_foreach_instr_in_block (instr, block) {
            if (post_ra_instr_async_or_indexed(instr)) {
               pco_foreach_instr_src (src, instr)
                  pinned |= post_ra_ref_temp_mask(*src);
               pco_foreach_instr_dest (dst, instr)
                  pinned |= post_ra_ref_temp_mask(*dst);
            }
         }
         /* Pass 1: delete self-copies and forward-propagate MBYP rD, rS when
          * rD dies within this block without rS being clobbered. */
         pco_foreach_instr_in_block_safe (instr, block) {
            if (!post_ra_plain_copy(instr))
               continue;
            pco_ref dst = instr->dest[0], src = instr->src[0];
            if (dst.val == src.val) {
               pco_instr_delete(instr);
               changed = true;
               continue;
            }
            uint64_t dst_bit = BITFIELD64_BIT(dst.val);
            uint64_t src_bit = BITFIELD64_BIT(src.val);
            if ((dst_bit | src_bit) & pinned)
               continue;
            if (pco_map_reg_index_bits(src) > 8)
               continue;

            bool can_prop = true;
            bool killed = false;
            pco_instr *last_user = NULL;
            for (pco_instr *cur = pco_next_instr(instr);
                 cur && cur->parent_block == block;
                 cur = pco_next_instr(cur)) {
               bool reads_dst = false;
               pco_foreach_instr_src (psrc, cur) {
                  uint64_t m = post_ra_ref_temp_mask(*psrc);
                  if (m & dst_bit) {
                     /* Reject multi-channel vector spans or repeated accesses. */
                     if (pco_ref_get_chans(*psrc) != 1 || pco_ref_get_bits(*psrc) != 32 ||
                         (pco_instr_has_rpt(cur) && pco_instr_get_rpt(cur) != 1) ||
                         post_ra_instr_async_or_indexed(cur)) {
                        can_prop = false;
                        break;
                     }
                     reads_dst = true;
                  }
               }
               if (!can_prop)
                  break;
               if (reads_dst)
                  last_user = cur;

               uint64_t wmask = 0;
               pco_foreach_instr_dest (pdst, cur)
                  wmask |= post_ra_ref_temp_mask(*pdst);
               bool uncond = pco_instr_has_default_exec(cur) &&
                             !post_ra_instr_async_or_indexed(cur);
               if (wmask & dst_bit) {
                  if (uncond) {
                     killed = true;
                     break;
                  }
                  can_prop = false;
                  break;
               }
               if (wmask & src_bit) {
                  /* rS overwritten while rD may still be read later. */
                  can_prop = false;
                  break;
               }
            }
            if (!can_prop)
               continue;
            if (!killed && (live_out & dst_bit))
               continue;

            if (last_user) {
               for (pco_instr *cur = pco_next_instr(instr);
                    cur && cur->parent_block == block;
                    cur = pco_next_instr(cur)) {
                  pco_foreach_instr_src (psrc, cur) {
                     if (pco_ref_is_temp(*psrc) && pco_ref_get_chans(*psrc) == 1 &&
                         psrc->val == dst.val)
                        psrc->val = src.val;
                  }
                  if (cur == last_user)
                     break;
               }
            }
            pco_instr_delete(instr);
            changed = true;
         }

         /* Pass 2: redirect plain ALU rD, ... immediately followed by MBYP rT, rD
          * to write rT directly when rD is dead after the MBYP. */
         pco_foreach_instr_in_block_safe (copy, block) {
            if (!post_ra_plain_copy(copy))
               continue;
            pco_instr *instr = pco_prev_instr(copy);
            if (!instr || instr->parent_block != block || !post_ra_redirectable_alu(instr))
               continue;
            pco_ref dst = instr->dest[0], target = copy->dest[0];
            if (copy->src[0].val != dst.val)
               continue;
            uint64_t dst_bit = BITFIELD64_BIT(dst.val);
            uint64_t tgt_bit = BITFIELD64_BIT(target.val);
            if ((dst_bit | tgt_bit) & pinned)
               continue;
            if (pco_map_reg_index_bits(target) > 11)
               continue;

            bool dead_after = true;
            bool killed = false;
            for (pco_instr *cur = pco_next_instr(copy);
                 cur && cur->parent_block == block;
                 cur = pco_next_instr(cur)) {
               uint64_t rmask = 0;
               pco_foreach_instr_src (psrc, cur)
                  rmask |= post_ra_ref_temp_mask(*psrc);
               if (rmask & dst_bit) {
                  dead_after = false;
                  break;
               }
               uint64_t wmask = 0;
               pco_foreach_instr_dest (pdst, cur)
                  wmask |= post_ra_ref_temp_mask(*pdst);
               if (pco_instr_has_default_exec(cur) &&
                   !post_ra_instr_async_or_indexed(cur) && (wmask & dst_bit)) {
                  killed = true;
                  break;
               }
            }
            if (!dead_after || (!killed && (live_out & dst_bit)))
               continue;

            instr->dest[0].val = target.val;
            pco_instr_delete(copy);
            changed = true;
         }
      }
   } while (changed);
}

/* For terminal pixel-output blend sequences:
 *   unpck.rpt4 rDst..rDst+3, po0
 *   ... (blend math producing rOut..rOut+3 while consuming rDst..rDst+3) ...
 *   pck.rpt4.end po0, rOut..rOut+3
 * when rDst..rDst+3 and rOut..rOut+3 are disjoint (dst_base < out_base) and
 * each channel c of rDst is never read after rOut+c is first written, blend
 * in-place into rDst..rDst+3 and shrink func->temps (reclaiming a full 4-reg
 * USRM allocation bucket when rOut..rOut+3 were the highest registers).
 */
static bool reuse_terminal_unpck_dests(pco_func *func, pco_igrp *pack,
                                       unsigned *offset_bytes)
{
   pco_shader *shader = func->parent_shader;
   if (!pack || shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !list_is_singular(&shader->funcs) || func->num_params ||
       shader->data.common.spilled_temps || func->temps <= 4 ||
       func->temps > 64 || func->temps != shader->data.common.temps)
      return false;

   if (pack->hdr.alutype != PCO_ALUTYPE_MAIN || pack->hdr.rpt != 4 ||
       !pack->hdr.end || pack->hdr.cc != PCO_CC_E1_ZX || pack->hdr.atom ||
       !pack->instrs[PCO_OP_PHASE_2_PCK] ||
       pack->instrs[PCO_OP_PHASE_2_PCK]->op != PCO_OP_PCK ||
       pack->instrs[PCO_OP_PHASE_0] || pack->instrs[PCO_OP_PHASE_1] ||
       pack->instrs[PCO_OP_PHASE_2_TST] || pack->instrs[PCO_OP_PHASE_2_MOV] ||
       pack->instrs[PCO_OP_PHASE_BACKEND] ||
       !pco_ref_is_reg(pack->dests.w[0]) ||
       pco_ref_get_reg_class(pack->dests.w[0]) != PCO_REG_CLASS_PIXOUT ||
       !pco_ref_is_null(pack->dests.w[1]) ||
       !pco_ref_is_temp(pack->srcs.s[2]) || pco_ref_is_idx_reg(pack->srcs.s[2]) ||
       pco_ref_get_chans(pack->srcs.s[2]) != 4)
      return false;

   for (unsigned s = 0; s < ARRAY_SIZE(pack->srcs.s); ++s) {
      if (s != 2 && !pco_ref_is_null(pack->srcs.s[s]))
         return false;
   }

   pco_block *block = pack->parent_block;
   pco_igrp *unpck = NULL;
   unsigned steps = 0;
   for (pco_igrp *g = pco_prev_igrp(pack);
        g && g->parent_block == block && steps < 12;
        g = pco_prev_igrp(g), ++steps) {
      if (g->hdr.alutype != PCO_ALUTYPE_MAIN || g->hdr.cc != PCO_CC_E1_ZX ||
          g->hdr.end || g->hdr.atom || g->instrs[PCO_OP_PHASE_BACKEND])
         break;
      pco_instr *p0 = g->instrs[PCO_OP_PHASE_0];
      if (p0 && p0->op == PCO_OP_UNPCK) {
         if (g->hdr.rpt == 4 && !g->instrs[PCO_OP_PHASE_1] &&
             !g->instrs[PCO_OP_PHASE_2_TST] && !g->instrs[PCO_OP_PHASE_2_PCK] &&
             !g->instrs[PCO_OP_PHASE_2_MOV] &&
             pco_ref_is_temp(g->dests.w[0]) && !pco_ref_is_idx_reg(g->dests.w[0]) &&
             pco_ref_get_chans(g->dests.w[0]) == 4 &&
             pco_ref_is_null(g->dests.w[1]) &&
             pco_ref_is_reg(g->srcs.s[0]) &&
             pco_ref_get_reg_class(g->srcs.s[0]) == PCO_REG_CLASS_PIXOUT)
            unpck = g;
         break;
      }
      if (g->hdr.rpt != 1 || g->hdr.olchk)
         break;
   }
   if (!unpck)
      return false;

   unsigned dst_base = unpck->dests.w[0].val;
   unsigned out_base = pack->srcs.s[2].val;
   if (dst_base + 4 > out_base)
      return false;

   /* Reject if any instruction in func uses indexed TEMP registers. */
   pco_foreach_block_in_func (blk, func) {
      pco_foreach_igrp_in_block (g, blk) {
         for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
            if (pco_ref_is_idx_reg(g->srcs.s[s]))
               return false;
         for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d)
            if (pco_ref_is_idx_reg(g->dests.w[d]))
               return false;
      }
   }

   int last_dst_read[4] = {-1, -1, -1, -1};
   int first_out_write[4] = {-1, -1, -1, -1};
   bool written[4] = {false, false, false, false};
   int idx = 0;
   for (pco_igrp *g = pco_next_igrp(unpck); g != pack; g = pco_next_igrp(g), ++idx) {
      /* Ensure no phase instr holds a direct TEMP operand outside s[]/w[]. */
      pco_foreach_phase_in_igrp (g, phase) {
         pco_instr *op = g->instrs[phase];
         pco_foreach_instr_src (s, op)
            if (pco_ref_is_temp(*s))
               return false;
         pco_foreach_instr_dest (d, op)
            if (pco_ref_is_temp(*d))
               return false;
      }
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
         pco_ref r = g->srcs.s[s];
         if (!pco_ref_is_temp(r))
            continue;
         unsigned ch = pco_ref_get_chans(r);
         for (unsigned k = 0; k < ch; ++k) {
            unsigned v = r.val + k;
            if (v >= dst_base && v < dst_base + 4) {
               unsigned c = v - dst_base;
               if (written[c])
                  return false;
               last_dst_read[c] = idx;
            } else if (v >= out_base && v < out_base + 4) {
               unsigned c = v - out_base;
               if (!written[c] || ch != 1)
                  return false;
               pco_ref mapped = r;
               mapped.val = dst_base + c;
               if (!ref_src_map_valid(mapped, PCO_IO_S0 + s, NULL))
                  return false;
            }
         }
      }
      for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d) {
         pco_ref r = g->dests.w[d];
         if (!pco_ref_is_temp(r))
            continue;
         unsigned ch = pco_ref_get_chans(r);
         for (unsigned k = 0; k < ch; ++k) {
            unsigned v = r.val + k;
            if (v >= dst_base && v < dst_base + 4)
               return false;
            if (v >= out_base && v < out_base + 4) {
               if (ch != 1)
                  return false;
               unsigned c = v - out_base;
               if (first_out_write[c] < 0)
                  first_out_write[c] = idx;
               written[c] = true;
            }
         }
      }
   }

   for (unsigned c = 0; c < 4; ++c) {
      if (!written[c] || last_dst_read[c] > first_out_write[c])
         return false;
   }

   for (pco_igrp *g = pco_next_igrp(unpck); g != pack; g = pco_next_igrp(g)) {
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
         pco_ref *r = &g->srcs.s[s];
         if (pco_ref_is_temp(*r) && r->val >= out_base && r->val < out_base + 4)
            r->val = dst_base + (r->val - out_base);
      }
      for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d) {
         pco_ref *r = &g->dests.w[d];
         if (pco_ref_is_temp(*r) && r->val >= out_base && r->val < out_base + 4)
            r->val = dst_base + (r->val - out_base);
      }
   }
   pack->srcs.s[2].val = dst_base;
   recalculate_group_layout(block, offset_bytes);

   unsigned max_temp = 0;
   pco_foreach_block_in_func (blk, func) {
      pco_foreach_igrp_in_block (g, blk) {
         unsigned rpt = g->hdr.alutype == PCO_ALUTYPE_CONTROL ? 1u : MAX2(g->hdr.rpt, 1u);
         pco_instr *be = g->hdr.alutype == PCO_ALUTYPE_MAIN ? g->instrs[PCO_OP_PHASE_BACKEND] : NULL;
         pco_instr *ctrl = g->hdr.alutype == PCO_ALUTYPE_CONTROL ? g->instrs[PCO_OP_PHASE_CTRL] : NULL;
         if (be && be->op != PCO_OP_SMP &&
             be->op != PCO_OP_UVSW_WRITE &&
             be->op != PCO_OP_UVSW_EMIT_ENDTASK &&
             be->op != PCO_OP_UVSW_WRITE_EMIT_ENDTASK)
            return true;
         for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
            pco_ref r = g->srcs.s[s];
            if (!pco_ref_is_temp(r))
               continue;
            unsigned w = pco_ref_get_chans(r);
            if (be && be->op == PCO_OP_SMP && s == 4 && pco_ref_is_imm(be->src[5]))
               w = MAX2(w, pco_ref_get_imm(be->src[5]));
            if (rpt > 1 && !(g->instrs[PCO_OP_PHASE_0] &&
                             g->instrs[PCO_OP_PHASE_0]->op == PCO_OP_UNPCK))
               w = MAX2(w, rpt);
            max_temp = MAX2(max_temp, r.val + w);
         }
         for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d) {
            pco_ref r = g->dests.w[d];
            if (!pco_ref_is_temp(r))
               continue;
            unsigned w = MAX2(pco_ref_get_chans(r), rpt);
            max_temp = MAX2(max_temp, r.val + w);
         }
         if (ctrl) {
            unsigned d_width = 0;
            if ((ctrl->op == PCO_OP_DITR || ctrl->op == PCO_OP_DITRP) &&
                pco_ref_is_imm(ctrl->src[ctrl->op == PCO_OP_DITR ? 2 : 3]))
               d_width = pco_ref_get_imm(ctrl->src[ctrl->op == PCO_OP_DITR ? 2 : 3]);
            else if (ctrl->op == PCO_OP_ITRSMP && pco_ref_is_imm(ctrl->src[5]))
               d_width = pco_ref_get_imm(ctrl->src[5]);
            else if (ctrl->op != PCO_OP_WDF && !pco_op_info[ctrl->op].has_target_cf_node &&
                     ctrl->op != PCO_OP_BR_NEXT && ctrl->op != PCO_OP_NOP &&
                     ctrl->op != PCO_OP_CNDST && ctrl->op != PCO_OP_CNDEF &&
                     ctrl->op != PCO_OP_CNDSM && ctrl->op != PCO_OP_CNDLT &&
                     ctrl->op != PCO_OP_CNDEND)
               return true;
            pco_foreach_instr_src (s, ctrl)
               if (pco_ref_is_temp(*s))
                  max_temp = MAX2(max_temp, s->val + pco_ref_get_chans(*s));
            pco_foreach_instr_dest (d, ctrl)
               if (pco_ref_is_temp(*d))
                  max_temp = MAX2(max_temp, d->val + MAX2(pco_ref_get_chans(*d), d_width));
         } else {
            pco_foreach_phase_in_igrp (g, phase) {
               pco_instr *op = g->instrs[phase];
               pco_foreach_instr_src (s, op)
                  if (pco_ref_is_temp(*s))
                     max_temp = MAX2(max_temp, s->val + MAX2(pco_ref_get_chans(*s), rpt));
               pco_foreach_instr_dest (d, op)
                  if (pco_ref_is_temp(*d))
                     max_temp = MAX2(max_temp, d->val + MAX2(pco_ref_get_chans(*d), rpt));
            }
         }
      }
   }
   if (max_temp > 0 && max_temp < func->temps)
      func->temps = shader->data.common.temps = max_temp;
   return true;
}

static uint64_t igrp_temp_access_mask(const pco_igrp *g, bool writes, bool *unknown_op)
{
   uint64_t mask = 0;
   unsigned rpt = g->hdr.alutype == PCO_ALUTYPE_CONTROL ? 1u : MAX2(g->hdr.rpt, 1u);
   const pco_instr *be = g->hdr.alutype == PCO_ALUTYPE_MAIN ? g->instrs[PCO_OP_PHASE_BACKEND] : NULL;
   const pco_instr *ctrl = g->hdr.alutype == PCO_ALUTYPE_CONTROL ? g->instrs[PCO_OP_PHASE_CTRL] : NULL;

   if (be && be->op != PCO_OP_SMP &&
       be->op != PCO_OP_UVSW_WRITE &&
       be->op != PCO_OP_UVSW_EMIT_ENDTASK &&
       be->op != PCO_OP_UVSW_WRITE_EMIT_ENDTASK) {
      if (unknown_op)
         *unknown_op = true;
      return ~UINT64_C(0);
   }

   if (!writes) {
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
         pco_ref r = g->srcs.s[s];
         if (pco_ref_is_idx_reg(r)) {
            if (unknown_op)
               *unknown_op = true;
            return ~UINT64_C(0);
         }
         if (!pco_ref_is_temp(r))
            continue;
         if (be && be->op == PCO_OP_SMP && s == 4)
            continue; /* SMP destination is encoded in s[4]. */
         unsigned w = pco_ref_get_chans(r);
         if (rpt > 1 && !(g->instrs[PCO_OP_PHASE_0] &&
                          g->instrs[PCO_OP_PHASE_0]->op == PCO_OP_UNPCK))
            w = MAX2(w, rpt);
         if (r.val < 64 && w <= 64 - r.val)
            mask |= BITFIELD64_RANGE(r.val, w);
      }
      if (ctrl) {
         pco_foreach_instr_src (s, ctrl) {
            if (pco_ref_is_idx_reg(*s)) {
               if (unknown_op)
                  *unknown_op = true;
               return ~UINT64_C(0);
            }
            if (pco_ref_is_temp(*s)) {
               unsigned w = pco_ref_get_chans(*s);
               if (s->val < 64 && w <= 64 - s->val)
                  mask |= BITFIELD64_RANGE(s->val, w);
            }
         }
      }
   } else {
      for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d) {
         pco_ref r = g->dests.w[d];
         if (pco_ref_is_idx_reg(r)) {
            if (unknown_op)
               *unknown_op = true;
            return ~UINT64_C(0);
         }
         if (!pco_ref_is_temp(r))
            continue;
         unsigned w = MAX2(pco_ref_get_chans(r), rpt);
         if (r.val < 64 && w <= 64 - r.val)
            mask |= BITFIELD64_RANGE(r.val, w);
      }
      if (be && be->op == PCO_OP_SMP && pco_ref_is_temp(g->srcs.s[4])) {
         pco_ref r = g->srcs.s[4];
         unsigned w = pco_ref_get_chans(r);
         if (pco_ref_is_imm(be->src[5]))
            w = MAX2(w, pco_ref_get_imm(be->src[5]));
         if (r.val < 64 && w <= 64 - r.val)
            mask |= BITFIELD64_RANGE(r.val, w);
      }
      if (ctrl) {
         unsigned d_width = 0;
         if ((ctrl->op == PCO_OP_DITR || ctrl->op == PCO_OP_DITRP) &&
             pco_ref_is_imm(ctrl->src[ctrl->op == PCO_OP_DITR ? 2 : 3]))
            d_width = pco_ref_get_imm(ctrl->src[ctrl->op == PCO_OP_DITR ? 2 : 3]);
         else if (ctrl->op == PCO_OP_ITRSMP && pco_ref_is_imm(ctrl->src[5]))
            d_width = pco_ref_get_imm(ctrl->src[5]);
         else if (ctrl->op != PCO_OP_WDF && !pco_op_info[ctrl->op].has_target_cf_node &&
                  ctrl->op != PCO_OP_BR_NEXT && ctrl->op != PCO_OP_NOP &&
                  ctrl->op != PCO_OP_CNDST && ctrl->op != PCO_OP_CNDEF &&
                  ctrl->op != PCO_OP_CNDSM && ctrl->op != PCO_OP_CNDLT &&
                  ctrl->op != PCO_OP_CNDEND) {
            if (unknown_op)
               *unknown_op = true;
            return ~UINT64_C(0);
         }
         pco_foreach_instr_dest (d, ctrl) {
            if (pco_ref_is_idx_reg(*d)) {
               if (unknown_op)
                  *unknown_op = true;
               return ~UINT64_C(0);
            }
            if (pco_ref_is_temp(*d)) {
               unsigned w = MAX2(pco_ref_get_chans(*d), d_width);
               if (d->val < 64 && w <= 64 - d->val)
                  mask |= BITFIELD64_RANGE(d->val, w);
            }
         }
      }
   }
   return mask;
}

/* Coalesce 4 scalar if-output registers feeding a terminal copy-sequence +
 * pck.rpt4.end into a contiguous 4-register span (preferring the contiguous
 * pre-if source span when available), eliminating redundant pre-if and post-if
 * copies, dropping dead duplicate writebacks in then_body so trailing ops can
 * pair, and compacting the cndst/cndend mask temp to reclaim a USRM bucket.
 */
static bool coalesce_terminal_if_pack(pco_func *func, unsigned func_start_offset,
                                      unsigned *offset_bytes, pco_igrp **last_igrp)
{
   pco_shader *shader = func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !list_is_singular(&shader->funcs) || func->num_params ||
       shader->data.common.spilled_temps || func->temps <= 4 ||
       func->temps > 64 || func->temps != shader->data.common.temps)
      return false;

   /* Require top-level structure: B_pre -> if(then_only) -> B_end. */
   unsigned top_count = 0;
   pco_cf_node *top_nodes[3] = {NULL, NULL, NULL};
   pco_foreach_cf_node_in_func (node, func) {
      if (top_count >= 3)
         return false;
      top_nodes[top_count++] = node;
   }
   if (top_count != 3 ||
       top_nodes[0]->type != PCO_CF_NODE_TYPE_BLOCK ||
       top_nodes[1]->type != PCO_CF_NODE_TYPE_IF ||
       top_nodes[2]->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;

   pco_block *b_pre = pco_cf_node_as_block(top_nodes[0]);
   pco_if *pif = pco_cf_node_as_if(top_nodes[1]);
   pco_block *b_end = pco_cf_node_as_block(top_nodes[2]);
   if (!list_is_singular(&pif->prologue) || !list_is_singular(&pif->then_body) ||
       !list_is_empty(&pif->interlogue) || !list_is_empty(&pif->else_body) ||
       !list_is_singular(&pif->epilogue))
      return false;

   pco_cf_node *pro_n = pco_cf_node_head(&pif->prologue);
   pco_cf_node *then_n = pco_cf_node_head(&pif->then_body);
   pco_cf_node *epi_n = pco_cf_node_head(&pif->epilogue);
   if (pro_n->type != PCO_CF_NODE_TYPE_BLOCK ||
       then_n->type != PCO_CF_NODE_TYPE_BLOCK ||
       epi_n->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;

   pco_block *b_pro = pco_cf_node_as_block(pro_n);
   pco_block *b_then = pco_cf_node_as_block(then_n);
   pco_block *b_epi = pco_cf_node_as_block(epi_n);

   /* Check B_end: scalar copy groups into out_regs[0..n_chans-1] followed by
    * pck.rpt4.end (contiguous rOut..rOut+3), f16sop.rgba.var_alpha.end (4 ch),
    * or f16sop.rgba.end (3 ch RGB + constant alpha=1.0). */
   pco_igrp *pack = pco_last_igrp(b_end);
   if (!pack || pack->hdr.alutype != PCO_ALUTYPE_MAIN ||
       !pack->hdr.end || pack->hdr.cc != PCO_CC_E1_ZX || pack->hdr.atom ||
       pack->instrs[PCO_OP_PHASE_1] || pack->instrs[PCO_OP_PHASE_2_TST] ||
       pack->instrs[PCO_OP_PHASE_2_MOV] || pack->instrs[PCO_OP_PHASE_BACKEND])
      return false;
   bool is_pck = pack->hdr.rpt == 4 &&
                 !pack->instrs[PCO_OP_PHASE_0] &&
                 pack->instrs[PCO_OP_PHASE_2_PCK] &&
                 pack->instrs[PCO_OP_PHASE_2_PCK]->op == PCO_OP_PCK &&
                 pco_ref_is_reg(pack->dests.w[0]) &&
                 pco_ref_get_reg_class(pack->dests.w[0]) == PCO_REG_CLASS_PIXOUT &&
                 pco_ref_is_null(pack->dests.w[1]) &&
                 pco_ref_is_temp(pack->srcs.s[2]) && !pco_ref_is_idx_reg(pack->srcs.s[2]) &&
                 pco_ref_get_chans(pack->srcs.s[2]) == 4;
   bool is_f16sop4 = pack->hdr.rpt == 1 &&
                     pack->instrs[PCO_OP_PHASE_0] &&
                     pack->instrs[PCO_OP_PHASE_0]->op == PCO_OP_F16SOP_RGBA_VAR_ALPHA &&
                     !pack->instrs[PCO_OP_PHASE_2_PCK] &&
                     pco_ref_is_reg(pack->dests.w[0]) &&
                     pco_ref_get_reg_class(pack->dests.w[0]) == PCO_REG_CLASS_PIXOUT &&
                     pco_ref_is_reg(pack->dests.w[1]) &&
                     pco_ref_get_reg_class(pack->dests.w[1]) == PCO_REG_CLASS_PIXOUT &&
                     output_sat_temp(pack->srcs.s[0], 1) &&
                     output_sat_temp(pack->srcs.s[1], 1) &&
                     output_sat_temp(pack->srcs.s[2], 1) &&
                     output_sat_temp(pack->srcs.s[3], 1);
   bool is_f16sop3 = pack->hdr.rpt == 1 &&
                     pack->instrs[PCO_OP_PHASE_0] &&
                     pack->instrs[PCO_OP_PHASE_0]->op == PCO_OP_F16SOP_RGBA &&
                     !pack->instrs[PCO_OP_PHASE_2_PCK] &&
                     pco_ref_is_reg(pack->dests.w[0]) &&
                     pco_ref_get_reg_class(pack->dests.w[0]) == PCO_REG_CLASS_PIXOUT &&
                     pco_ref_is_reg(pack->dests.w[1]) &&
                     pco_ref_get_reg_class(pack->dests.w[1]) == PCO_REG_CLASS_PIXOUT &&
                     output_sat_temp(pack->srcs.s[0], 1) &&
                     pco_refs_are_equal(pack->srcs.s[1], pco_fone, true) &&
                     output_sat_temp(pack->srcs.s[2], 1) &&
                     output_sat_temp(pack->srcs.s[3], 1);
   bool is_f16sop = is_f16sop4 || is_f16sop3;
   if (!is_pck && !is_f16sop)
      return false;
   if (is_pck) {
      for (unsigned s = 0; s < ARRAY_SIZE(pack->srcs.s); ++s) {
         if (s != 2 && !pco_ref_is_null(pack->srcs.s[s]))
            return false;
      }
   } else {
      for (unsigned s = 4; s < ARRAY_SIZE(pack->srcs.s); ++s) {
         if (!pco_ref_is_null(pack->srcs.s[s]))
            return false;
      }
   }

   unsigned n_chans = is_f16sop3 ? 3u : 4u;
   unsigned out_regs[4] = {0, 0, 0, 0};
   if (is_pck) {
      unsigned out_base = pack->srcs.s[2].val;
      for (unsigned c = 0; c < 4; ++c)
         out_regs[c] = out_base + c;
   } else {
      out_regs[0] = pack->srcs.s[2].val; /* R */
      out_regs[1] = pack->srcs.s[3].val; /* G */
      out_regs[2] = pack->srcs.s[0].val; /* B */
      if (n_chans == 4)
         out_regs[3] = pack->srcs.s[1].val; /* A */
   }
   uint64_t out_mask = 0;
   for (unsigned c = 0; c < n_chans; ++c) {
      if (out_regs[c] >= 64)
         return false;
      out_mask |= BITFIELD64_BIT(out_regs[c]);
   }
   if (util_bitcount64(out_mask) != n_chans)
      return false;

   unsigned vreg[4] = {UINT_MAX, UINT_MAX, UINT_MAX, UINT_MAX};
   unsigned copy_count = 0;
   pco_foreach_igrp_in_block (g, b_end) {
      if (g == pack)
         break;
      ++copy_count;
      unsigned halves = 0;
      if (pco_single_copy_group(g, func->temps))
         halves = 1;
      else if (plain_copy_pair_group(g, func->temps))
         halves = 2;
      else
         return false;
      for (unsigned p = 0; p < halves; ++p) {
         pco_ref dst = g->dests.w[p];
         pco_ref src = g->srcs.s[p ? 3 : 0];
         if (!output_sat_temp(dst, 1) || !output_sat_temp(src, 1))
            return false;
         if (src.val >= 64 || (out_mask & BITFIELD64_BIT(src.val)))
            return false;
         int c_found = -1;
         for (unsigned c = 0; c < n_chans; ++c) {
            if (dst.val == out_regs[c]) {
               c_found = (int)c;
               break;
            }
         }
         if (c_found < 0 || vreg[c_found] != UINT_MAX)
            return false;
         vreg[c_found] = src.val;
      }
   }
   if (!copy_count) {
      if (!is_f16sop)
         return false;
      for (unsigned c = 0; c < n_chans; ++c)
         vreg[c] = out_regs[c];
   }
   uint64_t v_mask = 0;
   for (unsigned c = 0; c < n_chans; ++c) {
      if (vreg[c] == UINT_MAX)
         return false;
      v_mask |= BITFIELD64_BIT(vreg[c]);
   }
   if (util_bitcount64(v_mask) != n_chans)
      return false;

   /* Reject unknown/indexed ops across func and verify B_pro / B_epi only touch
    * a single execution-mask temp (disjoint from v_mask). */
   bool unknown_op = false;
   uint64_t cnd_mask = 0;
   pco_block *ctrl_blks[2] = {b_pro, b_epi};
   for (unsigned bi = 0; bi < 2; ++bi) {
      pco_foreach_igrp_in_block (g, ctrl_blks[bi]) {
         if (g->hdr.alutype != PCO_ALUTYPE_CONTROL)
            return false;
         uint64_t rm = igrp_temp_access_mask(g, false, &unknown_op);
         uint64_t wm = igrp_temp_access_mask(g, true, &unknown_op);
         if (unknown_op)
            return false;
         cnd_mask |= rm | wm;
      }
   }
   if (cnd_mask & v_mask)
      return false;

   /* Scan B_then: every group must be active-lane predicated (cc == E1_ZX),
    * must never read v_mask, and must write each vreg[c] as a scalar w0/w1. */
   enum { MAX_THEN_GRPS = 128 };
   pco_igrp *then_grps[MAX_THEN_GRPS];
   uint64_t then_r[MAX_THEN_GRPS];
   uint64_t then_w[MAX_THEN_GRPS];
   unsigned n_then = 0;
   int then_v_write[4] = {-1, -1, -1, -1};

   pco_foreach_igrp_in_block (g, b_then) {
      if (n_then >= MAX_THEN_GRPS)
         return false;
      bool is_wdf = g->hdr.alutype == PCO_ALUTYPE_CONTROL &&
                    g->instrs[PCO_OP_PHASE_CTRL] &&
                    g->instrs[PCO_OP_PHASE_CTRL]->op == PCO_OP_WDF &&
                    !g->hdr.atom && !g->hdr.end;
      if (!is_wdf && (g->hdr.alutype != PCO_ALUTYPE_MAIN || g->hdr.cc != PCO_CC_E1_ZX ||
                      g->hdr.atom || g->hdr.end))
         return false;
      uint64_t rm = igrp_temp_access_mask(g, false, &unknown_op);
      uint64_t wm = igrp_temp_access_mask(g, true, &unknown_op);
      if (unknown_op || (rm & v_mask))
         return false;
      if (wm & v_mask) {
         if (g->hdr.rpt != 1 || g->instrs[PCO_OP_PHASE_BACKEND])
            return false;
         for (unsigned c = 0; c < n_chans; ++c) {
            if (!(wm & BITFIELD64_BIT(vreg[c])))
               continue;
            bool found_w = false;
            for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d) {
               if (output_sat_temp(g->dests.w[d], 1) && g->dests.w[d].val == vreg[c])
                  found_w = true;
            }
            if (!found_w || then_v_write[c] >= 0)
               return false;
            then_v_write[c] = (int)n_then;
         }
      }
      then_grps[n_then] = g;
      then_r[n_then] = rm;
      then_w[n_then] = wm;
      ++n_then;
   }
   for (unsigned c = 0; c < n_chans; ++c) {
      if (then_v_write[c] < 0)
         return false;
   }

   /* Scan B_pre: find trailing copy window initializing v[0..3] (possibly
    * followed by 1 branch-condition test group that doesn't touch v_mask). */
   pco_igrp *pre_tail = pco_last_igrp(b_pre);
   if (!pre_tail)
      return false;
   pco_igrp *pre_cond = NULL;
   if (pre_tail->hdr.alutype == PCO_ALUTYPE_MAIN &&
       pre_tail->instrs[PCO_OP_PHASE_2_TST] &&
       !pre_tail->hdr.w0p && !pre_tail->hdr.w1p) {
      uint64_t rm = igrp_temp_access_mask(pre_tail, false, &unknown_op);
      uint64_t wm = igrp_temp_access_mask(pre_tail, true, &unknown_op);
      if (unknown_op || ((rm | wm) & v_mask))
         return false;
      pre_cond = pre_tail;
      pre_tail = pco_prev_igrp(pre_tail);
   }

   pco_igrp *init_grps[4];
   unsigned n_init_grps = 0;
   pco_ref init_src[4];
   bool init_found[4] = {false, false, false, false};
   for (pco_igrp *g = pre_tail; g && g->parent_block == b_pre && n_init_grps < 4;
        g = pco_prev_igrp(g)) {
      unsigned halves = 0;
      if (pco_single_copy_group(g, func->temps))
         halves = 1;
      else if (plain_copy_pair_group(g, func->temps))
         halves = 2;
      else
         break;

      bool all_in_v = true;
      for (unsigned p = 0; p < halves; ++p) {
         if (!(v_mask & BITFIELD64_BIT(g->dests.w[p].val)))
            all_in_v = false;
      }
      if (!all_in_v)
         break;
      for (unsigned p = 0; p < halves; ++p) {
         for (unsigned c = 0; c < n_chans; ++c) {
            if (g->dests.w[p].val == vreg[c]) {
               if (init_found[c])
                  return false;
               init_found[c] = true;
               init_src[c] = g->srcs.s[p ? 3 : 0];
            }
         }
      }
      init_grps[n_init_grps++] = g;
      bool all_init = true;
      for (unsigned c = 0; c < n_chans; ++c)
         all_init &= init_found[c];
      if (all_init)
         break;
   }
   for (unsigned c = 0; c < n_chans; ++c) {
      if (!init_found[c])
         return false;
   }

   /* Verify v_mask is never touched anywhere earlier in B_pre. */
   pco_igrp *first_init = init_grps[n_init_grps - 1];
   for (pco_igrp *g = pco_first_igrp(b_pre); g && g != first_init; g = pco_next_igrp(g)) {
      uint64_t rm = igrp_temp_access_mask(g, false, &unknown_op);
      uint64_t wm = igrp_temp_access_mask(g, true, &unknown_op);
      if (unknown_op || ((rm | wm) & v_mask))
         return false;
   }

   /* Choose target register set target_regs[0..n_chans-1]:
    *   - For f16sop, prefer init_src[0..n_chans-1] directly (even non-contiguous!)
    *     so all B_pre init copies become self-copies and disappear.
    *   - For pck.rpt4, require contiguous 4-reg base rT..rT+3. */
   unsigned cand_regs[3][4];
   unsigned n_cands = 0;
   if (is_f16sop) {
      bool all_t = true;
      uint64_t cm = 0;
      for (unsigned c = 0; c < n_chans; ++c) {
         if (!output_sat_temp(init_src[c], 1) || init_src[c].val >= 64) {
            all_t = false;
            break;
         }
         cand_regs[n_cands][c] = init_src[c].val;
         cm |= BITFIELD64_BIT(init_src[c].val);
      }
      if (all_t && util_bitcount64(cm) == n_chans)
         n_cands++;
   } else if (output_sat_temp(init_src[0], 1) && output_sat_temp(init_src[1], 1) &&
              output_sat_temp(init_src[2], 1) &&
              init_src[1].val == init_src[0].val + 1 &&
              init_src[2].val == init_src[0].val + 2 &&
              init_src[0].val + 4 <= func->temps) {
      for (unsigned c = 0; c < 4; ++c)
         cand_regs[n_cands][c] = init_src[0].val + c;
      n_cands++;
   }
   if (!is_f16sop) {
      unsigned vmin = MIN2(MIN2(vreg[0], vreg[1]), MIN2(vreg[2], vreg[3]));
      if (v_mask == BITFIELD64_RANGE(vmin, 4)) {
         for (unsigned c = 0; c < 4; ++c)
            cand_regs[n_cands][c] = vmin + c;
         n_cands++;
      }
   }

   uint64_t then_used_mask = 0;
   for (unsigned i = 0; i < n_then; ++i)
      then_used_mask |= then_r[i] | then_w[i];

   struct {
      unsigned def_idx;
      unsigned old_r;
      unsigned new_r;
   } renames[4];
   unsigned n_renames = 0;

   unsigned target_regs[4] = {UINT_MAX, UINT_MAX, UINT_MAX, UINT_MAX};
   uint64_t target_mask = 0;
   bool have_target = false;
   uint64_t cond_r = pre_cond ? igrp_temp_access_mask(pre_cond, false, &unknown_op) : 0;
   uint64_t cond_w = pre_cond ? igrp_temp_access_mask(pre_cond, true, &unknown_op) : 0;
   if (unknown_op)
      return false;

   for (unsigned ci = 0; ci < n_cands; ++ci) {
      uint64_t t_mask = 0;
      for (unsigned c = 0; c < n_chans; ++c)
         t_mask |= BITFIELD64_BIT(cand_regs[ci][c]);
      if ((cnd_mask & t_mask) || (cond_w & t_mask))
         continue;

      bool ok = true;
      /* Check B_pre initialization safety for each channel c. */
      for (unsigned c = 0; c < n_chans && ok; ++c) {
         unsigned tc = cand_regs[ci][c];
         pco_ref dst_r = pco_ref_hwreg(tc, PCO_REG_CLASS_TEMP);
         if (pco_refs_are_equal(init_src[c], dst_r, true))
            continue; /* Already in place! */
         if (!ref_src_map_valid(init_src[c], PCO_IO_S0, NULL)) {
            ok = false;
            break;
         }
         uint64_t bit = BITFIELD64_BIT(tc);
         if (cond_r & bit) {
            ok = false;
            break;
         }
         for (unsigned o = 0; o < n_chans; ++o) {
            if (o != c && pco_ref_is_temp(init_src[o]) && init_src[o].val == tc)
               ok = false;
         }
         for (unsigned i = 0; i < n_then && ok; ++i) {
            if (then_r[i] & bit) {
               ok = false;
               break;
            }
            if (then_w[i] & bit)
               break; /* First access in B_then is an unconditional write. */
         }
      }
      if (!ok)
         continue;

      n_renames = 0;
      uint64_t reserved = (then_used_mask & ~v_mask) | cnd_mask | t_mask;
      for (unsigned c = 0; c < n_chans && ok; ++c) {
         unsigned tc = cand_regs[ci][c];
         uint64_t bit = BITFIELD64_BIT(tc);
         unsigned wi = (unsigned)then_v_write[c];
         bool post_read = false, post_write = false;
         for (unsigned i = wi + 1; i < n_then; ++i) {
            if (then_r[i] & bit)
               post_read = true;
            if ((then_w[i] & ~v_mask) & bit)
               post_write = true;
         }
         pco_igrp *wg = then_grps[wi];
         for (unsigned d = 0; d < ARRAY_SIZE(wg->dests.w); ++d) {
            pco_ref dw = wg->dests.w[d];
            if (!output_sat_temp(dw, 1))
               continue;
            if (v_mask & BITFIELD64_BIT(dw.val))
               continue;
            if (dw.val == tc) {
               ok = false;
               break;
            }
         }
         if (!ok || post_write) {
            ok = false;
            break;
         }
         if (post_read) {
            int def_idx = -1;
            for (int i = (int)wi - 1; i >= 0; --i) {
               if (then_w[i] & bit) {
                  def_idx = i;
                  break;
               }
            }
            if (def_idx < 0) {
               ok = false;
               break;
            }
            pco_igrp *dg = then_grps[def_idx];
            bool def_ok = dg->hdr.rpt == 1 && !dg->instrs[PCO_OP_PHASE_BACKEND];
            int def_slot = -1;
            for (unsigned d = 0; def_ok && d < ARRAY_SIZE(dg->dests.w); ++d) {
               if (pco_ref_is_temp(dg->dests.w[d]) && dg->dests.w[d].val == tc) {
                  if (!output_sat_temp(dg->dests.w[d], 1) || def_slot >= 0)
                     def_ok = false;
                  else
                     def_slot = (int)d;
               }
            }
            if (!def_ok || def_slot < 0) {
               ok = false;
               break;
            }
            for (unsigned i = (unsigned)def_idx + 1; i < n_then && def_ok; ++i) {
               if (!(then_r[i] & bit))
                  continue;
               pco_igrp *rg = then_grps[i];
               if (rg->hdr.rpt != 1 || rg->instrs[PCO_OP_PHASE_BACKEND]) {
                  def_ok = false;
                  break;
               }
               bool found_s = false;
               for (unsigned s = 0; s < ARRAY_SIZE(rg->srcs.s); ++s) {
                  if (pco_ref_is_temp(rg->srcs.s[s]) && rg->srcs.s[s].val == tc) {
                     if (!output_sat_temp(rg->srcs.s[s], 1))
                        def_ok = false;
                     found_s = true;
                  }
               }
               if (!found_s)
                  def_ok = false;
            }
            if (!def_ok) {
               ok = false;
               break;
            }
            int pref_parity = -1;
            pco_ref other_w = dg->dests.w[1 - def_slot];
            if (output_sat_temp(other_w, 1))
               pref_parity = (int)((other_w.val & 1) ^ 1);
            unsigned chosen = UINT_MAX;
            for (unsigned pass = 0; pass < 2 && chosen == UINT_MAX; ++pass) {
               for (unsigned r = 0; r < 64; ++r) {
                  if (reserved & BITFIELD64_BIT(r))
                     continue;
                  if (pass == 0 && pref_parity >= 0 && (int)(r & 1) != pref_parity)
                     continue;
                  if (r >= 16)
                     continue;
                  chosen = r;
                  break;
               }
            }
            if (chosen == UINT_MAX) {
               ok = false;
               break;
            }
            renames[n_renames].def_idx = (unsigned)def_idx;
            renames[n_renames].old_r = tc;
            renames[n_renames].new_r = chosen;
            ++n_renames;
            reserved |= BITFIELD64_BIT(chosen);
         }
      }
      if (ok) {
         memcpy(target_regs, cand_regs[ci], sizeof(target_regs));
         target_mask = t_mask;
         have_target = true;
         break;
      }
   }

   if (!have_target)
      return false;

   /* 1. Rewrite B_pre copy window: delete self-copies, redirect non-self copies. */
   for (unsigned gi = 0; gi < n_init_grps; ++gi) {
      pco_igrp *g = init_grps[gi];
      unsigned halves = g->hdr.oporg == PCO_OPORG_P0_P1 ? 2 : 1;
      for (int p = (int)halves - 1; p >= 0; --p) {
         unsigned old_v = g->dests.w[p].val;
         int chan = -1;
         for (unsigned c = 0; c < n_chans; ++c) {
            if (vreg[c] == old_v) {
               chan = (int)c;
               break;
            }
         }
         assert(chan >= 0);
         pco_ref new_dst = pco_ref_hwreg(target_regs[chan], PCO_REG_CLASS_TEMP);
         if (pco_refs_are_equal(g->srcs.s[p ? 3 : 0], new_dst, true)) {
            ASSERTED bool removed = remove_copy_half(g, p == 1);
            assert(removed);
         } else {
            g->dests.w[p].val = target_regs[chan];
         }
      }
   }
   {
      unsigned index = 0;
      pco_foreach_igrp_in_block (g, b_pre)
         g->index = index++;
   }

   /* 2. Rewrite B_then writes of v[0..n_chans-1] -> target_regs[], and
    * drop dead duplicate writebacks on P0-only dual-write groups (is4=ft0, is5=ft0). */
   for (unsigned i = 0; i < n_then; ++i) {
      pco_igrp *g = then_grps[i];
      if (!(then_w[i] & v_mask))
         continue;
      for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d) {
         if (!output_sat_temp(g->dests.w[d], 1))
            continue;
         for (unsigned c = 0; c < n_chans; ++c) {
            if (g->dests.w[d].val == vreg[c]) {
               g->dests.w[d].val = target_regs[c];
               break;
            }
         }
      }
      if (g->hdr.oporg == PCO_OPORG_P0 && g->hdr.w0p && g->hdr.w1p &&
          group_io_is(g->iss.is[4], PCO_IO_FT0) &&
          group_io_is(g->iss.is[5], PCO_IO_FT0) &&
          output_sat_temp(g->dests.w[0], 1) && output_sat_temp(g->dests.w[1], 1)) {
         uint64_t t_mask = target_mask;
         unsigned d0 = g->dests.w[0].val, d1 = g->dests.w[1].val;
         int keep = -1;
         if ((t_mask & BITFIELD64_BIT(d1)) && !(t_mask & BITFIELD64_BIT(d0))) {
            bool d0_live = false;
            for (unsigned j = i + 1; j < n_then; ++j)
               if (then_r[j] & BITFIELD64_BIT(d0))
                  d0_live = true;
            if (!d0_live && !(cnd_mask & BITFIELD64_BIT(d0)))
               keep = 1;
         } else if ((t_mask & BITFIELD64_BIT(d0)) && !(t_mask & BITFIELD64_BIT(d1))) {
            bool d1_live = false;
            for (unsigned j = i + 1; j < n_then; ++j)
               if (then_r[j] & BITFIELD64_BIT(d1))
                  d1_live = true;
            if (!d1_live && !(cnd_mask & BITFIELD64_BIT(d1)))
               keep = 0;
         }
         if (keep >= 0) {
            if (keep == 1)
               g->dests.w[0] = g->dests.w[1];
            g->dests.w[1] = pco_ref_null();
            g->hdr.w1p = false;
            g->iss.is[5] = pco_ref_null();
            g->variant.hdr = pco_igrp_hdr_variant(g);
            g->variant.iss = pco_igrp_iss_variant(g);
            g->variant.dest = pco_igrp_dest_variant(g);
         }
      }
   }

   /* 2b. Apply any planned local B_then temp renames after v[0..3] remapping.
    * Since def_idx < then_v_write[c] for old_r = target_base + c, no v[c2]
    * remapped in step 2 at def_idx can collide with old_r. */
   for (unsigned ri = 0; ri < n_renames; ++ri) {
      unsigned def_idx = renames[ri].def_idx;
      unsigned old_r = renames[ri].old_r;
      unsigned new_r = renames[ri].new_r;
      pco_igrp *dg = then_grps[def_idx];
      unsigned renamed_defs = 0;
      for (unsigned d = 0; d < ARRAY_SIZE(dg->dests.w); ++d) {
         if (output_sat_temp(dg->dests.w[d], 1) && dg->dests.w[d].val == old_r) {
            dg->dests.w[d].val = new_r;
            ++renamed_defs;
         }
      }
      assert(renamed_defs == 1);
      then_w[def_idx] = (then_w[def_idx] & ~BITFIELD64_BIT(old_r)) | BITFIELD64_BIT(new_r);
      for (unsigned i = def_idx + 1; i < n_then; ++i) {
         if (!(then_r[i] & BITFIELD64_BIT(old_r)))
            continue;
         pco_igrp *rg = then_grps[i];
         for (unsigned s = 0; s < ARRAY_SIZE(rg->srcs.s); ++s) {
            if (output_sat_temp(rg->srcs.s[s], 1) && rg->srcs.s[s].val == old_r)
               rg->srcs.s[s].val = new_r;
         }
         then_r[i] = (then_r[i] & ~BITFIELD64_BIT(old_r)) | BITFIELD64_BIT(new_r);
      }
      if (new_r + 1 > func->temps)
         func->temps = shader->data.common.temps = new_r + 1;
   }

   /* 3. Delete B_end copy groups and point pack directly at target_regs[]. */
   list_for_each_entry_safe (pco_igrp, g, &b_end->instrs, link) {
      if (g == pack)
         break;
      list_del(&g->link);
      ralloc_free(g);
   }
   if (is_pck) {
      pack->srcs.s[2].val = target_regs[0];
   } else {
      pack->srcs.s[2].val = target_regs[0];
      pack->srcs.s[3].val = target_regs[1];
      pack->srcs.s[0].val = target_regs[2];
      if (n_chans == 4)
         pack->srcs.s[1].val = target_regs[3];
      pack->variant.lower_src = pco_igrp_src_variant(pack, false);
      pack->variant.upper_src = pco_igrp_src_variant(pack, true);
   }
   pack->index = 0;

   /* 4. Re-compact B_pre (allowing cross-WDF copy pull) and B_then pairs, and
    * fold up to 2 trailing copy-pairs in B_then back into their P0_P1 producers. */
   {
      unsigned dummy_off = 0;
      compact_single_phase_pairs(b_pre, func->temps, &dummy_off, true);
      compact_single_phase_pairs(b_then, func->temps, &dummy_off, false);
   }
   {
      uint64_t t_mask = target_mask;
      for (unsigned iter = 0; iter < 2; ++iter) {
         pco_igrp *tail = pco_last_igrp(b_then);
         if (!tail || !plain_copy_pair_group(tail, func->temps) ||
             !output_sat_temp(tail->srcs.s[0], 1) || !output_sat_temp(tail->srcs.s[3], 1) ||
             tail->dests.w[0].val == tail->dests.w[1].val ||
             !(t_mask & BITFIELD64_BIT(tail->dests.w[0].val)) ||
             !(t_mask & BITFIELD64_BIT(tail->dests.w[1].val)))
            break;
         unsigned ts0 = tail->srcs.s[0].val, ts1 = tail->srcs.s[3].val;
         unsigned td0 = tail->dests.w[0].val, td1 = tail->dests.w[1].val;
         if (ts0 == ts1 || (t_mask & BITFIELD64_BIT(ts0)) || (t_mask & BITFIELD64_BIT(ts1)) ||
             (cnd_mask & BITFIELD64_BIT(ts0)) || (cnd_mask & BITFIELD64_BIT(ts1)))
            break;
         uint64_t s_mask = BITFIELD64_BIT(ts0) | BITFIELD64_BIT(ts1);
         uint64_t d_mask = BITFIELD64_BIT(td0) | BITFIELD64_BIT(td1);
         pco_igrp *prod = NULL;
         bool blocked = false;
         for (pco_igrp *p = pco_prev_igrp(tail); p && p->parent_block == b_then; p = pco_prev_igrp(p)) {
            if (p->hdr.alutype != PCO_ALUTYPE_MAIN || p->instrs[PCO_OP_PHASE_BACKEND]) {
               blocked = true;
               break;
            }
            bool unk = false;
            uint64_t pr = igrp_temp_access_mask(p, false, &unk);
            uint64_t pw = igrp_temp_access_mask(p, true, &unk);
            if (unk) {
               blocked = true;
               break;
            }
            if ((pw & s_mask) == s_mask &&
                p->hdr.oporg == PCO_OPORG_P0_P1 && p->hdr.w0p && p->hdr.w1p &&
                p->hdr.rpt == 1 && !p->hdr.olchk && !p->hdr.atom && !p->hdr.end &&
                p->hdr.cc == PCO_CC_E1_ZX &&
                !p->instrs[PCO_OP_PHASE_2_TST] && !p->instrs[PCO_OP_PHASE_2_PCK] &&
                !p->instrs[PCO_OP_PHASE_2_MOV] &&
                output_sat_temp(p->dests.w[0], 1) && output_sat_temp(p->dests.w[1], 1)) {
               prod = p;
               break;
            }
            if ((pr | pw) & (s_mask | d_mask)) {
               blocked = true;
               break;
            }
         }
         if (!prod || blocked)
            break;
         unsigned pw0 = prod->dests.w[0].val, pw1 = prod->dests.w[1].val;
         if (pw0 == pw1)
            break;
         if (ts0 == pw0 && ts1 == pw1) {
            prod->dests.w[0] = tail->dests.w[0];
            prod->dests.w[1] = tail->dests.w[1];
         } else if (ts0 == pw1 && ts1 == pw0) {
            prod->dests.w[0] = tail->dests.w[1];
            prod->dests.w[1] = tail->dests.w[0];
         } else {
            break;
         }
         prod->variant.dest = pco_igrp_dest_variant(prod);
         list_del(&tail->link);
         ralloc_free(tail);
      }
   }

   /* 5. Compact cndst/cndend mask register into the lowest unused temp and
    * shrink func->temps if high registers were freed. */
   pco_igrp *entry_cndst = NULL;
   if (util_bitcount64(cnd_mask) == 1) {
      unsigned cnd_r = ffsll(cnd_mask) - 1;
      pco_igrp *first_pre = pco_first_igrp(b_pre);
      bool unk = false;
      if (first_pre && first_pre->hdr.alutype == PCO_ALUTYPE_CONTROL &&
          first_pre->instrs[PCO_OP_PHASE_CTRL] &&
          first_pre->instrs[PCO_OP_PHASE_CTRL]->op == PCO_OP_CNDST &&
          igrp_temp_access_mask(first_pre, false, &unk) == 0 &&
          igrp_temp_access_mask(first_pre, true, &unk) == BITFIELD64_BIT(cnd_r) &&
          !unk && pco_ref_is_temp(first_pre->dests.w[0]) &&
          first_pre->dests.w[0].val == cnd_r)
         entry_cndst = first_pre;
   }
   uint64_t body_used = 0;
   pco_block *body_blks[3] = {b_pre, b_then, b_end};
   bool bad_scan = false;
   for (unsigned bi = 0; bi < 3; ++bi) {
      pco_foreach_igrp_in_block (g, body_blks[bi]) {
         if (g == entry_cndst)
            continue;
         body_used |= igrp_temp_access_mask(g, false, &bad_scan);
         body_used |= igrp_temp_access_mask(g, true, &bad_scan);
      }
   }
   if (!bad_scan && util_bitcount64(cnd_mask) == 1) {
      unsigned cnd_r = ffsll(cnd_mask) - 1;
      if (!(body_used & BITFIELD64_BIT(cnd_r))) {
         uint64_t free_mask = ~body_used;
         unsigned low_r = free_mask ? (unsigned)(ffsll(free_mask) - 1) : cnd_r;
         if (low_r < cnd_r) {
            if (entry_cndst)
               entry_cndst->dests.w[0].val = low_r;
            for (unsigned bi = 0; bi < 2; ++bi) {
               pco_foreach_igrp_in_block (g, ctrl_blks[bi]) {
                  for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
                     if (pco_ref_is_temp(g->srcs.s[s]) && g->srcs.s[s].val == cnd_r)
                        g->srcs.s[s].val = low_r;
                  for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d)
                     if (pco_ref_is_temp(g->dests.w[d]) && g->dests.w[d].val == cnd_r)
                        g->dests.w[d].val = low_r;
               }
            }
            cnd_mask = BITFIELD64_BIT(low_r);
         }
      }
   }

   if (!bad_scan) {
      uint64_t all_used = body_used | cnd_mask;
      unsigned max_temp = all_used ? (unsigned)(64 - __builtin_clzll(all_used)) : 0;
      if (max_temp > 0 && max_temp < func->temps)
         func->temps = shader->data.common.temps = max_temp;
   }

   recalculate_func_group_layout(func, func_start_offset, offset_bytes, last_igrp);
   return true;
}

static pco_igrp *make_packed_blend_copy_igrp(pco_func *func, pco_block *blk,
                                             pco_ref dst0, pco_ref src0,
                                             pco_ref dst1, pco_ref src1)
{
   pco_igrp *ng = pco_igrp_create(func);
   pco_instr *op0 = pco_mbyp_(func, dst0, src0);
   list_inithead(&op0->link);
   pco_map_igrp(ng, op0);
   if (!pco_ref_is_null(dst1)) {
      pco_instr *op1 = pco_mbyp_(func, pco_ref_io(PCO_IO_FT1), pco_ref_io(PCO_IO_S3));
      list_inithead(&op1->link);
      op1->phase = PCO_OP_PHASE_1;
      op1->parent_igrp = ng;
      ralloc_steal(ng, op1);
      ng->instrs[PCO_OP_PHASE_1] = op1;
      ng->variant.instr[PCO_OP_PHASE_1].main = pco_mbyp_variant(op1);
      ng->srcs.s[3] = src1;
      ng->dests.w[1] = dst1;
      ng->iss.is[5] = pco_ref_io(PCO_IO_FT1);
      ng->hdr.oporg = PCO_OPORG_P0_P1;
      ng->hdr.w1p = true;
   }
   ng->variant.hdr = pco_igrp_hdr_variant(ng);
   ng->variant.lower_src = pco_igrp_src_variant(ng, false);
   ng->variant.upper_src = pco_igrp_src_variant(ng, true);
   ng->variant.iss = pco_igrp_iss_variant(ng);
   ng->variant.dest = pco_igrp_dest_variant(ng);
   ng->parent_block = blk;
   return ng;
}

static pco_igrp *make_f16sop_blend_igrp(pco_func *func, pco_block *blk,
                                        pco_instr *instr)
{
   list_inithead(&instr->link);
   pco_igrp *ng = pco_igrp_create(func);
   pco_map_igrp(ng, instr);
   ng->variant.upper_src = PCO_SRC_NONE;
   ng->variant.iss = PCO_ISS_NONE;
   ng->parent_block = blk;
   return ng;
}

static bool cf_list_has_loop(const struct list_head *list)
{
   list_for_each_entry (pco_cf_node, node, list, link) {
      if (node->type == PCO_CF_NODE_TYPE_LOOP)
         return true;
      if (node->type == PCO_CF_NODE_TYPE_IF) {
         const pco_if *pif = pco_cf_node_as_if(node);
         if (cf_list_has_loop(&pif->then_body) || cf_list_has_loop(&pif->else_body))
            return true;
      }
   }
   return false;
}

static bool igrp_uses_intern(const pco_igrp *g)
{
   for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
      if (pco_ref_is_reg(g->srcs.s[s]) &&
          pco_ref_get_reg_class(g->srcs.s[s]) == PCO_REG_CLASS_INTERN)
         return true;
   for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d)
      if (pco_ref_is_reg(g->dests.w[d]) &&
          pco_ref_get_reg_class(g->dests.w[d]) == PCO_REG_CLASS_INTERN)
         return true;
   return false;
}

static bool temp_dead_after_in_func(pco_func *func, pco_block *blk,
                                    pco_igrp *after_g, unsigned reg)
{
   if (reg >= 64)
      return false;
   uint64_t bit = BITFIELD64_BIT(reg);
   bool unk = false;
   for (pco_igrp *g = pco_next_igrp(after_g); g && g->parent_block == blk;
        g = pco_next_igrp(g)) {
      uint64_t r = igrp_temp_access_mask(g, false, &unk);
      uint64_t w = igrp_temp_access_mask(g, true, &unk);
      if (unk || (r & bit))
         return false;
      if (g->hdr.cc == PCO_CC_E1_ZX && ((w & bit) || g->hdr.end))
         return true;
   }
   if (cf_list_has_loop(&func->body))
      return false;
   bool past = false;
   pco_foreach_block_in_func (ob, func) {
      if (ob == blk) {
         past = true;
         continue;
      }
      if (!past)
         continue;
      pco_foreach_igrp_in_block (g, ob) {
         uint64_t r = igrp_temp_access_mask(g, false, &unk);
         uint64_t w = igrp_temp_access_mask(g, true, &unk);
         if (unk || (r & bit))
            return false;
         if (g->hdr.cc == PCO_CC_E1_ZX && ((w & bit) || g->hdr.end))
            break;
      }
   }
   return true;
}

static bool intern0_dead_after_in_func(pco_func *func, pco_block *blk,
                                       pco_igrp *after_g)
{
   for (pco_igrp *g = pco_next_igrp(after_g); g && g->parent_block == blk;
        g = pco_next_igrp(g)) {
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
         if (pco_ref_is_reg(g->srcs.s[s]) &&
             pco_ref_get_reg_class(g->srcs.s[s]) == PCO_REG_CLASS_INTERN)
            return false;
      bool writes_i0 = false;
      for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d)
         if (pco_ref_is_reg(g->dests.w[d]) &&
             pco_ref_get_reg_class(g->dests.w[d]) == PCO_REG_CLASS_INTERN)
            writes_i0 = true;
      if (g->hdr.cc == PCO_CC_E1_ZX && (writes_i0 || g->hdr.end))
         return true;
   }
   if (cf_list_has_loop(&func->body))
      return false;
   bool past = false;
   pco_foreach_block_in_func (ob, func) {
      if (ob == blk) {
         past = true;
         continue;
      }
      if (!past)
         continue;
      pco_foreach_igrp_in_block (g, ob) {
         for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
            if (pco_ref_is_reg(g->srcs.s[s]) &&
                pco_ref_get_reg_class(g->srcs.s[s]) == PCO_REG_CLASS_INTERN)
               return false;
         bool writes_i0 = false;
         for (unsigned d = 0; d < ARRAY_SIZE(g->dests.w); ++d)
            if (pco_ref_is_reg(g->dests.w[d]) &&
                pco_ref_get_reg_class(g->dests.w[d]) == PCO_REG_CLASS_INTERN)
               writes_i0 = true;
         if (g->hdr.cc == PCO_CC_E1_ZX && (writes_i0 || g->hdr.end))
            break;
      }
   }
   return true;
}

static bool p0_pairable_with_p1(enum pco_op op)
{
   return op == PCO_OP_FMAD || op == PCO_OP_FADD ||
          op == PCO_OP_FMUL || op == PCO_OP_MBYP;
}

/* Reassociate serial cubic/smoothstep chains:
 *   g0: rB   = ALU(rX, ...)               [P1 empty]
 *   g1: rP   = rX * rB
 *   g2: rOut = (±rX) * rP [+ C]
 * into 2 cycles with zero extra TEMP pressure by computing rX * rX into i0 in
 * g0's empty P1 slot and reading i0 immediately in g2:
 *   g0: rB = ALU(...); i0 = rX * rX
 *   g2: rOut = (±i0) * rB [+ C]
 */
static bool parallelize_cubic_fmad(pco_func *func, unsigned func_start_offset,
                                   unsigned *offset_bytes, pco_igrp **last_igrp)
{
   pco_shader *shader = func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !shader->allows_output_fp_rewrites || !list_is_singular(&shader->funcs) ||
       shader->data.common.spilled_temps || func->temps > 64)
      return false;

   bool any_changed = false;
   pco_ref i0 = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);

   pco_foreach_block_in_func (blk, func) {
      bool blk_changed = false;
      for (pco_igrp *g0 = pco_first_igrp(blk); g0 && g0->parent_block == blk;
           g0 = pco_next_igrp(g0)) {
         pco_igrp *g1 = pco_next_igrp(g0);
         pco_igrp *g2 = g1 ? pco_next_igrp(g1) : NULL;
         if (!g1 || !g2 || g1->parent_block != blk || g2->parent_block != blk)
            break;
         if (g0->hdr.alutype != PCO_ALUTYPE_MAIN || g1->hdr.alutype != PCO_ALUTYPE_MAIN ||
             g2->hdr.alutype != PCO_ALUTYPE_MAIN ||
             g0->hdr.oporg != PCO_OPORG_P0 || g1->hdr.oporg != PCO_OPORG_P0 ||
             g2->hdr.oporg != PCO_OPORG_P0 ||
             g0->hdr.rpt != 1 || g1->hdr.rpt != 1 || g2->hdr.rpt != 1 ||
             !g0->hdr.w0p || g0->hdr.w1p || !g1->hdr.w0p || g1->hdr.w1p ||
             !g2->hdr.w0p || g2->hdr.w1p ||
             g0->hdr.olchk || g0->hdr.end || g0->hdr.atom ||
             g1->hdr.olchk || g1->hdr.end || g1->hdr.atom ||
             g2->hdr.olchk || g2->hdr.end || g2->hdr.atom ||
             g0->hdr.cc != PCO_CC_E1_ZX || g1->hdr.cc != PCO_CC_E1_ZX ||
             g2->hdr.cc != PCO_CC_E1_ZX)
            continue;
         if (igrp_uses_intern(g0) || igrp_uses_intern(g1) || igrp_uses_intern(g2))
            continue;
         if (!pco_ref_is_null(g0->srcs.s[3]) || !pco_ref_is_null(g0->srcs.s[4]) ||
             !pco_ref_is_null(g0->srcs.s[5]))
            continue;

         pco_instr *p0_0 = g0->instrs[PCO_OP_PHASE_0];
         pco_instr *p0_1 = g1->instrs[PCO_OP_PHASE_0];
         pco_instr *p0_2 = g2->instrs[PCO_OP_PHASE_0];
         if (!p0_0 || !p0_1 || !p0_2 || !p0_pairable_with_p1(p0_0->op) ||
             p0_1->op != PCO_OP_FMUL || pco_instr_get_sat(p0_1) ||
             (p0_2->op != PCO_OP_FMAD && p0_2->op != PCO_OP_FMUL))
            continue;
         if (pco_ref_has_mods_set(p0_1->src[0]) || pco_ref_has_mods_set(p0_1->src[1]))
            continue;
         if (p0_2->src[0].abs || p0_2->src[1].abs ||
             p0_2->src[0].flr || p0_2->src[1].flr ||
             p0_2->src[0].oneminus || p0_2->src[1].oneminus ||
             p0_2->src[0].clamp || p0_2->src[1].clamp ||
             p0_2->src[0].elem || p0_2->src[1].elem)
            continue;

         pco_ref rB = g0->dests.w[0];
         pco_ref rP = g1->dests.w[0];
         if (!output_sat_temp(rB, 1) || !output_sat_temp(rP, 1) || rB.val >= 64)
            continue;
         if (!output_sat_temp(g1->srcs.s[0], 1) || !output_sat_temp(g1->srcs.s[1], 1))
            continue;

         pco_ref rX;
         if (pco_refs_are_equal(g1->srcs.s[0], rB, true))
            rX = g1->srcs.s[1];
         else if (pco_refs_are_equal(g1->srcs.s[1], rB, true))
            rX = g1->srcs.s[0];
         else
            continue;
         if (pco_refs_are_equal(rX, rB, true) || pco_refs_are_equal(rP, rX, true) ||
             rX.val >= 64)
            continue;

         bool g2_match = (pco_refs_are_equal(g2->srcs.s[0], rX, true) &&
                          pco_refs_are_equal(g2->srcs.s[1], rP, true)) ||
                         (pco_refs_are_equal(g2->srcs.s[0], rP, true) &&
                          pco_refs_are_equal(g2->srcs.s[1], rX, true));
         if (!g2_match)
            continue;
         if (p0_2->op == PCO_OP_FMAD && pco_refs_are_equal(g2->srcs.s[2], rP, true))
            continue;

         /* rP is no longer written by g1, so unless g2 itself overwrites rP
          * it must be dead after g2. */
         if (!pco_refs_are_equal(g2->dests.w[0], rP, true) &&
             !temp_dead_after_in_func(func, blk, g2, rP.val))
            continue;
         if (!intern0_dead_after_in_func(func, blk, g2))
            continue;
         /* If rP != rB, rB was untouched by g1 before; our transform keeps rB
          * holding the same value, so rB liveness is preserved either way. */
         if (!ref_src_map_valid(rX, PCO_IO_S3, NULL) ||
             !ref_src_map_valid(rX, PCO_IO_S4, NULL) ||
             !ref_src_map_valid(i0, PCO_IO_S0, NULL) ||
             !ref_src_map_valid(rB, PCO_IO_S1, NULL))
            continue;

         bool neg = p0_2->src[0].neg ^ p0_2->src[1].neg;
         pco_instr *mul = pco_fmul_(func, pco_ref_io(PCO_IO_FT1),
                                    pco_ref_io(PCO_IO_S3), pco_ref_io(PCO_IO_S4));
         list_inithead(&mul->link);
         mul->phase = PCO_OP_PHASE_1;
         mul->parent_igrp = g0;
         ralloc_steal(g0, mul);
         g0->instrs[PCO_OP_PHASE_1] = mul;
         g0->variant.instr[PCO_OP_PHASE_1].main = pco_fmul_variant(mul);
         g0->srcs.s[3] = rX;
         g0->srcs.s[4] = rX;
         g0->dests.w[1] = i0;
         g0->iss.is[5] = pco_ref_io(PCO_IO_FT1);
         g0->hdr.oporg = PCO_OPORG_P0_P1;
         g0->hdr.w1p = true;

         g2->srcs.s[0] = i0;
         g2->srcs.s[1] = rB;
         p0_2->src[0] = neg ? pco_ref_neg(pco_ref_io(PCO_IO_S0)) : pco_ref_io(PCO_IO_S0);
         p0_2->src[1] = pco_ref_io(PCO_IO_S1);
         g2->variant.instr[PCO_OP_PHASE_0].main =
            p0_2->op == PCO_OP_FMAD ? pco_fmad_variant(p0_2) : pco_fmul_variant(p0_2);

         list_del(&g1->link);
         ralloc_free(g1);
         shader->data.common.interns = MAX2(shader->data.common.interns, 1u);
         blk_changed = true;
         any_changed = true;
      }
      if (blk_changed) {
         unsigned idx = 0;
         pco_foreach_igrp_in_block (g, blk)
            g->index = idx++;
      }
   }

   if (any_changed)
      recalculate_func_group_layout(func, func_start_offset, offset_bytes, last_igrp);
   return any_changed;
}

/* Fuse a P0-only ALU op with a subsequent PCMP (optionally separated only by
 * WDF when the other compare operand is a CONST/SHARED) by placing the compare
 * in the ALU group's empty P1 + P2_TST slots and keeping writeback via MOVC. */
static bool fuse_alu_with_pcmp(pco_func *func, unsigned func_start_offset,
                               unsigned *offset_bytes, pco_igrp **last_igrp)
{
   pco_shader *shader = func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !list_is_singular(&shader->funcs) || shader->data.common.spilled_temps)
      return false;

   bool any_changed = false;
   pco_foreach_block_in_func (blk, func) {
      bool blk_changed = false;
      list_for_each_entry_safe (pco_igrp, pcmp, &blk->instrs, link) {
         if (pcmp->hdr.alutype != PCO_ALUTYPE_MAIN ||
             pcmp->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
             pcmp->hdr.w0p || pcmp->hdr.w1p || pcmp->hdr.rpt != 1 ||
             pcmp->hdr.olchk || pcmp->hdr.end || pcmp->hdr.atom ||
             pcmp->hdr.cc != PCO_CC_E1_ZX ||
             pcmp->instrs[PCO_OP_PHASE_2_PCK] || pcmp->instrs[PCO_OP_PHASE_2_MOV] ||
             pcmp->instrs[PCO_OP_PHASE_BACKEND])
            continue;
         pco_instr *cp0 = pcmp->instrs[PCO_OP_PHASE_0];
         pco_instr *cp1 = pcmp->instrs[PCO_OP_PHASE_1];
         pco_instr *ctst = pcmp->instrs[PCO_OP_PHASE_2_TST];
         if (!cp0 || !cp1 || !ctst ||
             cp0->op != PCO_OP_MBYP || cp1->op != PCO_OP_MBYP || ctst->op != PCO_OP_TST ||
             !group_io_is(cp0->dest[0], PCO_IO_FT0) || !group_io_is(cp0->src[0], PCO_IO_S0) ||
             pco_ref_has_mods_set(cp0->src[0]) ||
             !group_io_is(cp1->dest[0], PCO_IO_FT1) || !group_io_is(cp1->src[0], PCO_IO_S3) ||
             pco_ref_has_mods_set(cp1->src[0]) ||
             pco_ref_is_null(ctst->dest[1]) ||
             !pco_instr_get_phase2end(ctst) ||
             !group_io_is(ctst->src[0], PCO_IO_IS1) || !group_io_is(ctst->src[1], PCO_IO_IS2) ||
             !group_io_is(pcmp->iss.is[1], PCO_IO_FT0) ||
             !group_io_is(pcmp->iss.is[2], PCO_IO_FT1) ||
             !pco_ref_is_null(pcmp->srcs.s[1]) || !pco_ref_is_null(pcmp->srcs.s[2]) ||
             !pco_ref_is_null(pcmp->srcs.s[4]) || !pco_ref_is_null(pcmp->srcs.s[5]))
            continue;

         bool skipped_wdf = false;
         pco_igrp *alu = pco_prev_igrp(pcmp);
         while (alu && alu->parent_block == blk &&
                alu->hdr.alutype == PCO_ALUTYPE_CONTROL &&
                alu->instrs[PCO_OP_PHASE_CTRL] &&
                alu->instrs[PCO_OP_PHASE_CTRL]->op == PCO_OP_WDF) {
            skipped_wdf = true;
            alu = pco_prev_igrp(alu);
         }
         if (!alu || alu->parent_block != blk || alu->hdr.alutype != PCO_ALUTYPE_MAIN ||
             alu->hdr.oporg != PCO_OPORG_P0 || !alu->hdr.w0p || alu->hdr.w1p ||
             alu->hdr.rpt != 1 || alu->hdr.olchk || alu->hdr.end || alu->hdr.atom ||
             alu->hdr.cc != PCO_CC_E1_ZX ||
             alu->instrs[PCO_OP_PHASE_1] || alu->instrs[PCO_OP_PHASE_2_TST] ||
             alu->instrs[PCO_OP_PHASE_2_PCK] || alu->instrs[PCO_OP_PHASE_2_MOV] ||
             alu->instrs[PCO_OP_PHASE_BACKEND] ||
             !group_io_is(alu->iss.is[4], PCO_IO_FT0) ||
             !pco_ref_is_null(alu->srcs.s[3]) || !pco_ref_is_null(alu->srcs.s[4]) ||
             !pco_ref_is_null(alu->srcs.s[5]))
            continue;

         pco_instr *ap0 = alu->instrs[PCO_OP_PHASE_0];
         if (!ap0 || !p0_pairable_with_p1(ap0->op) ||
             !group_io_is(ap0->dest[0], PCO_IO_FT0) ||
             !output_sat_temp(alu->dests.w[0], 1) ||
             !pco_refs_are_equal(alu->dests.w[0], pcmp->srcs.s[0], true))
            continue;

         pco_ref other = pcmp->srcs.s[3];
         if ((pco_ref_is_reg(other) &&
              pco_refs_are_overlapping_regs(other, alu->dests.w[0])) ||
             (pco_ref_is_idx_reg(other) &&
              pco_ref_get_reg_class(other) == PCO_REG_CLASS_TEMP))
            continue;
         if (skipped_wdf) {
            if (!pco_ref_is_reg(other))
               continue;
            enum pco_reg_class ocls = pco_ref_get_reg_class(other);
            if (ocls != PCO_REG_CLASS_CONST && ocls != PCO_REG_CLASS_SHARED)
               continue;
         }
         if (!ref_src_map_valid(other, PCO_IO_S3, NULL))
            continue;

         pco_instr *movc = pco_movc_(func, pco_ref_io(PCO_IO_W0), pco_ref_null(),
                                     pco_ref_io(PCO_IO_FTT), pco_ref_io(PCO_IO_FT0),
                                     pco_ref_io(PCO_IO_IS4), pco_ref_null(), pco_ref_null());
         list_inithead(&movc->link);
         movc->phase = PCO_OP_PHASE_2_MOV;
         movc->parent_igrp = alu;
         ralloc_steal(alu, movc);

         pcmp->instrs[PCO_OP_PHASE_1] = NULL;
         cp1->parent_igrp = alu;
         ralloc_steal(alu, cp1);
         alu->instrs[PCO_OP_PHASE_1] = cp1;
         alu->variant.instr[PCO_OP_PHASE_1].main = pcmp->variant.instr[PCO_OP_PHASE_1].main;

         pcmp->instrs[PCO_OP_PHASE_2_TST] = NULL;
         ctst->parent_igrp = alu;
         ralloc_steal(alu, ctst);
         alu->instrs[PCO_OP_PHASE_2_TST] = ctst;
         alu->variant.instr[PCO_OP_PHASE_2_TST].main = pcmp->variant.instr[PCO_OP_PHASE_2_TST].main;

         alu->instrs[PCO_OP_PHASE_2_MOV] = movc;
         alu->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(movc);

         alu->srcs.s[3] = other;
         alu->iss.is[1] = pco_ref_io(PCO_IO_FT0);
         alu->iss.is[2] = pco_ref_io(PCO_IO_FT1);
         alu->iss.is[4] = pco_ref_io(PCO_IO_FT0);
         alu->hdr.oporg = PCO_OPORG_P0_P1_P2;

         list_del(&pcmp->link);
         ralloc_free(pcmp);
         blk_changed = true;
         any_changed = true;
      }
      if (blk_changed) {
         unsigned idx = 0;
         pco_foreach_igrp_in_block (g, blk)
            g->index = idx++;
      }
   }

   if (any_changed)
      recalculate_func_group_layout(func, func_start_offset, offset_bytes, last_igrp);
   return any_changed;
}

static bool igrp_temp_live_after(pco_block *blk, pco_igrp *after,
                                 uint64_t live_out, unsigned reg)
{
   if (reg >= 64)
      return true;
   const uint64_t bit = BITFIELD64_BIT(reg);
   for (pco_igrp *g = pco_next_igrp(after); g && g->parent_block == blk;
        g = pco_next_igrp(g)) {
      if (g->hdr.alutype == PCO_ALUTYPE_BITWISE)
         return true;
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
         pco_ref r = g->srcs.s[s];
         if (pco_ref_is_idx_reg(r) && pco_ref_get_reg_class(r) == PCO_REG_CLASS_TEMP)
            return true;
         if (pco_ref_is_temp(r)) {
            unsigned chans = MAX2(pco_ref_get_chans(r), g->hdr.rpt);
            if (r.val <= reg && reg < r.val + chans)
               return true;
         }
      }
      pco_foreach_phase_in_igrp (g, ph) {
         pco_instr *ins = g->instrs[ph];
         pco_foreach_instr_src (src, ins) {
            if (pco_ref_is_idx_reg(*src) && pco_ref_get_reg_class(*src) == PCO_REG_CLASS_TEMP)
               return true;
            if (pco_ref_is_temp(*src)) {
               unsigned chans = pco_ref_get_chans(*src);
               if (src->val <= reg && reg < src->val + chans)
                  return true;
            }
         }
         pco_foreach_instr_dest (dst, ins) {
            if (pco_ref_is_idx_reg(*dst) && pco_ref_get_reg_class(*dst) == PCO_REG_CLASS_TEMP)
               return true;
         }
      }
      if (g->hdr.alutype == PCO_ALUTYPE_MAIN && g->hdr.cc == PCO_CC_E1_ZX &&
          g->hdr.rpt == 1 && !g->instrs[PCO_OP_PHASE_BACKEND]) {
         if ((g->hdr.w0p && pco_ref_is_temp(g->dests.w[0]) &&
              pco_ref_get_chans(g->dests.w[0]) == 1 && g->dests.w[0].val == reg) ||
             (g->hdr.w1p && pco_ref_is_temp(g->dests.w[1]) &&
              pco_ref_get_chans(g->dests.w[1]) == 1 && g->dests.w[1].val == reg))
            return false;
      }
   }
   return (live_out & bit) != 0;
}

static uint64_t compute_func_live_out_temps(pco_func *func)
{
   if (list_is_singular(&func->body))
      return 0;
   uint64_t live_out = 0;
   pco_foreach_block_in_func (b, func) {
      uint64_t def = 0;
      pco_foreach_igrp_in_block (g, b) {
         if (g->hdr.alutype == PCO_ALUTYPE_BITWISE)
            return UINT64_MAX;
         for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
            pco_ref r = g->srcs.s[s];
            if (pco_ref_is_idx_reg(r) && pco_ref_get_reg_class(r) == PCO_REG_CLASS_TEMP)
               return UINT64_MAX;
            if (pco_ref_is_temp(r)) {
               unsigned chans = MAX2(pco_ref_get_chans(r), g->hdr.rpt);
               if (r.val + chans > 64)
                  return UINT64_MAX;
               live_out |= BITFIELD64_RANGE(r.val, chans) & ~def;
            }
         }
         pco_foreach_phase_in_igrp (g, ph) {
            pco_instr *ins = g->instrs[ph];
            pco_foreach_instr_src (src, ins) {
               if (pco_ref_is_idx_reg(*src) && pco_ref_get_reg_class(*src) == PCO_REG_CLASS_TEMP)
                  return UINT64_MAX;
               if (pco_ref_is_temp(*src)) {
                  unsigned chans = pco_ref_get_chans(*src);
                  if (src->val + chans > 64)
                     return UINT64_MAX;
                  live_out |= BITFIELD64_RANGE(src->val, chans) & ~def;
               }
            }
            pco_foreach_instr_dest (dst, ins) {
               if (pco_ref_is_idx_reg(*dst) && pco_ref_get_reg_class(*dst) == PCO_REG_CLASS_TEMP)
                  return UINT64_MAX;
            }
         }
         if (g->hdr.alutype == PCO_ALUTYPE_MAIN && g->hdr.cc == PCO_CC_E1_ZX &&
             g->hdr.rpt == 1 && !g->instrs[PCO_OP_PHASE_BACKEND]) {
            if (g->hdr.w0p && pco_ref_is_temp(g->dests.w[0]) &&
                pco_ref_get_chans(g->dests.w[0]) == 1 && g->dests.w[0].val < 64)
               def |= BITFIELD64_BIT(g->dests.w[0].val);
            if (g->hdr.w1p && pco_ref_is_temp(g->dests.w[1]) &&
                pco_ref_get_chans(g->dests.w[1]) == 1 && g->dests.w[1].val < 64)
               def |= BITFIELD64_BIT(g->dests.w[1].val);
         }
      }
   }
   return live_out;
}

static enum pco_tst_op_main flip_f32_tst_op(enum pco_tst_op_main op)
{
   switch (op) {
   case PCO_TST_OP_MAIN_GREATER: return PCO_TST_OP_MAIN_LESS;
   case PCO_TST_OP_MAIN_GEQUAL:  return PCO_TST_OP_MAIN_LEQUAL;
   case PCO_TST_OP_MAIN_LESS:    return PCO_TST_OP_MAIN_GREATER;
   case PCO_TST_OP_MAIN_LEQUAL:  return PCO_TST_OP_MAIN_GEQUAL;
   case PCO_TST_OP_MAIN_EQUAL:   return PCO_TST_OP_MAIN_EQUAL;
   default:                      return _PCO_TST_OP_MAIN_COUNT;
   }
}

/* Fuse:
 * 1) Paired P0+P1 ALU group followed by an FADD_CSEL group comparing one arm
 *    against a constant/shared and selecting between the two dead arm temps ->
 *    single P0_P1_P2 group using is0=s2/s5 (FTE) + direct 2-input TST + MOVC.
 * 2) Single-phase P0 ALU group followed by MIN/MAX(w0, other) where w0 is dead
 *    after MIN/MAX -> single P0_P1_P2 group executing P0 + MBYP(other) + TST + MOVC.
 */
static bool fuse_paired_alu_with_csel(pco_func *func, unsigned func_start_offset,
                                      unsigned *offset_bytes, pco_igrp **last_igrp)
{
   pco_shader *shader = func->parent_shader;
   if ((shader->stage != MESA_SHADER_FRAGMENT &&
        shader->stage != MESA_SHADER_VERTEX) ||
       shader->is_internal || !list_is_singular(&shader->funcs) ||
       shader->data.common.spilled_temps || !func->temps || func->temps > 64)
      return false;

   const uint64_t live_out = compute_func_live_out_temps(func);
   bool any_changed = false;

   pco_foreach_block_in_func (blk, func) {
      bool blk_changed = false;
      list_for_each_entry_safe (pco_igrp, sel, &blk->instrs, link) {
         if (sel->hdr.alutype != PCO_ALUTYPE_MAIN ||
             sel->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
             !sel->hdr.w0p || sel->hdr.rpt != 1 ||
             sel->hdr.olchk || sel->hdr.end || sel->hdr.atom ||
             sel->hdr.cc != PCO_CC_E1_ZX ||
             sel->instrs[PCO_OP_PHASE_BACKEND])
            continue;

         pco_instr *sp0 = sel->instrs[PCO_OP_PHASE_0];
         pco_instr *sp1 = sel->instrs[PCO_OP_PHASE_1];
         pco_instr *spck = sel->instrs[PCO_OP_PHASE_2_PCK];
         pco_instr *stst = sel->instrs[PCO_OP_PHASE_2_TST];
         pco_instr *smov = sel->instrs[PCO_OP_PHASE_2_MOV];
         if (!sp0 || !sp1 || !stst || !smov ||
             sp1->op != PCO_OP_MBYP || stst->op != PCO_OP_TST || smov->op != PCO_OP_MOVC ||
             !pco_ref_is_null(stst->dest[1]) ||
             pco_instr_get_tst_type_main(stst) != PCO_TST_TYPE_MAIN_F32 ||
             !group_io_is(sp1->dest[0], PCO_IO_FT1) || !group_io_is(sp1->src[0], PCO_IO_S3) ||
             pco_ref_has_mods_set(sp1->src[0]) ||
             !group_io_is(smov->dest[0], PCO_IO_W0) ||
             !group_io_is(smov->src[0], PCO_IO_FTT) ||
             !group_io_is(smov->src[2], PCO_IO_IS4))
            continue;

         pco_igrp *alu = pco_prev_igrp(sel);
         if (!alu || alu->parent_block != blk ||
             alu->hdr.alutype != PCO_ALUTYPE_MAIN || !alu->hdr.w0p ||
             alu->hdr.rpt != 1 || alu->hdr.olchk || alu->hdr.end || alu->hdr.atom ||
             alu->hdr.cc != PCO_CC_E1_ZX ||
             alu->instrs[PCO_OP_PHASE_2_PCK] || alu->instrs[PCO_OP_PHASE_2_TST] ||
             alu->instrs[PCO_OP_PHASE_2_MOV] || alu->instrs[PCO_OP_PHASE_BACKEND])
            continue;

         /* Case 3: P0 ALU + BCMP_ZSEL_FALSE(0.0 < w0 or w0 > 0.0, w0) ->
          * single P0_P2 group with pck.zero + tst.f32.gz + movc(ft0, ft2). */
         if (spck) {
            if (alu->hdr.oporg == PCO_OPORG_P0 && !alu->hdr.w1p && !sel->hdr.w1p &&
                sp0->op == PCO_OP_MBYP && spck->op == PCO_OP_PCK &&
                pco_instr_get_pck_fmt(spck) == PCO_PCK_FMT_ZERO &&
                !pco_instr_get_phase2end(stst) &&
                group_io_is(sp0->dest[0], PCO_IO_FT0) && group_io_is(sp0->src[0], PCO_IO_S0) &&
                !pco_ref_has_mods_set(sp0->src[0]) &&
                group_io_is(stst->src[0], PCO_IO_IS1) && group_io_is(stst->src[1], PCO_IO_IS2) &&
                group_io_is(sel->iss.is[0], PCO_IO_S1) &&
                group_io_is(sel->iss.is[1], PCO_IO_FT0) && group_io_is(sel->iss.is[2], PCO_IO_FT1) &&
                group_io_is(sel->iss.is[4], PCO_IO_FT2) && group_io_is(smov->src[1], PCO_IO_FTE) &&
                pco_ref_is_null(sel->srcs.s[2]) && pco_ref_is_null(sel->srcs.s[4]) &&
                pco_ref_is_null(sel->srcs.s[5]) &&
                pco_ref_is_null(alu->iss.is[0]) && group_io_is(alu->iss.is[4], PCO_IO_FT0)) {
               pco_instr *ap0 = alu->instrs[PCO_OP_PHASE_0];
               pco_ref w0 = alu->dests.w[0];
               enum pco_tst_op_main top = pco_instr_get_tst_op_main(stst);
               bool is_pos_clamp =
                  (top == PCO_TST_OP_MAIN_LESS &&
                   pco_refs_are_equal(sel->srcs.s[0], pco_zero, true) &&
                   pco_refs_are_equal(sel->srcs.s[3], w0, true)) ||
                  (top == PCO_TST_OP_MAIN_GREATER &&
                   pco_refs_are_equal(sel->srcs.s[0], w0, true) &&
                   pco_refs_are_equal(sel->srcs.s[3], pco_zero, true));
               if (ap0 && p0_pairable_with_p1(ap0->op) &&
                   group_io_is(ap0->dest[0], PCO_IO_FT0) &&
                   output_sat_temp(w0, 1) && is_pos_clamp &&
                   pco_refs_are_equal(sel->srcs.s[1], w0, true) &&
                   (pco_refs_are_equal(sel->dests.w[0], w0, true) ||
                    !igrp_temp_live_after(blk, sel, live_out, w0.val))) {
                  sel->instrs[PCO_OP_PHASE_2_PCK] = NULL;
                  sel->instrs[PCO_OP_PHASE_2_TST] = NULL;
                  sel->instrs[PCO_OP_PHASE_2_MOV] = NULL;
                  spck->parent_igrp = alu; ralloc_steal(alu, spck);
                  stst->parent_igrp = alu; ralloc_steal(alu, stst);
                  smov->parent_igrp = alu; ralloc_steal(alu, smov);

                  stst->src[0] = pco_ref_io(PCO_IO_IS1);
                  stst->src[1] = pco_ref_null();
                  pco_instr_set_tst_op_main(stst, PCO_TST_OP_MAIN_GZERO);
                  pco_instr_set_phase2end(stst, false);

                  smov->src[1] = pco_ref_io(PCO_IO_FT0);
                  smov->src[2] = pco_ref_io(PCO_IO_IS4);

                  alu->instrs[PCO_OP_PHASE_2_PCK] = spck;
                  alu->instrs[PCO_OP_PHASE_2_TST] = stst;
                  alu->instrs[PCO_OP_PHASE_2_MOV] = smov;
                  alu->variant.instr[PCO_OP_PHASE_2_PCK].main = pco_pck_variant(spck);
                  alu->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(stst);
                  alu->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(smov);

                  alu->iss.is[0] = pco_ref_null();
                  alu->iss.is[1] = pco_ref_io(PCO_IO_FT0);
                  alu->iss.is[2] = pco_ref_null();
                  alu->iss.is[4] = pco_ref_io(PCO_IO_FT2);
                  alu->dests.w[0] = sel->dests.w[0];
                  alu->hdr.oporg = PCO_OPORG_P0_P2;
                  alu->variant.iss = pco_igrp_iss_variant(alu);

                  list_del(&sel->link);
                  ralloc_free(sel);
                  blk_changed = true;
                  any_changed = true;
               }
            }
            continue;
         }

         if (!pco_instr_get_phase2end(stst))
            continue;

         /* Case 2: P0 ALU + O_MIN / O_MAX(w0, other). */
         if (alu->hdr.oporg == PCO_OPORG_P0 && !alu->hdr.w1p && !sel->hdr.w1p &&
             sp0->op == PCO_OP_MBYP &&
             group_io_is(sp0->dest[0], PCO_IO_FT0) && group_io_is(sp0->src[0], PCO_IO_S0) &&
             !pco_ref_has_mods_set(sp0->src[0]) &&
             group_io_is(stst->src[0], PCO_IO_IS1) && group_io_is(stst->src[1], PCO_IO_IS2) &&
             group_io_is(sel->iss.is[1], PCO_IO_FT0) && group_io_is(sel->iss.is[2], PCO_IO_FT1) &&
             group_io_is(sel->iss.is[4], PCO_IO_FT1) && group_io_is(smov->src[1], PCO_IO_FT0) &&
             pco_ref_is_null(sel->iss.is[0]) &&
             pco_ref_is_null(sel->srcs.s[1]) && pco_ref_is_null(sel->srcs.s[2]) &&
             pco_ref_is_null(sel->srcs.s[4]) && pco_ref_is_null(sel->srcs.s[5]) &&
             pco_ref_is_null(alu->srcs.s[3]) && pco_ref_is_null(alu->srcs.s[4]) &&
             pco_ref_is_null(alu->srcs.s[5]) && pco_ref_is_null(alu->iss.is[0]) &&
             group_io_is(alu->iss.is[4], PCO_IO_FT0)) {
            pco_instr *ap0 = alu->instrs[PCO_OP_PHASE_0];
            pco_ref w0 = alu->dests.w[0];
            pco_ref other = sel->srcs.s[3];
            if (ap0 && p0_pairable_with_p1(ap0->op) &&
                group_io_is(ap0->dest[0], PCO_IO_FT0) &&
                output_sat_temp(w0, 1) &&
                pco_refs_are_equal(sel->srcs.s[0], w0, true) &&
                !pco_refs_are_equal(other, w0, true) &&
                ref_src_map_valid(other, PCO_IO_S3, NULL) &&
                (pco_refs_are_equal(sel->dests.w[0], w0, true) ||
                 !igrp_temp_live_after(blk, sel, live_out, w0.val))) {
               sel->instrs[PCO_OP_PHASE_1] = NULL;
               sel->instrs[PCO_OP_PHASE_2_TST] = NULL;
               sel->instrs[PCO_OP_PHASE_2_MOV] = NULL;
               sp1->parent_igrp = alu; ralloc_steal(alu, sp1);
               stst->parent_igrp = alu; ralloc_steal(alu, stst);
               smov->parent_igrp = alu; ralloc_steal(alu, smov);
               alu->instrs[PCO_OP_PHASE_1] = sp1;
               alu->instrs[PCO_OP_PHASE_2_TST] = stst;
               alu->instrs[PCO_OP_PHASE_2_MOV] = smov;
               alu->variant.instr[PCO_OP_PHASE_1].main = sel->variant.instr[PCO_OP_PHASE_1].main;
               alu->variant.instr[PCO_OP_PHASE_2_TST].main = sel->variant.instr[PCO_OP_PHASE_2_TST].main;
               alu->variant.instr[PCO_OP_PHASE_2_MOV].main = sel->variant.instr[PCO_OP_PHASE_2_MOV].main;
               alu->srcs.s[3] = other;
               alu->iss.is[1] = pco_ref_io(PCO_IO_FT0);
               alu->iss.is[2] = pco_ref_io(PCO_IO_FT1);
               alu->iss.is[4] = pco_ref_io(PCO_IO_FT1);
               alu->dests.w[0] = sel->dests.w[0];
               alu->hdr.oporg = PCO_OPORG_P0_P1_P2;
               alu->variant.iss = pco_igrp_iss_variant(alu);
               list_del(&sel->link);
               ralloc_free(sel);
               blk_changed = true;
               any_changed = true;
               continue;
            }
         }

         /* Case 1: Paired P0+P1 ALU + O_FADD_CSEL. */
         if (alu->hdr.oporg != PCO_OPORG_P0_P1 || !alu->hdr.w1p ||
             sp0->op != PCO_OP_FADD || pco_instr_get_sat(sp0) ||
             !group_io_is(sp0->dest[0], PCO_IO_FT0) ||
             !group_io_is(sp0->src[0], PCO_IO_S0) || !group_io_is(sp0->src[1], PCO_IO_S1) ||
             !sp0->src[0].neg || sp0->src[1].neg ||
             sp0->src[0].abs || sp0->src[1].abs || sp0->src[0].flr || sp0->src[1].flr ||
             !group_io_is(stst->src[0], PCO_IO_IS1) || !pco_ref_is_null(stst->src[1]) ||
             !group_io_is(sel->iss.is[1], PCO_IO_FT0) ||
             !group_io_is(sel->iss.is[0], PCO_IO_S4) ||
             !group_io_is(sel->iss.is[4], PCO_IO_FTE) ||
             !group_io_is(smov->src[1], PCO_IO_FT1) ||
             !pco_ref_is_null(alu->iss.is[0]) ||
             !group_io_is(alu->iss.is[4], PCO_IO_FT0) ||
             !group_io_is(alu->iss.is[5], PCO_IO_FT1))
            continue;

         if (sel->hdr.w1p) {
            if (!group_io_is(smov->dest[1], PCO_IO_W1) ||
                !group_io_is(smov->src[3], PCO_IO_FT1) ||
                !group_io_is(smov->src[4], PCO_IO_IS5) ||
                !group_io_is(sel->iss.is[5], PCO_IO_FTE))
               continue;
         }

         pco_instr *ap0 = alu->instrs[PCO_OP_PHASE_0];
         pco_instr *ap1 = alu->instrs[PCO_OP_PHASE_1];
         if (!ap0 || !ap1 ||
             !group_io_is(ap0->dest[0], PCO_IO_FT0) ||
             !group_io_is(ap1->dest[0], PCO_IO_FT1))
            continue;

         pco_ref w0 = alu->dests.w[0];
         pco_ref w1 = alu->dests.w[1];
         if (!output_sat_temp(w0, 1) || !output_sat_temp(w1, 1) ||
             pco_refs_are_equal(w0, w1, true))
            continue;

         pco_ref tv = sel->srcs.s[3];
         pco_ref fv = sel->srcs.s[4];
         bool tv_is_w0 = pco_refs_are_equal(tv, w0, true) && pco_refs_are_equal(fv, w1, true);
         bool tv_is_w1 = pco_refs_are_equal(tv, w1, true) && pco_refs_are_equal(fv, w0, true);
         if (!tv_is_w0 && !tv_is_w1)
            continue;

         pco_ref fa_reg = sel->srcs.s[0];
         pco_ref fb_reg = sel->srcs.s[1];
         if (pco_ref_has_mods_set(fa_reg) || pco_ref_has_mods_set(fb_reg))
            continue;

         enum pco_tst_op_main zop = pco_instr_get_tst_op_main(stst);
         enum pco_tst_op_main cmp_op = _PCO_TST_OP_MAIN_COUNT;
         pco_ref cmp_x = pco_ref_null(), cmp_c = pco_ref_null();
         if (pco_refs_are_equal(fb_reg, w0, true) || pco_refs_are_equal(fb_reg, w1, true)) {
            /* fadd(-c, x) = x - c */
            cmp_x = fb_reg;
            cmp_c = fa_reg;
            if (zop == PCO_TST_OP_MAIN_GEZERO)      cmp_op = PCO_TST_OP_MAIN_GEQUAL;
            else if (zop == PCO_TST_OP_MAIN_GZERO)  cmp_op = PCO_TST_OP_MAIN_GREATER;
            else if (zop == PCO_TST_OP_MAIN_ZERO)   cmp_op = PCO_TST_OP_MAIN_EQUAL;
         } else if (pco_refs_are_equal(fa_reg, w0, true) || pco_refs_are_equal(fa_reg, w1, true)) {
            /* fadd(-x, c) = c - x */
            cmp_x = fa_reg;
            cmp_c = fb_reg;
            if (zop == PCO_TST_OP_MAIN_GEZERO)      cmp_op = PCO_TST_OP_MAIN_LEQUAL;
            else if (zop == PCO_TST_OP_MAIN_GZERO)  cmp_op = PCO_TST_OP_MAIN_LESS;
            else if (zop == PCO_TST_OP_MAIN_ZERO)   cmp_op = PCO_TST_OP_MAIN_EQUAL;
         }
         if (cmp_op == _PCO_TST_OP_MAIN_COUNT || !pco_ref_is_reg(cmp_c) ||
             pco_refs_are_equal(cmp_c, w0, true) || pco_refs_are_equal(cmp_c, w1, true))
            continue;

         unsigned free_s = UINT_MAX;
         if (pco_ref_is_null(alu->srcs.s[2]) &&
             ref_src_map_valid(cmp_c, PCO_IO_S2, NULL) &&
             pco_map_reg_bank_bits(cmp_c) <= 2 && pco_map_reg_index_bits(cmp_c) <= 8)
            free_s = 2;
         else if (pco_ref_is_null(alu->srcs.s[5]) &&
                  ref_src_map_valid(cmp_c, PCO_IO_S5, NULL) &&
                  pco_map_reg_bank_bits(cmp_c) <= 2 && pco_map_reg_index_bits(cmp_c) <= 8)
            free_s = 5;
         if (free_s == UINT_MAX)
            continue;

         bool w0_overwritten = pco_refs_are_equal(sel->dests.w[0], w0, true) ||
                               (sel->hdr.w1p && pco_refs_are_equal(sel->dests.w[1], w0, true));
         bool w1_overwritten = pco_refs_are_equal(sel->dests.w[0], w1, true) ||
                               (sel->hdr.w1p && pco_refs_are_equal(sel->dests.w[1], w1, true));
         if ((!w0_overwritten && igrp_temp_live_after(blk, sel, live_out, w0.val)) ||
             (!w1_overwritten && igrp_temp_live_after(blk, sel, live_out, w1.val)))
            continue;

         bool x_is_w0 = pco_refs_are_equal(cmp_x, w0, true);
         enum pco_tst_op_main final_op = x_is_w0 ? cmp_op : flip_f32_tst_op(cmp_op);
         if (final_op == _PCO_TST_OP_MAIN_COUNT)
            continue;

         sel->instrs[PCO_OP_PHASE_2_TST] = NULL;
         sel->instrs[PCO_OP_PHASE_2_MOV] = NULL;
         stst->parent_igrp = alu; ralloc_steal(alu, stst);
         smov->parent_igrp = alu; ralloc_steal(alu, smov);

         alu->srcs.s[free_s] = cmp_c;
         alu->iss.is[0] = pco_ref_io(free_s == 2 ? PCO_IO_S2 : PCO_IO_S5);
         alu->iss.is[1] = pco_ref_io(x_is_w0 ? PCO_IO_FT0 : PCO_IO_FTE);
         alu->iss.is[2] = pco_ref_io(x_is_w0 ? PCO_IO_FTE : PCO_IO_FT1);

         enum pco_io tv_io = tv_is_w0 ? PCO_IO_FT0 : PCO_IO_FT1;
         enum pco_io fv_io = tv_is_w0 ? PCO_IO_FT1 : PCO_IO_FT0;
         alu->iss.is[4] = pco_ref_io(fv_io);
         alu->iss.is[5] = sel->hdr.w1p ? pco_ref_io(fv_io) : pco_ref_null();

         stst->src[0] = pco_ref_io(PCO_IO_IS1);
         stst->src[1] = pco_ref_io(PCO_IO_IS2);
         pco_instr_set_tst_op_main(stst, final_op);
         pco_instr_set_phase2end(stst, true);

         smov->src[1] = pco_ref_io(tv_io);
         smov->src[2] = pco_ref_io(PCO_IO_IS4);
         if (sel->hdr.w1p) {
            smov->src[3] = pco_ref_io(tv_io);
            smov->src[4] = pco_ref_io(PCO_IO_IS5);
         }

         alu->instrs[PCO_OP_PHASE_2_TST] = stst;
         alu->instrs[PCO_OP_PHASE_2_MOV] = smov;
         alu->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(stst);
         alu->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(smov);
         alu->dests.w[0] = sel->dests.w[0];
         alu->dests.w[1] = sel->hdr.w1p ? sel->dests.w[1] : pco_ref_null();
         alu->hdr.w0p = true;
         alu->hdr.w1p = sel->hdr.w1p;
         alu->hdr.oporg = PCO_OPORG_P0_P1_P2;
         alu->variant.iss = pco_igrp_iss_variant(alu);

         list_del(&sel->link);
         ralloc_free(sel);
         blk_changed = true;
         any_changed = true;
      }
      if (blk_changed) {
         unsigned idx = 0;
         pco_foreach_igrp_in_block (g, blk)
            g->index = idx++;
      }
   }

   if (any_changed)
      recalculate_func_group_layout(func, func_start_offset, offset_bytes, last_igrp);
   return any_changed;
}

/* Fuse single-channel P0 scalar ALU + adjacent P2 pck.f16f16 into a single
 * P0_P2 group writing the same temp register. Keep the subsequent PIXOUT
 * .olchk writeback separate: folding .olchk w0=po onto a 3-source P0_P2
 * FMAD+PCK group with shared sources corrupts on-chip MRT clear/blend on
 * BXM-4-64. */
static bool fuse_single_f16_pack(pco_func *func,
                                 unsigned func_start_offset,
                                 unsigned *offset_bytes,
                                 pco_igrp **last_igrp)
{
   pco_shader *shader = func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !list_is_singular(&shader->funcs) || shader->data.common.spilled_temps ||
       !func->temps || func->temps > 64)
      return false;

   bool any_changed = false;
   pco_foreach_block_in_func (blk, func) {
      bool blk_changed = false;
      bool p1_progress = true;
      while (p1_progress) {
         p1_progress = false;
         pco_foreach_igrp_in_block (alu, blk) {
            if (alu->hdr.alutype != PCO_ALUTYPE_MAIN ||
                alu->hdr.oporg != PCO_OPORG_P0 || !alu->hdr.w0p || alu->hdr.w1p ||
                alu->hdr.rpt != 1 || alu->hdr.olchk || alu->hdr.end || alu->hdr.atom ||
                alu->hdr.cc != PCO_CC_E1_ZX ||
                alu->instrs[PCO_OP_PHASE_1] || alu->instrs[PCO_OP_PHASE_2_TST] ||
                alu->instrs[PCO_OP_PHASE_2_PCK] || alu->instrs[PCO_OP_PHASE_2_MOV] ||
                alu->instrs[PCO_OP_PHASE_BACKEND] ||
                !group_io_is(alu->iss.is[4], PCO_IO_FT0) ||
                !output_sat_temp(alu->dests.w[0], 1))
               continue;
            pco_instr *p0 = alu->instrs[PCO_OP_PHASE_0];
            if (!p0 ||
                (p0->op != PCO_OP_FADD && p0->op != PCO_OP_FMUL && p0->op != PCO_OP_FMAD) ||
                (p0->op == PCO_OP_FMAD && pco_instr_get_lp(p0)) ||
                !group_io_is(p0->dest[0], PCO_IO_FT0))
               continue;
            pco_igrp *pck_g = pco_next_igrp(alu);
            if (!pck_g || pck_g->parent_block != blk ||
                pck_g->hdr.alutype != PCO_ALUTYPE_MAIN ||
                pck_g->hdr.oporg != PCO_OPORG_P2 || !pck_g->hdr.w0p || pck_g->hdr.w1p ||
                pck_g->hdr.rpt != 1 || pck_g->hdr.olchk || pck_g->hdr.end || pck_g->hdr.atom ||
                pck_g->hdr.cc != PCO_CC_E1_ZX ||
                pck_g->instrs[PCO_OP_PHASE_0] || pck_g->instrs[PCO_OP_PHASE_1] ||
                pck_g->instrs[PCO_OP_PHASE_2_TST] || pck_g->instrs[PCO_OP_PHASE_2_MOV] ||
                pck_g->instrs[PCO_OP_PHASE_BACKEND])
               continue;
            pco_instr *pck = pck_g->instrs[PCO_OP_PHASE_2_PCK];
            if (!pck || pck->op != PCO_OP_PCK ||
                pco_instr_get_pck_fmt(pck) != PCO_PCK_FMT_F16F16 ||
                !group_io_is(pck_g->iss.is[0], PCO_IO_S2) ||
                !group_io_is(pck_g->iss.is[3], PCO_IO_FTE) ||
                !group_io_is(pck_g->iss.is[4], PCO_IO_FT2) ||
                !pco_refs_are_equal(pck_g->srcs.s[2], alu->dests.w[0], true) ||
                !pco_refs_are_equal(pck_g->dests.w[0], alu->dests.w[0], true))
               continue;

            pck_g->instrs[PCO_OP_PHASE_2_PCK] = NULL;
            pck->parent_igrp = alu;
            ralloc_steal(alu, pck);
            alu->instrs[PCO_OP_PHASE_2_PCK] = pck;
            alu->variant.instr[PCO_OP_PHASE_2_PCK].main =
               pck_g->variant.instr[PCO_OP_PHASE_2_PCK].main;
            alu->hdr.oporg = PCO_OPORG_P0_P2;
            alu->iss.is[0] = pco_ref_null();
            alu->iss.is[3] = pco_ref_io(PCO_IO_FT0);
            alu->iss.is[4] = pco_ref_io(PCO_IO_FT2);
            alu->variant.hdr = pco_igrp_hdr_variant(alu);
            alu->variant.iss = pco_igrp_iss_variant(alu);
            list_del(&pck_g->link);
            ralloc_free(pck_g);
            p1_progress = true;
            blk_changed = true;
            any_changed = true;
            break;
         }
      }

      if (blk_changed) {
         unsigned idx = 0;
         pco_foreach_igrp_in_block (g, blk)
            g->index = idx++;
      }
   }

   if (any_changed)
      recalculate_func_group_layout(func, func_start_offset, offset_bytes, last_igrp);
   return any_changed;
}

/* Sink a single-phase blend factor (e.g. 1 - alpha) computed into the peak
 * TEMP register immediately before a terminal PIXOUT rpt4 UNPCK to right
 * after the UNPCK into INTL0, avoiding any deschedule across .olchk while
 * reclaiming the peak TEMP register (often crossing an 8-temp USRM bucket). */
static bool sink_blend_factor_to_intern(pco_func *func, unsigned func_start_offset,
                                        unsigned *offset_bytes, pco_igrp **last_igrp)
{
   pco_shader *shader = func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !list_is_singular(&shader->funcs) || shader->data.common.spilled_temps ||
       func->temps <= 4 || func->temps > 64 || func->temps != shader->data.common.temps)
      return false;

   pco_ref i0 = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   bool any_changed = false;

   pco_foreach_block_in_func (blk, func) {
      bool blk_changed = false;
      pco_foreach_igrp_in_block (unpck, blk) {
         if (unpck->hdr.alutype != PCO_ALUTYPE_MAIN || unpck->hdr.rpt != 4 ||
             unpck->hdr.cc != PCO_CC_E1_ZX || unpck->hdr.end || unpck->hdr.atom ||
             !unpck->instrs[PCO_OP_PHASE_0] ||
             unpck->instrs[PCO_OP_PHASE_0]->op != PCO_OP_UNPCK ||
             unpck->instrs[PCO_OP_PHASE_1] || unpck->instrs[PCO_OP_PHASE_2_TST] ||
             unpck->instrs[PCO_OP_PHASE_2_PCK] || unpck->instrs[PCO_OP_PHASE_2_MOV] ||
             unpck->instrs[PCO_OP_PHASE_BACKEND] ||
             !pco_ref_is_temp(unpck->dests.w[0]) || pco_ref_is_idx_reg(unpck->dests.w[0]) ||
             pco_ref_get_chans(unpck->dests.w[0]) != 4 ||
             !pco_ref_is_null(unpck->dests.w[1]) ||
             !pco_ref_is_reg(unpck->srcs.s[0]) ||
             pco_ref_get_reg_class(unpck->srcs.s[0]) != PCO_REG_CLASS_PIXOUT)
            continue;

         pco_igrp *prev = pco_prev_igrp(unpck);
         if (!prev || prev->parent_block != blk ||
             prev->hdr.alutype != PCO_ALUTYPE_MAIN ||
             prev->hdr.oporg != PCO_OPORG_P0 || !prev->hdr.w0p || prev->hdr.w1p ||
             prev->hdr.rpt != 1 || prev->hdr.olchk || prev->hdr.end || prev->hdr.atom ||
             prev->hdr.cc != PCO_CC_E1_ZX ||
             !prev->instrs[PCO_OP_PHASE_0] ||
             !p0_pairable_with_p1(prev->instrs[PCO_OP_PHASE_0]->op) ||
             prev->instrs[PCO_OP_PHASE_1] || prev->instrs[PCO_OP_PHASE_2_TST] ||
             prev->instrs[PCO_OP_PHASE_2_PCK] || prev->instrs[PCO_OP_PHASE_2_MOV] ||
             prev->instrs[PCO_OP_PHASE_BACKEND] ||
             !output_sat_temp(prev->dests.w[0], 1) || igrp_uses_intern(prev))
            continue;

         unsigned rk = prev->dests.w[0].val;
         unsigned dst_base = unpck->dests.w[0].val;
         if (rk != func->temps - 1 || (rk >= dst_base && rk < dst_base + 4))
            continue;

         /* prev cannot read any register overwritten by unpck. */
         bool unk = false;
         uint64_t prev_reads = igrp_temp_access_mask(prev, false, &unk);
         if (unk || (prev_reads & BITFIELD64_RANGE(dst_base, 4)))
            continue;

         /* Scan contiguous non-descheduling blend groups right after unpck. */
         pco_igrp *last_use = NULL;
         bool ok = true;
         for (pco_igrp *g = pco_next_igrp(unpck); g && g->parent_block == blk;
              g = pco_next_igrp(g)) {
            if (g->hdr.alutype != PCO_ALUTYPE_MAIN || g->hdr.olchk || g->hdr.end ||
                g->hdr.atom || g->hdr.cc != PCO_CC_E1_ZX || g->hdr.rpt != 1 ||
                g->instrs[PCO_OP_PHASE_BACKEND])
               break;
            if (igrp_uses_intern(g)) {
               ok = false;
               break;
            }
            uint64_t r = igrp_temp_access_mask(g, false, &unk);
            uint64_t w = igrp_temp_access_mask(g, true, &unk);
            if (unk) {
               ok = false;
               break;
            }
            if (r & BITFIELD64_BIT(rk)) {
               for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s) {
                  if (pco_ref_is_temp(g->srcs.s[s]) && g->srcs.s[s].val == rk) {
                     if (pco_ref_get_chans(g->srcs.s[s]) != 1 ||
                         !ref_src_map_valid(i0, PCO_IO_S0 + s, NULL))
                        ok = false;
                  }
               }
               pco_foreach_phase_in_igrp (g, ph) {
                  pco_instr *op = g->instrs[ph];
                  pco_foreach_instr_src (s, op)
                     if (pco_ref_is_temp(*s))
                        ok = false;
               }
               last_use = g;
            }
            if (!ok || (w & BITFIELD64_BIT(rk)))
               break;
         }
         if (!ok || !last_use || !temp_dead_after_in_func(func, blk, last_use, rk) ||
             !intern0_dead_after_in_func(func, blk, last_use))
            continue;

         /* Ensure rk is unused outside prev and (unpck..last_use] so func->temps shrinks. */
         uint64_t other_used = 0;
         pco_foreach_block_in_func (ob, func) {
            pco_foreach_igrp_in_block (g, ob) {
               if (g == prev)
                  continue;
               bool in_span = false;
               if (ob == blk) {
                  for (pco_igrp *u = pco_next_igrp(unpck); u; u = pco_next_igrp(u)) {
                     if (u == g) {
                        in_span = true;
                        break;
                     }
                     if (u == last_use)
                        break;
                  }
               }
               if (in_span)
                  continue;
               other_used |= igrp_temp_access_mask(g, false, &unk);
               other_used |= igrp_temp_access_mask(g, true, &unk);
            }
         }
         if (unk || (other_used & BITFIELD64_BIT(rk)))
            continue;

         /* Move prev immediately after unpck, write to i0, rewrite reads to i0. */
         list_del(&prev->link);
         list_add(&prev->link, &unpck->link);
         prev->dests.w[0] = i0;
         for (pco_igrp *g = pco_next_igrp(prev); g; g = pco_next_igrp(g)) {
            for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
               if (pco_ref_is_temp(g->srcs.s[s]) && g->srcs.s[s].val == rk)
                  g->srcs.s[s] = i0;
            if (g == last_use)
               break;
         }
         shader->data.common.interns = MAX2(shader->data.common.interns, 1u);

         /* Recompute func->temps from actual used registers. */
         uint64_t all_used = 0;
         pco_foreach_block_in_func (ob, func) {
            pco_foreach_igrp_in_block (g, ob) {
               all_used |= igrp_temp_access_mask(g, false, &unk);
               all_used |= igrp_temp_access_mask(g, true, &unk);
            }
         }
         if (!unk && all_used) {
            unsigned max_temp = 64 - __builtin_clzll(all_used);
            if (max_temp > 0 && max_temp < func->temps)
               func->temps = shader->data.common.temps = max_temp;
         }

         blk_changed = true;
         any_changed = true;
         break;
      }
      if (blk_changed) {
         unsigned idx = 0;
         pco_foreach_igrp_in_block (g, blk)
            g->index = idx++;
      }
   }

   if (any_changed)
      recalculate_func_group_layout(func, func_start_offset, offset_bytes, last_igrp);
   return any_changed;
}

/* Replace the terminal U8888 pack (produced with skipped F32 blend lowering)
 * with the BVNC 36.56.104.183 packed F16SOP U8 src-alpha blend sequence
 * (scale + store), where scale blends R/G and store blends B while keeping
 * destination alpha. Both require a 1-byte TEMP (r0..r63) s0 source. */
static bool lower_packed_u8_blend_epilogue(pco_func *func, unsigned func_start_offset,
                                           unsigned *offset_bytes, pco_igrp **last_igrp)
{
   pco_shader *shader = func->parent_shader;
   enum pco_packed_u8_blend mode = shader->data.fs.packed_u8_blend;
   if (mode == PCO_PACKED_U8_BLEND_NONE)
      return false;

   pco_igrp *pack = *last_igrp;
   pco_igrp *extra_mov = NULL;
   if (!pack || !pack->hdr.end)
      return false;

   /* Handle optional non-folded trailing mbyp po0, rX. */
   if (pack->hdr.alutype == PCO_ALUTYPE_MAIN &&
       pack->instrs[PCO_OP_PHASE_0] &&
       pack->instrs[PCO_OP_PHASE_0]->op == PCO_OP_MBYP &&
       !pack->instrs[PCO_OP_PHASE_2_PCK] &&
       pco_ref_is_reg(pack->dests.w[0]) &&
       pco_ref_get_reg_class(pack->dests.w[0]) == PCO_REG_CLASS_PIXOUT) {
      pco_igrp *prev = pco_prev_igrp(pack);
      if (prev && prev->parent_block == pack->parent_block &&
          prev->instrs[PCO_OP_PHASE_2_PCK] &&
          prev->instrs[PCO_OP_PHASE_2_PCK]->op == PCO_OP_PCK &&
          pco_refs_are_equal(prev->dests.w[0], pack->srcs.s[0], true)) {
         extra_mov = pack;
         pack = prev;
      }
   }

   if (pack->hdr.alutype != PCO_ALUTYPE_MAIN || pack->hdr.rpt != 4 ||
       !pack->instrs[PCO_OP_PHASE_2_PCK] ||
       pack->instrs[PCO_OP_PHASE_2_PCK]->op != PCO_OP_PCK ||
       pco_instr_get_pck_fmt(pack->instrs[PCO_OP_PHASE_2_PCK]) != PCO_PCK_FMT_U8888 ||
       !pco_ref_is_reg(pack->srcs.s[2]) || pco_ref_is_idx_reg(pack->srcs.s[2]) ||
       pco_ref_get_chans(pack->srcs.s[2]) != 4)
      UNREACHABLE("packed_u8_blend expects terminal U8888 rpt4 pack");

   pco_block *blk = pack->parent_block;
   pco_ref src = pack->srcs.s[2];
   enum pco_reg_class scls = pco_ref_get_reg_class(src);
   unsigned base = src.val;
   pco_ref r0 = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
   pco_ref r1 = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
   pco_ref r2 = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
   pco_ref r3 = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);
   pco_ref alpha;
   unsigned min_temps = 4u;

   /* Both f16sop.src_alpha.scale and .store require a 1-byte lower_src
    * encoding (TEMP r0..r63): scale appends its s0 byte as the 4th byte of
    * a 3-source lower block (0xC1 0x40 0x00 <s2>). */
   if (scls == PCO_REG_CLASS_TEMP && base == 0) {
      alpha = r3;
   } else if (scls == PCO_REG_CLASS_TEMP && base + 3 < 64) {
      /* base >= 1 => base + 3 >= 4 > 2, so alpha is untouched by r0..r2. */
      pco_igrp *c01 = make_packed_blend_copy_igrp(func, blk,
                                                  r0, pco_ref_hwreg(base, scls),
                                                  r1, pco_ref_hwreg(base + 1, scls));
      pco_igrp *c2 = make_packed_blend_copy_igrp(func, blk,
                                                 r2, pco_ref_hwreg(base + 2, scls),
                                                 pco_ref_null(), pco_ref_null());
      list_addtail(&c01->link, &pack->link);
      list_addtail(&c2->link, &pack->link);
      alpha = pco_ref_hwreg(base + 3, PCO_REG_CLASS_TEMP);
      min_temps = MAX2(base + 4, 4u);
   } else {
      pco_igrp *c01 = make_packed_blend_copy_igrp(func, blk,
                                                  r0, pco_ref_hwreg(base, scls),
                                                  r1, pco_ref_hwreg(base + 1, scls));
      pco_igrp *c23 = make_packed_blend_copy_igrp(func, blk,
                                                  r2, pco_ref_hwreg(base + 2, scls),
                                                  r3, pco_ref_hwreg(base + 3, scls));
      list_addtail(&c01->link, &pack->link);
      list_addtail(&c23->link, &pack->link);
      alpha = r3;
      if (scls == PCO_REG_CLASS_TEMP)
         min_temps = MAX2(min_temps, base + 4);
   }

   assert(pco_ref_is_temp(alpha) && alpha.val < 64);
   pco_instr *scale_op = pco_f16sop_src_alpha_scale_(func,
                                                     pco_ref_hwreg(0, PCO_REG_CLASS_INTERN),
                                                     alpha, .olchk = true);
   pco_instr *store_op = pco_f16sop_src_alpha_store_(func,
                                                     pco_ref_hwreg(0, PCO_REG_CLASS_PIXOUT),
                                                     alpha, .olchk = true, .end = true);
   pco_igrp *g_scale = make_f16sop_blend_igrp(func, blk, scale_op);
   pco_igrp *g_store = make_f16sop_blend_igrp(func, blk, store_op);
   list_addtail(&g_scale->link, &pack->link);
   list_addtail(&g_store->link, &pack->link);

   list_del(&pack->link);
   ralloc_free(pack);
   if (extra_mov) {
      list_del(&extra_mov->link);
      ralloc_free(extra_mov);
   }

   if (min_temps > func->temps)
      func->temps = shader->data.common.temps = min_temps;
   shader->data.common.interns = MAX2(shader->data.common.interns, 1u);

   unsigned index = 0;
   pco_foreach_igrp_in_block (g, blk)
      g->index = index++;
   recalculate_func_group_layout(func, func_start_offset, offset_bytes, last_igrp);
   return true;
}

/* Do not set END on a repeated (rpt > 1) instruction group: under full
 * sample-rate MSAA with partial coverage and control flow, terminating a
 * repeated group (e.g. rpt4 pck from pco_opt_packed_pixout) corrupts USC slot
 * retirement/registers and triggers BIF0 page faults on concurrent batches.
 * Split END onto a trailing scalar NOP after all terminal group optimizations
 * so rpt=1 epilogues (such as f16sop) incur zero extra instructions.
 */
/* Lower a dual-phase Phase 0 fragment shader after ALL grouping and temp
 * optimization passes have finished, so po0..po3 stay protected as live-out
 * pixel outputs through every pass and can never be renamed or eliminated.
 * All po0..po3 writes are redirected to r(save_base + 0..3), copied into
 * common temps r0..r3 at the end of the last block, and terminated with
 * PHAS.IMM transitioning to Phase 1 at full MSAA sample rate.
 */
static void lower_dual_phase_igrps(pco_func *func, unsigned func_start_offset,
                                   unsigned *offset_bytes, pco_igrp **last_igrp)
{
   pco_shader *shader = func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT || !shader->data.fs.dual_phase_blend)
      return;

   const unsigned commontmp = shader->data.fs.phase1_commontmp;
   assert(commontmp >= 4 && !(commontmp & 3U));

   const unsigned save_base = MAX2(commontmp, func->temps);
   assert(save_base + 4 <= rogue_get_temps(shader->ctx->dev_info));

   unsigned written_mask = 0;
   pco_block *last_block = pco_func_last_block(func);
   pco_igrp *tail_nop = pco_last_igrp(last_block);
   if (tail_nop && tail_nop->hdr.alutype == PCO_ALUTYPE_CONTROL &&
       tail_nop->hdr.end && tail_nop->instrs[PCO_OP_PHASE_CTRL] &&
       tail_nop->instrs[PCO_OP_PHASE_CTRL]->op == PCO_OP_NOP) {
      list_del(&tail_nop->link);
      ralloc_free(tail_nop);
   }
   pco_foreach_block_in_func (blk, func) {
      pco_foreach_igrp_in_block (g, blk) {
         if (g->hdr.end) {
            g->hdr.end = false;
            pco_foreach_phase_in_igrp (g, phase) {
               pco_instr *ins = g->instrs[phase];
               if (ins && pco_instr_has_end(ins))
                  pco_instr_set_end(ins, false);
            }
         }
         bool touched_po = false;
         for (unsigned di = 0; di < ARRAY_SIZE(g->dests.w); di++) {
            pco_ref *w = &g->dests.w[di];
            if (pco_ref_is_reg(*w) &&
                pco_ref_get_reg_class(*w) == PCO_REG_CLASS_PIXOUT &&
                w->val < 4) {
               unsigned k = w->val;
               unsigned span = MAX2(g->hdr.rpt, pco_ref_get_chans(*w));
               written_mask |= BITFIELD_RANGE(k, MIN2(span, 4 - k));
               w->reg_class = PCO_REG_CLASS_TEMP;
               w->val = save_base + k;
               touched_po = true;
            }
         }
         if (touched_po) {
            g->hdr.olchk = false;
            pco_foreach_phase_in_igrp (g, phase) {
               pco_instr *ins = g->instrs[phase];
               if (!ins)
                  continue;
               if (pco_instr_has_olchk(ins))
                  pco_instr_set_olchk(ins, false);
               pco_foreach_instr_dest (d, ins) {
                  if (pco_ref_is_reg(*d) &&
                      pco_ref_get_reg_class(*d) == PCO_REG_CLASS_PIXOUT &&
                      d->val < 4) {
                     d->reg_class = PCO_REG_CLASS_TEMP;
                     d->val = save_base + d->val;
                  }
               }
            }
         }
      }
   }

   func->temps = MAX2(func->temps, save_base + 4);
   shader->data.common.temps = MAX2(shader->data.common.temps, func->temps);

   pco_builder b = pco_builder_create(func, pco_cursor_after_block(last_block));
   unsigned dummy_off = 0;
   for (unsigned k = 0; k < 4; k++) {
      pco_ref src = (written_mask & (1u << k)) ?
         pco_ref_hwreg(save_base + k, PCO_REG_CLASS_TEMP) :
         pco_ref_hwreg(0, PCO_REG_CLASS_CONST);
      pco_instr *mv = pco_mbyp_(func, pco_ref_hwreg(k, PCO_REG_CLASS_TEMP), src);
      list_inithead(&mv->link);
      pco_instr_to_igrp(&b, mv, pco_igrp_create(func), &dummy_off);
   }
   pco_ref addr_sh = pco_ref_hwreg(shader->data.fs.phase1_addr.start,
                                   PCO_REG_CLASS_SHARED);
   pco_instr *phas = pco_phas_imm_(func, addr_sh,
                                   .phas_end = false,
                                   .phase_rate = PCO_PHASE_RATE_SMP_FULL,
                                   .phas_commontmp = commontmp,
                                   .end = true);
   list_inithead(&phas->link);
   pco_instr_to_igrp(&b, phas, pco_igrp_create(func), &dummy_off);

   unsigned idx = 0;
   pco_foreach_block_in_func (blk, func) {
      pco_foreach_igrp_in_block (g, blk)
         g->index = idx++;
   }
   recalculate_func_group_layout(func, func_start_offset, offset_bytes, last_igrp);
}

static void split_repeated_end_igrp(pco_func *func, pco_igrp **last_igrp,
                                    unsigned *offset_bytes)
{
   pco_igrp *end_igrp = *last_igrp;
   if (!end_igrp || end_igrp->hdr.alutype == PCO_ALUTYPE_CONTROL ||
       !end_igrp->hdr.end || end_igrp->hdr.rpt <= 1)
      return;

   end_igrp->hdr.end = false;
   pco_foreach_phase_in_igrp (end_igrp, phase) {
      pco_instr *instr = end_igrp->instrs[phase];
      if (instr && pco_instr_has_end(instr))
         pco_instr_set_end(instr, false);
   }
   assert(end_igrp->variant.hdr == pco_igrp_hdr_variant(end_igrp));

   *offset_bytes = end_igrp->enc.offset + end_igrp->enc.len.total;
   pco_builder builder =
      pco_builder_create(func, pco_cursor_after_igrp(end_igrp));
   pco_instr *nop = pco_nop_(func, .end = true);
   list_inithead(&nop->link);
   pco_igrp *nop_igrp = pco_igrp_create(func);
   nop_igrp->index = end_igrp->index + 1;
   pco_instr_to_igrp(&builder, nop, nop_igrp, offset_bytes);
   *last_igrp = nop_igrp;
}

void (*pco_before_group_instrs)(pco_shader *shader);

bool pco_group_instrs(pco_shader *shader)
{
   pco_builder b;
   pco_igrp *igrp = NULL;
   unsigned offset_bytes = 0;
   bool dual_alu = debug_get_bool_option("PCO_DUAL_ALU", true);

   assert(!shader->is_grouped);
   /* Grouping rewrites PCO instructions without changing the source NIR. */
   shader->allows_output_fp_rewrites = check_output_fp_controls(shader, false);

   if (debug_get_bool_option("PCO_SCALAR_TEMP_REUSE", true))
      reuse_scalar_temps(shader);

   pco_block *alpha_block = mark_unread_sample_alpha(shader);
   bool paired_sample_waits;
   pco_block *local_wait_blocks[32];
   bool local_wait_paired[32];
   unsigned num_local_wait_blocks = 0;
   pco_block *sample_waits_block = schedule_sample_waits(shader, &paired_sample_waits,
                                                       local_wait_blocks,
                                                       local_wait_paired,
                                                       &num_local_wait_blocks,
                                                       ARRAY_SIZE(local_wait_blocks));
   schedule_compute_mem_waits(shader);

   pco_foreach_func_in_shader (func, shader) {
      unsigned func_start_offset = offset_bytes;
      eliminate_block_temp_copies(func);
      /* TODO: double check that *start* alignment is satisfied by
       * calc_align_padding when having multiple functions?
       */
      pco_igrp *masked_cmp = NULL;
      pco_foreach_block_in_func (block, func) {
         bool scalar_pair_block =
            dual_alu &&
            (shader->stage == MESA_SHADER_FRAGMENT ||
             shader->stage == MESA_SHADER_VERTEX) && !shader->is_internal &&
            !shader->data.common.spilled_temps && !func->num_params &&
            list_is_singular(&shader->funcs) && list_is_singular(&func->body) &&
            scalar_pair_block_safe(block);
         if (scalar_pair_block)
            reassign_block_pair_dests(block);
         pack_scalar_alu_selects(block, dual_alu);
         if (dual_alu)
            pair_scalar_alu_in_block(block);
         if (dual_alu &&
             (shader->stage == MESA_SHADER_FRAGMENT ||
              shader->stage == MESA_SHADER_VERTEX ||
              shader->stage == MESA_SHADER_COMPUTE) &&
             (!shader->is_internal || shader->data.fs.is_phase1_blend)) {
            pair_mixed_scalar_alu_in_block(block);
            if (!shader->is_internal && sink_scalar_alu_across_copy_in_block(block)) {
               pair_scalar_alu_in_block(block);
               pair_mixed_scalar_alu_in_block(block);
            }
         }

         bool folded_sat = false;
         PCO_PASS(folded_sat, shader, fold_output_sat_in_block, block);
         if (folded_sat && dual_alu) {
            pair_scalar_alu_in_block(block);
            if ((shader->stage == MESA_SHADER_FRAGMENT ||
                 shader->stage == MESA_SHADER_VERTEX ||
                 shader->stage == MESA_SHADER_COMPUTE) &&
                (!shader->is_internal || shader->data.fs.is_phase1_blend))
               pair_mixed_scalar_alu_in_block(block);
         }
         if (block == sample_waits_block) {
            pack_sample_coord_copies(block, false);
            redirect_dead_smp_coords(block);
            schedule_late_sample_waits(block);
            set_paired_sample_schedswap(block);
            /* Preserve the already chosen hints and both original fences.
             * Moving only a wait across independent coordinate preparation
             * lets a free counter issue before waiting for the other one.
             */
            if (paired_sample_waits)
               schedule_late_sample_waits_impl(block, true);
         } else {
            for (unsigned li = 0; li < num_local_wait_blocks; ++li) {
               if (block == local_wait_blocks[li]) {
                  redirect_dead_smp_coords(block);
                  schedule_late_sample_waits(block);
                  break;
               }
            }
         }

         /* Recheck physical uses while every sample still writes its
          * full span. Earlier scheduling and coordinate proofs saw that span.
          */
         if (block == alpha_block) {
            retain_unread_sample_alpha(block);
            /* Use the already-proven actual return spans for subsequent
             * scheduling. No new channel omissions are introduced here.
             */
            bool allow_scheduled = pvr_get_packed_bvnc(shader->ctx->dev_info) ==
                                   PVR_BVNC_PACK(36, 56, 104, 183);
            pco_foreach_instr_in_block (instr, block)
               trim_unread_sample_alpha(instr, allow_scheduled);
         }
         if (block == sample_waits_block && paired_sample_waits)
            schedule_ready_sample_issues(block);
         if (block == sample_waits_block && paired_sample_waits) {
            schedule_free_counter_issues(block);
            separate_sample_coordinates(block);
            share_sample_wait(block);
            pair_sample_coordinate_prepares(block);
            pair_final_sample_coordinate_adds(block);
            reuse_sample_coordinate_values(block);
            batch_first_sample_quartet(block);
            merge_adjacent_sample_waits(block);
         }

         pack_alu_zero_selects(block);
         pack_alu_minmax(block);
         if (dual_alu &&
             (shader->stage == MESA_SHADER_FRAGMENT ||
              shader->stage == MESA_SHADER_VERTEX ||
              shader->stage == MESA_SHADER_COMPUTE) && !shader->is_internal) {
            pair_across_scalar_window(block, false, scalar_pair_block);
            if (scalar_pair_block && shader->stage == MESA_SHADER_FRAGMENT)
               fold_dual_alu_compare(block);
            pair_across_scalar_window(block, true, scalar_pair_block);
         }
         predicate_masked_sfu(block);
         if (shader->stage == MESA_SHADER_FRAGMENT && !shader->is_internal)
            pair_output_copies(block);
         merge_initial_pixel_ditrp(block);
         reuse_native_perspective(block);
         if (shader->stage == MESA_SHADER_FRAGMENT && shader->data.fs.native_iterated_sampling) {
            pair_native_coordinate_copies(block);
            if (block == sample_waits_block) {
               overlap_native_iterated_sample(block);
               hoist_native_iterated_sample(block);
            }
         }

         /* The local scheduler proved that both counters were drained at
          * each pair it issued. Recheck the final physical dependencies
          * after the passes that still expect one request on each counter.
          */
         for (unsigned li = 0; li < num_local_wait_blocks; ++li) {
            if (block == local_wait_blocks[li] && local_wait_paired[li]) {
               merge_adjacent_sample_waits(block);
               break;
            }
         }

         if (shader->stage == MESA_SHADER_FRAGMENT && !shader->is_internal)
            pack_native_src_alpha_blend(block);
      }

      pco_foreach_block_in_func (block, func) {
         b = pco_builder_create(func, pco_cursor_before_block(block));
         pco_foreach_instr_in_block_safe (instr, block) {
            igrp = pco_igrp_create(func);
            if (instr->op == PCO_OP_BCMP_P0)
               masked_cmp = igrp;
            pco_instr_to_igrp(&b, instr, igrp, &offset_bytes);
         }
      }

      if (shader->stage == MESA_SHADER_FRAGMENT && !shader->is_internal &&
          !list_is_singular(&func->body)) {
         bool any_changed = false;
         pco_foreach_block_in_func (block, func) {
            if (!pco_first_igrp(block))
               continue;
            bool blk_changed = retire_dead_single_copy(func, block, func->temps);
            blk_changed |= pair_shared_addend_fmas(block, func);
            blk_changed |= dual_write_single_copy(block, func->temps);
            blk_changed |= fill_spare_phase1_with_copy(block, func->temps);
            blk_changed |= pair_shared_copy(block, func->temps, false);
            blk_changed |= pair_adjacent_copies(block, func->temps);
            blk_changed |= pair_zero_clamp_with_single_alu(block, func->temps);
            unsigned dummy_offset = 0;
            blk_changed |= compact_single_phase_pairs(block, func->temps, &dummy_offset, false);
            any_changed |= blk_changed;
         }
         if (igrp && igrp->hdr.end && !shader->data.common.spilled_temps &&
             (!shader->nir ||
              shader->nir->info.float_controls_execution_mode == 0) &&
             PVR_HAS_FEATURE(shader->ctx->dev_info, usc_f16sop_u8) &&
             pack_f16sop_output(igrp, func->temps, false, true)) {
            any_changed = true;
            pair_terminal_f16sop_alu(igrp, func->temps);
         }
         if (any_changed)
            recalculate_func_group_layout(func, func_start_offset, &offset_bytes, &igrp);
      }

      /* Ensure the final instruction group has a total size and offset
       * that are a multiple of the icache alignment.
       */
      extend_masked_sfu_slice(masked_cmp, &offset_bytes);
      pco_igrp *clamp_select = reuse_clamp_predicate(masked_cmp, &offset_bytes);
      if (shader->stage == MESA_SHADER_FRAGMENT && !shader->is_internal &&
          list_is_singular(&shader->funcs) && list_is_singular(&func->body)) {
         fold_terminal_color_copy(igrp, &offset_bytes);
         promote_initial_length_accumulator(igrp, clamp_select, &offset_bytes);
         pco_igrp *packed = fold_packed_blue_alpha(igrp, clamp_select, &offset_bytes);
         if (packed) {
            igrp = packed;
            balance_scalar_read_parity(igrp->parent_block, func->temps);
            advance_ready_rsq(igrp->parent_block, func->temps);
            igrp = fuse_packed_color_arithmetic(igrp, clamp_select);
            recalculate_group_layout(igrp->parent_block, &offset_bytes);
         } else {
            pco_block *block = igrp->parent_block;
            bool product_preamble =
               shader->uniform_preamble && !shader->data.fs.uniform_results.count;
            bool changed = pair_lighting_accumulators(block, func->temps);
            changed |= dual_write_single_copy(block, func->temps);
            changed |= fill_spare_phase1_with_copy(block, func->temps);
            changed |= pair_shared_addend_fmas(block, func);
            changed |= pair_shared_copy(block, func->temps, false);
            changed |= pair_adjacent_copies(block, func->temps);
            changed |= dual_write_copied_result(block, func->temps);
            if (shader->data.fs.native_iterated_sampling ||
                shader->data.fs.allow_iterated_sampling) {
               changed |= pair_shared_copy(block, func->temps, true);
               changed |= pair_fmas_with_shared_inputs(block, func->temps);
            }
            changed |= fold_clamp_into_paired_fma(block, func->temps);
            changed |= pair_terminal_alpha_copy(block, func->temps);
            changed |= forward_normalization_reciprocal(block, func->temps);
            changed |= pair_normalization_with_light_vector(block, func->temps);
            changed |= pair_diffuse_clamp_with_exponent(block, func->temps);
            changed |= pair_zero_clamp_with_single_alu(block, func->temps);
            if (shader->data.fs.native_iterated_sampling ||
                shader->data.fs.allow_iterated_sampling) {
               changed |= pair_fma_clamp_with_exponent(block, func->temps);
               changed |= pair_multiplies_before_clamp(block, func->temps);
            }
            bool forwarded_power = false;
            if (product_preamble &&
                PVR_HAS_FEATURE(shader->ctx->dev_info, usc_f16sop_u8) &&
                pack_f16sop_output(igrp, func->temps, true, true)) {
               changed = true;
               if (pair_dynamic_alpha_arithmetic(igrp, func->temps))
                  forwarded_power = forward_paired_power_through_internal(igrp, func->temps);
               else
                  pair_terminal_f16sop_alu(igrp, func->temps);
            } else if (!product_preamble &&
                       (!shader->nir ||
                        shader->nir->info.float_controls_execution_mode == 0) &&
                       PVR_HAS_FEATURE(shader->ctx->dev_info, usc_f16sop_u8)) {
               if (pack_f16sop_output(igrp, func->temps, false, true)) {
                  changed = true;
                  pair_terminal_f16sop_alu(igrp, func->temps);
               }
            }
            bool reused_reciprocal = reuse_reciprocal_input(block);
            if (reused_reciprocal) {
               changed = true;
               pair_products_with_length(block, func->temps);
            }
            if (forwarded_power)
               forward_paired_reflection_scale(igrp, func->temps);
            if (forwarded_power && reused_reciprocal) {
               balance_scalar_read_parity(block, func->temps);
               forward_dot_products(igrp, func->temps);
               fill_normalization_rsq_latency(block, func->temps);
               changed |= forward_packed_blue(igrp, func->temps);
            }
            if (block == sample_waits_block)
               changed |= forward_sample_sum(igrp, func->temps);
            if (changed)
               recalculate_group_layout(block, &offset_bytes);
         }
      } else if (shader->stage == MESA_SHADER_FRAGMENT &&
                 shader->data.fs.is_phase1_blend &&
                 list_is_singular(&shader->funcs) &&
                 list_is_singular(&func->body)) {
         pco_block *block = igrp->parent_block;
         bool changed = false;
         if ((!shader->nir ||
              shader->nir->info.float_controls_execution_mode == 0) &&
             PVR_HAS_FEATURE(shader->ctx->dev_info, usc_f16sop_u8) &&
             pack_f16sop_output(igrp, func->temps, false, true)) {
            changed = true;
            pair_terminal_f16sop_alu(igrp, func->temps);
         }
         if (changed)
            recalculate_group_layout(block, &offset_bytes);
         if (compact_single_phase_pairs(block, func->temps, &offset_bytes, true))
            igrp = pco_last_igrp(block);
      }
      if (shader->stage == MESA_SHADER_VERTEX && !shader->is_internal &&
          list_is_singular(&shader->funcs) && list_is_singular(&func->body) &&
          pco_cf_node_head(&func->body) == &igrp->parent_block->cf_node) {
         pco_block *block = igrp->parent_block;
         bool changed = dual_write_single_copy(block, func->temps);
         changed |= fill_spare_phase1_with_copy(block, func->temps);
         changed |= pair_shared_copy(block, func->temps, false);
         changed |= pair_adjacent_copies(block, func->temps);
         changed |= dual_write_copied_result(block, func->temps);
         if (changed) {
            recalculate_group_layout(block, &offset_bytes);
            igrp = pco_last_igrp(block);
         }
         if (compact_single_phase_pairs(igrp->parent_block, func->temps, &offset_bytes, true))
            igrp = pco_last_igrp(igrp->parent_block);
         igrp = forward_vertex_outputs(igrp, &offset_bytes);
         compact_temps(igrp->parent_block, &offset_bytes);
         reuse_dead_vertex_inputs(igrp, &offset_bytes);
      }
      if (shader->stage == MESA_SHADER_FRAGMENT && !shader->is_internal &&
          shader->data.fs.allow_iterated_sampling && list_is_singular(&shader->funcs) &&
          list_is_singular(&func->body) && pco_cf_node_head(&func->body) == &igrp->parent_block->cf_node) {
         rename_final_iterator_result(igrp->parent_block, &offset_bytes);
         batch_entry_samples(igrp->parent_block, &offset_bytes);
      }
      if (shader->stage == MESA_SHADER_FRAGMENT && !shader->is_internal &&
          list_is_singular(&shader->funcs) && list_is_singular(&func->body) &&
          pco_cf_node_head(&func->body) == &igrp->parent_block->cf_node) {
         if (compact_single_phase_pairs(igrp->parent_block, func->temps, &offset_bytes, true))
            igrp = pco_last_igrp(igrp->parent_block);
         merge_repeated_zero_selects(igrp->parent_block, &offset_bytes);
         if (compact_temps(igrp->parent_block, &offset_bytes)) {
            if (shader->data.fs.allow_iterated_sampling) {
               rename_final_iterator_result(igrp->parent_block, &offset_bytes);
               batch_entry_samples(igrp->parent_block, &offset_bytes);
            }
            igrp = pco_last_igrp(igrp->parent_block);
         }
         if (balance_scalar_read_parity(igrp->parent_block, func->temps))
            recalculate_group_layout(igrp->parent_block, &offset_bytes);
         predicate_zero_clamped_power(igrp->parent_block, &offset_bytes);
      }
      reuse_terminal_unpck_dests(func, igrp, &offset_bytes);
      coalesce_terminal_if_pack(func, func_start_offset, &offset_bytes, &igrp);
      parallelize_cubic_fmad(func, func_start_offset, &offset_bytes, &igrp);
      fuse_alu_with_pcmp(func, func_start_offset, &offset_bytes, &igrp);
      fuse_paired_alu_with_csel(func, func_start_offset, &offset_bytes, &igrp);
      fuse_single_f16_pack(func, func_start_offset, &offset_bytes, &igrp);
      sink_blend_factor_to_intern(func, func_start_offset, &offset_bytes, &igrp);
      lower_packed_u8_blend_epilogue(func, func_start_offset, &offset_bytes, &igrp);
      lower_dual_phase_igrps(func, func_start_offset, &offset_bytes, &igrp);
      split_repeated_end_igrp(func, &igrp, &offset_bytes);
      calc_align_padding(igrp, &offset_bytes);
   }

   shader->is_grouped = true;
   return true;
}
