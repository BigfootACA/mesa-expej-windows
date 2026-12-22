/*
 * Copyright (c) 2026 Shawn Chain
 *
 * SPDX-License-Identifier: MIT
 */

#include "common/pvr_iface.h"
#include "pdsc/pdsc.h"
#include "pdsc/pdsc_internal.h"

/* O(1) GPU-looping VDM PDS step program for vkCmdDraw[Indexed]IndirectCount.
 *
 * Invoked in a self-linking VDM control-stream loop:
 *   loop_vdm:
 *     VDMCTRL_PDS_STATE (this program)
 *     VDMCTRL_INDEX_LIST0 (empty sync waiting for DOUTV)
 *     VDMCTRL_STREAM_LINK -> exec_vdm
 *   exec_vdm:
 *     [0..4] (indexed) or [0..3] (arrays): overwritten each step by this program
 *     [5..6] (indexed) or [4..5] (arrays): fixed VDMCTRL_STREAM_LINK -> loop_vdm
 *
 * On each step:
 *   1. Loads count from countBuffer, clamps to maxDrawCount, and loads current
 *      draw_idx from state_bo[0].
 *   2. If draw_idx < limit: loads VkDraw[Indexed]IndirectCommand at
 *      arg_base + draw_idx * stride, updates ptemp[0]=baseVertex,
 *      ptemp[1]=baseInstance, ptemp[3]=draw_idx, writes VDMCTRL_INDEX_LIST0..4
 *      into exec_vdm, and stores draw_idx + 1 to state_bo[0].
 *   3. If draw_idx >= limit: resets state_bo[0] = 0 (for command-buffer reuse)
 *      and writes VDMCTRL_STREAM_RETURN into exec_vdm[0] to exit immediately.
 */
static inline pdsc_program *
pdsc_draw_indirect_count_loop_gen(void *mem_ctx,
                                  enum pdsc_feature features,
                                  bool indexed)
{
   pdsc_program *p =
      pdsc_program_create(mem_ctx,
                          features,
                          indexed ? "draw_indirect_count_indexed"
                                  : "draw_indirect_count_arrays");

   /* Patched constants. */
   ALLOC_CONST64(p,
                 count_dword_select,
                 PVR_DRAW_INDIRECT_LOOP_PATCH_ID_COUNT_DWORD_SELECT);
   ALLOC_CONST64(p,
                 max_draw_count,
                 PVR_DRAW_INDIRECT_LOOP_PATCH_ID_MAX_DRAW_COUNT);
   ALLOC_CONST64(p, arg_base, PVR_DRAW_INDIRECT_LOOP_PATCH_ID_ARG_BASE);
   ALLOC_CONST32(p, arg_stride, PVR_DRAW_INDIRECT_LOOP_PATCH_ID_ARG_STRIDE);
   ALLOC_CONST64(p,
                 arg_ld_flags,
                 PVR_DRAW_INDIRECT_LOOP_PATCH_ID_ARG_LD_FLAGS);
   pdsc_ref arg_ld_flags_c2 = pdsc_ref_null();
   if (!indexed) {
      arg_ld_flags_c2 =
         pdsc_alloc_const64(p,
                            "arg_ld_flags_c2",
                            PDSC_TYPE_IMM,
                            PVR_DRAW_INDIRECT_LOOP_PATCH_ID_ARG_LD_FLAGS_C2);
   }
   pdsc_ref idx_base = pdsc_ref_null();
   pdsc_ref idx_stride = pdsc_ref_null();
   if (indexed) {
      idx_base =
         pdsc_alloc_const64(p,
                            "idx_base",
                            PDSC_TYPE_IMM,
                            PVR_DRAW_INDIRECT_LOOP_PATCH_ID_IDX_BASE);
      idx_stride =
         pdsc_alloc_const32(p,
                            "idx_stride",
                            PDSC_TYPE_IMM,
                            PVR_DRAW_INDIRECT_LOOP_PATCH_ID_IDX_STRIDE);
   }
   ALLOC_CONST32(p, idx_header, PVR_DRAW_INDIRECT_LOOP_PATCH_ID_IDX_HEADER);
   ALLOC_CONST32(p, vdm_ret_word, PVR_DRAW_INDIRECT_LOOP_PATCH_ID_VDM_RET_WORD);
   ALLOC_CONST64(p,
                 state_st_src0,
                 PVR_DRAW_INDIRECT_LOOP_PATCH_ID_STATE_ST_SRC0);
   ALLOC_CONST64(p,
                 state_flush_ld_src0,
                 PVR_DRAW_INDIRECT_LOOP_PATCH_ID_STATE_FLUSH_LD_SRC0);
   ALLOC_CONST64(p,
                 vdm_st_draw_src0,
                 PVR_DRAW_INDIRECT_LOOP_PATCH_ID_VDM_ST_DRAW_SRC0);
   ALLOC_CONST64(p,
                 vdm_st_ret_src0,
                 PVR_DRAW_INDIRECT_LOOP_PATCH_ID_VDM_ST_RET_SRC0);
   ALLOC_CONST64(p,
                 vdm_flush_ld_src0,
                 PVR_DRAW_INDIRECT_LOOP_PATCH_ID_VDM_FLUSH_LD_SRC0);

   /* Fixed immediates. */
   pdsc_ref zero32 =
      pdsc_alloc_const32(p, "zero32", PDSC_TYPE_IMM, PDSC_CONST_PATCH_ID_NONE);
   pdsc_assign_const32(p, zero32, 0);
   pdsc_ref one32 =
      pdsc_alloc_const32(p, "one32", PDSC_TYPE_IMM, PDSC_CONST_PATCH_ID_NONE);
   pdsc_assign_const32(p, one32, 1);
   pdsc_ref mask_low4 =
      pdsc_alloc_const64(p, "mask_low4", PDSC_TYPE_IMM, PDSC_CONST_PATCH_ID_NONE);
   pdsc_assign_const64(p, mask_low4, UINT64_C(0xf));
   pdsc_ref mask_align16 =
      pdsc_alloc_const64(p,
                         "mask_align16",
                         PDSC_TYPE_IMM,
                         PDSC_CONST_PATCH_ID_NONE);
   pdsc_assign_const64(p, mask_align16, ~UINT64_C(0xf));

   /* Fixed persistent temps matching VDM indirect-draw ABI. */
   DECL_PTEMP32(p, p_base_vertex, 0);
   DECL_PTEMP32(p, p_base_instance, 1);
   DECL_PTEMP32(p, p_draw_id, 3);

   /* Temporaries (32 dwords total, all 64-bit temps even-aligned). */
   ALLOC_TEMP64_ARRAY(p, arg_buf, 4);   /* t[0..7] */
   ALLOC_TEMP64(p, state_buf);          /* t[8..9] */
   ALLOC_TEMP32_ARRAY(p, vdm_out, 5);   /* t[10..14] */
   ALLOC_TEMP64(p, limit64);            /* t[16..17] */
   ALLOC_TEMP64(p, tmp64_a);            /* t[18..19] */
   ALLOC_TEMP64(p, tmp64_b);            /* t[20..21] */
   ALLOC_TEMP64(p, mask_tmp64);         /* t[22..23] */
   ALLOC_TEMP32(p, w0);                 /* t[24] */
   ALLOC_TEMP32(p, w1);                 /* t[25] */
   ALLOC_TEMP32(p, w2);                 /* t[26] */
   ALLOC_TEMP32(p, w3);                 /* t[27] */
   ALLOC_TEMP32(p, w4);                 /* t[28] */
   ALLOC_TEMP64(p, flush_tmp);          /* t[30..31] */

   pdsc_save_ref(p,
                 PVR_DRAW_INDIRECT_LOOP_REF_ID_ARG_LD_DEST,
                 pdsc_ref_elem64(arg_buf, 0));
   pdsc_save_ref(p,
                 PVR_DRAW_INDIRECT_LOOP_REF_ID_STATE_ST_SRC,
                 pdsc_ref_lo32(state_buf));
   pdsc_save_ref(p,
                 PVR_DRAW_INDIRECT_LOOP_REF_ID_VDM_OUT_SRC,
                 pdsc_ref_elem32(vdm_out, 0));
   pdsc_save_ref(p, PVR_DRAW_INDIRECT_LOOP_REF_ID_FLUSH_LD_DEST, flush_tmp);

   const pdsc_ref ab_words[] = {
      pdsc_ref_lo32(pdsc_ref_elem64(arg_buf, 0)),
      pdsc_ref_hi32(pdsc_ref_elem64(arg_buf, 0)),
      pdsc_ref_lo32(pdsc_ref_elem64(arg_buf, 1)),
      pdsc_ref_hi32(pdsc_ref_elem64(arg_buf, 1)),
      pdsc_ref_lo32(pdsc_ref_elem64(arg_buf, 2)),
      pdsc_ref_hi32(pdsc_ref_elem64(arg_buf, 2)),
      pdsc_ref_lo32(pdsc_ref_elem64(arg_buf, 3)),
      pdsc_ref_hi32(pdsc_ref_elem64(arg_buf, 3)),
   };

   /* 1. Load 16-byte aligned count chunk into arg_buf[0..1] and loop state. */
   pdsc_ld(p,
           pdsc_ref_elem64(arg_buf, 0),
           PVR_DRAW_INDIRECT_LOOP_REF_ID_COUNT_LD_DEST,
           PVR_DRAW_INDIRECT_LOOP_PATCH_ID_COUNT_LD_SRC0,
           false);
   pdsc_ld(p,
           state_buf,
           PVR_DRAW_INDIRECT_LOOP_REF_ID_STATE_LD_DEST,
           PVR_DRAW_INDIRECT_LOOP_PATCH_ID_STATE_LD_SRC0,
           false);
   pdsc_wdf(p);

   /* Extract the 32-bit count dword and clamp to maxDrawCount. */
   pdsc_mov64(p, tmp64_a, count_dword_select);
   pdsc_limm(p, pdsc_ref_lo32(limit64), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(limit64), pdsc_ref_imm(0));

   for (uint32_t i = 0; i < 4; i++) {
      pdsc_cmp(p, tmp64_a, pdsc_ref_imm(i), .cop = PDSC_COP_EQ);
      pdsc_setc(p, PDSC_PRED_P0);
      pdsc_mov32(p, pdsc_ref_lo32(limit64), ab_words[i], .cc = true);
   }

   pdsc_cmp(p, limit64, max_draw_count, .cop = PDSC_COP_GT);
   pdsc_setc(p, PDSC_PRED_P0);
   pdsc_mov64(p, limit64, max_draw_count, .cc = true);

   /* Zero-extend draw_idx in state_buf and check draw_idx < limit. */
   pdsc_limm(p, pdsc_ref_hi32(state_buf), pdsc_ref_imm(0));
   pdsc_cmp(p, state_buf, limit64, .cop = PDSC_COP_LT);
   pdsc_instr_t bra_done = pdsc_branch_push(p, PDSC_PRED_P0, true);

   /* 2. Active draw path (draw_idx < limit). */
   pdsc_mov32(p, p_draw_id, pdsc_ref_lo32(state_buf));

   /* cur_arg_addr = draw_idx * arg_stride + arg_base */
   pdsc_mad(p, tmp64_a, pdsc_ref_lo32(state_buf), arg_stride, arg_base);

   /* sub_dw = (cur_arg_addr & 0xf) >> 2 */
   pdsc_mov64(p, mask_tmp64, mask_low4);
   pdsc_sftlp64(p,
                tmp64_b,
                tmp64_a,
                mask_tmp64,
                pdsc_ref_null(),
                .lop = PDSC_LOP_AND);
   pdsc_shr64(p, tmp64_b, tmp64_b, 2);

   /* aligned_addr = cur_arg_addr & ~0xfULL */
   pdsc_mov64(p, mask_tmp64, mask_align16);
   pdsc_sftlp64(p,
                tmp64_a,
                tmp64_a,
                mask_tmp64,
                pdsc_ref_null(),
                .lop = PDSC_LOP_AND);

   /* Dynamic LD64 from aligned_addr into arg_buf[0..3]. */
   pdsc_mov64(p, mask_tmp64, arg_ld_flags);
   if (!indexed) {
      /* For 16-byte DrawIndirect commands at 16-byte alignment, load only 16B
       * (count8=2) so a buffer ending on a 4KB page boundary cannot over-read.
       */
      pdsc_cmp(p, tmp64_b, pdsc_ref_imm(0), .cop = PDSC_COP_EQ);
      pdsc_setc(p, PDSC_PRED_P0);
      pdsc_mov64(p, mask_tmp64, arg_ld_flags_c2, .cc = true);
   }
   pdsc_sftlp64(p,
                tmp64_a,
                tmp64_a,
                mask_tmp64,
                pdsc_ref_null(),
                .lop = PDSC_LOP_OR);
   pdsc_ld64(p, tmp64_a);
   pdsc_wdf(p);

   /* Select command dwords based on sub_dw (0..3). */
   pdsc_limm(p, w0, pdsc_ref_imm(0));
   pdsc_limm(p, w1, pdsc_ref_imm(0));
   pdsc_limm(p, w2, pdsc_ref_imm(0));
   pdsc_limm(p, w3, pdsc_ref_imm(0));
   if (indexed)
      pdsc_limm(p, w4, pdsc_ref_imm(0));

   for (uint32_t s = 0; s < 4; s++) {
      pdsc_cmp(p, tmp64_b, pdsc_ref_imm(s), .cop = PDSC_COP_EQ);
      pdsc_setc(p, PDSC_PRED_P0);
      pdsc_mov32(p, w0, ab_words[s + 0], .cc = true);
      pdsc_mov32(p, w1, ab_words[s + 1], .cc = true);
      pdsc_mov32(p, w2, ab_words[s + 2], .cc = true);
      pdsc_mov32(p, w3, ab_words[s + 3], .cc = true);
      if (indexed)
         pdsc_mov32(p, w4, ab_words[s + 4], .cc = true);
   }

   if (indexed) {
      /* w0=indexCount, w1=instanceCount, w2=firstIndex, w3=vertexOffset, w4=firstInstance */
      pdsc_mov32(p, p_base_vertex, w3);
      pdsc_mov32(p, p_base_instance, w4);

      pdsc_mad(p, tmp64_a, w2, idx_stride, idx_base);
      pdsc_or32(p,
                pdsc_ref_elem32(vdm_out, 0),
                pdsc_ref_hi32(tmp64_a),
                idx_header);
      pdsc_mov32(p, pdsc_ref_elem32(vdm_out, 1), pdsc_ref_lo32(tmp64_a));
      pdsc_mov32(p, pdsc_ref_elem32(vdm_out, 2), w0);
      pdsc_add32(p, pdsc_ref_elem32(vdm_out, 3), w1, one32, .sna = true);
      pdsc_mov32(p, pdsc_ref_elem32(vdm_out, 4), w3);

      /* Suppress draw when instanceCount == 0 (avoiding 0 - 1 wrap). */
      pdsc_mov32(p, pdsc_ref_lo32(tmp64_b), w1);
      pdsc_limm(p, pdsc_ref_hi32(tmp64_b), pdsc_ref_imm(0));
      pdsc_cmp(p, tmp64_b, pdsc_ref_imm(0), .cop = PDSC_COP_EQ);
      pdsc_setc(p, PDSC_PRED_P0);
      pdsc_limm(p, pdsc_ref_elem32(vdm_out, 2), pdsc_ref_imm(0), .cc = true);
      pdsc_limm(p, pdsc_ref_elem32(vdm_out, 3), pdsc_ref_imm(0), .cc = true);
   } else {
      /* w0=vertexCount, w1=instanceCount, w2=firstVertex, w3=firstInstance */
      pdsc_mov32(p, p_base_vertex, w2);
      pdsc_mov32(p, p_base_instance, w3);

      pdsc_mov32(p, pdsc_ref_elem32(vdm_out, 0), idx_header);
      pdsc_mov32(p, pdsc_ref_elem32(vdm_out, 1), w0);
      pdsc_add32(p, pdsc_ref_elem32(vdm_out, 2), w1, one32, .sna = true);
      pdsc_mov32(p, pdsc_ref_elem32(vdm_out, 3), w2);

      /* Suppress draw when instanceCount == 0 (avoiding 0 - 1 wrap). */
      pdsc_mov32(p, pdsc_ref_lo32(tmp64_b), w1);
      pdsc_limm(p, pdsc_ref_hi32(tmp64_b), pdsc_ref_imm(0));
      pdsc_cmp(p, tmp64_b, pdsc_ref_imm(0), .cop = PDSC_COP_EQ);
      pdsc_setc(p, PDSC_PRED_P0);
      pdsc_limm(p, pdsc_ref_elem32(vdm_out, 1), pdsc_ref_imm(0), .cc = true);
      pdsc_limm(p, pdsc_ref_elem32(vdm_out, 2), pdsc_ref_imm(0), .cc = true);
   }

   /* Store updated VDMCTRL_INDEX_LIST block and advance draw_idx. */
   pdsc_st32(p, vdm_st_draw_src0);
   pdsc_add32(p, pdsc_ref_lo32(state_buf), pdsc_ref_lo32(state_buf), one32);
   pdsc_instr_t bra_exit = pdsc_branch_push(p, PDSC_PRED_KEEP, false);

   /* 3. Exit path (draw_idx >= limit): reset draw_idx=0 and emit STREAM_RETURN. */
   pdsc_branch_pop(p, bra_done);
   pdsc_limm(p, pdsc_ref_lo32(state_buf), pdsc_ref_imm(0));
   pdsc_mov32(p, pdsc_ref_elem32(vdm_out, 0), vdm_ret_word);
   pdsc_st32(p, vdm_st_ret_src0);

   /* 4. Shared flush & return to VDM. */
   pdsc_branch_pop(p, bra_exit);
   pdsc_st32(p, state_st_src0);
   pdsc_ld64(p, state_flush_ld_src0);
   pdsc_ld64(p, vdm_flush_ld_src0);
   pdsc_wdf(p);

   pdsc_dout(p,
             state_buf,
             zero32,
             pdsc_ref_null(),
             .dstdout = PDSC_DSTDOUT_V,
             .end = true);

   return p;
}

static inline pdsc_program *
pdsc_draw_indirect_count_indexed_gen(void *mem_ctx, enum pdsc_feature features)
{
   return pdsc_draw_indirect_count_loop_gen(mem_ctx, features, true);
}

static inline pdsc_program *
pdsc_draw_indirect_count_arrays_gen(void *mem_ctx, enum pdsc_feature features)
{
   return pdsc_draw_indirect_count_loop_gen(mem_ctx, features, false);
}
