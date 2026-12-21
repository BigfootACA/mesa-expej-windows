/*
 * Copyright (c) 2026 Shawn Chain
 *
 * SPDX-License-Identifier: MIT
 */

#include "common/pvr_iface.h"
#include "pdsc/pdsc.h"
#include "pdsc/pdsc_internal.h"

/* VDM PDS guard for vkCmdDraw[Indexed]IndirectCount.
 *
 * Runs right after the standard draw-indirect PDS program has written the
 * VDMCTRL_INDEX_LIST block for draw index `i`. Loads the 32-bit draw count
 * from countBuffer and, if `count < (i + 1)` (i.e. `i >= count`), overwrites
 * the block's index_count and index_instance_count words with 0 and flushes
 * the write before returning via DOUTV.
 */
static inline pdsc_program *
pdsc_draw_indirect_count_gen(void *mem_ctx, enum pdsc_feature features)
{
   pdsc_program *p =
      pdsc_program_create(mem_ctx, features, "draw_indirect_count");

   ALLOC_CONST64(p,
                 dword_select,
                 PVR_DRAW_INDIRECT_COUNT_PATCH_ID_COUNT_DWORD_SELECT);
   ALLOC_CONST64(p,
                 draw_index_plus_1,
                 PVR_DRAW_INDIRECT_COUNT_PATCH_ID_DRAW_INDEX_PLUS_1);
   pdsc_ref zero32 =
      pdsc_alloc_const32(p, "zero32", PDSC_TYPE_IMM, PDSC_CONST_PATCH_ID_NONE);
   pdsc_assign_const32(p, zero32, 0);

   ALLOC_TEMP64(p, sel);
   ALLOC_TEMP64(p, count_val);
   ALLOC_TEMP64(p, flush_tmp);
   ALLOC_TEMP32_ARRAY(p, zeros, 2);

   /* 16-byte aligned load of the 16 bytes containing the 32-bit draw count. */
   ALLOC_TEMP64_ARRAY(p, count_buf, 2);
   const pdsc_ref cb_words[] = {
      pdsc_ref_lo32(pdsc_ref_elem64(count_buf, 0)),
      pdsc_ref_hi32(pdsc_ref_elem64(count_buf, 0)),
      pdsc_ref_lo32(pdsc_ref_elem64(count_buf, 1)),
      pdsc_ref_hi32(pdsc_ref_elem64(count_buf, 1)),
   };

   pdsc_ld(p,
           count_buf,
           PVR_DRAW_INDIRECT_COUNT_REF_ID_COUNT_LD_DEST,
           PVR_DRAW_INDIRECT_COUNT_PATCH_ID_COUNT_LD_SRC0,
           false);
   pdsc_wdf(p);

   /* Pick the 32-bit count dword and zero-extend into 64 bits. */
   pdsc_mov64(p, sel, dword_select);
   pdsc_limm(p, pdsc_ref_lo32(count_val), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(count_val), pdsc_ref_imm(0));

   for (uint32_t i = 0; i < ARRAY_SIZE(cb_words); i++) {
      pdsc_cmp(p, sel, pdsc_ref_imm(i), .cop = PDSC_COP_EQ);
      pdsc_setc(p, PDSC_PRED_P0);
      pdsc_mov32(p, pdsc_ref_lo32(count_val), cb_words[i], .cc = true);
   }

   /* Prepare { 0, 0 } for index_count and index_instance_count. */
   pdsc_limm(p, pdsc_ref_elem32(zeros, 0), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_elem32(zeros, 1), pdsc_ref_imm(0));

   /* When count < (draw_index + 1) (i.e. draw_index >= count), suppress draw. */
   pdsc_cmp(p, count_val, draw_index_plus_1, .cop = PDSC_COP_LT);
   pdsc_setc(p, PDSC_PRED_P0);

   pdsc_st(p,
           pdsc_ref_elem32(zeros, 0),
           PVR_DRAW_INDIRECT_COUNT_REF_ID_ZERO_ST_SRC0,
           PVR_DRAW_INDIRECT_COUNT_PATCH_ID_ZERO_ST_SRC0,
           false,
           .mods = { .cc = true });
   pdsc_ld(p,
           flush_tmp,
           PVR_DRAW_INDIRECT_COUNT_REF_ID_FLUSH_LD_DEST,
           PVR_DRAW_INDIRECT_COUNT_PATCH_ID_FLUSH_LD_SRC0,
           false,
           .mods = { .cc = true });
   pdsc_wdf(p);

   pdsc_dout(p,
             count_val,
             zero32,
             pdsc_ref_null(),
             .dstdout = PDSC_DSTDOUT_V,
             .end = true);

   return p;
}
