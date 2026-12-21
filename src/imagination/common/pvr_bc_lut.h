/*
 * Copyright (c) 2026 Shawn Chain
 *
 * BC6H/BC7 partition, anchor, and mode tables derived from Mesa's
 * util/format/texcompress_bptc_tmp.h (Copyright (C) 2014 Intel Corporation).
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_BC_LUT_H
#define PVR_BC_LUT_H

/** BC decode compute shader data; shared registers. */
enum pvr_bc_decode_data {
   PVR_BC_DATA_SRC_LO = 0,
   PVR_BC_DATA_SRC_HI,
   PVR_BC_DATA_DST_LO,
   PVR_BC_DATA_DST_HI,
   PVR_BC_DATA_SRC_ROW_BLOCKS,
   PVR_BC_DATA_DST_SIDE_LOG2,
   PVR_BC_DATA_DST_BLOCK_XY,   /* ox | (oy << 16) in 4x4 blocks */
   PVR_BC_DATA_COPY_BLOCKS_XY, /* bx_cnt | (by_cnt << 16) */
   PVR_BC_DATA_MIP_SIZE_XY,    /* mip_w | (mip_h << 16) in texels */
   PVR_BC_DATA_FLAGS,
   PVR_BC_DATA_LUT_LO,
   PVR_BC_DATA_LUT_HI,
   _PVR_BC_DATA_COUNT,
};

/* PVR_BC_DATA_FLAGS sub-mode encodings. */
#define PVR_BC_SUBMODE_MASK        0xffu
#define PVR_BC_FLAG_SMALL_MIP      (1u << 8)
#define PVR_BC_FLAG_SRC_TWIDDLED   (1u << 9)
#define PVR_BC_SRC_SIDE_LOG2_SHIFT 16u
#define PVR_BC_SRC_SIDE_LOG2_MASK  0xffu

/* Sub-modes for cs_bc123_decode_common */
#define PVR_BC123_MODE_BC1_RGB  0u
#define PVR_BC123_MODE_BC1_RGBA 1u
#define PVR_BC123_MODE_BC2      2u
#define PVR_BC123_MODE_BC3      3u

/* Sub-modes for cs_bc45_decode_common */
#define PVR_BC45_MODE_BC4_UNORM 0u
#define PVR_BC45_MODE_BC4_SNORM 1u
#define PVR_BC45_MODE_BC5_UNORM 2u
#define PVR_BC45_MODE_BC5_SNORM 3u

/* Sub-modes for cs_bc6h_decode_common */
#define PVR_BC6H_MODE_UFLOAT    0u
#define PVR_BC6H_MODE_SFLOAT    1u

/* Dword offsets inside bc_lut_bo (read-only 4KB GPU buffer). */
#define PVR_BC_LUT_PART1_OFF      0u    /* 64 dwords: 2-subset partition masks */
#define PVR_BC_LUT_PART2_OFF      64u   /* 64 dwords: 3-subset partition masks */
#define PVR_BC_LUT_ANCHOR_OFF     128u  /* 64 dwords: a2 | (a3_1 << 8) | (a3_2 << 16) */
#define PVR_BC_LUT_BC7_MODES_OFF  192u  /* 8 dwords: packed BC7 mode descriptors */
#define PVR_BC_LUT_BC6H_HDR_OFF   200u  /* 18 dwords: packed BC6H mode headers */
#define PVR_BC_LUT_BC6H_BF_OFF    220u  /* 18 * 24 = 432 dwords: packed BC6H bitfields */
#define PVR_BC_LUT_TOTAL_DWORDS   652u
#define PVR_BC_LUT_TOTAL_BYTES    (PVR_BC_LUT_TOTAL_DWORDS * 4u)

#ifndef __OPENCL_VERSION__

#include <stdint.h>
#include <string.h>

static inline uint32_t
pvr_bc_pack_bc7_mode(uint32_t n_subsets, uint32_t n_part_bits,
                     uint32_t has_rot, uint32_t has_idx_sel,
                     uint32_t n_color_bits, uint32_t n_alpha_bits,
                     uint32_t has_ep_pbits, uint32_t has_sh_pbits,
                     uint32_t n_idx_bits, uint32_t n_sec_idx_bits)
{
   return (n_subsets & 3u) |
          ((n_part_bits & 7u) << 2) |
          ((has_rot & 1u) << 5) |
          ((has_idx_sel & 1u) << 6) |
          ((n_color_bits & 7u) << 7) |
          ((n_alpha_bits & 15u) << 10) |
          ((has_ep_pbits & 1u) << 14) |
          ((has_sh_pbits & 1u) << 15) |
          ((n_idx_bits & 7u) << 16) |
          ((n_sec_idx_bits & 7u) << 19);
}

static inline uint32_t
pvr_bc_pack_bc6h_hdr(uint32_t reserved, uint32_t transformed,
                     uint32_t n_part_bits, uint32_t n_ep_bits,
                     uint32_t n_idx_bits,
                     uint32_t d0, uint32_t d1, uint32_t d2,
                     uint32_t n_bfs)
{
   return (reserved & 1u) |
          ((transformed & 1u) << 1) |
          ((n_part_bits & 7u) << 2) |
          ((n_ep_bits & 31u) << 5) |
          ((n_idx_bits & 7u) << 10) |
          ((d0 & 15u) << 13) |
          ((d1 & 15u) << 17) |
          ((d2 & 15u) << 21) |
          ((n_bfs & 31u) << 25);
}

static inline uint32_t
pvr_bc_pack_bc6h_bf(uint32_t ep, uint32_t comp, uint32_t off,
                    uint32_t n_bits, uint32_t rev)
{
   return (ep & 3u) |
          ((comp & 3u) << 2) |
          ((off & 15u) << 4) |
          ((n_bits & 15u) << 8) |
          ((rev & 1u) << 12);
}

static inline void
pvr_bc_fill_lut(uint32_t *lut)
{
   static const uint32_t part1[64] = {
      0x50505050U, 0x40404040U, 0x54545454U, 0x54505040U,
      0x50404000U, 0x55545450U, 0x55545040U, 0x54504000U,
      0x50400000U, 0x55555450U, 0x55544000U, 0x54400000U,
      0x55555440U, 0x55550000U, 0x55555500U, 0x55000000U,
      0x55150100U, 0x00004054U, 0x15010000U, 0x00405054U,
      0x00004050U, 0x15050100U, 0x05010000U, 0x40505054U,
      0x00404050U, 0x05010100U, 0x14141414U, 0x05141450U,
      0x01155440U, 0x00555500U, 0x15014054U, 0x05414150U,
      0x44444444U, 0x55005500U, 0x11441144U, 0x05055050U,
      0x05500550U, 0x11114444U, 0x41144114U, 0x44111144U,
      0x15055054U, 0x01055040U, 0x05041050U, 0x05455150U,
      0x14414114U, 0x50050550U, 0x41411414U, 0x00141400U,
      0x00041504U, 0x00105410U, 0x10541000U, 0x04150400U,
      0x50410514U, 0x41051450U, 0x05415014U, 0x14054150U,
      0x41050514U, 0x41505014U, 0x40011554U, 0x54150140U,
      0x50505500U, 0x00555050U, 0x15151010U, 0x54540404U,
   };

   static const uint32_t part2[64] = {
      0xaa685050U, 0x6a5a5040U, 0x5a5a4200U, 0x5450a0a8U,
      0xa5a50000U, 0xa0a05050U, 0x5555a0a0U, 0x5a5a5050U,
      0xaa550000U, 0xaa555500U, 0xaaaa5500U, 0x90909090U,
      0x94949494U, 0xa4a4a4a4U, 0xa9a59450U, 0x2a0a4250U,
      0xa5945040U, 0x0a425054U, 0xa5a5a500U, 0x55a0a0a0U,
      0xa8a85454U, 0x6a6a4040U, 0xa4a45000U, 0x1a1a0500U,
      0x0050a4a4U, 0xaaa59090U, 0x14696914U, 0x69691400U,
      0xa08585a0U, 0xaa821414U, 0x50a4a450U, 0x6a5a0200U,
      0xa9a58000U, 0x5090a0a8U, 0xa8a09050U, 0x24242424U,
      0x00aa5500U, 0x24924924U, 0x24499224U, 0x50a50a50U,
      0x500aa550U, 0xaaaa4444U, 0x66660000U, 0xa5a0a5a0U,
      0x50a050a0U, 0x69286928U, 0x44aaaa44U, 0x66666600U,
      0xaa444444U, 0x54a854a8U, 0x95809580U, 0x96969600U,
      0xa85454a8U, 0x80959580U, 0xaa141414U, 0x96960000U,
      0xaaaa1414U, 0xa05050a0U, 0xa0a5a5a0U, 0x96000000U,
      0x40804080U, 0xa9a8a9a8U, 0xaaaaaa44U, 0x2a4a5254U,
   };

   static const uint8_t a2[64] = {
      0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,
      0xf,0x2,0x8,0x2,0x2,0x8,0x8,0xf,0x2,0x8,0x2,0x2,0x8,0x8,0x2,0x2,
      0xf,0xf,0x6,0x8,0x2,0x8,0xf,0xf,0x2,0x8,0x2,0x2,0x2,0xf,0xf,0x6,
      0x6,0x2,0x6,0x8,0xf,0xf,0x2,0x2,0xf,0xf,0xf,0xf,0xf,0x2,0x2,0xf,
   };

   static const uint8_t a3_1[64] = {
      0x3,0x3,0xf,0xf,0x8,0x3,0xf,0xf,0x8,0x8,0x6,0x6,0x6,0x5,0x3,0x3,
      0x3,0x3,0x8,0xf,0x3,0x3,0x6,0xa,0x5,0x8,0x8,0x6,0x8,0x5,0xf,0xf,
      0x8,0xf,0x3,0x5,0x6,0xa,0x8,0xf,0xf,0x3,0xf,0x5,0xf,0xf,0xf,0xf,
      0x3,0xf,0x5,0x5,0x5,0x8,0x5,0xa,0x5,0xa,0x8,0xd,0xf,0xc,0x3,0x3,
   };

   static const uint8_t a3_2[64] = {
      0xf,0x8,0x8,0x3,0xf,0xf,0x3,0x8,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0x8,
      0xf,0x8,0xf,0x3,0xf,0x8,0xf,0x8,0x3,0xf,0x6,0xa,0xf,0xf,0xa,0x8,
      0xf,0x3,0xf,0xa,0xa,0x8,0x9,0xa,0x6,0xf,0x8,0xf,0x3,0x6,0x6,0x8,
      0xf,0x3,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0xf,0x3,0xf,0xf,0x8,
   };

   memset(lut, 0, PVR_BC_LUT_TOTAL_BYTES);
   memcpy(&lut[PVR_BC_LUT_PART1_OFF], part1, sizeof(part1));
   memcpy(&lut[PVR_BC_LUT_PART2_OFF], part2, sizeof(part2));

   for (unsigned i = 0; i < 64; i++) {
      lut[PVR_BC_LUT_ANCHOR_OFF + i] =
         (uint32_t)a2[i] | ((uint32_t)a3_1[i] << 8) | ((uint32_t)a3_2[i] << 16);
   }

   /* BC7 modes 0..7 */
   lut[PVR_BC_LUT_BC7_MODES_OFF + 0] = pvr_bc_pack_bc7_mode(3, 4, 0, 0, 4, 0, 1, 0, 3, 0);
   lut[PVR_BC_LUT_BC7_MODES_OFF + 1] = pvr_bc_pack_bc7_mode(2, 6, 0, 0, 6, 0, 0, 1, 3, 0);
   lut[PVR_BC_LUT_BC7_MODES_OFF + 2] = pvr_bc_pack_bc7_mode(3, 6, 0, 0, 5, 0, 0, 0, 2, 0);
   lut[PVR_BC_LUT_BC7_MODES_OFF + 3] = pvr_bc_pack_bc7_mode(2, 6, 0, 0, 7, 0, 1, 0, 2, 0);
   lut[PVR_BC_LUT_BC7_MODES_OFF + 4] = pvr_bc_pack_bc7_mode(1, 0, 1, 1, 5, 6, 0, 0, 2, 3);
   lut[PVR_BC_LUT_BC7_MODES_OFF + 5] = pvr_bc_pack_bc7_mode(1, 0, 1, 0, 7, 8, 0, 0, 2, 2);
   lut[PVR_BC_LUT_BC7_MODES_OFF + 6] = pvr_bc_pack_bc7_mode(1, 0, 0, 0, 7, 7, 1, 0, 4, 0);
   lut[PVR_BC_LUT_BC7_MODES_OFF + 7] = pvr_bc_pack_bc7_mode(2, 6, 0, 0, 5, 5, 1, 0, 2, 0);

   /* BC6H modes 0..17 */
   struct {
      uint8_t reserved, transformed, n_part, n_ep, n_idx, d0, d1, d2;
      struct { int8_t ep; uint8_t c, off, n, rev; } bf[24];
   } const bc6h[18] = {
      /* 0: 00 */
      { 0, 1, 5, 10, 3, 5, 5, 5, {
        {2,1,4,1,0}, {2,2,4,1,0}, {3,2,4,1,0},
        {0,0,0,10,0}, {0,1,0,10,0}, {0,2,0,10,0},
        {1,0,0,5,0}, {3,1,4,1,0}, {2,1,0,4,0},
        {1,1,0,5,0}, {3,2,0,1,0}, {3,1,0,4,0},
        {1,2,0,5,0}, {3,2,1,1,0}, {2,2,0,4,0},
        {2,0,0,5,0}, {3,2,2,1,0}, {3,0,0,5,0},
        {3,2,3,1,0}, {-1} } },
      /* 1: 01 */
      { 0, 1, 5, 7, 3, 6, 6, 6, {
        {2,1,5,1,0}, {3,1,4,1,0}, {3,1,5,1,0},
        {0,0,0,7,0}, {3,2,0,1,0}, {3,2,1,1,0},
        {2,2,4,1,0}, {0,1,0,7,0}, {2,2,5,1,0},
        {3,2,2,1,0}, {2,1,4,1,0}, {0,2,0,7,0},
        {3,2,3,1,0}, {3,2,5,1,0}, {3,2,4,1,0},
        {1,0,0,6,0}, {2,1,0,4,0}, {1,1,0,6,0},
        {3,1,0,4,0}, {1,2,0,6,0}, {2,2,0,4,0},
        {2,0,0,6,0}, {3,0,0,6,0}, {-1} } },
      /* 2: 00010 */
      { 0, 1, 5, 11, 3, 5, 4, 4, {
        {0,0,0,10,0}, {0,1,0,10,0}, {0,2,0,10,0},
        {1,0,0,5,0}, {0,0,10,1,0}, {2,1,0,4,0},
        {1,1,0,4,0}, {0,1,10,1,0}, {3,2,0,1,0},
        {3,1,0,4,0}, {1,2,0,4,0}, {0,2,10,1,0},
        {3,2,1,1,0}, {2,2,0,4,0}, {2,0,0,5,0},
        {3,2,2,1,0}, {3,0,0,5,0}, {3,2,3,1,0}, {-1} } },
      /* 3: 00011 */
      { 0, 0, 0, 10, 4, 10, 10, 10, {
        {0,0,0,10,0}, {0,1,0,10,0}, {0,2,0,10,0},
        {1,0,0,10,0}, {1,1,0,10,0}, {1,2,0,10,0}, {-1} } },
      /* 4: 00110 */
      { 0, 1, 5, 11, 3, 4, 5, 4, {
        {0,0,0,10,0}, {0,1,0,10,0}, {0,2,0,10,0},
        {1,0,0,4,0}, {0,0,10,1,0}, {3,1,4,1,0},
        {2,1,0,4,0}, {1,1,0,5,0}, {0,1,10,1,0},
        {3,1,0,4,0}, {1,2,0,4,0}, {0,2,10,1,0},
        {3,2,1,1,0}, {2,2,0,4,0}, {2,0,0,4,0},
        {3,2,0,1,0}, {3,2,2,1,0}, {3,0,0,4,0},
        {2,1,4,1,0}, {3,2,3,1,0}, {-1} } },
      /* 5: 00111 */
      { 0, 1, 0, 11, 4, 9, 9, 9, {
        {0,0,0,10,0}, {0,1,0,10,0}, {0,2,0,10,0},
        {1,0,0,9,0}, {0,0,10,1,0}, {1,1,0,9,0},
        {0,1,10,1,0}, {1,2,0,9,0}, {0,2,10,1,0}, {-1} } },
      /* 6: 01010 */
      { 0, 1, 5, 11, 3, 4, 4, 5, {
        {0,0,0,10,0}, {0,1,0,10,0}, {0,2,0,10,0},
        {1,0,0,4,0}, {0,0,10,1,0}, {2,2,4,1,0},
        {2,1,0,4,0}, {1,1,0,4,0}, {0,1,10,1,0},
        {3,2,0,1,0}, {3,1,0,4,0}, {1,2,0,5,0},
        {0,2,10,1,0}, {2,2,0,4,0}, {2,0,0,4,0},
        {3,2,1,1,0}, {3,2,2,1,0}, {3,0,0,4,0},
        {3,2,4,1,0}, {3,2,3,1,0}, {-1} } },
      /* 7: 01011 */
      { 0, 1, 0, 12, 4, 8, 8, 8, {
        {0,0,0,10,0}, {0,1,0,10,0}, {0,2,0,10,0},
        {1,0,0,8,0}, {0,0,10,2,1}, {1,1,0,8,0},
        {0,1,10,2,1}, {1,2,0,8,0}, {0,2,10,2,1}, {-1} } },
      /* 8: 01110 */
      { 0, 1, 5, 9, 3, 5, 5, 5, {
        {0,0,0,9,0}, {2,2,4,1,0}, {0,1,0,9,0},
        {2,1,4,1,0}, {0,2,0,9,0}, {3,2,4,1,0},
        {1,0,0,5,0}, {3,1,4,1,0}, {2,1,0,4,0},
        {1,1,0,5,0}, {3,2,0,1,0}, {3,1,0,4,0},
        {1,2,0,5,0}, {3,2,1,1,0}, {2,2,0,4,0},
        {2,0,0,5,0}, {3,2,2,1,0}, {3,0,0,5,0},
        {3,2,3,1,0}, {-1} } },
      /* 9: 01111 */
      { 0, 1, 0, 16, 4, 4, 4, 4, {
        {0,0,0,10,0}, {0,1,0,10,0}, {0,2,0,10,0},
        {1,0,0,4,0}, {0,0,10,6,1}, {1,1,0,4,0},
        {0,1,10,6,1}, {1,2,0,4,0}, {0,2,10,6,1}, {-1} } },
      /* 10: 10010 */
      { 0, 1, 5, 8, 3, 6, 5, 5, {
        {0,0,0,8,0}, {3,1,4,1,0}, {2,2,4,1,0},
        {0,1,0,8,0}, {3,2,2,1,0}, {2,1,4,1,0},
        {0,2,0,8,0}, {3,2,3,1,0}, {3,2,4,1,0},
        {1,0,0,6,0}, {2,1,0,4,0}, {1,1,0,5,0},
        {3,2,0,1,0}, {3,1,0,4,0}, {1,2,0,5,0},
        {3,2,1,1,0}, {2,2,0,4,0}, {2,0,0,6,0},
        {3,0,0,6,0}, {-1} } },
      /* 11: 10011 reserved */
      { 1, 0, 0, 0, 0, 0, 0, 0, { {-1} } },
      /* 12: 10110 */
      { 0, 1, 5, 8, 3, 5, 6, 5, {
        {0,0,0,8,0}, {3,2,0,1,0}, {2,2,4,1,0},
        {0,1,0,8,0}, {2,1,5,1,0}, {2,1,4,1,0},
        {0,2,0,8,0}, {3,1,5,1,0}, {3,2,4,1,0},
        {1,0,0,5,0}, {3,1,4,1,0}, {2,1,0,4,0},
        {1,1,0,6,0}, {3,1,0,4,0}, {1,2,0,5,0},
        {3,2,1,1,0}, {2,2,0,4,0}, {2,0,0,5,0},
        {3,2,2,1,0}, {3,0,0,5,0}, {3,2,3,1,0}, {-1} } },
      /* 13: 10111 reserved */
      { 1, 0, 0, 0, 0, 0, 0, 0, { {-1} } },
      /* 14: 11010 */
      { 0, 1, 5, 8, 3, 5, 5, 6, {
        {0,0,0,8,0}, {3,2,1,1,0}, {2,2,4,1,0},
        {0,1,0,8,0}, {2,2,5,1,0}, {2,1,4,1,0},
        {0,2,0,8,0}, {3,2,5,1,0}, {3,2,4,1,0},
        {1,0,0,5,0}, {3,1,4,1,0}, {2,1,0,4,0},
        {1,1,0,5,0}, {3,2,0,1,0}, {3,1,0,4,0},
        {1,2,0,6,0}, {2,2,0,4,0}, {2,0,0,5,0},
        {3,2,2,1,0}, {3,0,0,5,0}, {3,2,3,1,0}, {-1} } },
      /* 15: 11011 reserved */
      { 1, 0, 0, 0, 0, 0, 0, 0, { {-1} } },
      /* 16: 11110 */
      { 0, 0, 5, 6, 3, 6, 6, 6, {
        {0,0,0,6,0}, {3,1,4,1,0}, {3,2,0,1,0},
        {3,2,1,1,0}, {2,2,4,1,0}, {0,1,0,6,0},
        {2,1,5,1,0}, {2,2,5,1,0}, {3,2,2,1,0},
        {2,1,4,1,0}, {0,2,0,6,0}, {3,1,5,1,0},
        {3,2,3,1,0}, {3,2,5,1,0}, {3,2,4,1,0},
        {1,0,0,6,0}, {2,1,0,4,0}, {1,1,0,6,0},
        {3,1,0,4,0}, {1,2,0,6,0}, {2,2,0,4,0},
        {2,0,0,6,0}, {3,0,0,6,0}, {-1} } },
      /* 17: 11111 reserved */
      { 1, 0, 0, 0, 0, 0, 0, 0, { {-1} } },
   };

   for (unsigned m = 0; m < 18; m++) {
      uint32_t n_bf = 0;
      if (!bc6h[m].reserved) {
         while (n_bf < 24 && bc6h[m].bf[n_bf].ep >= 0) {
            lut[PVR_BC_LUT_BC6H_BF_OFF + m * 24 + n_bf] =
               pvr_bc_pack_bc6h_bf(bc6h[m].bf[n_bf].ep,
                                   bc6h[m].bf[n_bf].c,
                                   bc6h[m].bf[n_bf].off,
                                   bc6h[m].bf[n_bf].n,
                                   bc6h[m].bf[n_bf].rev);
            n_bf++;
         }
      }
      lut[PVR_BC_LUT_BC6H_HDR_OFF + m] =
         pvr_bc_pack_bc6h_hdr(bc6h[m].reserved,
                              bc6h[m].transformed,
                              bc6h[m].n_part,
                              bc6h[m].n_ep,
                              bc6h[m].n_idx,
                              bc6h[m].d0,
                              bc6h[m].d1,
                              bc6h[m].d2,
                              n_bf);
   }
}

#endif /* !__OPENCL_VERSION__ */

#endif /* PVR_BC_LUT_H */
