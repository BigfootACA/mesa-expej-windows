/*
 * Copyright (c) 2026 Shawn Chain
 *
 * Generic GPU compute BC1-BC7 block decoders writing directly to PowerVR
 * 2D twiddled mipmap storage. Mode/partition/quantization algorithms follow
 * the Khronos Data Format Specification and Mesa's reference decoders.
 *
 * SPDX-License-Identifier: MIT
 */

#include "libcl.h"
#include "common/pvr_bc_lut.h"

static inline uint
bc_global_id(void)
{
   uint lid = nir_load_vtxin_pco(1, 0) & (get_local_size(0) - 1u);
   uint wg = nir_load_coeff_pco(1, 0);
   return nir_imad(wg, get_local_size(0), lid);
}

static inline uint
bc_spread_bits(uint x)
{
   x = (x | (x << 8)) & 0x00ff00ffu;
   x = (x | (x << 4)) & 0x0f0f0f0fu;
   x = (x | (x << 2)) & 0x33333333u;
   return (x | (x << 1)) & 0x55555555u;
}

static inline uint
bc_twiddle_2d(uint x, uint y, uint side_log2)
{
   uint mask = (1u << side_log2) - 1u;
   uint block = (x | y) >> side_log2;
   return (block << (side_log2 * 2u)) +
          (bc_spread_bits(x & mask) << 1) +
          bc_spread_bits(y & mask);
}

static inline uint2
bc_src_addr(uint bx, uint by, uint src_lo, uint src_hi,
            uint src_row_param, uint blk_bytes, uint flags)
{
   uint src_blk_idx;
   if ((flags & PVR_BC_FLAG_SRC_TWIDDLED) != 0u) {
      uint src_side_log2 =
         (flags >> PVR_BC_SRC_SIDE_LOG2_SHIFT) & PVR_BC_SRC_SIDE_LOG2_MASK;
      uint sx = (src_row_param & 0xffffu) + bx;
      uint sy = (src_row_param >> 16) + by;
      src_blk_idx = bc_twiddle_2d(sx, sy, src_side_log2);
   } else {
      src_blk_idx = by * src_row_param + bx;
   }
   return nir_umad64_32(src_blk_idx, blk_bytes, src_lo, src_hi);
}

static inline uint
bc_div3(uint x)
{
   /* Exact for all x in [0, 4095]. */
   return (x * 43691u) >> 17;
}

static inline uint
bc_div5(uint x)
{
   /* Exact for all x in [0, 16383]. */
   return (x * 13108u) >> 16;
}

static inline uint
bc_div7(uint x)
{
   /* Exact for all x in [0, 13106]. */
   return (x * 9363u) >> 16;
}

static inline uint
bc_extract_bits128(uint w0, uint w1, uint w2, uint w3, uint pos, uint nbits)
{
   if (nbits == 0u)
      return 0u;
   uint wi = pos >> 5;
   uint bo = pos & 31u;
   uint lo = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : ((wi == 2u) ? w2 : w3));
   uint hi = (wi == 0u) ? w1 : ((wi == 1u) ? w2 : ((wi == 2u) ? w3 : 0u));
   uint val = lo >> bo;
   if (bo + nbits > 32u)
      val |= hi << (32u - bo);
   return val & ((1u << nbits) - 1u);
}

static inline int
bc_sign_extend(int v, uint nbits)
{
   uint shift = 32u - nbits;
   return (v << shift) >> shift;
}

static inline uint
bc_lut_ld(uint2 lut_addr, uint dw_idx)
{
   return nir_dma_ld_pco(1, nir_uadd64_32(lut_addr.x, lut_addr.y, dw_idx << 2));
}

static inline uint
bc_weight(uint index_bits, uint idx)
{
   if (index_bits == 2u)
      return (0x402b1500u >> (idx << 3)) & 0xffu;
   if (index_bits == 3u) {
      uint w = (idx < 4u) ? 0x1b120900u : 0x40372e25u;
      return (w >> ((idx & 3u) << 3)) & 0xffu;
   }
   uint w;
   if (idx < 4u)
      w = 0x0d090400u;
   else if (idx < 8u)
      w = 0x1e1a1511u;
   else if (idx < 12u)
      w = 0x2f2b2622u;
   else
      w = 0x403c3733u;
   return (w >> ((idx & 3u) << 3)) & 0xffu;
}

static inline uint
bc_rgtc_decode_chan(uint u0, uint u1, uint texel, bool is_signed)
{
   uint bit_pos = 16u + texel * 3u;
   uint code = bc_extract_bits128(u0, u1, 0u, 0u, bit_pos, 3u);

   if (!is_signed) {
      uint a0 = u0 & 0xffu;
      uint a1 = (u0 >> 8) & 0xffu;
      if (code == 0u)
         return a0;
      if (code == 1u)
         return a1;
      if (a0 > a1)
         return bc_div7(a0 * (8u - code) + a1 * (code - 1u) + 3u);
      if (code < 6u)
         return bc_div5(a0 * (6u - code) + a1 * (code - 1u) + 2u);
      return (code == 6u) ? 0u : 255u;
   } else {
      int a0 = bc_sign_extend((int)(u0 & 0xffu), 8u);
      int a1 = bc_sign_extend((int)((u0 >> 8) & 0xffu), 8u);
      if (a0 == -128)
         a0 = -127;
      if (a1 == -128)
         a1 = -127;
      int res;
      if (code == 0u) {
         res = a0;
      } else if (code == 1u) {
         res = a1;
      } else if (a0 > a1) {
         int num = a0 * (int)(8u - code) + a1 * (int)(code - 1u);
         res = (num >= 0) ? (int)bc_div7((uint)(num + 3))
                          : -(int)bc_div7((uint)(-num + 3));
      } else if (code < 6u) {
         int num = a0 * (int)(6u - code) + a1 * (int)(code - 1u);
         res = (num >= 0) ? (int)bc_div5((uint)(num + 2))
                          : -(int)bc_div5((uint)(-num + 2));
      } else {
         res = (code == 6u) ? -127 : 127;
      }
      return (uint)(res & 0xff);
   }
}

static inline uint
bc1_decode_rgb(uint c0, uint c1, uint code, bool four_color, bool punchthrough, uint alpha_override)
{
   uint r0 = ((c0 >> 8) & 0xf8u) | ((c0 >> 13) & 0x7u);
   uint g0 = ((c0 >> 3) & 0xfcu) | ((c0 >> 9) & 0x3u);
   uint b0 = ((c0 << 3) & 0xf8u) | ((c0 >> 2) & 0x7u);

   uint r1 = ((c1 >> 8) & 0xf8u) | ((c1 >> 13) & 0x7u);
   uint g1 = ((c1 >> 3) & 0xfcu) | ((c1 >> 9) & 0x3u);
   uint b1 = ((c1 << 3) & 0xf8u) | ((c1 >> 2) & 0x7u);

   uint r, g, b;
   uint a = alpha_override;
   if (code == 0u) {
      r = r0; g = g0; b = b0;
   } else if (code == 1u) {
      r = r1; g = g1; b = b1;
   } else if (four_color) {
      if (code == 2u) {
         r = bc_div3(2u * r0 + r1 + 1u);
         g = bc_div3(2u * g0 + g1 + 1u);
         b = bc_div3(2u * b0 + b1 + 1u);
      } else {
         r = bc_div3(r0 + 2u * r1 + 1u);
         g = bc_div3(g0 + 2u * g1 + 1u);
         b = bc_div3(b0 + 2u * b1 + 1u);
      }
   } else {
      if (code == 2u) {
         r = (r0 + r1) >> 1;
         g = (g0 + g1) >> 1;
         b = (b0 + b1) >> 1;
      } else {
         r = 0u; g = 0u; b = 0u;
         if (punchthrough)
            a = 0u;
      }
   }
   return r | (g << 8) | (b << 16) | (a << 24);
}

/* =========================================================================
 * Kernel 1: BC1 (RGB / RGBA), BC2, BC3 -> R8G8B8A8 (UNORM / SRGB)
 * ========================================================================= */
KERNEL(32)
cs_bc123_decode_common(void)
{
   uint copy_xy = nir_load_preamble(1, PVR_BC_DATA_COPY_BLOCKS_XY, 0);
   uint blocks_x = copy_xy & 0xffffu;
   uint blocks_y = copy_xy >> 16;
   uint idx = bc_global_id();
   if (idx >= blocks_x * blocks_y)
      return;

   uint by = idx / blocks_x;
   uint bx = idx - by * blocks_x;

   uint src_lo = nir_load_preamble(1, PVR_BC_DATA_SRC_LO, 0);
   uint src_hi = nir_load_preamble(1, PVR_BC_DATA_SRC_HI, 0);
   uint dst_lo = nir_load_preamble(1, PVR_BC_DATA_DST_LO, 0);
   uint dst_hi = nir_load_preamble(1, PVR_BC_DATA_DST_HI, 0);
   uint src_row_blocks = nir_load_preamble(1, PVR_BC_DATA_SRC_ROW_BLOCKS, 0);
   uint side_log2 = nir_load_preamble(1, PVR_BC_DATA_DST_SIDE_LOG2, 0);
   uint dst_bxy = nir_load_preamble(1, PVR_BC_DATA_DST_BLOCK_XY, 0);
   uint mip_xy = nir_load_preamble(1, PVR_BC_DATA_MIP_SIZE_XY, 0);
   uint flags = nir_load_preamble(1, PVR_BC_DATA_FLAGS, 0);

   uint submode = flags & PVR_BC_SUBMODE_MASK;
   bool is_small = (flags & PVR_BC_FLAG_SMALL_MIP) != 0u;
   uint blk_bytes = (submode <= PVR_BC123_MODE_BC1_RGBA) ? 8u : 16u;
   uint2 saddr = bc_src_addr(bx, by, src_lo, src_hi, src_row_blocks, blk_bytes, flags);

   uint a0 = 0u, a1 = 0u, cw0, cw1;
   if (submode <= PVR_BC123_MODE_BC1_RGBA) {
      uint2 blk = nir_dma_ld_pco(2, saddr);
      cw0 = blk.x;
      cw1 = blk.y;
   } else {
      uint4 blk = nir_dma_ld_pco(4, saddr);
      a0 = blk.x;
      a1 = blk.y;
      cw0 = blk.z;
      cw1 = blk.w;
   }

   uint c0 = cw0 & 0xffffu;
   uint c1 = cw0 >> 16;
   bool four_color = (submode >= PVR_BC123_MODE_BC2) || (c0 > c1);
   bool punch = (submode == PVR_BC123_MODE_BC1_RGBA);

   uint x0 = ((dst_bxy & 0xffffu) + bx) << 2;
   uint y0 = ((dst_bxy >> 16) + by) << 2;

   if (!is_small) {
      uint base_px = bc_twiddle_2d(x0, y0, side_log2);
      uint2 daddr = nir_uadd64_32(dst_lo, dst_hi, base_px << 2);
      for (uint p = 0u; p < 16u; p += 2u) {
         uint pix0 = 0u, pix1 = 0u;
         for (uint k = 0u; k < 2u; k++) {
            uint t = p + k;
            uint lx = ((t >> 2) & 2u) | ((t >> 1) & 1u);
            uint ly = ((t >> 1) & 2u) | (t & 1u);
            uint texel = (ly << 2) | lx;
            uint code = (cw1 >> (texel << 1)) & 3u;
            uint alpha = 255u;
            if (submode == PVR_BC123_MODE_BC2) {
               uint aw = (texel < 8u) ? a0 : a1;
               uint nib = (aw >> ((texel & 7u) << 2)) & 0xfu;
               alpha = nib | (nib << 4);
            } else if (submode == PVR_BC123_MODE_BC3) {
               alpha = bc_rgtc_decode_chan(a0, a1, texel, false);
            }
            uint pv = bc1_decode_rgb(c0, c1, code, four_color, punch, alpha);
            if (k == 0u) pix0 = pv; else pix1 = pv;
         }
         nir_dma_st_pco(false, nir_uadd64_32(daddr.x, daddr.y, p << 2), pix0, pix1);
      }
   } else {
      uint mip_w = mip_xy & 0xffffu;
      uint mip_h = mip_xy >> 16;
      for (uint ly = 0u; ly < 4u; ly++) {
         uint py = y0 + ly;
         if (py >= mip_h)
            continue;
         for (uint lx = 0u; lx < 4u; lx++) {
            uint px = x0 + lx;
            if (px >= mip_w)
               continue;
            uint texel = (ly << 2) | lx;
            uint code = (cw1 >> (texel << 1)) & 3u;
            uint alpha = 255u;
            if (submode == PVR_BC123_MODE_BC2) {
               uint aw = (texel < 8u) ? a0 : a1;
               uint nib = (aw >> ((texel & 7u) << 2)) & 0xfu;
               alpha = nib | (nib << 4);
            } else if (submode == PVR_BC123_MODE_BC3) {
               alpha = bc_rgtc_decode_chan(a0, a1, texel, false);
            }
            uint pix = bc1_decode_rgb(c0, c1, code, four_color, punch, alpha);
            uint tidx = bc_twiddle_2d(px, py, side_log2);
            nir_dma_st_pco(false, nir_uadd64_32(dst_lo, dst_hi, tidx << 2), pix);
         }
      }
   }
}

/* =========================================================================
 * Kernel 2: BC4 (R8) and BC5 (R8G8) UNORM / SNORM
 * ========================================================================= */
static inline void
bc_write_subdword_rmw(uint dst_lo, uint dst_hi, uint byte_off, uint val, uint mask)
{
   uint aligned_off = byte_off & ~3u;
   uint shift = (byte_off & 3u) << 3;
   uint2 addr = nir_uadd64_32(dst_lo, dst_hi, aligned_off);
   uint old = nir_dma_ld_pco(1, addr);
   uint updated = (old & ~(mask << shift)) | ((val & mask) << shift);
   nir_dma_st_pco(false, addr, updated);
}

KERNEL(32)
cs_bc45_decode_common(void)
{
   uint copy_xy = nir_load_preamble(1, PVR_BC_DATA_COPY_BLOCKS_XY, 0);
   uint blocks_x = copy_xy & 0xffffu;
   uint blocks_y = copy_xy >> 16;
   uint idx = bc_global_id();
   if (idx >= blocks_x * blocks_y)
      return;

   uint by = idx / blocks_x;
   uint bx = idx - by * blocks_x;

   uint src_lo = nir_load_preamble(1, PVR_BC_DATA_SRC_LO, 0);
   uint src_hi = nir_load_preamble(1, PVR_BC_DATA_SRC_HI, 0);
   uint dst_lo = nir_load_preamble(1, PVR_BC_DATA_DST_LO, 0);
   uint dst_hi = nir_load_preamble(1, PVR_BC_DATA_DST_HI, 0);
   uint src_row_blocks = nir_load_preamble(1, PVR_BC_DATA_SRC_ROW_BLOCKS, 0);
   uint side_log2 = nir_load_preamble(1, PVR_BC_DATA_DST_SIDE_LOG2, 0);
   uint dst_bxy = nir_load_preamble(1, PVR_BC_DATA_DST_BLOCK_XY, 0);
   uint mip_xy = nir_load_preamble(1, PVR_BC_DATA_MIP_SIZE_XY, 0);
   uint flags = nir_load_preamble(1, PVR_BC_DATA_FLAGS, 0);

   uint submode = flags & PVR_BC_SUBMODE_MASK;
   bool is_small = (flags & PVR_BC_FLAG_SMALL_MIP) != 0u;
   bool is_bc5 = (submode >= PVR_BC45_MODE_BC5_UNORM);
   bool is_signed = (submode == PVR_BC45_MODE_BC4_SNORM) ||
                    (submode == PVR_BC45_MODE_BC5_SNORM);
   uint blk_bytes = is_bc5 ? 16u : 8u;
   uint2 saddr = bc_src_addr(bx, by, src_lo, src_hi, src_row_blocks, blk_bytes, flags);

   uint r0, r1, g0 = 0u, g1 = 0u;
   if (!is_bc5) {
      uint2 blk = nir_dma_ld_pco(2, saddr);
      r0 = blk.x;
      r1 = blk.y;
   } else {
      uint4 blk = nir_dma_ld_pco(4, saddr);
      r0 = blk.x;
      r1 = blk.y;
      g0 = blk.z;
      g1 = blk.w;
   }

   uint x0 = ((dst_bxy & 0xffffu) + bx) << 2;
   uint y0 = ((dst_bxy >> 16) + by) << 2;

   if (!is_small) {
      uint base_px = bc_twiddle_2d(x0, y0, side_log2);
      if (!is_bc5) {
         uint2 daddr = nir_uadd64_32(dst_lo, dst_hi, base_px);
         uint dw0 = 0u, dw1 = 0u, dw2 = 0u, dw3 = 0u;
         for (uint g = 0u; g < 4u; g++) {
            uint packed = 0u;
            for (uint k = 0u; k < 4u; k++) {
               uint t = (g << 2) + k;
               uint lx = ((t >> 2) & 2u) | ((t >> 1) & 1u);
               uint ly = ((t >> 1) & 2u) | (t & 1u);
               uint texel = (ly << 2) | lx;
               uint rv = bc_rgtc_decode_chan(r0, r1, texel, is_signed);
               packed |= rv << (k << 3);
            }
            if (g == 0u) dw0 = packed;
            else if (g == 1u) dw1 = packed;
            else if (g == 2u) dw2 = packed;
            else dw3 = packed;
         }
         nir_dma_st_pco(false, daddr, dw0, dw1);
         nir_dma_st_pco(false, nir_uadd64_32(daddr.x, daddr.y, 8u), dw2, dw3);
      } else {
         uint2 daddr = nir_uadd64_32(dst_lo, dst_hi, base_px << 1);
         for (uint g = 0u; g < 8u; g += 2u) {
            uint dw0 = 0u, dw1 = 0u;
            for (uint j = 0u; j < 2u; j++) {
               uint t0 = (g + j) << 1;
               uint lx0 = ((t0 >> 2) & 2u) | ((t0 >> 1) & 1u);
               uint ly0 = ((t0 >> 1) & 2u) | (t0 & 1u);
               uint tex0 = (ly0 << 2) | lx0;
               uint t1 = t0 + 1u;
               uint lx1 = ((t1 >> 2) & 2u) | ((t1 >> 1) & 1u);
               uint ly1 = ((t1 >> 1) & 2u) | (t1 & 1u);
               uint tex1 = (ly1 << 2) | lx1;
               uint p0 = bc_rgtc_decode_chan(r0, r1, tex0, is_signed) |
                         (bc_rgtc_decode_chan(g0, g1, tex0, is_signed) << 8);
               uint p1 = bc_rgtc_decode_chan(r0, r1, tex1, is_signed) |
                         (bc_rgtc_decode_chan(g0, g1, tex1, is_signed) << 8);
               uint dv = p0 | (p1 << 16);
               if (j == 0u) dw0 = dv; else dw1 = dv;
            }
            nir_dma_st_pco(false, nir_uadd64_32(daddr.x, daddr.y, g << 2), dw0, dw1);
         }
      }
   } else {
      uint mip_w = mip_xy & 0xffffu;
      uint mip_h = mip_xy >> 16;
      for (uint ly = 0u; ly < 4u; ly++) {
         uint py = y0 + ly;
         if (py >= mip_h)
            continue;
         for (uint lx = 0u; lx < 4u; lx++) {
            uint px = x0 + lx;
            if (px >= mip_w)
               continue;
            uint texel = (ly << 2) | lx;
            uint tidx = bc_twiddle_2d(px, py, side_log2);
            if (!is_bc5) {
               uint rv = bc_rgtc_decode_chan(r0, r1, texel, is_signed);
               bc_write_subdword_rmw(dst_lo, dst_hi, tidx, rv, 0xffu);
            } else {
               uint rg = bc_rgtc_decode_chan(r0, r1, texel, is_signed) |
                         (bc_rgtc_decode_chan(g0, g1, texel, is_signed) << 8);
               bc_write_subdword_rmw(dst_lo, dst_hi, tidx << 1, rg, 0xffffu);
            }
         }
      }
   }
}

/* =========================================================================
 * Kernel 3: BC6H (UFLOAT / SFLOAT) -> R16G16B16A16_SFLOAT
 * ========================================================================= */
static inline int
bc6h_unquantize(int val, uint n_ep_bits, bool is_signed)
{
   if (is_signed) {
      if (n_ep_bits >= 16u)
         return (val == -32768) ? -32767 : val;
      if (val == 0)
         return 0;
      bool neg = val < 0;
      if (neg)
         val = -val;
      int res;
      if (val >= (1 << (n_ep_bits - 1u)) - 1)
         res = 0x7fff;
      else
         res = ((val << 15) + 0x4000) >> (n_ep_bits - 1u);
      return neg ? -res : res;
   } else {
      if (n_ep_bits >= 15u)
         return val;
      if (val == 0)
         return 0;
      if (val == (1 << n_ep_bits) - 1)
         return 0xffff;
      return ((val << 15) + 0x4000) >> (n_ep_bits - 1u);
   }
}

static inline uint
bc6h_finish_unquantize(int val, bool is_signed)
{
   if (is_signed) {
      if (val < 0)
         return (uint)((((-val) * 31) >> 5) | 0x8000);
      return (uint)((val * 31) >> 5);
   }
   return (uint)((val * 31) >> 6);
}

KERNEL(32)
cs_bc6h_decode_common(void)
{
   uint copy_xy = nir_load_preamble(1, PVR_BC_DATA_COPY_BLOCKS_XY, 0);
   uint blocks_x = copy_xy & 0xffffu;
   uint blocks_y = copy_xy >> 16;
   uint idx = bc_global_id();
   if (idx >= blocks_x * blocks_y)
      return;

   uint by = idx / blocks_x;
   uint bx = idx - by * blocks_x;

   uint src_lo = nir_load_preamble(1, PVR_BC_DATA_SRC_LO, 0);
   uint src_hi = nir_load_preamble(1, PVR_BC_DATA_SRC_HI, 0);
   uint dst_lo = nir_load_preamble(1, PVR_BC_DATA_DST_LO, 0);
   uint dst_hi = nir_load_preamble(1, PVR_BC_DATA_DST_HI, 0);
   uint src_row_blocks = nir_load_preamble(1, PVR_BC_DATA_SRC_ROW_BLOCKS, 0);
   uint side_log2 = nir_load_preamble(1, PVR_BC_DATA_DST_SIDE_LOG2, 0);
   uint dst_bxy = nir_load_preamble(1, PVR_BC_DATA_DST_BLOCK_XY, 0);
   uint mip_xy = nir_load_preamble(1, PVR_BC_DATA_MIP_SIZE_XY, 0);
   uint flags = nir_load_preamble(1, PVR_BC_DATA_FLAGS, 0);
   uint2 lut_addr = (uint2)(nir_load_preamble(1, PVR_BC_DATA_LUT_LO, 0),
                            nir_load_preamble(1, PVR_BC_DATA_LUT_HI, 0));

   bool is_signed = (flags & PVR_BC_SUBMODE_MASK) == PVR_BC6H_MODE_SFLOAT;
   bool is_small = (flags & PVR_BC_FLAG_SMALL_MIP) != 0u;

   uint2 saddr = bc_src_addr(bx, by, src_lo, src_hi, src_row_blocks, 16u, flags);
   uint4 blk = nir_dma_ld_pco(4, saddr);
   uint w0 = blk.x, w1 = blk.y, w2 = blk.z, w3 = blk.w;

   uint x0 = ((dst_bxy & 0xffffu) + bx) << 2;
   uint y0 = ((dst_bxy >> 16) + by) << 2;

   uint b0 = w0 & 0x1fu;
   uint mode_num, bit_off;
   if ((b0 & 2u) != 0u) {
      mode_num = (((b0 >> 1) & 0xeu) | (b0 & 1u)) + 2u;
      bit_off = 5u;
   } else {
      mode_num = b0 & 3u;
      bit_off = 2u;
   }

   uint hdr = bc_lut_ld(lut_addr, PVR_BC_LUT_BC6H_HDR_OFF + mode_num);
   bool reserved = (hdr & 1u) != 0u;
   bool transformed = ((hdr >> 1) & 1u) != 0u;
   uint n_part_bits = (hdr >> 2) & 7u;
   uint n_ep_bits = (hdr >> 5) & 31u;
   uint n_idx_bits = (hdr >> 10) & 7u;
   uint d0 = (hdr >> 13) & 15u;
   uint d1 = (hdr >> 17) & 15u;
   uint d2 = (hdr >> 21) & 15u;
   uint n_bfs = (hdr >> 25) & 31u;

   /* Keep all 4 endpoints x 3 components in scalar SSA registers (0 scratch). */
   int e0r = 0, e0g = 0, e0b = 0;
   int e1r = 0, e1g = 0, e1b = 0;
   int e2r = 0, e2g = 0, e2b = 0;
   int e3r = 0, e3g = 0, e3b = 0;
   uint subsets = 0u;
   uint n_subsets = 1u;
   uint anchor2 = 0u;

   if (!reserved) {
      uint bf_base = PVR_BC_LUT_BC6H_BF_OFF + mode_num * 24u;
      for (uint k = 0u; k < n_bfs; k++) {
         uint bf = bc_lut_ld(lut_addr, bf_base + k);
         uint ep = bf & 3u;
         uint comp = (bf >> 2) & 3u;
         uint off = (bf >> 4) & 15u;
         uint nbits = (bf >> 8) & 15u;
         bool rev = ((bf >> 12) & 1u) != 0u;

         uint v = bc_extract_bits128(w0, w1, w2, w3, bit_off, nbits);
         bit_off += nbits;

         uint placed = 0u;
         if (rev) {
            for (uint i = 0u; i < nbits; i++) {
               if ((v & (1u << i)) != 0u)
                  placed |= 1u << ((nbits - 1u - i) + off);
            }
         } else {
            placed = v << off;
         }

         int ip = (int)placed;
         if (ep == 0u) {
            if (comp == 0u) e0r |= ip;
            else if (comp == 1u) e0g |= ip;
            else e0b |= ip;
         } else if (ep == 1u) {
            if (comp == 0u) e1r |= ip;
            else if (comp == 1u) e1g |= ip;
            else e1b |= ip;
         } else if (ep == 2u) {
            if (comp == 0u) e2r |= ip;
            else if (comp == 1u) e2g |= ip;
            else e2b |= ip;
         } else {
            if (comp == 0u) e3r |= ip;
            else if (comp == 1u) e3g |= ip;
            else e3b |= ip;
         }
      }

      if (transformed) {
         int ep_mask = (1 << n_ep_bits) - 1;
         e1r = (e0r + bc_sign_extend(e1r, d0)) & ep_mask;
         e1g = (e0g + bc_sign_extend(e1g, d1)) & ep_mask;
         e1b = (e0b + bc_sign_extend(e1b, d2)) & ep_mask;
         if (n_part_bits != 0u) {
            e2r = (e0r + bc_sign_extend(e2r, d0)) & ep_mask;
            e2g = (e0g + bc_sign_extend(e2g, d1)) & ep_mask;
            e2b = (e0b + bc_sign_extend(e2b, d2)) & ep_mask;
            e3r = (e0r + bc_sign_extend(e3r, d0)) & ep_mask;
            e3g = (e0g + bc_sign_extend(e3g, d1)) & ep_mask;
            e3b = (e0b + bc_sign_extend(e3b, d2)) & ep_mask;
         }
      }

      if (is_signed) {
         e0r = bc_sign_extend(e0r, n_ep_bits);
         e0g = bc_sign_extend(e0g, n_ep_bits);
         e0b = bc_sign_extend(e0b, n_ep_bits);
         e1r = bc_sign_extend(e1r, n_ep_bits);
         e1g = bc_sign_extend(e1g, n_ep_bits);
         e1b = bc_sign_extend(e1b, n_ep_bits);
         if (n_part_bits != 0u) {
            e2r = bc_sign_extend(e2r, n_ep_bits);
            e2g = bc_sign_extend(e2g, n_ep_bits);
            e2b = bc_sign_extend(e2b, n_ep_bits);
            e3r = bc_sign_extend(e3r, n_ep_bits);
            e3g = bc_sign_extend(e3g, n_ep_bits);
            e3b = bc_sign_extend(e3b, n_ep_bits);
         }
      }

      e0r = bc6h_unquantize(e0r, n_ep_bits, is_signed);
      e0g = bc6h_unquantize(e0g, n_ep_bits, is_signed);
      e0b = bc6h_unquantize(e0b, n_ep_bits, is_signed);
      e1r = bc6h_unquantize(e1r, n_ep_bits, is_signed);
      e1g = bc6h_unquantize(e1g, n_ep_bits, is_signed);
      e1b = bc6h_unquantize(e1b, n_ep_bits, is_signed);
      if (n_part_bits != 0u) {
         e2r = bc6h_unquantize(e2r, n_ep_bits, is_signed);
         e2g = bc6h_unquantize(e2g, n_ep_bits, is_signed);
         e2b = bc6h_unquantize(e2b, n_ep_bits, is_signed);
         e3r = bc6h_unquantize(e3r, n_ep_bits, is_signed);
         e3g = bc6h_unquantize(e3g, n_ep_bits, is_signed);
         e3b = bc6h_unquantize(e3b, n_ep_bits, is_signed);

         uint part_num = bc_extract_bits128(w0, w1, w2, w3, bit_off, n_part_bits);
         bit_off += n_part_bits;
         subsets = bc_lut_ld(lut_addr, PVR_BC_LUT_PART1_OFF + part_num);
         anchor2 = bc_lut_ld(lut_addr, PVR_BC_LUT_ANCHOR_OFF + part_num) & 0xffu;
         n_subsets = 2u;
      }
   }

   uint mip_w = mip_xy & 0xffffu;
   uint mip_h = mip_xy >> 16;
   uint base_px = is_small ? 0u : bc_twiddle_2d(x0, y0, side_log2);

   for (uint t = 0u; t < 16u; t++) {
      uint lx = ((t >> 2) & 2u) | ((t >> 1) & 1u);
      uint ly = ((t >> 1) & 2u) | (t & 1u);
      if (is_small) {
         if (x0 + lx >= mip_w || y0 + ly >= mip_h)
            continue;
      }
      uint lo = 0u, hi = 0x3c000000u; /* (0, 0, 0, 1.0f16) */
      if (!reserved) {
         uint texel = (ly << 2) | lx;
         uint anc_before = (texel == 0u) ? 0u :
                           (1u + ((n_subsets == 2u && texel > anchor2) ? 1u : 0u));
         bool is_anc = (texel == 0u) || (n_subsets == 2u && texel == anchor2);
         uint ib = n_idx_bits - (is_anc ? 1u : 0u);
         uint p_idx = bc_extract_bits128(w0, w1, w2, w3,
                                         bit_off + texel * n_idx_bits - anc_before,
                                         ib);
         int wt = (int)bc_weight(n_idx_bits, p_idx);
         uint sub = (subsets >> (texel << 1)) & 3u;
         int ar = (sub == 0u) ? e0r : e2r;
         int br = (sub == 0u) ? e1r : e3r;
         int ag = (sub == 0u) ? e0g : e2g;
         int bg = (sub == 0u) ? e1g : e3g;
         int ab = (sub == 0u) ? e0b : e2b;
         int bb = (sub == 0u) ? e1b : e3b;

         int ir = ((64 - wt) * ar + wt * br + 32) >> 6;
         int ig = ((64 - wt) * ag + wt * bg + 32) >> 6;
         int ib_v = ((64 - wt) * ab + wt * bb + 32) >> 6;

         uint hr = bc6h_finish_unquantize(ir, is_signed) & 0xffffu;
         uint hg = bc6h_finish_unquantize(ig, is_signed) & 0xffffu;
         uint hb = bc6h_finish_unquantize(ib_v, is_signed) & 0xffffu;
         lo = hr | (hg << 16);
         hi = hb | 0x3c000000u;
      }
      uint pidx = is_small ? bc_twiddle_2d(x0 + lx, y0 + ly, side_log2) : (base_px + t);
      nir_dma_st_pco(false, nir_uadd64_32(dst_lo, dst_hi, pidx << 3), lo, hi);
   }
}

/* =========================================================================
 * Kernel 4: BC7 -> R8G8B8A8 (UNORM / SRGB)
 * ========================================================================= */
static inline uint
bc7_expand_chan(uint v, uint bits)
{
   return ((v << (8u - bits)) | (v >> (2u * bits - 8u))) & 0xffu;
}

static inline uint
bc7_set_chan(uint ep, uint comp, uint val)
{
   uint shift = comp << 3;
   return (ep & ~(0xffu << shift)) | ((val & 0xffu) << shift);
}

static inline uint
bc7_add_pbit_and_expand(uint ep, uint pbit, uint cbits, uint abits, bool has_pbit)
{
   uint tc = cbits + (has_pbit ? 1u : 0u);
   uint r = ep & 0xffu;
   uint g = (ep >> 8) & 0xffu;
   uint b = (ep >> 16) & 0xffu;
   uint a = (ep >> 24) & 0xffu;
   if (has_pbit) {
      r = (r << 1) | pbit;
      g = (g << 1) | pbit;
      b = (b << 1) | pbit;
      if (abits > 0u)
         a = (a << 1) | pbit;
   }
   r = bc7_expand_chan(r, tc);
   g = bc7_expand_chan(g, tc);
   b = bc7_expand_chan(b, tc);
   if (abits > 0u)
      a = bc7_expand_chan(a, abits + (has_pbit ? 1u : 0u));
   else
      a = 255u;
   return r | (g << 8) | (b << 16) | (a << 24);
}

KERNEL(32)
cs_bc7_decode_common(void)
{
   uint copy_xy = nir_load_preamble(1, PVR_BC_DATA_COPY_BLOCKS_XY, 0);
   uint blocks_x = copy_xy & 0xffffu;
   uint blocks_y = copy_xy >> 16;
   uint idx = bc_global_id();
   if (idx >= blocks_x * blocks_y)
      return;

   uint by = idx / blocks_x;
   uint bx = idx - by * blocks_x;

   uint src_lo = nir_load_preamble(1, PVR_BC_DATA_SRC_LO, 0);
   uint src_hi = nir_load_preamble(1, PVR_BC_DATA_SRC_HI, 0);
   uint dst_lo = nir_load_preamble(1, PVR_BC_DATA_DST_LO, 0);
   uint dst_hi = nir_load_preamble(1, PVR_BC_DATA_DST_HI, 0);
   uint src_row_blocks = nir_load_preamble(1, PVR_BC_DATA_SRC_ROW_BLOCKS, 0);
   uint side_log2 = nir_load_preamble(1, PVR_BC_DATA_DST_SIDE_LOG2, 0);
   uint dst_bxy = nir_load_preamble(1, PVR_BC_DATA_DST_BLOCK_XY, 0);
   uint mip_xy = nir_load_preamble(1, PVR_BC_DATA_MIP_SIZE_XY, 0);
   uint flags = nir_load_preamble(1, PVR_BC_DATA_FLAGS, 0);
   uint2 lut_addr = (uint2)(nir_load_preamble(1, PVR_BC_DATA_LUT_LO, 0),
                            nir_load_preamble(1, PVR_BC_DATA_LUT_HI, 0));

   bool is_small = (flags & PVR_BC_FLAG_SMALL_MIP) != 0u;
   uint2 saddr = bc_src_addr(bx, by, src_lo, src_hi, src_row_blocks, 16u, flags);
   uint4 blk = nir_dma_ld_pco(4, saddr);
   uint w0 = blk.x, w1 = blk.y, w2 = blk.z, w3 = blk.w;

   uint x0 = ((dst_bxy & 0xffffu) + bx) << 2;
   uint y0 = ((dst_bxy >> 16) + by) << 2;
   uint mip_w = mip_xy & 0xffffu;
   uint mip_h = mip_xy >> 16;

   uint b0 = w0 & 0xffu;
   bool reserved = (b0 == 0u);

   /* Pack all 6 RGBA8 endpoints into 6 scalar uint registers (0 scratch). */
   uint ep0 = 0u, ep1 = 0u, ep2 = 0u, ep3 = 0u, ep4 = 0u, ep5 = 0u;
   uint n_subsets = 1u, rotation = 0u, idx_sel = 0u;
   uint n_idx_bits = 2u, n_sec_idx_bits = 0u;
   uint subsets = 0u, anc_packed = 0u;
   uint bit_off = 0u;

   if (!reserved) {
      uint mode_idx = 31u - clz(b0 & (0u - b0));
      bit_off = mode_idx + 1u;

      uint m = bc_lut_ld(lut_addr, PVR_BC_LUT_BC7_MODES_OFF + mode_idx);
      n_subsets = m & 3u;
      uint n_part_bits = (m >> 2) & 7u;
      bool has_rot = ((m >> 5) & 1u) != 0u;
      bool has_idx_sel = ((m >> 6) & 1u) != 0u;
      uint n_cbits = (m >> 7) & 7u;
      uint n_abits = (m >> 10) & 15u;
      bool has_ep_pbits = ((m >> 14) & 1u) != 0u;
      bool has_sh_pbits = ((m >> 15) & 1u) != 0u;
      n_idx_bits = (m >> 16) & 7u;
      n_sec_idx_bits = (m >> 19) & 7u;

      uint part_num = bc_extract_bits128(w0, w1, w2, w3, bit_off, n_part_bits);
      bit_off += n_part_bits;

      if (n_subsets == 2u) {
         subsets = bc_lut_ld(lut_addr, PVR_BC_LUT_PART1_OFF + part_num);
         anc_packed = bc_lut_ld(lut_addr, PVR_BC_LUT_ANCHOR_OFF + part_num);
      } else if (n_subsets == 3u) {
         subsets = bc_lut_ld(lut_addr, PVR_BC_LUT_PART2_OFF + part_num);
         anc_packed = bc_lut_ld(lut_addr, PVR_BC_LUT_ANCHOR_OFF + part_num);
      }

      if (has_rot) {
         rotation = bc_extract_bits128(w0, w1, w2, w3, bit_off, 2u);
         bit_off += 2u;
      }
      if (has_idx_sel) {
         idx_sel = bc_extract_bits128(w0, w1, w2, w3, bit_off, 1u);
         bit_off += 1u;
      }

      uint n_eps = n_subsets << 1;
      for (uint c = 0u; c < 3u; c++) {
         for (uint e = 0u; e < n_eps; e++) {
            uint v = bc_extract_bits128(w0, w1, w2, w3, bit_off, n_cbits);
            bit_off += n_cbits;
            if (e == 0u) ep0 = bc7_set_chan(ep0, c, v);
            else if (e == 1u) ep1 = bc7_set_chan(ep1, c, v);
            else if (e == 2u) ep2 = bc7_set_chan(ep2, c, v);
            else if (e == 3u) ep3 = bc7_set_chan(ep3, c, v);
            else if (e == 4u) ep4 = bc7_set_chan(ep4, c, v);
            else ep5 = bc7_set_chan(ep5, c, v);
         }
      }

      if (n_abits > 0u) {
         for (uint e = 0u; e < n_eps; e++) {
            uint v = bc_extract_bits128(w0, w1, w2, w3, bit_off, n_abits);
            bit_off += n_abits;
            if (e == 0u) ep0 = bc7_set_chan(ep0, 3u, v);
            else if (e == 1u) ep1 = bc7_set_chan(ep1, 3u, v);
            else if (e == 2u) ep2 = bc7_set_chan(ep2, 3u, v);
            else if (e == 3u) ep3 = bc7_set_chan(ep3, 3u, v);
            else if (e == 4u) ep4 = bc7_set_chan(ep4, 3u, v);
            else ep5 = bc7_set_chan(ep5, 3u, v);
         }
      }

      uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u;
      if (has_ep_pbits) {
         p0 = bc_extract_bits128(w0, w1, w2, w3, bit_off, 1u);
         p1 = bc_extract_bits128(w0, w1, w2, w3, bit_off + 1u, 1u);
         bit_off += 2u;
         if (n_subsets >= 2u) {
            p2 = bc_extract_bits128(w0, w1, w2, w3, bit_off, 1u);
            p3 = bc_extract_bits128(w0, w1, w2, w3, bit_off + 1u, 1u);
            bit_off += 2u;
         }
         if (n_subsets == 3u) {
            p4 = bc_extract_bits128(w0, w1, w2, w3, bit_off, 1u);
            p5 = bc_extract_bits128(w0, w1, w2, w3, bit_off + 1u, 1u);
            bit_off += 2u;
         }
      } else if (has_sh_pbits) {
         p0 = p1 = bc_extract_bits128(w0, w1, w2, w3, bit_off, 1u);
         bit_off += 1u;
         if (n_subsets >= 2u) {
            p2 = p3 = bc_extract_bits128(w0, w1, w2, w3, bit_off, 1u);
            bit_off += 1u;
         }
      }

      bool has_p = has_ep_pbits || has_sh_pbits;
      ep0 = bc7_add_pbit_and_expand(ep0, p0, n_cbits, n_abits, has_p);
      ep1 = bc7_add_pbit_and_expand(ep1, p1, n_cbits, n_abits, has_p);
      if (n_subsets >= 2u) {
         ep2 = bc7_add_pbit_and_expand(ep2, p2, n_cbits, n_abits, has_p);
         ep3 = bc7_add_pbit_and_expand(ep3, p3, n_cbits, n_abits, has_p);
      }
      if (n_subsets == 3u) {
         ep4 = bc7_add_pbit_and_expand(ep4, p4, n_cbits, n_abits, has_p);
         ep5 = bc7_add_pbit_and_expand(ep5, p5, n_cbits, n_abits, has_p);
      }
   }

   uint anc2 = anc_packed & 0xffu;
   uint anc3_1 = (anc_packed >> 8) & 0xffu;
   uint anc3_2 = (anc_packed >> 16) & 0xffu;
   uint sec_base = bit_off + 16u * n_idx_bits - n_subsets;

   if (!is_small) {
      uint base_px = bc_twiddle_2d(x0, y0, side_log2);
      uint2 daddr = nir_uadd64_32(dst_lo, dst_hi, base_px << 2);
      for (uint p = 0u; p < 16u; p += 2u) {
         uint pix0 = 0u, pix1 = 0u;
         for (uint k = 0u; k < 2u; k++) {
            uint pv = 0u;
            if (!reserved) {
               uint t = p + k;
               uint lx = ((t >> 2) & 2u) | ((t >> 1) & 1u);
               uint ly = ((t >> 1) & 2u) | (t & 1u);
               uint texel = (ly << 2) | lx;

               uint anc_before = 0u;
               bool is_anc = (texel == 0u);
               if (texel != 0u) {
                  anc_before = 1u;
                  if (n_subsets == 2u) {
                     if (texel > anc2) anc_before++;
                     is_anc = (texel == anc2);
                  } else if (n_subsets == 3u) {
                     if (texel > anc3_1) anc_before++;
                     if (texel > anc3_2) anc_before++;
                     is_anc = (texel == anc3_1) || (texel == anc3_2);
                  }
               }

               uint ib0 = n_idx_bits - (is_anc ? 1u : 0u);
               uint i0 = bc_extract_bits128(w0, w1, w2, w3,
                                            bit_off + texel * n_idx_bits - anc_before,
                                            ib0);
               uint i1 = i0;
               if (n_sec_idx_bits > 0u) {
                  uint ib1 = n_sec_idx_bits - (is_anc ? 1u : 0u);
                  i1 = bc_extract_bits128(w0, w1, w2, w3,
                                          sec_base + texel * n_sec_idx_bits - anc_before,
                                          ib1);
               }

               uint ci = (idx_sel != 0u) ? i1 : i0;
               uint cib = (idx_sel != 0u) ? n_sec_idx_bits : n_idx_bits;
               uint ai = (n_sec_idx_bits > 0u && idx_sel == 0u) ? i1 : i0;
               uint aib = (n_sec_idx_bits > 0u && idx_sel == 0u) ? n_sec_idx_bits : n_idx_bits;

               uint cw = bc_weight(cib, ci);
               uint aw = bc_weight(aib, ai);

               uint sub = (subsets >> (texel << 1)) & 3u;
               uint ea = (sub == 0u) ? ep0 : ((sub == 1u) ? ep2 : ep4);
               uint eb = (sub == 0u) ? ep1 : ((sub == 1u) ? ep3 : ep5);

               uint r = ((64u - cw) * (ea & 0xffu) + cw * (eb & 0xffu) + 32u) >> 6;
               uint g = ((64u - cw) * ((ea >> 8) & 0xffu) + cw * ((eb >> 8) & 0xffu) + 32u) >> 6;
               uint b = ((64u - cw) * ((ea >> 16) & 0xffu) + cw * ((eb >> 16) & 0xffu) + 32u) >> 6;
               uint a = ((64u - aw) * ((ea >> 24) & 0xffu) + aw * ((eb >> 24) & 0xffu) + 32u) >> 6;

               if (rotation == 1u) { uint tmp = r; r = a; a = tmp; }
               else if (rotation == 2u) { uint tmp = g; g = a; a = tmp; }
               else if (rotation == 3u) { uint tmp = b; b = a; a = tmp; }

               pv = r | (g << 8) | (b << 16) | (a << 24);
            }
            if (k == 0u) pix0 = pv; else pix1 = pv;
         }
         nir_dma_st_pco(false, nir_uadd64_32(daddr.x, daddr.y, p << 2), pix0, pix1);
      }
   } else {
      for (uint ly = 0u; ly < 4u; ly++) {
         uint py = y0 + ly;
         if (py >= mip_h)
            continue;
         for (uint lx = 0u; lx < 4u; lx++) {
            uint px = x0 + lx;
            if (px >= mip_w)
               continue;
            uint pix = 0u;
            if (!reserved) {
               uint texel = (ly << 2) | lx;
               uint anc_before = 0u;
               bool is_anc = (texel == 0u);
               if (texel != 0u) {
                  anc_before = 1u;
                  if (n_subsets == 2u) {
                     if (texel > anc2) anc_before++;
                     is_anc = (texel == anc2);
                  } else if (n_subsets == 3u) {
                     if (texel > anc3_1) anc_before++;
                     if (texel > anc3_2) anc_before++;
                     is_anc = (texel == anc3_1) || (texel == anc3_2);
                  }
               }
               uint ib0 = n_idx_bits - (is_anc ? 1u : 0u);
               uint i0 = bc_extract_bits128(w0, w1, w2, w3,
                                            bit_off + texel * n_idx_bits - anc_before,
                                            ib0);
               uint i1 = i0;
               if (n_sec_idx_bits > 0u) {
                  uint ib1 = n_sec_idx_bits - (is_anc ? 1u : 0u);
                  i1 = bc_extract_bits128(w0, w1, w2, w3,
                                          sec_base + texel * n_sec_idx_bits - anc_before,
                                          ib1);
               }
               uint ci = (idx_sel != 0u) ? i1 : i0;
               uint cib = (idx_sel != 0u) ? n_sec_idx_bits : n_idx_bits;
               uint ai = (n_sec_idx_bits > 0u && idx_sel == 0u) ? i1 : i0;
               uint aib = (n_sec_idx_bits > 0u && idx_sel == 0u) ? n_sec_idx_bits : n_idx_bits;
               uint cw = bc_weight(cib, ci);
               uint aw = bc_weight(aib, ai);
               uint sub = (subsets >> (texel << 1)) & 3u;
               uint ea = (sub == 0u) ? ep0 : ((sub == 1u) ? ep2 : ep4);
               uint eb = (sub == 0u) ? ep1 : ((sub == 1u) ? ep3 : ep5);
               uint r = ((64u - cw) * (ea & 0xffu) + cw * (eb & 0xffu) + 32u) >> 6;
               uint g = ((64u - cw) * ((ea >> 8) & 0xffu) + cw * ((eb >> 8) & 0xffu) + 32u) >> 6;
               uint b = ((64u - cw) * ((ea >> 16) & 0xffu) + cw * ((eb >> 16) & 0xffu) + 32u) >> 6;
               uint a = ((64u - aw) * ((ea >> 24) & 0xffu) + aw * ((eb >> 24) & 0xffu) + 32u) >> 6;
               if (rotation == 1u) { uint tmp = r; r = a; a = tmp; }
               else if (rotation == 2u) { uint tmp = g; g = a; a = tmp; }
               else if (rotation == 3u) { uint tmp = b; b = a; a = tmp; }
               pix = r | (g << 8) | (b << 16) | (a << 24);
            }
            uint tidx = bc_twiddle_2d(px, py, side_log2);
            nir_dma_st_pco(false, nir_uadd64_32(dst_lo, dst_hi, tidx << 2), pix);
         }
      }
   }
}
