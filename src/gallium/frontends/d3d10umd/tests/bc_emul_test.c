/* SPDX-License-Identifier: MIT */

/*
 * Host test of the BCn emulation (sunxi_bc_emul.h): shadow layout, block
 * boxes, block copies, and decoded texels of blocks built by hand from the
 * format specifications (Microsoft "Texture Block Compression in
 * Direct3D 11", "BC6H Format", "BC7 Format"):
 *   BC1 four-colour and three-colour (transparent) blocks,
 *   BC4 UNORM and SNORM eight-value blocks,
 *   BC7 mode 6 (one subset, 7.7.7.7 + per-endpoint P bit, 4-bit indices),
 *   BC6H mode 11 (one region, 10-bit endpoints, no deltas, 4-bit indices).
 * The expected values are computed from the formulas of those documents,
 * not from Mesa.
 *
 * Build and run on the host. The format sources are compiled from this tree
 * (the format tables generated into $T/gen); the host build's libmesa_util
 * only supplies the rest of util (CPU detection):
 *   M=<windows-sunxi>/external/mesa F=$M/src/util/format
 *   B=<windows-sunxi>/out/mesa-g1-expej-host/build T=<scratch dir>
 *   mkdir -p $T/gen/util/format
 *   python3 $F/u_format_table.py $F/u_format.yaml --enums > $T/gen/util/format/u_format_gen.h
 *   python3 $F/u_format_table.py $F/u_format.yaml --header > $T/gen/util/format/u_format_pack.h
 *   python3 $F/u_format_table.py $F/u_format.yaml > $T/gen/util/format/u_format_table.c
 *   gcc -std=gnu11 -O1 -g -DHAVE_ENDIAN_H -DHAVE_PTHREAD -DHAVE_STRUCT_TIMESPEC \
 *       -DHAVE_TIMESPEC_GET -I$T/gen -I$T/gen/util/format -I$M/include -I$M/src -I$F \
 *       -I$M/src/gallium/include -I$M/src/gallium/frontends/d3d10umd \
 *       $M/src/gallium/frontends/d3d10umd/tests/bc_emul_test.c \
 *       $F/u_format.c $F/u_format_bptc.c $F/u_format_rgtc.c $F/u_format_s3tc.c \
 *       $F/u_format_latc.c $F/u_format_etc.c $F/u_format_fxt1.c $F/u_format_other.c \
 *       $F/u_format_yuv.c $F/u_format_zs.c $T/gen/util/format/u_format_table.c \
 *       $M/src/util/half_float.c $M/src/util/rgtc.c $B/src/util/libmesa_util.a \
 *       -lm -lpthread -ldl -o $T/bc_emul_test && $T/bc_emul_test
 */

#include <math.h>
#include <stdio.h>

#include "sunxi_bc_emul.h"

static int failures;

#define CHECK(cond, ...) \
   do { \
      if (!(cond)) { \
         failures++; \
         printf("FAIL %s:%d: ", __FILE__, __LINE__); \
         printf(__VA_ARGS__); \
         printf("\n"); \
      } \
   } while (0)

/* Write n bits of value at bit position *pos of a little-endian block. */
static void
put_bits(uint8_t *block, unsigned *pos, unsigned n, uint32_t value)
{
   for (unsigned i = 0; i < n; i++, (*pos)++) {
      if (value & (1u << i))
         block[*pos / 8] |= (uint8_t)(1u << (*pos % 8));
   }
}

static int
near(int a, int b, int tolerance)
{
   return abs(a - b) <= tolerance;
}

/* ---------------------------------------------------------------- BC1 */

static void
bc1_block(uint8_t block[8], uint16_t c0, uint16_t c1)
{
   block[0] = c0 & 0xff;
   block[1] = c0 >> 8;
   block[2] = c1 & 0xff;
   block[3] = c1 >> 8;
   /* Each row: texel i of the row has index i (0, 1, 2, 3). */
   for (unsigned r = 0; r < 4; r++)
      block[4 + r] = 0xe4;
}

static void
test_bc1(void)
{
   struct sunxi_bc bc;
   CHECK(sunxi_bc_init(&bc, PIPE_FORMAT_DXT1_RGBA, 4, 4, 1, 1, 1), "init");
   CHECK(bc.block_bytes == 8 && bc.size == 8, "BC1 4x4: %u bytes per block, %zu total", bc.block_bytes, bc.size);

   /* Four-colour mode (color0 > color1): pure red and pure blue. */
   uint8_t block[8];
   bc1_block(block, 0xf800, 0x001f);
   sunxi_bc_copy_blocks(&bc, 0, 0, 0, 0, 4, 4, 1, block, 8, 8, true);
   uint8_t out[4 * 4 * 4];
   CHECK(sunxi_bc_decode(&bc, 0, 0, 0, 0, 4, 4, 1, out, 16, 0), "decode");
   /* c2 = (2 c0 + c1) / 3, c3 = (c0 + 2 c1) / 3. */
   static const int expect4[4][4] = {
      { 255, 0, 0, 255 }, { 0, 0, 255, 255 }, { 170, 0, 85, 255 }, { 85, 0, 170, 255 },
   };
   for (unsigned y = 0; y < 4; y++) {
      for (unsigned x = 0; x < 4; x++) {
         const uint8_t *p = out + y * 16 + x * 4;
         for (unsigned c = 0; c < 4; c++)
            CHECK(near(p[c], expect4[x][c], 1), "BC1 4-colour texel %u,%u comp %u: %u, want %d", x, y, c, p[c], expect4[x][c]);
      }
   }

   /* Three-colour mode (color0 <= color1): index 2 = (c0 + c1) / 2, index 3 = transparent black. */
   bc1_block(block, 0x001f, 0xf800);
   sunxi_bc_copy_blocks(&bc, 0, 0, 0, 0, 4, 4, 1, block, 8, 8, true);
   CHECK(sunxi_bc_decode(&bc, 0, 0, 0, 0, 4, 4, 1, out, 16, 0), "decode");
   static const int expect3[4][4] = {
      { 0, 0, 255, 255 }, { 255, 0, 0, 255 }, { 127, 0, 127, 255 }, { 0, 0, 0, 0 },
   };
   for (unsigned x = 0; x < 4; x++) {
      const uint8_t *p = out + 2 * 16 + x * 4;
      for (unsigned c = 0; c < 4; c++)
         CHECK(near(p[c], expect3[x][c], 1), "BC1 3-colour texel %u comp %u: %u, want %d", x, c, p[c], expect3[x][c]);
   }
   sunxi_bc_fini(&bc);

   /* sRGB: the same bytes (the view does the conversion). */
   CHECK(sunxi_bc_init(&bc, PIPE_FORMAT_DXT1_SRGBA, 4, 4, 1, 1, 1), "init srgb");
   CHECK(sunxi_bc_decoded_format(bc.format) == PIPE_FORMAT_R8G8B8A8_SRGB, "BC1 sRGB stored as RGBA8 sRGB");
   bc1_block(block, 0xf800, 0x001f);
   sunxi_bc_copy_blocks(&bc, 0, 0, 0, 0, 4, 4, 1, block, 8, 8, true);
   CHECK(sunxi_bc_decode(&bc, 0, 0, 0, 0, 4, 4, 1, out, 16, 0), "decode srgb");
   CHECK(near(out[8], 170, 1) && near(out[10], 85, 1), "BC1 sRGB texel 2: %u %u, want 170 85 (unconverted)", out[8], out[10]);
   sunxi_bc_fini(&bc);
}

/* ---------------------------------------------------------------- BC4 */

static void
bc4_block(uint8_t block[8], uint8_t r0, uint8_t r1)
{
   memset(block, 0, 8);
   block[0] = r0;
   block[1] = r1;
   unsigned pos = 16;
   for (unsigned i = 0; i < 16; i++)
      put_bits(block, &pos, 3, i % 8);   /* texel i: code i % 8 */
}

static void
test_bc4(void)
{
   struct sunxi_bc bc;
   uint8_t block[8];
   uint8_t out[16];

   /* UNORM, red0 > red1: codes 2..7 are ((8 - k) red0 + (k - 1) red1) / 7. */
   CHECK(sunxi_bc_init(&bc, PIPE_FORMAT_RGTC1_UNORM, 4, 4, 1, 1, 1), "init");
   bc4_block(block, 200, 100);
   sunxi_bc_copy_blocks(&bc, 0, 0, 0, 0, 4, 4, 1, block, 8, 8, true);
   CHECK(sunxi_bc_decode(&bc, 0, 0, 0, 0, 4, 4, 1, out, 4, 0), "decode");
   for (unsigned i = 0; i < 16; i++) {
      const unsigned k = i % 8;
      const double v = k == 0 ? 200 : k == 1 ? 100 : ((8.0 - k) * 200 + (k - 1.0) * 100) / 7.0;
      CHECK(near(out[i], (int)lround(v), 1), "BC4 UNORM texel %u: %u, want %.1f", i, out[i], v);
   }

   /* The same bytes read through an SNORM view (typeless BC4). */
   bc.decode = sunxi_bc_view_decode(bc.format, PIPE_FORMAT_RGTC1_SNORM);
   CHECK(bc.decode == PIPE_FORMAT_RGTC1_SNORM, "view decode switches to SNORM");
   CHECK(sunxi_bc_view_decode(PIPE_FORMAT_DXT1_RGBA, PIPE_FORMAT_RGTC1_SNORM) == PIPE_FORMAT_DXT1_RGBA,
         "no switch across families");
   sunxi_bc_fini(&bc);

   /* SNORM: red0 = 127 (1.0), red1 = -127 (-1.0); red0 > red1 -> 8 values. */
   CHECK(sunxi_bc_init(&bc, PIPE_FORMAT_RGTC1_SNORM, 4, 4, 1, 1, 1), "init snorm");
   bc4_block(block, 0x7f, 0x81);
   sunxi_bc_copy_blocks(&bc, 0, 0, 0, 0, 4, 4, 1, block, 8, 8, true);
   CHECK(sunxi_bc_decode(&bc, 0, 0, 0, 0, 4, 4, 1, out, 4, 0), "decode snorm");
   for (unsigned i = 0; i < 16; i++) {
      const unsigned k = i % 8;
      const double v = k == 0 ? 127 : k == 1 ? -127 : ((8.0 - k) * 127 + (k - 1.0) * -127) / 7.0;
      CHECK(near((int8_t)out[i], (int)lround(v), 1), "BC4 SNORM texel %u: %d, want %.1f", i, (int8_t)out[i], v);
   }
   sunxi_bc_fini(&bc);
}

/* ---------------------------------------------------------------- BC7 */

static const unsigned weights4[16] = { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 };

/* Mode 6: e = (7-bit value << 1) | P. */
static void
bc7_mode6_block(uint8_t block[16], const unsigned c0[4], const unsigned c1[4], unsigned p0, unsigned p1,
                const unsigned index[16])
{
   memset(block, 0, 16);
   unsigned pos = 0;
   put_bits(block, &pos, 7, 1u << 6);          /* mode 6: six 0 bits, then 1 */
   for (unsigned c = 0; c < 4; c++) {
      put_bits(block, &pos, 7, c0[c]);
      put_bits(block, &pos, 7, c1[c]);
   }
   put_bits(block, &pos, 1, p0);
   put_bits(block, &pos, 1, p1);
   for (unsigned i = 0; i < 16; i++)
      put_bits(block, &pos, i == 0 ? 3 : 4, index[i]);   /* anchor: MSB implied 0 */
   CHECK(pos == 128, "BC7 mode 6 block is %u bits", pos);
}

static void
bc7_expect(const unsigned c0[4], const unsigned c1[4], unsigned p0, unsigned p1, unsigned index, int out[4])
{
   for (unsigned c = 0; c < 4; c++) {
      const unsigned e0 = (c0[c] << 1) | p0, e1 = (c1[c] << 1) | p1;
      const unsigned w = weights4[index];
      out[c] = (int)(((64 - w) * e0 + w * e1 + 32) >> 6);
   }
}

static void
test_bc7(void)
{
   static const unsigned c0[4] = { 127, 0, 64, 127 }, c1[4] = { 0, 127, 32, 0 };
   unsigned index[16];
   for (unsigned i = 0; i < 16; i++)
      index[i] = i;
   uint8_t block[16];
   bc7_mode6_block(block, c0, c1, 1, 0, index);

   /* An 8x4 texture (two blocks); the block goes in at x = 4. */
   struct sunxi_bc bc;
   CHECK(sunxi_bc_init(&bc, PIPE_FORMAT_BPTC_RGBA_UNORM, 8, 4, 1, 1, 1), "init");
   CHECK(bc.sub[0].row_pitch == 32, "BC7 8x4 row pitch %u", bc.sub[0].row_pitch);
   sunxi_bc_copy_blocks(&bc, 0, 4, 0, 0, 4, 4, 1, block, 16, 16, true);
   uint8_t out[8 * 4 * 4];
   memset(out, 0xcd, sizeof(out));
   CHECK(sunxi_bc_decode(&bc, 0, 0, 0, 0, 8, 4, 1, out, 32, 0), "decode");
   for (unsigned i = 0; i < 16; i++) {
      int want[4];
      bc7_expect(c0, c1, 1, 0, index[i], want);
      const uint8_t *p = out + (i / 4) * 32 + (4 + i % 4) * 4;
      for (unsigned c = 0; c < 4; c++)
         CHECK(p[c] == want[c], "BC7 mode 6 texel %u comp %u: %u, want %d", i, c, p[c], want[c]);
   }
   /* The untouched first block is all zeros: not a valid mode, decodes to 0. */
   CHECK(out[0] == 0 && out[3] == 0, "BC7 zero block: %u %u", out[0], out[3]);
   sunxi_bc_fini(&bc);

   CHECK(util_format_linear(PIPE_FORMAT_BPTC_SRGBA) == PIPE_FORMAT_BPTC_RGBA_UNORM, "BPTC sRGB linear twin");
   CHECK(util_format_linear(PIPE_FORMAT_DXT5_SRGBA) == PIPE_FORMAT_DXT5_RGBA, "DXT5 sRGB linear twin");
}

/* ---------------------------------------------------------------- BC6H */

static unsigned
bc6h_unquantize_unsigned(unsigned v, unsigned bits)
{
   if (bits >= 15 || v == 0)
      return v;
   if (v == (1u << bits) - 1)
      return 0xffff;
   return ((v << 16) + 0x8000) >> bits;
}

static void
test_bc6h(void)
{
   /* Mode 11: 5 mode bits 00011, rw gw bw rx gx bx (10 bits each), 63 index bits. */
   static const unsigned w0[3] = { 0, 512, 100 }, w1[3] = { 1023, 256, 900 };
   uint8_t block[16];
   memset(block, 0, sizeof(block));
   unsigned pos = 0;
   put_bits(block, &pos, 5, 0x03);
   for (unsigned c = 0; c < 3; c++)
      put_bits(block, &pos, 10, w0[c]);
   for (unsigned c = 0; c < 3; c++)
      put_bits(block, &pos, 10, w1[c]);
   for (unsigned i = 0; i < 16; i++)
      put_bits(block, &pos, i == 0 ? 3 : 4, i);
   CHECK(pos == 128, "BC6H mode 11 block is %u bits", pos);

   struct sunxi_bc bc;
   CHECK(sunxi_bc_init(&bc, PIPE_FORMAT_BPTC_RGB_UFLOAT, 4, 4, 1, 1, 1), "init");
   sunxi_bc_copy_blocks(&bc, 0, 0, 0, 0, 4, 4, 1, block, 16, 16, true);
   uint16_t out[4 * 4 * 4];
   CHECK(sunxi_bc_decode(&bc, 0, 0, 0, 0, 4, 4, 1, out, 4 * 4 * 2, 0), "decode");
   for (unsigned i = 0; i < 16; i++) {
      const unsigned w = weights4[i];
      for (unsigned c = 0; c < 3; c++) {
         const unsigned a = bc6h_unquantize_unsigned(w0[c], 10), b = bc6h_unquantize_unsigned(w1[c], 10);
         const unsigned interp = ((64 - w) * a + w * b + 32) >> 6;
         const unsigned half = (interp * 31) >> 6;   /* finish_unquantize, unsigned */
         const uint16_t got = out[i * 4 + c];
         CHECK(got == half, "BC6H texel %u comp %u: 0x%04x, want 0x%04x", i, c, got, half);
      }
      CHECK(out[i * 4 + 3] == 0x3c00, "BC6H texel %u alpha 0x%04x, want 1.0", i, out[i * 4 + 3]);
   }
   sunxi_bc_fini(&bc);
}

/* ---------------------------------------------------------- layout, edges */

static void
test_layout(void)
{
   struct sunxi_bc bc;
   /* 6x6 BC1, 3 levels (6x6, 3x3, 1x1), 2 array slices. */
   CHECK(sunxi_bc_init(&bc, PIPE_FORMAT_DXT1_RGBA, 6, 6, 1, 3, 2), "init");
   CHECK(bc.subresources == 6, "subresources %u", bc.subresources);
   CHECK(bc.sub[0].row_pitch == 16 && bc.sub[0].slice_pitch == 32, "level 0 pitches %u %u",
         bc.sub[0].row_pitch, bc.sub[0].slice_pitch);
   CHECK(bc.sub[1].row_pitch == 8 && bc.sub[1].width == 3 && bc.sub[2].width == 1, "levels 1, 2");
   CHECK(bc.sub[3].offset == 48 && bc.size == 96, "slice 1 at %zu, size %zu", bc.sub[3].offset, bc.size);

   unsigned x = 5, y = 5, z = 0, w = 1, h = 1, d = 1;
   CHECK(sunxi_bc_block_box(&bc, 0, &x, &y, &z, &w, &h, &d) && x == 4 && y == 4 && w == 2 && h == 2,
         "block box 5,5 1x1 -> %u,%u %ux%u", x, y, w, h);
   x = 1, y = 2, w = 2, h = 1;
   CHECK(sunxi_bc_block_box(&bc, 0, &x, &y, &z, &w, &h, &d) && x == 0 && y == 0 && w == 4 && h == 4,
         "block box 1,2 2x1 -> %u,%u %ux%u", x, y, w, h);
   x = 6, y = 0, w = 1, h = 1;
   CHECK(!sunxi_bc_block_box(&bc, 0, &x, &y, &z, &w, &h, &d), "box outside the level");

   /* Fill level 0 of slice 1 with four different blocks and decode the
    * whole 6x6 level into a buffer of exactly 6x6 texels plus a guard. */
   uint8_t blocks[4][8];
   bc1_block(blocks[0], 0xf800, 0xf800);   /* red */
   bc1_block(blocks[1], 0x07e0, 0x07e0);   /* green */
   bc1_block(blocks[2], 0x001f, 0x001f);   /* blue */
   bc1_block(blocks[3], 0xffff, 0xffff);   /* white */
   sunxi_bc_copy_blocks(&bc, 3, 0, 0, 0, 6, 6, 1, blocks, 16, 32, true);
   uint8_t out[6 * 6 * 4 + 16];
   memset(out, 0xcd, sizeof(out));
   CHECK(sunxi_bc_decode(&bc, 3, 0, 0, 0, 6, 6, 1, out, 24, 0), "decode 6x6");
   for (unsigned i = 0; i < 16; i++)
      CHECK(out[6 * 6 * 4 + i] == 0xcd, "guard byte %u overwritten", i);
   CHECK(out[0] == 255 && out[1] == 0, "texel 0,0 red");
   CHECK(out[4 * 4 + 1] == 255 && out[4 * 4] == 0, "texel 4,0 green");
   CHECK(out[5 * 24 + 0 * 4 + 2] == 255 && out[5 * 24] == 0, "texel 0,5 blue");
   CHECK(out[5 * 24 + 5 * 4] == 255 && out[5 * 24 + 5 * 4 + 1] == 255, "texel 5,5 white");
   /* Slice 0 stays zero. */
   CHECK(bc.data[0] == 0 && bc.data[47] == 0, "slice 0 untouched");

   /* Read the blocks back out. */
   uint8_t back[4][8];
   sunxi_bc_copy_blocks(&bc, 3, 0, 0, 0, 6, 6, 1, back, 16, 32, false);
   CHECK(!memcmp(back, blocks, sizeof(back)), "blocks read back");

   /* The 1x1 level: one block, one texel decoded. */
   uint8_t one[4 + 4];
   memset(one, 0xcd, sizeof(one));
   sunxi_bc_copy_blocks(&bc, 5, 0, 0, 0, 1, 1, 1, blocks[3], 8, 8, true);
   CHECK(sunxi_bc_decode(&bc, 5, 0, 0, 0, 1, 1, 1, one, 4, 0), "decode 1x1");
   CHECK(one[0] == 255 && one[3] == 255 && one[4] == 0xcd, "1x1 level: %u %u guard %u", one[0], one[3], one[4]);
   sunxi_bc_fini(&bc);

   /* 3D: 8x4x2 BC7, slices decoded with their own stride. */
   CHECK(sunxi_bc_init(&bc, PIPE_FORMAT_BPTC_RGBA_UNORM, 8, 4, 2, 2, 1), "init 3D");
   CHECK(bc.sub[0].slice_pitch == 32 && bc.sub[1].offset == 64 && bc.sub[1].depth == 1, "3D layout");
   unsigned index[16] = { 0 };
   static const unsigned c0[4] = { 127, 127, 127, 127 }, c1[4] = { 0, 0, 0, 0 };
   uint8_t block[16];
   bc7_mode6_block(block, c0, c1, 1, 1, index);
   sunxi_bc_copy_blocks(&bc, 0, 4, 0, 1, 4, 4, 1, block, 16, 16, true);
   uint8_t vol[2][8 * 4 * 4];
   memset(vol, 0xcd, sizeof(vol));
   CHECK(sunxi_bc_decode(&bc, 0, 0, 0, 0, 8, 4, 2, vol, 32, sizeof(vol[0])), "decode 3D");
   CHECK(vol[0][16] == 0 && vol[1][16] == 255 && vol[1][0] == 0, "3D slice 1 block 1: %u %u %u",
         vol[0][16], vol[1][16], vol[1][0]);
   sunxi_bc_fini(&bc);

   CHECK(!sunxi_bc_init(&bc, PIPE_FORMAT_R8G8B8A8_UNORM, 4, 4, 1, 1, 1), "not a BC format");
   CHECK(sunxi_bc_decoded_format(PIPE_FORMAT_ETC2_RGB8) == PIPE_FORMAT_NONE, "ETC2 not emulated");
}

int
main(void)
{
   test_bc1();
   test_bc4();
   test_bc7();
   test_bc6h();
   test_layout();
   if (failures) {
      printf("%d check(s) failed\n", failures);
      return 1;
   }
   printf("bc_emul_test: all checks passed\n");
   return 0;
}
