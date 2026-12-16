/* SPDX-License-Identifier: MIT */
/*
 * Host test of sunxi_dxva_vp9.c (Linux). From src/gallium/frontends/d3d10umd:
 *
 *   W=../../../../../..; VE=$W/drivers/multimedia/sunxi_cedar_ve; S=$W/out/dxva-test-streams
 *   cc -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
 *      -Wall -Wextra -Itests/dxva_host -I. -I../../.. -I$VE -o sunxi_dxva_vp9_test \
 *      tests/sunxi_dxva_vp9_test.c sunxi_dxva_vp9.c sunxi_vp9_prob.c $VE/ve_hw_vp9.c
 *   ./sunxi_dxva_vp9_test $S/vp9-main.ivf $S/vp9-lossless-er.ivf $S/vp9-fp-resize.ivf
 *
 * Streams from libvpx's vpxenc: 640x360 with hidden alt-ref frames in
 * superframes, 2x2 tiles and cyclic-refresh segmentation; CIF lossless and
 * error resilient; 640x360 frame parallel.
 *
 * The test is the DXVA host: it splits superframes, parses the uncompressed
 * headers itself (keeping the segmentation and loop-filter state across
 * frames as the specification wants), keeps the 8 reference slots on
 * permuted surfaces and fills DXVA_PicParams_VP9. Beside the back end it
 * keeps its own four probability contexts (the reset / load / store rules
 * written here from the specification; the compressed header and the
 * adaptation through sunxi_vp9_prob.c, which tmp-side differential tests
 * checked against libvpx itself). The fake kernel runs the real
 * SunxiVeHwVp9CheckFrame / _FrameFits; the fake engine checks every
 * descriptor field against the test's own values (dequantisers and loop
 * filter levels computed here), the bitstream and header size, the table
 * buffer (tile list and probabilities packed by the test's own packer,
 * counts cleared, the segment map the test expects), the references by
 * tags; then writes random symbol counts (the test's own writer of the
 * engine layout) and a random segment map, which the test feeds into its
 * own contexts and maps. Five memory modes, a synthetic scaled-reference
 * frame, argument checks and a fixed-seed fuzz.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_dxva_vp9.h"
#include "sunxi_vp9_prob.h"
#include "ve_hw_vp9.h"
#include "imagination/vulkan/winsys/wddm/gpu/sunxi_gpu_uapi.h"
#include "util/sunxi_trace.h"
#include "pipe/p_state.h"

static unsigned g_fail, g_checks;
static int g_verbose, g_quiet;

#define CHECK(c, ...) do { if (g_quiet) break; g_checks++; if (!(c)) { g_fail++; if (g_fail < 40) { \
   printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

void sunxi_trace_write(const char *msg)
{
   if (g_verbose)
      fputs(msg, stderr);
}

void sunxi_trace_printf(const char *format, ...)
{
   char buf[512];
   va_list ap;
   va_start(ap, format);
   vsnprintf(buf, sizeof(buf), format, ap);
   va_end(ap);
   sunxi_trace_write(buf);
}

/* ---- fake sunxi_gpu (as tests/sunxi_dxva_hevc_test.c) ---- */

#define MAX_BOS 1024

typedef struct {
   int used;
   uint8_t *mem;
   uint64_t bytes;
   uint64_t addr;
   int scattered;
} FBO;

static FBO g_bo[MAX_BOS];
static uint64_t g_next_addr = 0x40000000ull;

typedef struct {
   int iommu, refuse_textures, window_full_after;
} MODE;

static MODE g_mode;
static unsigned g_pictures_done;

static uint32_t NewBo(uint64_t bytes, uint32_t flags)
{
   for (uint32_t h = 1; h < MAX_BOS; ++h) {
      if (g_bo[h].used)
         continue;
      FBO *b = &g_bo[h];
      b->used = 1;
      b->bytes = bytes;
      b->mem = calloc(1, (size_t)bytes);
      b->scattered = !(flags & SUNXI_GPU_BO_FLAG_CONTIGUOUS);
      b->addr = g_next_addr;
      g_next_addr += (bytes + 0xFFFFFull) & ~0xFFFFFull;
      if (g_next_addr > 0xF0000000ull)
         g_next_addr = 0x40000000ull;
      return h;
   }
   return 0;
}

static void FreeBo(uint32_t h)
{
   if (h && h < MAX_BOS && g_bo[h].used) {
      free(g_bo[h].mem);
      memset(&g_bo[h], 0, sizeof(g_bo[h]));
   }
}

typedef struct {
   struct pipe_resource res;
   uint32_t handle;
   unsigned stride;
} TEX;

bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle, uint64_t *size, unsigned *stride);
int32_t pvr_native_os_escape(uint32_t op, void *data, uint32_t size);
void *pvr_native_os_bo_map(uint32_t handle);
void pvr_native_os_sync_map(void *addr);
int pvr_native_os_munmap(void *addr, size_t length);

bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle, uint64_t *size, unsigned *stride)
{
   TEX *t = (TEX *)resource;
   if (!t->handle || !g_bo[t->handle].used)
      return false;
   *handle = t->handle;
   *size = g_bo[t->handle].bytes;
   *stride = t->stride;
   return true;
}

void *pvr_native_os_bo_map(uint32_t handle) { return handle < MAX_BOS && g_bo[handle].used ? g_bo[handle].mem : NULL; }
void pvr_native_os_sync_map(void *addr) { (void)addr; }
int pvr_native_os_munmap(void *addr, size_t length) { (void)addr; (void)length; return 0; }

static uint32_t Rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static void Wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }

static int Resolve(uint32_t h, uint64_t off, uint64_t *addr, uint64_t *avail, int *refused)
{
   if (!h || h >= MAX_BOS || !g_bo[h].used)
      return -1;
   const FBO *b = &g_bo[h];
   if (b->scattered && (!g_mode.iommu ||
                        (g_mode.window_full_after && g_pictures_done >= (unsigned)g_mode.window_full_after))) {
      *refused = 1;
      return -1;
   }
   if (off > b->bytes)
      return -1;
   *addr = b->addr + off;
   *avail = b->bytes - off;
   return 0;
}

static uint8_t *Mem(uint32_t h, uint64_t addr) { return g_bo[h].mem + (addr - g_bo[h].addr); }

static uint32_t Tag(int n) { return 0x56390000u ^ (uint32_t)(n & 0xFFFF); }

/* ---- the test's own engine-layout writers / packers ---- */

static void W32(uint8_t *p, uint32_t off, uint32_t v) { memcpy(p + off, &v, 4); }

static uint32_t Pk(const uint8_t *b, unsigned n)
{
   uint32_t v = 0;
   for (unsigned i = 0; i < n; ++i) v |= (uint32_t)b[i] << (8u * i);
   return v;
}

/* VP9_ENTROPY written word by word from the notes' table (§3.2). */
static void TestPack(uint8_t *t, const sunxi_vp9_frame_context *fc, const DXVA_segmentation_VP9 *seg)
{
   memset(t, 0, 0xAFC);
   W32(t, 0x000, fc->tx_probs.p8x8[0][0] | (uint32_t)fc->tx_probs.p8x8[1][0] << 8);
   for (unsigned c = 0; c < 2; ++c) {
      W32(t, 0x004 + 4 * c, Pk(fc->tx_probs.p16x16[c], 2));
      W32(t, 0x00C + 4 * c, Pk(fc->tx_probs.p32x32[c], 3));
   }
   for (unsigned tx = 0; tx < 4; ++tx) for (unsigned pl = 0; pl < 2; ++pl) for (unsigned r = 0; r < 2; ++r)
      for (unsigned b = 0; b < 6; ++b) for (unsigned c = 0; c < 6; ++c) {
         const unsigned word = (((tx * 2 + pl) * 2 + r) * 6 + b) * 6 + c;
         W32(t, 0x014 + 4 * word, Pk(fc->coef_probs[tx][pl][r][b][c], 3));
      }
   W32(t, 0x914, Pk(fc->skip_probs, 3));
   for (unsigned c = 0; c < 7; ++c) W32(t, 0x918 + 4 * c, Pk(fc->inter_mode_probs[c], 3));
   for (unsigned c = 0; c < 4; ++c) W32(t, 0x934 + 4 * c, Pk(fc->switchable_interp_prob[c], 2));
   W32(t, 0x944, Pk(fc->intra_inter_prob, 4));
   W32(t, 0x948, Pk(fc->comp_inter_prob, 4)); W32(t, 0x94C, fc->comp_inter_prob[4]);
   W32(t, 0x950, Pk(fc->comp_ref_prob, 4)); W32(t, 0x954, fc->comp_ref_prob[4]);
   for (unsigned c = 0; c < 5; ++c) W32(t, 0x958 + 4 * c, Pk(fc->single_ref_prob[c], 2));
   for (unsigned g = 0; g < 4; ++g) {
      W32(t, 0x970 + 16 * g, Pk(fc->y_mode_prob[g], 4));
      W32(t, 0x974 + 16 * g, Pk(fc->y_mode_prob[g] + 4, 4));
      W32(t, 0x978 + 16 * g, fc->y_mode_prob[g][8]);
   }
   for (unsigned m = 0; m < 10; ++m) {
      W32(t, 0x9B0 + 16 * m, Pk(fc->uv_mode_prob[m], 4));
      W32(t, 0x9B4 + 16 * m, Pk(fc->uv_mode_prob[m] + 4, 4));
      W32(t, 0x9B8 + 16 * m, fc->uv_mode_prob[m][8]);
   }
   for (unsigned c = 0; c < 16; ++c) W32(t, 0xA50 + 4 * c, Pk(fc->partition_prob[c], 3));
   W32(t, 0xA90, Pk(fc->nmvc.joints, 3));
   const unsigned base[2] = { 0xAC4, 0xA94 };   /* comps[0] rows, comps[1] columns */
   for (unsigned k = 0; k < 2; ++k) {
      const sunxi_vp9_mv_component *m = &fc->nmvc.comps[k];
      const unsigned o = base[k];
      W32(t, o, m->sign | (uint32_t)m->class0[0] << 8 | (uint32_t)m->class0_hp << 16 | (uint32_t)m->hp << 24);
      W32(t, o + 4, Pk(m->class0_fp[0], 3));
      W32(t, o + 8, Pk(m->class0_fp[1], 3));
      W32(t, o + 12, Pk(m->classes, 4)); W32(t, o + 16, Pk(m->classes + 4, 4)); W32(t, o + 20, Pk(m->classes + 8, 2));
      W32(t, o + 28, Pk(m->bits, 4)); W32(t, o + 32, Pk(m->bits + 4, 4)); W32(t, o + 36, Pk(m->bits + 8, 2));
      W32(t, o + 40, Pk(m->fp, 3));
   }
   W32(t, 0xAF0, Pk(seg->tree_probs, 4)); W32(t, 0xAF4, Pk(seg->tree_probs + 4, 3));
   W32(t, 0xAF8, Pk(seg->pred_probs, 3));
}

/* VP9_COUNTS written field by field at the notes' offsets (§3.3). */
static void TestWriteCounts(uint8_t *h, const sunxi_vp9_counts *c)
{
   memset(h, 0, 0x3398);
   unsigned o;
   o = 0x0000; for (unsigned a = 0; a < 2; ++a) for (unsigned b = 0; b < 2; ++b, o += 4) W32(h, o, c->tx.p8x8[a][b]);
   o = 0x0010; for (unsigned a = 0; a < 2; ++a) for (unsigned b = 0; b < 3; ++b, o += 4) W32(h, o, c->tx.p16x16[a][b]);
   o = 0x0028; for (unsigned a = 0; a < 2; ++a) for (unsigned b = 0; b < 4; ++b, o += 4) W32(h, o, c->tx.p32x32[a][b]);
   o = 0x0048; for (unsigned k = 0; k < 576; ++k, o += 4) W32(h, o, (&c->eob_branch[0][0][0][0][0])[k]);
   o = 0x0948; for (unsigned k = 0; k < 2304; ++k, o += 4) W32(h, o, (&c->coef[0][0][0][0][0][0])[k]);
   o = 0x2D48; for (unsigned a = 0; a < 3; ++a) for (unsigned b = 0; b < 2; ++b, o += 4) W32(h, o, c->skip[a][b]);
   o = 0x2D60; for (unsigned a = 0; a < 7; ++a) for (unsigned b = 0; b < 4; ++b, o += 4) W32(h, o, c->inter_mode[a][b]);
   o = 0x2DD0; for (unsigned a = 0; a < 4; ++a) for (unsigned b = 0; b < 3; ++b, o += 4) W32(h, o, c->switchable_interp[a][b]);
   o = 0x2E00; for (unsigned a = 0; a < 4; ++a) for (unsigned b = 0; b < 2; ++b, o += 4) W32(h, o, c->intra_inter[a][b]);
   o = 0x2E20; for (unsigned a = 0; a < 5; ++a) for (unsigned b = 0; b < 2; ++b, o += 4) W32(h, o, c->comp_inter[a][b]);
   o = 0x2E48; for (unsigned a = 0; a < 5; ++a) for (unsigned b = 0; b < 2; ++b, o += 4) W32(h, o, c->comp_ref[a][b]);
   o = 0x2E70; for (unsigned a = 0; a < 5; ++a) for (unsigned b = 0; b < 2; ++b) for (unsigned d = 0; d < 2; ++d, o += 4) W32(h, o, c->single_ref[a][b][d]);
   o = 0x2EC0; for (unsigned a = 0; a < 4; ++a) for (unsigned b = 0; b < 10; ++b, o += 4) W32(h, o, c->y_mode[a][b]);
   o = 0x2F60; for (unsigned a = 0; a < 10; ++a) for (unsigned b = 0; b < 10; ++b, o += 4) W32(h, o, c->uv_mode[a][b]);
   o = 0x30F0; for (unsigned a = 0; a < 16; ++a) for (unsigned b = 0; b < 4; ++b, o += 4) W32(h, o, c->partition[a][b]);
   o = 0x31F0; for (unsigned a = 0; a < 4; ++a, o += 4) W32(h, o, c->mv.joints[a]);
   const unsigned base[2] = { 0x32CC, 0x3200 };
   for (unsigned k = 0; k < 2; ++k) {
      const sunxi_vp9_mv_component_counts *m = &c->mv.comps[k];
      o = base[k];
      for (unsigned a = 0; a < 2; ++a, o += 4) W32(h, o, m->sign[a]);
      for (unsigned a = 0; a < 2; ++a, o += 4) W32(h, o, m->class0[a]);
      for (unsigned a = 0; a < 2; ++a, o += 4) W32(h, o, m->class0_hp[a]);
      for (unsigned a = 0; a < 2; ++a, o += 4) W32(h, o, m->hp[a]);
      for (unsigned a = 0; a < 11; ++a, o += 4) W32(h, o, m->classes[a]);
      for (unsigned a = 0; a < 10; ++a) for (unsigned b = 0; b < 2; ++b, o += 4) W32(h, o, m->bits[a][b]);
      for (unsigned a = 0; a < 2; ++a) for (unsigned b = 0; b < 4; ++b, o += 4) W32(h, o, m->class0_fp[a][b]);
      for (unsigned a = 0; a < 4; ++a, o += 4) W32(h, o, m->fp[a]);
   }
}

static unsigned g_rnd = 4242;
static unsigned Rnd(void) { g_rnd = g_rnd * 1103515245u + 12345u; return g_rnd >> 8; }

static void RandomCounts(sunxi_vp9_counts *c)
{
   unsigned *u = (unsigned *)c;
   const unsigned big = 1u + Rnd() % 300u;
   for (size_t k = 0; k < sizeof(*c) / 4; ++k) u[k] = Rnd() % big;
   for (unsigned k = 0; k < 576; ++k) (&c->eob_branch[0][0][0][0][0])[k] += (&c->coef[0][0][0][0][0][0])[4 * k + 3];
}

/* ---- what the frame being decoded must look like ---- */

typedef struct {
   int active;
   SUNXI_VE_VP9_PARAMS v;        /* frames zero */
   uint8_t tiles[16 * 256];
   unsigned tile_bytes;
   uint8_t probs[0xAFC];
   const uint8_t *frame;
   size_t bytes;
   uint32_t hdr;
   int ref_tag[3], cur_tag;
   const uint8_t *segmap_in;     /* NULL: segmentation off */
   size_t seg_bytes;
   sunxi_vp9_counts counts;      /* written by the engine */
   uint8_t segmap_out[65536];
   int wrote_map;
   int submitted;
   int fail_engine;
} EXPECT;

static EXPECT g_exp;

static int32_t EscVeVp9(SUNXI_GPU_ESC_ACCEL_VE_VP9 *r, uint32_t size)
{
   if (size < sizeof(*r) + sizeof(SUNXI_VE_VP9_DESC) || r->desc_abi != SUNXI_VE_VP9_DESC_ABI ||
       r->desc_bytes != sizeof(SUNXI_VE_VP9_DESC))
      return (int32_t)0xC0000059u;
   SUNXI_VE_VP9_DESC d;
   memcpy(&d, r + 1, sizeof(d));
   SUNXI_VE_VP9_EXTENTS e;
   memset(&e, 0, sizeof(e));
   r->check = r->fits = r->irq_status = r->decoded_mbs = 0;
   int refused = 0, bad = 0;
   bad |= Resolve(r->bitstream_bo, d.BitstreamPhys, &d.BitstreamPhys, &e.Bitstream, &refused);
   bad |= Resolve(r->table_bo, d.TablePhys, &d.TablePhys, &e.Table, &refused);
   bad |= Resolve(r->neighbour_bo, d.NeighbourPhys, &d.NeighbourPhys, &e.Neighbour, &refused);
   bad |= Resolve(r->col_mv_bo, d.ColMvPhys, &d.ColMvPhys, &e.ColMv, &refused);
   for (unsigned i = 0; i < 4; ++i) {
      SUNXI_VE_VP9_FRAME *f = &d.Vp9.Frames[i];
      if (!r->picture_bo[i]) {
         memset(f, 0, sizeof(*f));
         continue;
      }
      bad |= Resolve(r->picture_bo[i], f->LumaPhys, &f->LumaPhys, &e.Frames[i].Luma, &refused);
      bad |= Resolve(r->picture_bo[i], f->ChromaPhys, &f->ChromaPhys, &e.Frames[i].Chroma, &refused);
   }
   if (refused)
      return (int32_t)0xC0000010u;
   CHECK(!bad, "a BO offset outside its BO");
   if (bad)
      return (int32_t)0xC0000023u;
   r->check = (uint32_t)SunxiVeHwVp9CheckFrame(&d);
   CHECK(r->check == 0, "frame refused by the engine check: %u", r->check);
   if (r->check)
      return 0;
   r->fits = SunxiVeHwVp9FrameFits(&d, &e);
   CHECK(r->fits, "frame does not fit its buffers");
   if (!r->fits)
      return 0;
   uint8_t *t = Mem(r->table_bo, d.TablePhys);
   if (!g_exp.active) {                     /* fuzz / argument checks */
      memset(t + 0x4B00, 0, 0x3398);
      r->irq_status = SUNXI_VE_HEVC_STAT_SUCCESS;
      return 0;
   }
   g_exp.submitted++;
   SUNXI_VE_VP9_PARAMS p = d.Vp9;
   memset(p.Frames, 0, sizeof(p.Frames));
   const SUNXI_VE_VP9_PARAMS *x = &g_exp.v;
   CHECK(p.Width == x->Width && p.Height == x->Height && p.Intra == x->Intra, "size / intra");
   CHECK(!memcmp(p.RefWidth, x->RefWidth, sizeof(p.RefWidth)) && !memcmp(p.RefHeight, x->RefHeight, sizeof(p.RefHeight)),
         "reference sizes %ux%u %ux%u %ux%u", p.RefWidth[0], p.RefHeight[0], p.RefWidth[1], p.RefHeight[1], p.RefWidth[2], p.RefHeight[2]);
   CHECK(!memcmp(p.SignBias, x->SignBias, 3) && p.AllowHighPrecisionMv == x->AllowHighPrecisionMv, "sign bias / hp");
   CHECK(p.InterpFilter == x->InterpFilter, "interp filter %u, want %u", p.InterpFilter, x->InterpFilter);
   CHECK(p.LoopFilter == x->LoopFilter && p.Sharpness == x->Sharpness && p.Lossless == x->Lossless, "loop filter / lossless");
   CHECK(p.SegEnabled == x->SegEnabled && p.SegUpdateMap == x->SegUpdateMap && p.SegTemporalUpdate == x->SegTemporalUpdate,
         "segmentation flags");
   CHECK(p.TxMode == x->TxMode && p.ReferenceMode == x->ReferenceMode, "tx mode %u ref mode %u, want %u %u", p.TxMode,
         p.ReferenceMode, x->TxMode, x->ReferenceMode);
   CHECK(p.UsePrevFrameMvs == x->UsePrevFrameMvs && p.Counts == x->Counts, "prev MVs / counts");
   CHECK(p.Log2TileCols == x->Log2TileCols && p.Log2TileRows == x->Log2TileRows, "tiles");
   CHECK(p.SegRefEnabled == x->SegRefEnabled && p.SegSkipEnabled == x->SegSkipEnabled &&
            !memcmp(p.SegRefData, x->SegRefData, 8), "segment features");
   CHECK(!memcmp(p.Dequant, x->Dequant, sizeof(p.Dequant)), "dequantisers (seg 0: %u/%u %u/%u, want %u/%u %u/%u)",
         p.Dequant[0][0][0], p.Dequant[0][0][1], p.Dequant[1][0][0], p.Dequant[1][0][1], x->Dequant[0][0][0],
         x->Dequant[0][0][1], x->Dequant[1][0][0], x->Dequant[1][0][1]);
   CHECK(!memcmp(p.LoopFilterLevel, x->LoopFilterLevel, sizeof(p.LoopFilterLevel)), "loop filter levels");
   CHECK(d.BitstreamBytes == g_exp.bytes && d.HeaderBytes == g_exp.hdr &&
            !memcmp(Mem(r->bitstream_bo, d.BitstreamPhys), g_exp.frame, g_exp.bytes),
         "bitstream (%u bytes, header %u; want %zu, %u)", d.BitstreamBytes, d.HeaderBytes, g_exp.bytes, g_exp.hdr);
   CHECK(!memcmp(t, g_exp.tiles, g_exp.tile_bytes), "tile list");
   CHECK(!memcmp(t + 0x4000, g_exp.probs, 0xAFC), "probabilities");
   if (x->Counts) {
      bool zero = true;
      for (unsigned k = 0; k < 0x3398; ++k) zero = zero && t[0x4B00 + k] == 0;
      CHECK(zero, "counts not cleared");
   }
   if (g_exp.segmap_in)
      CHECK(!memcmp(t + 0x8000, g_exp.segmap_in, g_exp.seg_bytes), "segment map in");
   for (int k = 0; k < 3; ++k) {
      if (g_exp.ref_tag[k] < 0)
         continue;
      CHECK(r->picture_bo[k + 1] && Rd32(Mem(r->picture_bo[k + 1], d.Vp9.Frames[k + 1].LumaPhys)) == Tag(g_exp.ref_tag[k]) &&
               Rd32(Mem(r->picture_bo[k + 1], d.Vp9.Frames[k + 1].ChromaPhys)) == Tag(g_exp.ref_tag[k]),
            "reference %d is not picture %d", k, g_exp.ref_tag[k]);
   }
   if (x->Intra)
      CHECK(!r->picture_bo[1] && !r->picture_bo[2] && !r->picture_bo[3], "an intra frame names references");
   /* the engine's work: the picture, the counts, the segment map */
   Wr32(Mem(r->picture_bo[0], d.Vp9.Frames[0].LumaPhys), Tag(g_exp.cur_tag));
   Wr32(Mem(r->picture_bo[0], d.Vp9.Frames[0].ChromaPhys), Tag(g_exp.cur_tag));
   if (x->Counts) {
      RandomCounts(&g_exp.counts);
      TestWriteCounts(t + 0x4B00, &g_exp.counts);
   }
   g_exp.wrote_map = 0;
   if (x->SegEnabled && x->SegUpdateMap) {
      for (size_t k = 0; k < g_exp.seg_bytes; ++k) g_exp.segmap_out[k] = (uint8_t)Rnd();
      memcpy(t + 0x8000, g_exp.segmap_out, g_exp.seg_bytes);
      g_exp.wrote_map = 1;
   }
   r->irq_status = g_exp.fail_engine ? SUNXI_VE_HEVC_STAT_ERROR : SUNXI_VE_HEVC_STAT_SUCCESS;
   return 0;
}

int32_t pvr_native_os_escape(uint32_t op, void *data, uint32_t size)
{
   switch (op) {
   case SunxiGpuEscAccelQuery: {
      SUNXI_GPU_ESC_ACCEL_QUERY *q = data;
      memset(q, 0, sizeof(*q));
      q->abi = 1;
      q->ve_bound = 1;
      q->ve_codecs = 0x7F;
      q->ve_flags = g_mode.iommu ? SUNXI_GPU_ACCEL_VE_FLAG_IOMMU : 0;
      return 0;
   }
   case SunxiGpuEscBoCreate: {
      SUNXI_GPU_ESC_BO_CREATE *c = data;
      c->bo_handle = NewBo(c->size_bytes, c->flags);
      return c->bo_handle ? 0 : (int32_t)0xC000009Au;
   }
   case SunxiGpuEscBoCpuMap: {
      SUNXI_GPU_ESC_BO_CPU_MAP *m = data;
      m->user_va = (uint64_t)(uintptr_t)pvr_native_os_bo_map(m->bo_handle);
      return m->user_va ? 0 : (int32_t)0xC0000008u;
   }
   case SunxiGpuEscBoCpuUnmap:
   case SunxiGpuEscBoSync:
      return 0;
   case SunxiGpuEscBoDestroy:
      FreeBo(((SUNXI_GPU_ESC_BO_DESTROY *)data)->bo_handle);
      return 0;
   case SunxiGpuEscAccelVeVp9:
      return EscVeVp9(data, size);
   default:
      return (int32_t)0xC00000BBu;
   }
}

/* ---- the host: IVF, superframes, uncompressed header ---- */

typedef struct {
   const uint8_t *d;
   size_t n, pos;
} BR;

static unsigned Bits(BR *b, unsigned k)
{
   unsigned v = 0;
   while (k--) {
      unsigned bit = b->pos < b->n * 8 ? (b->d[b->pos >> 3] >> (7u - (b->pos & 7u))) & 1u : 0u;
      b->pos++;
      v = (v << 1) | bit;
   }
   return v;
}

static int SBits(BR *b, unsigned k)
{
   const int v = (int)Bits(b, k);
   return Bits(b, 1) ? -v : v;
}

#define NSURF 12

typedef struct {
   /* state the specification keeps across frames */
   unsigned ref_w[8], ref_h[8];
   int ref_surf[8], ref_tag[8];
   int seg_enabled, seg_abs;
   int seg_data[8][4];
   unsigned seg_mask[8];
   uint8_t tree_probs[7], pred_probs[3];
   int lf_delta_enabled;
   int ref_deltas[4], mode_deltas[2];
   unsigned last_w, last_h;
   int last_show, last_intra_only, last_key;
   /* the test's own probability side */
   sunxi_vp9_frame_context ctx[4];
   uint8_t segmap[65536];
   size_t seg_bytes;
   /* decoder, surfaces */
   unsigned width, height;
   sunxi_dxva_vp9 *dec;
   TEX tex;
   sunxi_dxva_surface surf[NSURF];
   int pictures;
   unsigned perm;
   int strideMode;
   const MODE *mode;
   DXVA_PicParams_VP9 last_inter_pp;
   uint8_t *last_inter_frame;
   size_t last_inter_bytes;
} APP;

static void PastIndependence(APP *a)
{
   memset(a->seg_data, 0, sizeof(a->seg_data));
   memset(a->seg_mask, 0, sizeof(a->seg_mask));
   a->seg_abs = 0;
   a->lf_delta_enabled = 1;
   a->ref_deltas[0] = 1; a->ref_deltas[1] = 0; a->ref_deltas[2] = -1; a->ref_deltas[3] = -1;
   a->mode_deltas[0] = a->mode_deltas[1] = 0;
}

/* The uncompressed header (VP9 specification 6.2) into DXVA_PicParams_VP9; refresh flags out. 0, 1 show-existing, -1. */
static int ParseHeader(APP *a, const uint8_t *f, size_t n, DXVA_PicParams_VP9 *pp, unsigned *refresh)
{
   BR b = { f, n, 0 };
   memset(pp, 0, sizeof(*pp));
   if (Bits(&b, 2) != 2)
      return -1;
   const unsigned profile = Bits(&b, 1) | (Bits(&b, 1) << 1);
   if (profile != 0)
      return -1;
   if (Bits(&b, 1))
      return 1;   /* show_existing_frame */
   pp->profile = 0;
   pp->frame_type = Bits(&b, 1);
   pp->show_frame = Bits(&b, 1);
   pp->error_resilient_mode = Bits(&b, 1);
   pp->subsampling_x = pp->subsampling_y = 1;
   const int key = pp->frame_type == 0;
   *refresh = 0;
   if (key) {
      if (Bits(&b, 24) != 0x498342) return -1;
      if (Bits(&b, 3) != 7) Bits(&b, 1);   /* color space, range */
      pp->width = Bits(&b, 16) + 1; pp->height = Bits(&b, 16) + 1;
      if (Bits(&b, 1)) Bits(&b, 32);
      *refresh = 0xFF;
   } else {
      pp->intra_only = pp->show_frame ? 0 : Bits(&b, 1);
      pp->reset_frame_context = pp->error_resilient_mode ? 0 : Bits(&b, 2);
      if (pp->intra_only) {
         if (Bits(&b, 24) != 0x498342) return -1;
         *refresh = Bits(&b, 8);
         pp->width = Bits(&b, 16) + 1; pp->height = Bits(&b, 16) + 1;
         if (Bits(&b, 1)) Bits(&b, 32);
      } else {
         *refresh = Bits(&b, 8);
         unsigned idx[3];
         for (int i = 0; i < 3; ++i) {
            idx[i] = Bits(&b, 3);
            pp->ref_frame_sign_bias[1 + i] = (CHAR)Bits(&b, 1);
            pp->frame_refs[i].bPicEntry = (UCHAR)(a->ref_surf[idx[i]] < 0 ? 0xFF : a->ref_surf[idx[i]]);
         }
         int found = 0;
         for (int i = 0; i < 3 && !found; ++i) {
            if (Bits(&b, 1)) {
               pp->width = a->ref_w[idx[i]]; pp->height = a->ref_h[idx[i]];
               found = 1;
            }
         }
         if (!found) { pp->width = Bits(&b, 16) + 1; pp->height = Bits(&b, 16) + 1; }
         if (Bits(&b, 1)) Bits(&b, 32);
         pp->allow_high_precision_mv = Bits(&b, 1);
         /* As Windows' VP9 decoder MFT sends it (A7Z 2026-12-14, vp9-main frame 23: literal 1 arrived
          * as 0): libvpx's INTERP_FILTER enum, not the raw literal. */
         static const uint8_t literal_to_filter[4] = { 1 /* smooth */, 0 /* regular */, 2, 3 };
         pp->interp_filter = Bits(&b, 1) ? 4 : literal_to_filter[Bits(&b, 2)];
      }
   }
   if (!pp->error_resilient_mode) {
      pp->refresh_frame_context = Bits(&b, 1);
      pp->frame_parallel_decoding_mode = Bits(&b, 1);
   } else {
      pp->frame_parallel_decoding_mode = 1;
   }
   pp->frame_context_idx = Bits(&b, 2);
   if (key || pp->intra_only || pp->error_resilient_mode)
      PastIndependence(a);
   /* loop filter */
   pp->filter_level = (CHAR)Bits(&b, 6);
   pp->sharpness_level = (CHAR)Bits(&b, 3);
   a->lf_delta_enabled = Bits(&b, 1);
   if (a->lf_delta_enabled) {
      pp->mode_ref_delta_update = Bits(&b, 1);
      if (pp->mode_ref_delta_update) {
         for (int i = 0; i < 4; ++i) if (Bits(&b, 1)) a->ref_deltas[i] = SBits(&b, 6);
         for (int i = 0; i < 2; ++i) if (Bits(&b, 1)) a->mode_deltas[i] = SBits(&b, 6);
      }
   }
   pp->mode_ref_delta_enabled = a->lf_delta_enabled;
   for (int i = 0; i < 4; ++i) pp->ref_deltas[i] = (CHAR)a->ref_deltas[i];
   for (int i = 0; i < 2; ++i) pp->mode_deltas[i] = (CHAR)a->mode_deltas[i];
   /* quantisation */
   pp->base_qindex = (SHORT)Bits(&b, 8);
   pp->y_dc_delta_q = (CHAR)(Bits(&b, 1) ? SBits(&b, 4) : 0);
   pp->uv_dc_delta_q = (CHAR)(Bits(&b, 1) ? SBits(&b, 4) : 0);
   pp->uv_ac_delta_q = (CHAR)(Bits(&b, 1) ? SBits(&b, 4) : 0);
   /* segmentation */
   DXVA_segmentation_VP9 *s = &pp->stVP9Segments;
   a->seg_enabled = Bits(&b, 1);
   memset(s->tree_probs, 255, 7);
   memset(s->pred_probs, 255, 3);
   if (a->seg_enabled) {
      s->update_map = Bits(&b, 1);
      if (s->update_map) {
         for (int i = 0; i < 7; ++i) s->tree_probs[i] = (UCHAR)(Bits(&b, 1) ? Bits(&b, 8) : 255);
         s->temporal_update = Bits(&b, 1);
         if (s->temporal_update)
            for (int i = 0; i < 3; ++i) s->pred_probs[i] = (UCHAR)(Bits(&b, 1) ? Bits(&b, 8) : 255);
      }
      if (Bits(&b, 1)) {   /* update_data */
         a->seg_abs = Bits(&b, 1);
         static const unsigned kBits[4] = { 8, 6, 2, 0 };
         memset(a->seg_data, 0, sizeof(a->seg_data));
         memset(a->seg_mask, 0, sizeof(a->seg_mask));
         for (int g = 0; g < 8; ++g)
            for (int j = 0; j < 4; ++j)
               if (Bits(&b, 1)) {
                  a->seg_mask[g] |= 1u << j;
                  int v = (int)Bits(&b, kBits[j]);
                  if (j < 2 && Bits(&b, 1)) v = -v;
                  a->seg_data[g][j] = v;
               }
      }
   }
   s->enabled = a->seg_enabled;
   s->abs_delta = a->seg_abs;
   for (int g = 0; g < 8; ++g) {
      s->feature_mask[g] = (UCHAR)a->seg_mask[g];
      for (int j = 0; j < 4; ++j) s->feature_data[g][j] = (SHORT)a->seg_data[g][j];
   }
   /* tiles */
   uint32_t lo, hi;
   SunxiVeHwVp9TileColsRange(pp->width, &lo, &hi);
   unsigned cols = lo;
   while (cols < hi && Bits(&b, 1)) cols++;
   unsigned rows = Bits(&b, 1);
   if (rows) rows += Bits(&b, 1);
   pp->log2_tile_cols = (UCHAR)cols;
   pp->log2_tile_rows = (UCHAR)rows;
   pp->first_partition_size = (USHORT)Bits(&b, 16);
   pp->uncompressed_header_size_byte_aligned = (USHORT)((b.pos + 7) / 8);
   /* the reference map for DXVA */
   for (int i = 0; i < 8; ++i) {
      pp->ref_frame_map[i].bPicEntry = (UCHAR)(a->ref_surf[i] < 0 ? 0xFF : a->ref_surf[i]);
      pp->ref_frame_coded_width[i] = a->ref_w[i];
      pp->ref_frame_coded_height[i] = a->ref_h[i];
   }
   const int intra = key || pp->intra_only;
   pp->use_prev_in_find_mv_refs = !pp->error_resilient_mode && pp->width == a->last_w && pp->height == a->last_h &&
                                  !a->last_intra_only && a->last_show && !intra &&
                                 !a->last_key;   /* libvpx 1.15.2 vp9_decodeframe.c: last_frame_type != KEY_FRAME */
   return b.pos > n * 8 ? -1 : 0;
}

static int ClampI(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* What the engine must be given, computed here. */
static void Expected(const DXVA_PicParams_VP9 *pp, SUNXI_VE_VP9_PARAMS *v, uint8_t txMode, uint8_t refMode)
{
   memset(v, 0, sizeof(*v));
   const DXVA_segmentation_VP9 *s = &pp->stVP9Segments;
   const int intra = pp->frame_type == 0 || pp->intra_only;
   v->Width = (uint16_t)pp->width; v->Height = (uint16_t)pp->height; v->Intra = (uint8_t)intra;
   for (int i = 0; i < 3; ++i) v->SignBias[i] = pp->ref_frame_sign_bias[1 + i] != 0;
   v->AllowHighPrecisionMv = pp->allow_high_precision_mv;
   v->InterpFilter = pp->interp_filter;   /* already libvpx's enum, 4 switchable */
   v->LoopFilter = pp->filter_level != 0;
   v->Sharpness = (uint8_t)pp->sharpness_level;
   v->Lossless = pp->base_qindex == 0 && !pp->y_dc_delta_q && !pp->uv_dc_delta_q && !pp->uv_ac_delta_q;
   v->SegEnabled = s->enabled; v->SegUpdateMap = s->enabled && s->update_map; v->SegTemporalUpdate = s->enabled && s->temporal_update;
   v->TxMode = txMode; v->ReferenceMode = intra ? 0 : refMode;
   v->UsePrevFrameMvs = pp->use_prev_in_find_mv_refs;
   v->Counts = !pp->error_resilient_mode && !pp->frame_parallel_decoding_mode;
   v->Log2TileCols = pp->log2_tile_cols; v->Log2TileRows = pp->log2_tile_rows;
   for (int g = 0; g < 8; ++g) {
      const unsigned m = s->enabled ? s->feature_mask[g] : 0;
      const int q = (m & 1) ? ClampI(s->abs_delta ? s->feature_data[g][0] : pp->base_qindex + s->feature_data[g][0], 0, 255)
                            : pp->base_qindex;
      v->Dequant[0][g][0] = (uint16_t)sunxi_vp9_dc_quant(q, pp->y_dc_delta_q);
      v->Dequant[0][g][1] = (uint16_t)sunxi_vp9_ac_quant(q, 0);
      v->Dequant[1][g][0] = (uint16_t)sunxi_vp9_dc_quant(q, pp->uv_dc_delta_q);
      v->Dequant[1][g][1] = (uint16_t)sunxi_vp9_ac_quant(q, pp->uv_ac_delta_q);
      const int base = pp->filter_level;
      const int shift = base >> 5;
      const int l = (m & 2) ? ClampI(s->abs_delta ? s->feature_data[g][1] : base + s->feature_data[g][1], 0, 63) : base;
      for (int r = 0; r < 4; ++r)
         for (int md = 0; md < 2; ++md) {
            int lv = l;
            if (pp->mode_ref_delta_enabled)
               lv = l + pp->ref_deltas[r] * (1 << shift) + (r ? pp->mode_deltas[md] * (1 << shift) : 0);
            v->LoopFilterLevel[g][r][md] = (uint8_t)ClampI(lv, 0, 63);
         }
      if (m & 4) v->SegRefEnabled |= (uint8_t)(1 << g);
      if (m & 8) v->SegSkipEnabled |= (uint8_t)(1 << g);
      v->SegRefData[g] = (uint8_t)ClampI(s->feature_data[g][2], 0, 3);
   }
   if (!intra)
      for (int i = 0; i < 3; ++i)
         for (int j = 0; j < 8; ++j)
            if (pp->ref_frame_map[j].bPicEntry == pp->frame_refs[i].bPicEntry) {
               v->RefWidth[i] = (uint16_t)pp->ref_frame_coded_width[j];
               v->RefHeight[i] = (uint16_t)pp->ref_frame_coded_height[j];
               break;
            }
}

static void TestTiles(uint8_t *t, unsigned *bytes, unsigned w, unsigned h, unsigned lc, unsigned lr)
{
   const unsigned mc = (w + 7) / 8, mr = (h + 7) / 8, n = (1u << lc) << lr;
   memset(t, 0, 16 * n);
   *bytes = 16 * n;
   for (unsigned i = 1; i < n; ++i) {
      const unsigned r = i >> lc, c = i & ((1u << lc) - 1);
      const unsigned sbc = (mc + 7) >> 3, sbr = (mr + 7) >> 3;
      unsigned c0 = ((c * sbc) >> lc) << 3, c1 = (((c + 1) * sbc) >> lc) << 3;
      unsigned r0 = ((r * sbr) >> lr) << 3, r1 = (((r + 1) * sbr) >> lr) << 3;
      c0 = c0 < mc ? c0 : mc; c1 = c1 < mc ? c1 : mc; r0 = r0 < mr ? r0 : mr; r1 = r1 < mr ? r1 : mr;
      W32(t, 16 * (i - 1) + 8, (c0 >> 3) | (r0 >> 3) << 16 | ((c0 == c1 || r0 == r1) ? 1u << 31 : 0));
      W32(t, 16 * (i - 1) + 12, ((c1 - (c1 > 0)) >> 3) | ((r1 - (r1 > 0)) >> 3) << 16);
   }
}

/* One frame through the back end, the test's own expectations and context bookkeeping alongside. */
static void DecodeOne(APP *a, const uint8_t *f, size_t n, DXVA_PicParams_VP9 *pp, unsigned refresh, int fuzz)
{
   const int key = pp->frame_type == 0, intra = key || pp->intra_only;
   /* surface: one no reference slot holds */
   unsigned cur = 0;
   for (unsigned t = 0; t < NSURF; ++t) {
      cur = (a->perm + t * 5u) % NSURF;
      int used = 0;
      for (int i = 0; i < 8; ++i) used |= a->ref_surf[i] == (int)cur;
      if (!used) break;
   }
   a->perm += 7;
   pp->CurrPic.bPicEntry = (UCHAR)cur;

   /* the test's contexts */
   unsigned idx = pp->frame_context_idx;
   if (intra || pp->error_resilient_mode) {
      sunxi_vp9_frame_context def;
      sunxi_vp9_default_context(&def);
      if (key || pp->error_resilient_mode || pp->reset_frame_context == 3)
         for (int i = 0; i < 4; ++i) a->ctx[i] = def;
      else if (pp->reset_frame_context == 2)
         a->ctx[idx] = def;
      idx = 0;
      memset(a->segmap, 0, sizeof(a->segmap));
   }
   sunxi_vp9_frame_context fc = a->ctx[idx];
   const int lossless = pp->base_qindex == 0 && !pp->y_dc_delta_q && !pp->uv_dc_delta_q && !pp->uv_ac_delta_q;
   const sunxi_vp9_header_info info = { intra, lossless, pp->interp_filter == 4, pp->allow_high_precision_mv,
                                        pp->ref_frame_sign_bias[2] != pp->ref_frame_sign_bias[1] ||
                                           pp->ref_frame_sign_bias[3] != pp->ref_frame_sign_bias[1] };
   uint8_t tx = 0, rm = 0;
   const int hrc = sunxi_vp9_read_compressed_header(&fc, &info, f + pp->uncompressed_header_size_byte_aligned,
                                                    pp->first_partition_size, &tx, &rm);
   CHECK(hrc == 0, "picture %d: the test's compressed header read failed", a->pictures);

   memset(&g_exp, 0, sizeof(g_exp));
   g_exp.active = 1;
   Expected(pp, &g_exp.v, tx, rm);
   TestTiles(g_exp.tiles, &g_exp.tile_bytes, pp->width, pp->height, pp->log2_tile_cols, pp->log2_tile_rows);
   TestPack(g_exp.probs, &fc, &pp->stVP9Segments);
   g_exp.frame = f; g_exp.bytes = n;
   g_exp.hdr = pp->uncompressed_header_size_byte_aligned + pp->first_partition_size;
   g_exp.cur_tag = a->pictures;
   g_exp.seg_bytes = ((pp->width + 63) / 64) * ((pp->height + 63) / 64) * 32;
   g_exp.segmap_in = pp->stVP9Segments.enabled ? a->segmap : NULL;
   for (int i = 0; i < 3; ++i) {
      g_exp.ref_tag[i] = -1;
      if (!intra)
         for (int j = 0; j < 8; ++j)
            if (a->ref_surf[j] == (int)pp->frame_refs[i].bPicEntry) { g_exp.ref_tag[i] = a->ref_tag[j]; break; }
   }
   DXVA_Slice_VPx_Short sl = { 0, (UINT)n, 0 };
   const int rc = sunxi_dxva_vp9_decode(a->dec, a->surf, NSURF, pp, &sl, 1, f, n);
   CHECK(rc == SUNXI_DXVA_OK && g_exp.submitted == 1, "picture %d: decode %d, %d submissions", a->pictures, rc, g_exp.submitted);
   if (rc == 0) {
      const uint64_t slice = (uint64_t)a->tex.stride * (a->tex.res.height0 * 2u / (3u * NSURF)) * 3u / 2u;
      CHECK(Rd32(g_bo[a->tex.handle].mem + slice * cur) == Tag(a->pictures), "picture %d not in its surface", a->pictures);
   }
   /* the test's side of the frame's end */
   if (g_exp.v.Counts) {
      const sunxi_vp9_frame_context pre = a->ctx[idx];
      sunxi_vp9_adapt_coef_probs(&fc, &pre, &g_exp.counts, intra, a->last_key);
      if (!intra) {
         sunxi_vp9_adapt_mode_probs(&fc, &pre, &g_exp.counts, g_exp.v.InterpFilter == 4, tx == 4);
         sunxi_vp9_adapt_mv_probs(&fc, &pre, &g_exp.counts, pp->allow_high_precision_mv);
      }
   }
   if (g_exp.wrote_map)
      memcpy(a->segmap, g_exp.segmap_out, g_exp.seg_bytes);
   if (pp->refresh_frame_context && !pp->error_resilient_mode)
      a->ctx[idx] = fc;
   a->last_key = key;
   g_exp.active = 0;
   for (int i = 0; i < 8; ++i)
      if (refresh & (1u << i)) {
         a->ref_surf[i] = (int)cur; a->ref_tag[i] = a->pictures; a->ref_w[i] = pp->width; a->ref_h[i] = pp->height;
      }
   a->last_w = pp->width; a->last_h = pp->height; a->last_show = pp->show_frame; a->last_intra_only = pp->intra_only;
   if (!intra) {
      a->last_inter_pp = *pp;
      free(a->last_inter_frame);
      a->last_inter_frame = malloc(n);
      memcpy(a->last_inter_frame, f, n);
      a->last_inter_bytes = n;
   }
   a->pictures++;
   g_pictures_done++;
   (void)fuzz;
}

static uint8_t *Load(const char *path, size_t *n)
{
   FILE *f = fopen(path, "rb");
   if (!f) return NULL;
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint8_t *d = malloc((size_t)sz + 8);
   if (fread(d, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(d); return NULL; }
   fclose(f);
   *n = (size_t)sz;
   return d;
}

/* Frames of an IVF packet: a superframe's index split (Annex B), else the packet. */
static unsigned SplitSuperframe(const uint8_t *p, size_t n, size_t *off, size_t *len)
{
   const uint8_t m = p[n - 1];
   if ((m & 0xE0) == 0xC0) {
      const unsigned frames = (m & 7u) + 1u, mag = ((m >> 3) & 3u) + 1u, idx = 2u + mag * frames;
      if (n >= idx && p[n - idx] == m) {
         size_t at = 0;
         const uint8_t *q = p + n - idx + 1;
         for (unsigned i = 0; i < frames; ++i) {
            size_t sz = 0;
            for (unsigned b = 0; b < mag; ++b) sz |= (size_t)q[i * mag + b] << (8 * b);
            off[i] = at; len[i] = sz; at += sz;
         }
         return frames;
      }
   }
   off[0] = 0; len[0] = n;
   return 1;
}

static void RunStream(const char *path, const MODE *mode, int strideMode)
{
   size_t n = 0;
   uint8_t *d = Load(path, &n);
   CHECK(d && n > 32 && !memcmp(d, "DKIF", 4), "%s: not an IVF file", path);
   if (!d) return;
   g_mode = *mode;
   g_pictures_done = 0;
   const unsigned before = g_fail;
   APP *a = calloc(1, sizeof(*a));
   a->mode = mode;
   a->strideMode = strideMode;
   for (int i = 0; i < 8; ++i) a->ref_surf[i] = a->ref_tag[i] = -1;
   a->width = d[12] | d[13] << 8;
   a->height = d[14] | d[15] << 8;
   const unsigned rows = (a->height + 63) & ~63u;
   a->tex.stride = strideMode ? ((a->width + 15) & ~15u) + 8u : (a->width + 63) & ~63u;
   a->tex.res.width0 = a->width;
   a->tex.res.height0 = rows * 3 / 2 * NSURF;
   a->tex.handle = NewBo((uint64_t)a->tex.stride * a->tex.res.height0,
                         mode->refuse_textures || mode->iommu ? 0 : SUNXI_GPU_BO_FLAG_CONTIGUOUS);
   for (unsigned i = 0; i < NSURF; ++i) { a->surf[i].resource = &a->tex.res; a->surf[i].slice = i; }
   int rc = sunxi_dxva_vp9_create(a->width, a->height, &a->dec);
   CHECK(rc == SUNXI_DXVA_OK, "create %d", rc);
   size_t at = 32;
   int frames = 0, hidden = 0, shown = 0;
   while (a->dec && at + 12 <= n) {
      const size_t sz = d[at] | d[at + 1] << 8 | (size_t)d[at + 2] << 16 | (size_t)d[at + 3] << 24;
      at += 12;
      if (at + sz > n) break;
      size_t off[8], len[8];
      const unsigned k = SplitSuperframe(d + at, sz, off, len);
      for (unsigned i = 0; i < k; ++i) {
         DXVA_PicParams_VP9 pp;
         unsigned refresh = 0;
         const int hr = ParseHeader(a, d + at + off[i], len[i], &pp, &refresh);
         CHECK(hr >= 0, "%s: header of frame %d", path, frames);
         if (hr != 0) continue;
         DecodeOne(a, d + at + off[i], len[i], &pp, refresh, 0);
         frames++;
         if (pp.show_frame) shown++; else hidden++;
      }
      at += sz;
   }
   /* a synthetic scaled reference: the last inter frame again, its LAST reference said to be half the size */
   if (a->dec && a->last_inter_frame) {
      DXVA_PicParams_VP9 pp = a->last_inter_pp;
      for (int j = 0; j < 8; ++j)
         if (pp.ref_frame_map[j].bPicEntry == pp.frame_refs[0].bPicEntry) {
            pp.ref_frame_coded_width[j] = (pp.width + 1) / 2;
            pp.ref_frame_coded_height[j] = (pp.height + 1) / 2;
         }
      for (int i = 0; i < 8; ++i) {   /* the test's own map of that slot follows */
         pp.ref_frame_map[i].bPicEntry = (UCHAR)(a->ref_surf[i] < 0 ? 0xFF : a->ref_surf[i]);
      }
      /* the references of the stored frame may have left the map: only if all three are still there */
      int ok = 1;
      for (int r = 0; r < 3; ++r) {
         int found = 0;
         for (int i = 0; i < 8; ++i) found |= a->ref_surf[i] == (int)pp.frame_refs[r].bPicEntry;
         ok &= found;
      }
      if (ok) {
         for (int i = 0; i < 8; ++i) { pp.ref_frame_coded_width[i] = a->ref_w[i]; pp.ref_frame_coded_height[i] = a->ref_h[i]; }
         for (int i = 0; i < 8; ++i)
            if (a->ref_surf[i] == (int)pp.frame_refs[0].bPicEntry) {
               pp.ref_frame_coded_width[i] = (pp.width + 1) / 2;
               pp.ref_frame_coded_height[i] = (pp.height + 1) / 2;
            }
         pp.use_prev_in_find_mv_refs = 0;
         DecodeOne(a, a->last_inter_frame, a->last_inter_bytes, &pp, 0, 0);
      }
   }
   /* fuzz: flipped parameters and header bytes on a fresh decoder; only the sanitizers and the checks judge */
   if (a->dec && a->last_inter_frame) {
      sunxi_dxva_vp9 *fz = NULL;
      if (sunxi_dxva_vp9_create(a->width, a->height, &fz) == SUNXI_DXVA_OK) {
         g_quiet = 1;
         for (int round = 0; round < 60; ++round) {
            DXVA_PicParams_VP9 pp = a->last_inter_pp;
            if (round % 5 == 0) pp.frame_type = 0;
            uint8_t *f = malloc(a->last_inter_bytes);
            memcpy(f, a->last_inter_frame, a->last_inter_bytes);
            ((uint8_t *)&pp)[Rnd() % sizeof(pp)] ^= (uint8_t)(1u << (Rnd() % 8));
            for (int b = 0; b < 4; ++b) f[Rnd() % (pp.uncompressed_header_size_byte_aligned + pp.first_partition_size + 1u) % a->last_inter_bytes] ^= 0x22;
            DXVA_Slice_VPx_Short sl = { 0, (UINT)a->last_inter_bytes, 0 };
            (void)sunxi_dxva_vp9_decode(fz, a->surf, NSURF, &pp, &sl, 1, f, a->last_inter_bytes);
            free(f);
         }
         g_quiet = 0;
         sunxi_dxva_vp9_destroy(fz);
      }
   }
   sunxi_dxva_vp9_destroy(a->dec);
   FreeBo(a->tex.handle);
   for (uint32_t h = 1; h < MAX_BOS; ++h)
      CHECK(!g_bo[h].used, "BO %u leaked", h);
   const char *slash = strrchr(path, '/');
   printf("%-20s %-42s %3d frames (%d hidden), %s\n", slash ? slash + 1 : path,
          mode->window_full_after ? "IOVA window full" : mode->iommu ? "IOMMU"
          : mode->refuse_textures ? "copy mode (refused textures)" : strideMode ? "copy mode (stride not a multiple of 16)" : "in place",
          frames, hidden, g_fail == before ? "ok" : "FAILED");
   (void)shown;
   free(a->last_inter_frame);
   free(a);
   free(d);
}

static void ArgumentChecks(void)
{
   sunxi_dxva_vp9 *dec = NULL;
   CHECK(sunxi_dxva_vp9_create(8193, 64, &dec) == SUNXI_DXVA_UNSUPPORTED, "too wide");
   CHECK(sunxi_dxva_vp9_available(), "VP9 reported");
   CHECK(sunxi_dxva_vp9_create(352, 288, &dec) == SUNXI_DXVA_OK, "create");
   TEX tex;
   memset(&tex, 0, sizeof(tex));
   tex.stride = 384;
   tex.res.width0 = 352;
   tex.res.height0 = 320 * 3 / 2 * 2;
   tex.handle = NewBo(384u * tex.res.height0, SUNXI_GPU_BO_FLAG_CONTIGUOUS);
   sunxi_dxva_surface s[2] = { { &tex.res, 0 }, { &tex.res, 1 } };
   DXVA_PicParams_VP9 pp;
   memset(&pp, 0, sizeof(pp));
   pp.width = 352; pp.height = 288; pp.subsampling_x = pp.subsampling_y = 1;
   pp.uncompressed_header_size_byte_aligned = 10; pp.first_partition_size = 10;
   uint8_t bits[64] = { 0 };
   DXVA_Slice_VPx_Short sl = { 0, 64, 0 };
   pp.profile = 1;
   CHECK(sunxi_dxva_vp9_decode(dec, s, 2, &pp, &sl, 1, bits, 64) == SUNXI_DXVA_UNSUPPORTED, "profile 1");
   pp.profile = 0; pp.BitDepthMinus8Luma = 2;
   CHECK(sunxi_dxva_vp9_decode(dec, s, 2, &pp, &sl, 1, bits, 64) == SUNXI_DXVA_UNSUPPORTED, "10-bit");
   pp.BitDepthMinus8Luma = 0;
   pp.frame_type = 1;
   CHECK(sunxi_dxva_vp9_decode(dec, s, 2, &pp, &sl, 1, bits, 64) == SUNXI_DXVA_ERR, "inter frame without references");
   pp.frame_type = 0;
   pp.first_partition_size = 60;
   CHECK(sunxi_dxva_vp9_decode(dec, s, 2, &pp, &sl, 1, bits, 64) == SUNXI_DXVA_ERR, "headers past the frame");
   pp.first_partition_size = 10;
   bits[10] = 0x80;   /* the compressed header's marker bit */
   CHECK(sunxi_dxva_vp9_decode(dec, s, 2, &pp, &sl, 1, bits, 64) == SUNXI_DXVA_ERR, "marker bit set");
   pp.width = 704;
   CHECK(sunxi_dxva_vp9_decode(dec, s, 2, &pp, &sl, 1, bits, 64) == SUNXI_DXVA_ERR, "larger than the decoder");
   sunxi_dxva_vp9_destroy(dec);
   FreeBo(tex.handle);
}

int main(int argc, char **argv)
{
   g_verbose = getenv("SUNXI_TEST_VERBOSE") != NULL;
   ArgumentChecks();
   for (int i = 1; i < argc; ++i) {
      const MODE inPlace = { 0, 0, 0 }, copy = { 0, 1, 0 }, iommu = { 1, 0, 0 }, full = { 1, 0, 3 };
      RunStream(argv[i], &inPlace, 0);
      RunStream(argv[i], &copy, 0);
      RunStream(argv[i], &inPlace, 1);
      RunStream(argv[i], &iommu, 0);
      RunStream(argv[i], &full, 0);
   }
   printf("%u checks, %u failures\n", g_checks, g_fail);
   return g_fail ? 1 : 0;
}
