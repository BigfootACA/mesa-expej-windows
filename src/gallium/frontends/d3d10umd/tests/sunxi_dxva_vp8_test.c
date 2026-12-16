/* SPDX-License-Identifier: MIT */
/*
 * Host test of sunxi_dxva_vp8.c (Linux). From src/gallium/frontends/d3d10umd:
 *
 *   W=../../../../../..; VE=$W/drivers/multimedia/sunxi_cedar_ve; S=$W/out/dxva-test-streams
 *   cc -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
 *      -Wall -Wextra -Itests/dxva_host -I. -I../../.. -I$VE \
 *      -o sunxi_dxva_vp8_test tests/sunxi_dxva_vp8_test.c sunxi_dxva_vp8.c $VE/ve_hw.c $VE/ve_hw_vp8.c
 *   ./sunxi_dxva_vp8_test $S/vp8-main.ivf ...
 *
 * The back end parses nothing beyond the frame tag: it maps
 * DXVA_PicParams_VP8 onto the engine's descriptor and probability table
 * and hands the frame over. So the test takes real frames (IVF from libvpx,
 * for the frame tags, sizes and partition sizes) and gives each one
 * picture parameters with seeded random probabilities and header values,
 * last / golden / altref on permuted surfaces. The fake kernel runs the real
 * SunxiVeHwVp8CheckFrame / _FrameFits and checks: every descriptor field
 * against the parameters, the loop filter history (kept by the test on its
 * own), the frame bytes, the probability table (the frame's probabilities
 * at their offsets, spot values of the constant part), and by tags that the
 * last / golden / altref frames are the pictures they should be. Five
 * memory modes as for the other codecs, a frame tag that disagrees with the
 * parameters, and a fixed-seed fuzz.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_dxva_vp8.h"
#include "ve_hw.h"
#include "imagination/vulkan/winsys/wddm/gpu/sunxi_gpu_uapi.h"
#include "util/sunxi_trace.h"
#include "pipe/p_state.h"

static unsigned g_fail, g_checks;
static int g_verbose, g_quiet;

#define CHECK(c, ...) do { if (g_quiet) break; g_checks++; if (!(c)) { g_fail++; if (g_fail < 40) { \
   printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

void sunxi_trace_write(const char *msg) { if (g_verbose) fputs(msg, stderr); }
void sunxi_trace_printf(const char *format, ...)
{
   char buf[512];
   va_list ap;
   va_start(ap, format);
   vsnprintf(buf, sizeof(buf), format, ap);
   va_end(ap);
   sunxi_trace_write(buf);
}

/* ---- fake sunxi_gpu ---- */

#define MAX_BOS 1024
typedef struct { int used; uint8_t *mem; uint64_t bytes, addr; int scattered; } FBO;
static FBO g_bo[MAX_BOS];
static uint64_t g_next_addr = 0x40000000ull;
typedef struct { int iommu, refuse_textures, window_full_after; } MODE;
static MODE g_mode;
static unsigned g_frames_done;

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

typedef struct { struct pipe_resource res; uint32_t handle; unsigned stride; } TEX;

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
static uint32_t Tag(int n) { return 0x56380000u ^ (uint32_t)(n & 0xFFFF); }

typedef struct {
   const DXVA_PicParams_VP8 *pp;
   int key;
   int last_tag, gold_tag, alt_tag;   /* -1: the current frame */
   int cur_tag;
   int lf_simple, lf_p, lf_sharp;     /* loop filter history the engine must get */
   const uint8_t *frame;
   size_t frame_bytes;
   int submitted;
} EXPECT;
static EXPECT g_exp;

static int Resolve(uint32_t h, uint64_t off, uint64_t *addr, uint64_t *avail, int *refused)
{
   if (!h || h >= MAX_BOS || !g_bo[h].used)
      return -1;
   const FBO *b = &g_bo[h];
   if (b->scattered && (!g_mode.iommu || (g_mode.window_full_after && g_frames_done >= (unsigned)g_mode.window_full_after))) {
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

static int32_t EscVeVp8(SUNXI_GPU_ESC_ACCEL_VE_VP8 *r, uint32_t size)
{
   if (size < sizeof(*r) + sizeof(SUNXI_VE_VP8_DESC) || r->desc_abi != SUNXI_VE_VP8_DESC_ABI ||
       r->desc_bytes != sizeof(SUNXI_VE_VP8_DESC))
      return (int32_t)0xC0000059u;
   SUNXI_VE_VP8_DESC d;
   memcpy(&d, r + 1, sizeof(d));
   SUNXI_VE_VP8_EXTENTS e;
   memset(&e, 0, sizeof(e));
   r->check = r->fits = r->irq_status = r->decoded_mbs = 0;
   int refused = 0, bad = 0;
   bad |= Resolve(r->bitstream_bo, d.BitstreamPhys, &d.BitstreamPhys, &e.Bitstream, &refused);
   bad |= Resolve(r->entropy_bo, d.EntropyPhys, &d.EntropyPhys, &e.Entropy, &refused);
   for (unsigned i = 0; i < 4; ++i) {
      SUNXI_VE_VP8_FRAME *f = &d.Vp8.Frames[i];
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
   r->check = (uint32_t)SunxiVeHwVp8CheckFrame(&d);
   CHECK(r->check == 0, "frame refused by the engine check: %u", r->check);
   if (r->check)
      return 0;
   r->fits = SunxiVeHwVp8FrameFits(&d, &e);
   CHECK(r->fits, "frame does not fit its buffers");
   if (!r->fits)
      return 0;

   const DXVA_PicParams_VP8 *pp = g_exp.pp;
   const SUNXI_VE_VP8_PARAMS *p = &d.Vp8;
   g_exp.submitted++;
   CHECK(p->Width == pp->width && p->Height == pp->height && p->KeyFrame == g_exp.key && p->Version == pp->version,
         "size / kind");
   CHECK(p->FirstPartSize == pp->first_part_size, "first partition size");
   CHECK(p->SegmentationEnabled == pp->stVP8Segments.segmentation_enabled &&
            p->UpdateMbSegmentationMap == pp->stVP8Segments.update_mb_segmentation_map &&
            p->SegmentAbsDelta == pp->stVP8Segments.mb_segement_abs_delta,
         "segmentation flags");
   for (int i = 0; i < 4; ++i) {
      CHECK(p->SegmentQuant[i] == pp->stVP8Segments.segment_feature_data[0][i] &&
               p->SegmentLf[i] == pp->stVP8Segments.segment_feature_data[1][i],
            "segment %d", i);
      CHECK(p->RefLfDelta[i] == pp->ref_lf_deltas[i] && p->ModeLfDelta[i] == pp->mode_lf_deltas[i], "lf delta %d", i);
   }
   CHECK(p->FilterSimple == (pp->filter_type != 0) && p->FilterLevel == pp->filter_level &&
            p->Sharpness == pp->sharpness_level && p->LfDeltaEnabled == pp->mode_ref_lf_delta_enabled &&
            p->LfDeltaUpdate == pp->mode_ref_lf_delta_update,
         "loop filter");
   CHECK(p->Log2Partitions == pp->log2_nbr_of_dct_partitions && p->BaseQIndex == pp->base_qindex &&
            p->Y1DcDelta == pp->y1dc_delta_q && p->Y2DcDelta == pp->y2dc_delta_q && p->Y2AcDelta == pp->y2ac_delta_q &&
            p->UvDcDelta == pp->uvdc_delta_q && p->UvAcDelta == pp->uvac_delta_q,
         "quantisation");
   CHECK(p->SignBiasGolden == pp->ref_frame_sign_bias_golden && p->SignBiasAltref == pp->ref_frame_sign_bias_altref &&
            p->MbNoCoeffSkip == pp->mb_no_coeff_skip,
         "sign bias / skip");
   CHECK(p->LastFilterSimple == g_exp.lf_simple && p->LastFrameP == g_exp.lf_p && p->LastSharpness == g_exp.lf_sharp,
         "loop filter history %u/%u/%u, want %d/%d/%d", p->LastFilterSimple, p->LastFrameP, p->LastSharpness,
         g_exp.lf_simple, g_exp.lf_p, g_exp.lf_sharp);
   CHECK(d.BitstreamBytes == g_exp.frame_bytes && !memcmp(Mem(r->bitstream_bo, d.BitstreamPhys), g_exp.frame, g_exp.frame_bytes),
         "frame bytes");

   /* the probability table */
   const uint8_t *t = Mem(r->entropy_bo, d.EntropyPhys);
   int probsOk = 1;
   for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 8; ++j)
         for (int k = 0; k < 3; ++k)
            probsOk &= !memcmp(t + i * 512 + j * 64 + k * 16, pp->vp8_coef_update_probs[i][j][k], 11);
   CHECK(probsOk, "coefficient probabilities");
   CHECK(!memcmp(t + 0x1008, pp->intra_16x16_prob, 4) && !memcmp(t + 0x1010, pp->intra_chroma_prob, 3) &&
            !memcmp(t + 0x1018, pp->stVP8Segments.mb_segment_tree_probs, 3) && t[0x101C] == pp->prob_skip_false &&
            t[0x101D] == pp->prob_intra && t[0x101E] == pp->prob_last && t[0x101F] == pp->prob_golden &&
            !memcmp(t + 0x1020, pp->vp8_mv_update_probs[0], 19) && !memcmp(t + 0x1040, pp->vp8_mv_update_probs[1], 19),
         "mode / MV / skip probabilities");
   CHECK(t[0x1000] == 145 && t[0x1003] == 128 && t[0x800 + 64] == 176 && t[0x800 + 64 + 1] == 246 &&
            t[0x1060] == 110 && t[0x10A8] == 7 && t[0x11A8] == 0x87 && t[0x11AF] == 0x89,
         "constant part of the table");

   const int tags[3] = { g_exp.last_tag, g_exp.gold_tag, g_exp.alt_tag };
   for (int k = 0; k < 3; ++k) {
      if (tags[k] < 0) {
         CHECK(r->picture_bo[k + 1] == 0, "reference %d given for a key frame / missing reference", k);
         continue;
      }
      CHECK(r->picture_bo[k + 1] && Rd32(Mem(r->picture_bo[k + 1], p->Frames[k + 1].LumaPhys)) == Tag(tags[k]) &&
               Rd32(Mem(r->picture_bo[k + 1], p->Frames[k + 1].ChromaPhys)) == Tag(tags[k]),
            "reference %d is not frame %d", k, tags[k]);
   }
   Wr32(Mem(r->picture_bo[0], p->Frames[0].LumaPhys), Tag(g_exp.cur_tag));
   Wr32(Mem(r->picture_bo[0], p->Frames[0].ChromaPhys), Tag(g_exp.cur_tag));
   r->irq_status = SUNXI_VE_H264_STAT_SLICE_DONE;
   r->decoded_mbs = 1;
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
      q->ve_codecs = 15;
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
   case SunxiGpuEscAccelVeVp8:
      return EscVeVp8(data, size);
   default:
      return (int32_t)0xC00000BBu;
   }
}

/* ---- the application ---- */

#define NSURF 8

static uint32_t g_seed;
static uint32_t Rnd(void) { g_seed = g_seed * 1103515245u + 12345u; return g_seed >> 8; }
static int RndRange(int lo, int hi) { return lo + (int)(Rnd() % (uint32_t)(hi - lo + 1)); }

static int RunStream(const char *path, const MODE *mode, int strideMode)
{
   FILE *fp = fopen(path, "rb");
   if (!fp) {
      printf("cannot read %s\n", path);
      return -1;
   }
   fseek(fp, 0, SEEK_END);
   const long len = ftell(fp);
   fseek(fp, 0, SEEK_SET);
   uint8_t *data = malloc((size_t)len);
   const size_t got = fread(data, 1, (size_t)len, fp);
   fclose(fp);
   CHECK(got == (size_t)len && len > 32 && !memcmp(data, "DKIF", 4), "IVF file");

   g_mode = *mode;
   g_frames_done = 0;
   g_seed = 4242u;
   const unsigned before = g_fail;
   const unsigned w = data[12] | (data[13] << 8), h = data[14] | (data[15] << 8);
   TEX tex;
   memset(&tex, 0, sizeof(tex));
   const unsigned rows = (h + 15) & ~15u;
   tex.stride = strideMode ? ((w + 15) & ~15u) + 8u : (w + 63) & ~63u;
   tex.res.width0 = w;
   tex.res.height0 = rows * 3 / 2 * NSURF;
   tex.handle = NewBo((uint64_t)tex.stride * tex.res.height0,
                      mode->refuse_textures || mode->iommu ? 0 : SUNXI_GPU_BO_FLAG_CONTIGUOUS);
   sunxi_dxva_vp8 *dec = NULL;
   int rc = sunxi_dxva_vp8_create(w, h, &dec);
   CHECK(rc == SUNXI_DXVA_OK, "create: %d", rc);
   sunxi_dxva_surface surfaces[NSURF];
   for (unsigned k = 0; k < NSURF; ++k) {
      surfaces[k].resource = &tex.res;
      surfaces[k].slice = k;
   }

   int surfLast = -1, surfGold = -1, surfAlt = -1, tagLast = -1, tagGold = -1, tagAlt = -1;
   int lfSimple = 0, lfP = 0, lfSharp = 0;
   int frames = 0;
   unsigned perm = 0;
   size_t at = 32;
   DXVA_PicParams_VP8 *pp = calloc(1, sizeof(*pp));
   while (at + 12 <= (size_t)len && dec) {
      const uint32_t fsize = Rd32(data + at);
      at += 12;
      if (at + fsize > (size_t)len)
         break;
      const uint8_t *f = data + at;
      at += fsize;
      const uint32_t tag = f[0] | (f[1] << 8) | (f[2] << 16);
      const int key = !(tag & 1);

      /* the target: a surface no reference holds */
      int cur = -1;
      for (unsigned k = 0; k < NSURF && cur < 0; ++k) {
         const int s = (int)((perm + k * 3u) % NSURF);
         if (s != surfLast && s != surfGold && s != surfAlt)
            cur = s;
      }
      perm += 5;

      memset(pp, 0, sizeof(*pp));
      pp->first_part_size = (tag >> 5) & 0x7FFFF;
      pp->width = w;
      pp->height = h;
      pp->CurrPic.Index7Bits = (UCHAR)cur;
      pp->frame_type = (UCHAR)(tag & 1);
      pp->version = (UCHAR)((tag >> 1) & 7);
      pp->show_frame = (UCHAR)((tag >> 4) & 1);
      pp->stVP8Segments.segmentation_enabled = (UCHAR)(Rnd() & 1);
      pp->stVP8Segments.update_mb_segmentation_map = (UCHAR)(Rnd() & 1);
      pp->stVP8Segments.mb_segement_abs_delta = (UCHAR)(Rnd() & 1);
      for (int i = 0; i < 4; ++i) {
         const int abs = pp->stVP8Segments.mb_segement_abs_delta;
         pp->stVP8Segments.segment_feature_data[0][i] = (CHAR)(abs ? RndRange(0, 127) : RndRange(-127, 127));
         pp->stVP8Segments.segment_feature_data[1][i] = (CHAR)(abs ? RndRange(0, 63) : RndRange(-63, 63));
         pp->ref_lf_deltas[i] = (CHAR)RndRange(-63, 63);
         pp->mode_lf_deltas[i] = (CHAR)RndRange(-63, 63);
      }
      for (int i = 0; i < 3; ++i)
         pp->stVP8Segments.mb_segment_tree_probs[i] = (UCHAR)RndRange(1, 255);
      pp->filter_type = (UCHAR)(Rnd() & 1);
      pp->filter_level = (UCHAR)((frames % 4) == 2 ? 0 : RndRange(1, 63));
      pp->sharpness_level = (UCHAR)RndRange(0, 7);
      pp->mode_ref_lf_delta_enabled = (UCHAR)(Rnd() & 1);
      pp->mode_ref_lf_delta_update = (UCHAR)(Rnd() & 1);
      pp->log2_nbr_of_dct_partitions = (UCHAR)RndRange(0, 3);
      pp->base_qindex = (UCHAR)RndRange(0, 127);
      pp->y1dc_delta_q = (CHAR)RndRange(-15, 15);
      pp->y2dc_delta_q = (CHAR)RndRange(-15, 15);
      pp->y2ac_delta_q = (CHAR)RndRange(-15, 15);
      pp->uvdc_delta_q = (CHAR)RndRange(-15, 15);
      pp->uvac_delta_q = (CHAR)RndRange(-15, 15);
      pp->lst_fb_idx.bPicEntry = pp->gld_fb_idx.bPicEntry = pp->alt_fb_idx.bPicEntry = 0xFF;
      if (!key) {
         pp->lst_fb_idx.Index7Bits = (UCHAR)surfLast;
         pp->gld_fb_idx.Index7Bits = (UCHAR)surfGold;
         pp->alt_fb_idx.Index7Bits = (UCHAR)surfAlt;
      }
      pp->ref_frame_sign_bias_golden = (UCHAR)(Rnd() & 1);
      pp->ref_frame_sign_bias_altref = (UCHAR)(Rnd() & 1);
      pp->mb_no_coeff_skip = (UCHAR)(Rnd() & 1);
      uint8_t *probs = &pp->vp8_coef_update_probs[0][0][0][0];
      for (size_t i = 0; i < sizeof(pp->vp8_coef_update_probs); ++i)
         probs[i] = (uint8_t)RndRange(1, 255);
      pp->prob_skip_false = (UCHAR)RndRange(1, 255);
      pp->prob_intra = (UCHAR)RndRange(1, 255);
      pp->prob_last = (UCHAR)RndRange(1, 255);
      pp->prob_golden = (UCHAR)RndRange(1, 255);
      for (int i = 0; i < 4; ++i) pp->intra_16x16_prob[i] = (UCHAR)RndRange(1, 255);
      for (int i = 0; i < 3; ++i) pp->intra_chroma_prob[i] = (UCHAR)RndRange(1, 255);
      for (int i = 0; i < 2; ++i)
         for (int j = 0; j < 19; ++j) pp->vp8_mv_update_probs[i][j] = (UCHAR)RndRange(1, 255);

      /* the bitstream buffer: 5 bytes of rubbish, then the frame */
      uint8_t *buf = malloc(fsize + 5);
      memset(buf, 0x5A, 5);
      memcpy(buf + 5, f, fsize);
      DXVA_Slice_VPx_Short sl = { 5, fsize, 0 };

      memset(&g_exp, 0, sizeof(g_exp));
      g_exp.pp = pp;
      g_exp.key = key;
      g_exp.last_tag = key ? -1 : tagLast;
      g_exp.gold_tag = key ? -1 : tagGold;
      g_exp.alt_tag = key ? -1 : tagAlt;
      g_exp.cur_tag = frames;
      g_exp.lf_simple = lfSimple;
      g_exp.lf_p = lfP;
      g_exp.lf_sharp = lfSharp;
      g_exp.frame = f;
      g_exp.frame_bytes = fsize;
      sunxi_dxva_surface target = { &tex.res, (unsigned)cur };
      rc = sunxi_dxva_vp8_decode(dec, &target, surfaces, NSURF, pp, &sl, 1, buf, fsize + 5);
      CHECK(rc == SUNXI_DXVA_OK, "frame %d (key %d): decode %d", frames, key, rc);
      CHECK(g_exp.submitted == 1, "frame %d reached the engine %d times", frames, g_exp.submitted);
      const unsigned hh = tex.res.height0 * 2 / (3 * NSURF);
      CHECK(Rd32(g_bo[tex.handle].mem + (uint64_t)tex.stride * hh * 3 / 2 * (unsigned)cur) == Tag(frames),
            "frame %d is not in surface %d", frames, cur);

      if (frames == 1) {
         /* a frame tag that disagrees with the parameters */
         DXVA_PicParams_VP8 bad = *pp;
         bad.first_part_size += 1;
         g_quiet = 1;
         CHECK(sunxi_dxva_vp8_decode(dec, &target, surfaces, NSURF, &bad, &sl, 1, buf, fsize + 5) == SUNXI_DXVA_ERR, "tag");
         g_quiet = 0;
         CHECK(sunxi_dxva_vp8_decode(dec, &target, surfaces, NSURF, &bad, &sl, 1, buf, fsize + 5) == SUNXI_DXVA_ERR,
               "a first partition size the frame tag does not have is refused");
         /* fuzz, on a decoder and texture of its own (it must not disturb the stream's state) */
         g_quiet = 1;
         TEX ft;
         memset(&ft, 0, sizeof(ft));
         ft.stride = tex.stride;
         ft.res = tex.res;
         ft.handle = NewBo((uint64_t)ft.stride * ft.res.height0, SUNXI_GPU_BO_FLAG_CONTIGUOUS);
         sunxi_dxva_surface fsurf[NSURF];
         for (unsigned k = 0; k < NSURF; ++k) {
            fsurf[k].resource = &ft.res;
            fsurf[k].slice = k;
         }
         sunxi_dxva_vp8 *fdec = NULL;
         (void)sunxi_dxva_vp8_create(w, h, &fdec);
         uint32_t s = 99u;
         for (int it = 0; fdec && it < 200; ++it) {
            DXVA_PicParams_VP8 fp = *pp;
            s = s * 1103515245u + 12345u;
            ((uint8_t *)&fp)[(s >> 8) % sizeof(fp)] ^= (uint8_t)(s >> 3);
            uint8_t *fb = malloc(fsize + 5);
            memcpy(fb, buf, fsize + 5);
            s = s * 1103515245u + 12345u;
            fb[(s >> 8) % (fsize + 5)] ^= (uint8_t)(1u << (s & 7));
            DXVA_Slice_VPx_Short fsl = sl;
            if ((s & 7) == 0)
               fsl.SliceBytesInBuffer += (s >> 4) % 64;
            sunxi_dxva_surface ftarget = { &ft.res, fp.CurrPic.Index7Bits % NSURF };
            (void)sunxi_dxva_vp8_decode(fdec, &ftarget, fsurf, NSURF, &fp, &fsl, 1, fb, fsize + 5);
            free(fb);
         }
         sunxi_dxva_vp8_destroy(fdec);
         FreeBo(ft.handle);
         g_quiet = 0;
      }
      free(buf);

      /* the test's own loop filter history and reference updates */
      if (pp->filter_level) {
         lfSimple = pp->filter_type != 0;
         lfP = !key;
         lfSharp = pp->sharpness_level;
      }
      if (key) {
         surfGold = surfAlt = surfLast = cur;
         tagGold = tagAlt = tagLast = frames;
      } else {
         if (frames % 3 == 0) { surfAlt = surfGold; tagAlt = tagGold; }
         if (frames % 2 == 0) { surfGold = surfLast; tagGold = tagLast; }
         surfLast = cur;
         tagLast = frames;
      }
      frames++;
      g_frames_done++;
   }
   free(pp);
   sunxi_dxva_vp8_destroy(dec);
   FreeBo(tex.handle);
   for (uint32_t i = 1; i < MAX_BOS; ++i)
      CHECK(!g_bo[i].used, "BO %u leaked", i);
   const char *slash = strrchr(path, '/');
   printf("%-16s %-45s %d frames, %s\n", slash ? slash + 1 : path,
          mode->window_full_after ? "IOVA window full" : mode->iommu ? "IOMMU"
          : mode->refuse_textures ? "copy mode (refused textures)" : strideMode ? "copy mode (stride not a multiple of 16)" : "in place",
          frames, g_fail == before ? "ok" : "FAILED");
   free(data);
   return 0;
}

int main(int argc, char **argv)
{
   g_verbose = getenv("SUNXI_TEST_VERBOSE") != NULL;
   sunxi_dxva_vp8 *dec = NULL;
   CHECK(sunxi_dxva_vp8_create(4096, 64, &dec) == SUNXI_DXVA_UNSUPPORTED, "too wide");
   CHECK(sunxi_dxva_vp8_available(), "VP8 reported");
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
