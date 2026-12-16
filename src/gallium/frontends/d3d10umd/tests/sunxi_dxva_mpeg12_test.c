/* SPDX-License-Identifier: MIT */
/*
 * Host test of sunxi_dxva_mpeg12.c (Linux). From src/gallium/frontends/d3d10umd:
 *
 *   W=../../../../../..; VE=$W/drivers/multimedia/sunxi_cedar_ve; S=$W/out/dxva-test-streams
 *   cc -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
 *      -Wall -Wextra -Itests/dxva_host -I. -I../../.. -I$VE \
 *      -o sunxi_dxva_mpeg12_test tests/sunxi_dxva_mpeg12_test.c sunxi_dxva_mpeg12.c $VE/ve_hw.c $VE/ve_hw_mpeg12.c
 *   ./sunxi_dxva_mpeg12_test $S/mpeg2-main.m2v $S/mpeg2-tools.m2v $S/mpeg2-odd.m2v $S/mpeg1-main.m1v
 *
 * The test is the DXVA application: it parses the sequence header, the
 * sequence / picture coding / quant matrix extensions and the picture
 * headers itself (the back end parses no headers, so the test's values are
 * independent of it), keeps the two reference frames of MPEG decode order,
 * builds DXVA_PictureParameters / DXVA_QmatrixData (only when matrices
 * change, so the back end must keep them) / DXVA_SliceInfo entries with gaps
 * between the slices in the bitstream buffer, on permuted surfaces. The fake
 * kernel resolves BO offsets as gpu_accel_clients.cxx and runs the real
 * SunxiVeHwMpeg12CheckPicture / _PictureFits; the fake engine compares
 * every picture field with the test's own values, checks that the
 * bitstream is exactly the slices one after the other, that the forward /
 * backward frames hold the pictures they should (by tags written into each
 * decoded picture) and that a P picture's backward reference is the
 * current frame. Modes: in place, refused textures (copy mode), stride not
 * a multiple of 16, IOMMU, IOVA window full, an MPEG2and1_VLD decoder for every stream; then a fixed-seed fuzz.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_dxva_mpeg12.h"
#include "ve_hw.h"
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
   int mpeg2and1;               /* every decoder an MPEG2and1_VLD one: MPEG-1 told by the f_codes */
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
static uint32_t Tag(int n) { return 0x4D500000u ^ (uint32_t)(n & 0xFFFF); }

/* What the picture being decoded must look like. */
typedef struct {
   SUNXI_VE_MPEG12_PARAMS v;    /* frames not filled */
   int fwd_tag, bwd_tag;        /* -1: none */
   int cur_tag;
   uint8_t *slices;
   size_t slice_bytes;
   int submitted;
} EXPECT;

static EXPECT g_exp;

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

static int32_t EscVeMpeg12(SUNXI_GPU_ESC_ACCEL_VE_MPEG12 *r, uint32_t size)
{
   if (size < sizeof(*r) + sizeof(SUNXI_VE_MPEG12_DESC) || r->desc_abi != SUNXI_VE_MPEG12_DESC_ABI ||
       r->desc_bytes != sizeof(SUNXI_VE_MPEG12_DESC))
      return (int32_t)0xC0000059u;
   SUNXI_VE_MPEG12_DESC d;
   memcpy(&d, r + 1, sizeof(d));
   SUNXI_VE_MPEG12_EXTENTS e;
   memset(&e, 0, sizeof(e));
   r->check = r->fits = r->irq_status = r->decoded_mbs = 0;
   int refused = 0, bad = 0;
   bad |= Resolve(r->bitstream_bo, d.BitstreamPhys, &d.BitstreamPhys, &e.Bitstream, &refused);
   for (unsigned i = 0; i < 3; ++i) {
      SUNXI_VE_MPEG12_FRAME *f = &d.Mpeg.Frames[i];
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
   r->check = (uint32_t)SunxiVeHwMpeg12CheckPicture(&d);
   CHECK(r->check == 0, "picture refused by the engine check: %u", r->check);
   if (r->check)
      return 0;
   r->fits = SunxiVeHwMpeg12PictureFits(&d, &e);
   CHECK(r->fits, "picture does not fit its buffers");
   if (!r->fits)
      return 0;

   const SUNXI_VE_MPEG12_PARAMS *p = &d.Mpeg, *x = &g_exp.v;
   g_exp.submitted++;
   CHECK(p->Mpeg1 == x->Mpeg1 && p->PictureCodingType == x->PictureCodingType &&
            p->PictureStructure == x->PictureStructure && p->SecondField == x->SecondField,
         "picture kind %u/%u/%u, want %u/%u/%u", p->Mpeg1, p->PictureCodingType, p->PictureStructure, x->Mpeg1,
         x->PictureCodingType, x->PictureStructure);
   CHECK(p->WidthInMbs == x->WidthInMbs && p->HeightInMbs == x->HeightInMbs, "size %ux%u MBs, want %ux%u",
         p->WidthInMbs, p->HeightInMbs, x->WidthInMbs, x->HeightInMbs);
   CHECK(!memcmp(p->FCode, x->FCode, 4), "f_codes %x%x%x%x, want %x%x%x%x", p->FCode[0][0], p->FCode[0][1],
         p->FCode[1][0], p->FCode[1][1], x->FCode[0][0], x->FCode[0][1], x->FCode[1][0], x->FCode[1][1]);
   CHECK(p->IntraDcPrecision == x->IntraDcPrecision && p->TopFieldFirst == x->TopFieldFirst &&
            p->FramePredFrameDct == x->FramePredFrameDct && p->ConcealmentMotionVectors == x->ConcealmentMotionVectors &&
            p->QScaleType == x->QScaleType && p->IntraVlcFormat == x->IntraVlcFormat &&
            p->AlternateScan == x->AlternateScan,
         "picture coding extension");
   CHECK(!memcmp(p->IntraMatrix, x->IntraMatrix, 64), "intra matrix");
   CHECK(!memcmp(p->NonIntraMatrix, x->NonIntraMatrix, 64), "non-intra matrix");
   CHECK(d.BitstreamBytes == g_exp.slice_bytes && !memcmp(Mem(r->bitstream_bo, d.BitstreamPhys), g_exp.slices, g_exp.slice_bytes),
         "bitstream (%u bytes, want %zu)", d.BitstreamBytes, g_exp.slice_bytes);
   const SUNXI_VE_MPEG12_FRAME *cur = &p->Frames[0];
   if (g_exp.fwd_tag >= 0) {
      CHECK(r->picture_bo[1] && Rd32(Mem(r->picture_bo[1], p->Frames[1].LumaPhys)) == Tag(g_exp.fwd_tag) &&
               Rd32(Mem(r->picture_bo[1], p->Frames[1].ChromaPhys)) == Tag(g_exp.fwd_tag),
            "forward reference is not picture %d", g_exp.fwd_tag);
   }
   if (g_exp.bwd_tag >= 0) {
      CHECK(r->picture_bo[2] && Rd32(Mem(r->picture_bo[2], p->Frames[2].LumaPhys)) == Tag(g_exp.bwd_tag),
            "backward reference is not picture %d", g_exp.bwd_tag);
   } else {
      CHECK(r->picture_bo[2] == 0, "a non-B picture names a backward reference (must be the current frame)");
   }
   Wr32(Mem(r->picture_bo[0], cur->LumaPhys), Tag(g_exp.cur_tag));
   Wr32(Mem(r->picture_bo[0], cur->ChromaPhys), Tag(g_exp.cur_tag));
   r->irq_status = SUNXI_VE_MPEG_STAT_SUCCESS;
   r->decoded_mbs = (uint32_t)p->WidthInMbs * p->HeightInMbs;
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
      q->ve_codecs = 7;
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
   case SunxiGpuEscAccelVeMpeg12:
      return EscVeMpeg12(data, size);
   default:
      return (int32_t)0xC00000BBu;
   }
}

/* ---- the application ---- */

typedef struct {
   const uint8_t *d;
   size_t n, pos;      /* bits */
} BR;

static uint32_t Bits(BR *b, unsigned k)
{
   uint32_t v = 0;
   while (k--) {
      uint32_t bit = 0;
      if (b->pos < b->n)
         bit = (b->d[b->pos >> 3] >> (7u - (b->pos & 7u))) & 1u;
      b->pos++;
      v = (v << 1) | bit;
   }
   return v;
}

static const uint8_t kZigzag[64] = {
   0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
   35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63 };
static const uint8_t kIntraRaster[64] = {
   8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34, 38, 22, 22, 26, 27, 29, 34, 37, 40,
   22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58, 26, 27, 29, 34, 38, 46, 56, 69, 27, 29, 35, 38, 46, 56, 69, 83 };

#define NSURF 8

typedef struct {
   unsigned width, height;
   int mpeg2, progressive_seq;
   uint8_t intra[64], nonintra[64];
   int qm_changed;
   /* picture */
   int type, full_pel[2], fcode1[2];
   uint8_t fcode[2][2];
   int dcp, structure, tff, fpfd, cmv, qst, ivlc, alt;
   int pic_open;
   size_t slice_at[2048], slice_len[2048];
   unsigned nslices;
   const uint8_t *data;
   /* references (decode order): surfaces and tags of the older and the newer one */
   int ref_surf[2], ref_tag[2];
   int pictures;
   unsigned perm;
   TEX tex;
   sunxi_dxva_mpeg12 *dec;
} APP;

static void LoadMatrix(BR *b, uint8_t *m)
{
   for (int i = 0; i < 64; ++i)
      m[i] = (uint8_t)Bits(b, 8);      /* zigzag order, as coded */
}

static void DefaultMatrices(APP *a)
{
   for (int i = 0; i < 64; ++i)
      a->intra[i] = kIntraRaster[kZigzag[i]];
   memset(a->nonintra, 16, 64);
   a->qm_changed = 1;
}

static void Decode(APP *a)
{
   if (!a->pic_open || !a->nslices)
      return;
   a->pic_open = 0;
   const int isB = a->type == 3, isI = a->type == 1;
   const unsigned mbw = (a->width + 15) / 16;
   const unsigned mbh = (a->mpeg2 && !a->progressive_seq) ? 2 * ((a->height + 31) / 32) : (a->height + 15) / 16;

   /* the target: a surface no reference holds */
   int cur = -1;
   for (unsigned k = 0; k < NSURF && cur < 0; ++k) {
      const int s = (int)((a->perm + k * 3u) % NSURF);
      if (s != a->ref_surf[0] && s != a->ref_surf[1])
         cur = s;
   }
   a->perm += 5;

   DXVA_PictureParameters pp;
   memset(&pp, 0, sizeof(pp));
   pp.wDecodedPictureIndex = (WORD)cur;
   pp.wForwardRefPictureIndex = 0xFFFF;
   pp.wBackwardRefPictureIndex = 0xFFFF;
   if (!isI)
      pp.wForwardRefPictureIndex = (WORD)(isB ? a->ref_surf[0] : a->ref_surf[1]);
   if (isB)
      pp.wBackwardRefPictureIndex = (WORD)a->ref_surf[1];
   pp.wPicWidthInMBminus1 = (WORD)(mbw - 1);
   pp.wPicHeightInMBminus1 = (WORD)(mbh - 1);
   pp.bPicStructure = (BYTE)(a->mpeg2 ? a->structure : 3);
   pp.bPicIntra = (BYTE)isI;
   pp.bPicBackwardPrediction = (BYTE)isB;
   pp.bChromaFormat = 1;
   if (a->mpeg2) {
      pp.wBitstreamFcodes = (WORD)((a->fcode[0][0] << 12) | (a->fcode[0][1] << 8) | (a->fcode[1][0] << 4) | a->fcode[1][1]);
      pp.wBitstreamPCEelements = (WORD)((a->dcp << 14) | (a->structure << 12) | (a->tff << 11) | (a->fpfd << 10) |
                                        (a->cmv << 9) | (a->qst << 8) | (a->ivlc << 7) | (a->alt << 6));
   } else {
      /* MPEG-1: one f_code a direction, 0 where the picture has none */
      pp.wBitstreamFcodes = (WORD)((a->fcode1[0] << 12) | (a->fcode1[0] << 8) | (a->fcode1[1] << 4) | a->fcode1[1]);
   }
   DXVA_QmatrixData qm;
   memset(&qm, 0, sizeof(qm));
   if (a->qm_changed) {
      qm.bNewQmatrix[0] = qm.bNewQmatrix[1] = 1;
      for (int i = 0; i < 64; ++i) {
         qm.Qmatrix[0][i] = a->intra[i];
         qm.Qmatrix[1][i] = a->nonintra[i];
      }
   }

   /* the bitstream buffer: the slices with 3 bytes of rubbish between them */
   size_t total = 0, exp = 0;
   for (unsigned i = 0; i < a->nslices; ++i) {
      total += a->slice_len[i] + 3;
      exp += a->slice_len[i];
   }
   uint8_t *buf = malloc(total), *want = malloc(exp);
   DXVA_SliceInfo *sl = calloc(a->nslices, sizeof(*sl));
   size_t at = 0, wat = 0;
   for (unsigned i = 0; i < a->nslices; ++i) {
      memset(buf + at, 0xA5, 3);
      at += 3;
      memcpy(buf + at, a->data + a->slice_at[i], a->slice_len[i]);
      memcpy(want + wat, a->data + a->slice_at[i], a->slice_len[i]);
      sl[i].dwSliceDataLocation = (DWORD)at;
      sl[i].dwSliceBitsInBuffer = (DWORD)(a->slice_len[i] * 8);
      at += a->slice_len[i];
      wat += a->slice_len[i];
   }

   /* expectations, from the test's own values */
   memset(&g_exp, 0, sizeof(g_exp));
   SUNXI_VE_MPEG12_PARAMS *x = &g_exp.v;
   x->Mpeg1 = (uint8_t)!a->mpeg2;
   x->PictureCodingType = (uint8_t)a->type;
   x->PictureStructure = (uint8_t)(a->mpeg2 ? a->structure : 3);
   x->WidthInMbs = (uint16_t)mbw;
   x->HeightInMbs = (uint16_t)mbh;
   for (int s = 0; s < 2; ++s) {
      const int used = s == 0 ? !isI : isB;
      for (int t = 0; t < 2; ++t)
         x->FCode[s][t] = a->mpeg2 ? (used ? a->fcode[s][t] : 15) : (used ? (uint8_t)a->fcode1[s] : 1);
   }
   if (a->mpeg2) {
      x->IntraDcPrecision = (uint8_t)a->dcp;
      x->TopFieldFirst = (uint8_t)a->tff;
      x->FramePredFrameDct = (uint8_t)a->fpfd;
      x->ConcealmentMotionVectors = (uint8_t)a->cmv;
      x->QScaleType = (uint8_t)a->qst;
      x->IntraVlcFormat = (uint8_t)a->ivlc;
      x->AlternateScan = (uint8_t)a->alt;
   }
   memcpy(x->IntraMatrix, a->intra, 64);
   memcpy(x->NonIntraMatrix, a->nonintra, 64);
   g_exp.fwd_tag = isI ? -1 : (isB ? a->ref_tag[0] : a->ref_tag[1]);
   g_exp.bwd_tag = isB ? a->ref_tag[1] : -1;
   g_exp.cur_tag = a->pictures;
   g_exp.slices = want;
   g_exp.slice_bytes = exp;

   sunxi_dxva_surface surfaces[NSURF];
   for (unsigned k = 0; k < NSURF; ++k) {
      surfaces[k].resource = &a->tex.res;
      surfaces[k].slice = k;
   }
   sunxi_dxva_surface target = { &a->tex.res, (unsigned)cur };
   const int r = sunxi_dxva_mpeg12_decode(a->dec, &target, surfaces, NSURF, &pp, a->qm_changed ? &qm : NULL, sl,
                                          a->nslices, buf, total);
   CHECK(r == SUNXI_DXVA_OK, "picture %d (type %d): decode %d", a->pictures, a->type, r);
   CHECK(g_exp.submitted == 1, "picture %d reached the engine %d times", a->pictures, g_exp.submitted);
   const unsigned h = a->tex.res.height0 * 2 / (3 * NSURF);
   const uint64_t base = (uint64_t)a->tex.stride * h * 3 / 2 * (unsigned)cur;
   CHECK(Rd32(g_bo[a->tex.handle].mem + base) == Tag(a->pictures), "picture %d is not in surface %d", a->pictures, cur);

   /* fuzz this picture once in a while: no crash, no leak */
   if (a->pictures == 3) {
      g_quiet = 1;
      uint32_t seed = 777u;
      for (int it = 0; it < 200; ++it) {
         DXVA_PictureParameters fp = pp;
         uint8_t *fb = malloc(total);
         memcpy(fb, buf, total);
         seed = seed * 1103515245u + 12345u;
         ((uint8_t *)&fp)[(seed >> 8) % sizeof(fp)] ^= (uint8_t)(seed >> 3);
         seed = seed * 1103515245u + 12345u;
         fb[(seed >> 8) % total] ^= (uint8_t)(1u << (seed & 7));
         DXVA_SliceInfo *fs = malloc(a->nslices * sizeof(*fs));
         memcpy(fs, sl, a->nslices * sizeof(*fs));
         seed = seed * 1103515245u + 12345u;
         if ((seed & 3) == 0)
            fs[(seed >> 8) % a->nslices].dwSliceBitsInBuffer += (seed >> 4) % 4096;
         (void)sunxi_dxva_mpeg12_decode(a->dec, &target, surfaces, NSURF, &fp, NULL, fs, a->nslices, fb, total);
         free(fb);
         free(fs);
      }
      g_quiet = 0;
   }
   free(buf);
   free(want);
   free(sl);
   a->qm_changed = 0;
   if (!isB) {
      a->ref_surf[0] = a->ref_surf[1];
      a->ref_tag[0] = a->ref_tag[1];
      a->ref_surf[1] = cur;
      a->ref_tag[1] = a->pictures;
   }
   a->pictures++;
   g_pictures_done++;
}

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
   CHECK(got == (size_t)len, "short read");

   g_mode = *mode;
   g_pictures_done = 0;
   const unsigned before = g_fail;
   APP *a = calloc(1, sizeof(*a));
   a->data = data;
   a->ref_surf[0] = a->ref_surf[1] = -1;
   a->ref_tag[0] = a->ref_tag[1] = -1;
   DefaultMatrices(a);

   /* start codes */
   size_t i = 0;
   int haveSeq = 0;
   while (i + 4 <= (size_t)len) {
      if (!(data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1)) {
         i++;
         continue;
      }
      const uint8_t code = data[i + 3];
      size_t end = i + 4;
      while (end + 3 <= (size_t)len && !(data[end] == 0 && data[end + 1] == 0 && data[end + 2] == 1))
         end++;
      if (end + 3 > (size_t)len)
         end = (size_t)len;
      BR b = { data + i + 4, (end - i - 4) * 8, 0 };
      if (code >= 0x01 && code <= 0xAF) {
         if (a->pic_open && a->nslices < 2048) {
            a->slice_at[a->nslices] = i;
            a->slice_len[a->nslices] = end - i;
            a->nslices++;
         }
      } else {
         Decode(a);
         if (code == 0xB3) {
            a->width = Bits(&b, 12);
            a->height = Bits(&b, 12);
            Bits(&b, 4 + 4 + 18 + 1 + 10 + 1);
            DefaultMatrices(a);
            if (Bits(&b, 1))
               LoadMatrix(&b, a->intra);
            if (Bits(&b, 1))
               LoadMatrix(&b, a->nonintra);
            haveSeq = 1;
            if (!a->dec) {
               const unsigned rows = (a->height + 31) & ~31u;
               a->tex.stride = strideMode ? ((a->width + 15) & ~15u) + 8u : (a->width + 63) & ~63u;
               a->tex.res.width0 = a->width;
               a->tex.res.height0 = rows * 3 / 2 * NSURF;
               a->tex.handle = NewBo((uint64_t)a->tex.stride * a->tex.res.height0,
                                     mode->refuse_textures || mode->iommu ? 0 : SUNXI_GPU_BO_FLAG_CONTIGUOUS);
            }
         } else if (code == 0xB5) {
            const unsigned id = Bits(&b, 4);
            if (id == 1) {
               a->mpeg2 = 1;
               Bits(&b, 8);
               a->progressive_seq = (int)Bits(&b, 1);
            } else if (id == 8) {
               for (int s = 0; s < 2; ++s)
                  for (int t = 0; t < 2; ++t)
                     a->fcode[s][t] = (uint8_t)Bits(&b, 4);
               a->dcp = (int)Bits(&b, 2);
               a->structure = (int)Bits(&b, 2);
               a->tff = (int)Bits(&b, 1);
               a->fpfd = (int)Bits(&b, 1);
               a->cmv = (int)Bits(&b, 1);
               a->qst = (int)Bits(&b, 1);
               a->ivlc = (int)Bits(&b, 1);
               a->alt = (int)Bits(&b, 1);
            } else if (id == 3) {
               if (Bits(&b, 1)) { LoadMatrix(&b, a->intra); a->qm_changed = 1; }
               if (Bits(&b, 1)) { LoadMatrix(&b, a->nonintra); a->qm_changed = 1; }
            }
         } else if (code == 0x00 && haveSeq) {
            if (!a->dec) {
               const int rc = sunxi_dxva_mpeg12_create(a->width, a->height, !a->mpeg2 && !mode->mpeg2and1, &a->dec);
               CHECK(rc == SUNXI_DXVA_OK, "create: %d", rc);
            }
            Bits(&b, 10);
            a->type = (int)Bits(&b, 3);
            Bits(&b, 16);
            a->fcode1[0] = a->fcode1[1] = 0;
            if (a->type == 2 || a->type == 3) {
               a->full_pel[0] = (int)Bits(&b, 1);
               a->fcode1[0] = (int)Bits(&b, 3);
            }
            if (a->type == 3) {
               a->full_pel[1] = (int)Bits(&b, 1);
               a->fcode1[1] = (int)Bits(&b, 3);
            }
            a->pic_open = a->dec != NULL;
            a->nslices = 0;
         }
      }
      i = end;
   }
   Decode(a);

   sunxi_dxva_mpeg12_destroy(a->dec);
   FreeBo(a->tex.handle);
   for (uint32_t h = 1; h < MAX_BOS; ++h)
      CHECK(!g_bo[h].used, "BO %u leaked", h);
   const char *slash = strrchr(path, '/');
   printf("%-20s %-45s %d pictures, %s\n", slash ? slash + 1 : path,
          mode->mpeg2and1 ? "MPEG2and1 decoder" : mode->window_full_after ? "IOVA window full" : mode->iommu ? "IOMMU"
          : mode->refuse_textures ? "copy mode (refused textures)" : strideMode ? "copy mode (stride not a multiple of 16)" : "in place",
          a->pictures, g_fail == before ? "ok" : "FAILED");
   free(a);
   free(data);
   return 0;
}

static void ArgumentChecks(void)
{
   sunxi_dxva_mpeg12 *dec = NULL;
   CHECK(sunxi_dxva_mpeg12_create(4096, 16, false, &dec) == SUNXI_DXVA_UNSUPPORTED, "too wide");
   CHECK(sunxi_dxva_mpeg12_available(), "MPEG reported");
   CHECK(sunxi_dxva_mpeg12_create(352, 288, false, &dec) == SUNXI_DXVA_OK, "create");
   TEX tex;
   memset(&tex, 0, sizeof(tex));
   tex.stride = 384;
   tex.res.width0 = 352;
   tex.res.height0 = 288 * 3 / 2 * 2;
   tex.handle = NewBo(384u * tex.res.height0, SUNXI_GPU_BO_FLAG_CONTIGUOUS);
   sunxi_dxva_surface s[2] = { { &tex.res, 0 }, { &tex.res, 1 } };
   DXVA_PictureParameters pp;
   memset(&pp, 0, sizeof(pp));
   pp.wPicWidthInMBminus1 = 21;
   pp.wPicHeightInMBminus1 = 17;
   pp.bPicStructure = 3;
   pp.bChromaFormat = 2;
   pp.bPicIntra = 1;
   uint8_t bits[16] = { 0, 0, 1, 1, 0x22, 0x33 };
   DXVA_SliceInfo sl;
   memset(&sl, 0, sizeof(sl));
   sl.dwSliceBitsInBuffer = 16 * 8;
   CHECK(sunxi_dxva_mpeg12_decode(dec, &s[0], s, 2, &pp, NULL, &sl, 1, bits, 16) == SUNXI_DXVA_UNSUPPORTED, "4:2:2");
   pp.bChromaFormat = 1;
   pp.bPicIntra = 0;
   pp.bPicBackwardPrediction = 1;
   pp.wForwardRefPictureIndex = 1;
   pp.wBackwardRefPictureIndex = 0xFFFF;
   CHECK(sunxi_dxva_mpeg12_decode(dec, &s[0], s, 2, &pp, NULL, &sl, 1, bits, 16) == SUNXI_DXVA_ERR, "B without backward");
   pp.bPicBackwardPrediction = 0;
   pp.wForwardRefPictureIndex = 0xFFFF;
   CHECK(sunxi_dxva_mpeg12_decode(dec, &s[0], s, 2, &pp, NULL, &sl, 1, bits, 16) == SUNXI_DXVA_ERR, "P without forward");
   pp.bPicIntra = 1;
   bits[3] = 0xB3;
   CHECK(sunxi_dxva_mpeg12_decode(dec, &s[0], s, 2, &pp, NULL, &sl, 1, bits, 16) == SUNXI_DXVA_ERR, "not a slice start code");
   bits[3] = 1;
   sl.dwSliceBitsInBuffer = 17 * 8;
   CHECK(sunxi_dxva_mpeg12_decode(dec, &s[0], s, 2, &pp, NULL, &sl, 1, bits, 16) == SUNXI_DXVA_ERR, "slice past the buffer");
   DXVA_QmatrixData qm;
   memset(&qm, 0, sizeof(qm));
   qm.bNewQmatrix[0] = 1;
   CHECK(sunxi_dxva_mpeg12_decode(dec, &s[0], s, 2, &pp, &qm, &sl, 1, bits, 16) == SUNXI_DXVA_ERR, "zero matrix entries");
   sunxi_dxva_mpeg12_destroy(dec);
   FreeBo(tex.handle);
}

int main(int argc, char **argv)
{
   g_verbose = getenv("SUNXI_TEST_VERBOSE") != NULL;
   ArgumentChecks();
   for (int i = 1; i < argc; ++i) {
      const MODE inPlace = { 0, 0, 0, 0 }, copy = { 0, 1, 0, 0 }, iommu = { 1, 0, 0, 0 }, full = { 1, 0, 3, 0 },
                 and1 = { 0, 0, 0, 1 };
      RunStream(argv[i], &inPlace, 0);
      RunStream(argv[i], &copy, 0);
      RunStream(argv[i], &inPlace, 1);
      RunStream(argv[i], &iommu, 0);
      RunStream(argv[i], &full, 0);
      RunStream(argv[i], &and1, 0);
   }
   printf("%u checks, %u failures\n", g_checks, g_fail);
   return g_fail ? 1 : 0;
}
