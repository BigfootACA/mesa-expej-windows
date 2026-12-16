/* SPDX-License-Identifier: MIT */
/*
 * Host test of sunxi_dxva_mjpeg.c (Linux). From src/gallium/frontends/d3d10umd:
 *
 *   W=../../../../../..; VE=$W/drivers/multimedia/sunxi_cedar_ve; S=$W/out/dxva-test-streams
 *   cc -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
 *      -Wall -Wextra -Itests/dxva_host -I. -I../../.. -I$VE -o sunxi_dxva_mjpeg_test \
 *      tests/sunxi_dxva_mjpeg_test.c sunxi_dxva_mjpeg.c sunxi_mjpeg_parse.c $VE/ve_hw_jpeg.c
 *   ./sunxi_dxva_mjpeg_test $S/mjpeg-420.mjpeg $S/mjpeg-422-odd.mjpeg $S/mjpeg-444.mjpeg \
 *      $S/mjpeg-grey.mjpeg $S/jpeg-restart.mjpeg $S/jpeg-progressive.jpg
 *
 * Streams: libavcodec MJPEG (-huffman default / optimal, 4:2:0 / 4:2:2 at
 * 714x478 / 4:4:4) and libjpeg cjpeg pictures (grey with restart markers,
 * 4:2:0 with a restart interval, 4:2:2 with optimised tables, progressive).
 *
 * The test is the MFT and the application: sunxi_mjpeg_parse turns each
 * picture into the DXVA buffers, which go to sunxi_dxva_mjpeg_decode; each
 * 4:2:0 picture once more with its DHT and DQT taken away (Annex K tables,
 * which libavcodec's -huffman default writes anyway). An independent
 * marker walk of the test gives the expected sampling, size, restart
 * interval, quantiser tables and Huffman tables. The fake kernel runs the
 * real SunxiVeHwJpegCheckPicture / _PictureFits; the fake engine checks the
 * format and MCU counts, the quantiser tables, the bitstream (SOS to EOI)
 * and data offset, and the Huffman SRAM image code by code against the
 * canonical codes of T.81 Annex C (HUFFSIZE / HUFFCODE) computed here from
 * the DHT lists. Five memory modes as for the other codecs, argument
 * checks, and a fixed-seed fuzz of the parser and the decoder.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_dxva_mjpeg.h"
#include "sunxi_mjpeg_tables.h"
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
static uint32_t Tag(int n) { return 0x4A500000u ^ (uint32_t)(n & 0xFFFF); }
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

/* ---- the test's own view of a JPEG picture ---- */

typedef struct {
   unsigned w, h, nc, hv[3], tq[3], cid[3], dri;
   unsigned td[3], ta[3];
   unsigned q[4][64];
   uint8_t bits[2][4][16], vals[2][4][256];   /* [DC=0/AC=1][slot] */
   size_t sos, end;                         /* SOS marker, one past EOI */
   int has_dht, has_dqt;
} JPEG;

static int Walk(const uint8_t *j, size_t n, JPEG *o)
{
   memset(o, 0, sizeof(*o));
   if (n < 4 || j[0] != 0xFF || j[1] != 0xD8)
      return -1;
   size_t i = 2;
   while (i + 4 <= n) {
      const unsigned m = j[i + 1], len = (unsigned)j[i + 2] << 8 | j[i + 3];
      const uint8_t *s = j + i + 4;
      if (m == 0xC0 || m == 0xC1) {
         o->h = (unsigned)s[1] << 8 | s[2];
         o->w = (unsigned)s[3] << 8 | s[4];
         o->nc = s[5];
         for (unsigned k = 0; k < o->nc && k < 3; ++k) {
            o->cid[k] = s[6 + 3 * k];
            o->hv[k] = s[7 + 3 * k];
            o->tq[k] = s[8 + 3 * k];
         }
      } else if (m == 0xDB) {
         for (unsigned p = 0; p + 65 <= len - 2u;) {
            const unsigned t = s[p] & 3u, wide = s[p] >> 4;
            for (int k = 0; k < 64; ++k)
               o->q[t][k] = wide ? (unsigned)(s[p + 1 + 2 * k] << 8 | s[p + 2 + 2 * k]) : s[p + 1 + k];
            p += 1 + 64u * (wide + 1u);
            o->has_dqt = 1;
         }
      } else if (m == 0xC4) {
         for (unsigned p = 0; p + 17 <= len - 2u;) {
            const unsigned tc = s[p] >> 4, th = s[p] & 3u;
            unsigned cnt = 0;
            for (int k = 0; k < 16; ++k)
               cnt += o->bits[tc][th][k] = s[p + 1 + k];
            memcpy(o->vals[tc][th], s + p + 17, cnt);
            p += 17 + cnt;
            o->has_dht = 1;
         }
      } else if (m == 0xDD) {
         o->dri = (unsigned)s[0] << 8 | s[1];
      } else if (m == 0xDA) {
         for (unsigned k = 0; k < s[0] && k < 3; ++k) {
            o->td[k] = s[2 + 2 * k] >> 4;
            o->ta[k] = s[2 + 2 * k] & 15u;
         }
         o->sos = i;
         size_t e = i + 2 + len;
         while (e + 1 < n && !(j[e] == 0xFF && j[e + 1] == 0xD9))
            e++;
         o->end = e + 2 <= n ? e + 2 : n;
         return 0;
      }
      i += 2 + len;
   }
   return -1;
}

/* What the engine must be given. */
typedef struct {
   JPEG jp;
   const uint8_t *pic;
   int annexK;
   int cur_tag;
   int submitted;
} EXPECT;

static EXPECT g_exp;

/* T.81 Annex C: HUFFSIZE / HUFFCODE; then every code must come out of the SRAM image as its symbol. */
static void CheckTable(const uint32_t *words, unsigned base, unsigned sym, const uint8_t *bits, const uint8_t *vals,
                       const char *what)
{
   uint16_t img[1024];
   for (int i = 0; i < 512; ++i) {
      img[2 * i] = (uint16_t)(words[i] & 0xFFFFu);
      img[2 * i + 1] = (uint16_t)(words[i] >> 16);
   }
   unsigned size[257], code[257], k = 0, longest = 0;
   for (unsigned l = 1; l <= 16; ++l)
      for (unsigned i = 0; i < bits[l - 1]; ++i)
         size[k++] = l;
   const unsigned last = k;
   unsigned c = 0, si = size[0];
   for (k = 0; k < last;) {
      while (k < last && size[k] == si)
         code[k++] = c++;
      c <<= 1;
      si++;
   }
   for (k = 0; k < last; ++k) {
      const unsigned l = size[k];
      longest = l > longest ? l : longest;
      const unsigned start = img[base + l - 1];
      const unsigned off = (img[base + 16 + (l - 1) / 2] >> (((l - 1) & 1u) * 8u)) & 0xFFu;
      const unsigned idx = off + (code[k] - start);
      if (code[k] < start || idx >= 512u) {
         CHECK(0, "%s: code %u (length %u) outside the image (start %u, offset %u)", what, code[k], l, start, off);
         continue;
      }
      const unsigned got = (img[sym + idx / 2] >> ((idx & 1u) * 8u)) & 0xFFu;
      CHECK(code[k] >= start && got == vals[k], "%s: code %u (length %u) gives symbol 0x%02x, want 0x%02x", what,
            code[k], l, got, vals[k]);
   }
   for (unsigned l = longest + 1; l <= 16; ++l)
      CHECK(img[base + l - 1] == 0xFFFFu, "%s: length %u past the longest is not 0xFFFF", what, l);
}

static int32_t EscVeJpeg(SUNXI_GPU_ESC_ACCEL_VE_JPEG *r, uint32_t size)
{
   if (size < sizeof(*r) + sizeof(SUNXI_VE_JPEG_DESC) || r->desc_abi != SUNXI_VE_JPEG_DESC_ABI ||
       r->desc_bytes != sizeof(SUNXI_VE_JPEG_DESC))
      return (int32_t)0xC0000059u;
   SUNXI_VE_JPEG_DESC d;
   memcpy(&d, r + 1, sizeof(d));
   SUNXI_VE_JPEG_EXTENTS e;
   memset(&e, 0, sizeof(e));
   r->check = r->fits = r->irq_status = r->decoded_mbs = 0;
   int refused = 0, bad = 0;
   bad |= Resolve(r->bitstream_bo, d.BitstreamPhys, &d.BitstreamPhys, &e.Bitstream, &refused);
   bad |= Resolve(r->picture_bo, d.Jpeg.Output.LumaPhys, &d.Jpeg.Output.LumaPhys, &e.Luma, &refused);
   bad |= Resolve(r->picture_bo, d.Jpeg.Output.ChromaPhys, &d.Jpeg.Output.ChromaPhys, &e.Chroma, &refused);
   if (refused)
      return (int32_t)0xC0000010u;
   CHECK(!bad, "a BO offset outside its BO");
   if (bad)
      return (int32_t)0xC0000023u;
   r->check = (uint32_t)SunxiVeHwJpegCheckPicture(&d);
   CHECK(r->check == 0, "picture refused by the engine check: %u", r->check);
   if (r->check)
      return 0;
   r->fits = SunxiVeHwJpegPictureFits(&d, &e);
   CHECK(r->fits, "picture does not fit its buffers");
   if (!r->fits)
      return 0;

   if (!g_exp.pic) {               /* the argument checks: no picture to compare with */
      r->irq_status = SUNXI_VE_MPEG_STAT_SUCCESS;
      return 0;
   }
   const JPEG *x = &g_exp.jp;
   const SUNXI_VE_JPEG_PARAMS *p = &d.Jpeg;
   g_exp.submitted++;
   const bool grey = x->nc == 1;
   const unsigned fmt = grey ? SUNXI_VE_JPEG_444 : x->hv[0] == 0x22 ? SUNXI_VE_JPEG_420 : x->hv[0] == 0x21 ? SUNXI_VE_JPEG_422 : SUNXI_VE_JPEG_444;
   const unsigned mw = fmt == SUNXI_VE_JPEG_444 ? 8 : 16, mh = fmt == SUNXI_VE_JPEG_420 ? 16 : 8;
   CHECK(p->Format == fmt && p->Grey == grey, "format %u grey %u, want %u %u", p->Format, p->Grey, fmt, grey);
   CHECK(p->McuColumns == (x->w + mw - 1) / mw && p->McuRows == (x->h + mh - 1) / mh, "MCUs %ux%u", p->McuColumns, p->McuRows);
   CHECK(p->RestartInterval == x->dri, "restart interval %u, want %u", p->RestartInterval, x->dri);
   static const uint8_t zz[64] = {
      0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
      35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63 };
   for (int i = 0; i < 64; ++i) {
      const unsigned qy = g_exp.annexK ? kStdQuantLuma[zz[i]] : x->q[x->tq[0]][i];
      const unsigned qc = grey ? qy : g_exp.annexK ? kStdQuantChroma[zz[i]] : x->q[x->tq[1]][i];
      CHECK(p->QuantLuma[i] == qy && p->QuantChroma[i] == qc, "quantiser entry %d: %u/%u, want %u/%u", i,
            p->QuantLuma[i], p->QuantChroma[i], qy, qc);
   }
   const unsigned c = grey ? 0 : 1;
   if (g_exp.annexK) {
      CheckTable(p->Huffman, 0, 512, kStdDcLumaBits, kStdDcLumaVals, "luma DC (Annex K)");
      CheckTable(p->Huffman, 32, 640, kStdAcLumaBits, kStdAcLumaVals, "luma AC (Annex K)");
      CheckTable(p->Huffman, 64, 768, grey ? kStdDcLumaBits : kStdDcChromaBits, grey ? kStdDcLumaVals : kStdDcChromaVals, "chroma DC (Annex K)");
      CheckTable(p->Huffman, 96, 896, grey ? kStdAcLumaBits : kStdAcChromaBits, grey ? kStdAcLumaVals : kStdAcChromaVals, "chroma AC (Annex K)");
   } else {
      CheckTable(p->Huffman, 0, 512, x->bits[0][x->td[0]], x->vals[0][x->td[0]], "luma DC");
      CheckTable(p->Huffman, 32, 640, x->bits[1][x->ta[0]], x->vals[1][x->ta[0]], "luma AC");
      CheckTable(p->Huffman, 64, 768, x->bits[0][x->td[c]], x->vals[0][x->td[c]], "chroma DC");
      CheckTable(p->Huffman, 96, 896, x->bits[1][x->ta[c]], x->vals[1][x->ta[c]], "chroma AC");
   }
   const size_t scan = x->end - x->sos;
   const unsigned ls = (unsigned)g_exp.pic[x->sos + 2] << 8 | g_exp.pic[x->sos + 3];
   CHECK(d.BitstreamBytes == scan && !memcmp(Mem(r->bitstream_bo, d.BitstreamPhys), g_exp.pic + x->sos, scan),
         "bitstream (%u bytes, want %zu from the SOS marker)", d.BitstreamBytes, scan);
   CHECK(d.DataOffset == 2u + ls, "data offset %u, want %u", d.DataOffset, 2u + ls);
   if (grey)
      CHECK(Mem(r->picture_bo, d.Jpeg.Output.ChromaPhys)[0] == 128, "grey: chroma not set to 128");
   Wr32(Mem(r->picture_bo, d.Jpeg.Output.LumaPhys), Tag(g_exp.cur_tag));
   r->irq_status = SUNXI_VE_MPEG_STAT_SUCCESS;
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
      q->ve_codecs = 0x3F;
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
   case SunxiGpuEscAccelVeJpeg:
      return EscVeJpeg(data, size);
   default:
      return (int32_t)0xC00000BBu;
   }
}

/* ---- the application ---- */

#define NSURF 4

static uint8_t *Load(const char *path, size_t *n)
{
   FILE *f = fopen(path, "rb");
   if (!f)
      return NULL;
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint8_t *d = malloc((size_t)sz + 8);
   if (fread(d, 1, (size_t)sz, f) != (size_t)sz) {
      fclose(f);
      free(d);
      return NULL;
   }
   fclose(f);
   *n = (size_t)sz;
   return d;
}

/* The picture without its DHT and DQT segments (a webcam MJPEG frame); bytes, or 0. */
static size_t StripTables(const uint8_t *j, size_t n, uint8_t *out)
{
   size_t o = 0, i = 2;
   out[o++] = 0xFF;
   out[o++] = 0xD8;
   while (i + 4 <= n) {
      const unsigned m = j[i + 1], len = (unsigned)j[i + 2] << 8 | j[i + 3];
      if (m == 0xDA) {
         memcpy(out + o, j + i, n - i);
         return o + n - i;
      }
      if (m != 0xC4 && m != 0xDB) {
         memcpy(out + o, j + i, 2u + len);
         o += 2u + len;
      }
      i += 2u + len;
   }
   return 0;
}

static int g_pics, g_unsupported;

static void DecodeOne(const uint8_t *pic, size_t n, const MODE *mode, int strideMode, int annexK, int fuzz)
{
   SUNXI_DXVA_PicParams_MJPEG pp;
   SUNXI_DXVA_QMatrix_MJPEG qm;
   SUNXI_DXVA_HuffmanTable_MJPEG ht;
   bool hasQm = false, hasHt = false;
   sunxi_mjpeg_chroma chroma;
   const int prc = sunxi_mjpeg_parse(pic, n, &pp, &qm, &hasQm, &ht, &hasHt, &chroma);
   JPEG jp;
   const int wrc = Walk(pic, n, &jp);
   /* the engine's MCU layouts: one component, or Y 2x2 / 2x1 / 1x1 with Cb and Cr 1x1 (libavcodec's 4:2:2 is Y 2x2, C 1x2) */
   const bool canonical = wrc == 0 && jp.w != 0 &&
                          (jp.nc == 1 || (jp.nc == 3 && jp.hv[1] == 0x11 && jp.hv[2] == 0x11 &&
                                          (jp.hv[0] == 0x22 || jp.hv[0] == 0x21 || jp.hv[0] == 0x11)));
   if (prc == SUNXI_DXVA_UNSUPPORTED || !canonical) {
      CHECK(prc == SUNXI_DXVA_UNSUPPORTED && !canonical, "parse %d for a picture the engine %s", prc,
            canonical ? "decodes" : "cannot decode");
      g_unsupported++;
      return;
   }
   CHECK(prc == SUNXI_DXVA_OK && wrc == 0, "parse %d, walk %d", prc, wrc);
   if (prc || wrc)
      return;
   CHECK(pp.width == jp.w && pp.height == jp.h && pp.numComponents == jp.nc && pp.restartInterval == jp.dri &&
            pp.scanOffset[0] == jp.sos && pp.scanSize[0] == jp.end - jp.sos && hasHt == !!jp.has_dht && hasQm == !!jp.has_dqt,
         "parsed picture parameters");
   const sunxi_mjpeg_chroma want = jp.nc == 1 ? SUNXI_MJPEG_420 : jp.hv[0] == 0x22 ? SUNXI_MJPEG_420
                                   : jp.hv[0] == 0x21 ? SUNXI_MJPEG_422 : SUNXI_MJPEG_444;
   CHECK(chroma == want, "profile %d, want %d", chroma, want);

   TEX tex;
   memset(&tex, 0, sizeof(tex));
   const unsigned rows = (jp.h + 31) & ~31u;
   tex.stride = strideMode ? ((jp.w + 15) & ~15u) + 8u : (jp.w + 63) & ~63u;
   tex.res.width0 = jp.w;
   tex.res.height0 = rows * 3 / 2 * NSURF;
   tex.handle = NewBo((uint64_t)tex.stride * tex.res.height0, mode->refuse_textures || mode->iommu ? 0 : SUNXI_GPU_BO_FLAG_CONTIGUOUS);
   sunxi_dxva_surface surf[NSURF];
   for (unsigned i = 0; i < NSURF; ++i) {
      surf[i].resource = &tex.res;
      surf[i].slice = i;
   }
   sunxi_dxva_mjpeg *dec = NULL;
   int rc = sunxi_dxva_mjpeg_create(jp.w, jp.h, chroma, &dec);
   CHECK(rc == SUNXI_DXVA_OK, "create %d", rc);
   for (int rep = 0; dec && rep < 4; ++rep) {   /* four pictures: the IOVA window fills after three */
      const unsigned cur = (unsigned)(g_pics * 3 + rep) % NSURF;
      g_exp.jp = jp;
      g_exp.pic = pic;
      g_exp.annexK = annexK;
      g_exp.cur_tag = g_pics;
      g_exp.submitted = 0;
      rc = sunxi_dxva_mjpeg_decode(dec, surf, NSURF, cur, &pp, hasQm ? &qm : NULL, hasHt ? &ht : NULL, pic, n);
      CHECK(rc == SUNXI_DXVA_OK && g_exp.submitted == 1, "decode %d, %d submissions", rc, g_exp.submitted);
      const uint64_t slice = (uint64_t)tex.stride * (tex.res.height0 * 2u / (3u * NSURF)) * 3u / 2u;
      if (rc == 0)
         CHECK(Rd32(g_bo[tex.handle].mem + slice * cur) == Tag(g_pics), "picture not in its surface");
      g_pics++;
      g_pictures_done++;
   }
   if (fuzz && dec) {
      g_quiet = 1;
      static unsigned seed = 99;
      for (int round = 0; round < 40; ++round) {
         uint8_t *f = malloc(n + 8);
         memcpy(f, pic, n);
         SUNXI_DXVA_PicParams_MJPEG fp = pp;
         SUNXI_DXVA_HuffmanTable_MJPEG fh = ht;
         SUNXI_DXVA_QMatrix_MJPEG fq = qm;
         seed = seed * 1103515245u + 12345u;
         ((uint8_t *)&fp)[(seed >> 8) % sizeof(fp)] ^= (uint8_t)(1u << ((seed >> 4) & 7));
         ((uint8_t *)&fh)[(seed >> 12) % sizeof(fh)] ^= (uint8_t)(1u << ((seed >> 5) & 7));
         ((uint8_t *)&fq)[(seed >> 14) % sizeof(fq)] ^= (uint8_t)(1u << ((seed >> 6) & 7));
         for (int k = 0; k < 8; ++k)
            f[(size_t)(seed >> (k + 3)) % n] ^= 0x10;
         (void)sunxi_dxva_mjpeg_decode(dec, surf, NSURF, round % NSURF, &fp, (seed & 1) ? &fq : NULL, (seed & 2) ? &fh : NULL, f, n);
         SUNXI_DXVA_PicParams_MJPEG p2;
         bool a, b;
         (void)sunxi_mjpeg_parse(f, (size_t)(seed >> 3) % (n + 1), &p2, &fq, &a, &fh, &b, &chroma);
         free(f);
      }
      g_quiet = 0;
   }
   sunxi_dxva_mjpeg_destroy(dec);
   FreeBo(tex.handle);
}

static void RunFile(const char *path, const MODE *mode, int strideMode)
{
   size_t n = 0;
   uint8_t *d = Load(path, &n);
   CHECK(d != NULL, "cannot read %s", path);
   if (!d)
      return;
   g_mode = *mode;
   g_pictures_done = 0;
   const unsigned before = g_fail;
   int pictures = 0, stripped = 0;
   for (size_t at = 0; at + 4 <= n;) {
      if (!(d[at] == 0xFF && d[at + 1] == 0xD8)) {
         at++;
         continue;
      }
      JPEG jp;
      const int w = Walk(d + at, n - at, &jp);
      const size_t len = w == 0 ? jp.end : n - at;
      DecodeOne(d + at, len, mode, strideMode, 0, pictures == 1);
      pictures++;
      if (w == 0 && jp.nc == 3 && jp.hv[0] == 0x22 && jp.hv[1] == 0x11 && jp.hv[2] == 0x11) {
         uint8_t *s = malloc(len);
         const size_t sl = StripTables(d + at, len, s);
         if (sl) {
            DecodeOne(s, sl, mode, strideMode, 1, 0);
            stripped++;
         }
         free(s);
      }
      at += len;
   }
   for (uint32_t h = 1; h < MAX_BOS; ++h)
      CHECK(!g_bo[h].used, "BO %u leaked", h);
   const char *slash = strrchr(path, '/');
   printf("%-22s %-42s %2d pictures (%d without tables, %d unsupported), %s\n", slash ? slash + 1 : path,
          mode->window_full_after ? "IOVA window full" : mode->iommu ? "IOMMU"
          : mode->refuse_textures ? "copy mode (refused textures)" : strideMode ? "copy mode (stride not a multiple of 16)" : "in place",
          pictures, stripped, g_unsupported, g_fail == before ? "ok" : "FAILED");
   g_unsupported = 0;
   free(d);
}

static void ArgumentChecks(void)
{
   sunxi_dxva_mjpeg *dec = NULL;
   CHECK(sunxi_dxva_mjpeg_create(16385, 16, SUNXI_MJPEG_420, &dec) == SUNXI_DXVA_UNSUPPORTED, "too wide");
   CHECK(sunxi_dxva_mjpeg_create(64, 64, (sunxi_mjpeg_chroma)3, &dec) == SUNXI_DXVA_UNSUPPORTED, "chroma 3");
   CHECK(sunxi_dxva_mjpeg_available(), "JPEG reported");
   CHECK(sunxi_dxva_mjpeg_create(64, 64, SUNXI_MJPEG_420, &dec) == SUNXI_DXVA_OK, "create");
   TEX tex;
   memset(&tex, 0, sizeof(tex));
   tex.stride = 64;
   tex.res.width0 = 64;
   tex.res.height0 = 64 * 3 / 2;
   tex.handle = NewBo(64u * 96u, SUNXI_GPU_BO_FLAG_CONTIGUOUS);
   sunxi_dxva_surface s = { &tex.res, 0 };
   SUNXI_DXVA_PicParams_MJPEG pp;
   memset(&pp, 0, sizeof(pp));
   pp.width = pp.height = 64;
   pp.numComponents = 3;
   pp.bitDepth = 12;
   uint8_t bits[64] = { 0xFF, 0xDA, 0, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0 };
   pp.scanSize[0] = 64;
   pp.componentIdentifier[0] = 1; pp.componentIdentifier[1] = 2; pp.componentIdentifier[2] = 3;
   CHECK(sunxi_dxva_mjpeg_decode(dec, &s, 1, 0, &pp, NULL, NULL, bits, 64) == SUNXI_DXVA_UNSUPPORTED, "12-bit");
   pp.bitDepth = 8;
   pp.scanSize[1] = 10;
   CHECK(sunxi_dxva_mjpeg_decode(dec, &s, 1, 0, &pp, NULL, NULL, bits, 64) == SUNXI_DXVA_UNSUPPORTED, "two scans");
   pp.scanSize[1] = 0;
   pp.quantizationTableSelector[2] = 2;
   CHECK(sunxi_dxva_mjpeg_decode(dec, &s, 1, 0, &pp, NULL, NULL, bits, 64) == SUNXI_DXVA_UNSUPPORTED, "own Cr tables");
   pp.quantizationTableSelector[2] = 0;
   pp.componentIdentifier[1] = 3; pp.componentIdentifier[2] = 2;
   CHECK(sunxi_dxva_mjpeg_decode(dec, &s, 1, 0, &pp, NULL, NULL, bits, 64) == SUNXI_DXVA_UNSUPPORTED, "scan order");
   pp.componentIdentifier[1] = 2; pp.componentIdentifier[2] = 3;
   pp.scanOffset[0] = 1;
   CHECK(sunxi_dxva_mjpeg_decode(dec, &s, 1, 0, &pp, NULL, NULL, bits, 64) == SUNXI_DXVA_ERR, "scan past the buffer");
   pp.scanOffset[0] = 0;
   pp.width = 65;
   CHECK(sunxi_dxva_mjpeg_decode(dec, &s, 1, 0, &pp, NULL, NULL, bits, 64) == SUNXI_DXVA_ERR, "larger than the decoder");
   pp.width = 64;
   SUNXI_DXVA_QMatrix_MJPEG qm;
   memset(&qm, 0, sizeof(qm));
   qm.quantvals[0][0] = 300;
   CHECK(sunxi_dxva_mjpeg_decode(dec, &s, 1, 0, &pp, &qm, NULL, bits, 64) == SUNXI_DXVA_UNSUPPORTED, "16-bit quantiser");
   qm.quantvals[0][0] = 0;
   CHECK(sunxi_dxva_mjpeg_decode(dec, &s, 1, 0, &pp, &qm, NULL, bits, 64) == SUNXI_DXVA_ERR, "zero quantiser");
   SUNXI_DXVA_HuffmanTable_MJPEG ht;
   memset(&ht, 0, sizeof(ht));
   ht.bits_dc[0][0] = 3;   /* three codes of length 1 */
   CHECK(sunxi_dxva_mjpeg_decode(dec, &s, 1, 0, &pp, NULL, &ht, bits, 64) == SUNXI_DXVA_ERR, "impossible Huffman table");
   g_quiet = 1;   /* not a real picture: the fake engine would compare it with nothing */
   const int rcK = sunxi_dxva_mjpeg_decode(dec, &s, 1, 0, &pp, NULL, NULL, bits, 64);
   g_quiet = 0;
   CHECK(rcK == SUNXI_DXVA_OK, "the Annex K picture: %d", rcK);
   sunxi_dxva_mjpeg_destroy(dec);
   FreeBo(tex.handle);
}

int main(int argc, char **argv)
{
   g_verbose = getenv("SUNXI_TEST_VERBOSE") != NULL;
   memset(&g_exp, 0, sizeof(g_exp));
   ArgumentChecks();
   for (int i = 1; i < argc; ++i) {
      const MODE inPlace = { 0, 0, 0 }, copy = { 0, 1, 0 }, iommu = { 1, 0, 0 }, full = { 1, 0, 3 };
      RunFile(argv[i], &inPlace, 0);
      RunFile(argv[i], &copy, 0);
      RunFile(argv[i], &inPlace, 1);
      RunFile(argv[i], &iommu, 0);
      RunFile(argv[i], &full, 0);
   }
   printf("%u checks, %u failures\n", g_checks, g_fail);
   return g_fail ? 1 : 0;
}
