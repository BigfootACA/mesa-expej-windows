/*
 * sunxi_dxva_vp9.c: VP9 Profile 0 DXVA decoding on the H.265 block of the
 * Allwinner A733 video engine. Contract: sunxi_dxva_vp9.h; the engine side
 * is drivers/sunxi_cedar_ve/ve_hw_vp9.h, the CPU probability side
 * sunxi_vp9_prob.h; layouts from out/ref/ve-notes/vp9-a733-programming.md.
 *
 * Per frame: the probability context (reset on key / intra-only /
 * error-resilient frames as libvpx's setup_past_independence), the
 * compressed header applied to it, packed into the engine's layout in the
 * table buffer with the tile list and the previous segment map; the
 * dequantiser and loop-filter tables and the reference sizes go to the
 * engine through the descriptor. After the frame: the engine's symbol
 * counts adapt the context (unless error-resilient / frame-parallel), the
 * segment map comes back, the context is stored when refresh_frame_context.
 * A frame the engine fails on is not adapted from.
 *
 * Buffers per decoder, sized for the largest frame (create): the table
 * buffer, the engine's neighbour scratch, the col-MV buffer (read and
 * written in place by consecutive frames), copy-mode pictures of one pitch
 * (the engine takes one pitch for all four pictures).
 *
 * Copied, with the codec parts replaced, from sunxi_dxva_mpeg12.c (MIT,
 * same tree): the BO helpers, the slots, direct / copy mode, the move to
 * contiguous memory.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_dxva_vp9.h"
#include "sunxi_vp9_prob.h"

#include "ve_hw_vp9.h"
#include "imagination/vulkan/winsys/wddm/gpu/sunxi_gpu_uapi.h"
#include "util/sunxi_trace.h"
#include "pipe/p_state.h"

extern bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle, uint64_t *size,
                                        unsigned *stride);
extern int32_t pvr_native_os_escape(uint32_t op, void *data, uint32_t size);
extern void *pvr_native_os_bo_map(uint32_t handle);
extern void pvr_native_os_sync_map(void *addr);
extern int pvr_native_os_munmap(void *addr, size_t length);

#define MAX_SLOTS 6u                    /* current, last, golden, altref, two spare */
#define MAX_DXVA_INDEX 128u
#define PAGE_BYTES 4096u
#define ALIGN_ENGINE SUNXI_VE_VP9_ADDR_ALIGN
#define BITSTREAM_MIN_BYTES (1u << 20)
#define BITSTREAM_MAX (32u << 20)
#define LOG_LIMIT 32u
#define DIRECT_ANY_PITCH 1

#define NT_DEVICE_REMOVED 0xC00002B6u
#define NT_ADAPTER_RESET 0xC01E0003u
#define NT_DEVICE_NOT_READY 0xC00000A3u
#define NT_NOT_SUPPORTED 0xC00000BBu
#define NT_REVISION_MISMATCH 0xC0000059u
#define NT_NOT_FOUND 0xC0000225u

#define PIC_DIRECT_REFUSED 2
#define PIC_SCATTER_REFUSED 3

typedef struct {
   uint32_t handle;
   uint32_t flags;
   uint8_t *map;
   uint64_t bytes;
} VBO;

typedef struct {
   int surface;
   bool own_valid;
   uint64_t last_use;
   VBO pic;
} SLOT;

struct sunxi_dxva_vp9 {
   unsigned width, height;              /* the largest frame */
   uint32_t pitch, rows, luma_bytes, frame_bytes;
   uint32_t row_bytes;          /* align16 coded width: what a texture row must hold, what a copy moves; pitch = align64 */
   VBO bitstream, table, neighbour, colmv;

   SLOT slots[MAX_SLOTS];
   uint64_t clock;
   bool copy_mode, iommu, contiguous;

   /* probability side */
   sunxi_vp9_frame_context ctx[4];
   bool have_ctx;
   bool last_was_key;
   /* the last decoded frame, for libvpx's use_prev_frame_mvs rule */
   bool have_last, last_show, last_intra_only;
   unsigned last_width, last_height;
   /* debug dump (C:\ProgramData\sunxi\vp9dump): 0 not probed, 1 on, 2 off */
   int dump;
   unsigned dump_n;
   uint8_t *segmap;                     /* the last segment map, engine format */
   uint32_t segmap_bytes;

   uint8_t *req;
   unsigned logged;
};

typedef struct sunxi_dxva_vp9 DEC;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 2, 3)))
#endif
static void Log(DEC *dec, const char *format, ...)
{
   if (dec && dec->logged >= LOG_LIMIT)
      return;
   if (dec)
      dec->logged++;
   char msg[320];
   int n = snprintf(msg, sizeof(msg), "sunxi_dxva_vp9: ");
   if (n < 0 || (size_t)n >= sizeof(msg))
      return;
   va_list ap;
   va_start(ap, format);
   vsnprintf(msg + n, sizeof(msg) - (size_t)n, format, ap);
   va_end(ap);
   sunxi_trace_write(msg);
}

static uint64_t PageUp(uint64_t v)
{
   return (v + PAGE_BYTES - 1u) & ~(uint64_t)(PAGE_BYTES - 1u);
}

static bool DeviceGone(uint32_t st)
{
   return st == NT_DEVICE_REMOVED || st == NT_ADAPTER_RESET || st == NT_DEVICE_NOT_READY ||
          st == NT_NOT_SUPPORTED || st == NT_REVISION_MISMATCH;
}

/* ---- sunxi_gpu BOs (sunxi_dxva_hevc.c) ---------------------------------------------- */

static void BoFree(VBO *bo)
{
   if (bo->handle) {
      SUNXI_GPU_ESC_BO_DESTROY r;
      if (bo->map) {
         memset(&r, 0, sizeof(r));
         r.bo_handle = bo->handle;
         (void)pvr_native_os_escape(SunxiGpuEscBoCpuUnmap, &r, (uint32_t)sizeof(r));
      }
      memset(&r, 0, sizeof(r));
      r.bo_handle = bo->handle;
      (void)pvr_native_os_escape(SunxiGpuEscBoDestroy, &r, (uint32_t)sizeof(r));
   }
   memset(bo, 0, sizeof(*bo));
}

static uint32_t EngineFlags(const DEC *dec)
{
   return dec->contiguous ? SUNXI_GPU_BO_FLAG_CONTIGUOUS | SUNXI_GPU_BO_FLAG_BELOW_4G : SUNXI_GPU_BO_FLAG_BELOW_4G;
}

static uint32_t BoCreate(VBO *bo, uint64_t bytes, uint32_t flags)
{
   memset(bo, 0, sizeof(*bo));
   SUNXI_GPU_ESC_BO_CREATE c;
   memset(&c, 0, sizeof(c));
   c.size_bytes = PageUp(bytes);
   c.flags = flags;
   uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscBoCreate, &c, (uint32_t)sizeof(c));
   if (st != 0u)
      return st;
   if (!c.bo_handle)
      return NT_NOT_FOUND;
   bo->handle = c.bo_handle;
   bo->flags = c.flags;
   bo->bytes = c.size_bytes;
   SUNXI_GPU_ESC_BO_CPU_MAP m;
   memset(&m, 0, sizeof(m));
   m.bo_handle = bo->handle;
   st = (uint32_t)pvr_native_os_escape(SunxiGpuEscBoCpuMap, &m, (uint32_t)sizeof(m));
   if (st != 0u || !m.user_va) {
      BoFree(bo);
      return st ? st : NT_NOT_FOUND;
   }
   bo->map = (uint8_t *)(uintptr_t)m.user_va;
   return 0u;
}

static void BoSync(VBO *bo)
{
   if (!bo->handle || !(bo->flags & SUNXI_GPU_BO_FLAG_CPU_CACHED))
      return;
   SUNXI_GPU_ESC_BO_SYNC r;
   memset(&r, 0, sizeof(r));
   r.bo_handle = bo->handle;
   (void)pvr_native_os_escape(SunxiGpuEscBoSync, &r, (uint32_t)sizeof(r));
}

static int NoMemory(DEC *dec, const char *what, uint64_t bytes, uint32_t st)
{
   Log(dec, "no BO for %s (%llu bytes): NTSTATUS 0x%08x\n", what, (unsigned long long)bytes, (unsigned)st);
   return DeviceGone(st) ? SUNXI_DXVA_NO_DEVICE : SUNXI_DXVA_NO_MEMORY;
}

/* ---- surfaces (sunxi_dxva_hevc.c) ------------------------------------------------------- */

typedef struct {
   uint32_t handle;
   unsigned stride;
   unsigned height;
   uint64_t base;
} SURF;

static int SurfaceInfo(const DEC *dec, unsigned index, const sunxi_dxva_surface *surfaces, unsigned surfaceCount,
                       SURF *out)
{
   memset(out, 0, sizeof(*out));
   if (index >= surfaceCount)
      return SUNXI_DXVA_ERR;
   const sunxi_dxva_surface *s = &surfaces[index];
   if (!s->resource || s->slice >= surfaceCount)
      return SUNXI_DXVA_ERR;
   const struct pipe_resource *res = s->resource;
   const uint64_t rows3 = 3ull * surfaceCount;
   if (res->height0 % rows3 != 0u)
      return SUNXI_DXVA_UNSUPPORTED;
   const uint64_t height = (uint64_t)res->height0 * 2u / rows3;
   if (height < dec->height || res->width0 < dec->width)
      return SUNXI_DXVA_UNSUPPORTED;
   uint32_t handle = 0;
   uint64_t size = 0;
   unsigned stride = 0;
   if (!pvr_native_resource_bo_info(s->resource, &handle, &size, &stride) || !handle)
      return SUNXI_DXVA_ERR;
   if (stride < res->width0 || stride > (1u << 16))
      return SUNXI_DXVA_ERR;
   const uint64_t sliceBytes = (uint64_t)stride * height * 3u / 2u;
   if (sliceBytes == 0u || s->slice >= size / sliceBytes)
      return SUNXI_DXVA_ERR;
   out->handle = handle;
   out->stride = stride;
   out->height = (unsigned)height;
   out->base = sliceBytes * s->slice;
   return SUNXI_DXVA_OK;
}

/*
 * A reference of refWidth found at pitch: the engine takes every reference's
 * rows as align(refWidth, A), A from the current frame's stride-align code
 * (one code for all, 0x51C [30:28]).
 */
static bool RefRowsFound(unsigned width, unsigned refWidth, unsigned pitch)
{
   const uint32_t code = SunxiVeHwVp9StrideAlignCode(width, pitch);
   if (code == 0xFFu)
      return false;
   const unsigned a = 8u << code;
   return ((refWidth + a - 1u) & ~(a - 1u)) == pitch;
}

static bool DirectOk(const DEC *dec, const SURF *s)
{
   if (!s->handle || (s->stride & 15u) || s->stride < dec->row_bytes || s->stride > 0xFFF0u)
      return false;
   if (!DIRECT_ANY_PITCH && s->stride != dec->pitch)
      return false;
   const uint64_t chroma = s->base + (uint64_t)s->stride * s->height;
   return dec->rows <= s->height && (s->base % ALIGN_ENGINE) == 0u && (chroma % ALIGN_ENGINE) == 0u;
}

static void CopyExtent(const DEC *dec, const SURF *s, unsigned *rows, unsigned *cols)
{
   unsigned r = dec->rows;
   if (r > s->height)
      r = s->height;
   *rows = r & ~1u;
   *cols = s->stride < dec->row_bytes ? s->stride : dec->row_bytes;
}

static int ExportPicture(DEC *dec, SLOT *slot, const SURF *t)
{
   uint8_t *dst = (uint8_t *)pvr_native_os_bo_map(t->handle);
   if (!dst)
      return SUNXI_DXVA_ERR;
   BoSync(&slot->pic);
   unsigned rows, cols;
   CopyExtent(dec, t, &rows, &cols);
   const uint8_t *src = slot->pic.map;
   uint8_t *y = dst + t->base, *uv = dst + t->base + (uint64_t)t->stride * t->height;
   for (unsigned r = 0; r < rows; ++r)
      memcpy(y + (size_t)r * t->stride, src + (size_t)r * dec->pitch, cols);
   for (unsigned r = 0; r < rows / 2u; ++r)
      memcpy(uv + (size_t)r * t->stride, src + dec->luma_bytes + (size_t)r * dec->pitch, cols);
   pvr_native_os_sync_map(dst);
   pvr_native_os_munmap(dst, 0);
   return SUNXI_DXVA_OK;
}

static void ImportPicture(DEC *dec, SLOT *slot, const SURF *t)
{
   uint8_t *src = (uint8_t *)pvr_native_os_bo_map(t->handle);
   if (!src)
      return;
   pvr_native_os_sync_map(src);
   unsigned rows, cols;
   CopyExtent(dec, t, &rows, &cols);
   uint8_t *dst = slot->pic.map;
   const uint8_t *y = src + t->base, *uv = src + t->base + (uint64_t)t->stride * t->height;
   for (unsigned r = 0; r < rows; ++r)
      memcpy(dst + (size_t)r * dec->pitch, y + (size_t)r * t->stride, cols);
   for (unsigned r = 0; r < rows / 2u; ++r)
      memcpy(dst + dec->luma_bytes + (size_t)r * dec->pitch, uv + (size_t)r * t->stride, cols);
   pvr_native_os_munmap(src, 0);
   BoSync(&slot->pic);
   slot->own_valid = true;
}

/* ---- pictures, slots (sunxi_dxva_mpeg12.c) ---------------------------------------------- */

static int EnsurePic(DEC *dec, SLOT *slot)
{
   if (slot->pic.handle)
      return SUNXI_DXVA_OK;
   uint32_t st = BoCreate(&slot->pic, dec->frame_bytes, EngineFlags(dec) | SUNXI_GPU_BO_FLAG_CPU_CACHED);
   if (st && !DeviceGone(st))
      st = BoCreate(&slot->pic, dec->frame_bytes, EngineFlags(dec));
   if (st)
      return NoMemory(dec, "a picture", dec->frame_bytes, st);
   slot->own_valid = false;
   return SUNXI_DXVA_OK;
}

static int MakeContiguous(DEC *dec, VBO *bo, const char *what)
{
   if (!bo->handle || (bo->flags & SUNXI_GPU_BO_FLAG_CONTIGUOUS))
      return SUNXI_DXVA_OK;
   VBO n;
   const uint32_t base = SUNXI_GPU_BO_FLAG_CONTIGUOUS | SUNXI_GPU_BO_FLAG_BELOW_4G;
   uint32_t st = BoCreate(&n, bo->bytes, base | (bo->flags & SUNXI_GPU_BO_FLAG_CPU_CACHED));
   if (st && !DeviceGone(st) && (bo->flags & SUNXI_GPU_BO_FLAG_CPU_CACHED))
      st = BoCreate(&n, bo->bytes, base);
   if (st)
      return NoMemory(dec, what, bo->bytes, st);
   BoSync(bo);
   memcpy(n.map, bo->map, (size_t)bo->bytes);
   BoSync(&n);
   BoFree(bo);
   *bo = n;
   return SUNXI_DXVA_OK;
}

static int FindSlot(const DEC *dec, unsigned surface)
{
   for (int i = 0; i < (int)MAX_SLOTS; ++i)
      if (dec->slots[i].surface == (int)surface)
         return i;
   return -1;
}

static int TakeSlot(const DEC *dec, const bool *need)
{
   int best = -1;
   for (int i = 0; i < (int)MAX_SLOTS; ++i) {
      if (need[i])
         continue;
      if (dec->slots[i].surface < 0)
         return i;
      if (best < 0 || dec->slots[i].last_use < dec->slots[best].last_use)
         best = i;
   }
   return best;
}

/* ---- buffers of the decoder --------------------------------------------------------------- */

static void FreeBuffers(DEC *dec)
{
   for (unsigned i = 0; i < MAX_SLOTS; ++i) {
      BoFree(&dec->slots[i].pic);
      memset(&dec->slots[i], 0, sizeof(dec->slots[i]));
      dec->slots[i].surface = -1;
   }
   BoFree(&dec->bitstream);
   BoFree(&dec->table);
   BoFree(&dec->neighbour);
   BoFree(&dec->colmv);
}

static int AllocBuffers(DEC *dec)
{
   struct {
      VBO *bo;
      uint64_t bytes;
      const char *what;
   } list[4] = {
      { &dec->bitstream, BITSTREAM_MIN_BYTES, "the bitstream" },
      { &dec->table, SunxiVeHwVp9TableBytes(dec->width, dec->height), "the table buffer" },
      { &dec->neighbour, SUNXI_VE_VP9_NEIGHBOUR_BYTES, "the neighbour buffer" },
      { &dec->colmv, SunxiVeHwVp9ColMvBytes(dec->width, dec->height), "the col-MV buffer" },
   };
   for (unsigned i = 0; i < 4; ++i) {
      uint32_t flags = EngineFlags(dec);
      if (list[i].bo == &dec->table)
         flags |= SUNXI_GPU_BO_FLAG_CPU_CACHED;   /* read back every frame */
      uint32_t st = BoCreate(list[i].bo, list[i].bytes, flags);
      if (st && !DeviceGone(st) && (flags & SUNXI_GPU_BO_FLAG_CPU_CACHED))
         st = BoCreate(list[i].bo, list[i].bytes, EngineFlags(dec));
      if (st)
         return NoMemory(dec, list[i].what, list[i].bytes, st);
      memset(list[i].bo->map, 0, (size_t)list[i].bo->bytes);
      BoSync(list[i].bo);
   }
   return SUNXI_DXVA_OK;
}

static int MigrateToContiguous(DEC *dec)
{
   dec->contiguous = true;
   Log(dec, "the kernel refused IOMMU-mapped buffers: moving the decoder's buffers into contiguous memory\n");
   int rc = MakeContiguous(dec, &dec->bitstream, "the bitstream");
   if (!rc)
      rc = MakeContiguous(dec, &dec->table, "the table buffer");
   if (!rc)
      rc = MakeContiguous(dec, &dec->neighbour, "the neighbour buffer");
   if (!rc)
      rc = MakeContiguous(dec, &dec->colmv, "the col-MV buffer");
   for (unsigned i = 0; !rc && i < MAX_SLOTS; ++i)
      rc = MakeContiguous(dec, &dec->slots[i].pic, "a picture");
   return rc;
}

/* ---- the engine's table layouts (notes §3.1-3.3) ------------------------------------------ */

static void Put(uint8_t *t, uint32_t off, const uint8_t *src, size_t n)
{
   memcpy(t + off, src, n);
}

/* VP9_ENTROPY: the context in the engine's layout; bytes LSB first within words, unused bytes 0. */
static void PackProbs(uint8_t *t, const sunxi_vp9_frame_context *fc, const DXVA_segmentation_VP9 *seg)
{
   memset(t, 0, SUNXI_VE_VP9_PROBS_BYTES);
   t[0x000] = fc->tx_probs.p8x8[0][0];
   t[0x001] = fc->tx_probs.p8x8[1][0];
   for (unsigned c = 0; c < 2; ++c) {
      Put(t, 0x004 + 4 * c, fc->tx_probs.p16x16[c], 2);
      Put(t, 0x00C + 4 * c, fc->tx_probs.p32x32[c], 3);
   }
   uint32_t w = 0;
   for (unsigned tx = 0; tx < 4; ++tx)
      for (unsigned p = 0; p < 2; ++p)
         for (unsigned r = 0; r < 2; ++r)
            for (unsigned b = 0; b < 6; ++b)
               for (unsigned c = 0; c < 6; ++c, ++w)
                  Put(t, 0x014 + 4 * w, fc->coef_probs[tx][p][r][b][c], 3);
   Put(t, 0x914, fc->skip_probs, 3);
   for (unsigned c = 0; c < 7; ++c)
      Put(t, 0x918 + 4 * c, fc->inter_mode_probs[c], 3);
   for (unsigned c = 0; c < 4; ++c)
      Put(t, 0x934 + 4 * c, fc->switchable_interp_prob[c], 2);
   Put(t, 0x944, fc->intra_inter_prob, 4);
   Put(t, 0x948, fc->comp_inter_prob, 5);
   Put(t, 0x950, fc->comp_ref_prob, 5);
   for (unsigned c = 0; c < 5; ++c)
      Put(t, 0x958 + 4 * c, fc->single_ref_prob[c], 2);
   for (unsigned g = 0; g < 4; ++g)
      Put(t, 0x970 + 16 * g, fc->y_mode_prob[g], 9);
   for (unsigned m = 0; m < 10; ++m)
      Put(t, 0x9B0 + 16 * m, fc->uv_mode_prob[m], 9);
   for (unsigned c = 0; c < 16; ++c)
      Put(t, 0xA50 + 4 * c, fc->partition_prob[c], 3);
   Put(t, 0xA90, fc->nmvc.joints, 3);
   for (unsigned k = 0; k < 2; ++k) {
      /* the column component (comps[1]) first, at 0xA94; the row one (comps[0]) at 0xAC4 */
      const sunxi_vp9_mv_component *m = &fc->nmvc.comps[1 - k];
      const uint32_t o = k ? 0xAC4u : 0xA94u;
      t[o + 0] = m->sign;
      t[o + 1] = m->class0[0];
      t[o + 2] = m->class0_hp;
      t[o + 3] = m->hp;
      Put(t, o + 0x04, m->class0_fp[0], 3);
      Put(t, o + 0x08, m->class0_fp[1], 3);
      Put(t, o + 0x0C, m->classes, 10);
      Put(t, o + 0x1C, m->bits, 10);
      Put(t, o + 0x28, m->fp, 3);
   }
   Put(t, 0xAF0, seg->tree_probs, 7);
   Put(t, 0xAF8, seg->pred_probs, 3);
}

static unsigned Rd32(const uint8_t *p)
{
   uint32_t v;
   memcpy(&v, p, 4);
   return v;
}

/* VP9_COUNTS (engine layout) into libvpx's FRAME_COUNTS. */
static void ReadCounts(const uint8_t *h, sunxi_vp9_counts *c)
{
   memset(c, 0, sizeof(*c));
   unsigned i = 0;
#define NEXT() Rd32(h + 4 * i++)
   for (unsigned a = 0; a < 2; ++a) for (unsigned b = 0; b < 2; ++b) c->tx.p8x8[a][b] = NEXT();
   for (unsigned a = 0; a < 2; ++a) for (unsigned b = 0; b < 3; ++b) c->tx.p16x16[a][b] = NEXT();
   for (unsigned a = 0; a < 2; ++a) for (unsigned b = 0; b < 4; ++b) c->tx.p32x32[a][b] = NEXT();
   unsigned *e = &c->eob_branch[0][0][0][0][0];
   for (unsigned k = 0; k < 4 * 2 * 2 * 6 * 6; ++k) e[k] = NEXT();
   unsigned *cf = &c->coef[0][0][0][0][0][0];
   for (unsigned k = 0; k < 4 * 2 * 2 * 6 * 6 * 4; ++k) cf[k] = NEXT();
   for (unsigned a = 0; a < 3; ++a) for (unsigned b = 0; b < 2; ++b) c->skip[a][b] = NEXT();
   for (unsigned a = 0; a < 7; ++a) for (unsigned b = 0; b < 4; ++b) c->inter_mode[a][b] = NEXT();
   for (unsigned a = 0; a < 4; ++a) for (unsigned b = 0; b < 3; ++b) c->switchable_interp[a][b] = NEXT();
   for (unsigned a = 0; a < 4; ++a) for (unsigned b = 0; b < 2; ++b) c->intra_inter[a][b] = NEXT();
   for (unsigned a = 0; a < 5; ++a) for (unsigned b = 0; b < 2; ++b) c->comp_inter[a][b] = NEXT();
   for (unsigned a = 0; a < 5; ++a) for (unsigned b = 0; b < 2; ++b) c->comp_ref[a][b] = NEXT();
   for (unsigned a = 0; a < 5; ++a) for (unsigned b = 0; b < 2; ++b) for (unsigned d = 0; d < 2; ++d) c->single_ref[a][b][d] = NEXT();
   for (unsigned a = 0; a < 4; ++a) for (unsigned b = 0; b < 10; ++b) c->y_mode[a][b] = NEXT();
   for (unsigned a = 0; a < 10; ++a) for (unsigned b = 0; b < 10; ++b) c->uv_mode[a][b] = NEXT();
   for (unsigned a = 0; a < 16; ++a) for (unsigned b = 0; b < 4; ++b) c->partition[a][b] = NEXT();
   for (unsigned a = 0; a < 4; ++a) c->mv.joints[a] = NEXT();
   for (unsigned k = 0; k < 2; ++k) {
      sunxi_vp9_mv_component_counts *m = &c->mv.comps[1 - k];   /* columns first */
      for (unsigned a = 0; a < 2; ++a) m->sign[a] = NEXT();
      for (unsigned a = 0; a < 2; ++a) m->class0[a] = NEXT();
      for (unsigned a = 0; a < 2; ++a) m->class0_hp[a] = NEXT();
      for (unsigned a = 0; a < 2; ++a) m->hp[a] = NEXT();
      for (unsigned a = 0; a < 11; ++a) m->classes[a] = NEXT();
      for (unsigned a = 0; a < 10; ++a) for (unsigned b = 0; b < 2; ++b) m->bits[a][b] = NEXT();
      for (unsigned a = 0; a < 2; ++a) for (unsigned b = 0; b < 4; ++b) m->class0_fp[a][b] = NEXT();
      for (unsigned a = 0; a < 4; ++a) m->fp[a] = NEXT();
   }
#undef NEXT
}

/* The tile list: tiles 1..N-1 in raster order (notes §3.1). */
static void PackTiles(uint8_t *t, unsigned width, unsigned height, unsigned log2Cols, unsigned log2Rows)
{
   const unsigned miCols = (width + 7u) / 8u, miRows = (height + 7u) / 8u;
   const unsigned cols = 1u << log2Cols, rows = 1u << log2Rows;
   memset(t, 0, 16u * cols * rows);
   for (unsigned r = 0; r < rows; ++r) {
      for (unsigned c = 0; c < cols; ++c) {
         const unsigned idx = (r << log2Cols) + c;
         if (idx == 0)
            continue;
         const unsigned c0 = SunxiVeHwVp9TileOffset(c, miCols, log2Cols), c1 = SunxiVeHwVp9TileOffset(c + 1, miCols, log2Cols);
         const unsigned r0 = SunxiVeHwVp9TileOffset(r, miRows, log2Rows), r1 = SunxiVeHwVp9TileOffset(r + 1, miRows, log2Rows);
         const uint32_t start = ((c0 / 8u) & 0x1FFu) | (((r0 / 8u) & 0x1FFu) << 16) | ((c0 == c1 || r0 == r1) ? (1u << 31) : 0u);
         const uint32_t end = (((c1 ? c1 - 1u : 0u) / 8u) & 0x1FFu) | ((((r1 ? r1 - 1u : 0u) / 8u) & 0x1FFu) << 16);
         memcpy(t + 16u * (idx - 1u) + 8u, &start, 4);
         memcpy(t + 16u * (idx - 1u) + 12u, &end, 4);
      }
   }
}

/* ---- one frame ------------------------------------------------------------------------------ */

typedef struct {
   unsigned cur;
   int ref[3];                  /* last, golden, altref surfaces; -1: none */
   int slot[4];                 /* current, last, golden, altref */
   bool direct;
   SURF surf[4];
   SUNXI_VE_VP9_PARAMS v;
   uint32_t header_bytes;
} PIC;

static int AssignSlots(DEC *dec, PIC *pic)
{
   bool need[MAX_SLOTS];
   memset(need, 0, sizeof(need));
   for (int k = 0; k < 3; ++k) {
      pic->slot[k + 1] = pic->ref[k] >= 0 ? FindSlot(dec, (unsigned)pic->ref[k]) : -1;
      if (pic->slot[k + 1] >= 0)
         need[pic->slot[k + 1]] = true;
   }
   for (int k = 0; k < 3; ++k) {
      if (pic->ref[k] < 0 || pic->slot[k + 1] >= 0)
         continue;
      int s = FindSlot(dec, (unsigned)pic->ref[k]);   /* refs often share a picture */
      if (s < 0) {
         s = TakeSlot(dec, need);
         if (s < 0)
            return SUNXI_DXVA_ERR;
         dec->slots[s].surface = pic->ref[k];
         dec->slots[s].own_valid = false;
      }
      need[s] = true;
      pic->slot[k + 1] = s;
   }
   int s = FindSlot(dec, pic->cur);
   if (s < 0 || need[s])
      s = TakeSlot(dec, need);
   if (s < 0)
      return SUNXI_DXVA_ERR;
   dec->slots[s].surface = (int)pic->cur;
   dec->slots[s].own_valid = false;
   pic->slot[0] = s;
   return SUNXI_DXVA_OK;
}

static int PrepareCopyMode(DEC *dec, PIC *pic, const sunxi_dxva_surface *surfaces, unsigned count)
{
   if (!dec->copy_mode)
      Log(dec, "copy mode: frames are decoded into own buffers of pitch %u and copied\n", dec->pitch);
   dec->copy_mode = true;
   pic->direct = false;
   for (int k = 0; k < 4; ++k) {
      if (pic->slot[k] < 0)
         continue;
      SLOT *slot = &dec->slots[pic->slot[k]];
      const bool wasValid = slot->own_valid;
      const int rc = EnsurePic(dec, slot);
      if (rc)
         return rc;
      slot->own_valid = wasValid && slot->pic.handle;
      if (k > 0 && !slot->own_valid) {
         SURF t;
         if (SurfaceInfo(dec, (unsigned)slot->surface, surfaces, count, &t) == SUNXI_DXVA_OK)
            ImportPicture(dec, slot, &t);
      }
   }
   return SUNXI_DXVA_OK;
}

static int DecodeFrame(DEC *dec, PIC *pic, size_t bytes)
{
   SUNXI_GPU_ESC_ACCEL_VE_VP9 *req = (SUNXI_GPU_ESC_ACCEL_VE_VP9 *)dec->req;
   SUNXI_VE_VP9_DESC *d = (SUNXI_VE_VP9_DESC *)(req + 1);
   memset(dec->req, 0, sizeof(*req) + sizeof(*d));
   req->desc_abi = SUNXI_VE_VP9_DESC_ABI;
   req->desc_bytes = (uint32_t)sizeof(*d);
   req->bitstream_bo = dec->bitstream.handle;
   req->table_bo = dec->table.handle;
   req->neighbour_bo = dec->neighbour.handle;
   req->col_mv_bo = dec->colmv.handle;
   d->BitstreamBytes = (uint32_t)bytes;
   d->HeaderBytes = pic->header_bytes;
   d->Pitch = pic->direct ? pic->surf[0].stride : dec->pitch;
   d->Vp9 = pic->v;
   for (int k = 0; k < 4; ++k) {
      SUNXI_VE_VP9_FRAME *f = &d->Vp9.Frames[k];
      memset(f, 0, sizeof(*f));
      if (pic->slot[k] < 0)
         continue;
      if (pic->direct) {
         req->picture_bo[k] = pic->surf[k].handle;
         f->LumaPhys = pic->surf[k].base;
         f->ChromaPhys = pic->surf[k].base + (uint64_t)pic->surf[k].stride * pic->surf[k].height;
      } else {
         req->picture_bo[k] = dec->slots[pic->slot[k]].pic.handle;
         f->LumaPhys = 0;
         f->ChromaPhys = dec->luma_bytes;
      }
   }
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelVeVp9, dec->req,
                                                      (uint32_t)(sizeof(*req) + sizeof(*d)));
   if (DeviceGone(st)) {
      Log(dec, "video engine escape: NTSTATUS 0x%08x\n", (unsigned)st);
      return SUNXI_DXVA_NO_DEVICE;
   }
   const bool memoryRefused = st != 0u || req->check == SunxiVeSliceAddressAbove4G ||
                              req->check == SunxiVeSliceBadAlignment || (req->check == 0u && !req->fits);
   if (pic->direct && memoryRefused) {
      Log(dec, "the kernel refused the textures (NTSTATUS 0x%08x, check %u, fits %u): decoding into own buffers\n",
          (unsigned)st, req->check, req->fits);
      return PIC_DIRECT_REFUSED;
   }
   if (memoryRefused && !dec->contiguous) {
      Log(dec, "frame refused with IOMMU-mapped buffers (NTSTATUS 0x%08x, check %u, fits %u)\n", (unsigned)st,
          req->check, req->fits);
      return PIC_SCATTER_REFUSED;
   }
   if (st != 0u || req->check != 0u || !req->fits) {
      Log(dec, "frame refused: NTSTATUS 0x%08x, check %u, fits %u\n", (unsigned)st, req->check, req->fits);
      return SUNXI_DXVA_ERR;
   }
   if ((req->irq_status & SUNXI_VE_HEVC_STAT_INT_MASK) != SUNXI_VE_HEVC_STAT_SUCCESS) {
      Log(dec, "engine status 0x%x\n", req->irq_status);
      return SUNXI_DXVA_ERR;
   }
   return SUNXI_DXVA_OK;
}

static int Clamp(int v, int lo, int hi)
{
   return v < lo ? lo : (v > hi ? hi : v);
}

/* A surface index of a DXVA picture entry; -1: none. */
static int Entry(const DXVA_PicEntry_VPx *e, unsigned count)
{
   if (e->bPicEntry == 0xFF || e->Index7Bits >= count)
      return -1;
   return (int)e->Index7Bits;
}

/* Engine parameters from DXVA's (the compressed-header results filled in by the caller). */
static int MakeParams(DEC *dec, const DXVA_PicParams_VP9 *pp, unsigned count, PIC *pic)
{
   SUNXI_VE_VP9_PARAMS *v = &pic->v;
   const DXVA_segmentation_VP9 *seg = &pp->stVP9Segments;
   const bool intra = pp->frame_type == 0 || pp->intra_only;
   v->Width = (uint16_t)pp->width;
   v->Height = (uint16_t)pp->height;
   v->Intra = intra;
   v->SignBias[0] = pp->ref_frame_sign_bias[1] != 0;
   v->SignBias[1] = pp->ref_frame_sign_bias[2] != 0;
   v->SignBias[2] = pp->ref_frame_sign_bias[3] != 0;
   v->AllowHighPrecisionMv = pp->allow_high_precision_mv;
   /* Windows' VP9 decoder MFT sends libvpx's INTERP_FILTER enum (0 regular, 1 smooth, 2 sharp,
    * 3 bilinear, 4 switchable), which is what the engine wants: A7Z 2026-12-14, vp9-main frame 23
    * (raw literal 1 = regular) arrived as 0. Mapping it as the raw literal swapped smooth and regular. */
   if (pp->interp_filter > 4)
      return SUNXI_DXVA_ERR;
   v->InterpFilter = pp->interp_filter;
   if (pp->filter_level < 0 || pp->sharpness_level < 0 || pp->sharpness_level > 7 || pp->base_qindex < 0 ||
       pp->base_qindex > 255)
      return SUNXI_DXVA_ERR;
   v->LoopFilter = pp->filter_level != 0;
   v->Sharpness = (uint8_t)pp->sharpness_level;
   v->Lossless = pp->base_qindex == 0 && pp->y_dc_delta_q == 0 && pp->uv_dc_delta_q == 0 && pp->uv_ac_delta_q == 0;
   v->SegEnabled = seg->enabled;
   v->SegUpdateMap = seg->enabled && seg->update_map;
   v->SegTemporalUpdate = seg->enabled && seg->temporal_update;
   /* libvpx's rule (vp9_decodeframe.c), not the host's use_prev_in_find_mv_refs alone: the engine
    * keeps the last decoded frame's MVs in one in-place col-MV buffer, and an error-resilient or
    * after-key frame that still reads it predicts from stale MVs. */
   v->UsePrevFrameMvs = !intra && !pp->error_resilient_mode && dec->have_last && pp->width == dec->last_width &&
                        pp->height == dec->last_height && !dec->last_intra_only && dec->last_show && !dec->last_was_key;
   v->Counts = !pp->error_resilient_mode && !pp->frame_parallel_decoding_mode;
   uint32_t minCols, maxCols;
   SunxiVeHwVp9TileColsRange(pp->width, &minCols, &maxCols);
   if (pp->log2_tile_cols < minCols || pp->log2_tile_cols > maxCols || pp->log2_tile_rows > 2)
      return SUNXI_DXVA_ERR;
   v->Log2TileCols = pp->log2_tile_cols;
   v->Log2TileRows = pp->log2_tile_rows;

   /* segments (libvpx vp9_get_qindex / setup_segmentation_dequant / vp9_loop_filter_frame_init) */
   const int filter = Clamp(pp->filter_level, 0, 63);
   const int scale = 1 << (filter >> 5);
   for (unsigned s = 0; s < 8; ++s) {
      const unsigned mask = seg->enabled ? seg->feature_mask[s] : 0u;
      int q = pp->base_qindex;
      if (mask & 1u)
         q = seg->abs_delta ? seg->feature_data[s][0] : pp->base_qindex + seg->feature_data[s][0];
      q = Clamp(q, 0, 255);
      v->Dequant[0][s][0] = (uint16_t)sunxi_vp9_dc_quant(q, pp->y_dc_delta_q);
      v->Dequant[0][s][1] = (uint16_t)sunxi_vp9_ac_quant(q, 0);
      v->Dequant[1][s][0] = (uint16_t)sunxi_vp9_dc_quant(q, pp->uv_dc_delta_q);
      v->Dequant[1][s][1] = (uint16_t)sunxi_vp9_ac_quant(q, pp->uv_ac_delta_q);
      int lvl = filter;
      if (mask & 2u)
         lvl = Clamp(seg->abs_delta ? seg->feature_data[s][1] : filter + seg->feature_data[s][1], 0, 63);
      if (!pp->mode_ref_delta_enabled) {
         memset(v->LoopFilterLevel[s], lvl, sizeof(v->LoopFilterLevel[s]));
      } else {
         v->LoopFilterLevel[s][0][0] = (uint8_t)Clamp(lvl + pp->ref_deltas[0] * scale, 0, 63);
         v->LoopFilterLevel[s][0][1] = v->LoopFilterLevel[s][0][0];
         for (unsigned r = 1; r < 4; ++r)
            for (unsigned m = 0; m < 2; ++m)
               v->LoopFilterLevel[s][r][m] =
                  (uint8_t)Clamp(lvl + pp->ref_deltas[r] * scale + pp->mode_deltas[m] * scale, 0, 63);
      }
      if (mask & 4u)
         v->SegRefEnabled |= (uint8_t)(1u << s);
      if (mask & 8u)
         v->SegSkipEnabled |= (uint8_t)(1u << s);
      v->SegRefData[s] = (uint8_t)Clamp(seg->feature_data[s][2], 0, 3);
   }

   /* references: the surfaces and, through ref_frame_map, their coded sizes */
   pic->ref[0] = pic->ref[1] = pic->ref[2] = -1;
   if (!intra) {
      for (unsigned i = 0; i < 3; ++i) {
         const int s = Entry(&pp->frame_refs[i], count);
         if (s < 0 || s == (int)pic->cur) {
            Log(dec, "inter frame without reference %u (entry 0x%02x)\n", i, pp->frame_refs[i].bPicEntry);
            return SUNXI_DXVA_ERR;
         }
         unsigned w = 0, h = 0;
         for (unsigned j = 0; j < 8; ++j) {
            if (Entry(&pp->ref_frame_map[j], count) == s) {
               w = pp->ref_frame_coded_width[j];
               h = pp->ref_frame_coded_height[j];
               break;
            }
         }
         if (w == 0 || h == 0 || w > dec->width || h > dec->height) {
            Log(dec, "reference %u (surface %d) without a usable size (%ux%u)\n", i, s, w, h);
            return SUNXI_DXVA_ERR;
         }
         pic->ref[i] = s;
         v->RefWidth[i] = (uint16_t)w;
         v->RefHeight[i] = (uint16_t)h;
      }
   }
   return SUNXI_DXVA_OK;
}

/*
 * Debug dump for board comparisons against libvpx: with the directory C:\ProgramData\sunxi\vp9dump
 * (SUNXI_VP9_DUMP on the host test) present, frames.txt gets one line per decoded frame (header
 * flags, the host's use_prev_in_find_mv_refs next to ours) and, for frames with counts, NNN.bin the
 * engine's VP9_COUNTS area as read back. Probed once per decoder.
 */
#if defined(_WIN32) && defined(MESA_DEBUG) && MESA_DEBUG
#define VP9_DUMP_DIR "C:\\ProgramData\\sunxi\\vp9dump\\"
#endif

static FILE *DumpOpen(const char *name, const char *mode)
{
#if defined(_WIN32) && !defined(VP9_DUMP_DIR)
   (void)name;
   (void)mode;
   return NULL;
#else
   char path[260];
#ifdef VP9_DUMP_DIR
   const char *dir = VP9_DUMP_DIR;
#else
   const char *dir = getenv("SUNXI_VP9_DUMP");
   if (!dir)
      return NULL;
#endif
   int n = snprintf(path, sizeof(path), "%s%s", dir, name);
   if (n < 0 || (size_t)n >= sizeof(path))
      return NULL;
   return fopen(path, mode);
#endif
}

static void DumpFrame(DEC *dec, const DXVA_PicParams_VP9 *pp, const SUNXI_VE_VP9_PARAMS *v, const uint8_t *counts)
{
   if (dec->dump == 0) {
      FILE *f = DumpOpen("frames.txt", "a");
      dec->dump = f ? 1 : 2;
      if (f)
         fclose(f);
   }
   if (dec->dump != 1)
      return;
   const unsigned n = dec->dump_n++;
   FILE *f = DumpOpen("frames.txt", "a");
   if (f) {
      fprintf(f,
              "%03u %ux%u type %u intra_only %u show %u er %u fp %u refresh %u idx %u reset %u filter %u hp %u "
              "host_prev %u ours_prev %u counts %u refmode %u tx %u\n",
              n, pp->width, pp->height, pp->frame_type, pp->intra_only, pp->show_frame, pp->error_resilient_mode,
              pp->frame_parallel_decoding_mode, pp->refresh_frame_context, pp->frame_context_idx,
              pp->reset_frame_context, v->InterpFilter, v->AllowHighPrecisionMv, pp->use_prev_in_find_mv_refs,
              v->UsePrevFrameMvs, v->Counts, v->ReferenceMode, v->TxMode);
      fclose(f);
   }
   if (!v->Counts || !counts)
      return;
   char name[16];
   snprintf(name, sizeof(name), "%03u.bin", n);
   f = DumpOpen(name, "wb");
   if (f) {
      /* the counts and everything after them up to the segment ids (the engine writes past VP9_COUNTS) */
      fwrite(counts, 1, SUNXI_VE_VP9_TABLE_SEGMENT_IDS - SUNXI_VE_VP9_TABLE_COUNTS, f);
      fclose(f);
   }
}

int sunxi_dxva_vp9_decode(sunxi_dxva_vp9 *dec,
                          const sunxi_dxva_surface *surfaces, unsigned surface_count,
                          const DXVA_PicParams_VP9 *pp,
                          const DXVA_Slice_VPx_Short *slices, unsigned slice_count,
                          const uint8_t *bitstream, size_t bitstream_bytes)
{
   if (!dec || !surfaces || !pp || !slices || slice_count == 0u || !bitstream || bitstream_bytes == 0u)
      return SUNXI_DXVA_ERR;
   if (surface_count == 0u || surface_count > MAX_DXVA_INDEX)
      return SUNXI_DXVA_ERR;
   const int curSurface = Entry(&pp->CurrPic, surface_count);
   if (curSurface < 0)
      return SUNXI_DXVA_ERR;
   if (pp->profile != 0 || pp->BitDepthMinus8Luma != 0 || pp->BitDepthMinus8Chroma != 0 || !pp->subsampling_x ||
       !pp->subsampling_y || pp->extra_plane) {
      Log(dec, "profile %u, %u-bit, subsampling %u/%u not supported\n", (unsigned)pp->profile,
          8u + pp->BitDepthMinus8Luma, (unsigned)pp->subsampling_x, (unsigned)pp->subsampling_y);
      return SUNXI_DXVA_UNSUPPORTED;
   }
   if (pp->width < 8u || pp->height < 8u || pp->width > dec->width || pp->height > dec->height)
      return pp->width > SUNXI_VE_VP9_MAX_WIDTH || pp->height > SUNXI_VE_VP9_MAX_HEIGHT ? SUNXI_DXVA_UNSUPPORTED
                                                                                         : SUNXI_DXVA_ERR;

   /* the frame: the slice entries' bytes one after the other */
   size_t total = 0;
   for (unsigned k = 0; k < slice_count; ++k) {
      const size_t loc = slices[k].BSNALunitDataLocation, n = slices[k].SliceBytesInBuffer;
      if (slices[k].wBadSliceChopping != 0 || loc > bitstream_bytes || n > bitstream_bytes - loc)
         return SUNXI_DXVA_ERR;
      total += n;
   }
   const size_t hdr = (size_t)pp->uncompressed_header_size_byte_aligned + pp->first_partition_size;
   if (total > BITSTREAM_MAX)
      return SUNXI_DXVA_UNSUPPORTED;
   if (pp->first_partition_size == 0u || hdr >= total) {
      Log(dec, "headers (%u + %u bytes) do not fit the frame (%zu bytes)\n", pp->uncompressed_header_size_byte_aligned,
          pp->first_partition_size, total);
      return SUNXI_DXVA_ERR;
   }
   if (total + 2u * SUNXI_VE_VP9_BITSTREAM_TAIL > dec->bitstream.bytes) {
      BoFree(&dec->bitstream);
      const uint64_t want = PageUp(total + 2u * SUNXI_VE_VP9_BITSTREAM_TAIL + (total >> 2));
      const uint32_t st = BoCreate(&dec->bitstream, want, EngineFlags(dec));
      if (st)
         return NoMemory(dec, "the bitstream", want, st);
   }
   size_t at = 0;
   for (unsigned k = 0; k < slice_count; ++k) {
      memcpy(dec->bitstream.map + at, bitstream + slices[k].BSNALunitDataLocation, slices[k].SliceBytesInBuffer);
      at += slices[k].SliceBytesInBuffer;
   }
   memset(dec->bitstream.map + at, 0, 2u * SUNXI_VE_VP9_BITSTREAM_TAIL);
   const uint8_t *frame = dec->bitstream.map;

   PIC pic;
   memset(&pic, 0, sizeof(pic));
   pic.cur = (unsigned)curSurface;
   pic.header_bytes = (uint32_t)hdr;
   int rc = MakeParams(dec, pp, surface_count, &pic);
   if (rc)
      return rc;
   SUNXI_VE_VP9_PARAMS *v = &pic.v;
   const bool key = pp->frame_type == 0, intra = v->Intra;

   /* probability context (libvpx setup_past_independence / frame_context_idx handling) */
   unsigned idx = pp->frame_context_idx;
   if (intra || pp->error_resilient_mode) {
      sunxi_vp9_frame_context def;
      sunxi_vp9_default_context(&def);
      if (key || pp->error_resilient_mode || pp->reset_frame_context == 3) {
         for (unsigned i = 0; i < 4; ++i)
            dec->ctx[i] = def;
      } else if (pp->reset_frame_context == 2) {
         dec->ctx[idx] = def;
      }
      idx = 0;
      dec->have_ctx = true;
      memset(dec->segmap, 0, dec->segmap_bytes);
   }
   if (!dec->have_ctx) {
      Log(dec, "inter frame before any key frame\n");
      return SUNXI_DXVA_ERR;
   }
   sunxi_vp9_frame_context fc = dec->ctx[idx];
   const sunxi_vp9_header_info info = {
      intra, v->Lossless, v->InterpFilter == SUNXI_VP9_SWITCHABLE, v->AllowHighPrecisionMv,
      v->SignBias[1] != v->SignBias[0] || v->SignBias[2] != v->SignBias[0],
   };
   uint8_t txMode = 0, refMode = 0;
   if (sunxi_vp9_read_compressed_header(&fc, &info, frame + pp->uncompressed_header_size_byte_aligned,
                                        pp->first_partition_size, &txMode, &refMode)) {
      Log(dec, "compressed header does not parse (%u bytes)\n", pp->first_partition_size);
      return SUNXI_DXVA_ERR;
   }
   v->TxMode = txMode;
   v->ReferenceMode = intra ? 0u : refMode;

   /* direct or copy mode */
   rc = SurfaceInfo(dec, pic.cur, surfaces, surface_count, &pic.surf[0]);
   if (rc)
      return rc;
   rc = AssignSlots(dec, &pic);
   if (rc)
      return rc;
   /* In place only at a pitch the engine can find reference rows at (SunxiVeHwVp9StrideAlignCode); refs of other sizes too. */
   pic.direct = !dec->copy_mode && DirectOk(dec, &pic.surf[0]) &&
                SunxiVeHwVp9StrideAlignCode(v->Width, pic.surf[0].stride) != 0xFFu;
   for (int k = 0; pic.direct && k < 3; ++k) {
      if (pic.ref[k] < 0)
         continue;
      pic.direct = SurfaceInfo(dec, (unsigned)pic.ref[k], surfaces, surface_count, &pic.surf[k + 1]) == SUNXI_DXVA_OK &&
                   DirectOk(dec, &pic.surf[k + 1]) && pic.surf[k + 1].stride == pic.surf[0].stride &&
                   RefRowsFound(v->Width, v->RefWidth[k], pic.surf[0].stride);
   }
   if (!pic.direct) {
      rc = PrepareCopyMode(dec, &pic, surfaces, surface_count);
      if (rc)
         return rc;
   }

   /* the table buffer: tiles, probabilities, counts cleared, the last segment map */
   const uint32_t segBytes = SunxiVeHwVp9TableBytes(pp->width, pp->height) - SUNXI_VE_VP9_TABLE_SEGMENT_IDS;
   for (int attempt = 0; attempt < 3; ++attempt) {
      uint8_t *t = dec->table.map;
      PackTiles(t + SUNXI_VE_VP9_TABLE_TILES, pp->width, pp->height, pp->log2_tile_cols, pp->log2_tile_rows);
      PackProbs(t + SUNXI_VE_VP9_TABLE_PROBS, &fc, &pp->stVP9Segments);
      if (v->Counts)
         memset(t + SUNXI_VE_VP9_TABLE_COUNTS, 0, SUNXI_VE_VP9_TABLE_SEGMENT_IDS - SUNXI_VE_VP9_TABLE_COUNTS);
      if (v->SegEnabled)
         memcpy(t + SUNXI_VE_VP9_TABLE_SEGMENT_IDS, dec->segmap, segBytes);
      BoSync(&dec->table);
      BoSync(&dec->bitstream);
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      rc = DecodeFrame(dec, &pic, total);
      if (rc == PIC_DIRECT_REFUSED) {
         rc = PrepareCopyMode(dec, &pic, surfaces, surface_count);
      } else if (rc == PIC_SCATTER_REFUSED) {
         rc = MigrateToContiguous(dec);
      } else {
         break;
      }
      if (rc)
         return rc;
      rc = SUNXI_DXVA_ERR;
   }
   if (rc == SUNXI_DXVA_OK) {
      /* adaptation from the engine's counts, the new segment map */
      BoSync(&dec->table);
      const uint8_t *t = dec->table.map;
      DumpFrame(dec, pp, v, t + SUNXI_VE_VP9_TABLE_COUNTS);
      if (v->Counts) {
         sunxi_vp9_counts *counts = (sunxi_vp9_counts *)malloc(sizeof(*counts));
         if (!counts)
            return SUNXI_DXVA_NO_MEMORY;
         ReadCounts(t + SUNXI_VE_VP9_TABLE_COUNTS, counts);
         const sunxi_vp9_frame_context *pre = &dec->ctx[idx];
         sunxi_vp9_adapt_coef_probs(&fc, pre, counts, intra, dec->last_was_key);
         if (!intra) {
            sunxi_vp9_adapt_mode_probs(&fc, pre, counts, v->InterpFilter == SUNXI_VP9_SWITCHABLE,
                                       v->TxMode == SUNXI_VP9_TX_MODE_SELECT);
            sunxi_vp9_adapt_mv_probs(&fc, pre, counts, v->AllowHighPrecisionMv);
         }
         free(counts);
      }
      if (v->SegEnabled && v->SegUpdateMap)
         memcpy(dec->segmap, t + SUNXI_VE_VP9_TABLE_SEGMENT_IDS, segBytes);
   }
   /* the context, adapted or (a failed frame) as the headers left it */
   if (pp->refresh_frame_context && !pp->error_resilient_mode)
      dec->ctx[idx] = fc;
   dec->last_was_key = key;
   dec->have_last = true;
   dec->last_show = pp->show_frame;
   dec->last_intra_only = !key && pp->intra_only;
   dec->last_width = pp->width;
   dec->last_height = pp->height;
   if (rc)
      return rc;

   dec->clock++;
   for (int k = 0; k < 4; ++k)
      if (pic.slot[k] >= 0)
         dec->slots[pic.slot[k]].last_use = dec->clock;
   if (!pic.direct) {
      SLOT *slot = &dec->slots[pic.slot[0]];
      slot->own_valid = true;
      rc = ExportPicture(dec, slot, &pic.surf[0]);
   }
   return rc;
}

/* ---- decoder ------------------------------------------------------------------------------ */

bool sunxi_dxva_vp9_available(void)
{
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   return st == 0u && q.ve_bound && (q.ve_codecs & 0x40u);   /* ve_codecs bit 6 */
}

int sunxi_dxva_vp9_create(unsigned width, unsigned height, sunxi_dxva_vp9 **out)
{
   if (!out)
      return SUNXI_DXVA_ERR;
   *out = NULL;
   if (width < 8u || height < 8u || width > SUNXI_VE_VP9_MAX_WIDTH || height > SUNXI_VE_VP9_MAX_HEIGHT)
      return SUNXI_DXVA_UNSUPPORTED;
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   if (st != 0u || !q.ve_bound || !(q.ve_codecs & 0x40u)) {
      Log(NULL, "no VP9 video engine: NTSTATUS 0x%08x, bound %u, codecs 0x%x\n", (unsigned)st, q.ve_bound, q.ve_codecs);
      return SUNXI_DXVA_NO_DEVICE;
   }
   DEC *dec = (DEC *)calloc(1, sizeof(*dec));
   if (!dec)
      return SUNXI_DXVA_NO_MEMORY;
   dec->req = (uint8_t *)calloc(1, sizeof(SUNXI_GPU_ESC_ACCEL_VE_VP9) + sizeof(SUNXI_VE_VP9_DESC));
   dec->segmap_bytes = SunxiVeHwVp9TableBytes(width, height) - SUNXI_VE_VP9_TABLE_SEGMENT_IDS;
   dec->segmap = (uint8_t *)calloc(1, dec->segmap_bytes);
   if (!dec->req || !dec->segmap) {
      free(dec->req);
      free(dec->segmap);
      free(dec);
      return SUNXI_DXVA_NO_MEMORY;
   }
   dec->width = width;
   dec->height = height;
   dec->row_bytes = (width + 15u) & ~15u;
   dec->pitch = (dec->row_bytes + 63u) & ~63u;   /* own frames: a multiple of 64 (sunxi_dxva_h264.c, Pitch) */
   dec->rows = SunxiVeHwVp9Rows(height);
   dec->luma_bytes = (dec->pitch * dec->rows + ALIGN_ENGINE - 1u) & ~(ALIGN_ENGINE - 1u);
   dec->frame_bytes = dec->luma_bytes + dec->pitch * dec->rows / 2u;
   for (unsigned i = 0; i < MAX_SLOTS; ++i)
      dec->slots[i].surface = -1;
   dec->iommu = (q.ve_flags & SUNXI_GPU_ACCEL_VE_FLAG_IOMMU) != 0u;
   dec->contiguous = !dec->iommu;
   const int rc = AllocBuffers(dec);
   if (rc) {
      sunxi_dxva_vp9_destroy(dec);
      return rc;
   }
   Log(dec, "decoder up to %ux%u (%s)\n", width, height, dec->iommu ? "any BO through the IOMMU" : "contiguous BOs only");
   *out = dec;
   return SUNXI_DXVA_OK;
}

void sunxi_dxva_vp9_destroy(sunxi_dxva_vp9 *dec)
{
   if (!dec)
      return;
   FreeBuffers(dec);
   free(dec->segmap);
   free(dec->req);
   free(dec);
}
