/*
 * sunxi_dxva_vp8.c: VP8 DXVA decoding (VP8_VLD) on the H.264 block of the
 * Allwinner A733 video engine, through sunxi_gpu's SunxiGpuEscAccelVeVp8
 * escape. Contract: sunxi_dxva_vp8.h.
 *
 * The application parses the frame header, keeps the probability contexts
 * and the reference buffers, and hands over one frame at a time:
 * DXVA_PicParams_VP8 (the header values, the probabilities in effect for
 * the frame, the last / golden / altref picture indices) and the frame
 * itself. The engine walks the frame header again with its own boolean
 * decoder (ve_hw_vp8.c), so the bitstream goes to it whole, from the frame
 * tag on; the probabilities go into the engine's probability table, a BO of
 * this decoder: the constant tables of the VP8 specification at 0x800
 * (written once, in the engine's layout; values from RFC 6386), the
 * frame's coefficient probabilities at 0 and its mode / MV / skip
 * probabilities at 0x1008 (written for every frame). The engine updates
 * the coefficient probabilities in the table while it walks the header;
 * they are written again for the next frame anyway.
 *
 * Loop filter history: the engine wants the filter type, sharpness and
 * frame type of the last frame that had the loop filter on; kept here.
 *
 * Memory, direct and copy mode: as sunxi_dxva_mpeg12.c (a slot is the
 * copy-mode picture of a surface; the current frame and three references).
 *
 * SUNXI_DXVA_UNSUPPORTED: frames over 4080 pixels a side. The frame tag in
 * the bitstream must agree with the parameters (key frame, first partition
 * size), else the frame is refused (SUNXI_DXVA_ERR).
 *
 * Copied, with the codec parts replaced, from sunxi_dxva_mpeg12.c (MIT,
 * same tree): the BO helpers, the slots, direct / copy mode.
 *
 * MIT licence, like the rest of the sunxi additions (the table of
 * sunxi_dxva_vp8_tables.h: RFC 6386 Code Component, Simplified BSD).
 */
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_dxva_vp8.h"
#include "sunxi_dxva_vp8_tables.h"

#include "ve_hw.h"
#include "imagination/vulkan/winsys/wddm/gpu/sunxi_gpu_uapi.h"
#include "util/sunxi_trace.h"
#include "pipe/p_state.h"

extern bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle, uint64_t *size,
                                        unsigned *stride);
extern int32_t pvr_native_os_escape(uint32_t op, void *data, uint32_t size);
extern void *pvr_native_os_bo_map(uint32_t handle);
extern void pvr_native_os_sync_map(void *addr);
extern int pvr_native_os_munmap(void *addr, size_t length);

#define MAX_SLOTS 5u                    /* current, last, golden, altref, one spare */
#define MAX_DXVA_INDEX 128u
#define PAGE_BYTES 4096u
#define ALIGN_ENGINE SUNXI_VE_VP8_ADDR_ALIGN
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

struct sunxi_dxva_vp8 {
   unsigned width, height;

   bool configured;
   unsigned mbw, mbh;
   uint32_t pitch, rows, luma_bytes, frame_bytes;
   uint32_t row_bytes;          /* align16 coded width: what a texture row must hold, what a copy moves; pitch = align64 */
   VBO bitstream;
   VBO entropy;                 /* the engine's probability table */

   SLOT slots[MAX_SLOTS];
   uint64_t clock;
   bool copy_mode, iommu, contiguous;

   /* the last frame with loop filtering on */
   bool last_filter_simple, last_frame_p;
   unsigned last_sharpness;

   uint8_t *req;
   unsigned logged;
};

typedef struct sunxi_dxva_vp8 DEC;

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
   int n = snprintf(msg, sizeof(msg), "sunxi_dxva_vp8: ");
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

static bool DirectOk(const DEC *dec, const SURF *s)
{
   /* The A733 VP8 engine shares the AVC luma address constraint.
    * 320x240 and 320x272 arrays lose the low 512-byte offset on odd
    * slices, corrupting the previous picture. Select private aligned
    * pictures before the first reference is written. */
   const uint64_t y_bytes = (uint64_t)s->stride * s->height;
   if ((s->base | y_bytes | (y_bytes * 3u / 2u)) & 1023u)
      return false;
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

/* ---- buffers of a stream ----------------------------------------------------------------- */

static void FreeStream(DEC *dec)
{
   for (unsigned i = 0; i < MAX_SLOTS; ++i) {
      BoFree(&dec->slots[i].pic);
      memset(&dec->slots[i], 0, sizeof(dec->slots[i]));
      dec->slots[i].surface = -1;
   }
   BoFree(&dec->bitstream);
   dec->configured = false;
}

static int Configure(DEC *dec, unsigned mbw, unsigned mbh)
{
   if (dec->configured && dec->mbw == mbw && dec->mbh == mbh)
      return SUNXI_DXVA_OK;
   FreeStream(dec);
   dec->mbw = mbw;
   dec->mbh = mbh;
   dec->row_bytes = mbw * 16u;
   dec->pitch = (dec->row_bytes + 63u) & ~63u;   /* own pictures: a multiple of 64 (sunxi_dxva_h264.c, Pitch) */
   dec->rows = mbh * 16u;
   dec->luma_bytes = dec->pitch * dec->rows;    /* a multiple of 256 */
   dec->frame_bytes = dec->luma_bytes / 2u * 3u;
   dec->contiguous = !dec->iommu;
   const uint32_t st = BoCreate(&dec->bitstream, BITSTREAM_MIN_BYTES, EngineFlags(dec));
   if (st)
      return NoMemory(dec, "the bitstream", BITSTREAM_MIN_BYTES, st);
   dec->configured = true;
   dec->copy_mode = false;
   Log(dec, "stream %ux%u macroblocks, %s buffers\n", mbw, mbh,
       dec->contiguous ? "contiguous" : "IOMMU-mapped");
   return SUNXI_DXVA_OK;
}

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

static int MigrateToContiguous(DEC *dec)
{
   dec->contiguous = true;
   Log(dec, "the kernel refused IOMMU-mapped buffers: moving the decoder's buffers into contiguous memory\n");
   int rc = MakeContiguous(dec, &dec->bitstream, "the bitstream");
   for (unsigned i = 0; !rc && i < MAX_SLOTS; ++i)
      rc = MakeContiguous(dec, &dec->slots[i].pic, "a picture");
   return rc;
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


/* ---- the probability table --------------------------------------------------------------- */

/* A tree of the VP8 specification in the engine's encoding: a leaf is 0x80 | value, a branch its index. */
#define LEAF(v) (uint8_t)(0x80u | (v))

/*
 * The constant part, at SUNXI_VE_VP8_ENTROPY_CONSTANTS of the table, in the
 * engine's layout (offsets relative to it). Values: RFC 6386 sections 11.2
 * (kf_ymode_prob), 16.2 (B_mode_prob, mvpartition_probs, sub_mv_ref_prob),
 * 16.3 (vp8_mode_contexts) and the trees of 8.1, 11.2, 11.4, 16.2-16.4,
 * 17.1; layout: the engine's table as Cedrus loads it (cedrus_vp8.c:38-423,
 * 849), checked byte for byte against it on the host.
 */
static void BuildConstants(uint8_t *t)
{
   /* coefficient update probabilities, [i][j][k] 16 bytes apart, 64 a band */
   for (unsigned i = 0; i < 4; ++i)
      for (unsigned j = 0; j < 8; ++j)
         for (unsigned k = 0; k < 3; ++k)
            memcpy(t + i * 512u + j * 64u + k * 16u, kVp8CoeffUpdateProbs[i][j][k], 11);

   static const uint8_t kfYmodeProb[4] = { 145, 156, 163, 128 };
   static const uint8_t mvPartitionProbs[3] = { 110, 111, 150 };
   static const uint8_t bModeProb[9] = { 120, 90, 79, 133, 87, 85, 80, 111, 151 };
   static const uint8_t subMvRefProb[5][3] = { { 147, 136, 18 }, { 106, 145, 1 }, { 179, 121, 1 },
                                               { 223, 1, 34 }, { 208, 1, 1 } };
   static const uint8_t modeContexts[6][4] = { { 7, 1, 1, 143 }, { 14, 18, 14, 107 }, { 135, 64, 57, 68 },
                                               { 60, 56, 128, 65 }, { 159, 134, 128, 34 }, { 234, 188, 128, 28 } };
   memcpy(t + 0x800, kfYmodeProb, sizeof(kfYmodeProb));
   memcpy(t + 0x860, mvPartitionProbs, sizeof(mvPartitionProbs));
   memcpy(t + 0x868, bModeProb, sizeof(bModeProb));
   for (unsigned i = 0; i < 5; ++i)
      memcpy(t + 0x888 + 4u * i, subMvRefProb[i], 3);
   memcpy(t + 0x8A8, modeContexts, sizeof(modeContexts));

   /* intra_mbmode: DC_PRED 0, V_PRED 1, H_PRED 2, TM_PRED 3, B_PRED 4 */
   static const uint8_t kfYmodeTree[8] = { LEAF(4), 2, 4, 6, LEAF(0), LEAF(1), LEAF(2), LEAF(3) };
   static const uint8_t ymodeTree[8] = { LEAF(0), 2, 4, 6, LEAF(1), LEAF(2), LEAF(3), LEAF(4) };
   static const uint8_t uvModeTree[6] = { LEAF(0), 2, LEAF(1), 4, LEAF(2), LEAF(3) };
   /* small_mvtree: short MV magnitudes 0..7 */
   static const uint8_t smallMvTree[14] = { 2, 8, 4, 6, LEAF(0), LEAF(1), LEAF(2), LEAF(3),
                                            10, 12, LEAF(4), LEAF(5), LEAF(6), LEAF(7) };
   /* mvpartition: top_bottom 0, left_right 1, quarters 2, 16 parts 3 */
   static const uint8_t mvPartitionTree[6] = { LEAF(3), 2, LEAF(2), 4, LEAF(0), LEAF(1) };
   /* intra_bmode: DC 0, TM 1, VE 2, HE 3, LD 4, RD 5, VR 6, VL 7, HD 8, HU 9 */
   static const uint8_t bmodeTree[18] = { LEAF(0), 2, LEAF(1), 4, LEAF(2), 6, 8, 12, LEAF(3), 10,
                                          LEAF(5), LEAF(6), LEAF(4), 14, LEAF(7), 16, LEAF(8), LEAF(9) };
   /* sub_mv_ref: LEFT4X4 10, ABOVE4X4 11, ZERO4X4 12, NEW4X4 13 (after the ten B modes) */
   static const uint8_t subMvRefTree[6] = { LEAF(10), 2, LEAF(11), 4, LEAF(12), LEAF(13) };
   /* mv_ref: nearest 5, near 6, zero 7, new 8, split 9 (after the five macroblock modes) */
   static const uint8_t mvRefTree[8] = { LEAF(7), 2, LEAF(5), 4, LEAF(6), 6, LEAF(8), LEAF(9) };
   memcpy(t + 0x900, kfYmodeTree, sizeof(kfYmodeTree));
   memcpy(t + 0x908, ymodeTree, sizeof(ymodeTree));
   memcpy(t + 0x910, uvModeTree, sizeof(uvModeTree));
   memcpy(t + 0x922, smallMvTree, sizeof(smallMvTree));
   memcpy(t + 0x942, smallMvTree, sizeof(smallMvTree));
   memcpy(t + 0x960, mvPartitionTree, sizeof(mvPartitionTree));
   memcpy(t + 0x968, bmodeTree, sizeof(bmodeTree));
   memcpy(t + 0x988, subMvRefTree, sizeof(subMvRefTree));
   memcpy(t + 0x9A8, mvRefTree, sizeof(mvRefTree));
}

/* Bytes of the constant part the engine reads (the end of mv_ref_tree). */
#define CONSTANT_BYTES 0x9B0u

/* The frame's probabilities (cedrus_vp8.c:594-622 for the offsets). */
static void FillFrameProbs(uint8_t *table, const DXVA_PicParams_VP8 *pp)
{
   for (unsigned i = 0; i < 4; ++i)
      for (unsigned j = 0; j < 8; ++j)
         for (unsigned k = 0; k < 3; ++k)
            memcpy(table + i * 512u + j * 64u + k * 16u, pp->vp8_coef_update_probs[i][j][k], 11);
   memcpy(table + 0x1008, pp->intra_16x16_prob, 4);
   memcpy(table + 0x1010, pp->intra_chroma_prob, 3);
   memcpy(table + 0x1018, pp->stVP8Segments.mb_segment_tree_probs, 3);
   table[0x101C] = pp->prob_skip_false;
   table[0x101D] = pp->prob_intra;
   table[0x101E] = pp->prob_last;
   table[0x101F] = pp->prob_golden;
   memcpy(table + 0x1020, pp->vp8_mv_update_probs[0], 19);
   memcpy(table + 0x1040, pp->vp8_mv_update_probs[1], 19);
}

/* ---- one frame -------------------------------------------------------------------------- */

typedef struct {
   unsigned cur;
   int ref[3];                  /* last, golden, altref DXVA index; -1: none */
   int slot[4];                 /* current, last, golden, altref */
   bool direct;
   SURF surf[4];
   SUNXI_VE_VP8_PARAMS v;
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
      /* golden and altref are often the same picture as last */
      int s = FindSlot(dec, (unsigned)pic->ref[k]);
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
   SUNXI_GPU_ESC_ACCEL_VE_VP8 *req = (SUNXI_GPU_ESC_ACCEL_VE_VP8 *)dec->req;
   SUNXI_VE_VP8_DESC *d = (SUNXI_VE_VP8_DESC *)(req + 1);
   memset(dec->req, 0, sizeof(*req) + sizeof(*d));
   req->desc_abi = SUNXI_VE_VP8_DESC_ABI;
   req->desc_bytes = (uint32_t)sizeof(*d);
   req->bitstream_bo = dec->bitstream.handle;
   req->entropy_bo = dec->entropy.handle;
   d->BitstreamPhys = 0;
   d->BitstreamBytes = (uint32_t)bytes;
   d->EntropyPhys = 0;
   d->Pitch = pic->direct ? pic->surf[0].stride : dec->pitch;
   d->Vp8 = pic->v;
   for (int k = 0; k < 4; ++k) {
      if (pic->slot[k] < 0)
         continue;
      SUNXI_VE_VP8_FRAME *f = &d->Vp8.Frames[k];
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
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelVeVp8, dec->req,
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
   if ((req->irq_status & SUNXI_VE_H264_STAT_INT_MASK) != SUNXI_VE_H264_STAT_SLICE_DONE) {
      Log(dec, "engine status 0x%x after %u macroblocks\n", req->irq_status, req->decoded_mbs);
      return SUNXI_DXVA_ERR;
   }
   return SUNXI_DXVA_OK;
}

static int RefIndex(const DXVA_PicEntry_VPx *e, unsigned count, unsigned cur, int *out)
{
   *out = -1;
   if (e->bPicEntry == 0xFF)
      return SUNXI_DXVA_OK;
   if (e->Index7Bits >= count)
      return SUNXI_DXVA_ERR;
   if (e->Index7Bits != cur)
      *out = (int)e->Index7Bits;
   return SUNXI_DXVA_OK;
}

int sunxi_dxva_vp8_decode(sunxi_dxva_vp8 *dec,
                          const sunxi_dxva_surface *target,
                          const sunxi_dxva_surface *surfaces, unsigned surface_count,
                          const DXVA_PicParams_VP8 *pp,
                          const DXVA_Slice_VPx_Short *slices, unsigned slice_count,
                          const uint8_t *bitstream, size_t bitstream_bytes)
{
   if (!dec || !target || !surfaces || !pp || !slices || slice_count == 0u || !bitstream || bitstream_bytes == 0u)
      return SUNXI_DXVA_ERR;
   if (surface_count == 0u || surface_count > MAX_DXVA_INDEX || !target->resource)
      return SUNXI_DXVA_ERR;
   const unsigned cur = pp->CurrPic.Index7Bits;
   if (pp->CurrPic.bPicEntry == 0xFF || cur >= surface_count)
      return SUNXI_DXVA_ERR;
   if (pp->width == 0u || pp->height == 0u || pp->width > SUNXI_VE_VP8_MAX_MBS * 16u ||
       pp->height > SUNXI_VE_VP8_MAX_MBS * 16u)
      return SUNXI_DXVA_UNSUPPORTED;

   /* The frame: the slice entries' bytes one after the other. */
   size_t total = 0;
   for (unsigned k = 0; k < slice_count; ++k) {
      const size_t loc = slices[k].BSNALunitDataLocation, n = slices[k].SliceBytesInBuffer;
      if (slices[k].wBadSliceChopping != 0 || loc > bitstream_bytes || n > bitstream_bytes - loc)
         return SUNXI_DXVA_ERR;
      total += n;
   }
   if (total < 10u || total > BITSTREAM_MAX)
      return total < 10u ? SUNXI_DXVA_ERR : SUNXI_DXVA_UNSUPPORTED;
   const unsigned mbw = (pp->width + 15u) / 16u, mbh = (pp->height + 15u) / 16u;
   int rc = Configure(dec, mbw, mbh);
   if (rc)
      return rc;
   if (total + 2u * SUNXI_VE_VP8_BITSTREAM_TAIL > dec->bitstream.bytes) {
      BoFree(&dec->bitstream);
      const uint64_t want = PageUp(total + 2u * SUNXI_VE_VP8_BITSTREAM_TAIL + (total >> 2));
      const uint32_t st = BoCreate(&dec->bitstream, want, EngineFlags(dec));
      if (st)
         return NoMemory(dec, "the bitstream", want, st);
   }
   size_t at = 0;
   for (unsigned k = 0; k < slice_count; ++k) {
      memcpy(dec->bitstream.map + at, bitstream + slices[k].BSNALunitDataLocation, slices[k].SliceBytesInBuffer);
      at += slices[k].SliceBytesInBuffer;
   }
   memset(dec->bitstream.map + at, 0, 2u * SUNXI_VE_VP8_BITSTREAM_TAIL);

   /* The frame tag must say what the parameters say (RFC 6386 9.1). */
   const uint8_t *f = dec->bitstream.map;
   const uint32_t tag = (uint32_t)f[0] | (uint32_t)f[1] << 8 | (uint32_t)f[2] << 16;
   const bool key = (tag & 1u) == 0u;
   const uint32_t firstPart = (tag >> 5) & 0x7FFFFu;
   if (key != (pp->frame_type == 0) || firstPart != pp->first_part_size ||
       (key && (f[3] != 0x9D || f[4] != 0x01 || f[5] != 0x2A))) {
      Log(dec, "frame tag (key %d, first partition %u) does not match the parameters (frame_type %u, %u)\n", key,
          firstPart, (unsigned)pp->frame_type, pp->first_part_size);
      return SUNXI_DXVA_ERR;
   }

   PIC pic;
   memset(&pic, 0, sizeof(pic));
   pic.cur = cur;
   SUNXI_VE_VP8_PARAMS *v = &pic.v;
   v->Width = (uint16_t)pp->width;
   v->Height = (uint16_t)pp->height;
   v->KeyFrame = key;
   v->Version = pp->version;
   v->SegmentationEnabled = pp->stVP8Segments.segmentation_enabled;
   v->UpdateMbSegmentationMap = pp->stVP8Segments.update_mb_segmentation_map;
   v->SegmentAbsDelta = pp->stVP8Segments.mb_segement_abs_delta;
   for (unsigned i = 0; i < 4; ++i) {
      v->SegmentQuant[i] = pp->stVP8Segments.segment_feature_data[0][i];
      v->SegmentLf[i] = pp->stVP8Segments.segment_feature_data[1][i];
      v->RefLfDelta[i] = pp->ref_lf_deltas[i];
      v->ModeLfDelta[i] = pp->mode_lf_deltas[i];
   }
   v->FilterSimple = pp->filter_type != 0;
   v->FilterLevel = pp->filter_level;
   v->Sharpness = pp->sharpness_level;
   v->LfDeltaEnabled = pp->mode_ref_lf_delta_enabled;
   v->LfDeltaUpdate = pp->mode_ref_lf_delta_update;
   v->Log2Partitions = pp->log2_nbr_of_dct_partitions;
   v->BaseQIndex = pp->base_qindex;
   v->Y1DcDelta = pp->y1dc_delta_q;
   v->Y2DcDelta = pp->y2dc_delta_q;
   v->Y2AcDelta = pp->y2ac_delta_q;
   v->UvDcDelta = pp->uvdc_delta_q;
   v->UvAcDelta = pp->uvac_delta_q;
   v->SignBiasGolden = pp->ref_frame_sign_bias_golden;
   v->SignBiasAltref = pp->ref_frame_sign_bias_altref;
   v->MbNoCoeffSkip = pp->mb_no_coeff_skip;
   v->LastFilterSimple = dec->last_filter_simple;
   v->LastFrameP = dec->last_frame_p;
   v->LastSharpness = (uint8_t)dec->last_sharpness;
   v->FirstPartSize = pp->first_part_size;

   pic.ref[0] = pic.ref[1] = pic.ref[2] = -1;
   if (!key) {
      if (RefIndex(&pp->lst_fb_idx, surface_count, cur, &pic.ref[0]) ||
          RefIndex(&pp->gld_fb_idx, surface_count, cur, &pic.ref[1]) ||
          RefIndex(&pp->alt_fb_idx, surface_count, cur, &pic.ref[2]))
         return SUNXI_DXVA_ERR;
      if (pic.ref[0] < 0) {
         Log(dec, "inter frame without a last frame\n");
         return SUNXI_DXVA_ERR;
      }
   }
   rc = SurfaceInfo(dec, cur, surfaces, surface_count, &pic.surf[0]);
   if (rc)
      return rc;
   rc = AssignSlots(dec, &pic);
   if (rc)
      return rc;
   pic.direct = !dec->copy_mode && DirectOk(dec, &pic.surf[0]);
   for (int k = 0; pic.direct && k < 3; ++k) {
      if (pic.ref[k] < 0)
         continue;
      pic.direct = SurfaceInfo(dec, (unsigned)pic.ref[k], surfaces, surface_count, &pic.surf[k + 1]) ==
                      SUNXI_DXVA_OK &&
                   DirectOk(dec, &pic.surf[k + 1]) && pic.surf[k + 1].stride == pic.surf[0].stride;
   }
   if (!pic.direct) {
      rc = PrepareCopyMode(dec, &pic, surfaces, surface_count);
      if (rc)
         return rc;
   }

   for (int attempt = 0; attempt < 3; ++attempt) {
      /* the engine changes the coefficient probabilities while it walks the header: every attempt anew */
      FillFrameProbs(dec->entropy.map, pp);
      BoSync(&dec->entropy);
      BoSync(&dec->bitstream);
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      rc = DecodeFrame(dec, &pic, total);
      if (rc == PIC_DIRECT_REFUSED) {
         rc = PrepareCopyMode(dec, &pic, surfaces, surface_count);
      } else if (rc == PIC_SCATTER_REFUSED) {
         rc = MigrateToContiguous(dec);
         if (!rc)
            rc = MakeContiguous(dec, &dec->entropy, "the probability table");
      } else {
         break;
      }
      if (rc)
         return rc;
      rc = SUNXI_DXVA_ERR;
   }
   if (rc)
      return rc;

   /* loop filter history for the next frame (cedrus_vp8.c:822-829) */
   if (pp->filter_level) {
      dec->last_filter_simple = pp->filter_type != 0;
      dec->last_frame_p = !key;
      dec->last_sharpness = pp->sharpness_level;
   }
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

bool sunxi_dxva_vp8_available(void)
{
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   return st == 0u && q.ve_bound && (q.ve_codecs & 8u);
}

int sunxi_dxva_vp8_create(unsigned width, unsigned height, sunxi_dxva_vp8 **out)
{
   if (!out)
      return SUNXI_DXVA_ERR;
   *out = NULL;
   if (width == 0u || height == 0u || width > SUNXI_VE_VP8_MAX_MBS * 16u || height > SUNXI_VE_VP8_MAX_MBS * 16u)
      return SUNXI_DXVA_UNSUPPORTED;
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   if (st != 0u || !q.ve_bound || !(q.ve_codecs & 8u)) {
      Log(NULL, "no VP8 video engine: NTSTATUS 0x%08x, bound %u, codecs 0x%x\n", (unsigned)st, q.ve_bound,
          q.ve_codecs);
      return SUNXI_DXVA_NO_DEVICE;
   }
   DEC *dec = (DEC *)calloc(1, sizeof(*dec));
   if (!dec)
      return SUNXI_DXVA_NO_MEMORY;
   dec->req = (uint8_t *)calloc(1, sizeof(SUNXI_GPU_ESC_ACCEL_VE_VP8) + sizeof(SUNXI_VE_VP8_DESC));
   if (!dec->req) {
      free(dec);
      return SUNXI_DXVA_NO_MEMORY;
   }
   dec->width = width;
   dec->height = height;
   for (unsigned i = 0; i < MAX_SLOTS; ++i)
      dec->slots[i].surface = -1;
   dec->iommu = (q.ve_flags & SUNXI_GPU_ACCEL_VE_FLAG_IOMMU) != 0u;
   dec->contiguous = !dec->iommu;
   const uint32_t est = BoCreate(&dec->entropy, SUNXI_VE_VP8_ENTROPY_BYTES, EngineFlags(dec));
   if (est) {
      const int rc = NoMemory(dec, "the probability table", SUNXI_VE_VP8_ENTROPY_BYTES, est);
      free(dec->req);
      free(dec);
      return rc;
   }
   memset(dec->entropy.map, 0, (size_t)dec->entropy.bytes);
   BuildConstants(dec->entropy.map + SUNXI_VE_VP8_ENTROPY_CONSTANTS);
   Log(dec, "decoder %ux%u (%s)\n", width, height, dec->iommu ? "any BO through the IOMMU" : "contiguous BOs only");
   *out = dec;
   return SUNXI_DXVA_OK;
}

void sunxi_dxva_vp8_destroy(sunxi_dxva_vp8 *dec)
{
   if (!dec)
      return;
   FreeStream(dec);
   BoFree(&dec->entropy);
   free(dec->req);
   free(dec);
}
