/*
 * sunxi_dxva_mpeg12.c: MPEG-2 / MPEG-1 DXVA decoding (VLD profiles) on the
 * MPEG engine of the Allwinner A733 video engine, through sunxi_gpu's
 * SunxiGpuEscAccelVeMpeg12 escape. Contract: sunxi_dxva_mpeg12.h.
 *
 * The application parses the headers and hands over one picture at a
 * time: DXVA_PictureParameters (sizes, picture type through bPicIntra /
 * bPicBackwardPrediction, structure, the references, f_codes in
 * wBitstreamFcodes and the picture coding extension in
 * wBitstreamPCEelements), DXVA_QmatrixData when matrices change, and the
 * slices (DXVA_SliceInfo, each from its slice start code). The engine
 * decodes a whole picture in one run (its hardware VLD finds the slice
 * start codes), so the slices are copied one after the other into the
 * bitstream BO and the picture goes to the engine as one
 * SUNXI_VE_MPEG12_DESC (drivers/multimedia/sunxi_cedar_ve/ve_hw.h).
 *
 * References. P pictures: forward = wForwardRefPictureIndex, backward =
 * the current frame (the engine's "missing reference"), which is also how
 * the second field of a P frame reaches the first one (vendor HAL,
 * ve_hw.h). B pictures: both from the parameters. A reference index equal
 * to the current picture's (second field) counts as the current frame.
 *
 * Memory, direct and copy mode: as sunxi_dxva_hevc.c (no motion data
 * here; a decoder slot is only the copy-mode picture of a surface). Field
 * pictures write their field of the frame; in copy mode the second field
 * goes into the slot the first one was decoded into.
 *
 * Supported: MPEG-2 MP (4:2:0, frame and field pictures, I/P/B, any
 * quantiser matrices) and MPEG-1 (I/P/B; full-pel vectors are not in the
 * DXVA structures and are taken as 0), up to 4080 x 4080 (255 macroblocks).
 * SUNXI_DXVA_UNSUPPORTED: 4:2:2 / 4:4:4, MPEG-1 D pictures, larger pictures.
 *
 * Copied, with the codec parts replaced, from sunxi_dxva_hevc.c (MIT, same
 * tree): the BO helpers, the slots, direct / copy mode, the move to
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

#include "sunxi_dxva_mpeg12.h"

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

#define MAX_SLOTS 4u                    /* current, forward, backward, one spare */
#define MAX_DXVA_INDEX 128u
#define PAGE_BYTES 4096u
#define ALIGN_ENGINE SUNXI_VE_MPEG_ADDR_ALIGN
#define BITSTREAM_MIN_BYTES (1u << 20)
#define BITSTREAM_MAX (32u << 20)
#define LOG_LIMIT 32u
#define NO_PICTURE 0xFFFFu
/* Direct mode on any texture stride that is a multiple of 16 (see sunxi_dxva_hevc.c). */
#define DIRECT_ANY_PITCH 1

#define NT_DEVICE_REMOVED 0xC00002B6u
#define NT_ADAPTER_RESET 0xC01E0003u
#define NT_DEVICE_NOT_READY 0xC00000A3u
#define NT_NOT_SUPPORTED 0xC00000BBu
#define NT_REVISION_MISMATCH 0xC0000059u
#define NT_NOT_FOUND 0xC0000225u

#define PIC_DIRECT_REFUSED 2
#define PIC_SCATTER_REFUSED 3

/* Default intra quantiser matrix (ISO 13818-2 6.3.11), in raster order. */
static const uint8_t kDefaultIntraRaster[64] = {
   8,  16, 19, 22, 26, 27, 29, 34,
   16, 16, 22, 24, 27, 29, 34, 37,
   19, 22, 26, 27, 29, 34, 34, 38,
   22, 22, 26, 27, 29, 34, 37, 40,
   22, 26, 27, 29, 32, 35, 40, 48,
   26, 27, 29, 32, 35, 40, 48, 58,
   26, 27, 29, 34, 38, 46, 56, 69,
   27, 29, 35, 38, 46, 56, 69, 83 };
/* Zigzag scan position -> raster position (7.3.1, Figure 7-2). */
static const uint8_t kZigzag8[64] = {
   0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
   35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63 };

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

struct sunxi_dxva_mpeg12 {
   unsigned width, height;
   bool mpeg1_only;             /* an MPEG-1 profile: every picture is MPEG-1 */
   bool mpeg1;                  /* the stream's last decoded I or P picture was MPEG-1 (MPEG2and1_VLD) */

   bool configured;
   unsigned mbw, mbh;
   uint32_t pitch, rows, luma_bytes, frame_bytes;
   uint32_t row_bytes;          /* align16 coded width: what a texture row must hold, what a copy moves; pitch = align64 */
   VBO bitstream;

   SLOT slots[MAX_SLOTS];
   uint64_t clock;
   bool copy_mode, iommu, contiguous;

   uint8_t intra[64], nonintra[64];     /* in effect, zigzag order */

   uint8_t *req;
   unsigned logged;
   unsigned params_logged;      /* the first pictures' DXVA parameters go to the log (MPEG2and1_VLD hosts) */
};

typedef struct sunxi_dxva_mpeg12 DEC;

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
   int n = snprintf(msg, sizeof(msg), "sunxi_dxva_mpeg12: ");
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
   Log(dec, "stream %ux%u macroblocks (%s), %s buffers\n", mbw, mbh, dec->mpeg1_only ? "MPEG-1" : "MPEG-1 or MPEG-2",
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

/* ---- one picture ------------------------------------------------------------------------ */

typedef struct {
   unsigned cur;
   int ref[2];                  /* forward, backward DXVA index; -1: the current frame */
   bool secondField;
   int slot[3];                 /* current, forward, backward */
   bool direct;
   SURF surf[3];
   SUNXI_VE_MPEG12_PARAMS v;    /* everything but the frames */
} PIC;

/* Slots: references keep theirs; the current picture keeps its own for a second field. */
static int AssignSlots(DEC *dec, PIC *pic)
{
   bool need[MAX_SLOTS];
   memset(need, 0, sizeof(need));
   for (int k = 0; k < 2; ++k) {
      pic->slot[k + 1] = pic->ref[k] >= 0 ? FindSlot(dec, (unsigned)pic->ref[k]) : -1;
      if (pic->slot[k + 1] >= 0)
         need[pic->slot[k + 1]] = true;
   }
   const int curFound = FindSlot(dec, pic->cur);
   if (pic->secondField && curFound >= 0)
      need[curFound] = true;
   for (int k = 0; k < 2; ++k) {
      if (pic->ref[k] < 0 || pic->slot[k + 1] >= 0)
         continue;
      const int s = TakeSlot(dec, need);
      if (s < 0)
         return SUNXI_DXVA_ERR;
      dec->slots[s].surface = pic->ref[k];
      dec->slots[s].own_valid = false;
      need[s] = true;
      pic->slot[k + 1] = s;
   }
   int s = curFound;
   if (s < 0 || (!pic->secondField && need[s]))
      s = TakeSlot(dec, need);
   if (s < 0)
      return SUNXI_DXVA_ERR;
   if (dec->slots[s].surface != (int)pic->cur || !pic->secondField)
      dec->slots[s].own_valid = false;
   dec->slots[s].surface = (int)pic->cur;
   pic->slot[0] = s;
   return SUNXI_DXVA_OK;
}

static int PrepareCopyMode(DEC *dec, PIC *pic, const sunxi_dxva_surface *surfaces, unsigned count)
{
   if (!dec->copy_mode)
      Log(dec, "copy mode: pictures are decoded into own buffers of pitch %u and copied\n", dec->pitch);
   dec->copy_mode = true;
   pic->direct = false;
   for (int k = 0; k < 3; ++k) {
      if (pic->slot[k] < 0)
         continue;
      SLOT *slot = &dec->slots[pic->slot[k]];
      const bool wasValid = slot->own_valid;
      int rc = EnsurePic(dec, slot);
      if (rc)
         return rc;
      slot->own_valid = wasValid && slot->pic.handle;
      /* A reference, or the first field of the frame being finished, that is only in its texture. */
      const bool wanted = k > 0 || pic->secondField;
      if (wanted && !slot->own_valid) {
         SURF t;
         if (SurfaceInfo(dec, (unsigned)slot->surface, surfaces, count, &t) == SUNXI_DXVA_OK)
            ImportPicture(dec, slot, &t);
      }
   }
   return SUNXI_DXVA_OK;
}

/* The slices one after the other, from their start codes, into the bitstream BO. Bytes, or 0 on error. */
static size_t GatherSlices(DEC *dec, const DXVA_SliceInfo *slices, unsigned count, const uint8_t *bits, size_t bytes,
                           int *rc)
{
   size_t total = 0;
   *rc = SUNXI_DXVA_ERR;
   for (unsigned k = 0; k < count; ++k) {
      const DXVA_SliceInfo *s = &slices[k];
      const size_t loc = s->dwSliceDataLocation, n = (s->dwSliceBitsInBuffer + 7u) / 8u;
      if (s->bStartCodeBitOffset != 0 || s->wBadSliceChopping != 0 || loc > bytes || n > bytes - loc || n < 5u) {
         Log(dec, "slice %u: location %zu, %zu bytes, start code offset %u, chopping %u\n", k, loc, n,
             (unsigned)s->bStartCodeBitOffset, (unsigned)s->wBadSliceChopping);
         return 0;
      }
      const uint8_t *p = bits + loc;
      if (p[0] != 0 || p[1] != 0 || p[2] != 1 || p[3] == 0 || p[3] > 0xAF) {
         Log(dec, "slice %u does not start with a slice start code\n", k);
         return 0;
      }
      total += n;
   }
   if (total > BITSTREAM_MAX) {
      *rc = SUNXI_DXVA_UNSUPPORTED;
      return 0;
   }
   const uint64_t need = total + 2u * SUNXI_VE_MPEG_BITSTREAM_TAIL;
   if (need > dec->bitstream.bytes) {
      BoFree(&dec->bitstream);
      const uint64_t want = PageUp(need + (need >> 2));
      const uint32_t st = BoCreate(&dec->bitstream, want, EngineFlags(dec));
      if (st) {
         *rc = NoMemory(dec, "the bitstream", want, st);
         return 0;
      }
   }
   size_t at = 0;
   for (unsigned k = 0; k < count; ++k) {
      const size_t n = (slices[k].dwSliceBitsInBuffer + 7u) / 8u;
      memcpy(dec->bitstream.map + at, bits + slices[k].dwSliceDataLocation, n);
      at += n;
   }
   memset(dec->bitstream.map + at, 0, 2u * SUNXI_VE_MPEG_BITSTREAM_TAIL);
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
   *rc = SUNXI_DXVA_OK;
   return total;
}

static int DecodePicture(DEC *dec, PIC *pic, size_t bytes)
{
   SUNXI_GPU_ESC_ACCEL_VE_MPEG12 *req = (SUNXI_GPU_ESC_ACCEL_VE_MPEG12 *)dec->req;
   SUNXI_VE_MPEG12_DESC *d = (SUNXI_VE_MPEG12_DESC *)(req + 1);
   memset(dec->req, 0, sizeof(*req) + sizeof(*d));
   req->desc_abi = SUNXI_VE_MPEG12_DESC_ABI;
   req->desc_bytes = (uint32_t)sizeof(*d);
   req->bitstream_bo = dec->bitstream.handle;
   d->BitstreamPhys = 0;
   d->BitstreamBytes = (uint32_t)bytes;
   d->Pitch = pic->direct ? pic->surf[0].stride : dec->pitch;
   d->Mpeg = pic->v;
   for (int k = 0; k < 3; ++k) {
      if (pic->slot[k] < 0)
         continue;      /* a reference that is the current frame */
      SUNXI_VE_MPEG12_FRAME *f = &d->Mpeg.Frames[k];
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
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelVeMpeg12, dec->req,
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
      Log(dec, "picture refused with IOMMU-mapped buffers (NTSTATUS 0x%08x, check %u, fits %u)\n", (unsigned)st,
          req->check, req->fits);
      return PIC_SCATTER_REFUSED;
   }
   if (st != 0u || req->check != 0u || !req->fits) {
      Log(dec, "picture refused: NTSTATUS 0x%08x, check %u, fits %u\n", (unsigned)st, req->check, req->fits);
      return SUNXI_DXVA_ERR;
   }
   if ((req->irq_status & SUNXI_VE_MPEG_STAT_INT_MASK) != SUNXI_VE_MPEG_STAT_SUCCESS) {
      Log(dec, "engine status 0x%x after %u macroblocks\n", req->irq_status, req->decoded_mbs);
      return SUNXI_DXVA_ERR;
   }
   return SUNXI_DXVA_OK;
}

/*
 * MPEG-1 or MPEG-2? An MPEG2and1_VLD decoder (Microsoft's MPEG Video
 * Decoder plays MPEG-1 through it too) gets told only by the f_codes: the
 * backward ones of an I or P picture are 15 in MPEG-2 (0x..ff) and 0 in
 * MPEG-1 (0x..00; seen on the A7Z: I 0x0000, P 0x3300, B 0x1122, while
 * MPEG-2 sends I 0xffff). A B picture, or other f_codes, keep the mode of
 * the last decoded I or P picture; decode() commits it only when the
 * picture decoded, so a damaged one does not switch the stream.
 */
static bool PictureIsMpeg1(const DEC *dec, const DXVA_PictureParameters *pp)
{
   if (dec->mpeg1_only)
      return true;
   if (!pp->bPicIntra && pp->bPicBackwardPrediction)
      return dec->mpeg1;
   const unsigned backward = pp->wBitstreamFcodes & 0xFFu;
   return backward == 0u ? true : backward == 0xFFu ? false : dec->mpeg1;
}

/* The engine's parameters from DXVA's. SUNXI_DXVA_OK, UNSUPPORTED or ERR. */
static int MakeParams(DEC *dec, const DXVA_PictureParameters *pp, PIC *pic)
{
   SUNXI_VE_MPEG12_PARAMS *v = &pic->v;
   memset(v, 0, sizeof(*v));
   if (dec->params_logged < 3u) {
      /* What the host sends, MPEG-1 or MPEG-2: an MPEG2and1_VLD decoder cannot tell them apart otherwise. */
      dec->params_logged++;
      Log(dec, "picture parameters: %s, structure %u, intra %u, backward %u, fcodes 0x%04x, PCE 0x%04x, "
          "scan fixed %u method %u, Rcontrol %u, resid8 %u, overflow %u, concealment %u/%u\n",
          dec->mpeg1 ? "MPEG-1 decoder" : "MPEG-2 decoder", pp->bPicStructure, pp->bPicIntra,
          pp->bPicBackwardPrediction, (unsigned)pp->wBitstreamFcodes, (unsigned)pp->wBitstreamPCEelements,
          pp->bPicScanFixed, pp->bPicScanMethod, pp->bRcontrol, pp->bPicSpatialResid8, pp->bPicOverflowBlocks,
          pp->bBitstreamConcealmentNeed, pp->bBitstreamConcealmentMethod);
   }
   if (pp->bChromaFormat != 1)
      return SUNXI_DXVA_UNSUPPORTED;
   const unsigned mbw = pp->wPicWidthInMBminus1 + 1u, mbh = pp->wPicHeightInMBminus1 + 1u;
   if (mbw > SUNXI_VE_MPEG_MAX_MBS || mbh > SUNXI_VE_MPEG_MAX_MBS)
      return SUNXI_DXVA_UNSUPPORTED;
   if (pp->bPicStructure < 1 || pp->bPicStructure > 3 || (pp->bPicStructure != 3 && (mbh & 1u)))
      return SUNXI_DXVA_ERR;
   const bool mpeg1 = PictureIsMpeg1(dec, pp);
   if (mpeg1 && pp->bPicStructure != 3)
      return SUNXI_DXVA_ERR;
   v->Mpeg1 = mpeg1;
   v->WidthInMbs = (uint16_t)mbw;
   v->HeightInMbs = (uint16_t)mbh;
   v->PictureStructure = pp->bPicStructure;
   v->SecondField = pp->bPicStructure != 3 && pp->bSecondField;
   v->PictureCodingType = pp->bPicIntra ? SUNXI_VE_MPEG_PIC_I
                                        : (pp->bPicBackwardPrediction ? SUNXI_VE_MPEG_PIC_B : SUNXI_VE_MPEG_PIC_P);
   const unsigned fc = pp->wBitstreamFcodes;
   v->FCode[0][0] = (uint8_t)((fc >> 12) & 15u);
   v->FCode[0][1] = (uint8_t)((fc >> 8) & 15u);
   v->FCode[1][0] = (uint8_t)((fc >> 4) & 15u);
   v->FCode[1][1] = (uint8_t)(fc & 15u);
   /* Unused f_codes as the engine wants them (MPEG-2: 15; MPEG-1: one f_code a direction, 1 when unused). */
   const bool usesFwd = v->PictureCodingType != SUNXI_VE_MPEG_PIC_I, usesBwd = v->PictureCodingType == SUNXI_VE_MPEG_PIC_B;
   for (int s = 0; s < 2; ++s) {
      const bool used = s == 0 ? usesFwd : usesBwd;
      for (int t = 0; t < 2; ++t) {
         if (mpeg1) {
            v->FCode[s][t] = used ? v->FCode[s][0] : 1u;
         } else if (!used) {
            v->FCode[s][t] = 15u;
         }
      }
   }
   const unsigned pce = pp->wBitstreamPCEelements;
   if (!mpeg1) {
      v->IntraDcPrecision = (uint8_t)((pce >> 14) & 3u);
      v->TopFieldFirst = (uint8_t)((pce >> 11) & 1u);
      v->FramePredFrameDct = (uint8_t)((pce >> 10) & 1u);
      v->ConcealmentMotionVectors = (uint8_t)((pce >> 9) & 1u);
      v->QScaleType = (uint8_t)((pce >> 8) & 1u);
      v->IntraVlcFormat = (uint8_t)((pce >> 7) & 1u);
      v->AlternateScan = (uint8_t)((pce >> 6) & 1u);
   }
   memcpy(v->IntraMatrix, dec->intra, 64);
   memcpy(v->NonIntraMatrix, dec->nonintra, 64);
   return SUNXI_DXVA_OK;
}

int sunxi_dxva_mpeg12_decode(sunxi_dxva_mpeg12 *dec,
                             const sunxi_dxva_surface *target,
                             const sunxi_dxva_surface *surfaces, unsigned surface_count,
                             const DXVA_PictureParameters *pp,
                             const DXVA_QmatrixData *qm,
                             const DXVA_SliceInfo *slices, unsigned slice_count,
                             const uint8_t *bitstream, size_t bitstream_bytes)
{
   if (!dec || !target || !surfaces || !pp || !slices || slice_count == 0u || !bitstream || bitstream_bytes == 0u)
      return SUNXI_DXVA_ERR;
   if (surface_count == 0u || surface_count > MAX_DXVA_INDEX || !target->resource)
      return SUNXI_DXVA_ERR;
   const unsigned cur = pp->wDecodedPictureIndex;
   if (cur >= surface_count)
      return SUNXI_DXVA_ERR;

   /* Matrices: new ones replace the ones in effect (luma; 4:2:0 has no chroma matrices). */
   if (qm) {
      uint8_t in[64], nin[64];
      memcpy(in, dec->intra, 64);
      memcpy(nin, dec->nonintra, 64);
      for (int i = 0; i < 64; ++i) {
         if (qm->bNewQmatrix[0]) {
            if (qm->Qmatrix[0][i] == 0 || qm->Qmatrix[0][i] > 255)
               return SUNXI_DXVA_ERR;
            in[i] = (uint8_t)qm->Qmatrix[0][i];
         }
         if (qm->bNewQmatrix[1]) {
            if (qm->Qmatrix[1][i] == 0 || qm->Qmatrix[1][i] > 255)
               return SUNXI_DXVA_ERR;
            nin[i] = (uint8_t)qm->Qmatrix[1][i];
         }
      }
      memcpy(dec->intra, in, 64);
      memcpy(dec->nonintra, nin, 64);
   }

   PIC pic;
   memset(&pic, 0, sizeof(pic));
   int rc = MakeParams(dec, pp, &pic);
   if (rc) {
      Log(dec, "picture parameters %s (chroma %u, %ux%u MBs, structure %u)\n",
          rc == SUNXI_DXVA_UNSUPPORTED ? "not supported" : "out of range", (unsigned)pp->bChromaFormat,
          (unsigned)pp->wPicWidthInMBminus1 + 1u, (unsigned)pp->wPicHeightInMBminus1 + 1u,
          (unsigned)pp->bPicStructure);
      return rc;
   }
   rc = Configure(dec, pic.v.WidthInMbs, pic.v.HeightInMbs);
   if (rc)
      return rc;
   pic.cur = cur;
   pic.secondField = pic.v.SecondField != 0;
   const unsigned fwd = pp->wForwardRefPictureIndex, bwd = pp->wBackwardRefPictureIndex;
   pic.ref[0] = pic.ref[1] = -1;
   if (pic.v.PictureCodingType != SUNXI_VE_MPEG_PIC_I && fwd != NO_PICTURE && fwd != cur) {
      if (fwd >= surface_count)
         return SUNXI_DXVA_ERR;
      pic.ref[0] = (int)fwd;
   }
   if (pic.v.PictureCodingType == SUNXI_VE_MPEG_PIC_B) {
      if (bwd == NO_PICTURE || bwd >= surface_count || bwd == cur || pic.ref[0] < 0) {
         Log(dec, "B picture without its references (forward %u, backward %u, current %u)\n", fwd, bwd, cur);
         return SUNXI_DXVA_ERR;
      }
      pic.ref[1] = (int)bwd;
   }
   if (pic.v.PictureCodingType == SUNXI_VE_MPEG_PIC_P && pic.ref[0] < 0 && !pic.secondField) {
      Log(dec, "P picture without a forward reference\n");
      return SUNXI_DXVA_ERR;
   }

   rc = SurfaceInfo(dec, cur, surfaces, surface_count, &pic.surf[0]);
   if (rc) {
      Log(dec, "target surface %u unusable (%d)\n", cur, rc);
      return rc;
   }
   rc = AssignSlots(dec, &pic);
   if (rc)
      return rc;
   pic.direct = !dec->copy_mode && DirectOk(dec, &pic.surf[0]);
   for (int k = 0; pic.direct && k < 2; ++k) {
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

   size_t bytes = GatherSlices(dec, slices, slice_count, bitstream, bitstream_bytes, &rc);
   if (!bytes)
      return rc;
   for (int attempt = 0; attempt < 3; ++attempt) {
      rc = DecodePicture(dec, &pic, bytes);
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
   if (rc)
      return rc;

   if ((bool)pic.v.Mpeg1 != dec->mpeg1) {
      dec->mpeg1 = pic.v.Mpeg1 != 0;
      Log(dec, "f_codes 0x%04x: an %s stream from here on\n", (unsigned)pp->wBitstreamFcodes,
          dec->mpeg1 ? "MPEG-1" : "MPEG-2");
   }
   dec->clock++;
   for (int k = 0; k < 3; ++k)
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

bool sunxi_dxva_mpeg12_available(void)
{
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   return st == 0u && q.ve_bound && (q.ve_codecs & 4u);
}

int sunxi_dxva_mpeg12_create(unsigned width, unsigned height, bool mpeg1, sunxi_dxva_mpeg12 **out)
{
   if (!out)
      return SUNXI_DXVA_ERR;
   *out = NULL;
   if (width == 0u || height == 0u || width > SUNXI_VE_MPEG_MAX_MBS * 16u || height > SUNXI_VE_MPEG_MAX_MBS * 16u)
      return SUNXI_DXVA_UNSUPPORTED;
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   if (st != 0u || !q.ve_bound || !(q.ve_codecs & 4u)) {
      Log(NULL, "no MPEG video engine: NTSTATUS 0x%08x, bound %u, codecs 0x%x\n", (unsigned)st, q.ve_bound,
          q.ve_codecs);
      return SUNXI_DXVA_NO_DEVICE;
   }
   DEC *dec = (DEC *)calloc(1, sizeof(*dec));
   if (!dec)
      return SUNXI_DXVA_NO_MEMORY;
   dec->req = (uint8_t *)calloc(1, sizeof(SUNXI_GPU_ESC_ACCEL_VE_MPEG12) + sizeof(SUNXI_VE_MPEG12_DESC));
   if (!dec->req) {
      free(dec);
      return SUNXI_DXVA_NO_MEMORY;
   }
   dec->width = width;
   dec->height = height;
   dec->mpeg1_only = dec->mpeg1 = mpeg1;
   for (unsigned i = 0; i < MAX_SLOTS; ++i)
      dec->slots[i].surface = -1;
   for (unsigned i = 0; i < 64; ++i)
      dec->intra[i] = kDefaultIntraRaster[kZigzag8[i]];
   memset(dec->nonintra, 16, 64);
   dec->iommu = (q.ve_flags & SUNXI_GPU_ACCEL_VE_FLAG_IOMMU) != 0u;
   dec->contiguous = !dec->iommu;
   Log(dec, "%s decoder %ux%u (%s)\n", mpeg1 ? "MPEG-1" : "MPEG-2", width, height,
       dec->iommu ? "any BO through the IOMMU" : "contiguous BOs only");
   *out = dec;
   return SUNXI_DXVA_OK;
}

void sunxi_dxva_mpeg12_destroy(sunxi_dxva_mpeg12 *dec)
{
   if (!dec)
      return;
   FreeStream(dec);
   free(dec->req);
   free(dec);
}
