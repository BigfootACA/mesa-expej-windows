/*
 * sunxi_dxva_mjpeg.c: MJPEG / baseline JPEG DXVA decoding on the MPEG
 * engine of the Allwinner A733 video engine, through sunxi_gpu's
 * SunxiGpuEscAccelVeJpeg escape. Contract: sunxi_dxva_mjpeg.h.
 *
 * From the DXVA buffers to the engine (ve_hw.h, SUNXI_VE_JPEG_DESC): the
 * scan header at scanOffset[0] gives the component order and the Huffman
 * table of each component; the engine takes two Huffman sets and two
 * quantiser tables (the first component's and the second's; the third must
 * share the second's) and the Huffman tables as an SRAM image of start
 * codes, first-symbol offsets and symbols per code length (the canonical
 * code of T.81 Annex C; layout in out/ref/ve-notes/mjpeg-a733-programming.md
 * §3.2), built here. One component: the 4:4:4 MCU (one 8x8 block, T.81
 * A.2.2) with the engine's grey flag, the chroma plane set to 128.
 *
 * Memory, direct and copy mode: as sunxi_dxva_mpeg12.c, without references
 * (copy mode decodes into one own picture and copies it out).
 *
 * Copied, with the codec parts replaced, from sunxi_dxva_mpeg12.c (MIT,
 * same tree): the BO helpers, direct / copy mode, the move to contiguous
 * memory.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_dxva_mjpeg.h"
#include "sunxi_mjpeg_tables.h"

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

/* The DXVA layouts as learn.microsoft.com documents them. */
_Static_assert(sizeof(SUNXI_DXVA_PicParams_MJPEG) == 64, "DXVA_PicParams_MJPEG");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MJPEG, scanOffset) == 16, "DXVA_PicParams_MJPEG.scanOffset");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MJPEG, componentIdentifier) == 48, "DXVA_PicParams_MJPEG.componentIdentifier");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MJPEG, statusReportFeedbackNumber) == 60, "DXVA_PicParams_MJPEG.status");
_Static_assert(sizeof(SUNXI_DXVA_QMatrix_MJPEG) == 512, "DXVA_QMatrix_MJPEG");
_Static_assert(sizeof(SUNXI_DXVA_HuffmanTable_MJPEG) == 2176, "DXVA_HuffmanTable_MJPEG");
_Static_assert(offsetof(SUNXI_DXVA_HuffmanTable_MJPEG, bits_dc) == 1088, "DXVA_HuffmanTable_MJPEG.bits_dc");

#define MAX_DXVA_INDEX 128u
#define PAGE_BYTES 4096u
#define ALIGN_ENGINE SUNXI_VE_JPEG_ADDR_ALIGN
#define BITSTREAM_MIN_BYTES (1u << 20)
#define BITSTREAM_MAX (16u << 20)
#define MAX_SIZE 16384u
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

struct sunxi_dxva_mjpeg {
   unsigned width, height;
   sunxi_mjpeg_chroma chroma;

   /* geometry of the pictures being decoded */
   unsigned format, mcu_w, mcu_h, mcu_cols, mcu_rows;
   uint32_t pitch, rows, luma_bytes, frame_bytes;
   uint32_t row_bytes;          /* align16 coded width: what a texture row must hold, what a copy moves; pitch = align64 */
   VBO bitstream;
   SLOT own;                            /* copy mode */
   bool copy_mode, iommu, contiguous;

   uint8_t *req;
   unsigned logged;
};

typedef struct sunxi_dxva_mjpeg DEC;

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
   int n = snprintf(msg, sizeof(msg), "sunxi_dxva_mjpeg: ");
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

/* ---- the Huffman SRAM image (notes §3.2) ------------------------------------------------------ */

typedef struct {
   const uint8_t *bits;   /* [16]: codes of length 1..16 */
   const uint8_t *vals;   /* the symbols */
} HTAB;

/*
 * One table into the image: halfwords [base, base + 16) the first code of
 * each length (0xFFFF past the longest), [base + 16, base + 24) the index
 * of the first symbol of each length (bytes, two per halfword), the
 * symbols from halfword sym on. false: not a valid canonical table.
 */
static bool PutTable(uint16_t *img, unsigned base, unsigned sym, const HTAB *t)
{
   unsigned count = 0, code = 0, longest = 0;
   uint8_t offset[16];
   for (unsigned l = 0; l < 16; ++l) {
      offset[l] = (uint8_t)count;
      img[base + l] = (uint16_t)code;
      if (t->bits[l])
         longest = l + 1;
      count += t->bits[l];
      code += t->bits[l];
      if (code > (1u << (l + 1)))            /* more codes than this length has */
         return false;
      code <<= 1;
   }
   if (count == 0 || count > 256)
      return false;
   for (unsigned l = longest; l < 16; ++l)
      img[base + l] = 0xFFFFu;
   for (unsigned l = 0; l < 16; l += 2)
      img[base + 16 + l / 2] = (uint16_t)(offset[l] | (offset[l + 1] << 8));
   for (unsigned i = 0; i < count; i += 2)
      img[sym + i / 2] = (uint16_t)(t->vals[i] | ((i + 1 < count ? t->vals[i + 1] : 0u) << 8));
   return true;
}

static bool BuildHuffmanImage(uint32_t *words, const HTAB *lumaDc, const HTAB *lumaAc, const HTAB *chromaDc,
                              const HTAB *chromaAc)
{
   uint16_t img[1024];
   memset(img, 0, sizeof(img));
   if (!PutTable(img, 0, 512, lumaDc) || !PutTable(img, 32, 640, lumaAc) || !PutTable(img, 64, 768, chromaDc) ||
       !PutTable(img, 96, 896, chromaAc))
      return false;
   for (unsigned i = 0; i < SUNXI_VE_JPEG_HUFFMAN_WORDS; ++i)
      words[i] = (uint32_t)img[2 * i] | ((uint32_t)img[2 * i + 1] << 16);
   return true;
}

/* ---- geometry and buffers --------------------------------------------------------------------- */

static void FreeStream(DEC *dec)
{
   BoFree(&dec->own.pic);
   memset(&dec->own, 0, sizeof(dec->own));
   dec->own.surface = -1;
   BoFree(&dec->bitstream);
}

static int MigrateToContiguous(DEC *dec)
{
   dec->contiguous = true;
   Log(dec, "the kernel refused IOMMU-mapped buffers: moving the decoder's buffers into contiguous memory\n");
   int rc = MakeContiguous(dec, &dec->bitstream, "the bitstream");
   if (!rc)
      rc = MakeContiguous(dec, &dec->own.pic, "a picture");
   return rc;
}

/* The picture geometry; frees the own picture when it changes. */
static void Geometry(DEC *dec, unsigned format, unsigned width, unsigned height)
{
   const unsigned mw = SunxiVeHwJpegMcuWidth(format), mh = SunxiVeHwJpegMcuHeight(format);
   const unsigned cols = (width + mw - 1) / mw, rows = (height + mh - 1) / mh;
   const uint32_t pitch = (cols * mw + 15u) & ~15u;
   if (dec->format == format && dec->mcu_cols == cols && dec->mcu_rows == rows && dec->row_bytes == pitch)
      return;
   BoFree(&dec->own.pic);
   dec->own.own_valid = false;
   dec->format = format;
   dec->mcu_w = mw;
   dec->mcu_h = mh;
   dec->mcu_cols = cols;
   dec->mcu_rows = rows;
   dec->row_bytes = pitch;
   dec->pitch = (pitch + 63u) & ~63u;   /* own picture: a multiple of 64 (sunxi_dxva_h264.c, Pitch) */
   dec->rows = rows * mh;
   dec->luma_bytes = (dec->pitch * dec->rows + ALIGN_ENGINE - 1u) & ~(ALIGN_ENGINE - 1u);
   dec->frame_bytes = dec->luma_bytes + dec->pitch * dec->rows / 2u;
}

/* ---- one picture ------------------------------------------------------------------------------ */

typedef struct {
   unsigned cur;
   bool direct;
   SURF surf;
   bool grey;
   SUNXI_VE_JPEG_PARAMS v;   /* all but the output */
   size_t scan_bytes;
   uint32_t data_offset;
} PIC;

/* The scan into the bitstream BO (from its SOS marker on). */
static int CopyScan(DEC *dec, const uint8_t *scan, size_t bytes)
{
   if (bytes > BITSTREAM_MAX)
      return SUNXI_DXVA_UNSUPPORTED;
   const uint64_t need = bytes + 2u * SUNXI_VE_MPEG_BITSTREAM_TAIL;
   if (need > dec->bitstream.bytes) {
      BoFree(&dec->bitstream);
      const uint64_t want = PageUp(need + (need >> 2));
      const uint32_t st = BoCreate(&dec->bitstream, want < BITSTREAM_MIN_BYTES ? BITSTREAM_MIN_BYTES : want,
                                   EngineFlags(dec));
      if (st)
         return NoMemory(dec, "the bitstream", want, st);
   }
   memcpy(dec->bitstream.map, scan, bytes);
   memset(dec->bitstream.map + bytes, 0, 2u * SUNXI_VE_MPEG_BITSTREAM_TAIL);
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
   return SUNXI_DXVA_OK;
}

/* A grey picture's chroma: 128 (the engine writes only luma; board check, notes §8.2). */
static void GreyChroma(DEC *dec, PIC *pic)
{
   if (pic->direct) {
      uint8_t *m = (uint8_t *)pvr_native_os_bo_map(pic->surf.handle);
      if (!m)
         return;
      uint8_t *uv = m + pic->surf.base + (uint64_t)pic->surf.stride * pic->surf.height;
      memset(uv, 128, (size_t)pic->surf.stride * (pic->surf.height / 2u));
      pvr_native_os_sync_map(m);
      pvr_native_os_munmap(m, 0);
   } else {
      memset(dec->own.pic.map + dec->luma_bytes, 128, (size_t)dec->pitch * dec->rows / 2u);
      BoSync(&dec->own.pic);
   }
}

static int DecodeScan(DEC *dec, PIC *pic)
{
   SUNXI_GPU_ESC_ACCEL_VE_JPEG *req = (SUNXI_GPU_ESC_ACCEL_VE_JPEG *)dec->req;
   SUNXI_VE_JPEG_DESC *d = (SUNXI_VE_JPEG_DESC *)(req + 1);
   memset(dec->req, 0, sizeof(*req) + sizeof(*d));
   req->desc_abi = SUNXI_VE_JPEG_DESC_ABI;
   req->desc_bytes = (uint32_t)sizeof(*d);
   req->bitstream_bo = dec->bitstream.handle;
   d->BitstreamPhys = 0;
   d->BitstreamBytes = (uint32_t)pic->scan_bytes;
   d->DataOffset = pic->data_offset;
   d->Pitch = pic->direct ? pic->surf.stride : dec->pitch;
   d->Jpeg = pic->v;
   if (pic->direct) {
      req->picture_bo = pic->surf.handle;
      d->Jpeg.Output.LumaPhys = pic->surf.base;
      d->Jpeg.Output.ChromaPhys = pic->surf.base + (uint64_t)pic->surf.stride * pic->surf.height;
   } else {
      req->picture_bo = dec->own.pic.handle;
      d->Jpeg.Output.LumaPhys = 0;
      d->Jpeg.Output.ChromaPhys = dec->luma_bytes;
   }
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelVeJpeg, dec->req,
                                                      (uint32_t)(sizeof(*req) + sizeof(*d)));
   if (DeviceGone(st)) {
      Log(dec, "video engine escape: NTSTATUS 0x%08x\n", (unsigned)st);
      return SUNXI_DXVA_NO_DEVICE;
   }
   const bool memoryRefused = st != 0u || req->check == SunxiVeSliceAddressAbove4G ||
                              req->check == SunxiVeSliceBadAlignment || (req->check == 0u && !req->fits);
   if (pic->direct && memoryRefused) {
      Log(dec, "the kernel refused the texture (NTSTATUS 0x%08x, check %u, fits %u): decoding into an own buffer\n",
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
      Log(dec, "engine status 0x%x\n", req->irq_status);
      return SUNXI_DXVA_ERR;
   }
   return SUNXI_DXVA_OK;
}

static int UseOwnPicture(DEC *dec, PIC *pic)
{
   if (!dec->copy_mode)
      Log(dec, "copy mode: pictures are decoded into an own buffer of pitch %u and copied\n", dec->pitch);
   dec->copy_mode = true;
   pic->direct = false;
   return EnsurePic(dec, &dec->own);
}

/* The engine parameters from the DXVA buffers and the scan header. */
static int MakeParams(DEC *dec, const SUNXI_DXVA_PicParams_MJPEG *pp, const SUNXI_DXVA_QMatrix_MJPEG *qm,
                      const SUNXI_DXVA_HuffmanTable_MJPEG *ht, const uint8_t *bits, size_t bytes, PIC *pic)
{
   SUNXI_VE_JPEG_PARAMS *v = &pic->v;
   memset(v, 0, sizeof(*v));
   const unsigned nc = pp->numComponents;
   if (pp->bitDepth != 8 || (nc != 1 && nc != 3))
      return SUNXI_DXVA_UNSUPPORTED;
   if (pp->width == 0 || pp->height == 0 || pp->width > dec->width || pp->height > dec->height)
      return pp->width > MAX_SIZE || pp->height > MAX_SIZE ? SUNXI_DXVA_UNSUPPORTED : SUNXI_DXVA_ERR;
   for (int s = 1; s < 4; ++s)
      if (pp->scanSize[s] != 0)
         return SUNXI_DXVA_UNSUPPORTED;   /* progressive / more than one scan */
   const size_t at = pp->scanOffset[0], size = pp->scanSize[0];
   if (at > bytes || size > bytes - at || size < 8)
      return SUNXI_DXVA_ERR;
   const uint8_t *s = bits + at;
   const unsigned ls = (unsigned)s[2] << 8 | s[3];
   if (s[0] != 0xFF || s[1] != 0xDA || ls < 6 || 2u + ls > size)
      return SUNXI_DXVA_ERR;
   const unsigned ns = s[4];
   if (ns == 0 || ns > 4 || ls != 6u + 2u * ns)
      return SUNXI_DXVA_ERR;
   if (ns != nc)
      return SUNXI_DXVA_UNSUPPORTED;      /* a non-interleaved scan */
   unsigned td[3], ta[3];
   for (unsigned k = 0; k < ns; ++k) {
      if (s[5 + 2 * k] != pp->componentIdentifier[k])
         return SUNXI_DXVA_UNSUPPORTED;   /* scan order other than Y, Cb, Cr */
      td[k] = s[6 + 2 * k] >> 4;
      ta[k] = s[6 + 2 * k] & 15u;
      if (td[k] > 3 || ta[k] > 3)
         return SUNXI_DXVA_ERR;
   }
   const uint8_t *tail = s + 5 + 2 * ns;
   if (tail[0] != 0 || tail[1] != 63 || tail[2] != 0)
      return SUNXI_DXVA_UNSUPPORTED;      /* not sequential DCT */
   pic->grey = nc == 1;
   if (!pic->grey && (td[2] != td[1] || ta[2] != ta[1] ||
                      pp->quantizationTableSelector[2] != pp->quantizationTableSelector[1]))
      return SUNXI_DXVA_UNSUPPORTED;      /* the third component with tables of its own */

   /* quantiser tables (Annex K when the host sends none) */
   const unsigned qy = pp->quantizationTableSelector[0], qc = pic->grey ? qy : pp->quantizationTableSelector[1];
   if (qy > 3 || qc > 3)
      return SUNXI_DXVA_ERR;
   for (int i = 0; i < 64; ++i) {
      unsigned y, c;
      if (qm) {
         y = qm->quantvals[qy][i];
         c = qm->quantvals[qc][i];
      } else {
         static const uint8_t zz[64] = {
            0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
            35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63 };
         y = kStdQuantLuma[zz[i]];
         c = pic->grey ? y : kStdQuantChroma[zz[i]];
      }
      if (y > 255 || c > 255)
         return SUNXI_DXVA_UNSUPPORTED;   /* 16-bit tables */
      if (y == 0 || c == 0)
         return SUNXI_DXVA_ERR;
      v->QuantLuma[i] = (uint8_t)y;
      v->QuantChroma[i] = (uint8_t)c;
   }

   /* Huffman tables (Annex K when the host sends none: slot 0 luminance, slot 1 chrominance) */
   HTAB t[4];
   const unsigned cdc = pic->grey ? td[0] : td[1], cac = pic->grey ? ta[0] : ta[1];
   if (ht) {
      t[0] = (HTAB){ ht->bits_dc[td[0]], ht->table_dc[td[0]] };
      t[1] = (HTAB){ ht->bits_ac[ta[0]], ht->table_ac[ta[0]] };
      t[2] = (HTAB){ ht->bits_dc[cdc], ht->table_dc[cdc] };
      t[3] = (HTAB){ ht->bits_ac[cac], ht->table_ac[cac] };
   } else {
      const HTAB dc[2] = { { kStdDcLumaBits, kStdDcLumaVals }, { kStdDcChromaBits, kStdDcChromaVals } };
      const HTAB ac[2] = { { kStdAcLumaBits, kStdAcLumaVals }, { kStdAcChromaBits, kStdAcChromaVals } };
      if (td[0] > 1 || ta[0] > 1 || cdc > 1 || cac > 1)
         return SUNXI_DXVA_ERR;
      t[0] = dc[td[0]];
      t[1] = ac[ta[0]];
      t[2] = dc[cdc];
      t[3] = ac[cac];
   }
   if (!BuildHuffmanImage(v->Huffman, &t[0], &t[1], &t[2], &t[3]))
      return SUNXI_DXVA_ERR;

   static const uint8_t kFormat[3] = { SUNXI_VE_JPEG_420, SUNXI_VE_JPEG_422, SUNXI_VE_JPEG_444 };
   v->Format = pic->grey ? (uint8_t)SUNXI_VE_JPEG_444 : kFormat[dec->chroma];
   v->Grey = pic->grey;
   v->RestartInterval = pp->restartInterval;
   Geometry(dec, v->Format, pp->width, pp->height);
   v->McuColumns = dec->mcu_cols;
   v->McuRows = dec->mcu_rows;
   pic->scan_bytes = size;
   pic->data_offset = 2u + ls;
   return SUNXI_DXVA_OK;
}

int sunxi_dxva_mjpeg_decode(sunxi_dxva_mjpeg *dec, const sunxi_dxva_surface *surfaces, unsigned surface_count,
                            unsigned cur, const SUNXI_DXVA_PicParams_MJPEG *pp, const SUNXI_DXVA_QMatrix_MJPEG *qm,
                            const SUNXI_DXVA_HuffmanTable_MJPEG *ht, const uint8_t *bitstream, size_t bitstream_bytes)
{
   if (!dec || !surfaces || !pp || !bitstream || bitstream_bytes == 0u)
      return SUNXI_DXVA_ERR;
   if (surface_count == 0u || surface_count > MAX_DXVA_INDEX || cur >= surface_count)
      return SUNXI_DXVA_ERR;
   PIC pic;
   memset(&pic, 0, sizeof(pic));
   pic.cur = cur;
   int rc = MakeParams(dec, pp, qm, ht, bitstream, bitstream_bytes, &pic);
   if (rc) {
      Log(dec, "picture %s (%ux%u, %u components, %u bits)\n", rc == SUNXI_DXVA_UNSUPPORTED ? "not supported" : "malformed",
          pp->width, pp->height, (unsigned)pp->numComponents, (unsigned)pp->bitDepth);
      return rc;
   }
   rc = SurfaceInfo(dec, cur, surfaces, surface_count, &pic.surf);
   if (rc) {
      Log(dec, "target surface %u unusable (%d)\n", cur, rc);
      return rc;
   }
   pic.direct = !dec->copy_mode && DirectOk(dec, &pic.surf);
   if (!pic.direct) {
      rc = UseOwnPicture(dec, &pic);
      if (rc)
         return rc;
   }
   rc = CopyScan(dec, bitstream + pp->scanOffset[0], pic.scan_bytes);
   if (rc)
      return rc;
   for (int attempt = 0; attempt < 3; ++attempt) {
      if (pic.grey)
         GreyChroma(dec, &pic);
      rc = DecodeScan(dec, &pic);
      if (rc == PIC_DIRECT_REFUSED) {
         rc = UseOwnPicture(dec, &pic);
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
   if (!pic.direct) {
      dec->own.surface = (int)cur;
      rc = ExportPicture(dec, &dec->own, &pic.surf);
   }
   return rc;
}

/* ---- decoder ------------------------------------------------------------------------------------ */

bool sunxi_dxva_mjpeg_available(void)
{
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   return st == 0u && q.ve_bound && (q.ve_codecs & 0x20u);   /* ve_codecs bit 5 */
}

int sunxi_dxva_mjpeg_create(unsigned width, unsigned height, sunxi_mjpeg_chroma chroma, sunxi_dxva_mjpeg **out)
{
   if (!out)
      return SUNXI_DXVA_ERR;
   *out = NULL;
   if (width == 0u || height == 0u || width > MAX_SIZE || height > MAX_SIZE || (unsigned)chroma > SUNXI_MJPEG_444)
      return SUNXI_DXVA_UNSUPPORTED;
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   if (st != 0u || !q.ve_bound || !(q.ve_codecs & 0x20u)) {
      Log(NULL, "no JPEG video engine: NTSTATUS 0x%08x, bound %u, codecs 0x%x\n", (unsigned)st, q.ve_bound, q.ve_codecs);
      return SUNXI_DXVA_NO_DEVICE;
   }
   DEC *dec = (DEC *)calloc(1, sizeof(*dec));
   if (!dec)
      return SUNXI_DXVA_NO_MEMORY;
   dec->req = (uint8_t *)calloc(1, sizeof(SUNXI_GPU_ESC_ACCEL_VE_JPEG) + sizeof(SUNXI_VE_JPEG_DESC));
   if (!dec->req) {
      free(dec);
      return SUNXI_DXVA_NO_MEMORY;
   }
   dec->width = width;
   dec->height = height;
   dec->chroma = chroma;
   dec->format = ~0u;
   dec->own.surface = -1;
   dec->iommu = (q.ve_flags & SUNXI_GPU_ACCEL_VE_FLAG_IOMMU) != 0u;
   dec->contiguous = !dec->iommu;
   const uint32_t bst = BoCreate(&dec->bitstream, BITSTREAM_MIN_BYTES, EngineFlags(dec));
   if (bst) {
      const int rc = NoMemory(dec, "the bitstream", BITSTREAM_MIN_BYTES, bst);
      free(dec->req);
      free(dec);
      return rc;
   }
   Log(dec, "decoder %ux%u, %s (%s)\n", width, height, chroma == SUNXI_MJPEG_420 ? "4:2:0" : chroma == SUNXI_MJPEG_422 ? "4:2:2" : "4:4:4",
       dec->iommu ? "any BO through the IOMMU" : "contiguous BOs only");
   *out = dec;
   return SUNXI_DXVA_OK;
}

void sunxi_dxva_mjpeg_destroy(sunxi_dxva_mjpeg *dec)
{
   if (!dec)
      return;
   FreeStream(dec);
   free(dec->req);
   free(dec);
}
