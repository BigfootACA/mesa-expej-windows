/*
 * sunxi_dxva_mpeg4.c: MPEG-4 Part 2 / short header / H.263 / Sorenson Spark
 * decoding on the MPEG engine of the Allwinner A733 video engine, through
 * sunxi_gpu's SunxiGpuEscAccelVeMpeg4 escape. Contract: sunxi_dxva_mpeg4.h.
 *
 * The picture comes parsed (sunxi_mpeg4_parse.h): the engine parameters
 * and its packets. The VOP is copied once into the bitstream BO and every
 * packet goes to the engine as one SUNXI_VE_MPEG4_DESC
 * (drivers/multimedia/sunxi_cedar_ve/ve_hw.h): the engine starts at the
 * packet's first macroblock and bit and stops after its macroblocks, as
 * the vendor library restarts it at each resync marker / GOB.
 *
 * The MB-info, DC/AC and not-coded-flag buffers carry state from a P-VOP
 * to the B-VOPs that follow it, so there is one set per stream: one BO
 * (aux), the three at 1 KiB boundaries. Without the IOMMU the engine's
 * aux address fields need it below 2 GiB (ve_hw.h), including when the
 * decoder migrates from scattered pages after an IOVA allocation failure.
 *
 * References: P / S = the forward one, B = both, a missing one = the
 * current frame (the engine's rule, as for MPEG-2).
 *
 * Memory, direct and copy mode: as sunxi_dxva_mpeg12.c.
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

#include "sunxi_dxva_mpeg4.h"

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
#define BITSTREAM_MAX (16u << 20)
#define LOG_LIMIT 32u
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

struct sunxi_dxva_mpeg4 {
   unsigned width, height;

   bool configured;
   unsigned mbw, mbh;
   uint32_t pitch, rows, luma_bytes, frame_bytes;
   uint32_t row_bytes;          /* align16 coded width: what a texture row must hold, what a copy moves; pitch = align64 */
   uint32_t aux_dcac, aux_ncf;          /* offsets in aux (MB info at 0) */
   VBO bitstream, aux;

   SLOT slots[MAX_SLOTS];
   uint64_t clock;
   bool copy_mode, iommu, contiguous;

   /* the DXVA path: matrices in effect (zigzag), the last reference's type, the picture it builds */
   uint8_t intra[64], nonintra[64];
   unsigned last_ref_type;
   sunxi_mpeg4_picture *dxva_pic;

   uint8_t *req;
   unsigned logged;
};

typedef struct sunxi_dxva_mpeg4 DEC;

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
   int n = snprintf(msg, sizeof(msg), "sunxi_dxva_mpeg4: ");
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
   /* Older kernels ignore the flag. Fail before submitting a bad address. */
   if ((flags & SUNXI_GPU_BO_FLAG_BELOW_2G) &&
       (c.phys_addr >= SUNXI_VE_MPEG4_AUX_LIMIT || c.size_bytes > SUNXI_VE_MPEG4_AUX_LIMIT - c.phys_addr)) {
      BoFree(bo);
      return NT_NOT_SUPPORTED;
   }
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
   const uint32_t base = SUNXI_GPU_BO_FLAG_CONTIGUOUS | SUNXI_GPU_BO_FLAG_BELOW_4G |
                         (bo == &dec->aux ? SUNXI_GPU_BO_FLAG_BELOW_2G : 0u);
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

/* ---- buffers of a stream ----------------------------------------------------------------- */

static void FreeStream(DEC *dec)
{
   for (unsigned i = 0; i < MAX_SLOTS; ++i) {
      BoFree(&dec->slots[i].pic);
      memset(&dec->slots[i], 0, sizeof(dec->slots[i]));
      dec->slots[i].surface = -1;
   }
   BoFree(&dec->bitstream);
   BoFree(&dec->aux);
   dec->configured = false;
}

static uint32_t Align1K(uint32_t v)
{
   return (v + SUNXI_VE_MPEG4_AUX_ALIGN - 1u) & ~(SUNXI_VE_MPEG4_AUX_ALIGN - 1u);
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
   const SUNXI_VE_MPEG4_AUX_SIZES a = SunxiVeHwMpeg4AuxBytes(mbw, mbh);
   dec->aux_dcac = Align1K(a.MbInfo);
   dec->aux_ncf = dec->aux_dcac + Align1K(a.DcAc);
   const uint32_t auxBytes = dec->aux_ncf + a.NotCoded;
   uint32_t st = BoCreate(&dec->bitstream, BITSTREAM_MIN_BYTES, EngineFlags(dec));
   if (st)
      return NoMemory(dec, "the bitstream", BITSTREAM_MIN_BYTES, st);
   st = BoCreate(&dec->aux, auxBytes, EngineFlags(dec) | (dec->contiguous ? SUNXI_GPU_BO_FLAG_BELOW_2G : 0u));
   if (st)
      return NoMemory(dec, "the MB info / DC-AC / not-coded buffers", auxBytes, st);
   memset(dec->aux.map, 0, (size_t)dec->aux.bytes);
   dec->configured = true;
   dec->copy_mode = false;
   Log(dec, "stream %ux%u macroblocks, %s buffers\n", mbw, mbh, dec->contiguous ? "contiguous" : "IOMMU-mapped");
   return SUNXI_DXVA_OK;
}

static int MigrateToContiguous(DEC *dec)
{
   dec->contiguous = true;
   Log(dec, "the kernel refused IOMMU-mapped buffers: moving the decoder's buffers into contiguous memory\n");
   int rc = MakeContiguous(dec, &dec->bitstream, "the bitstream");
   if (!rc)
      rc = MakeContiguous(dec, &dec->aux, "the MB info / DC-AC / not-coded buffers");
   for (unsigned i = 0; !rc && i < MAX_SLOTS; ++i)
      rc = MakeContiguous(dec, &dec->slots[i].pic, "a picture");
   return rc;
}

/* ---- one picture ------------------------------------------------------------------------ */

typedef struct {
   unsigned cur;
   int ref[2];                  /* forward, backward surface; -1: the current frame */
   int slot[3];                 /* current, forward, backward */
   bool direct;
   SURF surf[3];
} PIC;

static int AssignSlots(DEC *dec, PIC *pic)
{
   bool need[MAX_SLOTS];
   memset(need, 0, sizeof(need));
   for (int k = 0; k < 2; ++k) {
      pic->slot[k + 1] = pic->ref[k] >= 0 ? FindSlot(dec, (unsigned)pic->ref[k]) : -1;
      if (pic->slot[k + 1] >= 0)
         need[pic->slot[k + 1]] = true;
   }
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
   int s = FindSlot(dec, pic->cur);
   if (s < 0 || need[s])
      s = TakeSlot(dec, need);
   if (s < 0)
      return SUNXI_DXVA_ERR;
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
      if (k > 0 && !slot->own_valid) {
         SURF t;
         if (SurfaceInfo(dec, (unsigned)slot->surface, surfaces, count, &t) == SUNXI_DXVA_OK)
            ImportPicture(dec, slot, &t);
      }
   }
   return SUNXI_DXVA_OK;
}

/* The VOP into the bitstream BO; SUNXI_DXVA_OK or an error. */
static int CopyVop(DEC *dec, const uint8_t *vop, size_t bytes)
{
   if (bytes == 0u || bytes > BITSTREAM_MAX)
      return bytes ? SUNXI_DXVA_UNSUPPORTED : SUNXI_DXVA_ERR;
   const uint64_t need = bytes + 2u * SUNXI_VE_MPEG_BITSTREAM_TAIL;
   if (need > dec->bitstream.bytes) {
      BoFree(&dec->bitstream);
      const uint64_t want = PageUp(need + (need >> 2));
      const uint32_t st = BoCreate(&dec->bitstream, want, EngineFlags(dec));
      if (st)
         return NoMemory(dec, "the bitstream", want, st);
   }
   memcpy(dec->bitstream.map, vop, bytes);
   memset(dec->bitstream.map + bytes, 0, 2u * SUNXI_VE_MPEG_BITSTREAM_TAIL);
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
   return SUNXI_DXVA_OK;
}

/* Every packet of the picture; the memory refusals of the first one let the caller change modes. */
static int DecodePackets(DEC *dec, PIC *pic, const sunxi_mpeg4_picture *mp)
{
   SUNXI_GPU_ESC_ACCEL_VE_MPEG4 *req = (SUNXI_GPU_ESC_ACCEL_VE_MPEG4 *)dec->req;
   SUNXI_VE_MPEG4_DESC *d = (SUNXI_VE_MPEG4_DESC *)(req + 1);
   for (unsigned k = 0; k < mp->packet_count; ++k) {
      const sunxi_mpeg4_packet *pk = &mp->packets[k];
      memset(dec->req, 0, sizeof(*req) + sizeof(*d));
      req->desc_abi = SUNXI_VE_MPEG4_DESC_ABI;
      req->desc_bytes = (uint32_t)sizeof(*d);
      req->bitstream_bo = dec->bitstream.handle;
      req->aux_bo = dec->aux.handle;
      d->BitstreamPhys = 0;
      d->BitstreamBytes = mp->bytes;
      d->Pitch = pic->direct ? pic->surf[0].stride : dec->pitch;
      d->StartBit = pk->start_bit;
      d->FirstMb = pk->first_mb;
      d->MbCount = pk->mb_count;
      d->Quantizer = pk->quantizer;
      d->Mpeg4 = mp->v;
      d->Mpeg4.MbInfoPhys = 0;
      d->Mpeg4.DcAcPhys = dec->aux_dcac;
      d->Mpeg4.NotCodedPhys = dec->aux_ncf;
      for (int j = 0; j < 3; ++j) {
         SUNXI_VE_MPEG12_FRAME *f = &d->Mpeg4.Frames[j];
         memset(f, 0, sizeof(*f));
         if (pic->slot[j] < 0)
            continue;      /* a reference that is the current frame */
         if (pic->direct) {
            req->picture_bo[j] = pic->surf[j].handle;
            f->LumaPhys = pic->surf[j].base;
            f->ChromaPhys = pic->surf[j].base + (uint64_t)pic->surf[j].stride * pic->surf[j].height;
         } else {
            req->picture_bo[j] = dec->slots[pic->slot[j]].pic.handle;
            f->LumaPhys = 0;
            f->ChromaPhys = dec->luma_bytes;
         }
      }
      const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelVeMpeg4, dec->req,
                                                         (uint32_t)(sizeof(*req) + sizeof(*d)));
      if (DeviceGone(st)) {
         Log(dec, "video engine escape: NTSTATUS 0x%08x\n", (unsigned)st);
         return SUNXI_DXVA_NO_DEVICE;
      }
      const bool memoryRefused = st != 0u || req->check == SunxiVeSliceAddressAbove4G ||
                                 req->check == SunxiVeSliceBadAlignment || (req->check == 0u && !req->fits);
      if (k == 0 && pic->direct && memoryRefused) {
         Log(dec, "the kernel refused the textures (NTSTATUS 0x%08x, check %u, fits %u): decoding into own buffers\n",
             (unsigned)st, req->check, req->fits);
         return PIC_DIRECT_REFUSED;
      }
      if (k == 0 && memoryRefused && !dec->contiguous) {
         Log(dec, "packet refused with IOMMU-mapped buffers (NTSTATUS 0x%08x, check %u, fits %u)\n", (unsigned)st,
             req->check, req->fits);
         return PIC_SCATTER_REFUSED;
      }
      if (st != 0u || req->check != 0u || !req->fits) {
         Log(dec, "packet %u refused: NTSTATUS 0x%08x, check %u, fits %u%s\n", k, (unsigned)st, req->check, req->fits,
             req->check == SunxiVeSliceAddressAbove4G && dec->contiguous ? " (aux buffers above 2 GiB?)" : "");
         return SUNXI_DXVA_ERR;
      }
      if ((req->irq_status & SUNXI_VE_MPEG_STAT_INT_MASK) != SUNXI_VE_MPEG_STAT_SUCCESS) {
         Log(dec, "packet %u (MB %u, %u MBs): engine status 0x%x after %u macroblocks\n", k, pk->first_mb, pk->mb_count,
             req->irq_status, req->decoded_mbs);
         return SUNXI_DXVA_ERR;
      }
   }
   return SUNXI_DXVA_OK;
}

int sunxi_dxva_mpeg4_decode(sunxi_dxva_mpeg4 *dec, const sunxi_dxva_surface *surfaces, unsigned surface_count,
                            unsigned cur, unsigned fwd, unsigned bwd,
                            const sunxi_mpeg4_picture *mp, const uint8_t *vop)
{
   if (!dec || !surfaces || !mp || !vop)
      return SUNXI_DXVA_ERR;
   if (!mp->coded)
      return SUNXI_DXVA_OK;
   if (surface_count == 0u || surface_count > MAX_DXVA_INDEX || cur >= surface_count || mp->packet_count == 0u ||
       mp->packet_count > SUNXI_MPEG4_MAX_PACKETS)
      return SUNXI_DXVA_ERR;
   const SUNXI_VE_MPEG4_PARAMS *v = &mp->v;
   if (v->WidthInMbs == 0u || v->HeightInMbs == 0u || v->WidthInMbs > SUNXI_VE_MPEG4_MAX_MBS ||
       v->HeightInMbs > SUNXI_VE_MPEG_MAX_MBS || mp->width > dec->width || mp->height > dec->height) {
      Log(dec, "picture %ux%u (%ux%u MBs) outside the decoder's %ux%u\n", mp->width, mp->height, v->WidthInMbs,
          v->HeightInMbs, dec->width, dec->height);
      return SUNXI_DXVA_UNSUPPORTED;
   }

   PIC pic;
   memset(&pic, 0, sizeof(pic));
   pic.cur = cur;
   pic.ref[0] = pic.ref[1] = -1;
   if (v->VopCodingType != SUNXI_VE_MPEG4_VOP_I) {
      if (fwd == SUNXI_DXVA_MPEG4_NONE || fwd >= surface_count || fwd == cur) {
         Log(dec, "%s VOP without a forward reference (%u, current %u)\n",
             v->VopCodingType == SUNXI_VE_MPEG4_VOP_B ? "B" : "P", fwd, cur);
         return SUNXI_DXVA_ERR;
      }
      pic.ref[0] = (int)fwd;
   }
   if (v->VopCodingType == SUNXI_VE_MPEG4_VOP_B) {
      if (bwd == SUNXI_DXVA_MPEG4_NONE || bwd >= surface_count || bwd == cur) {
         Log(dec, "B VOP without its backward reference (%u, current %u)\n", bwd, cur);
         return SUNXI_DXVA_ERR;
      }
      pic.ref[1] = (int)bwd;
   }
   int rc = Configure(dec, v->WidthInMbs, v->HeightInMbs);
   if (rc)
      return rc;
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
   rc = CopyVop(dec, vop, mp->bytes);
   if (rc)
      return rc;
   for (int attempt = 0; attempt < 3; ++attempt) {
      rc = DecodePackets(dec, &pic, mp);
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

/* ---- the DXVA path (MPEG4PT2_VLD_SIMPLE / _ADVSIMPLE_NOGMC) -------------------------------- */

_Static_assert(sizeof(SUNXI_DXVA_PicParams_MPEG4_PART2) == 62, "DXVA_PicParams_MPEG4_PART2 (pack 1)");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MPEG4_PART2, wDecodedPictureIndex) == 3, "wDecodedPictureIndex");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MPEG4_PART2, vop_time_increment_resolution) == 11, "time resolution");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MPEG4_PART2, TRB) == 13 &&
                  offsetof(SUNXI_DXVA_PicParams_MPEG4_PART2, TRD) == 21, "TRB / TRD");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MPEG4_PART2, wPicFlagBitFields) == 29, "wPicFlagBitFields");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MPEG4_PART2, vop_width) == 33, "vop_width");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MPEG4_PART2, wSpriteBitFields) == 37, "wSpriteBitFields");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MPEG4_PART2, warping_mv) == 39, "warping_mv");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MPEG4_PART2, wFcodeBitFields) == 55, "wFcodeBitFields");
_Static_assert(offsetof(SUNXI_DXVA_PicParams_MPEG4_PART2, StatusReportFeedbackNumber) == 56, "StatusReportFeedbackNumber");

int sunxi_dxva_mpeg4_decode_dxva(sunxi_dxva_mpeg4 *dec, const sunxi_dxva_surface *surfaces, unsigned surface_count,
                                 const SUNXI_DXVA_PicParams_MPEG4_PART2 *pp, const DXVA_QmatrixData *qm,
                                 const DXVA_SliceInfo *slices, unsigned slice_count,
                                 const uint8_t *bitstream, size_t bitstream_bytes)
{
   if (!dec || !surfaces || !pp || !slices || slice_count == 0u || !bitstream || bitstream_bytes == 0u)
      return SUNXI_DXVA_ERR;
   if (slice_count > SUNXI_MPEG4_MAX_PACKETS || bitstream_bytes > BITSTREAM_MAX)
      return SUNXI_DXVA_UNSUPPORTED;
   const unsigned f = pp->wPicFlagBitFields;
   if (!SUNXI_DXVA_MPEG4_PIC_VOP_CODED(f))
      return SUNXI_DXVA_OK;              /* a not-coded VOP: nothing to decode */
   if (SUNXI_DXVA_MPEG4_PIC_PARTITIONED(f) || SUNXI_DXVA_MPEG4_PIC_RVLC(f) || SUNXI_DXVA_MPEG4_PIC_REDUCED_RES(f) ||
       pp->vop_coding_type == SUNXI_VE_MPEG4_VOP_S) {
      Log(dec, "VOP not supported (flags 0x%04x, type %u)\n", f, (unsigned)pp->vop_coding_type);
      return SUNXI_DXVA_UNSUPPORTED;     /* no hardware path; GMC: affine transform not done */
   }
   if (pp->vop_coding_type > SUNXI_VE_MPEG4_VOP_B || pp->vop_width == 0u || pp->vop_height == 0u ||
       pp->vop_time_increment_resolution == 0u)
      return SUNXI_DXVA_ERR;

   /* matrices: new ones replace the ones in effect */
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

   if (!dec->dxva_pic) {
      dec->dxva_pic = (sunxi_mpeg4_picture *)malloc(sizeof(*dec->dxva_pic));
      if (!dec->dxva_pic)
         return SUNXI_DXVA_NO_MEMORY;
   }
   sunxi_mpeg4_picture *pic = dec->dxva_pic;
   memset(pic, 0, offsetof(sunxi_mpeg4_picture, packets));
   SUNXI_VE_MPEG4_PARAMS *v = &pic->v;
   const unsigned type = pp->vop_coding_type;
   const unsigned mbw = (pp->vop_width + 15u) / 16u, mbh = (pp->vop_height + 15u) / 16u;
   if (mbw > SUNXI_VE_MPEG4_MAX_MBS || mbh > SUNXI_VE_MPEG_MAX_MBS)
      return SUNXI_DXVA_UNSUPPORTED;
   pic->width = pp->vop_width;
   pic->height = pp->vop_height;
   pic->coded = true;
   pic->reference = type != SUNXI_VE_MPEG4_VOP_B;
   pic->offset = 0;
   pic->bytes = (uint32_t)bitstream_bytes;
   v->WidthInMbs = (uint16_t)mbw;
   v->HeightInMbs = (uint16_t)mbh;
   v->BoundaryWidth = (uint16_t)(mbw * 16u);
   v->BoundaryHeight = (uint16_t)(mbh * 16u);
   v->VopCodingType = (uint8_t)type;
   v->ColocatedVopType = type == SUNXI_VE_MPEG4_VOP_B ? (uint8_t)dec->last_ref_type : 0u;
   v->ShortVideoHeader = pp->short_video_header ? 1u : 0u;
   v->H263Escape = v->ShortVideoHeader;
   if (v->ShortVideoHeader) {
      /* sunxi extension (sunxi_dxva_mpeg4.h): baseline H.263 / FLV1 through this profile */
      v->H263Umv = (pp->Reserved16BitsA & SUNXI_DXVA_MPEG4_EXT_H263_UMV) ? 1u : 0u;
      v->H263Pmv = (pp->Reserved16BitsA & SUNXI_DXVA_MPEG4_EXT_H263_PMV) ? 1u : 0u;
      v->SorensonEscape = (pp->Reserved16BitsA & SUNXI_DXVA_MPEG4_EXT_SORENSON_ESC) ? 1u : 0u;
   }
   v->FcodeForward = type != SUNXI_VE_MPEG4_VOP_I ? (uint8_t)SUNXI_DXVA_MPEG4_FCODE_FORWARD(pp->wFcodeBitFields) : 0u;
   v->FcodeBackward = type == SUNXI_VE_MPEG4_VOP_B ? (uint8_t)SUNXI_DXVA_MPEG4_FCODE_BACKWARD(pp->wFcodeBitFields) : 0u;
   if (v->ShortVideoHeader && type == SUNXI_VE_MPEG4_VOP_P && v->FcodeForward == 0u)
      v->FcodeForward = 1u;              /* short header: f_code 1 */
   v->IntraDcVlcThr = (uint8_t)SUNXI_DXVA_MPEG4_PIC_DC_VLC_THR(f);
   v->RoundingType = type == SUNXI_VE_MPEG4_VOP_P ? (uint8_t)SUNXI_DXVA_MPEG4_PIC_ROUNDING(f) : 0u;
   v->Interlaced = (uint8_t)SUNXI_DXVA_MPEG4_PIC_INTERLACED(f);
   v->TopFieldFirst = v->Interlaced ? (uint8_t)SUNXI_DXVA_MPEG4_PIC_TOP_FIELD_FIRST(f) : 0u;
   v->AlternateVerticalScan = v->Interlaced ? (uint8_t)SUNXI_DXVA_MPEG4_PIC_ALT_VSCAN(f) : 0u;
   v->ResyncMarkerDisable = v->ShortVideoHeader ? 1u : (uint8_t)SUNXI_DXVA_MPEG4_PIC_RESYNC_DISABLE(f);
   v->QuarterSample = (uint8_t)SUNXI_DXVA_MPEG4_PIC_QUARTER_SAMPLE(f);
   v->QuantType = (uint8_t)SUNXI_DXVA_MPEG4_PIC_QUANT_TYPE(f);
   v->QpelRounding = SUNXI_VE_MPEG4_QPEL_XVID;   /* DXVA does not say which encoder (notes §2.1) */
   if (type == SUNXI_VE_MPEG4_VOP_B) {
      if (pp->TRD[0] == 0u || pp->TRB[0] == 0u || pp->TRB[0] >= pp->TRD[0] || pp->TRD[0] > 0xFFFFu)
         return SUNXI_DXVA_ERR;
      v->Trd = (uint16_t)pp->TRD[0];
      v->Trb = (uint16_t)pp->TRB[0];
      const UINT fd = pp->TRD[1] * 2u, fb = pp->TRB[1] * 2u;   /* field periods */
      v->TrdField = (uint8_t)(fd > 255u ? 255u : fd);
      v->TrbField = (uint8_t)(fb > 255u ? 255u : fb);
   }
   if (v->QuantType) {
      memcpy(v->IntraMatrix, dec->intra, 64);
      memcpy(v->NonIntraMatrix, dec->nonintra, 64);
   }

   /* the packets */
   const unsigned mbs = mbw * mbh;
   for (unsigned k = 0; k < slice_count; ++k) {
      const DXVA_SliceInfo *s = &slices[k];
      const uint64_t bit = (uint64_t)s->dwSliceDataLocation * 8u + s->bStartCodeBitOffset + s->wMBbitOffset;
      const unsigned first = (unsigned)s->wVerticalPosition * mbw + s->wHorizontalPosition;
      unsigned quant = s->wQuantizerScaleCode;
      if (quant == 0u && k == 0u)
         quant = pp->vop_quant;
      if (bit >= (uint64_t)bitstream_bytes * 8u || s->wHorizontalPosition >= mbw || first >= mbs || quant == 0u ||
          quant > 31u || (k > 0 && first <= pic->packets[k - 1].first_mb)) {
         Log(dec, "slice %u: bit %llu, MB (%u, %u), quantiser %u\n", k, (unsigned long long)bit,
             (unsigned)s->wHorizontalPosition, (unsigned)s->wVerticalPosition, quant);
         return SUNXI_DXVA_ERR;
      }
      sunxi_mpeg4_packet *pk = &pic->packets[k];
      pk->start_bit = (uint32_t)bit;
      pk->first_mb = (uint16_t)first;
      pk->mb_count = s->wNumberMBsInSlice;
      pk->quantizer = (uint8_t)quant;
   }
   pic->packet_count = slice_count;
   if (slice_count == 1u && !v->ResyncMarkerDisable && pic->packets[0].first_mb == 0u) {
      /* the whole VOP as one slice: its video packets from the resync markers */
      const int rc = sunxi_mpeg4_find_packets(pic, bitstream, bitstream_bytes, pp->vop_time_increment_resolution);
      if (rc) {
         Log(dec, "the VOP's video packets do not parse\n");
         return rc;
      }
   } else {
      for (unsigned k = 0; k < slice_count; ++k) {
         sunxi_mpeg4_packet *pk = &pic->packets[k];
         const unsigned end = k + 1 < slice_count ? pic->packets[k + 1].first_mb : mbs;
         if (pk->mb_count == 0u || pk->first_mb + pk->mb_count > end)
            pk->mb_count = (uint16_t)(end - pk->first_mb);
      }
   }

   const int rc = sunxi_dxva_mpeg4_decode(dec, surfaces, surface_count, pp->wDecodedPictureIndex,
                                          type != SUNXI_VE_MPEG4_VOP_I ? pp->wForwardRefPictureIndex : SUNXI_DXVA_MPEG4_NONE,
                                          type == SUNXI_VE_MPEG4_VOP_B ? pp->wBackwardRefPictureIndex : SUNXI_DXVA_MPEG4_NONE,
                                          pic, bitstream);
   if (rc == SUNXI_DXVA_OK && pic->reference)
      dec->last_ref_type = type;
   return rc;
}

/* ---- decoder ------------------------------------------------------------------------------ */

bool sunxi_dxva_mpeg4_available(void)
{
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   return st == 0u && q.ve_bound && (q.ve_codecs & 0x10u /* ve_codecs bit 4 */);
}

int sunxi_dxva_mpeg4_create(unsigned width, unsigned height, sunxi_dxva_mpeg4 **out)
{
   if (!out)
      return SUNXI_DXVA_ERR;
   *out = NULL;
   if (width == 0u || height == 0u || width > SUNXI_VE_MPEG4_MAX_MBS * 16u || height > SUNXI_VE_MPEG_MAX_MBS * 16u)
      return SUNXI_DXVA_UNSUPPORTED;
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   if (st != 0u || !q.ve_bound || !(q.ve_codecs & 0x10u /* ve_codecs bit 4 */)) {
      Log(NULL, "no MPEG-4 video engine: NTSTATUS 0x%08x, bound %u, codecs 0x%x\n", (unsigned)st, q.ve_bound,
          q.ve_codecs);
      return SUNXI_DXVA_NO_DEVICE;
   }
   DEC *dec = (DEC *)calloc(1, sizeof(*dec));
   if (!dec)
      return SUNXI_DXVA_NO_MEMORY;
   dec->req = (uint8_t *)calloc(1, sizeof(SUNXI_GPU_ESC_ACCEL_VE_MPEG4) + sizeof(SUNXI_VE_MPEG4_DESC));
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
   {
      sunxi_mpeg4_parser defaults;   /* its matrices: the MPEG-4 defaults in zigzag order */
      sunxi_mpeg4_parser_init(&defaults, SUNXI_MPEG4_STREAM_MPEG4, -1);
      memcpy(dec->intra, defaults.intra, 64);
      memcpy(dec->nonintra, defaults.nonintra, 64);
   }
   dec->last_ref_type = SUNXI_VE_MPEG4_VOP_I;
   Log(dec, "decoder %ux%u (%s)\n", width, height, dec->iommu ? "any BO through the IOMMU" : "contiguous BOs only");
   *out = dec;
   return SUNXI_DXVA_OK;
}

void sunxi_dxva_mpeg4_destroy(sunxi_dxva_mpeg4 *dec)
{
   if (!dec)
      return;
   FreeStream(dec);
   free(dec->dxva_pic);
   free(dec->req);
   free(dec);
}
