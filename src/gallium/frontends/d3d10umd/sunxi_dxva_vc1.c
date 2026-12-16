/*
 * sunxi_dxva_vc1.c: VC-1 / WMV9 decoding on the VC-1 block of the
 * Allwinner A733 video engine, through sunxi_gpu's SunxiGpuEscAccelVeVc1
 * escape. Contract: sunxi_dxva_vc1.h.
 *
 * Per picture: the header is parsed again from the DXVA bitstream
 * (sunxi_vc1_parse.c), its bitplanes are packed into the bitplane part of
 * the decoder's aux buffer, the picture is copied into the bitstream BO and
 * one SUNXI_VE_VC1_DESC (drivers/multimedia/sunxi_cedar_ve/ve_hw.h) starts
 * the engine at the macroblock layer.
 *
 * The aux buffer (out/ref/ve-notes/vc1-a733-programming.md §3.1:
 * bitplanes, DC/AC prediction, MV info that a P picture leaves for the B
 * pictures after it) is one BO per stream.
 *
 * References (notes §2.8): V+50 (BWD) is the most recent anchor, V+48 (FWD)
 * the one before it. A P picture gets its reference in both (which slot the
 * engine reads for P is a board-test question, notes §9.4); a B picture the
 * past anchor in FWD and the future one in BWD.
 *
 * Copied, with the codec parts replaced, from sunxi_dxva_mpeg4.c (MIT,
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

#include "sunxi_dxva_vc1.h"
#include "sunxi_vc1_parse.h"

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
#define ALIGN_ENGINE SUNXI_VE_MPEG_OUT_ALIGN    /* the frames: 1 KiB (ve_hw_vc1.c) */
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

/* What a decoded picture leaves for the pictures that reference it. */
typedef struct {
   bool valid;
   bool rangeredfrm;            /* MP RANGEREDFRM: the engine scales it as a reference (PIC_CTRL bits 9 / 10) */
   bool intra;                  /* an I / BI anchor (PIC_CTRL bit 29 for the B pictures after it) */
} SURF_STATE;

struct sunxi_dxva_vc1 {
   unsigned width, height;

   bool configured;
   unsigned mbw, mbh;
   uint32_t pitch, rows, luma_bytes, frame_bytes;
   uint32_t row_bytes;          /* align16 coded width: what a texture row must hold, what a copy moves; pitch = align64 */
   VBO bitstream, aux;

   SLOT slots[MAX_SLOTS];
   uint64_t clock;
   bool copy_mode, iommu, contiguous;

   /* the stream */
   sunxi_vc1_seq seq;
   bool overlap_known;          /* DXVA says OVERLAP only on non-B pictures */
   sunxi_vc1_state state;
   SURF_STATE surf_state[MAX_DXVA_INDEX];
   uint8_t *scratch;            /* one plane, a byte per macroblock */

   uint8_t *req;
   unsigned logged;
};

typedef struct sunxi_dxva_vc1 DEC;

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
   int n = snprintf(msg, sizeof(msg), "sunxi_dxva_vc1: ");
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


/* SP/MP: 128 macroblocks wide (2048 pixels, notes §1.3), 8192 macroblocks (the 64 KiB MV-info buffer, §3.1). */
#define VC1_MAX_MBS_PICTURE 8192u

static int Configure(DEC *dec, unsigned mbw, unsigned mbh)
{
   if (dec->configured && dec->mbw == mbw && dec->mbh == mbh)
      return SUNXI_DXVA_OK;
   FreeStream(dec);
   free(dec->scratch);
   dec->scratch = (uint8_t *)malloc((size_t)mbw * mbh);
   if (!dec->scratch)
      return SUNXI_DXVA_NO_MEMORY;
   dec->mbw = mbw;
   dec->mbh = mbh;
   dec->row_bytes = mbw * 16u;
   dec->pitch = (dec->row_bytes + 63u) & ~63u;   /* own pictures: a multiple of 64 (sunxi_dxva_h264.c, Pitch) */
   dec->rows = mbh * 16u;
   dec->luma_bytes = dec->pitch * dec->rows;    /* a multiple of 1024 */
   dec->frame_bytes = dec->luma_bytes / 2u * 3u;
   dec->contiguous = !dec->iommu;
   uint32_t st = BoCreate(&dec->bitstream, BITSTREAM_MIN_BYTES, EngineFlags(dec));
   if (st)
      return NoMemory(dec, "the bitstream", BITSTREAM_MIN_BYTES, st);
   st = BoCreate(&dec->aux, SUNXI_VE_VC1_AUX_BYTES, EngineFlags(dec));
   if (st)
      return NoMemory(dec, "the bitplane / DC-AC / MV-info buffer", SUNXI_VE_VC1_AUX_BYTES, st);
   memset(dec->aux.map, 0, (size_t)dec->aux.bytes);
   BoSync(&dec->aux);
   memset(dec->surf_state, 0, sizeof(dec->surf_state));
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
      rc = MakeContiguous(dec, &dec->aux, "the bitplane / DC-AC / MV-info buffer");
   for (unsigned i = 0; !rc && i < MAX_SLOTS; ++i)
      rc = MakeContiguous(dec, &dec->slots[i].pic, "a picture");
   return rc;
}

/* ---- one picture ------------------------------------------------------------------------ */

typedef struct {
   unsigned cur;
   int ref[2];                  /* FWD (older anchor), BWD (most recent anchor) surface; -1: none */
   int slot[3];                 /* current, FWD, BWD (SUNXI_VE_VC1_CUR / _FWD / _BWD) */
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

/* The picture into the bitstream BO; SUNXI_DXVA_OK or an error. */
static int CopyPicture(DEC *dec, const uint8_t *data, size_t bytes)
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
   memcpy(dec->bitstream.map, data, bytes);
   memset(dec->bitstream.map + bytes, 0, 2u * SUNXI_VE_MPEG_BITSTREAM_TAIL);
   BoSync(&dec->bitstream);
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
   return SUNXI_DXVA_OK;
}

/* The engine on one picture; the memory refusals let the caller change modes. */
static int DecodePicture(DEC *dec, PIC *pic, const sunxi_vc1_picture *vp, uint32_t picCtrl, uint32_t bytes)
{
   SUNXI_GPU_ESC_ACCEL_VE_VC1 *req = (SUNXI_GPU_ESC_ACCEL_VE_VC1 *)dec->req;
   SUNXI_VE_VC1_DESC *d = (SUNXI_VE_VC1_DESC *)(req + 1);
   memset(dec->req, 0, sizeof(*req) + sizeof(*d));
   req->desc_abi = SUNXI_VE_VC1_DESC_ABI;
   req->desc_bytes = (uint32_t)sizeof(*d);
   req->bitstream_bo = dec->bitstream.handle;
   req->aux_bo = dec->aux.handle;
   d->BitstreamPhys = 0;
   d->BitstreamBytes = bytes;
   d->Pitch = pic->direct ? pic->surf[0].stride : dec->pitch;
   d->StartBit = vp->mb_start_bit;
   SUNXI_VE_VC1_PARAMS *v = &d->Vc1;
   v->WidthInMbs = (uint16_t)dec->mbw;
   v->HeightInMbs = (uint16_t)dec->mbh;
   v->Width = (uint16_t)(dec->width < dec->mbw * 16u ? dec->width : dec->mbw * 16u);
   v->Height = (uint16_t)(dec->height < dec->mbh * 16u ? dec->height : dec->mbh * 16u);
   v->Ephs = vp->ephs;
   v->PicCtrl = picCtrl;
   v->PicQp = vp->pic_qp;
   v->PicMv = vp->pic_mv;
   v->IntenComp = vp->intencomp;
   v->Interlace = vp->interlace;
   v->AuxPhys = 0;
   for (int j = 0; j < 3; ++j) {
      SUNXI_VE_MPEG12_FRAME *f = &v->Frames[j];
      if (pic->slot[j] < 0)
         continue;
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
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelVeVc1, dec->req,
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
   if ((req->irq_status & SUNXI_VE_VC1_STAT_INT_MASK) != SUNXI_VE_VC1_STAT_DONE) {
      Log(dec, "type %u picture: engine status 0x%x (EPHS 0x%x CTRL 0x%x QP 0x%x MV 0x%x, MB layer at bit %u of %u)\n",
          vp->type, req->irq_status, vp->ephs, picCtrl, vp->pic_qp, vp->pic_mv, vp->mb_start_bit, bytes * 8u);
      return SUNXI_DXVA_ERR;
   }
   return SUNXI_DXVA_OK;
}

/* A skipped P picture: its reference, copied (notes §9.10: whether the engine would do it is untested). */
static int CopyReference(DEC *dec, const sunxi_dxva_surface *surfaces, unsigned count, unsigned cur, unsigned ref)
{
   SURF c, r;
   int rc = SurfaceInfo(dec, cur, surfaces, count, &c);
   if (!rc)
      rc = SurfaceInfo(dec, ref, surfaces, count, &r);
   if (rc)
      return rc;
   uint8_t *cm = (uint8_t *)pvr_native_os_bo_map(c.handle);
   uint8_t *rm = r.handle == c.handle ? cm : (uint8_t *)pvr_native_os_bo_map(r.handle);
   if (!cm || !rm) {
      if (cm)
         pvr_native_os_munmap(cm, 0);
      if (rm && rm != cm)
         pvr_native_os_munmap(rm, 0);
      return SUNXI_DXVA_ERR;
   }
   pvr_native_os_sync_map(rm);
   unsigned rows, cols, rows2, cols2;
   CopyExtent(dec, &c, &rows, &cols);
   CopyExtent(dec, &r, &rows2, &cols2);
   if (rows2 < rows)
      rows = rows2;
   if (cols2 < cols)
      cols = cols2;
   for (unsigned y = 0; y < rows; ++y)
      memcpy(cm + c.base + (uint64_t)y * c.stride, rm + r.base + (uint64_t)y * r.stride, cols);
   const uint64_t cuv = c.base + (uint64_t)c.stride * c.height, ruv = r.base + (uint64_t)r.stride * r.height;
   for (unsigned y = 0; y < rows / 2u; ++y)
      memcpy(cm + cuv + (uint64_t)y * c.stride, rm + ruv + (uint64_t)y * r.stride, cols);
   pvr_native_os_sync_map(cm);
   pvr_native_os_munmap(cm, 0);
   if (rm != cm)
      pvr_native_os_munmap(rm, 0);
   const int s = FindSlot(dec, cur);
   if (s >= 0)
      dec->slots[s].own_valid = false;   /* copy mode: the surface is newer than the own copy */
   return SUNXI_DXVA_OK;
}

/* A skipped P picture: its reference again, with the reference's per-surface state. */
static int SkippedPicture(DEC *dec, const sunxi_dxva_surface *surfaces, unsigned count, unsigned cur, unsigned fwd)
{
   if (fwd >= count || fwd == cur) {
      Log(dec, "skipped picture without its reference (%u, current %u)\n", fwd, cur);
      return SUNXI_DXVA_ERR;
   }
   const int rc = CopyReference(dec, surfaces, count, cur, fwd);
   if (!rc)
      dec->surf_state[cur] = dec->surf_state[fwd];
   return rc;
}

/* ---- the DXVA path (VC1_VLD / VC1_D2010) ------------------------------------------------- */

/* The sequence flags DXVA_PictureParameters carries (the DXVA VC-1 packing; FFmpeg's dxva2_vc1.c fills the same). */
static void SeqFromPictureParameters(DEC *dec, const DXVA_PictureParameters *pp)
{
   sunxi_vc1_seq *s = &dec->seq;
   const unsigned overlap = s->overlap;
   memset(s, 0, sizeof(*s));
   /* SP / MP are not told apart; MP is a superset with these flags (bit 3: Advanced) */
   s->profile = (pp->bBidirectionalAveragingMode & 0x08u) ? SUNXI_VC1_PROFILE_ADVANCED : SUNXI_VC1_PROFILE_MAIN;
   s->loopfilter = (pp->bPicSpatialResid8 >> 5) & 1u;
   s->fastuvmc = (pp->bPicSpatialResid8 >> 4) & 1u;
   s->extended_mv = (pp->bPicSpatialResid8 >> 3) & 1u;
   s->dquant = (pp->bPicSpatialResid8 >> 1) & 3u;
   s->vstransform = pp->bPicSpatialResid8 & 1u;
   s->quantizer = (pp->bPicOverflowBlocks >> 6) & 3u;
   s->multires = (pp->bPicOverflowBlocks >> 5) & 1u;
   s->syncmarker = (pp->bPicOverflowBlocks >> 4) & 1u;
   s->rangered = (pp->bPicOverflowBlocks >> 3) & 1u;
   s->max_b_frames = pp->bPicOverflowBlocks & 7u;
   s->finterpflag = (pp->bPicDeblockConfined >> 3) & 1u;
   if (s->profile == SUNXI_VC1_PROFILE_ADVANCED) {
      /* sequence header and entry point flags (bPicSpatialResid8 7:6, bPicDeblockConfined 7:4, 1:0) */
      s->panscan = (pp->bPicSpatialResid8 >> 7) & 1u;
      s->refdist_flag = (pp->bPicSpatialResid8 >> 6) & 1u;
      s->postprocflag = (pp->bPicDeblockConfined >> 7) & 1u;
      s->pulldown = (pp->bPicDeblockConfined >> 6) & 1u;
      s->interlace = (pp->bPicDeblockConfined >> 5) & 1u;
      s->tfcntrflag = (pp->bPicDeblockConfined >> 4) & 1u;
      s->psf = (pp->bPicDeblockConfined >> 1) & 1u;
      s->extended_dmv = pp->bPicDeblockConfined & 1u;
      s->multires = s->syncmarker = s->rangered = s->max_b_frames = 0u;   /* SP/MP only */
   }
   /* bPicDeblocked bit 6 is OVERLAP && !B: a B picture keeps the value of the last other one */
   if (!pp->bPicBackwardPrediction || !dec->overlap_known) {
      s->overlap = (pp->bPicDeblocked >> 6) & 1u;
      dec->overlap_known = dec->overlap_known || !pp->bPicBackwardPrediction;
   } else {
      s->overlap = (uint8_t)overlap;
   }
}

static const char *TypeName(unsigned t)
{
   static const char *const n[5] = { "I", "P", "B", "BI", "skipped" };
   return t < 5u ? n[t] : "?";
}

int sunxi_dxva_vc1_decode_dxva(sunxi_dxva_vc1 *dec, const sunxi_dxva_surface *surfaces, unsigned surface_count,
                               const DXVA_PictureParameters *pp, const DXVA_SliceInfo *slices, unsigned slice_count,
                               const uint8_t *bitstream, size_t bitstream_bytes)
{
   if (!dec || !surfaces || !pp || !slices || slice_count == 0u || !bitstream || bitstream_bytes == 0u)
      return SUNXI_DXVA_ERR;
   if (surface_count == 0u || surface_count > MAX_DXVA_INDEX || bitstream_bytes > BITSTREAM_MAX)
      return SUNXI_DXVA_UNSUPPORTED;
   const unsigned cur = pp->wDecodedPictureIndex;
   if (cur >= surface_count)
      return SUNXI_DXVA_ERR;
   SeqFromPictureParameters(dec, pp);
   if (dec->seq.profile == SUNXI_VC1_PROFILE_ADVANCED) {
      /*
       * AP: progressive frames (also of an interlaced sequence). The engine
       * has no room for the entry point's range mapping coefficients
       * (notes §5.3), and the interlaced frame / field syntax is not done.
       */
      if (pp->bPicExtrapolation != 1u || (pp->bPicOBMC & 0x88u)) {
         Log(dec, "Advanced profile: interlace %u, extrapolation %u, range mapping 0x%02x: not done\n",
             dec->seq.interlace, pp->bPicExtrapolation, pp->bPicOBMC);
         return SUNXI_DXVA_UNSUPPORTED;
      }
   }
   if (pp->bPicStructure != 3u || slice_count != 1u) {
      Log(dec, "picture structure %u, %u slices: not a progressive one-slice frame\n", pp->bPicStructure, slice_count);
      return SUNXI_DXVA_UNSUPPORTED;
   }
   unsigned mbw = pp->wPicWidthInMBminus1 + 1u, mbh = pp->wPicHeightInMBminus1 + 1u;
   if (dec->seq.profile == SUNXI_VC1_PROFILE_ADVANCED && (mbw - 1u) * 16u >= dec->width &&
       (mbh - 1u) * 16u >= dec->height) {
      /* MF's AP pictures carry the coded size in pixels (minus one) in these members */
      mbw = (mbw + 15u) / 16u;
      mbh = (mbh + 15u) / 16u;
   }
   if (mbw > SUNXI_VE_VC1_MAX_MBS || mbh > 255u || mbw * mbh > VC1_MAX_MBS_PICTURE ||
       (mbw - 1u) * 16u >= dec->width || (mbh - 1u) * 16u >= dec->height || mbw * 16u < dec->width ||
       mbh * 16u < dec->height) {
      Log(dec, "picture of %ux%u macroblocks for a %ux%u decoder\n", mbw, mbh, dec->width, dec->height);
      return SUNXI_DXVA_UNSUPPORTED;
   }
   int rc = Configure(dec, mbw, mbh);
   if (rc)
      return rc;

   const DXVA_SliceInfo *sl = &slices[0];
   if (sl->dwSliceDataLocation >= bitstream_bytes)
      return SUNXI_DXVA_ERR;
   size_t bytes = bitstream_bytes - sl->dwSliceDataLocation;
   if (sl->dwSliceBitsInBuffer / 8u && sl->dwSliceBitsInBuffer / 8u < bytes)
      bytes = sl->dwSliceBitsInBuffer / 8u;
   const uint8_t *data = bitstream + sl->dwSliceDataLocation;
   const unsigned fwdIdx = pp->wForwardRefPictureIndex, bwdIdx = pp->wBackwardRefPictureIndex;

   if (sl->wMBbitOffset == 0xFFFFu)
      return SkippedPicture(dec, surfaces, surface_count, cur, fwdIdx);   /* SP/MP: no data */

   sunxi_vc1_picture vp;
   const unsigned expect = sl->wMBbitOffset;
   rc = sunxi_vc1_parse_picture(&dec->seq, true, expect, mbw, mbh, data, bytes, &dec->state,
                                dec->aux.map + SUNXI_VE_VC1_AUX_BITPLANE, dec->scratch, &vp);
   if (rc) {
      Log(dec, "picture header does not parse (%d; %zu bytes, MB layer at bit %u by the host)\n", rc, bytes, expect);
      return rc == SUNXI_VC1_UNSUPPORTED ? SUNXI_DXVA_UNSUPPORTED : SUNXI_DXVA_ERR;
   }
   if (vp.type == SUNXI_VC1_PTYPE_SKIPPED)
      return SkippedPicture(dec, surfaces, surface_count, cur, fwdIdx);   /* AP: PTYPE says so */
   /*
    * FFmpeg's host puts wMBbitOffset after the whole picture header; the
    * Windows WMV decoder (MF) at the first bitplane field, for accelerators
    * that decode the bitplanes. Both are this parse; the engine starts after
    * the bitplanes either way, decoded here.
    */
   if (vp.mb_start_bit != expect && vp.first_plane_bit != expect) {
      Log(dec, "%s picture: the header parse ended at bit %u, the host says %u\n", TypeName(vp.type), vp.mb_start_bit,
          expect);
      return SUNXI_DXVA_ERR;
   }
   const bool intra = vp.type == SUNXI_VC1_PTYPE_I || vp.type == SUNXI_VC1_PTYPE_BI;
   const bool bwdPred = vp.type == SUNXI_VC1_PTYPE_B;
   if (intra != (pp->bPicIntra != 0u) || bwdPred != (pp->bPicBackwardPrediction != 0u))
      Log(dec, "%s picture, the host says intra %u backward %u\n", TypeName(vp.type), pp->bPicIntra,
          pp->bPicBackwardPrediction);
   uint32_t ctrl = vp.pic_ctrl;
   if (((ctrl >> 17) & 1u) != (pp->bRcontrol & 1u)) {
      /* the host's RNDCTRL wins; the state follows it */
      Log(dec, "%s picture: RNDCTRL %u, the host says %u\n", TypeName(vp.type), (ctrl >> 17) & 1u, pp->bRcontrol & 1u);
      ctrl = (ctrl & ~(1u << 17)) | (uint32_t)(pp->bRcontrol & 1u) << 17;
      dec->state.rnd = pp->bRcontrol & 1u;
   }

   PIC pic;
   memset(&pic, 0, sizeof(pic));
   pic.cur = cur;
   pic.ref[0] = pic.ref[1] = -1;
   if (vp.type == SUNXI_VC1_PTYPE_P) {
      if (fwdIdx >= surface_count || fwdIdx == cur) {
         Log(dec, "P picture without its reference (%u, current %u)\n", fwdIdx, cur);
         return SUNXI_DXVA_ERR;
      }
      pic.ref[0] = pic.ref[1] = (int)fwdIdx;
      if (dec->surf_state[fwdIdx].rangeredfrm)
         ctrl |= SUNXI_VC1_PIC_CTRL_FOR_RANGEREDFRM | SUNXI_VC1_PIC_CTRL_BACK_RANGEREDFRM;
   } else if (vp.type == SUNXI_VC1_PTYPE_B) {
      if (fwdIdx >= surface_count || bwdIdx >= surface_count || fwdIdx == cur || bwdIdx == cur) {
         Log(dec, "B picture without both references (%u, %u, current %u)\n", fwdIdx, bwdIdx, cur);
         return SUNXI_DXVA_ERR;
      }
      pic.ref[0] = (int)fwdIdx;
      pic.ref[1] = (int)bwdIdx;
      if (dec->surf_state[fwdIdx].rangeredfrm)
         ctrl |= SUNXI_VC1_PIC_CTRL_FOR_RANGEREDFRM;
      if (dec->surf_state[bwdIdx].rangeredfrm)
         ctrl |= SUNXI_VC1_PIC_CTRL_BACK_RANGEREDFRM;
      if (!dec->surf_state[bwdIdx].valid || dec->surf_state[bwdIdx].intra)
         ctrl |= SUNXI_VC1_PIC_CTRL_DIRECT_REF_INTRA;
   }
   BoSync(&dec->aux);   /* the bitplanes the parse wrote */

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
   rc = CopyPicture(dec, data, bytes);
   if (rc)
      return rc;
   for (int attempt = 0; attempt < 3; ++attempt) {
      rc = DecodePicture(dec, &pic, &vp, ctrl, (uint32_t)bytes);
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
   SURF_STATE *ss = &dec->surf_state[cur];
   ss->valid = true;
   ss->rangeredfrm = vp.rangeredfrm;
   ss->intra = intra;
   if (dec->logged < 8u)
      Log(dec, "%s picture into surface %u: EPHS 0x%x CTRL 0x%x QP 0x%x MV 0x%x IC 0x%x, MB layer at bit %u, %s\n",
          TypeName(vp.type), cur, vp.ephs, ctrl, vp.pic_qp, vp.pic_mv, vp.intencomp, vp.mb_start_bit,
          pic.direct ? "direct" : "copy mode");
   return rc;
}

/* ---- decoder ------------------------------------------------------------------------------ */

#define VE_CODECS_VC1 0x100u   /* ve_codecs bit 8 (SUNXI_VE_CODEC_BIT_VC1) */

bool sunxi_dxva_vc1_available(void)
{
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   return st == 0u && q.ve_bound && (q.ve_codecs & VE_CODECS_VC1);
}

int sunxi_dxva_vc1_create(unsigned width, unsigned height, sunxi_dxva_vc1 **out)
{
   if (!out)
      return SUNXI_DXVA_ERR;
   *out = NULL;
   if (width == 0u || height == 0u || width > SUNXI_VE_VC1_MAX_MBS * 16u || height > 255u * 16u ||
       ((width + 15u) / 16u) * ((height + 15u) / 16u) > VC1_MAX_MBS_PICTURE)
      return SUNXI_DXVA_UNSUPPORTED;
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   if (st != 0u || !q.ve_bound || !(q.ve_codecs & VE_CODECS_VC1)) {
      Log(NULL, "no VC-1 video engine: NTSTATUS 0x%08x, bound %u, codecs 0x%x\n", (unsigned)st, q.ve_bound,
          q.ve_codecs);
      return SUNXI_DXVA_NO_DEVICE;
   }
   DEC *dec = (DEC *)calloc(1, sizeof(*dec));
   if (!dec)
      return SUNXI_DXVA_NO_MEMORY;
   dec->req = (uint8_t *)calloc(1, sizeof(SUNXI_GPU_ESC_ACCEL_VE_VC1) + sizeof(SUNXI_VE_VC1_DESC));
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
   dec->state.rnd = 1u;
   Log(dec, "decoder %ux%u (%s)\n", width, height, dec->iommu ? "any BO through the IOMMU" : "contiguous BOs only");
   *out = dec;
   return SUNXI_DXVA_OK;
}

void sunxi_dxva_vc1_destroy(sunxi_dxva_vc1 *dec)
{
   if (!dec)
      return;
   FreeStream(dec);
   free(dec->scratch);
   free(dec->req);
   free(dec);
}
