/* SPDX-License-Identifier: MIT */
/*
 * Host test of sunxi_dxva_h264.c (Linux). From src/gallium/frontends/d3d10umd,
 * with W = the windows-sunxi checkout (external/mesa is its submodule):
 *
 *   W=../../../../../..; VE=$W/drivers/multimedia/sunxi_cedar_ve
 *   cc -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
 *      -Wall -Wextra -Itests/dxva_host -I. -I../../.. -I$VE -I$VE/umd \
 *      -o sunxi_dxva_h264_test tests/sunxi_dxva_h264_test.c sunxi_dxva_h264.c $VE/ve_hw.c
 *   ./sunxi_dxva_h264_test a.h264 [b.h264 ...]
 *
 * The oracle is the video engine's own stream decoder (sunxi_h264_dec.c,
 * included here for its internals). It parses each stream, does the
 * reference marking and builds the slice parameters; this test turns its
 * state at the first slice of every picture into what a DXVA application
 * sends (DXVA_PicParams_H264 with the DPB as RefFrameList, the scaling
 * matrices, short slice entries with start codes), decodes the picture
 * with sunxi_dxva_h264 against a fake sunxi_gpu, and compares each slice
 * the fake kernel receives with the oracle's: every parameter, the order
 * counts, the NAL unit and its header length.
 *
 * The fake kernel resolves BO offsets as gpu_accel_clients.cxx does and
 * runs the real SunxiVeHwCheckSlice and SunxiVeHwSliceFits (ve_hw.c). The
 * fake engine writes a tag of the picture into the first and last rows of
 * luma and chroma and into both fields of the motion data, and reads the
 * tags of every reference it is given: so the test sees which picture each
 * list entry really points at (through the textures, the decoder's own
 * buffers, the imports and the exports), whether the co-located motion data
 * belongs to list 1's first picture, and, through the textures, whether
 * each output picture is where the application will look for it.
 *
 * Each stream runs with the textures in several states: stride ==
 * PicWidthInMbs * 16 and contiguous (in place), a wider stride (copy mode),
 * contiguous for a few pictures and then refused by the kernel (the switch
 * with imports), above 4 GiB (the engine's check refuses), slices lower
 * than the coded frame (copies clipped), and slices taller than the
 * decoder (the slice height comes from height0 / array size, in place).
 * Then all of it again against a kernel that reports
 * SUNXI_GPU_ACCEL_VE_FLAG_IOMMU: ordinary (scattered) textures, decoded in
 * place, also above 4 GiB, at IOVAs that are page but not 16 KiB aligned;
 * the decoder's own BOs scattered (BELOW_4G without CONTIGUOUS); and its
 * IOVA window full after five pictures (the decoder's BOs move into
 * contiguous ones, contents kept, and it goes on in copy mode). Two modes
 * drive it as the Microsoft H.264 MFT did on the A7Z (refs16, 720x480):
 * copy mode on a 23-slice array whose surfaces are handed out round robin,
 * and the same with the decoder destroyed and created again twice. The
 * fake kernel also checks the copy-mode picture BOs' layout (chroma on a
 * page, 32 rows of slack).
 * tests/dxva_host has stand-ins for windows.h, dxva.h and pipe/p_state.h
 * (only width0 / height0 of pipe_resource). DXVA indices and texture
 * slices are permuted against the oracle's slots. Then argument checks and a
 * fixed-seed fuzz of recorded pictures (ASan/UBSan: no crash, no leak).
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The oracle, with its internals (DEC, SPS, PPS, SLICE, FRAME). */
#include "sunxi_h264_dec.c"

#include "sunxi_dxva_h264.h"
#include "imagination/vulkan/winsys/wddm/gpu/sunxi_gpu_uapi.h"
#include "util/sunxi_trace.h"
#include "pipe/p_state.h"

static int g_failures;
static int g_verbose;

#define CHECK(cond, ...)                                                                \
   do {                                                                                 \
      if (!(cond)) {                                                                    \
         if (g_failures++ < 40) {                                                       \
            printf("FAILED %s:%d: %s: ", __FILE__, __LINE__, #cond);                    \
            printf(__VA_ARGS__);                                                        \
            printf("\n");                                                               \
         }                                                                              \
      }                                                                                 \
   } while (0)

void sunxi_trace_write(const char *msg)
{
   if (g_verbose)
      fputs(msg, stdout);
}

void sunxi_trace_printf(const char *format, ...)
{
   if (!g_verbose)
      return;
   va_list ap;
   va_start(ap, format);
   vprintf(format, ap);
   va_end(ap);
}

/* ---- fake BOs ------------------------------------------------------------------------ */

typedef struct {
   bool used, driver, contiguous, high;
   bool refused;                /* the kernel refuses this BO from now on (MODE_REFUSE_LATE) */
   uint32_t flags;
   uint8_t *mem;
   uint64_t size, phys;
   uint64_t iova;               /* IOMMU kernel: where the engine IOVA cache mapped it, 0 = not yet */
   int cpu_maps;                /* BO_CPU_MAP (engine BOs) */
   int bo_maps;                 /* pvr_native_os_bo_map (driver BOs) */
} FBO;

#define MAX_FBO 512
static FBO g_bo[MAX_FBO];
static uint64_t g_next_phys = 0x10000000u;
static int g_engine_bos, g_cached_bos, g_syncs, g_driver_map_attempts;
static bool g_no_ve, g_remove_device;
/*
 * The kernel: false = before SUNXI_GPU_ACCEL_VE_FLAG_IOMMU (contiguous BOs
 * below 4 GiB only); true = reports the flag and maps any BO at an IOVA.
 * g_iommu_full: its IOVA window has no room (scattered BOs refused with
 * STATUS_INSUFFICIENT_RESOURCES, contiguous ones below 4 GiB still taken).
 */
static bool g_kmd_iommu, g_iommu_full;
static uint64_t g_next_iova = 0x00100000u;
static int g_contig_bos, g_scattered_bos, g_iova_slices;

static uint32_t FboNew(uint64_t size, bool driver, bool contiguous, bool high)
{
   for (uint32_t i = 1; i < MAX_FBO; ++i) {
      FBO *b = &g_bo[i];
      if (b->used)
         continue;
      memset(b, 0, sizeof(*b));
      b->mem = (uint8_t *)calloc(1, (size_t)size);
      if (!b->mem)
         return 0;
      b->used = true;
      b->driver = driver;
      b->contiguous = contiguous;
      b->high = high;
      b->size = size;
      if (g_next_phys > 0xC0000000u)
         g_next_phys = 0x10000000u;   /* only the host pointers are used */
      b->phys = (high ? 0x100000000ull : 0u) + g_next_phys;
      g_next_phys += (size + 0xFFFFu) & ~(uint64_t)0xFFFFu;
      return i;
   }
   return 0;
}

static void FboFree(uint32_t h)
{
   if (h && h < MAX_FBO && g_bo[h].used) {
      free(g_bo[h].mem);
      memset(&g_bo[h], 0, sizeof(g_bo[h]));
   }
}

static FBO *FboGet(uint32_t h)
{
   return h && h < MAX_FBO && g_bo[h].used ? &g_bo[h] : NULL;
}

/* ---- the native driver's side -------------------------------------------------------------- */

#define SURFACES 18u
#define MFT_SURFACES 23u                        /* the Microsoft H.264 MFT's array for refs16 (A7Z, GPU 303) */
#define MAX_SURFACES 32u

/* An NV12 array as the d3d10umd frontend makes it: one R8 texture, width0 =
 * the NV12 width, height0 = slice height * 3 / 2 * slices. */
typedef struct {
   struct pipe_resource base;
   uint32_t handle;
   uint64_t size;
   unsigned stride;
} TEXRES;

static unsigned g_tex_slices = SURFACES;        /* slices of the next TexMake */

static void TexMake(TEXRES *t, unsigned width, unsigned stride, unsigned sliceHeight, bool contiguous, bool high)
{
   memset(t, 0, sizeof(*t));
   t->base.width0 = width;
   t->base.height0 = sliceHeight * 3u / 2u * g_tex_slices;
   t->base.array_size = 1;
   t->stride = stride;
   t->size = (uint64_t)stride * t->base.height0;
   t->handle = FboNew(t->size, true, contiguous, high);
}

bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle, uint64_t *size,
                                 unsigned *stride);
int32_t pvr_native_os_escape(uint32_t op, void *data, uint32_t size);
void *pvr_native_os_bo_map(uint32_t handle);
void pvr_native_os_sync_map(void *addr);
int pvr_native_os_munmap(void *addr, size_t length);

bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle, uint64_t *size,
                                 unsigned *stride)
{
   const TEXRES *t = (const TEXRES *)resource;
   if (!t || !FboGet(t->handle))
      return false;
   *handle = t->handle;
   *size = t->size;
   *stride = t->stride;
   return true;
}

void *pvr_native_os_bo_map(uint32_t handle)
{
   FBO *b = FboGet(handle);
   CHECK(b && b->driver, "bo_map of a BO %u that is not the driver's", handle);
   if (!b || !b->driver)
      return NULL;
   b->bo_maps++;
   return b->mem;
}

void pvr_native_os_sync_map(void *addr)
{
   (void)addr;
}

int pvr_native_os_munmap(void *addr, size_t length)
{
   (void)length;
   for (uint32_t i = 1; i < MAX_FBO; ++i) {
      if (g_bo[i].used && g_bo[i].mem == addr) {
         CHECK(g_bo[i].bo_maps > 0, "munmap of a BO that is not mapped");
         g_bo[i].bo_maps--;
         return 0;
      }
   }
   CHECK(0, "munmap of an unknown address");
   return -1;
}

/* ---- the fake kernel and engine ------------------------------------------------------------- */

#define MAX_CAPS 512

typedef struct {
   SUNXI_VE_SLICE_DESC desc;    /* as user mode sent it (offsets) */
   uint32_t frames_bo[MAX_SLOTS];
   uint8_t nal[64];             /* the first bytes */
   uint32_t nal_crc;
   bool tail_zero;
   uint32_t reftag[2][32], refchroma[2][32], reflast[2][32], reflastchroma[2][32];
   uint32_t coltag, colbottom;
} CAP;

/* The fake engine's marks: tag at the start of luma, tag ^ 1 at the end of
 * the last luma row, both ^ CHROMA_XOR in the chroma plane. */
#define CHROMA_XOR 0x5A5A5A5Au

static CAP g_cap[MAX_CAPS];
static unsigned g_ncap;
static uint32_t g_cur_tag;

static uint32_t Crc(const uint8_t *p, size_t n)
{
   uint32_t c = 0xFFFFFFFFu;
   for (size_t i = 0; i < n; ++i) {
      c ^= p[i];
      for (int k = 0; k < 8; ++k)
         c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
   }
   return ~c;
}

typedef struct {
   uint8_t *ptr;
   uint64_t avail;
} RES;

/*
 * As VeResolve / SunxiGpuBoPinEngine: a contiguous BO below 4 GiB at its
 * physical address; with the IOMMU kernel any other BO at its IOVA (mapped
 * on first use, kept; an IOVA is page aligned, so the neighbour buffer's
 * move to 16 KiB is exercised); without it such a BO is refused, a
 * contiguous one above 4 GiB left to the engine's check.
 */
static uint32_t Resolve(uint32_t handle, uint64_t offset, uint64_t align, uint64_t *phys, RES *res, bool *iova)
{
   FBO *b = FboGet(handle);
   if (!b)
      return 0xC0000225u;
   if (b->refused)
      return 0xC0000010u;
   uint64_t base;
   if (b->contiguous && !b->high) {
      base = b->phys;
   } else if (g_kmd_iommu) {
      if (g_iommu_full)
         return 0xC000009Au;
      if (!b->iova) {
         const uint64_t span = (b->size + 0xFFFu) & ~(uint64_t)0xFFFu;
         if (g_next_iova + span + 0x1000u > 0x40000000u)
            g_next_iova = 0x00100000u;
         b->iova = g_next_iova;
         g_next_iova += span + 0x3000u;     /* guard page, and IOVAs off 16 KiB boundaries */
      }
      base = b->iova;
      *iova = true;
   } else if (b->contiguous) {
      base = b->phys;
   } else {
      return 0xC0000010u;
   }
   if (offset > b->size)
      return 0x80000005u;
   uint64_t addr = base + offset;
   if (align > 1u) {
      addr = (addr + align - 1u) & ~(align - 1u);
      if (addr > base + b->size)
         return 0x80000005u;
   }
   *phys = addr;
   res->ptr = b->mem + (addr - base);
   res->avail = base + b->size - addr;
   return 0;
}

static void Put32(uint8_t *p, uint32_t v)
{
   memcpy(p, &v, 4);
}

static uint32_t Get32(const uint8_t *p)
{
   uint32_t v;
   memcpy(&v, p, 4);
   return v;
}

static int32_t FakeVe(void *data, uint32_t size)
{
   SUNXI_GPU_ESC_ACCEL_VE_H264 *r = (SUNXI_GPU_ESC_ACCEL_VE_H264 *)data;
   r->check = r->fits = r->irq_status = r->decoded_mbs = 0;
   if (size < sizeof(*r) + sizeof(SUNXI_VE_SLICE_DESC) || r->desc_abi != SUNXI_VE_SLICE_DESC_ABI ||
       r->desc_bytes != sizeof(SUNXI_VE_SLICE_DESC))
      return (int32_t)0xC0000059u;
   const SUNXI_VE_SLICE_DESC *user = (const SUNXI_VE_SLICE_DESC *)(r + 1);
   SUNXI_VE_SLICE_DESC d = *user;
   SUNXI_VE_SLICE_EXTENTS e;
   memset(&e, 0, sizeof(e));
   RES bs = { 0 }, tmp, luma[MAX_SLOTS], chroma[MAX_SLOTS], mv[MAX_SLOTS];
   memset(luma, 0, sizeof(luma));
   memset(chroma, 0, sizeof(chroma));
   memset(mv, 0, sizeof(mv));
   bool iova = false;
   uint32_t st = Resolve(r->bitstream_bo, d.BitstreamPhys, 1, &d.BitstreamPhys, &bs, &iova);
   e.Bitstream = bs.avail;
   if (!st)
      st = Resolve(r->pic_info_bo, d.PicInfoPhys, 1, &d.PicInfoPhys, &tmp, &iova), e.PicInfo = tmp.avail;
   if (!st)
      st = Resolve(r->neighbor_bo, d.NeighborPhys, 0x4000u, &d.NeighborPhys, &tmp, &iova), e.Neighbor = tmp.avail;
   if (!st && r->deblock_bo)
      st = Resolve(r->deblock_bo, d.DeblockPhys, 1, &d.DeblockPhys, &tmp, &iova), e.Deblock = tmp.avail;
   if (!st && r->intra_pred_bo)
      st = Resolve(r->intra_pred_bo, d.IntraPredPhys, 1, &d.IntraPredPhys, &tmp, &iova), e.IntraPred = tmp.avail;
   for (unsigned i = 0; !st && i < MAX_SLOTS; ++i) {
      SUNXI_VE_H264_FRAME *f = &d.H264.Frames[i];
      if (!r->frames[i].picture_bo) {
         memset(f, 0, sizeof(*f));
         continue;
      }
      st = Resolve(r->frames[i].picture_bo, f->LumaPhys, 1, &f->LumaPhys, &luma[i], &iova);
      e.Frames[i].Luma = luma[i].avail;
      if (!st)
         st = Resolve(r->frames[i].picture_bo, f->ChromaPhys, 1, &f->ChromaPhys, &chroma[i], &iova);
      e.Frames[i].Chroma = chroma[i].avail;
      if (!st)
         st = Resolve(r->frames[i].mv_col_bo, f->MvColPhys, 1, &f->MvColPhys, &mv[i], &iova);
      e.Frames[i].MvCol = mv[i].avail;
   }
   if (st)
      return (int32_t)st;
   /* The decoder's own picture BOs (copy mode): chroma on a page, 32 rows of slack behind the picture. */
   for (unsigned i = 0; i < MAX_SLOTS; ++i) {
      const FBO *b = FboGet(r->frames[i].picture_bo);
      if (!b || b->driver)
         continue;
      const unsigned w = d.Pitch ? d.Pitch : d.H264.PicWidthInMbs * 16u;
      const unsigned h = d.H264.PicHeightInMapUnits * (d.H264.FrameMbsOnly ? 1u : 2u) * 16u;
      CHECK((user->H264.Frames[i].ChromaPhys & 0xFFFu) == 0 && user->H264.Frames[i].LumaPhys == 0,
            "own picture BO: luma at %llu, chroma at %llu (not on a page)",
            (unsigned long long)user->H264.Frames[i].LumaPhys, (unsigned long long)user->H264.Frames[i].ChromaPhys);
      CHECK(chroma[i].avail >= (uint64_t)w * h / 2u + 32u * w, "own picture BO: %llu bytes from chroma, %ux%u",
            (unsigned long long)chroma[i].avail, w, h);
   }
   g_iova_slices += iova;
   r->check = (uint32_t)SunxiVeHwCheckSlice(&d);
   if (r->check)
      return 0;
   r->fits = SunxiVeHwSliceFits(&d, &e) ? 1u : 0u;
   if (!r->fits)
      return 0;

   CAP *c = g_ncap < MAX_CAPS ? &g_cap[g_ncap++] : NULL;
   const SUNXI_VE_H264_PARAMS *p = &d.H264;
   const unsigned W = p->PicWidthInMbs * 16u;
   const unsigned P = SunxiVeHwSlicePitch(&d);     /* rows of every frame of the slice */
   const unsigned rows = p->PicHeightInMapUnits * (p->FrameMbsOnly ? 1u : 2u) * 16u;
   /* The engine read references wrong at a pitch that is no multiple of 32 (720, A7Z): never send one. */
   CHECK(P != 0u && (P & 31u) == 0u && user->Pitch == P, "slice pitch %u (desc %u), width %u", P, user->Pitch, W);
   if (c) {
      memset(c, 0, sizeof(*c));
      c->desc = *user;
      for (unsigned i = 0; i < MAX_SLOTS; ++i)
         c->frames_bo[i] = r->frames[i].picture_bo;
      memcpy(c->nal, bs.ptr, d.BitstreamBytes < 64u ? d.BitstreamBytes : 64u);
      c->nal_crc = Crc(bs.ptr, d.BitstreamBytes);
      c->tail_zero = true;
      for (unsigned i = 0; i < 64u; ++i)
         c->tail_zero = c->tail_zero && bs.ptr[d.BitstreamBytes + i] == 0;
      const unsigned n[2] = { p->SliceType == 2 ? 0u : p->NumRefIdxL0Active,
                              p->SliceType == 1 ? p->NumRefIdxL1Active : 0u };
      for (unsigned l = 0; l < 2; ++l) {
         for (unsigned i = 0; i < n[l]; ++i) {
            const unsigned k = p->RefList[l][i] >> 1;
            c->reftag[l][i] = Get32(luma[k].ptr);
            c->refchroma[l][i] = Get32(chroma[k].ptr);
            c->reflast[l][i] = Get32(luma[k].ptr + (size_t)(rows - 1u) * P + W - 4u);
            c->reflastchroma[l][i] = Get32(chroma[k].ptr + (size_t)(rows / 2u - 1u) * P + W - 4u);
         }
      }
      if (p->SliceType == 1) {
         const unsigned k = p->RefList[1][0] >> 1;
         c->coltag = Get32(mv[k].ptr);
         c->colbottom = Get32(mv[k].ptr + p->Frames[k].MvColFieldBytes);
      }
   }
   /* the picture: its tag in the first and last rows of both planes, both fields of its motion data */
   const unsigned cur = p->CurrentFrame;
   Put32(luma[cur].ptr, g_cur_tag);
   Put32(luma[cur].ptr + (size_t)(rows - 1u) * P + W - 4u, g_cur_tag ^ 1u);
   Put32(chroma[cur].ptr, g_cur_tag ^ CHROMA_XOR);
   Put32(chroma[cur].ptr + (size_t)(rows / 2u - 1u) * P + W - 4u, g_cur_tag ^ 1u ^ CHROMA_XOR);
   Put32(mv[cur].ptr, g_cur_tag);
   Put32(mv[cur].ptr + p->Frames[cur].MvColFieldBytes, g_cur_tag ^ 2u);
   r->irq_status = SUNXI_VE_H264_STAT_SLICE_DONE;
   r->decoded_mbs = p->PicWidthInMbs * rows / 16u;
   return 0;
}

int32_t pvr_native_os_escape(uint32_t op, void *data, uint32_t size)
{
   if (g_remove_device)
      return (int32_t)0xC00002B6u;
   switch (op) {
   case SunxiGpuEscBoCreate: {
      SUNXI_GPU_ESC_BO_CREATE *r = (SUNXI_GPU_ESC_BO_CREATE *)data;
      CHECK(size == sizeof(*r), "BO_CREATE size");
      /* Below 4 GiB always (32-bit registers, the IOMMU's reach); contiguous unless the kernel maps BOs. */
      const uint32_t want = g_kmd_iommu ? SUNXI_GPU_BO_FLAG_BELOW_4G
                                        : SUNXI_GPU_BO_FLAG_CONTIGUOUS | SUNXI_GPU_BO_FLAG_BELOW_4G;
      CHECK((r->flags & want) == want && !(r->flags & (SUNXI_GPU_BO_FLAG_HIGH_OK | SUNXI_GPU_BO_FLAG_IOMMU_OK)),
            "engine BO flags 0x%x", r->flags);
      CHECK(r->size_bytes && !(r->size_bytes & 0xFFFu), "BO size %llu", (unsigned long long)r->size_bytes);
      if (r->size_bytes > (256u << 20))
         return (int32_t)0xC000009Au;
      const bool contiguous = (r->flags & SUNXI_GPU_BO_FLAG_CONTIGUOUS) != 0u;
      const uint32_t h = FboNew(r->size_bytes, false, contiguous, false);
      if (!h)
         return (int32_t)0xC000009Au;
      if (contiguous)
         g_contig_bos++;
      else
         g_scattered_bos++;
      g_bo[h].flags = r->flags;
      r->bo_handle = h;
      r->phys_addr = g_bo[h].phys;
      g_engine_bos++;
      if (r->flags & SUNXI_GPU_BO_FLAG_CPU_CACHED)
         g_cached_bos++;
      return 0;
   }
   case SunxiGpuEscBoCpuMap: {
      SUNXI_GPU_ESC_BO_CPU_MAP *r = (SUNXI_GPU_ESC_BO_CPU_MAP *)data;
      FBO *b = FboGet(r->bo_handle);
      if (b && b->driver)
         g_driver_map_attempts++;
      if (!b || b->driver)
         return (int32_t)0xC0000022u;
      b->cpu_maps++;
      r->user_va = (uint64_t)(uintptr_t)b->mem;
      return 0;
   }
   case SunxiGpuEscBoCpuUnmap:
   case SunxiGpuEscBoDestroy: {
      SUNXI_GPU_ESC_BO_DESTROY *r = (SUNXI_GPU_ESC_BO_DESTROY *)data;
      FBO *b = FboGet(r->bo_handle);
      if (b && b->driver)
         g_driver_map_attempts++;
      if (!b || b->driver)
         return (int32_t)0xC0000022u;
      if (op == SunxiGpuEscBoCpuUnmap) {
         CHECK(b->cpu_maps > 0, "unmap of an unmapped BO");
         b->cpu_maps--;
      } else {
         CHECK(b->cpu_maps == 0, "BO destroyed while mapped");
         FboFree(r->bo_handle);
         g_engine_bos--;
      }
      return 0;
   }
   case SunxiGpuEscBoSync:
      g_syncs++;
      return 0;
   case SunxiGpuEscAccelQuery: {
      SUNXI_GPU_ESC_ACCEL_QUERY *q = (SUNXI_GPU_ESC_ACCEL_QUERY *)data;
      q->abi = 1;
      q->ve_bound = g_no_ve ? 0u : 1u;
      q->ve_codecs = 1;
      q->ve_max_width = q->ve_max_height = 4096;
      q->ve_flags = g_kmd_iommu ? SUNXI_GPU_ACCEL_VE_FLAG_IOMMU : 0u;
      return 0;
   }
   case SunxiGpuEscAccelVeH264:
      return FakeVe(data, size);
   default:
      CHECK(0, "escape %u", op);
      return (int32_t)0xC00000BBu;
   }
}

/* ---- one stream ------------------------------------------------------------------------------- */

#define MAX_PIC_SLICES 256u

typedef enum {
   MODE_DIRECT, MODE_COPY, MODE_REFUSE_LATE, MODE_HIGH, MODE_CLIP, MODE_TALL,
   MODE_IOMMU_FULL,             /* IOMMU kernel only: its IOVA window full from picture 5 on */
   /*
    * As the Microsoft H.264 MFT drives it (refs16 on the A7Z): 23
    * surfaces handed out round robin among those no held picture uses (so
    * a new picture's surface seldom still has a slot of the decoder and the
    * slots are taken least recently used); the second one also destroys
    * and creates the decoder after pictures 1 and 7 (every reference then
    * comes in through its texture).
    */
   MODE_MFT, MODE_MFT_RECREATE,
   MODE_COUNT
} MODE;
static const char *const kModeName[MODE_COUNT] = { "in place", "copy", "refused after 5 pictures",
                                                   "textures above 4 GiB", "texture lower than the coded frame",
                                                   "texture taller than the decoder",
                                                   "IOVA window full after 5 pictures",
                                                   "MFT: 23 surfaces round robin",
                                                   "MFT: as before, decoder recreated" };

static bool IsMft(MODE m)
{
   return m == MODE_MFT || m == MODE_MFT_RECREATE;
}

typedef struct {
   unsigned surface;            /* DXVA index */
   SUNXI_VE_H264_PARAMS p;
   uint32_t nal_len, header_bits, nal_crc;
   uint32_t reftag[2][32];
   int32_t refpoc[2][32][2];
   uint32_t coltag;
} EXP;

/* A picture as the application sends it (also kept for the fuzz). */
typedef struct {
   DXVA_PicParams_H264 pp;
   DXVA_Qmatrix_H264 qm;
   bool use_qm;
   DXVA_Slice_H264_Short sl[MAX_PIC_SLICES];
   unsigned nsl;
   uint8_t *bs;
   size_t len, cap;
} PICIN;

typedef struct {
   DEC *oracle;
   MODE mode;
   sunxi_dxva_h264 *dxva;
   bool dxva_failed;
   unsigned width_mbs, coded_h, dec_h;
   unsigned tex_h;              /* luma rows of a texture slice */
   TEXRES tex;
   unsigned nsurf;              /* surfaces (texture slices, DXVA indices) */
   unsigned rr;                 /* MFT modes: the next DXVA index to try */
   uint32_t fresh_tag;          /* MODE_MFT_RECREATE: tag of the first picture of the current decoder */
   unsigned perm[MAX_SURFACES]; /* oracle slot -> DXVA index */
   unsigned slice_of[MAX_SURFACES]; /* DXVA index -> texture slice */
   sunxi_dxva_surface surf[MAX_SURFACES];
   uint32_t tag_of_surface[MAX_SURFACES];
   PICIN in;
   EXP exp[MAX_PIC_SLICES];
   unsigned nexp;
   unsigned pictures, slices, outputs, direct_pictures, max_refs;
   unsigned feedback;
   /* recording for the fuzz */
   PICIN *rec;
   unsigned nrec, maxrec;
} RUN;

static uint32_t TagOf(uint32_t decodeIndex)
{
   return 0x10000u + decodeIndex * 4u;
}

/* MODE_MFT_RECREATE: the picture being built or decoded gets a new decoder. */
static bool Recreating(const RUN *r)
{
   return r->mode == MODE_MFT_RECREATE && (r->pictures == 1u || r->pictures == 7u);
}

static void TexFree(RUN *r)
{
   FboFree(r->tex.handle);
   memset(&r->tex, 0, sizeof(r->tex));
}

static int OnConfigure(void *ctx, const sunxi_h264_format *f)
{
   RUN *r = (RUN *)ctx;
   r->nsurf = IsMft(r->mode) ? MFT_SURFACES : SURFACES;
   CHECK(f->slots <= r->nsurf, "slots %u", f->slots);
   r->width_mbs = f->width_mbs;
   r->coded_h = f->coded_height;
   r->dec_h = r->mode == MODE_CLIP && r->coded_h > 32u ? r->coded_h - 16u : r->coded_h;
   r->tex_h = r->mode == MODE_TALL ? r->dec_h + 32u : r->dec_h;
   const unsigned w16 = f->width_mbs * 16u;
   const bool copy = r->mode == MODE_COPY;
   /*
    * The native driver's linear stride, the width aligned to 64 (CIF 384,
    * SD 768), decodes in place at that pitch. Copy mode: a stride the
    * engine must not get (16 more than a multiple of 32), which no native
    * texture has; copy mode on the board comes from refusals (MODE_REFUSE_LATE).
    */
   const unsigned stride = copy ? ((w16 + 31u) & ~31u) + 16u : (w16 + 63u) & ~63u;
   TexFree(r);
   /* Without the IOMMU kernel the in-place textures are contiguous; with it, ordinary (scattered) textures. */
   g_tex_slices = r->nsurf;
   TexMake(&r->tex, w16, stride, r->tex_h, !g_kmd_iommu && !copy, r->mode == MODE_HIGH);
   g_tex_slices = SURFACES;
   r->rr = 0;
   for (unsigned i = 0; i < r->nsurf; ++i) {
      r->perm[i] = (i * 7u + 3u) % r->nsurf;
      r->slice_of[i] = (i * 5u + 1u) % r->nsurf;
   }
   for (unsigned i = 0; i < r->nsurf; ++i) {
      r->surf[i].resource = &r->tex.base;
      r->surf[i].slice = r->slice_of[i];
      r->tag_of_surface[i] = 0;
   }
   sunxi_dxva_h264_destroy(r->dxva);
   r->dxva = NULL;
   const int rc = sunxi_dxva_h264_create(w16, r->dec_h, &r->dxva);
   CHECK(rc == SUNXI_DXVA_OK, "create %ux%u: %d", w16, r->dec_h, rc);
   return rc == SUNXI_DXVA_OK ? 0 : -1;
}

static void AppendSlice(PICIN *in, const uint8_t *nal, size_t n, unsigned variant)
{
   static const uint8_t sc4[4] = { 0, 0, 0, 1 };
   const size_t need = in->len + n + 8u;
   if (need > in->cap) {
      size_t cap = in->cap ? in->cap : 65536u;
      while (cap < need)
         cap *= 2u;
      in->bs = (uint8_t *)realloc(in->bs, cap);
      in->cap = cap;
   }
   if (in->nsl >= MAX_PIC_SLICES)
      return;
   DXVA_Slice_H264_Short *s = &in->sl[in->nsl++];
   s->BSNALunitDataLocation = (UINT)in->len;
   const size_t scLen = (variant & 1u) ? 4u : 3u;
   memcpy(in->bs + in->len, sc4 + 4u - scLen, scLen);
   memcpy(in->bs + in->len + scLen, nal, n);
   size_t total = scLen + n;
   if (variant & 2u) {                 /* trailing zeros, as some muxers leave them */
      memset(in->bs + in->len + total, 0, 2u);
      total += 2u;
   }
   s->SliceBytesInBuffer = (UINT)total;
   s->wBadSliceChopping = 0;
   in->len += total;
}

/* What a DXVA application sends for the picture the oracle is starting. */
static void BuildPicture(RUN *r)
{
   const DEC *d = r->oracle;
   const SLICE *s = &d->first;
   const PPS *pps = &d->pps[s->pps_id];
   const SPS *sps = &d->sps[pps->sps_id];
   DXVA_PicParams_H264 *pp = &r->in.pp;
   if (IsMft(r->mode)) {
      /* The next surface round robin that no other slot of the oracle holds (23 > its slots: there is one). */
      for (unsigned tries = 0; tries < r->nsurf; ++tries) {
         const unsigned idx = r->rr++ % r->nsurf;
         bool taken = false;
         for (int j = 0; j < d->slots && !taken; ++j)
            taken = j != d->slot && r->perm[j] == idx;
         if (!taken) {
            r->perm[d->slot] = idx;
            break;
         }
      }
   }
   memset(pp, 0, sizeof(*pp));
   pp->wFrameWidthInMbsMinus1 = (USHORT)(sps->width_mbs - 1);
   pp->wFrameHeightInMbsMinus1 = (USHORT)(sps->height_map_units * (2 - sps->frame_mbs_only) - 1);
   pp->CurrPic.Index7Bits = r->perm[d->slot];
   pp->num_ref_frames = (UCHAR)sps->max_num_ref_frames;
   pp->field_pic_flag = s->field_pic;
   pp->MbaffFrameFlag = sps->mbaff && !s->field_pic;
   pp->chroma_format_idc = 1;
   pp->RefPicFlag = s->nal_ref_idc != 0;
   pp->constrained_intra_pred_flag = pps->constrained_intra;
   pp->weighted_pred_flag = pps->weighted_pred;
   pp->weighted_bipred_idc = pps->weighted_bipred_idc;
   pp->MbsConsecutiveFlag = 1;
   pp->frame_mbs_only_flag = sps->frame_mbs_only;
   pp->transform_8x8_mode_flag = pps->transform_8x8;
   pp->StatusReportFeedbackNumber = ++r->feedback;
   for (unsigned i = 0; i < 16u; ++i)
      pp->RefFrameList[i].bPicEntry = 0xFF;
   unsigned k = 0;
   for (int i = d->slots - 1; i >= 0; --i) {   /* not in slot order */
      const FRAME *f = &d->dpb[i];
      if (i == d->slot || !f->is_ref || k >= 16u)
         continue;
      pp->RefFrameList[k].Index7Bits = r->perm[i];
      pp->RefFrameList[k].AssociatedFlag = f->is_long;
      pp->FieldOrderCntList[k][0] = f->top_poc;
      pp->FieldOrderCntList[k][1] = f->bottom_poc;
      pp->FrameNumList[k] = (USHORT)(f->is_long ? f->long_idx : f->frame_num);
      pp->UsedForReferenceFlags |= 3u << (2u * k);
      k++;
   }
   if (k > r->max_refs)
      r->max_refs = k;
   pp->CurrFieldOrderCnt[0] = d->dpb[d->slot].top_poc;
   pp->CurrFieldOrderCnt[1] = d->dpb[d->slot].bottom_poc;
   pp->chroma_qp_index_offset = (CHAR)pps->chroma_qp_off;
   pp->second_chroma_qp_index_offset = (CHAR)pps->second_chroma_qp_off;
   pp->pic_init_qp_minus26 = (CHAR)pps->pic_init_qp;
   pp->num_ref_idx_l0_active_minus1 = (UCHAR)(pps->num_ref[0] - 1);
   pp->num_ref_idx_l1_active_minus1 = (UCHAR)(pps->num_ref[1] - 1);
   pp->frame_num = (USHORT)s->frame_num;
   pp->log2_max_frame_num_minus4 = (UCHAR)(sps->log2_max_frame_num - 4);
   pp->pic_order_cnt_type = (UCHAR)sps->poc_type;
   if (sps->poc_type == 0)
      pp->log2_max_pic_order_cnt_lsb_minus4 = (UCHAR)(sps->log2_max_poc_lsb - 4);
   pp->delta_pic_order_always_zero_flag = (UCHAR)sps->delta_always_zero;
   pp->direct_8x8_inference_flag = (UCHAR)sps->direct_8x8;
   pp->entropy_coding_mode_flag = (UCHAR)pps->cabac;
   pp->pic_order_present_flag = (UCHAR)pps->bottom_field_pic_order;
   pp->num_slice_groups_minus1 = (UCHAR)(pps->num_slice_groups - 1);
   pp->deblocking_filter_control_present_flag = (UCHAR)pps->deblocking_control;
   pp->redundant_pic_cnt_present_flag = (UCHAR)pps->redundant_pic_cnt;

   /* the scaling matrices in coding order; without any, every other picture sends flat ones */
   r->in.use_qm = false;
   if (sps->scaling_present || pps->scaling_present) {
      const uint8_t(*sl4)[16] = pps->scaling_present ? pps->sl4 : sps->sl4;
      const uint8_t(*sl8)[64] = pps->scaling_present ? pps->sl8 : sps->sl8;
      memcpy(r->in.qm.bScalingLists4x4, sl4, sizeof(r->in.qm.bScalingLists4x4));
      memcpy(r->in.qm.bScalingLists8x8, sl8, sizeof(r->in.qm.bScalingLists8x8));
      r->in.use_qm = true;
   } else if (r->feedback & 1u) {
      memset(&r->in.qm, 16, sizeof(r->in.qm));
      r->in.use_qm = true;
   }
   r->in.nsl = 0;
   r->in.len = 0;
   r->nexp = 0;
}

static int OnSlice(void *ctx, const SUNXI_VE_H264_PARAMS *p, const uint8_t *nal, size_t nalBytes, uint32_t headerBits,
                   const sunxi_h264_slice_info *info)
{
   RUN *r = (RUN *)ctx;
   if (info->slice_index == 0)
      BuildPicture(r);
   AppendSlice(&r->in, nal, nalBytes, r->slices++);
   if (r->nexp >= MAX_PIC_SLICES)
      return 0;
   EXP *e = &r->exp[r->nexp++];
   memset(e, 0, sizeof(*e));
   e->p = *p;
   e->nal_len = (uint32_t)nalBytes;
   e->header_bits = headerBits;
   e->nal_crc = Crc(nal, nalBytes);
   const unsigned n[2] = { p->SliceType == 2 ? 0u : p->NumRefIdxL0Active, p->SliceType == 1 ? p->NumRefIdxL1Active : 0u };
   for (unsigned l = 0; l < 2; ++l) {
      for (unsigned i = 0; i < n[l]; ++i) {
         const unsigned slot = p->RefList[l][i] >> 1;
         e->reftag[l][i] = r->tag_of_surface[r->perm[slot]];
         e->refpoc[l][i][0] = p->Frames[slot].TopFieldOrderCnt;
         e->refpoc[l][i][1] = p->Frames[slot].BottomFieldOrderCnt;
      }
   }
   if (p->SliceType == 1) {
      e->coltag = r->tag_of_surface[r->perm[p->RefList[1][0] >> 1]];
      /* A new decoder has no motion data of what the one before decoded (zeros stand in): not compared. */
      if (r->mode == MODE_MFT_RECREATE && (Recreating(r) || e->coltag < r->fresh_tag))
         e->coltag = 0;
   }
   return 0;
}

static void EffectiveScaling(const SUNXI_VE_H264_PARAMS *p, uint8_t s4[6][16], uint8_t s8[2][64])
{
   if (p->UseScalingLists) {
      memcpy(s4, p->Scaling4x4, 6 * 16);
      memcpy(s8, p->Scaling8x8, 2 * 64);
   } else {
      memset(s4, 16, 6 * 16);
      memset(s8, 16, 2 * 64);
   }
}

static void Compare(unsigned pic, unsigned k, const EXP *e, const CAP *c)
{
   const SUNXI_VE_H264_PARAMS *o = &e->p, *m = &c->desc.H264;
#define SAME(field) CHECK(o->field == m->field, "picture %u slice %u: " #field " %d, oracle %d", pic, k, (int)m->field, (int)o->field)
   SAME(PicWidthInMbs);
   SAME(PicHeightInMapUnits);
   SAME(ChromaFormatIdc);
   SAME(FrameMbsOnly);
   SAME(MbAdaptiveFrameField);
   SAME(Direct8x8Inference);
   SAME(EntropyCodingMode);
   SAME(Transform8x8Mode);
   SAME(ConstrainedIntraPred);
   SAME(WeightedPred);
   SAME(WeightedBipredIdc);
   SAME(NumRefIdxL0DefaultActive);
   SAME(NumRefIdxL1DefaultActive);
   SAME(ChromaQpIndexOffset);
   SAME(SecondChromaQpIndexOffset);
   SAME(SliceType);
   SAME(NalRefIdc);
   SAME(FirstSliceOfPicture);
   SAME(DirectSpatialMvPred);
   SAME(CabacInitIdc);
   SAME(DisableDeblockingFilterIdc);
   SAME(SliceAlphaC0OffsetDiv2);
   SAME(SliceBetaOffsetDiv2);
   SAME(SliceQp);
   SAME(NumRefIdxL0Active);
   SAME(NumRefIdxL1Active);
   SAME(FirstMbInSlice);
   SAME(UseWeightTable);
   SAME(LumaLog2WeightDenom);
   SAME(ChromaLog2WeightDenom);
#undef SAME
   const unsigned n[2] = { o->SliceType == 2 ? 0u : o->NumRefIdxL0Active, o->SliceType == 1 ? o->NumRefIdxL1Active : 0u };
   if (o->UseWeightTable)
      for (unsigned l = 0; l < 2; ++l)
         for (unsigned i = 0; i < n[l]; ++i)
            CHECK(!memcmp(&o->Weights[l][i], &m->Weights[l][i], sizeof(o->Weights[l][i])),
                  "picture %u slice %u: weights of list %u entry %u", pic, k, l, i);
   uint8_t os4[6][16], os8[2][64], ms4[6][16], ms8[2][64];
   EffectiveScaling(o, os4, os8);
   EffectiveScaling(m, ms4, ms8);
   CHECK(!memcmp(os4, ms4, sizeof(os4)), "picture %u slice %u: 4x4 scaling lists", pic, k);
   if (o->Transform8x8Mode)
      CHECK(!memcmp(os8, ms8, sizeof(os8)), "picture %u slice %u: 8x8 scaling lists", pic, k);

   CHECK(c->desc.SliceDataBitOffset == e->header_bits, "picture %u slice %u: header bits %u, oracle %u", pic, k,
         c->desc.SliceDataBitOffset, e->header_bits);
   CHECK(c->desc.BitstreamBytes == e->nal_len && c->nal_crc == e->nal_crc, "picture %u slice %u: NAL %u bytes, oracle %u",
         pic, k, c->desc.BitstreamBytes, e->nal_len);
   CHECK(c->tail_zero, "picture %u slice %u: no zeros behind the NAL unit", pic, k);
   CHECK((c->desc.BitstreamPhys & 15u) == 0, "bitstream offset not aligned");

   const SUNXI_VE_H264_FRAME *cf = &m->Frames[m->CurrentFrame], *of = &o->Frames[o->CurrentFrame];
   CHECK(cf->TopFieldOrderCnt == of->TopFieldOrderCnt && cf->BottomFieldOrderCnt == of->BottomFieldOrderCnt &&
            cf->Structure == of->Structure,
         "picture %u slice %u: current frame POC %d/%d structure %u, oracle %d/%d %u", pic, k, cf->TopFieldOrderCnt,
         cf->BottomFieldOrderCnt, cf->Structure, of->TopFieldOrderCnt, of->BottomFieldOrderCnt, of->Structure);
   for (unsigned l = 0; l < 2; ++l) {
      for (unsigned i = 0; i < n[l]; ++i) {
         const SUNXI_VE_H264_FRAME *f = &m->Frames[m->RefList[l][i] >> 1];
         CHECK((m->RefList[l][i] & 1u) == 0, "a field in a frame's list");
         CHECK(f->TopFieldOrderCnt == e->refpoc[l][i][0] && f->BottomFieldOrderCnt == e->refpoc[l][i][1],
               "picture %u slice %u: list %u entry %u POC %d/%d, oracle %d/%d", pic, k, l, i, f->TopFieldOrderCnt,
               f->BottomFieldOrderCnt, e->refpoc[l][i][0], e->refpoc[l][i][1]);
         const uint32_t t = e->reftag[l][i];
         if (!t)
            continue;               /* a reference the oracle has not seen decoded (cannot happen in a conforming stream) */
         CHECK(c->reftag[l][i] == t && c->refchroma[l][i] == (t ^ CHROMA_XOR),
               "picture %u slice %u: list %u entry %u holds picture tag %08x/%08x, should be %08x", pic, k, l, i,
               c->reftag[l][i], c->refchroma[l][i], t);
         CHECK(c->reflast[l][i] == (t ^ 1u) && c->reflastchroma[l][i] == (t ^ 1u ^ CHROMA_XOR),
               "picture %u slice %u: list %u entry %u: last rows %08x/%08x, should be %08x", pic, k, l, i,
               c->reflast[l][i], c->reflastchroma[l][i], t ^ 1u);
      }
   }
   if (o->SliceType == 1 && e->coltag)
      CHECK(c->coltag == e->coltag && c->colbottom == (e->coltag ^ 2u),
            "picture %u slice %u: co-located motion data of %08x/%08x, should be %08x", pic, k, c->coltag,
            c->colbottom, e->coltag);
}

static void Record(RUN *r)
{
   if (!r->rec || r->nrec >= r->maxrec)
      return;
   PICIN *p = &r->rec[r->nrec++];
   *p = r->in;
   p->bs = (uint8_t *)malloc(r->in.len ? r->in.len : 1u);
   memcpy(p->bs, r->in.bs, r->in.len);
   p->cap = r->in.len;
}

static int OnPicture(void *ctx, const sunxi_h264_picture_info *info)
{
   RUN *r = (RUN *)ctx;
   if (!r->dxva || r->in.nsl == 0)
      return 0;
   const unsigned cur = r->perm[info->slot];
   g_cur_tag = TagOf(info->decode_index);
   if (r->mode == MODE_REFUSE_LATE && r->pictures == 5u)
      g_bo[r->tex.handle].refused = true;          /* the kernel refuses the textures from now on */
   if (r->mode == MODE_IOMMU_FULL && r->pictures == 5u)
      g_iommu_full = true;                          /* no IOVA for any scattered BO from now on */
   if (Recreating(r)) {
      /* A new decoder on the same textures: what it has not decoded comes from the slices. */
      sunxi_dxva_h264_destroy(r->dxva);
      r->dxva = NULL;
      const int crc = sunxi_dxva_h264_create(r->width_mbs * 16u, r->dec_h, &r->dxva);
      CHECK(crc == SUNXI_DXVA_OK, "recreate: %d", crc);
      if (crc != SUNXI_DXVA_OK)
         return 0;
      r->fresh_tag = g_cur_tag;
   }
   g_ncap = 0;
   Record(r);
   const int rc = sunxi_dxva_h264_decode(r->dxva, &r->surf[cur], r->surf, r->nsurf, &r->in.pp,
                                         r->in.use_qm ? &r->in.qm : NULL, r->in.sl, r->in.nsl, r->in.bs, r->in.len);
   CHECK(rc == SUNXI_DXVA_OK, "picture %u: decode returned %d", info->decode_index, rc);
   if (rc != SUNXI_DXVA_OK)
      r->dxva_failed = true;
   /* in a refused attempt the slices reach the kernel but not the engine: only the last pass counts */
   unsigned first = g_ncap >= r->nexp ? g_ncap - r->nexp : 0u;
   CHECK(g_ncap >= r->nexp, "picture %u: %u slices reached the engine, %u expected", info->decode_index, g_ncap,
         r->nexp);
   for (unsigned k = 0; k < r->nexp && first + k < g_ncap; ++k)
      Compare(info->decode_index, k, &r->exp[k], &g_cap[first + k]);
   if (g_ncap > first) {
      const CAP *c = &g_cap[first];
      const bool direct = c->frames_bo[c->desc.H264.CurrentFrame] == r->tex.handle;
      r->direct_pictures += direct;
      /* Above 4 GiB the IOMMU kernel maps the texture like any other; a full window refuses it. */
      const bool wantDirect = r->mode == MODE_DIRECT || r->mode == MODE_TALL || IsMft(r->mode) ||
                              (r->mode == MODE_HIGH && g_kmd_iommu) ||
                              ((r->mode == MODE_REFUSE_LATE || r->mode == MODE_IOMMU_FULL) && r->pictures < 5u);
      CHECK(direct == wantDirect, "picture %u decoded %s (%s)", info->decode_index, direct ? "in place" : "through a copy",
            kModeName[r->mode]);
      for (unsigned k = first; k < g_ncap; ++k)
         CHECK(g_cap[k].desc.Pitch == (direct ? r->tex.stride : ((r->width_mbs * 16u + 63u) & ~63u)),
               "picture %u: pitch %u (%s, texture stride %u)", info->decode_index, g_cap[k].desc.Pitch,
               direct ? "in place" : "copy", r->tex.stride);
   }
   /* the picture is in its texture slice */
   const uint8_t *tex = g_bo[r->tex.handle].mem + (size_t)r->tex.stride * r->tex_h * 3u / 2u * r->slice_of[cur];
   CHECK(Get32(tex) == g_cur_tag, "picture %u: texture luma tag %08x, should be %08x", info->decode_index, Get32(tex),
         g_cur_tag);
   CHECK(Get32(tex + (size_t)r->tex.stride * r->tex_h) == (g_cur_tag ^ CHROMA_XOR), "picture %u: texture chroma tag",
         info->decode_index);
   if (r->coded_h <= r->tex_h) {
      const unsigned w16 = r->width_mbs * 16u;
      CHECK(Get32(tex + (size_t)(r->coded_h - 1u) * r->tex.stride + w16 - 4u) == (g_cur_tag ^ 1u),
            "picture %u: texture last luma row", info->decode_index);
   }
   r->tag_of_surface[cur] = g_cur_tag;
   r->pictures++;
   return 0;
}

static void TakeOutputs(RUN *r)
{
   sunxi_h264_output out;
   while (sunxi_h264_dec_get_output((sunxi_h264_dec *)r->oracle, &out) == SUNXI_H264_OK) {
      if (r->tex.handle && !r->dxva_failed) {
         const unsigned idx = r->perm[out.slot];
         const uint8_t *tex = g_bo[r->tex.handle].mem + (size_t)r->tex.stride * r->tex_h * 3u / 2u * r->slice_of[idx];
         CHECK(Get32(tex) == TagOf(out.decode_index), "output %u (surface %u): tag %08x, should be %08x",
               out.decode_index, idx, Get32(tex), TagOf(out.decode_index));
      }
      sunxi_h264_dec_release((sunxi_h264_dec *)r->oracle, out.slot);
      r->outputs++;
   }
}

static void RunStream(const uint8_t *data, size_t bytes, MODE mode, const char *name, PICIN *rec, unsigned maxrec,
                      unsigned *nrec)
{
   RUN r;
   memset(&r, 0, sizeof(r));
   r.mode = mode;
   r.rec = rec;
   r.maxrec = maxrec;
   sunxi_h264_dec_params prm;
   sunxi_h264_dec_default_params(&prm);
   prm.callbacks.configure = OnConfigure;
   prm.callbacks.decode_slice = OnSlice;
   prm.callbacks.picture_done = OnPicture;
   prm.callback_ctx = &r;
   sunxi_h264_dec *dec = NULL;
   if (sunxi_h264_dec_create(&prm, &dec) != SUNXI_H264_OK) {
      CHECK(0, "oracle create");
      return;
   }
   r.oracle = (DEC *)dec;
   const int failuresBefore = g_failures;
   const int bosBefore = g_engine_bos;
   const int contigBefore = g_contig_bos, scatteredBefore = g_scattered_bos, iovaBefore = g_iova_slices;
   g_tex_slices = SURFACES;
   int rc = sunxi_h264_dec_feed(dec, data, bytes, 0);
   for (int guard = 0; guard < 100000; ++guard) {
      TakeOutputs(&r);
      if (rc == SUNXI_H264_OK) {
         rc = sunxi_h264_dec_drain(dec);
         TakeOutputs(&r);
         if (rc == SUNXI_H264_OK)
            break;
      }
      if (rc < 0)
         CHECK(0, "%s: oracle error %s (%s)", name, sunxi_h264_status_text(rc), sunxi_h264_dec_error_text(dec));
      rc = sunxi_h264_dec_feed(dec, NULL, 0, 0);
   }
   TakeOutputs(&r);
   sunxi_h264_dec_destroy(dec);
   sunxi_dxva_h264_destroy(r.dxva);
   CHECK(g_engine_bos == bosBefore, "%s: %d BOs of the decoder left", name, g_engine_bos - bosBefore);
   /* Which memory the decoder asked for, and whether the engine was ever given an IOVA. */
   const int contig = g_contig_bos - contigBefore, scattered = g_scattered_bos - scatteredBefore;
   const int iovaSlices = g_iova_slices - iovaBefore;
   if (!g_kmd_iommu) {
      CHECK(scattered == 0 && iovaSlices == 0, "%s: %d scattered BOs, %d IOVA slices without the IOMMU", name,
            scattered, iovaSlices);
   } else if (r.pictures) {
      CHECK(scattered > 0 && iovaSlices > 0, "%s: IOMMU kernel, but %d scattered BOs, %d IOVA slices", name,
            scattered, iovaSlices);
      if (mode == MODE_IOMMU_FULL)
         CHECK(contig > 0, "%s: window full, but the decoder never moved into contiguous BOs", name);
      else
         CHECK(contig == 0, "%s: %d contiguous BOs with the IOMMU kernel", name, contig);
   }
   g_iommu_full = false;
   if (r.tex.handle)
      CHECK(g_bo[r.tex.handle].bo_maps == 0, "%s: texture still mapped %d times", name, g_bo[r.tex.handle].bo_maps);
   TexFree(&r);
   free(r.in.bs);
   if (nrec)
      *nrec = r.nrec;
   printf("%-14s %-6s %-38s %3u pictures, %3u slices, %3u outputs, %3u in place, up to %2u refs%s\n", name,
          g_kmd_iommu ? "IOMMU" : "contig", kModeName[mode], r.pictures, r.slices, r.outputs, r.direct_pictures,
          r.max_refs, g_failures == failuresBefore ? "" : "  FAILED");
}

/* ---- reference lists the encoder streams do not have ------------------------------------------ */

/*
 * Hand-made slice headers (no slice data the fake engine would look at) on
 * a 2 x 2 macroblock picture, poc type 2, MaxFrameNum 16, decoded in place
 * (texture slice = DXVA index), so each list entry names its texture
 * through LumaPhys: list 1 equal to list 0 (8.2.4.2.4: first two swapped),
 * long-term references and their modification, frame_num wrapping, a frame
 * with one field marked (not in the lists of a frame).
 */
typedef struct {
   uint8_t b[64];
   unsigned pos;
} BW;

static void PutBits(BW *w, uint32_t v, unsigned n)
{
   while (n--) {
      if ((v >> n) & 1u)
         w->b[w->pos >> 3] |= (uint8_t)(0x80u >> (w->pos & 7u));
      w->pos++;
   }
}

static void PutUe(BW *w, uint32_t v)
{
   unsigned lz = 0;
   while (((v + 1u) >> (lz + 1u)) != 0u)
      lz++;
   PutBits(w, 0, lz);
   PutBits(w, v + 1u, lz + 1u);
}

typedef struct {
   unsigned surface;
   int frame_num, poc, is_long, used;
} SYNREF;

typedef struct {
   int slice_type, frame_num, poc;
   unsigned n[2];
   unsigned rplm[2][4][2];      /* (idc, value) */
   unsigned nrplm[2];
   SYNREF refs[6];
   unsigned nrefs;
   unsigned expect[2][4];       /* DXVA indices */
} SYN;

static void Synthetic(const char *what, const SYN *t)
{
   enum { W = 32, H = 32, SLICE_BYTES = W * H * 3 / 2 };
   TEXRES tex;
   TexMake(&tex, W, W, H, true, false);
   sunxi_dxva_surface surf[SURFACES];
   for (unsigned i = 0; i < SURFACES; ++i)
      surf[i].resource = &tex.base, surf[i].slice = i;
   sunxi_dxva_h264 *dec = NULL;
   CHECK(sunxi_dxva_h264_create(W, H, &dec) == SUNXI_DXVA_OK, "%s: create", what);

   DXVA_PicParams_H264 pp;
   memset(&pp, 0, sizeof(pp));
   pp.wFrameWidthInMbsMinus1 = 1;
   pp.wFrameHeightInMbsMinus1 = 1;
   pp.CurrPic.Index7Bits = 0;
   pp.num_ref_frames = 6;
   pp.chroma_format_idc = 1;
   pp.frame_mbs_only_flag = 1;
   pp.MbsConsecutiveFlag = 1;
   pp.log2_max_frame_num_minus4 = 0;
   pp.pic_order_cnt_type = 2;
   pp.direct_8x8_inference_flag = 1;
   pp.frame_num = (USHORT)t->frame_num;
   pp.CurrFieldOrderCnt[0] = pp.CurrFieldOrderCnt[1] = t->poc;
   for (unsigned i = 0; i < 16u; ++i)
      pp.RefFrameList[i].bPicEntry = 0xFF;
   for (unsigned i = 0; i < t->nrefs; ++i) {
      pp.RefFrameList[i].Index7Bits = (UCHAR)t->refs[i].surface;
      pp.RefFrameList[i].AssociatedFlag = (UCHAR)t->refs[i].is_long;
      pp.FrameNumList[i] = (USHORT)t->refs[i].frame_num;
      pp.FieldOrderCntList[i][0] = pp.FieldOrderCntList[i][1] = t->refs[i].poc;
      pp.UsedForReferenceFlags |= (uint32_t)t->refs[i].used << (2u * i);
   }

   BW w;
   memset(&w, 0, sizeof(w));
   PutBits(&w, 0x01, 8);               /* nal_ref_idc 0, coded slice */
   PutUe(&w, 0);                       /* first_mb_in_slice */
   PutUe(&w, (uint32_t)t->slice_type);
   PutUe(&w, 0);                       /* pic_parameter_set_id */
   PutBits(&w, (uint32_t)t->frame_num, 4);
   if (t->slice_type == 1)
      PutBits(&w, 1, 1);               /* direct_spatial_mv_pred_flag */
   PutBits(&w, 1, 1);                  /* num_ref_idx_active_override_flag */
   PutUe(&w, t->n[0] - 1u);
   if (t->slice_type == 1)
      PutUe(&w, t->n[1] - 1u);
   for (unsigned l = 0; l < (t->slice_type == 1 ? 2u : 1u); ++l) {
      PutBits(&w, t->nrplm[l] ? 1u : 0u, 1);
      if (!t->nrplm[l])
         continue;
      for (unsigned k = 0; k < t->nrplm[l]; ++k) {
         PutUe(&w, t->rplm[l][k][0]);
         PutUe(&w, t->rplm[l][k][1]);
      }
      PutUe(&w, 3);
   }
   PutUe(&w, 0);                       /* slice_qp_delta */
   const unsigned headerBits = w.pos;
   PutBits(&w, 0xAAAAAAu, 24);         /* "slice data" */
   PutBits(&w, 1, 1);                  /* rbsp_stop_one_bit */
   const unsigned nalBytes = (w.pos + 7u) / 8u;
   uint8_t bs[80] = { 0, 0, 1 };
   memcpy(bs + 3, w.b, nalBytes);
   for (unsigned i = 0; i + 2u < nalBytes; ++i)
      CHECK(w.b[i] || w.b[i + 1] || w.b[i + 2] > 3, "%s: the hand-made slice needs emulation prevention", what);
   DXVA_Slice_H264_Short sl = { 0, nalBytes + 3u, 0 };

   g_ncap = 0;
   g_cur_tag = 0x7777u;
   const int rc = sunxi_dxva_h264_decode(dec, &surf[0], surf, SURFACES, &pp, NULL, &sl, 1, bs, nalBytes + 3u);
   CHECK(rc == SUNXI_DXVA_OK && g_ncap == 1, "%s: decode %d, %u slices", what, rc, g_ncap);
   if (g_ncap == 1) {
      const SUNXI_VE_SLICE_DESC *d = &g_cap[0].desc;
      CHECK(d->SliceDataBitOffset == headerBits, "%s: header %u bits, should be %u", what, d->SliceDataBitOffset,
            headerBits);
      for (unsigned l = 0; l < 2; ++l) {
         for (unsigned i = 0; i < t->n[l] && (l == 0 || t->slice_type == 1); ++i) {
            const unsigned slot = d->H264.RefList[l][i] >> 1;
            const unsigned surface = (unsigned)(d->H264.Frames[slot].LumaPhys / SLICE_BYTES);
            CHECK(g_cap[0].frames_bo[slot] == tex.handle && surface == t->expect[l][i],
                  "%s: list %u entry %u is surface %u, should be %u", what, l, i, surface, t->expect[l][i]);
         }
      }
   }
   sunxi_dxva_h264_destroy(dec);
   FboFree(tex.handle);
}

static void SyntheticTests(void)
{
   const int before = g_failures;
   /* B, every reference before the current picture: list 1 = list 0 with the first two swapped */
   SYN a = { .slice_type = 1, .frame_num = 3, .poc = 12, .n = { 3, 3 }, .nrefs = 3,
             .refs = { { 5, 0, 0, 0, 3 }, { 6, 1, 4, 0, 3 }, { 7, 2, 8, 0, 3 } },
             .expect = { { 7, 6, 5 }, { 6, 7, 5 } } };
   Synthetic("B with list 1 = list 0", &a);
   /* B, references on both sides: nothing swapped */
   SYN b = { .slice_type = 1, .frame_num = 3, .poc = 6, .n = { 3, 3 }, .nrefs = 3,
             .refs = { { 5, 0, 0, 0, 3 }, { 6, 1, 4, 0, 3 }, { 7, 2, 8, 0, 3 } },
             .expect = { { 6, 5, 7 }, { 7, 6, 5 } } };
   Synthetic("B with references on both sides", &b);
   /* P with long-term references, then long_term_pic_num 2 and abs_diff_pic_num_minus1 1 moved forward */
   SYN c = { .slice_type = 0, .frame_num = 7, .poc = 14, .n = { 4, 0 }, .nrefs = 4,
             .refs = { { 9, 2, 6, 1, 3 }, { 3, 5, 10, 0, 3 }, { 4, 0, 2, 1, 3 }, { 8, 6, 12, 0, 3 } },
             .nrplm = { 2, 0 }, .rplm = { { { 2, 2 }, { 0, 1 } } },
             .expect = { { 9, 3, 8, 4 } } };
   Synthetic("P with long-term references", &c);
   SYN c2 = c;
   c2.nrplm[0] = 0;
   const unsigned initial[4] = { 8, 3, 4, 9 };
   memcpy(c2.expect[0], initial, sizeof(initial));
   Synthetic("P with long-term references, initial order", &c2);
   /* frame_num wrapping (MaxFrameNum 16), and a frame with only its top field marked */
   SYN d = { .slice_type = 0, .frame_num = 1, .poc = 34, .n = { 2, 0 }, .nrefs = 3,
             .refs = { { 2, 15, 30, 0, 3 }, { 11, 0, 32, 0, 3 }, { 12, 14, 28, 0, 1 } },
             .expect = { { 11, 2 } } };
   Synthetic("P across a frame_num wrap", &d);
   printf("synthetic reference lists: %s\n", g_failures == before ? "ok" : "FAILED");
}

/* ---- argument checks ------------------------------------------------------------------------- */

static void ArgumentTests(const PICIN *rec, unsigned nrec)
{
   sunxi_dxva_h264 *dec = NULL;
   CHECK(sunxi_dxva_h264_create(0, 64, &dec) == SUNXI_DXVA_UNSUPPORTED && !dec, "zero width");
   CHECK(sunxi_dxva_h264_create(65, 64, &dec) == SUNXI_DXVA_UNSUPPORTED, "odd width");
   CHECK(sunxi_dxva_h264_create(8192, 64, &dec) == SUNXI_DXVA_UNSUPPORTED, "too wide");
   CHECK(sunxi_dxva_h264_create(64, 64, NULL) == SUNXI_DXVA_ERR, "no out");
   g_no_ve = true;
   CHECK(sunxi_dxva_h264_create(64, 64, &dec) == SUNXI_DXVA_NO_DEVICE, "no video engine");
   g_no_ve = false;
   sunxi_dxva_h264_destroy(NULL);
   if (nrec < 2)
      return;

   const unsigned w16 = (rec[0].pp.wFrameWidthInMbsMinus1 + 1u) * 16u;
   const unsigned h16 = (rec[0].pp.wFrameHeightInMbsMinus1 + 1u) * 16u;
   TEXRES tex;
   TexMake(&tex, w16, w16, h16, true, false);
   sunxi_dxva_surface surf[SURFACES];
   for (unsigned i = 0; i < SURFACES; ++i)
      surf[i].resource = &tex.base, surf[i].slice = i;
   const int bosBefore = g_engine_bos;
   CHECK(sunxi_dxva_h264_create(w16, h16, &dec) == SUNXI_DXVA_OK, "create");
   const PICIN *p = &rec[0];
   const unsigned cur = p->pp.CurrPic.Index7Bits;
#define DEC_(pp, sl, nsl, bs, len) \
   sunxi_dxva_h264_decode(dec, &surf[cur], surf, SURFACES, pp, p->use_qm ? &p->qm : NULL, sl, nsl, bs, len)
   CHECK(sunxi_dxva_h264_decode(NULL, &surf[cur], surf, SURFACES, &p->pp, NULL, p->sl, p->nsl, p->bs, p->len) ==
            SUNXI_DXVA_ERR, "no decoder");
   CHECK(DEC_(NULL, p->sl, p->nsl, p->bs, p->len) == SUNXI_DXVA_ERR, "no picture parameters");
   CHECK(DEC_(&p->pp, p->sl, 0, p->bs, p->len) == SUNXI_DXVA_ERR, "no slices");
   CHECK(DEC_(&p->pp, p->sl, p->nsl, p->bs, 0) == SUNXI_DXVA_ERR, "no bitstream");
   CHECK(sunxi_dxva_h264_decode(dec, &surf[cur], surf, cur, &p->pp, NULL, p->sl, p->nsl, p->bs, p->len) ==
            SUNXI_DXVA_ERR, "current index beyond the surfaces");
   DXVA_Slice_H264_Short sl = p->sl[0];
   sl.SliceBytesInBuffer = (UINT)p->len + 1u;
   CHECK(DEC_(&p->pp, &sl, 1, p->bs, p->len) == SUNXI_DXVA_ERR, "slice beyond the buffer");
   sl = p->sl[0];
   sl.BSNALunitDataLocation = 0xFFFFFFF0u;
   CHECK(DEC_(&p->pp, &sl, 1, p->bs, p->len) == SUNXI_DXVA_ERR, "slice location beyond the buffer");
   sl = p->sl[0];
   sl.wBadSliceChopping = 1;
   CHECK(DEC_(&p->pp, &sl, 1, p->bs, p->len) == SUNXI_DXVA_ERR, "chopped slice");
   DXVA_PicParams_H264 pp = p->pp;
   pp.field_pic_flag = 1;
   CHECK(DEC_(&pp, p->sl, p->nsl, p->bs, p->len) == SUNXI_DXVA_UNSUPPORTED, "field picture");
   pp = p->pp;
   pp.chroma_format_idc = 2;
   CHECK(DEC_(&pp, p->sl, p->nsl, p->bs, p->len) == SUNXI_DXVA_UNSUPPORTED, "4:2:2");
   pp = p->pp;
   pp.bit_depth_luma_minus8 = 2;
   CHECK(DEC_(&pp, p->sl, p->nsl, p->bs, p->len) == SUNXI_DXVA_UNSUPPORTED, "10 bits");
   pp = p->pp;
   pp.num_slice_groups_minus1 = 1;
   CHECK(DEC_(&pp, p->sl, p->nsl, p->bs, p->len) == SUNXI_DXVA_UNSUPPORTED, "slice groups");
   pp = p->pp;
   pp.wFrameWidthInMbsMinus1 = 300;
   CHECK(DEC_(&pp, p->sl, p->nsl, p->bs, p->len) == SUNXI_DXVA_UNSUPPORTED, "wider than 4096");
   pp = p->pp;
   pp.CurrPic.bPicEntry = 0xFF;
   CHECK(DEC_(&pp, p->sl, p->nsl, p->bs, p->len) == SUNXI_DXVA_ERR, "no current picture");
   pp = p->pp;
   pp.RefFrameList[0].Index7Bits = (UCHAR)cur;
   pp.UsedForReferenceFlags |= 3u;
   CHECK(DEC_(&pp, p->sl, p->nsl, p->bs, p->len) == SUNXI_DXVA_ERR, "decoding into a reference");
   pp = p->pp;
   pp.RefFrameList[0].Index7Bits = 100;
   pp.UsedForReferenceFlags |= 3u;
   CHECK(DEC_(&pp, p->sl, p->nsl, p->bs, p->len) == SUNXI_DXVA_ERR, "reference beyond the surfaces");
   /* a BO too small for the slice */
   TEXRES small = tex;
   small.size = (uint64_t)w16 * h16;
   sunxi_dxva_surface bad = { &small.base, 0 };
   CHECK(sunxi_dxva_h264_decode(dec, &bad, surf, SURFACES, &p->pp, NULL, p->sl, p->nsl, p->bs, p->len) ==
            SUNXI_DXVA_ERR, "BO too small");
   /* textures that are not an NV12 stack of SURFACES slices of at least the decoder's size */
   TEXRES odd = tex;
   odd.base.height0 += 2;
   bad.resource = &odd.base;
   CHECK(sunxi_dxva_h264_decode(dec, &bad, surf, SURFACES, &p->pp, NULL, p->sl, p->nsl, p->bs, p->len) ==
            SUNXI_DXVA_UNSUPPORTED, "height0 not 3 * slices * n");
   odd = tex;
   odd.base.height0 = (h16 - 16u) * 3u / 2u * SURFACES;
   CHECK(sunxi_dxva_h264_decode(dec, &bad, surf, SURFACES, &p->pp, NULL, p->sl, p->nsl, p->bs, p->len) ==
            SUNXI_DXVA_UNSUPPORTED, "slices lower than the decoder");
   odd = tex;
   odd.base.width0 = w16 - 16u;
   CHECK(sunxi_dxva_h264_decode(dec, &bad, surf, SURFACES, &p->pp, NULL, p->sl, p->nsl, p->bs, p->len) ==
            SUNXI_DXVA_UNSUPPORTED, "texture narrower than the decoder");
   CHECK(sunxi_dxva_h264_decode(dec, &surf[cur], surf, 200, &p->pp, NULL, p->sl, p->nsl, p->bs, p->len) ==
            SUNXI_DXVA_ERR, "more surfaces than DXVA indices");
   /* the real picture still decodes, then the adapter goes away */
   CHECK(DEC_(&p->pp, p->sl, p->nsl, p->bs, p->len) == SUNXI_DXVA_OK, "first picture after the refusals");
   g_remove_device = true;
   CHECK(DEC_(&rec[1].pp, rec[1].sl, rec[1].nsl, rec[1].bs, rec[1].len) == SUNXI_DXVA_NO_DEVICE, "adapter removed");
   g_remove_device = false;
#undef DEC_
   sunxi_dxva_h264_destroy(dec);
   CHECK(g_engine_bos == bosBefore, "argument tests: %d BOs left", g_engine_bos - bosBefore);
   CHECK(g_driver_map_attempts == 0, "the decoder tried to map or free a texture BO through the escape");
   FboFree(tex.handle);
}

/* ---- fuzz ---------------------------------------------------------------------------------- */

static uint32_t g_rng = 12345u;

static uint32_t Rand(void)
{
   g_rng = g_rng * 1103515245u + 12345u;
   return g_rng >> 8;
}

static void Fuzz(const PICIN *rec, unsigned nrec, unsigned rounds, bool copy)
{
   if (nrec == 0)
      return;
   const unsigned w16 = (rec[0].pp.wFrameWidthInMbsMinus1 + 1u) * 16u;
   const unsigned h16 = (rec[0].pp.wFrameHeightInMbsMinus1 + 1u) * 16u;
   const unsigned stride = copy ? ((w16 + 31u) & ~31u) + 16u : (w16 + 63u) & ~63u;
   TEXRES tex;
   TexMake(&tex, w16, stride, h16, !copy && !g_kmd_iommu, false);
   sunxi_dxva_surface surf[SURFACES];
   for (unsigned i = 0; i < SURFACES; ++i)
      surf[i].resource = &tex.base, surf[i].slice = (i * 5u + 1u) % SURFACES;
   const int bosBefore = g_engine_bos;
   unsigned results[8] = { 0 };
   sunxi_dxva_h264 *dec = NULL;
   for (unsigned round = 0; round < rounds; ++round) {
      if (!dec && sunxi_dxva_h264_create(w16, h16, &dec) != SUNXI_DXVA_OK) {
         CHECK(0, "fuzz create");
         break;
      }
      const unsigned victim = Rand() % nrec;
      for (unsigned i = 0; i < nrec && i <= victim; ++i) {
         PICIN in = rec[i];
         uint8_t *bs = (uint8_t *)malloc(in.len + 1u);
         memcpy(bs, in.bs, in.len);
         if (i == victim) {
            const unsigned what = Rand() % 4u, count = 1u + Rand() % 8u;
            for (unsigned k = 0; k < count; ++k) {
               if (what == 0)
                  ((uint8_t *)&in.pp)[Rand() % 200u] ^= (uint8_t)(1u << (Rand() % 8u));
               else if (what == 1 && in.len)
                  bs[Rand() % in.len] ^= (uint8_t)(1u << (Rand() % 8u));
               else if (what == 2 && in.nsl) {
                  DXVA_Slice_H264_Short *s = &in.sl[Rand() % in.nsl];
                  if (Rand() & 1u)
                     s->BSNALunitDataLocation += Rand() % 64u - 32u;
                  else
                     s->SliceBytesInBuffer += Rand() % 64u - 32u;
               } else {
                  ((uint8_t *)&in.qm)[Rand() % sizeof(in.qm)] = (uint8_t)Rand();
                  in.use_qm = true;
               }
            }
         }
         const unsigned cur = in.pp.CurrPic.Index7Bits;
         const int rc = sunxi_dxva_h264_decode(dec, cur < SURFACES ? &surf[cur] : &surf[0], surf, SURFACES, &in.pp,
                                               in.use_qm ? &in.qm : NULL, in.sl, in.nsl, bs, in.len);
         CHECK(rc <= 0 && rc >= SUNXI_DXVA_NO_MEMORY, "fuzz: result %d", rc);
         results[-rc & 7]++;
         free(bs);
      }
      if (Rand() % 16u == 0) {
         sunxi_dxva_h264_destroy(dec);
         dec = NULL;
      }
   }
   sunxi_dxva_h264_destroy(dec);
   CHECK(g_engine_bos == bosBefore, "fuzz: %d BOs left", g_engine_bos - bosBefore);
   CHECK(g_bo[tex.handle].bo_maps == 0, "fuzz: texture still mapped");
   CHECK(g_driver_map_attempts == 0, "fuzz: the decoder tried to map or free a texture BO through the escape");
   printf("fuzz (%s, %s kernel): %u rounds: %u ok, %u errors, %u unsupported, %u no memory\n",
          copy ? "copy mode" : "in place", g_kmd_iommu ? "IOMMU" : "contiguous-only", rounds, results[0], results[1],
          results[3], results[4]);
   FboFree(tex.handle);
}

/* ---- main ---------------------------------------------------------------------------------- */

static uint8_t *ReadFile(const char *path, size_t *bytes)
{
   FILE *f = fopen(path, "rb");
   if (!f)
      return NULL;
   fseek(f, 0, SEEK_END);
   const long n = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint8_t *p = n > 0 ? (uint8_t *)malloc((size_t)n) : NULL;
   if (p && fread(p, 1, (size_t)n, f) != (size_t)n) {
      free(p);
      p = NULL;
   }
   fclose(f);
   *bytes = p ? (size_t)n : 0u;
   return p;
}

int main(int argc, char **argv)
{
   int a = 1;
   if (a < argc && !strcmp(argv[a], "-v")) {
      g_verbose = 1;
      a++;
   }
   if (a >= argc) {
      printf("usage: sunxi_dxva_h264_test [-v] a.h264 [b.h264 ...]\n");
      return 2;
   }
   enum { MAXREC = 24 };
   static PICIN rec[MAXREC];
   unsigned nrec = 0;
   for (; a < argc; ++a) {
      size_t bytes = 0;
      uint8_t *data = ReadFile(argv[a], &bytes);
      if (!data) {
         printf("cannot read %s\n", argv[a]);
         g_failures++;
         continue;
      }
      const char *name = strrchr(argv[a], '/') ? strrchr(argv[a], '/') + 1 : argv[a];
      /* Every mode against a kernel before SUNXI_GPU_ACCEL_VE_FLAG_IOMMU, then against one with it. */
      for (int k = 0; k < 2; ++k) {
         g_kmd_iommu = k == 1;
         for (int m = 0; m < MODE_COUNT; ++m) {
            if (m == MODE_IOMMU_FULL && !g_kmd_iommu)
               continue;
            unsigned n = 0;
            const bool record = nrec == 0 && m == MODE_COPY && !g_kmd_iommu;
            RunStream(data, bytes, (MODE)m, name, record ? rec : NULL, MAXREC, &n);
            if (record)
               nrec = n;
         }
      }
      g_kmd_iommu = false;
      free(data);
   }
   SyntheticTests();
   ArgumentTests(rec, nrec);
   Fuzz(rec, nrec, 300, true);
   Fuzz(rec, nrec, 300, false);
   g_kmd_iommu = true;
   Fuzz(rec, nrec, 300, true);
   Fuzz(rec, nrec, 300, false);
   g_kmd_iommu = false;
   for (unsigned i = 0; i < nrec; ++i)
      free(rec[i].bs);
   printf("%s: %d failures\n", g_failures ? "FAILED" : "PASSED", g_failures);
   return g_failures ? 1 : 0;
}
