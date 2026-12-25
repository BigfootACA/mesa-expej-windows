/*
 * sunxi_dxva_h264.c: H.264 DXVA decoding (short slice format) on the
 * Allwinner A733 Cedar video engine, through sunxi_gpu's
 * SunxiGpuEscAccelVeH264 escape. Contract: sunxi_dxva_h264.h.
 *
 * The application (Microsoft's decoder MFT, a browser) parses the parameter
 * sets, manages the DPB and hands over one picture at a time: the picture
 * parameters (every SPS/PPS field the slices need, the reference frame list
 * with order counts and frame numbers), optionally the scaling matrices,
 * and the slices as NAL units. Here each slice header is parsed with the
 * picture parameters standing in for the parameter sets, the reference
 * lists are built (initialisation and modification, H.264 8.2.4) on the
 * DXVA reference frame list, and the slice goes to the engine as a
 * SUNXI_VE_SLICE_DESC (drivers/sunxi_cedar_ve/ve_hw.h), every
 * address an offset into a sunxi_gpu BO.
 *
 * Frame slots. The engine has 18 frame slots; a slot is the picture and its
 * co-located motion data (the "MV-col" buffer, written when the picture is
 * decoded, read when it is the first entry of list 1 of a B slice). A slot
 * belongs to a DXVA picture index (a surface) from the decode of that
 * surface until the slot is needed for another one; a reference keeps its
 * slot, so its motion data stays with it. A picture needs at most 16
 * references + itself = 17 slots. A slot is reused least recently used
 * first, and never while its surface is in the reference frame list.
 *
 * Pitch. The engine writes and reads rows of SUNXI_VE_SLICE_DESC.Pitch
 * bytes (ABI 2), which must be a multiple of 32 in practice: at pitch
 * 720 (a 720-wide stream, PicWidthInMbs * 16, what the engine got before
 * ABI 2) the A733 read references back wrong from the first inter picture
 * on, while 704 and 736 decoded right. Native linear textures have their
 * stride aligned to 64 bytes, so every width decodes in place at the
 * texture's stride, and the decoder's own pictures use align64 too.
 *
 * Memory. A kernel driver that reports SUNXI_GPU_ACCEL_VE_FLAG_IOMMU maps
 * any BO into the IOMMU for the engine: ordinary (scattered) textures can
 * be decoded into, and the decoder's own BOs (bitstream, work memory,
 * motion data, copy-mode pictures) are scattered BELOW_4G BOs. Without the
 * flag the engine takes only SUNXI_GPU_BO_FLAG_CONTIGUOUS BOs below 4 GiB,
 * and so are the decoder's own. If the kernel refuses a copy-mode slice
 * (which names only the decoder's own BOs) while they are scattered (IOVA
 * window full, say), they move into contiguous BOs for the rest of the
 * stream (contents copied) and the picture is decoded again.
 *  - Direct mode: target and references are decoded in place in the NV12
 *    textures (luma at the slice base, chroma stride * height behind it),
 *    when every one has the target's stride, a multiple of 32 of at least
 *    PicWidthInMbs * 16, and the coded frame fits the slice. If the kernel
 *    refuses a texture BO (not contiguous or above 4 GiB without the
 *    IOMMU, too small, no room for it in the IOMMU), the decoder switches
 *    to copy mode for good and decodes the picture again.
 *  - Copy mode: every slot has a decoder-owned picture BO (CPU cached) of
 *    pitch align64(PicWidthInMbs * 16). The engine decodes into
 *    the slot's BO, references are always the slots' BOs, and the CPU copies
 *    the picture into the target texture after its last slice. When the
 *    decoder enters copy mode with references that were decoded in place,
 *    or meets a reference it did not decode, the reference is first copied
 *    from its texture into its slot's BO.
 *
 * Supported: frames (progressive, PAFF frame pictures, MBAFF), I/P/B
 * slices, CAVLC and CABAC, explicit and implicit weighted prediction,
 * scaling matrices, long-term references, several slices per picture.
 * SUNXI_DXVA_UNSUPPORTED, as in sunxi_h264_dec.c: field pictures, slice
 * groups, SP/SI slices, data partitioning, anything but 8-bit 4:2:0, more
 * than 4096 x 4096. Redundant slices (redundant_pic_cnt > 0) are skipped.
 *
 * Copied, with the parameter set tables replaced by the picture parameters
 * and the decoder's slots by the DXVA reference frame list, from
 * windows-sunxi drivers/sunxi_cedar_ve/umd/sunxi_h264_dec.c
 * (MIT): the bit reader (Bits, Ue, UeMax, Se, Unescape), the slice header
 * parser (ParseSlice), its range checks (CheckSlice), FrameNumWrap,
 * SortSlots, BuildRefLists, the scan tables and the SUNXI_VE_H264_PARAMS
 * fill of DecodeSlice. The buffer layout follows the --gpu path of
 * tools/ve-h264-test.c.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_dxva_h264.h"

#include "ve_hw.h"
#include "imagination/vulkan/winsys/wddm/gpu/sunxi_gpu_uapi.h"
#include "util/sunxi_trace.h"
#include "pipe/p_state.h"         /* pipe_resource: width0, height0 of the stacked texture */

/* ---- what the native Gallium driver provides (pvr_native_screen.c, pvr_native_wddm.c) ---- */

/* The kernel BO behind a native resource and its linear stride. */
extern bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle, uint64_t *size,
                                        unsigned *stride);
/* A sunxi_gpu escape on the driver's adapter (BO create / map / sync / destroy, ACCEL_*): NTSTATUS. */
extern int32_t pvr_native_os_escape(uint32_t op, void *data, uint32_t size);
/* CPU mapping of one of the driver's BOs (start of the BO); NULL on failure. */
extern void *pvr_native_os_bo_map(uint32_t handle);
/* Cache maintenance of such a mapping (nothing unless the BO is CPU cached). */
extern void pvr_native_os_sync_map(void *addr);
/* Ends a pvr_native_os_bo_map. */
extern int pvr_native_os_munmap(void *addr, size_t length);

/* ---- limits and constants ------------------------------------------------------- */

#define MAX_SLOTS SUNXI_VE_H264_MAX_FRAMES      /* 18 */
#define MAX_DXVA_INDEX 128u                     /* Index7Bits */
#define PAGE_BYTES 4096u
#define BITSTREAM_TAIL 64u                      /* the engine's bit reader reads ahead (ve_hw.c) */
#define BITSTREAM_MIN_BYTES (1u << 20)
#define BITSTREAM_MAX_NAL (32u << 20)           /* VE_MAX_BITSTREAM (ve_hw.c) */
#define SLICE_HEADER_BYTES 8192u                /* escaped bytes looked at for a slice header */
#define NEIGHBOR_SLACK 0x4000u                  /* the kernel moves the neighbour buffer to a 16 KiB boundary */
#define LOG_LIMIT 32u

#define NT_ACCESS_DENIED 0xC0000022u
#define NT_INVALID_DEVICE_REQUEST 0xC0000010u
#define NT_BUFFER_OVERFLOW 0x80000005u
#define NT_NOT_FOUND 0xC0000225u
#define NT_DEVICE_REMOVED 0xC00002B6u
#define NT_ADAPTER_RESET 0xC01E0003u
#define NT_DEVICE_NOT_READY 0xC00000A3u
#define NT_NOT_SUPPORTED 0xC00000BBu
#define NT_REVISION_MISMATCH 0xC0000059u

/* Results of one slice besides the SUNXI_DXVA_* codes. */
#define SLICE_SKIPPED 1                         /* redundant slice: not decoded, not an error */
#define SLICE_DIRECT_REFUSED 2                  /* the kernel refused a texture BO: go to copy mode */
#define SLICE_SCATTER_REFUSED 3                 /* refused with the decoder's BOs scattered: make them contiguous */

/* ---- sunxi_gpu BOs ---------------------------------------------------------------- */

typedef struct {
   uint32_t handle;
   uint32_t flags;
   uint8_t *map;
   uint64_t bytes;
} VBO;

typedef struct {
   int surface;                 /* DXVA picture index of the picture in it; -1: none */
   bool own_valid;              /* pic holds the picture (copy mode) */
   uint64_t last_use;
   VBO mv;                      /* co-located motion data: two fields of sizes.MvColFieldBytes */
   VBO pic;                     /* copy mode: the picture, rows of PicWidthInMbs * 16 bytes */
} SLOT;

struct sunxi_dxva_h264 {
   unsigned width, height;      /* SampleWidth / SampleHeight: the least a texture slice must hold */

   /* the stream the buffers are made for */
   bool configured;
   unsigned width_mbs, frame_height_mbs, map_units;
   bool frame_mbs_only;
   uint32_t pitch;              /* copy mode: align64(PicWidthInMbs * 16) */
   uint32_t luma_bytes, frame_bytes;
   uint32_t chroma_off;         /* copy mode: the chroma plane in a slot's picture BO (CopyModeLayout) */
   SUNXI_VE_H264_BUFFER_SIZES sizes;

   VBO work;                    /* pic info, neighbour (+ slack), deblock, intra prediction */
   uint32_t pic_info_off, neighbor_off, deblock_off, intra_pred_off;
   VBO bitstream;

   SLOT slots[MAX_SLOTS];
   uint64_t clock;
   bool copy_mode;              /* for good, once entered */
   bool iommu;                  /* the kernel takes any BO (SUNXI_GPU_ACCEL_VE_FLAG_IOMMU) */
   bool contiguous;             /* the decoder's own BOs are CONTIGUOUS (no IOMMU, or fallen back for the stream) */

   uint8_t *req;                /* SUNXI_GPU_ESC_ACCEL_VE_H264 + SUNXI_VE_SLICE_DESC */
   uint8_t rbsp[SLICE_HEADER_BYTES];
   unsigned logged;
};

typedef struct sunxi_dxva_h264 DEC;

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
   int n = snprintf(msg, sizeof(msg), "sunxi_dxva_h264: ");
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

/*
 * Placement of the decoder's own BOs: below 4 GiB, contiguous unless the
 * kernel maps scattered pages into the IOMMU for the engine (BELOW_4G
 * keeps them within the IOMMU's 34-bit reach as well).
 */
static uint32_t EngineFlags(const DEC *dec)
{
   return dec->contiguous ? SUNXI_GPU_BO_FLAG_CONTIGUOUS | SUNXI_GPU_BO_FLAG_BELOW_4G : SUNXI_GPU_BO_FLAG_BELOW_4G;
}

/* A BO for the engine (flags: EngineFlags and extras), mapped. 0 or NTSTATUS. */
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

/* CPU cache maintenance of a CPU-cached BO: after CPU writes for the engine, before CPU reads of what it wrote. */
static void BoSync(VBO *bo)
{
   if (!bo->handle || !(bo->flags & SUNXI_GPU_BO_FLAG_CPU_CACHED))
      return;
   SUNXI_GPU_ESC_BO_SYNC r;
   memset(&r, 0, sizeof(r));
   r.bo_handle = bo->handle;
   (void)pvr_native_os_escape(SunxiGpuEscBoSync, &r, (uint32_t)sizeof(r));
}

static void Fence(void)
{
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

/* ---- bits (sunxi_h264_dec.c) ---------------------------------------------------- */

typedef struct {
   const uint8_t *d;
   size_t nbits;
   size_t pos;
   int err;
} BR;

static uint32_t Bits(BR *b, unsigned n)
{
   uint32_t v = 0;
   while (n--) {
      if (b->pos >= b->nbits) {
         b->err = 1;
         return 0;
      }
      v = (v << 1) | ((b->d[b->pos >> 3] >> (7u - (b->pos & 7u))) & 1u);
      b->pos++;
   }
   return v;
}

static uint32_t Ue(BR *b)
{
   unsigned zeros = 0;
   while (!b->err && Bits(b, 1) == 0) {
      if (++zeros > 31) {
         b->err = 1;
         return 0;
      }
   }
   if (b->err || zeros == 0)
      return 0;
   return ((1u << zeros) - 1u) + Bits(b, zeros);
}

static uint32_t UeMax(BR *b, uint32_t max)
{
   const uint32_t v = Ue(b);
   if (v > max) {
      b->err = 1;
      return 0;
   }
   return v;
}

static int32_t Se(BR *b)
{
   const uint32_t k = Ue(b);
   return (k & 1u) ? (int32_t)((k + 1u) / 2u) : -(int32_t)(k / 2u);
}

static size_t Unescape(const uint8_t *in, size_t n, uint8_t *out)
{
   size_t o = 0;
   int zeros = 0;
   for (size_t i = 0; i < n; ++i) {
      if (zeros >= 2 && in[i] == 3) {
         zeros = 0;
         continue;
      }
      out[o++] = in[i];
      zeros = in[i] == 0 ? zeros + 1 : 0;
   }
   return o;
}

/* Coding (zigzag) position -> raster position (sunxi_h264_dec.c). */
static const uint8_t kZigzag4[16] = { 0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15 };
static const uint8_t kZigzag8[64] = {
   0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
   35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63 };

/* ---- the parameter sets, from the picture parameters -------------------------------- */

typedef struct {
   unsigned width_mbs, frame_height_mbs, map_units;
   int frame_mbs_only, mbaff, direct_8x8;
   int log2_max_frame_num, poc_type, log2_max_poc_lsb, delta_always_zero;
   int bottom_field_pic_order, redundant_pic_cnt_present;
   int num_ref[2], weighted_pred, weighted_bipred_idc, pic_init_qp, cabac, deblocking_control;
   int chroma_qp_off, second_chroma_qp_off, transform_8x8, constrained_intra;
} PS;

/* SUNXI_DXVA_OK, UNSUPPORTED (a tool the engine or this decoder does not do), ERR (out of range). */
static int MakePs(const DXVA_PicParams_H264 *pp, PS *ps)
{
   memset(ps, 0, sizeof(*ps));
   if (pp->chroma_format_idc != 1 || pp->bit_depth_luma_minus8 != 0 || pp->bit_depth_chroma_minus8 != 0 ||
       pp->residual_colour_transform_flag)
      return SUNXI_DXVA_UNSUPPORTED;
   if (pp->num_slice_groups_minus1 != 0)
      return SUNXI_DXVA_UNSUPPORTED;
   if (pp->field_pic_flag)
      return SUNXI_DXVA_UNSUPPORTED;     /* as sunxi_h264_dec.c: field pictures are not decoded */

   ps->width_mbs = (unsigned)pp->wFrameWidthInMbsMinus1 + 1u;
   ps->frame_height_mbs = (unsigned)pp->wFrameHeightInMbsMinus1 + 1u;
   if (ps->width_mbs > 256u || ps->frame_height_mbs > 256u)
      return SUNXI_DXVA_UNSUPPORTED;
   ps->frame_mbs_only = pp->frame_mbs_only_flag;
   ps->mbaff = pp->MbaffFrameFlag;
   if (!ps->frame_mbs_only && (ps->frame_height_mbs & 1u))
      return SUNXI_DXVA_ERR;
   if (ps->frame_mbs_only && ps->mbaff)
      return SUNXI_DXVA_ERR;
   ps->map_units = ps->frame_mbs_only ? ps->frame_height_mbs : ps->frame_height_mbs / 2u;
   ps->direct_8x8 = pp->direct_8x8_inference_flag ? 1 : 0;
   if (!ps->frame_mbs_only && !ps->direct_8x8)
      return SUNXI_DXVA_ERR;              /* 7.4.2.1.1: required without frame_mbs_only */

   ps->log2_max_frame_num = pp->log2_max_frame_num_minus4 + 4;
   ps->poc_type = pp->pic_order_cnt_type;
   ps->log2_max_poc_lsb = pp->log2_max_pic_order_cnt_lsb_minus4 + 4;
   ps->delta_always_zero = pp->delta_pic_order_always_zero_flag ? 1 : 0;
   if (ps->log2_max_frame_num > 16 || ps->poc_type > 2 || (ps->poc_type == 0 && ps->log2_max_poc_lsb > 16))
      return SUNXI_DXVA_ERR;
   ps->bottom_field_pic_order = pp->pic_order_present_flag ? 1 : 0;
   ps->redundant_pic_cnt_present = pp->redundant_pic_cnt_present_flag ? 1 : 0;
   ps->num_ref[0] = pp->num_ref_idx_l0_active_minus1 + 1;
   ps->num_ref[1] = pp->num_ref_idx_l1_active_minus1 + 1;
   ps->weighted_pred = pp->weighted_pred_flag;
   ps->weighted_bipred_idc = pp->weighted_bipred_idc;
   ps->pic_init_qp = (int8_t)pp->pic_init_qp_minus26;
   ps->cabac = pp->entropy_coding_mode_flag ? 1 : 0;
   ps->deblocking_control = pp->deblocking_filter_control_present_flag ? 1 : 0;
   ps->chroma_qp_off = (int8_t)pp->chroma_qp_index_offset;
   ps->second_chroma_qp_off = (int8_t)pp->second_chroma_qp_index_offset;
   ps->transform_8x8 = pp->transform_8x8_mode_flag;
   ps->constrained_intra = pp->constrained_intra_pred_flag;
   if (ps->num_ref[0] > 32 || ps->num_ref[1] > 32 || ps->weighted_bipred_idc > 2)
      return SUNXI_DXVA_ERR;
   if (ps->pic_init_qp < -26 - 36 || ps->pic_init_qp > 25 || ps->chroma_qp_off < -12 || ps->chroma_qp_off > 12 ||
       ps->second_chroma_qp_off < -12 || ps->second_chroma_qp_off > 12)
      return SUNXI_DXVA_ERR;
   return SUNXI_DXVA_OK;
}

/* ---- slice header (sunxi_h264_dec.c ParseSlice, CheckSlice) --------------------------- */

enum { SliceP = 0, SliceB = 1, SliceI = 2 };

typedef struct {
   int nal_ref_idc, idr, first_mb, slice_type, frame_num, field_pic, bottom_field;
   int redundant_pic_cnt, direct_spatial, num_ref[2];
   int rplm_count[2];
   struct { uint8_t idc; uint32_t val; } rplm[2][66];
   int use_weights, luma_denom, chroma_denom;
   SUNXI_VE_H264_WEIGHT w[2][32];
   int cabac_init_idc, slice_qp, disable_deblock, alpha, beta;
   uint32_t header_bits;                /* from the NAL header byte to slice_data() */
} SLICE;

/* 0 = parsed; -1 = broken; 1 = SP/SI slice. */
static int ParseSliceHeader(const PS *ps, const uint8_t *rbsp, size_t n, int nalType, int nalRefIdc, SLICE *s)
{
   BR b = { rbsp, n * 8, 8, 0 };
   memset(s, 0, sizeof(*s));
   s->nal_ref_idc = nalRefIdc;
   s->idr = nalType == 5;
   s->first_mb = (int)UeMax(&b, 256u * 256u * 2u);
   uint32_t st = Ue(&b);
   if (b.err || st > 9)
      return -1;
   st %= 5;
   if (st > 2)
      return 1;
   s->slice_type = (int)st;
   (void)UeMax(&b, 255);               /* pic_parameter_set_id: the picture parameters are that PPS */
   if (b.err)
      return -1;

   s->frame_num = (int)Bits(&b, (unsigned)ps->log2_max_frame_num);
   if (!ps->frame_mbs_only) {
      s->field_pic = (int)Bits(&b, 1);
      if (s->field_pic)
         s->bottom_field = (int)Bits(&b, 1);
   }
   if (s->idr)
      (void)UeMax(&b, 65535);          /* idr_pic_id */
   if (ps->poc_type == 0) {
      (void)Bits(&b, (unsigned)ps->log2_max_poc_lsb);    /* pic_order_cnt_lsb: the order counts are given */
      if (ps->bottom_field_pic_order && !s->field_pic)
         (void)Se(&b);                 /* delta_pic_order_cnt_bottom */
   } else if (ps->poc_type == 1 && !ps->delta_always_zero) {
      (void)Se(&b);                    /* delta_pic_order_cnt[0] */
      if (ps->bottom_field_pic_order && !s->field_pic)
         (void)Se(&b);                 /* delta_pic_order_cnt[1] */
   }
   if (ps->redundant_pic_cnt_present)
      s->redundant_pic_cnt = (int)UeMax(&b, 127);
   if (st == SliceB)
      s->direct_spatial = (int)Bits(&b, 1);

   if (st != SliceI) {
      const int lists = st == SliceB ? 2 : 1;
      s->num_ref[0] = ps->num_ref[0];
      if (st == SliceB)
         s->num_ref[1] = ps->num_ref[1];
      if (Bits(&b, 1)) {
         s->num_ref[0] = (int)UeMax(&b, 31) + 1;
         if (st == SliceB)
            s->num_ref[1] = (int)UeMax(&b, 31) + 1;
      }
      if (b.err || s->num_ref[0] > 32 || s->num_ref[1] > 32)
         return -1;

      for (int l = 0; l < lists; ++l) {
         if (!Bits(&b, 1))
            continue;
         for (;;) {
            const uint32_t idc = Ue(&b);
            if (b.err || idc > 3 || s->rplm_count[l] >= 66)
               return -1;
            if (idc == 3)
               break;
            s->rplm[l][s->rplm_count[l]].idc = (uint8_t)idc;
            s->rplm[l][s->rplm_count[l]].val = Ue(&b);
            s->rplm_count[l]++;
         }
      }

      if ((ps->weighted_pred && st == SliceP) || (ps->weighted_bipred_idc == 1 && st == SliceB)) {
         s->use_weights = 1;
         s->luma_denom = (int)UeMax(&b, 7);
         s->chroma_denom = (int)UeMax(&b, 7);   /* ChromaArrayType is 1 */
         if (b.err)
            return -1;
         for (int l = 0; l < lists; ++l) {
            for (int i = 0; i < s->num_ref[l]; ++i) {
               SUNXI_VE_H264_WEIGHT *w = &s->w[l][i];
               w->LumaWeight = (int16_t)(1 << s->luma_denom);
               w->ChromaWeight[0] = w->ChromaWeight[1] = (int16_t)(1 << s->chroma_denom);
               if (Bits(&b, 1)) {
                  w->LumaWeight = (int16_t)Se(&b);
                  w->LumaOffset = (int16_t)Se(&b);
               }
               if (Bits(&b, 1)) {
                  for (int j = 0; j < 2; ++j) {
                     w->ChromaWeight[j] = (int16_t)Se(&b);
                     w->ChromaOffset[j] = (int16_t)Se(&b);
                  }
               }
            }
         }
      }
   }

   /* dec_ref_pic_marking(): the application did the marking; read past it. */
   if (nalRefIdc != 0) {
      if (s->idr) {
         (void)Bits(&b, 2);            /* no_output_of_prior_pics_flag, long_term_reference_flag */
      } else if (Bits(&b, 1)) {
         for (int count = 0;; ++count) {
            const uint32_t op = Ue(&b);
            if (b.err || op > 6 || count >= 66)
               return -1;
            if (op == 0)
               break;
            if (op != 5)
               (void)Ue(&b);
            if (op == 3)
               (void)Ue(&b);
         }
      }
   }

   if (ps->cabac && st != SliceI)
      s->cabac_init_idc = (int)UeMax(&b, 2);
   const int32_t qpDelta = Se(&b);
   if (qpDelta < -128 || qpDelta > 128)
      return -1;
   s->slice_qp = 26 + ps->pic_init_qp + qpDelta;
   if (ps->deblocking_control) {
      s->disable_deblock = (int)UeMax(&b, 2);
      if (s->disable_deblock != 1) {
         s->alpha = Se(&b);
         s->beta = Se(&b);
      }
   }
   s->header_bits = (uint32_t)b.pos;
   return b.err ? -1 : 0;
}

/* Ranges the engine relies on (7.4.3). NULL if the slice is fine. */
static const char *CheckSlice(const SLICE *s, const PS *ps)
{
   const int maxPicNum = 1 << ps->log2_max_frame_num;
   const int picSizeInMbs = (int)(ps->width_mbs * ps->frame_height_mbs);
   const int mbaffFrame = ps->mbaff && !s->field_pic;
   if (s->first_mb * (1 + mbaffFrame) >= picSizeInMbs)
      return "first_mb_in_slice beyond the picture";
   if (s->slice_qp < 0 || s->slice_qp > 51)
      return "slice QP out of range";
   if (s->alpha < -6 || s->alpha > 6 || s->beta < -6 || s->beta > 6)
      return "deblocking offsets out of range";
   for (int l = 0; l < 2; ++l) {
      for (int k = 0; k < s->rplm_count[l]; ++k) {
         if (s->rplm[l][k].idc < 2 && s->rplm[l][k].val >= (uint32_t)maxPicNum)
            return "reference list modification out of range";
      }
   }
   return NULL;
}

/* ---- reference lists (sunxi_h264_dec.c BuildRefLists, on the DXVA list) ---------------- */

/* One entry of RefFrameList that is a reference. */
typedef struct {
   unsigned surface;            /* Index7Bits */
   int is_long;
   int frame_num;               /* FrameNumList: FrameNum, or LongTermFrameIdx of a long-term reference */
   int long_idx;
   int top_poc, bottom_poc;
   int top_ref, bottom_ref;     /* UsedForReferenceFlags */
} REF;

static int RefPoc(const REF *f)
{
   return f->top_poc < f->bottom_poc ? f->top_poc : f->bottom_poc;
}

static int FrameNumWrap(const REF *f, const SLICE *s, const PS *ps)
{
   return f->frame_num > s->frame_num ? f->frame_num - (1 << ps->log2_max_frame_num) : f->frame_num;
}

static void SortEntries(int *e, const int *keys, int n, int descending)
{
   for (int i = 1; i < n; ++i) {
      const int s = e[i];
      int j = i;
      while (j > 0 && (descending ? keys[e[j - 1]] < keys[s] : keys[e[j - 1]] > keys[s])) {
         e[j] = e[j - 1];
         j--;
      }
      e[j] = s;
   }
}

/* RefPicList0/1 of a slice of a frame, as indices into refs. 0 on success, else why is set. */
static int BuildRefLists(const REF *refs, int nrefs, const SLICE *s, const PS *ps, int curPoc, int lists[2][33],
                         const char **why)
{
   int wrap[16] = { 0 }, poc[16] = { 0 }, lidx[16] = { 0 };
   int sh[16], lg[16], nSh = 0, nLg = 0;
   for (int i = 0; i < nrefs; ++i) {
      const REF *f = &refs[i];
      wrap[i] = FrameNumWrap(f, s, ps);
      poc[i] = RefPoc(f);
      lidx[i] = f->long_idx;
      /* A frame takes part in the lists of a frame only with both fields marked (8.2.4.2.1). */
      if (!f->top_ref || !f->bottom_ref)
         continue;
      if (f->is_long)
         lg[nLg++] = i;
      else
         sh[nSh++] = i;
   }
   SortEntries(lg, lidx, nLg, 0);

   int init[2][32], len[2] = { 0, 0 };
   if (s->slice_type == SliceP) {
      SortEntries(sh, wrap, nSh, 1);
      for (int i = 0; i < nSh; ++i)
         init[0][len[0]++] = sh[i];
      for (int i = 0; i < nLg; ++i)
         init[0][len[0]++] = lg[i];
   } else {
      int before[16], after[16], nB = 0, nA = 0;
      for (int i = 0; i < nSh; ++i) {
         if (poc[sh[i]] < curPoc)
            before[nB++] = sh[i];
         else
            after[nA++] = sh[i];
      }
      SortEntries(before, poc, nB, 1);
      SortEntries(after, poc, nA, 0);
      for (int i = 0; i < nB; ++i)
         init[0][len[0]++] = before[i];
      for (int i = 0; i < nA; ++i)
         init[0][len[0]++] = after[i];
      for (int i = 0; i < nA; ++i)
         init[1][len[1]++] = after[i];
      for (int i = 0; i < nB; ++i)
         init[1][len[1]++] = before[i];
      for (int i = 0; i < nLg; ++i) {
         init[0][len[0]++] = lg[i];
         init[1][len[1]++] = lg[i];
      }
      if (len[1] > 1 && memcmp(init[0], init[1], (size_t)len[1] * sizeof(int)) == 0) {
         const int t = init[1][0];
         init[1][0] = init[1][1];
         init[1][1] = t;
      }
   }

   const int maxPicNum = 1 << ps->log2_max_frame_num;
   for (int l = 0; l < (s->slice_type == SliceB ? 2 : 1); ++l) {
      const int num = s->num_ref[l];
      if (len[l] == 0) {
         *why = l == 0 ? "no reference frame for list 0" : "no reference frame for list 1";
         return -1;
      }
      /* A list shorter than the slice says: not valid, but harmless if the entries are not used. */
      for (int i = 0; i < num; ++i)
         lists[l][i] = init[l][i < len[l] ? i : 0];

      int pred = s->frame_num, refIdx = 0;
      for (int k = 0; k < s->rplm_count[l] && refIdx < num; ++k) {
         const uint32_t idc = s->rplm[l][k].idc, val = s->rplm[l][k].val;
         int pic = -1;
         if (idc < 2) {
            const int diff = (int)val + 1;
            if (idc == 0)
               pred = pred - diff < 0 ? pred - diff + maxPicNum : pred - diff;
            else
               pred = pred + diff >= maxPicNum ? pred + diff - maxPicNum : pred + diff;
            const int picNum = pred > s->frame_num ? pred - maxPicNum : pred;
            for (int i = 0; i < nSh; ++i)
               if (wrap[sh[i]] == picNum)
                  pic = sh[i];
         } else {
            for (int i = 0; i < nLg; ++i)
               if (lidx[lg[i]] == (int)val)
                  pic = lg[i];
         }
         if (pic < 0) {
            *why = l == 0 ? "list 0 modification names a picture that is not a reference"
                          : "list 1 modification names a picture that is not a reference";
            return -1;
         }
         for (int c = num; c > refIdx; --c)
            lists[l][c] = lists[l][c - 1];
         lists[l][refIdx++] = pic;
         int nn = refIdx;
         for (int c = refIdx; c <= num; ++c)
            if (lists[l][c] != pic)
               lists[l][nn++] = lists[l][c];
      }
   }
   return 0;
}

/* ---- surfaces ----------------------------------------------------------------------- */

typedef struct {
   uint32_t handle;
   unsigned stride;
   unsigned height;             /* luma rows of a slice of the texture */
   uint64_t base;               /* of the slice's luma; chroma at base + stride * height */
} SURF;

/*
 * Where a surface's slice lies (sunxi_dxva_h264.h): the resource is the
 * stacked R8 texture of an NV12 array of surface_count slices, so a slice
 * has height0 * 2 / (3 * surface_count) luma rows. SUNXI_DXVA_OK,
 * UNSUPPORTED (a texture smaller than the decoder, or not such a stack),
 * or ERR (no BO, a slice outside it).
 */
static int SurfaceInfo(const DEC *dec, const sunxi_dxva_surface *s, unsigned surfaceCount, SURF *out)
{
   memset(out, 0, sizeof(*out));
   if (!s || !s->resource || surfaceCount == 0u || s->slice >= surfaceCount)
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
 * Can the engine write the coded frame into this slice as it is? Rows of
 * the slice's stride (a multiple of 32, at least PicWidthInMbs * 16, what
 * SUNXI_VE_SLICE_DESC.Pitch takes), all the coded rows inside the slice.
 * What the kernel asks of the BO besides (without the IOMMU: contiguous,
 * below 4 GiB; with it: room in its IOVA window) shows only in its answer:
 * a refusal sends the decoder to copy mode.
 */
static bool DirectOk(const DEC *dec, const SURF *s)
{
   /* A733 truncates the low ten bits of the H.264 luma address. In a
    * 320x240 NV12 array the odd slices start 512 bytes into a KiB and
    * overwrite the preceding slice's chroma. Check the array pitch too
    * so we choose aligned private pictures before decoding slice zero. */
   const uint64_t y_bytes = (uint64_t)s->stride * s->height;
   if ((s->base | y_bytes | (y_bytes * 3u / 2u)) & 1023u)
      return false;
   return s->handle && (s->stride & 31u) == 0u && s->stride >= dec->width_mbs * 16u && s->stride <= 0xFFE0u &&
          dec->frame_height_mbs * 16u <= s->height;
}

/* Rows and bytes of a row that a copy between a slot and a texture slice moves. */
static void CopyExtent(const DEC *dec, const SURF *s, unsigned *rows, unsigned *cols)
{
   unsigned r = dec->frame_height_mbs * 16u;
   if (r > s->height)
      r = s->height;
   *rows = r & ~1u;
   const unsigned width = dec->width_mbs * 16u;
   *cols = s->stride < width ? s->stride : width;
}

/* Copy mode: the slot's picture into the texture slice. */
static int ExportPicture(DEC *dec, SLOT *slot, const SURF *t)
{
   uint8_t *dst = (uint8_t *)pvr_native_os_bo_map(t->handle);
   if (!dst)
      return SUNXI_DXVA_ERR;
   BoSync(&slot->pic);                 /* what the engine wrote, not stale cache lines */
   unsigned rows, cols;
   CopyExtent(dec, t, &rows, &cols);
   const uint8_t *src = slot->pic.map;
   uint8_t *y = dst + t->base, *uv = dst + t->base + (uint64_t)t->stride * t->height;
   for (unsigned r = 0; r < rows; ++r)
      memcpy(y + (size_t)r * t->stride, src + (size_t)r * dec->pitch, cols);
   for (unsigned r = 0; r < rows / 2u; ++r)
      memcpy(uv + (size_t)r * t->stride, src + dec->chroma_off + (size_t)r * dec->pitch, cols);
   pvr_native_os_sync_map(dst);
   pvr_native_os_munmap(dst, 0);
   return SUNXI_DXVA_OK;
}

/* Copy mode: a reference that is only in its texture into the slot's picture BO. */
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
      memcpy(dst + dec->chroma_off + (size_t)r * dec->pitch, uv + (size_t)r * t->stride, cols);
   pvr_native_os_munmap(src, 0);
   BoSync(&slot->pic);                 /* to memory, for the engine */
   slot->own_valid = true;
}

/* ---- buffers of a stream ---------------------------------------------------------------- */

static void FreeSlots(DEC *dec)
{
   for (unsigned i = 0; i < MAX_SLOTS; ++i) {
      BoFree(&dec->slots[i].mv);
      BoFree(&dec->slots[i].pic);
      memset(&dec->slots[i], 0, sizeof(dec->slots[i]));
      dec->slots[i].surface = -1;
   }
}

static void FreeStream(DEC *dec)
{
   FreeSlots(dec);
   BoFree(&dec->work);
   BoFree(&dec->bitstream);
   dec->configured = false;
}

static int NoMemory(DEC *dec, const char *what, uint64_t bytes, uint32_t st)
{
   Log(dec, "no BO for %s (%llu bytes): NTSTATUS 0x%08x\n", what, (unsigned long long)bytes, (unsigned)st);
   return DeviceGone(st) ? SUNXI_DXVA_NO_DEVICE : SUNXI_DXVA_NO_MEMORY;
}

/* The work memory for this geometry; everything of an earlier one goes first. */
static int Configure(DEC *dec, const PS *ps)
{
   if (dec->configured && dec->width_mbs == ps->width_mbs && dec->map_units == ps->map_units &&
       dec->frame_mbs_only == (ps->frame_mbs_only != 0))
      return SUNXI_DXVA_OK;
   FreeStream(dec);
   dec->width_mbs = ps->width_mbs;
   dec->frame_height_mbs = ps->frame_height_mbs;
   dec->map_units = ps->map_units;
   dec->frame_mbs_only = ps->frame_mbs_only != 0;
   dec->pitch = (ps->width_mbs * 16u + 63u) & ~63u;   /* a multiple of 32 (file comment, Pitch) */
   dec->luma_bytes = dec->pitch * ps->frame_height_mbs * 16u;
   /*
    * Copy-mode picture BOs: the chroma plane on a page boundary and 32 rows
    * of slack behind the picture, as a texture slice has the next slice.
    * A margin only: with both (GPU 305) a 720-wide stream still failed on
    * the A7Z until the pitch became a multiple of 32. The engine is told
    * the chroma address: this costs only memory.
    */
   dec->chroma_off = (uint32_t)PageUp(dec->luma_bytes);
   dec->frame_bytes = (uint32_t)PageUp((uint64_t)dec->chroma_off + dec->luma_bytes / 2u + dec->pitch * 32u);
   /* Motion data sized for streams without direct_8x8_inference, the larger case. */
   SunxiVeHwH264BufferSizes(ps->width_mbs, ps->map_units, dec->frame_mbs_only, false, &dec->sizes);

   dec->pic_info_off = 0;
   dec->neighbor_off = dec->pic_info_off + (uint32_t)PageUp(dec->sizes.PicInfoBytes);
   dec->deblock_off = dec->neighbor_off + NEIGHBOR_SLACK + (uint32_t)PageUp(dec->sizes.NeighborBytes);
   dec->intra_pred_off = dec->deblock_off + (uint32_t)PageUp(dec->sizes.DeblockBytes);
   const uint32_t workBytes = dec->intra_pred_off + (uint32_t)PageUp(dec->sizes.IntraPredBytes);
   dec->contiguous = !dec->iommu;      /* a new stream: scattered BOs again where the kernel takes them */
   uint32_t st = BoCreate(&dec->work, workBytes, EngineFlags(dec));
   if (st)
      return NoMemory(dec, "the work memory", workBytes, st);
   memset(dec->work.map, 0, workBytes);
   st = BoCreate(&dec->bitstream, BITSTREAM_MIN_BYTES, EngineFlags(dec));
   if (st) {
      FreeStream(dec);
      return NoMemory(dec, "the bitstream", BITSTREAM_MIN_BYTES, st);
   }
   dec->configured = true;
   dec->copy_mode = false;             /* a new stream: try the textures again */
   Log(dec, "stream %ux%u macroblocks (%s%s), work %u bytes, motion data %u bytes a field, %s buffers\n",
       ps->width_mbs, ps->frame_height_mbs, ps->frame_mbs_only ? "frames" : "interlaced", ps->mbaff ? ", MBAFF" : "",
       workBytes, dec->sizes.MvColFieldBytes, dec->contiguous ? "contiguous" : "IOMMU-mapped");
   return SUNXI_DXVA_OK;
}

static int EnsureMv(DEC *dec, SLOT *slot)
{
   if (slot->mv.handle)
      return SUNXI_DXVA_OK;
   const uint64_t bytes = (uint64_t)dec->sizes.MvColFieldBytes * 2u;
   const uint32_t st = BoCreate(&slot->mv, bytes, EngineFlags(dec));
   if (st)
      return NoMemory(dec, "motion data", bytes, st);
   memset(slot->mv.map, 0, (size_t)slot->mv.bytes);
   return SUNXI_DXVA_OK;
}

static int EnsurePic(DEC *dec, SLOT *slot)
{
   if (slot->pic.handle)
      return SUNXI_DXVA_OK;
   /* Cached: the CPU reads every picture back; a write-combined read runs at 145 MB/s. */
   uint32_t st = BoCreate(&slot->pic, dec->frame_bytes, EngineFlags(dec) | SUNXI_GPU_BO_FLAG_CPU_CACHED);
   if (st && !DeviceGone(st))
      st = BoCreate(&slot->pic, dec->frame_bytes, EngineFlags(dec));
   if (st)
      return NoMemory(dec, "a picture", dec->frame_bytes, st);
   slot->own_valid = false;
   return SUNXI_DXVA_OK;
}

/* One of the decoder's BOs into a contiguous one, contents and all. */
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
   BoSync(bo);                         /* what the engine wrote, not stale cache lines */
   memcpy(n.map, bo->map, (size_t)bo->bytes);
   BoSync(&n);                         /* to memory, for the engine */
   BoFree(bo);
   *bo = n;
   return SUNXI_DXVA_OK;
}

/*
 * The kernel refused a slice while the decoder's own BOs were scattered
 * (its IOVA window full, or the engine could not translate): they move into
 * contiguous BOs for the rest of the stream, which every kernel takes.
 * Pictures, motion data and work memory keep their contents.
 */
static int MigrateToContiguous(DEC *dec)
{
   dec->contiguous = true;
   Log(dec, "the kernel refused IOMMU-mapped buffers: moving the decoder's buffers into contiguous memory\n");
   int rc = MakeContiguous(dec, &dec->work, "the work memory");
   if (!rc)
      rc = MakeContiguous(dec, &dec->bitstream, "the bitstream");
   for (unsigned i = 0; !rc && i < MAX_SLOTS; ++i) {
      rc = MakeContiguous(dec, &dec->slots[i].mv, "motion data");
      if (!rc)
         rc = MakeContiguous(dec, &dec->slots[i].pic, "a picture");
   }
   return rc;
}

static int FindSlot(const DEC *dec, unsigned surface)
{
   for (int i = 0; i < (int)MAX_SLOTS; ++i)
      if (dec->slots[i].surface == (int)surface)
         return i;
   return -1;
}

/* A slot not needed by this picture: an unused one, else the least recently used. */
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

/* Slots of the references and of the current picture. */
static int AssignSlots(DEC *dec, const REF *refs, int nrefs, unsigned cur, int *refSlot, int *curSlot)
{
   bool need[MAX_SLOTS];
   memset(need, 0, sizeof(need));
   for (int i = 0; i < nrefs; ++i) {
      refSlot[i] = FindSlot(dec, refs[i].surface);
      if (refSlot[i] >= 0)
         need[refSlot[i]] = true;
   }
   for (int i = 0; i < nrefs; ++i) {
      if (refSlot[i] >= 0)
         continue;
      int s = FindSlot(dec, refs[i].surface);
      if (s < 0) {
         /* A reference this decoder has not decoded (or no longer holds): its texture stands in. */
         s = TakeSlot(dec, need);
         if (s < 0)
            return SUNXI_DXVA_ERR;
         SLOT *slot = &dec->slots[s];
         slot->surface = (int)refs[i].surface;
         slot->own_valid = false;
         const int rc = EnsureMv(dec, slot);
         if (rc)
            return rc;
         memset(slot->mv.map, 0, (size_t)slot->mv.bytes);
         Log(dec, "reference %u was not decoded here: its texture is used as it is\n", refs[i].surface);
      }
      need[s] = true;
      refSlot[i] = s;
   }
   int s = FindSlot(dec, cur);
   if (s < 0 || need[s])
      s = TakeSlot(dec, need);
   if (s < 0)
      return SUNXI_DXVA_ERR;
   SLOT *slot = &dec->slots[s];
   slot->surface = (int)cur;
   slot->own_valid = false;
   *curSlot = s;
   return EnsureMv(dec, slot);
}

/* ---- one slice ---------------------------------------------------------------------------- */

/* What stays the same for every slice of a picture. */
typedef struct {
   const DXVA_PicParams_H264 *pp;
   PS ps;
   REF refs[16];
   int nrefs;
   int refSlot[16];
   int curSlot;
   int curPoc;
   bool direct;
   SURF target;
   SURF refSurf[16];            /* direct mode */
   bool useScaling;
   uint8_t sc4[6][16], sc8[2][64];
} PIC;

static int EnsureBitstream(DEC *dec, size_t nalBytes)
{
   if (nalBytes + BITSTREAM_TAIL <= dec->bitstream.bytes)
      return SUNXI_DXVA_OK;
   const uint64_t want = PageUp((uint64_t)nalBytes + BITSTREAM_TAIL + (nalBytes >> 2));
   BoFree(&dec->bitstream);
   const uint32_t st = BoCreate(&dec->bitstream, want, EngineFlags(dec));
   if (st)
      return NoMemory(dec, "the bitstream", want, st);
   return SUNXI_DXVA_OK;
}

static int DecodeSlice(DEC *dec, const PIC *pic, const DXVA_Slice_H264_Short *sl, const uint8_t *bitstream,
                       size_t bitstreamBytes, bool first)
{
   const DXVA_PicParams_H264 *pp = pic->pp;
   const PS *ps = &pic->ps;

   /* ---- the NAL unit ---- */
   const size_t loc = sl->BSNALunitDataLocation, bytes = sl->SliceBytesInBuffer;
   if (sl->wBadSliceChopping != 0) {
      Log(dec, "slice split over buffers (wBadSliceChopping %u): not decoded\n", (unsigned)sl->wBadSliceChopping);
      return SUNXI_DXVA_ERR;
   }
   if (loc > bitstreamBytes || bytes > bitstreamBytes - loc || bytes < 2u)
      return SUNXI_DXVA_ERR;
   const uint8_t *p = bitstream + loc;
   size_t i = 0;
   while (i < bytes && p[i] == 0)
      i++;
   if (i >= 2u && i < bytes && p[i] == 1)
      i++;                             /* 00 00 01 or 00 00 00 01 */
   else if (i != 0)
      return SUNXI_DXVA_ERR;           /* (without a start code the NAL header comes first) */
   const uint8_t *nal = p + i;
   size_t len = bytes - i;
   /* The NAL unit ends at the next start code; trailing zeros are not part of it. */
   for (size_t j = 1; j + 2u < len; ++j) {
      if (nal[j] == 0 && nal[j + 1] == 0 && nal[j + 2] <= 2) {
         len = j;
         break;
      }
   }
   while (len > 0 && nal[len - 1] == 0)
      len--;
   if (len < 2u || (nal[0] & 0x80))
      return SUNXI_DXVA_ERR;
   const int type = nal[0] & 0x1F, refIdc = (nal[0] >> 5) & 3;
   if (type >= 2 && type <= 4)
      return SUNXI_DXVA_UNSUPPORTED;   /* data partitioning */
   if (type != 1 && type != 5)
      return SUNXI_DXVA_ERR;
   if (len > BITSTREAM_MAX_NAL)
      return SUNXI_DXVA_UNSUPPORTED;

   /* ---- the slice header ---- */
   SLICE s;
   const size_t rn = Unescape(nal, len < SLICE_HEADER_BYTES ? len : SLICE_HEADER_BYTES, dec->rbsp);
   const int prc = ParseSliceHeader(ps, dec->rbsp, rn, type, refIdc, &s);
   if (prc < 0) {
      Log(dec, "broken slice header\n");
      return SUNXI_DXVA_ERR;
   }
   if (prc > 0)
      return SUNXI_DXVA_UNSUPPORTED;   /* SP/SI */
   if (s.redundant_pic_cnt > 0)
      return SLICE_SKIPPED;
   if (s.field_pic)
      return SUNXI_DXVA_UNSUPPORTED;
   if (s.frame_num != pp->frame_num) {
      Log(dec, "slice frame_num %d, picture parameters %u\n", s.frame_num, (unsigned)pp->frame_num);
      return SUNXI_DXVA_ERR;
   }
   const char *bad = CheckSlice(&s, ps);
   if (bad) {
      Log(dec, "%s\n", bad);
      return SUNXI_DXVA_ERR;
   }
   int lists[2][33];
   memset(lists, 0, sizeof(lists));
   if (s.slice_type != SliceI) {
      const char *why = "";
      if (BuildRefLists(pic->refs, pic->nrefs, &s, ps, pic->curPoc, lists, &why) != 0) {
         Log(dec, "%s\n", why);
         return SUNXI_DXVA_ERR;
      }
   }

   /* ---- the request (sunxi_h264_dec.c DecodeSlice, tools/ve-h264-test.c GpuDecode) ---- */
   SUNXI_GPU_ESC_ACCEL_VE_H264 *req = (SUNXI_GPU_ESC_ACCEL_VE_H264 *)dec->req;
   SUNXI_VE_SLICE_DESC *d = (SUNXI_VE_SLICE_DESC *)(req + 1);
   memset(dec->req, 0, sizeof(*req) + sizeof(*d));
   req->desc_abi = SUNXI_VE_SLICE_DESC_ABI;
   req->desc_bytes = (uint32_t)sizeof(*d);
   req->bitstream_bo = dec->bitstream.handle;
   req->pic_info_bo = dec->work.handle;
   req->neighbor_bo = dec->work.handle;
   req->deblock_bo = dec->work.handle;
   req->intra_pred_bo = dec->work.handle;
   d->Codec = SunxiVeCodecH264;
   d->BitstreamPhys = 0;
   d->BitstreamBytes = (uint32_t)len;
   d->SliceDataBitOffset = s.header_bits;
   d->PicInfoPhys = dec->pic_info_off;
   d->NeighborPhys = dec->neighbor_off;
   d->DeblockPhys = dec->deblock_off;
   d->IntraPredPhys = dec->intra_pred_off;
   d->Pitch = pic->direct ? pic->target.stride : dec->pitch;   /* in place: every texture has the target's */

   SUNXI_VE_H264_PARAMS *v = &d->H264;
   v->PicWidthInMbs = (uint16_t)ps->width_mbs;
   v->PicHeightInMapUnits = (uint16_t)ps->map_units;
   v->ChromaFormatIdc = 1;
   v->FrameMbsOnly = (uint8_t)ps->frame_mbs_only;
   v->MbAdaptiveFrameField = (uint8_t)ps->mbaff;
   v->Direct8x8Inference = (uint8_t)ps->direct_8x8;
   v->EntropyCodingMode = (uint8_t)ps->cabac;
   v->Transform8x8Mode = (uint8_t)ps->transform_8x8;
   v->ConstrainedIntraPred = (uint8_t)ps->constrained_intra;
   v->WeightedPred = (uint8_t)ps->weighted_pred;
   v->WeightedBipredIdc = (uint8_t)ps->weighted_bipred_idc;
   v->NumRefIdxL0DefaultActive = (uint8_t)ps->num_ref[0];
   v->NumRefIdxL1DefaultActive = (uint8_t)ps->num_ref[1];
   v->ChromaQpIndexOffset = (int8_t)ps->chroma_qp_off;
   v->SecondChromaQpIndexOffset = (int8_t)ps->second_chroma_qp_off;
   v->SliceType = (uint8_t)s.slice_type;
   v->NalRefIdc = (uint8_t)s.nal_ref_idc;
   v->FirstSliceOfPicture = first ? 1u : 0u;
   v->DirectSpatialMvPred = (uint8_t)s.direct_spatial;
   v->CabacInitIdc = (uint8_t)s.cabac_init_idc;
   v->DisableDeblockingFilterIdc = (uint8_t)s.disable_deblock;
   v->SliceAlphaC0OffsetDiv2 = (int8_t)s.alpha;
   v->SliceBetaOffsetDiv2 = (int8_t)s.beta;
   v->SliceQp = (uint8_t)s.slice_qp;
   v->NumRefIdxL0Active = (uint8_t)s.num_ref[0];
   v->NumRefIdxL1Active = (uint8_t)s.num_ref[1];
   v->FirstMbInSlice = (uint32_t)s.first_mb;
   v->UseWeightTable = (uint8_t)s.use_weights;
   v->LumaLog2WeightDenom = (uint8_t)s.luma_denom;
   v->ChromaLog2WeightDenom = (uint8_t)s.chroma_denom;
   memcpy(v->Weights, s.w, sizeof(v->Weights));
   for (int l = 0; l < 2; ++l)
      for (int k = 0; k < s.num_ref[l]; ++k)
         v->RefList[l][k] = (uint8_t)(pic->refSlot[lists[l][k]] << 1);
   if (pic->useScaling) {
      v->UseScalingLists = 1;
      memcpy(v->Scaling4x4, pic->sc4, sizeof(v->Scaling4x4));
      memcpy(v->Scaling8x8, pic->sc8, sizeof(v->Scaling8x8));
   }
   v->CurrentFrame = (uint8_t)pic->curSlot;

   const uint8_t structure = ps->mbaff ? SUNXI_VE_H264_PIC_MBAFF : SUNXI_VE_H264_PIC_FRAME;
   for (int k = -1; k < pic->nrefs; ++k) {
      const int si = k < 0 ? pic->curSlot : pic->refSlot[k];
      SLOT *slot = &dec->slots[si];
      SUNXI_VE_H264_FRAME *f = &v->Frames[si];
      if (pic->direct) {
         const SURF *t = k < 0 ? &pic->target : &pic->refSurf[k];
         req->frames[si].picture_bo = t->handle;
         f->LumaPhys = t->base;
         f->ChromaPhys = t->base + (uint64_t)t->stride * t->height;
      } else {
         req->frames[si].picture_bo = slot->pic.handle;
         f->LumaPhys = 0;
         f->ChromaPhys = dec->chroma_off;
      }
      req->frames[si].mv_col_bo = slot->mv.handle;
      f->MvColPhys = 0;
      f->MvColFieldBytes = dec->sizes.MvColFieldBytes;
      f->Structure = structure;
      if (k < 0) {
         f->TopFieldOrderCnt = pp->CurrFieldOrderCnt[0];
         f->BottomFieldOrderCnt = pp->CurrFieldOrderCnt[1];
         f->TopIsReference = f->BottomIsReference = s.nal_ref_idc != 0;
      } else {
         f->TopFieldOrderCnt = pic->refs[k].top_poc;
         f->BottomFieldOrderCnt = pic->refs[k].bottom_poc;
         f->TopIsReference = (uint8_t)pic->refs[k].top_ref;
         f->BottomIsReference = (uint8_t)pic->refs[k].bottom_ref;
      }
   }

   /* ---- the bitstream, then the engine ---- */
   int rc = EnsureBitstream(dec, len);
   if (rc)
      return rc;
   req->bitstream_bo = dec->bitstream.handle;
   memcpy(dec->bitstream.map, nal, len);
   memset(dec->bitstream.map + len, 0, BITSTREAM_TAIL);
   Fence();

   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelVeH264, dec->req,
                                                      (uint32_t)(sizeof(*req) + sizeof(*d)));
   if (DeviceGone(st)) {
      Log(dec, "video engine escape: NTSTATUS 0x%08x\n", (unsigned)st);
      return SUNXI_DXVA_NO_DEVICE;
   }
   /* Refused for the memory, not for the slice: nothing was started. */
   const bool memoryRefused = st != 0u || req->check == SunxiVeSliceAddressAbove4G || (req->check == 0u && !req->fits);
   if (pic->direct && memoryRefused) {
      Log(dec, "the kernel refused the textures (NTSTATUS 0x%08x, check %u, fits %u): decoding into own buffers\n",
          (unsigned)st, req->check, req->fits);
      return SLICE_DIRECT_REFUSED;
   }
   if (memoryRefused && !dec->contiguous) {
      /* Copy mode names only the decoder's own BOs: they are the reason (IOVA window full, no translation). */
      Log(dec, "slice refused with IOMMU-mapped buffers (NTSTATUS 0x%08x, check %u, fits %u)\n", (unsigned)st,
          req->check, req->fits);
      return SLICE_SCATTER_REFUSED;
   }
   if (st != 0u || req->check != 0u || !req->fits) {
      Log(dec, "slice refused: NTSTATUS 0x%08x, check %u, fits %u\n", (unsigned)st, req->check, req->fits);
      return SUNXI_DXVA_ERR;
   }
   if ((req->irq_status & SUNXI_VE_H264_STAT_INT_MASK) != SUNXI_VE_H264_STAT_SLICE_DONE) {
      Log(dec, "engine status 0x%x after %u macroblocks (slice at %d)\n", req->irq_status, req->decoded_mbs,
          s.first_mb);
      return SUNXI_DXVA_ERR;
   }
   return SUNXI_DXVA_OK;
}

/* ---- pictures --------------------------------------------------------------------------- */

/* Copy mode from now on: every reference whose picture is only in its texture is fetched from there. */
static int PrepareCopyMode(DEC *dec, PIC *pic, const sunxi_dxva_surface *surfaces, unsigned surfaceCount)
{
   if (!dec->copy_mode)
      Log(dec, "copy mode: pictures are decoded into own buffers of pitch %u and copied\n", dec->pitch);
   dec->copy_mode = true;
   pic->direct = false;
   int rc = EnsurePic(dec, &dec->slots[pic->curSlot]);
   if (rc)
      return rc;
   for (int k = 0; k < pic->nrefs; ++k) {
      SLOT *slot = &dec->slots[pic->refSlot[k]];
      rc = EnsurePic(dec, slot);
      if (rc)
         return rc;
      if (slot->own_valid)
         continue;
      SURF t;
      if (pic->refs[k].surface < surfaceCount &&
          SurfaceInfo(dec, &surfaces[pic->refs[k].surface], surfaceCount, &t) == SUNXI_DXVA_OK)
         ImportPicture(dec, slot, &t);
   }
   return SUNXI_DXVA_OK;
}

static void ScalingLists(const DXVA_Qmatrix_H264 *qm, const PS *ps, PIC *pic)
{
   pic->useScaling = false;
   if (!qm)
      return;                          /* flat */
   bool flat = true;
   for (int k = 0; k < 6; ++k)
      for (int j = 0; j < 16; ++j)
         flat = flat && qm->bScalingLists4x4[k][j] == 16;
   if (ps->transform_8x8)
      for (int k = 0; k < 2; ++k)
         for (int j = 0; j < 64; ++j)
            flat = flat && qm->bScalingLists8x8[k][j] == 16;
   if (flat)
      return;
   /* DXVA gives the lists in coding (zigzag) order, the engine takes them in raster order. */
   pic->useScaling = true;
   for (int k = 0; k < 6; ++k)
      for (int j = 0; j < 16; ++j)
         pic->sc4[k][kZigzag4[j]] = qm->bScalingLists4x4[k][j];
   for (int k = 0; k < 2; ++k)
      for (int j = 0; j < 64; ++j)
         pic->sc8[k][kZigzag8[j]] = qm->bScalingLists8x8[k][j];
}

int sunxi_dxva_h264_decode(sunxi_dxva_h264 *dec,
                           const sunxi_dxva_surface *target,
                           const sunxi_dxva_surface *surfaces, unsigned surface_count,
                           const DXVA_PicParams_H264 *pp,
                           const DXVA_Qmatrix_H264 *qm,
                           const DXVA_Slice_H264_Short *slices, unsigned slice_count,
                           const uint8_t *bitstream, size_t bitstream_bytes)
{
   if (!dec || !target || !surfaces || !pp || !slices || slice_count == 0u || !bitstream || bitstream_bytes == 0u)
      return SUNXI_DXVA_ERR;
   if (surface_count > MAX_DXVA_INDEX)
      return SUNXI_DXVA_ERR;           /* it is also the slice layout: the texture's array size */
   const unsigned cur = pp->CurrPic.Index7Bits;
   if (pp->CurrPic.bPicEntry == 0xFF || cur >= surface_count || !target->resource)
      return SUNXI_DXVA_ERR;

   PIC pic;
   memset(&pic, 0, sizeof(pic));
   pic.pp = pp;
   int rc = MakePs(pp, &pic.ps);
   if (rc) {
      Log(dec, "picture parameters %s (chroma %u, depth %u/%u, slice groups %u, field %u, %ux%u MBs)\n",
          rc == SUNXI_DXVA_UNSUPPORTED ? "not supported" : "out of range", (unsigned)pp->chroma_format_idc,
          (unsigned)pp->bit_depth_luma_minus8, (unsigned)pp->bit_depth_chroma_minus8,
          (unsigned)pp->num_slice_groups_minus1, (unsigned)pp->field_pic_flag,
          (unsigned)pp->wFrameWidthInMbsMinus1 + 1u, (unsigned)pp->wFrameHeightInMbsMinus1 + 1u);
      return rc;
   }
   rc = Configure(dec, &pic.ps);
   if (rc)
      return rc;

   /* The references: entries of RefFrameList with a field marked "used for reference". */
   for (unsigned i = 0; i < 16u; ++i) {
      const DXVA_PicEntry_H264 *e = &pp->RefFrameList[i];
      const unsigned used = (pp->UsedForReferenceFlags >> (2u * i)) & 3u;
      if (e->bPicEntry == 0xFF || used == 0u)
         continue;
      if (e->Index7Bits == cur) {
         /* The decoder MFT's stand-in for a reference it does not have (it
          * started at an I picture that is no IDR). An I slice needs none;
          * a slice that does is refused by BuildRefLists. */
         Log(dec, "reference %u is the current picture %u: left out\n", i, cur);
         continue;
      }
      if (e->Index7Bits >= surface_count) {
         Log(dec, "reference %u: picture index %u (current %u, %u surfaces)\n", i, (unsigned)e->Index7Bits, cur,
             surface_count);
         return SUNXI_DXVA_ERR;
      }
      REF *r = &pic.refs[pic.nrefs++];
      r->surface = e->Index7Bits;
      r->is_long = e->AssociatedFlag;
      r->frame_num = pp->FrameNumList[i];
      r->long_idx = pp->FrameNumList[i];
      r->top_poc = pp->FieldOrderCntList[i][0];
      r->bottom_poc = pp->FieldOrderCntList[i][1];
      r->top_ref = (used & 1u) != 0u;
      r->bottom_ref = (used & 2u) != 0u;
   }
   pic.curPoc = pp->CurrFieldOrderCnt[0] < pp->CurrFieldOrderCnt[1] ? pp->CurrFieldOrderCnt[0]
                                                                     : pp->CurrFieldOrderCnt[1];
   ScalingLists(qm, &pic.ps, &pic);

   rc = SurfaceInfo(dec, target, surface_count, &pic.target);
   if (rc) {
      Log(dec, "target surface %s (slice %u of %u, texture %ux%u, decoder %ux%u)\n",
          rc == SUNXI_DXVA_UNSUPPORTED ? "smaller than the decoder or not an NV12 stack" : "unusable",
          target->slice, surface_count, target->resource->width0, target->resource->height0, dec->width,
          dec->height);
      return rc;
   }
   rc = AssignSlots(dec, pic.refs, pic.nrefs, cur, pic.refSlot, &pic.curSlot);
   if (rc)
      return rc;

   /* In place when every texture allows it, else (for good) through own buffers. */
   pic.direct = !dec->copy_mode && DirectOk(dec, &pic.target);
   for (int k = 0; pic.direct && k < pic.nrefs; ++k)
      pic.direct = SurfaceInfo(dec, &surfaces[pic.refs[k].surface], surface_count, &pic.refSurf[k]) ==
                      SUNXI_DXVA_OK &&
                   DirectOk(dec, &pic.refSurf[k]) && pic.refSurf[k].stride == pic.target.stride;
   if (!pic.direct) {
      rc = PrepareCopyMode(dec, &pic, surfaces, surface_count);
      if (rc)
         return rc;
   }

   int status = SUNXI_DXVA_OK;
   unsigned submitted = 0;
   for (unsigned k = 0; k < slice_count; ++k) {
      rc = DecodeSlice(dec, &pic, &slices[k], bitstream, bitstream_bytes, submitted == 0u);
      if (rc == SUNXI_DXVA_NO_DEVICE || rc == SUNXI_DXVA_NO_MEMORY)
         return rc;
      if (rc == SLICE_DIRECT_REFUSED || rc == SLICE_SCATTER_REFUSED) {
         /* Nothing of this slice was written; the picture again from its first slice. Each happens once. */
         rc = rc == SLICE_SCATTER_REFUSED ? MigrateToContiguous(dec) : PrepareCopyMode(dec, &pic, surfaces, surface_count);
         if (rc)
            return rc;
         status = SUNXI_DXVA_OK;
         submitted = 0;
         k = (unsigned)-1;
         continue;
      }
      if (rc == SLICE_SKIPPED)
         continue;
      if (rc != SUNXI_DXVA_OK) {
         if (status == SUNXI_DXVA_OK)
            status = rc;
         continue;
      }
      submitted++;
   }

   SLOT *slot = &dec->slots[pic.curSlot];
   dec->clock++;
   slot->last_use = dec->clock;
   for (int k = 0; k < pic.nrefs; ++k)
      dec->slots[pic.refSlot[k]].last_use = dec->clock;
   if (submitted == 0u)
      return status != SUNXI_DXVA_OK ? status : SUNXI_DXVA_ERR;
   if (!pic.direct) {
      slot->own_valid = true;
      rc = ExportPicture(dec, slot, &pic.target);
      if (rc)
         return rc;
   }
   return status;
}

/* ---- decoder ------------------------------------------------------------------------------ */

int sunxi_dxva_h264_create(unsigned width, unsigned height, sunxi_dxva_h264 **out)
{
   if (!out)
      return SUNXI_DXVA_ERR;
   *out = NULL;
   if (width == 0u || height == 0u || width > 4096u || height > 4096u || (width & 1u) || (height & 1u))
      return SUNXI_DXVA_UNSUPPORTED;

   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   if (st != 0u || !q.ve_bound || !(q.ve_codecs & 1u)) {
      Log(NULL, "no video engine: NTSTATUS 0x%08x, abi %u, bound %u, codecs 0x%x\n", (unsigned)st, q.abi, q.ve_bound,
          q.ve_codecs);
      return SUNXI_DXVA_NO_DEVICE;
   }
   if ((q.ve_max_width && width > q.ve_max_width) || (q.ve_max_height && height > q.ve_max_height))
      return SUNXI_DXVA_UNSUPPORTED;

   DEC *dec = (DEC *)calloc(1, sizeof(*dec));
   if (!dec)
      return SUNXI_DXVA_NO_MEMORY;
   dec->req = (uint8_t *)calloc(1, sizeof(SUNXI_GPU_ESC_ACCEL_VE_H264) + sizeof(SUNXI_VE_SLICE_DESC));
   if (!dec->req) {
      free(dec);
      return SUNXI_DXVA_NO_MEMORY;
   }
   dec->width = width;
   dec->height = height;
   for (unsigned i = 0; i < MAX_SLOTS; ++i)
      dec->slots[i].surface = -1;
   /* A kernel driver before the flag leaves the field (reserved then) 0: contiguous BOs only. */
   dec->iommu = (q.ve_flags & SUNXI_GPU_ACCEL_VE_FLAG_IOMMU) != 0u;
   dec->contiguous = !dec->iommu;
   Log(dec, "decoder %ux%u (video engine 0x%08x, up to %ux%u, %s)\n", width, height, q.ve_ip_version,
       q.ve_max_width, q.ve_max_height, dec->iommu ? "any BO through the IOMMU" : "contiguous BOs only");
   *out = dec;
   return SUNXI_DXVA_OK;
}

void sunxi_dxva_h264_destroy(sunxi_dxva_h264 *dec)
{
   if (!dec)
      return;
   FreeStream(dec);
   free(dec->req);
   free(dec);
}
