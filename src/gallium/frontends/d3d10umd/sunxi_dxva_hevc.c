/*
 * sunxi_dxva_hevc.c: HEVC Main DXVA decoding (short slice format) on the
 * H.265 block of the Allwinner A733 video engine, through sunxi_gpu's
 * SunxiGpuEscAccelVeHevc escape. Contract: sunxi_dxva_hevc.h.
 *
 * The application parses the parameter sets, derives the picture order
 * counts and the reference picture set, manages the DPB and hands over one
 * picture at a time: DXVA_PicParams_HEVC (every SPS/PPS field the slices
 * need, the DPB as RefPicList with PicOrderCntValList, and the current RPS
 * as RefPicSetStCurrBefore / StCurrAfter / LtCurr), optionally
 * DXVA_Qmatrix_HEVC, and the slice segments as NAL units. Here each slice
 * segment header is parsed (H.265 7.3.6.1) with the picture parameters
 * standing in for the parameter sets (the short-term RPS in the header is
 * skipped by its bit count, wNumBitsForShortTermRPSInSlice), the reference
 * picture lists are built from the RPS (8.3.4), and the slice segment goes
 * to the engine as a SUNXI_VE_HEVC_SLICE_DESC
 * (drivers/sunxi_cedar_ve/ve_hw.h), every address an offset
 * into a sunxi_gpu BO.
 *
 * Engine slots. The engine is told the DPB for every slice: DPB entry i
 * (RefPicList[i], i < 15) goes into engine slot i, the current picture into
 * slot 16; nothing persists in the engine. What persists is each
 * picture's co-located motion data, written when the picture is decoded
 * and read when it is the collocated picture of a later one: a decoder
 * slot (17 of them) owns a motion data BO and belongs to a DXVA picture
 * index from the decode of that surface until it is needed for another.
 *
 * Memory, direct and copy mode: as sunxi_dxva_h264.c (IOMMU flag ->
 * scattered BELOW_4G BOs, else contiguous ones; textures decoded in place
 * when the layout allows, else decoder-owned pictures copied by the CPU;
 * refused IOMMU BOs move into contiguous ones). The engine wants every
 * plane address on a 256-byte boundary and one pitch (a multiple of 16)
 * for all frames; luma rows up to PicHeight rounded to 16.
 *
 * Supported: Main profile (8-bit 4:2:0, CTB 16..64), I/P/B, several slices
 * and dependent slice segments, weighted prediction, scaling lists
 * (explicit or default), PCM, transform skip, transquant bypass, sign data
 * hiding, AMP, SAO, TMVP with long-term references, wavefronts (entropy
 * coding sync) or tiles with their entry points. SUNXI_DXVA_UNSUPPORTED:
 * Main10 and other bit depths / chroma formats, tiles together with
 * wavefronts, more than 1024 entry points in a slice, pictures larger than
 * 8192 x 4352.
 *
 * Copied, with the H.264 parts replaced, from sunxi_dxva_h264.c (MIT, same
 * tree): the BO helpers, the bit reader, Unescape, the slot assignment,
 * direct / copy mode and the move to contiguous memory.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64ec__)
#include <arm_neon.h>
#endif

#include "sunxi_dxva_hevc.h"

#include "ve_hw.h"
#include "imagination/vulkan/winsys/wddm/gpu/sunxi_gpu_uapi.h"
#include "util/sunxi_trace.h"
#include "pipe/p_state.h"

/* ---- what the native Gallium driver provides (as in sunxi_dxva_h264.c) ---- */
extern bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle, uint64_t *size,
                                        unsigned *stride);
extern int32_t pvr_native_os_escape(uint32_t op, void *data, uint32_t size);
extern void *pvr_native_os_bo_map(uint32_t handle);
extern void pvr_native_os_sync_map(void *addr);
extern int pvr_native_os_munmap(void *addr, size_t length);

/* ---- limits and constants ------------------------------------------------------- */

#define MAX_SLOTS SUNXI_VE_HEVC_MAX_FRAMES      /* 17: 15 DPB entries + the current picture, and one spare */
#define MAX_DPB 15u                             /* DXVA_PicParams_HEVC.RefPicList */
#define MAX_DXVA_INDEX 128u
#define PAGE_BYTES 4096u
#define ALIGN_ENGINE SUNXI_VE_HEVC_ADDR_ALIGN   /* 256 */
#define BITSTREAM_MIN_BYTES (1u << 20)
#define BITSTREAM_MAX_NAL (32u << 20)
#define SLICE_HEADER_BYTES 16384u               /* escaped bytes looked at for a slice segment header */
#define MAX_ENTRY SUNXI_VE_HEVC_MAX_ENTRY_POINTS
#define ENTRY_TABLE_BYTES (MAX_ENTRY * SUNXI_VE_HEVC_ENTRY_TILE_BYTES)
#define LOG_LIMIT 32u
/*
 * Direct mode on any texture stride that is a multiple of 16 (the engine
 * is given it in PRIMARY_STRIDE), not only align16(width) as the H.264 back
 * end requires: native linear strides are 64-byte aligned, so 720- or
 * 854-pixel streams decode in place too. If the board shows that the
 * H.265 block wants rows of exactly align16(width), set this to 0
 * (docs/dxva-d3d12-plan.md §10).
 */
#define DIRECT_ANY_PITCH 1

#define NT_DEVICE_REMOVED 0xC00002B6u
#define NT_ADAPTER_RESET 0xC01E0003u
#define NT_DEVICE_NOT_READY 0xC00000A3u
#define NT_NOT_SUPPORTED 0xC00000BBu
#define NT_REVISION_MISMATCH 0xC0000059u
#define NT_NOT_FOUND 0xC0000225u

#define SLICE_SKIPPED 1
#define SLICE_DIRECT_REFUSED 2
#define SLICE_SCATTER_REFUSED 3

/* NAL unit types (Table 7-1). */
enum { NAL_BLA_W_LP = 16, NAL_IDR_W_RADL = 19, NAL_IDR_N_LP = 20, NAL_CRA = 21, NAL_RSV_IRAP_23 = 23 };
enum { SliceB = 0, SliceP = 1, SliceI = 2 };

/* ---- sunxi_gpu BOs (sunxi_dxva_h264.c) ------------------------------------------- */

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
   VBO mv;                      /* co-located motion data */
   VBO pic;                     /* copy mode: the picture, rows of dec->pitch bytes */
} SLOT;

struct sunxi_dxva_hevc {
   unsigned width, height;      /* SampleWidth / SampleHeight */

   bool configured;
   unsigned pic_w, pic_h, ctb_log2;
   uint32_t pitch;              /* own pictures: align64(pic_w) (see Configure) */
   uint32_t row_bytes;          /* align16(pic_w): what a texture row must hold, what a copy moves */
   uint32_t luma_rows;          /* align16(pic_h) */
   uint32_t luma_bytes, frame_bytes;
   /*
    * Main 10 (the decoder's profile): own pictures always, 8-bit NV12 then
    * the 2-bit plane at twobit_off (TwoBitStride bytes a row); ExportP010
    * converts it into the P010 target (the secondary P010 output stalls the
    * engine on the A733: docs/dxva-d3d12-plan.md §22).
    */
   bool main10;
   uint32_t twobit_off, twobit_stride;
   /* Board debug (DbgProbe): 0 not probed, 1 dump directory present, 2 absent; sec: secondary output on. */
   int dbg;
   bool dbg_sec;
   unsigned dbg_n;
   unsigned exports;            /* Main 10 pictures exported (the timing log) */
   double engine_ms, last_export_ms; /* the timing log: slice escapes since the last export, its time */
   double decode_entry_ms, last_decode_ms, last_exit_ms, last_gap_ms; /* the timing log: decode() calls */
   SUNXI_VE_HEVC_BUFFER_SIZES sizes;

   VBO work;                    /* neighbour (+ slack), entry point table */
   uint32_t neighbor_off, entry_off;
   VBO bitstream;

   SLOT slots[MAX_SLOTS];
   uint64_t clock;
   bool copy_mode;
   bool iommu;
   bool contiguous;

   uint8_t *req;                /* SUNXI_GPU_ESC_ACCEL_VE_HEVC + SUNXI_VE_HEVC_SLICE_DESC */
   uint8_t rbsp[SLICE_HEADER_BYTES];
   unsigned logged;
};

typedef struct sunxi_dxva_hevc DEC;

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
   int n = snprintf(msg, sizeof(msg), "sunxi_dxva_hevc: ");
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

static uint32_t AlignU(uint32_t v, uint32_t a)
{
   return (v + a - 1u) & ~(a - 1u);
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

static void Fence(void)
{
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

/* ---- bits (sunxi_dxva_h264.c) ------------------------------------------------------ */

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

static void Skip(BR *b, size_t n)
{
   if (n > b->nbits - b->pos || b->pos > b->nbits) {
      b->err = 1;
      b->pos = b->nbits;
      return;
   }
   b->pos += n;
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

static int32_t SeRange(BR *b, int32_t lo, int32_t hi)
{
   const int32_t v = Se(b);
   if (v < lo || v > hi) {
      b->err = 1;
      return 0;
   }
   return v;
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

/* Ceil(Log2(v)), v >= 1. */
static unsigned CeilLog2(unsigned v)
{
   unsigned n = 0;
   while (n < 31u && (1u << n) < v)
      n++;
   return n;
}

/* ---- scaling lists ----------------------------------------------------------------- */

/* Up-right diagonal scan (6.5.3): coded position -> raster position of an n x n block. */
static void DiagScan(unsigned n, uint8_t *raster)
{
   unsigned i = 0;
   int x = 0, y = 0;
   while (i < n * n) {
      while (y >= 0) {
         if (x < (int)n && y < (int)n)
            raster[i++] = (uint8_t)(y * (int)n + x);
         y--;
         x++;
      }
      y = x;
      x = 0;
   }
}

/* Table 7-6: default ScalingList[1..3][0..2] (intra) and [3..5] (inter), coded order. */
static const uint8_t kDefaultIntra[64] = {
   16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18, 17, 18, 21, 19, 20,
   21, 20, 19, 21, 24, 22, 22, 24, 24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31,
   29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115 };
static const uint8_t kDefaultInter[64] = {
   16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 20, 20, 20,
   20, 20, 20, 20, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28,
   28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91 };

/* The engine's lists (raster order) from DXVA's (coded order), or the defaults without them. */
static void ScalingLists(const DXVA_Qmatrix_HEVC *qm, SUNXI_VE_HEVC_PARAMS *v)
{
   uint8_t scan4[16], scan8[64];
   DiagScan(4u, scan4);
   DiagScan(8u, scan8);
   for (unsigned m = 0; m < 6; ++m) {
      for (unsigned i = 0; i < 16; ++i)
         v->Scaling4x4[m][scan4[i]] = qm ? qm->ucScalingLists0[m][i] : 16u;
      const uint8_t *def = m < 3 ? kDefaultIntra : kDefaultInter;
      for (unsigned i = 0; i < 64; ++i) {
         v->Scaling8x8[m][scan8[i]] = qm ? qm->ucScalingLists1[m][i] : def[i];
         v->Scaling16x16[m][scan8[i]] = qm ? qm->ucScalingLists2[m][i] : def[i];
      }
      v->ScalingDc16x16[m] = qm ? qm->ucScalingListDCCoefSizeID2[m] : 16u;
   }
   for (unsigned m = 0; m < 2; ++m) {
      const uint8_t *def = m == 0 ? kDefaultIntra : kDefaultInter;
      for (unsigned i = 0; i < 64; ++i)
         v->Scaling32x32[m][scan8[i]] = qm ? qm->ucScalingLists3[m][i] : def[i];
      v->ScalingDc32x32[m] = qm ? qm->ucScalingListDCCoefSizeID3[m] : 16u;
   }
}

/* ---- the parameter sets, from the picture parameters --------------------------------- */

typedef struct {
   unsigned width, height, min_cb_log2, ctb_log2;
   unsigned width_ctbs, height_ctbs, size_ctbs, addr_bits;
   unsigned log2_max_poc_lsb;
   unsigned num_st_rps, num_lt_sps;
   unsigned cols, rows;                 /* tiles */
   unsigned col_x[21], row_y[23];       /* CTB where tile column / row i starts; [cols] / [rows] = the end */
   int num_pic_total_curr;
   unsigned bit_depth_minus8;           /* 0 (Main) or 2 (Main 10), luma and chroma alike */
} PS;

/* SUNXI_DXVA_OK, UNSUPPORTED (a tool the engine or this decoder does not do), ERR (out of range). */
static int MakePs(const DXVA_PicParams_HEVC *pp, PS *ps)
{
   memset(ps, 0, sizeof(*ps));
   if (pp->chroma_format_idc != 1 || pp->separate_colour_plane_flag ||
       pp->bit_depth_luma_minus8 != pp->bit_depth_chroma_minus8 ||
       (pp->bit_depth_luma_minus8 != 0 && pp->bit_depth_luma_minus8 != 2))
      return SUNXI_DXVA_UNSUPPORTED;
   ps->bit_depth_minus8 = pp->bit_depth_luma_minus8;
   if (pp->log2_min_luma_coding_block_size_minus3 > 3 || pp->log2_diff_max_min_luma_coding_block_size > 3)
      return SUNXI_DXVA_ERR;
   ps->min_cb_log2 = pp->log2_min_luma_coding_block_size_minus3 + 3u;
   ps->ctb_log2 = ps->min_cb_log2 + pp->log2_diff_max_min_luma_coding_block_size;
   if (ps->ctb_log2 < 4u || ps->ctb_log2 > 6u)
      return SUNXI_DXVA_UNSUPPORTED;
   ps->width = (unsigned)pp->PicWidthInMinCbsY << ps->min_cb_log2;
   ps->height = (unsigned)pp->PicHeightInMinCbsY << ps->min_cb_log2;
   if (ps->width < 8u || ps->height < 8u)
      return SUNXI_DXVA_ERR;
   if (ps->width > SUNXI_VE_HEVC_MAX_WIDTH || ps->height > SUNXI_VE_HEVC_MAX_HEIGHT)
      return SUNXI_DXVA_UNSUPPORTED;
   const unsigned ctb = 1u << ps->ctb_log2;
   ps->width_ctbs = (ps->width + ctb - 1u) / ctb;
   ps->height_ctbs = (ps->height + ctb - 1u) / ctb;
   ps->size_ctbs = ps->width_ctbs * ps->height_ctbs;
   ps->addr_bits = CeilLog2(ps->size_ctbs);
   ps->log2_max_poc_lsb = pp->log2_max_pic_order_cnt_lsb_minus4 + 4u;
   if (ps->log2_max_poc_lsb > 16u)
      return SUNXI_DXVA_ERR;
   ps->num_st_rps = pp->num_short_term_ref_pic_sets;
   ps->num_lt_sps = pp->num_long_term_ref_pics_sps;
   if (ps->num_st_rps > 64u || ps->num_lt_sps > 32u)
      return SUNXI_DXVA_ERR;
   if (pp->tiles_enabled_flag && pp->entropy_coding_sync_enabled_flag)
      return SUNXI_DXVA_UNSUPPORTED;    /* one entry point layout at a time (ve_hw.h) */

   /* Tiles (6.5.1): column and row boundaries in CTBs. */
   ps->cols = pp->tiles_enabled_flag ? pp->num_tile_columns_minus1 + 1u : 1u;
   ps->rows = pp->tiles_enabled_flag ? pp->num_tile_rows_minus1 + 1u : 1u;
   if (ps->cols > 20u || ps->rows > 22u || ps->cols > ps->width_ctbs || ps->rows > ps->height_ctbs)
      return SUNXI_DXVA_ERR;
   for (unsigned i = 0; i <= ps->cols; ++i) {
      if (pp->uniform_spacing_flag || !pp->tiles_enabled_flag || i == 0 || i == ps->cols) {
         ps->col_x[i] = (i * ps->width_ctbs) / ps->cols;
      } else {
         ps->col_x[i] = ps->col_x[i - 1] + pp->column_width_minus1[i - 1] + 1u;
         if (ps->col_x[i] >= ps->width_ctbs)
            return SUNXI_DXVA_ERR;
      }
   }
   for (unsigned i = 0; i <= ps->rows; ++i) {
      if (pp->uniform_spacing_flag || !pp->tiles_enabled_flag || i == 0 || i == ps->rows) {
         ps->row_y[i] = (i * ps->height_ctbs) / ps->rows;
      } else {
         ps->row_y[i] = ps->row_y[i - 1] + pp->row_height_minus1[i - 1] + 1u;
         if (ps->row_y[i] >= ps->height_ctbs)
            return SUNXI_DXVA_ERR;
      }
   }
   for (unsigned i = 0; i < 8u; ++i) {
      ps->num_pic_total_curr += pp->RefPicSetStCurrBefore[i] != 0xFF;
      ps->num_pic_total_curr += pp->RefPicSetStCurrAfter[i] != 0xFF;
      ps->num_pic_total_curr += pp->RefPicSetLtCurr[i] != 0xFF;
   }
   if (pp->init_qp_minus26 < -26 || pp->init_qp_minus26 > 25 || pp->pps_cb_qp_offset < -12 ||
       pp->pps_cb_qp_offset > 12 || pp->pps_cr_qp_offset < -12 || pp->pps_cr_qp_offset > 12 ||
       pp->diff_cu_qp_delta_depth > pp->log2_diff_max_min_luma_coding_block_size ||
       pp->pps_beta_offset_div2 < -6 || pp->pps_beta_offset_div2 > 6 || pp->pps_tc_offset_div2 < -6 ||
       pp->pps_tc_offset_div2 > 6 || pp->log2_parallel_merge_level_minus2 + 2u > ps->ctb_log2 ||
       pp->num_ref_idx_l0_default_active_minus1 > 14 || pp->num_ref_idx_l1_default_active_minus1 > 14)
      return SUNXI_DXVA_ERR;
   return SUNXI_DXVA_OK;
}

/* ---- slice segment header (7.3.6.1) ------------------------------------------------- */

typedef struct {
   int first, dependent;
   unsigned address;
   int slice_type;
   int has_poc_lsb;
   unsigned poc_lsb;
   int temporal_mvp, sao_luma, sao_chroma;
   int num_ref[2];
   int rplm[2];
   uint8_t list_entry[2][16];
   int mvd_l1_zero, cabac_init, collocated_from_l0, collocated_ref_idx;
   int luma_denom, chroma_denom;
   SUNXI_VE_HEVC_WEIGHT lw[2][16];
   SUNXI_VE_HEVC_WEIGHT cw[2][16][2];
   int five_minus_max_merge;
   int qp_delta, cb_qp_offset, cr_qp_offset;
   int deblock_disabled, beta, tc;
   int lf_across_slices;
   unsigned num_entry;
   uint32_t entry[MAX_ENTRY];           /* entry_point_offset_minus1 + 1: bytes of escaped data */
   uint32_t header_bits;                /* from the NAL header to slice_segment_data() */
} SH;

/* pred_weight_table() of one list (7.3.6.3), as the engine takes it. */
static void PredWeights(BR *b, SH *s, int l)
{
   const int n = s->num_ref[l];
   uint8_t lumaFlag[16] = { 0 }, chromaFlag[16] = { 0 };
   for (int i = 0; i < n; ++i)
      lumaFlag[i] = (uint8_t)Bits(b, 1);
   for (int i = 0; i < n; ++i)
      chromaFlag[i] = (uint8_t)Bits(b, 1);      /* ChromaArrayType is 1 */
   for (int i = 0; i < n && !b->err; ++i) {
      if (lumaFlag[i]) {
         s->lw[l][i].DeltaWeight = (int8_t)SeRange(b, -128, 127);
         s->lw[l][i].Offset = (int8_t)SeRange(b, -128, 127);
      }
      if (chromaFlag[i]) {
         for (int j = 0; j < 2; ++j) {
            const int dw = SeRange(b, -128, 127);
            const int doff = SeRange(b, -512, 511);
            /* 7-56 with WpOffsetHalfRangeC 128 (8-bit, no high precision offsets) */
            const int w = (1 << s->chroma_denom) + dw;
            int off = 128 - ((128 * w) >> s->chroma_denom) + doff;
            off = off < -128 ? -128 : (off > 127 ? 127 : off);
            s->cw[l][i][j].DeltaWeight = (int8_t)dw;
            s->cw[l][i][j].Offset = (int8_t)off;
         }
      }
   }
}

/*
 * 0 = parsed; -1 = broken. indep: the last independent slice segment of
 * the picture, whose values a dependent one takes over (NULL if none).
 */
static int ParseSliceHeader(const PS *ps, const DXVA_PicParams_HEVC *pp, const uint8_t *rbsp, size_t n, int nalType,
                            const SH *indep, SH *s)
{
   BR b = { rbsp, n * 8, 16, 0 };
   memset(s, 0, sizeof(*s));
   s->first = (int)Bits(&b, 1);
   if (nalType >= NAL_BLA_W_LP && nalType <= NAL_RSV_IRAP_23)
      (void)Bits(&b, 1);                /* no_output_of_prior_pics_flag */
   (void)UeMax(&b, 63);                 /* slice_pic_parameter_set_id: the picture parameters are that PPS */
   if (!s->first) {
      if (pp->dependent_slice_segments_enabled_flag)
         s->dependent = (int)Bits(&b, 1);
      s->address = Bits(&b, ps->addr_bits);
   }
   if (b.err)
      return -1;

   if (s->dependent) {
      if (!indep)
         return -1;
      const unsigned address = s->address;
      *s = *indep;
      s->first = 0;
      s->dependent = 1;
      s->address = address;
      s->num_entry = 0;
   } else {
      Skip(&b, pp->num_extra_slice_header_bits);
      const uint32_t st = UeMax(&b, 2);
      s->slice_type = (int)st;
      if (pp->output_flag_present_flag)
         (void)Bits(&b, 1);             /* pic_output_flag */
      if (nalType != NAL_IDR_W_RADL && nalType != NAL_IDR_N_LP) {
         s->has_poc_lsb = 1;
         s->poc_lsb = Bits(&b, ps->log2_max_poc_lsb);
         if (!Bits(&b, 1)) {
            Skip(&b, pp->wNumBitsForShortTermRPSInSlice);   /* st_ref_pic_set(num_short_term_ref_pic_sets) */
         } else if (ps->num_st_rps > 1u) {
            (void)Bits(&b, CeilLog2(ps->num_st_rps));       /* short_term_ref_pic_set_idx */
         }
         if (pp->long_term_ref_pics_present_flag) {
            uint32_t numSps = 0;
            if (ps->num_lt_sps > 0u)
               numSps = UeMax(&b, ps->num_lt_sps);
            const uint32_t numPics = UeMax(&b, 32);
            for (uint32_t i = 0; i < numSps + numPics && !b.err; ++i) {
               if (i < numSps) {
                  if (ps->num_lt_sps > 1u)
                     (void)Bits(&b, CeilLog2(ps->num_lt_sps));   /* lt_idx_sps */
               } else {
                  (void)Bits(&b, ps->log2_max_poc_lsb);           /* poc_lsb_lt */
                  (void)Bits(&b, 1);                              /* used_by_curr_pic_lt_flag */
               }
               if (Bits(&b, 1))                                   /* delta_poc_msb_present_flag */
                  (void)Ue(&b);                                   /* delta_poc_msb_cycle_lt */
            }
         }
         if (pp->sps_temporal_mvp_enabled_flag)
            s->temporal_mvp = (int)Bits(&b, 1);
      }
      if (pp->sample_adaptive_offset_enabled_flag) {
         s->sao_luma = (int)Bits(&b, 1);
         s->sao_chroma = (int)Bits(&b, 1);
      }
      s->collocated_from_l0 = 1;
      if (s->slice_type != SliceI) {
         s->num_ref[0] = pp->num_ref_idx_l0_default_active_minus1 + 1;
         s->num_ref[1] = s->slice_type == SliceB ? pp->num_ref_idx_l1_default_active_minus1 + 1 : 0;
         if (Bits(&b, 1)) {             /* num_ref_idx_active_override_flag */
            s->num_ref[0] = (int)UeMax(&b, 14) + 1;
            if (s->slice_type == SliceB)
               s->num_ref[1] = (int)UeMax(&b, 14) + 1;
         }
         if (pp->lists_modification_present_flag && ps->num_pic_total_curr > 1) {
            const unsigned bits = CeilLog2((unsigned)ps->num_pic_total_curr);
            for (int l = 0; l < (s->slice_type == SliceB ? 2 : 1); ++l) {
               s->rplm[l] = (int)Bits(&b, 1);
               for (int i = 0; s->rplm[l] && i < s->num_ref[l]; ++i)
                  s->list_entry[l][i] = (uint8_t)Bits(&b, bits);
            }
         }
         if (s->slice_type == SliceB)
            s->mvd_l1_zero = (int)Bits(&b, 1);
         if (pp->cabac_init_present_flag)
            s->cabac_init = (int)Bits(&b, 1);
         if (s->temporal_mvp) {
            if (s->slice_type == SliceB)
               s->collocated_from_l0 = (int)Bits(&b, 1);
            if ((s->collocated_from_l0 && s->num_ref[0] > 1) || (!s->collocated_from_l0 && s->num_ref[1] > 1))
               s->collocated_ref_idx = (int)UeMax(&b, 14);
         }
         if ((pp->weighted_pred_flag && s->slice_type == SliceP) ||
             (pp->weighted_bipred_flag && s->slice_type == SliceB)) {
            s->luma_denom = (int)UeMax(&b, 7);
            s->chroma_denom = s->luma_denom + SeRange(&b, -7, 7);
            if (s->chroma_denom < 0 || s->chroma_denom > 7)
               return -1;
            PredWeights(&b, s, 0);
            if (s->slice_type == SliceB)
               PredWeights(&b, s, 1);
         }
         s->five_minus_max_merge = (int)UeMax(&b, 4);
      }
      s->qp_delta = Se(&b);
      if (pp->pps_slice_chroma_qp_offsets_present_flag) {
         s->cb_qp_offset = SeRange(&b, -12, 12);
         s->cr_qp_offset = SeRange(&b, -12, 12);
      }
      int override = 0;
      if (pp->deblocking_filter_override_enabled_flag)
         override = (int)Bits(&b, 1);
      if (override) {
         s->deblock_disabled = (int)Bits(&b, 1);
         if (!s->deblock_disabled) {
            s->beta = SeRange(&b, -6, 6);
            s->tc = SeRange(&b, -6, 6);
         }
      } else {
         s->deblock_disabled = pp->pps_deblocking_filter_disabled_flag;
         s->beta = pp->pps_beta_offset_div2;
         s->tc = pp->pps_tc_offset_div2;
      }
      if (pp->pps_loop_filter_across_slices_enabled_flag &&
          (s->sao_luma || s->sao_chroma || !s->deblock_disabled))
         s->lf_across_slices = (int)Bits(&b, 1);
      else
         s->lf_across_slices = pp->pps_loop_filter_across_slices_enabled_flag;
   }

   if (pp->tiles_enabled_flag || pp->entropy_coding_sync_enabled_flag) {
      s->num_entry = Ue(&b);
      if (b.err || s->num_entry > MAX_ENTRY)
         return b.err ? -1 : 1;
      if (s->num_entry) {
         const uint32_t len = UeMax(&b, 31) + 1u;
         for (unsigned i = 0; i < s->num_entry; ++i)
            s->entry[i] = Bits(&b, len) + 1u;
      }
   }
   if (pp->slice_segment_header_extension_present_flag) {
      const uint32_t ext = UeMax(&b, 256);
      Skip(&b, (size_t)ext * 8u);
   }
   /* byte_alignment(): a one, then zeros up to the byte boundary (the engine is put back before it: ve_hw_hevc.c) */
   if (Bits(&b, 1) != 1u)
      return -1;
   while (!b.err && (b.pos & 7u))
      if (Bits(&b, 1) != 0u)
         return -1;
   s->header_bits = (uint32_t)b.pos;
   return b.err ? -1 : 0;
}

/* Ranges the engine relies on (7.4.7.1). NULL if the slice is fine. */
static const char *CheckSlice(const SH *s, const PS *ps, const DXVA_PicParams_HEVC *pp)
{
   if (s->first && s->address != 0u)
      return "first slice segment not at CTB 0";
   if (s->address >= ps->size_ctbs)
      return "slice_segment_address beyond the picture";
   const int qp = 26 + pp->init_qp_minus26 + s->qp_delta;
   if (qp < 0 || qp > 51)
      return "slice QP out of range";
   if (pp->pps_cb_qp_offset + s->cb_qp_offset < -12 || pp->pps_cb_qp_offset + s->cb_qp_offset > 12 ||
       pp->pps_cr_qp_offset + s->cr_qp_offset < -12 || pp->pps_cr_qp_offset + s->cr_qp_offset > 12)
      return "chroma QP offsets out of range";
   if (s->slice_type != SliceI) {
      if (ps->num_pic_total_curr == 0)
         return "P/B slice without a current reference picture set";
      for (int l = 0; l < 2; ++l)
         for (int i = 0; s->rplm[l] && i < s->num_ref[l]; ++i)
            if (s->list_entry[l][i] >= ps->num_pic_total_curr)
               return "list_entry beyond NumPicTotalCurr";
      if (s->temporal_mvp &&
          s->collocated_ref_idx >= ((s->slice_type == SliceB && !s->collocated_from_l0) ? s->num_ref[1] : s->num_ref[0]))
         return "collocated_ref_idx beyond its list";
   }
   return NULL;
}

/* RefPicList0/1 (8.3.4) as DPB indices (RefPicList[] of the picture parameters). 0 on success. */
static int BuildRefLists(const DXVA_PicParams_HEVC *pp, const PS *ps, const SH *s, uint8_t lists[2][16])
{
   uint8_t before[8], after[8], lt[8];
   int nB = 0, nA = 0, nL = 0;
   for (int i = 0; i < 8; ++i) {
      if (pp->RefPicSetStCurrBefore[i] != 0xFF)
         before[nB++] = pp->RefPicSetStCurrBefore[i];
      if (pp->RefPicSetStCurrAfter[i] != 0xFF)
         after[nA++] = pp->RefPicSetStCurrAfter[i];
      if (pp->RefPicSetLtCurr[i] != 0xFF)
         lt[nL++] = pp->RefPicSetLtCurr[i];
   }
   (void)ps;
   for (int l = 0; l < (s->slice_type == SliceB ? 2 : 1); ++l) {
      const int num = s->num_ref[l];
      const int total = num > ps->num_pic_total_curr ? num : ps->num_pic_total_curr;
      uint8_t temp[32];
      int r = 0;
      while (r < total) {
         const uint8_t *first = l == 0 ? before : after, *second = l == 0 ? after : before;
         const int nFirst = l == 0 ? nB : nA, nSecond = l == 0 ? nA : nB;
         for (int i = 0; i < nFirst && r < total; ++i)
            temp[r++] = first[i];
         for (int i = 0; i < nSecond && r < total; ++i)
            temp[r++] = second[i];
         for (int i = 0; i < nL && r < total; ++i)
            temp[r++] = lt[i];
         if (nB + nA + nL == 0)
            return -1;
      }
      for (int i = 0; i < num; ++i)
         lists[l][i] = s->rplm[l] ? temp[s->list_entry[l][i]] : temp[i];
   }
   return 0;
}

/* ---- surfaces ----------------------------------------------------------------------- */

typedef struct {
   uint32_t handle;
   unsigned stride;
   unsigned height;             /* luma rows of a slice of the texture */
   uint64_t base;
} SURF;

/* As sunxi_dxva_h264.c SurfaceInfo. */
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
 * Can the engine write the coded picture into this slice as it is? Rows
 * of the texture's stride (a multiple of 16, at least align16(width)), all
 * the luma rows it writes inside the slice, both planes on 256-byte
 * boundaries.
 */
static bool DirectOk(const DEC *dec, const SURF *s)
{
   if (!s->handle || (s->stride & 15u) || s->stride < dec->row_bytes || s->stride > 0xFFF0u)
      return false;
   if (!DIRECT_ANY_PITCH && s->stride != dec->pitch)
      return false;
   const uint64_t chroma = s->base + (uint64_t)s->stride * s->height;
   return dec->luma_rows <= s->height && (s->base % ALIGN_ENGINE) == 0u && (chroma % ALIGN_ENGINE) == 0u;
}

static void CopyExtent(const DEC *dec, const SURF *s, unsigned *rows, unsigned *cols)
{
   unsigned r = dec->luma_rows;
   if (r > s->height)
      r = s->height;
   *rows = r & ~1u;
   *cols = s->stride < dec->row_bytes ? s->stride : dec->row_bytes;
}

/*
 * Board debug for Main 10: with the directory C:\ProgramData\sunxi\hevcdbg
 * (SUNXI_HEVC_DBG on the host test) present, every own picture is written as
 * NNN.bin (frame_bytes: 8-bit NV12 at pitch, then the 2-bit plane at
 * twobit_off) and described in log.txt; a file "secondary" there makes the
 * engine write the P010 target through its secondary output (which stalls it
 * on the A733, §22) instead of ExportP010. Probed once per decoder.
 */
#if defined(_WIN32) && defined(MESA_DEBUG) && MESA_DEBUG
#define HEVC_DBG_DIR "C:\\ProgramData\\sunxi\\hevcdbg\\"
#endif

static FILE *DbgOpen(const char *name, const char *mode)
{
#if defined(_WIN32) && !defined(HEVC_DBG_DIR)
   (void)name;
   (void)mode;
   return NULL;
#else
   char path[260];
#ifdef HEVC_DBG_DIR
   const char *dir = HEVC_DBG_DIR;
#else
   const char *dir = getenv("SUNXI_HEVC_DBG");
   if (!dir)
      return NULL;
#endif
   int n = snprintf(path, sizeof(path), "%s%s", dir, name);
   if (n < 0 || (size_t)n >= sizeof(path))
      return NULL;
   return fopen(path, mode);
#endif
}

static void DbgProbe(DEC *dec)
{
   FILE *f = DbgOpen("log.txt", "a");
   dec->dbg = f ? 1 : 2;
   if (!f)
      return;
   FILE *n = DbgOpen("secondary", "rb");
   dec->dbg_sec = n != NULL;
   if (n)
      fclose(n);
   fprintf(f, "decoder %ux%u %s, P010 by %s\n", dec->width, dec->height, dec->main10 ? "Main 10" : "Main",
           dec->dbg_sec ? "the secondary output" : "ExportP010");
   fclose(f);
}

static void DbgDump(DEC *dec, SLOT *slot, int poc, int status)
{
   if (dec->dbg != 1)
      return;
   const unsigned n = dec->dbg_n++;
   BoSync(&slot->pic);
   FILE *f = DbgOpen("log.txt", "a");
   if (f) {
      fprintf(f, "%03u poc %d status %d pic %ux%u pitch %u luma_rows %u luma_bytes %u twobit_off %u twobit_stride %u "
                 "frame_bytes %u\n",
              n, poc, status, dec->pic_w, dec->pic_h, dec->pitch, dec->luma_rows, dec->luma_bytes, dec->twobit_off,
              dec->twobit_stride, dec->frame_bytes);
      fclose(f);
   }
   char name[16];
   snprintf(name, sizeof(name), "%03u.bin", n);
   f = DbgOpen(name, "wb");
   if (f) {
      fwrite(slot->pic.map, 1, dec->frame_bytes, f);
      fclose(f);
   }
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

/*
 * Main 10: an own 8+2-bit picture into the P010 slice. Sample = (8-bit << 2 |
 * 2-bit) << 6. The 2-bit plane holds four samples a byte, the first in bits
 * [1:0], a row of twobit_stride bytes; its chroma rows (U, V interleaved as in
 * the 8-bit plane) follow pic_h luma rows (not align16: 344x200 has them at
 * row 200). Board dumps 2026-12-14 (352x288 and 344x200, I and P pictures):
 * bit exact against ffmpeg's P010, docs/dxva-d3d12-plan.md §22.
 */
static void P010Row(uint16_t *o, const uint8_t *s8, const uint8_t *s2, unsigned cols)
{
   unsigned c = 0;
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64ec__)
   /*
    * 16 samples a step, stored 128 bits at a time (the P010 texture is
    * written through a write-combined mapping): every 2-bit byte goes to
    * four lanes, shifted right by 0, 2, 4, 6. Sample = 8-bit << 8 | 2-bit << 6.
    * About 10 ms for a 4K picture, 2.5 ms for 1080p (docs/dxva-d3d12-plan.md §22.3).
    */
   static const uint8_t kDup[16] = { 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3 };
   static const int8_t kShr[16] = { 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6 };
   const uint8x16_t dup = vld1q_u8(kDup), three = vdupq_n_u8(3);
   const int8x16_t shr = vld1q_s8(kShr);
   for (; c + 16u <= cols; c += 16u) {
      const uint8x16_t v8 = vld1q_u8(s8 + c);
      uint32_t t32;
      memcpy(&t32, s2 + (c >> 2), 4);
      uint8x16_t t = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(t32)), dup);
      t = vandq_u8(vshlq_u8(t, shr), three);
      const uint16x8_t lo = vorrq_u16(vshlq_n_u16(vmovl_u8(vget_low_u8(v8)), 8), vshlq_n_u16(vmovl_u8(vget_low_u8(t)), 6));
      const uint16x8_t hi = vorrq_u16(vshlq_n_u16(vmovl_high_u8(v8), 8), vshlq_n_u16(vmovl_high_u8(t), 6));
      vst1q_u16(o + c, lo);
      vst1q_u16(o + c + 8, hi);
   }
#endif
   for (; c < cols; ++c)
      o[c] = (uint16_t)((((unsigned)s8[c] << 2) | ((s2[c >> 2] >> ((c & 3u) * 2u)) & 3u)) << 6);
}

/* Milliseconds of a monotonic clock, for the Main 10 export timing (§22.3). */
static double NowMs(void)
{
   struct timespec ts;
   timespec_get(&ts, TIME_UTC);
   return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int ExportP010(DEC *dec, SLOT *slot, const SURF *t)
{
   const double t0 = NowMs();
   uint8_t *dst = (uint8_t *)pvr_native_os_bo_map(t->handle);
   if (!dst)
      return SUNXI_DXVA_ERR;
   const double t1 = NowMs();
   BoSync(&slot->pic);
   const double t2 = NowMs();
   unsigned rows = dec->luma_rows < t->height ? dec->luma_rows : t->height;
   rows &= ~1u;
   const unsigned cols = t->stride / 2u < dec->row_bytes ? t->stride / 2u : dec->row_bytes;
   const uint8_t *src = slot->pic.map, *two = src + dec->twobit_off;
   const uint8_t *twoC = two + (size_t)dec->pic_h * dec->twobit_stride;
   uint8_t *y = dst + t->base, *uv = dst + t->base + (uint64_t)t->stride * t->height;
   for (unsigned r = 0; r < rows; ++r)
      P010Row((uint16_t *)(y + (size_t)r * t->stride), src + (size_t)r * dec->pitch,
              two + (size_t)r * dec->twobit_stride, cols);
   for (unsigned r = 0; r < rows / 2u; ++r)
      P010Row((uint16_t *)(uv + (size_t)r * t->stride), src + dec->luma_bytes + (size_t)r * dec->pitch,
              twoC + (size_t)r * dec->twobit_stride, cols);
   const double t3 = NowMs();
   pvr_native_os_sync_map(dst);
   pvr_native_os_munmap(dst, 0);
   const double t4 = NowMs();
   /* Where a picture's export goes: pictures 1, 2, 4, 8, ... */
   if ((dec->exports & (dec->exports - 1u)) == 0u)
      Log(dec, "Main 10 export %u (%ux%u): slice escapes %.2f ms, since the last export %.2f ms (the last decode "
               "call %.2f ms, then %.2f ms outside, this call so far %.2f ms); map %.2f ms, source sync %.2f ms, "
               "convert %.2f ms, target sync %.2f ms\n",
          dec->exports, cols, rows, dec->engine_ms, dec->last_export_ms ? t0 - dec->last_export_ms : 0.0,
          dec->last_decode_ms, dec->last_gap_ms, t0 - dec->decode_entry_ms, t1 - t0, t2 - t1, t3 - t2, t4 - t3);
   dec->engine_ms = 0.0;
   dec->last_export_ms = t4;
   dec->exports++;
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

static int Configure(DEC *dec, const PS *ps)
{
   if (dec->configured && dec->pic_w == ps->width && dec->pic_h == ps->height && dec->ctb_log2 == ps->ctb_log2)
      return SUNXI_DXVA_OK;
   FreeStream(dec);
   dec->pic_w = ps->width;
   dec->pic_h = ps->height;
   dec->ctb_log2 = ps->ctb_log2;
   dec->row_bytes = AlignU(ps->width, 16u);
   /* Own pictures at a pitch that is a multiple of 64, like a native texture: the A733's H.264
    * path read references wrong at pitch 720 (sunxi_dxva_h264.c, Pitch); no pitch of 16 mod 32 here either. */
   dec->pitch = AlignU(dec->row_bytes, 64u);
   dec->luma_rows = AlignU(ps->height, 16u);
   dec->luma_bytes = dec->pitch * dec->luma_rows;      /* a multiple of 256 */
   dec->frame_bytes = dec->luma_bytes / 2u * 3u;
   dec->twobit_off = dec->twobit_stride = 0;
   if (dec->main10) {
      dec->twobit_stride = SUNXI_VE_HEVC_TWOBIT_STRIDE(dec->row_bytes);
      dec->twobit_off = AlignU(dec->frame_bytes, ALIGN_ENGINE);
      dec->frame_bytes = dec->twobit_off + dec->twobit_stride * dec->luma_rows / 2u * 3u;
   }
   SunxiVeHwHevcBufferSizes(ps->width, ps->height, ps->ctb_log2, &dec->sizes);

   dec->neighbor_off = 0;
   dec->entry_off = (uint32_t)PageUp((uint64_t)dec->sizes.NeighborBytes + ALIGN_ENGINE);
   const uint32_t workBytes = dec->entry_off + ENTRY_TABLE_BYTES;
   dec->contiguous = !dec->iommu;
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
   dec->copy_mode = false;
   Log(dec, "stream %ux%u, CTB %u, work %u bytes, motion data %u bytes a picture, %s buffers\n", ps->width,
       ps->height, 1u << ps->ctb_log2, workBytes, dec->sizes.MvColBytes,
       dec->contiguous ? "contiguous" : "IOMMU-mapped");
   return SUNXI_DXVA_OK;
}

static int EnsureMv(DEC *dec, SLOT *slot)
{
   if (slot->mv.handle)
      return SUNXI_DXVA_OK;
   const uint32_t st = BoCreate(&slot->mv, dec->sizes.MvColBytes, EngineFlags(dec));
   if (st)
      return NoMemory(dec, "motion data", dec->sizes.MvColBytes, st);
   memset(slot->mv.map, 0, (size_t)slot->mv.bytes);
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

/* One entry of the DPB (RefPicList of the picture parameters). */
typedef struct {
   unsigned dpb;                /* index into RefPicList */
   unsigned surface;            /* Index7Bits */
   int poc;
   int long_term;
} REF;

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

/* ---- one slice segment ------------------------------------------------------------------ */

typedef struct {
   const DXVA_PicParams_HEVC *pp;
   PS ps;
   REF refs[MAX_DPB];
   int nrefs;
   int dpbRef[MAX_DPB];         /* DPB index -> refs[] index; -1: no picture */
   int refSlot[MAX_DPB];
   int curSlot;
   bool direct;
   SURF target;
   SURF refSurf[MAX_DPB];
   bool useScaling;
   SUNXI_VE_HEVC_PARAMS scaling;        /* only the scaling lists are used */
   bool haveIndep;
   SH indep;                    /* the picture's last independent slice segment */
   SH cur;                      /* the slice segment being parsed (too large for the stack) */
} PIC;

static int EnsureBitstream(DEC *dec, size_t nalBytes)
{
   const uint64_t need = (uint64_t)AlignU((uint32_t)nalBytes + SUNXI_VE_HEVC_BITSTREAM_TAIL, ALIGN_ENGINE) + ALIGN_ENGINE;
   if (need <= dec->bitstream.bytes)
      return SUNXI_DXVA_OK;
   const uint64_t want = PageUp(need + (nalBytes >> 2));
   BoFree(&dec->bitstream);
   const uint32_t st = BoCreate(&dec->bitstream, want, EngineFlags(dec));
   if (st)
      return NoMemory(dec, "the bitstream", want, st);
   return SUNXI_DXVA_OK;
}

/* The tile that holds CTB (x, y), as its first / last column and row. */
static void TileOf(const PS *ps, unsigned x, unsigned y, unsigned *tc, unsigned *tr)
{
   unsigned c = 0, r = 0;
   while (c + 1u < ps->cols && ps->col_x[c + 1u] <= x)
      c++;
   while (r + 1u < ps->rows && ps->row_y[r + 1u] <= y)
      r++;
   *tc = c;
   *tr = r;
}

static int DecodeSlice(DEC *dec, PIC *pic, const DXVA_Slice_HEVC_Short *sl, const uint8_t *bitstream,
                       size_t bitstreamBytes)
{
   const DXVA_PicParams_HEVC *pp = pic->pp;
   const PS *ps = &pic->ps;

   /* ---- the NAL unit ---- */
   const size_t loc = sl->BSNALunitDataLocation, bytes = sl->SliceBytesInBuffer;
   if (sl->wBadSliceChopping != 0) {
      Log(dec, "slice split over buffers (wBadSliceChopping %u): not decoded\n", (unsigned)sl->wBadSliceChopping);
      return SUNXI_DXVA_ERR;
   }
   if (loc > bitstreamBytes || bytes > bitstreamBytes - loc || bytes < 3u)
      return SUNXI_DXVA_ERR;
   const uint8_t *p = bitstream + loc;
   size_t i = 0;
   while (i < bytes && p[i] == 0)
      i++;
   if (i >= 2u && i < bytes && p[i] == 1)
      i++;
   else if (i != 0)
      return SUNXI_DXVA_ERR;
   const uint8_t *nal = p + i;
   size_t len = bytes - i;
   for (size_t j = 2; j + 2u < len; ++j) {
      if (nal[j] == 0 && nal[j + 1] == 0 && nal[j + 2] <= 2) {
         len = j;
         break;
      }
   }
   while (len > 0 && nal[len - 1] == 0)
      len--;
   if (len < 3u || (nal[0] & 0x80))
      return SUNXI_DXVA_ERR;
   const int type = (nal[0] >> 1) & 0x3F;
   const int layer = ((nal[0] & 1) << 5) | (nal[1] >> 3);
   const int tidPlus1 = nal[1] & 7;
   if (layer != 0 || tidPlus1 == 0)
      return SUNXI_DXVA_ERR;
   if (!(type <= 9 || (type >= 16 && type <= 21)))
      return SUNXI_DXVA_ERR;            /* not a slice segment of a coded picture */
   if (len > BITSTREAM_MAX_NAL)
      return SUNXI_DXVA_UNSUPPORTED;

   /* ---- the slice segment header ---- */
   SH *s = &pic->cur;
   const size_t rn = Unescape(nal, len < SLICE_HEADER_BYTES ? len : SLICE_HEADER_BYTES, dec->rbsp);
   const int prc = ParseSliceHeader(ps, pp, dec->rbsp, rn, type, pic->haveIndep ? &pic->indep : NULL, s);
   if (prc < 0) {
      Log(dec, "broken slice segment header\n");
      return SUNXI_DXVA_ERR;
   }
   if (prc > 0) {
      Log(dec, "slice segment with more than %u entry points\n", MAX_ENTRY);
      return SUNXI_DXVA_UNSUPPORTED;
   }
   if (s->has_poc_lsb && s->poc_lsb != ((uint32_t)pp->CurrPicOrderCntVal & ((1u << ps->log2_max_poc_lsb) - 1u))) {
      Log(dec, "slice_pic_order_cnt_lsb %u, picture parameters POC %d\n", s->poc_lsb, pp->CurrPicOrderCntVal);
      return SUNXI_DXVA_ERR;
   }
   const char *bad = CheckSlice(s, ps, pp);
   if (bad) {
      Log(dec, "%s\n", bad);
      return SUNXI_DXVA_ERR;
   }
   if (!s->dependent) {
      pic->indep = *s;
      pic->haveIndep = true;
   }
   uint8_t lists[2][16];
   memset(lists, 0, sizeof(lists));
   if (s->slice_type != SliceI && BuildRefLists(pp, ps, s, lists) != 0) {
      Log(dec, "no reference picture for a P/B slice\n");
      return SUNXI_DXVA_ERR;
   }
   for (int l = 0; l < 2; ++l) {
      for (int k = 0; k < (l == 0 ? (s->slice_type != SliceI ? s->num_ref[0] : 0) : s->num_ref[1]); ++k) {
         if (lists[l][k] >= MAX_DPB || pic->dpbRef[lists[l][k]] < 0) {
            Log(dec, "list %d entry %d names DPB entry %u, which holds no picture\n", l, k, (unsigned)lists[l][k]);
            return SUNXI_DXVA_ERR;
         }
      }
   }

   /* ---- the request ---- */
   SUNXI_GPU_ESC_ACCEL_VE_HEVC *req = (SUNXI_GPU_ESC_ACCEL_VE_HEVC *)dec->req;
   SUNXI_VE_HEVC_SLICE_DESC *d = (SUNXI_VE_HEVC_SLICE_DESC *)(req + 1);
   memset(dec->req, 0, sizeof(*req) + sizeof(*d));
   req->desc_abi = SUNXI_VE_HEVC_SLICE_DESC_ABI;
   req->desc_bytes = (uint32_t)sizeof(*d);
   req->neighbor_bo = dec->work.handle;
   d->BitstreamPhys = 0;
   d->BitstreamBytes = (uint32_t)len;
   d->SliceDataBitOffset = s->header_bits;
   d->NeighborPhys = dec->neighbor_off;
   d->Pitch = pic->direct ? pic->target.stride : dec->pitch;
   if (dec->main10) {
      /* The 2-bit plane behind each own picture; the P010 slice by ExportP010, or (debug) the secondary output. */
      d->TwoBitOffset = dec->twobit_off;
      d->TwoBitStride = dec->twobit_stride;
      if (dec->dbg_sec) {
         req->secondary_bo = pic->target.handle;
         d->SecondaryLumaPhys = pic->target.base;
         d->SecondaryChromaPhys = pic->target.base + (uint64_t)pic->target.stride * pic->target.height;
         d->SecondaryPitch = pic->target.stride;
         d->SecondaryFormat = SUNXI_VE_HEVC_SECONDARY_P010;
      }
   }

   SUNXI_VE_HEVC_PARAMS *v = &d->Hevc;
   v->PicWidth = (uint16_t)ps->width;
   v->PicHeight = (uint16_t)ps->height;
   v->ChromaFormatIdc = 1;
   v->BitDepthLumaMinus8 = (uint8_t)ps->bit_depth_minus8;
   v->BitDepthChromaMinus8 = (uint8_t)ps->bit_depth_minus8;
   v->Log2MinCbSizeMinus3 = pp->log2_min_luma_coding_block_size_minus3;
   v->Log2DiffMaxMinCbSize = pp->log2_diff_max_min_luma_coding_block_size;
   v->Log2MinTbSizeMinus2 = pp->log2_min_transform_block_size_minus2;
   v->Log2DiffMaxMinTbSize = pp->log2_diff_max_min_transform_block_size;
   v->MaxTransformHierarchyDepthInter = pp->max_transform_hierarchy_depth_inter;
   v->MaxTransformHierarchyDepthIntra = pp->max_transform_hierarchy_depth_intra;
   v->AmpEnabled = pp->amp_enabled_flag;
   v->SaoEnabled = pp->sample_adaptive_offset_enabled_flag;
   v->PcmEnabled = pp->pcm_enabled_flag;
   if (pp->pcm_enabled_flag) {
      v->PcmBitDepthLumaMinus1 = pp->pcm_sample_bit_depth_luma_minus1;
      v->PcmBitDepthChromaMinus1 = pp->pcm_sample_bit_depth_chroma_minus1;
      v->Log2MinPcmCbSizeMinus3 = pp->log2_min_pcm_luma_coding_block_size_minus3;
      v->Log2DiffMaxMinPcmCbSize = pp->log2_diff_max_min_pcm_luma_coding_block_size;
      v->PcmLoopFilterDisabled = pp->pcm_loop_filter_disabled_flag;
   }
   v->StrongIntraSmoothing = pp->strong_intra_smoothing_enabled_flag;
   v->SpsTemporalMvp = pp->sps_temporal_mvp_enabled_flag;
   v->SignDataHiding = pp->sign_data_hiding_enabled_flag;
   v->ConstrainedIntraPred = pp->constrained_intra_pred_flag;
   v->TransformSkip = pp->transform_skip_enabled_flag;
   v->CuQpDeltaEnabled = pp->cu_qp_delta_enabled_flag;
   v->DiffCuQpDeltaDepth = pp->diff_cu_qp_delta_depth;
   v->InitQpMinus26 = pp->init_qp_minus26;
   v->PpsCbQpOffset = pp->pps_cb_qp_offset;
   v->PpsCrQpOffset = pp->pps_cr_qp_offset;
   v->WeightedPred = pp->weighted_pred_flag;
   v->WeightedBipred = pp->weighted_bipred_flag;
   v->TransquantBypass = pp->transquant_bypass_enabled_flag;
   v->TilesEnabled = pp->tiles_enabled_flag;
   v->EntropyCodingSync = pp->entropy_coding_sync_enabled_flag;
   v->LoopFilterAcrossTiles = pp->loop_filter_across_tiles_enabled_flag;
   v->PpsLoopFilterAcrossSlices = pp->pps_loop_filter_across_slices_enabled_flag;
   v->Log2ParallelMergeLevelMinus2 = pp->log2_parallel_merge_level_minus2;

   v->NalUnitType = (uint8_t)type;
   v->NuhTemporalIdPlus1 = (uint8_t)tidPlus1;
   v->FirstSliceSegmentInPic = (uint8_t)s->first;
   v->DependentSliceSegment = (uint8_t)s->dependent;
   v->SliceType = (uint8_t)s->slice_type;
   v->SliceSaoLuma = (uint8_t)s->sao_luma;
   v->SliceSaoChroma = (uint8_t)s->sao_chroma;
   v->SliceTemporalMvp = (uint8_t)s->temporal_mvp;
   v->NumRefIdxL0Active = (uint8_t)(s->slice_type != SliceI ? s->num_ref[0] : 0);
   v->NumRefIdxL1Active = (uint8_t)(s->slice_type == SliceB ? s->num_ref[1] : 0);
   v->MvdL1Zero = (uint8_t)s->mvd_l1_zero;
   v->CabacInit = (uint8_t)s->cabac_init;
   v->CollocatedFromL0 = (uint8_t)s->collocated_from_l0;
   v->CollocatedRefIdx = (uint8_t)s->collocated_ref_idx;
   v->FiveMinusMaxNumMergeCand = (uint8_t)s->five_minus_max_merge;
   v->SliceQpDelta = (int8_t)s->qp_delta;
   v->SliceCbQpOffset = (int8_t)s->cb_qp_offset;
   v->SliceCrQpOffset = (int8_t)s->cr_qp_offset;
   v->SliceDeblockingFilterDisabled = (uint8_t)s->deblock_disabled;
   v->SliceBetaOffsetDiv2 = (int8_t)s->beta;
   v->SliceTcOffsetDiv2 = (int8_t)s->tc;
   v->SliceLoopFilterAcrossSlices = (uint8_t)s->lf_across_slices;
   v->LumaLog2WeightDenom = (uint8_t)s->luma_denom;
   v->ChromaLog2WeightDenom = (uint8_t)s->chroma_denom;
   v->SliceSegmentAddress = s->address;
   memcpy(v->LumaWeight, s->lw, sizeof(v->LumaWeight));
   memcpy(v->ChromaWeight, s->cw, sizeof(v->ChromaWeight));
   for (int l = 0; l < 2; ++l)
      for (int k = 0; k < 16; ++k)
         v->RefPicList[l][k] = lists[l][k];
   if (pic->useScaling) {
      v->ScalingListEnabled = 1;
      memcpy(v->Scaling4x4, pic->scaling.Scaling4x4, sizeof(v->Scaling4x4));
      memcpy(v->Scaling8x8, pic->scaling.Scaling8x8, sizeof(v->Scaling8x8));
      memcpy(v->Scaling16x16, pic->scaling.Scaling16x16, sizeof(v->Scaling16x16));
      memcpy(v->Scaling32x32, pic->scaling.Scaling32x32, sizeof(v->Scaling32x32));
      memcpy(v->ScalingDc16x16, pic->scaling.ScalingDc16x16, sizeof(v->ScalingDc16x16));
      memcpy(v->ScalingDc32x32, pic->scaling.ScalingDc32x32, sizeof(v->ScalingDc32x32));
   }

   /* ---- tiles / wavefronts and their entry points ---- */
   if (pp->tiles_enabled_flag || pp->entropy_coding_sync_enabled_flag) {
      const unsigned x = s->address % ps->width_ctbs, y = s->address / ps->width_ctbs;
      unsigned tc, tr;
      TileOf(ps, x, y, &tc, &tr);
      v->TileStartX = (uint16_t)ps->col_x[tc];
      v->TileStartY = (uint16_t)ps->row_y[tr];
      v->TileEndX = (uint16_t)(ps->col_x[tc + 1u] - 1u);
      v->TileEndY = (uint16_t)(ps->row_y[tr + 1u] - 1u);
      v->NumEntryPoints = (uint16_t)s->num_entry;
      if (s->num_entry) {
         uint32_t *e = (uint32_t *)(void *)(dec->work.map + dec->entry_off);
         if (pp->entropy_coding_sync_enabled_flag) {
            for (unsigned k = 0; k < s->num_entry; ++k)
               e[k] = s->entry[k];
         } else {
            /* Each entry point starts the next tile in tile scan (as Cedrus, cedrus_h265.c:397-412). */
            for (unsigned k = 0; k < s->num_entry; ++k) {
               if (tc + 1u >= ps->cols) {
                  tc = 0;
                  tr++;
               } else {
                  tc++;
               }
               if (tr >= ps->rows) {
                  Log(dec, "more entry points than tiles\n");
                  return SUNXI_DXVA_ERR;
               }
               e[4 * k + 0] = s->entry[k];
               e[4 * k + 1] = 0;
               e[4 * k + 2] = (ps->row_y[tr] << 16) | ps->col_x[tc];
               e[4 * k + 3] = ((ps->row_y[tr + 1u] - 1u) << 16) | (ps->col_x[tc + 1u] - 1u);
            }
         }
         BoSync(&dec->work);
      }
   }
   /*
    * The entry point table's address always, as Cedrus writes it for every
    * slice (cedrus_h265.c): with 0 here the A733's H.265 block took an
    * IOMMU L2 fault (address reported 0) before its first CTB (A7Z, VE 22.0.0.17/18),
    * most likely reading the table even for a slice without entry points.
    */
   req->entry_points_bo = dec->work.handle;
   d->EntryPointsPhys = dec->entry_off;

   /* ---- frames: the DPB in slots 0..14, the current picture in slot 16 ---- */
   for (int k = -1; k < pic->nrefs; ++k) {
      const unsigned si = k < 0 ? SUNXI_VE_HEVC_CUR_FRAME : pic->refs[k].dpb;
      SLOT *slot = &dec->slots[k < 0 ? pic->curSlot : pic->refSlot[k]];
      SUNXI_VE_HEVC_FRAME *f = &v->Frames[si];
      if (pic->direct) {
         const SURF *t = k < 0 ? &pic->target : &pic->refSurf[k];
         req->frames[si].picture_bo = t->handle;
         f->LumaPhys = t->base;
         f->ChromaPhys = t->base + (uint64_t)t->stride * t->height;
      } else {
         req->frames[si].picture_bo = slot->pic.handle;
         f->LumaPhys = 0;
         f->ChromaPhys = dec->luma_bytes;
      }
      req->frames[si].mv_col_bo = slot->mv.handle;
      f->MvColPhys = 0;
      f->PicOrderCnt = k < 0 ? pp->CurrPicOrderCntVal : pic->refs[k].poc;
      f->LongTerm = (uint8_t)(k < 0 ? 0 : pic->refs[k].long_term);
   }

   /* ---- the bitstream, then the engine ---- */
   int rc = EnsureBitstream(dec, len);
   if (rc)
      return rc;
   req->bitstream_bo = dec->bitstream.handle;
   memcpy(dec->bitstream.map, nal, len);
   memset(dec->bitstream.map + len, 0, (size_t)(dec->bitstream.bytes - len < 2u * ALIGN_ENGINE ? dec->bitstream.bytes - len
                                                                                              : 2u * ALIGN_ENGINE));
   Fence();

   const double e0 = NowMs();
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelVeHevc, dec->req,
                                                      (uint32_t)(sizeof(*req) + sizeof(*d)));
   dec->engine_ms += NowMs() - e0;
   if (DeviceGone(st)) {
      Log(dec, "video engine escape: NTSTATUS 0x%08x\n", (unsigned)st);
      return SUNXI_DXVA_NO_DEVICE;
   }
   /* Refused for the memory, not for the slice: nothing was started. */
   const bool memoryRefused = st != 0u || req->check == SunxiVeSliceAddressAbove4G ||
                              req->check == SunxiVeSliceBadAlignment || (req->check == 0u && !req->fits);
   if (pic->direct && memoryRefused) {
      Log(dec, "the kernel refused the textures (NTSTATUS 0x%08x, check %u, fits %u): decoding into own buffers\n",
          (unsigned)st, req->check, req->fits);
      return SLICE_DIRECT_REFUSED;
   }
   if (memoryRefused && !dec->contiguous) {
      Log(dec, "slice refused with IOMMU-mapped buffers (NTSTATUS 0x%08x, check %u, fits %u)\n", (unsigned)st,
          req->check, req->fits);
      return SLICE_SCATTER_REFUSED;
   }
   if (st != 0u || req->check != 0u || !req->fits) {
      Log(dec, "slice refused: NTSTATUS 0x%08x, check %u, fits %u\n", (unsigned)st, req->check, req->fits);
      return SUNXI_DXVA_ERR;
   }
   if ((req->irq_status & SUNXI_VE_HEVC_STAT_INT_MASK) != SUNXI_VE_HEVC_STAT_SUCCESS) {
      Log(dec, "engine status 0x%x after %u CTBs (slice segment at %u)\n", req->irq_status, req->decoded_ctbs,
          s->address);
      return SUNXI_DXVA_ERR;
   }
   return SUNXI_DXVA_OK;
}

/* ---- pictures --------------------------------------------------------------------------- */

static int PrepareCopyMode(DEC *dec, PIC *pic, const sunxi_dxva_surface *surfaces, unsigned surfaceCount)
{
   if (!dec->copy_mode)
      Log(dec, dec->main10 ? "Main 10: pictures are decoded into own 8+2-bit buffers of pitch %u, converted "
                             "to P010\n"
                           : "copy mode: pictures are decoded into own buffers of pitch %u and copied\n",
          dec->pitch);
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
      /* Main 10: a P010 surface does not give back the 8+2-bit picture; the reference stays as it is. */
      if (dec->main10) {
         Log(dec, "Main 10: reference picture %u was not decoded by this decoder\n", pic->refs[k].surface);
         continue;
      }
      SURF t;
      if (pic->refs[k].surface < surfaceCount &&
          SurfaceInfo(dec, &surfaces[pic->refs[k].surface], surfaceCount, &t) == SUNXI_DXVA_OK)
         ImportPicture(dec, slot, &t);
   }
   return SUNXI_DXVA_OK;
}

int sunxi_dxva_hevc_decode(sunxi_dxva_hevc *dec,
                           const sunxi_dxva_surface *target,
                           const sunxi_dxva_surface *surfaces, unsigned surface_count,
                           const DXVA_PicParams_HEVC *pp,
                           const DXVA_Qmatrix_HEVC *qm,
                           const DXVA_Slice_HEVC_Short *slices, unsigned slice_count,
                           const uint8_t *bitstream, size_t bitstream_bytes)
{
   if (!dec || !target || !surfaces || !pp || !slices || slice_count == 0u || !bitstream || bitstream_bytes == 0u)
      return SUNXI_DXVA_ERR;
   if (surface_count > MAX_DXVA_INDEX)
      return SUNXI_DXVA_ERR;
   const unsigned cur = pp->CurrPic.Index7Bits;
   if (pp->CurrPic.bPicEntry == 0xFF || cur >= surface_count || !target->resource)
      return SUNXI_DXVA_ERR;

   dec->decode_entry_ms = NowMs();
   dec->last_gap_ms = dec->last_exit_ms ? dec->decode_entry_ms - dec->last_exit_ms : 0.0;
   PIC *pic = (PIC *)calloc(1, sizeof(*pic));
   if (!pic)
      return SUNXI_DXVA_NO_MEMORY;
   int rc = SUNXI_DXVA_OK, status = SUNXI_DXVA_OK;
   unsigned submitted = 0;
   SLOT *slot = NULL;
   pic->pp = pp;
   rc = MakePs(pp, &pic->ps);
   if (rc) {
      Log(dec, "picture parameters %s (chroma %u, depth %u/%u, %ux%u min CBs, CTB log2 %u, tiles %u wpp %u)\n",
          rc == SUNXI_DXVA_UNSUPPORTED ? "not supported" : "out of range", (unsigned)pp->chroma_format_idc,
          (unsigned)pp->bit_depth_luma_minus8, (unsigned)pp->bit_depth_chroma_minus8, (unsigned)pp->PicWidthInMinCbsY,
          (unsigned)pp->PicHeightInMinCbsY,
          (unsigned)(pp->log2_min_luma_coding_block_size_minus3 + 3u + pp->log2_diff_max_min_luma_coding_block_size),
          (unsigned)pp->tiles_enabled_flag, (unsigned)pp->entropy_coding_sync_enabled_flag);
      goto out;
   }
   if ((pic->ps.bit_depth_minus8 != 0u) != dec->main10) {
      Log(dec, "a %u-bit picture for a %s decoder\n", 8u + pic->ps.bit_depth_minus8, dec->main10 ? "Main 10" : "Main");
      rc = SUNXI_DXVA_UNSUPPORTED;
      goto out;
   }
   rc = Configure(dec, &pic->ps);
   if (rc)
      goto out;

   /* The DPB: every RefPicList entry that names a picture. */
   for (unsigned i = 0; i < MAX_DPB; ++i) {
      pic->dpbRef[i] = -1;
      const DXVA_PicEntry_HEVC *e = &pp->RefPicList[i];
      if (e->bPicEntry == 0xFF)
         continue;
      if (e->Index7Bits == cur) {
         /* A stand-in for a picture that is not there (see sunxi_dxva_h264.c);
          * the reference picture sets below must not name it. */
         Log(dec, "DPB entry %u is the current picture %u: left out\n", i, cur);
         continue;
      }
      if (e->Index7Bits >= surface_count) {
         Log(dec, "DPB entry %u: picture index %u (current %u, %u surfaces)\n", i, (unsigned)e->Index7Bits, cur,
             surface_count);
         rc = SUNXI_DXVA_ERR;
         goto out;
      }
      REF *r = &pic->refs[pic->nrefs];
      r->dpb = i;
      r->surface = e->Index7Bits;
      r->poc = pp->PicOrderCntValList[i];
      r->long_term = e->AssociatedFlag;
      pic->dpbRef[i] = pic->nrefs++;
   }
   for (unsigned i = 0; i < 8u; ++i) {
      const uint8_t idx[3] = { pp->RefPicSetStCurrBefore[i], pp->RefPicSetStCurrAfter[i], pp->RefPicSetLtCurr[i] };
      for (unsigned k = 0; k < 3; ++k) {
         if (idx[k] != 0xFF && (idx[k] >= MAX_DPB || pic->dpbRef[idx[k]] < 0)) {
            Log(dec, "reference picture set names DPB entry %u, which holds no picture\n", (unsigned)idx[k]);
            rc = SUNXI_DXVA_ERR;
            goto out;
         }
      }
   }
   if (pp->scaling_list_enabled_flag) {
      pic->useScaling = true;
      ScalingLists(qm, &pic->scaling);
   }

   rc = SurfaceInfo(dec, target, surface_count, &pic->target);
   if (rc) {
      Log(dec, "target surface %s (slice %u of %u, texture %ux%u, decoder %ux%u)\n",
          rc == SUNXI_DXVA_UNSUPPORTED ? "smaller than the decoder or not an NV12 stack" : "unusable",
          target->slice, surface_count, target->resource->width0, target->resource->height0, dec->width,
          dec->height);
      goto out;
   }
   rc = AssignSlots(dec, pic->refs, pic->nrefs, cur, pic->refSlot, &pic->curSlot);
   if (rc)
      goto out;

   /* Main 10, debug: the P010 slice as the secondary output (16-bit samples: rows of at least twice the width). */
   if (dec->main10 && dec->dbg_sec &&
       ((pic->target.stride & 15u) || pic->target.stride < dec->row_bytes * 2u || pic->target.stride > 0xFFF0u ||
        pic->target.height < dec->luma_rows || (pic->target.base % ALIGN_ENGINE) != 0u ||
        ((pic->target.base + (uint64_t)pic->target.stride * pic->target.height) % ALIGN_ENGINE) != 0u)) {
      Log(dec, "P010 target slice %u: stride %u, %u rows, offset 0x%llx: not for the secondary output\n",
          target->slice, pic->target.stride, pic->target.height, (unsigned long long)pic->target.base);
      rc = SUNXI_DXVA_UNSUPPORTED;
      goto out;
   }
   pic->direct = !dec->main10 && !dec->copy_mode && DirectOk(dec, &pic->target);
   for (int k = 0; pic->direct && k < pic->nrefs; ++k)
      pic->direct = SurfaceInfo(dec, &surfaces[pic->refs[k].surface], surface_count, &pic->refSurf[k]) ==
                       SUNXI_DXVA_OK &&
                    DirectOk(dec, &pic->refSurf[k]) && pic->refSurf[k].stride == pic->target.stride;
   if (!pic->direct) {
      rc = PrepareCopyMode(dec, pic, surfaces, surface_count);
      if (rc)
         goto out;
   }

   for (unsigned k = 0; k < slice_count; ++k) {
      rc = DecodeSlice(dec, pic, &slices[k], bitstream, bitstream_bytes);
      if (rc == SUNXI_DXVA_NO_DEVICE || rc == SUNXI_DXVA_NO_MEMORY)
         goto out;
      if (rc == SLICE_DIRECT_REFUSED || rc == SLICE_SCATTER_REFUSED) {
         rc = rc == SLICE_SCATTER_REFUSED ? MigrateToContiguous(dec) : PrepareCopyMode(dec, pic, surfaces, surface_count);
         if (rc)
            goto out;
         status = SUNXI_DXVA_OK;
         submitted = 0;
         pic->haveIndep = false;
         k = (unsigned)-1;
         continue;
      }
      if (rc != SUNXI_DXVA_OK) {
         if (status == SUNXI_DXVA_OK)
            status = rc;
         continue;
      }
      submitted++;
   }

   slot = &dec->slots[pic->curSlot];
   dec->clock++;
   slot->last_use = dec->clock;
   for (int k = 0; k < pic->nrefs; ++k)
      dec->slots[pic->refSlot[k]].last_use = dec->clock;
   if (submitted == 0u) {
      rc = status != SUNXI_DXVA_OK ? status : SUNXI_DXVA_ERR;
      goto out;
   }
   if (!pic->direct) {
      slot->own_valid = true;
      if (dec->main10) {
         DbgDump(dec, slot, pp->CurrPicOrderCntVal, status);
         rc = dec->dbg_sec ? SUNXI_DXVA_OK : ExportP010(dec, slot, &pic->target);
      } else {
         rc = ExportPicture(dec, slot, &pic->target);
      }
      if (rc)
         goto out;
   }
   rc = status;
out:
   free(pic);
   dec->last_exit_ms = NowMs();
   dec->last_decode_ms = dec->last_exit_ms - dec->decode_entry_ms;
   return rc;
}

/* ---- decoder ------------------------------------------------------------------------------ */

bool sunxi_dxva_hevc_available(void)
{
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   return st == 0u && q.ve_bound && (q.ve_codecs & 2u);
}

int sunxi_dxva_hevc_create(unsigned width, unsigned height, bool main10, sunxi_dxva_hevc **out)
{
   if (!out)
      return SUNXI_DXVA_ERR;
   *out = NULL;
   if (width == 0u || height == 0u || width > SUNXI_VE_HEVC_MAX_WIDTH || height > SUNXI_VE_HEVC_MAX_HEIGHT ||
       (width & 1u) || (height & 1u))
      return SUNXI_DXVA_UNSUPPORTED;

   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof(q));
   const uint32_t st = (uint32_t)pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, (uint32_t)sizeof(q));
   if (st != 0u || !q.ve_bound || !(q.ve_codecs & 2u)) {
      Log(NULL, "no HEVC video engine: NTSTATUS 0x%08x, abi %u, bound %u, codecs 0x%x\n", (unsigned)st, q.abi,
          q.ve_bound, q.ve_codecs);
      return SUNXI_DXVA_NO_DEVICE;
   }
   if ((q.ve_max_width && width > q.ve_max_width) || (q.ve_max_height && height > q.ve_max_height))
      return SUNXI_DXVA_UNSUPPORTED;

   DEC *dec = (DEC *)calloc(1, sizeof(*dec));
   if (!dec)
      return SUNXI_DXVA_NO_MEMORY;
   dec->req = (uint8_t *)calloc(1, sizeof(SUNXI_GPU_ESC_ACCEL_VE_HEVC) + sizeof(SUNXI_VE_HEVC_SLICE_DESC));
   if (!dec->req) {
      free(dec);
      return SUNXI_DXVA_NO_MEMORY;
   }
   dec->width = width;
   dec->height = height;
   dec->main10 = main10;
   for (unsigned i = 0; i < MAX_SLOTS; ++i)
      dec->slots[i].surface = -1;
   dec->iommu = (q.ve_flags & SUNXI_GPU_ACCEL_VE_FLAG_IOMMU) != 0u;
   dec->contiguous = !dec->iommu;
   if (main10)
      DbgProbe(dec);
   Log(dec, "%s decoder %ux%u (video engine 0x%08x, up to %ux%u, %s)\n", main10 ? "Main 10" : "Main", width, height,
       q.ve_ip_version, q.ve_max_width,
       q.ve_max_height, dec->iommu ? "any BO through the IOMMU" : "contiguous BOs only");
   *out = dec;
   return SUNXI_DXVA_OK;
}

void sunxi_dxva_hevc_destroy(sunxi_dxva_hevc *dec)
{
   if (!dec)
      return;
   FreeStream(dec);
   free(dec->req);
   free(dec);
}
