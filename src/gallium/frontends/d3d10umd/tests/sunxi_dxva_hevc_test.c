/* SPDX-License-Identifier: MIT */
/*
 * Host test of sunxi_dxva_hevc.c (Linux). From src/gallium/frontends/d3d10umd,
 * with W = the windows-sunxi checkout (external/mesa is its submodule):
 *
 *   W=../../../../../..; VE=$W/drivers/multimedia/sunxi_cedar_ve; S=$W/out/dxva-test-streams
 *   cc -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
 *      -Wall -Wextra -Itests/dxva_host -I. -I../../.. -I$VE \
 *      -o sunxi_dxva_hevc_test tests/sunxi_dxva_hevc_test.c sunxi_dxva_hevc.c $VE/ve_hw.c $VE/ve_hw_hevc.c
 *   ./sunxi_dxva_hevc_test $S/hevc-main $S/hevc-slices ...     (each NAME.hevc with its NAME.trace)
 *
 * The streams are x265 / libx265 encodes of out/dxva-test-streams/cif.y4m
 * (commands in docs/dxva-d3d12-plan.md §10). The oracle is independent of
 * the back end's own parser: FFmpeg's cbs bitstream tracer
 *   ffmpeg -loglevel trace -i NAME.hevc -c copy -bsf:v trace_headers -f null - 2>&1 |
 *     grep '^\[trace_headers' | sed 's/^\[trace_headers @ [0-9a-fx]*\] //' > NAME.trace
 * gives every syntax element of the parameter sets and slice segment
 * headers with its bit position. From those values this test plays the
 * DXVA application: picture order counts (8.3.1), the reference picture
 * set (8.3.2) and the DPB, DXVA_PicParams_HEVC with the DPB as RefPicList
 * on permuted surface indices, short slice entries with start codes. It
 * decodes each picture with sunxi_dxva_hevc against a fake sunxi_gpu and
 * checks every slice the fake kernel gets against the trace: slice type,
 * QP / chroma offsets, SAO, reference counts, merge candidates, the
 * collocated reference, deblocking, loop filter across slices, weights,
 * entry points, the slice data bit offset (= the bit after
 * byte_alignment() in the trace) and the NAL unit in the bitstream BO; the
 * reference lists are checked by POC against lists the test builds itself
 * (8.3.4, with list_entry from the trace).
 *
 * The fake kernel resolves BO offsets as gpu_accel_clients.cxx does and runs
 * the real SunxiVeHwHevcCheckSlice / SunxiVeHwHevcSliceFits. The fake engine
 * writes a tag of the picture into the target's luma, chroma and motion
 * data and checks the tags of every reference and of the collocated
 * picture it is given, so that the surfaces, the own buffers of copy mode,
 * imports and exports are all followed. Each stream runs: in place
 * (contiguous textures), with textures the kernel refuses (copy mode),
 * through the IOMMU (scattered textures and own BOs), and with an IOVA
 * window that fills up after three pictures (move to contiguous BOs).
 * Then argument checks and a fixed-seed fuzz of recorded pictures.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_dxva_hevc.h"
#include "ve_hw.h"
#include "imagination/vulkan/winsys/wddm/gpu/sunxi_gpu_uapi.h"
#include "util/sunxi_trace.h"
#include "pipe/p_state.h"

static unsigned g_fail, g_checks;
static int g_verbose;
static int g_quiet;              /* fuzz: the oracle has nothing to say */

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

/* ======================================================================== */
/* The trace: sections of (position, name, index, value)                     */
/* ======================================================================== */

typedef struct {
   unsigned pos;
   char name[128];
   int idx;                     /* [i] of the name, -1 without */
   long long value;
} FIELD;

typedef struct {
   int kind;                    /* 1 SPS, 2 PPS, 3 slice segment header, 0 other */
   FIELD *f;
   unsigned n;
} SECTION;

typedef struct {
   SECTION *s;
   unsigned n;
} TRACE;

static int LoadTrace(const char *path, TRACE *t)
{
   FILE *fp = fopen(path, "r");
   if (!fp)
      return -1;
   memset(t, 0, sizeof(*t));
   char line[512];
   SECTION *cur = NULL;
   unsigned cap = 0;
   while (fgets(line, sizeof(line), fp)) {
      if (line[0] >= '0' && line[0] <= '9') {
         if (!cur)
            continue;
         FIELD f;
         memset(&f, 0, sizeof(f));
         char name[128];
         if (sscanf(line, "%u %127s", &f.pos, name) != 2)
            continue;
         const char *eq = strrchr(line, '=');
         if (!eq)
            continue;
         f.value = strtoll(eq + 1, NULL, 10);
         f.idx = -1;
         char *br = strchr(name, '[');
         if (br) {
            f.idx = atoi(br + 1);
            *br = 0;
         }
         snprintf(f.name, sizeof(f.name), "%s", name);
         if (cur->n % 64 == 0)
            cur->f = realloc(cur->f, (cur->n + 64) * sizeof(FIELD));
         cur->f[cur->n++] = f;
         continue;
      }
      int kind = -1;
      if (!strncmp(line, "Sequence Parameter Set", 22))
         kind = 1;
      else if (!strncmp(line, "Picture Parameter Set", 21))
         kind = 2;
      else if (!strncmp(line, "Slice Segment Header", 20))
         kind = 3;
      else if (!strncmp(line, "Video Parameter Set", 19) || !strncmp(line, "Supplemental", 12) ||
               !strncmp(line, "Access Unit", 11) || !strncmp(line, "End of", 6))
         kind = 0;
      if (kind < 0)
         continue;
      if (t->n == cap) {
         cap = cap ? cap * 2 : 64;
         t->s = realloc(t->s, cap * sizeof(SECTION));
      }
      cur = &t->s[t->n++];
      memset(cur, 0, sizeof(*cur));
      cur->kind = kind;
   }
   fclose(fp);
   return 0;
}

static void FreeTrace(TRACE *t)
{
   for (unsigned i = 0; i < t->n; ++i)
      free(t->s[i].f);
   free(t->s);
}

/* Value of name[idx] (idx -1: no index) in a section, or def. */
static long long Get(const SECTION *s, const char *name, int idx, long long def)
{
   for (unsigned i = 0; s && i < s->n; ++i)
      if (s->f[i].idx == idx && !strcmp(s->f[i].name, name))
         return s->f[i].value;
   return def;
}

static int Has(const SECTION *s, const char *name, int idx)
{
   for (unsigned i = 0; s && i < s->n; ++i)
      if (s->f[i].idx == idx && !strcmp(s->f[i].name, name))
         return 1;
   return 0;
}

/* ======================================================================== */
/* The stream's NAL units                                                   */
/* ======================================================================== */

typedef struct {
   const uint8_t *p;            /* from the NAL header */
   size_t n;
} NALU;

static unsigned SplitNals(const uint8_t *d, size_t n, NALU *out, unsigned max)
{
   unsigned count = 0;
   size_t i = 0;
   while (i + 3 <= n) {
      if (d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1) {
         size_t s = i + 3, e = s;
         while (e + 3 <= n && !(d[e] == 0 && d[e + 1] == 0 && (d[e + 2] == 1 || (d[e + 2] == 0 && e + 3 < n && d[e + 3] == 1))))
            e++;
         if (e + 3 > n)
            e = n;
         if (count < max) {
            out[count].p = d + s;
            out[count].n = e - s;
            count++;
         }
         i = e;
      } else {
         i++;
      }
   }
   return count;
}

/* ======================================================================== */
/* Fake sunxi_gpu                                                           */
/* ======================================================================== */

#define MAX_BOS 4096

typedef struct {
   int used;
   uint8_t *mem;
   uint64_t bytes;
   uint32_t flags;
   uint64_t addr;               /* engine address of byte 0 */
   int scattered;               /* not CONTIGUOUS */
   int texture;
} FBO;

static FBO g_bo[MAX_BOS];
static uint64_t g_next_addr = 0x40000000ull;

typedef struct {
   int iommu;                   /* report SUNXI_GPU_ACCEL_VE_FLAG_IOMMU */
   int refuse_textures;         /* textures are scattered and there is no IOMMU */
   int window_full_after;       /* > 0: IOMMU-mapped BOs refused from this many pictures on */
} MODE;

static MODE g_mode;
static unsigned g_pictures_done;

static uint32_t NewBo(uint64_t bytes, uint32_t flags, int texture)
{
   for (uint32_t h = 1; h < MAX_BOS; ++h) {
      if (g_bo[h].used)
         continue;
      FBO *b = &g_bo[h];
      memset(b, 0, sizeof(*b));
      b->used = 1;
      b->bytes = bytes;
      b->mem = calloc(1, (size_t)bytes);
      b->flags = flags;
      b->texture = texture;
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

/* Textures: pipe_resource -> BO. */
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

void *pvr_native_os_bo_map(uint32_t handle)
{
   return handle < MAX_BOS && g_bo[handle].used ? g_bo[handle].mem : NULL;
}

void pvr_native_os_sync_map(void *addr)
{
   (void)addr;
}

int pvr_native_os_munmap(void *addr, size_t length)
{
   (void)addr;
   (void)length;
   return 0;
}

/* ---- what the current picture's slices must look like ---- */

typedef struct {
   long long slice_type, qp_delta, cb, cr, sao_l, sao_c, num_ref[2], five, col_l0, col_idx, cabac, mvd;
   long long dbk_dis, beta, tc, lf, luma_denom, chroma_denom, addr, first, dependent, tmvp;
   long long dlw[2][16], lo[2][16];
   unsigned num_entry;
   uint32_t entry[1024];
   unsigned header_bits;
   int ref_poc[2][16];
   const uint8_t *nal;
   size_t nal_bytes;
} EXPECT;

#define MAX_SLICES_PIC 64
static EXPECT g_exp[MAX_SLICES_PIC];
static unsigned g_exp_n, g_exp_at;
static int g_cur_poc;
static int g_entropy_sync;

static uint32_t Tag(int poc)
{
   return 0x5EC00000u ^ (uint32_t)(poc & 0xFFFF);
}

static uint32_t Rd32(const uint8_t *p)
{
   uint32_t v;
   memcpy(&v, p, 4);
   return v;
}

static void Wr32(uint8_t *p, uint32_t v)
{
   memcpy(p, &v, 4);
}

/*
 * Main 10: the fake engine writes Tag() as the first four 8-bit samples of a
 * plane and TwoBitTag() as the first 2-bit byte (four samples, the first in
 * bits [1:0]); the P010 sample c the decoder must make of them.
 */
static uint8_t TwoBitTag(int poc, int chroma)
{
   return (uint8_t)(0x1Bu + 0x40u * (unsigned)chroma + (unsigned)(poc & 0x3F) * 3u);
}

static uint16_t P010Of(uint32_t tag8, uint8_t two, unsigned c)
{
   return (uint16_t)(((((tag8 >> (8u * c)) & 0xFFu) << 2) | ((two >> (2u * c)) & 3u)) << 6);
}

/* As VeResolve in gpu_accel_clients.cxx: BO + offset -> engine address and the bytes behind it. */
static int Resolve(uint32_t h, uint64_t off, uint32_t align, uint64_t *addr, uint64_t *avail, int *refused)
{
   if (!h || h >= MAX_BOS || !g_bo[h].used)
      return -1;
   const FBO *b = &g_bo[h];
   if (b->scattered && !g_mode.iommu) {
      *refused = 1;
      return -1;
   }
   if (b->scattered && g_mode.window_full_after && g_pictures_done >= (unsigned)g_mode.window_full_after) {
      *refused = 1;
      return -1;
   }
   if (off > b->bytes)
      return -1;
   uint64_t a = b->addr + off;
   if (align > 1)
      a = (a + align - 1) & ~(uint64_t)(align - 1);
   *addr = a;
   *avail = b->addr + b->bytes - a;
   return 0;
}

static uint8_t *Mem(uint32_t h, uint64_t addr)
{
   return g_bo[h].mem + (addr - g_bo[h].addr);
}

static int32_t EscVeHevc(SUNXI_GPU_ESC_ACCEL_VE_HEVC *r, uint32_t size)
{
   if (size < sizeof(*r) + sizeof(SUNXI_VE_HEVC_SLICE_DESC) || r->desc_abi != SUNXI_VE_HEVC_SLICE_DESC_ABI ||
       r->desc_bytes != sizeof(SUNXI_VE_HEVC_SLICE_DESC))
      return (int32_t)0xC0000059u;
   SUNXI_VE_HEVC_SLICE_DESC d;
   memcpy(&d, r + 1, sizeof(d));
   SUNXI_VE_HEVC_SLICE_EXTENTS e;
   memset(&e, 0, sizeof(e));
   r->check = r->fits = r->irq_status = r->decoded_ctbs = 0;
   int refused = 0, bad = 0;
   bad |= Resolve(r->bitstream_bo, d.BitstreamPhys, 1, &d.BitstreamPhys, &e.Bitstream, &refused);
   bad |= Resolve(r->neighbor_bo, d.NeighborPhys, 256, &d.NeighborPhys, &e.Neighbor, &refused);
   if (r->entry_points_bo)
      bad |= Resolve(r->entry_points_bo, d.EntryPointsPhys, 1, &d.EntryPointsPhys, &e.EntryPoints, &refused);
   else
      d.EntryPointsPhys = 0;
   for (unsigned i = 0; i < SUNXI_VE_HEVC_MAX_FRAMES; ++i) {
      SUNXI_VE_HEVC_FRAME *f = &d.Hevc.Frames[i];
      if (!r->frames[i].picture_bo) {
         memset(f, 0, sizeof(*f));
         continue;
      }
      bad |= Resolve(r->frames[i].picture_bo, f->LumaPhys, 1, &f->LumaPhys, &e.Frames[i].Luma, &refused);
      bad |= Resolve(r->frames[i].picture_bo, f->ChromaPhys, 1, &f->ChromaPhys, &e.Frames[i].Chroma, &refused);
      bad |= Resolve(r->frames[i].mv_col_bo, f->MvColPhys, 1, &f->MvColPhys, &e.Frames[i].MvCol, &refused);
   }
   if (r->secondary_bo) {
      bad |= Resolve(r->secondary_bo, d.SecondaryLumaPhys, 1, &d.SecondaryLumaPhys, &e.SecondaryLuma, &refused);
      bad |= Resolve(r->secondary_bo, d.SecondaryChromaPhys, 1, &d.SecondaryChromaPhys, &e.SecondaryChroma, &refused);
   } else {
      d.SecondaryLumaPhys = d.SecondaryChromaPhys = 0;
   }
   if (refused)
      return (int32_t)0xC0000010u;     /* STATUS_INVALID_DEVICE_REQUEST: nothing started */
   CHECK(!bad, "a BO offset outside its BO");
   if (bad)
      return (int32_t)0xC0000023u;
   r->check = (uint32_t)SunxiVeHwHevcCheckSlice(&d);
   CHECK(r->check == 0, "slice refused by the engine check: %u", r->check);
   if (r->check)
      return 0;
   r->fits = SunxiVeHwHevcSliceFits(&d, &e);
   CHECK(r->fits, "slice does not fit its buffers");
   if (!r->fits)
      return 0;

   /* ---- against the oracle ---- */
   CHECK(g_exp_at < g_exp_n, "more slices than the picture has");
   if (g_exp_at >= g_exp_n)
      return 0;
   const EXPECT *x = &g_exp[g_exp_at++];
   const SUNXI_VE_HEVC_PARAMS *p = &d.Hevc;
   CHECK(d.BitstreamBytes == x->nal_bytes && !memcmp(Mem(r->bitstream_bo, d.BitstreamPhys), x->nal, x->nal_bytes),
         "bitstream (%u bytes, want %zu)", d.BitstreamBytes, x->nal_bytes);
   CHECK(d.SliceDataBitOffset == x->header_bits, "slice data at bit %u, trace %u", d.SliceDataBitOffset, x->header_bits);
   CHECK(p->SliceSegmentAddress == x->addr, "address %u, want %lld", p->SliceSegmentAddress, x->addr);
   CHECK(p->FirstSliceSegmentInPic == x->first && p->DependentSliceSegment == x->dependent, "first/dependent");
   CHECK(p->SliceType == x->slice_type, "slice type %u, want %lld", p->SliceType, x->slice_type);
   CHECK(p->SliceQpDelta == x->qp_delta, "qp delta %d, want %lld", p->SliceQpDelta, x->qp_delta);
   CHECK(p->SliceCbQpOffset == x->cb && p->SliceCrQpOffset == x->cr, "slice chroma QP offsets");
   CHECK(p->SliceSaoLuma == x->sao_l && p->SliceSaoChroma == x->sao_c, "SAO flags");
   CHECK(p->SliceTemporalMvp == x->tmvp, "TMVP flag");
   const long long n0 = x->slice_type != 2 ? x->num_ref[0] : 0, n1 = x->slice_type == 0 ? x->num_ref[1] : 0;
   CHECK(p->NumRefIdxL0Active == n0 && p->NumRefIdxL1Active == n1, "reference counts %u/%u, want %lld/%lld",
         p->NumRefIdxL0Active, p->NumRefIdxL1Active, n0, n1);
   if (x->slice_type != 2) {
      CHECK(p->FiveMinusMaxNumMergeCand == x->five, "merge candidates");
      CHECK(p->CabacInit == x->cabac, "cabac_init_flag");
      if (x->tmvp)
         CHECK(p->CollocatedFromL0 == x->col_l0 && p->CollocatedRefIdx == x->col_idx, "collocated %u/%u, want %lld/%lld",
               p->CollocatedFromL0, p->CollocatedRefIdx, x->col_l0, x->col_idx);
   }
   if (x->slice_type == 0)
      CHECK(p->MvdL1Zero == x->mvd, "mvd_l1_zero_flag");
   CHECK(p->SliceDeblockingFilterDisabled == x->dbk_dis, "deblocking disabled %u, want %lld",
         p->SliceDeblockingFilterDisabled, x->dbk_dis);
   if (!x->dbk_dis)
      CHECK(p->SliceBetaOffsetDiv2 == x->beta && p->SliceTcOffsetDiv2 == x->tc, "beta/tc %d/%d, want %lld/%lld",
            p->SliceBetaOffsetDiv2, p->SliceTcOffsetDiv2, x->beta, x->tc);
   CHECK(p->SliceLoopFilterAcrossSlices == x->lf, "loop filter across slices %u, want %lld",
         p->SliceLoopFilterAcrossSlices, x->lf);
   if (p->WeightedPred || p->WeightedBipred) {
      CHECK(p->LumaLog2WeightDenom == x->luma_denom && p->ChromaLog2WeightDenom == x->chroma_denom,
            "weight denominators %u/%u, want %lld/%lld", p->LumaLog2WeightDenom, p->ChromaLog2WeightDenom,
            x->luma_denom, x->chroma_denom);
      for (int l = 0; l < 2; ++l)
         for (int i = 0; i < (l ? n1 : n0); ++i)
            CHECK(p->LumaWeight[l][i].DeltaWeight == x->dlw[l][i] && p->LumaWeight[l][i].Offset == x->lo[l][i],
                  "luma weight list %d entry %d", l, i);
   }
   CHECK(p->NumEntryPoints == x->num_entry, "entry points %u, want %u", p->NumEntryPoints, x->num_entry);
   if (p->NumEntryPoints && p->NumEntryPoints == x->num_entry) {
      const uint8_t *t = Mem(r->entry_points_bo, d.EntryPointsPhys);
      const unsigned stride = g_entropy_sync ? 4 : 16;
      for (unsigned i = 0; i < x->num_entry; ++i)
         CHECK(Rd32(t + i * stride) == x->entry[i], "entry point %u: %u, want %u", i, Rd32(t + i * stride), x->entry[i]);
   }

   /* ---- the fake engine: references by tag, then the picture's tags ---- */
   const SUNXI_VE_HEVC_FRAME *cur = &p->Frames[SUNXI_VE_HEVC_CUR_FRAME];
   CHECK(cur->PicOrderCnt == g_cur_poc, "current POC %d, want %d", cur->PicOrderCnt, g_cur_poc);
   for (int l = 0; l < 2; ++l) {
      for (int i = 0; i < (l ? n1 : n0); ++i) {
         const unsigned slot = p->RefPicList[l][i];
         const SUNXI_VE_HEVC_FRAME *f = &p->Frames[slot];
         CHECK(f->PicOrderCnt == x->ref_poc[l][i], "list %d entry %d: POC %d, want %d", l, i, f->PicOrderCnt,
               x->ref_poc[l][i]);
         CHECK(Rd32(Mem(r->frames[slot].picture_bo, f->LumaPhys)) == Tag(x->ref_poc[l][i]),
               "list %d entry %d: the picture there is not POC %d", l, i, x->ref_poc[l][i]);
         CHECK(Rd32(Mem(r->frames[slot].picture_bo, f->ChromaPhys)) == Tag(x->ref_poc[l][i]),
               "list %d entry %d: chroma of another picture", l, i);
      }
   }
   if (x->tmvp && x->slice_type != 2) {
      const int l = (x->slice_type == 0 && !x->col_l0) ? 1 : 0;
      const unsigned slot = p->RefPicList[l][x->col_idx];
      CHECK(Rd32(Mem(r->frames[slot].mv_col_bo, p->Frames[slot].MvColPhys)) == Tag(x->ref_poc[l][x->col_idx]),
            "collocated motion data is not POC %d's", x->ref_poc[l][x->col_idx]);
   }
   Wr32(Mem(r->frames[16].picture_bo, cur->LumaPhys), Tag(g_cur_poc));
   Wr32(Mem(r->frames[16].picture_bo, cur->ChromaPhys), Tag(g_cur_poc));
   Wr32(Mem(r->frames[16].mv_col_bo, cur->MvColPhys), Tag(g_cur_poc));
   /* Main 10: the 2-bit plane behind the picture, the P010 target through the secondary output */
   CHECK((p->BitDepthLumaMinus8 != 0) == (d.TwoBitOffset != 0), "2-bit plane %u for depth %u", d.TwoBitOffset,
         8u + p->BitDepthLumaMinus8);
   if (d.TwoBitOffset) {
      /* the 2-bit rows of luma (PicHeight of them, as the A733 writes them), then those of chroma */
      const uint64_t twoC = cur->LumaPhys + d.TwoBitOffset + (uint64_t)p->PicHeight * d.TwoBitStride;
      *Mem(r->frames[16].picture_bo, cur->LumaPhys + d.TwoBitOffset) = TwoBitTag(g_cur_poc, 0);
      *Mem(r->frames[16].picture_bo, twoC) = TwoBitTag(g_cur_poc, 1);
   }
   CHECK(d.SecondaryFormat == SUNXI_VE_HEVC_SECONDARY_NONE && r->secondary_bo == 0,
         "secondary output %u (BO %u): the decoder converts to P010 itself", d.SecondaryFormat, r->secondary_bo);
   r->irq_status = SUNXI_VE_HEVC_STAT_SUCCESS;
   r->decoded_ctbs = 1;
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
      q->ve_codecs = 3;
      q->ve_max_width = 8192;
      q->ve_max_height = 4352;
      q->ve_flags = g_mode.iommu ? SUNXI_GPU_ACCEL_VE_FLAG_IOMMU : 0;
      return 0;
   }
   case SunxiGpuEscBoCreate: {
      SUNXI_GPU_ESC_BO_CREATE *c = data;
      c->bo_handle = NewBo(c->size_bytes, c->flags, 0);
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
   case SunxiGpuEscAccelVeHevc:
      return EscVeHevc(data, size);
   default:
      return (int32_t)0xC00000BBu;
   }
}

/* ======================================================================== */
/* The application                                                          */
/* ======================================================================== */

#define NSURF 17

typedef struct {
   int used;
   int poc;
   int surface;
   int is_ref;
} DPBE;

typedef struct {
   const SECTION *sps, *pps;
   DPBE dpb[16];
   int prev_tid0_poc;
   int first_pic;
   TEX tex;
   unsigned perm;
   sunxi_dxva_hevc *dec;
   /* the picture being collected */
   DXVA_PicParams_HEVC pp;
   int pic_open;
   uint8_t *bits;
   size_t bits_n, bits_cap;
   DXVA_Slice_HEVC_Short slices[MAX_SLICES_PIC];
   unsigned nslices;
   int cur_surface;
   int poc_before[16], poc_after[16], poc_lt[16];
   int nb, na, nl;
   const SECTION *last_indep;
   unsigned pictures;
   /* recorded for the fuzz */
   DXVA_PicParams_HEVC rec_pp;
   uint8_t *rec_bits;
   size_t rec_n;
   DXVA_Slice_HEVC_Short rec_sl[MAX_SLICES_PIC];
   unsigned rec_ns;
   bool main10;                 /* P010 texture: the converted samples are checked */
} APP;

static void FillPp(APP *a, DXVA_PicParams_HEVC *pp)
{
   const SECTION *s = a->sps, *p = a->pps;
   memset(pp, 0, sizeof(*pp));
   const unsigned mincb = 1u << (Get(s, "log2_min_luma_coding_block_size_minus3", -1, 0) + 3);
   pp->PicWidthInMinCbsY = (USHORT)(Get(s, "pic_width_in_luma_samples", -1, 0) / mincb);
   pp->PicHeightInMinCbsY = (USHORT)(Get(s, "pic_height_in_luma_samples", -1, 0) / mincb);
   pp->chroma_format_idc = (USHORT)Get(s, "chroma_format_idc", -1, 1);
   pp->bit_depth_luma_minus8 = (USHORT)Get(s, "bit_depth_luma_minus8", -1, 0);
   pp->bit_depth_chroma_minus8 = (USHORT)Get(s, "bit_depth_chroma_minus8", -1, 0);
   pp->log2_max_pic_order_cnt_lsb_minus4 = (USHORT)Get(s, "log2_max_pic_order_cnt_lsb_minus4", -1, 0);
   pp->log2_min_luma_coding_block_size_minus3 = (UCHAR)Get(s, "log2_min_luma_coding_block_size_minus3", -1, 0);
   pp->log2_diff_max_min_luma_coding_block_size = (UCHAR)Get(s, "log2_diff_max_min_luma_coding_block_size", -1, 0);
   pp->log2_min_transform_block_size_minus2 = (UCHAR)Get(s, "log2_min_luma_transform_block_size_minus2", -1, 0);
   pp->log2_diff_max_min_transform_block_size = (UCHAR)Get(s, "log2_diff_max_min_luma_transform_block_size", -1, 0);
   pp->max_transform_hierarchy_depth_inter = (UCHAR)Get(s, "max_transform_hierarchy_depth_inter", -1, 0);
   pp->max_transform_hierarchy_depth_intra = (UCHAR)Get(s, "max_transform_hierarchy_depth_intra", -1, 0);
   pp->num_short_term_ref_pic_sets = (UCHAR)Get(s, "num_short_term_ref_pic_sets", -1, 0);
   pp->num_long_term_ref_pics_sps = (UCHAR)Get(s, "num_long_term_ref_pics_sps", -1, 0);
   pp->num_ref_idx_l0_default_active_minus1 = (UCHAR)Get(p, "num_ref_idx_l0_default_active_minus1", -1, 0);
   pp->num_ref_idx_l1_default_active_minus1 = (UCHAR)Get(p, "num_ref_idx_l1_default_active_minus1", -1, 0);
   pp->init_qp_minus26 = (CHAR)Get(p, "init_qp_minus26", -1, 0);
   pp->scaling_list_enabled_flag = (UINT)Get(s, "scaling_list_enabled_flag", -1, 0);
   pp->amp_enabled_flag = (UINT)Get(s, "amp_enabled_flag", -1, 0);
   pp->sample_adaptive_offset_enabled_flag = (UINT)Get(s, "sample_adaptive_offset_enabled_flag", -1, 0);
   pp->pcm_enabled_flag = (UINT)Get(s, "pcm_enabled_flag", -1, 0);
   pp->long_term_ref_pics_present_flag = (UINT)Get(s, "long_term_ref_pics_present_flag", -1, 0);
   pp->sps_temporal_mvp_enabled_flag = (UINT)Get(s, "sps_temporal_mvp_enabled_flag", -1, 0);
   pp->strong_intra_smoothing_enabled_flag = (UINT)Get(s, "strong_intra_smoothing_enabled_flag", -1, 0);
   pp->dependent_slice_segments_enabled_flag = (UINT)Get(p, "dependent_slice_segments_enabled_flag", -1, 0);
   pp->output_flag_present_flag = (UINT)Get(p, "output_flag_present_flag", -1, 0);
   pp->num_extra_slice_header_bits = (UINT)Get(p, "num_extra_slice_header_bits", -1, 0);
   pp->sign_data_hiding_enabled_flag = (UINT)Get(p, "sign_data_hiding_enabled_flag", -1, 0);
   pp->cabac_init_present_flag = (UINT)Get(p, "cabac_init_present_flag", -1, 0);
   pp->constrained_intra_pred_flag = (UINT)Get(p, "constrained_intra_pred_flag", -1, 0);
   pp->transform_skip_enabled_flag = (UINT)Get(p, "transform_skip_enabled_flag", -1, 0);
   pp->cu_qp_delta_enabled_flag = (UINT)Get(p, "cu_qp_delta_enabled_flag", -1, 0);
   pp->pps_slice_chroma_qp_offsets_present_flag = (UINT)Get(p, "pps_slice_chroma_qp_offsets_present_flag", -1, 0);
   pp->weighted_pred_flag = (UINT)Get(p, "weighted_pred_flag", -1, 0);
   pp->weighted_bipred_flag = (UINT)Get(p, "weighted_bipred_flag", -1, 0);
   pp->transquant_bypass_enabled_flag = (UINT)Get(p, "transquant_bypass_enabled_flag", -1, 0);
   pp->tiles_enabled_flag = (UINT)Get(p, "tiles_enabled_flag", -1, 0);
   pp->entropy_coding_sync_enabled_flag = (UINT)Get(p, "entropy_coding_sync_enabled_flag", -1, 0);
   pp->uniform_spacing_flag = (UINT)Get(p, "uniform_spacing_flag", -1, 1);
   pp->loop_filter_across_tiles_enabled_flag = (UINT)Get(p, "loop_filter_across_tiles_enabled_flag", -1, 1);
   pp->pps_loop_filter_across_slices_enabled_flag = (UINT)Get(p, "pps_loop_filter_across_slices_enabled_flag", -1, 0);
   pp->deblocking_filter_override_enabled_flag = (UINT)Get(p, "deblocking_filter_override_enabled_flag", -1, 0);
   pp->pps_deblocking_filter_disabled_flag = (UINT)Get(p, "pps_deblocking_filter_disabled_flag", -1, 0);
   pp->lists_modification_present_flag = (UINT)Get(p, "lists_modification_present_flag", -1, 0);
   pp->slice_segment_header_extension_present_flag = (UINT)Get(p, "slice_segment_header_extension_present_flag", -1, 0);
   pp->pps_cb_qp_offset = (CHAR)Get(p, "pps_cb_qp_offset", -1, 0);
   pp->pps_cr_qp_offset = (CHAR)Get(p, "pps_cr_qp_offset", -1, 0);
   pp->num_tile_columns_minus1 = (UCHAR)Get(p, "num_tile_columns_minus1", -1, 0);
   pp->num_tile_rows_minus1 = (UCHAR)Get(p, "num_tile_rows_minus1", -1, 0);
   pp->diff_cu_qp_delta_depth = (UCHAR)Get(p, "diff_cu_qp_delta_depth", -1, 0);
   pp->pps_beta_offset_div2 = (CHAR)Get(p, "pps_beta_offset_div2", -1, 0);
   pp->pps_tc_offset_div2 = (CHAR)Get(p, "pps_tc_offset_div2", -1, 0);
   pp->log2_parallel_merge_level_minus2 = (UCHAR)Get(p, "log2_parallel_merge_level_minus2", -1, 0);
   for (int i = 0; i < 15; ++i)
      pp->RefPicList[i].bPicEntry = 0xFF;
   memset(pp->RefPicSetStCurrBefore, 0xFF, 8);
   memset(pp->RefPicSetStCurrAfter, 0xFF, 8);
   memset(pp->RefPicSetLtCurr, 0xFF, 8);
}

static const char *const kRpsNames[] = {
   "inter_ref_pic_set_prediction_flag", "delta_idx_minus1", "delta_rps_sign", "abs_delta_rps_minus1",
   "used_by_curr_pic_flag", "use_delta_flag", "num_negative_pics", "num_positive_pics", "delta_poc_s0_minus1",
   "used_by_curr_pic_s0_flag", "delta_poc_s1_minus1", "used_by_curr_pic_s1_flag", NULL };

static int IsRps(const char *n)
{
   for (int i = 0; kRpsNames[i]; ++i)
      if (!strcmp(n, kRpsNames[i]))
         return 1;
   return 0;
}


static int DecodePicture(APP *a)
{
   if (!a->pic_open)
      return 0;
   a->pic_open = 0;
   g_cur_poc = a->pp.CurrPicOrderCntVal;
   g_exp_at = 0;
   sunxi_dxva_surface surfaces[NSURF];
   for (unsigned i = 0; i < NSURF; ++i) {
      surfaces[i].resource = &a->tex.res;
      surfaces[i].slice = i;
   }
   sunxi_dxva_surface target = { &a->tex.res, (unsigned)a->cur_surface };
   /* recorded once, for the fuzz: a P or B picture */
   if (!a->rec_bits && a->nslices && a->pp.RefPicList[0].bPicEntry != 0xFF) {
      a->rec_pp = a->pp;
      a->rec_bits = malloc(a->bits_n);
      memcpy(a->rec_bits, a->bits, a->bits_n);
      a->rec_n = a->bits_n;
      memcpy(a->rec_sl, a->slices, sizeof(a->slices));
      a->rec_ns = a->nslices;
   }
   const int r = sunxi_dxva_hevc_decode(a->dec, &target, surfaces, NSURF, &a->pp, NULL, a->slices, a->nslices, a->bits,
                                        a->bits_n);
   CHECK(r == SUNXI_DXVA_OK, "picture POC %d: decode %d", g_cur_poc, r);
   CHECK(g_exp_at == g_exp_n, "picture POC %d: %u of %u slices reached the engine", g_cur_poc, g_exp_at, g_exp_n);
   /* where the application will look for it */
   const unsigned h = a->tex.res.height0 * 2 / (3 * NSURF);
   const uint64_t base = (uint64_t)a->tex.stride * h * 3 / 2 * a->cur_surface;
   if (a->main10) {
      for (int pl = 0; pl < 2; ++pl) {
         const uint8_t *s = g_bo[a->tex.handle].mem + base + (pl ? (uint64_t)a->tex.stride * h : 0u);
         for (unsigned c = 0; c < 4u; ++c) {
            uint16_t v;
            memcpy(&v, s + 2u * c, 2);
            const uint16_t want = P010Of(Tag(g_cur_poc), TwoBitTag(g_cur_poc, pl), c);
            CHECK(v == want, "POC %d %s sample %u in surface %d: 0x%04x, want 0x%04x", g_cur_poc,
                  pl ? "chroma" : "luma", c, a->cur_surface, v, want);
         }
      }
   } else {
      CHECK(Rd32(g_bo[a->tex.handle].mem + base) == Tag(g_cur_poc), "picture POC %d is not in surface %d", g_cur_poc,
            a->cur_surface);
      CHECK(Rd32(g_bo[a->tex.handle].mem + base + (uint64_t)a->tex.stride * h) == Tag(g_cur_poc),
            "chroma of POC %d is not in surface %d", g_cur_poc, a->cur_surface);
   }
   g_pictures_done++;
   a->pictures++;
   return r;
}

static void Slice(APP *a, const SECTION *sh, const NALU *nal)
{
   const int type = (int)Get(sh, "nal_unit_type", -1, 0);
   const int first = (int)Get(sh, "first_slice_segment_in_pic_flag", -1, 0);
   const int dependent = (int)Get(sh, "dependent_slice_segment_flag", -1, 0);
   const SECTION *ind = dependent ? a->last_indep : sh;
   if (!dependent)
      a->last_indep = sh;
   const int irap = type >= 16 && type <= 23;
   const int idr = type == 19 || type == 20;

   if (first) {
      DecodePicture(a);
      /* POC (8.3.1) */
      const int maxLsb = 1 << (Get(a->sps, "log2_max_pic_order_cnt_lsb_minus4", -1, 0) + 4);
      const int lsb = idr ? 0 : (int)Get(sh, "slice_pic_order_cnt_lsb", -1, 0);
      const int noRasl = irap && (idr || (type >= 16 && type <= 18) || a->first_pic);
      int msb = 0;
      if (!noRasl) {
         const int prevLsb = a->prev_tid0_poc & (maxLsb - 1), prevMsb = a->prev_tid0_poc - prevLsb;
         if (lsb < prevLsb && prevLsb - lsb >= maxLsb / 2)
            msb = prevMsb + maxLsb;
         else if (lsb > prevLsb && lsb - prevLsb > maxLsb / 2)
            msb = prevMsb - maxLsb;
         else
            msb = prevMsb;
      }
      const int poc = msb + lsb;
      const int tid = (int)Get(sh, "nuh_temporal_id_plus1", -1, 1) - 1;
      const int slnr = type <= 14 && (type & 1) == 0;
      if (tid == 0 && !(type >= 6 && type <= 9) && !slnr)
         a->prev_tid0_poc = poc;
      a->first_pic = 0;

      /* RPS (8.3.2) from the slice header (the streams signal it there) */
      a->nb = a->na = a->nl = 0;
      int foll[32], nf = 0;
      if (!idr) {
         CHECK(Get(sh, "short_term_ref_pic_set_sps_flag", -1, 0) == 0 && !Get(sh, "inter_ref_pic_set_prediction_flag", -1, 0),
               "test stream uses an SPS or predicted RPS (not modelled by this test)");
         const int neg = (int)Get(sh, "num_negative_pics", -1, 0), pos = (int)Get(sh, "num_positive_pics", -1, 0);
         int d = 0;
         for (int i = 0; i < neg; ++i) {
            d -= (int)Get(sh, "delta_poc_s0_minus1", i, 0) + 1;
            if (Get(sh, "used_by_curr_pic_s0_flag", i, 0))
               a->poc_before[a->nb++] = poc + d;
            else
               foll[nf++] = poc + d;
         }
         d = 0;
         for (int i = 0; i < pos; ++i) {
            d += (int)Get(sh, "delta_poc_s1_minus1", i, 0) + 1;
            if (Get(sh, "used_by_curr_pic_s1_flag", i, 0))
               a->poc_after[a->na++] = poc + d;
            else
               foll[nf++] = poc + d;
         }
      }
      /* DPB: keep what the RPS names */
      for (int i = 0; i < 16; ++i) {
         if (!a->dpb[i].used)
            continue;
         int keep = 0;
         for (int k = 0; k < a->nb; ++k) keep |= a->dpb[i].poc == a->poc_before[k];
         for (int k = 0; k < a->na; ++k) keep |= a->dpb[i].poc == a->poc_after[k];
         for (int k = 0; k < nf; ++k) keep |= a->dpb[i].poc == foll[k];
         if (!keep)
            a->dpb[i].used = 0;
      }
      /* a free surface, in a permuted order */
      int surf = -1;
      for (unsigned k = 0; k < NSURF && surf < 0; ++k) {
         const int s = (int)((a->perm + k * 7u) % NSURF);
         int busy = 0;
         for (int i = 0; i < 16; ++i)
            busy |= a->dpb[i].used && a->dpb[i].surface == s;
         if (!busy)
            surf = s;
      }
      a->perm += 5;
      a->cur_surface = surf;

      FillPp(a, &a->pp);
      a->pp.CurrPic.Index7Bits = (UCHAR)surf;
      a->pp.CurrPicOrderCntVal = poc;
      a->pp.IrapPicFlag = (UINT)irap;
      a->pp.IdrPicFlag = (UINT)idr;
      /* DPB entries in RefPicList, from the far end so that DPB index != surface */
      int idx = 0;
      for (int i = 15; i >= 0; --i) {
         if (!a->dpb[i].used || idx >= 15)
            continue;
         a->pp.RefPicList[idx].Index7Bits = (UCHAR)a->dpb[i].surface;
         a->pp.RefPicList[idx].AssociatedFlag = 0;
         a->pp.PicOrderCntValList[idx] = a->dpb[i].poc;
         for (int k = 0; k < a->nb; ++k)
            if (a->dpb[i].poc == a->poc_before[k])
               a->pp.RefPicSetStCurrBefore[k] = (UCHAR)idx;
         for (int k = 0; k < a->na; ++k)
            if (a->dpb[i].poc == a->poc_after[k])
               a->pp.RefPicSetStCurrAfter[k] = (UCHAR)idx;
         idx++;
      }
      /* wNumBitsForShortTermRPSInSlice: from the trace's positions */
      unsigned start = 0, end = 0;
      for (unsigned i = 0; i < sh->n; ++i) {
         if (!strcmp(sh->f[i].name, "short_term_ref_pic_set_sps_flag"))
            start = sh->f[i].pos + 1;
         else if (start && !end && !IsRps(sh->f[i].name))
            end = sh->f[i].pos;
      }
      a->pp.wNumBitsForShortTermRPSInSlice = (USHORT)(start && end ? end - start : 0);
      /* the current picture into the DPB */
      for (int i = 0; i < 16; ++i) {
         if (!a->dpb[i].used) {
            a->dpb[i].used = 1;
            a->dpb[i].poc = poc;
            a->dpb[i].surface = surf;
            break;
         }
      }
      a->pic_open = 1;
      a->bits_n = 0;
      a->nslices = 0;
      g_exp_n = 0;
   }
   if (!a->pic_open || a->nslices >= MAX_SLICES_PIC)
      return;

   /* the slice entry: a start code, then the NAL unit */
   if (a->bits_n + nal->n + 4 > a->bits_cap) {
      a->bits_cap = (a->bits_n + nal->n + 4) * 2;
      a->bits = realloc(a->bits, a->bits_cap);
   }
   DXVA_Slice_HEVC_Short *sl = &a->slices[a->nslices++];
   sl->BSNALunitDataLocation = (UINT)a->bits_n;
   sl->SliceBytesInBuffer = (UINT)(nal->n + 3);
   sl->wBadSliceChopping = 0;
   a->bits[a->bits_n++] = 0;
   a->bits[a->bits_n++] = 0;
   a->bits[a->bits_n++] = 1;
   memcpy(a->bits + a->bits_n, nal->p, nal->n);
   a->bits_n += nal->n;

   /* what the engine must get */
   EXPECT *x = &g_exp[g_exp_n++];
   memset(x, 0, sizeof(*x));
   const SECTION *p = a->pps;
   x->nal = nal->p;
   x->nal_bytes = nal->n;
   while (x->nal_bytes > 0 && nal->p[x->nal_bytes - 1] == 0)
      x->nal_bytes--;
   x->first = first;
   x->dependent = dependent;
   x->addr = Get(sh, "slice_segment_address", -1, 0);
   x->slice_type = Get(ind, "slice_type", -1, 2);
   x->qp_delta = Get(ind, "slice_qp_delta", -1, 0);
   x->cb = Get(ind, "slice_cb_qp_offset", -1, 0);
   x->cr = Get(ind, "slice_cr_qp_offset", -1, 0);
   x->sao_l = Get(ind, "slice_sao_luma_flag", -1, 0);
   x->sao_c = Get(ind, "slice_sao_chroma_flag", -1, 0);
   x->tmvp = Get(ind, "slice_temporal_mvp_enabled_flag", -1, 0);
   x->num_ref[0] = Has(ind, "num_ref_idx_l0_active_minus1", -1) ? Get(ind, "num_ref_idx_l0_active_minus1", -1, 0) + 1
                                                                : Get(p, "num_ref_idx_l0_default_active_minus1", -1, 0) + 1;
   x->num_ref[1] = Has(ind, "num_ref_idx_l1_active_minus1", -1) ? Get(ind, "num_ref_idx_l1_active_minus1", -1, 0) + 1
                                                                : Get(p, "num_ref_idx_l1_default_active_minus1", -1, 0) + 1;
   x->five = Get(ind, "five_minus_max_num_merge_cand", -1, 0);
   x->col_l0 = Get(ind, "collocated_from_l0_flag", -1, 1);
   x->col_idx = Get(ind, "collocated_ref_idx", -1, 0);
   x->cabac = Get(ind, "cabac_init_flag", -1, 0);
   x->mvd = Get(ind, "mvd_l1_zero_flag", -1, 0);
   if (Get(ind, "deblocking_filter_override_flag", -1, 0)) {
      x->dbk_dis = Get(ind, "slice_deblocking_filter_disabled_flag", -1, 0);
      x->beta = Get(ind, "slice_beta_offset_div2", -1, 0);
      x->tc = Get(ind, "slice_tc_offset_div2", -1, 0);
   } else {
      x->dbk_dis = Get(p, "pps_deblocking_filter_disabled_flag", -1, 0);
      x->beta = Get(p, "pps_beta_offset_div2", -1, 0);
      x->tc = Get(p, "pps_tc_offset_div2", -1, 0);
   }
   x->lf = Has(ind, "slice_loop_filter_across_slices_enabled_flag", -1)
              ? Get(ind, "slice_loop_filter_across_slices_enabled_flag", -1, 0)
              : Get(p, "pps_loop_filter_across_slices_enabled_flag", -1, 0);
   x->luma_denom = Get(ind, "luma_log2_weight_denom", -1, 0);
   x->chroma_denom = x->luma_denom + Get(ind, "delta_chroma_log2_weight_denom", -1, 0);
   for (int l = 0; l < 2; ++l) {
      for (int i = 0; i < 16; ++i) {
         x->dlw[l][i] = Get(ind, l ? "delta_luma_weight_l1" : "delta_luma_weight_l0", i, 0);
         x->lo[l][i] = Get(ind, l ? "luma_offset_l1" : "luma_offset_l0", i, 0);
      }
   }
   x->num_entry = (unsigned)Get(sh, "num_entry_point_offsets", -1, 0);
   for (unsigned i = 0; i < x->num_entry && i < 1024; ++i)
      x->entry[i] = (uint32_t)Get(sh, "entry_point_offset_minus1", (int)i, 0) + 1u;
   for (unsigned i = 0; i < sh->n; ++i)
      if (!strcmp(sh->f[i].name, "alignment_bit_equal_to_one") || !strcmp(sh->f[i].name, "alignment_bit_equal_to_zero"))
         x->header_bits = sh->f[i].pos + 1;
   /* reference lists by POC (8.3.4) */
   const int total = a->nb + a->na + a->nl;
   for (int l = 0; l < 2 && x->slice_type != 2; ++l) {
      const int num = (int)x->num_ref[l], n = num > total ? num : total;
      int temp[32], r = 0;
      while (r < n && total) {
         for (int i = 0; i < (l ? a->na : a->nb) && r < n; ++i) temp[r++] = l ? a->poc_after[i] : a->poc_before[i];
         for (int i = 0; i < (l ? a->nb : a->na) && r < n; ++i) temp[r++] = l ? a->poc_before[i] : a->poc_after[i];
      }
      const int mod = (int)Get(ind, l ? "ref_pic_list_modification_flag_l1" : "ref_pic_list_modification_flag_l0", -1, 0);
      for (int i = 0; i < num && i < 16; ++i)
         x->ref_poc[l][i] = temp[mod ? Get(ind, l ? "list_entry_l1" : "list_entry_l0", i, 0) : i];
   }
}

static int RunStream(const char *name, const MODE *mode, int strideMode)
{
   char path[512];
   snprintf(path, sizeof(path), "%s.trace", name);
   TRACE t;
   if (LoadTrace(path, &t)) {
      printf("cannot read %s\n", path);
      return -1;
   }
   snprintf(path, sizeof(path), "%s.hevc", name);
   FILE *fp = fopen(path, "rb");
   if (!fp) {
      printf("cannot read %s\n", path);
      FreeTrace(&t);
      return -1;
   }
   fseek(fp, 0, SEEK_END);
   const long len = ftell(fp);
   fseek(fp, 0, SEEK_SET);
   uint8_t *data = malloc((size_t)len);
   const size_t got = fread(data, 1, (size_t)len, fp);
   fclose(fp);
   CHECK(got == (size_t)len, "short read of %s", path);
   static NALU nals[8192];
   const unsigned nn = SplitNals(data, (size_t)len, nals, 8192);

   g_mode = *mode;
   g_pictures_done = 0;
   APP *a = calloc(1, sizeof(*a));
   a->first_pic = 1;
   const unsigned before = g_fail;

   /* parameter sets: the first SPS / PPS sections (the streams have one of each) */
   for (unsigned i = 0; i < t.n; ++i) {
      if (t.s[i].kind == 1 && !a->sps)
         a->sps = &t.s[i];
      if (t.s[i].kind == 2 && !a->pps)
         a->pps = &t.s[i];
   }
   const unsigned w = (unsigned)Get(a->sps, "pic_width_in_luma_samples", -1, 0);
   const unsigned h = (unsigned)Get(a->sps, "pic_height_in_luma_samples", -1, 0);
   g_entropy_sync = (int)Get(a->pps, "entropy_coding_sync_enabled_flag", -1, 0);
   /* Main 10: a P010 texture (16-bit samples); the decoder converts its own 8+2-bit pictures into it. */
   const bool main10 = Get(a->sps, "bit_depth_luma_minus8", -1, 0) == 2;
   a->main10 = main10;

   /* the texture array: rows of align64 (in place) or align16 + 8 (copy mode), slices of align16(h) rows */
   const unsigned rows = (h + 15u) & ~15u;
   const unsigned rowBytes = main10 ? w * 2u : w;
   a->tex.stride = strideMode == 0 ? (rowBytes + 63u) & ~63u : ((rowBytes + 15u) & ~15u) + 8u;
   a->tex.res.width0 = w;
   a->tex.res.height0 = rows * 3 / 2 * NSURF;
   a->tex.handle = NewBo((uint64_t)a->tex.stride * a->tex.res.height0,
                         mode->refuse_textures || mode->iommu ? 0 : SUNXI_GPU_BO_FLAG_CONTIGUOUS, 1);
   int rc = sunxi_dxva_hevc_create(w, h, main10, &a->dec);
   CHECK(rc == SUNXI_DXVA_OK, "create %ux%u: %d", w, h, rc);

   /* slices in stream order: the VCL NAL units and the slice sections pair up */
   unsigned si = 0;
   for (unsigned i = 0; i < nn && a->dec; ++i) {
      const int type = (nals[i].p[0] >> 1) & 0x3F;
      if (type > 31)
         continue;
      while (si < t.n && t.s[si].kind != 3)
         si++;
      if (si >= t.n)
         break;
      Slice(a, &t.s[si++], &nals[i]);
   }
   DecodePicture(a);

   /* fuzz: the recorded picture with bytes of its slices and fields of its parameters flipped */
   if (a->rec_bits && a->dec) {
      uint32_t seed = 12345u;
      uint8_t *b = malloc(a->rec_n);
      for (int it = 0; it < 300; ++it) {
         memcpy(b, a->rec_bits, a->rec_n);
         DXVA_PicParams_HEVC pp = a->rec_pp;
         for (int k = 0; k < 6; ++k) {
            seed = seed * 1103515245u + 12345u;
            b[(seed >> 8) % a->rec_n] ^= (uint8_t)(1u << ((seed >> 4) & 7));
         }
         seed = seed * 1103515245u + 12345u;
         ((uint8_t *)&pp)[(seed >> 8) % sizeof(pp)] ^= (uint8_t)(seed >> 3);
         DXVA_Slice_HEVC_Short sl[MAX_SLICES_PIC];
         memcpy(sl, a->rec_sl, sizeof(sl));
         if (it % 7 == 0) {
            seed = seed * 1103515245u + 12345u;
            sl[0].SliceBytesInBuffer += seed % 64;
         }
         sunxi_dxva_surface surfaces[NSURF];
         for (unsigned k = 0; k < NSURF; ++k) {
            surfaces[k].resource = &a->tex.res;
            surfaces[k].slice = k;
         }
         sunxi_dxva_surface target = { &a->tex.res, pp.CurrPic.Index7Bits % NSURF };
         g_exp_n = 0;                  /* the oracle has nothing to say: only no crash, no leak */
         g_quiet = 1;
         (void)sunxi_dxva_hevc_decode(a->dec, &target, surfaces, NSURF, &pp, NULL, sl, a->rec_ns, b, a->rec_n);
         g_quiet = 0;
      }
      free(b);
   }

   sunxi_dxva_hevc_destroy(a->dec);
   FreeBo(a->tex.handle);
   for (uint32_t i = 1; i < MAX_BOS; ++i)
      CHECK(!g_bo[i].used, "BO %u leaked", i);
   printf("%-60s %s%s: %u pictures, %s\n", name, main10 ? "Main 10, " : "",
          mode->window_full_after ? "IOVA window full" : mode->iommu ? "IOMMU" : mode->refuse_textures ? "copy mode (refused textures)" : strideMode ? "copy mode (stride not a multiple of 16)" : "in place",
          a->pictures, g_fail == before ? "ok" : "FAILED");
   free(a->bits);
   free(a->rec_bits);
   free(a);
   free(data);
   FreeTrace(&t);
   return 0;
}

static void ArgumentChecks(void)
{
   sunxi_dxva_hevc *dec = NULL;
   CHECK(sunxi_dxva_hevc_create(0, 16, false, &dec) == SUNXI_DXVA_UNSUPPORTED, "zero width");
   CHECK(sunxi_dxva_hevc_create(8200, 16, false, &dec) == SUNXI_DXVA_UNSUPPORTED, "too wide");
   CHECK(sunxi_dxva_hevc_create(64, 64, false, NULL) == SUNXI_DXVA_ERR, "no out pointer");
   CHECK(sunxi_dxva_hevc_available(), "HEVC reported");
   CHECK(sunxi_dxva_hevc_create(352, 288, false, &dec) == SUNXI_DXVA_OK, "create");
   DXVA_PicParams_HEVC pp;
   memset(&pp, 0, sizeof(pp));
   DXVA_Slice_HEVC_Short sl = { 0, 3, 0 };
   uint8_t bits[4] = { 0x02, 0x01, 0x80, 0 };
   sunxi_dxva_surface s = { NULL, 0 };
   CHECK(sunxi_dxva_hevc_decode(dec, &s, &s, 1, &pp, NULL, &sl, 1, bits, 3) == SUNXI_DXVA_ERR, "no resource");
   CHECK(sunxi_dxva_hevc_decode(dec, NULL, &s, 1, &pp, NULL, &sl, 1, bits, 3) == SUNXI_DXVA_ERR, "no target");
   TEX tex;
   memset(&tex, 0, sizeof(tex));
   tex.stride = 384;
   tex.res.width0 = 352;
   tex.res.height0 = 288 * 3 / 2;
   tex.handle = NewBo(384u * 432u, SUNXI_GPU_BO_FLAG_CONTIGUOUS, 1);
   sunxi_dxva_surface t = { &tex.res, 0 };
   pp.PicWidthInMinCbsY = 44;
   pp.PicHeightInMinCbsY = 36;
   pp.chroma_format_idc = 1;
   pp.bit_depth_luma_minus8 = 2;                /* luma 10, chroma 8 bits */
   pp.log2_diff_max_min_luma_coding_block_size = 3;
   for (int i = 0; i < 15; ++i) pp.RefPicList[i].bPicEntry = 0xFF;
   CHECK(sunxi_dxva_hevc_decode(dec, &t, &t, 1, &pp, NULL, &sl, 1, bits, 3) == SUNXI_DXVA_UNSUPPORTED, "mixed depths");
   pp.bit_depth_chroma_minus8 = 2;              /* a 10-bit picture for a Main decoder */
   CHECK(sunxi_dxva_hevc_decode(dec, &t, &t, 1, &pp, NULL, &sl, 1, bits, 3) == SUNXI_DXVA_UNSUPPORTED, "Main 10 picture, Main decoder");
   pp.bit_depth_luma_minus8 = pp.bit_depth_chroma_minus8 = 1;
   CHECK(sunxi_dxva_hevc_decode(dec, &t, &t, 1, &pp, NULL, &sl, 1, bits, 3) == SUNXI_DXVA_UNSUPPORTED, "9 bits");
   pp.bit_depth_luma_minus8 = pp.bit_depth_chroma_minus8 = 0;
   pp.tiles_enabled_flag = 1;
   pp.entropy_coding_sync_enabled_flag = 1;
   CHECK(sunxi_dxva_hevc_decode(dec, &t, &t, 1, &pp, NULL, &sl, 1, bits, 3) == SUNXI_DXVA_UNSUPPORTED, "tiles + WPP");
   pp.tiles_enabled_flag = 0;
   pp.entropy_coding_sync_enabled_flag = 0;
   pp.log2_diff_max_min_luma_coding_block_size = 0;     /* CTB 8 */
   CHECK(sunxi_dxva_hevc_decode(dec, &t, &t, 1, &pp, NULL, &sl, 1, bits, 3) == SUNXI_DXVA_UNSUPPORTED, "CTB 8");
   pp.log2_diff_max_min_luma_coding_block_size = 3;
   pp.RefPicList[0].bPicEntry = 0;                       /* the DPB names the current picture's surface */
   CHECK(sunxi_dxva_hevc_decode(dec, &t, &t, 1, &pp, NULL, &sl, 1, bits, 3) == SUNXI_DXVA_ERR, "DPB = current");
   pp.RefPicList[0].bPicEntry = 0xFF;
   pp.RefPicSetStCurrBefore[0] = 3;                      /* RPS names an empty DPB entry */
   memset(pp.RefPicSetStCurrAfter, 0xFF, 8);
   memset(pp.RefPicSetLtCurr, 0xFF, 8);
   memset(pp.RefPicSetStCurrBefore + 1, 0xFF, 7);
   CHECK(sunxi_dxva_hevc_decode(dec, &t, &t, 1, &pp, NULL, &sl, 1, bits, 3) == SUNXI_DXVA_ERR, "RPS empty entry");
   sunxi_dxva_hevc_destroy(dec);
   FreeBo(tex.handle);
}

int main(int argc, char **argv)
{
   g_verbose = getenv("SUNXI_TEST_VERBOSE") != NULL;
   ArgumentChecks();
   for (int i = 1; i < argc; ++i) {
      const MODE inPlace = { 0, 0, 0 }, copy = { 0, 1, 0 }, iommu = { 1, 0, 0 }, full = { 1, 0, 3 };
      RunStream(argv[i], &inPlace, 0);
      RunStream(argv[i], &copy, 0);
      RunStream(argv[i], &inPlace, 1);
      RunStream(argv[i], &iommu, 0);
      RunStream(argv[i], &full, 0);
   }
   printf("%u checks, %u failures\n", g_checks, g_fail);
   return g_fail ? 1 : 0;
}
