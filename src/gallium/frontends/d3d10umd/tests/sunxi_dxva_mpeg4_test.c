/* SPDX-License-Identifier: MIT */
/*
 * Host test of sunxi_dxva_mpeg4.c (Linux). From src/gallium/frontends/d3d10umd:
 *
 *   W=../../../../../..; VE=$W/drivers/multimedia/sunxi_cedar_ve; S=$W/out/dxva-test-streams
 *   cc -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
 *      -Wall -Wextra -Itests/dxva_host -I. -I../../.. -I$VE -o sunxi_dxva_mpeg4_test \
 *      tests/sunxi_dxva_mpeg4_test.c sunxi_dxva_mpeg4.c sunxi_mpeg4_parse.c $VE/ve_hw_mpeg4.c
 *   ./sunxi_dxva_mpeg4_test $S/mpeg4-sp.m4v $S/mpeg4-asp.m4v $S/xvid-asp.m4v $S/xvid-gmc.m4v \
 *      $S/h263-cif.h263 $S/flv1-qvga.flv
 *
 * The test is the MFT: it parses with sunxi_mpeg4_parse.c (checked against
 * libavcodec by sunxi_mpeg4_parse_test.c), keeps the references of decode
 * order (I / P: the newest is the forward reference; B: the older is the
 * forward one, the newer the backward one) on permuted surfaces and calls
 * sunxi_dxva_mpeg4_decode. The fake kernel resolves BO offsets as
 * gpu_accel_clients.cxx does and runs the real SunxiVeHwMpeg4CheckPacket /
 * _PacketFits; the fake engine checks for every packet: the parameters
 * against the parsed picture, the packet (start bit, first MB, count,
 * quantiser) in order and covering the picture, the bitstream being the
 * VOP, the aux buffers at the same place for the whole stream and of the
 * right sizes, the references by tags written into each decoded picture,
 * and no backward reference outside B-VOPs. Modes: in place, refused
 * textures (copy mode), stride not a multiple of 16, IOMMU, IOVA window
 * full; then a fixed-seed fuzz of the parsed pictures.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_dxva_mpeg4.h"
#include "ve_hw.h"
#include "imagination/vulkan/winsys/wddm/gpu/sunxi_gpu_uapi.h"
#include "util/sunxi_trace.h"
#include "pipe/p_state.h"

static unsigned g_fail, g_checks;
static int g_verbose, g_quiet;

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

/* ---- fake sunxi_gpu (as tests/sunxi_dxva_hevc_test.c) ---- */

#define MAX_BOS 1024

typedef struct {
   int used;
   uint8_t *mem;
   uint64_t bytes;
   uint64_t addr;
   int scattered;
} FBO;

static FBO g_bo[MAX_BOS];
static uint64_t g_next_addr = 0x40000000ull;

typedef struct {
   int iommu, refuse_textures, window_full_after;
} MODE;

static MODE g_mode;
static int g_dxva;   /* 1: the D3D11 MPEG4PT2 path, one slice a packet; 2: one slice for the VOP */
static unsigned g_pictures_done;

static uint32_t NewBo(uint64_t bytes, uint32_t flags)
{
   for (uint32_t h = 1; h < MAX_BOS; ++h) {
      if (g_bo[h].used)
         continue;
      FBO *b = &g_bo[h];
      b->used = 1;
      b->bytes = bytes;
      b->mem = calloc(1, (size_t)bytes);
      b->scattered = !(flags & SUNXI_GPU_BO_FLAG_CONTIGUOUS);
      /* Keep IOVAs low. Ordinary physical allocations live above the
       * MPEG-4 auxiliary limit, as observed with VE translation off. */
      const int low = (flags & SUNXI_GPU_BO_FLAG_BELOW_2G) != 0;
      CHECK(!low || (!b->scattered && (flags & SUNXI_GPU_BO_FLAG_BELOW_4G)), "bad low BO flags");
      b->addr = low || b->scattered ? g_next_addr : g_next_addr + 0x40000000ull;
      g_next_addr += (bytes + 0xFFFFFull) & ~0xFFFFFull;
      if (g_next_addr > 0x70000000ull)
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

void *pvr_native_os_bo_map(uint32_t handle) { return handle < MAX_BOS && g_bo[handle].used ? g_bo[handle].mem : NULL; }
void pvr_native_os_sync_map(void *addr) { (void)addr; }
int pvr_native_os_munmap(void *addr, size_t length) { (void)addr; (void)length; return 0; }

static uint32_t Rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static void Wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static uint32_t Tag(int n) { return 0x4D340000u ^ (uint32_t)(n & 0xFFFF); }

static int Resolve(uint32_t h, uint64_t off, uint64_t *addr, uint64_t *avail, int *refused)
{
   if (!h || h >= MAX_BOS || !g_bo[h].used)
      return -1;
   const FBO *b = &g_bo[h];
   if (b->scattered && (!g_mode.iommu ||
                        (g_mode.window_full_after && g_pictures_done >= (unsigned)g_mode.window_full_after))) {
      *refused = 1;
      return -1;
   }
   if (off > b->bytes)
      return -1;
   *addr = b->addr + off;
   *avail = b->bytes - off;
   return 0;
}

static uint8_t *Mem(uint32_t h, uint64_t addr) { return g_bo[h].mem + (addr - g_bo[h].addr); }

/* What the picture being decoded must look like. */
typedef struct {
   const sunxi_mpeg4_picture *pic;
   const uint8_t *vop;
   int fwd_tag, bwd_tag;        /* -1: none */
   int cur_tag;
   unsigned next_packet;
   uint64_t aux_addr[3];        /* of the stream: 0 until the first packet */
   uint32_t aux_bo;
} EXPECT;

static EXPECT g_exp;

static int32_t EscVeMpeg4(SUNXI_GPU_ESC_ACCEL_VE_MPEG4 *r, uint32_t size)
{
   if (size < sizeof(*r) + sizeof(SUNXI_VE_MPEG4_DESC) || r->desc_abi != SUNXI_VE_MPEG4_DESC_ABI ||
       r->desc_bytes != sizeof(SUNXI_VE_MPEG4_DESC))
      return (int32_t)0xC0000059u;
   SUNXI_VE_MPEG4_DESC d;
   memcpy(&d, r + 1, sizeof(d));
   SUNXI_VE_MPEG4_EXTENTS e;
   memset(&e, 0, sizeof(e));
   r->check = r->fits = r->irq_status = r->decoded_mbs = 0;
   int refused = 0, bad = 0;
   SUNXI_VE_MPEG4_PARAMS *p = &d.Mpeg4;
   bad |= Resolve(r->bitstream_bo, d.BitstreamPhys, &d.BitstreamPhys, &e.Bitstream, &refused);
   bad |= Resolve(r->aux_bo, p->MbInfoPhys, &p->MbInfoPhys, &e.MbInfo, &refused);
   bad |= Resolve(r->aux_bo, p->DcAcPhys, &p->DcAcPhys, &e.DcAc, &refused);
   bad |= Resolve(r->aux_bo, p->NotCodedPhys, &p->NotCodedPhys, &e.NotCoded, &refused);
   for (unsigned i = 0; i < 3; ++i) {
      SUNXI_VE_MPEG12_FRAME *f = &p->Frames[i];
      if (!r->picture_bo[i]) {
         memset(f, 0, sizeof(*f));
         continue;
      }
      bad |= Resolve(r->picture_bo[i], f->LumaPhys, &f->LumaPhys, &e.Frames[i].Luma, &refused);
      bad |= Resolve(r->picture_bo[i], f->ChromaPhys, &f->ChromaPhys, &e.Frames[i].Chroma, &refused);
   }
   if (refused)
      return (int32_t)0xC0000010u;
   CHECK(!bad, "a BO offset outside its BO");
   if (bad)
      return (int32_t)0xC0000023u;
   CHECK(g_bo[r->aux_bo].addr + g_bo[r->aux_bo].bytes <= SUNXI_VE_MPEG4_AUX_LIMIT,
         "aux crosses the 31-bit boundary");
   CHECK(g_bo[r->bitstream_bo].scattered || g_bo[r->bitstream_bo].addr >= SUNXI_VE_MPEG4_AUX_LIMIT,
         "bitstream needlessly constrained to low memory");
   r->check = (uint32_t)SunxiVeHwMpeg4CheckPacket(&d);
   CHECK(r->check == 0, "packet refused by the engine check: %u", r->check);
   if (r->check)
      return 0;
   r->fits = SunxiVeHwMpeg4PacketFits(&d, &e);
   CHECK(r->fits, "packet does not fit its buffers");
   if (!r->fits)
      return 0;

   const sunxi_mpeg4_picture *x = g_exp.pic;
   const unsigned k = g_exp.next_packet++;
   CHECK(k < x->packet_count, "more packets than the picture has");
   if (k >= x->packet_count)
      return 0;
   const sunxi_mpeg4_packet *pk = &x->packets[k];
   CHECK(d.StartBit == pk->start_bit && d.FirstMb == pk->first_mb && d.MbCount == pk->mb_count &&
            d.Quantizer == pk->quantizer,
         "packet %u: bit %u MB %u+%u q %u, want bit %u MB %u+%u q %u", k, d.StartBit, d.FirstMb, d.MbCount, d.Quantizer,
         pk->start_bit, pk->first_mb, pk->mb_count, pk->quantizer);
   /* the parameters: the parsed ones but for the addresses */
   SUNXI_VE_MPEG4_PARAMS a = *p, b = x->v;
   memset(a.Frames, 0, sizeof(a.Frames));
   a.MbInfoPhys = a.DcAcPhys = a.NotCodedPhys = 0;
   memset(b.Frames, 0, sizeof(b.Frames));
   b.MbInfoPhys = b.DcAcPhys = b.NotCodedPhys = 0;
   CHECK(!memcmp(&a, &b, sizeof(a)), "packet %u: parameters differ from the parsed picture", k);
   CHECK(d.BitstreamBytes == x->bytes && !memcmp(Mem(r->bitstream_bo, d.BitstreamPhys), g_exp.vop, x->bytes),
         "bitstream (%u bytes, want %u)", d.BitstreamBytes, x->bytes);
   /* aux: one place for the stream, the three apart and of their sizes */
   const SUNXI_VE_MPEG4_AUX_SIZES need = SunxiVeHwMpeg4AuxBytes(p->WidthInMbs, p->HeightInMbs);
   CHECK(p->DcAcPhys >= p->MbInfoPhys + need.MbInfo && p->NotCodedPhys >= p->DcAcPhys + need.DcAc, "aux buffers overlap");
   if (g_exp.aux_bo == 0 || g_exp.aux_bo != r->aux_bo) {
      g_exp.aux_bo = r->aux_bo;
      g_exp.aux_addr[0] = p->MbInfoPhys;
      g_exp.aux_addr[1] = p->DcAcPhys;
      g_exp.aux_addr[2] = p->NotCodedPhys;
   }
   CHECK(g_exp.aux_addr[0] == p->MbInfoPhys && g_exp.aux_addr[1] == p->DcAcPhys && g_exp.aux_addr[2] == p->NotCodedPhys,
         "aux buffers moved within a stream");
   if (g_exp.fwd_tag >= 0) {
      CHECK(r->picture_bo[1] && Rd32(Mem(r->picture_bo[1], p->Frames[1].LumaPhys)) == Tag(g_exp.fwd_tag) &&
               Rd32(Mem(r->picture_bo[1], p->Frames[1].ChromaPhys)) == Tag(g_exp.fwd_tag),
            "forward reference is not picture %d", g_exp.fwd_tag);
   } else {
      CHECK(r->picture_bo[1] == 0, "an I picture names a forward reference");
   }
   if (g_exp.bwd_tag >= 0) {
      CHECK(r->picture_bo[2] && Rd32(Mem(r->picture_bo[2], p->Frames[2].LumaPhys)) == Tag(g_exp.bwd_tag),
            "backward reference is not picture %d", g_exp.bwd_tag);
   } else {
      CHECK(r->picture_bo[2] == 0, "a non-B picture names a backward reference");
   }
   if (k + 1 == x->packet_count) {   /* the picture is complete */
      Wr32(Mem(r->picture_bo[0], p->Frames[0].LumaPhys), Tag(g_exp.cur_tag));
      Wr32(Mem(r->picture_bo[0], p->Frames[0].ChromaPhys), Tag(g_exp.cur_tag));
   }
   r->irq_status = SUNXI_VE_MPEG_STAT_SUCCESS;
   r->decoded_mbs = d.MbCount;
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
      q->ve_codecs = 0x1F;
      q->ve_flags = g_mode.iommu ? SUNXI_GPU_ACCEL_VE_FLAG_IOMMU : 0;
      return 0;
   }
   case SunxiGpuEscBoCreate: {
      SUNXI_GPU_ESC_BO_CREATE *c = data;
      c->bo_handle = NewBo(c->size_bytes, c->flags);
      if (c->bo_handle) c->phys_addr = g_bo[c->bo_handle].addr;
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
   case SunxiGpuEscAccelVeMpeg4:
      return EscVeMpeg4(data, size);
   default:
      return (int32_t)0xC00000BBu;
   }
}

/* ---- the application (an MFT) ---- */

#define NSURF 8

static uint8_t *Load(const char *path, size_t *n)
{
   FILE *f = fopen(path, "rb");
   if (!f)
      return NULL;
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint8_t *d = malloc((size_t)sz + 8);
   if (fread(d, 1, (size_t)sz, f) != (size_t)sz) {
      fclose(f);
      free(d);
      return NULL;
   }
   fclose(f);
   *n = (size_t)sz;
   return d;
}

typedef struct {
   sunxi_mpeg4_parser parser;
   sunxi_mpeg4_picture pic;
   sunxi_dxva_mpeg4 *dec;
   TEX tex;
   sunxi_dxva_surface surf[NSURF];
   int ref_surf[2], ref_tag[2];   /* older, newer */
   int pictures, packets;
   unsigned perm;
   int strideMode;
   const MODE *mode;
} APP;

typedef struct {
   uint64_t base;
} SURF;

/* Where surface i starts in the texture (the slice layout of Resource.cpp). */
static bool SurfaceInfoForTest(const APP *a, unsigned i, SURF *s)
{
   const uint64_t h = (uint64_t)a->tex.res.height0 * 2u / (3u * NSURF);
   s->base = (uint64_t)a->tex.stride * h * 3u / 2u * i;
   return true;
}

static void Fuzz(APP *a, const uint8_t *vop, unsigned cur, int f, int b)
{
   g_quiet = 1;
   static unsigned seed = 77;
   for (int round = 0; round < 3; ++round) {
      sunxi_mpeg4_picture *m = malloc(sizeof(*m));
      memcpy(m, &a->pic, sizeof(*m));
      seed = seed * 1103515245u + 12345u;
      uint8_t *raw = (uint8_t *)&m->v;
      raw[(seed >> 8) % sizeof(m->v)] ^= (uint8_t)(1u << ((seed >> 4) & 7));
      if (seed & 1)
         m->packets[(seed >> 12) % m->packet_count].mb_count += (uint16_t)((seed >> 16) % 7);
      if (seed & 2)
         m->packets[(seed >> 14) % m->packet_count].start_bit += (seed >> 18) % 100000;
      if ((seed & 12) == 4)
         m->packet_count = SUNXI_MPEG4_MAX_PACKETS + 1;
      if ((seed & 48) == 16)
         m->bytes = (uint32_t)((seed >> 6) % (a->pic.bytes + 1u));   /* the VOP holds pic->bytes */
      g_exp.pic = m;
      g_exp.next_packet = 0;
      (void)sunxi_dxva_mpeg4_decode(a->dec, a->surf, NSURF, cur, f >= 0 ? (unsigned)f : SUNXI_DXVA_MPEG4_NONE,
                                    b >= 0 ? (unsigned)b : SUNXI_DXVA_MPEG4_NONE, m,
                                    vop);
      free(m);
   }
   g_quiet = 0;
   g_exp.aux_bo = 0;   /* a fuzzed size reconfigures the stream: new aux buffers are fine */
}

/* The D3D11 application: the parsed picture as DXVA_PicParams_MPEG4_PART2 and DXVA_SliceInfo entries. */
static int DecodeDxva(APP *a, const sunxi_mpeg4_picture *pic, const uint8_t *vop, unsigned cur, int f, int b)
{
   const SUNXI_VE_MPEG4_PARAMS *v = &pic->v;
   SUNXI_DXVA_PicParams_MPEG4_PART2 pp;
   memset(&pp, 0, sizeof(pp));
   pp.short_video_header = v->ShortVideoHeader;
   pp.vop_coding_type = v->VopCodingType;
   pp.vop_quant = pic->packets[0].quantizer;
   pp.wDecodedPictureIndex = (USHORT)cur;
   pp.wDeblockedPictureIndex = 0xFFFF;
   pp.wForwardRefPictureIndex = f >= 0 ? (USHORT)f : 0xFFFF;
   pp.wBackwardRefPictureIndex = b >= 0 ? (USHORT)b : 0xFFFF;
   pp.vop_time_increment_resolution = (USHORT)a->parser.time_res;
   pp.TRB[0] = v->Trb;
   pp.TRD[0] = v->Trd;
   pp.TRB[1] = v->TrbField / 2u;
   pp.TRD[1] = v->TrdField / 2u;
   pp.wPicFlagBitFields = (USHORT)((v->Interlaced << 2) | (v->QuantType << 3) | (v->QuarterSample << 4) |
                                   (v->ResyncMarkerDisable << 5) | (1u << 9) | (v->RoundingType << 10) |
                                   (v->IntraDcVlcThr << 11) | (v->TopFieldFirst << 14) | (v->AlternateVerticalScan << 15));
   pp.vop_width = (USHORT)pic->width;
   pp.vop_height = (USHORT)pic->height;
   pp.wSpriteBitFields = (USHORT)(a->parser.sprite_enable | (a->parser.warping_points << 2) | (a->parser.warping_accuracy << 8));
   pp.wFcodeBitFields = (UCHAR)(v->FcodeForward | (v->FcodeBackward << 3));
   pp.StatusReportFeedbackNumber = (USHORT)(a->pictures + 1);
   if (v->ShortVideoHeader)   /* the sunxi extension for baseline H.263 / FLV1 */
      pp.Reserved16BitsA = (USHORT)((v->H263Umv ? SUNXI_DXVA_MPEG4_EXT_H263_UMV : 0u) | (v->H263Pmv ? SUNXI_DXVA_MPEG4_EXT_H263_PMV : 0u) |
                                    (v->SorensonEscape ? SUNXI_DXVA_MPEG4_EXT_SORENSON_ESC : 0u));
   /* the matrices: sent with the first picture only, so the back end must keep them */
   DXVA_QmatrixData qm;
   memset(&qm, 0, sizeof(qm));
   qm.bNewQmatrix[0] = qm.bNewQmatrix[1] = 1;
   for (int i = 0; i < 64; ++i) {
      qm.Qmatrix[0][i] = a->parser.intra[i];
      qm.Qmatrix[1][i] = a->parser.nonintra[i];
   }
   static DXVA_SliceInfo sl[SUNXI_MPEG4_MAX_PACKETS];
   const unsigned n = g_dxva == 2 ? 1u : pic->packet_count;
   for (unsigned k = 0; k < n; ++k) {
      const sunxi_mpeg4_packet *pk = &pic->packets[k];
      memset(&sl[k], 0, sizeof(sl[k]));
      sl[k].wHorizontalPosition = (WORD)(pk->first_mb % v->WidthInMbs);
      sl[k].wVerticalPosition = (WORD)(pk->first_mb / v->WidthInMbs);
      sl[k].dwSliceDataLocation = pk->start_bit / 8u;
      sl[k].wMBbitOffset = (WORD)(pk->start_bit % 8u);
      sl[k].wNumberMBsInSlice = (a->pictures & 1) ? 0 : pk->mb_count;   /* odd pictures: from the positions */
      sl[k].wQuantizerScaleCode = pk->quantizer;
      sl[k].dwSliceBitsInBuffer = pic->bytes * 8u - pk->start_bit;
   }
   return sunxi_dxva_mpeg4_decode_dxva(a->dec, a->surf, NSURF, &pp, a->pictures == 0 ? &qm : NULL, sl, n,
                                       vop, pic->bytes);
}

static void Decode(APP *a, const uint8_t *chunk)
{
   const sunxi_mpeg4_picture *pic = &a->pic;
   if (!a->dec) {
      a->tex.stride = a->strideMode ? ((pic->width + 15) & ~15u) + 8u : (pic->width + 63) & ~63u;
      const unsigned rows = (pic->height + 31) & ~31u;
      a->tex.res.width0 = pic->width;
      a->tex.res.height0 = rows * 3 / 2 * NSURF;
      a->tex.handle = NewBo((uint64_t)a->tex.stride * a->tex.res.height0,
                            a->mode->refuse_textures || a->mode->iommu ? 0 : SUNXI_GPU_BO_FLAG_CONTIGUOUS);
      for (unsigned i = 0; i < NSURF; ++i) {
         a->surf[i].resource = &a->tex.res;
         a->surf[i].slice = i;
      }
      const int rc = sunxi_dxva_mpeg4_create(pic->width, pic->height, &a->dec);
      CHECK(rc == SUNXI_DXVA_OK, "create: %d", rc);
      if (rc)
         return;
   }
   if (!pic->coded) {
      CHECK(sunxi_dxva_mpeg4_decode(a->dec, a->surf, NSURF, 0, 0, 0, pic, chunk + pic->offset) == SUNXI_DXVA_OK,
            "N-VOP");
      return;
   }
   const bool isB = pic->v.VopCodingType == SUNXI_VE_MPEG4_VOP_B;
   /* a surface no reference holds, permuted */
   unsigned cur = 0;
   for (unsigned t = 0; t < NSURF; ++t) {
      cur = (a->perm + t * 3u) % NSURF;
      if ((int)cur != a->ref_surf[0] && (int)cur != a->ref_surf[1])
         break;
   }
   a->perm += 5;
   int f = -1, b = -1;
   g_exp.fwd_tag = g_exp.bwd_tag = -1;
   if (pic->v.VopCodingType != SUNXI_VE_MPEG4_VOP_I) {
      const int idx = isB ? 0 : 1;
      f = a->ref_surf[idx];
      g_exp.fwd_tag = a->ref_tag[idx];
   }
   if (isB) {
      b = a->ref_surf[1];
      g_exp.bwd_tag = a->ref_tag[1];
   }
   g_exp.pic = pic;
   g_exp.vop = chunk + pic->offset;
   g_exp.cur_tag = a->pictures;
   g_exp.next_packet = 0;
   int rc;
   if (g_dxva)
      rc = DecodeDxva(a, pic, chunk + pic->offset, cur, f, b);
   else
      rc = sunxi_dxva_mpeg4_decode(a->dec, a->surf, NSURF, cur, f >= 0 ? (unsigned)f : SUNXI_DXVA_MPEG4_NONE,
                                   b >= 0 ? (unsigned)b : SUNXI_DXVA_MPEG4_NONE, pic, chunk + pic->offset);
   CHECK(rc == SUNXI_DXVA_OK, "picture %d: decode %d", a->pictures, rc);
   CHECK(g_exp.next_packet == pic->packet_count, "picture %d: %u of %u packets", a->pictures, g_exp.next_packet,
         pic->packet_count);
   /* the picture in its texture: the tag, also in copy mode */
   SURF s;
   if (rc == 0 && SurfaceInfoForTest(a, cur, &s))
      CHECK(Rd32(g_bo[a->tex.handle].mem + s.base) == Tag(a->pictures), "picture %d not in its surface", a->pictures);
   a->packets += (int)pic->packet_count;
   if (a->pictures % 7 == 3)
      Fuzz(a, chunk + pic->offset, cur, f, b);
   if (!isB && pic->reference) {
      a->ref_surf[0] = a->ref_surf[1];
      a->ref_tag[0] = a->ref_tag[1];
      a->ref_surf[1] = (int)cur;
      a->ref_tag[1] = a->pictures;
   }
   a->pictures++;
   g_pictures_done++;
}

static void RunStream(const char *path, const MODE *mode, int strideMode)
{
   size_t n = 0;
   uint8_t *d = Load(path, &n);
   CHECK(d != NULL, "cannot read %s", path);
   if (!d)
      return;
   g_mode = *mode;
   g_pictures_done = 0;
   memset(&g_exp, 0, sizeof(g_exp));
   const unsigned before = g_fail;
   const bool flv = strstr(path, ".flv") != NULL, h263 = strstr(path, ".h263") != NULL;
   APP *a = calloc(1, sizeof(*a));
   a->mode = mode;
   a->strideMode = strideMode;
   a->ref_surf[0] = a->ref_surf[1] = -1;
   a->ref_tag[0] = a->ref_tag[1] = -1;
   sunxi_mpeg4_parser_init(&a->parser, flv ? SUNXI_MPEG4_STREAM_FLV1 : h263 ? SUNXI_MPEG4_STREAM_H263 : SUNXI_MPEG4_STREAM_MPEG4, -1);
   size_t at = flv ? 13 : 0;
   while (at < n) {
      const uint8_t *chunk = d + at;
      size_t avail = n - at, used = 0;
      if (flv) {
         if (avail < 11)
            break;
         const size_t size = (size_t)chunk[1] << 16 | (size_t)chunk[2] << 8 | chunk[3];
         if (11 + size + 4 > avail)
            break;
         at += 11 + size + 4;
         if (chunk[0] != 9 || size < 2)
            continue;
         chunk += 12;
         avail = size - 1;
      }
      const int rc = sunxi_mpeg4_parse_picture(&a->parser, chunk, avail, &used, &a->pic);
      if (!flv)
         at += used ? used : avail;
      if (rc == 1)
         continue;
      CHECK(rc == SUNXI_DXVA_OK, "%s: parse %d", path, rc);
      if (rc)
         break;
      Decode(a, chunk);
   }
   sunxi_dxva_mpeg4_destroy(a->dec);
   FreeBo(a->tex.handle);
   for (uint32_t h = 1; h < MAX_BOS; ++h)
      CHECK(!g_bo[h].used, "BO %u leaked", h);
   const char *slash = strrchr(path, '/');
   printf("%-16s %-5s %-42s %3d pictures %4d packets, %s\n", slash ? slash + 1 : path,
          g_dxva == 1 ? "DXVA" : g_dxva == 2 ? "DXVA1" : "",
          mode->window_full_after ? "IOVA window full" : mode->iommu ? "IOMMU"
          : mode->refuse_textures ? "copy mode (refused textures)" : strideMode ? "copy mode (stride not a multiple of 16)" : "in place",
          a->pictures, a->packets, g_fail == before ? "ok" : "FAILED");
   free(a);
   free(d);
}

static void ArgumentChecks(void)
{
   sunxi_dxva_mpeg4 *dec = NULL;
   CHECK(sunxi_dxva_mpeg4_create(4080, 16, &dec) == SUNXI_DXVA_UNSUPPORTED, "too wide");
   CHECK(sunxi_dxva_mpeg4_available(), "MPEG-4 reported");
   CHECK(sunxi_dxva_mpeg4_create(352, 288, &dec) == SUNXI_DXVA_OK, "create");
   TEX tex;
   memset(&tex, 0, sizeof(tex));
   tex.stride = 384;
   tex.res.width0 = 352;
   tex.res.height0 = 288 * 3 / 2 * 2;
   tex.handle = NewBo(384u * tex.res.height0, SUNXI_GPU_BO_FLAG_CONTIGUOUS);
   sunxi_dxva_surface s[2] = { { &tex.res, 0 }, { &tex.res, 1 } };
   sunxi_mpeg4_picture *pic = calloc(1, sizeof(*pic));
   uint8_t bits[64] = { 0, 0, 1, 0xB6 };
   pic->coded = true;
   pic->width = 352; pic->height = 288; pic->bytes = 64; pic->packet_count = 1;
   pic->v.WidthInMbs = 22; pic->v.HeightInMbs = 18; pic->v.BoundaryWidth = 352; pic->v.BoundaryHeight = 288;
   pic->packets[0].start_bit = 40; pic->packets[0].mb_count = 396; pic->packets[0].quantizer = 4;
   pic->v.VopCodingType = SUNXI_VE_MPEG4_VOP_P; pic->v.FcodeForward = 1;
   CHECK(sunxi_dxva_mpeg4_decode(dec, s, 2, 0, SUNXI_DXVA_MPEG4_NONE, SUNXI_DXVA_MPEG4_NONE, pic, bits) == SUNXI_DXVA_ERR, "P without forward");
   CHECK(sunxi_dxva_mpeg4_decode(dec, s, 2, 0, 0, SUNXI_DXVA_MPEG4_NONE, pic, bits) == SUNXI_DXVA_ERR, "forward = current");
   pic->v.VopCodingType = SUNXI_VE_MPEG4_VOP_B; pic->v.FcodeBackward = 1;
   CHECK(sunxi_dxva_mpeg4_decode(dec, s, 2, 0, 1, SUNXI_DXVA_MPEG4_NONE, pic, bits) == SUNXI_DXVA_ERR, "B without backward");
   pic->width = 704;
   CHECK(sunxi_dxva_mpeg4_decode(dec, s, 2, 0, 1, 1, pic, bits) == SUNXI_DXVA_UNSUPPORTED, "larger than the decoder");
   pic->width = 352;
   pic->packet_count = 0;
   CHECK(sunxi_dxva_mpeg4_decode(dec, s, 2, 0, 1, 1, pic, bits) == SUNXI_DXVA_ERR, "no packets");
   pic->coded = false;
   CHECK(sunxi_dxva_mpeg4_decode(dec, s, 2, 0, 1, 1, pic, bits) == SUNXI_DXVA_OK, "N-VOP");
   free(pic);
   sunxi_dxva_mpeg4_destroy(dec);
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
      /* the D3D11 MPEG4PT2 path; H.263 (GOBs) only with one slice a GOB: the UMD does not split a
       * short-header picture (MPEG-4 VOPs: resync markers; FLV1: one packet anyway) */
      const int dxvaModes = strstr(argv[i], ".h263") ? 1 : 2;
      for (g_dxva = 1; g_dxva <= dxvaModes; ++g_dxva) {
         RunStream(argv[i], &inPlace, 0);
         RunStream(argv[i], &copy, 0);
         RunStream(argv[i], &iommu, 0);
      }
      g_dxva = 0;
   }
   printf("%u checks, %u failures\n", g_checks, g_fail);
   return g_fail ? 1 : 0;
}
