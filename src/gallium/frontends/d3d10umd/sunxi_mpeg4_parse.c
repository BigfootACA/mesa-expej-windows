/*
 * sunxi_mpeg4_parse.c: MPEG-4 Part 2 / short header / H.263 / FLV1 header
 * parser for the A733 MPEG engine. Contract: sunxi_mpeg4_parse.h.
 *
 * Written from ISO/IEC 14496-2 (6.2 syntax, 6.3 semantics), ITU-T H.263
 * (5.1, 5.2) and the FLV1 picture header as libavcodec's flvdec.c reads it;
 * the time / direct-mode distance rules follow 14496-2 6.3.5 and 7.6.9.5
 * the way libavcodec's mpeg4videodec.c applies them (the field distances of
 * interlaced B-VOPs in particular), so the engine sees what that decoder
 * computes. The quarter-pel rounding family and the boundary size follow
 * the vendor library (out/ref/ve-notes/mpeg4-a733-programming.md §2.1).
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#include <stdio.h>
#include <string.h>

#include "sunxi_mpeg4_parse.h"
#include "sunxi_dxva_h264.h"   /* SUNXI_DXVA_* */

#define NO_PICTURE 1

/* 14496-2 Table 6-? default matrices (as libavcodec's mpeg4data.h), raster order. */
static const uint8_t kDefIntra[64] = {
   8,  17, 18, 19, 21, 23, 25, 27, 17, 18, 19, 21, 23, 25, 27, 28, 20, 21, 22, 23, 24, 26, 28, 30, 21, 22, 23, 24, 26, 28, 30, 32,
   22, 23, 24, 26, 28, 30, 32, 35, 23, 24, 26, 28, 30, 32, 35, 38, 25, 26, 28, 30, 32, 35, 38, 41, 27, 28, 30, 32, 35, 38, 41, 45 };
static const uint8_t kDefNonIntra[64] = {
   16, 17, 18, 19, 20, 21, 22, 23, 17, 18, 19, 20, 21, 22, 23, 24, 18, 19, 20, 21, 22, 23, 24, 25, 19, 20, 21, 22, 23, 24, 26, 27,
   20, 21, 22, 23, 25, 26, 27, 28, 21, 22, 23, 24, 26, 27, 28, 30, 22, 23, 24, 26, 27, 28, 30, 31, 23, 24, 25, 27, 28, 30, 31, 33 };
/* Zigzag scan position -> raster position. */
static const uint8_t kZigzag[64] = {
   0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
   35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63 };

/* ---- bit reader --------------------------------------------------------------------------- */

typedef struct {
   const uint8_t *p;
   size_t bits;     /* readable bits */
   size_t pos;
   bool over;       /* read past the end */
} BR;

static void BrInit(BR *b, const uint8_t *p, size_t bytes, size_t bitPos)
{
   b->p = p;
   b->bits = bytes * 8u;
   b->pos = bitPos;
   b->over = bitPos > b->bits;
}

static uint32_t BitAt(const BR *b, size_t pos)
{
   return pos < b->bits ? (b->p[pos >> 3] >> (7u - (pos & 7u))) & 1u : 0u;
}

static uint32_t Peek(const BR *b, unsigned n)
{
   uint32_t v = 0;
   for (unsigned i = 0; i < n; ++i)
      v = (v << 1) | BitAt(b, b->pos + i);
   return v;
}

static uint32_t Get(BR *b, unsigned n)
{
   const uint32_t v = Peek(b, n);
   b->pos += n;
   if (b->pos > b->bits)
      b->over = true;
   return v;
}

static void Skip(BR *b, unsigned n)
{
   b->pos += n;
   if (b->pos > b->bits)
      b->over = true;
}

/* A marker bit; false when it is 0. */
static bool Marker(BR *b)
{
   return Get(b, 1) == 1u;
}

static unsigned Log2(unsigned v)   /* floor(log2(v)), 0 for 0 */
{
   unsigned n = 0;
   while (v >>= 1)
      n++;
   return n;
}

static int64_t RoundedDiv(int64_t a, int64_t b)
{
   return (a >= 0 ? a + (b >> 1) : a - (b >> 1)) / b;
}

/* The next 00 00 01 at or after from (byte offset), or bytes. */
static size_t NextStartCode(const uint8_t *d, size_t bytes, size_t from)
{
   for (size_t i = from; i + 3 <= bytes; ++i)
      if (d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1)
         return i;
   return bytes;
}

/* A byte-aligned H.263 / short header picture start (22 bits 0000 0000 0000 0000 1000 00) or end of sequence. */
static bool ShortStart(const uint8_t *d, size_t bytes, size_t i)
{
   return i + 3 <= bytes && d[i] == 0 && d[i + 1] == 0 && ((d[i + 2] & 0xFCu) == 0x80u || (d[i + 2] & 0xFCu) == 0xFCu);
}

/* ---- MPEG-4 headers ------------------------------------------------------------------------ */

static void DefaultMatrices(sunxi_mpeg4_parser *p)
{
   for (int i = 0; i < 64; ++i) {
      p->intra[i] = kDefIntra[kZigzag[i]];
      p->nonintra[i] = kDefNonIntra[kZigzag[i]];
   }
}

void sunxi_mpeg4_parser_init(sunxi_mpeg4_parser *p, sunxi_mpeg4_stream kind, int qpel_override)
{
   memset(p, 0, sizeof(*p));
   p->kind = kind;
   p->qpel_override = qpel_override;
   p->time_res = 1;
   p->time_bits = 1;
   p->quant_bits = 5;
   p->last_ref_type = SUNXI_VE_MPEG4_VOP_I;
   p->last_temporal_ref = -1;
   DefaultMatrices(p);
}

/* load_*_quant_mat (6.2.3): up to 64 values in zigzag order, a 0 ends it, the last value repeats. */
static bool LoadMatrix(BR *b, uint8_t *m)
{
   unsigned last = 0, i = 0;
   for (; i < 64; ++i) {
      const unsigned v = Get(b, 8);
      if (v == 0)
         break;
      m[i] = (uint8_t)v;
      last = v;
   }
   if (i == 0)
      return false;   /* the first value may not end the list */
   for (; i < 64; ++i)
      m[i] = (uint8_t)last;
   return !b->over;
}

static int ParseVol(sunxi_mpeg4_parser *p, BR *b)
{
   Skip(b, 1);                       /* random_accessible_vol */
   const unsigned type = Get(b, 8);   /* video_object_type_indication */
   unsigned verid = 1;
   if (Get(b, 1)) {                  /* is_object_layer_identifier */
      verid = Get(b, 4);
      Skip(b, 3);
   }
   if (Get(b, 4) == 15)              /* aspect_ratio_info: extended PAR */
      Skip(b, 16);
   p->low_delay = 0;
   if (Get(b, 1)) {                  /* vol_control_parameters */
      if (Get(b, 2) != 1)            /* chroma_format: 4:2:0 only */
         return SUNXI_DXVA_UNSUPPORTED;
      p->low_delay = Get(b, 1);
      if (Get(b, 1)) {               /* vbv_parameters: 15 m 15 m 15 m 3 11 m 15 m */
         Skip(b, 15); if (!Marker(b)) return SUNXI_DXVA_ERR;
         Skip(b, 15); if (!Marker(b)) return SUNXI_DXVA_ERR;
         Skip(b, 15); if (!Marker(b)) return SUNXI_DXVA_ERR;
         Skip(b, 3);
         Skip(b, 11); if (!Marker(b)) return SUNXI_DXVA_ERR;
         Skip(b, 15); if (!Marker(b)) return SUNXI_DXVA_ERR;
      }
   }
   const unsigned shape = Get(b, 2);
   if (shape != 0)                   /* rectangular only */
      return SUNXI_DXVA_UNSUPPORTED;
   if (!Marker(b))
      return SUNXI_DXVA_ERR;
   const unsigned res = Get(b, 16);
   if (res == 0)
      return SUNXI_DXVA_ERR;
   if (!Marker(b))
      return SUNXI_DXVA_ERR;
   const unsigned timeBits = res > 1 ? Log2(res - 1) + 1 : 1;
   if (Get(b, 1))                    /* fixed_vop_rate */
      Skip(b, timeBits);
   if (!Marker(b))
      return SUNXI_DXVA_ERR;
   const unsigned width = Get(b, 13);
   if (!Marker(b))
      return SUNXI_DXVA_ERR;
   const unsigned height = Get(b, 13);
   if (!Marker(b))
      return SUNXI_DXVA_ERR;
   const unsigned interlaced = Get(b, 1);
   Skip(b, 1);                       /* obmc_disable */
   const unsigned sprite = verid == 1 ? Get(b, 1) : Get(b, 2);
   unsigned points = 0, accuracy = 0, brightness = 0;
   if (sprite == 1 || sprite == 2) {
      if (sprite != 2) {
         Skip(b, 13); if (!Marker(b)) return SUNXI_DXVA_ERR;
         Skip(b, 13); if (!Marker(b)) return SUNXI_DXVA_ERR;
         Skip(b, 13); if (!Marker(b)) return SUNXI_DXVA_ERR;
         Skip(b, 13); if (!Marker(b)) return SUNXI_DXVA_ERR;
      }
      points = Get(b, 6);
      accuracy = Get(b, 2);
      brightness = Get(b, 1);
      if (sprite != 2)
         Skip(b, 1);                 /* low_latency_sprite_enable */
   }
   if (sprite == 1 || sprite == 3)   /* static sprites; 3 is reserved */
      return SUNXI_DXVA_UNSUPPORTED;
   if (Get(b, 1))                    /* not_8_bit */
      return SUNXI_DXVA_UNSUPPORTED;
   const unsigned quantType = Get(b, 1);
   uint8_t intra[64], nonintra[64];
   for (int i = 0; i < 64; ++i) {
      intra[i] = kDefIntra[kZigzag[i]];
      nonintra[i] = kDefNonIntra[kZigzag[i]];
   }
   if (quantType) {
      if (Get(b, 1) && !LoadMatrix(b, intra))
         return SUNXI_DXVA_ERR;
      if (Get(b, 1) && !LoadMatrix(b, nonintra))
         return SUNXI_DXVA_ERR;
   }
   const unsigned qpel = verid != 1 ? Get(b, 1) : 0u;
   if (!Get(b, 1))                   /* complexity_estimation_disable */
      return SUNXI_DXVA_UNSUPPORTED;
   const unsigned resyncDisable = Get(b, 1);
   const unsigned partitioned = Get(b, 1);
   if (partitioned)
      return SUNXI_DXVA_UNSUPPORTED; /* data partitioning (and RVLC): no hardware path */
   if (verid != 1) {
      if (Get(b, 1))                 /* newpred_enable */
         return SUNXI_DXVA_UNSUPPORTED;
      if (Get(b, 1))                 /* reduced_resolution_vop_enable */
         return SUNXI_DXVA_UNSUPPORTED;
   }
   if (Get(b, 1))                    /* scalability */
      return SUNXI_DXVA_UNSUPPORTED;
   if (b->over || width == 0 || height == 0)
      return SUNXI_DXVA_ERR;
   (void)type;

   p->have_vol = true;
   p->verid = verid;
   p->width = width;
   p->height = height;
   p->time_res = res;
   p->time_bits = timeBits;
   p->interlaced = interlaced;
   p->sprite_enable = sprite;
   p->warping_points = points;
   p->warping_accuracy = accuracy;
   p->brightness_change = brightness;
   p->quant_type = quantType;
   p->quarter_sample = qpel;
   p->resync_marker_disable = resyncDisable;
   p->data_partitioned = partitioned;
   p->quant_bits = 5;
   memcpy(p->intra, intra, 64);
   memcpy(p->nonintra, nonintra, 64);
   return SUNXI_DXVA_OK;
}

/* User data: the DivX version / build ("DivX503b1393p": packed bitstream) and XviD builds. */
static void ParseUserData(sunxi_mpeg4_parser *p, const uint8_t *d, size_t bytes)
{
   char buf[256];
   size_t n = 0;
   while (n < bytes && n + 1 < sizeof(buf) && d[n] != 0)
      buf[n] = (char)d[n], n++;
   buf[n] = 0;
   int ver = 0, build = 0;
   char last = 0;
   int e = sscanf(buf, "DivX%dBuild%d%c", &ver, &build, &last);
   if (e < 2)
      e = sscanf(buf, "DivX%db%d%c", &ver, &build, &last);
   if (e >= 2) {
      p->divx_version = (unsigned)ver;
      p->divx_build = (unsigned)build;
      p->divx_packed = e == 3 && last == 'p';
   }
   if (sscanf(buf, "XviD%d", &build) == 1)
      p->xvid_build = (unsigned)build;
}

static void ParseGov(sunxi_mpeg4_parser *p, BR *b)
{
   const unsigned hours = Get(b, 5), minutes = Get(b, 6);
   Skip(b, 1);
   const unsigned seconds = Get(b, 6);
   if (!b->over)
      p->time_base = (int64_t)seconds + 60 * ((int64_t)minutes + 60 * (int64_t)hours);
}

/* The VOP / short-header picture end: the next start code (of any kind). */
static size_t PictureEnd(const sunxi_mpeg4_parser *p, const uint8_t *d, size_t bytes, size_t from, bool shortHeader)
{
   if (!shortHeader && p->kind == SUNXI_MPEG4_STREAM_MPEG4)
      return NextStartCode(d, bytes, from);
   for (size_t i = from; i + 3 <= bytes; ++i)
      if ((d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1) || ShortStart(d, bytes, i))
         return i;
   return bytes;
}

static uint8_t QpelFamily(const sunxi_mpeg4_parser *p)
{
   if (p->qpel_override >= 0)
      return (uint8_t)p->qpel_override;
   if (p->xvid_build)
      return SUNXI_VE_MPEG4_QPEL_XVID;
   if (p->divx_version)
      return p->divx_version >= 503 ? SUNXI_VE_MPEG4_QPEL_DIVX503 : SUNXI_VE_MPEG4_QPEL_DIVX_OLD;
   return SUNXI_VE_MPEG4_QPEL_XVID;   /* libavcodec and others: the standard rounding (board check, notes §8) */
}

static bool AddPacket(sunxi_mpeg4_picture *out, uint32_t startBit, unsigned firstMb, unsigned quant)
{
   if (out->packet_count >= SUNXI_MPEG4_MAX_PACKETS || quant == 0 || quant > 31)
      return false;
   sunxi_mpeg4_packet *k = &out->packets[out->packet_count++];
   k->start_bit = startBit;
   k->first_mb = (uint16_t)firstMb;
   k->mb_count = 0;
   k->quantizer = (uint8_t)quant;
   return true;
}

/* MB counts from the first MBs of the packets that follow; false if they do not increase. */
static bool CloseCounts(sunxi_mpeg4_picture *out, unsigned mbs)
{
   for (unsigned i = 0; i < out->packet_count; ++i) {
      const unsigned end = i + 1 < out->packet_count ? out->packets[i + 1].first_mb : mbs;
      if (end <= out->packets[i].first_mb || end > mbs)
         return false;
      out->packets[i].mb_count = (uint16_t)(end - out->packets[i].first_mb);
   }
   return out->packet_count > 0;
}

/* Video packets (6.2.5.2): byte-aligned resync markers after the VOP header. */
static int FindVideoPackets(unsigned timeBits, unsigned quantBits, const uint8_t *vop, size_t bytes, size_t headerEndBit,
                            sunxi_mpeg4_picture *out)
{
   SUNXI_VE_MPEG4_PARAMS *v = &out->v;
   const unsigned mbs = (unsigned)v->WidthInMbs * v->HeightInMbs;
   const unsigned mbBits = mbs > 1 ? Log2(mbs - 1) + 1 : 1;
   unsigned zeros = 16;
   if (v->VopCodingType == SUNXI_VE_MPEG4_VOP_P || v->VopCodingType == SUNXI_VE_MPEG4_VOP_S)
      zeros = v->FcodeForward + 15u;
   else if (v->VopCodingType == SUNXI_VE_MPEG4_VOP_B) {
      unsigned f = v->FcodeForward > v->FcodeBackward ? v->FcodeForward : v->FcodeBackward;
      zeros = (f > 2 ? f : 2) + 15u;
   }
   for (size_t q = (headerEndBit + 7u) / 8u; q + 3 <= bytes; ++q) {
      if (vop[q] != 0 || vop[q + 1] != 0)
         continue;
      BR b;
      BrInit(&b, vop, bytes, q * 8u);
      if (Get(&b, zeros) != 0 || Get(&b, 1) != 1)
         continue;
      const unsigned mb = Get(&b, mbBits);
      const unsigned quant = Get(&b, quantBits);
      if (Get(&b, 1)) {              /* header_extension_code */
         while (Get(&b, 1) && !b.over)
            ;
         if (!Marker(&b))
            return SUNXI_DXVA_ERR;
         Skip(&b, timeBits);
         if (!Marker(&b))
            return SUNXI_DXVA_ERR;
         const unsigned type = Get(&b, 2);
         Skip(&b, 3);                /* intra_dc_vlc_thr */
         if (type != SUNXI_VE_MPEG4_VOP_I)
            Skip(&b, 3);
         if (type == SUNXI_VE_MPEG4_VOP_B)
            Skip(&b, 3);
         if (type != v->VopCodingType)
            return SUNXI_DXVA_ERR;
      }
      if (b.over || mb >= mbs || mb <= out->packets[out->packet_count - 1].first_mb)
         return SUNXI_DXVA_ERR;
      if (!AddPacket(out, (uint32_t)b.pos, mb, quant))
         return SUNXI_DXVA_ERR;
      q = b.pos / 8u;
   }
   return SUNXI_DXVA_OK;
}

/* sprite_trajectory() is only stepped over: GMC VOPs are refused before it matters. */

static int ParseVop(sunxi_mpeg4_parser *p, const uint8_t *vop, size_t bytes, sunxi_mpeg4_picture *out)
{
   if (!p->have_vol)
      return SUNXI_DXVA_ERR;
   BR b;
   BrInit(&b, vop, bytes, 32);
   SUNXI_VE_MPEG4_PARAMS *v = &out->v;
   const unsigned type = Get(&b, 2);
   unsigned modulo = 0;
   while (Get(&b, 1) && !b.over)
      modulo++;
   if (!Marker(&b))
      return SUNXI_DXVA_ERR;
   const unsigned inc = Get(&b, p->time_bits);
   if (!Marker(&b))
      return SUNXI_DXVA_ERR;

   /* time (6.3.5) and the direct-mode distances (7.6.9.5) */
   int64_t trd = 0, trb = 0, trdField = 0, trbField = 0;
   if (type != SUNXI_VE_MPEG4_VOP_B) {
      p->last_time_base = p->time_base;
      p->time_base += modulo;
      out->time = p->time_base * p->time_res + inc;
      p->pp_time = out->time - p->last_non_b_time;
      p->last_non_b_time = out->time;
   } else {
      out->time = (p->last_time_base + modulo) * p->time_res + inc;
      trd = p->pp_time;
      trb = p->pp_time - (p->last_non_b_time - out->time);
      if (p->interlaced) {
         if (p->t_frame == 0)
            p->t_frame = trb;
         if (p->t_frame == 0)
            p->t_frame = 1;
         trdField = (RoundedDiv(p->last_non_b_time, p->t_frame) - RoundedDiv(p->last_non_b_time - p->pp_time, p->t_frame)) * 2;
         trbField = (RoundedDiv(out->time, p->t_frame) - RoundedDiv(p->last_non_b_time - p->pp_time, p->t_frame)) * 2;
         if (trdField <= trbField || trbField <= 1) {
            trbField = 2;
            trdField = 4;
         }
      }
   }

   out->coded = Get(&b, 1) != 0;
   out->reference = type != SUNXI_VE_MPEG4_VOP_B;
   if (!out->coded) {
      if (b.over)
         return SUNXI_DXVA_ERR;
      return SUNXI_DXVA_OK;          /* N-VOP: nothing more in it */
   }
   if (type == SUNXI_VE_MPEG4_VOP_S && p->sprite_enable != 2)
      return SUNXI_DXVA_UNSUPPORTED;
   unsigned rounding = 0;
   if (type == SUNXI_VE_MPEG4_VOP_P || (type == SUNXI_VE_MPEG4_VOP_S && p->sprite_enable == 2))
      rounding = Get(&b, 1);
   const unsigned dcThr = Get(&b, 3);
   unsigned tff = 0, alt = 0;
   if (p->interlaced) {
      tff = Get(&b, 1);
      alt = Get(&b, 1);
   }
   if (type == SUNXI_VE_MPEG4_VOP_S) {
      /* GMC: needs the affine transform from sprite_trajectory() (14496-2 7.8.4), not done yet */
      return SUNXI_DXVA_UNSUPPORTED;
   }
   const unsigned quant = Get(&b, p->quant_bits);
   unsigned fwd = 0, bwd = 0;
   if (type != SUNXI_VE_MPEG4_VOP_I)
      fwd = Get(&b, 3);
   if (type == SUNXI_VE_MPEG4_VOP_B)
      bwd = Get(&b, 3);
   if (b.over || quant == 0 || (type != SUNXI_VE_MPEG4_VOP_I && fwd == 0) || (type == SUNXI_VE_MPEG4_VOP_B && bwd == 0))
      return SUNXI_DXVA_ERR;

   const unsigned mbw = (p->width + 15u) / 16u, mbh = (p->height + 15u) / 16u;
   if (mbw > SUNXI_VE_MPEG4_MAX_MBS || mbh > SUNXI_VE_MPEG_MAX_MBS)
      return SUNXI_DXVA_UNSUPPORTED;
   out->width = p->width;
   out->height = p->height;
   v->WidthInMbs = (uint16_t)mbw;
   v->HeightInMbs = (uint16_t)mbh;
   const bool realSize = p->divx_version != 0 && p->divx_version < 500;
   v->BoundaryWidth = (uint16_t)(realSize ? p->width : mbw * 16u);
   v->BoundaryHeight = (uint16_t)(realSize ? p->height : mbh * 16u);
   v->VopCodingType = (uint8_t)type;
   v->ColocatedVopType = type == SUNXI_VE_MPEG4_VOP_B ? (uint8_t)p->last_ref_type : 0u;
   v->FcodeForward = (uint8_t)fwd;
   v->FcodeBackward = (uint8_t)bwd;
   v->IntraDcVlcThr = (uint8_t)dcThr;
   v->RoundingType = (uint8_t)rounding;
   v->Interlaced = (uint8_t)p->interlaced;
   v->TopFieldFirst = (uint8_t)tff;
   v->AlternateVerticalScan = (uint8_t)alt;
   v->ResyncMarkerDisable = (uint8_t)p->resync_marker_disable;
   v->QuarterSample = (uint8_t)p->quarter_sample;
   v->QuantType = (uint8_t)p->quant_type;
   v->QpelRounding = QpelFamily(p);
   if (type == SUNXI_VE_MPEG4_VOP_B) {
      if (trd <= 0 || trb <= 0 || trb >= trd || trd > 0xFFFF)
         return SUNXI_DXVA_ERR;      /* broken times: libavcodec skips such a B-VOP too */
      v->Trd = (uint16_t)trd;
      v->Trb = (uint16_t)trb;
      v->TrdField = (uint8_t)(trdField > 255 ? 255 : trdField);
      v->TrbField = (uint8_t)(trbField > 255 ? 255 : trbField);
   }
   if (p->quant_type) {
      memcpy(v->IntraMatrix, p->intra, 64);
      memcpy(v->NonIntraMatrix, p->nonintra, 64);
   }
   if (!AddPacket(out, (uint32_t)b.pos, 0, quant))
      return SUNXI_DXVA_ERR;
   if (!p->resync_marker_disable) {
      const int rc = FindVideoPackets(p->time_bits, p->quant_bits, vop, bytes, b.pos, out);
      if (rc)
         return rc;
   }
   if (!CloseCounts(out, mbw * mbh))
      return SUNXI_DXVA_ERR;
   if (out->reference)
      p->last_ref_type = type;
   return SUNXI_DXVA_OK;
}

/* ---- short header / H.263 / FLV1 ----------------------------------------------------------- */

static const unsigned kFormatW[6] = { 0, 128, 176, 352, 704, 1408 };
static const unsigned kFormatH[6] = { 0, 96, 144, 288, 576, 1152 };

/* GOB headers (H.263 5.2, 14496-2 6.2.7): 16 zeros, a one, gob_number, gob_frame_id, quant_scale. */
static int FindGobs(const uint8_t *pic, size_t bytes, size_t fromBit, unsigned mbw, unsigned mbh,
                    sunxi_mpeg4_picture *out)
{
   const unsigned rowsPerGob = mbh <= 18 ? 1u : (mbh <= 36 ? 2u : 4u);
   const unsigned gobs = (mbh + rowsPerGob - 1) / rowsPerGob;
   BR b;
   BrInit(&b, pic, bytes, 0);
   size_t last = fromBit;
   unsigned lastGob = 0;
   /* 16 zero bits include a whole zero byte: try the starts that cover byte i. */
   for (size_t i = fromBit / 8u; i + 2 < bytes; ++i) {
      if (pic[i] != 0)
         continue;
      for (size_t s = i * 8u >= 7u ? i * 8u - 7u : 0u; s <= i * 8u; ++s) {
         if (s < last)
            continue;
         b.pos = s;
         if (Peek(&b, 17) != 1u)
            continue;
         Skip(&b, 17);
         const unsigned gn = Get(&b, 5);
         if (gn == 0 || gn >= gobs || gn <= lastGob)
            continue;
         Skip(&b, 2);                 /* gob_frame_id */
         const unsigned quant = Get(&b, 5);
         if (b.over)
            return SUNXI_DXVA_ERR;
         if (!AddPacket(out, (uint32_t)b.pos, gn * rowsPerGob * mbw, quant))
            return SUNXI_DXVA_ERR;
         lastGob = gn;
         last = b.pos;
         i = b.pos / 8u;
         break;
      }
   }
   return SUNXI_DXVA_OK;
}

/* A short header (MPEG-4) or baseline H.263 picture from its 22-bit start. */
static int ParseShortPicture(sunxi_mpeg4_parser *p, const uint8_t *pic, size_t bytes, bool h263,
                             sunxi_mpeg4_picture *out)
{
   BR b;
   BrInit(&b, pic, bytes, 22);
   const unsigned tr = Get(&b, 8);
   if (!Marker(&b) || Get(&b, 1) != 0)
      return SUNXI_DXVA_ERR;
   Skip(&b, 3);                      /* split screen, document camera, freeze release */
   const unsigned format = Get(&b, 3);
   if (format == 7)
      return SUNXI_DXVA_UNSUPPORTED; /* PLUSTYPE */
   if (format == 0 || format > 5)
      return SUNXI_DXVA_ERR;
   const unsigned type = Get(&b, 1);
   if (Get(&b, 4) != 0)              /* UMV, SAC, AP, PB (short header: four reserved zero bits) */
      return SUNXI_DXVA_UNSUPPORTED;
   const unsigned quant = Get(&b, 5);
   if (Get(&b, 1) != 0)              /* CPM (zero_bit) */
      return SUNXI_DXVA_UNSUPPORTED;
   while (Get(&b, 1) && !b.over)     /* PEI / PSUPP */
      Skip(&b, 8);
   if (b.over || quant == 0)
      return SUNXI_DXVA_ERR;

   const unsigned w = kFormatW[format], h = kFormatH[format];
   const unsigned mbw = w / 16u, mbh = h / 16u;
   if (mbw > SUNXI_VE_MPEG4_MAX_MBS || mbh > SUNXI_VE_MPEG_MAX_MBS)
      return SUNXI_DXVA_UNSUPPORTED;
   SUNXI_VE_MPEG4_PARAMS *v = &out->v;
   out->width = w;
   out->height = h;
   out->coded = true;
   out->reference = true;
   out->time = tr;
   p->last_temporal_ref = (int)tr;
   v->WidthInMbs = (uint16_t)mbw;
   v->HeightInMbs = (uint16_t)mbh;
   v->BoundaryWidth = (uint16_t)w;
   v->BoundaryHeight = (uint16_t)h;
   v->VopCodingType = type ? SUNXI_VE_MPEG4_VOP_P : SUNXI_VE_MPEG4_VOP_I;
   v->FcodeForward = type ? 1u : 0u;
   v->ShortVideoHeader = 1;
   v->H263Escape = 1;
   v->ResyncMarkerDisable = 1;
   if (h263) {                       /* vendor: H.263 streams also get UMV and the H.263 MV prediction */
      v->H263Umv = 1;
      v->H263Pmv = 1;
   }
   if (!AddPacket(out, (uint32_t)b.pos, 0, quant))
      return SUNXI_DXVA_ERR;
   const int rc = FindGobs(pic, bytes, b.pos, mbw, mbh, out);
   if (rc)
      return rc;
   if (!CloseCounts(out, mbw * mbh))
      return SUNXI_DXVA_ERR;
   p->last_ref_type = v->VopCodingType;
   return SUNXI_DXVA_OK;
}

/* Sorenson Spark (FLV1) picture header, as libavcodec's flvdec.c reads it. */
static int ParseFlvPicture(sunxi_mpeg4_parser *p, const uint8_t *pic, size_t bytes, sunxi_mpeg4_picture *out)
{
   BR b;
   BrInit(&b, pic, bytes, 0);
   if (Get(&b, 17) != 1u)
      return SUNXI_DXVA_ERR;
   const unsigned format = Get(&b, 5);
   if (format > 1)
      return SUNXI_DXVA_ERR;
   const unsigned number = Get(&b, 8);
   unsigned w = 0, h = 0;
   switch (Get(&b, 3)) {
   case 0: w = Get(&b, 8); h = Get(&b, 8); break;
   case 1: w = Get(&b, 16); h = Get(&b, 16); break;
   case 2: w = 352; h = 288; break;
   case 3: w = 176; h = 144; break;
   case 4: w = 128; h = 96; break;
   case 5: w = 320; h = 240; break;
   case 6: w = 160; h = 120; break;
   default: return SUNXI_DXVA_ERR;
   }
   const unsigned type = Get(&b, 2);   /* 0 I, 1 P, 2 disposable P */
   if (type > 2)
      return SUNXI_DXVA_ERR;
   Skip(&b, 1);                        /* deblocking flag (a post-filter hint) */
   const unsigned quant = Get(&b, 5);
   while (Get(&b, 1) && !b.over)       /* extra information */
      Skip(&b, 8);
   if (b.over || quant == 0 || w == 0 || h == 0)
      return SUNXI_DXVA_ERR;
   const unsigned mbw = (w + 15u) / 16u, mbh = (h + 15u) / 16u;
   if (mbw > SUNXI_VE_MPEG4_MAX_MBS || mbh > SUNXI_VE_MPEG_MAX_MBS)
      return SUNXI_DXVA_UNSUPPORTED;
   SUNXI_VE_MPEG4_PARAMS *v = &out->v;
   out->width = w;
   out->height = h;
   out->coded = true;
   out->reference = type != 2;
   out->time = number;
   v->WidthInMbs = (uint16_t)mbw;
   v->HeightInMbs = (uint16_t)mbh;
   v->BoundaryWidth = (uint16_t)(mbw * 16u);
   v->BoundaryHeight = (uint16_t)(mbh * 16u);
   v->VopCodingType = type ? SUNXI_VE_MPEG4_VOP_P : SUNXI_VE_MPEG4_VOP_I;
   v->FcodeForward = type ? 1u : 0u;
   v->ShortVideoHeader = 1;
   v->H263Escape = 1;
   v->SorensonEscape = format == 1u;   /* format 1: Sorenson escapes (VOP_HDR bit 11, from the x2 binary) */
   v->H263Umv = 1;                     /* FLV1 vectors are unrestricted */
   v->H263Pmv = 1;
   v->ResyncMarkerDisable = 1;
   if (!AddPacket(out, (uint32_t)b.pos, 0, quant) || !CloseCounts(out, mbw * mbh))
      return SUNXI_DXVA_ERR;
   (void)p;
   return SUNXI_DXVA_OK;
}

/* ---- entry points ------------------------------------------------------------------------- */

/* Headers in data[from, to): VOL, user data, GOV. */
static int TakeHeaders(sunxi_mpeg4_parser *p, const uint8_t *d, size_t bytes, size_t at, int *rcOut)
{
   const uint8_t code = d[at + 3];
   const size_t end = NextStartCode(d, bytes, at + 4);
   BR b;
   BrInit(&b, d + at, end - at, 32);
   *rcOut = SUNXI_DXVA_OK;
   if (code >= 0x20 && code <= 0x2F)
      *rcOut = ParseVol(p, &b);
   else if (code == 0xB2)
      ParseUserData(p, d + at + 4, end - at - 4);
   else if (code == 0xB3)
      ParseGov(p, &b);
   return (int)end;
}

int sunxi_mpeg4_parse_config(sunxi_mpeg4_parser *p, const uint8_t *data, size_t bytes)
{
   if (!p || !data)
      return SUNXI_DXVA_ERR;
   size_t at = NextStartCode(data, bytes, 0);
   int rc = SUNXI_DXVA_OK;
   while (at + 4 <= bytes) {
      int r;
      const size_t end = (size_t)TakeHeaders(p, data, bytes, at, &r);
      if (r)
         rc = r;
      at = end;
   }
   return rc ? rc : (p->have_vol ? SUNXI_DXVA_OK : SUNXI_DXVA_ERR);
}

int sunxi_mpeg4_parse_picture(sunxi_mpeg4_parser *p, const uint8_t *data, size_t bytes, size_t *consumed,
                              sunxi_mpeg4_picture *out)
{
   if (!p || !data || !consumed || !out)
      return SUNXI_DXVA_ERR;
   *consumed = bytes;
   memset(out, 0, offsetof(sunxi_mpeg4_picture, packets));

   if (p->kind == SUNXI_MPEG4_STREAM_FLV1) {
      out->offset = 0;
      out->bytes = (uint32_t)bytes;
      return bytes < 4 ? SUNXI_DXVA_ERR : ParseFlvPicture(p, data, bytes, out);
   }
   if (p->kind == SUNXI_MPEG4_STREAM_H263) {
      size_t at = 0;
      while (at + 3 <= bytes && !ShortStart(data, bytes, at))
         at++;
      if (at + 4 > bytes || (data[at + 2] & 0xFCu) == 0xFCu)
         return NO_PICTURE;
      const size_t end = PictureEnd(p, data, bytes, at + 3, true);
      out->offset = (uint32_t)at;
      out->bytes = (uint32_t)(end - at);
      *consumed = end;
      return ParseShortPicture(p, data + at, end - at, true, out);
   }

   size_t at = 0;
   while (at + 4 <= bytes) {
      /* the next MPEG-4 start code or short header start, whichever comes first */
      size_t sc = NextStartCode(data, bytes, at);
      size_t sh = at;
      while (sh + 3 <= bytes && sh < sc && !ShortStart(data, bytes, sh))
         sh++;
      if (sh < sc && sh + 4 <= bytes) {
         if ((data[sh + 2] & 0xFCu) == 0xFCu) {     /* end of sequence */
            at = sh + 3;
            continue;
         }
         const size_t end = PictureEnd(p, data, bytes, sh + 3, true);
         out->offset = (uint32_t)sh;
         out->bytes = (uint32_t)(end - sh);
         *consumed = end;
         return ParseShortPicture(p, data + sh, end - sh, false, out);
      }
      if (sc + 4 > bytes)
         break;
      if (data[sc + 3] == 0xB6) {
         const size_t end = NextStartCode(data, bytes, sc + 4);
         out->offset = (uint32_t)sc;
         out->bytes = (uint32_t)(end - sc);
         *consumed = end;
         return ParseVop(p, data + sc, end - sc, out);
      }
      int r;
      at = (size_t)TakeHeaders(p, data, bytes, sc, &r);
      if (r)
         return r;
   }
   return NO_PICTURE;
}

int sunxi_mpeg4_find_packets(sunxi_mpeg4_picture *pic, const uint8_t *vop, size_t bytes, unsigned time_resolution)
{
   if (!pic || !vop || pic->packet_count != 1 || time_resolution == 0 || time_resolution > 0xFFFFu)
      return SUNXI_DXVA_ERR;
   const unsigned timeBits = time_resolution > 1 ? Log2(time_resolution - 1) + 1 : 1;
   const int rc = FindVideoPackets(timeBits, 5, vop, bytes, pic->packets[0].start_bit, pic);
   if (rc)
      return rc;
   return CloseCounts(pic, (unsigned)pic->v.WidthInMbs * pic->v.HeightInMbs) ? SUNXI_DXVA_OK : SUNXI_DXVA_ERR;
}
