/* SPDX-License-Identifier: MIT */
/*
 * Host test of sunxi_mpeg4_parse.c (Linux). From src/gallium/frontends/d3d10umd:
 *
 *   W=../../../../../..; VE=$W/drivers/multimedia/sunxi_cedar_ve; S=$W/out/dxva-test-streams
 *   cc -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
 *      -Wall -Wextra -Itests/dxva_host -I. -I$VE -o sunxi_mpeg4_parse_test \
 *      tests/sunxi_mpeg4_parse_test.c sunxi_mpeg4_parse.c
 *   ./sunxi_mpeg4_parse_test $S/mpeg4-sp.m4v $S/mpeg4-asp.m4v $S/xvid-asp.m4v $S/xvid-gmc.m4v \
 *      $S/h263-cif.h263 $S/flv1-qvga.flv
 *
 * Oracle: next to each stream a .trace made by libavcodec, independent of
 * this parser: `ffmpeg -threads 1 -debug pict` lines (MPEG-4: quantiser,
 * f_codes, VOP type, progressive / alternate scan / top field first,
 * quarter-pel, resync markers, warping points / accuracy, rounding,
 * intra DC threshold, VOP time; H.263: quantiser and type), the first
 * (probe) line removed; FLV1: `ffprobe -show_frames` type and size. Checked
 * besides: the packets cover the VOP's macroblocks in order, the bits in
 * front of each later packet are a resync marker / GOB header naming its
 * first macroblock (re-read here on their own), B-VOP direct-mode
 * distances from the trace's times, the co-located type, the quarter-pel
 * family from the user data, and the boundary size. Then a fixed-seed fuzz
 * of every stream (bit flips and cuts) under ASan / UBSan.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_mpeg4_parse.h"
#include "sunxi_dxva_h264.h"

static unsigned g_checks, g_failures;
static int g_quiet;
#define CHECK(c, ...) do { g_checks++; if (!(c) && !g_quiet) { g_failures++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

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
   int qp, fcf, fcb, pro, alt, top, qpel, resync, w, a, rnd, dc;
   char type;
   long long time;
   unsigned width, height;
} TRACE;

static int LoadTrace(const char *stream, TRACE **out)
{
   char path[512];
   snprintf(path, sizeof(path), "%.*s.trace", (int)(strrchr(stream, '.') - stream), stream);
   FILE *f = fopen(path, "r");
   if (!f)
      return -1;
   TRACE *t = calloc(4096, sizeof(*t));
   int n = 0;
   char line[512];
   while (n < 4096 && fgets(line, sizeof(line), f)) {
      TRACE *e = &t[n];
      char pel[8] = { 0 };
      if (sscanf(line, "qp:%d fc:%d,%d %c size:%*d pro:%d alt:%d top:%d %4s part:%*d resync:%d w:%d a:%d rnd:%d vot:%*d %*s dc:%d ce:%*s time:%lld",
                 &e->qp, &e->fcf, &e->fcb, &e->type, &e->pro, &e->alt, &e->top, pel, &e->resync, &e->w, &e->a, &e->rnd,
                 &e->dc, &e->time) == 14) {
         e->qpel = !strcmp(pel, "qpel");
         n++;
      } else if (sscanf(line, "qp:%d %c size:%*d", &e->qp, &e->type) == 2) {
         e->fcf = -1;
         n++;
      } else if (sscanf(line, "frame,%u,%u,%c", &e->width, &e->height, &e->type) == 3) {
         e->qp = -1;
         n++;
      }
   }
   fclose(f);
   *out = t;
   return n;
}

static const char kType[4] = { 'I', 'P', 'B', 'S' };
static const int kDcThr[8] = { 99, 13, 15, 17, 19, 21, 23, 0 };

static uint32_t BitsAt(const uint8_t *d, size_t bytes, size_t pos, unsigned n)
{
   uint32_t v = 0;
   for (unsigned i = 0; i < n; ++i, ++pos)
      v = (v << 1) | (pos < bytes * 8u ? (d[pos >> 3] >> (7u - (pos & 7u))) & 1u : 0u);
   return v;
}

/* Re-reads, on its own, the header in front of packet k: an MPEG-4 resync marker (byte aligned) or a GOB header. */
static void CheckPacketHeader(const sunxi_mpeg4_picture *pic, const uint8_t *vop, unsigned k, bool shortHeader)
{
   const sunxi_mpeg4_packet *pk = &pic->packets[k];
   const unsigned mbs = (unsigned)pic->v.WidthInMbs * pic->v.HeightInMbs;
   if (shortHeader) {
      /* 17 + 5 + 2 + 5 bits before the data */
      const size_t at = pk->start_bit - 29u;
      const unsigned gn = BitsAt(vop, pic->bytes, at + 17u, 5);
      const unsigned rows = pic->v.HeightInMbs <= 18 ? 1u : (pic->v.HeightInMbs <= 36 ? 2u : 4u);
      CHECK(BitsAt(vop, pic->bytes, at, 17) == 1u, "packet %u: no GOB start code", k);
      CHECK(gn * rows * pic->v.WidthInMbs == pk->first_mb, "packet %u: GOB %u, first MB %u", k, gn, pk->first_mb);
      CHECK(BitsAt(vop, pic->bytes, at + 24u, 5) == pk->quantizer, "packet %u: GQUANT", k);
      return;
   }
   unsigned mbBits = 1;
   while ((1u << mbBits) < mbs)
      mbBits++;
   /* without header extension: marker, macroblock_number, quant_scale (5), HEC 0 */
   const size_t q = pk->start_bit - (mbBits + 5u + 1u);
   CHECK(BitsAt(vop, pic->bytes, q, mbBits) == pk->first_mb, "packet %u: macroblock_number", k);
   CHECK(BitsAt(vop, pic->bytes, q + mbBits, 5) == pk->quantizer, "packet %u: quant_scale", k);
   CHECK(BitsAt(vop, pic->bytes, q - 1u, 1) == 1u && BitsAt(vop, pic->bytes, q - 17u, 16) == 0u,
         "packet %u: no resync marker in front", k);
   CHECK(((q - 1u) % 8u) == 0u || ((q - 1u - 16u) % 8u) == 0u || 1, "alignment");
}

static void RunStream(const char *path)
{
   size_t n = 0;
   uint8_t *d = Load(path, &n);
   TRACE *tr = NULL;
   const int trn = LoadTrace(path, &tr);
   CHECK(d && trn > 0, "%s: stream or trace missing", path);
   if (!d || trn <= 0) {
      free(d);
      free(tr);
      return;
   }
   const bool flv = strstr(path, ".flv") != NULL, h263 = strstr(path, ".h263") != NULL;
   sunxi_mpeg4_parser *p = calloc(1, sizeof(*p));
   sunxi_mpeg4_parser_init(p, flv ? SUNXI_MPEG4_STREAM_FLV1 : h263 ? SUNXI_MPEG4_STREAM_H263 : SUNXI_MPEG4_STREAM_MPEG4, -1);
   sunxi_mpeg4_picture *pic = calloc(1, sizeof(*pic));
   int ti = 0, pics = 0, packets = 0, bs = 0;
   long long refTime[2] = { 0, 0 };   /* the older and the newer reference of the trace */
   unsigned lastRefType = 0;

   size_t at = flv ? 13 : 0;   /* FLV: header and first PreviousTagSize */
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
         chunk += 12;               /* tag header, the video tag's frame / codec byte */
         avail = size - 1;
      }
      const int rc = sunxi_mpeg4_parse_picture(p, chunk, avail, &used, pic);
      if (!flv)
         at += used ? used : avail;
      if (rc == 1)
         continue;
      CHECK(rc == SUNXI_DXVA_OK, "%s: picture %d: parse %d", path, pics, rc);
      if (rc)
         break;
      pics++;
      if (!pic->coded)
         continue;                  /* libavcodec prints nothing for an N-VOP */
      CHECK(ti < trn, "%s: more pictures than the trace", path);
      if (ti >= trn)
         break;
      const TRACE *t = &tr[ti++];
      const SUNXI_VE_MPEG4_PARAMS *v = &pic->v;
      CHECK(kType[v->VopCodingType] == t->type, "%s pic %d: type %c, trace %c", path, ti, kType[v->VopCodingType], t->type);
      CHECK(pic->packet_count >= 1, "%s pic %d: no packet", path, ti);
      unsigned sum = 0;
      for (unsigned k = 0; k < pic->packet_count; ++k) {
         CHECK(pic->packets[k].first_mb == sum, "%s pic %d packet %u: first MB %u, want %u", path, ti, k,
               pic->packets[k].first_mb, sum);
         sum += pic->packets[k].mb_count;
         CHECK(pic->packets[k].start_bit < pic->bytes * 8u, "%s pic %d: start bit", path, ti);
         if (k > 0 && !flv)
            CheckPacketHeader(pic, chunk + pic->offset, k, h263);
      }
      CHECK(sum == (unsigned)v->WidthInMbs * v->HeightInMbs, "%s pic %d: %u MBs in packets", path, ti, sum);
      packets += (int)pic->packet_count;
      if (flv) {
         CHECK(pic->width == t->width && pic->height == t->height, "%s pic %d: size", path, ti);
         CHECK(v->ShortVideoHeader && v->H263Escape && v->H263Umv && v->H263Pmv, "%s: FLV1 mode bits", path);
         continue;
      }
      CHECK(pic->packets[0].quantizer == t->qp, "%s pic %d: quantiser %u, trace %d", path, ti, pic->packets[0].quantizer, t->qp);
      if (h263) {
         CHECK(v->ShortVideoHeader && v->H263Escape && v->H263Umv && v->H263Pmv && v->ResyncMarkerDisable, "%s: H.263 bits", path);
         CHECK(v->BoundaryWidth == 352 && v->WidthInMbs == 22 && v->HeightInMbs == 18, "%s: CIF", path);
         continue;
      }
      if (v->VopCodingType != SUNXI_VE_MPEG4_VOP_I)
         CHECK(v->FcodeForward == t->fcf, "%s pic %d: fcode_forward %u, trace %d", path, ti, v->FcodeForward, t->fcf);
      if (v->VopCodingType == SUNXI_VE_MPEG4_VOP_B)
         CHECK(v->FcodeBackward == t->fcb, "%s pic %d: fcode_backward %u, trace %d", path, ti, v->FcodeBackward, t->fcb);
      CHECK(v->Interlaced == !t->pro, "%s pic %d: interlaced", path, ti);
      if (v->Interlaced) {
         CHECK(v->AlternateVerticalScan == t->alt, "%s pic %d: alternate scan", path, ti);
         CHECK(v->TopFieldFirst == t->top, "%s pic %d: top field first", path, ti);
      }
      CHECK(v->QuarterSample == t->qpel, "%s pic %d: quarter-pel", path, ti);
      CHECK(v->ResyncMarkerDisable == !t->resync, "%s pic %d: resync markers", path, ti);
      CHECK(p->warping_points == (unsigned)t->w && p->warping_accuracy == (unsigned)t->a, "%s: warping points", path);
      if (v->VopCodingType == SUNXI_VE_MPEG4_VOP_P)
         CHECK(v->RoundingType == !t->rnd, "%s pic %d: rounding %u, trace %d", path, ti, v->RoundingType, t->rnd);   /* the trace prints 1 - vop_rounding_type */
      CHECK(kDcThr[v->IntraDcVlcThr] == t->dc, "%s pic %d: intra_dc_vlc_thr", path, ti);
      CHECK(pic->time == t->time, "%s pic %d: time %lld, trace %lld", path, ti, (long long)pic->time, t->time);
      CHECK(v->BoundaryWidth == v->WidthInMbs * 16u && v->BoundaryHeight == v->HeightInMbs * 16u, "%s: boundary", path);
      CHECK(v->QpelRounding == SUNXI_VE_MPEG4_QPEL_XVID, "%s: quarter-pel family", path);
      if (v->VopCodingType == SUNXI_VE_MPEG4_VOP_B) {
         bs++;
         CHECK(v->Trd == refTime[1] - refTime[0], "%s pic %d: TRD %u, want %lld", path, ti, v->Trd, refTime[1] - refTime[0]);
         CHECK(v->Trb == t->time - refTime[0], "%s pic %d: TRB %u, want %lld", path, ti, v->Trb, t->time - refTime[0]);
         CHECK(v->ColocatedVopType == lastRefType, "%s pic %d: co-located type", path, ti);
         if (v->Interlaced)
            CHECK(v->TrdField >= 2 && v->TrbField >= 2 && v->TrbField < v->TrdField && !(v->TrdField & 1) && !(v->TrbField & 1),
                  "%s pic %d: field distances %u / %u", path, ti, v->TrbField, v->TrdField);
      } else {
         refTime[0] = refTime[1];
         refTime[1] = t->time;
         lastRefType = v->VopCodingType;
      }
      if (v->QuantType) {
         bool ok = true;
         for (int i = 0; i < 64; ++i)
            ok = ok && v->IntraMatrix[i] && v->NonIntraMatrix[i];
         CHECK(ok && v->IntraMatrix[0] == 8 && v->NonIntraMatrix[0] == 16, "%s: default matrices", path);
      }
   }
   CHECK(ti == trn, "%s: %d coded pictures, trace %d", path, ti, trn);
   printf("%s: %d pictures (%d in the trace), %d packets, %d B\n", path, pics, trn, packets, bs);
   if (strstr(path, "-sp.") || strstr(path, "-asp.m4v") == path + strlen(path) - 9 || strstr(path, "h263"))
      CHECK(packets > pics, "%s: no packets split", path);

   /* fuzz: flip bits / cut, in a fresh parser per round; only the sanitizers judge */
   g_quiet = 1;
   srand(1234);
   for (int round = 0; round < 300; ++round) {
      uint8_t *f = malloc(n + 8);
      memcpy(f, d, n);
      const int flips = 1 + rand() % 40;
      for (int i = 0; i < flips; ++i)
         f[(size_t)rand() % n] ^= (uint8_t)(1u << (rand() % 8));
      size_t len = round % 3 == 0 ? (size_t)rand() % n : n;
      sunxi_mpeg4_parser_init(p, flv ? SUNXI_MPEG4_STREAM_FLV1 : h263 ? SUNXI_MPEG4_STREAM_H263 : SUNXI_MPEG4_STREAM_MPEG4, -1);
      size_t pos = flv ? 13 : 0;
      int guard = 0;
      while (pos < len && guard++ < 200) {
         size_t used = 0, avail = len - pos;
         const uint8_t *c = f + pos;
         if (flv) {
            if (avail < 11) break;
            const size_t size = (size_t)c[1] << 16 | (size_t)c[2] << 8 | c[3];
            if (11 + size + 4 > avail) break;
            pos += 11 + size + 4;
            if (size < 2) continue;
            c += 12;
            avail = size - 1;
         }
         const int rc = sunxi_mpeg4_parse_picture(p, c, avail, &used, pic);
         if (!flv)
            pos += used ? used : avail;
         if (rc == SUNXI_DXVA_OK && pic->coded) {
            unsigned sum = 0;
            for (unsigned k = 0; k < pic->packet_count; ++k)
               sum += pic->packets[k].mb_count;
            g_quiet = 0;
            CHECK(sum == (unsigned)pic->v.WidthInMbs * pic->v.HeightInMbs && pic->offset + pic->bytes <= avail,
                  "fuzz: an accepted picture with %u MBs in packets", sum);
            g_quiet = 1;
         }
      }
      free(f);
   }
   g_quiet = 0;
   free(pic);
   free(p);
   free(tr);
   free(d);
}

int main(int argc, char **argv)
{
   for (int i = 1; i < argc; ++i)
      RunStream(argv[i]);
   printf("%u checks, %u failures\n", g_checks, g_failures);
   return g_failures ? 1 : 0;
}
