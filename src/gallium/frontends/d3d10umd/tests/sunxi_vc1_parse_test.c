/*
 * Host test of sunxi_vc1_parse.c on an RCV (vc1test) file:
 *   cc -std=c11 -Wall -Wextra -fsanitize=address,undefined -I.. sunxi_vc1_parse_test.c ../sunxi_vc1_parse.c
 *   ./a.out clip.rcv [--max-b N] [-v]
 * Parses STRUCT_C and every frame's picture header, prints the picture
 * types and where the macroblock layer starts, and checks that every parse
 * ends inside its frame. Synthetic checks of the bitplane coder first.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sunxi_vc1_parse.h"

static unsigned failures;
#define CHECK(c, ...)                                                                                                  \
   do {                                                                                                                \
      if (!(c)) {                                                                                                      \
         failures++;                                                                                                   \
         printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                                   \
         printf(__VA_ARGS__);                                                                                          \
         printf("\n");                                                                                                 \
      }                                                                                                                \
   } while (0)

static uint32_t Le32(const uint8_t *p)
{
   return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

/* A bit writer for the synthetic cases. */
typedef struct {
   uint8_t b[256];
   unsigned pos;
} BW;

static void Put(BW *w, unsigned v, unsigned n)
{
   for (unsigned i = n; i-- > 0;) {
      if ((v >> i) & 1u)
         w->b[w->pos >> 3] |= (uint8_t)(0x80u >> (w->pos & 7u));
      w->pos++;
   }
}

/*
 * An SP I picture of 2x2 MBs with nothing but the header (the parse does
 * not need the MB layer): FRMCNT 2, PTYPE 0 (I, no B frames), BF 7, PQINDEX
 * 5 (implicit: HALFQP follows), TRANSACFRM 1 (10), TRANSACFRM2 0 (0),
 * TRANSDCTAB 1.
 */
static void TestSyntheticI(void)
{
   sunxi_vc1_seq seq;
   memset(&seq, 0, sizeof(seq));
   seq.profile = SUNXI_VC1_PROFILE_MAIN;
   seq.quantizer = SUNXI_VC1_QUANT_IMPLICIT;
   BW w;
   memset(&w, 0, sizeof(w));
   Put(&w, 0, 2);      /* FRMCNT */
   Put(&w, 0, 1);      /* PTYPE: I */
   Put(&w, 0x55, 7);   /* BF */
   Put(&w, 5, 5);      /* PQINDEX */
   Put(&w, 1, 1);      /* HALFQP */
   Put(&w, 2, 2);      /* TRANSACFRM = 1 */
   Put(&w, 0, 1);      /* TRANSACFRM2 = 0 */
   Put(&w, 1, 1);      /* TRANSDCTAB */
   const unsigned end = w.pos;
   uint8_t planes[SUNXI_VC1_BITPLANE_BYTES], scratch[64];
   sunxi_vc1_state st = { 1, 0, 0 };
   sunxi_vc1_picture p;
   int rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 2, w.b, sizeof(w.b), &st, planes, scratch, &p);
   CHECK(rc == SUNXI_VC1_OK, "synthetic I: rc %d", rc);
   CHECK(p.type == SUNXI_VC1_PTYPE_I && p.mb_start_bit == end, "synthetic I: type %u bit %u (want %u)", p.type,
         p.mb_start_bit, end);
   CHECK((p.pic_qp & 31u) == 5u && (p.pic_qp >> 8 & 1u) == 1u && (p.pic_qp >> 9 & 1u) == 1u, "QP 0x%x", p.pic_qp);
   CHECK((p.pic_ctrl >> 12 & 3u) == 1u && (p.pic_ctrl >> 14 & 3u) == 0u && (p.pic_ctrl >> 16 & 1u) == 1u &&
            (p.pic_ctrl >> 17 & 1u) == 1u && (p.pic_ctrl & (1u << 20)) && !(p.pic_ctrl & (1u << 31)),
         "CTRL 0x%x", p.pic_ctrl);
   CHECK(p.ephs == (1u | 1u << 15), "EPHS 0x%x", p.ephs);
}

/*
 * A P picture of 3x2 MBs: MVMODE 1MV (PQUANT 5 <= 12: "1"), SKIPMB as
 * Norm-6 (one 3x2 tile, code for 0b100001 = index 33: 8 bits 0x0A), MVTAB 2,
 * CBPTAB 1, TTMBF 1 + TTFRM 3 (VSTRANSFORM), TRANSACFRM 2, TRANSDCTAB 0.
 */
static void TestSyntheticP(void)
{
   sunxi_vc1_seq seq;
   memset(&seq, 0, sizeof(seq));
   seq.profile = SUNXI_VC1_PROFILE_MAIN;
   seq.quantizer = SUNXI_VC1_QUANT_UNIFORM;
   seq.vstransform = 1;
   BW w;
   memset(&w, 0, sizeof(w));
   Put(&w, 0, 2);      /* FRMCNT */
   Put(&w, 1, 1);      /* PTYPE: P */
   Put(&w, 5, 5);      /* PQINDEX 5 (HALFQP follows: PQINDEX <= 8) */
   Put(&w, 0, 1);      /* HALFQP */
   Put(&w, 1, 1);      /* MVMODE "1": 1MV (low quant) */
   Put(&w, 0, 1);      /* SKIPMB: INVERT 0 */
   Put(&w, 3, 2);      /* IMODE Norm-6 (11) */
   Put(&w, 0x00A, 8);  /* tile code: index 33 */
   Put(&w, 2, 2);      /* MVTAB */
   Put(&w, 1, 2);      /* CBPTAB */
   Put(&w, 1, 1);      /* TTMBF */
   Put(&w, 3, 2);      /* TTFRM */
   Put(&w, 3, 2);      /* TRANSACFRM = 2 (11) */
   Put(&w, 0, 1);      /* TRANSDCTAB */
   const unsigned end = w.pos;
   uint8_t planes[SUNXI_VC1_BITPLANE_BYTES], scratch[64];
   memset(planes, 0xEE, sizeof(planes));
   sunxi_vc1_state st = { 1, 0, 0 };
   sunxi_vc1_picture p;
   int rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 3, 2, w.b, sizeof(w.b), &st, planes, scratch, &p);
   CHECK(rc == SUNXI_VC1_OK, "synthetic P: rc %d", rc);
   CHECK(p.type == SUNXI_VC1_PTYPE_P && p.mb_start_bit == end, "synthetic P: type %u bit %u (want %u)", p.type,
         p.mb_start_bit, end);
   /* 0b100001: MB 0 and MB 5 skipped -> packed 0x21 in the SKIPMB plane (k = 3) */
   CHECK(planes[3 * 0x400] == 0x21 && planes[3 * 0x400 + 1] == 0 && planes[0x1C00 + 3 * 0x400] == 0,
         "SKIPMB packed 0x%02x", planes[3 * 0x400]);
   CHECK(planes[0] == 0xEE, "ACPRED plane untouched");
   CHECK(!(p.pic_ctrl & (1u << 24)) && (p.pic_ctrl & (1u << 31)), "CTRL raw/used bits 0x%x", p.pic_ctrl);
   CHECK((p.pic_ctrl >> 22 & 3u) == 1u && (p.pic_ctrl >> 25 & 1u) == 1u && (p.pic_ctrl >> 26 & 3u) == 3u &&
            (p.pic_ctrl >> 12 & 3u) == 2u && (p.pic_ctrl >> 17 & 1u) == 0u,
         "CTRL 0x%x", p.pic_ctrl);
   CHECK((p.pic_mv >> 16 & 3u) == 2u && (p.pic_mv >> 12 & 3u) == 0u && (p.pic_mv & (1u << 20)), "MV 0x%x", p.pic_mv);
   CHECK(st.rnd == 0u, "RND toggled at P");
}

static uint8_t *ReadFile(const char *path, long *size)
{
   FILE *f = fopen(path, "rb");
   if (!f) {
      perror(path);
      return NULL;
   }
   fseek(f, 0, SEEK_END);
   *size = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint8_t *buf = malloc((size_t)*size + 1u);
   if (!buf || fread(buf, 1, (size_t)*size, f) != (size_t)*size) {
      free(buf);
      buf = NULL;
   }
   fclose(f);
   return buf;
}

/* MSB-first reader for the test's own AP sequence header / entry point parse */
typedef struct {
   const uint8_t *p;
   unsigned pos;
} TR;

static unsigned TGet(TR *r, unsigned n)
{
   unsigned v = 0;
   while (n--) {
      v = v << 1 | ((r->p[r->pos >> 3] >> (7u - (r->pos & 7u))) & 1u);
      r->pos++;
   }
   return v;
}

/*
 * Advanced profile: clip.bin = the ASF packets back to back (ffmpeg -c copy
 * -f rawvideo), sizes = one packet size per line (ffprobe packet=size),
 * extra = the codec private data (sequence header 0x0F + entry point 0x0E).
 * MF hands the accelerator each frame with the 0x0000010D start code in
 * front, which the packets lack; the test adds it the same way.
 */
static int RunAdvanced(const char *binPath, const char *sizesPath, const char *extraPath, bool verbose)
{
   long binSize = 0, extraSize = 0;
   uint8_t *bin = ReadFile(binPath, &binSize), *extra = ReadFile(extraPath, &extraSize);
   FILE *sizes = fopen(sizesPath, "r");
   if (!bin || !extra || !sizes)
      return 2;
   const uint8_t *seqHdr = NULL, *entry = NULL;
   for (long i = 0; i + 4 < extraSize; ++i) {
      if (extra[i] == 0 && extra[i + 1] == 0 && extra[i + 2] == 1) {
         if (extra[i + 3] == 0x0F)
            seqHdr = extra + i + 4;
         else if (extra[i + 3] == 0x0E)
            entry = extra + i + 4;
      }
   }
   CHECK(seqHdr && entry, "no sequence header / entry point in the codec private data");
   if (!seqHdr || !entry)
      return 1;
   sunxi_vc1_seq seq;
   memset(&seq, 0, sizeof(seq));
   seq.profile = SUNXI_VC1_PROFILE_ADVANCED;
   TR r = { seqHdr, 0 };
   CHECK(TGet(&r, 2) == 3u, "sequence header PROFILE");
   (void)TGet(&r, 3 + 2 + 3 + 5);            /* LEVEL, COLORDIFF_FORMAT, FRMRTQ / BITRTQ_POSTPROC */
   seq.postprocflag = (uint8_t)TGet(&r, 1);
   const unsigned cw = (TGet(&r, 12) + 1u) * 2u, ch = (TGet(&r, 12) + 1u) * 2u;
   seq.pulldown = (uint8_t)TGet(&r, 1);
   seq.interlace = (uint8_t)TGet(&r, 1);
   seq.tfcntrflag = (uint8_t)TGet(&r, 1);
   seq.finterpflag = (uint8_t)TGet(&r, 1);
   (void)TGet(&r, 1);
   seq.psf = (uint8_t)TGet(&r, 1);
   if (TGet(&r, 1)) {                        /* DISPLAY_EXT */
      (void)TGet(&r, 14 + 14);
      if (TGet(&r, 1) && TGet(&r, 4) == 15u) /* ASPECT_RATIO_FLAG, ASPECT_RATIO */
         (void)TGet(&r, 16);
      if (TGet(&r, 1))                       /* FRAMERATE_FLAG */
         (void)(TGet(&r, 1) ? TGet(&r, 16) : TGet(&r, 8 + 4));
      if (TGet(&r, 1))                       /* COLOR_FORMAT_FLAG */
         (void)TGet(&r, 24);
   }
   unsigned buckets = 0;
   if (TGet(&r, 1)) {                        /* HRD_PARAM_FLAG */
      buckets = TGet(&r, 5);
      (void)TGet(&r, 8);
      for (unsigned i = 0; i < buckets; ++i)
         (void)TGet(&r, 32);
   }
   r = (TR){ entry, 0 };
   (void)TGet(&r, 2);                        /* BROKEN_LINK, CLOSED_ENTRY */
   seq.panscan = (uint8_t)TGet(&r, 1);
   seq.refdist_flag = (uint8_t)TGet(&r, 1);
   seq.loopfilter = (uint8_t)TGet(&r, 1);
   seq.fastuvmc = (uint8_t)TGet(&r, 1);
   seq.extended_mv = (uint8_t)TGet(&r, 1);
   seq.dquant = (uint8_t)TGet(&r, 2);
   seq.vstransform = (uint8_t)TGet(&r, 1);
   seq.overlap = (uint8_t)TGet(&r, 1);
   seq.quantizer = (uint8_t)TGet(&r, 2);
   for (unsigned i = 0; i < buckets; ++i)
      (void)TGet(&r, 8);                     /* HRD_FULLNESS */
   if (TGet(&r, 1))                          /* CODED_SIZE_FLAG */
      (void)TGet(&r, 24);
   if (seq.extended_mv)
      seq.extended_dmv = (uint8_t)TGet(&r, 1);
   const unsigned rangeMapY = TGet(&r, 1) ? 8u | TGet(&r, 3) : 0u, rangeMapUv = TGet(&r, 1) ? 8u | TGet(&r, 3) : 0u;
   printf("entry point: extended_dmv %u range map Y 0x%x UV 0x%x\n", seq.extended_dmv, rangeMapY, rangeMapUv);
   printf("AP %ux%u: postproc %u pulldown %u interlace %u tfcntr %u finterp %u psf %u panscan %u refdist %u "
          "loopfilter %u fastuvmc %u extmv %u dquant %u vstransform %u overlap %u quantizer %u\n",
          cw, ch, seq.postprocflag, seq.pulldown, seq.interlace, seq.tfcntrflag, seq.finterpflag, seq.psf, seq.panscan,
          seq.refdist_flag, seq.loopfilter, seq.fastuvmc, seq.extended_mv, seq.dquant, seq.vstransform, seq.overlap,
          seq.quantizer);
   const unsigned mbw = (cw + 15) / 16, mbh = (ch + 15) / 16;
   uint8_t *planes = calloc(1, SUNXI_VC1_BITPLANE_BYTES), *scratch = malloc((size_t)mbw * mbh);
   uint8_t *frame = malloc((size_t)binSize + 4u);
   sunxi_vc1_state st = { 1, 0, 0 };
   long pos = 0;
   unsigned n = 0, size, counts[5] = { 0 };
   char types[1024];
   unsigned nt = 0;
   while (fscanf(sizes, "%u", &size) == 1 && pos + (long)size <= binSize) {
      const uint8_t *pk = bin + pos;
      size_t fs = size;
      if (size >= 4 && !pk[0] && !pk[1] && pk[2] == 1) {
         memcpy(frame, pk, size);
      } else {
         frame[0] = 0, frame[1] = 0, frame[2] = 1, frame[3] = 0x0D;
         memcpy(frame + 4, pk, size);
         fs += 4;
      }
      sunxi_vc1_picture p;
      const int rc = sunxi_vc1_parse_picture(&seq, false, ~0u, mbw, mbh, frame, fs, &st, planes, scratch, &p);
      CHECK(rc == SUNXI_VC1_OK, "frame %u (%zu bytes): rc %d", n, fs, rc);
      if (rc == SUNXI_VC1_OK) {
         CHECK(p.mb_start_bit <= fs * 8u, "frame %u: MB layer at bit %u of %zu", n, p.mb_start_bit, fs * 8u);
         counts[p.type]++;
         if (nt < sizeof(types) - 1)
            types[nt++] = "IPBbS"[p.type];
         if (verbose)
            printf("frame %u: %zu bytes, type %u, MB layer at bit %u (first plane %u), PQINDEX %u, CTRL 0x%08x "
                   "QP 0x%08x MV 0x%08x bitplanes %u\n",
                   n, fs, p.type, p.mb_start_bit, p.first_plane_bit, p.pqindex, p.pic_ctrl, p.pic_qp, p.pic_mv,
                   p.bitplanes_used);
      }
      pos += size;
      n++;
   }
   types[nt] = 0;
   printf("%u frames: I %u P %u B %u BI %u skipped %u\n%s\n", n, counts[0], counts[1], counts[2], counts[3], counts[4],
          types);
   fclose(sizes);
   free(frame);
   free(planes);
   free(scratch);
   free(bin);
   free(extra);
   printf("sunxi_vc1_parse_test: %s\n", failures ? "FAILED" : "all passed");
   return failures != 0;
}

int main(int argc, char **argv)
{
   TestSyntheticI();
   TestSyntheticP();
   if (argc < 2) {
      printf("sunxi_vc1_parse_test: synthetic only: %s\n", failures ? "FAILED" : "all passed");
      return failures != 0;
   }
   if (argc >= 5 && !strcmp(argv[2], "--ap"))
      return RunAdvanced(argv[1], argv[3], argv[4], argc > 5 && !strcmp(argv[5], "-v"));
   int maxB = -1;
   bool verbose = false;
   for (int i = 2; i < argc; ++i) {
      if (!strcmp(argv[i], "--max-b") && i + 1 < argc)
         maxB = atoi(argv[++i]);
      else if (!strcmp(argv[i], "-v"))
         verbose = true;
   }
   FILE *f = fopen(argv[1], "rb");
   if (!f) {
      perror(argv[1]);
      return 2;
   }
   fseek(f, 0, SEEK_END);
   const long size = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint8_t *buf = malloc((size_t)size);
   if (!buf || fread(buf, 1, (size_t)size, f) != (size_t)size) {
      fclose(f);
      return 2;
   }
   fclose(f);
   CHECK(size >= 36 && buf[3] == 0xC5 && Le32(buf + 4) == 4u, "not an RCV file");
   if (failures)
      return 1;
   sunxi_vc1_seq seq;
   int rc = sunxi_vc1_parse_struct_c(buf + 8, 4, &seq);
   const unsigned h = Le32(buf + 12), w = Le32(buf + 16);
   printf("STRUCT_C %02x%02x%02x%02x: rc %d profile %u loopfilter %u multires %u fastuvmc %u extmv %u dquant %u "
          "vstransform %u overlap %u syncmarker %u rangered %u maxb %u quantizer %u finterp %u x8 %u; %ux%u\n",
          buf[8], buf[9], buf[10], buf[11], rc, seq.profile, seq.loopfilter, seq.multires, seq.fastuvmc,
          seq.extended_mv, seq.dquant, seq.vstransform, seq.overlap, seq.syncmarker, seq.rangered, seq.max_b_frames,
          seq.quantizer, seq.finterpflag, seq.res_x8, w, h);
   CHECK(rc == SUNXI_VC1_OK, "STRUCT_C");
   if (maxB >= 0)
      seq.max_b_frames = (uint8_t)maxB;
   const unsigned mbw = (w + 15) / 16, mbh = (h + 15) / 16;
   uint8_t *planes = calloc(1, SUNXI_VC1_BITPLANE_BYTES), *scratch = malloc((size_t)mbw * mbh);
   sunxi_vc1_state st = { 1, 0, 0 };
   size_t pos = 36;
   unsigned n = 0, counts[5] = { 0 };
   char types[1024];
   unsigned nt = 0;
   while (pos + 8 <= (size_t)size) {
      const uint32_t fs = Le32(buf + pos) & 0x00FFFFFFu;
      pos += 8;
      if (pos + fs > (size_t)size)
         break;
      if (fs <= 1u) {
         /* a skipped P picture (no data or one byte) */
         counts[SUNXI_VC1_PTYPE_SKIPPED]++;
         if (nt < sizeof(types) - 1)
            types[nt++] = 'S';
         pos += fs;
         n++;
         continue;
      }
      sunxi_vc1_picture p;
      rc = sunxi_vc1_parse_picture(&seq, false, ~0u, mbw, mbh, buf + pos, fs, &st, planes, scratch, &p);
      CHECK(rc == SUNXI_VC1_OK, "frame %u (%u bytes): rc %d", n, fs, rc);
      if (rc == SUNXI_VC1_OK) {
         CHECK(p.mb_start_bit < fs * 8u, "frame %u: MB layer at bit %u of %u", n, p.mb_start_bit, fs * 8u);
         counts[p.type]++;
         if (nt < sizeof(types) - 1)
            types[nt++] = "IPBbS"[p.type];
         if (verbose)
            printf("frame %u: %u bytes, type %u, MB layer at bit %u (first plane %u), PQINDEX %u, CTRL 0x%08x QP 0x%08x MV 0x%08x "
                   "IC 0x%08x bitplanes %u\n",
                   n, fs, p.type, p.mb_start_bit, p.first_plane_bit, p.pqindex, p.pic_ctrl, p.pic_qp, p.pic_mv, p.intencomp,
                   p.bitplanes_used);
      }
      pos += fs;
      n++;
   }
   types[nt] = 0;
   printf("%u frames: I %u P %u B %u BI %u skipped %u\n%s\n", n, counts[0], counts[1], counts[2], counts[3], counts[4],
          types);
   free(planes);
   free(scratch);
   free(buf);
   printf("sunxi_vc1_parse_test: %s\n", failures ? "FAILED" : "all passed");
   return failures != 0;
}
