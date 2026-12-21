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
   sunxi_vc1_state st = { .rnd = 1 };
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
   sunxi_vc1_state st = { .rnd = 1 };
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

static void TestMultiRes(void)
{
   sunxi_vc1_seq seq = { .profile = SUNXI_VC1_PROFILE_MAIN, .multires = 1 };
   sunxi_vc1_state st = { 0 };
   sunxi_vc1_picture p;
   uint8_t planes[SUNXI_VC1_BITPLANE_BYTES] = { 0 }, scratch[15];
   CHECK(sunxi_vc1_mbs(5, true) == 3 && sunxi_vc1_mbs(3, true) == 2 &&
         sunxi_vc1_mbs(5, false) == 5, "odd MB rounding");
   for (unsigned i = 0; i < 4; ++i) {
      const unsigned mode = (i + 1u) & 3u;
      BW w = { 0 };
      Put(&w, 0, 3);        /* FRMCNT and I */
      Put(&w, 64, 7);       /* BF */
      Put(&w, 12, 5);
      Put(&w, mode, 2);
      Put(&w, 1, 3);
      int rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 5, 3, w.b, 3, &st, planes, scratch, &p);
      CHECK(!rc && st.have_resolution && p.respic == mode && p.mb_start_bit == w.pos, "I mode %u", mode);
      for (unsigned j = 0; j < 4; ++j) {
         BW pred = { 0 };
         Put(&pred, 1, 3);  /* FRMCNT and P */
         Put(&pred, 12, 5);
         Put(&pred, j, 2);
         Put(&pred, 1, 1);  /* 1MV */
         Put(&pred, 0, 5);  /* SKIPMB raw */
         Put(&pred, 0, 4);
         Put(&pred, 1, 2);
         rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 5, 3, pred.b, 3, &st, planes, scratch, &p);
         CHECK(st.respic == mode && (j == mode ? !rc && p.mb_start_bit == pred.pos : rc == SUNXI_VC1_ERR),
               "I resolution %u followed by P %u", mode, j);
      }
      /* BI has BFRACTION 1111111 and no RESPIC. */
      BW bi = { 0 };
      Put(&bi, 0, 4);
      Put(&bi, 127, 7);
      Put(&bi, 64, 7);
      Put(&bi, 12, 5);
      Put(&bi, 1, 3);
      seq.max_b_frames = 1;
      rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 5, 3, bi.b, 4, &st, planes, scratch, &p);
      CHECK(!rc && p.type == SUNXI_VC1_PTYPE_BI && p.respic == mode && p.mb_start_bit == bi.pos, "BI mode %u", mode);
      seq.max_b_frames = 0;
   }
   const uint8_t uv[] = {0,200,16,184, 32,168,48,152};
   uint8_t out[40];
   memset(out, 0xff, sizeof(out));
   sunxi_vc1_expand_plane(out, 10, uv, 4, 4, 4, 2, 3);
   for (unsigned y = 0; y < 4; ++y) {
      for (unsigned x = 0; x < 4; ++x) {
         const unsigned v = (unsigned[]){0,8,24,32}[y] + (unsigned[]){0,8,16,16}[x];
         CHECK(out[10*y+2*x] == v && out[10*y+2*x+1] == 200u-v, "UV phase (%u,%u)", x, y);
      }
      CHECK(out[10*y+8] == 255 && out[10*y+9] == 255, "padding row %u", y);
   }
}

static void TestSlices(void)
{
   /* Six repeated bits (101010), followed by an MB byte. */
   uint8_t a[] = {0,0,1,13,0xa9, 0,0,1,11,0,0xea,0x85, 0,0,1,11,1,0x20};
   const uint8_t expected[] = {0,0,1,13,0xa9, 0,0,1,11,0,0xa1,0x40, 0,0,1,11,1,0x20};
   uint8_t out[64], *storage = NULL;
   const uint8_t *ptr;
   unsigned removed;
   size_t len;
   int rc = sunxi_vc1_copy_ap(a, sizeof(a), 6, 3, out, sizeof(out), &len, &removed);
   CHECK(!rc && len == sizeof(expected) && removed == 1 && !memcmp(out, expected, len), "repeat header");
   CHECK(sunxi_vc1_copy_ap(a, sizeof(a), 6, 3, out, sizeof(expected) - 1, &len, &removed), "short output");
   CHECK(sunxi_vc1_copy_ap(a, 11, 6, 3, out, sizeof(out), &len, &removed), "missing MB data");
   a[10] ^= 1;
   CHECK(sunxi_vc1_copy_ap(a, sizeof(a), 6, 3, out, sizeof(out), &len, &removed), "different header");
   a[10] ^= 1;
   sunxi_vc1_slice s[] = {{0,40}, {5,56}, {12,48}};
#define JOIN() sunxi_vc1_join_slices(a, sizeof(a), s, 3, 3, false, false, &ptr, &len, &storage)
   CHECK(!JOIN() && ptr == a && !storage && len == sizeof(a), "contiguous picture");
   s[2].offset--;
   CHECK(JOIN(), "overlap");
   s[2].offset++;
   s[2].bits = 49;
   CHECK(JOIN(), "outside input");
   s[2].bits = 42;
   CHECK(JOIN(), "truncated slice");
   s[2].bits = 48;
   a[16] = 0;
   a[17] = 0x80;
   CHECK(JOIN(), "repeated row");
   a[17] = 0;
   CHECK(JOIN(), "decreasing row");
   a[15] = 0x0e;
   CHECK(JOIN(), "unexpected entry point");
   a[15] = 0x0c;
   CHECK(JOIN(), "field in frame");
   CHECK(!sunxi_vc1_join_slices(a, sizeof(a), s, 3, 4, true, false, &ptr, &len, &storage), "field pair");
   CHECK(!sunxi_vc1_join_slices(a, sizeof(a), s + 2, 1, 4, true, true, &ptr, &len, &storage), "second field");
#undef JOIN
}

/* Exercise both DXVA layouts on the same escaped picture, including
 * stream padding between the host's slice entries. */
static void CheckSlices(const uint8_t *frame, size_t size, unsigned rows, const sunxi_vc1_picture *p)
{
   sunxi_vc1_slice s[256] = {{0,0}};
   unsigned count = 1;
   for (size_t i = 4; i + 4u <= size; ++i) {
      if (frame[i] || frame[i+1] || frame[i+2] != 1 || (frame[i+3] != 11 && frame[i+3] != 12))
         continue;
      if (count == 256) {
         CHECK(false, "excess slice count");
         return;
      }
      s[count].offset = (uint32_t)i;
      ++count;
   }
   if (count == 1)
      return;
   uint8_t *padded = malloc(size + 7u * count);
   if (!padded) {
      CHECK(false, "allocation");
      return;
   }
   size_t pos = 0;
   for (unsigned i = 0; i < count; ++i) {
      size_t n = (i + 1 == count ? size : s[i+1].offset) - s[i].offset;
      s[i].bits = (uint32_t)n * 8u;
      memset(padded + pos, 0xff, 7);
      pos += 7;
      memcpy(padded + pos, frame + s[i].offset, n);
      pos += n;
   }
   for (unsigned pad = 0; pad < 2; ++pad) {
      const uint8_t *data;
      uint8_t *storage = NULL;
      size_t bytes;
      if (pad)
         for (unsigned i = 0; i < count; ++i)
            s[i].offset += 7u * (i + 1u);
      int rc = sunxi_vc1_join_slices(pad ? padded : frame, pad ? pos : size, s, count, rows, p->field_picture,
                                    false, &data, &bytes, &storage);
      CHECK(!rc && bytes == size && (pad ? data == storage : data == frame && !storage) && !memcmp(data, frame, size),
            "join %u entries (padding %u)", count, pad);
      free(storage);
   }
   free(padded);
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
   uint8_t *output = malloc(2u * ((size_t)binSize + 4u));
   unsigned repeats = 0;
   sunxi_vc1_state st = { .rnd = 1 };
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
      const size_t split = sunxi_vc1_field_offset(frame, fs);
      const int rc = sunxi_vc1_parse_picture(&seq, false, ~0u, mbw, mbh, frame, split, &st, planes, scratch, &p);
      CHECK(rc == SUNXI_VC1_OK, "frame %u (%zu bytes): rc %d", n, fs, rc);
      if (rc == SUNXI_VC1_OK) {
         CHECK(p.mb_start_bit <= fs * 8u, "frame %u: MB layer at bit %u of %zu", n, p.mb_start_bit, fs * 8u);
         counts[p.type]++;
         CHECK(p.field_picture == (split < fs), "field start code mismatch on frame %u", n);
         CheckSlices(frame, fs, mbh, &p);
         unsigned removed = 0;
         size_t written = 0;
         int copy = sunxi_vc1_copy_ap(frame, split, p.ap_header_bits, p.field_picture ? (mbh + 1u) / 2u : mbh,
                                      output, split * 2u, &written, &removed);
         CHECK(!copy && (removed || (written == split && !memcmp(output, frame, split))), "AP copy frame %u", n);
         repeats += removed;
         if (split < fs) {
            sunxi_vc1_picture q;
            const int rc2 = sunxi_vc1_parse_picture(&seq, false, ~0u, mbw, mbh, frame + split, fs - split,
                                                     &st, planes, scratch, &q);
            CHECK(rc2 == SUNXI_VC1_OK && q.second_field && p.bottom_field != q.bottom_field && !st.pending_field,
                  "second field of frame %u: rc %d", n, rc2);
            if (!rc2 && verbose)
               printf("pair %u: %u/%u offsets %u,%u / %u,%u interlace %08x %08x\n", n, p.type, q.type,
                      p.first_plane_bit, p.mb_start_bit, q.first_plane_bit, q.mb_start_bit, p.interlace, q.interlace);
         }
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
   printf("%u repeated slice headers removed\n", repeats);
   free(output);
   free(frame);
   free(planes);
   free(scratch);
   free(bin);
   free(extra);
   printf("sunxi_vc1_parse_test: %s\n", failures ? "FAILED" : "all passed");
   return failures != 0;
}

static void TestInterlacedFrames(void)
{
   sunxi_vc1_seq seq = { .profile = SUNXI_VC1_PROFILE_ADVANCED, .interlace = 1,
                         .extended_mv = 1, .extended_dmv = 1, .finterpflag = 1 };
   sunxi_vc1_state st = { 0 };
   uint8_t planes[SUNXI_VC1_BITPLANE_BYTES] = { 0 }, scratch[4];
   sunxi_vc1_picture p;
   for (unsigned type = 0; type <= SUNXI_VC1_PTYPE_B; ++type) {
      BW w = { 0 };
      Put(&w, 0x10d, 32);
      Put(&w, 2, 2);                      /* FCM 10 */
      const bool intra = type == SUNXI_VC1_PTYPE_I, pred = type == SUNXI_VC1_PTYPE_P;
      Put(&w, intra ? 6 : pred ? 0 : 2, intra ? 3 : pred ? 1 : 2);
      Put(&w, 2, 2);                      /* RNDCTRL, UVSAMP, no INTERPFRM */
      Put(&w, 12, 5);                     /* PQINDEX */
      if (!intra) {
         if (!pred)
            Put(&w, 2, 3);                /* BFRACTION after PQINDEX */
         Put(&w, 0, 1);                   /* MVRANGE */
         Put(&w, 6, 3);                   /* DMVRANGE = 2 */
         if (pred)
            Put(&w, 1, 1);                /* 4MVSWITCH */
         Put(&w, 0, 1);                   /* INTCOMP */
      }
      const unsigned first = w.pos;
      if (intra)
         Put(&w, 0x16, 6);                /* FIELDTX: NORM2, pairs 11 and 00 */
      else if (!pred)
         Put(&w, 0, 5);                   /* raw DIRECTMB */
      Put(&w, 0, 5);                      /* raw ACPRED or SKIPMB */
      if (!intra) {
         Put(&w, 1, 2);                   /* MBMODETAB */
         Put(&w, 2, 2);                   /* IMVTAB */
         Put(&w, 5, 3);                   /* ICBPTAB */
         Put(&w, 3, 2);                   /* 2MVBPTAB */
         Put(&w, 2, 2);                   /* 4MVBPTAB */
      }
      Put(&w, 1, intra ? 3 : 2);           /* TRANSACFRM(2), TRANSDCTAB */
      const size_t bytes = (w.pos + 7u) / 8u;
      const int rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 2, w.b, bytes, &st, planes, scratch, &p);
      CHECK(rc == SUNXI_VC1_OK && p.type == type && p.interlaced_frame && (p.pic_ctrl & 0x30) == 0x20,
            "interlaced frame type %u, rc %d", type, rc);
      CHECK(p.first_plane_bit == first && p.mb_start_bit == w.pos, "FCM 10 offsets for %u", type);
      if (intra)
         CHECK(p.bitplanes_used && !(p.interlace & 1) && planes[0x1400] == 3, "FIELDTX packing");
      else
         CHECK(p.interlace == (0x100b5215u | (pred ? 8u : 0u)), "interlace tables %#x", p.interlace);
      if (type == SUNXI_VC1_PTYPE_B)
         CHECK(p.bfraction_index == 2, "interlaced B fraction");
      CHECK(((p.pic_mv >> 12) & 3u) == (unsigned)pred, "mixed MV and 4MVSWITCH must agree");
      const sunxi_vc1_state saved = st;
      CHECK(sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 2, w.b, bytes - 1, &st, planes, scratch, &p) ==
               SUNXI_VC1_ERR && st.rnd == saved.rnd && st.last_p_ic == saved.last_p_ic &&
               st.last_p_intencomp == saved.last_p_intencomp, "truncated FCM 10 header");
      w.b[3] = 0x0c;
      CHECK(sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 2, w.b, bytes, &st, planes, scratch, &p) ==
               SUNXI_VC1_ERR, "orphan second field");
   }
}

/* A bottom-first I/P pair. The second header starts at PQINDEX and inherits
 * REFDIST, RNDCTRL and its picture type from the first field. */
static void TestFieldIntensity(void)
{
   const sunxi_vc1_seq seq = { .profile = SUNXI_VC1_PROFILE_ADVANCED, .interlace = 1 };
   uint8_t planes[SUNXI_VC1_BITPLANE_BYTES] = { 0 }, scratch[8];
   sunxi_vc1_picture p;
   const uint32_t prev = 0x40200224u;
   sunxi_vc1_state st = { .field_ic = { 0, prev } };
   const uint32_t words[] = { 0x40200226u, 0xbc1a0020u };
   for (unsigned i = 0; i < 4; ++i) {
      const bool second = i & 1u;
      BW w = { 0 };
      Put(&w, second ? 0x10c : 0x10d, 32);
      if (!second) {
         Put(&w, 3, 2);                       /* FCM 11 */
         Put(&w, i ? 4 : 3, 3);              /* PP then BB */
         Put(&w, 2, 2);                       /* RNDCTRL and UVSAMP */
         if (i)
            Put(&w, 0, 3);                    /* BFRACTION 1/2 */
      }
      Put(&w, 12, 5);
      if (i < 2) {
         Put(&w, 1, 1);                       /* NUMREF */
         Put(&w, 1, 4);                       /* MVMODE IC */
         Put(&w, 1, 1);                       /* MVMODE2 1MV */
         Put(&w, i, 2);                       /* top, then bottom */
         Put(&w, i ? 26 : 38, 6);
         Put(&w, i ? 60 : 2, 6);
      } else {
         Put(&w, 1, 1);                       /* MVMODE 1MV */
         Put(&w, 0, 5);                       /* FORWARDMB raw */
      }
      Put(&w, 0x101, 9);                      /* MBMODETAB, IMVTAB, ICBPTAB */
      Put(&w, 1, 2);
      const unsigned bytes = (w.pos + 7u) / 8u;
      const sunxi_vc1_state before = st;
      int rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 4, w.b, bytes - 1u, &st, planes, scratch, &p);
      CHECK(rc == SUNXI_VC1_ERR && !memcmp(&st, &before, sizeof(st)), "truncated IC field %u", i);
      rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 4, w.b, bytes, &st, planes, scratch, &p);
      const uint32_t current = words[i ? 1 : 0];
      CHECK(!rc && p.intensity_comp && p.mb_start_bit == w.pos && !(p.pic_mv & (1u << 14)) &&
            p.intencomp == (current & 0x3f3f3f3fu) && ((p.interlace >> 26) & 3u) == (current >> 30),
            "IC field %u parse rc %d, word %#x", i, rc, p.intencomp);
      CHECK(p.ic_b0 == (i ? words[0] : 0u) && p.ic_f0 == (second ? 0u : prev), "IC history %u", i);
      if (i >= 1)
         CHECK(st.field_ic[0] == words[0] && st.field_ic[1] == words[1], "anchor changed at %u", i);
   }
}

static void TestFieldPair(void)
{
   const uint8_t pair[] = { 0, 0, 1, 13, 0, 0, 3, 1, 12, 0, 0, 1, 12, 0x47 };
   CHECK(sunxi_vc1_field_offset(pair, sizeof(pair)) == 9, "field marker after an escaped prefix");
   CHECK(sunxi_vc1_field_offset(pair, 12) == 12, "partial start code");
   sunxi_vc1_seq seq = { .profile = SUNXI_VC1_PROFILE_ADVANCED, .interlace = 1,
                         .pulldown = 1, .refdist_flag = 1 };
   uint8_t planes[SUNXI_VC1_BITPLANE_BYTES] = { 0 }, scratch[8];
   sunxi_vc1_picture p;
   sunxi_vc1_state st = { 0 };
   BW first = { 0 }, second = { 0 };
   Put(&first, 0x10d, 32);
   Put(&first, 3, 2);                      /* FCM 11 */
   Put(&first, 1, 3);                      /* I/P */
   Put(&first, 0, 2);                      /* TFF, RFF */
   Put(&first, 2, 2);                      /* RNDCTRL, UVSAMP */
   Put(&first, 2, 2);                      /* REFDIST */
   Put(&first, 12, 5);
   Put(&first, 0x16, 6);                   /* ACPRED NORM2 for 2x2, half a frame */
   Put(&first, 1, 3);
   Put(&second, 0x10c, 32);
   Put(&second, 12, 5);
   Put(&second, 1, 2);                     /* NUMREF=0, REFFIELD=1 */
   Put(&second, 1, 1);                     /* 1MV */
   Put(&second, 5, 3);
   Put(&second, 2, 2);
   Put(&second, 3, 3);
   Put(&second, 1, 2);
   int rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 4, first.b, (first.pos + 7) / 8, &st, planes, scratch, &p);
   CHECK(!rc && p.field_picture && p.bottom_field && !p.second_field && p.type == SUNXI_VC1_PTYPE_I &&
         (p.pic_ctrl & 0xf0) == 0x70 && p.mb_start_bit == first.pos && planes[0] == 3 && st.pending_field,
         "bottom I field");
   rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 4, second.b, 5, &st, planes, scratch, &p);
   CHECK(rc == SUNXI_VC1_ERR && st.pending_field, "short second header must not consume the first field");
   rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 4, second.b, (second.pos + 7) / 8, &st, planes, scratch, &p);
   CHECK(!rc && p.field_picture && !p.bottom_field && p.second_field && p.type == SUNXI_VC1_PTYPE_P &&
         (p.pic_ctrl & 0x200f0) == 0x200b0 && p.mb_start_bit == second.pos && p.interlace == 0x12203251 &&
         !st.pending_field, "paired top P field (rc %d, interlace %#x)", rc, p.interlace);
   rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 4, second.b, (second.pos + 7) / 8, &st, planes, scratch, &p);
   CHECK(rc == SUNXI_VC1_ERR, "duplicate second field");
}

static void TestPanScan(void)
{
   /* Skipped P still carries the complete display window syntax. */
   static const struct {
      uint8_t interlace, psf, pulldown, repeat, windows;
   } cases[] = {
      { 0, 0, 0, 0, 1 }, { 0, 0, 1, 3, 4 }, { 1, 0, 0, 0, 2 },
      { 1, 0, 1, 2, 2 }, { 1, 0, 1, 1, 3 }, { 1, 1, 1, 2, 3 },
   };
   uint8_t planes[SUNXI_VC1_BITPLANE_BYTES] = { 0 }, scratch[4];
   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      sunxi_vc1_seq seq = { .profile = SUNXI_VC1_PROFILE_ADVANCED, .panscan = 1,
                            .interlace = cases[i].interlace, .psf = cases[i].psf,
                            .pulldown = cases[i].pulldown };
      sunxi_vc1_state st = { 0 };
      sunxi_vc1_picture p;
      BW w = { 0 };
      Put(&w, 0x10d, 32);
      if (seq.interlace)
         Put(&w, 0, 1);                   /* FCM 0 */
      Put(&w, 15, 4);                     /* SKIPPED */
      if (seq.pulldown)
         Put(&w, cases[i].repeat, 2);
      Put(&w, 1, 1);
      for (unsigned j = 0; j < cases[i].windows; ++j) {
         Put(&w, 32, 18);
         Put(&w, 16, 18);
         Put(&w, 24, 14);
         Put(&w, 20, 14);
      }
      const size_t bytes = (w.pos + 7u) / 8u;
      int rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 2, w.b, bytes, &st, planes, scratch, &p);
      CHECK(!rc && p.type == SUNXI_VC1_PTYPE_SKIPPED && p.mb_start_bit == w.pos,
            "pan-scan windows %u (case %u)", cases[i].windows, i);
      rc = sunxi_vc1_parse_picture(&seq, false, ~0u, 2, 2, w.b, bytes - 1, &st, planes, scratch, &p);
      CHECK(rc == SUNXI_VC1_ERR, "truncated window %u", i);
   }
}

int main(int argc, char **argv)
{
   TestSyntheticI();
   TestSyntheticP();
   TestInterlacedFrames();
   TestFieldPair();
   TestFieldIntensity();
   TestPanScan();
   TestSlices();
   TestMultiRes();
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
   sunxi_vc1_state st = { .rnd = 1 };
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
