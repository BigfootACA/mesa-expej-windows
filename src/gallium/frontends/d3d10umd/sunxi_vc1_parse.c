/*
 * sunxi_vc1_parse.c: VC-1 Simple / Main profile picture headers and
 * bitplanes for the A733 VC-1 block. Contract: sunxi_vc1_parse.h.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#include <string.h>

#include "sunxi_vc1_parse.h"

/* ---- bits ------------------------------------------------------------------------------ */

typedef struct {
   const uint8_t *p;
   size_t bits;
   size_t pos;
   bool over;
   size_t first_plane;   /* where the first bitplane field starts, SIZE_MAX if none */
} BR;

static unsigned Get1(BR *b)
{
   if (b->pos >= b->bits) {
      b->over = true;
      return 0u;
   }
   const unsigned v = (b->p[b->pos >> 3] >> (7u - (b->pos & 7u))) & 1u;
   b->pos++;
   return v;
}

static unsigned Get(BR *b, unsigned n)
{
   unsigned v = 0;
   for (unsigned i = 0; i < n; ++i)
      v = (v << 1) | Get1(b);
   return v;
}

/* FFmpeg's get_unary(): bits until one equals stop (consumed) or len were read; the count. */
static unsigned Unary(BR *b, unsigned stop, unsigned len)
{
   unsigned i = 0;
   while (i < len && Get1(b) != stop)
      ++i;
   return i;
}

/* decode012: 0 -> 0, 10 -> 1, 11 -> 2 */
static unsigned Decode012(BR *b)
{
   if (!Get1(b))
      return 0u;
   return Get1(b) ? 2u : 1u;
}

/* A VLC of count entries (codes / lengths, MSB first); the entry index, -1 for none. */
static int Vlc(BR *b, const uint16_t *codes, const uint8_t *lens, unsigned count, unsigned maxLen)
{
   unsigned code = 0;
   for (unsigned len = 1; len <= maxLen; ++len) {
      code = (code << 1) | Get1(b);
      if (b->over)
         return -1;
      for (unsigned i = 0; i < count; ++i)
         if (lens[i] == len && codes[i] == code)
            return (int)i;
   }
   return -1;
}

/* ---- tables (SMPTE 421M; the same values as FFmpeg's vc1_vlc_data.h / vc1data.c) -------- */

enum { IMODE_RAW, IMODE_NORM2, IMODE_DIFF2, IMODE_NORM6, IMODE_DIFF6, IMODE_ROWSKIP, IMODE_COLSKIP };

/* Table 69: IMODE */
static const uint16_t kImodeCodes[7] = { 0, 2, 1, 3, 1, 2, 3 };
static const uint8_t kImodeLens[7] = { 4, 2, 3, 2, 4, 3, 3 };

/* Table 80: Norm-2 / Diff-2 (bit 0 = the first MB of the pair) */
static const uint16_t kNorm2Codes[4] = { 0, 4, 5, 3 };
static const uint8_t kNorm2Lens[4] = { 1, 3, 3, 2 };

/* Table 81: Norm-6 / Diff-6 (bit k = MB k of the tile) */
static const uint16_t kNorm6Codes[64] = {
   0x001, 0x002, 0x003, 0x000, 0x004, 0x001, 0x002, 0x047, 0x005, 0x003, 0x004, 0x04B, 0x005, 0x04D, 0x04E, 0x30E,
   0x006, 0x006, 0x007, 0x053, 0x008, 0x055, 0x056, 0x30D, 0x009, 0x059, 0x05A, 0x30C, 0x05C, 0x30B, 0x30A, 0x037,
   0x007, 0x00A, 0x00B, 0x043, 0x00C, 0x045, 0x046, 0x309, 0x00D, 0x049, 0x04A, 0x308, 0x04C, 0x307, 0x306, 0x036,
   0x00E, 0x051, 0x052, 0x305, 0x054, 0x304, 0x303, 0x035, 0x058, 0x302, 0x301, 0x034, 0x300, 0x033, 0x032, 0x007,
};
static const uint8_t kNorm6Lens[64] = {
   1,  4,  4,  8,  4,  8,  8, 10,  4,  8,  8, 10,  8, 10, 10, 13,
   4,  8,  8, 10,  8, 10, 10, 13,  8, 10, 10, 13, 10, 13, 13,  9,
   4,  8,  8, 10,  8, 10, 10, 13,  8, 10, 10, 13, 10, 13, 13,  9,
   8, 10, 10, 13, 10, 13, 13,  9, 10, 13, 13,  9, 13,  9,  9,  6,
};

/* PQINDEX -> PQUANT: [0] implicit quantizer, [1] explicit / uniform / non-uniform (§7.1.1.6) */
static const uint8_t kPquant[2][32] = {
   { 0, 1, 2, 3, 4, 5, 6, 7, 8, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 29, 31 },
   { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 },
};

/* MVMODE (§7.1.1.32) in the engine's code (notes §2.5): 0 1MV, 1 mixed-MV, 2 1MV half-pel, 3 1MV half-pel bilinear */
enum { MV_1MV = 0, MV_MIXED = 1, MV_HPEL = 2, MV_HPEL_BILIN = 3, MV_IC = 4 };
static const uint8_t kMvMode[2][5] = {          /* [PQUANT <= 12] */
   { MV_HPEL_BILIN, MV_1MV, MV_HPEL, MV_IC, MV_MIXED },
   { MV_1MV, MV_MIXED, MV_HPEL, MV_IC, MV_HPEL_BILIN },
};
static const uint8_t kMvMode2[2][4] = {
   { MV_HPEL_BILIN, MV_1MV, MV_HPEL, MV_MIXED },
   { MV_1MV, MV_MIXED, MV_HPEL, MV_HPEL_BILIN },
};

/* BFRACTION (Table 40) as the engine's 8-bit fraction (round(256 num / den)), notes §2.5 */
static const uint8_t kBfractionHw[21] = {
   0x80, 0x55, 0xAA, 0x40, 0xC0, 0x33, 0x66, 0x99, 0xCC, 0x2B, 0xD7,
   0x25, 0x4A, 0x6F, 0x94, 0xB9, 0xDE, 0x20, 0x60, 0xA0, 0xE0,
};
#define BFRACTION_LT_HALF_MASK 0x00663A6Au   /* the fractions below 1/2 (and the two reserved codes) */
#define BFRACTION_INVALID 21u
#define BFRACTION_BI 22u

/* ---- bitplanes (§8.7) ------------------------------------------------------------------ */

enum { PLANE_ACPRED, PLANE_OVERFLAGS, PLANE_MVTYPEMB, PLANE_SKIPMB, PLANE_DIRECTMB, PLANE_FIELDTX, PLANE_FORWARDMB };

static void RowSkip(BR *b, uint8_t *plane, unsigned w, unsigned h, unsigned stride)
{
   for (unsigned y = 0; y < h; ++y, plane += stride) {
      if (!Get1(b))
         memset(plane, 0, w);
      else
         for (unsigned x = 0; x < w; ++x)
            plane[x] = (uint8_t)Get1(b);
   }
}

static void ColSkip(BR *b, uint8_t *plane, unsigned w, unsigned h, unsigned stride)
{
   for (unsigned x = 0; x < w; ++x, ++plane) {
      if (!Get1(b))
         for (unsigned y = 0; y < h; ++y)
            plane[y * stride] = 0;
      else
         for (unsigned y = 0; y < h; ++y)
            plane[y * stride] = (uint8_t)Get1(b);
   }
}

/* One bitplane into plane (w x h bytes, 0/1); *raw: IMODE raw (the engine reads the bits per MB). */
static int Bitplane(BR *b, uint8_t *plane, unsigned w, unsigned h, bool *raw)
{
   const unsigned stride = w;
   const unsigned invert = Get1(b);
   const int imode = Vlc(b, kImodeCodes, kImodeLens, 7, 4);
   if (imode < 0)
      return SUNXI_VC1_ERR;
   *raw = imode == IMODE_RAW;
   if (*raw)
      return SUNXI_VC1_OK;
   memset(plane, 0, (size_t)w * h);
   switch (imode) {
   case IMODE_NORM2:
   case IMODE_DIFF2: {
      /* the plane as one line in raster order, pairs; an odd count starts with one raw bit */
      const unsigned n = w * h;
      unsigned i = 0;
      if (n & 1u)
         plane[i++] = (uint8_t)Get1(b);
      for (; i < n; i += 2) {
         const int code = Vlc(b, kNorm2Codes, kNorm2Lens, 4, 3);
         if (code < 0)
            return SUNXI_VC1_ERR;
         plane[i] = (uint8_t)(code & 1);
         plane[i + 1] = (uint8_t)(code >> 1);
      }
      break;
   }
   case IMODE_NORM6:
   case IMODE_DIFF6:
      if (h % 3u == 0u && w % 3u != 0u) {
         /* 2x3 tiles (2 wide, 3 high), a leftover first column by column-skip */
         for (unsigned y = 0; y < h; y += 3) {
            uint8_t *row = plane + (size_t)y * stride;
            for (unsigned x = w & 1u; x < w; x += 2) {
               const int code = Vlc(b, kNorm6Codes, kNorm6Lens, 64, 13);
               if (code < 0)
                  return SUNXI_VC1_ERR;
               row[x] = code & 1;
               row[x + 1] = (code >> 1) & 1;
               row[x + stride] = (code >> 2) & 1;
               row[x + 1 + stride] = (code >> 3) & 1;
               row[x + 2 * stride] = (code >> 4) & 1;
               row[x + 1 + 2 * stride] = (code >> 5) & 1;
            }
         }
         if (w & 1u)
            ColSkip(b, plane, 1, h, stride);
      } else {
         /* 3x2 tiles, leftover columns by column-skip, a leftover first row by row-skip */
         for (unsigned y = h & 1u; y < h; y += 2) {
            uint8_t *row = plane + (size_t)y * stride;
            for (unsigned x = w % 3u; x < w; x += 3) {
               const int code = Vlc(b, kNorm6Codes, kNorm6Lens, 64, 13);
               if (code < 0)
                  return SUNXI_VC1_ERR;
               row[x] = code & 1;
               row[x + 1] = (code >> 1) & 1;
               row[x + 2] = (code >> 2) & 1;
               row[x + stride] = (code >> 3) & 1;
               row[x + 1 + stride] = (code >> 4) & 1;
               row[x + 2 + stride] = (code >> 5) & 1;
            }
         }
         const unsigned x0 = w % 3u;
         if (x0)
            ColSkip(b, plane, x0, h, stride);
         if (h & 1u)
            RowSkip(b, plane + x0, w - x0, 1, stride);
      }
      break;
   case IMODE_ROWSKIP:
      RowSkip(b, plane, w, h, stride);
      break;
   case IMODE_COLSKIP:
      ColSkip(b, plane, w, h, stride);
      break;
   default:
      return SUNXI_VC1_ERR;
   }
   if (b->over)
      return SUNXI_VC1_ERR;

   if (imode == IMODE_DIFF2 || imode == IMODE_DIFF6) {
      /* §8.7.3.8: the differential operator, with INVERT as the predictor at the corner and where neighbours differ */
      uint8_t *p = plane;
      p[0] ^= (uint8_t)invert;
      for (unsigned x = 1; x < w; ++x)
         p[x] ^= p[x - 1];
      for (unsigned y = 1; y < h; ++y) {
         const uint8_t *up = p;
         p += stride;
         p[0] ^= up[0];
         for (unsigned x = 1; x < w; ++x) {
            if (p[x - 1] != up[x])
               p[x] ^= (uint8_t)invert;
            else
               p[x] ^= p[x - 1];
         }
      }
   } else if (invert) {
      for (size_t i = 0; i < (size_t)w * h; ++i)
         plane[i] = !plane[i];
   }
   return SUNXI_VC1_OK;
}

/* Plane k into the engine's buffer: 1 bit per MB, LSB first, raster order, halves at k*1K and 0x1C00 + k*1K. */
static void PackPlane(uint8_t *buf, unsigned k, const uint8_t *plane, unsigned mbs)
{
   uint8_t *lo = buf + k * 0x400u, *hi = buf + 0x1C00u + k * 0x400u;
   memset(lo, 0, 0x400);
   memset(hi, 0, 0x400);
   for (unsigned i = 0; i < mbs; ++i) {
      if (!plane[i])
         continue;
      const unsigned byte = i >> 3;
      uint8_t *dst = byte < 0x400u ? lo + byte : hi + (byte - 0x400u);
      *dst |= (uint8_t)(1u << (i & 7u));
   }
}

/* ---- sequence ---------------------------------------------------------------------------- */

int sunxi_vc1_parse_struct_c(const uint8_t *data, size_t bytes, sunxi_vc1_seq *seq)
{
   if (!data || bytes < 4u || !seq)
      return SUNXI_VC1_ERR;
   memset(seq, 0, sizeof(*seq));
   BR b = { data, 32u, 0u, false, SIZE_MAX };
   seq->profile = (uint8_t)Get(&b, 2);
   if (seq->profile == SUNXI_VC1_PROFILE_ADVANCED || seq->profile == 2u)
      return SUNXI_VC1_UNSUPPORTED;          /* AP: a start-code sequence header; 2: "complex", not in 421M */
   const unsigned y411 = Get1(&b), sprite = Get1(&b);
   if (y411 || sprite)
      return SUNXI_VC1_UNSUPPORTED;
   (void)Get(&b, 3);                         /* FRMRTQ_POSTPROC */
   (void)Get(&b, 5);                         /* BITRTQ_POSTPROC */
   seq->loopfilter = (uint8_t)Get1(&b);
   seq->res_x8 = (uint8_t)Get1(&b);
   seq->multires = (uint8_t)Get1(&b);
   (void)Get1(&b);                           /* RES_FASTTX */
   seq->fastuvmc = (uint8_t)Get1(&b);
   seq->extended_mv = (uint8_t)Get1(&b);
   seq->dquant = (uint8_t)Get(&b, 2);
   seq->vstransform = (uint8_t)Get1(&b);
   if (Get1(&b))                             /* RES_TRANSTAB: 1 is forbidden */
      return SUNXI_VC1_ERR;
   seq->overlap = (uint8_t)Get1(&b);
   seq->syncmarker = (uint8_t)Get1(&b);
   seq->rangered = (uint8_t)Get1(&b);
   seq->max_b_frames = (uint8_t)Get(&b, 3);
   seq->quantizer = (uint8_t)Get(&b, 2);
   seq->finterpflag = (uint8_t)Get1(&b);
   if (seq->dquant > 2u)
      return SUNXI_VC1_ERR;
   return SUNXI_VC1_OK;
}

uint32_t sunxi_vc1_ephs(const sunxi_vc1_seq *s)
{
   const bool ap = s->profile == SUNXI_VC1_PROFILE_ADVANCED;
   return (uint32_t)(s->profile & 3u) | (uint32_t)(s->loopfilter & 1u) << 2 | (uint32_t)(s->multires & 1u) << 3 |
          (uint32_t)(s->fastuvmc & 1u) << 4 | (uint32_t)(s->extended_mv & 1u) << 5 | (uint32_t)(s->dquant & 3u) << 6 |
          (uint32_t)(s->vstransform & 1u) << 8 | (uint32_t)(s->overlap & 1u) << 9 |
          (uint32_t)(s->quantizer & 3u) << 10 | (uint32_t)(s->rangered & 1u) << 12 |
          (uint32_t)(s->finterpflag & 1u) << 13 | (uint32_t)(s->syncmarker & 1u) << 14 |
          (ap ? 1u << 16 : 1u << 15);   /* AP: start-code detection; SP/MP: no emulation prevention bytes */
}

/* ---- picture (§7.1.1, SP/MP) ------------------------------------------------------------- */

/* The raw-plane bits as the absent planes need them (notes §3.2: absent = raw). */
#define CTRL_RAW_ACPRED    (1u << 20)
#define CTRL_RAW_OVERFLAGS (1u << 21)
#define CTRL_RAW_SKIPMB    (1u << 24)
#define CTRL_RAW_DIRECTMB  (1u << 28)
#define CTRL_BITPLANES     (1u << 31)
#define MV_RAW_MVTYPEMB    (1u << 20)
#define ILACE_RAW_FIELDTX  (1u << 0)
#define ILACE_RAW_FORWARD  (1u << 28)

static int ParsePlane(BR *b, unsigned k, unsigned w, unsigned h, uint8_t *bitplanes, uint8_t *scratch,
                      bool *raw, bool *used)
{
   if (b->first_plane == SIZE_MAX)
      b->first_plane = b->pos;
   const int rc = Bitplane(b, scratch, w, h, raw);
   if (rc)
      return rc;
   if (!*raw) {
      PackPlane(bitplanes, k, scratch, w * h);
      *used = true;
   }
   return SUNXI_VC1_OK;
}

/* VOPDQUANT (§7.1.1.31.6) into the PIC_QP word qp */
static uint32_t VopDquant(BR *b, const sunxi_vc1_seq *seq, unsigned pq, uint32_t qp)
{
   bool pqdiffPresent = true;
   if (seq->dquant != 2u) {
      const unsigned dquantfrm = Get1(b);
      pqdiffPresent = dquantfrm != 0u;
      if (dquantfrm) {
         qp |= 1u << 24;
         const unsigned profile = Get(b, 2);
         qp |= profile << 10;
         if (profile == 1u)                 /* double edges: DQDBEDGE */
            qp |= Get(b, 2) << 14;
         else if (profile == 2u)            /* single edge: DQSBEDGE */
            qp |= Get(b, 2) << 12;
         else if (profile == 3u) {          /* all macroblocks: DQBILEVEL */
            const unsigned bilevel = Get1(b);
            qp |= bilevel << 25;
            if (!bilevel) {
               pqdiffPresent = false;
               qp &= ~(1u << 8);            /* HALFQP off, as FFmpeg */
            }
         }
      }
   }
   if (pqdiffPresent) {
      const unsigned pqdiff = Get(b, 3);
      const unsigned alt = pqdiff == 7u ? Get(b, 5) : pq + pqdiff + 1u;
      qp |= (alt & 31u) << 16;
   }
   return qp;
}

static int ParseSpMp(const sunxi_vc1_seq *seq, unsigned w, unsigned h, BR *b, sunxi_vc1_state *st, uint8_t *bitplanes,
                     uint8_t *scratch, sunxi_vc1_picture *out)
{
   memset(out, 0, sizeof(*out));
   const bool ap = seq->profile == SUNXI_VC1_PROFILE_ADVANCED;
   unsigned type, rnd = 0u;
   if (ap) {
      /* §7.1.1, Advanced profile progressive frame (the start code already skipped) */
      if (seq->interlace && Decode012(b) != 0u)
         return SUNXI_VC1_UNSUPPORTED;      /* FCM: an interlaced frame or a field picture (not done) */
      static const uint8_t kPtypeAp[5] = { SUNXI_VC1_PTYPE_P, SUNXI_VC1_PTYPE_B, SUNXI_VC1_PTYPE_I,
                                           SUNXI_VC1_PTYPE_BI, SUNXI_VC1_PTYPE_SKIPPED };
      type = kPtypeAp[Unary(b, 0, 4)];
      if (seq->tfcntrflag)
         (void)Get(b, 8);                    /* TFCNTR */
      if (seq->pulldown)
         (void)Get(b, 2);                    /* RPTFRM (progressive sequence) */
      if (seq->panscan && Get1(b))
         return SUNXI_VC1_UNSUPPORTED;      /* PS_PRESENT: pan-scan windows */
      if (b->over)
         return SUNXI_VC1_ERR;
      if (type == SUNXI_VC1_PTYPE_SKIPPED) {
         out->type = type;
         out->mb_start_bit = out->first_plane_bit = (unsigned)b->pos;
         out->ephs = sunxi_vc1_ephs(seq);
         return SUNXI_VC1_OK;
      }
      rnd = Get1(b);                         /* RNDCTRL */
      if (seq->interlace)
         (void)Get1(b);                     /* UVSAMP (a display hint; no register) */
      if (seq->finterpflag)
         (void)Get1(b);                     /* INTERPFRM */
   } else {
      if (seq->finterpflag)
         (void)Get1(b);                     /* INTERPFRM */
      (void)Get(b, 2);                       /* FRMCNT */
      if (seq->rangered)
         out->rangeredfrm = Get1(b) != 0u;
      if (Get1(b))
         type = SUNXI_VC1_PTYPE_P;
      else if (seq->max_b_frames && !Get1(b))
         type = SUNXI_VC1_PTYPE_B;
      else
         type = SUNXI_VC1_PTYPE_I;
   }
   if (type == SUNXI_VC1_PTYPE_B) {
      unsigned idx = Get(b, 3);
      if (idx == 7u)
         idx = 7u + Get(b, 4);
      if (idx == BFRACTION_INVALID)
         return SUNXI_VC1_ERR;
      if (idx == BFRACTION_BI)
         type = SUNXI_VC1_PTYPE_BI;
      else
         out->bfraction_index = idx;
   }
   const bool intra = type == SUNXI_VC1_PTYPE_I || type == SUNXI_VC1_PTYPE_BI;
   if (intra && !ap)
      (void)Get(b, 7);                       /* BF (buffer fullness) */

   const unsigned pqindex = Get(b, 5);
   if (pqindex == 0u || b->over)
      return SUNXI_VC1_ERR;
   const unsigned pq = kPquant[seq->quantizer == SUNXI_VC1_QUANT_IMPLICIT ? 0 : 1][pqindex];
   unsigned halfqp = pqindex <= 8u ? Get1(b) : 0u, pquantizer;
   switch (seq->quantizer) {
   case SUNXI_VC1_QUANT_IMPLICIT: pquantizer = pqindex <= 8u; break;
   case SUNXI_VC1_QUANT_EXPLICIT: pquantizer = Get1(b); break;
   case SUNXI_VC1_QUANT_NON_UNIFORM: pquantizer = 0u; break;
   default: pquantizer = 1u; break;
   }
   if (ap && seq->postprocflag)
      (void)Get(b, 2);                       /* POSTPROC */
   /* SP/MP: MVRANGE in every picture; AP: first field of the P / B header */
   const unsigned mvrange = seq->extended_mv && (!ap || !intra) ? Unary(b, 0, 3) : 0u;
   /* AP, interlaced sequence: P pictures carry DMVRANGE (0 none, 1 horizontal, 2 vertical, 3 both = V+14 [2:1]) */
   const unsigned dmvrange =
      ap && seq->interlace && seq->extended_dmv && type == SUNXI_VC1_PTYPE_P ? Unary(b, 0, 3) : 0u;
   if (!ap && seq->multires && type != SUNXI_VC1_PTYPE_B && Get(b, 2) != 0u)
      return SUNXI_VC1_UNSUPPORTED;          /* RESPIC: a reduced-resolution picture (the engine does not scale) */
   if (!ap && seq->res_x8 && intra && Get1(b))
      return SUNXI_VC1_UNSUPPORTED;          /* X8 (WMV2-style) intra picture */

   uint32_t ctrl = CTRL_RAW_ACPRED | CTRL_RAW_OVERFLAGS | CTRL_RAW_SKIPMB | CTRL_RAW_DIRECTMB;
   uint32_t mv = MV_RAW_MVTYPEMB | (mvrange & 3u) << 10;
   uint32_t qp = (pqindex & 31u) | (halfqp & 1u) << 8 | (pquantizer & 1u) << 9;
   uint32_t intencomp = 0;
   unsigned mvmode = MV_1MV;
   bool ic = false, used = false, raw = true;
   unsigned ttmbf = 1u, ttfrm = 0u;

   if (type == SUNXI_VC1_PTYPE_P || type == SUNXI_VC1_PTYPE_B) {
      if (type == SUNXI_VC1_PTYPE_P) {
         const unsigned low = pq > 12u ? 0u : 1u;
         mvmode = kMvMode[low][Unary(b, 1, 4)];
         if (mvmode == MV_IC) {
            mvmode = kMvMode2[low][Unary(b, 1, 3)];
            const unsigned scale = Get(b, 6), shift = Get(b, 6);
            intencomp = scale | shift << 8 | scale << 16 | shift << 24;   /* both pairs: a frame picture */
            ic = true;
         }
         if (mvmode == MV_MIXED) {
            int rc = ParsePlane(b, PLANE_MVTYPEMB, w, h, bitplanes, scratch, &raw, &used);
            if (rc)
               return rc;
            if (!raw)
               mv &= ~MV_RAW_MVTYPEMB;
         }
      } else {
         mvmode = Get1(b) ? MV_1MV : MV_HPEL_BILIN;
         int rc = ParsePlane(b, PLANE_DIRECTMB, w, h, bitplanes, scratch, &raw, &used);
         if (rc)
            return rc;
         if (!raw)
            ctrl &= ~CTRL_RAW_DIRECTMB;
      }
      int rc = ParsePlane(b, PLANE_SKIPMB, w, h, bitplanes, scratch, &raw, &used);
      if (rc)
         return rc;
      if (!raw)
         ctrl &= ~CTRL_RAW_SKIPMB;
      mv |= Get(b, 2) << 16;                 /* MVTAB */
      ctrl |= Get(b, 2) << 22;               /* CBPTAB */
      if (seq->dquant)
         qp = VopDquant(b, seq, pq, qp);
      if (seq->vstransform) {
         ttmbf = Get1(b);
         ttfrm = ttmbf ? Get(b, 2) : 0u;
      }
   } else if (ap) {
      /* AP I / BI: ACPRED is a bitplane; overlap smoothing per picture (CONDOVER) or per MB (OVERFLAGS) */
      int rc = ParsePlane(b, PLANE_ACPRED, w, h, bitplanes, scratch, &raw, &used);
      if (rc)
         return rc;
      if (!raw)
         ctrl &= ~CTRL_RAW_ACPRED;
      if (seq->overlap && pq <= 8u) {
         const unsigned condover = Decode012(b);    /* 0 none, 1 all, 2 select */
         if (condover)
            ctrl |= (condover + 1u) << 18;          /* hardware 2 all, 3 some */
         if (condover == 2u) {
            rc = ParsePlane(b, PLANE_OVERFLAGS, w, h, bitplanes, scratch, &raw, &used);
            if (rc)
               return rc;
            if (!raw)
               ctrl &= ~CTRL_RAW_OVERFLAGS;
         }
      }
   }
   /* TRANSACFRM, TRANSACFRM2 (I / BI), TRANSDCTAB */
   ctrl |= Decode012(b) << 12;
   if (intra)
      ctrl |= Decode012(b) << 14;
   ctrl |= Get1(b) << 16;
   if (ap && intra && seq->dquant)
      qp = VopDquant(b, seq, pq, qp);       /* AP intra pictures carry VOPDQUANT last */
   if (b->over)
      return SUNXI_VC1_ERR;

   /* the state the next picture sees */
   sunxi_vc1_state next = *st;
   if (ap)
      next.rnd = (uint8_t)rnd;          /* AP: RNDCTRL is in the header */
   else if (intra)
      next.rnd = 1u;
   else if (type == SUNXI_VC1_PTYPE_P)
      next.rnd ^= 1u;
   if (type == SUNXI_VC1_PTYPE_P) {
      next.last_p_ic = ic;
      next.last_p_intencomp = intencomp;
   } else if (type == SUNXI_VC1_PTYPE_I) {
      next.last_p_ic = 0u;
      next.last_p_intencomp = 0u;
   }
   if (type == SUNXI_VC1_PTYPE_B) {
      ic = st->last_p_ic != 0u;            /* the forward reference compensated as the last P did (notes §2.6) */
      intencomp = st->last_p_intencomp;
      const unsigned f = out->bfraction_index;
      mv |= kBfractionHw[f] | ((BFRACTION_LT_HALF_MASK >> f) & 1u) << 9;
   }

   ctrl |= type | (out->rangeredfrm ? 1u << 8 : 0u) | (next.rnd & 1u) << 17 | (ttmbf & 1u) << 25 | (ttfrm & 3u) << 26;
   if (used)
      ctrl |= CTRL_BITPLANES;
   mv |= (uint32_t)mvmode << 12 | (ic ? 1u << 14 : 0u);

   out->type = type;
   out->mb_start_bit = (unsigned)b->pos;
   out->first_plane_bit = b->first_plane == SIZE_MAX ? out->mb_start_bit : (unsigned)b->first_plane;
   out->pqindex = pqindex;
   out->pquant = pq;
   out->intensity_comp = ic;
   out->bitplanes_used = used;
   out->ephs = sunxi_vc1_ephs(seq);
   out->pic_ctrl = ctrl;
   out->pic_qp = qp;
   out->pic_mv = mv;
   out->intencomp = intencomp;
   out->interlace = ILACE_RAW_FIELDTX | ILACE_RAW_FORWARD | dmvrange << 1;   /* progressive frame: the interlace planes absent */
   *st = next;
   return SUNXI_VC1_OK;
}

/*
 * AP: data starts with the frame start code 0x0000010D and carries
 * emulation prevention bytes (0x000003 before a byte <= 3). The header is
 * parsed on an unescaped copy; the bit positions handed back count from the
 * start code in the escaped data, which is what the engine (EPHS bit 15 = 0:
 * it removes the EPBs itself) and DXVA's wMBbitOffset count.
 */
#define AP_HEADER_BYTES 8192u
#define AP_MAX_EPB      1024u

static unsigned ApEscapedBit(unsigned bit, const uint16_t *epb, unsigned nEpb)
{
   /* an EPB recorded at unescaped index r sits before unescaped byte r */
   unsigned before = 0;
   while (before < nEpb && epb[before] <= bit / 8u)
      ++before;
   return 32u + bit + 8u * before;
}

static int ParseAdvanced(const sunxi_vc1_seq *seq, unsigned w, unsigned h, const uint8_t *data, size_t bytes,
                         sunxi_vc1_state *state, uint8_t *bitplanes, uint8_t *scratch, sunxi_vc1_picture *out)
{
   if (bytes < 5u || data[0] || data[1] || data[2] != 1u)
      return SUNXI_VC1_ERR;
   if (data[3] != 0x0Du)
      return data[3] == 0x0Cu ? SUNXI_VC1_UNSUPPORTED : SUNXI_VC1_ERR;   /* 0x0C: a field picture */
   uint8_t buf[AP_HEADER_BYTES];
   uint16_t epb[AP_MAX_EPB];
   unsigned n = 0, nEpb = 0, zeros = 0;
   for (size_t i = 4; i < bytes && n < AP_HEADER_BYTES; ++i) {
      const uint8_t c = data[i];
      if (zeros >= 2u && c == 3u && (i + 1u >= bytes || data[i + 1u] <= 3u)) {
         if (nEpb == AP_MAX_EPB)
            return SUNXI_VC1_ERR;
         epb[nEpb++] = (uint16_t)n;
         zeros = 0;
         continue;
      }
      zeros = c ? 0u : zeros + 1u;
      buf[n++] = c;
   }
   sunxi_vc1_state st = *state;
   BR b = { buf, (size_t)n * 8u, 0u, false, SIZE_MAX };
   const int rc = ParseSpMp(seq, w, h, &b, &st, bitplanes, scratch, out);
   if (rc != SUNXI_VC1_OK)
      return rc;
   out->mb_start_bit = ApEscapedBit(out->mb_start_bit, epb, nEpb);
   out->first_plane_bit = ApEscapedBit(out->first_plane_bit, epb, nEpb);
   *state = st;
   return SUNXI_VC1_OK;
}

int sunxi_vc1_parse_picture(const sunxi_vc1_seq *seq, bool res_x8_unknown, unsigned expect_mb_bit,
                            unsigned width_mbs, unsigned height_mbs, const uint8_t *data, size_t bytes,
                            sunxi_vc1_state *state, uint8_t *bitplanes, uint8_t *scratch, sunxi_vc1_picture *out)
{
   if (!seq || !data || !state || !bitplanes || !scratch || !out || bytes == 0u || bytes > (SIZE_MAX >> 3))
      return SUNXI_VC1_ERR;
   if (width_mbs == 0u || height_mbs == 0u || width_mbs * height_mbs > SUNXI_VC1_MAX_MBS)
      return SUNXI_VC1_UNSUPPORTED;
   if (seq->profile == SUNXI_VC1_PROFILE_ADVANCED)
      return ParseAdvanced(seq, width_mbs, height_mbs, data, bytes, state, bitplanes, scratch, out);
   if (seq->profile != SUNXI_VC1_PROFILE_SIMPLE && seq->profile != SUNXI_VC1_PROFILE_MAIN)
      return SUNXI_VC1_UNSUPPORTED;

   sunxi_vc1_seq s = *seq;
   sunxi_vc1_state st = *state;
   BR b = { data, bytes * 8u, 0u, false, SIZE_MAX };
   int rc = ParseSpMp(&s, width_mbs, height_mbs, &b, &st, bitplanes, scratch, out);
   if (res_x8_unknown && !s.res_x8 && expect_mb_bit != ~0u &&
       (rc == SUNXI_VC1_ERR || (rc == SUNXI_VC1_OK && out->mb_start_bit != expect_mb_bit &&
                                (out->type == SUNXI_VC1_PTYPE_I || out->type == SUNXI_VC1_PTYPE_BI)))) {
      /* an intra picture of a stream with X8 on carries one more bit (X8INTRA) */
      s.res_x8 = 1u;
      st = *state;
      BR b2 = { data, bytes * 8u, 0u, false, SIZE_MAX };
      sunxi_vc1_picture alt;
      const int rc2 = ParseSpMp(&s, width_mbs, height_mbs, &b2, &st, bitplanes, scratch, &alt);
      if (rc2 != SUNXI_VC1_ERR && (rc2 != SUNXI_VC1_OK || alt.mb_start_bit == expect_mb_bit)) {
         rc = rc2;
         *out = alt;
      } else {
         st = *state;                         /* keep the first answer; redo its state change */
         BR b3 = { data, bytes * 8u, 0u, false, SIZE_MAX };
         s.res_x8 = 0u;
         rc = ParseSpMp(&s, width_mbs, height_mbs, &b3, &st, bitplanes, scratch, out);
      }
   }
   if (rc == SUNXI_VC1_OK)
      *state = st;
   return rc;
}
