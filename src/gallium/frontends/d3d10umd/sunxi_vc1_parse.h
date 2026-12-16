/*
 * sunxi_vc1_parse.h: the CPU half of VC-1 / WMV9 decoding on the VC-1
 * block of the Allwinner A733 video engine (VE+0x300). The engine decodes
 * the macroblock layer only; the picture header, the bitplanes and the
 * state carried between pictures are the CPU's (the vendor library does
 * the same: out/ref/ve-notes/vc1-a733-programming.md, "the notes", §5).
 *
 * This parser takes one picture as the DXVA VC-1 VLD host hands it over
 * (Simple / Main profile: the frame data from its first bit, no start
 * code) and the sequence flags (from DXVA_PictureParameters, notes §8.2),
 * and gives the register words of SUNXI_VE_VC1_PARAMS (ve_hw.h), the bit
 * where the macroblock layer starts, and the non-raw bitplanes packed into
 * the engine's bitplane buffer (notes §3.2).
 *
 * Syntax: SMPTE 421M-2006 §7.1.1 (Simple / Main profile picture layer),
 * §8.7 (bitplane coding); the VLC tables are the standard's (Tables 69, 80,
 * 81 and the BFRACTION table 40), cross-checked against FFmpeg's vc1data /
 * vc1_vlc_data tables.
 *
 * Done: progressive SP/MP I, P (incl. intensity compensation), B, BI.
 * Refused (SUNXI_VC1_UNSUPPORTED): MULTIRES pictures at reduced
 * resolution (RESPIC != 0), X8 intra pictures, the Advanced profile (next
 * stage: start codes, emulation prevention, interlace).
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef SUNXI_VC1_PARSE_H
#define SUNXI_VC1_PARSE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUNXI_VC1_OK            0
#define SUNXI_VC1_ERR           (-1)   /* the bits do not parse */
#define SUNXI_VC1_UNSUPPORTED   (-2)   /* valid, but not something the engine path does */

/* PIC_CTRL[2:0] (notes §2.3) */
#define SUNXI_VC1_PTYPE_I       0u
#define SUNXI_VC1_PTYPE_P       1u
#define SUNXI_VC1_PTYPE_B       2u
#define SUNXI_VC1_PTYPE_BI      3u
#define SUNXI_VC1_PTYPE_SKIPPED 4u

#define SUNXI_VC1_PROFILE_SIMPLE   0u
#define SUNXI_VC1_PROFILE_MAIN     1u
#define SUNXI_VC1_PROFILE_ADVANCED 3u

/* QUANTIZER (sequence layer) */
#define SUNXI_VC1_QUANT_IMPLICIT    0u
#define SUNXI_VC1_QUANT_EXPLICIT    1u
#define SUNXI_VC1_QUANT_NON_UNIFORM 2u
#define SUNXI_VC1_QUANT_UNIFORM     3u

/* The engine's bitplane buffer: seven planes, each in two 1 KiB halves (notes §3.2). */
#define SUNXI_VC1_BITPLANE_BYTES 0x3800u
#define SUNXI_VC1_MAX_MBS        16384u   /* what the two halves hold */

/* The sequence-layer flags a picture header depends on (SP/MP: STRUCT_C, or DXVA_PictureParameters). */
typedef struct {
   uint8_t profile;            /* SUNXI_VC1_PROFILE_* */
   uint8_t loopfilter;
   uint8_t multires;
   uint8_t fastuvmc;
   uint8_t extended_mv;
   uint8_t dquant;             /* 0..2 */
   uint8_t vstransform;
   uint8_t overlap;
   uint8_t syncmarker;
   uint8_t rangered;
   uint8_t max_b_frames;       /* 0..7 */
   uint8_t quantizer;          /* SUNXI_VC1_QUANT_* */
   uint8_t finterpflag;
   uint8_t res_x8;             /* STRUCT_C's X8 intra flag (not in DXVA; see sunxi_vc1_parse_picture) */
   /* Advanced profile: sequence header and entry point (DXVA: bPicDeblockConfined, bPicSpatialResid8) */
   uint8_t interlace;
   uint8_t tfcntrflag;
   uint8_t pulldown;           /* FFmpeg's "broadcast" */
   uint8_t psf;
   uint8_t postprocflag;
   uint8_t panscan;
   uint8_t refdist_flag;
   uint8_t extended_dmv;
} sunxi_vc1_seq;

/* What the next picture inherits (the caller keeps one per stream). */
typedef struct {
   uint8_t rnd;                /* RNDCTRL of SP/MP: 1 at an I / BI picture, toggled at each P */
   uint8_t last_p_ic;          /* the last P picture used intensity compensation */
   uint32_t last_p_intencomp;  /* and its PIC_INTENCOMP word (a B picture takes it over, notes §2.6) */
} sunxi_vc1_state;

/* One picture header, parsed. */
typedef struct {
   unsigned type;              /* SUNXI_VC1_PTYPE_* */
   unsigned mb_start_bit;      /* the macroblock layer's first bit in the picture's data */
   unsigned first_plane_bit;   /* the first bitplane field (mb_start_bit without one): where the Windows decoder ends the header */
   unsigned pqindex, pquant;
   bool rangeredfrm;
   bool intensity_comp;
   unsigned bfraction_index;   /* B: 0..20 */
   bool bitplanes_used;        /* a non-raw plane was packed into the bitplane buffer */
   /* the header registers (notes §2.2-2.7); PIC_CTRL bits 9, 10 and 29 are the caller's (reference state) */
   uint32_t ephs, pic_ctrl, pic_qp, pic_mv, intencomp, interlace;
} sunxi_vc1_picture;

/* PIC_CTRL bits the caller sets from the references (notes §2.3). */
#define SUNXI_VC1_PIC_CTRL_FOR_RANGEREDFRM  (1u << 9)
#define SUNXI_VC1_PIC_CTRL_BACK_RANGEREDFRM (1u << 10)
#define SUNXI_VC1_PIC_CTRL_DIRECT_REF_INTRA (1u << 29)

/*
 * STRUCT_C (the 4 bytes of a WMV3 stream's codec private data / an RCV
 * file's sequence header) into seq. SUNXI_VC1_UNSUPPORTED for the Advanced
 * profile (its sequence header is a start-code unit) and for sprite /
 * Y411 streams.
 */
int sunxi_vc1_parse_struct_c(const uint8_t *data, size_t bytes, sunxi_vc1_seq *seq);

/*
 * One SP/MP picture: data / bytes from the picture layer's first bit,
 * width / height in macroblocks (<= SUNXI_VC1_MAX_MBS together).
 * bitplanes: the engine's bitplane buffer (SUNXI_VC1_BITPLANE_BYTES; the
 * planes this picture codes are written, the others left as they are);
 * scratch: width * height bytes for the plane being decoded. state is
 * read and, on SUNXI_VC1_OK, advanced.
 *
 * res_x8_unknown: the host did not say whether the stream uses X8 intra
 * pictures (DXVA does not); an I / BI picture is then parsed both ways
 * and the one whose macroblock layer starts at expect_mb_bit (DXVA's
 * wMBbitOffset; ~0u: no expectation) is taken.
 */
int sunxi_vc1_parse_picture(const sunxi_vc1_seq *seq, bool res_x8_unknown, unsigned expect_mb_bit,
                            unsigned width_mbs, unsigned height_mbs, const uint8_t *data, size_t bytes,
                            sunxi_vc1_state *state, uint8_t *bitplanes, uint8_t *scratch, sunxi_vc1_picture *out);

/* The EPHS word (notes §2.2) of a sequence. */
uint32_t sunxi_vc1_ephs(const sunxi_vc1_seq *seq);

#ifdef __cplusplus
}
#endif

#endif
