/*
 * sunxi_vp9_prob.h: the VP9 probability side the A733 engine leaves to the
 * CPU (out/ref/ve-notes/vp9-a733-programming.md §5.1): default contexts,
 * the compressed header (tx_mode, reference_mode, probability deltas) and
 * backward adaptation from the symbol counts. Ported from libvpx (BSD,
 * licence in sunxi_vp9_prob.c); the structures keep libvpx's FRAME_CONTEXT /
 * FRAME_COUNTS layouts so that host tests can compare with libvpx directly.
 *
 * MIT licence for the sunxi parts, like the rest of the sunxi additions.
 */
#ifndef SUNXI_VP9_PROB_H
#define SUNXI_VP9_PROB_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
   uint8_t sign;
   uint8_t classes[10];
   uint8_t class0[1];
   uint8_t bits[10];
   uint8_t class0_fp[2][3];
   uint8_t fp[3];
   uint8_t class0_hp;
   uint8_t hp;
} sunxi_vp9_mv_component;

/* libvpx FRAME_CONTEXT */
typedef struct {
   uint8_t y_mode_prob[4][9];
   uint8_t uv_mode_prob[10][9];
   uint8_t partition_prob[16][3];
   uint8_t coef_probs[4][2][2][6][6][3];   /* [tx][plane][ref][band][ctx][node] */
   uint8_t switchable_interp_prob[4][2];
   uint8_t inter_mode_probs[7][3];
   uint8_t intra_inter_prob[4];
   uint8_t comp_inter_prob[5];
   uint8_t single_ref_prob[5][2];
   uint8_t comp_ref_prob[5];
   struct {
      uint8_t p32x32[2][3];
      uint8_t p16x16[2][2];
      uint8_t p8x8[2][1];
   } tx_probs;
   uint8_t skip_probs[3];
   struct {
      uint8_t joints[3];
      sunxi_vp9_mv_component comps[2];
   } nmvc;
   int initialized;
} sunxi_vp9_frame_context;

typedef struct {
   unsigned sign[2];
   unsigned classes[11];
   unsigned class0[2];
   unsigned bits[10][2];
   unsigned class0_fp[2][4];
   unsigned fp[4];
   unsigned class0_hp[2];
   unsigned hp[2];
} sunxi_vp9_mv_component_counts;

/* libvpx FRAME_COUNTS */
typedef struct {
   unsigned y_mode[4][10];
   unsigned uv_mode[10][10];
   unsigned partition[16][4];
   unsigned coef[4][2][2][6][6][4];        /* ZERO, ONE, TWO+, EOB_MODEL */
   unsigned eob_branch[4][2][2][6][6];
   unsigned switchable_interp[4][3];
   unsigned inter_mode[7][4];
   unsigned intra_inter[4][2];
   unsigned comp_inter[5][2];
   unsigned single_ref[5][2][2];
   unsigned comp_ref[5][2];
   struct {
      unsigned p32x32[2][4];
      unsigned p16x16[2][3];
      unsigned p8x8[2][2];
      unsigned tx_totals[4];
   } tx;
   unsigned skip[3][2];
   struct {
      unsigned joints[4];
      sunxi_vp9_mv_component_counts comps[2];
   } mv;
} sunxi_vp9_counts;

#define SUNXI_VP9_TX_MODE_SELECT 4
#define SUNXI_VP9_SWITCHABLE     4      /* libvpx interp_filter order */
#define SUNXI_VP9_SINGLE_REFERENCE 0
#define SUNXI_VP9_COMPOUND_REFERENCE 1
#define SUNXI_VP9_REFERENCE_MODE_SELECT 2

/* The default probabilities (libvpx vp9_setup_past_independence's probability part). */
void sunxi_vp9_default_context(sunxi_vp9_frame_context *fc);

typedef struct {
   bool intra;                 /* key frame or intra-only */
   bool lossless;
   bool switchable;            /* interp_filter == SWITCHABLE */
   bool allow_hp;
   bool compound_allowed;      /* a reference's sign bias differs from LAST's */
} sunxi_vp9_header_info;

/*
 * The compressed header (first_partition_size bytes) applied to fc; *tx_mode
 * and *reference_mode out. 0, or -1 when the bool decoder ran past the
 * partition or the marker bit is set.
 */
int sunxi_vp9_read_compressed_header(sunxi_vp9_frame_context *fc, const sunxi_vp9_header_info *info,
                                     const uint8_t *data, size_t size, uint8_t *tx_mode, uint8_t *reference_mode);

/* Backward adaptation (libvpx vp9_adapt_coef_probs / _mode_probs / _mv_probs): fc from pre and the counts. */
void sunxi_vp9_adapt_coef_probs(sunxi_vp9_frame_context *fc, const sunxi_vp9_frame_context *pre,
                                const sunxi_vp9_counts *counts, bool intra, bool last_frame_was_key);
void sunxi_vp9_adapt_mode_probs(sunxi_vp9_frame_context *fc, const sunxi_vp9_frame_context *pre,
                                const sunxi_vp9_counts *counts, bool switchable, bool tx_mode_select);
void sunxi_vp9_adapt_mv_probs(sunxi_vp9_frame_context *fc, const sunxi_vp9_frame_context *pre,
                              const sunxi_vp9_counts *counts, bool allow_hp);

/* 8-bit dequantiser lookups (libvpx dc_qlookup / ac_qlookup) for a q index with a delta, clamped to 0..255. */
int sunxi_vp9_dc_quant(int qindex, int delta);
int sunxi_vp9_ac_quant(int qindex, int delta);

#ifdef __cplusplus
}
#endif

#endif
