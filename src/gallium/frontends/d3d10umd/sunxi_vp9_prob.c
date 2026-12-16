/*
 * sunxi_vp9_prob.c: VP9 default probabilities, compressed header and
 * backward adaptation for the A733 VP9 back end. Contract: sunxi_vp9_prob.h.
 *
 * The tables (default coefficient, mode and MV probabilities, coding trees,
 * dequantiser lookups) and the adaptation / header-reading logic are ported
 * from libvpx v1.15.2 (vp9/common/vp9_entropy.c, vp9_entropymode.c,
 * vp9_entropymv.c, vp9_quant_common.c, vpx_dsp/prob.[ch],
 * vp9/decoder/vp9_decodeframe.c, vp9_dsubexp.c) under libvpx's licence,
 * reproduced here; the bool decoder is written from the VP9 bitstream
 * specification (9.2). The libvpx parts keep their structure and names
 * (prefixed or made static); the glue is MIT like the rest of the sunxi
 * additions.
 *
 * ---- libvpx licence -------------------------------------------------------
 * Copyright (c) 2010, The WebM Project authors. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *
 *   * Redistributions in binary form must reproduce the above copyright
 *     notice, this list of conditions and the following disclaimer in
 *     the documentation and/or other materials provided with the
 *     distribution.
 *
 *   * Neither the name of Google, nor the WebM Project, nor the names
 *     of its contributors may be used to endorse or promote products
 *     derived from this software without specific prior written
 *     permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * libvpx's additional patent grant (PATENTS file of libvpx):
 * "Additional IP Rights Grant (Patents)" by Google, for the WebM Project's
 * implementation of VP8/VP9 as distributed with libvpx; see
 * https://www.webmproject.org/license/additional/ .
 * ---------------------------------------------------------------------------
 */
#include <string.h>

#include "sunxi_vp9_prob.h"

/* ---- the libvpx names the ported parts use ---- */
typedef uint8_t vpx_prob;
typedef int8_t vpx_tree_index;
#define TREE_SIZE(leaf_count) (2 * (leaf_count)-2)
#define PLANE_TYPES 2
#define REF_TYPES 2
#define COEF_BANDS 6
#define COEFF_CONTEXTS 6
#define UNCONSTRAINED_NODES 3
#define BAND_COEFF_CONTEXTS(band) ((band) == 0 ? 3 : COEFF_CONTEXTS)
#define BLOCK_SIZE_GROUPS 4
#define INTRA_MODES 10
#define PARTITION_CONTEXTS 16
#define PARTITION_TYPES 4
#define INTER_MODE_CONTEXTS 7
#define INTER_MODES 4
#define INTRA_INTER_CONTEXTS 4
#define COMP_INTER_CONTEXTS 5
#define REF_CONTEXTS 5
#define SKIP_CONTEXTS 3
#define SWITCHABLE_FILTER_CONTEXTS 4
#define SWITCHABLE_FILTERS 3
#define TX_SIZE_CONTEXTS 2
#define TX_SIZES 4
#define MV_JOINTS 4
#define MV_CLASSES 11
#define CLASS0_SIZE 2
#define MV_OFFSET_BITS 10
#define MV_FP_SIZE 4
#define MAX_PROB 255
#define MODE_MV_COUNT_SAT 20
#define DIFF_UPDATE_PROB 252
#define MV_UPDATE_PROB 252
#define VPXMIN(x, y) (((x) < (y)) ? (x) : (y))
#define ROUND_POWER_OF_TWO(value, n) (((value) + (1 << ((n)-1))) >> (n))
typedef vpx_prob vp9_coeff_probs_model[REF_TYPES][COEF_BANDS][COEFF_CONTEXTS][UNCONSTRAINED_NODES];
struct tx_probs {
   vpx_prob p32x32[TX_SIZE_CONTEXTS][TX_SIZES - 1];
   vpx_prob p16x16[TX_SIZE_CONTEXTS][TX_SIZES - 2];
   vpx_prob p8x8[TX_SIZE_CONTEXTS][TX_SIZES - 3];
};
typedef struct {
   vpx_prob joints[MV_JOINTS - 1];
   sunxi_vp9_mv_component comps[2];
} nmv_context;
enum { DC_PRED, V_PRED, H_PRED, D45_PRED, D135_PRED, D117_PRED, D153_PRED, D207_PRED, D63_PRED, TM_PRED };
enum { NEARESTMV, NEARMV, ZEROMV, NEWMV };
#define INTER_OFFSET(mode) ((mode)-NEARESTMV)
enum { PARTITION_NONE, PARTITION_HORZ, PARTITION_VERT, PARTITION_SPLIT };
enum { EIGHTTAP, EIGHTTAP_SMOOTH, EIGHTTAP_SHARP };
enum { MV_JOINT_ZERO, MV_JOINT_HNZVZ, MV_JOINT_HZVNZ, MV_JOINT_HNZVNZ };
enum { MV_CLASS_0, MV_CLASS_1, MV_CLASS_2, MV_CLASS_3, MV_CLASS_4, MV_CLASS_5, MV_CLASS_6, MV_CLASS_7, MV_CLASS_8,
       MV_CLASS_9, MV_CLASS_10 };

_Static_assert(sizeof(struct tx_probs) == sizeof(((sunxi_vp9_frame_context *)0)->tx_probs), "tx_probs");
_Static_assert(sizeof(nmv_context) == sizeof(((sunxi_vp9_frame_context *)0)->nmvc), "nmv_context");

/* ---- libvpx: vp9/common/vp9_entropy.c (default coefficient probabilities) ---- */
static const vp9_coeff_probs_model default_coef_probs_4x4[PLANE_TYPES] = {
  {     // Y plane
    {   // Intra
      { // Band 0
        { 195, 29, 183 },
        { 84, 49, 136 },
        { 8, 42, 71 } },
      { // Band 1
        { 31, 107, 169 },
        { 35, 99, 159 },
        { 17, 82, 140 },
        { 8, 66, 114 },
        { 2, 44, 76 },
        { 1, 19, 32 } },
      { // Band 2
        { 40, 132, 201 },
        { 29, 114, 187 },
        { 13, 91, 157 },
        { 7, 75, 127 },
        { 3, 58, 95 },
        { 1, 28, 47 } },
      { // Band 3
        { 69, 142, 221 },
        { 42, 122, 201 },
        { 15, 91, 159 },
        { 6, 67, 121 },
        { 1, 42, 77 },
        { 1, 17, 31 } },
      { // Band 4
        { 102, 148, 228 },
        { 67, 117, 204 },
        { 17, 82, 154 },
        { 6, 59, 114 },
        { 2, 39, 75 },
        { 1, 15, 29 } },
      { // Band 5
        { 156, 57, 233 },
        { 119, 57, 212 },
        { 58, 48, 163 },
        { 29, 40, 124 },
        { 12, 30, 81 },
        { 3, 12, 31 } } },
    {   // Inter
      { // Band 0
        { 191, 107, 226 },
        { 124, 117, 204 },
        { 25, 99, 155 } },
      { // Band 1
        { 29, 148, 210 },
        { 37, 126, 194 },
        { 8, 93, 157 },
        { 2, 68, 118 },
        { 1, 39, 69 },
        { 1, 17, 33 } },
      { // Band 2
        { 41, 151, 213 },
        { 27, 123, 193 },
        { 3, 82, 144 },
        { 1, 58, 105 },
        { 1, 32, 60 },
        { 1, 13, 26 } },
      { // Band 3
        { 59, 159, 220 },
        { 23, 126, 198 },
        { 4, 88, 151 },
        { 1, 66, 114 },
        { 1, 38, 71 },
        { 1, 18, 34 } },
      { // Band 4
        { 114, 136, 232 },
        { 51, 114, 207 },
        { 11, 83, 155 },
        { 3, 56, 105 },
        { 1, 33, 65 },
        { 1, 17, 34 } },
      { // Band 5
        { 149, 65, 234 },
        { 121, 57, 215 },
        { 61, 49, 166 },
        { 28, 36, 114 },
        { 12, 25, 76 },
        { 3, 16, 42 } } } },
  {     // UV plane
    {   // Intra
      { // Band 0
        { 214, 49, 220 },
        { 132, 63, 188 },
        { 42, 65, 137 } },
      { // Band 1
        { 85, 137, 221 },
        { 104, 131, 216 },
        { 49, 111, 192 },
        { 21, 87, 155 },
        { 2, 49, 87 },
        { 1, 16, 28 } },
      { // Band 2
        { 89, 163, 230 },
        { 90, 137, 220 },
        { 29, 100, 183 },
        { 10, 70, 135 },
        { 2, 42, 81 },
        { 1, 17, 33 } },
      { // Band 3
        { 108, 167, 237 },
        { 55, 133, 222 },
        { 15, 97, 179 },
        { 4, 72, 135 },
        { 1, 45, 85 },
        { 1, 19, 38 } },
      { // Band 4
        { 124, 146, 240 },
        { 66, 124, 224 },
        { 17, 88, 175 },
        { 4, 58, 122 },
        { 1, 36, 75 },
        { 1, 18, 37 } },
      { //  Band 5
        { 141, 79, 241 },
        { 126, 70, 227 },
        { 66, 58, 182 },
        { 30, 44, 136 },
        { 12, 34, 96 },
        { 2, 20, 47 } } },
    {   // Inter
      { // Band 0
        { 229, 99, 249 },
        { 143, 111, 235 },
        { 46, 109, 192 } },
      { // Band 1
        { 82, 158, 236 },
        { 94, 146, 224 },
        { 25, 117, 191 },
        { 9, 87, 149 },
        { 3, 56, 99 },
        { 1, 33, 57 } },
      { // Band 2
        { 83, 167, 237 },
        { 68, 145, 222 },
        { 10, 103, 177 },
        { 2, 72, 131 },
        { 1, 41, 79 },
        { 1, 20, 39 } },
      { // Band 3
        { 99, 167, 239 },
        { 47, 141, 224 },
        { 10, 104, 178 },
        { 2, 73, 133 },
        { 1, 44, 85 },
        { 1, 22, 47 } },
      { // Band 4
        { 127, 145, 243 },
        { 71, 129, 228 },
        { 17, 93, 177 },
        { 3, 61, 124 },
        { 1, 41, 84 },
        { 1, 21, 52 } },
      { // Band 5
        { 157, 78, 244 },
        { 140, 72, 231 },
        { 69, 58, 184 },
        { 31, 44, 137 },
        { 14, 38, 105 },
        { 8, 23, 61 } } } }
};

static const vp9_coeff_probs_model default_coef_probs_8x8[PLANE_TYPES] = {
  {     // Y plane
    {   // Intra
      { // Band 0
        { 125, 34, 187 },
        { 52, 41, 133 },
        { 6, 31, 56 } },
      { // Band 1
        { 37, 109, 153 },
        { 51, 102, 147 },
        { 23, 87, 128 },
        { 8, 67, 101 },
        { 1, 41, 63 },
        { 1, 19, 29 } },
      { // Band 2
        { 31, 154, 185 },
        { 17, 127, 175 },
        { 6, 96, 145 },
        { 2, 73, 114 },
        { 1, 51, 82 },
        { 1, 28, 45 } },
      { // Band 3
        { 23, 163, 200 },
        { 10, 131, 185 },
        { 2, 93, 148 },
        { 1, 67, 111 },
        { 1, 41, 69 },
        { 1, 14, 24 } },
      { // Band 4
        { 29, 176, 217 },
        { 12, 145, 201 },
        { 3, 101, 156 },
        { 1, 69, 111 },
        { 1, 39, 63 },
        { 1, 14, 23 } },
      { // Band 5
        { 57, 192, 233 },
        { 25, 154, 215 },
        { 6, 109, 167 },
        { 3, 78, 118 },
        { 1, 48, 69 },
        { 1, 21, 29 } } },
    {   // Inter
      { // Band 0
        { 202, 105, 245 },
        { 108, 106, 216 },
        { 18, 90, 144 } },
      { // Band 1
        { 33, 172, 219 },
        { 64, 149, 206 },
        { 14, 117, 177 },
        { 5, 90, 141 },
        { 2, 61, 95 },
        { 1, 37, 57 } },
      { // Band 2
        { 33, 179, 220 },
        { 11, 140, 198 },
        { 1, 89, 148 },
        { 1, 60, 104 },
        { 1, 33, 57 },
        { 1, 12, 21 } },
      { // Band 3
        { 30, 181, 221 },
        { 8, 141, 198 },
        { 1, 87, 145 },
        { 1, 58, 100 },
        { 1, 31, 55 },
        { 1, 12, 20 } },
      { // Band 4
        { 32, 186, 224 },
        { 7, 142, 198 },
        { 1, 86, 143 },
        { 1, 58, 100 },
        { 1, 31, 55 },
        { 1, 12, 22 } },
      { // Band 5
        { 57, 192, 227 },
        { 20, 143, 204 },
        { 3, 96, 154 },
        { 1, 68, 112 },
        { 1, 42, 69 },
        { 1, 19, 32 } } } },
  {     // UV plane
    {   // Intra
      { // Band 0
        { 212, 35, 215 },
        { 113, 47, 169 },
        { 29, 48, 105 } },
      { // Band 1
        { 74, 129, 203 },
        { 106, 120, 203 },
        { 49, 107, 178 },
        { 19, 84, 144 },
        { 4, 50, 84 },
        { 1, 15, 25 } },
      { // Band 2
        { 71, 172, 217 },
        { 44, 141, 209 },
        { 15, 102, 173 },
        { 6, 76, 133 },
        { 2, 51, 89 },
        { 1, 24, 42 } },
      { // Band 3
        { 64, 185, 231 },
        { 31, 148, 216 },
        { 8, 103, 175 },
        { 3, 74, 131 },
        { 1, 46, 81 },
        { 1, 18, 30 } },
      { // Band 4
        { 65, 196, 235 },
        { 25, 157, 221 },
        { 5, 105, 174 },
        { 1, 67, 120 },
        { 1, 38, 69 },
        { 1, 15, 30 } },
      { // Band 5
        { 65, 204, 238 },
        { 30, 156, 224 },
        { 7, 107, 177 },
        { 2, 70, 124 },
        { 1, 42, 73 },
        { 1, 18, 34 } } },
    {   // Inter
      { // Band 0
        { 225, 86, 251 },
        { 144, 104, 235 },
        { 42, 99, 181 } },
      { // Band 1
        { 85, 175, 239 },
        { 112, 165, 229 },
        { 29, 136, 200 },
        { 12, 103, 162 },
        { 6, 77, 123 },
        { 2, 53, 84 } },
      { // Band 2
        { 75, 183, 239 },
        { 30, 155, 221 },
        { 3, 106, 171 },
        { 1, 74, 128 },
        { 1, 44, 76 },
        { 1, 17, 28 } },
      { // Band 3
        { 73, 185, 240 },
        { 27, 159, 222 },
        { 2, 107, 172 },
        { 1, 75, 127 },
        { 1, 42, 73 },
        { 1, 17, 29 } },
      { // Band 4
        { 62, 190, 238 },
        { 21, 159, 222 },
        { 2, 107, 172 },
        { 1, 72, 122 },
        { 1, 40, 71 },
        { 1, 18, 32 } },
      { // Band 5
        { 61, 199, 240 },
        { 27, 161, 226 },
        { 4, 113, 180 },
        { 1, 76, 129 },
        { 1, 46, 80 },
        { 1, 23, 41 } } } }
};

static const vp9_coeff_probs_model default_coef_probs_16x16[PLANE_TYPES] = {
  {     // Y plane
    {   // Intra
      { // Band 0
        { 7, 27, 153 },
        { 5, 30, 95 },
        { 1, 16, 30 } },
      { // Band 1
        { 50, 75, 127 },
        { 57, 75, 124 },
        { 27, 67, 108 },
        { 10, 54, 86 },
        { 1, 33, 52 },
        { 1, 12, 18 } },
      { // Band 2
        { 43, 125, 151 },
        { 26, 108, 148 },
        { 7, 83, 122 },
        { 2, 59, 89 },
        { 1, 38, 60 },
        { 1, 17, 27 } },
      { // Band 3
        { 23, 144, 163 },
        { 13, 112, 154 },
        { 2, 75, 117 },
        { 1, 50, 81 },
        { 1, 31, 51 },
        { 1, 14, 23 } },
      { // Band 4
        { 18, 162, 185 },
        { 6, 123, 171 },
        { 1, 78, 125 },
        { 1, 51, 86 },
        { 1, 31, 54 },
        { 1, 14, 23 } },
      { // Band 5
        { 15, 199, 227 },
        { 3, 150, 204 },
        { 1, 91, 146 },
        { 1, 55, 95 },
        { 1, 30, 53 },
        { 1, 11, 20 } } },
    {   // Inter
      { // Band 0
        { 19, 55, 240 },
        { 19, 59, 196 },
        { 3, 52, 105 } },
      { // Band 1
        { 41, 166, 207 },
        { 104, 153, 199 },
        { 31, 123, 181 },
        { 14, 101, 152 },
        { 5, 72, 106 },
        { 1, 36, 52 } },
      { // Band 2
        { 35, 176, 211 },
        { 12, 131, 190 },
        { 2, 88, 144 },
        { 1, 60, 101 },
        { 1, 36, 60 },
        { 1, 16, 28 } },
      { // Band 3
        { 28, 183, 213 },
        { 8, 134, 191 },
        { 1, 86, 142 },
        { 1, 56, 96 },
        { 1, 30, 53 },
        { 1, 12, 20 } },
      { // Band 4
        { 20, 190, 215 },
        { 4, 135, 192 },
        { 1, 84, 139 },
        { 1, 53, 91 },
        { 1, 28, 49 },
        { 1, 11, 20 } },
      { // Band 5
        { 13, 196, 216 },
        { 2, 137, 192 },
        { 1, 86, 143 },
        { 1, 57, 99 },
        { 1, 32, 56 },
        { 1, 13, 24 } } } },
  {     // UV plane
    {   // Intra
      { // Band 0
        { 211, 29, 217 },
        { 96, 47, 156 },
        { 22, 43, 87 } },
      { // Band 1
        { 78, 120, 193 },
        { 111, 116, 186 },
        { 46, 102, 164 },
        { 15, 80, 128 },
        { 2, 49, 76 },
        { 1, 18, 28 } },
      { // Band 2
        { 71, 161, 203 },
        { 42, 132, 192 },
        { 10, 98, 150 },
        { 3, 69, 109 },
        { 1, 44, 70 },
        { 1, 18, 29 } },
      { // Band 3
        { 57, 186, 211 },
        { 30, 140, 196 },
        { 4, 93, 146 },
        { 1, 62, 102 },
        { 1, 38, 65 },
        { 1, 16, 27 } },
      { // Band 4
        { 47, 199, 217 },
        { 14, 145, 196 },
        { 1, 88, 142 },
        { 1, 57, 98 },
        { 1, 36, 62 },
        { 1, 15, 26 } },
      { // Band 5
        { 26, 219, 229 },
        { 5, 155, 207 },
        { 1, 94, 151 },
        { 1, 60, 104 },
        { 1, 36, 62 },
        { 1, 16, 28 } } },
    {   // Inter
      { // Band 0
        { 233, 29, 248 },
        { 146, 47, 220 },
        { 43, 52, 140 } },
      { // Band 1
        { 100, 163, 232 },
        { 179, 161, 222 },
        { 63, 142, 204 },
        { 37, 113, 174 },
        { 26, 89, 137 },
        { 18, 68, 97 } },
      { // Band 2
        { 85, 181, 230 },
        { 32, 146, 209 },
        { 7, 100, 164 },
        { 3, 71, 121 },
        { 1, 45, 77 },
        { 1, 18, 30 } },
      { // Band 3
        { 65, 187, 230 },
        { 20, 148, 207 },
        { 2, 97, 159 },
        { 1, 68, 116 },
        { 1, 40, 70 },
        { 1, 14, 29 } },
      { // Band 4
        { 40, 194, 227 },
        { 8, 147, 204 },
        { 1, 94, 155 },
        { 1, 65, 112 },
        { 1, 39, 66 },
        { 1, 14, 26 } },
      { // Band 5
        { 16, 208, 228 },
        { 3, 151, 207 },
        { 1, 98, 160 },
        { 1, 67, 117 },
        { 1, 41, 74 },
        { 1, 17, 31 } } } }
};

static const vp9_coeff_probs_model default_coef_probs_32x32[PLANE_TYPES] = {
  {     // Y plane
    {   // Intra
      { // Band 0
        { 17, 38, 140 },
        { 7, 34, 80 },
        { 1, 17, 29 } },
      { // Band 1
        { 37, 75, 128 },
        { 41, 76, 128 },
        { 26, 66, 116 },
        { 12, 52, 94 },
        { 2, 32, 55 },
        { 1, 10, 16 } },
      { // Band 2
        { 50, 127, 154 },
        { 37, 109, 152 },
        { 16, 82, 121 },
        { 5, 59, 85 },
        { 1, 35, 54 },
        { 1, 13, 20 } },
      { // Band 3
        { 40, 142, 167 },
        { 17, 110, 157 },
        { 2, 71, 112 },
        { 1, 44, 72 },
        { 1, 27, 45 },
        { 1, 11, 17 } },
      { // Band 4
        { 30, 175, 188 },
        { 9, 124, 169 },
        { 1, 74, 116 },
        { 1, 48, 78 },
        { 1, 30, 49 },
        { 1, 11, 18 } },
      { // Band 5
        { 10, 222, 223 },
        { 2, 150, 194 },
        { 1, 83, 128 },
        { 1, 48, 79 },
        { 1, 27, 45 },
        { 1, 11, 17 } } },
    {   // Inter
      { // Band 0
        { 36, 41, 235 },
        { 29, 36, 193 },
        { 10, 27, 111 } },
      { // Band 1
        { 85, 165, 222 },
        { 177, 162, 215 },
        { 110, 135, 195 },
        { 57, 113, 168 },
        { 23, 83, 120 },
        { 10, 49, 61 } },
      { // Band 2
        { 85, 190, 223 },
        { 36, 139, 200 },
        { 5, 90, 146 },
        { 1, 60, 103 },
        { 1, 38, 65 },
        { 1, 18, 30 } },
      { // Band 3
        { 72, 202, 223 },
        { 23, 141, 199 },
        { 2, 86, 140 },
        { 1, 56, 97 },
        { 1, 36, 61 },
        { 1, 16, 27 } },
      { // Band 4
        { 55, 218, 225 },
        { 13, 145, 200 },
        { 1, 86, 141 },
        { 1, 57, 99 },
        { 1, 35, 61 },
        { 1, 13, 22 } },
      { // Band 5
        { 15, 235, 212 },
        { 1, 132, 184 },
        { 1, 84, 139 },
        { 1, 57, 97 },
        { 1, 34, 56 },
        { 1, 14, 23 } } } },
  {     // UV plane
    {   // Intra
      { // Band 0
        { 181, 21, 201 },
        { 61, 37, 123 },
        { 10, 38, 71 } },
      { // Band 1
        { 47, 106, 172 },
        { 95, 104, 173 },
        { 42, 93, 159 },
        { 18, 77, 131 },
        { 4, 50, 81 },
        { 1, 17, 23 } },
      { // Band 2
        { 62, 147, 199 },
        { 44, 130, 189 },
        { 28, 102, 154 },
        { 18, 75, 115 },
        { 2, 44, 65 },
        { 1, 12, 19 } },
      { // Band 3
        { 55, 153, 210 },
        { 24, 130, 194 },
        { 3, 93, 146 },
        { 1, 61, 97 },
        { 1, 31, 50 },
        { 1, 10, 16 } },
      { // Band 4
        { 49, 186, 223 },
        { 17, 148, 204 },
        { 1, 96, 142 },
        { 1, 53, 83 },
        { 1, 26, 44 },
        { 1, 11, 17 } },
      { // Band 5
        { 13, 217, 212 },
        { 2, 136, 180 },
        { 1, 78, 124 },
        { 1, 50, 83 },
        { 1, 29, 49 },
        { 1, 14, 23 } } },
    {   // Inter
      { // Band 0
        { 197, 13, 247 },
        { 82, 17, 222 },
        { 25, 17, 162 } },
      { // Band 1
        { 126, 186, 247 },
        { 234, 191, 243 },
        { 176, 177, 234 },
        { 104, 158, 220 },
        { 66, 128, 186 },
        { 55, 90, 137 } },
      { // Band 2
        { 111, 197, 242 },
        { 46, 158, 219 },
        { 9, 104, 171 },
        { 2, 65, 125 },
        { 1, 44, 80 },
        { 1, 17, 91 } },
      { // Band 3
        { 104, 208, 245 },
        { 39, 168, 224 },
        { 3, 109, 162 },
        { 1, 79, 124 },
        { 1, 50, 102 },
        { 1, 43, 102 } },
      { // Band 4
        { 84, 220, 246 },
        { 31, 177, 231 },
        { 2, 115, 180 },
        { 1, 79, 134 },
        { 1, 55, 77 },
        { 1, 60, 79 } },
      { // Band 5
        { 43, 243, 240 },
        { 8, 180, 217 },
        { 1, 115, 166 },
        { 1, 84, 121 },
        { 1, 51, 67 },
        { 1, 16, 6 } } } }
};

/* ---- libvpx: vp9/common/vp9_entropymode.c (default mode probabilities, trees) ---- */

static const vpx_prob default_if_y_probs[BLOCK_SIZE_GROUPS][INTRA_MODES - 1] = {
  { 65, 32, 18, 144, 162, 194, 41, 51, 98 },   // block_size < 8x8
  { 132, 68, 18, 165, 217, 196, 45, 40, 78 },  // block_size < 16x16
  { 173, 80, 19, 176, 240, 193, 64, 35, 46 },  // block_size < 32x32
  { 221, 135, 38, 194, 248, 121, 96, 85, 29 }  // block_size >= 32x32
};

static const vpx_prob default_if_uv_probs[INTRA_MODES][INTRA_MODES - 1] = {
  { 120, 7, 76, 176, 208, 126, 28, 54, 103 },   // y = dc
  { 48, 12, 154, 155, 139, 90, 34, 117, 119 },  // y = v
  { 67, 6, 25, 204, 243, 158, 13, 21, 96 },     // y = h
  { 97, 5, 44, 131, 176, 139, 48, 68, 97 },     // y = d45
  { 83, 5, 42, 156, 111, 152, 26, 49, 152 },    // y = d135
  { 80, 5, 58, 178, 74, 83, 33, 62, 145 },      // y = d117
  { 86, 5, 32, 154, 192, 168, 14, 22, 163 },    // y = d153
  { 85, 5, 32, 156, 216, 148, 19, 29, 73 },     // y = d207
  { 77, 7, 64, 116, 132, 122, 37, 126, 120 },   // y = d63
  { 101, 21, 107, 181, 192, 103, 19, 67, 125 }  // y = tm
};

static const vpx_prob
    default_partition_probs[PARTITION_CONTEXTS][PARTITION_TYPES - 1] = {
      // 8x8 -> 4x4
      { 199, 122, 141 },  // a/l both not split
      { 147, 63, 159 },   // a split, l not split
      { 148, 133, 118 },  // l split, a not split
      { 121, 104, 114 },  // a/l both split
      // 16x16 -> 8x8
      { 174, 73, 87 },  // a/l both not split
      { 92, 41, 83 },   // a split, l not split
      { 82, 99, 50 },   // l split, a not split
      { 53, 39, 39 },   // a/l both split
      // 32x32 -> 16x16
      { 177, 58, 59 },  // a/l both not split
      { 68, 26, 63 },   // a split, l not split
      { 52, 79, 25 },   // l split, a not split
      { 17, 14, 12 },   // a/l both split
      // 64x64 -> 32x32
      { 222, 34, 30 },  // a/l both not split
      { 72, 16, 44 },   // a split, l not split
      { 58, 32, 12 },   // l split, a not split
      { 10, 7, 6 },     // a/l both split
    };

static const vpx_prob
    default_inter_mode_probs[INTER_MODE_CONTEXTS][INTER_MODES - 1] = {
      { 2, 173, 34 },  // 0 = both zero mv
      { 7, 145, 85 },  // 1 = one zero mv + one a predicted mv
      { 7, 166, 63 },  // 2 = two predicted mvs
      { 7, 94, 66 },   // 3 = one predicted/zero and one new mv
      { 8, 64, 46 },   // 4 = two new mvs
      { 17, 81, 31 },  // 5 = one intra neighbour + x
      { 25, 29, 30 },  // 6 = two intra neighbours
    };

/* Array indices are identical to previously-existing INTRAMODECONTEXTNODES. */
static const vpx_tree_index tree_intra_mode[TREE_SIZE(INTRA_MODES)] = {
  -DC_PRED,   2,          /* 0 = DC_NODE */
  -TM_PRED,   4,          /* 1 = TM_NODE */
  -V_PRED,    6,          /* 2 = V_NODE */
  8,          12,         /* 3 = COM_NODE */
  -H_PRED,    10,         /* 4 = H_NODE */
  -D135_PRED, -D117_PRED, /* 5 = D135_NODE */
  -D45_PRED,  14,         /* 6 = D45_NODE */
  -D63_PRED,  16,         /* 7 = D63_NODE */
  -D153_PRED, -D207_PRED  /* 8 = D153_NODE */
};

static const vpx_tree_index tree_inter_mode[TREE_SIZE(INTER_MODES)] = {
  -INTER_OFFSET(ZEROMV), 2, -INTER_OFFSET(NEARESTMV), 4, -INTER_OFFSET(NEARMV),
  -INTER_OFFSET(NEWMV)
};

static const vpx_tree_index tree_partition[TREE_SIZE(PARTITION_TYPES)] = {
  -PARTITION_NONE, 2, -PARTITION_HORZ, 4, -PARTITION_VERT, -PARTITION_SPLIT
};

static const vpx_prob default_intra_inter_p[INTRA_INTER_CONTEXTS] = { 9, 102,
                                                                      187,
                                                                      225 };

static const vpx_prob default_comp_inter_p[COMP_INTER_CONTEXTS] = { 239, 183,
                                                                    119, 96,
                                                                    41 };

static const vpx_prob default_comp_ref_p[REF_CONTEXTS] = { 50, 126, 123, 221,
                                                           226 };

static const vpx_prob default_single_ref_p[REF_CONTEXTS][2] = {
  { 33, 16 }, { 77, 74 }, { 142, 142 }, { 172, 170 }, { 238, 247 }
};

static const struct tx_probs default_tx_probs = { { { 3, 136, 37 },
                                                    { 5, 52, 13 } },

                                                  { { 20, 152 }, { 15, 101 } },

                                                  { { 100 }, { 66 } } };

static const vpx_prob default_skip_probs[SKIP_CONTEXTS] = { 192, 128, 64 };

static const vpx_prob default_switchable_interp_prob[SWITCHABLE_FILTER_CONTEXTS]
                                                    [SWITCHABLE_FILTERS - 1] = {
                                                      { 235, 162 },
                                                      { 36, 255 },
                                                      { 34, 3 },
                                                      { 149, 144 },
                                                    };

static const vpx_tree_index tree_switchable_interp[TREE_SIZE(
    SWITCHABLE_FILTERS)] = { -EIGHTTAP, 2, -EIGHTTAP_SMOOTH, -EIGHTTAP_SHARP };

/* ---- libvpx: vp9/common/vp9_entropymv.c (trees, default MV context) ---- */

static const vpx_tree_index tree_mv_joint[TREE_SIZE(MV_JOINTS)] = {
  -MV_JOINT_ZERO, 2, -MV_JOINT_HNZVZ, 4, -MV_JOINT_HZVNZ, -MV_JOINT_HNZVNZ
};

static const vpx_tree_index tree_mv_class[TREE_SIZE(MV_CLASSES)] = {
  -MV_CLASS_0, 2,           -MV_CLASS_1, 4,           6,
  8,           -MV_CLASS_2, -MV_CLASS_3, 10,          12,
  -MV_CLASS_4, -MV_CLASS_5, -MV_CLASS_6, 14,          16,
  18,          -MV_CLASS_7, -MV_CLASS_8, -MV_CLASS_9, -MV_CLASS_10,
};

static const vpx_tree_index tree_mv_class0[TREE_SIZE(CLASS0_SIZE)] = { -0, -1 };

static const vpx_tree_index tree_mv_fp[TREE_SIZE(MV_FP_SIZE)] = { -0, 2,  -1,
                                                               4,  -2, -3 };

static const nmv_context default_nmv_context = {
  { 32, 64, 96 },
  { {
        // Vertical component
        128,                                                   // sign
        { 224, 144, 192, 168, 192, 176, 192, 198, 198, 245 },  // class
        { 216 },                                               // class0
        { 136, 140, 148, 160, 176, 192, 224, 234, 234, 240 },  // bits
        { { 128, 128, 64 }, { 96, 112, 64 } },                 // class0_fp
        { 64, 96, 64 },                                        // fp
        160,                                                   // class0_hp bit
        128,                                                   // hp
    },
    {
        // Horizontal component
        128,                                                   // sign
        { 216, 128, 176, 160, 176, 176, 192, 198, 198, 208 },  // class
        { 208 },                                               // class0
        { 136, 140, 148, 160, 176, 192, 224, 234, 234, 240 },  // bits
        { { 128, 128, 64 }, { 96, 112, 64 } },                 // class0_fp
        { 64, 96, 64 },                                        // fp
        160,                                                   // class0_hp bit
        128,                                                   // hp
    } },
};

/* ---- libvpx: vp9/common/vp9_quant_common.c (8-bit lookups) ---- */

#define QINDEX_RANGE 256
static const int16_t dc_qlookup[QINDEX_RANGE] = {
  4,    8,    8,    9,    10,  11,  12,  12,  13,  14,  15,   16,   17,   18,
  19,   19,   20,   21,   22,  23,  24,  25,  26,  26,  27,   28,   29,   30,
  31,   32,   32,   33,   34,  35,  36,  37,  38,  38,  39,   40,   41,   42,
  43,   43,   44,   45,   46,  47,  48,  48,  49,  50,  51,   52,   53,   53,
  54,   55,   56,   57,   57,  58,  59,  60,  61,  62,  62,   63,   64,   65,
  66,   66,   67,   68,   69,  70,  70,  71,  72,  73,  74,   74,   75,   76,
  77,   78,   78,   79,   80,  81,  81,  82,  83,  84,  85,   85,   87,   88,
  90,   92,   93,   95,   96,  98,  99,  101, 102, 104, 105,  107,  108,  110,
  111,  113,  114,  116,  117, 118, 120, 121, 123, 125, 127,  129,  131,  134,
  136,  138,  140,  142,  144, 146, 148, 150, 152, 154, 156,  158,  161,  164,
  166,  169,  172,  174,  177, 180, 182, 185, 187, 190, 192,  195,  199,  202,
  205,  208,  211,  214,  217, 220, 223, 226, 230, 233, 237,  240,  243,  247,
  250,  253,  257,  261,  265, 269, 272, 276, 280, 284, 288,  292,  296,  300,
  304,  309,  313,  317,  322, 326, 330, 335, 340, 344, 349,  354,  359,  364,
  369,  374,  379,  384,  389, 395, 400, 406, 411, 417, 423,  429,  435,  441,
  447,  454,  461,  467,  475, 482, 489, 497, 505, 513, 522,  530,  539,  549,
  559,  569,  579,  590,  602, 614, 626, 640, 654, 668, 684,  700,  717,  736,
  755,  775,  796,  819,  843, 869, 896, 925, 955, 988, 1022, 1058, 1098, 1139,
  1184, 1232, 1282, 1336,
};

static const int16_t ac_qlookup[QINDEX_RANGE] = {
  4,    8,    9,    10,   11,   12,   13,   14,   15,   16,   17,   18,   19,
  20,   21,   22,   23,   24,   25,   26,   27,   28,   29,   30,   31,   32,
  33,   34,   35,   36,   37,   38,   39,   40,   41,   42,   43,   44,   45,
  46,   47,   48,   49,   50,   51,   52,   53,   54,   55,   56,   57,   58,
  59,   60,   61,   62,   63,   64,   65,   66,   67,   68,   69,   70,   71,
  72,   73,   74,   75,   76,   77,   78,   79,   80,   81,   82,   83,   84,
  85,   86,   87,   88,   89,   90,   91,   92,   93,   94,   95,   96,   97,
  98,   99,   100,  101,  102,  104,  106,  108,  110,  112,  114,  116,  118,
  120,  122,  124,  126,  128,  130,  132,  134,  136,  138,  140,  142,  144,
  146,  148,  150,  152,  155,  158,  161,  164,  167,  170,  173,  176,  179,
  182,  185,  188,  191,  194,  197,  200,  203,  207,  211,  215,  219,  223,
  227,  231,  235,  239,  243,  247,  251,  255,  260,  265,  270,  275,  280,
  285,  290,  295,  300,  305,  311,  317,  323,  329,  335,  341,  347,  353,
  359,  366,  373,  380,  387,  394,  401,  408,  416,  424,  432,  440,  448,
  456,  465,  474,  483,  492,  501,  510,  520,  530,  540,  550,  560,  571,
  582,  593,  604,  615,  627,  639,  651,  663,  676,  689,  702,  715,  729,
  743,  757,  771,  786,  801,  816,  832,  848,  864,  881,  898,  915,  933,
  951,  969,  988,  1007, 1026, 1046, 1066, 1087, 1108, 1129, 1151, 1173, 1196,
  1219, 1243, 1267, 1292, 1317, 1343, 1369, 1396, 1423, 1451, 1479, 1508, 1537,
  1567, 1597, 1628, 1660, 1692, 1725, 1759, 1793, 1828,
};

/* ---- libvpx: vpx_dsp/prob.h, prob.c (merging) ---- */

static vpx_prob get_prob(unsigned int num, unsigned int den)
{
   const int p = (int)(((uint64_t)num * 256 + (den >> 1)) / den);
   const int clipped_prob = p | ((255 - p) >> 23) | (p == 0);
   return (vpx_prob)clipped_prob;
}

static vpx_prob get_binary_prob(unsigned int n0, unsigned int n1)
{
   const unsigned int den = n0 + n1;
   if (den == 0)
      return 128u;
   return get_prob(n0, den);
}

static vpx_prob weighted_prob(int prob1, int prob2, int factor)
{
   return (vpx_prob)ROUND_POWER_OF_TWO(prob1 * (256 - factor) + prob2 * factor, 8);
}

static vpx_prob merge_probs(vpx_prob pre_prob, const unsigned int ct[2], unsigned int count_sat,
                            unsigned int max_update_factor)
{
   const vpx_prob prob = get_binary_prob(ct[0], ct[1]);
   const unsigned int count = VPXMIN(ct[0] + ct[1], count_sat);
   const unsigned int factor = max_update_factor * count / count_sat;
   return weighted_prob(pre_prob, prob, (int)factor);
}

static const int count_to_update_factor[MODE_MV_COUNT_SAT + 1] = {
   0, 6, 12, 19, 25, 32, 38, 44, 51, 57, 64, 70, 76, 83, 89, 96, 102, 108, 115, 121, 128
};

static vpx_prob mode_mv_merge_probs(vpx_prob pre_prob, const unsigned int ct[2])
{
   const unsigned int den = ct[0] + ct[1];
   if (den == 0)
      return pre_prob;
   const unsigned int count = VPXMIN(den, MODE_MV_COUNT_SAT);
   const unsigned int factor = (unsigned)count_to_update_factor[count];
   const vpx_prob prob = get_prob(ct[0], den);
   return weighted_prob(pre_prob, prob, (int)factor);
}

static unsigned int tree_merge_probs_impl(unsigned int i, const vpx_tree_index *tree, const vpx_prob *pre_probs,
                                          const unsigned int *counts, vpx_prob *probs)
{
   const int l = tree[i];
   const unsigned int left_count =
      (l <= 0) ? counts[-l] : tree_merge_probs_impl((unsigned)l, tree, pre_probs, counts, probs);
   const int r = tree[i + 1];
   const unsigned int right_count =
      (r <= 0) ? counts[-r] : tree_merge_probs_impl((unsigned)r, tree, pre_probs, counts, probs);
   const unsigned int ct[2] = { left_count, right_count };
   probs[i >> 1] = mode_mv_merge_probs(pre_probs[i >> 1], ct);
   return left_count + right_count;
}

static void vpx_tree_merge_probs(const vpx_tree_index *tree, const vpx_prob *pre_probs, const unsigned int *counts,
                                 vpx_prob *probs)
{
   tree_merge_probs_impl(0, tree, pre_probs, counts, probs);
}

/* ---- defaults (libvpx vp9_default_coef_probs, init_mode_probs, vp9_init_mv_probs) ---- */

void sunxi_vp9_default_context(sunxi_vp9_frame_context *fc)
{
   memset(fc, 0, sizeof(*fc));
   memcpy(fc->coef_probs[0], default_coef_probs_4x4, sizeof(default_coef_probs_4x4));
   memcpy(fc->coef_probs[1], default_coef_probs_8x8, sizeof(default_coef_probs_8x8));
   memcpy(fc->coef_probs[2], default_coef_probs_16x16, sizeof(default_coef_probs_16x16));
   memcpy(fc->coef_probs[3], default_coef_probs_32x32, sizeof(default_coef_probs_32x32));
   memcpy(fc->uv_mode_prob, default_if_uv_probs, sizeof(default_if_uv_probs));
   memcpy(fc->y_mode_prob, default_if_y_probs, sizeof(default_if_y_probs));
   memcpy(fc->switchable_interp_prob, default_switchable_interp_prob, sizeof(default_switchable_interp_prob));
   memcpy(fc->partition_prob, default_partition_probs, sizeof(default_partition_probs));
   memcpy(fc->intra_inter_prob, default_intra_inter_p, sizeof(default_intra_inter_p));
   memcpy(fc->comp_inter_prob, default_comp_inter_p, sizeof(default_comp_inter_p));
   memcpy(fc->comp_ref_prob, default_comp_ref_p, sizeof(default_comp_ref_p));
   memcpy(fc->single_ref_prob, default_single_ref_p, sizeof(default_single_ref_p));
   memcpy(&fc->tx_probs, &default_tx_probs, sizeof(default_tx_probs));
   memcpy(fc->skip_probs, default_skip_probs, sizeof(default_skip_probs));
   memcpy(fc->inter_mode_probs, default_inter_mode_probs, sizeof(default_inter_mode_probs));
   memcpy(&fc->nmvc, &default_nmv_context, sizeof(default_nmv_context));
   fc->initialized = 1;
}

/* ---- the bool decoder (VP9 specification 9.2, our own code) ---- */

typedef struct {
   const uint8_t *data;
   size_t bits;      /* of the partition */
   size_t pos;       /* bits read into value */
   unsigned value;   /* BoolValue, 8 + some bits */
   unsigned range;
   bool error;
} BOOLD;

static unsigned NextBit(BOOLD *b)
{
   unsigned bit = 0;
   if (b->pos < b->bits)
      bit = (b->data[b->pos >> 3] >> (7u - (b->pos & 7u))) & 1u;
   else
      b->error = true;   /* BoolMaxBits below zero */
   b->pos++;
   return bit;
}

static bool BoolInit(BOOLD *b, const uint8_t *data, size_t size)
{
   b->data = data;
   b->bits = size * 8u;
   b->pos = 0;
   b->value = 0;
   b->error = size == 0;
   for (int i = 0; i < 8; ++i)
      b->value = (b->value << 1) | NextBit(b);
   b->range = 255;
   return !b->error;
}

static int vpx_read(BOOLD *b, int prob)
{
   const unsigned split = 1u + (((b->range - 1u) * (unsigned)prob) >> 8);
   int bit;
   if (b->value < split) {
      b->range = split;
      bit = 0;
   } else {
      b->range -= split;
      b->value -= split;
      bit = 1;
   }
   while (b->range < 128u) {
      b->value = (b->value << 1) | NextBit(b);
      b->range <<= 1;
   }
   return bit;
}

static int vpx_read_bit(BOOLD *b)
{
   return vpx_read(b, 128);
}

static int vpx_read_literal(BOOLD *b, int bits)
{
   int literal = 0;
   for (int bit = bits - 1; bit >= 0; bit--)
      literal |= vpx_read_bit(b) << bit;
   return literal;
}

/* ---- libvpx: vp9/decoder/vp9_dsubexp.c ---- */

static int inv_recenter_nonneg(int v, int m)
{
   if (v > 2 * m)
      return v;
   return (v & 1) ? m - ((v + 1) >> 1) : m + (v >> 1);
}

static int decode_uniform(BOOLD *r)
{
   const int l = 8;
   const int m = (1 << l) - 191;
   const int v = vpx_read_literal(r, l - 1);
   return v < m ? v : (v << 1) - m + vpx_read_bit(r);
}

static int inv_remap_prob(int v, int m)
{
   static const uint8_t inv_map_table[MAX_PROB] = {
      7,   20,  33,  46,  59,  72,  85,  98,  111, 124, 137, 150, 163, 176, 189, 202, 215, 228, 241, 254, 1,   2,
      3,   4,   5,   6,   8,   9,   10,  11,  12,  13,  14,  15,  16,  17,  18,  19,  21,  22,  23,  24,  25,  26,
      27,  28,  29,  30,  31,  32,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  47,  48,  49,  50,
      51,  52,  53,  54,  55,  56,  57,  58,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,  70,  71,  73,  74,
      75,  76,  77,  78,  79,  80,  81,  82,  83,  84,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,
      99,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
      122, 123, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 138, 139, 140, 141, 142, 143, 144, 145,
      146, 147, 148, 149, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 164, 165, 166, 167, 168, 169,
      170, 171, 172, 173, 174, 175, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 190, 191, 192, 193,
      194, 195, 196, 197, 198, 199, 200, 201, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 216, 217,
      218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240,
      242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 253
   };
   if (v < 0 || v >= MAX_PROB)
      v = MAX_PROB - 1;   /* corrupt data: libvpx asserts; keep it in the table */
   v = inv_map_table[v];
   m--;
   if ((m << 1) <= MAX_PROB)
      return 1 + inv_recenter_nonneg(v, m);
   return MAX_PROB - inv_recenter_nonneg(v, MAX_PROB - 1 - m);
}

static int decode_term_subexp(BOOLD *r)
{
   if (!vpx_read_bit(r))
      return vpx_read_literal(r, 4);
   if (!vpx_read_bit(r))
      return vpx_read_literal(r, 4) + 16;
   if (!vpx_read_bit(r))
      return vpx_read_literal(r, 5) + 32;
   return decode_uniform(r) + 64;
}

static void vp9_diff_update_prob(BOOLD *r, vpx_prob *p)
{
   if (vpx_read(r, DIFF_UPDATE_PROB)) {
      const int delp = decode_term_subexp(r);
      *p = (vpx_prob)inv_remap_prob(delp, *p);
   }
}

/* ---- libvpx: vp9/decoder/vp9_decodeframe.c (read_compressed_header and its readers) ---- */

static uint8_t read_tx_mode(BOOLD *r)
{
   int tx_mode = vpx_read_literal(r, 2);
   if (tx_mode == 3)   /* ALLOW_32X32 */
      tx_mode += vpx_read_bit(r);
   return (uint8_t)tx_mode;
}

static void read_tx_mode_probs(struct tx_probs *tx_probs, BOOLD *r)
{
   int i, j;
   for (i = 0; i < TX_SIZE_CONTEXTS; ++i)
      for (j = 0; j < TX_SIZES - 3; ++j)
         vp9_diff_update_prob(r, &tx_probs->p8x8[i][j]);
   for (i = 0; i < TX_SIZE_CONTEXTS; ++i)
      for (j = 0; j < TX_SIZES - 2; ++j)
         vp9_diff_update_prob(r, &tx_probs->p16x16[i][j]);
   for (i = 0; i < TX_SIZE_CONTEXTS; ++i)
      for (j = 0; j < TX_SIZES - 1; ++j)
         vp9_diff_update_prob(r, &tx_probs->p32x32[i][j]);
}

static void read_coef_probs_common(vp9_coeff_probs_model *coef_probs, BOOLD *r)
{
   int i, j, k, l, m;
   if (vpx_read_bit(r))
      for (i = 0; i < PLANE_TYPES; ++i)
         for (j = 0; j < REF_TYPES; ++j)
            for (k = 0; k < COEF_BANDS; ++k)
               for (l = 0; l < BAND_COEFF_CONTEXTS(k); ++l)
                  for (m = 0; m < UNCONSTRAINED_NODES; ++m)
                     vp9_diff_update_prob(r, &coef_probs[i][j][k][l][m]);
}

static void update_mv_probs(vpx_prob *p, int n, BOOLD *r)
{
   for (int i = 0; i < n; ++i)
      if (vpx_read(r, MV_UPDATE_PROB))
         p[i] = (vpx_prob)((vpx_read_literal(r, 7) << 1) | 1);
}

static void read_mv_probs(nmv_context *ctx, int allow_hp, BOOLD *r)
{
   int i, j;
   update_mv_probs(ctx->joints, MV_JOINTS - 1, r);
   for (i = 0; i < 2; ++i) {
      sunxi_vp9_mv_component *const comp_ctx = &ctx->comps[i];
      update_mv_probs(&comp_ctx->sign, 1, r);
      update_mv_probs(comp_ctx->classes, MV_CLASSES - 1, r);
      update_mv_probs(comp_ctx->class0, CLASS0_SIZE - 1, r);
      update_mv_probs(comp_ctx->bits, MV_OFFSET_BITS, r);
   }
   for (i = 0; i < 2; ++i) {
      sunxi_vp9_mv_component *const comp_ctx = &ctx->comps[i];
      for (j = 0; j < CLASS0_SIZE; ++j)
         update_mv_probs(comp_ctx->class0_fp[j], MV_FP_SIZE - 1, r);
      update_mv_probs(comp_ctx->fp, 3, r);
   }
   if (allow_hp) {
      for (i = 0; i < 2; ++i) {
         sunxi_vp9_mv_component *const comp_ctx = &ctx->comps[i];
         update_mv_probs(&comp_ctx->class0_hp, 1, r);
         update_mv_probs(&comp_ctx->hp, 1, r);
      }
   }
}

int sunxi_vp9_read_compressed_header(sunxi_vp9_frame_context *fc, const sunxi_vp9_header_info *info,
                                     const uint8_t *data, size_t size, uint8_t *tx_mode_out, uint8_t *reference_mode_out)
{
   BOOLD r;
   if (!fc || !info || !data || !BoolInit(&r, data, size) || vpx_read_bit(&r) != 0)
      return -1;   /* the marker bit */
   const uint8_t tx_mode = info->lossless ? 0 : read_tx_mode(&r);
   if (tx_mode == SUNXI_VP9_TX_MODE_SELECT)
      read_tx_mode_probs((struct tx_probs *)&fc->tx_probs, &r);
   /* read_coef_probs: tx sizes up to the biggest the mode allows */
   static const uint8_t tx_mode_to_biggest_tx_size[5] = { 0, 1, 2, 3, 3 };
   for (int tx_size = 0; tx_size <= tx_mode_to_biggest_tx_size[tx_mode]; ++tx_size)
      read_coef_probs_common((vp9_coeff_probs_model *)fc->coef_probs[tx_size], &r);
   for (int k = 0; k < SKIP_CONTEXTS; ++k)
      vp9_diff_update_prob(&r, &fc->skip_probs[k]);
   uint8_t reference_mode = SUNXI_VP9_SINGLE_REFERENCE;
   if (!info->intra) {
      int i, j;
      for (i = 0; i < INTER_MODE_CONTEXTS; ++i)
         for (j = 0; j < INTER_MODES - 1; ++j)
            vp9_diff_update_prob(&r, &fc->inter_mode_probs[i][j]);
      if (info->switchable)
         for (j = 0; j < SWITCHABLE_FILTER_CONTEXTS; ++j)
            for (i = 0; i < SWITCHABLE_FILTERS - 1; ++i)
               vp9_diff_update_prob(&r, &fc->switchable_interp_prob[j][i]);
      for (i = 0; i < INTRA_INTER_CONTEXTS; i++)
         vp9_diff_update_prob(&r, &fc->intra_inter_prob[i]);
      /* read_frame_reference_mode */
      if (info->compound_allowed)
         reference_mode = vpx_read_bit(&r) ? (vpx_read_bit(&r) ? SUNXI_VP9_REFERENCE_MODE_SELECT
                                                                : SUNXI_VP9_COMPOUND_REFERENCE)
                                           : SUNXI_VP9_SINGLE_REFERENCE;
      /* read_frame_reference_mode_probs */
      if (reference_mode == SUNXI_VP9_REFERENCE_MODE_SELECT)
         for (i = 0; i < COMP_INTER_CONTEXTS; ++i)
            vp9_diff_update_prob(&r, &fc->comp_inter_prob[i]);
      if (reference_mode != SUNXI_VP9_COMPOUND_REFERENCE)
         for (i = 0; i < REF_CONTEXTS; ++i) {
            vp9_diff_update_prob(&r, &fc->single_ref_prob[i][0]);
            vp9_diff_update_prob(&r, &fc->single_ref_prob[i][1]);
         }
      if (reference_mode != SUNXI_VP9_SINGLE_REFERENCE)
         for (i = 0; i < REF_CONTEXTS; ++i)
            vp9_diff_update_prob(&r, &fc->comp_ref_prob[i]);
      for (j = 0; j < BLOCK_SIZE_GROUPS; j++)
         for (i = 0; i < INTRA_MODES - 1; ++i)
            vp9_diff_update_prob(&r, &fc->y_mode_prob[j][i]);
      for (j = 0; j < PARTITION_CONTEXTS; ++j)
         for (i = 0; i < PARTITION_TYPES - 1; ++i)
            vp9_diff_update_prob(&r, &fc->partition_prob[j][i]);
      read_mv_probs((nmv_context *)&fc->nmvc, info->allow_hp, &r);
   }
   if (tx_mode_out)
      *tx_mode_out = tx_mode;
   if (reference_mode_out)
      *reference_mode_out = reference_mode;
   return r.error ? -1 : 0;
}

/* ---- libvpx: vp9_adapt_coef_probs (vp9/common/vp9_entropy.c) ---- */

#define COEF_COUNT_SAT 24
#define COEF_MAX_UPDATE_FACTOR 112
#define COEF_COUNT_SAT_KEY 24
#define COEF_MAX_UPDATE_FACTOR_KEY 112
#define COEF_COUNT_SAT_AFTER_KEY 24
#define COEF_MAX_UPDATE_FACTOR_AFTER_KEY 128

static void adapt_coef_probs(sunxi_vp9_frame_context *fc, const sunxi_vp9_frame_context *pre_fc,
                             const sunxi_vp9_counts *cts, int tx_size, unsigned int count_sat,
                             unsigned int update_factor)
{
   uint8_t(*const probs)[2][6][6][3] = fc->coef_probs[tx_size];
   const uint8_t(*const pre_probs)[2][6][6][3] = pre_fc->coef_probs[tx_size];
   const unsigned(*counts)[2][6][6][4] = cts->coef[tx_size];
   const unsigned(*eob_counts)[2][6][6] = cts->eob_branch[tx_size];
   int i, j, k, l, m;
   for (i = 0; i < PLANE_TYPES; ++i)
      for (j = 0; j < REF_TYPES; ++j)
         for (k = 0; k < COEF_BANDS; ++k)
            for (l = 0; l < BAND_COEFF_CONTEXTS(k); ++l) {
               const unsigned n0 = counts[i][j][k][l][0];
               const unsigned n1 = counts[i][j][k][l][1];
               const unsigned n2 = counts[i][j][k][l][2];
               const unsigned neob = counts[i][j][k][l][3];
               const unsigned int branch_ct[UNCONSTRAINED_NODES][2] = {
                  { neob, eob_counts[i][j][k][l] - neob }, { n0, n1 + n2 }, { n1, n2 }
               };
               for (m = 0; m < UNCONSTRAINED_NODES; ++m)
                  probs[i][j][k][l][m] = merge_probs(pre_probs[i][j][k][l][m], branch_ct[m], count_sat, update_factor);
            }
}

void sunxi_vp9_adapt_coef_probs(sunxi_vp9_frame_context *fc, const sunxi_vp9_frame_context *pre,
                                const sunxi_vp9_counts *counts, bool intra, bool last_frame_was_key)
{
   unsigned int count_sat, update_factor;
   if (intra) {
      update_factor = COEF_MAX_UPDATE_FACTOR_KEY;
      count_sat = COEF_COUNT_SAT_KEY;
   } else if (last_frame_was_key) {
      update_factor = COEF_MAX_UPDATE_FACTOR_AFTER_KEY; /* adapt quickly */
      count_sat = COEF_COUNT_SAT_AFTER_KEY;
   } else {
      update_factor = COEF_MAX_UPDATE_FACTOR;
      count_sat = COEF_COUNT_SAT;
   }
   for (int t = 0; t < TX_SIZES; t++)
      adapt_coef_probs(fc, pre, counts, t, count_sat, update_factor);
}

/* ---- libvpx: vp9_adapt_mode_probs (vp9/common/vp9_entropymode.c) ---- */

static void tx_counts_to_branch_counts_32x32(const unsigned int *tx_count_32x32p, unsigned int (*ct_32x32p)[2])
{
   ct_32x32p[0][0] = tx_count_32x32p[0];
   ct_32x32p[0][1] = tx_count_32x32p[1] + tx_count_32x32p[2] + tx_count_32x32p[3];
   ct_32x32p[1][0] = tx_count_32x32p[1];
   ct_32x32p[1][1] = tx_count_32x32p[2] + tx_count_32x32p[3];
   ct_32x32p[2][0] = tx_count_32x32p[2];
   ct_32x32p[2][1] = tx_count_32x32p[3];
}

static void tx_counts_to_branch_counts_16x16(const unsigned int *tx_count_16x16p, unsigned int (*ct_16x16p)[2])
{
   ct_16x16p[0][0] = tx_count_16x16p[0];
   ct_16x16p[0][1] = tx_count_16x16p[1] + tx_count_16x16p[2];
   ct_16x16p[1][0] = tx_count_16x16p[1];
   ct_16x16p[1][1] = tx_count_16x16p[2];
}

static void tx_counts_to_branch_counts_8x8(const unsigned int *tx_count_8x8p, unsigned int (*ct_8x8p)[2])
{
   ct_8x8p[0][0] = tx_count_8x8p[0];
   ct_8x8p[0][1] = tx_count_8x8p[1];
}

void sunxi_vp9_adapt_mode_probs(sunxi_vp9_frame_context *fc, const sunxi_vp9_frame_context *pre_fc,
                                const sunxi_vp9_counts *counts, bool switchable, bool tx_mode_select)
{
   int i, j;
   for (i = 0; i < INTRA_INTER_CONTEXTS; i++)
      fc->intra_inter_prob[i] = mode_mv_merge_probs(pre_fc->intra_inter_prob[i], counts->intra_inter[i]);
   for (i = 0; i < COMP_INTER_CONTEXTS; i++)
      fc->comp_inter_prob[i] = mode_mv_merge_probs(pre_fc->comp_inter_prob[i], counts->comp_inter[i]);
   for (i = 0; i < REF_CONTEXTS; i++)
      fc->comp_ref_prob[i] = mode_mv_merge_probs(pre_fc->comp_ref_prob[i], counts->comp_ref[i]);
   for (i = 0; i < REF_CONTEXTS; i++)
      for (j = 0; j < 2; j++)
         fc->single_ref_prob[i][j] = mode_mv_merge_probs(pre_fc->single_ref_prob[i][j], counts->single_ref[i][j]);
   for (i = 0; i < INTER_MODE_CONTEXTS; i++)
      vpx_tree_merge_probs(tree_inter_mode, pre_fc->inter_mode_probs[i], counts->inter_mode[i],
                           fc->inter_mode_probs[i]);
   for (i = 0; i < BLOCK_SIZE_GROUPS; i++)
      vpx_tree_merge_probs(tree_intra_mode, pre_fc->y_mode_prob[i], counts->y_mode[i], fc->y_mode_prob[i]);
   for (i = 0; i < INTRA_MODES; ++i)
      vpx_tree_merge_probs(tree_intra_mode, pre_fc->uv_mode_prob[i], counts->uv_mode[i], fc->uv_mode_prob[i]);
   for (i = 0; i < PARTITION_CONTEXTS; i++)
      vpx_tree_merge_probs(tree_partition, pre_fc->partition_prob[i], counts->partition[i], fc->partition_prob[i]);
   if (switchable) {
      for (i = 0; i < SWITCHABLE_FILTER_CONTEXTS; i++)
         vpx_tree_merge_probs(tree_switchable_interp, pre_fc->switchable_interp_prob[i], counts->switchable_interp[i],
                              fc->switchable_interp_prob[i]);
   }
   if (tx_mode_select) {
      unsigned int branch_ct_8x8p[TX_SIZES - 3][2];
      unsigned int branch_ct_16x16p[TX_SIZES - 2][2];
      unsigned int branch_ct_32x32p[TX_SIZES - 1][2];
      for (i = 0; i < TX_SIZE_CONTEXTS; ++i) {
         tx_counts_to_branch_counts_8x8(counts->tx.p8x8[i], branch_ct_8x8p);
         for (j = 0; j < TX_SIZES - 3; ++j)
            fc->tx_probs.p8x8[i][j] = mode_mv_merge_probs(pre_fc->tx_probs.p8x8[i][j], branch_ct_8x8p[j]);
         tx_counts_to_branch_counts_16x16(counts->tx.p16x16[i], branch_ct_16x16p);
         for (j = 0; j < TX_SIZES - 2; ++j)
            fc->tx_probs.p16x16[i][j] = mode_mv_merge_probs(pre_fc->tx_probs.p16x16[i][j], branch_ct_16x16p[j]);
         tx_counts_to_branch_counts_32x32(counts->tx.p32x32[i], branch_ct_32x32p);
         for (j = 0; j < TX_SIZES - 1; ++j)
            fc->tx_probs.p32x32[i][j] = mode_mv_merge_probs(pre_fc->tx_probs.p32x32[i][j], branch_ct_32x32p[j]);
      }
   }
   for (i = 0; i < SKIP_CONTEXTS; ++i)
      fc->skip_probs[i] = mode_mv_merge_probs(pre_fc->skip_probs[i], counts->skip[i]);
}

/* ---- libvpx: vp9_adapt_mv_probs (vp9/common/vp9_entropymv.c) ---- */

void sunxi_vp9_adapt_mv_probs(sunxi_vp9_frame_context *f, const sunxi_vp9_frame_context *pre,
                              const sunxi_vp9_counts *counts, bool allow_hp)
{
   int i, j;
   vpx_tree_merge_probs(tree_mv_joint, pre->nmvc.joints, counts->mv.joints, f->nmvc.joints);
   for (i = 0; i < 2; ++i) {
      sunxi_vp9_mv_component *comp = &f->nmvc.comps[i];
      const sunxi_vp9_mv_component *pre_comp = &pre->nmvc.comps[i];
      const sunxi_vp9_mv_component_counts *c = &counts->mv.comps[i];
      comp->sign = mode_mv_merge_probs(pre_comp->sign, c->sign);
      vpx_tree_merge_probs(tree_mv_class, pre_comp->classes, c->classes, comp->classes);
      vpx_tree_merge_probs(tree_mv_class0, pre_comp->class0, c->class0, comp->class0);
      for (j = 0; j < MV_OFFSET_BITS; ++j)
         comp->bits[j] = mode_mv_merge_probs(pre_comp->bits[j], c->bits[j]);
      for (j = 0; j < CLASS0_SIZE; ++j)
         vpx_tree_merge_probs(tree_mv_fp, pre_comp->class0_fp[j], c->class0_fp[j], comp->class0_fp[j]);
      vpx_tree_merge_probs(tree_mv_fp, pre_comp->fp, c->fp, comp->fp);
      if (allow_hp) {
         comp->class0_hp = mode_mv_merge_probs(pre_comp->class0_hp, c->class0_hp);
         comp->hp = mode_mv_merge_probs(pre_comp->hp, c->hp);
      }
   }
}

/* ---- libvpx: vp9_dc_quant / vp9_ac_quant (vp9/common/vp9_quant_common.c), 8-bit ---- */

static int Clamp255(int v)
{
   return v < 0 ? 0 : (v > 255 ? 255 : v);
}

int sunxi_vp9_dc_quant(int qindex, int delta)
{
   return dc_qlookup[Clamp255(qindex + delta)];
}

int sunxi_vp9_ac_quant(int qindex, int delta)
{
   return ac_qlookup[Clamp255(qindex + delta)];
}
