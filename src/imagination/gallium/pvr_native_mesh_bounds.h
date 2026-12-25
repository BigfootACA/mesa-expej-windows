/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Shawn Chain */
#ifndef PVR_NATIVE_MESH_BOUNDS_H
#define PVR_NATIVE_MESH_BOUNDS_H
#include <float.h>

/* Recover one scalar term of gl_Position from a constant-buffer word.
 * A separate slot for each input component preserves swizzles and rejects
 * any expression outside a four-term homogeneous transform. */
struct native_clip_transform {
   const nir_variable *input;
   unsigned words[4][4];
   unsigned present[4];
};

enum {
   NATIVE_POS_MAX_OPS = 128,
   NATIVE_POS_MAX_UBOS = 8,
};

enum native_pos_op_kind {
   NATIVE_POS_CONST_F,
   NATIVE_POS_CONST_I,
   NATIVE_POS_UBO_F,
   NATIVE_POS_UBO_I,
   NATIVE_POS_INPUT,
   NATIVE_POS_FNEG,
   NATIVE_POS_FABS,
   NATIVE_POS_FSAT,
   NATIVE_POS_FFLOOR,
   NATIVE_POS_FCEIL,
   NATIVE_POS_FTRUNC,
   NATIVE_POS_FFRACT,
   NATIVE_POS_FSQRT,
   NATIVE_POS_FRCP,
   NATIVE_POS_FRSQ,
   NATIVE_POS_FSIN,
   NATIVE_POS_FCOS,
   NATIVE_POS_FADD,
   NATIVE_POS_FSUB,
   NATIVE_POS_FMUL,
   NATIVE_POS_FMIN,
   NATIVE_POS_FMAX,
   NATIVE_POS_FFMA,
   NATIVE_POS_FEQ,
   NATIVE_POS_FNE,
   NATIVE_POS_FLT,
   NATIVE_POS_FGE,
   NATIVE_POS_INOT,
   NATIVE_POS_BCSEL_F,
   NATIVE_POS_LOOP,
};

struct native_pos_op {
   uint8_t kind;
   uint8_t comp;
   uint16_t ubo_word;
   int16_t a, b, c;
   float f0;
   int32_t i0;
   int16_t loop_body_start, loop_body_end, loop_body_res;
   int8_t loop_step;
   uint8_t loop_inclusive;
};

struct native_pos_prog {
   const nir_variable *input;
   unsigned num_ops;
   int16_t out[3];
   uint16_t ubo_words[NATIVE_POS_MAX_UBOS];
   uint8_t num_ubos;
   struct native_pos_op ops[NATIVE_POS_MAX_OPS];
};

struct native_derived_clip_transform {
   uint64_t id;
   struct native_clip_transform transform;
   struct native_pos_prog prog;
};

static const struct native_clip_transform *
native_get_linear_clip_transform(struct native_context *ctx);
static const struct native_derived_clip_transform *
native_get_derived_clip_transform(struct native_context *ctx);
static bool
native_derived_position_boxes(struct native_vertex_cache *cache,
                              const struct native_derived_clip_transform *dt,
                              unsigned word, const uint32_t *ubo_words,
                              unsigned ubo_dwords);
static inline bool
native_iv_pad(double *lo, double *hi);

static bool
native_clip_uniform(nir_scalar s, unsigned *word)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32 || nir_def_instr(s.def)->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *load = nir_def_as_intrinsic(s.def);
   if (load->intrinsic != nir_intrinsic_load_ubo || !nir_src_is_const(load->src[0]) ||
       nir_src_as_uint(load->src[0]) || !nir_src_is_const(load->src[1]))
      return false;
   uint64_t offset = nir_src_as_uint(load->src[1]);
   if (offset % 4 || offset / 4 + s.comp >= PVR_NATIVE_VERTEX_CONSTANT_DWORDS)
      return false;
   *word = offset / 4 + s.comp;
   return true;
}

static bool
native_clip_term(struct native_clip_transform *t, unsigned row, unsigned col, unsigned word)
{
   if (col >= 4 || (t->present[row] & BITFIELD_BIT(col)))
      return false;
   t->present[row] |= BITFIELD_BIT(col);
   t->words[row][col] = word;
   return true;
}

static bool
native_clip_expression(struct native_clip_transform *t, unsigned row, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (depth > 6 || s.def->bit_size != 32)
      return false;
   unsigned word;
   if (native_clip_uniform(s, &word))
      return native_clip_term(t, row, 3, word);
   if (nir_def_instr(s.def)->type != nir_instr_type_alu)
      return false;
   nir_op op = nir_scalar_as_alu(s)->op;
   if (op != nir_op_fadd && op != nir_op_fmul && op != nir_op_ffma)
      return false;
   nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   if (op == nir_op_fadd)
      return native_clip_expression(t, row, a, depth + 1) &&
             native_clip_expression(t, row, b, depth + 1);
   if (!native_clip_uniform(b, &word)) {
      if (!native_clip_uniform(a, &word))
         return false;
      a = b;
   }
   const nir_variable *var = pvr_native_filter_input(a, a.comp);
   if (!var || (t->input && t->input != var))
      return false;
   t->input = var;
   return native_clip_term(t, row, a.comp, word) &&
          (op != nir_op_ffma ||
           native_clip_expression(t, row, nir_scalar_chase_alu_src(s, 2), depth + 1));
}

/* Partition an immutable position stream once. Each box includes every
 * vertex assigned to its cell. Projecting the boxes therefore bounds every
 * triangle, even when its vertices belong to different cells. */
static bool
native_build_position_boxes(const uint8_t *base, unsigned stride_bytes,
                            unsigned count, unsigned components,
                            struct native_position_box *out_all,
                            struct native_position_box boxes[64])
{
   if (!base || !count || stride_bytes < components * sizeof(float) ||
       (components != 2 && components != 3))
      return false;
   struct native_position_box empty = {{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
   struct native_position_box all = empty;
   for (unsigned v = 0; v < count; v++) {
      float p[3] = {0.0f, 0.0f, 0.0f};
      memcpy(p, base + (size_t)v * stride_bytes, components * sizeof(float));
      for (unsigned k = 0; k < 3; k++) {
         if (!(fabsf(p[k]) < 1e12f))
            return false;
         all.lo[k] = MIN2(all.lo[k], p[k]);
         all.hi[k] = MAX2(all.hi[k], p[k]);
      }
   }
   if (out_all)
      *out_all = all;
   if (!boxes)
      return true;
   double scale[3];
   for (unsigned k = 0; k < 3; k++)
      scale[k] = all.hi[k] > all.lo[k] ? 4.0 / ((double)all.hi[k] - all.lo[k]) : 0;
   for (unsigned i = 0; i < 64; i++)
      boxes[i] = empty;
   for (unsigned v = 0; v < count; v++) {
      float p[3] = {0.0f, 0.0f, 0.0f};
      memcpy(p, base + (size_t)v * stride_bytes, components * sizeof(float));
      unsigned cell = 0;
      for (unsigned k = 0; k < 3; k++)
         cell = 4 * cell + MIN2(3u, (unsigned)(((double)p[k] - all.lo[k]) * scale[k]));
      for (unsigned k = 0; k < 3; k++) {
         boxes[cell].lo[k] = MIN2(boxes[cell].lo[k], p[k]);
         boxes[cell].hi[k] = MAX2(boxes[cell].hi[k], p[k]);
      }
   }
   return true;
}

static void
native_pack_position_soa(const struct native_position_box boxes[64],
                         struct native_position_soa *soa)
{
   unsigned n = 0;
   for (unsigned i = 0; i < 64; i++) {
      if (boxes[i].lo[0] > boxes[i].hi[0])
         continue;
      for (unsigned k = 0; k < 3; k++) {
         soa->lo[k][n] = boxes[i].lo[k];
         soa->hi[k][n] = boxes[i].hi[k];
      }
      n++;
   }
   soa->count = n;
   if (n) {
      unsigned padded = align(n, 4);
      for (unsigned i = n; i < padded && i < 64; i++) {
         for (unsigned k = 0; k < 3; k++) {
            soa->lo[k][i] = soa->lo[k][0];
            soa->hi[k][i] = soa->hi[k][0];
         }
      }
   }
}

static bool
native_position_boxes(struct native_vertex_cache *cache, unsigned word)
{
   if (cache->bounds_ready && cache->bounds_word == word)
      return true;
   unsigned stride = cache->output[0].stride / sizeof(float);
   if (word + 3 > stride || !cache->bo.map || !cache->unique ||
       (uint64_t)cache->unique * cache->output[0].stride > cache->index_offset)
      return false;
   const uint8_t *base = (const uint8_t *)cache->bo.map + (size_t)word * sizeof(float);
   if (!native_build_position_boxes(base, cache->output[0].stride, cache->unique, 3,
                                    &cache->bounds_all, cache->bounds))
      return false;
   native_pack_position_soa(cache->bounds, &cache->bounds_soa);
   cache->bounds_ready = true;
   cache->bounds_word = word;
   return true;
}

#if (defined(__aarch64__) || defined(__arm64ec__)) && defined(__ARM_NEON)
static bool
native_eval_soa_boxes_neon(const struct native_position_soa *src_soa,
                           const double m[3][4], unsigned components,
                           const struct pvr_native_viewport *vp,
                           unsigned width, unsigned height,
                           double low[2], double high[2])
{
   const unsigned padded = align(src_soa->count, 4);
   if (unlikely(!padded)) {
      low[0] = (double)width;
      high[0] = 0.0;
      low[1] = (double)height;
      high[1] = 0.0;
      return true;
   }
   float fm[3][4];
   const float *lo_ptr[3][3], *hi_ptr[3][3];
   for (unsigned r = 0; r < 3; r++) {
      fm[r][0] = (float)m[r][0];
      fm[r][1] = (float)m[r][1];
      fm[r][2] = components == 3 ? (float)m[r][2] : 0.0f;
      fm[r][3] = (float)m[r][3];
      for (unsigned c = 0; c < 3; c++) {
         bool nonneg = fm[r][c] >= 0.0f;
         lo_ptr[r][c] = nonneg ? src_soa->lo[c] : src_soa->hi[c];
         hi_ptr[r][c] = nonneg ? src_soa->hi[c] : src_soa->lo[c];
      }
   }
   const float afm[3][4] = {
      {fabsf(fm[0][0]), fabsf(fm[0][1]), fabsf(fm[0][2]), fabsf(fm[0][3])},
      {fabsf(fm[1][0]), fabsf(fm[1][1]), fabsf(fm[1][2]), fabsf(fm[1][3])},
      {fabsf(fm[2][0]), fabsf(fm[2][1]), fabsf(fm[2][2]), fabsf(fm[2][3])},
   };
   const float32x4_t veps = vdupq_n_f32(64.0f * FLT_EPSILON);
   const float32x4_t vfmin = vdupq_n_f32(16.0f * FLT_MIN);
   const float32x4_t vzero = vdupq_n_f32(0.0f);
   const float32x4_t vone_up = vdupq_n_f32(1.0f + 4.0f * FLT_EPSILON);
   const float32x4_t vone_dn = vdupq_n_f32(1.0f - 4.0f * FLT_EPSILON);
   float32x4_t all_min_w = vdupq_n_f32(FLT_MAX);
   float32x4_t all_max_w = vdupq_n_f32(-FLT_MAX);
   float32x4_t ndc_lo0 = vdupq_n_f32(FLT_MAX), ndc_hi0 = vdupq_n_f32(-FLT_MAX);
   float32x4_t ndc_lo1 = vdupq_n_f32(FLT_MAX), ndc_hi1 = vdupq_n_f32(-FLT_MAX);
   for (unsigned i = 0; i < padded; i += 4) {
      const float32x4_t m0 = vmaxq_f32(vabsq_f32(vld1q_f32(src_soa->lo[0] + i)),
                                       vabsq_f32(vld1q_f32(src_soa->hi[0] + i)));
      const float32x4_t m1 = vmaxq_f32(vabsq_f32(vld1q_f32(src_soa->lo[1] + i)),
                                       vabsq_f32(vld1q_f32(src_soa->hi[1] + i)));
      const float32x4_t m2 = vmaxq_f32(vabsq_f32(vld1q_f32(src_soa->lo[2] + i)),
                                       vabsq_f32(vld1q_f32(src_soa->hi[2] + i)));
      float32x4_t clo[3], chi[3];
      for (unsigned r = 0; r < 3; r++) {
         float32x4_t lo = vdupq_n_f32(fm[r][3]);
         float32x4_t hi = lo;
         lo = vfmaq_n_f32(lo, vld1q_f32(lo_ptr[r][0] + i), fm[r][0]);
         hi = vfmaq_n_f32(hi, vld1q_f32(hi_ptr[r][0] + i), fm[r][0]);
         lo = vfmaq_n_f32(lo, vld1q_f32(lo_ptr[r][1] + i), fm[r][1]);
         hi = vfmaq_n_f32(hi, vld1q_f32(hi_ptr[r][1] + i), fm[r][1]);
         lo = vfmaq_n_f32(lo, vld1q_f32(lo_ptr[r][2] + i), fm[r][2]);
         hi = vfmaq_n_f32(hi, vld1q_f32(hi_ptr[r][2] + i), fm[r][2]);
         float32x4_t mag = vdupq_n_f32(afm[r][3]);
         mag = vfmaq_n_f32(mag, m0, afm[r][0]);
         mag = vfmaq_n_f32(mag, m1, afm[r][1]);
         mag = vfmaq_n_f32(mag, m2, afm[r][2]);
         float32x4_t err = vfmaq_f32(vfmin, mag, veps);
         clo[r] = vsubq_f32(lo, err);
         chi[r] = vaddq_f32(hi, err);
      }
      all_min_w = vminq_f32(all_min_w, clo[2]);
      all_max_w = vmaxq_f32(all_max_w, chi[2]);
      const float32x4_t inv_lo = vdivq_f32(vone_up, clo[2]);
      const float32x4_t inv_hi = vdivq_f32(vone_dn, chi[2]);
      ndc_lo0 = vminq_f32(ndc_lo0, vmulq_f32(clo[0], vbslq_f32(vcltq_f32(clo[0], vzero), inv_lo, inv_hi)));
      ndc_hi0 = vmaxq_f32(ndc_hi0, vmulq_f32(chi[0], vbslq_f32(vcgtq_f32(chi[0], vzero), inv_lo, inv_hi)));
      ndc_lo1 = vminq_f32(ndc_lo1, vmulq_f32(clo[1], vbslq_f32(vcltq_f32(clo[1], vzero), inv_lo, inv_hi)));
      ndc_hi1 = vmaxq_f32(ndc_hi1, vmulq_f32(chi[1], vbslq_f32(vcgtq_f32(chi[1], vzero), inv_lo, inv_hi)));
   }
   if (!(vminvq_f32(all_min_w) >= 1e-3f) || !(vmaxvq_f32(all_max_w) < 1e20f))
      return false;
   const double x0 = (double)vp->translate[0] + (double)vminvq_f32(ndc_lo0) * (double)vp->scale[0];
   const double x1 = (double)vp->translate[0] + (double)vmaxvq_f32(ndc_hi0) * (double)vp->scale[0];
   const double y0 = (double)vp->translate[1] + (double)vminvq_f32(ndc_lo1) * (double)vp->scale[1];
   const double y1 = (double)vp->translate[1] + (double)vmaxvq_f32(ndc_hi1) * (double)vp->scale[1];
   low[0] = MIN2((double)width + 2.0, MIN2(x0, x1)) - 2.0;
   high[0] = MAX2(-2.0, MAX2(x0, x1)) + 2.0;
   low[1] = MIN2((double)height + 2.0, MIN2(y0, y1)) - 2.0;
   high[1] = MAX2(-2.0, MAX2(y0, y1)) + 2.0;
   return isfinite(low[0]) && isfinite(high[0]) && isfinite(low[1]) && isfinite(high[1]);
}

static bool
native_eval_points_neon(const float *px_arr, const float *py_arr, const float *pz_arr,
                        unsigned count,
                        const double m[3][4], unsigned components,
                        const struct pvr_native_viewport *vp,
                        unsigned width, unsigned height,
                        double low[2], double high[2])
{
   float fm[3][4];
   for (unsigned r = 0; r < 3; r++) {
      fm[r][0] = (float)m[r][0];
      fm[r][1] = (float)m[r][1];
      fm[r][2] = components == 3 ? (float)m[r][2] : 0.0f;
      fm[r][3] = (float)m[r][3];
   }
   const float32x4_t veps = vdupq_n_f32(64.0f * FLT_EPSILON);
   const float32x4_t vfmin = vdupq_n_f32(16.0f * FLT_MIN);
   const float32x4_t vzero = vdupq_n_f32(0.0f);
   const float32x4_t vtrans0 = vdupq_n_f32((float)vp->translate[0]);
   const float32x4_t vtrans1 = vdupq_n_f32((float)vp->translate[1]);
   const float vscale0 = (float)vp->scale[0], vscale1 = (float)vp->scale[1];
   float32x4_t vlow0 = vdupq_n_f32((float)width + 2.0f);
   float32x4_t vlow1 = vdupq_n_f32((float)height + 2.0f);
   float32x4_t vhigh0 = vdupq_n_f32(-2.0f);
   float32x4_t vhigh1 = vdupq_n_f32(-2.0f);
   const unsigned padded = align(count, 4);
   for (unsigned i = 0; i < padded; i += 4) {
      float32x4_t px = vld1q_f32(px_arr + i);
      float32x4_t py = vld1q_f32(py_arr + i);
      float32x4_t pz = vld1q_f32(pz_arr + i);
      float32x4_t clo[3], chi[3];
      for (unsigned r = 0; r < 3; r++) {
         float32x4_t c3 = vdupq_n_f32(fm[r][3]);
         float32x4_t t0 = vmulq_n_f32(px, fm[r][0]);
         float32x4_t t1 = vmulq_n_f32(py, fm[r][1]);
         float32x4_t t2 = vmulq_n_f32(pz, fm[r][2]);
         float32x4_t val = vaddq_f32(vaddq_f32(c3, t0), vaddq_f32(t1, t2));
         float32x4_t mag = vaddq_f32(vaddq_f32(vabsq_f32(c3), vabsq_f32(t0)),
                                     vaddq_f32(vabsq_f32(t1), vabsq_f32(t2)));
         float32x4_t err = vfmaq_f32(vfmin, mag, veps);
         clo[r] = vsubq_f32(val, err);
         chi[r] = vaddq_f32(val, err);
      }
      if (!(vminvq_f32(clo[2]) >= 1e-3f) || !(vmaxvq_f32(chi[2]) < 1e20f))
         return false;
      float32x4_t da0 = vbslq_f32(vcltq_f32(clo[0], vzero), clo[2], chi[2]);
      float32x4_t db0 = vbslq_f32(vcgtq_f32(chi[0], vzero), clo[2], chi[2]);
      float32x4_t pa0 = vfmaq_n_f32(vtrans0, vdivq_f32(clo[0], da0), vscale0);
      float32x4_t pb0 = vfmaq_n_f32(vtrans0, vdivq_f32(chi[0], db0), vscale0);
      vlow0 = vminq_f32(vlow0, vminq_f32(pa0, pb0));
      vhigh0 = vmaxq_f32(vhigh0, vmaxq_f32(pa0, pb0));

      float32x4_t da1 = vbslq_f32(vcltq_f32(clo[1], vzero), clo[2], chi[2]);
      float32x4_t db1 = vbslq_f32(vcgtq_f32(chi[1], vzero), clo[2], chi[2]);
      float32x4_t pa1 = vfmaq_n_f32(vtrans1, vdivq_f32(clo[1], da1), vscale1);
      float32x4_t pb1 = vfmaq_n_f32(vtrans1, vdivq_f32(chi[1], db1), vscale1);
      vlow1 = vminq_f32(vlow1, vminq_f32(pa1, pb1));
      vhigh1 = vmaxq_f32(vhigh1, vmaxq_f32(pa1, pb1));
   }
   low[0] = (double)vminvq_f32(vlow0) - 2.0;
   high[0] = (double)vmaxvq_f32(vhigh0) + 2.0;
   low[1] = (double)vminvq_f32(vlow1) - 2.0;
   high[1] = (double)vmaxvq_f32(vhigh1) + 2.0;
   return isfinite(low[0]) && isfinite(high[0]) && isfinite(low[1]) && isfinite(high[1]);
}
#endif

static bool
native_mesh_pixel_bounds(struct native_vertex_cache *cache, struct native_context *ctx,
                         const struct pvr_native_viewport *vp, uint64_t indices, unsigned count,
                         unsigned width, unsigned height, struct pipe_scissor_state *result)
{
   if (!ctx->vs || !ctx->elements || !ctx->has_viewport || ctx->invalid_viewport ||
       ctx->vertex_uniforms.dwords == 0 || !ctx->vs->info.first_ubo_is_default_ubo ||
       !cache->packed || cache->output_count != 1 || cache->vertices != count ||
       !cache->index_size ||
       (indices != cache->bo.address + cache->index_offset &&
        (!cache->spatial_index_offset || indices != cache->bo.address + cache->spatial_index_offset)) ||
       !(fabs(vp->scale[0]) <= 8192 && fabs(vp->scale[1]) <= 8192 &&
         fabs(vp->translate[0]) <= 8192 && fabs(vp->translate[1]) <= 8192))
      return false;
   const struct native_clip_transform *transform = native_get_linear_clip_transform(ctx);
   const struct native_derived_clip_transform *dt =
      transform ? NULL : native_get_derived_clip_transform(ctx);
   if (dt)
      transform = &dt->transform;
   if (!transform)
      return false;

   /* Only x, y and w enter the screen bound. Additional clipping can only
    * shrink coverage. The fallback handles positions crossing the eye plane. */
   double m[3][4];
   const uint32_t *words = native_uniform_data(&ctx->vertex_uniforms);
   for (unsigned r = 0; r < 3; r++) {
      unsigned k = r == 2 ? 3 : r;
      if (transform->present[k] != 15)
         return false;
      for (unsigned j = 0; j < 4; j++) {
         if (transform->words[k][j] >= ctx->vertex_uniforms.dwords)
            return false;
         m[r][j] = uif(words[transform->words[k][j]]);
         if (!(fabs(m[r][j]) < 1e12))
            return false;
      }
   }
   unsigned loc = transform->input->data.location;
   if (loc < VERT_ATTRIB_GENERIC0 || loc >= VERT_ATTRIB_GENERIC0 + ctx->elements->count ||
       ctx->elements->formats[loc] != PIPE_FORMAT_R32G32B32_FLOAT)
      return false;
   unsigned word = 0;
   for (unsigned i = VERT_ATTRIB_GENERIC0; i < loc; i++)
      word += ctx->elements->attrs[i - VERT_ATTRIB_GENERIC0].dwords;
   const struct native_position_box *src_boxes = NULL;
   const struct native_position_soa *src_soa = NULL;
   if (dt) {
      if (!native_derived_position_boxes(cache, dt, word, words, ctx->vertex_uniforms.dwords))
         return false;
      src_boxes = cache->derived_bounds;
      src_soa = &cache->derived_bounds_soa;
   } else {
      if (!native_position_boxes(cache, word))
         return false;
      src_boxes = cache->bounds;
      src_soa = &cache->bounds_soa;
   }

   double low[2] = {width, height}, high[2] = {0, 0};
#if (defined(__aarch64__) || defined(__arm64ec__)) && defined(__ARM_NEON)
   if (src_soa->count &&
       !native_eval_soa_boxes_neon(src_soa, m, 3, vp, width, height, low, high))
      return false;
   (void)src_boxes;
#else
   (void)src_soa;
   for (unsigned i = 0; i < ARRAY_SIZE(cache->bounds); i++) {
      const struct native_position_box *box = &src_boxes[i];
      if (box->lo[0] > box->hi[0])
         continue;
      double lo[3], hi[3];
      for (unsigned r = 0; r < 3; r++) {
         lo[r] = hi[r] = m[r][3];
         double magnitude = fabs(m[r][3]);
         for (unsigned j = 0; j < 3; j++) {
            double a=m[r][j]*box->lo[j], b=m[r][j]*box->hi[j];
            lo[r] += MIN2(a,b);
            hi[r] += MAX2(a,b);
            magnitude += MAX2(fabs(a),fabs(b));
         }
         double error = 32 * FLT_EPSILON * magnitude + 16 * FLT_MIN;
         lo[r] -= error;
         hi[r] += error;
      }
      if (lo[2] < 1e-3)
         return false;
      for (unsigned k = 0; k < 2; k++) {
         double a=lo[k]/(lo[k]<0 ? lo[2] : hi[2]);
         double b=hi[k]/(hi[k]>0 ? lo[2] : hi[2]);
         a = a*vp->scale[k]+vp->translate[k];
         b = b*vp->scale[k]+vp->translate[k];
         low[k] = MIN2(low[k],MIN2(a,b)-2);
         high[k] = MAX2(high[k],MAX2(a,b)+2);
      }
   }
#endif
   struct pipe_scissor_state box = {
      .minx=CLAMP(floor(low[0]),0,width), .miny=CLAMP(floor(low[1]),0,height),
      .maxx=CLAMP(ceil(high[0]),0,width), .maxy=CLAMP(ceil(high[1]),0,height),
   };
   if (box.minx >= box.maxx || box.miny >= box.maxy)
      return false;
   *result = box;
   return true;
}

/* Bound a short nonindexed draw from its own vertices. Every position must
 * have positive W, so the projected vertices enclose the triangles. Clipping
 * and the scissor can only reduce the covered area. The application must not
 * change vertices that a recorded draw uses, so their mapping is current
 * unless the GPU can write the buffer. */
static bool
native_small_draw_bounds(struct native_context *ctx, const struct pipe_draw_start_count_bias *draw,
                         enum pvr_native_topology topology, const struct pipe_draw_info *info,
                         const struct native_indexed_draw *indexed, const struct pvr_native_viewport *vp,
                         const unsigned min[2], const unsigned max[2], struct pipe_scissor_state *result)
{
   const struct pipe_rasterizer_state *rast = ctx->rasterizer;
   if (indexed || !info || info->instance_count != 1 || !draw->count || draw->count > 63 ||
       !pvr_native_is_triangle(topology) || ctx->gs || ctx->tcs || ctx->tes ||
       !ctx->vs || !ctx->elements || !ctx->has_viewport || ctx->invalid_viewport || !rast ||
       rast->rasterizer_discard || rast->fill_front != PIPE_POLYGON_MODE_FILL ||
       rast->fill_back != PIPE_POLYGON_MODE_FILL || rast->poly_smooth ||
       rast->conservative_raster_mode != PIPE_CONSERVATIVE_RASTER_OFF ||
       ctx->vs->info.vs.window_space_position || ctx->vs->info.writes_memory ||
       (ctx->vs->info.outputs_written & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)) ||
       !ctx->vertex_uniforms.dwords || !ctx->vs->info.first_ubo_is_default_ubo ||
       !(fabs(vp->scale[0]) <= 8192 && fabs(vp->scale[1]) <= 8192 &&
         fabs(vp->translate[0]) <= 8192 && fabs(vp->translate[1]) <= 8192))
      return false;
   const struct native_clip_transform *transform = native_get_linear_clip_transform(ctx);
   if (!transform)
      return false;
   double m[3][4] = {{0}};
   const uint32_t *words = native_uniform_data(&ctx->vertex_uniforms);
   for (unsigned r = 0; r < 3; r++) {
      unsigned k = r == 2 ? 3 : r;
      u_foreach_bit(j, transform->present[k]) {
         if (transform->words[k][j] >= ctx->vertex_uniforms.dwords)
            return false;
         m[r][j] = uif(words[transform->words[k][j]]);
         if (!(fabs(m[r][j]) < 1e12))
            return false;
      }
   }
   if (transform->input->data.location < VERT_ATTRIB_GENERIC0 ||
       transform->input->data.location >= VERT_ATTRIB_GENERIC0 + ctx->elements->count)
      return false;
   const unsigned elem = transform->input->data.location - VERT_ATTRIB_GENERIC0;
   const enum pipe_format format = ctx->elements->formats[transform->input->data.location];
   if ((format != PIPE_FORMAT_R32G32_FLOAT && format != PIPE_FORMAT_R32G32B32_FLOAT) ||
       ctx->elements->attrs[elem].divisor)
      return false;
   const unsigned components = format == PIPE_FORMAT_R32G32_FLOAT ? 2 : 3;
   const unsigned vb = ctx->elements->attrs[elem].buffer;
   const unsigned stride = ctx->elements->attrs[elem].stride;
   const struct native_resource *vertices = (const struct native_resource *)ctx->vertices[vb];
   const unsigned read_only = PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER | PIPE_BIND_CONSTANT_BUFFER;
   if (!vertices || !vertices->bo.map || !stride || (vertices->base.bind & ~read_only) ||
       p_atomic_read(&vertices->gpu_write_binding))
      return false;
#ifdef HAVE_POWERVR
   if (vertices->shared || vertices->scanout)
      return false;
#endif
   uint64_t offset = (uint64_t)ctx->vertex_offset[vb] + ctx->elements->attrs[elem].offset +
                     (uint64_t)draw->start * stride;
   if (offset + (uint64_t)(draw->count - 1) * stride + components * sizeof(float) > vertices->base.width0)
      return false;

   const uint8_t *vptr = native_buffer_cpu_ptr(vertices);
   double low[2] = {INFINITY, INFINITY}, high[2] = {-INFINITY, -INFINITY};
   for (unsigned v = 0; v < draw->count; v++) {
      float xyz[3] = {0.0f, 0.0f, 0.0f};
      memcpy(xyz, vptr + offset + (size_t)v * stride, components * sizeof(float));
      double clip[3], error[3];
      for (unsigned r = 0; r < 3; r++) {
         double magnitude = fabs(m[r][3]);
         clip[r] = m[r][3];
         for (unsigned j = 0; j < 3; j++) {
            if (!(fabsf(xyz[j]) < 1e12f))
               return false;
            clip[r] += m[r][j] * xyz[j];
            magnitude += fabs(m[r][j] * xyz[j]);
         }
         error[r] = 32 * FLT_EPSILON * magnitude + 16 * FLT_MIN;
      }
      double w_low = clip[2] - error[2], w_high = clip[2] + error[2];
      if (!(w_low >= 1e-3))
         return false;
      for (unsigned k = 0; k < 2; k++) {
         double a = clip[k] - error[k], b = clip[k] + error[k];
         a = a / (a < 0 ? w_low : w_high) * vp->scale[k] + vp->translate[k];
         b = b / (b > 0 ? w_low : w_high) * vp->scale[k] + vp->translate[k];
         if (!isfinite(a) || !isfinite(b))
            return false;
         low[k] = MIN2(low[k], MIN2(a, b) - 2);
         high[k] = MAX2(high[k], MAX2(a, b) + 2);
      }
   }
   struct pipe_scissor_state box = {
      .minx = CLAMP(floor(low[0]), min[0], max[0]), .miny = CLAMP(floor(low[1]), min[1], max[1]),
      .maxx = CLAMP(ceil(high[0]), min[0], max[0]), .maxy = CLAMP(ceil(high[1]), min[1], max[1]),
   };
   if (box.minx >= box.maxx || box.miny >= box.maxy)
      return false;
   *result = box;
   return true;
}

/* Generic sound interval-arithmetic vertex clip bounds evaluator.
 * Handles arbitrary pure NIR position DAGs (chained matrix multiplies,
 * bounded procedural displacements, conditionals/selects, and loop phis
 * verified by a runtime Kleene fixed-point check).
 */
enum native_iv_kind {
   NATIVE_IV_CONST,
   NATIVE_IV_UBO,
   NATIVE_IV_INPUT,
   NATIVE_IV_FNEG,
   NATIVE_IV_FABS,
   NATIVE_IV_FSAT,
   NATIVE_IV_FFLOOR,
   NATIVE_IV_FCEIL,
   NATIVE_IV_FTRUNC,
   NATIVE_IV_FFRACT,
   NATIVE_IV_FSIN,
   NATIVE_IV_FCOS,
   NATIVE_IV_FADD,
   NATIVE_IV_FSUB,
   NATIVE_IV_FMUL,
   NATIVE_IV_FFMA,
   NATIVE_IV_FMIN,
   NATIVE_IV_FMAX,
   NATIVE_IV_UNION,
   NATIVE_IV_LOOP_PHI,
};

enum {
   NATIVE_IV_MAX_OPS = 192,
   NATIVE_IV_MAX_CHECKS = 8,
   NATIVE_CLIP_CACHE_SLOTS = 32,
};

struct native_iv_op {
   uint8_t kind;
   uint8_t comp;
   uint16_t ubo_word;
   int16_t a, b, c;
   float f0, f1;
};

struct native_iv_loop_check {
   int16_t phi_op, step_op;
};

struct native_iv_prog {
   const nir_variable *input;
   unsigned num_ops;
   unsigned num_checks;
   int16_t out[3]; /* clip.x, clip.y, clip.w */
   struct native_iv_op ops[NATIVE_IV_MAX_OPS];
   struct native_iv_loop_check checks[NATIVE_IV_MAX_CHECKS];
};

struct native_clip_cache_entry {
   const nir_shader *vs;
   bool iv_checked, valid;
   struct native_iv_prog prog;
   bool linear_checked, linear_valid;
   struct native_clip_transform linear;
   bool derived_checked, derived_valid;
   struct native_derived_clip_transform derived;
   bool filter_attrs_checked, filter_attrs_ok, filter_z_zero;
   unsigned filter_varying_loc, filter_pos_attr, filter_uv_attr;
   bool pos_info_checked;
   struct native_vs_pos_info pos_info;
   bool uv_out_checked;
   unsigned uv_out_loc;
   const nir_intrinsic_instr *uv_out_store;
};

struct native_iv_builder {
   struct native_iv_prog *prog;
   const nir_def *seen_def[NATIVE_IV_MAX_OPS];
   uint8_t seen_comp[NATIVE_IV_MAX_OPS];
   int16_t seen_op[NATIVE_IV_MAX_OPS];
   unsigned num_seen;
   const nir_def *visiting[32];
   unsigned num_visiting;
};

static bool
native_iv_scalar_eq(nir_scalar a, nir_scalar b)
{
   return a.def == b.def && a.comp == b.comp;
}

static bool
native_iv_match_fract(nir_scalar s, nir_scalar *arg)
{
   s = nir_scalar_chase_movs(s);
   if (nir_def_instr(s.def)->type != nir_instr_type_alu)
      return false;
   nir_op op = nir_scalar_as_alu(s)->op;
   if (op == nir_op_ffract) {
      *arg = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      return true;
   }
   if (op == nir_op_fsub) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (nir_def_instr(b.def)->type == nir_instr_type_alu &&
          nir_scalar_as_alu(b)->op == nir_op_ffloor &&
          native_iv_scalar_eq(a, nir_scalar_chase_movs(nir_scalar_chase_alu_src(b, 0)))) {
         *arg = a;
         return true;
      }
   }
   if (op == nir_op_fadd) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      for (int side = 0; side < 2; side++) {
         nir_scalar a = side == 0 ? s0 : s1;
         nir_scalar neg = side == 0 ? s1 : s0;
         if (nir_def_instr(neg.def)->type == nir_instr_type_alu &&
             nir_scalar_as_alu(neg)->op == nir_op_fneg) {
            nir_scalar fl = nir_scalar_chase_movs(nir_scalar_chase_alu_src(neg, 0));
            if (nir_def_instr(fl.def)->type == nir_instr_type_alu &&
                nir_scalar_as_alu(fl)->op == nir_op_ffloor &&
                native_iv_scalar_eq(a, nir_scalar_chase_movs(nir_scalar_chase_alu_src(fl, 0)))) {
               *arg = a;
               return true;
            }
         }
      }
   }
   if (op == nir_op_ffma) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar c = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
      if (nir_def_instr(c.def)->type == nir_instr_type_alu &&
          nir_scalar_as_alu(c)->op == nir_op_fneg) {
         nir_scalar fl = nir_scalar_chase_movs(nir_scalar_chase_alu_src(c, 0));
         if (nir_def_instr(fl.def)->type == nir_instr_type_alu &&
             nir_scalar_as_alu(fl)->op == nir_op_ffloor) {
            nir_scalar m = nir_scalar_chase_movs(nir_scalar_chase_alu_src(fl, 0));
            if (nir_def_instr(m.def)->type == nir_instr_type_alu &&
                nir_scalar_as_alu(m)->op == nir_op_fmul) {
               nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(m, 0));
               nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(m, 1));
               if ((native_iv_scalar_eq(a, m0) && native_iv_scalar_eq(b, m1)) ||
                   (native_iv_scalar_eq(a, m1) && native_iv_scalar_eq(b, m0))) {
                  *arg = m;
                  return true;
               }
            }
         }
      }
   }
   return false;
}

static bool
native_iv_bounded_range(nir_scalar s, float *lo, float *hi, unsigned depth)
{
   if (depth > 4)
      return false;
   s = nir_scalar_chase_movs(s);
   if (nir_def_instr(s.def)->type == nir_instr_type_load_const) {
      float c = nir_scalar_as_float(s);
      if (!isfinite(c) || !(fabsf(c) < 1e6f))
         return false;
      *lo = *hi = c;
      return true;
   }
   nir_scalar arg;
   if (native_iv_match_fract(s, &arg)) {
      *lo = 0.0f;
      *hi = 1.0f;
      return true;
   }
   if (nir_def_instr(s.def)->type == nir_instr_type_alu) {
      nir_op op = nir_scalar_as_alu(s)->op;
      if (op == nir_op_fsat) {
         *lo = 0.0f;
         *hi = 1.0f;
         return true;
      }
      if (op == nir_op_fsin || op == nir_op_fcos) {
         *lo = -1.0f;
         *hi = 1.0f;
         return true;
      }
      if (op == nir_op_bcsel) {
         float l0, h0, l1, h1;
         if (native_iv_bounded_range(nir_scalar_chase_alu_src(s, 1), &l0, &h0, depth + 1) &&
             native_iv_bounded_range(nir_scalar_chase_alu_src(s, 2), &l1, &h1, depth + 1)) {
            *lo = MIN2(l0, l1);
            *hi = MAX2(h0, h1);
            return true;
         }
      }
      if (op == nir_op_fmin || op == nir_op_fmax) {
         nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
         float l0, h0, l1, h1;
         if (native_iv_bounded_range(s0, &l0, &h0, depth + 1) &&
             native_iv_bounded_range(s1, &l1, &h1, depth + 1)) {
            *lo = op == nir_op_fmin ? MIN2(l0, l1) : MAX2(l0, l1);
            *hi = op == nir_op_fmin ? MIN2(h0, h1) : MAX2(h0, h1);
            return true;
         }
         /* Match clamp(x, c_lo, c_hi) = fmin(fmax(x, c_lo), c_hi) or vice versa. */
         nir_scalar c = s0, inner = s1;
         if (nir_def_instr(c.def)->type != nir_instr_type_load_const) {
            c = s1;
            inner = s0;
         }
         if (nir_def_instr(c.def)->type == nir_instr_type_load_const &&
             nir_def_instr(inner.def)->type == nir_instr_type_alu &&
             nir_scalar_as_alu(inner)->op == (op == nir_op_fmin ? nir_op_fmax : nir_op_fmin)) {
            float c0 = nir_scalar_as_float(c);
            nir_scalar i0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 0));
            nir_scalar i1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1));
            nir_scalar ic = nir_def_instr(i0.def)->type == nir_instr_type_load_const ? i0 : i1;
            if (nir_def_instr(ic.def)->type == nir_instr_type_load_const) {
               float c1 = nir_scalar_as_float(ic);
               if (isfinite(c0) && isfinite(c1) && fabsf(c0) < 1e6f && fabsf(c1) < 1e6f) {
                  *lo = MIN2(c0, c1);
                  *hi = MAX2(c0, c1);
                  return true;
               }
            }
         }
      }
   }
   return false;
}

static bool
native_iv_depends_on(nir_scalar s, const nir_def *target, unsigned depth)
{
   if (depth > 20)
      return true;
   s = nir_scalar_chase_movs(s);
   if (s.def == target)
      return true;
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      unsigned n = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < n; i++) {
         if (alu->op == nir_op_bcsel && i == 0)
            continue;
         if (native_iv_depends_on(nir_scalar_chase_alu_src(s, i), target, depth + 1))
            return true;
      }
      return false;
   }
   if (instr->type == nir_instr_type_phi) {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src (src, phi) {
         if (native_iv_depends_on(nir_scalar_resolved(src->src.ssa, s.comp), target, depth + 1))
            return true;
      }
      return false;
   }
   return false;
}

static int16_t
native_iv_emit(struct native_iv_builder *b, struct native_iv_op op)
{
   if (b->prog->num_ops >= NATIVE_IV_MAX_OPS)
      return -1;
   int16_t idx = (int16_t)b->prog->num_ops++;
   b->prog->ops[idx] = op;
   return idx;
}

static int16_t
native_iv_extract(struct native_iv_builder *b, nir_scalar s, unsigned depth)
{
   if (depth > 32)
      return -1;
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return -1;

   for (unsigned i = 0; i < b->num_seen; i++) {
      if (b->seen_def[i] == s.def && b->seen_comp[i] == s.comp)
         return b->seen_op[i];
   }

   for (unsigned i = 0; i < b->num_visiting; i++) {
      if (b->visiting[i] == s.def)
         return -1;
   }

   int16_t res = -1;
   nir_instr *instr = nir_def_instr(s.def);

   if (instr->type == nir_instr_type_load_const) {
      float c = nir_scalar_as_float(s);
      if (!isfinite(c) || !(fabsf(c) < 1e12f))
         return -1;
      res = native_iv_emit(b, (struct native_iv_op){.kind = NATIVE_IV_CONST, .f0 = c});
   } else if (instr->type == nir_instr_type_intrinsic) {
      unsigned word = 0;
      if (native_clip_uniform(s, &word)) {
         res = native_iv_emit(b, (struct native_iv_op){.kind = NATIVE_IV_UBO, .ubo_word = (uint16_t)word});
      } else {
         const nir_variable *var = pvr_native_filter_input(s, s.comp);
         if (!var || (b->prog->input && b->prog->input != var) || s.comp >= 4)
            return -1;
         b->prog->input = var;
         res = native_iv_emit(b, (struct native_iv_op){.kind = NATIVE_IV_INPUT, .comp = (uint8_t)s.comp});
      }
   } else if (instr->type == nir_instr_type_alu) {
      nir_scalar fract_arg;
      if (native_iv_match_fract(s, &fract_arg)) {
         int16_t a = native_iv_extract(b, fract_arg, depth + 1);
         if (a < 0)
            return -1;
         res = native_iv_emit(b, (struct native_iv_op){.kind = NATIVE_IV_FFRACT, .a = a});
      } else {
         nir_op op = nir_scalar_as_alu(s)->op;
         switch (op) {
         case nir_op_fneg:
         case nir_op_fabs:
         case nir_op_fsat:
         case nir_op_ffloor:
         case nir_op_fceil:
         case nir_op_ftrunc:
         case nir_op_fsin:
         case nir_op_fcos: {
            int16_t a = native_iv_extract(b, nir_scalar_chase_alu_src(s, 0), depth + 1);
            if (a < 0)
               return -1;
            uint8_t kind = op == nir_op_fneg ? NATIVE_IV_FNEG :
                           op == nir_op_fabs ? NATIVE_IV_FABS :
                           op == nir_op_fsat ? NATIVE_IV_FSAT :
                           op == nir_op_ffloor ? NATIVE_IV_FFLOOR :
                           op == nir_op_fceil ? NATIVE_IV_FCEIL :
                           op == nir_op_ftrunc ? NATIVE_IV_FTRUNC :
                           op == nir_op_fsin ? NATIVE_IV_FSIN : NATIVE_IV_FCOS;
            res = native_iv_emit(b, (struct native_iv_op){.kind = kind, .a = a});
            break;
         }
         case nir_op_fadd:
         case nir_op_fsub:
         case nir_op_fmul:
         case nir_op_fmin:
         case nir_op_fmax: {
            int16_t a = native_iv_extract(b, nir_scalar_chase_alu_src(s, 0), depth + 1);
            int16_t c = a >= 0 ? native_iv_extract(b, nir_scalar_chase_alu_src(s, 1), depth + 1) : -1;
            if (c < 0)
               return -1;
            uint8_t kind = op == nir_op_fadd ? NATIVE_IV_FADD :
                           op == nir_op_fsub ? NATIVE_IV_FSUB :
                           op == nir_op_fmul ? NATIVE_IV_FMUL :
                           op == nir_op_fmin ? NATIVE_IV_FMIN : NATIVE_IV_FMAX;
            res = native_iv_emit(b, (struct native_iv_op){.kind = kind, .a = a, .b = c});
            break;
         }
         case nir_op_ffma: {
            int16_t a = native_iv_extract(b, nir_scalar_chase_alu_src(s, 0), depth + 1);
            int16_t bb = a >= 0 ? native_iv_extract(b, nir_scalar_chase_alu_src(s, 1), depth + 1) : -1;
            int16_t c = bb >= 0 ? native_iv_extract(b, nir_scalar_chase_alu_src(s, 2), depth + 1) : -1;
            if (c < 0)
               return -1;
            res = native_iv_emit(b, (struct native_iv_op){.kind = NATIVE_IV_FFMA, .a = a, .b = bb, .c = c});
            break;
         }
         case nir_op_bcsel: {
            int16_t t = native_iv_extract(b, nir_scalar_chase_alu_src(s, 1), depth + 1);
            int16_t f = t >= 0 ? native_iv_extract(b, nir_scalar_chase_alu_src(s, 2), depth + 1) : -1;
            if (f < 0)
               return -1;
            res = native_iv_emit(b, (struct native_iv_op){.kind = NATIVE_IV_UNION, .a = t, .b = f});
            break;
         }
         default:
            return -1;
         }
      }
   } else if (instr->type == nir_instr_type_phi) {
      if (b->num_visiting >= ARRAY_SIZE(b->visiting))
         return -1;
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_scalar srcs[8];
      unsigned nsrcs = 0;
      nir_foreach_phi_src (src, phi) {
         if (nsrcs >= ARRAY_SIZE(srcs))
            return -1;
         srcs[nsrcs++] = nir_scalar_resolved(src->src.ssa, s.comp);
      }
      if (!nsrcs)
         return -1;
      if (nsrcs == 1)
         return native_iv_extract(b, srcs[0], depth + 1);

      bool dep[8];
      unsigned dep_count = 0;
      for (unsigned i = 0; i < nsrcs; i++) {
         dep[i] = native_iv_depends_on(srcs[i], s.def, 0);
         dep_count += dep[i];
      }
      if (!dep_count) {
         b->visiting[b->num_visiting++] = s.def;
         int16_t acc = native_iv_extract(b, srcs[0], depth + 1);
         for (unsigned i = 1; acc >= 0 && i < nsrcs; i++) {
            int16_t nxt = native_iv_extract(b, srcs[i], depth + 1);
            if (nxt < 0) {
               acc = -1;
               break;
            }
            acc = native_iv_emit(b, (struct native_iv_op){.kind = NATIVE_IV_UNION, .a = acc, .b = nxt});
         }
         b->num_visiting--;
         res = acc;
      } else if (nsrcs == 2 && dep_count == 1 && b->prog->num_checks < NATIVE_IV_MAX_CHECKS) {
         unsigned init_i = dep[0] ? 1 : 0;
         unsigned back_i = dep[0] ? 0 : 1;
         float blo = 0.0f, bhi = 0.0f;
         if (!native_iv_bounded_range(srcs[back_i], &blo, &bhi, 0))
            return -1;
         int16_t init_op = native_iv_extract(b, srcs[init_i], depth + 1);
         if (init_op < 0)
            return -1;
         int16_t phi_op = native_iv_emit(b, (struct native_iv_op){
            .kind = NATIVE_IV_LOOP_PHI, .a = init_op, .f0 = blo, .f1 = bhi,
         });
         if (phi_op < 0 || b->num_seen >= NATIVE_IV_MAX_OPS)
            return -1;
         b->seen_def[b->num_seen] = s.def;
         b->seen_comp[b->num_seen] = s.comp;
         b->seen_op[b->num_seen] = phi_op;
         b->num_seen++;
         int16_t step_op = native_iv_extract(b, srcs[back_i], depth + 1);
         if (step_op < 0)
            return -1;
         b->prog->checks[b->prog->num_checks++] = (struct native_iv_loop_check){
            .phi_op = phi_op, .step_op = step_op,
         };
         return phi_op;
      } else {
         return -1;
      }
   } else {
      return -1;
   }

   if (res >= 0 && b->num_seen < NATIVE_IV_MAX_OPS) {
      b->seen_def[b->num_seen] = s.def;
      b->seen_comp[b->num_seen] = s.comp;
      b->seen_op[b->num_seen] = res;
      b->num_seen++;
   }
   return res;
}

/* Find the unique top-level full-vector store to VARYING_SLOT_POS, allowing
 * arbitrary control flow (if/loop) earlier in the shader. */
static const nir_intrinsic_instr *
native_find_unique_pos_output(const nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return NULL;
   const nir_intrinsic_instr *store = NULL;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *cand = nir_instr_as_intrinsic(instr);
         if (cand->intrinsic != nir_intrinsic_store_deref)
            continue;
         const nir_variable *var = pvr_native_filter_variable(cand->src[0], nir_var_shader_out);
         if (!var)
            return NULL;
         if (var->data.location != VARYING_SLOT_POS)
            continue;
         if (store || block->cf_node.parent != &impl->cf_node ||
             var->data.location_frac || var->data.compact ||
             cand->src[1].ssa->num_components != 4 ||
             nir_intrinsic_write_mask(cand) != BITFIELD_MASK(4))
            return NULL;
         store = cand;
      }
   }
   return store;
}

static struct native_clip_cache_entry *
native_find_clip_cache_entry(struct native_context *ctx)
{
   if (!ctx->vs)
      return NULL;
   if (!ctx->clip_cache) {
      ctx->clip_cache = calloc(NATIVE_CLIP_CACHE_SLOTS, sizeof(*ctx->clip_cache));
      if (!ctx->clip_cache)
         return NULL;
   }
   for (unsigned i = 0; i < NATIVE_CLIP_CACHE_SLOTS; i++) {
      if (ctx->clip_cache[i].vs == ctx->vs)
         return &ctx->clip_cache[i];
   }
   struct native_clip_cache_entry *entry =
      &ctx->clip_cache[ctx->clip_cache_next++ % NATIVE_CLIP_CACHE_SLOTS];
   memset(entry, 0, sizeof(*entry));
   entry->vs = ctx->vs;
   return entry;
}

static bool
native_get_vs_filter_attrs(struct native_context *ctx, unsigned varying_loc,
                           unsigned *pos_attr, unsigned *uv_attr, bool *z_zero)
{
   struct native_clip_cache_entry *entry = native_find_clip_cache_entry(ctx);
   if (!entry)
      return false;
   if (!entry->filter_attrs_checked || entry->filter_varying_loc != varying_loc) {
      entry->filter_attrs_checked = true;
      entry->filter_varying_loc = varying_loc;
      entry->filter_attrs_ok = false;
      entry->filter_z_zero = false;
      unsigned p_attr = 0, u_attr = 0;
      if (pvr_native_filter_vertex_attributes(ctx->vs, varying_loc, &p_attr, &u_attr)) {
         entry->filter_attrs_ok = true;
         entry->filter_pos_attr = p_attr;
         entry->filter_uv_attr = u_attr;
         const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
         if (pos && pos->src[1].ssa->num_components >= 3) {
            nir_scalar z = nir_scalar_resolved(pos->src[1].ssa, 2);
            entry->filter_z_zero = nir_scalar_is_const(z) && nir_scalar_as_float(z) == 0.0f;
         }
      }
   }
   if (!entry->filter_attrs_ok)
      return false;
   if (pos_attr)
      *pos_attr = entry->filter_pos_attr;
   if (uv_attr)
      *uv_attr = entry->filter_uv_attr;
   if (z_zero)
      *z_zero = entry->filter_z_zero;
   return true;
}

static const struct native_vs_pos_info *
native_get_vs_pos_info(struct native_context *ctx)
{
   struct native_clip_cache_entry *entry = native_find_clip_cache_entry(ctx);
   if (!entry)
      return NULL;
   if (!entry->pos_info_checked) {
      entry->pos_info_checked = true;
      const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
      if (pos && pos->src[1].ssa->num_components == 4) {
         entry->pos_info.pos_store = pos;
         entry->pos_info.pos_vec4 = true;
         nir_scalar z = nir_scalar_resolved(pos->src[1].ssa, 2);
         nir_scalar w = nir_scalar_resolved(pos->src[1].ssa, 3);
         if (nir_scalar_is_const(w) && nir_scalar_as_float(w) == 1.0f)
            entry->pos_info.pos_w_one = true;
         if (nir_scalar_is_const(z)) {
            entry->pos_info.pos_z_const = true;
            entry->pos_info.pos_z_val = nir_scalar_as_float(z);
         }
         const nir_variable *input = pvr_native_filter_forwarded_vec2(pos->src[1].ssa);
         if (input) {
            entry->pos_info.pos_forwarded_vec2_ok = true;
            entry->pos_info.pos_forwarded_vec2_loc = input->data.location;
         }
      }
   }
   return &entry->pos_info;
}

static const nir_intrinsic_instr *
native_get_vs_varying_output(struct native_context *ctx, unsigned loc)
{
   struct native_clip_cache_entry *entry = native_find_clip_cache_entry(ctx);
   if (!entry)
      return pvr_native_filter_output(ctx->vs, loc);
   if (!entry->uv_out_checked || entry->uv_out_loc != loc) {
      entry->uv_out_checked = true;
      entry->uv_out_loc = loc;
      entry->uv_out_store = pvr_native_filter_output(ctx->vs, loc);
   }
   return entry->uv_out_store;
}

static const struct native_clip_transform *
native_get_linear_clip_transform(struct native_context *ctx)
{
   if (!ctx->vs || !ctx->vs->info.first_ubo_is_default_ubo)
      return NULL;
   struct native_clip_cache_entry *entry = native_find_clip_cache_entry(ctx);
   if (!entry)
      return NULL;
   if (entry->linear_checked)
      return entry->linear_valid ? &entry->linear : NULL;
   entry->linear_checked = true;
   const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
   if (!pos || pos->src[1].ssa->num_components != 4)
      return NULL;
   struct native_clip_transform transform = {0};
   for (unsigned r = 0; r < 3; r++) {
      unsigned k = r == 2 ? 3 : r;
      if (!native_clip_expression(&transform, k, nir_scalar_resolved(pos->src[1].ssa, k), 0))
         return NULL;
   }
   if (!transform.input)
      return NULL;
   /* Opportunistically extract clip Z row for spatial reorder and packed culling. */
   struct native_clip_transform with_z = transform;
   if (native_clip_expression(&with_z, 2, nir_scalar_resolved(pos->src[1].ssa, 2), 0))
      transform = with_z;
   entry->linear = transform;
   entry->linear_valid = true;
   return &entry->linear;
}

static uint64_t native_derived_prog_serial = 0;

struct native_derived_match {
   struct native_clip_transform transform;
   nir_scalar terms[3];
   unsigned num_terms;
};

static bool
native_derived_clip_expression(struct native_derived_match *m, unsigned row,
                               nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (depth > 6 || s.def->bit_size != 32)
      return false;
   unsigned word;
   if (native_clip_uniform(s, &word))
      return native_clip_term(&m->transform, row, 3, word);
   if (nir_def_instr(s.def)->type != nir_instr_type_alu)
      return false;
   nir_op op = nir_scalar_as_alu(s)->op;
   if (op != nir_op_fadd && op != nir_op_fmul && op != nir_op_ffma)
      return false;
   nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   if (op == nir_op_fadd)
      return native_derived_clip_expression(m, row, a, depth + 1) &&
             native_derived_clip_expression(m, row, b, depth + 1);
   nir_scalar term;
   if (native_clip_uniform(b, &word)) {
      term = a;
   } else if (native_clip_uniform(a, &word)) {
      term = b;
   } else {
      return false;
   }
   unsigned col = m->num_terms;
   for (unsigned i = 0; i < m->num_terms; i++) {
      if (native_iv_scalar_eq(m->terms[i], term)) {
         col = i;
         break;
      }
   }
   if (col == m->num_terms) {
      if (m->num_terms >= 3)
         return false;
      m->terms[m->num_terms++] = term;
   }
   return native_clip_term(&m->transform, row, col, word) &&
          (op != nir_op_ffma ||
           native_derived_clip_expression(m, row, nir_scalar_chase_alu_src(s, 2), depth + 1));
}

struct native_pos_builder {
   struct native_pos_prog *prog;
   const nir_def *seen_def[NATIVE_POS_MAX_OPS];
   uint8_t seen_comp[NATIVE_POS_MAX_OPS];
   int16_t seen_op[NATIVE_POS_MAX_OPS];
   unsigned num_seen;
   bool in_loop;
};

static int16_t
native_pos_emit(struct native_pos_builder *b, struct native_pos_op op)
{
   if (b->prog->num_ops >= NATIVE_POS_MAX_OPS)
      return -1;
   int16_t idx = (int16_t)b->prog->num_ops++;
   b->prog->ops[idx] = op;
   return idx;
}

static bool
native_pos_record_ubo(struct native_pos_prog *prog, uint16_t word)
{
   for (unsigned i = 0; i < prog->num_ubos; i++)
      if (prog->ubo_words[i] == word)
         return true;
   if (prog->num_ubos >= NATIVE_POS_MAX_UBOS)
      return false;
   prog->ubo_words[prog->num_ubos++] = word;
   return true;
}

static int16_t
native_pos_extract_int_bound(struct native_pos_builder *b, nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return -1;
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_load_const) {
      int32_t v = nir_scalar_as_int(s);
      return native_pos_emit(b, (struct native_pos_op){.kind = NATIVE_POS_CONST_I, .i0 = v});
   }
   if (instr->type == nir_instr_type_intrinsic) {
      unsigned word = 0;
      if (!native_clip_uniform(s, &word) || !native_pos_record_ubo(b->prog, (uint16_t)word))
         return -1;
      return native_pos_emit(b, (struct native_pos_op){.kind = NATIVE_POS_UBO_I, .ubo_word = (uint16_t)word});
   }
   return -1;
}

static int16_t
native_pos_extract(struct native_pos_builder *b, nir_scalar s, unsigned depth);

static int16_t
native_pos_extract_loop_phi(struct native_pos_builder *b, const nir_phi_instr *phi,
                            unsigned comp, unsigned depth)
{
   if (b->in_loop || depth > 24)
      return -1;
   nir_block *header = phi->instr.block;
   if (!header || !header->cf_node.parent ||
       header->cf_node.parent->type != nir_cf_node_loop)
      return -1;
   nir_loop *loop = nir_cf_node_as_loop(header->cf_node.parent);
   if (nir_loop_has_continue_construct(loop) || nir_loop_first_block(loop) != header)
      return -1;
   nir_cf_node *prev_cf = nir_cf_node_prev(&loop->cf_node);
   if (!prev_cf || prev_cf->type != nir_cf_node_block)
      return -1;
   nir_block *preheader = nir_cf_node_as_block(prev_cf);

   /* Require simple structure: header -> if { break } else {} -> single latch block. */
   nir_cf_node *if_cf = nir_cf_node_next(&header->cf_node);
   if (!if_cf || if_cf->type != nir_cf_node_if)
      return -1;
   nir_cf_node *latch_cf = nir_cf_node_next(if_cf);
   if (!latch_cf || latch_cf->type != nir_cf_node_block || nir_cf_node_next(latch_cf) != NULL)
      return -1;
   nir_block *latch = nir_cf_node_as_block(latch_cf);
   if (nir_loop_last_block(loop) != latch)
      return -1;
   nir_foreach_instr (instr, latch) {
      if (instr->type == nir_instr_type_jump)
         return -1;
   }

   nir_if *nif = nir_cf_node_as_if(if_cf);
   nir_block *then_b = nir_if_first_then_block(nif);
   nir_block *else_b = nir_if_first_else_block(nif);
   if (!then_b || !else_b ||
       nir_cf_node_next(&then_b->cf_node) != NULL ||
       nir_cf_node_next(&else_b->cf_node) != NULL)
      return -1;

   bool then_break = nir_block_ends_in_break(then_b) &&
      exec_list_length(&then_b->instr_list) == 1 &&
      exec_list_is_empty(&else_b->instr_list);
   bool else_break = nir_block_ends_in_break(else_b) &&
      exec_list_length(&else_b->instr_list) == 1 &&
      exec_list_is_empty(&then_b->instr_list);
   if (!then_break && !else_break)
      return -1;

   /* Match header exit condition: iv >= limit (or equivalent) where iv is a
    * counted integer phi initialized to a constant and incremented by a small constant. */
   bool break_on_true = then_break;
   nir_scalar cond = nir_scalar_chase_movs(nir_scalar_resolved(nif->condition.ssa, 0));
   while (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_inot) {
      break_on_true = !break_on_true;
      cond = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   }
   if (!nir_scalar_is_alu(cond))
      return -1;
   nir_op cop = nir_scalar_alu_op(cond);
   if (cop != nir_op_ige && cop != nir_op_ilt && cop != nir_op_uge && cop != nir_op_ult)
      return -1;
   nir_scalar c0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar c1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   nir_scalar iv_s, lim_s;
   bool inclusive = false;
   bool is_ge = (cop == nir_op_ige || cop == nir_op_uge);
   bool c0_is_iv = nir_def_instr(c0.def)->type == nir_instr_type_phi &&
                   nir_def_instr(c0.def)->block == header;
   bool c1_is_iv = nir_def_instr(c1.def)->type == nir_instr_type_phi &&
                   nir_def_instr(c1.def)->block == header;
   if (c0_is_iv && !c1_is_iv) {
      iv_s = c0;
      lim_s = c1;
      /* break_on_true && is_ge: break when iv >= lim -> run while iv < lim (exclusive).
       * !break_on_true && !is_ge: continue while iv < lim (exclusive). */
      if (break_on_true == is_ge)
         inclusive = false;
      else
         return -1;
   } else if (c1_is_iv && !c0_is_iv) {
      iv_s = c1;
      lim_s = c0;
      /* break_on_true && !is_ge: break when lim < iv -> run while iv <= lim (inclusive).
       * !break_on_true && is_ge: continue while lim >= iv -> run while iv <= lim (inclusive). */
      if (break_on_true != is_ge)
         inclusive = true;
      else
         return -1;
   } else {
      return -1;
   }

   const nir_phi_instr *iv_phi = nir_instr_as_phi(nir_def_instr(iv_s.def));
   if (iv_phi == phi || iv_s.def->bit_size != 32)
      return -1;
   nir_scalar iv_init = {0}, iv_back = {0};
   unsigned iv_srcs = 0;
   nir_foreach_phi_src (ps, iv_phi) {
      iv_srcs++;
      if (ps->pred == preheader)
         iv_init = nir_scalar_chase_movs(nir_scalar_resolved(ps->src.ssa, iv_s.comp));
      else if (ps->pred == latch)
         iv_back = nir_scalar_chase_movs(nir_scalar_resolved(ps->src.ssa, iv_s.comp));
      else
         return -1;
   }
   if (iv_srcs != 2 || !iv_init.def || !iv_back.def ||
       !nir_scalar_is_const(iv_init) || !nir_scalar_is_alu(iv_back) ||
       nir_scalar_alu_op(iv_back) != nir_op_iadd)
      return -1;
   int32_t init_i = nir_scalar_as_int(iv_init);
   nir_scalar ia = nir_scalar_chase_movs(nir_scalar_chase_alu_src(iv_back, 0));
   nir_scalar ib = nir_scalar_chase_movs(nir_scalar_chase_alu_src(iv_back, 1));
   int32_t step_i = 0;
   if (native_iv_scalar_eq(ia, iv_s) && nir_scalar_is_const(ib))
      step_i = nir_scalar_as_int(ib);
   else if (native_iv_scalar_eq(ib, iv_s) && nir_scalar_is_const(ia))
      step_i = nir_scalar_as_int(ia);
   else
      return -1;
   if (step_i <= 0 || step_i > 16)
      return -1;

   /* Extract accumulator phi preheader init and latch recurrence. */
   nir_scalar acc_init = {0}, acc_back = {0};
   unsigned acc_srcs = 0;
   nir_foreach_phi_src (ps, phi) {
      acc_srcs++;
      if (ps->pred == preheader)
         acc_init = nir_scalar_chase_movs(nir_scalar_resolved(ps->src.ssa, comp));
      else if (ps->pred == latch)
         acc_back = nir_scalar_chase_movs(nir_scalar_resolved(ps->src.ssa, comp));
      else
         return -1;
   }
   if (acc_srcs != 2 || !acc_init.def || !acc_back.def)
      return -1;

   int16_t init_op = native_pos_extract(b, acc_init, depth + 1);
   int16_t lim_op = init_op >= 0 ? native_pos_extract_int_bound(b, lim_s) : -1;
   if (lim_op < 0)
      return -1;
   int16_t loop_op = native_pos_emit(b, (struct native_pos_op){
      .kind = NATIVE_POS_LOOP,
      .a = init_op,
      .b = lim_op,
      .i0 = init_i,
      .loop_step = (int8_t)step_i,
      .loop_inclusive = inclusive ? 1 : 0,
   });
   if (loop_op < 0 || b->num_seen >= NATIVE_POS_MAX_OPS)
      return -1;
   b->seen_def[b->num_seen] = &phi->def;
   b->seen_comp[b->num_seen] = (uint8_t)comp;
   b->seen_op[b->num_seen] = loop_op;
   b->num_seen++;

   unsigned saved_seen = b->num_seen;
   int16_t body_start = (int16_t)b->prog->num_ops;
   b->in_loop = true;
   int16_t body_res = native_pos_extract(b, acc_back, depth + 1);
   b->in_loop = false;
   if (body_res < 0)
      return -1;
   int16_t body_end = (int16_t)(b->prog->num_ops - 1);
   /* Pop loop-body SSA definitions from seen[] so post-loop ops never reuse them. */
   b->num_seen = saved_seen;
   b->prog->ops[loop_op].loop_body_start = body_start;
   b->prog->ops[loop_op].loop_body_end = body_end;
   b->prog->ops[loop_op].loop_body_res = body_res;
   return loop_op;
}

static int16_t
native_pos_extract(struct native_pos_builder *b, nir_scalar s, unsigned depth)
{
   if (depth > 32)
      return -1;
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32 && s.def->bit_size != 1)
      return -1;

   for (unsigned i = 0; i < b->num_seen; i++) {
      if (b->seen_def[i] == s.def && b->seen_comp[i] == s.comp)
         return b->seen_op[i];
   }

   int16_t res = -1;
   nir_instr *instr = nir_def_instr(s.def);

   if (instr->type == nir_instr_type_load_const) {
      if (s.def->bit_size == 1) {
         res = native_pos_emit(b, (struct native_pos_op){
            .kind = NATIVE_POS_CONST_I, .i0 = nir_scalar_as_uint(s) ? 1 : 0,
         });
      } else {
         float c = nir_scalar_as_float(s);
         if (!isfinite(c) || !(fabsf(c) < 1e12f))
            return -1;
         res = native_pos_emit(b, (struct native_pos_op){.kind = NATIVE_POS_CONST_F, .f0 = c});
      }
   } else if (instr->type == nir_instr_type_intrinsic) {
      if (s.def->bit_size != 32)
         return -1;
      unsigned word = 0;
      if (native_clip_uniform(s, &word)) {
         if (!native_pos_record_ubo(b->prog, (uint16_t)word))
            return -1;
         res = native_pos_emit(b, (struct native_pos_op){.kind = NATIVE_POS_UBO_F, .ubo_word = (uint16_t)word});
      } else {
         const nir_variable *var = pvr_native_filter_input(s, s.comp);
         if (!var || (b->prog->input && b->prog->input != var) || s.comp >= 3)
            return -1;
         b->prog->input = var;
         res = native_pos_emit(b, (struct native_pos_op){.kind = NATIVE_POS_INPUT, .comp = (uint8_t)s.comp});
      }
   } else if (instr->type == nir_instr_type_alu) {
      nir_scalar fract_arg;
      if (s.def->bit_size == 32 && native_iv_match_fract(s, &fract_arg)) {
         int16_t a = native_pos_extract(b, fract_arg, depth + 1);
         if (a < 0)
            return -1;
         res = native_pos_emit(b, (struct native_pos_op){.kind = NATIVE_POS_FFRACT, .a = a});
      } else {
         nir_op op = nir_scalar_as_alu(s)->op;
         switch (op) {
         case nir_op_fneg:
         case nir_op_fabs:
         case nir_op_fsat:
         case nir_op_ffloor:
         case nir_op_fceil:
         case nir_op_ftrunc:
         case nir_op_fsqrt:
         case nir_op_frcp:
         case nir_op_frsq:
         case nir_op_fsin:
         case nir_op_fcos: {
            if (s.def->bit_size != 32)
               return -1;
            int16_t a = native_pos_extract(b, nir_scalar_chase_alu_src(s, 0), depth + 1);
            if (a < 0)
               return -1;
            uint8_t kind = op == nir_op_fneg ? NATIVE_POS_FNEG :
                           op == nir_op_fabs ? NATIVE_POS_FABS :
                           op == nir_op_fsat ? NATIVE_POS_FSAT :
                           op == nir_op_ffloor ? NATIVE_POS_FFLOOR :
                           op == nir_op_fceil ? NATIVE_POS_FCEIL :
                           op == nir_op_ftrunc ? NATIVE_POS_FTRUNC :
                           op == nir_op_fsqrt ? NATIVE_POS_FSQRT :
                           op == nir_op_frcp ? NATIVE_POS_FRCP :
                           op == nir_op_frsq ? NATIVE_POS_FRSQ :
                           op == nir_op_fsin ? NATIVE_POS_FSIN : NATIVE_POS_FCOS;
            res = native_pos_emit(b, (struct native_pos_op){.kind = kind, .a = a});
            break;
         }
         case nir_op_inot: {
            if (s.def->bit_size != 1)
               return -1;
            int16_t a = native_pos_extract(b, nir_scalar_chase_alu_src(s, 0), depth + 1);
            if (a < 0)
               return -1;
            res = native_pos_emit(b, (struct native_pos_op){.kind = NATIVE_POS_INOT, .a = a});
            break;
         }
         case nir_op_fadd:
         case nir_op_fsub:
         case nir_op_fmul:
         case nir_op_fmin:
         case nir_op_fmax: {
            if (s.def->bit_size != 32)
               return -1;
            int16_t a = native_pos_extract(b, nir_scalar_chase_alu_src(s, 0), depth + 1);
            int16_t c = a >= 0 ? native_pos_extract(b, nir_scalar_chase_alu_src(s, 1), depth + 1) : -1;
            if (c < 0)
               return -1;
            uint8_t kind = op == nir_op_fadd ? NATIVE_POS_FADD :
                           op == nir_op_fsub ? NATIVE_POS_FSUB :
                           op == nir_op_fmul ? NATIVE_POS_FMUL :
                           op == nir_op_fmin ? NATIVE_POS_FMIN : NATIVE_POS_FMAX;
            res = native_pos_emit(b, (struct native_pos_op){.kind = kind, .a = a, .b = c});
            break;
         }
         case nir_op_feq:
         case nir_op_fneu:
         case nir_op_flt:
         case nir_op_fge: {
            if (s.def->bit_size != 1)
               return -1;
            nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
            nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
            if (s0.def->bit_size != 32 || s1.def->bit_size != 32)
               return -1;
            int16_t a = native_pos_extract(b, s0, depth + 1);
            int16_t c = a >= 0 ? native_pos_extract(b, s1, depth + 1) : -1;
            if (c < 0)
               return -1;
            uint8_t kind = op == nir_op_feq ? NATIVE_POS_FEQ :
                           op == nir_op_fneu ? NATIVE_POS_FNE :
                           op == nir_op_flt ? NATIVE_POS_FLT : NATIVE_POS_FGE;
            res = native_pos_emit(b, (struct native_pos_op){.kind = kind, .a = a, .b = c});
            break;
         }
         case nir_op_ffma: {
            if (s.def->bit_size != 32)
               return -1;
            int16_t a = native_pos_extract(b, nir_scalar_chase_alu_src(s, 0), depth + 1);
            int16_t bb = a >= 0 ? native_pos_extract(b, nir_scalar_chase_alu_src(s, 1), depth + 1) : -1;
            int16_t c = bb >= 0 ? native_pos_extract(b, nir_scalar_chase_alu_src(s, 2), depth + 1) : -1;
            if (c < 0)
               return -1;
            res = native_pos_emit(b, (struct native_pos_op){.kind = NATIVE_POS_FFMA, .a = a, .b = bb, .c = c});
            break;
         }
         case nir_op_bcsel: {
            if (s.def->bit_size != 32)
               return -1;
            nir_scalar cond_s = nir_scalar_chase_alu_src(s, 0);
            if (cond_s.def->bit_size != 1)
               return -1;
            int16_t cond = native_pos_extract(b, cond_s, depth + 1);
            int16_t t = cond >= 0 ? native_pos_extract(b, nir_scalar_chase_alu_src(s, 1), depth + 1) : -1;
            int16_t f = t >= 0 ? native_pos_extract(b, nir_scalar_chase_alu_src(s, 2), depth + 1) : -1;
            if (f < 0)
               return -1;
            res = native_pos_emit(b, (struct native_pos_op){.kind = NATIVE_POS_BCSEL_F, .a = cond, .b = t, .c = f});
            break;
         }
         default:
            return -1;
         }
      }
   } else if (instr->type == nir_instr_type_phi) {
      if (s.def->bit_size != 32)
         return -1;
      return native_pos_extract_loop_phi(b, nir_instr_as_phi(instr), s.comp, depth + 1);
   } else {
      return -1;
   }

   if (res >= 0 && b->num_seen < NATIVE_POS_MAX_OPS) {
      b->seen_def[b->num_seen] = s.def;
      b->seen_comp[b->num_seen] = s.comp;
      b->seen_op[b->num_seen] = res;
      b->num_seen++;
   }
   return res;
}

static bool
native_pos_eval_step(const struct native_pos_op *op, const uint32_t *ubo_words,
                     const float in_pos[3], float *fval, int32_t *ival,
                     uint8_t *raw_in, unsigned idx, bool *uncertain)
{
   uint8_t is_raw = 0;
   switch (op->kind) {
   case NATIVE_POS_CONST_F:
      fval[idx] = op->f0;
      break;
   case NATIVE_POS_CONST_I:
      ival[idx] = op->i0;
      break;
   case NATIVE_POS_UBO_F:
      fval[idx] = uif(ubo_words[op->ubo_word]);
      if (!isfinite(fval[idx]) || !(fabsf(fval[idx]) < 1e12f))
         return false;
      break;
   case NATIVE_POS_UBO_I:
      ival[idx] = (int32_t)ubo_words[op->ubo_word];
      break;
   case NATIVE_POS_INPUT:
      fval[idx] = in_pos[op->comp];
      is_raw = 1;
      break;
   case NATIVE_POS_FNEG:
      fval[idx] = -fval[op->a];
      break;
   case NATIVE_POS_FABS:
      fval[idx] = fabsf(fval[op->a]);
      break;
   case NATIVE_POS_FSAT:
      fval[idx] = CLAMP(fval[op->a], 0.0f, 1.0f);
      break;
   case NATIVE_POS_FFLOOR:
   case NATIVE_POS_FCEIL:
   case NATIVE_POS_FTRUNC:
   case NATIVE_POS_FFRACT: {
      float x = fval[op->a];
      if (!raw_in[op->a] && fabsf(x - roundf(x)) < 1e-3f)
         *uncertain = true;
      if (op->kind == NATIVE_POS_FFLOOR)
         fval[idx] = floorf(x);
      else if (op->kind == NATIVE_POS_FCEIL)
         fval[idx] = ceilf(x);
      else if (op->kind == NATIVE_POS_FTRUNC)
         fval[idx] = truncf(x);
      else
         fval[idx] = x - floorf(x);
      break;
   }
   case NATIVE_POS_FSQRT:
      if (fval[op->a] < 1e-6f)
         *uncertain = true;
      fval[idx] = fval[op->a] > 0.0f ? sqrtf(fval[op->a]) : 0.0f;
      break;
   case NATIVE_POS_FRCP:
      if (fabsf(fval[op->a]) < 1e-5f) {
         *uncertain = true;
         fval[idx] = 0.0f;
      } else {
         fval[idx] = 1.0f / fval[op->a];
      }
      break;
   case NATIVE_POS_FRSQ:
      if (fval[op->a] < 1e-5f) {
         *uncertain = true;
         fval[idx] = 0.0f;
      } else {
         fval[idx] = 1.0f / sqrtf(fval[op->a]);
      }
      break;
   case NATIVE_POS_FSIN:
      fval[idx] = sinf(fval[op->a]);
      break;
   case NATIVE_POS_FCOS:
      fval[idx] = cosf(fval[op->a]);
      break;
   case NATIVE_POS_FADD:
      fval[idx] = fval[op->a] + fval[op->b];
      break;
   case NATIVE_POS_FSUB:
      fval[idx] = fval[op->a] - fval[op->b];
      break;
   case NATIVE_POS_FMUL:
      fval[idx] = fval[op->a] * fval[op->b];
      break;
   case NATIVE_POS_FMIN:
      fval[idx] = fminf(fval[op->a], fval[op->b]);
      break;
   case NATIVE_POS_FMAX:
      fval[idx] = fmaxf(fval[op->a], fval[op->b]);
      break;
   case NATIVE_POS_FFMA:
      fval[idx] = fmaf(fval[op->a], fval[op->b], fval[op->c]);
      break;
   case NATIVE_POS_FEQ:
   case NATIVE_POS_FNE:
   case NATIVE_POS_FLT:
   case NATIVE_POS_FGE: {
      float a = fval[op->a], bb = fval[op->b];
      float scale = fmaxf(1.0f, fmaxf(fabsf(a), fabsf(bb)));
      if (fabsf(a - bb) <= 1e-4f * scale)
         *uncertain = true;
      if (op->kind == NATIVE_POS_FEQ)
         ival[idx] = (a == bb) ? 1 : 0;
      else if (op->kind == NATIVE_POS_FNE)
         ival[idx] = (a != bb) ? 1 : 0;
      else if (op->kind == NATIVE_POS_FLT)
         ival[idx] = (a < bb) ? 1 : 0;
      else
         ival[idx] = (a >= bb) ? 1 : 0;
      break;
   }
   case NATIVE_POS_INOT:
      ival[idx] = !ival[op->a];
      break;
   case NATIVE_POS_BCSEL_F:
      fval[idx] = ival[op->a] ? fval[op->b] : fval[op->c];
      break;
   default:
      return false;
   }
   raw_in[idx] = is_raw;
   return true;
}

static bool
native_pos_eval(const struct native_pos_prog *prog, const uint32_t *ubo_words,
                const float in_pos[3], float out_pos[3], bool *uncertain_out)
{
   float fval[NATIVE_POS_MAX_OPS];
   int32_t ival[NATIVE_POS_MAX_OPS];
   uint8_t raw_in[NATIVE_POS_MAX_OPS];
   bool uncertain = false;
   for (unsigned i = 0; i < prog->num_ops; i++) {
      const struct native_pos_op *op = &prog->ops[i];
      if (op->kind == NATIVE_POS_LOOP) {
         int32_t lim = ival[op->b];
         int32_t init_i = op->i0;
         int32_t step_i = op->loop_step;
         int64_t iters = 0;
         if (!op->loop_inclusive)
            iters = lim <= init_i ? 0 : ((int64_t)lim - init_i + step_i - 1) / step_i;
         else
            iters = lim < init_i ? 0 : ((int64_t)lim - init_i) / step_i + 1;
         if (iters < 0 || iters > 64)
            return false;
         fval[i] = fval[op->a];
         raw_in[i] = raw_in[op->a];
         for (int64_t it = 0; it < iters; it++) {
            for (int16_t j = op->loop_body_start; j <= op->loop_body_end; j++) {
               if (!native_pos_eval_step(&prog->ops[j], ubo_words, in_pos,
                                         fval, ival, raw_in, (unsigned)j, &uncertain))
                  return false;
            }
            fval[i] = fval[op->loop_body_res];
            raw_in[i] = 0;
         }
         i = (unsigned)op->loop_body_end;
         continue;
      }
      if (!native_pos_eval_step(op, ubo_words, in_pos, fval, ival, raw_in, i, &uncertain))
         return false;
   }
   for (unsigned k = 0; k < 3; k++) {
      float v = fval[prog->out[k]];
      if (!isfinite(v) || !(fabsf(v) < 1e12f))
         return false;
      out_pos[k] = v;
   }
   *uncertain_out = uncertain;
   return true;
}

static bool
native_pos_eval_iv_step(const struct native_pos_op *op, const uint32_t *ubo_words,
                        const float in_pos[3], double *lo, double *hi, int32_t *ival,
                        unsigned idx)
{
   const double eps1 = 4.0 * FLT_EPSILON;
   double l = 0.0, h = 0.0;
   switch (op->kind) {
   case NATIVE_POS_CONST_F:
      l = h = (double)op->f0;
      break;
   case NATIVE_POS_CONST_I:
      ival[idx] = op->i0;
      return true;
   case NATIVE_POS_UBO_F: {
      double v = uif(ubo_words[op->ubo_word]);
      if (!isfinite(v) || !(fabs(v) < 1e12))
         return false;
      l = h = v;
      break;
   }
   case NATIVE_POS_UBO_I:
      ival[idx] = (int32_t)ubo_words[op->ubo_word];
      return true;
   case NATIVE_POS_INPUT:
      l = h = (double)in_pos[op->comp];
      break;
   case NATIVE_POS_FNEG:
      l = -hi[op->a];
      h = -lo[op->a];
      break;
   case NATIVE_POS_FABS:
      if (lo[op->a] >= 0.0) { l = lo[op->a]; h = hi[op->a]; }
      else if (hi[op->a] <= 0.0) { l = -hi[op->a]; h = -lo[op->a]; }
      else { l = 0.0; h = MAX2(-lo[op->a], hi[op->a]); }
      break;
   case NATIVE_POS_FSAT:
      l = CLAMP(lo[op->a], 0.0, 1.0);
      h = CLAMP(hi[op->a], 0.0, 1.0);
      break;
   case NATIVE_POS_FFLOOR:
      l = floor(lo[op->a] - 1e-4);
      h = floor(hi[op->a] + 1e-4);
      break;
   case NATIVE_POS_FCEIL:
      l = ceil(lo[op->a] - 1e-4);
      h = ceil(hi[op->a] + 1e-4);
      break;
   case NATIVE_POS_FTRUNC:
      l = trunc(lo[op->a] - 1e-4);
      h = trunc(hi[op->a] + 1e-4);
      break;
   case NATIVE_POS_FFRACT: {
      double a_lo = lo[op->a], a_hi = hi[op->a];
      double mag = MAX2(fabs(a_lo), fabs(a_hi));
      if (!(mag < 1e12))
         return false;
      double ferr = 4.0 * FLT_EPSILON * MAX2(1.0, mag) + 1e-4;
      double fl_lo = floor(a_lo - ferr), fl_hi = floor(a_hi + ferr);
      if (fl_lo == fl_hi) {
         l = MAX2(0.0, (a_lo - fl_lo) - ferr);
         h = MIN2(1.0, (a_hi - fl_lo) + ferr);
      } else {
         l = -ferr;
         h = 1.0 + ferr;
      }
      break;
   }
   case NATIVE_POS_FSQRT:
      if (lo[op->a] < -1e-4)
         return false;
      l = lo[op->a] > 0.0 ? sqrt(lo[op->a]) : 0.0;
      h = hi[op->a] > 0.0 ? sqrt(hi[op->a]) : 0.0;
      if (!native_iv_pad(&l, &h))
         return false;
      break;
   case NATIVE_POS_FRCP:
      if (lo[op->a] <= 1e-5 && hi[op->a] >= -1e-5)
         return false;
      l = 1.0 / hi[op->a];
      h = 1.0 / lo[op->a];
      if (!native_iv_pad(&l, &h))
         return false;
      break;
   case NATIVE_POS_FRSQ:
      if (lo[op->a] <= 1e-5)
         return false;
      l = 1.0 / sqrt(hi[op->a]);
      h = 1.0 / sqrt(lo[op->a]);
      if (!native_iv_pad(&l, &h))
         return false;
      break;
   case NATIVE_POS_FSIN:
   case NATIVE_POS_FCOS:
      l = -1.0 - eps1;
      h = 1.0 + eps1;
      break;
   case NATIVE_POS_FADD:
      l = lo[op->a] + lo[op->b];
      h = hi[op->a] + hi[op->b];
      if (!native_iv_pad(&l, &h))
         return false;
      break;
   case NATIVE_POS_FSUB:
      l = lo[op->a] - hi[op->b];
      h = hi[op->a] - lo[op->b];
      if (!native_iv_pad(&l, &h))
         return false;
      break;
   case NATIVE_POS_FMUL: {
      double p0 = lo[op->a] * lo[op->b], p1 = lo[op->a] * hi[op->b];
      double p2 = hi[op->a] * lo[op->b], p3 = hi[op->a] * hi[op->b];
      l = MIN2(MIN2(p0, p1), MIN2(p2, p3));
      h = MAX2(MAX2(p0, p1), MAX2(p2, p3));
      if (!native_iv_pad(&l, &h))
         return false;
      break;
   }
   case NATIVE_POS_FMIN:
      l = MIN2(lo[op->a], lo[op->b]);
      h = MIN2(hi[op->a], hi[op->b]);
      break;
   case NATIVE_POS_FMAX:
      l = MAX2(lo[op->a], lo[op->b]);
      h = MAX2(hi[op->a], hi[op->b]);
      break;
   case NATIVE_POS_FFMA: {
      double p0 = lo[op->a] * lo[op->b], p1 = lo[op->a] * hi[op->b];
      double p2 = hi[op->a] * lo[op->b], p3 = hi[op->a] * hi[op->b];
      double pl = MIN2(MIN2(p0, p1), MIN2(p2, p3));
      double ph = MAX2(MAX2(p0, p1), MAX2(p2, p3));
      if (!native_iv_pad(&pl, &ph))
         return false;
      l = pl + lo[op->c];
      h = ph + hi[op->c];
      if (!native_iv_pad(&l, &h))
         return false;
      break;
   }
   case NATIVE_POS_FEQ:
   case NATIVE_POS_FNE:
   case NATIVE_POS_FLT:
   case NATIVE_POS_FGE:
   case NATIVE_POS_INOT:
      return true;
   case NATIVE_POS_BCSEL_F:
      l = MIN2(lo[op->b], lo[op->c]);
      h = MAX2(hi[op->b], hi[op->c]);
      break;
   default:
      return false;
   }
   lo[idx] = l;
   hi[idx] = h;
   return true;
}

static bool
native_pos_eval_interval(const struct native_pos_prog *prog, const uint32_t *ubo_words,
                         const float in_pos[3], float out_lo[3], float out_hi[3])
{
   double lo[NATIVE_POS_MAX_OPS], hi[NATIVE_POS_MAX_OPS];
   int32_t ival[NATIVE_POS_MAX_OPS];
   for (unsigned i = 0; i < prog->num_ops; i++) {
      const struct native_pos_op *op = &prog->ops[i];
      if (op->kind == NATIVE_POS_LOOP) {
         int32_t lim = ival[op->b];
         int32_t init_i = op->i0;
         int32_t step_i = op->loop_step;
         int64_t iters = !op->loop_inclusive ?
            (lim <= init_i ? 0 : ((int64_t)lim - init_i + step_i - 1) / step_i) :
            (lim < init_i ? 0 : ((int64_t)lim - init_i) / step_i + 1);
         if (iters < 0 || iters > 64)
            return false;
         lo[i] = lo[op->a];
         hi[i] = hi[op->a];
         for (int64_t it = 0; it < iters; it++) {
            for (int16_t j = op->loop_body_start; j <= op->loop_body_end; j++) {
               if (!native_pos_eval_iv_step(&prog->ops[j], ubo_words, in_pos,
                                            lo, hi, ival, (unsigned)j))
                  return false;
            }
            lo[i] = lo[op->loop_body_res];
            hi[i] = hi[op->loop_body_res];
         }
         i = (unsigned)op->loop_body_end;
         continue;
      }
      if (!native_pos_eval_iv_step(op, ubo_words, in_pos, lo, hi, ival, i))
         return false;
   }
   for (unsigned k = 0; k < 3; k++) {
      double l = lo[prog->out[k]], h = hi[prog->out[k]];
      if (!isfinite(l) || !isfinite(h) || !(fabs(l) < 1e12) || !(fabs(h) < 1e12))
         return false;
      out_lo[k] = (float)l;
      out_hi[k] = (float)h;
   }
   return true;
}

static const struct native_derived_clip_transform *
native_get_derived_clip_transform(struct native_context *ctx)
{
   if (!ctx->vs || !ctx->vs->info.first_ubo_is_default_ubo)
      return NULL;
   struct native_clip_cache_entry *entry = native_find_clip_cache_entry(ctx);
   if (!entry)
      return NULL;
   if (entry->derived_checked)
      return entry->derived_valid ? &entry->derived : NULL;
   entry->derived_checked = true;

   const nir_intrinsic_instr *pos = native_find_unique_pos_output(ctx->vs);
   if (!pos)
      return NULL;
   struct native_derived_match m = {0};
   for (unsigned row = 0; row < 4; row++) {
      if (!native_derived_clip_expression(&m, row, nir_scalar_resolved(pos->src[1].ssa, row), 0))
         return NULL;
      if (m.transform.present[row] != 15)
         return NULL;
   }
   if (m.num_terms != 3)
      return NULL;

   struct native_pos_prog prog = {0};
   struct native_pos_builder b = {.prog = &prog};
   for (unsigned k = 0; k < 3; k++) {
      int16_t op = native_pos_extract(&b, m.terms[k], 0);
      if (op < 0)
         return NULL;
      prog.out[k] = op;
   }
   if (!prog.input)
      return NULL;

   m.transform.input = prog.input;
   entry->derived.id = p_atomic_inc_return(&native_derived_prog_serial);
   entry->derived.transform = m.transform;
   entry->derived.prog = prog;
   entry->derived_valid = true;
   return &entry->derived;
}

static bool
native_derived_position_boxes(struct native_vertex_cache *cache,
                              const struct native_derived_clip_transform *dt,
                              unsigned word, const uint32_t *ubo_words,
                              unsigned ubo_dwords)
{
   for (unsigned i = 0; i < dt->prog.num_ubos; i++) {
      if (dt->prog.ubo_words[i] >= ubo_dwords)
         return false;
   }
   if (cache->derived_bounds_dynamic && cache->derived_bounds_id == dt->id)
      return false;
   if (cache->derived_bounds_ready && cache->derived_bounds_id == dt->id &&
       cache->derived_bounds_word == word &&
       cache->derived_bounds_ubo_count == dt->prog.num_ubos) {
      bool match = true;
      for (unsigned i = 0; i < dt->prog.num_ubos; i++) {
         if (cache->derived_bounds_ubo[i] != ubo_words[dt->prog.ubo_words[i]]) {
            match = false;
            break;
         }
      }
      if (match)
         return true;
      if (++cache->derived_bounds_ubo_changes > 2) {
         cache->derived_bounds_dynamic = true;
         return false;
      }
   } else if (cache->derived_bounds_id != dt->id) {
      cache->derived_bounds_ubo_changes = 0;
      cache->derived_bounds_dynamic = false;
   }

   unsigned stride_f = cache->output[0].stride / sizeof(float);
   if (word + 3 > stride_f || !cache->bo.map || !cache->unique ||
       (uint64_t)cache->unique * cache->output[0].stride > cache->index_offset)
      return false;

   const uint8_t *base = (const uint8_t *)cache->bo.map + (size_t)word * sizeof(float);
   const unsigned stride = cache->output[0].stride;
   const unsigned unique = cache->unique;
   struct native_position_box *vboxes = malloc((size_t)unique * sizeof(*vboxes));
   if (!vboxes)
      return false;
   struct native_position_box empty = {{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
   struct native_position_box all = empty;
   for (unsigned v = 0; v < unique; v++) {
      float in_p[3], out_p[3];
      memcpy(in_p, base + (size_t)v * stride, sizeof(in_p));
      for (unsigned k = 0; k < 3; k++) {
         if (!(fabsf(in_p[k]) < 1e12f)) {
            free(vboxes);
            return false;
         }
      }
      bool uncertain = false;
      if (!native_pos_eval(&dt->prog, ubo_words, in_p, out_p, &uncertain)) {
         free(vboxes);
         return false;
      }
      if (uncertain) {
         if (!native_pos_eval_interval(&dt->prog, ubo_words, in_p, vboxes[v].lo, vboxes[v].hi)) {
            free(vboxes);
            return false;
         }
      } else {
         for (unsigned k = 0; k < 3; k++)
            vboxes[v].lo[k] = vboxes[v].hi[k] = out_p[k];
      }
      for (unsigned k = 0; k < 3; k++) {
         all.lo[k] = MIN2(all.lo[k], vboxes[v].lo[k]);
         all.hi[k] = MAX2(all.hi[k], vboxes[v].hi[k]);
      }
   }
   double scale[3];
   for (unsigned k = 0; k < 3; k++)
      scale[k] = all.hi[k] > all.lo[k] ? 4.0 / ((double)all.hi[k] - all.lo[k]) : 0.0;
   for (unsigned i = 0; i < 64; i++)
      cache->derived_bounds[i] = empty;
   for (unsigned v = 0; v < unique; v++) {
      unsigned cell = 0;
      for (unsigned k = 0; k < 3; k++) {
         double c = 0.5 * ((double)vboxes[v].lo[k] + (double)vboxes[v].hi[k]);
         cell = 4 * cell + MIN2(3u, (unsigned)((c - all.lo[k]) * scale[k]));
      }
      for (unsigned k = 0; k < 3; k++) {
         cache->derived_bounds[cell].lo[k] = MIN2(cache->derived_bounds[cell].lo[k], vboxes[v].lo[k]);
         cache->derived_bounds[cell].hi[k] = MAX2(cache->derived_bounds[cell].hi[k], vboxes[v].hi[k]);
      }
   }
   free(vboxes);
   native_pack_position_soa(cache->derived_bounds, &cache->derived_bounds_soa);
   cache->derived_bounds_id = dt->id;
   cache->derived_bounds_word = word;
   cache->derived_bounds_ubo_count = dt->prog.num_ubos;
   for (unsigned i = 0; i < dt->prog.num_ubos; i++)
      cache->derived_bounds_ubo[i] = ubo_words[dt->prog.ubo_words[i]];
   cache->derived_bounds_ready = true;
   return true;
}

static const struct native_iv_prog *
native_get_clip_prog(struct native_context *ctx)
{
   if (!ctx->vs || !ctx->vs->info.first_ubo_is_default_ubo)
      return NULL;
   struct native_clip_cache_entry *entry = native_find_clip_cache_entry(ctx);
   if (!entry)
      return NULL;
   if (entry->iv_checked)
      return entry->valid ? &entry->prog : NULL;
   entry->iv_checked = true;

   const nir_intrinsic_instr *pos = native_find_unique_pos_output(ctx->vs);
   if (!pos)
      return NULL;

   struct native_iv_builder b = {.prog = &entry->prog};
   const unsigned comps[3] = {0, 1, 3};
   for (unsigned r = 0; r < 3; r++) {
      int16_t op = native_iv_extract(&b, nir_scalar_resolved(pos->src[1].ssa, comps[r]), 0);
      if (op < 0)
         return NULL;
      entry->prog.out[r] = op;
   }
   if (!entry->prog.input)
      return NULL;
   entry->valid = true;
   return &entry->prog;
}

static inline bool
native_iv_pad(double *lo, double *hi)
{
   if (!isfinite(*lo) || !isfinite(*hi))
      return false;
   double mag = MAX2(fabs(*lo), fabs(*hi));
   if (!(mag < 1e12))
      return false;
   double err = 4.0 * FLT_EPSILON * mag + 4.0 * FLT_MIN;
   *lo -= err;
   *hi += err;
   return true;
}

static bool
native_iv_eval_box(const struct native_iv_prog *prog, const double *ubo_vals,
                   const double in_lo[4], const double in_hi[4],
                   double out_lo[3], double out_hi[3])
{
   double lo[NATIVE_IV_MAX_OPS], hi[NATIVE_IV_MAX_OPS];
   const double eps1 = 4.0 * FLT_EPSILON;
   for (unsigned i = 0; i < prog->num_ops; i++) {
      const struct native_iv_op *op = &prog->ops[i];
      double l = 0.0, h = 0.0;
      switch (op->kind) {
      case NATIVE_IV_CONST:
         l = h = op->f0;
         break;
      case NATIVE_IV_UBO:
         l = h = ubo_vals[i];
         break;
      case NATIVE_IV_INPUT:
         l = in_lo[op->comp];
         h = in_hi[op->comp];
         break;
      case NATIVE_IV_FNEG:
         l = -hi[op->a];
         h = -lo[op->a];
         break;
      case NATIVE_IV_FABS:
         if (lo[op->a] >= 0.0) {
            l = lo[op->a];
            h = hi[op->a];
         } else if (hi[op->a] <= 0.0) {
            l = -hi[op->a];
            h = -lo[op->a];
         } else {
            l = 0.0;
            h = MAX2(-lo[op->a], hi[op->a]);
         }
         break;
      case NATIVE_IV_FSAT:
         l = CLAMP(lo[op->a], 0.0, 1.0);
         h = CLAMP(hi[op->a], 0.0, 1.0);
         break;
      case NATIVE_IV_FFLOOR:
         l = floor(lo[op->a]);
         h = floor(hi[op->a]);
         break;
      case NATIVE_IV_FCEIL:
         l = ceil(lo[op->a]);
         h = ceil(hi[op->a]);
         break;
      case NATIVE_IV_FTRUNC:
         l = trunc(lo[op->a]);
         h = trunc(hi[op->a]);
         break;
      case NATIVE_IV_FFRACT: {
         double a_lo = lo[op->a], a_hi = hi[op->a];
         double mag = MAX2(fabs(a_lo), fabs(a_hi));
         if (!(mag < 1e12))
            return false;
         double ferr = 4.0 * FLT_EPSILON * MAX2(1.0, mag);
         double fl_lo = floor(a_lo - ferr), fl_hi = floor(a_hi + ferr);
         if (fl_lo == fl_hi) {
            l = MAX2(0.0, (a_lo - fl_lo) - ferr);
            h = MIN2(1.0, (a_hi - fl_lo) + ferr);
         } else {
            l = -ferr;
            h = 1.0 + ferr;
         }
         break;
      }
      case NATIVE_IV_FSIN:
      case NATIVE_IV_FCOS:
         if (!(MAX2(fabs(lo[op->a]), fabs(hi[op->a])) < 1e12))
            return false;
         l = -1.0 - eps1;
         h = 1.0 + eps1;
         break;
      case NATIVE_IV_FADD:
         l = lo[op->a] + lo[op->b];
         h = hi[op->a] + hi[op->b];
         if (!native_iv_pad(&l, &h))
            return false;
         break;
      case NATIVE_IV_FSUB:
         l = lo[op->a] - hi[op->b];
         h = hi[op->a] - lo[op->b];
         if (!native_iv_pad(&l, &h))
            return false;
         break;
      case NATIVE_IV_FMUL: {
         double p0 = lo[op->a] * lo[op->b], p1 = lo[op->a] * hi[op->b];
         double p2 = hi[op->a] * lo[op->b], p3 = hi[op->a] * hi[op->b];
         l = MIN2(MIN2(p0, p1), MIN2(p2, p3));
         h = MAX2(MAX2(p0, p1), MAX2(p2, p3));
         if (!native_iv_pad(&l, &h))
            return false;
         break;
      }
      case NATIVE_IV_FFMA: {
         double p0 = lo[op->a] * lo[op->b], p1 = lo[op->a] * hi[op->b];
         double p2 = hi[op->a] * lo[op->b], p3 = hi[op->a] * hi[op->b];
         double pl = MIN2(MIN2(p0, p1), MIN2(p2, p3));
         double ph = MAX2(MAX2(p0, p1), MAX2(p2, p3));
         if (!native_iv_pad(&pl, &ph))
            return false;
         l = pl + lo[op->c];
         h = ph + hi[op->c];
         if (!native_iv_pad(&l, &h))
            return false;
         break;
      }
      case NATIVE_IV_FMIN:
         l = MIN2(lo[op->a], lo[op->b]);
         h = MIN2(hi[op->a], hi[op->b]);
         break;
      case NATIVE_IV_FMAX:
         l = MAX2(lo[op->a], lo[op->b]);
         h = MAX2(hi[op->a], hi[op->b]);
         break;
      case NATIVE_IV_UNION:
         l = MIN2(lo[op->a], lo[op->b]);
         h = MAX2(hi[op->a], hi[op->b]);
         break;
      case NATIVE_IV_LOOP_PHI:
         l = MIN2(lo[op->a], (double)op->f0 - 1e-4);
         h = MAX2(hi[op->a], (double)op->f1 + 1e-4);
         break;
      default:
         return false;
      }
      lo[i] = l;
      hi[i] = h;
   }
   for (unsigned c = 0; c < prog->num_checks; c++) {
      int16_t p = prog->checks[c].phi_op;
      int16_t s = prog->checks[c].step_op;
      if (!(lo[s] >= lo[p] && hi[s] <= hi[p]))
         return false;
   }
   for (unsigned r = 0; r < 3; r++) {
      out_lo[r] = lo[prog->out[r]];
      out_hi[r] = hi[prog->out[r]];
   }
   return true;
}

static bool __attribute__((noinline))
native_draw_pixel_bounds_iv(const struct native_iv_prog *prog, const uint32_t *words,
                            unsigned word_count, const struct native_position_box *boxes,
                            unsigned num_boxes, unsigned components,
                            const struct pvr_native_viewport *vp,
                            double low[2], double high[2], bool *any_out)
{
   double ubo_vals[NATIVE_IV_MAX_OPS];
   for (unsigned i = 0; i < prog->num_ops; i++) {
      if (prog->ops[i].kind != NATIVE_IV_UBO)
         continue;
      if (prog->ops[i].ubo_word >= word_count)
         return false;
      double val = uif(words[prog->ops[i].ubo_word]);
      if (!isfinite(val) || !(fabs(val) < 1e12))
         return false;
      ubo_vals[i] = val;
   }
   bool any = false;
   for (unsigned i = 0; i < num_boxes; i++) {
      const struct native_position_box *box = &boxes[i];
      if (box->lo[0] > box->hi[0])
         continue;
      any = true;
      double in_lo[4] = {box->lo[0], box->lo[1], components == 3 ? box->lo[2] : 0.0, 1.0};
      double in_hi[4] = {box->hi[0], box->hi[1], components == 3 ? box->hi[2] : 0.0, 1.0};
      double clip_lo[3], clip_hi[3];
      if (!native_iv_eval_box(prog, ubo_vals, in_lo, in_hi, clip_lo, clip_hi))
         return false;
      if (!(clip_lo[2] >= 1e-3))
         return false;
      for (unsigned k = 0; k < 2; k++) {
         double a = clip_lo[k] / (clip_lo[k] < 0.0 ? clip_lo[2] : clip_hi[2]);
         double b = clip_hi[k] / (clip_hi[k] > 0.0 ? clip_lo[2] : clip_hi[2]);
         a = a * vp->scale[k] + vp->translate[k];
         b = b * vp->scale[k] + vp->translate[k];
         if (!isfinite(a) || !isfinite(b))
            return false;
         low[k] = MIN2(low[k], MIN2(a, b) - 2.0);
         high[k] = MAX2(high[k], MAX2(a, b) + 2.0);
      }
   }
   *any_out = any;
   return true;
}

static ATTRIBUTE_NOINLINE bool
native_draw_pixel_bounds(struct native_context *ctx, struct native_vertex_cache *cache,
                         uint64_t packed_indices, const struct pipe_draw_start_count_bias *draw,
                         const struct native_indexed_draw *indexed,
                         const struct pvr_native_viewport *vp,
                         const unsigned min[2], const unsigned max[2],
                         unsigned width, unsigned height, bool per_vertex,
                         struct pipe_scissor_state *result)
{
   if (!ctx->vs || !ctx->elements || !ctx->has_viewport || ctx->invalid_viewport ||
       ctx->vs->info.writes_memory || !ctx->vs->info.first_ubo_is_default_ubo ||
       !(fabs(vp->scale[0]) <= 8192 && fabs(vp->scale[1]) <= 8192 &&
         fabs(vp->translate[0]) <= 8192 && fabs(vp->translate[1]) <= 8192))
      return false;

   const struct native_clip_transform *lin = native_get_linear_clip_transform(ctx);
   const struct native_iv_prog *prog = lin ? NULL : native_get_clip_prog(ctx);
   if (!lin && !prog)
      return false;

   const unsigned loc = lin ? lin->input->data.location : prog->input->data.location;
   if (loc < VERT_ATTRIB_GENERIC0 || loc >= VERT_ATTRIB_GENERIC0 + ctx->elements->count)
      return false;
   const unsigned elem = loc - VERT_ATTRIB_GENERIC0;
   const enum pipe_format format = ctx->elements->formats[loc];
   if ((format != PIPE_FORMAT_R32G32_FLOAT && format != PIPE_FORMAT_R32G32B32_FLOAT) ||
       ctx->elements->attrs[elem].divisor)
      return false;
   const unsigned components = format == PIPE_FORMAT_R32G32_FLOAT ? 2 : 3;

   /* Resolve linear 3x4 matrix once before evaluating boxes. */
   double lm[3][4] = {{0}};
   const uint32_t *words = native_uniform_data(&ctx->vertex_uniforms);
   if (lin) {
      for (unsigned r = 0; r < 3; r++) {
         unsigned k = r == 2 ? 3 : r;
         u_foreach_bit(j, lin->present[k]) {
            if (lin->words[k][j] >= ctx->vertex_uniforms.dwords)
               return false;
            double val = uif(words[lin->words[k][j]]);
            if (!isfinite(val) || !(fabs(val) < 1e12))
               return false;
            lm[r][j] = val;
         }
      }
   }

   /* Select source position boxes: packed vertex cache, cached VBO boxes, or direct small VBO. */
   const struct native_position_box *boxes = NULL;
   const struct native_position_soa *src_soa = NULL;
   const struct native_vbo_bounds_entry *vert_slot = NULL;
   unsigned num_boxes = 0;
   struct native_position_box direct_boxes[64];
   float direct_pts_soa[3][64];
   unsigned direct_pts_count = 0;
   const bool small_rt = (uint64_t)width * height < (1u << 20);

   bool use_cache = !indexed && components == 3 && cache && cache->packed &&
      cache->output_count == 1 && cache->vertices == draw->count &&
      cache->index_size &&
      (packed_indices == cache->bo.address + cache->index_offset ||
       (cache->spatial_index_offset && packed_indices == cache->bo.address + cache->spatial_index_offset));
   if (use_cache) {
      unsigned word = 0;
      for (unsigned i = VERT_ATTRIB_GENERIC0; i < loc; i++)
         word += ctx->elements->attrs[i - VERT_ATTRIB_GENERIC0].dwords;
      if (native_position_boxes(cache, word)) {
         boxes = small_rt ? &cache->bounds_all : cache->bounds;
         num_boxes = small_rt ? 1 : ARRAY_SIZE(cache->bounds);
         src_soa = small_rt ? NULL : &cache->bounds_soa;
      }
   }

   if (!boxes) {
      const unsigned vb = ctx->elements->attrs[elem].buffer;
      const unsigned stride = ctx->elements->attrs[elem].stride;
      struct native_resource *vertices = (struct native_resource *)ctx->vertices[vb];
      const unsigned read_only = PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER | PIPE_BIND_CONSTANT_BUFFER;
      if (!vertices || !vertices->bo.map || !stride || (vertices->base.bind & ~read_only) ||
          p_atomic_read(&vertices->gpu_write_binding))
         return false;
#ifdef HAVE_POWERVR
      if (vertices->shared || vertices->scanout)
         return false;
#endif
      unsigned start = 0, vcount = 0;
      if (indexed) {
         int64_t first = (int64_t)indexed->min_index + indexed->bias;
         if (first < 0 || (uint64_t)first >= indexed->vertex_count)
            return false;
         start = (unsigned)first;
         vcount = indexed->vertex_count - start;
      } else {
         start = draw->start;
         vcount = draw->count;
      }
      uint64_t base_off = (uint64_t)ctx->vertex_offset[vb] + ctx->elements->attrs[elem].offset;
      if (!vcount || vcount > 262144 ||
          base_off + (uint64_t)(start + vcount - 1) * stride + components * sizeof(float) > vertices->base.width0)
         return false;

      const bool cacheable_small = vcount <= 63 && native_stable_buffer(vertices);
      if (vcount <= 63 && !cacheable_small) {
         const uint8_t *src_ptr = native_buffer_cpu_ptr(vertices) + base_off + (size_t)start * stride;
         uint8_t local_buf[64 * 64];
         const size_t span_bytes = (size_t)(vcount - 1) * stride + components * sizeof(float);
         const uint8_t *ptr = src_ptr;
         if (span_bytes <= sizeof(local_buf)) {
            memcpy(local_buf, src_ptr, span_bytes);
            ptr = local_buf;
         }
         const bool aligned_f32 = (((uintptr_t)ptr | stride) & 3) == 0;
         if (vcount <= 8 || per_vertex) {
#if (defined(__aarch64__) || defined(__arm64ec__)) && defined(__ARM_NEON)
            if (lin) {
               for (unsigned v = 0; v < vcount; v++) {
                  float p[3];
                  if (aligned_f32) {
                     const float *fp = (const float *)(ptr + (size_t)v * stride);
                     p[0] = fp[0];
                     p[1] = fp[1];
                     p[2] = components == 3 ? fp[2] : 0.0f;
                  } else {
                     p[2] = 0.0f;
                     memcpy(p, ptr + (size_t)v * stride, components * sizeof(float));
                  }
                  if (!(fabsf(p[0]) < 1e12f) || !(fabsf(p[1]) < 1e12f) || !(fabsf(p[2]) < 1e12f))
                     return false;
                  direct_pts_soa[0][v] = p[0];
                  direct_pts_soa[1][v] = p[1];
                  direct_pts_soa[2][v] = p[2];
               }
               unsigned padded = align(vcount, 4);
               for (unsigned v = vcount; v < padded; v++) {
                  direct_pts_soa[0][v] = direct_pts_soa[0][0];
                  direct_pts_soa[1][v] = direct_pts_soa[1][0];
                  direct_pts_soa[2][v] = direct_pts_soa[2][0];
               }
               direct_pts_count = vcount;
               boxes = direct_boxes; /* non-NULL sentinel */
               num_boxes = vcount;
            } else
#endif
            {
               for (unsigned v = 0; v < vcount; v++) {
                  float p[3];
                  if (aligned_f32) {
                     const float *fp = (const float *)(ptr + (size_t)v * stride);
                     p[0] = fp[0];
                     p[1] = fp[1];
                     p[2] = components == 3 ? fp[2] : 0.0f;
                  } else {
                     p[2] = 0.0f;
                     memcpy(p, ptr + (size_t)v * stride, components * sizeof(float));
                  }
                  for (unsigned k = 0; k < 3; k++) {
                     if (!(fabsf(p[k]) < 1e12f))
                        return false;
                     direct_boxes[v].lo[k] = direct_boxes[v].hi[k] = p[k];
                  }
               }
               boxes = direct_boxes;
               num_boxes = vcount;
            }
         } else {
            struct native_position_box all = {{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
            for (unsigned v = 0; v < vcount; v++) {
               float p[3];
               if (aligned_f32) {
                  const float *fp = (const float *)(ptr + (size_t)v * stride);
                  p[0] = fp[0];
                  p[1] = fp[1];
                  p[2] = components == 3 ? fp[2] : 0.0f;
               } else {
                  p[2] = 0.0f;
                  memcpy(p, ptr + (size_t)v * stride, components * sizeof(float));
               }
               for (unsigned k = 0; k < 3; k++) {
                  if (!(fabsf(p[k]) < 1e12f))
                     return false;
                  all.lo[k] = MIN2(all.lo[k], p[k]);
                  all.hi[k] = MAX2(all.hi[k], p[k]);
               }
            }
            direct_boxes[0] = all;
            boxes = direct_boxes;
            num_boxes = 1;
         }
      } else {
         if (!native_stable_buffer(vertices))
            return false;
         struct native_vbo_bounds *vb_bounds = vertices->pos_bounds;
         if (!vb_bounds) {
            vb_bounds = calloc(1, sizeof(*vb_bounds));
            if (!vb_bounds)
               return false;
            vertices->pos_bounds = vb_bounds;
         }
         if (vb_bounds->revision != vertices->revision) {
            if (vb_bounds->seen_revision != vertices->revision) {
               vb_bounds->seen_revision = vertices->revision;
               vb_bounds->stable_draws = 1;
               return false;
            }
            if (vb_bounds->stable_draws < 2) {
               vb_bounds->stable_draws++;
               if (vb_bounds->stable_draws < 2)
                  return false;
            }
            for (unsigned s = 0; s < NATIVE_VBO_BOUNDS_SLOTS; s++)
               vb_bounds->slots[s].valid = vb_bounds->slots[s].has_grid = vb_bounds->slots[s].has_verts = false;
            vb_bounds->revision = vertices->revision;
            vb_bounds->next = 0;
         }
         struct native_vbo_bounds_entry *slot = NULL;
         for (unsigned s = 0; s < NATIVE_VBO_BOUNDS_SLOTS; s++) {
            struct native_vbo_bounds_entry *cand = &vb_bounds->slots[s];
            if (cand->valid && cand->offset == (unsigned)base_off && cand->stride == stride &&
                cand->start == start && cand->count == vcount && cand->components == components) {
               slot = cand;
               break;
            }
         }
         const bool want_verts = vcount <= 63;
         const bool want_grid = vcount > 63 && !small_rt;
         if (!slot) {
            slot = &vb_bounds->slots[vb_bounds->next++ % NATIVE_VBO_BOUNDS_SLOTS];
            slot->valid = slot->has_grid = slot->has_verts = false;
            slot->vert_count = 0;
            const uint8_t *ptr = native_buffer_cpu_ptr(vertices) + base_off + (size_t)start * stride;
            if (want_verts) {
               struct native_position_box all = {{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
               unsigned unique = 0;
               bool overflow = false;
               for (unsigned v = 0; v < vcount; v++) {
                  float p[3] = {0.0f, 0.0f, 0.0f};
                  memcpy(p, ptr + (size_t)v * stride, components * sizeof(float));
                  for (unsigned k = 0; k < 3; k++) {
                     if (!(fabsf(p[k]) < 1e12f))
                        return false;
                     all.lo[k] = MIN2(all.lo[k], p[k]);
                     all.hi[k] = MAX2(all.hi[k], p[k]);
                  }
                  if (!overflow) {
                     bool dup = false;
                     for (unsigned u = 0; u < unique; u++) {
                        if (slot->verts[u].lo[0] == p[0] &&
                            slot->verts[u].lo[1] == p[1] &&
                            slot->verts[u].lo[2] == p[2]) {
                           dup = true;
                           break;
                        }
                     }
                     if (!dup) {
                        if (unique < ARRAY_SIZE(slot->verts)) {
                           for (unsigned k = 0; k < 3; k++)
                              slot->verts[unique].lo[k] = slot->verts[unique].hi[k] = p[k];
                           unique++;
                        } else {
                           overflow = true;
                        }
                     }
                  }
               }
               slot->all = all;
               if (!overflow && unique > 0) {
                  slot->has_verts = true;
                  slot->vert_count = (uint8_t)unique;
                  for (unsigned u = 0; u < unique; u++) {
                     for (unsigned k = 0; k < 3; k++)
                        slot->verts_soa[k][u] = slot->verts[u].lo[k];
                  }
                  unsigned padded = align(unique, 4);
                  for (unsigned u = unique; u < padded && u < 8; u++) {
                     for (unsigned k = 0; k < 3; k++)
                        slot->verts_soa[k][u] = slot->verts_soa[k][0];
                  }
               }
            } else {
               struct native_position_box *grid = NULL;
               if (want_grid) {
                  if (!slot->grid)
                     slot->grid = malloc(64 * sizeof(*slot->grid));
                  if (!slot->grid_soa)
                     slot->grid_soa = malloc(sizeof(*slot->grid_soa));
                  grid = slot->grid;
               }
               if (!native_build_position_boxes(ptr, stride, vcount, components, &slot->all, grid))
                  return false;
               if (grid && slot->grid_soa)
                  native_pack_position_soa(grid, slot->grid_soa);
               slot->has_grid = grid != NULL;
            }
            slot->offset = (unsigned)base_off;
            slot->stride = stride;
            slot->start = start;
            slot->count = vcount;
            slot->components = components;
            slot->valid = true;
         } else if (want_grid && !slot->has_grid) {
            if (!slot->grid)
               slot->grid = malloc(64 * sizeof(*slot->grid));
            if (!slot->grid_soa)
               slot->grid_soa = malloc(sizeof(*slot->grid_soa));
            if (slot->grid) {
               const uint8_t *ptr = native_buffer_cpu_ptr(vertices) + base_off + (size_t)start * stride;
               if (native_build_position_boxes(ptr, stride, vcount, components, &slot->all, slot->grid)) {
                  if (slot->grid_soa)
                     native_pack_position_soa(slot->grid, slot->grid_soa);
                  slot->has_grid = true;
               }
            }
         }
         if (want_verts && slot->has_verts) {
            boxes = slot->verts;
            num_boxes = slot->vert_count;
            vert_slot = slot;
         } else if (want_grid && slot->has_grid) {
            boxes = slot->grid;
            num_boxes = 64;
            src_soa = slot->grid_soa;
         } else {
            boxes = &slot->all;
            num_boxes = 1;
         }
      }
   }

   double low[2] = {width, height}, high[2] = {0, 0};
   bool any = false;
   if (lin) {
#if (defined(__aarch64__) || defined(__arm64ec__)) && defined(__ARM_NEON)
      if (src_soa && src_soa->count) {
         if (!native_eval_soa_boxes_neon(src_soa, lm, components, vp, width, height, low, high))
            return false;
         any = true;
      } else if (direct_pts_count) {
         if (!native_eval_points_neon(direct_pts_soa[0], direct_pts_soa[1], direct_pts_soa[2],
                                      direct_pts_count, lm, components, vp, width, height, low, high))
            return false;
         any = true;
      } else if (vert_slot && vert_slot->vert_count) {
         if (!native_eval_points_neon(vert_slot->verts_soa[0], vert_slot->verts_soa[1],
                                      vert_slot->verts_soa[2], vert_slot->vert_count,
                                      lm, components, vp, width, height, low, high))
            return false;
         any = true;
      } else
#else
      (void)src_soa;
      (void)vert_slot;
      (void)direct_pts_soa;
      (void)direct_pts_count;
#endif
      for (unsigned i = 0; i < num_boxes; i++) {
         const struct native_position_box *box = &boxes[i];
         if (box->lo[0] > box->hi[0])
            continue;
         any = true;
         double clip_lo[3], clip_hi[3];
         if (box->lo[0] == box->hi[0] && box->lo[1] == box->hi[1] &&
             (components == 2 || box->lo[2] == box->hi[2])) {
            const double px = box->lo[0], py = box->lo[1];
            const double pz = components == 3 ? box->lo[2] : 0.0;
            for (unsigned r = 0; r < 3; r++) {
               double t0 = lm[r][0] * px, t1 = lm[r][1] * py, t2 = lm[r][2] * pz;
               double val = lm[r][3] + t0 + t1 + t2;
               double mag = fabs(lm[r][3]) + fabs(t0) + fabs(t1) + fabs(t2);
               double err = 32.0 * FLT_EPSILON * mag + 16.0 * FLT_MIN;
               clip_lo[r] = val - err;
               clip_hi[r] = val + err;
            }
         } else {
            for (unsigned r = 0; r < 3; r++) {
               double lo_r = lm[r][3], hi_r = lm[r][3];
               double mag = fabs(lm[r][3]);
               for (unsigned j = 0; j < components; j++) {
                  double a = lm[r][j] * box->lo[j], b = lm[r][j] * box->hi[j];
                  lo_r += MIN2(a, b);
                  hi_r += MAX2(a, b);
                  mag += MAX2(fabs(a), fabs(b));
               }
               double err = 32.0 * FLT_EPSILON * mag + 16.0 * FLT_MIN;
               clip_lo[r] = lo_r - err;
               clip_hi[r] = hi_r + err;
            }
         }
         if (!(clip_lo[2] >= 1e-3))
            return false;
         for (unsigned k = 0; k < 2; k++) {
            double a = clip_lo[k] / (clip_lo[k] < 0.0 ? clip_lo[2] : clip_hi[2]);
            double b = clip_hi[k] / (clip_hi[k] > 0.0 ? clip_lo[2] : clip_hi[2]);
            a = a * vp->scale[k] + vp->translate[k];
            b = b * vp->scale[k] + vp->translate[k];
            if (!isfinite(a) || !isfinite(b))
               return false;
            low[k] = MIN2(low[k], MIN2(a, b) - 2.0);
            high[k] = MAX2(high[k], MAX2(a, b) + 2.0);
         }
      }
   } else {
      if (!native_draw_pixel_bounds_iv(prog, words, ctx->vertex_uniforms.dwords,
                                       boxes, num_boxes, components, vp, low, high, &any))
         return false;
   }
   if (!any)
      return false;
   const unsigned minx = min ? min[0] : 0, miny = min ? min[1] : 0;
   const unsigned maxx = max ? max[0] : width, maxy = max ? max[1] : height;
   struct pipe_scissor_state box = {
      .minx = CLAMP(floor(low[0]), minx, maxx), .miny = CLAMP(floor(low[1]), miny, maxy),
      .maxx = CLAMP(ceil(high[0]), minx, maxx), .maxy = CLAMP(ceil(high[1]), miny, maxy),
   };
   if (box.minx >= box.maxx || box.miny >= box.maxy)
      return false;
   *result = box;
   return true;
}
#endif
