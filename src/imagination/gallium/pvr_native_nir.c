/* SPDX-License-Identifier: MIT */

/* Copyright (c) 2026 Shawn Chain (Expej modifications) */
#include "pvr_native_nir.h"
#include "pvr_native_filter_draw.h"

#include <math.h>
#include "pvr_native_render.h"
#include "pipe/p_state.h"

#include "hwdef/rogue_hw_utils.h"
#include "nir/nir_constant_expressions.h"
#include "nir/nir_control_flow.h"
#include "pco/pco_data.h"
#include "pco/usclib/pco_usclib.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/format/u_format.h"
#include "util/hash_table.h"
#include "util/u_debug.h"
#include "util/ralloc.h"

static bool supported_resources(const nir_shader *shader)
{
   if (!shader || shader->info.io_lowered)
      return false;

   /* Validate the remaining declarations here and each UBO access during
    * lowering. An internal shader can retain a reserved slot in num_ubos.
    */
   nir_foreach_variable_with_modes(var, shader, nir_var_uniform | nir_var_mem_ubo | nir_var_mem_ssbo) {
      if (var->data.mode == nir_var_uniform && glsl_type_is_sampler(var->type))
         continue;
      if (var->data.mode != nir_var_mem_ubo && var->data.mode != nir_var_mem_ssbo)
         return false;
   }

   return true;
}

/* Sampler arrays selected by a dynamically uniform GLSL index can use the
 * fixed descriptor slots of the existing native sampling path.
 */
static nir_def *
native_sampler_selection(nir_builder *b, const nir_tex_instr *tex, nir_def *index,
                         unsigned first, unsigned last)
{
   if (first == last) {
      nir_tex_instr *sample = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      sample->is_gather_implicit_lod = tex->is_gather_implicit_lod;
      nir_builder_instr_insert(b, &sample->instr);
      int src = nir_tex_instr_src_index(sample, nir_tex_src_texture_offset);
      nir_tex_instr_remove_src(sample, src);
      src = nir_tex_instr_src_index(sample, nir_tex_src_sampler_offset);
      if (src >= 0)
         nir_tex_instr_remove_src(sample, src);
      sample->texture_index += first;
      sample->sampler_index += first;
      return &sample->def;
   }

   const unsigned mid = first + (last - first) / 2;
   nir_push_if(b, nir_ule_imm(b, index, mid));
   nir_def *low = native_sampler_selection(b, tex, index, first, mid);
   nir_push_else(b, NULL);
   nir_def *high = native_sampler_selection(b, tex, index, mid + 1, last);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, low, high);
}

static bool
native_lower_sampler_offset(nir_builder *b, nir_instr *instr, void *range)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const unsigned max_samplers = b->shader->info.stage == MESA_SHADER_COMPUTE ?
      PVR_NATIVE_COMPUTE_SAMPLERS : PVR_NATIVE_SAMPLERS;
   const int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   const int sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset);
   if (texture < 0 || tex->offset_non_uniform || tex->texture_index >= max_samplers ||
       (sampler >= 0 && (tex->texture_index != tex->sampler_index ||
                        tex->src[texture].src.ssa != tex->src[sampler].src.ssa)))
      return false;

   /* Queries and texel fetch have no sampler operand in some NIR forms. */
   if (sampler < 0 && !nir_tex_instr_is_query(tex) && tex->op != nir_texop_txf &&
       tex->op != nir_texop_txf_ms)
      return false;

   nir_def *index = tex->src[texture].src.ssa;
   const unsigned max_slot = max_samplers - 1 - tex->texture_index;
   const unsigned last = MIN2(max_slot, nir_unsigned_upper_bound(b->shader, range,
                                                                 nir_get_scalar(index, 0)));
   b->cursor = nir_before_instr(instr);
   nir_def *result = native_sampler_selection(b, tex, index, 0, last);
   nir_def_replace(&tex->def, result);
   return true;
}

static void
native_lower_sampler_offsets(nir_shader *shader)
{
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex ||
                nir_tex_instr_src_index(nir_instr_as_tex(instr), nir_tex_src_texture_offset) < 0)
               continue;
            nir_opt_constant_folding(shader);
            nir_opt_cse(shader);
            struct hash_table *range = _mesa_pointer_hash_table_create(NULL);
            nir_shader_instructions_pass(shader, native_lower_sampler_offset, nir_metadata_none, range);
            _mesa_hash_table_destroy(range, NULL);
            return;
         }
      }
   }
}

/* Scalarization exposes the live component mask, but it need not change the
 * arithmetic handed to the backend. Apply the proven replacement to a fresh
 * clone after confirming both bindings are unique and ordered there too. */
static nir_shader *
native_apply_channel_pair(const nir_shader *source, unsigned rgb_slot, unsigned red_slot, bool opaque)
{
   nir_shader *result = nir_shader_clone(NULL, source);
   if (!result)
      return NULL;
   nir_tex_instr *rgb = NULL, *red = NULL;
   nir_foreach_function_impl(impl, result) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->texture_index == rgb_slot) {
               if (rgb || red)
                  goto fail;
               rgb = tex;
            }
            if (tex->texture_index == red_slot) {
               if (!rgb || red || rgb->instr.block != block)
                  goto fail;
               red = tex;
            }
         }
      }
   }
   if (!red)
      goto fail;
   nir_builder b = nir_builder_at(nir_after_instr(&rgb->instr));
   if (opaque) {
      /* The original view supplied one to the old alpha consumers. Keep
       * those uses distinct from the new alpha read of the private image. */
      nir_def *original = nir_vec4(&b, nir_channel(&b, &rgb->def, 0), nir_channel(&b, &rgb->def, 1),
                                   nir_channel(&b, &rgb->def, 2), nir_imm_float(&b, 1));
      nir_def_rewrite_uses_after(&rgb->def, original);
   }
   b.cursor = nir_before_instr(&red->instr);
   nir_def *alpha = nir_channel(&b, &rgb->def, 3);
   nir_def_replace(&red->def, nir_replicate(&b, alpha, 4));
   nir_shader_gather_info(result, nir_shader_get_entrypoint(result));
   return result;
fail:
   ralloc_free(result);
   return NULL;
}

/* The combined fetch occupies the original RGB fetch's position. Each bound
 * slot is referenced exactly once, with the same implicit derivatives and
 * the same SSA coordinate. The original shader remains available for any
 * bindings for which one RGBA image cannot represent these two fetches. */
nir_shader *
pvr_native_pack_sample_channels(const nir_shader *source, uint32_t opaque_views,
                                unsigned *rgb_slot, unsigned *red_slot, bool *needs_opaque)
{
   if (source->info.stage != MESA_SHADER_FRAGMENT || source->info.writes_memory ||
       source->info.fs.uses_discard || source->info.uses_memory_barrier ||
       source->info.uses_control_barrier || source->info.num_textures < 2)
      return NULL;

   nir_shader *shader = nir_shader_clone(NULL, source);
   if (!shader)
      return NULL;
   nir_lower_alu_to_scalar(shader, NULL, NULL);
   nir_opt_copy_prop(shader);
   nir_opt_cse(shader);
   nir_opt_dce(shader);

   unsigned seen = 0, repeated = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      goto fail;
   nir_foreach_function_impl(fn, shader) {
      if (fn != impl)
         goto fail;
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (tex->texture_index >= PVR_NATIVE_SAMPLERS || tex->sampler_index != tex->texture_index)
            goto fail;
         for (unsigned i = 0; i < tex->num_srcs; ++i) {
            switch (tex->src[i].src_type) {
            case nir_tex_src_coord: case nir_tex_src_lod: case nir_tex_src_bias:
            case nir_tex_src_ddx: case nir_tex_src_ddy: case nir_tex_src_offset:
            case nir_tex_src_projector: case nir_tex_src_comparator: case nir_tex_src_ms_index:
               break;
            default:
               goto fail;
            }
         }
         unsigned bit = BITFIELD_BIT(tex->texture_index);
         repeated |= seen & bit;
         seen |= bit;
      }
   }

   nir_foreach_block(block, impl) {
      nir_tex_instr *rgb[PVR_NATIVE_SAMPLERS];
      unsigned count = 0;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
             tex->is_array || tex->is_shadow || tex->is_sparse || tex->embedded_sampler ||
             tex->texture_non_uniform || tex->sampler_non_uniform || tex->skip_helpers ||
             tex->array_is_lowered_cube || tex->backend_flags || tex->coord_components != 2 ||
             tex->num_srcs != 1 || tex->src[0].src_type != nir_tex_src_coord ||
             tex->dest_type != nir_type_float32 || tex->def.num_components != 4 ||
             tex->def.bit_size != 32 || (repeated & BITFIELD_BIT(tex->texture_index)))
            continue;
         nir_component_mask_t used = nir_def_components_read(&tex->def);
         if (used == 7 || (used == 15 && (opaque_views & BITFIELD_BIT(tex->texture_index)))) {
            rgb[count++] = tex;
         } else if (used == 1) {
            /* Prefer the nearest eligible producer to avoid keeping the
             * packed fourth word live across unrelated computations. */
            for (unsigned n = count; n > 0; --n) {
               nir_tex_instr *color = rgb[n - 1];
               if (color->src[0].src.ssa != tex->src[0].src.ssa ||
                   color->can_speculate != tex->can_speculate)
                  continue;
               *rgb_slot = color->texture_index;
               *red_slot = tex->texture_index;
               *needs_opaque = nir_def_components_read(&color->def) & 8;
               ralloc_free(shader);
               return native_apply_channel_pair(source, *rgb_slot, *red_slot, *needs_opaque);
            }
         }
      }
   }
fail:
   ralloc_free(shader);
   return NULL;
}

static bool native_textures(nir_shader *shader, uint32_t *mask, uint32_t *arrays, uint32_t *gathers)
{
   /* Sampler declarations and lowered instructions can both contribute to
    * num_textures. Only the actual indexed bindings consume state slots.
    */
   const unsigned max_samplers = shader->info.stage == MESA_SHADER_COMPUTE ?
      PVR_NATIVE_COMPUTE_SAMPLERS : PVR_NATIVE_SAMPLERS;
   *mask = 0;
   *arrays = 0;
   *gathers = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            /* The state tracker supplies 2D views for external images.
             * Rectangle views use the same instruction with unnormalized
             * coordinates selected in their sampler descriptors.
             */
            if (tex->sampler_dim == GLSL_SAMPLER_DIM_RECT ||
                tex->sampler_dim == GLSL_SAMPLER_DIM_EXTERNAL)
               tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            bool fetch = tex->op == nir_texop_txf;
            bool size = tex->op == nir_texop_txs;
            bool levels = tex->op == nir_texop_query_levels;
            bool multisample = tex->sampler_dim == GLSL_SAMPLER_DIM_MS;
            bool buffer = tex->sampler_dim == GLSL_SAMPLER_DIM_BUF;
            if (buffer || multisample) {
               int dummy_lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
               if (dummy_lod >= 0) {
                  nir_src source = tex->src[dummy_lod].src;
                  if (!nir_src_is_const(source) || nir_src_as_uint(source))
                     return false;
                  nir_tex_instr_remove_src(tex, dummy_lod);
               }
            }
            /* nir_lower_tex gives a query of the level count a LOD it does not use. */
            if (levels) {
               int unused_lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
               if (unused_lod >= 0)
                  nir_tex_instr_remove_src(tex, unused_lod);
            }
            bool fetch_ms = tex->op == nir_texop_txf_ms;
            bool samples = tex->op == nir_texop_texture_samples;
            bool query = size || levels || samples;
            bool query_lod = tex->op == nir_texop_lod;
            bool lod = tex->op == nir_texop_txl || (fetch && !buffer) ||
                       (size && !multisample && !buffer);
            bool bias = tex->op == nir_texop_txb;
            bool gradients = tex->op == nir_texop_txd;
            bool gather = tex->op == nir_texop_tg4;
            int projector = nir_tex_instr_src_index(tex, nir_tex_src_projector);
            int comparator = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
            int offset = nir_tex_instr_src_index(tex, nir_tex_src_offset);
            unsigned coords = glsl_get_sampler_dim_coordinate_components(tex->sampler_dim);
            if ((tex->op != nir_texop_tex && !lod && !bias && !gradients && !query &&
                 !query_lod && !gather && !fetch_ms && !fetch) ||
                (buffer && !fetch && !size) ||
                (multisample && !fetch_ms && !size && !samples) ||
                (!multisample && (fetch_ms || samples)) ||
                (fetch_ms && nir_tex_instr_src_index(tex, nir_tex_src_ms_index) < 0) ||
                (gather && (projector >= 0 || tex->component > 3)) ||
                (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
                 tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
                 tex->sampler_dim != GLSL_SAMPLER_DIM_3D &&
                 tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE && !multisample && !buffer) ||
                (tex->is_array && (!multisample && tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
                                   tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
                                   tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)) ||
                tex->is_sparse || (!query && !query_lod && tex->is_shadow != (comparator >= 0)) ||
                (fetch && tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) ||
                ((query || query_lod) && (offset >= 0 || projector >= 0 || comparator >= 0)) ||
                tex->texture_index >= max_samplers || tex->sampler_index != tex->texture_index ||
                (!query && tex->coord_components != coords + (query_lod ? 0 : tex->is_array)) ||
                (tex->dest_type != nir_type_float32 && tex->dest_type != nir_type_int32 &&
                 tex->dest_type != nir_type_uint32) ||
                tex->num_srcs != (unsigned)!query + (lod || bias || fetch_ms) + 2 * gradients +
                                 (projector >= 0) + (comparator >= 0) + (offset >= 0) ||
                (!query && nir_tex_instr_src_index(tex, nir_tex_src_coord) < 0) ||
                (lod && nir_tex_instr_src_index(tex, nir_tex_src_lod) < 0) ||
                (bias && nir_tex_instr_src_index(tex, nir_tex_src_bias) < 0) ||
                (gradients && (nir_tex_instr_src_index(tex, nir_tex_src_ddx) < 0 ||
                               nir_tex_instr_src_index(tex, nir_tex_src_ddy) < 0)))
               return false;
            for (unsigned i = 0; i < tex->num_srcs; ++i) {
               if (nir_src_bit_size(tex->src[i].src) != 32)
                  return false;
            }
            *mask |= BITFIELD_BIT(tex->texture_index);
            if (tex->is_array || buffer)
               *arrays |= BITFIELD_BIT(tex->texture_index);
            if (gather || (tex->backend_flags & PCO_TEX_USE_LINEAR_SAMPLER))
               *gathers |= BITFIELD_BIT(tex->sampler_index);
         }
      }
   }
   return true;
}

struct native_shadow_ctx {
   const uint32_t *states;
   uint32_t *gathers;
};

static bool native_lower_shadow(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (!tex->is_shadow || nir_tex_instr_is_query(tex) ||
       (tex->backend_flags & PCO_TEX_SHADOW_PCF_MASK))
      return false;
   const struct native_shadow_ctx *ctx = data;
   const uint32_t *states = ctx ? ctx->states : NULL;
   uint32_t state = states ? states[tex->sampler_index] : 0;
   if ((state & PVR_NATIVE_SHADOW_FILTER_MASK) && ctx && ctx->gathers &&
       (tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
        tex->op == nir_texop_txd || tex->op == nir_texop_txl) &&
       (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
        tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
        tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)) {
      uint32_t flags = PCO_TEX_USE_LINEAR_SAMPLER |
                       ((state & 7u) << PCO_TEX_SHADOW_FUNC_SHIFT);
      if (state & PVR_NATIVE_SHADOW_FLOAT)
         flags |= PCO_TEX_SHADOW_PCF_FLOAT;
      if (state & PVR_NATIVE_SHADOW_MIN_LINEAR)
         flags |= PCO_TEX_SHADOW_PCF_MIN_LINEAR;
      if (state & PVR_NATIVE_SHADOW_MAG_LINEAR)
         flags |= PCO_TEX_SHADOW_PCF_MAG_LINEAR;
      if (state & PVR_NATIVE_SHADOW_MIP_LINEAR)
         flags |= PCO_TEX_SHADOW_PCF_MIP_LINEAR;
      if (state & PVR_NATIVE_SHADOW_MIPMAP)
         flags |= PCO_TEX_SHADOW_PCF_MIPMAP;
      if (state & PVR_NATIVE_SHADOW_LEGACY_CROSSOVER)
         flags |= PCO_TEX_SHADOW_PCF_LEGACY_CROSSOVER;
      tex->backend_flags |= flags;
      *ctx->gathers |= BITFIELD_BIT(tex->sampler_index);
      if (!tex->is_new_style_shadow) {
         b->cursor = nir_after_instr(instr);
         nir_def *scalar = nir_channel(b, &tex->def, 0);
         nir_def *channels[4];
         for (unsigned i = 0; i < 4; i++) {
            unsigned swizzle = (state >> (3 + i * 3)) & 7;
            channels[i] = swizzle < PIPE_SWIZZLE_0 ? scalar :
                          nir_imm_float(b, swizzle == PIPE_SWIZZLE_1);
         }
         nir_def_rewrite_uses_after(&tex->def, nir_vec(b, channels, 4));
      }
      return true;
   }
   int cmp = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   int proj = nir_tex_instr_src_index(tex, nir_tex_src_projector);
   b->cursor = nir_before_instr(instr);
   nir_def *ref = tex->src[cmp].src.ssa;
   if (proj >= 0)
      ref = nir_fdiv(b, ref, tex->src[proj].src.ssa);
   if (!(state & BITFIELD_BIT(15)))
      ref = nir_fsat(b, ref);

   nir_tex_instr *sample = nir_tex_instr_create(b->shader, tex->num_srcs - 1);
   sample->op = tex->op;
   sample->sampler_dim = tex->sampler_dim;
   sample->dest_type = tex->dest_type;
   sample->coord_components = tex->coord_components;
   sample->is_array = tex->is_array;
   sample->texture_index = tex->texture_index;
   sample->sampler_index = tex->sampler_index;
   sample->component = tex->component;
   for (unsigned i = 0, j = 0; i < tex->num_srcs; i++) {
      if (i != cmp) {
         sample->src[j].src_type = tex->src[i].src_type;
         sample->src[j++].src = nir_src_for_ssa(tex->src[i].src.ssa);
      }
   }
   nir_def_init(&sample->instr, &sample->def, 4, 32);
   nir_builder_instr_insert(b, &sample->instr);
   const bool gather = tex->op == nir_texop_tg4;
   nir_def *depth = gather ? &sample->def : nir_channel(b, &sample->def, 0);
   nir_def *pass;
   switch (state & 7) {
   case PIPE_FUNC_NEVER: pass = nir_imm_false(b); break;
   case PIPE_FUNC_LESS: pass = nir_flt(b, ref, depth); break;
   case PIPE_FUNC_EQUAL: pass = nir_feq(b, ref, depth); break;
   case PIPE_FUNC_LEQUAL: pass = nir_fge(b, depth, ref); break;
   case PIPE_FUNC_GREATER: pass = nir_flt(b, depth, ref); break;
   case PIPE_FUNC_NOTEQUAL: pass = nir_fneu(b, ref, depth); break;
   case PIPE_FUNC_GEQUAL: pass = nir_fge(b, ref, depth); break;
   default: pass = nir_imm_true(b); break;
   }
   nir_def *result = nir_b2f32(b, pass);
   if (gather && result->num_components == 1)
      result = nir_vec4(b, result, result, result, result);
   else if (!gather && !tex->is_new_style_shadow) {
      nir_def *channels[4];
      for (unsigned i = 0; i < 4; i++) {
         unsigned swizzle = (state >> (3 + i * 3)) & 7;
         channels[i] = swizzle < PIPE_SWIZZLE_0 ? result :
                       nir_imm_float(b, swizzle == PIPE_SWIZZLE_1);
      }
      result = nir_vec(b, channels, 4);
   }
   nir_def_replace(&tex->def, result);
   return true;
}

/* Move a relaxed vector sum through smooth interpolation, including sums
 * assembled from components in several packed varying slots. The shader
 * linker removes producer outputs no longer consumed by the fragment stage. */
static bool native_link_affine_components(nir_shader *vs, nir_shader *fs)
{
   nir_function_impl *vi = nir_shader_get_entrypoint(vs), *fi = nir_shader_get_entrypoint(fs);
   if (vs->info.has_transform_feedback_varyings || vs->info.float_controls_execution_mode ||
       fs->info.float_controls_execution_mode || !exec_list_is_singular(&vi->body) ||
       !exec_list_is_singular(&fi->body))
      return false;
   nir_foreach_instr(instr, nir_start_block(fi)) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *add = nir_instr_as_alu(instr);
      unsigned n = add->def.num_components;
      if ((add->op != nir_op_fadd && add->op != nir_op_fsub) ||
          nir_alu_instr_is_exact(add) || (add->fp_math_ctrl & ~nir_fp_preserve_inf) ||
          n < 2 || n > 4 || add->def.bit_size != 32)
         continue;
      nir_scalar values[2][4] = {0};
      unsigned precision = 0;
      bool valid = true;
      for (unsigned k = 0; valid && k < 2; k++) {
         for (unsigned c = 0; valid && c < n; c++) {
            nir_scalar src = nir_scalar_resolved(add->src[k].src.ssa, add->src[k].swizzle[c]);
            nir_instr *def = nir_def_instr(src.def);
            if (def->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(def)->intrinsic != nir_intrinsic_load_deref) {
               valid = false;
               break;
            }
            nir_deref_instr *d = nir_src_as_deref(nir_instr_as_intrinsic(def)->src[0]);
            if (d->deref_type != nir_deref_type_var || d->var->data.mode != nir_var_shader_in ||
                d->var->data.location < VARYING_SLOT_VAR0 || d->var->data.location_frac ||
                d->var->data.interpolation != INTERP_MODE_SMOOTH || d->var->data.invariant ||
                d->var->data.centroid || d->var->data.sample || d->var->data.patch ||
                d->var->data.per_primitive ||
                (precision && precision != d->var->data.precision)) {
               valid = false;
               break;
            }
            precision = d->var->data.precision;
            const nir_intrinsic_instr *store = pvr_native_filter_output(vs, d->var->data.location);
            if (!store || src.comp >= store->src[1].ssa->num_components ||
                nir_src_as_deref(store->src[0])->var->data.invariant) {
               valid = false;
               break;
            }
            values[k][c] = nir_get_scalar(store->src[1].ssa, src.comp);
         }
      }
      if (!valid)
         continue;
      unsigned slot = VARYING_SLOT_VAR0;
      uint64_t occupied = vs->info.outputs_written | fs->info.inputs_read;
      while (slot < MIN2(VARYING_SLOT_MAX, 64) && (occupied & BITFIELD64_BIT(slot)))
         ++slot;
      if (slot >= MIN2(VARYING_SLOT_MAX, 64))
         continue;
      const struct glsl_type *type = glsl_vector_type(GLSL_TYPE_FLOAT, n);
      nir_variable *out = nir_create_variable_with_location(vs, nir_var_shader_out, slot, type);
      nir_variable *in = nir_create_variable_with_location(fs, nir_var_shader_in, slot, type);
      out->data.interpolation = in->data.interpolation = INTERP_MODE_SMOOTH;
      out->data.precision = in->data.precision = precision;
      nir_builder v = nir_builder_at(nir_after_block_before_jump(nir_start_block(vi)));
      nir_def *channels[4];
      for (unsigned c = 0; c < n; c++) {
         nir_def *a = nir_channel(&v, values[0][c].def, values[0][c].comp);
         nir_def *b = nir_channel(&v, values[1][c].def, values[1][c].comp);
         channels[c] = add->op == nir_op_fsub ? nir_fsub(&v, a, b) : nir_fadd(&v, a, b);
      }
      nir_store_var(&v, out, nir_vec(&v, channels, n), BITFIELD_MASK(n));
      nir_builder f = nir_builder_at(nir_before_instr(instr));
      nir_def_replace(&add->def, nir_load_var(&f, in));
      nir_opt_dce(fs);
      nir_shader_gather_info(vs, vi);
      nir_shader_gather_info(fs, fi);
      return true;
   }
   return false;
}

static bool native_pixel_merge_safe(nir_shader *shader)
{
   if (shader->info.uses_wide_subgroup_intrinsics || shader->info.fs.require_full_quads ||
       shader->info.fs.needs_full_quad_helper_invocations)
      return false;
   if (!shader->info.fs.needs_coarse_quad_helper_invocations)
      return true;

   /* Ordinary samples are handled by the sampler-state check at draw time.
    * Explicit quad operations and helper-dependent code still need quads.
    */
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_QUADGROUP) ||
                nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_SUBGROUP) ||
                intr->intrinsic == nir_intrinsic_load_helper_invocation ||
                intr->intrinsic == nir_intrinsic_is_helper_invocation)
               return false;
         }
      }
   }
   return true;
}

struct native_texture_layout {
   unsigned base, array_base, compare_base, gather_base;
   uint32_t arrays, gathers;
   bool compute;
};

static bool lower_texture_state(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct native_texture_layout *layout = data;
   unsigned base = layout->base;
   unsigned slot = nir_intrinsic_has_desc_set(intr) ? nir_intrinsic_desc_set(intr) : 0;
   /* Storage images and PCO's point sampler use the descriptor-set layout. */
   const unsigned max_samplers = layout->compute ? PVR_NATIVE_COMPUTE_SAMPLERS : PVR_NATIVE_SAMPLERS;
   if (slot >= max_samplers ||
       (nir_intrinsic_has_binding(intr) && nir_intrinsic_binding(intr)))
      return false;
   bool gather = false;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_tex_meta_pco: {
      unsigned first = nir_intrinsic_component(intr);
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *components[PCO_IMAGE_META_COUNT];
      for (unsigned i = 0; i < intr->num_components; i++) {
         if ((first + i == PCO_IMAGE_META_LAYER_SIZE || first + i == PCO_IMAGE_META_BUFFER_ELEMS) &&
             (layout->arrays & BITFIELD_BIT(slot))) {
            unsigned rank = util_bitcount(layout->arrays & BITFIELD_MASK(slot));
            components[i] = nir_load_preamble(b, 1, 32, .base = layout->array_base + rank);
         } else if (layout->compute && first + i == PCO_IMAGE_META_PCK_INFO) {
            components[i] = nir_load_preamble(b, 1, 32, .base = layout->compare_base + 2 * slot + 1);
         } else {
            components[i] = nir_imm_int(b, 0);
         }
      }
      nir_def_replace(&intr->def, nir_vec(b, components, intr->num_components));
      return true;
   }
   case nir_intrinsic_load_smp_meta_pco:
      assert(layout->compute && intr->num_components == 1 &&
             nir_intrinsic_component(intr) == PCO_SAMPLER_META_COMPARE_OP);
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_load_preamble(b, 1, 32, .base = layout->compare_base + 2 * slot));
      return true;
   case nir_intrinsic_load_tex_state_pco:
      break;
   case nir_intrinsic_load_smp_state_pco:
      gather = nir_intrinsic_flags(intr);
      base += PVR_NATIVE_SAMPLER_SHARED - PVR_NATIVE_TEXTURE_SHARED;
      break;
   default:
      return false;
   }
   /* Gallium supplies the slot as an unpacked texture index. PCO's
    * descriptor lowering puts its low 16 bits in the set field.
    */
   assert(!nir_intrinsic_binding(intr));
   if (gather) {
      assert(layout->gathers & BITFIELD_BIT(slot));
      unsigned rank = util_bitcount(layout->gathers & BITFIELD_MASK(slot));
      base = layout->gather_base + rank * PVR_NATIVE_SAMPLER_STATE_DWORDS;
   } else {
      base += slot * PVR_NATIVE_TEXTURE_STATE_DWORDS;
   }
   b->cursor = nir_before_instr(&intr->instr);
   unsigned first = nir_intrinsic_component(intr);
   nir_def *load = nir_load_preamble(b, intr->num_components, 32, .base = base + first);
   nir_def_replace(&intr->def, load);
   return true;
}

static bool native_trim_sample(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_smp_pco)
      return false;
   unsigned components = util_last_bit(nir_def_components_read(&intr->def));
   if (!components || components == intr->def.num_components)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *sample = nir_smp_pco(b, components, intr->src[0].ssa, intr->src[1].ssa, intr->src[2].ssa,
                                 .smp_flags_pco = nir_intrinsic_smp_flags_pco(intr),
                                 .range = nir_intrinsic_range(intr));
   nir_def_replace(&intr->def, nir_pad_vector(b, sample, intr->def.num_components));
   return true;
}

/* Encode the normalized descriptor's result range for NIR's arithmetic
 * passes. The redundant clamp is dropped after optimization.
 */
static bool native_bound_normalized_sample(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_smp_pco || intr->def.bit_size != 32)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def_rewrite_uses_after(&intr->def, nir_fsat(b, &intr->def));
   return true;
}

static bool native_positive_constant(nir_scalar value)
{
   if (!nir_scalar_is_const(value))
      return false;
   double number = nir_scalar_as_float(value);
   return isfinite(number) && number > 0.0;
}

/* A normalized sample has a nonnegative value with an unsigned zero.
 * A piecewise function with y = k*x around zero, for finite positive k,
 * already returns +0 there. The outer greater-than-zero guard is redundant.
 */
static bool native_fold_sample_zero_guard(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_bcsel || alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;

   nir_scalar select = nir_get_scalar(&alu->def, 0);
   nir_scalar guard = nir_scalar_chase_alu_src(select, 0);
   nir_scalar curve = nir_scalar_chase_alu_src(select, 1);
   if (!nir_scalar_is_zero(nir_scalar_chase_alu_src(select, 2)) ||
       !nir_scalar_is_alu(guard) || nir_scalar_alu_op(guard) != nir_op_flt ||
       !nir_scalar_is_zero(nir_scalar_chase_alu_src(guard, 0)) ||
       !nir_scalar_is_alu(curve) || nir_scalar_alu_op(curve) != nir_op_bcsel)
      return false;

   nir_scalar value = nir_scalar_chase_alu_src(guard, 1);
   if (!nir_scalar_is_alu(value) || nir_scalar_alu_op(value) != nir_op_fsat)
      return false;
   nir_scalar sample = nir_scalar_chase_alu_src(value, 0);
   if (!nir_scalar_is_intrinsic(sample) || nir_scalar_intrinsic_op(sample) != nir_intrinsic_smp_pco)
      return false;

   nir_scalar threshold = nir_scalar_chase_alu_src(curve, 0);
   nir_scalar linear = nir_scalar_chase_alu_src(curve, 1);
   if (!nir_scalar_is_alu(threshold) || nir_scalar_alu_op(threshold) != nir_op_flt ||
       !nir_scalar_equal(nir_scalar_chase_alu_src(threshold, 0), value) ||
       !native_positive_constant(nir_scalar_chase_alu_src(threshold, 1)) ||
       !nir_scalar_is_alu(linear) || nir_scalar_alu_op(linear) != nir_op_fmul)
      return false;
   nir_scalar a = nir_scalar_chase_alu_src(linear, 0);
   nir_scalar c = nir_scalar_chase_alu_src(linear, 1);
   if (!((nir_scalar_equal(a, value) && native_positive_constant(c)) ||
         (nir_scalar_equal(c, value) && native_positive_constant(a))))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_channel(b, curve.def, curve.comp));
   return true;
}

static bool native_scalar_op(nir_scalar value, nir_op op)
{
   return nir_scalar_is_alu(value) && nir_scalar_alu_op(value) == op;
}

static bool native_float_in_range(nir_scalar value, float lo, float hi)
{
   if (!nir_scalar_is_const(value))
      return false;
   double number = nir_scalar_as_float(value);
   return number >= lo && number <= hi;
}

static bool native_open_positive_power(nir_scalar value, nir_scalar *base,
                                       float *exponent)
{
   if (!native_scalar_op(value, nir_op_fexp2) ||
       nir_alu_instr_is_exact(nir_instr_as_alu(nir_def_instr(value.def))))
      return false;

   nir_scalar product = nir_scalar_chase_alu_src(value, 0);
   if (!native_scalar_op(product, nir_op_fmul) ||
       nir_alu_instr_is_exact(nir_instr_as_alu(nir_def_instr(product.def))))
      return false;

   nir_scalar logarithm = nir_scalar_chase_alu_src(product, 0);
   nir_scalar scale = nir_scalar_chase_alu_src(product, 1);
   if (nir_scalar_is_const(logarithm))
      SWAP(logarithm, scale);
   if (!native_scalar_op(logarithm, nir_op_flog2) ||
       nir_alu_instr_is_exact(nir_instr_as_alu(nir_def_instr(logarithm.def))) ||
       !native_float_in_range(scale, 0.25f, 4.0f))
      return false;

   *base = nir_scalar_chase_alu_src(logarithm, 0);
   *exponent = nir_scalar_as_float(scale);
   return true;
}

static bool native_match_scaled_sample(nir_scalar value, nir_scalar input,
                                       float minimum, float maximum)
{
   if (!native_scalar_op(value, nir_op_fmul))
      return false;
   nir_scalar sample = nir_scalar_chase_alu_src(value, 0);
   nir_scalar factor = nir_scalar_chase_alu_src(value, 1);
   if (nir_scalar_is_const(sample))
      SWAP(sample, factor);
   return nir_scalar_equal(sample, input) &&
          native_float_in_range(factor, minimum, maximum);
}

/* PCK with U8888 scaling implements packUnorm4x8's own [0, 1] clamp.
 * Under f16_unorm8_outputs, lower_pfo_store emits fsat -> vec2 -> pack_pco(F16)
 * feeding hardware PBE F16->UNORM8 conversion.
 * A scalar may pass through fsat/vec/mov on the way to the pack.
 */
static bool native_consumed_by_unorm8_pack(const nir_def *value, bool follow_vec,
                                           bool f16_unorm8)
{
   if (nir_def_used_by_if(value))
      return false;

   nir_foreach_use(use, value) {
      nir_instr *consumer = nir_src_parent_instr(use);
      if (consumer->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(consumer);
         if (intr->intrinsic != nir_intrinsic_pack_pco)
            return false;
         enum pipe_format fmt = nir_intrinsic_format(intr);
         bool u8_pack = util_format_is_rgba8_variant(util_format_description(fmt)) &&
                        util_format_is_unorm(fmt);
         bool f16_pack = f16_unorm8 && fmt == PIPE_FORMAT_R16G16B16A16_FLOAT;
         if (!u8_pack && !f16_pack)
            return false;
      } else if (follow_vec && consumer->type == nir_instr_type_alu) {
         nir_alu_instr *vec = nir_instr_as_alu(consumer);
         if (f16_unorm8 && vec->op == nir_op_fsat) {
            if (!native_consumed_by_unorm8_pack(&vec->def, true, f16_unorm8))
               return false;
         } else if (!nir_op_is_vec_or_mov(vec->op) ||
                    !native_consumed_by_unorm8_pack(&vec->def, f16_unorm8, f16_unorm8)) {
            return false;
         }
      } else {
         return false;
      }
   }
   return true;
}

static bool native_is_nonneg_scalar(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      double v = nir_scalar_as_float(s);
      return isfinite(v) && v >= 0.0;
   }
   if (!nir_scalar_is_alu(s))
      return false;
   nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_fsat:
   case nir_op_fabs:
   case nir_op_fexp2:
   case nir_op_fsqrt:
      return true;
   default:
      break;
   }
   if (!depth)
      return false;
   switch (op) {
   case nir_op_fmul:
   case nir_op_fadd:
      return native_is_nonneg_scalar(nir_scalar_chase_alu_src(s, 0), depth - 1) &&
             native_is_nonneg_scalar(nir_scalar_chase_alu_src(s, 1), depth - 1);
   case nir_op_ffma:
      return native_is_nonneg_scalar(nir_scalar_chase_alu_src(s, 0), depth - 1) &&
             native_is_nonneg_scalar(nir_scalar_chase_alu_src(s, 1), depth - 1) &&
             native_is_nonneg_scalar(nir_scalar_chase_alu_src(s, 2), depth - 1);
   case nir_op_fmax:
      return native_is_nonneg_scalar(nir_scalar_chase_alu_src(s, 0), depth - 1) ||
             native_is_nonneg_scalar(nir_scalar_chase_alu_src(s, 1), depth - 1);
   case nir_op_bcsel:
      return native_is_nonneg_scalar(nir_scalar_chase_alu_src(s, 1), depth - 1) &&
             native_is_nonneg_scalar(nir_scalar_chase_alu_src(s, 2), depth - 1);
   default:
      return false;
   }
}

/* Simplify fabs(v) and fsign(v) * expr when v is proven nonnegative. */
static bool native_fold_nonneg_fsign(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
       nir_alu_instr_is_exact(alu))
      return false;

   if (alu->op == nir_op_fabs) {
      nir_scalar v = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
      if (!native_is_nonneg_scalar(v, 6))
         return false;
      b->cursor = nir_before_instr(&alu->instr);
      nir_def_replace(&alu->def, nir_channel(b, v.def, v.comp));
      return true;
   }

   if (alu->op != nir_op_fmul)
      return false;

   nir_scalar s0 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);
   nir_scalar v, expr;
   if (native_scalar_op(s0, nir_op_fsign)) {
      v = nir_scalar_chase_alu_src(s0, 0);
      expr = s1;
   } else if (native_scalar_op(s1, nir_op_fsign)) {
      v = nir_scalar_chase_alu_src(s1, 0);
      expr = s0;
   } else {
      return false;
   }

   if (!native_is_nonneg_scalar(v, 6))
      return false;

   /* Case 1: expr is a piecewise curve returning k * v (k > 0) for v < t (t > 0).
    * At v == 0, expr == 0, so fsign(v) * expr == expr identically for all v >= 0. */
   if (native_scalar_op(expr, nir_op_bcsel)) {
      nir_scalar cond = nir_scalar_chase_alu_src(expr, 0);
      nir_scalar arm1 = nir_scalar_chase_alu_src(expr, 1);
      nir_scalar arm2 = nir_scalar_chase_alu_src(expr, 2);
      nir_scalar lo = {0};
      bool matched = false;
      if (native_scalar_op(cond, nir_op_flt) &&
          nir_scalar_equal(nir_scalar_chase_alu_src(cond, 0), v) &&
          native_positive_constant(nir_scalar_chase_alu_src(cond, 1))) {
         lo = arm1;
         matched = true;
      } else if (native_scalar_op(cond, nir_op_fge) &&
                 nir_scalar_equal(nir_scalar_chase_alu_src(cond, 0), v) &&
                 native_positive_constant(nir_scalar_chase_alu_src(cond, 1))) {
         lo = arm2;
         matched = true;
      }
      if (matched && native_scalar_op(lo, nir_op_fmul)) {
         nir_scalar a = nir_scalar_chase_alu_src(lo, 0);
         nir_scalar c = nir_scalar_chase_alu_src(lo, 1);
         if ((nir_scalar_equal(a, v) && native_positive_constant(c)) ||
             (nir_scalar_equal(c, v) && native_positive_constant(a))) {
            b->cursor = nir_before_instr(&alu->instr);
            nir_def_replace(&alu->def, nir_channel(b, expr.def, expr.comp));
            return true;
         }
      }
   }

   /* Case 2: expr is a positive power of v: fsign(v) * pow(v, e) == (0 < v ? pow(v, e) : 0). */
   nir_scalar pw_base;
   float pw_exp;
   if (native_open_positive_power(expr, &pw_base, &pw_exp) &&
       nir_scalar_equal(pw_base, v)) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *zero = nir_imm_float(b, 0.0f);
      nir_def *v_def = nir_channel(b, v.def, v.comp);
      nir_def *e_def = nir_channel(b, expr.def, expr.comp);
      nir_def_replace(&alu->def, nir_bcsel(b, nir_flt(b, zero, v_def), e_def, zero));
      return true;
   }

   return false;
}

static double native_eval_piecewise_power(double x, double t, double k, double a, double c,
                                          double inner_exp, double outer_exp)
{
   double y = x < t ? k * x : pow(a * x + c, inner_exp);
   return y > 0.0 ? pow(y, outer_exp) : 0.0;
}

/* Fit a 7-op/channel zero-SFU branchless mixed 2-hinge approximation on [0, 1]:
 *   y = x*(c0 + c1*x) + c2*h1 + h2*(c3 + c4*h2)
 * where h1 = sat(s1 * x), h2 = sat(s2 * x) with scales derived from t.
 * Uses 1 fewer op per channel than quad-2hinge (21 vs 24 ALU ops for RGB),
 * verified in FP32 to < 0.00195 (< 0.50 LSB) across uniform and near-zero grids. */
static bool native_fit_piecewise_hinge7_poly(double t, double k, double a, double c,
                                             double inner_exp, double outer_exp,
                                             float out_scales[2], float out_coef[5])
{
   if (!(t > 1e-4 && t < 0.5))
      return false;
   if (fabs(native_eval_piecewise_power(0.0, t, k, a, c, inner_exp, outer_exp)) > 1e-6)
      return false;

   const double s1 = 72.0 / t;
   const double s2 = 2.0 / t;
   const unsigned N = 129;
   double xs[129], ys[129], w[129];
   const double split = fmin(2.0 * t, 0.5);
   for (unsigned i = 0; i < N; i++) {
      if (i < 65) {
         double u = (double)i / 64.0;
         xs[i] = split * u * u;
      } else {
         double u = 0.5 - 0.5 * cos(M_PI * (double)(i - 64) / 64.0);
         xs[i] = split + (1.0 - split) * u;
      }
      ys[i] = native_eval_piecewise_power(xs[i], t, k, a, c, inner_exp, outer_exp);
      if (!isfinite(ys[i]))
         return false;
      w[i] = 1.0;
   }

   double best_err = 1e9;
   double best_coef[5] = {0};
   for (unsigned iter = 0; iter < 18; iter++) {
      double A[5][5] = {{0}}, rhs[5] = {0};
      for (unsigned idx = 0; idx < N; idx++) {
         double x = xs[idx], y = ys[idx], wi = w[idx];
         double h1 = fmin(1.0, s1 * x);
         double h2 = fmin(1.0, s2 * x);
         double p[5] = { x, x * x, h1, h2, h2 * h2 };
         for (unsigned r = 0; r < 5; r++) {
            rhs[r] += wi * p[r] * y;
            for (unsigned col = 0; col < 5; col++)
               A[r][col] += wi * p[r] * p[col];
         }
      }
      for (unsigned i = 0; i < 5; i++) {
         unsigned piv = i;
         for (unsigned r = i + 1; r < 5; r++)
            if (fabs(A[r][i]) > fabs(A[piv][i]))
               piv = r;
         if (fabs(A[piv][i]) < 1e-14)
            return false;
         if (piv != i) {
            for (unsigned j = i; j < 5; j++)
               SWAP(A[i][j], A[piv][j]);
            SWAP(rhs[i], rhs[piv]);
         }
         for (unsigned r = i + 1; r < 5; r++) {
            double f = A[r][i] / A[i][i];
            for (unsigned j = i; j < 5; j++)
               A[r][j] -= f * A[i][j];
            rhs[r] -= f * rhs[i];
         }
      }
      double coef[5];
      for (int i = 4; i >= 0; i--) {
         double s = rhs[i];
         for (unsigned j = i + 1; j < 5; j++)
            s -= A[i][j] * coef[j];
         coef[i] = s / A[i][i];
         if (!isfinite(coef[i]))
            return false;
      }
      double max_e = 0.0;
      for (unsigned idx = 0; idx < N; idx++) {
         double x = xs[idx];
         double h1 = fmin(1.0, s1 * x);
         double h2 = fmin(1.0, s2 * x);
         double v = x * (coef[0] + coef[1] * x) + coef[2] * h1 +
                    h2 * (coef[3] + coef[4] * h2);
         double err = fabs(v - ys[idx]);
         if (err > max_e)
            max_e = err;
         w[idx] = pow(fmax(err, 1e-6), 1.5);
      }
      if (max_e < best_err) {
         best_err = max_e;
         memcpy(best_coef, coef, sizeof(best_coef));
      }
   }

   out_scales[0] = (float)s1;
   out_scales[1] = (float)s2;
   for (unsigned j = 0; j < 5; j++)
      out_coef[j] = (float)best_coef[j];

   for (unsigned i = 0; i <= 512 + 256; i++) {
      double xd = i <= 512 ? (double)i / 512.0 : (double)(i - 512) / 5120.0;
      float xf = (float)xd;
      float h1 = CLAMP(out_scales[0] * xf, 0.0f, 1.0f);
      float h2 = CLAMP(out_scales[1] * xf, 0.0f, 1.0f);
      float p = fmaf(out_coef[1], xf, out_coef[0]);
      float q2 = fmaf(out_coef[4], h2, out_coef[3]);
      float acc = fmaf(out_coef[2], h1, xf * p);
      float yf = CLAMP(fmaf(h2, q2, acc), 0.0f, 1.0f);
      double ref = native_eval_piecewise_power(xd, t, k, a, c, inner_exp, outer_exp);
      if (!isfinite(yf) || fabs((double)yf - ref) >= 0.00195)
         return false;
      if (i == 0 || i == 512) {
         if (lroundf(yf * 255.0f) != lround(CLAMP(ref, 0.0, 1.0) * 255.0))
            return false;
      }
   }
   return true;
}

/* Fit a zero-SFU branchless quadratic 2-hinge approximation on [0, 1]:
 *   y = x*(c0 + c1*x) + h1*(c2 + c3*h1) + h2*(c4 + c5*h2)
 * where h1 = sat(s1 * x), h2 = sat(s2 * x) with scales derived from t.
 * Uses only dual-issuable fmul.sat and fmad with zero SFU/branch ops and
 * exact 0 at x=0, verified in FP32 to < 0.0020 (< 0.51 LSB) and exact UNORM8
 * rounding at 0 and 1. */
static bool native_fit_piecewise_hinge_poly(double t, double k, double a, double c,
                                            double inner_exp, double outer_exp,
                                            float out_scales[2], float out_coef[6])
{
   if (!(t > 1e-4 && t < 0.5))
      return false;
   if (fabs(native_eval_piecewise_power(0.0, t, k, a, c, inner_exp, outer_exp)) > 1e-6)
      return false;

   const double s1 = 28.0 / t;
   const double s2 = 2.0 / t;
   const unsigned N = 129;
   double xs[129], ys[129], w[129];
   const double split = fmin(2.0 * t, 0.5);
   for (unsigned i = 0; i < N; i++) {
      if (i < 65) {
         double u = (double)i / 64.0;
         xs[i] = split * u * u;
      } else {
         double u = 0.5 - 0.5 * cos(M_PI * (double)(i - 64) / 64.0);
         xs[i] = split + (1.0 - split) * u;
      }
      ys[i] = native_eval_piecewise_power(xs[i], t, k, a, c, inner_exp, outer_exp);
      if (!isfinite(ys[i]))
         return false;
      w[i] = 1.0;
   }

   double best_err = 1e9;
   double best_coef[6] = {0};
   for (unsigned iter = 0; iter < 18; iter++) {
      double A[6][6] = {{0}}, rhs[6] = {0};
      for (unsigned idx = 0; idx < N; idx++) {
         double x = xs[idx], y = ys[idx], wi = w[idx];
         double h1 = fmin(1.0, s1 * x);
         double h2 = fmin(1.0, s2 * x);
         double p[6] = { x, x * x, h1, h1 * h1, h2, h2 * h2 };
         for (unsigned r = 0; r < 6; r++) {
            rhs[r] += wi * p[r] * y;
            for (unsigned col = 0; col < 6; col++)
               A[r][col] += wi * p[r] * p[col];
         }
      }
      for (unsigned i = 0; i < 6; i++) {
         unsigned piv = i;
         for (unsigned r = i + 1; r < 6; r++)
            if (fabs(A[r][i]) > fabs(A[piv][i]))
               piv = r;
         if (fabs(A[piv][i]) < 1e-14)
            return false;
         if (piv != i) {
            for (unsigned j = i; j < 6; j++)
               SWAP(A[i][j], A[piv][j]);
            SWAP(rhs[i], rhs[piv]);
         }
         for (unsigned r = i + 1; r < 6; r++) {
            double f = A[r][i] / A[i][i];
            for (unsigned j = i; j < 6; j++)
               A[r][j] -= f * A[i][j];
            rhs[r] -= f * rhs[i];
         }
      }
      double coef[6];
      for (int i = 5; i >= 0; i--) {
         double s = rhs[i];
         for (unsigned j = i + 1; j < 6; j++)
            s -= A[i][j] * coef[j];
         coef[i] = s / A[i][i];
         if (!isfinite(coef[i]))
            return false;
      }
      double max_e = 0.0;
      for (unsigned idx = 0; idx < N; idx++) {
         double x = xs[idx];
         double h1 = fmin(1.0, s1 * x);
         double h2 = fmin(1.0, s2 * x);
         double v = x * (coef[0] + coef[1] * x) +
                    h1 * (coef[2] + coef[3] * h1) +
                    h2 * (coef[4] + coef[5] * h2);
         double err = fabs(v - ys[idx]);
         if (err > max_e)
            max_e = err;
         w[idx] = pow(fmax(err, 1e-6), 1.5);
      }
      if (max_e < best_err) {
         best_err = max_e;
         memcpy(best_coef, coef, sizeof(best_coef));
      }
   }

   out_scales[0] = (float)s1;
   out_scales[1] = (float)s2;
   for (unsigned j = 0; j < 6; j++)
      out_coef[j] = (float)best_coef[j];

   for (unsigned i = 0; i <= 512; i++) {
      double xd = (double)i / 512.0;
      float xf = (float)xd;
      float h1 = CLAMP(out_scales[0] * xf, 0.0f, 1.0f);
      float h2 = CLAMP(out_scales[1] * xf, 0.0f, 1.0f);
      float p = fmaf(out_coef[1], xf, out_coef[0]);
      float q1 = fmaf(out_coef[3], h1, out_coef[2]);
      float q2 = fmaf(out_coef[5], h2, out_coef[4]);
      float acc = fmaf(h1, q1, xf * p);
      float yf = CLAMP(fmaf(h2, q2, acc), 0.0f, 1.0f);
      double ref = native_eval_piecewise_power(xd, t, k, a, c, inner_exp, outer_exp);
      if (!isfinite(yf) || fabs((double)yf - ref) >= 0.00198)
         return false;
      if (i == 0 || i == 512) {
         if (lroundf(yf * 255.0f) != lround(CLAMP(ref, 0.0, 1.0) * 255.0))
            return false;
      }
   }
   return true;
}

/* Fit a degree-2 quadratic c0 + x*(c1 + c2*x) on [tmin, 1] (for the smallest
 * candidate tmin <= t achieving < 0.00195 error and exact UNORM8 at 1.0) paired
 * with a verified hinge-poly delta correction for rare dark warps (min < tmin).
 * Writing the slow path as a delta added to hi_sat keeps hi_sat live on both
 * arms so nir_opt_sink preserves an empty else block for hardware br.allinst. */
static bool native_fit_piecewise_deg2_branch(double t, double k, double a, double c,
                                             double inner_exp, double outer_exp,
                                             float *out_tmin, float out_deg2[3],
                                             float out_scales[2], float out_hinge[6])
{
   if (!native_fit_piecewise_hinge_poly(t, k, a, c, inner_exp, outer_exp, out_scales, out_hinge))
      return false;

   const double tmin_cands[3] = { 0.020, 0.025, t };
   for (unsigned ci = 0; ci < ARRAY_SIZE(tmin_cands); ci++) {
      double tmin = tmin_cands[ci];
      if (tmin > t + 1e-9 || tmin <= 1e-4 || tmin >= 0.25)
         continue;
      const unsigned N = 129;
      double xs[129], ys[129], w[129];
      for (unsigned i = 0; i < N; i++) {
         double u = 0.5 - 0.5 * cos(M_PI * (double)i / (double)(N - 1));
         xs[i] = tmin + (1.0 - tmin) * u;
         ys[i] = native_eval_piecewise_power(xs[i], t, k, a, c, inner_exp, outer_exp);
         if (!isfinite(ys[i]))
            return false;
         w[i] = 1.0;
      }

      double best_err = 1e9;
      double best_coef[3] = {0};
      for (unsigned iter = 0; iter < 24; iter++) {
         double A[3][3] = {{0}}, rhs[3] = {0};
         for (unsigned idx = 0; idx < N; idx++) {
            double x = xs[idx], y = ys[idx], wi = w[idx];
            double p[3] = { 1.0, x, x * x };
            for (unsigned r = 0; r < 3; r++) {
               rhs[r] += wi * p[r] * y;
               for (unsigned col = 0; col < 3; col++)
                  A[r][col] += wi * p[r] * p[col];
            }
         }
         bool ok = true;
         for (unsigned i = 0; i < 3; i++) {
            unsigned piv = i;
            for (unsigned r = i + 1; r < 3; r++)
               if (fabs(A[r][i]) > fabs(A[piv][i]))
                  piv = r;
            if (fabs(A[piv][i]) < 1e-14) {
               ok = false;
               break;
            }
            if (piv != i) {
               for (unsigned j = i; j < 3; j++)
                  SWAP(A[i][j], A[piv][j]);
               SWAP(rhs[i], rhs[piv]);
            }
            for (unsigned r = i + 1; r < 3; r++) {
               double f = A[r][i] / A[i][i];
               for (unsigned j = i; j < 3; j++)
                  A[r][j] -= f * A[i][j];
               rhs[r] -= f * rhs[i];
            }
         }
         if (!ok)
            break;
         double coef[3];
         for (int i = 2; i >= 0; i--) {
            double s = rhs[i];
            for (unsigned j = i + 1; j < 3; j++)
               s -= A[i][j] * coef[j];
            coef[i] = s / A[i][i];
            if (!isfinite(coef[i])) {
               ok = false;
               break;
            }
         }
         if (!ok)
            break;
         double max_e = 0.0;
         for (unsigned idx = 0; idx < N; idx++) {
            double x = xs[idx];
            double v = coef[0] + x * (coef[1] + coef[2] * x);
            double err = fabs(v - ys[idx]);
            if (err > max_e)
               max_e = err;
            w[idx] = pow(fmax(err, 1e-6), 1.5);
         }
         if (max_e < best_err) {
            best_err = max_e;
            memcpy(best_coef, coef, sizeof(best_coef));
         }
      }

      float d0 = (float)best_coef[0], d1 = (float)best_coef[1], d2 = (float)best_coef[2];
      float dh0 = out_hinge[0] - d1, dh1 = out_hinge[1] - d2;
      bool valid = isfinite(d0) && isfinite(d1) && isfinite(d2);
      /* Verify fast path on [tmin, 1] and delta slow path on full [0, 1]. */
      for (unsigned i = 0; valid && i <= 512; i++) {
         double xd = tmin + (1.0 - tmin) * ((double)i / 512.0);
         float xf = (float)xd;
         float yf = CLAMP(fmaf(xf, fmaf(d2, xf, d1), d0), 0.0f, 1.0f);
         double ref = native_eval_piecewise_power(xd, t, k, a, c, inner_exp, outer_exp);
         if (!isfinite(yf) || fabs((double)yf - ref) >= 0.00195)
            valid = false;
         if (i == 512 && lroundf(yf * 255.0f) != lround(CLAMP(ref, 0.0, 1.0) * 255.0))
            valid = false;
      }
      for (unsigned i = 0; valid && i <= 512; i++) {
         double xd = (double)i / 512.0;
         float xf = (float)xd;
         float hi = CLAMP(fmaf(xf, fmaf(d2, xf, d1), d0), 0.0f, 1.0f);
         float h1 = CLAMP(out_scales[0] * xf, 0.0f, 1.0f);
         float h2 = CLAMP(out_scales[1] * xf, 0.0f, 1.0f);
         float p = fmaf(dh1, xf, dh0);
         float q1 = fmaf(out_hinge[3], h1, out_hinge[2]);
         float q2 = fmaf(out_hinge[5], h2, out_hinge[4]);
         float delta = fmaf(h2, q2, fmaf(h1, q1, fmaf(xf, p, -d0)));
         float yf = CLAMP(hi + delta, 0.0f, 1.0f);
         double ref = native_eval_piecewise_power(xd, t, k, a, c, inner_exp, outer_exp);
         if (!isfinite(yf) || fabs((double)yf - ref) >= 0.00198)
            valid = false;
         if ((i == 0 || i == 512) &&
             lroundf(yf * 255.0f) != lround(CLAMP(ref, 0.0, 1.0) * 255.0))
            valid = false;
      }
      if (valid) {
         *out_tmin = (float)tmin;
         out_deg2[0] = d0;
         out_deg2[1] = d1;
         out_deg2[2] = d2;
         return true;
      }
   }
   return false;
}

/* Fit a branchless degree-5 Chebyshev polynomial in u = sqrt(x) over [0, 1]
 * and verify worst-case FP32 error < 0.0018 (< 0.46 LSB) using u = sqrt(x + eps)
 * plus exact UNORM8 rounding at the 0 and 1 endpoints. */
static bool native_fit_piecewise_sqrt_poly(double t, double k, double a, double c,
                                           double inner_exp, double outer_exp,
                                           float out_coef[6])
{
   const unsigned n = 6;
   double A[6][6], rhs[6];
   for (unsigned i = 0; i < n; i++) {
      double u = 0.5 + 0.5 * cos(M_PI * (i + 0.5) / (double)n);
      double x = u * u;
      rhs[i] = native_eval_piecewise_power(x, t, k, a, c, inner_exp, outer_exp);
      if (!isfinite(rhs[i]))
         return false;
      double p = 1.0;
      for (unsigned j = 0; j < n; j++) {
         A[i][j] = p;
         p *= u;
      }
   }
   for (unsigned i = 0; i < n; i++) {
      unsigned piv = i;
      for (unsigned r = i + 1; r < n; r++)
         if (fabs(A[r][i]) > fabs(A[piv][i]))
            piv = r;
      if (fabs(A[piv][i]) < 1e-12)
         return false;
      if (piv != i) {
         for (unsigned j = i; j < n; j++)
            SWAP(A[i][j], A[piv][j]);
         SWAP(rhs[i], rhs[piv]);
      }
      for (unsigned r = i + 1; r < n; r++) {
         double f = A[r][i] / A[i][i];
         for (unsigned j = i; j < n; j++)
            A[r][j] -= f * A[i][j];
         rhs[r] -= f * rhs[i];
      }
   }
   double coef[6];
   for (int i = (int)n - 1; i >= 0; i--) {
      double s = rhs[i];
      for (unsigned j = i + 1; j < n; j++)
         s -= A[i][j] * coef[j];
      coef[i] = s / A[i][i];
      if (!isfinite(coef[i]))
         return false;
      out_coef[i] = (float)coef[i];
   }

   for (unsigned i = 0; i <= 512; i++) {
      double xd = (double)i / 512.0;
      float xf = (float)xd;
      float xs = xf + 1e-6f;
      float uf = xs * (1.0f / sqrtf(xs));
      float yf = out_coef[5];
      for (int j = 4; j >= 0; j--)
         yf = fmaf(uf, yf, out_coef[j]);
      double ref = native_eval_piecewise_power(xd, t, k, a, c, inner_exp, outer_exp);
      if (!isfinite(yf) || fabs((double)yf - ref) >= 0.0018)
         return false;
      if (i == 0 || i == 512) {
         float cl = yf < 0.0f ? 0.0f : (yf > 1.0f ? 1.0f : yf);
         if (lroundf(cl * 255.0f) != lround(CLAMP(ref, 0.0, 1.0) * 255.0))
            return false;
      }
   }
   return true;
}

/* Fit a degree-4 Chebyshev polynomial to g(x) = (a*x + c)^exp on [t, 1] and
 * verify worst-case FP32 Horner error against double reference across 257 points. */
static bool native_fit_piecewise_high_poly(double t, double a, double c, double exp,
                                           float out_coef[5])
{
   const unsigned n = 5;
   double A[5][5], rhs[5];
   const double mid = 0.5 * (t + 1.0);
   const double half = 0.5 * (1.0 - t);
   for (unsigned i = 0; i < n; i++) {
      double x = mid + half * cos(M_PI * (i + 0.5) / (double)n);
      double base = a * x + c;
      if (!(base > 0.0))
         return false;
      rhs[i] = pow(base, exp);
      if (!isfinite(rhs[i]))
         return false;
      double p = 1.0;
      for (unsigned j = 0; j < n; j++) {
         A[i][j] = p;
         p *= x;
      }
   }
   for (unsigned i = 0; i < n; i++) {
      unsigned piv = i;
      for (unsigned r = i + 1; r < n; r++)
         if (fabs(A[r][i]) > fabs(A[piv][i]))
            piv = r;
      if (fabs(A[piv][i]) < 1e-12)
         return false;
      if (piv != i) {
         for (unsigned j = i; j < n; j++)
            SWAP(A[i][j], A[piv][j]);
         SWAP(rhs[i], rhs[piv]);
      }
      for (unsigned r = i + 1; r < n; r++) {
         double f = A[r][i] / A[i][i];
         for (unsigned j = i; j < n; j++)
            A[r][j] -= f * A[i][j];
         rhs[r] -= f * rhs[i];
      }
   }
   double coef[5];
   for (int i = (int)n - 1; i >= 0; i--) {
      double s = rhs[i];
      for (unsigned j = i + 1; j < n; j++)
         s -= A[i][j] * coef[j];
      coef[i] = s / A[i][i];
      if (!isfinite(coef[i]))
         return false;
      out_coef[i] = (float)coef[i];
   }
   for (unsigned i = 0; i <= 256; i++) {
      double xd = t + (1.0 - t) * ((double)i / 256.0);
      float xf = (float)xd;
      float yf = fmaf(xf, fmaf(xf, fmaf(xf, fmaf(xf, out_coef[4], out_coef[3]),
                                        out_coef[2]), out_coef[1]), out_coef[0]);
      double ref = pow(a * xd + c, exp);
      if (!isfinite(yf) || fabs((double)yf - ref) >= 0.00035)
         return false;
   }
   return true;
}

struct native_piecewise_power_match {
   nir_alu_instr *root;
   nir_scalar input, condition, low, high;
   double t, k, a, c;
   float inner_exp, outer_exp;
   bool invert_cond;
   bool has_outer_sat;
};

static bool native_match_piecewise_power(nir_alu_instr *alu, bool f16_unorm8,
                                         struct native_piecewise_power_match *out)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
       nir_alu_instr_is_exact(alu))
      return false;

   nir_scalar root_s = nir_get_scalar(&alu->def, 0);
   nir_scalar sel = root_s;
   bool has_outer_sat = false;
   if (alu->op == nir_op_fsat) {
      has_outer_sat = true;
      sel = nir_scalar_chase_alu_src(root_s, 0);
      if (!native_scalar_op(sel, nir_op_bcsel))
         return false;
   } else if (alu->op == nir_op_bcsel) {
      /* Let a single enclosing fsat handle this instruction so pack detection sees it. */
      if (list_is_singular(&alu->def.uses)) {
         nir_src *use = list_first_entry(&alu->def.uses, nir_src, use_link);
         nir_instr *parent = nir_src_parent_instr(use);
         if (parent->type == nir_instr_type_alu &&
             nir_instr_as_alu(parent)->op == nir_op_fsat &&
             nir_instr_as_alu(parent)->def.num_components == 1)
            return false;
      }
   } else {
      return false;
   }

   nir_scalar guard = nir_scalar_chase_alu_src(sel, 0);
   nir_scalar active = nir_scalar_chase_alu_src(sel, 1);
   if (!nir_scalar_is_zero(nir_scalar_chase_alu_src(sel, 2)) ||
       !native_scalar_op(guard, nir_op_flt) ||
       !nir_scalar_is_zero(nir_scalar_chase_alu_src(guard, 0)))
      return false;

   nir_scalar pow_node = active;
   bool has_inner_sat = false;
   if (native_scalar_op(active, nir_op_fsat)) {
      has_inner_sat = true;
      pow_node = nir_scalar_chase_alu_src(active, 0);
   }
   if (!has_inner_sat && !has_outer_sat &&
       !native_consumed_by_unorm8_pack(&alu->def, true, f16_unorm8))
      return false;

   nir_scalar piecewise;
   float outer_exponent;
   if (!native_open_positive_power(pow_node, &piecewise, &outer_exponent) ||
       !nir_scalar_equal(nir_scalar_chase_alu_src(guard, 1), piecewise) ||
       !native_scalar_op(piecewise, nir_op_bcsel))
      return false;

   nir_scalar condition = nir_scalar_chase_alu_src(piecewise, 0);
   nir_scalar low, high_power;
   bool invert_cond = false;
   if (native_scalar_op(condition, nir_op_flt) &&
       native_float_in_range(nir_scalar_chase_alu_src(condition, 1), 1e-4f, 0.5f)) {
      low = nir_scalar_chase_alu_src(piecewise, 1);
      high_power = nir_scalar_chase_alu_src(piecewise, 2);
   } else if (native_scalar_op(condition, nir_op_fge) &&
              native_float_in_range(nir_scalar_chase_alu_src(condition, 1), 1e-4f, 0.5f)) {
      low = nir_scalar_chase_alu_src(piecewise, 2);
      high_power = nir_scalar_chase_alu_src(piecewise, 1);
      invert_cond = true;
   } else {
      return false;
   }

   nir_scalar input = nir_scalar_chase_alu_src(condition, 0);
   if (!native_scalar_op(input, nir_op_fsat) ||
       !native_match_scaled_sample(low, input, 0.0f, 2.0f))
      return false;

   double t = nir_scalar_as_float(nir_scalar_chase_alu_src(condition, 1));
   nir_scalar lk0 = nir_scalar_chase_alu_src(low, 0);
   nir_scalar lk1 = nir_scalar_chase_alu_src(low, 1);
   double k = nir_scalar_is_const(lk0) ? nir_scalar_as_float(lk0) : nir_scalar_as_float(lk1);

   nir_scalar high;
   float inner_exponent;
   if (!native_open_positive_power(high_power, &high, &inner_exponent))
      return false;

   nir_scalar hx;
   double a, c;
   if (native_scalar_op(high, nir_op_ffma)) {
      nir_scalar fa = nir_scalar_chase_alu_src(high, 0);
      nir_scalar fb = nir_scalar_chase_alu_src(high, 1);
      nir_scalar fc = nir_scalar_chase_alu_src(high, 2);
      if (nir_scalar_is_const(fa))
         SWAP(fa, fb);
      if (!nir_scalar_is_const(fb) || !nir_scalar_is_const(fc))
         return false;
      hx = fa;
      a = nir_scalar_as_float(fb);
      c = nir_scalar_as_float(fc);
   } else if (native_scalar_op(high, nir_op_fadd)) {
      nir_scalar scaled = nir_scalar_chase_alu_src(high, 0);
      nir_scalar bias = nir_scalar_chase_alu_src(high, 1);
      if (nir_scalar_is_const(scaled))
         SWAP(scaled, bias);
      if (!nir_scalar_is_const(bias) || !native_scalar_op(scaled, nir_op_fmul))
         return false;
      nir_scalar sa = nir_scalar_chase_alu_src(scaled, 0);
      nir_scalar sb = nir_scalar_chase_alu_src(scaled, 1);
      if (nir_scalar_is_const(sa))
         SWAP(sa, sb);
      if (!nir_scalar_is_const(sb))
         return false;
      hx = sa;
      a = nir_scalar_as_float(sb);
      c = nir_scalar_as_float(bias);
   } else {
      return false;
   }

   if (!nir_scalar_equal(hx, input) || !(a > 0.0 && a <= 1.0f) ||
       !(c >= 1.0 / 32.0 && c <= 1.0))
      return false;

   *out = (struct native_piecewise_power_match){
      .root = alu,
      .input = input,
      .condition = condition,
      .low = low,
      .high = high,
      .t = t, .k = k, .a = a, .c = c,
      .inner_exp = inner_exponent,
      .outer_exp = outer_exponent,
      .invert_cond = invert_cond,
      .has_outer_sat = has_outer_sat || has_inner_sat,
   };
   return true;
}

/* Combine the powers in piecewise curves on normalized inputs:
 *   pow(x < t ? k*x : pow(a*x+c, p), q)
 * When grouped channels feed a UNORM8 pack and a compile-time-verified degree-4
 * Chebyshev polynomial matches (a*x+c)^(p*q) on [t, 1] within < 0.09 LSB, use
 * pure FMA on [t, 1] with a non-flattened hardware branch for x < t.
 * Otherwise emit a single fused power with a selected base and exponent.
 */
static bool native_fuse_piecewise_powers(nir_shader *shader, bool f16_unorm8)
{
   if (nir_is_rounding_mode_rtz(shader->info.float_controls_execution_mode, 32))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_index_instrs(impl);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block_safe(block, impl) {
      struct native_piecewise_power_match matches[4];
      unsigned count = 0;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         struct native_piecewise_power_match m;
         if (!native_match_piecewise_power(nir_instr_as_alu(instr), f16_unorm8, &m))
            continue;
         if (count < ARRAY_SIZE(matches))
            matches[count++] = m;
      }
      if (!count)
         continue;

      /* Check if all matched channels share one curve feeding UNORM8 pack
       * and qualify for the verified polynomial fast path. */
      bool can_poly = true;
      for (unsigned i = 0; i < count; i++) {
         if (!native_consumed_by_unorm8_pack(&matches[i].root->def, true, f16_unorm8)) {
            can_poly = false;
            break;
         }
         if (i > 0 &&
             (fabs(matches[i].t - matches[0].t) > 1e-6 ||
              fabs(matches[i].k - matches[0].k) > 1e-6 ||
              fabs(matches[i].a - matches[0].a) > 1e-6 ||
              fabs(matches[i].c - matches[0].c) > 1e-6 ||
              fabsf(matches[i].inner_exp - matches[0].inner_exp) > 1e-6f ||
              fabsf(matches[i].outer_exp - matches[0].outer_exp) > 1e-6f)) {
            can_poly = false;
            break;
         }
      }
      nir_alu_instr *last = matches[count - 1].root;
      for (unsigned i = 0; can_poly && i < count; i++) {
         nir_foreach_use(use, &matches[i].root->def) {
            nir_instr *parent = nir_src_parent_instr(use);
            if (parent->block == block && parent->index <= last->instr.index) {
               can_poly = false;
               break;
            }
         }
      }
      float deg2_tmin, deg2_coef[3], deg2_scales[2], deg2_hinge[6];
      if (can_poly && count == 3 &&
          native_fit_piecewise_deg2_branch(matches[0].t, matches[0].k, matches[0].a, matches[0].c,
                                           matches[0].inner_exp, matches[0].outer_exp,
                                           &deg2_tmin, deg2_coef, deg2_scales, deg2_hinge)) {
         b.cursor = nir_after_instr(&last->instr);
         nir_def *x_defs[3], *p_defs[3], *hi_defs[3];
         for (unsigned i = 0; i < 3; i++)
            x_defs[i] = nir_channel(&b, matches[i].input.def, matches[i].input.comp);
         /* IEEE-754 signed integer ordering matches float ordering on [-inf, +inf)
          * for finite inputs, avoiding two NaN-guard instructions per min. */
         nir_def *m0 = nir_imin(&b, x_defs[0], x_defs[1]);
         nir_def *m = nir_imin(&b, m0, x_defs[2]);
         nir_def *c0 = nir_imm_float(&b, deg2_coef[0]);
         nir_def *c1 = nir_imm_float(&b, deg2_coef[1]);
         nir_def *c2 = nir_imm_float(&b, deg2_coef[2]);
         for (unsigned i = 0; i < 3; i++)
            p_defs[i] = nir_ffma(&b, c2, x_defs[i], c1);
         for (unsigned i = 0; i < 3; i++)
            hi_defs[i] = nir_fsat(&b, nir_ffma(&b, x_defs[i], p_defs[i], c0));
         nir_def *need_low = nir_ilt(&b, m, nir_imm_int(&b, fui(deg2_tmin)));
         nir_if *nif = nir_push_if(&b, need_low);
         nif->control = nir_selection_control_dont_flatten;
         nir_def *h1_defs[3], *h2_defs[3], *dp_defs[3], *q1_defs[3], *q2_defs[3], *lo_defs[3];
         nir_def *s1 = nir_imm_float(&b, deg2_scales[0]);
         nir_def *s2 = nir_imm_float(&b, deg2_scales[1]);
         nir_def *dh0 = nir_imm_float(&b, deg2_hinge[0] - deg2_coef[1]);
         nir_def *dh1 = nir_imm_float(&b, deg2_hinge[1] - deg2_coef[2]);
         nir_def *hc2 = nir_imm_float(&b, deg2_hinge[2]);
         nir_def *hc3 = nir_imm_float(&b, deg2_hinge[3]);
         nir_def *hc4 = nir_imm_float(&b, deg2_hinge[4]);
         nir_def *hc5 = nir_imm_float(&b, deg2_hinge[5]);
         nir_def *neg_c0 = nir_imm_float(&b, -deg2_coef[0]);
         for (unsigned i = 0; i < 3; i++)
            h1_defs[i] = nir_fsat(&b, nir_fmul(&b, s1, x_defs[i]));
         for (unsigned i = 0; i < 3; i++)
            h2_defs[i] = nir_fsat(&b, nir_fmul(&b, s2, x_defs[i]));
         for (unsigned i = 0; i < 3; i++)
            dp_defs[i] = nir_ffma(&b, dh1, x_defs[i], dh0);
         for (unsigned i = 0; i < 3; i++)
            q1_defs[i] = nir_ffma(&b, hc3, h1_defs[i], hc2);
         for (unsigned i = 0; i < 3; i++)
            q2_defs[i] = nir_ffma(&b, hc5, h2_defs[i], hc4);
         for (unsigned i = 0; i < 3; i++) {
            nir_def *d = nir_ffma(&b, x_defs[i], dp_defs[i], neg_c0);
            d = nir_ffma(&b, h1_defs[i], q1_defs[i], d);
            d = nir_ffma(&b, h2_defs[i], q2_defs[i], d);
            lo_defs[i] = nir_fsat(&b, nir_fadd(&b, hi_defs[i], d));
         }
         nir_push_else(&b, nif);
         nir_pop_if(&b, nif);
         for (unsigned i = 0; i < 3; i++)
            nir_def_replace(&matches[i].root->def, nir_if_phi(&b, lo_defs[i], hi_defs[i]));
         progress = true;
         break;
      }
      float hinge7_scales[2], hinge7_coef[5];
      if (can_poly &&
          native_fit_piecewise_hinge7_poly(matches[0].t, matches[0].k, matches[0].a, matches[0].c,
                                           matches[0].inner_exp, matches[0].outer_exp,
                                           hinge7_scales, hinge7_coef)) {
         /* Level-interleaved 7-op/channel zero-SFU mixed 2-hinge polynomial. */
         b.cursor = nir_after_instr(&last->instr);
         nir_def *x_defs[4], *h1_defs[4], *h2_defs[4], *p_defs[4], *q2_defs[4], *acc_defs[4];
         nir_def *s1 = nir_imm_float(&b, hinge7_scales[0]);
         nir_def *s2 = nir_imm_float(&b, hinge7_scales[1]);
         nir_def *c0 = nir_imm_float(&b, hinge7_coef[0]);
         nir_def *c1 = nir_imm_float(&b, hinge7_coef[1]);
         nir_def *c2 = nir_imm_float(&b, hinge7_coef[2]);
         nir_def *c3 = nir_imm_float(&b, hinge7_coef[3]);
         nir_def *c4 = nir_imm_float(&b, hinge7_coef[4]);
         for (unsigned i = 0; i < count; i++)
            x_defs[i] = nir_channel(&b, matches[i].input.def, matches[i].input.comp);
         for (unsigned i = 0; i < count; i++)
            h1_defs[i] = nir_fsat(&b, nir_fmul(&b, s1, x_defs[i]));
         for (unsigned i = 0; i < count; i++)
            h2_defs[i] = nir_fsat(&b, nir_fmul(&b, s2, x_defs[i]));
         for (unsigned i = 0; i < count; i++)
            p_defs[i] = nir_ffma(&b, c1, x_defs[i], c0);
         for (unsigned i = 0; i < count; i++)
            q2_defs[i] = nir_ffma(&b, c4, h2_defs[i], c3);
         for (unsigned i = 0; i < count; i++)
            acc_defs[i] = nir_fmul(&b, x_defs[i], p_defs[i]);
         for (unsigned i = 0; i < count; i++)
            acc_defs[i] = nir_ffma(&b, c2, h1_defs[i], acc_defs[i]);
         for (unsigned i = 0; i < count; i++) {
            nir_def *res = nir_fsat(&b, nir_ffma(&b, h2_defs[i], q2_defs[i], acc_defs[i]));
            nir_def_replace(&matches[i].root->def, res);
         }
         progress = true;
         break;
      }
      float hinge_scales[2], hinge_coef[6];
      if (can_poly &&
          native_fit_piecewise_hinge_poly(matches[0].t, matches[0].k, matches[0].a, matches[0].c,
                                          matches[0].inner_exp, matches[0].outer_exp,
                                          hinge_scales, hinge_coef)) {
         /* Level-interleaved zero-SFU branchless quadratic 2-hinge polynomial:
          * keeps fmul.sat and fmad fully dual-issued in P0+P1 with zero SFU ops. */
         b.cursor = nir_after_instr(&last->instr);
         nir_def *x_defs[4], *h1_defs[4], *h2_defs[4], *p_defs[4], *q1_defs[4], *q2_defs[4], *acc_defs[4];
         nir_def *s1 = nir_imm_float(&b, hinge_scales[0]);
         nir_def *s2 = nir_imm_float(&b, hinge_scales[1]);
         nir_def *c0 = nir_imm_float(&b, hinge_coef[0]);
         nir_def *c1 = nir_imm_float(&b, hinge_coef[1]);
         nir_def *c2 = nir_imm_float(&b, hinge_coef[2]);
         nir_def *c3 = nir_imm_float(&b, hinge_coef[3]);
         nir_def *c4 = nir_imm_float(&b, hinge_coef[4]);
         nir_def *c5 = nir_imm_float(&b, hinge_coef[5]);
         for (unsigned i = 0; i < count; i++)
            x_defs[i] = nir_channel(&b, matches[i].input.def, matches[i].input.comp);
         for (unsigned i = 0; i < count; i++)
            h1_defs[i] = nir_fsat(&b, nir_fmul(&b, s1, x_defs[i]));
         for (unsigned i = 0; i < count; i++)
            h2_defs[i] = nir_fsat(&b, nir_fmul(&b, s2, x_defs[i]));
         for (unsigned i = 0; i < count; i++)
            p_defs[i] = nir_ffma(&b, c1, x_defs[i], c0);
         for (unsigned i = 0; i < count; i++)
            q1_defs[i] = nir_ffma(&b, c3, h1_defs[i], c2);
         for (unsigned i = 0; i < count; i++)
            q2_defs[i] = nir_ffma(&b, c5, h2_defs[i], c4);
         for (unsigned i = 0; i < count; i++)
            acc_defs[i] = nir_fmul(&b, x_defs[i], p_defs[i]);
         for (unsigned i = 0; i < count; i++)
            acc_defs[i] = nir_ffma(&b, h1_defs[i], q1_defs[i], acc_defs[i]);
         for (unsigned i = 0; i < count; i++) {
            nir_def *res = nir_fsat(&b, nir_ffma(&b, h2_defs[i], q2_defs[i], acc_defs[i]));
            nir_def_replace(&matches[i].root->def, res);
         }
         progress = true;
         break;
      }
      float sqrt_poly[6];
      if (can_poly &&
          native_fit_piecewise_sqrt_poly(matches[0].t, matches[0].k, matches[0].a, matches[0].c,
                                         matches[0].inner_exp, matches[0].outer_exp, sqrt_poly)) {
         /* Level-interleaved branchless sqrt(x + eps) polynomial: fadd pairs
          * in p0+p1 and avoids NaN at 0 with zero branches and zero flog/fexp. */
         b.cursor = nir_after_instr(&last->instr);
         nir_def *eps = nir_imm_float(&b, 1e-6f);
         nir_def *x_defs[4], *xs_defs[4], *rsq_defs[4], *u_defs[4], *p_defs[4];
         for (unsigned i = 0; i < count; i++)
            x_defs[i] = nir_channel(&b, matches[i].input.def, matches[i].input.comp);
         for (unsigned i = 0; i < count; i++)
            xs_defs[i] = nir_fadd(&b, x_defs[i], eps);
         for (unsigned i = 0; i < count; i++)
            rsq_defs[i] = nir_frsq(&b, xs_defs[i]);
         for (unsigned i = 0; i < count; i++)
            u_defs[i] = nir_fmul(&b, xs_defs[i], rsq_defs[i]);
         for (unsigned i = 0; i < count; i++)
            p_defs[i] = nir_ffma(&b, u_defs[i], nir_imm_float(&b, sqrt_poly[5]),
                                 nir_imm_float(&b, sqrt_poly[4]));
         for (int deg = 3; deg >= 0; deg--) {
            nir_def *cd = nir_imm_float(&b, sqrt_poly[deg]);
            for (unsigned i = 0; i < count; i++)
               p_defs[i] = nir_ffma(&b, u_defs[i], p_defs[i], cd);
         }
         for (unsigned i = 0; i < count; i++) {
            nir_def *res = matches[i].has_outer_sat ? nir_fsat(&b, p_defs[i]) : p_defs[i];
            nir_def_replace(&matches[i].root->def, res);
         }
         progress = true;
         break;
      }

      float poly[5];
      if (can_poly &&
          native_fit_piecewise_high_poly(matches[0].t, matches[0].a, matches[0].c,
                                         (double)matches[0].inner_exp * (double)matches[0].outer_exp,
                                         poly)) {
         b.cursor = nir_after_instr(&last->instr);
         nir_def *zero = nir_imm_float(&b, 0.0f);
         nir_def *t_def = nir_imm_float(&b, (float)matches[0].t);
         nir_def *x_defs[4], *hi_defs[4];
         nir_def *x_min = NULL;
         for (unsigned i = 0; i < count; i++) {
            x_defs[i] = nir_channel(&b, matches[i].input.def, matches[i].input.comp);
            hi_defs[i] = nir_ffma(&b, x_defs[i], nir_imm_float(&b, poly[4]),
                                  nir_imm_float(&b, poly[3]));
            x_min = x_min ? nir_fmin(&b, x_min, x_defs[i]) : x_defs[i];
         }
         for (int deg = 2; deg >= 0; deg--) {
            nir_def *cd = nir_imm_float(&b, poly[deg]);
            for (unsigned i = 0; i < count; i++)
               hi_defs[i] = nir_ffma(&b, x_defs[i], hi_defs[i], cd);
         }
         nir_if *any_low = nir_push_if(&b, nir_flt(&b, x_min, t_def));
         any_low->control = nir_selection_control_dont_flatten;
            nir_def *low_res[4];
            for (unsigned i = 0; i < count; i++) {
               nir_if *ch_low = nir_push_if(&b, nir_flt(&b, x_defs[i], t_def));
               ch_low->control = nir_selection_control_dont_flatten;
                  nir_def *kx = nir_fmul_imm(&b, x_defs[i], (float)matches[0].k);
                  nir_def *pw = nir_fexp2(&b, nir_fmul_imm(&b, nir_flog2(&b, kx), matches[0].outer_exp));
                  nir_def *lo = nir_bcsel(&b, nir_flt(&b, zero, kx), pw, zero);
               nir_push_else(&b, NULL);
               nir_pop_if(&b, NULL);
               low_res[i] = nir_if_phi(&b, lo, hi_defs[i]);
            }
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         for (unsigned i = 0; i < count; i++) {
            nir_def *res = nir_if_phi(&b, low_res[i], hi_defs[i]);
            nir_def_replace(&matches[i].root->def, res);
         }
         progress = true;
         break;
      }

      /* Fallback: fuse double power into a single power per channel. */
      for (unsigned i = 0; i < count; i++) {
         const struct native_piecewise_power_match *m = &matches[i];
         b.cursor = nir_before_instr(&m->root->instr);
         nir_def *cond = nir_channel(&b, m->condition.def, m->condition.comp);
         nir_def *lo_def = nir_channel(&b, m->low.def, m->low.comp);
         nir_def *hi_def = nir_channel(&b, m->high.def, m->high.comp);
         nir_def *base = m->invert_cond ? nir_bcsel(&b, cond, hi_def, lo_def)
                                        : nir_bcsel(&b, cond, lo_def, hi_def);
         nir_def *exp_lo = nir_imm_float(&b, m->outer_exp);
         nir_def *exp_hi = nir_imm_float(&b, m->inner_exp * m->outer_exp);
         nir_def *exponent = m->invert_cond ? nir_bcsel(&b, cond, exp_hi, exp_lo)
                                            : nir_bcsel(&b, cond, exp_lo, exp_hi);
         nir_def *power = nir_fexp2(&b, nir_fmul(&b, nir_flog2(&b, base), exponent));
         if (m->has_outer_sat && !native_consumed_by_unorm8_pack(&m->root->def, true, false))
            power = nir_fsat(&b, power);
         nir_def *zero = nir_imm_float(&b, 0.0f);
         nir_def_replace(&m->root->def, nir_bcsel(&b, nir_flt(&b, zero, base), power, zero));
         progress = true;
      }
   }

   if (progress) {
      nir_progress(true, impl, nir_metadata_none);
      nir_opt_dce(shader);
   }
   return progress;
}

static bool native_is_unit_normalized_scalar(nir_scalar channel, unsigned depth)
{
   channel = nir_scalar_chase_movs(channel);
   if (nir_scalar_is_intrinsic(channel) &&
       nir_scalar_intrinsic_op(channel) == nir_intrinsic_smp_pco)
      return true;
   if (nir_scalar_is_alu(channel) && nir_scalar_alu_op(channel) == nir_op_fsat)
      return true;
   if (depth && nir_def_instr(channel.def)->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(nir_def_instr(channel.def));
      if (exec_list_is_empty(&phi->srcs))
         return false;
      nir_foreach_phi_src(src, phi) {
         if (src->src.ssa->num_components <= channel.comp ||
             !native_is_unit_normalized_scalar(nir_get_scalar(src->src.ssa, channel.comp), depth - 1))
            return false;
      }
      return true;
   }
   return false;
}

/* Called for normalized sampler views whose results already lie in [0, 1]. */
static bool native_drop_sample_saturation(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_fsat || alu->def.bit_size != 32)
      return false;

   for (unsigned c = 0; c < alu->def.num_components; c++) {
      nir_scalar channel = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[c]);
      if (!native_is_unit_normalized_scalar(channel, 2))
         return false;
   }

   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_ssa_for_alu_src(b, alu, 0));
   return true;
}

static bool native_unwrap_normalized_sample(nir_scalar s, nir_scalar *smp_out)
{
   s = nir_scalar_chase_movs(s);
   if (native_scalar_op(s, nir_op_fsat))
      s = nir_scalar_chase_alu_src(s, 0);
   if (nir_scalar_is_intrinsic(s) &&
       nir_scalar_intrinsic_op(s) == nir_intrinsic_smp_pco) {
      if (smp_out)
         *smp_out = s;
      return true;
   }
   return false;
}

static nir_scalar native_strip_nan_guard(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (!native_scalar_op(s, nir_op_bcsel))
      return s;
   nir_scalar cond = nir_scalar_chase_alu_src(s, 0);
   nir_scalar t = nir_scalar_chase_alu_src(s, 1);
   nir_scalar f = nir_scalar_chase_alu_src(s, 2);
   if (native_scalar_op(cond, nir_op_fneu) &&
       nir_scalar_equal(nir_scalar_chase_alu_src(cond, 0),
                        nir_scalar_chase_alu_src(cond, 1)) &&
       nir_scalar_is_const(t))
      return f;
   if (native_scalar_op(cond, nir_op_feq) &&
       nir_scalar_equal(nir_scalar_chase_alu_src(cond, 0),
                        nir_scalar_chase_alu_src(cond, 1)) &&
       nir_scalar_is_const(f))
      return t;
   /* pco_preprocess_nir lowers isnan(x) to ult(0x7f800000, iand(x, 0x7fffffff)). */
   if (native_scalar_op(cond, nir_op_ult) &&
       nir_scalar_is_const(nir_scalar_chase_alu_src(cond, 0)) &&
       nir_scalar_as_uint(nir_scalar_chase_alu_src(cond, 0)) == 0x7f800000u &&
       native_scalar_op(nir_scalar_chase_alu_src(cond, 1), nir_op_iand) &&
       nir_scalar_is_const(t))
      return f;
   return s;
}

static nir_scalar native_strip_fmax_zero(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (native_scalar_op(s, nir_op_fmax)) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_zero(a))
         return b;
      if (nir_scalar_is_zero(b))
         return a;
      return s;
   }
   if (native_scalar_op(s, nir_op_bcsel)) {
      nir_scalar cond = nir_scalar_chase_alu_src(s, 0);
      nir_scalar t = nir_scalar_chase_alu_src(s, 1);
      nir_scalar f = nir_scalar_chase_alu_src(s, 2);
      if (nir_scalar_is_zero(f)) {
         if ((native_scalar_op(cond, nir_op_flt) &&
              nir_scalar_is_zero(nir_scalar_chase_alu_src(cond, 0)) &&
              nir_scalar_equal(nir_scalar_chase_alu_src(cond, 1), t)) ||
             (native_scalar_op(cond, nir_op_fge) &&
              nir_scalar_is_zero(nir_scalar_chase_alu_src(cond, 1)) &&
              nir_scalar_equal(nir_scalar_chase_alu_src(cond, 0), t)))
            return t;
      } else if (nir_scalar_is_zero(t)) {
         if ((native_scalar_op(cond, nir_op_flt) &&
              nir_scalar_is_zero(nir_scalar_chase_alu_src(cond, 1)) &&
              nir_scalar_equal(nir_scalar_chase_alu_src(cond, 0), f)) ||
             (native_scalar_op(cond, nir_op_fge) &&
              nir_scalar_is_zero(nir_scalar_chase_alu_src(cond, 0)) &&
              nir_scalar_equal(nir_scalar_chase_alu_src(cond, 1), f)))
            return f;
      }
   }
   return s;
}

static bool native_match_clamp_upper(nir_scalar s, nir_scalar *inner,
                                     double *max_val, bool *has_max)
{
   *has_max = false;
   *max_val = 0.0;
   s = native_strip_fmax_zero(native_strip_nan_guard(s));
   if (native_scalar_op(s, nir_op_fmin)) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a))
         SWAP(a, b);
      if (native_positive_constant(b)) {
         *has_max = true;
         *max_val = nir_scalar_as_float(b);
         *inner = native_strip_fmax_zero(a);
         return true;
      }
   } else if (native_scalar_op(s, nir_op_bcsel)) {
      nir_scalar cond = nir_scalar_chase_alu_src(s, 0);
      nir_scalar t = nir_scalar_chase_alu_src(s, 1);
      nir_scalar f = nir_scalar_chase_alu_src(s, 2);
      if (native_positive_constant(f)) {
         double m = nir_scalar_as_float(f);
         if ((native_scalar_op(cond, nir_op_flt) &&
              nir_scalar_equal(nir_scalar_chase_alu_src(cond, 0), t) &&
              native_positive_constant(nir_scalar_chase_alu_src(cond, 1)) &&
              fabs(nir_scalar_as_float(nir_scalar_chase_alu_src(cond, 1)) - m) < 1e-4) ||
             (native_scalar_op(cond, nir_op_fge) &&
              nir_scalar_equal(nir_scalar_chase_alu_src(cond, 1), t) &&
              native_positive_constant(nir_scalar_chase_alu_src(cond, 0)) &&
              fabs(nir_scalar_as_float(nir_scalar_chase_alu_src(cond, 0)) - m) < 1e-4)) {
            *has_max = true;
            *max_val = m;
            *inner = native_strip_fmax_zero(t);
            return true;
         }
      } else if (native_positive_constant(t)) {
         double m = nir_scalar_as_float(t);
         if ((native_scalar_op(cond, nir_op_flt) &&
              nir_scalar_equal(nir_scalar_chase_alu_src(cond, 1), f) &&
              native_positive_constant(nir_scalar_chase_alu_src(cond, 0)) &&
              fabs(nir_scalar_as_float(nir_scalar_chase_alu_src(cond, 0)) - m) < 1e-4) ||
             (native_scalar_op(cond, nir_op_fge) &&
              nir_scalar_equal(nir_scalar_chase_alu_src(cond, 0), f) &&
              native_positive_constant(nir_scalar_chase_alu_src(cond, 1)) &&
              fabs(nir_scalar_as_float(nir_scalar_chase_alu_src(cond, 1)) - m) < 1e-4)) {
            *has_max = true;
            *max_val = m;
            *inner = native_strip_fmax_zero(f);
            return true;
         }
      }
   }
   *inner = s;
   return true;
}

static void native_match_affine(nir_scalar s, nir_scalar *x, double *mul, double *add)
{
   s = nir_scalar_chase_movs(s);
   *x = s;
   *mul = 1.0;
   *add = 0.0;
   if (!nir_scalar_is_alu(s))
      return;
   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ffma) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar c = nir_scalar_chase_alu_src(s, 2);
      if (nir_scalar_is_const(a))
         SWAP(a, b);
      if (nir_scalar_is_const(b) && nir_scalar_is_const(c)) {
         *x = a;
         *mul = nir_scalar_as_float(b);
         *add = nir_scalar_as_float(c);
      }
   } else if (op == nir_op_fadd || op == nir_op_fsub) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      double bias = 0.0;
      nir_scalar term = a;
      if (op == nir_op_fadd && nir_scalar_is_const(a) && !nir_scalar_is_const(b)) {
         bias = nir_scalar_as_float(a);
         term = b;
      } else if (nir_scalar_is_const(b) && !nir_scalar_is_const(a)) {
         bias = op == nir_op_fsub ? -nir_scalar_as_float(b) : nir_scalar_as_float(b);
         term = a;
      } else {
         return;
      }
      nir_scalar inner;
      double m, b2;
      native_match_affine(term, &inner, &m, &b2);
      *x = inner;
      *mul = m;
      *add = b2 + bias;
   } else if (op == nir_op_fmul || op == nir_op_fdiv) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      double k;
      nir_scalar term = a;
      if (op == nir_op_fmul && nir_scalar_is_const(a) && !nir_scalar_is_const(b)) {
         k = nir_scalar_as_float(a);
         term = b;
      } else if (nir_scalar_is_const(b) && !nir_scalar_is_const(a)) {
         double bv = nir_scalar_as_float(b);
         if (op == nir_op_fdiv && bv == 0.0)
            return;
         k = op == nir_op_fdiv ? 1.0 / bv : bv;
         term = a;
      } else {
         return;
      }
      nir_scalar inner;
      double m, b2;
      native_match_affine(term, &inner, &m, &b2);
      *x = inner;
      *mul = m * k;
      *add = b2 * k;
   }
}

static bool native_match_open_power_relaxed(nir_scalar s, nir_scalar *base, float *exponent)
{
   s = nir_scalar_chase_movs(s);
   if (native_scalar_op(s, nir_op_bcsel)) {
      nir_scalar cond = nir_scalar_chase_alu_src(s, 0);
      nir_scalar hi = nir_scalar_chase_alu_src(s, 1);
      nir_scalar lo = nir_scalar_chase_alu_src(s, 2);
      if (nir_scalar_is_zero(lo) && native_scalar_op(cond, nir_op_flt) &&
          nir_scalar_is_zero(nir_scalar_chase_alu_src(cond, 0))) {
         nir_scalar pw_base;
         if (native_open_positive_power(hi, &pw_base, exponent) &&
             nir_scalar_equal(nir_scalar_chase_alu_src(cond, 1), pw_base)) {
            *base = native_strip_fmax_zero(pw_base);
            return true;
         }
      }
      return false;
   }
   nir_scalar pw_base;
   if (!native_open_positive_power(s, &pw_base, exponent))
      return false;
   *base = native_strip_fmax_zero(pw_base);
   return true;
}

static bool native_match_div_safe_alpha(nir_scalar s, nir_scalar *num,
                                        nir_scalar *a_safe, double *extra_mul)
{
   s = nir_scalar_chase_movs(s);
   *extra_mul = 1.0;
   if (native_scalar_op(s, nir_op_fdiv)) {
      *num = nir_scalar_chase_alu_src(s, 0);
      *a_safe = nir_scalar_chase_alu_src(s, 1);
      return true;
   }
   if (!native_scalar_op(s, nir_op_fmul))
      return false;
   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);
   for (unsigned side = 0; side < 2; side++) {
      nir_scalar cand = side ? a : b;
      nir_scalar other = side ? b : a;
      if (native_scalar_op(cand, nir_op_frcp)) {
         *num = other;
         *a_safe = nir_scalar_chase_alu_src(cand, 0);
         return true;
      }
      if (native_scalar_op(cand, nir_op_fmul)) {
         nir_scalar c0 = nir_scalar_chase_alu_src(cand, 0);
         nir_scalar c1 = nir_scalar_chase_alu_src(cand, 1);
         if (nir_scalar_is_const(c0))
            SWAP(c0, c1);
         if (native_scalar_op(c0, nir_op_frcp) && native_positive_constant(c1)) {
            *num = other;
            *a_safe = nir_scalar_chase_alu_src(c0, 0);
            *extra_mul = nir_scalar_as_float(c1);
            return true;
         }
      } else if (native_scalar_op(cand, nir_op_fdiv)) {
         nir_scalar c0 = nir_scalar_chase_alu_src(cand, 0);
         nir_scalar c1 = nir_scalar_chase_alu_src(cand, 1);
         if (native_positive_constant(c0)) {
            *num = other;
            *a_safe = c1;
            *extra_mul = nir_scalar_as_float(c0);
            return true;
         }
      }
   }
   return false;
}

static bool native_match_safe_alpha(nir_scalar a_safe, nir_scalar *alpha_smp, double *eps)
{
   a_safe = native_strip_nan_guard(a_safe);
   if (native_scalar_op(a_safe, nir_op_fsat))
      a_safe = nir_scalar_chase_alu_src(a_safe, 0);
   a_safe = nir_scalar_chase_movs(a_safe);
   if (!native_scalar_op(a_safe, nir_op_fmax))
      return false;
   nir_scalar x = nir_scalar_chase_alu_src(a_safe, 0);
   nir_scalar y = nir_scalar_chase_alu_src(a_safe, 1);
   if (nir_scalar_is_const(x))
      SWAP(x, y);
   if (!native_unwrap_normalized_sample(x, alpha_smp) || !native_float_in_range(y, 1e-6f, 0.05f))
      return false;
   *eps = nir_scalar_as_float(y);
   return true;
}

static bool native_match_unpremul_affine(nir_scalar v, nir_scalar *clamped,
                                         nir_scalar *a_safe, double *inv_s, double *inv_b)
{
   nir_scalar term;
   double k1, b1;
   native_match_affine(v, &term, &k1, &b1);
   nir_scalar raw_clamped;
   double scale_out, bias_out;
   bool matched = false;
   if (native_scalar_op(term, nir_op_ffma)) {
      nir_scalar fa = nir_scalar_chase_alu_src(term, 0);
      nir_scalar fb = nir_scalar_chase_alu_src(term, 1);
      nir_scalar fc = nir_scalar_chase_alu_src(term, 2);
      if (nir_scalar_is_const(fc)) {
         double cval = nir_scalar_as_float(fc);
         for (unsigned side = 0; side < 2; side++) {
            nir_scalar cand = side ? fa : fb;
            nir_scalar other = side ? fb : fa;
            if (native_scalar_op(cand, nir_op_frcp)) {
               raw_clamped = other;
               *a_safe = nir_scalar_chase_alu_src(cand, 0);
               scale_out = k1;
               bias_out = cval * k1 + b1;
               matched = true;
               break;
            }
            if (native_scalar_op(cand, nir_op_fmul)) {
               nir_scalar c0 = nir_scalar_chase_alu_src(cand, 0);
               nir_scalar c1 = nir_scalar_chase_alu_src(cand, 1);
               if (nir_scalar_is_const(c0))
                  SWAP(c0, c1);
               if (native_scalar_op(c0, nir_op_frcp) && native_positive_constant(c1)) {
                  raw_clamped = other;
                  *a_safe = nir_scalar_chase_alu_src(c0, 0);
                  scale_out = k1 * nir_scalar_as_float(c1);
                  bias_out = cval * k1 + b1;
                  matched = true;
                  break;
               }
            }
         }
      }
   }
   if (!matched) {
      double extra_mul;
      if (!native_match_div_safe_alpha(term, &raw_clamped, a_safe, &extra_mul))
         return false;
      scale_out = k1 * extra_mul;
      bias_out = b1;
   }
   raw_clamped = native_strip_nan_guard(raw_clamped);
   nir_scalar inner_clamped;
   double k2, b2;
   native_match_affine(raw_clamped, &inner_clamped, &k2, &b2);
   if (fabs(b2) < 1e-7 && k2 > 0.0) {
      *clamped = inner_clamped;
      *inv_s = scale_out * k2;
      *inv_b = bias_out;
   } else {
      *clamped = raw_clamped;
      *inv_s = scale_out;
      *inv_b = bias_out;
   }
   return true;
}

struct native_lincomb {
   nir_scalar terms[12];
   double coeffs[12];
   unsigned count;
   double bias;
   bool overflow;
};

static void native_flatten_lincomb(nir_scalar s, double scale, unsigned depth,
                                   struct native_lincomb *lc)
{
   if (lc->overflow)
      return;
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      lc->bias += scale * nir_scalar_as_float(s);
      return;
   }
   if (depth && nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_fneg) {
         native_flatten_lincomb(nir_scalar_chase_alu_src(s, 0), -scale, depth - 1, lc);
         return;
      }
      if (op == nir_op_fadd || op == nir_op_fsub) {
         native_flatten_lincomb(nir_scalar_chase_alu_src(s, 0), scale, depth - 1, lc);
         native_flatten_lincomb(nir_scalar_chase_alu_src(s, 1),
                                op == nir_op_fsub ? -scale : scale, depth - 1, lc);
         return;
      }
      if (op == nir_op_fmul) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(a)) {
            native_flatten_lincomb(b, scale * nir_scalar_as_float(a), depth - 1, lc);
            return;
         }
         if (nir_scalar_is_const(b)) {
            native_flatten_lincomb(a, scale * nir_scalar_as_float(b), depth - 1, lc);
            return;
         }
      } else if (op == nir_op_fdiv) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(b) && nir_scalar_as_float(b) != 0.0) {
            native_flatten_lincomb(a, scale / nir_scalar_as_float(b), depth - 1, lc);
            return;
         }
      } else if (op == nir_op_ffma) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         nir_scalar c = nir_scalar_chase_alu_src(s, 2);
         if (nir_scalar_is_const(a)) {
            native_flatten_lincomb(b, scale * nir_scalar_as_float(a), depth - 1, lc);
            native_flatten_lincomb(c, scale, depth - 1, lc);
            return;
         }
         if (nir_scalar_is_const(b)) {
            native_flatten_lincomb(a, scale * nir_scalar_as_float(b), depth - 1, lc);
            native_flatten_lincomb(c, scale, depth - 1, lc);
            return;
         }
      }
   }
   for (unsigned i = 0; i < lc->count; i++) {
      if (nir_scalar_equal(lc->terms[i], s)) {
         lc->coeffs[i] += scale;
         return;
      }
   }
   if (lc->count >= ARRAY_SIZE(lc->terms)) {
      lc->overflow = true;
      return;
   }
   lc->terms[lc->count] = s;
   lc->coeffs[lc->count] = scale;
   lc->count++;
}

/* Match an affine transform (optionally from a nearly-diagonal 3x3 colorimetry
 * matrix whose off-diagonal float roundoff terms are <= 1e-5 of the diagonal). */
static void native_match_nearly_diagonal_affine(nir_scalar s, nir_scalar *x,
                                                double *mul, double *add)
{
   struct native_lincomb lc = {0};
   native_flatten_lincomb(s, 1.0, 10, &lc);
   if (!lc.overflow && lc.count > 0) {
      unsigned dom = 0;
      double best = fabs(lc.coeffs[0]);
      for (unsigned i = 1; i < lc.count; i++) {
         double v = fabs(lc.coeffs[i]);
         if (v > best) {
            best = v;
            dom = i;
         }
      }
      if (lc.coeffs[dom] > 0.0) {
         bool nearly_diag = true;
         for (unsigned i = 0; i < lc.count; i++) {
            if (i != dom && fabs(lc.coeffs[i]) > 1e-5 * lc.coeffs[dom]) {
               nearly_diag = false;
               break;
            }
         }
         if (nearly_diag) {
            *x = lc.terms[dom];
            *mul = lc.coeffs[dom];
            *add = lc.bias;
            return;
         }
      }
   }
   native_match_affine(s, x, mul, add);
}

struct native_inv_pow_match {
   nir_alu_instr *out;
   nir_scalar c, alpha;
   double eps, s, o, k_m, t_m, inv_s, inv_b, max_val;
   float p, q, a_thresh;
   bool has_max, opaque_only_fast;
};

/* Fold inverse affine + power round-trips on normalized samples:
 *   opaque:  pow(max((clamp(k*(pow(max(c,0), p)*s + o) + t, 0, M) - o')/s', 0), 1/p) -> c
 *   premul:  pow(max((clamp(k*(pow(max(c/a_safe,0), p)*s + o)*a + t, 0, M)/a_safe - o')/s', 0), 1/p)*a
 * When t == 0, all valid premultiplied pixels (a == 0 or a >= eps && c <= a)
 * cancel identically; when t != 0 (black-point compensation), opaque (a == 1)
 * and transparent (a == 0) pixels cancel identically while 0 < a < 1 keeps the
 * exact original arithmetic behind a real non-flattened hardware branch. */
static bool native_fold_inverse_power_roundtrips(nir_shader *shader)
{
   if (nir_is_rounding_mode_rtz(shader->info.float_controls_execution_mode, 32))
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool progress = false;

   /* Pass 1: Opaque / un-premultiplied inverse power round-trips. */
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
             nir_alu_instr_is_exact(alu))
            continue;
         nir_scalar root = nir_get_scalar(&alu->def, 0);
         nir_scalar v;
         float q;
         if (!native_match_open_power_relaxed(root, &v, &q))
            continue;
         nir_scalar clamped;
         double inv_s, inv_b;
         native_match_affine(v, &clamped, &inv_s, &inv_b);
         nir_scalar mat_out;
         double max_val;
         bool has_max;
         native_match_clamp_upper(clamped, &mat_out, &max_val, &has_max);
         nir_scalar lin;
         double k_m, t_m;
         native_match_nearly_diagonal_affine(mat_out, &lin, &k_m, &t_m);
         nir_scalar pow1;
         double s, o;
         native_match_affine(lin, &pow1, &s, &o);
         double s_eff = k_m * s;
         double o_eff = k_m * o + t_m;
         nir_scalar u, u_smp;
         float p;
         if (!native_match_open_power_relaxed(pow1, &u, &p) ||
             !native_unwrap_normalized_sample(u, &u_smp))
            continue;
         if (!(s_eff > 0.0 && o_eff >= -1e-4 && p > 0.25f &&
               fabs(s_eff * inv_s - 1.0) < 1e-3 &&
               fabs(o_eff * inv_s + inv_b) < 1e-3 &&
               fabs((double)p * (double)q - 1.0) < 1e-4))
            continue;
         b.cursor = nir_before_instr(&alu->instr);
         nir_def *u_def = nir_channel(&b, u_smp.def, u_smp.comp);
         if (has_max && max_val < s_eff + o_eff - 1e-3) {
            if (max_val <= o_eff)
               u_def = nir_imm_float(&b, 0.0f);
            else
               u_def = nir_fmin(&b, u_def, nir_imm_float(&b, powf((float)((max_val - o_eff) / s_eff), q)));
         }
         nir_def_replace(&alu->def, u_def);
         progress = true;
      }
   }

   /* Pass 2: Premultiplied-alpha inverse power round-trips grouped per block. */
   nir_index_instrs(impl);
   nir_foreach_block_safe(block, impl) {
      struct native_inv_pow_match matches[4];
      unsigned count = 0;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_fmul || alu->def.num_components != 1 ||
             alu->def.bit_size != 32 || nir_alu_instr_is_exact(alu))
            continue;
         nir_scalar s0 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);
         nir_scalar alpha_smp, pow2;
         nir_scalar tmp0, tmp1;
         bool is0 = native_unwrap_normalized_sample(s0, &tmp0);
         bool is1 = native_unwrap_normalized_sample(s1, &tmp1);
         if (is0 && !is1) {
            alpha_smp = tmp0;
            pow2 = s1;
         } else if (is1 && !is0) {
            alpha_smp = tmp1;
            pow2 = s0;
         } else {
            continue;
         }
         nir_scalar v;
         float q;
         if (!native_match_open_power_relaxed(pow2, &v, &q))
            continue;
         nir_scalar clamped, a_safe;
         double inv_s, inv_b;
         if (!native_match_unpremul_affine(v, &clamped, &a_safe, &inv_s, &inv_b))
            continue;
         nir_scalar alpha2;
         double eps;
         if (!native_match_safe_alpha(a_safe, &alpha2, &eps) ||
             !nir_scalar_equal(alpha_smp, alpha2))
            continue;
         nir_scalar mat_out;
         double max_val;
         bool has_max;
         native_match_clamp_upper(clamped, &mat_out, &max_val, &has_max);
         nir_scalar lin_p;
         double k_m, t_m;
         native_match_nearly_diagonal_affine(mat_out, &lin_p, &k_m, &t_m);
         if (!native_scalar_op(lin_p, nir_op_fmul))
            continue;
         nir_scalar lp0 = nir_scalar_chase_alu_src(lin_p, 0);
         nir_scalar lp1 = nir_scalar_chase_alu_src(lin_p, 1);
         nir_scalar lin, lp_smp;
         if (native_unwrap_normalized_sample(lp0, &lp_smp) && nir_scalar_equal(lp_smp, alpha_smp))
            lin = lp1;
         else if (native_unwrap_normalized_sample(lp1, &lp_smp) && nir_scalar_equal(lp_smp, alpha_smp))
            lin = lp0;
         else
            continue;
         nir_scalar pow1;
         double s, o;
         native_match_affine(lin, &pow1, &s, &o);
         nir_scalar u;
         float p;
         if (!native_match_open_power_relaxed(pow1, &u, &p))
            continue;
         nir_scalar c, c_smp, a_safe2;
         double u_mul;
         if (!native_match_div_safe_alpha(u, &c, &a_safe2, &u_mul) ||
             !nir_scalar_equal(a_safe, a_safe2) || fabs(u_mul - 1.0) > 1e-6 ||
             !native_unwrap_normalized_sample(c, &c_smp))
            continue;
         double s_eff = k_m * s;
         double o_eff = k_m * o + t_m;
         if (!(k_m > 0.0 && s > 0.0 && s_eff > 0.0 && o_eff >= -1e-4 && p > 1.05f &&
               fabs(s_eff * inv_s - 1.0) < 1e-3 &&
               fabs(o_eff * inv_s + inv_b) < 1e-3 &&
               fabs((double)p * (double)q - 1.0) < 1e-4 &&
               (!has_max || max_val >= s_eff + o_eff - 1e-3)))
            continue;
         bool opaque_only_fast = fabs(t_m) >= 1e-4;
         float a_thresh = 1.0f;
         if (!opaque_only_fast) {
            if (!has_max) {
               a_thresh = (float)eps;
            } else if (max_val > (s_eff + o_eff) * 1.001) {
               float t = powf((float)((s_eff + o_eff) / max_val), 1.0f / (p - 1.0f)) * 1.01f;
               a_thresh = CLAMP(MAX2(t, (float)eps), (float)eps, 1.0f);
            }
         }
         if (count > 0 && (!nir_scalar_equal(alpha_smp, matches[0].alpha) ||
                           fabs(eps - matches[0].eps) > 1e-6 ||
                           opaque_only_fast != matches[0].opaque_only_fast ||
                           fabsf(a_thresh - matches[0].a_thresh) > 1e-5f))
            continue;
         if (count < ARRAY_SIZE(matches)) {
            matches[count++] = (struct native_inv_pow_match){
               .out = alu, .c = c_smp, .alpha = alpha_smp, .eps = eps,
               .s = s, .o = o, .k_m = k_m, .t_m = t_m, .inv_s = inv_s, .inv_b = inv_b,
               .max_val = max_val, .p = p, .q = q, .a_thresh = a_thresh,
               .has_max = has_max, .opaque_only_fast = opaque_only_fast,
            };
         }
      }
      if (!count)
         continue;
      nir_alu_instr *last = matches[count - 1].out;
      bool safe_order = true;
      for (unsigned i = 0; safe_order && i < count; i++) {
         nir_foreach_use(use, &matches[i].out->def) {
            nir_instr *parent = nir_src_parent_instr(use);
            if (parent->block == block && parent->index <= last->instr.index) {
               safe_order = false;
               break;
            }
         }
      }
      if (!safe_order)
         continue;
      b.cursor = nir_after_instr(&last->instr);
      nir_def *a_def = nir_channel(&b, matches[0].alpha.def, matches[0].alpha.comp);
      nir_def *c_defs[4];
      for (unsigned i = 0; i < count; i++)
         c_defs[i] = nir_channel(&b, matches[i].c.def, matches[i].c.comp);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_def *zero_a = nir_fge(&b, zero, a_def);
      nir_def *fast_cond;
      if (matches[0].opaque_only_fast) {
         fast_cond = nir_ior(&b, zero_a, nir_fge(&b, a_def, nir_imm_float(&b, 1.0f)));
      } else {
         nir_def *c_max = c_defs[0];
         for (unsigned i = 1; i < count; i++)
            c_max = nir_fmax(&b, c_max, c_defs[i]);
         nir_def *non_clip = nir_fge(&b, a_def, c_max);
         if (matches[0].a_thresh < 1.0f)
            non_clip = nir_ior(&b, non_clip, nir_fge(&b, a_def, nir_imm_float(&b, matches[0].a_thresh)));
         nir_def *valid_premul = nir_iand(&b, nir_fge(&b, a_def, nir_imm_float(&b, (float)matches[0].eps)),
                                          non_clip);
         fast_cond = nir_ior(&b, zero_a, valid_premul);
      }
      nir_if *guard = nir_push_if(&b, fast_cond);
      guard->control = nir_selection_control_dont_flatten;
         nir_def *fast[4];
         for (unsigned i = 0; i < count; i++)
            fast[i] = nir_bcsel(&b, zero_a, zero, c_defs[i]);
      nir_push_else(&b, NULL);
         nir_def *a_safe_def = nir_fmax(&b, a_def, nir_imm_float(&b, (float)matches[0].eps));
         nir_def *rcp_a = nir_frcp(&b, a_safe_def);
         nir_def *slow[4];
         for (unsigned i = 0; i < count; i++) {
            const struct native_inv_pow_match *m = &matches[i];
            nir_def *u = nir_fmul(&b, c_defs[i], rcp_a);
            nir_def *u_pos = nir_fmax(&b, u, zero);
            nir_def *pw1 = nir_bcsel(&b, nir_flt(&b, zero, u_pos),
                                     nir_fexp2(&b, nir_fmul_imm(&b, nir_flog2(&b, u_pos), m->p)),
                                     zero);
            nir_def *lin = nir_fadd_imm(&b, nir_fmul_imm(&b, pw1, (float)m->s), (float)m->o);
            nir_def *lin_p = nir_fmul(&b, lin, a_def);
            nir_def *mat_v = nir_fadd_imm(&b, nir_fmul_imm(&b, lin_p, (float)m->k_m), (float)m->t_m);
            nir_def *cl = nir_fmax(&b, mat_v, zero);
            if (m->has_max)
               cl = nir_fmin(&b, cl, nir_imm_float(&b, (float)m->max_val));
            nir_def *unpre = nir_fmul(&b, cl, rcp_a);
            nir_def *v = nir_fadd_imm(&b, nir_fmul_imm(&b, unpre, (float)m->inv_s), (float)m->inv_b);
            nir_def *v_pos = nir_fmax(&b, v, zero);
            nir_def *pw2 = nir_bcsel(&b, nir_flt(&b, zero, v_pos),
                                     nir_fexp2(&b, nir_fmul_imm(&b, nir_flog2(&b, v_pos), m->q)),
                                     zero);
            slow[i] = nir_fmul(&b, pw2, a_def);
         }
      nir_pop_if(&b, NULL);
      for (unsigned i = 0; i < count; i++) {
         nir_def *res = nir_if_phi(&b, fast[i], slow[i]);
         nir_def_replace(&matches[i].out->def, res);
      }
      progress = true;
      break;
   }

   if (progress) {
      nir_progress(true, impl, nir_metadata_none);
      nir_opt_dce(shader);
   }
   return progress;
}

static bool native_scalar_is_one(nir_scalar s)
{
   return nir_scalar_is_const(s) && nir_scalar_as_float(s) == 1.0f;
}

static bool native_scalar_is_zero(nir_scalar s)
{
   return nir_scalar_is_const(s) && nir_scalar_as_float(s) == 0.0f;
}

static bool native_scalar_is_fneg_of(nir_scalar s, nir_scalar target)
{
   if (native_scalar_op(s, nir_op_fneg))
      return nir_scalar_equal(nir_scalar_chase_alu_src(s, 0), target);
   if (nir_scalar_is_const(s) && nir_scalar_is_const(target))
      return nir_scalar_as_float(s) == -nir_scalar_as_float(target);
   return false;
}

/* Match (1.0 - t) in NIR algebraic forms. */
static bool native_match_one_minus(nir_scalar s, nir_scalar *t_out)
{
   if (native_scalar_op(s, nir_op_fsub)) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (native_scalar_is_one(a)) {
         *t_out = b;
         return true;
      }
   } else if (native_scalar_op(s, nir_op_fadd)) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (native_scalar_is_one(a) && native_scalar_op(b, nir_op_fneg)) {
         *t_out = nir_scalar_chase_alu_src(b, 0);
         return true;
      }
      if (native_scalar_is_one(b) && native_scalar_op(a, nir_op_fneg)) {
         *t_out = nir_scalar_chase_alu_src(a, 0);
         return true;
      }
   }
   return false;
}

/* Match (B - A) in NIR algebraic forms. */
static bool native_match_fsub_of(nir_scalar s, nir_scalar a_expect, nir_scalar *b_out)
{
   if (native_scalar_op(s, nir_op_fsub)) {
      nir_scalar x = nir_scalar_chase_alu_src(s, 0);
      nir_scalar y = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_equal(y, a_expect)) {
         *b_out = x;
         return true;
      }
   } else if (native_scalar_op(s, nir_op_fadd)) {
      nir_scalar x = nir_scalar_chase_alu_src(s, 0);
      nir_scalar y = nir_scalar_chase_alu_src(s, 1);
      if (native_scalar_is_fneg_of(y, a_expect)) {
         *b_out = x;
         return true;
      }
      if (native_scalar_is_fneg_of(x, a_expect)) {
         *b_out = y;
         return true;
      }
   }
   return false;
}

/* Prove scalar s is finite and rooted in bounded clamping (fsat/fmin+fmax) or
 * finite constants/fsign so multiplying by 0.0 (at t == 1.0) cannot discard NaN/Inf. */
static bool native_scalar_is_clamped_finite(nir_scalar s, unsigned depth, bool *saw_clamp)
{
   if (!depth || s.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(s))
      return isfinite(nir_scalar_as_float(s));
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      return intr->intrinsic == nir_intrinsic_load_preamble;
   }
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_fsat:
      *saw_clamp = true;
      return true;
   case nir_op_fsign:
      return true;
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_mov:
      return native_scalar_is_clamped_finite(nir_scalar_chase_alu_src(s, 0), depth - 1, saw_clamp);
   case nir_op_fmin:
   case nir_op_fmax: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      bool ca = nir_scalar_is_const(a) && isfinite(nir_scalar_as_float(a));
      bool cb = nir_scalar_is_const(b) && isfinite(nir_scalar_as_float(b));
      if (ca || cb) {
         /* A two-sided finite clamp fmin(fmax(x, lo), hi) or fmax(fmin(x, hi), lo)
          * is always bounded and finite regardless of x. */
         nir_op inner_op = alu->op == nir_op_fmin ? nir_op_fmax : nir_op_fmin;
         nir_scalar other = ca ? b : a;
         if (native_scalar_op(other, inner_op)) {
            nir_scalar ia = nir_scalar_chase_alu_src(other, 0);
            nir_scalar ib = nir_scalar_chase_alu_src(other, 1);
            if ((nir_scalar_is_const(ia) && isfinite(nir_scalar_as_float(ia))) ||
                (nir_scalar_is_const(ib) && isfinite(nir_scalar_as_float(ib)))) {
               *saw_clamp = true;
               return true;
            }
         }
         *saw_clamp = true;
      }
      return native_scalar_is_clamped_finite(a, depth - 1, saw_clamp) &&
             native_scalar_is_clamped_finite(b, depth - 1, saw_clamp);
   }
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
      return native_scalar_is_clamped_finite(nir_scalar_chase_alu_src(s, 0), depth - 1, saw_clamp) &&
             native_scalar_is_clamped_finite(nir_scalar_chase_alu_src(s, 1), depth - 1, saw_clamp);
   case nir_op_ffma:
   case nir_op_flrp:
      return native_scalar_is_clamped_finite(nir_scalar_chase_alu_src(s, 0), depth - 1, saw_clamp) &&
             native_scalar_is_clamped_finite(nir_scalar_chase_alu_src(s, 1), depth - 1, saw_clamp) &&
             native_scalar_is_clamped_finite(nir_scalar_chase_alu_src(s, 2), depth - 1, saw_clamp);
   case nir_op_bcsel:
      return native_scalar_is_clamped_finite(nir_scalar_chase_alu_src(s, 1), depth - 1, saw_clamp) &&
             native_scalar_is_clamped_finite(nir_scalar_chase_alu_src(s, 2), depth - 1, saw_clamp);
   default:
      return false;
   }
}

static bool native_alu_is_sfu(nir_op op)
{
   switch (op) {
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_flog2:
   case nir_op_fexp2:
   case nir_op_fsin:
   case nir_op_fcos:
      return true;
   default:
      return false;
   }
}

struct native_lazy_mix_root {
   nir_alu_instr *mix_alu;
   nir_scalar a;
   nir_scalar a2;
   nir_scalar t;
   nir_scalar fast_val;
   bool fast_is_zero;
   bool has_a2;
};

static bool native_match_fused_product_mix(nir_alu_instr *alu, nir_scalar s0,
                                           nir_scalar s1, nir_scalar s2,
                                           struct native_lazy_mix_root *out)
{
   if (!native_scalar_op(s2, nir_op_fmul))
      return false;
   nir_alu_instr *mul = nir_instr_as_alu(nir_def_instr(s2.def));
   if (mul->def.num_components != 1 || nir_alu_instr_is_exact(mul))
      return false;
   nir_scalar m[2] = {
      nir_scalar_chase_alu_src(s2, 0),
      nir_scalar_chase_alu_src(s2, 1),
   };
   for (unsigned side = 0; side < 2; side++) {
      nir_scalar t = m[side];
      nir_scalar d = m[1 - side];
      if (!native_scalar_op(d, nir_op_ffma))
         continue;
      nir_alu_instr *dalu = nir_instr_as_alu(nir_def_instr(d.def));
      if (dalu->def.num_components != 1 || nir_alu_instr_is_exact(dalu))
         continue;
      nir_scalar d0 = nir_scalar_chase_alu_src(d, 0);
      nir_scalar d1 = nir_scalar_chase_alu_src(d, 1);
      nir_scalar d2 = nir_scalar_chase_alu_src(d, 2);
      bool neg_match =
         (native_scalar_is_fneg_of(d0, s0) && nir_scalar_equal(d1, s1)) ||
         (native_scalar_is_fneg_of(d1, s0) && nir_scalar_equal(d0, s1)) ||
         (nir_scalar_equal(d0, s0) && native_scalar_is_fneg_of(d1, s1)) ||
         (nir_scalar_equal(d1, s0) && native_scalar_is_fneg_of(d0, s1));
      if (neg_match) {
         *out = (struct native_lazy_mix_root){
            .mix_alu = alu, .a = s0, .a2 = s1, .t = t,
            .fast_val = d2, .fast_is_zero = false, .has_a2 = true,
         };
         return true;
      }
   }
   return false;
}

static bool native_match_unfused_fadd_mix(nir_alu_instr *alu, nir_scalar a, nir_scalar term,
                                          struct native_lazy_mix_root *out)
{
   if (native_scalar_op(term, nir_op_fmul)) {
      nir_scalar m0 = nir_scalar_chase_alu_src(term, 0);
      nir_scalar m1 = nir_scalar_chase_alu_src(term, 1);
      if (native_scalar_is_fneg_of(m0, a)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = a, .t = m1, .fast_is_zero = true };
         return true;
      }
      if (native_scalar_is_fneg_of(m1, a)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = a, .t = m0, .fast_is_zero = true };
         return true;
      }
      if (nir_scalar_equal(m0, a) && native_scalar_op(m1, nir_op_fneg)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = a, .t = nir_scalar_chase_alu_src(m1, 0), .fast_is_zero = true };
         return true;
      }
      if (nir_scalar_equal(m1, a) && native_scalar_op(m0, nir_op_fneg)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = a, .t = nir_scalar_chase_alu_src(m0, 0), .fast_is_zero = true };
         return true;
      }
      nir_scalar b;
      if (native_match_fsub_of(m0, a, &b)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = a, .t = m1, .fast_val = b, .fast_is_zero = false };
         return true;
      }
      if (native_match_fsub_of(m1, a, &b)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = a, .t = m0, .fast_val = b, .fast_is_zero = false };
         return true;
      }
   } else if (native_scalar_op(term, nir_op_fneg)) {
      nir_scalar inner = nir_scalar_chase_alu_src(term, 0);
      if (native_scalar_op(inner, nir_op_fmul)) {
         nir_scalar m0 = nir_scalar_chase_alu_src(inner, 0);
         nir_scalar m1 = nir_scalar_chase_alu_src(inner, 1);
         if (nir_scalar_equal(m0, a)) {
            *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = a, .t = m1, .fast_is_zero = true };
            return true;
         }
         if (nir_scalar_equal(m1, a)) {
            *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = a, .t = m0, .fast_is_zero = true };
            return true;
         }
      }
   }
   return false;
}

static bool native_match_lazy_mix_alu(nir_alu_instr *alu, struct native_lazy_mix_root *out)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 32 || nir_alu_instr_is_exact(alu))
      return false;
   nir_scalar root = nir_get_scalar(&alu->def, 0);
   if (alu->op == nir_op_ffma) {
      nir_scalar s0 = nir_scalar_chase_alu_src(root, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(root, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(root, 2);
      if (native_scalar_is_fneg_of(s0, s2)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = s2, .t = s1, .fast_is_zero = true };
         return true;
      }
      if (native_scalar_is_fneg_of(s1, s2)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = s2, .t = s0, .fast_is_zero = true };
         return true;
      }
      if (nir_scalar_equal(s0, s2) && native_scalar_op(s1, nir_op_fneg)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = s2, .t = nir_scalar_chase_alu_src(s1, 0), .fast_is_zero = true };
         return true;
      }
      if (nir_scalar_equal(s1, s2) && native_scalar_op(s0, nir_op_fneg)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = s2, .t = nir_scalar_chase_alu_src(s0, 0), .fast_is_zero = true };
         return true;
      }
      nir_scalar b;
      if (native_match_fsub_of(s0, s2, &b)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = s2, .t = s1, .fast_val = b, .fast_is_zero = false };
         return true;
      }
      if (native_match_fsub_of(s1, s2, &b)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = s2, .t = s0, .fast_val = b, .fast_is_zero = false };
         return true;
      }
      if (native_match_fused_product_mix(alu, s0, s1, s2, out))
         return true;
   } else if (alu->op == nir_op_fadd) {
      nir_scalar s0 = nir_scalar_chase_alu_src(root, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(root, 1);
      if (native_match_unfused_fadd_mix(alu, s0, s1, out))
         return true;
      if (native_match_unfused_fadd_mix(alu, s1, s0, out))
         return true;
   } else if (alu->op == nir_op_fsub) {
      nir_scalar s0 = nir_scalar_chase_alu_src(root, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(root, 1);
      if (native_scalar_op(s1, nir_op_fmul)) {
         nir_scalar m0 = nir_scalar_chase_alu_src(s1, 0);
         nir_scalar m1 = nir_scalar_chase_alu_src(s1, 1);
         if (nir_scalar_equal(m0, s0)) {
            *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = s0, .t = m1, .fast_is_zero = true };
            return true;
         }
         if (nir_scalar_equal(m1, s0)) {
            *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = s0, .t = m0, .fast_is_zero = true };
            return true;
         }
      }
   } else if (alu->op == nir_op_fmul) {
      nir_scalar s0 = nir_scalar_chase_alu_src(root, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(root, 1);
      nir_scalar t;
      if (native_match_one_minus(s1, &t)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = s0, .t = t, .fast_is_zero = true };
         return true;
      }
      if (native_match_one_minus(s0, &t)) {
         *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = s1, .t = t, .fast_is_zero = true };
         return true;
      }
   } else if (alu->op == nir_op_flrp) {
      nir_scalar s0 = nir_scalar_chase_alu_src(root, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(root, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(root, 2);
      *out = (struct native_lazy_mix_root){ .mix_alu = alu, .a = s0, .t = s2, .fast_val = s1, .fast_is_zero = false };
      return true;
   }
   return false;
}

static bool native_lazy_mix_root_is_clamped(const struct native_lazy_mix_root *r,
                                            const bool *is_uniform)
{
   bool saw_clamp = false;
   if (r->has_a2) {
      bool a_var = !nir_scalar_is_const(r->a) && !is_uniform[r->a.def->index];
      bool a2_var = !nir_scalar_is_const(r->a2) && !is_uniform[r->a2.def->index];
      if (!a_var && !a2_var)
         return false;
      if (!native_scalar_is_clamped_finite(r->a, 16, &saw_clamp) ||
          !native_scalar_is_clamped_finite(r->a2, 16, &saw_clamp))
         return false;
      return saw_clamp;
   }
   if (nir_scalar_is_const(r->a) || is_uniform[r->a.def->index])
      return false;
   return native_scalar_is_clamped_finite(r->a, 16, &saw_clamp) && saw_clamp;
}

struct native_hoist_ctx {
   nir_block *block;
   nir_instr **order;
   unsigned block_count;
   unsigned last_pos;
   const bool *in_cone;
   bool *mark;
   bool *ok;
};

static bool native_collect_hoist_src(nir_src *src, void *state)
{
   struct native_hoist_ctx *ctx = state;
   nir_instr *def_i = nir_def_instr(src->ssa);
   if (def_i->block != ctx->block)
      return true;
   unsigned pos = def_i->index - ctx->order[0]->index;
   if (pos >= ctx->block_count || ctx->order[pos] != def_i) {
      *ctx->ok = false;
      return false;
   }
   if (pos <= ctx->last_pos) {
      if (ctx->in_cone[pos]) {
         *ctx->ok = false;
         return false;
      }
      return true;
   }
   ctx->mark[pos] = true;
   return true;
}

static void native_rewrite_uses_except(nir_def *old_def, nir_def *new_def, const nir_instr *keep)
{
   nir_foreach_use_including_if_safe(src, old_def) {
      if (!nir_src_is_if(src) && nir_src_parent_instr(src) == keep)
         continue;
      nir_src_rewrite(src, new_def);
   }
}

/* Generic lazy-mix operand sinking: when an expensive, pure, derivative-free
 * varying-dependent subgraph A only feeds mix(A, B, t) or A * (1 - t) and is
 * provably finite, sink A behind a real non-flattened hardware branch on
 * (t == 1.0) while leaving uniform-only math in the entry block for the
 * fragment preamble. */
static bool native_sink_lazy_mix_operands(nir_shader *shader)
{
   if (nir_is_rounding_mode_rtz(shader->info.float_controls_execution_mode, 32) ||
       shader->info.float_controls_execution_mode)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool progress = false;

   for (unsigned pass = 0; pass < 2; pass++) {
      nir_index_ssa_defs(impl);
      nir_index_instrs(impl);
      unsigned nssa = impl->ssa_alloc;
      if (!nssa || nssa > 4096)
         break;

      bool *is_uniform = calloc(nssa, sizeof(bool));
      if (!is_uniform)
         break;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const) {
               is_uniform[nir_instr_as_load_const(instr)->def.index] = true;
            } else if (instr->type == nir_instr_type_undef) {
               is_uniform[nir_instr_as_undef(instr)->def.index] = true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_preamble)
                  is_uniform[intr->def.index] = true;
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               bool all_u = true;
               for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
                  if (!is_uniform[alu->src[i].src.ssa->index]) {
                     all_u = false;
                     break;
                  }
               }
               is_uniform[alu->def.index] = all_u;
            }
         }
      }

      bool transformed = false;
      nir_foreach_block(block, impl) {
         if (block->cf_node.parent != &impl->cf_node)
            continue;
         unsigned block_count = 0;
         nir_foreach_instr(instr, block)
            block_count++;
         if (block_count < 16 || block_count > 1024)
            continue;

         nir_instr **order = malloc(block_count * sizeof(*order));
         bool *in_cone = calloc(block_count, sizeof(bool));
         bool *pinned = calloc(nssa, sizeof(bool));
         if (!order || !in_cone || !pinned) {
            free(order);
            free(in_cone);
            free(pinned);
            continue;
         }
         unsigned pos = 0;
         nir_foreach_instr(instr, block)
            order[pos++] = instr;

         /* Scan candidate lazy-mix roots grouped by shared scalar weight t. */
         for (unsigned idx = 0; idx < block_count && !transformed; idx++) {
            if (order[idx]->type != nir_instr_type_alu)
               continue;
            struct native_lazy_mix_root first_r;
            if (!native_match_lazy_mix_alu(nir_instr_as_alu(order[idx]), &first_r))
               continue;
            if (nir_scalar_is_const(first_r.t) || is_uniform[first_r.t.def->index])
               continue;
            if (!native_lazy_mix_root_is_clamped(&first_r, is_uniform))
               continue;

            struct native_lazy_mix_root roots[4];
            unsigned ridx[4];
            unsigned rcount = 0;
            roots[rcount] = first_r;
            ridx[rcount++] = idx;

            /* Collect up to 3 additional independent sibling channels sharing exact same t. */
            for (unsigned j = idx + 1; j < block_count && rcount < ARRAY_SIZE(roots); j++) {
               if (order[j]->type != nir_instr_type_alu)
                  continue;
               struct native_lazy_mix_root r;
               if (!native_match_lazy_mix_alu(nir_instr_as_alu(order[j]), &r))
                  continue;
               if (!nir_scalar_equal(r.t, first_r.t) ||
                   !native_lazy_mix_root_is_clamped(&r, is_uniform))
                  continue;
               bool sibling_ok = true;
               for (unsigned k = 0; sibling_ok && k < rcount; k++) {
                  nir_foreach_use_including_if(use, &roots[k].mix_alu->def) {
                     if (nir_src_is_if(use))
                        continue;
                     nir_instr *parent = nir_src_parent_instr(use);
                     if (parent->block == block && parent->index <= order[j]->index) {
                        sibling_ok = false;
                        break;
                     }
                  }
               }
               if (!sibling_ok)
                  continue;
               roots[rcount] = r;
               ridx[rcount++] = j;
            }

            unsigned last_pos = ridx[rcount - 1];
            nir_alu_instr *last_mix = roots[rcount - 1].mix_alu;

            memset(in_cone, 0, block_count * sizeof(bool));
            memset(pinned, 0, nssa * sizeof(bool));
            pinned[first_r.t.def->index] = true;
            for (unsigned k = 0; k < rcount; k++) {
               in_cone[ridx[k]] = true;
               if (!roots[k].fast_is_zero)
                  pinned[roots[k].fast_val.def->index] = true;
            }

            /* Reverse topological pass over block[0..last_pos] to collect the
             * maximal exclusive varying-dependent pure-ALU backward cone.
             * Moving exact/preserve:inf,nan ALU inside the branch preserves
             * identical execution when t != 1.0 and is dead at t == 1.0. */
            unsigned cone_alu = 0, cone_sfu = 0;
            for (int p = (int)last_pos - 1; p >= 0; p--) {
               if (in_cone[p] || order[p]->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(order[p]);
               if (pinned[alu->def.index] || is_uniform[alu->def.index])
                  continue;
               if (list_is_empty(&alu->def.uses))
                  continue;
               bool all_in_cone = true;
               nir_foreach_use_including_if(use, &alu->def) {
                  if (nir_src_is_if(use)) {
                     all_in_cone = false;
                     break;
                  }
                  nir_instr *u = nir_src_parent_instr(use);
                  if (u->block != block || u->index > last_mix->instr.index) {
                     all_in_cone = false;
                     break;
                  }
                  unsigned upos = u->index - order[0]->index;
                  if (upos >= block_count || order[upos] != u || !in_cone[upos]) {
                     all_in_cone = false;
                     break;
                  }
               }
               if (!all_in_cone)
                  continue;
               in_cone[p] = true;
               if (alu->op != nir_op_mov && alu->op != nir_op_fneg && alu->op != nir_op_vec2 &&
                   alu->op != nir_op_vec3 && alu->op != nir_op_vec4)
                  cone_alu++;
               if (native_alu_is_sfu(alu->op))
                  cone_sfu++;
            }

            if (cone_alu < 12 && !(cone_sfu >= 1 && cone_alu >= 6))
               continue;

            /* Double-check t and all fast_val definitions remain outside in_cone. */
            bool dom_ok = true;
            nir_instr *t_instr = nir_def_instr(first_r.t.def);
            if (t_instr->block == block) {
               unsigned tpos = t_instr->index - order[0]->index;
               if (tpos < block_count && order[tpos] == t_instr && in_cone[tpos])
                  dom_ok = false;
            }
            for (unsigned k = 0; dom_ok && k < rcount; k++) {
               if (roots[k].fast_is_zero)
                  continue;
               nir_instr *fi = nir_def_instr(roots[k].fast_val.def);
               if (fi->block == block) {
                  unsigned fpos = fi->index - order[0]->index;
                  if (fpos < block_count && order[fpos] == fi && in_cone[fpos])
                     dom_ok = false;
               }
            }
            if (!dom_ok)
               continue;

            /* Hoist up to 2 unconditional post-mix smp_pco calls (and their pure
             * coord/descriptor prep) before the branch when they do not depend
             * on the sunk cone or mix roots and no side-effect/discard intervenes.
             * This lets PCO schedule SMP early in B0 and hide texture latency
             * behind B0's ALU/SFU work. */
            nir_builder b = nir_builder_at(nir_after_instr(&last_mix->instr));
            bool *hoist = calloc(block_count, sizeof(bool));
            if (hoist) {
               unsigned hoisted_smps = 0;
               for (unsigned k = last_pos + 1; k < block_count && hoisted_smps < 2; k++) {
                  nir_instr *ki = order[k];
                  if (ki->type == nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ki);
                     if (intr->intrinsic == nir_intrinsic_demote ||
                         intr->intrinsic == nir_intrinsic_demote_if ||
                         intr->intrinsic == nir_intrinsic_terminate ||
                         intr->intrinsic == nir_intrinsic_terminate_if ||
                         intr->intrinsic == nir_intrinsic_load_output ||
                         intr->intrinsic == nir_intrinsic_store_output ||
                         intr->intrinsic == nir_intrinsic_store_ssbo ||
                         intr->intrinsic == nir_intrinsic_store_global ||
                         intr->intrinsic == nir_intrinsic_image_store ||
                         intr->intrinsic == nir_intrinsic_image_deref_store ||
                         intr->intrinsic == nir_intrinsic_barrier)
                        break;
                     if (intr->intrinsic != nir_intrinsic_smp_pco)
                        continue;
                     bool *mark = calloc(block_count, sizeof(bool));
                     if (!mark)
                        break;
                     mark[k] = true;
                     bool ok_hoist = true;
                     for (int q = (int)k; q > (int)last_pos && ok_hoist; q--) {
                        if (!mark[q])
                           continue;
                        nir_instr *qi = order[q];
                        if (q != (int)k) {
                           if (qi->type == nir_instr_type_alu ||
                               qi->type == nir_instr_type_load_const ||
                               qi->type == nir_instr_type_undef) {
                              /* pure value */
                           } else if (qi->type == nir_instr_type_intrinsic &&
                                      nir_instr_as_intrinsic(qi)->intrinsic == nir_intrinsic_load_preamble) {
                              /* uniform descriptor / constant */
                           } else {
                              ok_hoist = false;
                              break;
                           }
                        }
                        nir_foreach_src(qi, native_collect_hoist_src, &(struct native_hoist_ctx){
                           .block = block, .order = order, .block_count = block_count,
                           .last_pos = last_pos, .in_cone = in_cone, .mark = mark, .ok = &ok_hoist,
                        });
                     }
                     if (ok_hoist) {
                        for (unsigned q = last_pos + 1; q <= k; q++) {
                           if (mark[q] && !hoist[q]) {
                              hoist[q] = true;
                              nir_instr_move(b.cursor, order[q]);
                              b.cursor = nir_after_instr(order[q]);
                           }
                        }
                        hoisted_smps++;
                     }
                     free(mark);
                  }
               }
               free(hoist);
            }

            /* Emit non-empty then-branch if (t != 1.0) { cone; } else { } so
             * PCO fuses pcmp directly and interior pixels jump over the cone. */
            nir_def *t_def = nir_channel(&b, first_r.t.def, first_r.t.comp);
            nir_def *fast_defs[4];
            for (unsigned k = 0; k < rcount; k++) {
               fast_defs[k] = roots[k].fast_is_zero
                  ? nir_imm_float(&b, 0.0f)
                  : nir_channel(&b, roots[k].fast_val.def, roots[k].fast_val.comp);
            }
            nir_if *guard = nir_push_if(&b, nir_fneu_imm(&b, t_def, 1.0f));
            guard->control = nir_selection_control_dont_flatten;
            for (unsigned p = 0; p <= last_pos; p++) {
               if (!in_cone[p])
                  continue;
               nir_instr_move(b.cursor, order[p]);
               b.cursor = nir_after_instr(order[p]);
            }
            nir_push_else(&b, NULL);
            nir_pop_if(&b, NULL);
            for (unsigned k = 0; k < rcount; k++) {
               nir_def *phi = nir_if_phi(&b, &roots[k].mix_alu->def, fast_defs[k]);
               native_rewrite_uses_except(&roots[k].mix_alu->def, phi, nir_def_instr(phi));
            }
            transformed = true;
            progress = true;
         }

         free(order);
         free(in_cone);
         free(pinned);
         if (transformed)
            break;
      }

      free(is_uniform);
      if (!transformed)
         break;
      nir_progress(true, impl, nir_metadata_none);
   }

   if (progress)
      nir_opt_dce(shader);
   return progress;
}

static bool lower_native_point_size(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PSIZ)
      return false;
   if (data) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_src_rewrite(&intr->src[0], nir_imm_float(b, *(const float *)data));
   } else {
      nir_instr_remove(&intr->instr);
   }
   return true;
}

struct native_constants {
   unsigned dwords, base;
   unsigned promote_base;
   unsigned ubo_base;
   uint32_t ubos;
   bool valid, default_in_memory;
   const struct pvr_native_constant_stage *specialized;
   const struct pvr_native_ubo_promote *promote;
};

static nir_mem_access_size_align
native_ubo_64bit_access_size(nir_intrinsic_op intrin, uint8_t bytes, uint8_t bit_size,
                             uint32_t align_mul, uint32_t align_offset,
                             bool offset_is_const, enum gl_access_qualifier access,
                             const void *data)
{
   return (nir_mem_access_size_align){
      .num_components = bit_size < 32 ? 1 : MIN2(4, bytes / 4),
      .bit_size = 32,
      .align = 4,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

static void native_lower_64bit_ubo(nir_shader *nir)
{
   if (!nir)
      return;
   bool has_non32_ubo = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_ubo && intr->def.bit_size != 32) {
               has_non32_ubo = true;
               break;
            }
         }
         if (has_non32_ubo)
            break;
      }
      if (has_non32_ubo)
         break;
   }
   if (!has_non32_ubo)
      return;
   const nir_lower_mem_access_bit_sizes_options opts = {
      .callback = native_ubo_64bit_access_size,
      .modes = nir_var_mem_ubo,
   };
   if (nir_lower_mem_access_bit_sizes(nir, &opts))
      nir_opt_constant_folding(nir);
}

static bool
native_parse_indexed_ubo_offset(nir_def *offset, nir_def **idx,
                                unsigned *base_bytes, unsigned *stride_bytes)
{
   *base_bytes = 0;
   if (offset->num_components != 1 || offset->bit_size != 32)
      return false;
   if (nir_def_instr(offset)->type == nir_instr_type_alu) {
      nir_alu_instr *add = nir_instr_as_alu(nir_def_instr(offset));
      if (add->op == nir_op_iadd) {
         if (nir_src_is_const(add->src[0].src) && add->src[1].swizzle[0] == 0) {
            *base_bytes = nir_src_comp_as_uint(add->src[0].src, add->src[0].swizzle[0]);
            offset = add->src[1].src.ssa;
         } else if (nir_src_is_const(add->src[1].src) && add->src[0].swizzle[0] == 0) {
            *base_bytes = nir_src_comp_as_uint(add->src[1].src, add->src[1].swizzle[0]);
            offset = add->src[0].src.ssa;
         }
      }
   }
   if (offset->num_components != 1 || nir_def_instr(offset)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *scale = nir_instr_as_alu(nir_def_instr(offset));
   if (scale->op == nir_op_ishl && nir_src_is_const(scale->src[1].src) &&
       scale->src[0].swizzle[0] == 0 && scale->src[0].src.ssa->num_components == 1) {
      unsigned shift = nir_src_comp_as_uint(scale->src[1].src, scale->src[1].swizzle[0]);
      if (shift < 2 || shift > 10)
         return false;
      *stride_bytes = 1u << shift;
      *idx = scale->src[0].src.ssa;
      return true;
   }
   if (scale->op == nir_op_imul) {
      if (nir_src_is_const(scale->src[1].src) && scale->src[0].swizzle[0] == 0 &&
          scale->src[0].src.ssa->num_components == 1) {
         *stride_bytes = nir_src_comp_as_uint(scale->src[1].src, scale->src[1].swizzle[0]);
         *idx = scale->src[0].src.ssa;
         return *stride_bytes >= 4 && !(*stride_bytes & 3);
      }
      if (nir_src_is_const(scale->src[0].src) && scale->src[1].swizzle[0] == 0 &&
          scale->src[1].src.ssa->num_components == 1) {
         *stride_bytes = nir_src_comp_as_uint(scale->src[0].src, scale->src[0].swizzle[0]);
         *idx = scale->src[1].src.ssa;
         return *stride_bytes >= 4 && !(*stride_bytes & 3);
      }
   }
   return false;
}

static nir_def *
native_select_ubo_elem(nir_builder *b, const nir_intrinsic_instr *intr, nir_def *idx,
                       unsigned base_bytes, unsigned stride_bytes,
                       unsigned first, unsigned last)
{
   if (first == last) {
      unsigned byte_off = base_bytes + first * stride_bytes;
      return nir_load_ubo(b, intr->num_components, 32, nir_imm_int(b, 0),
                          nir_imm_int(b, byte_off),
                          .align_mul = 4, .align_offset = 0,
                          .range_base = byte_off,
                          .range = intr->num_components * sizeof(uint32_t));
   }
   unsigned mid = first + (last - first) / 2;
   nir_def *lo = native_select_ubo_elem(b, intr, idx, base_bytes, stride_bytes, first, mid);
   nir_def *hi = native_select_ubo_elem(b, intr, idx, base_bytes, stride_bytes, mid + 1, last);
   return nir_bcsel(b, nir_ule_imm(b, idx, mid), lo, hi);
}

struct native_indexed_ubo_ctx {
   struct hash_table *range;
   unsigned dwords;
};

static bool
native_lower_indexed_default_ubo_instr(nir_builder *b, nir_intrinsic_instr *intr, void *state)
{
   bool vec4 = intr->intrinsic == nir_intrinsic_load_ubo_vec4;
   if (intr->intrinsic != nir_intrinsic_load_ubo && !vec4)
      return false;
   if (!nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0]) != 0 ||
       nir_src_is_const(intr->src[1]) || intr->def.bit_size != 32 ||
       intr->num_components > 4 ||
       (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT)))
      return false;

   struct native_indexed_ubo_ctx *ctx = state;
   nir_def *idx = NULL;
   unsigned base_bytes = 0, stride_bytes = 0;
   if (vec4) {
      idx = intr->src[1].ssa;
      if (idx->num_components != 1 || idx->bit_size != 32)
         return false;
      base_bytes = nir_intrinsic_base(intr) * 16 + nir_intrinsic_component(intr) * 4;
      stride_bytes = 16;
   } else if (!native_parse_indexed_ubo_offset(intr->src[1].ssa, &idx, &base_bytes, &stride_bytes)) {
      return false;
   }

   unsigned max_idx = nir_unsigned_upper_bound(b->shader, ctx->range, nir_get_scalar(idx, 0));
   if (max_idx > 7)
      return false;
   uint64_t end_bytes = (uint64_t)base_bytes + (uint64_t)max_idx * stride_bytes +
                        (uint64_t)intr->num_components * sizeof(uint32_t);
   if ((base_bytes & 3) || (stride_bytes & 3) || !stride_bytes ||
       end_bytes > (uint64_t)ctx->dwords * sizeof(uint32_t))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *sel = native_select_ubo_elem(b, intr, idx, base_bytes, stride_bytes, 0, max_idx);
   nir_def_replace(&intr->def, sel);
   return true;
}

static void
native_lower_indexed_default_ubos(nir_shader *shader, unsigned dwords, bool default_in_memory)
{
   if (default_in_memory || !dwords)
      return;
   bool has_dynamic_default = false;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_load_ubo ||
                 intr->intrinsic == nir_intrinsic_load_ubo_vec4) &&
                nir_src_is_const(intr->src[0]) && nir_src_as_uint(intr->src[0]) == 0 &&
                !nir_src_is_const(intr->src[1])) {
               has_dynamic_default = true;
               break;
            }
         }
         if (has_dynamic_default)
            break;
      }
      if (has_dynamic_default)
         break;
   }
   if (!has_dynamic_default)
      return;
   struct native_indexed_ubo_ctx ctx = {
      .range = _mesa_pointer_hash_table_create(NULL),
      .dwords = dwords,
   };
   if (nir_shader_intrinsics_pass(shader, native_lower_indexed_default_ubo_instr,
                                  nir_metadata_control_flow, &ctx)) {
      nir_opt_cse(shader);
      nir_opt_dce(shader);
   }
   _mesa_hash_table_destroy(ctx.range, NULL);
}

static bool
native_const_ubo_dword_range(const nir_intrinsic_instr *intr, unsigned *binding_out,
                             unsigned *base_dword_out, unsigned *count_out)
{
   bool vec4 = intr->intrinsic == nir_intrinsic_load_ubo_vec4;
   if (intr->intrinsic != nir_intrinsic_load_ubo && !vec4)
      return false;
   if (!nir_src_is_const(intr->src[0]) || !nir_src_is_const(intr->src[1]) ||
       intr->def.bit_size != 32 || intr->num_components > 4 ||
       (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT)))
      return false;
   unsigned binding = nir_src_as_uint(intr->src[0]);
   if (binding & PVR_NATIVE_UBO_FROM_FRAG) {
      unsigned fb = binding & ~PVR_NATIVE_UBO_FROM_FRAG;
      if (fb > PVR_NATIVE_UBO_COUNT)
         return false;
   } else if (!binding || binding > PVR_NATIVE_UBO_COUNT) {
      return false;
   }
   uint64_t offset = nir_src_as_uint(intr->src[1]);
   if (vec4)
      offset = (offset + nir_intrinsic_base(intr)) * 16 + nir_intrinsic_component(intr) * 4;
   if ((offset & 3) || offset + (uint64_t)intr->num_components * 4 > PVR_NATIVE_UBO_MAX_BYTES)
      return false;
   *binding_out = binding;
   *base_dword_out = (unsigned)(offset / 4);
   *count_out = intr->num_components;
   return true;
}

static bool
native_find_promoted_ubo(const struct pvr_native_ubo_promote *plan,
                         unsigned binding, unsigned base_dword, unsigned count,
                         unsigned *dst_dword)
{
   if (!plan || !plan->range_count)
      return false;
   if (binding & PVR_NATIVE_UBO_FROM_FRAG) {
      if (!(plan->frag_binding_mask & BITFIELD_BIT(binding & ~PVR_NATIVE_UBO_FROM_FRAG)))
         return false;
   } else if (!(plan->binding_mask & BITFIELD_BIT(binding))) {
      return false;
   }
   for (unsigned i = 0; i < plan->range_count; i++) {
      const struct pvr_native_ubo_promote_range *r = &plan->ranges[i];
      if (r->binding == binding && base_dword >= r->src_dword &&
          base_dword + count <= (unsigned)r->src_dword + r->count) {
         *dst_dword = r->dst_dword + (base_dword - r->src_dword);
         return true;
      }
   }
   return false;
}

static bool
native_ubo_key_less(uint32_t a, uint32_t b)
{
   bool af = ((a >> 16) & PVR_NATIVE_UBO_FROM_FRAG) != 0;
   bool bf = ((b >> 16) & PVR_NATIVE_UBO_FROM_FRAG) != 0;
   if (af != bf)
      return af;
   return a < b;
}

static void
native_plan_ubo_promote(nir_shader *shader, unsigned budget_dwords,
                        struct pvr_native_ubo_promote *plan)
{
   *plan = (struct pvr_native_ubo_promote){0};
   if (!budget_dwords)
      return;
   if (budget_dwords > PVR_NATIVE_UBO_PROMOTE_MAX_DWORDS)
      budget_dwords = PVR_NATIVE_UBO_PROMOTE_MAX_DWORDS;

   uint32_t keys[512];
   unsigned key_count = 0;
   for (unsigned pass = 0; pass < 2; pass++) {
      nir_foreach_function_impl(impl, shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               unsigned binding, base_dword, count;
               if (!native_const_ubo_dword_range(nir_instr_as_intrinsic(instr),
                                                 &binding, &base_dword, &count))
                  continue;
               bool is_frag = (binding & PVR_NATIVE_UBO_FROM_FRAG) != 0;
               if ((pass == 0) != is_frag)
                  continue;
               for (unsigned c = 0; c < count; c++) {
                  uint32_t key = (binding << 16) | (base_dword + c);
                  bool dup = false;
                  for (unsigned k = 0; k < key_count; k++) {
                     if (keys[k] == key) {
                        dup = true;
                        break;
                     }
                  }
                  if (!dup && key_count < ARRAY_SIZE(keys))
                     keys[key_count++] = key;
               }
            }
         }
      }
   }
   if (!key_count)
      return;

   for (unsigned i = 1; i < key_count; i++) {
      uint32_t key = keys[i];
      unsigned j = i;
      while (j > 0 && native_ubo_key_less(key, keys[j - 1])) {
         keys[j] = keys[j - 1];
         j--;
      }
      keys[j] = key;
   }

   unsigned idx = 0;
   while (idx < key_count && plan->range_count < PVR_NATIVE_UBO_PROMOTE_RANGES) {
      unsigned binding = keys[idx] >> 16;
      unsigned start = keys[idx] & 0xffffu;
      unsigned len = 1;
      while (idx + len < key_count && len < 255 &&
             (keys[idx + len] >> 16) == binding &&
             (keys[idx + len] & 0xffffu) == start + len)
         len++;
      idx += len;
      if (plan->total_dwords + len > budget_dwords)
         continue;
      plan->ranges[plan->range_count++] = (struct pvr_native_ubo_promote_range){
         .binding = binding,
         .src_dword = start,
         .dst_dword = plan->total_dwords,
         .count = len,
      };
      plan->total_dwords += len;
      if (binding & PVR_NATIVE_UBO_FROM_FRAG)
         plan->frag_binding_mask |= BITFIELD_BIT(binding & ~PVR_NATIVE_UBO_FROM_FRAG);
      else
         plan->binding_mask |= BITFIELD_BIT(binding);
   }
}

static uint32_t native_ubo_mask(nir_shader *shader, bool default_in_memory,
                                const struct pvr_native_ubo_promote *promote)
{
   uint32_t mask = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_ubo && intr->intrinsic != nir_intrinsic_load_ubo_vec4)
               continue;
            unsigned pbind, pdw, pcnt, pdst;
            if (promote && native_const_ubo_dword_range(intr, &pbind, &pdw, &pcnt) &&
                native_find_promoted_ubo(promote, pbind, pdw, pcnt, &pdst))
               continue;
            if (!nir_src_is_const(intr->src[0])) {
               /* Dynamic bindings index a dense descriptor table. */
               mask |= BITFIELD_MASK(PVR_NATIVE_UBO_COUNT + 1);
               continue;
            }
            if (nir_src_as_uint(intr->src[0]) > PVR_NATIVE_UBO_COUNT)
               return UINT32_MAX;
            unsigned binding = nir_src_as_uint(intr->src[0]);
            if (binding || default_in_memory || !nir_src_is_const(intr->src[1]))
               mask |= BITFIELD_BIT(binding);
         }
      }
   }
   return mask;
}

static nir_def *native_load_ubo(nir_builder *b, nir_intrinsic_instr *intr,
                                nir_def *descriptor, bool vec4)
{
   nir_def *offset = intr->src[1].ssa;
   if (vec4) {
      offset = nir_ishl_imm(b, nir_iadd_imm(b, offset, nir_intrinsic_base(intr)), 4);
      offset = nir_iadd_imm(b, offset, 4 * nir_intrinsic_component(intr));
   }
   unsigned size = intr->num_components * sizeof(uint32_t);
   nir_def *bound = nir_channel(b, descriptor, 2);
   nir_def *in_bounds = nir_iand(b, nir_uge_imm(b, bound, size),
                                  nir_uge(b, nir_iadd_imm(b, bound, -(int)size), offset));
   nir_push_if(b, in_bounds);
   nir_def *base_lo = nir_channel(b, descriptor, 0);
   nir_def *lo = nir_iadd(b, base_lo, offset);
   nir_def *hi = nir_iadd(b, nir_channel(b, descriptor, 1),
                           nir_b2i32(b, nir_ult(b, lo, base_lo)));
   nir_def *load = nir_load_global_2x32(b, intr->num_components, 32, nir_vec2(b, lo, hi),
                                        .access = ACCESS_NON_WRITEABLE,
                                        .align_mul = sizeof(uint32_t), .align_offset = 0);
   nir_push_else(b, NULL);
   nir_def *zero = nir_imm_zero(b, intr->num_components, 32);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, load, zero);
}

static bool lower_constants(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   bool vec4 = intr->intrinsic == nir_intrinsic_load_ubo_vec4;
   if (intr->intrinsic != nir_intrinsic_load_ubo && !vec4)
      return false;
   struct native_constants *constants = data;
   if (intr->def.bit_size != 32 || intr->num_components > 4 ||
       (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT))) {
      constants->valid = false;
      return false;
   }
   if (!nir_src_is_const(intr->src[0])) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *binding = intr->src[0].ssa;
      nir_def *descriptor = nir_imm_zero(b, PVR_NATIVE_UBO_DESCRIPTOR_DWORDS, 32);
      u_foreach_bit(slot, constants->ubos) {
         nir_def *value = nir_load_preamble(b, PVR_NATIVE_UBO_DESCRIPTOR_DWORDS, 32,
                  .base = constants->ubo_base + slot * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS);
         descriptor = nir_bcsel(b, nir_ieq_imm(b, binding, slot), value, descriptor);
      }
      nir_def_replace(&intr->def, native_load_ubo(b, intr, descriptor, vec4));
      return true;
   }
   unsigned pbind, pdw, pcnt, pdst;
   if (constants->promote && native_const_ubo_dword_range(intr, &pbind, &pdw, &pcnt) &&
       native_find_promoted_ubo(constants->promote, pbind, pdw, pcnt, &pdst)) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *load = nir_load_preamble(b, intr->num_components, 32,
                                        .base = constants->promote_base + pdst);
      nir_def_replace(&intr->def, load);
      return true;
   }
   unsigned binding = nir_src_as_uint(intr->src[0]);
   if (binding || constants->default_in_memory || !nir_src_is_const(intr->src[1])) {
      unsigned rank = util_bitcount(constants->ubos & BITFIELD_MASK(binding));
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *descriptor = nir_load_preamble(b, PVR_NATIVE_UBO_DESCRIPTOR_DWORDS, 32,
                  .base = constants->ubo_base + rank * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS);
      nir_def *load = native_load_ubo(b, intr, descriptor, vec4);
      nir_def_replace(&intr->def, load);
      return true;
   }
   uint64_t offset = nir_src_as_uint(intr->src[1]);
   if (vec4)
      offset = (offset + nir_intrinsic_base(intr)) * 16 + nir_intrinsic_component(intr) * 4;
   if ((offset & 3) || offset / 4 > constants->dwords ||
       intr->num_components > constants->dwords - offset / 4) {
      constants->valid = false;
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   unsigned base_word = offset / 4;
   nir_def *load = NULL;
   if (constants->specialized && constants->specialized->has_alias) {
      const struct pvr_native_constant_stage *stage = constants->specialized;
      nir_def *components[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < intr->num_components; i++) {
         unsigned word = base_word + i;
         if (stage->known[word]) {
            components[i] = nir_imm_int(b, stage->words[word]);
         } else {
            unsigned target = stage->alias[word] < word ? stage->alias[word] : word;
            if (target >= base_word && target < word)
               components[i] = components[target - base_word];
            else
               components[i] = nir_load_preamble(b, 1, 32, .base = constants->base + target);
         }
      }
      load = nir_vec(b, components, intr->num_components);
   } else {
      load = nir_load_preamble(b, intr->num_components, 32, .base = constants->base + base_word);
      if (constants->specialized) {
         const struct pvr_native_constant_stage *stage = constants->specialized;
         nir_def *components[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < intr->num_components; i++) {
            unsigned word = base_word + i;
            components[i] = stage->known[word] ? nir_imm_int(b, stage->words[word]) : nir_channel(b, load, i);
         }
         load = nir_vec(b, components, intr->num_components);
      }
   }
   nir_def_replace(&intr->def, load);
   return true;
}

static void reserve(pco_range *range, unsigned *cursor, unsigned count)
{
   range->start = *cursor;
   range->count = count;
   *cursor += count;
}

static unsigned slot_size(nir_shader *shader, nir_variable_mode mode, unsigned location)
{
   unsigned total = 0;
   nir_foreach_variable_with_modes(var, shader, mode) {
      if (var->data.location == location)
         total += glsl_count_dword_slots(var->type, false);
   }
   return total;
}


/* Fold non-exact sqrt(a * a) -> fabs(a). Under explicit float controls, require
 * a to be bounded in [0, 1] (or NaN) by ffract/fsat so squaring cannot overflow. */
static bool native_fold_bounded_sqrt_square_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const bool default_fp = data && *(const bool *)data;
   if (nir_alu_instr_is_exact(alu) || alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   nir_scalar inner;
   bool preserve_inf = (alu->fp_math_ctrl & nir_fp_preserve_inf) != 0;
   if (alu->op == nir_op_fsqrt) {
      inner = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   } else if (alu->op == nir_op_frcp) {
      nir_scalar rsq = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      if (!nir_scalar_is_alu(rsq) || nir_scalar_alu_op(rsq) != nir_op_frsq)
         return false;
      const nir_alu_instr *rsq_alu = nir_instr_as_alu(nir_def_instr(rsq.def));
      if (nir_alu_instr_is_exact(rsq_alu))
         return false;
      preserve_inf |= (rsq_alu->fp_math_ctrl & nir_fp_preserve_inf) != 0;
      inner = nir_scalar_chase_alu_src(rsq, 0);
   } else {
      return false;
   }

   if (!nir_scalar_is_alu(inner) || nir_scalar_alu_op(inner) != nir_op_fmul)
      return false;
   const nir_alu_instr *inner_alu = nir_instr_as_alu(nir_def_instr(inner.def));
   if (nir_alu_instr_is_exact(inner_alu))
      return false;
   preserve_inf |= (inner_alu->fp_math_ctrl & nir_fp_preserve_inf) != 0;

   nir_scalar s0 = nir_scalar_chase_alu_src(inner, 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(inner, 1);
   if (s0.def != s1.def || s0.comp != s1.comp)
      return false;

   bool bounded = nir_scalar_is_alu(s0) &&
                  (nir_scalar_alu_op(s0) == nir_op_ffract ||
                   nir_scalar_alu_op(s0) == nir_op_fsat);
   if (!bounded && (!default_fp || preserve_inf))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *val = nir_channel(b, s0.def, s0.comp);
   nir_def *res = nir_fabs(b, val);
   nir_def_rewrite_uses(&alu->def, res);
   nir_instr_remove(&alu->instr);
   return true;
}

static bool native_scalar_is_nonneg(nir_scalar s, unsigned depth)
{
   if (depth > 4)
      return false;
   if (nir_scalar_is_const(s)) {
      float v = nir_scalar_as_float(s);
      return v >= 0.0f && !isnan(v);
   }
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_fabs:
   case nir_op_fsat:
   case nir_op_fexp2:
      return true;
   case nir_op_fmul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      return (s0.def == s1.def && s0.comp == s1.comp) ||
             (native_scalar_is_nonneg(s0, depth + 1) &&
              native_scalar_is_nonneg(s1, depth + 1));
   }
   case nir_op_fadd:
      return native_scalar_is_nonneg(nir_scalar_chase_alu_src(s, 0), depth + 1) &&
             native_scalar_is_nonneg(nir_scalar_chase_alu_src(s, 1), depth + 1);
   case nir_op_ffma: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      return native_scalar_is_nonneg(s2, depth + 1) &&
             ((s0.def == s1.def && s0.comp == s1.comp) ||
              (native_scalar_is_nonneg(s0, depth + 1) &&
               native_scalar_is_nonneg(s1, depth + 1)));
   }
   case nir_op_fmax:
      return native_scalar_is_nonneg(nir_scalar_chase_alu_src(s, 0), depth + 1) ||
             native_scalar_is_nonneg(nir_scalar_chase_alu_src(s, 1), depth + 1);
   case nir_op_fmin:
      return native_scalar_is_nonneg(nir_scalar_chase_alu_src(s, 0), depth + 1) &&
             native_scalar_is_nonneg(nir_scalar_chase_alu_src(s, 1), depth + 1);
   default:
      return false;
   }
}

static bool native_scalar_is_strictly_pos(nir_scalar s, unsigned depth)
{
   if (depth > 4)
      return false;
   if (nir_scalar_is_const(s)) {
      float v = nir_scalar_as_float(s);
      return isfinite(v) && v > 0.0f;
   }
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_fadd: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      return (native_scalar_is_strictly_pos(s0, depth + 1) &&
              native_scalar_is_nonneg(s1, depth + 1)) ||
             (native_scalar_is_nonneg(s0, depth + 1) &&
              native_scalar_is_strictly_pos(s1, depth + 1));
   }
   case nir_op_fmax:
      return native_scalar_is_strictly_pos(nir_scalar_chase_alu_src(s, 0), depth + 1) ||
             native_scalar_is_strictly_pos(nir_scalar_chase_alu_src(s, 1), depth + 1);
   default:
      return false;
   }
}

static bool native_extract_sqrt_arg(nir_scalar s, nir_scalar *arg, nir_scalar *existing_rsq)
{
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (nir_alu_instr_is_exact(alu) ||
       (alu->fp_math_ctrl & (nir_fp_preserve_inf | nir_fp_preserve_signed_zero)))
      return false;
   if (alu->op == nir_op_fsqrt) {
      *arg = nir_scalar_chase_alu_src(s, 0);
      if (existing_rsq)
         *existing_rsq = (nir_scalar){0};
      return true;
   }
   if (alu->op == nir_op_frcp) {
      nir_scalar rsq = nir_scalar_chase_alu_src(s, 0);
      if (!nir_scalar_is_alu(rsq) || nir_scalar_alu_op(rsq) != nir_op_frsq ||
          rsq.def->bit_size != 32)
         return false;
      const nir_alu_instr *rsq_alu = nir_instr_as_alu(nir_def_instr(rsq.def));
      if (nir_alu_instr_is_exact(rsq_alu) ||
          (rsq_alu->fp_math_ctrl & (nir_fp_preserve_inf | nir_fp_preserve_signed_zero)))
         return false;
      *arg = nir_scalar_chase_alu_src(rsq, 0);
      if (existing_rsq)
         *existing_rsq = rsq;
      return true;
   }
   return false;
}

/* Fold sqrt(x) * sqrt(x) -> x when x is provably non-negative (e.g. dot(v, v)). */
static bool native_fold_sqrt_self_mul_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const bool default_fp = data && *(const bool *)data;
   if (!default_fp || alu->op != nir_op_fmul || nir_alu_instr_is_exact(alu) ||
       (alu->fp_math_ctrl & nir_fp_preserve_inf) ||
       alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   if (s0.def != s1.def || s0.comp != s1.comp)
      return false;

   nir_scalar arg;
   if (!native_extract_sqrt_arg(s0, &arg, NULL) || !native_scalar_is_nonneg(arg, 0))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *res = nir_channel(b, arg.def, arg.comp);
   nir_def_rewrite_uses(&alu->def, res);
   nir_instr_remove(&alu->instr);
   return true;
}

/* Replace 2-SFU sqrt lowering frcp(frsq(x)) with 1-SFU x * frsq(x), returning
 * x directly for x == 0.0 and x == +inf where 0 * +inf / +inf * 0 yields NaN. */
static bool native_lower_rcp_rsq_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const bool default_fp = data && *(const bool *)data;
   if (!default_fp || (alu->op != nir_op_fsqrt && alu->op != nir_op_frcp) ||
       alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   nir_scalar arg, existing_rsq = {0};
   if (!native_extract_sqrt_arg(nir_get_scalar(&alu->def, 0), &arg, &existing_rsq))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *x = nir_channel(b, arg.def, arg.comp);
   nir_def *rsq = existing_rsq.def ? nir_channel(b, existing_rsq.def, existing_rsq.comp) :
                                     nir_frsq(b, x);
   nir_def *prod = nir_fmul(b, x, rsq);
   nir_def *is_inf = nir_ieq_imm(b, x, 0x7f800000u);
   nir_def *is_special = native_scalar_is_strictly_pos(arg, 0) ? is_inf :
                         nir_ior(b, nir_feq_imm(b, x, 0.0f), is_inf);
   nir_def *res = nir_bcsel(b, is_special, x, prod);
   nir_def_rewrite_uses(&alu->def, res);
   nir_instr_remove(&alu->instr);
   return true;
}

static bool native_scalar_equal(nir_scalar a, nir_scalar b)
{
   return a.def == b.def && a.comp == b.comp;
}

static bool native_alu_is_relaxed_scalar_op(const nir_alu_instr *alu, nir_op op)
{
   return alu->op == op && !nir_alu_instr_is_exact(alu) &&
          !(alu->fp_math_ctrl & (nir_fp_preserve_inf | nir_fp_preserve_nan)) &&
          alu->def.bit_size == 32 && alu->def.num_components == 1;
}

/* Reassociate shared scalar factors across sibling product chains in a block:
 *   ((X_k * S1) * S2) -> X_k * (S1 * S2)
 * when >= 2 sibling chains share the exact same (S1, S2) pair. */
static bool native_reassociate_shared_mul(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_index_instrs(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *outer = nir_instr_as_alu(instr);
         if (!native_alu_is_relaxed_scalar_op(outer, nir_op_fmul))
            continue;

         bool matched = false;
         for (unsigned side = 0; side < 2 && !matched; side++) {
            nir_scalar inner_s = nir_scalar_resolved(outer->src[side].src.ssa,
                                                     outer->src[side].swizzle[0]);
            nir_scalar s2 = nir_scalar_resolved(outer->src[1 - side].src.ssa,
                                                outer->src[1 - side].swizzle[0]);
            if (!nir_scalar_is_alu(inner_s) || !list_is_singular(&inner_s.def->uses))
               continue;
            nir_alu_instr *inner = nir_instr_as_alu(nir_def_instr(inner_s.def));
            if (inner->instr.block != block ||
                !native_alu_is_relaxed_scalar_op(inner, nir_op_fmul))
               continue;
            if (list_is_singular(&s2.def->uses))
               continue;

            unsigned s2_uses = 0;
            nir_foreach_use(u, s2.def) {
               if (++s2_uses > 32)
                  break;
            }
            if (s2_uses > 32)
               continue;

            for (unsigned iside = 0; iside < 2 && !matched; iside++) {
               nir_scalar s1 = nir_scalar_chase_alu_src(inner_s, iside);
               nir_scalar x = nir_scalar_chase_alu_src(inner_s, 1 - iside);
               if (native_scalar_equal(s1, s2) || list_is_singular(&s1.def->uses))
                  continue;

               nir_alu_instr *siblings[16];
               nir_scalar sib_x[16];
               unsigned sib_count = 0;

               nir_foreach_use(u, s2.def) {
                  nir_instr *parent = nir_src_parent_instr(u);
                  if (parent == &outer->instr || parent->block != block ||
                      parent->index <= outer->instr.index ||
                      parent->type != nir_instr_type_alu)
                     continue;
                  nir_alu_instr *o2 = nir_instr_as_alu(parent);
                  if (!native_alu_is_relaxed_scalar_op(o2, nir_op_fmul))
                     continue;
                  for (unsigned os = 0; os < 2; os++) {
                     nir_scalar o2_s2 = nir_scalar_resolved(o2->src[os].src.ssa,
                                                            o2->src[os].swizzle[0]);
                     if (!native_scalar_equal(o2_s2, s2))
                        continue;
                     nir_scalar i2_s = nir_scalar_resolved(o2->src[1 - os].src.ssa,
                                                           o2->src[1 - os].swizzle[0]);
                     if (!nir_scalar_is_alu(i2_s) || !list_is_singular(&i2_s.def->uses))
                        continue;
                     nir_alu_instr *i2 = nir_instr_as_alu(nir_def_instr(i2_s.def));
                     if (i2->instr.block != block ||
                         !native_alu_is_relaxed_scalar_op(i2, nir_op_fmul))
                        continue;
                     nir_scalar i2_a = nir_scalar_chase_alu_src(i2_s, 0);
                     nir_scalar i2_b = nir_scalar_chase_alu_src(i2_s, 1);
                     nir_scalar y = {0};
                     if (native_scalar_equal(i2_a, s1))
                        y = i2_b;
                     else if (native_scalar_equal(i2_b, s1))
                        y = i2_a;
                     else
                        continue;
                     bool dup = false;
                     for (unsigned k = 0; k < sib_count; k++)
                        if (siblings[k] == o2)
                           dup = true;
                     if (!dup && sib_count < ARRAY_SIZE(siblings)) {
                        siblings[sib_count] = o2;
                        sib_x[sib_count] = y;
                        sib_count++;
                     }
                     break;
                  }
               }

               if (!sib_count)
                  continue;

               nir_builder b = nir_builder_at(nir_before_instr(&outer->instr));
               nir_def *prod = nir_fmul(&b, nir_channel(&b, s1.def, s1.comp),
                                        nir_channel(&b, s2.def, s2.comp));
               nir_def *new_outer = nir_fmul(&b, nir_channel(&b, x.def, x.comp), prod);
               nir_def_rewrite_uses(&outer->def, new_outer);
               for (unsigned k = 0; k < sib_count; k++) {
                  b.cursor = nir_before_instr(&siblings[k]->instr);
                  nir_def *new_sib = nir_fmul(&b, nir_channel(&b, sib_x[k].def, sib_x[k].comp), prod);
                  nir_def_rewrite_uses(&siblings[k]->def, new_sib);
               }
               matched = true;
               progress = true;
            }
         }
      }
   }

   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

static bool native_scalar_is_single_use_exp2(nir_scalar s, nir_scalar *arg)
{
   if (!nir_scalar_is_alu(s) || !list_is_singular(&s.def->uses))
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (!native_alu_is_relaxed_scalar_op(alu, nir_op_fexp2))
      return false;
   *arg = nir_scalar_chase_alu_src(s, 0);
   return true;
}

/* Fold exp2(a) * exp2(b) -> exp2(a + b) and (X * exp2(a)) * exp2(b) -> X * exp2(a + b). */
static bool native_fold_exp2_mul_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const bool default_fp = data && *(const bool *)data;
   if (!default_fp || !native_alu_is_relaxed_scalar_op(alu, nir_op_fmul))
      return false;

   nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   nir_scalar a, b_arg;

   if (native_scalar_is_single_use_exp2(s0, &a) &&
       native_scalar_is_single_use_exp2(s1, &b_arg)) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *res = nir_fexp2(b, nir_fadd(b, nir_channel(b, a.def, a.comp),
                                           nir_channel(b, b_arg.def, b_arg.comp)));
      nir_def_rewrite_uses(&alu->def, res);
      nir_instr_remove(&alu->instr);
      return true;
   }

   for (unsigned side = 0; side < 2; side++) {
      nir_scalar exp_s = side ? s1 : s0;
      nir_scalar mul_s = side ? s0 : s1;
      if (!native_scalar_is_single_use_exp2(exp_s, &b_arg))
         continue;
      if (!nir_scalar_is_alu(mul_s) || !list_is_singular(&mul_s.def->uses))
         continue;
      const nir_alu_instr *inner = nir_instr_as_alu(nir_def_instr(mul_s.def));
      if (!native_alu_is_relaxed_scalar_op(inner, nir_op_fmul))
         continue;
      nir_scalar m0 = nir_scalar_chase_alu_src(mul_s, 0);
      nir_scalar m1 = nir_scalar_chase_alu_src(mul_s, 1);
      nir_scalar x;
      if (native_scalar_is_single_use_exp2(m0, &a))
         x = m1;
      else if (native_scalar_is_single_use_exp2(m1, &a))
         x = m0;
      else
         continue;

      b->cursor = nir_before_instr(&alu->instr);
      nir_def *sum = nir_fadd(b, nir_channel(b, a.def, a.comp),
                              nir_channel(b, b_arg.def, b_arg.comp));
      nir_def *res = nir_fmul(b, nir_channel(b, x.def, x.comp), nir_fexp2(b, sum));
      nir_def_rewrite_uses(&alu->def, res);
      nir_instr_remove(&alu->instr);
      return true;
   }

   return false;
}

static bool native_unwrap_single_use_mul(nir_scalar s, nir_scalar *a, nir_scalar *b, bool *neg)
{
   *neg = false;
   if (nir_scalar_is_alu(s) && list_is_singular(&s.def->uses)) {
      const nir_alu_instr *n = nir_instr_as_alu(nir_def_instr(s.def));
      if (native_alu_is_relaxed_scalar_op(n, nir_op_fneg)) {
         *neg = true;
         s = nir_scalar_chase_alu_src(s, 0);
      }
   }
   if (!nir_scalar_is_alu(s) || !list_is_singular(&s.def->uses))
      return false;
   const nir_alu_instr *m = nir_instr_as_alu(nir_def_instr(s.def));
   if (!native_alu_is_relaxed_scalar_op(m, nir_op_fmul))
      return false;
   *a = nir_scalar_chase_alu_src(s, 0);
   *b = nir_scalar_chase_alu_src(s, 1);
   return true;
}

/* Distributive factoring for single-use products: a*x + a*y -> a*(x + y). */
static bool native_factor_common_mul_add_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const bool default_fp = data && *(const bool *)data;
   if (!default_fp || !native_alu_is_relaxed_scalar_op(alu, nir_op_fadd))
      return false;

   nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   nir_scalar a0, b0, a1, b1;
   bool neg0, neg1;
   if (!native_unwrap_single_use_mul(s0, &a0, &b0, &neg0) ||
       !native_unwrap_single_use_mul(s1, &a1, &b1, &neg1))
      return false;

   nir_scalar c, x, y;
   if (native_scalar_equal(a0, a1)) {
      c = a0; x = b0; y = b1;
   } else if (native_scalar_equal(a0, b1)) {
      c = a0; x = b0; y = a1;
   } else if (native_scalar_equal(b0, a1)) {
      c = b0; x = a0; y = b1;
   } else if (native_scalar_equal(b0, b1)) {
      c = b0; x = a0; y = a1;
   } else {
      return false;
   }

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *xd = nir_channel(b, x.def, x.comp);
   nir_def *yd = nir_channel(b, y.def, y.comp);
   if (neg0)
      xd = nir_fneg(b, xd);
   if (neg1)
      yd = nir_fneg(b, yd);
   nir_def *res = nir_fmul(b, nir_channel(b, c.def, c.comp), nir_fadd(b, xd, yd));
   nir_def_rewrite_uses(&alu->def, res);
   nir_instr_remove(&alu->instr);
   return true;
}

/* Simplify (a +/- b) / a -> 1.0 +/- b * rcp(a) and (b - a) / a -> b * rcp(a) - 1.0.
 * When a is defined in a dominating block (e.g. a flat varying or loop-invariant
 * uniform), place frcp(a) right after a's definition so loop-invariant reciprocals
 * hoist out of loops and become eligible for cross-stage VS hoisting. */
static bool
native_fold_div_sub_same_denom_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const bool default_fp = data && *(const bool *)data;
   if (!default_fp || alu->def.bit_size != 32 || alu->def.num_components != 1 ||
       nir_alu_instr_is_exact(alu) || (alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;

   nir_scalar num = {0}, den = {0};
   nir_def *existing_rcp = NULL;
   if (alu->op == nir_op_fdiv) {
      num = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      den = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   } else if (alu->op == nir_op_fmul) {
      nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      if (nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == nir_op_frcp) {
         num = s0;
         den = nir_scalar_chase_alu_src(s1, 0);
         existing_rcp = s1.def;
      } else if (nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_frcp) {
         num = s1;
         den = nir_scalar_chase_alu_src(s0, 0);
         existing_rcp = s0.def;
      } else {
         return false;
      }
   } else {
      return false;
   }

   if (!nir_scalar_is_alu(num) || num.def->bit_size != 32)
      return false;
   nir_alu_instr *nalu = nir_instr_as_alu(nir_def_instr(num.def));
   if (nir_alu_instr_is_exact(nalu) || (nalu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;

   nir_scalar other = {0};
   float bias = 0.0f;
   bool neg_other = false;
   if (nalu->op == nir_op_fsub) {
      nir_scalar n0 = nir_scalar_chase_alu_src(num, 0);
      nir_scalar n1 = nir_scalar_chase_alu_src(num, 1);
      if (nir_scalar_equal(n0, den)) {
         bias = 1.0f; other = n1; neg_other = true;
      } else if (nir_scalar_equal(n1, den)) {
         bias = -1.0f; other = n0; neg_other = false;
      } else {
         return false;
      }
   } else if (nalu->op == nir_op_fadd) {
      nir_scalar n0 = nir_scalar_chase_alu_src(num, 0);
      nir_scalar n1 = nir_scalar_chase_alu_src(num, 1);
      bool n0_neg = false, n1_neg = false;
      nir_scalar u0 = n0, u1 = n1;
      if (nir_scalar_is_alu(u0) && nir_scalar_alu_op(u0) == nir_op_fneg) {
         n0_neg = true;
         u0 = nir_scalar_chase_alu_src(u0, 0);
      }
      if (nir_scalar_is_alu(u1) && nir_scalar_alu_op(u1) == nir_op_fneg) {
         n1_neg = true;
         u1 = nir_scalar_chase_alu_src(u1, 0);
      }
      if (nir_scalar_equal(u0, den)) {
         bias = n0_neg ? -1.0f : 1.0f;
         other = n1;
         neg_other = false;
      } else if (nir_scalar_equal(u1, den)) {
         bias = n1_neg ? -1.0f : 1.0f;
         other = n0;
         neg_other = false;
      } else {
         return false;
      }
   } else {
      return false;
   }

   nir_def *rcp_def = existing_rcp;
   if (!rcp_def) {
      nir_instr *den_instr = nir_def_instr(den.def);
      if (den_instr->type == nir_instr_type_phi)
         b->cursor = nir_after_phis(den_instr->block);
      else
         b->cursor = nir_after_instr(den_instr);
      rcp_def = nir_frcp(b, nir_channel(b, den.def, den.comp));
   }

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *other_def = nir_channel(b, other.def, other.comp);
   if (neg_other)
      other_def = nir_fneg(b, other_def);
   nir_def *res = nir_ffma(b, other_def, rcp_def, nir_imm_float(b, bias));
   nir_def_replace(&alu->def, res);
   return true;
}

static bool native_alu_hoist_flat_ok(nir_op op, bool *is_sfu)
{
   *is_sfu = false;
   switch (op) {
   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fsat:
   case nir_op_flrp:
   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4:
      return true;
   case nir_op_fdiv:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin:
   case nir_op_fcos:
      *is_sfu = true;
      return true;
   default:
      return false;
   }
}

/* Hoist pure FS arithmetic subgraphs whose leaves are solely flat-interpolated
 * varyings, constants, and promotable FS UBO/uniform reads into the vertex
 * shader, exporting only the frontier results as flat varyings. */
static bool
native_hoist_fs_flat_to_vs(nir_shader *vert, nir_shader *frag,
                           unsigned vs_budget_dwords,
                           unsigned fragment_constant_dwords)
{
   if (vert->info.float_controls_execution_mode ||
       frag->info.float_controls_execution_mode ||
       vert->info.has_transform_feedback_varyings)
      return false;

   nir_function_impl *vimpl = nir_shader_get_entrypoint(vert);
   nir_function_impl *fimpl = nir_shader_get_entrypoint(frag);
   nir_block *vs_last = nir_impl_last_block(vimpl);
   if (vs_last->cf_node.parent != &vimpl->cf_node)
      return false;

   /* Map each flat-interpolated FS input variable to its unique unconditional
    * VS store in vs_last. */
   struct flat_var_map {
      nir_variable *in_var;
      nir_variable *out_var;
      nir_intrinsic_instr *vs_store;
      unsigned loc;
      unsigned comps;
   } flat_vars[32];
   unsigned flat_count = 0;

   nir_foreach_shader_in_variable(in_var, frag) {
      int loc = in_var->data.location;
      if (loc < VARYING_SLOT_VAR0 || loc >= 64 ||
          in_var->data.interpolation != INTERP_MODE_FLAT ||
          in_var->data.location_frac || in_var->data.patch ||
          in_var->data.per_primitive || in_var->data.invariant ||
          !glsl_type_is_vector_or_scalar(in_var->type) ||
          glsl_get_bit_size(in_var->type) != 32)
         continue;
      unsigned comps = glsl_get_vector_elements(in_var->type);
      if (!comps || comps > 4 || flat_count >= ARRAY_SIZE(flat_vars))
         continue;

      nir_variable *out_var = nir_find_variable_with_location(vert, nir_var_shader_out, loc);
      if (!out_var || out_var->data.location_frac || out_var->data.invariant ||
          !glsl_type_is_vector_or_scalar(out_var->type) ||
          glsl_get_bit_size(out_var->type) != 32 ||
          glsl_get_vector_elements(out_var->type) < comps)
         continue;

      /* Verify in_var is read only via plain load_deref. */
      bool plain_reads = true;
      nir_foreach_block(block, fimpl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_var || d->var != in_var)
               continue;
            nir_foreach_use(use, &d->def) {
               nir_instr *u = nir_src_parent_instr(use);
               if (u->type != nir_instr_type_intrinsic ||
                   nir_instr_as_intrinsic(u)->intrinsic != nir_intrinsic_load_deref)
                  plain_reads = false;
            }
         }
      }
      if (!plain_reads)
         continue;

      /* Verify out_var has exactly one full-mask store in vs_last. */
      nir_intrinsic_instr *vs_store = NULL;
      unsigned store_count = 0;
      bool other_use = false;
      nir_foreach_block(block, vimpl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_var || d->var != out_var)
               continue;
            nir_foreach_use(use, &d->def) {
               nir_instr *u = nir_src_parent_instr(use);
               if (u->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(u)->intrinsic == nir_intrinsic_store_deref &&
                   nir_instr_as_intrinsic(u)->src[0].ssa == &d->def) {
                  vs_store = nir_instr_as_intrinsic(u);
                  store_count++;
               } else {
                  other_use = true;
               }
            }
         }
      }
      if (store_count != 1 || other_use || vs_store->instr.block != vs_last ||
          vs_store->src[1].ssa->bit_size != 32 ||
          vs_store->src[1].ssa->num_components < comps ||
          (nir_intrinsic_write_mask(vs_store) & BITFIELD_MASK(comps)) != BITFIELD_MASK(comps))
         continue;

      flat_vars[flat_count++] = (struct flat_var_map){
         .in_var = in_var,
         .out_var = out_var,
         .vs_store = vs_store,
         .loc = (unsigned)loc,
         .comps = comps,
      };
   }
   if (!flat_count)
      return false;

   nir_index_ssa_defs(fimpl);
   unsigned nssa = fimpl->ssa_alloc;
   if (!nssa || nssa > 4096)
      return false;

   uint8_t *state = rzalloc_array(NULL, uint8_t, nssa);
   nir_instr **def_instrs = rzalloc_array(NULL, nir_instr *, nssa);
   int8_t *flat_idx_of_def = ralloc_array(NULL, int8_t, nssa);
   bool *in_subgraph = rzalloc_array(NULL, bool, nssa);
   nir_def **vs_map = rzalloc_array(NULL, nir_def *, nssa);
   if (!state || !def_instrs || !flat_idx_of_def || !in_subgraph || !vs_map) {
      ralloc_free(state);
      ralloc_free(def_instrs);
      ralloc_free(flat_idx_of_def);
      ralloc_free(in_subgraph);
      ralloc_free(vs_map);
      return false;
   }
   memset(flat_idx_of_def, -1, nssa);

   /* Classify top-level FS SSA defs: 1 = const/promotable UBO, 2 = depends on flat varying. */
   nir_foreach_block(block, fimpl) {
      if (block->cf_node.parent != &fimpl->cf_node)
         continue;
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || def->index >= nssa)
            continue;
         def_instrs[def->index] = instr;
         if (def->bit_size != 32 || def->num_components > 4)
            continue;

         if (instr->type == nir_instr_type_load_const) {
            state[def->index] = 1;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_deref) {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (d && d->deref_type == nir_deref_type_var) {
                  for (unsigned k = 0; k < flat_count; k++) {
                     if (d->var == flat_vars[k].in_var) {
                        state[def->index] = 2;
                        flat_idx_of_def[def->index] = (int8_t)k;
                        break;
                     }
                  }
               }
            } else if (intr->intrinsic == nir_intrinsic_load_ubo ||
                       intr->intrinsic == nir_intrinsic_load_ubo_vec4) {
               bool vec4 = intr->intrinsic == nir_intrinsic_load_ubo_vec4;
               if (nir_src_is_const(intr->src[0]) && nir_src_is_const(intr->src[1]) &&
                   !(nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT))) {
                  unsigned binding = nir_src_as_uint(intr->src[0]);
                  uint64_t offset = nir_src_as_uint(intr->src[1]);
                  if (vec4)
                     offset = (offset + nir_intrinsic_base(intr)) * 16 +
                              nir_intrinsic_component(intr) * 4;
                  bool ok = !(offset & 3) && binding <= PVR_NATIVE_UBO_COUNT &&
                            offset + (uint64_t)intr->num_components * 4 <= PVR_NATIVE_UBO_MAX_BYTES;
                  if (ok && binding == 0 &&
                      offset / 4 + intr->num_components > fragment_constant_dwords)
                     ok = false;
                  if (ok)
                     state[def->index] = 1;
               }
            }
         } else if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            bool is_sfu = false;
            if (nir_alu_instr_is_exact(alu) ||
                (alu->fp_math_ctrl & nir_fp_preserve_inf) ||
                !native_alu_hoist_flat_ok(alu->op, &is_sfu))
               continue;
            unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
            bool all_ok = true;
            bool any_flat = false;
            for (unsigned s = 0; s < nsrcs; s++) {
               nir_def *sdef = alu->src[s].src.ssa;
               if (!sdef || sdef->index >= nssa || !state[sdef->index]) {
                  all_ok = false;
                  break;
               }
               if (state[sdef->index] == 2)
                  any_flat = true;
            }
            if (all_ok)
               state[def->index] = any_flat ? 2 : 1;
         }
      }
   }

   /* Collect frontier roots: state==2 ALU defs that feed at least one non-state==2 user. */
   struct hoist_root {
      nir_def *def;
      uint8_t comp_mask;
      unsigned comp_count;
      unsigned out_base;
   } roots[12];
   unsigned root_count = 0;
   unsigned total_export_comps = 0;

   nir_foreach_block(block, fimpl) {
      if (block->cf_node.parent != &fimpl->cf_node)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         nir_def *def = &alu->def;
         if (def->index >= nssa || state[def->index] != 2)
            continue;
         if (alu->op == nir_op_mov || alu->op == nir_op_vec2 ||
             alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
            /* Do not emit bare copies/packs of raw flat inputs as roots. */
            bool has_compute = false;
            unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
            for (unsigned s = 0; s < nsrcs; s++) {
               nir_instr *si = def_instrs[alu->src[s].src.ssa->index];
               if (si && si->type == nir_instr_type_alu)
                  has_compute = true;
            }
            if (!has_compute)
               continue;
         }

         bool escapes = nir_def_used_by_if(def);
         uint8_t escape_mask = escapes ? BITFIELD_MASK(def->num_components) : 0;
         nir_foreach_use(use, def) {
            nir_instr *u = nir_src_parent_instr(use);
            nir_def *udef = nir_instr_def(u);
            if (!udef || udef->index >= nssa || state[udef->index] != 2) {
               escapes = true;
               if (u->type == nir_instr_type_alu)
                  escape_mask |= nir_alu_instr_src_read_mask(nir_instr_as_alu(u),
                                    (unsigned)((nir_alu_src *)container_of(use, nir_alu_src, src) -
                                               nir_instr_as_alu(u)->src));
               else
                  escape_mask |= BITFIELD_MASK(def->num_components);
            }
         }
         escape_mask &= BITFIELD_MASK(def->num_components);
         if (!escapes || !escape_mask)
            continue;
         unsigned cc = util_bitcount(escape_mask);
         if (root_count >= ARRAY_SIZE(roots) || total_export_comps + cc > 12)
            goto fail;
         roots[root_count++] = (struct hoist_root){
            .def = def,
            .comp_mask = escape_mask,
            .comp_count = cc,
            .out_base = total_export_comps,
         };
         total_export_comps += cc;
      }
   }

   if (!root_count)
      goto fail;

   /* Mark the backward dependency closure of all roots and tally savings + UBO dwords. */
   unsigned work[512];
   unsigned work_len = 0;
   for (unsigned r = 0; r < root_count; r++) {
      unsigned idx = roots[r].def->index;
      if (!in_subgraph[idx]) {
         in_subgraph[idx] = true;
         if (work_len < ARRAY_SIZE(work))
            work[work_len++] = idx;
      }
   }

   unsigned saved_alu = 0, saved_sfu = 0;
   uint32_t ubo_keys[64];
   unsigned ubo_key_count = 0;
   for (unsigned wi = 0; wi < work_len; wi++) {
      nir_instr *instr = def_instrs[work[wi]];
      if (!instr)
         goto fail;
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         bool is_sfu = false;
         if (!native_alu_hoist_flat_ok(alu->op, &is_sfu))
            goto fail;
         if (alu->op != nir_op_mov && alu->op != nir_op_vec2 &&
             alu->op != nir_op_vec3 && alu->op != nir_op_vec4) {
            saved_alu += alu->def.num_components;
            if (is_sfu)
               saved_sfu += alu->def.num_components;
         }
         unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < nsrcs; s++) {
            unsigned sidx = alu->src[s].src.ssa->index;
            if (!in_subgraph[sidx]) {
               in_subgraph[sidx] = true;
               if (work_len >= ARRAY_SIZE(work))
                  goto fail;
               work[work_len++] = sidx;
            }
         }
      } else if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_ubo ||
             intr->intrinsic == nir_intrinsic_load_ubo_vec4) {
            bool vec4 = intr->intrinsic == nir_intrinsic_load_ubo_vec4;
            unsigned binding = PVR_NATIVE_UBO_FROM_FRAG | nir_src_as_uint(intr->src[0]);
            uint64_t offset = nir_src_as_uint(intr->src[1]);
            if (vec4)
               offset = (offset + nir_intrinsic_base(intr)) * 16 +
                        nir_intrinsic_component(intr) * 4;
            unsigned base_dw = (unsigned)(offset / 4);
            for (unsigned c = 0; c < intr->num_components; c++) {
               uint32_t key = (binding << 16) | (base_dw + c);
               bool dup = false;
               for (unsigned k = 0; k < ubo_key_count; k++)
                  if (ubo_keys[k] == key) { dup = true; break; }
               if (!dup) {
                  if (ubo_key_count >= ARRAY_SIZE(ubo_keys))
                     goto fail;
                  ubo_keys[ubo_key_count++] = key;
               }
            }
         }
      }
   }

   if (saved_alu < 6 && saved_sfu < 1)
      goto fail;

   /* Count contiguous promoted UBO ranges required in VS. */
   unsigned ubo_ranges = 0;
   for (unsigned i = 1; i < ubo_key_count; i++) {
      uint32_t key = ubo_keys[i];
      unsigned j = i;
      while (j > 0 && ubo_keys[j - 1] > key) {
         ubo_keys[j] = ubo_keys[j - 1];
         j--;
      }
      ubo_keys[j] = key;
   }
   for (unsigned i = 0; i < ubo_key_count; ) {
      unsigned bnd = ubo_keys[i] >> 16;
      unsigned start = ubo_keys[i] & 0xffffu;
      unsigned len = 1;
      while (i + len < ubo_key_count && (ubo_keys[i + len] >> 16) == bnd &&
             (ubo_keys[i + len] & 0xffffu) == start + len)
         len++;
      i += len;
      ubo_ranges++;
   }
   if (ubo_key_count > MIN2(vs_budget_dwords, 48u) || ubo_ranges > 12)
      goto fail;

   /* Check VS output component budget and available varying slots. */
   uint64_t occupied = vert->info.outputs_written | frag->info.inputs_read;
   unsigned cur_vtxouts = 0;
   nir_foreach_shader_out_variable(v, vert) {
      if (v->data.location >= 0 && v->data.location < 64) {
         unsigned slots = glsl_count_attribute_slots(v->type, false);
         for (unsigned s = 0; s < slots && v->data.location + s < 64; s++)
            occupied |= BITFIELD64_BIT(v->data.location + s);
      }
      cur_vtxouts += glsl_count_dword_slots(v->type, false);
   }
   nir_foreach_shader_in_variable(v, frag) {
      if (v->data.location >= 0 && v->data.location < 64) {
         unsigned slots = glsl_count_attribute_slots(v->type, false);
         for (unsigned s = 0; s < slots && v->data.location + s < 64; s++)
            occupied |= BITFIELD64_BIT(v->data.location + s);
      }
   }

   /* Estimate freed flat varying components whose every use is inside the hoisted subgraph. */
   unsigned freed_comps = 0;
   for (unsigned k = 0; k < flat_count; k++) {
      bool still_needed = false;
      nir_foreach_block(block, fimpl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_deref)
               continue;
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (!d || d->deref_type != nir_deref_type_var || d->var != flat_vars[k].in_var)
               continue;
            nir_def *ld = &intr->def;
            if (nir_def_used_by_if(ld))
               still_needed = true;
            nir_foreach_use(use, ld) {
               nir_instr *u = nir_src_parent_instr(use);
               nir_def *udef = nir_instr_def(u);
               if (!udef || udef->index >= nssa || !in_subgraph[udef->index])
                  still_needed = true;
            }
         }
      }
      if (!still_needed)
         freed_comps += flat_vars[k].comps;
   }
   if (cur_vtxouts + total_export_comps > 28 + freed_comps ||
       total_export_comps > freed_comps + 8)
      goto fail;

   /* Allocate packed flat varying slots (up to 4 scalars per slot). */
   unsigned num_new_vars = DIV_ROUND_UP(total_export_comps, 4);
   nir_variable *vs_out_vars[4] = {0};
   nir_variable *fs_in_vars[4] = {0};
   unsigned slot_cursor = VARYING_SLOT_VAR0;
   for (unsigned nv = 0; nv < num_new_vars; nv++) {
      while (slot_cursor < MIN2(VARYING_SLOT_MAX, 64) &&
             (occupied & BITFIELD64_BIT(slot_cursor)))
         slot_cursor++;
      if (slot_cursor >= MIN2(VARYING_SLOT_MAX, 64))
         goto fail;
      occupied |= BITFIELD64_BIT(slot_cursor);
      unsigned comps = MIN2(4u, total_export_comps - nv * 4);
      const struct glsl_type *ty = glsl_vector_type(GLSL_TYPE_FLOAT, comps);
      vs_out_vars[nv] = nir_create_variable_with_location(vert, nir_var_shader_out, slot_cursor, ty);
      fs_in_vars[nv] = nir_create_variable_with_location(frag, nir_var_shader_in, slot_cursor, ty);
      vs_out_vars[nv]->data.interpolation = INTERP_MODE_FLAT;
      fs_in_vars[nv]->data.interpolation = INTERP_MODE_FLAT;
      slot_cursor++;
   }

   /* Clone subgraph into vert at end of vs_last in topological (program) order. */
   nir_builder vb = nir_builder_at(nir_after_block_before_jump(vs_last));
   nir_foreach_block(block, fimpl) {
      if (block->cf_node.parent != &fimpl->cf_node)
         continue;
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || def->index >= nssa || !in_subgraph[def->index])
            continue;
         if (instr->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            nir_load_const_instr *nlc =
               nir_load_const_instr_create(vert, lc->def.num_components, lc->def.bit_size);
            memcpy(nlc->value, lc->value, lc->def.num_components * sizeof(nir_const_value));
            nir_builder_instr_insert(&vb, &nlc->instr);
            vs_map[def->index] = &nlc->def;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_deref) {
               int8_t fk = flat_idx_of_def[def->index];
               assert(fk >= 0);
               nir_def *val = flat_vars[fk].vs_store->src[1].ssa;
               if (val->num_components > def->num_components)
                  val = nir_trim_vector(&vb, val, def->num_components);
               vs_map[def->index] = val;
            } else {
               bool vec4 = intr->intrinsic == nir_intrinsic_load_ubo_vec4;
               unsigned binding = PVR_NATIVE_UBO_FROM_FRAG | nir_src_as_uint(intr->src[0]);
               uint64_t offset = nir_src_as_uint(intr->src[1]);
               if (vec4)
                  offset = (offset + nir_intrinsic_base(intr)) * 16 +
                           nir_intrinsic_component(intr) * 4;
               vs_map[def->index] =
                  nir_load_ubo(&vb, intr->num_components, 32,
                               nir_imm_int(&vb, binding),
                               nir_imm_int(&vb, (uint32_t)offset),
                               .align_mul = 4, .align_offset = 0,
                               .range_base = (uint32_t)offset,
                               .range = intr->num_components * 4);
            }
         } else if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            nir_alu_instr *clone = nir_alu_instr_create(vert, alu->op);
            clone->fp_math_ctrl = alu->fp_math_ctrl;
            nir_def_init(&clone->instr, &clone->def,
                         alu->def.num_components, alu->def.bit_size);
            unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
            for (unsigned s = 0; s < nsrcs; s++) {
               nir_def *m = vs_map[alu->src[s].src.ssa->index];
               assert(m);
               clone->src[s].src = nir_src_for_ssa(m);
               memcpy(clone->src[s].swizzle, alu->src[s].swizzle, sizeof(clone->src[s].swizzle));
            }
            nir_builder_instr_insert(&vb, &clone->instr);
            vs_map[def->index] = &clone->def;
         }
      }
   }

   /* Pack exported scalar channels into the new flat output variables in VS. */
   nir_def *export_scalars[12] = {0};
   for (unsigned r = 0; r < root_count; r++) {
      nir_def *vdef = vs_map[roots[r].def->index];
      assert(vdef);
      unsigned pos = roots[r].out_base;
      u_foreach_bit(c, roots[r].comp_mask)
         export_scalars[pos++] = nir_channel(&vb, vdef, c);
   }
   for (unsigned nv = 0; nv < num_new_vars; nv++) {
      unsigned comps = MIN2(4u, total_export_comps - nv * 4);
      nir_def *vec = nir_vec(&vb, &export_scalars[nv * 4], comps);
      nir_store_var(&vb, vs_out_vars[nv], vec, BITFIELD_MASK(comps));
   }

   /* Load the new flat varyings at the start of FS and rewrite non-subgraph uses. */
   nir_builder fb = nir_builder_at(nir_before_block(nir_start_block(fimpl)));
   nir_def *fs_loaded[4] = {0};
   for (unsigned nv = 0; nv < num_new_vars; nv++)
      fs_loaded[nv] = nir_load_var(&fb, fs_in_vars[nv]);

   for (unsigned r = 0; r < root_count; r++) {
      nir_def *orig = roots[r].def;
      nir_def *chans[4];
      unsigned pos = roots[r].out_base;
      for (unsigned c = 0; c < orig->num_components; c++) {
         if (roots[r].comp_mask & BITFIELD_BIT(c)) {
            chans[c] = nir_channel(&fb, fs_loaded[pos / 4], pos % 4);
            pos++;
         } else {
            chans[c] = nir_undef(&fb, 1, 32);
         }
      }
      nir_def *repl = orig->num_components == 1 ? chans[0]
                                                : nir_vec(&fb, chans, orig->num_components);
      nir_foreach_use_safe(use, orig) {
         nir_instr *u = nir_src_parent_instr(use);
         nir_def *udef = nir_instr_def(u);
         if (!udef || udef->index >= nssa || state[udef->index] != 2)
            nir_src_rewrite(use, repl);
      }
      nir_foreach_if_use_safe(use, orig)
         nir_src_rewrite(use, repl);
   }

   nir_opt_dce(frag);
   nir_remove_dead_variables(frag, nir_var_shader_in, NULL);
   nir_shader_gather_info(frag, fimpl);
   nir_progress(true, fimpl, nir_metadata_control_flow);

   /* Drop VS flat output stores no longer read by FS, then CSE/DCE VS. */
   for (unsigned k = 0; k < flat_count; k++) {
      if (!(frag->info.inputs_read & BITFIELD64_BIT(flat_vars[k].loc)))
         nir_instr_remove(&flat_vars[k].vs_store->instr);
   }
   nir_opt_cse(vert);
   nir_opt_dce(vert);
   nir_remove_dead_variables(vert, nir_var_shader_out, NULL);
   nir_shader_gather_info(vert, vimpl);
   nir_progress(true, vimpl, nir_metadata_control_flow);

   ralloc_free(state);
   ralloc_free(def_instrs);
   ralloc_free(flat_idx_of_def);
   ralloc_free(in_subgraph);
   ralloc_free(vs_map);
   return true;

fail:
   ralloc_free(state);
   ralloc_free(def_instrs);
   ralloc_free(flat_idx_of_def);
   ralloc_free(in_subgraph);
   ralloc_free(vs_map);
   return false;
}

static inline bool
native_alu_default_fp(const nir_alu_instr *alu)
{
   return !nir_alu_instr_is_exact(alu) &&
          !(alu->fp_math_ctrl & ~nir_fp_preserve_inf);
}

static inline bool
native_alu_default_fp_nan(const nir_alu_instr *alu)
{
   return !nir_alu_instr_is_exact(alu) &&
          !(alu->fp_math_ctrl & ~(nir_fp_preserve_inf | nir_fp_preserve_nan));
}

static bool
native_scalar_lower_bound(nir_scalar s, unsigned depth, float *lb_out)
{
   if (depth > 8 || s.def->bit_size != 32)
      return false;
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      float v = nir_scalar_as_float(s);
      if (isfinite(v) && v >= 0.0f) {
         *lb_out = v;
         return true;
      }
      return false;
   }
   if (!nir_scalar_is_alu(s))
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (!native_alu_default_fp_nan(alu))
      return false;
   switch (alu->op) {
   case nir_op_fabs:
   case nir_op_fsat:
   case nir_op_fexp2:
   case nir_op_fsqrt:
      *lb_out = 0.0f;
      return true;
   case nir_op_fmax: {
      float a = -1.0f, b = -1.0f;
      bool ha = native_scalar_lower_bound(nir_scalar_chase_alu_src(s, 0), depth + 1, &a);
      bool hb = native_scalar_lower_bound(nir_scalar_chase_alu_src(s, 1), depth + 1, &b);
      if (!ha && !hb)
         return false;
      *lb_out = ha && hb ? MAX2(a, b) : (ha ? a : b);
      return true;
   }
   case nir_op_fneg: {
      nir_scalar inner = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (!nir_scalar_is_alu(inner))
         return false;
      const nir_alu_instr *ialu = nir_instr_as_alu(nir_def_instr(inner.def));
      if (!native_alu_default_fp_nan(ialu))
         return false;
      if (ialu->op == nir_op_fmin) {
         for (unsigned k = 0; k < 2; k++) {
            nir_scalar c = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, k));
            if (nir_scalar_is_const(c)) {
               float v = nir_scalar_as_float(c);
               if (isfinite(v) && v <= 0.0f) {
                  *lb_out = -v;
                  return true;
               }
            }
         }
      }
      return false;
   }
   case nir_op_fadd: {
      if (!native_alu_default_fp(alu))
         return false;
      float a, b;
      if (native_scalar_lower_bound(nir_scalar_chase_alu_src(s, 0), depth + 1, &a) &&
          native_scalar_lower_bound(nir_scalar_chase_alu_src(s, 1), depth + 1, &b)) {
         *lb_out = a + b;
         return true;
      }
      return false;
   }
   case nir_op_fsub: {
      if (!native_alu_default_fp(alu))
         return false;
      float a;
      if (!native_scalar_lower_bound(nir_scalar_chase_alu_src(s, 0), depth + 1, &a))
         return false;
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (nir_scalar_is_const(s1)) {
         float v = nir_scalar_as_float(s1);
         if (isfinite(v) && v <= 0.0f) {
            *lb_out = a - v;
            return true;
         }
         return false;
      }
      if (nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == nir_op_fmin) {
         for (unsigned k = 0; k < 2; k++) {
            nir_scalar c = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s1, k));
            if (nir_scalar_is_const(c)) {
               float v = nir_scalar_as_float(c);
               if (isfinite(v) && v <= 0.0f) {
                  *lb_out = a - v;
                  return true;
               }
            }
         }
      }
      return false;
   }
   case nir_op_fmul: {
      if (!native_alu_default_fp(alu))
         return false;
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (nir_scalar_equal(s0, s1)) {
         *lb_out = 0.0f;
         return true;
      }
      /* Match (c * x) * x for finite c >= 0 (e.g. 2.0 * d * d). */
      for (unsigned side = 0; side < 2; side++) {
         nir_scalar mul_s = side ? s1 : s0;
         nir_scalar other = side ? s0 : s1;
         if (nir_scalar_is_alu(mul_s) && nir_scalar_alu_op(mul_s) == nir_op_fmul) {
            const nir_alu_instr *malu = nir_instr_as_alu(nir_def_instr(mul_s.def));
            if (!native_alu_default_fp(malu))
               continue;
            nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(mul_s, 0));
            nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(mul_s, 1));
            if (nir_scalar_is_const(m0) && nir_scalar_equal(m1, other)) {
               float v = nir_scalar_as_float(m0);
               if (isfinite(v) && v >= 0.0f) {
                  *lb_out = 0.0f;
                  return true;
               }
            }
            if (nir_scalar_is_const(m1) && nir_scalar_equal(m0, other)) {
               float v = nir_scalar_as_float(m1);
               if (isfinite(v) && v >= 0.0f) {
                  *lb_out = 0.0f;
                  return true;
               }
            }
         }
      }
      float a, b;
      if (native_scalar_lower_bound(s0, depth + 1, &a) &&
          native_scalar_lower_bound(s1, depth + 1, &b)) {
         *lb_out = a * b;
         return true;
      }
      return false;
   }
   case nir_op_ffma: {
      if (!native_alu_default_fp(alu))
         return false;
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar s2 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
      float c;
      if (!native_scalar_lower_bound(s2, depth + 1, &c))
         return false;
      if (nir_scalar_equal(s0, s1)) {
         *lb_out = c;
         return true;
      }
      float a, b;
      if (native_scalar_lower_bound(s0, depth + 1, &a) &&
          native_scalar_lower_bound(s1, depth + 1, &b)) {
         *lb_out = a * b + c;
         return true;
      }
      return false;
   }
   case nir_op_bcsel: {
      float a, b;
      if (native_scalar_lower_bound(nir_scalar_chase_alu_src(s, 1), depth + 1, &a) &&
          native_scalar_lower_bound(nir_scalar_chase_alu_src(s, 2), depth + 1, &b)) {
         *lb_out = MIN2(a, b);
         return true;
      }
      return false;
   }
   default:
      return false;
   }
}

/* Check whether s <= 0.0f is mathematically proven (e.g. -(nonneg) or -c*x^2). */
static bool
native_scalar_is_nonpos(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      float v = nir_scalar_as_float(s);
      return !isnan(v) && v <= 0.0f;
   }
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (!native_alu_default_fp(alu))
      return false;
   float lb = 0.0f;
   if (alu->op == nir_op_fneg)
      return native_scalar_lower_bound(nir_scalar_chase_alu_src(s, 0), 0, &lb);
   if (alu->op == nir_op_fmul) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (nir_scalar_is_const(s0) && isfinite(nir_scalar_as_float(s0)) &&
          nir_scalar_as_float(s0) <= 0.0f && native_scalar_lower_bound(s1, 0, &lb))
         return true;
      if (nir_scalar_is_const(s1) && isfinite(nir_scalar_as_float(s1)) &&
          nir_scalar_as_float(s1) <= 0.0f && native_scalar_lower_bound(s0, 0, &lb))
         return true;
      /* Match (-c * x) * x with c >= 0. */
      for (unsigned side = 0; side < 2; side++) {
         nir_scalar mul_s = side ? s1 : s0;
         nir_scalar other = side ? s0 : s1;
         if (nir_scalar_is_alu(mul_s) && nir_scalar_alu_op(mul_s) == nir_op_fmul) {
            const nir_alu_instr *malu = nir_instr_as_alu(nir_def_instr(mul_s.def));
            if (!native_alu_default_fp(malu))
               continue;
            nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(mul_s, 0));
            nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(mul_s, 1));
            if (nir_scalar_is_const(m0) && nir_scalar_equal(m1, other) &&
                isfinite(nir_scalar_as_float(m0)) && nir_scalar_as_float(m0) <= 0.0f)
               return true;
            if (nir_scalar_is_const(m1) && nir_scalar_equal(m0, other) &&
                isfinite(nir_scalar_as_float(m1)) && nir_scalar_as_float(m1) <= 0.0f)
               return true;
         }
      }
   }
   return false;
}

/* Fold fsat(x) -> 1.0 when x >= 1.0, fsat(exp2(y)) -> exp2(y) when y <= 0.0,
 * and saturated UNORM render target channels -> 1.0 when proven >= 1.0. */
static bool
native_opt_saturated_const_one(nir_shader *shader, bool default_fp, bool unorm_color0)
{
   if (!default_fp)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_fsat || alu->def.bit_size != 32 ||
                alu->def.num_components != 1 || !native_alu_default_fp_nan(alu))
               continue;
            nir_scalar src0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0));
            float lb = 0.0f;
            if (native_scalar_lower_bound(src0, 0, &lb) && lb >= 1.0f) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&alu->def, nir_imm_float(&b, 1.0f));
               progress = true;
            } else if (nir_scalar_is_alu(src0) && nir_scalar_alu_op(src0) == nir_op_fexp2 &&
                       native_scalar_is_nonpos(nir_scalar_chase_alu_src(src0, 0))) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&alu->def, nir_channel(&b, src0.def, src0.comp));
               progress = true;
            }
            continue;
         }
         if (!unorm_color0 || instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref ||
             intr->src[1].ssa->bit_size != 32 || intr->src[1].ssa->num_components != 4)
            continue;
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (!deref || deref->deref_type != nir_deref_type_var ||
             !nir_deref_mode_is(deref, nir_var_shader_out) ||
             (deref->var->data.location != FRAG_RESULT_DATA0 &&
              deref->var->data.location != FRAG_RESULT_COLOR))
            continue;
         unsigned wmask = nir_intrinsic_write_mask(intr);
         nir_def *val = intr->src[1].ssa;
         bool changed = false;
         nir_def *chans[4];
         b.cursor = nir_before_instr(instr);
         for (unsigned c = 0; c < 4; c++) {
            nir_scalar sc = nir_scalar_resolved(val, c);
            float lb = 0.0f;
            if ((wmask & (1u << c)) &&
                !(nir_scalar_is_const(sc) && nir_scalar_as_float(sc) == 1.0f) &&
                native_scalar_lower_bound(sc, 0, &lb) && lb >= 1.0f) {
               chans[c] = nir_imm_float(&b, 1.0f);
               changed = true;
            } else {
               chans[c] = nir_channel(&b, val, c);
            }
         }
         if (changed) {
            nir_src_rewrite(&intr->src[1], nir_vec(&b, chans, 4));
            progress = true;
         }
      }
   }
   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

static nir_def *
native_build_int_pow(nir_builder *b, nir_def *base, unsigned exp)
{
   nir_def *acc = NULL;
   nir_def *cur = base;
   while (exp) {
      if (exp & 1u)
         acc = acc ? nir_fmul(b, acc, cur) : cur;
      exp >>= 1u;
      if (exp)
         cur = nir_fmul(b, cur, cur);
   }
   return acc;
}

/* Match exp2(N * log2(x)) where N is an exact integer in [2, 4].
 * Larger powers (e.g. specular N=10) benefit more from PCO's predicated
 * flog/fmul/fexp chain (predicate_masked_sfu) than a 4+ FMUL chain. */
static bool
native_match_small_int_exp2_log2(nir_scalar s, nir_scalar *base_out, unsigned *exp_out)
{
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (alu->op != nir_op_fexp2 || alu->def.num_components != 1 || !native_alu_default_fp(alu))
      return false;
   nir_scalar prod = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   if (!nir_scalar_is_alu(prod) || nir_scalar_alu_op(prod) != nir_op_fmul)
      return false;
   const nir_alu_instr *malu = nir_instr_as_alu(nir_def_instr(prod.def));
   if (!native_alu_default_fp(malu))
      return false;
   nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(prod, 0));
   nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(prod, 1));
   nir_scalar c_sc, log_sc;
   if (nir_scalar_is_const(m0)) {
      c_sc = m0; log_sc = m1;
   } else if (nir_scalar_is_const(m1)) {
      c_sc = m1; log_sc = m0;
   } else {
      return false;
   }
   float n = nir_scalar_as_float(c_sc);
   if (!isfinite(n) || n < 2.0f || n > 4.0f || n != floorf(n))
      return false;
   if (!nir_scalar_is_alu(log_sc) || nir_scalar_alu_op(log_sc) != nir_op_flog2)
      return false;
   const nir_alu_instr *lalu = nir_instr_as_alu(nir_def_instr(log_sc.def));
   if (!native_alu_default_fp(lalu))
      return false;
   *base_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(log_sc, 0));
   *exp_out = (unsigned)n;
   return true;
}

/* Replace exact small positive integer powers (2..16) of non-negative bases
 * with binary-exponentiation FMUL chains, eliminating two SFU ops (flog/fexp). */
static bool
native_opt_small_int_pow(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.bit_size != 32 || alu->def.num_components != 1 ||
             !native_alu_default_fp(alu))
            continue;
         nir_scalar base;
         unsigned exp = 0;
         float lb = 0.0f;
         if (alu->op == nir_op_bcsel) {
            nir_scalar cond = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0));
            nir_scalar tv = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1));
            nir_scalar fv = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 2));
            bool swapped = false;
            if (nir_scalar_is_const(fv) && nir_scalar_as_float(fv) == 0.0f &&
                native_match_small_int_exp2_log2(tv, &base, &exp)) {
               swapped = false;
            } else if (nir_scalar_is_const(tv) && nir_scalar_as_float(tv) == 0.0f &&
                       native_match_small_int_exp2_log2(fv, &base, &exp)) {
               swapped = true;
            } else {
               continue;
            }
            if (!nir_scalar_is_alu(cond) || !native_scalar_lower_bound(base, 0, &lb))
               continue;
            nir_op cop = nir_scalar_alu_op(cond);
            nir_scalar c0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
            nir_scalar c1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
            bool matches_pos_guard = false;
            if (!swapped && cop == nir_op_flt) {
               matches_pos_guard = nir_scalar_is_const(c0) && nir_scalar_as_float(c0) == 0.0f &&
                                   nir_scalar_equal(c1, base);
            } else if (!swapped && cop == nir_op_fneu) {
               matches_pos_guard = (nir_scalar_is_const(c0) && nir_scalar_as_float(c0) == 0.0f &&
                                    nir_scalar_equal(c1, base)) ||
                                   (nir_scalar_is_const(c1) && nir_scalar_as_float(c1) == 0.0f &&
                                    nir_scalar_equal(c0, base));
            } else if (swapped && cop == nir_op_fge) {
               matches_pos_guard = nir_scalar_is_const(c0) && nir_scalar_as_float(c0) == 0.0f &&
                                   nir_scalar_equal(c1, base);
            } else if (swapped && cop == nir_op_feq) {
               matches_pos_guard = (nir_scalar_is_const(c0) && nir_scalar_as_float(c0) == 0.0f &&
                                    nir_scalar_equal(c1, base)) ||
                                   (nir_scalar_is_const(c1) && nir_scalar_as_float(c1) == 0.0f &&
                                    nir_scalar_equal(c0, base));
            }
            if (!matches_pos_guard)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def *x = nir_channel(&b, base.def, base.comp);
            nir_def_replace(&alu->def, native_build_int_pow(&b, x, exp));
            progress = true;
         } else if (alu->op == nir_op_fexp2 &&
                    native_match_small_int_exp2_log2(nir_get_scalar(&alu->def, 0), &base, &exp)) {
            b.cursor = nir_before_instr(instr);
            nir_def *x = nir_channel(&b, base.def, base.comp);
            nir_def_replace(&alu->def, native_build_int_pow(&b, x, exp));
            progress = true;
         }
      }
   }
   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

/* IEEE-754 bit-exact under RNE (including ±0, ±inf, NaN):
 * (-a) + (-b) == -(a + b). Collapses negated dot sums even when preserve:inf is set. */
static bool
native_opt_fold_neg_add(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_create(impl);
   bool any_progress = false;

   for (unsigned iter = 0; iter < 3; iter++) {
      bool progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_fadd || alu->def.bit_size != 32 ||
                alu->def.num_components != 1 || nir_alu_instr_is_exact(alu))
               continue;
            nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0));
            nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1));
            if (!nir_scalar_is_alu(s0) || nir_scalar_alu_op(s0) != nir_op_fneg ||
                !nir_scalar_is_alu(s1) || nir_scalar_alu_op(s1) != nir_op_fneg)
               continue;
            nir_scalar a = nir_scalar_chase_alu_src(s0, 0);
            nir_scalar c = nir_scalar_chase_alu_src(s1, 0);
            b.cursor = nir_before_instr(instr);
            b.fp_math_ctrl = alu->fp_math_ctrl;
            nir_def *sum = nir_fadd(&b, nir_channel(&b, a.def, a.comp),
                                    nir_channel(&b, c.def, c.comp));
            nir_def *neg = nir_fneg(&b, sum);
            nir_def_replace(&alu->def, neg);
            progress = true;
         }
      }
      if (!progress)
         break;
      any_progress = true;
   }
   if (any_progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return any_progress;
}

static nir_scalar native_strip_fneg_scalar(nir_scalar s, bool *negated);
static bool native_scalar_is_frsq_product(nir_scalar s, nir_scalar *vec_comp, nir_scalar *rsq);

static bool
native_collect_dot_terms_relaxed(nir_scalar s, bool is_root, bool sign_in,
                                 nir_scalar a[4], nir_scalar b[4], bool neg[4],
                                 unsigned *count)
{
   s = nir_scalar_chase_movs(s);
   bool nstrip = false;
   s = native_strip_fneg_scalar(s, &nstrip);
   bool sign = sign_in ^ nstrip;
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (!native_alu_default_fp(alu))
      return false;
   if (alu->op == nir_op_fmul) {
      if (*count >= 4)
         return false;
      bool na = false, nb = false;
      a[*count] = native_strip_fneg_scalar(nir_scalar_chase_alu_src(s, 0), &na);
      b[*count] = native_strip_fneg_scalar(nir_scalar_chase_alu_src(s, 1), &nb);
      neg[*count] = sign ^ na ^ nb;
      (*count)++;
      return true;
   }
   if (!is_root && (s.def->num_components != 1 || !list_is_singular(&s.def->uses)))
      return false;
   if (alu->op == nir_op_ffma) {
      if (*count >= 4)
         return false;
      bool na = false, nb = false;
      a[*count] = native_strip_fneg_scalar(nir_scalar_chase_alu_src(s, 0), &na);
      b[*count] = native_strip_fneg_scalar(nir_scalar_chase_alu_src(s, 1), &nb);
      neg[*count] = sign ^ na ^ nb;
      (*count)++;
      return native_collect_dot_terms_relaxed(nir_scalar_chase_alu_src(s, 2), false, sign, a, b, neg, count);
   }
   if (alu->op == nir_op_fadd) {
      return native_collect_dot_terms_relaxed(nir_scalar_chase_alu_src(s, 0), false, sign, a, b, neg, count) &&
             native_collect_dot_terms_relaxed(nir_scalar_chase_alu_src(s, 1), false, sign, a, b, neg, count);
   }
   if (alu->op == nir_op_fsub) {
      return native_collect_dot_terms_relaxed(nir_scalar_chase_alu_src(s, 0), false, sign, a, b, neg, count) &&
             native_collect_dot_terms_relaxed(nir_scalar_chase_alu_src(s, 1), false, !sign, a, b, neg, count);
   }
   return false;
}

static bool
native_match_linear_comb_comp(nir_scalar r, unsigned mul_side,
                              nir_scalar *s_out, nir_scalar *n_out,
                              nir_scalar *i_out, bool *prod_neg_out, bool *add_neg_out)
{
   r = nir_scalar_chase_movs(r);
   bool outer_neg = false;
   r = native_strip_fneg_scalar(r, &outer_neg);
   if (!nir_scalar_is_alu(r) || r.def->bit_size != 32 || r.def->num_components != 1)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(r.def));
   if (!native_alu_default_fp(alu))
      return false;
   nir_scalar m0, m1, addend;
   bool pneg = outer_neg, aneg = outer_neg;
   if (alu->op == nir_op_ffma) {
      if (mul_side != 0)
         return false;
      m0 = nir_scalar_chase_alu_src(r, 0);
      m1 = nir_scalar_chase_alu_src(r, 1);
      addend = nir_scalar_chase_alu_src(r, 2);
   } else if (alu->op == nir_op_fadd || alu->op == nir_op_fsub) {
      bool is_sub = alu->op == nir_op_fsub;
      nir_scalar t0 = nir_scalar_chase_alu_src(r, 0);
      nir_scalar t1 = nir_scalar_chase_alu_src(r, 1);
      bool n0 = false, n1 = false;
      nir_scalar a0 = native_strip_fneg_scalar(t0, &n0);
      nir_scalar a1 = native_strip_fneg_scalar(t1, &n1);
      if (mul_side == 0 && nir_scalar_is_alu(a0) && nir_scalar_alu_op(a0) == nir_op_fmul) {
         m0 = nir_scalar_chase_alu_src(a0, 0);
         m1 = nir_scalar_chase_alu_src(a0, 1);
         pneg ^= n0;
         addend = t1;
         aneg ^= is_sub;
      } else if (mul_side == 1 && nir_scalar_is_alu(a1) && nir_scalar_alu_op(a1) == nir_op_fmul) {
         m0 = nir_scalar_chase_alu_src(a1, 0);
         m1 = nir_scalar_chase_alu_src(a1, 1);
         pneg ^= n1 ^ is_sub;
         addend = t0;
      } else {
         return false;
      }
   } else {
      return false;
   }
   bool mn0 = false, mn1 = false, ineg = false;
   m0 = native_strip_fneg_scalar(m0, &mn0);
   m1 = native_strip_fneg_scalar(m1, &mn1);
   addend = native_strip_fneg_scalar(addend, &ineg);
   *s_out = m0;
   *n_out = m1;
   *i_out = addend;
   *prod_neg_out = pneg ^ mn0 ^ mn1;
   *add_neg_out = aneg ^ ineg;
   return true;
}

static bool
native_dots_match_3(const nir_scalar a0[3], const nir_scalar b0[3], const bool neg0[3],
                    const nir_scalar a1[3], const nir_scalar b1[3], const bool neg1[3],
                    bool *negated_out)
{
   bool used[3] = {false};
   int sign = 0;
   for (unsigned i = 0; i < 3; i++) {
      bool na0 = false, nb0 = false;
      nir_scalar sa0 = native_strip_fneg_scalar(a0[i], &na0);
      nir_scalar sb0 = native_strip_fneg_scalar(b0[i], &nb0);
      bool s0 = (neg0 ? neg0[i] : false) ^ na0 ^ nb0;
      bool found = false;
      for (unsigned j = 0; j < 3; j++) {
         if (used[j])
            continue;
         bool na1 = false, nb1 = false;
         nir_scalar sa1 = native_strip_fneg_scalar(a1[j], &na1);
         nir_scalar sb1 = native_strip_fneg_scalar(b1[j], &nb1);
         bool s1 = (neg1 ? neg1[j] : false) ^ na1 ^ nb1;
         if ((nir_scalar_equal(sa0, sa1) && nir_scalar_equal(sb0, sb1)) ||
             (nir_scalar_equal(sa0, sb1) && nir_scalar_equal(sb0, sa1))) {
            int pair_sign = (s0 ^ s1) ? -1 : 1;
            if (sign && sign != pair_sign)
               continue;
            sign = pair_sign;
            used[j] = true;
            found = true;
            break;
         }
      }
      if (!found)
         return false;
   }
   *negated_out = (sign < 0);
   return true;
}

static bool
native_scalar_is_frsq_product_default_fp(nir_scalar s, nir_scalar *vec_comp, nir_scalar *rsq)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (alu->op != nir_op_fmul || !native_alu_default_fp(alu))
      return false;
   nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
   if (nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == nir_op_frsq) {
      *vec_comp = s0;
      *rsq = s1;
      return true;
   }
   if (nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_frsq) {
      *vec_comp = s1;
      *rsq = s0;
      return true;
   }
   return false;
}

static bool
native_rsq_matches_vec_relaxed(nir_scalar rsq, const nir_scalar v[4], unsigned n)
{
   if (!nir_scalar_is_alu(rsq) || rsq.def->bit_size != 32)
      return false;
   const nir_alu_instr *rsq_alu = nir_instr_as_alu(nir_def_instr(rsq.def));
   if (rsq_alu->op != nir_op_frsq || !native_alu_default_fp(rsq_alu))
      return false;

   nir_scalar sa[4], sb[4];
   bool sneg[4];
   unsigned sc = 0;
   if (!native_collect_dot_terms_relaxed(nir_scalar_chase_alu_src(rsq, 0),
                                         true, false, sa, sb, sneg, &sc) ||
       sc != n)
      return false;
   bool matched[4] = {false};
   for (unsigned i = 0; i < n; i++) {
      if (sneg[i])
         return false;
      nir_scalar ba = native_strip_fneg_scalar(sa[i], NULL);
      nir_scalar bb = native_strip_fneg_scalar(sb[i], NULL);
      if (!nir_scalar_equal(ba, bb))
         return false;
      bool found = false;
      for (unsigned j = 0; j < n; j++) {
         if (!matched[j] && nir_scalar_equal(ba, native_strip_fneg_scalar(v[j], NULL))) {
            matched[j] = true;
            found = true;
            break;
         }
      }
      if (!found)
         return false;
   }
   return true;
}

static bool
native_vec3_is_normalized(const nir_scalar vec[3], nir_scalar *rsq_out, unsigned max_uses)
{
   nir_scalar u[4] = {0}, rsq = {0};
   for (unsigned k = 0; k < 3; k++) {
      nir_scalar base = native_strip_fneg_scalar(vec[k], NULL);
      nir_scalar ri;
      if (!native_scalar_is_frsq_product_default_fp(base, &u[k], &ri))
         return false;
      if (k == 0)
         rsq = ri;
      else if (!nir_scalar_equal(ri, rsq))
         return false;
      if (max_uses) {
         if (base.def->num_components != 1)
            return false;
         unsigned uses = 0;
         nir_foreach_use_including_if(use, base.def) {
            (void)use;
            if (++uses > max_uses)
               return false;
         }
      }
   }
   if (!native_rsq_matches_vec_relaxed(rsq, u, 3))
      return false;
   if (rsq_out)
      *rsq_out = rsq;
   return true;
}

/* Order-independent 3D dot-product CSE + linearity reuse:
 *   1) Reuse dominating ±dot(A, B) computed in any summation order or sign.
 *   2) dot(s*N + I, V) = s*dot(N, V) + dot(I, V) when a dominating dot(N, V)
 *      exists and R = s*N + I is single-use. */
static bool
native_opt_dot_linear_reuse(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_metadata_require(impl, nir_metadata_dominance);
   nir_index_instrs(impl);

   struct dot3_rec {
      nir_alu_instr *alu;
      nir_scalar a[3], b[3];
      bool neg[3];
      bool dead;
   } dots[32];
   unsigned ndots = 0;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu || ndots >= ARRAY_SIZE(dots))
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.bit_size != 32 || alu->def.num_components != 1 ||
             (alu->op != nir_op_ffma && alu->op != nir_op_fadd && alu->op != nir_op_fsub) ||
             !native_alu_default_fp(alu))
            continue;
         nir_scalar sa[4], sb[4];
         bool sneg[4];
         unsigned n = 0;
         if (native_collect_dot_terms_relaxed(nir_get_scalar(&alu->def, 0), true, false,
                                              sa, sb, sneg, &n) &&
             n == 3) {
            dots[ndots].alu = alu;
            dots[ndots].dead = false;
            for (unsigned k = 0; k < 3; k++) {
               dots[ndots].a[k] = sa[k];
               dots[ndots].b[k] = sb[k];
               dots[ndots].neg[k] = sneg[k];
            }
            ndots++;
         }
      }
   }
   if (ndots < 2)
      return false;

   nir_builder b = nir_builder_create(impl);
   bool progress = false;
   /* Phase 1: Order- and sign-independent 3D dot CSE. */
   for (unsigned d = 0; d < ndots; d++) {
      nir_alu_instr *cur = dots[d].alu;
      for (unsigned e = 0; e < ndots; e++) {
         if (e == d || dots[e].dead)
            continue;
         nir_alu_instr *ex = dots[e].alu;
         if (!nir_block_dominates(ex->instr.block, cur->instr.block))
            continue;
         if (ex->instr.block == cur->instr.block && ex->instr.index >= cur->instr.index)
            continue;
         bool neg = false;
         if (native_dots_match_3(dots[d].a, dots[d].b, dots[d].neg,
                                 dots[e].a, dots[e].b, dots[e].neg, &neg)) {
            b.cursor = nir_before_instr(&cur->instr);
            nir_def *rep = neg ? nir_fneg(&b, &ex->def) : &ex->def;
            nir_def_replace(&cur->def, rep);
            dots[d].dead = true;
            progress = true;
            break;
         }
      }
   }
   /* Phase 2: Linearity reuse dot(s*N + I, V) = s*dot(N, V) + dot(I, V).
    * Checks both product operands per component (commutativity of a[k]*b[k])
    * and both addend positions when fadd adds two fmul values (e.g. L + s*N). */
   for (unsigned d = 0; d < ndots; d++) {
      if (dots[d].dead)
         continue;
      nir_alu_instr *cur = dots[d].alu;
      struct lin_interp {
         nir_scalar s, n, i, v;
         bool pneg, aneg;
      } cands[3][4];
      unsigned ncands[3] = {0};
      bool any_empty = false;
      for (unsigned k = 0; k < 3; k++) {
         for (unsigned side = 0; side < 2; side++) {
            nir_scalar Rk = side == 0 ? dots[d].a[k] : dots[d].b[k];
            nir_scalar Vk = side == 0 ? dots[d].b[k] : dots[d].a[k];
            bool rneg = false;
            nir_scalar r_base = native_strip_fneg_scalar(Rk, &rneg);
            if (r_base.def->num_components != 1 || !list_is_singular(&r_base.def->uses))
               continue;
            for (unsigned mside = 0; mside < 2; mside++) {
               nir_scalar cs, cn, ci;
               bool pn = false, an = false;
               if (native_match_linear_comb_comp(r_base, mside, &cs, &cn, &ci, &pn, &an) &&
                   ncands[k] < 4) {
                  cands[k][ncands[k]++] = (struct lin_interp){
                     .s = cs, .n = cn, .i = ci, .v = Vk,
                     .pneg = pn ^ rneg ^ dots[d].neg[k],
                     .aneg = an ^ rneg ^ dots[d].neg[k],
                  };
               }
            }
         }
         if (!ncands[k]) {
            any_empty = true;
            break;
         }
      }
      if (any_empty)
         continue;

      bool replaced = false;
      for (unsigned c0 = 0; c0 < ncands[0] && !replaced; c0++) {
         for (unsigned pick = 0; pick < 2 && !replaced; pick++) {
            nir_scalar shared_s = pick == 0 ? cands[0][c0].s : cands[0][c0].n;
            nir_scalar N[3], I[3], V[3];
            bool aneg[3];
            bool pneg0 = cands[0][c0].pneg;
            N[0] = pick == 0 ? cands[0][c0].n : cands[0][c0].s;
            I[0] = cands[0][c0].i;
            V[0] = cands[0][c0].v;
            aneg[0] = cands[0][c0].aneg;
            bool n_ok = true;
            for (unsigned k = 1; k < 3; k++) {
               bool matched_k = false;
               for (unsigned ck = 0; ck < ncands[k]; ck++) {
                  if (cands[k][ck].pneg != pneg0)
                     continue;
                  if (nir_scalar_equal(cands[k][ck].s, shared_s)) {
                     N[k] = cands[k][ck].n;
                     I[k] = cands[k][ck].i;
                     V[k] = cands[k][ck].v;
                     aneg[k] = cands[k][ck].aneg;
                     matched_k = true;
                     break;
                  }
                  if (nir_scalar_equal(cands[k][ck].n, shared_s)) {
                     N[k] = cands[k][ck].s;
                     I[k] = cands[k][ck].i;
                     V[k] = cands[k][ck].v;
                     aneg[k] = cands[k][ck].aneg;
                     matched_k = true;
                     break;
                  }
               }
               if (!matched_k) {
                  n_ok = false;
                  break;
               }
            }
            if (!n_ok)
               continue;
            /* Search for a dominating existing dot(N, V). */
            for (unsigned e = 0; e < ndots; e++) {
               if (e == d || dots[e].dead)
                  continue;
               nir_alu_instr *ex = dots[e].alu;
               if (!nir_block_dominates(ex->instr.block, cur->instr.block))
                  continue;
               if (ex->instr.block == cur->instr.block && ex->instr.index >= cur->instr.index)
                  continue;
               bool nv_neg = false;
               if (!native_dots_match_3(N, V, NULL, dots[e].a, dots[e].b, dots[e].neg, &nv_neg))
                  continue;
               /* Fold sole outer fneg(cur) directly into signs to avoid a trailing
                * negate before max(0, dot(R, -V)) / predicate_masked_sfu. */
               nir_alu_instr *target = cur;
               bool flip_out = false;
               if (list_is_singular(&cur->def.uses)) {
                  nir_src *u = list_first_entry(&cur->def.uses, nir_src, use_link);
                  nir_instr *ui = nir_src_parent_instr(u);
                  if (ui->type == nir_instr_type_alu) {
                     nir_alu_instr *ualu = nir_instr_as_alu(ui);
                     if (ualu->op == nir_op_fneg && ualu->def.bit_size == 32 &&
                         ualu->def.num_components == 1 && native_alu_default_fp(ualu)) {
                        target = ualu;
                        flip_out = true;
                     }
                  }
               }
               b.cursor = nir_before_instr(&target->instr);
               nir_def *iv = NULL;
               for (unsigned k = 0; k < 3; k++) {
                  nir_def *ik = nir_channel(&b, I[k].def, I[k].comp);
                  if (aneg[k] ^ flip_out)
                     ik = nir_fneg(&b, ik);
                  nir_def *vk = nir_channel(&b, V[k].def, V[k].comp);
                  iv = iv ? nir_ffma(&b, ik, vk, iv) : nir_fmul(&b, ik, vk);
               }
               nir_def *sd = nir_channel(&b, shared_s.def, shared_s.comp);
               if (pneg0 ^ nv_neg ^ flip_out)
                  sd = nir_fneg(&b, sd);
               nir_def *res = nir_ffma(&b, sd, &ex->def, iv);
               nir_def_replace(&target->def, res);
               dots[d].dead = true;
               progress = true;
               replaced = true;
               break;
            }
            /* Fallback when no dominating dot(N, V) exists: if N, I, and V are all
             * verified frsq-normalized 3-vectors with distinct rsq factors and low
             * use counts, expanding dot(s*N + I, V) -> s*dot(N, V) + dot(I, V)
             * lets native_opt_factor_normalized_dots eliminate all 9 component
             * normalizations and collapse live register pressure. */
            if (!replaced) {
               nir_scalar rsqN = {0}, rsqI = {0}, rsqV = {0};
               if (native_vec3_is_normalized(N, &rsqN, 2) &&
                   native_vec3_is_normalized(I, &rsqI, 2) &&
                   native_vec3_is_normalized(V, &rsqV, 2) &&
                   !nir_scalar_equal(rsqN, rsqI) &&
                   !nir_scalar_equal(rsqN, rsqV) &&
                   !nir_scalar_equal(rsqI, rsqV)) {
                  nir_alu_instr *target = cur;
                  bool flip_out = false;
                  if (list_is_singular(&cur->def.uses)) {
                     nir_src *u = list_first_entry(&cur->def.uses, nir_src, use_link);
                     if (!nir_src_is_if(u)) {
                        nir_instr *ui = nir_src_parent_instr(u);
                        if (ui->type == nir_instr_type_alu) {
                           nir_alu_instr *ualu = nir_instr_as_alu(ui);
                           if (ualu->op == nir_op_fneg && ualu->def.bit_size == 32 &&
                               ualu->def.num_components == 1 && native_alu_default_fp(ualu)) {
                              target = ualu;
                              flip_out = true;
                           }
                        }
                     }
                  }
                  b.cursor = nir_before_instr(&target->instr);
                  nir_def *nv = NULL;
                  for (unsigned k = 0; k < 3; k++) {
                     nir_def *nk = nir_channel(&b, N[k].def, N[k].comp);
                     nir_def *vk = nir_channel(&b, V[k].def, V[k].comp);
                     nv = nv ? nir_ffma(&b, nk, vk, nv) : nir_fmul(&b, nk, vk);
                  }
                  nir_def *iv = NULL;
                  for (unsigned k = 0; k < 3; k++) {
                     nir_def *ik = nir_channel(&b, I[k].def, I[k].comp);
                     if (aneg[k] ^ flip_out)
                        ik = nir_fneg(&b, ik);
                     nir_def *vk = nir_channel(&b, V[k].def, V[k].comp);
                     iv = iv ? nir_ffma(&b, ik, vk, iv) : nir_fmul(&b, ik, vk);
                  }
                  nir_def *sd = nir_channel(&b, shared_s.def, shared_s.comp);
                  if (pneg0 ^ flip_out)
                     sd = nir_fneg(&b, sd);
                  nir_def *res = nir_ffma(&b, sd, nv, iv);
                  nir_def_replace(&target->def, res);
                  dots[d].dead = true;
                  progress = true;
                  replaced = true;
               }
            }
         }
      }
   }
   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

/* Match scalar FP32 fract(x) in either unlowered (ffract) or lowered
 * (x - floor(x) / x + (-floor(x))) form under default FP math. */
static bool
native_match_fract_scalar(nir_scalar s, nir_scalar *arg_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32 || s.def->num_components != 1)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (!native_alu_default_fp(alu))
      return false;
   if (alu->op == nir_op_ffract) {
      *arg_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      return true;
   }
   if (alu->op == nir_op_fsub) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == nir_op_ffloor &&
          nir_scalar_equal(nir_scalar_chase_movs(nir_scalar_chase_alu_src(s1, 0)), s0)) {
         *arg_out = s0;
         return true;
      }
   } else if (alu->op == nir_op_fadd) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      for (unsigned side = 0; side < 2; side++) {
         nir_scalar a = side ? s1 : s0;
         nir_scalar b = side ? s0 : s1;
         bool neg = false;
         nir_scalar b_pos = native_strip_fneg_scalar(b, &neg);
         if (neg && nir_scalar_is_alu(b_pos) && nir_scalar_alu_op(b_pos) == nir_op_ffloor &&
             nir_scalar_equal(nir_scalar_chase_movs(nir_scalar_chase_alu_src(b_pos, 0)), a)) {
            *arg_out = a;
            return true;
         }
      }
   }
   return false;
}

static bool
native_scalar_unit_interval(nir_scalar s)
{
   nir_scalar dummy;
   if (native_match_fract_scalar(s, &dummy))
      return true;
   s = nir_scalar_chase_movs(s);
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fsat;
}

static bool
native_match_small_pos_int_mul(nir_scalar s, unsigned *k_out, nir_scalar *x_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32 || s.def->num_components != 1)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (alu->op != nir_op_fmul || !native_alu_default_fp(alu))
      return false;
   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   nir_scalar c_sc, x_sc;
   if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1)) {
      c_sc = s0; x_sc = s1;
   } else if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
      c_sc = s1; x_sc = s0;
   } else {
      return false;
   }
   float k = nir_scalar_as_float(c_sc);
   if (!isfinite(k) || k < 1.0f || k > 256.0f || k != floorf(k))
      return false;
   *k_out = (unsigned)k;
   *x_out = x_sc;
   return true;
}

/* Modulo-1 algebraic identities under default FP math:
 *   1) fract(fract(x)) -> fract(x)
 *   2) fract(k2 * fract(k1 * base)) -> fract((k1 * k2) * base)
 *      for exact positive integers k1, k2 with k1 * k2 <= 256 and base in [0, 1]
 *      (retaining >= 16 bits of fractional precision while collapsing repeated
 *      modular scaling chains). */
static bool
native_opt_fold_int_fract(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.bit_size != 32 || alu->def.num_components != 1)
            continue;
         nir_scalar arg;
         if (!native_match_fract_scalar(nir_get_scalar(&alu->def, 0), &arg))
            continue;
         nir_scalar inner_arg;
         if (native_match_fract_scalar(arg, &inner_arg)) {
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&alu->def, nir_channel(&b, arg.def, arg.comp));
            progress = true;
            continue;
         }
         unsigned k_outer = 0;
         nir_scalar inner;
         if (!native_match_small_pos_int_mul(arg, &k_outer, &inner) || k_outer < 2)
            continue;
         if (!native_match_fract_scalar(inner, &inner_arg))
            continue;
         unsigned k_inner = 0;
         nir_scalar base;
         if (!native_match_small_pos_int_mul(inner_arg, &k_inner, &base))
            continue;
         unsigned k_prod = k_outer * k_inner;
         if (k_prod > 256 || !native_scalar_unit_interval(base))
            continue;
         b.cursor = nir_before_instr(instr);
         nir_def *prod = nir_fmul_imm(&b, nir_channel(&b, base.def, base.comp), (float)k_prod);
         nir_def *res = alu->op == nir_op_ffract ? nir_ffract(&b, prod)
                                                 : nir_fadd(&b, prod, nir_fneg(&b, nir_ffloor(&b, prod)));
         nir_def_replace(&alu->def, res);
         progress = true;
      }
   }
   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

/* Eliminate idempotent re-normalization: normalize(normalize(u)) == normalize(u).
 * When w[i] = u[i] * frsq(dot(u, u)) for all components of dot(w, w), w is already
 * unit-length, so fmul(w[i], frsq(dot(w, w))) simplifies directly to w[i]. */
static bool
native_opt_idempotent_normalize(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *rsq_outer = nir_instr_as_alu(instr);
         if (rsq_outer->op != nir_op_frsq || rsq_outer->def.bit_size != 32 ||
             rsq_outer->def.num_components != 1 || !native_alu_default_fp(rsq_outer))
            continue;
         nir_scalar wa[4], wb[4];
         bool wneg[4];
         unsigned n = 0;
         if (!native_collect_dot_terms_relaxed(
                 nir_scalar_chase_alu_src(nir_get_scalar(&rsq_outer->def, 0), 0),
                 true, false, wa, wb, wneg, &n) ||
             n < 2)
            continue;
         nir_scalar u[4];
         nir_scalar rsq_inner = {0};
         bool ok = true;
         for (unsigned i = 0; i < n; i++) {
            if (wneg[i] || !nir_scalar_equal(wa[i], wb[i]) || wa[i].def->num_components != 1) {
               ok = false;
               break;
            }
            if (!nir_scalar_is_alu(wa[i]) || nir_scalar_alu_op(wa[i]) != nir_op_fmul) {
               ok = false;
               break;
            }
            const nir_alu_instr *malu = nir_instr_as_alu(nir_def_instr(wa[i].def));
            if (!native_alu_default_fp(malu)) {
               ok = false;
               break;
            }
            nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(wa[i], 0));
            nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(wa[i], 1));
            nir_scalar rc, uc;
            if (nir_scalar_is_alu(m1) && nir_scalar_alu_op(m1) == nir_op_frsq) {
               rc = m1; uc = m0;
            } else if (nir_scalar_is_alu(m0) && nir_scalar_alu_op(m0) == nir_op_frsq) {
               rc = m0; uc = m1;
            } else {
               ok = false;
               break;
            }
            if (i == 0)
               rsq_inner = rc;
            else if (!nir_scalar_equal(rc, rsq_inner)) {
               ok = false;
               break;
            }
            u[i] = native_strip_fneg_scalar(uc, NULL);
         }
         if (!ok || rsq_inner.def == &rsq_outer->def)
            continue;
         const nir_alu_instr *rialu = nir_instr_as_alu(nir_def_instr(rsq_inner.def));
         if (!native_alu_default_fp(rialu))
            continue;
         nir_scalar ia[4], ib[4];
         bool ineg[4];
         unsigned ic = 0;
         if (!native_collect_dot_terms_relaxed(nir_scalar_chase_alu_src(rsq_inner, 0),
                                               true, false, ia, ib, ineg, &ic) ||
             ic != n)
            continue;
         bool matched[4] = {false};
         for (unsigned i = 0; i < n && ok; i++) {
            if (ineg[i] || !nir_scalar_equal(ia[i], ib[i])) {
               ok = false;
               break;
            }
            nir_scalar base = native_strip_fneg_scalar(ia[i], NULL);
            bool found = false;
            for (unsigned j = 0; j < n; j++) {
               if (!matched[j] && nir_scalar_equal(base, u[j])) {
                  matched[j] = true;
                  found = true;
                  break;
               }
            }
            if (!found)
               ok = false;
         }
         if (!ok)
            continue;

         /* Replace every fmul(w[i], rsq_outer) with w[i]. */
         nir_foreach_use_safe(use, &rsq_outer->def) {
            nir_instr *parent = nir_src_parent_instr(use);
            if (parent->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *palu = nir_instr_as_alu(parent);
            if (palu->op != nir_op_fmul || palu->def.bit_size != 32 ||
                palu->def.num_components != 1 || !native_alu_default_fp(palu))
               continue;
            nir_scalar p0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&palu->def, 0), 0));
            nir_scalar p1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&palu->def, 0), 1));
            nir_scalar other;
            if (p0.def == &rsq_outer->def)
               other = p1;
            else if (p1.def == &rsq_outer->def)
               other = p0;
            else
               continue;
            bool other_neg = false;
            nir_scalar other_pos = native_strip_fneg_scalar(other, &other_neg);
            bool is_w = false;
            for (unsigned i = 0; i < n; i++) {
               if (nir_scalar_equal(other_pos, wa[i])) {
                  is_w = true;
                  break;
               }
            }
            if (!is_w)
               continue;
            b.cursor = nir_before_instr(parent);
            nir_def *rep = nir_channel(&b, other.def, other.comp);
            nir_def_replace(&palu->def, rep);
            progress = true;
         }
      }
   }
   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

static bool
native_fold_fmax_zero_fabs_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const bool default_fp = data && *(const bool *)data;
   if (!default_fp || alu->op != nir_op_fmax || alu->def.bit_size != 32 ||
       alu->def.num_components != 1 || !native_alu_default_fp(alu))
      return false;

   nir_scalar s0 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);
   nir_scalar other;
   if (nir_scalar_is_const(s0) && nir_scalar_as_float(s0) <= 0.0f)
      other = s1;
   else if (nir_scalar_is_const(s1) && nir_scalar_as_float(s1) <= 0.0f)
      other = s0;
   else
      return false;

   if (!nir_scalar_is_alu(other) || nir_scalar_alu_op(other) != nir_op_fabs)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def_rewrite_uses(&alu->def, nir_channel(b, other.def, other.comp));
   nir_instr_remove(&alu->instr);
   return true;
}

static bool native_opt_sfu_and_algebraic(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;

   bool any = false;
   if (nir_shader_alu_pass(shader, native_fold_fmax_zero_fabs_instr,
                           nir_metadata_control_flow, &default_fp)) {
      nir_opt_dce(shader);
      any = true;
   }
   if (nir_shader_alu_pass(shader, native_fold_div_sub_same_denom_instr,
                           nir_metadata_control_flow, &default_fp)) {
      nir_opt_cse(shader);
      nir_opt_dce(shader);
      any = true;
   }
   if (nir_shader_alu_pass(shader, native_fold_sqrt_self_mul_instr,
                           nir_metadata_control_flow, &default_fp)) {
      nir_opt_dce(shader);
      any = true;
   }
   if (nir_shader_alu_pass(shader, native_lower_rcp_rsq_instr,
                           nir_metadata_control_flow, &default_fp)) {
      nir_opt_dce(shader);
      any = true;
   }

   for (unsigned iter = 0; iter < 16; iter++) {
      bool progress = false;
      progress |= native_reassociate_shared_mul(shader, default_fp);
      if (progress)
         nir_opt_dce(shader);
      if (nir_shader_alu_pass(shader, native_fold_exp2_mul_instr,
                              nir_metadata_control_flow, &default_fp)) {
         nir_opt_dce(shader);
         progress = true;
      }
      if (nir_shader_alu_pass(shader, native_factor_common_mul_add_instr,
                              nir_metadata_control_flow, &default_fp)) {
         nir_opt_dce(shader);
         progress = true;
      }
      if (!progress)
         break;
      nir_opt_constant_folding(shader);
      nir_opt_cse(shader);
      nir_opt_dce(shader);
      any = true;
   }
   return any;
}

static bool native_collect_sum_of_products(nir_scalar s, bool is_root,
                                           nir_scalar a[4], nir_scalar b[4],
                                           unsigned *count);
static bool native_scalar_is_frsq_product(nir_scalar s, nir_scalar *vec_comp, nir_scalar *rsq);

/* Recognize z = 2*s - 1 (where s is a 2-term sum of squares u0^2 + u1^2). */
static bool
native_match_two_s_minus_one(nir_scalar z, nir_scalar *s_out)
{
   if (!nir_scalar_is_alu(z) || z.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(z.def));
   if (nir_alu_instr_is_exact(alu) || (alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;

   if (alu->op == nir_op_ffma) {
      nir_scalar c = nir_scalar_chase_alu_src(z, 2);
      if (!nir_scalar_is_const(c) || nir_scalar_as_float(c) != -1.0f)
         return false;
      nir_scalar a = nir_scalar_chase_alu_src(z, 0);
      nir_scalar b = nir_scalar_chase_alu_src(z, 1);
      if (nir_scalar_is_const(a) && nir_scalar_as_float(a) == 2.0f) {
         *s_out = b;
         return true;
      }
      if (nir_scalar_is_const(b) && nir_scalar_as_float(b) == 2.0f) {
         *s_out = a;
         return true;
      }
      return false;
   }
   if (alu->op == nir_op_fadd) {
      nir_scalar a = nir_scalar_chase_alu_src(z, 0);
      nir_scalar b = nir_scalar_chase_alu_src(z, 1);
      nir_scalar prod;
      if (nir_scalar_is_const(a) && nir_scalar_as_float(a) == -1.0f)
         prod = b;
      else if (nir_scalar_is_const(b) && nir_scalar_as_float(b) == -1.0f)
         prod = a;
      else
         return false;
      if (!nir_scalar_is_alu(prod) || nir_scalar_alu_op(prod) != nir_op_fmul)
         return false;
      nir_scalar p0 = nir_scalar_chase_alu_src(prod, 0);
      nir_scalar p1 = nir_scalar_chase_alu_src(prod, 1);
      if (nir_scalar_is_const(p0) && nir_scalar_as_float(p0) == 2.0f) {
         *s_out = p1;
         return true;
      }
      if (nir_scalar_is_const(p1) && nir_scalar_as_float(p1) == 2.0f) {
         *s_out = p0;
         return true;
      }
   }
   return false;
}

static bool
native_match_sqrt_scalar(nir_scalar sc, nir_scalar *arg_out)
{
   if (!nir_scalar_is_alu(sc) || sc.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(sc.def));
   if (nir_alu_instr_is_exact(alu) || (alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;
   if (alu->op == nir_op_fsqrt) {
      *arg_out = nir_scalar_chase_alu_src(sc, 0);
      return true;
   }
   if (alu->op == nir_op_frcp) {
      nir_scalar inner = nir_scalar_chase_alu_src(sc, 0);
      if (nir_scalar_is_alu(inner) && nir_scalar_alu_op(inner) == nir_op_frsq) {
         *arg_out = nir_scalar_chase_alu_src(inner, 0);
         return true;
      }
   }
   return false;
}

/* Match 1.0 - z*z (via ffma(-z, z, 1.0) or fadd(1.0, -fmul(z, z))). */
static bool
native_match_one_minus_sq(nir_scalar sc, nir_scalar *z_out)
{
   if (!nir_scalar_is_alu(sc) || sc.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(sc.def));
   if (nir_alu_instr_is_exact(alu) || (alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;
   if (alu->op == nir_op_ffma) {
      nir_scalar c = nir_scalar_chase_alu_src(sc, 2);
      if (!nir_scalar_is_const(c) || nir_scalar_as_float(c) != 1.0f)
         return false;
      nir_scalar a = nir_scalar_chase_alu_src(sc, 0);
      nir_scalar b = nir_scalar_chase_alu_src(sc, 1);
      bool an = false, bn = false;
      if (nir_scalar_is_alu(a) && nir_scalar_alu_op(a) == nir_op_fneg) {
         an = true; a = nir_scalar_chase_alu_src(a, 0);
      }
      if (nir_scalar_is_alu(b) && nir_scalar_alu_op(b) == nir_op_fneg) {
         bn = true; b = nir_scalar_chase_alu_src(b, 0);
      }
      if ((an ^ bn) && nir_scalar_equal(a, b)) {
         *z_out = a;
         return true;
      }
      return false;
   }
   if (alu->op == nir_op_fadd || alu->op == nir_op_fsub) {
      nir_scalar a = nir_scalar_chase_alu_src(sc, 0);
      nir_scalar b = nir_scalar_chase_alu_src(sc, 1);
      nir_scalar sq;
      if (alu->op == nir_op_fsub) {
         if (!nir_scalar_is_const(a) || nir_scalar_as_float(a) != 1.0f)
            return false;
         sq = b;
      } else {
         nir_scalar neg_sq;
         if (nir_scalar_is_const(a) && nir_scalar_as_float(a) == 1.0f)
            neg_sq = b;
         else if (nir_scalar_is_const(b) && nir_scalar_as_float(b) == 1.0f)
            neg_sq = a;
         else
            return false;
         if (!nir_scalar_is_alu(neg_sq) || nir_scalar_alu_op(neg_sq) != nir_op_fneg)
            return false;
         sq = nir_scalar_chase_alu_src(neg_sq, 0);
      }
      if (nir_scalar_is_alu(sq) && nir_scalar_alu_op(sq) == nir_op_fmul) {
         nir_scalar m0 = nir_scalar_chase_alu_src(sq, 0);
         nir_scalar m1 = nir_scalar_chase_alu_src(sq, 1);
         if (nir_scalar_equal(m0, m1)) {
            *z_out = m0;
            return true;
         }
      }
   }
   return false;
}

static bool
native_scalar_is_sum_of_2_squares(nir_scalar s, nir_scalar *u0, nir_scalar *u1)
{
   nir_scalar a[4], b[4];
   unsigned n = 0;
   if (!native_collect_sum_of_products(s, true, a, b, &n) || n != 2)
      return false;
   if (!nir_scalar_equal(a[0], b[0]) || !nir_scalar_equal(a[1], b[1]))
      return false;
   *u0 = a[0];
   *u1 = a[1];
   return true;
}

/* Simplify stereo/sphere normal decode algebra:
 *   1) For s = u0^2 + u1^2 and z = 2*s - 1:
 *        rsq(s) * sqrt(1 - z^2) == 2 * sqrt(1 - s)
 *      eliminating rsq(s) and z^2.
 *   2) Because |(u0 * k, u1 * k, z)|^2 == 4*(1 - s)*s + (2*s - 1)^2 == 1,
 *      any outer frsq(dot(w, w)) on w = (u0 * k, u1 * k, z) folds to 1.0. */
static bool
native_opt_sphere_decode_normal(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool progress = false;

   struct decoded_scale {
      nir_def *k_def;
      nir_scalar s;
      nir_scalar u0, u1;
      nir_scalar z;
   } scales[8];
   unsigned scale_count = 0;

   /* Pass 1: fold frsq(s) * sqrt(1 - z^2) -> 2 * sqrt(1 - s). */
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (!native_alu_is_relaxed_scalar_op(alu, nir_op_fmul))
            continue;

         nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
         nir_scalar sqrt_arg, other;
         if (native_match_sqrt_scalar(s0, &sqrt_arg))
            other = s1;
         else if (native_match_sqrt_scalar(s1, &sqrt_arg))
            other = s0;
         else
            continue;

         nir_scalar z, s, u0, u1;
         if (!native_match_one_minus_sq(sqrt_arg, &z) ||
             !native_match_two_s_minus_one(z, &s) ||
             !native_scalar_is_sum_of_2_squares(s, &u0, &u1))
            continue;

         bool has_vec_mul = false;
         nir_scalar vec_comp = {0}, rsq = {0};
         if (nir_scalar_is_alu(other) && nir_scalar_alu_op(other) == nir_op_frsq &&
             nir_scalar_equal(nir_scalar_chase_alu_src(other, 0), s)) {
            rsq = other;
         } else if (native_scalar_is_frsq_product(other, &vec_comp, &rsq) &&
                    nir_scalar_equal(nir_scalar_chase_alu_src(rsq, 0), s)) {
            has_vec_mul = true;
         } else {
            continue;
         }

         nir_def *k_def = NULL;
         for (unsigned i = 0; i < scale_count; i++) {
            if (nir_scalar_equal(scales[i].s, s)) {
               k_def = scales[i].k_def;
               break;
            }
         }
         if (!k_def) {
            nir_instr *s_instr = nir_def_instr(s.def);
            nir_builder kb = nir_builder_at(s_instr->type == nir_instr_type_phi
                                               ? nir_after_phis(s_instr->block)
                                               : nir_after_instr(s_instr));
            nir_def *s_def = nir_channel(&kb, s.def, s.comp);
            nir_def *oms = nir_fsub(&kb, nir_imm_float(&kb, 1.0f), s_def);
            nir_def *sqrt_oms = nir_bcsel(&kb, nir_feq_imm(&kb, oms, 0.0f),
                                          nir_imm_float(&kb, 0.0f),
                                          nir_fmul(&kb, oms, nir_frsq(&kb, oms)));
            k_def = nir_fmul_imm(&kb, sqrt_oms, 2.0f);
            if (scale_count < ARRAY_SIZE(scales)) {
               scales[scale_count++] = (struct decoded_scale){
                  .k_def = k_def, .s = s, .u0 = u0, .u1 = u1, .z = z,
               };
            }
         }

         nir_builder b = nir_builder_at(nir_before_instr(&alu->instr));
         nir_def *res = has_vec_mul
                           ? nir_fmul(&b, nir_channel(&b, vec_comp.def, vec_comp.comp), k_def)
                           : k_def;
         nir_def_replace(&alu->def, res);
         progress = true;
      }
   }

   if (!progress)
      return false;

   nir_opt_cse(shader);
   nir_opt_dce(shader);

   /* Pass 2: eliminate redundant outer frsq(dot(w, w)) on already-unit (u0*k, u1*k, z). */
   bool norm_folded = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *rsq = nir_instr_as_alu(instr);
         if (!native_alu_is_relaxed_scalar_op(rsq, nir_op_frsq))
            continue;

         nir_scalar a[4], b[4];
         unsigned n = 0;
         if (!native_collect_sum_of_products(
                nir_scalar_chase_alu_src(nir_get_scalar(&rsq->def, 0), 0),
                true, a, b, &n) ||
             n != 3)
            continue;
         if (!nir_scalar_equal(a[0], b[0]) || !nir_scalar_equal(a[1], b[1]) ||
             !nir_scalar_equal(a[2], b[2]))
            continue;

         for (unsigned si = 0; si < scale_count; si++) {
            bool got_u0 = false, got_u1 = false, got_z = false;
            for (unsigned t = 0; t < 3; t++) {
               nir_scalar w = a[t];
               if (nir_scalar_is_alu(w) && nir_scalar_alu_op(w) == nir_op_fneg)
                  w = nir_scalar_chase_alu_src(w, 0);
               if (!got_z && nir_scalar_equal(w, scales[si].z)) {
                  got_z = true;
                  continue;
               }
               if (nir_scalar_is_alu(w) && nir_scalar_alu_op(w) == nir_op_fmul) {
                  nir_scalar m0 = nir_scalar_chase_alu_src(w, 0);
                  nir_scalar m1 = nir_scalar_chase_alu_src(w, 1);
                  nir_scalar other;
                  if (m0.def == scales[si].k_def)
                     other = m1;
                  else if (m1.def == scales[si].k_def)
                     other = m0;
                  else
                     continue;
                  if (nir_scalar_is_alu(other) && nir_scalar_alu_op(other) == nir_op_fneg)
                     other = nir_scalar_chase_alu_src(other, 0);
                  if (!got_u0 && nir_scalar_equal(other, scales[si].u0))
                     got_u0 = true;
                  else if (!got_u1 && nir_scalar_equal(other, scales[si].u1))
                     got_u1 = true;
               }
            }
            if (got_u0 && got_u1 && got_z) {
               nir_builder nb = nir_builder_at(nir_before_instr(&rsq->instr));
               nir_def_replace(&rsq->def, nir_imm_float(&nb, 1.0f));
               norm_folded = true;
               break;
            }
         }
      }
   }

   if (norm_folded) {
      nir_opt_algebraic(shader);
      nir_opt_dce(shader);
   }
   return true;
}

struct native_ray_step {
   nir_scalar a;
   nir_scalar b; /* b.def == NULL means plain step a; else step is a * b */
   bool neg;
};

static bool
native_ray_step_equal(const struct native_ray_step *x, const struct native_ray_step *y,
                      bool *sign_flip)
{
   bool eq = false;
   if (!x->b.def && !y->b.def) {
      eq = nir_scalar_equal(x->a, y->a);
   } else if (x->b.def && y->b.def) {
      eq = (nir_scalar_equal(x->a, y->a) && nir_scalar_equal(x->b, y->b)) ||
           (nir_scalar_equal(x->a, y->b) && nir_scalar_equal(x->b, y->a));
   }
   if (!eq)
      return false;
   *sign_flip = (x->neg != y->neg);
   return true;
}

static bool
native_unwrap_one_step(nir_scalar s, nir_scalar *prev, struct native_ray_step *st)
{
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (nir_alu_instr_is_exact(alu) || (alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;

   if (alu->op == nir_op_ffma) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      bool neg = false;
      if (nir_scalar_is_alu(a) && nir_scalar_alu_op(a) == nir_op_fneg) {
         neg = !neg; a = nir_scalar_chase_alu_src(a, 0);
      }
      if (nir_scalar_is_alu(b) && nir_scalar_alu_op(b) == nir_op_fneg) {
         neg = !neg; b = nir_scalar_chase_alu_src(b, 0);
      }
      *prev = nir_scalar_chase_alu_src(s, 2);
      *st = (struct native_ray_step){ .a = a, .b = b, .neg = neg };
      return true;
   }
   if (alu->op == nir_op_fadd) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      /* Prefer walking into whichever operand is itself an fadd/ffma chain. */
      bool p0_chain = nir_scalar_is_alu(s0) &&
                      (nir_scalar_alu_op(s0) == nir_op_fadd || nir_scalar_alu_op(s0) == nir_op_ffma);
      bool p1_chain = nir_scalar_is_alu(s1) &&
                      (nir_scalar_alu_op(s1) == nir_op_fadd || nir_scalar_alu_op(s1) == nir_op_ffma);
      nir_scalar step_s = (!p1_chain || p0_chain) ? s1 : s0;
      *prev = (!p1_chain || p0_chain) ? s0 : s1;
      bool neg = false;
      if (nir_scalar_is_alu(step_s) && nir_scalar_alu_op(step_s) == nir_op_fneg) {
         neg = true;
         step_s = nir_scalar_chase_alu_src(step_s, 0);
      }
      if (nir_scalar_is_alu(step_s) && nir_scalar_alu_op(step_s) == nir_op_fmul) {
         nir_scalar m0 = nir_scalar_chase_alu_src(step_s, 0);
         nir_scalar m1 = nir_scalar_chase_alu_src(step_s, 1);
         if (nir_scalar_is_alu(m0) && nir_scalar_alu_op(m0) == nir_op_fneg) {
            neg = !neg; m0 = nir_scalar_chase_alu_src(m0, 0);
         }
         if (nir_scalar_is_alu(m1) && nir_scalar_alu_op(m1) == nir_op_fneg) {
            neg = !neg; m1 = nir_scalar_chase_alu_src(m1, 0);
         }
         *st = (struct native_ray_step){ .a = m0, .b = m1, .neg = neg };
      } else {
         *st = (struct native_ray_step){ .a = step_s, .b = {0}, .neg = neg };
      }
      return true;
   }
   return false;
}

static bool
native_parse_affine_chain(nir_scalar x, nir_scalar *base_out,
                          struct native_ray_step *step_out, float *coeff_out)
{
   nir_scalar prev;
   struct native_ray_step st;
   if (!native_unwrap_one_step(x, &prev, &st))
      return false;

   /* Handle direct ffma(step, const, base) where one operand of st is a non-1 constant. */
   if (st.b.def && nir_scalar_is_const(st.b)) {
      float cf = nir_scalar_as_float(st.b);
      if (isfinite(cf) && cf != 0.0f) {
         *base_out = prev;
         *step_out = (struct native_ray_step){ .a = st.a, .b = {0}, .neg = st.neg };
         *coeff_out = cf;
         return true;
      }
   }
   if (st.b.def && nir_scalar_is_const(st.a)) {
      float cf = nir_scalar_as_float(st.a);
      if (isfinite(cf) && cf != 0.0f) {
         *base_out = prev;
         *step_out = (struct native_ray_step){ .a = st.b, .b = {0}, .neg = st.neg };
         *coeff_out = cf;
         return true;
      }
   }

   float coeff = 1.0f;
   nir_scalar cur = prev;
   for (unsigned depth = 0; depth < 32; depth++) {
      nir_scalar next_prev;
      struct native_ray_step next_st;
      bool flip = false;
      if (!native_unwrap_one_step(cur, &next_prev, &next_st) ||
          !native_ray_step_equal(&st, &next_st, &flip))
         break;
      coeff += flip ? -1.0f : 1.0f;
      cur = next_prev;
   }
   if (coeff == 0.0f)
      return false;
   *base_out = cur;
   *step_out = st;
   *coeff_out = coeff;
   return true;
}

static bool
native_split_diff_pair(nir_scalar d, nir_scalar *u_out, nir_scalar *v_out)
{
   if (!nir_scalar_is_alu(d) || d.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(d.def));
   if (nir_alu_instr_is_exact(alu) || (alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;
   if (alu->op == nir_op_fsub) {
      *u_out = nir_scalar_chase_alu_src(d, 0);
      *v_out = nir_scalar_chase_alu_src(d, 1);
      return true;
   }
   if (alu->op == nir_op_fadd) {
      nir_scalar a = nir_scalar_chase_alu_src(d, 0);
      nir_scalar b = nir_scalar_chase_alu_src(d, 1);
      if (nir_scalar_is_alu(b) && nir_scalar_alu_op(b) == nir_op_fneg) {
         *u_out = a;
         *v_out = nir_scalar_chase_alu_src(b, 0);
         return true;
      }
      if (nir_scalar_is_alu(a) && nir_scalar_alu_op(a) == nir_op_fneg) {
         *u_out = b;
         *v_out = nir_scalar_chase_alu_src(a, 0);
         return true;
      }
   }
   return false;
}

static bool
native_scalar_dominates_instr(nir_scalar s, nir_instr *target)
{
   if (!s.def)
      return true;
   nir_instr *si = nir_def_instr(s.def);
   if (si->block == target->block)
      return si->index < target->index;
   return nir_block_dominates(si->block, target->block);
}

/* Reduce K >= 4 evaluations of 3D squared distance along a shared linear ray
 *   dot(L - (P0 + c_i * V), L - (P0 + c_i * V))
 * using an exact perpendicular decomposition computed once before the first
 * sample:
 *   D = P0 - L, t* = -dot(D, V) / dot(V, V), D_perp = D + t* * V,
 *   d_perp_sq = dot(D_perp, D_perp), |V| = sqrt(dot(V, V)), base = -t* * |V|
 * so each sample reduces from 9 vector ops to 2 scalar FMAs:
 *   s_i = c_i * |V| + base;  dsq_i = s_i * s_i + d_perp_sq. */
static bool
native_opt_ray_squared_distances(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_metadata_require(impl, nir_metadata_dominance);
   nir_index_instrs(impl);

   bool any_progress = false;

   struct ray_cand {
      nir_alu_instr *dsq;
      nir_scalar L[3];
      nir_scalar P0[3];
      struct native_ray_step step[3];
      float coeff;
      bool has_step;
      bool used;
   };

   nir_foreach_block(block, impl) {
      struct ray_cand cands[48];
      unsigned cand_count = 0;

      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu || cand_count >= ARRAY_SIZE(cands))
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.bit_size != 32 || alu->def.num_components != 1 ||
             (alu->op != nir_op_ffma && alu->op != nir_op_fadd) ||
             nir_alu_instr_is_exact(alu) || (alu->fp_math_ctrl & nir_fp_preserve_inf))
            continue;

         nir_scalar sa[4], sb[4];
         unsigned n = 0;
         if (!native_collect_sum_of_products(nir_get_scalar(&alu->def, 0), true, sa, sb, &n) ||
             n != 3)
            continue;
         if (!nir_scalar_equal(sa[0], sb[0]) || !nir_scalar_equal(sa[1], sb[1]) ||
             !nir_scalar_equal(sa[2], sb[2]))
            continue;

         nir_scalar u[3], v[3];
         if (!native_split_diff_pair(sa[0], &u[0], &v[0]) ||
             !native_split_diff_pair(sa[1], &u[1], &v[1]) ||
             !native_split_diff_pair(sa[2], &u[2], &v[2]))
            continue;

         struct ray_cand rc = { .dsq = alu };
         bool parsed_step = true;
         float common_coeff = 0.0f;
         for (unsigned k = 0; k < 3; k++) {
            nir_scalar b0;
            struct native_ray_step st0;
            float cf0 = 0.0f;
            if (native_parse_affine_chain(v[k], &b0, &st0, &cf0)) {
               rc.L[k] = u[k];
               rc.P0[k] = b0;
               rc.step[k] = st0;
            } else if (native_parse_affine_chain(u[k], &b0, &st0, &cf0)) {
               rc.L[k] = v[k];
               rc.P0[k] = b0;
               rc.step[k] = st0;
            } else {
               parsed_step = false;
               break;
            }
            if (k == 0)
               common_coeff = cf0;
            else if (cf0 != common_coeff) {
               parsed_step = false;
               break;
            }
         }
         if (parsed_step) {
            rc.coeff = common_coeff;
            rc.has_step = true;
            cands[cand_count++] = rc;
         } else {
            /* Retain potential coeff==0 (base) sample to match into a group below. */
            for (unsigned k = 0; k < 3; k++) {
               rc.L[k] = u[k];
               rc.P0[k] = v[k];
            }
            rc.coeff = 0.0f;
            rc.has_step = false;
            cands[cand_count++] = rc;
         }
      }

      for (unsigned i = 0; i < cand_count; i++) {
         if (cands[i].used || !cands[i].has_step)
            continue;

         unsigned members[48];
         float member_coeffs[48];
         unsigned mcount = 0;
         members[mcount] = i;
         member_coeffs[mcount] = cands[i].coeff;
         mcount++;

         for (unsigned j = i + 1; j < cand_count; j++) {
            if (cands[j].used || !cands[j].has_step)
               continue;
            /* Match 3 axes (allowing any permutation of the 3 terms). */
            bool matched[3] = {false};
            int sign_dir = 0;
            bool ok = true;
            for (unsigned a = 0; a < 3 && ok; a++) {
               bool found = false;
               for (unsigned b = 0; b < 3; b++) {
                  if (matched[b])
                     continue;
                  bool flip = false;
                  if (nir_scalar_equal(cands[i].L[a], cands[j].L[b]) &&
                      nir_scalar_equal(cands[i].P0[a], cands[j].P0[b]) &&
                      native_ray_step_equal(&cands[i].step[a], &cands[j].step[b], &flip)) {
                     int dir = flip ? -1 : 1;
                     if (sign_dir == 0)
                        sign_dir = dir;
                     else if (sign_dir != dir)
                        continue;
                     matched[b] = true;
                     found = true;
                     break;
                  }
               }
               if (!found)
                  ok = false;
            }
            if (ok) {
               members[mcount] = j;
               member_coeffs[mcount] = cands[j].coeff * (float)sign_dir;
               mcount++;
            }
         }

         if (mcount < 3)
            continue;

         /* Also attach any coeff==0 sample matching the same (L, P0) on all 3 axes. */
         for (unsigned j = 0; j < cand_count; j++) {
            if (cands[j].used || cands[j].has_step)
               continue;
            bool matched[3] = {false};
            bool ok = true;
            for (unsigned a = 0; a < 3 && ok; a++) {
               bool found = false;
               for (unsigned b = 0; b < 3; b++) {
                  if (matched[b])
                     continue;
                  if ((nir_scalar_equal(cands[i].L[a], cands[j].L[b]) &&
                       nir_scalar_equal(cands[i].P0[a], cands[j].P0[b])) ||
                      (nir_scalar_equal(cands[i].L[a], cands[j].P0[b]) &&
                       nir_scalar_equal(cands[i].P0[a], cands[j].L[b]))) {
                     matched[b] = true;
                     found = true;
                     break;
                  }
               }
               if (!found)
                  ok = false;
            }
            if (ok && mcount < ARRAY_SIZE(members)) {
               members[mcount] = j;
               member_coeffs[mcount] = 0.0f;
               mcount++;
            }
         }

         if (mcount < 4)
            continue;

         /* Find earliest dsq instruction in block and check dominance of all inputs. */
         nir_instr *earliest = &cands[members[0]].dsq->instr;
         for (unsigned m = 1; m < mcount; m++) {
            nir_instr *mi = &cands[members[m]].dsq->instr;
            if (mi->index < earliest->index)
               earliest = mi;
         }
         bool dom_ok = true;
         for (unsigned k = 0; k < 3; k++) {
            if (!native_scalar_dominates_instr(cands[i].L[k], earliest) ||
                !native_scalar_dominates_instr(cands[i].P0[k], earliest) ||
                !native_scalar_dominates_instr(cands[i].step[k].a, earliest) ||
                !native_scalar_dominates_instr(cands[i].step[k].b, earliest)) {
               dom_ok = false;
               break;
            }
         }
         if (!dom_ok)
            continue;

         nir_builder b = nir_builder_at(nir_before_instr(earliest));
         nir_def *D[3], *V[3];
         for (unsigned k = 0; k < 3; k++) {
            nir_def *l = nir_channel(&b, cands[i].L[k].def, cands[i].L[k].comp);
            nir_def *p0 = nir_channel(&b, cands[i].P0[k].def, cands[i].P0[k].comp);
            D[k] = nir_fsub(&b, p0, l);
            nir_def *va = nir_channel(&b, cands[i].step[k].a.def, cands[i].step[k].a.comp);
            nir_def *v = cands[i].step[k].b.def
                            ? nir_fmul(&b, va, nir_channel(&b, cands[i].step[k].b.def,
                                                           cands[i].step[k].b.comp))
                            : va;
            if (cands[i].step[k].neg)
               v = nir_fneg(&b, v);
            V[k] = v;
         }
         nir_def *vv = nir_ffma(&b, V[2], V[2],
                                nir_ffma(&b, V[1], V[1], nir_fmul(&b, V[0], V[0])));
         nir_def *dv = nir_ffma(&b, D[2], V[2],
                                nir_ffma(&b, D[1], V[1], nir_fmul(&b, D[0], V[0])));
         nir_def *zero_v = nir_feq_imm(&b, vv, 0.0f);
         nir_def *inv_vlen = nir_bcsel(&b, zero_v, nir_imm_float(&b, 0.0f), nir_frsq(&b, vv));
         nir_def *base = nir_fmul(&b, dv, inv_vlen);
         nir_def *t_star = nir_fneg(&b, nir_fmul(&b, base, inv_vlen));
         nir_def *Dp[3];
         for (unsigned k = 0; k < 3; k++)
            Dp[k] = nir_ffma(&b, t_star, V[k], D[k]);
         nir_def *d_perp_sq = nir_ffma(&b, Dp[2], Dp[2],
                                       nir_ffma(&b, Dp[1], Dp[1], nir_fmul(&b, Dp[0], Dp[0])));
         nir_def *vlen = nir_fmul(&b, vv, inv_vlen);

         for (unsigned m = 0; m < mcount; m++) {
            struct ray_cand *mc = &cands[members[m]];
            mc->used = true;
            float cf = member_coeffs[m];
            b.cursor = nir_before_instr(&mc->dsq->instr);
            nir_def *s_i = cf == 0.0f ? base : nir_ffma(&b, nir_imm_float(&b, cf), vlen, base);
            nir_def *new_dsq = nir_ffma(&b, s_i, s_i, d_perp_sq);
            nir_def_replace(&mc->dsq->def, new_dsq);
         }
         any_progress = true;
      }
   }

   if (any_progress) {
      nir_opt_dce(shader);
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   return any_progress;
}

static bool native_collect_sum_of_products(nir_scalar s, bool is_root,
                                           nir_scalar a[4], nir_scalar b[4],
                                           unsigned *count)
{
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (nir_alu_instr_is_exact(alu) || (alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;
   if (!is_root && (s.def->num_components != 1 || !list_is_singular(&s.def->uses)))
      return false;

   if (alu->op == nir_op_fmul) {
      if (*count >= 4)
         return false;
      a[*count] = nir_scalar_chase_alu_src(s, 0);
      b[*count] = nir_scalar_chase_alu_src(s, 1);
      (*count)++;
      return true;
   }
   if (alu->op == nir_op_ffma) {
      if (*count >= 4)
         return false;
      a[*count] = nir_scalar_chase_alu_src(s, 0);
      b[*count] = nir_scalar_chase_alu_src(s, 1);
      (*count)++;
      return native_collect_sum_of_products(nir_scalar_chase_alu_src(s, 2), false, a, b, count);
   }
   if (alu->op == nir_op_fadd) {
      return native_collect_sum_of_products(nir_scalar_chase_alu_src(s, 0), false, a, b, count) &&
             native_collect_sum_of_products(nir_scalar_chase_alu_src(s, 1), false, a, b, count);
   }
   return false;
}

static bool native_scalar_is_frsq_product(nir_scalar s, nir_scalar *vec_comp, nir_scalar *rsq)
{
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (alu->op != nir_op_fmul || nir_alu_instr_is_exact(alu) ||
       (alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;
   nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
   if (nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == nir_op_frsq) {
      *vec_comp = s0;
      *rsq = s1;
      return true;
   }
   if (nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_frsq) {
      *vec_comp = s1;
      *rsq = s0;
      return true;
   }
   return false;
}

static bool native_rsq_matches_vec(nir_scalar rsq, const nir_scalar v[4], unsigned n)
{
   if (!nir_scalar_is_alu(rsq) || rsq.def->bit_size != 32)
      return false;
   const nir_alu_instr *rsq_alu = nir_instr_as_alu(nir_def_instr(rsq.def));
   if (rsq_alu->op != nir_op_frsq || nir_alu_instr_is_exact(rsq_alu) ||
       (rsq_alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;

   nir_scalar sa[4], sb[4];
   unsigned sc = 0;
   if (!native_collect_sum_of_products(nir_scalar_chase_alu_src(rsq, 0), true, sa, sb, &sc) ||
       sc != n)
      return false;
   bool matched[4] = {false};
   for (unsigned i = 0; i < n; i++) {
      if (!nir_scalar_equal(sa[i], sb[i]))
         return false;
      bool found = false;
      for (unsigned j = 0; j < n; j++) {
         if (!matched[j] && nir_scalar_equal(sa[i], v[j])) {
            matched[j] = true;
            found = true;
            break;
         }
      }
      if (!found)
         return false;
   }
   return true;
}

static bool native_scalar_single_use(nir_scalar s)
{
   return s.def->num_components == 1 && list_is_singular(&s.def->uses);
}

/* Eliminate a redundant inner normalize inside an outer linear transform +
 * normalize: normalize(M * (v * rsq(dot(v, v)))) == normalize(M * v).
 * Because rsq(dot(v, v)) > 0 for every non-zero v and M is linear, scaling
 * every term of w = M * u by a common positive scalar cancels in w * rsq(w.w). */
static bool native_strip_inner_normalize(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *rsq_outer = nir_instr_as_alu(instr);
         if (rsq_outer->op != nir_op_frsq || rsq_outer->def.bit_size != 32 ||
             rsq_outer->def.num_components != 1 || nir_alu_instr_is_exact(rsq_outer) ||
             (rsq_outer->fp_math_ctrl & nir_fp_preserve_inf))
            continue;

         nir_scalar sq_a[4], sq_b[4];
         unsigned n = 0;
         if (!native_collect_sum_of_products(nir_scalar_chase_alu_src(nir_get_scalar(&rsq_outer->def, 0), 0),
                                             true, sq_a, sq_b, &n) ||
             n < 2)
            continue;

         bool all_sq = true;
         for (unsigned i = 0; i < n; i++) {
            if (!nir_scalar_equal(sq_a[i], sq_b[i]) || sq_a[i].def->num_components != 1) {
               all_sq = false;
               break;
            }
         }
         if (!all_sq)
            continue;

         /* Check that every component w[i] is used ONLY inside the dot(w, w)
          * feeding rsq_outer or in fmul(w[i], rsq_outer). */
         bool w_only_norm = true;
         for (unsigned i = 0; i < n && w_only_norm; i++) {
            nir_foreach_use(use, sq_a[i].def) {
               nir_instr *parent = nir_src_parent_instr(use);
               if (parent->type != nir_instr_type_alu) {
                  w_only_norm = false;
                  break;
               }
               nir_alu_instr *palu = nir_instr_as_alu(parent);
               if (palu->op == nir_op_fmul) {
                  nir_scalar p0 = nir_scalar_chase_alu_src(nir_get_scalar(&palu->def, 0), 0);
                  nir_scalar p1 = nir_scalar_chase_alu_src(nir_get_scalar(&palu->def, 0), 1);
                  bool is_sq_use = nir_scalar_equal(p0, sq_a[i]) && nir_scalar_equal(p1, sq_a[i]);
                  bool is_norm_use = (nir_scalar_equal(p0, sq_a[i]) && p1.def == &rsq_outer->def) ||
                                     (nir_scalar_equal(p1, sq_a[i]) && p0.def == &rsq_outer->def);
                  if (!is_sq_use && !is_norm_use)
                     w_only_norm = false;
               } else if (palu->op == nir_op_ffma) {
                  nir_scalar p0 = nir_scalar_chase_alu_src(nir_get_scalar(&palu->def, 0), 0);
                  nir_scalar p1 = nir_scalar_chase_alu_src(nir_get_scalar(&palu->def, 0), 1);
                  if (!(nir_scalar_equal(p0, sq_a[i]) && nir_scalar_equal(p1, sq_a[i])))
                     w_only_norm = false;
               } else {
                  w_only_norm = false;
               }
            }
            if (nir_def_used_by_if(sq_a[i].def))
               w_only_norm = false;
         }
         if (!w_only_norm)
            continue;

         /* Check that every w[i] is a sum of products where every term shares
          * one common strictly-positive inner rsq factor. */
         nir_scalar terms_lhs[4][4], terms_rhs[4][4];
         unsigned term_cnt[4] = {0};
         nir_scalar rsq_inner = {0};
         bool have_inner = false, ok = true;
         for (unsigned i = 0; i < n && ok; i++) {
            nir_scalar ta[4], tb[4];
            unsigned tc = 0;
            if (!native_collect_sum_of_products(sq_a[i], true, ta, tb, &tc) || tc == 0) {
               ok = false;
               break;
            }
            term_cnt[i] = tc;
            for (unsigned j = 0; j < tc; j++) {
               nir_scalar v_comp, r_cand;
               if (native_scalar_is_frsq_product(ta[j], &v_comp, &r_cand)) {
                  terms_lhs[i][j] = v_comp;
                  terms_rhs[i][j] = tb[j];
               } else if (native_scalar_is_frsq_product(tb[j], &v_comp, &r_cand)) {
                  terms_lhs[i][j] = ta[j];
                  terms_rhs[i][j] = v_comp;
               } else {
                  ok = false;
                  break;
               }
               if (!have_inner) {
                  rsq_inner = r_cand;
                  have_inner = true;
               } else if (!nir_scalar_equal(r_cand, rsq_inner)) {
                  ok = false;
                  break;
               }
            }
         }
         if (!ok || !have_inner || rsq_inner.def == &rsq_outer->def)
            continue;

         /* Verify rsq_inner is frsq of a non-negative sum of squares. */
         nir_scalar isq_a[4], isq_b[4];
         unsigned ic = 0;
         if (!native_collect_sum_of_products(nir_scalar_chase_alu_src(rsq_inner, 0),
                                             true, isq_a, isq_b, &ic) || ic < 2)
            continue;
         bool inner_pos = true;
         for (unsigned j = 0; j < ic; j++) {
            if (!nir_scalar_equal(isq_a[j], isq_b[j])) {
               inner_pos = false;
               break;
            }
         }
         if (!inner_pos)
            continue;

         /* Rebuild each w[i] without the inner rsq factor. */
         nir_builder b = nir_builder_create(impl);
         for (unsigned i = 0; i < n; i++) {
            nir_instr *wi_instr = nir_def_instr(sq_a[i].def);
            b.cursor = nir_before_instr(wi_instr);
            nir_def *acc = NULL;
            for (unsigned j = 0; j < term_cnt[i]; j++) {
               nir_def *l = nir_channel(&b, terms_lhs[i][j].def, terms_lhs[i][j].comp);
               nir_def *r = nir_channel(&b, terms_rhs[i][j].def, terms_rhs[i][j].comp);
               acc = acc ? nir_ffma(&b, l, r, acc) : nir_fmul(&b, l, r);
            }
            nir_def_replace(sq_a[i].def, acc);
         }
         progress = true;
      }
   }

   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

static nir_scalar
native_strip_fneg_scalar(nir_scalar s, bool *negated)
{
   bool neg = false;
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fneg) {
      const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
      if (!native_alu_default_fp(alu))
         break;
      s = nir_scalar_chase_alu_src(s, 0);
      neg = !neg;
   }
   if (negated)
      *negated = neg;
   return s;
}

/* Simplify normalizing a 2D sub-vector of an already-normalized 3D vector:
 * when w = v.xy * frsq(dot(v, v)) and every use of w and frsq(dot(w, w))
 * cancels the positive scalar r = frsq(dot(v, v)) via (w_i * (M * frsq(w.w))),
 * reuse xy2 = v.x^2 + v.y^2 directly inside dot(v, v) = xy2 + v.z^2 and
 * replace frsq(w.w) with frsq(xy2) and w_i with v_i. */
static bool
native_opt_normalize_subvec(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_metadata_require(impl, nir_metadata_dominance);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *rsq_outer = nir_instr_as_alu(instr);
         if (!native_alu_is_relaxed_scalar_op(rsq_outer, nir_op_frsq))
            continue;

         nir_scalar s_xy = nir_scalar_chase_alu_src(nir_get_scalar(&rsq_outer->def, 0), 0);
         nir_scalar sq_a[4], sq_b[4];
         unsigned n = 0;
         if (!native_collect_sum_of_products(s_xy, true, sq_a, sq_b, &n) || n != 2)
            continue;
         if (!nir_scalar_equal(sq_a[0], sq_b[0]) || !nir_scalar_equal(sq_a[1], sq_b[1]) ||
             sq_a[0].def->num_components != 1 || sq_a[1].def->num_components != 1 ||
             nir_scalar_equal(sq_a[0], sq_a[1]))
            continue;

         nir_scalar w[2] = { sq_a[0], sq_a[1] };
         nir_scalar v[2], r0, r1;
         if (!native_scalar_is_frsq_product(w[0], &v[0], &r0) ||
             !native_scalar_is_frsq_product(w[1], &v[1], &r1) ||
             !nir_scalar_equal(r0, r1) || r0.def == &rsq_outer->def)
            continue;

         nir_scalar dot3_sc = nir_scalar_chase_alu_src(r0, 0);
         if (!nir_scalar_is_alu(dot3_sc) || dot3_sc.def->num_components != 1)
            continue;
         nir_alu_instr *dot3_alu = nir_instr_as_alu(nir_def_instr(dot3_sc.def));
         if (nir_alu_instr_is_exact(dot3_alu) ||
             (dot3_alu->fp_math_ctrl & nir_fp_preserve_inf))
            continue;

         nir_scalar isq_a[4], isq_b[4];
         unsigned ic = 0;
         if (!native_collect_sum_of_products(dot3_sc, true, isq_a, isq_b, &ic) || ic != 3)
            continue;
         if (!nir_scalar_equal(isq_a[0], isq_b[0]) ||
             !nir_scalar_equal(isq_a[1], isq_b[1]) ||
             !nir_scalar_equal(isq_a[2], isq_b[2]))
            continue;

         bool matched_v[3] = { false, false, false };
         bool found_v0 = false, found_v1 = false;
         nir_scalar v0_abs = native_strip_fneg_scalar(v[0], NULL);
         nir_scalar v1_abs = native_strip_fneg_scalar(v[1], NULL);
         for (unsigned k = 0; k < 3; k++) {
            nir_scalar term_abs = native_strip_fneg_scalar(isq_a[k], NULL);
            if (!found_v0 && nir_scalar_equal(term_abs, v0_abs)) {
               matched_v[k] = true;
               found_v0 = true;
            } else if (!found_v1 && nir_scalar_equal(term_abs, v1_abs)) {
               matched_v[k] = true;
               found_v1 = true;
            }
         }
         if (!found_v0 || !found_v1)
            continue;
         unsigned rem_idx = !matched_v[0] ? 0 : (!matched_v[1] ? 1 : 2);
         nir_scalar v_other = isq_a[rem_idx];

         /* Trace the pure-fmul chain rooted at rsq_outer and ensure every
          * terminal use multiplies by w[0] or w[1] so r cancels everywhere. */
         nir_def *chain[16];
         unsigned chain_cnt = 0;
         chain[chain_cnt++] = &rsq_outer->def;

         struct {
            nir_alu_instr *alu;
            unsigned w_idx;
            unsigned w_src;
         } terms[16];
         unsigned term_cnt = 0;
         bool used_w[2] = { false, false };
         bool chain_ok = true;

         for (unsigned ci = 0; ci < chain_cnt && chain_ok; ci++) {
            nir_def *cd = chain[ci];
            if (nir_def_used_by_if(cd) || cd == w[0].def || cd == w[1].def ||
                cd == r0.def) {
               chain_ok = false;
               break;
            }
            nir_foreach_use(use, cd) {
               nir_instr *parent = nir_src_parent_instr(use);
               if (parent->type != nir_instr_type_alu) {
                  chain_ok = false;
                  break;
               }
               nir_alu_instr *palu = nir_instr_as_alu(parent);
               if (palu->def.bit_size != 32 || palu->def.num_components != 1 ||
                   nir_alu_instr_is_exact(palu) ||
                   (palu->fp_math_ctrl & nir_fp_preserve_inf) ||
                   (palu->op != nir_op_fmul && palu->op != nir_op_ffma)) {
                  chain_ok = false;
                  break;
               }
               nir_scalar p0 = nir_scalar_resolved(palu->src[0].src.ssa, palu->src[0].swizzle[0]);
               nir_scalar p1 = nir_scalar_resolved(palu->src[1].src.ssa, palu->src[1].swizzle[0]);
               bool in0 = (p0.def == cd);
               bool in1 = (p1.def == cd);
               if (in0 == in1 || (palu->op == nir_op_ffma &&
                                  palu->src[2].src.ssa == cd)) {
                  chain_ok = false;
                  break;
               }
               unsigned other_slot = in0 ? 1 : 0;
               nir_scalar other = in0 ? p1 : p0;
               if (nir_scalar_equal(other, w[0]) || nir_scalar_equal(other, w[1])) {
                  if (term_cnt >= ARRAY_SIZE(terms)) {
                     chain_ok = false;
                     break;
                  }
                  unsigned wi = nir_scalar_equal(other, w[0]) ? 0 : 1;
                  terms[term_cnt].alu = palu;
                  terms[term_cnt].w_idx = wi;
                  terms[term_cnt].w_src = other_slot;
                  term_cnt++;
                  used_w[wi] = true;
               } else if (palu->op == nir_op_fmul) {
                  bool seen = false;
                  for (unsigned k = 0; k < chain_cnt; k++) {
                     if (chain[k] == &palu->def) {
                        seen = true;
                        break;
                     }
                  }
                  if (!seen) {
                     if (chain_cnt >= ARRAY_SIZE(chain)) {
                        chain_ok = false;
                        break;
                     }
                     chain[chain_cnt++] = &palu->def;
                  }
               } else {
                  chain_ok = false;
                  break;
               }
            }
         }
         if (!chain_ok || !used_w[0] || !used_w[1])
            continue;

         /* Verify every use of w[0] and w[1] is either squaring inside s_xy
          * or one of the recorded terminal consumers above. */
         bool w_ok = true;
         for (unsigned wi = 0; wi < 2 && w_ok; wi++) {
            if (nir_def_used_by_if(w[wi].def)) {
               w_ok = false;
               break;
            }
            nir_foreach_use(use, w[wi].def) {
               nir_instr *parent = nir_src_parent_instr(use);
               if (parent->type != nir_instr_type_alu) {
                  w_ok = false;
                  break;
               }
               nir_alu_instr *palu = nir_instr_as_alu(parent);
               bool is_term = false;
               for (unsigned ti = 0; ti < term_cnt; ti++) {
                  if (terms[ti].alu == palu && terms[ti].w_idx == wi &&
                      use == &palu->src[terms[ti].w_src].src) {
                     is_term = true;
                     break;
                  }
               }
               if (is_term)
                  continue;

               bool is_sq = false;
               if (palu->op == nir_op_fmul || palu->op == nir_op_ffma) {
                  nir_scalar p0 = nir_scalar_resolved(palu->src[0].src.ssa, palu->src[0].swizzle[0]);
                  nir_scalar p1 = nir_scalar_resolved(palu->src[1].src.ssa, palu->src[1].swizzle[0]);
                  if (nir_scalar_equal(p0, w[wi]) && nir_scalar_equal(p1, w[wi]) &&
                      (palu->op == nir_op_fmul || use != &palu->src[2].src)) {
                     /* Ensure this square feeds s_xy (either directly or as
                      * single-use child of s_xy). */
                     if (&palu->def == s_xy.def ||
                         (list_is_singular(&palu->def.uses) &&
                          nir_src_parent_instr(list_first_entry(&palu->def.uses, nir_src, use_link)) ==
                             nir_def_instr(s_xy.def)))
                        is_sq = true;
                  }
               }
               if (!is_sq) {
                  w_ok = false;
                  break;
               }
            }
         }
         if (!w_ok)
            continue;

         if (!native_scalar_dominates_instr(v[0], &dot3_alu->instr) ||
             !native_scalar_dominates_instr(v[1], &dot3_alu->instr) ||
             !native_scalar_dominates_instr(v_other, &dot3_alu->instr) ||
             !nir_block_dominates(dot3_alu->instr.block, rsq_outer->instr.block))
            continue;

         nir_builder b = nir_builder_at(nir_before_instr(&dot3_alu->instr));
         nir_def *d0 = nir_channel(&b, v[0].def, v[0].comp);
         nir_def *d1 = nir_channel(&b, v[1].def, v[1].comp);
         nir_def *d2 = nir_channel(&b, v_other.def, v_other.comp);
         nir_def *xy2 = nir_ffma(&b, d0, d0, nir_fmul(&b, d1, d1));
         nir_def *new_dot3 = nir_ffma(&b, d2, d2, xy2);
         nir_def_replace(&dot3_alu->def, new_dot3);

         nir_src_rewrite(&rsq_outer->src[0].src, xy2);
         rsq_outer->src[0].swizzle[0] = 0;

         for (unsigned ti = 0; ti < term_cnt; ti++) {
            nir_alu_instr *palu = terms[ti].alu;
            unsigned wi = terms[ti].w_idx;
            unsigned slot = terms[ti].w_src;
            nir_src_rewrite(&palu->src[slot].src, v[wi].def);
            palu->src[slot].swizzle[0] = v[wi].comp;
         }

         progress = true;
      }
   }

   if (progress) {
      nir_opt_dce(shader);
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool
native_match_sum_of_two_prods(nir_scalar x, nir_scalar p0[2], nir_scalar p1[2])
{
   if (!nir_scalar_is_alu(x) || x.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(x.def));
   if (nir_alu_instr_is_exact(alu) || (alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;

   if (alu->op == nir_op_ffma) {
      nir_scalar addend = nir_scalar_chase_alu_src(x, 2);
      if (!nir_scalar_is_alu(addend) || nir_scalar_alu_op(addend) != nir_op_fmul)
         return false;
      const nir_alu_instr *malu = nir_instr_as_alu(nir_def_instr(addend.def));
      if (nir_alu_instr_is_exact(malu) || (malu->fp_math_ctrl & nir_fp_preserve_inf))
         return false;
      p0[0] = nir_scalar_chase_alu_src(x, 0);
      p1[0] = nir_scalar_chase_alu_src(x, 1);
      p0[1] = nir_scalar_chase_alu_src(addend, 0);
      p1[1] = nir_scalar_chase_alu_src(addend, 1);
      return true;
   }
   if (alu->op == nir_op_fadd) {
      nir_scalar t0 = nir_scalar_chase_alu_src(x, 0);
      nir_scalar t1 = nir_scalar_chase_alu_src(x, 1);
      if (!nir_scalar_is_alu(t0) || nir_scalar_alu_op(t0) != nir_op_fmul ||
          !nir_scalar_is_alu(t1) || nir_scalar_alu_op(t1) != nir_op_fmul)
         return false;
      const nir_alu_instr *m0 = nir_instr_as_alu(nir_def_instr(t0.def));
      const nir_alu_instr *m1 = nir_instr_as_alu(nir_def_instr(t1.def));
      if (nir_alu_instr_is_exact(m0) || (m0->fp_math_ctrl & nir_fp_preserve_inf) ||
          nir_alu_instr_is_exact(m1) || (m1->fp_math_ctrl & nir_fp_preserve_inf))
         return false;
      p0[0] = nir_scalar_chase_alu_src(t0, 0);
      p1[0] = nir_scalar_chase_alu_src(t0, 1);
      p0[1] = nir_scalar_chase_alu_src(t1, 0);
      p1[1] = nir_scalar_chase_alu_src(t1, 1);
      return true;
   }
   return false;
}

static bool
native_scalar_is_unit_vec3(const nir_scalar vec[3])
{
   nir_scalar u[3], r[3];
   for (unsigned k = 0; k < 3; k++) {
      nir_scalar base = native_strip_fneg_scalar(vec[k], NULL);
      if (!native_scalar_is_frsq_product(base, &u[k], &r[k]))
         return false;
      if (k > 0 && !nir_scalar_equal(r[k], r[0]))
         return false;
   }
   nir_scalar sq_a[4], sq_b[4];
   unsigned n = 0;
   if (!native_collect_sum_of_products(nir_scalar_chase_alu_src(r[0], 0),
                                       true, sq_a, sq_b, &n) || n != 3)
      return false;
   bool matched[3] = { false, false, false };
   for (unsigned k = 0; k < 3; k++) {
      if (!nir_scalar_equal(sq_a[k], sq_b[k]))
         return false;
      nir_scalar ta = native_strip_fneg_scalar(sq_a[k], NULL);
      bool found = false;
      for (unsigned j = 0; j < 3; j++) {
         if (!matched[j] &&
             nir_scalar_equal(ta, native_strip_fneg_scalar(u[j], NULL))) {
            matched[j] = true;
            found = true;
            break;
         }
      }
      if (!found)
         return false;
   }
   return true;
}

static bool
native_match_ortho_projection_comp(nir_scalar s_comp, nir_scalar d_comp,
                                   nir_scalar *dot_out, nir_scalar *r_out)
{
   if (!nir_scalar_is_alu(s_comp) || s_comp.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s_comp.def));
   if (nir_alu_instr_is_exact(alu) || (alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;

   nir_scalar m0, m1, addend;
   bool sub_prod = false;
   if (alu->op == nir_op_ffma) {
      m0 = nir_scalar_chase_alu_src(s_comp, 0);
      m1 = nir_scalar_chase_alu_src(s_comp, 1);
      addend = nir_scalar_chase_alu_src(s_comp, 2);
   } else if (alu->op == nir_op_fsub) {
      addend = nir_scalar_chase_alu_src(s_comp, 0);
      nir_scalar rhs = nir_scalar_chase_alu_src(s_comp, 1);
      if (!nir_scalar_is_alu(rhs) || nir_scalar_alu_op(rhs) != nir_op_fmul)
         return false;
      m0 = nir_scalar_chase_alu_src(rhs, 0);
      m1 = nir_scalar_chase_alu_src(rhs, 1);
      sub_prod = true;
   } else if (alu->op == nir_op_fadd) {
      nir_scalar t0 = nir_scalar_chase_alu_src(s_comp, 0);
      nir_scalar t1 = nir_scalar_chase_alu_src(s_comp, 1);
      bool n0 = false, n1 = false;
      nir_scalar t0_abs = native_strip_fneg_scalar(t0, &n0);
      nir_scalar t1_abs = native_strip_fneg_scalar(t1, &n1);
      if (nir_scalar_is_alu(t0_abs) && nir_scalar_alu_op(t0_abs) == nir_op_fmul) {
         m0 = nir_scalar_chase_alu_src(t0_abs, 0);
         m1 = nir_scalar_chase_alu_src(t0_abs, 1);
         addend = t1;
         sub_prod = n0;
      } else if (nir_scalar_is_alu(t1_abs) && nir_scalar_alu_op(t1_abs) == nir_op_fmul) {
         m0 = nir_scalar_chase_alu_src(t1_abs, 0);
         m1 = nir_scalar_chase_alu_src(t1_abs, 1);
         addend = t0;
         sub_prod = n1;
      } else {
         return false;
      }
   } else {
      return false;
   }

   bool neg0 = false, neg1 = false;
   nir_scalar a0 = native_strip_fneg_scalar(m0, &neg0);
   nir_scalar a1 = native_strip_fneg_scalar(m1, &neg1);
   bool total_neg = sub_prod ^ neg0 ^ neg1;
   if (!total_neg)
      return false;

   if (nir_scalar_equal(a0, d_comp)) {
      *dot_out = a1;
      *r_out = addend;
      return true;
   }
   if (nir_scalar_equal(a1, d_comp)) {
      *dot_out = a0;
      *r_out = addend;
      return true;
   }
   return false;
}

/* Eliminate redundant frsq(dot(L, L)) when L = cos(t)*D + sin(t)*normalize(S)
 * with unit D and S = R - dot(D, R)*D (so D ⊥ S and |L| == 1 identically). */
static bool
native_opt_unit_ortho_normalize(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *rsq_L = nir_instr_as_alu(instr);
         if (!native_alu_is_relaxed_scalar_op(rsq_L, nir_op_frsq))
            continue;

         nir_scalar sq_a[4], sq_b[4];
         unsigned n = 0;
         if (!native_collect_sum_of_products(
                nir_scalar_chase_alu_src(nir_get_scalar(&rsq_L->def, 0), 0),
                true, sq_a, sq_b, &n) || n != 3)
            continue;
         if (!nir_scalar_equal(sq_a[0], sq_b[0]) ||
             !nir_scalar_equal(sq_a[1], sq_b[1]) ||
             !nir_scalar_equal(sq_a[2], sq_b[2]))
            continue;

         nir_scalar p0[3][2], p1[3][2];
         bool parsed = true;
         for (unsigned k = 0; k < 3; k++) {
            if (!native_match_sum_of_two_prods(sq_a[k], p0[k], p1[k])) {
               parsed = false;
               break;
            }
         }
         if (!parsed)
            continue;

         /* Try each factor of L[0]'s two products as the trig coeff c = cos/sin(theta). */
         nir_scalar trig_cands[4] = { p0[0][0], p1[0][0], p0[0][1], p1[0][1] };
         bool folded = false;
         for (unsigned tc = 0; tc < 4 && !folded; tc++) {
            nir_scalar c_raw = trig_cands[tc];
            nir_scalar c = native_strip_fneg_scalar(c_raw, NULL);
            if (!nir_scalar_is_alu(c))
               continue;
            nir_op cop = nir_scalar_alu_op(c);
            if (cop != nir_op_fcos && cop != nir_op_fsin)
               continue;
            nir_op want_other_trig = (cop == nir_op_fcos) ? nir_op_fsin : nir_op_fcos;
            nir_scalar theta = nir_scalar_chase_alu_src(c, 0);

            nir_scalar D[3], o0[3], o1[3];
            bool all_have_c = true;
            for (unsigned k = 0; k < 3; k++) {
               int matched_term = -1;
               if (nir_scalar_equal(p0[k][0], c_raw)) {
                  D[k] = p1[k][0];
                  matched_term = 0;
               } else if (nir_scalar_equal(p1[k][0], c_raw)) {
                  D[k] = p0[k][0];
                  matched_term = 0;
               } else if (nir_scalar_equal(p0[k][1], c_raw)) {
                  D[k] = p1[k][1];
                  matched_term = 1;
               } else if (nir_scalar_equal(p1[k][1], c_raw)) {
                  D[k] = p0[k][1];
                  matched_term = 1;
               } else {
                  all_have_c = false;
                  break;
               }
               o0[k] = p0[k][1 - matched_term];
               o1[k] = p1[k][1 - matched_term];
            }
            if (!all_have_c || !native_scalar_is_unit_vec3(D))
               continue;

            /* Identify S[k] and common scale (rsq_S * s) or s * (S[k] * rsq_S). */
            nir_scalar S[3], rsq_S = {0}, s_trig = {0};
            bool got_s_term = false;

            /* Case 1: common factor k_s = fmul(rsq_S, s) multiplying S[k]. */
            nir_scalar ks_cands[2] = { o0[0], o1[0] };
            for (unsigned kc = 0; kc < 2 && !got_s_term; kc++) {
               nir_scalar ks = ks_cands[kc];
               nir_scalar ks_abs = native_strip_fneg_scalar(ks, NULL);
               if (!nir_scalar_is_alu(ks_abs) || nir_scalar_alu_op(ks_abs) != nir_op_fmul)
                  continue;
               nir_scalar ka = nir_scalar_chase_alu_src(ks_abs, 0);
               nir_scalar kb = nir_scalar_chase_alu_src(ks_abs, 1);
               nir_scalar r_cand, s_cand;
               if (nir_scalar_is_alu(ka) && nir_scalar_alu_op(ka) == nir_op_frsq) {
                  r_cand = ka;
                  s_cand = native_strip_fneg_scalar(kb, NULL);
               } else if (nir_scalar_is_alu(kb) && nir_scalar_alu_op(kb) == nir_op_frsq) {
                  r_cand = kb;
                  s_cand = native_strip_fneg_scalar(ka, NULL);
               } else {
                  continue;
               }
               if (!nir_scalar_is_alu(s_cand) || nir_scalar_alu_op(s_cand) != want_other_trig ||
                   !nir_scalar_equal(nir_scalar_chase_alu_src(s_cand, 0), theta))
                  continue;

               bool ok_ks = true;
               for (unsigned k = 0; k < 3; k++) {
                  if (nir_scalar_equal(o0[k], ks))
                     S[k] = o1[k];
                  else if (nir_scalar_equal(o1[k], ks))
                     S[k] = o0[k];
                  else {
                     ok_ks = false;
                     break;
                  }
               }
               if (ok_ks) {
                  rsq_S = r_cand;
                  s_trig = s_cand;
                  got_s_term = true;
               }
            }

            /* Case 2: common factor s = sin/cos(theta) multiplying (S[k] * rsq_S). */
            for (unsigned kc = 0; kc < 2 && !got_s_term; kc++) {
               nir_scalar s_raw = ks_cands[kc];
               nir_scalar s_abs = native_strip_fneg_scalar(s_raw, NULL);
               if (!nir_scalar_is_alu(s_abs) || nir_scalar_alu_op(s_abs) != want_other_trig ||
                   !nir_scalar_equal(nir_scalar_chase_alu_src(s_abs, 0), theta))
                  continue;
               bool ok_s = true;
               for (unsigned k = 0; k < 3; k++) {
                  nir_scalar shat;
                  if (nir_scalar_equal(o0[k], s_raw))
                     shat = o1[k];
                  else if (nir_scalar_equal(o1[k], s_raw))
                     shat = o0[k];
                  else {
                     ok_s = false;
                     break;
                  }
                  nir_scalar rk;
                  if (!native_scalar_is_frsq_product(native_strip_fneg_scalar(shat, NULL),
                                                     &S[k], &rk)) {
                     ok_s = false;
                     break;
                  }
                  if (k == 0)
                     rsq_S = rk;
                  else if (!nir_scalar_equal(rk, rsq_S)) {
                     ok_s = false;
                     break;
                  }
               }
               if (ok_s) {
                  s_trig = s_abs;
                  got_s_term = true;
               }
            }
            if (!got_s_term || !s_trig.def)
               continue;

            /* Verify rsq_S = frsq(S[0]^2 + S[1]^2 + S[2]^2). */
            nir_scalar ssq_a[4], ssq_b[4];
            unsigned sn = 0;
            if (!native_collect_sum_of_products(nir_scalar_chase_alu_src(rsq_S, 0),
                                                true, ssq_a, ssq_b, &sn) || sn != 3)
               continue;
            bool smatched[3] = { false, false, false };
            bool s_norm_ok = true;
            for (unsigned k = 0; k < 3; k++) {
               if (!nir_scalar_equal(ssq_a[k], ssq_b[k])) {
                  s_norm_ok = false;
                  break;
               }
               nir_scalar ta = native_strip_fneg_scalar(ssq_a[k], NULL);
               bool found = false;
               for (unsigned j = 0; j < 3; j++) {
                  if (!smatched[j] &&
                      nir_scalar_equal(ta, native_strip_fneg_scalar(S[j], NULL))) {
                     smatched[j] = true;
                     found = true;
                     break;
                  }
               }
               if (!found) {
                  s_norm_ok = false;
                  break;
               }
            }
            if (!s_norm_ok)
               continue;

            /* Verify S[k] = R[k] - dot(D, R) * D[k] (so D ⊥ S). */
            nir_scalar dot_DR = {0}, R[3];
            bool ortho_ok = true;
            for (unsigned k = 0; k < 3; k++) {
               nir_scalar dk_dot, rk;
               if (!native_match_ortho_projection_comp(S[k], D[k], &dk_dot, &rk)) {
                  ortho_ok = false;
                  break;
               }
               if (k == 0)
                  dot_DR = dk_dot;
               else if (!nir_scalar_equal(dk_dot, dot_DR)) {
                  ortho_ok = false;
                  break;
               }
               R[k] = rk;
            }
            if (!ortho_ok)
               continue;

            nir_scalar da[4], db[4];
            unsigned dn = 0;
            if (!native_collect_sum_of_products(dot_DR, true, da, db, &dn) || dn != 3)
               continue;
            bool dmatched[3] = { false, false, false };
            bool dot_ok = true;
            for (unsigned k = 0; k < 3; k++) {
               bool found = false;
               for (unsigned j = 0; j < 3; j++) {
                  if (dmatched[j])
                     continue;
                  if ((nir_scalar_equal(da[k], D[j]) && nir_scalar_equal(db[k], R[j])) ||
                      (nir_scalar_equal(da[k], R[j]) && nir_scalar_equal(db[k], D[j]))) {
                     dmatched[j] = true;
                     found = true;
                     break;
                  }
               }
               if (!found) {
                  dot_ok = false;
                  break;
               }
            }
            if (!dot_ok)
               continue;

            nir_builder b = nir_builder_at(nir_before_instr(&rsq_L->instr));
            nir_def_replace(&rsq_L->def, nir_imm_float(&b, 1.0f));
            progress = true;
            folded = true;
         }
      }
   }

   if (progress) {
      nir_opt_algebraic(shader);
      nir_opt_dce(shader);
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool native_is_const_like_def(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
      return op == nir_intrinsic_load_preamble ||
             op == nir_intrinsic_load_uniform ||
             op == nir_intrinsic_load_push_constant;
   }
   return false;
}

static bool native_sink_branch_only_alu(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool any_progress = false;

   for (unsigned pass = 0; pass < 4; pass++) {
      nir_metadata_require(impl, nir_metadata_block_index);
      bool progress = false;

      nir_foreach_block(block, impl) {
         nir_cf_node *next_node = nir_cf_node_next(&block->cf_node);
         if (!next_node || next_node->type != nir_cf_node_if)
            continue;
         nir_if *nif = nir_cf_node_as_if(next_node);
         nir_block *then_first = nir_if_first_then_block(nif);
         nir_block *then_last = nir_if_last_then_block(nif);
         nir_block *else_first = nir_if_first_else_block(nif);
         nir_block *else_last = nir_if_last_else_block(nif);

         for (unsigned arm = 0; arm < 2; arm++) {
            unsigned arm_start = arm == 0 ? then_first->index : else_first->index;
            unsigned arm_end = arm == 0 ? then_last->index : else_last->index;
            nir_block *target = arm == 0 ? then_first : else_first;
            unsigned if_start = then_first->index;

            nir_alu_instr *cands[64];
            unsigned ncands = 0;

            nir_foreach_instr_reverse(instr, block) {
               if (ncands >= ARRAY_SIZE(cands))
                  break;
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->def.num_components != 1 || alu->def.bit_size > 32 ||
                   nir_def_used_by_if(&alu->def) ||
                   list_is_empty(&alu->def.uses))
                  continue;

               bool all_in_arm = true;
               nir_foreach_use(use, &alu->def) {
                  nir_instr *u = nir_src_parent_instr(use);
                  unsigned ub = u->block->index;
                  if (ub >= arm_start && ub <= arm_end)
                     continue;
                  bool in_cands = false;
                  for (unsigned k = 0; k < ncands; k++) {
                     if (&cands[k]->instr == u) {
                        in_cands = true;
                        break;
                     }
                  }
                  if (!in_cands) {
                     all_in_arm = false;
                     break;
                  }
               }
               if (all_in_arm)
                  cands[ncands++] = alu;
            }

            if (!ncands)
               continue;

            /* Count distinct non-const-like SSA inputs that would newly become
             * live across the if entry (not already used in or after nif). */
            nir_def *new_ins[128];
            unsigned n_new = 0;
            bool overflow = false;
            for (unsigned k = 0; k < ncands && !overflow; k++) {
               nir_alu_instr *alu = cands[k];
               unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
               for (unsigned s = 0; s < nsrcs; s++) {
                  nir_def *sd = alu->src[s].src.ssa;
                  if (native_is_const_like_def(sd))
                     continue;
                  bool in_cands = false;
                  for (unsigned c = 0; c < ncands; c++) {
                     if (&cands[c]->def == sd) {
                        in_cands = true;
                        break;
                     }
                  }
                  if (in_cands)
                     continue;
                  bool already_live_after = false;
                  if (nir_def_used_by_if(sd)) {
                     nir_foreach_use_including_if(u, sd) {
                        if (nir_src_is_if(u)) {
                           nir_if *uif = nir_src_parent_if(u);
                           if (uif != nif &&
                               nir_if_first_then_block(uif)->index >= if_start) {
                              already_live_after = true;
                              break;
                           }
                        }
                     }
                  }
                  if (!already_live_after) {
                     nir_foreach_use(u, sd) {
                        nir_instr *ui = nir_src_parent_instr(u);
                        if (ui->block->index >= if_start) {
                           already_live_after = true;
                           break;
                        }
                     }
                  }
                  if (already_live_after)
                     continue;
                  bool seen = false;
                  for (unsigned j = 0; j < n_new; j++) {
                     if (new_ins[j] == sd) {
                        seen = true;
                        break;
                     }
                  }
                  if (!seen) {
                     if (n_new >= ARRAY_SIZE(new_ins)) {
                        overflow = true;
                        break;
                     }
                     new_ins[n_new++] = sd;
                  }
               }
            }

            if (overflow || n_new > ncands)
               continue;

            /* Insert in reverse-collected order at block head -> preserves def-before-use. */
            for (unsigned k = 0; k < ncands; k++) {
               nir_instr_move(nir_before_block_after_phis(target), &cands[k]->instr);
            }
            progress = true;
            any_progress = true;
         }
      }

      if (!progress)
         break;
   }

   if (any_progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return any_progress;
}

/* When the vertex shader exports clip-space (z, w) unchanged into a smooth
 * varying V and the fragment shader reads V.z / V.w under default depth range
 * [0, 1] without depth clamping, replace V.z / V.w with hardware FragCoord.z
 * (2 * FragCoord.z - 1 when !clip_halfz), removing the varying and frcp SFU. */
static bool native_fold_clip_zw_ratio(nir_shader *vert, nir_shader *frag, bool clip_halfz)
{
   if (vert->xfb_info || frag->info.float_controls_execution_mode)
      return false;

   nir_function_impl *vimpl = nir_shader_get_entrypoint(vert);
   nir_intrinsic_instr *pos_store = NULL;
   unsigned pos_stores = 0;
   nir_foreach_block(block, vimpl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
         if (d && d->deref_type == nir_deref_type_var &&
             d->var->data.mode == nir_var_shader_out &&
             d->var->data.location == VARYING_SLOT_POS) {
            pos_store = intr;
            pos_stores++;
         }
      }
   }
   if (pos_stores != 1 || (nir_intrinsic_write_mask(pos_store) & 0xc) != 0xc)
      return false;

   nir_scalar pos_z = nir_scalar_resolved(pos_store->src[1].ssa, 2);
   nir_scalar pos_w = nir_scalar_resolved(pos_store->src[1].ssa, 3);

   nir_function_impl *fimpl = nir_shader_get_entrypoint(frag);
   bool any_progress = false;
   nir_intrinsic_instr *v_stores_to_check[64] = {0};
   uint64_t folded_locs = 0;

   nir_foreach_shader_in_variable(in_var, frag) {
      int loc = in_var->data.location;
      if (loc < VARYING_SLOT_VAR0 || loc >= 64 ||
          (in_var->data.interpolation != INTERP_MODE_NONE &&
           in_var->data.interpolation != INTERP_MODE_SMOOTH))
         continue;
      nir_variable *out_var = nir_find_variable_with_location(vert, nir_var_shader_out, loc);
      if (!out_var)
         continue;

      nir_intrinsic_instr *v_store = NULL;
      unsigned v_stores = 0;
      bool v_other = false;
      nir_foreach_block(block, vimpl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_var || d->var != out_var)
               continue;
            nir_foreach_use(use, &d->def) {
               nir_instr *u = nir_src_parent_instr(use);
               if (u->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(u)->intrinsic == nir_intrinsic_store_deref &&
                   nir_instr_as_intrinsic(u)->src[0].ssa == &d->def) {
                  v_store = nir_instr_as_intrinsic(u);
                  v_stores++;
               } else {
                  v_other = true;
               }
            }
         }
      }
      if (v_stores != 1 || v_other)
         continue;

      unsigned wm = nir_intrinsic_write_mask(v_store);
      unsigned comps = v_store->src[1].ssa->num_components;
      int cz = -1, cw = -1;
      for (unsigned c = 0; c < comps; c++) {
         if (!(wm & BITFIELD_BIT(c)))
            continue;
         nir_scalar s = nir_scalar_resolved(v_store->src[1].ssa, c);
         if (cz < 0 && nir_scalar_equal(s, pos_z))
            cz = (int)c;
         if (cw < 0 && nir_scalar_equal(s, pos_w))
            cw = (int)c;
      }
      if (cz < 0 || cw < 0 || cz == cw)
         continue;

      /* Verify in_var in frag is only read via plain load_deref (no interp_at_*). */
      bool plain_loads = true;
      nir_foreach_block(block, fimpl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_var || d->var != in_var)
               continue;
            nir_foreach_use(use, &d->def) {
               nir_instr *u = nir_src_parent_instr(use);
               if (u->type != nir_instr_type_intrinsic ||
                   nir_instr_as_intrinsic(u)->intrinsic != nir_intrinsic_load_deref)
                  plain_loads = false;
            }
         }
      }
      if (!plain_loads)
         continue;

      nir_variable *fpos = NULL;
      bool loc_progress = false;
      nir_builder fb = nir_builder_create(fimpl);

      nir_foreach_block(block, fimpl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
                nir_alu_instr_is_exact(alu))
               continue;

            nir_scalar num = {0}, den = {0};
            if (alu->op == nir_op_fdiv) {
               num = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
               den = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);
            } else if (alu->op == nir_op_fmul) {
               nir_scalar s0 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
               nir_scalar s1 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);
               if (nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == nir_op_frcp) {
                  num = s0;
                  den = nir_scalar_chase_alu_src(s1, 0);
               } else if (nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_frcp) {
                  num = s1;
                  den = nir_scalar_chase_alu_src(s0, 0);
               } else {
                  continue;
               }
            } else {
               continue;
            }

            nir_instr *ni = nir_def_instr(num.def);
            nir_instr *di = nir_def_instr(den.def);
            if (ni->type != nir_instr_type_intrinsic || di->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *nl = nir_instr_as_intrinsic(ni);
            nir_intrinsic_instr *dl = nir_instr_as_intrinsic(di);
            if (nl->intrinsic != nir_intrinsic_load_deref ||
                dl->intrinsic != nir_intrinsic_load_deref)
               continue;
            nir_deref_instr *nd = nir_src_as_deref(nl->src[0]);
            nir_deref_instr *dd = nir_src_as_deref(dl->src[0]);
            if (!nd || !dd || nd->deref_type != nir_deref_type_var ||
                dd->deref_type != nir_deref_type_var ||
                nd->var != in_var || dd->var != in_var ||
                (int)num.comp != cz || (int)den.comp != cw)
               continue;

            if (!fpos) {
               fpos = nir_get_variable_with_location(frag, nir_var_shader_in,
                                                     VARYING_SLOT_POS, glsl_vec4_type());
               fpos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
            }
            fb.cursor = nir_before_instr(&alu->instr);
            nir_def *fcz = nir_channel(&fb, nir_load_var(&fb, fpos), 2);
            nir_def *ndc_z = clip_halfz ? fcz
                                        : nir_ffma(&fb, fcz, nir_imm_float(&fb, 2.0f),
                                                   nir_imm_float(&fb, -1.0f));
            nir_def_replace(&alu->def, ndc_z);
            loc_progress = true;
         }
      }

      if (loc_progress) {
         any_progress = true;
         folded_locs |= BITFIELD64_BIT(loc);
         v_stores_to_check[loc] = v_store;
      }
   }

   if (any_progress) {
      nir_opt_dce(frag);
      nir_remove_dead_variables(frag, nir_var_shader_in, NULL);
      nir_shader_gather_info(frag, fimpl);
      bool vert_changed = false;
      u_foreach_bit64(loc, folded_locs) {
         if (!(frag->info.inputs_read & BITFIELD64_BIT(loc)) && v_stores_to_check[loc]) {
            nir_instr_remove(&v_stores_to_check[loc]->instr);
            vert_changed = true;
         }
      }
      if (vert_changed) {
         nir_opt_dce(vert);
         nir_remove_dead_variables(vert, nir_var_shader_out, NULL);
         nir_shader_gather_info(vert, vimpl);
         nir_progress(true, vimpl, nir_metadata_control_flow);
      }
      nir_progress(true, fimpl, nir_metadata_control_flow);
   }
   return any_progress;
}

/* Fold dot(normalize(A), normalize(B)) -> (dot(A, B) * rsqA) * rsqB when both
 * normalized vectors have no other uses, and dot(U, normalize(B)) -> dot(U, B) * rsqB
 * when U is also unit-length (verified normalize) and normalize(B) has no other uses.
 * By Cauchy-Schwarz, |A . B| <= max(|A|^2, |B|^2), avoiding new overflow/underflow. */
static bool native_fold_normalized_dot_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const bool default_fp = data && *(const bool *)data;
   if (!default_fp || alu->def.bit_size != 32 || alu->def.num_components != 1 ||
       nir_alu_instr_is_exact(alu) || (alu->op != nir_op_ffma && alu->op != nir_op_fadd))
      return false;

   nir_scalar a[4], c[4];
   unsigned n = 0;
   if (!native_collect_sum_of_products(nir_get_scalar(&alu->def, 0), true, a, c, &n) ||
       n < 2)
      return false;

   /* Align common rsq factors across all n terms. */
   nir_scalar u0, rsq_cand;
   if (native_scalar_is_frsq_product(a[0], &u0, &rsq_cand)) {
      for (unsigned i = 1; i < n; i++) {
         nir_scalar ui, ri;
         if (native_scalar_is_frsq_product(a[i], &ui, &ri) && nir_scalar_equal(ri, rsq_cand))
            continue;
         if (native_scalar_is_frsq_product(c[i], &ui, &ri) && nir_scalar_equal(ri, rsq_cand))
            SWAP(a[i], c[i]);
      }
   } else if (native_scalar_is_frsq_product(c[0], &u0, &rsq_cand)) {
      SWAP(a[0], c[0]);
      for (unsigned i = 1; i < n; i++) {
         nir_scalar ui, ri;
         if (native_scalar_is_frsq_product(a[i], &ui, &ri) && nir_scalar_equal(ri, rsq_cand))
            continue;
         if (native_scalar_is_frsq_product(c[i], &ui, &ri) && nir_scalar_equal(ri, rsq_cand))
            SWAP(a[i], c[i]);
      }
   } else {
      return false;
   }

   nir_scalar u[4], v[4], rsqA = {0}, rsqB = {0};
   bool a_norm = true, b_norm = true;
   bool a_single = true, b_single = true;
   for (unsigned i = 0; i < n; i++) {
      nir_scalar ri;
      if (a_norm) {
         if (!native_scalar_is_frsq_product(a[i], &u[i], &ri))
            a_norm = false;
         else if (i == 0)
            rsqA = ri;
         else if (!nir_scalar_equal(ri, rsqA))
            a_norm = false;
         a_single &= native_scalar_single_use(a[i]);
      }
      if (b_norm) {
         if (!native_scalar_is_frsq_product(c[i], &v[i], &ri))
            b_norm = false;
         else if (i == 0)
            rsqB = ri;
         else if (!nir_scalar_equal(ri, rsqB))
            b_norm = false;
         b_single &= native_scalar_single_use(c[i]);
      }
   }
   if (!a_norm || !b_norm || nir_scalar_equal(rsqA, rsqB))
      return false;
   if (!native_rsq_matches_vec(rsqA, u, n) || !native_rsq_matches_vec(rsqB, v, n))
      return false;
   if (!a_single && !b_single)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *acc = NULL;
   for (unsigned i = 0; i < n; i++) {
      nir_def *lhs = a_single ? nir_channel(b, u[i].def, u[i].comp)
                              : nir_channel(b, a[i].def, a[i].comp);
      nir_def *rhs = b_single ? nir_channel(b, v[i].def, v[i].comp)
                              : nir_channel(b, c[i].def, c[i].comp);
      acc = acc ? nir_ffma(b, lhs, rhs, acc) : nir_fmul(b, lhs, rhs);
   }
   if (a_single)
      acc = nir_fmul(b, acc, nir_channel(b, rsqA.def, rsqA.comp));
   if (b_single)
      acc = nir_fmul(b, acc, nir_channel(b, rsqB.def, rsqB.comp));

   nir_def_rewrite_uses(&alu->def, acc);
   nir_instr_remove(&alu->instr);
   return true;
}

static bool
native_collect_dot_terms_with_instrs(nir_scalar s, bool is_root, bool sign_in,
                                     nir_scalar a[4], nir_scalar b[4], bool neg[4],
                                     nir_instr *term_instr[4], unsigned *count)
{
   s = nir_scalar_chase_movs(s);
   bool nstrip = false;
   s = native_strip_fneg_scalar(s, &nstrip);
   bool sign = sign_in ^ nstrip;
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (!native_alu_default_fp(alu))
      return false;
   if (alu->op == nir_op_fmul) {
      if (*count >= 4)
         return false;
      bool na = false, nb = false;
      a[*count] = native_strip_fneg_scalar(nir_scalar_chase_alu_src(s, 0), &na);
      b[*count] = native_strip_fneg_scalar(nir_scalar_chase_alu_src(s, 1), &nb);
      neg[*count] = sign ^ na ^ nb;
      if (term_instr)
         term_instr[*count] = nir_def_instr(s.def);
      (*count)++;
      return true;
   }
   if (!is_root && (s.def->num_components != 1 || !list_is_singular(&s.def->uses)))
      return false;
   if (alu->op == nir_op_ffma) {
      if (*count >= 4)
         return false;
      bool na = false, nb = false;
      a[*count] = native_strip_fneg_scalar(nir_scalar_chase_alu_src(s, 0), &na);
      b[*count] = native_strip_fneg_scalar(nir_scalar_chase_alu_src(s, 1), &nb);
      neg[*count] = sign ^ na ^ nb;
      if (term_instr)
         term_instr[*count] = nir_def_instr(s.def);
      (*count)++;
      return native_collect_dot_terms_with_instrs(nir_scalar_chase_alu_src(s, 2), false, sign,
                                                  a, b, neg, term_instr, count);
   }
   if (alu->op == nir_op_fadd) {
      return native_collect_dot_terms_with_instrs(nir_scalar_chase_alu_src(s, 0), false, sign,
                                                  a, b, neg, term_instr, count) &&
             native_collect_dot_terms_with_instrs(nir_scalar_chase_alu_src(s, 1), false, sign,
                                                  a, b, neg, term_instr, count);
   }
   if (alu->op == nir_op_fsub) {
      return native_collect_dot_terms_with_instrs(nir_scalar_chase_alu_src(s, 0), false, sign,
                                                  a, b, neg, term_instr, count) &&
             native_collect_dot_terms_with_instrs(nir_scalar_chase_alu_src(s, 1), false, !sign,
                                                  a, b, neg, term_instr, count);
   }
   return false;
}

static bool
native_use_in_dot_terms(const nir_src *use, nir_instr *const *allowed, unsigned allowed_count)
{
   if (nir_src_is_if(use))
      return false;
   nir_instr *parent = nir_src_parent_instr(use);
   bool found = false;
   for (unsigned i = 0; i < allowed_count; i++) {
      if (allowed[i] == parent) {
         found = true;
         break;
      }
   }
   if (!found || parent->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *palu = nir_instr_as_alu(parent);
   if (palu->op == nir_op_ffma && use == &palu->src[2].src)
      return false;
   return true;
}

static bool
native_def_uses_only_in_dot_terms(nir_def *def, nir_instr *const *allowed, unsigned allowed_count,
                                  unsigned depth)
{
   if (depth > 3 || def->num_components != 1)
      return false;
   nir_foreach_use_including_if(use, def) {
      if (native_use_in_dot_terms(use, allowed, allowed_count))
         continue;
      if (!nir_src_is_if(use)) {
         nir_instr *parent = nir_src_parent_instr(use);
         if (parent->type == nir_instr_type_alu) {
            nir_alu_instr *palu = nir_instr_as_alu(parent);
            if ((palu->op == nir_op_fneg || palu->op == nir_op_mov) &&
                palu->def.num_components == 1 && native_alu_default_fp(palu) &&
                native_def_uses_only_in_dot_terms(&palu->def, allowed, allowed_count, depth + 1))
               continue;
         }
      }
      return false;
   }
   return true;
}

static bool
native_norm_vec_same_comps(unsigned n, nir_def *const a[4], nir_def *const b[4])
{
   bool used[4] = {false};
   for (unsigned i = 0; i < n; i++) {
      bool found = false;
      for (unsigned j = 0; j < n; j++) {
         if (!used[j] && a[i] == b[j]) {
            used[j] = true;
            found = true;
            break;
         }
      }
      if (!found)
         return false;
   }
   return true;
}

static nir_instr *
native_deepest_instr(nir_instr *a, nir_instr *b)
{
   if (!a)
      return b;
   if (!b)
      return a;
   if (a->block == b->block)
      return a->index >= b->index ? a : b;
   return nir_block_dominates(a->block, b->block) ? b : a;
}

static bool
native_can_hoist_pure_alu_to_block(nir_block *from, nir_block *to)
{
   if (from == to)
      return true;
   nir_cf_node *parent = from->cf_node.parent;
   if (!parent || parent->type != nir_cf_node_if)
      return false;
   nir_if *nif = nir_cf_node_as_if(parent);
   if (from != nir_if_first_then_block(nif) && from != nir_if_first_else_block(nif))
      return false;
   nir_cf_node *prev = nir_cf_node_prev(parent);
   if (!prev || prev->type != nir_cf_node_block ||
       nir_cf_node_as_block(prev) != to)
      return false;
   unsigned count = 0;
   nir_foreach_instr(instr, from) {
      if (++count > 32)
         return false;
      if (instr->type == nir_instr_type_alu ||
          instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef)
         continue;
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_load_uniform ||
             op == nir_intrinsic_load_ubo ||
             op == nir_intrinsic_load_ubo_vec4 ||
             op == nir_intrinsic_load_push_constant)
            continue;
      }
      return false;
   }
   return true;
}

/* Whole-shader factoring of normalized vectors across signed dot products.
 * Handles multi-use normalized vectors whose uses all live inside < n matched
 * dot products between verified unit vectors (e.g. N, L, V in lighting shaders),
 * emitting ((dot(u, v) * rsqA) * rsqB) to prevent overflow and underflow. */
static bool
native_opt_factor_normalized_dots(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);

   struct norm_dot_rec {
      nir_alu_instr *alu;
      unsigned n;
      nir_scalar a[4], b[4];
      nir_scalar u[4], v[4];
      nir_scalar rsqA, rsqB;
      bool neg[4];
      bool replaced_dep;
      int vecA, vecB;
   } dots[32];
   unsigned ndots = 0;

   struct norm_vec_rec {
      nir_scalar rsq;
      unsigned n;
      nir_def *comps[4];
      unsigned dot_count;
      bool eligible;
   } vecs[32];
   unsigned nvecs = 0;

   nir_instr *allowed_terms[128];
   unsigned nallowed = 0;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu || ndots >= ARRAY_SIZE(dots))
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.bit_size != 32 || alu->def.num_components != 1 ||
             !native_alu_default_fp(alu) ||
             (alu->op != nir_op_ffma && alu->op != nir_op_fadd && alu->op != nir_op_fsub))
            continue;

         nir_scalar a[4], c[4];
         bool neg[4];
         nir_instr *t_instr[4];
         unsigned n = 0;
         if (!native_collect_dot_terms_with_instrs(nir_get_scalar(&alu->def, 0), true, false,
                                                   a, c, neg, t_instr, &n) ||
             n < 2)
            continue;

         nir_scalar u0, rsq_cand;
         if (native_scalar_is_frsq_product_default_fp(a[0], &u0, &rsq_cand)) {
            for (unsigned i = 1; i < n; i++) {
               nir_scalar ui, ri;
               if (native_scalar_is_frsq_product_default_fp(a[i], &ui, &ri) && nir_scalar_equal(ri, rsq_cand))
                  continue;
               if (native_scalar_is_frsq_product_default_fp(c[i], &ui, &ri) && nir_scalar_equal(ri, rsq_cand))
                  SWAP(a[i], c[i]);
            }
         } else if (native_scalar_is_frsq_product_default_fp(c[0], &u0, &rsq_cand)) {
            SWAP(a[0], c[0]);
            for (unsigned i = 1; i < n; i++) {
               nir_scalar ui, ri;
               if (native_scalar_is_frsq_product_default_fp(a[i], &ui, &ri) && nir_scalar_equal(ri, rsq_cand))
                  continue;
               if (native_scalar_is_frsq_product_default_fp(c[i], &ui, &ri) && nir_scalar_equal(ri, rsq_cand))
                  SWAP(a[i], c[i]);
            }
         } else {
            continue;
         }

         nir_scalar u[4] = {0}, v[4] = {0}, rsqA = {0}, rsqB = {0};
         bool a_norm = true, b_norm = true;
         for (unsigned i = 0; i < n; i++) {
            nir_scalar ri;
            if (a_norm) {
               if (!native_scalar_is_frsq_product_default_fp(a[i], &u[i], &ri))
                  a_norm = false;
               else if (i == 0)
                  rsqA = ri;
               else if (!nir_scalar_equal(ri, rsqA))
                  a_norm = false;
            }
            if (b_norm) {
               if (!native_scalar_is_frsq_product_default_fp(c[i], &v[i], &ri))
                  b_norm = false;
               else if (i == 0)
                  rsqB = ri;
               else if (!nir_scalar_equal(ri, rsqB))
                  b_norm = false;
            }
         }
         if (!a_norm || !b_norm || nir_scalar_equal(rsqA, rsqB))
            continue;
         if (!native_rsq_matches_vec_relaxed(rsqA, u, n) ||
             !native_rsq_matches_vec_relaxed(rsqB, v, n))
            continue;
         if (nallowed + n > ARRAY_SIZE(allowed_terms))
            continue;

         nir_def *a_defs[4], *b_defs[4];
         bool comps_scalar = true;
         for (unsigned i = 0; i < n; i++) {
            a_defs[i] = a[i].def;
            b_defs[i] = c[i].def;
            if (a_defs[i]->num_components != 1 || b_defs[i]->num_components != 1)
               comps_scalar = false;
         }
         if (!comps_scalar)
            continue;

         int vecA = -1, vecB = -1;
         for (unsigned vi = 0; vi < nvecs; vi++) {
            if (vecs[vi].n == n && nir_scalar_equal(vecs[vi].rsq, rsqA) &&
                native_norm_vec_same_comps(n, vecs[vi].comps, a_defs))
               vecA = (int)vi;
            if (vecs[vi].n == n && nir_scalar_equal(vecs[vi].rsq, rsqB) &&
                native_norm_vec_same_comps(n, vecs[vi].comps, b_defs))
               vecB = (int)vi;
         }
         if (vecA < 0) {
            if (nvecs >= ARRAY_SIZE(vecs))
               continue;
            vecA = (int)nvecs++;
            vecs[vecA] = (struct norm_vec_rec){.rsq = rsqA, .n = n};
            for (unsigned i = 0; i < n; i++)
               vecs[vecA].comps[i] = a_defs[i];
         }
         if (vecB < 0) {
            if (nvecs >= ARRAY_SIZE(vecs))
               continue;
            vecB = (int)nvecs++;
            vecs[vecB] = (struct norm_vec_rec){.rsq = rsqB, .n = n};
            for (unsigned i = 0; i < n; i++)
               vecs[vecB].comps[i] = b_defs[i];
         }
         vecs[vecA].dot_count++;
         vecs[vecB].dot_count++;

         for (unsigned i = 0; i < n; i++) {
            bool seen = false;
            for (unsigned j = 0; j < nallowed; j++) {
               if (allowed_terms[j] == t_instr[i]) {
                  seen = true;
                  break;
               }
            }
            if (!seen)
               allowed_terms[nallowed++] = t_instr[i];
         }

         struct norm_dot_rec *rec = &dots[ndots++];
         rec->alu = alu;
         rec->n = n;
         rec->rsqA = rsqA;
         rec->rsqB = rsqB;
         rec->replaced_dep = false;
         rec->vecA = vecA;
         rec->vecB = vecB;
         for (unsigned i = 0; i < n; i++) {
            rec->a[i] = a[i];
            rec->b[i] = c[i];
            rec->u[i] = u[i];
            rec->v[i] = v[i];
            rec->neg[i] = neg[i];
         }
      }
   }

   if (!ndots)
      return false;

   bool any_eligible = false;
   for (unsigned vi = 0; vi < nvecs; vi++) {
      if (!vecs[vi].dot_count || vecs[vi].dot_count >= vecs[vi].n)
         continue;
      bool all_in_dots = true;
      for (unsigned i = 0; i < vecs[vi].n; i++) {
         if (!native_def_uses_only_in_dot_terms(vecs[vi].comps[i], allowed_terms, nallowed, 0)) {
            all_in_dots = false;
            break;
         }
      }
      vecs[vi].eligible = all_in_dots;
      any_eligible |= all_in_dots;
   }
   if (!any_eligible)
      return false;

   nir_metadata_require(impl, nir_metadata_dominance);
   nir_index_instrs(impl);

   nir_builder b = nir_builder_create(impl);
   bool progress = false;
   for (unsigned d = 0; d < ndots; d++) {
      struct norm_dot_rec *rec = &dots[d];
      bool fa = vecs[rec->vecA].eligible;
      bool fb = vecs[rec->vecB].eligible;
      if (!fa && !fb)
         continue;

      bool all_neg = true;
      for (unsigned i = 0; i < rec->n; i++)
         all_neg &= rec->neg[i];

      unsigned first_pos = rec->n;
      for (unsigned i = 0; i < rec->n; i++) {
         if (!rec->neg[i]) {
            first_pos = i;
            break;
         }
      }

      nir_block *alu_block = rec->alu->instr.block;
      nir_instr *cur_anchor = NULL;
      bool hoisted = false;
      if (fa && fb && rec->n >= 3 && !rec->replaced_dep) {
         nir_instr *latest_raw = NULL;
         for (unsigned i = 0; i < rec->n; i++) {
            latest_raw = native_deepest_instr(latest_raw, nir_def_instr(rec->u[i].def));
            latest_raw = native_deepest_instr(latest_raw, nir_def_instr(rec->v[i].def));
         }
         if (latest_raw &&
             native_can_hoist_pure_alu_to_block(alu_block, latest_raw->block) &&
             (latest_raw->block != alu_block ||
              latest_raw->index + 8 < rec->alu->instr.index)) {
            b.cursor = latest_raw->type == nir_instr_type_phi ?
               nir_after_phis(latest_raw->block) : nir_after_instr(latest_raw);
            cur_anchor = latest_raw;
            hoisted = true;
         }
      }
      if (!hoisted)
         b.cursor = nir_before_instr(&rec->alu->instr);

      nir_def *acc = NULL;
      for (unsigned step = 0; step < rec->n; step++) {
         unsigned i = (first_pos < rec->n) ? ((first_pos + step) % rec->n) : step;
         nir_scalar ls = fa ? rec->u[i] : rec->a[i];
         nir_scalar rs = fb ? rec->v[i] : rec->b[i];
         nir_def *lhs = nir_channel(&b, ls.def, ls.comp);
         nir_def *rhs = nir_channel(&b, rs.def, rs.comp);
         if (!all_neg && rec->neg[i])
            lhs = nir_fneg(&b, lhs);
         acc = acc ? nir_ffma(&b, lhs, rhs, acc) : nir_fmul(&b, lhs, rhs);
      }

      bool at_alu = !hoisted;
      nir_scalar rsqs[2];
      unsigned nrsq = 0;
      if (fa)
         rsqs[nrsq++] = rec->rsqA;
      if (fb)
         rsqs[nrsq++] = rec->rsqB;
      if (nrsq == 2 && !at_alu) {
         nir_instr *ra = nir_def_instr(rsqs[0].def);
         nir_instr *rb = nir_def_instr(rsqs[1].def);
         if (native_deepest_instr(ra, rb) == ra && ra != rb)
            SWAP(rsqs[0], rsqs[1]);
      }
      for (unsigned r = 0; r < nrsq; r++) {
         if (!at_alu) {
            nir_instr *ri = nir_def_instr(rsqs[r].def);
            nir_instr *next_anchor = native_deepest_instr(cur_anchor, ri);
            if (native_can_hoist_pure_alu_to_block(alu_block, next_anchor->block)) {
               if (next_anchor != cur_anchor) {
                  b.cursor = ri->type == nir_instr_type_phi ?
                     nir_after_phis(ri->block) : nir_after_instr(ri);
                  cur_anchor = next_anchor;
               }
            } else {
               b.cursor = nir_before_instr(&rec->alu->instr);
               at_alu = true;
            }
         }
         acc = nir_fmul(&b, acc, nir_channel(&b, rsqs[r].def, rsqs[r].comp));
      }
      if (all_neg)
         acc = nir_fneg(&b, acc);

      nir_def *old_def = &rec->alu->def;
      nir_def_rewrite_uses(old_def, acc);
      nir_instr_remove(&rec->alu->instr);
      for (unsigned e = d + 1; e < ndots; e++) {
         if (dots[e].rsqA.def == old_def) {
            dots[e].rsqA = nir_get_scalar(acc, 0);
            dots[e].replaced_dep = true;
         }
         if (dots[e].rsqB.def == old_def) {
            dots[e].rsqB = nir_get_scalar(acc, 0);
            dots[e].replaced_dep = true;
         }
         for (unsigned k = 0; k < dots[e].n; k++) {
            if (dots[e].a[k].def == old_def) {
               dots[e].a[k] = nir_get_scalar(acc, 0);
               dots[e].replaced_dep = true;
            }
            if (dots[e].b[k].def == old_def) {
               dots[e].b[k] = nir_get_scalar(acc, 0);
               dots[e].replaced_dep = true;
            }
            if (dots[e].u[k].def == old_def) {
               dots[e].u[k] = nir_get_scalar(acc, 0);
               dots[e].replaced_dep = true;
            }
            if (dots[e].v[k].def == old_def) {
               dots[e].v[k] = nir_get_scalar(acc, 0);
               dots[e].replaced_dep = true;
            }
         }
      }
      progress = true;
   }

   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

static bool
native_prod_terms_equal(nir_scalar a0, nir_scalar b0, nir_scalar a1, nir_scalar b1)
{
   return (nir_scalar_equal(a0, a1) && nir_scalar_equal(b0, b1)) ||
          (nir_scalar_equal(a0, b1) && nir_scalar_equal(b0, a1));
}

static bool
native_def_dominates_instr(nir_def *d, nir_instr *target)
{
   nir_instr *di = nir_def_instr(d);
   if (di->block == target->block)
      return di->index < target->index;
   return nir_block_dominates(di->block, target->block);
}

/* Exact 2-term sub-sum sharing across 3D dot products within a basic block.
 * When >= 2 3D dots share two identical product terms with matching relative
 * sign (e.g. x*x + z*z or x*nx + z*nz), compute that 2-term sub-sum once
 * before the earliest dot and fold each dot into a single ffma. */
static bool
native_opt_dot_subsum_share(nir_shader *shader, bool default_fp)
{
   if (!default_fp)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_create(impl);
   bool any_progress = false;

   for (unsigned iter = 0; iter < 8; iter++) {
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_index_instrs(impl);

      bool iter_progress = false;
      nir_foreach_block(block, impl) {
         struct dot3_blk {
            nir_alu_instr *alu;
            nir_scalar a[3], b[3];
            bool neg[3];
         } dots[32];
         unsigned ndots = 0;

         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu || ndots >= ARRAY_SIZE(dots))
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.bit_size != 32 || alu->def.num_components != 1 ||
                !native_alu_default_fp(alu) ||
                (alu->op != nir_op_ffma && alu->op != nir_op_fadd && alu->op != nir_op_fsub))
               continue;
            nir_scalar sa[4], sb[4];
            bool sneg[4];
            unsigned n = 0;
            if (native_collect_dot_terms_relaxed(nir_get_scalar(&alu->def, 0), true, false,
                                                 sa, sb, sneg, &n) &&
                n == 3) {
               dots[ndots].alu = alu;
               for (unsigned k = 0; k < 3; k++) {
                  dots[ndots].a[k] = sa[k];
                  dots[ndots].b[k] = sb[k];
                  dots[ndots].neg[k] = sneg[k];
               }
               ndots++;
            }
         }
         if (ndots < 2)
            continue;

         unsigned best_count = 1;
         unsigned best_d = 0, best_t0 = 0, best_t1 = 1;
         bool best_rel_neg = false;
         unsigned best_match_idx[32];
         unsigned best_rem_term[32];
         bool best_flip[32];

         for (unsigned d = 0; d < ndots; d++) {
            for (unsigned t0 = 0; t0 < 3; t0++) {
               for (unsigned t1 = t0 + 1; t1 < 3; t1++) {
                  nir_scalar p0a = dots[d].a[t0], p0b = dots[d].b[t0];
                  nir_scalar p1a = dots[d].a[t1], p1b = dots[d].b[t1];
                  bool rel_neg = dots[d].neg[t0] ^ dots[d].neg[t1];

                  unsigned match_idx[32];
                  unsigned rem_term[32];
                  bool flip[32];
                  unsigned mcount = 0;
                  nir_instr *earliest = NULL;

                  for (unsigned e = 0; e < ndots; e++) {
                     bool matched = false;
                     for (unsigned k0 = 0; k0 < 3 && !matched; k0++) {
                        if (!native_prod_terms_equal(p0a, p0b, dots[e].a[k0], dots[e].b[k0]))
                           continue;
                        for (unsigned k1 = 0; k1 < 3; k1++) {
                           if (k1 == k0)
                              continue;
                           if (!native_prod_terms_equal(p1a, p1b, dots[e].a[k1], dots[e].b[k1]))
                              continue;
                           if ((dots[e].neg[k0] ^ dots[e].neg[k1]) != rel_neg)
                              continue;
                           match_idx[mcount] = e;
                           rem_term[mcount] = 3 - k0 - k1;
                           flip[mcount] = dots[e].neg[k0];
                           if (!earliest || dots[e].alu->instr.index < earliest->index)
                              earliest = &dots[e].alu->instr;
                           mcount++;
                           matched = true;
                           break;
                        }
                     }
                  }
                  if (mcount <= best_count || !earliest)
                     continue;
                  if (!native_def_dominates_instr(p0a.def, earliest) ||
                      !native_def_dominates_instr(p0b.def, earliest) ||
                      !native_def_dominates_instr(p1a.def, earliest) ||
                      !native_def_dominates_instr(p1b.def, earliest))
                     continue;

                  best_count = mcount;
                  best_d = d;
                  best_t0 = t0;
                  best_t1 = t1;
                  best_rel_neg = rel_neg;
                  memcpy(best_match_idx, match_idx, mcount * sizeof(unsigned));
                  memcpy(best_rem_term, rem_term, mcount * sizeof(unsigned));
                  memcpy(best_flip, flip, mcount * sizeof(bool));
               }
            }
         }

         if (best_count < 2)
            continue;

         nir_instr *earliest = &dots[best_match_idx[0]].alu->instr;
         for (unsigned m = 1; m < best_count; m++) {
            if (dots[best_match_idx[m]].alu->instr.index < earliest->index)
               earliest = &dots[best_match_idx[m]].alu->instr;
         }

         b.cursor = nir_before_instr(earliest);
         nir_def *a0 = nir_channel(&b, dots[best_d].a[best_t0].def, dots[best_d].a[best_t0].comp);
         nir_def *b0 = nir_channel(&b, dots[best_d].b[best_t0].def, dots[best_d].b[best_t0].comp);
         nir_def *a1 = nir_channel(&b, dots[best_d].a[best_t1].def, dots[best_d].a[best_t1].comp);
         nir_def *b1 = nir_channel(&b, dots[best_d].b[best_t1].def, dots[best_d].b[best_t1].comp);
         if (best_rel_neg)
            a1 = nir_fneg(&b, a1);
         nir_def *sub = nir_ffma(&b, a1, b1, nir_fmul(&b, a0, b0));

         for (unsigned m = 0; m < best_count; m++) {
            unsigned e = best_match_idx[m];
            unsigned rt = best_rem_term[m];
            nir_alu_instr *cur = dots[e].alu;
            b.cursor = nir_before_instr(&cur->instr);
            nir_def *ra = nir_channel(&b, dots[e].a[rt].def, dots[e].a[rt].comp);
            nir_def *rb = nir_channel(&b, dots[e].b[rt].def, dots[e].b[rt].comp);
            if (dots[e].neg[rt])
               ra = nir_fneg(&b, ra);
            nir_def *acc = best_flip[m] ? nir_fneg(&b, sub) : sub;
            nir_def *rep = nir_ffma(&b, ra, rb, acc);
            nir_def_rewrite_uses(&cur->def, rep);
            nir_instr_remove(&cur->instr);
         }
         iter_progress = true;
         any_progress = true;
         break;
      }
      if (!iter_progress)
         break;
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   return any_progress;
}

/* When a single-block fragment shader has an early conditional demote followed
 * by heavy pure-ALU shading (>= 16 ALU ops) with no textures, derivatives, or
 * side effects after the demote, guard the shading body in a non-flattened
 * if (!cond) so discarded quads jump straight over lighting to ISP feedback. */
static bool native_pin_def(const nir_def *pinned[64], unsigned *pin_count, const nir_def *def)
{
   for (unsigned i = 0; i < *pin_count; i++)
      if (pinned[i] == def)
         return true;
   if (*pin_count >= 64)
      return false;
   pinned[(*pin_count)++] = def;
   return true;
}

static bool native_def_is_pinned(const nir_def *const pinned[64], unsigned pin_count, const nir_def *def)
{
   for (unsigned i = 0; i < pin_count; i++)
      if (pinned[i] == def)
         return true;
   return false;
}

static bool native_tex_src_needs_deriv_pin(nir_tex_src_type type)
{
   switch (type) {
   case nir_tex_src_texture_deref:
   case nir_tex_src_sampler_deref:
   case nir_tex_src_texture_handle:
   case nir_tex_src_sampler_handle:
   case nir_tex_src_texture_offset:
   case nir_tex_src_sampler_offset:
   case nir_tex_src_plane:
      return false;
   default:
      return true;
   }
}

static bool native_tex_op_guard_safe(nir_texop op, bool *implicit_deriv)
{
   switch (op) {
   case nir_texop_tex:
      *implicit_deriv = true;
      return true;
   case nir_texop_txl:
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_txd:
   case nir_texop_txs:
      *implicit_deriv = false;
      return true;
   default:
      return false;
   }
}

/* Inside a divergent cndst skip block, masked-off lanes in a 2x2 quad do not
 * write texture-coordinate registers, corrupting hardware implicit-LOD ddx/ddy.
 * Single-level non-mipmapped 2D samplers can use explicit lod=0; mipmapped
 * 1D/2D/3D samplers compute explicit ddx/ddy before demote and use txd. */
static bool native_tex_can_lower_guarded_lod(const nir_tex_instr *tex,
                                             uint32_t single_level_filter,
                                             bool *use_zero_lod)
{
   if (tex->op != nir_texop_tex)
      return false;
   int cidx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (cidx < 0 || tex->src[cidx].src.ssa->bit_size != 32 ||
       nir_tex_instr_src_type(tex, cidx) != nir_type_float ||
       nir_tex_instr_src_index(tex, nir_tex_src_projector) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0)
      return false;

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
       !tex->is_array && !tex->is_shadow &&
       tex->sampler_index == tex->texture_index &&
       tex->sampler_index < PVR_NATIVE_SAMPLERS &&
       (single_level_filter & BITFIELD_BIT(tex->sampler_index)) &&
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset) < 0 &&
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) < 0 &&
       nir_tex_instr_src_index(tex, nir_tex_src_texture_offset) < 0 &&
       nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) < 0) {
      *use_zero_lod = true;
      return true;
   }

   if (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_3D)
      return false;

   unsigned grad_comps = tex->coord_components - (tex->is_array ? 1 : 0);
   if (grad_comps < 1 || grad_comps > 3 ||
       grad_comps > tex->src[cidx].src.ssa->num_components)
      return false;

   *use_zero_lod = false;
   return true;
}

static void native_lower_guarded_tex_lod(nir_tex_instr *tex,
                                         nir_intrinsic_instr *demote,
                                         bool use_zero_lod)
{
   if (use_zero_lod) {
      nir_builder tb = nir_builder_at(nir_before_instr(&tex->instr));
      tex->op = nir_texop_txl;
      nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(&tb, 0.0f));
      return;
   }

   nir_builder db = nir_builder_at(nir_before_instr(&demote->instr));
   int cidx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *coord = tex->src[cidx].src.ssa;
   unsigned grad_comps = tex->coord_components - (tex->is_array ? 1 : 0);
   nir_def *dx_ch[3], *dy_ch[3];
   for (unsigned c = 0; c < grad_comps; c++) {
      nir_def *ch = coord->num_components > 1 ? nir_channel(&db, coord, c) : coord;
      dx_ch[c] = nir_ddx(&db, ch);
      dy_ch[c] = nir_ddy(&db, ch);
   }
   nir_def *ddx = grad_comps > 1 ? nir_vec(&db, dx_ch, grad_comps) : dx_ch[0];
   nir_def *ddy = grad_comps > 1 ? nir_vec(&db, dy_ch, grad_comps) : dy_ch[0];
   tex->op = nir_texop_txd;
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, ddx);
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, ddy);
}

static int native_color_store_location(const nir_intrinsic_instr *intr, unsigned *val_src)
{
   if (intr->intrinsic == nir_intrinsic_store_deref) {
      nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
      if (!d || d->deref_type != nir_deref_type_var ||
          d->var->data.mode != nir_var_shader_out)
         return -1;
      int loc = d->var->data.location;
      if (loc != FRAG_RESULT_COLOR &&
          (loc < FRAG_RESULT_DATA0 || loc >= FRAG_RESULT_DATA0 + PVR_NATIVE_COLOR_ATTACHMENTS))
         return -1;
      *val_src = 1;
      return loc;
   }
   if (intr->intrinsic == nir_intrinsic_store_output) {
      struct nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      int loc = sem.location;
      if (loc != FRAG_RESULT_COLOR &&
          (loc < FRAG_RESULT_DATA0 || loc >= FRAG_RESULT_DATA0 + PVR_NATIVE_COLOR_ATTACHMENTS))
         return -1;
      *val_src = 0;
      return loc;
   }
   return -1;
}

static bool native_guard_early_discard(nir_shader *shader, uint32_t single_level_filter)
{
   if (shader->info.stage != MESA_SHADER_FRAGMENT ||
       shader->info.writes_memory ||
       shader->info.fs.early_fragment_tests)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_block *start_blk = nir_start_block(impl);
   nir_block *last_blk = nir_impl_last_block(impl);
   nir_intrinsic_instr *demote = NULL;

   nir_foreach_instr(instr, start_blk) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_demote_if) {
         if (demote)
            return false;
         demote = intr;
      } else if (intr->intrinsic == nir_intrinsic_demote ||
                 intr->intrinsic == nir_intrinsic_terminate ||
                 intr->intrinsic == nir_intrinsic_terminate_if) {
         return false;
      }
   }
   if (!demote)
      return false;

   /* Ensure no loops exist anywhere in the function body. */
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_loop)
         return false;
   }

   nir_index_instrs(impl);
   const unsigned demote_idx = demote->instr.index;

   /* Collect top-level color output stores in last_blk after demote (1..8 MRTs),
    * allowing interleaved ALU/loads between stores to different attachments. */
   nir_intrinsic_instr *stores[PVR_NATIVE_COLOR_ATTACHMENTS];
   unsigned val_srcs[PVR_NATIVE_COLOR_ATTACHMENTS];
   nir_instr *store_derefs[PVR_NATIVE_COLOR_ATTACHMENTS];
   unsigned store_count = 0;
   unsigned store_deref_count = 0;
   uint32_t loc_mask = 0;

   nir_foreach_instr(instr, last_blk) {
      if (instr->index <= demote_idx || instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      unsigned vs = 0;
      int loc = native_color_store_location(intr, &vs);
      if (loc < 0)
         continue;
      unsigned bit = loc == FRAG_RESULT_COLOR ? 31 : (unsigned)(loc - FRAG_RESULT_DATA0);
      if ((loc_mask & BITFIELD_BIT(bit)) || store_count >= ARRAY_SIZE(stores))
         return false;
      loc_mask |= BITFIELD_BIT(bit);
      stores[store_count] = intr;
      val_srcs[store_count] = vs;
      store_count++;
   }
   if (!store_count)
      return false;

   /* Collect any store deref_var defined after demote so it can be hoisted before demote. */
   for (unsigned i = 0; i < store_count; i++) {
      if (stores[i]->intrinsic != nir_intrinsic_store_deref)
         continue;
      nir_instr *di = nir_def_instr(stores[i]->src[0].ssa);
      if (di->index > demote_idx) {
         nir_deref_instr *d = nir_instr_as_deref(di);
         if (d->deref_type != nir_deref_type_var)
            return false;
         bool dup = false;
         for (unsigned k = 0; k < store_deref_count; k++)
            if (store_derefs[k] == di)
               dup = true;
         if (!dup) {
            if (store_deref_count >= ARRAY_SIZE(store_derefs))
               return false;
            store_derefs[store_deref_count++] = di;
         }
      }
   }

   /* Validate all instructions strictly after demote (excluding collected stores/derefs). */
   const nir_def *pinned[64];
   unsigned pin_count = 0;
   nir_tex_instr *post_implicit_tex[16];
   bool post_implicit_zero_lod[16];
   unsigned post_implicit_count = 0;
   unsigned post_cost = 0;
   nir_foreach_block(block, impl) {
      if (block->cf_node.parent != &impl->cf_node &&
          block->cf_node.parent->type == nir_cf_node_loop)
         return false;
      nir_foreach_instr(instr, block) {
         if (instr->index <= demote_idx)
            continue;
         bool is_tail = false;
         for (unsigned i = 0; i < store_count; i++) {
            if (&stores[i]->instr == instr) {
               is_tail = true;
               break;
            }
         }
         if (!is_tail) {
            for (unsigned k = 0; k < store_deref_count; k++) {
               if (store_derefs[k] == instr) {
                  is_tail = true;
                  break;
               }
            }
         }
         if (is_tail)
            continue;

         switch (instr->type) {
         case nir_instr_type_alu:
            post_cost += 1;
            break;
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            bool implicit_deriv = false;
            if (!native_tex_op_guard_safe(tex->op, &implicit_deriv))
               return false;
            if (implicit_deriv) {
               bool use_zero_lod = false;
               if (!native_tex_can_lower_guarded_lod(tex, single_level_filter, &use_zero_lod) ||
                   post_implicit_count >= ARRAY_SIZE(post_implicit_tex))
                  return false;
               /* Keep pre-demote coordinates in before_blk so ddx/ddy computed
                * before demote reflect all 4 active lanes of every 2x2 quad. */
               if (!use_zero_lod) {
                  for (unsigned s = 0; s < tex->num_srcs; s++) {
                     if (!native_tex_src_needs_deriv_pin(tex->src[s].src_type))
                        continue;
                     nir_def *sdef = tex->src[s].src.ssa;
                     if (nir_def_instr(sdef)->index >= demote_idx ||
                         !native_pin_def(pinned, &pin_count, sdef))
                        return false;
                  }
               }
               post_implicit_tex[post_implicit_count] = tex;
               post_implicit_zero_lod[post_implicit_count] = use_zero_lod;
               post_implicit_count++;
            }
            post_cost += 8;
            break;
         }
         case nir_instr_type_load_const:
         case nir_instr_type_undef:
         case nir_instr_type_deref:
         case nir_instr_type_phi:
            break;
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_deref: {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (!d || !d->var || d->var->data.mode == nir_var_shader_out)
                  return false;
               break;
            }
            case nir_intrinsic_load_input:
            case nir_intrinsic_load_interpolated_input:
            case nir_intrinsic_load_barycentric_pixel:
            case nir_intrinsic_load_barycentric_centroid:
            case nir_intrinsic_load_barycentric_sample:
            case nir_intrinsic_load_uniform:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_preamble:
            case nir_intrinsic_load_constant:
            case nir_intrinsic_load_front_face:
            case nir_intrinsic_load_frag_coord:
               break;
            default:
               return false;
            }
            break;
         }
         default:
            return false;
         }

         /* No interior def may feed a tail store's non-value operand (e.g. offset). */
         nir_def *def = nir_instr_def(instr);
         if (def) {
            nir_foreach_use(use, def) {
               nir_instr *parent = nir_src_parent_instr(use);
               for (unsigned i = 0; i < store_count; i++) {
                  if (parent == &stores[i]->instr &&
                      use != &stores[i]->src[val_srcs[i]])
                     return false;
               }
            }
         }
      }
   }

   bool any_post_store = false;
   for (unsigned i = 0; i < store_count; i++) {
      nir_def *sval = stores[i]->src[val_srcs[i]].ssa;
      if (nir_def_instr(sval)->index > demote_idx)
         any_post_store = true;
   }
   if (!any_post_store || post_cost < 12)
      return false;

   /* Hoist tail output deref_vars before demote, pack all color stores at the
    * end of last_blk in program order, and move them inside then_blk so any
    * lowered blend (load_output + blend + store_output) is also skipped on
    * discarded 4x4 instances without cross-branch PHI temporaries. */
   for (unsigned k = 0; k < store_deref_count; k++)
      nir_instr_move(nir_before_instr(&demote->instr), store_derefs[k]);
   for (unsigned i = 0; i < store_count; i++)
      nir_instr_move(nir_after_block(last_blk), &stores[i]->instr);

   nir_builder b = nir_builder_at(nir_after_instr(&demote->instr));
   nir_def *keep = nir_inot(&b, demote->src[0].ssa);
   nir_if *nif = nir_push_if(&b, keep);
   nif->control = nir_selection_control_dont_flatten;
   nir_push_else(&b, NULL);
   nir_pop_if(&b, nif);

   last_blk = nir_impl_last_block(impl);
   nir_cf_list extracted;
   nir_cf_extract(&extracted, nir_after_cf_node(&nif->cf_node),
                  nir_after_block(last_blk));
   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_cf_reinsert(&extracted, nir_before_block(then_blk));
   then_blk = nir_if_first_then_block(nif);

   for (unsigned i = 0; i < post_implicit_count; i++)
      native_lower_guarded_tex_lod(post_implicit_tex[i], demote, post_implicit_zero_lod[i]);

   /* Sink pure pre-demote loads, ALU, and safe texture fetches whose every use
    * is strictly inside the then-branch so discarded 4x4 instances skip them. */
   nir_metadata_require(impl, nir_metadata_dominance);
   for (nir_instr *instr = nir_instr_prev(&demote->instr); instr;) {
      nir_instr *prev = nir_instr_prev(instr);
      nir_def *def = nir_instr_def(instr);
      bool sinkable = false;
      bool sink_implicit_tex = false;
      bool sink_zero_lod = false;
      if (def && !native_def_is_pinned(pinned, pin_count, def)) {
         if (instr->type == nir_instr_type_deref ||
             instr->type == nir_instr_type_load_const ||
             instr->type == nir_instr_type_alu) {
            sinkable = true;
         } else if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (native_tex_op_guard_safe(tex->op, &sink_implicit_tex)) {
               if (!sink_implicit_tex) {
                  sinkable = true;
               } else if (native_tex_can_lower_guarded_lod(tex, single_level_filter, &sink_zero_lod)) {
                  sinkable = sink_zero_lod || pin_count + tex->num_srcs <= 64;
               }
            }
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_deref: {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               sinkable = d && d->var &&
                          (d->var->data.mode == nir_var_shader_in ||
                           d->var->data.mode == nir_var_uniform);
               break;
            }
            case nir_intrinsic_load_input:
            case nir_intrinsic_load_interpolated_input:
            case nir_intrinsic_load_barycentric_pixel:
            case nir_intrinsic_load_barycentric_centroid:
            case nir_intrinsic_load_barycentric_sample:
            case nir_intrinsic_load_uniform:
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_preamble:
            case nir_intrinsic_load_constant:
            case nir_intrinsic_load_front_face:
            case nir_intrinsic_load_frag_coord:
               sinkable = true;
               break;
            default:
               break;
            }
         }
      }
      if (sinkable && !list_is_empty(&def->uses)) {
         bool all_in_then = true;
         nir_foreach_use(use, def) {
            if (!nir_block_dominates(then_blk, nir_src_parent_instr(use)->block)) {
               all_in_then = false;
               break;
            }
         }
         if (all_in_then) {
            nir_foreach_if_use(use, def) {
               nir_if *uif = nir_src_parent_if(use);
               if (uif == nif ||
                   !nir_block_dominates(then_blk,
                                        nir_cf_node_as_block(nir_cf_node_prev(&uif->cf_node)))) {
                  all_in_then = false;
                  break;
               }
            }
         }
         if (all_in_then) {
            nir_instr_move(nir_before_block(then_blk), instr);
            if (sink_implicit_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (!sink_zero_lod) {
                  for (unsigned s = 0; s < tex->num_srcs; s++) {
                     if (native_tex_src_needs_deriv_pin(tex->src[s].src_type))
                        native_pin_def(pinned, &pin_count, tex->src[s].src.ssa);
                  }
               }
               native_lower_guarded_tex_lod(tex, demote, sink_zero_lod);
            }
         }
      }
      instr = prev;
   }

   nir_progress(true, impl, nir_metadata_none);
   return true;
}

/* Check the shader before lowering the blend so that the packed backend
 * only substitutes a single clamped RGBA input (smooth varying or bounded
 * 2D UNORM texture sample) written directly to color. */
static bool native_direct_color_blend(nir_shader *fragment, const nir_lower_blend_rt *rt,
                                      bool normalized_samples)
{
   if (rt->colormask != 0xf ||
       (rt->format != PIPE_FORMAT_R8G8B8A8_UNORM && rt->format != PIPE_FORMAT_B8G8R8A8_UNORM) ||
       rt->rgb.func != PIPE_BLEND_ADD ||
       rt->rgb.src_factor != PIPE_BLENDFACTOR_SRC_ALPHA ||
       rt->rgb.dst_factor != PIPE_BLENDFACTOR_INV_SRC_ALPHA ||
       rt->alpha.func != PIPE_BLEND_ADD || rt->alpha.src_factor != PIPE_BLENDFACTOR_ZERO ||
       rt->alpha.dst_factor != PIPE_BLENDFACTOR_ONE)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(fragment);
   if (!exec_list_is_singular(&impl->body))
      return false;
   nir_intrinsic_instr *output = NULL;
   nir_tex_instr *sample = NULL;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_deref || instr->type == nir_instr_type_alu ||
             instr->type == nir_instr_type_load_const)
            continue;
         if (instr->type == nir_instr_type_tex) {
            if (!normalized_samples || sample)
               return false;
            sample = nir_instr_as_tex(instr);
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            return false;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_deref)
            continue;
         if (output || intr->intrinsic != nir_intrinsic_store_deref ||
             nir_intrinsic_write_mask(intr) != 0xf)
            return false;
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (deref->deref_type != nir_deref_type_var ||
             !nir_deref_mode_is(deref, nir_var_shader_out) ||
             deref->var->data.location != FRAG_RESULT_DATA0)
            return false;
         output = intr;
      }
   }
   if (!output || nir_src_num_components(output->src[1]) != 4 ||
       nir_src_bit_size(output->src[1]) != 32)
      return false;

   nir_def *value = output->src[1].ssa;
   nir_scalar first = nir_scalar_resolved(value, 0);
   if (first.comp != 0 || first.def->num_components != 4)
      return false;
   for (unsigned i = 1; i < 4; ++i) {
      nir_scalar component = nir_scalar_resolved(value, i);
      if (component.def != first.def || component.comp != i)
         return false;
   }

   if (sample) {
      if (first.def != &sample->def || sample->op != nir_texop_tex ||
          sample->sampler_dim != GLSL_SAMPLER_DIM_2D || sample->is_array ||
          sample->is_shadow || sample->is_sparse || sample->coord_components != 2 ||
          sample->dest_type != nir_type_float32 || sample->def.bit_size != 32)
         return false;
      nir_def *coord = NULL;
      for (unsigned i = 0; i < sample->num_srcs; ++i) {
         switch (sample->src[i].src_type) {
         case nir_tex_src_coord:
            coord = sample->src[i].src.ssa;
            break;
         case nir_tex_src_texture_deref:
         case nir_tex_src_sampler_deref:
            break;
         default:
            return false;
         }
      }
      if (!coord || coord->num_components != 2 || coord->bit_size != 32)
         return false;
      nir_scalar c0 = nir_scalar_resolved(coord, 0);
      nir_scalar c1 = nir_scalar_resolved(coord, 1);
      if (c0.def != c1.def || c0.comp != 0 || c1.comp != 1 ||
          nir_def_instr(c0.def)->type != nir_instr_type_intrinsic)
         return false;
      nir_intrinsic_instr *load = nir_instr_as_intrinsic(nir_def_instr(c0.def));
      if (load->intrinsic != nir_intrinsic_load_deref)
         return false;
      nir_deref_instr *deref = nir_src_as_deref(load->src[0]);
      return deref->deref_type == nir_deref_type_var &&
             nir_deref_mode_is(deref, nir_var_shader_in) &&
             deref->var->data.location >= VARYING_SLOT_VAR0 &&
             (deref->var->data.interpolation == INTERP_MODE_NONE ||
              deref->var->data.interpolation == INTERP_MODE_SMOOTH);
   }

   if (nir_def_instr(first.def)->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *load = nir_instr_as_intrinsic(nir_def_instr(first.def));
   if (load->intrinsic != nir_intrinsic_load_deref)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(load->src[0]);
   if (deref->deref_type != nir_deref_type_var ||
       !nir_deref_mode_is(deref, nir_var_shader_in) ||
       deref->var->data.location < VARYING_SLOT_VAR0 ||
       (deref->var->data.interpolation != INTERP_MODE_NONE &&
        deref->var->data.interpolation != INTERP_MODE_SMOOTH))
      return false;
   return true;
}

static bool native_inline_vertex_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct pvr_native_vertex_constants *constants = data;
   if (intr->intrinsic != nir_intrinsic_load_deref || intr->def.bit_size != 32 ||
       intr->def.num_components > 4)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (deref->deref_type != nir_deref_type_var || !nir_deref_mode_is(deref, nir_var_shader_in))
      return false;
   const nir_variable *var = deref->var;
   unsigned index = var->data.location - VERT_ATTRIB_GENERIC0;
   if (index >= PVR_NATIVE_VERTEX_STREAMS || !(constants->mask & BITFIELD_BIT(index)) ||
       var->data.location_frac || !glsl_type_is_vector_or_scalar(var->type) ||
       glsl_get_base_type(var->type) != GLSL_TYPE_FLOAT)
      return false;
   if (constants->components[index] != 0xf)
      return false;
   const unsigned count = intr->def.num_components;
   nir_const_value words[4];
   for (unsigned i = 0; i < count; i++)
      words[i].u32 = constants->value[index][i];
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_build_imm(b, count, 32, words));
   return true;
}

/* Changing a single component early can regroup surrounding floating-point
 * operations. Substitute the physical fetch after NIR has chosen its FMAs. */
static bool native_replace_fixed_fetch(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct pvr_native_vertex_constants *constants = data;
   if (intr->intrinsic != nir_intrinsic_load_input || intr->def.bit_size != 32 ||
       !nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0]) != 0)
      return false;
   unsigned index = nir_intrinsic_io_semantics(intr).location - VERT_ATTRIB_GENERIC0;
   unsigned count = intr->def.num_components, first = nir_intrinsic_component(intr);
   if (index >= PVR_NATIVE_VERTEX_STREAMS || first + count > 4 ||
       !(constants->mask & BITFIELD_BIT(index)) || constants->components[index] == 0xf)
      return false;
   unsigned fixed = (constants->components[index] >> first) & BITFIELD_MASK(count);
   if (!fixed)
      return false;
   if (fixed == BITFIELD_MASK(count)) {
      nir_const_value words[4];
      for (unsigned i = 0; i < count; i++)
         words[i].u32 = constants->value[index][first + i];
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_build_imm(b, count, 32, words));
   } else {
      /* Keep the original load for the components that depend on the vertex.
       * Its new channel reads precede the replacement vector. */
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *channels[4];
      for (unsigned i = 0; i < count; i++)
         channels[i] = fixed & BITFIELD_BIT(i) ? nir_imm_int(b, constants->value[index][first + i])
                                               : nir_channel(b, &intr->def, i);
      nir_def_rewrite_uses_after(&intr->def, nir_vec(b, channels, count));
   }
   return true;
}

nir_shader *pvr_native_inline_vertex_inputs(const nir_shader *vertex,
                                           const struct pvr_native_vertex_constants *constants)
{
   nir_shader *clone = nir_shader_clone(NULL, vertex);
   if (clone)
      nir_shader_intrinsics_pass(clone, native_inline_vertex_input,
                                 nir_metadata_control_flow, (void *)constants);
   return clone;
}

static bool lower_unwritten_legacy_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_in || var->data.location >= VARYING_SLOT_VAR0)
      return false;
   unsigned count = glsl_count_attribute_slots(var->type, false);
   uint64_t slots = BITFIELD64_RANGE(var->data.location, count);
   if (slots & ~*(const uint64_t *)data)
      return false;

   /* A built-in varying that the vertex shader does not write is undefined. */
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_zero(b, intr->num_components, intr->def.bit_size));
   return true;
}

static bool native_def_only_feeds_smp_coords(const nir_def *def, unsigned depth)
{
   if (depth > 3 || nir_def_used_by_if(def) || list_is_empty(&def->uses))
      return false;
   nir_foreach_use(use, def) {
      nir_instr *parent = nir_src_parent_instr(use);
      if (parent->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
         if (intr->intrinsic != nir_intrinsic_smp_pco || use != &intr->src[2])
            return false;
      } else if (parent->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(parent);
         if (!nir_op_is_vec_or_mov(alu->op) ||
             !native_def_only_feeds_smp_coords(&alu->def, depth + 1))
            return false;
      } else {
         return false;
      }
   }
   return true;
}

static bool native_slot_only_feeds_smp(const nir_shader *fs, unsigned slot)
{
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)fs);
   bool found = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_interpolated_input &&
             intr->intrinsic != nir_intrinsic_load_input)
            continue;
         if (nir_intrinsic_io_semantics(intr).location != slot)
            continue;
         if (intr->def.num_components != 2 ||
             !native_def_only_feeds_smp_coords(&intr->def, 0))
            return false;
         found = true;
      }
   }
   return found;
}

static bool setup_io(nir_shader *vs, nir_shader *raster, nir_shader *fs,
                     pco_data *vertex, pco_data *output, pco_data *fragment)
{
   const uint64_t interpolated = VARYING_BITS_COLOR | VARYING_BIT_FOGC | VARYING_BITS_TEX_ANY |
                                 BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING) |
                                 VARYING_BIT_PRIMITIVE_ID | (raster != vs ? VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT : 0);
   BITSET_DECLARE(fragment_system_values, SYSTEM_VALUE_MAX);
   memcpy(fragment_system_values, fs->info.system_values_read, sizeof(fragment_system_values));
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_FRONT_FACE);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_SAMPLE_ID);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_SAMPLE_POS);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_SAMPLE_MASK_IN);
   const uint64_t clip_outputs = VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1;
   const unsigned clip_cull = raster->info.clip_distance_array_size + raster->info.cull_distance_array_size;
   if (clip_cull > 8)
      return false;
   BITSET_DECLARE(vertex_system_values, SYSTEM_VALUE_MAX);
   memcpy(vertex_system_values, vs->info.system_values_read, sizeof(vertex_system_values));
   BITSET_CLEAR(vertex_system_values, SYSTEM_VALUE_VERTEX_ID);
   BITSET_CLEAR(vertex_system_values, SYSTEM_VALUE_INSTANCE_ID);
   /* Color-masked draws still run the fragment shader for depth and discard. */
   if (!BITSET_IS_EMPTY(vertex_system_values) || !BITSET_IS_EMPTY(fragment_system_values) ||
       (fs->info.outputs_written & ~BITFIELD64_RANGE(FRAG_RESULT_DATA0, PVR_NATIVE_COLOR_ATTACHMENTS)) ||
       raster->info.outputs_written & ~(VARYING_BIT_POS | VARYING_BIT_PSIZ | clip_outputs | interpolated) ||
       fs->info.inputs_read & ~(VARYING_BIT_POS | VARYING_BIT_PNTC | interpolated))
      return false;

   nir_foreach_shader_in_variable(var, vs) {
      unsigned location = var->data.location;
      if (location >= VERT_ATTRIB_MAX || vertex->vs.attrib_formats[location] == PIPE_FORMAT_NONE)
         return false;
   }
   /* DDMAD writes every bound element in Gallium slot order. Reserve
    * its full format width even when NIR drops unused input components.
    */
   for (unsigned location = 0; location < VERT_ATTRIB_MAX; location++) {
      enum pipe_format format = vertex->vs.attrib_formats[location];
      if (format != PIPE_FORMAT_NONE)
         reserve(&vertex->vs.attribs[location], &vertex->common.vtxins,
                 util_format_get_blocksize(format) / sizeof(uint32_t));
   }
   if (BITSET_TEST(vs->info.system_values_read, SYSTEM_VALUE_VERTEX_ID))
      reserve(&vertex->common.sys_vals[SYSTEM_VALUE_VERTEX_ID], &vertex->common.vtxins, 1);
   if (BITSET_TEST(vs->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID))
      reserve(&vertex->common.sys_vals[SYSTEM_VALUE_INSTANCE_ID], &vertex->common.vtxins, 1);
   if (slot_size(raster, nir_var_shader_out, VARYING_SLOT_POS) != 4)
      return false;
   reserve(&output->vs.varyings[VARYING_SLOT_POS], &output->vs.vtxouts, 4);

   unsigned position_coeffs = (unsigned)fragment->fs.uses.z + fragment->fs.uses.w;
   reserve(&fragment->fs.varyings[VARYING_SLOT_POS], &fragment->common.coeffs,
           position_coeffs * ROGUE_USC_COEFFICIENT_SET_SIZE);
   unsigned point_coords = slot_size(fs, nir_var_shader_in, VARYING_SLOT_PNTC);
   if (point_coords) {
      if (point_coords != 2)
         return false;
      reserve(&fragment->fs.varyings[VARYING_SLOT_PNTC], &fragment->common.coeffs,
              2 * ROGUE_USC_COEFFICIENT_SET_SIZE);
      fragment->fs.uses.pntc = true;
   }
   /* The linked consumer determines the mode, including convergent
    * inputs that NIR promotes to flat after linking GLSL varyings.
    */
   const uint64_t slots = (raster->info.outputs_written | fs->info.inputs_read) & interpolated;
   u_foreach_bit64(slot, slots) {
      nir_variable *out = nir_find_variable_with_location(raster, nir_var_shader_out, slot);
      nir_variable *in = nir_find_variable_with_location(fs, nir_var_shader_in, slot);
      if (in && (!out || slot_size(raster, nir_var_shader_out, slot) < slot_size(fs, nir_var_shader_in, slot)))
         return false;
      if (out) {
         enum glsl_interp_mode mode = in ? in->data.interpolation : out->data.interpolation;
         out->data.interpolation = mode == INTERP_MODE_NONE ? INTERP_MODE_SMOOTH : mode;
      }
   }
   for (enum glsl_interp_mode mode = INTERP_MODE_SMOOTH; mode <= INTERP_MODE_NOPERSPECTIVE; ++mode) {
      for (unsigned tex_only = 0; tex_only < (mode == INTERP_MODE_SMOOTH ? 2u : 1u); ++tex_only) {
         u_foreach_bit64(slot, slots) {
            nir_variable *out = nir_find_variable_with_location(raster, nir_var_shader_out, slot);
            if (!out || out->data.interpolation != mode)
               continue;
            if (mode == INTERP_MODE_SMOOTH &&
                (native_slot_only_feeds_smp(fs, slot) ? 1u : 0u) != tex_only)
               continue;
            unsigned components = slot_size(raster, nir_var_shader_out, slot);
            reserve(&output->vs.varyings[slot], &output->vs.vtxouts, components);
            reserve(&fragment->fs.varyings[slot], &fragment->common.coeffs,
                    components * ROGUE_USC_COEFFICIENT_SET_SIZE);
            if (mode == INTERP_MODE_SMOOTH)
               output->vs.f32_smooth += components;
            else if (mode == INTERP_MODE_FLAT)
               output->vs.f32_flat += components;
            else
               output->vs.f32_npc += components;
         }
      }
   }
   unsigned point_size = slot_size(raster, nir_var_shader_out, VARYING_SLOT_PSIZ);
   if (point_size > 1)
      return false;
   reserve(&output->vs.varyings[VARYING_SLOT_PSIZ], &output->vs.vtxouts, point_size);
   for (unsigned i = 0; i < 2; i++) {
      const unsigned slot = VARYING_SLOT_CLIP_DIST0 + i;
      const unsigned components = CLAMP((int)clip_cull - (int)i * 4, 0, 4);
      if (components)
         reserve(&output->vs.varyings[slot], &output->vs.vtxouts, components);
   }
   return true;
}

static void native_finish_graphics_stage(pco_shader *compiled, void *owner)
{
   /* Descriptor arrays are allocated under the lowered NIR. Keep only
    * the metadata that the binary references after the compile scratch
    * context and all of its cloned shaders are released. */
   pco_data *data = pco_shader_data(compiled);
   for (unsigned i = 0; i < ARRAY_SIZE(data->common.desc_sets); i++) {
      if (data->common.desc_sets[i].bindings)
         ralloc_steal(compiled, data->common.desc_sets[i].bindings);
   }
   pco_discard_encoded_ir(compiled);
   ralloc_steal(owner, compiled);
}

static pco_shader *encode_internal_fragment(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   native_lower_64bit_ubo(nir);
   pco_preprocess_nir(ctx, nir);
   pco_lower_nir(ctx, nir, data);
   pco_postprocess_nir(ctx, nir, data);
   pco_shader *shader = pco_compile_shader(ctx, nir, data, NULL);
   if (shader)
      ralloc_steal(shader, nir);
   else
      ralloc_free(nir);
   return shader;
}

static nir_def *native_volume_coords(nir_builder *b, nir_def *coords, unsigned base)
{
   nir_def *state = nir_load_preamble(b, 3, 32, .base = base);
   return nir_vec3(b, nir_fmul(b, nir_channel(b, coords, 0), nir_channel(b, state, 0)),
                    nir_fmul(b, nir_channel(b, coords, 1), nir_channel(b, state, 1)),
                    nir_channel(b, state, 2));
}

/* Match the 8-bit fractional coordinate and final half-up rounding of the
 * mapped RGBA8 reducer. In a mip chain each source extent is either twice
 * the destination, twice plus one, or a clamped single texel. */
static nir_def *native_fixed_mip_sample(nir_builder *b, pco_smp_params sample)
{
   nir_def *source = nir_load_preamble(b, 2, 32, .base = PVR_NATIVE_TEXTURE_STATE_DWORDS);
   nir_def *dest = nir_load_preamble(b, 2, 32, .base = PVR_NATIVE_TEXTURE_STATE_DWORDS + 2);
   nir_def *pixel = nir_f2u32(b, sample.coords);
   nir_def *odd = nir_imul(b, nir_iand_imm(b, source, 1),
                          nir_iadd_imm(b, nir_ishl_imm(b, pixel, 1), 1));
   nir_def *delta = nir_udiv(b, nir_iadd(b, nir_ishl_imm(b, odd, 7),
                                        nir_ushr_imm(b, dest, 1)), dest);
   nir_def *fixed = nir_iadd(b, nir_iadd_imm(b, nir_ishl_imm(b, pixel, 9), 128), delta);
   fixed = nir_bcsel(b, nir_ieq_imm(b, source, 1), nir_imm_ivec2(b, 0, 0), fixed);
   nir_def *corner = nir_ushr_imm(b, fixed, 8);
   nir_def *fraction = nir_iand_imm(b, fixed, 255);
   nir_def *weight[2] = { nir_isub(b, nir_imm_ivec2(b, 256, 256), fraction), fraction };
   nir_def *sum = nir_imm_ivec4(b, 32768, 32768, 32768, 32768);
   for (unsigned y = 0; y < 2; y++) {
      for (unsigned x = 0; x < 2; x++) {
         nir_def *xy = nir_iadd(b, corner, nir_imm_ivec2(b, x, y));
         sample.coords = nir_fadd_imm(b, nir_u2f32(b, xy), 0.5f);
         nir_def *rgba = &pco_emit_nir_smp(b, &sample)->def;
         nir_def *bytes = nir_f2u32(b, nir_fadd_imm(b, nir_fmul_imm(b, rgba, 255.0f), 0.5f));
         nir_def *w = nir_imul(b, nir_channel(b, weight[x], 0), nir_channel(b, weight[y], 1));
         sum = nir_iadd(b, sum, nir_imul(b, bytes, w));
      }
   }
   return nir_fmul_imm(b, nir_u2f32(b, nir_ushr_imm(b, sum, 16)), 1.0f / 255.0f);
}

static pco_shader *native_compile_color_read(pco_ctx *ctx, enum pipe_format format,
                                             unsigned coord_words, bool volume, unsigned samples,
                                             bool per_sample, bool fixed_mip, bool f16_unorm8)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, pco_nir_options(),
                                                  "PowerVR color attachment load");
   nir_variable *pos = nir_get_variable_with_location(b.shader, nir_var_shader_in,
                                                      VARYING_SLOT_POS, glsl_vec4_type());
   pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
   nir_alu_type type = util_format_is_pure_uint(format) ? nir_type_uint32 :
                       util_format_is_pure_sint(format) ? nir_type_int32 : nir_type_float32;
   nir_create_variable_with_location(b.shader, nir_var_shader_out, FRAG_RESULT_DATA0,
                                     glsl_vector_type(nir_get_glsl_base_type_for_nir_type(type), 4));
   nir_def *coords = nir_channels(&b, nir_load_var(&b, pos), 3);
   if (volume) {
      coords = native_volume_coords(&b, coords, PVR_NATIVE_TEXTURE_STATE_DWORDS);
   } else if (coord_words == 1) {
      nir_def *origin = nir_load_preamble(&b, 1, 32, .base = PVR_NATIVE_TEXTURE_STATE_DWORDS);
      coords = nir_vec2(&b, nir_channel(&b, coords, 0), nir_fsub(&b, origin, nir_channel(&b, coords, 1)));
   } else if (coord_words && !fixed_mip) {
      coords = nir_fmul(&b, nir_load_preamble(&b, 2, 32, .base = PVR_NATIVE_TEXTURE_STATE_DWORDS), coords);
   }
   if (coord_words == 4 && !fixed_mip)
      coords = nir_fadd(&b, nir_load_preamble(&b, 2, 32, .base = PVR_NATIVE_TEXTURE_STATE_DWORDS + 2), coords);
   pco_smp_params params = {
      .tex_state = nir_load_preamble(&b, 4, 32, .base = 0),
      .smp_state = nir_load_preamble(&b, 4, 32, .base = 4),
      .dest_type = type,
      .nncoords = !volume,
      .coords = coords,
      .sampler_dim = volume ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D,
   };
   nir_def *color;
   if (fixed_mip) {
      color = native_fixed_mip_sample(&b, params);
   } else if (samples > 1) {
      params.int_mode = true;
      params.nncoords = false;
      params.coords = nir_f2i32(&b, coords);
      params.ms_index = per_sample ? nir_load_sample_id(&b) : nir_imm_int(&b, 0);
      color = &pco_emit_nir_smp(&b, &params)->def;
      if (!per_sample && type == nir_type_float32) {
         for (unsigned i = 1; i < samples; i++) {
            params.ms_index = nir_imm_int(&b, i);
            color = nir_fadd(&b, color, &pco_emit_nir_smp(&b, &params)->def);
         }
         color = nir_fmul_imm(&b, color, 1.0f / samples);
      }
   } else {
      color = &pco_emit_nir_smp(&b, &params)->def;
   }
   nir_store_output(&b, color, nir_imm_int(&b, 0),
                    .src_type = type, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0, .io_semantics.num_slots = 1);
   nir_jump(&b, nir_jump_return);

   pco_data data = {0};
   data.common.shareds = PVR_NATIVE_TEXTURE_STATE_DWORDS + coord_words;
   data.fs.rasterization_samples = per_sample ? samples : 1;
   data.fs.static_state.sample_mask_known = true;
   data.fs.static_state.sample_mask = UINT16_MAX;
   data.fs.output_formats[FRAG_RESULT_DATA0] = format;
   data.fs.f16_unorm8_outputs = f16_unorm8;
   data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){.count = pvr_native_color_dwords(format, f16_unorm8)};
   return encode_internal_fragment(ctx, b.shader, &data);
}

pco_shader *pvr_native_compile_clear_background(pco_ctx *ctx, unsigned dwords)
{
   assert(dwords >= 2 && dwords <= 4);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, pco_nir_options(),
                                                  "PowerVR constant clear background");
   pco_data data = {0};
   data.common.shareds = dwords;
   data.fs.rasterization_samples = 1;
   data.fs.static_state.sample_mask_known = true;
   data.fs.static_state.sample_mask = UINT16_MAX;
   if (dwords == 3) {
      nir_create_variable_with_location(b.shader, nir_var_shader_out, FRAG_RESULT_DATA0,
                                        glsl_vector_type(GLSL_TYPE_UINT, 2));
      nir_create_variable_with_location(b.shader, nir_var_shader_out, FRAG_RESULT_DATA1,
                                        glsl_uint_type());
      nir_def *val0 = nir_load_preamble(&b, 2, 32, .base = 0);
      nir_def *val1 = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_store_output(&b, val0, nir_imm_int(&b, 0),
                       .src_type = nir_type_uint32, .write_mask = 0x3,
                       .io_semantics.location = FRAG_RESULT_DATA0, .io_semantics.num_slots = 1);
      nir_store_output(&b, val1, nir_imm_int(&b, 0),
                       .src_type = nir_type_uint32, .write_mask = 0x1,
                       .io_semantics.location = FRAG_RESULT_DATA1, .io_semantics.num_slots = 1);
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R32G32_UINT;
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){.start = 0, .count = 2};
      data.fs.output_formats[FRAG_RESULT_DATA1] = PIPE_FORMAT_R32_UINT;
      data.fs.outputs[FRAG_RESULT_DATA1] = (pco_range){.start = 2, .count = 1};
   } else {
      nir_create_variable_with_location(b.shader, nir_var_shader_out, FRAG_RESULT_DATA0,
                                        glsl_vector_type(GLSL_TYPE_UINT, dwords));
      nir_def *val = nir_load_preamble(&b, dwords, 32, .base = 0);
      nir_store_output(&b, val, nir_imm_int(&b, 0),
                       .src_type = nir_type_uint32, .write_mask = BITFIELD_MASK(dwords),
                       .io_semantics.location = FRAG_RESULT_DATA0, .io_semantics.num_slots = 1);
      data.fs.output_formats[FRAG_RESULT_DATA0] =
         dwords == 4 ? PIPE_FORMAT_R32G32B32A32_UINT : PIPE_FORMAT_R32G32_UINT;
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){.count = dwords};
   }
   nir_jump(&b, nir_jump_return);
   return encode_internal_fragment(ctx, b.shader, &data);
}

pco_shader *pvr_native_compile_color_load(pco_ctx *ctx, enum pipe_format format, bool volume,
                                          bool f16_unorm8)
{
   return native_compile_color_read(ctx, format, volume ? 3 : 0, volume, 1, false, false, f16_unorm8);
}

pco_shader *pvr_native_compile_color_scale(pco_ctx *ctx, bool fixed_mip)
{
   return native_compile_color_read(ctx, PIPE_FORMAT_R8G8B8A8_UNORM, fixed_mip ? 4 : 2,
                                    false, 1, false, fixed_mip, false);
}

pco_shader *pvr_native_compile_color_copy(pco_ctx *ctx, enum pvr_native_copy_coords coords)
{
   const unsigned words = coords == PVR_COPY_DIRECT ? 0 : coords == PVR_COPY_FLIP_Y ? 1 : 4;
   return native_compile_color_read(ctx, PIPE_FORMAT_R8G8B8A8_UNORM, words, false, 1, false, false, false);
}

pco_shader *pvr_native_compile_color_resolve(pco_ctx *ctx, enum pipe_format format, unsigned samples)
{
   return native_compile_color_read(ctx, format, 4, false, samples, false, false, false);
}

pco_shader *pvr_native_compile_color_ms_load(pco_ctx *ctx, enum pipe_format format, unsigned samples)
{
   return native_compile_color_read(ctx, format, 0, false, samples, true, false, false);
}

static void
native_fragment_output(pco_fs_data *data, const struct pvr_native_color_layout *layout, unsigned slot)
{
   unsigned location = FRAG_RESULT_DATA0 + slot;
   enum pipe_format format = layout->formats[slot];
   bool spilled = layout->tile_mask & BITFIELD_BIT(slot);
   data->output_formats[location] = format;
   data->outputs[location] = (pco_range){
      .start = spilled ? util_bitcount(layout->tile_mask & BITFIELD_MASK(slot)) : layout->offsets[slot],
      .count = pvr_native_color_dwords(format, layout->f16_unorm8),
   };
   if (spilled) {
      data->output_tile_buffers |= BITFIELD_BIT(slot);
      data->num_tile_buffers = layout->tile_count;
   }
}

static void
native_fragment_tiles(pco_data *data)
{
   if (!data->fs.num_tile_buffers)
      return;
   data->common.shareds = ALIGN_POT(data->common.shareds, 2);
   reserve(&data->fs.tile_buffers, &data->common.shareds, 2 * data->fs.num_tile_buffers);
   data->fs.tile_buffers.stride = 2;
}

pco_shader *pvr_native_compile_mrt_load(pco_ctx *ctx, const struct pvr_native_color_layout *layout,
                                        unsigned volume_mask)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, pco_nir_options(),
                                                  "PowerVR color attachment loads");
   nir_variable *pos = nir_get_variable_with_location(b.shader, nir_var_shader_in,
                                                      VARYING_SLOT_POS, glsl_vec4_type());
   pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
   nir_def *screen = nir_channels(&b, nir_load_var(&b, pos), 3);
   pco_data data = {0};
   data.fs.rasterization_samples = layout->physical_ms_mask ? MAX2(layout->samples, 1) : 1;
   data.fs.frag_coord_pixel_center = true;
   data.fs.f16_unorm8_outputs = layout->f16_unorm8;
   data.fs.static_state.sample_mask_known = true;
   data.fs.static_state.sample_mask = UINT16_MAX;
   for (unsigned i = 0; i < PVR_NATIVE_COLOR_ATTACHMENTS; i++) {
      enum pipe_format format = layout->formats[i];
      if (format == PIPE_FORMAT_NONE)
         continue;
      unsigned location = FRAG_RESULT_DATA0 + i;
      nir_alu_type type = util_format_is_pure_uint(format) ? nir_type_uint32 :
                          util_format_is_pure_sint(format) ? nir_type_int32 : nir_type_float32;
      nir_create_variable_with_location(b.shader, nir_var_shader_out, location,
                                        glsl_vector_type(nir_get_glsl_base_type_for_nir_type(type), 4));
      unsigned base = i * PVR_NATIVE_MRT_BACKGROUND_STRIDE;
      bool volume = volume_mask & BITFIELD_BIT(i);
      pco_smp_params params = {
         .tex_state = nir_load_preamble(&b, 4, 32, .base = base),
         .smp_state = nir_load_preamble(&b, 4, 32, .base = base + 4),
         .dest_type = type,
         .nncoords = !volume,
         .coords = volume ? native_volume_coords(&b, screen, base + PVR_NATIVE_TEXTURE_STATE_DWORDS) : screen,
         .sampler_dim = volume ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D,
      };
      if (layout->physical_ms_mask & BITFIELD_BIT(i)) {
         params.int_mode = true;
         params.nncoords = false;
         params.coords = nir_f2i32(&b, params.coords);
         params.ms_index = nir_load_sample_id(&b);
      }
      nir_def *color = &pco_emit_nir_smp(&b, &params)->def;
      nir_store_output(&b, color, nir_imm_int(&b, 0),
                       .src_type = type, .write_mask = 0xf,
                       .io_semantics.location = location, .io_semantics.num_slots = 1);
      data.common.shareds = base + (volume ? PVR_NATIVE_BACKGROUND_DWORDS : PVR_NATIVE_TEXTURE_STATE_DWORDS);
      native_fragment_output(&data.fs, layout, i);
   }
   native_fragment_tiles(&data);
   nir_jump(&b, nir_jump_return);
   return encode_internal_fragment(ctx, b.shader, &data);
}

pco_shader *pvr_native_compile_mrt_eot(pco_ctx *ctx, const struct pvr_device_info *info,
                                        unsigned attachment_count, unsigned spill_count,
                                        const uint64_t *tile_addresses)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, pco_nir_options(),
                                                  "PowerVR multi-attachment end of tile");
   for (unsigned i = 0; i < attachment_count; i++) {
      if (i)
         nir_wop_pco(&b);

      if (i >= attachment_count - spill_count) {
         uint64_t address = tile_addresses[i - (attachment_count - spill_count)];
         unsigned dwords = PVR_GET_FEATURE_VALUE(info, tile_size_x, 0) *
                           PVR_GET_FEATURE_VALUE(info, tile_size_y, 0) *
                           PVR_NATIVE_COLOR_OUTPUT_DWORDS / rogue_num_uscs_per_tile(info);
         unsigned scale = rogue_usc_indexed_pixel_output_index_scale(info);
         for (unsigned start = 0; start < dwords; start += 1024) {
            uint64_t source = address + start * sizeof(uint32_t);
            nir_flush_tile_buffer_pco(&b, nir_imm_int(&b, source), nir_imm_int(&b, source >> 32),
                                       .base = start / scale, .range = MIN2(dwords - start, 1024));
         }
      }

      nir_intrinsic_instr *emit = nir_emitpix_pco(&b, nir_imm_int(&b, pvr_native_eot_marker(i, 0)),
                                                  nir_imm_int(&b, pvr_native_eot_marker(i, 1)));
      nir_intrinsic_set_freep(emit, i + 1 == attachment_count);
   }
   nir_jump(&b, nir_jump_return);
   pco_data data = {.fs.uses.olchk_skip = true};
   return encode_internal_fragment(ctx, b.shader, &data);
}

static void dump_failed_pair(nir_shader *vs, nir_shader *fs, unsigned constants, const char *step)
{
   if (!debug_get_bool_option("PVR_NATIVE_DUMP_NIR", false))
      return;
   fprintf(stderr, "PowerVR native compile rejected: %s, %u constant dwords\n", step, constants);
   nir_print_shader(vs, stderr);
   nir_print_shader(fs, stderr);
}

/* A bias or explicit LOD cannot change either the level or the filter of these samplers. */
static bool native_fold_texture_bias(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const uint32_t mask = *(const uint32_t *)data;
   if ((tex->op != nir_texop_txb && tex->op != nir_texop_txl) ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->is_shadow || tex->is_array || tex->num_srcs != 2 ||
       tex->sampler_index != tex->texture_index ||
       tex->sampler_index >= PVR_NATIVE_SAMPLERS ||
       !(mask & BITFIELD_BIT(tex->sampler_index)))
      return false;

   const int extra = nir_tex_instr_src_index(tex, tex->op == nir_texop_txb ? nir_tex_src_bias : nir_tex_src_lod);
   if (extra < 0 || nir_tex_instr_src_index(tex, nir_tex_src_coord) < 0)
      return false;

   nir_tex_instr_remove_src(tex, extra);
   tex->op = nir_texop_tex;
   return true;
}

/* A proven scalar view replicates the same normalized sample into RGB.
 * Keeping one SSA value lets instruction selection request fewer TPU result
 * words. Alpha retains the independent swizzle selected by the API. */
static bool native_fold_scalar_sample(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txl) ||
       tex->is_shadow || tex->texture_index >= PVR_NATIVE_SAMPLERS ||
       tex->texture_index != tex->sampler_index ||
       !(*(const uint32_t *)data & BITFIELD_BIT(tex->texture_index)) ||
       tex->dest_type != nir_type_float32 || tex->def.num_components != 4)
      return false;
   for (unsigned i = 0; i < tex->num_srcs; i++)
      if (tex->src[i].src_type != nir_tex_src_coord && tex->src[i].src_type != nir_tex_src_lod &&
          tex->src[i].src_type != nir_tex_src_bias)
         return false;
   b->cursor = nir_after_instr(instr);
   nir_def *r = nir_channel(b, &tex->def, 0);
   nir_def *rgba = nir_vec4(b, r, r, r, nir_channel(b, &tex->def, 3));
   nir_def_rewrite_uses_after(&tex->def, rgba);
   return true;
}

static bool native_fold_sample_alpha(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb) ||
       tex->is_shadow || tex->texture_index || tex->sampler_index ||
       tex->dest_type != nir_type_float32 || tex->def.num_components != 4 || tex->def.bit_size != 32)
      return false;
   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      if (tex->src[i].src_type != nir_tex_src_coord && tex->src[i].src_type != nir_tex_src_bias)
         return false;
   }

   b->cursor = nir_after_instr(instr);
   nir_def *rgba = nir_vec4(b, nir_channel(b, &tex->def, 0), nir_channel(b, &tex->def, 1),
                            nir_channel(b, &tex->def, 2), nir_imm_float(b, *(const int *)data));
   nir_def_rewrite_uses_after(&tex->def, rgba);
   return true;
}

static bool native_copy_xfb_position(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   const nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_out || var->data.location != VARYING_SLOT_POS)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_store_var(b, data, intr->src[1].ssa, nir_intrinsic_write_mask(intr));
   return true;
}

static bool native_xfb_position(nir_shader *vs)
{
   nir_xfb_info *xfb = vs->xfb_info;
   if (!xfb)
      return true;
   unsigned slot = 0;
   for (unsigned i = 0; i < xfb->output_count; i++) {
      if (xfb->outputs[i].location != VARYING_SLOT_POS)
         continue;
      if (!slot) {
         unsigned free = ffsll(~vs->info.outputs_written & BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING));
         if (!free)
            return false;
         slot = free - 1;
      }
      xfb->outputs[i].location = slot;
   }
   if (slot) {
      nir_variable *out = nir_create_variable_with_location(vs, nir_var_shader_out, slot, glsl_vec4_type());
      out->data.interpolation = INTERP_MODE_FLAT;
      out->data.is_xfb = true;
      out->data.is_xfb_only = true;
      out->data.always_active_io = true;
      vs->info.outputs_written |= BITFIELD64_BIT(slot);
      nir_shader_intrinsics_pass(vs, native_copy_xfb_position, nir_metadata_control_flow, out);
   }
   return true;
}

static bool native_color_output_base(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if ((intr->intrinsic != nir_intrinsic_store_output && intr->intrinsic != nir_intrinsic_load_output) ||
       nir_intrinsic_io_semantics(intr).location < FRAG_RESULT_DATA0 || !nir_intrinsic_base(intr))
      return false;
   nir_intrinsic_set_base(intr, 0);
   return true;
}

/* Legacy GL and GLES use the magnification filter through lambda = 0.5 for a
 * linear mag filter paired with nearest sampling within the mip levels.
 * Rogue's explicit LOD crosses over at zero.
 */
static bool lower_explicit_lod_crossover(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_txl || tex->sampler_index >= PVR_NATIVE_SAMPLERS ||
       !(BITFIELD_BIT(tex->sampler_index) & *(const uint32_t *)data))
      return false;
   int idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *lod = tex->src[idx].src.ssa;
   b->cursor = nir_before_instr(instr);
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *magnified = nir_fge(b, nir_imm_float(b, 0.5f), lod);
   nir_src_rewrite(&tex->src[idx].src, nir_bcsel(b, magnified, nir_fmin(b, lod, zero), lod));
   return true;
}

void pvr_native_lower_explicit_lod_crossover(nir_shader *shader, uint32_t samplers)
{
   if (samplers)
      NIR_PASS(_, shader, nir_shader_instructions_pass, lower_explicit_lod_crossover,
               nir_metadata_control_flow, &samplers);
}

/* Biased trilinear samples need a longer sequence in the compiler. Its
 * runtime test for a bias is redundant when the draw state rules one out. */
static bool mark_zero_lod_bias(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if ((tex->op != nir_texop_txb && tex->op != nir_texop_txl) || tex->backend_flags ||
       tex->texture_index != tex->sampler_index || tex->sampler_index >= PVR_NATIVE_SAMPLERS ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0 ||
       (BITFIELD_BIT(tex->sampler_index) & *(const uint32_t *)data))
      return false;
   tex->backend_flags = PCO_TEX_ZERO_LOD_BIAS;
   return true;
}

static void native_mark_zero_lod_bias(nir_shader *shader, uint32_t biased)
{
   NIR_PASS(_, shader, nir_shader_instructions_pass, mark_zero_lod_bias,
            nir_metadata_all, &biased);
}

static void native_lower_polygon_stipple(nir_shader *fragment,
                                         const struct pipe_poly_stipple *stipple)
{
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(fragment)));
   const uint32_t *pattern = stipple->stipple;
   const unsigned size = ARRAY_SIZE(stipple->stipple);
   nir_def *pixel = nir_f2u32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *y = nir_channel(&b, pixel, 1);
   nir_def *rows[32];
   for (unsigned i = 0; i < size; i++)
      rows[i] = nir_imm_int(&b, pattern[i]);
   /* Select one of the 32 constant rows with the low five bits of Y. */
   for (unsigned bit = 1, count = size; count > 1; bit <<= 1, count >>= 1) {
      nir_def *odd = nir_ine_imm(&b, nir_iand_imm(&b, y, bit), 0);
      for (unsigned i = 0; i < count / 2; i++)
         rows[i] = nir_bcsel(&b, odd, rows[i * 2 + 1], rows[i * 2]);
   }
   /* Gallium's row has the leftmost fragment in the most significant bit. */
   nir_def *x = nir_iand_imm(&b, nir_channel(&b, pixel, 0), 31);
   nir_def *shift = nir_ixor(&b, x, nir_imm_int(&b, 31));
   nir_def *visible = nir_iand_imm(&b, nir_ushr(&b, rows[0], shift), 1);
   nir_discard_if(&b, nir_ieq_imm(&b, visible, 0));
   fragment->info.fs.uses_discard = true;
}

enum {
   native_compute_buffer_bindings = PVR_NATIVE_UBO_COUNT + 1 + PVR_NATIVE_SSBO_COUNT,
   native_compute_bindings = native_compute_buffer_bindings + PVR_NATIVE_IMAGES,
};

struct native_compute_bindings {
   pco_data *data;
   pco_binding_data *bindings;
   struct pvr_native_compute_resources *resources;
   nir_variable *images[PVR_NATIVE_IMAGES];
   bool valid;
};

/* Only shaders which select a UBO at run time need a dense table. All UBO
 * references in that shader must address the same descriptor locations.
 */
static void
native_prepare_indexed_ubos(nir_shader *nir, struct native_compute_bindings *state)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if ((intr->intrinsic != nir_intrinsic_load_ubo &&
              intr->intrinsic != nir_intrinsic_get_ubo_size) ||
             nir_src_is_const(intr->src[0]))
            continue;

         unsigned count = ARRAY_SIZE(state->resources->ubo);
         pco_binding_data *desc = &state->bindings[0];
         /* Dispatch zeroes the final descriptor, including its byte count. */
         reserve(&desc->range, &state->data->common.shareds, 4 * (count + 1));
         desc->range.stride = 4;
         desc->used = true;
         desc->descriptor_count = count + 1;
         for (unsigned i = 0; i < count; i++)
            state->resources->ubo[i] = desc->range.start + 4 * i;
         return;
      }
   }
}

static bool
native_lower_compute_buffer(nir_builder *b, nir_intrinsic_instr *intr, void *arg)
{
   struct native_compute_bindings *state = arg;
   bool ubo = false;
   unsigned source = 0;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_get_ubo_size:
      ubo = true;
      break;
   case nir_intrinsic_store_ssbo:
      source = 1;
      FALLTHROUGH;
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      break;
   default:
      return false;
   }

   if (ubo && state->bindings[0].descriptor_count > 1) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *elem = nir_umin_imm(b, intr->src[source].ssa,
                                   ARRAY_SIZE(state->resources->ubo));
      nir_src_rewrite(&intr->src[source], nir_vec2(b, nir_imm_int(b, 0), elem));
      return true;
   }

   if (!nir_src_is_const(intr->src[source])) {
      state->valid = false;
      return false;
   }
   unsigned index = nir_src_as_uint(intr->src[source]);
   if (index >= (ubo ? PVR_NATIVE_UBO_COUNT + 1 : PVR_NATIVE_SSBO_COUNT)) {
      state->valid = false;
      return false;
   }
   unsigned binding = ubo ? index : index + PVR_NATIVE_UBO_COUNT + 1;
   pco_binding_data *desc = &state->bindings[binding];
   if (!desc->used) {
      reserve(&desc->range, &state->data->common.shareds, 4);
      desc->range.stride = 4;
      desc->used = true;
      desc->descriptor_count = 1;
      (ubo ? state->resources->ubo : state->resources->ssbo)[index] = desc->range.start;
   }

   b->cursor = nir_before_instr(&intr->instr);
   /* pco_pack_desc(set=0, binding), array element zero. */
   nir_src_rewrite(&intr->src[source], nir_imm_ivec2(b, binding << 16, 0));
   return true;
}

static bool
native_lower_storage_image(nir_builder *b, nir_intrinsic_instr *intr, void *arg)
{
   struct native_compute_bindings *state = arg;
   nir_intrinsic_op op;
   switch (intr->intrinsic) {
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_deref_load:
      op = nir_intrinsic_image_deref_load;
      break;
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_deref_store:
      op = nir_intrinsic_image_deref_store;
      break;
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_deref_atomic:
      op = nir_intrinsic_image_deref_atomic;
      break;
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_deref_atomic_swap:
      op = nir_intrinsic_image_deref_atomic_swap;
      break;
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_deref_size:
      op = nir_intrinsic_image_deref_size;
      break;
   default:
      return false;
   }

   unsigned index;
   enum pipe_format format = nir_intrinsic_format(intr);
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool array = nir_intrinsic_image_array(intr);
   if (op == intr->intrinsic) {
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (!deref) {
         state->valid = false;
         return false;
      }
      const struct glsl_type *type = deref->type;
      unsigned offset = 0, stride = 1;
      while (deref->deref_type == nir_deref_type_array) {
         nir_deref_instr *parent = nir_deref_instr_parent(deref);
         if (!nir_src_is_const(deref->arr.index)) {
            state->valid = false;
            return false;
         }
         unsigned length = glsl_get_length(parent->type);
         offset += MIN2(nir_src_as_uint(deref->arr.index), length - 1) * stride;
         stride *= length;
         deref = parent;
      }
      if (deref->deref_type != nir_deref_type_var) {
         state->valid = false;
         return false;
      }
      index = deref->var->data.binding + offset;
      dim = glsl_get_sampler_dim(type);
      array = glsl_sampler_type_is_array(type);
      if (format == PIPE_FORMAT_NONE)
         format = deref->var->data.image.format;
   } else {
      if (!nir_src_is_const(intr->src[0])) {
         state->valid = false;
         return false;
      }
      index = nir_src_as_uint(intr->src[0]) + nir_intrinsic_range_base(intr);
   }
   if (index >= PVR_NATIVE_IMAGES) {
      state->valid = false;
      return false;
   }
   const bool atomic = op == nir_intrinsic_image_deref_atomic || op == nir_intrinsic_image_deref_atomic_swap;
   if (format == PIPE_FORMAT_NONE && (atomic || dim == GLSL_SAMPLER_DIM_BUF)) {
      nir_foreach_image_variable(var, b->shader) {
         if (var->data.binding == index && var->data.image.format != PIPE_FORMAT_NONE) {
            format = var->data.image.format;
            break;
         }
      }
   }
   if (atomic) {
      if (format == PIPE_FORMAT_R32_FLOAT && nir_intrinsic_atomic_op(intr) == nir_atomic_op_xchg)
         format = PIPE_FORMAT_R32_UINT;
      if (format != PIPE_FORMAT_R32_UINT && format != PIPE_FORMAT_R32_SINT) {
         state->valid = false;
         return false;
      }
   }
   unsigned binding = native_compute_buffer_bindings + index;
   if (dim != GLSL_SAMPLER_DIM_2D && dim != GLSL_SAMPLER_DIM_3D &&
       dim != GLSL_SAMPLER_DIM_CUBE && dim != GLSL_SAMPLER_DIM_BUF) {
      state->valid = false;
      return false;
   }
   if (!state->images[index]) {
      const struct glsl_type *type =
         glsl_image_type(dim, array, GLSL_TYPE_UINT);
      nir_variable *image = nir_variable_create(b->shader, nir_var_image, type, "image");
      image->data.binding = binding;
      image->data.image.format = format;
      state->images[index] = image;
      pco_binding_data *desc = &state->bindings[binding];
      state->data->common.shareds = ALIGN_POT(state->data->common.shareds, 4);
      reserve(&desc->range, &state->data->common.shareds, PVR_NATIVE_IMAGE_DWORDS);
      desc->range.stride = PVR_NATIVE_IMAGE_DWORDS;
      desc->descriptor_count = 1;
      state->resources->image[index] = desc->range.start;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_deref_instr *deref = nir_build_deref_var(b, state->images[index]);
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   nir_alu_type type = nir_intrinsic_has_src_type(intr) ? nir_intrinsic_src_type(intr) :
                       nir_intrinsic_has_dest_type(intr) ? nir_intrinsic_dest_type(intr) : nir_type_invalid;
   const nir_atomic_op atomic_op = nir_intrinsic_has_atomic_op(intr) ? nir_intrinsic_atomic_op(intr) : 0;
   if (nir_alu_type_get_base_type(type) == nir_type_invalid) {
      type = util_format_is_pure_uint(format) ? nir_type_uint32 :
             util_format_is_pure_sint(format) ? nir_type_int32 : nir_type_float32;
   }
   intr->intrinsic = op;
   memset(intr->const_index, 0, sizeof(intr->const_index));
   nir_src_rewrite(&intr->src[0], &deref->def);
   nir_intrinsic_set_image_dim(intr, dim);
   nir_intrinsic_set_image_array(intr, array);
   nir_intrinsic_set_access(intr, access);
   nir_intrinsic_set_format(intr, format);
   if (nir_intrinsic_has_src_type(intr))
      nir_intrinsic_set_src_type(intr, type);
   if (nir_intrinsic_has_dest_type(intr))
      nir_intrinsic_set_dest_type(intr, type);
   if (nir_intrinsic_has_atomic_op(intr))
      nir_intrinsic_set_atomic_op(intr, atomic_op);
   return true;
}

struct native_graphics_ssbos {
   pco_binding_data *bindings;
   bool valid;
};

static bool
native_lower_graphics_ssbo(nir_builder *b, nir_intrinsic_instr *intr, void *arg)
{
   struct native_graphics_ssbos *state = arg;
   unsigned source;
   switch (intr->intrinsic) {
   case nir_intrinsic_store_ssbo:
      source = 1;
      break;
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      source = 0;
      break;
   default:
      return false;
   }

   if (!nir_src_is_const(intr->src[source]) ||
       nir_src_as_uint(intr->src[source]) >= PVR_NATIVE_SSBO_COUNT) {
      state->valid = false;
      return false;
   }

   unsigned slot = nir_src_as_uint(intr->src[source]);
   state->bindings[slot].used = true;
   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[source], nir_imm_ivec2(b, slot << 16, 0));
   return true;
}

static bool native_setup_graphics_resources(nir_shader *shader, pco_data *data,
                                            uint32_t locations[PVR_NATIVE_IMAGES])
{
   bool ssbos = shader->info.num_ssbos != 0;
   bool images = shader->info.num_images != 0;
   if (!ssbos && !images)
      return true;

   unsigned count = images ? native_compute_bindings : PVR_NATIVE_SSBO_COUNT;
   pco_binding_data *bindings = rzalloc_array(shader, pco_binding_data, count);
   if (!bindings)
      return false;
   data->common.desc_sets[0] = (pco_descriptor_set_data){
      .used = true, .bindings = bindings, .binding_count = count,
   };
   nir_opt_constant_folding(shader);

   if (ssbos) {
      unsigned base = align(data->common.shareds, 4);
      for (unsigned i = 0; i < PVR_NATIVE_SSBO_COUNT; i++) {
         bindings[i].range = (pco_range){.start = base + 4 * i, .count = 4, .stride = 4};
         bindings[i].descriptor_count = 1;
      }
      data->common.shareds = base + PVR_NATIVE_SSBO_DWORDS;
      data->common.robust_buffer_access = true;
      struct native_graphics_ssbos state = {.bindings = bindings, .valid = true};
      nir_shader_intrinsics_pass(shader, native_lower_graphics_ssbo, nir_metadata_control_flow, &state);
      if (!state.valid)
         return false;
   }

   if (images) {
      struct pvr_native_compute_resources resources;
      memset(resources.image, 0xff, sizeof(resources.image));
      struct native_compute_bindings state = {
         .data = data, .bindings = bindings, .resources = &resources, .valid = true,
      };
      nir_shader_intrinsics_pass(shader, native_lower_storage_image, nir_metadata_control_flow, &state);
      memcpy(locations, resources.image, sizeof(resources.image));
      if (!state.valid)
         return false;
   }
   return true;
}

static void native_setup_point_sampler(pco_data *data)
{
   if (data->common.uses.point_sampler) {
      data->common.shareds = align(data->common.shareds, 4);
      reserve(&data->common.point_sampler, &data->common.shareds, 4);
      data->common.point_sampler.stride = 4;
   }
}

static bool native_flip_point_coord(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;
   const nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_in || var->data.location != VARYING_SLOT_PNTC)
      return false;

   /* The Rogue point iterator starts at the top of the sprite. */
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *x = nir_channel(b, &intr->def, 0);
   nir_def *y = nir_fsub(b, nir_imm_float(b, 1.0f), nir_channel(b, &intr->def, 1));
   nir_def_rewrite_uses_after(&intr->def, nir_vec2(b, x, y));
   return true;
}

struct native_geometry_io {
   pco_data *vs, *gs;
   unsigned vertex_index, primitive_base_word, invocation_word;
   bool primitive_id, valid;
};

static bool lower_native_geometry_io(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct native_geometry_io *io = data;
   nir_intrinsic_op op = intr->intrinsic;
   const bool store = op == nir_intrinsic_store_output && b->shader->info.stage == MESA_SHADER_VERTEX;
   if (!store && op != nir_intrinsic_load_per_vertex_input &&
       op != nir_intrinsic_load_primitive_id && op != nir_intrinsic_load_invocation_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   if (op == nir_intrinsic_load_primitive_id || op == nir_intrinsic_load_invocation_id) {
      nir_def *value = op == nir_intrinsic_load_primitive_id ?
         nir_load_vtxin_pco(b, 1, nir_imm_int(b, 0)) :
         io->invocation_word == UINT_MAX ? nir_imm_int(b, 0) :
         nir_load_preamble(b, 1, 32, .base = io->invocation_word);
      if (op == nir_intrinsic_load_primitive_id && io->primitive_base_word != UINT_MAX)
         value = nir_iadd(b, value, nir_load_preamble(b, 1, 32, .base = io->primitive_base_word));
      nir_def_replace(&intr->def, value);
      return true;
   }

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const unsigned component = nir_intrinsic_component(intr);
   const pco_range range = io->vs->vs.varyings[sem.location];
   if (!nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1]) != 0 ||
       intr->num_components + component > range.count ||
       (store ? intr->src[0].ssa->bit_size : intr->def.bit_size) != 32) {
      io->valid = false;
      return false;
   }

   if (store) {
      nir_def *index = nir_load_vtxin_pco(b, 1, nir_imm_int(b, io->vertex_index));
      nir_def *address = nir_imul_imm(b, index, io->vs->vs.vtxouts);
      unsigned mask = nir_intrinsic_write_mask(intr);
      u_foreach_bit(c, mask)
         nir_store_uvs_pco(b, address, nir_channel(b, intr->src[0].ssa, c),
                           .base = range.start + component + c);
      nir_instr_remove(&intr->instr);
   } else {
      nir_def *vertex = intr->src[0].ssa;
      const unsigned count = io->gs->common.vtxins - io->primitive_id;
      nir_def *address;
      if (nir_src_is_const(intr->src[0])) {
         unsigned i = nir_src_as_uint(intr->src[0]);
         address = nir_load_vtxin_pco(b, 1, nir_imm_int(b, io->primitive_id + MIN2(i, count - 1)));
      } else {
         address = nir_load_vtxin_pco(b, 1, nir_imm_int(b, io->primitive_id));
         for (unsigned i = 1; i < count; i++) {
            nir_def *candidate = nir_load_vtxin_pco(b, 1, nir_imm_int(b, io->primitive_id + i));
            address = nir_bcsel(b, nir_ieq_imm(b, vertex, i), candidate, address);
         }
      }
      nir_def_replace(&intr->def, nir_load_uvs_pco(b, intr->num_components, address,
                                                  .base = range.start + component));
   }
   return true;
}

static void native_rematerialize_geometry_inputs(nir_shader *gs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   struct util_dynarray loads;
   util_dynarray_init(&loads, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_uvs_pco)
            util_dynarray_append(&loads, nir_instr_as_intrinsic(instr));
      }
   }

   /* The UVS input is immutable throughout the geometry invocation. Delay
    * each read until its use so large input arrays do not stay in USC
    * registers across control flow. */
   nir_builder b = nir_builder_create(impl);
   util_dynarray_foreach(&loads, nir_intrinsic_instr *, load) {
      nir_intrinsic_instr *intr = *load;
      nir_foreach_use_including_if_safe(use, &intr->def) {
         b.cursor = nir_before_src(use);
         nir_def *value = nir_load_uvs_pco(&b, intr->num_components, intr->src[0].ssa,
                                           .base = nir_intrinsic_base(intr));
         nir_src_rewrite(use, value);
      }
      nir_instr_remove(&intr->instr);
   }
   nir_progress(util_dynarray_num_elements(&loads, nir_intrinsic_instr *) > 0,
                impl, nir_metadata_control_flow);
   util_dynarray_fini(&loads);
}

static bool setup_geometry_io(nir_shader *vs, nir_shader *gs, pco_data *v, pco_data *g,
                               unsigned primitive_base_word, unsigned invocation_word)
{
   nir_shader_gather_info(vs, nir_shader_get_entrypoint(vs));
   nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
   v->vs.vtxouts = 0;
   u_foreach_bit64(slot, vs->info.outputs_written) {
      unsigned components = slot_size(vs, nir_var_shader_out, slot);
      if (!components)
         return false;
      reserve(&v->vs.varyings[slot], &v->vs.vtxouts, components);
   }
   if (v->vs.vtxouts > PVR_NATIVE_SMOOTH_COMPONENTS)
      return false;

   /* Intermediate vertices have four scratch words before the VS outputs.
    * Keep offsets relative to the same UVS address passed by the VDM. */
   for (unsigned i = 0; i < VARYING_SLOT_MAX; i++)
      if (v->vs.varyings[i].count)
         v->vs.varyings[i].start += 4;
   v->vs.vtxouts += 4;
   unsigned vertex_index = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(v->vs.attrib_formats); i++)
      if (v->vs.attrib_formats[i] != PIPE_FORMAT_NONE)
         vertex_index += util_format_get_blocksize(v->vs.attrib_formats[i]) / sizeof(uint32_t);
   vertex_index += BITSET_TEST(vs->info.system_values_read, SYSTEM_VALUE_VERTEX_ID);
   vertex_index += BITSET_TEST(vs->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID);
   const bool primitive_id = BITSET_TEST(gs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
   g->common.vtxins = gs->info.gs.vertices_in + primitive_id;
   struct native_geometry_io io = {
      .vs = v, .gs = g, .vertex_index = vertex_index, .primitive_id = primitive_id, .valid = true,
      .primitive_base_word = primitive_base_word, .invocation_word = invocation_word,
   };
   nir_shader_intrinsics_pass(vs, lower_native_geometry_io, nir_metadata_control_flow, &io);
   nir_shader_intrinsics_pass(gs, lower_native_geometry_io, nir_metadata_control_flow, &io);
   return io.valid;
}

/* Whether the shader itself stores to memory. NIR counts stream output too, which
 * a repeated draw leaves out. */
bool pvr_native_stores(const nir_shader *shader)
{
   if (!shader->info.writes_memory || !shader->info.has_transform_feedback_varyings)
      return shader->info.writes_memory;
   nir_foreach_function_impl(impl, (nir_shader *)shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_intrinsic_writes_external_memory(nir_instr_as_intrinsic(instr)))
               return true;
         }
      }
   }
   return false;
}

unsigned pvr_native_geometry_vertex_limit(const nir_shader *shader)
{
   /* UVS reserves five words per GS output in addition to the shader
    * outputs. Position and point size can be added during lowering.
    */
   unsigned words = 5 + 4 + (shader->info.gs.output_primitive == MESA_PRIM_POINTS);
   nir_foreach_shader_out_variable(var, shader) {
      const unsigned slot = var->data.location;
      if (slot != VARYING_SLOT_POS && slot != VARYING_SLOT_PSIZ &&
          (shader->info.outputs_written & BITFIELD64_BIT(slot)))
         words += glsl_count_dword_slots(var->type, false);
   }
   /* Keep the clip-space position when stream output captures it. */
   if (shader->xfb_info) {
      for (unsigned i = 0; i < shader->xfb_info->output_count; ++i) {
         if (shader->xfb_info->outputs[i].location == VARYING_SLOT_POS) {
            words += 4;
            break;
         }
      }
   }
   return PVR_NATIVE_GS_OUTPUT_BYTES / (words * sizeof(uint32_t));
}

struct native_gs_strip_output {
   nir_variable *output;
   nir_variable *current;
   nir_variable *previous[2];
};

static void
native_expand_xfb_triangles(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_variable *count = nir_local_variable_create(impl, glsl_uint_type(), "strip_vertices");
   nir_store_var(&b, count, nir_imm_int(&b, 0), 1);

   struct util_dynarray outputs;
   util_dynarray_init(&outputs, NULL);
   nir_foreach_shader_out_variable(var, shader) {
      struct native_gs_strip_output output = {
         .output = var,
         .current = nir_local_variable_create(impl, var->type, "strip_current_vertex"),
      };
      for (unsigned i = 0; i < 2; ++i)
         output.previous[i] = nir_local_variable_create(impl, var->type, "strip_previous_vertex");
      util_dynarray_append(&outputs, output);
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_end_primitive) {
            b.cursor = nir_before_instr(instr);
            nir_store_var(&b, count, nir_imm_int(&b, 0), 1);
            nir_instr_remove(instr);
            continue;
         }
         if (intr->intrinsic != nir_intrinsic_emit_vertex)
            continue;

         b.cursor = nir_before_instr(instr);
         nir_def *index = nir_load_var(&b, count);
         nir_def *odd = nir_ine_imm(&b, nir_iand_imm(&b, index, 1), 0);
         util_dynarray_foreach(&outputs, struct native_gs_strip_output, output)
            nir_copy_var(&b, output->current, output->output);
         nir_push_if(&b, nir_uge_imm(&b, index, 2));
         for (unsigned vertex = 0; vertex < 2; ++vertex) {
            nir_push_if(&b, odd);
            util_dynarray_foreach(&outputs, struct native_gs_strip_output, output)
               nir_copy_var(&b, output->output, output->previous[vertex ^ 1]);
            nir_push_else(&b, NULL);
            util_dynarray_foreach(&outputs, struct native_gs_strip_output, output)
               nir_copy_var(&b, output->output, output->previous[vertex]);
            nir_pop_if(&b, NULL);
            nir_emit_vertex(&b, 0);
         }
         util_dynarray_foreach(&outputs, struct native_gs_strip_output, output)
            nir_copy_var(&b, output->output, output->current);
         nir_emit_vertex(&b, 0);
         nir_end_primitive(&b, 0);
         nir_pop_if(&b, NULL);
         util_dynarray_foreach(&outputs, struct native_gs_strip_output, output) {
            nir_copy_var(&b, output->previous[0], output->previous[1]);
            nir_copy_var(&b, output->previous[1], output->current);
         }
         nir_store_var(&b, count, nir_iadd_imm(&b, index, 1), 1);
         nir_instr_remove(instr);
      }
   }
   util_dynarray_fini(&outputs);
   nir_progress(true, impl, nir_metadata_none);
}

/* Whether something that differs between invocations decides over a vertex. */
static bool native_gs_emits_on_condition(struct exec_list *nodes, bool condition)
{
   foreach_list_typed(nir_cf_node, node, node, nodes) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (native_gs_emits_on_condition(&nif->then_list, true) ||
             native_gs_emits_on_condition(&nif->else_list, true))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         if (native_gs_emits_on_condition(&nir_cf_node_as_loop(node)->body, true))
            return true;
      } else {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (condition && instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_emit_vertex)
               return true;
         }
      }
   }
   return false;
}

struct native_geometry_segment {
   unsigned first_word, vertices;
   bool align_triangle_strip;
};

static bool lower_geometry_segment(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct native_geometry_segment *segment = data;
   switch (intr->intrinsic) {
   case nir_intrinsic_emit_vertex_with_counter: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *first = nir_load_preamble(b, 1, 32, .base = segment->first_word);
      if (segment->align_triangle_strip) {
         /* Segment origins must be even relative to the start of each strip
          * to preserve the winding and provoking vertex of every triangle. */
         nir_def *strip_start = nir_iadd(b, intr->src[0].ssa, nir_ineg(b, intr->src[1].ssa));
         first = nir_iadd(b, first, nir_iand_imm(b, strip_start, 1));
      }
      nir_def *index = nir_iadd(b, intr->src[0].ssa, nir_ineg(b, first));
      nir_push_if(b, nir_ult_imm(b, index, segment->vertices));
      nir_emit_vertex(b, nir_intrinsic_stream_id(intr));
      nir_pop_if(b, NULL);
      break;
   }
   case nir_intrinsic_end_primitive_with_counter:
      b->cursor = nir_before_instr(&intr->instr);
      nir_end_primitive(b, nir_intrinsic_stream_id(intr));
      break;
   case nir_intrinsic_set_vertex_and_primitive_count:
      break;
   default:
      return false;
   }
   nir_instr_remove(&intr->instr);
   return true;
}

struct native_geometry_query {
   nir_variable *primitives;
   unsigned shared_word, vertices_per_primitive;
   unsigned first_word;   /* The first vertex of a replay, UINT_MAX without replays. */
};

static bool lower_geometry_query(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct native_geometry_query *query = data;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_emit_vertex_with_counter: {
      nir_def *complete = nir_uge_imm(b, intr->src[1].ssa, query->vertices_per_primitive - 1);
      nir_def *count = nir_iadd(b, nir_load_var(b, query->primitives), nir_b2i32(b, complete));
      nir_store_var(b, query->primitives, count, 1);
      nir_emit_vertex(b, nir_intrinsic_stream_id(intr));
      break;
   }
   case nir_intrinsic_end_primitive_with_counter:
      nir_end_primitive(b, nir_intrinsic_stream_id(intr));
      break;
   case nir_intrinsic_set_vertex_and_primitive_count: {
      nir_def *count = nir_load_var(b, query->primitives);
      /* Every replay goes through the whole shader: the first one counts. */
      if (query->first_word != UINT_MAX)
         count = nir_bcsel(b, nir_ieq_imm(b, nir_load_preamble(b, 1, 32, .base = query->first_word), 0), count, nir_imm_int(b, 0));
      nir_push_if(b, nir_ine_imm(b, count, 0));
      nir_def *addr = nir_load_preamble(b, 2, 32, .base = query->shared_word);
      nir_def *low = nir_channel(b, addr, 0);
      nir_def *high = nir_channel(b, addr, 1);
      nir_def *old = nir_global_atomic_pco(b, nir_vec3(b, low, high, count), .atomic_op = nir_atomic_op_iadd);
      /* GL queries can return 64 bits. Carry a wrap into the second word. */
      nir_push_if(b, nir_ult(b, nir_iadd(b, old, count), old));
      nir_def *carry_low = nir_iadd_imm(b, low, 4);
      nir_def *carry_high = nir_iadd(b, high, nir_b2i32(b, nir_ult(b, carry_low, low)));
      nir_global_atomic_pco(b, nir_vec3(b, carry_low, carry_high, nir_imm_int(b, 1)),
                            .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
      break;
   }
   default:
      return false;
   }
   nir_instr_remove(&intr->instr);
   return true;
}

/* The first shared register: the layer now drawn, and above it the viewport when
 * the geometry shader chooses one (data: whether it does). */
static bool lower_fragment_layer(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool *viewports = data;
   bool viewport = false;
   if (intr->intrinsic != nir_intrinsic_load_layer_id) {
      if (intr->intrinsic != nir_intrinsic_load_deref)
         return false;
      const nir_variable *var = nir_intrinsic_get_var(intr, 0);
      if (!var || var->data.mode != nir_var_shader_in ||
          (var->data.location != VARYING_SLOT_LAYER && var->data.location != VARYING_SLOT_VIEWPORT))
         return false;
      viewport = var->data.location == VARYING_SLOT_VIEWPORT;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = nir_load_preamble(b, 1, 32, .base = 0);
   if (viewport)
      value = *viewports ? nir_ushr_imm(b, value, 16) : nir_imm_int(b, 0);
   else if (*viewports)
      value = nir_iand_imm(b, value, 0xffff);
   nir_def_replace(&intr->def, nir_pad_vector_imm_int(b, value, 0, intr->def.num_components));
   return true;
}

static bool clamp_fragment_depth_store(nir_builder *b, nir_intrinsic_instr *intr,
                                       UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_out || var->data.location != FRAG_RESULT_DEPTH)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *range = nir_load_preamble(b, 2, 32, .base = 1);
   nir_def *depth = nir_fclamp(b, intr->src[1].ssa, nir_channel(b, range, 0), nir_channel(b, range, 1));
   nir_src_rewrite(&intr->src[1], depth);
   return true;
}

/* The ISP aligns the derivatives to the plane origin with nine guard bits
 * below its mantissa. Discarding low bits rounds towards negative infinity. */
static nir_def *align_depth_slope(nir_builder *b, nir_def *slope, nir_def *origin_exp)
{
   const unsigned sign = 0x80000000u;
   nir_def *magnitude = nir_iand_imm(b, slope, ~sign);
   nir_def *exponent = nir_umax(b, nir_ushr_imm(b, magnitude, 23), nir_imm_int(b, 1));
   nir_def *drop = nir_iadd_imm(b, nir_isub(b, origin_exp, exponent), -9);
   nir_def *count = nir_iclamp(b, drop, nir_imm_int(b, 0), nir_imm_int(b, 23));
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), count), -1);
   nir_def *negative = nir_ilt_imm(b, slope, 0);
   nir_def *rounded = nir_iadd(b, slope, nir_bcsel(b, negative, mask, nir_imm_int(b, 0)));
   rounded = nir_iand(b, rounded, nir_inot(b, mask));

   /* When the whole significand falls below the alignment grid, a negative
    * nonzero slope rounds down to one negative grid step. */
   nir_def *step = nir_ishl_imm(b, nir_iadd_imm(b, origin_exp, -32), 23);
   nir_def *tiny = nir_bcsel(b, nir_iand(b, negative, nir_ine_imm(b, magnitude, 0)),
                            nir_ior_imm(b, step, sign), nir_imm_int(b, 0));
   return nir_bcsel(b, nir_ilt_imm(b, drop, 24), rounded, tiny);
}

/* Error-free sum residual for two binary32 operands, in either magnitude order. */
static nir_def *depth_sum_error(nir_builder *b, nir_def *x, nir_def *y, nir_def *sum)
{
   nir_def *y_hi = nir_fsub(b, sum, x);
   nir_def *x_hi = nir_fsub(b, sum, y_hi);
   return nir_fadd(b, nir_fsub(b, x, x_hi), nir_fsub(b, y, y_hi));
}

static nir_def *interpolate_isp_depth(nir_builder *b)
{
   nir_def *coeff = nir_load_fs_coeffs_pco(b, .component = 2,
      .io_semantics = (nir_io_semantics){ .location = VARYING_SLOT_POS, .num_slots = 1 });
   nir_def *xy = nir_load_tile_coord_pco(b, 2);
   nir_def *x = nir_channel(b, xy, 0), *y = nir_channel(b, xy, 1);
   nir_def *c = nir_channel(b, coeff, 2);
   nir_def *origin_exp = nir_iand_imm(b, nir_ushr_imm(b, c, 23), 0xff);
   nir_def *a = align_depth_slope(b, nir_channel(b, coeff, 0), origin_exp);
   nir_def *d = align_depth_slope(b, nir_channel(b, coeff, 1), origin_exp);

   /* Keep the low parts through the final addition, then truncate positive
    * depth like the ISP. A subsequent viewport clamp covers negative depth. */
   nir_def *ax = nir_fmul(b, a, x), *dy = nir_fmul(b, d, y);
   nir_def *product_error = nir_fadd(b, nir_ffma(b, a, x, nir_fneg(b, ax)),
                                     nir_ffma(b, d, y, nir_fneg(b, dy)));
   nir_def *delta = nir_fadd(b, ax, dy);
   nir_def *z = nir_fadd(b, c, delta);
   nir_def *tail = nir_fadd(b, depth_sum_error(b, c, delta, z),
                            nir_fadd(b, depth_sum_error(b, ax, dy, delta), product_error));
   nir_def *nearest = nir_fadd(b, z, tail);
   nir_def *error = depth_sum_error(b, z, tail, nearest);
   nir_def *lower = nir_iand(b, nir_flt_imm(b, error, 0), nir_fgt_imm(b, nearest, 0));
   return nir_bcsel(b, lower, nir_iadd_imm(b, nearest, -1), nearest);
}

static void native_lower_depth_clamp(nir_shader *frag, unsigned samples)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(frag);
   nir_shader_gather_info(frag, impl);
   if (!(frag->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH))) {
      nir_builder b = nir_builder_at(nir_before_impl(impl));
      nir_variable *depth = nir_get_variable_with_location(frag, nir_var_shader_out,
                                                            FRAG_RESULT_DEPTH, glsl_float_type());
      nir_def *z;
      if (samples == 1) {
         b.fp_math_ctrl = nir_fp_exact;
         z = interpolate_isp_depth(&b);
      } else {
         z = nir_channel(&b, nir_load_frag_coord(&b), 2);
      }
      nir_store_var(&b, depth, z, 1);
   }
   nir_shader_intrinsics_pass(frag, clamp_fragment_depth_store, nir_metadata_control_flow, NULL);
}

struct native_varying_cache_entry {
   unsigned evaluation;
   uint32_t word;
};

struct native_varying_state {
   struct pvr_native_varying_constants *constants;
   struct native_varying_cache_entry (*cache)[4];
   unsigned defs, evaluation;
};

struct native_varying_evaluation {
   struct native_varying_state *state;
   unsigned remaining;
   unsigned float_controls;
   BITSET_DECLARE(used, PVR_NATIVE_VERTEX_CONSTANT_DWORDS);
};

/* Evaluate only a user output's uniform expression. Values shared with
 * gl_Position or another varying keep their original vertex instructions. */
static bool native_varying_value(nir_scalar scalar, struct native_varying_evaluation *eval,
                                 unsigned depth, nir_const_value *result)
{
   scalar = nir_scalar_chase_movs(scalar);
   if (scalar.def->bit_size != 32 || depth >= 32)
      return false;
   struct native_varying_state *state = eval->state;
   struct native_varying_cache_entry *entry = NULL;
   if (scalar.def->index < state->defs && scalar.comp < 4) {
      entry = &state->cache[scalar.def->index][scalar.comp];
      if (entry->evaluation == state->evaluation) {
         result->u32 = entry->word;
         return true;
      }
   }
   if (!eval->remaining)
      return false;
   --eval->remaining;
   if (nir_scalar_is_const(scalar)) {
      *result = nir_scalar_as_const_value(scalar);
   } else if (nir_scalar_is_intrinsic(scalar) &&
              nir_scalar_intrinsic_op(scalar) == nir_intrinsic_load_preamble) {
      unsigned base = nir_intrinsic_base(nir_def_as_intrinsic(scalar.def));
      if (base >= state->constants->count || scalar.comp >= state->constants->count - base)
         return false;
      unsigned word = base + scalar.comp;
      BITSET_SET(eval->used, word);
      result->u32 = state->constants->words[word];
   } else if (nir_scalar_is_alu(scalar)) {
      nir_alu_instr *alu = nir_scalar_as_alu(scalar);
      if (alu->fp_math_ctrl || (alu->op != nir_op_fadd && alu->op != nir_op_fmul &&
          alu->op != nir_op_ffma && alu->op != nir_op_fneg && alu->op != nir_op_frsq))
         return false;
      nir_const_value args[3];
      nir_const_value *sources[] = { &args[0], &args[1], &args[2] };
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
         if (!native_varying_value(nir_scalar_chase_alu_src(scalar, i), eval, depth + 1, &args[i]))
            return false;
      }
      uint16_t poison = 0;
      nir_eval_const_opcode(alu->op, result, &poison, 1, 32, sources, eval->float_controls);
      if (poison)
         return false;
   } else {
      return false;
   }
   if (!isnormal(result->f32) && result->f32 != 0.0f)
      return false;
   if (entry) {
      entry->evaluation = state->evaluation;
      entry->word = result->u32;
   }
   return true;
}

static bool native_specialize_varying_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (deref->deref_type != nir_deref_type_var || !nir_deref_mode_is(deref, nir_var_shader_out))
      return false;
   nir_variable *var = deref->var;
   if (var->data.location < VARYING_SLOT_VAR0 || var->data.invariant || var->data.always_active_io ||
       (var->data.precision != GLSL_PRECISION_MEDIUM && var->data.precision != GLSL_PRECISION_LOW) ||
       glsl_get_base_type(var->type) != GLSL_TYPE_FLOAT)
      return false;
   nir_def *src = intr->src[1].ssa;
   if (src->bit_size != 32 || src->num_components > 4)
      return false;
   struct native_varying_state *state = data;
   nir_def *components[4] = {0};
   unsigned replaced = 0;
   b->cursor = nir_before_instr(&intr->instr);
   u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
      /* A lane owns its dependency mask. Every cached hit has already
       * recorded the uniform words it read during this evaluation. */
      state->evaluation++;
      struct native_varying_evaluation eval = {
         .state = state, .remaining = 256,
         .float_controls = b->shader->info.float_controls_execution_mode,
      };
      nir_const_value value;
      if (native_varying_value(nir_get_scalar(src, c), &eval, 0, &value) && !BITSET_IS_EMPTY(eval.used)) {
         components[c] = nir_build_imm(b, 1, 32, &value);
         BITSET_OR(state->constants->used, state->constants->used, eval.used);
         replaced++;
      }
   }
   if (!replaced)
      return false;
   for (unsigned c = 0; c < src->num_components; c++) {
      if (!components[c])
         components[c] = nir_channel(b, src, c);
   }
   nir_src_rewrite(&intr->src[1], nir_vec(b, components, src->num_components));
   return true;
}

/* Bound the work of ordered, single-primitive GS replay packets. Dynamic
 * upper bounds and nested loops retain the ordinary submission boundaries. */
static bool native_bounded_geometry_loops(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_metadata_require(impl, nir_metadata_loop_analysis, (nir_variable_mode)0, 0);
   uint64_t budget = 0;
   nir_foreach_block(block, impl) {
      nir_loop *loop = nir_block_get_following_loop(block);
      if (!loop)
         continue;
      if (!loop->info->limiting_terminator || !loop->info->max_trip_count ||
          loop->info->max_trip_count > 256)
         return false;
      for (nir_cf_node *node = loop->cf_node.parent; node; node = node->parent)
         if (node->type == nir_cf_node_loop)
            return false;
      budget += (uint64_t)loop->info->instr_cost * (1 + loop->info->max_trip_count);
   }
   return budget <= 65536;
}

enum { native_bg_blend_sentinel = 0x1000u };

static bool
native_patch_bg_blend_preamble(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_preamble)
      return false;
   unsigned base = nir_intrinsic_base(intr);
   if (base == native_bg_blend_sentinel || base == native_bg_blend_sentinel + 4u) {
      unsigned start = *(const unsigned *)data;
      nir_intrinsic_set_base(intr, start + (base - native_bg_blend_sentinel));
      return true;
   }
   return false;
}

/* Lower a single-output premultiplied or straight alpha blend over an existing
 * attachment into an opaque shader that dynamically skips background sampling
 * via hardware branch-all-instances whenever src.a == 1.0, allowing TBDR ISP
 * hidden-surface removal to discard background_load on covered pixels. */
static bool
native_lower_bg_blend_opaque(nir_shader *frag, const struct pipe_rt_blend_state *rt,
                             enum pipe_format fmt)
{
   if (!util_format_is_unorm(fmt) || util_format_is_srgb(fmt) ||
       frag->info.fs.uses_discard || frag->info.writes_memory ||
       frag->info.fs.uses_fbfetch_output)
      return false;
   if (rt->rgb_func != PIPE_BLEND_ADD || rt->alpha_func != PIPE_BLEND_ADD ||
       rt->rgb_dst_factor != PIPE_BLENDFACTOR_INV_SRC_ALPHA ||
       rt->alpha_dst_factor != PIPE_BLENDFACTOR_INV_SRC_ALPHA ||
       (rt->rgb_src_factor != PIPE_BLENDFACTOR_ONE &&
        rt->rgb_src_factor != PIPE_BLENDFACTOR_SRC_ALPHA) ||
       (rt->alpha_src_factor != PIPE_BLENDFACTOR_ONE &&
        rt->alpha_src_factor != PIPE_BLENDFACTOR_SRC_ALPHA) ||
       rt->colormask != PIPE_MASK_RGBA)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(frag);
   nir_intrinsic_instr *color_store = NULL;
   unsigned store_count = 0;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_deref) {
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (!deref || !nir_deref_mode_is(deref, nir_var_shader_out))
               continue;
            nir_variable *var = nir_deref_instr_get_variable(deref);
            if (!var)
               return false;
            if (var->data.location != FRAG_RESULT_DATA0 &&
                var->data.location != FRAG_RESULT_COLOR)
               return false;
            if (var->data.index > 0)
               return false;
            color_store = intr;
            store_count++;
         } else if (intr->intrinsic == nir_intrinsic_store_output) {
            struct nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (sem.location != FRAG_RESULT_DATA0 &&
                sem.location != FRAG_RESULT_COLOR)
               return false;
            if (sem.dual_source_blend_index > 0)
               return false;
            color_store = intr;
            store_count++;
         }
      }
   }
   if (store_count != 1 || !color_store)
      return false;

   unsigned val_src = color_store->intrinsic == nir_intrinsic_store_deref ? 1 : 0;
   nir_def *orig = color_store->src[val_src].ssa;
   if (orig->num_components != 4 || orig->bit_size != 32 ||
       nir_intrinsic_write_mask(color_store) != 0xf)
      return false;

   nir_variable *pos = nir_get_variable_with_location(frag, nir_var_shader_in,
                                                      VARYING_SLOT_POS, glsl_vec4_type());
   pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

   nir_builder b = nir_builder_at(nir_before_instr(&color_store->instr));
   nir_def *src = nir_fsat(&b, orig);
   nir_def *a = nir_channel(&b, src, 3);
   nir_def *need_bg = nir_flt_imm(&b, a, 1.0f);

   nir_if *nif = nir_push_if(&b, need_bg);
   nir_def *coords = nir_channels(&b, nir_load_var(&b, pos), 0x3);
   pco_smp_params params = {
      .tex_state = nir_load_preamble(&b, 4, 32, .base = native_bg_blend_sentinel),
      .smp_state = nir_load_preamble(&b, 4, 32, .base = native_bg_blend_sentinel + 4u),
      .dest_type = nir_type_float32,
      .nncoords = true,
      .coords = coords,
      .sampler_dim = GLSL_SAMPLER_DIM_2D,
   };
   nir_def *dst = &pco_emit_nir_smp(&b, &params)->def;
   nir_def *inv_a = nir_fsub_imm(&b, 1.0f, a);
   nir_def *src_rgb = nir_trim_vector(&b, src, 3);
   nir_def *s_rgb = rt->rgb_src_factor == PIPE_BLENDFACTOR_ONE ?
      src_rgb : nir_fmul(&b, src_rgb, a);
   nir_def *s_a = rt->alpha_src_factor == PIPE_BLENDFACTOR_ONE ?
      a : nir_fmul(&b, a, a);
   nir_def *dst_rgb = nir_trim_vector(&b, dst, 3);
   nir_def *out_rgb = nir_ffma(&b, dst_rgb, inv_a, s_rgb);
   nir_def *out_a = nir_ffma(&b, nir_channel(&b, dst, 3), inv_a, s_a);
   nir_def *blended = nir_fsat(&b, nir_vec4(&b, nir_channel(&b, out_rgb, 0),
                                                nir_channel(&b, out_rgb, 1),
                                                nir_channel(&b, out_rgb, 2), out_a));
   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);
   nir_def *result = nir_if_phi(&b, blended, src);
   nir_src_rewrite(&color_store->src[val_src], result);
   nir_progress(true, impl, nir_metadata_none);
   nir_shader_gather_info(frag, impl);
   return true;
}

static nir_shader *
native_build_phase1_blend_nir(void *mem_ctx, const nir_shader_compiler_options *options)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, options,
                                                  "native_phase1_blend");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = true;
   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                          glsl_vec4_type(), "phase0_color");
   in->data.location = VARYING_SLOT_VAR0;
   in->data.driver_location = 0;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color0");
   out->data.location = FRAG_RESULT_DATA0;
   out->data.driver_location = 0;

   nir_def *comps[4];
   for (unsigned c = 0; c < 4; c++) {
      comps[c] = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                .base = 0, .component = c,
                                .dest_type = nir_type_float32,
                                .io_semantics = {
                                   .location = VARYING_SLOT_VAR0,
                                   .num_slots = 1,
                                });
   }
   nir_store_output(&b, nir_vec(&b, comps, 4), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = FRAG_RESULT_DATA0,
                       .num_slots = 1,
                    });
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static unsigned
native_dual_phase_nir_cost(const nir_shader *frag)
{
   unsigned cost = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)frag);
   if (!exec_list_is_singular(&impl->body))
      cost += 16;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_tex) {
            cost += 16;
         } else if (instr->type == nir_instr_type_alu) {
            const nir_alu_instr *alu = nir_instr_as_alu(instr);
            switch (alu->op) {
            case nir_op_mov:
            case nir_op_vec2:
            case nir_op_vec3:
            case nir_op_vec4:
               break;
            case nir_op_fsin:
            case nir_op_fcos:
            case nir_op_frcp:
            case nir_op_frsq:
            case nir_op_fsqrt:
            case nir_op_fexp2:
            case nir_op_flog2:
            case nir_op_fpow:
               cost += 4;
               break;
            default:
               cost += 1;
               break;
            }
         }
      }
   }
   return cost;
}

static bool
native_can_dual_phase_msaa_blend(const nir_shader *frag,
                                 const struct pvr_native_color_layout *color,
                                 const struct pipe_blend_state *blend,
                                 unsigned color_slots,
                                 uint32_t fragment_ssbos,
                                 unsigned fragment_images)
{
   if (color->samples <= 1 || color_slots != 1 || color->tile_count != 0 ||
       color->sample_shading ||
       (color->sample_mask & BITFIELD_MASK(color->samples)) != BITFIELD_MASK(color->samples) ||
       !blend || blend->logicop_enable || blend->advanced_blend_func ||
       !blend->rt[0].blend_enable || blend->alpha_to_coverage || blend->alpha_to_one)
      return false;
   enum pipe_format fmt = color->formats[0];
   if (fmt == PIPE_FORMAT_NONE || util_format_is_pure_integer(fmt))
      return false;
   if (fragment_ssbos || fragment_images ||
       frag->info.writes_memory || frag->info.fs.uses_discard ||
       frag->info.fs.uses_sample_shading ||
       frag->info.fs.uses_fbfetch_output ||
       BITSET_TEST(frag->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID) ||
       BITSET_TEST(frag->info.system_values_read, SYSTEM_VALUE_SAMPLE_POS) ||
       BITSET_TEST(frag->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN))
      return false;
   if ((frag->info.outputs_written & ~BITFIELD64_BIT(FRAG_RESULT_DATA0)) ||
       !(frag->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DATA0)))
      return false;
   nir_foreach_shader_out_variable (var, frag) {
      if (var->data.index > 0)
         return false;
   }
   if (native_dual_phase_nir_cost(frag) < 20)
      return false;
   return true;
}

static bool native_compile_graphics(pco_ctx *ctx, const nir_shader *vertex,
                                 const nir_shader *geometry, const nir_shader *fragment,
                                 bool geometry_query, bool ordered_xfb, bool layered,
                                 bool depth_clamp, bool default_depth_range,
                             const enum pipe_format attributes[VERT_ATTRIB_MAX],
                             unsigned vertex_constant_dwords, unsigned fragment_constant_dwords,
                             const struct pipe_blend_state *blend,
                             const struct pvr_native_color_layout *color,
                             int texture_alpha, bool normalized_samples,
                             struct pvr_native_sampler_modes sampler_modes,
                             uint32_t single_level_filter,
                             const struct pvr_native_shadow_state *shadow,
                             bool clip_halfz, bool points, bool flip_point_coord, float fixed_point_size,
                             const struct pipe_poly_stipple *stipple,
                             const struct pvr_native_specialization *specialization,
                             bool preload_literals, bool promote_ubos,
                             void *mem_ctx, pco_shader **vs, pco_shader **gs, pco_shader **fs,
                             struct pvr_native_shader_resources *resources)
{
   *vs = *fs = NULL;
   if (gs)
      *gs = NULL;
   if (geometry && (!gs || geometry->info.stage != MESA_SHADER_GEOMETRY ||
       !geometry->info.gs.vertices_in ||
       geometry->info.gs.active_stream_mask & ~1 ||
       geometry->info.num_ssbos || geometry->info.num_images ||
       geometry->info.clip_distance_array_size + geometry->info.cull_distance_array_size > 8))
      return false;
   if (!vertex || !fragment || vertex_constant_dwords > PVR_NATIVE_VERTEX_DEFAULT_DWORDS ||
       fragment_constant_dwords > PVR_NATIVE_FRAGMENT_DEFAULT_DWORDS ||
       vertex->info.stage != MESA_SHADER_VERTEX || fragment->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   bool vertex_default_in_memory = vertex_constant_dwords > PVR_NATIVE_VERTEX_CONSTANT_DWORDS;
   bool fragment_default_in_memory = fragment_constant_dwords > PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS;
   if (vertex_default_in_memory)
      vertex_constant_dwords = 0;
   if (fragment_default_in_memory)
      fragment_constant_dwords = 0;

   pco_data v = {0}, g = {0}, f = {0};
   v.common.native_texture_fetch = g.common.native_texture_fetch = f.common.native_texture_fetch = true;
   v.common.robust_image_access = g.common.robust_image_access = f.common.robust_image_access = true;
   if (!geometry && !vertex->info.has_transform_feedback_varyings)
      v.vs.uniform_input_words = vertex_constant_dwords;
   memcpy(v.vs.attrib_formats, attributes, sizeof(v.vs.attrib_formats));
   f.fs.rasterization_samples = MAX2(color->samples, 1);
   f.fs.frag_coord_pixel_center = !color->sample_shading;
   f.fs.native_iterated_sampling = true;
   f.fs.allow_iterated_sampling = true;
   f.fs.z_replicate = ~0u;
   f.fs.static_state.alpha_to_coverage_known = true;
   f.fs.static_state.alpha_to_one_known = true;
   f.fs.static_state.sample_mask_known = true;
   f.fs.static_state.ignore_sample_mask_out = color->ignore_sample_mask_out;
   f.fs.static_state.sample_mask = color->samples > 1 ? color->sample_mask : UINT16_MAX;
   f.fs.f16_unorm8_outputs = color->f16_unorm8;
   if (blend && color->samples > 1)
      f.fs.uses.alpha_to_coverage = blend->alpha_to_coverage;
   const nir_lower_blend_channel replace = {PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO};
   if (blend) {
      f.fs.blend_opts.logicop_enable = blend->logicop_enable;
      f.fs.blend_opts.logicop_func = blend->logicop_func;
   }
   unsigned color_slots = 0;
   for (unsigned i = 0; i < PVR_NATIVE_COLOR_ATTACHMENTS; i++) {
      enum pipe_format format = color->formats[i];
      if (format == PIPE_FORMAT_NONE)
         continue;
      native_fragment_output(&f.fs, color, i);
      color_slots = i + 1;
      nir_lower_blend_rt *options = &f.fs.blend_opts.rt[i];
      *options = (nir_lower_blend_rt){
         .format = format, .rgb = replace, .alpha = replace, .colormask = 0xf, .fuse_src_alpha = true,
      };
      if (!blend)
         continue;
      const struct pipe_rt_blend_state *rt = &blend->rt[blend->independent_blend_enable ? i : 0];
      const bool noop = blend->logicop_enable && blend->logicop_func == PIPE_LOGICOP_NOOP;
      options->colormask = noop ? 0 : rt->colormask;
      if (i == 0 && blend->advanced_blend_func) {
         options->advanced_blend = true;
         options->blend_mode = blend->advanced_blend_func;
         options->src_premultiplied = true;
         options->dst_premultiplied = true;
         options->overlap = PIPE_BLEND_OVERLAP_UNCORRELATED;
      } else if (rt->blend_enable && !blend->logicop_enable) {
         options->rgb = (nir_lower_blend_channel){
            rt->rgb_func, rt->rgb_src_factor, rt->rgb_dst_factor,
         };
         options->alpha = (nir_lower_blend_channel){
            rt->alpha_func, rt->alpha_src_factor, rt->alpha_dst_factor,
         };
      }
   }

   void *scratch = ralloc_context(NULL);
   nir_shader *vert = nir_shader_clone(scratch, vertex);
   nir_shader *geom = geometry ? nir_shader_clone(scratch, geometry) : NULL;
   if (geom) {
      /* Only the last stage streams. */
      vert->xfb_info = NULL;
      vert->info.has_transform_feedback_varyings = false;
   }
   nir_shader_compiler_options geometry_options;
   if (geom) {
      /* Scalarize bounded indirect output arrays before they turn into
       * wide, loop-carried register arrays. */
      geometry_options = *geom->options;
      geometry_options.max_unroll_iterations = MAX2(32, geometry_options.max_unroll_iterations);
      geom->options = &geometry_options;
      nir_remove_dead_variables(geom, nir_var_uniform, NULL);
      nir_foreach_variable_with_modes(var, geom, nir_var_uniform) {
         ralloc_free(scratch);
         return false;
      }
   }
   nir_shader *raster = geom ? geom : vert;
   pco_data *output = geom ? &g : &v;
   v.vs.writes_uvs_inputs = v.vs.omit_default_point_size = geom != NULL;
   nir_shader *frag = nir_shader_clone(scratch, fragment);
   if (!geom && !layered && !stipple && !points && !ordered_xfb)
      native_link_affine_components(vert, frag);
   if (geom || (vert->info.outputs_written & VARYING_BIT_PRIMITIVE_ID))
      nir_lower_sysvals_to_varyings(frag, &(nir_lower_sysvals_to_varyings_options){.primitive_id = true});
   nir_variable *viewport = geom ? nir_find_variable_with_location(geom, nir_var_shader_out, VARYING_SLOT_VIEWPORT) : NULL;
   bool viewports = viewport != NULL;
   if (nir_shader_intrinsics_pass(frag, lower_fragment_layer, nir_metadata_control_flow, &viewports)) {
      nir_opt_dce(frag);
      nir_remove_dead_variables(frag, nir_var_shader_in, NULL);
   }
   if (geom) {
      if (viewport) {
         nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(frag)));
         nir_variable *input = nir_create_variable_with_location(frag, nir_var_shader_in,
                                                                VARYING_SLOT_VIEWPORT, viewport->type);
         input->data.interpolation = INTERP_MODE_FLAT;
         nir_def *index = nir_channel(&b, nir_load_var(&b, input), 0);
         index = nir_bcsel(&b, nir_ult_imm(&b, index, PIPE_MAX_VIEWPORTS), index, nir_imm_int(&b, 0));
         nir_discard_if(&b, nir_ine(&b, index, nir_ushr_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 16)));
      }
      nir_variable *layer = nir_find_variable_with_location(geom, nir_var_shader_out, VARYING_SLOT_LAYER);
      if (layer && layered) {
         nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(frag)));
         nir_variable *input = nir_create_variable_with_location(frag, nir_var_shader_in,
                                                                VARYING_SLOT_LAYER, layer->type);
         input->data.interpolation = INTERP_MODE_FLAT;
         nir_def *drawn = nir_load_preamble(&b, 1, 32, .base = 0);
         if (viewports)
            drawn = nir_iand_imm(&b, drawn, 0xffff);
         nir_discard_if(&b, nir_ine(&b, nir_channel(&b, nir_load_var(&b, input), 0), drawn));
      } else if (layer) {
         layer->data.mode = nir_var_shader_temp;
         layer->data.location = -1;
         nir_fixup_deref_modes(geom);
      }
   }
   if (depth_clamp)
      native_lower_depth_clamp(frag, f.fs.rasterization_samples);
   if (stipple)
      native_lower_polygon_stipple(frag, stipple);
   nir_remove_dead_variables(vert, nir_var_uniform, NULL);
   nir_remove_dead_variables(frag, nir_var_uniform, NULL);
   const nir_lower_tex_options gather_options = {.lower_tg4_offsets = true};
   nir_lower_tex(vert, &gather_options);
   nir_lower_tex(frag, &gather_options);
   native_lower_sampler_offsets(vert);
   native_lower_sampler_offsets(frag);
   struct pvr_native_texture_usage usage, arrays, gathers;
   if (!supported_resources(vert) || !supported_resources(frag) ||
       !native_textures(vert, &usage.vertex, &arrays.vertex, &gathers.vertex) ||
       !native_textures(frag, &usage.fragment, &arrays.fragment, &gathers.fragment)) {
      dump_failed_pair(vert, frag, vertex_constant_dwords, "resources");
      ralloc_free(scratch);
      return false;
   }
   pvr_native_lower_explicit_lod_crossover(vert, sampler_modes.lod_crossover.vertex & usage.vertex & ~arrays.vertex);
   pvr_native_lower_explicit_lod_crossover(frag, sampler_modes.lod_crossover.fragment & usage.fragment & ~arrays.fragment);
   if (shadow && shadow->scalar_rgb)
      NIR_PASS(_, frag, nir_shader_instructions_pass, native_fold_scalar_sample,
               nir_metadata_control_flow, (void *)&shadow->scalar_rgb);
   if (texture_alpha >= 0)
      NIR_PASS(_, frag, nir_shader_instructions_pass, native_fold_sample_alpha,
               nir_metadata_control_flow, &texture_alpha);
   if (single_level_filter)
      NIR_PASS(_, frag, nir_shader_instructions_pass, native_fold_texture_bias,
               nir_metadata_control_flow, &single_level_filter);
   struct native_shadow_ctx vert_shadow = {
      shadow ? shadow->vertex : NULL, &gathers.vertex,
   };
   struct native_shadow_ctx frag_shadow = {
      shadow ? shadow->fragment : NULL, &gathers.fragment,
   };
   NIR_PASS(_, vert, nir_shader_instructions_pass, native_lower_shadow,
            nir_metadata_control_flow, &vert_shadow);
   NIR_PASS(_, frag, nir_shader_instructions_pass, native_lower_shadow,
            nir_metadata_control_flow, &frag_shadow);
   if (!(vert->info.outputs_written & VARYING_BIT_POS)) {
      /* GLSL allows an undefined position. Supply a clipped vertex so that
       * the VDM can run shaders that only write images or buffers. */
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(vert)));
      nir_variable *position = nir_get_variable_with_location(vert, nir_var_shader_out,
                                                               VARYING_SLOT_POS, glsl_vec4_type());
      nir_store_var(&b, position, nir_imm_vec4(&b, 2.0f, 0.0f, 0.0f, 1.0f), 0xf);
      vert->info.outputs_written |= VARYING_BIT_POS;
   }
   if (geom && !(geom->info.outputs_written & VARYING_BIT_POS)) {
      /* Emit a clipped position when the GS defines only stream outputs. */
      nir_function_impl *impl = nir_shader_get_entrypoint(geom);
      nir_variable *position = nir_get_variable_with_location(geom, nir_var_shader_out,
                                                               VARYING_SLOT_POS, glsl_vec4_type());
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_emit_vertex)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_store_var(&b, position, nir_imm_vec4(&b, 2.0f, 0.0f, 0.0f, 1.0f), 0xf);
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
      geom->info.outputs_written |= VARYING_BIT_POS;
   }
   if (!geom && default_depth_range && !depth_clamp)
      native_fold_clip_zw_ratio(vert, frag, clip_halfz);
   if (!clip_halfz) {
      if (!native_xfb_position(raster)) {
         ralloc_free(scratch);
         return false;
      }
      nir_lower_clip_halfz(raster);
   }
   if (color->samples <= 1)
      nir_lower_single_sampled(frag, &(nir_lower_single_sampled_options){0});
   nir_lower_fragcolor(frag, color_slots);
   nir_foreach_shader_out_variable(var, frag)
      if (var->data.location >= FRAG_RESULT_DATA0)
         var->data.driver_location = 0;
   nir_shader_gather_info(frag, nir_shader_get_entrypoint(frag));
   /* The generated RGBA source-over epilogue checks pixel overlap on
    * both the tile read and its final write. Independent covered lanes may
    * share an execution group when no shader operation requires helpers. */
   if (color_slots == 1 && color->samples <= 1 && blend && !blend->logicop_enable &&
       !blend->advanced_blend_func && !frag->info.fs.uses_fbfetch_output &&
       !frag->info.fs.uses_discard && !frag->info.writes_memory) {
      const nir_lower_blend_rt *rt = &f.fs.blend_opts.rt[0];
      bool rgba8 = rt->format == PIPE_FORMAT_R8G8B8A8_UNORM || rt->format == PIPE_FORMAT_B8G8R8A8_UNORM;
      bool src_over_rgb = rt->rgb.func == PIPE_BLEND_ADD &&
         (rt->rgb.src_factor == PIPE_BLENDFACTOR_SRC_ALPHA ||
          rt->rgb.src_factor == PIPE_BLENDFACTOR_ONE) &&
         (rt->rgb.dst_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA ||
          rt->rgb.dst_factor == PIPE_BLENDFACTOR_ONE);
      bool src_over_alpha = rt->alpha.func == PIPE_BLEND_ADD &&
         (((rt->alpha.src_factor == PIPE_BLENDFACTOR_SRC_ALPHA ||
            rt->alpha.src_factor == PIPE_BLENDFACTOR_ONE) &&
           (rt->alpha.dst_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA ||
            rt->alpha.dst_factor == PIPE_BLENDFACTOR_ONE)) ||
          (rt->alpha.src_factor == PIPE_BLENDFACTOR_ZERO &&
           rt->alpha.dst_factor == PIPE_BLENDFACTOR_ONE));
      f.fs.native_checked_rgba_blend = rgba8 && rt->colormask == 0xf && blend->rt[0].blend_enable &&
         src_over_rgb && src_over_alpha;
   }
   f.fs.native_pixel_merge_safe = native_pixel_merge_safe(frag);
   native_lower_64bit_ubo(vert);
   native_lower_64bit_ubo(frag);
   if (vertex_constant_dwords || vert->info.num_ubos)
      nir_opt_constant_folding(vert);
   if (fragment_constant_dwords || frag->info.num_ubos)
      nir_opt_constant_folding(frag);
   native_lower_indexed_default_ubos(vert, vertex_constant_dwords, vertex_default_in_memory);
   native_lower_indexed_default_ubos(frag, fragment_constant_dwords, fragment_default_in_memory);
   if (!geom && !vert->info.has_transform_feedback_varyings && promote_ubos &&
       !fragment_default_in_memory &&
       !vert->info.float_controls_execution_mode &&
       !frag->info.float_controls_execution_mode) {
      bool frag_fp_ok = true;
      if (nir_shader_alu_pass(frag, native_fold_div_sub_same_denom_instr,
                              nir_metadata_control_flow, &frag_fp_ok)) {
         nir_opt_cse(frag);
         nir_opt_dce(frag);
      }
      unsigned vs_budget = MIN2(PVR_NATIVE_UBO_PROMOTE_MAX_DWORDS,
                                PVR_NATIVE_VERTEX_CONSTANT_DWORDS - vertex_constant_dwords);
      native_hoist_fs_flat_to_vs(vert, frag, vs_budget, fragment_constant_dwords);
   }
   struct pvr_native_ubo_promote vertex_promote = {0}, fragment_promote = {0};
   if (promote_ubos) {
      unsigned vs_budget = MIN2(PVR_NATIVE_UBO_PROMOTE_MAX_DWORDS,
                                PVR_NATIVE_VERTEX_CONSTANT_DWORDS - vertex_constant_dwords);
      unsigned fs_budget = MIN2(PVR_NATIVE_UBO_PROMOTE_MAX_DWORDS,
                                PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS - fragment_constant_dwords);
      native_plan_ubo_promote(vert, vs_budget, &vertex_promote);
      native_plan_ubo_promote(frag, fs_budget, &fragment_promote);
   }
   const unsigned vertex_inline_dwords = vertex_constant_dwords + vertex_promote.total_dwords;
   const unsigned fragment_inline_dwords = fragment_constant_dwords + fragment_promote.total_dwords;
   if (!geometry && !vertex->info.has_transform_feedback_varyings)
      v.vs.uniform_input_words = vertex_inline_dwords;
   uint32_t vertex_ubos = native_ubo_mask(vert, vertex_default_in_memory, &vertex_promote);
   uint32_t fragment_ubos = native_ubo_mask(frag, fragment_default_in_memory, &fragment_promote);
   if (vertex_ubos == UINT32_MAX || fragment_ubos == UINT32_MAX) {
      dump_failed_pair(vert, frag, vertex_constant_dwords + fragment_constant_dwords, "UBO bindings");
      ralloc_free(scratch);
      return false;
   }
   unsigned vertex_ubo_base = usage.vertex ?
      align(vertex_inline_dwords, 4) + util_last_bit(usage.vertex) * PVR_NATIVE_TEXTURE_STATE_DWORDS :
      vertex_inline_dwords;
   struct native_constants vs_constants = {.dwords = vertex_constant_dwords, .valid = true,
                                          .default_in_memory = vertex_default_in_memory,
                                          .promote_base = vertex_constant_dwords,
                                          .ubo_base = vertex_ubo_base, .ubos = vertex_ubos,
                                          .specialized = specialization ? &specialization->vertex : NULL,
                                          .promote = vertex_promote.range_count ? &vertex_promote : NULL};
   unsigned fragment_base = pvr_native_fragment_constant_base(util_last_bit(usage.fragment));
   struct native_constants fs_constants = {.dwords = fragment_constant_dwords,
                                          .base = fragment_base, .valid = true,
                                          .default_in_memory = fragment_default_in_memory,
                                          .promote_base = fragment_base + fragment_constant_dwords,
                                          .ubo_base = fragment_base + fragment_inline_dwords,
                                          .ubos = fragment_ubos,
                                          .specialized = specialization ? &specialization->fragment : NULL,
                                          .promote = fragment_promote.range_count ? &fragment_promote : NULL};
   nir_shader_intrinsics_pass(vert, lower_constants, nir_metadata_none, &vs_constants);
   nir_shader_intrinsics_pass(frag, lower_constants, nir_metadata_none, &fs_constants);
   v.common.shareds = vertex_inline_dwords;
   if (!vs_constants.valid || !fs_constants.valid) {
      dump_failed_pair(vert, frag, vertex_constant_dwords + fragment_constant_dwords, "constant offsets");
      ralloc_free(scratch);
      return false;
   }
   if (ordered_xfb) {
      native_expand_xfb_triangles(geom);
      geom->info.gs.vertices_out = pvr_native_xfb_triangle_vertices(geom);
   }
   bool vert_default_fp = !vert->info.float_controls_execution_mode;
   bool frag_default_fp = !frag->info.float_controls_execution_mode;
   if (nir_shader_alu_pass(vert, native_fold_bounded_sqrt_square_instr,
                           nir_metadata_control_flow, &vert_default_fp)) {
      nir_opt_algebraic(vert);
      nir_opt_dce(vert);
   }
   if (nir_shader_alu_pass(frag, native_fold_bounded_sqrt_square_instr,
                           nir_metadata_control_flow, &frag_default_fp)) {
      nir_opt_algebraic(frag);
      nir_opt_dce(frag);
   }
   pco_preprocess_nir(ctx, vert);
   if (nir_shader_alu_pass(vert, native_fold_bounded_sqrt_square_instr,
                           nir_metadata_control_flow, &vert_default_fp))
      nir_opt_dce(vert);
   if (native_opt_fold_int_fract(vert, vert_default_fp)) {
      nir_opt_copy_prop(vert);
      nir_opt_dce(vert);
   }
   if (native_opt_idempotent_normalize(vert, vert_default_fp)) {
      nir_opt_copy_prop(vert);
      nir_opt_dce(vert);
   }
   if (native_opt_factor_normalized_dots(vert, vert_default_fp)) {
      nir_opt_cse(vert);
      nir_opt_dce(vert);
   }
   if (native_opt_dot_subsum_share(vert, vert_default_fp)) {
      nir_opt_cse(vert);
      nir_opt_dce(vert);
   }
   if (native_opt_small_int_pow(vert, vert_default_fp))
      nir_opt_dce(vert);
   native_opt_sfu_and_algebraic(vert, vert_default_fp);
   if (geom)
      pco_preprocess_nir(ctx, geom);
   pco_preprocess_nir(ctx, frag);
   if (nir_shader_alu_pass(frag, native_fold_bounded_sqrt_square_instr,
                           nir_metadata_control_flow, &frag_default_fp))
      nir_opt_dce(frag);
   if (native_opt_fold_int_fract(frag, frag_default_fp)) {
      nir_opt_copy_prop(frag);
      nir_opt_dce(frag);
   }
   native_opt_sphere_decode_normal(frag, frag_default_fp);
   native_opt_normalize_subvec(frag, frag_default_fp);
   native_opt_unit_ortho_normalize(frag, frag_default_fp);
   if (native_opt_idempotent_normalize(frag, frag_default_fp)) {
      nir_opt_copy_prop(frag);
      nir_opt_dce(frag);
   }
   if (native_strip_inner_normalize(frag, frag_default_fp))
      nir_opt_dce(frag);
   if (nir_shader_alu_pass(frag, native_fold_normalized_dot_instr,
                           nir_metadata_control_flow, &frag_default_fp))
      nir_opt_dce(frag);
   native_opt_ray_squared_distances(frag, frag_default_fp);
   if (native_opt_fold_neg_add(frag)) {
      nir_opt_cse(frag);
      nir_opt_dce(frag);
   }
   if (native_opt_dot_linear_reuse(frag, frag_default_fp)) {
      nir_opt_cse(frag);
      nir_opt_dce(frag);
   }
   if (native_opt_factor_normalized_dots(frag, frag_default_fp)) {
      nir_opt_cse(frag);
      nir_opt_dce(frag);
   }
   if (native_opt_dot_subsum_share(frag, frag_default_fp)) {
      nir_opt_cse(frag);
      nir_opt_dce(frag);
   }
   if (native_opt_small_int_pow(frag, frag_default_fp))
      nir_opt_dce(frag);
   native_opt_sfu_and_algebraic(frag, frag_default_fp);
   if (native_opt_normalize_subvec(frag, frag_default_fp) ||
       native_opt_unit_ortho_normalize(frag, frag_default_fp))
      native_opt_sfu_and_algebraic(frag, frag_default_fp);
   {
      bool unorm_color0 = color_slots == 1 && !frag->info.fs.uses_fbfetch_output &&
         (!blend || !blend->rt[0].blend_enable) &&
         pvr_native_format_supports_f16_unorm8(color->formats[0]) &&
         !util_format_is_srgb(color->formats[0]);
      if (native_opt_saturated_const_one(frag, frag_default_fp, unorm_color0)) {
         nir_opt_copy_prop(frag);
         nir_opt_dce(frag);
      }
   }
   native_sink_branch_only_alu(frag);
   if (flip_point_coord)
      nir_shader_intrinsics_pass(frag, native_flip_point_coord, nir_metadata_control_flow, NULL);
   f.fs.native_packed_color_blend =
      color_slots == 1 && color->samples <= 1 && blend &&
      !blend->logicop_enable && !blend->advanced_blend_func && blend->rt[0].blend_enable &&
      native_direct_color_blend(frag, &f.fs.blend_opts.rt[0], normalized_samples);
   if (!f.fs.native_packed_color_blend && color_slots == 1 && color->samples <= 1 &&
       !color->f16_unorm8 && blend && !blend->logicop_enable && !blend->advanced_blend_func &&
       !blend->alpha_to_coverage && !blend->alpha_to_one && blend->rt[0].blend_enable &&
       !frag->info.fs.uses_fbfetch_output && !frag->info.fs.uses_discard &&
       !frag->info.writes_memory && !frag->info.float_controls_execution_mode) {
      const nir_lower_blend_rt *rt = &f.fs.blend_opts.rt[0];
      bool rgba8_or_x8 = rt->format == PIPE_FORMAT_R8G8B8A8_UNORM ||
                         rt->format == PIPE_FORMAT_B8G8R8A8_UNORM ||
                         rt->format == PIPE_FORMAT_R8G8B8X8_UNORM ||
                         rt->format == PIPE_FORMAT_B8G8R8X8_UNORM;
      bool alpha_preserves_opaque =
         rt->alpha.func == PIPE_BLEND_ADD &&
         ((rt->alpha.src_factor == PIPE_BLENDFACTOR_ONE &&
           (rt->alpha.dst_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA ||
            rt->alpha.dst_factor == PIPE_BLENDFACTOR_ONE)) ||
          (rt->alpha.dst_factor == PIPE_BLENDFACTOR_ONE &&
           (rt->alpha.src_factor == PIPE_BLENDFACTOR_ZERO ||
            rt->alpha.src_factor == PIPE_BLENDFACTOR_SRC_ALPHA ||
            rt->alpha.src_factor == PIPE_BLENDFACTOR_DST_ALPHA ||
            rt->alpha.src_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA)) ||
          (rt->alpha.src_factor == PIPE_BLENDFACTOR_DST_ALPHA &&
           rt->alpha.dst_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA));
      bool alpha_kept =
         (rt->alpha.func == PIPE_BLEND_ADD &&
          rt->alpha.src_factor == PIPE_BLENDFACTOR_ZERO &&
          rt->alpha.dst_factor == PIPE_BLENDFACTOR_ONE) ||
         !util_format_has_alpha(rt->format) ||
         (color->dst_alpha_opaque && alpha_preserves_opaque);
      if (rgba8_or_x8 && rt->colormask == 0xf && alpha_kept &&
          rt->rgb.func == PIPE_BLEND_ADD &&
          rt->rgb.src_factor == PIPE_BLENDFACTOR_SRC_ALPHA &&
          rt->rgb.dst_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA) {
         f.fs.packed_u8_blend = PCO_PACKED_U8_BLEND_SRC_ALPHA;
      }
   }
   if (points && !(raster->info.outputs_written & VARYING_BIT_PSIZ)) {
      /* The VDM point layout always includes the point size. */
      nir_function_impl *impl = nir_shader_get_entrypoint(raster);
      nir_builder b = nir_builder_at(nir_after_impl(impl));
      nir_variable *size = nir_create_variable_with_location(raster, nir_var_shader_out,
                                                             VARYING_SLOT_PSIZ, glsl_float_type());
      if (geom) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_emit_vertex) {
                  b.cursor = nir_before_instr(instr);
                  nir_store_var(&b, size, nir_imm_float(&b, 1.0f), 1);
               }
            }
         }
         nir_progress(true, impl, nir_metadata_control_flow);
      } else {
         nir_store_var(&b, size, nir_imm_float(&b, 1.0f), 1);
      }
      raster->info.outputs_written |= VARYING_BIT_PSIZ;
   }
   if (geom)
      pco_link_nir(ctx, vert, geom, &v, &g);
   if (!geom && !vert->info.has_transform_feedback_varyings && specialization && specialization->varyings) {
      nir_function_impl *impl = nir_shader_get_entrypoint(vert);
      nir_index_ssa_defs(impl);
      struct native_varying_state state = { .constants = specialization->varyings };
      if (impl->ssa_alloc <= 32768) {
         state.cache = rzalloc_size(scratch, impl->ssa_alloc * sizeof(*state.cache));
         if (state.cache)
            state.defs = impl->ssa_alloc;
      }
      nir_function_intrinsics_pass(impl, native_specialize_varying_store, nir_metadata_control_flow, &state);
   }
   pco_link_nir(ctx, raster, frag, output, &f);
   const uint64_t legacy = VARYING_BITS_COLOR | VARYING_BIT_FOGC | VARYING_BITS_TEX_ANY;
   nir_shader_gather_info(raster, nir_shader_get_entrypoint(raster));
   uint64_t unwritten = legacy & ~raster->info.outputs_written;
   if (nir_shader_intrinsics_pass(frag, lower_unwritten_legacy_input, nir_metadata_control_flow, &unwritten)) {
      nir_opt_dce(frag);
      nir_remove_dead_variables(frag, nir_var_shader_in, NULL);
   }
   pco_rev_link_nir(ctx, raster, frag);
   if (native_opt_dot_linear_reuse(frag, frag_default_fp)) {
      nir_opt_cse(frag);
      nir_opt_dce(frag);
   }
   if (native_opt_factor_normalized_dots(frag, frag_default_fp)) {
      nir_opt_cse(frag);
      nir_opt_dce(frag);
   }
   if (native_opt_dot_subsum_share(frag, frag_default_fp)) {
      nir_opt_cse(frag);
      nir_opt_dce(frag);
   }
   if (usage.vertex) {
      NIR_PASS(_, vert, nir_lower_tex, &(nir_lower_tex_options){.lower_invalid_implicit_lod = true});
   }
   /* Implicit samples in the vertex shader only have an explicit LOD now. */
   native_mark_zero_lod_bias(vert, sampler_modes.lod_bias.vertex);
   native_mark_zero_lod_bias(frag, sampler_modes.lod_bias.fragment);
   const unsigned vertex_array_base =
      vertex_ubo_base + util_bitcount(vertex_ubos) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
   const unsigned fragment_array_base = fragment_base + fragment_inline_dwords +
      util_bitcount(fragment_ubos) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
   const unsigned vertex_gather_base = align(vertex_array_base + util_bitcount(arrays.vertex), 4);
   const unsigned fragment_gather_base = align(fragment_array_base + util_bitcount(arrays.fragment), 4);
   const unsigned vertex_end = gathers.vertex ?
      vertex_gather_base + util_bitcount(gathers.vertex) * PVR_NATIVE_SAMPLER_STATE_DWORDS :
      vertex_array_base + util_bitcount(arrays.vertex);
   const unsigned fragment_end = gathers.fragment ?
      fragment_gather_base + util_bitcount(gathers.fragment) * PVR_NATIVE_SAMPLER_STATE_DWORDS :
      fragment_array_base + util_bitcount(arrays.fragment);
   bool vertex_ssbos = vert->info.num_ssbos != 0;
   bool fragment_ssbos = frag->info.num_ssbos != 0;
   bool vertex_images = vert->info.num_images != 0;
   bool fragment_images = frag->info.num_images != 0;
   uint32_t vertex_image_locations[PVR_NATIVE_IMAGES], fragment_image_locations[PVR_NATIVE_IMAGES];
   memset(vertex_image_locations, 0xff, sizeof(vertex_image_locations));
   memset(fragment_image_locations, 0xff, sizeof(fragment_image_locations));
   if (vertex_ssbos || vertex_images)
      v.common.shareds = vertex_end;
   if (fragment_ssbos || fragment_images)
      f.common.shareds = fragment_end;
   if (!native_setup_graphics_resources(vert, &v, vertex_image_locations) ||
       !native_setup_graphics_resources(frag, &f, fragment_image_locations)) {
      dump_failed_pair(vert, frag, vertex_constant_dwords + fragment_constant_dwords, "shader buffer bindings");
      ralloc_free(scratch);
      return false;
   }
   pco_lower_nir(ctx, vert, &v);
   if (v.vs.xfb_info)
      ralloc_steal(scratch, v.vs.xfb_info);
   if (!vertex_ssbos && !vertex_images)
      v.common.shareds = vertex_end;
   native_setup_point_sampler(&v);
   unsigned vertex_image_end = vertex_images ? v.common.shareds : 0;
   /* The VS spill descriptor precedes any GS common-store data. */
   reserve(&v.common.spill_info, &v.common.shareds, PVR_NATIVE_SPILL_DWORDS);
   if (vert->scratch_size)
      reserve(&v.common.scratch_info, &v.common.shareds, PVR_NATIVE_SPILL_DWORDS);
   uint32_t geometry_ubos = 0, geometry_textures = 0, geometry_arrays = 0, geometry_gathers = 0;
   unsigned geometry_texture_base = 0, geometry_array_base = 0, geometry_gather_base = 0;
   bool geometry_segmented = false;
   bool geometry_alone = false;
   bool geometry_instanced = false;
   bool bounded_geometry_replay = false;
   if (geom) {
      geometry_instanced = geom->info.gs.invocations > 1;
      const unsigned geometry_limit = pvr_native_geometry_vertex_limit(geometry);
      geometry_segmented = geom->info.gs.vertices_out > geometry_limit;
      const bool triangle_strip = geom->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP;
      const bool align_strip = triangle_strip && geom->info.gs.uses_end_primitive;
      const unsigned chunk = pvr_native_geometry_segment_vertices(geometry, geometry_limit);
      /* A strip cut can shift the selected triangle window by one vertex. */
      const unsigned segment_vertices = align_strip && chunk + 1 > geometry_limit ? chunk - 2 : chunk;
      if ((geometry_segmented && (segment_vertices < nir_verts_in_output_prim(geom) ||
                                  pvr_native_stores(geom))) ||
          ((geometry_segmented || geometry_instanced) && vert->info.writes_memory)) {
         ralloc_free(scratch);
         return false;
      }
      nir_lower_tex(geom, &gather_options);
      native_lower_sampler_offsets(geom);
      if (!native_textures(geom, &geometry_textures, &geometry_arrays, &geometry_gathers)) {
         ralloc_free(scratch);
         return false;
      }
      struct native_shadow_ctx geom_shadow = {
         shadow ? shadow->geometry : NULL, &geometry_gathers,
      };
      nir_shader_instructions_pass(geom, native_lower_shadow, nir_metadata_control_flow,
                                   &geom_shadow);
      nir_lower_tex(geom, &(nir_lower_tex_options){.lower_invalid_implicit_lod = true});
      nir_opt_constant_folding(geom);
      geometry_ubos = native_ubo_mask(geom, true, NULL);
      if (geometry_ubos == UINT32_MAX) {
         ralloc_free(scratch);
         return false;
      }
      /* The VS and GS share a common store. Reserve a disjoint range for
       * GS descriptors after the VS data and any preloaded constants.
       */
      unsigned gs_base = v.common.shareds;
      gs_base += PCO_DEFAULT_LITERAL_DWORDS;
      geometry_texture_base = align(gs_base, 4);
      geometry_array_base = geometry_texture_base +
         util_last_bit(geometry_textures) * PVR_NATIVE_TEXTURE_STATE_DWORDS;
      geometry_gather_base = align(geometry_array_base + util_bitcount(geometry_arrays), 4);
      unsigned descriptor_base = gs_base;
      if (geometry_textures)
         descriptor_base = geometry_gathers ?
            geometry_gather_base + util_bitcount(geometry_gathers) * PVR_NATIVE_SAMPLER_STATE_DWORDS :
            geometry_array_base + util_bitcount(geometry_arrays);
      struct native_constants gs_constants = {
         .ubo_base = descriptor_base, .ubos = geometry_ubos,
         .valid = true, .default_in_memory = true,
      };
      native_lower_64bit_ubo(geom);
      nir_shader_intrinsics_pass(geom, lower_constants, nir_metadata_none, &gs_constants);
      if (!gs_constants.valid) {
         ralloc_free(scratch);
         return false;
      }
      unsigned next_word = descriptor_base + util_bitcount(geometry_ubos) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
      unsigned primitive_base_word = geometry_segmented || geometry_instanced ? next_word++ : UINT_MAX;
      unsigned invocation_word = geometry_instanced ? next_word++ : UINT_MAX;
      unsigned first_vertex_word = geometry_segmented ? next_word++ : UINT_MAX;
      unsigned query_word = geometry_query ? next_word : UINT_MAX;
      if (geometry_query)
         next_word += 2;
      g.common.shareds = next_word;
      reserve(&g.common.spill_info, &g.common.shareds, PVR_NATIVE_SPILL_DWORDS);
      pco_lower_nir(ctx, geom, &g);
      if (geometry_textures) {
         struct native_texture_layout layout = {
            .base = geometry_texture_base, .array_base = geometry_array_base,
            .gather_base = geometry_gather_base, .arrays = geometry_arrays, .gathers = geometry_gathers,
         };
         nir_shader_intrinsics_pass(geom, lower_texture_state, nir_metadata_control_flow, &layout);
      }
      if (!setup_geometry_io(vert, geom, &v, &g, primitive_base_word, invocation_word)) {
         ralloc_free(scratch);
         return false;
      }
      /* Two invocations run as a pair. When one of them skips a vertex, the
       * other one loses what it writes: each gets a task of its own. */
      geometry_alone = native_gs_emits_on_condition(&nir_shader_get_entrypoint(geom)->body, false);
      if (geometry_query) {
         nir_lower_gs_intrinsics(geom, nir_lower_gs_intrinsics_count_vertices_per_primitive);
         nir_function_impl *impl = nir_shader_get_entrypoint(geom);
         struct native_geometry_query query = {
            .primitives = nir_local_variable_create(impl, glsl_uint_type(), "generated_primitives"),
            .shared_word = query_word,
            .first_word = first_vertex_word,
            .vertices_per_primitive = geom->info.gs.output_primitive == MESA_PRIM_POINTS ? 1 :
                                      geom->info.gs.output_primitive == MESA_PRIM_LINE_STRIP ? 2 : 3,
         };
         nir_builder b = nir_builder_at(nir_before_impl(impl));
         nir_store_var(&b, query.primitives, nir_imm_int(&b, 0), 1);
         nir_shader_intrinsics_pass(geom, lower_geometry_query, nir_metadata_none, &query);
      }
      if (geometry_segmented) {
         const struct native_geometry_segment segment = {
            .first_word = first_vertex_word,
            .vertices = segment_vertices,
            .align_triangle_strip = align_strip,
         };
         nir_lower_gs_intrinsics(geom, align_strip ? nir_lower_gs_intrinsics_count_vertices_per_primitive : 0);
         nir_shader_intrinsics_pass(geom, lower_geometry_segment, nir_metadata_none, (void *)&segment);
      }
      if (geometry_segmented || geometry_instanced)
         bounded_geometry_replay = native_bounded_geometry_loops(geom);
      pco_postprocess_nir(ctx, geom, &g);
      if (v.vs.vtxouts >= 32)
         native_rematerialize_geometry_inputs(geom);
      if (g.common.scratch)
         reserve(&g.common.scratch_info, &g.common.shareds, PVR_NATIVE_SPILL_DWORDS);
   }
   if (frag->info.fs.uses_discard) {
      nir_opt_peephole_select_options demote_peep = {
         .limit = 0,
         .discard_ok = true,
      };
      NIR_PASS(_, frag, nir_opt_peephole_select, &demote_peep);
      NIR_PASS(_, frag, native_guard_early_discard, single_level_filter);
   }
   bool bg_blend_lowered = false;
   if (color->bg_blend_opaque && texture_alpha != 1 && color_slots == 1 && color->samples <= 1 &&
       !color->tile_count && !fragment_ssbos && !fragment_images &&
       blend && !blend->logicop_enable && !blend->advanced_blend_func &&
       blend->rt[0].blend_enable && !blend->alpha_to_coverage && !blend->alpha_to_one &&
       native_lower_bg_blend_opaque(frag, &blend->rt[0], color->formats[0])) {
      bg_blend_lowered = true;
      f.fs.blend_opts.rt[0].rgb = replace;
      f.fs.blend_opts.rt[0].alpha = replace;
      f.fs.blend_opts.rt[0].colormask = 0xf;
      f.fs.packed_u8_blend = PCO_PACKED_U8_BLEND_NONE;
      f.fs.native_packed_color_blend = false;
   }
   nir_shader *phase1_nir = NULL;
   pco_data f1 = {0};
   if (!bg_blend_lowered &&
       native_can_dual_phase_msaa_blend(frag, color, blend, color_slots,
                                        fragment_ssbos, fragment_images)) {
      f1 = (pco_data){
         .fs = {
            .blend_opts = f.fs.blend_opts,
            .allow_iterated_sampling = true,
            .f16_unorm8_outputs = f.fs.f16_unorm8_outputs,
            .is_phase1_blend = true,
            .phase1_commontmp = 4,
            .rasterization_samples = f.fs.rasterization_samples,
            .z_replicate = ~0u,
            .static_state = f.fs.static_state,
         },
      };
      f1.fs.output_formats[FRAG_RESULT_DATA0] = f.fs.output_formats[FRAG_RESULT_DATA0];
      f1.fs.outputs[FRAG_RESULT_DATA0] = f.fs.outputs[FRAG_RESULT_DATA0];

      /* Phase 0 runs at instance rate without blending, emitting raw vec4
       * output to r0..r3 and transitioning via PHAS.IMM to phase 1. */
      f.fs.dual_phase_blend = true;
      f.fs.uses.phase_change = true;
      f.fs.uses.olchk_skip = true;
      f.fs.phase1_commontmp = 4;
      f.fs.blend_opts.rt[0].rgb = replace;
      f.fs.blend_opts.rt[0].alpha = replace;
      f.fs.blend_opts.rt[0].colormask = 0xf;
      f.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0, .count = 4 };

      phase1_nir = native_build_phase1_blend_nir(scratch, frag->options);
      pco_lower_nir(ctx, phase1_nir, &f1);
      pco_postprocess_nir(ctx, phase1_nir, &f1);
      nir_shader_intrinsics_pass(phase1_nir, native_color_output_base,
                                 nir_metadata_control_flow, NULL);
   }
   pco_lower_nir(ctx, frag, &f);
   native_setup_point_sampler(&f);
   unsigned fragment_image_end = fragment_images ? f.common.shareds : 0;
   if (!points || fixed_point_size > 0.0f)
      nir_shader_intrinsics_pass(raster, lower_native_point_size, nir_metadata_control_flow,
                                 points ? &fixed_point_size : NULL);
   if (!points) {
      nir_foreach_shader_out_variable_safe(var, raster) {
         if (var->data.location == VARYING_SLOT_PSIZ)
            exec_node_remove(&var->node);
      }
   }
   if (usage.vertex) {
      unsigned vertex_texture_base = align(vertex_inline_dwords, 4);
      struct native_texture_layout layout = {
         .base = vertex_texture_base, .arrays = arrays.vertex,
         .array_base = vertex_array_base, .gather_base = vertex_gather_base, .gathers = gathers.vertex,
      };
      nir_shader_intrinsics_pass(vert, lower_texture_state, nir_metadata_control_flow, &layout);
   }
   if (usage.fragment) {
      nir_opt_copy_prop(frag);
      if (normalized_samples) {
         if (specialization &&
             nir_shader_intrinsics_pass(frag, native_bound_normalized_sample,
                                        nir_metadata_control_flow, NULL)) {
            bool progress;
            do {
               progress = false;
               NIR_PASS(progress, frag, nir_opt_algebraic);
               NIR_PASS(progress, frag, nir_opt_constant_folding);
               NIR_PASS(progress, frag, nir_opt_copy_prop);
            } while (progress);
         }
         if (specialization) {
            bool fsign_progress;
            do {
               fsign_progress = false;
               NIR_PASS(fsign_progress, frag, nir_shader_alu_pass, native_fold_nonneg_fsign,
                        nir_metadata_control_flow, NULL);
               if (fsign_progress)
                  nir_opt_copy_prop(frag);
            } while (fsign_progress);
            NIR_PASS(_, frag, nir_shader_alu_pass, native_fold_sample_zero_guard,
                     nir_metadata_control_flow, NULL);
            nir_opt_copy_prop(frag);
            NIR_PASS(_, frag, native_fuse_piecewise_powers, f.fs.f16_unorm8_outputs);
            NIR_PASS(_, frag, native_fold_inverse_power_roundtrips);
         }
         NIR_PASS(_, frag, nir_shader_alu_pass, native_drop_sample_saturation,
                  nir_metadata_control_flow, NULL);
      }
      nir_opt_dce(frag);
      nir_shader_intrinsics_pass(frag, native_trim_sample, nir_metadata_control_flow, NULL);
      struct native_texture_layout layout = {
         .base = PVR_NATIVE_TEXTURE_SHARED, .arrays = arrays.fragment,
         .array_base = fragment_array_base, .gather_base = fragment_gather_base, .gathers = gathers.fragment,
      };
      nir_shader_intrinsics_pass(frag, lower_texture_state, nir_metadata_control_flow, &layout);
      nir_opt_dce(frag);
   }
   NIR_PASS(_, frag, native_sink_lazy_mix_operands);
   pco_postprocess_nir(ctx, vert, &v);
   if (specialization && specialization->mesh_inputs &&
       nir_shader_intrinsics_pass(vert, native_replace_fixed_fetch, nir_metadata_control_flow,
                                  (void *)specialization->mesh_inputs)) {
      nir_opt_copy_prop(vert);
      nir_opt_dce(vert);
   }
   nir_shader *alternative = NULL;
   pco_postprocess_nir_with_alternative(ctx, frag, &f,
                                        usage.fragment ? &alternative : NULL);
   nir_shader_intrinsics_pass(frag, native_color_output_base, nir_metadata_control_flow, NULL);
   if (geom)
      geom->options = geometry->options;
   if (setup_io(vert, raster, frag, &v, output, &f)) {
      if (geom)
         v.common.vtxins++;
      if (!fragment_ssbos && !fragment_images) {
         /* The pixel program always transfers at least one shared word. */
         f.common.shareds = usage.fragment || fragment_inline_dwords || fragment_ubos ?
            fragment_end : (depth_clamp ? 3 : 1);
      }
      if (BITSET_TEST(frag->info.system_values_read, SYSTEM_VALUE_FRONT_FACE))
         reserve(&f.common.sys_vals[SYSTEM_VALUE_FRONT_FACE], &f.common.shareds, 1);
      if (phase1_nir)
         f.fs.blend_consts_needed |= f1.fs.blend_consts_needed;
      if (f.fs.blend_consts_needed)
         reserve(&f.fs.blend_consts, &f.common.shareds, PVR_NATIVE_BLEND_CONSTANT_DWORDS);
      if (f.fs.dual_phase_blend)
         reserve(&f.fs.phase1_addr, &f.common.shareds, 1);
      if (bg_blend_lowered) {
         f.common.shareds = ALIGN_POT(f.common.shareds, 4);
         reserve(&f.fs.bg_blend_tex, &f.common.shareds, PVR_NATIVE_TEXTURE_STATE_DWORDS);
         nir_shader_intrinsics_pass(frag, native_patch_bg_blend_preamble,
                                    nir_metadata_control_flow, &f.fs.bg_blend_tex.start);
      }
      native_fragment_tiles(&f);
      reserve(&f.common.spill_info, &f.common.shareds, PVR_NATIVE_SPILL_DWORDS);
      if (frag->scratch_size)
         reserve(&f.common.scratch_info, &f.common.shareds, PVR_NATIVE_SPILL_DWORDS);
      if (preload_literals) {
         f.common.fs_literals.start = f.common.shareds;
         f.common.fs_literal_capacity = MIN2(PCO_MAX_FS_LITERAL_DWORDS, PVR_NATIVE_FRAGMENT_LITERAL_DWORDS);
         if (v.common.shareds < 128) {
            v.common.fs_literals.start = v.common.shareds;
            v.common.fs_literal_capacity = MIN2(PCO_DEFAULT_LITERAL_DWORDS, 128 - v.common.shareds);
         }
      }
      if (fragment_inline_dwords && !fragment_ssbos && !fragment_images &&
          f.fs.rasterization_samples == 1)
         f.fs.uniform_inputs = (pco_range){ .start = fragment_base, .count = fragment_inline_dwords };
      *vs = pco_compile_shader(ctx, vert, &v, scratch);
      if (geom)
         *gs = pco_compile_shader(ctx, geom, &g, scratch);
      pco_shader *phase1 = NULL;
      if (phase1_nir) {
         f1.fs.blend_consts = f.fs.blend_consts;
         f1.common.shareds = f.common.shareds;
         phase1 = pco_compile_shader(ctx, phase1_nir, &f1, scratch);
         if (phase1)
            f.fs.phase1_temps = pco_shader_data(phase1)->common.temps;
      }
      *fs = (!phase1_nir || phase1) ? pco_compile_shader(ctx, frag, &f, scratch) : NULL;
      if (*fs && phase1 && !pco_attach_phase1(*fs, phase1))
         *fs = NULL;
      if (*fs && alternative && !phase1_nir && !bg_blend_lowered && pco_shader_data(*fs)->common.temps >= 24) {
         pco_schedule_fragment_alternative(alternative);
         nir_shader_intrinsics_pass(alternative, native_color_output_base, nir_metadata_control_flow, NULL);
         pco_shader *scheduled = pco_compile_shader(ctx, alternative, &f, scratch);
         if (scheduled && pco_prefer_lower_pressure(*fs, scheduled)) {
            *fs = scheduled;
            frag = alternative;
         }
      }
   }
   bool ok = *vs && *fs && (!geom || *gs);
   if (ok) {
      if (resources) {
         *resources = (struct pvr_native_shader_resources){
            .textures = usage, .arrays = arrays, .gathers = gathers, .vertex_ubos = vertex_ubos,
            .depth_clamp = depth_clamp,
            .geometry_ubos = geometry_ubos, .geometry_segmented = geometry_segmented,
            .geometry_textures = geometry_textures, .geometry_arrays = geometry_arrays,
            .geometry_gathers = geometry_gathers, .geometry_texture_base = geometry_texture_base,
            .geometry_array_base = geometry_array_base, .geometry_gather_base = geometry_gather_base,
            .geometry_instanced = geometry_instanced, .bounded_geometry_replay = bounded_geometry_replay,
            .geometry_vertices = geom ? geom->info.gs.vertices_out : 0,
            .geometry_alone = geometry_alone,
            .fragment_ubos = fragment_ubos,
            .vertex_ubo_promote = vertex_promote,
            .fragment_ubo_promote = fragment_promote,
            .vertex_ssbos = vertex_ssbos, .fragment_ssbos = fragment_ssbos,
            .vertex_image_end = vertex_image_end, .fragment_image_end = fragment_image_end,
         };
         memcpy(resources->vertex_images, vertex_image_locations, sizeof(vertex_image_locations));
         memcpy(resources->fragment_images, fragment_image_locations, sizeof(fragment_image_locations));
      }
      if (v.vs.xfb_info)
         ralloc_steal(*vs, v.vs.xfb_info);
      native_finish_graphics_stage(*vs, mem_ctx);
      native_finish_graphics_stage(*fs, mem_ctx);
      if (geom) {
         if (g.vs.xfb_info)
            ralloc_steal(*gs, g.vs.xfb_info);
         native_finish_graphics_stage(*gs, mem_ctx);
      }
   } else {
      dump_failed_pair(vert, frag, vertex_constant_dwords, "shader layout or code generation");
      *vs = *fs = NULL;
      if (gs)
         *gs = NULL;
   }
   ralloc_free(scratch);
   return ok;
}

struct native_graphics_compile_job {
   pco_ctx *ctx;
   const nir_shader *vertex, *geometry, *fragment;
   bool geometry_query, ordered_xfb, layered, depth_clamp, default_depth_range;
   const enum pipe_format *attributes;
   unsigned vertex_constant_dwords, fragment_constant_dwords;
   const struct pipe_blend_state *blend;
   const struct pvr_native_color_layout *color;
   int texture_alpha;
   bool normalized_samples;
   struct pvr_native_sampler_modes sampler_modes;
   uint32_t single_level_filter;
   const struct pvr_native_shadow_state *shadow;
   bool clip_halfz, points, flip_point_coord;
   float fixed_point_size;
   const struct pipe_poly_stipple *stipple;
   const struct pvr_native_specialization *specialization;
   bool preload_literals, promote_ubos;
   void *mem_ctx;
   pco_shader **vs, **gs, **fs;
   struct pvr_native_shader_resources *resources;
   bool result;
};

static void native_graphics_compile_job(void *data)
{
   struct native_graphics_compile_job *j = data;
   j->result = native_compile_graphics(j->ctx, j->vertex, j->geometry, j->fragment,
      j->geometry_query, j->ordered_xfb, j->layered, j->depth_clamp, j->default_depth_range, j->attributes,
      j->vertex_constant_dwords, j->fragment_constant_dwords, j->blend, j->color,
      j->texture_alpha, j->normalized_samples, j->sampler_modes, j->single_level_filter,
      j->shadow, j->clip_halfz, j->points, j->flip_point_coord, j->fixed_point_size,
      j->stipple, j->specialization, j->preload_literals, j->promote_ubos, j->mem_ctx, j->vs, j->gs,
      j->fs, j->resources);
}

#ifdef _WIN32
/* What compiling costs the threads that draw: one line per 16 programs. */
static void native_note_compile(int64_t start, bool specialized, bool background)
{
   static int32_t count[3];
   static int64_t total[3];
   const int64_t ns = os_time_get_nano() - start;
   const unsigned kind = background ? 2 : specialized;
   p_atomic_add(&total[kind], ns);
   p_atomic_inc(&count[kind]);
   const int32_t programs = p_atomic_read(&count[0]) + p_atomic_read(&count[1]) + p_atomic_read(&count[2]);
   if (programs % 16 == 0) {
      uint64_t hits, misses, disk_hits;
      pco_disk_cache_get_stats(&hits, &misses, &disk_hits);
      fprintf(stderr, "PowerVR native: compiled %d programs in %d us, %d specialized in %d us and %d in the background in %d us; stages: %d from the disk cache, %d from memory, %d new\n",
              p_atomic_read(&count[0]), (int)(p_atomic_read(&total[0]) / 1000),
              p_atomic_read(&count[1]), (int)(p_atomic_read(&total[1]) / 1000),
              p_atomic_read(&count[2]), (int)(p_atomic_read(&total[2]) / 1000),
              (int)disk_hits, (int)(hits - disk_hits), (int)misses);
   }
}
#endif

bool pvr_native_compile_graphics(pco_ctx *ctx, const nir_shader *vertex,
                                 const nir_shader *geometry, const nir_shader *fragment,
                                 bool geometry_query, bool ordered_xfb, bool layered,
                                 bool depth_clamp, bool default_depth_range,
                             const enum pipe_format attributes[VERT_ATTRIB_MAX],
                             unsigned vertex_constant_dwords, unsigned fragment_constant_dwords,
                             const struct pipe_blend_state *blend,
                             const struct pvr_native_color_layout *color,
                             int texture_alpha, bool normalized_samples,
                             struct pvr_native_sampler_modes sampler_modes,
                             uint32_t single_level_filter,
                             const struct pvr_native_shadow_state *shadow,
                             bool clip_halfz, bool points, bool flip_point_coord, float fixed_point_size,
                             const struct pipe_poly_stipple *stipple,
                             const struct pvr_native_specialization *specialization,
                             bool preload_literals, bool promote_ubos,
                             void *mem_ctx, pco_shader **vs, pco_shader **gs, pco_shader **fs,
                             struct pvr_native_shader_resources *resources)
{
   struct native_graphics_compile_job job = {
      .ctx = ctx, .vertex = vertex, .geometry = geometry, .fragment = fragment,
      .geometry_query = geometry_query, .ordered_xfb = ordered_xfb, .layered = layered,
      .depth_clamp = depth_clamp, .default_depth_range = default_depth_range, .attributes = attributes,
      .vertex_constant_dwords = vertex_constant_dwords, .fragment_constant_dwords = fragment_constant_dwords,
      .blend = blend, .color = color, .texture_alpha = texture_alpha,
      .normalized_samples = normalized_samples, .sampler_modes = sampler_modes,
      .single_level_filter = single_level_filter, .shadow = shadow, .clip_halfz = clip_halfz,
      .points = points, .flip_point_coord = flip_point_coord, .fixed_point_size = fixed_point_size,
      .stipple = stipple, .specialization = specialization, .preload_literals = preload_literals,
      .promote_ubos = promote_ubos,
      .mem_ctx = mem_ctx, .vs = vs, .gs = gs, .fs = fs, .resources = resources,
   };
#ifdef _WIN32
   const int64_t start = os_time_get_nano();
   const bool background = pco_on_compiler_thread(ctx);
#endif
   pco_run_on_compiler(ctx, native_graphics_compile_job, &job);
#ifdef _WIN32
   native_note_compile(start, specialization != NULL, background);
#endif
   return job.result;
}

bool pvr_native_compile_pair(pco_ctx *ctx, const nir_shader *vertex, const nir_shader *fragment,
                             const enum pipe_format attributes[VERT_ATTRIB_MAX],
                             unsigned vertex_constant_dwords, unsigned fragment_constant_dwords,
                             const struct pipe_blend_state *blend,
                             const struct pvr_native_color_layout *color,
                             int texture_alpha, bool normalized_samples,
                             struct pvr_native_sampler_modes sampler_modes,
                             uint32_t single_level_filter,
                             const struct pvr_native_shadow_state *shadow,
                             bool clip_halfz, bool default_depth_range,
                             bool points, bool flip_point_coord, float fixed_point_size,
                             const struct pipe_poly_stipple *stipple,
                             const struct pvr_native_specialization *specialization,
                             bool preload_literals, bool promote_ubos,
                             void *mem_ctx, pco_shader **vs, pco_shader **fs,
                             struct pvr_native_shader_resources *resources)
{
   return pvr_native_compile_graphics(ctx, vertex, NULL, fragment, false, false, false, false,
      default_depth_range, attributes,
      vertex_constant_dwords, fragment_constant_dwords, blend, color,
      texture_alpha, normalized_samples, sampler_modes, single_level_filter, shadow, clip_halfz, points,
      flip_point_coord, fixed_point_size, stipple, specialization, preload_literals, promote_ubos,
      mem_ctx, vs, NULL, fs, resources);
}

pco_shader *
pvr_native_compile_shared_init(pco_ctx *ctx, const struct _pco_cs_data *shared,
                               unsigned usc_slots)
{
   pco_data data = {
      .cs.shmem = shared->shmem,
      .common.uses.usclib = true,
   };
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, pco_nir_options(),
                                                  "init compute shared memory");
   if (shared->zero_shmem) {
      usclib_zero_init_wg_mem(&b, nir_imm_int(&b, shared->shmem.count));
   } else if (shared->has_barrier_counter) {
      nir_store_shared(&b,
                       nir_imm_int(&b, 0),
                       nir_imm_int(&b, shared->barrier_counter_dw * sizeof(uint32_t)),
                       .write_mask = 0x1,
                       .align_mul = 4);
   }
   if (shared->zero_global_shmem || shared->global_shmem_pool_slots > 0)
      pco_shared_spill_acquire_and_zero(&b, shared, usc_slots);
   nir_jump(&b, nir_jump_return);

   pco_preprocess_nir(ctx, b.shader);
   pco_lower_nir(ctx, b.shader, &data);
   pco_postprocess_nir(ctx, b.shader, &data);
   pco_shader *shader = pco_compile_shader(ctx, b.shader, &data, NULL);
   if (shader)
      ralloc_steal(shader, b.shader);
   else
      ralloc_free(b.shader);
   return shader;
}

pco_shader *
pvr_native_compile_compute(pco_ctx *ctx, const nir_shader *shader,
                            struct pvr_native_compute_resources *resources,
                            unsigned local_mem_dwords)
{
   if (!shader || shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.workgroup_size_variable)
      return NULL;

   nir_shader *nir = nir_shader_clone(NULL, shader);
   if (!nir)
      return NULL;
   pco_binding_data *bindings =
      rzalloc_array(nir, pco_binding_data, native_compute_bindings);
   if (!bindings) {
      ralloc_free(nir);
      return NULL;
   }
   memset(resources, 0xff, sizeof(*resources));
   pco_data data = {.cs.local_mem_dwords = local_mem_dwords};
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .used = true, .bindings = bindings,
      .binding_count = native_compute_bindings,
   };
   data.common.robust_buffer_access = true;
   data.common.robust_image_access = true;
   data.common.native_texture_fetch = true;
   struct native_compute_bindings state = {
      .data = &data, .bindings = bindings, .resources = resources, .valid = true,
   };

   nir_lower_tex(nir, &(nir_lower_tex_options){.lower_tg4_offsets = true, .lower_invalid_implicit_lod = true});
   native_lower_sampler_offsets(nir);
   if (!native_textures(nir, &resources->textures, &resources->arrays, &resources->gathers)) {
      ralloc_free(nir);
      return NULL;
   }
   native_lower_64bit_ubo(nir);
   pco_preprocess_nir(ctx, nir);
   nir_opt_constant_folding(nir);
   native_prepare_indexed_ubos(nir, &state);
   nir_shader_intrinsics_pass(nir, native_lower_compute_buffer, nir_metadata_control_flow, &state);
   nir_shader_intrinsics_pass(nir, native_lower_storage_image, nir_metadata_control_flow, &state);
   if (!state.valid) {
      ralloc_free(nir);
      return NULL;
   }

   pco_lower_nir(ctx, nir, &data);
   native_setup_point_sampler(&data);
   if (resources->textures) {
      unsigned slots = util_last_bit(resources->textures);
      data.common.shareds = ALIGN_POT(data.common.shareds, 4);
      resources->texture_base = data.common.shareds;
      resources->array_base = resources->texture_base + slots * PVR_NATIVE_TEXTURE_STATE_DWORDS;
      resources->compare_base = resources->array_base + util_bitcount(resources->arrays);
      data.common.shareds = resources->compare_base + 2 * slots;
      resources->gather_base = align(data.common.shareds, 4);
      if (resources->gathers)
         data.common.shareds = resources->gather_base + util_bitcount(resources->gathers) * PVR_NATIVE_SAMPLER_STATE_DWORDS;
      struct native_texture_layout textures = {
         .base = resources->texture_base, .array_base = resources->array_base,
         .arrays = resources->arrays, .compare_base = resources->compare_base, .compute = true,
         .gathers = resources->gathers, .gather_base = resources->gather_base,
      };
      nir_shader_intrinsics_pass(nir, lower_texture_state, nir_metadata_control_flow, &textures);
   }
   pco_postprocess_nir(ctx, nir, &data);
   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_LOCAL_INVOCATION_INDEX))
      reserve(&data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX], &data.common.vtxins, 1);
   static const gl_system_value coeff_sysvals[] = {SYSTEM_VALUE_WORKGROUP_ID, SYSTEM_VALUE_NUM_WORKGROUPS};
   for (unsigned i = 0; i < ARRAY_SIZE(coeff_sysvals); i++) {
      unsigned sysval = coeff_sysvals[i];
      if (BITSET_TEST(nir->info.system_values_read, sysval)) {
         data.common.coeffs = ALIGN_POT(data.common.coeffs, 2);
         reserve(&data.common.sys_vals[sysval], &data.common.coeffs, 3);
      }
   }
   reserve(&data.cs.shmem, &data.common.coeffs, DIV_ROUND_UP(nir->info.shared_size, 4));
   data.cs.zero_shmem = nir->info.zero_initialize_shared_memory;

   if (data.common.scratch)
      reserve(&data.common.scratch_info, &data.common.shareds, 3);
   reserve(&data.common.spill_info, &data.common.shareds, PVR_NATIVE_SPILL_DWORDS);

   if (data.common.shareds > PVR_NATIVE_COMPUTE_SHARED_DWORDS ||
       (local_mem_dwords && data.common.coeffs + data.common.shareds > local_mem_dwords)) {
      ralloc_free(nir);
      return NULL;
   }

   pco_shader *compiled = pco_compile_shader(ctx, nir, &data, NULL);
   if (compiled) {
      pco_data *out = pco_shader_data(compiled);
      if (!out->common.spilled_temps && out->common.spill_info.count &&
          out->common.spill_info.start + out->common.spill_info.count == out->common.shareds) {
         out->common.shareds -= out->common.spill_info.count;
         out->common.spill_info = (pco_range){0};
      }
      ralloc_steal(compiled, nir);
   } else {
      ralloc_free(nir);
   }
   return compiled;
}

static nir_def *
native_nir_spread10(nir_builder *b, nir_def *v)
{
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 8)), 0x00ff00ffu);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 4)), 0x0f0f0f0fu);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 2)), 0x33333333u);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 1)), 0x55555555u);
   return v;
}

static nir_def *
native_nir_morton_2d(nir_builder *b, nir_def *x, nir_def *y, nir_def *side_log2)
{
   nir_def *side = nir_ishl(b, nir_imm_int(b, 1), side_log2);
   nir_def *mask = nir_iadd_imm(b, side, -1);
   nir_def *block = nir_ushr(b, nir_ior(b, x, y), side_log2);
   nir_def *sx = native_nir_spread10(b, nir_iand(b, x, mask));
   nir_def *sy = native_nir_spread10(b, nir_iand(b, y, mask));
   return nir_iadd(b, nir_ishl(b, block, nir_ishl_imm(b, side_log2, 1)),
                      nir_ior(b, nir_ishl_imm(b, sx, 1), sy));
}

static nir_def *
native_nir_avg4_rgba8(nir_builder *b, nir_def *p0, nir_def *p1, nir_def *p2, nir_def *p3)
{
   nir_def *even = nir_imm_int(b, 0x00ff00ffu);
   nir_def *rb = nir_iadd(b,
                          nir_iadd(b, nir_iand(b, p0, even), nir_iand(b, p1, even)),
                          nir_iadd(b, nir_iand(b, p2, even), nir_iand(b, p3, even)));
   nir_def *ga = nir_iadd(b,
                          nir_iadd(b, nir_iand(b, nir_ushr_imm(b, p0, 8), even),
                                      nir_iand(b, nir_ushr_imm(b, p1, 8), even)),
                          nir_iadd(b, nir_iand(b, nir_ushr_imm(b, p2, 8), even),
                                      nir_iand(b, nir_ushr_imm(b, p3, 8), even)));
   nir_def *lo = nir_iand(b, nir_ushr_imm(b, nir_iadd_imm(b, rb, 0x00020002u), 2), even);
   nir_def *hi = nir_iand_imm(b, nir_ishl_imm(b, nir_iadd_imm(b, ga, 0x00020002u), 6), 0xff00ff00u);
   return nir_ior(b, lo, hi);
}

static pco_shader *
native_compile_internal_compute(pco_ctx *ctx, nir_shader *nir, unsigned shared_regs)
{
   pco_data data = {0};
   data.common.shareds = shared_regs;
   native_lower_64bit_ubo(nir);
   pco_preprocess_nir(ctx, nir);
   pco_lower_nir(ctx, nir, &data);
   pco_postprocess_nir(ctx, nir, &data);
   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_LOCAL_INVOCATION_INDEX))
      reserve(&data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX], &data.common.vtxins, 1);
   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_WORKGROUP_ID)) {
      data.common.coeffs = ALIGN_POT(data.common.coeffs, 2);
      reserve(&data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID], &data.common.coeffs, 3);
   }
   reserve(&data.cs.shmem, &data.common.coeffs, DIV_ROUND_UP(nir->info.shared_size, 4));
   data.cs.zero_shmem = nir->info.zero_initialize_shared_memory;
   pco_shader *shader = pco_compile_shader(ctx, nir, &data, NULL);
   if (shader)
      ralloc_steal(shader, nir);
   else
      ralloc_free(nir);
   return shader;
}

pco_shader *
pvr_native_compile_barrier_init(pco_ctx *ctx, const struct _pco_cs_data *shared,
                                unsigned first_dword)
{
   pco_data data = {
      .cs.shmem = shared->shmem,
   };
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, pco_nir_options(),
                                                  "init mip barrier counters");
   for (unsigned u = first_dword; u < shared->shmem.count; u++)
      nir_store_shared(&b, nir_imm_int(&b, 0), nir_imm_int(&b, u * sizeof(uint32_t)),
                       .write_mask = 1, .align_mul = 4);
   nir_jump(&b, nir_jump_return);

   pco_preprocess_nir(ctx, b.shader);
   pco_lower_nir(ctx, b.shader, &data);
   pco_postprocess_nir(ctx, b.shader, &data);
   pco_shader *shader = pco_compile_shader(ctx, b.shader, &data, NULL);
   if (shader)
      ralloc_steal(shader, b.shader);
   else
      ralloc_free(b.shader);
   return shader;
}

/* Reduce up to 5 even-dimension twiddled RGBA8/BGRA8 mip levels in one
 * compute dispatch using a 32-thread (1 USC slot, lockstep SIMT) workgroup:
 * zero hardware mutex barriers, zero coeff-init task, 16 WGs/cluster, and
 * coalesced vec4/vec2 global stores.
 * Shared registers: [0..1] src, [2..11] dst1..dst5, [12] num_levels (1..5),
 * [13] tile_side_log2 = log2(side_L1 / 16). */
pco_shader *
pvr_native_compile_mip_morton(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, pco_nir_options(),
                                                  "PowerVR mip morton 5-level 32t");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 84 * 4;

   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *t = nir_load_local_invocation_index(&b);
   nir_def *src_addr = nir_load_preamble(&b, 2, 32, .base = 0);
   nir_def *dst1 = nir_load_preamble(&b, 2, 32, .base = 2);
   nir_def *num_levels = nir_load_preamble(&b, 1, 32, .base = 12);
   nir_def *tile_side_log2 = nir_load_preamble(&b, 1, 32, .base = 13);

   nir_def *tile_idx = native_nir_morton_2d(&b, nir_channel(&b, wg, 0), nir_channel(&b, wg, 1),
                                            tile_side_log2);

   /* Each of the 32 threads produces 2 groups of 4 L1 pixels (= 8 L1 pixels)
    * and reduces each group directly in registers into 2 L2 pixels.
    * Process one vec4 load at a time to keep temp count <= 29 for high USC occupancy. */
   nir_def *l2_px[2];
   for (unsigned g = 0; g < 2; g++) {
      nir_def *l1_base = nir_iadd(&b, nir_ishl_imm(&b, tile_idx, 8),
                                      nir_iadd_imm(&b, nir_ishl_imm(&b, t, 3), g * 4));
      nir_def *a[4];
      for (unsigned q = 0; q < 4; q++) {
         nir_def *off0 = nir_ishl_imm(&b, nir_iadd_imm(&b, l1_base, q), 4);
         nir_def *addr0 = nir_uadd64_32(&b, nir_channel(&b, src_addr, 0),
                                            nir_channel(&b, src_addr, 1), off0);
         nir_def *v = nir_load_global_2x32(&b, 4, 32, addr0, .align_mul = 16);
         a[q] = native_nir_avg4_rgba8(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1),
                                          nir_channel(&b, v, 2), nir_channel(&b, v, 3));
      }
      nir_def *addr1 = nir_uadd64_32(&b, nir_channel(&b, dst1, 0), nir_channel(&b, dst1, 1),
                                         nir_ishl_imm(&b, l1_base, 2));
      nir_store_global_2x32(&b, nir_vec4(&b, a[0], a[1], a[2], a[3]), addr1,
                            .write_mask = 0xf, .align_mul = 16);
      l2_px[g] = native_nir_avg4_rgba8(&b, a[0], a[1], a[2], a[3]);
   }

   /* Level 2: 64 pixels per tile (2 per thread, coalesced vec2 store). */
   nir_push_if(&b, nir_uge_imm(&b, num_levels, 2));
   {
      nir_def *dst2 = nir_load_preamble(&b, 2, 32, .base = 4);
      nir_def *l2_idx = nir_iadd(&b, nir_ishl_imm(&b, tile_idx, 6), nir_ishl_imm(&b, t, 1));
      nir_def *addr2 = nir_uadd64_32(&b, nir_channel(&b, dst2, 0), nir_channel(&b, dst2, 1),
                                         nir_ishl_imm(&b, l2_idx, 2));
      nir_store_global_2x32(&b, nir_vec2(&b, l2_px[0], l2_px[1]), addr2,
                            .write_mask = 0x3, .align_mul = 8);

      /* Levels 3..5 via 84-dword on-chip shmem (lockstep 32-thread slot). */
      nir_push_if(&b, nir_uge_imm(&b, num_levels, 3));
      {
         nir_store_shared(&b, l2_px[0], nir_ishl_imm(&b, nir_ishl_imm(&b, t, 1), 2),
                          .write_mask = 1, .align_mul = 4);
         nir_store_shared(&b, l2_px[1], nir_ishl_imm(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, t, 1), 1), 2),
                          .write_mask = 1, .align_mul = 4);
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
         nir_push_if(&b, nir_ult_imm(&b, t, 16));
         {
            nir_def *q3 = nir_load_shared(&b, 4, 32, nir_ishl_imm(&b, t, 4), .align_mul = 16);
            nir_def *p3 = native_nir_avg4_rgba8(&b, nir_channel(&b, q3, 0), nir_channel(&b, q3, 1),
                                                    nir_channel(&b, q3, 2), nir_channel(&b, q3, 3));
            nir_def *dst3 = nir_load_preamble(&b, 2, 32, .base = 6);
            nir_def *idx3 = nir_iadd(&b, nir_ishl_imm(&b, tile_idx, 4), t);
            nir_def *addr3 = nir_uadd64_32(&b, nir_channel(&b, dst3, 0), nir_channel(&b, dst3, 1),
                                               nir_ishl_imm(&b, idx3, 2));
            nir_store_global_2x32(&b, p3, addr3, .write_mask = 1, .align_mul = 4);
            nir_store_shared(&b, p3, nir_ishl_imm(&b, nir_iadd_imm(&b, t, 64), 2),
                             .write_mask = 1, .align_mul = 4);
         }
         nir_pop_if(&b, NULL);

         nir_push_if(&b, nir_uge_imm(&b, num_levels, 4));
         {
            nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
            nir_push_if(&b, nir_ult_imm(&b, t, 4));
            {
               nir_def *off4 = nir_ishl_imm(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, t, 2), 64), 2);
               nir_def *q4 = nir_load_shared(&b, 4, 32, off4, .align_mul = 16);
               nir_def *p4 = native_nir_avg4_rgba8(&b, nir_channel(&b, q4, 0), nir_channel(&b, q4, 1),
                                                       nir_channel(&b, q4, 2), nir_channel(&b, q4, 3));
               nir_def *dst4 = nir_load_preamble(&b, 2, 32, .base = 8);
               nir_def *idx4 = nir_iadd(&b, nir_ishl_imm(&b, tile_idx, 2), t);
               nir_def *addr4 = nir_uadd64_32(&b, nir_channel(&b, dst4, 0), nir_channel(&b, dst4, 1),
                                                  nir_ishl_imm(&b, idx4, 2));
               nir_store_global_2x32(&b, p4, addr4, .write_mask = 1, .align_mul = 4);
               nir_store_shared(&b, p4, nir_ishl_imm(&b, nir_iadd_imm(&b, t, 80), 2),
                                .write_mask = 1, .align_mul = 4);
            }
            nir_pop_if(&b, NULL);

            nir_push_if(&b, nir_uge_imm(&b, num_levels, 5));
            {
               nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                           .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
               nir_push_if(&b, nir_ieq_imm(&b, t, 0));
               {
                  nir_def *q5 = nir_load_shared(&b, 4, 32, nir_imm_int(&b, 80 * 4), .align_mul = 16);
                  nir_def *p5 = native_nir_avg4_rgba8(&b, nir_channel(&b, q5, 0), nir_channel(&b, q5, 1),
                                                          nir_channel(&b, q5, 2), nir_channel(&b, q5, 3));
                  nir_def *dst5 = nir_load_preamble(&b, 2, 32, .base = 10);
                  nir_def *addr5 = nir_uadd64_32(&b, nir_channel(&b, dst5, 0), nir_channel(&b, dst5, 1),
                                                     nir_ishl_imm(&b, tile_idx, 2));
                  nir_store_global_2x32(&b, p5, addr5, .write_mask = 1, .align_mul = 4);
               }
               nir_pop_if(&b, NULL);
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);
   nir_jump(&b, nir_jump_return);
   return native_compile_internal_compute(ctx, b.shader, 14);
}

static nir_def *
native_nir_udiv_rcp(nir_builder *b, nir_def *num, nir_def *den, nir_def *rcp)
{
   /* Exact for 2 <= den <= 512 and num < 262144 when rcp = (1ULL<<32)/den + 1. */
   return nir_bcsel(b, nir_ieq_imm(b, den, 1), num, nir_umul_high(b, num, rcp));
}

static nir_def *
native_nir_mip_coord_1d(nir_builder *b, nir_def *pixel, nir_def *src_dim,
                        nir_def *dst_dim, nir_def *rcp_dst)
{
   nir_def *odd = nir_imul(b, nir_iand_imm(b, src_dim, 1),
                              nir_iadd_imm(b, nir_ishl_imm(b, pixel, 1), 1));
   nir_def *num = nir_iadd(b, nir_ishl_imm(b, odd, 7), nir_ushr_imm(b, dst_dim, 1));
   nir_def *delta = native_nir_udiv_rcp(b, num, dst_dim, rcp_dst);
   nir_def *fixed = nir_iadd(b, nir_iadd_imm(b, nir_ishl_imm(b, pixel, 9), 128), delta);
   return nir_bcsel(b, nir_ieq_imm(b, src_dim, 1), nir_imm_int(b, 0), fixed);
}

static nir_def *
native_nir_filter_rgba8(nir_builder *b, nir_def *tl, nir_def *tr, nir_def *bl, nir_def *br,
                        nir_def *fx, nir_def *fy)
{
   nir_def *ifx = nir_isub_imm(b, 256, fx);
   nir_def *ify = nir_isub_imm(b, 256, fy);
   nir_def *out = nir_imm_int(b, 0);
   for (unsigned c = 0; c < 4; c++) {
      nir_def *c_tl = nir_iand_imm(b, c ? nir_ushr_imm(b, tl, c * 8) : tl, 255);
      nir_def *c_tr = nir_iand_imm(b, c ? nir_ushr_imm(b, tr, c * 8) : tr, 255);
      nir_def *c_bl = nir_iand_imm(b, c ? nir_ushr_imm(b, bl, c * 8) : bl, 255);
      nir_def *c_br = nir_iand_imm(b, c ? nir_ushr_imm(b, br, c * 8) : br, 255);
      nir_def *lo = nir_iadd(b, nir_imul(b, c_tl, ifx), nir_imul(b, c_tr, fx));
      nir_def *hi = nir_iadd(b, nir_imul(b, c_bl, ifx), nir_imul(b, c_br, fx));
      nir_def *val = nir_ushr_imm(b, nir_iadd_imm(b, nir_iadd(b, nir_imul(b, lo, ify),
                                                                 nir_imul(b, hi, fy)), 32768), 16);
      out = nir_ior(b, out, c ? nir_ishl_imm(b, val, c * 8) : val);
   }
   return out;
}

/* Single-workgroup (32-thread lockstep) reducer for all remaining mip levels
 * (up to 8 levels down to 1x1), matching native_mipmap_mapped_level bit-for-bit.
 * Levels with dst_w * dst_h <= 256 ping-pong in 512 dwords of on-chip shmem;
 * larger intermediate odd levels (e.g. 800x600 -> 50x37 -> 25x18) spill cleanly
 * through SLC-cached global memory so one CDM kick covers all NPOT sizes too.
 * Shared registers: [0..1] src_addr, [2] cur_w, [3] cur_h,
 * [4..5] params_addr, [6] num_levels (1..8), [7] src_log2_side. */
pco_shader *
pvr_native_compile_mip_tail(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, pco_nir_options(),
                                                  "PowerVR mip tail multi-level 32t");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 512 * 4;

   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *wg_x = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *src_addr = nir_load_preamble(&b, 2, 32, .base = 0);
   nir_def *init_w = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *init_h = nir_load_preamble(&b, 1, 32, .base = 3);
   nir_def *params_addr = nir_load_preamble(&b, 2, 32, .base = 4);
   nir_def *raw_cnt = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *is_multi = nir_ine_imm(&b, nir_ushr_imm(&b, raw_cnt, 31), 0);
   nir_def *num_levels = nir_iand_imm(&b, raw_cnt, 0xFF);
   nir_def *init_log2_side = nir_load_preamble(&b, 1, 32, .base = 7);

   nir_variable *v_k = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
   nir_variable *v_sw = nir_local_variable_create(b.impl, glsl_uint_type(), "sw");
   nir_variable *v_sh = nir_local_variable_create(b.impl, glsl_uint_type(), "sh");
   nir_variable *v_src_lo = nir_local_variable_create(b.impl, glsl_uint_type(), "src_lo");
   nir_variable *v_src_hi = nir_local_variable_create(b.impl, glsl_uint_type(), "src_hi");
   nir_variable *v_src_log2 = nir_local_variable_create(b.impl, glsl_uint_type(), "src_log2");
   nir_variable *v_in_shmem = nir_local_variable_create(b.impl, glsl_uint_type(), "in_shmem");
   nir_variable *v_sbase = nir_local_variable_create(b.impl, glsl_uint_type(), "sbase");
   nir_variable *v_dbase = nir_local_variable_create(b.impl, glsl_uint_type(), "dbase");
   nir_store_var(&b, v_k, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, v_sw, init_w, 1);
   nir_store_var(&b, v_sh, init_h, 1);
   nir_store_var(&b, v_src_lo, nir_channel(&b, src_addr, 0), 1);
   nir_store_var(&b, v_src_hi, nir_channel(&b, src_addr, 1), 1);
   nir_store_var(&b, v_src_log2, init_log2_side, 1);
   nir_store_var(&b, v_in_shmem, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, v_sbase, nir_imm_int(&b, 256), 1);
   nir_store_var(&b, v_dbase, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   nir_def *k = nir_load_var(&b, v_k);
   nir_break_if(&b, nir_uge(&b, k, num_levels));

   nir_def *e_off = nir_ishl_imm(&b, k, 5);
   nir_def *e_addr = nir_uadd64_32(&b, nir_channel(&b, params_addr, 0),
                                       nir_channel(&b, params_addr, 1), e_off);
   nir_def *e0 = nir_load_global_2x32(&b, 4, 32, e_addr, .align_mul = 16);
   nir_def *e1_addr = nir_uadd64_32(&b, nir_channel(&b, params_addr, 0),
                                        nir_channel(&b, params_addr, 1), nir_iadd_imm(&b, e_off, 16));
   nir_def *e1 = nir_load_global_2x32(&b, 4, 32, e1_addr, .align_mul = 16);
   nir_def *dst_log2_side = nir_channel(&b, e1, 0);
   nir_def *rcp_dw = nir_channel(&b, e1, 1);
   nir_def *rcp_dh = nir_channel(&b, e1, 2);
   nir_def *dst_lo = nir_channel(&b, e0, 0);
   nir_def *dst_hi = nir_channel(&b, e0, 1);
   nir_def *dw = nir_channel(&b, e0, 2);
   nir_def *dh = nir_channel(&b, e0, 3);
   nir_def *sw = nir_load_var(&b, v_sw);
   nir_def *sh = nir_load_var(&b, v_sh);
   nir_def *src_addr_lo = nir_load_var(&b, v_src_lo);
   nir_def *src_addr_hi = nir_load_var(&b, v_src_hi);
   nir_def *src_log2_side = nir_load_var(&b, v_src_log2);
   nir_def *use_global = nir_ieq_imm(&b, nir_load_var(&b, v_in_shmem), 0);
   nir_def *sbase = nir_load_var(&b, v_sbase);
   nir_def *dbase = nir_load_var(&b, v_dbase);
   nir_def *total = nir_imul(&b, dw, dh);
   nir_def *fit_shmem = nir_ule_imm(&b, total, 256);
   nir_def *save_shmem = nir_iand(&b, nir_ult(&b, nir_iadd_imm(&b, k, 1), num_levels), fit_shmem);

   nir_variable *v_idx = nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_def *start_idx = nir_bcsel(&b, is_multi, nir_iadd(&b, nir_ishl_imm(&b, wg_x, 5), tid), tid);
   nir_def *idx_step = nir_bcsel(&b, is_multi, total, nir_imm_int(&b, 32));
   nir_store_var(&b, v_idx, start_idx, 1);
   nir_push_loop(&b);
   nir_def *idx = nir_load_var(&b, v_idx);
   nir_break_if(&b, nir_uge(&b, idx, total));

   nir_def *y = native_nir_udiv_rcp(&b, idx, dw, rcp_dw);
   nir_def *x = nir_isub(&b, idx, nir_imul(&b, y, dw));
   nir_def *sx = native_nir_mip_coord_1d(&b, x, sw, dw, rcp_dw);
   nir_def *sy = native_nir_mip_coord_1d(&b, y, sh, dh, rcp_dh);
   nir_def *left = nir_ushr_imm(&b, sx, 8);
   nir_def *right = nir_umin(&b, nir_iadd_imm(&b, left, 1), nir_iadd_imm(&b, sw, -1));
   nir_def *fx = nir_iand_imm(&b, sx, 255);
   nir_def *top = nir_ushr_imm(&b, sy, 8);
   nir_def *bottom = nir_umin(&b, nir_iadd_imm(&b, top, 1), nir_iadd_imm(&b, sh, -1));
   nir_def *fy = nir_iand_imm(&b, sy, 255);

   nir_variable *v_tl = nir_local_variable_create(b.impl, glsl_uint_type(), "tl");
   nir_variable *v_tr = nir_local_variable_create(b.impl, glsl_uint_type(), "tr");
   nir_variable *v_bl = nir_local_variable_create(b.impl, glsl_uint_type(), "bl");
   nir_variable *v_br = nir_local_variable_create(b.impl, glsl_uint_type(), "br");
   nir_push_if(&b, use_global);
   {
      nir_def *m_tl = native_nir_morton_2d(&b, left, top, src_log2_side);
      nir_def *m_tr = native_nir_morton_2d(&b, right, top, src_log2_side);
      nir_def *m_bl = native_nir_morton_2d(&b, left, bottom, src_log2_side);
      nir_def *m_br = native_nir_morton_2d(&b, right, bottom, src_log2_side);
      nir_store_var(&b, v_tl, nir_load_global_2x32(&b, 1, 32,
         nir_uadd64_32(&b, src_addr_lo, src_addr_hi, nir_ishl_imm(&b, m_tl, 2)), .align_mul = 4), 1);
      nir_store_var(&b, v_tr, nir_load_global_2x32(&b, 1, 32,
         nir_uadd64_32(&b, src_addr_lo, src_addr_hi, nir_ishl_imm(&b, m_tr, 2)), .align_mul = 4), 1);
      nir_store_var(&b, v_bl, nir_load_global_2x32(&b, 1, 32,
         nir_uadd64_32(&b, src_addr_lo, src_addr_hi, nir_ishl_imm(&b, m_bl, 2)), .align_mul = 4), 1);
      nir_store_var(&b, v_br, nir_load_global_2x32(&b, 1, 32,
         nir_uadd64_32(&b, src_addr_lo, src_addr_hi, nir_ishl_imm(&b, m_br, 2)), .align_mul = 4), 1);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *r0 = nir_iadd(&b, sbase, nir_imul(&b, top, sw));
      nir_def *r1 = nir_iadd(&b, sbase, nir_imul(&b, bottom, sw));
      nir_store_var(&b, v_tl, nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, nir_iadd(&b, r0, left), 2), .align_mul = 4), 1);
      nir_store_var(&b, v_tr, nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, nir_iadd(&b, r0, right), 2), .align_mul = 4), 1);
      nir_store_var(&b, v_bl, nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, nir_iadd(&b, r1, left), 2), .align_mul = 4), 1);
      nir_store_var(&b, v_br, nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, nir_iadd(&b, r1, right), 2), .align_mul = 4), 1);
   }
   nir_pop_if(&b, NULL);

   nir_def *out = native_nir_filter_rgba8(&b, nir_load_var(&b, v_tl), nir_load_var(&b, v_tr),
                                              nir_load_var(&b, v_bl), nir_load_var(&b, v_br), fx, fy);
   nir_def *m_dst = native_nir_morton_2d(&b, x, y, dst_log2_side);
   nir_def *d_addr = nir_uadd64_32(&b, dst_lo, dst_hi, nir_ishl_imm(&b, m_dst, 2));
   nir_store_global_2x32(&b, out, d_addr, .write_mask = 1, .align_mul = 4);
   nir_push_if(&b, save_shmem);
   nir_store_shared(&b, out, nir_ishl_imm(&b, nir_iadd(&b, dbase, idx), 2), .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_store_var(&b, v_idx, nir_iadd(&b, idx, idx_step), 1);
   nir_pop_loop(&b, NULL);

   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
   nir_store_var(&b, v_sw, dw, 1);
   nir_store_var(&b, v_sh, dh, 1);
   nir_store_var(&b, v_src_lo, dst_lo, 1);
   nir_store_var(&b, v_src_hi, dst_hi, 1);
   nir_store_var(&b, v_src_log2, dst_log2_side, 1);
   nir_store_var(&b, v_in_shmem, nir_b2i32(&b, fit_shmem), 1);
   nir_store_var(&b, v_sbase, dbase, 1);
   nir_store_var(&b, v_dbase, sbase, 1);
   nir_store_var(&b, v_k, nir_iadd_imm(&b, k, 1), 1);
   nir_pop_loop(&b, NULL);

   nir_jump(&b, nir_jump_return);
   return native_compile_internal_compute(ctx, b.shader, 8);
}
