/* SPDX-License-Identifier: MIT */

/*
 * Sm3Nir.cpp --
 *    D3D9 SM 1.x/2.0/3.0 (dxbc-spirv/sm3 -> SPIR-V -> NIR) and Fixed-Function
 *    Pipeline (FFP -> NIR) shader compiler for sunxi_gpu_umd.dll.
 */

#include "Sm3Nir.h"

#include <algorithm>
#include <cctype>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "ir/ir_builder.h"
#include "ir/ir_legalize.h"
#include "ir/passes/ir_pass_lower_io.h"
#include "sm3/sm3_converter.h"
#include "spirv/spirv_builder.h"
#include "spirv/spirv_mapping.h"
#include "util/util_byte_stream.h"
#include "util/util_log.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_deref.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/ralloc.h"

using namespace dxbc_spv;

/* Verify C struct layouts match dxbc-spirv's natural 4-byte aligned CBVs. */
static_assert(sizeof(Sm3AlphaTestCbv) == 12, "Sm3AlphaTestCbv size mismatch");
static_assert(offsetof(Sm3AlphaTestCbv, alpha_ref) == 8, "Sm3AlphaTestCbv offset mismatch");
static_assert(sizeof(Sm3FogCbv) == 36, "Sm3FogCbv size mismatch");
static_assert(offsetof(Sm3FogCbv, color) == 12, "Sm3FogCbv color offset mismatch");
static_assert(offsetof(Sm3FogCbv, dist_scale) == 24, "Sm3FogCbv dist_scale offset mismatch");
static_assert(sizeof(Sm3ClipPlanesCbv) == 100, "Sm3ClipPlanesCbv size mismatch");
static_assert(offsetof(Sm3ClipPlanesCbv, plane) == 4, "Sm3ClipPlanesCbv plane offset mismatch");
static_assert(sizeof(Sm3PointArgsCbv) == 16, "Sm3PointArgsCbv size mismatch");
static_assert(sizeof(Sm3SamplerStateEntry) == 28, "Sm3SamplerStateEntry size mismatch");
static_assert(sizeof(Sm3TextureStageEntry) == 24, "Sm3TextureStageEntry size mismatch");

namespace {

enum DescriptorKind : uint32_t {
   SET_CBV     = 0,
   SET_SRV     = 1,
   SET_SAMPLER = 2,
   SET_OTHER   = 3,
};

class Sm3RegisterMapping : public spirv::ResourceMapping {
public:
   spirv::DescriptorBinding mapDescriptor(ir::ScalarType type, uint32_t regSpace,
                                          uint32_t regIndex) override
   {
      (void)regSpace;
      spirv::DescriptorBinding b;
      switch (type) {
      case ir::ScalarType::eCbv:     b.set = SET_CBV; break;
      case ir::ScalarType::eSrv:     b.set = SET_SRV; break;
      case ir::ScalarType::eSampler: b.set = SET_SAMPLER; break;
      default:                       b.set = SET_OTHER; break;
      }
      b.binding = regIndex;
      return b;
   }

   uint32_t mapPushData(ir::ShaderStageMask) override { return 0; }
};

class FirstErrorLogger : public util::Logger {
public:
   std::string first;

   void message(util::LogLevel severity, const char *msg) override
   {
      if (severity >= util::LogLevel::eError && first.empty())
         first = msg;
   }

   util::LogLevel getMinimumSeverity() override { return util::LogLevel::eError; }
};

struct Failure {
   char *why = nullptr;
   size_t size = 0;
   bool failed = false;

   void set(const char *fmt, ...)
   {
      if (failed)
         return;
      failed = true;
      if (!why || !size)
         return;
      va_list args;
      va_start(args, fmt);
      vsnprintf(why, size, fmt, args);
      va_end(args);
   }
};

static int
semantic_name_to_usage(const std::string &raw)
{
   std::string name;
   name.reserve(raw.size());
   for (unsigned char ch : raw)
      name.push_back(char(std::toupper(ch)));

   if (name == "POSITION")                             return SM3_USAGE_POSITION;
   if (name == "BLENDWEIGHT"  || name == "WEIGHT")     return SM3_USAGE_BLENDWEIGHT;
   if (name == "BLENDINDICES" || name == "BLEND")      return SM3_USAGE_BLENDINDICES;
   if (name == "NORMAL")                               return SM3_USAGE_NORMAL;
   if (name == "PSIZE")                                return SM3_USAGE_PSIZE;
   if (name == "TEXCOORD")                             return SM3_USAGE_TEXCOORD;
   if (name == "TANGENT")                              return SM3_USAGE_TANGENT;
   if (name == "BINORMAL")                             return SM3_USAGE_BINORMAL;
   if (name == "TESSFACTOR")                           return SM3_USAGE_TESSFACTOR;
   if (name == "POSITIONT"    || name == "POSITION_T") return SM3_USAGE_POSITIONT;
   if (name == "COLOR")                                return SM3_USAGE_COLOR;
   if (name == "FOG")                                  return SM3_USAGE_FOG;
   if (name == "DEPTH")                                return SM3_USAGE_DEPTH;
   if (name == "SAMPLE")                               return SM3_USAGE_SAMPLE;
   return SM3_USAGE_TEXCOORD;
}

/*
 * Canonical varying location for non-FF semantics (>= 12) so any SM3 VS
 * links with any SM3 PS regardless of declaration order.
 * Slots 0..11 are reserved for IoMap::s_ffLocations:
 *   0=NORMAL0, 1..8=TEXCOORD0..7, 9=COLOR0, 10=COLOR1, 11=FOG0.
 */
static uint32_t
canonical_non_ff_location(int usage, uint32_t index)
{
   switch (usage) {
   case SM3_USAGE_TEXCOORD:
      if (index >= 8 && index < 16)
         return 12u + (index - 8u); /* 12..19 */
      break;
   case SM3_USAGE_TANGENT:
      return 20u + (index & 1u);    /* 20..21 */
   case SM3_USAGE_BINORMAL:
      return 22u + (index & 1u);    /* 22..23 */
   case SM3_USAGE_NORMAL:
      if (index >= 1)
         return 24u + ((index - 1u) & 1u); /* 24..25 */
      break;
   case SM3_USAGE_POSITION:
      if (index >= 1)
         return 26u + ((index - 1u) & 1u); /* 26..27 */
      break;
   case SM3_USAGE_COLOR:
      if (index >= 2)
         return 28u + ((index - 2u) & 1u); /* 28..29 */
      break;
   default:
      break;
   }
   return 30u + (((uint32_t)usage * 3u + index) & 1u); /* 30..31 */
}

/* Extract VS input semantics and canonicalize non-FF varying locations in IR. */
static void
process_sm3_io_metadata(ir::Builder &builder, bool is_ps, struct Sm3ShaderMeta *meta)
{
   auto [a, b] = builder.getDeclarations();
   std::vector<std::pair<ir::SsaDef, uint32_t>> remaps;

   for (auto iter = a; iter != b; ++iter) {
      const auto opCode = iter->getOpCode();
      if (opCode != ir::OpCode::eDclInput && opCode != ir::OpCode::eDclOutput)
         continue;

      const uint32_t loc = uint32_t(iter->getOperand(1u));
      ir::IoSemantic sem = ir::IoMap::getSemanticForOp(builder, *iter);
      const int usage = sem ? semantic_name_to_usage(sem.name) : SM3_USAGE_TEXCOORD;

      /* Record VS inputs (vertex attributes). */
      if (!is_ps && opCode == ir::OpCode::eDclInput && meta && meta->num_vs_inputs < 32) {
         auto &elem = meta->vs_inputs[meta->num_vs_inputs++];
         elem.location = (uint8_t)loc;
         elem.usage = (uint8_t)usage;
         elem.usage_index = (uint8_t)sem.index;
         elem.reserved = 0;
      }

      /* Canonicalize non-FF varying locations (VS outputs and PS inputs >= 12). */
      const bool is_varying = (!is_ps && opCode == ir::OpCode::eDclOutput) ||
                              (is_ps && opCode == ir::OpCode::eDclInput);
      if (is_varying && loc >= SM3_FF_LOC_COUNT && sem) {
         const uint32_t canon = canonical_non_ff_location(usage, sem.index);
         if (canon != loc)
            remaps.emplace_back(iter->getDef(), canon);
      }
   }

   for (const auto &r : remaps) {
      ir::Op updated(builder.getOp(r.first));
      updated.setOperand(1u, r.second);
      builder.rewriteOp(r.first, std::move(updated));
   }
}

static void
optimize_nir(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp | nir_var_mem_shared, NULL);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);
      if (nir->options->lower_to_scalar) {
         NIR_PASS(progress, nir, nir_lower_alu_to_scalar, nir->options->lower_to_scalar_filter, NULL);
         NIR_PASS(progress, nir, nir_lower_phis_to_scalar, NULL, NULL);
      }
      NIR_PASS(progress, nir, nir_lower_alu);
      NIR_PASS(progress, nir, nir_lower_pack);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      if (nir_opt_loop(nir)) {
         progress = true;
         NIR_PASS(progress, nir, nir_opt_copy_prop);
         NIR_PASS(progress, nir, nir_opt_dce);
      }
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      nir_opt_peephole_select_options select = {};
      select.limit = 8;
      select.indirect_load_ok = true;
      select.expensive_alu_ok = true;
      NIR_PASS(progress, nir, nir_opt_peephole_select, &select);
      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      if (!nir->info.flrp_lowered) {
         unsigned lower_flrp = (nir->options->lower_flrp16 ? 16 : 0) |
                               (nir->options->lower_flrp32 ? 32 : 0) |
                               (nir->options->lower_flrp64 ? 64 : 0);
         if (lower_flrp)
            NIR_PASS(progress, nir, nir_lower_flrp, lower_flrp, false);
         nir->info.flrp_lowered = true;
      }
      NIR_PASS(progress, nir, nir_opt_undef);
      nir_opt_peephole_select_options discard = {};
      discard.limit = 0;
      discard.discard_ok = true;
      NIR_PASS(progress, nir, nir_opt_peephole_select, &discard);
      if (nir->options->max_unroll_iterations)
         NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static bool
sm3_lower_descriptors(nir_shader *nir, uint32_t &used_cbv_mask, uint32_t &used_sampler_mask,
                      unsigned &num_ubos, unsigned &num_textures, Failure &fail)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
               const unsigned set = nir_intrinsic_desc_set(intr);
               const unsigned binding = nir_intrinsic_binding(intr);
               if (set != SET_CBV ||
                   nir_intrinsic_desc_type(intr) != nir_descriptor_type_uniform_buffer) {
                  fail.set("sm3: unexpected resource set=%u binding=%u", set, binding);
                  return false;
               }
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&intr->def,
                               nir_vec2(&b, nir_imm_int(&b, int(binding)), nir_imm_int(&b, 0)));
               if (binding < 32)
                  used_cbv_mask |= 1u << binding;
               num_ubos = MAX2(num_ubos, binding + 1);
            } else if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor) {
               nir_def_replace(&intr->def, intr->src[0].ssa);
            }
            continue;
         }

         if (instr->type != nir_instr_type_tex)
            continue;

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         int tex_unit = -1;
         int smp_unit = -1;
         for (int i = int(tex->num_srcs) - 1; i >= 0; i--) {
            if (tex->src[i].src_type == nir_tex_src_texture_deref ||
                tex->src[i].src_type == nir_tex_src_sampler_deref) {
               nir_deref_instr *deref = nir_src_as_deref(tex->src[i].src);
               if (deref && deref->deref_type == nir_deref_type_var && deref->var) {
                  if (tex->src[i].src_type == nir_tex_src_texture_deref)
                     tex_unit = int(deref->var->data.binding);
                  else
                     smp_unit = int(deref->var->data.binding);
               }
               nir_tex_instr_remove_src(tex, unsigned(i));
            }
         }
         if (tex_unit < 0)
            tex_unit = smp_unit >= 0 ? smp_unit : 0;
         if (smp_unit < 0)
            smp_unit = tex_unit;
         tex->texture_index = unsigned(tex_unit);
         tex->sampler_index = unsigned(smp_unit);
         if (tex_unit < 32)
            used_sampler_mask |= 1u << tex_unit;
         num_textures = MAX2(num_textures, unsigned(tex_unit) + 1);
      }
   }
   nir_progress(true, impl, nir_metadata_control_flow);
   return true;
}

struct Sm3SysvalState {
   nir_variable *frag_coord = nullptr;
};

static bool
sm3_lower_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   Sm3SysvalState *state = static_cast<Sm3SysvalState *>(data);
   nir_shader *nir = b->shader;
   if (intr->intrinsic == nir_intrinsic_load_frag_coord &&
       nir->info.stage == MESA_SHADER_FRAGMENT) {
      b->cursor = nir_before_instr(&intr->instr);
      if (!state->frag_coord) {
         state->frag_coord = nir_create_variable_with_location(
            nir, nir_var_shader_in, VARYING_SLOT_POS, glsl_vec4_type());
         state->frag_coord->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
         state->frag_coord->data.driver_location = VARYING_SLOT_POS;
      }
      nir_def *val = nir_load_var(b, state->frag_coord);
      nir_def_replace(&intr->def, nir_channels(b, val, nir_component_mask(intr->def.num_components)));
      return true;
   }
   return false;
}

static bool
sm3_is_generic_io(const nir_shader *nir, const nir_variable *var)
{
   const int loc = var->data.location;
   if (var->data.mode == nir_var_shader_in) {
      if (nir->info.stage == MESA_SHADER_VERTEX)
         return loc >= VERT_ATTRIB_GENERIC0;
      return loc >= VARYING_SLOT_VAR0 && loc < VARYING_SLOT_VAR0 + 32;
   }
   if (var->data.mode == nir_var_shader_out) {
      if (nir->info.stage == MESA_SHADER_FRAGMENT)
         return loc >= FRAG_RESULT_DATA0;
      return loc >= VARYING_SLOT_VAR0 && loc < VARYING_SLOT_VAR0 + 32;
   }
   return false;
}

static unsigned
sm3_io_base(const nir_shader *nir, const nir_variable *var)
{
   if (var->data.mode == nir_var_shader_in && nir->info.stage == MESA_SHADER_VERTEX)
      return VERT_ATTRIB_GENERIC0;
   if (var->data.mode == nir_var_shader_out && nir->info.stage == MESA_SHADER_FRAGMENT)
      return FRAG_RESULT_DATA0;
   return VARYING_SLOT_VAR0;
}

/* Normalize every generic shader I/O slot to a single vec4 float variable so
 * VS/PS (including FFP <-> SM1/2/3 combinations) always match component counts. */
static bool
sm3_normalize_io(nir_shader *nir, Failure &fail)
{
   std::map<std::pair<int, int>, nir_variable *> slots;
   std::vector<nir_variable *> old_vars;

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out) {
      if (sm3_is_generic_io(nir, var))
         old_vars.push_back(var);
   }
   if (old_vars.empty())
      return true;

   std::map<nir_variable *, bool> old_set;
   for (nir_variable *var : old_vars) {
      if (!glsl_type_is_vector_or_scalar(var->type) || glsl_get_bit_size(var->type) != 32 ||
          var->data.location_frac + glsl_get_vector_elements(var->type) > 4) {
         fail.set("sm3: unsupported IO var type %s", glsl_get_type_name(var->type));
         return false;
      }
      old_set[var] = true;
      auto key = std::make_pair(int(var->data.mode), var->data.location);
      if (!slots.count(key)) {
         char name[20];
         snprintf(name, sizeof(name), "%s_%d",
                  var->data.mode == nir_var_shader_in ? "in" : "out",
                  var->data.location - int(sm3_io_base(nir, var)));
         nir_variable *nv = nir_variable_create(nir, nir_variable_mode(var->data.mode),
                                                glsl_vec4_type(), name);
         nv->data.location = var->data.location;
         nv->data.driver_location = var->data.location - sm3_io_base(nir, var);
         nv->data.interpolation = var->data.interpolation;
         nv->data.centroid = var->data.centroid;
         nv->data.sample = var->data.sample;
         nv->data.index = var->data.index;
         nv->data.invariant = var->data.invariant;
         slots[key] = nv;
      } else {
         slots[key]->data.centroid |= var->data.centroid;
         slots[key]->data.sample |= var->data.sample;
      }
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_deref &&
             intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (!deref)
            continue;
         nir_variable *var = nir_deref_instr_get_variable(deref);
         if (!var || !old_set.count(var))
            continue;

         nir_variable *nv = slots[std::make_pair(int(var->data.mode), var->data.location)];
         const unsigned frac = var->data.location_frac;
         b.cursor = nir_before_instr(instr);
         nir_deref_instr *nd = nir_build_deref_var(&b, nv);

         if (intr->intrinsic == nir_intrinsic_store_deref) {
            nir_def *val = intr->src[1].ssa;
            nir_def *ch[4];
            for (unsigned c = 0; c < 4; c++) {
               ch[c] = (c >= frac && c < frac + val->num_components)
                          ? nir_channel(&b, val, c - frac)
                          : nir_undef(&b, 1, 32);
            }
            nir_store_deref(&b, nd, nir_vec(&b, ch, 4),
                            (nir_intrinsic_write_mask(intr) << frac) & 0xf);
            nir_instr_remove(instr);
         } else {
            nir_def *val = nir_load_deref(&b, nd);
            const unsigned n = intr->def.num_components;
            nir_def_replace(&intr->def, nir_channels(&b, val, nir_component_mask(n) << frac));
         }
      }
   }
   nir_progress(true, impl, nir_metadata_control_flow);

   for (nir_variable *var : old_vars) {
      var->data.mode = nir_var_shader_temp;
      var->data.location = -1;
   }
   nir_fixup_deref_modes(nir);
   nir_opt_dce(nir);
   nir_remove_dead_variables(nir, nir_var_shader_temp, NULL);
   return true;
}

static void
gather_post_opt_cbvs_and_samplers(nir_shader *nir, uint32_t &used_cbv_mask,
                                  uint32_t &used_sampler_mask,
                                  unsigned &num_ubos, unsigned &num_textures,
                                  uint32_t &const_f_bytes)
{
   used_cbv_mask = 0;
   used_sampler_mask = 0;
   num_ubos = 0;
   num_textures = 0;
   const_f_bytes = 0;
   bool dynamic_c0 = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_ubo && nir_src_is_const(intr->src[0])) {
                  unsigned idx = nir_src_as_uint(intr->src[0]);
                  if (idx < 32)
                     used_cbv_mask |= 1u << idx;
                  num_ubos = MAX2(num_ubos, idx + 1);
                  if (idx == SM3_CBV_FLOAT) {
                     if (nir_src_is_const(intr->src[1])) {
                        uint32_t end = nir_src_as_uint(intr->src[1]) +
                                       intr->num_components * (intr->def.bit_size / 8u);
                        end = (end + 15u) & ~15u;
                        if (end > const_f_bytes)
                           const_f_bytes = end;
                     } else {
                        dynamic_c0 = true;
                     }
                  }
               }
            } else if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->texture_index < 32)
                  used_sampler_mask |= 1u << tex->texture_index;
               num_textures = MAX2(num_textures, tex->texture_index + 1);
            }
         }
      }
   }
   if (dynamic_c0)
      const_f_bytes = 0;
}

/* ======================================================================== */
/* FFP NIR helpers                                                          */
/* ======================================================================== */

static nir_def *
ubo_load_vec(nir_builder *b, unsigned offset_bytes, unsigned comps)
{
   nir_intrinsic_instr *load = nir_intrinsic_instr_create(b->shader, nir_intrinsic_load_ubo);
   load->num_components = comps;
   load->src[0] = nir_src_for_ssa(nir_imm_int(b, 0));
   load->src[1] = nir_src_for_ssa(nir_imm_int(b, (int)offset_bytes));
   nir_intrinsic_set_align(load, 4, 0);
   nir_intrinsic_set_range_base(load, offset_bytes);
   nir_intrinsic_set_range(load, comps * 4u);
   nir_def_init(&load->instr, &load->def, comps, 32);
   nir_builder_instr_insert(b, &load->instr);
   return &load->def;
}

static nir_def *
ubo_load_mat4_mul(nir_builder *b, unsigned mat_offset, nir_def *v4)
{
   nir_def *r0 = ubo_load_vec(b, mat_offset + 0, 4);
   nir_def *r1 = ubo_load_vec(b, mat_offset + 16, 4);
   nir_def *r2 = ubo_load_vec(b, mat_offset + 32, 4);
   nir_def *r3 = ubo_load_vec(b, mat_offset + 48, 4);
   return nir_vec4(b, nir_fdot4(b, v4, r0), nir_fdot4(b, v4, r1),
                   nir_fdot4(b, v4, r2), nir_fdot4(b, v4, r3));
}

static nir_def *
safe_normalize3(nir_builder *b, nir_def *v)
{
   nir_def *len2 = nir_fdot3(b, v, v);
   nir_def *inv = nir_frsq(b, nir_fmax(b, len2, nir_imm_float(b, 1e-20f)));
   return nir_bcsel(b, nir_flt(b, nir_imm_float(b, 1e-20f), len2),
                    nir_fmul(b, v, inv), nir_imm_vec3(b, 0.0f, 0.0f, 1.0f));
}

/* D3DTA_* constants (d3d9types.h) */
enum {
   TA_SELECTMASK     = 0x0f,
   TA_DIFFUSE        = 0x00,
   TA_CURRENT        = 0x01,
   TA_TEXTURE        = 0x02,
   TA_TFACTOR        = 0x03,
   TA_SPECULAR       = 0x04,
   TA_TEMP           = 0x05,
   TA_CONSTANT       = 0x06,
   TA_COMPLEMENT     = 0x10,
   TA_ALPHAREPLICATE = 0x20,
};

/* D3DTOP_* constants (d3d9types.h) */
enum {
   TOP_DISABLE                   = 1,
   TOP_SELECTARG1                = 2,
   TOP_SELECTARG2                = 3,
   TOP_MODULATE                  = 4,
   TOP_MODULATE2X                = 5,
   TOP_MODULATE4X                = 6,
   TOP_ADD                       = 7,
   TOP_ADDSIGNED                 = 8,
   TOP_ADDSIGNED2X               = 9,
   TOP_SUBTRACT                  = 10,
   TOP_ADDSMOOTH                 = 11,
   TOP_BLENDDIFFUSEALPHA         = 12,
   TOP_BLENDTEXTUREALPHA         = 13,
   TOP_BLENDFACTORALPHA          = 14,
   TOP_BLENDTEXTUREALPHAPM       = 15,
   TOP_BLENDCURRENTALPHA         = 16,
   TOP_PREMODULATE               = 17,
   TOP_MODULATEALPHA_ADDCOLOR    = 18,
   TOP_MODULATECOLOR_ADDALPHA    = 19,
   TOP_MODULATEINVALPHA_ADDCOLOR = 20,
   TOP_MODULATEINVCOLOR_ADDALPHA = 21,
   TOP_BUMPENVMAP                = 22,
   TOP_BUMPENVMAPLUMINANCE       = 23,
   TOP_DOTPRODUCT3               = 24,
   TOP_MULTIPLYADD               = 25,
   TOP_LERP                      = 26,
};

static nir_def *
ffp_get_arg(nir_builder *b, uint8_t arg, nir_def *diffuse, nir_def *current,
            nir_def *tex, nir_def *tfactor, nir_def *specular, nir_def *temp,
            nir_def *stage_const)
{
   nir_def *v = nullptr;
   switch (arg & TA_SELECTMASK) {
   case TA_DIFFUSE:  v = diffuse; break;
   case TA_CURRENT:  v = current; break;
   case TA_TEXTURE:  v = tex; break;
   case TA_TFACTOR:  v = tfactor; break;
   case TA_SPECULAR: v = specular; break;
   case TA_TEMP:     v = temp; break;
   case TA_CONSTANT: v = stage_const; break;
   default:          v = current; break;
   }
   if (arg & TA_ALPHAREPLICATE) {
      nir_def *a = nir_channel(b, v, 3);
      v = nir_vec4(b, a, a, a, a);
   }
   if (arg & TA_COMPLEMENT)
      v = nir_fsub(b, nir_imm_vec4(b, 1.0f, 1.0f, 1.0f, 1.0f), v);
   return v;
}

static nir_def *
ffp_eval_op_rgb(nir_builder *b, uint8_t op, nir_def *a0, nir_def *a1, nir_def *a2,
                nir_def *diffuse, nir_def *tex, nir_def *tfactor, nir_def *current)
{
   nir_def *c0 = nir_channels(b, a0, 0x7);
   nir_def *c1 = nir_channels(b, a1, 0x7);
   nir_def *c2 = nir_channels(b, a2, 0x7);
   nir_def *one3 = nir_imm_vec3(b, 1.0f, 1.0f, 1.0f);
   nir_def *half3 = nir_imm_vec3(b, 0.5f, 0.5f, 0.5f);
   nir_def *res = c1;

   switch (op) {
   case TOP_SELECTARG1: res = c1; break;
   case TOP_SELECTARG2: res = c2; break;
   case TOP_MODULATE:   res = nir_fmul(b, c1, c2); break;
   case TOP_MODULATE2X: res = nir_fmul_imm(b, nir_fmul(b, c1, c2), 2.0f); break;
   case TOP_MODULATE4X: res = nir_fmul_imm(b, nir_fmul(b, c1, c2), 4.0f); break;
   case TOP_ADD:        res = nir_fadd(b, c1, c2); break;
   case TOP_ADDSIGNED:  res = nir_fsub(b, nir_fadd(b, c1, c2), half3); break;
   case TOP_ADDSIGNED2X:
      res = nir_fmul_imm(b, nir_fsub(b, nir_fadd(b, c1, c2), half3), 2.0f);
      break;
   case TOP_SUBTRACT:   res = nir_fsub(b, c1, c2); break;
   case TOP_ADDSMOOTH:  res = nir_fsub(b, nir_fadd(b, c1, c2), nir_fmul(b, c1, c2)); break;
   case TOP_BLENDDIFFUSEALPHA:
      res = nir_flrp(b, c2, c1, nir_channel(b, diffuse, 3));
      break;
   case TOP_BLENDTEXTUREALPHA:
      res = nir_flrp(b, c2, c1, nir_channel(b, tex, 3));
      break;
   case TOP_BLENDFACTORALPHA:
      res = nir_flrp(b, c2, c1, nir_channel(b, tfactor, 3));
      break;
   case TOP_BLENDTEXTUREALPHAPM:
      res = nir_fadd(b, c1, nir_fmul(b, c2, nir_fsub_imm(b, 1.0f, nir_channel(b, tex, 3))));
      break;
   case TOP_BLENDCURRENTALPHA:
      res = nir_flrp(b, c2, c1, nir_channel(b, current, 3));
      break;
   case TOP_MODULATEALPHA_ADDCOLOR:
      res = nir_fadd(b, c1, nir_fmul(b, nir_channel(b, a1, 3), c2));
      break;
   case TOP_MODULATECOLOR_ADDALPHA:
      res = nir_fadd(b, nir_fmul(b, c1, c2), nir_channel(b, a1, 3));
      break;
   case TOP_MODULATEINVALPHA_ADDCOLOR:
      res = nir_fadd(b, c1, nir_fmul(b, nir_fsub_imm(b, 1.0f, nir_channel(b, a1, 3)), c2));
      break;
   case TOP_MODULATEINVCOLOR_ADDALPHA:
      res = nir_fadd(b, nir_fmul(b, nir_fsub(b, one3, c1), c2), nir_channel(b, a1, 3));
      break;
   case TOP_DOTPRODUCT3: {
      nir_def *d1 = nir_fsub(b, nir_fmul_imm(b, c1, 2.0f), one3);
      nir_def *d2 = nir_fsub(b, nir_fmul_imm(b, c2, 2.0f), one3);
      nir_def *dp = nir_fsat(b, nir_fdot3(b, d1, d2));
      res = nir_vec3(b, dp, dp, dp);
      break;
   }
   case TOP_MULTIPLYADD:
      res = nir_fadd(b, c0, nir_fmul(b, c1, c2));
      break;
   case TOP_LERP:
      res = nir_flrp(b, c2, c1, c0);
      break;
   default:
      res = c1;
      break;
   }
   return nir_fsat(b, res);
}

static nir_def *
ffp_eval_op_alpha(nir_builder *b, uint8_t op, nir_def *a0, nir_def *a1, nir_def *a2,
                  nir_def *diffuse, nir_def *tex, nir_def *tfactor, nir_def *current)
{
   nir_def *s0 = nir_channel(b, a0, 3);
   nir_def *s1 = nir_channel(b, a1, 3);
   nir_def *s2 = nir_channel(b, a2, 3);
   nir_def *res = s1;

   switch (op) {
   case TOP_SELECTARG1: res = s1; break;
   case TOP_SELECTARG2: res = s2; break;
   case TOP_MODULATE:   res = nir_fmul(b, s1, s2); break;
   case TOP_MODULATE2X: res = nir_fmul_imm(b, nir_fmul(b, s1, s2), 2.0f); break;
   case TOP_MODULATE4X: res = nir_fmul_imm(b, nir_fmul(b, s1, s2), 4.0f); break;
   case TOP_ADD:        res = nir_fadd(b, s1, s2); break;
   case TOP_ADDSIGNED:  res = nir_fadd_imm(b, nir_fadd(b, s1, s2), -0.5f); break;
   case TOP_ADDSIGNED2X:
      res = nir_fmul_imm(b, nir_fadd_imm(b, nir_fadd(b, s1, s2), -0.5f), 2.0f);
      break;
   case TOP_SUBTRACT:   res = nir_fsub(b, s1, s2); break;
   case TOP_ADDSMOOTH:  res = nir_fsub(b, nir_fadd(b, s1, s2), nir_fmul(b, s1, s2)); break;
   case TOP_BLENDDIFFUSEALPHA:
      res = nir_flrp(b, s2, s1, nir_channel(b, diffuse, 3));
      break;
   case TOP_BLENDTEXTUREALPHA:
      res = nir_flrp(b, s2, s1, nir_channel(b, tex, 3));
      break;
   case TOP_BLENDFACTORALPHA:
      res = nir_flrp(b, s2, s1, nir_channel(b, tfactor, 3));
      break;
   case TOP_BLENDTEXTUREALPHAPM:
      res = nir_fadd(b, s1, nir_fmul(b, s2, nir_fsub_imm(b, 1.0f, nir_channel(b, tex, 3))));
      break;
   case TOP_BLENDCURRENTALPHA:
      res = nir_flrp(b, s2, s1, nir_channel(b, current, 3));
      break;
   case TOP_DOTPRODUCT3: {
      nir_def *one3 = nir_imm_vec3(b, 1.0f, 1.0f, 1.0f);
      nir_def *d1 = nir_fsub(b, nir_fmul_imm(b, nir_channels(b, a1, 0x7), 2.0f), one3);
      nir_def *d2 = nir_fsub(b, nir_fmul_imm(b, nir_channels(b, a2, 0x7), 2.0f), one3);
      res = nir_fdot3(b, d1, d2);
      break;
   }
   case TOP_MULTIPLYADD:
      res = nir_fadd(b, s0, nir_fmul(b, s1, s2));
      break;
   case TOP_LERP:
      res = nir_flrp(b, s2, s1, s0);
      break;
   default:
      res = s1;
      break;
   }
   return nir_fsat(b, res);
}

static bool
stage_uses_texture(const Sm3FfpPsStageKey &s)
{
   if (s.tex_dim == SM3_FFP_TEX_NONE)
      return false;
   auto uses = [](uint8_t arg) { return (arg & TA_SELECTMASK) == TA_TEXTURE; };
   bool c = s.color_op != TOP_DISABLE &&
            (uses(s.color_arg0) || uses(s.color_arg1) || uses(s.color_arg2) ||
             s.color_op == TOP_BLENDTEXTUREALPHA || s.color_op == TOP_BLENDTEXTUREALPHAPM);
   bool a = s.alpha_op != TOP_DISABLE &&
            (uses(s.alpha_arg0) || uses(s.alpha_arg1) || uses(s.alpha_arg2) ||
             s.alpha_op == TOP_BLENDTEXTUREALPHA || s.alpha_op == TOP_BLENDTEXTUREALPHAPM);
   return c || a;
}

} /* anonymous namespace */

extern "C" struct nir_shader *
sm3_nir_translate(const uint32_t *code, size_t code_bytes,
                  const struct nir_shader_compiler_options *options,
                  bool enable_clip_planes,
                  struct Sm3ShaderMeta *meta,
                  char *why, size_t why_size)
{
   Failure fail{why, why_size, false};
   if (why && why_size)
      why[0] = '\0';
   if (meta)
      memset(meta, 0, sizeof(*meta));

   if (!code || code_bytes < 8 || !options) {
      fail.set("sm3: invalid shader input");
      return nullptr;
   }

   const uint32_t ver = code[0];
   const uint32_t type_tok = ver >> 16;
   if (type_tok != 0xffffu && type_tok != 0xfffeu) {
      fail.set("sm3: bad version token 0x%08x", ver);
      return nullptr;
   }
   const bool is_ps = (type_tok == 0xffffu);
   const mesa_shader_stage stage = is_ps ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX;
   if (meta) {
      meta->is_ps = is_ps;
      meta->major = (uint8_t)((ver >> 8) & 0xffu);
      meta->minor = (uint8_t)(ver & 0xffu);
   }

   FirstErrorLogger logger;
   ir::Builder builder;
   {
      sm3::Converter::Options opts = {};
      opts.name = "main";
      opts.includeDebugNames = false;
      opts.isSWVP = false;
      opts.fastFloatEmulation = false;
      opts.forceDynamicTextureType = false;

      util::ByteReader reader(reinterpret_cast<const unsigned char *>(code), code_bytes);
      sm3::Converter converter(reader, opts);
      if (!converter.convertShader(builder)) {
         fail.set("sm3 convertShader: %s", logger.first.empty() ? "failed" : logger.first.c_str());
         return nullptr;
      }
   }

   process_sm3_io_metadata(builder, is_ps, meta);

   {
      ir::CompileOptions compile_opts = {};
      compile_opts.min16Options.enableFloat16 = false;
      compile_opts.min16Options.enableInt16 = false;
      compile_opts.arithmeticOptions.lowerUdiv = true;
      compile_opts.resourceOptions.structuredCbv = false;
      compile_opts.cseOptions.relocateDescriptorLoad = true;
      compile_opts.descriptorIndexing.optimizeDescriptorIndexing = true;
      ir::legalizeIr(builder, compile_opts);
      if (!logger.first.empty()) {
         fail.set("sm3 legalizeIr: %s", logger.first.c_str());
         return nullptr;
      }
   }

   {
      ir::LowerIoPass pass(builder);
      pass.lowerSampleCountToSpecConstant(0u);
      pass.lowerLegacyBuiltInToCbv(ir::BuiltIn::eLegacyConstFloat,    0u, SM3_CBV_FLOAT);
      pass.lowerLegacyBuiltInToCbv(ir::BuiltIn::eLegacyConstInt,      0u, SM3_CBV_INT);
      pass.lowerLegacyBuiltInToCbv(ir::BuiltIn::eLegacyConstBool,     0u, SM3_CBV_BOOL);
      pass.lowerLegacyBuiltInToCbv(ir::BuiltIn::eLegacyAlphaTest,     0u, SM3_CBV_ALPHA_TEST);
      pass.lowerLegacyBuiltInToCbv(ir::BuiltIn::eLegacyFog,           0u, SM3_CBV_FOG);
      pass.lowerLegacyBuiltInToCbv(ir::BuiltIn::eLegacyClipPlanes,    0u, SM3_CBV_CLIP_PLANES);
      pass.lowerLegacyBuiltInToCbv(ir::BuiltIn::eLegacyPointArgs,     0u, SM3_CBV_POINT_ARGS);
      pass.lowerLegacyBuiltInToCbv(ir::BuiltIn::eLegacySamplerState,  0u, SM3_CBV_SAMPLER_STATE);
      pass.lowerLegacyBuiltInToCbv(ir::BuiltIn::eLegacyTextureStage,  0u, SM3_CBV_TEXTURE_STAGE);
   }

   std::vector<uint32_t> words;
   {
      Sm3RegisterMapping mapping;
      spirv::SpirvBuilder::Options spv_opts = {};
      spv_opts.includeDebugNames = false;
      spv_opts.dualSourceBlending = false;
      spv_opts.floatControls2 = false;
      spv_opts.maxCbvSize = 0;
      spv_opts.maxCbvCount = -1;
      spirv::SpirvBuilder spv_builder(builder, mapping, spv_opts);
      spv_builder.buildSpirvBinary();
      words = spv_builder.getSpirvBinary();
      if (!logger.first.empty() || words.size() < 5) {
         fail.set("sm3 spirv: %s", logger.first.empty() ? "empty binary" : logger.first.c_str());
         return nullptr;
      }
   }

   spirv_to_nir_options vtn_opts = {};
   vtn_opts.environment = NIR_SPIRV_VULKAN;
   vtn_opts.ubo_addr_format = nir_address_format_32bit_index_offset;
   vtn_opts.ssbo_addr_format = nir_address_format_32bit_index_offset;
   vtn_opts.phys_ssbo_addr_format = nir_address_format_64bit_global;
   vtn_opts.push_const_addr_format = nir_address_format_32bit_offset;
   vtn_opts.shared_addr_format = nir_address_format_32bit_offset;
   vtn_opts.global_addr_format = nir_address_format_64bit_global;
   vtn_opts.temp_addr_format = nir_address_format_32bit_offset;
   vtn_opts.constant_addr_format = nir_address_format_32bit_offset;
   vtn_opts.min_ubo_alignment = 16;
   vtn_opts.min_ssbo_alignment = 16;
   vtn_opts.skip_os_break_in_debug_build = true;
   vtn_opts.ignore_replacement = true;

   nir_spirv_specialization spec = {};
   spec.id = 0;
   spec.value.u32 = 1;

   nir_shader *nir = spirv_to_nir(words.data(), words.size(), &spec, 1, stage, "main",
                                  &vtn_opts, options);
   if (!nir) {
      fail.set("sm3 spirv_to_nir failed");
      return nullptr;
   }

   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_variable_mode(~0));
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_variable_mode(nir_var_shader_in | nir_var_shader_out | nir_var_system_value), NULL);
   if (!is_ps && !enable_clip_planes) {
      bool stripped = false;
      nir_foreach_variable_with_modes(var, nir, nir_var_shader_out) {
         if (var->data.location == VARYING_SLOT_CLIP_DIST0 ||
             var->data.location == VARYING_SLOT_CLIP_DIST1) {
            var->data.mode = nir_var_shader_temp;
            var->data.location = -1;
            stripped = true;
         }
      }
      if (stripped) {
         nir_fixup_deref_modes(nir);
         NIR_PASS(_, nir, nir_opt_dead_write_vars);
         NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_shader_temp, NULL);
      }
   }
   nir_gather_clip_cull_distance_sizes_from_vars(nir);

   uint32_t used_cbvs = 0, used_samplers = 0;
   unsigned num_ubos = 0, num_textures = 0;
   if (!sm3_lower_descriptors(nir, used_cbvs, used_samplers, num_ubos, num_textures, fail)) {
      ralloc_free(nir);
      return nullptr;
   }
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_variable_mode(nir_var_mem_ubo | nir_var_mem_ssbo),
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_variable_mode(nir_var_uniform | nir_var_image | nir_var_mem_ubo | nir_var_mem_ssbo), NULL);

   NIR_PASS(_, nir, nir_lower_continue_constructs);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_system_values);

   Sm3SysvalState sysvals;
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, sm3_lower_sysvals, nir_metadata_control_flow, &sysvals);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_system_value, NULL);

   if (!sm3_normalize_io(nir, fail)) {
      ralloc_free(nir);
      return nullptr;
   }

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out) {
      if (var->data.mode == nir_var_shader_out || stage == MESA_SHADER_VERTEX)
         var->data.interpolation = INTERP_MODE_FLAT;
      else if (stage == MESA_SHADER_FRAGMENT && var->data.interpolation == INTERP_MODE_NONE)
         var->data.interpolation = INTERP_MODE_SMOOTH;
   }

   if (nir->options->lower_int64_options)
      NIR_PASS(_, nir, nir_lower_int64);
   optimize_nir(nir);

   /* Recalculate actually-used CBVs and samplers after optimization/DCE. */
   uint32_t const_f_bytes = 0;
   gather_post_opt_cbvs_and_samplers(nir, used_cbvs, used_samplers, num_ubos, num_textures, const_f_bytes);

   if (stage == MESA_SHADER_FRAGMENT)
      nir->info.fs.untyped_color_outputs = true;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.num_ubos = MAX2(nir->info.num_ubos, num_ubos);
   if (nir->options->lower_uniforms_to_ubo)
      nir->info.first_ubo_is_default_ubo = true;
   nir->info.separate_shader = true;
   nir->info.num_textures = num_textures;

   if (meta) {
      meta->used_cbv_mask = used_cbvs;
      meta->used_sampler_mask = used_samplers;
      meta->const_f_bytes = const_f_bytes;
   }

   nir_validate_shader(nir, "sm3_nir_translate");
   return nir;
}

extern "C" struct nir_shader *
sm3_build_ffp_vs_nir(const struct Sm3FfpVsKey *key,
                     const struct nir_shader_compiler_options *options,
                     struct Sm3ShaderMeta *meta)
{
   if (!key || !options)
      return nullptr;
   if (meta) {
      memset(meta, 0, sizeof(*meta));
      meta->is_ps = false;
      meta->used_cbv_mask = 1u << 0;
   }

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, options, "d3d9_ffp_vs");
   nir_shader *nir = b.shader;

   auto add_vs_in = [&](uint8_t loc, uint8_t usage, uint8_t usage_idx, const char *name) -> nir_def * {
      nir_variable *v = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), name);
      v->data.location = VERT_ATTRIB_GENERIC0 + loc;
      v->data.driver_location = loc;
      if (meta && meta->num_vs_inputs < 32) {
         auto &e = meta->vs_inputs[meta->num_vs_inputs++];
         e.location = loc;
         e.usage = usage;
         e.usage_index = usage_idx;
         e.reserved = 0;
      }
      return nir_load_var(&b, v);
   };

   uint8_t next_loc = 0;
   nir_def *in_pos = add_vs_in(next_loc++, key->transformed ? SM3_USAGE_POSITIONT : SM3_USAGE_POSITION,
                               0, "in_pos");
   nir_def *in_nrm = key->has_normal
      ? add_vs_in(next_loc++, SM3_USAGE_NORMAL, 0, "in_normal")
      : nir_imm_vec4(&b, 0.0f, 0.0f, 1.0f, 0.0f);
   nir_def *in_diff = key->has_diffuse
      ? add_vs_in(next_loc++, SM3_USAGE_COLOR, 0, "in_color0")
      : nir_imm_vec4(&b, 1.0f, 1.0f, 1.0f, 1.0f);
   nir_def *in_spec = key->has_specular
      ? add_vs_in(next_loc++, SM3_USAGE_COLOR, 1, "in_color1")
      : nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);

   nir_def *in_tc[SM3_FFP_MAX_STAGES];
   for (unsigned i = 0; i < SM3_FFP_MAX_STAGES; i++) {
      if (key->texcoord_mask & (1u << i)) {
         char name[16];
         snprintf(name, sizeof(name), "in_tc%u", i);
         in_tc[i] = add_vs_in(next_loc++, SM3_USAGE_TEXCOORD, (uint8_t)i, name);
      } else {
         in_tc[i] = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);
      }
   }

   nir_def *clip_pos = nullptr;
   nir_def *eye_pos = nullptr;
   nir_def *eye_nrm = nir_channels(&b, in_nrm, 0x7);

   if (key->transformed) {
      /* Pre-transformed XYZRHW: convert screen (x,y,z,rhw) -> clip space.
       * viewport = (2/vp_w, 2/vp_h, vp_x, vp_y). */
      nir_def *vp = ubo_load_vec(&b, offsetof(Sm3FfpVsCbv, viewport), 4);
      nir_def *px = nir_channel(&b, in_pos, 0);
      nir_def *py = nir_channel(&b, in_pos, 1);
      nir_def *pz = nir_channel(&b, in_pos, 2);
      nir_def *rhw = nir_channel(&b, in_pos, 3);
      nir_def *ndc_x = nir_fadd_imm(&b, nir_fmul(&b, nir_fsub(&b, px, nir_channel(&b, vp, 2)),
                                                 nir_channel(&b, vp, 0)), -1.0f);
      nir_def *ndc_y = nir_fsub(&b, nir_imm_float(&b, 1.0f),
                                nir_fmul(&b, nir_fsub(&b, py, nir_channel(&b, vp, 3)),
                                         nir_channel(&b, vp, 1)));
      nir_def *w = nir_bcsel(&b, nir_fneu(&b, rhw, nir_imm_float(&b, 0.0f)),
                             nir_frcp(&b, rhw), nir_imm_float(&b, 1.0f));
      clip_pos = nir_vec4(&b, nir_fmul(&b, ndc_x, w), nir_fmul(&b, ndc_y, w),
                          nir_fmul(&b, pz, w), w);
      eye_pos = nir_vec4(&b, px, py, pz, nir_imm_float(&b, 1.0f));
   } else {
      nir_def *pos4 = nir_vec4(&b, nir_channel(&b, in_pos, 0), nir_channel(&b, in_pos, 1),
                               nir_channel(&b, in_pos, 2), nir_imm_float(&b, 1.0f));
      clip_pos = ubo_load_mat4_mul(&b, offsetof(Sm3FfpVsCbv, wvp), pos4);
      eye_pos = ubo_load_mat4_mul(&b, offsetof(Sm3FfpVsCbv, wv), pos4);
      if (key->has_normal) {
         nir_def *n4 = nir_vec4(&b, nir_channel(&b, in_nrm, 0), nir_channel(&b, in_nrm, 1),
                                nir_channel(&b, in_nrm, 2), nir_imm_float(&b, 0.0f));
         eye_nrm = nir_channels(&b, ubo_load_mat4_mul(&b, offsetof(Sm3FfpVsCbv, wv_inv_t), n4), 0x7);
         if (key->normalize_normals)
            eye_nrm = safe_normalize3(&b, eye_nrm);
      }
   }

   /* Emit gl_Position */
   {
      nir_variable *out_pos = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      out_pos->data.location = VARYING_SLOT_POS;
      out_pos->data.driver_location = VARYING_SLOT_POS;
      nir_store_var(&b, out_pos, clip_pos, 0xf);
   }

   /* Vertex lighting */
   nir_def *out_diff = in_diff;
   nir_def *out_spec = in_spec;

   if (!key->transformed && key->lighting_enable) {
      auto pick_mat = [&](uint32_t src, unsigned mat_off) -> nir_def * {
         if (key->color_vertex) {
            if (src == SM3_FFP_MCS_COLOR1 && key->has_diffuse)
               return in_diff;
            if (src == SM3_FFP_MCS_COLOR2 && key->has_specular)
               return in_spec;
         }
         return ubo_load_vec(&b, mat_off, 4);
      };

      nir_def *mat_diff = pick_mat(key->diffuse_src, offsetof(Sm3FfpVsCbv, mat_diffuse));
      nir_def *mat_amb  = pick_mat(key->ambient_src, offsetof(Sm3FfpVsCbv, mat_ambient));
      nir_def *mat_spec_raw = ubo_load_vec(&b, offsetof(Sm3FfpVsCbv, mat_specular), 4);
      nir_def *mat_spec = (key->color_vertex && key->specular_src == SM3_FFP_MCS_COLOR1 && key->has_diffuse)
         ? in_diff
         : ((key->color_vertex && key->specular_src == SM3_FFP_MCS_COLOR2 && key->has_specular)
            ? in_spec : mat_spec_raw);
      nir_def *mat_emis = pick_mat(key->emissive_src, offsetof(Sm3FfpVsCbv, mat_emissive));
      nir_def *mat_power = nir_channel(&b, mat_spec_raw, 3);
      nir_def *glob_amb = ubo_load_vec(&b, offsetof(Sm3FfpVsCbv, global_ambient), 4);

      nir_def *diff_acc = nir_fadd(&b, nir_channels(&b, mat_emis, 0x7),
                                   nir_fmul(&b, nir_channels(&b, mat_amb, 0x7),
                                            nir_channels(&b, glob_amb, 0x7)));
      nir_def *spec_acc = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);

      nir_def *eye_pos3 = nir_channels(&b, eye_pos, 0x7);
      nir_def *view_dir = key->local_viewer
         ? safe_normalize3(&b, nir_fneg(&b, eye_pos3))
         : nir_imm_vec3(&b, 0.0f, 0.0f, -1.0f); /* D3D9 LH: eye looks down +Z, toward viewer is -Z */

      for (unsigned li = 0; li < SM3_FFP_MAX_LIGHTS; li++) {
         if (!(key->active_lights_mask & (1u << li)))
            continue;
         const unsigned base = offsetof(Sm3FfpVsCbv, lights) + li * sizeof(Sm3FfpLightCbv);
         nir_def *l_diff = nir_channels(&b, ubo_load_vec(&b, base + offsetof(Sm3FfpLightCbv, diffuse), 4), 0x7);
         nir_def *l_spec = nir_channels(&b, ubo_load_vec(&b, base + offsetof(Sm3FfpLightCbv, specular), 4), 0x7);
         nir_def *l_amb  = nir_channels(&b, ubo_load_vec(&b, base + offsetof(Sm3FfpLightCbv, ambient), 4), 0x7);
         nir_def *l_dir_raw = ubo_load_vec(&b, base + offsetof(Sm3FfpLightCbv, direction), 4);
         nir_def *l_pos_raw = ubo_load_vec(&b, base + offsetof(Sm3FfpLightCbv, position), 4);

         nir_def *L = nullptr;
         nir_def *att = nir_imm_float(&b, 1.0f);

         if (key->light_type[li] == 3 /* D3DLIGHT_DIRECTIONAL */) {
            L = nir_fneg(&b, nir_channels(&b, l_dir_raw, 0x7));
         } else {
            /* Point or Spot */
            nir_def *delta = nir_fsub(&b, nir_channels(&b, l_pos_raw, 0x7), eye_pos3);
            nir_def *dist2 = nir_fdot3(&b, delta, delta);
            nir_def *dist = nir_fsqrt(&b, nir_fmax(&b, dist2, nir_imm_float(&b, 1e-20f)));
            L = nir_fmul(&b, delta, nir_frcp(&b, dist));

            nir_def *att_v = ubo_load_vec(&b, base + offsetof(Sm3FfpLightCbv, atten), 4);
            nir_def *denom = nir_fadd(&b, nir_channel(&b, att_v, 0),
                                      nir_fmul(&b, dist,
                                               nir_fadd(&b, nir_channel(&b, att_v, 1),
                                                        nir_fmul(&b, dist, nir_channel(&b, att_v, 2)))));
            att = nir_frcp(&b, nir_fmax(&b, denom, nir_imm_float(&b, 1e-20f)));
            nir_def *in_range = nir_fge(&b, nir_channel(&b, l_pos_raw, 3), dist);
            att = nir_bcsel(&b, in_range, att, nir_imm_float(&b, 0.0f));

            if (key->light_type[li] == 2 /* D3DLIGHT_SPOT */) {
               nir_def *spot_v = ubo_load_vec(&b, base + offsetof(Sm3FfpLightCbv, spot), 4);
               nir_def *rho = nir_fdot3(&b, nir_fneg(&b, L), nir_channels(&b, l_dir_raw, 0x7));
               nir_def *cos_phi = nir_channel(&b, spot_v, 0);
               nir_def *inv_diff = nir_channel(&b, spot_v, 1);
               nir_def *t = nir_fsat(&b, nir_fmul(&b, nir_fsub(&b, rho, cos_phi), inv_diff));
               nir_def *falloff = nir_channel(&b, l_dir_raw, 3);
               nir_def *spot_f = nir_fpow(&b, nir_fmax(&b, t, nir_imm_float(&b, 0.0f)), falloff);
               spot_f = nir_bcsel(&b, nir_flt(&b, cos_phi, rho), spot_f, nir_imm_float(&b, 0.0f));
               att = nir_fmul(&b, att, spot_f);
            }
         }

         nir_def *ndotl = nir_fmax(&b, nir_fdot3(&b, eye_nrm, L), nir_imm_float(&b, 0.0f));
         nir_def *contrib = nir_fadd(&b, nir_fmul(&b, nir_channels(&b, mat_amb, 0x7), l_amb),
                                     nir_fmul(&b, nir_fmul(&b, nir_channels(&b, mat_diff, 0x7), l_diff), ndotl));
         diff_acc = nir_fadd(&b, diff_acc, nir_fmul(&b, contrib, att));

         if (key->specular_enable) {
            nir_def *H = safe_normalize3(&b, nir_fadd(&b, L, view_dir));
            nir_def *ndoth = nir_fmax(&b, nir_fdot3(&b, eye_nrm, H), nir_imm_float(&b, 0.0f));
            nir_def *sf = nir_bcsel(&b, nir_flt(&b, nir_imm_float(&b, 0.0f), ndotl),
                                    nir_fpow(&b, ndoth, nir_fmax(&b, mat_power, nir_imm_float(&b, 0.001f))),
                                    nir_imm_float(&b, 0.0f));
            nir_def *sc = nir_fmul(&b, nir_fmul(&b, nir_channels(&b, mat_spec, 0x7), l_spec),
                                   nir_fmul(&b, sf, att));
            spec_acc = nir_fadd(&b, spec_acc, sc);
         }
      }

      diff_acc = nir_fsat(&b, diff_acc);
      spec_acc = nir_fsat(&b, spec_acc);
      out_diff = nir_vec4(&b, nir_channel(&b, diff_acc, 0), nir_channel(&b, diff_acc, 1),
                          nir_channel(&b, diff_acc, 2), nir_fsat(&b, nir_channel(&b, mat_diff, 3)));
      out_spec = nir_vec4(&b, nir_channel(&b, spec_acc, 0), nir_channel(&b, spec_acc, 1),
                          nir_channel(&b, spec_acc, 2), nir_imm_float(&b, 1.0f));
   }

   /* Store COLOR0 (loc 9) and COLOR1 (loc 10) */
   auto store_varying = [&](uint32_t loc, const char *name, nir_def *val) {
      nir_variable *v = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), name);
      v->data.location = VARYING_SLOT_VAR0 + loc;
      v->data.driver_location = loc;
      v->data.interpolation = INTERP_MODE_FLAT;
      nir_store_var(&b, v, val, 0xf);
   };

   store_varying(SM3_FF_LOC_COLOR0, "out_color0", out_diff);
   if (key->specular_enable || key->has_specular)
      store_varying(SM3_FF_LOC_COLOR1, "out_color1", out_spec);

   /* Texture coordinates (loc 1..8) */
   for (unsigned s = 0; s < SM3_FFP_MAX_STAGES; s++) {
      const uint8_t idx = key->texcoord_idx[s] & 7u;
      const uint8_t tg = key->texgen[s];
      const uint8_t xform = key->tex_transform[s];
      const bool needed = (key->texcoord_mask & (1u << idx)) || tg != 0;
      if (!needed)
         continue;

      nir_def *tc = in_tc[idx];
      if (!key->transformed && tg != 0) {
         if (tg == 1 /* CAMERASPACENORMAL */) {
            tc = nir_vec4(&b, nir_channel(&b, eye_nrm, 0), nir_channel(&b, eye_nrm, 1),
                          nir_channel(&b, eye_nrm, 2), nir_imm_float(&b, 1.0f));
         } else if (tg == 2 /* CAMERASPACEPOSITION */) {
            tc = nir_vec4(&b, nir_channel(&b, eye_pos, 0), nir_channel(&b, eye_pos, 1),
                          nir_channel(&b, eye_pos, 2), nir_imm_float(&b, 1.0f));
         } else if (tg == 3 /* CAMERASPACEREFLECTIONVECTOR */) {
            nir_def *u = safe_normalize3(&b, nir_channels(&b, eye_pos, 0x7));
            nir_def *r = nir_fsub(&b, u, nir_fmul(&b, eye_nrm,
                                                  nir_fmul_imm(&b, nir_fdot3(&b, eye_nrm, u), 2.0f)));
            tc = nir_vec4(&b, nir_channel(&b, r, 0), nir_channel(&b, r, 1),
                          nir_channel(&b, r, 2), nir_imm_float(&b, 1.0f));
         }
      }
      if ((xform & 0x7f) != 0) {
         const unsigned mat_off = offsetof(Sm3FfpVsCbv, tex_mat) + s * 64u;
         tc = ubo_load_mat4_mul(&b, mat_off, tc);
      }

      char name[16];
      snprintf(name, sizeof(name), "out_tc%u", s);
      store_varying(SM3_FF_LOC_TEXCOORD0 + s, name, tc);
   }

   /* Vertex fog (loc 11) */
   if (key->fog_enable) {
      nir_def *fog_f = nir_channel(&b, out_spec, 3);
      if (!key->transformed && key->fog_mode != 0) {
         nir_def *fp = ubo_load_vec(&b, offsetof(Sm3FfpVsCbv, fog_params), 4);
         nir_def *d = key->fog_range
            ? nir_fsqrt(&b, nir_fdot3(&b, nir_channels(&b, eye_pos, 0x7),
                                      nir_channels(&b, eye_pos, 0x7)))
            : nir_fabs(&b, nir_channel(&b, eye_pos, 2));
         if (key->fog_mode == 3 /* LINEAR */) {
            fog_f = nir_fmul(&b, nir_fsub(&b, nir_channel(&b, fp, 0), d),
                             nir_channel(&b, fp, 1));
         } else {
            nir_def *x = nir_fmul(&b, d, nir_channel(&b, fp, 2));
            if (key->fog_mode == 2 /* EXP2 */)
               x = nir_fmul(&b, x, x);
            fog_f = nir_fexp2(&b, nir_fmul_imm(&b, x, -1.442695041f));
         }
      }
      fog_f = nir_fsat(&b, fog_f);
      store_varying(SM3_FF_LOC_FOG0, "out_fog0",
                    nir_vec4(&b, fog_f, fog_f, fog_f, fog_f));
   }

   /* User clip planes */
   if (!key->transformed && key->clip_plane_mask) {
      unsigned num_clip = 0;
      for (unsigned i = 0; i < 6; i++)
         if (key->clip_plane_mask & (1u << i))
            num_clip = i + 1;
      nir_variable *clip_var = nir_variable_create(
         nir, nir_var_shader_out, glsl_array_type(glsl_float_type(), num_clip, 0), "gl_ClipDistance");
      clip_var->data.location = VARYING_SLOT_CLIP_DIST0;
      clip_var->data.compact = 1;
      for (unsigned i = 0; i < num_clip; i++) {
         nir_def *dist = nir_imm_float(&b, 1.0f);
         if (key->clip_plane_mask & (1u << i)) {
            nir_def *plane = ubo_load_vec(&b, offsetof(Sm3FfpVsCbv, clip_planes) + i * 16u, 4);
            dist = nir_fdot4(&b, clip_pos, plane);
         }
         nir_deref_instr *deref = nir_build_deref_array_imm(&b, nir_build_deref_var(&b, clip_var), i);
         nir_store_deref(&b, deref, dist, 0x1);
      }
      nir->info.clip_distance_array_size = num_clip;
   }

   optimize_nir(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.num_ubos = 1;
   if (nir->options->lower_uniforms_to_ubo)
      nir->info.first_ubo_is_default_ubo = true;
   nir->info.separate_shader = true;
   nir_validate_shader(nir, "sm3_build_ffp_vs_nir");
   return nir;
}

extern "C" struct nir_shader *
sm3_build_ffp_ps_nir(const struct Sm3FfpPsKey *key,
                     const struct nir_shader_compiler_options *options,
                     struct Sm3ShaderMeta *meta)
{
   if (!key || !options)
      return nullptr;
   if (meta) {
      memset(meta, 0, sizeof(*meta));
      meta->is_ps = true;
      meta->used_cbv_mask = 1u << 0;
   }

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, options, "d3d9_ffp_ps");
   nir_shader *nir = b.shader;

   const enum glsl_interp_mode color_interp =
      key->flat_shade ? INTERP_MODE_FLAT : INTERP_MODE_SMOOTH;

   auto load_varying = [&](uint32_t loc, const char *name, enum glsl_interp_mode interp) -> nir_def * {
      nir_variable *v = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), name);
      v->data.location = VARYING_SLOT_VAR0 + loc;
      v->data.driver_location = loc;
      v->data.interpolation = interp;
      return nir_load_var(&b, v);
   };

   nir_def *diffuse = load_varying(SM3_FF_LOC_COLOR0, "in_color0", color_interp);
   nir_def *specular = key->specular_enable
      ? load_varying(SM3_FF_LOC_COLOR1, "in_color1", color_interp)
      : nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   nir_def *tfactor = ubo_load_vec(&b, offsetof(Sm3FfpPsCbv, texture_factor), 4);

   nir_def *current = diffuse;
   nir_def *temp = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   uint32_t used_samplers = 0;
   unsigned num_textures = 0;

   for (unsigned s = 0; s < SM3_FFP_MAX_STAGES; s++) {
      const Sm3FfpPsStageKey &st = key->stages[s];
      if (st.color_op == TOP_DISABLE)
         break;

      nir_def *tex_val = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);
      if (stage_uses_texture(st)) {
         char tc_name[16];
         snprintf(tc_name, sizeof(tc_name), "in_tc%u", s);
         nir_def *tc = load_varying(SM3_FF_LOC_TEXCOORD0 + s, tc_name, INTERP_MODE_SMOOTH);

         enum glsl_sampler_dim dim = GLSL_SAMPLER_DIM_2D;
         unsigned coord_comps = 2;
         if (st.tex_dim == SM3_FFP_TEX_CUBE) {
            dim = GLSL_SAMPLER_DIM_CUBE;
            coord_comps = 3;
         } else if (st.tex_dim == SM3_FFP_TEX_3D) {
            dim = GLSL_SAMPLER_DIM_3D;
            coord_comps = 3;
         }

         nir_def *coord = nir_channels(&b, tc, nir_component_mask(coord_comps));
         if (st.projected) {
            nir_def *proj = nir_channel(&b, tc, coord_comps < 3 ? 2 : 3);
            coord = nir_fdiv(&b, coord, proj);
         }

         nir_tex_instr *tex = nir_tex_instr_create(nir, 1);
         tex->op = nir_texop_tex;
         tex->sampler_dim = dim;
         tex->coord_components = coord_comps;
         tex->dest_type = nir_type_float32;
         tex->texture_index = s;
         tex->sampler_index = s;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         tex_val = &tex->def;
         used_samplers |= 1u << s;
         num_textures = MAX2(num_textures, s + 1);
      }

      nir_def *stage_const = ubo_load_vec(
         &b, offsetof(Sm3FfpPsCbv, stage_const) + s * 16u, 4);

      nir_def *ca0 = ffp_get_arg(&b, st.color_arg0, diffuse, current, tex_val, tfactor, specular, temp, stage_const);
      nir_def *ca1 = ffp_get_arg(&b, st.color_arg1, diffuse, current, tex_val, tfactor, specular, temp, stage_const);
      nir_def *ca2 = ffp_get_arg(&b, st.color_arg2, diffuse, current, tex_val, tfactor, specular, temp, stage_const);
      nir_def *rgb = ffp_eval_op_rgb(&b, st.color_op, ca0, ca1, ca2, diffuse, tex_val, tfactor, current);

      nir_def *alpha = nir_channel(&b, current, 3);
      if (st.alpha_op != TOP_DISABLE) {
         nir_def *aa0 = ffp_get_arg(&b, st.alpha_arg0, diffuse, current, tex_val, tfactor, specular, temp, stage_const);
         nir_def *aa1 = ffp_get_arg(&b, st.alpha_arg1, diffuse, current, tex_val, tfactor, specular, temp, stage_const);
         nir_def *aa2 = ffp_get_arg(&b, st.alpha_arg2, diffuse, current, tex_val, tfactor, specular, temp, stage_const);
         alpha = ffp_eval_op_alpha(&b, st.alpha_op, aa0, aa1, aa2, diffuse, tex_val, tfactor, current);
      }

      nir_def *stage_out = nir_vec4(&b, nir_channel(&b, rgb, 0), nir_channel(&b, rgb, 1),
                                    nir_channel(&b, rgb, 2), alpha);
      if (st.result_arg == TA_TEMP)
         temp = stage_out;
      else
         current = stage_out;
   }

   /* Add specular */
   if (key->specular_enable) {
      nir_def *rgb = nir_fsat(&b, nir_fadd(&b, nir_channels(&b, current, 0x7),
                                           nir_channels(&b, specular, 0x7)));
      current = nir_vec4(&b, nir_channel(&b, rgb, 0), nir_channel(&b, rgb, 1),
                         nir_channel(&b, rgb, 2), nir_channel(&b, current, 3));
   }

   /* Fog */
   if (key->fog_enable) {
      nir_def *fog_f = nullptr;
      if (key->fog_table_mode == 0) {
         fog_f = nir_channel(&b, load_varying(SM3_FF_LOC_FOG0, "in_fog0", INTERP_MODE_SMOOTH), 0);
      } else {
         nir_variable *pos_var = nir_create_variable_with_location(
            nir, nir_var_shader_in, VARYING_SLOT_POS, glsl_vec4_type());
         pos_var->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
         pos_var->data.driver_location = VARYING_SLOT_POS;
         nir_def *d = nir_channel(&b, nir_load_var(&b, pos_var), 2);
         nir_def *fp = ubo_load_vec(&b, offsetof(Sm3FfpPsCbv, fog_params), 4);
         if (key->fog_table_mode == 3) {
            fog_f = nir_fmul(&b, nir_fsub(&b, nir_channel(&b, fp, 0), d), nir_channel(&b, fp, 1));
         } else {
            nir_def *x = nir_fmul(&b, d, nir_channel(&b, fp, 2));
            if (key->fog_table_mode == 2)
               x = nir_fmul(&b, x, x);
            fog_f = nir_fexp2(&b, nir_fmul_imm(&b, x, -1.442695041f));
         }
      }
      fog_f = nir_fsat(&b, fog_f);
      nir_def *fog_col = nir_channels(&b, ubo_load_vec(&b, offsetof(Sm3FfpPsCbv, fog_color), 4), 0x7);
      nir_def *rgb = nir_flrp(&b, fog_col, nir_channels(&b, current, 0x7), fog_f);
      current = nir_vec4(&b, nir_channel(&b, rgb, 0), nir_channel(&b, rgb, 1),
                         nir_channel(&b, rgb, 2), nir_channel(&b, current, 3));
   }

   /* Alpha test (D3DCMPFUNC: 1=NEVER, 2=LESS, 3=EQUAL, 4=LESSEQUAL,
    * 5=GREATER, 6=NOTEQUAL, 7=GREATEREQUAL, 8=ALWAYS) */
   if (key->alpha_test_enable && key->alpha_func != 8) {
      nir_def *a = nir_channel(&b, current, 3);
      nir_def *aref = nir_channel(&b, ubo_load_vec(&b, offsetof(Sm3FfpPsCbv, fog_params), 4), 3);
      nir_def *pass = nullptr;
      switch (key->alpha_func) {
      case 1: pass = nir_imm_false(&b); break;
      case 2: pass = nir_flt(&b, a, aref); break;
      case 3: pass = nir_feq(&b, a, aref); break;
      case 4: pass = nir_fge(&b, aref, a); break;
      case 5: pass = nir_flt(&b, aref, a); break;
      case 6: pass = nir_fneu(&b, a, aref); break;
      case 7: pass = nir_fge(&b, a, aref); break;
      default: pass = nir_imm_true(&b); break;
      }
      nir_discard_if(&b, nir_inot(&b, pass));
   }

   nir_variable *out_col = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "out_0");
   out_col->data.location = FRAG_RESULT_DATA0;
   out_col->data.driver_location = 0;
   nir_store_var(&b, out_col, current, 0xf);

   optimize_nir(nir);

   uint32_t post_cbvs = 0, post_smps = 0, post_cf_bytes = 0;
   unsigned num_ubos = 0, post_tex = 0;
   gather_post_opt_cbvs_and_samplers(nir, post_cbvs, post_smps, num_ubos, post_tex, post_cf_bytes);

   nir->info.fs.untyped_color_outputs = true;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.num_ubos = MAX2(nir->info.num_ubos, num_ubos);
   if (nir->options->lower_uniforms_to_ubo)
      nir->info.first_ubo_is_default_ubo = true;
   nir->info.separate_shader = true;
   nir->info.num_textures = MAX2(num_textures, post_tex);

   if (meta) {
      meta->used_cbv_mask = post_cbvs;
      meta->used_sampler_mask = used_samplers | post_smps;
   }

   nir_validate_shader(nir, "sm3_build_ffp_ps_nir");
   return nir;
}
