/* SPDX-License-Identifier: MIT */

/*
 * DxbcNir.cpp --
 *    DXBC -> SPIR-V (dxbc-spirv) -> NIR (spirv_to_nir) for the d3d10umd
 *    frontend, an alternative to ShaderTGSI.c + tgsi_to_nir(). See DxbcNir.h.
 *
 *    The result must be what the Gallium driver gets from the TGSI path, so
 *    that a shader from either path links with one from the other:
 *
 *    - shader I/O stays in variables (not lowered), one vec4 float variable
 *      per D3D register: VS input v# at VERT_ATTRIB_GENERIC0 + # with
 *      driver_location #, varying o#/v# at VARYING_SLOT_VAR0 + #, pixel
 *      shader output o# at FRAG_RESULT_DATA0 + #;
 *    - system values where tgsi_to_nir puts them (VARYING_SLOT_POS input for
 *      SV_Position in a pixel shader, VARYING_SLOT_PRIMITIVE_ID input for a
 *      pixel shader's SV_PrimitiveID, load_vertex_id / load_instance_id
 *      without the base);
 *    - constant buffer cb# read with load_ubo(#, byte offset);
 *    - texture instructions with texture_index == sampler_index == the
 *      texture unit of the TGSI path (Shader_tex_slots);
 *    - stream output as nir->xfb_info (as tgsi_to_nir_add_stream_output).
 */

#include "DxbcNir.h"

#include <cstdarg>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "dxbc/dxbc_container.h"
#include "dxbc/dxbc_converter.h"
#include "dxbc/dxbc_signature.h"
#include "ir/ir_builder.h"
#include "ir/ir_legalize.h"
#include "ir/passes/ir_pass_lower_io.h"
#include "spirv/spirv_builder.h"
#include "spirv/spirv_mapping.h"
#include "util/util_byte_stream.h"
#include "util/util_log.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_deref.h"
#include "compiler/nir/nir_xfb_info.h"
#include "compiler/spirv/nir_spirv.h"
#include "pipe/p_state.h"
#include "util/os_misc.h"
#include "util/ralloc.h"

#ifdef HAVE_DXIL_SPIRV
#include "dxil_spirv_c.h"
#include "DxilHull.h"
#endif

#ifdef _WIN32
#include <windows.h>
#endif
#include "sunxi_float64_spv.h"

using namespace dxbc_spv;

namespace {

/* Descriptor sets of the SPIR-V module: one per D3D register kind, binding =
 * register number (register space 0 only, shader model 5.0 and older). */
enum DescriptorKind : uint32_t {
   SET_CBV = 0,
   SET_SRV = 1,
   SET_SAMPLER = 2,
   SET_UAV = 3,
   SET_OTHER = 4,
   SET_UAV_COUNTER = 5,
};

class RegisterMapping : public spirv::ResourceMapping {
public:
   bool spaces_used = false;

   spirv::DescriptorBinding mapDescriptor(ir::ScalarType type, uint32_t regSpace,
                                          uint32_t regIndex) override
   {
      spirv::DescriptorBinding binding;
      if (regSpace)
         spaces_used = true;
      switch (type) {
      case ir::ScalarType::eCbv: binding.set = SET_CBV; break;
      case ir::ScalarType::eSrv: binding.set = SET_SRV; break;
      case ir::ScalarType::eSampler: binding.set = SET_SAMPLER; break;
      case ir::ScalarType::eUav: binding.set = SET_UAV; break;
      case ir::ScalarType::eUavCounter: binding.set = SET_UAV_COUNTER; break;
      default: binding.set = SET_OTHER; break;
      }
      binding.binding = regIndex;
      return binding;
   }

   uint32_t mapPushData(ir::ShaderStageMask) override
   {
      return 0;
   }
};

/* dxbc-spirv logs per thread: keep the first error as the reason. */
class FirstErrorLogger : public util::Logger {
public:
   std::string first;

   void message(util::LogLevel severity, const char *msg) override
   {
      if (severity >= util::LogLevel::eError && first.empty())
         first = msg;
   }

   util::LogLevel getMinimumSeverity() override
   {
      return util::LogLevel::eError;
   }
};

struct Failure {
   char *why;
   size_t size;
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

/* D3D10_SB_NAME -> the signature chunk's system value (D3D_NAME). Equal for
 * 0..10; the tessellation factors of D3D11 are one name per kind there,
 * told apart by the semantic index. */
static bool
signature_sysval(uint32_t name, dxbc::SignatureSysval *sv, uint32_t *semantic_index)
{
   *semantic_index = 0;
   if (name <= 10) {
      *sv = dxbc::SignatureSysval(name);
      return true;
   }
   switch (name) {
   case 11: case 12: case 13: case 14:   /* FINAL_QUAD_{U,V}_EQ_{0,1}_EDGE_TESSFACTOR */
      *sv = dxbc::SignatureSysval::eQuadEdgeTessFactor;
      *semantic_index = name - 11;
      return true;
   case 15: case 16:                     /* FINAL_QUAD_{U,V}_INSIDE_TESSFACTOR */
      *sv = dxbc::SignatureSysval::eQuadInsideTessFactor;
      *semantic_index = name - 15;
      return true;
   case 17: case 18: case 19:            /* FINAL_TRI_{U,V,W}_EQ_0_EDGE_TESSFACTOR */
      *sv = dxbc::SignatureSysval::eTriEdgeTessFactor;
      *semantic_index = name - 17;
      return true;
   case 20:
      *sv = dxbc::SignatureSysval::eTriInsideTessFactor;
      return true;
   case 21:
      *sv = dxbc::SignatureSysval::eLineDetailTessFactor;
      return true;
   case 22:
      *sv = dxbc::SignatureSysval::eLineDensityTessFactor;
      return true;
   default:
      /* Not a register system value (a pixel shader target, say). */
      *sv = dxbc::SignatureSysval::eNone;
      return true;
   }
}

/*
 * A signature chunk from DDI entries. The DDI gives register, mask and
 * system value only. dxbc-spirv reads from an entry: the register and mask
 * (which variables to declare), the system value, the component type (the
 * variable type; float here, as the TGSI path makes every register a float
 * vec4 -- the bits are the same, the pixel shader declares integer inputs
 * constant-interpolated in its own code), the used-component mask (inputs:
 * set to the declared mask so nothing is dropped; outputs: 0) and, for clip
 * and cull distances only, the semantic index (which four distances a
 * register holds: numbered here in register order, as fxc assigns them).
 * Semantic names serve debug names only and are made up.
 */
static bool
add_signature(util::ByteWriter &writer, const char *tag,
              const struct dxbc_nir_signature_entry *entries, unsigned count, bool input)
{
   dxbc::Signature sig{util::FourCC(tag)};
   for (unsigned i = 0; i < count; i++) {
      const struct dxbc_nir_signature_entry *e = &entries[i];
      dxbc::SignatureSysval sv;
      uint32_t semantic_index;
      signature_sysval(e->system_value, &sv, &semantic_index);
      if (input && (e->system_value == 2 || e->system_value == 3))
         sv = dxbc::SignatureSysval::eNone;   /* plain_distance_inputs() */
      const char *name = "TEXCOORD";
      if (sv == dxbc::SignatureSysval::eClipDistance || sv == dxbc::SignatureSysval::eCullDistance) {
         name = sv == dxbc::SignatureSysval::eClipDistance ? "SV_ClipDistance" : "SV_CullDistance";
         for (unsigned j = 0; j < count; j++) {
            if (entries[j].system_value == e->system_value &&
                (entries[j].reg < e->reg || (entries[j].reg == e->reg && (entries[j].mask & 0xf) < (e->mask & 0xf))))
               semantic_index++;
         }
      } else if (sv != dxbc::SignatureSysval::eNone) {
         name = "SV_Value";
      } else {
         semantic_index = e->reg;
      }
      uint32_t mask = e->mask & 0xf;
      if (input)
         mask |= mask << 8;
      sig.add(dxbc::SignatureEntry(name, semantic_index, int32_t(e->reg), 0, mask, sv,
                                   ir::ScalarType::eF32));
   }
   return sig.write(writer);
}

/* The output signature with the system values that the code declares: the
 * runtime gives a geometry shader whose output nothing reads an empty one. */
static std::vector<dxbc_nir_signature_entry>
named_outputs(const struct dxbc_nir_input *in)
{
   std::vector<dxbc_nir_signature_entry> outputs(in->outputs, in->outputs + in->num_outputs);
   const uint32_t *code = in->code, length = code[1], type = code[0] >> 16;
   if (type != 1u && type != 2u && type != 4u)            /* vertex, geometry, domain shader */
      return outputs;
   for (uint32_t i = 2; i < length;) {
      const uint32_t opcode = code[i] & 0x7ffu;
      const uint32_t size = opcode == 53u ? (i + 1 < length ? code[i + 1] : 0) : (code[i] >> 24) & 0x7fu;
      if (!size || size > length - i)
         break;
      /* D3D10_SB_OPCODE_DCL_OUTPUT_SGV and _SIV, D3D10_SB_NAME_POSITION to _PRIMITIVE_ID */
      const uint32_t name = code[i + size - 1];
      if ((opcode == 102u || opcode == 103u) && size == 4 && name >= 1u && name <= 7u) {
         const uint32_t reg = code[i + 2], mask = (code[i + 1] >> 4) & 0xf;
         bool found = false;
         for (dxbc_nir_signature_entry &e : outputs) {
            if (e.reg == reg && (e.mask & mask)) {
               e.system_value = name;
               found = true;
            }
         }
         if (!found) {
            dxbc_nir_signature_entry e = {};
            e.system_value = name;
            e.reg = reg;
            e.mask = mask;
            outputs.push_back(e);
         }
      }
      i += size;
   }
   return outputs;
}

static mesa_shader_stage dxbc_stage(uint32_t version);

/*
 * The stages are linked by register, but a clip or cull distance that a stage
 * reads is a built-in for dxbc-spirv: a plain input here, as a geometry shader
 * already declares it. What writes
 * one writes the register too (mirror_distances).
 */
static std::vector<uint32_t>
plain_distance_inputs(const uint32_t *code)
{
   std::vector<uint32_t> out(code, code + 2);
   const uint32_t length = code[1];
   for (uint32_t i = 2; i < length;) {
      const uint32_t opcode = code[i] & 0x7ffu;
      uint32_t size = (code[i] >> 24) & 0x7fu;
      if (opcode == 53u)                                  /* D3D10_SB_OPCODE_CUSTOMDATA */
         size = i + 1 < length ? code[i + 1] : 0;
      if (!size || size > length - i)
         size = length - i;
      const uint32_t name = code[i + size - 1];
      if ((opcode == 97u || opcode == 100u) && size > 2 &&  /* DCL_INPUT_SIV, DCL_INPUT_PS_SIV */
          (name == 2u || name == 3u)) {                   /* D3D10_SB_NAME_CLIP_DISTANCE, _CULL_DISTANCE */
         out.push_back((code[i] & ~0x7f0007ffu) | (opcode - 2) | (size - 1) << 24);
         out.insert(out.end(), code + i + 1, code + i + size - 1);
      } else {
         out.insert(out.end(), code + i, code + i + size);
      }
      i += size;
   }
   out[1] = uint32_t(out.size());
   return out;
}

/* The DXBC container dxbc-spirv parses: header, ISGN, OSGN, PCSG (hull and
 * domain shaders), SHDR / SHEX. */
static bool
build_container(const struct dxbc_nir_input *in, std::vector<unsigned char> &out, Failure &fail)
{
   uint32_t dwords = in->code[1];
   if (dwords < 2 || dwords > (1u << 26)) {
      fail.set("bad code length %u", dwords);
      return false;
   }
   const std::vector<uint32_t> code = plain_distance_inputs(in->code);
   dwords = uint32_t(code.size());
   const unsigned major = (in->code[0] >> 4) & 0xf;
   const mesa_shader_stage stage = dxbc_stage(in->code[0]);
   const bool patch = in->have_signatures &&
      (stage == MESA_SHADER_TESS_CTRL || stage == MESA_SHADER_TESS_EVAL);
   const unsigned chunks = in->have_signatures ? (patch ? 4 : 3) : 1;
   const size_t header_size = 32 + 4 * chunks;

   util::ByteWriter writer;
   /* Header, chunk offsets filled in below. The hash is not checked. */
   writer.write(util::FourCC("DXBC"));
   for (unsigned i = 0; i < 4; i++)
      writer.write(uint32_t(0));
   writer.write(uint32_t(1));        /* version */
   writer.write(uint32_t(0));        /* file size */
   writer.write(uint32_t(chunks));
   for (unsigned i = 0; i < chunks; i++)
      writer.write(uint32_t(0));

   uint32_t offsets[4];
   unsigned n = 0;
   if (in->have_signatures) {
      offsets[n++] = uint32_t(writer.moveToEnd());
      if (!add_signature(writer, "ISGN", in->inputs, in->num_inputs, true)) {
         fail.set("input signature");
         return false;
      }
      offsets[n++] = uint32_t(writer.moveToEnd());
      if (!add_signature(writer, "OSGN", in->outputs, in->num_outputs, false)) {
         fail.set("output signature");
         return false;
      }
      /* Patch constants: outputs of the hull shader, inputs of the domain
       * shader. */
      if (patch) {
         offsets[n++] = uint32_t(writer.moveToEnd());
         if (!add_signature(writer, "PCSG", in->patch_constants, in->num_patch_constants,
                            stage == MESA_SHADER_TESS_EVAL)) {
            fail.set("patch constant signature");
            return false;
         }
      }
   }
   offsets[n++] = uint32_t(writer.moveToEnd());
   writer.write(util::FourCC(major >= 5 ? "SHEX" : "SHDR"));
   writer.write(uint32_t(dwords * 4));
   writer.write(size_t(dwords) * 4, reinterpret_cast<const unsigned char *>(code.data()));

   const uint32_t file_size = uint32_t(writer.moveToEnd());
   writer.moveTo(24);
   writer.write(file_size);
   writer.moveTo(32);
   for (unsigned i = 0; i < n; i++)
      writer.write(offsets[i]);
   out = std::move(writer).extract();
   return out.size() == file_size && file_size >= header_size;
}

static mesa_shader_stage
dxbc_stage(uint32_t version)
{
   switch (version >> 16) {
   case 0: return MESA_SHADER_FRAGMENT;
   case 1: return MESA_SHADER_VERTEX;
   case 2: return MESA_SHADER_GEOMETRY;
   case 3: return MESA_SHADER_TESS_CTRL;
   case 4: return MESA_SHADER_TESS_EVAL;
   case 5: return MESA_SHADER_COMPUTE;
   default: return MESA_SHADER_NONE;
   }
}

/* DXBC -> legalized dxbc-spirv IR -> SPIR-V words. */
static bool
dxbc_to_spirv(const struct dxbc_nir_input *in, std::vector<uint32_t> &words, Failure &fail)
{
   std::vector<unsigned char> container;
   if (!build_container(in, container, fail))
      return false;

   FirstErrorLogger logger;
   dxbc::Container dxbc{util::ByteReader(container.data(), container.size())};
   if (!dxbc) {
      fail.set("container: %s", logger.first.c_str());
      return false;
   }

   dxbc::Converter::Options convert_options;
   convert_options.name = "main";
   convert_options.includeDebugNames = false;
   convert_options.boundCheckShaderIo = true;
   convert_options.lowerIcb = false;

   /* These objects are large: not on the caller's stack, which can be as small as
    * 128 KB (dwm.exe). */
   const auto builder_storage = std::make_unique<ir::Builder>();
   ir::Builder &builder = *builder_storage;
   {
      const auto converter = std::make_unique<dxbc::Converter>(std::move(dxbc), convert_options);
      if (!converter->convertShader(builder)) {
         fail.set("dxbc-spirv: %s", logger.first.empty() ? "conversion failed" : logger.first.c_str());
         return false;
      }
   }

   ir::CompileOptions compile_options;
   /* Min precision is computed in 32 bits, as the TGSI path does. */
   compile_options.min16Options.enableFloat16 = false;
   compile_options.min16Options.enableInt16 = false;
   /* D3D: udiv / umod by zero give ~0; NIR leaves it undefined. */
   compile_options.arithmeticOptions.lowerUdiv = true;
   /* The SPIR-V lowering has no input vertex count built-in. */
   compile_options.arithmeticOptions.lowerGsVertexCountIn = true;
   /* Constant buffers as arrays of vec4, as D3D lays them out. */
   compile_options.resourceOptions.structuredCbv = false;
   ir::legalizeIr(builder, compile_options);
   if (!logger.first.empty()) {
      fail.set("dxbc-spirv: %s", logger.first.c_str());
      return false;
   }

   /* sampleinfo / samplepos on the rasterizer: a specialization constant,
    * set to 1 sample by spirv_to_nir below. */
   {
      ir::LowerIoPass pass(builder);
      pass.lowerSampleCountToSpecConstant(0u);
   }

   RegisterMapping mapping;
   spirv::SpirvBuilder::Options spirv_options;
   spirv_options.includeDebugNames = false;
   spirv_options.dualSourceBlending = false;   /* o1 stays o1, see the dual-source variant */
   spirv_options.floatControls2 = false;
   spirv_options.maxCbvSize = 0;
   spirv_options.maxCbvCount = -1;
   const auto spirv_builder = std::make_unique<spirv::SpirvBuilder>(builder, mapping, spirv_options);
   spirv_builder->buildSpirvBinary();
   words = spirv_builder->getSpirvBinary();
   if (!logger.first.empty()) {
      fail.set("dxbc-spirv: %s", logger.first.c_str());
      return false;
   }
   if (mapping.spaces_used) {
      fail.set("register spaces (shader model 5.1)");
      return false;
   }
   if (words.size() < 5) {
      fail.set("no SPIR-V");
      return false;
   }
   return true;
}

/* ------------------------------------------------------------------------ */
/* NIR side                                                                  */

static nir_variable *
deref_var(nir_src src)
{
   return nir_deref_instr_get_variable(nir_src_as_deref(src));
}

/* Texture unit k samples t# view[k] with s# sampler[k] (-1: loads only);
 * count 0: unit n is t# n (identity). */
static bool
pack_half_toward_zero(nir_builder *b, nir_alu_instr *alu, void *)
{
   if (alu->op != nir_op_pack_half_2x16)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *v = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *lo = nir_u2u32(b, nir_f2f16_rtz(b, nir_channel(b, v, 0)));
   nir_def *hi = nir_u2u32(b, nir_f2f16_rtz(b, nir_channel(b, v, 1)));
   nir_def_replace(&alu->def, nir_ior(b, lo, nir_ishl_imm(b, hi, 16)));
   return true;
}

struct TexPlan {
   unsigned count = 0;
   unsigned char view[DXBC_NIR_MAX_TEX_SLOTS] = {};
   signed char sampler[DXBC_NIR_MAX_TEX_SLOTS] = {};
};

/* The texture unit of (t#, s#) (tex_slot_find() in ShaderTGSI.c); s < 0:
 * any unit with view t. */
static int
texture_unit(const TexPlan &plan, int t, int s)
{
   if (!plan.count)
      return t;
   for (unsigned k = 0; k < plan.count; k++) {
      if (plan.view[k] == t && (s < 0 || plan.sampler[k] == s))
         return int(k);
   }
   return -1;
}

/* The variable and element behind the deref of a texture or sampler; NULL: an index that is not constant. */
static nir_variable *
descriptor_variable(nir_deref_instr *deref, int *element)
{
   *element = 0;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return NULL;
      *element = int(nir_src_as_uint(deref->arr.index));
      deref = nir_deref_instr_parent(deref);
   }
   return deref->deref_type == nir_deref_type_var ? deref->var : NULL;
}

/*
 * Textures of an array picked at run time: the driver has numbered units only.
 * Read the texel of every element and take the right one, all without
 * branches, so that implicit derivatives stay what they are.
 */
#define DXBC_NIR_MAX_INDEXED 16
static bool
lower_indexed_textures(nir_builder *b, nir_instr *instr, void *data)
{
   Failure &fail = *(Failure *)data;
   if (instr->type != nir_instr_type_tex || fail.failed)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const int srcs[2] = { nir_tex_instr_src_index(tex, nir_tex_src_texture_deref),
                         nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref) };
   nir_def *index[2] = {};
   nir_variable *var[2] = {};
   unsigned count = 0;
   for (unsigned i = 0; i < 2; i++) {
      if (srcs[i] < 0)
         continue;
      nir_deref_instr *deref = nir_src_as_deref(tex->src[srcs[i]].src);
      if (deref->deref_type != nir_deref_type_array || nir_src_is_const(deref->arr.index))
         continue;
      nir_deref_instr *parent = nir_deref_instr_parent(deref);
      if (parent->deref_type != nir_deref_type_var) {
         fail.set("array of texture arrays");
         return false;
      }
      index[i] = deref->arr.index.ssa;
      var[i] = parent->var;
      const unsigned length = glsl_type_is_unsized_array(var[i]->type) ? DXBC_NIR_MAX_INDEXED : glsl_get_length(var[i]->type);
      count = MAX2(count, length);
   }
   if (!count)
      return false;
   if (index[0] && index[1] && index[0] != index[1]) {
      fail.set("texture and sampler with different run time indices");
      return false;
   }
   if (count > DXBC_NIR_MAX_INDEXED) {
      fail.set("run time index into %u textures", count);
      return false;
   }
   nir_def *which = index[0] ? index[0] : index[1], *result = NULL;
   b->cursor = nir_before_instr(instr);
   for (unsigned k = 0; k < count; k++) {
      nir_tex_instr *one = nir_instr_as_tex(nir_instr_clone(b->shader, instr));
      for (unsigned i = 0; i < 2; i++) {
         if (!var[i])
            continue;
         nir_deref_instr *element = nir_build_deref_array_imm(b, nir_build_deref_var(b, var[i]), k);
         one->src[srcs[i]].src = nir_src_for_ssa(&element->def);   /* not in the shader yet */
      }
      nir_builder_instr_insert(b, &one->instr);
      result = result ? nir_bcsel(b, nir_ieq_imm(b, which, k), &one->def, result) : &one->def;
   }
   nir_def_replace(&tex->def, result);
   return true;
}

/* The (t#, s#) of a texture instruction, from its derefs; false: not a
 * plain variable of the SRV and sampler sets. */
static bool
tex_registers(nir_tex_instr *tex, int *t, int *s, Failure &fail)
{
   *t = -1;
   *s = -1;
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      if (tex->src[i].src_type != nir_tex_src_texture_deref &&
          tex->src[i].src_type != nir_tex_src_sampler_deref)
         continue;
      nir_deref_instr *deref = nir_src_as_deref(tex->src[i].src);
      int element;
      nir_variable *var = descriptor_variable(deref, &element);
      if (!var) {
         fail.set("texture or sampler array");
         return false;
      }
      if (tex->src[i].src_type == nir_tex_src_texture_deref) {
         if (var->data.descriptor_set != SET_SRV) {
            fail.set("texture instruction on a UAV");
            return false;
         }
         *t = int(var->data.binding) + element;
      } else {
         if (var->data.descriptor_set != SET_SAMPLER) {
            fail.set("sampler binding");
            return false;
         }
         *s = int(var->data.binding) + element;
      }
   }
   if (*t < 0) {
      fail.set("texture instruction without a texture");
      return false;
   }
   return true;
}

/*
 * The texture units of a shader that has no TGSI pairing (the shader model
 * 5 stages), as tex_slots_plan() in ShaderTGSI.c makes them: identity when
 * every sampled pair has t# == s#, otherwise one unit per (t#, s#) pair
 * plus one per t# that is only loaded.
 */
static bool
plan_texture_units(nir_shader *nir, TexPlan &plan, Failure &fail)
{
   std::vector<std::pair<int, int>> pairs;
   std::vector<int> fetched;
   bool identity = true;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            int t, s;
            if (!tex_registers(nir_instr_as_tex(instr), &t, &s, fail))
               return false;
            if (s < 0) {
               if (std::find(fetched.begin(), fetched.end(), t) == fetched.end())
                  fetched.push_back(t);
               continue;
            }
            identity &= t == s;
            if (std::find(pairs.begin(), pairs.end(), std::make_pair(t, s)) == pairs.end())
               pairs.push_back(std::make_pair(t, s));
         }
      }
   }
   plan = TexPlan();
   if (identity)
      return true;
   for (int t : fetched) {
      bool paired = false;
      for (auto &p : pairs)
         paired |= p.first == t;
      if (!paired)
         pairs.push_back(std::make_pair(t, -1));
   }
   if (pairs.size() > DXBC_NIR_MAX_TEX_SLOTS) {
      fail.set("more than %u (texture, sampler) pairs", DXBC_NIR_MAX_TEX_SLOTS);
      return false;
   }
   for (auto &p : pairs) {
      if (p.first > 255 || p.second > 127) {
         fail.set("t%d/s%d out of range", p.first, p.second);
         return false;
      }
      plan.view[plan.count] = (unsigned char)p.first;
      plan.sampler[plan.count] = (signed char)p.second;
      plan.count++;
   }
   return true;
}

/* Elements of the array of buffers at a binding; 0: not known. */
static unsigned
buffer_array_length(nir_shader *nir, unsigned set, unsigned binding)
{
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ubo | nir_var_mem_ssbo) {
      if (var->data.descriptor_set == set && var->data.binding == binding && glsl_type_is_array(var->type))
         return glsl_type_is_unsized_array(var->type) ? 0 : glsl_get_length(var->type);
   }
   return 0;
}

/*
 * Buffers of an array picked at run time: lower_descriptors() numbered the
 * elements one after the other and made the index "first + min(i, last)". The
 * driver wants a number: one branch for each element.
 */
static nir_def *
access_indexed_buffer(nir_builder *b, nir_intrinsic_instr *intr, unsigned src, nir_def *index,
                      unsigned first, unsigned last)
{
   nir_def *result = NULL;
   nir_if *branch = first < last ? nir_push_if(b, nir_ieq_imm(b, index, first)) : NULL;
   nir_intrinsic_instr *one = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
   one->src[src] = nir_src_for_ssa(nir_imm_int(b, int(first)));   /* not in the shader yet */
   nir_builder_instr_insert(b, &one->instr);
   const bool value = nir_intrinsic_infos[intr->intrinsic].has_dest;
   if (value)
      result = &one->def;
   if (branch) {
      nir_push_else(b, branch);
      nir_def *other = access_indexed_buffer(b, intr, src, index, first + 1, last);
      nir_pop_if(b, branch);
      if (value)
         result = nir_if_phi(b, result, other);
   }
   return result;
}

static bool
lower_indexed_buffers(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   Failure &fail = *(Failure *)data;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      break;
   default:
      return false;
   }
   const unsigned src = unsigned(nir_get_io_index_src_number(intr));
   if (nir_src_is_const(intr->src[src]) || fail.failed)
      return false;
   const nir_scalar index = nir_scalar_chase_movs(nir_get_scalar(intr->src[src].ssa, 0));
   if (nir_scalar_is_const(index))
      return false;
   nir_scalar element = index;
   unsigned first = 0, last = 0;
   if (nir_scalar_is_alu(element) && nir_scalar_alu_op(element) == nir_op_iadd) {
      const nir_scalar add = nir_scalar_chase_alu_src(element, 1);
      if (nir_scalar_is_const(add)) {
         first = unsigned(nir_scalar_as_uint(add));
         element = nir_scalar_chase_alu_src(element, 0);
      }
   }
   if (nir_scalar_is_alu(element) && nir_scalar_alu_op(element) == nir_op_umin) {
      const nir_scalar most = nir_scalar_chase_alu_src(element, 1);
      if (nir_scalar_is_const(most))
         last = unsigned(nir_scalar_as_uint(most));
   }
   if (!last) {
      fail.set("buffer that is not known (%s)", nir_intrinsic_infos[intr->intrinsic].name);
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = access_indexed_buffer(b, intr, src, nir_mov_scalar(b, index), first, first + last);
   if (value)
      nir_def_replace(&intr->def, value);
   else
      nir_instr_remove(&intr->instr);
   return true;
}

/* What lower_descriptors() found. */
struct DescriptorUse {
   unsigned num_ubos = 0;
   unsigned num_textures = 0;
   uint32_t images = 0;
   uint32_t uavs = 0;
   /* shader buffer k: (descriptor set, register) */
   std::vector<std::pair<uint32_t, uint32_t>> ssbos;
};

/*
 * Descriptors -> Gallium indices:
 *  - vulkan_resource_index of a constant buffer becomes (cb#, 0), of a raw
 *    or structured buffer (SRV t# or UAV u#) (shader buffer k, 0), k
 *    numbered in the order the shader first uses them, for
 *    nir_lower_explicit_io;
 *  - the image and sampler derefs of a texture instruction become
 *    texture_index / sampler_index, both the texture unit;
 *  - typed UAVs stay image derefs of their variable, binding u#, which is
 *    the shader image index the driver binds.
 * UAV counters (append / consume), descriptor arrays and register spaces
 * fail.
 */
static bool
lower_descriptors(nir_shader *nir, const struct dxbc_nir_input *in, const TexPlan &plan,
                  Failure &fail, DescriptorUse &use)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);

   /* The elements of an array that is indexed at run time get numbers in a row. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_vulkan_resource_index || nir_src_is_const(intr->src[0]))
            continue;
         const uint32_t set = nir_intrinsic_desc_set(intr), binding = nir_intrinsic_binding(intr);
         const unsigned length = buffer_array_length(nir, set, binding);
         if (!length || length > DXBC_NIR_MAX_INDEXED) {
            fail.set("run time index into %u buffers", length);
            return false;
         }
         if (set == SET_CBV || std::find(use.ssbos.begin(), use.ssbos.end(), std::make_pair(set, binding)) != use.ssbos.end())
            continue;
         for (unsigned k = 0; k < length; k++) {
            use.ssbos.push_back(std::make_pair(set, binding + k));
            if (set == SET_UAV || set == SET_UAV_COUNTER)
               use.uavs |= binding + k < 32 ? 1u << (binding + k) : 0;
         }
         if (use.ssbos.size() > MIN2(in->max_ssbos, DXBC_NIR_MAX_SSBOS) || binding + length > 256) {
            fail.set("arrays of buffers: more shader buffers than the stage has (%u)", in->max_ssbos);
            return false;
         }
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_vulkan_resource_index: {
               const unsigned set = nir_intrinsic_desc_set(intr);
               const unsigned binding = nir_intrinsic_binding(intr) +
                                        (nir_src_is_const(intr->src[0]) ? nir_src_as_uint(intr->src[0]) : 0);
               /* 0: one buffer, its number is constant */
               const unsigned length = nir_src_is_const(intr->src[0]) ? 0 : buffer_array_length(nir, set, binding);
               b.cursor = nir_before_instr(instr);
               unsigned index;
               if (set == SET_CBV &&
                   nir_intrinsic_desc_type(intr) == nir_descriptor_type_uniform_buffer) {
                  index = binding;
                  use.num_ubos = MAX2(use.num_ubos, binding + MAX2(length, 1));
               } else if ((set == SET_SRV || set == SET_UAV || set == SET_UAV_COUNTER) &&
                          nir_intrinsic_desc_type(intr) == nir_descriptor_type_storage_buffer) {
                  const auto key = std::make_pair(uint32_t(set), uint32_t(binding));
                  auto it = std::find(use.ssbos.begin(), use.ssbos.end(), key);
                  index = unsigned(it - use.ssbos.begin());
                  if (it == use.ssbos.end()) {
                     if (use.ssbos.size() >= MIN2(in->max_ssbos, DXBC_NIR_MAX_SSBOS) ||
                         binding > 255) {
                        fail.set("raw or structured %c%u: more shader buffers than the stage has (%u)",
                                 set == SET_SRV ? 't' : 'u', binding, in->max_ssbos);
                        return false;
                     }
                     use.ssbos.push_back(key);
                  }
                  if (set == SET_UAV || set == SET_UAV_COUNTER)
                     use.uavs |= binding < 32 ? 1u << binding : 0;
               } else {
                  fail.set("descriptor set %u type %u", set, (unsigned)nir_intrinsic_desc_type(intr));
                  return false;
               }
               nir_def *number = nir_imm_int(&b, int(index));
               if (length > 1)
                  number = nir_iadd_imm(&b, nir_umin(&b, intr->src[0].ssa, nir_imm_int(&b, int(length - 1))), int(index));
               nir_def_replace(&intr->def, nir_vec2(&b, number, nir_imm_int(&b, 0)));
               break;
            }
            case nir_intrinsic_load_vulkan_descriptor:
               nir_def_replace(&intr->def, intr->src[0].ssa);
               break;
            case nir_intrinsic_vulkan_resource_reindex:
               fail.set("descriptor reindex");
               return false;
            case nir_intrinsic_image_deref_load:
            case nir_intrinsic_image_deref_store:
            case nir_intrinsic_image_deref_atomic:
            case nir_intrinsic_image_deref_atomic_swap:
            case nir_intrinsic_image_deref_size:
            case nir_intrinsic_image_deref_samples: {
               nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
               if (!deref || deref->deref_type != nir_deref_type_var) {
                  fail.set("UAV array");
                  return false;
               }
               nir_variable *var = deref->var;
               if (var->data.descriptor_set != SET_UAV) {
                  fail.set("image access to descriptor set %u", var->data.descriptor_set);
                  return false;
               }
               const unsigned u = var->data.binding;
               if (u >= in->max_images || u >= 32) {
                  fail.set("typed u%u: the stage has %u shader images", u, in->max_images);
                  return false;
               }
               if (glsl_get_sampler_dim(glsl_without_array(var->type)) == GLSL_SAMPLER_DIM_MS) {
                  fail.set("multisampled UAV u%u", u);
                  return false;
               }
               use.images |= 1u << u;
               use.uavs |= 1u << u;
               break;
            }
            default:
               if (nir_intrinsic_has_image_dim(intr)) {
                  fail.set("image access (%s)", nir_intrinsic_infos[intr->intrinsic].name);
                  return false;
               }
               break;
            }
            continue;
         }
         if (instr->type != nir_instr_type_tex)
            continue;

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         int t, s;
         if (!tex_registers(tex, &t, &s, fail))
            return false;
         const int unit = texture_unit(plan, t, s);
         if (unit < 0) {
            fail.set("t%d/s%d has no texture unit", t, s);
            return false;
         }
         for (int i = int(tex->num_srcs) - 1; i >= 0; i--) {
            if (tex->src[i].src_type == nir_tex_src_texture_deref ||
                tex->src[i].src_type == nir_tex_src_sampler_deref)
               nir_tex_instr_remove_src(tex, unsigned(i));
         }
         tex->texture_index = unsigned(unit);
         tex->sampler_index = unsigned(unit);
         use.num_textures = MAX2(use.num_textures, unsigned(unit) + 1);
      }
   }
   nir_progress(true, impl, nir_metadata_control_flow);
   return true;
}

/*
 * vtn gives SPIR-V's VertexIndex / InstanceIndex (with the base); dxbc-spirv
 * subtracts BaseVertex / BaseInstance. The TGSI path gives load_vertex_id and
 * load_instance_id as they are (CreateShaderState, LowerVertexIdZeroBase);
 * the driver supplies no base: drop it, for the same values.
 * The pixel shader's FragCoord and PrimitiveId become the input variables
 * tgsi_to_nir declares (VARYING_SLOT_POS / _PRIMITIVE_ID, vec4).
 */
struct SysvalState {
   nir_variable *frag_coord = nullptr;
   nir_variable *primitive_id = nullptr;
};

static nir_variable *
fs_input(nir_shader *nir, nir_variable **cache, gl_varying_slot slot, enum glsl_interp_mode interp)
{
   if (!*cache) {
      *cache = nir_create_variable_with_location(nir, nir_var_shader_in, slot, glsl_vec4_type());
      (*cache)->data.interpolation = interp;
      (*cache)->data.driver_location = slot;
   }
   return *cache;
}

static bool
lower_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   SysvalState *state = static_cast<SysvalState *>(data);
   nir_shader *nir = b->shader;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_instance:
      nir_def_replace(&intr->def, nir_imm_intN_t(b, 0, intr->def.bit_size));
      return true;
   case nir_intrinsic_load_vertex_id_zero_base:
      nir_def_replace(&intr->def, nir_load_vertex_id(b));
      return true;
   case nir_intrinsic_load_frag_coord: {
      if (nir->info.stage != MESA_SHADER_FRAGMENT)
         return false;
      nir_variable *var = fs_input(nir, &state->frag_coord, VARYING_SLOT_POS, INTERP_MODE_NOPERSPECTIVE);
      nir_def *value = nir_load_var(b, var);
      nir_def_replace(&intr->def, nir_channels(b, value, nir_component_mask(intr->def.num_components)));
      return true;
   }
   case nir_intrinsic_load_primitive_id: {
      if (nir->info.stage != MESA_SHADER_FRAGMENT)
         return false;
      nir_variable *var = fs_input(nir, &state->primitive_id, VARYING_SLOT_PRIMITIVE_ID, INTERP_MODE_FLAT);
      nir_def_replace(&intr->def, nir_channel(b, nir_load_var(b, var), 0));
      return true;
   }
   default:
      return false;
   }
}

/* The I/O of the TGSI path: register r of the D3D shader. The tessellation
 * stages have no TGSI path: their I/O between hull and domain shader stays
 * as dxbc-spirv declares it (the driver lowers it to memory slot by slot);
 * the domain shader's outputs feed a pixel or geometry shader and are made
 * what a vertex shader's are. */
static bool
is_register_io(const nir_shader *nir, const nir_variable *var)
{
   const int loc = var->data.location;
   if (nir->info.stage == MESA_SHADER_TESS_CTRL || nir->info.stage == MESA_SHADER_COMPUTE ||
       (nir->info.stage == MESA_SHADER_TESS_EVAL && var->data.mode == nir_var_shader_in))
      return false;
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

static bool
io_per_vertex(const nir_shader *nir, const nir_variable *var)
{
   return var->data.mode == nir_var_shader_in && nir->info.stage == MESA_SHADER_GEOMETRY;
}

static unsigned
io_base(const nir_shader *nir, const nir_variable *var)
{
   if (var->data.mode == nir_var_shader_in && nir->info.stage == MESA_SHADER_VERTEX)
      return VERT_ATTRIB_GENERIC0;
   if (var->data.mode == nir_var_shader_out && nir->info.stage == MESA_SHADER_FRAGMENT)
      return FRAG_RESULT_DATA0;
   return VARYING_SLOT_VAR0;
}

/*
 * One vec4 float variable per register, as tgsi_to_nir declares them.
 * dxbc-spirv declares one variable per signature element (a vec2 at
 * component 2, an int scalar, ...); the driver sizes varyings by the
 * variables of a slot and refuses a consumer that reads more components than
 * the producer writes, and links with shaders of the TGSI path.
 */
static bool
normalize_register_io(nir_shader *nir, Failure &fail)
{
   struct Slot {
      nir_variable *var = nullptr;
      unsigned vertices = 0;
   };
   std::map<std::pair<int, int>, Slot> slots;   /* (mode, location) */
   std::map<nir_variable *, int> old_vars;      /* old variable -> location count */

   /* The variables made below go to the same list: walk a copy. */
   std::vector<nir_variable *> io_vars;
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out) {
      if (is_register_io(nir, var))
         io_vars.push_back(var);
   }
   for (nir_variable *var : io_vars) {
      const struct glsl_type *type = var->type;
      unsigned vertices = 0;
      if (io_per_vertex(nir, var)) {
         if (!glsl_type_is_array(type)) {
            fail.set("per-vertex input not an array");
            return false;
         }
         vertices = glsl_get_length(type);
         type = glsl_get_array_element(type);
      }
      unsigned count = 1;
      if (glsl_type_is_array(type)) {
         count = glsl_get_length(type);
         type = glsl_get_array_element(type);
      }
      if (!glsl_type_is_vector_or_scalar(type) || glsl_get_bit_size(type) != 32 ||
          var->data.location_frac + glsl_get_vector_elements(type) > 4 || var->data.compact) {
         fail.set("I/O variable %s of type %s", var->name ? var->name : "?", glsl_get_type_name(var->type));
         return false;
      }
      old_vars[var] = int(count);
      for (unsigned i = 0; i < count; i++) {
         Slot &slot = slots[std::make_pair(int(var->data.mode), var->data.location + int(i))];
         if (slot.var) {
            if (slot.vertices != vertices) {
               fail.set("I/O slot %d declared with different vertex counts", var->data.location + int(i));
               return false;
            }
            slot.var->data.centroid |= var->data.centroid;
            slot.var->data.sample |= var->data.sample;
            continue;
         }
         const struct glsl_type *vec4 = glsl_vec4_type();
         slot.vertices = vertices;
         /* nir_variable_create copies the name (variables are not ralloc
          * contexts). */
         char name[16];
         snprintf(name, sizeof name, "%s_%d", var->data.mode == nir_var_shader_in ? "in" : "out",
                  var->data.location + int(i) - int(io_base(nir, var)));
         slot.var = nir_variable_create(nir, nir_variable_mode(var->data.mode),
                                        vertices ? glsl_array_type(vec4, vertices, 0) : vec4,
                                        name);
         slot.var->data.location = var->data.location + int(i);
         slot.var->data.driver_location = var->data.location + i - io_base(nir, var);
         slot.var->data.interpolation = var->data.interpolation;
         slot.var->data.centroid = var->data.centroid;
         slot.var->data.sample = var->data.sample;
         slot.var->data.index = var->data.index;
         slot.var->data.invariant = var->data.invariant;
      }
   }
   if (old_vars.empty())
      return true;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_deref:
         case nir_intrinsic_store_deref:
         case nir_intrinsic_interp_deref_at_centroid:
         case nir_intrinsic_interp_deref_at_sample:
         case nir_intrinsic_interp_deref_at_offset:
            break;
         case nir_intrinsic_copy_deref:
            if (old_vars.count(deref_var(intr->src[0])) || old_vars.count(deref_var(intr->src[1]))) {
               fail.set("copy of an I/O variable");
               return false;
            }
            continue;
         default:
            continue;
         }
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         nir_variable *var = nir_deref_instr_get_variable(deref);
         if (!var || !old_vars.count(var))
            continue;

         /* var [vertex] [register] */
         nir_deref_path path;
         nir_deref_path_init(&path, deref, NULL);
         unsigned depth = 0;
         while (path.path[depth])
            depth++;
         const bool per_vertex = io_per_vertex(nir, var);
         const bool indexed = old_vars[var] > 1 ||
            glsl_type_is_array(per_vertex ? glsl_get_array_element(var->type) : var->type);
         const unsigned expected = 1 + per_vertex + indexed;
         nir_def *vertex = NULL;
         unsigned offset = 0;
         bool ok = depth == expected;
         if (ok && per_vertex) {
            ok = path.path[1]->deref_type == nir_deref_type_array;
            if (ok)
               vertex = path.path[1]->arr.index.ssa;
         }
         if (ok && indexed) {
            nir_deref_instr *d = path.path[expected - 1];
            ok = d->deref_type == nir_deref_type_array && nir_src_is_const(d->arr.index);
            if (ok)
               offset = unsigned(nir_src_as_uint(d->arr.index));
         }
         nir_deref_path_finish(&path);
         if (!ok) {
            fail.set("dynamically indexed or partial I/O access (%s)", var->name ? var->name : "?");
            return false;
         }
         Slot &slot = slots[std::make_pair(int(var->data.mode), var->data.location + int(offset))];
         if (!slot.var) {
            fail.set("I/O index out of range");
            return false;
         }

         b.cursor = nir_before_instr(instr);
         nir_deref_instr *nd = nir_build_deref_var(&b, slot.var);
         if (per_vertex)
            nd = nir_build_deref_array(&b, nd, vertex);
         const unsigned frac = var->data.location_frac;

         if (intr->intrinsic == nir_intrinsic_store_deref) {
            nir_def *value = intr->src[1].ssa;
            nir_def *channels[4];
            for (unsigned c = 0; c < 4; c++) {
               channels[c] = c >= frac && c < frac + value->num_components ?
                  nir_channel(&b, value, c - frac) : nir_undef(&b, 1, 32);
            }
            nir_store_deref(&b, nd, nir_vec(&b, channels, 4),
                            (nir_intrinsic_write_mask(intr) << frac) & 0xf);
            nir_instr_remove(instr);
            continue;
         }

         nir_def *value;
         if (intr->intrinsic == nir_intrinsic_load_deref) {
            value = nir_load_deref(&b, nd);
         } else {
            nir_intrinsic_instr *interp = nir_intrinsic_instr_create(nir, intr->intrinsic);
            interp->src[0] = nir_src_for_ssa(&nd->def);
            if (intr->intrinsic != nir_intrinsic_interp_deref_at_centroid)
               interp->src[1] = nir_src_for_ssa(intr->src[1].ssa);
            interp->num_components = 4;
            nir_def_init(&interp->instr, &interp->def, 4, 32);
            nir_builder_instr_insert(&b, &interp->instr);
            value = &interp->def;
         }
         const unsigned n = intr->def.num_components;
         nir_def_replace(&intr->def, nir_channels(&b, value, nir_component_mask(n) << frac));
      }
   }
   nir_progress(true, impl, nir_metadata_control_flow);

   /* The old variables are left without uses: make them dead temporaries. */
   for (auto &it : old_vars) {
      it.first->data.mode = nir_var_shader_temp;
      it.first->data.location = -1;
   }
   nir_fixup_deref_modes(nir);
   nir_opt_dce(nir);
   nir_remove_dead_variables(nir, nir_var_shader_temp, NULL);
   return true;
}

/*
 * Register system values that dxbc-spirv writes twice: SV_RenderTargetArrayIndex
 * and SV_ViewportArrayIndex of a vertex shader go to the built-in and to a
 * generic varying at the register (for a geometry shader that reads them as
 * plain inputs). The TGSI path writes the built-in only; a geometry shader
 * reading them is left to the TGSI path.
 */
static bool
drop_layer_mirrors(nir_shader *nir, const struct dxbc_nir_input *in, Failure &fail)
{
   if (!in->have_signatures)
      return true;
   bool dropped = false;
   for (unsigned i = 0; i < in->num_outputs; i++) {
      const uint32_t sv = in->outputs[i].system_value;
      if ((sv != 4 && sv != 5) || nir->info.stage == MESA_SHADER_FRAGMENT)
         continue;
      nir_variable *var = nir_find_variable_with_location(nir, nir_var_shader_out,
                                                          VARYING_SLOT_VAR0 + in->outputs[i].reg);
      if (var && (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_TESS_EVAL)) {
         var->data.mode = nir_var_shader_temp;
         var->data.location = -1;
         dropped = true;
      }
   }
   if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      for (unsigned i = 0; i < in->num_inputs; i++) {
         const uint32_t sv = in->inputs[i].system_value;
         if (sv == 4 || sv == 5) {
            fail.set("geometry shader input SV_%s", sv == 4 ? "RenderTargetArrayIndex" : "ViewportArrayIndex");
            return false;
         }
      }
   }
   if (dropped) {
      nir_fixup_deref_modes(nir);
      nir_remove_dead_variables(nir, nir_var_shader_temp, NULL);
   }
   return true;
}

/* As tgsi_to_nir_add_stream_output(), from D3D output registers. */
static bool
add_stream_output(nir_shader *nir, const struct dxbc_nir_input *in, Failure &fail)
{
   const struct pipe_stream_output_info *so = in->stream_output;
   if (!so || !so->num_outputs)
      return true;
   if (nir->info.stage != MESA_SHADER_GEOMETRY && nir->info.stage != MESA_SHADER_VERTEX) {
      fail.set("stream output on a %s", _mesa_shader_stage_to_abbrev(nir->info.stage));
      return false;
   }

   nir_xfb_info *xfb = (nir_xfb_info *)rzalloc_size(nir, nir_xfb_info_size(so->num_outputs));
   unsigned count = 0;
   for (unsigned i = 0; i < so->num_outputs; i++) {
      const struct pipe_stream_output *o = &so->output[i];
      if (!o->num_components)
         continue;
      if (o->output_buffer >= NIR_MAX_XFB_BUFFERS || o->start_component + o->num_components > 4 ||
          o->dst_offset * 4 > UINT16_MAX) {
         fail.set("stream output entry %u", i);
         ralloc_free(xfb);
         return false;
      }
      /* A system value first: it can share its register with something else. */
      nir_variable *var = NULL;
      unsigned component = o->start_component;
      for (unsigned e = 0; e < in->num_outputs && !var; e++) {
         const struct dxbc_nir_signature_entry *entry = &in->outputs[e];
         if (entry->reg != o->register_index || !(entry->mask >> o->start_component & 1))
            continue;
         int slot = -1;
         switch (entry->system_value) {
         case 1: slot = VARYING_SLOT_POS; break;
         case 4: slot = VARYING_SLOT_LAYER; break;
         case 5: slot = VARYING_SLOT_VIEWPORT; break;
         case 7: slot = VARYING_SLOT_PRIMITIVE_ID; break;
         default: break;
         }
         if (slot >= 0)
            var = nir_find_variable_with_location(nir, nir_var_shader_out, slot);
         if (var)
            component -= ffs(entry->mask) - 1;
      }
      if (!var)
         var = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_VAR0 + o->register_index);
      if (!var || var->data.compact ||
          component + o->num_components > glsl_get_vector_elements(glsl_without_array(var->type))) {
         fail.set("stream output of o%u not describable", o->register_index);
         ralloc_free(xfb);
         return false;
      }
      nir_xfb_output_info *out = &xfb->outputs[count++];
      out->buffer = o->output_buffer;
      out->offset = o->dst_offset * 4;
      out->location = var->data.location;
      out->component_offset = component;
      out->component_mask = BITFIELD_RANGE(component, o->num_components);
      var->data.always_active_io = true;
      xfb->buffers_written |= BITFIELD_BIT(o->output_buffer);
      xfb->buffers[o->output_buffer].varying_count++;
      xfb->buffer_to_stream[o->output_buffer] = o->stream;
      xfb->streams_written |= BITFIELD_BIT(o->stream);
   }
   if (!count) {
      ralloc_free(xfb);
      return true;
   }
   xfb->output_count = count;
   u_foreach_bit(buffer, xfb->buffers_written) {
      xfb->buffers[buffer].stride = so->stride[buffer] * 4;
      nir->info.xfb_stride[buffer] = so->stride[buffer];
   }
   ralloc_free(nir->xfb_info);
   nir->xfb_info = xfb;
   nir->info.has_transform_feedback_varyings = true;
   return true;
}

/* ttn_optimize_nir() of tgsi_to_nir.c: what the TGSI path runs when the
 * screen has no finalize_nir. */
static void
optimize(nir_shader *nir)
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

static bool cs_split_group(nir_shader *nir, unsigned max_threads, struct dxbc_nir_bindings *out_split);



static unsigned
lower_fp16_alu_bit_size(const nir_instr *instr, void * /*data*/)
{
   if (instr->type != nir_instr_type_alu)
      return 0;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   const nir_op_info &info = nir_op_infos[alu->op];
   if (info.is_conversion || nir_op_is_vec_or_mov(alu->op) || alu->op == nir_op_bcsel)
      return 0;
   if (alu->def.bit_size == 16 &&
       nir_alu_type_get_base_type(info.output_type) == nir_type_float &&
       !nir_alu_type_get_type_size(info.output_type))
      return 32;
   for (unsigned i = 0; i < info.num_inputs; i++) {
      if (nir_src_bit_size(alu->src[i].src) == 16 &&
          nir_alu_type_get_base_type(info.input_types[i]) == nir_type_float &&
          !nir_alu_type_get_type_size(info.input_types[i]))
         return 32;
   }
   return 0;
}

static bool
shader_uses_float64(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            const nir_alu_instr *alu = nir_instr_as_alu(instr);
            const nir_op_info &info = nir_op_infos[alu->op];
            if (alu->def.bit_size == 64 &&
                nir_alu_type_get_base_type(info.output_type) == nir_type_float)
               return true;
            for (unsigned i = 0; i < info.num_inputs; i++) {
               if (nir_src_bit_size(alu->src[i].src) == 64 &&
                   nir_alu_type_get_base_type(info.input_types[i]) == nir_type_float)
                  return true;
            }
         }
      }
   }
   return false;
}

static const nir_shader *
get_softfp64_nir(const nir_shader_compiler_options *nir_options)
{
#ifdef _WIN32
   static SRWLOCK s_lock = SRWLOCK_INIT;
   AcquireSRWLockExclusive(&s_lock);
#endif
   static nir_shader *s_fp64 = NULL;
   if (!s_fp64) {
      struct spirv_to_nir_options spv_opts = {};
      spv_opts.environment = NIR_SPIRV_VULKAN;
      spv_opts.create_library = true;
      spv_opts.skip_os_break_in_debug_build = true;
      nir_shader *lib = spirv_to_nir(float64_spv_source, ARRAY_SIZE(float64_spv_source),
                                     NULL, 0, MESA_SHADER_COMPUTE, "main",
                                     &spv_opts, nir_options);
      if (lib) {
         NIR_PASS(_, lib, nir_lower_variable_initializers, nir_var_function_temp);
         NIR_PASS(_, lib, nir_lower_returns);
         NIR_PASS(_, lib, nir_inline_functions);
         s_fp64 = lib;
      }
   }
   const nir_shader *ret = s_fp64;
#ifdef _WIN32
   ReleaseSRWLockExclusive(&s_lock);
#endif
   return ret;
}

/* A clip or cull distance also goes to the register that holds it: the stage that
 * reads it finds it there, whatever else the two shaders declare. */
static void
mirror_distances(nir_shader *nir, const struct dxbc_nir_input *in)
{
   if (nir->info.stage != MESA_SHADER_VERTEX && nir->info.stage != MESA_SHADER_TESS_EVAL &&
       nir->info.stage != MESA_SHADER_GEOMETRY)
      return;
   for (unsigned kind = 0; kind < 2; kind++) {
      nir_variable *var = nir_find_variable_with_location(nir, nir_var_shader_out,
                                                          kind ? VARYING_SLOT_CULL_DIST0 : VARYING_SLOT_CLIP_DIST0);
      if (!var)
         continue;
      std::vector<unsigned> components;   /* register * 4 + component of each element, as numbered above */
      for (unsigned i = 0; i < in->num_outputs; i++) {
         if (in->outputs[i].system_value == 2 + kind && in->outputs[i].reg < 32) {
            u_foreach_bit(c, in->outputs[i].mask & 0xf)
               components.push_back(in->outputs[i].reg * 4 + c);
         }
      }
      std::sort(components.begin(), components.end());
      std::vector<nir_variable *> copies;
      for (unsigned c : components) {
         nir_variable *copy = nir_variable_create(nir, nir_var_shader_out, glsl_float_type(), "distance");
         copy->data.location = VARYING_SLOT_VAR0 + c / 4;
         copy->data.location_frac = c % 4;
         copy->data.interpolation = var->data.interpolation;
         copies.push_back(copy);
      }
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_store_deref)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (deref->deref_type != nir_deref_type_array || nir_deref_instr_get_variable(deref) != var ||
                !nir_src_is_const(deref->arr.index) || nir_src_as_uint(deref->arr.index) >= copies.size())
               continue;
            b.cursor = nir_after_instr(instr);
            nir_store_var(&b, copies[nir_src_as_uint(deref->arr.index)], intr->src[1].ssa, 1);
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
}

static nir_shader *
spirv_to_gallium_nir(const std::vector<uint32_t> &words, mesa_shader_stage stage,
                     const struct dxbc_nir_input *in, Failure &fail,
                     const char *entry_name = "main", bool is_dxil = false)
{
   spirv_to_nir_options options = {};
   options.environment = NIR_SPIRV_VULKAN;
   options.ubo_addr_format = nir_address_format_32bit_index_offset;
   options.ssbo_addr_format = nir_address_format_32bit_index_offset;
   options.phys_ssbo_addr_format = nir_address_format_64bit_global;
   options.push_const_addr_format = nir_address_format_32bit_offset;
   options.shared_addr_format = nir_address_format_32bit_offset;
   options.global_addr_format = nir_address_format_64bit_global;
   options.temp_addr_format = nir_address_format_32bit_offset;
   options.constant_addr_format = nir_address_format_32bit_offset;
   options.min_ubo_alignment = 16;
   options.min_ssbo_alignment = 16;
   options.skip_os_break_in_debug_build = true;
   options.ignore_replacement = true;

   /* The rasterizer sample count of sampleinfo (spec constant 0). */
   nir_spirv_specialization spec = {};
   spec.id = 0;
   spec.value.u32 = 1;

   std::string vtn_err;
   options.debug.func = [](void *priv, enum nir_spirv_debug_level level, size_t, const char *msg) {
      auto *s = static_cast<std::string *>(priv);
      if (level >= NIR_SPIRV_DEBUG_LEVEL_ERROR && s->empty() && msg)
         *s = msg;
   };
   options.debug.private_data = &vtn_err;

   nir_shader *nir = spirv_to_nir(words.data(), words.size(), &spec, 1, stage,
                                  entry_name ? entry_name : "main",
                                  &options, in->options);
   if (!nir) {
      if (!vtn_err.empty())
         fail.set("spirv_to_nir(%s) failed: %s", entry_name ? entry_name : "main", vtn_err.c_str());
      else
         fail.set("spirv_to_nir(%s) failed", entry_name ? entry_name : "main");
      return NULL;
   }

   /* The preparation of vk_spirv_to_nir() (src/vulkan/runtime/vk_nir.c). */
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
   if (!is_dxil)
      mirror_distances(nir, in);
   nir_gather_clip_cull_distance_sizes_from_vars(nir);
   /* f32tof16 rounds toward zero, PackHalf2x16 to the nearest. */
   NIR_PASS(_, nir, nir_shader_alu_pass, pack_half_toward_zero, nir_metadata_control_flow, NULL);
   /* Cull distances follow the clip distances in the same outputs. */
   if (nir->info.cull_distance_array_size)
      NIR_PASS(_, nir, nir_merge_clip_cull_distance_vars);

   /* The texture units: the TGSI path's pairing, or (shader model 5
    * stages) planned here. */
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_shader_instructions_pass, lower_indexed_textures, nir_metadata_control_flow, &fail);
   if (fail.failed) {
      ralloc_free(nir);
      return NULL;
   }
   TexPlan plan;
   if (in->tex_slot_count) {
      plan.count = MIN2(in->tex_slot_count, unsigned(DXBC_NIR_MAX_TEX_SLOTS));
      memcpy(plan.view, in->tex_slot_view, plan.count);
      memcpy(plan.sampler, in->tex_slot_sampler, plan.count);
   } else if (in->bindings && !plan_texture_units(nir, plan, fail)) {
      ralloc_free(nir);
      return NULL;
   }

   /* Descriptors -> Gallium indices, then constant and storage buffer
    * loads. */
   DescriptorUse use;
   if (!lower_descriptors(nir, in, plan, fail, use)) {
      ralloc_free(nir);
      return NULL;
   }
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_variable_mode(nir_var_mem_ubo | nir_var_mem_ssbo),
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_indexed_buffers, nir_metadata_none, &fail);
   if (fail.failed) {
      ralloc_free(nir);
      return NULL;
   }
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_variable_mode(nir_var_uniform | nir_var_image | nir_var_mem_ubo | nir_var_mem_ssbo), NULL);
   nir_foreach_variable_with_modes(var, nir, nir_var_uniform | nir_var_image | nir_var_mem_ubo |
                                   nir_var_mem_ssbo | nir_var_mem_push_const) {
      /* Typed UAVs stay image variables, binding u#. */
      if (var->data.mode == nir_var_image && var->data.descriptor_set == SET_UAV &&
          var->data.binding < 32 && (use.images & (1u << var->data.binding)))
         continue;
      fail.set("resource variable %s left", var->name ? var->name : "?");
      ralloc_free(nir);
      return NULL;
   }

   /* What ttn_finalize_nir() runs, around the I/O fix-ups. */
   NIR_PASS(_, nir, nir_lower_continue_constructs);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_system_values);
   /* No base workgroup or base global invocation id (zero): options
    * without them. */
   nir_lower_compute_system_values_options cs_options = {};
   NIR_PASS(_, nir, nir_lower_compute_system_values, &cs_options);

   SysvalState sysvals;
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_sysvals, nir_metadata_control_flow, &sysvals);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_system_value, NULL);

   if (is_dxil) {
      NIR_PASS(_, nir, nir_lower_array_deref_of_vec,
               nir_variable_mode(nir_var_shader_in | nir_var_shader_out), NULL,
               nir_lower_array_deref_of_vec_options(
                  nir_lower_direct_array_deref_of_vec_load |
                  nir_lower_direct_array_deref_of_vec_store));
   }
   if (!normalize_register_io(nir, fail) || !drop_layer_mirrors(nir, in, fail) ||
       !add_stream_output(nir, in, fail)) {
      ralloc_free(nir);
      return NULL;
   }

   /* The interpolation qualifiers tgsi_to_nir gives: flat on everything but
    * the inputs of a pixel shader (where an undecorated input is smooth)
    * and of a geometry shader. */
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out) {
      if (var->data.mode == nir_var_shader_out || stage == MESA_SHADER_VERTEX)
         var->data.interpolation = INTERP_MODE_FLAT;
      else if (stage == MESA_SHADER_FRAGMENT && var->data.interpolation == INTERP_MODE_NONE)
         var->data.interpolation = INTERP_MODE_SMOOTH;
   }

   if (nir->options->lower_doubles_options && shader_uses_float64(nir)) {
      if (nir->options->lower_int64_options)
         NIR_PASS(_, nir, nir_lower_int64_float_conversions);
      const nir_shader *softfp64 = get_softfp64_nir(nir->options);
      if (softfp64) {
         NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
         NIR_PASS(_, nir, nir_lower_doubles, softfp64, nir->options->lower_doubles_options);
         NIR_PASS(_, nir, nir_lower_returns);
         NIR_PASS(_, nir, nir_inline_functions);
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
         NIR_PASS(_, nir, nir_lower_64bit_phis);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }
   if (nir->options->lower_int64_options) {
      NIR_PASS(_, nir, nir_lower_64bit_phis);
      NIR_PASS(_, nir, nir_lower_int64);
   }
   NIR_PASS(_, nir, nir_lower_bit_size, lower_fp16_alu_bit_size, NULL);
   optimize(nir);

   if (stage == MESA_SHADER_FRAGMENT)
      nir->info.fs.untyped_color_outputs = true;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.num_ubos = MAX2(nir->info.num_ubos, use.num_ubos);
   /* The TGSI path loads cb0 as uniforms that nir_lower_uniforms_to_ubo()
    * makes UBO 0 (cb# stays UBO #): the same loads as here, flagged so. */
   if (nir->options->lower_uniforms_to_ubo)
      nir->info.first_ubo_is_default_ubo = true;
   /* As tgsi_to_nir: the stage is linked with others at draw time. */
   nir->info.separate_shader = true;
   nir->info.num_textures = use.num_textures;
   nir->info.num_images = util_last_bit(use.images);
   nir->info.num_ssbos = unsigned(use.ssbos.size());

   if (stage == MESA_SHADER_TESS_CTRL &&
       (!nir->info.tess.tcs_vertices_out || nir->info.tess.tcs_vertices_out > 32)) {
      fail.set("hull shader with %u output control points", nir->info.tess.tcs_vertices_out);
      ralloc_free(nir);
      return NULL;
   }
   struct dxbc_nir_bindings split = {};
   unsigned cs_threads = 0;
   if (stage == MESA_SHADER_COMPUTE) {
      const unsigned threads = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                               nir->info.workgroup_size[2];
      cs_threads = threads;
      if (nir->info.workgroup_size_variable || !threads) {
         fail.set("thread group %ux%ux%u: variable or empty workgroup unsupported",
                  nir->info.workgroup_size[0], nir->info.workgroup_size[1],
                  nir->info.workgroup_size[2]);
         ralloc_free(nir);
         return NULL;
      }
      if (in->max_threads_per_group && threads > in->max_threads_per_group &&
          !cs_split_group(nir, in->max_threads_per_group, &split)) {
         /* Barrier / groupshared shader exceeding HW workgroup limit (e.g. 1024 on 256-thread BXM):
          * lower to max_threads_per_group logical-subgroup coarsened threads via Mesa NIR. */
         NIR_PASS(_, nir, nir_lower_workgroup_size, in->max_threads_per_group);
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
         optimize(nir);
         nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      }
   }

   if (in->bindings) {
      struct dxbc_nir_bindings *out = in->bindings;
      memset(out, 0, sizeof *out);
      out->tex_count = plan.count;
      memcpy(out->tex_view, plan.view, sizeof out->tex_view);
      memcpy(out->tex_sampler, plan.sampler, sizeof out->tex_sampler);
      out->images = use.images;
      out->uavs = use.uavs;
      out->num_ssbos = unsigned(use.ssbos.size());
      for (unsigned k = 0; k < out->num_ssbos; k++) {
         out->ssbo_reg[k] = (unsigned char)use.ssbos[k].second;
         out->ssbo_srv[k] = use.ssbos[k].first == SET_SRV;
         out->ssbo_counter[k] = use.ssbos[k].first == SET_UAV_COUNTER;
      }
      out->cs_split_dim = split.cs_split_dim;
      out->cs_split_factor = split.cs_split_factor;
      out->cs_threads = cs_threads;
   }

   if (nir->info.stage == MESA_SHADER_GEOMETRY && (nir->info.gs.active_stream_mask & ~1u)) {
      fail.set("geometry shader streams other than 0");
      ralloc_free(nir);
      return NULL;
   }
   nir_validate_shader(nir, "dxbc_nir_translate");
   return nir;
}

/*
 * Thread groups larger than the driver runs (compute_caps.max_threads_per_block,
 * 256 on the BXM-4-64; feature level 11_0 asks for 1024). A shader without
 * groupshared memory and without group barriers cannot tell one group of
 * S threads from f groups of S/f run one after another, so the group is
 * cut along one dimension and the IDs it reads are those of the original
 * group: group id d / f, thread id d + (group id d % f) * (S_d / f), the
 * flat thread index from those, the group count d / f. The global thread
 * id needs nothing (group * new size + thread is the same number).
 */
struct cs_split {
   unsigned dim, factor;
   unsigned size[3];      /* the group the shader was written for */
   unsigned new_size_d;   /* size[dim] / factor */
};

static bool
cs_split_blocked(nir_shader *nir)
{
   if (nir->info.shared_size)
      return true;
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared)
      return true;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_barrier:
               if (nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP)
                  return true;
               break;
            case nir_intrinsic_load_workgroup_index:
            case nir_intrinsic_load_global_invocation_index:
            case nir_intrinsic_load_workgroup_size:
            case nir_intrinsic_load_subgroup_id:
            case nir_intrinsic_load_num_subgroups:
               return true;
            default:
               break;
            }
         }
      }
   }
   return false;
}

static bool
cs_split_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const cs_split *s = (const cs_split *)data;
   const unsigned d = s->dim;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *v = &intr->def;
   nir_def *repl;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_num_workgroups:
      repl = nir_vector_insert_imm(b, v, nir_udiv_imm(b, nir_channel(b, v, d), s->factor), d);
      break;
   case nir_intrinsic_load_local_invocation_id: {
      nir_def *wg = nir_u2uN(b, nir_channel(b, nir_load_workgroup_id(b), d), v->bit_size);
      nir_def *part = nir_imul_imm(b, nir_umod_imm(b, wg, s->factor), s->new_size_d);
      repl = nir_vector_insert_imm(b, v, nir_iadd(b, nir_channel(b, v, d), part), d);
      break;
   }
   case nir_intrinsic_load_local_invocation_index: {
      nir_def *id = nir_load_local_invocation_id(b);
      nir_def *wg = nir_u2uN(b, nir_channel(b, nir_load_workgroup_id(b), d), id->bit_size);
      nir_def *part = nir_imul_imm(b, nir_umod_imm(b, wg, s->factor), s->new_size_d);
      id = nir_vector_insert_imm(b, id, nir_iadd(b, nir_channel(b, id, d), part), d);
      nir_def *idx = nir_iadd(b, nir_channel(b, id, 0),
                              nir_iadd(b, nir_imul_imm(b, nir_channel(b, id, 1), s->size[0]),
                                       nir_imul_imm(b, nir_channel(b, id, 2), s->size[0] * s->size[1])));
      repl = nir_u2uN(b, idx, v->bit_size);
      break;
   }
   default:
      return false;
   }
   nir_def_rewrite_uses_after(v, repl);
   return true;
}

/* Returns false if the group is too large and cannot be cut. */
static bool
cs_split_group(nir_shader *nir, unsigned max_threads, struct dxbc_nir_bindings *out_split)
{
   const unsigned threads = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                            nir->info.workgroup_size[2];
   if (!max_threads || threads <= max_threads)
      return true;
   if (cs_split_blocked(nir))
      return false;
   cs_split s = {};
   for (unsigned d = 0; d < 3 && !s.factor; d++) {
      const unsigned n = nir->info.workgroup_size[d];
      for (unsigned f = 2; f <= n; f++) {
         if (n % f == 0 && threads / f <= max_threads) {
            s.dim = d;
            s.factor = f;
            break;
         }
      }
   }
   if (!s.factor)
      return false;
   for (unsigned i = 0; i < 3; i++)
      s.size[i] = nir->info.workgroup_size[i];
   s.new_size_d = s.size[s.dim] / s.factor;
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, cs_split_intrinsic, nir_metadata_control_flow, &s);
   nir->info.workgroup_size[s.dim] = s.new_size_d;
   out_split->cs_split_dim = s.dim;
   out_split->cs_split_factor = s.factor;
   return true;
}

} /* namespace */

extern "C" struct nir_shader *
dxbc_nir_translate(const struct dxbc_nir_input *in, char *why, size_t why_size)
{
   Failure fail;
   fail.why = why;
   fail.size = why_size;
   if (why && why_size)
      why[0] = '\0';

   if (!in || !in->code || !in->options) {
      fail.set("no code");
      return NULL;
   }
   const mesa_shader_stage stage = dxbc_stage(in->code[0]);
   if (stage == MESA_SHADER_NONE) {
      fail.set("unknown shader type");
      return NULL;
   }

   const std::vector<dxbc_nir_signature_entry> outputs = named_outputs(in);
   struct dxbc_nir_input named = *in;
   named.outputs = outputs.data();
   named.num_outputs = (unsigned)outputs.size();

   std::vector<uint32_t> words;
   if (!dxbc_to_spirv(&named, words, fail))
      return NULL;
   return spirv_to_gallium_nir(words, stage, &named, fail);
}

#ifdef HAVE_DXIL_SPIRV
namespace {

struct DxilLogState {
   std::string first_error;
};

static void
dxil_log_cb(void *userdata, dxil_spv_log_level level, const char *msg)
{
   auto *st = static_cast<DxilLogState *>(userdata);
   if (st && level >= DXIL_SPV_LOG_LEVEL_ERROR && st->first_error.empty() && msg)
      st->first_error = msg;
}

static mesa_shader_stage
dxil_stage_to_mesa(dxil_spv_shader_stage st)
{
   switch (st) {
   case DXIL_SPV_STAGE_VERTEX:   return MESA_SHADER_VERTEX;
   case DXIL_SPV_STAGE_HULL:     return MESA_SHADER_TESS_CTRL;
   case DXIL_SPV_STAGE_DOMAIN:   return MESA_SHADER_TESS_EVAL;
   case DXIL_SPV_STAGE_GEOMETRY: return MESA_SHADER_GEOMETRY;
   case DXIL_SPV_STAGE_PIXEL:    return MESA_SHADER_FRAGMENT;
   case DXIL_SPV_STAGE_COMPUTE:  return MESA_SHADER_COMPUTE;
   default:                      return MESA_SHADER_NONE;
   }
}

/*
 * The registers of the shader under the numbers that the rest of this file and
 * the driver use. A register of space 0 keeps its number if that is in range,
 * all others move to numbers that are free.
 */
struct RegisterMap {
   struct Entry {
      unsigned kind, space, reg, count, slot;
      unsigned limit;
   };
   std::vector<Entry> entries;
   unsigned max_images = 0;

   static bool is_buffer(dxil_spv_resource_kind kind)
   {
      return kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER || kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER;
   }
   void add(unsigned kind, const dxil_spv_d3d_binding &d)
   {
      static const unsigned limits[] = { 14, 128, 32, 16 };
      Entry e = { kind, d.register_space, d.register_index, d.range_size ? d.range_size : 1u, 0, limits[kind] };
      e.count = MIN2(e.count, unsigned(DXBC_NIR_MAX_INDEXED));   /* or without a size */
      if (kind == DXBC_NIR_UAV && !is_buffer(d.kind))
         e.limit = MIN2(e.limit, max_images);
      for (const Entry &o : entries) {
         if (o.kind == kind && o.space == e.space && o.reg == e.reg)
            return;
      }
      entries.push_back(e);
   }
   /* false: more registers than there are numbers. */
   bool number()
   {
      bool taken[4][128] = {};
      for (unsigned pass = 0; pass < 2; pass++) {
         for (Entry &e : entries) {
            const bool stays = !e.space && e.reg < e.limit && e.count <= e.limit - e.reg;
            if (stays != (pass == 0))
               continue;
            unsigned at = stays ? e.reg : 0;
            for (unsigned k = 0; !stays && k < e.count && at + e.count <= e.limit; k++) {
               if (taken[e.kind][at + k]) {
                  at += k + 1;
                  k = ~0u;   /* from the start of the next place */
               }
            }
            if (at + e.count > e.limit)
               return false;
            for (unsigned k = 0; k < e.count; k++)
               taken[e.kind][at + k] = true;
            e.slot = at;
         }
      }
      return true;
   }
   unsigned slot(unsigned kind, const dxil_spv_d3d_binding &d) const
   {
      for (const Entry &e : entries) {
         if (e.kind == kind && e.space == d.register_space && d.register_index >= e.reg && d.register_index - e.reg < e.count)
            return e.slot + d.register_index - e.reg;
      }
      return d.register_index;
   }
   bool report(struct dxbc_nir_bindings *out) const
   {
      for (const Entry &e : entries) {
         if (!e.space && e.slot == e.reg)
            continue;
         if (out->num_moved >= ARRAY_SIZE(out->moved))
            return false;
         struct dxbc_nir_bindings::dxbc_nir_moved &m = out->moved[out->num_moved++];
         m.kind = (unsigned char)e.kind;
         m.slot = (unsigned char)e.slot;
         m.count = (unsigned short)e.count;
         m.space = e.space;
         m.reg = e.reg;
      }
      return true;
   }
};

static dxil_spv_bool
scan_cbv(void *map, const dxil_spv_d3d_binding *d3d, dxil_spv_cbv_vulkan_binding *vk)
{
   memset(vk, 0, sizeof(*vk));
   static_cast<RegisterMap *>(map)->add(DXBC_NIR_CBV, *d3d);
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
scan_srv(void *map, const dxil_spv_d3d_binding *d3d, dxil_spv_srv_vulkan_binding *vk)
{
   memset(vk, 0, sizeof(*vk));
   static_cast<RegisterMap *>(map)->add(DXBC_NIR_SRV, *d3d);
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
scan_sampler(void *map, const dxil_spv_d3d_binding *d3d, dxil_spv_vulkan_binding *vk)
{
   memset(vk, 0, sizeof(*vk));
   static_cast<RegisterMap *>(map)->add(DXBC_NIR_SAMPLER, *d3d);
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
scan_uav(void *map, const dxil_spv_uav_d3d_binding *d3d, dxil_spv_uav_vulkan_binding *vk)
{
   memset(vk, 0, sizeof(*vk));
   static_cast<RegisterMap *>(map)->add(DXBC_NIR_UAV, d3d->d3d_binding);
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
dxil_cbv_remap(void *map, const dxil_spv_d3d_binding *d3d, dxil_spv_cbv_vulkan_binding *vk)
{
   memset(vk, 0, sizeof(*vk));
   vk->push_constant = DXIL_SPV_FALSE;
   vk->vulkan.uniform_binding.set = SET_CBV;
   vk->vulkan.uniform_binding.binding = static_cast<const RegisterMap *>(map)->slot(DXBC_NIR_CBV, *d3d);
   vk->vulkan.uniform_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_UBO;
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
dxil_srv_remap(void *map, const dxil_spv_d3d_binding *d3d, dxil_spv_srv_vulkan_binding *vk)
{
   memset(vk, 0, sizeof(*vk));
   vk->buffer_binding.set = SET_SRV;
   vk->buffer_binding.binding = static_cast<const RegisterMap *>(map)->slot(DXBC_NIR_SRV, *d3d);
   if (d3d->kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER ||
       d3d->kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER) {
      vk->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
   } else {
      vk->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
   }
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
dxil_sampler_remap(void *map, const dxil_spv_d3d_binding *d3d, dxil_spv_vulkan_binding *vk)
{
   memset(vk, 0, sizeof(*vk));
   vk->set = SET_SAMPLER;
   vk->binding = static_cast<const RegisterMap *>(map)->slot(DXBC_NIR_SAMPLER, *d3d);
   vk->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
dxil_uav_remap(void *map, const dxil_spv_uav_d3d_binding *d3d, dxil_spv_uav_vulkan_binding *vk)
{
   memset(vk, 0, sizeof(*vk));
   vk->buffer_binding.set = SET_UAV;
   vk->buffer_binding.binding = static_cast<const RegisterMap *>(map)->slot(DXBC_NIR_UAV, d3d->d3d_binding);
   if (d3d->d3d_binding.kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER ||
       d3d->d3d_binding.kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER) {
      vk->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
   } else {
      vk->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
   }
   if (d3d->has_counter) {
      vk->counter_binding.set = SET_UAV_COUNTER;
      vk->counter_binding.binding = vk->buffer_binding.binding;
      vk->counter_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
   }
   return DXIL_SPV_TRUE;
}

} /* namespace */
#endif

extern "C" struct nir_shader *
dxil_nir_translate(const struct dxbc_nir_input *in, uint32_t code_bytes,
                   char *why, size_t why_size)
{
   Failure fail;
   fail.why = why;
   fail.size = why_size;
   if (why && why_size)
      why[0] = '\0';

#ifndef HAVE_DXIL_SPIRV
   (void)in;
   (void)code_bytes;
   fail.set("dxil-spirv not built");
   return NULL;
#else
   if (!in || !in->code || code_bytes < 8 || !in->options) {
      fail.set("no DXIL code");
      return NULL;
   }

   dxil_spv_begin_thread_allocator_context();
   DxilLogState log_state;
   dxil_spv_set_thread_log_callback(dxil_log_cb, &log_state);

   dxil_spv_parsed_blob blob = nullptr;
   dxil_spv_result res = DXIL_SPV_ERROR_PARSER;
   const uint8_t *bytes = reinterpret_cast<const uint8_t *>(in->code);

   if (code_bytes >= 32 && in->code[0] == 0x43425844u /* 'DXBC' */) {
      res = dxil_spv_parse_dxil_blob(bytes, code_bytes, &blob);
   } else if (code_bytes >= 24 && in->code[2] == 0x4C495844u /* 'DXIL' */) {
      const uint32_t bc_off = 8u + in->code[4];
      const uint32_t bc_size = in->code[5];
      if (bc_off <= code_bytes && bc_size <= code_bytes - bc_off) {
         res = dxil_spv_parse_dxil(bytes + bc_off, bc_size, &blob);
      } else {
         fail.set("DXIL ProgramHeader bitcode bounds invalid (off=%u size=%u total=%u)",
                  bc_off, bc_size, code_bytes);
      }
   } else if (code_bytes >= 8 && in->code[0] == 0xDEC04342u /* 'BC\xC0\xDE' */) {
      res = dxil_spv_parse_dxil(bytes, code_bytes, &blob);
   } else {
      fail.set("unrecognized DXIL header (w0=0x%08x w2=0x%08x)", in->code[0],
               code_bytes >= 12 ? in->code[2] : 0u);
   }

   if (res != DXIL_SPV_SUCCESS || !blob) {
      if (!fail.failed)
         fail.set("dxil_spv_parse failed (%d): %s", (int)res, log_state.first_error.c_str());
      dxil_spv_set_thread_log_callback(nullptr, nullptr);
      dxil_spv_end_thread_allocator_context();
      return NULL;
   }

   const mesa_shader_stage stage = dxil_stage_to_mesa(dxil_spv_parsed_blob_get_shader_stage(blob));
   if (stage == MESA_SHADER_NONE) {
      fail.set("unsupported DXIL shader stage");
      dxil_spv_parsed_blob_free(blob);
      dxil_spv_set_thread_log_callback(nullptr, nullptr);
      dxil_spv_end_thread_allocator_context();
      return NULL;
   }

   if (stage == MESA_SHADER_TESS_CTRL)
      dxil_hull_add_entry(blob);

   RegisterMap map;
   map.max_images = in->max_images;
   res = dxil_spv_parsed_blob_scan_resources(blob, scan_srv, scan_sampler, scan_cbv, scan_uav, &map);
   if (res != DXIL_SPV_SUCCESS || !map.number()) {
      if (res != DXIL_SPV_SUCCESS)
         fail.set("resources of the shader (%d): %s", (int)res, log_state.first_error.c_str());
      else
         fail.set("more registers than the stage has");
      dxil_spv_parsed_blob_free(blob);
      dxil_spv_set_thread_log_callback(nullptr, nullptr);
      dxil_spv_end_thread_allocator_context();
      return NULL;
   }

   dxil_spv_converter conv = nullptr;
   res = dxil_spv_create_converter(blob, &conv);
   if (res != DXIL_SPV_SUCCESS || !conv) {
      fail.set("dxil_spv_create_converter failed (%d): %s", (int)res, log_state.first_error.c_str());
      dxil_spv_parsed_blob_free(blob);
      dxil_spv_set_thread_log_callback(nullptr, nullptr);
      dxil_spv_end_thread_allocator_context();
      return NULL;
   }

   dxil_spv_converter_set_cbv_remapper(conv, dxil_cbv_remap, &map);
   dxil_spv_converter_set_srv_remapper(conv, dxil_srv_remap, &map);
   dxil_spv_converter_set_sampler_remapper(conv, dxil_sampler_remap, &map);
   dxil_spv_converter_set_uav_remapper(conv, dxil_uav_remap, &map);
   /* Leave vertex/stage IO remappers unset so dxil-spirv keeps its default
    * { start_row, start_col } locations (dxil_spirv_c's stage_io wrapper leaves
    * start_row zeroed). */

   const dxil_spv_option_physical_storage_buffer opt_bda = {
      { DXIL_SPV_OPTION_PHYSICAL_STORAGE_BUFFER }, DXIL_SPV_FALSE
   };
   const dxil_spv_option_vulkan_memory_model opt_vmm = {
      { DXIL_SPV_OPTION_VULKAN_MEMORY_MODEL }, DXIL_SPV_FALSE
   };
   const dxil_spv_option_typed_uav_read_without_format opt_uav_rf = {
      { DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT }, DXIL_SPV_TRUE
   };
   const dxil_spv_option_scalar_block_layout opt_scalar = {
      { DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT }, DXIL_SPV_TRUE, DXIL_SPV_FALSE
   };
   const dxil_spv_option_ssbo_alignment opt_ssbo_align = {
      { DXIL_SPV_OPTION_SSBO_ALIGNMENT }, 4u
   };
   const dxil_spv_option_min_precision_native_16bit opt_min16 = {
      { DXIL_SPV_OPTION_MIN_PRECISION_NATIVE_16BIT }, DXIL_SPV_FALSE
   };
   const dxil_spv_option_storage_input_output_16bit opt_io16 = {
      { DXIL_SPV_OPTION_STORAGE_INPUT_OUTPUT_16BIT }, DXIL_SPV_TRUE
   };
   const dxil_spv_option_shader_demote_to_helper opt_demote = {
      { DXIL_SPV_OPTION_SHADER_DEMOTE_TO_HELPER }, DXIL_SPV_FALSE
   };
   dxil_spv_converter_add_option(conv, &opt_bda.base);
   dxil_spv_converter_add_option(conv, &opt_vmm.base);
   dxil_spv_converter_add_option(conv, &opt_uav_rf.base);
   dxil_spv_converter_add_option(conv, &opt_scalar.base);
   dxil_spv_converter_add_option(conv, &opt_ssbo_align.base);
   dxil_spv_converter_add_option(conv, &opt_min16.base);
   dxil_spv_converter_add_option(conv, &opt_io16.base);
   dxil_spv_converter_add_option(conv, &opt_demote.base);

   res = dxil_spv_converter_run(conv);
   dxil_spv_compiled_spirv spv = {};
   if (res == DXIL_SPV_SUCCESS) {
      res = dxil_spv_converter_get_compiled_spirv(conv, &spv);
   }

   std::vector<uint32_t> words;
   if (res == DXIL_SPV_SUCCESS && spv.data && spv.size >= 20 && (spv.size & 3u) == 0u) {
      words.resize(spv.size / 4u);
      memcpy(words.data(), spv.data, spv.size);
   } else {
      fail.set("dxil_spv_converter_run failed (%d): %s", (int)res, log_state.first_error.c_str());
   }

   dxil_spv_converter_free(conv);
   dxil_spv_parsed_blob_free(blob);
   dxil_spv_set_thread_log_callback(nullptr, nullptr);
   dxil_spv_end_thread_allocator_context();

   if (words.empty())
      return NULL;

   /* dxil-spirv always emits OpEntryPoint with name "main". */
   struct nir_shader *nir = spirv_to_gallium_nir(words, stage, in, fail, "main", true);
   if (nir && in->bindings && !map.report(in->bindings)) {
      fail.set("more than %u register ranges in spaces", unsigned(ARRAY_SIZE(in->bindings->moved)));
      ralloc_free(nir);
      return NULL;
   }
   return nir;
#endif
}

extern "C" bool
dxbc_nir_set_stream_output(struct nir_shader *nir, const struct pipe_stream_output_info *so,
                           int position_reg, char *why, size_t why_size)
{
   Failure fail;
   fail.why = why;
   fail.size = why_size;
   struct dxbc_nir_signature_entry position = {};
   position.system_value = 1;
   position.reg = (uint32_t)MAX2(position_reg, 0);
   position.mask = 0xf;
   struct dxbc_nir_input in = {};
   in.stream_output = so;
   in.have_signatures = true;
   in.outputs = &position;
   in.num_outputs = position_reg >= 0 ? 1 : 0;
   return add_stream_output(nir, &in, fail);
}

extern "C" void
dxbc_nir_merge_tess_info(struct nir_shader *tes, const struct nir_shader *tcs)
{
   if (!tes || !tcs)
      return;
   if (tes->info.tess._primitive_mode == TESS_PRIMITIVE_UNSPECIFIED)
      tes->info.tess._primitive_mode = tcs->info.tess._primitive_mode;
   tes->info.tess.spacing = tcs->info.tess.spacing != TESS_SPACING_UNSPECIFIED ?
      tcs->info.tess.spacing : tes->info.tess.spacing;
   tes->info.tess.point_mode = tcs->info.tess.point_mode || tes->info.tess.point_mode;
   tes->info.tess.tcs_vertices_out = tcs->info.tess.tcs_vertices_out;
   /* Upper left (SPIR-V's default domain origin) -> lower left (Gallium). */
   tes->info.tess.ccw = !(tcs->info.tess.ccw || tes->info.tess.ccw);
}

/* The variables of dxbc_nir_alpha_to_red: what replaces each colour output. */
struct AlphaOutputs {
   nir_variable *red[8];
};

static bool
alpha_store_to_red(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const AlphaOutputs *outputs = (const AlphaOutputs *)data;
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_out || var->data.index ||
       var->data.location < FRAG_RESULT_DATA0 || var->data.location > FRAG_RESULT_DATA7)
      return false;
   nir_variable *red = outputs->red[var->data.location - FRAG_RESULT_DATA0];
   if (!red || var == red || var->data.location_frac > 3)
      return false;
   const unsigned alpha = 3 - var->data.location_frac;
   if (alpha >= intr->num_components || !(nir_intrinsic_write_mask(intr) & BITFIELD_BIT(alpha)))
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *value = nir_f2f32(b, nir_channel(b, intr->src[1].ssa, alpha));
   nir_store_var(b, red, nir_replicate(b, value, 4), 0xf);
   return true;
}

extern "C" bool
dxbc_nir_alpha_to_red(struct nir_shader *nir, unsigned targets)
{
   AlphaOutputs outputs = {};
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location < FRAG_RESULT_DATA0 || var->data.location > FRAG_RESULT_DATA7 ||
          !(targets & BITFIELD_BIT(var->data.location - FRAG_RESULT_DATA0)) || var->data.index)
         continue;
      if (!glsl_type_is_vector_or_scalar(var->type) ||
          glsl_get_base_type(var->type) == GLSL_TYPE_INT || glsl_get_base_type(var->type) == GLSL_TYPE_UINT)
         return false;
      outputs.red[var->data.location - FRAG_RESULT_DATA0] = var;   /* replaced below */
   }
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);

   for (unsigned i = 0; i < ARRAY_SIZE(outputs.red); i++) {
      const nir_variable *old = outputs.red[i];
      if (!old)
         continue;
      nir_variable *red = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "alpha_target");
      red->data.location = FRAG_RESULT_DATA0 + i;
      red->data.driver_location = old->data.driver_location;
      outputs.red[i] = red;
   }
   nir_shader_intrinsics_pass(nir, alpha_store_to_red, nir_metadata_control_flow, &outputs);
   nir_foreach_shader_out_variable_safe(var, nir) {
      if (var->data.index || var->data.location < FRAG_RESULT_DATA0 || var->data.location > FRAG_RESULT_DATA7)
         continue;
      nir_variable *red = outputs.red[var->data.location - FRAG_RESULT_DATA0];
      if (red && red != var)
         var->data.mode = nir_var_shader_temp;
   }
   nir_fixup_deref_modes(nir);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables, (nir_variable_mode)(nir_var_function_temp | nir_var_shader_temp), NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   return true;
}

extern "C" bool
dxbc_nir_enabled(void)
{
   /* 0: not read yet, 1: off, 2: on. A race reads it twice, harmlessly. */
   static volatile int state = 0;
   if (!state) {
      bool on = false;
      const char *env = os_get_option("SUNXI_DXBC");
      if (env)
         on = !strcmp(env, "spirv");
#if defined(_WIN32) && defined(MESA_DEBUG) && MESA_DEBUG
      else
         on = GetFileAttributesA("C:\\ProgramData\\sunxi\\dxbcspirv") != INVALID_FILE_ATTRIBUTES;
#endif
      state = on ? 2 : 1;
   }
   return state == 2;
}
