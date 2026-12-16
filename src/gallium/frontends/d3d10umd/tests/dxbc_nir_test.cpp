/* SPDX-License-Identifier: MIT */

/*
 * dxbc_nir_test.cpp --
 *    Host test of the two ways from DXBC to NIR of the d3d10umd frontend:
 *    ShaderTGSI.c + tgsi_to_nir (with the fix-ups of CreateShaderState in
 *    Shader.cpp) and DxbcNir.cpp (dxbc-spirv + spirv_to_nir). Hand-assembled
 *    vs_4_0, ps_4_0 and gs_4_0 shaders go through both; the I/O variables,
 *    system values, constant buffer and texture bindings, stream output and
 *    geometry shader properties of the two NIR shaders must be the same.
 *
 *    DXBC_NIR_TEST_PRINT=1 prints both NIR shaders.
 */

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "DriverIncludes.h"
#include "DxbcNir.h"
#include "ShaderParse.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "nir/tgsi_to_nir.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "tgsi/tgsi_parse.h"
#include "tgsi/tgsi_ureg.h"
#include "util/ralloc.h"
#include "util/u_prim.h"
#include "util/format/u_format.h"

/* ------------------------------------------------------------------------ */
/* What the translation files take from the rest of the frontend (Debug.cpp) */

extern "C" {
#if MESA_DEBUG
unsigned st_debug = 0;
#endif

void
DebugPrintf(const char *format, ...)
{
   va_list ap;
   va_start(ap, format);
   vfprintf(stderr, format, ap);
   va_end(ap);
}

bool SunxiDrawLogEnabled(void) { return false; }
bool SunxiDrawDumpEnabled(void) { return false; }
bool SunxiShareDumpEnabled(void) { return false; }
unsigned SunxiTraceEpoch(void) { return 0; }

void
SunxiDrawLog(const char *format, ...)
{
}

void
AssertFail(const char *expr, const char *file, unsigned line, const char *function)
{
   fprintf(stderr, "%s:%u: %s: assertion failed: %s\n", file, line, function, expr);
   abort();
}
}

/* ------------------------------------------------------------------------ */
/* A small DXBC (shader model 4.0) assembler                                 */

namespace {

struct Op {
   uint32_t token;
   std::vector<uint32_t> idx;
};

/* Operand of a register: 4 components with a write mask. */
static Op
dst(D3D10_SB_OPERAND_TYPE type, uint32_t reg, unsigned mask = 0xf)
{
   Op o;
   o.token = ENCODE_D3D10_SB_OPERAND_NUM_COMPONENTS(D3D10_SB_OPERAND_4_COMPONENT) |
             ENCODE_D3D10_SB_OPERAND_4_COMPONENT_SELECTION_MODE(D3D10_SB_OPERAND_4_COMPONENT_MASK_MODE) |
             ENCODE_D3D10_SB_OPERAND_4_COMPONENT_MASK(mask << 4) |
             ENCODE_D3D10_SB_OPERAND_TYPE(type) |
             ENCODE_D3D10_SB_OPERAND_INDEX_DIMENSION(D3D10_SB_OPERAND_INDEX_1D) |
             ENCODE_D3D10_SB_OPERAND_INDEX_REPRESENTATION(0, D3D10_SB_OPERAND_INDEX_IMMEDIATE32);
   o.idx = {reg};
   return o;
}

/* "xyzw" style swizzle */
static uint32_t
swz(const char *s)
{
   unsigned c[4];
   for (unsigned i = 0; i < 4; i++)
      c[i] = s[i] == 'x' ? 0 : s[i] == 'y' ? 1 : s[i] == 'z' ? 2 : 3;
   return ENCODE_D3D10_SB_OPERAND_4_COMPONENT_SWIZZLE(c[0], c[1], c[2], c[3]);
}

/* Swizzled source, 1D (v#, r#, t#) or 2D (cb#[n], v[vertex][reg]) index. */
static Op
src(D3D10_SB_OPERAND_TYPE type, std::vector<uint32_t> idx, const char *s = "xyzw")
{
   Op o;
   o.token = ENCODE_D3D10_SB_OPERAND_NUM_COMPONENTS(D3D10_SB_OPERAND_4_COMPONENT) |
             ENCODE_D3D10_SB_OPERAND_4_COMPONENT_SELECTION_MODE(D3D10_SB_OPERAND_4_COMPONENT_SWIZZLE_MODE) |
             swz(s) | ENCODE_D3D10_SB_OPERAND_TYPE(type) |
             ENCODE_D3D10_SB_OPERAND_INDEX_DIMENSION(idx.size() == 2 ? D3D10_SB_OPERAND_INDEX_2D
                                                                     : D3D10_SB_OPERAND_INDEX_1D) |
             ENCODE_D3D10_SB_OPERAND_INDEX_REPRESENTATION(0, D3D10_SB_OPERAND_INDEX_IMMEDIATE32) |
             ENCODE_D3D10_SB_OPERAND_INDEX_REPRESENTATION(1, D3D10_SB_OPERAND_INDEX_IMMEDIATE32);
   o.idx = idx;
   return o;
}

/* Operand without components (s#, and t# / s# of a declaration). */
static Op
reg0(D3D10_SB_OPERAND_TYPE type, uint32_t reg)
{
   Op o;
   o.token = ENCODE_D3D10_SB_OPERAND_NUM_COMPONENTS(D3D10_SB_OPERAND_0_COMPONENT) |
             ENCODE_D3D10_SB_OPERAND_TYPE(type) |
             ENCODE_D3D10_SB_OPERAND_INDEX_DIMENSION(D3D10_SB_OPERAND_INDEX_1D) |
             ENCODE_D3D10_SB_OPERAND_INDEX_REPRESENTATION(0, D3D10_SB_OPERAND_INDEX_IMMEDIATE32);
   o.idx = {reg};
   return o;
}

/* GS input declaration v[vertices][reg] */
static Op
dst_gs_input(uint32_t vertices, uint32_t reg)
{
   Op o = dst(D3D10_SB_OPERAND_TYPE_INPUT, 0);
   o.token = (o.token & ~D3D10_SB_OPERAND_INDEX_DIMENSION_MASK) |
             ENCODE_D3D10_SB_OPERAND_INDEX_DIMENSION(D3D10_SB_OPERAND_INDEX_2D) |
             ENCODE_D3D10_SB_OPERAND_INDEX_REPRESENTATION(1, D3D10_SB_OPERAND_INDEX_IMMEDIATE32);
   o.idx = {vertices, reg};
   return o;
}

/* Operand without index (vThreadID, vDomain, ...): 4 components, a write
 * mask (declarations) or a swizzle (sources). */
static Op
dst0(uint32_t type, unsigned mask = 0xf)
{
   Op o;
   o.token = ENCODE_D3D10_SB_OPERAND_NUM_COMPONENTS(D3D10_SB_OPERAND_4_COMPONENT) |
             ENCODE_D3D10_SB_OPERAND_4_COMPONENT_SELECTION_MODE(D3D10_SB_OPERAND_4_COMPONENT_MASK_MODE) |
             ENCODE_D3D10_SB_OPERAND_4_COMPONENT_MASK(mask << 4) |
             ENCODE_D3D10_SB_OPERAND_TYPE(type) |
             ENCODE_D3D10_SB_OPERAND_INDEX_DIMENSION(D3D10_SB_OPERAND_INDEX_0D);
   return o;
}

static Op
src0(uint32_t type, const char *s = "xyzw")
{
   Op o;
   o.token = ENCODE_D3D10_SB_OPERAND_NUM_COMPONENTS(D3D10_SB_OPERAND_4_COMPONENT) |
             ENCODE_D3D10_SB_OPERAND_4_COMPONENT_SELECTION_MODE(D3D10_SB_OPERAND_4_COMPONENT_SWIZZLE_MODE) |
             swz(s) | ENCODE_D3D10_SB_OPERAND_TYPE(type) |
             ENCODE_D3D10_SB_OPERAND_INDEX_DIMENSION(D3D10_SB_OPERAND_INDEX_0D);
   return o;
}

/* Scalar operand without index (vOutputControlPointID,
 * vThreadIDInGroupFlattened). */
static Op
scalar0(uint32_t type)
{
   Op o;
   o.token = ENCODE_D3D10_SB_OPERAND_NUM_COMPONENTS(D3D10_SB_OPERAND_1_COMPONENT) |
             ENCODE_D3D10_SB_OPERAND_TYPE(type) |
             ENCODE_D3D10_SB_OPERAND_INDEX_DIMENSION(D3D10_SB_OPERAND_INDEX_0D);
   return o;
}

/* l(v): a scalar 32-bit immediate */
static Op
imm(uint32_t v)
{
   Op o;
   o.token = ENCODE_D3D10_SB_OPERAND_NUM_COMPONENTS(D3D10_SB_OPERAND_1_COMPONENT) |
             ENCODE_D3D10_SB_OPERAND_TYPE(D3D10_SB_OPERAND_TYPE_IMMEDIATE32) |
             ENCODE_D3D10_SB_OPERAND_INDEX_DIMENSION(D3D10_SB_OPERAND_INDEX_0D);
   o.idx = {v};
   return o;
}

/* type[r#.x + 0][reg]: a control point array indexed by a temporary. */
static Op
src_cp_rel(uint32_t type, uint32_t temp, uint32_t reg, const char *s = "xyzw")
{
   Op o;
   o.token = ENCODE_D3D10_SB_OPERAND_NUM_COMPONENTS(D3D10_SB_OPERAND_4_COMPONENT) |
             ENCODE_D3D10_SB_OPERAND_4_COMPONENT_SELECTION_MODE(D3D10_SB_OPERAND_4_COMPONENT_SWIZZLE_MODE) |
             swz(s) | ENCODE_D3D10_SB_OPERAND_TYPE(type) |
             ENCODE_D3D10_SB_OPERAND_INDEX_DIMENSION(D3D10_SB_OPERAND_INDEX_2D) |
             ENCODE_D3D10_SB_OPERAND_INDEX_REPRESENTATION(0, D3D10_SB_OPERAND_INDEX_IMMEDIATE32_PLUS_RELATIVE) |
             ENCODE_D3D10_SB_OPERAND_INDEX_REPRESENTATION(1, D3D10_SB_OPERAND_INDEX_IMMEDIATE32);
   const uint32_t rel = ENCODE_D3D10_SB_OPERAND_NUM_COMPONENTS(D3D10_SB_OPERAND_4_COMPONENT) |
                        ENCODE_D3D10_SB_OPERAND_4_COMPONENT_SELECTION_MODE(D3D10_SB_OPERAND_4_COMPONENT_SELECT_1_MODE) |
                        ENCODE_D3D10_SB_OPERAND_4_COMPONENT_SELECT_1(D3D10_SB_4_COMPONENT_X) |
                        ENCODE_D3D10_SB_OPERAND_TYPE(D3D10_SB_OPERAND_TYPE_TEMP) |
                        ENCODE_D3D10_SB_OPERAND_INDEX_DIMENSION(D3D10_SB_OPERAND_INDEX_1D) |
                        ENCODE_D3D10_SB_OPERAND_INDEX_REPRESENTATION(0, D3D10_SB_OPERAND_INDEX_IMMEDIATE32);
   o.idx = {0, rel, temp, reg};
   return o;
}

/* Control point declaration type[count][reg] */
static Op
dst_cp(uint32_t type, uint32_t count, uint32_t reg, unsigned mask = 0xf)
{
   Op o = dst((D3D10_SB_OPERAND_TYPE)type, 0, mask);
   o.token = (o.token & ~D3D10_SB_OPERAND_INDEX_DIMENSION_MASK) |
             ENCODE_D3D10_SB_OPERAND_INDEX_DIMENSION(D3D10_SB_OPERAND_INDEX_2D) |
             ENCODE_D3D10_SB_OPERAND_INDEX_REPRESENTATION(1, D3D10_SB_OPERAND_INDEX_IMMEDIATE32);
   o.idx = {count, reg};
   return o;
}

class Asm {
public:
   explicit Asm(D3D10_SB_TOKENIZED_PROGRAM_TYPE type, unsigned major = 4)
   {
      code.push_back(ENCODE_D3D10_SB_TOKENIZED_PROGRAM_VERSION_TOKEN(type, major, 0));
      code.push_back(0);
   }

   /* opcode, opcode-specific bits, operands, extra trailing tokens */
   void op(D3D10_SB_OPCODE_TYPE opcode, uint32_t specific, std::vector<Op> ops,
           std::vector<uint32_t> extra = {})
   {
      std::vector<uint32_t> body;
      for (const Op &o : ops) {
         body.push_back(o.token);
         body.insert(body.end(), o.idx.begin(), o.idx.end());
      }
      body.insert(body.end(), extra.begin(), extra.end());
      code.push_back(ENCODE_D3D10_SB_OPCODE_TYPE(opcode) | specific |
                     ENCODE_D3D10_SB_TOKENIZED_INSTRUCTION_LENGTH(1 + body.size()));
      code.insert(code.end(), body.begin(), body.end());
   }

   void ins(D3D10_SB_OPCODE_TYPE opcode, std::vector<Op> ops) { op(opcode, 0, ops); }

   std::vector<uint32_t> finish()
   {
      code[1] = (uint32_t)code.size();
      return code;
   }

private:
   std::vector<uint32_t> code;
};

/* ------------------------------------------------------------------------ */
/* Test shaders                                                              */

struct TestShader {
   const char *name;
   mesa_shader_stage stage;
   std::vector<uint32_t> code;
   std::vector<dxbc_nir_signature_entry> inputs, outputs;
   /* stream output (D3D registers), num_outputs 0: none */
   struct pipe_stream_output_info so;
   /* hull / domain shaders: patch constants */
   std::vector<dxbc_nir_signature_entry> patch;
};

/*
 * vs_4_0
 * dcl_constantbuffer cb0[4], immediateIndexed
 * dcl_constantbuffer cb2[1], immediateIndexed
 * dcl_input v0.xyzw / v1.xyzw / v2.xy
 * dcl_input_sgv v3.x, vertex_id
 * dcl_output_siv o0.xyzw, position
 * dcl_output o1.xyzw / o2.xy
 * dcl_temps 1
 * mul r0, v0.xxxx, cb0[0]; mad r0, v0.yyyy, cb0[1], r0
 * mad r0, v0.zzzz, cb0[2], r0; mad o0, v0.wwww, cb0[3], r0
 * mul o1, v1, cb2[0]
 * utof r0.x, v3.x; add o2.xy, v2.xyxx, r0.xxxx
 * ret
 */
static TestShader
make_vs()
{
   using namespace std;
   Asm a(D3D10_SB_VERTEX_SHADER);
   const uint32_t cb_dcl = ENCODE_D3D10_SB_D3D10_SB_CONSTANT_BUFFER_ACCESS_PATTERN(D3D10_SB_CONSTANT_BUFFER_IMMEDIATE_INDEXED);
   a.op(D3D10_SB_OPCODE_DCL_CONSTANT_BUFFER, cb_dcl, {src(D3D10_SB_OPERAND_TYPE_CONSTANT_BUFFER, {0, 4})});
   a.op(D3D10_SB_OPCODE_DCL_CONSTANT_BUFFER, cb_dcl, {src(D3D10_SB_OPERAND_TYPE_CONSTANT_BUFFER, {2, 1})});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst(D3D10_SB_OPERAND_TYPE_INPUT, 0)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst(D3D10_SB_OPERAND_TYPE_INPUT, 1)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst(D3D10_SB_OPERAND_TYPE_INPUT, 2, 0x3)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT_SGV, 0, {dst(D3D10_SB_OPERAND_TYPE_INPUT, 3, 0x1)},
        {ENCODE_D3D10_SB_NAME(D3D10_SB_NAME_VERTEX_ID)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT_SIV, 0, {dst(D3D10_SB_OPERAND_TYPE_OUTPUT, 0)},
        {ENCODE_D3D10_SB_NAME(D3D10_SB_NAME_POSITION)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(D3D10_SB_OPERAND_TYPE_OUTPUT, 1)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(D3D10_SB_OPERAND_TYPE_OUTPUT, 2, 0x3)});
   a.op(D3D10_SB_OPCODE_DCL_TEMPS, 0, {}, {1});

   const D3D10_SB_OPERAND_TYPE V = D3D10_SB_OPERAND_TYPE_INPUT, R = D3D10_SB_OPERAND_TYPE_TEMP,
                               O = D3D10_SB_OPERAND_TYPE_OUTPUT, CB = D3D10_SB_OPERAND_TYPE_CONSTANT_BUFFER;
   a.ins(D3D10_SB_OPCODE_MUL, {dst(R, 0), src(V, {0}, "xxxx"), src(CB, {0, 0})});
   a.ins(D3D10_SB_OPCODE_MAD, {dst(R, 0), src(V, {0}, "yyyy"), src(CB, {0, 1}), src(R, {0})});
   a.ins(D3D10_SB_OPCODE_MAD, {dst(R, 0), src(V, {0}, "zzzz"), src(CB, {0, 2}), src(R, {0})});
   a.ins(D3D10_SB_OPCODE_MAD, {dst(O, 0), src(V, {0}, "wwww"), src(CB, {0, 3}), src(R, {0})});
   a.ins(D3D10_SB_OPCODE_MUL, {dst(O, 1), src(V, {1}), src(CB, {2, 0})});
   a.ins(D3D10_SB_OPCODE_UTOF, {dst(R, 0, 0x1), src(V, {3}, "xxxx")});
   a.ins(D3D10_SB_OPCODE_ADD, {dst(O, 2, 0x3), src(V, {2}, "xyxx"), src(R, {0}, "xxxx")});
   a.op(D3D10_SB_OPCODE_RET, 0, {});

   TestShader t = {};
   t.name = "vs_4_0";
   t.stage = MESA_SHADER_VERTEX;
   t.code = a.finish();
   t.inputs = {{0, 0, 0xf}, {0, 1, 0xf}, {0, 2, 0x3}, {D3D10_SB_NAME_VERTEX_ID, 3, 0x1}};
   t.outputs = {{D3D10_SB_NAME_POSITION, 0, 0xf}, {0, 1, 0xf}, {0, 2, 0x3}};
   return t;
}

/*
 * An operand with a minimum precision, as the D3D11.1 runtime passes
 * min16float / min10float code on the D3D11.1 DDI: bit 31 of the operand
 * token, then an extended operand token (modifier type, source modifier,
 * D3D11_SB_OPERAND_MIN_PRECISION_*) before the index.
 */
static Op
minp(Op o, D3D10_SB_OPERAND_MODIFIER modifier = D3D10_SB_OPERAND_MODIFIER_NONE,
     uint32_t precision = D3D11_SB_OPERAND_MIN_PRECISION_FLOAT_2_8)
{
   o.token |= ENCODE_D3D10_SB_OPERAND_EXTENDED(1);
   o.idx.insert(o.idx.begin(), ENCODE_D3D10_SB_EXTENDED_OPERAND_TYPE(D3D10_SB_EXTENDED_OPERAND_MODIFIER) |
                               ENCODE_D3D10_SB_EXTENDED_OPERAND_MODIFIER(modifier) |
                               ENCODE_D3D11_SB_OPERAND_MIN_PRECISION(precision));
   return o;
}

/*
 * vs_4_0 with minimum precision operands (explorer's vertex shader on the
 * D3D11 DDI read "o32769" = 0x8001, the extended token, as its output index):
 * dcl_input v0.xyzw / v1.xyzw {min2_8}
 * dcl_output_siv o0.xyzw, position
 * dcl_output o1.xyzw {min2_8}
 * mov o0, v0
 * mul o1.xyzw {min2_8}, -v1.xyzw {min2_8}, v1.yxwz {min16f}
 * ret
 */
static TestShader
make_vs_minp()
{
   Asm a(D3D10_SB_VERTEX_SHADER);
   const D3D10_SB_OPERAND_TYPE V = D3D10_SB_OPERAND_TYPE_INPUT, O = D3D10_SB_OPERAND_TYPE_OUTPUT;
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst(V, 0)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {minp(dst(V, 1))});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT_SIV, 0, {dst(O, 0)}, {ENCODE_D3D10_SB_NAME(D3D10_SB_NAME_POSITION)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {minp(dst(O, 1))});
   a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 0), src(V, {0})});
   a.ins(D3D10_SB_OPCODE_MUL, {minp(dst(O, 1)), minp(src(V, {1}), D3D10_SB_OPERAND_MODIFIER_NEG),
                               minp(src(V, {1}, "yxwz"), D3D10_SB_OPERAND_MODIFIER_NONE,
                                    D3D11_SB_OPERAND_MIN_PRECISION_FLOAT_16)});
   a.op(D3D10_SB_OPCODE_RET, 0, {});

   TestShader t = {};
   t.name = "vs_4_0 min precision";
   t.stage = MESA_SHADER_VERTEX;
   t.code = a.finish();
   t.inputs = {{0, 0, 0xf}, {0, 1, 0xf}};
   t.outputs = {{D3D10_SB_NAME_POSITION, 0, 0xf}, {0, 1, 0xf}};
   return t;
}

/*
 * ps_4_0
 * dcl_constantbuffer cb1[2], immediateIndexed
 * dcl_sampler s0, mode_default / s1, mode_default
 * dcl_resource_texture2d (float,float,float,float) t0 / t3
 * dcl_input_ps_siv linear noperspective v0.xy, position
 * dcl_input_ps linear v1.xyzw
 * dcl_input_ps linear v2.xy
 * dcl_output o0.xyzw / o1.xyzw
 * dcl_temps 2
 * sample r0, v2.xyxx, t0.xyzw, s0
 * sample r1, v2.xyxx, t3.xyzw, s1
 * mul r0, r0, r1; mul r0, r0, v1
 * add o0, r0, v0.xyxx
 * mul o1, v1, cb1[1]
 * ret
 */
static TestShader
make_ps()
{
   Asm a(D3D10_SB_PIXEL_SHADER);
   const D3D10_SB_OPERAND_TYPE V = D3D10_SB_OPERAND_TYPE_INPUT, R = D3D10_SB_OPERAND_TYPE_TEMP,
                               O = D3D10_SB_OPERAND_TYPE_OUTPUT, CB = D3D10_SB_OPERAND_TYPE_CONSTANT_BUFFER,
                               T = D3D10_SB_OPERAND_TYPE_RESOURCE, S = D3D10_SB_OPERAND_TYPE_SAMPLER;
   a.op(D3D10_SB_OPCODE_DCL_CONSTANT_BUFFER,
        ENCODE_D3D10_SB_D3D10_SB_CONSTANT_BUFFER_ACCESS_PATTERN(D3D10_SB_CONSTANT_BUFFER_IMMEDIATE_INDEXED),
        {src(CB, {1, 2})});
   a.op(D3D10_SB_OPCODE_DCL_SAMPLER, ENCODE_D3D10_SB_SAMPLER_MODE(D3D10_SB_SAMPLER_MODE_DEFAULT), {reg0(S, 0)});
   a.op(D3D10_SB_OPCODE_DCL_SAMPLER, ENCODE_D3D10_SB_SAMPLER_MODE(D3D10_SB_SAMPLER_MODE_DEFAULT), {reg0(S, 1)});
   const uint32_t float4 = ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_X) |
                           ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_Y) |
                           ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_Z) |
                           ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_W);
   a.op(D3D10_SB_OPCODE_DCL_RESOURCE, ENCODE_D3D10_SB_RESOURCE_DIMENSION(D3D10_SB_RESOURCE_DIMENSION_TEXTURE2D),
        {reg0(T, 0)}, {float4});
   a.op(D3D10_SB_OPCODE_DCL_RESOURCE, ENCODE_D3D10_SB_RESOURCE_DIMENSION(D3D10_SB_RESOURCE_DIMENSION_TEXTURE2D),
        {reg0(T, 3)}, {float4});
   a.op(D3D10_SB_OPCODE_DCL_INPUT_PS_SIV,
        ENCODE_D3D10_SB_INPUT_INTERPOLATION_MODE(D3D10_SB_INTERPOLATION_LINEAR_NOPERSPECTIVE),
        {dst(V, 0, 0x3)}, {ENCODE_D3D10_SB_NAME(D3D10_SB_NAME_POSITION)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT_PS, ENCODE_D3D10_SB_INPUT_INTERPOLATION_MODE(D3D10_SB_INTERPOLATION_LINEAR),
        {dst(V, 1)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT_PS, ENCODE_D3D10_SB_INPUT_INTERPOLATION_MODE(D3D10_SB_INTERPOLATION_LINEAR),
        {dst(V, 2, 0x3)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 0)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 1)});
   a.op(D3D10_SB_OPCODE_DCL_TEMPS, 0, {}, {2});

   Op t0 = src(T, {0}), t3 = src(T, {3});
   a.ins(D3D10_SB_OPCODE_SAMPLE, {dst(R, 0), src(V, {2}, "xyxx"), t0, reg0(S, 0)});
   a.ins(D3D10_SB_OPCODE_SAMPLE, {dst(R, 1), src(V, {2}, "xyxx"), t3, reg0(S, 1)});
   a.ins(D3D10_SB_OPCODE_MUL, {dst(R, 0), src(R, {0}), src(R, {1})});
   a.ins(D3D10_SB_OPCODE_MUL, {dst(R, 0), src(R, {0}), src(V, {1})});
   a.ins(D3D10_SB_OPCODE_ADD, {dst(O, 0), src(R, {0}), src(V, {0}, "xyxx")});
   a.ins(D3D10_SB_OPCODE_MUL, {dst(O, 1), src(V, {1}), src(CB, {1, 1})});
   a.op(D3D10_SB_OPCODE_RET, 0, {});

   TestShader t = {};
   t.name = "ps_4_0";
   t.stage = MESA_SHADER_FRAGMENT;
   t.code = a.finish();
   t.inputs = {{D3D10_SB_NAME_POSITION, 0, 0xf}, {0, 1, 0xf}, {0, 2, 0x3}};
   t.outputs = {{0, 0, 0xf}, {0, 1, 0xf}};
   return t;
}

/*
 * gs_4_0
 * dcl_input_siv v[3][0].xyzw, position
 * dcl_input v[3][1].xyzw
 * dcl_inputprimitive triangle
 * dcl_outputtopology trianglestrip
 * dcl_output_siv o0.xyzw, position
 * dcl_output o1.xyzw
 * dcl_maxout 3
 * (mov o0, v[i][0]; mov o1, v[i][1]; emit) for i = 0..2
 * cut
 * ret
 * with stream output of o1.xyzw (and o0.xy) to buffer 0 when so is set.
 */
static TestShader
make_gs(bool so)
{
   Asm a(D3D10_SB_GEOMETRY_SHADER);
   const D3D10_SB_OPERAND_TYPE V = D3D10_SB_OPERAND_TYPE_INPUT, O = D3D10_SB_OPERAND_TYPE_OUTPUT;
   a.op(D3D10_SB_OPCODE_DCL_INPUT_SIV, 0, {dst_gs_input(3, 0)}, {ENCODE_D3D10_SB_NAME(D3D10_SB_NAME_POSITION)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst_gs_input(3, 1)});
   a.op(D3D10_SB_OPCODE_DCL_GS_INPUT_PRIMITIVE, ENCODE_D3D10_SB_GS_INPUT_PRIMITIVE(D3D10_SB_PRIMITIVE_TRIANGLE), {});
   a.op(D3D10_SB_OPCODE_DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY,
        ENCODE_D3D10_SB_GS_OUTPUT_PRIMITIVE_TOPOLOGY(D3D10_SB_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP), {});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT_SIV, 0, {dst(O, 0)}, {ENCODE_D3D10_SB_NAME(D3D10_SB_NAME_POSITION)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 1)});
   a.op(D3D10_SB_OPCODE_DCL_MAX_OUTPUT_VERTEX_COUNT, 0, {}, {3});
   for (uint32_t i = 0; i < 3; i++) {
      a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 0), src(V, {i, 0})});
      a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 1), src(V, {i, 1})});
      a.op(D3D10_SB_OPCODE_EMIT, 0, {});
   }
   a.op(D3D10_SB_OPCODE_CUT, 0, {});
   a.op(D3D10_SB_OPCODE_RET, 0, {});

   TestShader t = {};
   t.name = so ? "gs_4_0 + stream output" : "gs_4_0";
   t.stage = MESA_SHADER_GEOMETRY;
   t.code = a.finish();
   t.inputs = {{D3D10_SB_NAME_POSITION, 0, 0xf}, {0, 1, 0xf}};
   t.outputs = {{D3D10_SB_NAME_POSITION, 0, 0xf}, {0, 1, 0xf}};
   if (so) {
      /* o1.xyzw at 0, o0.xy at 4 dwords, stride 6 dwords */
      t.so.num_outputs = 2;
      t.so.stride[0] = 6;
      t.so.output[0].register_index = 1;
      t.so.output[0].start_component = 0;
      t.so.output[0].num_components = 4;
      t.so.output[0].dst_offset = 0;
      t.so.output[1].register_index = 0;
      t.so.output[1].start_component = 0;
      t.so.output[1].num_components = 2;
      t.so.output[1].dst_offset = 4;
   }
   return t;
}

/*
 * Packed varyings, as fxc packs them: two signature elements in one
 * register, an integer one constant-interpolated, ld and discard.
 *
 * vs_4_0                                ps_4_0
 * dcl_input v0.xyzw                     dcl_resource_texture2d (float x4) t1
 * dcl_output_siv o0.xyzw, position      dcl_input_ps linear v1.xy
 * dcl_output o1.xy                      dcl_input_ps linear v1.zw
 * dcl_output o1.zw                      dcl_input_ps constant v2.x
 * dcl_output o2.x                       dcl_output o0.xyzw
 * mov o0, v0                            dcl_temps 1
 * mov o1.xy, v0.xyxx                    ld r0, v2.xxxx, t1.xyzw
 * mov o1.zw, v0.zzzw                    add o0.xy, r0.xyxx, v1.xyxx
 * ftou o2.x, v0.x                       add o0.zw, r0.zzzw, v1.zzzw
 * ret                                   discard_nz v2.x
 *                                       ret
 */
static TestShader
make_vs_packed()
{
   Asm a(D3D10_SB_VERTEX_SHADER);
   const D3D10_SB_OPERAND_TYPE V = D3D10_SB_OPERAND_TYPE_INPUT, O = D3D10_SB_OPERAND_TYPE_OUTPUT;
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst(V, 0)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT_SIV, 0, {dst(O, 0)}, {ENCODE_D3D10_SB_NAME(D3D10_SB_NAME_POSITION)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 1, 0x3)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 1, 0xc)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 2, 0x1)});
   a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 0), src(V, {0})});
   a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 1, 0x3), src(V, {0}, "xyxx")});
   a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 1, 0xc), src(V, {0}, "zzzw")});
   a.ins(D3D10_SB_OPCODE_FTOU, {dst(O, 2, 0x1), src(V, {0}, "xxxx")});
   a.op(D3D10_SB_OPCODE_RET, 0, {});

   TestShader t = {};
   t.name = "vs_4_0 packed";
   t.stage = MESA_SHADER_VERTEX;
   t.code = a.finish();
   t.inputs = {{0, 0, 0xf}};
   t.outputs = {{D3D10_SB_NAME_POSITION, 0, 0xf}, {0, 1, 0x3}, {0, 1, 0xc}, {0, 2, 0x1}};
   return t;
}

static TestShader
make_ps_packed()
{
   Asm a(D3D10_SB_PIXEL_SHADER);
   const D3D10_SB_OPERAND_TYPE V = D3D10_SB_OPERAND_TYPE_INPUT, R = D3D10_SB_OPERAND_TYPE_TEMP,
                               O = D3D10_SB_OPERAND_TYPE_OUTPUT, T = D3D10_SB_OPERAND_TYPE_RESOURCE;
   const uint32_t float4 = ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_X) |
                           ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_Y) |
                           ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_Z) |
                           ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_W);
   a.op(D3D10_SB_OPCODE_DCL_RESOURCE, ENCODE_D3D10_SB_RESOURCE_DIMENSION(D3D10_SB_RESOURCE_DIMENSION_TEXTURE2D),
        {reg0(T, 1)}, {float4});
   const uint32_t linear = ENCODE_D3D10_SB_INPUT_INTERPOLATION_MODE(D3D10_SB_INTERPOLATION_LINEAR);
   a.op(D3D10_SB_OPCODE_DCL_INPUT_PS, linear, {dst(V, 1, 0x3)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT_PS, linear, {dst(V, 1, 0xc)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT_PS, ENCODE_D3D10_SB_INPUT_INTERPOLATION_MODE(D3D10_SB_INTERPOLATION_CONSTANT),
        {dst(V, 2, 0x1)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 0)});
   a.op(D3D10_SB_OPCODE_DCL_TEMPS, 0, {}, {1});
   a.ins(D3D10_SB_OPCODE_LD, {dst(R, 0), src(V, {2}, "xxxx"), src(T, {1})});
   a.ins(D3D10_SB_OPCODE_ADD, {dst(O, 0, 0x3), src(R, {0}, "xyxx"), src(V, {1}, "xyxx")});
   a.ins(D3D10_SB_OPCODE_ADD, {dst(O, 0, 0xc), src(R, {0}, "zzzw"), src(V, {1}, "zzzw")});
   a.op(D3D10_SB_OPCODE_DISCARD, ENCODE_D3D10_SB_INSTRUCTION_TEST_BOOLEAN(D3D10_SB_INSTRUCTION_TEST_NONZERO),
        {src(V, {2}, "xxxx")});
   a.op(D3D10_SB_OPCODE_RET, 0, {});

   TestShader t = {};
   t.name = "ps_4_0 packed";
   t.stage = MESA_SHADER_FRAGMENT;
   t.code = a.finish();
   t.inputs = {{0, 1, 0x3}, {0, 1, 0xc}, {0, 2, 0x1}};
   t.outputs = {{0, 0, 0xf}};
   return t;
}

/* ------------------------------------------------------------------------ */
/* Shader model 5: a tessellated pipeline and compute                        */

static const uint32_t float4_ret =
   ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_X) |
   ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_Y) |
   ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_Z) |
   ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_FLOAT, D3D10_SB_4_COMPONENT_W);
static const uint32_t uint4_ret =
   ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_UINT, D3D10_SB_4_COMPONENT_X) |
   ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_UINT, D3D10_SB_4_COMPONENT_Y) |
   ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_UINT, D3D10_SB_4_COMPONENT_Z) |
   ENCODE_D3D10_SB_RESOURCE_RETURN_TYPE(D3D10_SB_RETURN_TYPE_UINT, D3D10_SB_4_COMPONENT_W);

/*
 * The four stages of a tessellated draw, triangle or quad domain:
 *
 * vs_5_0                      hs_5_0 (3 or 4 control points in and out)
 * dcl_input v0.xyzw           hs_decls
 * dcl_input v1.xy             dcl_input_control_point_count n
 * dcl_output_siv o0, position dcl_output_control_point_count n
 * dcl_output o1.xy            dcl_tessellator_domain tri | quad
 * mov o0, v0                  dcl_tessellator_partitioning integer | fractional_odd
 * mov o1.xy, v1.xyxx          dcl_tessellator_output_primitive triangle_cw | triangle_ccw
 *                             dcl_constantbuffer cb0[1]
 *                             hs_control_point_phase
 *                               dcl_input vOutputControlPointID
 *                               dcl_input v[n][0].xyzw, v[n][1].xy
 *                               dcl_output o0.xyzw, o1.xy
 *                               mov r0.x, vOutputControlPointID
 *                               mov o0, v[r0.x][0]; mov o1.xy, v[r0.x][1].xyxx
 *                             hs_fork_phase
 *                               dcl_input vicp[n][0].xyzw
 *                               dcl_output_siv o0.x .. (edge factors), inside factor(s)
 *                               dcl_output oP.xyzw (a patch constant)
 *                               mov o#.x, cb0[0].x (edges) / cb0[0].y (inside)
 *                               add oP, vicp[0][0], vicp[n-1][0]
 *
 * ds_5_0                                 ps_5_0
 * dcl_input_control_point_count n        dcl_input_ps linear v1.xyzw
 * dcl_tessellator_domain tri | quad      dcl_output o0.xyzw
 * dcl_input vDomain.xyz                  mov o0, v1
 * dcl_input vicp[n][0].xyzw, [1].xy
 * dcl_input vpcP.xyzw
 * dcl_input_siv vpcI.x, inside factor
 * dcl_output_siv o0, position; dcl_output o1
 * o0 = vDomain.x * vicp[0][0] + vDomain.y * vicp[1][0] + vDomain.z * vicp[2][0]
 * o1.xy = vicp[0][1].xy; o1.zw = vpcP.zw * vpcI.x
 */
struct TessPipeline {
   TestShader vs, hs, ds, ps;
   bool quad;
};

static TessPipeline
make_tess(bool quad)
{
   const D3D10_SB_OPERAND_TYPE V = D3D10_SB_OPERAND_TYPE_INPUT, R = D3D10_SB_OPERAND_TYPE_TEMP,
                               O = D3D10_SB_OPERAND_TYPE_OUTPUT, CB = D3D10_SB_OPERAND_TYPE_CONSTANT_BUFFER;
   const D3D10_SB_OPERAND_TYPE VICP = D3D11_SB_OPERAND_TYPE_INPUT_CONTROL_POINT,
                  VPC = D3D11_SB_OPERAND_TYPE_INPUT_PATCH_CONSTANT;
   const uint32_t n = quad ? 4 : 3;
   TessPipeline p = {};
   p.quad = quad;

   {
      Asm a(D3D10_SB_VERTEX_SHADER, 5);
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst(V, 0)});
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst(V, 1, 0x3)});
      a.op(D3D10_SB_OPCODE_DCL_OUTPUT_SIV, 0, {dst(O, 0)}, {ENCODE_D3D10_SB_NAME(D3D10_SB_NAME_POSITION)});
      a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 1, 0x3)});
      a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 0), src(V, {0})});
      a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 1, 0x3), src(V, {1}, "xyxx")});
      a.op(D3D10_SB_OPCODE_RET, 0, {});
      p.vs.name = "vs_5_0 (tessellation)";
      p.vs.stage = MESA_SHADER_VERTEX;
      p.vs.code = a.finish();
      p.vs.inputs = {{0, 0, 0xf}, {0, 1, 0x3}};
      p.vs.outputs = {{D3D10_SB_NAME_POSITION, 0, 0xf}, {0, 1, 0x3}};
   }

   /* patch constants: edge factors o0.., inside factor(s), then oP */
   std::vector<dxbc_nir_signature_entry> patch;
   uint32_t inside_reg, patch_reg;
   if (quad) {
      for (uint32_t i = 0; i < 4; i++)
         patch.push_back({D3D11_SB_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR + i, i, 0x1});
      patch.push_back({D3D11_SB_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR, 4, 0x1});
      patch.push_back({D3D11_SB_NAME_FINAL_QUAD_V_INSIDE_TESSFACTOR, 5, 0x1});
      inside_reg = 4;
      patch_reg = 6;
   } else {
      for (uint32_t i = 0; i < 3; i++)
         patch.push_back({D3D11_SB_NAME_FINAL_TRI_U_EQ_0_EDGE_TESSFACTOR + i, i, 0x1});
      patch.push_back({D3D11_SB_NAME_FINAL_TRI_INSIDE_TESSFACTOR, 3, 0x1});
      inside_reg = 3;
      patch_reg = 4;
   }
   patch.push_back({0, patch_reg, 0xf});

   {
      Asm a(D3D11_SB_HULL_SHADER, 5);
      a.op(D3D11_SB_OPCODE_HS_DECLS, 0, {});
      a.op(D3D11_SB_OPCODE_DCL_INPUT_CONTROL_POINT_COUNT, ENCODE_D3D11_SB_INPUT_CONTROL_POINT_COUNT(n), {});
      a.op(D3D11_SB_OPCODE_DCL_OUTPUT_CONTROL_POINT_COUNT, ENCODE_D3D11_SB_OUTPUT_CONTROL_POINT_COUNT(n), {});
      a.op(D3D11_SB_OPCODE_DCL_TESS_DOMAIN,
           ENCODE_D3D11_SB_TESS_DOMAIN(quad ? D3D11_SB_TESSELLATOR_DOMAIN_QUAD : D3D11_SB_TESSELLATOR_DOMAIN_TRI), {});
      a.op(D3D11_SB_OPCODE_DCL_TESS_PARTITIONING,
           ENCODE_D3D11_SB_TESS_PARTITIONING(quad ? D3D11_SB_TESSELLATOR_PARTITIONING_FRACTIONAL_ODD
                                                  : D3D11_SB_TESSELLATOR_PARTITIONING_INTEGER), {});
      a.op(D3D11_SB_OPCODE_DCL_TESS_OUTPUT_PRIMITIVE,
           ENCODE_D3D11_SB_TESS_OUTPUT_PRIMITIVE(quad ? D3D11_SB_TESSELLATOR_OUTPUT_TRIANGLE_CCW
                                                      : D3D11_SB_TESSELLATOR_OUTPUT_TRIANGLE_CW), {});
      a.op(D3D10_SB_OPCODE_DCL_CONSTANT_BUFFER,
           ENCODE_D3D10_SB_D3D10_SB_CONSTANT_BUFFER_ACCESS_PATTERN(D3D10_SB_CONSTANT_BUFFER_IMMEDIATE_INDEXED),
           {src(CB, {0, 1})});

      a.op(D3D11_SB_OPCODE_HS_CONTROL_POINT_PHASE, 0, {});
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {scalar0(D3D11_SB_OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID)});
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst_cp(V, n, 0)});
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst_cp(V, n, 1, 0x3)});
      a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 0)});
      a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 1, 0x3)});
      a.op(D3D10_SB_OPCODE_DCL_TEMPS, 0, {}, {1});
      a.ins(D3D10_SB_OPCODE_MOV, {dst(R, 0, 0x1), scalar0(D3D11_SB_OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID)});
      a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 0), src_cp_rel(V, 0, 0)});
      a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 1, 0x3), src_cp_rel(V, 0, 1, "xyxx")});
      a.op(D3D10_SB_OPCODE_RET, 0, {});

      a.op(D3D11_SB_OPCODE_HS_FORK_PHASE, 0, {});
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst_cp(VICP, n, 0)});
      for (const dxbc_nir_signature_entry &e : patch) {
         if (e.system_value)
            a.op(D3D10_SB_OPCODE_DCL_OUTPUT_SIV, 0, {dst(O, e.reg, 0x1)}, {ENCODE_D3D10_SB_NAME(e.system_value)});
         else
            a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, e.reg)});
      }
      for (const dxbc_nir_signature_entry &e : patch) {
         if (!e.system_value)
            continue;
         const bool inside = e.reg >= inside_reg;
         a.ins(D3D10_SB_OPCODE_MOV, {dst(O, e.reg, 0x1), src(CB, {0, 0}, inside ? "yyyy" : "xxxx")});
      }
      a.ins(D3D10_SB_OPCODE_ADD, {dst(O, patch_reg), src(VICP, {0, 0}), src(VICP, {n - 1, 0})});
      a.op(D3D10_SB_OPCODE_RET, 0, {});

      p.hs.name = quad ? "hs_5_0 quad" : "hs_5_0 tri";
      p.hs.stage = MESA_SHADER_TESS_CTRL;
      p.hs.code = a.finish();
      p.hs.inputs = {{D3D10_SB_NAME_POSITION, 0, 0xf}, {0, 1, 0x3}};
      p.hs.outputs = {{0, 0, 0xf}, {0, 1, 0x3}};
      p.hs.patch = patch;
   }

   {
      Asm a(D3D11_SB_DOMAIN_SHADER, 5);
      a.op(D3D11_SB_OPCODE_DCL_INPUT_CONTROL_POINT_COUNT, ENCODE_D3D11_SB_INPUT_CONTROL_POINT_COUNT(n), {});
      a.op(D3D11_SB_OPCODE_DCL_TESS_DOMAIN,
           ENCODE_D3D11_SB_TESS_DOMAIN(quad ? D3D11_SB_TESSELLATOR_DOMAIN_QUAD : D3D11_SB_TESSELLATOR_DOMAIN_TRI), {});
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst0(D3D11_SB_OPERAND_TYPE_INPUT_DOMAIN_POINT, quad ? 0x3 : 0x7)});
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst_cp(VICP, n, 0)});
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst_cp(VICP, n, 1, 0x3)});
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst((D3D10_SB_OPERAND_TYPE)VPC, patch_reg)});
      a.op(D3D10_SB_OPCODE_DCL_INPUT_SIV, 0, {dst((D3D10_SB_OPERAND_TYPE)VPC, inside_reg, 0x1)},
           {(uint32_t)ENCODE_D3D10_SB_NAME(quad ? D3D11_SB_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR
                                      : D3D11_SB_NAME_FINAL_TRI_INSIDE_TESSFACTOR)});
      a.op(D3D10_SB_OPCODE_DCL_OUTPUT_SIV, 0, {dst(O, 0)}, {ENCODE_D3D10_SB_NAME(D3D10_SB_NAME_POSITION)});
      a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 1)});
      a.op(D3D10_SB_OPCODE_DCL_TEMPS, 0, {}, {1});
      const D3D10_SB_OPERAND_TYPE DOM = D3D11_SB_OPERAND_TYPE_INPUT_DOMAIN_POINT;
      a.ins(D3D10_SB_OPCODE_MUL, {dst(R, 0), src0(DOM, "xxxx"), src(VICP, {0, 0})});
      a.ins(D3D10_SB_OPCODE_MAD, {dst(R, 0), src0(DOM, "yyyy"), src(VICP, {1, 0}), src(R, {0})});
      if (quad)
         a.ins(D3D10_SB_OPCODE_ADD, {dst(O, 0), src(VICP, {3, 0}), src(R, {0})});
      else
         a.ins(D3D10_SB_OPCODE_MAD, {dst(O, 0), src0(DOM, "zzzz"), src(VICP, {2, 0}), src(R, {0})});
      a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 1, 0x3), src(VICP, {0, 1}, "xyxx")});
      a.ins(D3D10_SB_OPCODE_MUL, {dst(O, 1, 0xc), src((D3D10_SB_OPERAND_TYPE)VPC, {patch_reg}, "zzzw"),
                                  src((D3D10_SB_OPERAND_TYPE)VPC, {inside_reg}, "xxxx")});
      a.op(D3D10_SB_OPCODE_RET, 0, {});
      p.ds.name = quad ? "ds_5_0 quad" : "ds_5_0 tri";
      p.ds.stage = MESA_SHADER_TESS_EVAL;
      p.ds.code = a.finish();
      p.ds.inputs = {{0, 0, 0xf}, {0, 1, 0x3}};
      p.ds.outputs = {{D3D10_SB_NAME_POSITION, 0, 0xf}, {0, 1, 0xf}};
      p.ds.patch = patch;
   }

   {
      Asm a(D3D10_SB_PIXEL_SHADER, 5);
      a.op(D3D10_SB_OPCODE_DCL_INPUT_PS, ENCODE_D3D10_SB_INPUT_INTERPOLATION_MODE(D3D10_SB_INTERPOLATION_LINEAR),
           {dst(V, 1)});
      a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 0)});
      a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 0), src(V, {1})});
      a.op(D3D10_SB_OPCODE_RET, 0, {});
      p.ps.name = "ps_5_0 (tessellation)";
      p.ps.stage = MESA_SHADER_FRAGMENT;
      p.ps.code = a.finish();
      p.ps.inputs = {{D3D10_SB_NAME_POSITION, 0, 0xf}, {0, 1, 0xf}};
      p.ps.outputs = {{0, 0, 0xf}};
   }
   return p;
}

/*
 * cs_5_0
 * dcl_uav_typed_buffer (uint,uint,uint,uint) u0        RWBuffer<uint>
 * dcl_uav_typed_texture2d (float,float,float,float) u1 RWTexture2D<float4>
 * dcl_uav_raw u2                                       RWByteAddressBuffer
 * dcl_uav_structured u3, 8                             RWStructuredBuffer<uint2>
 * dcl_resource_structured t0, 16                       StructuredBuffer<float4>
 * dcl_resource_raw t1                                  ByteAddressBuffer
 * dcl_resource_texture2d (float,float,float,float) t2
 * dcl_sampler s3
 * dcl_input vThreadIDInGroupFlattened
 * dcl_input vThreadGroupID.x
 * dcl_input vThreadID.xy
 * dcl_tgsm_raw g0, 256
 * dcl_temps 3
 * dcl_thread_group 8, 8, 1
 * ishl r0.x, vThreadIDInGroupFlattened, l(2)
 * store_raw g0.x, r0.x, vThreadID.x
 * sync_g_t
 * ld_raw r0.y, r0.x, g0.xxxx
 * atomic_iadd u0.x, vThreadGroupID.xxxx, r0.y
 * imm_atomic_umax r1.x, u2.x, r0.x, vThreadID.y
 * ld_structured r2.xyzw, vThreadID.x, l(0), t0.xyzw
 * ld_raw r1.y, r0.x, t1.xxxx
 * sample_l r0, l(0.5), t2, s3, l(0)
 * add r2, r2, r0
 * store_uav_typed u1.xyzw, vThreadID.xyyy, r2.xyzw
 * store_structured u3.xy, vThreadID.x, l(0), r1.xyxx
 * ret
 */
static TestShader
make_cs()
{
   const D3D10_SB_OPERAND_TYPE R = D3D10_SB_OPERAND_TYPE_TEMP, T = D3D10_SB_OPERAND_TYPE_RESOURCE,
                               S = D3D10_SB_OPERAND_TYPE_SAMPLER;
   const D3D10_SB_OPERAND_TYPE U = (D3D10_SB_OPERAND_TYPE)D3D11_SB_OPERAND_TYPE_UNORDERED_ACCESS_VIEW,
                               G = (D3D10_SB_OPERAND_TYPE)D3D11_SB_OPERAND_TYPE_THREAD_GROUP_SHARED_MEMORY;
   const uint32_t TID = D3D11_SB_OPERAND_TYPE_INPUT_THREAD_ID, GID = D3D11_SB_OPERAND_TYPE_INPUT_THREAD_GROUP_ID,
                  FLAT = D3D11_SB_OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP_FLATTENED;
   Asm a(D3D11_SB_COMPUTE_SHADER, 5);
   a.op(D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_TYPED,
        ENCODE_D3D10_SB_RESOURCE_DIMENSION(D3D10_SB_RESOURCE_DIMENSION_BUFFER), {reg0(U, 0)}, {uint4_ret});
   a.op(D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_TYPED,
        ENCODE_D3D10_SB_RESOURCE_DIMENSION(D3D10_SB_RESOURCE_DIMENSION_TEXTURE2D), {reg0(U, 1)}, {float4_ret});
   a.op(D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_RAW, 0, {reg0(U, 2)});
   a.op(D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_STRUCTURED, 0, {reg0(U, 3)}, {8});
   a.op(D3D11_SB_OPCODE_DCL_RESOURCE_STRUCTURED, 0, {reg0(T, 0)}, {16});
   a.op(D3D11_SB_OPCODE_DCL_RESOURCE_RAW, 0, {reg0(T, 1)});
   a.op(D3D10_SB_OPCODE_DCL_RESOURCE, ENCODE_D3D10_SB_RESOURCE_DIMENSION(D3D10_SB_RESOURCE_DIMENSION_TEXTURE2D),
        {reg0(T, 2)}, {float4_ret});
   a.op(D3D10_SB_OPCODE_DCL_SAMPLER, ENCODE_D3D10_SB_SAMPLER_MODE(D3D10_SB_SAMPLER_MODE_DEFAULT), {reg0(S, 3)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {scalar0(FLAT)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst0(GID, 0x1)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst0(TID, 0x3)});
   a.op(D3D11_SB_OPCODE_DCL_THREAD_GROUP_SHARED_MEMORY_RAW, 0, {reg0(G, 0)}, {256});
   a.op(D3D10_SB_OPCODE_DCL_TEMPS, 0, {}, {3});
   a.op(D3D11_SB_OPCODE_DCL_THREAD_GROUP, 0, {}, {8, 8, 1});

   a.ins(D3D10_SB_OPCODE_ISHL, {dst(R, 0, 0x1), scalar0(FLAT), imm(2)});
   a.ins(D3D11_SB_OPCODE_STORE_RAW, {dst(G, 0, 0x1), src(R, {0}, "xxxx"), src0(TID, "xxxx")});
   a.op(D3D11_SB_OPCODE_SYNC,
        ENCODE_D3D11_SB_SYNC_FLAGS(D3D11_SB_SYNC_THREADS_IN_GROUP | D3D11_SB_SYNC_THREAD_GROUP_SHARED_MEMORY), {});
   a.ins(D3D11_SB_OPCODE_LD_RAW, {dst(R, 0, 0x2), src(R, {0}, "xxxx"), src(G, {0}, "xxxx")});
   a.ins(D3D11_SB_OPCODE_ATOMIC_IADD, {dst(U, 0, 0x1), src0(GID, "xxxx"), src(R, {0}, "yyyy")});
   a.ins(D3D11_SB_OPCODE_IMM_ATOMIC_UMAX, {dst(R, 1, 0x1), dst(U, 2, 0x1), src(R, {0}, "xxxx"), src0(TID, "yyyy")});
   a.ins(D3D11_SB_OPCODE_LD_STRUCTURED, {dst(R, 2), src0(TID, "xxxx"), imm(0), src(T, {0})});
   a.ins(D3D11_SB_OPCODE_LD_RAW, {dst(R, 1, 0x2), src(R, {0}, "xxxx"), src(T, {1}, "xxxx")});
   a.ins(D3D10_SB_OPCODE_SAMPLE_L, {dst(R, 0), imm(0x3f000000), src(T, {2}), reg0(S, 3), imm(0)});
   a.ins(D3D10_SB_OPCODE_ADD, {dst(R, 2), src(R, {2}), src(R, {0})});
   a.ins(D3D11_SB_OPCODE_STORE_UAV_TYPED, {dst(U, 1), src0(TID, "xyyy"), src(R, {2})});
   a.ins(D3D11_SB_OPCODE_STORE_STRUCTURED, {dst(U, 3, 0x3), src0(TID, "xxxx"), imm(0), src(R, {1}, "xyxx")});
   a.op(D3D10_SB_OPCODE_RET, 0, {});

   TestShader t = {};
   t.name = "cs_5_0";
   t.stage = MESA_SHADER_COMPUTE;
   t.code = a.finish();
   return t;
}

/*
 * cs_5_0 that a smaller thread group can run (no groupshared memory, no
 * barrier), reading every ID:
 * dcl_uav_raw u0
 * dcl_input vThreadIDInGroupFlattened, vThreadGroupID.x, vThreadIDInGroup.x, vThreadID.x
 * dcl_temps 1
 * dcl_thread_group 64, 1, 1
 * iadd r0.x, vThreadIDInGroupFlattened, vThreadGroupID.x
 * iadd r0.x, r0.x, vThreadIDInGroup.x
 * ishl r0.y, vThreadID.x, l(2)
 * store_raw u0.x, r0.y, r0.x
 */
static TestShader
make_cs_split()
{
   const D3D10_SB_OPERAND_TYPE R = D3D10_SB_OPERAND_TYPE_TEMP;
   const D3D10_SB_OPERAND_TYPE U = (D3D10_SB_OPERAND_TYPE)D3D11_SB_OPERAND_TYPE_UNORDERED_ACCESS_VIEW;
   const uint32_t TID = D3D11_SB_OPERAND_TYPE_INPUT_THREAD_ID, GID = D3D11_SB_OPERAND_TYPE_INPUT_THREAD_GROUP_ID,
                  LID = D3D11_SB_OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP,
                  FLAT = D3D11_SB_OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP_FLATTENED;
   Asm a(D3D11_SB_COMPUTE_SHADER, 5);
   a.op(D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_RAW, 0, {reg0(U, 0)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {scalar0(FLAT)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst0(GID, 0x1)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst0(LID, 0x1)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst0(TID, 0x1)});
   a.op(D3D10_SB_OPCODE_DCL_TEMPS, 0, {}, {1});
   a.op(D3D11_SB_OPCODE_DCL_THREAD_GROUP, 0, {}, {64, 1, 1});
   a.ins(D3D10_SB_OPCODE_IADD, {dst(R, 0, 0x1), scalar0(FLAT), src0(GID, "xxxx")});
   a.ins(D3D10_SB_OPCODE_IADD, {dst(R, 0, 0x1), src(R, {0}, "xxxx"), src0(LID, "xxxx")});
   a.ins(D3D10_SB_OPCODE_ISHL, {dst(R, 0, 0x2), src0(TID, "xxxx"), imm(2)});
   a.ins(D3D11_SB_OPCODE_STORE_RAW, {dst(U, 0, 0x1), src(R, {0}, "yyyy"), src(R, {0}, "xxxx")});
   a.op(D3D10_SB_OPCODE_RET, 0, {});

   TestShader t = {};
   t.name = "cs_5_0 split";
   t.stage = MESA_SHADER_COMPUTE;
   t.code = a.finish();
   return t;
}

/*
 * ps_5_0 with unordered access (OMSetRenderTargetsAndUnorderedAccessViews):
 * dcl_uav_typed_texture2d (float,float,float,float) u1
 * dcl_uav_raw u2
 * dcl_input_ps_siv linear noperspective v0.xy, position
 * dcl_output o0.xyzw
 * dcl_temps 1
 * ftou r0.xy, v0.xyxx
 * store_uav_typed u1.xyzw, r0.xyyy, v0.xyxx
 * atomic_iadd u2.x, l(0), l(1)
 * mov o0, v0.xyxx
 */
static TestShader
make_ps_uav()
{
   const D3D10_SB_OPERAND_TYPE V = D3D10_SB_OPERAND_TYPE_INPUT, R = D3D10_SB_OPERAND_TYPE_TEMP,
                               O = D3D10_SB_OPERAND_TYPE_OUTPUT;
   const D3D10_SB_OPERAND_TYPE U = (D3D10_SB_OPERAND_TYPE)D3D11_SB_OPERAND_TYPE_UNORDERED_ACCESS_VIEW;
   Asm a(D3D10_SB_PIXEL_SHADER, 5);
   a.op(D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_TYPED,
        ENCODE_D3D10_SB_RESOURCE_DIMENSION(D3D10_SB_RESOURCE_DIMENSION_TEXTURE2D), {reg0(U, 1)}, {float4_ret});
   a.op(D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_RAW, 0, {reg0(U, 2)});
   a.op(D3D10_SB_OPCODE_DCL_INPUT_PS_SIV,
        ENCODE_D3D10_SB_INPUT_INTERPOLATION_MODE(D3D10_SB_INTERPOLATION_LINEAR_NOPERSPECTIVE),
        {dst(V, 0, 0x3)}, {ENCODE_D3D10_SB_NAME(D3D10_SB_NAME_POSITION)});
   a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 0)});
   a.op(D3D10_SB_OPCODE_DCL_TEMPS, 0, {}, {1});
   a.ins(D3D10_SB_OPCODE_FTOU, {dst(R, 0, 0x3), src(V, {0}, "xyxx")});
   a.ins(D3D11_SB_OPCODE_STORE_UAV_TYPED, {dst(U, 1), src(R, {0}, "xyyy"), src(V, {0}, "xyxx")});
   a.ins(D3D11_SB_OPCODE_ATOMIC_IADD, {dst(U, 2, 0x1), imm(0), imm(1)});
   a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 0), src(V, {0}, "xyxx")});
   a.op(D3D10_SB_OPCODE_RET, 0, {});
   TestShader t = {};
   t.name = "ps_5_0 with UAVs";
   t.stage = MESA_SHADER_FRAGMENT;
   t.code = a.finish();
   t.inputs = {{D3D10_SB_NAME_POSITION, 0, 0x3}};
   t.outputs = {{0, 0, 0xf}};
   return t;
}

/* ------------------------------------------------------------------------ */
/* The screen of the PowerVR Gallium driver, as far as the translation reads */

static nir_shader_compiler_options pvr_options;
static struct pipe_screen *screen;

static void
init_screen(void)
{
   /* pco_nir_options() (src/imagination/pco/pco_nir.c) with the changes of
    * pvr_native_screen.c. */
   nir_shader_compiler_options &o = pvr_options;
   o.lower_pack_32_2x16_split = true;
   o.lower_unpack_32_2x16_split = true;
   o.lower_extract_byte = true;
   o.lower_extract_word = true;
   o.discard_is_demote = true;
   o.fuse_ffma32 = true;
   o.has_f2i32_rtne = true;
   o.instance_id_includes_base_index = true;
   o.lower_device_index_to_zero = true;
   o.lower_bitfield_extract = true;
   o.lower_bitfield_insert = true;
   o.lower_fdiv = true;
   o.lower_find_lsb = true;
   o.lower_fquantize2f16 = true;
   o.lower_flrp32 = true;
   o.lower_fmod = true;
   o.lower_fpow = true;
   o.lower_fsqrt = true;
   o.lower_ftrunc = true;
   o.lower_iadd_sat = true;
   o.lower_layer_fs_input_to_sysval = true;
   o.lower_mul_2x32_64 = true;
   o.compact_arrays = true;
   o.scalarize_ddx = true;
   o.lower_int64_options = (nir_lower_int64_options)~0U;
   o.lower_pack_64_2x32 = true;
   o.lower_pack_64_2x32_split = true;
   o.lower_unpack_64_2x32_split = true;
   o.lower_interpolate_at = true;
   o.lower_helper_invocation = true;
   o.max_unroll_iterations = 16;
   o.max_samples = 4;
   o.io_options = (nir_io_options)(nir_io_vectorizer_ignores_types | nir_io_use_frag_result_dual_src_blend);
   o.support_indirect_outputs = BITFIELD_BIT(MESA_SHADER_TESS_CTRL);
   o.lower_uniforms_to_ubo = true;
   o.lower_ffract = false;

   screen = (struct pipe_screen *)calloc(1, sizeof *screen);
   struct pipe_caps *caps = (struct pipe_caps *)&screen->caps;
   caps->texrect = true;
   caps->fs_face_is_integer_sysval = true;
   for (unsigned s = 0; s < MESA_SHADER_STAGES; s++) {
      struct pipe_shader_caps *sc = (struct pipe_shader_caps *)&screen->shader_caps[s];
      sc->supported_irs = 1 << PIPE_SHADER_IR_NIR;
      sc->integers = true;
      screen->nir_options[s] = &pvr_options;
   }
}

/* ------------------------------------------------------------------------ */
/* The two paths                                                             */

static bool
lower_vertex_id_zero_base(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_vertex_id(b));
   return true;
}

/* ShaderTGSI.c, then what CreateShaderState (Shader.cpp) does for a screen
 * that takes NIR. */
static nir_shader *
tgsi_path(const TestShader &t, struct Shader_tex_slots *tex_slots)
{
   unsigned output_mapping[PIPE_MAX_SHADER_OUTPUTS];
   memset(output_mapping, 0, sizeof output_mapping);
   memset(tex_slots, 0, sizeof *tex_slots);
   const struct tgsi_token *tokens = Shader_tgsi_translate(t.code.data(), output_mapping, tex_slots);
   if (!tokens) {
      printf("  TGSI: Shader_tgsi_translate failed\n");
      return NULL;
   }
   char why[160];
   if (!tgsi_to_nir_supported(tokens, why, sizeof why)) {
      printf("  TGSI: not translatable: %s\n", why);
      ureg_free_tokens(tokens);
      return NULL;
   }
   nir_shader *nir = (nir_shader *)tgsi_to_nir(tokens, screen, false);

   if (t.so.num_outputs) {
      /* ShaderFindOutputMapping */
      struct pipe_stream_output_info so = t.so;
      for (unsigned i = 0; i < so.num_outputs; i++) {
         for (unsigned j = 0; j < PIPE_MAX_SHADER_OUTPUTS; j++) {
            if (output_mapping[j] == t.so.output[i].register_index) {
               so.output[i].register_index = j;
               break;
            }
         }
      }
      if (!tgsi_to_nir_add_stream_output(nir, &so))
         printf("  TGSI: stream output not describable\n");
   }
   nir_shader_intrinsics_pass(nir, lower_vertex_id_zero_base, nir_metadata_control_flow, NULL);
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               tex->sampler_index = tex->texture_index;
            }
         }
      }
   }
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   ureg_free_tokens(tokens);
   return nir;
}

static nir_shader *
dxbc_path(const TestShader &t, const struct Shader_tex_slots *tex_slots)
{
   struct dxbc_nir_input in = {};
   in.code = t.code.data();
   in.have_signatures = true;
   in.inputs = t.inputs.data();
   in.num_inputs = (unsigned)t.inputs.size();
   in.outputs = t.outputs.data();
   in.num_outputs = (unsigned)t.outputs.size();
   in.tex_slot_count = tex_slots->count;
   in.tex_slot_view = tex_slots->view;
   in.tex_slot_sampler = tex_slots->sampler;
   in.stream_output = t.so.num_outputs ? &t.so : NULL;
   in.options = screen->nir_options[t.stage];
   char why[256];
   nir_shader *nir = dxbc_nir_translate(&in, why, sizeof why);
   if (!nir)
      printf("  DXBC: dxbc_nir_translate failed: %s\n", why);
   return nir;
}

/* ------------------------------------------------------------------------ */
/* What the driver sees of a shader's interface                              */

static const char *
slot_name(const nir_shader *nir, const nir_variable *var)
{
   const int loc = var->data.location;
   if (var->data.mode == nir_var_shader_in && nir->info.stage == MESA_SHADER_VERTEX)
      return gl_vert_attrib_name((gl_vert_attrib)loc);
   if (var->data.mode == nir_var_shader_out && nir->info.stage == MESA_SHADER_FRAGMENT)
      return gl_frag_result_name((gl_frag_result)loc);
   return gl_varying_slot_name_for_stage((gl_varying_slot)loc, nir->info.stage);
}

static const char *
interp_name(unsigned interp)
{
   switch (interp) {
   case INTERP_MODE_NONE: return "none";
   case INTERP_MODE_SMOOTH: return "smooth";
   case INTERP_MODE_FLAT: return "flat";
   case INTERP_MODE_NOPERSPECTIVE: return "noperspective";
   default: return "other";
   }
}

static std::string
fmt(const char *format, ...)
{
   char buf[512];
   va_list ap;
   va_start(ap, format);
   vsnprintf(buf, sizeof buf, format, ap);
   va_end(ap);
   return buf;
}

static std::vector<std::string>
summarize(nir_shader *nir)
{
   std::set<std::string> lines;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   /* Components written to each output variable. */
   std::vector<std::pair<nir_variable *, unsigned>> written;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_store_deref: {
               nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
               if (var && var->data.mode == nir_var_shader_out) {
                  bool found = false;
                  for (auto &w : written) {
                     if (w.first == var) {
                        w.second |= nir_intrinsic_write_mask(intr);
                        found = true;
                     }
                  }
                  if (!found)
                     written.push_back({var, nir_intrinsic_write_mask(intr)});
               }
               break;
            }
            case nir_intrinsic_load_deref:
            case nir_intrinsic_copy_deref:
               break;
            case nir_intrinsic_load_ubo:
               if (nir_src_is_const(intr->src[0]))
                  lines.insert(fmt("load_ubo %u", (unsigned)nir_src_as_uint(intr->src[0])));
               else
                  lines.insert("load_ubo (indirect index)");
               break;
            default:
               lines.insert(fmt("intrinsic %s", nir_intrinsic_infos[intr->intrinsic].name));
               break;
            }
         } else if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            lines.insert(fmt("tex op=%d dim=%d array=%d shadow=%d texture=%u sampler=%u",
                             (int)tex->op, (int)tex->sampler_dim, tex->is_array,
                             tex->is_shadow, tex->texture_index, tex->sampler_index));
         }
      }
   }

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out) {
      unsigned mask = 0;
      for (auto &w : written) {
         if (w.first == var)
            mask = w.second;
      }
      /* driver_location of inputs: the PowerVR driver reads it of vertex
       * shader inputs only (the vertex element of each); ureg numbers the
       * inputs of the other stages in declaration order, not checked. */
      const bool check_dl = var->data.mode == nir_var_shader_out || nir->info.stage == MESA_SHADER_VERTEX;
      lines.insert(fmt("%s %s frac=%u driver_location=%s index=%u type=%s interp=%s%s%s%s%s",
                       var->data.mode == nir_var_shader_in ? "in " : "out",
                       slot_name(nir, var), var->data.location_frac,
                       check_dl ? fmt("%d", var->data.driver_location).c_str() : "-",
                       var->data.index, glsl_get_type_name(var->type), interp_name(var->data.interpolation),
                       var->data.compact ? " compact" : "", var->data.centroid ? " centroid" : "",
                       var->data.always_active_io ? " xfb" : "",
                       var->data.mode == nir_var_shader_out ? fmt(" written=0x%x", mask).c_str() : ""));
   }

   unsigned sv;
   BITSET_FOREACH_SET(sv, nir->info.system_values_read, SYSTEM_VALUE_MAX)
      lines.insert(fmt("system value %s", gl_system_value_name((gl_system_value)sv)));

   lines.insert(fmt("info inputs_read=0x%llx outputs_written=0x%llx num_ubos=%u "
                    "first_ubo_is_default_ubo=%d num_images=%u num_ssbos=%u",
                    (unsigned long long)nir->info.inputs_read,
                    (unsigned long long)nir->info.outputs_written, nir->info.num_ubos,
                    nir->info.first_ubo_is_default_ubo, nir->info.num_images, nir->info.num_ssbos));
   /* Known difference: tgsi_to_nir counts the declared samplers, which a
    * shader that only loads (ld) has none of; the DXBC path counts texture
    * units used (highest + 1). Reported, not failed. */
   lines.insert(fmt("~ num_textures=%u", nir->info.num_textures));
   lines.insert(fmt("info separate_shader=%d", nir->info.separate_shader));
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      lines.insert(fmt("fs origin_upper_left=%d pixel_center_integer=%d untyped_color_outputs=%d "
                       "uses_discard=%d early_fragment_tests=%d",
                       nir->info.fs.origin_upper_left, nir->info.fs.pixel_center_integer,
                       nir->info.fs.untyped_color_outputs, nir->info.fs.uses_discard,
                       nir->info.fs.early_fragment_tests));
   }
   if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      lines.insert(fmt("gs vertices_in=%u vertices_out=%u input=%s output=%s invocations=%u streams=0x%x",
                       nir->info.gs.vertices_in, nir->info.gs.vertices_out,
                       u_prim_name((enum mesa_prim)nir->info.gs.input_primitive),
                       u_prim_name((enum mesa_prim)nir->info.gs.output_primitive),
                       nir->info.gs.invocations, nir->info.gs.active_stream_mask));
   }
   if (nir->xfb_info) {
      const nir_xfb_info *x = nir->xfb_info;
      lines.insert(fmt("xfb buffers=0x%x streams=0x%x stride0=%u", x->buffers_written,
                       x->streams_written, x->buffers[0].stride));
      for (unsigned i = 0; i < x->output_count; i++) {
         const nir_xfb_output_info *o = &x->outputs[i];
         lines.insert(fmt("xfb output buffer=%u offset=%u %s component_offset=%u mask=0x%x",
                          o->buffer, o->offset,
                          gl_varying_slot_name_for_stage((gl_varying_slot)o->location, nir->info.stage),
                          o->component_offset, o->component_mask));
      }
   }
   return std::vector<std::string>(lines.begin(), lines.end());
}

static bool
run(const TestShader &t, bool print)
{
   printf("=== %s (%u dwords)\n", t.name, (unsigned)t.code.size());
   struct Shader_tex_slots tex_slots;
   nir_shader *a = tgsi_path(t, &tex_slots);
   nir_shader *b = dxbc_path(t, &tex_slots);
   if (!a || !b) {
      ralloc_free(a);
      ralloc_free(b);
      printf("FAIL %s: a path failed\n", t.name);
      return false;
   }
   if (print) {
      printf("--- TGSI path NIR\n");
      nir_print_shader(a, stdout);
      printf("--- DXBC -> SPIR-V path NIR\n");
      nir_print_shader(b, stdout);
   }
   std::vector<std::string> sa = summarize(a), sb = summarize(b);
   bool same = true;
   /* Lines starting with '~': known differences, reported only. */
   for (const std::string &l : sa) {
      bool in_b = std::find(sb.begin(), sb.end(), l) != sb.end();
      printf("  %s %s\n", in_b ? "  " : "T ", l.c_str());
      same &= in_b || l[0] == '~';
   }
   for (const std::string &l : sb) {
      if (std::find(sa.begin(), sa.end(), l) == sa.end()) {
         printf("  D  %s\n", l.c_str());
         same &= l[0] == '~';
      }
   }
   printf("%s %s\n", same ? "PASS" : "FAIL", t.name);
   ralloc_free(a);
   ralloc_free(b);
   return same;
}

/* ------------------------------------------------------------------------ */
/* Shader model 5 stages: the DXBC -> SPIR-V path only (no TGSI path)        */

/* The PowerVR Gallium driver's limits per stage (pvr_native_screen.c):
 * 8 images in VS / FS / CS, none in the tessellation stages; 16 shader
 * buffers, 11 in the TCS and 13 in the TES (the rest are the emulation's);
 * 128 threads per group. */
static nir_shader *
dxbc_sm5(const TestShader &t, struct dxbc_nir_bindings *bindings, unsigned max_threads = 128,
         char *why_out = NULL, size_t why_size = 0)
{
   struct dxbc_nir_input in = {};
   in.code = t.code.data();
   in.have_signatures = t.stage != MESA_SHADER_COMPUTE;
   in.inputs = t.inputs.data();
   in.num_inputs = (unsigned)t.inputs.size();
   in.outputs = t.outputs.data();
   in.num_outputs = (unsigned)t.outputs.size();
   in.patch_constants = t.patch.data();
   in.num_patch_constants = (unsigned)t.patch.size();
   in.options = screen->nir_options[t.stage];
   const bool images = t.stage == MESA_SHADER_VERTEX || t.stage == MESA_SHADER_FRAGMENT ||
                       t.stage == MESA_SHADER_COMPUTE;
   in.max_images = images ? 8 : 0;
   in.max_ssbos = t.stage == MESA_SHADER_TESS_CTRL ? 11 : t.stage == MESA_SHADER_TESS_EVAL ? 13 :
                  t.stage == MESA_SHADER_GEOMETRY ? 0 : 16;
   in.max_threads_per_group = max_threads;
   in.bindings = bindings;
   char why[256];
   nir_shader *nir = dxbc_nir_translate(&in, why, sizeof why);
   if (why_out)
      snprintf(why_out, why_size, "%s", why);
   if (!nir && !why_out)
      printf("  DXBC: dxbc_nir_translate failed: %s\n", why);
   return nir;
}

/* Components of each I/O slot of a shader: (patch, location) -> mask. */
static std::map<std::pair<bool, int>, unsigned>
io_slots(const nir_shader *nir, nir_variable_mode mode)
{
   std::map<std::pair<bool, int>, unsigned> slots;
   nir_foreach_variable_with_modes(var, nir, mode) {
      const mesa_shader_stage stage = nir->info.stage;
      const int loc = var->data.location;
      const bool tess_level = loc == VARYING_SLOT_TESS_LEVEL_OUTER || loc == VARYING_SLOT_TESS_LEVEL_INNER;
      const bool patch = var->data.patch || tess_level;
      const struct glsl_type *type = var->type;
      const bool per_vertex = !patch &&
         ((stage == MESA_SHADER_TESS_CTRL) ||
          (stage == MESA_SHADER_TESS_EVAL && mode == nir_var_shader_in) ||
          (stage == MESA_SHADER_GEOMETRY && mode == nir_var_shader_in));
      if (per_vertex && glsl_type_is_array(type))
         type = glsl_get_array_element(type);
      if (var->data.compact) {
         slots[std::make_pair(patch, loc)] |= 0xf;
         continue;
      }
      unsigned count = 1;
      if (glsl_type_is_array(type)) {
         count = glsl_get_length(type);
         type = glsl_get_array_element(type);
      }
      const unsigned mask = BITFIELD_MASK(glsl_get_vector_elements(type)) << var->data.location_frac;
      for (unsigned i = 0; i < count; i++)
         slots[std::make_pair(patch, loc + int(i))] |= mask;
   }
   return slots;
}

/* Every input slot of the consumer that the producer does not write. */
static bool
link(const nir_shader *producer, const nir_shader *consumer)
{
   auto outs = io_slots(producer, nir_var_shader_out);
   auto ins = io_slots(consumer, nir_var_shader_in);
   bool ok = true;
   for (auto &in : ins) {
      const int loc = in.first.second;
      /* The pixel shader's own inputs (FragCoord) come from the rasterizer. */
      if (consumer->info.stage == MESA_SHADER_FRAGMENT && loc == VARYING_SLOT_POS)
         continue;
      auto it = outs.find(in.first);
      const unsigned have = it == outs.end() ? 0 : it->second;
      if ((have & in.second) != in.second) {
         printf("  link %s -> %s: %s%s reads 0x%x, written 0x%x\n",
                _mesa_shader_stage_to_abbrev(producer->info.stage),
                _mesa_shader_stage_to_abbrev(consumer->info.stage), in.first.first ? "patch " : "",
                gl_varying_slot_name_for_stage((gl_varying_slot)loc, consumer->info.stage), in.second, have);
         ok = false;
      }
   }
   return ok;
}

static std::set<std::string>
intrinsics(nir_shader *nir)
{
   std::set<std::string> names;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic)
               names.insert(nir_intrinsic_infos[nir_instr_as_intrinsic(instr)->intrinsic].name);
            else if (instr->type == nir_instr_type_tex)
               names.insert(fmt("tex unit %u", nir_instr_as_tex(instr)->texture_index));
         }
      }
   }
   return names;
}

struct Checker {
   const char *name;
   bool ok = true;
   void expect(bool cond, const char *what)
   {
      if (!cond) {
         printf("  %s: expected %s\n", name, what);
         ok = false;
      }
   }
};

static void
print_io(nir_shader *nir, bool print)
{
   if (print)
      nir_print_shader(nir, stdout);
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out) {
      printf("    %s %s%s %s%s\n", var->data.mode == nir_var_shader_in ? "in " : "out",
             var->data.patch ? "patch " : "",
             gl_varying_slot_name_for_stage((gl_varying_slot)var->data.location, nir->info.stage),
             glsl_get_type_name(var->type), var->data.compact ? " compact" : "");
   }
}

static bool
run_tess(bool quad, bool print)
{
   TessPipeline p = make_tess(quad);
   printf("=== %s pipeline: %s, %s, %s, %s\n", quad ? "quad" : "triangle", p.vs.name, p.hs.name,
          p.ds.name, p.ps.name);
   struct Shader_tex_slots tex_slots = {};
   struct dxbc_nir_bindings hb, db;
   nir_shader *vs = dxbc_path(p.vs, &tex_slots);
   nir_shader *hs = dxbc_sm5(p.hs, &hb);
   nir_shader *ds = dxbc_sm5(p.ds, &db);
   nir_shader *ps = dxbc_path(p.ps, &tex_slots);
   Checker c{quad ? "quad tessellation" : "triangle tessellation"};
   c.expect(vs && hs && ds && ps, "all four stages to translate");
   if (c.ok) {
      printf("  hs:\n");
      print_io(hs, print);
      printf("  ds:\n");
      print_io(ds, print);
      const enum tess_primitive_mode domain = quad ? TESS_PRIMITIVE_QUADS : TESS_PRIMITIVE_TRIANGLES;
      printf("  hs tess: vertices_out=%u domain=%d spacing=%d ccw=%d point_mode=%d\n",
             hs->info.tess.tcs_vertices_out, hs->info.tess._primitive_mode, hs->info.tess.spacing,
             hs->info.tess.ccw, hs->info.tess.point_mode);
      printf("  ds tess before merge: domain=%d spacing=%d ccw=%d\n", ds->info.tess._primitive_mode,
             ds->info.tess.spacing, ds->info.tess.ccw);
      c.expect(hs->info.stage == MESA_SHADER_TESS_CTRL && ds->info.stage == MESA_SHADER_TESS_EVAL, "TCS and TES");
      c.expect(hs->info.tess.tcs_vertices_out == (quad ? 4u : 3u), "the output control point count on the HS");
      dxbc_nir_merge_tess_info(ds, hs);
      nir_validate_shader(ds, "merged tess info");
      printf("  ds tess after merge: domain=%d spacing=%d ccw=%d point_mode=%d vertices_out=%u\n",
             ds->info.tess._primitive_mode, ds->info.tess.spacing, ds->info.tess.ccw,
             ds->info.tess.point_mode, ds->info.tess.tcs_vertices_out);
      c.expect(ds->info.tess._primitive_mode == domain, "the domain on the DS");
      c.expect(ds->info.tess.spacing == (quad ? TESS_SPACING_FRACTIONAL_ODD : TESS_SPACING_EQUAL),
               "the partitioning on the DS");
      /* D3D triangle_cw = SPIR-V VertexOrderCw with an upper-left origin =
       * counter-clockwise with Gallium's lower-left origin. */
      c.expect(ds->info.tess.ccw == !quad, "the winding flipped into Gallium's domain origin");
      c.expect(!ds->info.tess.point_mode, "no point mode");
      c.expect(link(vs, hs), "VS -> HS to link");
      c.expect(link(hs, ds), "HS -> DS to link");
      c.expect(link(ds, ps), "DS -> PS to link");
      auto hs_out = io_slots(hs, nir_var_shader_out);
      c.expect(hs_out.count(std::make_pair(true, (int)VARYING_SLOT_TESS_LEVEL_OUTER)) &&
               hs_out.count(std::make_pair(true, (int)VARYING_SLOT_TESS_LEVEL_INNER)),
               "the HS to write the tessellation factors");
      c.expect(hs_out.count(std::make_pair(true, (int)VARYING_SLOT_PATCH0 + (quad ? 6 : 4))),
               "the patch constant at PATCH0 + its register");
      auto hi = intrinsics(hs), di = intrinsics(ds);
      c.expect(hi.count("load_invocation_id"), "the HS to read the control point id");
      c.expect(hi.count("load_ubo"), "the HS to read cb0");
      c.expect(di.count("load_tess_coord"), "the DS to read the domain location");
      c.expect(hb.num_ssbos == 0 && !hb.images && db.num_ssbos == 0 && !db.images, "no storage bindings");
      for (const std::string &i : hi)
         printf("    hs uses %s\n", i.c_str());
   }
   printf("%s %s\n", c.ok ? "PASS" : "FAIL", c.name);
   ralloc_free(vs);
   ralloc_free(hs);
   ralloc_free(ds);
   ralloc_free(ps);
   return c.ok;
}

/*
 * hs_5_0, quad domain, dcl_tessellator_partitioning pow2, the six factors
 * immediates:  edges 3.0 5.0 0.0 64.5   inside 17.25 0.5
 * D3D11 rounds pow2 factors up to the next power of two in [1, 64]; a
 * factor <= 0 culls the patch and is left alone:
 *              edges 4    8   0   64     inside 32    1
 * The rounding (DxbcNir.cpp round_pow2_tess_level) folds to constants.
 */
static bool
run_hs_pow2(bool print)
{
   const D3D10_SB_OPERAND_TYPE V = D3D10_SB_OPERAND_TYPE_INPUT, O = D3D10_SB_OPERAND_TYPE_OUTPUT,
                               R = D3D10_SB_OPERAND_TYPE_TEMP;
   const uint32_t n = 4;
   static const float factors[6] = {3.0f, 5.0f, 0.0f, 64.5f, 17.25f, 0.5f};
   static const float rounded[6] = {4.0f, 8.0f, 0.0f, 64.0f, 32.0f, 1.0f};
   std::vector<dxbc_nir_signature_entry> patch;
   for (uint32_t i = 0; i < 4; i++)
      patch.push_back({D3D11_SB_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR + i, i, 0x1});
   patch.push_back({D3D11_SB_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR, 4, 0x1});
   patch.push_back({D3D11_SB_NAME_FINAL_QUAD_V_INSIDE_TESSFACTOR, 5, 0x1});

   TestShader t = {};
   {
      Asm a(D3D11_SB_HULL_SHADER, 5);
      a.op(D3D11_SB_OPCODE_HS_DECLS, 0, {});
      a.op(D3D11_SB_OPCODE_DCL_INPUT_CONTROL_POINT_COUNT, ENCODE_D3D11_SB_INPUT_CONTROL_POINT_COUNT(n), {});
      a.op(D3D11_SB_OPCODE_DCL_OUTPUT_CONTROL_POINT_COUNT, ENCODE_D3D11_SB_OUTPUT_CONTROL_POINT_COUNT(n), {});
      a.op(D3D11_SB_OPCODE_DCL_TESS_DOMAIN, ENCODE_D3D11_SB_TESS_DOMAIN(D3D11_SB_TESSELLATOR_DOMAIN_QUAD), {});
      a.op(D3D11_SB_OPCODE_DCL_TESS_PARTITIONING,
           ENCODE_D3D11_SB_TESS_PARTITIONING(D3D11_SB_TESSELLATOR_PARTITIONING_POW2), {});
      a.op(D3D11_SB_OPCODE_DCL_TESS_OUTPUT_PRIMITIVE,
           ENCODE_D3D11_SB_TESS_OUTPUT_PRIMITIVE(D3D11_SB_TESSELLATOR_OUTPUT_TRIANGLE_CW), {});

      a.op(D3D11_SB_OPCODE_HS_CONTROL_POINT_PHASE, 0, {});
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {scalar0(D3D11_SB_OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID)});
      a.op(D3D10_SB_OPCODE_DCL_INPUT, 0, {dst_cp(V, n, 0)});
      a.op(D3D10_SB_OPCODE_DCL_OUTPUT, 0, {dst(O, 0)});
      a.op(D3D10_SB_OPCODE_DCL_TEMPS, 0, {}, {1});
      a.ins(D3D10_SB_OPCODE_MOV, {dst(R, 0, 0x1), scalar0(D3D11_SB_OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID)});
      a.ins(D3D10_SB_OPCODE_MOV, {dst(O, 0), src_cp_rel(V, 0, 0)});
      a.op(D3D10_SB_OPCODE_RET, 0, {});

      a.op(D3D11_SB_OPCODE_HS_FORK_PHASE, 0, {});
      for (const dxbc_nir_signature_entry &e : patch)
         a.op(D3D10_SB_OPCODE_DCL_OUTPUT_SIV, 0, {dst(O, e.reg, 0x1)}, {ENCODE_D3D10_SB_NAME(e.system_value)});
      for (const dxbc_nir_signature_entry &e : patch) {
         uint32_t bits;
         memcpy(&bits, &factors[e.reg], sizeof bits);
         a.ins(D3D10_SB_OPCODE_MOV, {dst(O, e.reg, 0x1), imm(bits)});
      }
      a.op(D3D10_SB_OPCODE_RET, 0, {});
      t.name = "hs_5_0 quad pow2";
      t.stage = MESA_SHADER_TESS_CTRL;
      t.code = a.finish();
      t.inputs = {{D3D10_SB_NAME_POSITION, 0, 0xf}};
      t.outputs = {{0, 0, 0xf}};
      t.patch = patch;
   }

   printf("=== %s\n", t.name);
   struct dxbc_nir_bindings hb;
   nir_shader *hs = dxbc_sm5(t, &hb);
   Checker c{"pow2 partitioning"};
   c.expect(hs != NULL, "the hull shader to translate");
   if (hs) {
      if (print)
         nir_print_shader(hs, stdout);
      c.expect(hs->info.tess.spacing == TESS_SPACING_EQUAL, "integer spacing below (pow2 rounded in the HS)");
      /* Stored factors: outer[0..3] at slots 0..3, inner[0..1] at 4..5. */
      float stored[6];
      bool seen[6] = {};
      nir_foreach_function_impl(impl, hs) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_deref)
                  continue;
               nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
               nir_variable *var = nir_deref_instr_get_variable(deref);
               if (!var || (var->data.location != VARYING_SLOT_TESS_LEVEL_OUTER &&
                            var->data.location != VARYING_SLOT_TESS_LEVEL_INNER))
                  continue;
               const unsigned base = var->data.location == VARYING_SLOT_TESS_LEVEL_OUTER ? 0 : 4;
               if (deref->deref_type != nir_deref_type_array || !nir_src_is_const(deref->arr.index) ||
                   !nir_src_is_const(intr->src[1])) {
                  printf("  a factor store that is not a constant element store\n");
                  c.ok = false;
                  continue;
               }
               const unsigned k = base + (unsigned)nir_src_as_uint(deref->arr.index);
               if (k < 6) {
                  stored[k] = nir_src_comp_as_float(intr->src[1], 0);
                  seen[k] = true;
               }
            }
         }
      }
      for (unsigned k = 0; k < 6; k++) {
         printf("  factor %u: %g -> %g\n", k, factors[k], seen[k] ? stored[k] : -1.0f);
         c.expect(seen[k] && stored[k] == rounded[k], fmt("factor %u rounded to %g", k, rounded[k]).c_str());
      }
   }
   printf("%s %s\n", c.ok ? "PASS" : "FAIL", c.name);
   ralloc_free(hs);
   return c.ok;
}

static bool
run_cs(bool print)
{
   TestShader t = make_cs();
   printf("=== %s (%u dwords)\n", t.name, (unsigned)t.code.size());
   struct dxbc_nir_bindings b;
   nir_shader *cs = dxbc_sm5(t, &b);
   Checker c{t.name};
   c.expect(cs != NULL, "the compute shader to translate");
   if (cs) {
      if (print)
         nir_print_shader(cs, stdout);
      auto names = intrinsics(cs);
      for (const std::string &i : names)
         printf("    uses %s\n", i.c_str());
      printf("    workgroup %ux%ux%u, images 0x%x, uavs 0x%x, textures %u", cs->info.workgroup_size[0],
             cs->info.workgroup_size[1], cs->info.workgroup_size[2], b.images, b.uavs, b.tex_count);
      for (unsigned k = 0; k < b.tex_count; k++)
         printf(" [t%u s%d]", b.tex_view[k], b.tex_sampler[k]);
      printf(", buffers");
      for (unsigned k = 0; k < b.num_ssbos; k++)
         printf(" %c%u", b.ssbo_srv[k] ? 't' : 'u', b.ssbo_reg[k]);
      printf("\n");
      c.expect(cs->info.stage == MESA_SHADER_COMPUTE, "a compute shader");
      c.expect(cs->info.workgroup_size[0] == 8 && cs->info.workgroup_size[1] == 8 &&
               cs->info.workgroup_size[2] == 1, "an 8x8x1 thread group");
      c.expect(b.images == 0x3 && cs->info.num_images == 2, "u0 and u1 as shader images 0 and 1");
      c.expect(b.uavs == 0xf, "u0..u3 accessed");
      std::set<std::string> bufs;
      for (unsigned k = 0; k < b.num_ssbos; k++)
         bufs.insert(fmt("%c%u", b.ssbo_srv[k] ? 't' : 'u', b.ssbo_reg[k]));
      c.expect(b.num_ssbos == 4 && cs->info.num_ssbos == 4 &&
               bufs == std::set<std::string>({"u2", "u3", "t0", "t1"}),
               "u2, u3, t0, t1 as the four shader buffers");
      c.expect(b.tex_count == 1 && b.tex_view[0] == 2 && b.tex_sampler[0] == 3 && names.count("tex unit 0"),
               "t2 sampled with s3 on texture unit 0");
      c.expect(names.count("image_deref_atomic") && names.count("image_deref_store"),
               "the typed UAV atomic and store as image intrinsics");
      c.expect(names.count("ssbo_atomic") && names.count("load_ssbo") && names.count("store_ssbo"),
               "raw / structured access as shader buffer intrinsics");
      c.expect(names.count("barrier"), "the group barrier");
      c.expect(names.count("load_deref") && names.count("store_deref"), "the shared memory (g0) access");
      nir_foreach_variable_with_modes(var, cs, nir_var_image)
         printf("    image %s binding %u format %s\n", glsl_get_type_name(var->type), var->data.binding,
                util_format_name(var->data.image.format));
      bool shared = false;
      nir_foreach_variable_with_modes(var, cs, nir_var_mem_shared)
         shared = true;
      c.expect(shared, "a shared memory variable");
   }
   ralloc_free(cs);

   /* Refused cleanly: more threads than the driver runs; no images in the
    * stage. */
   char why[256];
   nir_shader *none = dxbc_sm5(t, &b, 32, why, sizeof why);
   printf("    32 threads per group at most: %s\n", none ? "translated" : why);
   c.expect(!none && strstr(why, "thread group"), "a group of 64 threads refused when 32 is the limit");
   ralloc_free(none);
   printf("%s %s\n", c.ok ? "PASS" : "FAIL", c.name);
   return c.ok;
}

/* A group of 64 threads with a limit of 32: cut in two along x, the IDs
 * rebuilt from the group id (umod / udiv by 2). */
static bool
run_cs_split(bool print)
{
   TestShader t = make_cs_split();
   printf("=== %s (%u dwords)\n", t.name, (unsigned)t.code.size());
   Checker c{t.name};
   struct dxbc_nir_bindings b;
   nir_shader *whole = dxbc_sm5(t, &b, 128);
   c.expect(whole && whole->info.workgroup_size[0] == 64 && b.cs_split_factor == 0,
            "64x1x1 kept whole when 128 threads are allowed");
   ralloc_free(whole);
   nir_shader *cs = dxbc_sm5(t, &b, 32);
   c.expect(cs != NULL, "the compute shader to translate with a limit of 32");
   if (cs) {
      if (print)
         nir_print_shader(cs, stdout);
      auto names = intrinsics(cs);
      printf("    workgroup %ux%ux%u, split dim %u factor %u\n", cs->info.workgroup_size[0],
             cs->info.workgroup_size[1], cs->info.workgroup_size[2], b.cs_split_dim, b.cs_split_factor);
      c.expect(cs->info.workgroup_size[0] == 32 && cs->info.workgroup_size[1] == 1 &&
               cs->info.workgroup_size[2] == 1, "a 32x1x1 thread group");
      c.expect(b.cs_split_dim == 0 && b.cs_split_factor == 2, "cut along x by 2");
      c.expect(names.count("load_workgroup_id"), "the thread ids rebuilt from the group id");
      bool umod = false, udiv = false;
      nir_foreach_function_impl(impl, cs) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               umod |= alu->op == nir_op_umod || alu->op == nir_op_iand;
               udiv |= alu->op == nir_op_udiv || alu->op == nir_op_ushr;
            }
         }
      }
      c.expect(umod && udiv, "group id % 2 and / 2 in the shader");
   }
   ralloc_free(cs);
   printf("%s %s\n", c.ok ? "PASS" : "FAIL", c.name);
   return c.ok;
}

static bool
run_ps_uav(bool print)
{
   TestShader t = make_ps_uav();
   printf("=== %s (%u dwords)\n", t.name, (unsigned)t.code.size());
   struct dxbc_nir_bindings b;
   nir_shader *ps = dxbc_sm5(t, &b);
   Checker c{t.name};
   c.expect(ps != NULL, "the pixel shader to translate");
   if (ps) {
      if (print)
         nir_print_shader(ps, stdout);
      auto names = intrinsics(ps);
      c.expect(b.images == 0x2 && b.num_ssbos == 1 && b.ssbo_reg[0] == 2 && !b.ssbo_srv[0],
               "u1 as shader image 1, u2 as shader buffer 0");
      c.expect(names.count("image_deref_store") && names.count("ssbo_atomic"), "the UAV store and atomic");
      bool out0 = false;
      nir_foreach_shader_out_variable(var, ps)
         out0 |= var->data.location == FRAG_RESULT_DATA0;
      c.expect(out0, "o0 at FRAG_RESULT_DATA0");
   }
   ralloc_free(ps);
   /* A stage without images and shader buffers (max 0): refused, not
    * crashed. */
   struct dxbc_nir_input in = {};
   in.code = t.code.data();
   in.have_signatures = true;
   in.inputs = t.inputs.data();
   in.num_inputs = (unsigned)t.inputs.size();
   in.outputs = t.outputs.data();
   in.num_outputs = (unsigned)t.outputs.size();
   in.options = screen->nir_options[MESA_SHADER_FRAGMENT];
   char why[256];
   nir_shader *none = dxbc_nir_translate(&in, why, sizeof why);
   printf("    without images or buffers in the stage: %s\n", none ? "translated" : why);
   c.expect(!none, "UAVs refused where the stage has none");
   ralloc_free(none);
   printf("%s %s\n", c.ok ? "PASS" : "FAIL", c.name);
   return c.ok;
}

} /* namespace */

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   init_screen();
   const bool print = getenv("DXBC_NIR_TEST_PRINT") && atoi(getenv("DXBC_NIR_TEST_PRINT"));

   printf("Lines: both paths; 'T ' TGSI path only; 'D ' DXBC -> SPIR-V path only;\n"
          "'~' lines are known differences that do not fail.\n");
   unsigned failed = 0;
   const TestShader shaders[] = {make_vs(), make_ps(), make_gs(false), make_gs(true),
                                 make_vs_packed(), make_ps_packed(), make_vs_minp()};
   for (const TestShader &t : shaders)
      failed += !run(t, print);
   unsigned total = (unsigned)(sizeof shaders / sizeof shaders[0]);

   /* Shader model 5 code of the 10_x stages: both paths still agree. */
   {
      TessPipeline p = make_tess(false);
      failed += !run(p.vs, print);
      failed += !run(p.ps, print);
      total += 2;
   }

   /* Shader model 5: hull, domain and compute shaders and UAVs. */
   failed += !run_tess(false, print);
   failed += !run_tess(true, print);
   failed += !run_hs_pow2(print);
   failed += !run_cs(print);
   failed += !run_cs_split(print);
   failed += !run_ps_uav(print);
   total += 6;

   free(screen);
   glsl_type_singleton_decref();
   printf("%u of %u failed\n", failed, total);
   return failed ? 1 : 0;
}
