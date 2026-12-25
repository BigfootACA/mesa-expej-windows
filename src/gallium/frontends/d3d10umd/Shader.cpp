/**************************************************************************
 *
 * Copyright 2012-2021 VMware, Inc.
 * All Rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sub license, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL
 * THE COPYRIGHT HOLDERS, AUTHORS AND/OR ITS SUPPLIERS BE LIABLE FOR ANY CLAIM,
 * DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
 * USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 *
 **************************************************************************/

/*
 * Shader.cpp --
 *    Functions that manipulate shader resources.
 */


#include "Shader.h"
#include "D3D11Device.h"
#include "ShaderParse.h"
#include "Rasterizer.h"
#include "Resource.h"
#include "State.h"
#include "Query.h"

#include "Debug.h"
#include "DxbcNir.h"
#include "Format.h"

#include "tgsi/tgsi_ureg.h"
#include "tgsi/tgsi_parse.h"
#include "nir/tgsi_to_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_gen_mipmap.h"
#include "util/u_dual_blend.h"
#include "util/u_sampler.h"
#include "util/format/u_format.h"
#include <stdlib.h>
#include <vector>


static void DestroyShaderSm5(Device *pDevice, Shader *pShader);
static bool SunxiNeedsSm5(const Device *pDevice, const UINT *pCode);


/*
 * ----------------------------------------------------------------------
 *
 * CreateShaderState --
 *
 *    Create the driver's shader from the TGSI in state. A driver that
 *    takes NIR only gets the NIR that tgsi_to_nir makes of it, and owns
 *    that; state keeps its TGSI.
 *
 * ----------------------------------------------------------------------
 */

/*
 * SV_VertexID counts from zero whatever the first vertex or the base vertex
 * of the draw is. The PowerVR driver has one vertex number, which is zero
 * based on the screen of this front end (pvr_native_set_direct3d).
 */
static bool
LowerVertexIdZeroBase(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_vertex_id(b));
   return true;
}


/*
 * The shader state from the NIR of the DXBC -> SPIR-V path (see
 * ShaderTranslateDxbc): a copy for the driver, which owns it.
 */
static void *
CreateShaderStateDxbc(Device *pDevice,
                      mesa_shader_stage processor,
                      const struct pipe_shader_state *state,
                      bool dual_source,
                      const nir_shader *dxbc_nir,
                      unsigned alpha_targets)
{
   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_shader_state create = *state;
   nir_shader *nir = nir_shader_clone(NULL, dxbc_nir);

   if (!nir)
      return NULL;
   /* As in the TGSI path: o1 is the second input of the blend of render
    * target 0 with a dual-source blend state. */
   if (dual_source && processor == MESA_SHADER_FRAGMENT) {
      nir_foreach_shader_out_variable(var, nir) {
         if (var->data.location == FRAG_RESULT_DATA1) {
            var->data.location = FRAG_RESULT_DATA0;
            var->data.index = 1;
         }
      }
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   }
   if (alpha_targets && !dxbc_nir_alpha_to_red(nir, alpha_targets)) {
      ralloc_free(nir);
      return NULL;
   }
   create.type = PIPE_SHADER_IR_NIR;
   create.ir.nir = nir;
   create.tokens = NULL;

   switch (processor) {
   case MESA_SHADER_FRAGMENT:
      return pipe->create_fs_state(pipe, &create);
   case MESA_SHADER_VERTEX:
      return pipe->create_vs_state(pipe, &create);
   case MESA_SHADER_GEOMETRY:
      return pipe->create_gs_state(pipe, &create);
   case MESA_SHADER_TESS_CTRL:
      return pipe->create_tcs_state ? pipe->create_tcs_state(pipe, &create) : (ralloc_free(nir), nullptr);
   case MESA_SHADER_TESS_EVAL:
      return pipe->create_tes_state ? pipe->create_tes_state(pipe, &create) : (ralloc_free(nir), nullptr);
   case MESA_SHADER_COMPUTE: {
      if (!pipe->create_compute_state) {
         ralloc_free(nir);
         return NULL;
      }
      struct pipe_compute_state cs;
      memset(&cs, 0, sizeof cs);
      cs.ir_type = PIPE_SHADER_IR_NIR;
      cs.prog = nir;
      return pipe->create_compute_state(pipe, &cs);
   }
   default:
      assert(0);
      ralloc_free(nir);
      return NULL;
   }
}


void *
CreateShaderState(Device *pDevice,
                  mesa_shader_stage processor,
                  const struct pipe_shader_state *state,
                  bool dual_source,
                  const struct nir_shader *dxbc_nir,
                  unsigned alpha_targets)
{
   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_shader_state create = *state;

   /* The DXBC -> SPIR-V path; at feature level 11_0 also a shader that has
    * no TGSI (shader model 5 code, see SunxiNeedsSm5). */
   if (dxbc_nir &&
       (!state->tokens ||
        !(pipe->screen->shader_caps[processor].supported_irs &
          (1 << PIPE_SHADER_IR_TGSI))))
      return CreateShaderStateDxbc(pDevice, processor, state, dual_source, dxbc_nir, alpha_targets);

   if (!(pipe->screen->shader_caps[processor].supported_irs &
         (1 << PIPE_SHADER_IR_TGSI))) {
      /* No code: a stream output only geometry shader (see GsSetShader),
       * nothing to translate. */
      if (!state->tokens)
         return NULL;
      /* tgsi_to_nir() aborts the process on what it cannot translate;
       * fail the creation instead, the caller reports it. */
      char why[160];
      if (tgsi_get_processor_type(state->tokens) != (unsigned)processor) {
         sunxi_trace_printf("SUNXI_UMD: %s shader made from %s code\n",
                            _mesa_shader_stage_to_abbrev(processor),
                            _mesa_shader_stage_to_abbrev((mesa_shader_stage)
                               tgsi_get_processor_type(state->tokens)));
         return NULL;
      }
      if (!tgsi_to_nir_supported(state->tokens, why, sizeof why)) {
         sunxi_trace_printf("SUNXI_UMD: %s shader not translatable to NIR: %s\n",
                            _mesa_shader_stage_to_abbrev(processor), why);
         return NULL;
      }
      nir_shader *nir = (nir_shader *)tgsi_to_nir(state->tokens, pipe->screen, false);
      if (!nir)
         return NULL;
      /* Stream output: as the GLSL linker describes it, nir->xfb_info. */
      if (!tgsi_to_nir_add_stream_output(nir, &state->stream_output)) {
         sunxi_trace_printf("SUNXI_UMD: %s shader: stream output not describable\n",
                            _mesa_shader_stage_to_abbrev(processor));
         ralloc_free(nir);
         return NULL;
      }
      nir_shader_intrinsics_pass(nir, LowerVertexIdZeroBase,
                                 nir_metadata_control_flow, NULL);
      /* The translation from TGSI samples every texture with the sampler of
       * the texture's own slot, but leaves sampler 0 on the instructions that
       * take no sampler (Load and the size queries). The PowerVR compiler
       * wants the two indices equal on every instruction. */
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
      /* The translation from TGSI makes the second colour output a second
       * render target. With a dual-source blend state it is the second
       * input of the blend of render target 0 instead. */
      if (dual_source && processor == MESA_SHADER_FRAGMENT) {
         nir_foreach_shader_out_variable(var, nir) {
            if (var->data.location == FRAG_RESULT_DATA1) {
               var->data.location = FRAG_RESULT_DATA0;
               var->data.index = 1;
            }
         }
      }
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      if (alpha_targets && !dxbc_nir_alpha_to_red(nir, alpha_targets)) {
         ralloc_free(nir);
         return NULL;
      }
      create.type = PIPE_SHADER_IR_NIR;
      create.ir.nir = nir;
      create.tokens = NULL;
   }

   switch (processor) {
   case MESA_SHADER_FRAGMENT:
      return pipe->create_fs_state(pipe, &create);
   case MESA_SHADER_VERTEX:
      return pipe->create_vs_state(pipe, &create);
   case MESA_SHADER_GEOMETRY:
      return pipe->create_gs_state(pipe, &create);
   default:
      assert(0);
      return NULL;
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateEmptyShader --
 *
 *    The CreateEmptyShader function creates a empty shader.
 *
 * ----------------------------------------------------------------------
 */

void *
CreateEmptyShader(Device *pDevice,
                  mesa_shader_stage processor)
{
   struct pipe_context *pipe = pDevice->pipe;
   struct ureg_program *ureg;
   const struct tgsi_token *tokens;
   uint nr_tokens;

   if (processor == MESA_SHADER_GEOMETRY) {
      return NULL;
   }

   ureg = ureg_create(processor);
   if (!ureg)
      return NULL;

   ureg_END(ureg);

   tokens = ureg_get_tokens(ureg, &nr_tokens);
   if (!tokens)
      return NULL;

   ureg_destroy(ureg);

   struct pipe_shader_state state;
   memset(&state, 0, sizeof state);
   state.tokens = tokens;

   void *handle = CreateShaderState(pDevice, processor, &state);
   assert(handle);

   ureg_free_tokens(tokens);

   return handle;
}


/*
 * ----------------------------------------------------------------------
 *
 * DeleteEmptyShader --
 *
 *    The DeleteEmptyShader function delete a empty shader.
 *
 * ----------------------------------------------------------------------
 */

void
DeleteEmptyShader(Device *pDevice,
                  mesa_shader_stage processor, void *handle)
{
   struct pipe_context *pipe = pDevice->pipe;

   if (processor == MESA_SHADER_GEOMETRY) {
      assert(handle == NULL);
      return;
   }

   assert(handle != NULL);
   switch (processor) {
   case MESA_SHADER_FRAGMENT:
      pipe->delete_fs_state(pipe, handle);
      break;
   case MESA_SHADER_VERTEX:
      pipe->delete_vs_state(pipe, handle);
      break;
   case MESA_SHADER_GEOMETRY:
      pipe->delete_gs_state(pipe, handle);
      break;
   default:
      assert(0);
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * Unbound resources --
 *
 *    Direct3D reads 0 from a resource slot the application left empty. The
 *    PowerVR driver drops the whole draw instead, so what the shader declares
 *    (ShaderParseDeclarations) and nobody bound gets zeros: a texture of one
 *    texel of the declared dimension, or a buffer of zeros.
 *
 * ----------------------------------------------------------------------
 */

static const unsigned kZeroBufferSize = 64 * 1024;

struct pipe_resource *
SunxiZeroBuffer(Device *pDevice)
{
   if (!pDevice->zero_buffer) {
      void *zeros = calloc(1, kZeroBufferSize);
      if (zeros)
         pDevice->zero_buffer =
            pipe_buffer_create_with_data(pDevice->pipe,
                                         PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_CONSTANT_BUFFER |
                                         PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_BUFFER,
                                         PIPE_USAGE_DEFAULT, kZeroBufferSize, zeros);
      free(zeros);
   }
   return pDevice->zero_buffer;
}


/* What the code reads: Shader::res_*, cb_* and compares. */
static void
ShaderParseDeclarations(Shader *pShader, const UINT *pCode)
{
   pShader->num_res = 0;
   pShader->cb_mask = 0;
   pShader->compares = false;
   const UINT length = pCode ? pCode[1] : 0;
   for (UINT i = 2; i < length;) {
      const UINT token = pCode[i];
      const UINT opcode = DECODE_D3D10_SB_OPCODE_TYPE(token);
      UINT size = DECODE_D3D10_SB_TOKENIZED_INSTRUCTION_LENGTH(token);
      if (opcode == D3D10_SB_OPCODE_CUSTOMDATA)
         size = i + 1 < length ? pCode[i + 1] : 0;
      if (!size)
         return;
      /* The operand of these is one token, followed by its indices. */
      if (opcode == D3D10_SB_OPCODE_DCL_RESOURCE && i + 2 < length) {
         const UINT reg = pCode[i + 2];
         if (reg < PIPE_MAX_SHADER_SAMPLER_VIEWS && pShader->num_res < ARRAY_SIZE(pShader->res_reg)) {
            pShader->res_reg[pShader->num_res] = (uint8_t)reg;
            pShader->res_dim[pShader->num_res++] = (uint8_t)DECODE_D3D10_SB_RESOURCE_DIMENSION(token);
         }
      } else if (opcode == D3D10_SB_OPCODE_DCL_CONSTANT_BUFFER && i + 3 < length) {
         const UINT slot = pCode[i + 2];
         if (slot < ARRAY_SIZE(pShader->cb_size)) {
            pShader->cb_mask |= (uint16_t)(1u << slot);
            pShader->cb_size[slot] = (uint16_t)MIN2(pCode[i + 3], 4096u);
         }
      } else if (opcode == D3D10_SB_OPCODE_DCL_SAMPLER) {
         if (DECODE_D3D10_SB_SAMPLER_MODE(token) == D3D10_SB_SAMPLER_MODE_COMPARISON)
            pShader->compares = true;
      }
      i += size;
   }
}


/* A view that reads as zeros, for a resource declared with this dimension. */
static struct pipe_sampler_view *
NullShaderView(Device *pDevice, unsigned dim, bool compares)
{
   if (dim >= ARRAY_SIZE(pDevice->null_views[0]) || !dim)
      return NULL;
   const bool depth = compares && (dim == D3D10_SB_RESOURCE_DIMENSION_TEXTURE2D ||
                                   dim == D3D10_SB_RESOURCE_DIMENSION_TEXTURE2DARRAY ||
                                   dim == D3D10_SB_RESOURCE_DIMENSION_TEXTURECUBE);
   struct pipe_sampler_view **slot = &pDevice->null_views[depth][dim];
   if (*slot)
      return *slot;

   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_sampler_view view;
   memset(&view, 0, sizeof view);
   if (dim == D3D10_SB_RESOURCE_DIMENSION_BUFFER) {
      struct pipe_resource *buffer = SunxiZeroBuffer(pDevice);
      if (!buffer)
         return NULL;
      u_sampler_view_default_template(&view, buffer, PIPE_FORMAT_R32G32B32A32_FLOAT);
      view.u.buf.offset = 0;
      view.u.buf.size = kZeroBufferSize;
      *slot = pipe->create_sampler_view(pipe, buffer, &view);
      return *slot;
   }

   struct pipe_resource templ;
   memset(&templ, 0, sizeof templ);
   templ.format = depth ? PIPE_FORMAT_Z32_FLOAT : PIPE_FORMAT_R8G8B8A8_UNORM;
   templ.width0 = templ.height0 = templ.depth0 = templ.array_size = 1;
   templ.bind = PIPE_BIND_SAMPLER_VIEW;
   templ.usage = PIPE_USAGE_DEFAULT;
   switch (dim) {
   case D3D10_SB_RESOURCE_DIMENSION_TEXTURE1D: templ.target = PIPE_TEXTURE_1D; break;
   case D3D10_SB_RESOURCE_DIMENSION_TEXTURE2D: templ.target = PIPE_TEXTURE_2D; break;
   case D3D10_SB_RESOURCE_DIMENSION_TEXTURE2DMS: templ.target = PIPE_TEXTURE_2D; break;
   case D3D10_SB_RESOURCE_DIMENSION_TEXTURE3D: templ.target = PIPE_TEXTURE_3D; break;
   case D3D10_SB_RESOURCE_DIMENSION_TEXTURECUBE: templ.target = PIPE_TEXTURE_CUBE; templ.array_size = 6; break;
   case D3D10_SB_RESOURCE_DIMENSION_TEXTURE1DARRAY: templ.target = PIPE_TEXTURE_1D_ARRAY; break;
   case D3D10_SB_RESOURCE_DIMENSION_TEXTURE2DARRAY: templ.target = PIPE_TEXTURE_2D_ARRAY; break;
   case D3D10_SB_RESOURCE_DIMENSION_TEXTURE2DMSARRAY: templ.target = PIPE_TEXTURE_2D_ARRAY; break;
   default: return NULL;
   }
   const bool samples = dim == D3D10_SB_RESOURCE_DIMENSION_TEXTURE2DMS ||
                        dim == D3D10_SB_RESOURCE_DIMENSION_TEXTURE2DMSARRAY;
   if (samples) {
      templ.nr_samples = templ.nr_storage_samples = 4;
      templ.bind |= PIPE_BIND_RENDER_TARGET;
   }
   if (depth) {
      templ.bind |= PIPE_BIND_DEPTH_STENCIL;
      templ.flags = PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY;
   }
   struct pipe_resource *texture = pipe->screen->resource_create(pipe->screen, &templ);
   if (!texture)
      return NULL;
   if (!samples) {
      /* A multisampled one cannot be written this way: a new one is zeros. */
      static const uint32_t zero[4] = {0, 0, 0, 0};
      struct pipe_box box;
      u_box_3d(0, 0, 0, 1, 1, templ.array_size, &box);
      pipe->texture_subdata(pipe, texture, 0, PIPE_MAP_WRITE, &box, zero, 4, 0);
   }
   u_sampler_view_default_template(&view, texture, templ.format);
   if (depth)
      view.swizzle_g = view.swizzle_b = view.swizzle_a = PIPE_SWIZZLE_0;
   *slot = pipe->create_sampler_view(pipe, texture, &view);
   pipe_resource_reference(&texture, NULL);   /* the view holds it */
   if (!*slot) {
      static volatile LONG s_said;
      if (InterlockedIncrement(&s_said) <= 4)
         sunxi_trace_printf("SUNXI_UMD[pid=%lu]: no view of zeros for resource dimension %u\n",
                            GetCurrentProcessId(), dim);
   }
   return *slot;
}


/* The dimension the shader declares t# reg with; 0: not a texture or typed buffer. */
static unsigned
ShaderResourceDimension(const Shader *shader, unsigned reg)
{
   for (unsigned i = 0; i < shader->num_res; i++)
      if (shader->res_reg[i] == reg)
         return shader->res_dim[i];
   return 0;
}


/* Whether the shader declares a resource whose slot is empty. */
static bool
ShaderMissesResources(const Device *pDevice, mesa_shader_stage stage, const Shader *shader)
{
   if (!shader || !pDevice->nir_shaders)
      return false;
   for (unsigned i = 0; i < shader->num_res; i++)
      if (!pDevice->sampler_views[stage][shader->res_reg[i]])
         return true;
   return false;
}


/* Zeros in the constant buffer slots the stage's shader reads and the
 * application left empty. Before every draw and dispatch. */
void
BindNullConstants(Device *pDevice, mesa_shader_stage stage)
{
   const Shader *shader = pDevice->stage_shader[stage];
   if (!shader || !pDevice->nir_shaders)
      return;
   unsigned missing = shader->cb_mask & ~pDevice->cb_bound[stage];
   while (missing) {
      const unsigned slot = u_bit_scan(&missing);
      const unsigned size = shader->cb_size[slot] ? shader->cb_size[slot] : 4096;
      if (pDevice->cb_null_size[stage][slot] >= size)
         continue;
      struct pipe_constant_buffer cb;
      memset(&cb, 0, sizeof cb);
      cb.buffer = SunxiZeroBuffer(pDevice);
      cb.buffer_size = size * 16;
      if (!cb.buffer)
         return;
      pDevice->pipe->set_constant_buffer(pDevice->pipe, stage, slot, &cb);
      pDevice->cb_null_size[stage][slot] = (uint16_t)size;
   }
}


void
DestroyNullResources(Device *pDevice)
{
   for (unsigned d = 0; d < ARRAY_SIZE(pDevice->null_views); d++)
      for (unsigned i = 0; i < ARRAY_SIZE(pDevice->null_views[d]); i++)
         pipe_sampler_view_reference(&pDevice->null_views[d][i], NULL);
   pipe_resource_reference(&pDevice->zero_buffer, NULL);
}


/*
 * ----------------------------------------------------------------------
 *
 * SetConstantBuffers --
 *
 *    Update the driver's currently bound constant buffers.
 *
 * ----------------------------------------------------------------------
 */

static void
SetConstantBuffers(mesa_shader_stage shader_type,    // IN
                   D3D10DDI_HDEVICE hDevice,             // IN
                   UINT StartBuffer,                     // IN
                   UINT NumBuffers,                      // IN
                   const D3D10DDI_HRESOURCE *phBuffers, // IN
                   const UINT *pFirstConstant = NULL,    // IN (D3D11.1, optional)
                   const UINT *pNumConstants = NULL)     // IN (D3D11.1, optional)
{
   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;

   for (UINT i = 0; i < NumBuffers; i++) {
      struct pipe_constant_buffer cb;
      memset(&cb, 0, sizeof cb);
      cb.buffer = CastPipeResource(phBuffers[i]);
      cb.buffer_offset = 0;
      cb.buffer_size = cb.buffer ? cb.buffer->width0 : 0;
      /* D3D11.1 binds a window of the buffer, counted in 16-byte constants
       * (VSSetConstantBuffers1 and friends). Reads past the end of the
       * buffer return 0 in D3D, so the window is clipped to the buffer; a
       * window that starts past the end binds nothing. The D3D10 entry
       * points pass no arrays and bind the whole buffer as before. */
      if (cb.buffer && pFirstConstant && pNumConstants) {
         const uint64_t offset = (uint64_t)pFirstConstant[i] * 16u;
         const uint64_t size = (uint64_t)pNumConstants[i] * 16u;
         if (offset >= cb.buffer->width0) {
            cb.buffer_offset = 0;
            cb.buffer_size = 0;
         } else {
            cb.buffer_offset = (unsigned)offset;
            cb.buffer_size = (unsigned)MIN2(size, (uint64_t)cb.buffer->width0 - offset);
         }
      }
      if (shader_type < MESA_SHADER_STAGES && StartBuffer + i < 16) {
         const uint16_t bit = (uint16_t)(1u << (StartBuffer + i));
         if (cb.buffer && cb.buffer_size)
            pDevice->cb_bound[shader_type] |= bit;
         else
            pDevice->cb_bound[shader_type] &= (uint16_t)~bit;
         pDevice->cb_null_size[shader_type][StartBuffer + i] = 0;   /* see BindNullConstants */
      }
      if (shader_type == MESA_SHADER_VERTEX && StartBuffer + i < 4)
         pDevice->sunxi_vs_cb[StartBuffer + i] = cb.buffer;
      if (shader_type == MESA_SHADER_FRAGMENT && StartBuffer + i < 4)
         pDevice->sunxi_ps_cb[StartBuffer + i] = cb.buffer;
      SunxiDrawLog("SetCB stage=%u slot=%u res=%p size=%u\n", (unsigned)shader_type, StartBuffer + i,
                   (void *)cb.buffer, cb.buffer_size);
      pipe->set_constant_buffer(pipe,
                                shader_type,
                                StartBuffer + i,
                                &cb);
   }
}


#if SUPPORT_D3D11
/*
 * The D3D11.1 constant buffer setters (D3D11Device.cpp): the same binding
 * with an optional window per buffer (pFirstConstant / pNumConstants, both
 * NULL or both present).
 */
void
SetConstantBuffers11_1(mesa_shader_stage shader_type,
                       D3D10DDI_HDEVICE hDevice,
                       UINT StartBuffer,
                       UINT NumBuffers,
                       const D3D10DDI_HRESOURCE *phBuffers,
                       const UINT *pFirstConstant,
                       const UINT *pNumConstants)
{
   SetConstantBuffers(shader_type, hDevice, StartBuffer, NumBuffers, phBuffers,
                      pFirstConstant && pNumConstants ? pFirstConstant : NULL,
                      pFirstConstant && pNumConstants ? pNumConstants : NULL);
}
#endif


/*
 * ----------------------------------------------------------------------
 *
 * SetSamplers --
 *
 *    Update the driver's currently bound sampler state.
 *
 * ----------------------------------------------------------------------
 */

static void
SetSamplers(mesa_shader_stage shader_type,     // IN
            D3D10DDI_HDEVICE hDevice,              // IN
            UINT Offset,                          // IN
            UINT NumSamplers,                       // IN
            const D3D10DDI_HSAMPLER *phSamplers)  // IN
{
   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;

   void **samplers = pDevice->samplers[shader_type];
   for (UINT i = 0; i < NumSamplers; i++) {
      assert(Offset + i < PIPE_MAX_SAMPLERS);
      samplers[Offset + i] = CastPipeSamplerState(phSamplers[i]);
      SunxiDrawLog("SetSampler stage=%u slot=%u cso=%p\n", (unsigned)shader_type, Offset + i, samplers[Offset + i]);
   }

   BindSamplers(pDevice, shader_type);
}


/*
 * Bind the samplers of one stage. A slot the application left empty samples
 * with the D3D default sampler state, and a driver is given no more slots
 * than it has: one that is handed more can ignore the whole call.
 */
void
BindSamplers(Device *pDevice, mesa_shader_stage shader_type)
{
   struct pipe_context *pipe = pDevice->pipe;
   const unsigned count = pDevice->max_samplers[shader_type];
   void *bound[PIPE_MAX_SAMPLERS];

   const Shader *shader = pDevice->stage_shader[shader_type];
   const bool paired = shader && shader->tex_slots.count;

   for (unsigned i = 0; i < count; i++) {
      int slot = (int)i;
      if (paired)
         slot = i < shader->tex_slots.count ? shader->tex_slots.sampler[i] : -1;
      void *sampler = slot >= 0 ? pDevice->samplers[shader_type][slot] : NULL;
      bound[i] = sampler ? sampler : pDevice->default_sampler;
   }
   if (count)
      pipe->bind_sampler_states(pipe, shader_type, 0, count, bound);
}


/*
 * The sampler state of a slot that has no sampler object
 * (D3D10_SAMPLER_DESC defaults).
 */
void *
CreateDefaultSampler(Device *pDevice)
{
   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_sampler_state state;

   memset(&state, 0, sizeof state);
   state.seamless_cube_map = 1;
   state.wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   state.wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   state.wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   state.min_img_filter = PIPE_TEX_FILTER_LINEAR;
   state.mag_img_filter = PIPE_TEX_FILTER_LINEAR;
   state.min_mip_filter = PIPE_TEX_MIPFILTER_LINEAR;
   state.min_lod = 0.0f;
   state.max_lod = FLT_MAX;
   state.border_color.f[0] = 1.0f;
   state.border_color.f[1] = 1.0f;
   state.border_color.f[2] = 1.0f;
   state.border_color.f[3] = 1.0f;
   return pipe->create_sampler_state(pipe, &state);
}


/*
 * ----------------------------------------------------------------------
 *
 * SetShaderResources --
 *
 *    Update the driver's currently shader resources.
 *
 * ----------------------------------------------------------------------
 */

static void
SetShaderResources(mesa_shader_stage shader_type,                  // IN
                   D3D10DDI_HDEVICE hDevice,                                   // IN
                   UINT Offset,                                                // IN
                   UINT NumViews,                                              // IN
                   const D3D10DDI_HSHADERRESOURCEVIEW *phShaderResourceViews)  // IN
{
   SunxiFrameTimer frameTimer(SUNXI_FT_BIND);
   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;

   assert(Offset + NumViews <= D3D10_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT);

   struct pipe_sampler_view **sampler_views = pDevice->sampler_views[shader_type];
   for (UINT i = 0; i < NumViews; i++) {
      ShaderResourceView *srv = CastShaderResourceView(phShaderResourceViews[i]);
      SunxiSrvFollowResource(pDevice, srv);
      if (srv && srv->owner_resource && srv->owner_resource->nv12)
         SunxiDecodeWait(srv->owner_resource, (int)srv->nv12_slice);
      struct pipe_sampler_view *sampler_view = srv ? srv->handle : NULL;
      SunxiDrawLog("SetSRV stage=%u slot=%u view=%p res=%p\n", (unsigned)shader_type, Offset + i,
                   (void *)sampler_view, sampler_view ? (void *)sampler_view->texture : NULL);
      if (srv && srv->owner_resource && pDevice->has_wddm_context &&
          srv->owner_resource->wddm_opened && srv->owner_resource->hAllocation) {
         SunxiWddmSyncResourceFromAlloc(pDevice, srv->owner_resource);
         srv->owner_resource->wddm_refresh_serial = pDevice->present_serial + 1;
      }
      if (Offset + i < PIPE_MAX_SHADER_SAMPLER_VIEWS) {
         struct Resource *prev = pDevice->srv_owner[shader_type][Offset + i];
         struct Resource *next = srv ? srv->owner_resource : NULL;
         if (prev != next) {
            if (prev && prev->wddm_opened && pDevice->sunxi_opened_srv_count)
               pDevice->sunxi_opened_srv_count--;
            if (next && next->wddm_opened)
               pDevice->sunxi_opened_srv_count++;
            pDevice->srv_owner[shader_type][Offset + i] = next;
         }
         sampler_views[Offset + i] = sampler_view;
         if (srv && srv->owner_resource && srv->owner_resource->nv12)
            srv->owner_resource->dec_used |= UINT64_C(1) << (srv->nv12_slice & 63u);
         pDevice->srv_bound[shader_type][Offset + i] = srv;
      } else {
         if (sampler_view) {
            LOG_UNSUPPORTED(true);
            break;
         }
      }
   }

   BindShaderResources(pDevice, shader_type);
   /* Raw and structured buffer views are shader buffers. */
   if (pDevice->level11)
      BindStorage(pDevice, shader_type);
}


/*
 * A shader resource view whose resource was given another image by
 * _RotateResourceIdentities: recreate it on that image from its own state.
 * Wherever the old view is bound, the new one is bound in its place before
 * the old one is released.
 */
void
SunxiSrvFollowResource(Device *pDevice, ShaderResourceView *v)
{
   if (!pDevice || !v || !v->handle || !v->owner_resource || !v->owner_resource->resource)
      return;
   struct pipe_resource *image = SunxiViewImage(v->owner_resource, v->handle->format, v->nv12_slice);
   if (!image || v->handle->texture == image)
      return;

   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_sampler_view *old = v->handle;
   struct pipe_sampler_view templ = *old;
   struct pipe_sampler_view *fresh = pipe->create_sampler_view(pipe, image, &templ);
   if (!fresh) {
      static volatile LONG s_failed;
      if (InterlockedIncrement(&s_failed) <= 8)
         DebugPrintf("SUNXI_UMD[pid=%lu]: a shader resource view could not follow its rotated resource\n",
                     GetCurrentProcessId());
      return;   /* keeps sampling the old image: wrong, but alive */
   }

   bool rebind[MESA_SHADER_STAGES] = {};
   for (unsigned s = 0; s < MESA_SHADER_STAGES; ++s) {
      for (unsigned i = 0; i < PIPE_MAX_SHADER_SAMPLER_VIEWS; ++i) {
         if (pDevice->sampler_views[s][i] == old) {
            pDevice->sampler_views[s][i] = fresh;
            rebind[s] = true;
         }
      }
   }
   v->handle = fresh;
   for (unsigned s = 0; s < MESA_SHADER_STAGES; ++s) {
      if (rebind[s])
         BindShaderResources(pDevice, (mesa_shader_stage)s);
   }
   pipe->sampler_view_release(pipe, old);
}


/*
 * Bind the shader resources of one stage: t# n at texture unit n, or, when
 * the stage's shader pairs textures and samplers on units of their own
 * (Shader_tex_slots), the t# of each unit.
 */
void
BindShaderResources(Device *pDevice, mesa_shader_stage shader_type)
{
   struct pipe_context *pipe = pDevice->pipe;
   const unsigned count = pDevice->max_sampler_views[shader_type];
   const Shader *shader = pDevice->stage_shader[shader_type];

   if (!count)
      return;
   const bool missing = ShaderMissesResources(pDevice, shader_type, shader);
   if (!missing && (!shader || !shader->tex_slots.count)) {
      pipe->set_sampler_views(pipe, shader_type, 0, count, 0, pDevice->sampler_views[shader_type]);
      return;
   }
   struct pipe_sampler_view *views[PIPE_MAX_SHADER_SAMPLER_VIEWS] = {};
   if (!shader->tex_slots.count) {
      memcpy(views, pDevice->sampler_views[shader_type], count * sizeof(views[0]));
      for (unsigned i = 0; i < shader->num_res; i++) {
         const unsigned reg = shader->res_reg[i];
         if (reg < count && !views[reg])
            views[reg] = NullShaderView(pDevice, shader->res_dim[i], shader->compares);
      }
   }
   for (unsigned k = 0; k < shader->tex_slots.count && k < count; k++) {
      const unsigned reg = shader->tex_slots.view[k];
      views[k] = pDevice->sampler_views[shader_type][reg];
      if (missing && !views[k])
         views[k] = NullShaderView(pDevice, ShaderResourceDimension(shader, reg), shader->compares);
   }
   pipe->set_sampler_views(pipe, shader_type, 0, count, 0, views);
}


/*
 * A new shader in a stage: rebind its textures and samplers when the old or
 * the new shader pairs them on units of their own.
 */
static void
SetStageShader(Device *pDevice, mesa_shader_stage shader_type, Shader *pShader)
{
   Shader *old = pDevice->stage_shader[shader_type];
   pDevice->stage_shader[shader_type] = pShader;
   if (old == pShader)
      return;
   if ((old && old->tex_slots.count) || (pShader && pShader->tex_slots.count) ||
       (old && pShader && memcmp(&old->tex_slots, &pShader->tex_slots, sizeof old->tex_slots))) {
      BindShaderResources(pDevice, shader_type);
      BindSamplers(pDevice, shader_type);
   } else if (ShaderMissesResources(pDevice, shader_type, pShader)) {
      BindShaderResources(pDevice, shader_type);
   }
   /* Feature level 11_0: the shader images and buffers of the new shader. */
   if (pDevice->level11)
      BindStorage(pDevice, shader_type);
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateShaderSize --
 *
 *    The CalcPrivateShaderSize function determines the size of
 *    the user-mode display driver's private region of memory
 *    (that is, the size of internal driver structures, not the
 *    size of the resource video memory) for a shader.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateShaderSize(D3D10DDI_HDEVICE hDevice,                                  // IN
                      __in_ecount (pShaderCode[1]) const UINT *pShaderCode,      // IN
                      __in const D3D10DDIARG_STAGE_IO_SIGNATURES *pSignatures)   // IN
{
   return sizeof(Shader);
}


/* Free a vertex shader variant of a stream output (StreamOutputVertexShader). */
static void
DropStreamOutputVertexShader(Device *pDevice, Shader *gs, unsigned slot)
{
   void *handle = gs->so_vs[slot].handle;
   if (!handle)
      return;
   if (pDevice->vs_current == handle) {
      /* A deleted state must not stay bound in the driver. */
      pDevice->pipe->bind_vs_state(pDevice->pipe, pDevice->empty_vs);
      pDevice->vs_current = pDevice->empty_vs;
   }
   pDevice->pipe->delete_vs_state(pDevice->pipe, handle);
   gs->so_vs[slot].handle = NULL;
}


/*
 * ----------------------------------------------------------------------
 *
 * DestroyShader --
 *
 *    The DestroyShader function destroys the specified shader object.
 *    The shader object can be destoyed only if it is not currently
 *    bound to a display device.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DestroyShader(D3D10DDI_HDEVICE hDevice,   // IN
              D3D10DDI_HSHADER hShader)   // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   Shader *pShader = CastShader(hShader);

   {
      Device *pDevice = CastDevice(hDevice);
      for (unsigned stage = 0; stage < MESA_SHADER_STAGES; stage++)
         if (pDevice->stage_shader[stage] == pShader)
            pDevice->stage_shader[stage] = NULL;
      if (pDevice->bound_gs == pShader) {
         pDevice->bound_gs = NULL;
         BindRasterizerState(pDevice);
      }
      if (pDevice->bound_empty_gs == pShader)
         pDevice->bound_empty_gs = NULL;
      if (pDevice->bound_vs == pShader)
         pDevice->bound_vs = NULL;
      if (pShader->type == MESA_SHADER_GEOMETRY)
         for (unsigned i = 0; i < ARRAY_SIZE(pShader->so_vs); i++)
            DropStreamOutputVertexShader(pDevice, pShader, i);
      /* Feature level 11_0 stages: hull, domain and compute shaders. */
      if (pDevice->level11 && (pShader->type == MESA_SHADER_TESS_CTRL ||
                               pShader->type == MESA_SHADER_TESS_EVAL ||
                               pShader->type == MESA_SHADER_COMPUTE)) {
         DestroyShaderSm5(pDevice, pShader);
         return;
      }
   }

   if (pShader->type == MESA_SHADER_FRAGMENT) {
      Device *pDevice = CastDevice(hDevice);
      /* A deleted state must not stay bound in the driver. */
      if (pDevice->fs_current &&
          (pDevice->fs_current == pShader->handle || pDevice->fs_current == pShader->handle_dual ||
           pDevice->fs_current == pShader->handle_alpha)) {
         pipe->bind_fs_state(pipe, pDevice->empty_fs);
         pDevice->fs_current = pDevice->empty_fs;
      }
      if (pShader->handle_dual)
         pipe->delete_fs_state(pipe, pShader->handle_dual);
      pShader->handle_dual = NULL;
      if (pShader->handle_alpha)
         pipe->delete_fs_state(pipe, pShader->handle_alpha);
      pShader->handle_alpha = NULL;
   }

   if (pShader->handle) {
      switch (pShader->type) {
      case MESA_SHADER_FRAGMENT:
         pipe->delete_fs_state(pipe, pShader->handle);
         break;
      case MESA_SHADER_VERTEX:
         if (CastDevice(hDevice)->vs_current == pShader->handle) {
            pipe->bind_vs_state(pipe, CastDevice(hDevice)->empty_vs);
            CastDevice(hDevice)->vs_current = CastDevice(hDevice)->empty_vs;
         }
         pipe->delete_vs_state(pipe, pShader->handle);
         break;
      case MESA_SHADER_GEOMETRY: {
         Device *pDevice = CastDevice(hDevice);
         if (pDevice->gs_current == pShader->handle)
            pDevice->gs_current = NULL;
         pipe->delete_gs_state(pipe, pShader->handle);
         break;
      }
      default:
         assert(0);
      }
   }

   if (pShader->state.tokens) {
      ureg_free_tokens(pShader->state.tokens);
   }
   /* Set (or zeroed) by every creation. */
   ralloc_free(pShader->dxbc_nir);
   pShader->dxbc_nir = NULL;
   if (pShader->type == MESA_SHADER_FRAGMENT) {
      Device *pDevice = CastDevice(hDevice);
      if (pDevice->sunxi_ps == pShader)
         pDevice->sunxi_ps = NULL;
   }
   /* Only pixel and vertex shaders set sunxi_code (a DXBC copy); the
    * runtime does not zero the shader's private memory. */
   if (pShader->type == MESA_SHADER_FRAGMENT || pShader->type == MESA_SHADER_VERTEX) {
      free(pShader->sunxi_code);
      pShader->sunxi_code = NULL;
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateSamplerSize --
 *
 *    The CalcPrivateSamplerSize function determines the size of the
 *    user-mode display driver's private region of memory (that is,
 *    the size of internal driver structures, not the size of the
 *    resource video memory) for a sampler.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateSamplerSize(D3D10DDI_HDEVICE hDevice,                        // IN
                       __in const D3D10_DDI_SAMPLER_DESC *pSamplerDesc) // IN
{
   return sizeof(SamplerState);
}


static uint
translate_address_mode(D3D10_DDI_TEXTURE_ADDRESS_MODE AddressMode)
{
   switch (AddressMode) {
   case D3D10_DDI_TEXTURE_ADDRESS_WRAP:
      return PIPE_TEX_WRAP_REPEAT;
   case D3D10_DDI_TEXTURE_ADDRESS_MIRROR:
      return PIPE_TEX_WRAP_MIRROR_REPEAT;
   case D3D10_DDI_TEXTURE_ADDRESS_CLAMP:
      return PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   case D3D10_DDI_TEXTURE_ADDRESS_BORDER:
      return PIPE_TEX_WRAP_CLAMP_TO_BORDER;
   case D3D10_DDI_TEXTURE_ADDRESS_MIRRORONCE:
      return PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE;
   default:
      assert(0);
      return PIPE_TEX_WRAP_REPEAT;
   }
}

static uint
translate_comparison(D3D10_DDI_COMPARISON_FUNC Func)
{
   switch (Func) {
   case D3D10_DDI_COMPARISON_NEVER:
      return PIPE_FUNC_NEVER;
   case D3D10_DDI_COMPARISON_LESS:
      return PIPE_FUNC_LESS;
   case D3D10_DDI_COMPARISON_EQUAL:
      return PIPE_FUNC_EQUAL;
   case D3D10_DDI_COMPARISON_LESS_EQUAL:
      return PIPE_FUNC_LEQUAL;
   case D3D10_DDI_COMPARISON_GREATER:
      return PIPE_FUNC_GREATER;
   case D3D10_DDI_COMPARISON_NOT_EQUAL:
      return PIPE_FUNC_NOTEQUAL;
   case D3D10_DDI_COMPARISON_GREATER_EQUAL:
      return PIPE_FUNC_GEQUAL;
   case D3D10_DDI_COMPARISON_ALWAYS:
      return PIPE_FUNC_ALWAYS;
   default:
      assert(0);
      return PIPE_FUNC_ALWAYS;
   }
}

static uint
translate_filter(D3D10_DDI_FILTER_TYPE Filter)
{
   switch (Filter) {
   case D3D10_DDI_FILTER_TYPE_POINT:
      return PIPE_TEX_FILTER_NEAREST;
   case D3D10_DDI_FILTER_TYPE_LINEAR:
      return PIPE_TEX_FILTER_LINEAR;
   default:
      assert(0);
      return PIPE_TEX_FILTER_NEAREST;
   }
}

static uint
translate_min_filter(D3D10_DDI_FILTER Filter)
{
   return translate_filter(D3D10_DDI_DECODE_MIN_FILTER(Filter));
}

static uint
translate_mag_filter(D3D10_DDI_FILTER Filter)
{
   return translate_filter(D3D10_DDI_DECODE_MAG_FILTER(Filter));
}

/* Gallium uses a different enum for mipfilters, to accomodate the GL
 * MIPFILTER_NONE mode.
 */
static uint
translate_mip_filter(D3D10_DDI_FILTER Filter)
{
   switch (D3D10_DDI_DECODE_MIP_FILTER(Filter)) {
   case D3D10_DDI_FILTER_TYPE_POINT:
      return PIPE_TEX_MIPFILTER_NEAREST;
   case D3D10_DDI_FILTER_TYPE_LINEAR:
      return PIPE_TEX_MIPFILTER_LINEAR;
   default:
      assert(0);
      return PIPE_TEX_MIPFILTER_NEAREST;
   }
}

/*
 * ----------------------------------------------------------------------
 *
 * CreateSampler --
 *
 *    The CreateSampler function creates a sampler.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreateSampler(D3D10DDI_HDEVICE hDevice,                        // IN
              __in const D3D10_DDI_SAMPLER_DESC *pSamplerDesc, // IN
              D3D10DDI_HSAMPLER hSampler,                      // IN
              D3D10DDI_HRTSAMPLER hRTSampler)                  // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   SamplerState *pSamplerState = CastSamplerState(hSampler);

   struct pipe_sampler_state state;

   memset(&state, 0, sizeof state);

   /* d3d10 has seamless cube filtering always enabled */
   state.seamless_cube_map = 1;

   /* Wrapping modes. */
   state.wrap_s = translate_address_mode(pSamplerDesc->AddressU);
   state.wrap_t = translate_address_mode(pSamplerDesc->AddressV);
   state.wrap_r = translate_address_mode(pSamplerDesc->AddressW);

   /* Filtering */
   state.min_img_filter = translate_min_filter(pSamplerDesc->Filter);
   state.mag_img_filter = translate_mag_filter(pSamplerDesc->Filter);
   state.min_mip_filter = translate_mip_filter(pSamplerDesc->Filter);

   if (D3D10_DDI_DECODE_IS_ANISOTROPIC_FILTER(pSamplerDesc->Filter)) {
      state.max_anisotropy = pSamplerDesc->MaxAnisotropy;
   }

   /* XXX: Handle the following bit.
    */
   LOG_UNSUPPORTED(D3D10_DDI_DECODE_IS_TEXT_1BIT_FILTER(pSamplerDesc->Filter));

   /* Comparison. */
   if (D3D10_DDI_DECODE_IS_COMPARISON_FILTER(pSamplerDesc->Filter)) {
      state.compare_mode = PIPE_TEX_COMPARE_R_TO_TEXTURE;
      state.compare_func = translate_comparison(pSamplerDesc->ComparisonFunc);
   }

   /* Level of detail. */
   state.lod_bias = pSamplerDesc->MipLODBias;
   state.min_lod = pSamplerDesc->MinLOD;
   state.max_lod = pSamplerDesc->MaxLOD;

   /* Border color. */
   state.border_color.f[0] = pSamplerDesc->BorderColor[0];
   state.border_color.f[1] = pSamplerDesc->BorderColor[1];
   state.border_color.f[2] = pSamplerDesc->BorderColor[2];
   state.border_color.f[3] = pSamplerDesc->BorderColor[3];

   pSamplerState->handle = pipe->create_sampler_state(pipe, &state);
   SunxiDrawLog("CreateSampler %p filter=0x%x wrap=%u,%u,%u lod=%.2f..%.2f bias=%.2f cmp=%u border=%.2f,%.2f,%.2f,%.2f\n",
                pSamplerState->handle, (unsigned)pSamplerDesc->Filter, state.wrap_s, state.wrap_t, state.wrap_r,
                state.min_lod, state.max_lod, state.lod_bias, state.compare_mode,
                state.border_color.f[0], state.border_color.f[1], state.border_color.f[2], state.border_color.f[3]);
}


/*
 * ----------------------------------------------------------------------
 *
 * DestroySampler --
 *
 *    The DestroySampler function destroys the specified sampler object.
 *    The sampler object can be destoyed only if it is not currently
 *    bound to a display device.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DestroySampler(D3D10DDI_HDEVICE hDevice,     // IN
               D3D10DDI_HSAMPLER hSampler)   // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   SamplerState *pSamplerState = CastSamplerState(hSampler);

   pipe->delete_sampler_state(pipe, pSamplerState->handle);
}


/*
 * Shader model 4 and 5.0 declarations that ShaderTGSI.c cannot express or
 * treats as something simpler: clip and cull distances (it counts registers,
 * not the distances in them), the sample's number, the coverage mask, and
 * inputs read at the sample or the centroid. Such a shader goes to the
 * DXBC -> SPIR-V path; if that refuses it, it stays on the TGSI path.
 */
static bool
SunxiTgsiLacks(const UINT *pCode)
{
   const UINT length = pCode[1];
   for (UINT i = 2; i < length;) {
      const UINT token = pCode[i];
      const UINT opcode = DECODE_D3D10_SB_OPCODE_TYPE(token);
      UINT size = DECODE_D3D10_SB_TOKENIZED_INSTRUCTION_LENGTH(token);
      if (opcode == D3D10_SB_OPCODE_CUSTOMDATA)
         size = i + 1 < length ? pCode[i + 1] : 0;
      if (!size || size > length - i)
         return false;
      switch (opcode) {
      case D3D10_SB_OPCODE_DCL_INPUT_PS_SGV:
      case D3D10_SB_OPCODE_DCL_INPUT_PS_SIV:
      case D3D10_SB_OPCODE_DCL_OUTPUT_SGV:
      case D3D10_SB_OPCODE_DCL_OUTPUT_SIV: {
         const UINT name = DECODE_D3D10_SB_NAME(pCode[i + size - 1]);
         if (name == D3D10_SB_NAME_CLIP_DISTANCE || name == D3D10_SB_NAME_CULL_DISTANCE ||
             name == D3D10_SB_NAME_SAMPLE_INDEX)
            return true;
         if (opcode != D3D10_SB_OPCODE_DCL_INPUT_PS_SIV)
            break;
      }
         FALLTHROUGH;
      case D3D10_SB_OPCODE_DCL_INPUT_PS:
         switch (DECODE_D3D10_SB_INPUT_INTERPOLATION_MODE(token)) {
         case D3D10_SB_INTERPOLATION_LINEAR_CENTROID:
         case D3D10_SB_INTERPOLATION_LINEAR_NOPERSPECTIVE_CENTROID:
         case D3D10_SB_INTERPOLATION_LINEAR_SAMPLE:
         case D3D10_SB_INTERPOLATION_LINEAR_NOPERSPECTIVE_SAMPLE:
            return true;
         default:
            break;
         }
         break;
      case D3D10_SB_OPCODE_DCL_INPUT:
      case D3D10_SB_OPCODE_DCL_OUTPUT:
         if (size > 1) {
            const UINT type = DECODE_D3D10_SB_OPERAND_TYPE(pCode[i + 1]);
            if (type == D3D10_SB_OPERAND_TYPE_OUTPUT_COVERAGE_MASK ||
                type == D3D11_SB_OPERAND_TYPE_INPUT_COVERAGE_MASK)
               return true;
         }
         break;
      default:
         break;
      }
      i += size;
   }
   return false;
}


/*
 * ----------------------------------------------------------------------
 *
 * ShaderTranslateDxbc --
 *
 *    SUNXI_DXBC=spirv (DxbcNir.h): the NIR of a vertex, geometry or pixel
 *    shader made from its DXBC through dxbc-spirv and spirv_to_nir instead
 *    of ShaderTGSI.c and tgsi_to_nir, for a screen that takes NIR. The
 *    shader keeps its TGSI either way (output mapping, texture units, the
 *    shader without code); pShader->dxbc_nir is what CreateShaderState
 *    then hands the driver. A shader the path does not take stays on the
 *    TGSI path, with one trace line. so: the stream output with D3D output
 *    registers, NULL if none.
 *
 * ----------------------------------------------------------------------
 */

static void
ShaderTranslateDxbc(Device *pDevice,
                    Shader *pShader,
                    mesa_shader_stage stage,
                    const UINT *pCode,
                    const ShaderSignatures *pSigs,
                    const struct pipe_stream_output_info *so)
{
   struct pipe_screen *screen = pDevice->pipe->screen;

   pShader->dxbc_nir = NULL;
   ShaderParseDeclarations(pShader, pCode);
   pShader->position_reg = -1;
   if (pSigs && pSigs->stride) {
      const unsigned char *entry = (const unsigned char *)pSigs->outputs;
      for (UINT i = 0; entry && i < pSigs->num_outputs; i++, entry += pSigs->stride) {
         const D3D10DDIARG_SIGNATURE_ENTRY *e = (const D3D10DDIARG_SIGNATURE_ENTRY *)entry;
         if ((unsigned)e->SystemValue == 1u /* D3D10_SB_NAME_POSITION */)
            pShader->position_reg = (int)e->Register;
      }
   }
   memset(&pShader->bindings, 0, sizeof pShader->bindings);
   memset(pShader->tes_variants, 0, sizeof pShader->tes_variants);

   /* Without TGSI (feature level 11_0: hull, domain, compute shaders, and
    * shader model 5 code the TGSI path cannot take) this is the only path. */
   const bool no_tgsi = !pShader->state.tokens;
   /* A stage the driver also takes as TGSI stays on the TGSI path, unless
    * there is none (the compute stage of the PowerVR driver takes TGSI too:
    * until 1.0.0.185 compute shaders were refused here without a word). */
   /* With only the feature level 11_0 switch (SunxiFl11Wanted, no
    * dxbcspirv) the DXBC -> SPIR-V path takes just the code the TGSI path
    * cannot (no_tgsi); a device at level 11_0 exists only with one of the
    * two switches. TGSI that tgsi_to_nir cannot translate goes this way too
    * (a switch statement: up to 1.0.0.738 the creation of every shader model 4
    * shader with one failed). */
   char tgsi_why[160];
   const bool tgsi_bad = !no_tgsi && pCode &&
      !(screen->shader_caps[stage].supported_irs & (1 << PIPE_SHADER_IR_TGSI)) &&
      tgsi_get_processor_type(pShader->state.tokens) == (unsigned)stage &&
      (SunxiTgsiLacks(pCode) ||
       !tgsi_to_nir_supported(pShader->state.tokens, tgsi_why, sizeof tgsi_why));
   if (!pCode || !(dxbc_nir_enabled() || (no_tgsi && pDevice->level11) || tgsi_bad) ||
       (!no_tgsi && (screen->shader_caps[stage].supported_irs & (1 << PIPE_SHADER_IR_TGSI))))
      return;
   if (no_tgsi ? !pDevice->level11 ||
                 (stage == MESA_SHADER_GEOMETRY && (((pCode[0] >> 16) & 0xffffu) != 2u))
               : tgsi_get_processor_type(pShader->state.tokens) != (unsigned)stage)
      return;

   std::vector<dxbc_nir_signature_entry> inputs, outputs, patches;
   struct dxbc_nir_input in = {};
   in.code = pCode;
   if (pSigs && pSigs->stride) {
      const struct {
         const void *entries;
         UINT count;
         std::vector<dxbc_nir_signature_entry> *out;
      } lists[3] = {
         { pSigs->inputs, pSigs->num_inputs, &inputs },
         { pSigs->outputs, pSigs->num_outputs, &outputs },
         { pSigs->patches, pSigs->num_patches, &patches },
      };
      for (const auto &list : lists) {
         const unsigned char *entry = (const unsigned char *)list.entries;
         for (UINT i = 0; entry && i < list.count; i++, entry += pSigs->stride) {
            /* D3D10DDIARG_SIGNATURE_ENTRY, or the start of a D3D11.1 one */
            const D3D10DDIARG_SIGNATURE_ENTRY *e = (const D3D10DDIARG_SIGNATURE_ENTRY *)entry;
            dxbc_nir_signature_entry d;
            d.system_value = (uint32_t)e->SystemValue;
            d.reg = e->Register;
            d.mask = e->Mask;
            list.out->push_back(d);
         }
      }
      in.have_signatures = true;
      in.inputs = inputs.data();
      in.num_inputs = (unsigned)inputs.size();
      in.outputs = outputs.data();
      in.num_outputs = (unsigned)outputs.size();
      in.patch_constants = patches.data();
      in.num_patch_constants = (unsigned)patches.size();
   }
   in.tex_slot_count = pShader->tex_slots.count;
   in.tex_slot_view = pShader->tex_slots.view;
   in.tex_slot_sampler = pShader->tex_slots.sampler;
   in.stream_output = so;
   in.options = screen->nir_options[stage];
   if (pDevice->level11) {
      /* Unordered access views and raw / structured buffers. Without TGSI
       * the translation also pairs textures with samplers. */
      in.max_images = MIN2(screen->shader_caps[stage].max_shader_images, (unsigned)SUNXI_MAX_UAVS);
      in.max_ssbos = screen->shader_caps[stage].max_shader_buffers;
      in.max_threads_per_group = screen->compute_caps.max_threads_per_block;
      in.bindings = &pShader->bindings;
   }

   char why[160];
   pShader->dxbc_nir = dxbc_nir_translate(&in, why, sizeof why);
   if (!pShader->dxbc_nir) {
      memset(&pShader->bindings, 0, sizeof pShader->bindings);
      sunxi_trace_printf("SUNXI_UMD: %s shader %s, DXBC -> SPIR-V failed: %s\n",
                         _mesa_shader_stage_to_abbrev(stage),
                         no_tgsi ? "refused" : "on the TGSI path", why);
   } else {
      if (no_tgsi) {
         /* The texture units the translation picked (Shader_tex_slots). */
         struct Shader_tex_slots *t = &pShader->tex_slots;
         memset(t, 0, sizeof *t);
         t->count = MIN2(pShader->bindings.tex_count, (unsigned)SHADER_MAX_TEX_SLOTS);
         memcpy(t->view, pShader->bindings.tex_view, t->count);
         memcpy(t->sampler, pShader->bindings.tex_sampler, t->count);
      }
      /* Once per process and stage: which path the shaders of this process take. */
      static volatile LONG s_said[MESA_SHADER_STAGES];
      if (stage < MESA_SHADER_STAGES && InterlockedIncrement(&s_said[stage]) == 1)
         sunxi_trace_printf("SUNXI_UMD[pid=%lu]: %s shaders from DXBC via SPIR-V (SUNXI_DXBC=spirv)\n",
                            GetCurrentProcessId(), _mesa_shader_stage_to_abbrev(stage));
   }
}


/*
 * Feature level 11_0: shader model 5 code that uses what ShaderTGSI.c does
 * not know (an opcode after those of shader model 4.1: UAVs, raw and
 * structured buffers, shared memory, the new arithmetic). Such code goes to
 * the DXBC -> SPIR-V path only; ShaderParse.c is never shown it.
 */
static bool
SunxiNeedsSm5(const Device *pDevice, const UINT *pCode)
{
   /* level11 implies dxbcspirv or the fl11 switch (SunxiLevel11Supported). */
   if (!pDevice->level11 || !pCode ||
       DECODE_D3D10_SB_TOKENIZED_PROGRAM_MAJOR_VERSION(pCode[0]) < 5)
      return false;
   const UINT length = pCode[1];
   for (UINT i = 2; i < length;) {
      const UINT token = pCode[i];
      const UINT opcode = DECODE_D3D10_SB_OPCODE_TYPE(token);
      UINT size = DECODE_D3D10_SB_TOKENIZED_INSTRUCTION_LENGTH(token);
      if (opcode == D3D10_SB_OPCODE_CUSTOMDATA)
         size = i + 1 < length ? pCode[i + 1] : 0;
      if (opcode > D3D10_1_SB_OPCODE_SAMPLE_INFO)
         return true;
      if (!size)
         return true;   /* malformed: not for the TGSI parser */
      i += size;
   }
   return false;
}


/*
 * ----------------------------------------------------------------------
 *
 * Feature level 11_0: hull, domain and compute shaders --
 *
 *    The DXBC -> SPIR-V path only. A hull shader is the driver's TCS; a
 *    domain shader gets a driver TES per hull shader tessellator state it
 *    is bound with (SunxiTesVariant); a compute shader is the driver's
 *    compute state. A shader the path does not take is refused
 *    (E_INVALIDARG), one the driver does not make E_OUTOFMEMORY.
 *
 * ----------------------------------------------------------------------
 */

void
CreateShaderSm5(D3D10DDI_HDEVICE hDevice,
                const UINT *pCode,
                D3D10DDI_HSHADER hShader,
                mesa_shader_stage stage,
                const ShaderSignatures *pSigs)
{
   Device *pDevice = CastDevice(hDevice);
   Shader *pShader = CastShader(hShader);

   /* The runtime does not zero the private memory. */
   memset(pShader, 0, sizeof *pShader);
   pShader->type = stage;
   pShader->output_resolved = true;
   if (!pDevice->level11 || !pCode) {
      SetError(hDevice, E_INVALIDARG);
      return;
   }
   ShaderTranslateDxbc(pDevice, pShader, stage, pCode, pSigs, NULL);
   if (!pShader->dxbc_nir) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: %s shader refused (no DXBC -> SPIR-V translation)\n",
                         GetCurrentProcessId(), _mesa_shader_stage_to_abbrev(stage));
      SetError(hDevice, E_INVALIDARG);
      return;
   }
   if (stage == MESA_SHADER_TESS_EVAL)
      return;   /* driver states per hull shader, SunxiTesVariant */
   pShader->handle = CreateShaderState(pDevice, stage, &pShader->state, false, pShader->dxbc_nir);
   if (!pShader->handle) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: the driver refused a %s shader\n",
                         GetCurrentProcessId(), _mesa_shader_stage_to_abbrev(stage));
      ralloc_free(pShader->dxbc_nir);
      pShader->dxbc_nir = NULL;
      SetError(hDevice, E_OUTOFMEMORY);
   }
}


/* The tessellator state a domain shader variant is made for. */
static uint32_t
SunxiTessKey(const nir_shader *hs)
{
   const struct shader_info *i = &hs->info;
   return 1u | ((uint32_t)i->tess._primitive_mode << 1) | ((uint32_t)i->tess.spacing << 4) |
          ((uint32_t)i->tess.ccw << 7) | ((uint32_t)i->tess.point_mode << 8) |
          ((uint32_t)i->tess.tcs_vertices_out << 9);
}


/* The driver TES of domain shader ds for hull shader hs, made on first use. */
static void *
SunxiTesVariant(Device *pDevice, Shader *ds, const Shader *hs)
{
   struct pipe_context *pipe = pDevice->pipe;
   if (!ds->dxbc_nir || !hs->dxbc_nir || !pipe->create_tes_state)
      return NULL;
   const uint32_t key = SunxiTessKey(hs->dxbc_nir);
   unsigned slot = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(ds->tes_variants); i++) {
      if (ds->tes_variants[i].key == key)
         return ds->tes_variants[i].handle;
      if (!ds->tes_variants[i].key && ds->tes_variants[slot].key)
         slot = i;
   }
   /* All taken: the first one goes. */
   if (ds->tes_variants[slot].key) {
      if (pDevice->bound_tes == ds->tes_variants[slot].handle) {
         pipe->bind_tes_state(pipe, NULL);
         pDevice->bound_tes = NULL;
      }
      if (ds->tes_variants[slot].handle)
         pipe->delete_tes_state(pipe, ds->tes_variants[slot].handle);
      ds->tes_variants[slot].key = 0;
      ds->tes_variants[slot].handle = NULL;
   }
   nir_shader *nir = nir_shader_clone(NULL, ds->dxbc_nir);
   if (!nir)
      return NULL;
   dxbc_nir_merge_tess_info(nir, hs->dxbc_nir);
   struct pipe_shader_state state;
   memset(&state, 0, sizeof state);
   state.type = PIPE_SHADER_IR_NIR;
   state.ir.nir = nir;
   void *handle = pipe->create_tes_state(pipe, &state);
   if (handle) {
      ds->tes_variants[slot].key = key;
      ds->tes_variants[slot].handle = handle;
   }
   return handle;
}


/* Bind the driver TCS and TES of the bound hull and domain shaders: both or
 * neither (a draw of patches without them fails in the driver). */
static void
SunxiUpdateTess(Device *pDevice)
{
   struct pipe_context *pipe = pDevice->pipe;
   Shader *hs = pDevice->bound_hs, *ds = pDevice->bound_ds;
   void *tcs = NULL, *tes = NULL;
   if (hs && ds && hs->handle) {
      tes = SunxiTesVariant(pDevice, ds, hs);
      if (tes)
         tcs = hs->handle;
   }
   if (pipe->bind_tcs_state)
      pipe->bind_tcs_state(pipe, tcs);
   if (pipe->bind_tes_state)
      pipe->bind_tes_state(pipe, tes);
   pDevice->bound_tes = tes;
}


void
SetShaderSm5(D3D10DDI_HDEVICE hDevice, mesa_shader_stage stage, D3D10DDI_HSHADER hShader)
{
   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;
   Shader *pShader = CastShader(hShader);

   if (!pDevice->level11)
      return;
   /* A shader whose creation failed binds nothing. */
   if (pShader && !pShader->dxbc_nir)
      pShader = NULL;
   switch (stage) {
   case MESA_SHADER_TESS_CTRL:
      pDevice->bound_hs = pShader;
      SunxiUpdateTess(pDevice);
      break;
   case MESA_SHADER_TESS_EVAL:
      pDevice->bound_ds = pShader;
      SunxiUpdateTess(pDevice);
      break;
   case MESA_SHADER_COMPUTE:
      pDevice->bound_cs = pShader;
      if (pipe->bind_compute_state)
         pipe->bind_compute_state(pipe, pShader ? pShader->handle : NULL);
      break;
   default:
      return;
   }
   SetStageShader(pDevice, stage, pShader);
}


static void
DestroyShaderSm5(Device *pDevice, Shader *pShader)
{
   struct pipe_context *pipe = pDevice->pipe;

   switch (pShader->type) {
   case MESA_SHADER_TESS_CTRL:
      if (pDevice->bound_hs == pShader) {
         pDevice->bound_hs = NULL;
         SunxiUpdateTess(pDevice);
      }
      if (pShader->handle)
         pipe->delete_tcs_state(pipe, pShader->handle);
      break;
   case MESA_SHADER_TESS_EVAL:
      if (pDevice->bound_ds == pShader)
         pDevice->bound_ds = NULL;
      for (unsigned i = 0; i < ARRAY_SIZE(pShader->tes_variants); i++) {
         void *handle = pShader->tes_variants[i].handle;
         if (!handle)
            continue;
         if (pDevice->bound_tes == handle) {
            pipe->bind_tes_state(pipe, NULL);
            pipe->bind_tcs_state(pipe, NULL);
            pDevice->bound_tes = NULL;
         }
         pipe->delete_tes_state(pipe, handle);
      }
      break;
   case MESA_SHADER_COMPUTE:
      if (pDevice->bound_cs == pShader) {
         pDevice->bound_cs = NULL;
         pipe->bind_compute_state(pipe, NULL);
      }
      if (pShader->handle)
         pipe->delete_compute_state(pipe, pShader->handle);
      break;
   default:
      break;
   }
   pShader->handle = NULL;
   memset(pShader->tes_variants, 0, sizeof pShader->tes_variants);
   ralloc_free(pShader->dxbc_nir);
   pShader->dxbc_nir = NULL;
}


/*
 * The shader images and shader buffers of a stage (feature level 11_0),
 * as the bound shader reads them (Shader::bindings): image n is UAV u# n;
 * buffer k the raw / structured u# or t# of the shader's table. UAVs exist
 * in the pixel and compute stages; raw and structured shader resource views
 * in every stage that has shader buffers.
 */
void
BindStorage(Device *pDevice, mesa_shader_stage stage)
{
   struct pipe_context *pipe = pDevice->pipe;
   const struct pipe_shader_caps *caps = &pipe->screen->shader_caps[stage];
   const Shader *shader = pDevice->stage_shader[stage];
   UnorderedAccessView *const *uavs = stage == MESA_SHADER_COMPUTE ? pDevice->cs_uavs :
                                      stage == MESA_SHADER_FRAGMENT ? pDevice->ps_uavs : NULL;

   const unsigned num_images = MIN2(caps->max_shader_images, (unsigned)SUNXI_MAX_UAVS);
   if (num_images && pipe->set_shader_images) {
      struct pipe_image_view images[SUNXI_MAX_UAVS];
      memset(images, 0, sizeof images);
      for (unsigned u = 0; u < num_images; u++) {
         if (shader && uavs && (shader->bindings.images & (1u << u)) && uavs[u] &&
             uavs[u]->image.resource)
            images[u] = uavs[u]->image;
      }
      pipe->set_shader_images(pipe, stage, 0, num_images, 0, images);
   }

   const unsigned num_buffers = MIN2(caps->max_shader_buffers, (unsigned)DXBC_NIR_MAX_SSBOS);
   if (num_buffers && pipe->set_shader_buffers) {
      struct pipe_shader_buffer buffers[DXBC_NIR_MAX_SSBOS];
      memset(buffers, 0, sizeof buffers);
      unsigned writable = 0;
      for (unsigned k = 0; shader && k < shader->bindings.num_ssbos && k < num_buffers; k++) {
         const unsigned reg = shader->bindings.ssbo_reg[k];
         if (shader->bindings.ssbo_counter[k]) {
            if (uavs && reg < SUNXI_MAX_UAVS && uavs[reg] && uavs[reg]->counter) {
               buffers[k].buffer = uavs[reg]->counter;
               buffers[k].buffer_offset = 0;
               buffers[k].buffer_size = 4;
               writable |= 1u << k;
            }
         } else if (shader->bindings.ssbo_srv[k]) {
            const ShaderResourceView *srv = reg < PIPE_MAX_SHADER_SAMPLER_VIEWS ?
               pDevice->srv_bound[stage][reg] : NULL;
            if (srv && srv->shader_buffer && srv->owner_resource && srv->owner_resource->resource) {
               buffers[k].buffer = srv->owner_resource->resource;
               buffers[k].buffer_offset = srv->buffer_offset;
               buffers[k].buffer_size = srv->buffer_size;
            } else if (pDevice->nir_shaders) {
               buffers[k].buffer = SunxiZeroBuffer(pDevice);
               buffers[k].buffer_size = buffers[k].buffer ? kZeroBufferSize : 0;
            }
         } else if (uavs && reg < SUNXI_MAX_UAVS && uavs[reg] && uavs[reg]->buffer.buffer) {
            buffers[k] = uavs[reg]->buffer;
            writable |= 1u << k;
         }
      }
      pipe->set_shader_buffers(pipe, stage, 0, num_buffers, buffers, writable);
   }
}


void
SetShaderResourcesStage(mesa_shader_stage stage, D3D10DDI_HDEVICE hDevice, UINT Offset,
                        UINT NumViews, const D3D10DDI_HSHADERRESOURCEVIEW *phShaderResourceViews)
{
   SetShaderResources(stage, hDevice, Offset, NumViews, phShaderResourceViews);
}


void
SetSamplersStage(mesa_shader_stage stage, D3D10DDI_HDEVICE hDevice, UINT Offset,
                 UINT NumSamplers, const D3D10DDI_HSAMPLER *phSamplers)
{
   SetSamplers(stage, hDevice, Offset, NumSamplers, phSamplers);
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateVertexShader --
 *
 *    The CreateVertexShader function creates a vertex shader.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreateVertexShader(D3D10DDI_HDEVICE hDevice,                                  // IN
                   __in_ecount (pShaderCode[1]) const UINT *pCode,            // IN
                   D3D10DDI_HSHADER hShader,                                  // IN
                   D3D10DDI_HRTSHADER hRTShader,                              // IN
                   __in const D3D10DDIARG_STAGE_IO_SIGNATURES *pSignatures)   // IN
{
   LOG_ENTRYPOINT();

   const ShaderSignatures sigs = ShaderSignaturesD3D10(pSignatures);
   CreateVertexShaderSig(hDevice, pCode, hShader, &sigs);
}


void
CreateVertexShaderSig(D3D10DDI_HDEVICE hDevice,
                      const UINT *pCode,
                      D3D10DDI_HSHADER hShader,
                      const ShaderSignatures *pSigs)
{
   struct pipe_context *pipe = CastPipeContext(hDevice);
   Shader *pShader = CastShader(hShader);

   pShader->type = MESA_SHADER_VERTEX;
   static volatile LONG s_serial;
   pShader->serial = InterlockedIncrement(&s_serial);
   pShader->output_resolved = true;
   /* pCode[1] is the length in DWORDs; kept for the draw trace dump */
   pShader->sunxi_code = (unsigned *)malloc(pCode[1] * sizeof(unsigned));
   if (pShader->sunxi_code)
      memcpy(pShader->sunxi_code, pCode, pCode[1] * sizeof(unsigned));

   memset(&pShader->state, 0, sizeof pShader->state);
   memset(&pShader->tex_slots, 0, sizeof pShader->tex_slots);
   if (!SunxiNeedsSm5(CastDevice(hDevice), pCode))
      pShader->state.tokens = Shader_tgsi_translate(pCode, pShader->output_mapping, &pShader->tex_slots);
   ShaderTranslateDxbc(CastDevice(hDevice), pShader, MESA_SHADER_VERTEX, pCode, pSigs, NULL);

   pShader->handle = CreateShaderState(CastDevice(hDevice), MESA_SHADER_VERTEX, &pShader->state,
                                       false, pShader->dxbc_nir);
   if (!pShader->handle)
      SetError(hDevice, E_OUTOFMEMORY);
}


/*
 * The stream output of a geometry shader without code (or made from the
 * code of a vertex shader) is that of the vertex shader. A driver that takes
 * NIR has no such geometry shader: it gets a vertex shader that streams.
 */
static void *
StreamOutputVertexShader(Device *pDevice, Shader *gs, Shader *vs)
{
   for (unsigned i = 0; i < ARRAY_SIZE(gs->so_vs); i++)
      if (gs->so_vs[i].handle && gs->so_vs[i].vs_serial == vs->serial)
         return gs->so_vs[i].handle;

   struct pipe_shader_state state = vs->state;
   state.stream_output = gs->so_regs;
   void *handle = NULL;
   /* With both, the TGSI is the one that the shader could not be told in. */
   if (vs->state.tokens && !vs->dxbc_nir) {
      for (unsigned i = 0; i < state.stream_output.num_outputs; i++)
         state.stream_output.output[i].register_index =
            ShaderFindOutputMapping(vs, gs->so_regs.output[i].register_index);
      handle = CreateShaderState(pDevice, MESA_SHADER_VERTEX, &state);
   }
   if (!handle && vs->dxbc_nir) {
      nir_shader *nir = nir_shader_clone(NULL, vs->dxbc_nir);
      char why[160] = "out of memory";
      if (nir && dxbc_nir_set_stream_output(nir, &gs->so_regs, vs->position_reg, why, sizeof why))
         handle = CreateShaderState(pDevice, MESA_SHADER_VERTEX, &state, false, nir);
      else
         sunxi_trace_printf("SUNXI_UMD[pid=%lu]: stream output of a vertex shader failed: %s\n",
                            GetCurrentProcessId(), why);
      ralloc_free(nir);
   }
   if (!handle)
      return NULL;

   unsigned slot = 0;
   while (slot < ARRAY_SIZE(gs->so_vs) && gs->so_vs[slot].handle)
      slot++;
   if (slot == ARRAY_SIZE(gs->so_vs)) {
      slot = (unsigned)vs->serial % ARRAY_SIZE(gs->so_vs);
      DropStreamOutputVertexShader(pDevice, gs, slot);
   }
   gs->so_vs[slot].vs_serial = vs->serial;
   gs->so_vs[slot].handle = handle;
   return handle;
}


/* The vertex shader state for the bound shaders. */
void
BindVertexShader(Device *pDevice)
{
   Shader *vs = pDevice->bound_vs;
   void *state = vs && vs->handle ? vs->handle : pDevice->empty_vs;
   if (pDevice->nir_shaders && pDevice->bound_empty_gs && vs && vs->handle &&
       pDevice->bound_empty_gs->so_regs.num_outputs) {
      void *streaming = StreamOutputVertexShader(pDevice, pDevice->bound_empty_gs, vs);
      if (streaming)
         state = streaming;
   }
   if (pDevice->vs_current != state) {
      pDevice->pipe->bind_vs_state(pDevice->pipe, state);
      pDevice->vs_current = state;
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * VsSetShader --
 *
 *    The VsSetShader function sets the vertex shader code so that all
 *    of the subsequent drawing operations use that code.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
VsSetShader(D3D10DDI_HDEVICE hDevice,  // IN
            D3D10DDI_HSHADER hShader)  // IN
{
   LOG_ENTRYPOINT();

   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;
   Shader *pShader = CastShader(hShader);
   void *state = CastPipeShader(hShader);

   pDevice->bound_vs = pShader;
   if (!state) {
      state = pDevice->empty_vs;
   }

   pipe->bind_vs_state(pipe, state);
   pDevice->vs_current = state;
   SetStageShader(pDevice, MESA_SHADER_VERTEX, state != pDevice->empty_vs ? pShader : NULL);
}


/*
 * ----------------------------------------------------------------------
 *
 * VsSetShaderResources --
 *
 *    The VsSetShaderResources function sets resources for a
 *    vertex shader.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
VsSetShaderResources(D3D10DDI_HDEVICE hDevice,                                   // IN
                     UINT Offset,                                                // IN
                     UINT NumViews,                                              // IN
                     __in_ecount (NumViews)
                     const D3D10DDI_HSHADERRESOURCEVIEW *phShaderResourceViews)  // IN
{
   LOG_ENTRYPOINT();

   SetShaderResources(MESA_SHADER_VERTEX, hDevice, Offset, NumViews, phShaderResourceViews);

}


/*
 * ----------------------------------------------------------------------
 *
 * VsSetConstantBuffers --
 *
 *    The VsSetConstantBuffers function sets constant buffers
 *    for a vertex shader.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
VsSetConstantBuffers(D3D10DDI_HDEVICE hDevice,                                      // IN
                     UINT StartBuffer,                                              // IN
                     UINT NumBuffers,                                               // IN
                     __in_ecount (NumBuffers) const D3D10DDI_HRESOURCE *phBuffers)  // IN
{
   LOG_ENTRYPOINT();

   SetConstantBuffers(MESA_SHADER_VERTEX,
                      hDevice, StartBuffer, NumBuffers, phBuffers);
}


/*
 * ----------------------------------------------------------------------
 *
 * VsSetSamplers --
 *
 *    The VsSetSamplers function sets samplers for a vertex shader.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
VsSetSamplers(D3D10DDI_HDEVICE hDevice,                                       // IN
              UINT Offset,                                                    // IN
              UINT NumSamplers,                                               // IN
              __in_ecount (NumSamplers) const D3D10DDI_HSAMPLER *phSamplers)  // IN
{
   LOG_ENTRYPOINT();

   SetSamplers(MESA_SHADER_VERTEX, hDevice, Offset, NumSamplers, phSamplers);

}


/*
 * ----------------------------------------------------------------------
 *
 * CreateGeometryShader --
 *
 *    The CreateGeometryShader function creates a geometry shader.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreateGeometryShader(D3D10DDI_HDEVICE hDevice,                                // IN
                     __in_ecount (pShaderCode[1]) const UINT *pShaderCode,    // IN
                     D3D10DDI_HSHADER hShader,                                // IN
                     D3D10DDI_HRTSHADER hRTShader,                            // IN
                     __in const D3D10DDIARG_STAGE_IO_SIGNATURES *pSignatures) // IN
{
   LOG_ENTRYPOINT();

   const ShaderSignatures sigs = ShaderSignaturesD3D10(pSignatures);
   CreateGeometryShaderSig(hDevice, pShaderCode, hShader, &sigs);
}


void
CreateGeometryShaderSig(D3D10DDI_HDEVICE hDevice,
                        const UINT *pShaderCode,
                        D3D10DDI_HSHADER hShader,
                        const ShaderSignatures *pSigs)
{
   struct pipe_context *pipe = CastPipeContext(hDevice);
   Shader *pShader = CastShader(hShader);

   pShader->type = MESA_SHADER_GEOMETRY;
   memset(&pShader->so_regs, 0, sizeof pShader->so_regs);
   memset(pShader->so_vs, 0, sizeof pShader->so_vs);
   pShader->so_no_raster = false;
   pShader->output_resolved = true;

   memset(&pShader->state, 0, sizeof pShader->state);
   memset(&pShader->tex_slots, 0, sizeof pShader->tex_slots);
   if (!SunxiNeedsSm5(CastDevice(hDevice), pShaderCode))
      pShader->state.tokens = Shader_tgsi_translate(pShaderCode, pShader->output_mapping, &pShader->tex_slots);
   ShaderTranslateDxbc(CastDevice(hDevice), pShader, MESA_SHADER_GEOMETRY, pShaderCode, pSigs, NULL);

   pShader->handle = CreateShaderState(CastDevice(hDevice), MESA_SHADER_GEOMETRY, &pShader->state,
                                       false, pShader->dxbc_nir);
   if (!pShader->handle)
      SetError(hDevice, E_OUTOFMEMORY);
}


/*
 * ----------------------------------------------------------------------
 *
 * GsSetShader --
 *
 *    The GsSetShader function sets the geometry shader code so that
 *    all of the subsequent drawing operations use that code.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
GsSetShader(D3D10DDI_HDEVICE hDevice,  // IN
            D3D10DDI_HSHADER hShader)  // IN
{
   LOG_ENTRYPOINT();

   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = CastPipeContext(hDevice);
   void *state = CastPipeShader(hShader);
   Shader *pShader = CastShader(hShader);

   assert(pipe->bind_gs_state);

   const bool has_code = pShader && (pShader->state.tokens || pShader->dxbc_nir);
   if (pShader && !has_code) {
      pDevice->bound_empty_gs = pShader;
      if (pDevice->nir_shaders) {   /* BindVertexShader streams instead */
         pipe->bind_gs_state(pipe, NULL);
         pDevice->gs_current = NULL;
      }
   } else {
      pDevice->bound_empty_gs = NULL;
      pipe->bind_gs_state(pipe, state);
      pDevice->gs_current = state;
   }
   pDevice->bound_gs = pShader;
   BindRasterizerState(pDevice);
   SetStageShader(pDevice, MESA_SHADER_GEOMETRY, has_code ? pShader : NULL);
}


/*
 * ----------------------------------------------------------------------
 *
 * GsSetShaderResources --
 *
 *    The GsSetShaderResources function sets resources for a
 *    geometry shader.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
GsSetShaderResources(D3D10DDI_HDEVICE hDevice,                                   // IN
                     UINT Offset,                                                // IN
                     UINT NumViews,                                              // IN
                     __in_ecount (NumViews)
                     const D3D10DDI_HSHADERRESOURCEVIEW *phShaderResourceViews)  // IN
{
   LOG_ENTRYPOINT();

   SetShaderResources(MESA_SHADER_GEOMETRY, hDevice, Offset, NumViews, phShaderResourceViews);
}


/*
 * ----------------------------------------------------------------------
 *
 * GsSetConstantBuffers --
 *
 *    The GsSetConstantBuffers function sets constant buffers for
 *    a geometry shader.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
GsSetConstantBuffers(D3D10DDI_HDEVICE hDevice,                                      // IN
                     UINT StartBuffer,                                              // IN
                     UINT NumBuffers,                                               // IN
                     __in_ecount (NumBuffers) const D3D10DDI_HRESOURCE *phBuffers)  // IN
{
   LOG_ENTRYPOINT();

   SetConstantBuffers(MESA_SHADER_GEOMETRY,
                      hDevice, StartBuffer, NumBuffers, phBuffers);
}


/*
 * ----------------------------------------------------------------------
 *
 * GsSetSamplers --
 *
 *    The GsSetSamplers function sets samplers for a geometry shader.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
GsSetSamplers(D3D10DDI_HDEVICE hDevice,                                       // IN
              UINT Offset,                                                    // IN
              UINT NumSamplers,                                               // IN
              __in_ecount (NumSamplers) const D3D10DDI_HSAMPLER *phSamplers)  // IN
{
   LOG_ENTRYPOINT();

   SetSamplers(MESA_SHADER_GEOMETRY, hDevice, Offset, NumSamplers, phSamplers);
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateGeometryShaderWithStreamOutput --
 *
 *    The CalcPrivateGeometryShaderWithStreamOutput function determines
 *    the size of the user-mode display driver's private region of memory
 *    (that is, the size of internal driver structures, not the size of
 *    the resource video memory) for a geometry shader with stream output.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateGeometryShaderWithStreamOutput(
   D3D10DDI_HDEVICE hDevice,                                                                             // IN
   __in const D3D10DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pCreateGeometryShaderWithStreamOutput,   // IN
   __in const D3D10DDIARG_STAGE_IO_SIGNATURES *pSignatures)                                              // IN
{
   LOG_ENTRYPOINT();
   return sizeof(Shader);
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateGeometryShaderWithStreamOutput --
 *
 *    The CreateGeometryShaderWithStreamOutput function creates a
 *    geometry shader with stream output.
 *
 * ----------------------------------------------------------------------
 */

/*
 * The body of CreateGeometryShaderWithStreamOutput. pBufferStrides is NULL
 * for the D3D10 entry point (one stride for a single buffer, packed strides
 * otherwise, as before); the D3D11 entry point passes the stride of each
 * buffer (D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT::BufferStridesInBytes).
 * pSigs: the stage signatures, for the DXBC -> SPIR-V path.
 */
static void
CreateGeometryShaderWithStreamOutputCommon(
   D3D10DDI_HDEVICE hDevice,
   const UINT *pShaderCode,
   const D3D10DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *pDecl,
   UINT NumEntries,
   UINT StreamOutputStrideInBytes,
   const UINT *pBufferStrides,
   UINT NumStrides,
   D3D10DDI_HSHADER hShader,
   const ShaderSignatures *pSigs)
{
   struct pipe_context *pipe = CastPipeContext(hDevice);
   Shader *pShader = CastShader(hShader);
   int total_components[PIPE_MAX_SO_BUFFERS] = {0};
   unsigned num_holes = 0;
   bool all_slot_zero = true;
   unsigned d3d_register[PIPE_MAX_SO_OUTPUTS] = {0};   /* o# of each output, for the DXBC path */

   pShader->type = MESA_SHADER_GEOMETRY;
   pShader->dxbc_nir = NULL;
   pShader->num_res = 0;
   pShader->cb_mask = 0;
   pShader->compares = false;
   memset(pShader->so_vs, 0, sizeof pShader->so_vs);
   pShader->so_no_raster = false;

   memset(&pShader->state, 0, sizeof pShader->state);
   memset(&pShader->tex_slots, 0, sizeof pShader->tex_slots);
   const bool is_sm5 = pShaderCode && SunxiNeedsSm5(CastDevice(hDevice), pShaderCode);
   const bool is_gs_code = pShaderCode && (((pShaderCode[0] >> 16) & 0xffffu) == 2u /* D3D10_SB_GEOMETRY_SHADER */);
   if (pShaderCode && !is_sm5) {
      pShader->state.tokens = Shader_tgsi_translate(pShaderCode,
                                                    pShader->output_mapping,
                                                    &pShader->tex_slots);
      /* Stream output of a vertex shader's code (no geometry shader): a
       * driver that takes NIR cannot run vertex shader code as a geometry
       * shader. Take the path of a stream output without code instead,
       * which resolves the registers against the bound vertex shader. */
      if (pShader->state.tokens &&
          tgsi_get_processor_type(pShader->state.tokens) != MESA_SHADER_GEOMETRY &&
          !(pipe->screen->shader_caps[MESA_SHADER_GEOMETRY].supported_irs &
            (1 << PIPE_SHADER_IR_TGSI))) {
         ureg_free_tokens(pShader->state.tokens);
         pShader->state.tokens = NULL;
         memset(&pShader->tex_slots, 0, sizeof pShader->tex_slots);
      }
   }
   pShader->output_resolved = (pShader->state.tokens != NULL) || (is_sm5 && is_gs_code);

   for (unsigned i = 0; i < NumEntries; ++i) {
      CONST D3D10DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY* pOutputStreamDecl =
            &pDecl[i];
      BYTE RegisterMask = pOutputStreamDecl->RegisterMask;
      unsigned start_component = 0;
      unsigned num_components = 0;
      if (RegisterMask) {
         while ((RegisterMask & 1) == 0) {
            ++start_component;
            RegisterMask >>= 1;
         }
         while (RegisterMask) {
            ++num_components;
            RegisterMask >>= 1;
         }
         assert(start_component < 4);
         assert(1 <= num_components && num_components <= 4);
         LOG_UNSUPPORTED(((1 << num_components) - 1) << start_component !=
                         pOutputStreamDecl->RegisterMask);
      }

      if (pOutputStreamDecl->RegisterIndex == 0xffffffff) {
         ++num_holes;
      } else {
         unsigned idx = i - num_holes;
         pShader->state.stream_output.output[idx].start_component =
            start_component;
         pShader->state.stream_output.output[idx].num_components =
            num_components;
         pShader->state.stream_output.output[idx].output_buffer =
            pOutputStreamDecl->OutputSlot;
         pShader->state.stream_output.output[idx].register_index =
            ShaderFindOutputMapping(pShader, pOutputStreamDecl->RegisterIndex);
         if (idx < PIPE_MAX_SO_OUTPUTS)
            d3d_register[idx] = pOutputStreamDecl->RegisterIndex;
         pShader->state.stream_output.output[idx].dst_offset =
            total_components[pOutputStreamDecl->OutputSlot];
         if (pOutputStreamDecl->OutputSlot != 0)
            all_slot_zero = false;
      }
      total_components[pOutputStreamDecl->OutputSlot] += num_components;
   }
   pShader->state.stream_output.num_outputs = NumEntries - num_holes;
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; ++i) {
      /* stream_output.stride[i] is in dwords */
      if (pBufferStrides && i < NumStrides) {
         pShader->state.stream_output.stride[i] = pBufferStrides[i] / sizeof(float);
      } else if (all_slot_zero) {
         pShader->state.stream_output.stride[i] =
            StreamOutputStrideInBytes / sizeof(float);
      } else {
         pShader->state.stream_output.stride[i] = total_components[i];
      }
   }

   pShader->so_regs = pShader->state.stream_output;
   for (unsigned i = 0; i < pShader->so_regs.num_outputs && i < PIPE_MAX_SO_OUTPUTS; ++i)
      pShader->so_regs.output[i].register_index = d3d_register[i];

   if (!is_sm5 || is_gs_code) {
      struct pipe_stream_output_info so = pShader->state.stream_output;
      for (unsigned i = 0; i < so.num_outputs && i < PIPE_MAX_SO_OUTPUTS; ++i)
         so.output[i].register_index = d3d_register[i];
      ShaderTranslateDxbc(CastDevice(hDevice), pShader, MESA_SHADER_GEOMETRY, pShaderCode, pSigs,
                          so.num_outputs ? &so : NULL);
   }

   pShader->handle = CreateShaderState(CastDevice(hDevice), MESA_SHADER_GEOMETRY, &pShader->state,
                                       false, pShader->dxbc_nir);
   /* Without code there is no shader state to make (see GsSetShader). */
   if ((pShader->state.tokens || pShader->dxbc_nir) && !pShader->handle)
      SetError(hDevice, E_OUTOFMEMORY);
}


void APIENTRY
CreateGeometryShaderWithStreamOutput(
   D3D10DDI_HDEVICE hDevice,                                                                             // IN
   __in const D3D10DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pData,   // IN
   D3D10DDI_HSHADER hShader,                                                                             // IN
   D3D10DDI_HRTSHADER hRTShader,                                                                         // IN
   __in const D3D10DDIARG_STAGE_IO_SIGNATURES *pSignatures)                                              // IN
{
   LOG_ENTRYPOINT();

   const ShaderSignatures sigs = ShaderSignaturesD3D10(pSignatures);
   CreateGeometryShaderWithStreamOutputCommon(hDevice, pData->pShaderCode, pData->pOutputStreamDecl,
                                              pData->NumEntries, pData->StreamOutputStrideInBytes,
                                              NULL, 0, hShader, &sigs);
}


#if SUPPORT_D3D11
/*
 * The D3D11 form (D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT): each
 * declaration entry names a stream and every buffer has its own stride.
 * Feature levels 10_0 / 10_1 have stream 0 only and rasterize it; anything
 * else is refused (E_INVALIDARG), the shader left empty. pSigs: the stage
 * signatures, which only the DXBC -> SPIR-V path reads.
 */
void APIENTRY
CreateGeometryShaderWithStreamOutput11(
   D3D10DDI_HDEVICE hDevice,
   const D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pData,
   D3D10DDI_HSHADER hShader,
   D3D10DDI_HRTSHADER hRTShader,
   const ShaderSignatures *pSigs)
{
   LOG_ENTRYPOINT();

   Shader *pShader = CastShader(hShader);
   /* D3D11_SO_NO_RASTERIZED_STREAM: stream output only. */
   const bool no_raster = pData->RasterizedStream == ~0u;
   bool ok = (pData->RasterizedStream == 0 || no_raster) && pData->NumStrides <= PIPE_MAX_SO_BUFFERS &&
             pData->NumEntries <= PIPE_MAX_SO_OUTPUTS;
   for (UINT i = 0; ok && i < pData->NumEntries; ++i) {
      ok = pData->pOutputStreamDecl[i].Stream == 0 &&
           pData->pOutputStreamDecl[i].OutputSlot < PIPE_MAX_SO_BUFFERS;
   }
   if (!ok) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: GS stream output refused: rasterized stream %u, %u entries, %u strides\n",
                         GetCurrentProcessId(), pData->RasterizedStream, pData->NumEntries, pData->NumStrides);
      memset(pShader, 0, sizeof *pShader);
      SetError(hDevice, E_INVALIDARG);
      return;
   }
   D3D10DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *decl = NULL;
   if (pData->NumEntries) {
      decl = (D3D10DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *)
         calloc(pData->NumEntries, sizeof *decl);
      if (!decl) {
         memset(pShader, 0, sizeof *pShader);
         SetError(hDevice, E_OUTOFMEMORY);
         return;
      }
   }
   for (UINT i = 0; i < pData->NumEntries; ++i) {
      decl[i].OutputSlot = pData->pOutputStreamDecl[i].OutputSlot;
      decl[i].RegisterIndex = pData->pOutputStreamDecl[i].RegisterIndex;
      decl[i].RegisterMask = pData->pOutputStreamDecl[i].RegisterMask;
   }
   CreateGeometryShaderWithStreamOutputCommon(hDevice, pData->pShaderCode, decl, pData->NumEntries,
                                              pData->NumStrides ? pData->BufferStridesInBytes[0] : 0,
                                              pData->BufferStridesInBytes, pData->NumStrides, hShader,
                                              pSigs);
   pShader->so_no_raster = no_raster;
   free(decl);
}
#endif


/*
 * ----------------------------------------------------------------------
 *
 * SoSetTargets --
 *
 *    The SoSetTargets function sets stream output target resources.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
SoSetTargets(D3D10DDI_HDEVICE hDevice,                                     // IN
             UINT SOTargets,                                               // IN
             UINT ClearTargets,                                            // IN
             __in_ecount (SOTargets) const D3D10DDI_HRESOURCE *phResource, // IN
             __in_ecount (SOTargets) const UINT *pOffsets)                 // IN
{
   unsigned i;

   LOG_ENTRYPOINT();

   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;

   assert(SOTargets + ClearTargets <= PIPE_MAX_SO_BUFFERS);

   for (i = 0; i < SOTargets; ++i) {
      Resource *resource = CastResource(phResource[i]);
      struct pipe_resource *buffer = CastPipeResource(phResource[i]);
      struct pipe_stream_output_target *so_target =
         resource ? resource->so_target : NULL;

      if (buffer) {
         unsigned buffer_size = buffer->width0;

         if (!so_target ||
             so_target->buffer != buffer ||
             so_target->buffer_size != buffer_size) {
            if (so_target) {
               pipe_so_target_reference(&so_target, NULL);
            }
            so_target = pipe->create_stream_output_target(pipe, buffer,
                                                          0,/*buffer offset*/
                                                          buffer_size);
            resource->so_target = so_target;
         }
      }
      pDevice->so_targets[i] = so_target;
   }

   for (i = 0; i < ClearTargets; ++i) {
      pDevice->so_targets[SOTargets + i] = NULL;
   }

   if (!pipe->set_stream_output_targets) {
      LOG_UNSUPPORTED(pipe->set_stream_output_targets);
      return;
   }

   pipe->set_stream_output_targets(pipe, SOTargets, pDevice->so_targets,
                                   pOffsets, MESA_PRIM_UNKNOWN);
}


/*
 * ----------------------------------------------------------------------
 *
 * CreatePixelShader --
 *
 *    The CreatePixelShader function converts pixel shader code into a
 *    hardware-specific format and associates this code with a
 *    shader handle.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreatePixelShader(D3D10DDI_HDEVICE hDevice,                                // IN
                  __in_ecount (pShaderCode[1]) const UINT *pShaderCode,    // IN
                  D3D10DDI_HSHADER hShader,                                // IN
                  D3D10DDI_HRTSHADER hRTShader,                            // IN
                  __in const D3D10DDIARG_STAGE_IO_SIGNATURES *pSignatures) // IN
{
   LOG_ENTRYPOINT();

   const ShaderSignatures sigs = ShaderSignaturesD3D10(pSignatures);
   CreatePixelShaderSig(hDevice, pShaderCode, hShader, &sigs);
}


void
CreatePixelShaderSig(D3D10DDI_HDEVICE hDevice,
                     const UINT *pShaderCode,
                     D3D10DDI_HSHADER hShader,
                     const ShaderSignatures *pSigs)
{
   struct pipe_context *pipe = CastPipeContext(hDevice);
   Shader *pShader = CastShader(hShader);

   pShader->type = MESA_SHADER_FRAGMENT;
   pShader->output_resolved = true;
   pShader->handle_dual = NULL;
   pShader->handle_alpha = NULL;
   pShader->alpha_key = 0;
   /* pShaderCode[1] is the length in DWORDs; kept for the draw trace dump */
   pShader->sunxi_code = (unsigned *)malloc(pShaderCode[1] * sizeof(unsigned));
   if (pShader->sunxi_code)
      memcpy(pShader->sunxi_code, pShaderCode, pShaderCode[1] * sizeof(unsigned));

   memset(&pShader->state, 0, sizeof pShader->state);
   memset(&pShader->tex_slots, 0, sizeof pShader->tex_slots);
   if (!SunxiNeedsSm5(CastDevice(hDevice), pShaderCode))
      pShader->state.tokens = Shader_tgsi_translate(pShaderCode,
                                                    pShader->output_mapping,
                                                    &pShader->tex_slots);
   ShaderTranslateDxbc(CastDevice(hDevice), pShader, MESA_SHADER_FRAGMENT, pShaderCode, pSigs, NULL);

   pShader->handle = CreateShaderState(CastDevice(hDevice), MESA_SHADER_FRAGMENT, &pShader->state,
                                       false, pShader->dxbc_nir);
   if (!pShader->handle)
      SetError(hDevice, E_OUTOFMEMORY);
}


/*
 * ----------------------------------------------------------------------
 *
 * PsSetShader --
 *
 *    The PsSetShader function sets a pixel shader to be used
 *    in all drawing operations.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
PsSetShader(D3D10DDI_HDEVICE hDevice,  // IN
            D3D10DDI_HSHADER hShader)  // IN
{
   LOG_ENTRYPOINT();

   Device *pDevice = CastDevice(hDevice);
   void *state = CastPipeShader(hShader);

   pDevice->sunxi_ps = state ? CastShader(hShader) : NULL;
   BindPixelShader(pDevice);
   SetStageShader(pDevice, MESA_SHADER_FRAGMENT, pDevice->sunxi_ps);
}


/*
 * Bind the pixel shader state that goes with the bound pixel shader and
 * blend state. A screen that takes NIR needs to be told in the shader that
 * its second colour output feeds a dual-source blend; that variant is made
 * the first time the shader is drawn with such a blend state. Called when
 * the pixel shader changes and before every draw.
 */
void
BindPixelShader(Device *pDevice)
{
   struct pipe_context *pipe = pDevice->pipe;
   Shader *ps = pDevice->sunxi_ps;
   void *state = ps && ps->handle ? ps->handle : pDevice->empty_fs;
   void *old = NULL;

   if (pDevice->nir_shaders && ps && ps->handle && (ps->state.tokens || ps->dxbc_nir)) {
      const bool dual = pDevice->sunxi_blend && util_blend_state_is_dual(&pDevice->sunxi_blend->sunxi_desc, 0);
      if (pDevice->alpha_targets) {
         /* One variant at a time: a shader hardly ever draws to several sets of A8 targets. */
         const unsigned key = pDevice->alpha_targets | (dual ? 0x100u : 0u);
         if (ps->alpha_key != key) {
            old = ps->handle_alpha;
            ps->handle_alpha = CreateShaderState(pDevice, MESA_SHADER_FRAGMENT, &ps->state, dual, ps->dxbc_nir,
                                                 pDevice->alpha_targets);
            ps->alpha_key = key;
         }
         if (ps->handle_alpha)
            state = ps->handle_alpha;
      } else if (dual) {
         if (!ps->handle_dual)
            ps->handle_dual = CreateShaderState(pDevice, MESA_SHADER_FRAGMENT, &ps->state, true,
                                                ps->dxbc_nir);
         if (ps->handle_dual)
            state = ps->handle_dual;
      }
   }

   if (state != pDevice->fs_current || old) {
      pipe->bind_fs_state(pipe, state);
      pDevice->fs_current = state;
   }
   if (old)
      pipe->delete_fs_state(pipe, old);
}


/*
 * ----------------------------------------------------------------------
 *
 * PsSetShaderResources --
 *
 *    The PsSetShaderResources function sets resources for a pixel shader.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
PsSetShaderResources(D3D10DDI_HDEVICE hDevice,                                   // IN
                     UINT Offset,                                                // IN
                     UINT NumViews,                                              // IN
                     __in_ecount (NumViews)
                     const D3D10DDI_HSHADERRESOURCEVIEW *phShaderResourceViews)  // IN
{
   LOG_ENTRYPOINT();

   SetShaderResources(MESA_SHADER_FRAGMENT, hDevice, Offset, NumViews, phShaderResourceViews);
}


/*
 * ----------------------------------------------------------------------
 *
 * PsSetConstantBuffers --
 *
 *    The PsSetConstantBuffers function sets constant buffers for
 *    a pixel shader.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
PsSetConstantBuffers(D3D10DDI_HDEVICE hDevice,                                      // IN
                     UINT StartBuffer,                                              // IN
                     UINT NumBuffers,                                               // IN
                     __in_ecount (NumBuffers) const D3D10DDI_HRESOURCE *phBuffers)  // IN
{
   LOG_ENTRYPOINT();

   SetConstantBuffers(MESA_SHADER_FRAGMENT,
                      hDevice, StartBuffer, NumBuffers, phBuffers);
}

/*
 * ----------------------------------------------------------------------
 *
 * PsSetSamplers --
 *
 *    The PsSetSamplers function sets samplers for a pixel shader.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
PsSetSamplers(D3D10DDI_HDEVICE hDevice,                                       // IN
              UINT Offset,                                                    // IN
              UINT NumSamplers,                                               // IN
              __in_ecount (NumSamplers) const D3D10DDI_HSAMPLER *phSamplers)  // IN
{
   LOG_ENTRYPOINT();

   SetSamplers(MESA_SHADER_FRAGMENT, hDevice, Offset, NumSamplers, phSamplers);
}


/*
 * ----------------------------------------------------------------------
 *
 * ShaderResourceViewReadAfterWriteHazard --
 *
 *    The ShaderResourceViewReadAfterWriteHazard function informs
 *    the usermode display driver that the specified resource was
 *    used as an output from the graphics processing unit (GPU)
 *    and that the resource will be used as an input to the GPU.
 *    A shader resource view is also provided to indicate which
 *    view caused the hazard.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
ShaderResourceViewReadAfterWriteHazard(D3D10DDI_HDEVICE hDevice,                          // IN
                                       D3D10DDI_HSHADERRESOURCEVIEW hShaderResourceView,  // IN
                                       D3D10DDI_HRESOURCE hResource)                      // IN
{
   LOG_ENTRYPOINT();

   /* Not actually necessary */
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateShaderResourceViewSize --
 *
 *    The CalcPrivateShaderResourceViewSize function determines the size
 *    of the usermode display driver's private region of memory
 *    (that is, the size of internal driver structures, not the size of
 *    the resource video memory) for a shader resource view.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateShaderResourceViewSize(
   D3D10DDI_HDEVICE hDevice,                                                     // IN
   __in const D3D10DDIARG_CREATESHADERRESOURCEVIEW *pCreateSRView)   // IN
{
   return sizeof(ShaderResourceView);
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateShaderResourceViewSize1 --
 *
 *    The CalcPrivateShaderResourceViewSize1 function determines the size
 *    of the usermode display driver's private region of memory
 *    (that is, the size of internal driver structures, not the size of
 *    the resource video memory) for a shader resource view.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateShaderResourceViewSize1(
   D3D10DDI_HDEVICE hDevice,                                                     // IN
   __in const D3D10_1DDIARG_CREATESHADERRESOURCEVIEW *pCreateSRView)   // IN
{
   return sizeof(ShaderResourceView);
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateShaderResourceView --
 *
 *    The CreateShaderResourceView function creates a shader
 *    resource view.
 *
 * ----------------------------------------------------------------------
 */

/*
 * A depth image seen as the colour format of the same bits: the driver has
 * its own formats for the views of depth images. The value is in the red
 * channel, that of a stencil view in the green one. (Until 1.0.0.762 there
 * was no such view, and draws that sample one were dropped.)
 */
static void
SunxiDepthViewFormat(struct pipe_sampler_view *desc, const struct pipe_resource *resource, DXGI_FORMAT format)
{
   if (!resource || resource->target == PIPE_BUFFER || !util_format_is_depth_or_stencil(resource->format))
      return;
   const bool stencil = format == DXGI_FORMAT_X24_TYPELESS_G8_UINT || format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT;
   switch (resource->format) {
   case PIPE_FORMAT_Z16_UNORM:
   case PIPE_FORMAT_Z32_FLOAT:
      desc->format = resource->format;
      break;
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
      desc->format = stencil ? PIPE_FORMAT_X24S8_UINT : PIPE_FORMAT_Z24X8_UNORM;
      break;
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
      desc->format = stencil ? PIPE_FORMAT_X32_S8X24_UINT : PIPE_FORMAT_Z32_FLOAT;
      break;
   default:
      return;
   }
   desc->swizzle_r = stencil ? PIPE_SWIZZLE_0 : PIPE_SWIZZLE_X;
   desc->swizzle_g = stencil ? PIPE_SWIZZLE_X : PIPE_SWIZZLE_0;
   desc->swizzle_b = PIPE_SWIZZLE_0;
   desc->swizzle_a = PIPE_SWIZZLE_1;
}


/*
 * An A8_UNORM view of a resource the screen stores as R8_UNORM (no A8 on
 * it, see CreateResource): sample the red channel as alpha.
 */
static void
SunxiAlphaViewFormat(struct pipe_sampler_view *desc, const struct pipe_resource *resource)
{
   if (desc->format == PIPE_FORMAT_A8_UNORM && resource &&
       resource->format == PIPE_FORMAT_R8_UNORM) {
      desc->format = PIPE_FORMAT_R8_UNORM;
      desc->swizzle_r = PIPE_SWIZZLE_0;
      desc->swizzle_g = PIPE_SWIZZLE_0;
      desc->swizzle_b = PIPE_SWIZZLE_0;
      desc->swizzle_a = PIPE_SWIZZLE_X;
   }
}


void APIENTRY
CreateShaderResourceView(
   D3D10DDI_HDEVICE hDevice,                                                     // IN
   __in const D3D10DDIARG_CREATESHADERRESOURCEVIEW *pCreateSRView,   // IN
   D3D10DDI_HSHADERRESOURCEVIEW hShaderResourceView,                             // IN
   D3D10DDI_HRTSHADERRESOURCEVIEW hRTShaderResourceView)                         // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   ShaderResourceView *pSRView = CastShaderResourceView(hShaderResourceView);
   struct pipe_resource *resource;
   enum pipe_format format;

   struct pipe_sampler_view desc;
   memset(&desc, 0, sizeof desc);
   pSRView->owner_resource = CastResource(pCreateSRView->hDrvResource);
   pSRView->nv12_slice = 0;
   resource = CastPipeResource(pCreateSRView->hDrvResource);
   format = FormatTranslate(pCreateSRView->Format, false);
   /* A BCn texture kept decoded (Resource.cpp SunxiBc*): the decoded format. */
   if (pSRView->owner_resource && pSRView->owner_resource->bc)
      format = SunxiBcViewFormat(pipe, pSRView->owner_resource, format);
   /* NV12: an R8_UNORM view is the luma plane, an R8G8_UNORM view the
    * chroma plane (the D3D11 convention for planar formats); P010: R16_UNORM
    * and R16G16_UNORM. */
   if (pSRView->owner_resource && pSRView->owner_resource->nv12) {
      const bool p010 = pSRView->owner_resource->nv12_bpc == 2u;
      const DXGI_FORMAT lumaFmt = p010 ? DXGI_FORMAT_R16_UNORM : DXGI_FORMAT_R8_UNORM;
      const DXGI_FORMAT chromaFmt = p010 ? DXGI_FORMAT_R16G16_UNORM : DXGI_FORMAT_R8G8_UNORM;
      const unsigned plane = pCreateSRView->Format == chromaFmt ? 1u : 0u;
      const unsigned slice = pCreateSRView->ResourceDimension == D3D10DDIRESOURCE_TEXTURE2D ?
                             pCreateSRView->Tex2D.FirstArraySlice : 0u;
      struct pipe_resource *view = SunxiNv12Plane(pSRView->owner_resource, slice, plane);
      if (!view || (pCreateSRView->Format != lumaFmt && pCreateSRView->Format != chromaFmt)) {
         memset(pSRView, 0, sizeof *pSRView);
         SetError(hDevice, E_INVALIDARG);
         return;
      }
      resource = view;
      pSRView->nv12_slice = slice;
   }

   u_sampler_view_default_template(&desc,
                                   resource,
                                   format);
   if (FormatViewOpaque(pCreateSRView->Format))
      desc.swizzle_a = PIPE_SWIZZLE_1;
   SunxiAlphaViewFormat(&desc, resource);
   SunxiDepthViewFormat(&desc, resource, pCreateSRView->Format);

   switch (pCreateSRView->ResourceDimension) {
   case D3D10DDIRESOURCE_BUFFER: {
         const struct util_format_description *fdesc = util_format_description(format);
         desc.u.buf.offset = pCreateSRView->Buffer.FirstElement *
                             (fdesc->block.bits / 8) * fdesc->block.width;
         desc.u.buf.size = pCreateSRView->Buffer.NumElements *
                             (fdesc->block.bits / 8) * fdesc->block.width;
         SunxiDrawLog("CreateSRV buf res=%p dxgi=%u pipefmt=%u first=%u num=%u off=%u size=%u\n", (void *)resource, (unsigned)pCreateSRView->Format, (unsigned)format, pCreateSRView->Buffer.FirstElement, pCreateSRView->Buffer.NumElements, desc.u.buf.offset, desc.u.buf.size);
      }
      break;
   case D3D10DDIRESOURCE_TEXTURE1D:
      desc.u.tex.first_level = pCreateSRView->Tex1D.MostDetailedMip;
      desc.u.tex.last_level = pCreateSRView->Tex1D.MipLevels - 1 + desc.u.tex.first_level;
      desc.u.tex.first_layer = pCreateSRView->Tex1D.FirstArraySlice;
      desc.u.tex.last_layer = pCreateSRView->Tex1D.ArraySize - 1 + desc.u.tex.first_layer;
      assert(pCreateSRView->Tex1D.MipLevels != 0 && pCreateSRView->Tex1D.MipLevels != (UINT)-1);
      assert(pCreateSRView->Tex1D.ArraySize != 0 && pCreateSRView->Tex1D.ArraySize != (UINT)-1);
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      desc.u.tex.first_level = pCreateSRView->Tex2D.MostDetailedMip;
      desc.u.tex.last_level = pCreateSRView->Tex2D.MipLevels - 1 + desc.u.tex.first_level;
      desc.u.tex.first_layer = pCreateSRView->Tex2D.FirstArraySlice;
      desc.u.tex.last_layer = pCreateSRView->Tex2D.ArraySize - 1 + desc.u.tex.first_layer;
      assert(pCreateSRView->Tex2D.MipLevels != 0 && pCreateSRView->Tex2D.MipLevels != (UINT)-1);
      assert(pCreateSRView->Tex2D.ArraySize != 0 && pCreateSRView->Tex2D.ArraySize != (UINT)-1);
      break;
   case D3D10DDIRESOURCE_TEXTURE3D:
      desc.u.tex.first_level = pCreateSRView->Tex3D.MostDetailedMip;
      desc.u.tex.last_level = pCreateSRView->Tex3D.MipLevels - 1 + desc.u.tex.first_level;
      /* layer info filled in by default_template */
      assert(pCreateSRView->Tex3D.MipLevels != 0 && pCreateSRView->Tex3D.MipLevels != (UINT)-1);
      break;
   case D3D10DDIRESOURCE_TEXTURECUBE:
      desc.u.tex.first_level = pCreateSRView->TexCube.MostDetailedMip;
      desc.u.tex.last_level = pCreateSRView->TexCube.MipLevels - 1 + desc.u.tex.first_level;
      /* layer info filled in by default_template */
      assert(pCreateSRView->TexCube.MipLevels != 0 && pCreateSRView->TexCube.MipLevels != (UINT)-1);
      break;
   default:
      assert(0);
      return;
   }

   /* The plane of one slice is a texture of its own. */
   if (pSRView->owner_resource && pSRView->owner_resource->nv12)
      desc.u.tex.first_layer = desc.u.tex.last_layer = 0;
   pSRView->handle = pipe->create_sampler_view(pipe, resource, &desc);
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateShaderResourceView1 --
 *
 *    The CreateShaderResourceView1 function creates a shader
 *    resource view.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreateShaderResourceView1(
   D3D10DDI_HDEVICE hDevice,                                                     // IN
   __in const D3D10_1DDIARG_CREATESHADERRESOURCEVIEW *pCreateSRView,   // IN
   D3D10DDI_HSHADERRESOURCEVIEW hShaderResourceView,                             // IN
   D3D10DDI_HRTSHADERRESOURCEVIEW hRTShaderResourceView)                         // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   ShaderResourceView *pSRView = CastShaderResourceView(hShaderResourceView);
   struct pipe_resource *resource;
   enum pipe_format format;

   struct pipe_sampler_view desc;
   memset(&desc, 0, sizeof desc);
   pSRView->owner_resource = CastResource(pCreateSRView->hDrvResource);
   pSRView->nv12_slice = 0;
   resource = CastPipeResource(pCreateSRView->hDrvResource);
   format = FormatTranslate(pCreateSRView->Format, false);
   /* A BCn texture kept decoded (Resource.cpp SunxiBc*): the decoded format. */
   if (pSRView->owner_resource && pSRView->owner_resource->bc)
      format = SunxiBcViewFormat(pipe, pSRView->owner_resource, format);
   /* NV12: an R8_UNORM view is the luma plane, an R8G8_UNORM view the
    * chroma plane (the D3D11 convention for planar formats); P010: R16_UNORM
    * and R16G16_UNORM. */
   if (pSRView->owner_resource && pSRView->owner_resource->nv12) {
      const bool p010 = pSRView->owner_resource->nv12_bpc == 2u;
      const DXGI_FORMAT lumaFmt = p010 ? DXGI_FORMAT_R16_UNORM : DXGI_FORMAT_R8_UNORM;
      const DXGI_FORMAT chromaFmt = p010 ? DXGI_FORMAT_R16G16_UNORM : DXGI_FORMAT_R8G8_UNORM;
      const unsigned plane = pCreateSRView->Format == chromaFmt ? 1u : 0u;
      const unsigned slice = pCreateSRView->ResourceDimension == D3D10DDIRESOURCE_TEXTURE2D ?
                             pCreateSRView->Tex2D.FirstArraySlice : 0u;
      struct pipe_resource *view = SunxiNv12Plane(pSRView->owner_resource, slice, plane);
      if (!view || (pCreateSRView->Format != lumaFmt && pCreateSRView->Format != chromaFmt)) {
         memset(pSRView, 0, sizeof *pSRView);
         SetError(hDevice, E_INVALIDARG);
         return;
      }
      resource = view;
      pSRView->nv12_slice = slice;
   }

   u_sampler_view_default_template(&desc,
                                   resource,
                                   format);
   if (FormatViewOpaque(pCreateSRView->Format))
      desc.swizzle_a = PIPE_SWIZZLE_1;
   SunxiAlphaViewFormat(&desc, resource);
   SunxiDepthViewFormat(&desc, resource, pCreateSRView->Format);

   switch (pCreateSRView->ResourceDimension) {
   case D3D10DDIRESOURCE_BUFFER: {
         const struct util_format_description *fdesc = util_format_description(format);
         desc.u.buf.offset = pCreateSRView->Buffer.FirstElement *
                             (fdesc->block.bits / 8) * fdesc->block.width;
         desc.u.buf.size = pCreateSRView->Buffer.NumElements *
                             (fdesc->block.bits / 8) * fdesc->block.width;
         SunxiDrawLog("CreateSRV buf res=%p dxgi=%u pipefmt=%u first=%u num=%u off=%u size=%u\n", (void *)resource, (unsigned)pCreateSRView->Format, (unsigned)format, pCreateSRView->Buffer.FirstElement, pCreateSRView->Buffer.NumElements, desc.u.buf.offset, desc.u.buf.size);
      }
      break;
   case D3D10DDIRESOURCE_TEXTURE1D:
      desc.u.tex.first_level = pCreateSRView->Tex1D.MostDetailedMip;
      desc.u.tex.last_level = pCreateSRView->Tex1D.MipLevels - 1 + desc.u.tex.first_level;
      desc.u.tex.first_layer = pCreateSRView->Tex1D.FirstArraySlice;
      desc.u.tex.last_layer = pCreateSRView->Tex1D.ArraySize - 1 + desc.u.tex.first_layer;
      assert(pCreateSRView->Tex1D.MipLevels != 0 && pCreateSRView->Tex1D.MipLevels != (UINT)-1);
      assert(pCreateSRView->Tex1D.ArraySize != 0 && pCreateSRView->Tex1D.ArraySize != (UINT)-1);
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      desc.u.tex.first_level = pCreateSRView->Tex2D.MostDetailedMip;
      desc.u.tex.last_level = pCreateSRView->Tex2D.MipLevels - 1 + desc.u.tex.first_level;
      desc.u.tex.first_layer = pCreateSRView->Tex2D.FirstArraySlice;
      desc.u.tex.last_layer = pCreateSRView->Tex2D.ArraySize - 1 + desc.u.tex.first_layer;
      assert(pCreateSRView->Tex2D.MipLevels != 0 && pCreateSRView->Tex2D.MipLevels != (UINT)-1);
      assert(pCreateSRView->Tex2D.ArraySize != 0 && pCreateSRView->Tex2D.ArraySize != (UINT)-1);
      break;
   case D3D10DDIRESOURCE_TEXTURE3D:
      desc.u.tex.first_level = pCreateSRView->Tex3D.MostDetailedMip;
      desc.u.tex.last_level = pCreateSRView->Tex3D.MipLevels - 1 + desc.u.tex.first_level;
      /* layer info filled in by default_template */
      assert(pCreateSRView->Tex3D.MipLevels != 0 && pCreateSRView->Tex3D.MipLevels != (UINT)-1);
      break;
   case D3D10DDIRESOURCE_TEXTURECUBE:
      desc.u.tex.first_level = pCreateSRView->TexCube.MostDetailedMip;
      desc.u.tex.last_level = pCreateSRView->TexCube.MipLevels - 1 + desc.u.tex.first_level;
      desc.u.tex.first_layer = pCreateSRView->TexCube.First2DArrayFace;
      desc.u.tex.last_layer = 6*pCreateSRView->TexCube.NumCubes - 1 +
                              pCreateSRView->TexCube.First2DArrayFace;
      assert(pCreateSRView->TexCube.MipLevels != 0 && pCreateSRView->TexCube.MipLevels != (UINT)-1);
      break;
   default:
      assert(0);
      return;
   }

   /* The plane of one slice is a texture of its own. */
   if (pSRView->owner_resource && pSRView->owner_resource->nv12)
      desc.u.tex.first_layer = desc.u.tex.last_layer = 0;
   pSRView->handle = pipe->create_sampler_view(pipe, resource, &desc);
}


/*
 * ----------------------------------------------------------------------
 *
 * DestroyShaderResourceView --
 *
 *    The DestroyShaderResourceView function destroys the specified
 *    shader resource view object. The shader resource view object
 *    can be destoyed only if it is not currently bound to a
 *    display device.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DestroyShaderResourceView(D3D10DDI_HDEVICE hDevice,                           // IN
                          D3D10DDI_HSHADERRESOURCEVIEW hShaderResourceView)   // IN
{
   LOG_ENTRYPOINT();

   ShaderResourceView *pSRView = CastShaderResourceView(hShaderResourceView);

   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;

   /* Never leave a dangling pointer for _RotateResourceIdentities. */
   for (unsigned s = 0; s < MESA_SHADER_STAGES; ++s) {
      for (unsigned i = 0; i < PIPE_MAX_SHADER_SAMPLER_VIEWS; ++i) {
         if (pDevice->srv_bound[s][i] == pSRView)
            pDevice->srv_bound[s][i] = NULL;
      }
   }
   pipe->sampler_view_release(pipe, pSRView->handle);
   pSRView->handle = NULL;
}


/*
 * ----------------------------------------------------------------------
 *
 * GenMips --
 *
 *    The GenMips function generates the lower MIP-map levels
 *    on the specified shader-resource view.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
GenMips(D3D10DDI_HDEVICE hDevice,                           // IN
        D3D10DDI_HSHADERRESOURCEVIEW hShaderResourceView)   // IN
{
   LOG_ENTRYPOINT();

   Device *pDevice = CastDevice(hDevice);
   if (!CheckPredicate(pDevice)) {
      return;
   }

   struct pipe_context *pipe = pDevice->pipe;
   if (CastShaderResourceView(hShaderResourceView))
      SunxiGdiTakeBack(pDevice, CastShaderResourceView(hShaderResourceView)->owner_resource);
   SunxiSrvFollowResource(pDevice, CastShaderResourceView(hShaderResourceView));
   struct pipe_sampler_view *sampler_view = CastPipeShaderResourceView(hShaderResourceView);

   util_gen_mipmap(pipe,
                   sampler_view->texture,
                   sampler_view->format,
                   sampler_view->u.tex.first_level,
                   sampler_view->u.tex.last_level,
                   sampler_view->u.tex.first_layer,
                   sampler_view->u.tex.last_layer,
                   PIPE_TEX_FILTER_LINEAR);
}


unsigned
ShaderFindOutputMapping(Shader *shader, unsigned registerIndex)
{
   if (!shader || !shader->state.tokens)
      return registerIndex;

   for (unsigned i = 0; i < PIPE_MAX_SHADER_OUTPUTS; ++i) {
      if (shader->output_mapping[i] == registerIndex)
         return i;
   }
   return registerIndex;
}
