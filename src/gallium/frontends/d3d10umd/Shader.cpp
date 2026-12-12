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
#include "Resource.h"
#include "State.h"
#include "Query.h"

#include "Debug.h"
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
 * of the draw is. The PowerVR compiler has only the vertex id that includes
 * them. The two are the same for a draw that starts at vertex 0 with base
 * vertex 0, which is what the shaders that use the id (full screen
 * triangles) are drawn with.
 * TODO: rebase the vertex buffers of any other draw of such a shader.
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


void *
CreateShaderState(Device *pDevice,
                  mesa_shader_stage processor,
                  const struct pipe_shader_state *state,
                  bool dual_source)
{
   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_shader_state create = *state;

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
      struct pipe_sampler_view *sampler_view = srv ? srv->handle : NULL;
      SunxiDrawLog("SetSRV stage=%u slot=%u view=%p res=%p\n", (unsigned)shader_type, Offset + i,
                   (void *)sampler_view, sampler_view ? (void *)sampler_view->texture : NULL);
      if (srv && srv->owner_resource && pDevice->has_wddm_context &&
          srv->owner_resource->wddm_opened && srv->owner_resource->hAllocation) {
         SunxiWddmSyncResourceFromAlloc(pDevice, srv->owner_resource);
         srv->owner_resource->wddm_refresh_serial = pDevice->present_serial + 1;
      }
      if (Offset + i < PIPE_MAX_SHADER_SAMPLER_VIEWS) {
         sampler_views[Offset + i] = sampler_view;
         pDevice->srv_owner[shader_type][Offset + i] = srv ? srv->owner_resource : NULL;
         pDevice->srv_bound[shader_type][Offset + i] = srv;
      } else {
         if (sampler_view) {
            LOG_UNSUPPORTED(true);
            break;
         }
      }
   }

   BindShaderResources(pDevice, shader_type);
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
   if (!pDevice || !v || !v->handle || !v->owner_resource || !v->owner_resource->resource ||
       v->handle->texture == v->owner_resource->resource)
      return;

   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_sampler_view *old = v->handle;
   struct pipe_sampler_view templ = *old;
   struct pipe_sampler_view *fresh = pipe->create_sampler_view(pipe, v->owner_resource->resource, &templ);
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
   if (!shader || !shader->tex_slots.count) {
      pipe->set_sampler_views(pipe, shader_type, 0, count, 0, pDevice->sampler_views[shader_type]);
      return;
   }
   struct pipe_sampler_view *views[PIPE_MAX_SHADER_SAMPLER_VIEWS] = {};
   for (unsigned k = 0; k < shader->tex_slots.count && k < count; k++)
      views[k] = pDevice->sampler_views[shader_type][shader->tex_slots.view[k]];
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
   }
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
   }

   if (pShader->type == MESA_SHADER_FRAGMENT) {
      Device *pDevice = CastDevice(hDevice);
      /* A deleted state must not stay bound in the driver. */
      if (pDevice->fs_current &&
          (pDevice->fs_current == pShader->handle || pDevice->fs_current == pShader->handle_dual)) {
         pipe->bind_fs_state(pipe, pDevice->empty_fs);
         pDevice->fs_current = pDevice->empty_fs;
      }
      if (pShader->handle_dual)
         pipe->delete_fs_state(pipe, pShader->handle_dual);
      pShader->handle_dual = NULL;
   }

   if (pShader->handle) {
      switch (pShader->type) {
      case MESA_SHADER_FRAGMENT:
         pipe->delete_fs_state(pipe, pShader->handle);
         break;
      case MESA_SHADER_VERTEX:
         pipe->delete_vs_state(pipe, pShader->handle);
         break;
      case MESA_SHADER_GEOMETRY:
         pipe->delete_gs_state(pipe, pShader->handle);
         break;
      default:
         assert(0);
      }
   }

   if (pShader->state.tokens) {
      ureg_free_tokens(pShader->state.tokens);
   }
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

   struct pipe_context *pipe = CastPipeContext(hDevice);
   Shader *pShader = CastShader(hShader);

   pShader->type = MESA_SHADER_VERTEX;
   pShader->output_resolved = true;
   /* pCode[1] is the length in DWORDs; kept for the draw trace dump */
   pShader->sunxi_code = (unsigned *)malloc(pCode[1] * sizeof(unsigned));
   if (pShader->sunxi_code)
      memcpy(pShader->sunxi_code, pCode, pCode[1] * sizeof(unsigned));

   memset(&pShader->state, 0, sizeof pShader->state);
   pShader->state.tokens = Shader_tgsi_translate(pCode, pShader->output_mapping, &pShader->tex_slots);

   pShader->handle = CreateShaderState(CastDevice(hDevice), MESA_SHADER_VERTEX, &pShader->state);
   if (!pShader->handle)
      SetError(hDevice, E_OUTOFMEMORY);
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

   struct pipe_context *pipe = CastPipeContext(hDevice);
   Shader *pShader = CastShader(hShader);

   pShader->type = MESA_SHADER_GEOMETRY;
   pShader->output_resolved = true;

   memset(&pShader->state, 0, sizeof pShader->state);
   pShader->state.tokens = Shader_tgsi_translate(pShaderCode, pShader->output_mapping, &pShader->tex_slots);

   pShader->handle = CreateShaderState(CastDevice(hDevice), MESA_SHADER_GEOMETRY, &pShader->state);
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

   if (pShader && !pShader->state.tokens) {
      pDevice->bound_empty_gs = pShader;
   } else {
      pDevice->bound_empty_gs = NULL;
      pipe->bind_gs_state(pipe, state);
   }
   SetStageShader(pDevice, MESA_SHADER_GEOMETRY, pShader && pShader->state.tokens ? pShader : NULL);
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
   D3D10DDI_HSHADER hShader)
{
   struct pipe_context *pipe = CastPipeContext(hDevice);
   Shader *pShader = CastShader(hShader);
   int total_components[PIPE_MAX_SO_BUFFERS] = {0};
   unsigned num_holes = 0;
   bool all_slot_zero = true;

   pShader->type = MESA_SHADER_GEOMETRY;

   memset(&pShader->state, 0, sizeof pShader->state);
   memset(&pShader->tex_slots, 0, sizeof pShader->tex_slots);
   if (pShaderCode) {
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
   pShader->output_resolved = (pShader->state.tokens != NULL);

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

   pShader->handle = CreateShaderState(CastDevice(hDevice), MESA_SHADER_GEOMETRY, &pShader->state);
   /* Without code there is no shader state to make (see GsSetShader). */
   if (pShader->state.tokens && !pShader->handle)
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

   CreateGeometryShaderWithStreamOutputCommon(hDevice, pData->pShaderCode, pData->pOutputStreamDecl,
                                              pData->NumEntries, pData->StreamOutputStrideInBytes,
                                              NULL, 0, hShader);
}


#if SUPPORT_D3D11
/*
 * The D3D11 form (D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT): each
 * declaration entry names a stream and every buffer has its own stride.
 * Feature levels 10_0 / 10_1 have stream 0 only and rasterize it; anything
 * else is refused (E_INVALIDARG), the shader left empty. The stage
 * signatures are not used, as in the D3D10 form.
 */
void APIENTRY
CreateGeometryShaderWithStreamOutput11(
   D3D10DDI_HDEVICE hDevice,
   const D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pData,
   D3D10DDI_HSHADER hShader,
   D3D10DDI_HRTSHADER hRTShader)
{
   LOG_ENTRYPOINT();

   Shader *pShader = CastShader(hShader);
   bool ok = pData->RasterizedStream == 0 && pData->NumStrides <= PIPE_MAX_SO_BUFFERS &&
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
                                              pData->BufferStridesInBytes, pData->NumStrides, hShader);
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

   struct pipe_context *pipe = CastPipeContext(hDevice);
   Shader *pShader = CastShader(hShader);

   pShader->type = MESA_SHADER_FRAGMENT;
   pShader->output_resolved = true;
   pShader->handle_dual = NULL;
   /* pShaderCode[1] is the length in DWORDs; kept for the draw trace dump */
   pShader->sunxi_code = (unsigned *)malloc(pShaderCode[1] * sizeof(unsigned));
   if (pShader->sunxi_code)
      memcpy(pShader->sunxi_code, pShaderCode, pShaderCode[1] * sizeof(unsigned));

   memset(&pShader->state, 0, sizeof pShader->state);
   pShader->state.tokens = Shader_tgsi_translate(pShaderCode,
                                                 pShader->output_mapping,
                                                 &pShader->tex_slots);

   pShader->handle = CreateShaderState(CastDevice(hDevice), MESA_SHADER_FRAGMENT, &pShader->state);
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

   if (pDevice->nir_shaders && ps && ps->handle && ps->state.tokens && pDevice->sunxi_blend &&
       util_blend_state_is_dual(&pDevice->sunxi_blend->sunxi_desc, 0)) {
      if (!ps->handle_dual)
         ps->handle_dual = CreateShaderState(pDevice, MESA_SHADER_FRAGMENT, &ps->state, true);
      if (ps->handle_dual)
         state = ps->handle_dual;
   }

   if (state != pDevice->fs_current) {
      pipe->bind_fs_state(pipe, state);
      pDevice->fs_current = state;
   }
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
   resource = CastPipeResource(pCreateSRView->hDrvResource);
   format = FormatTranslate(pCreateSRView->Format, false);

   u_sampler_view_default_template(&desc,
                                   resource,
                                   format);
   if (FormatViewOpaque(pCreateSRView->Format))
      desc.swizzle_a = PIPE_SWIZZLE_1;
   SunxiAlphaViewFormat(&desc, resource);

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
   resource = CastPipeResource(pCreateSRView->hDrvResource);
   format = FormatTranslate(pCreateSRView->Format, false);

   u_sampler_view_default_template(&desc,
                                   resource,
                                   format);
   if (FormatViewOpaque(pCreateSRView->Format))
      desc.swizzle_a = PIPE_SWIZZLE_1;
   SunxiAlphaViewFormat(&desc, resource);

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
