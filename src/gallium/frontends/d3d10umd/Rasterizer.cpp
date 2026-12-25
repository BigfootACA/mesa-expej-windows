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
 * Rasterizer.cpp --
 *    Functions that manipulate rasterizer state.
 */


#include "Rasterizer.h"
#include "State.h"

#include "Debug.h"


/*
 * ----------------------------------------------------------------------
 *
 * SetViewports --
 *
 *    The SetViewports function sets viewports.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
SetViewports(D3D10DDI_HDEVICE hDevice,                                        // IN
             UINT NumViewports,                                               // IN
             UINT ClearViewports,                                             // IN
             __in_ecount (NumViewports) const D3D10_DDI_VIEWPORT *pViewports) // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   struct pipe_viewport_state states[PIPE_MAX_VIEWPORTS];

   ASSERT(NumViewports + ClearViewports <=
          D3D10_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE);

   for (UINT i = 0; i < NumViewports; ++i) {
      const D3D10_DDI_VIEWPORT *pViewport = &pViewports[i];
      float width = pViewport->Width;
      float height = pViewport->Height;
      float x = pViewport->TopLeftX;
      float y = pViewport->TopLeftY;
      float z = pViewport->MinDepth;
      float half_width = width / 2.0f;
      float half_height = height / 2.0f;
      float depth = pViewport->MaxDepth - z;

      states[i].scale[0] = half_width;
      states[i].scale[1] = -half_height;
      states[i].scale[2] = depth;

      states[i].translate[0] = half_width + x;
      states[i].translate[1] = half_height + y;
      states[i].translate[2] = z;

      states[i].swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
      states[i].swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
      states[i].swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
      states[i].swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
   }
   if (ClearViewports) {
      memset(states + NumViewports, 0,
             sizeof(struct pipe_viewport_state) * ClearViewports);
   }
   /* Viewport 0 is the one the video processor (D3D11Video.cpp) changes. */
   if (NumViewports + ClearViewports)
      CastDevice(hDevice)->viewport0 = states[0];
   /* The runtime always sets all 16. The driver takes them, though it has one
    * viewport: it draws once for each that a geometry shader can choose. */
   pipe->set_viewport_states(pipe, 0,
                             MIN2(NumViewports + ClearViewports, PIPE_MAX_VIEWPORTS),
                             states);
   if (NumViewports)
      SunxiDrawLog("SetViewports n=%u clear=%u vp0=%.1f,%.1f %.1fx%.1f depth=%.3f..%.3f\n", NumViewports,
                   ClearViewports, pViewports[0].TopLeftX, pViewports[0].TopLeftY,
                   pViewports[0].Width, pViewports[0].Height, pViewports[0].MinDepth,
                   pViewports[0].MaxDepth);
}


/*
 * ----------------------------------------------------------------------
 *
 * SetScissorRects --
 *
 *    The SetScissorRects function marks portions of render targets
 *    that rendering is confined to.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
SetScissorRects(D3D10DDI_HDEVICE hDevice,                            // IN
                UINT NumScissorRects,                                // IN
                UINT ClearScissorRects,                              // IN
                __in_ecount (NumRects) const D3D10_DDI_RECT *pRects) // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   struct pipe_scissor_state states[PIPE_MAX_VIEWPORTS];

   ASSERT(NumScissorRects + ClearScissorRects <=
          D3D10_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE);

   for (UINT i = 0; i < NumScissorRects; ++i) {
      const D3D10_DDI_RECT *pRect = &pRects[i];
      /* gallium scissor values are unsigned so lets make
      * sure that we don't overflow */
      states[i].minx = pRect->left   < 0 ? 0 : pRect->left;
      states[i].miny = pRect->top    < 0 ? 0 : pRect->top;
      states[i].maxx = pRect->right  < 0 ? 0 : pRect->right;
      states[i].maxy = pRect->bottom < 0 ? 0 : pRect->bottom;
   }
   if (ClearScissorRects) {
      memset(states + NumScissorRects, 0,
             sizeof(struct pipe_scissor_state) * ClearScissorRects);
   }
   pipe->set_scissor_states(pipe, 0,
                            MIN2(NumScissorRects + ClearScissorRects, PIPE_MAX_VIEWPORTS),
                            states);
   if (NumScissorRects)
      SunxiDrawLog("SetScissorRects n=%u clear=%u r0=%ld,%ld-%ld,%ld\n", NumScissorRects,
                   ClearScissorRects, (long)pRects[0].left, (long)pRects[0].top,
                   (long)pRects[0].right, (long)pRects[0].bottom);
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateRasterizerStateSize --
 *
 *    The CalcPrivateRasterizerStateSize function determines the size
 *    of the user-mode display driver's private region of memory
 *    (that is, the size of internal driver structures, not the size
 *    of the resource video memory) for a rasterizer state.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateRasterizerStateSize(
   D3D10DDI_HDEVICE hDevice,                                // IN
   __in const D3D10_DDI_RASTERIZER_DESC *pRasterizerDesc)   // IN
{
   return sizeof(RasterizerState);
}


static uint
translate_cull_mode(D3D10_DDI_CULL_MODE CullMode)
{
   switch (CullMode) {
   case D3D10_DDI_CULL_NONE:
      return PIPE_FACE_NONE;
   case D3D10_DDI_CULL_FRONT:
      return PIPE_FACE_FRONT;
   case D3D10_DDI_CULL_BACK:
      return PIPE_FACE_BACK;
   default:
      assert(0);
      return PIPE_FACE_NONE;
   }
}

static uint
translate_fill_mode(D3D10_DDI_FILL_MODE FillMode)
{
   switch (FillMode) {
   case D3D10_DDI_FILL_WIREFRAME:
      return PIPE_POLYGON_MODE_LINE;
   case D3D10_DDI_FILL_SOLID:
      return PIPE_POLYGON_MODE_FILL;
   default:
      assert(0);
      return PIPE_POLYGON_MODE_FILL;
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateRasterizerState --
 *
 *    The CreateRasterizerState function creates a rasterizer state.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreateRasterizerState(
    D3D10DDI_HDEVICE hDevice,                               // IN
    __in const D3D10_DDI_RASTERIZER_DESC *pRasterizerDesc,  // IN
    D3D10DDI_HRASTERIZERSTATE hRasterizerState,             // IN
    D3D10DDI_HRTRASTERIZERSTATE hRTRasterizerState)         // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   RasterizerState *pRasterizerState = CastRasterizerState(hRasterizerState);

   struct pipe_rasterizer_state state;
   memset(&state, 0, sizeof state);

   state.flatshade_first = 1;
   state.front_ccw = (pRasterizerDesc->FrontCounterClockwise ? 1 : 0);
   state.cull_face = translate_cull_mode(pRasterizerDesc->CullMode);
   state.fill_front = translate_fill_mode(pRasterizerDesc->FillMode);
   state.fill_back = state.fill_front;
   state.scissor = (pRasterizerDesc->ScissorEnable ? 1 : 0);
   state.line_smooth = (pRasterizerDesc->AntialiasedLineEnable ? 1 : 0);
   state.offset_units = (float)pRasterizerDesc->DepthBias;
   state.offset_scale = pRasterizerDesc->SlopeScaledDepthBias;
   state.offset_clamp = pRasterizerDesc->DepthBiasClamp;
   /* Wireframe triangles have a bias too, other lines and points have none. */
   state.offset_tri = state.offset_line = state.offset_point = state.offset_units != 0.0f || state.offset_scale != 0.0f;
   /* A target with samples is always drawn with them: the switch only picks
    * how lines are drawn (alpha antialiased without it). */
   state.multisample = pRasterizerDesc->MultisampleEnable || !pRasterizerDesc->AntialiasedLineEnable;
   state.half_pixel_center = 1;
   state.bottom_edge_rule = 0;
   state.clip_halfz = 1;
   state.depth_clip_near = pRasterizerDesc->DepthClipEnable ? 1 : 0;
   state.depth_clip_far = pRasterizerDesc->DepthClipEnable ? 1 : 0;
   state.depth_clamp = 1;

   state.point_quad_rasterization = 1;
   state.point_size = 1.0f;
   state.point_line_tri_clip = 1;

   state.line_width = 1.0f;
   state.line_rectangular = 0;

   pRasterizerState->desc = state;
   pRasterizerState->discard = NULL;
   pRasterizerState->handle = pipe->create_rasterizer_state(pipe, &state);
   SunxiDrawLog("CreateRasterizerState %p cull=%u ccw=%u fill=%u scissor=%u ms=%u depthclip=%u\n",
                pRasterizerState->handle, (unsigned)pRasterizerDesc->CullMode,
                (unsigned)state.front_ccw, (unsigned)pRasterizerDesc->FillMode, (unsigned)state.scissor,
                (unsigned)pRasterizerDesc->MultisampleEnable, (unsigned)pRasterizerDesc->DepthClipEnable);
}


/*
 * ----------------------------------------------------------------------
 *
 * DestroyRasterizerState --
 *
 *    The DestroyRasterizerState function destroys the specified
 *    rasterizer state object. The rasterizer state object can be
 *    destoyed only if it is not currently bound to a display device.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DestroyRasterizerState(D3D10DDI_HDEVICE hDevice,                     // IN
                       D3D10DDI_HRASTERIZERSTATE hRasterizerState)   // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   RasterizerState *pRasterizerState = CastRasterizerState(hRasterizerState);

   if (CastDevice(hDevice)->rast_state == pRasterizerState) {
      CastDevice(hDevice)->rast_state = NULL;
      CastDevice(hDevice)->rast_current = NULL;
   }
   if (pRasterizerState->discard)
      pipe->delete_rasterizer_state(pipe, pRasterizerState->discard);
   pipe->delete_rasterizer_state(pipe, pRasterizerState->handle);
}


/*
 * The bound rasterizer state; with a geometry shader whose stream output
 * goes nowhere else (D3D11_SO_NO_RASTERIZED_STREAM), without rasterization.
 * Called for every draw, as the pixel shader and the depth state matter too.
 */
void
BindRasterizerState(Device *pDevice)
{
   struct pipe_context *pipe = pDevice->pipe;
   RasterizerState *rast = pDevice->rast_state;
   void *state = rast ? rast->handle : NULL;
   /* Without a pixel shader and with the depth and stencil tests off nothing is
    * rasterized, and nothing counted: so the documentation of ID3D11DeviceContext. */
   const pipe_depth_stencil_alpha_state *dsa = pDevice->dsa_state ? &pDevice->dsa_state->desc : NULL;
   const bool off = (pDevice->bound_gs && pDevice->bound_gs->so_no_raster) ||
      (!pDevice->sunxi_ps && dsa && !dsa->depth_enabled && !dsa->stencil[0].enabled);
   if (rast && off) {
      if (!rast->discard) {
         struct pipe_rasterizer_state desc = rast->desc;
         desc.rasterizer_discard = 1;
         rast->discard = pipe->create_rasterizer_state(pipe, &desc);
      }
      if (rast->discard)
         state = rast->discard;
   }
   if (state != pDevice->rast_current) {
      pipe->bind_rasterizer_state(pipe, state);
      pDevice->rast_current = state;
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * SetRasterizerState --
 *
 *    The SetRasterizerState function sets the rasterizer state.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
SetRasterizerState(D3D10DDI_HDEVICE hDevice,                   // IN
                   D3D10DDI_HRASTERIZERSTATE hRasterizerState) // IN
{
   LOG_ENTRYPOINT();

   void *state = CastPipeRasterizerState(hRasterizerState);

   SunxiDrawLog("SetRasterizerState %p\n", state);
   CastDevice(hDevice)->rast_state = CastRasterizerState(hRasterizerState);
   BindRasterizerState(CastDevice(hDevice));
}
