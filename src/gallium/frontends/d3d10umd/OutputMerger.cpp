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
 * OutputMerger.cpp --
 *    Functions that manipulate the output merger state.
 */


#include "OutputMerger.h"
#include "D3D11Device.h"
#include "Resource.h"
#include "State.h"

#include "Debug.h"
#include "Format.h"

#include "util/box.h"
#include "util/u_framebuffer.h"
#include "util/format/u_format.h"


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateRenderTargetViewSize --
 *
 *    The CalcPrivateRenderTargetViewSize function determines the size
 *    of the user-mode display driver's private region of memory
 *    (that is, the size of internal driver structures, not the size
 *    of the resource video memory) for a render target view.
 *
 * ----------------------------------------------------------------------
 */


SIZE_T APIENTRY
CalcPrivateRenderTargetViewSize(
   D3D10DDI_HDEVICE hDevice,                                               // IN
   __in const D3D10DDIARG_CREATERENDERTARGETVIEW *pCreateRenderTargetView) // IN
{
   return sizeof(RenderTargetView);
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateRenderTargetView --
 *
 *    The CreateRenderTargetView function creates a render target view.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreateRenderTargetView(
   D3D10DDI_HDEVICE hDevice,                                               // IN
   __in const D3D10DDIARG_CREATERENDERTARGETVIEW *pCreateRenderTargetView, // IN
   D3D10DDI_HRENDERTARGETVIEW hRenderTargetView,                           // IN
   D3D10DDI_HRTRENDERTARGETVIEW hRTRenderTargetView)                       // IN
{
   LOG_ENTRYPOINT();

   struct pipe_resource *resource = CastPipeResource(pCreateRenderTargetView->hDrvResource);
   RenderTargetView *pRTView = CastRenderTargetView(hRenderTargetView);

   struct pipe_surface desc;

   memset(&desc, 0, sizeof desc);
   pipe_resource_reference(&desc.texture, resource);
   desc.format = FormatTranslate(pCreateRenderTargetView->Format, false);

   switch (pCreateRenderTargetView->ResourceDimension) {
   case D3D10DDIRESOURCE_BUFFER:
      LOG_UNSUPPORTED("Render target view into buffer!");
      /* Not a removed device, as any other error code would be. */
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: no render target view of a buffer\n", GetCurrentProcessId());
      pipe_resource_reference(&desc.texture, NULL);
      SetError(hDevice, E_OUTOFMEMORY);
      return;
   case D3D10DDIRESOURCE_TEXTURE1D:
      ASSERT(pCreateRenderTargetView->Tex1D.ArraySize != (UINT)-1);
      desc.level = pCreateRenderTargetView->Tex1D.MipSlice;
      desc.first_layer = pCreateRenderTargetView->Tex1D.FirstArraySlice;
      desc.last_layer = pCreateRenderTargetView->Tex1D.ArraySize - 1 +
                                 desc.first_layer;
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      ASSERT(pCreateRenderTargetView->Tex2D.ArraySize != (UINT)-1);
      desc.level = pCreateRenderTargetView->Tex2D.MipSlice;
      desc.first_layer = pCreateRenderTargetView->Tex2D.FirstArraySlice;
      desc.last_layer = pCreateRenderTargetView->Tex2D.ArraySize - 1 +
                                 desc.first_layer;
      break;
   case D3D10DDIRESOURCE_TEXTURE3D:
      desc.level = pCreateRenderTargetView->Tex3D.MipSlice;
      desc.first_layer = pCreateRenderTargetView->Tex3D.FirstW;
      desc.last_layer = pCreateRenderTargetView->Tex3D.WSize - 1 +
                                 desc.first_layer;
      break;
   case D3D10DDIRESOURCE_TEXTURECUBE:
      ASSERT(pCreateRenderTargetView->TexCube.ArraySize != (UINT)-1);
      desc.level = pCreateRenderTargetView->TexCube.MipSlice;
      desc.first_layer = pCreateRenderTargetView->TexCube.FirstArraySlice;
      desc.last_layer = pCreateRenderTargetView->TexCube.ArraySize - 1 +
                                 desc.first_layer;
      break;
   default:
      ASSERT(0);
      return;
   }

   Resource *owner = CastResource(pCreateRenderTargetView->hDrvResource);
   pRTView->nv12_first = pRTView->nv12_last = 0;
   if (owner && owner->nv12) {
      /* R8 / R8G8 (P010: R16 / R16G16): one plane, drawn into through its own view. */
      owner->dec_full_wait = true;
      SunxiDecodeWait(owner, -1);
      pRTView->nv12_first = desc.first_layer;
      pRTView->nv12_last = desc.last_layer;
      desc.first_layer = desc.last_layer = 0;
      struct pipe_resource *image = SunxiViewImage(owner, desc.format, pRTView->nv12_first);
      if (image)
         pipe_resource_reference(&desc.texture, image);
   }
   /* An A8_UNORM image is stored as R8_UNORM (Resource.cpp CreateResource). */
   pRTView->alpha = desc.format == PIPE_FORMAT_A8_UNORM && resource && resource->format == PIPE_FORMAT_R8_UNORM;
   if (pRTView->alpha)
      desc.format = PIPE_FORMAT_R8_UNORM;
   pRTView->surface = desc;
   pRTView->owner_resource = owner;
}


/*
 * ----------------------------------------------------------------------
 *
 * DestroyRenderTargetView --
 *
 *    The DestroyRenderTargetView function destroys the specified
 *    render target view object. The render target view object can
 *    be destoyed only if it is not currently bound to a display device.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DestroyRenderTargetView(D3D10DDI_HDEVICE hDevice,                       // IN
                        D3D10DDI_HRENDERTARGETVIEW hRenderTargetView)   // IN
{
   LOG_ENTRYPOINT();

   RenderTargetView *pRTView = CastRenderTargetView(hRenderTargetView);

   pipe_resource_reference(&pRTView->surface.texture, NULL);
}


/*
 * ----------------------------------------------------------------------
 *
 * ClearRenderTargetView --
 *
 *    The ClearRenderTargetView function clears the specified
 *    render target view by setting it to a constant value.
 *
 * ----------------------------------------------------------------------
 */

/*
 * Clear a whole view on a driver that has no clear_render_target /
 * clear_depth_stencil (the PowerVR Gallium driver): make the view the
 * framebuffer for one clear, then bind the device's framebuffer again.
 */
static void
SunxiClearView(Device *pDevice, struct pipe_surface *surface, unsigned buffers,
               const union pipe_color_union *color, double depth, unsigned stencil)
{
   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_framebuffer_state fb;

   memset(&fb, 0, sizeof fb);
   fb.width = pipe_surface_width(surface);
   fb.height = pipe_surface_height(surface);
   if (buffers & PIPE_CLEAR_DEPTHSTENCIL) {
      fb.zsbuf = *surface;
   } else {
      fb.cbufs[0] = *surface;
      fb.nr_cbufs = 1;
   }

   pipe->set_framebuffer_state(pipe, &fb);
   /* A depth/stencil clear passes no color, but a threaded context (PVR_THREADED)
    * copies *color whatever the buffers: give it zeros, never NULL. */
   static const union pipe_color_union no_color = {};
   pipe->clear(pipe, buffers, ~0u, 0xff, NULL, color ? color : &no_color, depth, stencil);
   pipe->set_framebuffer_state(pipe, &pDevice->fb);
}


/*
 * DX10 always uses float clear color but gallium does not.
 * Conversion should just be ordinary conversion. Actual clamping will
 * be done later but need to make sure values exceeding int/uint range
 * are handled correctly.
 */
static void
SunxiClearColor(enum pipe_format format, const FLOAT pColorRGBA[4],
                union pipe_color_union *pClearColor)
{
   union pipe_color_union &clear_color = *pClearColor;

   if (util_format_is_pure_integer(format)) {
      if (util_format_is_pure_sint(format)) {
         unsigned i;
         /* If only MIN_INT/UINT32 in c++ code would work... */
         int min_int32 = 0x80000000;
         int max_int32 = 0x7fffffff;
         for (i = 0; i < 4; i++) {
            float value = pColorRGBA[i];
            /* This is an expanded clamp to handle NaN and integer conversion. */
            if (util_is_nan(value)) {
               clear_color.i[i] = 0;
            } else if (value <= (float)min_int32) {
               clear_color.i[i] = min_int32;
            } else if (value >= (float)max_int32) {
               clear_color.i[i] = max_int32;
            } else {
               clear_color.i[i] = value;
            }
         }
      }
      else {
         assert(util_format_is_pure_uint(format));
         unsigned i;
         unsigned max_uint32 = 0xffffffffU;
         for (i = 0; i < 4; i++) {
            float value = pColorRGBA[i];
            /* This is an expanded clamp to handle NaN and integer conversion. */
            if (!(value >= 0.0f)) {
               /* Handles NaN. */
               clear_color.ui[i] = 0;
            } else if (value >= (float)max_uint32) {
               clear_color.ui[i] = max_uint32;
            } else {
               clear_color.ui[i] = value;
            }
         }
      }
   }
   else {
      clear_color.f[0] = pColorRGBA[0];
      clear_color.f[1] = pColorRGBA[1];
      clear_color.f[2] = pColorRGBA[2];
      clear_color.f[3] = pColorRGBA[3];
   }
}


/*
 * A cleared shared surface has new content. While bound as a render
 * target it is published when unbound or flushed; a clear of an unbound
 * one (D2D/DComp) would otherwise never reach other processes.
 */
static void
SunxiRtvCleared(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRENDERTARGETVIEW hRenderTargetView)
{
   struct pipe_context *pipe = CastPipeContext(hDevice);
   Device *pDevice = CastDevice(hDevice);
   RenderTargetView *rtv = CastRenderTargetView(hRenderTargetView);
   Resource *owner = rtv ? rtv->owner_resource : NULL;
   if (pDevice && pDevice->has_wddm_context && owner && owner->hAllocation) {
      owner->wddm_dirty = true;
      SunxiWddmNoteDirtyShared(pDevice, owner);
      bool bound = false;
      for (unsigned i = 0; i < PIPE_MAX_COLOR_BUFS; ++i) {
         bound = bound || pDevice->rt_resources[i] == owner;
      }
      if (!bound && owner->wddm_shared && !owner->wddm_present) {
         pipe->flush(pipe, NULL, 0);
         SunxiWddmSyncResourceToAlloc(pDevice, owner);
      }
   }
}


/*
 * Clear a render target view of an NV12 / P010 resource. The native driver
 * keeps such a resource in one linear R8 / R16 texture and clears a render
 * target lazily, which the texture would not learn from a view of a plane,
 * so the plane the view's format names (R8 / R16 luma, R8G8 /
 * R16G16 chroma) is written by the CPU, like UpdateSubresource does. Media
 * Foundation clears every buffer of an NV12 swap chain to black this way.
 * A view of another format covers both planes: its colour is taken as RGB
 * (BT.709, studio range). Rectangles are in texels of the view; NULL: all.
 */
static void
SunxiClearNv12View(Device *pDevice, RenderTargetView *rtv, const FLOAT color[4],
                   const D3D10_DDI_RECT *pRects, UINT numRects)
{
   struct pipe_context *pipe = pDevice->pipe;
   Resource *owner = rtv->owner_resource;
   struct pipe_resource *res = owner->resource;
   const unsigned bpc = owner->nv12_bpc;
   const unsigned w = res->width0, h = owner->nv12_height;
   const enum pipe_format luma = bpc == 2u ? PIPE_FORMAT_R16_UNORM : PIPE_FORMAT_R8_UNORM;
   const enum pipe_format chroma = bpc == 2u ? PIPE_FORMAT_R16G16_UNORM : PIPE_FORMAT_R8G8_UNORM;
   const enum pipe_format format = rtv->surface.format;
   const bool whole = format != luma && format != chroma;
   uint8_t *row = (uint8_t *)malloc((size_t)w * bpc);
   if (!row)
      return;

   static volatile LONG s_log;
   if (InterlockedIncrement(&s_log) <= 4)
      DebugPrintf("SUNXI_UMD[pid=%lu]: clear of an NV12 view: format %u, %ux%u, color %.3f,%.3f,%.3f,%.3f\n",
                  GetCurrentProcessId(), (unsigned)format, w, h, color[0], color[1], color[2], color[3]);

   for (unsigned plane = 0; plane < 2u; ++plane) {
      if (!whole && format != (plane ? chroma : luma))
         continue;
      float value[4] = { color[0], color[1], 0.0f, 1.0f };
      if (whole) {
         const float r = CLAMP(color[0], 0.0f, 1.0f), g = CLAMP(color[1], 0.0f, 1.0f),
                     b = CLAMP(color[2], 0.0f, 1.0f);
         const float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
         value[0] = plane ? (128.0f + 224.0f * (b - y) / 1.8556f) / 255.0f : (16.0f + 219.0f * y) / 255.0f;
         value[1] = (128.0f + 224.0f * (r - y) / 1.5748f) / 255.0f;
      }
      uint8_t texel[16] = { 0 };
      util_format_pack_rgba(plane ? chroma : luma, texel, value, 1);
      const unsigned size = plane ? 2u * bpc : bpc;   /* bytes of a texel of the plane */
      const unsigned pw = w >> plane, ph = h >> plane;

      for (UINT r = 0; r < (pRects ? numRects : 1u); ++r) {
         int x0 = 0, y0 = 0, x1 = (int)pw, y1 = (int)ph;
         if (pRects) {
            const int shift = whole ? (int)plane : 0;
            x0 = MAX2((int)pRects[r].left, 0) >> shift;
            y0 = MAX2((int)pRects[r].top, 0) >> shift;
            x1 = MIN2(MAX2((int)pRects[r].right, 0) >> shift, (int)pw);
            y1 = MIN2(MAX2((int)pRects[r].bottom, 0) >> shift, (int)ph);
         }
         if (x1 <= x0 || y1 <= y0)
            continue;
         for (unsigned slice = rtv->nv12_first;
              slice <= rtv->nv12_last && slice < owner->nv12_slices; ++slice) {
            /* The texture's texels are single samples: two per chroma texel. */
            struct pipe_box box;
            u_box_2d(x0 << plane, slice * (h + h / 2) + (plane ? h : 0) + y0,
                     (x1 - x0) << plane, y1 - y0, &box);
            struct pipe_transfer *transfer = NULL;
            uint8_t *map = (uint8_t *)pipe->texture_map(pipe, res, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE,
                                                        &box, &transfer);
            if (!map) {
               free(row);
               return;
            }
            /* A row in cached memory: the mapping may be write-combined. */
            for (int x = 0; x < x1 - x0; ++x)
               memcpy(row + (size_t)x * size, texel, size);
            for (int y = 0; y < y1 - y0; ++y)
               memcpy(map + (size_t)y * transfer->stride, row, (size_t)(x1 - x0) * size);
            pipe->texture_unmap(pipe, transfer);
         }
      }
   }
   free(row);
}


void APIENTRY
ClearRenderTargetView(D3D10DDI_HDEVICE hDevice,                      // IN
                      D3D10DDI_HRENDERTARGETVIEW hRenderTargetView,  // IN
                      FLOAT pColorRGBA[4])                           // IN
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_BIND);

   struct pipe_context *pipe = CastPipeContext(hDevice);
   SunxiRtvFollowResource(CastRenderTargetView(hRenderTargetView));
   RenderTargetView *nv12View = CastRenderTargetView(hRenderTargetView);
   SunxiGdiTakeBack(CastDevice(hDevice), nv12View->owner_resource, true);
   if (nv12View->owner_resource && nv12View->owner_resource->nv12 && nv12View->surface.texture) {
      SunxiClearNv12View(CastDevice(hDevice), nv12View, pColorRGBA, NULL, 0);
      SunxiRtvCleared(hDevice, hRenderTargetView);
      return;
   }
   struct pipe_surface *surface = CastPipeRenderTargetView(hRenderTargetView);
   union pipe_color_union clear_color;
   SunxiDrawLog("ClearRTV res=%p fmt=%u color=%.3f,%.3f,%.3f,%.3f\n",
                surface ? (void *)surface->texture : NULL, surface ? (unsigned)surface->format : 0u,
                pColorRGBA[0], pColorRGBA[1], pColorRGBA[2], pColorRGBA[3]);

   SunxiClearColor(surface->format, pColorRGBA, &clear_color);
   if (nv12View->alpha)
      clear_color.f[0] = clear_color.f[3];

   if (pipe->clear_render_target)
      pipe->clear_render_target(pipe,
                                surface,
                                &clear_color,
                                0, 0,
                                pipe_surface_width(surface),
                                pipe_surface_height(surface),
                                true);
   else
      SunxiClearView(CastDevice(hDevice), surface, PIPE_CLEAR_COLOR0, &clear_color, 0.0, 0);

   SunxiRtvCleared(hDevice, hRenderTargetView);
}


#if SUPPORT_D3D11
extern "C" bool pvr_native_clear_rect(struct pipe_context *ctx, struct pipe_resource *resource, unsigned level, unsigned layer,
                                      unsigned format, const union pipe_color_union *color,
                                      unsigned x, unsigned y, unsigned width, unsigned height);

/*
 * ClearView of the D3D11.1 DDI on a render target view: the given
 * rectangles (view coordinates, clipped to the view) of every layer of the
 * view, or the whole view when there are none.
 *
 * A driver with clear_render_target clears each rectangle with it. The PowerVR
 * Gallium driver has none: pvr_native_clear_rect does it. What that refuses
 * (compressed or multisampled images) cannot go to pipe->clear, which loses the device
 * when given a scissor for a colour clear (native_clear), so a rectangle
 * that is not the whole view is cleared in a temporary image of the
 * rectangle's size (a whole-view clear, which it does), then copied into
 * place with resource_copy_region, one copy per layer.
 */
void
ClearRenderTargetViewRects(D3D10DDI_HDEVICE hDevice,
                           D3D10DDI_HRENDERTARGETVIEW hRenderTargetView,
                           const FLOAT Color[4],
                           const D3D10_DDI_RECT *pRects,
                           UINT NumRects)
{
   FLOAT color[4] = { Color[0], Color[1], Color[2], Color[3] };
   RenderTargetView *rtv = CastRenderTargetView(hRenderTargetView);
   if (!rtv || !rtv->surface.texture)
      return;
   if (!NumRects || !pRects) {
      ClearRenderTargetView(hDevice, hRenderTargetView, color);
      return;
   }

   SunxiRtvFollowResource(rtv);
   if (rtv->owner_resource && rtv->owner_resource->nv12) {
      SunxiClearNv12View(CastDevice(hDevice), rtv, color, pRects, NumRects);
      SunxiRtvCleared(hDevice, hRenderTargetView);
      return;
   }
   struct pipe_surface *surface = &rtv->surface;
   const int viewWidth = (int)pipe_surface_width(surface);
   const int viewHeight = (int)pipe_surface_height(surface);

   /* A rectangle that covers the view makes the others irrelevant. */
   for (UINT r = 0; r < NumRects; ++r) {
      if (pRects[r].left <= 0 && pRects[r].top <= 0 &&
          pRects[r].right >= viewWidth && pRects[r].bottom >= viewHeight) {
         ClearRenderTargetView(hDevice, hRenderTargetView, color);
         return;
      }
   }

   SunxiFrameTimer frameTimer(SUNXI_FT_BIND);
   SunxiGdiTakeBack(CastDevice(hDevice), rtv->owner_resource);
   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_screen *screen = pipe->screen;
   union pipe_color_union clear_color;
   SunxiClearColor(surface->format, color, &clear_color);
   if (rtv->alpha)
      clear_color.f[0] = clear_color.f[3];

   bool cleared = false;
   for (UINT r = 0; r < NumRects; ++r) {
      const int x0 = MAX2((int)pRects[r].left, 0);
      const int y0 = MAX2((int)pRects[r].top, 0);
      const int x1 = MIN2((int)pRects[r].right, viewWidth);
      const int y1 = MIN2((int)pRects[r].bottom, viewHeight);
      if (x1 <= x0 || y1 <= y0)
         continue;
      SunxiDrawLog("ClearView res=%p fmt=%u rect=%d,%d-%d,%d\n", (void *)surface->texture,
                   (unsigned)surface->format, x0, y0, x1, y1);

      if (pipe->clear_render_target) {
         pipe->clear_render_target(pipe, surface, &clear_color, x0, y0, x1 - x0, y1 - y0, true);
         cleared = true;
         continue;
      }

      bool direct = true;
      for (unsigned layer = surface->first_layer; direct && layer <= surface->last_layer; ++layer)
         direct = pvr_native_clear_rect(pipe, surface->texture, surface->level, layer, surface->format,
                                        &clear_color, x0, y0, x1 - x0, y1 - y0);
      if (direct) {
         cleared = true;
         continue;
      }

      struct pipe_resource *dst = surface->texture;
      struct pipe_resource templat;
      memset(&templat, 0, sizeof templat);
      templat.target = PIPE_TEXTURE_2D;
      templat.format = surface->format;
      templat.width0 = x1 - x0;
      templat.height0 = y1 - y0;
      templat.depth0 = 1;
      templat.array_size = 1;
      templat.nr_samples = dst->nr_samples;
      templat.nr_storage_samples = dst->nr_storage_samples;
      templat.usage = PIPE_USAGE_DEFAULT;
      templat.bind = PIPE_BIND_RENDER_TARGET;
      struct pipe_resource *tmp = NULL;
      if (util_format_get_blocksize(surface->format) == util_format_get_blocksize(dst->format) &&
          screen->is_format_supported(screen, templat.format, templat.target, templat.nr_samples,
                                      templat.nr_storage_samples, templat.bind))
         tmp = screen->resource_create(screen, &templat);
      if (!tmp) {
         static volatile LONG s_log;
         if (InterlockedIncrement(&s_log) <= 8)
            DebugPrintf("SUNXI_UMD[pid=%lu]: ClearView: no temporary image for %s %dx%d, rectangle not cleared\n",
                        GetCurrentProcessId(), util_format_name(surface->format), x1 - x0, y1 - y0);
         continue;
      }
      struct pipe_surface tmpSurface;
      memset(&tmpSurface, 0, sizeof tmpSurface);
      pipe_resource_reference(&tmpSurface.texture, tmp);
      tmpSurface.format = tmp->format;
      SunxiClearView(pDevice, &tmpSurface, PIPE_CLEAR_COLOR0, &clear_color, 0.0, 0);
      pipe_resource_reference(&tmpSurface.texture, NULL);

      struct pipe_box box;
      u_box_3d(0, 0, 0, x1 - x0, y1 - y0, 1, &box);
      for (unsigned layer = surface->first_layer; layer <= surface->last_layer; ++layer)
         pipe->resource_copy_region(pipe, dst, surface->level, x0, y0, layer, tmp, 0, &box);
      pipe_resource_reference(&tmp, NULL);
      cleared = true;
   }

   if (cleared)
      SunxiRtvCleared(hDevice, hRenderTargetView);
}
#endif


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateDepthStencilViewSize --
 *
 *    The CalcPrivateDepthStencilViewSize function determines the size
 *    of the user-mode display driver's private region of memory
 *    (that is, the size of internal driver structures, not the size
 *    of the resource video memory) for a depth stencil view.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateDepthStencilViewSize(
   D3D10DDI_HDEVICE hDevice,                                               // IN
   __in const D3D10DDIARG_CREATEDEPTHSTENCILVIEW *pCreateDepthStencilView) // IN
{
   return sizeof(DepthStencilView);
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateDepthStencilView --
 *
 *    The CreateDepthStencilView function creates a depth stencil view.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreateDepthStencilView(
   D3D10DDI_HDEVICE hDevice,                                               // IN
   __in const D3D10DDIARG_CREATEDEPTHSTENCILVIEW *pCreateDepthStencilView, // IN
   D3D10DDI_HDEPTHSTENCILVIEW hDepthStencilView,                           // IN
   D3D10DDI_HRTDEPTHSTENCILVIEW hRTDepthStencilView)                       // IN
{
   LOG_ENTRYPOINT();

   struct pipe_resource *resource = CastPipeResource(pCreateDepthStencilView->hDrvResource);
   DepthStencilView *pDSView = CastDepthStencilView(hDepthStencilView);

   struct pipe_surface desc;

   memset(&desc, 0, sizeof desc);
   pipe_resource_reference(&desc.texture, resource);
   desc.format = FormatTranslate(pCreateDepthStencilView->Format, true);

   switch (pCreateDepthStencilView->ResourceDimension) {
   case D3D10DDIRESOURCE_TEXTURE1D:
      ASSERT(pCreateDepthStencilView->Tex1D.ArraySize != (UINT)-1);
      desc.level = pCreateDepthStencilView->Tex1D.MipSlice;
      desc.first_layer = pCreateDepthStencilView->Tex1D.FirstArraySlice;
      desc.last_layer = pCreateDepthStencilView->Tex1D.ArraySize - 1 +
                                 desc.first_layer;
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      ASSERT(pCreateDepthStencilView->Tex2D.ArraySize != (UINT)-1);
      desc.level = pCreateDepthStencilView->Tex2D.MipSlice;
      desc.first_layer = pCreateDepthStencilView->Tex2D.FirstArraySlice;
      desc.last_layer = pCreateDepthStencilView->Tex2D.ArraySize - 1 +
                                 desc.first_layer;
      break;
   case D3D10DDIRESOURCE_TEXTURECUBE:
      ASSERT(pCreateDepthStencilView->TexCube.ArraySize != (UINT)-1);
      desc.level = pCreateDepthStencilView->TexCube.MipSlice;
      desc.first_layer = pCreateDepthStencilView->TexCube.FirstArraySlice;
      desc.last_layer = pCreateDepthStencilView->TexCube.ArraySize - 1 +
                                 desc.first_layer;
      break;
   default:
      ASSERT(0);
      return;
   }

   pDSView->surface = desc;
   pDSView->read_only = 0;   /* CreateDepthStencilView11 */
}


/*
 * ----------------------------------------------------------------------
 *
 * DestroyDepthStencilView --
 *
 *    The DestroyDepthStencilView function destroys the specified
 *    depth stencil view object. The depth stencil view object can
 *    be destoyed only if it is not currently bound to a display device.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DestroyDepthStencilView(D3D10DDI_HDEVICE hDevice,                       // IN
                        D3D10DDI_HDEPTHSTENCILVIEW hDepthStencilView)   // IN
{
   LOG_ENTRYPOINT();

   DepthStencilView *pDSView = CastDepthStencilView(hDepthStencilView);

   pipe_resource_reference(&pDSView->surface.texture, NULL);
}


/*
 * ----------------------------------------------------------------------
 *
 * ClearDepthStencilView --
 *
 *    The ClearDepthStencilView function clears the specified
 *    currently bound depth-stencil view.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
ClearDepthStencilView(D3D10DDI_HDEVICE hDevice,                      // IN
                      D3D10DDI_HDEPTHSTENCILVIEW hDepthStencilView,  // IN
                      UINT Flags,                                    // IN
                      FLOAT Depth,                                   // IN
                      UINT8 Stencil)                                 // IN
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_BIND);

   struct pipe_context *pipe = CastPipeContext(hDevice);
   struct pipe_surface *surface = CastPipeDepthStencilView(hDepthStencilView);

   unsigned flags = 0;
   if (Flags & D3D10_DDI_CLEAR_DEPTH) {
      flags |= PIPE_CLEAR_DEPTH;
   }
   if (Flags & D3D10_DDI_CLEAR_STENCIL) {
      flags |= PIPE_CLEAR_STENCIL;
   }

   if (pipe->clear_depth_stencil)
      pipe->clear_depth_stencil(pipe,
                                surface,
                                flags,
                                Depth,
                                Stencil,
                                0, 0,
                                pipe_surface_width(surface),
                                pipe_surface_height(surface),
                                true);
   else if (flags)
      SunxiClearView(CastDevice(hDevice), surface, flags, NULL, Depth, Stencil);
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateBlendStateSize --
 *
 *    The CalcPrivateBlendStateSize function determines the size of
 *    the user-mode display driver's private region of memory (that
 *    is, the size of internal driver structures, not the size of
 *    the resource video memory) for a blend state.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateBlendStateSize(D3D10DDI_HDEVICE hDevice,                     // IN
                          __in const D3D10_DDI_BLEND_DESC *pBlendDesc)  // IN
{
   return sizeof(BlendState);
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateBlendStateSize1 --
 *
 *    The CalcPrivateBlendStateSize1 function determines the size of
 *    the user-mode display driver's private region of memory (that
 *    is, the size of internal driver structures, not the size of
 *    the resource video memory) for a blend state.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateBlendStateSize1(D3D10DDI_HDEVICE hDevice,                     // IN
                           __in const D3D10_1_DDI_BLEND_DESC *pBlendDesc)  // IN
{
   return sizeof(BlendState);
}


/*
 * ----------------------------------------------------------------------
 *
 * translateBlendOp --
 *
 *   Translate blend function from svga3d to gallium representation.
 *
 * ----------------------------------------------------------------------
 */
static uint
translateBlendOp(D3D10_DDI_BLEND_OP op)
{
   switch (op) {
   case D3D10_DDI_BLEND_OP_ADD:
      return PIPE_BLEND_ADD;
   case D3D10_DDI_BLEND_OP_SUBTRACT:
      return PIPE_BLEND_SUBTRACT;
   case D3D10_DDI_BLEND_OP_REV_SUBTRACT:
      return PIPE_BLEND_REVERSE_SUBTRACT;
   case D3D10_DDI_BLEND_OP_MIN:
      return PIPE_BLEND_MIN;
   case D3D10_DDI_BLEND_OP_MAX:
      return PIPE_BLEND_MAX;
   default:
      assert(0);
      return PIPE_BLEND_ADD;
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * translateBlend --
 *
 *   Translate blend factor from svga3d to gallium representation.
 *
 * ----------------------------------------------------------------------
 */
static uint
translateBlend(Device *pDevice,
               D3D10_DDI_BLEND blend)
{
   if (!pDevice->max_dual_source_render_targets) {
      switch (blend) {
      case D3D10_DDI_BLEND_SRC1_COLOR:
      case D3D10_DDI_BLEND_SRC1_ALPHA:
         return PIPE_BLENDFACTOR_ZERO;
      case D3D10_DDI_BLEND_INV_SRC1_COLOR:
      case D3D10_DDI_BLEND_INV_SRC1_ALPHA:
         return PIPE_BLENDFACTOR_ONE;
      default:
         break;
      }
   }

   switch (blend) {
   case D3D10_DDI_BLEND_ZERO:
      return PIPE_BLENDFACTOR_ZERO;
   case D3D10_DDI_BLEND_ONE:
      return PIPE_BLENDFACTOR_ONE;
   case D3D10_DDI_BLEND_SRC_COLOR:
      return PIPE_BLENDFACTOR_SRC_COLOR;
   case D3D10_DDI_BLEND_INV_SRC_COLOR:
      return PIPE_BLENDFACTOR_INV_SRC_COLOR;
   case D3D10_DDI_BLEND_SRC_ALPHA:
      return PIPE_BLENDFACTOR_SRC_ALPHA;
   case D3D10_DDI_BLEND_INV_SRC_ALPHA:
      return PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   case D3D10_DDI_BLEND_DEST_ALPHA:
      return PIPE_BLENDFACTOR_DST_ALPHA;
   case D3D10_DDI_BLEND_INV_DEST_ALPHA:
      return PIPE_BLENDFACTOR_INV_DST_ALPHA;
   case D3D10_DDI_BLEND_DEST_COLOR:
      return PIPE_BLENDFACTOR_DST_COLOR;
   case D3D10_DDI_BLEND_INV_DEST_COLOR:
      return PIPE_BLENDFACTOR_INV_DST_COLOR;
   case D3D10_DDI_BLEND_SRC_ALPHASAT:
      return PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE;
   case D3D10_DDI_BLEND_BLEND_FACTOR:
      return PIPE_BLENDFACTOR_CONST_COLOR;
   case D3D10_DDI_BLEND_INVBLEND_FACTOR:
      return PIPE_BLENDFACTOR_INV_CONST_COLOR;
   case D3D10_DDI_BLEND_SRC1_COLOR:
      return PIPE_BLENDFACTOR_SRC1_COLOR;
   case D3D10_DDI_BLEND_INV_SRC1_COLOR:
      return PIPE_BLENDFACTOR_INV_SRC1_COLOR;
   case D3D10_DDI_BLEND_SRC1_ALPHA:
      return PIPE_BLENDFACTOR_SRC1_ALPHA;
   case D3D10_DDI_BLEND_INV_SRC1_ALPHA:
      return PIPE_BLENDFACTOR_INV_SRC1_ALPHA;
   default:
      assert(0);
      return PIPE_BLENDFACTOR_ONE;
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateBlendState --
 *
 *    The CreateBlendState function creates a blend state.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreateBlendState(D3D10DDI_HDEVICE hDevice,                     // IN
                 __in const D3D10_DDI_BLEND_DESC *pBlendDesc,  // IN
                 D3D10DDI_HBLENDSTATE hBlendState,             // IN
                 D3D10DDI_HRTBLENDSTATE hRTBlendState)         // IN
{
   unsigned i;

   LOG_ENTRYPOINT();

   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;
   BlendState *pBlendState = CastBlendState(hBlendState);

   struct pipe_blend_state state;
   memset(&state, 0, sizeof state);

   for (i = 0; i < MIN2(PIPE_MAX_COLOR_BUFS, D3D10_DDI_SIMULTANEOUS_RENDER_TARGET_COUNT); ++i) {
      state.rt[i].blend_enable = pBlendDesc->BlendEnable[i];
      state.rt[i].colormask = pBlendDesc->RenderTargetWriteMask[i];

      if (pBlendDesc->BlendEnable[0] != pBlendDesc->BlendEnable[i] ||
          pBlendDesc->RenderTargetWriteMask[0] != pBlendDesc->RenderTargetWriteMask[i]) {
         state.independent_blend_enable = 1;
      }
   }

   state.rt[0].rgb_func = translateBlendOp(pBlendDesc->BlendOp);
   if (pBlendDesc->BlendOp == D3D10_DDI_BLEND_OP_MIN ||
       pBlendDesc->BlendOp == D3D10_DDI_BLEND_OP_MAX) {
      state.rt[0].rgb_src_factor = PIPE_BLENDFACTOR_ONE;
      state.rt[0].rgb_dst_factor = PIPE_BLENDFACTOR_ONE;
   } else {
      state.rt[0].rgb_src_factor = translateBlend(pDevice, pBlendDesc->SrcBlend);
      state.rt[0].rgb_dst_factor = translateBlend(pDevice, pBlendDesc->DestBlend);
   }

   state.rt[0].alpha_func = translateBlendOp(pBlendDesc->BlendOpAlpha);
   if (pBlendDesc->BlendOpAlpha == D3D10_DDI_BLEND_OP_MIN ||
       pBlendDesc->BlendOpAlpha == D3D10_DDI_BLEND_OP_MAX) {
      state.rt[0].alpha_src_factor = PIPE_BLENDFACTOR_ONE;
      state.rt[0].alpha_dst_factor = PIPE_BLENDFACTOR_ONE;
   } else {
      state.rt[0].alpha_src_factor = translateBlend(pDevice, pBlendDesc->SrcBlendAlpha);
      state.rt[0].alpha_dst_factor = translateBlend(pDevice, pBlendDesc->DestBlendAlpha);
   }

   /*
    * Propagate to all the other rendertargets
    */
   for (i = 1; i < MIN2(PIPE_MAX_COLOR_BUFS, D3D10_DDI_SIMULTANEOUS_RENDER_TARGET_COUNT); ++i) {
      state.rt[i].rgb_func = state.rt[0].rgb_func;
      state.rt[i].rgb_src_factor = state.rt[0].rgb_src_factor;
      state.rt[i].rgb_dst_factor = state.rt[0].rgb_dst_factor;
      state.rt[i].alpha_func = state.rt[0].alpha_func;
      state.rt[i].alpha_src_factor = state.rt[0].alpha_src_factor;
      state.rt[i].alpha_dst_factor = state.rt[0].alpha_dst_factor;
   }

   state.alpha_to_coverage = pBlendDesc->AlphaToCoverageEnable;

   pBlendState->sunxi_desc = state;
   pBlendState->alpha_handle = NULL;
   pBlendState->alpha_targets = 0;
   pBlendState->handle = pipe->create_blend_state(pipe, &state);
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateBlendState1 --
 *
 *    The CreateBlendState1 function creates a blend state.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreateBlendState1(D3D10DDI_HDEVICE hDevice,                     // IN
                  __in const D3D10_1_DDI_BLEND_DESC *pBlendDesc,  // IN
                  D3D10DDI_HBLENDSTATE hBlendState,             // IN
                  D3D10DDI_HRTBLENDSTATE hRTBlendState)         // IN
{
   unsigned i;

   LOG_ENTRYPOINT();

   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;
   BlendState *pBlendState = CastBlendState(hBlendState);

   struct pipe_blend_state state;
   memset(&state, 0, sizeof state);

   state.alpha_to_coverage = pBlendDesc->AlphaToCoverageEnable;
   state.independent_blend_enable = pBlendDesc->IndependentBlendEnable;

   for (i = 0; i < MIN2(PIPE_MAX_COLOR_BUFS, D3D10_DDI_SIMULTANEOUS_RENDER_TARGET_COUNT); ++i) {
      state.rt[i].blend_enable = pBlendDesc->RenderTarget[i].BlendEnable;
      state.rt[i].colormask = pBlendDesc->RenderTarget[i].RenderTargetWriteMask;

      state.rt[i].rgb_func = translateBlendOp(pBlendDesc->RenderTarget[i].BlendOp);
      if (pBlendDesc->RenderTarget[i].BlendOp == D3D10_DDI_BLEND_OP_MIN ||
          pBlendDesc->RenderTarget[i].BlendOp == D3D10_DDI_BLEND_OP_MAX) {
         state.rt[i].rgb_src_factor = PIPE_BLENDFACTOR_ONE;
         state.rt[i].rgb_dst_factor = PIPE_BLENDFACTOR_ONE;
      } else {
         state.rt[i].rgb_src_factor = translateBlend(pDevice, pBlendDesc->RenderTarget[i].SrcBlend);
         state.rt[i].rgb_dst_factor = translateBlend(pDevice, pBlendDesc->RenderTarget[i].DestBlend);
      }

      state.rt[i].alpha_func = translateBlendOp(pBlendDesc->RenderTarget[i].BlendOpAlpha);
      if (pBlendDesc->RenderTarget[i].BlendOpAlpha == D3D10_DDI_BLEND_OP_MIN ||
          pBlendDesc->RenderTarget[i].BlendOpAlpha == D3D10_DDI_BLEND_OP_MAX) {
         state.rt[i].alpha_src_factor = PIPE_BLENDFACTOR_ONE;
         state.rt[i].alpha_dst_factor = PIPE_BLENDFACTOR_ONE;
      } else {
         state.rt[i].alpha_src_factor = translateBlend(pDevice, pBlendDesc->RenderTarget[i].SrcBlendAlpha);
         state.rt[i].alpha_dst_factor = translateBlend(pDevice, pBlendDesc->RenderTarget[i].DestBlendAlpha);
      }
   }

   pBlendState->sunxi_desc = state;
   pBlendState->alpha_handle = NULL;
   pBlendState->alpha_targets = 0;
   pBlendState->handle = pipe->create_blend_state(pipe, &state);
}

#if SUPPORT_D3D11
static unsigned
translateLogicOp(D3D11_1_DDI_LOGIC_OP op)
{
   switch (op) {
   case D3D11_1_DDI_LOGIC_OP_CLEAR:         return PIPE_LOGICOP_CLEAR;
   case D3D11_1_DDI_LOGIC_OP_SET:           return PIPE_LOGICOP_SET;
   case D3D11_1_DDI_LOGIC_OP_COPY:          return PIPE_LOGICOP_COPY;
   case D3D11_1_DDI_LOGIC_OP_COPY_INVERTED: return PIPE_LOGICOP_COPY_INVERTED;
   case D3D11_1_DDI_LOGIC_OP_NOOP:          return PIPE_LOGICOP_NOOP;
   case D3D11_1_DDI_LOGIC_OP_INVERT:        return PIPE_LOGICOP_INVERT;
   case D3D11_1_DDI_LOGIC_OP_AND:           return PIPE_LOGICOP_AND;
   case D3D11_1_DDI_LOGIC_OP_NAND:          return PIPE_LOGICOP_NAND;
   case D3D11_1_DDI_LOGIC_OP_OR:            return PIPE_LOGICOP_OR;
   case D3D11_1_DDI_LOGIC_OP_NOR:           return PIPE_LOGICOP_NOR;
   case D3D11_1_DDI_LOGIC_OP_XOR:           return PIPE_LOGICOP_XOR;
   case D3D11_1_DDI_LOGIC_OP_EQUIV:         return PIPE_LOGICOP_EQUIV;
   case D3D11_1_DDI_LOGIC_OP_AND_REVERSE:   return PIPE_LOGICOP_AND_REVERSE;
   case D3D11_1_DDI_LOGIC_OP_AND_INVERTED:  return PIPE_LOGICOP_AND_INVERTED;
   case D3D11_1_DDI_LOGIC_OP_OR_REVERSE:    return PIPE_LOGICOP_OR_REVERSE;
   case D3D11_1_DDI_LOGIC_OP_OR_INVERTED:   return PIPE_LOGICOP_OR_INVERTED;
   default:                                 return PIPE_LOGICOP_COPY;
   }
}

void
CreateBlendStateWithLogicOp(D3D10DDI_HDEVICE hDevice,
                            const D3D11_1_DDI_BLEND_DESC *pBlendDesc,
                            D3D10DDI_HBLENDSTATE hBlendState)
{
   LOG_ENTRYPOINT();

   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;
   BlendState *pBlendState = CastBlendState(hBlendState);

   struct pipe_blend_state state;
   memset(&state, 0, sizeof state);

   state.alpha_to_coverage = pBlendDesc->AlphaToCoverageEnable;
   state.independent_blend_enable = pBlendDesc->IndependentBlendEnable;
   if (pBlendDesc->RenderTarget[0].LogicOpEnable) {
      state.logicop_enable = 1;
      state.logicop_func = translateLogicOp(pBlendDesc->RenderTarget[0].LogicOp);
   }

   for (unsigned i = 0; i < MIN2(PIPE_MAX_COLOR_BUFS, D3D10_DDI_SIMULTANEOUS_RENDER_TARGET_COUNT); ++i) {
      const D3D11_1_DDI_RENDER_TARGET_BLEND_DESC &rt = pBlendDesc->RenderTarget[i];
      state.rt[i].blend_enable = rt.BlendEnable;
      state.rt[i].colormask = rt.RenderTargetWriteMask;

      state.rt[i].rgb_func = translateBlendOp(rt.BlendOp);
      if (rt.BlendOp == D3D10_DDI_BLEND_OP_MIN ||
          rt.BlendOp == D3D10_DDI_BLEND_OP_MAX) {
         state.rt[i].rgb_src_factor = PIPE_BLENDFACTOR_ONE;
         state.rt[i].rgb_dst_factor = PIPE_BLENDFACTOR_ONE;
      } else {
         state.rt[i].rgb_src_factor = translateBlend(pDevice, rt.SrcBlend);
         state.rt[i].rgb_dst_factor = translateBlend(pDevice, rt.DestBlend);
      }

      state.rt[i].alpha_func = translateBlendOp(rt.BlendOpAlpha);
      if (rt.BlendOpAlpha == D3D10_DDI_BLEND_OP_MIN ||
          rt.BlendOpAlpha == D3D10_DDI_BLEND_OP_MAX) {
         state.rt[i].alpha_src_factor = PIPE_BLENDFACTOR_ONE;
         state.rt[i].alpha_dst_factor = PIPE_BLENDFACTOR_ONE;
      } else {
         state.rt[i].alpha_src_factor = translateBlend(pDevice, rt.SrcBlendAlpha);
         state.rt[i].alpha_dst_factor = translateBlend(pDevice, rt.DestBlendAlpha);
      }
   }

   pBlendState->sunxi_desc = state;
   pBlendState->alpha_handle = NULL;
   pBlendState->alpha_targets = 0;
   pBlendState->handle = pipe->create_blend_state(pipe, &state);
}
#endif


/*
 * ----------------------------------------------------------------------
 *
 * DestroyBlendState --
 *
 *    The DestroyBlendState function destroys the specified blend
 *    state object. The blend state object can be destoyed only if
 *    it is not currently bound to a display device.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DestroyBlendState(D3D10DDI_HDEVICE hDevice,           // IN
                  D3D10DDI_HBLENDSTATE hBlendState)   // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   BlendState *pBlendState = CastBlendState(hBlendState);

   Device *pDevice = CastDevice(hDevice);
   if (pDevice->sunxi_blend == pBlendState)
      pDevice->sunxi_blend = NULL;
   pipe->delete_blend_state(pipe, pBlendState->handle);
   if (pBlendState->alpha_handle)
      pipe->delete_blend_state(pipe, pBlendState->alpha_handle);
   pBlendState->alpha_handle = NULL;
}


/* The factor of the alpha equation for a target whose alpha is in red. */
unsigned
AlphaFactorInRed(unsigned factor)
{
   switch (factor) {
   case PIPE_BLENDFACTOR_DST_ALPHA: return PIPE_BLENDFACTOR_DST_COLOR;
   case PIPE_BLENDFACTOR_INV_DST_ALPHA: return PIPE_BLENDFACTOR_INV_DST_COLOR;
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE: return PIPE_BLENDFACTOR_ONE;
   case PIPE_BLENDFACTOR_CONST_COLOR: return PIPE_BLENDFACTOR_CONST_ALPHA;
   case PIPE_BLENDFACTOR_INV_CONST_COLOR: return PIPE_BLENDFACTOR_INV_CONST_ALPHA;
   case PIPE_BLENDFACTOR_SRC1_COLOR: return PIPE_BLENDFACTOR_SRC1_ALPHA;
   case PIPE_BLENDFACTOR_INV_SRC1_COLOR: return PIPE_BLENDFACTOR_INV_SRC1_ALPHA;
   default: return factor;
   }
}


/*
 * Bind the bound blend state, or its variant for the bound A8_UNORM render
 * targets (Device::alpha_targets).
 */
void
BindBlendState(Device *pDevice)
{
   struct pipe_context *pipe = pDevice->pipe;
   BlendState *blend = pDevice->sunxi_blend;
   void *state = blend ? blend->handle : NULL;
   const unsigned targets = pDevice->alpha_targets;
   void *old = NULL;

   if (blend && targets) {
      if (blend->alpha_targets != targets) {
         struct pipe_blend_state desc = blend->sunxi_desc;
         if (!desc.independent_blend_enable)
            for (unsigned i = 1; i < ARRAY_SIZE(desc.rt); i++)
               desc.rt[i] = desc.rt[0];
         u_foreach_bit(i, targets) {
            struct pipe_rt_blend_state *rt = &desc.rt[i];
            rt->rgb_func = rt->alpha_func;
            rt->rgb_src_factor = AlphaFactorInRed(rt->alpha_src_factor);
            rt->rgb_dst_factor = AlphaFactorInRed(rt->alpha_dst_factor);
            rt->colormask = rt->colormask & PIPE_MASK_A ? PIPE_MASK_R : 0;
         }
         desc.independent_blend_enable = 1;
         old = blend->alpha_handle;
         blend->alpha_handle = pipe->create_blend_state(pipe, &desc);
         blend->alpha_targets = targets;
      }
      if (blend->alpha_handle)
         state = blend->alpha_handle;
   }

   pipe->bind_blend_state(pipe, state);
   if (old)
      pipe->delete_blend_state(pipe, old);
}


/*
 * ----------------------------------------------------------------------
 *
 * SetBlendState --
 *
 *    The SetBlendState function sets a blend state.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
SetBlendState(D3D10DDI_HDEVICE hDevice,      // IN
              D3D10DDI_HBLENDSTATE hState,   // IN
              const FLOAT pBlendFactor[4],   // IN
              UINT SampleMask)               // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   void *state = CastPipeBlendState(hState);

   Device *pDevice = CastDevice(hDevice);
   pDevice->sunxi_blend = state ? CastBlendState(hState) : NULL;
   BindBlendState(pDevice);
   memcpy(pDevice->sunxi_blend_color, pBlendFactor, sizeof(pDevice->sunxi_blend_color));

   struct pipe_blend_color color;
   color.color[0] = pBlendFactor[0];
   color.color[1] = pBlendFactor[1];
   color.color[2] = pBlendFactor[2];
   color.color[3] = pBlendFactor[3];

   pipe->set_blend_color(pipe, &color);

   pipe->set_sample_mask(pipe, SampleMask);
   pDevice->sample_mask = SampleMask;

   if (pDevice->sunxi_blend) {
      const struct pipe_blend_state *b = &pDevice->sunxi_blend->sunxi_desc;
      SunxiDrawLog("SetBlend %p rt0 en=%u mask=0x%x rgb=%u:%u,%u a=%u:%u,%u a2c=%u indep=%u factor=%.2f,%.2f,%.2f,%.2f samplemask=0x%x\n",
                   state, b->rt[0].blend_enable, b->rt[0].colormask, b->rt[0].rgb_func, b->rt[0].rgb_src_factor,
                   b->rt[0].rgb_dst_factor, b->rt[0].alpha_func, b->rt[0].alpha_src_factor, b->rt[0].alpha_dst_factor,
                   b->alpha_to_coverage, b->independent_blend_enable, pBlendFactor[0], pBlendFactor[1], pBlendFactor[2],
                   pBlendFactor[3], SampleMask);
   } else {
      SunxiDrawLog("SetBlend NULL samplemask=0x%x\n", SampleMask);
   }
}


/*
 * The bound depth stencil state, without the writes that the bound view does
 * not allow (D3D11_DSV_READ_ONLY_DEPTH / _STENCIL: such an image may be
 * sampled by the same draw).
 */
static void
BindDepthStencilState(Device *pDevice)
{
   struct pipe_context *pipe = pDevice->pipe;
   DepthStencilState *dsa = pDevice->dsa_state;
   void *state = dsa ? dsa->handle : NULL;
   const unsigned read_only = pDevice->dsv_read_only & 3u;
   if (dsa && read_only) {
      if (!dsa->read_only[read_only]) {
         struct pipe_depth_stencil_alpha_state desc = dsa->desc;
         if (read_only & 1u)
            desc.depth_writemask = 0;
         if (read_only & 2u)
            desc.stencil[0].writemask = desc.stencil[1].writemask = 0;
         dsa->read_only[read_only] = pipe->create_depth_stencil_alpha_state(pipe, &desc);
      }
      if (dsa->read_only[read_only])
         state = dsa->read_only[read_only];
   }
   pipe->bind_depth_stencil_alpha_state(pipe, state);
   pDevice->dsa_current = state;
}


/*
 * ----------------------------------------------------------------------
 *
 * SetRenderTargets --
 *
 *    Set the rendertargets.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
SetRenderTargets(D3D10DDI_HDEVICE hDevice,                              // IN
                 __in_ecount (NumViews)
                  const D3D10DDI_HRENDERTARGETVIEW *phRenderTargetView, // IN
                 UINT RTargets,                                         // IN
                 UINT ClearTargets,                                     // IN
                 D3D10DDI_HDEPTHSTENCILVIEW hDepthStencilView)          // IN
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_BIND);

   Device *pDevice = CastDevice(hDevice);

   struct pipe_context *pipe = pDevice->pipe;

   if (pDevice->has_wddm_context) {
      for (unsigned i = 0; i < PIPE_MAX_COLOR_BUFS; ++i) {
         Resource *oldRt = pDevice->rt_resources[i];
         /* Swap chain buffers are published at Present only: a mid-frame
          * copy showed half-composed DWM frames over RDP. */
         if (oldRt && oldRt->hAllocation && oldRt->wddm_shared &&
             oldRt->wddm_dirty && !oldRt->wddm_present) {
            pipe->flush(pipe, NULL, 0);
            SunxiWddmSyncResourceToAlloc(pDevice, oldRt);
         }
      }
   }

   pDevice->fb.nr_cbufs = 0;
   unsigned alpha_targets = 0;
   for (unsigned i = 0; i < RTargets; ++i) {
      RenderTargetView *rtv = CastRenderTargetView(phRenderTargetView[i]);
      SunxiRtvFollowResource(rtv);
      struct pipe_surface *psurf = rtv ? &rtv->surface : NULL;
      pDevice->rt_resources[i] = rtv ? rtv->owner_resource : NULL;
      pipe_resource_reference(&pDevice->fb.cbufs[i].texture,
                              psurf && psurf->texture ? psurf->texture : NULL);
      if (psurf && psurf->texture) {
         pDevice->fb.nr_cbufs = i + 1;
         pDevice->fb.cbufs[i] = *psurf;
         alpha_targets |= rtv->alpha ? 1u << i : 0;
      }
   }

   for (unsigned i = RTargets; i < PIPE_MAX_COLOR_BUFS; ++i) {
      pDevice->rt_resources[i] = NULL;
      pipe_resource_reference(&pDevice->fb.cbufs[i].texture, NULL);
   }

   struct pipe_surface *zsbuf = CastPipeDepthStencilView(hDepthStencilView);
   pipe_resource_reference(&pDevice->fb.zsbuf.texture, zsbuf && zsbuf->texture ? zsbuf->texture : NULL);
   if(zsbuf && zsbuf->texture) {
      pDevice->fb.zsbuf = *zsbuf;
   }

   /*
    * Calculate the width/height fields for this framebuffer.  D3D10
    * actually specifies that they be identical for all bound views.
    */
   unsigned width, height;
   util_framebuffer_min_size(&pDevice->fb, &width, &height);
   pDevice->fb.width = width;
   pDevice->fb.height = height;

   pipe->set_framebuffer_state(pipe, &pDevice->fb);

   if (pDevice->alpha_targets != alpha_targets) {
      pDevice->alpha_targets = alpha_targets;   /* the pixel shader: BindPixelShader, at the draw */
      BindBlendState(pDevice);
   }

   const unsigned read_only = zsbuf && zsbuf->texture ? CastDepthStencilView(hDepthStencilView)->read_only : 0;
   if (pDevice->dsv_read_only != read_only) {
      pDevice->dsv_read_only = read_only;
      BindDepthStencilState(pDevice);
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateDepthStencilStateSize --
 *
 *    The CalcPrivateDepthStencilStateSize function determines the size
 *    of the user-mode display driver's private region of memory (that
 *    is, the size of internal driver structures, not the size of the
 *    resource video memory) for a depth stencil state.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateDepthStencilStateSize(
   D3D10DDI_HDEVICE hDevice,                                   // IN
   __in const D3D10_DDI_DEPTH_STENCIL_DESC *pDepthStencilDesc) // IN
{
   return sizeof(DepthStencilState);
}


/*
 * ----------------------------------------------------------------------
 *
 * translateComparison --
 *
 *   Translate comparison function from DX10 to gallium representation.
 *
 * ----------------------------------------------------------------------
 */
static uint
translateComparison(D3D10_DDI_COMPARISON_FUNC Func)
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


/*
 * ----------------------------------------------------------------------
 *
 * translateStencilOp --
 *
 *   Translate stencil op from DX10 to gallium representation.
 *
 * ----------------------------------------------------------------------
 */
static uint
translateStencilOp(D3D10_DDI_STENCIL_OP StencilOp)
{
   switch (StencilOp) {
   case D3D10_DDI_STENCIL_OP_KEEP:
      return PIPE_STENCIL_OP_KEEP;
   case D3D10_DDI_STENCIL_OP_ZERO:
      return PIPE_STENCIL_OP_ZERO;
   case D3D10_DDI_STENCIL_OP_REPLACE:
      return PIPE_STENCIL_OP_REPLACE;
   case D3D10_DDI_STENCIL_OP_INCR_SAT:
      return PIPE_STENCIL_OP_INCR;
   case D3D10_DDI_STENCIL_OP_DECR_SAT:
      return PIPE_STENCIL_OP_DECR;
   case D3D10_DDI_STENCIL_OP_INVERT:
      return PIPE_STENCIL_OP_INVERT;
   case D3D10_DDI_STENCIL_OP_INCR:
      return PIPE_STENCIL_OP_INCR_WRAP;
   case D3D10_DDI_STENCIL_OP_DECR:
      return PIPE_STENCIL_OP_DECR_WRAP;
   default:
      assert(0);
      return PIPE_STENCIL_OP_KEEP;
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateDepthStencilState --
 *
 *    The CreateDepthStencilState function creates a depth stencil state.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreateDepthStencilState(
   D3D10DDI_HDEVICE hDevice,                                   // IN
   __in const D3D10_DDI_DEPTH_STENCIL_DESC *pDepthStencilDesc, // IN
   D3D10DDI_HDEPTHSTENCILSTATE hDepthStencilState,             // IN
   D3D10DDI_HRTDEPTHSTENCILSTATE hRTDepthStencilState)         // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   DepthStencilState *pDepthStencilState = CastDepthStencilState(hDepthStencilState);

   struct pipe_depth_stencil_alpha_state state;
   memset(&state, 0, sizeof state);

   /* Depth. */
   state.depth_enabled = (pDepthStencilDesc->DepthEnable ? 1 : 0);
   state.depth_writemask = (pDepthStencilDesc->DepthWriteMask ? 1 : 0);
   state.depth_func = translateComparison(pDepthStencilDesc->DepthFunc);

   /* Stencil. */
   if (pDepthStencilDesc->StencilEnable) {
      struct pipe_stencil_state *face0 = &state.stencil[0];
      struct pipe_stencil_state *face1 = &state.stencil[1];

      face0->enabled   = 1;
      face0->func      = translateComparison(pDepthStencilDesc->FrontFace.StencilFunc);
      face0->fail_op   = translateStencilOp(pDepthStencilDesc->FrontFace.StencilFailOp);
      face0->zpass_op  = translateStencilOp(pDepthStencilDesc->FrontFace.StencilPassOp);
      face0->zfail_op  = translateStencilOp(pDepthStencilDesc->FrontFace.StencilDepthFailOp);
      face0->valuemask = pDepthStencilDesc->StencilReadMask;
      face0->writemask = pDepthStencilDesc->StencilWriteMask;

      face1->enabled   = 1;
      face1->func      = translateComparison(pDepthStencilDesc->BackFace.StencilFunc);
      face1->fail_op   = translateStencilOp(pDepthStencilDesc->BackFace.StencilFailOp);
      face1->zpass_op  = translateStencilOp(pDepthStencilDesc->BackFace.StencilPassOp);
      face1->zfail_op  = translateStencilOp(pDepthStencilDesc->BackFace.StencilDepthFailOp);
      face1->valuemask = pDepthStencilDesc->StencilReadMask;
      face1->writemask = pDepthStencilDesc->StencilWriteMask;
#if MESA_DEBUG
      if (!pDepthStencilDesc->FrontEnable) {
         ASSERT(face0->func == PIPE_FUNC_ALWAYS);
         ASSERT(face0->fail_op == PIPE_STENCIL_OP_KEEP);
         ASSERT(face0->zpass_op == PIPE_STENCIL_OP_KEEP);
         ASSERT(face0->zfail_op == PIPE_STENCIL_OP_KEEP);
      }

      if (!pDepthStencilDesc->BackEnable) {
         ASSERT(face1->func == PIPE_FUNC_ALWAYS);
         ASSERT(face1->fail_op == PIPE_STENCIL_OP_KEEP);
         ASSERT(face1->zpass_op == PIPE_STENCIL_OP_KEEP);
         ASSERT(face1->zfail_op == PIPE_STENCIL_OP_KEEP);
      }
#endif
   }

   pDepthStencilState->desc = state;
   memset(pDepthStencilState->read_only, 0, sizeof pDepthStencilState->read_only);
   pDepthStencilState->handle =
      pipe->create_depth_stencil_alpha_state(pipe, &state);
   SunxiDrawLog("CreateDSA %p depth=%u write=%u func=%u stencil=%u,%u func=%u,%u masks=0x%x,0x%x\n",
                pDepthStencilState->handle, state.depth_enabled, state.depth_writemask, state.depth_func,
                state.stencil[0].enabled, state.stencil[1].enabled, state.stencil[0].func, state.stencil[1].func,
                state.stencil[0].valuemask, state.stencil[0].writemask);
}


/*
 * ----------------------------------------------------------------------
 *
 * DestroyDepthStencilState --
 *
 *    The DestroyDepthStencilState function destroy a depth stencil state.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DestroyDepthStencilState(D3D10DDI_HDEVICE hDevice,                         // IN
                         D3D10DDI_HDEPTHSTENCILSTATE hDepthStencilState)   // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   DepthStencilState *pDepthStencilState = CastDepthStencilState(hDepthStencilState);

   if (CastDevice(hDevice)->dsa_state == pDepthStencilState) {
      CastDevice(hDevice)->dsa_state = NULL;
      CastDevice(hDevice)->dsa_current = NULL;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(pDepthStencilState->read_only); i++)
      if (pDepthStencilState->read_only[i])
         pipe->delete_depth_stencil_alpha_state(pipe, pDepthStencilState->read_only[i]);
   pipe->delete_depth_stencil_alpha_state(pipe, pDepthStencilState->handle);
}


/*
 * ----------------------------------------------------------------------
 *
 * SetDepthStencilState --
 *
 *    The SetDepthStencilState function sets a depth-stencil state.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
SetDepthStencilState(D3D10DDI_HDEVICE hDevice,           // IN
                     D3D10DDI_HDEPTHSTENCILSTATE hState, // IN
                     UINT StencilRef)                    // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   void *state = CastPipeDepthStencilState(hState);
   struct pipe_stencil_ref psr;

   psr.ref_value[0] = StencilRef;
   psr.ref_value[1] = StencilRef;

   CastDevice(hDevice)->dsa_state = CastDepthStencilState(hState);
   BindDepthStencilState(CastDevice(hDevice));
   pipe->set_stencil_ref(pipe, psr);
   SunxiDrawLog("SetDSA %p ref=%u\n", state, StencilRef);
}
