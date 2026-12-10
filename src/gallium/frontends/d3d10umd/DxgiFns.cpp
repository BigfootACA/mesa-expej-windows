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
 * DxgiFns.cpp --
 *    DXGI related functions.
 */

#include <stdio.h>

#include "DxgiFns.h"
#include "Format.h"
#include "Resource.h"
#include "State.h"

#include "Debug.h"

#include "util/format/u_format.h"
#include "util/u_math.h"


/*
 * ----------------------------------------------------------------------
 *
 * _Present --
 *
 *    This is turned into kernel callbacks rather than directly emitted
 *    as fifo packets.
 *
 * ----------------------------------------------------------------------
 */

HRESULT APIENTRY
_Present(DXGI_DDI_ARG_PRESENT *pPresentData)
{

   LOG_ENTRYPOINT();

   struct Device *device = CastDevice(pPresentData->hDevice);
   Resource *pSrcResource = CastResource(pPresentData->hSurfaceToPresent);
   Resource *pDstResource = pPresentData->hDstResource ? CastResource(pPresentData->hDstResource) : NULL;

   device->pipe->flush(device->pipe, NULL, 0);
   /* New frame: shared sources get refreshed again at their next draw. */
   device->present_serial++;

   if (device->has_wddm_context && device->pDXGIBaseCallbacks &&
       device->pDXGIBaseCallbacks->pfnPresentCb && pSrcResource && pSrcResource->hAllocation) {
      SunxiWddmSyncResourceToAlloc(device, pSrcResource);
      if (pDstResource && pDstResource->resource && pSrcResource->resource) {
         struct pipe_box box;
         box.x = 0;
         box.y = 0;
         box.z = 0;
         box.width = MIN2(pSrcResource->resource->width0, pDstResource->resource->width0);
         box.height = MIN2(pSrcResource->resource->height0, pDstResource->resource->height0);
         box.depth = 1;
         device->pipe->resource_copy_region(device->pipe,
                                            pDstResource->resource, 0,
                                            0, 0, 0,
                                            pSrcResource->resource, 0,
                                            &box);
         device->pipe->flush(device->pipe, NULL, 0);
         if (pDstResource->hAllocation) {
            SunxiWddmSyncResourceToAlloc(device, pDstResource);
         }
      }

      DXGIDDICB_PRESENT presentCb;
      memset(&presentCb, 0, sizeof(presentCb));
      presentCb.hSrcAllocation = pSrcResource->hAllocation;
      presentCb.hDstAllocation = pDstResource ? pDstResource->hAllocation : 0;
      presentCb.pDXGIContext = pPresentData->pDXGIContext;
      presentCb.hContext = device->hContext;
      HRESULT hr = device->pDXGIBaseCallbacks->pfnPresentCb(device->hDevice, &presentCb);
      static LONG s_presentLog = 0;
      if (FAILED(hr) || InterlockedIncrement(&s_presentLog) <= 8) {
         DebugPrintf("SUNXI_UMD[pid=%lu]: _Present src=0x%x dst=0x%x flags=0x%x hr=0x%08lx\n",
                     GetCurrentProcessId(), presentCb.hSrcAllocation, presentCb.hDstAllocation,
                     pPresentData->Flags.Value, (unsigned long)hr);
      }
      return hr;
   }

   device->pipe->screen->flush_frontbuffer(device->pipe->screen, device->pipe,
      pSrcResource->resource, 0, 0, pPresentData->pDXGIContext, 0, NULL);

   return S_OK;
}


/*
 * ----------------------------------------------------------------------
 *
 * _GetGammaCaps --
 *
 *    Return gamma capabilities.
 *
 * ----------------------------------------------------------------------
 */

HRESULT APIENTRY
_GetGammaCaps( DXGI_DDI_ARG_GET_GAMMA_CONTROL_CAPS *GetCaps )
{
   LOG_ENTRYPOINT();

   DXGI_GAMMA_CONTROL_CAPABILITIES *pCaps;

   pCaps = GetCaps->pGammaCapabilities;

   pCaps->ScaleAndOffsetSupported = false;
   pCaps->MinConvertedValue = 0.0;
   pCaps->MaxConvertedValue = 1.0;
   pCaps->NumGammaControlPoints = 17;

   for (UINT i = 0; i < pCaps->NumGammaControlPoints; i++) {
      pCaps->ControlPointPositions[i] = (float)i / (float)(pCaps->NumGammaControlPoints - 1);
   }

   return S_OK;
}


/*
 * ----------------------------------------------------------------------
 *
 * _SetDisplayMode --
 *
 *    Set the resource that is used to scan out to the display.
 *
 * ----------------------------------------------------------------------
 */

HRESULT APIENTRY
_SetDisplayMode( DXGI_DDI_ARG_SETDISPLAYMODE *SetDisplayMode )
{
   LOG_ENTRYPOINT();

   struct Device *device = CastDevice(SetDisplayMode->hDevice);
   Resource *pResource = CastResource(SetDisplayMode->hResource);
   if (device && device->has_wddm_context && pResource && pResource->hAllocation &&
       device->KTCallbacks.pfnSetDisplayModeCb) {
      D3DDDICB_SETDISPLAYMODE sdm;
      memset(&sdm, 0, sizeof(sdm));
      sdm.hPrimaryAllocation = pResource->hAllocation;
      return device->KTCallbacks.pfnSetDisplayModeCb(device->hDevice, &sdm);
   }

   return S_OK;
}


/*
 * ----------------------------------------------------------------------
 *
 * _SetResourcePriority --
 *
 * ----------------------------------------------------------------------
 */

HRESULT APIENTRY
_SetResourcePriority( DXGI_DDI_ARG_SETRESOURCEPRIORITY *SetResourcePriority )
{
   LOG_ENTRYPOINT();

   /* ignore */

   return S_OK;
}


/*
 * ----------------------------------------------------------------------
 *
 * _QueryResourceResidency --
 *
 * ----------------------------------------------------------------------
 */

HRESULT APIENTRY
_QueryResourceResidency( DXGI_DDI_ARG_QUERYRESOURCERESIDENCY *QueryResourceResidency )
{
   LOG_ENTRYPOINT();

   for (UINT i = 0; i < QueryResourceResidency->Resources; ++i) {
      QueryResourceResidency->pStatus[i] = DXGI_DDI_RESIDENCY_FULLY_RESIDENT;
   }

   return S_OK;
}


/*
 * ----------------------------------------------------------------------
 *
 * _RotateResourceIdentities --
 *
 *    Rotate a list of resources by recreating their views with
 *    the updated rotations.
 *
 * ----------------------------------------------------------------------
 */

HRESULT APIENTRY
_RotateResourceIdentities( DXGI_DDI_ARG_ROTATE_RESOURCE_IDENTITIES *RotateResourceIdentities )
{
   LOG_ENTRYPOINT();

   if (RotateResourceIdentities->Resources <= 1) {
      return S_OK;
   }

   struct pipe_context *pipe = CastPipeDevice(RotateResourceIdentities->hDevice);
   struct pipe_screen *screen = pipe->screen;

   struct pipe_resource *resource0 = CastPipeResource(RotateResourceIdentities->pResources[0]);

   assert(resource0);
   LOG_UNSUPPORTED(resource0->last_level);

   /*
    * XXX: Copying is not very efficient, but it is much simpler than the
    * alternative of recreating all views.
    */

   struct pipe_resource *temp_resource;
   temp_resource = screen->resource_create(screen, resource0);
   assert(temp_resource);
   if (!temp_resource) {
      return E_OUTOFMEMORY;
   }

   struct pipe_box src_box;
   src_box.x = 0;
   src_box.y = 0;
   src_box.z = 0;
   src_box.width  = resource0->width0;
   src_box.height = resource0->height0;
   src_box.depth  = resource0->depth0;

   for (UINT i = 0; i < RotateResourceIdentities->Resources + 1; ++i) {
      struct pipe_resource *src_resource;
      struct pipe_resource *dst_resource;

      if (i < RotateResourceIdentities->Resources) {
         src_resource = CastPipeResource(RotateResourceIdentities->pResources[i]);
      } else {
         src_resource = temp_resource;
      }

      if (i > 0) {
         dst_resource = CastPipeResource(RotateResourceIdentities->pResources[i - 1]);
      } else {
         dst_resource = temp_resource;
      }

      assert(dst_resource);
      assert(src_resource);

      pipe->resource_copy_region(pipe,
                                 dst_resource,
                                 0, // dst_level
                                 0, 0, 0, // dst_x,y,z
                                 src_resource,
                                 0, // src_level
                                 &src_box);
   }

   pipe_resource_reference(&temp_resource, NULL);

   /* The WDDM allocations rotate with the pixels (see SunxiWddmRotateIdentities). */
   {
      Resource *rs[32];   /* > DXGI_MAX_SWAP_CHAIN_BUFFERS */
      const UINT n = MIN2(RotateResourceIdentities->Resources, (UINT)ARRAY_SIZE(rs));
      for (UINT i = 0; i < n; ++i) {
         rs[i] = CastResource(RotateResourceIdentities->pResources[i]);
      }
      SunxiWddmRotateIdentities(rs, n);
   }

   return S_OK;
}


/*
 * ----------------------------------------------------------------------
 *
 * _Blt --
 *
 *    Do a blt between two subresources. Apply MSAA resolve, format
 *    conversion and stretching.
 *
 * ----------------------------------------------------------------------
 */

HRESULT APIENTRY
_Blt(DXGI_DDI_ARG_BLT *Blt)
{
   LOG_ENTRYPOINT();

   if (!Blt || !Blt->hDevice || !Blt->hDstResource || !Blt->hSrcResource) {
      return E_INVALIDARG;
   }
   struct Device *device = CastDevice(Blt->hDevice);
   Resource *pDst = CastResource(Blt->hDstResource);
   Resource *pSrc = CastResource(Blt->hSrcResource);
   if (!device || !device->pipe || !pDst || !pSrc || !pDst->resource || !pSrc->resource ||
       pDst->buffer || pSrc->buffer) {
      return E_INVALIDARG;
   }
   struct pipe_context *pipe = device->pipe;
   struct pipe_resource *dst = pDst->resource;
   struct pipe_resource *src = pSrc->resource;

   /* A shared source may hold another process's pixels in its allocation. */
   if (device->has_wddm_context && pSrc->wddm_opened && pSrc->hAllocation) {
      SunxiWddmSyncResourceFromAlloc(device, pSrc);
   }

   const unsigned dstLevel = Blt->DstSubresource % (dst->last_level + 1);
   const unsigned dstLayer = Blt->DstSubresource / (dst->last_level + 1);
   const unsigned srcLevel = Blt->SrcSubresource % (src->last_level + 1);
   const unsigned srcLayer = Blt->SrcSubresource / (src->last_level + 1);

   struct pipe_blit_info info;
   memset(&info, 0, sizeof info);
   info.src.resource = src;
   info.src.level = srcLevel;
   info.src.format = src->format;
   info.src.box.x = 0;
   info.src.box.y = 0;
   info.src.box.z = srcLayer;
   info.src.box.width = u_minify(src->width0, srcLevel);
   info.src.box.height = u_minify(src->height0, srcLevel);
   info.src.box.depth = 1;

   UINT left = Blt->DstLeft, top = Blt->DstTop, right = Blt->DstRight, bottom = Blt->DstBottom;
   if (right <= left || bottom <= top) {
      left = 0;
      top = 0;
      right = u_minify(dst->width0, dstLevel);
      bottom = u_minify(dst->height0, dstLevel);
   }
   info.dst.resource = dst;
   info.dst.level = dstLevel;
   info.dst.format = dst->format;
   info.dst.box.x = left;
   info.dst.box.y = top;
   info.dst.box.z = dstLayer;
   info.dst.box.width = right - left;
   info.dst.box.height = bottom - top;
   info.dst.box.depth = 1;

   info.mask = PIPE_MASK_RGBA;
   info.filter = Blt->Flags.Stretch ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
   if (Blt->Rotate != DXGI_DDI_MODE_ROTATION_IDENTITY &&
       Blt->Rotate != DXGI_DDI_MODE_ROTATION_UNSPECIFIED) {
      DebugPrintf("%s: rotation %u not supported, copying unrotated\n", __func__, (unsigned)Blt->Rotate);
   }

   pipe->blit(pipe, &info);
   pipe->flush(pipe, NULL, 0);

   /* The destination is usually a DWM/shared surface or a primary. */
   SunxiWddmSyncResourceToAlloc(device, pDst);
   return S_OK;
}


HRESULT APIENTRY
_ResolveSharedResource(DXGI_DDI_ARG_RESOLVESHAREDRESOURCE *pData)
{
   LOG_ENTRYPOINT();
   if (pData && pData->hDevice && pData->hResource) {
      struct Device *device = CastDevice(pData->hDevice);
      Resource *pRes = CastResource(pData->hResource);
      if (device && device->pipe) {
         device->pipe->flush(device->pipe, NULL, 0);
         /* Only content this process changed: a reader resolving what it
          * opened must not republish its copy. */
         if (device->has_wddm_context && pRes && pRes->hAllocation && pRes->wddm_dirty) {
            SunxiWddmSyncResourceToAlloc(device, pRes);
         }
      }
   }
   return S_OK;
}
