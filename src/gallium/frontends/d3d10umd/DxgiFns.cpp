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
#include "D3D11Device.h"
#include "Format.h"
#include "Resource.h"
#include "State.h"
#include "util/sunxi_trace.h"

#include "Debug.h"
#include "Shader.h"

#include "util/format/u_format.h"
#include "util/box.h"
#include "util/u_math.h"


/*
 * Debug frame capture: when C:\ProgramData\sunxi\dumpframes exists and its
 * write time changed since this process last looked, save the frame being
 * presented as C:\ProgramData\sunxi\frame-<pid>-<n>.bmp. DWM of the console
 * session presents what HDMI scans out, DWM of an RDP session what RDP
 * sends, so this shows exactly what the GPU path composed.
 */
static void
SunxiDebugDumpPresent(struct Device *device, Resource *res)
{
#if defined(MESA_DEBUG) && MESA_DEBUG
   static FILETIME s_seen;
   static unsigned s_frame;
   static DWORD s_lastCheck;
   const DWORD now = GetTickCount();
   if (now - s_lastCheck < 250) {
      return;
   }
   s_lastCheck = now;

   WIN32_FILE_ATTRIBUTE_DATA fa;
   if (!GetFileAttributesExA("C:\\ProgramData\\sunxi\\dumpframes", GetFileExInfoStandard, &fa) ||
       CompareFileTime(&fa.ftLastWriteTime, &s_seen) == 0) {
      return;
   }
   s_seen = fa.ftLastWriteTime;

   struct pipe_context *pipe = device->pipe;
   struct pipe_resource *pr = res->resource;
   if (!pr || util_format_get_blocksize(pr->format) != 4) {
      return;
   }
   struct pipe_box box;
   u_box_2d(0, 0, pr->width0, pr->height0, &box);
   struct pipe_transfer *transfer = NULL;
   const uint8_t *map = (const uint8_t *)pipe->texture_map(pipe, pr, 0, PIPE_MAP_READ, &box, &transfer);
   if (!map || !transfer) {
      return;
   }

   char path[MAX_PATH];
   snprintf(path, sizeof(path), "C:\\ProgramData\\sunxi\\frame-%lu-%u.bmp",
            GetCurrentProcessId(), s_frame++);
   FILE *f = fopen(path, "wb");
   if (f) {
      const uint32_t w = pr->width0, h = pr->height0, rowBytes = w * 4u;
      const uint32_t imageBytes = rowBytes * h;
      uint8_t hdr[54] = { 'B', 'M' };
      const uint32_t fileBytes = 54u + imageBytes;
      memcpy(hdr + 2, &fileBytes, 4);
      const uint32_t off = 54u, dib = 40u, planesBpp = (32u << 16) | 1u;
      const int32_t iw = (int32_t)w, ih = -(int32_t)h;   /* top-down */
      memcpy(hdr + 10, &off, 4);
      memcpy(hdr + 14, &dib, 4);
      memcpy(hdr + 18, &iw, 4);
      memcpy(hdr + 22, &ih, 4);
      memcpy(hdr + 26, &planesBpp, 4);
      memcpy(hdr + 34, &imageBytes, 4);
      fwrite(hdr, 1, sizeof(hdr), f);
      /* BMP 32bpp is B,G,R,X: B8G8R8A8/X8 as is, R8G8B8A8 swapped. */
      const bool swap = pr->format == PIPE_FORMAT_R8G8B8A8_UNORM ||
                        pr->format == PIPE_FORMAT_R8G8B8X8_UNORM ||
                        pr->format == PIPE_FORMAT_R8G8B8A8_SRGB;
      uint8_t *row = (uint8_t *)malloc(rowBytes);
      for (uint32_t y = 0; row && y < h; ++y) {
         memcpy(row, map + (size_t)y * transfer->stride, rowBytes);
         if (swap) {
            for (uint32_t x = 0; x < w; ++x) {
               const uint8_t t = row[x * 4u];
               row[x * 4u] = row[x * 4u + 2u];
               row[x * 4u + 2u] = t;
            }
         }
         fwrite(row, 1, rowBytes, f);
      }
      free(row);
      fclose(f);
      DebugPrintf("SUNXI_UMD[pid=%lu]: dumped %ux%u fmt=%u to %s\n",
                  GetCurrentProcessId(), w, h, (unsigned)pr->format, path);
   }
   pipe_texture_unmap(pipe, transfer);
#else
   (void)device;
   (void)res;
#endif
}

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
   if (pSrcResource && pSrcResource->nv12)
      SunxiDecodeWait(pSrcResource, (int)(pPresentData->SrcSubResourceIndex % MAX2(pSrcResource->nv12_slices, 1u)));

   SunxiFrameTimePresent();
   LONG64 frameAt = SunxiFrameTicks();
   SunxiGdiTakeBack(device, pSrcResource);
   device->pipe->flush(device->pipe, NULL, 0);
   SunxiFrameTimeAdd(SUNXI_FT_PRESENT_FLUSH, SunxiFrameTicks() - frameAt);
   frameAt = SunxiFrameTicks();
   if (SunxiDeviceLost(device)) {
      /* The frame was never rendered; let the runtime recreate the device. */
      SunxiReportDeviceLost(device);
      return D3DDDIERR_DEVICEREMOVED;
   }
   /* New frame: shared sources get refreshed again at their next draw. */
   device->present_serial++;
   sunxi_trace_printf("SHPRESENT pid=%lu serial=%u\n", GetCurrentProcessId(), device->present_serial);
   /* Other shared surfaces this device wrote this frame (e.g. DWM's own
    * glyph atlas, which it never presents): publish them now too. */
   /* Where the publish stage goes (us, every 512th present to ETW). */
   static LONG64 s_pt[3];
   static LONG s_pn;
   const LONG64 pt0 = SunxiFrameTicks();
   if (device->has_wddm_context)
      SunxiWddmPublishDirtyShared(device, pSrcResource);
   const LONG64 pt1 = SunxiFrameTicks();
   LONG64 pt2 = pt1, pt3 = pt1;

   if (device->has_wddm_context && device->pDXGIBaseCallbacks &&
       device->pDXGIBaseCallbacks->pfnPresentCb && pSrcResource && pSrcResource->hAllocation) {
      /* A primary the display engine shows from its own image: the frame is
       * finished and named to the kernel driver, and the sync below then
       * has nothing to copy. */
      if (pSrcResource->scanout_key && !pDstResource)
         SunxiScanoutPresent(device, pSrcResource);
      SunxiWddmSyncResourceToAlloc(device, pSrcResource);
      pt2 = SunxiFrameTicks();
      SunxiDebugDumpPresent(device, pSrcResource);
      pt3 = SunxiFrameTicks();
      {
         LARGE_INTEGER fq;
         QueryPerformanceFrequency(&fq);
         s_pt[0] += pt1 - pt0;
         s_pt[1] += pt2 - pt1;
         s_pt[2] += pt3 - pt2;
         if (++s_pn == 512 && fq.QuadPart) {
            sunxi_trace_printf("PUBTIME pid=%lu us/present: dirty-shared %lld, sync-to-alloc %lld, dump %lld\n",
                               GetCurrentProcessId(), s_pt[0] * 1000000 / fq.QuadPart / 512,
                               s_pt[1] * 1000000 / fq.QuadPart / 512, s_pt[2] * 1000000 / fq.QuadPart / 512);
            s_pt[0] = s_pt[1] = s_pt[2] = 0;
            s_pn = 0;
         }
      }
      /* A window's redirection surface (GDI hardware acceleration): the kernel
       * driver's present blt puts the frame at the client area's place in it
       * (GPU-written or G2D). A copy here would land at (0,0) and wait for the GPU. */
      if (pDstResource && pDstResource->resource && pSrcResource->resource && !pDstResource->gdi_surface) {
         static volatile LONG s_dstLog;
         if (InterlockedIncrement(&s_dstLog) <= 6)
            DebugPrintf("SUNXI_UMD[pid=%lu]: Present with a destination resource: src %ux%u -> dst %ux%u "
                        "(opened %d zc_imported %d token 0x%llx alloc 0x%llx)\n",
                        GetCurrentProcessId(), pSrcResource->resource->width0, pSrcResource->resource->height0,
                        pDstResource->resource->width0, pDstResource->resource->height0,
                        pDstResource->wddm_opened ? 1 : 0, pDstResource->zc_imported ? 1 : 0,
                        (unsigned long long)pDstResource->share_token, (unsigned long long)pDstResource->hAllocation);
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
      /* Engine time for the frame's jobs, ahead of the present on node 0. */
      SunxiTrackGpuWork(device);
      SunxiFrameTimeAdd(SUNXI_FT_PRESENT_PUBLISH, SunxiFrameTicks() - frameAt);
      frameAt = SunxiFrameTicks();
      HRESULT hr = device->pDXGIBaseCallbacks->pfnPresentCb(device->hDevice, &presentCb);
      SunxiFrameTimeAdd(SUNXI_FT_PRESENT_CB, SunxiFrameTicks() - frameAt);
      static LONG s_presentLog = 0;
      if (FAILED(hr) || InterlockedIncrement(&s_presentLog) <= 8) {
         DebugPrintf("SUNXI_UMD[pid=%lu]: _Present src=0x%x dst=0x%x flags=0x%x hr=0x%08lx\n",
                     GetCurrentProcessId(), presentCb.hSrcAllocation, presentCb.hDstAllocation,
                     pPresentData->Flags.Value, (unsigned long)hr);
      }
      if (SUCCEEDED(hr))
         SunxiModesetPresented(device);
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

   pCaps->ScaleAndOffsetSupported = TRUE;
   pCaps->MinConvertedValue = 0.0f;
   pCaps->MaxConvertedValue = 1.0f;
   pCaps->NumGammaControlPoints = 1025;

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
      const HRESULT hr = device->KTCallbacks.pfnSetDisplayModeCb(device->hDevice, &sdm);
      if (SUCCEEDED(hr)) {
         device->modeset_alloc = pResource->hAllocation;
         device->modeset_presents = 0;
      }
      return hr;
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
 * These Resources have just been given other images. The framebuffer and the
 * sampler views that are bound right now are pointed at them here; every
 * other view follows when it is next used (SunxiRtvFollowResource,
 * SunxiSrvFollowResource).
 */
static void
SunxiImagesChanged(Device *pDevice, Resource *const *rs, UINT n, unsigned *numSrvs, bool *fbChanged)
{
   struct pipe_context *pipe = pDevice->pipe;
   auto changed = [rs, n](const Resource *r) {
      for (UINT i = 0; i < n; ++i) {
         if (rs[i] == r)
            return true;
      }
      return false;
   };

   for (unsigned s = 0; s < MESA_SHADER_STAGES; ++s) {
      for (unsigned i = 0; i < PIPE_MAX_SHADER_SAMPLER_VIEWS; ++i) {
         ShaderResourceView *v = pDevice->srv_bound[s][i];
         if (v && v->owner_resource && changed(v->owner_resource) && v->handle &&
             v->handle->texture != SunxiViewImage(v->owner_resource, v->handle->format, v->nv12_slice)) {
            SunxiSrvFollowResource(pDevice, v);   /* fixes every slot this view is bound at */
            ++*numSrvs;
         }
      }
   }

   for (unsigned i = 0; i < PIPE_MAX_COLOR_BUFS; ++i) {
      Resource *r = pDevice->rt_resources[i];
      if (r && pDevice->fb.cbufs[i].texture && changed(r)) {
         struct pipe_resource *image = SunxiViewImage(r, pDevice->fb.cbufs[i].format, 0);
         pipe_resource_reference(&pDevice->fb.cbufs[i].texture, image ? image : r->resource);
         *fbChanged = true;
      }
   }
   if (*fbChanged)
      pipe->set_framebuffer_state(pipe, &pDevice->fb);
}


/*
 * A swap chain buffer moves into another image of the same kind, which
 * already holds its pixels (SunxiScanoutPresent: a primary that did not get
 * storage the display engine can show, and gets it later). Takes over the
 * caller's reference to image. false = the buffer is mapped; nothing changed
 * and the reference is the caller's still.
 */
bool
SunxiResourceReplaceImage(Device *pDevice, Resource *pResource, struct pipe_resource *image)
{
   if (!pDevice || !pResource || !pResource->resource || !image || pResource->buffer)
      return false;
   for (UINT s = 0; s < pResource->NumSubResources; ++s) {
      if (pResource->transfers && pResource->transfers[s])
         return false;   /* mapped: the mapping belongs to the image */
   }
   struct pipe_resource *old = pResource->resource;
   pResource->resource = image;
   for (UINT i = 0; pResource->plane && i < pResource->nv12_slices * 2u; ++i)
      pipe_resource_reference(&pResource->plane[i], NULL);   /* views of the old image */
   unsigned numSrvs = 0;
   bool fbChanged = false;
   Resource *const one[1] = { pResource };
   SunxiImagesChanged(pDevice, one, 1, &numSrvs, &fbChanged);
   pipe_resource_reference(&old, NULL);
   return true;
}


/*
 * Rotate swap chain buffers by handing each Resource the image of the next
 * one, instead of copying every buffer whole (N + 1 copies for N buffers:
 * 25-42 ms of a 1080p frame over RDP, 79 ms for DWM on the console).
 *
 * The framebuffer and the sampler views that are bound right now are pointed
 * at the new images here. Every other view of a rotated Resource follows
 * when it is next used (SunxiRtvFollowResource, SunxiSrvFollowResource):
 * views are deliberately not kept on a list, because the runtime does not
 * destroy the views an application releases every frame (1.0.0.156: the
 * list grew by one view per frame). The WDDM allocation rotates the same
 * way in SunxiWddmRotateIdentities, so an image and its allocation stay
 * together for good.
 *
 * false = something here is not a plain swap chain buffer; nothing was
 * changed and the caller copies as before. The file
 * C:\ProgramData\sunxi\rotatecopy forces that, to compare the two.
 */
static bool
SunxiRotateBySwap(Device *pDevice, Resource *const *rs, UINT n)
{
#if defined(MESA_DEBUG) && MESA_DEBUG
   static volatile LONG s_forceCopy = -1;
   if (s_forceCopy < 0) {
      InterlockedExchange(&s_forceCopy,
         GetFileAttributesA("C:\\ProgramData\\sunxi\\rotatecopy") != INVALID_FILE_ATTRIBUTES ? 1 : 0);
   }
   if (s_forceCopy == 1 || !pDevice || n < 2 || n > 32)
      return false;
#else
   if (!pDevice || n < 2 || n > 32)
      return false;
#endif

   const struct pipe_resource *r0 = rs[0] ? rs[0]->resource : NULL;
   for (UINT i = 0; i < n; ++i) {
      const Resource *r = rs[i];
      if (!r || !r->resource || r->buffer || !r->wddm_present || r->sunxi_alias || r->so_target)
         return false;
      const struct pipe_resource *p = r->resource;
      if (p->format != r0->format || p->width0 != r0->width0 || p->height0 != r0->height0 ||
          p->depth0 != r0->depth0 || p->array_size != r0->array_size ||
          p->last_level != r0->last_level || p->nr_samples != r0->nr_samples ||
          p->target != r0->target || p->bind != r0->bind ||
          r->NumSubResources != rs[0]->NumSubResources || r->nv12 != rs[0]->nv12 ||
          r->nv12_slices != rs[0]->nv12_slices || r->nv12_height != rs[0]->nv12_height)
         return false;
      for (UINT s = 0; s < r->NumSubResources; ++s) {
         if (r->transfers && r->transfers[s])
            return false;   /* mapped: the mapping belongs to the image */
      }
      for (UINT j = 0; j < i; ++j) {
         if (rs[j] == r)
            return false;
      }
   }

   /* Resource i takes the image of resource i + 1, the last one that of resource 0. */
   struct pipe_resource *firstImage = rs[0]->resource;
   struct pipe_transfer **firstTransfers = rs[0]->transfers;
   struct pipe_resource **firstPlane = rs[0]->plane;   /* NV12: the plane views belong to the image */
   for (UINT i = 0; i + 1 < n; ++i) {
      rs[i]->resource = rs[i + 1]->resource;
      rs[i]->transfers = rs[i + 1]->transfers;
      rs[i]->plane = rs[i + 1]->plane;
   }
   rs[n - 1]->resource = firstImage;
   rs[n - 1]->transfers = firstTransfers;
   rs[n - 1]->plane = firstPlane;

   unsigned numSrvs = 0;
   bool fbChanged = false;
   SunxiImagesChanged(pDevice, rs, n, &numSrvs, &fbChanged);

   static volatile LONG s_diag;
   const LONG d = InterlockedIncrement(&s_diag);
   if (d <= 8) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: rotate by swap #%ld: %u buffers, %u bound SRVs moved, framebuffer %s\n",
                  GetCurrentProcessId(), d, n, numSrvs, fbChanged ? "rebound" : "not bound");
   }
   return true;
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
   SunxiFrameTimer frameTimer(SUNXI_FT_ROTATE);

   if (RotateResourceIdentities->Resources <= 1) {
      return S_OK;
   }

   struct pipe_context *pipe = CastPipeDevice(RotateResourceIdentities->hDevice);
   struct pipe_screen *screen = pipe->screen;

   struct pipe_resource *resource0 = CastPipeResource(RotateResourceIdentities->pResources[0]);

   assert(resource0);
   LOG_UNSUPPORTED(resource0->last_level);

   /* The images change owners, without a copy, when these are plain swap chain buffers. */
   {
      Resource *rs[32];   /* > DXGI_MAX_SWAP_CHAIN_BUFFERS */
      const UINT n = RotateResourceIdentities->Resources;
      bool swapped = false;
      if (n <= ARRAY_SIZE(rs)) {
         for (UINT i = 0; i < n; ++i) {
            rs[i] = CastResource(RotateResourceIdentities->pResources[i]);
         }
         swapped = SunxiRotateBySwap(CastDevice(RotateResourceIdentities->hDevice), rs, n);
      }
      if (n <= ARRAY_SIZE(rs)) {
         /* Only a chain whose images change hands may be shown from its own
          * images: with the copy below, the next frame would be drawn into
          * the image that is on screen. */
         for (UINT i = 0; i < n; ++i) {
            if (rs[i])
               rs[i]->scanout_swap = swapped;
         }
      }
      if (swapped) {
         SunxiWddmRotateIdentities(rs, n);
         return S_OK;
      }
      static volatile LONG s_copies;
      if (InterlockedIncrement(&s_copies) <= 4) {
         DebugPrintf("SUNXI_UMD[pid=%lu]: rotate by copy: %u buffers %ux%u\n",
                     GetCurrentProcessId(), n, resource0->width0, resource0->height0);
      }
   }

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

/*
 * pSrcRect: the source rectangle of pfnBlt1 (DXGI 1.2), NULL for pfnBlt
 * (the whole source subresource).
 */
static HRESULT
SunxiBlt(DXGI_DDI_ARG_BLT *Blt, const RECT *pSrcRect)
{
   SunxiFrameTimer frameTimer(SUNXI_FT_COPY);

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

   SunxiGdiTakeBack(device, pSrc);
   SunxiGdiTakeBack(device, pDst);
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
   if (pSrcRect && pSrcRect->right > pSrcRect->left && pSrcRect->bottom > pSrcRect->top) {
      const LONG srcRight = MIN2(pSrcRect->right, (LONG)info.src.box.width);
      const LONG srcBottom = MIN2(pSrcRect->bottom, (LONG)info.src.box.height);
      const LONG srcLeft = MAX2(pSrcRect->left, 0L);
      const LONG srcTop = MAX2(pSrcRect->top, 0L);
      if (srcRight <= srcLeft || srcBottom <= srcTop)
         return E_INVALIDARG;
      info.src.box.x = srcLeft;
      info.src.box.y = srcTop;
      info.src.box.width = srcRight - srcLeft;
      info.src.box.height = srcBottom - srcTop;
   }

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
_Blt(DXGI_DDI_ARG_BLT *Blt)
{
   LOG_ENTRYPOINT();
   return SunxiBlt(Blt, NULL);
}


#if SUPPORT_D3D11
/*
 * DXGI 1.2 (D3D11.1 DDI) functions, see D3D11Device.cpp.
 *
 * pfnBlt1: pfnBlt with a source rectangle.
 */
HRESULT APIENTRY
_Blt1(DXGI_DDI_ARG_BLT1 *Blt1)
{
   LOG_ENTRYPOINT();
   if (!Blt1)
      return E_INVALIDARG;
   DXGI_DDI_ARG_BLT blt;
   memset(&blt, 0, sizeof blt);
   blt.hDevice = Blt1->hDevice;
   blt.hDstResource = Blt1->hDstResource;
   blt.DstSubresource = Blt1->DstSubresource;
   blt.DstLeft = Blt1->DstLeft;
   blt.DstTop = Blt1->DstTop;
   blt.DstRight = Blt1->DstRight;
   blt.DstBottom = Blt1->DstBottom;
   blt.hSrcResource = Blt1->hSrcResource;
   blt.SrcSubresource = Blt1->SrcSubresource;
   blt.Flags = Blt1->Flags;
   blt.Rotate = Blt1->Rotate;
   RECT src;
   src.left = (LONG)Blt1->SrcLeft;
   src.top = (LONG)Blt1->SrcTop;
   src.right = (LONG)Blt1->SrcRight;
   src.bottom = (LONG)Blt1->SrcBottom;
   return SunxiBlt(&blt, &src);
}


/*
 * pfnOfferResources / pfnReclaimResources: the application says it does not
 * need the contents of these resources for a while. Nothing is given back to
 * the system (the memory stays allocated), so on reclaim nothing was
 * discarded and the contents are intact.
 */
HRESULT APIENTRY
_OfferResources(DXGI_DDI_ARG_OFFERRESOURCES *pOffer)
{
   LOG_ENTRYPOINT();
   return pOffer ? S_OK : E_INVALIDARG;
}


HRESULT APIENTRY
_ReclaimResources(DXGI_DDI_ARG_RECLAIMRESOURCES *pReclaim)
{
   LOG_ENTRYPOINT();
   if (!pReclaim)
      return E_INVALIDARG;
   if (pReclaim->pDiscarded) {
      for (UINT i = 0; i < pReclaim->Resources; ++i)
         pReclaim->pDiscarded[i] = FALSE;
   }
   return S_OK;
}

HRESULT APIENTRY
_GetMultiplaneOverlayCaps(DXGI_DDI_ARG_GETMULTIPLANEOVERLAYCAPS *pCaps)
{
   LOG_ENTRYPOINT();
   if (!pCaps)
      return E_INVALIDARG;
   if (pCaps->VidPnSourceId == 0 && pvr_native_os_mpo_supported()) {
      pCaps->MultiplaneOverlayCaps.MaxPlanes = 3;
      pCaps->MultiplaneOverlayCaps.NumCapabilityGroups = 1;
   } else {
      pCaps->MultiplaneOverlayCaps.MaxPlanes = 1;
      pCaps->MultiplaneOverlayCaps.NumCapabilityGroups = 0;
   }
   return S_OK;
}

HRESULT APIENTRY
_GetMultiplaneOverlayGroupCaps(DXGI_DDI_ARG_GETMULTIPLANEOVERLAYGROUPCAPS *pGroupCaps)
{
   LOG_ENTRYPOINT();
   if (!pGroupCaps || pGroupCaps->GroupIndex > 0)
      return E_INVALIDARG;
   pGroupCaps->MultiplaneOverlayGroupCaps.NumPlanes =
      (pGroupCaps->VidPnSourceId == 0 && pvr_native_os_mpo_supported()) ? 3 : 1;
   pGroupCaps->MultiplaneOverlayGroupCaps.MaxStretchFactor = 8.0f;
   pGroupCaps->MultiplaneOverlayGroupCaps.MaxShrinkFactor = 0.25f;
   pGroupCaps->MultiplaneOverlayGroupCaps.OverlayCaps =
      DXGI_DDI_MULTIPLANE_OVERLAY_FEATURE_CAPS_RGB |
      DXGI_DDI_MULTIPLANE_OVERLAY_FEATURE_CAPS_YUV |
      DXGI_DDI_MULTIPLANE_OVERLAY_FEATURE_CAPS_BILINEAR_FILTER |
      DXGI_DDI_MULTIPLANE_OVERLAY_FEATURE_CAPS_HIGH_FILTER |
      DXGI_DDI_MULTIPLANE_OVERLAY_FEATURE_CAPS_IMMEDIATE;
   pGroupCaps->MultiplaneOverlayGroupCaps.StereoCaps = 0;
   return S_OK;
}

HRESULT APIENTRY
_PresentMultiplaneOverlay(DXGI_DDI_ARG_PRESENTMULTIPLANEOVERLAY *pPresent)
{
   LOG_ENTRYPOINT();
   if (!pPresent || !pPresent->hDevice)
      return E_INVALIDARG;
   struct Device *device = CastDevice(pPresent->hDevice);
   if (!device || !device->pipe)
      return E_INVALIDARG;

   for (UINT i = 0; i < pPresent->PresentPlaneCount; ++i)
      if (pPresent->pPresentPlanes[i].Enabled && pPresent->pPresentPlanes[i].hResource)
         SunxiDecodeWait(CastResource(pPresent->pPresentPlanes[i].hResource), -1);
   for (UINT i = 0; device->sunxi_num_gdi_lent && i < pPresent->PresentPlaneCount; ++i)
      if (pPresent->pPresentPlanes[i].Enabled && pPresent->pPresentPlanes[i].hResource)
         SunxiGdiTakeBack(device, CastResource(pPresent->pPresentPlanes[i].hResource));
   device->pipe->flush(device->pipe, NULL, 0);
   if (SunxiDeviceLost(device)) {
      SunxiReportDeviceLost(device);
      return D3DDDIERR_DEVICEREMOVED;
   }
   device->present_serial++;
   if (device->has_wddm_context)
      SunxiWddmPublishDirtyShared(device, NULL);

   if (!device->has_wddm_context || !device->pDXGIBaseCallbacks ||
       !device->pDXGIBaseCallbacks->pfnPresentMultiplaneOverlayCb)
      return S_OK;

   DXGIDDICB_PRESENT_MULTIPLANE_OVERLAY cb;
   memset(&cb, 0, sizeof(cb));
   cb.pDXGIContext = pPresent->pDXGIContext;
   cb.hContext = device->hContext;

   const UINT planeCount = MIN2(pPresent->PresentPlaneCount,
                                (UINT)DXGI_DDI_MAX_MULTIPLANE_OVERLAY_ALLOCATIONS);
   cb.AllocationInfoCount = planeCount;
   for (UINT i = 0; i < planeCount; ++i) {
      const DXGI_DDI_PRESENT_MULTIPLANE_OVERLAY &pl = pPresent->pPresentPlanes[i];
      if (!pl.Enabled || !pl.hResource) {
         cb.AllocationInfo[i].PresentAllocation = 0;
         cb.AllocationInfo[i].SubResourceIndex = 0;
         continue;
      }
      Resource *pRes = CastResource(pl.hResource);
      if (!pRes || !pRes->hAllocation) {
         cb.AllocationInfo[i].PresentAllocation = 0;
         cb.AllocationInfo[i].SubResourceIndex = 0;
         continue;
      }
      if (pRes->scanout_key)
         SunxiScanoutPresent(device, pRes);
      SunxiWddmSyncResourceToAlloc(device, pRes);
      cb.AllocationInfo[i].PresentAllocation = pRes->hAllocation;
      cb.AllocationInfo[i].SubResourceIndex = pl.SubResourceIndex;
   }

   SunxiTrackGpuWork(device);
   HRESULT hr = device->pDXGIBaseCallbacks->pfnPresentMultiplaneOverlayCb(device->hDevice, &cb);
   static volatile LONG s_mpoLog = 0;
   if (FAILED(hr) || InterlockedIncrement(&s_mpoLog) <= 12) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: _PresentMultiplaneOverlay planes=%u allocs=%lu flags=0x%x hr=0x%08lx\n",
                  GetCurrentProcessId(), pPresent->PresentPlaneCount,
                  (unsigned long)cb.AllocationInfoCount, pPresent->Flags.Value, (unsigned long)hr);
   }
   if (SUCCEEDED(hr))
      SunxiModesetPresented(device);
   return hr;
}

HRESULT APIENTRY
_Present1(DXGI_DDI_ARG_PRESENT1 *pPresent1)
{
   LOG_ENTRYPOINT();
   if (!pPresent1 || !pPresent1->phSurfacesToPresent || pPresent1->SurfacesToPresent == 0)
      return E_INVALIDARG;
   DXGI_DDI_ARG_PRESENT p;
   memset(&p, 0, sizeof(p));
   p.hDevice = pPresent1->hDevice;
   p.hSurfaceToPresent = pPresent1->phSurfacesToPresent[0].hSurface;
   p.SrcSubResourceIndex = pPresent1->phSurfacesToPresent[0].SubResourceIndex;
   p.hDstResource = pPresent1->hDstResource;
   p.DstSubResourceIndex = pPresent1->DstSubResourceIndex;
   p.pDXGIContext = pPresent1->pDXGIContext;
   p.Flags = pPresent1->Flags;
   p.FlipInterval = pPresent1->FlipInterval;
   return _Present(&p);
}

HRESULT APIENTRY
_CheckPresentDurationSupport(DXGI_DDI_ARG_CHECKPRESENTDURATIONSUPPORT *pDur)
{
   LOG_ENTRYPOINT();
   if (!pDur)
      return E_INVALIDARG;
   pDur->ClosestSmallerDuration = 0;
   pDur->ClosestLargerDuration = 0;
   return S_OK;
}
#endif


HRESULT APIENTRY
_ResolveSharedResource(DXGI_DDI_ARG_RESOLVESHAREDRESOURCE *pData)
{
   LOG_ENTRYPOINT();
   if (pData && pData->hDevice && pData->hResource) {
      struct Device *device = CastDevice(pData->hDevice);
      Resource *pRes = CastResource(pData->hResource);
      if (device && device->pipe) {
         /* What an earlier GetDC drew comes first: the copies below go over it. */
         SunxiGdiTakeBack(device, pRes);
         device->pipe->flush(device->pipe, NULL, 0);
         /* Only content this process changed: a reader resolving what it
          * opened must not republish its copy. */
         if (device->has_wddm_context && pRes && pRes->hAllocation && pRes->wddm_dirty) {
            SunxiWddmSyncResourceToAlloc(device, pRes);
         }
         /* A zero-copy surface's allocation pages are not kept current (its
          * readers map the BO); GDI, which this resolve is for, reads them. */
         if (device->has_wddm_context && pRes && pRes->hAllocation && pRes->zc_exported &&
             !pRes->wddm_opened) {
            SunxiWddmSyncResourceForGdi(device, pRes);
            pRes->gdi_lent = true;
            device->sunxi_num_gdi_lent++;
         }
      }
   }
   return S_OK;
}
