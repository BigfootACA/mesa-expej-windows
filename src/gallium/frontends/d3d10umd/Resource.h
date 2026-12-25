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
 * Resource.h --
 *    Functions that manipulate GPU resources.
 */

#ifndef RESOURCE_H
#define RESOURCE_H

#include "DriverIncludes.h"

SIZE_T APIENTRY CalcPrivateResourceSize(
   D3D10DDI_HDEVICE hDevice,
   __in const D3D10DDIARG_CREATERESOURCE *pCreateResource);

void APIENTRY CreateResource(
   D3D10DDI_HDEVICE hDevice,
   __in const D3D10DDIARG_CREATERESOURCE *pCreateResource,
   D3D10DDI_HRESOURCE hResource,
   D3D10DDI_HRTRESOURCE hRTResource);

SIZE_T APIENTRY CalcPrivateOpenedResourceSize(
   D3D10DDI_HDEVICE hDevice,
   __in const D3D10DDIARG_OPENRESOURCE *pOpenResource);

void APIENTRY OpenResource(
   D3D10DDI_HDEVICE hDevice,
   __in const D3D10DDIARG_OPENRESOURCE *pOpenResource,
   D3D10DDI_HRESOURCE hResource,
   D3D10DDI_HRTRESOURCE hRTResource);

void APIENTRY DestroyResource(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource);

/* NV12 plane views of one array slice: 0 = luma (R8_UNORM), 1 = chroma (R8G8_UNORM); NULL if none. */
struct pipe_resource *SunxiNv12Plane(struct Resource *pResource, unsigned slice, unsigned plane);
/* D3D11Video.cpp: waits until slice (-1: every slice) of an NV12 / P010 texture is decoded. */
void SunxiDecodeWait(struct Resource *res, int slice);
/* The image a view of this format shows: the plane it names of an NV12 / P010 resource (NULL if
 * none), else the resource itself. */
struct pipe_resource *SunxiViewImage(struct Resource *pResource, enum pipe_format format, unsigned slice);

void APIENTRY ResourceMap(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
                 UINT SubResource, D3D10_DDI_MAP DDIMap, UINT Flags,
                 __out D3D10DDI_MAPPED_SUBRESOURCE *pMappedSubResource);

void APIENTRY ResourceUnmap(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
                   UINT SubResource);

void APIENTRY ResourceCopy(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDstResource,
                  D3D10DDI_HRESOURCE hSrcResource);

void APIENTRY ResourceCopyRegion(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
                        UINT DstSubResource, UINT DstX, UINT DstY, UINT DstZ,
                        D3D10DDI_HRESOURCE hSrcResource, UINT SrcSubResource,
                        __in_opt const D3D10_DDI_BOX *pSrcBox);

void APIENTRY ResourceResolveSubResource(D3D10DDI_HDEVICE hDevice,
                                D3D10DDI_HRESOURCE hDstResource,
                                UINT DstSubResource,
                                D3D10DDI_HRESOURCE hSrcResource,
                                UINT SrcSubResource,
                                DXGI_FORMAT ResolveFormat);

BOOL APIENTRY ResourceIsStagingBusy(D3D10DDI_HDEVICE hDevice,
                           D3D10DDI_HRESOURCE hResource);

void APIENTRY ResourceReadAfterWriteHazard(D3D10DDI_HDEVICE hDevice,
                                  D3D10DDI_HRESOURCE hResource);

void APIENTRY ResourceUpdateSubResourceUP(
   D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
   UINT DstSubResource, __in_opt const D3D10_DDI_BOX *pDstBox,
   __in const void *pSysMemUP, UINT RowPitch, UINT DepthPitch);

void ResourceUpdateSubResourceUPWithFlags(
   D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
   UINT DstSubResource, __in_opt const D3D10_DDI_BOX *pDstBox,
   __in const void *pSysMemUP, UINT RowPitch, UINT DepthPitch,
   UINT CopyFlags);

struct Device;
struct Resource;

/* Block-compressed textures the GPU cannot sample (Resource.cpp, sunxi_bc_emul.h):
 * whether textures of this compressed format are kept decoded, and the format a
 * shader resource view of a decoded texture reads (view: the view's compressed
 * format; a typeless BC4 / BC5 / BC6H texture is decoded again if the view
 * reads it with the other signedness). */
bool SunxiBcEmulated(struct pipe_screen *screen, enum pipe_format format);
enum pipe_format SunxiBcViewFormat(struct pipe_context *pipe, struct Resource *pResource,
                                   enum pipe_format view);

void SunxiWddmSyncResourceToAlloc(struct Device *pDevice, struct Resource *pResource);
void SunxiWddmSyncResourceForGdi(struct Device *pDevice, struct Resource *pResource);
/* Direct scan-out of primaries (Resource.cpp). */
void SunxiScanoutPresent(struct Device *pDevice, struct Resource *pResource);
void SunxiScanoutReap(struct Device *pDevice, bool all);
/* The primary a mode was set with outlives its destroy (Resource.cpp). */
bool SunxiModesetHold(struct Device *pDevice, struct Resource *pResource);
void SunxiModesetPresented(struct Device *pDevice);
void SunxiModesetRelease(struct Device *pDevice);
/* DxgiFns.cpp: the buffer moves into image, which holds its pixels already. */
bool SunxiResourceReplaceImage(struct Device *pDevice, struct Resource *pResource, struct pipe_resource *image);
void SunxiWddmSyncResourceFromAlloc(struct Device *pDevice, struct Resource *pResource);
void SunxiWddmRefreshBoundShared(struct Device *pDevice);
void SunxiGdiTakeBackBound(struct Device *pDevice);
/* Remember / publish / forget shared surfaces written by this device. */
void SunxiWddmNoteDirtyShared(struct Device *pDevice, struct Resource *pResource);
void SunxiWddmPublishDirtyShared(struct Device *pDevice, struct Resource *pExcept);
void SunxiWddmForgetDirtyShared(struct Device *pDevice, struct Resource *pResource);
void SunxiWddmMakeResident(struct Device *pDevice, D3DKMT_HANDLE hAllocation);
void SunxiWddmRotateIdentities(struct Resource *const *resources, unsigned count);
void SunxiAliasPurgeScreen(struct pipe_screen *screen);

#endif   /* RESOURCE_H */
