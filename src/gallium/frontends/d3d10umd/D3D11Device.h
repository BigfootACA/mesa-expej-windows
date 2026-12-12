/* SPDX-License-Identifier: MIT */

/*
 * D3D11Device.h --
 *    The D3D11.0 / D3D11.1 user-mode DDI on top of the D3D10 frontend
 *    (D3D11Device.cpp), and the helpers of the other frontend files that
 *    only those tables use. Declared whatever SUPPORT_D3D11 (State.h) is;
 *    defined only with SUPPORT_D3D11.
 */

#ifndef D3D11DEVICE_H
#define D3D11DEVICE_H

#include "DriverIncludes.h"

/* Adapter.cpp: C:\ProgramData\sunxi\d3d10ddi exists (the D3D11 DDI is off). */
bool SunxiD3D10DdiOnly(void);

/* D3D11Device.cpp */
bool SunxiIsD3D11Interface(UINT Interface);
void D3D11FillDeviceFuncs(D3D10DDIARG_CREATEDEVICE *pCreateData);
void D3D11FillDxgiFuncs(D3D10DDIARG_CREATEDEVICE *pCreateData);
HRESULT APIENTRY D3D11_1RetrieveSubObject(D3D10DDI_HDEVICE hDevice, UINT32 SubDeviceID,
                                          SIZE_T ParamSize, void *pParams,
                                          SIZE_T OutputParamSize, void *pOutputParamsBuffer);

/* Shader.cpp */
void SetConstantBuffers11_1(mesa_shader_stage shader_type, D3D10DDI_HDEVICE hDevice,
                            UINT StartBuffer, UINT NumBuffers,
                            const D3D10DDI_HRESOURCE *phBuffers,
                            const UINT *pFirstConstant, const UINT *pNumConstants);
void APIENTRY CreateGeometryShaderWithStreamOutput11(
   D3D10DDI_HDEVICE hDevice,
   const D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pData,
   D3D10DDI_HSHADER hShader, D3D10DDI_HRTSHADER hRTShader);

/* Resource.cpp */
void APIENTRY ResourceCopyRegion11_1(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDstResource,
                                     UINT DstSubResource, UINT DstX, UINT DstY, UINT DstZ,
                                     D3D10DDI_HRESOURCE hSrcResource, UINT SrcSubResource,
                                     const D3D10_DDI_BOX *pSrcBox, UINT CopyFlags);

/* OutputMerger.cpp */
void ClearRenderTargetViewRects(D3D10DDI_HDEVICE hDevice,
                                D3D10DDI_HRENDERTARGETVIEW hRenderTargetView,
                                const FLOAT Color[4],
                                const D3D10_DDI_RECT *pRects, UINT NumRects);

/* DxgiFns.cpp: DXGI 1.2 */
HRESULT APIENTRY _Blt1(DXGI_DDI_ARG_BLT1 *Blt1);
HRESULT APIENTRY _OfferResources(DXGI_DDI_ARG_OFFERRESOURCES *pOffer);
HRESULT APIENTRY _ReclaimResources(DXGI_DDI_ARG_RECLAIMRESOURCES *pReclaim);

#endif   /* D3D11DEVICE_H */
