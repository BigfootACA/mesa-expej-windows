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
/* Adapter.cpp: C:\ProgramData\sunxi\fl11 exists or SUNXI_FL11=1 (report
 * feature level 11_0; implies the D3D11 DDI). */
bool SunxiFl11Wanted(void);

/* D3D11Device.cpp */
bool SunxiIsD3D11Interface(UINT Interface);
/* Feature level 11_0 offered: the D3D11 DDI, either the fl11 switch or
 * SUNXI_DXBC=spirv, and a screen with the stages it needs. */
bool SunxiLevel11Supported(struct pipe_screen *screen);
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
struct ShaderSignatures;
void APIENTRY CreateGeometryShaderWithStreamOutput11(
   D3D10DDI_HDEVICE hDevice,
   const D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pData,
   D3D10DDI_HSHADER hShader, D3D10DDI_HRTSHADER hRTShader,
   const struct ShaderSignatures *pSigs);

/* Shader.cpp: feature level 11_0 (Device::level11). */
void CreateShaderSm5(D3D10DDI_HDEVICE hDevice, const UINT *pCode, D3D10DDI_HSHADER hShader,
                     mesa_shader_stage stage, const struct ShaderSignatures *pSigs);
void SetShaderSm5(D3D10DDI_HDEVICE hDevice, mesa_shader_stage stage, D3D10DDI_HSHADER hShader);
void SetShaderResourcesStage(mesa_shader_stage stage, D3D10DDI_HDEVICE hDevice, UINT Offset,
                             UINT NumViews, const D3D10DDI_HSHADERRESOURCEVIEW *phShaderResourceViews);
void SetSamplersStage(mesa_shader_stage stage, D3D10DDI_HDEVICE hDevice, UINT Offset,
                      UINT NumSamplers, const D3D10DDI_HSAMPLER *phSamplers);
struct Device;
void BindStorage(struct Device *pDevice, mesa_shader_stage stage);

/* Resource.cpp */
void CreateResourceBind(D3D10DDI_HDEVICE hDevice, const D3D10DDIARG_CREATERESOURCE *pCreateResource,
                        D3D10DDI_HRESOURCE hResource, D3D10DDI_HRTRESOURCE hRTResource,
                        unsigned extra_bind);
void APIENTRY ResourceCopyRegion11_1(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDstResource,
                                     UINT DstSubResource, UINT DstX, UINT DstY, UINT DstZ,
                                     D3D10DDI_HRESOURCE hSrcResource, UINT SrcSubResource,
                                     const D3D10_DDI_BOX *pSrcBox, UINT CopyFlags);

/* OutputMerger.cpp */
void ClearRenderTargetViewRects(D3D10DDI_HDEVICE hDevice,
                                D3D10DDI_HRENDERTARGETVIEW hRenderTargetView,
                                const FLOAT Color[4],
                                const D3D10_DDI_RECT *pRects, UINT NumRects);

/* D3D11Video.cpp: the D3D11.1 video DDI (decoder, video processor). */
void D3D11FillVideoFuncs(D3D11_1DDI_VIDEODEVICEFUNCS *p);
void SunxiVideoDestroyDevice(struct Device *pDevice);

/* DxgiFns.cpp: DXGI 1.2 / 1.3 (MPO) */
HRESULT APIENTRY _Blt1(DXGI_DDI_ARG_BLT1 *Blt1);
HRESULT APIENTRY _OfferResources(DXGI_DDI_ARG_OFFERRESOURCES *pOffer);
HRESULT APIENTRY _ReclaimResources(DXGI_DDI_ARG_RECLAIMRESOURCES *pReclaim);
HRESULT APIENTRY _GetMultiplaneOverlayCaps(DXGI_DDI_ARG_GETMULTIPLANEOVERLAYCAPS *pCaps);
HRESULT APIENTRY _GetMultiplaneOverlayGroupCaps(DXGI_DDI_ARG_GETMULTIPLANEOVERLAYGROUPCAPS *pGroupCaps);
HRESULT APIENTRY _PresentMultiplaneOverlay(DXGI_DDI_ARG_PRESENTMULTIPLANEOVERLAY *pPresent);
HRESULT APIENTRY _Present1(DXGI_DDI_ARG_PRESENT1 *pPresent1);
HRESULT APIENTRY _CheckPresentDurationSupport(DXGI_DDI_ARG_CHECKPRESENTDURATIONSUPPORT *pDur);

extern "C" bool pvr_native_os_mpo_supported(void);

#endif   /* D3D11DEVICE_H */
