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
 * Device.cpp --
 *    Functions that provide the 3D device functionality.
 */


#include "Draw.h"
#include "DxgiFns.h"
#include "InputAssembly.h"
#include "OutputMerger.h"
#include "Query.h"
#include "Rasterizer.h"
#include "Resource.h"
#include "Shader.h"
#include "State.h"
#include "Format.h"
#include "SharedScreen.h"

#include "Debug.h"

#include "util/sunxi_trace.h"
#include "imagination/vulkan/winsys/wddm/gpu/sunxi_gpu_uapi.h"   /* SUNXI_GPU_TRACK_CMD */
#include "util/u_sampler.h"
#include "util/u_framebuffer.h"
#include "util/format/u_format.h"


#include "Device.h"
#include "D3D11Device.h"


static SRWLOCK g_ctxCreateLock = SRWLOCK_INIT;

/* DestroyDevice, Flush, CheckFormatSupport, CheckMultisampleQualityLevels
 * and SetTextFilterSize are also entries of the D3D11 tables
 * (D3D11Device.cpp): declared in Device.h. */
static void APIENTRY RelocateDeviceFuncs(D3D10DDI_HDEVICE hDevice,
                                __in struct D3D10DDI_DEVICEFUNCS *pDeviceFunctions);
static void APIENTRY RelocateDeviceFuncs1(D3D10DDI_HDEVICE hDevice,
                                __in struct D3D10_1DDI_DEVICEFUNCS *pDeviceFunctions);
static void FillD3D10Funcs(D3D10DDIARG_CREATEDEVICE *pCreateData);


/*
 * Device loss, see State.h. The gallium driver calls the reset callback when
 * it finds its device lost (zink: a failed queue submit, possibly on its
 * submit thread), so the callback only records the fact.
 */
static void
SunxiDeviceResetCb(void *data, enum pipe_reset_status status)
{
   Device *pDevice = static_cast<Device *>(data);
   if (pDevice && status != PIPE_NO_RESET) {
      InterlockedExchange(&pDevice->sunxi_device_lost, 1);
      SunxiNoteScreenLost();
   }
}

bool
SunxiDeviceLost(Device *pDevice)
{
   if (!pDevice || !pDevice->pipe)
      return false;
   if (InterlockedCompareExchange(&pDevice->sunxi_device_lost, 0, 0))
      return true;
   struct pipe_context *pipe = pDevice->pipe;
   if (pipe->get_device_reset_status &&
       pipe->get_device_reset_status(pipe) != PIPE_NO_RESET) {
      InterlockedExchange(&pDevice->sunxi_device_lost, 1);
      /* The runtime will open the adapter again: give it a new screen. */
      SunxiNoteScreenLost();
      return true;
   }
   return false;
}

void
SunxiReportDeviceLost(Device *pDevice)
{
   if (!SunxiDeviceLost(pDevice))
      return;
   if (!InterlockedExchange(&pDevice->sunxi_lost_reported, 1)) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: device lost, reporting D3DDDIERR_DEVICEREMOVED\n",
                         GetCurrentProcessId());
   }
   /* Repeating it is fine: every DDI that fails on a dead device says why. */
   pDevice->UMCallbacks.pfnSetErrorCb(pDevice->hRTCoreLayer, D3DDDIERR_DEVICEREMOVED);
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateDeviceSize --
 *
 *    The CalcPrivateDeviceSize function determines the size of a memory
 *    region that the user-mode display driver requires from the Microsoft
 *    Direct3D runtime to store frequently-accessed data.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateDeviceSize(D3D10DDI_HADAPTER hAdapter,                          // IN
                      __in const D3D10DDIARG_CALCPRIVATEDEVICESIZE *pData) // IN
{
   DebugPrintf("SUNXI_UMD[pid=%lu]: CalcPrivateDeviceSize iface=0x%08x ver=0x%08x flags=0x%08x\n",
               GetCurrentProcessId(), (unsigned)pData->Interface, (unsigned)pData->Version,
               (unsigned)pData->Flags);
   return sizeof(Device);
}

/*
 * ----------------------------------------------------------------------
 *
 * CreateDevice --
 *
 *    The CreateDevice function creates a graphics context that is
 *    referenced in subsequent calls.
 *
 * ----------------------------------------------------------------------
 */

extern "C" int pvr_native_os_process_gpu_priority(void);

HRESULT APIENTRY
CreateDevice(D3D10DDI_HADAPTER hAdapter,                 // IN
             __in D3D10DDIARG_CREATEDEVICE *pCreateData) // IN
{
   LOG_ENTRYPOINT();

   if (0) {
      DebugPrintf("hAdapter = %p\n", hAdapter);
      DebugPrintf("pKTCallbacks = %p\n", pCreateData->pKTCallbacks);
      DebugPrintf("p10_1DeviceFuncs = %p\n", pCreateData->p10_1DeviceFuncs);
      DebugPrintf("hDrvDevice = %p\n", pCreateData->hDrvDevice);
      DebugPrintf("DXGIBaseDDI = %p\n", pCreateData->DXGIBaseDDI);
      DebugPrintf("hRTCoreLayer = %p\n", pCreateData->hRTCoreLayer);
      DebugPrintf("pUMCallbacks = %p\n", pCreateData->pUMCallbacks);
   }

   switch (pCreateData->Interface) {
   case D3D10_0_DDI_INTERFACE_VERSION:
   case D3D10_0_x_DDI_INTERFACE_VERSION:
   case D3D10_0_7_DDI_INTERFACE_VERSION:
#if SUPPORT_D3D10_1
   case D3D10_1_DDI_INTERFACE_VERSION:
   case D3D10_1_x_DDI_INTERFACE_VERSION:
   case D3D10_1_7_DDI_INTERFACE_VERSION:
#endif
      break;
#if SUPPORT_D3D11
   case D3D11_0_DDI_INTERFACE_VERSION:
   case D3D11_1_DDI_INTERFACE_VERSION:
   case D3DWDDM1_3_DDI_INTERFACE_VERSION: {
      /* Only offered without the kill switch (GetSupportedVersions), and
       * only for 3D pipeline levels 10_0 / 10_1, plus 11_0 when GetCaps
       * advertised it (SunxiLevel11Supported). */
      const D3D11DDI_3DPIPELINELEVEL level =
         D3D11DDI_EXTRACT_3DPIPELINELEVEL_FROM_FLAGS(pCreateData->Flags);
      const Adapter *pLevelAdapter = CastAdapter(hAdapter);
      const bool level11 =
         (level == D3D11DDI_3DPIPELINELEVEL_11_0 || level == D3D11_1DDI_3DPIPELINELEVEL_11_1) &&
         pLevelAdapter && SunxiLevel11Supported(pLevelAdapter->screen);
      if (SunxiD3D10DdiOnly() ||
          (level != D3D11DDI_3DPIPELINELEVEL_10_0 && level != D3D11DDI_3DPIPELINELEVEL_10_1 && !level11)) {
         DebugPrintf("SUNXI_UMD[pid=%lu]: CreateDevice: interface 0x%08x pipeline level %u refused\n",
                     GetCurrentProcessId(), pCreateData->Interface, (unsigned)level);
         return E_FAIL;
      }
      break;
   }
#endif
   default:
      DebugPrintf("%s: unsupported interface version 0x%08x\n",
                  __func__, pCreateData->Interface);
      return E_FAIL;
   }

   Adapter *pAdapter = CastAdapter(hAdapter);

   Device *pDevice = CastDevice(pCreateData->hDrvDevice);
   memset(pDevice, 0, sizeof *pDevice);

   struct pipe_screen *own_screen = SunxiAcquireDeviceScreen(pAdapter ? pAdapter->screen : NULL);
   struct pipe_screen *screen = own_screen ? own_screen : pAdapter ? pAdapter->screen : NULL;
   if (!screen || !screen->context_create) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: CreateDevice FAILED: screen=%p\n",
                  GetCurrentProcessId(), screen);
      SunxiReleaseDeviceScreen(own_screen);
      return E_OUTOFMEMORY;
   }

   const ULONGLONG createStart = GetTickCount64();
   AcquireSRWLockExclusive(&g_ctxCreateLock);
   FormatSetScreen(screen);

   const int gpuPrio = pvr_native_os_process_gpu_priority();
   const unsigned ctxFlags = (gpuPrio > 0) ? PIPE_CONTEXT_HIGH_PRIORITY
                           : (gpuPrio < 0) ? PIPE_CONTEXT_LOW_PRIORITY : 0u;
   struct pipe_context *pipe = screen->context_create(screen, NULL, ctxFlags);
   ReleaseSRWLockExclusive(&g_ctxCreateLock);
   const ULONGLONG contextDone = GetTickCount64();
   if (!pipe) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: CreateDevice FAILED: context_create returned NULL (screen=%s)\n",
                  GetCurrentProcessId(), screen->get_name ? screen->get_name(screen) : "(null)");
      SunxiReleaseDeviceScreen(own_screen);
      return E_OUTOFMEMORY;
   }

   pDevice->pipe = pipe;
   pDevice->own_screen = own_screen;
   if (pipe->set_device_reset_callback) {
      /* Learn about a lost Vulkan device (see SunxiDeviceLost in State.h). */
      struct pipe_device_reset_callback cb = {};
      cb.reset = SunxiDeviceResetCb;
      cb.data = pDevice;
      pipe->set_device_reset_callback(pipe, &cb);
   }
   /* The PowerVR Gallium driver (NIR only) lacks vertex formats D3D needs
    * (e.g. R8G8B8A8_UNORM): let u_vbuf translate them there. Zink keeps
    * CSO_NO_VBUF. Draws go through cso_draw_* (Draw.cpp) either way. */
   pDevice->cso = cso_create_context(pipe,
      (screen->shader_caps[MESA_SHADER_FRAGMENT].supported_irs & (1 << PIPE_SHADER_IR_TGSI)) ?
      CSO_NO_VBUF : 0);
   if (!pDevice->cso) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: CreateDevice FAILED: cso_create_context returned NULL\n",
                  GetCurrentProcessId());
      pipe->destroy(pipe);
      memset(pDevice, 0, sizeof *pDevice);
      SunxiReleaseDeviceScreen(own_screen);
      return E_OUTOFMEMORY;
   }

   pDevice->empty_vs = CreateEmptyShader(pDevice, MESA_SHADER_VERTEX);
   pDevice->empty_fs = CreateEmptyShader(pDevice, MESA_SHADER_FRAGMENT);
   if (!pDevice->empty_vs || !pDevice->empty_fs) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: CreateDevice FAILED: empty_vs=%p empty_fs=%p\n",
                  GetCurrentProcessId(), pDevice->empty_vs, pDevice->empty_fs);
      if (pDevice->empty_fs) DeleteEmptyShader(pDevice, MESA_SHADER_FRAGMENT, pDevice->empty_fs);
      if (pDevice->empty_vs) DeleteEmptyShader(pDevice, MESA_SHADER_VERTEX, pDevice->empty_vs);
      cso_destroy_context(pDevice->cso);
      pipe->destroy(pipe);
      memset(pDevice, 0, sizeof *pDevice);
      SunxiReleaseDeviceScreen(own_screen);
      return E_OUTOFMEMORY;
   }

   pipe->bind_vs_state(pipe, pDevice->empty_vs);
   pDevice->vs_current = pDevice->empty_vs;
   pipe->bind_fs_state(pipe, pDevice->empty_fs);
   pDevice->fs_current = pDevice->empty_fs;
   pDevice->nir_shaders = !(screen->shader_caps[MESA_SHADER_FRAGMENT].supported_irs &
                            (1 << PIPE_SHADER_IR_TGSI));
   pDevice->velems_changed = true;   /* bind an (empty) vertex element state before the first draw */
   pDevice->sample_mask = ~0u;       /* the Gallium default, until SetBlendState */

   pDevice->max_dual_source_render_targets =
         screen->caps.max_dual_source_render_targets;

   /* Every sampler slot starts with the D3D default sampler. */
   pDevice->default_sampler = CreateDefaultSampler(pDevice);
   static const mesa_shader_stage sampler_stages[] = {
      MESA_SHADER_VERTEX, MESA_SHADER_GEOMETRY, MESA_SHADER_FRAGMENT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(sampler_stages); i++) {
      const mesa_shader_stage stage = sampler_stages[i];
      const struct pipe_shader_caps *caps = &screen->shader_caps[stage];
      pDevice->max_samplers[stage] = MIN2(caps->max_texture_samplers, PIPE_MAX_SAMPLERS);
      pDevice->max_sampler_views[stage] = MIN2(caps->max_sampler_views, PIPE_MAX_SHADER_SAMPLER_VIEWS);
      BindSamplers(pDevice, stage);
   }

   pDevice->hRTCoreLayer = pCreateData->hRTCoreLayer;
   pDevice->hDevice = (HANDLE)pCreateData->hRTDevice.handle;
   pDevice->hRTAdapter = pAdapter ? pAdapter->hRTAdapter : NULL;
   pDevice->KTCallbacks = *pCreateData->pKTCallbacks;
   pDevice->UMCallbacks = *pCreateData->pUMCallbacks;
   pDevice->pDXGIBaseCallbacks = pCreateData->DXGIBaseDDI.pDXGIBaseCallbacks;

   pDevice->hContext = NULL;
   pDevice->has_wddm_context = false;
   if (pDevice->KTCallbacks.pfnCreateContextCb) {
      D3DDDICB_CREATECONTEXT ctxCb;
      memset(&ctxCb, 0, sizeof(ctxCb));
      ctxCb.NodeOrdinal = 0;
      ctxCb.EngineAffinity = 1;
      if (SUCCEEDED(pDevice->KTCallbacks.pfnCreateContextCb(pDevice->hDevice, &ctxCb)) &&
          ctxCb.hContext != NULL) {
         pDevice->hContext = ctxCb.hContext;
         pDevice->has_wddm_context = true;
         /* Node 0 tracking packets use this context (SunxiTrackGpuWork). */
         pDevice->track[0].hContext = ctxCb.hContext;
         pDevice->track[0].pCommandBuffer = ctxCb.pCommandBuffer;
         pDevice->track[0].CommandBufferSize = ctxCb.CommandBufferSize;
         pDevice->track[0].AllocationListSize = ctxCb.AllocationListSize;
         pDevice->track[0].PatchLocationListSize = ctxCb.PatchLocationListSize;
      }
   }

   pDevice->draw_so_target = NULL;

   if (0) {
      DebugPrintf("pDevice = %p\n", pDevice);
   }

   st_debug_parse();

#if SUPPORT_D3D11
   if (SunxiIsD3D11Interface(pCreateData->Interface)) {
      D3D11FillDeviceFuncs(pCreateData);
      D3D11FillDxgiFuncs(pCreateData);
   } else
#endif
   {
      FillD3D10Funcs(pCreateData);
   }

   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateDevice took %llu ms: context %llu, the rest %llu\n",
                      GetCurrentProcessId(), (unsigned long long)(GetTickCount64() - createStart),
                      (unsigned long long)(contextDone - createStart),
                      (unsigned long long)(GetTickCount64() - contextDone));

   static LONG s_devLog = 0;
   if (InterlockedIncrement(&s_devLog) <= 16) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: CreateDevice iface=0x%08x ver=0x%08x wddm=%d screen=%s\n",
                  GetCurrentProcessId(), pCreateData->Interface, pCreateData->Version,
                  pDevice->has_wddm_context ? 1 : 0,
                  screen && screen->get_name ? screen->get_name(screen) : "(null)");
   }

   if (pDevice->has_wddm_context) {
      return S_OK;
   } else {
      // Software-mode fallback (D3D_DRIVER_TYPE_SOFTWARE) without WDDM KMD
      return DXGI_STATUS_NO_REDIRECTION;
   }
}


/*
 * The D3D10.0 / D3D10.1 device function table and the DXGI 1.0 / 1.1
 * functions (moved out of CreateDevice unchanged).
 */
static void
FillD3D10Funcs(D3D10DDIARG_CREATEDEVICE *pCreateData)
{
   /*
    * Fill in the D3D10 DDI functions
    */
   D3D10DDI_DEVICEFUNCS *pDeviceFuncs = pCreateData->pDeviceFuncs;
   pDeviceFuncs->pfnDefaultConstantBufferUpdateSubresourceUP = ResourceUpdateSubResourceUP;
   pDeviceFuncs->pfnVsSetConstantBuffers = VsSetConstantBuffers;
   pDeviceFuncs->pfnPsSetShaderResources = PsSetShaderResources;
   pDeviceFuncs->pfnPsSetShader = PsSetShader;
   pDeviceFuncs->pfnPsSetSamplers = PsSetSamplers;
   pDeviceFuncs->pfnVsSetShader = VsSetShader;
   pDeviceFuncs->pfnDrawIndexed = DrawIndexed;
   pDeviceFuncs->pfnDraw = Draw;
   pDeviceFuncs->pfnDynamicIABufferMapNoOverwrite = ResourceMap;
   pDeviceFuncs->pfnDynamicIABufferUnmap = ResourceUnmap;
   pDeviceFuncs->pfnDynamicConstantBufferMapDiscard = ResourceMap;
   pDeviceFuncs->pfnDynamicIABufferMapDiscard = ResourceMap;
   pDeviceFuncs->pfnDynamicConstantBufferUnmap = ResourceUnmap;
   pDeviceFuncs->pfnPsSetConstantBuffers = PsSetConstantBuffers;
   pDeviceFuncs->pfnIaSetInputLayout = IaSetInputLayout;
   pDeviceFuncs->pfnIaSetVertexBuffers = IaSetVertexBuffers;
   pDeviceFuncs->pfnIaSetIndexBuffer = IaSetIndexBuffer;
   pDeviceFuncs->pfnDrawIndexedInstanced = DrawIndexedInstanced;
   pDeviceFuncs->pfnDrawInstanced = DrawInstanced;
   pDeviceFuncs->pfnDynamicResourceMapDiscard = ResourceMap;
   pDeviceFuncs->pfnDynamicResourceUnmap = ResourceUnmap;
   pDeviceFuncs->pfnGsSetConstantBuffers = GsSetConstantBuffers;
   pDeviceFuncs->pfnGsSetShader = GsSetShader;
   pDeviceFuncs->pfnIaSetTopology = IaSetTopology;
   pDeviceFuncs->pfnStagingResourceMap = ResourceMap;
   pDeviceFuncs->pfnStagingResourceUnmap = ResourceUnmap;
   pDeviceFuncs->pfnVsSetShaderResources = VsSetShaderResources;
   pDeviceFuncs->pfnVsSetSamplers = VsSetSamplers;
   pDeviceFuncs->pfnGsSetShaderResources = GsSetShaderResources;
   pDeviceFuncs->pfnGsSetSamplers = GsSetSamplers;
   pDeviceFuncs->pfnSetRenderTargets = SetRenderTargets;
   pDeviceFuncs->pfnShaderResourceViewReadAfterWriteHazard = ShaderResourceViewReadAfterWriteHazard;
   pDeviceFuncs->pfnResourceReadAfterWriteHazard = ResourceReadAfterWriteHazard;
   pDeviceFuncs->pfnSetBlendState = SetBlendState;
   pDeviceFuncs->pfnSetDepthStencilState = SetDepthStencilState;
   pDeviceFuncs->pfnSetRasterizerState = SetRasterizerState;
   pDeviceFuncs->pfnQueryEnd = QueryEnd;
   pDeviceFuncs->pfnQueryBegin = QueryBegin;
   pDeviceFuncs->pfnResourceCopyRegion = ResourceCopyRegion;
   pDeviceFuncs->pfnResourceUpdateSubresourceUP = ResourceUpdateSubResourceUP;
   pDeviceFuncs->pfnSoSetTargets = SoSetTargets;
   pDeviceFuncs->pfnDrawAuto = DrawAuto;
   pDeviceFuncs->pfnSetViewports = SetViewports;
   pDeviceFuncs->pfnSetScissorRects = SetScissorRects;
   pDeviceFuncs->pfnClearRenderTargetView = ClearRenderTargetView;
   pDeviceFuncs->pfnClearDepthStencilView = ClearDepthStencilView;
   pDeviceFuncs->pfnSetPredication = SetPredication;
   pDeviceFuncs->pfnQueryGetData = QueryGetData;
   pDeviceFuncs->pfnFlush = Flush;
   pDeviceFuncs->pfnGenMips = GenMips;
   pDeviceFuncs->pfnResourceCopy = ResourceCopy;
   pDeviceFuncs->pfnResourceResolveSubresource = ResourceResolveSubResource;
   pDeviceFuncs->pfnResourceMap = ResourceMap;
   pDeviceFuncs->pfnResourceUnmap = ResourceUnmap;
   pDeviceFuncs->pfnResourceIsStagingBusy = ResourceIsStagingBusy;
   pDeviceFuncs->pfnRelocateDeviceFuncs = RelocateDeviceFuncs;
   pDeviceFuncs->pfnCalcPrivateResourceSize = CalcPrivateResourceSize;
   pDeviceFuncs->pfnCalcPrivateOpenedResourceSize = CalcPrivateOpenedResourceSize;
   pDeviceFuncs->pfnCreateResource = CreateResource;
   pDeviceFuncs->pfnOpenResource = OpenResource;
   pDeviceFuncs->pfnDestroyResource = DestroyResource;
   pDeviceFuncs->pfnCalcPrivateShaderResourceViewSize = CalcPrivateShaderResourceViewSize;
   pDeviceFuncs->pfnCreateShaderResourceView = CreateShaderResourceView;
   pDeviceFuncs->pfnDestroyShaderResourceView = DestroyShaderResourceView;
   pDeviceFuncs->pfnCalcPrivateRenderTargetViewSize = CalcPrivateRenderTargetViewSize;
   pDeviceFuncs->pfnCreateRenderTargetView = CreateRenderTargetView;
   pDeviceFuncs->pfnDestroyRenderTargetView = DestroyRenderTargetView;
   pDeviceFuncs->pfnCalcPrivateDepthStencilViewSize = CalcPrivateDepthStencilViewSize;
   pDeviceFuncs->pfnCreateDepthStencilView = CreateDepthStencilView;
   pDeviceFuncs->pfnDestroyDepthStencilView = DestroyDepthStencilView;
   pDeviceFuncs->pfnCalcPrivateElementLayoutSize = CalcPrivateElementLayoutSize;
   pDeviceFuncs->pfnCreateElementLayout = CreateElementLayout;
   pDeviceFuncs->pfnDestroyElementLayout = DestroyElementLayout;
   pDeviceFuncs->pfnCalcPrivateBlendStateSize = CalcPrivateBlendStateSize;
   pDeviceFuncs->pfnCreateBlendState = CreateBlendState;
   pDeviceFuncs->pfnDestroyBlendState = DestroyBlendState;
   pDeviceFuncs->pfnCalcPrivateDepthStencilStateSize = CalcPrivateDepthStencilStateSize;
   pDeviceFuncs->pfnCreateDepthStencilState = CreateDepthStencilState;
   pDeviceFuncs->pfnDestroyDepthStencilState = DestroyDepthStencilState;
   pDeviceFuncs->pfnCalcPrivateRasterizerStateSize = CalcPrivateRasterizerStateSize;
   pDeviceFuncs->pfnCreateRasterizerState = CreateRasterizerState;
   pDeviceFuncs->pfnDestroyRasterizerState = DestroyRasterizerState;
   pDeviceFuncs->pfnCalcPrivateShaderSize = CalcPrivateShaderSize;
   pDeviceFuncs->pfnCreateVertexShader = CreateVertexShader;
   pDeviceFuncs->pfnCreateGeometryShader = CreateGeometryShader;
   pDeviceFuncs->pfnCreatePixelShader = CreatePixelShader;
   pDeviceFuncs->pfnCalcPrivateGeometryShaderWithStreamOutput = CalcPrivateGeometryShaderWithStreamOutput;
   pDeviceFuncs->pfnCreateGeometryShaderWithStreamOutput = CreateGeometryShaderWithStreamOutput;
   pDeviceFuncs->pfnDestroyShader = DestroyShader;
   pDeviceFuncs->pfnCalcPrivateSamplerSize = CalcPrivateSamplerSize;
   pDeviceFuncs->pfnCreateSampler = CreateSampler;
   pDeviceFuncs->pfnDestroySampler = DestroySampler;
   pDeviceFuncs->pfnCalcPrivateQuerySize = CalcPrivateQuerySize;
   pDeviceFuncs->pfnCreateQuery = CreateQuery;
   pDeviceFuncs->pfnDestroyQuery = DestroyQuery;
   pDeviceFuncs->pfnCheckFormatSupport = CheckFormatSupport;
   pDeviceFuncs->pfnCheckMultisampleQualityLevels = CheckMultisampleQualityLevels;
   pDeviceFuncs->pfnCheckCounterInfo = CheckCounterInfo;
   pDeviceFuncs->pfnCheckCounter = CheckCounter;
   pDeviceFuncs->pfnDestroyDevice = DestroyDevice;
   pDeviceFuncs->pfnSetTextFilterSize = SetTextFilterSize;
   if (pCreateData->Interface == D3D10_1_DDI_INTERFACE_VERSION ||
       pCreateData->Interface == D3D10_1_x_DDI_INTERFACE_VERSION ||
       pCreateData->Interface == D3D10_1_7_DDI_INTERFACE_VERSION) {
      D3D10_1DDI_DEVICEFUNCS *p10_1DeviceFuncs = pCreateData->p10_1DeviceFuncs;
      p10_1DeviceFuncs->pfnRelocateDeviceFuncs = RelocateDeviceFuncs1;
      p10_1DeviceFuncs->pfnCalcPrivateShaderResourceViewSize = CalcPrivateShaderResourceViewSize1;
      p10_1DeviceFuncs->pfnCreateShaderResourceView = CreateShaderResourceView1;
      p10_1DeviceFuncs->pfnCalcPrivateBlendStateSize = CalcPrivateBlendStateSize1;
      p10_1DeviceFuncs->pfnCreateBlendState = CreateBlendState1;
      p10_1DeviceFuncs->pfnResourceConvert = ResourceCopy;
      p10_1DeviceFuncs->pfnResourceConvertRegion = ResourceCopyRegion;
   }

   /*
    * Fill in DXGI DDI functions
    */
   pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions->pfnPresent =
      _Present;
   pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions->pfnGetGammaCaps =
      _GetGammaCaps;
   pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions->pfnSetDisplayMode =
      _SetDisplayMode;
   pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions->pfnSetResourcePriority =
      _SetResourcePriority;
   pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions->pfnQueryResourceResidency =
      _QueryResourceResidency;
   pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions->pfnRotateResourceIdentities =
      _RotateResourceIdentities;
   pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions->pfnBlt =
      _Blt;
   if (pCreateData->Interface == D3D10_0_7_DDI_INTERFACE_VERSION ||
       pCreateData->Interface == D3D10_1_7_DDI_INTERFACE_VERSION) {
      pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions2->pfnResolveSharedResource =
         _ResolveSharedResource;
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * DestroyDevice --
 *
 *    The DestroyDevice function destroys a graphics context.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DestroyDevice(D3D10DDI_HDEVICE hDevice)   // IN
{
   unsigned i;

   LOG_ENTRYPOINT();

   Device *pDevice = CastDevice(hDevice);
   if (!pDevice || !pDevice->pipe) {
      return;
   }
   struct pipe_context *pipe = pDevice->pipe;

   pipe->flush(pipe, NULL, 0);
   SunxiScanoutReap(pDevice, true);

   for (i = 0; i < PIPE_MAX_SO_BUFFERS; ++i) {
      pipe_so_target_reference(&pDevice->so_targets[i], NULL);
   }
   if (pDevice->draw_so_target) {
      pipe_so_target_reference(&pDevice->draw_so_target, NULL);
   }

   pipe->bind_fs_state(pipe, NULL);
   pipe->bind_vs_state(pipe, NULL);
   pDevice->vs_current = NULL;
#if SUPPORT_D3D11
   SunxiVideoDestroyDevice(pDevice);   /* the video processor's shaders and states */
#endif
   cso_destroy_context(pDevice->cso);

   DeleteEmptyShader(pDevice, MESA_SHADER_FRAGMENT, pDevice->empty_fs);
   DeleteEmptyShader(pDevice, MESA_SHADER_VERTEX, pDevice->empty_vs);

   util_unreference_framebuffer_state(&pDevice->fb);

   for (i = 0; i < PIPE_MAX_ATTRIBS; ++i) {
      if (!pDevice->vertex_buffers[i].is_user_buffer) {
         pipe_resource_reference(&pDevice->vertex_buffers[i].buffer.resource, NULL);
      }
   }

   pipe_resource_reference(&pDevice->index_buffer, NULL);

   static struct pipe_sampler_view * sampler_views[PIPE_MAX_SHADER_SAMPLER_VIEWS];
   static void * no_samplers[PIPE_MAX_SAMPLERS];
   memset(sampler_views, 0, sizeof sampler_views);
   static const mesa_shader_stage sampler_stages[] = {
      MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX, MESA_SHADER_GEOMETRY,
   };
   for (i = 0; i < ARRAY_SIZE(sampler_stages); i++) {
      const mesa_shader_stage stage = sampler_stages[i];
      if (pDevice->max_sampler_views[stage])
         pipe->set_sampler_views(pipe, stage, 0, pDevice->max_sampler_views[stage], 0, sampler_views);
      if (pDevice->max_samplers[stage])
         pipe->bind_sampler_states(pipe, stage, 0, pDevice->max_samplers[stage], no_samplers);
   }
   DestroyNullResources(pDevice);
   if (pDevice->default_sampler)
      pipe->delete_sampler_state(pipe, pDevice->default_sampler);

   pipe->destroy(pipe);

   SunxiTrackDestroy(pDevice);
   SunxiModesetRelease(pDevice);
   if (pDevice->has_wddm_context && pDevice->hContext &&
       pDevice->KTCallbacks.pfnDestroyContextCb) {
      D3DDDICB_DESTROYCONTEXT dctx;
      memset(&dctx, 0, sizeof(dctx));
      dctx.hContext = pDevice->hContext;
      pDevice->KTCallbacks.pfnDestroyContextCb(pDevice->hDevice, &dctx);
      pDevice->hContext = NULL;
      pDevice->has_wddm_context = false;
   }
   SunxiReleaseDeviceScreen(pDevice->own_screen);
   pDevice->own_screen = NULL;
}


/*
 * ----------------------------------------------------------------------
 *
 * RelocateDeviceFuncs --
 *
 *    The RelocateDeviceFuncs function notifies the user-mode
 *    display driver about the new location of the driver function table.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
RelocateDeviceFuncs(D3D10DDI_HDEVICE hDevice,                           // IN
                    __in struct D3D10DDI_DEVICEFUNCS *pDeviceFunctions) // IN
{
   LOG_ENTRYPOINT();

   /*
    * Nothing to do as we don't store a pointer to this entity.
    */
}


/*
 * ----------------------------------------------------------------------
 *
 * RelocateDeviceFuncs1 --
 *
 *    The RelocateDeviceFuncs1 function notifies the user-mode
 *    display driver about the new location of the driver function table.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
RelocateDeviceFuncs1(D3D10DDI_HDEVICE hDevice,                           // IN
                    __in struct D3D10_1DDI_DEVICEFUNCS *pDeviceFunctions) // IN
{
   LOG_ENTRYPOINT();

   /*
    * Nothing to do as we don't store a pointer to this entity.
    */
}


/*
 * ----------------------------------------------------------------------
 *
 * Flush --
 *
 *    The Flush function submits outstanding hardware commands that
 *    are in the hardware command buffer to the display miniport driver.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
Flush(D3D10DDI_HDEVICE hDevice)  // IN
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_FLUSH);

   Device *pDevice = CastDevice(hDevice);
   if (!pDevice || !pDevice->pipe) {
      return;
   }
   struct pipe_context *pipe = pDevice->pipe;

   pipe->flush(pipe, NULL, 0);

   if (SunxiDeviceLost(pDevice)) {
      SunxiReportDeviceLost(pDevice);
      return;
   }

   if (pDevice->has_wddm_context) {
      for (unsigned i = 0; i < PIPE_MAX_COLOR_BUFS; ++i) {
         Resource *rt = pDevice->rt_resources[i];
         if (rt && rt->hAllocation && (rt->wddm_shared || rt->wddm_primary) &&
             rt->wddm_dirty && !rt->wddm_present) {
            SunxiWddmSyncResourceToAlloc(pDevice, rt);
         }
      }
      /* Shared surfaces written since the last present that are no longer bound:
       * a DirectComposition client (D2D, e.g. Notepad's text) draws into its
       * surface, unbinds it, flushes and commits without ever presenting, and
       * DWM composes from it right after. Without this they were published only
       * at a present that never came, and DWM kept an empty text area. */
      if (pDevice->sunxi_num_dirty_shared)
         SunxiWddmPublishDirtyShared(pDevice, NULL);
   }
   SunxiTrackGpuWork(pDevice);
}


/*
 * GPU engine time for the OS (sunxi_gpu_uapi.h SUNXI_GPU_TRACK_CMD).
 * DXGKRNL measures an engine's busy time from the DMA packets it sees, and
 * the GPU jobs go to sunxi_gpu.sys by escape, so Task Manager showed the GPU
 * idle. After a flush, one tracking packet per node goes through pfnRenderCb
 * (16 bytes, no allocations) for the newest job sequence submitted on that
 * node; the kernel driver completes the packet when that job is done, and
 * DXGKRNL charges the time to this process. Only when the kernel driver says
 * it holds them (SUNXI_GPU_DEV_CAP_TRACK) and C:\ProgramData\sunxi\notrack
 * does not exist (read once per process, for A/B tests).
 */
extern "C" bool pvr_native_owns_screen(const struct pipe_screen *screen);
extern "C" bool pvr_native_os_track_supported(void);
extern "C" bool pvr_native_os_video_nodes_supported(void);
extern "C" uint64_t pvr_native_os_track_seq(unsigned node);

static void
SunxiTrackLog(const char *what, unsigned node, HRESULT hr)
{
   static volatile LONG s_log;
   if (InterlockedIncrement(&s_log) <= 8)
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: tracking packets for node %u: %s (0x%08lx)\n",
                         GetCurrentProcessId(), node, what, (unsigned long)hr);
}

/* A context of its own on node (compute), with its first command buffer. */
static bool
SunxiTrackContext(Device *pDevice, unsigned node)
{
   if (!pDevice->KTCallbacks.pfnCreateContextCb)
      return false;
   D3DDDICB_CREATECONTEXT ctxCb;
   memset(&ctxCb, 0, sizeof(ctxCb));
   ctxCb.NodeOrdinal = node;
   ctxCb.EngineAffinity = 1;
   const HRESULT hr = pDevice->KTCallbacks.pfnCreateContextCb(pDevice->hDevice, &ctxCb);
   if (FAILED(hr) || !ctxCb.hContext) {
      SunxiTrackLog("no context", node, hr);
      return false;
   }
   pDevice->track[node].hContext = ctxCb.hContext;
   pDevice->track[node].pCommandBuffer = ctxCb.pCommandBuffer;
   pDevice->track[node].CommandBufferSize = ctxCb.CommandBufferSize;
   pDevice->track[node].AllocationListSize = ctxCb.AllocationListSize;
   pDevice->track[node].PatchLocationListSize = ctxCb.PatchLocationListSize;
   pDevice->track[node].own_context = true;
   return true;
}

void
SunxiTrackGpuWork(Device *pDevice)
{
   if (!pDevice || !pDevice->has_wddm_context || !pDevice->KTCallbacks.pfnRenderCb || !pDevice->pipe)
      return;
   if (pDevice->track_state == 0) {
      pDevice->track_state =
         pvr_native_owns_screen(pDevice->pipe->screen) && pvr_native_os_track_supported() ? 1 : -1;
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: tracking packets %s\n", GetCurrentProcessId(),
                         pDevice->track_state > 0 ? "on" : "off");
   }
   if (pDevice->track_state < 0)
      return;

   for (unsigned node = 0; node < 3u; node++) {
      auto &t = pDevice->track[node];
      const uint64_t seq = pvr_native_os_track_seq(node);
      if (seq < t.seq)
         t.seq = 0;   /* a new adapter: its sequences start again */
      if (!seq || seq == t.seq || t.failed)
         continue;
      if (!t.hContext && !SunxiTrackContext(pDevice, node)) {
         t.failed = true;
         continue;
      }
      if (!t.pCommandBuffer || t.CommandBufferSize < sizeof(SUNXI_GPU_TRACK_CMD)) {
         SunxiTrackLog("no command buffer", node, E_FAIL);
         t.failed = true;
         continue;
      }
      const SUNXI_GPU_TRACK_CMD cmd = { SUNXI_GPU_TRACK_MAGIC, 0u, seq };
      memcpy(t.pCommandBuffer, &cmd, sizeof(cmd));
      D3DDDICB_RENDER render;
      memset(&render, 0, sizeof(render));
      render.CommandLength = sizeof(cmd);
      render.CommandOffset = 0;
      render.NewCommandBufferSize = t.CommandBufferSize;
      render.NewAllocationListSize = t.AllocationListSize;
      render.NewPatchLocationListSize = t.PatchLocationListSize;
      render.hContext = t.hContext;
      const HRESULT hr = pDevice->KTCallbacks.pfnRenderCb(pDevice->hDevice, &render);
      if (FAILED(hr)) {
         /* Once refused, never again on this device (the job itself is unaffected). */
         SunxiTrackLog("pfnRenderCb failed, off for this device", node, hr);
         t.failed = true;
         continue;
      }
      t.pCommandBuffer = render.pNewCommandBuffer;
      t.CommandBufferSize = render.NewCommandBufferSize;
      t.AllocationListSize = render.NewAllocationListSize;
      t.PatchLocationListSize = render.NewPatchLocationListSize;
      t.seq = seq;
   }
}

void
SunxiTrackVideoWork(Device *pDevice, unsigned node, uint32_t flags, uint64_t value)
{
   if (!pDevice || !pDevice->has_wddm_context || !pDevice->KTCallbacks.pfnRenderCb || !pDevice->pipe)
      return;
   if (node < 3u || node >= ARRAY_SIZE(pDevice->track) || !value)
      return;
   if (pDevice->track_state == 0) {
      pDevice->track_state =
         pvr_native_owns_screen(pDevice->pipe->screen) && pvr_native_os_track_supported() ? 1 : -1;
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: tracking packets %s\n", GetCurrentProcessId(),
                         pDevice->track_state > 0 ? "on" : "off");
   }
   if (pDevice->track_state < 0 || !pvr_native_os_video_nodes_supported())
      return;

   auto &t = pDevice->track[node];
   if (t.failed)
      return;
   if (!(flags & SUNXI_GPU_TRACK_FLAG_DURATION_US)) {
      if (value < t.seq)
         t.seq = 0;
      if (value == t.seq)
         return;
   }
   if (!t.hContext && !SunxiTrackContext(pDevice, node)) {
      t.failed = true;
      return;
   }
   if (!t.pCommandBuffer || t.CommandBufferSize < sizeof(SUNXI_GPU_TRACK_CMD)) {
      SunxiTrackLog("no command buffer", node, E_FAIL);
      t.failed = true;
      return;
   }
   const SUNXI_GPU_TRACK_CMD cmd = { SUNXI_GPU_TRACK_MAGIC, flags, value };
   memcpy(t.pCommandBuffer, &cmd, sizeof(cmd));
   D3DDDICB_RENDER render;
   memset(&render, 0, sizeof(render));
   render.CommandLength = sizeof(cmd);
   render.CommandOffset = 0;
   render.NewCommandBufferSize = t.CommandBufferSize;
   render.NewAllocationListSize = t.AllocationListSize;
   render.NewPatchLocationListSize = t.PatchLocationListSize;
   render.hContext = t.hContext;
   const HRESULT hr = pDevice->KTCallbacks.pfnRenderCb(pDevice->hDevice, &render);
   if (FAILED(hr)) {
      SunxiTrackLog("pfnRenderCb failed, off for this device", node, hr);
      t.failed = true;
      return;
   }
   t.pCommandBuffer = render.pNewCommandBuffer;
   t.CommandBufferSize = render.NewCommandBufferSize;
   t.AllocationListSize = render.NewAllocationListSize;
   t.PatchLocationListSize = render.NewPatchLocationListSize;
   if (!(flags & SUNXI_GPU_TRACK_FLAG_DURATION_US))
      t.seq = value;
}

void
SunxiTrackDestroy(Device *pDevice)
{
   if (!pDevice || !pDevice->KTCallbacks.pfnDestroyContextCb)
      return;
   for (unsigned node = 0; node < ARRAY_SIZE(pDevice->track); node++) {
      auto &t = pDevice->track[node];
      if (t.own_context && t.hContext) {
         D3DDDICB_DESTROYCONTEXT dctx;
         memset(&dctx, 0, sizeof(dctx));
         dctx.hContext = t.hContext;
         pDevice->KTCallbacks.pfnDestroyContextCb(pDevice->hDevice, &dctx);
      }
      memset(&t, 0, sizeof(t));
   }
}


/*
 * 4x MSAA is reported by default (feature level 10_1 needs it). Per process
 * at its first query:
 *   C:\ProgramData\sunxi\nomsaa exists -> no multisample support at all
 *     (the pre-MSAA behaviour, as an escape hatch);
 *   C:\ProgramData\sunxi\msaa holds "<max block bits> <report 2x>" ->
 *     experiment knobs (formats wider than the limit get no 4x; 2x is
 *     reported where 4x is) and every 4x answer is logged to the trace.
 */
static unsigned s_msaaMaxBits = 128;
static int s_msaa2x = 0;
static bool s_msaaLog = false;

static bool
SunxiMsaaEnabled(void)
{
#if defined(MESA_DEBUG) && MESA_DEBUG
   static int enabled = -1;
   if (enabled < 0) {
      if (GetFileAttributesA("C:\\ProgramData\\sunxi\\nomsaa") != INVALID_FILE_ATTRIBUTES) {
         enabled = 0;
         DebugPrintf("SUNXI_UMD[pid=%lu]: MSAA reporting disabled by nomsaa\n",
                     GetCurrentProcessId());
         return false;
      }
      enabled = 1;
      FILE *f = fopen("C:\\ProgramData\\sunxi\\msaa", "r");
      if (f) {
         unsigned bits = 0;
         int twox = 0;
         if (fscanf(f, "%u %d", &bits, &twox) >= 1 && bits)
            s_msaaMaxBits = bits;
         s_msaa2x = twox;
         s_msaaLog = true;
         fclose(f);
         DebugPrintf("SUNXI_UMD[pid=%lu]: MSAA experiment knobs (max %u bits, 2x %d)\n",
                     GetCurrentProcessId(), s_msaaMaxBits, s_msaa2x);
      }
   }
   return enabled != 0;
#else
   return true;
#endif
}

/*
 * The runtime cross-checks multisample support inside each family of
 * cast-compatible DXGI formats (the TYPELESS format and its typed members)
 * and fails device creation with DXGI_ERROR_DRIVER_INTERNAL_ERROR at the
 * first family whose members disagree: R32G32B32A32_TYPELESS maps to the
 * unsupported R32G32B32A32_UNORM, so it answered 0 while _FLOAT answered 4x.
 * Decide 4x per family instead, from the typed members that can be render
 * targets or depth buffers, and answer the same for every member.
 */
static void
SunxiDxgiFamily(DXGI_FORMAT Format, unsigned *lo, unsigned *hi)
{
   static const unsigned char ranges[][2] = {
      {1, 4},   {5, 8},   {9, 14},  {15, 18}, {19, 22}, {23, 25}, {27, 32},
      {33, 38}, {39, 43}, {44, 47}, {48, 52}, {53, 59}, {60, 64},
   };
   const unsigned f = (unsigned)Format;
   for (unsigned i = 0; i < ARRAY_SIZE(ranges); ++i) {
      if (f >= ranges[i][0] && f <= ranges[i][1]) {
         *lo = ranges[i][0];
         *hi = ranges[i][1];
         return;
      }
   }
   *lo = *hi = f;
}

static bool
SunxiDxgiTypeless(unsigned f)
{
   switch (f) {
   case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32_TYPELESS:
   case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R32G32_TYPELESS:
   case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
   case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT: case DXGI_FORMAT_R10G10B10A2_TYPELESS:
   case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R16G16_TYPELESS:
   case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R24G8_TYPELESS:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
   case DXGI_FORMAT_R8G8_TYPELESS: case DXGI_FORMAT_R16_TYPELESS:
   case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_TYPELESS:
   case DXGI_FORMAT_B8G8R8X8_TYPELESS:
      return true;
   default:
      return false;
   }
}

/* The format a render target of this format is stored in: A8_UNORM as
 * R8_UNORM on a screen that cannot draw to it (Device::alpha_targets). */
static enum pipe_format
SunxiTargetFormat(struct pipe_screen *screen, enum pipe_format format)
{
   return format == PIPE_FORMAT_A8_UNORM &&
          !screen->is_format_supported(screen, format, PIPE_TEXTURE_2D, 0, 0, PIPE_BIND_RENDER_TARGET) ?
          PIPE_FORMAT_R8_UNORM : format;
}


/* 1: 4x for the whole family, 0: none. Cached per process. */
static bool
SunxiMsaaFamily4x(struct pipe_screen *screen, DXGI_FORMAT Format)
{
   static signed char cache[256];
   static bool cache_init = false;
   if (!SunxiMsaaEnabled() || (unsigned)Format >= ARRAY_SIZE(cache))
      return false;
   if (!cache_init) {
      memset(cache, -1, sizeof cache);
      cache_init = true;
   }
   if (cache[Format] >= 0)
      return cache[Format] != 0;

   unsigned lo, hi;
   SunxiDxgiFamily(Format, &lo, &hi);
   unsigned members[4], n = 0;
   if (Format == DXGI_FORMAT_B8G8R8A8_UNORM || Format == DXGI_FORMAT_B8G8R8A8_TYPELESS ||
       Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) {
      members[n++] = DXGI_FORMAT_B8G8R8A8_UNORM;
      members[n++] = DXGI_FORMAT_B8G8R8A8_TYPELESS;
      members[n++] = DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
   } else if (Format == DXGI_FORMAT_B8G8R8X8_UNORM || Format == DXGI_FORMAT_B8G8R8X8_TYPELESS ||
              Format == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB) {
      members[n++] = DXGI_FORMAT_B8G8R8X8_UNORM;
      members[n++] = DXGI_FORMAT_B8G8R8X8_TYPELESS;
      members[n++] = DXGI_FORMAT_B8G8R8X8_UNORM_SRGB;
   }

   bool any = false, all = true;
   for (unsigned i = 0; i < (n ? n : hi - lo + 1); ++i) {
      const unsigned f = n ? members[i] : lo + i;
      if (SunxiDxgiTypeless(f))
         continue;
      const enum pipe_format pf = SunxiTargetFormat(screen, FormatTranslate((DXGI_FORMAT)f, false));
      if (pf == PIPE_FORMAT_NONE)
         continue;
      const unsigned bind = util_format_is_depth_or_stencil(pf) ? PIPE_BIND_DEPTH_STENCIL
                                                                : PIPE_BIND_RENDER_TARGET;
      if (!screen->is_format_supported(screen, pf, PIPE_TEXTURE_2D, 0, 0, bind))
         continue;   /* not a render target / depth format: no constraint */
      any = true;
      if (util_format_get_blocksizebits(pf) > s_msaaMaxBits ||
          !screen->is_format_supported(screen, pf, PIPE_TEXTURE_2D, 4, 4, bind))
         all = false;
   }
   const bool ok = any && all;
   if (n) {
      for (unsigned i = 0; i < n; ++i)
         cache[members[i]] = ok;
   } else {
      for (unsigned f = lo; f <= hi; ++f)
         cache[f] = ok;
   }
   return ok;
}


/*
 * ----------------------------------------------------------------------
 *
 * CheckFormatSupport --
 *
 *    The CheckFormatSupport function retrieves the capabilites that
 *    the device has with the specified format.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CheckFormatSupport(D3D10DDI_HDEVICE hDevice, // IN
                   DXGI_FORMAT Format,       // IN
                   __out UINT *pFormatCaps)  // OUT
{
   //LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   struct pipe_screen *screen = pipe->screen;

   *pFormatCaps = 0;

   if (Format == DXGI_FORMAT_NV12) {
      *pFormatCaps = D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE;
#if SUPPORT_D3D11
      if (pvr_native_os_mpo_supported())
         *pFormatCaps |= D3D11_1DDI_FORMAT_SUPPORT_MULTIPLANE_OVERLAY;
#endif
      return;
   }

   enum pipe_format format = FormatTranslate(Format, false);
   if (format == PIPE_FORMAT_NONE) {
      *pFormatCaps = D3D10_DDI_FORMAT_SUPPORT_NOT_SUPPORTED;
      return;
   }

   if (Format == DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM) {
      /*
       * We only need to support creation.
       * http://msdn.microsoft.com/en-us/library/windows/hardware/ff552818.aspx
       */
      return;
   }

   if (screen->is_format_supported(screen, SunxiTargetFormat(screen, format), PIPE_TEXTURE_2D, 0, 0,
                                   PIPE_BIND_RENDER_TARGET)) {
      *pFormatCaps |= D3D10_DDI_FORMAT_SUPPORT_RENDERTARGET;
      *pFormatCaps |= D3D10_DDI_FORMAT_SUPPORT_BLENDABLE;

      if (SunxiMsaaFamily4x(screen, Format))
         *pFormatCaps |= D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET;
   }

   if (screen->is_format_supported(screen, SunxiTargetFormat(screen, format), PIPE_TEXTURE_2D, 0, 0,
                                   PIPE_BIND_SAMPLER_VIEW)) {
      *pFormatCaps |= D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE;

      if (SunxiMsaaFamily4x(screen, Format))
         *pFormatCaps |= D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_LOAD;
   } else if (SunxiBcEmulated(screen, format)) {
      /* BCn the GPU cannot sample, kept decoded (Resource.cpp SunxiBc*). */
      *pFormatCaps |= D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE;
   }

   /* The D3D10 DDI has no separate depth-stencil caps: multisampled depth
    * buffers go through the same MULTISAMPLE_RENDERTARGET bit. Not for the
    * shader-view-only depth formats (R32_FLOAT_X8X24, X32_G8X24,
    * R24_UNORM_X8, X24_G8): the runtime failed device creation right after
    * their family was reported with it. */
   if (Format != DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS &&
       Format != DXGI_FORMAT_X32_TYPELESS_G8X24_UINT &&
       Format != DXGI_FORMAT_R24_UNORM_X8_TYPELESS &&
       Format != DXGI_FORMAT_X24_TYPELESS_G8_UINT &&
       util_format_is_depth_or_stencil(format) &&
       screen->is_format_supported(screen, format, PIPE_TEXTURE_2D, 0, 0,
                                   PIPE_BIND_DEPTH_STENCIL) &&
       SunxiMsaaFamily4x(screen, Format))
      *pFormatCaps |= D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET;

#if SUPPORT_D3D11
   if (pvr_native_os_mpo_supported() &&
       (Format == DXGI_FORMAT_B8G8R8A8_UNORM || Format == DXGI_FORMAT_B8G8R8X8_UNORM ||
        Format == DXGI_FORMAT_R8G8B8A8_UNORM || Format == DXGI_FORMAT_R10G10B10A2_UNORM ||
        Format == DXGI_FORMAT_B5G6R5_UNORM)) {
      *pFormatCaps |= D3D11_1DDI_FORMAT_SUPPORT_MULTIPLANE_OVERLAY;
   }
#endif

   /* SUNXI_FMTLOG in the environment logs every answer, to compare drivers. */
   static int s_fmtLog = -1;
   if (s_fmtLog < 0)
      s_fmtLog = getenv("SUNXI_FMTLOG") != NULL;

   if (s_fmtLog || (s_msaaLog && SunxiMsaaFamily4x(screen, Format)))
      DebugPrintf("SUNXI_UMD[pid=%lu]: CFS DXGI %u caps 0x%x\n", GetCurrentProcessId(),
                  (unsigned)Format, *pFormatCaps);
}


/*
 * ----------------------------------------------------------------------
 *
 * CheckMultisampleQualityLevels --
 *
 *    The CheckMultisampleQualityLevels function retrieves the number
 *    of quality levels that the device supports for the specified
 *    number of samples.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CheckMultisampleQualityLevels(D3D10DDI_HDEVICE hDevice,        // IN
                              DXGI_FORMAT Format,              // IN
                              UINT SampleCount,                // IN
                              __out UINT *pNumQualityLevels)   // OUT
{
   //LOG_ENTRYPOINT();

   /*
    * Feature level 10_1 requires 4x MSAA render targets for the common
    * formats. Without it D2D / XAML lost the content they render through
    * multisampled targets. One quality level for 1x and for every sample
    * count the driver supports as a render target.
    */
   *pNumQualityLevels = 0;
   if (!SunxiMsaaEnabled())
      return;   /* nomsaa: no levels at all */
   /* The same answer for every member of a cast-compatible family (see
    * SunxiMsaaFamily4x); 1x stays "no levels" like before so that only the
    * multisample answers change. */
   struct pipe_screen *screen = CastPipeContext(hDevice)->screen;
   bool family4x = SunxiMsaaFamily4x(screen, Format);
   /* A typed format must also carry the MULTISAMPLE_RENDERTARGET cap itself:
    * the runtime failed on R32_FLOAT_X8X24_TYPELESS (shader view only, caps
    * SAMPLE|MULTISAMPLE_LOAD) answering 4x, with or without that cap. Only
    * TYPELESS family heads may answer without caps (R32G32B32A32_TYPELESS
    * did, and passed). */
   if (family4x && !SunxiDxgiTypeless(Format)) {
      UINT caps = 0;
      CheckFormatSupport(hDevice, Format, &caps);
      if (!(caps & D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET))
         family4x = false;
   }
   if (Format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS ||
       Format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT ||
       Format == DXGI_FORMAT_R24_UNORM_X8_TYPELESS ||
       Format == DXGI_FORMAT_X24_TYPELESS_G8_UINT)
      family4x = false;
   if ((SampleCount == 4 && family4x) || (SampleCount == 2 && s_msaa2x && family4x))
      *pNumQualityLevels = 1;
   if (s_msaaLog && SampleCount == 4)
      DebugPrintf("SUNXI_UMD[pid=%lu]: CMQ DXGI %u x%u -> %u\n", GetCurrentProcessId(),
                  (unsigned)Format, SampleCount, *pNumQualityLevels);
}


/*
 * ----------------------------------------------------------------------
 *
 * SetTextFilterSize --
 *
 *    The SetTextFilterSize function sets the width and height
 *    of the monochrome convolution filter.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
SetTextFilterSize(D3D10DDI_HDEVICE hDevice,  // IN
                  UINT Width,                // IN
                  UINT Height)               // IN
{
   LOG_ENTRYPOINT();

   LOG_UNSUPPORTED(Width != 1 || Height != 1);
}
