/* SPDX-License-Identifier: MIT */

/*
 * D3D11Device.cpp --
 *    The D3D11.0 and D3D11.1 user-mode device DDI (D3D11DDI_DEVICEFUNCS,
 *    D3D11_1DDI_DEVICEFUNCS) and the DXGI 1.2 functions, on top of the
 *    D3D10.x frontend.
 *
 * The device stays what it was: 3D pipeline levels 10_0 and 10_1 only
 * (Adapter.cpp GetCaps), so the D3D11 runtime never asks for hull, domain
 * or compute shaders, unordered access views, indirect draws or dispatches.
 * Those entries are stubs that refuse creation and ignore the (NULL)
 * bindings the runtime makes when it resets state. Deferred contexts and
 * command lists are emulated by the runtime (no D3D11DDICAPS_COMMANDLISTS),
 * so their entries are NULL.
 *
 * Every other entry is either the D3D10 function itself, where the PFN type
 * of the D3D11 table is the D3D10 one (the compiler checks that: nothing
 * below is cast), or a thin adapter that converts a D3D11 argument into the
 * D3D10 form the frontend implements.
 *
 * Which entries a D3D11 driver may leave NULL, and the D3D11.1 table
 * layout, were cross-checked against the D3D11 translation layer of Triton
 * (thirdparty/triton tritonDDI.c, Copyright 2026 Turing Software LLC,
 * SPDX-License-Identifier: MIT); no code was taken from it.
 *
 * The video DDI (D3D11_1DDI_VIDEODEVICEFUNCS through pfnRetrieveSubObject)
 * is not offered yet: see D3D11_1RetrieveSubObject.
 */


#include "Device.h"
#include "Draw.h"
#include "DxgiFns.h"
#include "InputAssembly.h"
#include "OutputMerger.h"
#include "Query.h"
#include "Rasterizer.h"
#include "Resource.h"
#include "Shader.h"
#include "D3D11Device.h"
#include "State.h"
#include "Format.h"

#include "Debug.h"

#include "util/format/u_format.h"

#include <stddef.h>


#if SUPPORT_D3D11

/* 1 once the video DDI exists: pfnRetrieveSubObject is then installed. */
#define SUNXI_D3D11_VIDEO 0


/*
 * The D3D11 argument structures that are handed to D3D10 functions by a
 * pointer cast are prefix-compatible with the D3D10 ones: every D3D10
 * member at the same offset, the D3D11 members after them.
 */
#define SUNXI_SAME_MEMBER(s11, s10, m) \
   static_assert(offsetof(s11, m) == offsetof(s10, m) && \
                 sizeof(((s11 *)0)->m) == sizeof(((s10 *)0)->m), #s11 "::" #m)

/* D3D11DDIARG_CREATERESOURCE adds ByteStride, DecoderBufferType and
 * TextureLayout after pPrimaryDesc. */
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, pMipInfoList);
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, pInitialDataUP);
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, ResourceDimension);
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, Usage);
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, BindFlags);
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, MapFlags);
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, MiscFlags);
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, Format);
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, SampleDesc);
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, MipLevels);
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, ArraySize);
SUNXI_SAME_MEMBER(D3D11DDIARG_CREATERESOURCE, D3D10DDIARG_CREATERESOURCE, pPrimaryDesc);
static_assert(sizeof(D3D10DDIARG_CREATERESOURCE) <= offsetof(D3D11DDIARG_CREATERESOURCE, ByteStride),
              "D3D11DDIARG_CREATERESOURCE extends D3D10DDIARG_CREATERESOURCE");

/* D3D11_1_DDI_RASTERIZER_DESC adds ForcedSampleCount at the end. */
SUNXI_SAME_MEMBER(D3D11_1_DDI_RASTERIZER_DESC, D3D10_DDI_RASTERIZER_DESC, FillMode);
SUNXI_SAME_MEMBER(D3D11_1_DDI_RASTERIZER_DESC, D3D10_DDI_RASTERIZER_DESC, CullMode);
SUNXI_SAME_MEMBER(D3D11_1_DDI_RASTERIZER_DESC, D3D10_DDI_RASTERIZER_DESC, FrontCounterClockwise);
SUNXI_SAME_MEMBER(D3D11_1_DDI_RASTERIZER_DESC, D3D10_DDI_RASTERIZER_DESC, DepthBias);
SUNXI_SAME_MEMBER(D3D11_1_DDI_RASTERIZER_DESC, D3D10_DDI_RASTERIZER_DESC, DepthBiasClamp);
SUNXI_SAME_MEMBER(D3D11_1_DDI_RASTERIZER_DESC, D3D10_DDI_RASTERIZER_DESC, SlopeScaledDepthBias);
SUNXI_SAME_MEMBER(D3D11_1_DDI_RASTERIZER_DESC, D3D10_DDI_RASTERIZER_DESC, DepthClipEnable);
SUNXI_SAME_MEMBER(D3D11_1_DDI_RASTERIZER_DESC, D3D10_DDI_RASTERIZER_DESC, ScissorEnable);
SUNXI_SAME_MEMBER(D3D11_1_DDI_RASTERIZER_DESC, D3D10_DDI_RASTERIZER_DESC, MultisampleEnable);
SUNXI_SAME_MEMBER(D3D11_1_DDI_RASTERIZER_DESC, D3D10_DDI_RASTERIZER_DESC, AntialiasedLineEnable);
static_assert(sizeof(D3D10_DDI_RASTERIZER_DESC) <= offsetof(D3D11_1_DDI_RASTERIZER_DESC, ForcedSampleCount),
              "D3D11_1_DDI_RASTERIZER_DESC extends D3D10_DDI_RASTERIZER_DESC");

/* The core-layer callbacks of the D3D11 runtime (p11UMCallbacks) start with
 * the D3D10 ones; Device::UMCallbacks copies that prefix (CreateDevice). */
SUNXI_SAME_MEMBER(D3D11DDI_CORELAYER_DEVICECALLBACKS, D3D10DDI_CORELAYER_DEVICECALLBACKS, pfnSetErrorCb);
SUNXI_SAME_MEMBER(D3D11DDI_CORELAYER_DEVICECALLBACKS, D3D10DDI_CORELAYER_DEVICECALLBACKS, pfnStateTextFilterSizeCb);

#undef SUNXI_SAME_MEMBER


bool
SunxiIsD3D11Interface(UINT Interface)
{
   return Interface == D3D11_0_DDI_INTERFACE_VERSION ||
          Interface == D3D11_1_DDI_INTERFACE_VERSION;
}


/* An entry that feature levels 10_0 / 10_1 never use was called with work
 * to do: traced (the first few times per process and entry). */
static void
SunxiD3D11Unexpected(const char *func, volatile LONG *count)
{
   if (InterlockedIncrement(count) <= 4)
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: D3D11 DDI %s called with work at feature level 10_x, ignored\n",
                         GetCurrentProcessId(), func);
}

#define SUNXI_UNEXPECTED() \
   do { static volatile LONG s_count; SunxiD3D11Unexpected(__func__, &s_count); } while (0)


static bool
SunxiAnyHandle(const void *const *handles, UINT count)
{
   for (UINT i = 0; handles && i < count; ++i) {
      if (handles[i])
         return true;
   }
   return false;
}


/*
 * ----------------------------------------------------------------------
 * Device-wide entries.
 * ----------------------------------------------------------------------
 */

static void APIENTRY
RelocateDeviceFuncs11(D3D10DDI_HDEVICE hDevice, struct D3D11DDI_DEVICEFUNCS *pDeviceFunctions)
{
   /* Nothing to do: no pointer to the table is kept. */
}


static void APIENTRY
RelocateDeviceFuncs11_1(D3D10DDI_HDEVICE hDevice, struct D3D11_1DDI_DEVICEFUNCS *pDeviceFunctions)
{
   /* Nothing to do: no pointer to the table is kept. */
}


/*
 * D3D11.1 Flush: TRUE means the commands were submitted. Everything is
 * flushed every time, also with D3D11_1DDI_FLUSH_UNLESS_NO_COMMANDS (a flush
 * with nothing queued is cheap).
 */
static BOOL APIENTRY
Flush11_1(D3D10DDI_HDEVICE hDevice, UINT FlushFlags)
{
   Flush(hDevice);
   return TRUE;
}


/*
 * CheckFormatSupport of the D3D11 DDIs: the D3D10 answer, except that
 * D3D10_DDI_FORMAT_SUPPORT_NOT_SUPPORTED is only valid for
 * R10G10B10_XR_BIAS_A2_UNORM (d3d10umddi.h): a format the frontend does not
 * know at all (the D3D11 runtime asks for BC6H/BC7, the video formats,
 * B4G4R4A4 ...) answers 0, which also means "nothing".
 */
static void APIENTRY
CheckFormatSupport11(D3D10DDI_HDEVICE hDevice, DXGI_FORMAT Format, UINT *pFormatCaps)
{
   CheckFormatSupport(hDevice, Format, pFormatCaps);
   if (*pFormatCaps == D3D10_DDI_FORMAT_SUPPORT_NOT_SUPPORTED &&
       Format != DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM)
      *pFormatCaps = 0;
}


/*
 * The D3D11.1 DDI adds format bits that a D3D10 driver could not give, so
 * the runtime took them from its own tables: vertex buffer and typed buffer
 * use. Reported where the frontend can do them, so that nothing a D3D11
 * application could do on the D3D10.1 DDI is lost on this one. Vertex
 * formats the screen lacks are converted by u_vbuf on NIR screens (see
 * CreateDevice), which reads every plain format and R11G11B10_FLOAT.
 */
static bool
SunxiDxgiBufferFormat(DXGI_FORMAT Format)
{
   switch (Format) {
   case DXGI_FORMAT_UNKNOWN:
   case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32_TYPELESS:
   case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R32G32_TYPELESS:
   case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
   case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
   case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R8G8B8A8_TYPELESS:
   case DXGI_FORMAT_R16G16_TYPELESS: case DXGI_FORMAT_R32_TYPELESS:
   case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
   case DXGI_FORMAT_R8G8_TYPELESS: case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R8_TYPELESS:
   case DXGI_FORMAT_R1_UNORM: case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
   case DXGI_FORMAT_R8G8_B8G8_UNORM: case DXGI_FORMAT_G8R8_G8B8_UNORM:
   case DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM:
   case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8X8_TYPELESS:
      return false;
   default:
      /* The video formats and B4G4R4A4 come after these. */
      return (unsigned)Format <= (unsigned)DXGI_FORMAT_B8G8R8X8_UNORM_SRGB;
   }
}


static void APIENTRY
CheckFormatSupport11_1(D3D10DDI_HDEVICE hDevice, DXGI_FORMAT Format, UINT *pFormatCaps)
{
   CheckFormatSupport11(hDevice, Format, pFormatCaps);
   if ((*pFormatCaps & D3D10_DDI_FORMAT_SUPPORT_NOT_SUPPORTED) || !SunxiDxgiBufferFormat(Format))
      return;

   Device *pDevice = CastDevice(hDevice);
   struct pipe_screen *screen = pDevice->pipe->screen;
   const enum pipe_format format = FormatTranslate(Format, false);
   if (format == PIPE_FORMAT_NONE || util_format_is_compressed(format) ||
       util_format_is_depth_or_stencil(format) || util_format_is_srgb(format))
      return;

   const struct util_format_description *desc = util_format_description(format);
   const bool vbufConverts = pDevice->nir_shaders &&
      (desc->layout == UTIL_FORMAT_LAYOUT_PLAIN || format == PIPE_FORMAT_R11G11B10_FLOAT);
   if (vbufConverts ||
       screen->is_format_supported(screen, format, PIPE_BUFFER, 0, 0, PIPE_BIND_VERTEX_BUFFER))
      *pFormatCaps |= D3D11_1DDI_FORMAT_SUPPORT_VERTEX_BUFFER;
   if (screen->is_format_supported(screen, format, PIPE_BUFFER, 0, 0, PIPE_BIND_SAMPLER_VIEW))
      *pFormatCaps |= D3D11_1DDI_FORMAT_SUPPORT_BUFFER;
}


/*
 * ----------------------------------------------------------------------
 * Resources and views.
 * ----------------------------------------------------------------------
 */

/*
 * What feature levels 10_0 / 10_1 cannot have: unordered access, and the
 * buffers that only compute on shader model 4.x
 * (D3D11DDICAPS_SHADER_COMPUTE_PLUS_RAW_AND_STRUCTURED_BUFFERS_IN_SHADER_4_X,
 * not claimed) would allow. The video bind flags (decoder, encoder,
 * capture) are ignored: the frontend binds what it knows.
 */
static bool
SunxiResource11Supported(const D3D11DDIARG_CREATERESOURCE *pCreateResource)
{
   return !(pCreateResource->BindFlags & D3D11_DDI_BIND_UNORDERED_ACCESS) &&
          !(pCreateResource->MiscFlags & (D3D11_DDI_RESOURCE_MISC_DRAWINDIRECT_ARGS |
                                          D3D11_DDI_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS |
                                          D3D11_DDI_RESOURCE_MISC_BUFFER_STRUCTURED));
}


static SIZE_T APIENTRY
CalcPrivateResourceSize11(D3D10DDI_HDEVICE hDevice, const D3D11DDIARG_CREATERESOURCE *pCreateResource)
{
   return CalcPrivateResourceSize(hDevice,
                                  reinterpret_cast<const D3D10DDIARG_CREATERESOURCE *>(pCreateResource));
}


static void APIENTRY
CreateResource11(D3D10DDI_HDEVICE hDevice, const D3D11DDIARG_CREATERESOURCE *pCreateResource,
                 D3D10DDI_HRESOURCE hResource, D3D10DDI_HRTRESOURCE hRTResource)
{
   if (!SunxiResource11Supported(pCreateResource)) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateResource11 refused: bind 0x%x misc 0x%x\n",
                         GetCurrentProcessId(), pCreateResource->BindFlags, pCreateResource->MiscFlags);
      memset(CastResource(hResource), 0, sizeof(Resource));
      SetError(hDevice, E_INVALIDARG);
      return;
   }
   CreateResource(hDevice, reinterpret_cast<const D3D10DDIARG_CREATERESOURCE *>(pCreateResource),
                  hResource, hRTResource);
}


/*
 * D3D11DDIARG_CREATESHADERRESOURCEVIEW is the D3D10.1 view plus BufferEx
 * (ResourceDimension D3D11DDIRESOURCE_BUFFEREX). A BufferEx view without
 * the RAW flag is a buffer view; raw views need compute on shader model 4.x
 * and are refused.
 */
static bool
SunxiSrv11To10_1(const D3D11DDIARG_CREATESHADERRESOURCEVIEW *p11,
                 D3D10_1DDIARG_CREATESHADERRESOURCEVIEW *p10)
{
   memset(p10, 0, sizeof *p10);
   p10->hDrvResource = p11->hDrvResource;
   p10->Format = p11->Format;
   p10->ResourceDimension = p11->ResourceDimension;
   switch (p11->ResourceDimension) {
   case D3D10DDIRESOURCE_BUFFER:
      p10->Buffer = p11->Buffer;
      return true;
   case D3D10DDIRESOURCE_TEXTURE1D:
      p10->Tex1D = p11->Tex1D;
      return true;
   case D3D10DDIRESOURCE_TEXTURE2D:
      p10->Tex2D = p11->Tex2D;
      return true;
   case D3D10DDIRESOURCE_TEXTURE3D:
      p10->Tex3D = p11->Tex3D;
      return true;
   case D3D10DDIRESOURCE_TEXTURECUBE:
      p10->TexCube = p11->TexCube;   /* First2DArrayFace / NumCubes: cube arrays */
      return true;
   case D3D11DDIRESOURCE_BUFFEREX:
      if (p11->BufferEx.Flags & D3D11_DDI_BUFFEREX_SRV_FLAG_RAW)
         return false;
      p10->ResourceDimension = D3D10DDIRESOURCE_BUFFER;
      p10->Buffer.FirstElement = p11->BufferEx.FirstElement;
      p10->Buffer.NumElements = p11->BufferEx.NumElements;
      return true;
   default:
      return false;
   }
}


static SIZE_T APIENTRY
CalcPrivateShaderResourceViewSize11(D3D10DDI_HDEVICE hDevice,
                                    const D3D11DDIARG_CREATESHADERRESOURCEVIEW *pCreateSRView)
{
   D3D10_1DDIARG_CREATESHADERRESOURCEVIEW desc;
   SunxiSrv11To10_1(pCreateSRView, &desc);
   return CalcPrivateShaderResourceViewSize1(hDevice, &desc);
}


static void APIENTRY
CreateShaderResourceView11(D3D10DDI_HDEVICE hDevice,
                           const D3D11DDIARG_CREATESHADERRESOURCEVIEW *pCreateSRView,
                           D3D10DDI_HSHADERRESOURCEVIEW hShaderResourceView,
                           D3D10DDI_HRTSHADERRESOURCEVIEW hRTShaderResourceView)
{
   D3D10_1DDIARG_CREATESHADERRESOURCEVIEW desc;
   if (!SunxiSrv11To10_1(pCreateSRView, &desc)) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateShaderResourceView11 refused: dimension %u\n",
                         GetCurrentProcessId(), (unsigned)pCreateSRView->ResourceDimension);
      memset(CastShaderResourceView(hShaderResourceView), 0, sizeof(ShaderResourceView));
      SetError(hDevice, E_INVALIDARG);
      return;
   }
   CreateShaderResourceView1(hDevice, &desc, hShaderResourceView, hRTShaderResourceView);
}


/*
 * D3D11DDIARG_CREATEDEPTHSTENCILVIEW has Flags between ResourceDimension
 * and the union: not prefix-compatible with the D3D10 struct, copied.
 * Read-only depth / stencil views (Flags) belong to feature level 11_0;
 * honouring them would need the bound depth-stencil state's writes masked
 * while such a view is bound, which nothing here does. Refused.
 */
static void
SunxiDsv11To10(const D3D11DDIARG_CREATEDEPTHSTENCILVIEW *p11, D3D10DDIARG_CREATEDEPTHSTENCILVIEW *p10)
{
   memset(p10, 0, sizeof *p10);
   p10->hDrvResource = p11->hDrvResource;
   p10->Format = p11->Format;
   p10->ResourceDimension = p11->ResourceDimension;
   switch (p11->ResourceDimension) {
   case D3D10DDIRESOURCE_TEXTURE1D:
      p10->Tex1D = p11->Tex1D;
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      p10->Tex2D = p11->Tex2D;
      break;
   case D3D10DDIRESOURCE_TEXTURECUBE:
      p10->TexCube = p11->TexCube;
      break;
   default:
      break;
   }
}


static SIZE_T APIENTRY
CalcPrivateDepthStencilViewSize11(D3D10DDI_HDEVICE hDevice,
                                  const D3D11DDIARG_CREATEDEPTHSTENCILVIEW *pCreateDepthStencilView)
{
   D3D10DDIARG_CREATEDEPTHSTENCILVIEW desc;
   SunxiDsv11To10(pCreateDepthStencilView, &desc);
   return CalcPrivateDepthStencilViewSize(hDevice, &desc);
}


static void APIENTRY
CreateDepthStencilView11(D3D10DDI_HDEVICE hDevice,
                         const D3D11DDIARG_CREATEDEPTHSTENCILVIEW *pCreateDepthStencilView,
                         D3D10DDI_HDEPTHSTENCILVIEW hDepthStencilView,
                         D3D10DDI_HRTDEPTHSTENCILVIEW hRTDepthStencilView)
{
   if (pCreateDepthStencilView->Flags & D3D11_DDI_CREATE_DSV_FLAG_MASK) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateDepthStencilView11 refused: read-only flags 0x%x\n",
                         GetCurrentProcessId(), pCreateDepthStencilView->Flags);
      memset(CastDepthStencilView(hDepthStencilView), 0, sizeof(DepthStencilView));
      SetError(hDevice, E_INVALIDARG);
      return;
   }
   D3D10DDIARG_CREATEDEPTHSTENCILVIEW desc;
   SunxiDsv11To10(pCreateDepthStencilView, &desc);
   CreateDepthStencilView(hDevice, &desc, hDepthStencilView, hRTDepthStencilView);
}


/*
 * SetRenderTargets of the D3D11 DDIs: the D3D10 one plus unordered access
 * views for pixel shaders, which feature levels 10_x do not have (the
 * runtime only ever unbinds them).
 */
static void APIENTRY
SetRenderTargets11(D3D10DDI_HDEVICE hDevice,
                   const D3D10DDI_HRENDERTARGETVIEW *phRenderTargetView,
                   UINT NumRTVs,
                   UINT ClearSlots,
                   D3D10DDI_HDEPTHSTENCILVIEW hDepthStencilView,
                   const D3D11DDI_HUNORDEREDACCESSVIEW *phUnorderedAccessView,
                   const UINT *pUAVInitialCounts,
                   UINT UAVStartSlot,
                   UINT NumUAVs,
                   UINT UAVRangeStart,
                   UINT UAVRangeSize)
{
   if (NumUAVs && SunxiAnyHandle((const void *const *)phUnorderedAccessView, NumUAVs))
      SUNXI_UNEXPECTED();
   SetRenderTargets(hDevice, phRenderTargetView, NumRTVs, ClearSlots, hDepthStencilView);
}


/*
 * ClearView (D3D11.1): render target views only. Unordered access views
 * and the video views do not exist at this stage.
 */
static void APIENTRY
ClearView11_1(D3D10DDI_HDEVICE hDevice, D3D11DDI_HANDLETYPE viewType, VOID *hView,
              const FLOAT Color[4], const D3D10_DDI_RECT *pRect, UINT NumRects)
{
   if (!hView)
      return;
   if (viewType != D3D10DDI_HT_RENDERTARGETVIEW) {
      SUNXI_UNEXPECTED();
      return;
   }
   D3D10DDI_HRENDERTARGETVIEW hRenderTargetView;
   hRenderTargetView.pDrvPrivate = hView;
   ClearRenderTargetViewRects(hDevice, hRenderTargetView, Color, pRect, NumRects);
}


/*
 * Discard (D3D11.1 DiscardResource / DiscardView): the contents may be
 * dropped. Keeping them is always correct; a tiler could skip the load of
 * the tile memory here, which the PowerVR driver is not told yet.
 */
static void APIENTRY
Discard11_1(D3D10DDI_HDEVICE hDevice, D3D11DDI_HANDLETYPE HandleType, VOID *hResourceOrView,
            const D3D10_DDI_RECT *pRects, UINT NumRects)
{
}


static void APIENTRY
CheckDirectFlipSupport11_1(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
                           D3D10DDI_HRESOURCE hResourceToFlip, UINT CheckDirectFlipFlags,
                           BOOL *pSupported)
{
   /* DWM keeps composing (copying) the application's buffer. */
   if (pSupported)
      *pSupported = FALSE;
}


/*
 * UpdateSubresourceUP of the D3D11.1 DDI. CopyFlags NO_OVERWRITE / DISCARD
 * are promises about the destination that a synchronized update does not
 * need.
 */
static void APIENTRY
ResourceUpdateSubResourceUP11_1(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDstResource,
                                UINT DstSubResource, const D3D10_DDI_BOX *pDstBox,
                                const VOID *pSysMemUP, UINT RowPitch, UINT DepthPitch,
                                UINT CopyFlags)
{
   ResourceUpdateSubResourceUP(hDevice, hDstResource, DstSubResource, pDstBox, pSysMemUP,
                               RowPitch, DepthPitch);
}


/*
 * SetResourceMinLOD (D3D11_RESOURCE_MISC_RESOURCE_CLAMP): not applied. The
 * clamp would have to be added to every sampler view of the resource; until
 * then such a resource samples mips finer than the application asked for.
 * Nothing is stored.
 */
static void APIENTRY
SetResourceMinLOD11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource, FLOAT MinLOD)
{
   if (MinLOD > 0.0f)
      SUNXI_UNEXPECTED();
}


/*
 * ----------------------------------------------------------------------
 * State objects.
 * ----------------------------------------------------------------------
 */

/* The D3D11.1 blend description is the D3D10.1 one plus a logic op per
 * target. Logic ops are not implemented (D3D11_OPTIONS.OutputMergerLogicOp
 * is FALSE): a description that enables one is refused. */
static bool
SunxiBlend11_1To10_1(const D3D11_1_DDI_BLEND_DESC *p11, D3D10_1_DDI_BLEND_DESC *p10)
{
   bool ok = true;
   memset(p10, 0, sizeof *p10);
   p10->AlphaToCoverageEnable = p11->AlphaToCoverageEnable;
   p10->IndependentBlendEnable = p11->IndependentBlendEnable;
   for (unsigned i = 0; i < D3D10_DDI_SIMULTANEOUS_RENDER_TARGET_COUNT; ++i) {
      const D3D11_1_DDI_RENDER_TARGET_BLEND_DESC *s = &p11->RenderTarget[i];
      D3D10_DDI_RENDER_TARGET_BLEND_DESC1 *d = &p10->RenderTarget[i];
      d->BlendEnable = s->BlendEnable;
      d->SrcBlend = s->SrcBlend;
      d->DestBlend = s->DestBlend;
      d->BlendOp = s->BlendOp;
      d->SrcBlendAlpha = s->SrcBlendAlpha;
      d->DestBlendAlpha = s->DestBlendAlpha;
      d->BlendOpAlpha = s->BlendOpAlpha;
      d->RenderTargetWriteMask = s->RenderTargetWriteMask;
      if (s->LogicOpEnable)
         ok = false;
   }
   return ok;
}


static SIZE_T APIENTRY
CalcPrivateBlendStateSize11_1(D3D10DDI_HDEVICE hDevice, const D3D11_1_DDI_BLEND_DESC *pBlendDesc)
{
   D3D10_1_DDI_BLEND_DESC desc;
   SunxiBlend11_1To10_1(pBlendDesc, &desc);
   return CalcPrivateBlendStateSize1(hDevice, &desc);
}


static void APIENTRY
CreateBlendState11_1(D3D10DDI_HDEVICE hDevice, const D3D11_1_DDI_BLEND_DESC *pBlendDesc,
                     D3D10DDI_HBLENDSTATE hBlendState, D3D10DDI_HRTBLENDSTATE hRTBlendState)
{
   D3D10_1_DDI_BLEND_DESC desc;
   if (!SunxiBlend11_1To10_1(pBlendDesc, &desc)) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateBlendState11_1 refused: logic op\n",
                         GetCurrentProcessId());
      memset(CastBlendState(hBlendState), 0, sizeof(BlendState));
      SetError(hDevice, E_INVALIDARG);
      return;
   }
   CreateBlendState1(hDevice, &desc, hBlendState, hRTBlendState);
}


static SIZE_T APIENTRY
CalcPrivateRasterizerStateSize11_1(D3D10DDI_HDEVICE hDevice,
                                   const D3D11_1_DDI_RASTERIZER_DESC *pRasterizerDesc)
{
   return CalcPrivateRasterizerStateSize(
      hDevice, reinterpret_cast<const D3D10_DDI_RASTERIZER_DESC *>(pRasterizerDesc));
}


/* ForcedSampleCount (target-independent rasterization) belongs to feature
 * level 11_1: anything but 0 is refused. */
static void APIENTRY
CreateRasterizerState11_1(D3D10DDI_HDEVICE hDevice, const D3D11_1_DDI_RASTERIZER_DESC *pRasterizerDesc,
                          D3D10DDI_HRASTERIZERSTATE hRasterizerState,
                          D3D10DDI_HRTRASTERIZERSTATE hRTRasterizerState)
{
   if (pRasterizerDesc->ForcedSampleCount) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateRasterizerState11_1 refused: forced sample count %u\n",
                         GetCurrentProcessId(), pRasterizerDesc->ForcedSampleCount);
      memset(CastRasterizerState(hRasterizerState), 0, sizeof(RasterizerState));
      SetError(hDevice, E_INVALIDARG);
      return;
   }
   CreateRasterizerState(hDevice, reinterpret_cast<const D3D10_DDI_RASTERIZER_DESC *>(pRasterizerDesc),
                         hRasterizerState, hRTRasterizerState);
}


/*
 * ----------------------------------------------------------------------
 * Shaders.
 *
 * The frontend never reads the stage signatures (it translates the DXBC
 * declarations), so the D3D11.1 signature structs, whose entries have
 * another size than the D3D10 ones, are not passed on: NULL instead.
 * ----------------------------------------------------------------------
 */

static SIZE_T APIENTRY
CalcPrivateShaderSize11_1(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode,
                          const D3D11_1DDIARG_STAGE_IO_SIGNATURES *pSignatures)
{
   return CalcPrivateShaderSize(hDevice, pShaderCode, NULL);
}


static void APIENTRY
CreateVertexShader11_1(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                       D3D10DDI_HRTSHADER hRTShader, const D3D11_1DDIARG_STAGE_IO_SIGNATURES *pSignatures)
{
   CreateVertexShader(hDevice, pShaderCode, hShader, hRTShader, NULL);
}


static void APIENTRY
CreateGeometryShader11_1(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                         D3D10DDI_HRTSHADER hRTShader, const D3D11_1DDIARG_STAGE_IO_SIGNATURES *pSignatures)
{
   CreateGeometryShader(hDevice, pShaderCode, hShader, hRTShader, NULL);
}


static void APIENTRY
CreatePixelShader11_1(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                      D3D10DDI_HRTSHADER hRTShader, const D3D11_1DDIARG_STAGE_IO_SIGNATURES *pSignatures)
{
   CreatePixelShader(hDevice, pShaderCode, hShader, hRTShader, NULL);
}


static SIZE_T APIENTRY
CalcPrivateGeometryShaderWithStreamOutput11(
   D3D10DDI_HDEVICE hDevice, const D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pData,
   const D3D10DDIARG_STAGE_IO_SIGNATURES *pSignatures)
{
   return sizeof(Shader);
}


static void APIENTRY
CreateGeometryShaderWithStreamOutput11_0(
   D3D10DDI_HDEVICE hDevice, const D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pData,
   D3D10DDI_HSHADER hShader, D3D10DDI_HRTSHADER hRTShader,
   const D3D10DDIARG_STAGE_IO_SIGNATURES *pSignatures)
{
   CreateGeometryShaderWithStreamOutput11(hDevice, pData, hShader, hRTShader);
}


static SIZE_T APIENTRY
CalcPrivateGeometryShaderWithStreamOutput11_1(
   D3D10DDI_HDEVICE hDevice, const D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pData,
   const D3D11_1DDIARG_STAGE_IO_SIGNATURES *pSignatures)
{
   return sizeof(Shader);
}


static void APIENTRY
CreateGeometryShaderWithStreamOutput11_1(
   D3D10DDI_HDEVICE hDevice, const D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pData,
   D3D10DDI_HSHADER hShader, D3D10DDI_HRTSHADER hRTShader,
   const D3D11_1DDIARG_STAGE_IO_SIGNATURES *pSignatures)
{
   CreateGeometryShaderWithStreamOutput11(hDevice, pData, hShader, hRTShader);
}


/* A shader stage that feature levels 10_x do not have: the runtime never
 * creates one there. Refused, the private storage left zeroed (an empty
 * Shader that DestroyShader can take). */
static void
SunxiRefuseShader(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader, const char *what)
{
   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: %s refused at feature level 10_x\n",
                      GetCurrentProcessId(), what);
   memset(CastShader(hShader), 0, sizeof(Shader));
   SetError(hDevice, E_INVALIDARG);
}


static SIZE_T APIENTRY
CalcPrivateTessellationShaderSize11(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode,
                                    const D3D11DDIARG_TESSELLATION_IO_SIGNATURES *pSignatures)
{
   return sizeof(Shader);
}


static SIZE_T APIENTRY
CalcPrivateTessellationShaderSize11_1(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode,
                                      const D3D11_1DDIARG_TESSELLATION_IO_SIGNATURES *pSignatures)
{
   return sizeof(Shader);
}


static void APIENTRY
CreateHullShader11(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                   D3D10DDI_HRTSHADER hRTShader, const D3D11DDIARG_TESSELLATION_IO_SIGNATURES *pSignatures)
{
   SunxiRefuseShader(hDevice, hShader, "CreateHullShader");
}


static void APIENTRY
CreateHullShader11_1(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                     D3D10DDI_HRTSHADER hRTShader,
                     const D3D11_1DDIARG_TESSELLATION_IO_SIGNATURES *pSignatures)
{
   SunxiRefuseShader(hDevice, hShader, "CreateHullShader");
}


static void APIENTRY
CreateDomainShader11(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                     D3D10DDI_HRTSHADER hRTShader, const D3D11DDIARG_TESSELLATION_IO_SIGNATURES *pSignatures)
{
   SunxiRefuseShader(hDevice, hShader, "CreateDomainShader");
}


static void APIENTRY
CreateDomainShader11_1(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                       D3D10DDI_HRTSHADER hRTShader,
                       const D3D11_1DDIARG_TESSELLATION_IO_SIGNATURES *pSignatures)
{
   SunxiRefuseShader(hDevice, hShader, "CreateDomainShader");
}


static void APIENTRY
CreateComputeShader11(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                      D3D10DDI_HRTSHADER hRTShader)
{
   SunxiRefuseShader(hDevice, hShader, "CreateComputeShader");
}


/* Hull, domain and compute stage bindings: the runtime binds NULL there
 * when it resets state; nothing can be bound at 10_x. */
static void APIENTRY
SetShaderNoStage(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader)
{
   if (hShader.pDrvPrivate)
      SUNXI_UNEXPECTED();
}


static void APIENTRY
SetShaderResourcesNoStage(D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumViews,
                          const D3D10DDI_HSHADERRESOURCEVIEW *phShaderResourceViews)
{
   if (SunxiAnyHandle((const void *const *)phShaderResourceViews, NumViews))
      SUNXI_UNEXPECTED();
}


static void APIENTRY
SetSamplersNoStage(D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumSamplers,
                   const D3D10DDI_HSAMPLER *phSamplers)
{
   if (SunxiAnyHandle((const void *const *)phSamplers, NumSamplers))
      SUNXI_UNEXPECTED();
}


static void APIENTRY
SetConstantBuffersNoStage(D3D10DDI_HDEVICE hDevice, UINT StartBuffer, UINT NumBuffers,
                          const D3D10DDI_HRESOURCE *phBuffers)
{
   if (SunxiAnyHandle((const void *const *)phBuffers, NumBuffers))
      SUNXI_UNEXPECTED();
}


static void APIENTRY
SetConstantBuffersNoStage11_1(D3D10DDI_HDEVICE hDevice, UINT StartBuffer, UINT NumBuffers,
                              const D3D10DDI_HRESOURCE *phBuffers, const UINT *pFirstConstant,
                              const UINT *pNumConstants)
{
   if (SunxiAnyHandle((const void *const *)phBuffers, NumBuffers))
      SUNXI_UNEXPECTED();
}


/* The D3D11.1 constant buffer setters of the three stages there are. */
static void APIENTRY
VsSetConstantBuffers11_1(D3D10DDI_HDEVICE hDevice, UINT StartBuffer, UINT NumBuffers,
                         const D3D10DDI_HRESOURCE *phBuffers, const UINT *pFirstConstant,
                         const UINT *pNumConstants)
{
   SetConstantBuffers11_1(MESA_SHADER_VERTEX, hDevice, StartBuffer, NumBuffers, phBuffers,
                          pFirstConstant, pNumConstants);
}


static void APIENTRY
GsSetConstantBuffers11_1(D3D10DDI_HDEVICE hDevice, UINT StartBuffer, UINT NumBuffers,
                         const D3D10DDI_HRESOURCE *phBuffers, const UINT *pFirstConstant,
                         const UINT *pNumConstants)
{
   SetConstantBuffers11_1(MESA_SHADER_GEOMETRY, hDevice, StartBuffer, NumBuffers, phBuffers,
                          pFirstConstant, pNumConstants);
}


static void APIENTRY
PsSetConstantBuffers11_1(D3D10DDI_HDEVICE hDevice, UINT StartBuffer, UINT NumBuffers,
                         const D3D10DDI_HRESOURCE *phBuffers, const UINT *pFirstConstant,
                         const UINT *pNumConstants)
{
   SetConstantBuffers11_1(MESA_SHADER_FRAGMENT, hDevice, StartBuffer, NumBuffers, phBuffers,
                          pFirstConstant, pNumConstants);
}


/*
 * Set*ShaderWithIfaces: shader model 5 class linkage. Shader model 4.x
 * shaders have no interfaces, so a call without class instances is the
 * plain setter.
 */
static void APIENTRY
VsSetShaderWithIfaces11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader, UINT NumClassInstances,
                        const UINT *pPointerData, const D3D11DDIARG_POINTERDATA *pIfaces)
{
   if (NumClassInstances)
      SUNXI_UNEXPECTED();
   VsSetShader(hDevice, hShader);
}


static void APIENTRY
GsSetShaderWithIfaces11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader, UINT NumClassInstances,
                        const UINT *pPointerData, const D3D11DDIARG_POINTERDATA *pIfaces)
{
   if (NumClassInstances)
      SUNXI_UNEXPECTED();
   GsSetShader(hDevice, hShader);
}


static void APIENTRY
PsSetShaderWithIfaces11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader, UINT NumClassInstances,
                        const UINT *pPointerData, const D3D11DDIARG_POINTERDATA *pIfaces)
{
   if (NumClassInstances)
      SUNXI_UNEXPECTED();
   PsSetShader(hDevice, hShader);
}


static void APIENTRY
SetShaderWithIfacesNoStage(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader, UINT NumClassInstances,
                           const UINT *pPointerData, const D3D11DDIARG_POINTERDATA *pIfaces)
{
   if (hShader.pDrvPrivate || NumClassInstances)
      SUNXI_UNEXPECTED();
}


/* No debug binaries (D3D11_OPTIONS.AssignDebugBinarySupport FALSE). */
static void APIENTRY
AssignDebugBinary11_1(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader, UINT uBinarySize,
                      const VOID *pBinary)
{
}


/*
 * ----------------------------------------------------------------------
 * Unordered access views, compute, indirect draws: none at 10_x.
 * ----------------------------------------------------------------------
 */

static SIZE_T APIENTRY
CalcPrivateUnorderedAccessViewSize11(D3D10DDI_HDEVICE hDevice,
                                     const D3D11DDIARG_CREATEUNORDEREDACCESSVIEW *pCreateUAV)
{
   return sizeof(void *);
}


static void APIENTRY
CreateUnorderedAccessView11(D3D10DDI_HDEVICE hDevice,
                            const D3D11DDIARG_CREATEUNORDEREDACCESSVIEW *pCreateUAV,
                            D3D11DDI_HUNORDEREDACCESSVIEW hUAV, D3D11DDI_HRTUNORDEREDACCESSVIEW hRTUAV)
{
   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateUnorderedAccessView refused at feature level 10_x\n",
                      GetCurrentProcessId());
   if (hUAV.pDrvPrivate)
      memset(hUAV.pDrvPrivate, 0, sizeof(void *));
   SetError(hDevice, E_INVALIDARG);
}


static void APIENTRY
DestroyUnorderedAccessView11(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV)
{
}


static void APIENTRY
ClearUnorderedAccessViewUint11(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                               const UINT Values[4])
{
   SUNXI_UNEXPECTED();
}


static void APIENTRY
ClearUnorderedAccessViewFloat11(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                                const FLOAT Values[4])
{
   SUNXI_UNEXPECTED();
}


static void APIENTRY
CsSetUnorderedAccessViews11(D3D10DDI_HDEVICE hDevice, UINT StartSlot, UINT NumViews,
                            const D3D11DDI_HUNORDEREDACCESSVIEW *phUAVs, const UINT *pInitialCounts)
{
   if (SunxiAnyHandle((const void *const *)phUAVs, NumViews))
      SUNXI_UNEXPECTED();
}


static void APIENTRY
Dispatch11(D3D10DDI_HDEVICE hDevice, UINT X, UINT Y, UINT Z)
{
   SUNXI_UNEXPECTED();
}


static void APIENTRY
DispatchIndirect11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hBuffer, UINT Offset)
{
   SUNXI_UNEXPECTED();
}


static void APIENTRY
DrawInstancedIndirect11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hBuffer, UINT Offset)
{
   SUNXI_UNEXPECTED();
}


static void APIENTRY
DrawIndexedInstancedIndirect11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hBuffer, UINT Offset)
{
   SUNXI_UNEXPECTED();
}


static void APIENTRY
CopyStructureCount11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDstBuffer, UINT DstOffset,
                     D3D11DDI_HUNORDEREDACCESSVIEW hSrcView)
{
   SUNXI_UNEXPECTED();
}


/*
 * ----------------------------------------------------------------------
 * The tables.
 * ----------------------------------------------------------------------
 */

/*
 * D3D11DDI_DEVICEFUNCS (D3D11_0_DDI_INTERFACE_VERSION). The four Recycle*
 * entries exist from D3D11_0 DDI build 2 on (d3d10umddi.h): not written for
 * a runtime of an older build.
 */
static void
FillD3D11_0DeviceFuncs(D3D11DDI_DEVICEFUNCS *p, bool build2)
{
   memset(p, 0, build2 ? sizeof *p : offsetof(D3D11DDI_DEVICEFUNCS, pfnRecycleCommandList));

   p->pfnDefaultConstantBufferUpdateSubresourceUP = ResourceUpdateSubResourceUP;
   p->pfnVsSetConstantBuffers = VsSetConstantBuffers;
   p->pfnPsSetShaderResources = PsSetShaderResources;
   p->pfnPsSetShader = PsSetShader;
   p->pfnPsSetSamplers = PsSetSamplers;
   p->pfnVsSetShader = VsSetShader;
   p->pfnDrawIndexed = DrawIndexed;
   p->pfnDraw = Draw;
   p->pfnDynamicIABufferMapNoOverwrite = ResourceMap;
   p->pfnDynamicIABufferUnmap = ResourceUnmap;
   p->pfnDynamicConstantBufferMapDiscard = ResourceMap;
   p->pfnDynamicIABufferMapDiscard = ResourceMap;
   p->pfnDynamicConstantBufferUnmap = ResourceUnmap;
   p->pfnPsSetConstantBuffers = PsSetConstantBuffers;
   p->pfnIaSetInputLayout = IaSetInputLayout;
   p->pfnIaSetVertexBuffers = IaSetVertexBuffers;
   p->pfnIaSetIndexBuffer = IaSetIndexBuffer;

   p->pfnDrawIndexedInstanced = DrawIndexedInstanced;
   p->pfnDrawInstanced = DrawInstanced;
   p->pfnDynamicResourceMapDiscard = ResourceMap;
   p->pfnDynamicResourceUnmap = ResourceUnmap;
   p->pfnGsSetConstantBuffers = GsSetConstantBuffers;
   p->pfnGsSetShader = GsSetShader;
   p->pfnIaSetTopology = IaSetTopology;
   p->pfnStagingResourceMap = ResourceMap;
   p->pfnStagingResourceUnmap = ResourceUnmap;
   p->pfnVsSetShaderResources = VsSetShaderResources;
   p->pfnVsSetSamplers = VsSetSamplers;
   p->pfnGsSetShaderResources = GsSetShaderResources;
   p->pfnGsSetSamplers = GsSetSamplers;
   p->pfnSetRenderTargets = SetRenderTargets11;
   p->pfnShaderResourceViewReadAfterWriteHazard = ShaderResourceViewReadAfterWriteHazard;
   p->pfnResourceReadAfterWriteHazard = ResourceReadAfterWriteHazard;
   p->pfnSetBlendState = SetBlendState;
   p->pfnSetDepthStencilState = SetDepthStencilState;
   p->pfnSetRasterizerState = SetRasterizerState;
   p->pfnQueryEnd = QueryEnd;
   p->pfnQueryBegin = QueryBegin;
   p->pfnResourceCopyRegion = ResourceCopyRegion;
   p->pfnResourceUpdateSubresourceUP = ResourceUpdateSubResourceUP;
   p->pfnSoSetTargets = SoSetTargets;
   p->pfnDrawAuto = DrawAuto;
   p->pfnSetViewports = SetViewports;
   p->pfnSetScissorRects = SetScissorRects;
   p->pfnClearRenderTargetView = ClearRenderTargetView;
   p->pfnClearDepthStencilView = ClearDepthStencilView;
   p->pfnSetPredication = SetPredication;
   p->pfnQueryGetData = QueryGetData;
   p->pfnFlush = Flush;
   p->pfnGenMips = GenMips;
   p->pfnResourceCopy = ResourceCopy;
   p->pfnResourceResolveSubresource = ResourceResolveSubResource;

   p->pfnResourceMap = ResourceMap;
   p->pfnResourceUnmap = ResourceUnmap;
   p->pfnResourceIsStagingBusy = ResourceIsStagingBusy;
   p->pfnRelocateDeviceFuncs = RelocateDeviceFuncs11;
   p->pfnCalcPrivateResourceSize = CalcPrivateResourceSize11;
   p->pfnCalcPrivateOpenedResourceSize = CalcPrivateOpenedResourceSize;
   p->pfnCreateResource = CreateResource11;
   p->pfnOpenResource = OpenResource;
   p->pfnDestroyResource = DestroyResource;
   p->pfnCalcPrivateShaderResourceViewSize = CalcPrivateShaderResourceViewSize11;
   p->pfnCreateShaderResourceView = CreateShaderResourceView11;
   p->pfnDestroyShaderResourceView = DestroyShaderResourceView;
   p->pfnCalcPrivateRenderTargetViewSize = CalcPrivateRenderTargetViewSize;
   p->pfnCreateRenderTargetView = CreateRenderTargetView;
   p->pfnDestroyRenderTargetView = DestroyRenderTargetView;
   p->pfnCalcPrivateDepthStencilViewSize = CalcPrivateDepthStencilViewSize11;
   p->pfnCreateDepthStencilView = CreateDepthStencilView11;
   p->pfnDestroyDepthStencilView = DestroyDepthStencilView;
   p->pfnCalcPrivateElementLayoutSize = CalcPrivateElementLayoutSize;
   p->pfnCreateElementLayout = CreateElementLayout;
   p->pfnDestroyElementLayout = DestroyElementLayout;
   p->pfnCalcPrivateBlendStateSize = CalcPrivateBlendStateSize1;
   p->pfnCreateBlendState = CreateBlendState1;
   p->pfnDestroyBlendState = DestroyBlendState;
   p->pfnCalcPrivateDepthStencilStateSize = CalcPrivateDepthStencilStateSize;
   p->pfnCreateDepthStencilState = CreateDepthStencilState;
   p->pfnDestroyDepthStencilState = DestroyDepthStencilState;
   p->pfnCalcPrivateRasterizerStateSize = CalcPrivateRasterizerStateSize;
   p->pfnCreateRasterizerState = CreateRasterizerState;
   p->pfnDestroyRasterizerState = DestroyRasterizerState;
   p->pfnCalcPrivateShaderSize = CalcPrivateShaderSize;
   p->pfnCreateVertexShader = CreateVertexShader;
   p->pfnCreateGeometryShader = CreateGeometryShader;
   p->pfnCreatePixelShader = CreatePixelShader;
   p->pfnCalcPrivateGeometryShaderWithStreamOutput = CalcPrivateGeometryShaderWithStreamOutput11;
   p->pfnCreateGeometryShaderWithStreamOutput = CreateGeometryShaderWithStreamOutput11_0;
   p->pfnDestroyShader = DestroyShader;
   p->pfnCalcPrivateSamplerSize = CalcPrivateSamplerSize;
   p->pfnCreateSampler = CreateSampler;
   p->pfnDestroySampler = DestroySampler;
   p->pfnCalcPrivateQuerySize = CalcPrivateQuerySize;
   p->pfnCreateQuery = CreateQuery;
   p->pfnDestroyQuery = DestroyQuery;

   p->pfnCheckFormatSupport = CheckFormatSupport11;
   p->pfnCheckMultisampleQualityLevels = CheckMultisampleQualityLevels;
   p->pfnCheckCounterInfo = CheckCounterInfo;
   p->pfnCheckCounter = CheckCounter;

   p->pfnDestroyDevice = DestroyDevice;
   p->pfnSetTextFilterSize = SetTextFilterSize;

   p->pfnResourceConvert = ResourceCopy;
   p->pfnResourceConvertRegion = ResourceCopyRegion;

   p->pfnDrawIndexedInstancedIndirect = DrawIndexedInstancedIndirect11;
   p->pfnDrawInstancedIndirect = DrawInstancedIndirect11;
   p->pfnCommandListExecute = NULL;                     /* D3D11DDICAPS_COMMANDLISTS only */
   p->pfnHsSetShaderResources = SetShaderResourcesNoStage;
   p->pfnHsSetShader = SetShaderNoStage;
   p->pfnHsSetSamplers = SetSamplersNoStage;
   p->pfnHsSetConstantBuffers = SetConstantBuffersNoStage;
   p->pfnDsSetShaderResources = SetShaderResourcesNoStage;
   p->pfnDsSetShader = SetShaderNoStage;
   p->pfnDsSetSamplers = SetSamplersNoStage;
   p->pfnDsSetConstantBuffers = SetConstantBuffersNoStage;
   p->pfnCreateHullShader = CreateHullShader11;
   p->pfnCreateDomainShader = CreateDomainShader11;
   p->pfnCheckDeferredContextHandleSizes = NULL;        /* D3D11DDICAPS_COMMANDLISTS* only */
   p->pfnCalcDeferredContextHandleSize = NULL;          /* idem */
   p->pfnCalcPrivateDeferredContextSize = NULL;         /* idem */
   p->pfnCreateDeferredContext = NULL;                  /* idem */
   p->pfnAbandonCommandList = NULL;                     /* idem */
   p->pfnCalcPrivateCommandListSize = NULL;             /* idem */
   p->pfnCreateCommandList = NULL;                      /* idem */
   p->pfnDestroyCommandList = NULL;                     /* idem */
   p->pfnCalcPrivateTessellationShaderSize = CalcPrivateTessellationShaderSize11;
   p->pfnPsSetShaderWithIfaces = PsSetShaderWithIfaces11;
   p->pfnVsSetShaderWithIfaces = VsSetShaderWithIfaces11;
   p->pfnGsSetShaderWithIfaces = GsSetShaderWithIfaces11;
   p->pfnHsSetShaderWithIfaces = SetShaderWithIfacesNoStage;
   p->pfnDsSetShaderWithIfaces = SetShaderWithIfacesNoStage;
   p->pfnCsSetShaderWithIfaces = SetShaderWithIfacesNoStage;
   p->pfnCreateComputeShader = CreateComputeShader11;
   p->pfnCsSetShader = SetShaderNoStage;
   p->pfnCsSetShaderResources = SetShaderResourcesNoStage;
   p->pfnCsSetSamplers = SetSamplersNoStage;
   p->pfnCsSetConstantBuffers = SetConstantBuffersNoStage;
   p->pfnCalcPrivateUnorderedAccessViewSize = CalcPrivateUnorderedAccessViewSize11;
   p->pfnCreateUnorderedAccessView = CreateUnorderedAccessView11;
   p->pfnDestroyUnorderedAccessView = DestroyUnorderedAccessView11;
   p->pfnClearUnorderedAccessViewUint = ClearUnorderedAccessViewUint11;
   p->pfnClearUnorderedAccessViewFloat = ClearUnorderedAccessViewFloat11;
   p->pfnCsSetUnorderedAccessViews = CsSetUnorderedAccessViews11;
   p->pfnDispatch = Dispatch11;
   p->pfnDispatchIndirect = DispatchIndirect11;
   p->pfnSetResourceMinLOD = SetResourceMinLOD11;
   p->pfnCopyStructureCount = CopyStructureCount11;
   if (build2) {
      p->pfnRecycleCommandList = NULL;                  /* D3D11DDICAPS_COMMANDLISTS_BUILD_2 only */
      p->pfnRecycleCreateCommandList = NULL;            /* idem */
      p->pfnRecycleCreateDeferredContext = NULL;        /* idem */
      p->pfnRecycleDestroyCommandList = NULL;           /* idem */
   }
}


/* D3D11_1DDI_DEVICEFUNCS (D3D11_1_DDI_INTERFACE_VERSION). */
static void
FillD3D11_1DeviceFuncs(D3D11_1DDI_DEVICEFUNCS *p)
{
   memset(p, 0, sizeof *p);

   p->pfnDefaultConstantBufferUpdateSubresourceUP = ResourceUpdateSubResourceUP11_1;
   p->pfnVsSetConstantBuffers = VsSetConstantBuffers11_1;
   p->pfnPsSetShaderResources = PsSetShaderResources;
   p->pfnPsSetShader = PsSetShader;
   p->pfnPsSetSamplers = PsSetSamplers;
   p->pfnVsSetShader = VsSetShader;
   p->pfnDrawIndexed = DrawIndexed;
   p->pfnDraw = Draw;
   p->pfnDynamicIABufferMapNoOverwrite = ResourceMap;
   p->pfnDynamicIABufferUnmap = ResourceUnmap;
   p->pfnDynamicConstantBufferMapDiscard = ResourceMap;
   p->pfnDynamicIABufferMapDiscard = ResourceMap;
   p->pfnDynamicConstantBufferUnmap = ResourceUnmap;
   p->pfnPsSetConstantBuffers = PsSetConstantBuffers11_1;
   p->pfnIaSetInputLayout = IaSetInputLayout;
   p->pfnIaSetVertexBuffers = IaSetVertexBuffers;
   p->pfnIaSetIndexBuffer = IaSetIndexBuffer;

   p->pfnDrawIndexedInstanced = DrawIndexedInstanced;
   p->pfnDrawInstanced = DrawInstanced;
   p->pfnDynamicResourceMapDiscard = ResourceMap;
   p->pfnDynamicResourceUnmap = ResourceUnmap;
   p->pfnGsSetConstantBuffers = GsSetConstantBuffers11_1;
   p->pfnGsSetShader = GsSetShader;
   p->pfnIaSetTopology = IaSetTopology;
   p->pfnStagingResourceMap = ResourceMap;
   p->pfnStagingResourceUnmap = ResourceUnmap;
   p->pfnVsSetShaderResources = VsSetShaderResources;
   p->pfnVsSetSamplers = VsSetSamplers;
   p->pfnGsSetShaderResources = GsSetShaderResources;
   p->pfnGsSetSamplers = GsSetSamplers;
   p->pfnSetRenderTargets = SetRenderTargets11;
   p->pfnShaderResourceViewReadAfterWriteHazard = ShaderResourceViewReadAfterWriteHazard;
   p->pfnResourceReadAfterWriteHazard = ResourceReadAfterWriteHazard;
   p->pfnSetBlendState = SetBlendState;
   p->pfnSetDepthStencilState = SetDepthStencilState;
   p->pfnSetRasterizerState = SetRasterizerState;
   p->pfnQueryEnd = QueryEnd;
   p->pfnQueryBegin = QueryBegin;
   p->pfnResourceCopyRegion = ResourceCopyRegion11_1;
   p->pfnResourceUpdateSubresourceUP = ResourceUpdateSubResourceUP11_1;
   p->pfnSoSetTargets = SoSetTargets;
   p->pfnDrawAuto = DrawAuto;
   p->pfnSetViewports = SetViewports;
   p->pfnSetScissorRects = SetScissorRects;
   p->pfnClearRenderTargetView = ClearRenderTargetView;
   p->pfnClearDepthStencilView = ClearDepthStencilView;
   p->pfnSetPredication = SetPredication;
   p->pfnQueryGetData = QueryGetData;
   p->pfnFlush = Flush11_1;
   p->pfnGenMips = GenMips;
   p->pfnResourceCopy = ResourceCopy;
   p->pfnResourceResolveSubresource = ResourceResolveSubResource;

   p->pfnResourceMap = ResourceMap;
   p->pfnResourceUnmap = ResourceUnmap;
   p->pfnResourceIsStagingBusy = ResourceIsStagingBusy;
   p->pfnRelocateDeviceFuncs = RelocateDeviceFuncs11_1;
   p->pfnCalcPrivateResourceSize = CalcPrivateResourceSize11;
   p->pfnCalcPrivateOpenedResourceSize = CalcPrivateOpenedResourceSize;
   p->pfnCreateResource = CreateResource11;
   p->pfnOpenResource = OpenResource;
   p->pfnDestroyResource = DestroyResource;
   p->pfnCalcPrivateShaderResourceViewSize = CalcPrivateShaderResourceViewSize11;
   p->pfnCreateShaderResourceView = CreateShaderResourceView11;
   p->pfnDestroyShaderResourceView = DestroyShaderResourceView;
   p->pfnCalcPrivateRenderTargetViewSize = CalcPrivateRenderTargetViewSize;
   p->pfnCreateRenderTargetView = CreateRenderTargetView;
   p->pfnDestroyRenderTargetView = DestroyRenderTargetView;
   p->pfnCalcPrivateDepthStencilViewSize = CalcPrivateDepthStencilViewSize11;
   p->pfnCreateDepthStencilView = CreateDepthStencilView11;
   p->pfnDestroyDepthStencilView = DestroyDepthStencilView;
   p->pfnCalcPrivateElementLayoutSize = CalcPrivateElementLayoutSize;
   p->pfnCreateElementLayout = CreateElementLayout;
   p->pfnDestroyElementLayout = DestroyElementLayout;
   p->pfnCalcPrivateBlendStateSize = CalcPrivateBlendStateSize11_1;
   p->pfnCreateBlendState = CreateBlendState11_1;
   p->pfnDestroyBlendState = DestroyBlendState;
   p->pfnCalcPrivateDepthStencilStateSize = CalcPrivateDepthStencilStateSize;
   p->pfnCreateDepthStencilState = CreateDepthStencilState;
   p->pfnDestroyDepthStencilState = DestroyDepthStencilState;
   p->pfnCalcPrivateRasterizerStateSize = CalcPrivateRasterizerStateSize11_1;
   p->pfnCreateRasterizerState = CreateRasterizerState11_1;
   p->pfnDestroyRasterizerState = DestroyRasterizerState;
   p->pfnCalcPrivateShaderSize = CalcPrivateShaderSize11_1;
   p->pfnCreateVertexShader = CreateVertexShader11_1;
   p->pfnCreateGeometryShader = CreateGeometryShader11_1;
   p->pfnCreatePixelShader = CreatePixelShader11_1;
   p->pfnCalcPrivateGeometryShaderWithStreamOutput = CalcPrivateGeometryShaderWithStreamOutput11_1;
   p->pfnCreateGeometryShaderWithStreamOutput = CreateGeometryShaderWithStreamOutput11_1;
   p->pfnDestroyShader = DestroyShader;
   p->pfnCalcPrivateSamplerSize = CalcPrivateSamplerSize;
   p->pfnCreateSampler = CreateSampler;
   p->pfnDestroySampler = DestroySampler;
   p->pfnCalcPrivateQuerySize = CalcPrivateQuerySize;
   p->pfnCreateQuery = CreateQuery;
   p->pfnDestroyQuery = DestroyQuery;

   p->pfnCheckFormatSupport = CheckFormatSupport11_1;
   p->pfnCheckMultisampleQualityLevels = CheckMultisampleQualityLevels;
   p->pfnCheckCounterInfo = CheckCounterInfo;
   p->pfnCheckCounter = CheckCounter;

   p->pfnDestroyDevice = DestroyDevice;
   p->pfnSetTextFilterSize = SetTextFilterSize;

   p->pfnResourceConvert = ResourceCopy;
   p->pfnResourceConvertRegion = ResourceCopyRegion11_1;

   p->pfnDrawIndexedInstancedIndirect = DrawIndexedInstancedIndirect11;
   p->pfnDrawInstancedIndirect = DrawInstancedIndirect11;
   p->pfnCommandListExecute = NULL;                     /* D3D11DDICAPS_COMMANDLISTS only */
   p->pfnHsSetShaderResources = SetShaderResourcesNoStage;
   p->pfnHsSetShader = SetShaderNoStage;
   p->pfnHsSetSamplers = SetSamplersNoStage;
   p->pfnHsSetConstantBuffers = SetConstantBuffersNoStage11_1;
   p->pfnDsSetShaderResources = SetShaderResourcesNoStage;
   p->pfnDsSetShader = SetShaderNoStage;
   p->pfnDsSetSamplers = SetSamplersNoStage;
   p->pfnDsSetConstantBuffers = SetConstantBuffersNoStage11_1;
   p->pfnCreateHullShader = CreateHullShader11_1;
   p->pfnCreateDomainShader = CreateDomainShader11_1;
   p->pfnCheckDeferredContextHandleSizes = NULL;        /* D3D11DDICAPS_COMMANDLISTS* only */
   p->pfnCalcDeferredContextHandleSize = NULL;          /* idem */
   p->pfnCalcPrivateDeferredContextSize = NULL;         /* idem */
   p->pfnCreateDeferredContext = NULL;                  /* idem */
   p->pfnAbandonCommandList = NULL;                     /* idem */
   p->pfnCalcPrivateCommandListSize = NULL;             /* idem */
   p->pfnCreateCommandList = NULL;                      /* idem */
   p->pfnDestroyCommandList = NULL;                     /* idem */
   p->pfnCalcPrivateTessellationShaderSize = CalcPrivateTessellationShaderSize11_1;
   p->pfnPsSetShaderWithIfaces = PsSetShaderWithIfaces11;
   p->pfnVsSetShaderWithIfaces = VsSetShaderWithIfaces11;
   p->pfnGsSetShaderWithIfaces = GsSetShaderWithIfaces11;
   p->pfnHsSetShaderWithIfaces = SetShaderWithIfacesNoStage;
   p->pfnDsSetShaderWithIfaces = SetShaderWithIfacesNoStage;
   p->pfnCsSetShaderWithIfaces = SetShaderWithIfacesNoStage;
   p->pfnCreateComputeShader = CreateComputeShader11;
   p->pfnCsSetShader = SetShaderNoStage;
   p->pfnCsSetShaderResources = SetShaderResourcesNoStage;
   p->pfnCsSetSamplers = SetSamplersNoStage;
   p->pfnCsSetConstantBuffers = SetConstantBuffersNoStage11_1;
   p->pfnCalcPrivateUnorderedAccessViewSize = CalcPrivateUnorderedAccessViewSize11;
   p->pfnCreateUnorderedAccessView = CreateUnorderedAccessView11;
   p->pfnDestroyUnorderedAccessView = DestroyUnorderedAccessView11;
   p->pfnClearUnorderedAccessViewUint = ClearUnorderedAccessViewUint11;
   p->pfnClearUnorderedAccessViewFloat = ClearUnorderedAccessViewFloat11;
   p->pfnCsSetUnorderedAccessViews = CsSetUnorderedAccessViews11;
   p->pfnDispatch = Dispatch11;
   p->pfnDispatchIndirect = DispatchIndirect11;
   p->pfnSetResourceMinLOD = SetResourceMinLOD11;
   p->pfnCopyStructureCount = CopyStructureCount11;
   p->pfnRecycleCommandList = NULL;                     /* command lists only (as in the 11.0 table) */
   p->pfnRecycleCreateCommandList = NULL;               /* idem */
   p->pfnRecycleCreateDeferredContext = NULL;           /* idem */
   p->pfnRecycleDestroyCommandList = NULL;              /* idem */

   p->pfnDiscard = Discard11_1;
   p->pfnAssignDebugBinary = AssignDebugBinary11_1;
   p->pfnDynamicConstantBufferMapNoOverwrite = ResourceMap;
   p->pfnCheckDirectFlipSupport = CheckDirectFlipSupport11_1;
   p->pfnClearView = ClearView11_1;
}


/*
 * pfnRetrieveSubObject (D3D11.1): the sub-objects of the device, of which
 * the D3D11.1 video DDI (D3D11_1DDI_VIDEO_FUNCTIONS: in D3D11_1DDI_VIDEO_INPUT,
 * out D3D11_1DDI_VIDEO_OUTPUT) is the one to come. Not installed while
 * SUNXI_D3D11_VIDEO is 0, so the runtime sees no video device.
 */
HRESULT APIENTRY
D3D11_1RetrieveSubObject(D3D10DDI_HDEVICE hDevice, UINT32 SubDeviceID, SIZE_T ParamSize,
                         void *pParams, SIZE_T OutputParamSize, void *pOutputParamsBuffer)
{
   switch (SubDeviceID) {
   case D3D11_1DDI_VIDEO_FUNCTIONS: {
      if (!pParams || ParamSize < sizeof(D3D11_1DDI_VIDEO_INPUT) ||
          OutputParamSize < sizeof(D3D11_1DDI_VIDEO_OUTPUT))
         return E_INVALIDARG;
      D3D11_1DDI_VIDEO_INPUT *pInput = static_cast<D3D11_1DDI_VIDEO_INPUT *>(pParams);
      if (pInput->Relocate)
         return S_OK;   /* no pointer to the table is kept */
#if SUNXI_D3D11_VIDEO
      /* Fill pInput->p11VideoDeviceFuncs here. */
#endif
      return E_NOTIMPL;
   }
   default:
      return E_NOTIMPL;
   }
}


void
D3D11FillDeviceFuncs(D3D10DDIARG_CREATEDEVICE *pCreateData)
{
   if (pCreateData->Interface == D3D11_1_DDI_INTERFACE_VERSION) {
      FillD3D11_1DeviceFuncs(pCreateData->p11_1DeviceFuncs);
      if (pCreateData->ppfnRetrieveSubObject)
         *pCreateData->ppfnRetrieveSubObject = SUNXI_D3D11_VIDEO ? D3D11_1RetrieveSubObject : NULL;
   } else {
      FillD3D11_0DeviceFuncs(pCreateData->p11DeviceFuncs,
                             D3DDDI_BUILD16_FROM_VERSION32(pCreateData->Version) >= 2);
   }
}


/*
 * The DXGI functions of a D3D11 device. Which table the runtime passed
 * follows from Interface and Version (d3d10umddi.h IS_DXGI*_BASE_FUNCTIONS):
 * DXGI 1.1 (pfnResolveSharedResource) on the D3D11.0 DDI from runtime
 * version DXGI_RESOLVE_SHARED_RESOURCE on, DXGI 1.2 (pfnBlt1, offer and
 * reclaim) on the D3D11.1 DDI. The multiplane overlay entries of DXGI 1.2
 * stay NULL (not implemented): the header only says when the fields exist
 * (IS_DXGI_MULTIPLANE_OVERLAY_FUNCTIONS), and overlays are a matter of a
 * kernel driver that reports overlay planes.
 */
void
D3D11FillDxgiFuncs(D3D10DDIARG_CREATEDEVICE *pCreateData)
{
   const UINT Interface = pCreateData->Interface;
   const UINT Version = pCreateData->Version;
   DXGI_DDI_BASE_FUNCTIONS *pBase = pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions;

   pBase->pfnPresent = _Present;
   pBase->pfnGetGammaCaps = _GetGammaCaps;
   pBase->pfnSetDisplayMode = _SetDisplayMode;
   pBase->pfnSetResourcePriority = _SetResourcePriority;
   pBase->pfnQueryResourceResidency = _QueryResourceResidency;
   pBase->pfnRotateResourceIdentities = _RotateResourceIdentities;
   pBase->pfnBlt = _Blt;

   if (IS_DXGI1_1_BASE_FUNCTIONS(Interface, Version) || IS_DXGI1_2_BASE_FUNCTIONS(Interface, Version)) {
      pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions2->pfnResolveSharedResource = _ResolveSharedResource;
   }

   if (IS_DXGI1_2_BASE_FUNCTIONS(Interface, Version)) {
      DXGI1_2_DDI_BASE_FUNCTIONS *p12 = pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions3;
      p12->pfnBlt1 = _Blt1;
      p12->pfnOfferResources = _OfferResources;
      p12->pfnReclaimResources = _ReclaimResources;
      if (IS_DXGI_MULTIPLANE_OVERLAY_FUNCTIONS(Interface, Version)) {
         p12->pfnGetMultiplaneOverlayCaps = NULL;
         p12->pfnGetMultiplaneOverlayFilterRange = NULL;
         p12->pfnCheckMultiplaneOverlaySupport = NULL;
         p12->pfnPresentMultiplaneOverlay = NULL;
      }
   }

   static LONG s_log = 0;
   if (InterlockedIncrement(&s_log) <= 4) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: D3D11 DDI 0x%08x version 0x%08x: DXGI %s, pipeline level %u\n",
                  GetCurrentProcessId(), Interface, Version,
                  IS_DXGI1_2_BASE_FUNCTIONS(Interface, Version) ? "1.2" :
                  IS_DXGI1_1_BASE_FUNCTIONS(Interface, Version) ? "1.1" : "1.0",
                  (unsigned)D3D11DDI_EXTRACT_3DPIPELINELEVEL_FROM_FLAGS(pCreateData->Flags));
   }
}

#endif   /* SUPPORT_D3D11 */
