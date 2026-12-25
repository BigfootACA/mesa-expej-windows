/* SPDX-License-Identifier: MIT */

/*
 * D3D11Device.cpp --
 *    The D3D11.0 and D3D11.1 user-mode device DDI (D3D11DDI_DEVICEFUNCS,
 *    D3D11_1DDI_DEVICEFUNCS) and the DXGI 1.2 functions, on top of the
 *    D3D10.x frontend.
 *
 * By default the device stays what it was: 3D pipeline levels 10_0 and
 * 10_1 only (Adapter.cpp GetCaps), so the D3D11 runtime never asks for
 * hull, domain or compute shaders, unordered access views, indirect draws
 * or dispatches. Those entries then refuse creation and ignore the (NULL)
 * bindings the runtime makes when it resets state.
 *
 * Feature level 11_0 (SunxiLevel11Supported): offered only when asked for
 * -- C:\ProgramData\sunxi\fl11 or SUNXI_FL11=1 (which brings the D3D11
 * DDI along and sends only hull, domain, compute and shader model 5 code
 * through DXBC -> SPIR-V), or both older opt-ins, the D3D11 DDI
 * (SUNXI_D3D_DDI=11 or C:\ProgramData\sunxi\d3d11ddi) and the DXBC ->
 * SPIR-V path for every shader (SUNXI_DXBC=spirv or
 * C:\ProgramData\sunxi\dxbcspirv) -- and the Gallium
 * driver has tessellation and compute stages that take NIR. A device
 * created at pipeline level 11_0 (Device::level11) then has hull, domain
 * and compute shaders (Shader.cpp CreateShaderSm5, DXBC -> SPIR-V only),
 * unordered access views in the compute and pixel stages, raw and
 * structured buffers, Dispatch / DispatchIndirect and the indirect draws.
 * What the driver cannot do is still refused at creation: UAV counters
 * (append / consume buffers), thread groups larger than the driver runs
 * (compute_caps.max_threads_per_block), UAVs in other stages.
 *
 * Deferred contexts and command lists are emulated by the runtime (no
 * D3D11DDICAPS_COMMANDLISTS), so their entries are NULL.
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
 * The video DDI (D3D11_1DDI_VIDEODEVICEFUNCS through pfnRetrieveSubObject,
 * D3D11.1 DDI only) is in D3D11Video.cpp: see D3D11_1RetrieveSubObject.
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

#include "DxbcNir.h"

#include "compiler/nir/nir.h"
#include "util/box.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_surface.h"

#include <stddef.h>


#if SUPPORT_D3D11

/* The video DDI (D3D11Video.cpp): 1 installs pfnRetrieveSubObject and
 * reports the video format bits. */
#define SUNXI_D3D11_VIDEO 1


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
          Interface == D3D11_1_DDI_INTERFACE_VERSION ||
          Interface == D3DWDDM1_3_DDI_INTERFACE_VERSION;
}


/*
 * Whether feature level 11_0 is offered: the D3D11 DDI, and the fl11
 * switch (SunxiFl11Wanted: the DXBC -> SPIR-V path for the code only it
 * takes) or the whole DXBC -> SPIR-V path (dxbcspirv); and the screen has
 * hull / domain / compute stages that take NIR, compute, shader images and
 * buffers in the compute stage and indirect draws. What 11_0 asks for and
 * the GPU cannot do is listed in docs/d3d11-fl11.md.
 */
bool
SunxiLevel11Supported(struct pipe_screen *screen)
{
   if (!screen || SunxiD3D10DdiOnly() || !(dxbc_nir_enabled() || SunxiFl11Wanted()))
      return false;
   static const mesa_shader_stage stages[] = {
      MESA_SHADER_TESS_CTRL, MESA_SHADER_TESS_EVAL, MESA_SHADER_COMPUTE,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++) {
      if (!(screen->shader_caps[stages[i]].supported_irs & (1 << PIPE_SHADER_IR_NIR)) ||
          !screen->nir_options[stages[i]])
         return false;
   }
   return screen->caps.compute && screen->caps.draw_indirect &&
          screen->shader_caps[MESA_SHADER_COMPUTE].max_shader_images > 0 &&
          screen->shader_caps[MESA_SHADER_COMPUTE].max_shader_buffers > 0 &&
          screen->compute_caps.max_threads_per_block > 0;
}


/*
 * A device at pipeline level 11_0: the samplers and views of the hull,
 * domain and compute stages, which the 10_x device leaves alone.
 */
static void
SunxiInitLevel11(Device *pDevice, const D3D10DDIARG_CREATEDEVICE *pCreateData)
{
   struct pipe_screen *screen = pDevice->pipe->screen;
   pDevice->level11 =
      D3D11DDI_EXTRACT_3DPIPELINELEVEL_FROM_FLAGS(pCreateData->Flags) >= D3D11DDI_3DPIPELINELEVEL_11_0 &&
      SunxiLevel11Supported(screen);
   if (!pDevice->level11)
      return;
   static const mesa_shader_stage stages[] = {
      MESA_SHADER_TESS_CTRL, MESA_SHADER_TESS_EVAL, MESA_SHADER_COMPUTE,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++) {
      const struct pipe_shader_caps *caps = &screen->shader_caps[stages[i]];
      pDevice->max_samplers[stages[i]] = MIN2(caps->max_texture_samplers, PIPE_MAX_SAMPLERS);
      pDevice->max_sampler_views[stages[i]] = MIN2(caps->max_sampler_views, PIPE_MAX_SHADER_SAMPLER_VIEWS);
      BindSamplers(pDevice, stages[i]);
   }
   DebugPrintf("SUNXI_UMD[pid=%lu]: D3D11 device at feature level 11_0 (DXBC via SPIR-V)\n",
               GetCurrentProcessId());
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
   if (Format == DXGI_FORMAT_NV12) {
      /* One linear R8 texture with plane views (Resource.cpp CreateResource,
       * SunxiNv12Plane): sampled through R8 / R8G8 views; the decoder writes
       * it and the video processor reads it once the video DDI is in. */
      *pFormatCaps = D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE;
#if SUNXI_D3D11_VIDEO
      *pFormatCaps |= D3D11_1DDI_FORMAT_SUPPORT_DECODER_OUTPUT |
                      D3D11_1DDI_FORMAT_SUPPORT_VIDEO_PROCESSOR_INPUT |
                      D3D11_1DDI_FORMAT_SUPPORT_VIDEO_ENCODER;
#endif
      if (pvr_native_os_mpo_supported())
         *pFormatCaps |= D3D11_1DDI_FORMAT_SUPPORT_MULTIPLANE_OVERLAY;
      return;
   }
   if (Format == DXGI_FORMAT_P010) {
      /* The NV12 layout with 16-bit samples (R16 texture, R16 / R16G16
       * plane views): HEVC Main 10's output, written by the video engine's
       * secondary output (docs/dxva-d3d12-plan.md §22). */
      *pFormatCaps = D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE;
#if SUNXI_D3D11_VIDEO
      *pFormatCaps |= D3D11_1DDI_FORMAT_SUPPORT_DECODER_OUTPUT |
                      D3D11_1DDI_FORMAT_SUPPORT_VIDEO_PROCESSOR_INPUT;
#endif
      return;
   }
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
   if (*pFormatCaps & D3D10_DDI_FORMAT_SUPPORT_NOT_SUPPORTED)
      return;
#if SUNXI_D3D11_VIDEO
   /* The RGB formats of the video processor (D3D11Video.cpp
    * CheckVideoProcessorFormat): drawn into as render targets, read as
    * textures. */
   switch (Format) {
   case DXGI_FORMAT_B8G8R8A8_UNORM:
   case DXGI_FORMAT_R8G8B8A8_UNORM:
      if (*pFormatCaps & D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE)
         *pFormatCaps |= D3D11_1DDI_FORMAT_SUPPORT_VIDEO_PROCESSOR_INPUT;
      FALLTHROUGH;
   case DXGI_FORMAT_B8G8R8X8_UNORM:
      if (*pFormatCaps & D3D10_DDI_FORMAT_SUPPORT_RENDERTARGET)
         *pFormatCaps |= D3D11_1DDI_FORMAT_SUPPORT_VIDEO_PROCESSOR_OUTPUT;
      break;
   default:
      break;
   }
#endif

   Device *pDevice = CastDevice(hDevice);
   struct pipe_screen *screen = pDevice->pipe->screen;
   /* Feature level 11_0: typed UAV writes where the driver has the format
    * as a shader image (of a 2D texture or of a buffer). */
   if (pDevice->level11 && Format != DXGI_FORMAT_UNKNOWN) {
      const enum pipe_format image = FormatTranslate(Format, false);
      if (image != PIPE_FORMAT_NONE &&
          (screen->is_format_supported(screen, image, PIPE_TEXTURE_2D, 0, 0, PIPE_BIND_SHADER_IMAGE) ||
           screen->is_format_supported(screen, image, PIPE_BUFFER, 0, 0, PIPE_BIND_SHADER_IMAGE)))
         *pFormatCaps |= D3D11_1DDI_FORMAT_SUPPORT_UAV_WRITES;
   }
   if (!SunxiDxgiBufferFormat(Format))
      return;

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


/* Feature level 11_0: the Gallium bind flags of unordered access, raw and
 * structured buffers and indirect arguments. */
static unsigned
SunxiResource11Bind(const D3D11DDIARG_CREATERESOURCE *pCreateResource)
{
   const bool buffer = pCreateResource->ResourceDimension == D3D10DDIRESOURCE_BUFFER;
   unsigned bind = 0;
   if (pCreateResource->BindFlags & D3D11_DDI_BIND_UNORDERED_ACCESS)
      bind |= buffer ? PIPE_BIND_SHADER_BUFFER | PIPE_BIND_SHADER_IMAGE : PIPE_BIND_SHADER_IMAGE;
   if (pCreateResource->MiscFlags & (D3D11_DDI_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS |
                                     D3D11_DDI_RESOURCE_MISC_BUFFER_STRUCTURED))
      bind |= PIPE_BIND_SHADER_BUFFER;
   if (pCreateResource->MiscFlags & D3D11_DDI_RESOURCE_MISC_DRAWINDIRECT_ARGS)
      bind |= PIPE_BIND_COMMAND_ARGS_BUFFER;
   return bind;
}


static void APIENTRY
CreateResource11(D3D10DDI_HDEVICE hDevice, const D3D11DDIARG_CREATERESOURCE *pCreateResource,
                 D3D10DDI_HRESOURCE hResource, D3D10DDI_HRTRESOURCE hRTResource)
{
   if (CastDevice(hDevice)->level11) {
      CreateResourceBind(hDevice, reinterpret_cast<const D3D10DDIARG_CREATERESOURCE *>(pCreateResource),
                         hResource, hRTResource, SunxiResource11Bind(pCreateResource));
      CastResource(hResource)->byte_stride =
         (pCreateResource->MiscFlags & D3D11_DDI_RESOURCE_MISC_BUFFER_STRUCTURED) ? pCreateResource->ByteStride : 0;
      return;
   }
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


/*
 * Feature level 11_0: a raw (BufferEx RAW) or structured (format UNKNOWN)
 * buffer view is a shader buffer, the range of the buffer it shows (see
 * BindStorage); it has no sampler view. False: not such a view.
 */
static bool
SunxiSrvShaderBuffer(Device *pDevice, const D3D11DDIARG_CREATESHADERRESOURCEVIEW *p,
                     ShaderResourceView *v)
{
   unsigned first, count, stride;
   Resource *res = CastResource(p->hDrvResource);
   if (p->ResourceDimension == D3D11DDIRESOURCE_BUFFEREX && (p->BufferEx.Flags & D3D11_DDI_BUFFEREX_SRV_FLAG_RAW)) {
      first = p->BufferEx.FirstElement;
      count = p->BufferEx.NumElements;
      stride = 4;
   } else if ((p->ResourceDimension == D3D11DDIRESOURCE_BUFFEREX ||
               p->ResourceDimension == D3D10DDIRESOURCE_BUFFER) && p->Format == DXGI_FORMAT_UNKNOWN) {
      first = p->ResourceDimension == D3D10DDIRESOURCE_BUFFER ? p->Buffer.FirstElement : p->BufferEx.FirstElement;
      count = p->ResourceDimension == D3D10DDIRESOURCE_BUFFER ? p->Buffer.NumElements : p->BufferEx.NumElements;
      stride = res ? res->byte_stride : 0;
   } else {
      return false;
   }
   memset(v, 0, sizeof *v);
   v->owner_resource = res;
   v->shader_buffer = true;
   const uint64_t offset = (uint64_t)first * stride, size = (uint64_t)count * stride;
   if (res && res->resource && stride && offset < res->resource->width0) {
      v->buffer_offset = (unsigned)offset;
      v->buffer_size = (unsigned)MIN2(size, (uint64_t)res->resource->width0 - offset);
   }
   return true;
}


static void APIENTRY
CreateShaderResourceView11(D3D10DDI_HDEVICE hDevice,
                           const D3D11DDIARG_CREATESHADERRESOURCEVIEW *pCreateSRView,
                           D3D10DDI_HSHADERRESOURCEVIEW hShaderResourceView,
                           D3D10DDI_HRTSHADERRESOURCEVIEW hRTShaderResourceView)
{
   if (CastDevice(hDevice)->level11) {
      ShaderResourceView *v = CastShaderResourceView(hShaderResourceView);
      if (SunxiSrvShaderBuffer(CastDevice(hDevice), pCreateSRView, v)) {
         if (!v->buffer_size) {
            sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateShaderResourceView11 refused: empty raw / structured view\n",
                               GetCurrentProcessId());
            SetError(hDevice, E_INVALIDARG);
         }
         return;
      }
      v->shader_buffer = false;
      v->buffer_offset = 0;
      v->buffer_size = 0;
   }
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
   D3D10DDIARG_CREATEDEPTHSTENCILVIEW desc;
   SunxiDsv11To10(pCreateDepthStencilView, &desc);
   CreateDepthStencilView(hDevice, &desc, hDepthStencilView, hRTDepthStencilView);
   /* 1: depth, 2: stencil; see BindDepthStencilState. */
   CastDepthStencilView(hDepthStencilView)->read_only =
      pCreateDepthStencilView->Flags & D3D11_DDI_CREATE_DSV_FLAG_MASK;
}


/*
 * SetRenderTargets of the D3D11 DDIs: the D3D10 one plus unordered access
 * views for pixel shaders, which feature levels 10_x do not have (the
 * runtime only ever unbinds them). At 11_0: the UAV slots
 * [UAVRangeStart, UAVRangeStart + UAVRangeSize) are unbound, then
 * [UAVStartSlot, UAVStartSlot + NumUAVs) set; no counters.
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
   Device *pDevice = CastDevice(hDevice);
   if (pDevice->level11) {
      for (UINT i = 0; i < UAVRangeSize && UAVRangeStart + i < SUNXI_MAX_UAVS; i++)
         pDevice->ps_uavs[UAVRangeStart + i] = NULL;
      for (UINT i = 0; i < NumUAVs; i++) {
         UnorderedAccessView *v = phUnorderedAccessView ? CastUnorderedAccessView(phUnorderedAccessView[i]) : NULL;
         if (UAVStartSlot + i < SUNXI_MAX_UAVS) {
            pDevice->ps_uavs[UAVStartSlot + i] = v;
            if (v && v->counter && pUAVInitialCounts && pUAVInitialCounts[i] != (UINT)-1) {
               uint32_t init = pUAVInitialCounts[i];
               pDevice->pipe->buffer_subdata(pDevice->pipe, v->counter, PIPE_MAP_WRITE, 0, sizeof(init), &init);
            }
         } else if (v)
            SUNXI_UNEXPECTED();
      }
      if (NumUAVs || UAVRangeSize)
         BindStorage(pDevice, MESA_SHADER_FRAGMENT);
   } else if (NumUAVs && SunxiAnyHandle((const void *const *)phUnorderedAccessView, NumUAVs)) {
      SUNXI_UNEXPECTED();
   }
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
 * Discard (D3D11.1 DiscardResource / DiscardView): tell the PowerVR TBDR
 * driver to drop pending depth/stencil writeback to DRAM (native_invalidate_resource)
 * on whole-resource / whole-view discards.
 */
static void APIENTRY
Discard11_1(D3D10DDI_HDEVICE hDevice, D3D11DDI_HANDLETYPE HandleType, VOID *hResourceOrView,
            const D3D10_DDI_RECT *pRects, UINT NumRects)
{
   (void)pRects;
   if (!hResourceOrView || NumRects != 0u)
      return;
   Device *pDevice = CastDevice(hDevice);
   if (!pDevice || !pDevice->pipe || !pDevice->pipe->invalidate_resource)
      return;
   struct pipe_resource *res = NULL;
   switch (HandleType) {
   case D3D10DDI_HT_DEPTHSTENCILVIEW: {
      auto *dsv = static_cast<DepthStencilView *>(hResourceOrView);
      res = dsv->surface.texture;
      break;
   }
   case D3D10DDI_HT_RESOURCE: {
      auto *r = static_cast<Resource *>(hResourceOrView);
      res = r->resource;
      break;
   }
   case D3D10DDI_HT_RENDERTARGETVIEW: {
      auto *rtv = static_cast<RenderTargetView *>(hResourceOrView);
      res = rtv->surface.texture;
      break;
   }
   default:
      break;
   }
   if (res)
      pDevice->pipe->invalidate_resource(pDevice->pipe, res);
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
   ResourceUpdateSubResourceUPWithFlags(hDevice, hDstResource, DstSubResource, pDstBox,
                                        pSysMemUP, RowPitch, DepthPitch, CopyFlags);
}


/*
 * SetResourceMinLOD (D3D11_RESOURCE_MISC_RESOURCE_CLAMP): the driver keeps the
 * limit with the resource, for every view of it. Load, which names a level,
 * is not limited.
 */
extern "C" void pvr_native_set_min_lod(struct pipe_context *ctx, struct pipe_resource *resource, float lod);

static void APIENTRY
SetResourceMinLOD11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource, FLOAT MinLOD)
{
   struct pipe_resource *resource = CastPipeResource(hResource);
   if (resource)
      pvr_native_set_min_lod(CastPipeContext(hDevice), resource, MinLOD);
}


/*
 * ----------------------------------------------------------------------
 * State objects.
 * ----------------------------------------------------------------------
 */

/* The D3D11.1 blend description is the D3D10.1 one plus a logic op per
 * target. PowerVR Gallium lowers pipe_blend_state.logicop_enable/logicop_func
 * in hardware via nir_lower_blend (D3D11.1 guarantees LogicOp applies
 * uniformly across RTs when IndependentBlendEnable is FALSE, and never
 * simultaneously with BlendEnable). */
static SIZE_T APIENTRY
CalcPrivateBlendStateSize11_1(D3D10DDI_HDEVICE hDevice, const D3D11_1_DDI_BLEND_DESC *pBlendDesc)
{
   (void)hDevice;
   (void)pBlendDesc;
   return sizeof(BlendState);
}


static void APIENTRY
CreateBlendState11_1(D3D10DDI_HDEVICE hDevice, const D3D11_1_DDI_BLEND_DESC *pBlendDesc,
                     D3D10DDI_HBLENDSTATE hBlendState, D3D10DDI_HRTBLENDSTATE hRTBlendState)
{
   (void)hRTBlendState;
   if (pBlendDesc->RenderTarget[0].LogicOpEnable &&
       (pBlendDesc->IndependentBlendEnable || pBlendDesc->RenderTarget[0].BlendEnable)) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateBlendState11_1 refused: invalid logic op combination\n",
                         GetCurrentProcessId());
      memset(CastBlendState(hBlendState), 0, sizeof(BlendState));
      SetError(hDevice, E_INVALIDARG);
      return;
   }
   CreateBlendStateWithLogicOp(hDevice, pBlendDesc, hBlendState);
}


static SIZE_T APIENTRY
CalcPrivateRasterizerStateSize11_1(D3D10DDI_HDEVICE hDevice,
                                   const D3D11_1_DDI_RASTERIZER_DESC *pRasterizerDesc)
{
   return CalcPrivateRasterizerStateSize(
      hDevice, reinterpret_cast<const D3D10_DDI_RASTERIZER_DESC *>(pRasterizerDesc));
}


/* ForcedSampleCount (target-independent rasterization): D3D11.1 FL 11_1
 * (Windows 11 DWM / Direct2D / ShellHost) requires ForcedSampleCount in
 * {0, 1, 4, 8, 16} on non-MSAA targets. Accept all spec-valid TIR counts
 * (rasterized cleanly) and refuse invalid counts. */
static void APIENTRY
CreateRasterizerState11_1(D3D10DDI_HDEVICE hDevice, const D3D11_1_DDI_RASTERIZER_DESC *pRasterizerDesc,
                          D3D10DDI_HRASTERIZERSTATE hRasterizerState,
                          D3D10DDI_HRTRASTERIZERSTATE hRTRasterizerState)
{
   const UINT fsc = pRasterizerDesc->ForcedSampleCount;
   if (fsc != 0 && fsc != 1 && fsc != 4 && fsc != 8 && fsc != 16) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateRasterizerState11_1 refused: forced sample count %u\n",
                         GetCurrentProcessId(), fsc);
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
 * The TGSI path never reads the stage signatures (it translates the DXBC
 * declarations); the DXBC -> SPIR-V path (SUNXI_DXBC=spirv) does. The
 * entries of the D3D11.1 signature structs have another size than the D3D10
 * ones, the same first three members (system value, register, mask).
 * ----------------------------------------------------------------------
 */

static ShaderSignatures
ShaderSignaturesD3D11_1(const D3D11_1DDIARG_STAGE_IO_SIGNATURES *pSignatures)
{
   ShaderSignatures sigs = {};
   if (pSignatures) {
      sigs.inputs = pSignatures->pInputSignature;
      sigs.num_inputs = pSignatures->NumInputSignatureEntries;
      sigs.outputs = pSignatures->pOutputSignature;
      sigs.num_outputs = pSignatures->NumOutputSignatureEntries;
      sigs.stride = sizeof(D3D11_1DDIARG_SIGNATURE_ENTRY2);
   }
   return sigs;
}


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
   const ShaderSignatures sigs = ShaderSignaturesD3D11_1(pSignatures);
   CreateVertexShaderSig(hDevice, pShaderCode, hShader, &sigs);
}


static void APIENTRY
CreateGeometryShader11_1(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                         D3D10DDI_HRTSHADER hRTShader, const D3D11_1DDIARG_STAGE_IO_SIGNATURES *pSignatures)
{
   const ShaderSignatures sigs = ShaderSignaturesD3D11_1(pSignatures);
   CreateGeometryShaderSig(hDevice, pShaderCode, hShader, &sigs);
}


static void APIENTRY
CreatePixelShader11_1(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                      D3D10DDI_HRTSHADER hRTShader, const D3D11_1DDIARG_STAGE_IO_SIGNATURES *pSignatures)
{
   const ShaderSignatures sigs = ShaderSignaturesD3D11_1(pSignatures);
   CreatePixelShaderSig(hDevice, pShaderCode, hShader, &sigs);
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
   const ShaderSignatures sigs = ShaderSignaturesD3D10(pSignatures);
   CreateGeometryShaderWithStreamOutput11(hDevice, pData, hShader, hRTShader, &sigs);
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
   const ShaderSignatures sigs = ShaderSignaturesD3D11_1(pSignatures);
   CreateGeometryShaderWithStreamOutput11(hDevice, pData, hShader, hRTShader, &sigs);
}


/* A shader stage that the device does not have (feature levels 10_x): the
 * runtime never creates one there. Refused, the private storage left
 * zeroed (an empty Shader that DestroyShader can take). */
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


/* The tessellation stage signatures: input, output and patch constants. */
static ShaderSignatures
ShaderSignaturesTess11(const D3D11DDIARG_TESSELLATION_IO_SIGNATURES *p)
{
   ShaderSignatures sigs = {};
   if (p) {
      sigs.inputs = p->pInputSignature;
      sigs.num_inputs = p->NumInputSignatureEntries;
      sigs.outputs = p->pOutputSignature;
      sigs.num_outputs = p->NumOutputSignatureEntries;
      sigs.patches = p->pPatchConstantSignature;
      sigs.num_patches = p->NumPatchConstantSignatureEntries;
      sigs.stride = sizeof(D3D10DDIARG_SIGNATURE_ENTRY);
   }
   return sigs;
}


static ShaderSignatures
ShaderSignaturesTess11_1(const D3D11_1DDIARG_TESSELLATION_IO_SIGNATURES *p)
{
   ShaderSignatures sigs = {};
   if (p) {
      sigs.inputs = p->pInputSignature;
      sigs.num_inputs = p->NumInputSignatureEntries;
      sigs.outputs = p->pOutputSignature;
      sigs.num_outputs = p->NumOutputSignatureEntries;
      sigs.patches = p->pPatchConstantSignature;
      sigs.num_patches = p->NumPatchConstantSignatureEntries;
      sigs.stride = sizeof(D3D11_1DDIARG_SIGNATURE_ENTRY2);
   }
   return sigs;
}


static void APIENTRY
CreateHullShader11(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                   D3D10DDI_HRTSHADER hRTShader, const D3D11DDIARG_TESSELLATION_IO_SIGNATURES *pSignatures)
{
   if (!CastDevice(hDevice)->level11) {
      SunxiRefuseShader(hDevice, hShader, "CreateHullShader");
      return;
   }
   const ShaderSignatures sigs = ShaderSignaturesTess11(pSignatures);
   CreateShaderSm5(hDevice, pShaderCode, hShader, MESA_SHADER_TESS_CTRL, &sigs);
}


static void APIENTRY
CreateHullShader11_1(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                     D3D10DDI_HRTSHADER hRTShader,
                     const D3D11_1DDIARG_TESSELLATION_IO_SIGNATURES *pSignatures)
{
   if (!CastDevice(hDevice)->level11) {
      SunxiRefuseShader(hDevice, hShader, "CreateHullShader");
      return;
   }
   const ShaderSignatures sigs = ShaderSignaturesTess11_1(pSignatures);
   CreateShaderSm5(hDevice, pShaderCode, hShader, MESA_SHADER_TESS_CTRL, &sigs);
}


static void APIENTRY
CreateDomainShader11(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                     D3D10DDI_HRTSHADER hRTShader, const D3D11DDIARG_TESSELLATION_IO_SIGNATURES *pSignatures)
{
   if (!CastDevice(hDevice)->level11) {
      SunxiRefuseShader(hDevice, hShader, "CreateDomainShader");
      return;
   }
   const ShaderSignatures sigs = ShaderSignaturesTess11(pSignatures);
   CreateShaderSm5(hDevice, pShaderCode, hShader, MESA_SHADER_TESS_EVAL, &sigs);
}


static void APIENTRY
CreateDomainShader11_1(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                       D3D10DDI_HRTSHADER hRTShader,
                       const D3D11_1DDIARG_TESSELLATION_IO_SIGNATURES *pSignatures)
{
   if (!CastDevice(hDevice)->level11) {
      SunxiRefuseShader(hDevice, hShader, "CreateDomainShader");
      return;
   }
   const ShaderSignatures sigs = ShaderSignaturesTess11_1(pSignatures);
   CreateShaderSm5(hDevice, pShaderCode, hShader, MESA_SHADER_TESS_EVAL, &sigs);
}


static void APIENTRY
CreateComputeShader11(D3D10DDI_HDEVICE hDevice, const UINT *pShaderCode, D3D10DDI_HSHADER hShader,
                      D3D10DDI_HRTSHADER hRTShader)
{
   if (!CastDevice(hDevice)->level11) {
      SunxiRefuseShader(hDevice, hShader, "CreateComputeShader");
      return;
   }
   CreateShaderSm5(hDevice, pShaderCode, hShader, MESA_SHADER_COMPUTE, NULL);
}


/*
 * Hull, domain and compute stage bindings. At 10_x the runtime binds NULL
 * there when it resets state and nothing can be bound; at 11_0 they are
 * the stages of Shader.cpp (SetShaderSm5 and the per-stage setters).
 */
static void
SetShaderStage(D3D10DDI_HDEVICE hDevice, mesa_shader_stage stage, D3D10DDI_HSHADER hShader)
{
   if (CastDevice(hDevice)->level11)
      SetShaderSm5(hDevice, stage, hShader);
   else if (hShader.pDrvPrivate)
      SUNXI_UNEXPECTED();
}


static void APIENTRY
HsSetShader11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader)
{
   SetShaderStage(hDevice, MESA_SHADER_TESS_CTRL, hShader);
}


static void APIENTRY
DsSetShader11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader)
{
   SetShaderStage(hDevice, MESA_SHADER_TESS_EVAL, hShader);
}


static void APIENTRY
CsSetShader11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader)
{
   SetShaderStage(hDevice, MESA_SHADER_COMPUTE, hShader);
}


static void
SetShaderResourcesStage11(mesa_shader_stage stage, D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumViews,
                          const D3D10DDI_HSHADERRESOURCEVIEW *phShaderResourceViews)
{
   if (CastDevice(hDevice)->level11)
      SetShaderResourcesStage(stage, hDevice, Offset, NumViews, phShaderResourceViews);
   else if (SunxiAnyHandle((const void *const *)phShaderResourceViews, NumViews))
      SUNXI_UNEXPECTED();
}


static void APIENTRY
HsSetShaderResources11(D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumViews,
                       const D3D10DDI_HSHADERRESOURCEVIEW *phShaderResourceViews)
{
   SetShaderResourcesStage11(MESA_SHADER_TESS_CTRL, hDevice, Offset, NumViews, phShaderResourceViews);
}


static void APIENTRY
DsSetShaderResources11(D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumViews,
                       const D3D10DDI_HSHADERRESOURCEVIEW *phShaderResourceViews)
{
   SetShaderResourcesStage11(MESA_SHADER_TESS_EVAL, hDevice, Offset, NumViews, phShaderResourceViews);
}


static void APIENTRY
CsSetShaderResources11(D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumViews,
                       const D3D10DDI_HSHADERRESOURCEVIEW *phShaderResourceViews)
{
   SetShaderResourcesStage11(MESA_SHADER_COMPUTE, hDevice, Offset, NumViews, phShaderResourceViews);
}


static void
SetSamplersStage11(mesa_shader_stage stage, D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumSamplers,
                   const D3D10DDI_HSAMPLER *phSamplers)
{
   if (CastDevice(hDevice)->level11)
      SetSamplersStage(stage, hDevice, Offset, NumSamplers, phSamplers);
   else if (SunxiAnyHandle((const void *const *)phSamplers, NumSamplers))
      SUNXI_UNEXPECTED();
}


static void APIENTRY
HsSetSamplers11(D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumSamplers, const D3D10DDI_HSAMPLER *phSamplers)
{
   SetSamplersStage11(MESA_SHADER_TESS_CTRL, hDevice, Offset, NumSamplers, phSamplers);
}


static void APIENTRY
DsSetSamplers11(D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumSamplers, const D3D10DDI_HSAMPLER *phSamplers)
{
   SetSamplersStage11(MESA_SHADER_TESS_EVAL, hDevice, Offset, NumSamplers, phSamplers);
}


static void APIENTRY
CsSetSamplers11(D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumSamplers, const D3D10DDI_HSAMPLER *phSamplers)
{
   SetSamplersStage11(MESA_SHADER_COMPUTE, hDevice, Offset, NumSamplers, phSamplers);
}


static void
SetConstantBuffersStage11(mesa_shader_stage stage, D3D10DDI_HDEVICE hDevice, UINT StartBuffer,
                          UINT NumBuffers, const D3D10DDI_HRESOURCE *phBuffers,
                          const UINT *pFirstConstant, const UINT *pNumConstants)
{
   if (CastDevice(hDevice)->level11)
      SetConstantBuffers11_1(stage, hDevice, StartBuffer, NumBuffers, phBuffers, pFirstConstant, pNumConstants);
   else if (SunxiAnyHandle((const void *const *)phBuffers, NumBuffers))
      SUNXI_UNEXPECTED();
}


static void APIENTRY
HsSetConstantBuffers11(D3D10DDI_HDEVICE hDevice, UINT StartBuffer, UINT NumBuffers,
                       const D3D10DDI_HRESOURCE *phBuffers)
{
   SetConstantBuffersStage11(MESA_SHADER_TESS_CTRL, hDevice, StartBuffer, NumBuffers, phBuffers, NULL, NULL);
}


static void APIENTRY
DsSetConstantBuffers11(D3D10DDI_HDEVICE hDevice, UINT StartBuffer, UINT NumBuffers,
                       const D3D10DDI_HRESOURCE *phBuffers)
{
   SetConstantBuffersStage11(MESA_SHADER_TESS_EVAL, hDevice, StartBuffer, NumBuffers, phBuffers, NULL, NULL);
}


static void APIENTRY
CsSetConstantBuffers11(D3D10DDI_HDEVICE hDevice, UINT StartBuffer, UINT NumBuffers,
                       const D3D10DDI_HRESOURCE *phBuffers)
{
   SetConstantBuffersStage11(MESA_SHADER_COMPUTE, hDevice, StartBuffer, NumBuffers, phBuffers, NULL, NULL);
}


static void APIENTRY
HsSetConstantBuffers11_1(D3D10DDI_HDEVICE hDevice, UINT StartBuffer, UINT NumBuffers,
                         const D3D10DDI_HRESOURCE *phBuffers, const UINT *pFirstConstant,
                         const UINT *pNumConstants)
{
   SetConstantBuffersStage11(MESA_SHADER_TESS_CTRL, hDevice, StartBuffer, NumBuffers, phBuffers,
                             pFirstConstant, pNumConstants);
}


static void APIENTRY
DsSetConstantBuffers11_1(D3D10DDI_HDEVICE hDevice, UINT StartBuffer, UINT NumBuffers,
                         const D3D10DDI_HRESOURCE *phBuffers, const UINT *pFirstConstant,
                         const UINT *pNumConstants)
{
   SetConstantBuffersStage11(MESA_SHADER_TESS_EVAL, hDevice, StartBuffer, NumBuffers, phBuffers,
                             pFirstConstant, pNumConstants);
}


static void APIENTRY
CsSetConstantBuffers11_1(D3D10DDI_HDEVICE hDevice, UINT StartBuffer, UINT NumBuffers,
                         const D3D10DDI_HRESOURCE *phBuffers, const UINT *pFirstConstant,
                         const UINT *pNumConstants)
{
   SetConstantBuffersStage11(MESA_SHADER_COMPUTE, hDevice, StartBuffer, NumBuffers, phBuffers,
                             pFirstConstant, pNumConstants);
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
 * Set*ShaderWithIfaces: shader model 5 class linkage. Shaders without
 * interfaces are the plain setter; class instances (interfaces) are not
 * implemented (dxbc-spirv refuses such shaders anyway).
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
HsSetShaderWithIfaces11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader, UINT NumClassInstances,
                        const UINT *pPointerData, const D3D11DDIARG_POINTERDATA *pIfaces)
{
   if (NumClassInstances)
      SUNXI_UNEXPECTED();
   SetShaderStage(hDevice, MESA_SHADER_TESS_CTRL, hShader);
}


static void APIENTRY
DsSetShaderWithIfaces11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader, UINT NumClassInstances,
                        const UINT *pPointerData, const D3D11DDIARG_POINTERDATA *pIfaces)
{
   if (NumClassInstances)
      SUNXI_UNEXPECTED();
   SetShaderStage(hDevice, MESA_SHADER_TESS_EVAL, hShader);
}


static void APIENTRY
CsSetShaderWithIfaces11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader, UINT NumClassInstances,
                        const UINT *pPointerData, const D3D11DDIARG_POINTERDATA *pIfaces)
{
   if (NumClassInstances)
      SUNXI_UNEXPECTED();
   SetShaderStage(hDevice, MESA_SHADER_COMPUTE, hShader);
}


/* No debug binaries (D3D11_OPTIONS.AssignDebugBinarySupport FALSE). */
static void APIENTRY
AssignDebugBinary11_1(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader, UINT uBinarySize,
                      const VOID *pBinary)
{
}


/*
 * ----------------------------------------------------------------------
 * Unordered access views, compute, indirect draws: feature level 11_0
 * only (refused / ignored at 10_x).
 * ----------------------------------------------------------------------
 */

static SIZE_T APIENTRY
CalcPrivateUnorderedAccessViewSize11(D3D10DDI_HDEVICE hDevice,
                                     const D3D11DDIARG_CREATEUNORDEREDACCESSVIEW *pCreateUAV)
{
   return sizeof(UnorderedAccessView);
}


static void
SunxiRefuseUav(D3D10DDI_HDEVICE hDevice, UnorderedAccessView *v, const char *why)
{
   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateUnorderedAccessView refused: %s\n",
                      GetCurrentProcessId(), why);
   memset(v, 0, sizeof *v);
   SetError(hDevice, E_INVALIDARG);
}


/*
 * A UAV of a buffer: raw (32-bit words), structured (the resource's
 * structure size) or typed (a shader image of the format); of a texture: a
 * shader image of one mip level and a range of layers / depth slices.
 */
static void APIENTRY
CreateUnorderedAccessView11(D3D10DDI_HDEVICE hDevice,
                            const D3D11DDIARG_CREATEUNORDEREDACCESSVIEW *pCreateUAV,
                            D3D11DDI_HUNORDEREDACCESSVIEW hUAV, D3D11DDI_HRTUNORDEREDACCESSVIEW hRTUAV)
{
   UnorderedAccessView *v = CastUnorderedAccessView(hUAV);
   if (!CastDevice(hDevice)->level11) {
      SunxiRefuseUav(hDevice, v, "feature level 10_x");
      return;
   }
   memset(v, 0, sizeof *v);
   Resource *res = CastResource(pCreateUAV->hDrvResource);
   struct pipe_resource *resource = res ? res->resource : NULL;
   if (!resource) {
      SunxiRefuseUav(hDevice, v, "no resource");
      return;
   }
   const enum pipe_format format = pCreateUAV->Format == DXGI_FORMAT_UNKNOWN ? PIPE_FORMAT_NONE :
                                   FormatTranslate(pCreateUAV->Format, false);
   v->owner_resource = res;
   if (res->nv12)
      res->dec_full_wait = true;
   SunxiDecodeWait(res, -1);

   switch (pCreateUAV->ResourceDimension) {
   case D3D10DDIRESOURCE_BUFFER:
   case D3D11DDIRESOURCE_BUFFEREX: {
      const D3D11DDIARG_BUFFER_UNORDEREDACCESSVIEW *b = &pCreateUAV->Buffer;
      const bool need_counter = (b->Flags & (D3D11_DDI_BUFFER_UAV_FLAG_APPEND | D3D11_DDI_BUFFER_UAV_FLAG_COUNTER)) != 0;
      unsigned stride;
      if (b->Flags & D3D11_DDI_BUFFER_UAV_FLAG_RAW)
         stride = 4;
      else if (format == PIPE_FORMAT_NONE)
         stride = res->byte_stride;
      else
         stride = util_format_get_blocksize(format);
      const uint64_t offset = (uint64_t)b->FirstElement * stride, size = (uint64_t)b->NumElements * stride;
      if (!stride || !size || offset >= resource->width0) {
         SunxiRefuseUav(hDevice, v, "empty buffer range");
         return;
      }
      const unsigned range = (unsigned)MIN2(size, (uint64_t)resource->width0 - offset);
      if (!(b->Flags & D3D11_DDI_BUFFER_UAV_FLAG_RAW) && format != PIPE_FORMAT_NONE) {
         v->image.format = format;
         v->image.access = PIPE_IMAGE_ACCESS_READ_WRITE;
         v->image.shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
         v->image.u.buf.offset = (unsigned)offset;
         v->image.u.buf.size = range;
         pipe_resource_reference(&v->image.resource, resource);
      } else {
         v->buffer.buffer_offset = (unsigned)offset;
         v->buffer.buffer_size = range;
         pipe_resource_reference(&v->buffer.buffer, resource);
      }
      if (need_counter) {
         Device *pDevice = CastDevice(hDevice);
         struct pipe_screen *screen = pDevice->pipe->screen;
         struct pipe_resource templ;
         memset(&templ, 0, sizeof templ);
         templ.target = PIPE_BUFFER;
         templ.format = PIPE_FORMAT_R8_UNORM;
         templ.width0 = 64;
         templ.height0 = 1;
         templ.depth0 = 1;
         templ.array_size = 1;
         templ.bind = PIPE_BIND_SHADER_BUFFER;
         templ.usage = PIPE_USAGE_DEFAULT;
         v->counter = screen->resource_create(screen, &templ);
         if (!v->counter) {
            pipe_resource_reference(&v->image.resource, NULL);
            pipe_resource_reference(&v->buffer.buffer, NULL);
            SunxiRefuseUav(hDevice, v, "counter buffer allocation failed");
            return;
         }
         uint32_t zero = 0;
         pDevice->pipe->buffer_subdata(pDevice->pipe, v->counter, PIPE_MAP_WRITE, 0, sizeof(zero), &zero);
      }
      return;
   }
   case D3D10DDIRESOURCE_TEXTURE1D:
   case D3D10DDIRESOURCE_TEXTURE2D:
   case D3D10DDIRESOURCE_TEXTURE3D: {
      unsigned level, first, count;
      if (pCreateUAV->ResourceDimension == D3D10DDIRESOURCE_TEXTURE1D) {
         level = pCreateUAV->Tex1D.MipSlice;
         first = pCreateUAV->Tex1D.FirstArraySlice;
         count = pCreateUAV->Tex1D.ArraySize;
      } else if (pCreateUAV->ResourceDimension == D3D10DDIRESOURCE_TEXTURE2D) {
         level = pCreateUAV->Tex2D.MipSlice;
         first = pCreateUAV->Tex2D.FirstArraySlice;
         count = pCreateUAV->Tex2D.ArraySize;
      } else {
         level = pCreateUAV->Tex3D.MipSlice;
         first = pCreateUAV->Tex3D.FirstW;
         count = pCreateUAV->Tex3D.WSize;
      }
      const unsigned layers = resource->target == PIPE_TEXTURE_3D ?
         u_minify(resource->depth0, MIN2(level, resource->last_level)) : resource->array_size;
      if (format == PIPE_FORMAT_NONE || level > resource->last_level || first >= layers ||
          resource->nr_samples > 1) {
         SunxiRefuseUav(hDevice, v, "texture view out of range");
         return;
      }
      if (count > layers - first)
         count = layers - first;   /* also WSize -1: all slices */
      struct pipe_screen *screen = CastDevice(hDevice)->pipe->screen;
      if (!screen->is_format_supported(screen, format, resource->target, 0, 0, PIPE_BIND_SHADER_IMAGE)) {
         SunxiRefuseUav(hDevice, v, "format not writable by shaders");
         return;
      }
      v->image.format = format;
      v->image.access = PIPE_IMAGE_ACCESS_READ_WRITE;
      v->image.shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
      v->image.u.tex.level = level;
      v->image.u.tex.first_layer = first;
      v->image.u.tex.last_layer = first + count - 1;
      pipe_resource_reference(&v->image.resource, resource);
      return;
   }
   default:
      SunxiRefuseUav(hDevice, v, "resource dimension");
      return;
   }
}


static void APIENTRY
DestroyUnorderedAccessView11(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV)
{
   Device *pDevice = CastDevice(hDevice);
   UnorderedAccessView *v = CastUnorderedAccessView(hUAV);
   if (!pDevice->level11 || !v)
      return;
   bool cs = false, ps = false;
   for (unsigned i = 0; i < SUNXI_MAX_UAVS; i++) {
      if (pDevice->cs_uavs[i] == v) {
         pDevice->cs_uavs[i] = NULL;
         cs = true;
      }
      if (pDevice->ps_uavs[i] == v) {
         pDevice->ps_uavs[i] = NULL;
         ps = true;
      }
   }
   if (cs)
      BindStorage(pDevice, MESA_SHADER_COMPUTE);
   if (ps)
      BindStorage(pDevice, MESA_SHADER_FRAGMENT);
   pipe_resource_reference(&v->image.resource, NULL);
   pipe_resource_reference(&v->buffer.buffer, NULL);
   pipe_resource_reference(&v->counter, NULL);
   memset(v, 0, sizeof *v);
}


/* The low bits of each value as the bits of its channel, whatever the format. */
static void
SunxiPackUavBits(enum pipe_format format, const uint32_t values[4], uint8_t packed[16])
{
   if (format == PIPE_FORMAT_R11G11B10_FLOAT) {
      const uint32_t word = (values[0] & 0x7ffu) | (values[1] & 0x7ffu) << 11 | (values[2] & 0x3ffu) << 22;
      memcpy(packed, &word, sizeof word);
      return;
   }
   const struct util_format_description *desc = util_format_description(format);
   for (unsigned c = 0; c < 4; c++) {
      const unsigned channel = desc->swizzle[c];
      if (channel > PIPE_SWIZZLE_W || channel >= desc->nr_channels)
         continue;
      for (unsigned bit = 0; bit < desc->channel[channel].size && bit < 32; bit++) {
         const unsigned at = desc->channel[channel].shift + bit;
         if (values[c] >> bit & 1u)
            packed[at / 8] |= (uint8_t)(1u << at % 8);
      }
   }
}


/*
 * ClearUnorderedAccessView{Uint,Float}: written by the CPU (the driver has
 * no clear of buffers or storage images). A raw / structured view takes
 * Values[0] as every 32-bit word; a typed view the value packed in its
 * format (Uint: the low bits of each value are the bits of its channel).
 */
static void
SunxiClearUav(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV, const void *values, bool uint)
{
   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;
   UnorderedAccessView *v = CastUnorderedAccessView(hUAV);
   if (!pDevice->level11 || !v) {
      SUNXI_UNEXPECTED();
      return;
   }
   pipe->memory_barrier(pipe, PIPE_BARRIER_ALL);
   if (v->buffer.buffer) {
      struct pipe_transfer *transfer;
      uint32_t *words = (uint32_t *)pipe_buffer_map_range(pipe, v->buffer.buffer, v->buffer.buffer_offset,
                                                          v->buffer.buffer_size, PIPE_MAP_WRITE, &transfer);
      if (!words)
         return;
      uint32_t word;
      memcpy(&word, values, sizeof word);
      for (unsigned i = 0; i < v->buffer.buffer_size / 4; i++)
         words[i] = word;
      pipe_buffer_unmap(pipe, transfer);
      return;
   }
   if (!v->image.resource)
      return;
   const enum pipe_format format = v->image.format;
   uint8_t packed[16] = {0};
   if (uint) {
      SunxiPackUavBits(format, (const uint32_t *)values, packed);
   } else {
      util_format_pack_rgba(format, packed, values, 1);
   }
   struct pipe_resource *res = v->image.resource;
   if (res->target == PIPE_BUFFER) {
      const unsigned size = util_format_get_blocksize(format);
      struct pipe_transfer *transfer;
      uint8_t *data = (uint8_t *)pipe_buffer_map_range(pipe, res, v->image.u.buf.offset, v->image.u.buf.size,
                                                       PIPE_MAP_WRITE, &transfer);
      if (!data || !size)
         return;
      for (unsigned i = 0; i + size <= v->image.u.buf.size; i += size)
         memcpy(data + i, packed, size);
      pipe_buffer_unmap(pipe, transfer);
      return;
   }
   /* The view's format and the resource's have the same block size; the
    * bits are written as they are. */
   if (util_format_get_blocksize(res->format) != util_format_get_blocksize(format))
      return;
   const unsigned level = v->image.u.tex.level;
   struct pipe_box box;
   const unsigned layers = v->image.u.tex.last_layer - v->image.u.tex.first_layer + 1;
   if (res->target == PIPE_TEXTURE_3D)
      u_box_3d(0, 0, v->image.u.tex.first_layer, u_minify(res->width0, level), u_minify(res->height0, level),
               layers, &box);
   else
      u_box_3d(0, 0, v->image.u.tex.first_layer, u_minify(res->width0, level), u_minify(res->height0, level),
               layers, &box);
   /* As bits: a conversion to the format of the resource and back is not exact. */
   const unsigned size = util_format_get_blocksize(format);
   struct pipe_transfer *transfer;
   uint8_t *map = (uint8_t *)pipe->texture_map(pipe, res, level, PIPE_MAP_WRITE, &box, &transfer);
   if (!map)
      return;
   for (int z = 0; z < box.depth; z++) {
      uint8_t *slice = map + (size_t)z * transfer->layer_stride;
      for (int x = 0; x < box.width; x++)
         memcpy(slice + (size_t)x * size, packed, size);
      for (int y = 1; y < box.height; y++)
         memcpy(slice + (size_t)y * transfer->stride, slice, (size_t)box.width * size);
   }
   pipe->texture_unmap(pipe, transfer);
}


static void APIENTRY
ClearUnorderedAccessViewUint11(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                               const UINT Values[4])
{
   SunxiClearUav(hDevice, hUAV, Values, true);
}


static void APIENTRY
ClearUnorderedAccessViewFloat11(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                                const FLOAT Values[4])
{
   UnorderedAccessView *v = CastUnorderedAccessView(hUAV);
   if (v && v->buffer.buffer) {
      /* Raw / structured views take integer clears only (D3D11): a no-op. */
      return;
   }
   SunxiClearUav(hDevice, hUAV, Values, false);
}


/* The UAVs of a stage: slots [start, start + count) from phUAVs. */
static void
SunxiSetUavs(Device *pDevice, UnorderedAccessView **slots, UINT StartSlot, UINT NumViews,
             const D3D11DDI_HUNORDEREDACCESSVIEW *phUAVs)
{
   for (UINT i = 0; i < NumViews; i++) {
      const UINT slot = StartSlot + i;
      UnorderedAccessView *v = phUAVs ? CastUnorderedAccessView(phUAVs[i]) : NULL;
      if (slot < SUNXI_MAX_UAVS)
         slots[slot] = v;
      else if (v)
         SUNXI_UNEXPECTED();
   }
}


static void APIENTRY
CsSetUnorderedAccessViews11(D3D10DDI_HDEVICE hDevice, UINT StartSlot, UINT NumViews,
                            const D3D11DDI_HUNORDEREDACCESSVIEW *phUAVs, const UINT *pInitialCounts)
{
   Device *pDevice = CastDevice(hDevice);
   if (!pDevice->level11) {
      if (SunxiAnyHandle((const void *const *)phUAVs, NumViews))
         SUNXI_UNEXPECTED();
      return;
   }
   SunxiSetUavs(pDevice, pDevice->cs_uavs, StartSlot, NumViews, phUAVs);
   if (pInitialCounts && phUAVs) {
      for (UINT i = 0; i < NumViews; i++) {
         UnorderedAccessView *v = CastUnorderedAccessView(phUAVs[i]);
         if (v && v->counter && pInitialCounts[i] != (UINT)-1) {
            uint32_t init = pInitialCounts[i];
            pDevice->pipe->buffer_subdata(pDevice->pipe, v->counter, PIPE_MAP_WRITE, 0, sizeof(init), &init);
         }
      }
   }
   BindStorage(pDevice, MESA_SHADER_COMPUTE);
}


/*
 * Dispatch: the bound compute shader over X x Y x Z groups of its own size.
 * Its UAV writes are made visible to what comes after (memory barrier).
 */
static bool
SunxiComputeReady(Device *pDevice)
{
   if (SunxiDeviceLost(pDevice)) {
      SunxiReportDeviceLost(pDevice);
      return false;
   }
   return pDevice->level11 && pDevice->bound_cs && pDevice->bound_cs->handle &&
          pDevice->bound_cs->dxbc_nir && pDevice->pipe->launch_grid;
}


static void
SunxiLaunch(Device *pDevice, UINT X, UINT Y, UINT Z, struct pipe_resource *indirect, unsigned offset)
{
   struct pipe_context *pipe = pDevice->pipe;
   const struct nir_shader *nir = pDevice->bound_cs->dxbc_nir;
   struct pipe_grid_info info;
   BindNullConstants(pDevice, MESA_SHADER_COMPUTE);
   memset(&info, 0, sizeof info);
   info.work_dim = 3;
   for (unsigned i = 0; i < 3; i++) {
      info.block[i] = nir->info.workgroup_size[i];
      info.last_block[i] = 0;
   }
   info.grid[0] = X;
   info.grid[1] = Y;
   info.grid[2] = Z;
   /* A thread group cut into smaller ones (dxbc_nir_bindings::cs_split_*):
    * that many more groups along its dimension; the indirect arguments are
    * read back for that (the GPU work that wrote them is waited for). */
   const unsigned factor = pDevice->bound_cs->bindings.cs_split_factor;
   if (factor > 1) {
      if (indirect) {
         uint32_t args[3];
         pipe_buffer_read(pipe, indirect, offset, sizeof args, args);
         info.grid[0] = args[0];
         info.grid[1] = args[1];
         info.grid[2] = args[2];
         indirect = NULL;
         offset = 0;
         if (!info.grid[0] || !info.grid[1] || !info.grid[2])
            return;
      }
      info.grid[pDevice->bound_cs->bindings.cs_split_dim] *= factor;
   }
   info.indirect = indirect;
   info.indirect_offset = offset;
   SunxiGdiTakeBackBound(pDevice);
   pipe->launch_grid(pipe, &info);
   pipe->memory_barrier(pipe, PIPE_BARRIER_ALL);
}


static void APIENTRY
Dispatch11(D3D10DDI_HDEVICE hDevice, UINT X, UINT Y, UINT Z)
{
   Device *pDevice = CastDevice(hDevice);
   if (!pDevice->level11) {
      SUNXI_UNEXPECTED();
      return;
   }
   if (!X || !Y || !Z || !SunxiComputeReady(pDevice))
      return;
   SunxiLaunch(pDevice, X, Y, Z, NULL, 0);
}


static void APIENTRY
DispatchIndirect11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hBuffer, UINT Offset)
{
   Device *pDevice = CastDevice(hDevice);
   if (!pDevice->level11) {
      SUNXI_UNEXPECTED();
      return;
   }
   struct pipe_resource *buffer = CastPipeResource(hBuffer);
   if (!buffer || !SunxiComputeReady(pDevice) || (Offset & 3) || Offset > buffer->width0 ||
       buffer->width0 - Offset < 12)
      return;
   SunxiLaunch(pDevice, 0, 0, 0, buffer, Offset);
}


/*
 * The indirect draws: the arguments are read back (the GPU work that wrote
 * them is waited for) and drawn as the direct draw. The argument layouts
 * are D3D11_DRAW_INSTANCED_INDIRECT_ARGS and
 * D3D11_DRAW_INDEXED_INSTANCED_INDIRECT_ARGS.
 */
static bool
SunxiReadArgs(Device *pDevice, D3D10DDI_HRESOURCE hBuffer, UINT Offset, uint32_t *args, unsigned count)
{
   struct pipe_resource *buffer = CastPipeResource(hBuffer);
   if (!buffer || (Offset & 3) || Offset > buffer->width0 || buffer->width0 - Offset < count * 4)
      return false;
   pipe_buffer_read(pDevice->pipe, buffer, Offset, count * 4, args);
   return true;
}


static void APIENTRY
DrawInstancedIndirect11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hBuffer, UINT Offset)
{
   Device *pDevice = CastDevice(hDevice);
   uint32_t args[4];
   if (!pDevice->level11) {
      SUNXI_UNEXPECTED();
      return;
   }
   if (SunxiReadArgs(pDevice, hBuffer, Offset, args, 4) && args[0] && args[1])
      DrawInstanced(hDevice, args[0], args[1], args[2], args[3]);
}


static void APIENTRY
DrawIndexedInstancedIndirect11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hBuffer, UINT Offset)
{
   Device *pDevice = CastDevice(hDevice);
   uint32_t args[5];
   if (!pDevice->level11) {
      SUNXI_UNEXPECTED();
      return;
   }
   if (SunxiReadArgs(pDevice, hBuffer, Offset, args, 5) && args[0] && args[1])
      DrawIndexedInstanced(hDevice, args[0], args[1], args[2], (INT)args[3], args[4]);
}


static void APIENTRY
CopyStructureCount11(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDstBuffer, UINT DstOffset,
                     D3D11DDI_HUNORDEREDACCESSVIEW hSrcView)
{
   Device *pDevice = CastDevice(hDevice);
   UnorderedAccessView *v = CastUnorderedAccessView(hSrcView);
   struct pipe_resource *dst = CastPipeResource(hDstBuffer);
   if (!pDevice->level11 || !v || !v->counter || !dst || DstOffset + 4 > dst->width0)
      return;
   struct pipe_box box;
   u_box_1d(0, 4, &box);
   pDevice->pipe->resource_copy_region(pDevice->pipe, dst, 0, DstOffset, 0, 0, v->counter, 0, &box);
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
   p->pfnHsSetShaderResources = HsSetShaderResources11;
   p->pfnHsSetShader = HsSetShader11;
   p->pfnHsSetSamplers = HsSetSamplers11;
   p->pfnHsSetConstantBuffers = HsSetConstantBuffers11;
   p->pfnDsSetShaderResources = DsSetShaderResources11;
   p->pfnDsSetShader = DsSetShader11;
   p->pfnDsSetSamplers = DsSetSamplers11;
   p->pfnDsSetConstantBuffers = DsSetConstantBuffers11;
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
   p->pfnHsSetShaderWithIfaces = HsSetShaderWithIfaces11;
   p->pfnDsSetShaderWithIfaces = DsSetShaderWithIfaces11;
   p->pfnCsSetShaderWithIfaces = CsSetShaderWithIfaces11;
   p->pfnCreateComputeShader = CreateComputeShader11;
   p->pfnCsSetShader = CsSetShader11;
   p->pfnCsSetShaderResources = CsSetShaderResources11;
   p->pfnCsSetSamplers = CsSetSamplers11;
   p->pfnCsSetConstantBuffers = CsSetConstantBuffers11;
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
   p->pfnHsSetShaderResources = HsSetShaderResources11;
   p->pfnHsSetShader = HsSetShader11;
   p->pfnHsSetSamplers = HsSetSamplers11;
   p->pfnHsSetConstantBuffers = HsSetConstantBuffers11_1;
   p->pfnDsSetShaderResources = DsSetShaderResources11;
   p->pfnDsSetShader = DsSetShader11;
   p->pfnDsSetSamplers = DsSetSamplers11;
   p->pfnDsSetConstantBuffers = DsSetConstantBuffers11_1;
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
   p->pfnHsSetShaderWithIfaces = HsSetShaderWithIfaces11;
   p->pfnDsSetShaderWithIfaces = DsSetShaderWithIfaces11;
   p->pfnCsSetShaderWithIfaces = CsSetShaderWithIfaces11;
   p->pfnCreateComputeShader = CreateComputeShader11;
   p->pfnCsSetShader = CsSetShader11;
   p->pfnCsSetShaderResources = CsSetShaderResources11;
   p->pfnCsSetSamplers = CsSetSamplers11;
   p->pfnCsSetConstantBuffers = CsSetConstantBuffers11_1;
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
 * out D3D11_1DDI_VIDEO_OUTPUT, D3D11Video.cpp) is the only one. Not
 * installed while SUNXI_D3D11_VIDEO is 0, so the runtime sees no video
 * device then.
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
      if (!pInput->p11VideoDeviceFuncs)
         return E_INVALIDARG;
      D3D11FillVideoFuncs(pInput->p11VideoDeviceFuncs);
      return S_OK;
#else
      return E_NOTIMPL;
#endif
   }
   default:
      return E_NOTIMPL;
   }
}


static void APIENTRY
RelocateDeviceFuncsWddm1_3(D3D10DDI_HDEVICE hDevice, D3DWDDM1_3DDI_DEVICEFUNCS *pFuncs)
{
   (void)hDevice;
   (void)pFuncs;
}

static void APIENTRY
CheckMultisampleQualityLevelsWddm1_3(D3D10DDI_HDEVICE hDevice, DXGI_FORMAT Format,
                                     UINT SampleCount, UINT Flags, UINT *pNumQualityLevels)
{
   if (Flags & D3DWDDM1_3DDI_CHECK_MULTISAMPLE_QUALITY_LEVELS_TILED_RESOURCE) {
      if (pNumQualityLevels) *pNumQualityLevels = 0;
      return;
   }
   CheckMultisampleQualityLevels(hDevice, Format, SampleCount, pNumQualityLevels);
}

static void APIENTRY
UpdateTileMappingsStub(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT,
                       const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *,
                       const D3DWDDM1_3DDI_TILE_REGION_SIZE *, D3D10DDI_HRESOURCE,
                       UINT, const UINT *, const UINT *, const UINT *, UINT) {}
static void APIENTRY
CopyTileMappingsStub(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE,
                     const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, D3D10DDI_HRESOURCE,
                     const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *,
                     const D3DWDDM1_3DDI_TILE_REGION_SIZE *, UINT) {}
static void APIENTRY
CopyTilesStub(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE,
              const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *,
              const D3DWDDM1_3DDI_TILE_REGION_SIZE *, D3D10DDI_HRESOURCE, UINT64, UINT) {}
static void APIENTRY
UpdateTilesStub(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE,
                const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *,
                const D3DWDDM1_3DDI_TILE_REGION_SIZE *, const VOID *, UINT) {}
static void APIENTRY
TiledResourceBarrierStub(D3D10DDI_HDEVICE, D3D11DDI_HANDLETYPE, VOID *,
                         D3D11DDI_HANDLETYPE, VOID *) {}
static void APIENTRY
GetMipPackingStub(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT *pNumPackedMips, UINT *pNumTiles)
{
   if (pNumPackedMips) *pNumPackedMips = 0;
   if (pNumTiles) *pNumTiles = 0;
}
static void APIENTRY
ResizeTilePoolStub(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT64) {}
static void APIENTRY
SetMarkerStub(D3D10DDI_HDEVICE) {}
static void APIENTRY
SetMarkerModeStub(D3D10DDI_HDEVICE, D3DWDDM1_3DDI_MARKER_TYPE, UINT) {}

static void
FillD3DWddm1_3DeviceFuncs(D3DWDDM1_3DDI_DEVICEFUNCS *p)
{
   static_assert(offsetof(D3DWDDM1_3DDI_DEVICEFUNCS, pfnClearView) ==
                 offsetof(D3D11_1DDI_DEVICEFUNCS, pfnClearView),
                 "D3DWDDM1_3DDI_DEVICEFUNCS prefix must match D3D11_1DDI_DEVICEFUNCS");
   FillD3D11_1DeviceFuncs(reinterpret_cast<D3D11_1DDI_DEVICEFUNCS *>(p));
   p->pfnRelocateDeviceFuncs = RelocateDeviceFuncsWddm1_3;
   p->pfnCheckMultisampleQualityLevels = CheckMultisampleQualityLevelsWddm1_3;
   p->pfnUpdateTileMappings = UpdateTileMappingsStub;
   p->pfnCopyTileMappings = CopyTileMappingsStub;
   p->pfnCopyTiles = CopyTilesStub;
   p->pfnUpdateTiles = UpdateTilesStub;
   p->pfnTiledResourceBarrier = TiledResourceBarrierStub;
   p->pfnGetMipPacking = GetMipPackingStub;
   p->pfnResizeTilePool = ResizeTilePoolStub;
   p->pfnSetMarker = SetMarkerStub;
   p->pfnSetMarkerMode = SetMarkerModeStub;
}

void
D3D11FillDeviceFuncs(D3D10DDIARG_CREATEDEVICE *pCreateData)
{
   SunxiInitLevel11(CastDevice(pCreateData->hDrvDevice), pCreateData);
   if (pCreateData->Interface == D3DWDDM1_3_DDI_INTERFACE_VERSION) {
      FillD3DWddm1_3DeviceFuncs(pCreateData->pWDDM1_3DeviceFuncs);
      if (pCreateData->ppfnRetrieveSubObject)
         *pCreateData->ppfnRetrieveSubObject = SUNXI_D3D11_VIDEO ? D3D11_1RetrieveSubObject : NULL;
   } else if (pCreateData->Interface == D3D11_1_DDI_INTERFACE_VERSION) {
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

   if (IS_DXGI1_3_BASE_FUNCTIONS(Interface, Version)) {
      DXGI1_3_DDI_BASE_FUNCTIONS *p13 = pCreateData->DXGIBaseDDI.pDXGIDDIBaseFunctions4;
      p13->pfnResolveSharedResource = _ResolveSharedResource;
      p13->pfnBlt1 = _Blt1;
      p13->pfnOfferResources = _OfferResources;
      p13->pfnReclaimResources = _ReclaimResources;
      if (pvr_native_os_mpo_supported()) {
         p13->pfnGetMultiplaneOverlayCaps = _GetMultiplaneOverlayCaps;
         p13->pfnGetMultiplaneOverlayGroupCaps = _GetMultiplaneOverlayGroupCaps;
         p13->pfnPresentMultiplaneOverlay = _PresentMultiplaneOverlay;
      } else {
         p13->pfnGetMultiplaneOverlayCaps = NULL;
         p13->pfnGetMultiplaneOverlayGroupCaps = NULL;
         p13->pfnPresentMultiplaneOverlay = NULL;
      }
      p13->pfnPresent1 = _Present1;
      p13->pfnCheckPresentDurationSupport = _CheckPresentDurationSupport;
   } else if (IS_DXGI1_2_BASE_FUNCTIONS(Interface, Version)) {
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
      DebugPrintf("SUNXI_UMD[pid=%lu]: D3D11 DDI 0x%08x version 0x%08x: DXGI %s, pipeline level %u, mpo %d\n",
                  GetCurrentProcessId(), Interface, Version,
                  IS_DXGI1_3_BASE_FUNCTIONS(Interface, Version) ? "1.3" :
                  IS_DXGI1_2_BASE_FUNCTIONS(Interface, Version) ? "1.2" :
                  IS_DXGI1_1_BASE_FUNCTIONS(Interface, Version) ? "1.1" : "1.0",
                  (unsigned)D3D11DDI_EXTRACT_3DPIPELINELEVEL_FROM_FLAGS(pCreateData->Flags),
                  pvr_native_os_mpo_supported() ? 1 : 0);
   }
}

#endif   /* SUPPORT_D3D11 */
