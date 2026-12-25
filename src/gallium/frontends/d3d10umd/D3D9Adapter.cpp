/* SPDX-License-Identifier: MIT */

/*
 * D3D9Adapter.cpp --
 *    Native D3D9 / D3D9Ex / D3D8 / DirectDraw UMD adapter entry point
 *    (OpenAdapter, GetCaps, CloseAdapter) on PowerVR Gallium.
 */

#include "D3D9Umd.h"
#include "Debug.h"
#include "util/sunxi_trace.h"

#include <cstring>
#include <cstdlib>

/* DXGI_FORMAT values used in SUNXI_WDDM_ALLOC_PRIV */
#include <dxgiformat.h>

enum pipe_format
D3D9FormatToPipe(D3DDDIFORMAT fmt, bool srgb)
{
   switch (fmt) {
   case D3DDDIFMT_A8R8G8B8:      return srgb ? PIPE_FORMAT_B8G8R8A8_SRGB : PIPE_FORMAT_B8G8R8A8_UNORM;
   case D3DDDIFMT_X8R8G8B8:      return srgb ? PIPE_FORMAT_B8G8R8X8_SRGB : PIPE_FORMAT_B8G8R8X8_UNORM;
   case D3DDDIFMT_A8B8G8R8:      return srgb ? PIPE_FORMAT_R8G8B8A8_SRGB : PIPE_FORMAT_R8G8B8A8_UNORM;
   case D3DDDIFMT_X8B8G8R8:      return srgb ? PIPE_FORMAT_R8G8B8X8_SRGB : PIPE_FORMAT_R8G8B8X8_UNORM;
   case D3DDDIFMT_R5G6B5:        return PIPE_FORMAT_B5G6R5_UNORM;
   case D3DDDIFMT_X1R5G5B5:      return PIPE_FORMAT_B5G5R5X1_UNORM;
   case D3DDDIFMT_A1R5G5B5:      return PIPE_FORMAT_B5G5R5A1_UNORM;
   case D3DDDIFMT_A4R4G4B4:      return PIPE_FORMAT_B4G4R4A4_UNORM;
   case D3DDDIFMT_X4R4G4B4:      return PIPE_FORMAT_B4G4R4X4_UNORM;
   case D3DDDIFMT_A8:            return PIPE_FORMAT_A8_UNORM;
   case D3DDDIFMT_L8:            return PIPE_FORMAT_L8_UNORM;
   case D3DDDIFMT_A8L8:          return PIPE_FORMAT_L8A8_UNORM;
   case D3DDDIFMT_L16:           return PIPE_FORMAT_L16_UNORM;
   case D3DDDIFMT_A2B10G10R10:   return PIPE_FORMAT_R10G10B10A2_UNORM;
   case D3DDDIFMT_A2R10G10B10:   return PIPE_FORMAT_B10G10R10A2_UNORM;
   case D3DDDIFMT_G16R16:        return PIPE_FORMAT_R16G16_UNORM;
   case D3DDDIFMT_A16B16G16R16:  return PIPE_FORMAT_R16G16B16A16_UNORM;
   case D3DDDIFMT_R16F:          return PIPE_FORMAT_R16_FLOAT;
   case D3DDDIFMT_G16R16F:       return PIPE_FORMAT_R16G16_FLOAT;
   case D3DDDIFMT_A16B16G16R16F: return PIPE_FORMAT_R16G16B16A16_FLOAT;
   case D3DDDIFMT_R32F:          return PIPE_FORMAT_R32_FLOAT;
   case D3DDDIFMT_G32R32F:       return PIPE_FORMAT_R32G32_FLOAT;
   case D3DDDIFMT_A32B32G32R32F: return PIPE_FORMAT_R32G32B32A32_FLOAT;
   case D3DDDIFMT_V8U8:          return PIPE_FORMAT_R8G8_SNORM;
   case D3DDDIFMT_Q8W8V8U8:      return PIPE_FORMAT_R8G8B8A8_SNORM;
   case D3DDDIFMT_V16U16:        return PIPE_FORMAT_R16G16_SNORM;
   case D3DDDIFMT_DXT1:          return srgb ? PIPE_FORMAT_DXT1_SRGBA : PIPE_FORMAT_DXT1_RGBA;
   case D3DDDIFMT_DXT2:
   case D3DDDIFMT_DXT3:          return srgb ? PIPE_FORMAT_DXT3_SRGBA : PIPE_FORMAT_DXT3_RGBA;
   case D3DDDIFMT_DXT4:
   case D3DDDIFMT_DXT5:          return srgb ? PIPE_FORMAT_DXT5_SRGBA : PIPE_FORMAT_DXT5_RGBA;
   case D3DDDIFMT_D16:
   case D3DDDIFMT_D16_LOCKABLE:
   case static_cast<D3DDDIFORMAT>(0x36314644u): /* DF16 */
      return PIPE_FORMAT_Z16_UNORM;
   case D3DDDIFMT_D24S8:
   case static_cast<D3DDDIFORMAT>(0x5A544E49u): /* INTZ */
   case static_cast<D3DDDIFORMAT>(0x34324644u): /* DF24 */
      return PIPE_FORMAT_Z24_UNORM_S8_UINT;
   case D3DDDIFMT_D24X8:         return PIPE_FORMAT_Z24X8_UNORM;
   case D3DDDIFMT_D32:           return PIPE_FORMAT_Z32_UNORM;
   case D3DDDIFMT_D32F_LOCKABLE: return PIPE_FORMAT_Z32_FLOAT;
   default:                      return PIPE_FORMAT_NONE;
   }
}

UINT
D3D9FormatToDxgi(D3DDDIFORMAT fmt)
{
   switch (fmt) {
   case D3DDDIFMT_A8R8G8B8:      return DXGI_FORMAT_B8G8R8A8_UNORM;
   case D3DDDIFMT_X8R8G8B8:      return DXGI_FORMAT_B8G8R8X8_UNORM;
   case D3DDDIFMT_A8B8G8R8:      return DXGI_FORMAT_R8G8B8A8_UNORM;
   case D3DDDIFMT_X8B8G8R8:      return DXGI_FORMAT_R8G8B8A8_UNORM;
   case D3DDDIFMT_R5G6B5:        return DXGI_FORMAT_B5G6R5_UNORM;
   case D3DDDIFMT_A1R5G5B5:
   case D3DDDIFMT_X1R5G5B5:      return DXGI_FORMAT_B5G5R5A1_UNORM;
   case D3DDDIFMT_A2B10G10R10:   return DXGI_FORMAT_R10G10B10A2_UNORM;
   case D3DDDIFMT_A16B16G16R16F: return DXGI_FORMAT_R16G16B16A16_FLOAT;
   case D3DDDIFMT_D24S8:
   case D3DDDIFMT_D24X8:
   case static_cast<D3DDDIFORMAT>(0x5A544E49u): /* INTZ */
   case static_cast<D3DDDIFORMAT>(0x34324644u): /* DF24 */
      return DXGI_FORMAT_D24_UNORM_S8_UINT;
   case D3DDDIFMT_D16:
   case static_cast<D3DDDIFORMAT>(0x36314644u): /* DF16 */
      return DXGI_FORMAT_D16_UNORM;
   case D3DDDIFMT_D32F_LOCKABLE: return DXGI_FORMAT_D32_FLOAT;
   default:                      return DXGI_FORMAT_B8G8R8A8_UNORM;
   }
}

UINT
D3D9FormatBpp(D3DDDIFORMAT fmt)
{
   switch (fmt) {
   case D3DDDIFMT_A8:
   case D3DDDIFMT_L8:            return 1;
   case D3DDDIFMT_R5G6B5:
   case D3DDDIFMT_X1R5G5B5:
   case D3DDDIFMT_A1R5G5B5:
   case D3DDDIFMT_A4R4G4B4:
   case D3DDDIFMT_X4R4G4B4:
   case D3DDDIFMT_A8L8:
   case D3DDDIFMT_L16:
   case D3DDDIFMT_R16F:
   case D3DDDIFMT_V8U8:
   case D3DDDIFMT_D16:
   case D3DDDIFMT_D16_LOCKABLE:
   case static_cast<D3DDDIFORMAT>(0x36314644u): /* DF16 */
      return 2;
   case D3DDDIFMT_A16B16G16R16:
   case D3DDDIFMT_A16B16G16R16F:
   case D3DDDIFMT_G32R32F:       return 8;
   case D3DDDIFMT_A32B32G32R32F: return 16;
   default:                      return 4;
   }
}

namespace {

static constexpr UINT kColorDisplayOps =
   FORMATOP_DISPLAYMODE |
   FORMATOP_3DACCELERATION |
   FORMATOP_TEXTURE |
   FORMATOP_CUBETEXTURE |
   FORMATOP_VOLUMETEXTURE |
   FORMATOP_SAME_FORMAT_RENDERTARGET |
   FORMATOP_OFFSCREEN_RENDERTARGET |
   FORMATOP_SAME_FORMAT_UP_TO_ALPHA_RENDERTARGET |
   FORMATOP_OFFSCREENPLAIN |
   FORMATOP_SRGBREAD |
   FORMATOP_SRGBWRITE |
   FORMATOP_AUTOGENMIPMAP |
   FORMATOP_VERTEXTEXTURE |
   FORMATOP_CONVERT_TO_ARGB |
   FORMATOP_MEMBEROFGROUP_ARGB;

static constexpr UINT kColorRtOps =
   FORMATOP_TEXTURE |
   FORMATOP_CUBETEXTURE |
   FORMATOP_VOLUMETEXTURE |
   FORMATOP_SAME_FORMAT_RENDERTARGET |
   FORMATOP_OFFSCREEN_RENDERTARGET |
   FORMATOP_OFFSCREENPLAIN |
   FORMATOP_AUTOGENMIPMAP |
   FORMATOP_VERTEXTEXTURE |
   FORMATOP_CONVERT_TO_ARGB;

/* d3d9.dll rejects FORMATOP_MEMBEROFGROUP_ARGB on formats outside the valid ARGB group:
 * R8G8B8(20), A8R8G8B8(21), X8R8G8B8(22), R5G6B5(23), X1R5G5B5(24), A1R5G5B5(25),
 * A2B10G10R10(31), A8B8G8R8(32), X8B8G8R8(33), A2R10G10B10(35), A16B16G16R16(36),
 * A16B16G16R16F(113), A32B32G32R32F(116). */
static constexpr UINT kColorArgbRtOps =
   kColorRtOps | FORMATOP_MEMBEROFGROUP_ARGB;

static constexpr UINT kTexOnlyOps =
   FORMATOP_TEXTURE |
   FORMATOP_CUBETEXTURE |
   FORMATOP_VOLUMETEXTURE |
   FORMATOP_OFFSCREENPLAIN |
   FORMATOP_AUTOGENMIPMAP |
   FORMATOP_VERTEXTEXTURE;

static constexpr UINT kDepthOps =
   FORMATOP_ZSTENCIL |
   FORMATOP_ZSTENCIL_WITH_ARBITRARY_COLOR_DEPTH;

/* Bitmask of supported multisample counts: bit (n - 1) = n samples.
 * 1x (bit 0), 2x (bit 1), 4x (bit 3). */
static constexpr UINT kMsTypes = (1u << 0) | (1u << 1) | (1u << 3);

static const FORMATOP g_formatOps[] = {
   /* Display modes (non-alpha formats only; d3d9.dll disables HAL if A8R8G8B8/A1R5G5B5
    * advertise FORMATOP_3DACCELERATION). */
   { D3DDDIFMT_X8R8G8B8,      kColorDisplayOps,                                    kMsTypes, kMsTypes, 0 },
   { D3DDDIFMT_A8R8G8B8,      kColorArgbRtOps | FORMATOP_SAME_FORMAT_UP_TO_ALPHA_RENDERTARGET |
                              FORMATOP_SRGBREAD | FORMATOP_SRGBWRITE,              kMsTypes, kMsTypes, 0 },
   { D3DDDIFMT_A8B8G8R8,      kColorArgbRtOps | FORMATOP_SRGBREAD | FORMATOP_SRGBWRITE, kMsTypes, kMsTypes, 0 },
   { D3DDDIFMT_X8B8G8R8,      kColorArgbRtOps | FORMATOP_SRGBREAD | FORMATOP_SRGBWRITE, kMsTypes, kMsTypes, 0 },
   { D3DDDIFMT_A2B10G10R10,   kColorArgbRtOps,                                     kMsTypes, kMsTypes, 0 },
   { D3DDDIFMT_A2R10G10B10,   kColorDisplayOps & ~(FORMATOP_SRGBREAD | FORMATOP_SRGBWRITE), kMsTypes, kMsTypes, 0 },
   { D3DDDIFMT_R5G6B5,        kColorDisplayOps & ~(FORMATOP_SRGBREAD | FORMATOP_SRGBWRITE), kMsTypes, kMsTypes, 0 },
   { D3DDDIFMT_X1R5G5B5,      kColorArgbRtOps,                                     0,        0,        0 },
   { D3DDDIFMT_A1R5G5B5,      kColorArgbRtOps | FORMATOP_SAME_FORMAT_UP_TO_ALPHA_RENDERTARGET, 0, 0,   0 },
   { D3DDDIFMT_A4R4G4B4,      kColorRtOps,                                         0,        0,        0 },
   { D3DDDIFMT_A8,            kTexOnlyOps,                                         0,        0,        0 },
   { D3DDDIFMT_L8,            kTexOnlyOps,                                         0,        0,        0 },
   { D3DDDIFMT_A8L8,          kTexOnlyOps,                                         0,        0,        0 },
   { D3DDDIFMT_L16,           kTexOnlyOps,                                         0,        0,        0 },
   { D3DDDIFMT_G16R16,        kColorRtOps,                                         0,        0,        0 },
   { D3DDDIFMT_A16B16G16R16,  kColorArgbRtOps,                                     0,        0,        0 },
   { D3DDDIFMT_R16F,          kColorRtOps,                                         0,        0,        0 },
   { D3DDDIFMT_G16R16F,       kColorRtOps,                                         0,        0,        0 },
   { D3DDDIFMT_A16B16G16R16F, kColorArgbRtOps,                                     kMsTypes, kMsTypes, 0 },
   { D3DDDIFMT_R32F,          kColorRtOps,                                         0,        0,        0 },
   { D3DDDIFMT_G32R32F,       kColorRtOps,                                         0,        0,        0 },
   { D3DDDIFMT_A32B32G32R32F, kColorArgbRtOps,                                     0,        0,        0 },
   { D3DDDIFMT_V8U8,          kTexOnlyOps | FORMATOP_BUMPMAP,                      0,        0,        0 },
   { D3DDDIFMT_Q8W8V8U8,      kTexOnlyOps | FORMATOP_BUMPMAP,                      0,        0,        0 },
   { D3DDDIFMT_V16U16,        kTexOnlyOps | FORMATOP_BUMPMAP,                      0,        0,        0 },
   { D3DDDIFMT_DXT1,          kTexOnlyOps | FORMATOP_SRGBREAD,                     0,        0,        0 },
   { D3DDDIFMT_DXT2,          kTexOnlyOps | FORMATOP_SRGBREAD,                     0,        0,        0 },
   { D3DDDIFMT_DXT3,          kTexOnlyOps | FORMATOP_SRGBREAD,                     0,        0,        0 },
   { D3DDDIFMT_DXT4,          kTexOnlyOps | FORMATOP_SRGBREAD,                     0,        0,        0 },
   { D3DDDIFMT_DXT5,          kTexOnlyOps | FORMATOP_SRGBREAD,                     0,        0,        0 },
   { D3DDDIFMT_D24S8,         kDepthOps,                                           kMsTypes, kMsTypes, 0 },
   { D3DDDIFMT_D24X8,         kDepthOps,                                           kMsTypes, kMsTypes, 0 },
   { D3DDDIFMT_D16,           kDepthOps,                                           kMsTypes, kMsTypes, 0 },
   { D3DDDIFMT_D32F_LOCKABLE, kDepthOps,                                           kMsTypes, kMsTypes, 0 },
   /* Depth texture formats (INTZ / DF24 / DF16: bindable as both ZStencil and Texture SRV). */
   { static_cast<D3DDDIFORMAT>(0x5A544E49u), kDepthOps | FORMATOP_TEXTURE | FORMATOP_VERTEXTEXTURE, kMsTypes, kMsTypes, 0 },
   { static_cast<D3DDDIFORMAT>(0x34324644u), kDepthOps | FORMATOP_TEXTURE | FORMATOP_VERTEXTEXTURE, 0,        0,        0 },
   { static_cast<D3DDDIFORMAT>(0x36314644u), kDepthOps | FORMATOP_TEXTURE | FORMATOP_VERTEXTEXTURE, 0,        0,        0 },
   /* Planar YUV video decode render target formats (NV12 / P010). */
   { static_cast<D3DDDIFORMAT>(0x3231564Eu), FORMATOP_OFFSCREENPLAIN,              0,        0,        0 },
   { static_cast<D3DDDIFORMAT>(0x30313050u), FORMATOP_OFFSCREENPLAIN,              0,        0,        0 },
};

static const D3DDDIQUERYTYPE g_queryTypes[] = {
   D3DDDIQUERYTYPE_EVENT,
   D3DDDIQUERYTYPE_OCCLUSION,
   D3DDDIQUERYTYPE_TIMESTAMP,
   D3DDDIQUERYTYPE_TIMESTAMPDISJOINT,
   D3DDDIQUERYTYPE_TIMESTAMPFREQ,
   D3DDDIQUERYTYPE_VCACHE,
};

static void
FillD3D9Caps(D3DCAPS9 *c)
{
   memset(c, 0, sizeof(*c));
   c->DeviceType = D3DDEVTYPE_HAL;
   c->AdapterOrdinal = 0;

   c->Caps = D3DCAPS_READ_SCANLINE;
   c->Caps2 = D3DCAPS2_FULLSCREENGAMMA |
              D3DCAPS2_DYNAMICTEXTURES |
              D3DCAPS2_CANAUTOGENMIPMAP |
              D3DCAPS2_CANSHARERESOURCE;
   c->Caps3 = D3DCAPS3_ALPHA_FULLSCREEN_FLIP_OR_DISCARD |
              D3DCAPS3_LINEAR_TO_SRGB_PRESENTATION |
              D3DCAPS3_COPY_TO_VIDMEM |
              D3DCAPS3_COPY_TO_SYSTEMMEM;
   c->PresentationIntervals = D3DPRESENT_INTERVAL_DEFAULT |
                              D3DPRESENT_INTERVAL_ONE |
                              D3DPRESENT_INTERVAL_TWO |
                              D3DPRESENT_INTERVAL_THREE |
                              D3DPRESENT_INTERVAL_FOUR |
                              D3DPRESENT_INTERVAL_IMMEDIATE;
   c->CursorCaps = D3DCURSORCAPS_COLOR;

   c->DevCaps = D3DDEVCAPS_EXECUTESYSTEMMEMORY |
                D3DDEVCAPS_EXECUTEVIDEOMEMORY |
                D3DDEVCAPS_TLVERTEXSYSTEMMEMORY |
                D3DDEVCAPS_TLVERTEXVIDEOMEMORY |
                D3DDEVCAPS_TEXTURESYSTEMMEMORY |
                D3DDEVCAPS_TEXTUREVIDEOMEMORY |
                D3DDEVCAPS_DRAWPRIMTLVERTEX |
                D3DDEVCAPS_CANRENDERAFTERFLIP |
                D3DDEVCAPS_TEXTURENONLOCALVIDMEM |
                D3DDEVCAPS_DRAWPRIMITIVES2 |
                D3DDEVCAPS_DRAWPRIMITIVES2EX |
                D3DDEVCAPS_HWTRANSFORMANDLIGHT |
                D3DDEVCAPS_CANBLTSYSTONONLOCAL |
                D3DDEVCAPS_HWRASTERIZATION |
                D3DDEVCAPS_PUREDEVICE;

   c->PrimitiveMiscCaps = D3DPMISCCAPS_MASKZ |
                          D3DPMISCCAPS_CULLNONE |
                          D3DPMISCCAPS_CULLCW |
                          D3DPMISCCAPS_CULLCCW |
                          D3DPMISCCAPS_COLORWRITEENABLE |
                          D3DPMISCCAPS_CLIPPLANESCALEDPOINTS |
                          D3DPMISCCAPS_CLIPTLVERTS |
                          D3DPMISCCAPS_TSSARGTEMP |
                          D3DPMISCCAPS_BLENDOP |
                          0x00002000u /* D3DPMISCCAPS_FOGINFVF (required by d3d9.dll SM2/3 validator) */ |
                          D3DPMISCCAPS_INDEPENDENTWRITEMASKS |
                          D3DPMISCCAPS_PERSTAGECONSTANT |
                          D3DPMISCCAPS_FOGANDSPECULARALPHA |
                          D3DPMISCCAPS_SEPARATEALPHABLEND |
                          D3DPMISCCAPS_MRTINDEPENDENTBITDEPTHS |
                          D3DPMISCCAPS_MRTPOSTPIXELSHADERBLENDING |
                          D3DPMISCCAPS_FOGVERTEXCLAMPED |
                          D3DPMISCCAPS_POSTBLENDSRGBCONVERT;

   c->RasterCaps = D3DPRASTERCAPS_DITHER |
                   D3DPRASTERCAPS_ZTEST |
                   D3DPRASTERCAPS_FOGVERTEX |
                   D3DPRASTERCAPS_FOGTABLE |
                   D3DPRASTERCAPS_MIPMAPLODBIAS |
                   D3DPRASTERCAPS_FOGRANGE |
                   D3DPRASTERCAPS_ANISOTROPY |
                   D3DPRASTERCAPS_WFOG |
                   D3DPRASTERCAPS_ZFOG |
                   D3DPRASTERCAPS_COLORPERSPECTIVE |
                   D3DPRASTERCAPS_SCISSORTEST |
                   D3DPRASTERCAPS_SLOPESCALEDEPTHBIAS |
                   D3DPRASTERCAPS_DEPTHBIAS |
                   D3DPRASTERCAPS_MULTISAMPLE_TOGGLE;

   const DWORD cmpAll = D3DPCMPCAPS_NEVER | D3DPCMPCAPS_LESS | D3DPCMPCAPS_EQUAL |
                        D3DPCMPCAPS_LESSEQUAL | D3DPCMPCAPS_GREATER | D3DPCMPCAPS_NOTEQUAL |
                        D3DPCMPCAPS_GREATEREQUAL | D3DPCMPCAPS_ALWAYS;
   c->ZCmpCaps = cmpAll;
   c->AlphaCmpCaps = cmpAll;

   const DWORD blendAll = D3DPBLENDCAPS_ZERO | D3DPBLENDCAPS_ONE | D3DPBLENDCAPS_SRCCOLOR |
                          D3DPBLENDCAPS_INVSRCCOLOR | D3DPBLENDCAPS_SRCALPHA |
                          D3DPBLENDCAPS_INVSRCALPHA | D3DPBLENDCAPS_DESTALPHA |
                          D3DPBLENDCAPS_INVDESTALPHA | D3DPBLENDCAPS_DESTCOLOR |
                          D3DPBLENDCAPS_INVDESTCOLOR | D3DPBLENDCAPS_SRCALPHASAT |
                          D3DPBLENDCAPS_BOTHSRCALPHA | D3DPBLENDCAPS_BOTHINVSRCALPHA |
                          D3DPBLENDCAPS_BLENDFACTOR | D3DPBLENDCAPS_INVSRCCOLOR2 |
                          D3DPBLENDCAPS_SRCCOLOR2;
   c->SrcBlendCaps = blendAll;
   c->DestBlendCaps = blendAll;

   c->ShadeCaps = D3DPSHADECAPS_COLORGOURAUDRGB |
                  D3DPSHADECAPS_SPECULARGOURAUDRGB |
                  D3DPSHADECAPS_ALPHAGOURAUDBLEND |
                  D3DPSHADECAPS_FOGGOURAUD;

   c->TextureCaps = D3DPTEXTURECAPS_PERSPECTIVE |
                    D3DPTEXTURECAPS_ALPHA |
                    D3DPTEXTURECAPS_TEXREPEATNOTSCALEDBYSIZE |
                    D3DPTEXTURECAPS_ALPHAPALETTE |
                    D3DPTEXTURECAPS_PROJECTED |
                    D3DPTEXTURECAPS_CUBEMAP |
                    D3DPTEXTURECAPS_VOLUMEMAP |
                    D3DPTEXTURECAPS_MIPMAP |
                    D3DPTEXTURECAPS_MIPVOLUMEMAP |
                    D3DPTEXTURECAPS_MIPCUBEMAP;

   const DWORD filt = D3DPTFILTERCAPS_MINFPOINT | D3DPTFILTERCAPS_MINFLINEAR |
                      D3DPTFILTERCAPS_MINFANISOTROPIC | D3DPTFILTERCAPS_MIPFPOINT |
                      D3DPTFILTERCAPS_MIPFLINEAR | D3DPTFILTERCAPS_MAGFPOINT |
                      D3DPTFILTERCAPS_MAGFLINEAR | D3DPTFILTERCAPS_MAGFANISOTROPIC;
   c->TextureFilterCaps = filt;
   c->CubeTextureFilterCaps = filt;
   c->VolumeTextureFilterCaps = filt;

   const DWORD addr = D3DPTADDRESSCAPS_WRAP | D3DPTADDRESSCAPS_MIRROR |
                      D3DPTADDRESSCAPS_CLAMP | D3DPTADDRESSCAPS_BORDER |
                      D3DPTADDRESSCAPS_INDEPENDENTUV | D3DPTADDRESSCAPS_MIRRORONCE;
   c->TextureAddressCaps = addr;
   c->VolumeTextureAddressCaps = addr;

   c->LineCaps = D3DLINECAPS_TEXTURE | D3DLINECAPS_ZTEST | D3DLINECAPS_BLEND |
                 D3DLINECAPS_ALPHACMP | D3DLINECAPS_FOG | D3DLINECAPS_ANTIALIAS;

   c->MaxTextureWidth = 8192;
   c->MaxTextureHeight = 8192;
   c->MaxVolumeExtent = 2048;
   c->MaxTextureRepeat = 8192;
   c->MaxTextureAspectRatio = 8192;
   c->MaxAnisotropy = 16;
   c->MaxVertexW = 1e10f;

   c->GuardBandLeft = -32768.0f;
   c->GuardBandTop = -32768.0f;
   c->GuardBandRight = 32768.0f;
   c->GuardBandBottom = 32768.0f;
   c->ExtentsAdjust = 0.0f;

   c->StencilCaps = D3DSTENCILCAPS_KEEP | D3DSTENCILCAPS_ZERO | D3DSTENCILCAPS_REPLACE |
                    D3DSTENCILCAPS_INCRSAT | D3DSTENCILCAPS_DECRSAT | D3DSTENCILCAPS_INVERT |
                    D3DSTENCILCAPS_INCR | D3DSTENCILCAPS_DECR | D3DSTENCILCAPS_TWOSIDED;

   c->FVFCaps = (8u & D3DFVFCAPS_TEXCOORDCOUNTMASK) | D3DFVFCAPS_PSIZE;

   c->TextureOpCaps = D3DTEXOPCAPS_DISABLE | D3DTEXOPCAPS_SELECTARG1 | D3DTEXOPCAPS_SELECTARG2 |
                      D3DTEXOPCAPS_MODULATE | D3DTEXOPCAPS_MODULATE2X | D3DTEXOPCAPS_MODULATE4X |
                      D3DTEXOPCAPS_ADD | D3DTEXOPCAPS_ADDSIGNED | D3DTEXOPCAPS_ADDSIGNED2X |
                      D3DTEXOPCAPS_SUBTRACT | D3DTEXOPCAPS_ADDSMOOTH |
                      D3DTEXOPCAPS_BLENDDIFFUSEALPHA | D3DTEXOPCAPS_BLENDTEXTUREALPHA |
                      D3DTEXOPCAPS_BLENDFACTORALPHA | D3DTEXOPCAPS_BLENDTEXTUREALPHAPM |
                      D3DTEXOPCAPS_BLENDCURRENTALPHA | D3DTEXOPCAPS_MODULATEALPHA_ADDCOLOR |
                      D3DTEXOPCAPS_MODULATECOLOR_ADDALPHA | D3DTEXOPCAPS_MODULATEINVALPHA_ADDCOLOR |
                      D3DTEXOPCAPS_MODULATEINVCOLOR_ADDALPHA | D3DTEXOPCAPS_BUMPENVMAP |
                      D3DTEXOPCAPS_BUMPENVMAPLUMINANCE | D3DTEXOPCAPS_DOTPRODUCT3 |
                      D3DTEXOPCAPS_MULTIPLYADD | D3DTEXOPCAPS_LERP;

   c->MaxTextureBlendStages = D3D9_MAX_STAGES;
   c->MaxSimultaneousTextures = D3D9_MAX_STAGES;

   c->VertexProcessingCaps = D3DVTXPCAPS_TEXGEN | D3DVTXPCAPS_MATERIALSOURCE7 |
                             D3DVTXPCAPS_DIRECTIONALLIGHTS | D3DVTXPCAPS_POSITIONALLIGHTS |
                             D3DVTXPCAPS_LOCALVIEWER | D3DVTXPCAPS_TEXGEN_SPHEREMAP;

   c->MaxActiveLights = D3D9_MAX_LIGHTS;
   c->MaxUserClipPlanes = D3D9_MAX_CLIP_PLANES;
   c->MaxVertexBlendMatrices = 4;
   c->MaxVertexBlendMatrixIndex = 8;
   c->MaxPointSize = 256.0f;
   c->MaxPrimitiveCount = 0x00FFFFFF;
   c->MaxVertexIndex = 0x00FFFFFF;
   c->MaxStreams = D3D9_MAX_STREAMS;
   c->MaxStreamStride = 508;

   c->VertexShaderVersion = D3DVS_VERSION(3, 0);
   c->MaxVertexShaderConst = D3D9_MAX_VS_CONST_F;
   c->PixelShaderVersion = D3DPS_VERSION(3, 0);
   c->PixelShader1xMaxValue = 65504.0f;

   c->DevCaps2 = D3DDEVCAPS2_STREAMOFFSET |
                 D3DDEVCAPS2_CAN_STRETCHRECT_FROM_TEXTURES |
                 D3DDEVCAPS2_VERTEXELEMENTSCANSHARESTREAMOFFSET;

   c->MaxNpatchTessellationLevel = 0.0f;
   c->MasterAdapterOrdinal = 0;
   c->AdapterOrdinalInGroup = 0;
   c->NumberOfAdaptersInGroup = 1;

   c->DeclTypes = D3DDTCAPS_UBYTE4 | D3DDTCAPS_UBYTE4N | D3DDTCAPS_SHORT2N | D3DDTCAPS_SHORT4N |
                  D3DDTCAPS_USHORT2N | D3DDTCAPS_USHORT4N | D3DDTCAPS_UDEC3 | D3DDTCAPS_DEC3N |
                  D3DDTCAPS_FLOAT16_2 | D3DDTCAPS_FLOAT16_4;

   c->NumSimultaneousRTs = D3D9_MAX_RTS;
   c->StretchRectFilterCaps = D3DPTFILTERCAPS_MINFPOINT | D3DPTFILTERCAPS_MINFLINEAR |
                              D3DPTFILTERCAPS_MAGFPOINT | D3DPTFILTERCAPS_MAGFLINEAR;

   c->VS20Caps.Caps = D3DVS20CAPS_PREDICATION;
   c->VS20Caps.DynamicFlowControlDepth = D3DVS20_MAX_DYNAMICFLOWCONTROLDEPTH;
   c->VS20Caps.NumTemps = D3DVS20_MAX_NUMTEMPS;
   c->VS20Caps.StaticFlowControlDepth = D3DVS20_MAX_STATICFLOWCONTROLDEPTH;

   c->PS20Caps.Caps = D3DPS20CAPS_ARBITRARYSWIZZLE | D3DPS20CAPS_GRADIENTINSTRUCTIONS |
                      D3DPS20CAPS_PREDICATION | D3DPS20CAPS_NODEPENDENTREADLIMIT |
                      D3DPS20CAPS_NOTEXINSTRUCTIONLIMIT;
   c->PS20Caps.DynamicFlowControlDepth = D3DPS20_MAX_DYNAMICFLOWCONTROLDEPTH;
   c->PS20Caps.NumTemps = D3DPS20_MAX_NUMTEMPS;
   c->PS20Caps.StaticFlowControlDepth = D3DPS20_MAX_STATICFLOWCONTROLDEPTH;
   c->PS20Caps.NumInstructionSlots = D3DPS20_MAX_NUMINSTRUCTIONSLOTS;

   c->VertexTextureFilterCaps = D3DPTFILTERCAPS_MINFPOINT | D3DPTFILTERCAPS_MINFLINEAR |
                                D3DPTFILTERCAPS_MAGFPOINT | D3DPTFILTERCAPS_MAGFLINEAR;
   c->MaxVShaderInstructionsExecuted = 65535;
   c->MaxPShaderInstructionsExecuted = 65535;
   c->MaxVertexShader30InstructionSlots = 32768;
   c->MaxPixelShader30InstructionSlots = 32768;
}

static void
FillD3D8Caps(D3DCAPS8 *c8)
{
   D3DCAPS9 c9;
   FillD3D9Caps(&c9);
   memset(c8, 0, sizeof(*c8));
   /* D3DCAPS8 is a prefix of D3DCAPS9 up through PixelShader1xMaxValue,
    * capped to VS/PS 1.1 / 1.4. */
   memcpy(c8, &c9, sizeof(*c8));
   c8->VertexShaderVersion = D3DVS_VERSION(1, 1);
   c8->PixelShaderVersion = D3DPS_VERSION(1, 4);
   c8->MaxVertexShaderConst = 96;
}

static HRESULT APIENTRY
D3D9GetCaps(HANDLE hAdapter, CONST D3DDDIARG_GETCAPS *pData)
{
   D3D9Adapter *adapter = static_cast<D3D9Adapter *>(hAdapter);
   if (!adapter || !pData)
      return E_INVALIDARG;

   switch (pData->Type) {
   case D3DDDICAPS_DDRAW: {
      if (!pData->pData || pData->DataSize < sizeof(DDRAW_CAPS))
         return E_INVALIDARG;
      DDRAW_CAPS *dd = static_cast<DDRAW_CAPS *>(pData->pData);
      memset(dd, 0, sizeof(*dd));
      dd->Caps = DDRAW_CAPS_ZBLTS | DDRAW_CAPS_COLORKEY | DDRAW_CAPS_BLTDEPTHFILL;
      dd->Caps2 = DDRAW_CAPS2_FLIPINTERVAL | DDRAW_CAPS2_FLIPNOVSYNC | DDRAW_CAPS2_DYNAMICTEXTURES;
      dd->CKeyCaps = DDRAW_CKEYCAPS_SRCBLT;
      dd->FxCaps = DDRAW_FXCAPS_BLTMIRRORLEFTRIGHT | DDRAW_FXCAPS_BLTMIRRORUPDOWN;
      dd->MaxVideoPorts = 0;
      return S_OK;
   }
   case D3DDDICAPS_DDRAW_MODE_SPECIFIC: {
      if (!pData->pData || pData->DataSize < sizeof(DDRAW_MODE_SPECIFIC_CAPS))
         return E_INVALIDARG;
      DDRAW_MODE_SPECIFIC_CAPS *ms = static_cast<DDRAW_MODE_SPECIFIC_CAPS *>(pData->pData);
      UINT head = ms->Head;
      memset(ms, 0, sizeof(*ms));
      ms->Head = head;
      ms->Caps = MODE_CAPS_READSCANLINE;
      return S_OK;
   }
   case D3DDDICAPS_GETFORMATCOUNT: {
      if (!pData->pData || pData->DataSize < sizeof(UINT))
         return E_INVALIDARG;
      *static_cast<UINT *>(pData->pData) = (UINT)ARRAY_SIZE(g_formatOps);
      return S_OK;
   }
   case D3DDDICAPS_GETFORMATDATA: {
      if (!pData->pData || pData->DataSize < sizeof(g_formatOps))
         return E_INVALIDARG;
      memcpy(pData->pData, g_formatOps, sizeof(g_formatOps));
      return S_OK;
   }
   case D3DDDICAPS_GETMULTISAMPLEQUALITYLEVELS: {
      if (!pData->pData || pData->DataSize < sizeof(DDIMULTISAMPLEQUALITYLEVELSDATA))
         return E_INVALIDARG;
      auto *q = static_cast<DDIMULTISAMPLEQUALITYLEVELSDATA *>(pData->pData);
      const UINT ms = (UINT)q->MsType;
      if (ms <= 1 || ms == 2 || ms == 4)
         q->QualityLevels = 1;
      else
         q->QualityLevels = 0;
      return S_OK;
   }
   case D3DDDICAPS_GETD3DQUERYCOUNT: {
      if (!pData->pData || pData->DataSize < sizeof(UINT))
         return E_INVALIDARG;
      *static_cast<UINT *>(pData->pData) = (UINT)ARRAY_SIZE(g_queryTypes);
      return S_OK;
   }
   case D3DDDICAPS_GETD3DQUERYDATA: {
      if (!pData->pData || pData->DataSize < sizeof(g_queryTypes))
         return E_INVALIDARG;
      memcpy(pData->pData, g_queryTypes, sizeof(g_queryTypes));
      return S_OK;
   }
   case D3DDDICAPS_GETD3D9CAPS: {
      if (!pData->pData || pData->DataSize < sizeof(D3DCAPS9))
         return E_INVALIDARG;
      FillD3D9Caps(static_cast<D3DCAPS9 *>(pData->pData));
      return S_OK;
   }
   case D3DDDICAPS_GETD3D8CAPS: {
      if (!pData->pData || pData->DataSize < sizeof(D3DCAPS8))
         return E_INVALIDARG;
      FillD3D8Caps(static_cast<D3DCAPS8 *>(pData->pData));
      return S_OK;
   }
   case D3DDDICAPS_GETGAMMARAMPCAPS: {
      if (!pData->pData || pData->DataSize < sizeof(DDIGAMMACAPS))
         return E_INVALIDARG;
      static_cast<DDIGAMMACAPS *>(pData->pData)->GammaCaps = GAMMA_CAP_RGB256x3x16;
      return S_OK;
   }
   case D3DDDICAPS_GET_ARCHITECTURE_INFO: {
      if (!pData->pData || pData->DataSize < sizeof(D3DDDICAPS_ARCHITECTURE_INFO))
         return E_INVALIDARG;
      /* PowerVR BXM-4-64 is a Tile-Based Deferred Renderer (TBDR). */
      static_cast<D3DDDICAPS_ARCHITECTURE_INFO *>(pData->pData)->TileBasedDeferredRenderer = TRUE;
      return S_OK;
   }
   case D3DDDICAPS_GET_SHADER_MIN_PRECISION_SUPPORT: {
      if (!pData->pData || pData->DataSize < sizeof(D3DDDICAPS_SHADER_MIN_PRECISION_SUPPORT))
         return E_INVALIDARG;
      auto *mp = static_cast<D3DDDICAPS_SHADER_MIN_PRECISION_SUPPORT *>(pData->pData);
      mp->VertexShaderMinPrecision = 0;
      mp->PixelShaderMinPrecision = 0;
      return S_OK;
   }
   case D3DDDICAPS_GET_SIMPLE_INSTANCING_SUPPORT: {
      if (!pData->pData || pData->DataSize < sizeof(D3DDDICAPS_SIMPLE_INSTANCING_SUPPORT))
         return E_INVALIDARG;
      static_cast<D3DDDICAPS_SIMPLE_INSTANCING_SUPPORT *>(pData->pData)->SimpleInstancingSupported = TRUE;
      return S_OK;
   }
   case D3DDDICAPS_GETD3D3CAPS:
   case D3DDDICAPS_GETD3D5CAPS:
   case D3DDDICAPS_GETD3D6CAPS:
   case D3DDDICAPS_GETD3D7CAPS: {
      if (!pData->pData || pData->DataSize < sizeof(UINT))
         return E_INVALIDARG;
      memset(pData->pData, 0, pData->DataSize);
      /* ddraw.dll checks dwSize (first DWORD of D3DHAL_GLOBALDRIVERDATA /
       * D3DDEVICEDESC_V1) to decide whether to allocate the D3D3 caps block
       * before calling GetCaps a second time; leaving dwSize==0 causes
       * ddraw.dll to pass NULL on the second pass and dereference [NULL+0xb8]. */
      *static_cast<UINT *>(pData->pData) = pData->DataSize;
      return S_OK;
   }
   case D3DDDICAPS_GETDECODEGUIDCOUNT:
   case D3DDDICAPS_GETDECODEGUIDS:
   case D3DDDICAPS_GETDECODERTFORMATCOUNT:
   case D3DDDICAPS_GETDECODERTFORMATS:
   case D3DDDICAPS_GETDECODECOMPRESSEDBUFFERINFOCOUNT:
   case D3DDDICAPS_GETDECODECOMPRESSEDBUFFERINFO:
   case D3DDDICAPS_GETDECODECONFIGURATIONCOUNT:
   case D3DDDICAPS_GETDECODECONFIGURATIONS:
   case D3DDDICAPS_GETVIDEOPROCESSORDEVICEGUIDCOUNT:
   case D3DDDICAPS_GETVIDEOPROCESSORDEVICEGUIDS:
   case D3DDDICAPS_GETVIDEOPROCESSORRTFORMATCOUNT:
   case D3DDDICAPS_GETVIDEOPROCESSORRTFORMATS:
   case D3DDDICAPS_GETVIDEOPROCESSORRTSUBSTREAMFORMATCOUNT:
   case D3DDDICAPS_GETVIDEOPROCESSORRTSUBSTREAMFORMATS:
   case D3DDDICAPS_GETVIDEOPROCESSORCAPS:
   case D3DDDICAPS_GETPROCAMPRANGE:
      return D3D9VideoGetCaps(adapter, pData);
   case D3DDDICAPS_GETEXTENSIONGUIDCOUNT:
   case D3DDDICAPS_GET_MARKER_CAPS: {
      if (pData->pData && pData->DataSize >= sizeof(UINT))
         *static_cast<UINT *>(pData->pData) = 0;
      return S_OK;
   }
   case D3DDDICAPS_GET_MULTIPLANE_OVERLAY_CAPS: {
      if (pData->pData && pData->DataSize >= sizeof(D3DDDI_MULTIPLANE_OVERLAY_CAPS))
         memset(pData->pData, 0, sizeof(D3DDDI_MULTIPLANE_OVERLAY_CAPS));
      return S_OK;
   }
   default:
      return E_NOTIMPL;
   }
}

static HRESULT APIENTRY
D3D9CloseAdapter(HANDLE hAdapter)
{
   D3D9Adapter *adapter = static_cast<D3D9Adapter *>(hAdapter);
   if (!adapter)
      return S_OK;
   if (adapter->screen)
      SunxiReleaseSharedScreen(adapter->screen);
   delete adapter;
   return S_OK;
}

} /* anonymous namespace */

EXTERN_C HRESULT APIENTRY
OpenAdapter(D3DDDIARG_OPENADAPTER *pOpenData)
{
   if (!pOpenData || !pOpenData->pAdapterFuncs)
      return E_INVALIDARG;

   struct pipe_screen *screen = SunxiAcquireSharedScreen(SUNXI_SCREEN_D3D9);
   if (!screen) {
      DebugPrintf("SUNXI_D3D9[pid=%lu]: OpenAdapter FAILED: AcquireSharedScreen returned NULL\n",
                  GetCurrentProcessId());
      return E_OUTOFMEMORY;
   }

   D3D9Adapter *adapter = new D3D9Adapter();
   adapter->hRTAdapter = pOpenData->hAdapter;
   adapter->Interface = pOpenData->Interface;
   adapter->Version = pOpenData->Version;
   if (pOpenData->pAdapterCallbacks)
      adapter->callbacks = *pOpenData->pAdapterCallbacks;
   adapter->screen = screen;
   adapter->is_pvr_native = pvr_native_owns_screen(screen);

   /* DirectDraw (Interface < 9) allocates a Vista-sized D3DDDI_DEVICEFUNCS;
    * only advertise WDDM 2.0 to D3D9/D3D9Ex runtimes. */
   adapter->driver_version = (pOpenData->Interface >= 9)
      ? D3D_UMD_INTERFACE_VERSION_WDDM2_0
      : D3D_UMD_INTERFACE_VERSION_VISTA;

   pOpenData->hAdapter = adapter;
   pOpenData->pAdapterFuncs->pfnGetCaps = D3D9GetCaps;
   pOpenData->pAdapterFuncs->pfnCreateDevice = D3D9CreateDevice;
   pOpenData->pAdapterFuncs->pfnCloseAdapter = D3D9CloseAdapter;
   pOpenData->DriverVersion = adapter->driver_version;

   sunxi_trace_printf("SUNXI_D3D9[pid=%lu]: OpenAdapter iface=%u ver=0x%08x pvr=%d\n",
                      GetCurrentProcessId(), pOpenData->Interface, pOpenData->Version,
                      adapter->is_pvr_native ? 1 : 0);
   return S_OK;
}
