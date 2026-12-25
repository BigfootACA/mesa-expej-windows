/* SPDX-License-Identifier: MIT */

/*
 * D3D9Device.cpp --
 *    Native WDDM D3D9 / D3D9Ex / D3D8 / DirectDraw device implementation
 *    running directly on PowerVR Gallium (pvr_native_screen) + Sm3Nir.
 */

#include "D3D9Umd.h"
#include "Debug.h"
#include "sunxi_wddm_alloc_priv.h"
#include "util/sunxi_trace.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/box.h"
#include "util/u_math.h"
#include "util/u_pack_color.h"
#include "util/u_sampler.h"
#include "util/u_surface.h"
#include "util/format/u_format.h"
#include "util/format/u_format_s3tc.h"

/* D3DHAL_STATESET* operation values (d3dhal.h) */
#ifndef D3DHAL_STATESETBEGIN
#define D3DHAL_STATESETBEGIN    0
#define D3DHAL_STATESETEND      1
#define D3DHAL_STATESETDELETE   2
#define D3DHAL_STATESETEXECUTE  3
#define D3DHAL_STATESETCAPTURE  4
#define D3DHAL_STATESETCREATE   5
#endif

namespace {

static void D3D9UploadSysMemToPipe(D3D9Device *dev, D3D9Resource *r, UINT sub_only);

static uint64_t
D3D9NewShareToken(void)
{
   static volatile LONG s_seq = 0;
   static LONG s_base = 0;
   if (!s_base)
      s_base = (LONG)((GetTickCount() << 8) | 0x21u);
   const uint32_t lo = (uint32_t)(s_base + InterlockedIncrement(&s_seq));
   return ((uint64_t)GetCurrentProcessId() << 32) | (lo ? lo : 1u);
}

static inline float
U32AsFloat(UINT v)
{
   float f;
   memcpy(&f, &v, sizeof(f));
   return f;
}

static inline UINT
FloatAsU32(float f)
{
   UINT v;
   memcpy(&v, &f, sizeof(v));
   return v;
}

static inline void
D3DColorToFloat4(UINT c, float out[4])
{
   out[0] = ((c >> 16) & 0xffu) / 255.0f;
   out[1] = ((c >> 8)  & 0xffu) / 255.0f;
   out[2] = (c         & 0xffu) / 255.0f;
   out[3] = ((c >> 24) & 0xffu) / 255.0f;
}

static void
Mat4Identity(D3DMATRIX *m)
{
   memset(m, 0, sizeof(*m));
   m->_11 = m->_22 = m->_33 = m->_44 = 1.0f;
}

static void
Mat4Mul(D3DMATRIX *out, const D3DMATRIX *a, const D3DMATRIX *b)
{
   D3DMATRIX r;
   for (int i = 0; i < 4; i++) {
      for (int j = 0; j < 4; j++) {
         r.m[i][j] = a->m[i][0] * b->m[0][j] +
                     a->m[i][1] * b->m[1][j] +
                     a->m[i][2] * b->m[2][j] +
                     a->m[i][3] * b->m[3][j];
      }
   }
   *out = r;
}

/* Store transposed (so dot(v, row_j) computes row-vector v * M in shader). */
static void
Mat4StoreTransposed(float dst[4][4], const D3DMATRIX *src)
{
   for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
         dst[j][i] = src->m[i][j];
}

/* Compute inverse-transpose of upper 3x3 of M, stored transposed for dot(n, row). */
static void
Mat3InvTransposeStore(float dst[4][4], const D3DMATRIX *src)
{
   const float a00 = src->m[0][0], a01 = src->m[0][1], a02 = src->m[0][2];
   const float a10 = src->m[1][0], a11 = src->m[1][1], a12 = src->m[1][2];
   const float a20 = src->m[2][0], a21 = src->m[2][1], a22 = src->m[2][2];

   const float c00 =  (a11 * a22 - a12 * a21);
   const float c01 = -(a10 * a22 - a12 * a20);
   const float c02 =  (a10 * a21 - a11 * a20);
   const float c10 = -(a01 * a22 - a02 * a21);
   const float c11 =  (a00 * a22 - a02 * a20);
   const float c12 = -(a00 * a21 - a01 * a20);
   const float c20 =  (a01 * a12 - a02 * a11);
   const float c21 = -(a00 * a12 - a02 * a10);
   const float c22 =  (a00 * a11 - a01 * a10);

   const float det = a00 * c00 + a01 * c01 + a02 * c02;
   memset(dst, 0, 16 * sizeof(float));
   if (fabsf(det) < 1e-20f) {
      dst[0][0] = dst[1][1] = dst[2][2] = dst[3][3] = 1.0f;
      return;
   }
   const float inv = 1.0f / det;
   /* inv(M)^T has entry (i,j) = c_{ij} * inv; stored transposed -> dst[j][i] = c_{ij} * inv */
   dst[0][0] = c00 * inv; dst[1][0] = c01 * inv; dst[2][0] = c02 * inv;
   dst[0][1] = c10 * inv; dst[1][1] = c11 * inv; dst[2][1] = c12 * inv;
   dst[0][2] = c20 * inv; dst[1][2] = c21 * inv; dst[2][2] = c22 * inv;
   dst[3][3] = 1.0f;
}

static void
Vec3TransformPoint(float out[3], const D3DVECTOR &v, const D3DMATRIX &m)
{
   out[0] = v.x * m.m[0][0] + v.y * m.m[1][0] + v.z * m.m[2][0] + m.m[3][0];
   out[1] = v.x * m.m[0][1] + v.y * m.m[1][1] + v.z * m.m[2][1] + m.m[3][1];
   out[2] = v.x * m.m[0][2] + v.y * m.m[1][2] + v.z * m.m[2][2] + m.m[3][2];
}

static void
Vec3TransformNormal(float out[3], const D3DVECTOR &v, const D3DMATRIX &m)
{
   float x = v.x * m.m[0][0] + v.y * m.m[1][0] + v.z * m.m[2][0];
   float y = v.x * m.m[0][1] + v.y * m.m[1][1] + v.z * m.m[2][1];
   float z = v.x * m.m[0][2] + v.y * m.m[1][2] + v.z * m.m[2][2];
   float len = sqrtf(x * x + y * y + z * z);
   if (len > 1e-10f) {
      x /= len; y /= len; z /= len;
   }
   out[0] = x; out[1] = y; out[2] = z;
}

static enum pipe_compare_func
D3DCmpToPipe(UINT func)
{
   switch (func) {
   case D3DCMP_NEVER:        return PIPE_FUNC_NEVER;
   case D3DCMP_LESS:         return PIPE_FUNC_LESS;
   case D3DCMP_EQUAL:        return PIPE_FUNC_EQUAL;
   case D3DCMP_LESSEQUAL:    return PIPE_FUNC_LEQUAL;
   case D3DCMP_GREATER:      return PIPE_FUNC_GREATER;
   case D3DCMP_NOTEQUAL:     return PIPE_FUNC_NOTEQUAL;
   case D3DCMP_GREATEREQUAL: return PIPE_FUNC_GEQUAL;
   case D3DCMP_ALWAYS:
   default:                  return PIPE_FUNC_ALWAYS;
   }
}

static enum pipe_stencil_op
D3DStencilOpToPipe(UINT op)
{
   switch (op) {
   case D3DSTENCILOP_KEEP:    return PIPE_STENCIL_OP_KEEP;
   case D3DSTENCILOP_ZERO:    return PIPE_STENCIL_OP_ZERO;
   case D3DSTENCILOP_REPLACE: return PIPE_STENCIL_OP_REPLACE;
   case D3DSTENCILOP_INCRSAT: return PIPE_STENCIL_OP_INCR;
   case D3DSTENCILOP_DECRSAT: return PIPE_STENCIL_OP_DECR;
   case D3DSTENCILOP_INVERT:  return PIPE_STENCIL_OP_INVERT;
   case D3DSTENCILOP_INCR:    return PIPE_STENCIL_OP_INCR_WRAP;
   case D3DSTENCILOP_DECR:    return PIPE_STENCIL_OP_DECR_WRAP;
   default:                   return PIPE_STENCIL_OP_KEEP;
   }
}

static enum pipe_blendfactor
D3DBlendFactorToPipe(UINT f, bool alpha)
{
   switch (f) {
   case D3DBLEND_ZERO:            return PIPE_BLENDFACTOR_ZERO;
   case D3DBLEND_ONE:             return PIPE_BLENDFACTOR_ONE;
   case D3DBLEND_SRCCOLOR:        return alpha ? PIPE_BLENDFACTOR_SRC_ALPHA : PIPE_BLENDFACTOR_SRC_COLOR;
   case D3DBLEND_INVSRCCOLOR:     return alpha ? PIPE_BLENDFACTOR_INV_SRC_ALPHA : PIPE_BLENDFACTOR_INV_SRC_COLOR;
   case D3DBLEND_SRCALPHA:        return PIPE_BLENDFACTOR_SRC_ALPHA;
   case D3DBLEND_INVSRCALPHA:     return PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   case D3DBLEND_DESTALPHA:       return PIPE_BLENDFACTOR_DST_ALPHA;
   case D3DBLEND_INVDESTALPHA:    return PIPE_BLENDFACTOR_INV_DST_ALPHA;
   case D3DBLEND_DESTCOLOR:       return alpha ? PIPE_BLENDFACTOR_DST_ALPHA : PIPE_BLENDFACTOR_DST_COLOR;
   case D3DBLEND_INVDESTCOLOR:    return alpha ? PIPE_BLENDFACTOR_INV_DST_ALPHA : PIPE_BLENDFACTOR_INV_DST_COLOR;
   case D3DBLEND_SRCALPHASAT:     return PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE;
   case D3DBLEND_BOTHSRCALPHA:    return PIPE_BLENDFACTOR_SRC_ALPHA;
   case D3DBLEND_BOTHINVSRCALPHA: return PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   case D3DBLEND_BLENDFACTOR:     return alpha ? PIPE_BLENDFACTOR_CONST_ALPHA : PIPE_BLENDFACTOR_CONST_COLOR;
   case D3DBLEND_INVBLENDFACTOR:  return alpha ? PIPE_BLENDFACTOR_INV_CONST_ALPHA : PIPE_BLENDFACTOR_INV_CONST_COLOR;
   case D3DBLEND_SRCCOLOR2:       return alpha ? PIPE_BLENDFACTOR_SRC1_ALPHA : PIPE_BLENDFACTOR_SRC1_COLOR;
   case D3DBLEND_INVSRCCOLOR2:    return alpha ? PIPE_BLENDFACTOR_INV_SRC1_ALPHA : PIPE_BLENDFACTOR_INV_SRC1_COLOR;
   default:                       return PIPE_BLENDFACTOR_ONE;
   }
}

static enum pipe_blend_func
D3DBlendOpToPipe(UINT op)
{
   switch (op) {
   case D3DBLENDOP_ADD:         return PIPE_BLEND_ADD;
   case D3DBLENDOP_SUBTRACT:    return PIPE_BLEND_SUBTRACT;
   case D3DBLENDOP_REVSUBTRACT: return PIPE_BLEND_REVERSE_SUBTRACT;
   case D3DBLENDOP_MIN:         return PIPE_BLEND_MIN;
   case D3DBLENDOP_MAX:         return PIPE_BLEND_MAX;
   default:                     return PIPE_BLEND_ADD;
   }
}

static enum pipe_tex_wrap
D3DAddressToPipe(UINT a)
{
   switch (a) {
   case D3DTADDRESS_WRAP:       return PIPE_TEX_WRAP_REPEAT;
   case D3DTADDRESS_MIRROR:     return PIPE_TEX_WRAP_MIRROR_REPEAT;
   case D3DTADDRESS_CLAMP:      return PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   case D3DTADDRESS_BORDER:     return PIPE_TEX_WRAP_CLAMP_TO_BORDER;
   case D3DTADDRESS_MIRRORONCE: return PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE;
   default:                     return PIPE_TEX_WRAP_REPEAT;
   }
}

static enum pipe_format
D3DDeclTypeToPipe(UCHAR t)
{
   switch (t) {
   case D3DDECLTYPE_FLOAT1:    return PIPE_FORMAT_R32_FLOAT;
   case D3DDECLTYPE_FLOAT2:    return PIPE_FORMAT_R32G32_FLOAT;
   case D3DDECLTYPE_FLOAT3:    return PIPE_FORMAT_R32G32B32_FLOAT;
   case D3DDECLTYPE_FLOAT4:    return PIPE_FORMAT_R32G32B32A32_FLOAT;
   case D3DDECLTYPE_D3DCOLOR:  return PIPE_FORMAT_B8G8R8A8_UNORM;
   case D3DDECLTYPE_UBYTE4:    return PIPE_FORMAT_R8G8B8A8_USCALED;
   case D3DDECLTYPE_SHORT2:    return PIPE_FORMAT_R16G16_SSCALED;
   case D3DDECLTYPE_SHORT4:    return PIPE_FORMAT_R16G16B16A16_SSCALED;
   case D3DDECLTYPE_UBYTE4N:   return PIPE_FORMAT_R8G8B8A8_UNORM;
   case D3DDECLTYPE_SHORT2N:   return PIPE_FORMAT_R16G16_SNORM;
   case D3DDECLTYPE_SHORT4N:   return PIPE_FORMAT_R16G16B16A16_SNORM;
   case D3DDECLTYPE_USHORT2N:  return PIPE_FORMAT_R16G16_UNORM;
   case D3DDECLTYPE_USHORT4N:  return PIPE_FORMAT_R16G16B16A16_UNORM;
   case D3DDECLTYPE_UDEC3:     return PIPE_FORMAT_R10G10B10X2_USCALED;
   case D3DDECLTYPE_DEC3N:     return PIPE_FORMAT_R10G10B10X2_SNORM;
   case D3DDECLTYPE_FLOAT16_2: return PIPE_FORMAT_R16G16_FLOAT;
   case D3DDECLTYPE_FLOAT16_4: return PIPE_FORMAT_R16G16B16A16_FLOAT;
   default:                    return PIPE_FORMAT_R32G32B32A32_FLOAT;
   }
}

static UINT
PrimVertexCount(D3DPRIMITIVETYPE pt, UINT prim_count)
{
   switch (pt) {
   case D3DPT_POINTLIST:     return prim_count;
   case D3DPT_LINELIST:      return prim_count * 2;
   case D3DPT_LINESTRIP:     return prim_count + 1;
   case D3DPT_TRIANGLELIST:  return prim_count * 3;
   case D3DPT_TRIANGLESTRIP: return prim_count + 2;
   case D3DPT_TRIANGLEFAN:   return prim_count + 2;
   default:                  return 0;
   }
}

static enum mesa_prim
D3DPrimToPipe(D3DPRIMITIVETYPE pt)
{
   switch (pt) {
   case D3DPT_POINTLIST:     return MESA_PRIM_POINTS;
   case D3DPT_LINELIST:      return MESA_PRIM_LINES;
   case D3DPT_LINESTRIP:     return MESA_PRIM_LINE_STRIP;
   case D3DPT_TRIANGLELIST:  return MESA_PRIM_TRIANGLES;
   case D3DPT_TRIANGLESTRIP: return MESA_PRIM_TRIANGLE_STRIP;
   case D3DPT_TRIANGLEFAN:   return MESA_PRIM_TRIANGLES; /* converted */
   default:                  return MESA_PRIM_TRIANGLES;
   }
}

/* ======================================================================== */
/* WDDM Residency & Share Escape Helpers                                    */
/* ======================================================================== */

static void
D3D9MakeResident(D3D9Device *dev, D3DKMT_HANDLE hAlloc)
{
   if (!dev || !hAlloc || !dev->callbacks.pfnMakeResidentCb || !dev->hPagingQueue)
      return;
   D3DDDI_MAKERESIDENT mr;
   memset(&mr, 0, sizeof(mr));
   mr.hPagingQueue = dev->hPagingQueue;
   mr.NumAllocations = 1;
   mr.AllocationList = &hAlloc;
   HRESULT hr = dev->callbacks.pfnMakeResidentCb(dev->hRTDevice, &mr);
   if (hr == E_PENDING && dev->callbacks.pfnWaitForSynchronizationObjectFromCpuCb &&
       dev->hPagingSyncObject) {
      D3DDDICB_WAITFORSYNCHRONIZATIONOBJECTFROMCPU w;
      memset(&w, 0, sizeof(w));
      w.ObjectCount = 1;
      w.ObjectHandleArray = &dev->hPagingSyncObject;
      w.FenceValueArray = &mr.PagingFenceValue;
      dev->callbacks.pfnWaitForSynchronizationObjectFromCpuCb(dev->hRTDevice, &w);
   }
}

static HRESULT
D3D9ShareEscape(D3D9Device *dev, uint32_t op, uint64_t token,
                const void *ptr, uint32_t pitch, uint32_t row_bytes, uint32_t height,
                uint32_t *out_reply)
{
   if (out_reply)
      *out_reply = 0;
   if (!dev || !dev->callbacks.pfnEscapeCb || !dev->adapter || !dev->adapter->hRTAdapter || !token)
      return E_NOTIMPL;

   SUNXI_WDDM_SHARE_ESC esc;
   memset(&esc, 0, sizeof(esc));
   esc.magic = SUNXI_WDDM_SHARE_ESC_MAGIC;
   esc.version = SUNXI_WDDM_SHARE_ESC_VERSION;
   esc.op = op;
   esc.payload_bytes = (uint32_t)(sizeof(esc) - 6u * sizeof(uint32_t));
   esc.share_token = token;
   esc.user_ptr = (uint64_t)(uintptr_t)ptr;
   esc.pitch = pitch;
   esc.height = height;
   esc.row_bytes = row_bytes;

   D3DDDICB_ESCAPE cb;
   memset(&cb, 0, sizeof(cb));
   cb.hDevice = dev->hRTDevice;
   cb.pPrivateDriverData = &esc;
   cb.PrivateDriverDataSize = sizeof(esc);
   HRESULT hr = dev->callbacks.pfnEscapeCb(dev->adapter->hRTAdapter, &cb);
   if (SUCCEEDED(hr) && out_reply)
      *out_reply = esc.reserved;
   return hr;
}

extern "C" struct pipe_resource *pvr_native_gpu_target_import(struct pipe_screen *screen,
                                                              const struct pipe_resource *templ, uint64_t token,
                                                              unsigned stride);
extern "C" bool pvr_native_gpu_target_copy(struct pipe_context *ctx, struct pipe_resource *resource, unsigned dst_x, unsigned dst_y,
                                           struct pipe_resource *target, uint64_t *seq);

extern "C" bool pvr_native_share_rotate(struct pipe_context *ctx, struct pipe_resource *resource);

/* GPU-written presents, as SunxiGpuDstAcquire (Resource.cpp): import the OS surface r was last presented to. */
static void
D3D9GpuDstAcquire(D3D9Device *dev, D3D9Resource *r)
{
   pipe_resource_reference(&r->gpu_dst, NULL);
   r->gpu_dst_id = 0;
   if (r->gpu_dst_fail >= 4)
      return;
   SUNXI_WDDM_SHARE_ESC esc;
   memset(&esc, 0, sizeof(esc));
   esc.magic = SUNXI_WDDM_SHARE_ESC_MAGIC;
   esc.version = SUNXI_WDDM_SHARE_ESC_VERSION;
   esc.op = SUNXI_WDDM_SHARE_ESC_GPUDST;
   esc.payload_bytes = (uint32_t)(sizeof(esc) - 6u * sizeof(uint32_t));
   esc.share_token = r->share_token;
   D3DDDICB_ESCAPE cb;
   memset(&cb, 0, sizeof(cb));
   cb.hDevice = dev->hRTDevice;
   cb.pPrivateDriverData = &esc;
   cb.PrivateDriverDataSize = sizeof(esc);
   const HRESULT hr = dev->callbacks.pfnEscapeCb(dev->adapter->hRTAdapter, &cb);
   const uint32_t dx = esc.reserved & 0xFFFFu, dy = esc.reserved >> 16, dw = esc.row_bytes / 4u;
   if (SUCCEEDED(hr) && !esc.status && esc.user_ptr && esc.generation &&
       (uint64_t)dx + r->res->width0 <= dw && (uint64_t)dy + r->res->height0 <= esc.height) {
      struct pipe_resource templ;
      memset(&templ, 0, sizeof(templ));
      templ.target = PIPE_TEXTURE_2D;
      templ.format = esc.payload_bytes == (uint32_t)D3DDDIFMT_X8R8G8B8 ? PIPE_FORMAT_B8G8R8X8_UNORM :
                                                                          PIPE_FORMAT_B8G8R8A8_UNORM;
      templ.width0 = dw;
      templ.height0 = esc.height;
      templ.depth0 = 1;
      templ.array_size = 1;
      templ.bind = PIPE_BIND_RENDER_TARGET;
      templ.usage = PIPE_USAGE_DEFAULT;
      r->gpu_dst = pvr_native_gpu_target_import(dev->pipe->screen, &templ, esc.user_ptr, esc.pitch);
   }
   if (!r->gpu_dst) {
      r->gpu_dst_fail++;
      return;
   }
   r->gpu_dst_id = esc.generation;
   r->gpu_dst_fail = 0;
   r->gpu_dst_x = dx;
   r->gpu_dst_y = dy;
}

/* Publish/sync a D3D9 surface to KMD before pfnPresentCb (zero-copy BO or share store). */
static void
D3D9SyncResourceToWddm(D3D9Device *dev, D3D9Resource *r)
{
   if (!dev || !r || !r->res || !r->share_token)
      return;

   if (r->zc_exported) {
      uint64_t seq = 0;
      bool flushed = pvr_native_share_flush(dev->pipe, r->res, r->share_token, &seq);
      if (!flushed) {
         if (pvr_native_share_export(dev->pipe, r->res, r->share_token) &&
             pvr_native_share_present(dev->pipe, r->res)) {
            uint32_t reply = 0;
            D3D9ShareEscape(dev, SUNXI_WDDM_SHARE_ESC_QUERY, r->share_token, NULL, 0, 0, 0, &reply);
            return;
         }
      } else {
         /* The GPU puts the frame into the OS surface after drawing it; the
          * kernel driver then only waits for that (pitch 2, no copy). */
         uint64_t copy_seq = 0;
         const bool gpu_wrote = r->gpu_dst &&
            pvr_native_gpu_target_copy(dev->pipe, r->res, r->gpu_dst_x, r->gpu_dst_y, r->gpu_dst, &copy_seq);
         if (r->gpu_dst && !gpu_wrote) {
            pipe_resource_reference(&r->gpu_dst, NULL);
            r->gpu_dst_id = 0;
            r->gpu_dst_fail = 4;
         }
         /* The kernel driver copies the frame later: the next one goes into the other pages of this buffer, once
          * their own copy is done (as SunxiZeroCopyBltPresent). Without a second set of pages the GPU is waited
          * for here and the present copies at once. */
         bool piped = true;
         if (!gpu_wrote) {
            D3D9ShareEscape(dev, SUNXI_WDDM_SHARE_ESC_WAITCOPY, r->share_token, NULL, 0, 0, 0, NULL);
            piped = pvr_native_share_rotate(dev->pipe, r->res);
            if (!piped)
               pvr_native_share_present(dev->pipe, r->res);
         }
         uint32_t reply = 0;
         const HRESULT hr = D3D9ShareEscape(dev, SUNXI_WDDM_SHARE_ESC_QUERY, r->share_token,
                                            piped ? (const void *)(uintptr_t)(gpu_wrote ? copy_seq : seq) : NULL,
                                            gpu_wrote ? 2u : piped ? 1u : 0u, 0, gpu_wrote ? r->gpu_dst_id : 0u, &reply);
         /* A target to write from the next frame on (new, moved or gone). */
         if (SUCCEEDED(hr) && piped && (reply & SUNXI_WDDM_SHARE_REPLY_GPU_DST))
            D3D9GpuDstAcquire(dev, r);
         return;
      }
   }

   /* Fallback: read back pixels and publish to KMD share store (used by KMD WddmPresent). */
   struct pipe_box box;
   u_box_2d(0, 0, r->width, r->height, &box);
   struct pipe_transfer *xfer = nullptr;
   const uint8_t *map = (const uint8_t *)dev->pipe->texture_map(
      dev->pipe, r->res, 0, PIPE_MAP_READ, &box, &xfer);
   if (map && xfer) {
      const uint32_t row_bytes = r->width * D3D9FormatBpp(r->d3d_format);
      D3D9ShareEscape(dev, SUNXI_WDDM_SHARE_ESC_WRITE, r->share_token,
                      map, xfer->stride, row_bytes, r->height, nullptr);
      pipe_texture_unmap(dev->pipe, xfer);
   }
}

static void
D3D9InitDefaultState(D3D9Device *dev)
{
   memset(dev->rs, 0, sizeof(dev->rs));
   dev->rs[D3DDDIRS_ZENABLE]                  = D3DZB_FALSE;
   dev->rs[D3DDDIRS_FILLMODE]                 = D3DFILL_SOLID;
   dev->rs[D3DDDIRS_SHADEMODE]                = D3DSHADE_GOURAUD;
   dev->rs[D3DDDIRS_ZWRITEENABLE]             = TRUE;
   dev->rs[D3DDDIRS_ALPHATESTENABLE]          = FALSE;
   dev->rs[D3DDDIRS_LASTPIXEL]                = TRUE;
   dev->rs[D3DDDIRS_SRCBLEND]                 = D3DBLEND_ONE;
   dev->rs[D3DDDIRS_DESTBLEND]                = D3DBLEND_ZERO;
   dev->rs[D3DDDIRS_CULLMODE]                 = D3DCULL_CCW;
   dev->rs[D3DDDIRS_ZFUNC]                    = D3DCMP_LESSEQUAL;
   dev->rs[D3DDDIRS_ALPHAREF]                 = 0;
   dev->rs[D3DDDIRS_ALPHAFUNC]                = D3DCMP_ALWAYS;
   dev->rs[D3DDDIRS_DITHERENABLE]             = FALSE;
   dev->rs[D3DDDIRS_ALPHABLENDENABLE]         = FALSE;
   dev->rs[D3DDDIRS_FOGENABLE]                = FALSE;
   dev->rs[D3DDDIRS_SPECULARENABLE]           = FALSE;
   dev->rs[D3DDDIRS_FOGCOLOR]                 = 0;
   dev->rs[D3DDDIRS_FOGTABLEMODE]             = D3DFOG_NONE;
   dev->rs[D3DDDIRS_FOGSTART]                 = FloatAsU32(0.0f);
   dev->rs[D3DDDIRS_FOGEND]                   = FloatAsU32(1.0f);
   dev->rs[D3DDDIRS_FOGDENSITY]               = FloatAsU32(1.0f);
   dev->rs[D3DDDIRS_STENCILENABLE]            = FALSE;
   dev->rs[D3DDDIRS_STENCILFAIL]              = D3DSTENCILOP_KEEP;
   dev->rs[D3DDDIRS_STENCILZFAIL]             = D3DSTENCILOP_KEEP;
   dev->rs[D3DDDIRS_STENCILPASS]              = D3DSTENCILOP_KEEP;
   dev->rs[D3DDDIRS_STENCILFUNC]              = D3DCMP_ALWAYS;
   dev->rs[D3DDDIRS_STENCILREF]               = 0;
   dev->rs[D3DDDIRS_STENCILMASK]              = 0xFFFFFFFFu;
   dev->rs[D3DDDIRS_STENCILWRITEMASK]         = 0xFFFFFFFFu;
   dev->rs[D3DDDIRS_TEXTUREFACTOR]            = 0xFFFFFFFFu;
   dev->rs[D3DDDIRS_CLIPPING]                 = TRUE;
   dev->rs[D3DDDIRS_LIGHTING]                 = TRUE;
   dev->rs[D3DDDIRS_AMBIENT]                  = 0;
   dev->rs[D3DDDIRS_FOGVERTEXMODE]            = D3DFOG_NONE;
   dev->rs[D3DDDIRS_COLORVERTEX]              = TRUE;
   dev->rs[D3DDDIRS_LOCALVIEWER]              = TRUE;
   dev->rs[D3DDDIRS_NORMALIZENORMALS]         = FALSE;
   dev->rs[D3DDDIRS_DIFFUSEMATERIALSOURCE]    = D3DMCS_COLOR1;
   dev->rs[D3DDDIRS_SPECULARMATERIALSOURCE]   = D3DMCS_COLOR2;
   dev->rs[D3DDDIRS_AMBIENTMATERIALSOURCE]    = D3DMCS_MATERIAL;
   dev->rs[D3DDDIRS_EMISSIVEMATERIALSOURCE]   = D3DMCS_MATERIAL;
   dev->rs[D3DDDIRS_CLIPPLANEENABLE]          = 0;
   dev->rs[D3DDDIRS_POINTSIZE]                = FloatAsU32(1.0f);
   dev->rs[D3DDDIRS_POINTSIZE_MIN]            = FloatAsU32(1.0f);
   dev->rs[D3DDDIRS_POINTSIZE_MAX]            = FloatAsU32(64.0f);
   dev->rs[D3DDDIRS_COLORWRITEENABLE]         = 0xFu;
   dev->rs[D3DDDIRS_COLORWRITEENABLE1]        = 0xFu;
   dev->rs[D3DDDIRS_COLORWRITEENABLE2]        = 0xFu;
   dev->rs[D3DDDIRS_COLORWRITEENABLE3]        = 0xFu;
   dev->rs[D3DDDIRS_BLENDOP]                  = D3DBLENDOP_ADD;
   dev->rs[D3DDDIRS_SCISSORTESTENABLE]        = FALSE;
   dev->rs[D3DDDIRS_TWOSIDEDSTENCILMODE]      = FALSE;
   dev->rs[D3DDDIRS_CCW_STENCILFAIL]          = D3DSTENCILOP_KEEP;
   dev->rs[D3DDDIRS_CCW_STENCILZFAIL]         = D3DSTENCILOP_KEEP;
   dev->rs[D3DDDIRS_CCW_STENCILPASS]          = D3DSTENCILOP_KEEP;
   dev->rs[D3DDDIRS_CCW_STENCILFUNC]          = D3DCMP_ALWAYS;
   dev->rs[D3DDDIRS_BLENDFACTOR]              = 0xFFFFFFFFu;
   dev->rs[D3DDDIRS_SRGBWRITEENABLE]          = FALSE;
   dev->rs[D3DDDIRS_SEPARATEALPHABLENDENABLE] = FALSE;
   dev->rs[D3DDDIRS_SRCBLENDALPHA]            = D3DBLEND_ONE;
   dev->rs[D3DDDIRS_DESTBLENDALPHA]           = D3DBLEND_ZERO;
   dev->rs[D3DDDIRS_BLENDOPALPHA]             = D3DBLENDOP_ADD;

   for (UINT i = 0; i < D3D9_MAX_TEXTURES; i++) {
      D3D9StageState &s = dev->stages[i];
      memset(&s, 0, sizeof(s));
      s.color_op = (i == 0) ? D3DTOP_MODULATE : D3DTOP_DISABLE;
      s.color_arg0 = D3DTA_CURRENT;
      s.color_arg1 = D3DTA_TEXTURE;
      s.color_arg2 = D3DTA_CURRENT;
      s.alpha_op = (i == 0) ? D3DTOP_SELECTARG1 : D3DTOP_DISABLE;
      s.alpha_arg0 = D3DTA_CURRENT;
      s.alpha_arg1 = D3DTA_TEXTURE;
      s.alpha_arg2 = D3DTA_CURRENT;
      s.texcoord_index = i;
      s.tex_transform_flags = D3DTTFF_DISABLE;
      s.result_arg = D3DTA_CURRENT;
      s.addr_u = D3DTADDRESS_WRAP;
      s.addr_v = D3DTADDRESS_WRAP;
      s.addr_w = D3DTADDRESS_WRAP;
      s.mag_filter = D3DTEXF_POINT;
      s.min_filter = D3DTEXF_POINT;
      s.mip_filter = D3DTEXF_NONE;
      s.max_anisotropy = 1;
   }

   Mat4Identity(&dev->world);
   Mat4Identity(&dev->view);
   Mat4Identity(&dev->proj);
   for (UINT i = 0; i < D3D9_MAX_STAGES; i++)
      Mat4Identity(&dev->tex_mat[i]);

   memset(&dev->material, 0, sizeof(dev->material));
   dev->material.Diffuse = {1.0f, 1.0f, 1.0f, 1.0f};
   dev->material.Ambient = {1.0f, 1.0f, 1.0f, 1.0f};

   dev->zrange.MinZ = 0.0f;
   dev->zrange.MaxZ = 1.0f;

   dev->fb_dirty = true;
   dev->blend_dirty = true;
   dev->dsa_dirty = true;
   dev->rast_dirty = true;
   dev->vp_dirty = true;
   dev->scissor_dirty = true;
   dev->samplers_dirty = true;
   dev->textures_dirty = true;
   dev->vs_const_dirty = true;
   dev->ps_const_dirty = true;
   dev->ffp_dirty = true;
}

static void *
CreateEmptyShaderNir(struct pipe_context *pipe, mesa_shader_stage stage)
{
   struct pipe_screen *screen = pipe->screen;
   const nir_shader_compiler_options *opts = screen->nir_options[stage];
   nir_builder b = nir_builder_init_simple_shader(stage, opts, "d3d9_empty");
   nir_shader *nir = b.shader;
   if (stage == MESA_SHADER_VERTEX) {
      nir_variable *pos = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      pos->data.location = VARYING_SLOT_POS;
      pos->data.driver_location = VARYING_SLOT_POS;
      nir_store_var(&b, pos, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);
   } else {
      nir_variable *col = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "out_0");
      col->data.location = FRAG_RESULT_DATA0;
      col->data.driver_location = 0;
      nir_store_var(&b, col, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);
      nir->info.fs.untyped_color_outputs = true;
   }
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.separate_shader = true;

   struct pipe_shader_state state;
   memset(&state, 0, sizeof(state));
   state.type = PIPE_SHADER_IR_NIR;
   state.ir.nir = nir;
   return (stage == MESA_SHADER_VERTEX) ? pipe->create_vs_state(pipe, &state)
                                        : pipe->create_fs_state(pipe, &state);
}

static void
SubresToLevelLayer(const D3D9Resource *r, UINT subres, unsigned *level, unsigned *layer)
{
   const UINT mips = r->mip_levels ? r->mip_levels : 1;
   if (r->is_cube) {
      *layer = subres / mips;
      *level = subres % mips;
   } else {
      *layer = 0;
      *level = subres < mips ? subres : 0;
   }
}

/* ======================================================================== */
/* Pipeline State Sync Before Draw                                          */
/* ======================================================================== */

static void
SyncFramebuffer(D3D9Device *dev)
{
   if (!dev->fb_dirty)
      return;
   dev->fb_dirty = false;

   struct pipe_framebuffer_state fb;
   memset(&fb, 0, sizeof(fb));

   unsigned max_w = 0, max_h = 0;
   unsigned nr_cbufs = 0;
   const bool srgb_write = dev->rs[D3DDDIRS_SRGBWRITEENABLE] != 0;

   for (unsigned i = 0; i < D3D9_MAX_RTS; i++) {
      D3D9Resource *rt = dev->rts[i];
      if (!rt || !rt->res)
         continue;
      unsigned level = 0, layer = 0;
      SubresToLevelLayer(rt, dev->rt_subres[i], &level, &layer);
      struct pipe_surface *surf = &fb.cbufs[i];
      memset(surf, 0, sizeof(*surf));
      pipe_resource_reference(&surf->texture, rt->res);
      surf->format = srgb_write ? D3D9FormatToPipe(rt->d3d_format, true) : rt->res->format;
      if (surf->format == PIPE_FORMAT_NONE)
         surf->format = rt->res->format;
      surf->level = level;
      surf->first_layer = layer;
      surf->last_layer = layer;
      max_w = MAX2(max_w, u_minify(rt->res->width0, level));
      max_h = MAX2(max_h, u_minify(rt->res->height0, level));
      nr_cbufs = i + 1;
   }
   fb.nr_cbufs = nr_cbufs;

   if (dev->ds && dev->ds->res) {
      unsigned level = 0, layer = 0;
      SubresToLevelLayer(dev->ds, dev->ds_subres, &level, &layer);
      const unsigned dsw = u_minify(dev->ds->res->width0, level);
      const unsigned dsh = u_minify(dev->ds->res->height0, level);
      const bool ds_used = (dev->rs[D3DDDIRS_ZENABLE] != D3DZB_FALSE) ||
                           (dev->rs[D3DDDIRS_STENCILENABLE] != 0);
      if (nr_cbufs == 0 || (dsw == max_w && dsh == max_h) || ds_used) {
         struct pipe_surface *zs = &fb.zsbuf;
         memset(zs, 0, sizeof(*zs));
         pipe_resource_reference(&zs->texture, dev->ds->res);
         zs->format = dev->ds->res->format;
         zs->level = level;
         zs->first_layer = layer;
         zs->last_layer = layer;
         if (!max_w) max_w = dsw;
         if (!max_h) max_h = dsh;
      }
   }

   fb.width = max_w;
   fb.height = max_h;
   cso_set_framebuffer(dev->cso, &fb);
   for (unsigned i = 0; i < fb.nr_cbufs; i++)
      pipe_resource_reference(&fb.cbufs[i].texture, NULL);
   pipe_resource_reference(&fb.zsbuf.texture, NULL);
}

static void
SyncBlend(D3D9Device *dev)
{
   if (!dev->blend_dirty)
      return;
   dev->blend_dirty = false;

   struct pipe_blend_state bs;
   memset(&bs, 0, sizeof(bs));
   bs.dither = dev->rs[D3DDDIRS_DITHERENABLE] != 0;
   bs.independent_blend_enable = 1;

   const bool enable = dev->rs[D3DDDIRS_ALPHABLENDENABLE] != 0;
   const bool sep = dev->rs[D3DDDIRS_SEPARATEALPHABLENDENABLE] != 0;
   const UINT src_b = dev->rs[D3DDDIRS_SRCBLEND];
   UINT dst_b = dev->rs[D3DDDIRS_DESTBLEND];
   if (src_b == D3DBLEND_BOTHSRCALPHA)
      dst_b = D3DBLEND_INVSRCALPHA;
   else if (src_b == D3DBLEND_BOTHINVSRCALPHA)
      dst_b = D3DBLEND_SRCALPHA;

   const UINT wmasks[D3D9_MAX_RTS] = {
      dev->rs[D3DDDIRS_COLORWRITEENABLE]  & 0xFu,
      dev->rs[D3DDDIRS_COLORWRITEENABLE1] & 0xFu,
      dev->rs[D3DDDIRS_COLORWRITEENABLE2] & 0xFu,
      dev->rs[D3DDDIRS_COLORWRITEENABLE3] & 0xFu,
   };

   for (unsigned i = 0; i < D3D9_MAX_RTS; i++) {
      bs.rt[i].blend_enable = enable ? 1 : 0;
      bs.rt[i].rgb_func = D3DBlendOpToPipe(dev->rs[D3DDDIRS_BLENDOP]);
      bs.rt[i].rgb_src_factor = D3DBlendFactorToPipe(src_b, false);
      bs.rt[i].rgb_dst_factor = D3DBlendFactorToPipe(dst_b, false);
      if (sep) {
         bs.rt[i].alpha_func = D3DBlendOpToPipe(dev->rs[D3DDDIRS_BLENDOPALPHA]);
         bs.rt[i].alpha_src_factor = D3DBlendFactorToPipe(dev->rs[D3DDDIRS_SRCBLENDALPHA], true);
         bs.rt[i].alpha_dst_factor = D3DBlendFactorToPipe(dev->rs[D3DDDIRS_DESTBLENDALPHA], true);
      } else {
         bs.rt[i].alpha_func = bs.rt[i].rgb_func;
         bs.rt[i].alpha_src_factor = D3DBlendFactorToPipe(src_b, true);
         bs.rt[i].alpha_dst_factor = D3DBlendFactorToPipe(dst_b, true);
      }
      bs.rt[i].colormask = wmasks[i];
   }
   cso_set_blend(dev->cso, &bs);

   struct pipe_blend_color bc;
   D3DColorToFloat4(dev->rs[D3DDDIRS_BLENDFACTOR], bc.color);
   dev->pipe->set_blend_color(dev->pipe, &bc);
}

static void
SyncDepthStencil(D3D9Device *dev)
{
   if (!dev->dsa_dirty)
      return;
   dev->dsa_dirty = false;

   struct pipe_depth_stencil_alpha_state dsa;
   memset(&dsa, 0, sizeof(dsa));

   const bool has_ds = (dev->ds != nullptr && dev->ds->res != nullptr);
   const bool z_en = has_ds && (dev->rs[D3DDDIRS_ZENABLE] != D3DZB_FALSE);
   dsa.depth_enabled = z_en ? 1 : 0;
   dsa.depth_writemask = (z_en && dev->rs[D3DDDIRS_ZWRITEENABLE]) ? 1 : 0;
   dsa.depth_func = D3DCmpToPipe(dev->rs[D3DDDIRS_ZFUNC]);

   const bool st_en = has_ds && (dev->rs[D3DDDIRS_STENCILENABLE] != 0);
   if (st_en) {
      dsa.stencil[0].enabled = 1;
      dsa.stencil[0].func = D3DCmpToPipe(dev->rs[D3DDDIRS_STENCILFUNC]);
      dsa.stencil[0].fail_op = D3DStencilOpToPipe(dev->rs[D3DDDIRS_STENCILFAIL]);
      dsa.stencil[0].zfail_op = D3DStencilOpToPipe(dev->rs[D3DDDIRS_STENCILZFAIL]);
      dsa.stencil[0].zpass_op = D3DStencilOpToPipe(dev->rs[D3DDDIRS_STENCILPASS]);
      dsa.stencil[0].valuemask = dev->rs[D3DDDIRS_STENCILMASK] & 0xffu;
      dsa.stencil[0].writemask = dev->rs[D3DDDIRS_STENCILWRITEMASK] & 0xffu;

      if (dev->rs[D3DDDIRS_TWOSIDEDSTENCILMODE]) {
         dsa.stencil[1].enabled = 1;
         dsa.stencil[1].func = D3DCmpToPipe(dev->rs[D3DDDIRS_CCW_STENCILFUNC]);
         dsa.stencil[1].fail_op = D3DStencilOpToPipe(dev->rs[D3DDDIRS_CCW_STENCILFAIL]);
         dsa.stencil[1].zfail_op = D3DStencilOpToPipe(dev->rs[D3DDDIRS_CCW_STENCILZFAIL]);
         dsa.stencil[1].zpass_op = D3DStencilOpToPipe(dev->rs[D3DDDIRS_CCW_STENCILPASS]);
         dsa.stencil[1].valuemask = dsa.stencil[0].valuemask;
         dsa.stencil[1].writemask = dsa.stencil[0].writemask;
      }
   }
   cso_set_depth_stencil_alpha(dev->cso, &dsa);

   struct pipe_stencil_ref sr;
   sr.ref_value[0] = dev->rs[D3DDDIRS_STENCILREF] & 0xffu;
   sr.ref_value[1] = sr.ref_value[0];
   dev->pipe->set_stencil_ref(dev->pipe, sr);
}

static void
SyncRasterizer(D3D9Device *dev)
{
   if (!dev->rast_dirty)
      return;
   dev->rast_dirty = false;

   struct pipe_rasterizer_state r;
   memset(&r, 0, sizeof(r));
   r.half_pixel_center = 1;
   r.bottom_edge_rule = 0;
   r.clip_halfz = 1;
   r.front_ccw = 0; /* D3D9 front face is CW */
   r.flatshade = (dev->rs[D3DDDIRS_SHADEMODE] == D3DSHADE_FLAT) ? 1 : 0;
   r.flatshade_first = 1;
   r.scissor = dev->rs[D3DDDIRS_SCISSORTESTENABLE] ? 1 : 0;
   r.depth_clip_near = 1;
   r.depth_clip_far = 1;
   r.point_quad_rasterization = 1;
   r.point_size = U32AsFloat(dev->rs[D3DDDIRS_POINTSIZE]);
   if (r.point_size <= 0.0f)
      r.point_size = 1.0f;
   r.line_width = 1.0f;
   r.line_last_pixel = dev->rs[D3DDDIRS_LASTPIXEL] ? 1 : 0;
   r.clip_plane_enable = dev->rs[D3DDDIRS_CLIPPLANEENABLE] & 0x3fu;
   r.multisample = (dev->rts[0] && dev->rts[0]->samples > 1) ? 1 : 0;

   switch (dev->rs[D3DDDIRS_CULLMODE]) {
   case D3DCULL_NONE: r.cull_face = PIPE_FACE_NONE; break;
   case D3DCULL_CW:   r.cull_face = PIPE_FACE_FRONT; break;
   case D3DCULL_CCW:
   default:           r.cull_face = PIPE_FACE_BACK; break;
   }

   unsigned fill = PIPE_POLYGON_MODE_FILL;
   if (dev->rs[D3DDDIRS_FILLMODE] == D3DFILL_POINT)
      fill = PIPE_POLYGON_MODE_POINT;
   else if (dev->rs[D3DDDIRS_FILLMODE] == D3DFILL_WIREFRAME)
      fill = PIPE_POLYGON_MODE_LINE;
   r.fill_front = fill;
   r.fill_back = fill;

   const float depth_bias = U32AsFloat(dev->rs[D3DDDIRS_DEPTHBIAS]);
   const float slope_bias = U32AsFloat(dev->rs[D3DDDIRS_SLOPESCALEDEPTHBIAS]);
   if (depth_bias != 0.0f || slope_bias != 0.0f) {
      r.offset_tri = 1;
      r.offset_line = 1;
      r.offset_point = 1;
      r.offset_units = depth_bias;   /* In units of depth. */
      r.offset_scale = slope_bias;
      r.offset_units_unscaled = 1;
   }
   cso_set_rasterizer(dev->cso, &r);
}

static void
SyncViewportAndScissor(D3D9Device *dev)
{
   if (dev->vp_dirty) {
      dev->vp_dirty = false;
      const float x = (float)dev->viewport.X;
      const float y = (float)dev->viewport.Y;
      const float w = (float)dev->viewport.Width;
      const float h = (float)dev->viewport.Height;
      const float minz = dev->zrange.MinZ;
      const float maxz = dev->zrange.MaxZ;

      struct pipe_viewport_state vp;
      vp.scale[0] = w * 0.5f;
      vp.scale[1] = -h * 0.5f;
      vp.scale[2] = maxz - minz;
      /* D3D9 pixel center is (0.0, 0.0); Gallium half_pixel_center=1 is (0.5, 0.5). */
      vp.translate[0] = x + w * 0.5f + 0.5f;
      vp.translate[1] = y + h * 0.5f + 0.5f;
      vp.translate[2] = minz;
      vp.swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
      vp.swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
      vp.swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
      vp.swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
      cso_set_viewport(dev->cso, &vp);
   }

   if (dev->scissor_dirty) {
      dev->scissor_dirty = false;
      struct pipe_scissor_state sc;
      sc.minx = (unsigned)MAX2(0, (int)dev->scissor.left);
      sc.miny = (unsigned)MAX2(0, (int)dev->scissor.top);
      sc.maxx = (unsigned)MAX2((int)sc.minx, (int)dev->scissor.right);
      sc.maxy = (unsigned)MAX2((int)sc.miny, (int)dev->scissor.bottom);
      dev->pipe->set_scissor_states(dev->pipe, 0, 1, &sc);
   }
}

static void
SyncSamplersAndTextures(D3D9Device *dev, uint32_t ps_mask, uint32_t vs_mask)
{
   if (dev->samplers_dirty) {
      dev->samplers_dirty = false;
      struct pipe_sampler_state ps_ss[D3D9_MAX_PS_SAMPLERS];
      const struct pipe_sampler_state *ps_ptrs[D3D9_MAX_PS_SAMPLERS];
      for (unsigned i = 0; i < D3D9_MAX_PS_SAMPLERS; i++) {
         const D3D9StageState &s = dev->stages[i];
         memset(&ps_ss[i], 0, sizeof(ps_ss[i]));
         ps_ss[i].wrap_s = D3DAddressToPipe(s.addr_u);
         ps_ss[i].wrap_t = D3DAddressToPipe(s.addr_v);
         ps_ss[i].wrap_r = D3DAddressToPipe(s.addr_w);
         ps_ss[i].min_img_filter = (s.min_filter >= D3DTEXF_LINEAR) ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
         ps_ss[i].mag_img_filter = (s.mag_filter >= D3DTEXF_LINEAR) ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
         if (s.mip_filter == D3DTEXF_NONE)
            ps_ss[i].min_mip_filter = PIPE_TEX_MIPFILTER_NONE;
         else if (s.mip_filter == D3DTEXF_POINT)
            ps_ss[i].min_mip_filter = PIPE_TEX_MIPFILTER_NEAREST;
         else
            ps_ss[i].min_mip_filter = PIPE_TEX_MIPFILTER_LINEAR;
         ps_ss[i].lod_bias = s.mip_lod_bias;
         ps_ss[i].min_lod = (float)s.max_mip_level;
         ps_ss[i].max_lod = (s.mip_filter == D3DTEXF_NONE) ? ps_ss[i].min_lod : 16.0f;
         ps_ss[i].max_anisotropy = (s.min_filter == D3DTEXF_ANISOTROPIC || s.mag_filter == D3DTEXF_ANISOTROPIC)
                                      ? MIN2(s.max_anisotropy, 16u) : 0;
         D3DColorToFloat4(s.border_color, ps_ss[i].border_color.f);
         ps_ptrs[i] = &ps_ss[i];
      }
      cso_set_samplers(dev->cso, MESA_SHADER_FRAGMENT, D3D9_MAX_PS_SAMPLERS, ps_ptrs);

      if (vs_mask) {
         struct pipe_sampler_state vs_ss[D3D9_MAX_VS_SAMPLERS];
         const struct pipe_sampler_state *vs_ptrs[D3D9_MAX_VS_SAMPLERS];
         for (unsigned i = 0; i < D3D9_MAX_VS_SAMPLERS; i++) {
            const D3D9StageState &s = dev->stages[D3D9_MAX_PS_SAMPLERS + i];
            memset(&vs_ss[i], 0, sizeof(vs_ss[i]));
            vs_ss[i].wrap_s = D3DAddressToPipe(s.addr_u);
            vs_ss[i].wrap_t = D3DAddressToPipe(s.addr_v);
            vs_ss[i].wrap_r = D3DAddressToPipe(s.addr_w);
            vs_ss[i].min_img_filter = (s.min_filter >= D3DTEXF_LINEAR) ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
            vs_ss[i].mag_img_filter = (s.mag_filter >= D3DTEXF_LINEAR) ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
            vs_ss[i].min_mip_filter = PIPE_TEX_MIPFILTER_NEAREST;
            vs_ss[i].max_lod = 16.0f;
            vs_ptrs[i] = &vs_ss[i];
         }
         cso_set_samplers(dev->cso, MESA_SHADER_VERTEX, D3D9_MAX_VS_SAMPLERS, vs_ptrs);
      }
   }

   if (dev->textures_dirty || ps_mask || vs_mask) {
      dev->textures_dirty = false;
      auto get_sview = [&](D3D9Resource *r, bool srgb) -> struct pipe_sampler_view * {
         if (!r || !r->res)
            return nullptr;
         struct pipe_sampler_view **slot = srgb ? &r->sview_srgb : &r->sview;
         if (!*slot) {
            struct pipe_sampler_view templ;
            u_sampler_view_default_template(&templ, r->res,
                                            srgb ? D3D9FormatToPipe(r->d3d_format, true) : r->res->format);
            if (templ.format == PIPE_FORMAT_NONE)
               templ.format = r->res->format;
            if (r->d3d_format == D3DDDIFMT_X8R8G8B8 || r->d3d_format == D3DDDIFMT_X8B8G8R8 ||
                r->d3d_format == D3DDDIFMT_X1R5G5B5 || r->d3d_format == D3DDDIFMT_X4R4G4B4) {
               templ.swizzle_a = PIPE_SWIZZLE_1;
            } else if (util_format_is_depth_or_stencil(r->res->format)) {
               templ.swizzle_r = PIPE_SWIZZLE_X;
               templ.swizzle_g = PIPE_SWIZZLE_X;
               templ.swizzle_b = PIPE_SWIZZLE_X;
               templ.swizzle_a = PIPE_SWIZZLE_1;
            }
            *slot = dev->pipe->create_sampler_view(dev->pipe, r->res, &templ);
         }
         return *slot;
      };

      struct pipe_sampler_view *ps_views[D3D9_MAX_PS_SAMPLERS] = {};
      unsigned max_ps = 0;
      for (unsigned i = 0; i < D3D9_MAX_PS_SAMPLERS; i++) {
         if (dev->textures[i]) {
            ps_views[i] = get_sview(dev->textures[i], dev->stages[i].srgb_texture != 0);
            max_ps = i + 1;
         } else if (ps_mask & (1u << i)) {
            ps_views[i] = dev->dummy_sview;
            max_ps = i + 1;
         }
      }
      dev->pipe->set_sampler_views(dev->pipe, MESA_SHADER_FRAGMENT, 0, max_ps,
                                   D3D9_MAX_PS_SAMPLERS - max_ps, ps_views);

      if (vs_mask) {
         struct pipe_sampler_view *vs_views[D3D9_MAX_VS_SAMPLERS] = {};
         unsigned max_vs = 0;
         for (unsigned i = 0; i < D3D9_MAX_VS_SAMPLERS; i++) {
            if (dev->textures[D3D9_MAX_PS_SAMPLERS + i]) {
               vs_views[i] = get_sview(dev->textures[D3D9_MAX_PS_SAMPLERS + i], false);
               max_vs = i + 1;
            } else if (vs_mask & (1u << i)) {
               vs_views[i] = dev->dummy_sview;
               max_vs = i + 1;
            }
         }
         dev->pipe->set_sampler_views(dev->pipe, MESA_SHADER_VERTEX, 0, max_vs,
                                      D3D9_MAX_VS_SAMPLERS - max_vs, vs_views);
      }
   }
}

static void
UploadCbv(D3D9Device *dev, mesa_shader_stage stage, unsigned slot,
          const void *data, unsigned size_bytes)
{
   struct pipe_constant_buffer cb;
   memset(&cb, 0, sizeof(cb));
   cb.buffer_size = size_bytes;
   u_upload_data_ref(dev->uploader, 0, size_bytes, 64, data, &cb.buffer_offset, &cb.buffer);
   u_upload_unmap(dev->uploader);
   dev->pipe->set_constant_buffer(dev->pipe, stage, slot, &cb);
   pipe_resource_reference(&cb.buffer, NULL);
}

static void
FillSamplerStateCbv(const D3D9Device *dev, bool is_ps, Sm3SamplerStateEntry *out, unsigned count)
{
   const unsigned base = is_ps ? 0 : D3D9_MAX_PS_SAMPLERS;
   for (unsigned i = 0; i < count; i++) {
      const D3D9Resource *r = dev->textures[base + i];
      const D3D9StageState &st = dev->stages[base + i];
      memset(&out[i], 0, sizeof(out[i]));
      if (!r || !r->res) {
         out[i].is_null = 1;
         out[i].tex_type = 0;
      } else {
         out[i].is_null = 0;
         out[i].tex_type = r->is_volume ? 1u : (r->is_cube ? 2u : 0u);
      }
      out[i].projection = (is_ps && i < D3D9_MAX_STAGES &&
                           (st.tex_transform_flags & D3DTTFF_PROJECTED)) ? 1u : 0u;
      out[i].dref_scale = 1.0f;
   }
}

/* ======================================================================== */
/* FFP Key Building & Shader Selection                                      */
/* ======================================================================== */

static Sm3FfpVsKey
BuildFfpVsKey(const D3D9Device *dev)
{
   Sm3FfpVsKey k;
   memset(&k, 0, sizeof(k));
   if (dev->vdecl) {
      k.transformed = dev->vdecl->has_positiont ? 1 : 0;
      k.has_normal = dev->vdecl->has_normal ? 1 : 0;
      k.has_diffuse = dev->vdecl->has_diffuse ? 1 : 0;
      k.has_specular = dev->vdecl->has_specular ? 1 : 0;
      k.texcoord_mask = dev->vdecl->texcoord_mask;
   }
   k.lighting_enable = dev->rs[D3DDDIRS_LIGHTING] ? 1 : 0;
   k.specular_enable = dev->rs[D3DDDIRS_SPECULARENABLE] ? 1 : 0;
   k.normalize_normals = dev->rs[D3DDDIRS_NORMALIZENORMALS] ? 1 : 0;
   k.local_viewer = dev->rs[D3DDDIRS_LOCALVIEWER] ? 1 : 0;
   k.color_vertex = dev->rs[D3DDDIRS_COLORVERTEX] ? 1 : 0;
   k.diffuse_src = dev->rs[D3DDDIRS_DIFFUSEMATERIALSOURCE] & 3u;
   k.specular_src = dev->rs[D3DDDIRS_SPECULARMATERIALSOURCE] & 3u;
   k.ambient_src = dev->rs[D3DDDIRS_AMBIENTMATERIALSOURCE] & 3u;
   k.emissive_src = dev->rs[D3DDDIRS_EMISSIVEMATERIALSOURCE] & 3u;
   k.fog_enable = dev->rs[D3DDDIRS_FOGENABLE] ? 1 : 0;
   k.fog_mode = dev->rs[D3DDDIRS_FOGVERTEXMODE] & 3u;
   k.fog_range = dev->rs[D3DDDIRS_RANGEFOGENABLE] ? 1 : 0;
   k.clip_plane_mask = dev->rs[D3DDDIRS_CLIPPLANEENABLE] & 0x3fu;

   for (unsigned i = 0; i < D3D9_MAX_LIGHTS; i++) {
      if (dev->lights[i].enabled) {
         k.active_lights_mask |= (uint8_t)(1u << i);
         k.light_type[i] = (uint8_t)dev->lights[i].data.Type;
      }
   }
   for (unsigned s = 0; s < D3D9_MAX_STAGES; s++) {
      const UINT tci = dev->stages[s].texcoord_index;
      k.texcoord_idx[s] = (uint8_t)(tci & 7u);
      const UINT gen = tci & 0xFFFF0000u;
      if (gen == D3DTSS_TCI_CAMERASPACENORMAL)
         k.texgen[s] = 1;
      else if (gen == D3DTSS_TCI_CAMERASPACEPOSITION)
         k.texgen[s] = 2;
      else if (gen == D3DTSS_TCI_CAMERASPACEREFLECTIONVECTOR)
         k.texgen[s] = 3;
      const UINT tf = dev->stages[s].tex_transform_flags;
      k.tex_transform[s] = (uint8_t)((tf & 0x7u) | ((tf & D3DTTFF_PROJECTED) ? 0x80u : 0u));
   }
   return k;
}

static Sm3FfpPsKey
BuildFfpPsKey(const D3D9Device *dev)
{
   Sm3FfpPsKey k;
   memset(&k, 0, sizeof(k));
   for (unsigned s = 0; s < D3D9_MAX_STAGES; s++) {
      const D3D9StageState &st = dev->stages[s];
      Sm3FfpPsStageKey &sk = k.stages[s];
      sk.color_op = (uint8_t)st.color_op;
      if (sk.color_op == D3DTOP_DISABLE)
         break;
      sk.color_arg0 = (uint8_t)st.color_arg0;
      sk.color_arg1 = (uint8_t)st.color_arg1;
      sk.color_arg2 = (uint8_t)st.color_arg2;
      sk.alpha_op   = (uint8_t)st.alpha_op;
      sk.alpha_arg0 = (uint8_t)st.alpha_arg0;
      sk.alpha_arg1 = (uint8_t)st.alpha_arg1;
      sk.alpha_arg2 = (uint8_t)st.alpha_arg2;
      sk.result_arg = (uint8_t)(st.result_arg & 0xfu);
      sk.projected  = (st.tex_transform_flags & D3DTTFF_PROJECTED) ? 1 : 0;

      const D3D9Resource *tex = dev->textures[s];
      if (!tex || !tex->res) {
         sk.tex_dim = SM3_FFP_TEX_NONE;
      } else if (tex->is_cube) {
         sk.tex_dim = SM3_FFP_TEX_CUBE;
      } else if (tex->is_volume) {
         sk.tex_dim = SM3_FFP_TEX_3D;
      } else {
         sk.tex_dim = SM3_FFP_TEX_2D;
      }
   }
   k.specular_enable = dev->rs[D3DDDIRS_SPECULARENABLE] ? 1 : 0;
   k.alpha_test_enable = dev->rs[D3DDDIRS_ALPHATESTENABLE] ? 1 : 0;
   k.alpha_func = (uint8_t)dev->rs[D3DDDIRS_ALPHAFUNC];
   k.fog_enable = dev->rs[D3DDDIRS_FOGENABLE] ? 1 : 0;
   k.fog_table_mode = (uint8_t)(dev->rs[D3DDDIRS_FOGTABLEMODE] & 3u);
   k.flat_shade = (dev->rs[D3DDDIRS_SHADEMODE] == D3DSHADE_FLAT) ? 1 : 0;
   return k;
}

static const D3D9FfpCacheEntry *
GetOrBuildFfpVs(D3D9Device *dev, const Sm3FfpVsKey &key)
{
   std::string s(reinterpret_cast<const char *>(&key), sizeof(key));
   auto it = dev->ffp_vs_cache.find(s);
   if (it != dev->ffp_vs_cache.end())
      return &it->second;

   struct pipe_screen *screen = dev->adapter->screen;
   const nir_shader_compiler_options *opts = screen->nir_options[MESA_SHADER_VERTEX];

   D3D9FfpCacheEntry entry = {};
   nir_shader *nir = sm3_build_ffp_vs_nir(&key, opts, &entry.meta);
   if (!nir)
      return nullptr;

   struct pipe_shader_state state;
   memset(&state, 0, sizeof(state));
   state.type = PIPE_SHADER_IR_NIR;
   state.ir.nir = nir;
   entry.cso = dev->pipe->create_vs_state(dev->pipe, &state);
   if (!entry.cso)
      return nullptr;

   auto ins = dev->ffp_vs_cache.emplace(std::move(s), entry);
   return &ins.first->second;
}

static const D3D9FfpCacheEntry *
GetOrBuildFfpPs(D3D9Device *dev, const Sm3FfpPsKey &key)
{
   std::string s(reinterpret_cast<const char *>(&key), sizeof(key));
   auto it = dev->ffp_ps_cache.find(s);
   if (it != dev->ffp_ps_cache.end())
      return &it->second;

   struct pipe_screen *screen = dev->adapter->screen;
   const nir_shader_compiler_options *opts = screen->nir_options[MESA_SHADER_FRAGMENT];

   D3D9FfpCacheEntry entry = {};
   nir_shader *nir = sm3_build_ffp_ps_nir(&key, opts, &entry.meta);
   if (!nir)
      return nullptr;

   struct pipe_shader_state state;
   memset(&state, 0, sizeof(state));
   state.type = PIPE_SHADER_IR_NIR;
   state.ir.nir = nir;
   entry.cso = dev->pipe->create_fs_state(dev->pipe, &state);
   if (!entry.cso)
      return nullptr;

   auto ins = dev->ffp_ps_cache.emplace(std::move(s), entry);
   return &ins.first->second;
}

static void
SyncShadersAndConstants(D3D9Device *dev, const Sm3ShaderMeta **out_vs_meta,
                        uint32_t *out_ps_smps, uint32_t *out_vs_smps)
{
   /* Vertex Shader (programmable or FFP; D3D9 bypasses VS for XYZRHW/POSITIONT) */
   const bool use_prog_vs = (dev->vs && dev->vs->cso && !(dev->vdecl && dev->vdecl->has_positiont));
   if (use_prog_vs) {
      const bool need_clip = (dev->rs[D3DDDIRS_CLIPPLANEENABLE] & 0x3fu) != 0;
      void *vs_cso = dev->vs->cso;
      const Sm3ShaderMeta *vs_meta_cur = &dev->vs->meta;
      if (need_clip) {
         if (!dev->vs->cso_clip && !dev->vs->bytecode.empty()) {
            const nir_shader_compiler_options *opts = dev->adapter->screen->nir_options[MESA_SHADER_VERTEX];
            char why[128] = {};
            nir_shader *cnir = sm3_nir_translate(dev->vs->bytecode.data(),
                                                 dev->vs->bytecode.size() * sizeof(uint32_t),
                                                 opts, true, &dev->vs->meta_clip, why, sizeof(why));
            if (cnir) {
               struct pipe_shader_state st;
               memset(&st, 0, sizeof(st));
               st.type = PIPE_SHADER_IR_NIR;
               st.ir.nir = cnir;
               dev->vs->cso_clip = dev->pipe->create_vs_state(dev->pipe, &st);
            }
         }
         if (dev->vs->cso_clip) {
            vs_cso = dev->vs->cso_clip;
            vs_meta_cur = &dev->vs->meta_clip;
         }
      }
      dev->pipe->bind_vs_state(dev->pipe, vs_cso);
      *out_vs_meta = vs_meta_cur;
      *out_vs_smps = vs_meta_cur->used_sampler_mask;

      const uint32_t cm = vs_meta_cur->used_cbv_mask;
      if (cm & (1u << SM3_CBV_FLOAT)) {
         const UINT sz = (vs_meta_cur->const_f_bytes && vs_meta_cur->const_f_bytes < sizeof(dev->vs_const_f))
                            ? vs_meta_cur->const_f_bytes : (UINT)sizeof(dev->vs_const_f);
         UploadCbv(dev, MESA_SHADER_VERTEX, SM3_CBV_FLOAT, dev->vs_const_f, sz);
      }
      if (cm & (1u << SM3_CBV_INT))
         UploadCbv(dev, MESA_SHADER_VERTEX, SM3_CBV_INT, dev->vs_const_i, sizeof(dev->vs_const_i));
      if (cm & (1u << SM3_CBV_BOOL))
         UploadCbv(dev, MESA_SHADER_VERTEX, SM3_CBV_BOOL, dev->vs_const_b, sizeof(dev->vs_const_b));
      if (cm & (1u << SM3_CBV_CLIP_PLANES)) {
         Sm3ClipPlanesCbv cp;
         memset(&cp, 0, sizeof(cp));
         const UINT mask = dev->rs[D3DDDIRS_CLIPPLANEENABLE] & 0x3fu;
         for (unsigned i = 0; i < 6; i++) {
            if (mask & (1u << i)) {
               memcpy(cp.plane[cp.count], dev->clip_planes[i], 16);
               cp.count++;
            }
         }
         UploadCbv(dev, MESA_SHADER_VERTEX, SM3_CBV_CLIP_PLANES, &cp, sizeof(cp));
      }
      if (cm & (1u << SM3_CBV_POINT_ARGS)) {
         Sm3PointArgsCbv pa = {
            dev->rs[D3DDDIRS_POINTSPRITEENABLE] ? 1u : 0u,
            U32AsFloat(dev->rs[D3DDDIRS_POINTSIZE]),
            U32AsFloat(dev->rs[D3DDDIRS_POINTSIZE_MIN]),
            U32AsFloat(dev->rs[D3DDDIRS_POINTSIZE_MAX]),
         };
         UploadCbv(dev, MESA_SHADER_VERTEX, SM3_CBV_POINT_ARGS, &pa, sizeof(pa));
      }
      if (cm & (1u << SM3_CBV_SAMPLER_STATE)) {
         Sm3SamplerStateEntry se[D3D9_MAX_VS_SAMPLERS];
         FillSamplerStateCbv(dev, false, se, D3D9_MAX_VS_SAMPLERS);
         UploadCbv(dev, MESA_SHADER_VERTEX, SM3_CBV_SAMPLER_STATE, se, sizeof(se));
      }
   } else {
      Sm3FfpVsKey key = BuildFfpVsKey(dev);
      const D3D9FfpCacheEntry *e = GetOrBuildFfpVs(dev, key);
      if (e && e->cso) {
         dev->pipe->bind_vs_state(dev->pipe, e->cso);
         *out_vs_meta = &e->meta;
         *out_vs_smps = 0;

         Sm3FfpVsCbv cbv;
         memset(&cbv, 0, sizeof(cbv));
         D3DMATRIX wv, wvp;
         Mat4Mul(&wv, &dev->world, &dev->view);
         Mat4Mul(&wvp, &wv, &dev->proj);
         Mat4StoreTransposed(cbv.wvp, &wvp);
         Mat4StoreTransposed(cbv.wv, &wv);
         Mat3InvTransposeStore(cbv.wv_inv_t, &wv);

         cbv.viewport[0] = dev->viewport.Width  ? (2.0f / (float)dev->viewport.Width)  : 0.0f;
         cbv.viewport[1] = dev->viewport.Height ? (2.0f / (float)dev->viewport.Height) : 0.0f;
         cbv.viewport[2] = (float)dev->viewport.X;
         cbv.viewport[3] = (float)dev->viewport.Y;

         D3DColorToFloat4(dev->rs[D3DDDIRS_AMBIENT], cbv.global_ambient);
         cbv.mat_diffuse[0] = dev->material.Diffuse.r;
         cbv.mat_diffuse[1] = dev->material.Diffuse.g;
         cbv.mat_diffuse[2] = dev->material.Diffuse.b;
         cbv.mat_diffuse[3] = dev->material.Diffuse.a;
         cbv.mat_ambient[0] = dev->material.Ambient.r;
         cbv.mat_ambient[1] = dev->material.Ambient.g;
         cbv.mat_ambient[2] = dev->material.Ambient.b;
         cbv.mat_ambient[3] = dev->material.Ambient.a;
         cbv.mat_specular[0] = dev->material.Specular.r;
         cbv.mat_specular[1] = dev->material.Specular.g;
         cbv.mat_specular[2] = dev->material.Specular.b;
         cbv.mat_specular[3] = dev->material.Power;
         cbv.mat_emissive[0] = dev->material.Emissive.r;
         cbv.mat_emissive[1] = dev->material.Emissive.g;
         cbv.mat_emissive[2] = dev->material.Emissive.b;
         cbv.mat_emissive[3] = dev->material.Emissive.a;

         const float fstart = U32AsFloat(dev->rs[D3DDDIRS_FOGSTART]);
         const float fend = U32AsFloat(dev->rs[D3DDDIRS_FOGEND]);
         cbv.fog_params[0] = fend;
         cbv.fog_params[1] = (fabsf(fend - fstart) > 1e-10f) ? (1.0f / (fend - fstart)) : 0.0f;
         cbv.fog_params[2] = U32AsFloat(dev->rs[D3DDDIRS_FOGDENSITY]);
         memcpy(cbv.clip_planes, dev->clip_planes, sizeof(cbv.clip_planes));

         for (unsigned s = 0; s < D3D9_MAX_STAGES; s++)
            Mat4StoreTransposed(cbv.tex_mat[s], &dev->tex_mat[s]);

         for (unsigned li = 0; li < D3D9_MAX_LIGHTS; li++) {
            if (!dev->lights[li].enabled)
               continue;
            const D3DDDI_LIGHT &L = dev->lights[li].data;
            Sm3FfpLightCbv &dst = cbv.lights[li];
            dst.diffuse[0] = L.Diffuse.r; dst.diffuse[1] = L.Diffuse.g; dst.diffuse[2] = L.Diffuse.b; dst.diffuse[3] = L.Diffuse.a;
            dst.specular[0] = L.Specular.r; dst.specular[1] = L.Specular.g; dst.specular[2] = L.Specular.b; dst.specular[3] = L.Specular.a;
            dst.ambient[0] = L.Ambient.r; dst.ambient[1] = L.Ambient.g; dst.ambient[2] = L.Ambient.b; dst.ambient[3] = L.Ambient.a;
            Vec3TransformPoint(dst.position, L.Position, dev->view);
            dst.position[3] = L.Range;
            Vec3TransformNormal(dst.direction, L.Direction, dev->view);
            dst.direction[3] = L.Falloff;
            dst.atten[0] = L.Attenuation0;
            dst.atten[1] = L.Attenuation1;
            dst.atten[2] = L.Attenuation2;
            const float cos_t = cosf(L.Theta * 0.5f);
            const float cos_p = cosf(L.Phi * 0.5f);
            dst.atten[3] = cos_t;
            dst.spot[0] = cos_p;
            dst.spot[1] = (fabsf(cos_t - cos_p) > 1e-6f) ? (1.0f / (cos_t - cos_p)) : 1e6f;
         }

         UploadCbv(dev, MESA_SHADER_VERTEX, 0, &cbv, sizeof(cbv));
      } else {
         dev->pipe->bind_vs_state(dev->pipe, dev->empty_vs);
         *out_vs_meta = nullptr;
         *out_vs_smps = 0;
      }
   }

   /* Pixel Shader (programmable or FFP) */
   if (dev->ps && dev->ps->cso) {
      dev->pipe->bind_fs_state(dev->pipe, dev->ps->cso);
      *out_ps_smps = dev->ps->meta.used_sampler_mask;

      const uint32_t cm = dev->ps->meta.used_cbv_mask;
      if (cm & (1u << SM3_CBV_FLOAT)) {
         const UINT sz = (dev->ps->meta.const_f_bytes && dev->ps->meta.const_f_bytes < sizeof(dev->ps_const_f))
                            ? dev->ps->meta.const_f_bytes : (UINT)sizeof(dev->ps_const_f);
         UploadCbv(dev, MESA_SHADER_FRAGMENT, SM3_CBV_FLOAT, dev->ps_const_f, sz);
      }
      if (cm & (1u << SM3_CBV_INT))
         UploadCbv(dev, MESA_SHADER_FRAGMENT, SM3_CBV_INT, dev->ps_const_i, sizeof(dev->ps_const_i));
      if (cm & (1u << SM3_CBV_BOOL))
         UploadCbv(dev, MESA_SHADER_FRAGMENT, SM3_CBV_BOOL, dev->ps_const_b, sizeof(dev->ps_const_b));
      if (cm & (1u << SM3_CBV_ALPHA_TEST)) {
         Sm3AlphaTestCbv at;
         if (!dev->rs[D3DDDIRS_ALPHATESTENABLE]) {
            at.compare_op = 7; /* Always */
         } else {
            UINT f = dev->rs[D3DDDIRS_ALPHAFUNC];
            at.compare_op = (f >= 1 && f <= 8) ? (f - 1) : 7;
         }
         at.precision = 0; /* 8-bit integer precision */
         at.alpha_ref = dev->rs[D3DDDIRS_ALPHAREF] & 0xffu;
         UploadCbv(dev, MESA_SHADER_FRAGMENT, SM3_CBV_ALPHA_TEST, &at, sizeof(at));
      }
      if (cm & (1u << SM3_CBV_FOG)) {
         Sm3FogCbv fg;
         fg.enable = dev->rs[D3DDDIRS_FOGENABLE] ? 1u : 0u;
         fg.use_z = 1u;
         fg.mode = dev->rs[D3DDDIRS_FOGTABLEMODE] & 3u;
         float fc[4];
         D3DColorToFloat4(dev->rs[D3DDDIRS_FOGCOLOR], fc);
         fg.color[0] = fc[0]; fg.color[1] = fc[1]; fg.color[2] = fc[2];
         const float fstart = U32AsFloat(dev->rs[D3DDDIRS_FOGSTART]);
         const float fend = U32AsFloat(dev->rs[D3DDDIRS_FOGEND]);
         fg.dist_scale = (fabsf(fend - fstart) > 1e-10f) ? (1.0f / (fend - fstart)) : 0.0f;
         fg.dist_end = fend;
         fg.density = U32AsFloat(dev->rs[D3DDDIRS_FOGDENSITY]);
         UploadCbv(dev, MESA_SHADER_FRAGMENT, SM3_CBV_FOG, &fg, sizeof(fg));
      }
      if (cm & (1u << SM3_CBV_POINT_ARGS)) {
         Sm3PointArgsCbv pa = {
            dev->rs[D3DDDIRS_POINTSPRITEENABLE] ? 1u : 0u,
            U32AsFloat(dev->rs[D3DDDIRS_POINTSIZE]),
            U32AsFloat(dev->rs[D3DDDIRS_POINTSIZE_MIN]),
            U32AsFloat(dev->rs[D3DDDIRS_POINTSIZE_MAX]),
         };
         UploadCbv(dev, MESA_SHADER_FRAGMENT, SM3_CBV_POINT_ARGS, &pa, sizeof(pa));
      }
      if (cm & (1u << SM3_CBV_SAMPLER_STATE)) {
         Sm3SamplerStateEntry se[D3D9_MAX_PS_SAMPLERS];
         FillSamplerStateCbv(dev, true, se, D3D9_MAX_PS_SAMPLERS);
         UploadCbv(dev, MESA_SHADER_FRAGMENT, SM3_CBV_SAMPLER_STATE, se, sizeof(se));
      }
      if (cm & (1u << SM3_CBV_TEXTURE_STAGE)) {
         Sm3TextureStageEntry ts[D3D9_MAX_STAGES];
         for (unsigned i = 0; i < D3D9_MAX_STAGES; i++) {
            ts[i].bump_mat0[0] = dev->stages[i].bump_mat00;
            ts[i].bump_mat0[1] = dev->stages[i].bump_mat01;
            ts[i].bump_mat1[0] = dev->stages[i].bump_mat10;
            ts[i].bump_mat1[1] = dev->stages[i].bump_mat11;
            ts[i].scale = dev->stages[i].bump_scale;
            ts[i].offset = dev->stages[i].bump_offset;
         }
         UploadCbv(dev, MESA_SHADER_FRAGMENT, SM3_CBV_TEXTURE_STAGE, ts, sizeof(ts));
      }
   } else {
      Sm3FfpPsKey key = BuildFfpPsKey(dev);
      const D3D9FfpCacheEntry *e = GetOrBuildFfpPs(dev, key);
      if (e && e->cso) {
         dev->pipe->bind_fs_state(dev->pipe, e->cso);
         *out_ps_smps = e->meta.used_sampler_mask;

         Sm3FfpPsCbv cbv;
         memset(&cbv, 0, sizeof(cbv));
         D3DColorToFloat4(dev->rs[D3DDDIRS_TEXTUREFACTOR], cbv.texture_factor);
         for (unsigned s = 0; s < D3D9_MAX_STAGES; s++)
            D3DColorToFloat4(dev->stages[s].constant_color, cbv.stage_const[s]);
         D3DColorToFloat4(dev->rs[D3DDDIRS_FOGCOLOR], cbv.fog_color);
         const float fstart = U32AsFloat(dev->rs[D3DDDIRS_FOGSTART]);
         const float fend = U32AsFloat(dev->rs[D3DDDIRS_FOGEND]);
         cbv.fog_params[0] = fend;
         cbv.fog_params[1] = (fabsf(fend - fstart) > 1e-10f) ? (1.0f / (fend - fstart)) : 0.0f;
         cbv.fog_params[2] = U32AsFloat(dev->rs[D3DDDIRS_FOGDENSITY]);
         cbv.fog_params[3] = (dev->rs[D3DDDIRS_ALPHAREF] & 0xffu) / 255.0f;
         UploadCbv(dev, MESA_SHADER_FRAGMENT, 0, &cbv, sizeof(cbv));
      } else {
         dev->pipe->bind_fs_state(dev->pipe, dev->empty_fs);
         *out_ps_smps = 0;
      }
   }
}

static void
SyncVertexInput(D3D9Device *dev, const Sm3ShaderMeta *vs_meta,
                UINT min_verts_for_um, UINT extra_stream0_byte_off,
                UINT *out_instance_count)
{
   *out_instance_count = 1;
   if (!dev->vdecl || !vs_meta)
      return;

   struct cso_velems_state velems;
   memset(&velems, 0, sizeof(velems));

   unsigned max_loc = 0;
   for (unsigned i = 0; i < vs_meta->num_vs_inputs; i++)
      max_loc = MAX2(max_loc, (unsigned)vs_meta->vs_inputs[i].location + 1);
   max_loc = MIN2(max_loc, (unsigned)PIPE_MAX_ATTRIBS);
   velems.count = max_loc;

   /* Default unbound locations to stream 0 offset 0 (1 dword each so high
    * SM3 slots like COLOR0=9 don't exceed PowerVR's 32-dword input limit). */
   for (unsigned loc = 0; loc < max_loc; loc++) {
      velems.velems[loc].src_format = PIPE_FORMAT_R32_FLOAT;
      velems.velems[loc].vertex_buffer_index = 0;
      velems.velems[loc].src_stride = dev->streams[0].stride;
   }

   /* Instance count from stream 0 D3DSTREAMSOURCE_INDEXEDDATA */
   if ((dev->streams[0].freq & D3DSTREAMSOURCE_INDEXEDDATA) != 0) {
      UINT cnt = dev->streams[0].freq & 0x3FFFFFFFu;
      if (cnt > 0)
         *out_instance_count = cnt;
   }

   for (unsigned i = 0; i < vs_meta->num_vs_inputs; i++) {
      const Sm3VsInputElem &in = vs_meta->vs_inputs[i];
      if (in.location >= PIPE_MAX_ATTRIBS)
         continue;
      const D3DDDIVERTEXELEMENT *match = nullptr;
      for (const auto &el : dev->vdecl->elements) {
         bool usage_ok = (el.Usage == in.usage) ||
                         (in.usage == SM3_USAGE_POSITION && el.Usage == D3DDECLUSAGE_POSITIONT) ||
                         (in.usage == SM3_USAGE_POSITIONT && el.Usage == D3DDECLUSAGE_POSITION);
         if (usage_ok && el.UsageIndex == in.usage_index) {
            match = &el;
            break;
         }
      }
      if (!match)
         continue;

      struct pipe_vertex_element &pe = velems.velems[in.location];
      pe.src_offset = match->Offset;
      pe.vertex_buffer_index = match->Stream < D3D9_MAX_STREAMS ? match->Stream : 0;
      pe.src_format = D3DDeclTypeToPipe(match->Type);
      pe.src_stride = dev->streams[pe.vertex_buffer_index].stride;
      if (pe.vertex_buffer_index > 0 &&
          (dev->streams[pe.vertex_buffer_index].freq & D3DSTREAMSOURCE_INSTANCEDATA) != 0) {
         UINT div = dev->streams[pe.vertex_buffer_index].freq & 0x3FFFFFFFu;
         pe.instance_divisor = div ? div : 1;
      } else {
         pe.instance_divisor = 0;
      }
   }
   cso_set_vertex_elements(dev->cso, &velems);

   struct pipe_vertex_buffer vbs[D3D9_MAX_STREAMS];
   memset(vbs, 0, sizeof(vbs));
   unsigned num_vbs = 0;
   for (unsigned s = 0; s < D3D9_MAX_STREAMS; s++) {
      const D3D9StreamBinding &sb = dev->streams[s];
      if (sb.is_um && sb.um_ptr && sb.stride > 0) {
         const UINT bytes = MAX2(min_verts_for_um, 1u) * sb.stride;
         const uint8_t *src = static_cast<const uint8_t *>(sb.um_ptr) + (s == 0 ? extra_stream0_byte_off : 0);
         u_upload_data_ref(dev->uploader, 0, bytes, 16, src, &vbs[s].buffer_offset, &vbs[s].buffer.resource);
         u_upload_unmap(dev->uploader);
         num_vbs = s + 1;
      } else if (sb.vb && sb.vb->res) {
         if (sb.vb->has_sysmem)
            D3D9UploadSysMemToPipe(dev, sb.vb, 0);
         pipe_resource_reference(&vbs[s].buffer.resource, sb.vb->res);
         vbs[s].buffer_offset = sb.offset + (s == 0 ? extra_stream0_byte_off : 0);
         num_vbs = s + 1;
      }
   }
   cso_set_vertex_buffers(dev->cso, num_vbs, vbs);
   for (unsigned s = 0; s < num_vbs; s++)
      pipe_resource_reference(&vbs[s].buffer.resource, NULL);
}

static void
PrepareDrawState(D3D9Device *dev, UINT min_verts_for_um, UINT extra_stream0_byte_off,
                 UINT *out_instance_count)
{
   SyncFramebuffer(dev);
   SyncBlend(dev);
   SyncDepthStencil(dev);
   SyncRasterizer(dev);
   SyncViewportAndScissor(dev);

   const Sm3ShaderMeta *vs_meta = nullptr;
   uint32_t ps_smps = 0, vs_smps = 0;
   SyncShadersAndConstants(dev, &vs_meta, &ps_smps, &vs_smps);
   SyncSamplersAndTextures(dev, ps_smps, vs_smps);
   SyncVertexInput(dev, vs_meta, min_verts_for_um, extra_stream0_byte_off, out_instance_count);
}

static void
IssueDrawNonIndexed(D3D9Device *dev, D3DPRIMITIVETYPE pt, UINT vstart, UINT prim_count,
                    UINT extra_stream0_byte_off)
{
   if (!prim_count)
      return;
   const UINT vcount = PrimVertexCount(pt, prim_count);
   if (!vcount)
      return;

   UINT instances = 1;
   PrepareDrawState(dev, vstart + vcount, extra_stream0_byte_off, &instances);

   struct pipe_draw_info info;
   struct pipe_draw_start_count_bias draw;
   memset(&info, 0, sizeof(info));
   memset(&draw, 0, sizeof(draw));
   info.instance_count = instances;

   if (pt == D3DPT_TRIANGLEFAN) {
      std::vector<uint32_t> idx(prim_count * 3);
      for (UINT i = 0; i < prim_count; i++) {
         idx[i * 3 + 0] = vstart;
         idx[i * 3 + 1] = vstart + i + 1;
         idx[i * 3 + 2] = vstart + i + 2;
      }
      struct pipe_resource *ib = nullptr;
      unsigned ib_off = 0;
      u_upload_data_ref(dev->uploader, 0, (unsigned)(idx.size() * 4), 4, idx.data(), &ib_off, &ib);
      u_upload_unmap(dev->uploader);
      info.mode = MESA_PRIM_TRIANGLES;
      info.index_size = 4;
      info.index.resource = ib;
      draw.start = ib_off / 4;
      draw.count = (unsigned)idx.size();
      cso_draw_vbo(dev->cso, &info, 0, NULL, &draw, 1);
      pipe_resource_reference(&ib, NULL);
   } else {
      info.mode = D3DPrimToPipe(pt);
      draw.start = vstart;
      draw.count = vcount;
      cso_draw_vbo(dev->cso, &info, 0, NULL, &draw, 1);
   }
}

static void
IssueDrawIndexed(D3D9Device *dev, D3DPRIMITIVETYPE pt, INT base_vertex,
                 UINT min_index, UINT num_vertices, UINT start_index, UINT prim_count,
                 UINT extra_stream0_byte_off)
{
   if (!prim_count)
      return;
   const UINT icount = PrimVertexCount(pt, prim_count);
   if (!icount)
      return;
   const UINT stride = dev->ib_stride ? dev->ib_stride : 2;

   UINT instances = 1;
   PrepareDrawState(dev, min_index + num_vertices, extra_stream0_byte_off, &instances);

   struct pipe_resource *ib_res = nullptr;
   unsigned ib_off_bytes = 0;

   if (pt == D3DPT_TRIANGLEFAN) {
      /* Read indices and expand fan -> list */
      std::vector<uint32_t> raw(icount);
      if (dev->ib_is_um && dev->ib_um_ptr) {
         const uint8_t *p = static_cast<const uint8_t *>(dev->ib_um_ptr) + start_index * stride;
         for (UINT i = 0; i < icount; i++)
            raw[i] = (stride == 4) ? ((const uint32_t *)p)[i] : ((const uint16_t *)p)[i];
      } else if (dev->ib && dev->ib->res) {
         if (dev->ib->has_sysmem)
            D3D9UploadSysMemToPipe(dev, dev->ib, 0);
         struct pipe_transfer *xfer = nullptr;
         struct pipe_box box;
         u_box_1d(start_index * stride, icount * stride, &box);
         const uint8_t *p = (const uint8_t *)dev->pipe->buffer_map(
            dev->pipe, dev->ib->res, 0, PIPE_MAP_READ, &box, &xfer);
         if (p && xfer) {
            for (UINT i = 0; i < icount; i++)
               raw[i] = (stride == 4) ? ((const uint32_t *)p)[i] : ((const uint16_t *)p)[i];
            pipe_buffer_unmap(dev->pipe, xfer);
         }
      }
      std::vector<uint32_t> list(prim_count * 3);
      for (UINT i = 0; i < prim_count; i++) {
         list[i * 3 + 0] = raw[0];
         list[i * 3 + 1] = raw[i + 1];
         list[i * 3 + 2] = raw[i + 2];
      }
      u_upload_data_ref(dev->uploader, 0, (unsigned)(list.size() * 4), 4, list.data(), &ib_off_bytes, &ib_res);
      u_upload_unmap(dev->uploader);
      struct pipe_draw_info info;
      struct pipe_draw_start_count_bias draw;
      memset(&info, 0, sizeof(info));
      memset(&draw, 0, sizeof(draw));
      info.mode = MESA_PRIM_TRIANGLES;
      info.index_size = 4;
      info.index.resource = ib_res;
      info.instance_count = instances;
      info.index_bounds_valid = 1;
      info.min_index = min_index;
      info.max_index = min_index + (num_vertices ? num_vertices - 1 : 0);
      draw.start = ib_off_bytes / 4;
      draw.count = (unsigned)list.size();
      draw.index_bias = base_vertex;
      cso_draw_vbo(dev->cso, &info, 0, NULL, &draw, 1);
      pipe_resource_reference(&ib_res, NULL);
      return;
   }

   if (dev->ib_is_um && dev->ib_um_ptr) {
      const uint8_t *src = static_cast<const uint8_t *>(dev->ib_um_ptr) + start_index * stride;
      u_upload_data_ref(dev->uploader, 0, icount * stride, 4, src, &ib_off_bytes, &ib_res);
      u_upload_unmap(dev->uploader);
      start_index = ib_off_bytes / stride;
   } else if (dev->ib && dev->ib->res) {
      if (dev->ib->has_sysmem)
         D3D9UploadSysMemToPipe(dev, dev->ib, 0);
      pipe_resource_reference(&ib_res, dev->ib->res);
   } else {
      return;
   }

   struct pipe_draw_info info;
   struct pipe_draw_start_count_bias draw;
   memset(&info, 0, sizeof(info));
   memset(&draw, 0, sizeof(draw));
   info.mode = D3DPrimToPipe(pt);
   info.index_size = stride;
   info.index.resource = ib_res;
   info.instance_count = instances;
   info.index_bounds_valid = 1;
   info.min_index = min_index;
   info.max_index = min_index + (num_vertices ? num_vertices - 1 : 0);
   draw.start = start_index;
   draw.count = icount;
   draw.index_bias = base_vertex;
   cso_draw_vbo(dev->cso, &info, 0, NULL, &draw, 1);
   pipe_resource_reference(&ib_res, NULL);
}

/* ======================================================================== */
/* D3DDDI_DEVICEFUNCS Implementations                                       */
/* ======================================================================== */

static HRESULT APIENTRY
D3D9SetRenderState(HANDLE hDevice, CONST D3DDDIARG_RENDERSTATE *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   const UINT st = (UINT)pData->State;
   if (st < D3D9_MAX_RS) {
      dev->rs[st] = pData->Value;
      switch (st) {
      case D3DDDIRS_ALPHABLENDENABLE:
      case D3DDDIRS_SRCBLEND:
      case D3DDDIRS_DESTBLEND:
      case D3DDDIRS_BLENDOP:
      case D3DDDIRS_SEPARATEALPHABLENDENABLE:
      case D3DDDIRS_SRCBLENDALPHA:
      case D3DDDIRS_DESTBLENDALPHA:
      case D3DDDIRS_BLENDOPALPHA:
      case D3DDDIRS_COLORWRITEENABLE:
      case D3DDDIRS_COLORWRITEENABLE1:
      case D3DDDIRS_COLORWRITEENABLE2:
      case D3DDDIRS_COLORWRITEENABLE3:
      case D3DDDIRS_BLENDFACTOR:
      case D3DDDIRS_DITHERENABLE:
         dev->blend_dirty = true;
         break;
      case D3DDDIRS_ZENABLE:
      case D3DDDIRS_STENCILENABLE:
         dev->fb_dirty = true;
         dev->dsa_dirty = true;
         break;
      case D3DDDIRS_ZWRITEENABLE:
      case D3DDDIRS_ZFUNC:
      case D3DDDIRS_STENCILFAIL:
      case D3DDDIRS_STENCILZFAIL:
      case D3DDDIRS_STENCILPASS:
      case D3DDDIRS_STENCILFUNC:
      case D3DDDIRS_STENCILREF:
      case D3DDDIRS_STENCILMASK:
      case D3DDDIRS_STENCILWRITEMASK:
      case D3DDDIRS_TWOSIDEDSTENCILMODE:
      case D3DDDIRS_CCW_STENCILFAIL:
      case D3DDDIRS_CCW_STENCILZFAIL:
      case D3DDDIRS_CCW_STENCILPASS:
      case D3DDDIRS_CCW_STENCILFUNC:
         dev->dsa_dirty = true;
         break;
      case D3DDDIRS_FILLMODE:
      case D3DDDIRS_SHADEMODE:
      case D3DDDIRS_CULLMODE:
      case D3DDDIRS_SCISSORTESTENABLE:
      case D3DDDIRS_DEPTHBIAS:
      case D3DDDIRS_SLOPESCALEDEPTHBIAS:
      case D3DDDIRS_POINTSIZE:
      case D3DDDIRS_LASTPIXEL:
      case D3DDDIRS_CLIPPLANEENABLE:
         dev->rast_dirty = true;
         break;
      case D3DDDIRS_SRGBWRITEENABLE:
         dev->fb_dirty = true;
         break;
      default:
         break;
      }
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9UpdateWInfo(HANDLE, CONST D3DDDIARG_WINFO *) { return S_OK; }

static HRESULT APIENTRY
D3D9ValidateDevice(HANDLE, D3DDDIARG_VALIDATETEXTURESTAGESTATE *pData)
{
   if (pData)
      pData->NumPasses = 1;
   return S_OK;
}

static UINT
MapSamplerStage(UINT stage)
{
   if (stage < D3D9_MAX_PS_SAMPLERS)
      return stage;
   if (stage >= D3DVERTEXTEXTURESAMPLER0 && stage < D3DVERTEXTEXTURESAMPLER0 + D3D9_MAX_VS_SAMPLERS)
      return D3D9_MAX_PS_SAMPLERS + (stage - D3DVERTEXTEXTURESAMPLER0);
   return D3D9_MAX_TEXTURES;
}

static HRESULT APIENTRY
D3D9SetTextureStageState(HANDLE hDevice, CONST D3DDDIARG_TEXTURESTAGESTATE *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   const UINT idx = MapSamplerStage(pData->Stage);
   if (idx >= D3D9_MAX_TEXTURES)
      return S_OK;
   D3D9StageState &s = dev->stages[idx];
   switch (pData->State) {
   case D3DDDITSS_COLOROP:               s.color_op = pData->Value; break;
   case D3DDDITSS_COLORARG0:             s.color_arg0 = pData->Value; break;
   case D3DDDITSS_COLORARG1:             s.color_arg1 = pData->Value; break;
   case D3DDDITSS_COLORARG2:             s.color_arg2 = pData->Value; break;
   case D3DDDITSS_ALPHAOP:               s.alpha_op = pData->Value; break;
   case D3DDDITSS_ALPHAARG0:             s.alpha_arg0 = pData->Value; break;
   case D3DDDITSS_ALPHAARG1:             s.alpha_arg1 = pData->Value; break;
   case D3DDDITSS_ALPHAARG2:             s.alpha_arg2 = pData->Value; break;
   case D3DDDITSS_BUMPENVMAT00:          s.bump_mat00 = U32AsFloat(pData->Value); break;
   case D3DDDITSS_BUMPENVMAT01:          s.bump_mat01 = U32AsFloat(pData->Value); break;
   case D3DDDITSS_BUMPENVMAT10:          s.bump_mat10 = U32AsFloat(pData->Value); break;
   case D3DDDITSS_BUMPENVMAT11:          s.bump_mat11 = U32AsFloat(pData->Value); break;
   case D3DDDITSS_BUMPENVLSCALE:         s.bump_scale = U32AsFloat(pData->Value); break;
   case D3DDDITSS_BUMPENVLOFFSET:        s.bump_offset = U32AsFloat(pData->Value); break;
   case D3DDDITSS_TEXCOORDINDEX:         s.texcoord_index = pData->Value; break;
   case D3DDDITSS_TEXTURETRANSFORMFLAGS: s.tex_transform_flags = pData->Value; break;
   case D3DDDITSS_RESULTARG:             s.result_arg = pData->Value; break;
   case D3DDDITSS_CONSTANT:              s.constant_color = pData->Value; break;
   case D3DDDITSS_ADDRESSU:              s.addr_u = pData->Value; dev->samplers_dirty = true; break;
   case D3DDDITSS_ADDRESSV:              s.addr_v = pData->Value; dev->samplers_dirty = true; break;
   case D3DDDITSS_ADDRESSW:              s.addr_w = pData->Value; dev->samplers_dirty = true; break;
   case D3DDDITSS_BORDERCOLOR:           s.border_color = pData->Value; dev->samplers_dirty = true; break;
   case D3DDDITSS_MAGFILTER:             s.mag_filter = pData->Value; dev->samplers_dirty = true; break;
   case D3DDDITSS_MINFILTER:             s.min_filter = pData->Value; dev->samplers_dirty = true; break;
   case D3DDDITSS_MIPFILTER:             s.mip_filter = pData->Value; dev->samplers_dirty = true; break;
   case D3DDDITSS_MIPMAPLODBIAS:         s.mip_lod_bias = U32AsFloat(pData->Value); dev->samplers_dirty = true; break;
   case D3DDDITSS_MAXMIPLEVEL:           s.max_mip_level = pData->Value; dev->samplers_dirty = true; break;
   case D3DDDITSS_MAXANISOTROPY:         s.max_anisotropy = pData->Value; dev->samplers_dirty = true; break;
   case D3DDDITSS_SRGBTEXTURE:           s.srgb_texture = pData->Value; dev->textures_dirty = true; break;
   default: break;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetTexture(HANDLE hDevice, UINT Stage, HANDLE hTexture)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev)
      return E_INVALIDARG;
   const UINT idx = MapSamplerStage(Stage);
   if (idx < D3D9_MAX_TEXTURES) {
      dev->textures[idx] = static_cast<D3D9Resource *>(hTexture);
      dev->textures_dirty = true;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9CreatePixelShader(HANDLE hDevice, D3DDDIARG_CREATEPIXELSHADER *pData, CONST UINT *pCode)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pCode || pData->CodeSize < 8)
      return E_INVALIDARG;

   struct pipe_screen *screen = dev->adapter->screen;
   const nir_shader_compiler_options *opts = screen->nir_options[MESA_SHADER_FRAGMENT];

   D3D9Shader *sh = new D3D9Shader();
   sh->is_ps = true;
   sh->bytecode.assign(pCode, pCode + (pData->CodeSize / 4));

   char why[256] = {};
   nir_shader *nir = sm3_nir_translate(pCode, pData->CodeSize, opts, false, &sh->meta, why, sizeof(why));
   if (!nir) {
      DebugPrintf("SUNXI_D3D9[pid=%lu]: CreatePixelShader FAILED: %s\n", GetCurrentProcessId(), why);
      delete sh;
      return E_FAIL;
   }

   struct pipe_shader_state state;
   memset(&state, 0, sizeof(state));
   state.type = PIPE_SHADER_IR_NIR;
   state.ir.nir = nir;
   sh->cso = dev->pipe->create_fs_state(dev->pipe, &state);
   if (!sh->cso) {
      delete sh;
      return E_OUTOFMEMORY;
   }
   pData->ShaderHandle = sh;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetPixelShader(HANDLE hDevice, HANDLE hShader)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev)
      return E_INVALIDARG;
   dev->ps = static_cast<D3D9Shader *>(hShader);
   return S_OK;
}

static HRESULT APIENTRY
D3D9DeletePixelShader(HANDLE hDevice, HANDLE hShader)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   D3D9Shader *sh = static_cast<D3D9Shader *>(hShader);
   if (!dev || !sh)
      return S_OK;
   if (dev->ps == sh) {
      dev->ps = nullptr;
      dev->pipe->bind_fs_state(dev->pipe, dev->empty_fs);
   }
   if (sh->cso)
      dev->pipe->delete_fs_state(dev->pipe, sh->cso);
   delete sh;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetPixelShaderConst(HANDLE hDevice, CONST D3DDDIARG_SETPIXELSHADERCONST *pData, CONST FLOAT *pRegs)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pRegs)
      return E_INVALIDARG;
   if (pData->Register < D3D9_MAX_PS_CONST_F) {
      UINT cnt = MIN2(pData->Count, D3D9_MAX_PS_CONST_F - pData->Register);
      memcpy(dev->ps_const_f[pData->Register], pRegs, cnt * 16);
      dev->ps_const_dirty = true;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetPixelShaderConstI(HANDLE hDevice, CONST D3DDDIARG_SETPIXELSHADERCONSTI *pData, CONST INT *pRegs)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pRegs)
      return E_INVALIDARG;
   if (pData->Register < D3D9_MAX_CONST_I) {
      UINT cnt = MIN2(pData->Count, D3D9_MAX_CONST_I - pData->Register);
      memcpy(dev->ps_const_i[pData->Register], pRegs, cnt * 16);
      dev->ps_const_dirty = true;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetPixelShaderConstB(HANDLE hDevice, CONST D3DDDIARG_SETPIXELSHADERCONSTB *pData, CONST BOOL *pRegs)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pRegs)
      return E_INVALIDARG;
   if (pData->Register < D3D9_MAX_CONST_B) {
      UINT cnt = MIN2(pData->Count, D3D9_MAX_CONST_B - pData->Register);
      for (UINT i = 0; i < cnt; i++)
         dev->ps_const_b[pData->Register + i] = pRegs[i] ? 1u : 0u;
      dev->ps_const_dirty = true;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9CreateVertexShaderFunc(HANDLE hDevice, D3DDDIARG_CREATEVERTEXSHADERFUNC *pData, CONST UINT *pCode)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pCode || pData->Size < 8)
      return E_INVALIDARG;

   struct pipe_screen *screen = dev->adapter->screen;
   const nir_shader_compiler_options *opts = screen->nir_options[MESA_SHADER_VERTEX];

   D3D9Shader *sh = new D3D9Shader();
   sh->is_ps = false;
   sh->bytecode.assign(pCode, pCode + (pData->Size / 4));

   char why[256] = {};
   nir_shader *nir = sm3_nir_translate(pCode, pData->Size, opts, false, &sh->meta, why, sizeof(why));
   if (!nir) {
      DebugPrintf("SUNXI_D3D9[pid=%lu]: CreateVertexShaderFunc FAILED: %s\n", GetCurrentProcessId(), why);
      delete sh;
      return E_FAIL;
   }

   struct pipe_shader_state state;
   memset(&state, 0, sizeof(state));
   state.type = PIPE_SHADER_IR_NIR;
   state.ir.nir = nir;
   sh->cso = dev->pipe->create_vs_state(dev->pipe, &state);
   if (!sh->cso) {
      delete sh;
      return E_OUTOFMEMORY;
   }
   pData->ShaderHandle = sh;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetVertexShaderFunc(HANDLE hDevice, HANDLE hShader)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev)
      return E_INVALIDARG;
   dev->vs = static_cast<D3D9Shader *>(hShader);
   return S_OK;
}

static HRESULT APIENTRY
D3D9DeleteVertexShaderFunc(HANDLE hDevice, HANDLE hShader)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   D3D9Shader *sh = static_cast<D3D9Shader *>(hShader);
   if (!dev || !sh)
      return S_OK;
   if (dev->vs == sh) {
      dev->vs = nullptr;
      dev->pipe->bind_vs_state(dev->pipe, dev->empty_vs);
   }
   if (sh->cso)
      dev->pipe->delete_vs_state(dev->pipe, sh->cso);
   if (sh->cso_clip)
      dev->pipe->delete_vs_state(dev->pipe, sh->cso_clip);
   delete sh;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetVertexShaderConst(HANDLE hDevice, CONST D3DDDIARG_SETVERTEXSHADERCONST *pData, CONST VOID *pRegs)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pRegs)
      return E_INVALIDARG;
   if (pData->Register < D3D9_MAX_VS_CONST_F) {
      UINT cnt = MIN2(pData->Count, D3D9_MAX_VS_CONST_F - pData->Register);
      memcpy(dev->vs_const_f[pData->Register], pRegs, cnt * 16);
      dev->vs_const_dirty = true;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetVertexShaderConstI(HANDLE hDevice, CONST D3DDDIARG_SETVERTEXSHADERCONSTI *pData, CONST INT *pRegs)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pRegs)
      return E_INVALIDARG;
   if (pData->Register < D3D9_MAX_CONST_I) {
      UINT cnt = MIN2(pData->Count, D3D9_MAX_CONST_I - pData->Register);
      memcpy(dev->vs_const_i[pData->Register], pRegs, cnt * 16);
      dev->vs_const_dirty = true;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetVertexShaderConstB(HANDLE hDevice, CONST D3DDDIARG_SETVERTEXSHADERCONSTB *pData, CONST BOOL *pRegs)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pRegs)
      return E_INVALIDARG;
   if (pData->Register < D3D9_MAX_CONST_B) {
      UINT cnt = MIN2(pData->Count, D3D9_MAX_CONST_B - pData->Register);
      for (UINT i = 0; i < cnt; i++)
         dev->vs_const_b[pData->Register + i] = pRegs[i] ? 1u : 0u;
      dev->vs_const_dirty = true;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9CreateVertexShaderDecl(HANDLE hDevice, D3DDDIARG_CREATEVERTEXSHADERDECL *pData,
                           CONST D3DDDIVERTEXELEMENT *pElems)
{
   (void)hDevice;
   if (!pData)
      return E_INVALIDARG;
   D3D9VertexDecl *decl = new D3D9VertexDecl();
   decl->has_positiont = false;
   decl->has_normal = false;
   decl->has_diffuse = false;
   decl->has_specular = false;
   decl->texcoord_mask = 0;
   if (pElems && pData->NumVertexElements) {
      decl->elements.assign(pElems, pElems + pData->NumVertexElements);
      for (const auto &el : decl->elements) {
         if (el.Usage == D3DDECLUSAGE_POSITIONT)
            decl->has_positiont = true;
         else if (el.Usage == D3DDECLUSAGE_NORMAL && el.UsageIndex == 0)
            decl->has_normal = true;
         else if (el.Usage == D3DDECLUSAGE_COLOR && el.UsageIndex == 0)
            decl->has_diffuse = true;
         else if (el.Usage == D3DDECLUSAGE_COLOR && el.UsageIndex == 1)
            decl->has_specular = true;
         else if (el.Usage == D3DDECLUSAGE_TEXCOORD && el.UsageIndex < D3D9_MAX_STAGES)
            decl->texcoord_mask |= (uint8_t)(1u << el.UsageIndex);
      }
   }
   pData->ShaderHandle = decl;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetVertexShaderDecl(HANDLE hDevice, HANDLE hDecl)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev)
      return E_INVALIDARG;
   dev->vdecl = static_cast<D3D9VertexDecl *>(hDecl);
   return S_OK;
}

static HRESULT APIENTRY
D3D9DeleteVertexShaderDecl(HANDLE hDevice, HANDLE hDecl)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   D3D9VertexDecl *decl = static_cast<D3D9VertexDecl *>(hDecl);
   if (dev && dev->vdecl == decl)
      dev->vdecl = nullptr;
   delete decl;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetStreamSource(HANDLE hDevice, CONST D3DDDIARG_SETSTREAMSOURCE *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || pData->Stream >= D3D9_MAX_STREAMS)
      return E_INVALIDARG;
   D3D9StreamBinding &sb = dev->streams[pData->Stream];
   sb.vb = static_cast<D3D9Resource *>(pData->hVertexBuffer);
   sb.offset = pData->Offset;
   sb.stride = pData->Stride;
   sb.um_ptr = nullptr;
   sb.is_um = false;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetStreamSourceUm(HANDLE hDevice, CONST D3DDDIARG_SETSTREAMSOURCEUM *pData, CONST VOID *pUM)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || pData->Stream >= D3D9_MAX_STREAMS)
      return E_INVALIDARG;
   D3D9StreamBinding &sb = dev->streams[pData->Stream];
   sb.vb = nullptr;
   sb.offset = 0;
   sb.stride = pData->Stride;
   sb.um_ptr = pUM;
   sb.is_um = (pUM != nullptr);
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetStreamSourceFreq(HANDLE hDevice, CONST D3DDDIARG_SETSTREAMSOURCEFREQ *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || pData->Stream >= D3D9_MAX_STREAMS)
      return E_INVALIDARG;
   dev->streams[pData->Stream].freq = pData->Divider;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetIndices(HANDLE hDevice, CONST D3DDDIARG_SETINDICES *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   dev->ib = static_cast<D3D9Resource *>(pData->hIndexBuffer);
   dev->ib_stride = pData->Stride;
   dev->ib_um_ptr = nullptr;
   dev->ib_is_um = false;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetIndicesUm(HANDLE hDevice, UINT Stride, CONST VOID *pUM)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev)
      return E_INVALIDARG;
   dev->ib = nullptr;
   dev->ib_stride = Stride;
   dev->ib_um_ptr = pUM;
   dev->ib_is_um = (pUM != nullptr);
   return S_OK;
}

static HRESULT APIENTRY
D3D9DrawPrimitive(HANDLE hDevice, CONST D3DDDIARG_DRAWPRIMITIVE *pData, CONST UINT *)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   IssueDrawNonIndexed(dev, pData->PrimitiveType, pData->VStart, pData->PrimitiveCount, 0);
   return S_OK;
}

static HRESULT APIENTRY
D3D9DrawPrimitive2(HANDLE hDevice, CONST D3DDDIARG_DRAWPRIMITIVE2 *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   IssueDrawNonIndexed(dev, pData->PrimitiveType, 0, pData->PrimitiveCount, pData->FirstVertexOffset);
   return S_OK;
}

static HRESULT APIENTRY
D3D9DrawIndexedPrimitive(HANDLE hDevice, CONST D3DDDIARG_DRAWINDEXEDPRIMITIVE *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   IssueDrawIndexed(dev, pData->PrimitiveType, pData->BaseVertexIndex, pData->MinIndex,
                    pData->NumVertices, pData->StartIndex, pData->PrimitiveCount, 0);
   return S_OK;
}

static HRESULT APIENTRY
D3D9DrawIndexedPrimitive2(HANDLE hDevice, CONST D3DDDIARG_DRAWINDEXEDPRIMITIVE2 *pData,
                           UINT IndexSize, CONST VOID *pIndices, CONST UINT *)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   const UINT stride = IndexSize ? IndexSize : (dev->ib_stride ? dev->ib_stride : 2);
   const UINT s0_stride = dev->streams[0].stride ? dev->streams[0].stride : 1;
   INT base_vert = 0;
   UINT extra_off = 0;
   if (pData->BaseVertexOffset >= 0 && (pData->BaseVertexOffset % (INT)s0_stride) == 0) {
      base_vert = pData->BaseVertexOffset / (INT)s0_stride;
   } else if (pData->BaseVertexOffset >= 0) {
      extra_off = (UINT)pData->BaseVertexOffset;
   } else {
      base_vert = pData->BaseVertexOffset / (INT)s0_stride;
   }

   bool saved_um = dev->ib_is_um;
   const void *saved_ptr = dev->ib_um_ptr;
   UINT saved_stride = dev->ib_stride;
   if (pIndices) {
      dev->ib_is_um = true;
      dev->ib_um_ptr = pIndices;
      dev->ib_stride = stride;
   }
   IssueDrawIndexed(dev, pData->PrimitiveType, base_vert, pData->MinIndex,
                    pData->NumVertices, pData->StartIndexOffset / stride,
                    pData->PrimitiveCount, extra_off);
   if (pIndices) {
      dev->ib_is_um = saved_um;
      dev->ib_um_ptr = saved_ptr;
      dev->ib_stride = saved_stride;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetTransform(HANDLE hDevice, CONST D3DDDIARG_SETTRANSFORM *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   switch ((UINT)pData->TransformType) {
   case D3DTS_VIEW:       dev->view = pData->Matrix; break;
   case D3DTS_PROJECTION: dev->proj = pData->Matrix; break;
   case D3DTS_WORLD:      dev->world = pData->Matrix; break;
   default:
      if ((UINT)pData->TransformType >= D3DTS_TEXTURE0 &&
          (UINT)pData->TransformType <= D3DTS_TEXTURE7) {
         dev->tex_mat[(UINT)pData->TransformType - D3DTS_TEXTURE0] = pData->Matrix;
      }
      break;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9MultiplyTransform(HANDLE hDevice, CONST D3DDDIARG_MULTIPLYTRANSFORM *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3DMATRIX *target = nullptr;
   switch ((UINT)pData->TransformType) {
   case D3DTS_VIEW:       target = &dev->view; break;
   case D3DTS_PROJECTION: target = &dev->proj; break;
   case D3DTS_WORLD:      target = &dev->world; break;
   default:
      if ((UINT)pData->TransformType >= D3DTS_TEXTURE0 &&
          (UINT)pData->TransformType <= D3DTS_TEXTURE7)
         target = &dev->tex_mat[(UINT)pData->TransformType - D3DTS_TEXTURE0];
      break;
   }
   if (target) {
      D3DMATRIX res;
      Mat4Mul(&res, &pData->Matrix, target);
      *target = res;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetViewport(HANDLE hDevice, CONST D3DDDIARG_VIEWPORTINFO *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   dev->viewport = *pData;
   dev->vp_dirty = true;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetZRange(HANDLE hDevice, CONST D3DDDIARG_ZRANGE *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   dev->zrange = *pData;
   dev->vp_dirty = true;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetScissorRect(HANDLE hDevice, CONST RECT *pRect)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pRect)
      return E_INVALIDARG;
   dev->scissor = *pRect;
   dev->scissor_dirty = true;
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetMaterial(HANDLE hDevice, CONST D3DDDIARG_SETMATERIAL *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   dev->material = *pData;
   return S_OK;
}

static HRESULT APIENTRY
D3D9CreateLight(HANDLE hDevice, CONST D3DDDIARG_CREATELIGHT *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   if (pData->Index < D3D9_MAX_LIGHTS) {
      dev->lights[pData->Index].created = true;
      dev->lights[pData->Index].enabled = false;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9DestroyLight(HANDLE hDevice, CONST D3DDDIARG_DESTROYLIGHT *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   if (pData->Index < D3D9_MAX_LIGHTS) {
      dev->lights[pData->Index].created = false;
      dev->lights[pData->Index].enabled = false;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetLight(HANDLE hDevice, CONST D3DDDIARG_SETLIGHT *pData, CONST D3DDDI_LIGHT *pLight)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   if (pData->Index >= D3D9_MAX_LIGHTS)
      return S_OK;
   D3D9LightSlot &slot = dev->lights[pData->Index];
   switch (pData->DataType) {
   case D3DDDI_SETLIGHT_ENABLE:  slot.enabled = true; break;
   case D3DDDI_SETLIGHT_DISABLE: slot.enabled = false; break;
   case D3DDDI_SETLIGHT_DATA:
      if (pLight) {
         slot.data = *pLight;
         slot.created = true;
      }
      break;
   default:
      break;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetClipPlane(HANDLE hDevice, CONST D3DDDIARG_SETCLIPPLANE *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   if (pData->Index < D3D9_MAX_CLIP_PLANES)
      memcpy(dev->clip_planes[pData->Index], pData->Plane, 16);
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetRenderTarget(HANDLE hDevice, CONST D3DDDIARG_SETRENDERTARGET *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || pData->RenderTargetIndex >= D3D9_MAX_RTS)
      return E_INVALIDARG;
   dev->rts[pData->RenderTargetIndex] = static_cast<D3D9Resource *>(pData->hRenderTarget);
   dev->rt_subres[pData->RenderTargetIndex] = pData->SubResourceIndex;
   dev->fb_dirty = true;
   dev->rast_dirty = true;
   if (pData->RenderTargetIndex == 0 && dev->rts[0]) {
      unsigned level = 0, layer = 0;
      SubresToLevelLayer(dev->rts[0], pData->SubResourceIndex, &level, &layer);
      dev->viewport.X = 0;
      dev->viewport.Y = 0;
      dev->viewport.Width = u_minify(dev->rts[0]->width, level);
      dev->viewport.Height = u_minify(dev->rts[0]->height, level);
      dev->vp_dirty = true;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9SetDepthStencil(HANDLE hDevice, CONST D3DDDIARG_SETDEPTHSTENCIL *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   dev->ds = static_cast<D3D9Resource *>(pData->hZBuffer);
   dev->ds_subres = 0;
   dev->fb_dirty = true;
   dev->dsa_dirty = true;
   return S_OK;
}

extern "C" bool pvr_native_clear_rect(struct pipe_context *ctx, struct pipe_resource *resource, unsigned level, unsigned layer,
                                      unsigned format, const union pipe_color_union *color,
                                      unsigned x, unsigned y, unsigned width, unsigned height);

static void
D3D9ClearSurfaceColor(D3D9Device *dev, D3D9Resource *dst, UINT subres,
                      const union pipe_color_union *color,
                      unsigned x, unsigned y, unsigned w, unsigned h, bool srgb)
{
   if (!dev || !dst || !dst->res || w == 0 || h == 0)
      return;
   unsigned level = 0, layer = 0;
   SubresToLevelLayer(dst, subres, &level, &layer);
   const unsigned lw = u_minify(dst->width, level);
   const unsigned lh = u_minify(dst->height, level);
   if (x >= lw || y >= lh)
      return;
   w = MIN2(w, lw - x);
   h = MIN2(h, lh - y);

   enum pipe_format fmt = D3D9FormatToPipe(dst->d3d_format, srgb);
   if (fmt == PIPE_FORMAT_NONE)
      fmt = dst->res->format;

   if (dev->pipe->clear_render_target) {
      struct pipe_surface surf;
      memset(&surf, 0, sizeof(surf));
      pipe_resource_reference(&surf.texture, dst->res);
      surf.format = fmt;
      surf.level = level;
      surf.first_layer = layer;
      surf.last_layer = layer;
      dev->pipe->clear_render_target(dev->pipe, &surf, color, x, y, w, h, false);
      pipe_resource_reference(&surf.texture, NULL);
      return;
   }

   if (x == 0 && y == 0 && w >= lw && h >= lh) {
      struct pipe_surface surf;
      memset(&surf, 0, sizeof(surf));
      pipe_resource_reference(&surf.texture, dst->res);
      surf.format = fmt;
      surf.level = level;
      surf.first_layer = layer;
      surf.last_layer = layer;
      struct pipe_framebuffer_state fb;
      memset(&fb, 0, sizeof(fb));
      fb.width = lw;
      fb.height = lh;
      fb.layers = 1;
      fb.nr_cbufs = 1;
      fb.cbufs[0] = surf;
      dev->pipe->set_framebuffer_state(dev->pipe, &fb);
      dev->pipe->clear(dev->pipe, PIPE_CLEAR_COLOR0, 0xffffffffu, 0xffu, NULL, color, 0.0, 0);
      pipe_resource_reference(&surf.texture, NULL);
      dev->fb_dirty = true;
      return;
   }

   if (dev->adapter->is_pvr_native &&
       pvr_native_clear_rect(dev->pipe, dst->res, level, layer, fmt, color, x, y, w, h))
      return;

   /* Compressed or multisampled images (pvr_native). */
   struct pipe_box box;
   box.x = (int)x; box.y = (int)y; box.z = (int)layer;
   box.width = (int)w; box.height = (int)h; box.depth = 1;
   struct pipe_transfer *xfer = nullptr;
   uint8_t *map = (uint8_t *)dev->pipe->texture_map(dev->pipe, dst->res, level, PIPE_MAP_WRITE, &box, &xfer);
   if (map && xfer) {
      union util_color uc;
      util_pack_color(color->f, fmt, &uc);
      util_fill_rect(map, fmt, xfer->stride, 0, 0, w, h, &uc);
      pipe_texture_unmap(dev->pipe, xfer);
   }
}

static void
D3D9ClearSurfaceDepthStencil(D3D9Device *dev, D3D9Resource *dst, UINT subres,
                             unsigned ds_mask, double depth, unsigned stencil,
                             unsigned x, unsigned y, unsigned w, unsigned h)
{
   if (!dev || !dst || !dst->res || !ds_mask || w == 0 || h == 0)
      return;
   unsigned level = 0, layer = 0;
   SubresToLevelLayer(dst, subres, &level, &layer);
   const unsigned lw = u_minify(dst->width, level);
   const unsigned lh = u_minify(dst->height, level);
   if (x >= lw || y >= lh)
      return;
   w = MIN2(w, lw - x);
   h = MIN2(h, lh - y);

   struct pipe_surface surf;
   memset(&surf, 0, sizeof(surf));
   pipe_resource_reference(&surf.texture, dst->res);
   surf.format = dst->res->format;
   surf.level = level;
   surf.first_layer = layer;
   surf.last_layer = layer;

   if (dev->pipe->clear_depth_stencil) {
      dev->pipe->clear_depth_stencil(dev->pipe, &surf, ds_mask, depth, stencil, x, y, w, h, false);
   } else {
      struct pipe_framebuffer_state fb;
      memset(&fb, 0, sizeof(fb));
      fb.width = lw;
      fb.height = lh;
      fb.layers = 1;
      fb.zsbuf = surf;
      dev->pipe->set_framebuffer_state(dev->pipe, &fb);
      union pipe_color_union zero = {};
      struct pipe_scissor_state sc;
      sc.minx = x; sc.miny = y; sc.maxx = x + w; sc.maxy = y + h;
      const bool full = (x == 0 && y == 0 && w >= lw && h >= lh);
      dev->pipe->clear(dev->pipe, ds_mask, 0, 0xffu, full ? NULL : &sc, &zero, depth, stencil);
      dev->fb_dirty = true;
   }
   pipe_resource_reference(&surf.texture, NULL);
}

static HRESULT APIENTRY
D3D9Clear(HANDLE hDevice, CONST D3DDDIARG_CLEAR *pData, UINT NumRects, CONST RECT *pRects)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;

   SyncFramebuffer(dev);
   SyncViewportAndScissor(dev);

   unsigned buffers = 0;
   if (pData->Flags & D3DCLEAR_TARGET) {
      for (unsigned i = 0; i < D3D9_MAX_RTS; i++) {
         if (dev->rts[i] && dev->rts[i]->res)
            buffers |= (PIPE_CLEAR_COLOR0 << i);
      }
   }
   if ((pData->Flags & D3DCLEAR_ZBUFFER) && dev->ds && dev->ds->res)
      buffers |= PIPE_CLEAR_DEPTH;
   if ((pData->Flags & D3DCLEAR_STENCIL) && dev->ds && dev->ds->res)
      buffers |= PIPE_CLEAR_STENCIL;
   if (!buffers)
      return S_OK;

   union pipe_color_union color;
   D3DColorToFloat4(pData->FillColor, color.f);

   const UINT fb_w = dev->rts[0] ? dev->rts[0]->width : (dev->ds ? dev->ds->width : 0u);
   const UINT fb_h = dev->rts[0] ? dev->rts[0]->height : (dev->ds ? dev->ds->height : 0u);

   auto clearSubRect = [&](unsigned x, unsigned y, unsigned w, unsigned h) {
      if (w == 0 || h == 0)
         return;
      if (pData->Flags & D3DCLEAR_TARGET) {
         const bool srgb = dev->rs[D3DDDIRS_SRGBWRITEENABLE] != 0;
         for (unsigned i = 0; i < D3D9_MAX_RTS; i++) {
            if (dev->rts[i] && dev->rts[i]->res)
               D3D9ClearSurfaceColor(dev, dev->rts[i], dev->rt_subres[i], &color, x, y, w, h, srgb);
         }
      }
      const unsigned ds_mask = ((pData->Flags & D3DCLEAR_ZBUFFER) ? PIPE_CLEAR_DEPTH : 0u) |
                               ((pData->Flags & D3DCLEAR_STENCIL) ? PIPE_CLEAR_STENCIL : 0u);
      if (ds_mask && dev->ds && dev->ds->res) {
         D3D9ClearSurfaceDepthStencil(dev, dev->ds, dev->ds_subres, ds_mask,
                                      pData->FillDepth, pData->FillStencil & 0xffu, x, y, w, h);
      }
   };

   /* Determine effective clip rect; D3D9 windowed Clear(0, NULL) often arrives
    * from d3d9.dll as NumRects=1 covering the full backbuffer. */
   struct pipe_scissor_state sc;
   sc.minx = dev->viewport.X;
   sc.miny = dev->viewport.Y;
   sc.maxx = dev->viewport.Width ? (dev->viewport.X + dev->viewport.Width) : fb_w;
   sc.maxy = dev->viewport.Height ? (dev->viewport.Y + dev->viewport.Height) : fb_h;
   if (dev->rs[D3DDDIRS_SCISSORTESTENABLE]) {
      sc.minx = MAX2(sc.minx, (unsigned)MAX2(0, (int)dev->scissor.left));
      sc.miny = MAX2(sc.miny, (unsigned)MAX2(0, (int)dev->scissor.top));
      sc.maxx = MIN2(sc.maxx, (unsigned)MAX2(0, (int)dev->scissor.right));
      sc.maxy = MIN2(sc.maxy, (unsigned)MAX2(0, (int)dev->scissor.bottom));
   }

   if (NumRects == 0 || !pRects) {
      const bool full = (fb_w > 0 && fb_h > 0 && sc.minx == 0 && sc.miny == 0 &&
                         sc.maxx >= fb_w && sc.maxy >= fb_h);
      if (full) {
         dev->pipe->clear(dev->pipe, buffers, 0xffffffffu, 0xffu, NULL, &color,
                          pData->FillDepth, pData->FillStencil & 0xffu);
      } else if (sc.maxx > sc.minx && sc.maxy > sc.miny) {
         clearSubRect(sc.minx, sc.miny, sc.maxx - sc.minx, sc.maxy - sc.miny);
      }
   } else if (NumRects == 1 &&
              pRects[0].left <= 0 && pRects[0].top <= 0 &&
              (UINT)MAX2(0, (int)pRects[0].right) >= fb_w &&
              (UINT)MAX2(0, (int)pRects[0].bottom) >= fb_h &&
              fb_w > 0 && fb_h > 0 && sc.minx == 0 && sc.miny == 0 &&
              sc.maxx >= fb_w && sc.maxy >= fb_h) {
      dev->pipe->clear(dev->pipe, buffers, 0xffffffffu, 0xffu, NULL, &color,
                       pData->FillDepth, pData->FillStencil & 0xffu);
   } else {
      for (UINT i = 0; i < NumRects; i++) {
         const unsigned x0 = MAX2(sc.minx, (unsigned)MAX2(0, (int)pRects[i].left));
         const unsigned y0 = MAX2(sc.miny, (unsigned)MAX2(0, (int)pRects[i].top));
         const unsigned x1 = MIN2(sc.maxx, (unsigned)MAX2(0, (int)pRects[i].right));
         const unsigned y1 = MIN2(sc.maxy, (unsigned)MAX2(0, (int)pRects[i].bottom));
         if (x1 > x0 && y1 > y0)
            clearSubRect(x0, y0, x1 - x0, y1 - y0);
      }
   }
   return S_OK;
}

/* ======================================================================== */
/* Resource Creation, Mapping, Blitting, Presenting                         */
/* ======================================================================== */

static HRESULT
CreateResourceCommon(D3D9Device *dev, D3DDDIARG_CREATERESOURCE *pData)
{
   if (!dev || !pData || !pData->pSurfList || pData->SurfCount == 0)
      return E_INVALIDARG;

   struct pipe_screen *screen = dev->adapter->screen;
   const D3DDDI_RESOURCEFLAGS flags = pData->Flags;
   const D3DDDI_SURFACEINFO &s0 = pData->pSurfList[0];

   D3D9Resource *r = new D3D9Resource();
   r->hRTResource = pData->hResource;
   r->d3d_format = pData->Format;
   r->pool = pData->Pool;
   r->flags = flags;
   r->width = MAX2(s0.Width, 1u);
   r->height = MAX2(s0.Height, 1u);
   r->depth = MAX2(s0.Depth, 1u);
   r->mip_levels = MAX2(pData->MipLevels, 1u);
   r->surf_count = pData->SurfCount;
   r->samples = (UINT)pData->MultisampleType > 1 ? (UINT)pData->MultisampleType : 1u;
   r->fvf = pData->Fvf;
   /* GPU-written presents only for a swap chain whose buffers are discarded: with D3DSWAPEFFECT_COPY a present can
    * show a part of the buffer, which only the kernel driver sees; the GPU would have put all of it into the window. */
   r->gpu_dst_fail = flags.DiscardRenderTarget ? 0 : 4;
   r->is_buffer = (flags.VertexBuffer || flags.IndexBuffer);
   r->is_cube = (flags.CubeMap != 0);
   r->is_volume = (flags.Volume != 0);
   r->wddm_primary = (flags.Primary != 0);
   r->wddm_shared = (flags.SharedResource != 0);
   r->transfers.resize(MAX2(pData->SurfCount, 1u), nullptr);

   /* DXVA2 compressed decode buffers: CPU-backed staging only (zero GPU BO overhead). */
   const bool is_dxva_comp_buf =
      (flags.DecodeCompressedBuffer != 0) ||
      (pData->Format >= D3DDDIFMT_DXVACOMPBUFFER_BASE && pData->Format <= D3DDDIFMT_DXVACOMPBUFFER_MAX);
   if (is_dxva_comp_buf) {
      r->is_decode_buf = true;
      r->is_buffer = true;
      r->pipe_format = PIPE_FORMAT_R8_UNORM;
      const size_t sz = MAX2((size_t)r->width * MAX2(r->height, 1u), 16u);
      r->cpu_shadow.assign(sz, 0);
      pData->hResource = r;
      return S_OK;
   }

   const bool is_nv12 = (pData->Format == static_cast<D3DDDIFORMAT>(0x3231564Eu));
   const bool is_p010 = (pData->Format == static_cast<D3DDDIFORMAT>(0x30313050u));

   struct pipe_resource templ;
   memset(&templ, 0, sizeof(templ));

   if (is_nv12 || is_p010) {
      /* Planar YUV surface (NV12 or P010): single stacked linear R8/R16 texture
       * matching Resource.cpp / sunxi_dxva_*.c layout: slice k starts at
       * k * stride * (height * 3 / 2). */
      if ((r->width & 1u) || (r->height & 1u) || r->surf_count > 128u) {
         delete r;
         return E_INVALIDARG;
      }
      r->is_nv12 = true;
      r->nv12_bpc = is_p010 ? 2u : 1u;
      r->nv12_height = r->height;
      r->nv12_slices = r->surf_count;
      r->pipe_format = is_p010 ? PIPE_FORMAT_R16_UNORM : PIPE_FORMAT_R8_UNORM;
      templ.target = PIPE_TEXTURE_2D;
      templ.format = r->pipe_format;
      templ.width0 = r->width;
      templ.height0 = (r->height * 3u / 2u) * r->surf_count;
      templ.depth0 = 1;
      templ.array_size = 1;
      templ.last_level = 0;
      templ.usage = PIPE_USAGE_DEFAULT;
      templ.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR;
   } else if (r->is_buffer) {
      templ.target = PIPE_BUFFER;
      templ.format = PIPE_FORMAT_R8_UNORM;
      templ.width0 = r->width;
      templ.height0 = 1;
      templ.depth0 = 1;
      templ.array_size = 1;
      templ.usage = flags.Dynamic ? PIPE_USAGE_STREAM : PIPE_USAGE_DEFAULT;
      templ.bind = (flags.VertexBuffer ? PIPE_BIND_VERTEX_BUFFER : 0) |
                   (flags.IndexBuffer ? PIPE_BIND_INDEX_BUFFER : 0);
      r->pipe_format = PIPE_FORMAT_R8_UNORM;
   } else {
      enum pipe_format pf = D3D9FormatToPipe(pData->Format, false);
      if (pf == PIPE_FORMAT_NONE)
         pf = PIPE_FORMAT_B8G8R8A8_UNORM;

      /* Check native BC/DXT support; emulate via RGBA8 if unsupported. */
      if (util_format_is_compressed(pf) &&
          !screen->is_format_supported(screen, pf, r->is_cube ? PIPE_TEXTURE_CUBE : PIPE_TEXTURE_2D,
                                       0, 0, PIPE_BIND_SAMPLER_VIEW)) {
         r->bc_emul = true;
         pf = PIPE_FORMAT_R8G8B8A8_UNORM;
      }
      r->pipe_format = pf;

      templ.target = r->is_cube ? PIPE_TEXTURE_CUBE :
                     (r->is_volume ? PIPE_TEXTURE_3D : PIPE_TEXTURE_2D);
      templ.format = pf;
      templ.width0 = r->width;
      templ.height0 = r->height;
      templ.depth0 = r->is_volume ? r->depth : 1;
      templ.array_size = r->is_cube ? 6 : 1;
      templ.last_level = r->mip_levels > 0 ? r->mip_levels - 1 : 0;
      templ.nr_samples = r->samples > 1 ? r->samples : 0;
      templ.nr_storage_samples = templ.nr_samples;
      templ.usage = flags.Dynamic ? PIPE_USAGE_STREAM : PIPE_USAGE_DEFAULT;

      const bool is_depth_tex =
         (pData->Format == static_cast<D3DDDIFORMAT>(0x5A544E49u) /* INTZ */) ||
         (pData->Format == static_cast<D3DDDIFORMAT>(0x34324644u) /* DF24 */) ||
         (pData->Format == static_cast<D3DDDIFORMAT>(0x36314644u) /* DF16 */);
      if (flags.ZBuffer || util_format_is_depth_or_stencil(pf)) {
         templ.bind = PIPE_BIND_DEPTH_STENCIL;
         if (flags.Texture || is_depth_tex) {
            templ.bind |= PIPE_BIND_SAMPLER_VIEW;
            templ.flags |= PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY;
         }
      } else {
         templ.bind = PIPE_BIND_SAMPLER_VIEW;
         if (flags.RenderTarget || flags.Primary || flags.SharedResource ||
             flags.VideoProcessRenderTarget || (!flags.Texture && !flags.ZBuffer)) {
            if (screen->is_format_supported(screen, pf, templ.target, templ.nr_samples,
                                            templ.nr_storage_samples, PIPE_BIND_RENDER_TARGET)) {
               templ.bind |= PIPE_BIND_RENDER_TARGET;
            }
         }
      }

      /* Request linear G2D-accessible BO for presentable/primary/shared 32bpp 2D surfaces. */
      const bool presentable = flags.Primary || flags.SharedResource || flags.RenderTarget;
      if (dev->adapter->is_pvr_native && presentable && templ.target == PIPE_TEXTURE_2D &&
          templ.last_level == 0 && templ.nr_samples <= 1 &&
          util_format_get_blocksize(pf) == 4 && !util_format_is_depth_or_stencil(pf)) {
         /* A back buffer (a render target that is no texture) has to be plain rows: a
          * twiddled one cannot be offered, and each present read it back with the CPU. */
         if (flags.SharedResource || flags.Primary || !flags.Texture)
            templ.bind |= PIPE_BIND_SHARED;
         templ.flags |= D3D9_RESOURCE_FLAG_ENGINE;
      }

      /* The GPU side of a system memory surface (GetRenderTargetData, UpdateSurface): only copies
       * and the CPU touch it. Plain rows in a cached mapping, as a D3D11 staging texture: read
       * through a write-combined one a 1080p frame took 50 ms. */
      if (s0.pSysMem && dev->adapter->is_pvr_native && templ.target == PIPE_TEXTURE_2D && !templ.last_level &&
          templ.nr_samples <= 1 && !flags.Texture && !presentable && !util_format_is_depth_or_stencil(pf) &&
          !util_format_is_compressed(pf)) {
         templ.usage = PIPE_USAGE_STAGING;
         templ.bind |= PIPE_BIND_LINEAR;
      }
   }

   r->res = screen->resource_create(screen, &templ);
   if (!r->res) {
      DebugPrintf("SUNXI_D3D9[pid=%lu]: resource_create FAILED %ux%u fmt=%u flags=0x%x\n",
                  GetCurrentProcessId(), r->width, r->height, (unsigned)pData->Format, flags.Value);
      delete r;
      return E_OUTOFMEMORY;
   }

   /* Record caller-supplied system memory pointers (D3DPOOL_SYSTEMMEM) and
    * upload initial contents if supplied. */
   r->sysmem_surfs.resize(r->surf_count);
   memset(r->sysmem_surfs.data(), 0, r->surf_count * sizeof(D3D9Resource::SysMemSurf));
   for (UINT si = 0; si < pData->SurfCount; si++) {
      const D3DDDI_SURFACEINFO &s = pData->pSurfList[si];
      if (s.pSysMem) {
         r->has_sysmem = true;
         r->sysmem_surfs[si].ptr = const_cast<void *>(s.pSysMem);
         r->sysmem_surfs[si].pitch = s.SysMemPitch;
         r->sysmem_surfs[si].slice_pitch = s.SysMemSlicePitch;
         r->sysmem_surfs[si].width = MAX2(s.Width, 1u);
         r->sysmem_surfs[si].height = MAX2(s.Height, 1u);
         r->sysmem_surfs[si].depth = r->is_volume ? MAX2(s.Depth, 1u) : 1u;
      }
   }

   if (r->is_buffer && s0.pSysMem) {
      struct pipe_box box;
      u_box_1d(0, r->width, &box);
      struct pipe_transfer *xfer = nullptr;
      void *dst = dev->pipe->buffer_map(dev->pipe, r->res, 0,
                                        PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED, &box, &xfer);
      if (dst && xfer) {
         memcpy(dst, s0.pSysMem, r->width);
         pipe_buffer_unmap(dev->pipe, xfer);
      }
   } else if (!r->is_buffer && !r->bc_emul) {
      for (UINT si = 0; si < pData->SurfCount; si++) {
         const D3DDDI_SURFACEINFO &s = pData->pSurfList[si];
         if (!s.pSysMem)
            continue;
         unsigned level = 0, layer = 0;
         SubresToLevelLayer(r, si, &level, &layer);
         struct pipe_box box;
         box.x = 0; box.y = 0; box.z = (int)layer;
         box.width = MAX2(s.Width, 1u);
         box.height = MAX2(s.Height, 1u);
         box.depth = r->is_volume ? MAX2(s.Depth, 1u) : 1;
         struct pipe_transfer *xfer = nullptr;
         uint8_t *dst = (uint8_t *)dev->pipe->texture_map(
            dev->pipe, r->res, level, PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED, &box, &xfer);
         if (dst && xfer) {
            const uint8_t *src = static_cast<const uint8_t *>(s.pSysMem);
            for (int z = 0; z < box.depth; z++) {
               util_copy_rect(dst + (size_t)z * xfer->layer_stride, r->pipe_format,
                              xfer->stride, 0, 0, box.width, box.height,
                              src + (size_t)z * s.SysMemSlicePitch, (int)s.SysMemPitch, 0, 0);
            }
            pipe_texture_unmap(dev->pipe, xfer);
         }
      }
   }

   /* Create WDDM allocation for Primary, Shared, or RenderTarget surfaces so
    * dxgkrnl / DWM can Present and compose them. */
   const bool need_wddm = !r->is_buffer && !r->is_nv12 && dev->has_wddm_context && dev->callbacks.pfnAllocateCb &&
                          (flags.Primary || flags.SharedResource || flags.RenderTarget);
   if (need_wddm) {
      const UINT bpp = D3D9FormatBpp(pData->Format);
      const UINT pitch = align(r->width * bpp, 64u);
      const uint64_t sz = (uint64_t)pitch * r->height;

      SUNXI_WDDM_ALLOC_PRIV priv;
      memset(&priv, 0, sizeof(priv));
      priv.magic = SUNXI_WDDM_ALLOC_MAGIC;
      priv.flags = (flags.Primary ? SUNXI_WDDM_ALLOC_PRIMARY : 0u) |
                   (flags.SharedResource ? SUNXI_WDDM_ALLOC_SHARED : 0u) |
                   SUNXI_WDDM_ALLOC_PRESENTABLE;
      priv.width = r->width;
      priv.height = r->height;
      priv.pitch = pitch;
      priv.dxgi_format = D3D9FormatToDxgi(pData->Format);
      priv.d3dddi_format = (uint32_t)pData->Format;
      priv.mip_levels = r->mip_levels;
      priv.array_size = 1;
      priv.vidpn_source_id = flags.Primary ? pData->VidPnSourceId : 0u;
      priv.size_bytes = sz;
      priv.share_token = D3D9NewShareToken();

      D3DDDI_ALLOCATIONINFO allocInfo;
      memset(&allocInfo, 0, sizeof(allocInfo));
      allocInfo.pPrivateDriverData = &priv;
      allocInfo.PrivateDriverDataSize = sizeof(priv);
      if (flags.Primary) {
         allocInfo.Flags.Primary = 1;
         allocInfo.VidPnSourceId = pData->VidPnSourceId;
      }

      D3DDDICB_ALLOCATE allocCb;
      memset(&allocCb, 0, sizeof(allocCb));
      allocCb.hResource = pData->hResource;
      allocCb.NumAllocations = 1;
      allocCb.pAllocationInfo = &allocInfo;

      HRESULT hr = dev->callbacks.pfnAllocateCb(dev->hRTDevice, &allocCb);
      if (SUCCEEDED(hr) && allocInfo.hAllocation != 0) {
         r->hKMResource = allocCb.hKMResource;
         r->hAllocation = allocInfo.hAllocation;
         r->wddm_pitch = pitch;
         r->share_token = priv.share_token;
         D3D9MakeResident(dev, allocInfo.hAllocation);
         if ((templ.flags & D3D9_RESOURCE_FLAG_ENGINE) && r->share_token) {
            r->zc_exported = pvr_native_share_export(dev->pipe, r->res, r->share_token);
         }
      } else if (flags.Primary) {
         pipe_resource_reference(&r->res, NULL);
         delete r;
         return E_OUTOFMEMORY;
      }
   }

   pData->hResource = r;
   return S_OK;
}

static HRESULT APIENTRY
D3D9CreateResource(HANDLE hDevice, D3DDDIARG_CREATERESOURCE *pData)
{
   return CreateResourceCommon(static_cast<D3D9Device *>(hDevice), pData);
}

static void
D3D9UploadSysMemToPipe(D3D9Device *dev, D3D9Resource *r, UINT sub_only)
{
   if (!dev || !r || !r->has_sysmem || !r->res || r->bc_emul)
      return;
   if (r->is_buffer) {
      if (r->sysmem_surfs.empty() || !r->sysmem_surfs[0].ptr)
         return;
      struct pipe_box box;
      u_box_1d(0, r->width, &box);
      struct pipe_transfer *xfer = nullptr;
      void *dst = dev->pipe->buffer_map(dev->pipe, r->res, 0, PIPE_MAP_WRITE, &box, &xfer);
      if (dst && xfer) {
         memcpy(dst, r->sysmem_surfs[0].ptr, r->width);
         pipe_buffer_unmap(dev->pipe, xfer);
      }
      return;
   }
   const UINT first = (sub_only < r->sysmem_surfs.size()) ? sub_only : 0u;
   const UINT last  = (sub_only < r->sysmem_surfs.size()) ? (sub_only + 1u) : (UINT)r->sysmem_surfs.size();
   for (UINT si = first; si < last; si++) {
      const auto &s = r->sysmem_surfs[si];
      if (!s.ptr)
         continue;
      unsigned level = 0, layer = 0;
      SubresToLevelLayer(r, si, &level, &layer);
      struct pipe_box box;
      box.x = 0; box.y = 0; box.z = (int)layer;
      box.width = MAX2(s.width, 1u);
      box.height = MAX2(s.height, 1u);
      box.depth = r->is_volume ? MAX2(s.depth, 1u) : 1;
      struct pipe_transfer *xfer = nullptr;
      uint8_t *dst = (uint8_t *)dev->pipe->texture_map(
         dev->pipe, r->res, level, PIPE_MAP_WRITE, &box, &xfer);
      if (dst && xfer) {
         const uint8_t *src = static_cast<const uint8_t *>(s.ptr);
         for (int z = 0; z < box.depth; z++) {
            util_copy_rect(dst + (size_t)z * xfer->layer_stride, r->pipe_format,
                           xfer->stride, 0, 0, box.width, box.height,
                           src + (size_t)z * s.slice_pitch, (int)s.pitch, 0, 0);
         }
         pipe_texture_unmap(dev->pipe, xfer);
      }
   }
}

static void
D3D9DownloadPipeToSysMem(D3D9Device *dev, D3D9Resource *r, UINT sub_only)
{
   if (!dev || !r || !r->has_sysmem || !r->res || r->bc_emul)
      return;
   dev->pipe->flush(dev->pipe, NULL, 0);
   if (r->is_buffer) {
      if (r->sysmem_surfs.empty() || !r->sysmem_surfs[0].ptr)
         return;
      struct pipe_box box;
      u_box_1d(0, r->width, &box);
      struct pipe_transfer *xfer = nullptr;
      const void *src = dev->pipe->buffer_map(dev->pipe, r->res, 0, PIPE_MAP_READ, &box, &xfer);
      if (src && xfer) {
         memcpy(r->sysmem_surfs[0].ptr, src, r->width);
         pipe_buffer_unmap(dev->pipe, xfer);
      }
      return;
   }
   const UINT first = (sub_only < r->sysmem_surfs.size()) ? sub_only : 0u;
   const UINT last  = (sub_only < r->sysmem_surfs.size()) ? (sub_only + 1u) : (UINT)r->sysmem_surfs.size();
   for (UINT si = first; si < last; si++) {
      const auto &s = r->sysmem_surfs[si];
      if (!s.ptr)
         continue;
      unsigned level = 0, layer = 0;
      SubresToLevelLayer(r, si, &level, &layer);
      struct pipe_box box;
      box.x = 0; box.y = 0; box.z = (int)layer;
      box.width = MAX2(s.width, 1u);
      box.height = MAX2(s.height, 1u);
      box.depth = r->is_volume ? MAX2(s.depth, 1u) : 1;
      struct pipe_transfer *xfer = nullptr;
      const uint8_t *src = (const uint8_t *)dev->pipe->texture_map(
         dev->pipe, r->res, level, PIPE_MAP_READ, &box, &xfer);
      if (src && xfer) {
         uint8_t *dst = static_cast<uint8_t *>(s.ptr);
         for (int z = 0; z < box.depth; z++) {
            util_copy_rect(dst + (size_t)z * s.slice_pitch, r->pipe_format,
                           (int)s.pitch, 0, 0, box.width, box.height,
                           src + (size_t)z * xfer->layer_stride, xfer->stride, 0, 0);
         }
         pipe_texture_unmap(dev->pipe, xfer);
      }
   }
}

static HRESULT APIENTRY
D3D9CreateResource2(HANDLE hDevice, D3DDDIARG_CREATERESOURCE2 *pData)
{
   if (!pData)
      return E_INVALIDARG;
   /* D3DDDIARG_CREATERESOURCE2 is layout-compatible with D3DDDIARG_CREATERESOURCE + Flags2. */
   D3DDDIARG_CREATERESOURCE r1;
   r1.Format = pData->Format;
   r1.Pool = pData->Pool;
   r1.MultisampleType = pData->MultisampleType;
   r1.MultisampleQuality = pData->MultisampleQuality;
   r1.pSurfList = pData->pSurfList;
   r1.SurfCount = pData->SurfCount;
   r1.MipLevels = pData->MipLevels;
   r1.Fvf = pData->Fvf;
   r1.VidPnSourceId = pData->VidPnSourceId;
   r1.RefreshRate = pData->RefreshRate;
   r1.hResource = pData->hResource;
   r1.Flags = pData->Flags;
   r1.Rotation = pData->Rotation;
   HRESULT hr = CreateResourceCommon(static_cast<D3D9Device *>(hDevice), &r1);
   pData->hResource = r1.hResource;
   return hr;
}

static HRESULT APIENTRY
D3D9OpenResource(HANDLE hDevice, D3DDDIARG_OPENRESOURCE *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || pData->NumAllocations == 0 || !pData->pOpenAllocationInfo)
      return E_INVALIDARG;

   const D3DDDI_OPENALLOCATIONINFO &ai = pData->pOpenAllocationInfo[0];
   const SUNXI_WDDM_ALLOC_PRIV *priv =
      (ai.pPrivateDriverData && ai.PrivateDriverDataSize >= sizeof(SUNXI_WDDM_ALLOC_PRIV))
         ? static_cast<const SUNXI_WDDM_ALLOC_PRIV *>(ai.pPrivateDriverData) : nullptr;
   if (!priv || priv->magic != SUNXI_WDDM_ALLOC_MAGIC)
      return E_INVALIDARG;

   D3D9Resource *r = new D3D9Resource();
   r->hRTResource = pData->hResource;
   r->hKMResource = pData->hKMResource;
   r->hAllocation = ai.hAllocation;
   r->d3d_format = (D3DDDIFORMAT)priv->d3dddi_format;
   r->pipe_format = D3D9FormatToPipe(r->d3d_format, false);
   if (r->pipe_format == PIPE_FORMAT_NONE && priv->dxgi_format) {
      if (priv->dxgi_format == 28u || priv->dxgi_format == 29u) {
         r->d3d_format = D3DDDIFMT_A8B8G8R8;
         r->pipe_format = PIPE_FORMAT_R8G8B8A8_UNORM;
      } else if (priv->dxgi_format == 87u || priv->dxgi_format == 91u) {
         r->d3d_format = D3DDDIFMT_A8R8G8B8;
         r->pipe_format = PIPE_FORMAT_B8G8R8A8_UNORM;
      } else if (priv->dxgi_format == 88u || priv->dxgi_format == 93u) {
         r->d3d_format = D3DDDIFMT_X8R8G8B8;
         r->pipe_format = PIPE_FORMAT_B8G8R8X8_UNORM;
      } else if (priv->dxgi_format == 10u) {
         r->d3d_format = D3DDDIFMT_A16B16G16R16F;
         r->pipe_format = PIPE_FORMAT_R16G16B16A16_FLOAT;
      }
   }
   if (r->pipe_format == PIPE_FORMAT_NONE)
      r->pipe_format = PIPE_FORMAT_B8G8R8A8_UNORM;
   r->width = MAX2(priv->width, 1u);
   r->height = MAX2(priv->height, 1u);
   r->depth = 1;
   r->mip_levels = MAX2(priv->mip_levels, 1u);
   r->surf_count = r->mip_levels;
   r->samples = 1;
   r->wddm_pitch = priv->pitch;
   r->share_token = priv->share_token;
   r->wddm_primary = (priv->flags & SUNXI_WDDM_ALLOC_PRIMARY) != 0;
   r->wddm_shared = true;
   r->transfers.resize(r->surf_count, nullptr);

   struct pipe_resource templ;
   memset(&templ, 0, sizeof(templ));
   templ.target = PIPE_TEXTURE_2D;
   templ.format = r->pipe_format;
   templ.width0 = r->width;
   templ.height0 = r->height;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.last_level = r->mip_levels - 1;
   templ.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET;

   if (dev->adapter->is_pvr_native && r->share_token)
      r->res = pvr_native_share_import(dev->adapter->screen, &templ, r->share_token, r->wddm_pitch);
   if (!r->res)
      r->res = dev->adapter->screen->resource_create(dev->adapter->screen, &templ);
   if (!r->res) {
      delete r;
      return E_OUTOFMEMORY;
   }

   D3D9MakeResident(dev, r->hAllocation);
   pData->hResource = r;
   return S_OK;
}

static HRESULT APIENTRY
D3D9DestroyResource(HANDLE hDevice, HANDLE hResource)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   D3D9Resource *r = static_cast<D3D9Resource *>(hResource);
   if (!dev || !r)
      return S_OK;

   for (unsigned i = 0; i < D3D9_MAX_RTS; i++) {
      if (dev->rts[i] == r) {
         dev->rts[i] = nullptr;
         dev->fb_dirty = true;
      }
   }
   if (dev->ds == r) {
      dev->ds = nullptr;
      dev->fb_dirty = true;
   }
   for (unsigned i = 0; i < D3D9_MAX_TEXTURES; i++) {
      if (dev->textures[i] == r) {
         dev->textures[i] = nullptr;
         dev->textures_dirty = true;
      }
   }
   for (unsigned i = 0; i < D3D9_MAX_STREAMS; i++) {
      if (dev->streams[i].vb == r)
         dev->streams[i].vb = nullptr;
   }
   if (dev->ib == r)
      dev->ib = nullptr;

   for (auto *xfer : r->transfers) {
      if (xfer) {
         if (r->is_buffer)
            pipe_buffer_unmap(dev->pipe, xfer);
         else
            pipe_texture_unmap(dev->pipe, xfer);
      }
   }
   pipe_sampler_view_reference(&r->sview, NULL);
   pipe_sampler_view_reference(&r->sview_srgb, NULL);
   pipe_resource_reference(&r->gpu_dst, NULL);
   pipe_resource_reference(&r->res, NULL);

   if (r->hAllocation && dev->callbacks.pfnDeallocateCb) {
      D3DDDICB_DEALLOCATE dealloc;
      memset(&dealloc, 0, sizeof(dealloc));
      dealloc.hResource = r->hRTResource;
      dealloc.NumAllocations = 1;
      dealloc.HandleList = &r->hAllocation;
      dev->callbacks.pfnDeallocateCb(dev->hRTDevice, &dealloc);
   }
   delete r;
   return S_OK;
}

static HRESULT APIENTRY
D3D9Lock(HANDLE hDevice, D3DDDIARG_LOCK *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Resource *r = static_cast<D3D9Resource *>(pData->hResource);
   if (!r)
      return E_INVALIDARG;
   if (pData->Flags.NotifyOnly)
      return S_OK;
   if (r->is_decode_buf) {
      UINT off = pData->Flags.RangeValid ? MIN2(pData->Range.Offset, (UINT)r->cpu_shadow.size()) : 0u;
      pData->pSurfData = r->cpu_shadow.data() + off;
      pData->Pitch = (UINT)r->cpu_shadow.size();
      pData->SlicePitch = pData->Pitch;
      return S_OK;
   }
   if (!r->res)
      return E_INVALIDARG;

   const UINT sub = pData->SubResourceIndex < r->transfers.size() ? pData->SubResourceIndex : 0;
   if (r->has_sysmem && sub < r->sysmem_surfs.size() && r->sysmem_surfs[sub].ptr) {
      const auto &s = r->sysmem_surfs[sub];
      uint8_t *base = static_cast<uint8_t *>(s.ptr);
      if (r->is_buffer && pData->Flags.RangeValid)
         base += pData->Range.Offset;
      else if (!r->is_buffer && pData->Flags.AreaValid)
         base += (size_t)pData->Area.top * s.pitch +
                 (size_t)pData->Area.left * util_format_get_blocksize(r->pipe_format);
      pData->pSurfData = base;
      pData->Pitch = s.pitch ? s.pitch : r->width;
      pData->SlicePitch = s.slice_pitch ? s.slice_pitch : (pData->Pitch * MAX2(s.height, 1u));
      return S_OK;
   }
   unsigned usage = 0;
   if (pData->Flags.ReadOnly)
      usage |= PIPE_MAP_READ;
   else if (pData->Flags.WriteOnly)
      usage |= PIPE_MAP_WRITE;
   else
      usage |= PIPE_MAP_READ | PIPE_MAP_WRITE;
   if (pData->Flags.Discard)
      usage |= PIPE_MAP_DISCARD_RANGE;
   if (pData->Flags.NoOverwrite)
      usage |= PIPE_MAP_UNSYNCHRONIZED;

   if (r->is_buffer) {
      struct pipe_box box;
      if (pData->Flags.RangeValid) {
         UINT off = MIN2(pData->Range.Offset, r->width);
         UINT sz = pData->Range.Size ? MIN2(pData->Range.Size, r->width - off) : (r->width - off);
         u_box_1d(off, MAX2(sz, 1u), &box);
      } else {
         u_box_1d(0, r->width, &box);
      }
      /* D3DLOCK_DISCARD gives up the whole buffer, whatever range is locked: map all of it, so that the driver can
       * hand out new storage instead of waiting for the GPU or keeping a second copy (as the D3D11 front end). */
      const UINT lock_offset = (UINT)box.x;
      const bool discard_all = pData->Flags.Discard && !pData->Flags.ReadOnly && !pData->Flags.NoOverwrite;
      if (discard_all) {
         usage = PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE;
         u_box_1d(0, r->width, &box);
      }
      struct pipe_transfer *xfer = nullptr;
      void *ptr = dev->pipe->buffer_map(dev->pipe, r->res, 0, usage, &box, &xfer);
      if (!ptr || !xfer)
         return E_FAIL;
      r->transfers[sub] = xfer;
      pData->pSurfData = discard_all ? static_cast<uint8_t *>(ptr) + lock_offset : ptr;
      pData->Pitch = r->width;
      pData->SlicePitch = r->width;
      return S_OK;
   }

   if (r->is_nv12) {
      const UINT slice_rows = r->nv12_height * 3u / 2u;
      const UINT y0 = sub * slice_rows;
      struct pipe_box box;
      box.x = 0;
      box.y = (int)y0;
      box.z = 0;
      box.width = (int)r->width;
      box.height = (int)slice_rows;
      box.depth = 1;
      if (pData->Flags.AreaValid) {
         box.x = pData->Area.left;
         box.y = (int)y0 + pData->Area.top;
         box.width = MAX2((int)(pData->Area.right - pData->Area.left), 1);
         box.height = MAX2((int)(pData->Area.bottom - pData->Area.top), 1);
      }
      struct pipe_transfer *xfer = nullptr;
      void *ptr = dev->pipe->texture_map(dev->pipe, r->res, 0, usage, &box, &xfer);
      if (!ptr || !xfer)
         return E_FAIL;
      r->transfers[sub] = xfer;
      pData->pSurfData = ptr;
      pData->Pitch = xfer->stride;
      pData->SlicePitch = xfer->stride * slice_rows;
      return S_OK;
   }

   unsigned level = 0, layer = 0;
   SubresToLevelLayer(r, sub, &level, &layer);
   const UINT lw = u_minify(r->width, level);
   const UINT lh = u_minify(r->height, level);
   const UINT ld = r->is_volume ? u_minify(r->depth, level) : 1;

   if (r->bc_emul) {
      /* CPU staging buffer for BC1..3 when emulated as RGBA8 */
      const UINT bw = (lw + 3) / 4;
      const UINT bh = (lh + 3) / 4;
      const UINT bsize = (r->d3d_format == D3DDDIFMT_DXT1) ? 8 : 16;
      r->cpu_pitch = bw * bsize;
      r->cpu_shadow.resize((size_t)r->cpu_pitch * bh);
      pData->pSurfData = r->cpu_shadow.data();
      pData->Pitch = r->cpu_pitch;
      pData->SlicePitch = (UINT)r->cpu_shadow.size();
      return S_OK;
   }

   struct pipe_box box;
   if (pData->Flags.BoxValid) {
      box.x = pData->Box.Left;
      box.y = pData->Box.Top;
      box.z = (int)layer + (int)pData->Box.Front;
      box.width = MAX2(pData->Box.Right - pData->Box.Left, 1u);
      box.height = MAX2(pData->Box.Bottom - pData->Box.Top, 1u);
      box.depth = MAX2(pData->Box.Back - pData->Box.Front, 1u);
   } else if (pData->Flags.AreaValid) {
      box.x = pData->Area.left;
      box.y = pData->Area.top;
      box.z = (int)layer;
      box.width = MAX2((int)(pData->Area.right - pData->Area.left), 1);
      box.height = MAX2((int)(pData->Area.bottom - pData->Area.top), 1);
      box.depth = 1;
   } else {
      box.x = 0;
      box.y = 0;
      box.z = (int)layer;
      box.width = (int)lw;
      box.height = (int)lh;
      box.depth = (int)ld;
   }

   struct pipe_transfer *xfer = nullptr;
   void *ptr = dev->pipe->texture_map(dev->pipe, r->res, level, usage, &box, &xfer);
   if (!ptr || !xfer)
      return E_FAIL;
   r->transfers[sub] = xfer;
   pData->pSurfData = ptr;
   pData->Pitch = xfer->stride;
   pData->SlicePitch = xfer->layer_stride;
   return S_OK;
}

static HRESULT APIENTRY
D3D9Unlock(HANDLE hDevice, CONST D3DDDIARG_UNLOCK *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Resource *r = static_cast<D3D9Resource *>(pData->hResource);
   if (!r || pData->Flags.NotifyOnly || r->is_decode_buf)
      return S_OK;
   const UINT sub = pData->SubResourceIndex < r->transfers.size() ? pData->SubResourceIndex : 0;

   if (r->bc_emul && !r->cpu_shadow.empty()) {
      unsigned level = 0, layer = 0;
      SubresToLevelLayer(r, sub, &level, &layer);
      const UINT lw = u_minify(r->width, level);
      const UINT lh = u_minify(r->height, level);
      struct pipe_box box;
      box.x = 0; box.y = 0; box.z = (int)layer;
      box.width = (int)lw; box.height = (int)lh; box.depth = 1;
      struct pipe_transfer *xfer = nullptr;
      uint8_t *dst = (uint8_t *)dev->pipe->texture_map(dev->pipe, r->res, level, PIPE_MAP_WRITE, &box, &xfer);
      if (dst && xfer) {
         if (r->d3d_format == D3DDDIFMT_DXT1)
            util_format_dxt1_rgba_unpack_rgba_8unorm(dst, xfer->stride, r->cpu_shadow.data(), r->cpu_pitch, lw, lh);
         else if (r->d3d_format == D3DDDIFMT_DXT2 || r->d3d_format == D3DDDIFMT_DXT3)
            util_format_dxt3_rgba_unpack_rgba_8unorm(dst, xfer->stride, r->cpu_shadow.data(), r->cpu_pitch, lw, lh);
         else
            util_format_dxt5_rgba_unpack_rgba_8unorm(dst, xfer->stride, r->cpu_shadow.data(), r->cpu_pitch, lw, lh);
         pipe_texture_unmap(dev->pipe, xfer);
      }
      return S_OK;
   }

   if (r->transfers[sub]) {
      if (r->is_buffer)
         pipe_buffer_unmap(dev->pipe, r->transfers[sub]);
      else
         pipe_texture_unmap(dev->pipe, r->transfers[sub]);
      r->transfers[sub] = nullptr;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9LockAsync(HANDLE hDevice, D3DDDIARG_LOCKASYNC *pData)
{
   if (!pData)
      return E_INVALIDARG;
   D3DDDIARG_LOCK l;
   memset(&l, 0, sizeof(l));
   l.hResource = pData->hResource;
   l.SubResourceIndex = pData->SubResourceIndex;
   l.Box = pData->Box;
   l.Flags.NoOverwrite = pData->Flags.NoOverwrite;
   l.Flags.Discard = pData->Flags.Discard;
   l.Flags.RangeValid = pData->Flags.RangeValid;
   l.Flags.AreaValid = pData->Flags.AreaValid;
   l.Flags.BoxValid = pData->Flags.BoxValid;
   l.Flags.NotifyOnly = pData->Flags.NotifyOnly;
   HRESULT hr = D3D9Lock(hDevice, &l);
   if (SUCCEEDED(hr)) {
      pData->pSurfData = l.pSurfData;
      pData->Pitch = l.Pitch;
      pData->SlicePitch = l.SlicePitch;
      pData->hCookie = pData->hResource;
   }
   return hr;
}

static HRESULT APIENTRY
D3D9UnlockAsync(HANDLE hDevice, CONST D3DDDIARG_UNLOCKASYNC *pData)
{
   if (!pData)
      return E_INVALIDARG;
   D3DDDIARG_UNLOCK u;
   memset(&u, 0, sizeof(u));
   u.hResource = pData->hResource;
   u.SubResourceIndex = pData->SubResourceIndex;
   u.Flags.NotifyOnly = pData->Flags.NotifyOnly;
   return D3D9Unlock(hDevice, &u);
}

static HRESULT APIENTRY
D3D9Rename(HANDLE, CONST D3DDDIARG_RENAME *) { return S_OK; }

static HRESULT APIENTRY
D3D9Blt(HANDLE hDevice, CONST D3DDDIARG_BLT *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Resource *src = static_cast<D3D9Resource *>(pData->hSrcResource);
   D3D9Resource *dst = static_cast<D3D9Resource *>(pData->hDstResource);
   if (!src || !dst || !src->res || !dst->res)
      return E_INVALIDARG;

   if (src->has_sysmem)
      D3D9UploadSysMemToPipe(dev, src, pData->SrcSubResourceIndex);

   unsigned slvl = 0, slayer = 0, dlvl = 0, dlayer = 0;
   SubresToLevelLayer(src, pData->SrcSubResourceIndex, &slvl, &slayer);
   SubresToLevelLayer(dst, pData->DstSubResourceIndex, &dlvl, &dlayer);

   const int sw = pData->SrcRect.right - pData->SrcRect.left;
   const int sh = pData->SrcRect.bottom - pData->SrcRect.top;
   const int dw = pData->DstRect.right - pData->DstRect.left;
   const int dh = pData->DstRect.bottom - pData->DstRect.top;
   if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0)
      return S_OK;

   const bool simple = (sw == dw && sh == dh &&
                        src->res->format == dst->res->format &&
                        src->res->nr_samples == dst->res->nr_samples &&
                        !pData->Flags.MirrorLeftRight && !pData->Flags.MirrorUpDown &&
                        !pData->Flags.LinearToSrgb);
   if (simple) {
      struct pipe_box sb;
      sb.x = pData->SrcRect.left;
      sb.y = pData->SrcRect.top;
      sb.z = (int)slayer;
      sb.width = sw;
      sb.height = sh;
      sb.depth = 1;
      dev->pipe->resource_copy_region(dev->pipe, dst->res, dlvl,
                                      pData->DstRect.left, pData->DstRect.top, dlayer,
                                      src->res, slvl, &sb);
   } else {
      struct pipe_blit_info bi;
      memset(&bi, 0, sizeof(bi));
      bi.src.resource = src->res;
      bi.src.level = slvl;
      bi.src.format = src->res->format;
      bi.src.box.x = pData->SrcRect.left;
      bi.src.box.y = pData->SrcRect.top;
      bi.src.box.z = (int)slayer;
      bi.src.box.width = sw;
      bi.src.box.height = sh;
      bi.src.box.depth = 1;

      bi.dst.resource = dst->res;
      bi.dst.level = dlvl;
      bi.dst.format = pData->Flags.LinearToSrgb ? D3D9FormatToPipe(dst->d3d_format, true) : dst->res->format;
      if (bi.dst.format == PIPE_FORMAT_NONE)
         bi.dst.format = dst->res->format;
      bi.dst.box.x = pData->Flags.MirrorLeftRight ? pData->DstRect.right : pData->DstRect.left;
      bi.dst.box.y = pData->Flags.MirrorUpDown ? pData->DstRect.bottom : pData->DstRect.top;
      bi.dst.box.z = (int)dlayer;
      bi.dst.box.width = pData->Flags.MirrorLeftRight ? -dw : dw;
      bi.dst.box.height = pData->Flags.MirrorUpDown ? -dh : dh;
      bi.dst.box.depth = 1;

      bi.mask = util_format_is_depth_or_stencil(dst->res->format) ? PIPE_MASK_ZS : PIPE_MASK_RGBA;
      bi.filter = pData->Flags.Linear ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
      dev->pipe->blit(dev->pipe, &bi);
   }
   if (dst->has_sysmem)
      D3D9DownloadPipeToSysMem(dev, dst, pData->DstSubResourceIndex);
   return S_OK;
}

static HRESULT APIENTRY
D3D9ColorFill(HANDLE hDevice, CONST D3DDDIARG_COLORFILL *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Resource *dst = static_cast<D3D9Resource *>(pData->hResource);
   if (!dst || !dst->res)
      return E_INVALIDARG;

   const int w = pData->DstRect.right - pData->DstRect.left;
   const int h = pData->DstRect.bottom - pData->DstRect.top;
   if (w <= 0 || h <= 0)
      return S_OK;

   union pipe_color_union col;
   D3DColorToFloat4(pData->Color, col.f);
   D3D9ClearSurfaceColor(dev, dst, pData->SubResourceIndex, &col,
                         (unsigned)MAX2(0, (int)pData->DstRect.left),
                         (unsigned)MAX2(0, (int)pData->DstRect.top),
                         (unsigned)w, (unsigned)h, false);
   if (dst->has_sysmem)
      D3D9DownloadPipeToSysMem(dev, dst, pData->SubResourceIndex);
   return S_OK;
}

static HRESULT APIENTRY
D3D9DepthFill(HANDLE hDevice, CONST D3DDDIARG_DEPTHFILL *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Resource *dst = static_cast<D3D9Resource *>(pData->hResource);
   if (!dst || !dst->res)
      return E_INVALIDARG;

   const int w = pData->DstRect.right - pData->DstRect.left;
   const int h = pData->DstRect.bottom - pData->DstRect.top;
   if (w <= 0 || h <= 0)
      return S_OK;

   double depth_val = 1.0;
   if (dst->d3d_format == D3DDDIFMT_D16)
      depth_val = (pData->Depth & 0xffffu) / 65535.0;
   else if (dst->d3d_format == D3DDDIFMT_D32F_LOCKABLE)
      depth_val = U32AsFloat(pData->Depth);
   else
      depth_val = ((pData->Depth >> 8) & 0xffffffu) / 16777215.0;

   D3D9ClearSurfaceDepthStencil(dev, dst, pData->SubResourceIndex, PIPE_CLEAR_DEPTH, depth_val, 0,
                                (unsigned)MAX2(0, (int)pData->DstRect.left),
                                (unsigned)MAX2(0, (int)pData->DstRect.top),
                                (unsigned)w, (unsigned)h);
   return S_OK;
}

static HRESULT APIENTRY
D3D9TexBlt(HANDLE hDevice, CONST D3DDDIARG_TEXBLT *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Resource *src = static_cast<D3D9Resource *>(pData->hSrcResource);
   D3D9Resource *dst = static_cast<D3D9Resource *>(pData->hDstResource);
   if (!src || !dst || !src->res || !dst->res)
      return E_INVALIDARG;

   if (src->has_sysmem)
      D3D9UploadSysMemToPipe(dev, src, UINT_MAX);

   const UINT mips = MIN2(src->mip_levels, dst->mip_levels);
   const UINT face = dst->is_cube ? MIN2(pData->CubeMapFace, 5u) : 0u;
   for (UINT lv = 0; lv < mips; lv++) {
      struct pipe_box sb;
      if (lv == 0) {
         sb.x = pData->SrcRect.left;
         sb.y = pData->SrcRect.top;
         sb.width = MAX2((int)(pData->SrcRect.right - pData->SrcRect.left), 1);
         sb.height = MAX2((int)(pData->SrcRect.bottom - pData->SrcRect.top), 1);
      } else {
         sb.x = pData->SrcRect.left >> lv;
         sb.y = pData->SrcRect.top >> lv;
         sb.width = MAX2((int)((pData->SrcRect.right - pData->SrcRect.left) >> lv), 1);
         sb.height = MAX2((int)((pData->SrcRect.bottom - pData->SrcRect.top) >> lv), 1);
      }
      sb.z = (int)face;
      sb.depth = 1;
      dev->pipe->resource_copy_region(dev->pipe, dst->res, lv,
                                      pData->DstPoint.x >> lv, pData->DstPoint.y >> lv, face,
                                      src->res, lv, &sb);
   }
   if (dst->has_sysmem)
      D3D9DownloadPipeToSysMem(dev, dst, UINT_MAX);
   return S_OK;
}

static HRESULT APIENTRY
D3D9TexBlt1(HANDLE hDevice, CONST D3DDDIARG_TEXBLT1 *pData)
{
   if (!pData)
      return E_INVALIDARG;
   D3DDDIARG_TEXBLT tb;
   tb.hDstResource = pData->hDstResource;
   tb.hSrcResource = pData->hSrcResource;
   tb.CubeMapFace = pData->CubeMapFace;
   tb.DstPoint = pData->DstPoint;
   tb.SrcRect = pData->SrcRect;
   return D3D9TexBlt(hDevice, &tb);
}

static HRESULT APIENTRY
D3D9BufBlt(HANDLE hDevice, CONST D3DDDIARG_BUFFERBLT *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Resource *src = static_cast<D3D9Resource *>(pData->hSrcResource);
   D3D9Resource *dst = static_cast<D3D9Resource *>(pData->hDstResource);
   if (!src || !dst || !src->res || !dst->res || !pData->SrcRange.Size)
      return S_OK;
   if (src->has_sysmem)
      D3D9UploadSysMemToPipe(dev, src, 0);
   struct pipe_box sb;
   u_box_1d(pData->SrcRange.Offset, pData->SrcRange.Size, &sb);
   dev->pipe->resource_copy_region(dev->pipe, dst->res, 0, pData->Offset, 0, 0, src->res, 0, &sb);
   if (dst->has_sysmem)
      D3D9DownloadPipeToSysMem(dev, dst, 0);
   return S_OK;
}

static HRESULT APIENTRY
D3D9BufBlt1(HANDLE hDevice, CONST D3DDDIARG_BUFFERBLT1 *pData)
{
   if (!pData)
      return E_INVALIDARG;
   D3DDDIARG_BUFFERBLT bb;
   bb.hDstResource = pData->hDstResource;
   bb.hSrcResource = pData->hSrcResource;
   bb.Offset = pData->Offset;
   bb.SrcRange = pData->SrcRange;
   return D3D9BufBlt(hDevice, &bb);
}

static HRESULT APIENTRY
D3D9VolBlt(HANDLE hDevice, CONST D3DDDIARG_VOLUMEBLT *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Resource *src = static_cast<D3D9Resource *>(pData->hSrcResource);
   D3D9Resource *dst = static_cast<D3D9Resource *>(pData->hDstResource);
   if (!src || !dst || !src->res || !dst->res)
      return E_INVALIDARG;
   if (src->has_sysmem)
      D3D9UploadSysMemToPipe(dev, src, 0);
   struct pipe_box sb;
   sb.x = pData->SrcBox.Left;
   sb.y = pData->SrcBox.Top;
   sb.z = pData->SrcBox.Front;
   sb.width = MAX2((int)(pData->SrcBox.Right - pData->SrcBox.Left), 1);
   sb.height = MAX2((int)(pData->SrcBox.Bottom - pData->SrcBox.Top), 1);
   sb.depth = MAX2((int)(pData->SrcBox.Back - pData->SrcBox.Front), 1);
   dev->pipe->resource_copy_region(dev->pipe, dst->res, 0,
                                   pData->DstX, pData->DstY, pData->DstZ, src->res, 0, &sb);
   if (dst->has_sysmem)
      D3D9DownloadPipeToSysMem(dev, dst, 0);
   return S_OK;
}

static HRESULT APIENTRY
D3D9VolBlt1(HANDLE hDevice, CONST D3DDDIARG_VOLUMEBLT1 *pData)
{
   if (!pData)
      return E_INVALIDARG;
   D3DDDIARG_VOLUMEBLT vb;
   vb.hDstResource = pData->hDstResource;
   vb.hSrcResource = pData->hSrcResource;
   vb.DstX = pData->DstX;
   vb.DstY = pData->DstY;
   vb.DstZ = pData->DstZ;
   vb.SrcBox = pData->SrcBox;
   return D3D9VolBlt(hDevice, &vb);
}

static HRESULT APIENTRY
D3D9GenerateMipSubLevels(HANDLE hDevice, CONST D3DDDIARG_GENERATEMIPSUBLEVELS *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Resource *r = static_cast<D3D9Resource *>(pData->hResource);
   if (!r || !r->res || r->mip_levels <= 1)
      return S_OK;

   const unsigned layers = r->is_cube ? 6 : 1;
   const unsigned filt = (pData->Filter == D3DDDITEXF_POINT) ? PIPE_TEX_FILTER_NEAREST : PIPE_TEX_FILTER_LINEAR;
   for (unsigned lv = 1; lv < r->mip_levels; lv++) {
      struct pipe_blit_info bi;
      memset(&bi, 0, sizeof(bi));
      bi.src.resource = r->res;
      bi.src.level = lv - 1;
      bi.src.format = r->res->format;
      bi.src.box.width = u_minify(r->width, lv - 1);
      bi.src.box.height = u_minify(r->height, lv - 1);
      bi.src.box.depth = layers;
      bi.dst.resource = r->res;
      bi.dst.level = lv;
      bi.dst.format = r->res->format;
      bi.dst.box.width = u_minify(r->width, lv);
      bi.dst.box.height = u_minify(r->height, lv);
      bi.dst.box.depth = layers;
      bi.mask = PIPE_MASK_RGBA;
      bi.filter = filt;
      dev->pipe->blit(dev->pipe, &bi);
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9UpdateSubresourceUP(HANDLE hDevice, CONST D3DDDIARG_UPDATESUBRESOURCEUP *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pData->pSysMemUP)
      return E_INVALIDARG;
   D3D9Resource *r = static_cast<D3D9Resource *>(pData->hResource);
   if (!r || !r->res)
      return E_INVALIDARG;

   unsigned level = 0, layer = 0;
   SubresToLevelLayer(r, pData->SubResourceIndex, &level, &layer);
   struct pipe_box box;
   if (pData->Flags.BoxValid) {
      box.x = pData->DstBox.Left;
      box.y = pData->DstBox.Top;
      box.z = (int)layer + (int)pData->DstBox.Front;
      box.width = MAX2((int)(pData->DstBox.Right - pData->DstBox.Left), 1);
      box.height = MAX2((int)(pData->DstBox.Bottom - pData->DstBox.Top), 1);
      box.depth = MAX2((int)(pData->DstBox.Back - pData->DstBox.Front), 1);
   } else {
      box.x = 0; box.y = 0; box.z = (int)layer;
      box.width = u_minify(r->width, level);
      box.height = u_minify(r->height, level);
      box.depth = r->is_volume ? u_minify(r->depth, level) : 1;
   }
   dev->pipe->texture_subdata(dev->pipe, r->res, level, PIPE_MAP_WRITE, &box,
                              pData->pSysMemUP, pData->RowPitch, pData->DepthPitch);
   return S_OK;
}

static HRESULT APIENTRY
D3D9Present(HANDLE hDevice, CONST D3DDDIARG_PRESENT *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Resource *src = static_cast<D3D9Resource *>(pData->hSrcResource);
   D3D9Resource *dst = static_cast<D3D9Resource *>(pData->hDstResource);

   dev->pipe->flush(dev->pipe, NULL, 0);

   if (src)
      D3D9SyncResourceToWddm(dev, src);

   /* A surface of the kernel's (token bit 63: a window's redirection surface, which the runtime opens when GDI is
    * accelerated) is written by the present itself, below; only an application's surface is filled here. */
   if (dst && dst->res && src && src->res && !dst->wddm_primary && !(dst->share_token >> 63)) {
      struct pipe_box box;
      u_box_2d(0, 0, MIN2(src->width, dst->width), MIN2(src->height, dst->height), &box);
      dev->pipe->resource_copy_region(dev->pipe, dst->res, 0, 0, 0, 0, src->res, 0, &box);
      dev->pipe->flush(dev->pipe, NULL, 0);
      D3D9SyncResourceToWddm(dev, dst);
   }

   if (dev->has_wddm_context && dev->callbacks.pfnPresentCb && src && src->hAllocation) {
      D3DDDICB_PRESENT cb;
      memset(&cb, 0, sizeof(cb));
      cb.hSrcAllocation = src->hAllocation;
      cb.hDstAllocation = dst ? dst->hAllocation : 0;
      cb.hContext = dev->hContext;
      return dev->callbacks.pfnPresentCb(dev->hRTDevice, &cb);
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9Present1(HANDLE hDevice, D3DDDIARG_PRESENT1 *pData)
{
   if (!pData || !pData->phSrcResources || pData->SrcResources == 0)
      return S_OK;
   D3DDDIARG_PRESENT p;
   memset(&p, 0, sizeof(p));
   p.hSrcResource = pData->phSrcResources[0].hResource;
   p.SrcSubResourceIndex = pData->phSrcResources[0].SubResourceIndex;
   p.hDstResource = pData->hDstResource;
   p.DstSubResourceIndex = pData->DstSubResourceIndex;
   p.Flags = pData->Flags;
   p.FlipInterval = pData->FlipInterval;
   return D3D9Present(hDevice, &p);
}

static HRESULT APIENTRY
D3D9SetDisplayMode(HANDLE hDevice, CONST D3DDDIARG_SETDISPLAYMODE *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Resource *r = static_cast<D3D9Resource *>(pData->hResource);
   if (dev->has_wddm_context && dev->callbacks.pfnSetDisplayModeCb && r && r->hAllocation) {
      D3DDDICB_SETDISPLAYMODE cb;
      memset(&cb, 0, sizeof(cb));
      cb.hPrimaryAllocation = r->hAllocation;
      return dev->callbacks.pfnSetDisplayModeCb(dev->hRTDevice, &cb);
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9Flush(HANDLE hDevice)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (dev && dev->pipe)
      dev->pipe->flush(dev->pipe, NULL, 0);
   return S_OK;
}

static HRESULT APIENTRY
D3D9Flush1(HANDLE hDevice, UINT)
{
   return D3D9Flush(hDevice);
}

/* ======================================================================== */
/* Queries & StateBlocks                                                    */
/* ======================================================================== */

static HRESULT APIENTRY
D3D9CreateQuery(HANDLE hDevice, D3DDDIARG_CREATEQUERY *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;
   D3D9Query *q = new D3D9Query();
   q->type = pData->QueryType;
   q->pq = nullptr;
   q->active = false;
   q->issued = false;
   q->cached_value = 0;

   if (q->type == D3DDDIQUERYTYPE_OCCLUSION)
      q->pq = dev->pipe->create_query(dev->pipe, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   else if (q->type == D3DDDIQUERYTYPE_TIMESTAMP)
      q->pq = dev->pipe->create_query(dev->pipe, PIPE_QUERY_TIMESTAMP, 0);

   pData->hQuery = q;
   return S_OK;
}

static HRESULT APIENTRY
D3D9DestroyQuery(HANDLE hDevice, CONST HANDLE hQuery)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   D3D9Query *q = static_cast<D3D9Query *>(hQuery);
   if (!q)
      return S_OK;
   if (dev && dev->pipe && q->pq)
      dev->pipe->destroy_query(dev->pipe, q->pq);
   if (dev && dev->adapter && dev->adapter->screen && q->fence)
      dev->adapter->screen->fence_reference(dev->adapter->screen, &q->fence, NULL);
   delete q;
   return S_OK;
}

static HRESULT APIENTRY
D3D9IssueQuery(HANDLE hDevice, CONST D3DDDIARG_ISSUEQUERY *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pData->hQuery)
      return E_INVALIDARG;
   D3D9Query *q = static_cast<D3D9Query *>(pData->hQuery);

   if (pData->Flags.Begin) {
      if (q->pq && q->type == D3DDDIQUERYTYPE_OCCLUSION)
         dev->pipe->begin_query(dev->pipe, q->pq);
      q->active = true;
   }
   if (pData->Flags.End) {
      if (q->pq)
         dev->pipe->end_query(dev->pipe, q->pq);
      else if (q->type == D3DDDIQUERYTYPE_EVENT) {
         if (dev->adapter && dev->adapter->screen && q->fence)
            dev->adapter->screen->fence_reference(dev->adapter->screen, &q->fence, NULL);
         dev->pipe->flush(dev->pipe, &q->fence, 0);
      } else if (q->type == D3DDDIQUERYTYPE_TIMESTAMP) {
         LARGE_INTEGER t;
         QueryPerformanceCounter(&t);
         q->cached_value = (UINT64)t.QuadPart;
      }
      q->active = false;
      q->issued = true;
   }
   return S_OK;
}

static HRESULT APIENTRY
D3D9GetQueryData(HANDLE hDevice, CONST D3DDDIARG_GETQUERYDATA *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pData->hQuery || !pData->pData)
      return E_INVALIDARG;
   D3D9Query *q = static_cast<D3D9Query *>(pData->hQuery);

   switch (q->type) {
   case D3DDDIQUERYTYPE_EVENT:
      if (q->fence && dev->adapter && dev->adapter->screen) {
         if (!dev->adapter->screen->fence_finish(dev->adapter->screen, NULL, q->fence, 0))
            return S_FALSE;
         dev->adapter->screen->fence_reference(dev->adapter->screen, &q->fence, NULL);
      }
      *static_cast<BOOL *>(pData->pData) = TRUE;
      return S_OK;
   case D3DDDIQUERYTYPE_OCCLUSION: {
      if (q->pq) {
         union pipe_query_result res;
         memset(&res, 0, sizeof(res));
         if (!dev->pipe->get_query_result(dev->pipe, q->pq, false, &res))
            return S_FALSE;
         *static_cast<UINT *>(pData->pData) = (UINT)res.u64;
      } else {
         *static_cast<UINT *>(pData->pData) = 0;
      }
      return S_OK;
   }
   case D3DDDIQUERYTYPE_TIMESTAMP: {
      if (q->pq) {
         union pipe_query_result res;
         memset(&res, 0, sizeof(res));
         if (!dev->pipe->get_query_result(dev->pipe, q->pq, false, &res))
            return S_FALSE;
         *static_cast<UINT64 *>(pData->pData) = res.u64;
      } else {
         *static_cast<UINT64 *>(pData->pData) = q->cached_value;
      }
      return S_OK;
   }
   case D3DDDIQUERYTYPE_TIMESTAMPDISJOINT:
      *static_cast<BOOL *>(pData->pData) = FALSE;
      return S_OK;
   case D3DDDIQUERYTYPE_TIMESTAMPFREQ: {
      LARGE_INTEGER f;
      QueryPerformanceFrequency(&f);
      *static_cast<UINT64 *>(pData->pData) = q->pq ? 1000000000ULL : (UINT64)f.QuadPart;
      return S_OK;
   }
   case D3DDDIQUERYTYPE_VCACHE: {
      D3DDEVINFO_VCACHE *vc = static_cast<D3DDEVINFO_VCACHE *>(pData->pData);
      memset(vc, 0, sizeof(*vc));
      vc->Pattern = MAKEFOURCC('C', 'A', 'C', 'H');
      vc->OptMethod = 1;
      vc->CacheSize = 24;
      vc->MagicNumber = 16;
      return S_OK;
   }
   default:
      return S_OK;
   }
}

static void
CaptureSnapshot(const D3D9Device *dev, D3D9StateSnapshot *s)
{
   memcpy(s->rs, dev->rs, sizeof(s->rs));
   memcpy(s->stages, dev->stages, sizeof(s->stages));
   s->world = dev->world;
   s->view = dev->view;
   s->proj = dev->proj;
   memcpy(s->tex_mat, dev->tex_mat, sizeof(s->tex_mat));
   s->material = dev->material;
   memcpy(s->lights, dev->lights, sizeof(s->lights));
   memcpy(s->clip_planes, dev->clip_planes, sizeof(s->clip_planes));
   memcpy(s->vs_const_f, dev->vs_const_f, sizeof(s->vs_const_f));
   memcpy(s->vs_const_i, dev->vs_const_i, sizeof(s->vs_const_i));
   memcpy(s->vs_const_b, dev->vs_const_b, sizeof(s->vs_const_b));
   memcpy(s->ps_const_f, dev->ps_const_f, sizeof(s->ps_const_f));
   memcpy(s->ps_const_i, dev->ps_const_i, sizeof(s->ps_const_i));
   memcpy(s->ps_const_b, dev->ps_const_b, sizeof(s->ps_const_b));
   s->vdecl = dev->vdecl;
   s->vs = dev->vs;
   s->ps = dev->ps;
   memcpy(s->textures, dev->textures, sizeof(s->textures));
   memcpy(s->streams, dev->streams, sizeof(s->streams));
   s->ib = dev->ib;
   s->ib_stride = dev->ib_stride;
   s->viewport = dev->viewport;
   s->zrange = dev->zrange;
   s->scissor = dev->scissor;
}

static void
ApplySnapshot(D3D9Device *dev, const D3D9StateSnapshot *s, D3DSTATEBLOCKTYPE type)
{
   const bool all = (type == D3DSBT_ALL);
   const bool pix = all || (type == D3DSBT_PIXELSTATE);
   const bool vtx = all || (type == D3DSBT_VERTEXSTATE);

   if (all || pix || vtx) {
      memcpy(dev->rs, s->rs, sizeof(dev->rs));
      memcpy(dev->stages, s->stages, sizeof(dev->stages));
   }
   if (all) {
      dev->world = s->world;
      dev->view = s->view;
      dev->proj = s->proj;
      memcpy(dev->tex_mat, s->tex_mat, sizeof(dev->tex_mat));
      dev->material = s->material;
      memcpy(dev->lights, s->lights, sizeof(dev->lights));
      memcpy(dev->clip_planes, s->clip_planes, sizeof(dev->clip_planes));
      memcpy(dev->textures, s->textures, sizeof(dev->textures));
      memcpy(dev->streams, s->streams, sizeof(dev->streams));
      dev->ib = s->ib;
      dev->ib_stride = s->ib_stride;
      dev->viewport = s->viewport;
      dev->zrange = s->zrange;
      dev->scissor = s->scissor;
   }
   if (vtx) {
      memcpy(dev->vs_const_f, s->vs_const_f, sizeof(dev->vs_const_f));
      memcpy(dev->vs_const_i, s->vs_const_i, sizeof(dev->vs_const_i));
      memcpy(dev->vs_const_b, s->vs_const_b, sizeof(dev->vs_const_b));
      dev->vdecl = s->vdecl;
      dev->vs = s->vs;
   }
   if (pix) {
      memcpy(dev->ps_const_f, s->ps_const_f, sizeof(dev->ps_const_f));
      memcpy(dev->ps_const_i, s->ps_const_i, sizeof(dev->ps_const_i));
      memcpy(dev->ps_const_b, s->ps_const_b, sizeof(dev->ps_const_b));
      dev->ps = s->ps;
   }
   dev->blend_dirty = dev->dsa_dirty = dev->rast_dirty = true;
   dev->vp_dirty = dev->scissor_dirty = true;
   dev->samplers_dirty = dev->textures_dirty = true;
   dev->vs_const_dirty = dev->ps_const_dirty = true;
}

static HRESULT APIENTRY
D3D9StateSet(HANDLE hDevice, D3DDDIARG_STATESET *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData)
      return E_INVALIDARG;

   switch (pData->Operation) {
   case D3DHAL_STATESETCREATE: {
      D3D9StateBlock *sb = new D3D9StateBlock();
      sb->type = pData->StateBlockType;
      CaptureSnapshot(dev, &sb->snap);
      pData->hStateSet = sb;
      return S_OK;
   }
   case D3DHAL_STATESETBEGIN: {
      D3D9StateBlock *sb = new D3D9StateBlock();
      sb->type = D3DSBT_ALL;
      CaptureSnapshot(dev, &sb->snap);
      dev->recording_sb = true;
      dev->active_sb = sb;
      pData->hStateSet = sb;
      return S_OK;
   }
   case D3DHAL_STATESETEND: {
      if (dev->active_sb) {
         CaptureSnapshot(dev, &dev->active_sb->snap);
         pData->hStateSet = dev->active_sb;
         dev->active_sb = nullptr;
      }
      dev->recording_sb = false;
      return S_OK;
   }
   case D3DHAL_STATESETCAPTURE: {
      D3D9StateBlock *sb = static_cast<D3D9StateBlock *>(pData->hStateSet);
      if (sb)
         CaptureSnapshot(dev, &sb->snap);
      return S_OK;
   }
   case D3DHAL_STATESETEXECUTE: {
      D3D9StateBlock *sb = static_cast<D3D9StateBlock *>(pData->hStateSet);
      if (sb)
         ApplySnapshot(dev, &sb->snap, sb->type);
      return S_OK;
   }
   case D3DHAL_STATESETDELETE: {
      D3D9StateBlock *sb = static_cast<D3D9StateBlock *>(pData->hStateSet);
      if (dev->active_sb == sb)
         dev->active_sb = nullptr;
      delete sb;
      return S_OK;
   }
   default:
      return S_OK;
   }
}

/* Stubs for optional / rarely-used DDI entry points */
static HRESULT APIENTRY D3D9SetPriority(HANDLE, CONST D3DDDIARG_SETPRIORITY *) { return S_OK; }
static HRESULT APIENTRY D3D9UpdatePalette(HANDLE, CONST D3DDDIARG_UPDATEPALETTE *, CONST PALETTEENTRY *) { return S_OK; }
static HRESULT APIENTRY D3D9SetPalette(HANDLE, CONST D3DDDIARG_SETPALETTE *) { return S_OK; }
static HRESULT APIENTRY D3D9GetInfo(HANDLE, UINT, VOID *, UINT) { return E_NOTIMPL; }
static HRESULT APIENTRY D3D9DrawRectPatch(HANDLE, CONST D3DDDIARG_DRAWRECTPATCH *, CONST D3DDDIRECTPATCH_INFO *, CONST FLOAT *) { return E_NOTIMPL; }
static HRESULT APIENTRY D3D9DrawTriPatch(HANDLE, CONST D3DDDIARG_DRAWTRIPATCH *, CONST D3DDDITRIPATCH_INFO *, CONST FLOAT *) { return E_NOTIMPL; }
static HRESULT APIENTRY D3D9SetConvolutionKernelMono(HANDLE, CONST D3DDDIARG_SETCONVOLUTIONKERNELMONO *) { return S_OK; }
static HRESULT APIENTRY D3D9ComposeRects(HANDLE, CONST D3DDDIARG_COMPOSERECTS *) { return E_NOTIMPL; }
static HRESULT APIENTRY D3D9QueryResourceResidency(HANDLE, CONST D3DDDIARG_QUERYRESOURCERESIDENCY *) { return S_OK; }
static HRESULT APIENTRY D3D9GetPitch(HANDLE, D3DDDIARG_GETPITCH *p) {
   if (p && p->hResource) {
      D3D9Resource *r = static_cast<D3D9Resource *>(p->hResource);
      if (r->is_nv12 && r->res) {
         uint32_t handle = 0;
         uint64_t size = 0;
         unsigned stride = 0;
         if (pvr_native_resource_bo_info(r->res, &handle, &size, &stride) && stride) {
            p->Pitch = stride;
            return S_OK;
         }
         p->Pitch = align(r->width * r->nv12_bpc, 64u);
         return S_OK;
      }
      p->Pitch = r->wddm_pitch ? r->wddm_pitch : align(r->width * D3D9FormatBpp(r->d3d_format), 64u);
   }
   return S_OK;
}
static HRESULT APIENTRY D3D9Discard(HANDLE, CONST D3DDDIARG_DISCARD *) { return S_OK; }
static HRESULT APIENTRY D3D9OfferResources(HANDLE, CONST D3DDDIARG_OFFERRESOURCES *) { return S_OK; }
static HRESULT APIENTRY D3D9ReclaimResources(HANDLE, CONST D3DDDIARG_RECLAIMRESOURCES *p) {
   if (p && p->pDiscarded)
      memset(p->pDiscarded, 0, p->Resources * sizeof(BOOL));
   return S_OK;
}
static HRESULT APIENTRY D3D9CheckDirectFlipSupport(HANDLE, D3DDDIARG_CHECKDIRECTFLIPSUPPORT *p) {
   if (p) p->Supported = FALSE;
   return S_OK;
}
static HRESULT APIENTRY D3D9CheckMultiPlaneOverlaySupport(HANDLE, D3DDDIARG_CHECKMULTIPLANEOVERLAYSUPPORT *p) {
   if (p) p->Supported = FALSE;
   return S_OK;
}
static HRESULT APIENTRY D3D9PresentMultiPlaneOverlay(HANDLE, CONST D3DDDIARG_PRESENTMULTIPLANEOVERLAY *) { return E_NOTIMPL; }
static HRESULT APIENTRY D3D9ResolveSharedResource(HANDLE hDevice, CONST D3DDDIARG_RESOLVESHAREDRESOURCE *pData) {
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (dev && pData && pData->hResource) {
      dev->pipe->flush(dev->pipe, NULL, 0);
      D3D9SyncResourceToWddm(dev, static_cast<D3D9Resource *>(pData->hResource));
   }
   return S_OK;
}
static VOID APIENTRY D3D9CheckCounterInfo(HANDLE, D3DDDIARG_COUNTER_INFO *p) {
   if (p) memset(p, 0, sizeof(*p));
}
static HRESULT APIENTRY D3D9CheckCounter(HANDLE, D3DDDIQUERYTYPE, D3DDDI_COUNTER_TYPE *, UINT *,
                                         LPSTR, UINT *, LPSTR, UINT *, LPSTR, UINT *) { return E_NOTIMPL; }
static HRESULT APIENTRY D3D9CheckPresentDurationSupport(HANDLE, D3DDDIARG_CHECKPRESENTDURATIONSUPPORT *) { return E_NOTIMPL; }
static HRESULT APIENTRY D3D9SetMarker(HANDLE) { return S_OK; }
static HRESULT APIENTRY D3D9SetMarkerMode(HANDLE, D3DDDI_MARKERTYPE, UINT) { return S_OK; }
static HRESULT APIENTRY D3D9TrimResidencySet(HANDLE, D3DDDIARG_TRIMRESIDENCYSET *) { return S_OK; }

static HRESULT APIENTRY
D3D9DestroyDevice(HANDLE hDevice)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev)
      return S_OK;

   if (dev->pipe) {
      dev->pipe->flush(dev->pipe, NULL, 0);
      struct pipe_framebuffer_state empty_fb;
      memset(&empty_fb, 0, sizeof(empty_fb));
      dev->pipe->set_framebuffer_state(dev->pipe, &empty_fb);
      dev->pipe->set_sampler_views(dev->pipe, MESA_SHADER_FRAGMENT, 0, 0, D3D9_MAX_PS_SAMPLERS, NULL);
      dev->pipe->set_sampler_views(dev->pipe, MESA_SHADER_VERTEX, 0, 0, D3D9_MAX_VS_SAMPLERS, NULL);
      dev->pipe->bind_vs_state(dev->pipe, NULL);
      dev->pipe->bind_fs_state(dev->pipe, NULL);
   }
   /* Destroy CSO context BEFORE deleting shaders and pipe_context so CSO does
    * not touch freed shader handles during unbind/teardown. */
   if (dev->cso) {
      cso_destroy_context(dev->cso);
      dev->cso = nullptr;
   }
   D3D9VideoDestroyDevice(dev);
   if (dev->pipe) {
      for (auto &kv : dev->ffp_vs_cache) {
         if (kv.second.cso)
            dev->pipe->delete_vs_state(dev->pipe, kv.second.cso);
      }
      dev->ffp_vs_cache.clear();
      for (auto &kv : dev->ffp_ps_cache) {
         if (kv.second.cso)
            dev->pipe->delete_fs_state(dev->pipe, kv.second.cso);
      }
      dev->ffp_ps_cache.clear();
      if (dev->empty_vs) {
         dev->pipe->delete_vs_state(dev->pipe, dev->empty_vs);
         dev->empty_vs = nullptr;
      }
      if (dev->empty_fs) {
         dev->pipe->delete_fs_state(dev->pipe, dev->empty_fs);
         dev->empty_fs = nullptr;
      }
      if (dev->dummy_sview) {
         pipe_sampler_view_reference(&dev->dummy_sview, NULL);
         dev->dummy_sview = nullptr;
      }
      if (dev->dummy_tex) {
         pipe_resource_reference(&dev->dummy_tex, NULL);
         dev->dummy_tex = nullptr;
      }
   }
   if (dev->uploader) {
      u_upload_destroy(dev->uploader);
      dev->uploader = nullptr;
   }
   if (dev->pipe) {
      dev->pipe->destroy(dev->pipe);
      dev->pipe = nullptr;
   }

   if (dev->hPagingQueue && dev->callbacks.pfnDestroyPagingQueueCb) {
      D3DDDI_DESTROYPAGINGQUEUE dpq;
      memset(&dpq, 0, sizeof(dpq));
      dpq.hPagingQueue = dev->hPagingQueue;
      dev->callbacks.pfnDestroyPagingQueueCb(dev->hRTDevice, &dpq);
   }
   if (dev->hContext && dev->callbacks.pfnDestroyContextCb) {
      D3DDDICB_DESTROYCONTEXT dc;
      memset(&dc, 0, sizeof(dc));
      dc.hContext = dev->hContext;
      dev->callbacks.pfnDestroyContextCb(dev->hRTDevice, &dc);
   }

   delete dev;
   return S_OK;
}

} /* anonymous namespace */

HRESULT APIENTRY
D3D9CreateDevice(HANDLE hAdapter, D3DDDIARG_CREATEDEVICE *pCreateData)
{
   D3D9Adapter *adapter = static_cast<D3D9Adapter *>(hAdapter);
   if (!adapter || !adapter->screen || !pCreateData || !pCreateData->pDeviceFuncs)
      return E_INVALIDARG;

   struct pipe_screen *screen = adapter->screen;
   const int prio = pvr_native_os_process_gpu_priority();
   const unsigned ctx_flags = (prio > 0) ? PIPE_CONTEXT_HIGH_PRIORITY
                            : (prio < 0) ? PIPE_CONTEXT_LOW_PRIORITY : 0u;
   struct pipe_context *pipe = screen->context_create(screen, NULL, ctx_flags);
   if (!pipe) {
      DebugPrintf("SUNXI_D3D9[pid=%lu]: CreateDevice FAILED: context_create returned NULL\n",
                  GetCurrentProcessId());
      return E_OUTOFMEMORY;
   }

   D3D9Device *dev = new D3D9Device();
   dev->adapter = adapter;
   dev->hRTDevice = pCreateData->hDevice;
   dev->Interface = pCreateData->Interface;
   dev->Version = pCreateData->Version;
   if (pCreateData->pCallbacks)
      dev->callbacks = *pCreateData->pCallbacks;
   dev->pipe = pipe;
   dev->cso = cso_create_context(pipe, 0);
   dev->uploader = u_upload_create_default(pipe);
   if (!dev->cso || !dev->uploader) {
      D3D9DestroyDevice(dev);
      return E_OUTOFMEMORY;
   }

   dev->empty_vs = CreateEmptyShaderNir(pipe, MESA_SHADER_VERTEX);
   dev->empty_fs = CreateEmptyShaderNir(pipe, MESA_SHADER_FRAGMENT);
   if (!dev->empty_vs || !dev->empty_fs) {
      D3D9DestroyDevice(dev);
      return E_OUTOFMEMORY;
   }
   pipe->bind_vs_state(pipe, dev->empty_vs);
   pipe->bind_fs_state(pipe, dev->empty_fs);

   /* 1x1 dummy texture for unbound D3D9 sampler slots (d3d9.dll-synthesized FFP
    * shaders and SM3 shaders with conditional null-sampler guards still declare
    * the sampler in NIR, and pvr_native requires every used slot to be bound). */
   {
      struct pipe_resource tmpl;
      memset(&tmpl, 0, sizeof(tmpl));
      tmpl.target = PIPE_TEXTURE_2D;
      tmpl.format = PIPE_FORMAT_B8G8R8A8_UNORM;
      tmpl.width0 = 1;
      tmpl.height0 = 1;
      tmpl.depth0 = 1;
      tmpl.array_size = 1;
      tmpl.bind = PIPE_BIND_SAMPLER_VIEW;
      dev->dummy_tex = screen->resource_create(screen, &tmpl);
      if (dev->dummy_tex) {
         const uint32_t zero_px = 0xFF000000u; /* (0,0,0,1) per D3D9 unbound sampler spec */
         struct pipe_box box;
         u_box_2d(0, 0, 1, 1, &box);
         pipe->texture_subdata(pipe, dev->dummy_tex, 0, PIPE_MAP_WRITE, &box, &zero_px, 4, 4);
         struct pipe_sampler_view sv;
         u_sampler_view_default_template(&sv, dev->dummy_tex, tmpl.format);
         dev->dummy_sview = pipe->create_sampler_view(pipe, dev->dummy_tex, &sv);
      }
   }

   /* Create WDDM context & paging queue for Present/Residency */
   if (dev->callbacks.pfnCreateContextCb) {
      D3DDDICB_CREATECONTEXT ctxCb;
      memset(&ctxCb, 0, sizeof(ctxCb));
      ctxCb.NodeOrdinal = 0;
      ctxCb.EngineAffinity = 1;
      if (SUCCEEDED(dev->callbacks.pfnCreateContextCb(dev->hRTDevice, &ctxCb)) &&
          ctxCb.hContext != NULL) {
         dev->hContext = ctxCb.hContext;
         dev->has_wddm_context = true;
      }
   }
   if (dev->callbacks.pfnCreatePagingQueueCb) {
      D3DDDICB_CREATEPAGINGQUEUE pq;
      memset(&pq, 0, sizeof(pq));
      pq.Priority = D3DDDI_PAGINGQUEUE_PRIORITY_NORMAL;
      if (SUCCEEDED(dev->callbacks.pfnCreatePagingQueueCb(dev->hRTDevice, &pq))) {
         dev->hPagingQueue = pq.hPagingQueue;
         dev->hPagingSyncObject = pq.hSyncObject;
         dev->pPagingFenceValue = static_cast<UINT64 *>(pq.FenceValueCPUVirtualAddress);
      }
   }

   D3D9InitDefaultState(dev);

   /* Populate D3DDDI_DEVICEFUNCS respecting negotiated driver_version so
    * DirectDraw (Vista-sized D3DDDI_DEVICEFUNCS) is never overrun and
    * WDDM 1.3/2.0 D3D9 gets NULL v1 pointers paired with non-NULL v2 pointers. */
   const UINT dv = adapter->driver_version;
   const bool use_win8   = (dv >= D3D_UMD_INTERFACE_VERSION_WIN8);
   const bool use_wddm13 = (dv >= D3D_UMD_INTERFACE_VERSION_WDDM1_3);
   const bool use_wddm20 = (dv >= D3D_UMD_INTERFACE_VERSION_WDDM2_0);

   D3DDDI_DEVICEFUNCS *f = pCreateData->pDeviceFuncs;
   f->pfnSetRenderState           = D3D9SetRenderState;
   f->pfnUpdateWInfo              = D3D9UpdateWInfo;
   f->pfnValidateDevice           = D3D9ValidateDevice;
   f->pfnSetTextureStageState     = D3D9SetTextureStageState;
   f->pfnSetTexture               = D3D9SetTexture;
   f->pfnSetPixelShader           = D3D9SetPixelShader;
   f->pfnSetPixelShaderConst      = D3D9SetPixelShaderConst;
   f->pfnSetStreamSourceUm        = D3D9SetStreamSourceUm;
   f->pfnSetIndices               = D3D9SetIndices;
   f->pfnSetIndicesUm             = D3D9SetIndicesUm;
   f->pfnDrawPrimitive            = D3D9DrawPrimitive;
   f->pfnDrawIndexedPrimitive     = D3D9DrawIndexedPrimitive;
   f->pfnDrawRectPatch            = D3D9DrawRectPatch;
   f->pfnDrawTriPatch             = D3D9DrawTriPatch;
   f->pfnDrawPrimitive2           = D3D9DrawPrimitive2;
   f->pfnDrawIndexedPrimitive2    = D3D9DrawIndexedPrimitive2;
   if (!use_win8) {
      f->pfnVolBlt                = D3D9VolBlt;
      f->pfnBufBlt                = D3D9BufBlt;
      f->pfnTexBlt                = D3D9TexBlt;
   }
   f->pfnStateSet                 = D3D9StateSet;
   f->pfnSetPriority              = D3D9SetPriority;
   f->pfnClear                    = D3D9Clear;
   f->pfnUpdatePalette            = D3D9UpdatePalette;
   f->pfnSetPalette               = D3D9SetPalette;
   f->pfnSetVertexShaderConst     = D3D9SetVertexShaderConst;
   f->pfnMultiplyTransform        = D3D9MultiplyTransform;
   f->pfnSetTransform             = D3D9SetTransform;
   f->pfnSetViewport              = D3D9SetViewport;
   f->pfnSetZRange                = D3D9SetZRange;
   f->pfnSetMaterial              = D3D9SetMaterial;
   f->pfnSetLight                 = D3D9SetLight;
   f->pfnCreateLight              = D3D9CreateLight;
   f->pfnDestroyLight             = D3D9DestroyLight;
   f->pfnSetClipPlane             = D3D9SetClipPlane;
   f->pfnGetInfo                  = D3D9GetInfo;
   f->pfnLock                     = D3D9Lock;
   f->pfnUnlock                   = D3D9Unlock;
   if (!use_win8) {
      f->pfnCreateResource        = D3D9CreateResource;
   }
   f->pfnDestroyResource          = D3D9DestroyResource;
   f->pfnSetDisplayMode           = D3D9SetDisplayMode;
   if (!use_wddm13) {
      f->pfnPresent               = D3D9Present;
      f->pfnFlush                 = D3D9Flush;
   }
   f->pfnCreateVertexShaderFunc   = D3D9CreateVertexShaderFunc;
   f->pfnDeleteVertexShaderFunc   = D3D9DeleteVertexShaderFunc;
   f->pfnSetVertexShaderFunc      = D3D9SetVertexShaderFunc;
   f->pfnCreateVertexShaderDecl   = D3D9CreateVertexShaderDecl;
   f->pfnDeleteVertexShaderDecl   = D3D9DeleteVertexShaderDecl;
   f->pfnSetVertexShaderDecl      = D3D9SetVertexShaderDecl;
   f->pfnSetVertexShaderConstI    = D3D9SetVertexShaderConstI;
   f->pfnSetVertexShaderConstB    = D3D9SetVertexShaderConstB;
   f->pfnSetScissorRect           = D3D9SetScissorRect;
   f->pfnSetStreamSource          = D3D9SetStreamSource;
   f->pfnSetStreamSourceFreq      = D3D9SetStreamSourceFreq;
   f->pfnSetConvolutionKernelMono = D3D9SetConvolutionKernelMono;
   f->pfnComposeRects             = D3D9ComposeRects;
   f->pfnBlt                      = D3D9Blt;
   f->pfnColorFill                = D3D9ColorFill;
   f->pfnDepthFill                = D3D9DepthFill;
   f->pfnCreateQuery              = D3D9CreateQuery;
   f->pfnDestroyQuery             = D3D9DestroyQuery;
   f->pfnIssueQuery               = D3D9IssueQuery;
   f->pfnGetQueryData             = D3D9GetQueryData;
   f->pfnSetRenderTarget          = D3D9SetRenderTarget;
   f->pfnSetDepthStencil          = D3D9SetDepthStencil;
   f->pfnGenerateMipSubLevels     = D3D9GenerateMipSubLevels;
   f->pfnSetPixelShaderConstI     = D3D9SetPixelShaderConstI;
   f->pfnSetPixelShaderConstB     = D3D9SetPixelShaderConstB;
   f->pfnCreatePixelShader        = D3D9CreatePixelShader;
   f->pfnDeletePixelShader        = D3D9DeletePixelShader;
   f->pfnDestroyDevice            = D3D9DestroyDevice;
   f->pfnQueryResourceResidency   = D3D9QueryResourceResidency;
   f->pfnOpenResource             = D3D9OpenResource;
   f->pfnLockAsync                = D3D9LockAsync;
   f->pfnUnlockAsync              = D3D9UnlockAsync;
   f->pfnRename                   = D3D9Rename;
   f->pfnCreateDecodeDevice       = D3D9CreateDecodeDevice;
   f->pfnDestroyDecodeDevice      = D3D9DestroyDecodeDevice;
   f->pfnSetDecodeRenderTarget    = D3D9SetDecodeRenderTarget;
   f->pfnDecodeBeginFrame         = D3D9DecodeBeginFrame;
   f->pfnDecodeEndFrame           = D3D9DecodeEndFrame;
   f->pfnDecodeExecute            = D3D9DecodeExecute;
   f->pfnDecodeExtensionExecute   = D3D9DecodeExtensionExecute;
   f->pfnCreateVideoProcessDevice = D3D9CreateVideoProcessDevice;
   f->pfnDestroyVideoProcessDevice = D3D9DestroyVideoProcessDevice;
   f->pfnVideoProcessBeginFrame   = D3D9VideoProcessBeginFrame;
   f->pfnVideoProcessEndFrame     = D3D9VideoProcessEndFrame;
   f->pfnSetVideoProcessRenderTarget = D3D9SetVideoProcessRenderTarget;
   f->pfnVideoProcessBlt          = D3D9VideoProcessBlt;
#if (D3D_UMD_INTERFACE_VERSION >= D3D_UMD_INTERFACE_VERSION_WIN7)
   if (dv >= D3D_UMD_INTERFACE_VERSION_WIN7) {
      f->pfnGetPitch              = D3D9GetPitch;
      f->pfnResolveSharedResource = D3D9ResolveSharedResource;
   }
#endif
#if (D3D_UMD_INTERFACE_VERSION >= D3D_UMD_INTERFACE_VERSION_WIN8)
   if (use_win8) {
      f->pfnVolBlt1               = D3D9VolBlt1;
      f->pfnBufBlt1               = D3D9BufBlt1;
      f->pfnTexBlt1               = D3D9TexBlt1;
      f->pfnDiscard               = D3D9Discard;
      f->pfnOfferResources        = D3D9OfferResources;
      f->pfnReclaimResources      = D3D9ReclaimResources;
      f->pfnCheckDirectFlipSupport = D3D9CheckDirectFlipSupport;
      f->pfnCreateResource2       = D3D9CreateResource2;
      f->pfnCheckMultiPlaneOverlaySupport = D3D9CheckMultiPlaneOverlaySupport;
      f->pfnPresentMultiPlaneOverlay = D3D9PresentMultiPlaneOverlay;
   }
#endif
#if (D3D_UMD_INTERFACE_VERSION >= D3D_UMD_INTERFACE_VERSION_WDDM1_3)
   if (use_wddm13) {
      f->pfnFlush1                = D3D9Flush1;
      f->pfnCheckCounterInfo      = D3D9CheckCounterInfo;
      f->pfnCheckCounter          = D3D9CheckCounter;
      f->pfnUpdateSubresourceUP   = D3D9UpdateSubresourceUP;
      f->pfnPresent1              = D3D9Present1;
      f->pfnCheckPresentDurationSupport = D3D9CheckPresentDurationSupport;
      f->pfnSetMarker             = D3D9SetMarker;
      f->pfnSetMarkerMode         = D3D9SetMarkerMode;
   }
#endif
#if (D3D_UMD_INTERFACE_VERSION >= D3D_UMD_INTERFACE_VERSION_WDDM2_0)
   if (use_wddm20) {
      f->pfnTrimResidencySet      = D3D9TrimResidencySet;
   }
#endif

   pCreateData->hDevice = dev;
   sunxi_trace_printf("SUNXI_D3D9[pid=%lu]: CreateDevice iface=%u ver=0x%08x wddmCtx=%d\n",
                      GetCurrentProcessId(), pCreateData->Interface, pCreateData->Version,
                      dev->has_wddm_context ? 1 : 0);
   return S_OK;
}
