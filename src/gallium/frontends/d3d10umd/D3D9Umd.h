/* SPDX-License-Identifier: MIT */

/*
 * D3D9Umd.h --
 *    Native WDDM D3D9 / D3D9Ex / D3D8 / DirectDraw User-Mode Display Driver
 *    running directly on PowerVR Gallium (pvr_native_screen) + Sm3Nir.
 */

#ifndef SUNXI_D3D9_UMD_H
#define SUNXI_D3D9_UMD_H

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

/* Pull WDDM D3D9 DDI + D3D9/D3D8/DDraw types */
#include <d3d9types.h>
#include <d3d9caps.h>
#include <d3d8caps.h>
#include <d3dumddi.h>

#include <stdint.h>
#include <stdbool.h>
#include <string>
#include <unordered_map>
#include <vector>

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "pipe/p_defines.h"
#include "cso_cache/cso_context.h"
#include "util/u_inlines.h"
#include "util/u_upload_mgr.h"
#include "util/format/u_format.h"

#include "Sm3Nir.h"
#include "SharedScreen.h"


/* Zero-copy / scanout exports from pvr_native */
extern "C" bool pvr_native_owns_screen(const struct pipe_screen *screen);
extern "C" bool pvr_native_share_export(struct pipe_context *ctx, struct pipe_resource *resource, uint64_t token);
extern "C" bool pvr_native_share_present(struct pipe_context *ctx, struct pipe_resource *resource);
extern "C" bool pvr_native_share_flush(struct pipe_context *ctx, struct pipe_resource *resource, uint64_t token,
                                       uint64_t *seq);
extern "C" struct pipe_resource *pvr_native_share_import(struct pipe_screen *screen,
                                                         const struct pipe_resource *templ,
                                                         uint64_t token, unsigned stride);
extern "C" int pvr_native_os_process_gpu_priority(void);
extern "C" bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle,
                                            uint64_t *size, unsigned *stride);
extern "C" struct pipe_resource *pvr_native_resource_alias(struct pipe_resource *parent, size_t offset,
                                                           unsigned format, unsigned width,
                                                           unsigned height, unsigned stride);

#define D3D9_RESOURCE_FLAG_ENGINE (PIPE_RESOURCE_FLAG_DRV_PRIV << 2)

/* D3D9 limits */
#define D3D9_MAX_RTS           4
#define D3D9_MAX_STREAMS      16
#define D3D9_MAX_PS_SAMPLERS  16
#define D3D9_MAX_VS_SAMPLERS   4
#define D3D9_MAX_TEXTURES     (D3D9_MAX_PS_SAMPLERS + D3D9_MAX_VS_SAMPLERS)
#define D3D9_VS_SAMPLER_BASE  256  /* D3DDMAPSAMPLER=256, D3DVERTEXTEXTURESAMPLER0=257 */
#define D3D9_MAX_VS_CONST_F   256
#define D3D9_MAX_PS_CONST_F   224
#define D3D9_MAX_CONST_I       16
#define D3D9_MAX_CONST_B       16
#define D3D9_MAX_CLIP_PLANES    6
#define D3D9_MAX_LIGHTS         8
#define D3D9_MAX_STAGES         8
#define D3D9_MAX_RS           256

struct D3D9Adapter {
   HANDLE                  hRTAdapter;
   UINT                    Interface;
   UINT                    Version;
   UINT                    driver_version;
   D3DDDI_ADAPTERCALLBACKS callbacks;
   struct pipe_screen     *screen;
   bool                    is_pvr_native;
};

struct D3D9Resource {
   HANDLE                  hRTResource;
   D3DKMT_HANDLE           hKMResource;
   D3DKMT_HANDLE           hAllocation;
   D3DDDIFORMAT            d3d_format;
   enum pipe_format        pipe_format;
   D3DDDI_POOL             pool;
   D3DDDI_RESOURCEFLAGS    flags;
   UINT                    width;
   UINT                    height;
   UINT                    depth;
   UINT                    mip_levels;
   UINT                    surf_count;
   UINT                    samples;
   UINT                    fvf;
   UINT                    wddm_pitch;
   uint64_t                share_token;
   /* The OS surface this back buffer is presented to, once the kernel driver
    * offers it (SUNXI_WDDM_SHARE_ESC_GPUDST): the GPU copies each frame there. */
   struct pipe_resource   *gpu_dst;
   uint32_t                gpu_dst_id;
   uint32_t                gpu_dst_fail;      /* refusals: no more asking after 4 */
   uint32_t                gpu_dst_x, gpu_dst_y;
   bool                    is_buffer;
   bool                    is_cube;
   bool                    is_volume;
   bool                    wddm_primary;
   bool                    wddm_shared;
   bool                    zc_exported;
   bool                    bc_emul;
   bool                    is_nv12;
   bool                    is_decode_buf;
   UINT                    nv12_bpc;
   UINT                    nv12_height;
   UINT                    nv12_slices;
   struct pipe_resource   *res;
   struct pipe_sampler_view *sview;
   struct pipe_sampler_view *sview_srgb;
   /* Active Lock transfers (indexed by subresource) */
   std::vector<struct pipe_transfer *> transfers;
   /* Caller-owned system memory pointers for D3DPOOL_SYSTEMMEM surfaces */
   struct SysMemSurf {
      void *ptr;
      UINT  pitch;
      UINT  slice_pitch;
      UINT  width;
      UINT  height;
      UINT  depth;
   };
   std::vector<SysMemSurf> sysmem_surfs;
   bool                    has_sysmem;
   /* CPU staging for sysmem/lockable or BC emulation */
   std::vector<uint8_t>    cpu_shadow;
   uint32_t                cpu_pitch;
};

struct D3D9VertexDecl {
   std::vector<D3DDDIVERTEXELEMENT> elements;
   bool has_positiont;
   bool has_normal;
   bool has_diffuse;
   bool has_specular;
   uint8_t texcoord_mask;
};

struct D3D9Shader {
   bool                 is_ps;
   std::vector<uint32_t> bytecode;
   struct Sm3ShaderMeta meta;
   void                *cso;      /* pipe VS (no-clip fast path) or FS handle */
   struct Sm3ShaderMeta meta_clip;
   void                *cso_clip; /* lazy-compiled VS variant with user clip planes */
};

struct D3D9Query {
   D3DDDIQUERYTYPE          type;
   struct pipe_query       *pq;
   struct pipe_fence_handle *fence;
   bool                     active;
   bool                     issued;
   UINT64                   cached_value;
};

struct D3D9StreamBinding {
   D3D9Resource *vb;
   UINT          offset;
   UINT          stride;
   UINT          freq;
   const void   *um_ptr;
   bool          is_um;
};

struct D3D9StageState {
   UINT color_op;
   UINT color_arg0;
   UINT color_arg1;
   UINT color_arg2;
   UINT alpha_op;
   UINT alpha_arg0;
   UINT alpha_arg1;
   UINT alpha_arg2;
   UINT texcoord_index;
   UINT tex_transform_flags;
   UINT result_arg;
   UINT constant_color;
   float bump_mat00, bump_mat01, bump_mat10, bump_mat11;
   float bump_scale, bump_offset;
   /* Sampler state (stages 0..15 for PS, plus 4 VS samplers at 16..19) */
   UINT addr_u, addr_v, addr_w;
   UINT border_color;
   UINT mag_filter, min_filter, mip_filter;
   float mip_lod_bias;
   UINT max_mip_level;
   UINT max_anisotropy;
   UINT srgb_texture;
};

struct D3D9LightSlot {
   bool         created;
   bool         enabled;
   D3DDDI_LIGHT data;
};

/* Snapshot for StateSet (D3DSTATEBLOCK) */
struct D3D9StateSnapshot {
   UINT              rs[D3D9_MAX_RS];
   D3D9StageState    stages[D3D9_MAX_TEXTURES];
   D3DMATRIX         world;
   D3DMATRIX         view;
   D3DMATRIX         proj;
   D3DMATRIX         tex_mat[D3D9_MAX_STAGES];
   D3DDDIARG_SETMATERIAL material;
   D3D9LightSlot     lights[D3D9_MAX_LIGHTS];
   float             clip_planes[D3D9_MAX_CLIP_PLANES][4];
   float             vs_const_f[D3D9_MAX_VS_CONST_F][4];
   int32_t           vs_const_i[D3D9_MAX_CONST_I][4];
   uint32_t          vs_const_b[D3D9_MAX_CONST_B];
   float             ps_const_f[D3D9_MAX_PS_CONST_F][4];
   int32_t           ps_const_i[D3D9_MAX_CONST_I][4];
   uint32_t          ps_const_b[D3D9_MAX_CONST_B];
   D3D9VertexDecl   *vdecl;
   D3D9Shader       *vs;
   D3D9Shader       *ps;
   D3D9Resource     *textures[D3D9_MAX_TEXTURES];
   D3D9StreamBinding streams[D3D9_MAX_STREAMS];
   D3D9Resource     *ib;
   UINT              ib_stride;
   D3DDDIARG_VIEWPORTINFO viewport;
   D3DDDIARG_ZRANGE  zrange;
   RECT              scissor;
};

struct D3D9StateBlock {
   D3DSTATEBLOCKTYPE type;
   D3D9StateSnapshot snap;
};

struct D3D9FfpCacheEntry {
   void               *cso;
   struct Sm3ShaderMeta meta;
};

struct D3D9Device {
   D3D9Adapter          *adapter;
   HANDLE                hRTDevice;
   UINT                  Interface;
   UINT                  Version;
   D3DDDI_DEVICECALLBACKS callbacks;
   HANDLE                hContext;
   D3DKMT_HANDLE         hPagingQueue;
   D3DKMT_HANDLE         hPagingSyncObject;
   UINT64               *pPagingFenceValue;
   UINT64                paging_fence;
   bool                  has_wddm_context;

   struct pipe_context  *pipe;
   struct cso_context   *cso;
   struct u_upload_mgr  *uploader;
   void                 *empty_vs;
   void                 *empty_fs;
   struct pipe_resource     *dummy_tex;
   struct pipe_sampler_view *dummy_sview;

   /* Active render targets & depth-stencil */
   D3D9Resource         *rts[D3D9_MAX_RTS];
   UINT                  rt_subres[D3D9_MAX_RTS];
   D3D9Resource         *ds;
   UINT                  ds_subres;
   bool                  fb_dirty;

   /* Active pipeline state */
   UINT                  rs[D3D9_MAX_RS];
   D3D9StageState        stages[D3D9_MAX_TEXTURES];
   D3DMATRIX             world;
   D3DMATRIX             view;
   D3DMATRIX             proj;
   D3DMATRIX             tex_mat[D3D9_MAX_STAGES];
   D3DDDIARG_SETMATERIAL material;
   D3D9LightSlot         lights[D3D9_MAX_LIGHTS];
   float                 clip_planes[D3D9_MAX_CLIP_PLANES][4];

   /* Shader constants */
   float                 vs_const_f[D3D9_MAX_VS_CONST_F][4];
   int32_t               vs_const_i[D3D9_MAX_CONST_I][4];
   uint32_t              vs_const_b[D3D9_MAX_CONST_B];
   float                 ps_const_f[D3D9_MAX_PS_CONST_F][4];
   int32_t               ps_const_i[D3D9_MAX_CONST_I][4];
   uint32_t              ps_const_b[D3D9_MAX_CONST_B];

   /* Shaders & vertex input */
   D3D9VertexDecl       *vdecl;
   D3D9Shader           *vs;
   D3D9Shader           *ps;
   D3D9Resource         *textures[D3D9_MAX_TEXTURES];
   D3D9StreamBinding     streams[D3D9_MAX_STREAMS];
   D3D9Resource         *ib;
   UINT                  ib_stride;
   const void           *ib_um_ptr;
   bool                  ib_is_um;

   /* Viewport / ZRange / Scissor */
   D3DDDIARG_VIEWPORTINFO viewport;
   D3DDDIARG_ZRANGE      zrange;
   RECT                  scissor;

   /* Dirty flags */
   bool                  blend_dirty;
   bool                  dsa_dirty;
   bool                  rast_dirty;
   bool                  vp_dirty;
   bool                  scissor_dirty;
   bool                  samplers_dirty;
   bool                  textures_dirty;
   bool                  vs_const_dirty;
   bool                  ps_const_dirty;
   bool                  ffp_dirty;

   /* FFP shader caches (key bytes -> CSO + meta) */
   std::unordered_map<std::string, D3D9FfpCacheEntry> ffp_vs_cache;
   std::unordered_map<std::string, D3D9FfpCacheEntry> ffp_ps_cache;

   /* StateBlock recording */
   bool                  recording_sb;
   D3D9StateBlock       *active_sb;

   /* Cached pipe states */
   void                 *sampler_cso[D3D9_MAX_TEXTURES];
   struct pipe_resource *cbuf_vs[SM3_CBV_COUNT];
   struct pipe_resource *cbuf_ps[SM3_CBV_COUNT];

   /* Lazily-initialized DXVA2 Video Processor GPU state (D3D9Video.cpp) */
   struct D3D9VideoGpu  *vp_gpu;
};

/* Helpers shared between D3D9Adapter.cpp and D3D9Device.cpp */
enum pipe_format D3D9FormatToPipe(D3DDDIFORMAT fmt, bool srgb);
UINT D3D9FormatToDxgi(D3DDDIFORMAT fmt);
UINT D3D9FormatBpp(D3DDDIFORMAT fmt);
HRESULT APIENTRY D3D9CreateDevice(HANDLE hAdapter, D3DDDIARG_CREATEDEVICE *pCreateData);

/* DXVA2 hardware video decode (D3D9Video.cpp) */
HRESULT D3D9VideoGetCaps(D3D9Adapter *adapter, CONST D3DDDIARG_GETCAPS *pData);
HRESULT APIENTRY D3D9CreateDecodeDevice(HANDLE hDevice, D3DDDIARG_CREATEDECODEDEVICE *pData);
HRESULT APIENTRY D3D9DestroyDecodeDevice(HANDLE hDevice, HANDLE hDecode);
HRESULT APIENTRY D3D9SetDecodeRenderTarget(HANDLE hDevice, CONST D3DDDIARG_SETDECODERENDERTARGET *pData);
HRESULT APIENTRY D3D9DecodeBeginFrame(HANDLE hDevice, D3DDDIARG_DECODEBEGINFRAME *pData);
HRESULT APIENTRY D3D9DecodeEndFrame(HANDLE hDevice, D3DDDIARG_DECODEENDFRAME *pData);
HRESULT APIENTRY D3D9DecodeExecute(HANDLE hDevice, CONST D3DDDIARG_DECODEEXECUTE *pData);
HRESULT APIENTRY D3D9DecodeExtensionExecute(HANDLE hDevice, CONST D3DDDIARG_DECODEEXTENSIONEXECUTE *pData);

/* DXVA2 hardware video processor (D3D9Video.cpp) */
void D3D9VideoDestroyDevice(D3D9Device *dev);
HRESULT APIENTRY D3D9CreateVideoProcessDevice(HANDLE hDevice, D3DDDIARG_CREATEVIDEOPROCESSDEVICE *pData);
HRESULT APIENTRY D3D9DestroyVideoProcessDevice(HANDLE hDevice, HANDLE hVideoProcess);
HRESULT APIENTRY D3D9VideoProcessBeginFrame(HANDLE hDevice, HANDLE hVideoProcess);
HRESULT APIENTRY D3D9VideoProcessEndFrame(HANDLE hDevice, D3DDDIARG_VIDEOPROCESSENDFRAME *pData);
HRESULT APIENTRY D3D9SetVideoProcessRenderTarget(HANDLE hDevice, CONST D3DDDIARG_SETVIDEOPROCESSRENDERTARGET *pData);
HRESULT APIENTRY D3D9VideoProcessBlt(HANDLE hDevice, CONST D3DDDIARG_VIDEOPROCESSBLT *pData);

#endif /* SUNXI_D3D9_UMD_H */
