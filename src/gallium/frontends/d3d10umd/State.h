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
 * State.h --
 *    State declarations.
 */


#include "DriverIncludes.h"
#include "util/u_hash_table.h"
#include "cso_cache/cso_context.h"
#include "util/sunxi_trace.h"
#include "ShaderParse.h"
#include "DxbcNir.h"

#define SUPPORT_MSAA 1   /* runtime switch: SunxiMsaaEnabled() in Device.cpp */
#define SUPPORT_D3D10_1 1
#define SUPPORT_D3D11 1   /* D3D11.0 / D3D11.1 DDI at levels 10_0 / 10_1 (D3D11Device.cpp);
                           * runtime switch: SunxiD3D10DdiOnly() in Adapter.cpp */


struct Adapter
{
   struct pipe_screen *screen;
   HANDLE hRTAdapter;   /* runtime adapter handle, for pfnEscapeCb */
};


static inline Adapter *
CastAdapter(D3D10DDI_HADAPTER hAdapter)
{
   return static_cast<Adapter *>(hAdapter.pDrvPrivate);
}

struct Shader
{
   void *handle;
   void *handle_dual;      /* pixel shader variant for dual-source blending, made on first use (NIR screens) */
   void *handle_alpha;     /* variant for A8_UNORM render targets, see Device::alpha_targets */
   unsigned alpha_key;     /* those targets, 0x100: dual-source; 0: none made */
   uint type;
   struct pipe_shader_state state;
   unsigned output_mapping[PIPE_MAX_SHADER_OUTPUTS];
   bool output_resolved;
   unsigned *sunxi_code;   /* copy of the DXBC tokens, for the draw trace dump */
   struct Shader_tex_slots tex_slots;   /* texture unit -> (t#, s#); count 0: identity */
   struct nir_shader *dxbc_nir;   /* SUNXI_DXBC=spirv: NIR of the DXBC -> SPIR-V path (DxbcNir.h),
                                   * cloned for each shader state; NULL: the TGSI path */
   /* Feature level 11_0 (D3D11Device.cpp, Device::level11): the shader
    * images and shader buffers the shader reads (bindings.images /
    * num_ssbos 0: none). */
   struct dxbc_nir_bindings bindings;
   /* Domain shaders: the driver state per hull shader tessellator state
    * (dxbc_nir_merge_tess_info), made when a pair is first bound; key 0:
    * free. handle stays NULL for a domain shader. */
   struct {
      uint32_t key;
      void *handle;
   } tes_variants[4];
   /* The resources (t#, D3D10_SB_RESOURCE_DIMENSION) and constant buffers (in
    * 16-byte constants, 0: any size) the code declares: what is read from
    * those the application leaves empty is 0 (NullShaderView, BindNullConstants). */
   uint8_t num_res;
   uint8_t res_reg[128], res_dim[128];
   bool compares;            /* declares a comparison sampler */
   uint16_t cb_mask;
   uint16_t cb_size[16];
   /* Stream output of a geometry shader (D3D output registers). One without
    * code streams what the vertex shader writes: variants of the vertex
    * shaders it was used with (Shader::serial), owned by this shader. */
   struct pipe_stream_output_info so_regs;
   bool so_no_raster;        /* D3D11_SO_NO_RASTERIZED_STREAM */
   LONG serial;              /* vertex shaders: never used twice */
   int position_reg;         /* vertex shaders: the register of SV_Position, or -1 */
   struct {
      LONG vs_serial;
      void *handle;
   } so_vs[4];
};

struct Query;
struct ElementLayout;
struct UnorderedAccessView;

/* D3D11_PS_CS_UAV_REGISTER_COUNT of feature level 11_0. */
#define SUNXI_MAX_UAVS 8

struct Device
{
   struct pipe_context *pipe;
   struct pipe_screen *own_screen;   /* SunxiAcquireDeviceScreen; NULL: pipe is on the adapter's */
   /* Pipelined zero-copy presents: the token of the back buffer presented
    * last, whose kernel-driver copy may still run (SunxiZeroCopyBltPresent). */
   uint64_t zc_prev_token;

   struct cso_context *cso;
   struct pipe_framebuffer_state fb;
   struct pipe_vertex_buffer vertex_buffers[PIPE_MAX_ATTRIBS];
   unsigned vertex_strides[PIPE_MAX_ATTRIBS];
   struct pipe_resource *index_buffer;
   struct pipe_resource *sunxi_vs_cb[4];   /* debug: VS constant buffers (not referenced) */
   struct pipe_resource *sunxi_ps_cb[4];   /* debug: PS constant buffers (not referenced) */
   unsigned restart_index;
   unsigned index_size;
   unsigned ib_offset;
   void *samplers[MESA_SHADER_STAGES][PIPE_MAX_SAMPLERS];
   struct pipe_sampler_view *sampler_views[MESA_SHADER_STAGES][PIPE_MAX_SHADER_SAMPLER_VIEWS];
   bool nir_shaders;                  /* the screen takes NIR only (the PowerVR Gallium driver) */
   void *fs_current;                  /* the pixel shader state bound in the driver */
   void *default_sampler;             /* the D3D default sampler, bound to every slot the application left empty */
   unsigned max_samplers[MESA_SHADER_STAGES];        /* how many slots the screen has per stage */
   unsigned max_sampler_views[MESA_SHADER_STAGES];

   void *empty_fs;
   struct Shader *sunxi_ps;           /* bound pixel shader, for the draw trace */
   struct BlendState *sunxi_blend;    /* bound blend state, for the draw trace */
   float sunxi_blend_color[4];
   void *empty_vs;

   enum mesa_prim primitive;

   struct pipe_stream_output_target *so_targets[PIPE_MAX_SO_BUFFERS];
   struct pipe_stream_output_target *draw_so_target;
   Shader *bound_empty_gs;
   Shader *bound_vs;
   Shader *stage_shader[MESA_SHADER_STAGES];   /* D3D shader bound per stage (texture slot pairing) */

   unsigned max_dual_source_render_targets;

   D3D10DDI_HRTCORELAYER  hRTCoreLayer;

   HANDLE hDevice;
   HANDLE hContext;
   bool has_wddm_context;
   /* GPU engine time for the OS (Device.cpp SunxiTrackGpuWork / SunxiTrackVideoWork):
    * per WDDM node (0=3D, 1=Compute, 2=Copy, 3=Video Decode, 4=Video Processing),
    * the context the tracking packets go to (node 0: hContext; nodes 1..4 created
    * lazily on first job), its command buffer and lists as the runtime last handed
    * them out, and the newest job sequence already tracked. track_state: 0 = not
    * decided, 1 = on, -1 = off. */
   struct {
      HANDLE hContext;
      void *pCommandBuffer;
      UINT CommandBufferSize;
      UINT AllocationListSize;
      UINT PatchLocationListSize;
      uint64_t seq;
      bool own_context;   /* made for tracking: destroyed with the device */
      bool failed;
   } track[5];
   int track_state;
   struct Resource *rt_resources[PIPE_MAX_COLOR_BUFS];
   /* Resource behind each bound shader resource view, to refresh resources
    * opened from another process (DWM sampling app/LogonUI surfaces) at
    * draw time: the runtime filters redundant SetShaderResources calls. */
   struct Resource *srv_owner[MESA_SHADER_STAGES][PIPE_MAX_SHADER_SAMPLER_VIEWS];
   unsigned sunxi_opened_srv_count;
   /* Resources lent to GDI (Resource::gdi_lent). */
   unsigned sunxi_num_gdi_lent;
   /* Bumped by _Present: shared sources are refreshed at most once per frame. */
   unsigned present_serial;
   /* The view bound at each slot of srv_owner, for _RotateResourceIdentities
    * (SunxiSrvFollowResource): a view is not on any list, because the
    * runtime may never destroy the views an application releases. */
   struct ShaderResourceView *srv_bound[MESA_SHADER_STAGES][PIPE_MAX_SHADER_SAMPLER_VIEWS];
   /* Images of destroyed primaries that were still on screen (direct
    * scan-out): kept until a later flip moved the screen elsewhere, so the
    * display engine never shows freed memory. See SunxiScanoutReap. */
   struct {
      struct pipe_resource *resource;
      uint64_t key;
   } scanout_zombies[8];
   /* The primary of the last SetDisplayMode, until frames were presented on
    * the mode, and the destroyed one that is kept until the next mode
    * (0 = none). See SunxiModesetHold. */
   D3DKMT_HANDLE modeset_alloc;
   D3DKMT_HANDLE modeset_held;
   unsigned modeset_presents;
   /* When to ask again for storage the display engine can show, for a
    * primary that did not get it (GetTickCount64), and how long to wait
    * after the next refusal. See SunxiScanoutRetry. */
   uint64_t scanout_retry_at;
   unsigned scanout_retry_wait;
   /* Shared surfaces this device drew into or cleared since its last present.
    * Presentable shared surfaces (DComp atlases) are published only at a
    * present; _Present also publishes these, so that a surface the device
    * never presents itself (DWM's own glyph atlas with the caption buttons)
    * still reaches the other device that opened it. */
   struct Resource *sunxi_dirty_shared[16];
   unsigned sunxi_num_dirty_shared;
   HANDLE hRTAdapter;   /* copied from the Adapter, for pfnEscapeCb */
   /* WDDM 2.x residency (SunxiWddmMakeResident): one paging queue per device.
    * residency_state: 0 = not tried, 1 = paging queue ready, 2 = unavailable (WDDM 1.x). */
   unsigned residency_state;
   D3DKMT_HANDLE hPagingQueue;
   D3DKMT_HANDLE hPagingSync;

   D3DDDI_DEVICECALLBACKS KTCallbacks;
   D3D10DDI_CORELAYER_DEVICECALLBACKS UMCallbacks;
   DXGI_DDI_BASE_CALLBACKS *pDXGIBaseCallbacks;

   INT LastEmittedQuerySeqNo;
   INT LastFinishedQuerySeqNo;

   Query *pPredicate;
   BOOL PredicateValue;

   ElementLayout *element_layout;
   BOOL velems_changed;
   BOOL vbuffers_changed;

   /* Device loss (see SunxiDeviceLost): set from the gallium reset callback,
    * possibly on a driver thread; the runtime is told once, on a DDI thread. */
   volatile LONG sunxi_device_lost;
   LONG sunxi_lost_reported;

   /* Feature level 11_0 (D3D11Device.cpp): the device was created at
    * pipeline level 11_0, which GetCaps offers only with both opt-ins
    * (SUNXI_D3D_DDI=11 and SUNXI_DXBC=spirv). Everything below is used only
    * then. */
   bool level11;
   Shader *bound_hs, *bound_ds, *bound_cs;
   void *bound_tes;                                    /* the domain shader variant bound */
   UnorderedAccessView *cs_uavs[SUNXI_MAX_UAVS];       /* CsSetUnorderedAccessViews */
   UnorderedAccessView *ps_uavs[SUNXI_MAX_UAVS];       /* OMSetRenderTargetsAndUnorderedAccessViews */

   /* The driver state the application bound last, which the frontend
    * otherwise only passes through: the D3D11 video processor
    * (D3D11Video.cpp) draws with its own and binds these again after. */
   void *rast_current;                     /* SetRasterizerState */
   void *dsa_current;                      /* SetDepthStencilState */
   void *gs_current;                       /* the geometry shader state bound in the driver */
   void *vs_current;                       /* the vertex shader state bound in the driver */
   struct RasterizerState *rast_state;     /* SetRasterizerState: the object rast_current is of */
   struct DepthStencilState *dsa_state;    /* SetDepthStencilState: the object dsa_current is of */
   unsigned dsv_read_only;                 /* DepthStencilView::read_only of the bound view */
   /* The bound render targets that are A8_UNORM, stored as R8_UNORM: the pixel
    * shader writes its alpha to red, and red blends as alpha does. */
   unsigned alpha_targets;
   struct Shader *bound_gs;                /* GsSetShader, with code or without */
   /* What takes the place of resources the application left unbound. */
   struct pipe_resource *zero_buffer;
   struct pipe_sampler_view *null_views[2][11];   /* [depth format][D3D10_SB_RESOURCE_DIMENSION] */
   uint16_t cb_bound[MESA_SHADER_STAGES];         /* constant buffer slots the application filled */
   uint16_t cb_null_size[MESA_SHADER_STAGES][16]; /* constants of zeros bound to an empty slot */
   unsigned sample_mask;                   /* SetBlendState; ~0 until then */
   struct pipe_viewport_state viewport0;   /* SetViewports: viewport 0 */
   /* D3D11 video processor: its shaders and states, made on first use
    * (D3D11Video.cpp); NULL until then. */
   struct SunxiVideoDevice *video;
};


static inline Device *
CastDevice(D3D10DDI_HDEVICE hDevice)
{
   return static_cast<Device *>(hDevice.pDrvPrivate);
}


/*
 * The GPU work of this driver goes to the KMD through private escapes, so
 * the D3D runtime never sees a kernel call fail when the adapter goes away
 * (driver update, device restart) or the Vulkan device is lost: it has to be
 * told. Without that
 *  - a process that only reads frames (the RDP indirect display driver)
 *    keeps a dead device for ever: frozen picture, failed reconnects;
 *  - resource creation on the dead device reports E_OUTOFMEMORY, and DWM
 *    terminates itself on memory exhaustion instead of recreating its device.
 */
bool SunxiDeviceLost(Device *pDevice);          /* true once the gallium context is lost */
void SunxiReportDeviceLost(Device *pDevice);    /* DDI thread: pfnSetErrorCb(DEVICEREMOVED), once */
void SunxiNoteScreenLost(void);                 /* Adapter.cpp: next OpenAdapter gets a new screen */

/* Device.cpp, DDI thread, after a flush: one tracking packet per node for the
 * GPU jobs submitted since the last one (Task Manager engine time). */
void SunxiTrackGpuWork(Device *pDevice);
void SunxiTrackVideoWork(Device *pDevice, unsigned node, uint32_t flags, uint64_t value);
void SunxiTrackDestroy(Device *pDevice);        /* DestroyDevice: the contexts made for tracking */


static inline struct pipe_context *
CastPipeContext(D3D10DDI_HDEVICE hDevice)
{
   Device *pDevice = CastDevice(hDevice);
   return pDevice ? pDevice->pipe : NULL;
}


static inline Device *
CastDevice(DXGI_DDI_HDEVICE hDevice)
{
   return reinterpret_cast<Device *>(hDevice);
}


static inline struct pipe_context *
CastPipeDevice(DXGI_DDI_HDEVICE hDevice)
{
   Device *pDevice = CastDevice(hDevice);
   return pDevice ? pDevice->pipe : NULL;
}


/* SetError() records the DDI that failed (function and line) in the trace. */
#define SetError(hDevice, hr) SunxiSetError((hDevice), (hr), __func__, __LINE__)

static inline void
SunxiSetError(D3D10DDI_HDEVICE hDevice, HRESULT hr, const char *func, int line)
{
   if (FAILED(hr)) {
      Device *pDevice = CastDevice(hDevice);
      /* Whatever failed on a lost device failed because it is lost. */
      if (SunxiDeviceLost(pDevice)) {
         SunxiReportDeviceLost(pDevice);
         return;
      }
      /* Always traced: an app that silently drops to WARP got one of these.
       * WASSTILLDRAWING is the normal answer to a DO_NOT_WAIT poll. */
      if (hr != DXGI_DDI_ERR_WASSTILLDRAWING)
         sunxi_trace_printf("SUNXI_UMD[pid=%lu]: SetError hr=0x%08lx in %s:%d (caller %p)\n",
                            GetCurrentProcessId(), (unsigned long)hr, func, line,
                            __builtin_return_address(0));
      pDevice->UMCallbacks.pfnSetErrorCb(pDevice->hRTCoreLayer, hr);
   }
}


struct sunxi_bc;   /* sunxi_bc_emul.h */

struct Resource
{
   DXGI_FORMAT Format;
   UINT MipLevels;
   UINT NumSubResources;
   bool buffer;
   struct pipe_resource *resource;
   /* DXGI_FORMAT_NV12: resource is one linear R8 texture of the luma rows
    * then the CbCr rows (nv12_height * 3 / 2 rows); plane[0] (R8, luma) and
    * plane[1] (R8G8, chroma) are views of its BO, made on first use
    * (SunxiNv12Plane). DXGI_FORMAT_P010 is the same layout with 16-bit
    * samples: an R16 texture, planes R16 / R16G16 (nv12_bpc 2). */
   bool nv12;
   UINT nv12_bpc;                   /* bytes a component: 1 NV12, 2 P010 */
   UINT nv12_height;
   UINT nv12_slices;                /* array slices, stacked: slice k at k * pitch * nv12_height * 3 / 2 */
   struct pipe_resource **plane;    /* [nv12_slices * 2]: slice k plane p at [k * 2 + p] */
   /* Decoder targets (SunxiDecodeWaitTarget): the slices that GPU work recorded
    * since the last fence may read, and per slice the fence of the work that
    * read it before. dec_full_wait: something else than a view or a copy out of
    * it uses the texture, so a decode waits for all GPU work. */
   uint64_t dec_used;
   struct pipe_fence_handle **dec_fence;   /* [nv12_slices], from the first decode on */
   bool dec_full_wait, dec_tracked;
   struct pipe_transfer **transfers;
   struct pipe_stream_output_target *so_target;

   /* WDDM kernel allocation backing (when running as hardware UMD) */
   D3D10DDI_HRTRESOURCE hRTResource;
   D3DKMT_HANDLE hKMResource;
   D3DKMT_HANDLE hAllocation;
   UINT wddm_pitch;
   UINT wddm_width;
   UINT wddm_height;
   bool wddm_primary;
   bool wddm_shared;
   bool wddm_opened;
   /* Opened in the process that created it: shares the creator's
    * pipe_resource (same GPU memory) instead of share store copies. */
   bool sunxi_alias;
   /* Created here and registered for same-process opens (see Resource.cpp). */
   bool sunxi_alias_registered;
   /* Device::present_serial + 1 when last refreshed from the allocation (0 = never). */
   unsigned wddm_refresh_serial;
   /* KMD share store (see sunxi_wddm_alloc_priv.h): token, and the store
    * generation this process last pulled (consumers). */
   uint64_t share_token;
   unsigned share_generation;
   /* Direct scan-out (Resource.cpp, SunxiScanoutPresent): a primary whose
    * image the display engine may show itself. The key names its WDDM
    * allocation to the kernel driver; scanout_direct says the last present
    * went that way, so nothing has to be copied into the allocation. */
   uint64_t scanout_key;
   bool scanout_direct;
   /* Buffer of a swap chain that rotates by exchanging images: never drawn
    * into while it is the one on screen. Stays with the Resource. */
   bool scanout_swap;
   /* Zero-copy surface (docs/bringup/zero-copy-surfaces.md): this process
    * offers the image's pages under share_token (exported), or maps the
    * pages another process offered (imported). Neither goes through the
    * share store. Only shared resources that are not swap-chain buffers or
    * primaries (those rotate their WDDM identities). */
   bool zc_exported;
   bool zc_imported;
   /* An exported surface was published to the store at least once: a
    * reader that never imported it has something to show. */
   bool zc_published;
   /* GPU-written presents (SUNXI_WDDM_SHARE_ESC_GPUDST): the OS surface this
    * blt-model back buffer is presented to, imported; each present draws the
    * frame into it on the GPU. gpu_dst_id names it to the kernel driver;
    * gpu_dst_fail counts refusals (no more asking after a few). */
   struct pipe_resource *gpu_dst;
   uint32_t gpu_dst_id;
   uint32_t gpu_dst_fail;
   uint32_t gpu_dst_x, gpu_dst_y;   /* where the back buffer goes in it (a window: the client area) */
   /* A GDI surface opened by its pages (a window's redirection surface): presents
    * to it are done by the kernel driver, at the right place in it. */
   bool gdi_surface;
   uint64_t gdi_va, gdi_va_bytes;   /* its GPU mapping (SunxiWddmMapGpuVa) */
   /* The runtime resolved this surface for a GetDC, or for another device: GDI
    * may draw into its allocation. SunxiGdiTakeBack fetches that before the
    * next use. gdi_open: the kernel driver saw GDI open it. */
   bool gdi_lent;
   bool gdi_open;
   /* Pipe content changed since the last SyncToAlloc (draw, clear, CPU map). */
   bool wddm_dirty;
   /* Swap chain buffer (BIND_PRESENT): published at Present only, never mid-frame. */
   bool wddm_present;
   /* Large UpdateSubresource calls seen (saturates): the second one moves a
    * render target texture into storage the CPU writes directly
    * (Resource.cpp, SunxiUploadTarget). */
   unsigned char sunxi_big_uploads;
   /* D3D11 structured buffers: the structure size (StructureByteStride). */
   UINT byte_stride;
   /* A block-compressed texture the GPU cannot sample (BC1-BC7 on the
    * PowerVR GPU): resource holds the decoded texels, bc the compressed
    * bytes the application writes and maps (Resource.cpp SunxiBc*,
    * sunxi_bc_emul.h). NULL for every other resource. */
   struct sunxi_bc *bc;
};

/* Before a use of a resource: what GDI drew into it since its GetDC (nothing to fetch when the use overwrites it all). */
void SunxiGdiTakeBackLent(struct Device *pDevice, struct Resource *pResource, bool overwritten);
static inline void
SunxiGdiTakeBack(struct Device *pDevice, struct Resource *pResource, bool overwritten = false)
{
   if (pResource && pResource->gdi_lent)
      SunxiGdiTakeBackLent(pDevice, pResource, overwritten);
}



static inline Resource *
CastResource(D3D10DDI_HRESOURCE hResource)
{
   return static_cast<Resource *>(hResource.pDrvPrivate);
}


static inline Resource *
CastResource(DXGI_DDI_HRESOURCE hResource)
{
   return reinterpret_cast<Resource *>(hResource);
}


static inline struct pipe_resource *
CastPipeResource(D3D10DDI_HRESOURCE hResource)
{
   Resource *pResource = CastResource(hResource);
   return pResource ? pResource->resource : NULL;
}


static inline struct pipe_resource *
CastPipeResource(DXGI_DDI_HRESOURCE hResource)
{
   Resource *pResource = CastResource(hResource);
   return pResource ? pResource->resource : NULL;
}


static inline struct pipe_resource *
CastPipeBuffer(D3D10DDI_HRESOURCE hResource)
{
   Resource *pResource = CastResource(hResource);
   if (!pResource) {
      return NULL;
   }
   return static_cast<struct pipe_resource *>(pResource->resource);
}


struct RenderTargetView
{
   struct pipe_surface surface;
   D3D10DDI_HRTRENDERTARGETVIEW hRTRenderTargetView;
   Resource *owner_resource;
   unsigned nv12_first, nv12_last;   /* an NV12 / P010 resource's slices; surface shows a plane of the first */
   bool alpha;   /* an A8_UNORM view of an image stored as R8_UNORM: surface.format is R8_UNORM */
};


static inline RenderTargetView *
CastRenderTargetView(D3D10DDI_HRENDERTARGETVIEW hRenderTargetView)
{
   return static_cast<RenderTargetView *>(hRenderTargetView.pDrvPrivate);
}


static inline struct pipe_surface *
CastPipeRenderTargetView(D3D10DDI_HRENDERTARGETVIEW hRenderTargetView)
{
   RenderTargetView *pRenderTargetView = CastRenderTargetView(hRenderTargetView);
   return pRenderTargetView ? &pRenderTargetView->surface : NULL;
}


struct DepthStencilView
{
   struct pipe_surface surface;
   unsigned read_only;       /* 1: depth, 2: stencil (D3D11_DDI_CREATE_DSV_FLAG) */
   D3D10DDI_HRTDEPTHSTENCILVIEW hRTDepthStencilView;
};


static inline DepthStencilView *
CastDepthStencilView(D3D10DDI_HDEPTHSTENCILVIEW hDepthStencilView)
{
   return static_cast<DepthStencilView *>(hDepthStencilView.pDrvPrivate);
}


static inline struct pipe_surface *
CastPipeDepthStencilView(D3D10DDI_HDEPTHSTENCILVIEW hDepthStencilView)
{
   DepthStencilView *pDepthStencilView = CastDepthStencilView(hDepthStencilView);
   return pDepthStencilView ? &pDepthStencilView->surface : NULL;
}


struct BlendState
{
   void *handle;
   struct pipe_blend_state sunxi_desc;   /* for the draw trace dump */
   void *alpha_handle;                   /* variant for alpha_targets, see Device::alpha_targets */
   unsigned alpha_targets;
};


static inline BlendState *
CastBlendState(D3D10DDI_HBLENDSTATE hBlendState)
{
   return static_cast<BlendState *>(hBlendState.pDrvPrivate);
}


static inline void *
CastPipeBlendState(D3D10DDI_HBLENDSTATE hBlendState)
{
   BlendState *pBlendState = CastBlendState(hBlendState);
   return pBlendState ? pBlendState->handle : NULL;
}


struct DepthStencilState
{
   void *handle;
   void *read_only[4];       /* without the writes of DepthStencilView::read_only, made on first use */
   struct pipe_depth_stencil_alpha_state desc;
};


static inline DepthStencilState *
CastDepthStencilState(D3D10DDI_HDEPTHSTENCILSTATE hDepthStencilState)
{
   return static_cast<DepthStencilState *>(hDepthStencilState.pDrvPrivate);
}


static inline void *
CastPipeDepthStencilState(D3D10DDI_HDEPTHSTENCILSTATE hDepthStencilState)
{
   DepthStencilState *pDepthStencilState = CastDepthStencilState(hDepthStencilState);
   return pDepthStencilState ? pDepthStencilState->handle : NULL;
}


struct RasterizerState
{
   void *handle;
   void *discard;            /* the same without rasterization (stream output only), made on first use */
   struct pipe_rasterizer_state desc;
};


static inline RasterizerState *
CastRasterizerState(D3D10DDI_HRASTERIZERSTATE hRasterizerState)
{
   return static_cast<RasterizerState *>(hRasterizerState.pDrvPrivate);
}


static inline void *
CastPipeRasterizerState(D3D10DDI_HRASTERIZERSTATE hRasterizerState)
{
   RasterizerState *pRasterizerState = CastRasterizerState(hRasterizerState);
   return pRasterizerState ? pRasterizerState->handle : NULL;
}


static inline Shader *
CastShader(D3D10DDI_HSHADER hShader)
{
   return static_cast<Shader *>(hShader.pDrvPrivate);
}


static inline void *
CastPipeShader(D3D10DDI_HSHADER hShader)
{
   Shader *pShader = static_cast<Shader *>(hShader.pDrvPrivate);
   return pShader ? pShader->handle : NULL;
}


struct ElementLayout
{
   struct cso_velems_state state;
};


static inline ElementLayout *
CastElementLayout(D3D10DDI_HELEMENTLAYOUT hElementLayout)
{
   return static_cast<ElementLayout *>(hElementLayout.pDrvPrivate);
}

struct SamplerState
{
   void *handle;
};


static inline SamplerState *
CastSamplerState(D3D10DDI_HSAMPLER hSampler)
{
   return static_cast<SamplerState *>(hSampler.pDrvPrivate);
}


static inline void *
CastPipeSamplerState(D3D10DDI_HSAMPLER hSampler)
{
   SamplerState *pSamplerState = CastSamplerState(hSampler);
   return pSamplerState ? pSamplerState->handle : NULL;
}


struct ShaderResourceView
{
   struct pipe_sampler_view *handle;
   Resource *owner_resource;
   unsigned nv12_slice;              /* the slice of an NV12 / P010 resource */
   /* Feature level 11_0: a raw or structured buffer view (handle NULL),
    * read as a shader buffer: the range of owner_resource it shows. */
   bool shader_buffer;
   unsigned buffer_offset;
   unsigned buffer_size;
};


static inline ShaderResourceView *
CastShaderResourceView(D3D10DDI_HSHADERRESOURCEVIEW hShaderResourceView)
{
   return static_cast<ShaderResourceView *>(hShaderResourceView.pDrvPrivate);
}


/*
 * _RotateResourceIdentities gives a swap chain buffer the image of another
 * one. Its views follow when they are next used (and at once where they are
 * bound): a render target view is only a description of the surface, a
 * shader resource view is recreated (Shader.cpp).
 */
struct pipe_resource *SunxiViewImage(Resource *pResource, enum pipe_format format, unsigned slice);

static inline void
SunxiRtvFollowResource(RenderTargetView *v)
{
   if (!v || !v->owner_resource || !v->owner_resource->resource || !v->surface.texture)
      return;
   struct pipe_resource *image = SunxiViewImage(v->owner_resource, v->surface.format, v->nv12_first);
   if (image && v->surface.texture != image)
      pipe_resource_reference(&v->surface.texture, image);
}

void SunxiSrvFollowResource(Device *pDevice, ShaderResourceView *v);


static inline struct pipe_sampler_view *
CastPipeShaderResourceView(D3D10DDI_HSHADERRESOURCEVIEW hShaderResourceView)
{
   ShaderResourceView *pSRView = CastShaderResourceView(hShaderResourceView);
   return pSRView ? pSRView->handle : NULL;
}


/*
 * A D3D11 unordered access view (feature level 11_0): a typed view is a
 * shader image, a raw or structured buffer view a shader buffer; a typed
 * buffer view can be either, the shader that reads it decides
 * (Shader::bindings). Counters (append / consume) are refused.
 */
struct UnorderedAccessView
{
   Resource *owner_resource;
   struct pipe_image_view image;     /* image.resource NULL: no typed view */
   struct pipe_shader_buffer buffer; /* buffer.buffer NULL: not a buffer view */
   struct pipe_resource *counter;    /* hidden 32-bit atomic counter for APPEND/COUNTER UAVs */
};


static inline UnorderedAccessView *
CastUnorderedAccessView(D3D11DDI_HUNORDEREDACCESSVIEW hUAV)
{
   return static_cast<UnorderedAccessView *>(hUAV.pDrvPrivate);
}


struct Query
{
   D3D10DDI_QUERY Type;
   UINT Flags;

   unsigned pipe_type;
   struct pipe_query *handle;
   /* An EVENT query on a driver without PIPE_QUERY_GPU_FINISHED: the fence
    * of the flush at QueryEnd. */
   struct pipe_fence_handle *fence;
   INT SeqNo;
   UINT GetDataCount;

   D3D10_DDI_QUERY_DATA_PIPELINE_STATISTICS Statistics;
};


static inline Query *
CastQuery(D3D10DDI_HQUERY hQuery)
{
   return static_cast<Query *>(hQuery.pDrvPrivate);
}


static inline struct pipe_query *
CastPipeQuery(D3D10DDI_HQUERY hQuery)
{
   Query *pQuery = CastQuery(hQuery);
   return pQuery ? pQuery->handle : NULL;
}
