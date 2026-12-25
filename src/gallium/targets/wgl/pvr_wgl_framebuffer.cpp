/* SPDX-License-Identifier: MIT */
/*
 * WGL window framebuffers of the PowerVR Gallium driver on sunxi_gpu.
 *
 * GL renders into private textures of its own screen (the driver's fastest
 * layout). A shown frame is copied by the GPU (a draw) into one D3D11
 * texture of the same adapter, shared under a global (KMT) handle that the
 * D3D10/11 UMD offers under a share token and this screen imports; a worker
 * thread copies that texture into the back buffer of a flip-model DXGI swap
 * chain and presents it, DWM composes from the buffer without a copy.
 * Flip-model swap chain buffers cannot be shared (GetSharedHandle:
 * E_INVALIDARG), hence the texture.
 *
 * Mailbox: with swap interval 0 a SwapBuffers copies its frame only when the
 * worker is free; the worker takes a frame per DWM composition (DwmFlush),
 * the others are rendered and dropped, as a Wayland or Vulkan mailbox
 * client's are. With swap interval >= 1 every frame is shown.
 *
 * glmark2 build (800x600): copy + present per frame 410 fps; GL drawing into
 * 3 shared textures with mailbox 689-697 fps (linear render target, 1.07 ms);
 * off screen 1129-1323 fps.
 */
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_3.h>
#include <dwmapi.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/format/u_format.h"
#include "util/os_time.h"
#include "util/box.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/sunxi_plane_hint.h"
#include "util/sunxi_trace.h"
#include "frontend/api.h"

extern "C" {
#include "stw_context.h"
}
#include "stw_pixelformat.h"
#include "stw_winsys.h"

extern "C" {
int pvr_native_os_shared_token(uint32_t global_share, uint64_t *token, uint32_t *pitch);
void st_context_flush(struct st_context *st, unsigned flags, struct pipe_fence_handle **fence,
                      void (*before_flush_cb)(void *), void *args);
struct pipe_resource *pvr_native_share_import(struct pipe_screen *screen, const struct pipe_resource *templ,
                                              uint64_t token, unsigned stride);
struct pipe_context *stw_st_pipe(struct st_context *st);
bool pvr_native_draw_copy_async(struct pipe_context *ctx, struct pipe_resource *dst, struct pipe_resource *src);
}

#include "pvr_wgl_public.h"

namespace {

constexpr unsigned kImages = 4;              /* ring of private render targets */
constexpr UINT kVendorAllwinner = 0x58444152u; /* 'RADX' */

struct Framebuffer {
   struct stw_winsys_framebuffer base;
   struct pipe_screen *screen;
   HWND hwnd;
   enum pipe_format format;
   unsigned width, height;

   struct pipe_resource *img[kImages];  /* GL's private render targets */
   unsigned cur;                        /* the one GL renders into */

   ID3D11Device *dev;
   ID3D11DeviceContext *ctx;
   IDXGISwapChain2 *swap;
   HANDLE waitable;
   ID3D11Texture2D *tex;                /* the shared texture */
   ID3D11Query *copied;
   struct pipe_resource *shared;        /* its import */
   bool lost;

   HANDLE thread;
   CRITICAL_SECTION lock;
   CONDITION_VARIABLE cond;
   bool busy;                           /* the worker owns the shared texture */
   struct pipe_fence_handle *fence;     /* of the copy into it */
   int interval;
   bool stop;
   unsigned shown, dropped;
};

Framebuffer *
fb_cast(struct stw_winsys_framebuffer *fb)
{
   return reinterpret_cast<Framebuffer *>(fb);
}

void
log_line(const char *fmt, ...)
{
   static volatile LONG s_n;
   if (InterlockedIncrement(&s_n) > 48)
      return;
   char buf[256];
   int n = snprintf(buf, sizeof(buf), "SUNXI_WGL[pid=%lu]: ", GetCurrentProcessId());
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(buf + n, sizeof(buf) - n, fmt, ap);
   va_end(ap);
   sunxi_trace_write(buf);
}

/* Wait for the copy into the shared texture, copy that into the back buffer,
 * present; then wait until the swap chain takes another frame. */
DWORD WINAPI
worker(void *param)
{
   Framebuffer *fb = static_cast<Framebuffer *>(param);
   for (;;) {
      EnterCriticalSection(&fb->lock);
      while (!fb->fence && !fb->stop)
         SleepConditionVariableCS(&fb->cond, &fb->lock, INFINITE);
      if (!fb->fence) {
         LeaveCriticalSection(&fb->lock);
         return 0;
      }
      struct pipe_fence_handle *fence = fb->fence;
      fb->fence = NULL;
      const int interval = fb->interval;
      LeaveCriticalSection(&fb->lock);

      fb->screen->fence_finish(fb->screen, NULL, fence, OS_TIMEOUT_INFINITE);
      fb->screen->fence_reference(fb->screen, &fence, NULL);
      ID3D11Texture2D *back = NULL;
      if (!fb->lost && SUCCEEDED(fb->swap->GetBuffer(0, IID_PPV_ARGS(&back)))) {
         fb->ctx->CopyResource(back, fb->tex);
         fb->ctx->End(fb->copied);
         back->Release();
         HRESULT hr = interval < 1 ? fb->swap->Present(0, DXGI_PRESENT_ALLOW_TEARING)
                                   : fb->swap->Present(interval, 0);
         if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET)
            fb->lost = true;
         BOOL done = FALSE;
         unsigned spins = 0;
         while (fb->ctx->GetData(fb->copied, &done, sizeof(done), 0) == S_FALSE) {
            if (++spins <= 8u)
               SwitchToThread();
            else
               Sleep(1);
         }
         /* Mailbox pacing: take the next frame after DWM composed this one (the
          * frame latency waitable does not hold back a windowed swap chain). */
         if (interval < 1)
            DwmFlush();
         else if (fb->waitable)
            WaitForSingleObject(fb->waitable, 100);
      }

      EnterCriticalSection(&fb->lock);
      fb->busy = false;
      WakeAllConditionVariable(&fb->cond);
      LeaveCriticalSection(&fb->lock);
   }
}

void
wait_idle(Framebuffer *fb)
{
   EnterCriticalSection(&fb->lock);
   while (fb->busy)
      SleepConditionVariableCS(&fb->cond, &fb->lock, INFINITE);
   LeaveCriticalSection(&fb->lock);
}

void
release_buffers(Framebuffer *fb)
{
   for (unsigned i = 0; i < kImages; ++i)
      pipe_resource_reference(&fb->img[i], NULL);
   pipe_resource_reference(&fb->shared, NULL);
   if (fb->copied) {
      fb->copied->Release();
      fb->copied = NULL;
   }
   if (fb->tex) {
      fb->tex->Release();
      fb->tex = NULL;
   }
}

bool
create_device(Framebuffer *fb)
{
   IDXGIFactory1 *factory = NULL;
   if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
      return false;
   IDXGIAdapter1 *adapter = NULL, *found = NULL;
   for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; ++i) {
      DXGI_ADAPTER_DESC1 d;
      adapter->GetDesc1(&d);
      if (!found && d.VendorId == kVendorAllwinner)
         found = adapter;
      else
         adapter->Release();
   }
   factory->Release();
   if (!found)
      return false;
   const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0};
   HRESULT hr = D3D11CreateDevice(found, D3D_DRIVER_TYPE_UNKNOWN, NULL, D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels,
                                  ARRAY_SIZE(levels), D3D11_SDK_VERSION, &fb->dev, NULL, &fb->ctx);
   if (FAILED(hr)) {
      found->Release();
      log_line("D3D11CreateDevice 0x%08lx\n", (unsigned long)hr);
      return false;
   }
   IDXGIFactory2 *factory2 = NULL;
   hr = found->GetParent(IID_PPV_ARGS(&factory2));
   found->Release();
   if (FAILED(hr))
      return false;
   DXGI_SWAP_CHAIN_DESC1 desc = {};
   desc.Width = fb->width;
   desc.Height = fb->height;
   desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
   desc.SampleDesc.Count = 1;
   desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
   desc.BufferCount = 2;
   desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
   desc.Scaling = DXGI_SCALING_STRETCH;
   desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
   desc.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING | DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
   IDXGISwapChain1 *swap1 = NULL;
   sunxi_plane_swap_chain(1);
   hr = factory2->CreateSwapChainForHwnd(fb->dev, fb->hwnd, &desc, NULL, NULL, &swap1);
   sunxi_plane_swap_chain(0);
   factory2->Release();
   if (FAILED(hr)) {
      log_line("CreateSwapChainForHwnd 0x%08lx\n", (unsigned long)hr);
      return false;
   }
   hr = swap1->QueryInterface(IID_PPV_ARGS(&fb->swap));
   swap1->Release();
   if (FAILED(hr))
      return false;
   fb->swap->SetMaximumFrameLatency(1);
   fb->waitable = fb->swap->GetFrameLatencyWaitableObject();
   if (fb->waitable)
      WaitForSingleObject(fb->waitable, 100);
   return true;
}

bool
create_buffers(Framebuffer *fb, const struct pipe_resource *templ)
{
   struct pipe_resource t = *templ;
   t.target = PIPE_TEXTURE_2D;
   t.width0 = fb->width;
   t.height0 = fb->height;
   t.depth0 = 1;
   t.array_size = 1;
   t.last_level = 0;
   t.nr_samples = 0;
   t.usage = PIPE_USAGE_DEFAULT;
   /* Private, in the driver's own layout (twiddled; GL draws as fast as off
    * screen). Shown frames go into the linear shared texture with a drawn
    * copy (pvr_native_draw_copy): the transfer job took 7-9 ms for that layout
    * change and the copy into an imported texture fell back to the CPU. */
   t.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   for (unsigned i = 0; i < kImages; ++i) {
      fb->img[i] = fb->screen->resource_create(fb->screen, &t);
      if (!fb->img[i])
         return false;
   }

   D3D11_TEXTURE2D_DESC td = {};
   td.Width = fb->width;
   td.Height = fb->height;
   td.MipLevels = 1;
   td.ArraySize = 1;
   td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
   td.SampleDesc.Count = 1;
   td.Usage = D3D11_USAGE_DEFAULT;
   td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
   td.MiscFlags = D3D11_RESOURCE_MISC_SHARED;
   HRESULT hr = fb->dev->CreateTexture2D(&td, NULL, &fb->tex);
   if (FAILED(hr)) {
      log_line("CreateTexture2D(shared) %ux%u 0x%08lx\n", fb->width, fb->height, (unsigned long)hr);
      return false;
   }
   D3D11_QUERY_DESC qd = {D3D11_QUERY_EVENT, 0};
   fb->dev->CreateQuery(&qd, &fb->copied);
   fb->ctx->Flush();
   IDXGIResource *dres = NULL;
   HANDLE shared = NULL;
   if (SUCCEEDED(fb->tex->QueryInterface(IID_PPV_ARGS(&dres)))) {
      dres->GetSharedHandle(&shared);
      dres->Release();
   }
   uint64_t token = 0;
   uint32_t pitch = 0;
   const int st = shared ? pvr_native_os_shared_token((uint32_t)(uintptr_t)shared, &token, &pitch) : -1;
   struct pipe_resource s = t;
   s.format = PIPE_FORMAT_B8G8R8A8_UNORM;
   fb->shared = st == 0 ? pvr_native_share_import(fb->screen, &s, token, pitch) : NULL;
   log_line("%ux%u: shared texture 0x%x token 0x%llx pitch %u -> %s\n", fb->width, fb->height,
            (unsigned)(uintptr_t)shared, (unsigned long long)token, pitch, fb->shared ? "imported" : "FAILED");
   return fb->shared != NULL;
}

void
finish_context(struct pipe_context *ctx)
{
   if (!ctx)
      return;
   struct pipe_fence_handle *fence = NULL;
   ctx->flush(ctx, &fence, 0);
   if (fence) {
      ctx->screen->fence_finish(ctx->screen, ctx, fence, OS_TIMEOUT_INFINITE);
      ctx->screen->fence_reference(ctx->screen, &fence, NULL);
   }
}

void
fb_destroy(struct stw_winsys_framebuffer *pfb, struct pipe_context *ctx)
{
   Framebuffer *fb = fb_cast(pfb);
   finish_context(ctx);
   if (fb->thread) {
      EnterCriticalSection(&fb->lock);
      fb->stop = true;
      WakeAllConditionVariable(&fb->cond);
      LeaveCriticalSection(&fb->lock);
      WaitForSingleObject(fb->thread, INFINITE);
      CloseHandle(fb->thread);
   }
   if (fb->fence)
      fb->screen->fence_reference(fb->screen, &fb->fence, NULL);
   log_line("framebuffer done: %u frames shown, %u dropped (mailbox)\n", fb->shown, fb->dropped);
   release_buffers(fb);
   if (fb->waitable)
      CloseHandle(fb->waitable);
   if (fb->swap)
      fb->swap->Release();
   if (fb->ctx)
      fb->ctx->Release();
   if (fb->dev)
      fb->dev->Release();
   DeleteCriticalSection(&fb->lock);
   FREE(fb);
}

void
fb_resize(struct stw_winsys_framebuffer *pfb, struct pipe_context *ctx, struct pipe_resource *templ)
{
   Framebuffer *fb = fb_cast(pfb);
   wait_idle(fb);
   finish_context(ctx);
   release_buffers(fb);
   fb->width = MAX2(templ->width0, 1u);
   fb->height = MAX2(templ->height0, 1u);
   fb->format = templ->format;
   if (!fb->dev) {
      if (!create_device(fb)) {
         fb->lost = true;
         return;
      }
   } else if (fb->swap) {
      sunxi_plane_swap_chain(1);
      fb->swap->ResizeBuffers(2, fb->width, fb->height, DXGI_FORMAT_B8G8R8A8_UNORM,
                              DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING | DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT);
      sunxi_plane_swap_chain(0);
   }
   if (!create_buffers(fb, templ)) {
      release_buffers(fb);
      fb->lost = true;
      return;
   }
   fb->cur = 0;
   if (!fb->thread)
      fb->thread = CreateThread(NULL, 0, worker, fb, 0, NULL);
}

bool
fb_present(struct stw_winsys_framebuffer *pfb, int interval)
{
   Framebuffer *fb = fb_cast(pfb);
#if defined(MESA_DEBUG) && MESA_DEBUG
   static int s_stats = -1;
   if (s_stats < 0)
      s_stats = GetFileAttributesA("C:\\ProgramData\\sunxi\\nativestats") != INVALID_FILE_ATTRIBUTES ? 1 : 0;
#else
   const int s_stats = 0;
#endif
   LARGE_INTEGER q0 = {};
   static LONG64 s_last, s_between, s_inside;
   static unsigned s_frames;
   if (s_stats) {
      QueryPerformanceCounter(&q0);
      if (s_last)
         s_between += q0.QuadPart - s_last;
   }
   if (fb->lost || !fb->img[fb->cur] || !fb->shared)
      return false;
   struct stw_context *sctx = stw_current_context();
   struct pipe_context *pipe = sctx && sctx->st ? stw_st_pipe(sctx->st) : NULL;
   if (!pipe)
      return false;

   EnterCriticalSection(&fb->lock);
   if (interval >= 1) {
      while (fb->busy)
         SleepConditionVariableCS(&fb->cond, &fb->lock, INFINITE);
   }
   const bool take = !fb->busy;
   if (take)
      fb->busy = true;
   LeaveCriticalSection(&fb->lock);

   if (take) {
      /* The frame into the shared texture, in GL's own context (ordered
       * after the frame's draws); the worker waits for this fence. */
      struct pipe_box box;
      u_box_2d(0, 0, fb->width, fb->height, &box);
      if (!pvr_native_draw_copy_async(pipe, fb->shared, fb->img[fb->cur]))
         pipe->resource_copy_region(pipe, fb->shared, 0, 0, 0, 0, fb->img[fb->cur], 0, &box);
      struct pipe_fence_handle *fence = NULL;
      pipe->flush(pipe, &fence, 0);
      EnterCriticalSection(&fb->lock);
      fb->fence = fence;
      fb->interval = interval;
      fb->shown++;
      WakeAllConditionVariable(&fb->cond);
      LeaveCriticalSection(&fb->lock);
   } else {
      pipe->flush(pipe, NULL, 0);
      fb->dropped++;
   }
   fb->cur = (fb->cur + 1) % kImages;
   if (s_stats) {
      LARGE_INTEGER q1;
      QueryPerformanceCounter(&q1);
      s_inside += q1.QuadPart - q0.QuadPart;
      s_last = q1.QuadPart;
      if (++s_frames == 512) {
         LARGE_INTEGER f;
         QueryPerformanceFrequency(&f);
         const double us = 1e6 / (double)f.QuadPart / 512.0;
         char buf[160];
         snprintf(buf, sizeof(buf), "SUNXI_WGL[pid=%lu]: us/frame: between presents %.0f, inside present %.0f (shown %u)\n",
                  GetCurrentProcessId(), s_between * us, s_inside * us, fb->shown);
         sunxi_trace_write(buf);
         s_between = s_inside = 0;
         s_frames = 0;
      }
   }
   return true;
}

struct pipe_resource *
fb_get_resource(struct stw_winsys_framebuffer *pfb, enum st_attachment_type statt)
{
   Framebuffer *fb = fb_cast(pfb);
   unsigned index = fb->cur;
   if (statt == ST_ATTACHMENT_FRONT_LEFT)
      index = (fb->cur + kImages - 1) % kImages;
   struct pipe_resource *res = NULL;
   pipe_resource_reference(&res, fb->img[index]);
   return res;
}

void
fb_flush_frontbuffer(struct stw_winsys_framebuffer *pfb, struct pipe_context *pipe)
{
   (void)pfb;
   if (pipe)
      pipe->flush(pipe, NULL, 0);
}

void
fb_set_latency(struct stw_winsys_framebuffer *pfb, int latency)
{
   (void)pfb;
   (void)latency;
}

} /* namespace */

extern "C" struct stw_winsys_framebuffer *
pvr_wgl_create_framebuffer(struct pipe_screen *screen, HWND hWnd, int iPixelFormat)
{
   const struct stw_pixelformat_info *pfi = stw_pixelformat_get_info(iPixelFormat);
   if (!pfi || (pfi->pfd.dwFlags & PFD_SUPPORT_GDI) || !(pfi->pfd.dwFlags & PFD_DOUBLEBUFFER))
      return NULL;
   if (pfi->stvis.color_format != PIPE_FORMAT_B8G8R8A8_UNORM &&
       pfi->stvis.color_format != PIPE_FORMAT_B8G8R8X8_UNORM)
      return NULL;
#if defined(MESA_DEBUG) && MESA_DEBUG
   if (GetFileAttributesA("C:\\ProgramData\\sunxi\\nowglflip") != INVALID_FILE_ATTRIBUTES)
      return NULL;
#endif
   Framebuffer *fb = CALLOC_STRUCT(Framebuffer);
   if (!fb)
      return NULL;
   fb->screen = screen;
   fb->hwnd = hWnd;
   InitializeCriticalSection(&fb->lock);
   InitializeConditionVariable(&fb->cond);
   fb->base.destroy = fb_destroy;
   fb->base.resize = fb_resize;
   fb->base.present = fb_present;
   fb->base.get_resource = fb_get_resource;
   fb->base.flush_frontbuffer = fb_flush_frontbuffer;
   fb->base.set_latency = fb_set_latency;
   return &fb->base;
}
