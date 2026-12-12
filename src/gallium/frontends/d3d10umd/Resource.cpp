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
 * Resource.cpp --
 *    Functions that manipulate GPU resources.
 */


#include "Resource.h"
#include "D3D11Device.h"
#include "Format.h"
#include "State.h"
#include "util/sunxi_trace.h"
#include "Query.h"
#include "sunxi_wddm_alloc_priv.h"

#include "Debug.h"

#include "util/box.h"
#include "util/u_math.h"
#include "util/u_rect.h"
#include "util/u_surface.h"
#include "util/format/u_format.h"

static void SunxiDumpSharePixels(const char *what, uint64_t token, uint32_t gen,
                                 const uint8_t *p, uint32_t stride, unsigned w, unsigned h);

static D3DDDIFORMAT
sunxi_dxgi_to_d3dddi_format(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_B8G8R8A8_UNORM:
   case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
   case DXGI_FORMAT_B8G8R8A8_TYPELESS:
      return D3DDDIFMT_A8R8G8B8;
   case DXGI_FORMAT_B8G8R8X8_UNORM:
   case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
   case DXGI_FORMAT_B8G8R8X8_TYPELESS:
      return D3DDDIFMT_X8R8G8B8;
   case DXGI_FORMAT_R8G8B8A8_UNORM:
   case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
   case DXGI_FORMAT_R8G8B8A8_TYPELESS:
      return D3DDDIFMT_A8B8G8R8;
   case DXGI_FORMAT_R10G10B10A2_UNORM:
   case DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM:
      return D3DDDIFMT_A2B10G10R10;
   default:
      return D3DDDIFMT_A8R8G8B8;
   }
}

/*
 * KMD share store (sunxi_wddm_alloc_priv.h). DWM cannot pfnLockCb the
 * allocations it opened from LogonUI/explorer/app processes (E_INVALIDARG for
 * every flag set, 1.0.0.37), so the writer of a shared surface also hands its
 * rows to the KMD and readers pull them back by share token.
 */
static uint64_t
SunxiNewShareToken(void)
{
   static volatile LONG s_seq;
   static LONG s_base;
   if (!s_base) {
      s_base = (LONG)((GetTickCount() << 8) | 1u);   /* benign race: any nonzero base */
   }
   const uint32_t lo = (uint32_t)(s_base + InterlockedIncrement(&s_seq));
   return ((uint64_t)GetCurrentProcessId() << 32) | (lo ? lo : 1u);
}

/*
 * Same-process opens of shared surfaces. All devices of a process use one
 * pipe_screen (Adapter.cpp AcquireSharedScreen), so a surface opened in the
 * process that created it can use the creator's pipe_resource: one GPU
 * image, written and read by every device in GPU submission order. Through
 * the share store, writes made via an opened object were never published
 * (DWM draws the caption buttons into its own glyph atlas through a second
 * device that opened it) and readers saw a stale copy.
 */
static SRWLOCK g_aliasLock = SRWLOCK_INIT;
static struct {
   uint64_t token;
   struct pipe_resource *res;
} g_alias[128];

static void
SunxiAliasSet(uint64_t token, struct pipe_resource *res)
{
   if (!token)
      return;
   AcquireSRWLockExclusive(&g_aliasLock);
   int free_slot = -1;
   for (unsigned i = 0; i < ARRAY_SIZE(g_alias); ++i) {
      if (g_alias[i].token == token) {
         pipe_resource_reference(&g_alias[i].res, res);
         if (!res)
            g_alias[i].token = 0;
         ReleaseSRWLockExclusive(&g_aliasLock);
         return;
      }
      if (free_slot < 0 && !g_alias[i].token)
         free_slot = (int)i;
   }
   if (res && free_slot >= 0) {
      g_alias[free_slot].token = token;
      g_alias[free_slot].res = NULL;
      pipe_resource_reference(&g_alias[free_slot].res, res);
   }
   ReleaseSRWLockExclusive(&g_aliasLock);
}

/* Remove token's entry if it still maps to res. */
static void
SunxiAliasDrop(uint64_t token, struct pipe_resource *res)
{
   if (!token)
      return;
   AcquireSRWLockExclusive(&g_aliasLock);
   for (unsigned i = 0; i < ARRAY_SIZE(g_alias); ++i) {
      if (g_alias[i].token == token && g_alias[i].res == res) {
         pipe_resource_reference(&g_alias[i].res, NULL);
         g_alias[i].token = 0;
         break;
      }
   }
   ReleaseSRWLockExclusive(&g_aliasLock);
}

/* A new reference to token's pipe_resource on this screen, or NULL. After an
 * adapter loss the process gets a new screen (Adapter.cpp); entries made on
 * the lost one must not be handed to devices of the new one. */
static struct pipe_resource *
SunxiAliasGet(uint64_t token, struct pipe_screen *screen)
{
   struct pipe_resource *res = NULL;
   if (!token)
      return NULL;
   AcquireSRWLockShared(&g_aliasLock);
   for (unsigned i = 0; i < ARRAY_SIZE(g_alias); ++i) {
      if (g_alias[i].token == token && g_alias[i].res && g_alias[i].res->screen == screen) {
         pipe_resource_reference(&res, g_alias[i].res);
         break;
      }
   }
   ReleaseSRWLockShared(&g_aliasLock);
   return res;
}

/* 1: the kernel driver said SUNXI_WDDM_SHARE_REPLY_BLT_FROM_STORE; 0: it did
 * not; -1: no share escape has returned yet. */
static volatile LONG s_shareBltFromStore = -1;

static HRESULT
SunxiShareEscape(struct Device *pDevice, uint32_t op, const struct Resource *pResource,
                 const void *ptr, uint32_t pitch, uint32_t rowBytes, uint32_t height,
                 uint32_t *pGeneration)
{
   if (!pDevice->KTCallbacks.pfnEscapeCb || !pDevice->hRTAdapter || !pResource->share_token) {
      return E_NOTIMPL;
   }
   SUNXI_WDDM_SHARE_ESC esc;
   memset(&esc, 0, sizeof(esc));
   esc.magic = SUNXI_WDDM_SHARE_ESC_MAGIC;
   esc.version = SUNXI_WDDM_SHARE_ESC_VERSION;
   esc.op = op;
   esc.payload_bytes = (uint32_t)(sizeof(esc) - 6u * sizeof(uint32_t));
   esc.share_token = pResource->share_token;
   esc.user_ptr = (uint64_t)(uintptr_t)ptr;
   esc.pitch = pitch;
   esc.height = height;
   esc.row_bytes = rowBytes;

   D3DDDICB_ESCAPE cb;
   memset(&cb, 0, sizeof(cb));
   cb.hDevice = pDevice->hDevice;
   cb.pPrivateDriverData = &esc;
   cb.PrivateDriverDataSize = sizeof(esc);
   HRESULT hr = pDevice->KTCallbacks.pfnEscapeCb(pDevice->hRTAdapter, &cb);
   if (pGeneration) {
      *pGeneration = esc.generation;
   }
   if (SUCCEEDED(hr)) {
      const LONG fromStore = (esc.reserved & SUNXI_WDDM_SHARE_REPLY_BLT_FROM_STORE) ? 1 : 0;
      if (InterlockedExchange(&s_shareBltFromStore, fromStore) != fromStore) {
         DebugPrintf("SUNXI_UMD[pid=%lu]: share store: the kernel driver %s; a published surface is %s\n",
                     GetCurrentProcessId(),
                     fromStore ? "reads it for present blts" : "reads the allocation for present blts",
                     fromStore ? "no longer copied into its allocation" : "copied into its allocation too");
      }
   }
   if (SUCCEEDED(hr) && esc.status != 0u) {
      hr = (HRESULT)(esc.status | 0x10000000u);   /* HRESULT_FROM_NT */
   }
   return hr;
}

/*
 * Where the time of the shared-surface path goes, per process: every surface
 * a process publishes is read back from the GPU, copied into its WDDM
 * allocation and copied into the kernel driver's share store; a consumer
 * copies it out again and uploads it. One trace line for the first few and
 * then every 64th: counts, megabytes, and the mean time of each stage.
 */
struct SunxiShareTimes {
   volatile LONG count;
   volatile LONG64 bytes;
   volatile LONG64 stage[3];   /* QueryPerformanceCounter ticks */
   /* At the previous trace line, for the figures of the interval since. */
   LONG lastCount;
   LONG64 lastStage[3];
   LONG64 lastAt;
};
static struct SunxiShareTimes s_pubTimes, s_readTimes;

static LONG64
SunxiTicks(void)
{
   LARGE_INTEGER t;
   QueryPerformanceCounter(&t);
   return t.QuadPart;
}

static void
SunxiShareTimesAdd(struct SunxiShareTimes *t, const char *what, const char *const names[3],
                   uint64_t bytes, const LONG64 at[4])
{
   for (unsigned i = 0; i < 3; ++i)
      InterlockedAdd64(&t->stage[i], at[i + 1] - at[i]);
   InterlockedAdd64(&t->bytes, (LONG64)bytes);
   const LONG n = InterlockedIncrement(&t->count);
   if (n > 4 && (n & 63))
      return;
   LARGE_INTEGER freq;
   QueryPerformanceFrequency(&freq);
   const double us = 1e6 / (double)freq.QuadPart / n;
   /* Since the previous line: the mean of each stage and how many surfaces
    * per second this was (for dwm.exe: the frames it composed). Two threads
    * that get here together print figures that are a few surfaces off. */
   const LONG64 stage[3] = { t->stage[0], t->stage[1], t->stage[2] };
   const LONG since = n - t->lastCount;
   const double sinceUs = since > 0 ? 1e6 / (double)freq.QuadPart / since : 0.0;
   const double seconds = t->lastAt ? (double)(at[3] - t->lastAt) / (double)freq.QuadPart : 0.0;
   sunxi_trace_printf("SHTIME pid=%lu %s n=%ld t=%.3fs total=%.1fMB last=%.2fMB mean us: %s=%.0f %s=%.0f %s=%.0f; "
                      "last %ld: %s=%.0f %s=%.0f %s=%.0f, %.1f per second\n",
                      GetCurrentProcessId(), what, n, (double)at[3] / (double)freq.QuadPart,
                      (double)t->bytes / 1048576.0, (double)bytes / 1048576.0,
                      names[0], (double)stage[0] * us, names[1], (double)stage[1] * us,
                      names[2], (double)stage[2] * us,
                      since, names[0], (double)(stage[0] - t->lastStage[0]) * sinceUs,
                      names[1], (double)(stage[1] - t->lastStage[1]) * sinceUs,
                      names[2], (double)(stage[2] - t->lastStage[2]) * sinceUs,
                      seconds > 0.0 ? (double)since / seconds : 0.0);
   t->lastCount = n;
   t->lastStage[0] = stage[0];
   t->lastStage[1] = stage[1];
   t->lastStage[2] = stage[2];
   t->lastAt = at[3];
}

/* Sampled 16x16 grid: how many pixels are neither 0 nor opaque black. */
static unsigned
SunxiDiagColored(const void *base, size_t pitch, unsigned w, unsigned h, uint32_t *pCenter)
{
   unsigned colored = 0;
   for (unsigned gy = 0; gy < 16; ++gy) {
      const uint32_t *row = (const uint32_t *)((const uint8_t *)base + (size_t)((h - 1) * gy / 15) * pitch);
      for (unsigned gx = 0; gx < 16; ++gx) {
         const uint32_t px = row[(w - 1) * gx / 15];
         if (px != 0u && px != 0xff000000u) ++colored;
      }
   }
   *pCenter = ((const uint32_t *)((const uint8_t *)base + (size_t)(h / 2) * pitch))[w / 2];
   return colored;
}

/* Consumer side: pull the published rows if the store has a newer generation. */
static void
SunxiShareRefresh(struct Device *pDevice, struct Resource *pResource)
{
   static volatile LONG s_diag;
   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_resource *res = pResource->resource;
   const uint32_t w = res->width0, h = res->height0;
   const uint32_t rowBytes = (uint32_t)util_format_get_stride(res->format, w);

   uint32_t gen = 0;
   HRESULT hr = SunxiShareEscape(pDevice, SUNXI_WDDM_SHARE_ESC_READ, pResource, NULL,
                                 rowBytes, rowBytes, h, &gen);
   if (FAILED(hr) || gen == 0u || gen == pResource->share_generation) {
      if (FAILED(hr) && InterlockedIncrement(&s_diag) <= 32) {
         DebugPrintf("SUNXI_UMD[pid=%lu]: share peek FAILED hr=0x%08lx token=0x%llx %ux%u\n",
                     GetCurrentProcessId(), (unsigned long)hr,
                     (unsigned long long)pResource->share_token, w, h);
      }
      return;
   }

   LONG64 at[4];
   at[0] = SunxiTicks();

   /*
    * A linear texture (OpenResource asks for one) is mapped as it is: let
    * the kernel driver copy the rows straight into it. That saves the
    * buffer, whose pages are new and fault in one by one during the copy
    * (9 ms for 3 MB), and the second copy from the buffer into the texture.
    */
   if (res->bind & PIPE_BIND_LINEAR) {
      struct pipe_box box;
      u_box_2d(0, 0, w, h, &box);
      struct pipe_transfer *transfer = NULL;
      void *map = pipe->texture_map(pipe, res, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE, &box, &transfer);
      if (map && transfer && transfer->stride >= rowBytes) {
         at[1] = SunxiTicks();
         hr = SunxiShareEscape(pDevice, SUNXI_WDDM_SHARE_ESC_READ, pResource, map,
                               (uint32_t)transfer->stride, rowBytes, h, &gen);
         at[2] = SunxiTicks();
         pipe_texture_unmap(pipe, transfer);
         at[3] = SunxiTicks();
         if (SUCCEEDED(hr) && gen != 0u) {
            static const char *const names[3] = { "map", "store-read", "unmap" };
            static struct SunxiShareTimes s_directTimes;
            SunxiShareTimesAdd(&s_directTimes, "consume-direct", names, (uint64_t)rowBytes * h, at);
            sunxi_trace_printf("SHREAD pid=%lu tok=0x%llx gen=%u prev=%u serial=%u\n",
                               GetCurrentProcessId(), (unsigned long long)pResource->share_token, gen,
                               pResource->share_generation, pDevice->present_serial);
            pResource->share_generation = gen;
         } else if (InterlockedIncrement(&s_diag) <= 32) {
            DebugPrintf("SUNXI_UMD[pid=%lu]: share read into the texture FAILED hr=0x%08lx token=0x%llx\n",
                        GetCurrentProcessId(), (unsigned long)hr,
                        (unsigned long long)pResource->share_token);
         }
         return;
      }
      if (transfer)
         pipe_texture_unmap(pipe, transfer);
   }

   uint8_t *buf = (uint8_t *)malloc((size_t)rowBytes * h);
   if (!buf) {
      return;
   }
   at[1] = SunxiTicks();
   hr = SunxiShareEscape(pDevice, SUNXI_WDDM_SHARE_ESC_READ, pResource, buf,
                         rowBytes, rowBytes, h, &gen);
   at[2] = SunxiTicks();
   if (SUCCEEDED(hr) && gen != 0u) {
      if (InterlockedIncrement(&s_diag) <= 32 && util_format_get_blocksize(res->format) == 4) {
         uint32_t center = 0;
         const unsigned colored = SunxiDiagColored(buf, rowBytes, w, h, &center);
         DebugPrintf("SUNXI_UMD[pid=%lu]: share read token=0x%llx %ux%u gen=%u colored=%u/256 center=0x%08x\n",
                     GetCurrentProcessId(), (unsigned long long)pResource->share_token,
                     w, h, gen, colored, center);
      }
      struct pipe_box box;
      u_box_2d(0, 0, w, h, &box);
      pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, buf, rowBytes,
                            (uintptr_t)rowBytes * h);
      at[3] = SunxiTicks();
      static const char *const names[3] = { "alloc", "store-read", "upload" };
      SunxiShareTimesAdd(&s_readTimes, "consume", names, (uint64_t)rowBytes * h, at);
      sunxi_trace_printf("SHREAD pid=%lu tok=0x%llx gen=%u prev=%u serial=%u\n",
                         GetCurrentProcessId(), (unsigned long long)pResource->share_token, gen,
                         pResource->share_generation, pDevice->present_serial);
      pResource->share_generation = gen;
      if (util_format_get_blocksize(res->format) == 4)
         SunxiDumpSharePixels("read", pResource->share_token, gen, buf, rowBytes, w, h);
   } else if (InterlockedIncrement(&s_diag) <= 32) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: share read FAILED hr=0x%08lx token=0x%llx\n",
                  GetCurrentProcessId(), (unsigned long)hr,
                  (unsigned long long)pResource->share_token);
   }
   free(buf);
}

/*
 * Debug dump mode (see Debug.cpp): write 4-byte pixels published to or read
 * from the share store as BMPs, at most 40 per process, to compare what a
 * producer publishes with what a consumer (DWM) receives.
 */
static void
SunxiDumpSharePixels(const char *what, uint64_t token, uint32_t gen,
                     const uint8_t *p, uint32_t stride, unsigned w, unsigned h)
{
   static volatile LONG s_dumps;
   static unsigned s_epoch;
   if (!p || !w || !h || w > 4096 || h > 4096 || !SunxiShareDumpEnabled())
      return;
   if (s_epoch != SunxiTraceEpoch()) {   /* limits start over per trigger activation */
      s_epoch = SunxiTraceEpoch();
      s_dumps = 0;
   }
   if (InterlockedIncrement(&s_dumps) > 40)
      return;
   CreateDirectoryA("C:\\ProgramData\\sunxi\\dwmdump", NULL);
   char path[MAX_PATH];
   snprintf(path, sizeof(path), "C:\\ProgramData\\sunxi\\dwmdump\\p%lu_%s_%llx_g%u_%ux%u.bmp",
            GetCurrentProcessId(), what, (unsigned long long)token, gen, w, h);
   FILE *f = fopen(path, "wb");
   if (!f)
      return;
   const uint32_t size = w * h * 4u;
   uint8_t hdr[54] = {'B', 'M'};
   *(uint32_t *)(hdr + 2) = 54 + size;
   *(uint32_t *)(hdr + 10) = 54;
   *(uint32_t *)(hdr + 14) = 40;
   *(int32_t *)(hdr + 18) = (int32_t)w;
   *(int32_t *)(hdr + 22) = -(int32_t)h;
   *(uint16_t *)(hdr + 26) = 1;
   *(uint16_t *)(hdr + 28) = 32;
   *(uint32_t *)(hdr + 34) = size;
   fwrite(hdr, 1, sizeof(hdr), f);
   for (unsigned y = 0; y < h; ++y)
      fwrite(p + (size_t)y * stride, 1, w * 4u, f);
   fclose(f);
   DebugPrintf("SUNXI_UMD[pid=%lu]: share-dump %s token=%llx gen=%u -> %s\n", GetCurrentProcessId(), what,
               (unsigned long long)token, gen, path);
}

/*
 * Direct scan-out. On the WDDM 2.x adapter a primary is an allocation in
 * scattered pages that the display engine cannot show, so every flip cost
 * a read-back of the frame, a CPU copy into the allocation and a second CPU
 * copy in the kernel driver into the firmware's frame buffer (1080p: 8 MiB
 * each; the last one alone took 18-21 ms). The PowerVR driver can put the
 * primary's image into one run of pages instead, which the display engine
 * scans out as it is: the kernel driver is told before each present which
 * buffer holds the primary (sunxi_gpu_uapi.h, "Direct scan-out"), and
 * nothing is copied.
 *
 * The three functions are the PowerVR Gallium driver's (declared again in
 * its win32/pvr_native_win32.h; that header is not visible here).
 * C:\ProgramData\sunxi\noscanout turns this off, to compare the two paths.
 */
#define SUNXI_RESOURCE_FLAG_SCANOUT PIPE_RESOURCE_FLAG_DRV_PRIV   /* PVR_NATIVE_RESOURCE_FLAG_SCANOUT */
#define SUNXI_RESOURCE_FLAG_SCANOUT_ONLY (PIPE_RESOURCE_FLAG_DRV_PRIV << 1)   /* ..._SCANOUT_ONLY */
extern "C" bool pvr_native_owns_screen(const struct pipe_screen *screen);
extern "C" bool pvr_native_scanout_capable(const struct pipe_resource *resource);
extern "C" bool pvr_native_scanout_present(struct pipe_context *ctx, struct pipe_resource *resource, uint64_t key);
extern "C" int pvr_native_scanout_release(uint64_t key);

static bool
SunxiScanoutWanted(struct pipe_screen *screen)
{
   static volatile LONG s_off = -1;
   if (s_off < 0) {
      InterlockedExchange(&s_off,
         GetFileAttributesA("C:\\ProgramData\\sunxi\\noscanout") != INVALID_FILE_ATTRIBUTES ? 1 : 0);
   }
   return s_off == 0 && pvr_native_owns_screen(screen);
}

/* Give back the images of destroyed primaries that have left the screen. */
void
SunxiScanoutReap(struct Device *pDevice, bool all)
{
   if (!pDevice)
      return;
   for (unsigned i = 0; i < ARRAY_SIZE(pDevice->scanout_zombies); ++i) {
      if (!pDevice->scanout_zombies[i].resource)
         continue;
      /* `all`: the device goes away. An image still on screen then stays
       * with the kernel driver, which frees it once the screen moved on. */
      if (pvr_native_scanout_release(pDevice->scanout_zombies[i].key) == 1 && !all)
         continue;
      pipe_resource_reference(&pDevice->scanout_zombies[i].resource, NULL);
      pDevice->scanout_zombies[i].key = 0;
   }
}

/*
 * The primary is destroyed: take its binding away before its image is
 * freed. If the display engine still shows the image (the usual case for
 * the front buffer of a swap chain that is being replaced), keep the image
 * until it does not.
 */
static void
SunxiScanoutRelease(struct Device *pDevice, struct Resource *pResource)
{
   const uint64_t key = pResource->scanout_key;
   pResource->scanout_key = 0;
   pResource->scanout_direct = false;
   if (!key || !pDevice)
      return;
   if (pvr_native_scanout_release(key) != 1 || !pResource->resource)
      return;
   for (unsigned i = 0; i < ARRAY_SIZE(pDevice->scanout_zombies); ++i) {
      if (!pDevice->scanout_zombies[i].resource) {
         pipe_resource_reference(&pDevice->scanout_zombies[i].resource, pResource->resource);
         pDevice->scanout_zombies[i].key = key;
         return;
      }
   }
   /* No room: freeing it fails in the kernel driver while it is on screen,
    * and the buffer then lives until this process exits. */
   DebugPrintf("SUNXI_UMD[pid=%lu]: scan-out: no slot to keep the image of key 0x%llx\n",
               GetCurrentProcessId(), (unsigned long long)key);
}

/*
 * A primary whose image is not in storage the display engine can show: one
 * run of megabytes was not to be had when it was made (1.0.0.162: the third
 * primary of a second DWM, which then copied every third frame). Ask again
 * now and then, and move the buffer into the new image when there is one.
 * A refusal costs one failed allocation in the kernel driver, so the wait
 * doubles from 2 s to 32 s; C:\ProgramData\sunxi\noscanoutretry turns this
 * off.
 */
static void
SunxiScanoutRetry(struct Device *pDevice, struct Resource *pResource)
{
   static volatile LONG s_off = -1;
   if (s_off < 0) {
      InterlockedExchange(&s_off,
         GetFileAttributesA("C:\\ProgramData\\sunxi\\noscanoutretry") != INVALID_FILE_ATTRIBUTES ? 1 : 0);
   }
   const uint64_t now = GetTickCount64();
   if (s_off == 1 || now < pDevice->scanout_retry_at)
      return;
   if (!pDevice->scanout_retry_at) {
      /* The first present of such a primary only starts the clock. */
      pDevice->scanout_retry_wait = 2000;
      pDevice->scanout_retry_at = now + pDevice->scanout_retry_wait;
      return;
   }

   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_resource *old = pResource->resource;
   struct pipe_resource templat = *old;
   templat.next = NULL;
   templat.flags |= SUNXI_RESOURCE_FLAG_SCANOUT | SUNXI_RESOURCE_FLAG_SCANOUT_ONLY;
   struct pipe_resource *image = pipe->screen->resource_create(pipe->screen, &templat);
   bool moved = false;
   if (image && pvr_native_scanout_capable(image)) {
      struct pipe_box box;
      u_box_2d(0, 0, old->width0, old->height0, &box);
      pipe->resource_copy_region(pipe, image, 0, 0, 0, 0, old, 0, &box);
      moved = SunxiResourceReplaceImage(pDevice, pResource, image);
   }
   if (!moved)
      pipe_resource_reference(&image, NULL);

   static volatile LONG s_log;
   if (moved) {
      pDevice->scanout_retry_wait = 2000;    /* its neighbours may be waiting too */
   } else if (pDevice->scanout_retry_wait < 32000) {
      pDevice->scanout_retry_wait *= 2;
   }
   pDevice->scanout_retry_at = now + pDevice->scanout_retry_wait;
   if (moved || InterlockedIncrement(&s_log) <= 8) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: scan-out: primary %ux%u key 0x%llx %s\n",
                  GetCurrentProcessId(), old->width0, old->height0,
                  (unsigned long long)pResource->scanout_key,
                  moved ? "moved into storage the display engine can show" :
                          "still has no such storage; asking again later");
   }
}

/* Before the present callback of a primary. */
void
SunxiScanoutPresent(struct Device *pDevice, struct Resource *pResource)
{
   if (!pDevice || !pResource || !pResource->scanout_key || !pResource->resource)
      return;
   SunxiScanoutReap(pDevice, false);
   if (pResource->scanout_swap && !pvr_native_scanout_capable(pResource->resource))
      SunxiScanoutRetry(pDevice, pResource);
   /* Not before the chain has rotated once by exchanging images (the first
    * frame, and a chain that rotates by copy, go through the allocation). */
   const bool direct = pResource->scanout_swap &&
      pvr_native_scanout_present(pDevice->pipe, pResource->resource, pResource->scanout_key);
   /* The kernel driver must not go on showing an image this frame is not in. */
   if (!direct && pResource->scanout_direct)
      pvr_native_scanout_release(pResource->scanout_key);
   static volatile LONG s_log;
   if (direct != pResource->scanout_direct && InterlockedIncrement(&s_log) <= 16) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: scan-out: primary %ux%u key 0x%llx alloc=0x%x is %s\n",
                  GetCurrentProcessId(), pResource->resource->width0, pResource->resource->height0,
                  (unsigned long long)pResource->scanout_key, (unsigned)pResource->hAllocation,
                  direct ? "shown from its own image" : "copied (no contiguous image, or refused)");
   }
   pResource->scanout_direct = direct;
}

void
SunxiWddmSyncResourceToAlloc(struct Device *pDevice, struct Resource *pResource)
{
   SunxiFrameTimer frameTimer(SUNXI_FT_PUBLISH);
   if (!pDevice || !pResource || !pDevice->has_wddm_context ||
       !pResource->hAllocation || !pResource->resource || pResource->buffer ||
       !pDevice->KTCallbacks.pfnLockCb || !pDevice->KTCallbacks.pfnUnlockCb) {
      return;
   }
   /* The display engine shows this image itself: the allocation is not read. */
   if (pResource->scanout_direct) {
      pResource->wddm_dirty = false;
      return;
   }

   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_resource *res = pResource->resource;

   struct pipe_box box;
   u_box_2d(0, 0, res->width0, res->height0, &box);

   LONG64 at[4];
   at[0] = SunxiTicks();
   struct pipe_transfer *transfer = NULL;
   void *srcMap = pipe->texture_map(pipe, res, 0, PIPE_MAP_READ, &box, &transfer);
   if (!srcMap || !transfer) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: SyncToAlloc texture_map READ failed %ux%u fmt=%u\n",
                  GetCurrentProcessId(), box.width, box.height, (unsigned)res->format);
      return;
   }
   at[1] = SunxiTicks();

   /*
    * The allocation itself: what the kernel driver reads for a primary it
    * copies to the screen and for a present blt. A process that opened the
    * surface from elsewhere may not be able to lock it; the share store
    * below still carries the pixels then.
    *
    * A surface that goes to the share store is not copied here as well when
    * the kernel driver reads the store for a blt of it
    * (SUNXI_WDDM_SHARE_REPLY_BLT_FROM_STORE): nobody else reads the
    * allocation of such a surface, and the copy was a quarter of a publish.
    * Only if the store then refuses it. C:\ProgramData\sunxi\alloccopy
    * brings the copy back.
    */
   HRESULT lockHr = S_FALSE;   /* S_FALSE: not copied */
   auto copyToAlloc = [&]() {
      D3DDDICB_LOCK lockCb;
      memset(&lockCb, 0, sizeof(lockCb));
      lockCb.hAllocation = pResource->hAllocation;
      lockCb.Flags.WriteOnly = 1;
      lockHr = pDevice->KTCallbacks.pfnLockCb(pDevice->hDevice, &lockCb);
      if (SUCCEEDED(lockHr) && lockCb.pData) {
         util_copy_rect((uint8_t *)lockCb.pData,
                        res->format,
                        pResource->wddm_pitch,
                        0, 0, box.width, box.height,
                        (const uint8_t *)srcMap,
                        transfer->stride,
                        0, 0);
         D3DDDICB_UNLOCK unlockCb;
         memset(&unlockCb, 0, sizeof(unlockCb));
         unlockCb.NumAllocations = 1;
         unlockCb.phAllocations = &pResource->hAllocation;
         pDevice->KTCallbacks.pfnUnlockCb(pDevice->hDevice, &unlockCb);
      }
   };
   static volatile LONG s_allocCopy = -1;
   if (s_allocCopy < 0) {
      InterlockedExchange(&s_allocCopy,
         GetFileAttributesA("C:\\ProgramData\\sunxi\\alloccopy") != INVALID_FILE_ATTRIBUTES ? 1 : 0);
   }
   const bool storeOnly = pResource->share_token && !pResource->wddm_primary &&
                          s_shareBltFromStore == 1 && s_allocCopy == 0;
   if (!storeOnly)
      copyToAlloc();
   at[2] = SunxiTicks();

   uint32_t gen = 0;
   HRESULT shareHr = S_FALSE;
   if (pResource->share_token) {
      const uint32_t rowBytes = (uint32_t)util_format_get_stride(res->format, box.width);
      /*
       * A process that opened the surface writes back only if it holds the
       * newest published pixels. Otherwise a reader's Unmap/Copy pushed its
       * stale (often still black) copy over the producer's frame (RDP
       * IddCx host, 1.0.0.39).
       */
      uint32_t cur = 0;
      if (pResource->wddm_opened &&
          SUCCEEDED(SunxiShareEscape(pDevice, SUNXI_WDDM_SHARE_ESC_READ, pResource, NULL,
                                     rowBytes, rowBytes, box.height, &cur)) &&
          cur != 0u && cur != pResource->share_generation) {
         shareHr = (HRESULT)0x00000002L;   /* skipped: stale */
         gen = cur;
      } else {
         shareHr = SunxiShareEscape(pDevice, SUNXI_WDDM_SHARE_ESC_WRITE, pResource, srcMap,
                                    transfer->stride, rowBytes, box.height, &gen);
         if (SUCCEEDED(shareHr)) {
            pResource->share_generation = gen;
            /* Timeline of shared surface generations (ETW): who published
             * which generation, from which call site (UMD RVA). */
            {
               HMODULE mod = NULL;
               void *ret = __builtin_return_address(0);
               GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                  GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)ret, &mod);
               sunxi_trace_printf("SHPUB pid=%lu tok=0x%llx gen=%u %ux%u from=0x%llx\n",
                                  GetCurrentProcessId(), (unsigned long long)pResource->share_token,
                                  gen, box.width, box.height,
                                  (unsigned long long)((uintptr_t)ret - (uintptr_t)mod));
            }
            if (util_format_get_blocksize(res->format) == 4)
               SunxiDumpSharePixels("pub", pResource->share_token, gen, (const uint8_t *)srcMap,
                                    transfer->stride, box.width, box.height);
         }
      }
   }
   /* The store did not take it (full): the allocation has to carry it. */
   if (storeOnly && FAILED(shareHr))
      copyToAlloc();
   at[3] = SunxiTicks();
   {
      static const char *const names[3] = { "readback", "lock-copy", "store-write" };
      SunxiShareTimesAdd(&s_pubTimes, "publish", names,
                         (uint64_t)util_format_get_stride(res->format, box.width) * box.height, at);
   }

   /*
    * First syncs of each process: what the readback actually contained.
    * Tells "Zink drew nothing" (all 0 / opaque black) apart from "pixels
    * drawn but never reached the shared surface or primary".
    */
   static volatile LONG s_diag;
   if (util_format_get_blocksize(res->format) == 4 &&
       (InterlockedIncrement(&s_diag) <= 24 || FAILED(shareHr))) {
      uint32_t center = 0;
      const unsigned colored = SunxiDiagColored(srcMap, transfer->stride, box.width, box.height, &center);
      DebugPrintf("SUNXI_UMD[pid=%lu]: SyncToAlloc %ux%u fmt=%u alloc=0x%llx lock=0x%08lx token=0x%llx share=0x%08lx gen=%u colored=%u/256 center=0x%08x\n",
                  GetCurrentProcessId(), box.width, box.height, (unsigned)res->format,
                  (unsigned long long)pResource->hAllocation, (unsigned long)lockHr,
                  (unsigned long long)pResource->share_token, (unsigned long)shareHr, gen,
                  colored, center);
   }
   pipe_texture_unmap(pipe, transfer);
   pResource->wddm_dirty = false;
}

void
SunxiWddmSyncResourceFromAlloc(struct Device *pDevice, struct Resource *pResource)
{
   SunxiFrameTimer frameTimer(SUNXI_FT_CONSUME);
   static volatile LONG s_diagSkip;
   if (!pDevice || !pResource || !pDevice->has_wddm_context ||
       !pResource->hAllocation || !pResource->resource || pResource->buffer ||
       !pDevice->KTCallbacks.pfnLockCb || !pDevice->KTCallbacks.pfnUnlockCb) {
      if (pDevice && pResource && InterlockedIncrement(&s_diagSkip) <= 16) {
         DebugPrintf("SUNXI_UMD[pid=%lu]: SyncFromAlloc SKIPPED wddm=%u alloc=0x%llx res=%p buffer=%u lock=%p unlock=%p\n",
                     GetCurrentProcessId(), pDevice->has_wddm_context ? 1u : 0u,
                     (unsigned long long)pResource->hAllocation, (void *)pResource->resource,
                     pResource->buffer ? 1u : 0u, (void *)pDevice->KTCallbacks.pfnLockCb,
                     (void *)pDevice->KTCallbacks.pfnUnlockCb);
      }
      return;
   }

   /* Opened from another process: its lock always fails, use the share store. */
   if (pResource->wddm_opened && pResource->share_token) {
      SunxiShareRefresh(pDevice, pResource);
      return;
   }

   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_resource *res = pResource->resource;

   /*
    * A read-only lock of an allocation opened from another process failed
    * with E_INVALIDARG on every call (1.0.0.36, DWM refreshing LogonUI and
    * explorer surfaces). Try a few flag sets, log each result, and keep the
    * first one that works for the rest of this process.
    */
   enum { kLockVariants = 4 };
   static volatile LONG s_lockVariant = -1;   /* -1 = not found yet */
   static const char *const kLockNames[kLockVariants] = {
      "ReadOnly", "none", "ReadOnly|IgnoreSync", "LockEntire" };
   D3DDDICB_LOCK lockCb;
   HRESULT lockHr = E_FAIL;
   const LONG known = s_lockVariant;
   for (int v = (known >= 0 ? known : 0); v < kLockVariants; ++v) {
      memset(&lockCb, 0, sizeof(lockCb));
      lockCb.hAllocation = pResource->hAllocation;
      switch (v) {
      case 0: lockCb.Flags.ReadOnly = 1; break;
      case 1: break;
      case 2: lockCb.Flags.ReadOnly = 1; lockCb.Flags.IgnoreSync = 1; break;
      case 3: lockCb.Flags.LockEntire = 1; break;
      }
      lockHr = pDevice->KTCallbacks.pfnLockCb(pDevice->hDevice, &lockCb);
      if (SUCCEEDED(lockHr) && lockCb.pData) {
         if (known < 0) {
            s_lockVariant = v;
            DebugPrintf("SUNXI_UMD[pid=%lu]: SyncFromAlloc lock with %s works (alloc=0x%llx opened=%u)\n",
                        GetCurrentProcessId(), kLockNames[v],
                        (unsigned long long)pResource->hAllocation, pResource->wddm_opened ? 1u : 0u);
         }
         break;
      }
      if (InterlockedIncrement(&s_diagSkip) <= 24) {
         DebugPrintf("SUNXI_UMD[pid=%lu]: SyncFromAlloc lock %s FAILED hr=0x%08lx pData=%p alloc=0x%llx %ux%u opened=%u\n",
                     GetCurrentProcessId(), kLockNames[v], (unsigned long)lockHr, lockCb.pData,
                     (unsigned long long)pResource->hAllocation, res->width0, res->height0,
                     pResource->wddm_opened ? 1u : 0u);
      }
      if (known >= 0) {
         break;   /* the known-good variant failed this time: do not retry others */
      }
   }
   if (FAILED(lockHr) || !lockCb.pData) {
      return;
   }

   struct pipe_box box;
   box.x = 0;
   box.y = 0;
   box.z = 0;
   box.width = res->width0;
   box.height = res->height0;
   box.depth = 1;

   /*
    * First refreshes of each process: what the shared allocation held when
    * this (consumer) process pulled it in. Pairs with the producer's
    * "SyncToAlloc" lines (same alloc handle space differs per process, so
    * match by size and time).
    */
   static volatile LONG s_diagFrom;
   if (util_format_get_blocksize(res->format) == 4 && InterlockedIncrement(&s_diagFrom) <= 32) {
      unsigned colored = 0, samples = 0;
      for (unsigned gy = 0; gy < 16; ++gy) {
         const unsigned y = (box.height - 1) * gy / 15;
         const uint32_t *row = (const uint32_t *)((const uint8_t *)lockCb.pData + (size_t)y * pResource->wddm_pitch);
         for (unsigned gx = 0; gx < 16; ++gx) {
            const uint32_t px = row[(box.width - 1) * gx / 15];
            ++samples;
            if (px != 0u && px != 0xff000000u) ++colored;
         }
      }
      const uint32_t center = ((const uint32_t *)((const uint8_t *)lockCb.pData +
                               (size_t)(box.height / 2) * pResource->wddm_pitch))[box.width / 2];
      DebugPrintf("SUNXI_UMD[pid=%lu]: SyncFromAlloc %ux%u fmt=%u alloc=0x%llx opened=%u serial=%u colored=%u/%u center=0x%08x\n",
                  GetCurrentProcessId(), box.width, box.height, (unsigned)res->format,
                  (unsigned long long)pResource->hAllocation, pResource->wddm_opened ? 1u : 0u,
                  pDevice->present_serial, colored, samples, center);
   }

   pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box,
                         lockCb.pData, pResource->wddm_pitch,
                         pResource->wddm_pitch * box.height);

   D3DDDICB_UNLOCK unlockCb;
   memset(&unlockCb, 0, sizeof(unlockCb));
   unlockCb.NumAllocations = 1;
   unlockCb.phAllocations = &pResource->hAllocation;
   pDevice->KTCallbacks.pfnUnlockCb(pDevice->hDevice, &unlockCb);
}

/*
 * WDDM 2.x: VidMm refuses a DMA buffer whose allocation list names an
 * allocation that was never requested to be resident (the blt-model
 * present's back buffer: DXGI_ERROR_DEVICE_REMOVED with sunxi_gpu 1.0.0.65
 * in WDDM 2.0 mode). Make every allocation this device creates or opens
 * resident, through one paging queue per device, and wait for the paging
 * fence on the CPU. On a WDDM 1.x adapter the paging queue cannot be
 * created and this turns itself off.
 */
void
SunxiWddmMakeResident(struct Device *pDevice, D3DKMT_HANDLE hAllocation)
{
   if (!pDevice || !pDevice->has_wddm_context || !hAllocation ||
       pDevice->residency_state == 2) {
      return;
   }
   const D3DDDI_DEVICECALLBACKS &cb = pDevice->KTCallbacks;
   if (!cb.pfnMakeResidentCb || !cb.pfnCreatePagingQueueCb) {
      pDevice->residency_state = 2;
      return;
   }
   if (pDevice->residency_state == 0) {
      D3DDDICB_CREATEPAGINGQUEUE q;
      memset(&q, 0, sizeof(q));
      q.Priority = D3DDDI_PAGINGQUEUE_PRIORITY_NORMAL;
      HRESULT hr = cb.pfnCreatePagingQueueCb(pDevice->hDevice, &q);
      DebugPrintf("SUNXI_UMD[pid=%lu]: residency paging queue hr=0x%08lx queue=0x%x sync=0x%x\n",
                  GetCurrentProcessId(), (unsigned long)hr, (unsigned)q.hPagingQueue,
                  (unsigned)q.hSyncObject);
      if (FAILED(hr) || !q.hPagingQueue) {
         pDevice->residency_state = 2;
         return;
      }
      pDevice->hPagingQueue = q.hPagingQueue;
      pDevice->hPagingSync = q.hSyncObject;
      pDevice->residency_state = 1;
   }

   D3DDDI_MAKERESIDENT mr;
   memset(&mr, 0, sizeof(mr));
   mr.hPagingQueue = pDevice->hPagingQueue;
   mr.NumAllocations = 1;
   mr.AllocationList = &hAllocation;
   HRESULT hr = cb.pfnMakeResidentCb(pDevice->hDevice, &mr);
   if (hr == E_PENDING && cb.pfnWaitForSynchronizationObjectFromCpuCb && pDevice->hPagingSync) {
      D3DDDICB_WAITFORSYNCHRONIZATIONOBJECTFROMCPU w;
      memset(&w, 0, sizeof(w));
      const UINT64 value = mr.PagingFenceValue;
      w.ObjectCount = 1;
      w.ObjectHandleArray = &pDevice->hPagingSync;
      w.FenceValueArray = &value;
      hr = cb.pfnWaitForSynchronizationObjectFromCpuCb(pDevice->hDevice, &w);
   }
   static volatile LONG s_log;
   if (FAILED(hr) || InterlockedIncrement(&s_log) <= 8) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: MakeResident alloc=0x%x hr=0x%08lx fence=%llu\n",
                  GetCurrentProcessId(), (unsigned)hAllocation, (unsigned long)hr,
                  (unsigned long long)mr.PagingFenceValue);
   }
}

/*
 * Before a draw: refresh every bound shader resource that was opened from
 * another process (DWM composing LogonUI/explorer/app surfaces) from its
 * WDDM allocation, once per presented frame. Binding alone is not enough:
 * the runtime drops redundant SetShaderResources calls, so a surface bound
 * once kept the (empty) content it had then and DWM composed black.
 */
void
SunxiWddmRefreshBoundShared(struct Device *pDevice)
{
   if (!pDevice || !pDevice->has_wddm_context) {
      return;
   }
   const unsigned want = pDevice->present_serial + 1;
   for (unsigned s = 0; s < MESA_SHADER_STAGES; ++s) {
      for (unsigned i = 0; i < PIPE_MAX_SHADER_SAMPLER_VIEWS; ++i) {
         struct Resource *r = pDevice->srv_owner[s][i];
         if (r && r->wddm_opened && r->hAllocation && r->wddm_refresh_serial != want) {
            SunxiWddmSyncResourceFromAlloc(pDevice, r);
            r->wddm_refresh_serial = want;
         }
      }
   }
}

/* A draw or clear of this device wrote a shared surface (see State.h). */
void
SunxiWddmNoteDirtyShared(struct Device *pDevice, struct Resource *pResource)
{
   if (!pDevice || !pResource || !pResource->hAllocation || !pResource->wddm_shared ||
       pResource->wddm_opened || !pResource->share_token)
      return;
   for (unsigned i = 0; i < pDevice->sunxi_num_dirty_shared; ++i)
      if (pDevice->sunxi_dirty_shared[i] == pResource)
         return;
   if (pDevice->sunxi_num_dirty_shared < ARRAY_SIZE(pDevice->sunxi_dirty_shared))
      pDevice->sunxi_dirty_shared[pDevice->sunxi_num_dirty_shared++] = pResource;
}

/* At a present: publish every other shared surface written since the last
 * one (pExcept, the presented surface, is published by the caller). */
void
SunxiWddmPublishDirtyShared(struct Device *pDevice, struct Resource *pExcept)
{
   if (!pDevice)
      return;
   for (unsigned i = 0; i < pDevice->sunxi_num_dirty_shared; ++i) {
      struct Resource *r = pDevice->sunxi_dirty_shared[i];
      if (r != pExcept && r->wddm_dirty) {
         sunxi_trace_printf("SHDIRTYPUB pid=%lu tok=0x%llx\n", GetCurrentProcessId(),
                            (unsigned long long)r->share_token);
         SunxiWddmSyncResourceToAlloc(pDevice, r);
      }
   }
   pDevice->sunxi_num_dirty_shared = 0;
}

void
SunxiWddmForgetDirtyShared(struct Device *pDevice, struct Resource *pResource)
{
   if (!pDevice)
      return;
   for (unsigned i = 0; i < pDevice->sunxi_num_dirty_shared; ++i) {
      if (pDevice->sunxi_dirty_shared[i] == pResource) {
         pDevice->sunxi_dirty_shared[i] =
            pDevice->sunxi_dirty_shared[--pDevice->sunxi_num_dirty_shared];
         return;
      }
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateResourceSize --
 *
 *    The CalcPrivateResourceSize function determines the size of
 *    the user-mode display driver's private region of memory
 *    (that is, the size of internal driver structures, not the
 *    size of the resource video memory).
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateResourceSize(D3D10DDI_HDEVICE hDevice,                                // IN
                        __in const D3D10DDIARG_CREATERESOURCE *pCreateResource)  // IN
{
   LOG_ENTRYPOINT();
   return sizeof(Resource);
}


static pipe_resource_usage
translate_resource_usage(UINT usage)
{
   pipe_resource_usage resource_usage = PIPE_USAGE_DEFAULT;

   switch (usage) {
   case D3D10_DDI_USAGE_DEFAULT:
      resource_usage = PIPE_USAGE_DEFAULT;
      break;
   case D3D10_DDI_USAGE_IMMUTABLE:
      resource_usage = PIPE_USAGE_IMMUTABLE;
      break;
   case D3D10_DDI_USAGE_DYNAMIC:
      resource_usage = PIPE_USAGE_DYNAMIC;
      break;
   case D3D10_DDI_USAGE_STAGING:
      resource_usage = PIPE_USAGE_STAGING;
      break;
   default:
      assert(0);
      break;
   }

   return resource_usage;
}


static unsigned
translate_resource_flags(UINT flags)
{
   unsigned bind = 0;

   if (flags & D3D10_DDI_BIND_VERTEX_BUFFER)
      bind |= PIPE_BIND_VERTEX_BUFFER;

   if (flags & D3D10_DDI_BIND_INDEX_BUFFER)
      bind |= PIPE_BIND_INDEX_BUFFER;

   if (flags & D3D10_DDI_BIND_CONSTANT_BUFFER)
      bind |= PIPE_BIND_CONSTANT_BUFFER;

   if (flags & D3D10_DDI_BIND_SHADER_RESOURCE)
      bind |= PIPE_BIND_SAMPLER_VIEW;

   if (flags & D3D10_DDI_BIND_RENDER_TARGET)
      bind |= PIPE_BIND_RENDER_TARGET;

   if (flags & D3D10_DDI_BIND_DEPTH_STENCIL)
      bind |= PIPE_BIND_DEPTH_STENCIL;

   if (flags & D3D10_DDI_BIND_STREAM_OUTPUT)
      bind |= PIPE_BIND_STREAM_OUTPUT;

   if (flags & D3D10_DDI_BIND_PRESENT)
      bind |= PIPE_BIND_DISPLAY_TARGET;

   return bind;
}


static enum pipe_texture_target
translate_texture_target( D3D10DDIRESOURCE_TYPE ResourceDimension,
                             UINT ArraySize)
{
   assert(ArraySize >= 1);
   switch(ResourceDimension) {
   case D3D10DDIRESOURCE_BUFFER:
      assert(ArraySize == 1);
      return PIPE_BUFFER;
   case D3D10DDIRESOURCE_TEXTURE1D:
      return ArraySize > 1 ? PIPE_TEXTURE_1D_ARRAY : PIPE_TEXTURE_1D;
   case D3D10DDIRESOURCE_TEXTURE2D:
      return ArraySize > 1 ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D;
   case D3D10DDIRESOURCE_TEXTURE3D:
      assert(ArraySize == 1);
      return PIPE_TEXTURE_3D;
   case D3D10DDIRESOURCE_TEXTURECUBE:
      assert(ArraySize % 6 == 0);
      return ArraySize > 6 ? PIPE_TEXTURE_CUBE_ARRAY : PIPE_TEXTURE_CUBE;
   default:
      assert(0);
      return PIPE_TEXTURE_1D;
   }
}


static void
subResourceBox(struct pipe_resource *resource, // IN
                 UINT SubResource,  // IN
                 unsigned *pLevel, // OUT
                 struct pipe_box *pBox)   // OUT
{
   UINT MipLevels = resource->last_level + 1;
   unsigned layer;
   unsigned width;
   unsigned height;
   unsigned depth;

   *pLevel = SubResource % MipLevels;
   layer = SubResource / MipLevels;

   width  = u_minify(resource->width0,  *pLevel);
   height = u_minify(resource->height0, *pLevel);
   depth  = u_minify(resource->depth0,  *pLevel);

   pBox->x = 0;
   pBox->y = 0;
   pBox->z = 0 + layer;
   pBox->width  = width;
   pBox->height = height;
   pBox->depth  = depth;
}


/*
 * New textures without initial data start out as zeros, like the zeroed
 * pages other drivers hand out. zink recycles freed memory inside a process,
 * so without this a texture shows whatever image last used its memory: DWM
 * drew the wallpaper or slanted stripes (an old image read at another pitch)
 * in a window until the window's first frame arrived through the share store.
 */
/*
 * Through clear_render_target, the path ClearRenderTargetView takes, on the
 * context's own command buffer. clear_texture (1.0.0.119) recorded a separate
 * dynamic rendering in zink's reordered command buffer; after an RDP
 * reconnect created a batch of new render targets, DWM, ApplicationFrameHost
 * and the RDP display driver then crashed in pvr_sub_cmd_gfx_job_init() on
 * freed or NULL dynamic-rendering state (color_init), DWM in a loop.
 * Level 0 of colour render targets only: that is what gets composed.
 */
static void
SunxiZeroTexture(struct pipe_context *pipe, struct pipe_resource *res)
{
   if (!pipe->clear_render_target || !res || res->target == PIPE_BUFFER ||
       res->target == PIPE_TEXTURE_3D || util_format_is_compressed(res->format) ||
       util_format_is_depth_or_stencil(res->format) || res->nr_samples > 1 ||
       !(res->bind & PIPE_BIND_RENDER_TARGET))
      return;
   struct pipe_surface surf;
   memset(&surf, 0, sizeof surf);
   pipe_resource_reference(&surf.texture, res);
   surf.format = res->format;
   surf.level = 0;
   surf.first_layer = 0;
   surf.last_layer = res->array_size ? res->array_size - 1 : 0;
   union pipe_color_union zero;
   memset(&zero, 0, sizeof zero);
   pipe->clear_render_target(pipe, &surf, &zero, 0, 0, res->width0, res->height0, false);
   pipe_resource_reference(&surf.texture, NULL);
}


/*
 * ----------------------------------------------------------------------
 *
 * CreateResource --
 *
 *    The CreateResource function creates a resource.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
CreateResource(D3D10DDI_HDEVICE hDevice,                                // IN
               __in const D3D10DDIARG_CREATERESOURCE *pCreateResource,  // IN
               D3D10DDI_HRESOURCE hResource,                            // IN
               D3D10DDI_HRTRESOURCE hRTResource)                        // IN
{
   CreateResourceBind(hDevice, pCreateResource, hResource, hRTResource, 0);
}


/*
 * CreateResource with Gallium bind flags the D3D10 ones do not have (the
 * D3D11 DDI at feature level 11_0: shader images, shader buffers, indirect
 * arguments; D3D11Device.cpp). extra_bind 0 is CreateResource.
 */
void
CreateResourceBind(D3D10DDI_HDEVICE hDevice,
                   const D3D10DDIARG_CREATERESOURCE *pCreateResource,
                   D3D10DDI_HRESOURCE hResource,
                   D3D10DDI_HRTRESOURCE hRTResource,
                   unsigned extra_bind)
{
   LOG_ENTRYPOINT();

   if ((pCreateResource->MiscFlags & D3D10_DDI_RESOURCE_MISC_SHARED) ||
       (pCreateResource->pPrimaryDesc &&
        pCreateResource->pPrimaryDesc->DriverFlags & DXGI_DDI_PRIMARY_OPTIONAL)) {

      DebugPrintf("%s(%dx%dx%d hResource=%p)\n",
	       __func__,
	       pCreateResource->pMipInfoList[0].TexelWidth,
	       pCreateResource->pMipInfoList[0].TexelHeight,
	       pCreateResource->pMipInfoList[0].TexelDepth,
	       hResource.pDrvPrivate);
      DebugPrintf("  ResourceDimension = %u\n",
	       pCreateResource->ResourceDimension);
      DebugPrintf("  Usage = %u\n",
	       pCreateResource->Usage);
      DebugPrintf("  BindFlags = 0x%x\n",
	       pCreateResource->BindFlags);
      DebugPrintf("  MapFlags = 0x%x\n",
	       pCreateResource->MapFlags);
      DebugPrintf("  MiscFlags = 0x%x\n",
	       pCreateResource->MiscFlags);
      DebugPrintf("  Format = %s\n",
	       FormatToName(pCreateResource->Format));
      DebugPrintf("  SampleDesc.Count = %u\n", pCreateResource->SampleDesc.Count);
      DebugPrintf("  SampleDesc.Quality = %u\n", pCreateResource->SampleDesc.Quality);
      DebugPrintf("  MipLevels = %u\n", pCreateResource->MipLevels);
      DebugPrintf("  ArraySize = %u\n", pCreateResource->ArraySize);
      DebugPrintf("  pPrimaryDesc = %p\n", pCreateResource->pPrimaryDesc);
      if (pCreateResource->pPrimaryDesc) {
	 DebugPrintf("    Flags = 0x%x\n",
		  pCreateResource->pPrimaryDesc->Flags);
	 DebugPrintf("    VidPnSourceId = %u\n", pCreateResource->pPrimaryDesc->VidPnSourceId);
	 DebugPrintf("    ModeDesc.Width = %u\n", pCreateResource->pPrimaryDesc->ModeDesc.Width);
	 DebugPrintf("    ModeDesc.Height = %u\n", pCreateResource->pPrimaryDesc->ModeDesc.Height);
	 DebugPrintf("    ModeDesc.Format = %u)\n",
		  pCreateResource->pPrimaryDesc->ModeDesc.Format);
	 DebugPrintf("    ModeDesc.RefreshRate.Numerator = %u\n", pCreateResource->pPrimaryDesc->ModeDesc.RefreshRate.Numerator);
	 DebugPrintf("    ModeDesc.RefreshRate.Denominator = %u\n", pCreateResource->pPrimaryDesc->ModeDesc.RefreshRate.Denominator);
	 DebugPrintf("    ModeDesc.ScanlineOrdering = %u\n",
		  pCreateResource->pPrimaryDesc->ModeDesc.ScanlineOrdering);
	 DebugPrintf("    ModeDesc.Rotation = %u\n",
		  pCreateResource->pPrimaryDesc->ModeDesc.Rotation);
	 DebugPrintf("    ModeDesc.Scaling = %u\n",
		  pCreateResource->pPrimaryDesc->ModeDesc.Scaling);
	 DebugPrintf("    DriverFlags = 0x%x\n",
		  pCreateResource->pPrimaryDesc->DriverFlags);
      }

   }

   struct pipe_context *pipe = CastPipeContext(hDevice);
   struct pipe_screen *screen = pipe->screen;

   Resource *pResource = CastResource(hResource);

   memset(pResource, 0, sizeof *pResource);

   /* Nothing can be created on a lost device. Say so: a creation that fails
    * further down reports E_OUTOFMEMORY, on which DWM terminates itself. */
   if (SunxiDeviceLost(CastDevice(hDevice))) {
      SunxiReportDeviceLost(CastDevice(hDevice));
      return;
   }

#if 0
   if (pCreateResource->pPrimaryDesc) {
      pCreateResource->pPrimaryDesc->DriverFlags = DXGI_DDI_PRIMARY_DRIVER_FLAG_NO_SCANOUT;
      if (!(pCreateResource->pPrimaryDesc->DriverFlags & DXGI_DDI_PRIMARY_OPTIONAL)) {
         // http://msdn.microsoft.com/en-us/library/windows/hardware/ff568846.aspx
         SetError(hDevice, DXGI_DDI_ERR_UNSUPPORTED);
         return;
      }
   }
#endif

   pResource->Format = pCreateResource->Format;
   pResource->MipLevels = pCreateResource->MipLevels;
   pResource->hRTResource = hRTResource;

   struct pipe_resource templat;

   memset(&templat, 0, sizeof templat);

   templat.target     = translate_texture_target( pCreateResource->ResourceDimension,
                                                  pCreateResource->ArraySize );
   pResource->buffer = templat.target == PIPE_BUFFER;

   if (pCreateResource->Format == DXGI_FORMAT_UNKNOWN) {
      assert(pCreateResource->ResourceDimension == D3D10DDIRESOURCE_BUFFER);
      /* Gallium's format of untyped buffer storage; the PowerVR Gallium
       * driver takes no other. */
      templat.format = PIPE_FORMAT_R8_UNORM;
   } else {
      BOOL bindDepthStencil = !!(pCreateResource->BindFlags & D3D10_DDI_BIND_DEPTH_STENCIL);
      templat.format = FormatTranslate(pCreateResource->Format, bindDepthStencil);
   }

   templat.width0     = pCreateResource->pMipInfoList[0].TexelWidth;
   templat.height0    = pCreateResource->pMipInfoList[0].TexelHeight;
   templat.depth0     = pCreateResource->pMipInfoList[0].TexelDepth;
   templat.array_size = pCreateResource->ArraySize;
   templat.last_level = pCreateResource->MipLevels - 1;
   templat.nr_samples = pCreateResource->SampleDesc.Count;
   templat.nr_storage_samples = pCreateResource->SampleDesc.Count;
   templat.bind       = translate_resource_flags(pCreateResource->BindFlags) | extra_bind;
   templat.usage      = translate_resource_usage(pCreateResource->Usage);

   /* Direct3D lets any DEFAULT texture be the destination of a copy or of a
    * multisample resolve. The PowerVR Gallium driver does those on the GPU
    * only into an image it can render to, and loses the device otherwise. */
   if (!(screen->shader_caps[MESA_SHADER_FRAGMENT].supported_irs & (1 << PIPE_SHADER_IR_TGSI)) &&
       templat.target != PIPE_BUFFER && templat.usage == PIPE_USAGE_DEFAULT &&
       templat.nr_samples <= 1 && !(templat.bind & PIPE_BIND_DEPTH_STENCIL) &&
       !util_format_is_depth_or_stencil(templat.format) &&
       screen->is_format_supported(screen, templat.format, templat.target,
                                   templat.nr_samples, templat.nr_storage_samples,
                                   templat.bind | PIPE_BIND_RENDER_TARGET))
      templat.bind |= PIPE_BIND_RENDER_TARGET;

   /* A screen without A8_UNORM (the PowerVR one) stores it as R8_UNORM:
    * the same bytes; shader resource views read it as (0, 0, 0, R)
    * (Shader.cpp SunxiAlphaViewFormat). DWM makes A8 mask textures. */
   if (templat.target != PIPE_BUFFER && templat.format == PIPE_FORMAT_A8_UNORM &&
       !(templat.bind & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR)) &&
       !screen->is_format_supported(screen, templat.format, templat.target, templat.nr_samples,
                                    templat.nr_storage_samples, templat.bind) &&
       screen->is_format_supported(screen, PIPE_FORMAT_R8_UNORM, templat.target, templat.nr_samples,
                                   templat.nr_storage_samples, templat.bind))
      templat.format = PIPE_FORMAT_R8_UNORM;

   if (templat.target != PIPE_BUFFER) {
      if (!screen->is_format_supported(screen,
                                       templat.format,
                                       templat.target,
                                       templat.nr_samples,
                                       templat.nr_storage_samples,
                                       templat.bind)) {
         sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateResource unsupported: dxgi=%u %s target=%u bind=0x%x "
                            "samples=%u %ux%ux%u layers=%u levels=%u misc=0x%x\n",
                            GetCurrentProcessId(), (unsigned)pCreateResource->Format,
                            util_format_name(templat.format), (unsigned)templat.target, templat.bind,
                            templat.nr_samples, templat.width0, templat.height0, templat.depth0,
                            templat.array_size, templat.last_level + 1u,
                            (unsigned)pCreateResource->MiscFlags);
         SetError(hDevice, E_OUTOFMEMORY);
         return;
      }
   }

   /* A primary of this process: ask for an image the display engine can
    * show itself (see SunxiScanoutPresent). Only a hint to the driver. */
   const bool wantScanout = pCreateResource->pPrimaryDesc != NULL &&
      !(pCreateResource->MiscFlags & D3D10_DDI_RESOURCE_MISC_SHARED) &&
      templat.target == PIPE_TEXTURE_2D && templat.nr_samples <= 1 && !templat.last_level &&
      util_format_get_blocksize(templat.format) == 4 && SunxiScanoutWanted(screen);
   if (wantScanout)
      templat.flags |= SUNXI_RESOURCE_FLAG_SCANOUT;

   pResource->resource = screen->resource_create(screen, &templat);
   if (!pResource->resource) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateResource failed: %s target=%u bind=0x%x %ux%ux%u layers=%u levels=%u\n",
                         GetCurrentProcessId(), util_format_name(templat.format), (unsigned)templat.target,
                         templat.bind, templat.width0, templat.height0, templat.depth0, templat.array_size,
                         templat.last_level + 1u);
      SetError(hDevice, E_OUTOFMEMORY);
      return;
   }

   Device *pDevice = CastDevice(hDevice);
   const bool isPrimary = (pCreateResource->pPrimaryDesc != NULL);
   const bool isShared = ((pCreateResource->MiscFlags & D3D10_DDI_RESOURCE_MISC_SHARED) != 0);
   const bool isPresent = ((pCreateResource->BindFlags & D3D10_DDI_BIND_PRESENT) != 0);
   if (pDevice->has_wddm_context && pDevice->KTCallbacks.pfnAllocateCb &&
       !pResource->buffer && (isPrimary || isShared || isPresent)) {
      const uint32_t bpp = MAX2(util_format_get_blocksize(templat.format), 4u);
      const uint32_t w = templat.width0 ? templat.width0 : 1u;
      const uint32_t h = templat.height0 ? templat.height0 : 1u;
      const uint32_t pitch = (w * bpp + 63u) & ~63u;
      const uint64_t sz = ((uint64_t)pitch * h + 4095ull) & ~4095ull;

      SUNXI_WDDM_ALLOC_PRIV priv;
      memset(&priv, 0, sizeof(priv));
      priv.magic = SUNXI_WDDM_ALLOC_MAGIC;
      priv.flags = (isPrimary ? SUNXI_WDDM_ALLOC_PRIMARY : 0u) |
                   (isShared ? SUNXI_WDDM_ALLOC_SHARED : 0u) |
                   (isPresent ? SUNXI_WDDM_ALLOC_PRESENTABLE : 0u);
      priv.width = w;
      priv.height = h;
      priv.pitch = pitch;
      priv.dxgi_format = (uint32_t)pCreateResource->Format;
      priv.d3dddi_format = (uint32_t)sunxi_dxgi_to_d3dddi_format(pCreateResource->Format);
      priv.mip_levels = pCreateResource->MipLevels;
      priv.array_size = pCreateResource->ArraySize;
      priv.bind_flags = pCreateResource->BindFlags;
      priv.usage = pCreateResource->Usage;
      priv.vidpn_source_id = isPrimary ? pCreateResource->pPrimaryDesc->VidPnSourceId : 0u;
      priv.size_bytes = sz;
      /*
       * The back buffer of a blt-model swap chain (DISCARD, SEQUENTIAL) is
       * not shared, but it gets a token as well: its frames then go to the
       * share store instead of its allocation, and the kernel driver's
       * present blt reads them there. Reading the allocation took it 65 ms
       * for a 1920x1080 frame (127 MB/s; 1.0.0.165, where the token was
       * left out to save a copy that no longer exists).
       * C:\ProgramData\sunxi\bltalloc brings the allocation back. Not for a
       * primary: its allocation is what the kernel driver shows.
       */
      static volatile LONG s_bltAlloc = -1;
      if (s_bltAlloc < 0) {
         InterlockedExchange(&s_bltAlloc,
            GetFileAttributesA("C:\\ProgramData\\sunxi\\bltalloc") != INVALID_FILE_ATTRIBUTES ? 1 : 0);
      }
      const bool bltToken = isPresent && !isPrimary && s_bltAlloc == 0;
      priv.share_token = (isShared || bltToken) ? SunxiNewShareToken() : 0u;
      /* Direct scan-out: the field then carries the key that names this
       * primary to the kernel driver, which keeps no share store for it. */
      uint64_t scanoutKey = 0;
      if (wantScanout && isPrimary && !isShared) {
         scanoutKey = SunxiNewShareToken();
         priv.flags |= SUNXI_WDDM_ALLOC_SCANOUT_KEY;
         priv.share_token = scanoutKey;
      }

      D3DDDI_ALLOCATIONINFO allocInfo;
      memset(&allocInfo, 0, sizeof(allocInfo));
      allocInfo.pPrivateDriverData = &priv;
      allocInfo.PrivateDriverDataSize = sizeof(priv);
      if (isPrimary) {
         allocInfo.Flags.Primary = 1;
         allocInfo.VidPnSourceId = pCreateResource->pPrimaryDesc->VidPnSourceId;
      }

      D3DDDICB_ALLOCATE allocCb;
      memset(&allocCb, 0, sizeof(allocCb));
      allocCb.hResource = hRTResource.handle;
      allocCb.NumAllocations = 1;
      allocCb.pAllocationInfo = &allocInfo;

      HRESULT hr = pDevice->KTCallbacks.pfnAllocateCb(pDevice->hDevice, &allocCb);
      if (SUCCEEDED(hr) && allocInfo.hAllocation != 0) {
         pResource->hKMResource = allocCb.hKMResource;
         pResource->hAllocation = allocInfo.hAllocation;
         pResource->wddm_pitch = pitch;
         pResource->wddm_width = w;
         pResource->wddm_height = h;
         pResource->wddm_primary = isPrimary;
         pResource->wddm_shared = isShared || isPresent;
         pResource->share_token = scanoutKey ? 0u : priv.share_token;
         pResource->scanout_key = scanoutKey;
         if (scanoutKey && !pvr_native_scanout_capable(pResource->resource)) {
            /* Silent until 1.0.0.162: such a primary is copied at every flip. */
            static volatile LONG s_log;
            if (InterlockedIncrement(&s_log) <= 8) {
               DebugPrintf("SUNXI_UMD[pid=%lu]: scan-out: primary %ux%u key 0x%llx got no storage the display engine can show; it is copied until it does\n",
                           GetCurrentProcessId(), w, h, (unsigned long long)scanoutKey);
            }
         }
         pResource->wddm_present = isPresent;
         if (pResource->share_token) {
            /* same-process opens use this pipe_resource directly */
            SunxiAliasSet(pResource->share_token, pResource->resource);
            pResource->sunxi_alias_registered = true;
         }
         SunxiWddmMakeResident(pDevice, allocInfo.hAllocation);
         static volatile LONG s_createLog;
         if (InterlockedIncrement(&s_createLog) <= 48) {
            DebugPrintf("SUNXI_UMD[pid=%lu]: CreateAlloc %ux%u dxgi=%u bind=0x%x misc=0x%x usage=%u primary=%u token=0x%llx alloc=0x%x\n",
                        GetCurrentProcessId(), w, h, (unsigned)pCreateResource->Format,
                        (unsigned)pCreateResource->BindFlags, (unsigned)pCreateResource->MiscFlags,
                        (unsigned)pCreateResource->Usage, isPrimary ? 1u : 0u,
                        (unsigned long long)priv.share_token, (unsigned)allocInfo.hAllocation);
         }
      } else if (isPrimary) {
         pipe_resource_reference(&pResource->resource, NULL);
         SetError(hDevice, E_OUTOFMEMORY);
         return;
      }
   }

   pResource->NumSubResources = pCreateResource->MipLevels * pCreateResource->ArraySize;
   pResource->transfers = (struct pipe_transfer **)calloc(pResource->NumSubResources,
                                                          sizeof *pResource->transfers);

   if (pCreateResource->pInitialDataUP) {
      if (pResource->buffer) {
         assert(pResource->NumSubResources == 1);
         const D3D10_DDIARG_SUBRESOURCE_UP* pInitialDataUP =
               &pCreateResource->pInitialDataUP[0];

         unsigned level;
         struct pipe_box box;
         subResourceBox(pResource->resource, 0, &level, &box);

         struct pipe_transfer *transfer;
         void *map;
         map = pipe->buffer_map(pipe,
                                pResource->resource,
                                level,
                                PIPE_MAP_WRITE |
                                PIPE_MAP_UNSYNCHRONIZED,
                                &box,
                                &transfer);
         assert(map);
         if (map) {
            memcpy(map, pInitialDataUP->pSysMem, box.width);
            pipe_buffer_unmap(pipe, transfer);
         }
      } else {
         for (UINT SubResource = 0; SubResource < pResource->NumSubResources; ++SubResource) {
            const D3D10_DDIARG_SUBRESOURCE_UP* pInitialDataUP =
                  &pCreateResource->pInitialDataUP[SubResource];

            unsigned level;
            struct pipe_box box;
            subResourceBox(pResource->resource, SubResource, &level, &box);

            struct pipe_transfer *transfer;
            void *map;
            map = pipe->texture_map(pipe,
                                    pResource->resource,
                                    level,
                                    PIPE_MAP_WRITE |
                                    PIPE_MAP_UNSYNCHRONIZED,
                                    &box,
                                    &transfer);
            assert(map);
            if (map) {
               for (int z = 0; z < box.depth; ++z) {
                  uint8_t *dst = (uint8_t*)map + z*transfer->layer_stride;
                  const uint8_t *src = (const uint8_t*)pInitialDataUP->pSysMem + z*pInitialDataUP->SysMemSlicePitch;
                  util_copy_rect(dst,
                                 templat.format,
                                 transfer->stride,
                                 0, 0, box.width, box.height,
                                 src,
                                 pInitialDataUP->SysMemPitch,
                                 0, 0);
               }
               pipe_texture_unmap(pipe, transfer);
            }
         }
      }
   } else if (!pResource->buffer) {
      SunxiZeroTexture(pipe, pResource->resource);
   }
   if (pResource->hAllocation && pCreateResource->pInitialDataUP) {
      SunxiWddmSyncResourceToAlloc(pDevice, pResource);
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * CalcPrivateOpenedResourceSize --
 *
 *    The CalcPrivateOpenedResourceSize function determines the size
 *    of the user-mode display driver's private shared region of memory
 *    (that is, the size of internal driver structures, not the size
 *    of the resource video memory) for an opened resource.
 *
 * ----------------------------------------------------------------------
 */

SIZE_T APIENTRY
CalcPrivateOpenedResourceSize(D3D10DDI_HDEVICE hDevice,                             // IN
                              __in const D3D10DDIARG_OPENRESOURCE *pOpenResource)   // IN
{
   return sizeof(Resource);
}


/*
 * ----------------------------------------------------------------------
 *
 * OpenResource --
 *
 *    The OpenResource function opens a shared resource.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
OpenResource(D3D10DDI_HDEVICE hDevice,                            // IN
             __in const D3D10DDIARG_OPENRESOURCE *pOpenResource,  // IN
             D3D10DDI_HRESOURCE hResource,                        // IN
             D3D10DDI_HRTRESOURCE hRTResource)                    // IN
{
   LOG_ENTRYPOINT();

   Device *pDevice = CastDevice(hDevice);
   Resource *pResource = CastResource(hResource);
   memset(pResource, 0, sizeof *pResource);
   pResource->hRTResource = hRTResource;

   if (!pOpenResource || pOpenResource->NumAllocations == 0 ||
       !pOpenResource->pOpenAllocationInfo ||
       !pOpenResource->pOpenAllocationInfo[0].pPrivateDriverData ||
       pOpenResource->pOpenAllocationInfo[0].PrivateDriverDataSize < sizeof(SUNXI_WDDM_ALLOC_PRIV)) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: OpenResource FAILED: allocations=%u priv=%p privSize=%u (need %u)\n",
                  GetCurrentProcessId(), pOpenResource ? pOpenResource->NumAllocations : 0u,
                  (pOpenResource && pOpenResource->pOpenAllocationInfo) ?
                     pOpenResource->pOpenAllocationInfo[0].pPrivateDriverData : NULL,
                  (pOpenResource && pOpenResource->pOpenAllocationInfo) ?
                     pOpenResource->pOpenAllocationInfo[0].PrivateDriverDataSize : 0u,
                  (unsigned)sizeof(SUNXI_WDDM_ALLOC_PRIV));
      SetError(hDevice, E_INVALIDARG);
      return;
   }

   const D3DDDI_OPENALLOCATIONINFO *info = &pOpenResource->pOpenAllocationInfo[0];
   const SUNXI_WDDM_ALLOC_PRIV *priv = (const SUNXI_WDDM_ALLOC_PRIV *)info->pPrivateDriverData;
   if (priv->magic != SUNXI_WDDM_ALLOC_MAGIC || priv->width == 0 || priv->height == 0) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: OpenResource FAILED: magic=0x%08x %ux%u\n",
                  GetCurrentProcessId(), (unsigned)priv->magic, (unsigned)priv->width, (unsigned)priv->height);
      SetError(hDevice, E_INVALIDARG);
      return;
   }
   DebugPrintf("SUNXI_UMD[pid=%lu]: OpenResource %ux%u fmt=%u alloc=0x%llx allocations=%u\n",
               GetCurrentProcessId(), (unsigned)priv->width, (unsigned)priv->height,
               (unsigned)priv->dxgi_format, (unsigned long long)info->hAllocation,
               (unsigned)pOpenResource->NumAllocations);

   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_screen *screen = pipe->screen;
   /* A scan-out key (its creator's primary) is not a share-store token. */
   const uint64_t shareToken = (priv->flags & SUNXI_WDDM_ALLOC_SCANOUT_KEY) ? 0u : priv->share_token;

   DXGI_FORMAT dxgiFmt = (DXGI_FORMAT)priv->dxgi_format;
   if (dxgiFmt == DXGI_FORMAT_UNKNOWN) {
      dxgiFmt = DXGI_FORMAT_B8G8R8A8_UNORM;
   }

   struct pipe_resource templat;
   memset(&templat, 0, sizeof(templat));
   templat.target = PIPE_TEXTURE_2D;
   templat.format = FormatTranslate(dxgiFmt, false);
   if (templat.format == PIPE_FORMAT_NONE) {
      templat.format = PIPE_FORMAT_B8G8R8A8_UNORM;
   }
   templat.width0 = priv->width;
   templat.height0 = priv->height;
   templat.depth0 = 1;
   templat.array_size = MAX2(priv->array_size, 1u);
   templat.last_level = priv->mip_levels > 0 ? priv->mip_levels - 1u : 0u;
   templat.nr_samples = 1;
   templat.nr_storage_samples = 1;
   templat.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET;
   templat.usage = PIPE_USAGE_DEFAULT;
   /* This process's copy of a surface that another process draws. It is
    * filled from the share store, whole, every time the creator publishes
    * (SunxiShareRefresh). The PowerVR driver would store it compressed or
    * tiled, and then every upload goes through a temporary image and a GPU
    * pass, or through a re-tiling on the CPU: 44 ms for a 3 MB surface in
    * the RDP host, the largest part of a desktop frame. Ask for the linear
    * layout: the upload is one copy into the texture's memory. */
   if (!templat.last_level && templat.array_size == 1 &&
       screen->is_format_supported(screen, templat.format, templat.target, templat.nr_samples,
                                   templat.nr_storage_samples, templat.bind | PIPE_BIND_LINEAR))
      templat.bind |= PIPE_BIND_LINEAR;

   pResource->Format = dxgiFmt;
   pResource->MipLevels = MAX2(priv->mip_levels, 1u);
   pResource->NumSubResources = pResource->MipLevels * templat.array_size;
   pResource->buffer = false;

   /* Created in this process: share the creator's GPU image (see
    * SunxiAliasSet) instead of a copy fed through the share store. */
   struct pipe_resource *alias = SunxiAliasGet(shareToken, screen);
   if (alias && (alias->target != PIPE_TEXTURE_2D || alias->width0 != priv->width ||
                 alias->height0 != priv->height ||
                 util_format_get_blocksize(alias->format) != util_format_get_blocksize(templat.format))) {
      pipe_resource_reference(&alias, NULL);
   }
   if (alias) {
      pResource->resource = alias;
      pResource->MipLevels = alias->last_level + 1u;
      pResource->NumSubResources = pResource->MipLevels * MAX2(alias->array_size, 1u);
      pResource->transfers = (struct pipe_transfer **)calloc(pResource->NumSubResources,
                                                             sizeof *pResource->transfers);
      pResource->hKMResource = pOpenResource->hKMResource.handle;
      pResource->hAllocation = info->hAllocation;
      pResource->wddm_pitch = priv->pitch ? priv->pitch : ((priv->width * 4u + 63u) & ~63u);
      pResource->wddm_width = priv->width;
      pResource->wddm_height = priv->height;
      pResource->wddm_primary = (priv->flags & SUNXI_WDDM_ALLOC_PRIMARY) != 0;
      pResource->wddm_shared = true;
      pResource->wddm_opened = false;   /* no share store refresh: same image */
      pResource->wddm_present = (priv->flags & SUNXI_WDDM_ALLOC_PRESENTABLE) != 0;
      pResource->sunxi_alias = true;
      pResource->share_token = shareToken;
      sunxi_trace_printf("SHALIAS pid=%lu tok=0x%llx %ux%u\n", GetCurrentProcessId(),
                         (unsigned long long)priv->share_token, priv->width, priv->height);
      SunxiWddmMakeResident(pDevice, pResource->hAllocation);
      return;
   }

   pResource->resource = screen->resource_create(screen, &templat);
   if (!pResource->resource) {
      SetError(hDevice, E_OUTOFMEMORY);
      return;
   }
   /* Transparent until the creator's first frame reaches the share store. */
   SunxiZeroTexture(pipe, pResource->resource);

   pResource->transfers = (struct pipe_transfer **)calloc(pResource->NumSubResources,
                                                          sizeof *pResource->transfers);
   pResource->hKMResource = pOpenResource->hKMResource.handle;
   pResource->hAllocation = info->hAllocation;
   pResource->wddm_pitch = priv->pitch ? priv->pitch : ((priv->width * 4u + 63u) & ~63u);
   pResource->wddm_width = priv->width;
   pResource->wddm_height = priv->height;
   pResource->wddm_primary = (priv->flags & SUNXI_WDDM_ALLOC_PRIMARY) != 0;
   pResource->wddm_shared = true;
   pResource->wddm_opened = true;
   pResource->share_token = shareToken;
   pResource->share_generation = 0;

   SunxiWddmMakeResident(pDevice, pResource->hAllocation);
   SunxiWddmSyncResourceFromAlloc(pDevice, pResource);
}


/*
 * ----------------------------------------------------------------------
 *
 * DestroyResource --
 *
 *    The DestroyResource function destroys the specified resource
 *    object. The resource object can be destoyed only if it is not
 *    currently bound to a display device, and if all views that
 *    refer to the resource are also destroyed.
 *
 * ----------------------------------------------------------------------
 */


void APIENTRY
DestroyResource(D3D10DDI_HDEVICE hDevice,       // IN
                D3D10DDI_HRESOURCE hResource)   // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   Resource *pResource = CastResource(hResource);

   if (pResource->sunxi_alias_registered && !pResource->sunxi_alias)
      SunxiAliasDrop(pResource->share_token, pResource->resource);

   /* Never leave a dangling pointer for SunxiWddmRefreshBoundShared. */
   SunxiWddmForgetDirtyShared(CastDevice(hDevice), pResource);
   Device *pDevice = CastDevice(hDevice);
   for (unsigned s = 0; s < MESA_SHADER_STAGES; ++s) {
      for (unsigned i = 0; i < PIPE_MAX_SHADER_SAMPLER_VIEWS; ++i) {
         if (pDevice->srv_owner[s][i] == pResource) {
            pDevice->srv_owner[s][i] = NULL;
            pDevice->srv_bound[s][i] = NULL;
         }
      }
   }

   if (pResource->so_target) {
      pipe_so_target_reference(&pResource->so_target, NULL);
   }

   for (UINT SubResource = 0; SubResource < pResource->NumSubResources; ++SubResource) {
      if (pResource->transfers[SubResource]) {
         if (pResource->buffer) {
            pipe_buffer_unmap(pipe, pResource->transfers[SubResource]);
         } else {
            pipe_texture_unmap(pipe, pResource->transfers[SubResource]);
         }
         pResource->transfers[SubResource] = NULL;
      }
   }
   free(pResource->transfers);

   /* Before the image goes: the display engine may still be showing it. */
   if (pResource->scanout_key)
      SunxiScanoutRelease(pDevice, pResource);

   pipe_resource_reference(&pResource->resource, NULL);

   if (pDevice->has_wddm_context && pResource->hAllocation &&
       pDevice->KTCallbacks.pfnDeallocateCb) {
      D3DDDICB_DEALLOCATE deallocCb;
      memset(&deallocCb, 0, sizeof(deallocCb));
      if (pResource->hRTResource.handle) {
         deallocCb.hResource = pResource->hRTResource.handle;
      } else {
         deallocCb.NumAllocations = 1;
         deallocCb.HandleList = &pResource->hAllocation;
      }
      pDevice->KTCallbacks.pfnDeallocateCb(pDevice->hDevice, &deallocCb);
      pResource->hAllocation = 0;
      pResource->hKMResource = 0;
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * ResourceMap --
 *
 *    The ResourceMap function maps a subresource of a resource.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
ResourceMap(D3D10DDI_HDEVICE hDevice,                                // IN
            D3D10DDI_HRESOURCE hResource,                            // IN
            UINT SubResource,                                        // IN
            D3D10_DDI_MAP DDIMap,                                    // IN
            UINT Flags,                                              // IN
            __out D3D10DDI_MAPPED_SUBRESOURCE *pMappedSubResource)   // OUT
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_MAP);

   struct pipe_context *pipe = CastPipeContext(hDevice);
   Resource *pResource = CastResource(hResource);
   struct pipe_resource *resource = pResource->resource;

   /* A process that only reads back (the RDP display driver) notices a lost
    * device here: the copy before this map is what failed. */
   if (!resource || SunxiDeviceLost(CastDevice(hDevice))) {
      pMappedSubResource->pData = NULL;
      pMappedSubResource->RowPitch = 0;
      pMappedSubResource->DepthPitch = 0;
      if (SunxiDeviceLost(CastDevice(hDevice)))
         SunxiReportDeviceLost(CastDevice(hDevice));
      else
         SetError(hDevice, E_INVALIDARG);
      return;
   }

   unsigned usage;
   switch (DDIMap) {
   case D3D10_DDI_MAP_READ:
      usage = PIPE_MAP_READ;
      break;
   case D3D10_DDI_MAP_READWRITE:
      usage = PIPE_MAP_READ | PIPE_MAP_WRITE;
      break;
   case D3D10_DDI_MAP_WRITE:
      /* D3D MAP_WRITE keeps the contents the application does not write.
       * zink maps tiled / non-host-visible images through a staging buffer
       * that it fills from the image only for PIPE_MAP_READ and writes back
       * whole on unmap: a write-only map replaced every untouched texel with
       * garbage (D2D's partially written 258x258 glyph bitmap -> missing
       * title, search text and icon glyphs in Task Manager). */
      usage = PIPE_MAP_READ | PIPE_MAP_WRITE;
      break;
   case D3D10_DDI_MAP_WRITE_DISCARD:
      usage = PIPE_MAP_WRITE;
      if (resource->last_level == 0 && resource->array_size == 1) {
         usage |= PIPE_MAP_DISCARD_WHOLE_RESOURCE;
      } else {
         usage |= PIPE_MAP_DISCARD_RANGE;
      }
      break;
   case D3D10_DDI_MAP_WRITE_NOOVERWRITE:
      usage = PIPE_MAP_WRITE;
      /* Debug A/B switch: with C:\ProgramData\sunxi\syncmaps present (read
       * once per process) NO_OVERWRITE maps are synchronized writes. */
      static int sync_maps = -1;
      if (sync_maps < 0) {
         sync_maps = GetFileAttributesA("C:\\ProgramData\\sunxi\\syncmaps") !=
                     INVALID_FILE_ATTRIBUTES;
         DebugPrintf("SUNXI_UMD[pid=%lu]: NO_OVERWRITE maps %s\n",
                     GetCurrentProcessId(),
                     sync_maps ? "synchronized (syncmaps)" : "unsynchronized");
      }
      if (!sync_maps)
         usage |= PIPE_MAP_UNSYNCHRONIZED;
      break;
   default:
      assert(0);
      return;
   }

   assert(SubResource < pResource->NumSubResources);

   unsigned level;
   struct pipe_box box;
   subResourceBox(resource, SubResource, &level, &box);

   assert(!pResource->transfers[SubResource]);

   SunxiDrawLog("Map res=%p buf=%u size=%u bind=0x%x usage=%u ddimap=%u sub=%u\n",
                (void *)resource, pResource->buffer ? 1u : 0u, resource->width0,
                resource->bind, (unsigned)resource->usage, (unsigned)DDIMap, SubResource);
   void *map;
   if (pResource->buffer) {
      map = pipe->buffer_map(pipe,
                             resource,
                             level,
                             usage,
                             &box,
                             &pResource->transfers[SubResource]);
   } else {
      map = pipe->texture_map(pipe,
                              resource,
                              level,
                              usage,
                              &box,
                              &pResource->transfers[SubResource]);
   }
   if (!map) {
      DebugPrintf("%s: failed to map resource\n", __func__);
      SetError(hDevice, E_FAIL);
      return;
   }

   pMappedSubResource->pData = map;
   pMappedSubResource->RowPitch = pResource->transfers[SubResource]->stride;
   pMappedSubResource->DepthPitch = pResource->transfers[SubResource]->layer_stride;
}


/*
 * ----------------------------------------------------------------------
 *
 * ResourceUnmap --
 *
 *    The ResourceUnmap function unmaps a subresource of a resource.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
ResourceUnmap(D3D10DDI_HDEVICE hDevice,      // IN
              D3D10DDI_HRESOURCE hResource,  // IN
              UINT SubResource)              // IN
{
   LOG_ENTRYPOINT();

   struct pipe_context *pipe = CastPipeContext(hDevice);
   Resource *pResource = CastResource(hResource);

   assert(SubResource < pResource->NumSubResources);

   if (pResource->transfers[SubResource]) {
      const bool wrote = (pResource->transfers[SubResource]->usage & PIPE_MAP_WRITE) != 0;
      if (pResource->buffer) {
         pipe_buffer_unmap(pipe, pResource->transfers[SubResource]);
      } else {
         pipe_texture_unmap(pipe, pResource->transfers[SubResource]);
      }
      pResource->transfers[SubResource] = NULL;
      /* CPU writes through Map land in the pipe resource; mirror them to
       * the WDDM allocation (no-op for resources without one). A read-only
       * map changed nothing: do not republish (a reader would push its copy
       * over the producer's). */
      if (wrote) {
         SunxiWddmSyncResourceToAlloc(CastDevice(hDevice), pResource);
      }
   }
}


/*
 *----------------------------------------------------------------------
 *
 * areResourcesCompatible --
 *
 *      Check whether two resources can be safely passed to
 *      pipe_context::resource_copy_region method.
 *
 * Results:
 *      As above.
 *
 * Side effects:
 *      None.
 *
 *----------------------------------------------------------------------
 */

static bool
areResourcesCompatible(const struct pipe_resource *src_resource, // IN
                       const struct pipe_resource *dst_resource) // IN
{
   if (src_resource->format == dst_resource->format) {
      /*
       * Trivial.
       */

      return true;
   } else if (src_resource->target == PIPE_BUFFER &&
              dst_resource->target == PIPE_BUFFER) {
      /*
       * Buffer resources are merely a collection of bytes.
       */

      return true;
   } else {
      /*
       * Check whether the formats are supported by
       * the resource_copy_region method.
       */

      const struct util_format_description *src_format_desc;
      const struct util_format_description *dst_format_desc;

      src_format_desc = util_format_description(src_resource->format);
      dst_format_desc = util_format_description(dst_resource->format);

      assert(src_format_desc->block.width  == dst_format_desc->block.width);
      assert(src_format_desc->block.height == dst_format_desc->block.height);
      assert(src_format_desc->block.bits   == dst_format_desc->block.bits);

      return util_is_format_compatible(src_format_desc, dst_format_desc);
   }
}


/*
 * A copy of this device wrote pDst. A WDDM-backed destination (shared
 * surface, primary) is what other processes and the scanout read, so the
 * copy is published there too, except for the device's own swap chain
 * buffers: those are published at Present only (see wddm_present). DWM
 * copies a dozen dirty rectangles into its back buffer per frame, and
 * reading the whole surface back after each one took about 38 ms at
 * 1920x1080 (15 copies = 0.6 s for one frame over RDP).
 */
static void
SunxiWddmWroteByCopy(struct Device *pDevice, struct Resource *pDst)
{
   if (pDst && pDst->wddm_present && !pDst->wddm_opened) {
      pDst->wddm_dirty = true;
      return;
   }
   SunxiWddmSyncResourceToAlloc(pDevice, pDst);
}


/*
 * ----------------------------------------------------------------------
 *
 * ResourceCopy --
 *
 *    The ResourceCopy function copies an entire source
 *    resource to a destination resource.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
ResourceCopy(D3D10DDI_HDEVICE hDevice,          // IN
             D3D10DDI_HRESOURCE hDstResource,   // IN
             D3D10DDI_HRESOURCE hSrcResource)   // IN
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_COPY);

   Device *pDevice = CastDevice(hDevice);
   if (!CheckPredicate(pDevice)) {
      return;
   }

   struct pipe_context *pipe = pDevice->pipe;
   Resource *pDstResource = CastResource(hDstResource);
   Resource *pSrcResource = CastResource(hSrcResource);
   if (SunxiDeviceLost(pDevice) || !pDstResource->resource || !pSrcResource->resource) {
      SunxiReportDeviceLost(pDevice);
      return;
   }
   if (pDevice->has_wddm_context && pSrcResource && pSrcResource->wddm_opened && pSrcResource->hAllocation) {
      SunxiWddmSyncResourceFromAlloc(pDevice, pSrcResource);
   }
   struct pipe_resource *dst_resource = pDstResource->resource;
   struct pipe_resource *src_resource = pSrcResource->resource;
   SunxiDrawLog("Copy dst=%p src=%p %ux%u dfmt=%u sfmt=%u\n", (void *)dst_resource,
                (void *)src_resource, src_resource->width0, src_resource->height0,
                (unsigned)dst_resource->format, (unsigned)src_resource->format);
   bool compatible;

   assert(dst_resource->target == src_resource->target);
   assert(dst_resource->width0 == src_resource->width0);
   assert(dst_resource->height0 == src_resource->height0);
   assert(dst_resource->depth0 == src_resource->depth0);
   assert(dst_resource->last_level == src_resource->last_level);
   assert(dst_resource->array_size == src_resource->array_size);

   compatible = areResourcesCompatible(src_resource, dst_resource);

   /* could also use one 3d copy for arrays */
   for (unsigned layer = 0; layer < dst_resource->array_size; ++layer) {
      for (unsigned level = 0; level <= dst_resource->last_level; ++level) {
         struct pipe_box box;
         box.x = 0;
         box.y = 0;
         box.z = 0 + layer;
         box.width  = u_minify(dst_resource->width0,  level);
         box.height = u_minify(dst_resource->height0, level);
         box.depth  = u_minify(dst_resource->depth0,  level);

	 if (compatible) {
            pipe->resource_copy_region(pipe,
                                       dst_resource, level,
                                       0, 0, layer,
                                       src_resource, level,
                                       &box);
         } else {
            util_resource_copy_region(pipe,
                                      dst_resource, level,
                                      0, 0, layer,
                                      src_resource, level,
                                      &box);
         }
      }
   }

   SunxiWddmWroteByCopy(pDevice, pDstResource);
}


/*
 * ----------------------------------------------------------------------
 *
 * ResourceCopyRegion --
 *
 *    The ResourceCopyRegion function copies a source subresource
 *    region to a location on a destination subresource.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
ResourceCopyRegion(D3D10DDI_HDEVICE hDevice,                // IN
                   D3D10DDI_HRESOURCE hDstResource,         // IN
                   UINT DstSubResource,                     // IN
                   UINT DstX,                               // IN
                   UINT DstY,                               // IN
                   UINT DstZ,                               // IN
                   D3D10DDI_HRESOURCE hSrcResource,         // IN
                   UINT SrcSubResource,                     // IN
                   __in_opt const D3D10_DDI_BOX *pSrcBox)   // IN (optional)
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_COPY);

   Device *pDevice = CastDevice(hDevice);
   if (!CheckPredicate(pDevice)) {
      return;
   }

   struct pipe_context *pipe = pDevice->pipe;
   Resource *pDstResource = CastResource(hDstResource);
   Resource *pSrcResource = CastResource(hSrcResource);
   if (SunxiDeviceLost(pDevice) || !pDstResource->resource || !pSrcResource->resource) {
      SunxiReportDeviceLost(pDevice);
      return;
   }
   if (pDevice->has_wddm_context && pSrcResource && pSrcResource->wddm_opened && pSrcResource->hAllocation) {
      SunxiWddmSyncResourceFromAlloc(pDevice, pSrcResource);
   }
   struct pipe_resource *dst_resource = pDstResource->resource;
   struct pipe_resource *src_resource = pSrcResource->resource;

   unsigned dst_level = DstSubResource % (dst_resource->last_level + 1);
   unsigned dst_layer = DstSubResource / (dst_resource->last_level + 1);
   unsigned src_level = SrcSubResource % (src_resource->last_level + 1);
   unsigned src_layer = SrcSubResource / (src_resource->last_level + 1);

   SunxiDrawLog("CopyRegion dst=%p (%u,%u) src=%p box=%d,%d-%d,%d dfmt=%u sfmt=%u susage=%u\n",
                (void *)dst_resource, DstX, DstY, (void *)src_resource,
                pSrcBox ? (int)pSrcBox->left : 0, pSrcBox ? (int)pSrcBox->top : 0,
                pSrcBox ? (int)pSrcBox->right : (int)src_resource->width0,
                pSrcBox ? (int)pSrcBox->bottom : (int)src_resource->height0,
                (unsigned)dst_resource->format, (unsigned)src_resource->format,
                (unsigned)src_resource->usage);
   struct pipe_box src_box;
   if (pSrcBox) {
      src_box.x = pSrcBox->left;
      src_box.y = pSrcBox->top;
      src_box.z = pSrcBox->front + src_layer;
      src_box.width  = pSrcBox->right  - pSrcBox->left;
      src_box.height = pSrcBox->bottom - pSrcBox->top;
      src_box.depth  = pSrcBox->back   - pSrcBox->front;
   } else {
      src_box.x = 0;
      src_box.y = 0;
      src_box.z = 0 + src_layer;
      src_box.width  = u_minify(src_resource->width0,  src_level);
      src_box.height = u_minify(src_resource->height0, src_level);
      src_box.depth  = u_minify(src_resource->depth0,  src_level);
   }

   if (areResourcesCompatible(src_resource, dst_resource)) {
      pipe->resource_copy_region(pipe,
                                 dst_resource, dst_level,
                                 DstX, DstY, DstZ + dst_layer,
                                 src_resource, src_level,
                                 &src_box);
   } else {
      util_resource_copy_region(pipe,
                                dst_resource, dst_level,
                                DstX, DstY, DstZ + dst_layer,
                                src_resource, src_level,
                                &src_box);
   }

   SunxiWddmWroteByCopy(pDevice, pDstResource);
}


#if SUPPORT_D3D11
/*
 * ResourceCopyRegion of the D3D11.1 DDI (pfnResourceCopyRegion and
 * pfnResourceConvertRegion). CopyFlags (D3D11_1DDI_COPY_NO_OVERWRITE /
 * _DISCARD) only promise what the destination may lose or that it is not
 * in use: a full copy honours both. The D3D11.1 DDI also allows source and
 * destination to be the same subresource with overlapping boxes
 * (CopySubresourceRegion1); pipe_context::resource_copy_region does not, so
 * such a copy goes through a temporary resource.
 */
void APIENTRY
ResourceCopyRegion11_1(D3D10DDI_HDEVICE hDevice,
                       D3D10DDI_HRESOURCE hDstResource,
                       UINT DstSubResource,
                       UINT DstX,
                       UINT DstY,
                       UINT DstZ,
                       D3D10DDI_HRESOURCE hSrcResource,
                       UINT SrcSubResource,
                       const D3D10_DDI_BOX *pSrcBox,
                       UINT CopyFlags)
{
   LOG_ENTRYPOINT();

   Resource *pDstResource = CastResource(hDstResource);
   Resource *pSrcResource = CastResource(hSrcResource);
   if (pDstResource != pSrcResource || DstSubResource != SrcSubResource ||
       !pDstResource || !pDstResource->resource) {
      ResourceCopyRegion(hDevice, hDstResource, DstSubResource, DstX, DstY, DstZ,
                         hSrcResource, SrcSubResource, pSrcBox);
      return;
   }

   struct pipe_resource *res = pDstResource->resource;
   const unsigned level = SrcSubResource % (res->last_level + 1);
   const unsigned layer = SrcSubResource / (res->last_level + 1);
   struct pipe_box src_box;
   if (pSrcBox) {
      src_box.x = pSrcBox->left;
      src_box.y = pSrcBox->top;
      src_box.z = pSrcBox->front + layer;
      src_box.width  = pSrcBox->right  - pSrcBox->left;
      src_box.height = pSrcBox->bottom - pSrcBox->top;
      src_box.depth  = pSrcBox->back   - pSrcBox->front;
   } else {
      src_box.x = 0;
      src_box.y = 0;
      src_box.z = layer;
      src_box.width  = u_minify(res->width0,  level);
      src_box.height = u_minify(res->height0, level);
      src_box.depth  = u_minify(res->depth0,  level);
   }
   struct pipe_box dst_box;
   u_box_3d(DstX, DstY, DstZ + layer, src_box.width, src_box.height, src_box.depth, &dst_box);
   if (src_box.width <= 0 || src_box.height <= 0 || src_box.depth <= 0 ||
       !u_box_test_intersection_3d(&src_box, &dst_box)) {
      ResourceCopyRegion(hDevice, hDstResource, DstSubResource, DstX, DstY, DstZ,
                         hSrcResource, SrcSubResource, pSrcBox);
      return;
   }

   SunxiFrameTimer frameTimer(SUNXI_FT_COPY);
   Device *pDevice = CastDevice(hDevice);
   if (!CheckPredicate(pDevice)) {
      return;
   }
   if (SunxiDeviceLost(pDevice)) {
      SunxiReportDeviceLost(pDevice);
      return;
   }
   /* As in ResourceCopyRegion: a surface opened from another process is
    * read at its latest contents. */
   if (pDevice->has_wddm_context && pSrcResource->wddm_opened && pSrcResource->hAllocation) {
      SunxiWddmSyncResourceFromAlloc(pDevice, pSrcResource);
      res = pSrcResource->resource;
      if (!res) {
         return;
      }
   }
   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_screen *screen = pipe->screen;

   /* The temporary holds one layer (or the box's slices of a 3D texture). */
   struct pipe_resource templat;
   memset(&templat, 0, sizeof templat);
   switch (res->target) {
   case PIPE_BUFFER:
      templat.target = PIPE_BUFFER;
      break;
   case PIPE_TEXTURE_1D:
   case PIPE_TEXTURE_1D_ARRAY:
      templat.target = PIPE_TEXTURE_1D;
      break;
   case PIPE_TEXTURE_3D:
      templat.target = PIPE_TEXTURE_3D;
      break;
   default:
      templat.target = PIPE_TEXTURE_2D;
      break;
   }
   templat.format = res->format;
   templat.width0 = src_box.width;
   templat.height0 = templat.target == PIPE_TEXTURE_1D || templat.target == PIPE_BUFFER ? 1 : src_box.height;
   templat.depth0 = templat.target == PIPE_TEXTURE_3D ? src_box.depth : 1;
   templat.array_size = 1;
   templat.nr_samples = res->nr_samples;
   templat.nr_storage_samples = res->nr_storage_samples;
   templat.usage = PIPE_USAGE_DEFAULT;
   if (templat.target != PIPE_BUFFER) {
      /* A GPU copy into the temporary needs an image it can render to
       * (see CreateResource). */
      const unsigned bind = util_format_is_depth_or_stencil(res->format) ? PIPE_BIND_DEPTH_STENCIL
                                                                          : PIPE_BIND_RENDER_TARGET;
      if (screen->is_format_supported(screen, templat.format, templat.target, templat.nr_samples,
                                      templat.nr_storage_samples, bind))
         templat.bind = bind;
   }
   struct pipe_resource *tmp = screen->resource_create(screen, &templat);
   if (!tmp) {
      SetError(hDevice, E_OUTOFMEMORY);
      return;
   }

   SunxiDrawLog("CopyRegion1 overlap res=%p sub=%u (%u,%u,%u) box=%d,%d,%d %dx%dx%d flags=0x%x\n",
                (void *)res, SrcSubResource, DstX, DstY, DstZ, src_box.x, src_box.y, src_box.z,
                src_box.width, src_box.height, src_box.depth, CopyFlags);
   pipe->resource_copy_region(pipe, tmp, 0, 0, 0, 0, res, level, &src_box);
   struct pipe_box tmp_box;
   u_box_3d(0, 0, 0, src_box.width, src_box.height, src_box.depth, &tmp_box);
   if (templat.target != PIPE_TEXTURE_3D)
      tmp_box.depth = 1;
   if (templat.target == PIPE_BUFFER || templat.target == PIPE_TEXTURE_1D)
      tmp_box.height = 1;
   pipe->resource_copy_region(pipe, res, level, DstX, DstY, DstZ + layer, tmp, 0, &tmp_box);
   pipe_resource_reference(&tmp, NULL);

   SunxiWddmWroteByCopy(pDevice, pDstResource);
}
#endif


/*
 * ----------------------------------------------------------------------
 *
 * ResourceResolveSubResource --
 *
 *    The ResourceResolveSubResource function resolves
 *    multiple samples to one pixel.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
ResourceResolveSubResource(D3D10DDI_HDEVICE hDevice,        // IN
                           D3D10DDI_HRESOURCE hDstResource, // IN
                           UINT DstSubResource,             // IN
                           D3D10DDI_HRESOURCE hSrcResource, // IN
                           UINT SrcSubResource,             // IN
                           DXGI_FORMAT ResolveFormat)       // IN
{
   LOG_ENTRYPOINT();

   Device *pDevice = CastDevice(hDevice);
   if (!CheckPredicate(pDevice)) {
      return;
   }

   struct pipe_context *pipe = pDevice->pipe;
   Resource *pDst = CastResource(hDstResource);
   Resource *pSrc = CastResource(hSrcResource);
   struct pipe_resource *dst = pDst->resource;
   struct pipe_resource *src = pSrc->resource;
   if (!dst || !src) {
      return;
   }

   const unsigned dstLevel = DstSubResource % (dst->last_level + 1);
   const unsigned dstLayer = DstSubResource / (dst->last_level + 1);
   const unsigned srcLevel = SrcSubResource % (src->last_level + 1);
   const unsigned srcLayer = SrcSubResource / (src->last_level + 1);
   enum pipe_format format = FormatTranslate(ResolveFormat, false);
   if (format == PIPE_FORMAT_NONE) {
      format = dst->format;
   }

   /* Average the samples of the multisampled source into the destination. */
   struct pipe_blit_info info;
   memset(&info, 0, sizeof info);
   info.src.resource = src;
   info.src.level = srcLevel;
   info.src.format = format;
   info.src.box.x = 0;
   info.src.box.y = 0;
   info.src.box.z = srcLayer;
   info.src.box.width = u_minify(src->width0, srcLevel);
   info.src.box.height = u_minify(src->height0, srcLevel);
   info.src.box.depth = 1;
   info.dst.resource = dst;
   info.dst.level = dstLevel;
   info.dst.format = format;
   info.dst.box.x = 0;
   info.dst.box.y = 0;
   info.dst.box.z = dstLayer;
   info.dst.box.width = u_minify(dst->width0, dstLevel);
   info.dst.box.height = u_minify(dst->height0, dstLevel);
   info.dst.box.depth = 1;
   info.mask = util_format_is_depth_or_stencil(format) ? PIPE_MASK_ZS : PIPE_MASK_RGBA;
   info.filter = PIPE_TEX_FILTER_NEAREST;
   pipe->blit(pipe, &info);

   SunxiWddmSyncResourceToAlloc(pDevice, pDst);
}


/*
 * ----------------------------------------------------------------------
 *
 * ResourceIsStagingBusy --
 *
 *    The ResourceIsStagingBusy function determines whether a
 *    resource is currently being used by the graphics pipeline.
 *
 * ----------------------------------------------------------------------
 */

BOOL APIENTRY
ResourceIsStagingBusy(D3D10DDI_HDEVICE hDevice,       // IN
                      D3D10DDI_HRESOURCE hResource)   // IN
{
   LOG_ENTRYPOINT();

   /* ignore */

   return false;
}


/*
 * ----------------------------------------------------------------------
 *
 * ResourceReadAfterWriteHazard --
 *
 *    The ResourceReadAfterWriteHazard function informs the user-mode
 *    display driver that the specified resource was used as an output
 *    from the graphics processing unit (GPU) and that the resource
 *    will be used as an input to the GPU.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
ResourceReadAfterWriteHazard(D3D10DDI_HDEVICE hDevice,      // IN
                             D3D10DDI_HRESOURCE hResource)  // IN
{
   LOG_ENTRYPOINT();

   /* Not actually necessary */
}


/*
 * A texture that is a render target and a shader resource gets storage made
 * for the GPU to render into: compressed where the driver can (PowerVR: frame
 * buffer compression), in an order of texels the CPU cannot write in place.
 * An UpdateSubresource of such a texture goes through a temporary image and
 * GPU copies in and out of it: 15 ms for 1820x980 texels on the A733, of
 * which the copy from the application's memory is 3. DWM takes the surface
 * of every blt-model window that way, each frame.
 *
 * The second large update moves the texture into an image made for being
 * written by the CPU and sampled (PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY:
 * rows of texels, not compressed), which the update then maps directly. It
 * stays a render target. Its views follow (SunxiResourceReplaceImage).
 * C:\ProgramData\sunxi\uploadkeep turns this off, to compare.
 */
static void
SunxiUploadTarget(Device *pDevice, Resource *pResource, unsigned level, const struct pipe_box *box)
{
   struct pipe_resource *old = pResource->resource;
   const unsigned target_bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   if (!old || old->target != PIPE_TEXTURE_2D || old->last_level || old->array_size > 1 ||
       old->nr_samples > 1 || old->nr_storage_samples > 1 || old->bind != target_bind ||
       (old->flags & PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY) ||
       util_format_get_blocksize(old->format) != 4 || util_format_is_depth_or_stencil(old->format) ||
       util_format_is_compressed(old->format) ||
       (uint64_t)box->width * box->height < 256u * 256u ||
       pResource->wddm_primary || pResource->wddm_shared || pResource->wddm_opened ||
       pResource->wddm_present || pResource->sunxi_alias || pResource->sunxi_alias_registered ||
       pResource->share_token || pResource->scanout_key || pResource->scanout_swap) {
      return;
   }
   if (pResource->sunxi_big_uploads >= 2) {
      return;   /* tried at the second one */
   }
   if (++pResource->sunxi_big_uploads < 2) {
      return;   /* one upload is how a texture gets its first contents */
   }
   static volatile LONG s_keep = -1;
   if (s_keep < 0) {
      InterlockedExchange(&s_keep,
         GetFileAttributesA("C:\\ProgramData\\sunxi\\uploadkeep") != INVALID_FILE_ATTRIBUTES ? 1 : 0);
   }
   if (s_keep || SunxiDeviceLost(pDevice)) {
      return;
   }

   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_screen *screen = pipe->screen;
   struct pipe_resource templat = *old;
   templat.next = NULL;
   templat.screen = screen;
   templat.flags |= PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY;
   struct pipe_resource *image = screen->resource_create(screen, &templat);
   static volatile LONG s_lines;
   const bool whole = !box->x && !box->y && (unsigned)box->width == old->width0 &&
                      (unsigned)box->height == old->height0;
   if (image && !whole) {
      /* The texels outside the box stay what they are. */
      struct pipe_box all;
      u_box_2d(0, 0, old->width0, old->height0, &all);
      pipe->resource_copy_region(pipe, image, 0, 0, 0, 0, old, 0, &all);
   }
   const bool moved = image && SunxiResourceReplaceImage(pDevice, pResource, image);
   if (image && !moved) {
      pipe_resource_reference(&image, NULL);
   }
   if (InterlockedIncrement(&s_lines) <= 16) {
      sunxi_trace_printf("UPTIME pid=%lu texture %ux%u %s after its second large update "
                         "(level %u box %d,%d %dx%d): %s\n",
                         GetCurrentProcessId(), templat.width0, templat.height0,
                         util_format_short_name(templat.format), level,
                         box->x, box->y, box->width, box->height,
                         moved ? (whole ? "moved to an image for CPU uploads"
                                        : "moved to an image for CPU uploads, contents copied")
                               : image ? "stays (mapped)" : "stays (no image)");
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * ResourceUpdateSubResourceUP --
 *
 *    The ResourceUpdateSubresourceUP function updates a
 *    destination subresource region from a source
 *    system memory region.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
ResourceUpdateSubResourceUP(D3D10DDI_HDEVICE hDevice,                // IN
                            D3D10DDI_HRESOURCE hDstResource,         // IN
                            UINT DstSubResource,                     // IN
                            __in_opt const D3D10_DDI_BOX *pDstBox,   // IN
                            __in const void *pSysMemUP,              // IN
                            UINT RowPitch,                           // IN
                            UINT DepthPitch)                         // IN
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_UPDATE);

   Device *pDevice = CastDevice(hDevice);
   if (!CheckPredicate(pDevice)) {
      return;
   }

   struct pipe_context *pipe = pDevice->pipe;
   Resource *pDstResource = CastResource(hDstResource);
   struct pipe_resource *dst_resource = pDstResource->resource;

   unsigned level;
   struct pipe_box box;

   if (pDstBox) {
      UINT DstMipLevels = dst_resource->last_level + 1;
      level = DstSubResource % DstMipLevels;
      unsigned dst_layer = DstSubResource / DstMipLevels;
      box.x = pDstBox->left;
      box.y = pDstBox->top;
      box.z = pDstBox->front + dst_layer;
      box.width  = pDstBox->right  - pDstBox->left;
      box.height = pDstBox->bottom - pDstBox->top;
      box.depth  = pDstBox->back   - pDstBox->front;
   } else {
      subResourceBox(dst_resource, DstSubResource, &level, &box);
   }

   if (!pDstResource->buffer) {
      SunxiUploadTarget(pDevice, pDstResource, level, &box);
      dst_resource = pDstResource->resource;
   }

   struct pipe_transfer *transfer;
   SunxiDrawLog("UpdateSubresourceUP res=%p buf=%u size=%u x=%d w=%d\n",
                (void *)dst_resource, pDstResource->buffer ? 1u : 0u,
                dst_resource->width0, box.x, box.width);
   /* Where a large texture update spends its time (DWM takes a blt-model
    * window's surface with one of these each frame): UPTIME lines. */
   const bool timed = !pDstResource->buffer &&
                      (uint64_t)box.width * box.height * box.depth >= 256u * 256u;
   LONG64 at[4] = { timed ? SunxiTicks() : 0, 0, 0, 0 };
   void *map;
   if (pDstResource->buffer) {
      map = pipe->buffer_map(pipe,
                              dst_resource,
                              level,
                              PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE,
                              &box,
                              &transfer);
   } else {
      map = pipe->texture_map(pipe,
                              dst_resource,
                              level,
                              PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE,
                              &box,
                              &transfer);
   }
   assert(map);
   if (map) {
      if (timed)
         at[1] = SunxiTicks();
      for (int z = 0; z < box.depth; ++z) {
         uint8_t *dst = (uint8_t*)map + z*transfer->layer_stride;
         const uint8_t *src = (const uint8_t*)pSysMemUP + z*DepthPitch;
         util_copy_rect(dst,
                        dst_resource->format,
                        transfer->stride,
                        0, 0, box.width, box.height,
                        src,
                        RowPitch,
                        0, 0);
      }
      if (timed)
         at[2] = SunxiTicks();
      if (pDstResource->buffer) {
         pipe_buffer_unmap(pipe, transfer);
      } else {
         pipe_texture_unmap(pipe, transfer);
      }
      if (timed) {
         static struct SunxiShareTimes s_updTimes;
         static const char *const names[3] = { "map", "copy", "unmap" };
         static volatile LONG s_updLines;
         at[3] = SunxiTicks();
         const uint64_t bytes = (uint64_t)box.width * box.height * box.depth *
                                util_format_get_blocksize(dst_resource->format);
         SunxiShareTimesAdd(&s_updTimes, "update", names, bytes, at);
         /* What the last of them wrote into, next to the first lines and then now and again. */
         const LONG n = InterlockedIncrement(&s_updLines);
         if (n <= 4 || !(n & 63))
            sunxi_trace_printf("UPTIME pid=%lu n=%ld into %s %ux%u target=%u bind=0x%x usage=%u samples=%u levels=%u "
                               "box %d,%d %dx%d pitch=%u src=%p\n",
                               GetCurrentProcessId(), n, util_format_name(dst_resource->format),
                               dst_resource->width0, dst_resource->height0, (unsigned)dst_resource->target,
                               dst_resource->bind, (unsigned)dst_resource->usage,
                               (unsigned)dst_resource->nr_samples, dst_resource->last_level + 1u,
                               box.x, box.y, box.width, box.height, RowPitch, pSysMemUP);
      }
   }

   SunxiWddmSyncResourceToAlloc(pDevice, pDstResource);
}



/*
 * DXGI RotateResourceIdentities: resource i takes the identity of resource
 * i + 1, the last one that of resource 0. _RotateResourceIdentities moves the
 * pixels that way by copying; the WDDM allocation behind each resource must
 * move with them, because DXGKRNL rotates its view of which allocation backs
 * which buffer. Without this every Present synced into one allocation while
 * the presentation target (the RDP IddCx swap chain) cycled through all of
 * them, and two frames in three came out black.
 */
struct SunxiWddmIdentity {
   D3DKMT_HANDLE hKMResource;
   D3DKMT_HANDLE hAllocation;
   UINT wddm_pitch;
   UINT wddm_width;
   UINT wddm_height;
   bool wddm_primary;
   bool wddm_shared;
   bool wddm_opened;
   unsigned wddm_refresh_serial;
   uint64_t share_token;
   unsigned share_generation;
   uint64_t scanout_key;
   bool scanout_direct;
   bool wddm_dirty;
};

static void
SunxiWddmGetIdentity(const struct Resource *r, struct SunxiWddmIdentity *id)
{
   id->hKMResource = r->hKMResource;
   id->hAllocation = r->hAllocation;
   id->wddm_pitch = r->wddm_pitch;
   id->wddm_width = r->wddm_width;
   id->wddm_height = r->wddm_height;
   id->wddm_primary = r->wddm_primary;
   id->wddm_shared = r->wddm_shared;
   id->wddm_opened = r->wddm_opened;
   id->wddm_refresh_serial = r->wddm_refresh_serial;
   id->share_token = r->share_token;
   id->scanout_key = r->scanout_key;
   id->scanout_direct = r->scanout_direct;
   id->share_generation = r->share_generation;
   id->wddm_dirty = r->wddm_dirty;
}

static void
SunxiWddmSetIdentity(struct Resource *r, const struct SunxiWddmIdentity *id)
{
   r->hKMResource = id->hKMResource;
   r->hAllocation = id->hAllocation;
   r->wddm_pitch = id->wddm_pitch;
   r->wddm_width = id->wddm_width;
   r->wddm_height = id->wddm_height;
   r->wddm_primary = id->wddm_primary;
   r->wddm_shared = id->wddm_shared;
   r->wddm_opened = id->wddm_opened;
   r->wddm_refresh_serial = id->wddm_refresh_serial;
   r->share_token = id->share_token;
   r->scanout_key = id->scanout_key;
   r->scanout_direct = id->scanout_direct;
   r->share_generation = id->share_generation;
   r->wddm_dirty = id->wddm_dirty;
}

void
SunxiWddmRotateIdentities(struct Resource *const *resources, unsigned count)
{
   if (count < 2 || !resources[0]) {
      return;
   }
   struct SunxiWddmIdentity first;
   SunxiWddmGetIdentity(resources[0], &first);
   for (unsigned i = 0; i + 1 < count; ++i) {
      struct SunxiWddmIdentity next;
      SunxiWddmGetIdentity(resources[i + 1], &next);
      SunxiWddmSetIdentity(resources[i], &next);
   }
   SunxiWddmSetIdentity(resources[count - 1], &first);

   /* Tokens moved to other pipe_resources: keep same-process opens right. */
   for (unsigned i = 0; i < count; ++i) {
      struct Resource *r = resources[i];
      if (r && r->share_token && !r->sunxi_alias) {
         SunxiAliasSet(r->share_token, r->resource);
         r->sunxi_alias_registered = true;
      }
   }

   static volatile LONG s_diag;
   if (InterlockedIncrement(&s_diag) <= 8) {
      DebugPrintf("SUNXI_UMD[pid=%lu]: RotateResourceIdentities n=%u alloc0=0x%x token0=0x%llx\n",
                  GetCurrentProcessId(), count, resources[0]->hAllocation,
                  (unsigned long long)resources[0]->share_token);
   }
}
