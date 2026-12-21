/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <limits.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <vulkan/vulkan.h>

#include "pvr_wddm.h"
#include "util/macros.h"
#include "util/os_time.h"
#include <inttypes.h>
#include "util/log.h"
#include "vk_log.h"
#include "vk_sync.h"

#define PVR_WDDM_SHARED_SYNC_MAGIC 0x53585359u /* 'SXSY' */

static struct pvr_wddm_winsys *pvr_wddm_sync_get_ws(struct vk_sync *sync)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   if (wsync->ws)
      return wsync->ws;
   if (sync->type && sync->type != &pvr_wddm_sync_type) {
      struct pvr_winsys *base =
         container_of(sync->type, struct pvr_winsys, syncobj_type);
      wsync->ws = to_pvr_wddm_winsys(base);
   }
   return wsync->ws;
}

static void pvr_wddm_sync_release_shared(struct pvr_wddm_sync *wsync)
{
#ifdef _WIN32
   if (wsync->shared) {
      UnmapViewOfFile(wsync->shared);
      wsync->shared = NULL;
   }
   if (wsync->shmem_handle) {
      CloseHandle((HANDLE)wsync->shmem_handle);
      wsync->shmem_handle = NULL;
   }
#else
   wsync->shared = NULL;
   wsync->shmem_handle = NULL;
#endif
}

void pvr_wddm_note_completed(struct pvr_wddm_winsys *ws, uint64_t completed)
{
   if (!ws || !completed || (completed & SUNXI_VIDSCH_FENCE_TAG))
      return;
   uint64_t cur = __atomic_load_n(&ws->last_completed_fence, __ATOMIC_RELAXED);
   while (completed > cur &&
          !__atomic_compare_exchange_n(&ws->last_completed_fence, &cur, completed,
                                       true, __ATOMIC_RELEASE, __ATOMIC_RELAXED))
      ;
}

uint64_t pvr_wddm_get_completed(struct pvr_wddm_winsys *ws)
{
   return ws ? __atomic_load_n(&ws->last_completed_fence, __ATOMIC_ACQUIRE) : 0ULL;
}

static VkResult pvr_wddm_sync_init(struct vk_device *device,
                                   struct vk_sync *sync,
                                   uint64_t initial_value)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   wsync->ws = NULL;
   wsync->shmem_handle = NULL;
   wsync->shared = NULL;
   (void)pvr_wddm_sync_get_ws(sync);
   wsync->signaled = (initial_value != 0u);
   wsync->fence_count = 0u;
   return VK_SUCCESS;
}

void pvr_wddm_sync_finish(struct vk_device *device, struct vk_sync *sync)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   pvr_wddm_sync_release_shared(wsync);
   wsync->ws = NULL;
   wsync->fence_count = 0u;
   wsync->signaled = false;
}

void pvr_wddm_sync_set_fences(struct vk_sync *sync,
                              struct pvr_wddm_winsys *ws,
                              const uint64_t *fences,
                              uint32_t count)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   const uint64_t completed = pvr_wddm_get_completed(ws);
   uint32_t n = 0u;
   uint64_t max_f = 0ULL;

   for (uint32_t i = 0; i < count && n < PVR_WDDM_SYNC_MAX_FENCES; i++) {
      const uint64_t f = fences[i];
      if (!f || f <= completed)
         continue;
      if (f > max_f)
         max_f = f;
      bool dup = false;
      for (uint32_t j = 0; j < n; j++) {
         if (wsync->fences[j] == f) {
            dup = true;
            break;
         }
      }
      if (!dup)
         wsync->fences[n++] = f;
   }

   wsync->ws = ws;
   wsync->fence_count = n;
   wsync->signaled = (n == 0u);

   if (wsync->shared) {
      uint64_t raw_max = 0ULL;
      for (uint32_t i = 0; i < n; i++) {
         const uint64_t f = wsync->fences[i];
         if (f & SUNXI_VIDSCH_FENCE_TAG) {
            if (ws && ws->adapter) {
               uint64_t done = 0ULL;
               (void)SunxiWddmFenceWait(ws->adapter, f, 5000u, &done);
            }
         } else if (f > raw_max) {
            raw_max = f;
         }
      }
      if (!raw_max && n > 0u) {
         wsync->fence_count = 0u;
         wsync->signaled = true;
      }
      __atomic_store_n(&wsync->shared->fence_seq, raw_max, __ATOMIC_RELAXED);
      __atomic_store_n(&wsync->shared->state, raw_max ? 2u : 1u, __ATOMIC_RELEASE);
   }
}

void pvr_wddm_sync_set_fence(struct vk_sync *sync,
                             struct pvr_wddm_winsys *ws,
                             uint64_t fence_seq)
{
   pvr_wddm_sync_set_fences(sync, ws, &fence_seq, fence_seq ? 1u : 0u);
}

bool pvr_wddm_sync_collect_fences(struct vk_sync *sync,
                                  struct pvr_wddm_winsys *ws,
                                  uint64_t *out,
                                  uint32_t *count,
                                  uint32_t cap,
                                  uint64_t *max_out)
{
   if (!sync || !pvr_sync_type_is_wddm_sync(sync->type))
      return true;
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   const uint64_t completed = pvr_wddm_get_completed(ws ? ws : pvr_wddm_sync_get_ws(sync));
   if (wsync->shared) {
      const uint32_t st = __atomic_load_n(&wsync->shared->state, __ATOMIC_ACQUIRE);
      if (st != 2u)
         return true;
      const uint64_t f = __atomic_load_n(&wsync->shared->fence_seq, __ATOMIC_RELAXED);
      if (!f || f <= completed)
         return true;
      if (max_out && f > *max_out)
         *max_out = f;
      for (uint32_t j = 0; j < *count; j++) {
         if (out[j] == f)
            return true;
      }
      if (*count < cap) {
         out[(*count)++] = f;
         return true;
      }
      return false;
   }
   if (wsync->signaled || wsync->fence_count == 0u)
      return true;

   bool ok = true;
   for (uint32_t i = 0; i < wsync->fence_count; i++) {
      const uint64_t f = wsync->fences[i];
      if (!f || f <= completed)
         continue;
      if (max_out && f > *max_out)
         *max_out = f;
      bool dup = false;
      for (uint32_t j = 0; j < *count; j++) {
         if (out[j] == f) {
            dup = true;
            break;
         }
      }
      if (dup)
         continue;
      if (*count < cap) {
         out[(*count)++] = f;
      } else {
         ok = false;
      }
   }
   return ok;
}

uint64_t pvr_wddm_sync_get_wait_fence(struct vk_sync *sync)
{
   if (!sync || !pvr_sync_type_is_wddm_sync(sync->type))
      return 0ULL;
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   if (wsync->shared) {
      const uint32_t st = __atomic_load_n(&wsync->shared->state, __ATOMIC_ACQUIRE);
      if (st == 2u)
         return __atomic_load_n(&wsync->shared->fence_seq, __ATOMIC_RELAXED);
      return 0ULL;
   }
   if (wsync->signaled || wsync->fence_count == 0u)
      return 0ULL;
   uint64_t max_f = 0ULL;
   for (uint32_t i = 0; i < wsync->fence_count; i++) {
      if (wsync->fences[i] > max_f)
         max_f = wsync->fences[i];
   }
   return max_f;
}

static VkResult pvr_wddm_sync_signal(struct vk_device *device,
                                     struct vk_sync *sync,
                                     UNUSED uint64_t value)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   wsync->fence_count = 0u;
   wsync->signaled = true;
   if (wsync->shared) {
      __atomic_store_n(&wsync->shared->fence_seq, 0ULL, __ATOMIC_RELAXED);
      __atomic_store_n(&wsync->shared->state, 1u, __ATOMIC_RELEASE);
   }
   return VK_SUCCESS;
}

static VkResult pvr_wddm_sync_reset(struct vk_device *device,
                                    struct vk_sync *sync)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   wsync->fence_count = 0u;
   wsync->signaled = false;
   if (wsync->shared) {
      __atomic_store_n(&wsync->shared->fence_seq, 0ULL, __ATOMIC_RELAXED);
      __atomic_store_n(&wsync->shared->state, 0u, __ATOMIC_RELEASE);
   }
   return VK_SUCCESS;
}

static uint32_t pvr_wddm_rel_timeout_ms(uint64_t abs_timeout_ns)
{
   if (abs_timeout_ns >= INT64_MAX)
      return 30000u; /* bounded slice; caller loops if needed */

   uint64_t now_ns = (uint64_t)os_time_get_nano();
   if (abs_timeout_ns <= now_ns)
      return 0u;

   uint64_t diff_ms = (abs_timeout_ns - now_ns + 999999ULL) / 1000000ULL;
   return (diff_ms > 30000ULL) ? 30000u : (uint32_t)diff_ms;
}

static VkResult pvr_wddm_sync_poll_one(struct vk_sync *sync,
                                       uint64_t abs_timeout_ns)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   struct pvr_wddm_winsys *ws = pvr_wddm_sync_get_ws(sync);
   uint64_t max_fence = 0ULL;

   if (wsync->shared) {
      const uint32_t st = __atomic_load_n(&wsync->shared->state, __ATOMIC_ACQUIRE);
      if (st == 1u)
         return VK_SUCCESS;
      if (st == 0u)
         return VK_TIMEOUT;
      max_fence = __atomic_load_n(&wsync->shared->fence_seq, __ATOMIC_RELAXED);
      if (!max_fence || !ws)
         return VK_SUCCESS;
   } else {
      if (wsync->signaled)
         return VK_SUCCESS;
      if (!ws || wsync->fence_count == 0u)
         return VK_TIMEOUT;
      /* Wait on every tracked fence (may span multiple WDDM VidSch nodes). */
      for (uint32_t i = 0; i < wsync->fence_count; i++) {
         const uint64_t f = wsync->fences[i];
         if (!f)
            continue;
         if (!(f & SUNXI_VIDSCH_FENCE_TAG) && f <= pvr_wddm_get_completed(ws))
            continue;
         uint64_t completed = 0ULL;
         uint32_t ms = pvr_wddm_rel_timeout_ms(abs_timeout_ns);
         int32_t st = SunxiWddmFenceWait(ws->adapter, f, ms, &completed);
         pvr_wddm_note_completed(ws, completed);
         if (st == (int32_t)0xC00000B5u) /* STATUS_IO_TIMEOUT */
            return VK_TIMEOUT;
         if (st != 0) {
            mesa_loge("pvr-wddm: fence wait failed seq=%" PRIu64 " completed=%" PRIu64 " NTSTATUS 0x%08x -> DEVICE_LOST",
                      f, completed, (uint32_t)st);
            return vk_errorf(NULL,
                             VK_ERROR_DEVICE_LOST,
                             "WDDM fence wait failed (NTSTATUS 0x%08x)",
                             (uint32_t)st);
         }
      }
      wsync->signaled = true;
      wsync->fence_count = 0u;
      return VK_SUCCESS;
   }

   if (max_fence == 0ULL ||
       (!(max_fence & SUNXI_VIDSCH_FENCE_TAG) && max_fence <= pvr_wddm_get_completed(ws))) {
      wsync->signaled = true;
      wsync->fence_count = 0u;
      if (wsync->shared)
         __atomic_store_n(&wsync->shared->state, 1u, __ATOMIC_RELEASE);
      return VK_SUCCESS;
   }

   uint64_t completed = 0ULL;
   uint32_t ms = pvr_wddm_rel_timeout_ms(abs_timeout_ns);
   int32_t st = SunxiWddmFenceWait(ws->adapter,
                                   max_fence,
                                   ms,
                                   &completed);
   pvr_wddm_note_completed(ws, completed);
   if (st == 0) {
      wsync->signaled = true;
      wsync->fence_count = 0u;
      if (wsync->shared)
         __atomic_store_n(&wsync->shared->state, 1u, __ATOMIC_RELEASE);
      return VK_SUCCESS;
   }
   if (st == (int32_t)0xC00000B5u) /* STATUS_IO_TIMEOUT */
      return VK_TIMEOUT;

   mesa_loge("pvr-wddm: fence wait failed seq=%" PRIu64 " completed=%" PRIu64 " NTSTATUS 0x%08x -> DEVICE_LOST",
             max_fence, completed, (uint32_t)st);
   return vk_errorf(NULL,
                    VK_ERROR_DEVICE_LOST,
                    "WDDM fence wait failed (NTSTATUS 0x%08x)",
                    (uint32_t)st);
}

static VkResult pvr_wddm_sync_wait_many(struct vk_device *device,
                                        uint32_t wait_count,
                                        const struct vk_sync_wait *waits,
                                        enum vk_sync_wait_flags wait_flags,
                                        uint64_t abs_timeout_ns)
{
   bool wait_any = !!(wait_flags & VK_SYNC_WAIT_ANY);

   while (true) {
      bool have_unsignaled = false;

      for (uint32_t i = 0; i < wait_count; i++) {
         VkResult res = pvr_wddm_sync_poll_one(
            waits[i].sync, wait_any ? 0ULL : abs_timeout_ns);
         if (res != VK_TIMEOUT && (wait_any || res != VK_SUCCESS))
            return res;
         if (res == VK_TIMEOUT)
            have_unsignaled = true;
      }

      if (!have_unsignaled)
         return VK_SUCCESS;

      if ((uint64_t)os_time_get_nano() >= abs_timeout_ns)
         return VK_TIMEOUT;

      sched_yield();
   }
}

static VkResult pvr_wddm_sync_move(struct vk_device *device,
                                   struct vk_sync *dst,
                                   struct vk_sync *src)
{
   struct pvr_wddm_sync *wdst = to_wddm_sync(dst);
   struct pvr_wddm_sync *wsrc = to_wddm_sync(src);

   pvr_wddm_sync_release_shared(wdst);
   wdst->ws = wsrc->ws;
   wdst->fence_count = wsrc->fence_count;
   for (uint32_t i = 0; i < wsrc->fence_count; i++)
      wdst->fences[i] = wsrc->fences[i];
   wdst->signaled = wsrc->signaled;
   wdst->shmem_handle = wsrc->shmem_handle;
   wdst->shared = wsrc->shared;

   wsrc->fence_count = 0u;
   wsrc->signaled = false;
   wsrc->shmem_handle = NULL;
   wsrc->shared = NULL;
   return VK_SUCCESS;
}

#ifdef _WIN32
static VkResult pvr_wddm_sync_export_win32_handle(struct vk_device *device,
                                                  struct vk_sync *sync,
                                                  void **handle_out)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   if (!wsync->shmem_handle) {
      HANDLE hMap = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE,
                                       0, sizeof(struct pvr_wddm_shared_sync), NULL);
      if (!hMap)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      struct pvr_wddm_shared_sync *view =
         (struct pvr_wddm_shared_sync *)MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0,
                                                      sizeof(struct pvr_wddm_shared_sync));
      if (!view) {
         CloseHandle(hMap);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      uint64_t max_f = 0ULL;
      struct pvr_wddm_winsys *ws = pvr_wddm_sync_get_ws(sync);
      for (uint32_t i = 0; i < wsync->fence_count; i++) {
         const uint64_t f = wsync->fences[i];
         if (f & SUNXI_VIDSCH_FENCE_TAG) {
            if (ws && ws->adapter) {
               uint64_t completed = 0ULL;
               (void)SunxiWddmFenceWait(ws->adapter, f, 5000u, &completed);
            }
            continue;
         }
         if (f > max_f)
            max_f = f;
      }
      if (!max_f && wsync->fence_count > 0u) {
         wsync->fence_count = 0u;
         wsync->signaled = true;
      }
      view->magic = PVR_WDDM_SHARED_SYNC_MAGIC;
      view->fence_seq = wsync->signaled ? 0ULL : max_f;
      __atomic_store_n(&view->state,
                       wsync->signaled ? 1u : (max_f ? 2u : 0u),
                       __ATOMIC_RELEASE);
      wsync->shmem_handle = hMap;
      wsync->shared = view;
   }

   HANDLE dup = NULL;
   if (!DuplicateHandle(GetCurrentProcess(), (HANDLE)wsync->shmem_handle,
                        GetCurrentProcess(), &dup, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   *handle_out = dup;
   return VK_SUCCESS;
}

static VkResult pvr_wddm_sync_import_win32_handle(struct vk_device *device,
                                                  struct vk_sync *sync,
                                                  void *handle,
                                                  const wchar_t *name)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   HANDLE hMap = NULL;
   if (handle) {
      if (!DuplicateHandle(GetCurrentProcess(), (HANDLE)handle,
                           GetCurrentProcess(), &hMap, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
         return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }
   } else if (name && name[0]) {
      hMap = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, name);
      if (!hMap)
         return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   } else {
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   struct pvr_wddm_shared_sync *view =
      (struct pvr_wddm_shared_sync *)MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0,
                                                   sizeof(struct pvr_wddm_shared_sync));
   if (!view || view->magic != PVR_WDDM_SHARED_SYNC_MAGIC) {
      if (view) UnmapViewOfFile(view);
      CloseHandle(hMap);
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   pvr_wddm_sync_release_shared(wsync);
   wsync->shmem_handle = hMap;
   wsync->shared = view;
   (void)pvr_wddm_sync_get_ws(sync);
   return VK_SUCCESS;
}
#endif

const struct vk_sync_type pvr_wddm_sync_type = {
   .size = sizeof(struct pvr_wddm_sync),
   .features = VK_SYNC_FEATURE_BINARY |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY,
   .init = pvr_wddm_sync_init,
   .finish = pvr_wddm_sync_finish,
   .signal = pvr_wddm_sync_signal,
   .reset = pvr_wddm_sync_reset,
   .wait_many = pvr_wddm_sync_wait_many,
   .move = pvr_wddm_sync_move,
#ifdef _WIN32
   .import_win32_handle = pvr_wddm_sync_import_win32_handle,
   .export_win32_handle = pvr_wddm_sync_export_win32_handle,
#endif
};
