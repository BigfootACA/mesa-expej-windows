/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <limits.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#include "pvr_wddm.h"
#include "util/macros.h"
#include "util/os_time.h"
#include <inttypes.h>
#include "util/log.h"
#include "vk_log.h"
#include "vk_sync.h"

static VkResult pvr_wddm_sync_init(struct vk_device *device,
                                   struct vk_sync *sync,
                                   uint64_t initial_value)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   wsync->ws = NULL;
   wsync->signaled = (initial_value != 0u);
   wsync->fence_seq = 0ULL;
   return VK_SUCCESS;
}

void pvr_wddm_sync_finish(struct vk_device *device, struct vk_sync *sync)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   wsync->ws = NULL;
   wsync->fence_seq = 0ULL;
   wsync->signaled = false;
}

void pvr_wddm_sync_set_fence(struct vk_sync *sync,
                             struct pvr_wddm_winsys *ws,
                             uint64_t fence_seq)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   wsync->ws = ws;
   wsync->fence_seq = fence_seq;
   wsync->signaled = (fence_seq == 0ULL);
}

uint64_t pvr_wddm_sync_get_wait_fence(struct vk_sync *sync)
{
   if (!sync)
      return 0ULL;
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   if (wsync->signaled)
      return 0ULL;
   return wsync->fence_seq;
}

static VkResult pvr_wddm_sync_signal(struct vk_device *device,
                                     struct vk_sync *sync,
                                     UNUSED uint64_t value)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   wsync->fence_seq = 0ULL;
   wsync->signaled = true;
   return VK_SUCCESS;
}

static VkResult pvr_wddm_sync_reset(struct vk_device *device,
                                    struct vk_sync *sync)
{
   struct pvr_wddm_sync *wsync = to_wddm_sync(sync);
   wsync->fence_seq = 0ULL;
   wsync->signaled = false;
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
   if (wsync->signaled)
      return VK_SUCCESS;

   if (!wsync->ws || wsync->fence_seq == 0ULL)
      return VK_TIMEOUT;

   uint64_t completed = 0ULL;
   uint32_t ms = pvr_wddm_rel_timeout_ms(abs_timeout_ns);
   int32_t st = SunxiWddmFenceWait(wsync->ws->adapter,
                                   wsync->fence_seq,
                                   ms,
                                   &completed);
   if (st == 0) {
      wsync->signaled = true;
      wsync->fence_seq = 0ULL;
      return VK_SUCCESS;
   }
   if (st == (int32_t)0xC00000B5u) /* STATUS_IO_TIMEOUT */
      return VK_TIMEOUT;

   mesa_loge("pvr-wddm: fence wait failed seq=%" PRIu64 " completed=%" PRIu64 " NTSTATUS 0x%08x -> DEVICE_LOST",
             wsync->fence_seq, completed, (uint32_t)st);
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

   wdst->ws = wsrc->ws;
   wdst->fence_seq = wsrc->fence_seq;
   wdst->signaled = wsrc->signaled;

   wsrc->fence_seq = 0ULL;
   wsrc->signaled = false;
   return VK_SUCCESS;
}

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
};
