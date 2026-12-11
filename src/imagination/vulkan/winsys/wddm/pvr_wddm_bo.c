/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <vulkan/vulkan.h>

#ifdef _WIN32
#include <windows.h>
#include "util/sunxi_trace.h"
static void pvr_wddm_bo_dbg(const char *msg)
{
   sunxi_trace_write(msg);
}
#else
static void pvr_wddm_bo_dbg(const char *msg) { (void)msg; }
#endif

#include "pvr_wddm.h"
#include "pvr_winsys.h"
#include "pvr_winsys_helper.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_log.h"

static void pvr_wddm_bo_unref(struct pvr_wddm_winsys_bo *wbo)
{
   if (!wbo)
      return;

   if (!p_atomic_dec_zero(&wbo->ref_count))
      return;

   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(wbo->base.ws);

   if (wbo->base.map) {
      (void)SunxiWddmBoCpuUnmap(wddm_ws->adapter, wbo->handle);
      wbo->base.map = NULL;
   }

   if (wbo->handle) {
      (void)SunxiWddmBoDestroy(wddm_ws->adapter, wbo->handle);
      wbo->handle = 0u;
   }

   vk_free(wddm_ws->base.alloc, wbo);
}

VkResult pvr_wddm_winsys_buffer_create(struct pvr_winsys *ws,
                                       uint64_t size,
                                       uint64_t alignment,
                                       UNUSED enum pvr_winsys_bo_type type,
                                       uint32_t flags,
                                       struct pvr_winsys_bo **const bo_out)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ws);
   struct pvr_wddm_winsys_bo *wbo;

   assert(util_is_power_of_two_nonzero64(alignment));
   alignment = MAX2(alignment, ws->page_size);
   uint64_t aligned_size = ALIGN_POT(size, alignment);

   wbo = vk_zalloc(ws->alloc,
                   sizeof(*wbo),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!wbo)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint32_t bo_flags = (flags & PVR_WINSYS_BO_FLAG_GPU_UNCACHED)
                          ? SUNXI_GPU_BO_FLAG_UNCACHED
                          : SUNXI_GPU_BO_FLAG_WC;

   uint32_t handle = 0u;
   uint64_t phys = 0ULL;
   int32_t st = SunxiWddmBoCreate(wddm_ws->adapter,
                                  aligned_size,
                                  bo_flags,
                                  &handle,
                                  &phys);
   if (st != 0 || handle == 0u) {
      char dbg[160];
      snprintf(dbg, sizeof(dbg),
               "SUNXI_VK: BoCreate FAILED size=%" PRIu64 " flags=0x%x st=0x%08x\n",
               aligned_size, bo_flags, (uint32_t)st);
      pvr_wddm_bo_dbg(dbg);
      vk_free(ws->alloc, wbo);
      return vk_errorf(NULL,
                       VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "SunxiWddmBoCreate(%" PRIu64 ") failed (0x%08x)",
                       aligned_size,
                       (uint32_t)st);
   }

   wbo->base.ws = ws;
   wbo->base.size = aligned_size;
   wbo->base.map = NULL;
   wbo->base.is_imported = false;
   wbo->handle = handle;
   wbo->mmu_flags = 0u;
   /* Debug A/B switch: with C:\ProgramData\sunxi\slcbypass present (read
    * once per process) every BO bypasses the GPU system level cache. */
   static int slc_bypass_all = -1;
   if (slc_bypass_all < 0) {
      slc_bypass_all = GetFileAttributesA("C:\\ProgramData\\sunxi\\slcbypass") !=
                       INVALID_FILE_ATTRIBUTES;
      char dbg[96];
      snprintf(dbg, sizeof(dbg), "SUNXI_VK: SLC bypass for %s BOs\n",
               slc_bypass_all ? "all (slcbypass)" : "GPU_UNCACHED");
      pvr_wddm_bo_dbg(dbg);
   }
   if ((flags & PVR_WINSYS_BO_FLAG_GPU_UNCACHED) || slc_bypass_all)
      wbo->mmu_flags |= PVR_MMU_FLAG_SLC_BYPASS;
   if (flags & PVR_WINSYS_BO_FLAG_PM_FW_PROTECT)
      wbo->mmu_flags |= PVR_MMU_FLAG_PM_PROTECT;
   p_atomic_set(&wbo->ref_count, 1);

   *bo_out = &wbo->base;
   return VK_SUCCESS;
}

VkResult pvr_wddm_winsys_buffer_create_from_fd(
   UNUSED struct pvr_winsys *ws,
   UNUSED int fd,
   UNUSED struct pvr_winsys_bo **const bo_out)
{
   return vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);
}

void pvr_wddm_winsys_buffer_destroy(struct pvr_winsys_bo *bo)
{
   pvr_wddm_bo_unref(to_pvr_wddm_winsys_bo(bo));
}

VkResult pvr_wddm_winsys_buffer_get_fd(UNUSED struct pvr_winsys_bo *bo,
                                       UNUSED int *const fd_out)
{
   return vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);
}

VkResult pvr_wddm_winsys_buffer_map(struct pvr_winsys_bo *bo, void *addr)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(bo->ws);
   struct pvr_wddm_winsys_bo *wbo = to_pvr_wddm_winsys_bo(bo);

   if (addr != NULL)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   if (bo->map != NULL)
      return VK_SUCCESS;

   void *ptr = NULL;
   int32_t st = SunxiWddmBoCpuMap(wddm_ws->adapter, wbo->handle, &ptr);
   if (st != 0 || !ptr) {
      char dbg[160];
      snprintf(dbg, sizeof(dbg),
               "SUNXI_VK: BoCpuMap FAILED bo=%u st=0x%08x\n",
               wbo->handle, (uint32_t)st);
      pvr_wddm_bo_dbg(dbg);
      return vk_errorf(NULL,
                       VK_ERROR_MEMORY_MAP_FAILED,
                       "SunxiWddmBoCpuMap(%u) failed (0x%08x)",
                       wbo->handle,
                       (uint32_t)st);
   }

   bo->map = ptr;
   return VK_SUCCESS;
}

VkResult pvr_wddm_winsys_buffer_unmap(struct pvr_winsys_bo *bo,
                                      UNUSED bool reserve)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(bo->ws);
   struct pvr_wddm_winsys_bo *wbo = to_pvr_wddm_winsys_bo(bo);

   if (!bo->map)
      return VK_SUCCESS;

   (void)SunxiWddmBoCpuUnmap(wddm_ws->adapter, wbo->handle);
   bo->map = NULL;
   return VK_SUCCESS;
}

VkResult pvr_wddm_winsys_heap_alloc(struct pvr_winsys_heap *heap,
                                    uint64_t size,
                                    uint64_t alignment,
                                    struct pvr_winsys_vma **vma_out)
{
   struct pvr_wddm_winsys_vma *wvma = vk_zalloc(
      heap->ws->alloc, sizeof(*wvma), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!wvma)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      pvr_winsys_helper_heap_alloc(heap, size, alignment, &wvma->base);
   if (result != VK_SUCCESS) {
      vk_free(heap->ws->alloc, wvma);
      return result;
   }

   wvma->is_carveout = false;
   *vma_out = &wvma->base;
   return VK_SUCCESS;
}

VkResult pvr_wddm_heap_alloc_carveout(struct pvr_winsys_heap *const heap,
                                      const pvr_dev_addr_t carveout_dev_addr,
                                      uint64_t size,
                                      uint64_t alignment,
                                      struct pvr_winsys_vma **vma_out)
{
   struct pvr_wddm_winsys_vma *wvma = vk_zalloc(
      heap->ws->alloc, sizeof(*wvma), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!wvma)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   alignment = MAX2(alignment, heap->page_size);
   size = ALIGN_POT(size, alignment);

   wvma->base.heap = heap;
   wvma->base.dev_addr = carveout_dev_addr;
   wvma->base.size = size;
   wvma->is_carveout = true;

   p_atomic_inc(&heap->ref_count);
   *vma_out = &wvma->base;
   return VK_SUCCESS;
}

void pvr_wddm_winsys_heap_free(struct pvr_winsys_vma *vma)
{
   struct pvr_wddm_winsys_vma *wvma = to_pvr_wddm_winsys_vma(vma);
   struct pvr_winsys_heap *heap = vma->heap;

   if (wvma->is_carveout) {
      assert(!vma->bo);
      p_atomic_dec(&heap->ref_count);
   } else {
      pvr_winsys_helper_heap_free(vma);
   }

   vk_free(heap->ws->alloc, wvma);
}

VkResult pvr_wddm_winsys_vma_map(struct pvr_winsys_vma *vma,
                                 struct pvr_winsys_bo *bo,
                                 uint64_t offset,
                                 uint64_t size,
                                 pvr_dev_addr_t *dev_addr_out)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(vma->heap->ws);
   struct pvr_wddm_winsys_bo *wbo = to_pvr_wddm_winsys_bo(bo);
   const uint64_t virt_offset = offset & (vma->heap->page_size - 1);
   const uint64_t aligned_offset = offset - virt_offset;
   const uint64_t aligned_size =
      ALIGN_POT(virt_offset + size, vma->heap->page_size);

   assert(aligned_size <= vma->size);
   assert(aligned_offset + aligned_size <= bo->size);

   int32_t st = SunxiWddmVmMap(wddm_ws->adapter,
                               wddm_ws->vm_handle,
                               wbo->handle,
                               vma->dev_addr.addr,
                               aligned_offset,
                               aligned_size,
                               wbo->mmu_flags);
   if (st != 0) {
      char dbg[192];
      snprintf(dbg, sizeof(dbg),
               "SUNXI_VK: VmMap FAILED vm=%u bo=%u va=0x%" PRIx64 " sz=%" PRIu64 " st=0x%08x\n",
               wddm_ws->vm_handle, wbo->handle, vma->dev_addr.addr, aligned_size, (uint32_t)st);
      pvr_wddm_bo_dbg(dbg);
      return vk_errorf(NULL,
                       VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "SunxiWddmVmMap(va=0x%" PRIx64 ", sz=%" PRIu64 ") failed (0x%08x)",
                       vma->dev_addr.addr,
                       aligned_size,
                       (uint32_t)st);
   }

   p_atomic_inc(&wbo->ref_count);
   vma->bo = bo;
   vma->bo_offset = offset;
   vma->mapped_size = aligned_size;

   if (dev_addr_out)
      *dev_addr_out = PVR_DEV_ADDR_OFFSET(vma->dev_addr, virt_offset);

   return VK_SUCCESS;
}

void pvr_wddm_winsys_vma_unmap(struct pvr_winsys_vma *vma)
{
   if (!vma->bo)
      return;

   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(vma->heap->ws);
   struct pvr_wddm_winsys_bo *wbo = to_pvr_wddm_winsys_bo(vma->bo);

   (void)SunxiWddmVmUnmap(wddm_ws->adapter,
                          wddm_ws->vm_handle,
                          vma->dev_addr.addr,
                          vma->mapped_size);

   vma->bo = NULL;
   vma->bo_offset = 0;
   vma->mapped_size = 0;

   pvr_wddm_bo_unref(wbo);
}
