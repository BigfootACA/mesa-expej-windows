/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/rogue_hw_utils.h"
#include "pvr_device_info.h"
#include "pvr_wddm.h"
#include "pvr_wddm_public.h"
#include "pvr_winsys.h"
#include "pvr_winsys_helper.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/os_misc.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_log.h"

/* Exact Rogue 40-bit VA heap layout (matches sunxi_gpu KMD sysi.pds_exec_base / usc_exec_base) */
static const struct {
   uint64_t base;
   uint64_t size;
   uint64_t carveout_size;
   struct pvr_winsys_static_data_offsets offsets;
} wddm_heap_configs[6] = {
   /* 0: GENERAL */
   {
      .base = UINT64_C(0x8000000000),
      .size = UINT64_C(0x2000000000),
      .carveout_size = 4096u,
      .offsets = { .fence = 0u, .yuv_csc = 128u },
   },
   /* 1: PDS_CODE_DATA */
   {
      .base = UINT64_C(0xda00000000),
      .size = UINT64_C(0x100000000),
      .carveout_size = 4096u,
      .offsets = { .vdm_sync = 0u, .eot = 128u },
   },
   /* 2: USC_CODE */
   {
      .base = UINT64_C(0xe000000000),
      .size = UINT64_C(0x100000000),
      .carveout_size = 4096u,
      .offsets = { .vdm_sync = 0u },
   },
   /* 3: RGNHDR */
   {
      .base = UINT64_C(0xdbf0000000),
      .size = UINT64_C(0x10000000),
      .carveout_size = 0u,
   },
   /* 4: VIS_TEST */
   {
      .base = UINT64_C(0xf200000000),
      .size = UINT64_C(0x00200000),
      .carveout_size = 0u,
   },
   /* 5: TRANSFER_FRAG */
   {
      .base = UINT64_C(0xe400000000),
      .size = UINT64_C(0x400000000),
      .carveout_size = 0u,
   },
};

static uint32_t wddm_num_phantoms(const struct pvr_device_info *dev_info)
{
   return DIV_ROUND_UP(PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 1U), 4U);
}

static uint32_t
wddm_common_store_partition_space_size(const struct pvr_device_info *dev_info)
{
   const uint32_t max_partitions =
      PVR_GET_FEATURE_VALUE(dev_info, max_partitions, 0U);
   const uint32_t tile_size_x =
      PVR_GET_FEATURE_VALUE(dev_info, tile_size_x, 0U);
   const uint32_t tile_size_y =
      PVR_GET_FEATURE_VALUE(dev_info, tile_size_y, 0U);

   if (tile_size_x == 16U && tile_size_y == 16U) {
      uint32_t usc_min_output_registers_per_pix =
         PVR_GET_FEATURE_VALUE(dev_info, usc_min_output_registers_per_pix, 0U);
      return tile_size_x * tile_size_y * max_partitions *
             usc_min_output_registers_per_pix;
   }
   return max_partitions * 1024U;
}

static uint32_t
wddm_common_store_alloc_region_size(const struct pvr_device_info *dev_info)
{
   const uint32_t common_store_size_in_dwords =
      PVR_GET_FEATURE_VALUE(dev_info,
                            common_store_size_in_dwords,
                            512U * 4U * 4U);
   uint32_t alloc_region_size =
      common_store_size_in_dwords - (256U * 4U) -
      wddm_common_store_partition_space_size(dev_info);

   if (PVR_HAS_QUIRK(dev_info, 44079)) {
      uint32_t common_store_split_point = (768U * 4U * 4U);
      return MIN2(common_store_split_point - (256U * 4U), alloc_region_size);
   }
   return alloc_region_size;
}

static uint32_t wddm_max_coeffs(const struct pvr_device_info *dev_info)
{
   uint32_t max_coeff_additional_portion = ROGUE_MAX_VERTEX_SHARED_REGISTERS;
   uint32_t pending_allocation_shared_regs = 2U * 1024U;
   uint32_t pending_allocation_coeff_regs = 0U;
   uint32_t num_phantoms = wddm_num_phantoms(dev_info);
   uint32_t tiles_in_flight =
      PVR_GET_FEATURE_VALUE(dev_info, isp_max_tiles_in_flight, 0U);
   uint32_t max_coeff_pixel_portion =
      DIV_ROUND_UP(tiles_in_flight, num_phantoms) *
      ROGUE_MAX_PIXEL_SHARED_REGISTERS;

   if (PVR_HAS_QUIRK(dev_info, 48492) &&
       !PVR_HAS_FEATURE(dev_info, compute_overlap))
      pending_allocation_coeff_regs = 2U * 1024U;

   if (PVR_HAS_ENHANCEMENT(dev_info, 38748))
      pending_allocation_shared_regs = 0U;

   if (PVR_HAS_ENHANCEMENT(dev_info, 38020))
      max_coeff_additional_portion += ROGUE_MAX_COMPUTE_SHARED_REGISTERS;

   return wddm_common_store_alloc_region_size(dev_info) +
          pending_allocation_coeff_regs -
          (max_coeff_pixel_portion + max_coeff_additional_portion +
           pending_allocation_shared_regs);
}

static uint32_t
wddm_cdm_max_local_mem_size_regs(const struct pvr_device_info *dev_info)
{
   uint32_t available_coeffs_in_dwords = wddm_max_coeffs(dev_info);
   if (PVR_HAS_QUIRK(dev_info, 48492) && PVR_HAS_FEATURE(dev_info, roguexe) &&
       !PVR_HAS_FEATURE(dev_info, compute_overlap)) {
      available_coeffs_in_dwords -= ROGUE_CSRM_LINE_SIZE_IN_DWORDS * 2U;
   }
   return MIN2(available_coeffs_in_dwords,
               ROGUE_MAX_PER_KERNEL_LOCAL_MEM_SIZE_REGS);
}

static VkResult
pvr_wddm_winsys_device_info_init(struct pvr_winsys *ws,
                                 struct pvr_device_info *dev_info,
                                 struct pvr_device_runtime_info *runtime_info)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ws);

   int ret = pvr_device_info_init(dev_info, wddm_ws->bvnc);
   if (ret) {
      return vk_errorf(NULL,
                       VK_ERROR_INCOMPATIBLE_DRIVER,
                       "Unsupported PowerVR BVNC: %u.%u.%u.%u",
                       PVR_BVNC_UNPACK_B(wddm_ws->bvnc),
                       PVR_BVNC_UNPACK_V(wddm_ws->bvnc),
                       PVR_BVNC_UNPACK_N(wddm_ws->bvnc),
                       PVR_BVNC_UNPACK_C(wddm_ws->bvnc));
   }

   uint32_t min_fl_pages = 50u;
   if (PVR_HAS_FEATURE(dev_info, roguexe))
      min_fl_pages = PVR_HAS_QUIRK(dev_info, 66011) ? 40u : 25u;

   runtime_info->core_count = 1u;
   runtime_info->num_phantoms = wddm_num_phantoms(dev_info);
   runtime_info->min_free_list_size =
      min_fl_pages << ROGUE_BIF_PM_PHYSICAL_PAGE_SHIFT;
   runtime_info->max_free_list_size =
      0x80000u << ROGUE_BIF_PM_PHYSICAL_PAGE_SHIFT;
   runtime_info->reserved_shared_size =
      wddm_common_store_alloc_region_size(dev_info);
   runtime_info->total_reserved_partition_size =
      wddm_common_store_partition_space_size(dev_info);
   runtime_info->max_coeffs = wddm_max_coeffs(dev_info);
   runtime_info->cdm_max_local_mem_size_regs =
      wddm_cdm_max_local_mem_size_regs(dev_info);

   return VK_SUCCESS;
}

static void pvr_wddm_winsys_get_heaps_info(struct pvr_winsys *ws,
                                           struct pvr_winsys_heaps *heaps)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ws);

   heaps->general_heap = &wddm_ws->general_heap.base;
   heaps->pds_heap = &wddm_ws->pds_heap.base;
   heaps->transfer_frag_heap = &wddm_ws->transfer_frag_heap.base;
   heaps->usc_heap = &wddm_ws->usc_heap.base;
   heaps->vis_test_heap = &wddm_ws->vis_test_heap.base;
   heaps->rgn_hdr_heap = wddm_ws->rgn_hdr_heap_present
                            ? &wddm_ws->rgn_hdr_heap.base
                            : &wddm_ws->general_heap.base;
}

static void pvr_wddm_finish_heaps(struct pvr_wddm_winsys *wddm_ws)
{
   (void)pvr_winsys_helper_winsys_heap_finish(&wddm_ws->transfer_frag_heap.base);
   (void)pvr_winsys_helper_winsys_heap_finish(&wddm_ws->vis_test_heap.base);
   if (wddm_ws->rgn_hdr_heap_present)
      (void)pvr_winsys_helper_winsys_heap_finish(&wddm_ws->rgn_hdr_heap.base);
   (void)pvr_winsys_helper_winsys_heap_finish(&wddm_ws->usc_heap.base);
   (void)pvr_winsys_helper_winsys_heap_finish(&wddm_ws->pds_heap.base);
   (void)pvr_winsys_helper_winsys_heap_finish(&wddm_ws->general_heap.base);
}

static VkResult pvr_wddm_setup_heaps(struct pvr_wddm_winsys *wddm_ws)
{
   struct pvr_winsys_heap *const heaps[6] = {
      &wddm_ws->general_heap.base,
      &wddm_ws->pds_heap.base,
      &wddm_ws->usc_heap.base,
      &wddm_ws->rgn_hdr_heap.base,
      &wddm_ws->vis_test_heap.base,
      &wddm_ws->transfer_frag_heap.base,
   };

   wddm_ws->rgn_hdr_heap_present = true;

   int i = 0;
   for (; i < 6; i++) {
      const pvr_dev_addr_t base_addr = PVR_DEV_ADDR(wddm_heap_configs[i].base);
      const uint64_t carveout = wddm_heap_configs[i].carveout_size;
      const pvr_dev_addr_t vma_begin = PVR_DEV_ADDR_OFFSET(base_addr, carveout);
      const uint64_t vma_size = wddm_heap_configs[i].size - carveout;

      heaps[i]->ws = &wddm_ws->base;
      heaps[i]->base_addr = base_addr;
      heaps[i]->static_data_carveout_addr = base_addr;
      heaps[i]->size = wddm_heap_configs[i].size;
      heaps[i]->static_data_carveout_size = carveout;
      heaps[i]->page_size = (uint32_t)wddm_ws->base.page_size;
      heaps[i]->log2_page_size = wddm_ws->base.log2_page_size;
      heaps[i]->static_data_offsets = wddm_heap_configs[i].offsets;

      util_vma_heap_init(&heaps[i]->vma_heap, vma_begin.addr, vma_size);
      heaps[i]->vma_heap.alloc_high = false;
      p_atomic_set(&heaps[i]->ref_count, 0);

      if (pthread_mutex_init(&heaps[i]->lock, NULL)) {
         while (--i >= 0)
            (void)pvr_winsys_helper_winsys_heap_finish(heaps[i]);
         return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
      }
   }

   return VK_SUCCESS;
}

static void pvr_wddm_winsys_destroy(struct pvr_winsys *ws)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ws);

   if (wddm_ws->general_vma && wddm_ws->pds_vma && wddm_ws->usc_vma) {
      pvr_winsys_helper_free_static_memory(wddm_ws->general_vma,
                                           wddm_ws->pds_vma,
                                           wddm_ws->usc_vma);
   }

   pvr_wddm_finish_heaps(wddm_ws);

   if (wddm_ws->vm_handle) {
      (void)SunxiWddmVmDestroy(wddm_ws->adapter, wddm_ws->vm_handle);
      wddm_ws->vm_handle = 0u;
   }

   if (wddm_ws->adapter) {
      SunxiWddmCloseAdapter(wddm_ws->adapter);
      wddm_ws->adapter = NULL;
   }

   vk_free(ws->alloc, wddm_ws);
}

VkResult pvr_wddm_winsys_null_job_submit(struct pvr_winsys *ws,
                                         struct vk_sync_wait *waits,
                                         uint32_t wait_count,
                                         struct vk_sync_signal *signal_sync)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ws);
   uint64_t fences[PVR_WDDM_SYNC_MAX_FENCES];
   uint32_t count = 0u;
   uint64_t max_fence = 0ULL;
   bool overflow = false;

   for (uint32_t i = 0; i < wait_count; i++) {
      if (!pvr_wddm_sync_collect_fences(waits[i].sync, wddm_ws, fences, &count,
                                        PVR_WDDM_SYNC_MAX_FENCES, &max_fence))
         overflow = true;
   }

   static int trace = -1;
   if (trace < 0)
      trace = getenv("SUNXI_DRAWLOG") != NULL;
   if (trace)
      fprintf(stderr, "pvr-wddm: null job waits=%u collected=%u max=%" PRIu64 " overflow=%d\n",
              wait_count, count, max_fence, overflow ? 1 : 0);

   /* Propagate pending GPU fences asynchronously into signal_sync without
    * stalling the CPU (mirrors Linux drmSyncobjTransfer / sync_file merge).
    * Only fall back to a CPU wait if there is no target sync or >MAX_FENCES
    * distinct fences are pending simultaneously. */
   if (!overflow && signal_sync && signal_sync->sync &&
       pvr_sync_type_is_wddm_sync(signal_sync->sync->type)) {
      pvr_wddm_sync_set_fences(signal_sync->sync, wddm_ws, fences, count);
      return VK_SUCCESS;
   }

   if (max_fence != 0ULL) {
      uint64_t completed = 0ULL;
      int32_t st = SunxiWddmFenceWait(wddm_ws->adapter, max_fence, 5000u, &completed);
      pvr_wddm_note_completed(wddm_ws, completed);
      if (st != 0) {
         mesa_loge("pvr-wddm: idle wait fence=%" PRIu64 " completed=%" PRIu64 " NTSTATUS 0x%08x (5 s) -> DEVICE_LOST",
                   max_fence, completed, (uint32_t)st);
         return vk_error(NULL, VK_ERROR_DEVICE_LOST);
      }
   }

   if (signal_sync && signal_sync->sync) {
      pvr_wddm_sync_set_fence(signal_sync->sync, wddm_ws, 0ULL);
   }

   return VK_SUCCESS;
}

static const struct pvr_winsys_ops wddm_winsys_ops = {
   .destroy = pvr_wddm_winsys_destroy,
   .device_info_init = pvr_wddm_winsys_device_info_init,
   .get_heaps_info = pvr_wddm_winsys_get_heaps_info,
   .buffer_create = pvr_wddm_winsys_buffer_create,
   .buffer_create_from_fd = pvr_wddm_winsys_buffer_create_from_fd,
   .buffer_destroy = pvr_wddm_winsys_buffer_destroy,
   .buffer_get_fd = pvr_wddm_winsys_buffer_get_fd,
#ifdef _WIN32
   .buffer_create_from_win32_handle = pvr_wddm_winsys_buffer_create_from_win32_handle,
   .buffer_get_win32_handle = pvr_wddm_winsys_buffer_get_win32_handle,
#endif
   .buffer_map = pvr_wddm_winsys_buffer_map,
   .buffer_unmap = pvr_wddm_winsys_buffer_unmap,
   .buffer_sync = pvr_wddm_winsys_buffer_sync,
   .heap_alloc = pvr_wddm_winsys_heap_alloc,
   .heap_free = pvr_wddm_winsys_heap_free,
   .vma_map = pvr_wddm_winsys_vma_map,
   .vma_unmap = pvr_wddm_winsys_vma_unmap,
   .free_list_create = pvr_wddm_winsys_free_list_create,
   .free_list_destroy = pvr_wddm_winsys_free_list_destroy,
   .render_target_dataset_create = pvr_rogue_wddm_render_target_dataset_create,
   .render_target_dataset_destroy = pvr_wddm_render_target_dataset_destroy,
   .render_ctx_create = pvr_wddm_winsys_render_ctx_create,
   .render_ctx_destroy = pvr_wddm_winsys_render_ctx_destroy,
   .render_submit = pvr_rogue_wddm_winsys_render_submit,
   .compute_ctx_create = pvr_wddm_winsys_compute_ctx_create,
   .compute_ctx_destroy = pvr_wddm_winsys_compute_ctx_destroy,
   .compute_submit = pvr_rogue_wddm_winsys_compute_submit,
   .transfer_ctx_create = pvr_wddm_winsys_transfer_ctx_create,
   .transfer_ctx_destroy = pvr_wddm_winsys_transfer_ctx_destroy,
   .transfer_submit = pvr_rogue_wddm_winsys_transfer_submit,
   .null_job_submit = pvr_wddm_winsys_null_job_submit,
};

VkResult pvr_wddm_winsys_create(const VkAllocationCallbacks *alloc,
                                struct pvr_winsys **const ws_out)
{
   struct pvr_wddm_winsys *wddm_ws =
      vk_zalloc(alloc, sizeof(*wddm_ws), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!wddm_ws)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   wddm_ws->base.ops = &wddm_winsys_ops;
   wddm_ws->base.render_fd = -1;
   wddm_ws->base.display_fd = -1;
   wddm_ws->base.alloc = alloc;
   wddm_ws->base.page_size = 4096u;
   wddm_ws->base.log2_page_size = 12u;
   wddm_ws->base.features.timestamp_buffer = true;
   wddm_ws->base.features.fragment_fence_covers_geometry = true;
   wddm_ws->base.features.reuse_private_render_syncobjs = true;
   /* Windows ARM64 EL0 traps DC CVAC/CIVAC, so HOST_CACHED uses KMD BoSync
    * via ops->buffer_sync in Flush/InvalidateMappedMemoryRanges. */
   wddm_ws->base.features.cpu_cached_bo = true;

   wddm_ws->base.syncobj_type = pvr_wddm_sync_type;
   wddm_ws->base.timeline_syncobj_type =
      vk_sync_timeline_get_type(&wddm_ws->base.syncobj_type);
   wddm_ws->base.sync_types[0] = &wddm_ws->base.syncobj_type;
   wddm_ws->base.sync_types[1] = &wddm_ws->base.timeline_syncobj_type.sync;
   wddm_ws->base.sync_types[2] = NULL;

   wddm_ws->adapter = SunxiWddmOpenAdapter(&wddm_ws->dev_query);
   if (!wddm_ws->adapter) {
      vk_free(alloc, wddm_ws);
      return vk_errorf(NULL,
                       VK_ERROR_INCOMPATIBLE_DRIVER,
                       "sunxi_gpu WDDM adapter not found");
   }

   if (!wddm_ws->dev_query.fw_booted || wddm_ws->dev_query.bvnc == 0ULL) {
      mesa_loge("sunxi_gpu adapter found but GPU firmware not booted (bvnc=0x%" PRIx64 ", fw_booted=%u)",
                wddm_ws->dev_query.bvnc,
                wddm_ws->dev_query.fw_booted);
      SunxiWddmCloseAdapter(wddm_ws->adapter);
      vk_free(alloc, wddm_ws);
      return vk_error(NULL, VK_ERROR_INCOMPATIBLE_DRIVER);
   }

   wddm_ws->bvnc = wddm_ws->dev_query.bvnc;

#ifdef _WIN32
   {
      typedef BOOL (WINAPI *PFN_SetThreadInformation)(HANDLE, DWORD, LPVOID, DWORD);
      HMODULE k32 = GetModuleHandleA("kernel32.dll");
      PFN_SetThreadInformation fn = k32 ? (PFN_SetThreadInformation)GetProcAddress(k32, "SetThreadInformation") : NULL;
      if (fn) {
         struct { ULONG Version; ULONG ControlMask; ULONG StateMask; } tps = { 1u, 1u, 0u };
         fn(GetCurrentThread(), 3u, &tps, sizeof(tps));
      }
   }
#endif

   {
      SUNXI_GPU_ESC_ACCEL_QUERY aq;
      memset(&aq, 0, sizeof(aq));
      if (SunxiWddmEscape(wddm_ws->adapter, SunxiGpuEscAccelQuery, &aq, sizeof(aq)) == 0 &&
          aq.hdr.status == 0 && aq.ve_bound && (aq.ve_codecs & 0x3u)) {
         wddm_ws->base.features.video_decode_codecs = aq.ve_codecs & 0x3u;
         wddm_ws->base.features.video_decode_max_width = aq.ve_max_width ? aq.ve_max_width : 4096u;
         wddm_ws->base.features.video_decode_max_height = aq.ve_max_height ? aq.ve_max_height : 2304u;
         wddm_ws->base.features.video_decode_flags = aq.ve_flags;
      }
   }

   /* Probe Allwinner A733 VE2 hardware video encoder (ACPI\RADXA901). */
   {
      typedef DWORD (WINAPI *PFN_CM_Get_Device_Interface_List_SizeW)(PULONG, LPGUID, LPCWSTR, ULONG);
      typedef DWORD (WINAPI *PFN_CM_Get_Device_Interface_ListW)(LPGUID, LPCWSTR, LPWSTR, ULONG, ULONG);
      static const GUID kVeEncGuid = {
         0x06e9eb3f, 0x7263, 0x46bf, { 0x87, 0x5e, 0x5b, 0x35, 0x33, 0x52, 0xb0, 0xb9 }
      };
      HMODULE cfg = LoadLibraryW(L"cfgmgr32.dll");
      if (cfg) {
         PFN_CM_Get_Device_Interface_List_SizeW pSize =
            (PFN_CM_Get_Device_Interface_List_SizeW)GetProcAddress(cfg, "CM_Get_Device_Interface_List_SizeW");
         PFN_CM_Get_Device_Interface_ListW pList =
            (PFN_CM_Get_Device_Interface_ListW)GetProcAddress(cfg, "CM_Get_Device_Interface_ListW");
         if (pSize && pList) {
            GUID g = kVeEncGuid;
            ULONG chars = 0;
            if (pSize(&chars, &g, NULL, 0) == 0 && chars > 1u) {
               wchar_t *buf = (wchar_t *)calloc(chars, sizeof(wchar_t));
               if (buf) {
                  if (pList(&g, NULL, buf, chars, 0) == 0 && buf[0] != L'\0') {
                     HANDLE h = CreateFileW(buf, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                            NULL, OPEN_EXISTING, 0, NULL);
                     if (h == INVALID_HANDLE_VALUE) {
                        h = CreateFileW(buf, GENERIC_WRITE, FILE_SHARE_WRITE,
                                        NULL, OPEN_EXISTING, 0, NULL);
                     }
                     if (h != INVALID_HANDLE_VALUE) {
                        CloseHandle(h);
                        wddm_ws->base.features.video_encode_codecs = 0x3u;
                        wddm_ws->base.features.video_encode_max_width = 3840u;
                        wddm_ws->base.features.video_encode_max_height = 2160u;
                     }
                  }
                  free(buf);
               }
            }
         }
         FreeLibrary(cfg);
      }
   }

   uint64_t pc_phys = 0ULL;
   int32_t st = SunxiWddmVmCreate(wddm_ws->adapter, &wddm_ws->vm_handle, &pc_phys);
   if (st != 0 || wddm_ws->vm_handle == 0u) {
      SunxiWddmCloseAdapter(wddm_ws->adapter);
      vk_free(alloc, wddm_ws);
      return vk_errorf(NULL,
                       VK_ERROR_INITIALIZATION_FAILED,
                       "SunxiWddmVmCreate failed (0x%08x)",
                       (uint32_t)st);
   }

   VkResult result = pvr_wddm_setup_heaps(wddm_ws);
   if (result != VK_SUCCESS)
      goto err_destroy_vm;

   result = pvr_winsys_helper_allocate_static_memory(&wddm_ws->base,
                                                     pvr_wddm_heap_alloc_carveout,
                                                     &wddm_ws->general_heap.base,
                                                     &wddm_ws->pds_heap.base,
                                                     &wddm_ws->usc_heap.base,
                                                     &wddm_ws->general_vma,
                                                     &wddm_ws->pds_vma,
                                                     &wddm_ws->usc_vma);
   if (result != VK_SUCCESS)
      goto err_finish_heaps;

   result = pvr_winsys_helper_fill_static_memory(&wddm_ws->base,
                                                 wddm_ws->general_vma,
                                                 wddm_ws->pds_vma,
                                                 wddm_ws->usc_vma);
   if (result != VK_SUCCESS)
      goto err_free_static;

   (void)SunxiWddmMmuFlush(wddm_ws->adapter, 0u);

   *ws_out = &wddm_ws->base;
   return VK_SUCCESS;

err_free_static:
   pvr_winsys_helper_free_static_memory(wddm_ws->general_vma,
                                        wddm_ws->pds_vma,
                                        wddm_ws->usc_vma);
err_finish_heaps:
   pvr_wddm_finish_heaps(wddm_ws);
err_destroy_vm:
   (void)SunxiWddmVmDestroy(wddm_ws->adapter, wddm_ws->vm_handle);
   SunxiWddmCloseAdapter(wddm_ws->adapter);
   vk_free(alloc, wddm_ws);
   return result;
}
