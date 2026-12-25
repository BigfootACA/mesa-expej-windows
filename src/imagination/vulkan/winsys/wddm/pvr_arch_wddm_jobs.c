/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "pvrsrvkm/fw-api/pvr_rogue_fwif.h"
#include "pvr_csb.h"
#include "pvr_device_info.h"
#include "pvr_job_render.h"
#include "pvr_macros.h"
#include "pvr_types.h"
#include "pvr_wddm.h"
#include "pvr_winsys.h"
#include "util/compiler.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "util/log.h"
#include "vk_log.h"

/* SUNXI_DRAWLOG (test processes only): trace every job handed to the KMD. */
static int32_t
wddm_submit_traced(SUNXI_WDDM_ADAPTER *a, const SUNXI_GPU_ESC_SUBMIT *req,
                   const void *cmd, const void *frag, uint64_t *sig)
{
   const int32_t st = SunxiWddmSubmit(a, req, cmd, frag, sig);
   static int trace = -1;
   if (trace < 0)
      trace = getenv("SUNXI_DRAWLOG") != NULL;
   if (trace) {
      fprintf(stderr, "pvr-wddm: submit dm=%u job=%u flags=0x%x wait=%" PRIu64
              " -> sig=%" PRIu64 " st=0x%08x\n", (unsigned)req->dm,
              (unsigned)req->ext_job_ref, (unsigned)req->flags, req->wait_fence,
              sig ? *sig : 0ULL, (uint32_t)st);
      fflush(stderr);
   }
   return st;
}
static int32_t
wddm_submit_with_syncs(struct pvr_wddm_winsys *wddm_ws,
                       SUNXI_GPU_ESC_SUBMIT *sub,
                       const void *cmd,
                       const void *frag,
                       struct vk_sync *sync1,
                       struct vk_sync *sync2,
                       uint64_t *sig_fence)
{
   uint64_t fences[SUNXI_GPU_SUBMIT_MAX_WAITS];
   uint32_t count = 0u;
   uint64_t max_fence = 0ULL;
   bool overflow = false;

   if (!pvr_wddm_sync_collect_fences(sync1, wddm_ws, fences, &count,
                                     SUNXI_GPU_SUBMIT_MAX_WAITS, &max_fence))
      overflow = true;
   const uint32_t geom_wait_count = count;
   if (!pvr_wddm_sync_collect_fences(sync2, wddm_ws, fences, &count,
                                     SUNXI_GPU_SUBMIT_MAX_WAITS, &max_fence))
      overflow = true;

   const bool has_wait_list =
      (wddm_ws->dev_query.hdr.reserved & SUNXI_GPU_DEV_CAP_WAIT_LIST) != 0u;
   const bool has_completed =
      (wddm_ws->dev_query.hdr.reserved & SUNXI_GPU_DEV_CAP_SUBMIT_COMPLETED) != 0u;
   const bool has_wait_on_frag =
      (wddm_ws->dev_query.hdr.reserved & SUNXI_GPU_DEV_CAP_WAIT_ON_FRAG) != 0u;
   if (has_wait_on_frag && !overflow && geom_wait_count == 0u && count > 0u &&
       (sub->flags & SUNXI_GPU_SUBMIT_FLAG_COMBINED_GEOM_FRAG) &&
       (count == 1u || has_wait_list)) {
      sub->flags |= SUNXI_GPU_SUBMIT_FLAG_WAIT_ON_FRAG;
   }
   uint64_t completed = 0ULL;
   int32_t st;

   if (overflow || (count > 1u && !has_wait_list)) {
      if (max_fence != 0ULL) {
         uint64_t done = 0ULL;
         int32_t wst = SunxiWddmFenceWait(wddm_ws->adapter, max_fence, 5000u, &done);
         pvr_wddm_note_completed(wddm_ws, done);
         if (wst != 0)
            return wst;
      }
      sub->wait_fence = 0ULL;
      st = SunxiWddmSubmitEx(wddm_ws->adapter, sub, cmd, frag, sig_fence,
                             has_completed ? &completed : NULL);
   } else if (count == 0u) {
      sub->wait_fence = 0ULL;
      st = SunxiWddmSubmitEx(wddm_ws->adapter, sub, cmd, frag, sig_fence,
                             has_completed ? &completed : NULL);
   } else if (count == 1u) {
      sub->wait_fence = fences[0];
      st = SunxiWddmSubmitEx(wddm_ws->adapter, sub, cmd, frag, sig_fence,
                             has_completed ? &completed : NULL);
   } else {
      SUNXI_GPU_ESC_WAIT_LIST wl;
      memset(&wl, 0, sizeof(wl));
      wl.count = count;
      for (uint32_t i = 0; i < count; i++)
         wl.fences[i] = fences[i];
      sub->wait_fence = 0ULL;
      st = SunxiWddmSubmitWaitListEx(wddm_ws->adapter, sub, &wl, cmd, frag, sig_fence,
                                     has_completed ? &completed : NULL);
   }
   if (st == 0 && has_completed)
      pvr_wddm_note_completed(wddm_ws, completed);
   return st;
}

#define SunxiWddmSubmit wddm_submit_traced

/* ---- FreeList ---- */

VkResult pvr_wddm_winsys_free_list_create(
   struct pvr_winsys *ws,
   struct pvr_winsys_vma *free_list_vma,
   uint32_t initial_num_pages,
   uint32_t max_num_pages,
   uint32_t grow_num_pages,
   UNUSED uint32_t grow_threshold,
   struct pvr_winsys_free_list *parent_free_list,
   struct pvr_winsys_free_list **const free_list_out)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ws);
   struct pvr_wddm_winsys_free_list *wfl = vk_zalloc(
      ws->alloc, sizeof(*wfl), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!wfl)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   SUNXI_GPU_ESC_FREELIST_CREATE req;
   memset(&req, 0, sizeof(req));
   req.vm_handle = wddm_ws->vm_handle;
   req.init_pages = initial_num_pages;
   req.max_pages = max_num_pages;
   req.grow_pages = grow_num_pages;
   req.base_dev_addr = free_list_vma->dev_addr.addr;

   int32_t st = SunxiWddmFreeListCreate(wddm_ws->adapter, &req);
   if (st != 0 || req.freelist_handle == 0u) {
      vk_free(ws->alloc, wfl);
      return vk_errorf(NULL,
                       VK_ERROR_INITIALIZATION_FAILED,
                       "SunxiWddmFreeListCreate failed (0x%08x)",
                       (uint32_t)st);
   }

   wfl->base.ws = ws;
   wfl->handle = req.freelist_handle;
   wfl->parent = parent_free_list
                    ? to_pvr_wddm_winsys_free_list(parent_free_list)
                    : NULL;
   *free_list_out = &wfl->base;
   return VK_SUCCESS;
}

void pvr_wddm_winsys_free_list_destroy(struct pvr_winsys_free_list *free_list)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(free_list->ws);
   struct pvr_wddm_winsys_free_list *wfl =
      to_pvr_wddm_winsys_free_list(free_list);

   if (wfl->handle)
      (void)SunxiWddmFreeListDestroy(wddm_ws->adapter, wfl->handle);

   vk_free(wddm_ws->base.alloc, wfl);
}

/* ---- HWRT Dataset ---- */

static uint64_t wddm_get_cr_multisamplectl_val(uint32_t samples, bool y_flip)
{
   static const struct {
      uint8_t x[8];
      uint8_t y[8];
   } sample_positions[4] = {
      { .x = { 8 }, .y = { 8 } },
      { .x = { 12, 4 }, .y = { 12, 4 } },
      { .x = { 6, 14, 2, 10 }, .y = { 2, 6, 10, 14 } },
      { .x = { 9, 7, 13, 5, 3, 1, 11, 15 },
        .y = { 5, 11, 9, 3, 13, 7, 15, 1 } },
   };
   uint64_t val = 0ULL;
   uint8_t idx = util_fast_log2(samples);
   assert(idx < ARRAY_SIZE(sample_positions));

   pvr_csb_pack (&val, CR_PPP_MULTISAMPLECTL, v) {
      switch (samples) {
      case 8:
         v.msaa_x7 = sample_positions[idx].x[7];
         v.msaa_x6 = sample_positions[idx].x[6];
         v.msaa_x5 = sample_positions[idx].x[5];
         v.msaa_x4 = sample_positions[idx].x[4];
         v.msaa_y7 = y_flip ? 16u - sample_positions[idx].y[7] : sample_positions[idx].y[7];
         v.msaa_y6 = y_flip ? 16u - sample_positions[idx].y[6] : sample_positions[idx].y[6];
         v.msaa_y5 = y_flip ? 16u - sample_positions[idx].y[5] : sample_positions[idx].y[5];
         v.msaa_y4 = y_flip ? 16u - sample_positions[idx].y[4] : sample_positions[idx].y[4];
         FALLTHROUGH;
      case 4:
         v.msaa_x3 = sample_positions[idx].x[3];
         v.msaa_x2 = sample_positions[idx].x[2];
         v.msaa_y3 = y_flip ? 16u - sample_positions[idx].y[3] : sample_positions[idx].y[3];
         v.msaa_y2 = y_flip ? 16u - sample_positions[idx].y[2] : sample_positions[idx].y[2];
         FALLTHROUGH;
      case 2:
         v.msaa_x1 = sample_positions[idx].x[1];
         v.msaa_y1 = y_flip ? 16u - sample_positions[idx].y[1] : sample_positions[idx].y[1];
         FALLTHROUGH;
      case 1:
      default:
         v.msaa_x0 = sample_positions[idx].x[0];
         v.msaa_y0 = y_flip ? 16u - sample_positions[idx].y[0] : sample_positions[idx].y[0];
         break;
      }
   }
   return val;
}

static uint32_t wddm_get_cr_isp_mtile_size_val(const struct pvr_device_info *dev_info,
                                               const struct pvr_rt_mtile_info *mtile_info,
                                               uint32_t samples)
{
   uint32_t spp = PVR_GET_FEATURE_VALUE(dev_info, isp_samples_per_pixel, 1);
   uint32_t isp_mtile_size = 0u;
   pvr_csb_pack (&isp_mtile_size, CR_ISP_MTILE_SIZE, value) {
      value.x = mtile_info->mtile_x1;
      value.y = mtile_info->mtile_y1;
      if (spp == 1) {
         if (samples >= 4) value.x <<= 1;
         if (samples >= 2) value.y <<= 1;
      } else if (spp == 2) {
         if (samples >= 8) value.x <<= 1;
         if (samples >= 4) value.y <<= 1;
      } else if (spp == 4) {
         if (samples >= 8) value.y <<= 1;
      }
   }
   return isp_mtile_size;
}

static uint32_t wddm_get_ppp_screen_val(uint32_t width, uint32_t height)
{
   uint32_t val = 0u;
   pvr_csb_pack (&val, CR_PPP_SCREEN, state) {
      state.pixxmax = width - 1;
      state.pixymax = height - 1;
   }
   return val;
}

VkResult PVR_PER_ARCH(wddm_render_target_dataset_create)(
   struct pvr_winsys *ws,
   const struct pvr_winsys_rt_dataset_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_rt_dataset **const rt_dataset_out)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ws);
   struct pvr_wddm_winsys_free_list *local_fl =
      to_pvr_wddm_winsys_free_list(create_info->local_free_list);
   struct pvr_wddm_winsys_rt_dataset *wrt = vk_zalloc(
      ws->alloc, sizeof(*wrt), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!wrt)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct pvr_rt_mtile_info mtile_info;
   pvr_arch_rt_mtile_info_init(dev_info,
                               &mtile_info,
                               create_info->width,
                               create_info->height,
                               create_info->samples);

   uint32_t te_aa = 0u, te_mtile1 = 0u, te_mtile2 = 0u, te_screen = 0u;
   uint32_t spp = PVR_GET_FEATURE_VALUE(dev_info, isp_samples_per_pixel, 1);
   pvr_csb_pack (&te_aa, CR_TE_AA, v) {
      if (spp == 1) {
         if (create_info->samples >= 2) v.y = true;
         if (create_info->samples >= 4) v.x = true;
      } else if (spp == 2) {
         if (create_info->samples >= 2) v.x2 = true;
         if (create_info->samples >= 4) v.y = true;
         if (create_info->samples >= 8) v.x = true;
      } else if (spp == 4) {
         if (create_info->samples >= 2) v.x2 = true;
         if (create_info->samples >= 4) v.y2 = true;
         if (create_info->samples >= 8) v.y = true;
      }
   }
   pvr_csb_pack (&te_mtile1, CR_TE_MTILE1, v) {
      v.x1 = mtile_info.mtile_x1;
      if (!PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format)) {
         v.x2 = mtile_info.mtile_x2;
         v.x3 = mtile_info.mtile_x3;
      }
   }
   pvr_csb_pack (&te_mtile2, CR_TE_MTILE2, v) {
      v.y1 = mtile_info.mtile_y1;
      if (!PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format)) {
         v.y2 = mtile_info.mtile_y2;
         v.y3 = mtile_info.mtile_y3;
      }
   }
   pvr_csb_pack (&te_screen, CR_TE_SCREEN, v) {
      v.xmax = mtile_info.x_tile_max;
      v.ymax = mtile_info.y_tile_max;
   }

   SUNXI_GPU_ESC_HWRT_CREATE req;
   memset(&req, 0, sizeof(req));
   req.vm_handle = wddm_ws->vm_handle;
   req.local_freelist_handle = local_fl->handle;
   req.global_freelist_handle = local_fl->parent ? local_fl->parent->handle : 0u;
   req.max_rts = create_info->layers ? create_info->layers : 1u;
   req.screen_pixel_max = wddm_get_ppp_screen_val(create_info->width, create_info->height);
   req.multi_sample_ctl = wddm_get_cr_multisamplectl_val(create_info->samples, false);
   req.flipped_multi_sample_ctl = wddm_get_cr_multisamplectl_val(create_info->samples, true);
   req.tpc_stride = create_info->tpc_stride;
   req.tpc_size = create_info->tpc_size;
   req.te_screen = te_screen;
   req.mtile_stride = mtile_info.mtile_x1 * mtile_info.mtile_y1;
   req.teaa = te_aa;
   req.te_mtile1 = te_mtile1;
   req.te_mtile2 = te_mtile2;
   req.isp_merge_lower_x = create_info->isp_merge_lower_x;
   req.isp_merge_lower_y = create_info->isp_merge_lower_y;
   req.isp_merge_upper_x = create_info->isp_merge_upper_x;
   req.isp_merge_upper_y = create_info->isp_merge_upper_y;
   req.isp_merge_scale_x = create_info->isp_merge_scale_x;
   req.isp_merge_scale_y = create_info->isp_merge_scale_y;
   req.rgn_header_size = (uint32_t)create_info->rgn_header_size;
   req.isp_mtile_size =
      wddm_get_cr_isp_mtile_size_val(dev_info, &mtile_info, create_info->samples);
   req.vheap_table_dev_addr = create_info->vheap_table_dev_addr.addr;
   req.tail_ptrs_dev_addr = create_info->tpc_dev_addr.addr;
   req.rtc_dev_addr = create_info->rtc_dev_addr.addr;
   for (uint32_t i = 0; i < 2; i++) {
      req.pm_mlist_dev_addr[i] = create_info->rt_datas[i].pm_mlist_dev_addr.addr;
      req.macrotile_array_dev_addr[i] =
         create_info->rt_datas[i].macrotile_array_dev_addr.addr;
      req.rgn_header_dev_addr[i] =
         create_info->rt_datas[i].rgn_header_dev_addr.addr;
   }

   int32_t st = SunxiWddmHwrtCreate(wddm_ws->adapter, &req);
   if (st != 0 || req.hwrt_handle == 0u) {
      vk_free(ws->alloc, wrt);
      return vk_errorf(NULL,
                       VK_ERROR_INITIALIZATION_FAILED,
                       "SunxiWddmHwrtCreate failed (0x%08x)",
                       (uint32_t)st);
   }

   wrt->base.ws = ws;
   wrt->handle = req.hwrt_handle;
   *rt_dataset_out = &wrt->base;
   return VK_SUCCESS;
}

void pvr_wddm_render_target_dataset_destroy(
   struct pvr_winsys_rt_dataset *rt_dataset)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(rt_dataset->ws);
   struct pvr_wddm_winsys_rt_dataset *wrt =
      to_pvr_wddm_winsys_rt_dataset(rt_dataset);

   if (wrt->handle)
      (void)SunxiWddmHwrtDestroy(wddm_ws->adapter, wrt->handle);

   vk_free(wddm_ws->base.alloc, wrt);
}

/* ---- Compute Context & Submit (CDM) ---- */

VkResult pvr_wddm_winsys_compute_ctx_create(
   struct pvr_winsys *ws,
   const struct pvr_winsys_compute_ctx_create_info *create_info,
   UNUSED const struct pvr_device_info *dev_info,
   struct pvr_winsys_compute_ctx **const ctx_out)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ws);
   struct pvr_wddm_winsys_compute_ctx *wctx = vk_zalloc(
      ws->alloc, sizeof(*wctx), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!wctx)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint64_t cdm_state[7];
   const struct pvr_rogue_winsys_compute_ctx_static_state *ss = &create_info->static_state.rogue;
   cdm_state[0] = ss->cdm_ctx_store_pds0;
   cdm_state[1] = ss->cdm_ctx_store_pds1;
   cdm_state[2] = ss->cdm_ctx_terminate_pds;
   cdm_state[3] = ss->cdm_ctx_terminate_pds1;
   cdm_state[4] = ss->cdm_ctx_resume_pds0;
   cdm_state[5] = ss->cdm_ctx_store_pds0_b;
   cdm_state[6] = ss->cdm_ctx_resume_pds0_b;

   uint32_t handle = 0u;
   int32_t st = SunxiWddmCtxCreateEx(wddm_ws->adapter,
                                     wddm_ws->vm_handle,
                                     2u /* Compute/CDM */,
                                     pvr_wddm_from_winsys_priority(create_info->priority),
                                     0ull,
                                     cdm_state,
                                     (uint32_t)sizeof(cdm_state),
                                     &handle);
   if (st != 0 || handle == 0u) {
      vk_free(ws->alloc, wctx);
      return vk_errorf(NULL,
                       VK_ERROR_INITIALIZATION_FAILED,
                       "SunxiWddmCtxCreate(CDM) failed (0x%08x)",
                       (uint32_t)st);
   }

   wctx->base.ws = ws;
   wctx->handle = handle;
   *ctx_out = &wctx->base;
   return VK_SUCCESS;
}

void pvr_wddm_winsys_compute_ctx_destroy(struct pvr_winsys_compute_ctx *ctx)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ctx->ws);
   struct pvr_wddm_winsys_compute_ctx *wctx =
      to_pvr_wddm_winsys_compute_ctx(ctx);

   if (wctx->handle)
      (void)SunxiWddmCtxDestroy(wddm_ws->adapter, wctx->handle);

   vk_free(wddm_ws->base.alloc, wctx);
}

static uint32_t
wddm_compute_cmd_stream_load(struct rogue_fwif_cmd_compute *const cmd,
                             const uint8_t *const stream,
                             const uint32_t stream_len,
                             const struct pvr_device_info *const dev_info)
{
   const uint32_t *stream_ptr = (const uint32_t *)stream;
   struct rogue_fwif_cdm_regs *const regs = &cmd->regs;
   uint32_t main_stream_len =
      pvr_csb_unpack((const uint64_t *)stream_ptr, KMD_STREAM_HDR).length;

   stream_ptr += pvr_cmd_length(KMD_STREAM_HDR);

   memcpy(&regs->tpu_border_colour_table, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_TPU_BORDER_COLOUR_TABLE_CDM);

   memcpy(&regs->cdm_ctrl_stream_base, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_CDM_CTRL_STREAM_BASE);

   memcpy(&regs->cdm_context_state_base_addr, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_CDM_CONTEXT_STATE_BASE);

   regs->cdm_resume_pds1 = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_CDM_CONTEXT_PDS1);

   if (PVR_HAS_FEATURE(dev_info, compute_morton_capable)) {
      regs->cdm_item = *stream_ptr;
      stream_ptr += pvr_cmd_length(CR_CDM_ITEM);
   }
   if (PVR_HAS_FEATURE(dev_info, cluster_grouping)) {
      regs->compute_cluster = *stream_ptr;
      stream_ptr += pvr_cmd_length(CR_COMPUTE_CLUSTER);
   }
   if (PVR_HAS_FEATURE(dev_info, tpu_dm_global_registers)) {
      regs->tpu_tag_cdm_ctrl = *stream_ptr;
      stream_ptr++;
   }
   if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      cmd->execute_count = *stream_ptr;
      stream_ptr++;
   }

   assert((const uint8_t *)stream_ptr - stream <= stream_len);
   return main_stream_len;
}

VkResult PVR_PER_ARCH(wddm_winsys_compute_submit)(
   const struct pvr_winsys_compute_ctx *ctx,
   const struct pvr_winsys_compute_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ctx->ws);
   const struct pvr_wddm_winsys_compute_ctx *wctx =
      to_pvr_wddm_winsys_compute_ctx(ctx);

   if (submit_info->timestamp_result_bo) {
      assert(wddm_ws->base.features.timestamp_buffer);

      if (submit_info->wait) {
         uint64_t fences[PVR_WDDM_SYNC_MAX_FENCES];
         uint32_t count = 0u;
         uint64_t max_fence = 0ULL;
         (void)pvr_wddm_sync_collect_fences(submit_info->wait, wddm_ws, fences,
                                            &count, PVR_WDDM_SYNC_MAX_FENCES,
                                            &max_fence);
         if (max_fence != 0ULL) {
            uint64_t completed = 0ULL;
            int32_t wst = SunxiWddmFenceWait(wddm_ws->adapter, max_fence, 5000u,
                                             &completed);
            pvr_wddm_note_completed(wddm_ws, completed);
            if (wst != 0) {
               mesa_loge("pvr-wddm: timestamp wait fence=%" PRIu64 " completed=%" PRIu64 " NTSTATUS 0x%08x -> DEVICE_LOST",
                         max_fence, completed, (uint32_t)wst);
               return vk_error(NULL, VK_ERROR_DEVICE_LOST);
            }
         }
      }

      struct pvr_winsys_bo *res_bo =
         (struct pvr_winsys_bo *)submit_info->timestamp_result_bo;
      struct pvr_winsys_bo *avail_bo =
         (struct pvr_winsys_bo *)submit_info->timestamp_available_bo;
      if (!res_bo->map) {
         VkResult mr = pvr_wddm_winsys_buffer_map(res_bo, NULL);
         if (mr != VK_SUCCESS)
            return mr;
      }
      if (avail_bo && !avail_bo->map) {
         VkResult mr = pvr_wddm_winsys_buffer_map(avail_bo, NULL);
         if (mr != VK_SUCCESS)
            return mr;
      }

      const uint64_t ts_ns = (uint64_t)os_time_get_nano();
      if (submit_info->timestamp_result_offset + sizeof(uint64_t) <= res_bo->size) {
         uint64_t *dst = (uint64_t *)((uint8_t *)res_bo->map +
                                      submit_info->timestamp_result_offset);
         __atomic_store_n(dst, ts_ns, __ATOMIC_RELEASE);
      }
      if (avail_bo &&
          submit_info->timestamp_available_offset + sizeof(uint32_t) <= avail_bo->size) {
         uint32_t *avail = (uint32_t *)((uint8_t *)avail_bo->map +
                                        submit_info->timestamp_available_offset);
         __atomic_store_n(avail, 1u, __ATOMIC_RELEASE);
      }

      if (signal_sync)
         pvr_wddm_sync_set_fence(signal_sync, wddm_ws, 0ULL);

      return VK_SUCCESS;
   }

   struct rogue_fwif_cmd_compute cmd;
   memset(&cmd, 0, sizeof(cmd));
   cmd.cmn.frame_num = submit_info->frame_num;

   uint32_t main_len = wddm_compute_cmd_stream_load(
      &cmd, submit_info->fw_stream, submit_info->fw_stream_len, dev_info);
   if (main_len < submit_info->fw_stream_len) {
      const uint32_t *ext = (const uint32_t *)(submit_info->fw_stream + main_len);
      struct ROGUE_KMD_STREAM_EXTHDR_COMPUTE0 h0 =
         pvr_csb_unpack(ext, KMD_STREAM_EXTHDR_COMPUTE0);
      ext += pvr_cmd_length(KMD_STREAM_EXTHDR_COMPUTE0);
      if (h0.has_brn49927)
         cmd.regs.tpu = *ext;
   }

   if (submit_info->flags.prevent_all_overlap)
      cmd.flags |= ROGUE_FWIF_COMPUTE_FLAG_PREVENT_ALL_OVERLAP;
   if (submit_info->flags.use_single_core)
      cmd.flags |= ROGUE_FWIF_COMPUTE_FLAG_SINGLE_CORE;

   SUNXI_GPU_ESC_SUBMIT sub;
   memset(&sub, 0, sizeof(sub));
   sub.ctx_handle = wctx->handle;
   sub.dm = SunxiGpuDmCdm;
   sub.ext_job_ref = submit_info->job_num;
   sub.cmd_bytes = (uint32_t)sizeof(cmd);
   if (signal_sync && pvr_sync_type_is_wddm_sync(signal_sync->type) &&
       to_wddm_sync(signal_sync)->shared != NULL) {
      sub.flags |= SUNXI_GPU_SUBMIT_FLAG_RAW_KMD_FENCE;
   }

   uint64_t sig_fence = 0ULL;
   int32_t st = wddm_submit_with_syncs(wddm_ws, &sub, &cmd, NULL,
                                       submit_info->wait, NULL, &sig_fence);
   if (st != 0) {
      mesa_loge("pvr-wddm: SunxiWddmSubmit(CDM) failed 0x%08x -> DEVICE_LOST", (uint32_t)st);
      return vk_errorf(NULL,
                       VK_ERROR_DEVICE_LOST,
                       "SunxiWddmSubmit(CDM) failed (0x%08x)",
                       (uint32_t)st);
   }

   if (signal_sync)
      pvr_wddm_sync_set_fence(signal_sync, wddm_ws, sig_fence);

   return VK_SUCCESS;
}

/* ---- Transfer Context & Submit (TQ_3D on FRAG DM) ---- */

VkResult pvr_wddm_winsys_transfer_ctx_create(
   struct pvr_winsys *ws,
   const struct pvr_winsys_transfer_ctx_create_info *create_info,
   struct pvr_winsys_transfer_ctx **const ctx_out)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ws);
   struct pvr_wddm_winsys_transfer_ctx *wctx = vk_zalloc(
      ws->alloc, sizeof(*wctx), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!wctx)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint32_t handle = 0u;
   int32_t st = SunxiWddmCtxCreate(wddm_ws->adapter,
                                   wddm_ws->vm_handle,
                                   4u /* TransferFrag (TQ_3D on FRAG DM) */,
                                   pvr_wddm_from_winsys_priority(create_info->priority),
                                   &handle);
   if (st != 0 || handle == 0u) {
      vk_free(ws->alloc, wctx);
      return vk_errorf(NULL,
                       VK_ERROR_INITIALIZATION_FAILED,
                       "SunxiWddmCtxCreate(TQ_3D) failed (0x%08x)",
                       (uint32_t)st);
   }

   wctx->base.ws = ws;
   wctx->handle = handle;
   *ctx_out = &wctx->base;
   return VK_SUCCESS;
}

void pvr_wddm_winsys_transfer_ctx_destroy(struct pvr_winsys_transfer_ctx *ctx)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ctx->ws);
   struct pvr_wddm_winsys_transfer_ctx *wctx =
      to_pvr_wddm_winsys_transfer_ctx(ctx);

   if (wctx->handle)
      (void)SunxiWddmCtxDestroy(wddm_ws->adapter, wctx->handle);

   vk_free(wddm_ws->base.alloc, wctx);
}

static void
wddm_transfer_cmd_stream_load(struct rogue_fwif_cmd_transfer *const cmd,
                              const uint8_t *const stream,
                              const uint32_t stream_len,
                              const struct pvr_device_info *const dev_info)
{
   const uint32_t *stream_ptr = (const uint32_t *)stream;
   struct rogue_fwif_transfer_regs *const regs = &cmd->regs;

   stream_ptr += pvr_cmd_length(KMD_STREAM_HDR);

   memcpy(&regs->pds_bgnd0_base, stream_ptr, sizeof(regs->pds_bgnd0_base));
   stream_ptr += pvr_cmd_length(CR_PDS_BGRND0_BASE);

   memcpy(&regs->pds_bgnd1_base, stream_ptr, sizeof(regs->pds_bgnd1_base));
   stream_ptr += pvr_cmd_length(CR_PDS_BGRND1_BASE);

   memcpy(&regs->pds_bgnd3_sizeinfo, stream_ptr, sizeof(regs->pds_bgnd3_sizeinfo));
   stream_ptr += pvr_cmd_length(CR_PDS_BGRND3_SIZEINFO);

   memcpy(&regs->isp_mtile_base, stream_ptr, sizeof(regs->isp_mtile_base));
   stream_ptr += pvr_cmd_length(CR_ISP_MTILE_BASE);

   memcpy(regs->pbe_wordx_mrty, stream_ptr, sizeof(regs->pbe_wordx_mrty));
   stream_ptr += 9U * 2U;

   regs->isp_bgobjvals = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_ISP_BGOBJVALS);

   regs->usc_pixel_output_ctrl = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_USC_PIXEL_OUTPUT_CTRL);

   regs->usc_clear_register0 = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_USC_CLEAR_REGISTER);

   regs->usc_clear_register1 = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_USC_CLEAR_REGISTER);

   regs->usc_clear_register2 = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_USC_CLEAR_REGISTER);

   regs->usc_clear_register3 = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_USC_CLEAR_REGISTER);

   regs->isp_mtile_size = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_ISP_MTILE_SIZE);

   regs->isp_render_origin = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_ISP_RENDER_ORIGIN);

   regs->isp_ctl = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_ISP_CTL);

   regs->isp_aa = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_ISP_AA);

   regs->event_pixel_pds_info = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_EVENT_PIXEL_PDS_INFO);

   regs->event_pixel_pds_code = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_EVENT_PIXEL_PDS_CODE);

   regs->event_pixel_pds_data = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_EVENT_PIXEL_PDS_DATA);

   regs->isp_render = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_ISP_RENDER);

   regs->isp_rgn = *stream_ptr;
   stream_ptr++;

   if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      regs->frag_screen = *stream_ptr;
      stream_ptr++;
   }

   assert((const uint8_t *)stream_ptr - stream <= stream_len);
}

VkResult PVR_PER_ARCH(wddm_winsys_transfer_submit)(
   const struct pvr_winsys_transfer_ctx *ctx,
   const struct pvr_winsys_transfer_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ctx->ws);
   const struct pvr_wddm_winsys_transfer_ctx *wctx =
      to_pvr_wddm_winsys_transfer_ctx(ctx);

   uint64_t last_sig = 0ULL;
   const bool can_batch =
      (wddm_ws->dev_query.hdr.reserved & SUNXI_GPU_DEV_CAP_BATCH) != 0u;
   const uint32_t max_batch =
      MIN2(SUNXI_GPU_SUBMIT_BATCH_MAX_CMDS,
           (uint32_t)(SUNXI_GPU_SUBMIT_BATCH_MAX_BYTES / sizeof(struct rogue_fwif_cmd_transfer)));

   uint32_t i = 0;
   while (i < submit_info->cmd_count) {
      const uint32_t rem = submit_info->cmd_count - i;
      const uint32_t n = (can_batch && rem > 1u && max_batch > 1u) ? MIN2(rem, max_batch) : 1u;
      struct rogue_fwif_cmd_transfer cmds[SUNXI_GPU_SUBMIT_BATCH_MAX_CMDS];
      memset(cmds, 0, n * sizeof(cmds[0]));

      for (uint32_t k = 0; k < n; k++) {
         cmds[k].cmn.frame_num = submit_info->frame_num;
         wddm_transfer_cmd_stream_load(&cmds[k],
                                       submit_info->cmds[i + k].fw_stream,
                                       submit_info->cmds[i + k].fw_stream_len,
                                       dev_info);
         if (submit_info->cmds[i + k].flags.use_single_core)
            cmds[k].flags |= ROGUE_FWIF_CMDTRANSFER_SINGLE_CORE;
      }

      SUNXI_GPU_ESC_SUBMIT sub;
      memset(&sub, 0, sizeof(sub));
      sub.ctx_handle = wctx->handle;
      sub.dm = SunxiGpuDmTq3d;
      sub.ext_job_ref = submit_info->job_num;
      if (n > 1u) {
         sub.flags |= SUNXI_GPU_SUBMIT_FLAG_BATCH;
         sub.cmd_bytes = n * (uint32_t)sizeof(cmds[0]);
         sub.frag_bytes = (uint32_t)sizeof(cmds[0]);
      } else {
         sub.cmd_bytes = (uint32_t)sizeof(cmds[0]);
      }

      if (signal_sync && pvr_sync_type_is_wddm_sync(signal_sync->type) &&
          to_wddm_sync(signal_sync)->shared != NULL) {
         sub.flags |= SUNXI_GPU_SUBMIT_FLAG_RAW_KMD_FENCE;
      }

      int32_t st;
      if (i == 0u) {
         st = wddm_submit_with_syncs(wddm_ws, &sub, cmds, NULL,
                                     submit_info->wait, NULL, &last_sig);
      } else {
         sub.wait_fence = last_sig;
         const bool has_completed =
            (wddm_ws->dev_query.hdr.reserved & SUNXI_GPU_DEV_CAP_SUBMIT_COMPLETED) != 0u;
         uint64_t completed = 0ULL;
         st = SunxiWddmSubmitEx(wddm_ws->adapter, &sub, cmds, NULL, &last_sig,
                                has_completed ? &completed : NULL);
         if (st == 0 && has_completed)
            pvr_wddm_note_completed(wddm_ws, completed);
      }
      if (st != 0) {
         mesa_loge("pvr-wddm: SunxiWddmSubmit(TQ_3D) failed 0x%08x -> DEVICE_LOST", (uint32_t)st);
         return vk_errorf(NULL,
                          VK_ERROR_DEVICE_LOST,
                          "SunxiWddmSubmit(TQ_3D) failed (0x%08x)",
                          (uint32_t)st);
      }
      i += n;
   }

   if (signal_sync)
      pvr_wddm_sync_set_fence(signal_sync, wddm_ws, last_sig);

   return VK_SUCCESS;
}

/* ---- Render Context & Submit (GEOM + FRAG) ---- */

VkResult pvr_wddm_winsys_render_ctx_create(
   struct pvr_winsys *ws,
   struct pvr_winsys_render_ctx_create_info *create_info,
   UNUSED const struct pvr_device_info *dev_info,
   struct pvr_winsys_render_ctx **const ctx_out)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ws);
   struct pvr_wddm_winsys_render_ctx *wctx = vk_zalloc(
      ws->alloc, sizeof(*wctx), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!wctx)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint64_t geom_state[23];
   memset(geom_state, 0, sizeof(geom_state));
   const struct pvr_rogue_winsys_render_ctx_static_state *ss = &create_info->static_state.rogue;
   geom_state[0] = ss->vdm_ctx_state_base_addr;
   geom_state[1] = 0ull;
   geom_state[2] = ss->geom_ctx_state_base_addr;
   for (unsigned i = 0; i < 2u; ++i) {
      uint64_t *dst = geom_state + 3u + 10u * i;
      dst[0] = ss->geom_state[i].vdm_ctx_store_task0;
      dst[1] = ss->geom_state[i].vdm_ctx_store_task1;
      dst[2] = ss->geom_state[i].vdm_ctx_store_task2;
      dst[3] = ss->geom_state[i].vdm_ctx_resume_task0;
      dst[4] = ss->geom_state[i].vdm_ctx_resume_task1;
      dst[5] = ss->geom_state[i].vdm_ctx_resume_task2;
   }

   uint32_t handle = 0u;
   int32_t st = SunxiWddmCtxCreateEx(wddm_ws->adapter,
                                     wddm_ws->vm_handle,
                                     1u /* Render (GEOM+FRAG) */,
                                     pvr_wddm_from_winsys_priority(create_info->priority),
                                     create_info->vdm_callstack_addr.addr,
                                     geom_state,
                                     (uint32_t)sizeof(geom_state),
                                     &handle);
   if (st != 0 || handle == 0u) {
      vk_free(ws->alloc, wctx);
      return vk_errorf(NULL,
                       VK_ERROR_INITIALIZATION_FAILED,
                       "SunxiWddmCtxCreate(Render) failed (0x%08x)",
                       (uint32_t)st);
   }

   wctx->base.ws = ws;
   wctx->handle = handle;
   *ctx_out = &wctx->base;
   return VK_SUCCESS;
}

void pvr_wddm_winsys_render_ctx_destroy(struct pvr_winsys_render_ctx *ctx)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ctx->ws);
   struct pvr_wddm_winsys_render_ctx *wctx =
      to_pvr_wddm_winsys_render_ctx(ctx);

   if (wctx->handle)
      (void)SunxiWddmCtxDestroy(wddm_ws->adapter, wctx->handle);

   vk_free(wddm_ws->base.alloc, wctx);
}

static uint32_t
wddm_geometry_cmd_stream_load(struct rogue_fwif_cmd_ta *const cmd,
                              const uint8_t *const stream,
                              const uint32_t stream_len)
{
   const uint32_t *stream_ptr = (const uint32_t *)stream;
   struct rogue_fwif_ta_regs *const regs = &cmd->regs;
   uint32_t main_stream_len =
      pvr_csb_unpack((const uint64_t *)stream_ptr, KMD_STREAM_HDR).length;

   stream_ptr += pvr_cmd_length(KMD_STREAM_HDR);

   memcpy(&regs->vdm_ctrl_stream_base, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_VDM_CTRL_STREAM_BASE);

   memcpy(&regs->tpu_border_colour_table, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_TPU_BORDER_COLOUR_TABLE_VDM);

   regs->ppp_ctrl = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_PPP_CTRL);

   regs->te_psg = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_TE_PSG);

   regs->vdm_context_resume_task0_size = *stream_ptr;
   stream_ptr += pvr_cmd_length(VDMCTRL_PDS_STATE0);

   regs->view_idx = *stream_ptr;
   stream_ptr++;

   assert((const uint8_t *)stream_ptr - stream <= stream_len);
   return main_stream_len;
}

static uint32_t
wddm_fragment_cmd_stream_load(struct rogue_fwif_cmd_3d *const cmd,
                              const uint8_t *const stream,
                              const uint32_t stream_len,
                              const struct pvr_device_info *const dev_info)
{
   const uint32_t *stream_ptr = (const uint32_t *)stream;
   struct rogue_fwif_3d_regs *const regs = &cmd->regs;
   uint32_t main_stream_len =
      pvr_csb_unpack((const uint64_t *)stream_ptr, KMD_STREAM_HDR).length;

   stream_ptr += pvr_cmd_length(KMD_STREAM_HDR);

   memcpy(&regs->isp_scissor_base, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_ISP_SCISSOR_BASE);

   memcpy(&regs->isp_dbias_base, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_ISP_DBIAS_BASE);

   memcpy(&regs->isp_oclqry_base, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_ISP_OCLQRY_BASE);

   memcpy(&regs->isp_zlsctl, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_ISP_ZLSCTL);

   memcpy(&regs->isp_zload_store_base, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_ISP_ZLOAD_BASE);

   memcpy(&regs->isp_stencil_load_store_base, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_ISP_STENCIL_LOAD_BASE);

   if (PVR_HAS_FEATURE(dev_info, requires_fb_cdc_zls_setup)) {
      memcpy(&regs->fb_cdc_zls, stream_ptr, sizeof(uint64_t));
      stream_ptr += 2U;
   }

   memcpy(regs->pbe_word, stream_ptr, sizeof(regs->pbe_word));
   stream_ptr += 8U * 3U * 2U;

   memcpy(&regs->tpu_border_colour_table, stream_ptr, sizeof(uint64_t));
   stream_ptr += pvr_cmd_length(CR_TPU_BORDER_COLOUR_TABLE_PDM);

   memcpy(regs->pds_bgnd, stream_ptr, sizeof(regs->pds_bgnd));
   stream_ptr += 3U * 2U;

   memcpy(regs->pds_pr_bgnd, stream_ptr, sizeof(regs->pds_pr_bgnd));
   stream_ptr += 3U * 2U;

   memcpy(regs->usc_clear_register, stream_ptr, sizeof(regs->usc_clear_register));
   stream_ptr += 8U;

   regs->usc_pixel_output_ctrl = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_USC_PIXEL_OUTPUT_CTRL);

   regs->isp_bgobjdepth = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_ISP_BGOBJDEPTH);

   regs->isp_bgobjvals = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_ISP_BGOBJVALS);

   regs->isp_aa = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_ISP_AA);

   regs->isp_ctl = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_ISP_CTL);

   regs->event_pixel_pds_info = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_EVENT_PIXEL_PDS_INFO);

   if (PVR_HAS_FEATURE(dev_info, cluster_grouping)) {
      regs->pixel_phantom = *stream_ptr;
      stream_ptr++;
   }

   regs->view_idx = *stream_ptr;
   stream_ptr++;

   regs->event_pixel_pds_data = *stream_ptr;
   stream_ptr += pvr_cmd_length(CR_EVENT_PIXEL_PDS_DATA);

   if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      regs->isp_oclqry_stride = *stream_ptr;
      stream_ptr++;
   }

   if (PVR_HAS_FEATURE(dev_info, zls_subtile)) {
      regs->isp_zls_pixels = *stream_ptr;
      stream_ptr += pvr_cmd_length(CR_ISP_ZLS_PIXELS);
   }

   cmd->zls_stride = *stream_ptr;
   stream_ptr++;

   cmd->sls_stride = *stream_ptr;
   stream_ptr++;

   if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      cmd->execute_count = *stream_ptr;
      stream_ptr++;
   }

   assert((const uint8_t *)stream_ptr - stream <= stream_len);
   return main_stream_len;
}

VkResult PVR_PER_ARCH(wddm_winsys_render_submit)(
   const struct pvr_winsys_render_ctx *ctx,
   const struct pvr_winsys_render_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync_geom,
   struct vk_sync *signal_sync_frag)
{
   struct pvr_wddm_winsys *wddm_ws = to_pvr_wddm_winsys(ctx->ws);
   const struct pvr_wddm_winsys_render_ctx *wctx =
      to_pvr_wddm_winsys_render_ctx(ctx);
   const struct pvr_wddm_winsys_rt_dataset *wrt =
      to_pvr_wddm_winsys_rt_dataset(submit_info->rt_dataset);

   struct rogue_fwif_cmd_ta geom_cmd;
   memset(&geom_cmd, 0, sizeof(geom_cmd));
   geom_cmd.cmd_shared.cmn.frame_num = submit_info->frame_num;

   uint32_t g_main = wddm_geometry_cmd_stream_load(
      &geom_cmd, submit_info->geometry.fw_stream, submit_info->geometry.fw_stream_len);
   if (g_main < submit_info->geometry.fw_stream_len) {
      const uint32_t *ext = (const uint32_t *)(submit_info->geometry.fw_stream + g_main);
      struct ROGUE_KMD_STREAM_EXTHDR_GEOM0 h0 =
         pvr_csb_unpack(ext, KMD_STREAM_EXTHDR_GEOM0);
      ext += pvr_cmd_length(KMD_STREAM_EXTHDR_GEOM0);
      if (h0.has_brn49927)
         geom_cmd.regs.tpu = *ext;
   }
   if (submit_info->geometry.flags.is_first_geometry)
      geom_cmd.flags |= ROGUE_FWIF_TAFLAGS_FIRSTKICK;
   if (submit_info->geometry.flags.is_last_geometry)
      geom_cmd.flags |= ROGUE_FWIF_TAFLAGS_LASTKICK;
   if (submit_info->geometry.flags.use_single_core)
      geom_cmd.flags |= ROGUE_FWIF_TAFLAGS_SINGLE_CORE;

   struct rogue_fwif_cmd_3d frag_cmd;
   memset(&frag_cmd, 0, sizeof(frag_cmd));
   if (submit_info->has_fragment_job) {
      const struct pvr_winsys_fragment_state *fs = &submit_info->fragment;
      frag_cmd.cmd_shared.cmn.frame_num = submit_info->frame_num;
      uint32_t f_main = wddm_fragment_cmd_stream_load(
         &frag_cmd, fs->fw_stream, fs->fw_stream_len, dev_info);
      if (f_main < fs->fw_stream_len) {
         const uint32_t *ext = (const uint32_t *)(fs->fw_stream + f_main);
         struct ROGUE_KMD_STREAM_EXTHDR_FRAG0 h0 =
            pvr_csb_unpack(ext, KMD_STREAM_EXTHDR_FRAG0);
         ext += pvr_cmd_length(KMD_STREAM_EXTHDR_FRAG0);
         if (h0.has_brn49927)
            frag_cmd.regs.tpu = *ext;
      }
      if (fs->flags.has_depth_buffer)
         frag_cmd.flags |= ROGUE_FWIF_RENDERFLAGS_DEPTHBUFFER;
      if (fs->flags.has_stencil_buffer)
         frag_cmd.flags |= ROGUE_FWIF_RENDERFLAGS_STENCILBUFFER;
      if (fs->flags.prevent_cdm_overlap)
         frag_cmd.flags |= ROGUE_FWIF_RENDERFLAGS_PREVENT_CDM_OVERLAP;
      if (fs->flags.use_single_core)
         frag_cmd.flags |= ROGUE_FWIF_RENDERFLAGS_SINGLE_CORE;
      if (fs->flags.get_vis_results)
         frag_cmd.flags |= ROGUE_FWIF_RENDERFLAGS_GETVISRESULTS;
      if (fs->flags.has_spm_scratch_buffer)
         frag_cmd.flags |= ROGUE_FWIF_RENDERFLAGS_SPMSCRATCHBUFFER;
      if (fs->flags.disable_pixel_merging)
         frag_cmd.flags |= ROGUE_FWIF_RENDERFLAGS_DISABLE_PIXELMERGE;
   }

   SUNXI_GPU_ESC_SUBMIT sub;
   memset(&sub, 0, sizeof(sub));
   sub.ctx_handle = wctx->handle;
   sub.dm = SunxiGpuDmGeom;
   sub.hwrt_handle = wrt->handle;
   sub.hwrt_index = submit_info->rt_data_idx & 1u;
   sub.ext_job_ref = submit_info->job_num;
   sub.cmd_bytes = (uint32_t)sizeof(geom_cmd);

   const void *frag_ptr = NULL;
   const bool has_geom_fence =
      (wddm_ws->dev_query.hdr.reserved & SUNXI_GPU_DEV_CAP_GEOM_FENCE) != 0u;
   if (submit_info->has_fragment_job) {
      sub.flags |= SUNXI_GPU_SUBMIT_FLAG_COMBINED_GEOM_FRAG;
      if (has_geom_fence && signal_sync_geom)
         sub.flags |= SUNXI_GPU_SUBMIT_FLAG_GEOM_FENCE;
      sub.frag_bytes = (uint32_t)sizeof(frag_cmd);
      frag_ptr = &frag_cmd;
   }
   if ((signal_sync_geom && pvr_sync_type_is_wddm_sync(signal_sync_geom->type) &&
        to_wddm_sync(signal_sync_geom)->shared != NULL) ||
       (signal_sync_frag && pvr_sync_type_is_wddm_sync(signal_sync_frag->type) &&
        to_wddm_sync(signal_sync_frag)->shared != NULL)) {
      sub.flags |= SUNXI_GPU_SUBMIT_FLAG_RAW_KMD_FENCE;
   }

   uint64_t sig_fence = 0ULL;
   int32_t st = wddm_submit_with_syncs(
      wddm_ws, &sub, &geom_cmd, frag_ptr,
      submit_info->geometry.wait,
      submit_info->has_fragment_job ? submit_info->fragment.wait : NULL,
      &sig_fence);
   if (st != 0) {
      mesa_loge("pvr-wddm: SunxiWddmSubmit(Render) failed 0x%08x -> DEVICE_LOST", (uint32_t)st);
      return vk_errorf(NULL,
                       VK_ERROR_DEVICE_LOST,
                       "SunxiWddmSubmit(Render) failed (0x%08x)",
                       (uint32_t)st);
   }

   const uint64_t geom_fence =
      ((sub.flags & SUNXI_GPU_SUBMIT_FLAG_GEOM_FENCE) &&
       sig_fence > 1ULL && !(sig_fence & SUNXI_VIDSCH_FENCE_TAG))
         ? (sig_fence - 1ULL)
         : sig_fence;
   if (signal_sync_geom)
      pvr_wddm_sync_set_fence(signal_sync_geom, wddm_ws, geom_fence);
   if (signal_sync_frag)
      pvr_wddm_sync_set_fence(signal_sync_frag, wddm_ws, sig_fence);

   return VK_SUCCESS;
}
