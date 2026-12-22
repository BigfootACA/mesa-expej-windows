/* SPDX-License-Identifier: MIT */
#ifndef PVR_WDDM_H
#define PVR_WDDM_H

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#include "pvr_macros.h"
#include "pvr_types.h"
#include "pvr_winsys.h"
#include "util/macros.h"
#include "vk_sync.h"

#include "umd/sunxi_wddm_escape.h"
#include "gpu/pvr_mmu.h"

struct pvr_device_info;

struct pvr_wddm_winsys_heap {
   struct pvr_winsys_heap base;
};

struct pvr_wddm_winsys {
   struct pvr_winsys base;

   SUNXI_WDDM_ADAPTER *adapter;
   SUNXI_GPU_ESC_DEV_QUERY dev_query;
   uint32_t vm_handle;
   uint64_t bvnc;

   struct pvr_wddm_winsys_heap general_heap;
   struct pvr_wddm_winsys_heap pds_heap;
   struct pvr_wddm_winsys_heap rgn_hdr_heap;
   struct pvr_wddm_winsys_heap transfer_frag_heap;
   struct pvr_wddm_winsys_heap usc_heap;
   struct pvr_wddm_winsys_heap vis_test_heap;

   bool rgn_hdr_heap_present;

   struct pvr_winsys_vma *general_vma;
   struct pvr_winsys_vma *pds_vma;
   struct pvr_winsys_vma *usc_vma;

   uint64_t last_completed_fence;
};

#define to_pvr_wddm_winsys(ws) container_of(ws, struct pvr_wddm_winsys, base)

struct pvr_wddm_winsys_bo {
   struct pvr_winsys_bo base;
   uint32_t handle;
   uint32_t mmu_flags;
   int ref_count;
   uint64_t share_token;
   uint32_t wddm_kmt_res;
   uint32_t wddm_kmt_global;
   bool wddm_is_nt;
};

#define to_pvr_wddm_winsys_bo(bo) \
   container_of(bo, struct pvr_wddm_winsys_bo, base)

struct pvr_wddm_winsys_vma {
   struct pvr_winsys_vma base;
   bool is_carveout;
};

#define to_pvr_wddm_winsys_vma(vma) \
   container_of(vma, struct pvr_wddm_winsys_vma, base)

struct pvr_wddm_winsys_free_list {
   struct pvr_winsys_free_list base;
   uint32_t handle;
   struct pvr_wddm_winsys_free_list *parent;
};

#define to_pvr_wddm_winsys_free_list(fl) \
   container_of(fl, struct pvr_wddm_winsys_free_list, base)

struct pvr_wddm_winsys_rt_dataset {
   struct pvr_winsys_rt_dataset base;
   uint32_t handle;
};

#define to_pvr_wddm_winsys_rt_dataset(rt) \
   container_of(rt, struct pvr_wddm_winsys_rt_dataset, base)

struct pvr_wddm_winsys_render_ctx {
   struct pvr_winsys_render_ctx base;
   uint32_t handle;
};

#define to_pvr_wddm_winsys_render_ctx(ctx) \
   container_of(ctx, struct pvr_wddm_winsys_render_ctx, base)

struct pvr_wddm_winsys_compute_ctx {
   struct pvr_winsys_compute_ctx base;
   uint32_t handle;
};

#define to_pvr_wddm_winsys_compute_ctx(ctx) \
   container_of(ctx, struct pvr_wddm_winsys_compute_ctx, base)

struct pvr_wddm_winsys_transfer_ctx {
   struct pvr_winsys_transfer_ctx base;
   uint32_t handle;
};

#define to_pvr_wddm_winsys_transfer_ctx(ctx) \
   container_of(ctx, struct pvr_wddm_winsys_transfer_ctx, base)

#define PVR_WDDM_SYNC_MAX_FENCES SUNXI_GPU_SUBMIT_MAX_WAITS

struct pvr_wddm_shared_sync {
   uint32_t magic;
   uint32_t state;      /* 0 = unsignaled, 1 = signaled, 2 = fence pending */
   uint64_t fence_seq;
};

struct pvr_wddm_sync {
   struct vk_sync base;
   struct pvr_wddm_winsys *ws;
   bool signaled;
   uint32_t fence_count;
   uint64_t fences[PVR_WDDM_SYNC_MAX_FENCES];
   void *shmem_handle;
   struct pvr_wddm_shared_sync *shared;
};

extern const struct vk_sync_type pvr_wddm_sync_type;

void pvr_wddm_sync_finish(struct vk_device *device, struct vk_sync *sync);

static inline bool pvr_sync_type_is_wddm_sync(const struct vk_sync_type *type)
{
   return type->finish == pvr_wddm_sync_finish;
}

static inline struct pvr_wddm_sync *to_wddm_sync(struct vk_sync *sync)
{
   assert(!sync || pvr_sync_type_is_wddm_sync(sync->type));
   return container_of(sync, struct pvr_wddm_sync, base);
}

void pvr_wddm_note_completed(struct pvr_wddm_winsys *ws, uint64_t completed);
uint64_t pvr_wddm_get_completed(struct pvr_wddm_winsys *ws);

void pvr_wddm_sync_set_fences(struct vk_sync *sync,
                              struct pvr_wddm_winsys *ws,
                              const uint64_t *fences,
                              uint32_t count);
void pvr_wddm_sync_set_fence(struct vk_sync *sync,
                             struct pvr_wddm_winsys *ws,
                             uint64_t fence_seq);
bool pvr_wddm_sync_collect_fences(struct vk_sync *sync,
                                  struct pvr_wddm_winsys *ws,
                                  uint64_t *out,
                                  uint32_t *count,
                                  uint32_t cap,
                                  uint64_t *max_out);
uint64_t pvr_wddm_sync_get_wait_fence(struct vk_sync *sync);

/* BO & VMA operations */
VkResult pvr_wddm_winsys_buffer_create(struct pvr_winsys *ws,
                                       uint64_t size,
                                       uint64_t alignment,
                                       enum pvr_winsys_bo_type type,
                                       uint32_t flags,
                                       struct pvr_winsys_bo **const bo_out);
VkResult pvr_wddm_winsys_buffer_create_from_fd(struct pvr_winsys *ws,
                                               int fd,
                                               struct pvr_winsys_bo **const bo_out);
void pvr_wddm_winsys_buffer_destroy(struct pvr_winsys_bo *bo);
VkResult pvr_wddm_winsys_buffer_get_fd(struct pvr_winsys_bo *bo, int *const fd_out);
VkResult pvr_wddm_winsys_buffer_create_from_win32_handle(struct pvr_winsys *ws,
                                                         uint32_t handle_type,
                                                         void *handle,
                                                         const wchar_t *name,
                                                         struct pvr_winsys_bo **const bo_out);
VkResult pvr_wddm_winsys_buffer_get_win32_handle(struct pvr_winsys_bo *bo,
                                                 uint32_t handle_type,
                                                 const void *sec_attr,
                                                 uint32_t access,
                                                 const wchar_t *name,
                                                 void **const handle_out);
VkResult pvr_wddm_winsys_buffer_map(struct pvr_winsys_bo *bo, void *addr);
VkResult pvr_wddm_winsys_buffer_unmap(struct pvr_winsys_bo *bo, bool reserve);
void pvr_wddm_winsys_buffer_sync(struct pvr_winsys_bo *bo, uint64_t offset, uint64_t size);

VkResult pvr_wddm_winsys_heap_alloc(struct pvr_winsys_heap *heap,
                                    uint64_t size,
                                    uint64_t alignment,
                                    struct pvr_winsys_vma **vma_out);
VkResult pvr_wddm_heap_alloc_carveout(struct pvr_winsys_heap *const heap,
                                      const pvr_dev_addr_t carveout_dev_addr,
                                      uint64_t size,
                                      uint64_t alignment,
                                      struct pvr_winsys_vma **vma_out);
void pvr_wddm_winsys_heap_free(struct pvr_winsys_vma *vma);

VkResult pvr_wddm_winsys_vma_map(struct pvr_winsys_vma *vma,
                                 struct pvr_winsys_bo *bo,
                                 uint64_t offset,
                                 uint64_t size,
                                 pvr_dev_addr_t *dev_addr_out);
void pvr_wddm_winsys_vma_unmap(struct pvr_winsys_vma *vma);

/* FreeList / Context / Per-arch job operations */
VkResult pvr_wddm_winsys_free_list_create(
   struct pvr_winsys *ws,
   struct pvr_winsys_vma *free_list_vma,
   uint32_t initial_num_pages,
   uint32_t max_num_pages,
   uint32_t grow_num_pages,
   uint32_t grow_threshold,
   struct pvr_winsys_free_list *parent_free_list,
   struct pvr_winsys_free_list **const free_list_out);
void pvr_wddm_winsys_free_list_destroy(struct pvr_winsys_free_list *free_list);

VkResult pvr_rogue_wddm_render_target_dataset_create(
   struct pvr_winsys *ws,
   const struct pvr_winsys_rt_dataset_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_rt_dataset **const rt_dataset_out);
void pvr_wddm_render_target_dataset_destroy(
   struct pvr_winsys_rt_dataset *rt_dataset);

VkResult pvr_wddm_winsys_render_ctx_create(
   struct pvr_winsys *ws,
   struct pvr_winsys_render_ctx_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_render_ctx **const ctx_out);
void pvr_wddm_winsys_render_ctx_destroy(struct pvr_winsys_render_ctx *ctx);
VkResult pvr_rogue_wddm_winsys_render_submit(
   const struct pvr_winsys_render_ctx *ctx,
   const struct pvr_winsys_render_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync_geom,
   struct vk_sync *signal_sync_frag);

VkResult pvr_wddm_winsys_compute_ctx_create(
   struct pvr_winsys *ws,
   const struct pvr_winsys_compute_ctx_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_compute_ctx **const ctx_out);
void pvr_wddm_winsys_compute_ctx_destroy(struct pvr_winsys_compute_ctx *ctx);
VkResult pvr_rogue_wddm_winsys_compute_submit(
   const struct pvr_winsys_compute_ctx *ctx,
   const struct pvr_winsys_compute_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync);

VkResult pvr_wddm_winsys_transfer_ctx_create(
   struct pvr_winsys *ws,
   const struct pvr_winsys_transfer_ctx_create_info *create_info,
   struct pvr_winsys_transfer_ctx **const ctx_out);
void pvr_wddm_winsys_transfer_ctx_destroy(struct pvr_winsys_transfer_ctx *ctx);
VkResult pvr_rogue_wddm_winsys_transfer_submit(
   const struct pvr_winsys_transfer_ctx *ctx,
   const struct pvr_winsys_transfer_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync);

VkResult pvr_wddm_winsys_null_job_submit(struct pvr_winsys *ws,
                                         struct vk_sync_wait *waits,
                                         uint32_t wait_count,
                                         struct vk_sync_signal *signal_sync);

static inline uint32_t
pvr_wddm_from_winsys_priority(enum pvr_winsys_ctx_priority priority)
{
   switch (priority) {
   case PVR_WINSYS_CTX_PRIORITY_LOW:
      return 0u;
   case PVR_WINSYS_CTX_PRIORITY_HIGH:
      return 2u;
   case PVR_WINSYS_CTX_PRIORITY_MEDIUM:
   default:
      return 1u;
   }
}

#endif /* PVR_WDDM_H */
