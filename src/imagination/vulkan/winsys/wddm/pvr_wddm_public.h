/* SPDX-License-Identifier: MIT */
#ifndef PVR_WDDM_PUBLIC_H
#define PVR_WDDM_PUBLIC_H

#include <vulkan/vulkan.h>

struct pvr_winsys;

struct pvr_winsys_bo;
/* The pages of a WDDM shared resource made by our D3D UMD (KMT share handle). */
VkResult pvr_wddm_winsys_buffer_import_shared(struct pvr_winsys *ws, uint32_t global_share,
                                              struct pvr_winsys_bo **bo_out,
                                              uint32_t *pitch_out, uint64_t *size_out);
VkResult pvr_wddm_winsys_create(const VkAllocationCallbacks *alloc,
                                struct pvr_winsys **const ws_out);

#endif /* PVR_WDDM_PUBLIC_H */
