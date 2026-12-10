/* SPDX-License-Identifier: MIT */
#ifndef PVR_WDDM_PUBLIC_H
#define PVR_WDDM_PUBLIC_H

#include <vulkan/vulkan.h>

struct pvr_winsys;

VkResult pvr_wddm_winsys_create(const VkAllocationCallbacks *alloc,
                                struct pvr_winsys **const ws_out);

#endif /* PVR_WDDM_PUBLIC_H */
