/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Transform feedback backport from Mesa merge request !44385.
 * Upstream contributions in this file by Ashish Chauhan.
 */

#ifndef PVR_QUERY_H
#define PVR_QUERY_H

#include "vk_object.h"

#include "pvr_common.h"

struct pvr_device;
struct pvr_image;

struct pvr_query_pool {
   struct vk_object_base base;

   /* Stride of result_buffer to get to the start of the results for the next
    * Phantom.
    */
   uint32_t result_stride;

   VkQueryType query_type;
   uint32_t query_count;
   uint32_t query_report_count;
   VkVideoEncodeFeedbackFlagsKHR encode_feedback_flags;

   /* Bytes between consecutive queries' results in result_buffer. */
   uint32_t result_elem_stride;

   struct pvr_suballoc_bo *result_buffer;
   struct pvr_suballoc_bo *availability_buffer;
};

struct pvr_query_info {
   enum pvr_query_type type;

   struct {
      bool is_dynamic_render : 1;
      bool is_suspend : 1;
   };

   union {
      struct {
         uint32_t num_query_indices;
         struct pvr_suballoc_bo *index_bo;
         uint32_t num_queries;
         struct pvr_suballoc_bo *availability_bo;
      } availability_write;

      struct {
         VkQueryPool query_pool;
         uint32_t first_query;
         uint32_t query_count;
      } reset_query_pool;

      struct {
         VkQueryPool query_pool;
         uint32_t first_query;
         uint32_t query_count;
         VkBuffer dst_buffer;
         VkDeviceSize dst_offset;
         VkDeviceSize stride;
         VkQueryResultFlags flags;
      } copy_query_results;
   };
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_query_pool,
                               base,
                               VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(device_create_compute_query_programs)(
   struct pvr_device *device);

#   define pvr_arch_device_create_compute_query_programs \
      PVR_PER_ARCH(device_create_compute_query_programs)

void PVR_PER_ARCH(device_destroy_compute_query_programs)(
   struct pvr_device *device);

#   define pvr_arch_device_destroy_compute_query_programs \
      PVR_PER_ARCH(device_destroy_compute_query_programs)

#define PVR_BUFFER_COMPUTE_COPY_MIN_BYTES 4096U
#define PVR_BUFFER_COMPUTE_COPY_STREAM_MIN_BYTES (128U << 10)

VkResult PVR_PER_ARCH(add_buffer_copy_cmd)(struct pvr_cmd_buffer *cmd_buffer,
                                           pvr_dev_addr_t src_addr,
                                           pvr_dev_addr_t dst_addr,
                                           VkDeviceSize size,
                                           bool streaming);

#   define pvr_arch_add_buffer_copy_cmd PVR_PER_ARCH(add_buffer_copy_cmd)

VkResult PVR_PER_ARCH(add_buffer_fill_cmd)(struct pvr_cmd_buffer *cmd_buffer,
                                           pvr_dev_addr_t dst_addr,
                                           VkDeviceSize size,
                                           uint32_t fill_data);

#   define pvr_arch_add_buffer_fill_cmd PVR_PER_ARCH(add_buffer_fill_cmd)

VkResult PVR_PER_ARCH(add_bc_decode_cmd)(struct pvr_cmd_buffer *cmd_buffer,
                                         pvr_dev_addr_t src_addr,
                                         const struct pvr_image *dst,
                                         const VkBufferImageCopy2 *region);

#   define pvr_arch_add_bc_decode_cmd PVR_PER_ARCH(add_bc_decode_cmd)

VkResult PVR_PER_ARCH(add_bc_decode_image_cmd)(struct pvr_cmd_buffer *cmd_buffer,
                                               const struct pvr_image *src,
                                               const struct pvr_image *dst,
                                               const VkImageCopy2 *region);

#   define pvr_arch_add_bc_decode_image_cmd PVR_PER_ARCH(add_bc_decode_image_cmd)

#endif

#endif /* PVR_QUERY_H*/
