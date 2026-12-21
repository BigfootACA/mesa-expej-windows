/* SPDX-License-Identifier: MIT */
#ifndef PVR_VIDEO_H
#define PVR_VIDEO_H

#include <stdint.h>
#include <stdbool.h>
#include <vulkan/vulkan.h>

#include "vk_video.h"

struct pvr_cmd_buffer;
struct pvr_device;
struct pvr_image;
struct pvr_image_view;
struct pvr_query_pool;
struct pvr_queue;
struct pvr_winsys_bo;

#ifdef _WIN32

#define PVR_VIDEO_MAX_DPB_SLOTS 16u

struct pvr_video_session {
   struct vk_video_session vk;

   uint32_t max_width;
   uint32_t max_height;

   /* Session-owned Cedar VE work BOs (handles in KMD BO table). */
   uint32_t work_bo;
   uint32_t bitstream_bo;
   void *bitstream_map;
   uint32_t bitstream_cap;

   uint64_t pic_info_off;
   uint64_t neighbor_off;
   uint64_t deblock_off;
   uint64_t intra_pred_off;
   uint64_t entry_points_off;
   uint32_t mv_col_field_bytes;

   /* Per-DPB-slot co-located motion vector BOs (H.264 uses up to 18, HEVC 17). */
   uint32_t mv_col_bo[18];
   uint32_t mv_col_size;

   /* Per-DPB-slot VE-native non-Foreign NV12 picture BOs (VE cannot pin VidMm BOs). */
   uint32_t dpb_bo[18];
   void *dpb_map[18];
   uint32_t dpb_size;
   uint32_t dpb_pitch;
   uint32_t dpb_y_bytes;

   /* Scratch escape request buffer (header + slice desc). */
   void *req_buf;
   uint32_t req_buf_size;

   /* Hardware VE2 encoder state (ACPI\RADXA901). */
   bool is_encode;
   bool is_encode_h265;
   void *ve_enc_handle;
   uint8_t *enc_scratch;
   size_t enc_scratch_bytes;
   uint32_t enc_last_cbr_bps;
   uint32_t enc_last_fps_num;
   uint32_t enc_last_fps_den;
   bool enc_gop_open;
   uint32_t enc_gop_idx;
   bool enc_rate_cbr;
   uint32_t enc_cbr_bps;
   uint32_t enc_fps_num;
   uint32_t enc_fps_den;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_video_session,
                               vk.base,
                               VkVideoSessionKHR,
                               VK_OBJECT_TYPE_VIDEO_SESSION_KHR);

struct pvr_video_bound_ref {
   bool valid;
   struct pvr_image_view *view;
   uint32_t layer;
};

struct pvr_cmd_video_state {
   struct pvr_video_session *session;
   struct vk_video_session_parameters *params;
   struct pvr_video_bound_ref bound_refs[PVR_VIDEO_MAX_DPB_SLOTS];
   struct pvr_query_pool *feedback_pool;
   uint32_t feedback_query;
};

struct pvr_video_decode_ref_slot {
   int32_t slot_index;
   struct pvr_image *image;
   uint32_t layer;
   /* H.264 DPB metadata */
   StdVideoDecodeH264ReferenceInfo h264;
   /* H.265 DPB metadata */
   StdVideoDecodeH265ReferenceInfo h265;
};

struct pvr_sub_cmd_video_decode {
   struct pvr_video_session *session;
   struct vk_video_session_parameters *params;

   struct pvr_winsys_bo *src_bo;
   uint64_t src_offset;
   uint64_t src_range;

   struct pvr_image *dst_image;
   uint32_t dst_layer;
   struct pvr_image *setup_image;
   uint32_t setup_layer;
   int32_t setup_slot_index;

   uint32_t ref_count;
   struct pvr_video_decode_ref_slot refs[PVR_VIDEO_MAX_DPB_SLOTS];

   bool is_h265;
   uint32_t slice_count;
   uint32_t *slice_offsets;

   StdVideoDecodeH264PictureInfo h264_pic;
   StdVideoDecodeH264ReferenceInfo h264_setup_ref;

   StdVideoDecodeH265PictureInfo h265_pic;
   StdVideoDecodeH265ReferenceInfo h265_setup_ref;
};

struct pvr_sub_cmd_video_encode {
   struct pvr_video_session *session;
   struct vk_video_session_parameters *params;

   struct pvr_image *src_image;
   uint32_t src_layer;
   uint32_t coded_width;
   uint32_t coded_height;

   struct pvr_winsys_bo *dst_bo;
   uint64_t dst_offset;
   uint64_t dst_range;

   bool is_h265;
   bool is_p_frame;
   bool high_profile;
   uint32_t qp;
   uint32_t cabac;
   bool rate_cbr;
   uint32_t cbr_bps;
   uint32_t fps_num;
   uint32_t fps_den;
   bool reset_gop;

   struct pvr_query_pool *feedback_pool;
   uint32_t feedback_query;
};

VkResult pvr_video_process_decode_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_video_decode *cmd);

VkResult pvr_video_process_encode_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_video_encode *cmd);

void pvr_video_free_decode_sub_cmd(struct pvr_cmd_buffer *cmd_buffer,
                                   struct pvr_sub_cmd_video_decode *cmd);

VkResult pvr_cmd_buffer_add_video_decode_sub_cmd(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_video_decode **out);

VkResult pvr_cmd_buffer_add_video_encode_sub_cmd(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_video_encode **out);

struct pvr_bo;

struct pvr_sub_cmd_bc_decode {
   struct pvr_winsys_bo *src_bo;
   uint64_t src_bo_offset;
   struct pvr_image *dst_image;
   struct pvr_bo *staging_bo;
   uint32_t region_count;
   VkBufferImageCopy2 *regions;
   uint64_t *staging_offsets;
};

VkResult pvr_bc_process_decode_cmd(struct pvr_device *device,
                                   struct pvr_sub_cmd_bc_decode *cmd);
void pvr_bc_free_decode_sub_cmd(struct pvr_cmd_buffer *cmd_buffer,
                                struct pvr_sub_cmd_bc_decode *cmd);
VkResult pvr_cmd_buffer_add_bc_decode_sub_cmd(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_bc_decode **out);

#endif /* _WIN32 */

#endif /* PVR_VIDEO_H */
