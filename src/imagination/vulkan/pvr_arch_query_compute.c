/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 *
 * Transform feedback backport from Mesa merge request !44385.
 * Upstream contributions in this file by Ashish Chauhan.
 */

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "common/pvr_bc_lut.h"
#include "common/pvr_iface.h"
#include "hwdef/rogue_hw_utils.h"
#include "pco_uscgen_programs.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_cmd_buffer.h"
#include "pvr_device.h"
#include "pvr_formats.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_pds.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"
#include "pvr_query.h"
#include "pvr_tex_state.h"
#include "pvr_types.h"
#include "pvr_usc.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_util.h"

/* TODO: multicore support/awareness. */

static inline void pvr_init_primary_compute_pds_program(
   struct pvr_pds_compute_shader_program *program)
{
   pvr_pds_compute_shader_program_init(program);
   program->local_input_regs[0] = 0;
   /* Workgroup id is in reg0. */
   program->work_group_input_regs[0] = 0;
   program->flattened_work_groups = true;
   program->kick_usc = true;
}

static VkResult
pvr_create_compute_secondary_prog(struct pvr_device *device,
                                  unsigned const_shared_regs,
                                  struct pvr_compute_query_shader *query_prog)
{
   const size_t size = PVR_PDS_MAX_DESC_UPLOAD_BYTES;
   struct pvr_pds_descriptor_program_input sec_pds_program;
   struct pvr_pds_info *info = &query_prog->info;
   uint32_t staging_buffer_size;
   uint32_t *staging_buffer;
   VkResult result;

   info->entries =
      vk_zalloc(&device->vk.alloc, size, 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!info->entries)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   info->entries_size_in_bytes = size;

   sec_pds_program = (struct pvr_pds_descriptor_program_input){
      .buffer_count = 1,
      .buffers = {
         [0] = {
            .buffer_id = 0,
            .source_offset = 0,
            .type = PVR_BUFFER_TYPE_COMPILE_TIME,
            .size_in_dwords = const_shared_regs,
            .destination = 0,
         }
      },
   };

   pvr_pds_generate_descriptor_upload_program(&sec_pds_program, NULL, info);

   staging_buffer_size = info->code_size_in_dwords;

   staging_buffer = vk_alloc(&device->vk.alloc,
                             PVR_DW_TO_BYTES(staging_buffer_size),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!staging_buffer) {
      vk_free(&device->vk.alloc, info->entries);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pvr_pds_generate_descriptor_upload_program(&sec_pds_program,
                                              staging_buffer,
                                              info);

   assert(info->code_size_in_dwords <= staging_buffer_size);

   /* FIXME: Figure out the define for alignment of 16. */
   result = pvr_gpu_upload_pds(device,
                               NULL,
                               0,
                               0,
                               staging_buffer,
                               info->code_size_in_dwords,
                               16,
                               16,
                               &query_prog->pds_sec_code);
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, staging_buffer);
      vk_free(&device->vk.alloc, info->entries);
      return result;
   }

   vk_free(&device->vk.alloc, staging_buffer);

   return VK_SUCCESS;
}

static void
pvr_destroy_compute_secondary_prog(struct pvr_device *device,
                                   struct pvr_compute_query_shader *program)
{
   pvr_bo_suballoc_free(program->pds_sec_code.pvr_bo);
   vk_free(&device->vk.alloc, program->info.entries);
}

static VkResult pvr_create_compute_query_precomp_program(
   struct pvr_device *device,
   enum pco_usclib_program common_program_index,
   unsigned const_shared_regs,
   struct pvr_compute_query_shader *query_prog)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_pds_compute_shader_program pds_primary_prog = { 0 };
   const pco_precomp_data *precomp_data;
   VkResult result;

   memset(query_prog, 0, sizeof(*query_prog));

   precomp_data = (pco_precomp_data *)pco_usclib_common[common_program_index];
   result = pvr_gpu_upload_usc(device,
                               precomp_data->binary,
                               precomp_data->size_dwords * sizeof(uint32_t),
                               cache_line_size,
                               &query_prog->usc_bo);
   if (result != VK_SUCCESS)
      return result;

   pvr_init_primary_compute_pds_program(&pds_primary_prog);

   pvr_pds_setup_doutu(&pds_primary_prog.usc_task_control,
                       query_prog->usc_bo->dev_addr.addr,
                       precomp_data->temps,
                       ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                       false);

   result =
      pvr_arch_pds_compute_shader_create_and_upload(device,
                                                    &pds_primary_prog,
                                                    &query_prog->pds_prim_code);
   if (result != VK_SUCCESS)
      goto err_free_usc_bo;

   query_prog->primary_data_size_dw = pds_primary_prog.data_size;
   query_prog->primary_num_temps = pds_primary_prog.temps_used;

   result =
      pvr_create_compute_secondary_prog(device, const_shared_regs, query_prog);
   if (result != VK_SUCCESS)
      goto err_free_pds_prim_code_bo;

   return VK_SUCCESS;

err_free_pds_prim_code_bo:
   pvr_bo_suballoc_free(query_prog->pds_prim_code.pvr_bo);

err_free_usc_bo:
   pvr_bo_suballoc_free(query_prog->usc_bo);

   return result;
}

/* TODO: See if we can dedup this with pvr_setup_descriptor_mappings() or
 * pvr_setup_descriptor_mappings().
 */
static VkResult pvr_write_compute_query_pds_data_section(
   struct pvr_cmd_buffer *cmd_buffer,
   const struct pvr_compute_query_shader *query_prog,
   struct pvr_private_compute_pipeline *pipeline)
{
   const struct pvr_pds_info *const info = &query_prog->info;
   struct pvr_suballoc_bo *pvr_bo;
   const uint8_t *entries;
   uint32_t *dword_buffer;
   uint64_t *qword_buffer;
   VkResult result;

   result =
      pvr_arch_cmd_buffer_alloc_mem(cmd_buffer,
                                    cmd_buffer->device->heaps.pds_heap,
                                    PVR_DW_TO_BYTES(info->data_size_in_dwords),
                                    &pvr_bo);
   if (result != VK_SUCCESS)
      return result;

   dword_buffer = (uint32_t *)pvr_bo_suballoc_get_map_addr(pvr_bo);
   qword_buffer = (uint64_t *)pvr_bo_suballoc_get_map_addr(pvr_bo);

   entries = (uint8_t *)info->entries;

   /* TODO: Remove this when we can test this path and make sure that this is
    * not needed. If it's needed we should probably be using LITERAL entries for
    * this instead.
    */
#if !defined(NDEBUG)
   memset(dword_buffer, 0xFE, PVR_DW_TO_BYTES(info->data_size_in_dwords));
#endif /* !defined(NDEBUG) */

   pipeline->pds_shared_update_data_size_dw = info->data_size_in_dwords;

   for (uint32_t i = 0; i < info->entry_count; i++) {
      const struct pvr_const_map_entry *const entry_header =
         (struct pvr_const_map_entry *)entries;

      switch (entry_header->type) {
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_LITERAL32: {
         const struct pvr_const_map_entry_literal32 *const literal =
            (struct pvr_const_map_entry_literal32 *)entries;

         PVR_WRITE(dword_buffer,
                   literal->literal_value,
                   literal->const_offset,
                   info->data_size_in_dwords);

         entries += sizeof(*literal);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_LITERAL64: {
         const struct pvr_const_map_entry_literal64 *const literal =
            (struct pvr_const_map_entry_literal64 *)entries;

         PVR_WRITE(qword_buffer,
                   literal->literal_value,
                   literal->const_offset,
                   info->data_size_in_dwords);

         entries += sizeof(*literal);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_DOUTU_ADDRESS: {
         const struct pvr_const_map_entry_doutu_address *const doutu_addr =
            (struct pvr_const_map_entry_doutu_address *)entries;
         const pvr_dev_addr_t exec_addr =
            PVR_DEV_ADDR_OFFSET(query_prog->pds_sec_code.pvr_bo->dev_addr,
                                query_prog->pds_sec_code.code_offset);
         uint64_t addr = 0ULL;

         pvr_set_usc_execution_address64(&addr, exec_addr.addr);

         PVR_WRITE(qword_buffer,
                   addr | doutu_addr->doutu_control,
                   doutu_addr->const_offset,
                   info->data_size_in_dwords);

         entries += sizeof(*doutu_addr);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_SPECIAL_BUFFER: {
         const struct pvr_const_map_entry_special_buffer *special_buff_entry =
            (struct pvr_const_map_entry_special_buffer *)entries;

         switch (special_buff_entry->buffer_type) {
         case PVR_BUFFER_TYPE_COMPILE_TIME: {
            uint64_t addr = pipeline->const_buffer_addr.addr;

            PVR_WRITE(qword_buffer,
                      addr,
                      special_buff_entry->const_offset,
                      info->data_size_in_dwords);
            break;
         }

         default:
            UNREACHABLE("Unsupported special buffer type.");
         }

         entries += sizeof(*special_buff_entry);
         break;
      }
      default:
         UNREACHABLE("Unsupported data section map");
      }
   }

   pipeline->pds_shared_update_data_offset =
      pvr_bo->dev_addr.addr -
      cmd_buffer->device->heaps.pds_heap->base_addr.addr;

   return VK_SUCCESS;
}

static void pvr_write_private_compute_dispatch(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_private_compute_pipeline *pipeline,
   uint32_t num_query_indices)
{
   struct pvr_sub_cmd *sub_cmd = cmd_buffer->state.current_sub_cmd;
   const uint32_t workgroup_size[PVR_WORKGROUP_DIMENSIONS] = {
      DIV_ROUND_UP(num_query_indices, 32),
      1,
      1,
   };

   assert(sub_cmd->type == PVR_SUB_CMD_TYPE_QUERY);

   pvr_arch_compute_update_shared_private(cmd_buffer,
                                          &sub_cmd->compute,
                                          pipeline);
   pvr_arch_compute_update_kernel_private(cmd_buffer,
                                          &sub_cmd->compute,
                                          pipeline,
                                          workgroup_size);
   pvr_arch_compute_generate_fence(cmd_buffer, &sub_cmd->compute, false);
}

static void
pvr_destroy_compute_query_program(struct pvr_device *device,
                                  struct pvr_compute_query_shader *program)
{
   if (!program->usc_bo)
      return;

   pvr_destroy_compute_secondary_prog(device, program);
   pvr_bo_suballoc_free(program->pds_prim_code.pvr_bo);
   pvr_bo_suballoc_free(program->usc_bo);
   memset(program, 0, sizeof(*program));
}

static VkResult
pvr_create_compute_transfer_program(struct pvr_device *device,
                                    bool is_fill,
                                    bool non_temporal,
                                    unsigned burst_dwords,
                                    unsigned unroll,
                                    unsigned local_size,
                                    struct pvr_compute_transfer_shader *out)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_pds_compute_shader_program pds_primary_prog = { 0 };
   pco_shader *cs;
   VkResult result;

   memset(out, 0, sizeof(*out));

   cs = is_fill ? pvr_uscgen_buffer_fill(device->pdevice->pco_ctx,
                                         burst_dwords,
                                         unroll,
                                         local_size)
                : pvr_uscgen_buffer_copy(device->pdevice->pco_ctx,
                                         burst_dwords,
                                         unroll,
                                         local_size,
                                         non_temporal);
   if (!cs)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const pco_data *cs_data = pco_shader_data(cs);
   const unsigned const_shared_regs = cs_data->common.shareds;
   const unsigned usc_temps = cs_data->common.temps;

   result = pvr_gpu_upload_usc(device,
                               pco_shader_binary_data(cs),
                               pco_shader_binary_size(cs),
                               cache_line_size,
                               &out->prog.usc_bo);
   if (result != VK_SUCCESS) {
      ralloc_free(cs);
      return result;
   }

   out->local_size = local_size;
   out->burst_dwords = burst_dwords;
   out->unroll = unroll;
   out->bytes_per_wg = local_size * burst_dwords * sizeof(uint32_t) * unroll;
   out->const_shared_regs = const_shared_regs;
   out->coeff_regs = cs_data->common.coeffs;
   out->vtxin_regs = MAX2(cs_data->common.vtxins, 1U);

   ralloc_free(cs);

   pvr_init_primary_compute_pds_program(&pds_primary_prog);
   pvr_pds_setup_doutu(&pds_primary_prog.usc_task_control,
                       out->prog.usc_bo->dev_addr.addr,
                       usc_temps,
                       ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                       false);

   result = pvr_arch_pds_compute_shader_create_and_upload(
      device,
      &pds_primary_prog,
      &out->prog.pds_prim_code);
   if (result != VK_SUCCESS)
      goto err_free_usc_bo;

   out->prog.primary_data_size_dw = pds_primary_prog.data_size;
   out->prog.primary_num_temps = pds_primary_prog.temps_used;

   result = pvr_create_compute_secondary_prog(device,
                                              const_shared_regs,
                                              &out->prog);
   if (result != VK_SUCCESS)
      goto err_free_pds_prim_code_bo;

   return VK_SUCCESS;

err_free_pds_prim_code_bo:
   pvr_bo_suballoc_free(out->prog.pds_prim_code.pvr_bo);

err_free_usc_bo:
   pvr_bo_suballoc_free(out->prog.usc_bo);
   memset(out, 0, sizeof(*out));

   return result;
}

VkResult
pvr_arch_device_create_compute_query_programs(struct pvr_device *device)
{
   VkResult result;

   result = pvr_create_compute_query_precomp_program(
      device,
      CS_QUERY_AVAILABILITY_COMMON,
      _PVR_QUERY_AVAILABILITY_DATA_COUNT,
      &device->availability_shader);

   if (result != VK_SUCCESS)
      return result;

   result =
      pvr_create_compute_query_precomp_program(device,
                                               CS_QUERY_COPY_COMMON,
                                               _PVR_QUERY_COPY_DATA_COUNT,
                                               &device->copy_results_shader);

   if (result != VK_SUCCESS)
      goto err_destroy_availability_query_program;

   result =
      pvr_create_compute_query_precomp_program(device,
                                               CS_QUERY_RESET_COMMON,
                                               _PVR_QUERY_RESET_DATA_COUNT,
                                               &device->reset_queries_shader);

   if (result != VK_SUCCESS)
      goto err_destroy_copy_results_query_program;

   memset(&device->buffer_copy_cached_shader,
          0,
          sizeof(device->buffer_copy_cached_shader));
   memset(&device->buffer_copy_stream_shader,
          0,
          sizeof(device->buffer_copy_stream_shader));
   memset(&device->buffer_fill_shader, 0, sizeof(device->buffer_fill_shader));

   /* 128-bit (4 dword) bursts match the Rogue/Volcanic MCU bus beat width.
    * Small copies (<= 128 KiB) retain normal SLC caching; larger streaming
    * copies use non-temporal loads (ld.bypass) to avoid SLC read/write
    * thrashing while pairing loads across DRC0/DRC1.
    */
   result = pvr_create_compute_transfer_program(
      device,
      false,
      false,
      4U,
      1U,
      64U,
      &device->buffer_copy_cached_shader);
   if (result != VK_SUCCESS)
      goto err_destroy_reset_query_program;

   result = pvr_create_compute_transfer_program(
      device,
      false,
      true,
      4U,
      2U,
      64U,
      &device->buffer_copy_stream_shader);
   if (result != VK_SUCCESS)
      goto err_destroy_buffer_copy_cached_program;

   result = pvr_create_compute_transfer_program(device,
                                                true,
                                                false,
                                                4U,
                                                2U,
                                                64U,
                                                &device->buffer_fill_shader);
   if (result != VK_SUCCESS)
      goto err_destroy_buffer_copy_stream_program;

   simple_mtx_init(&device->bc_decode_mtx, mtx_plain);
   device->bc_decode_inited = false;
   memset(&device->bc123_decode_shader, 0, sizeof(device->bc123_decode_shader));
   memset(&device->bc45_decode_shader, 0, sizeof(device->bc45_decode_shader));
   memset(&device->bc6h_decode_shader, 0, sizeof(device->bc6h_decode_shader));
   memset(&device->bc7_decode_shader, 0, sizeof(device->bc7_decode_shader));
   device->bc_lut_bo = NULL;

   return VK_SUCCESS;

err_destroy_buffer_copy_stream_program:
   pvr_destroy_compute_query_program(device,
                                     &device->buffer_copy_stream_shader.prog);

err_destroy_buffer_copy_cached_program:
   pvr_destroy_compute_query_program(device,
                                     &device->buffer_copy_cached_shader.prog);

err_destroy_reset_query_program:
   pvr_destroy_compute_query_program(device, &device->reset_queries_shader);

err_destroy_copy_results_query_program:
   pvr_destroy_compute_query_program(device, &device->copy_results_shader);

err_destroy_availability_query_program:
   pvr_destroy_compute_query_program(device, &device->availability_shader);

   return result;
}

void pvr_arch_device_destroy_compute_query_programs(struct pvr_device *device)
{
   if (device->bc_lut_bo) {
      pvr_bo_free(device, device->bc_lut_bo);
      device->bc_lut_bo = NULL;
   }
   pvr_destroy_compute_query_program(device, &device->bc7_decode_shader);
   pvr_destroy_compute_query_program(device, &device->bc6h_decode_shader);
   pvr_destroy_compute_query_program(device, &device->bc45_decode_shader);
   pvr_destroy_compute_query_program(device, &device->bc123_decode_shader);
   simple_mtx_destroy(&device->bc_decode_mtx);

   pvr_destroy_compute_query_program(device, &device->buffer_fill_shader.prog);
   pvr_destroy_compute_query_program(device,
                                     &device->buffer_copy_stream_shader.prog);
   pvr_destroy_compute_query_program(device,
                                     &device->buffer_copy_cached_shader.prog);
   pvr_destroy_compute_query_program(device, &device->availability_shader);
   pvr_destroy_compute_query_program(device, &device->copy_results_shader);
   pvr_destroy_compute_query_program(device, &device->reset_queries_shader);
}

static VkResult
pvr_emit_compute_transfer_dispatch(struct pvr_cmd_buffer *cmd_buffer,
                                   const struct pvr_compute_transfer_shader *xfer,
                                   const uint32_t *const_data,
                                   uint32_t workgroups_x)
{
   struct pvr_sub_cmd *sub_cmd = cmd_buffer->state.current_sub_cmd;
   struct pvr_private_compute_pipeline pipeline = {
      .pds_code_offset = xfer->prog.pds_prim_code.code_offset,
      .pds_data_offset = xfer->prog.pds_prim_code.data_offset,
      .pds_shared_update_code_offset = xfer->prog.pds_sec_code.code_offset,
      .pds_data_size_dw = xfer->prog.primary_data_size_dw,
      .pds_temps_used = xfer->prog.primary_num_temps,
      .const_shared_regs_count = xfer->const_shared_regs,
      .coeff_regs_count = xfer->coeff_regs,
      .unified_store_regs_count = xfer->vtxin_regs,
      .workgroup_size = {
         .width = xfer->local_size,
         .height = 1,
         .depth = 1,
      },
   };
   const uint32_t global_wgs[PVR_WORKGROUP_DIMENSIONS] = {
      workgroups_x,
      1,
      1,
   };
   struct pvr_suballoc_bo *const_bo;
   VkResult result;

   assert(sub_cmd && sub_cmd->type == PVR_SUB_CMD_TYPE_TRANSFER_COMPUTE);

   result = pvr_arch_cmd_buffer_upload_general(
      cmd_buffer,
      const_data,
      PVR_DW_TO_BYTES(pipeline.const_shared_regs_count),
      &const_bo);
   if (result != VK_SUCCESS)
      return result;

   pipeline.const_buffer_addr = const_bo->dev_addr;

   result = pvr_write_compute_query_pds_data_section(cmd_buffer,
                                                     &xfer->prog,
                                                     &pipeline);
   if (result != VK_SUCCESS)
      return result;

   pvr_arch_compute_update_shared_private(cmd_buffer,
                                          &sub_cmd->compute,
                                          &pipeline);
   pvr_arch_compute_update_kernel_private(cmd_buffer,
                                          &sub_cmd->compute,
                                          &pipeline,
                                          global_wgs);

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(add_buffer_copy_cmd)(struct pvr_cmd_buffer *cmd_buffer,
                                           pvr_dev_addr_t src_addr,
                                           pvr_dev_addr_t dst_addr,
                                           VkDeviceSize size,
                                           bool streaming)
{
   const struct pvr_compute_transfer_shader *xfer =
      streaming ? &cmd_buffer->device->buffer_copy_stream_shader
                : &cmd_buffer->device->buffer_copy_cached_shader;
   const uint32_t bytes_per_wg = xfer->bytes_per_wg;
   const uint32_t max_wgs = MIN2(65535U, (128U << 20) / bytes_per_wg);
   VkDeviceSize offset = 0;
   VkResult result;

   assert(bytes_per_wg > 0 && (size % bytes_per_wg) == 0);

   result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer,
                                              PVR_SUB_CMD_TYPE_TRANSFER_COMPUTE);
   if (result != VK_SUCCESS)
      return result;

   while (offset < size) {
      const VkDeviceSize rem_wgs = (size - offset) / bytes_per_wg;
      const uint32_t chunk_wgs = (uint32_t)MIN2(rem_wgs, (VkDeviceSize)max_wgs);
      const uint64_t src_chunk = src_addr.addr + offset;
      const uint64_t dst_chunk = dst_addr.addr + offset;
      const uint32_t const_data[4] = {
         (uint32_t)(src_chunk & 0xffffffffULL),
         (uint32_t)(src_chunk >> 32),
         (uint32_t)(dst_chunk & 0xffffffffULL),
         (uint32_t)(dst_chunk >> 32),
      };

      result = pvr_emit_compute_transfer_dispatch(cmd_buffer,
                                                  xfer,
                                                  const_data,
                                                  chunk_wgs);
      if (result != VK_SUCCESS)
         return result;

      offset += (VkDeviceSize)chunk_wgs * bytes_per_wg;
   }

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(add_buffer_fill_cmd)(struct pvr_cmd_buffer *cmd_buffer,
                                           pvr_dev_addr_t dst_addr,
                                           VkDeviceSize size,
                                           uint32_t fill_data)
{
   const struct pvr_compute_transfer_shader *xfer =
      &cmd_buffer->device->buffer_fill_shader;
   const uint32_t bytes_per_wg = xfer->bytes_per_wg;
   const uint32_t max_wgs = MIN2(65535U, (128U << 20) / bytes_per_wg);
   VkDeviceSize offset = 0;
   VkResult result;

   assert(bytes_per_wg > 0 && (size % bytes_per_wg) == 0);

   result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer,
                                              PVR_SUB_CMD_TYPE_TRANSFER_COMPUTE);
   if (result != VK_SUCCESS)
      return result;

   while (offset < size) {
      const VkDeviceSize rem_wgs = (size - offset) / bytes_per_wg;
      const uint32_t chunk_wgs = (uint32_t)MIN2(rem_wgs, (VkDeviceSize)max_wgs);
      const uint64_t dst_chunk = dst_addr.addr + offset;
      const uint32_t const_data[3] = {
         (uint32_t)(dst_chunk & 0xffffffffULL),
         (uint32_t)(dst_chunk >> 32),
         fill_data,
      };

      result = pvr_emit_compute_transfer_dispatch(cmd_buffer,
                                                  xfer,
                                                  const_data,
                                                  chunk_wgs);
      if (result != VK_SUCCESS)
         return result;

      offset += (VkDeviceSize)chunk_wgs * bytes_per_wg;
   }

   return VK_SUCCESS;
}

static VkResult
pvr_device_ensure_bc_decode_programs(struct pvr_device *device)
{
   if (p_atomic_read(&device->bc_decode_inited))
      return VK_SUCCESS;

   simple_mtx_lock(&device->bc_decode_mtx);
   if (device->bc_decode_inited) {
      simple_mtx_unlock(&device->bc_decode_mtx);
      return VK_SUCCESS;
   }

   VkResult result = pvr_bo_alloc(device,
                                  device->heaps.general_heap,
                                  PVR_BC_LUT_TOTAL_BYTES,
                                  64U,
                                  PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                                  &device->bc_lut_bo);
   if (result != VK_SUCCESS)
      goto err_unlock;

   pvr_bc_fill_lut((uint32_t *)device->bc_lut_bo->bo->map);
   pvr_bo_cpu_unmap(device, device->bc_lut_bo);

   result = pvr_create_compute_query_precomp_program(device,
                                                     CS_BC123_DECODE_COMMON,
                                                     _PVR_BC_DATA_COUNT,
                                                     &device->bc123_decode_shader);
   if (result != VK_SUCCESS)
      goto err_free_lut;

   result = pvr_create_compute_query_precomp_program(device,
                                                     CS_BC45_DECODE_COMMON,
                                                     _PVR_BC_DATA_COUNT,
                                                     &device->bc45_decode_shader);
   if (result != VK_SUCCESS)
      goto err_free_bc123;

   result = pvr_create_compute_query_precomp_program(device,
                                                     CS_BC6H_DECODE_COMMON,
                                                     _PVR_BC_DATA_COUNT,
                                                     &device->bc6h_decode_shader);
   if (result != VK_SUCCESS)
      goto err_free_bc45;

   result = pvr_create_compute_query_precomp_program(device,
                                                     CS_BC7_DECODE_COMMON,
                                                     _PVR_BC_DATA_COUNT,
                                                     &device->bc7_decode_shader);
   if (result != VK_SUCCESS)
      goto err_free_bc6h;

   p_atomic_set(&device->bc_decode_inited, true);
   simple_mtx_unlock(&device->bc_decode_mtx);
   return VK_SUCCESS;

err_free_bc6h:
   pvr_destroy_compute_query_program(device, &device->bc6h_decode_shader);
err_free_bc45:
   pvr_destroy_compute_query_program(device, &device->bc45_decode_shader);
err_free_bc123:
   pvr_destroy_compute_query_program(device, &device->bc123_decode_shader);
err_free_lut:
   pvr_bo_free(device, device->bc_lut_bo);
   device->bc_lut_bo = NULL;
err_unlock:
   simple_mtx_unlock(&device->bc_decode_mtx);
   return result;
}

#define PVR_BC_SUB_CMD_WORK_LIMIT 131072U

struct pvr_bc_decode_params {
   const struct pvr_image *dst;
   uint32_t dst_mip;
   uint32_t dst_base_layer;
   uint32_t layer_count;
   uint32_t base_bx;
   uint32_t base_by;
   uint32_t blocks_x;
   uint32_t blocks_y;
   uint64_t src_base_addr;
   VkDeviceSize src_layer_stride;
   uint32_t src_row_blocks; /* linear row stride in blocks, or packed ox|(oy<<16) when twiddled */
   bool src_twiddled;
   uint32_t src_side_log2;
};

static VkResult
pvr_arch_emit_bc_decode(struct pvr_cmd_buffer *cmd_buffer,
                        const struct pvr_bc_decode_params *p)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_image *dst = p->dst;
   const struct pvr_compute_query_shader *prog;
   uint32_t submode;
   uint32_t block_weight = 1U;
   bool is_bc45 = false;
   VkResult result;

   if (!p->blocks_x || !p->blocks_y || !p->layer_count)
      return VK_SUCCESS;

   result = pvr_device_ensure_bc_decode_programs(device);
   if (result != VK_SUCCESS)
      return result;

   switch (dst->vk.format) {
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
      prog = &device->bc123_decode_shader;
      submode = PVR_BC123_MODE_BC1_RGB;
      break;
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
      prog = &device->bc123_decode_shader;
      submode = PVR_BC123_MODE_BC1_RGBA;
      break;
   case VK_FORMAT_BC2_UNORM_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
      prog = &device->bc123_decode_shader;
      submode = PVR_BC123_MODE_BC2;
      break;
   case VK_FORMAT_BC3_UNORM_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
      prog = &device->bc123_decode_shader;
      submode = PVR_BC123_MODE_BC3;
      break;
   case VK_FORMAT_BC4_UNORM_BLOCK:
      prog = &device->bc45_decode_shader;
      submode = PVR_BC45_MODE_BC4_UNORM;
      is_bc45 = true;
      break;
   case VK_FORMAT_BC4_SNORM_BLOCK:
      prog = &device->bc45_decode_shader;
      submode = PVR_BC45_MODE_BC4_SNORM;
      is_bc45 = true;
      break;
   case VK_FORMAT_BC5_UNORM_BLOCK:
      prog = &device->bc45_decode_shader;
      submode = PVR_BC45_MODE_BC5_UNORM;
      is_bc45 = true;
      break;
   case VK_FORMAT_BC5_SNORM_BLOCK:
      prog = &device->bc45_decode_shader;
      submode = PVR_BC45_MODE_BC5_SNORM;
      is_bc45 = true;
      break;
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
      prog = &device->bc6h_decode_shader;
      submode = PVR_BC6H_MODE_UFLOAT;
      block_weight = 4U;
      break;
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
      prog = &device->bc6h_decode_shader;
      submode = PVR_BC6H_MODE_SFLOAT;
      block_weight = 4U;
      break;
   case VK_FORMAT_BC7_UNORM_BLOCK:
   case VK_FORMAT_BC7_SRGB_BLOCK:
      prog = &device->bc7_decode_shader;
      submode = 0U;
      block_weight = 4U;
      break;
   default:
      UNREACHABLE("Unsupported BC format");
   }

   const uint32_t mip = p->dst_mip;
   const uint32_t mip_w = u_minify(dst->vk.extent.width, mip);
   const uint32_t mip_h = u_minify(dst->vk.extent.height, mip);
   const uint32_t mip_phys_w =
      u_minify(dst->planes[0].physical_extent.width, mip);
   const uint32_t mip_phys_h =
      u_minify(dst->planes[0].physical_extent.height, mip);
   const uint32_t side = MIN2(mip_phys_w, mip_phys_h);
   const uint32_t side_log2 = util_logbase2(side);
   const bool is_small = (mip_phys_w < 4U) || (mip_phys_h < 4U);
   const uint32_t blk_bytes = vk_format_get_blocksize(dst->vk.format);

   uint32_t flags = submode | (is_small ? PVR_BC_FLAG_SMALL_MIP : 0U);
   if (p->src_twiddled) {
      flags |= PVR_BC_FLAG_SRC_TWIDDLED |
               ((p->src_side_log2 & PVR_BC_SRC_SIDE_LOG2_MASK)
                << PVR_BC_SRC_SIDE_LOG2_SHIFT);
   }
   const uint64_t lut_addr = device->bc_lut_bo->vma->dev_addr.addr;

   result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer,
                                              PVR_SUB_CMD_TYPE_TRANSFER_COMPUTE);
   if (result != VK_SUCCESS)
      return result;

   struct pvr_sub_cmd *sub_cmd = cmd_buffer->state.current_sub_cmd;
   const uint32_t max_blocks_per_dispatch =
      MIN2(65535U * 32U, PVR_BC_SUB_CMD_WORK_LIMIT / block_weight);
   const uint32_t rows_per_chunk =
      MAX2(1U, max_blocks_per_dispatch / p->blocks_x);

   const struct pvr_compute_transfer_shader xfer = {
      .prog = *prog,
      .local_size = 32U,
      .const_shared_regs = _PVR_BC_DATA_COUNT,
      .coeff_regs = 3U,
      .vtxin_regs = 8U,
   };

   if (is_bc45 && is_small)
      pvr_arch_compute_generate_fence(cmd_buffer, &sub_cmd->compute, false);

   for (uint32_t l = 0U; l < p->layer_count; l++) {
      const uint32_t layer = p->dst_base_layer + l;
      const uint64_t layer_src =
         p->src_base_addr + (VkDeviceSize)l * p->src_layer_stride;
      const uint64_t layer_dst =
         dst->dev_addr.addr + dst->planes[0].offset +
         (VkDeviceSize)layer * dst->planes[0].layer_size +
         dst->planes[0].mip_levels[mip].offset;

      for (uint32_t row_off = 0U; row_off < p->blocks_y; row_off += rows_per_chunk) {
         const uint32_t chunk_rows = MIN2(rows_per_chunk, p->blocks_y - row_off);
         const uint32_t chunk_blocks = p->blocks_x * chunk_rows;
         const uint32_t chunk_work = chunk_blocks * block_weight;

         if (sub_cmd->compute.bc_decode_work > 0U &&
             sub_cmd->compute.bc_decode_work + chunk_work >
                PVR_BC_SUB_CMD_WORK_LIMIT) {
            result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
            if (result != VK_SUCCESS)
               return result;
            result = pvr_arch_cmd_buffer_start_sub_cmd(
               cmd_buffer,
               PVR_SUB_CMD_TYPE_TRANSFER_COMPUTE);
            if (result != VK_SUCCESS)
               return result;
            sub_cmd = cmd_buffer->state.current_sub_cmd;
         }

         const uint64_t chunk_src =
            p->src_twiddled
               ? layer_src
               : (layer_src +
                  (VkDeviceSize)row_off * p->src_row_blocks * blk_bytes);
         const uint32_t src_row_param =
            p->src_twiddled
               ? ((p->src_row_blocks & 0xffffU) |
                  ((((p->src_row_blocks >> 16) + row_off) & 0xffffU) << 16))
               : p->src_row_blocks;
         const uint32_t workgroups_x = DIV_ROUND_UP(chunk_blocks, 32U);
         const uint32_t const_data[_PVR_BC_DATA_COUNT] = {
            [PVR_BC_DATA_SRC_LO] = (uint32_t)(chunk_src & 0xffffffffULL),
            [PVR_BC_DATA_SRC_HI] = (uint32_t)(chunk_src >> 32),
            [PVR_BC_DATA_DST_LO] = (uint32_t)(layer_dst & 0xffffffffULL),
            [PVR_BC_DATA_DST_HI] = (uint32_t)(layer_dst >> 32),
            [PVR_BC_DATA_SRC_ROW_BLOCKS] = src_row_param,
            [PVR_BC_DATA_DST_SIDE_LOG2] = side_log2,
            [PVR_BC_DATA_DST_BLOCK_XY] =
               (p->base_bx & 0xffffU) |
               (((p->base_by + row_off) & 0xffffU) << 16),
            [PVR_BC_DATA_COPY_BLOCKS_XY] =
               (p->blocks_x & 0xffffU) | ((chunk_rows & 0xffffU) << 16),
            [PVR_BC_DATA_MIP_SIZE_XY] =
               (mip_w & 0xffffU) | ((mip_h & 0xffffU) << 16),
            [PVR_BC_DATA_FLAGS] = flags,
            [PVR_BC_DATA_LUT_LO] = (uint32_t)(lut_addr & 0xffffffffULL),
            [PVR_BC_DATA_LUT_HI] = (uint32_t)(lut_addr >> 32),
         };

         result = pvr_emit_compute_transfer_dispatch(cmd_buffer,
                                                     &xfer,
                                                     const_data,
                                                     workgroups_x);
         if (result != VK_SUCCESS)
            return result;

         sub_cmd->compute.bc_decode_work += chunk_work;
      }
   }

   if (is_bc45 && is_small)
      pvr_arch_compute_generate_fence(cmd_buffer, &sub_cmd->compute, false);

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(add_bc_decode_cmd)(struct pvr_cmd_buffer *cmd_buffer,
                                         pvr_dev_addr_t src_addr,
                                         const struct pvr_image *dst,
                                         const VkBufferImageCopy2 *region)
{
   const uint32_t row_texels = region->bufferRowLength
                                  ? region->bufferRowLength
                                  : region->imageExtent.width;
   const uint32_t height_texels = region->bufferImageHeight
                                     ? region->bufferImageHeight
                                     : region->imageExtent.height;
   const uint32_t src_row_blocks = DIV_ROUND_UP(row_texels, 4U);
   const uint32_t src_height_blocks = DIV_ROUND_UP(height_texels, 4U);
   const uint32_t blk_bytes = vk_format_get_blocksize(dst->vk.format);

   const struct pvr_bc_decode_params params = {
      .dst = dst,
      .dst_mip = region->imageSubresource.mipLevel,
      .dst_base_layer = region->imageSubresource.baseArrayLayer,
      .layer_count =
         vk_image_subresource_layer_count(&dst->vk, &region->imageSubresource),
      .base_bx = (uint32_t)region->imageOffset.x >> 2,
      .base_by = (uint32_t)region->imageOffset.y >> 2,
      .blocks_x = DIV_ROUND_UP(region->imageExtent.width, 4U),
      .blocks_y = DIV_ROUND_UP(region->imageExtent.height, 4U),
      .src_base_addr = src_addr.addr + region->bufferOffset,
      .src_layer_stride =
         (VkDeviceSize)src_row_blocks * src_height_blocks * blk_bytes,
      .src_row_blocks = src_row_blocks,
      .src_twiddled = false,
      .src_side_log2 = 0U,
   };

   return pvr_arch_emit_bc_decode(cmd_buffer, &params);
}

VkResult PVR_PER_ARCH(add_bc_decode_image_cmd)(struct pvr_cmd_buffer *cmd_buffer,
                                               const struct pvr_image *src,
                                               const struct pvr_image *dst,
                                               const VkImageCopy2 *region)
{
   const uint32_t src_mip = region->srcSubresource.mipLevel;
   const uint32_t src_base_layer = region->srcSubresource.baseArrayLayer;
   const uint32_t blk_bytes = vk_format_get_blocksize(dst->vk.format);
   const bool src_twiddled = (src->memlayout == PVR_MEMLAYOUT_TWIDDLED);

   uint64_t src_base = src->dev_addr.addr + src->planes[0].offset +
                       (VkDeviceSize)src_base_layer * src->planes[0].layer_size +
                       src->planes[0].mip_levels[src_mip].offset;
   uint32_t src_row_param;
   uint32_t src_side_log2 = 0U;

   if (src_twiddled) {
      const uint32_t src_phys_w =
         u_minify(src->planes[0].physical_extent.width, src_mip);
      const uint32_t src_phys_h =
         u_minify(src->planes[0].physical_extent.height, src_mip);
      src_side_log2 = util_logbase2(MIN2(src_phys_w, src_phys_h));
      src_row_param = ((uint32_t)region->srcOffset.x & 0xffffU) |
                      (((uint32_t)region->srcOffset.y & 0xffffU) << 16);
   } else {
      const uint32_t row_blocks =
         src->planes[0].mip_levels[src_mip].pitch / blk_bytes;
      src_base += ((VkDeviceSize)(uint32_t)region->srcOffset.y * row_blocks +
                   (uint32_t)region->srcOffset.x) *
                  blk_bytes;
      src_row_param = row_blocks;
   }

   const struct pvr_bc_decode_params params = {
      .dst = dst,
      .dst_mip = region->dstSubresource.mipLevel,
      .dst_base_layer = region->dstSubresource.baseArrayLayer,
      .layer_count =
         vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource),
      .base_bx = (uint32_t)region->dstOffset.x >> 2,
      .base_by = (uint32_t)region->dstOffset.y >> 2,
      .blocks_x = region->extent.width,
      .blocks_y = region->extent.height,
      .src_base_addr = src_base,
      .src_layer_stride = src->planes[0].layer_size,
      .src_row_blocks = src_row_param,
      .src_twiddled = src_twiddled,
      .src_side_log2 = src_side_log2,
   };

   return pvr_arch_emit_bc_decode(cmd_buffer, &params);
}

/* TODO: Split this function into per program type functions. */
VkResult pvr_arch_add_query_program(struct pvr_cmd_buffer *cmd_buffer,
                                    const struct pvr_query_info *query_info)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_compute_query_shader *query_prog;
   struct pvr_private_compute_pipeline pipeline;
   uint32_t num_query_indices;
   uint32_t *const_buffer;
   struct pvr_suballoc_bo *pvr_bo;
   VkResult result;

   result =
      pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_QUERY);
   if (result != VK_SUCCESS)
      return result;

   cmd_buffer->state.current_sub_cmd->is_dynamic_render =
      query_info->is_dynamic_render;
   cmd_buffer->state.current_sub_cmd->is_suspend = query_info->is_suspend;

   switch (query_info->type) {
   case PVR_QUERY_TYPE_AVAILABILITY_WRITE:
      /* Adds a compute shader (fenced on the last 3D) that writes a non-zero
       * value in availability_bo at every index in index_bo.
       */
      query_prog = &device->availability_shader;
      num_query_indices = query_info->availability_write.num_query_indices;
      pipeline.const_shared_regs_count = _PVR_QUERY_AVAILABILITY_DATA_COUNT;
      break;

   case PVR_QUERY_TYPE_COPY_QUERY_RESULTS:
      /* Adds a compute shader to copy availability and query value data. */
      query_prog = &device->copy_results_shader;
      num_query_indices = query_info->copy_query_results.query_count;
      pipeline.const_shared_regs_count = _PVR_QUERY_COPY_DATA_COUNT;
      break;

   case PVR_QUERY_TYPE_RESET_QUERY_POOL:
      /* Adds a compute shader to reset availability and query value data. */
      query_prog = &device->reset_queries_shader;
      num_query_indices = query_info->reset_query_pool.query_count;
      pipeline.const_shared_regs_count = _PVR_QUERY_RESET_DATA_COUNT;
      break;

   default:
      UNREACHABLE("Invalid query type");
   }

   pipeline.pds_code_offset = query_prog->pds_prim_code.code_offset;
   pipeline.pds_data_offset = query_prog->pds_prim_code.data_offset;

   pipeline.pds_shared_update_code_offset =
      query_prog->pds_sec_code.code_offset;
   pipeline.pds_data_size_dw = query_prog->primary_data_size_dw;
   pipeline.pds_temps_used = query_prog->primary_num_temps;

   /* TODO: set properly. */
   pipeline.coeff_regs_count = 3;
   pipeline.unified_store_regs_count = 8;

   const_buffer = vk_alloc(&cmd_buffer->vk.pool->alloc,
                           PVR_DW_TO_BYTES(pipeline.const_shared_regs_count),
                           8,
                           VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!const_buffer) {
      return vk_command_buffer_set_error(&cmd_buffer->vk,
                                         VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   switch (query_info->type) {
   case PVR_QUERY_TYPE_AVAILABILITY_WRITE: {
      uint64_t index_addr =
         query_info->availability_write.index_bo->dev_addr.addr;

      uint64_t avail_addr =
         query_info->availability_write.availability_bo->dev_addr.addr;

      const_buffer[PVR_QUERY_AVAILABILITY_DATA_INDEX_COUNT] = num_query_indices;
      const_buffer[PVR_QUERY_AVAILABILITY_DATA_INDEX_BO_LO] = index_addr &
                                                              0xffffffff;
      const_buffer[PVR_QUERY_AVAILABILITY_DATA_INDEX_BO_HI] = index_addr >> 32;
      const_buffer[PVR_QUERY_AVAILABILITY_DATA_BO_LO] = avail_addr & 0xffffffff;
      const_buffer[PVR_QUERY_AVAILABILITY_DATA_BO_HI] = avail_addr >> 32;

      break;
   }

   case PVR_QUERY_TYPE_COPY_QUERY_RESULTS: {
      VK_FROM_HANDLE(pvr_query_pool,
                     pool,
                     query_info->copy_query_results.query_pool);
      VK_FROM_HANDLE(pvr_buffer,
                     buffer,
                     query_info->copy_query_results.dst_buffer);

      pvr_dev_addr_t dev_addr;

      /* Assert if no memory is bound to destination buffer. */
      assert(buffer->dev_addr.addr);

      const uint32_t report_count = pool->query_report_count;
      const uint32_t result_stride = pool->result_elem_stride;

      uint64_t result_offset =
         (uint64_t)query_info->copy_query_results.first_query * result_stride;
      uint64_t avail_offset =
         query_info->copy_query_results.first_query * sizeof(uint32_t);

      dev_addr = PVR_DEV_ADDR_OFFSET(buffer->dev_addr,
                                     query_info->copy_query_results.dst_offset);
      uint64_t dest_addr = dev_addr.addr;

      dev_addr =
         PVR_DEV_ADDR_OFFSET(pool->availability_buffer->dev_addr, avail_offset);
      uint64_t avail_addr = dev_addr.addr;

      dev_addr =
         PVR_DEV_ADDR_OFFSET(pool->result_buffer->dev_addr, result_offset);
      uint64_t result_addr = dev_addr.addr;

      const_buffer[PVR_QUERY_COPY_DATA_INDEX_COUNT] = num_query_indices;

      const_buffer[PVR_QUERY_COPY_DATA_DEST_BO_LO] = dest_addr & 0xffffffff;
      const_buffer[PVR_QUERY_COPY_DATA_DEST_BO_HI] = dest_addr >> 32;

      const_buffer[PVR_QUERY_COPY_DATA_AVAILABILITY_BO_LO] = avail_addr &
                                                             0xffffffff;
      const_buffer[PVR_QUERY_COPY_DATA_AVAILABILITY_BO_HI] = avail_addr >> 32;

      const_buffer[PVR_QUERY_COPY_DATA_RESULT_BO_LO] = result_addr & 0xffffffff;
      const_buffer[PVR_QUERY_COPY_DATA_RESULT_BO_HI] = result_addr >> 32;

      const_buffer[PVR_QUERY_COPY_DATA_DEST_STRIDE] =
         query_info->copy_query_results.stride;

      const_buffer[PVR_QUERY_COPY_DATA_FLAGS] =
         query_info->copy_query_results.flags |
         (pool->query_type == VK_QUERY_TYPE_TIMESTAMP ? PVR_QUERY_COPY_TIMESTAMP : 0);

      const_buffer[PVR_QUERY_COPY_DATA_RESULT_STRIDE] = result_stride;
      const_buffer[PVR_QUERY_COPY_DATA_REPORT_COUNT] = report_count;

      break;
   }

   case PVR_QUERY_TYPE_RESET_QUERY_POOL: {
      VK_FROM_HANDLE(pvr_query_pool,
                     pool,
                     query_info->reset_query_pool.query_pool);

      const uint32_t report_count = pool->query_report_count;
      const uint32_t result_stride = pool->result_elem_stride;

      uint64_t result_offset =
         (uint64_t)query_info->reset_query_pool.first_query * result_stride;
      uint64_t avail_offset =
         query_info->reset_query_pool.first_query * sizeof(uint32_t);

      pvr_dev_addr_t dev_addr =
         PVR_DEV_ADDR_OFFSET(pool->result_buffer->dev_addr, result_offset);
      uint64_t result_addr = dev_addr.addr;

      dev_addr =
         PVR_DEV_ADDR_OFFSET(pool->availability_buffer->dev_addr, avail_offset);
      uint64_t avail_addr = dev_addr.addr;

      const_buffer[PVR_QUERY_RESET_DATA_INDEX_COUNT] = num_query_indices;
      const_buffer[PVR_QUERY_RESET_DATA_RESULT_BO_LO] = result_addr &
                                                        0xffffffff;
      const_buffer[PVR_QUERY_RESET_DATA_RESULT_BO_HI] = result_addr >> 32;
      const_buffer[PVR_QUERY_RESET_DATA_AVAILABILITY_BO_LO] = avail_addr &
                                                              0xffffffff;
      const_buffer[PVR_QUERY_RESET_DATA_AVAILABILITY_BO_HI] = avail_addr >> 32;
      const_buffer[PVR_QUERY_RESET_DATA_RESULT_STRIDE] = result_stride;
      const_buffer[PVR_QUERY_RESET_DATA_REPORT_COUNT] = report_count;

      break;
   }

   default:
      UNREACHABLE("Invalid query type");
   }

   result = pvr_arch_cmd_buffer_upload_general(
      cmd_buffer,
      const_buffer,
      PVR_DW_TO_BYTES(pipeline.const_shared_regs_count),
      &pvr_bo);
   if (result != VK_SUCCESS) {
      vk_free(&cmd_buffer->vk.pool->alloc, const_buffer);

      return result;
   }

   pipeline.const_buffer_addr = pvr_bo->dev_addr;

   vk_free(&cmd_buffer->vk.pool->alloc, const_buffer);

   /* PDS data section for the secondary/constant upload. */
   result = pvr_write_compute_query_pds_data_section(cmd_buffer,
                                                     query_prog,
                                                     &pipeline);
   if (result != VK_SUCCESS)
      return result;

   pipeline.workgroup_size.width = ROGUE_MAX_INSTANCES_PER_TASK;
   pipeline.workgroup_size.height = 1;
   pipeline.workgroup_size.depth = 1;

   pvr_write_private_compute_dispatch(cmd_buffer, &pipeline, num_query_indices);

   return pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
}
