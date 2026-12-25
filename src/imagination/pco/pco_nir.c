/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 *
 * Transform feedback backport from Mesa merge request !44385.
 * Upstream contributions in this file by Simon Perretta.
 */

/**
 * \file pco_nir.c
 *
 * \brief NIR-specific functions.
 */

#include "nir/nir_builder.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_schedule.h"
#include "nir/nir_xfb_info.h"
#include "pco.h"
#include "pco_internal.h"
#include "pvr_limits.h"
#include "util/u_debug.h"

#include <fenv.h>
#include <math.h>
#include <stdio.h>

/** SPIR-V to NIR options. */
static const struct spirv_to_nir_options spirv_options = {
   .environment = NIR_SPIRV_VULKAN,

   .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .phys_ssbo_addr_format = nir_address_format_2x32bit_global,
   .push_const_addr_format = nir_address_format_32bit_offset,
   .shared_addr_format = nir_address_format_32bit_offset,

   .min_ubo_alignment = PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
   .min_ssbo_alignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
};

/** NIR options. */
static const nir_shader_compiler_options nir_options = {
   .lower_pack_32_2x16_split = true,
   .lower_unpack_32_2x16_split = true,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .discard_is_demote = true,
   .fuse_ffma16 = true,
   .fuse_ffma32 = true,

   .has_f2i32_rtne = true,

   .instance_id_includes_base_index = true,

   .lower_device_index_to_zero = true,

   .lower_bitfield_extract = true,
   .lower_bitfield_insert = true,
   .lower_fdiv = true,
   .lower_ffract = true,
   .lower_find_lsb = true,
   .lower_fquantize2f16 = true,
   .lower_flrp16 = true,
   .lower_flrp32 = true,
   .lower_fmod = true,
   .lower_fpow = true,
   .lower_fsqrt = true,
   .lower_ftrunc = true,
   .lower_iadd_sat = true,
   .lower_layer_fs_input_to_sysval = true,
   .lower_mul_2x32_64 = true,
   .compact_arrays = true,
   .scalarize_ddx = true,

   .lower_int64_options = ~0U,
   .lower_pack_64_2x32 = true,

   .lower_interpolate_at = true,

   .lower_helper_invocation = true,

   .max_unroll_iterations = 16,
   .max_samples = 4,

   .io_options = nir_io_vectorizer_ignores_types,
};

/**
 * \brief Returns the SPIR-V to NIR options.
 *
 * \return The SPIR-V to NIR options.
 */
const struct spirv_to_nir_options *pco_spirv_options(void)
{
   return &spirv_options;
}

/**
 * \brief Returns the NIR options for a PCO compiler
 * context.
 *
 * \return The NIR options.
 */
const nir_shader_compiler_options *pco_nir_options(void)
{
   return &nir_options;
}

/**
 * \brief Returns the GLSL type size.
 *
 * \param[in] type Type.
 * \param[in] bindless Whether the access is bindless.
 * \return The size.
 */
static int glsl_type_size(const struct glsl_type *type, UNUSED bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/**
 * \brief Returns the vectorization with for a given instruction.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return The vectorization width.
 */
static uint8_t vectorize_filter(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type == nir_instr_type_load_const)
      return 1;

   if (instr->type != nir_instr_type_alu)
      return 0;

   /* TODO */
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   default:
      break;
   }

   /* Basic for now. */
   return 2;
}

/**
 * \brief Filter for fragment shader inputs that need to be scalar.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return True if the instruction was found.
 */
static bool frag_in_scalar_filter(const nir_intrinsic_instr *intr, const void *data)
{
   nir_shader *nir = (nir_shader *)data;

   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input) {
      return false;
   }

   gl_varying_slot location = nir_intrinsic_io_semantics(intr).location;
   if (location == VARYING_SLOT_POS)
      return true;

   nir_variable *var =
      nir_find_variable_with_location(nir, nir_var_shader_in, location);
   assert(var);

   enum glsl_interp_mode interp_mode = var->data.interpolation;

   if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
      assert(bary);

      interp_mode = nir_intrinsic_interp_mode(bary);
   }

   if (interp_mode == INTERP_MODE_FLAT)
      return true;

   return false;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

/**
 * \brief Checks whether two varying variables are the same.
 *
 * \param[in] out_var The first varying being compared.
 * \param[in] in_var The second varying being compared.
 * \return True if the varyings match.
 */
static bool varyings_match(nir_variable *out_var, nir_variable *in_var)
{
   return in_var->data.location == out_var->data.location &&
          in_var->data.location_frac == out_var->data.location_frac &&
          in_var->type == out_var->type;
}

/**
 * \brief Gather fragment shader data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_fs_data_pass(struct nir_builder *b,
                                nir_intrinsic_instr *intr,
                                void *cb_data)
{
   pco_data *data = cb_data;

   switch (intr->intrinsic) {
   /* Check whether the shader accesses z/w. */
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      unsigned chans = intr->def.num_components;
      assert(component == 2 || chans == 1);

      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component + chans > 3);
      break;
   }

   case nir_intrinsic_load_fs_coeffs_pco: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      b->shader->info.inputs_read |= BITFIELD64_BIT(io_semantics.location);

      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component == 3);
      break;
   }

   case nir_intrinsic_load_blend_const_color_rgba:
      data->fs.blend_consts_needed |= PIPE_MASK_RGBA;
      break;

   case nir_intrinsic_load_front_face_op_pco:
      BITSET_SET(b->shader->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      break;

   default:
      break;
   }

   return false;
}

/**
 * \brief Gathers fragment shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_fs_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir, gather_fs_data_pass, nir_metadata_all, data);

   /* If any inputs use smooth shading, then w is needed. */
   if (!data->fs.uses.w) {
      nir_foreach_shader_in_variable (var, nir) {
         if (var->data.interpolation > INTERP_MODE_SMOOTH)
            continue;

         data->fs.uses.w = true;
         break;
      }
   }

   data->fs.uses.fbfetch = nir->info.fs.uses_fbfetch_output;
   data->fs.uses.fbfetch |= data->fs.meta_present.color_write_enable;
   data->fs.uses.fbfetch |= data->fs.packed_u8_blend != PCO_PACKED_U8_BLEND_NONE;

   data->fs.uses.early_frag = nir->info.fs.early_fragment_tests;
   data->fs.uses.sample_shading |= nir->info.fs.uses_sample_shading;
}

static void gather_vs_xfb_data(nir_shader *nir, pco_vs_data *vs_data)
{
   if (nir->info.internal)
      return;

   nir_gather_xfb_info_from_intrinsics(nir);
   if (!nir->xfb_info)
      return;

   unsigned xfb_info_size = nir_xfb_info_size(nir->xfb_info->output_count);
   vs_data->xfb_info = rzalloc_size(NULL, xfb_info_size);
   memcpy(vs_data->xfb_info, nir->xfb_info, xfb_info_size);
}

/**
 * \brief Gathers vertex shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_vs_data(nir_shader *nir, pco_data *data)
{
   pco_vs_data *vs_data = &data->vs;
   gather_vs_xfb_data(nir, vs_data);

   vs_data->clip_count = nir->info.clip_distance_array_size;
   vs_data->cull_count = nir->info.cull_distance_array_size;
}

/**
 * \brief Gathers compute shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_cs_data(nir_shader *nir, pco_data *data)
{
   for (unsigned u = 0; u < ARRAY_SIZE(data->cs.workgroup_size); ++u)
      data->cs.workgroup_size[u] = nir->info.workgroup_size[u];
}

/**
 * \brief Checks whether a NIR intrinsic op is atomic.
 *
 * \param[in] op The NIR intrinsic op.
 * \return True if the intrinsic op is atomic, else false.
 */
/* TODO: what about emulated atomic ops? */
static inline bool intr_op_is_atomic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_global_atomic_2x32:
   case nir_intrinsic_global_atomic_swap_2x32:
   case nir_intrinsic_global_atomic_pco:
   case nir_intrinsic_global_atomic_swap_pco:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
      return true;

   default:
      break;
   }
   return false;
}

static void gather_common_store_data(nir_intrinsic_instr *intr,
                                     pco_common_data *common)
{
   nir_src *offset_src;
   unsigned num_components;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
      offset_src = &intr->src[0];
      num_components = intr->def.num_components;
      break;

   default:
      return;
   }

   if (nir_src_is_const(*offset_src) && common->push_consts.used != ~0U) {
      unsigned offset = nir_src_as_uint(*offset_src);
      common->push_consts.used =
         MAX2(common->push_consts.used, offset + num_components);
   } else {
      common->push_consts.used = ~0U;
   }
}

/**
 * \brief Gather common data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_common_data_pass(UNUSED struct nir_builder *b,
                                    nir_intrinsic_instr *intr,
                                    void *cb_data)
{
   pco_data *data = cb_data;
   const bool is_atomic = intr_op_is_atomic(intr->intrinsic);
   data->common.uses.atomics |= is_atomic;
   if (nir_intrinsic_writes_external_memory(intr) ||
       (is_atomic && intr->intrinsic != nir_intrinsic_shared_atomic &&
        intr->intrinsic != nir_intrinsic_shared_atomic_swap))
      data->common.uses.side_effects = true;
   gather_common_store_data(intr, &data->common);

   return false;
}

/**
 * \brief Gathers data common to all shader stages.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_common_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir,
                              gather_common_data_pass,
                              nir_metadata_all,
                              data);

   data->common.uses.side_effects |= nir->info.writes_memory;
   data->common.scratch = nir->scratch_size;
}

/**
 * \brief Gathers shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_data(nir_shader *nir, pco_data *data)
{
   gather_common_data(nir, data);

   switch (nir->info.stage) {
   case MESA_SHADER_FRAGMENT:
      return gather_fs_data(nir, data);

   case MESA_SHADER_VERTEX:
   case MESA_SHADER_GEOMETRY:
      return gather_vs_data(nir, data);

   case MESA_SHADER_COMPUTE:
      return gather_cs_data(nir, data);

   default:
      break;
   }

   UNREACHABLE("");
}

static bool should_vectorize_mem_cb(unsigned align_mul,
                                    unsigned align_offset,
                                    unsigned bit_size,
                                    unsigned num_components,
                                    int64_t hole_size,
                                    nir_intrinsic_instr *low,
                                    nir_intrinsic_instr *high,
                                    void *data)
{
   if (bit_size > 32 || hole_size > 0)
      return false;

   /* Retyping a physical dereference must keep each new component aligned.
    * For example, two byte vectors at byte alignment cannot be treated as
    * a single vector of halfwords.
    */
   if (low->intrinsic == nir_intrinsic_load_deref &&
       nir_deref_mode_may_be(nir_src_as_deref(low->src[0]), nir_var_mem_global) &&
       (bit_size != low->def.bit_size || bit_size != high->def.bit_size) &&
       ((align_mul | align_offset) & ((bit_size / 8) - 1)))
      return false;

   /* Keep explicit buffer operations in the dword format expected by PCO.
    * Dereferences can still be combined at their storage width because the
    * memory access lowering pass will convert those accesses afterward.
    * Never down-type wider loads/stores into sub-dword components.
    */
   if (bit_size < 32) {
      if (low->intrinsic != nir_intrinsic_load_deref &&
          low->intrinsic != nir_intrinsic_store_deref)
         return false;

      unsigned low_bits = low->intrinsic == nir_intrinsic_store_deref
                             ? nir_src_bit_size(low->src[1])
                             : low->def.bit_size;
      unsigned high_bits = high->intrinsic == nir_intrinsic_store_deref
                              ? nir_src_bit_size(high->src[1])
                              : high->def.bit_size;
      if (bit_size < MIN2(low_bits, high_bits))
         return false;
   }

   /* That lowering only covers SSBO, global and shared memory. A uniform or
    * push-constant dereference retyped to narrower components reaches
    * load_ubo as e.g. 16x4, and PCO fetches one dword per component: two
    * dword loads at offsets 4 and 8 (rejected as 32x2 for alignment) then
    * read four dwords and repack their low halves, garbage.
    */
   if (low->intrinsic == nir_intrinsic_load_deref &&
       (bit_size != low->def.bit_size || bit_size != high->def.bit_size) &&
       nir_deref_mode_may_be(nir_src_as_deref(low->src[0]),
                             nir_var_mem_ubo | nir_var_mem_push_const))
      return false;

   if (bit_size == 32 && ((align_mul | align_offset) & 3))
      return false;

   if (num_components > 4 || !nir_num_components_valid(num_components))
      return false;

   if (bit_size == 32) {
      unsigned align = util_next_power_of_two(num_components * sizeof(uint32_t));
      if ((align_mul | align_offset) & (align - 1))
         return false;
   }

   return true;
}

/* PCO ALU instructions work on 32-bit registers. Keep narrow storage and
 * bitcasts intact, and widen integer and 16-bit float arithmetic/comparisons.
 */
static unsigned
pco_lower_alu_bit_size(const nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   const nir_op_info *info = &nir_op_infos[alu->op];

   if (info->is_conversion || nir_op_is_vec_or_mov(alu->op) ||
       alu->op == nir_op_bcsel)
      return 0;

   for (unsigned i = 0; i < info->num_inputs; i++) {
      const nir_alu_type type = info->input_types[i];
      if (nir_alu_type_get_type_size(type) || type == nir_type_bool)
         continue;
      if (type != nir_type_int && type != nir_type_uint &&
          type != nir_type_float)
         return 0;
   }

   const nir_alu_type out = nir_alu_type_get_base_type(info->output_type);
   if (out != nir_type_uint && out != nir_type_int &&
       out != nir_type_float && out != nir_type_bool)
      return 0;

   if (!nir_alu_type_get_type_size(info->output_type) &&
       (alu->def.bit_size == 8 || alu->def.bit_size == 16))
      return 32;

   for (unsigned i = 0; i < info->num_inputs; i++) {
      const unsigned bits = alu->src[i].src.ssa->bit_size;
      if (!nir_alu_type_get_type_size(info->input_types[i]) &&
          (bits == 8 || bits == 16))
         return 32;
   }

   return 0;
}

static bool
fold_constant_address_add(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *add = nir_instr_as_alu(instr);
   if (add->op != nir_op_uadd64_32 || !nir_src_is_const(add->src[2].src))
      return false;

   b->cursor = nir_before_instr(instr);
   uint64_t offset = nir_alu_src_as_uint(add->src[2]);
   if (!offset) {
      nir_def_replace(&add->def, nir_vec2(b, nir_ssa_for_alu_src(b, add, 0),
                                         nir_ssa_for_alu_src(b, add, 1)));
      return true;
   }

   nir_def *base = add->src[0].src.ssa;
   if (add->src[1].src.ssa != base || add->src[0].swizzle[0] != 0 ||
       add->src[1].swizzle[0] != 1 || !nir_src_is_alu(add->src[0].src))
      return false;

   nir_alu_instr *parent = nir_src_as_alu(add->src[0].src);
   if (parent->op != nir_op_uadd64_32 || !nir_src_is_const(parent->src[2].src))
      return false;

   /* Preserve the high-word carry when both increments exceed one dword. */
   offset += nir_alu_src_as_uint(parent->src[2]);
   if (offset > UINT32_MAX)
      return false;

   nir_def_replace(&add->def,
                   nir_uadd64_32(b, nir_ssa_for_alu_src(b, parent, 0),
                                 nir_ssa_for_alu_src(b, parent, 1),
                                 nir_imm_intN_t(b, offset, 32)));
   return true;
}

static bool pco_nir_alu_is_sfu(nir_op op)
{
   switch (op) {
   case nir_op_fdiv:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin:
   case nir_op_fcos:
   case nir_op_fpow:
      return true;
   default:
      return false;
   }
}

static bool pco_nir_scan_fs_if_arm(struct exec_list *cf_list,
                                   unsigned *alu_ops,
                                   unsigned *sfu_ops,
                                   unsigned *tex_ops)
{
   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop)
         return false;
      if (node->type == nir_cf_node_if) {
         nir_if *sub = nir_cf_node_as_if(node);
         if (!pco_nir_scan_fs_if_arm(&sub->then_list, alu_ops, sfu_ops, tex_ops) ||
             !pco_nir_scan_fs_if_arm(&sub->else_list, alu_ops, sfu_ops, tex_ops))
            return false;
         continue;
      }
      nir_block *blk = nir_cf_node_as_block(node);
      nir_foreach_instr (instr, blk) {
         switch (instr->type) {
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            unsigned comps = alu->def.num_components;
            *alu_ops += comps;
            if (pco_nir_alu_is_sfu(alu->op))
               *sfu_ops += comps;
            break;
         }
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
                tex->op == nir_texop_lod)
               return false;
            (*tex_ops)++;
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
            case nir_intrinsic_ddx:
            case nir_intrinsic_ddx_fine:
            case nir_intrinsic_ddx_coarse:
            case nir_intrinsic_ddy:
            case nir_intrinsic_ddy_fine:
            case nir_intrinsic_ddy_coarse:
            case nir_intrinsic_store_output:
            case nir_intrinsic_store_ssbo:
            case nir_intrinsic_image_store:
            case nir_intrinsic_image_deref_store:
            case nir_intrinsic_bindless_image_store:
               return false;
            case nir_intrinsic_store_deref: {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (!d || !d->var || d->var->data.mode == nir_var_shader_out)
                  return false;
               break;
            }
            default:
               if (nir_intrinsic_writes_external_memory(intr))
                  return false;
               break;
            }
            break;
         }
         default:
            break;
         }
      }
   }
   return true;
}

static void pco_nir_mark_expensive_fs_ifs_list(struct exec_list *cf_list)
{
   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         pco_nir_mark_expensive_fs_ifs_list(&loop->body);
         continue;
      }
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      if (nif->control == nir_selection_control_none) {
         unsigned t_alu = 0, t_sfu = 0, t_tex = 0;
         unsigned e_alu = 0, e_sfu = 0, e_tex = 0;
         if (pco_nir_scan_fs_if_arm(&nif->then_list, &t_alu, &t_sfu, &t_tex) &&
             pco_nir_scan_fs_if_arm(&nif->else_list, &e_alu, &e_sfu, &e_tex)) {
            bool then_empty = !t_alu && !t_sfu && !t_tex;
            bool else_empty = !e_alu && !e_sfu && !e_tex;
            unsigned tot_alu = t_alu + e_alu;
            unsigned tot_sfu = t_sfu + e_sfu;
            unsigned tot_tex = t_tex + e_tex;
            bool expensive =
               ((then_empty ^ else_empty) &&
                (tot_alu >= 24 || (tot_sfu >= 1 && tot_alu >= 12) || tot_tex >= 1)) ||
               (!then_empty && !else_empty &&
                (tot_alu >= 32 || tot_sfu >= 2 || tot_tex >= 2));
            if (expensive)
               nif->control = nir_selection_control_dont_flatten;
         }
      }
      pco_nir_mark_expensive_fs_ifs_list(&nif->then_list);
      pco_nir_mark_expensive_fs_ifs_list(&nif->else_list);
   }
}

static bool pco_nir_mark_expensive_fs_ifs(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT || nir->info.internal)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   pco_nir_mark_expensive_fs_ifs_list(&impl->body);
   return false;
}

static void pco_nir_opt(pco_ctx *ctx, nir_shader *nir, bool algebraic)
{
   bool progress;

   unsigned count = 0;
   do {
      progress = false;

      if (count++ > 1000) {
         printf("WARNING! Infinite opt loop!\n");
         break;
      }

      NIR_PASS(progress, nir, nir_shrink_vec_array_vars, nir_var_function_temp);
      NIR_PASS(progress, nir, nir_opt_deref);

      bool progress_opt_memcpy = false;
      NIR_PASS(progress_opt_memcpy, nir, nir_opt_memcpy);
      progress |= progress_opt_memcpy;

      if (progress_opt_memcpy)
         NIR_PASS(progress, nir, nir_split_var_copies);

      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);

      if (!nir->info.var_copies_lowered)
         NIR_PASS(progress, nir, nir_opt_find_array_copies);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);

      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      pco_nir_mark_expensive_fs_ifs(nir);
      nir_opt_peephole_select_options peep_opts = {
         .limit = 64,
         .expensive_alu_ok = true,
      };
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peep_opts);

      NIR_PASS(progress, nir, nir_lower_64bit_phis);
      NIR_PASS(progress, nir, nir_lower_int64);

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_lower_alu);
      NIR_PASS(progress, nir, nir_lower_pack);

      if (algebraic) {
         NIR_PASS(progress, nir, nir_opt_algebraic);
         NIR_PASS(progress, nir, pco_nir_lower_algebraic);
         NIR_PASS(progress, nir, nir_shader_instructions_pass,
                  fold_constant_address_add, nir_metadata_control_flow, NULL);
      }

      NIR_PASS(progress, nir, nir_opt_constant_folding);

      nir_load_store_vectorize_options vectorize_opts = {
         .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_global,
         .callback = should_vectorize_mem_cb,
      };
      NIR_PASS(progress, nir, nir_opt_load_store_vectorize, &vectorize_opts);

      NIR_PASS(progress, nir, nir_opt_shrink_stores, false);
      NIR_PASS(progress, nir, nir_opt_shrink_vectors, true);

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static bool check_mem_writes(nir_builder *b,
                             nir_intrinsic_instr *intr,
                             UNUSED void *cb_data)
{
   b->shader->info.writes_memory |= nir_intrinsic_writes_external_memory(intr);
   return false;
}

static bool preserve_uniform_coordinate_scale(nir_builder *b, nir_alu_instr *alu,
                                               void *data);

static bool needs_rounding_signed_zero_lowering(const nir_instr *instr,
                                                const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if ((alu->def.bit_size != 16 && alu->def.bit_size != 32) ||
       !nir_alu_instr_is_signed_zero_preserve(alu))
      return false;

   switch (alu->op) {
   case nir_op_fceil:
   case nir_op_ffloor:
   case nir_op_ftrunc:
   case nir_op_ffract:
   case nir_op_fsign:
      return true;
   default:
      return false;
   }
}

static nir_def *
lower_rounding_signed_zero(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *result = &alu->def;

   /* Use the bit pattern since a USC float comparison can discard the sign
    * of zero. Floor, ceil and trunc retain the input sign for a zero result.
    * Fract returns positive zero for an integral input.
    */
   const unsigned bit_size = alu->def.bit_size;
   const uint32_t sign_bit = bit_size == 16 ? 0x8000u : 0x80000000u;
   const uint32_t mag_mask = sign_bit - 1u;
   switch (alu->op) {
   case nir_op_fsign:
      return nir_bcsel(b,
                       nir_ieq_imm(b, nir_iand_imm(b, src, mag_mask), 0),
                       src,
                       result);
   case nir_op_ffract:
      return nir_bcsel(b,
                       nir_ieq_imm(b, nir_iand_imm(b, result, mag_mask), 0),
                       nir_imm_intN_t(b, 0, bit_size),
                       result);
   default:
      return nir_bcsel(b,
                       nir_ieq_imm(b, nir_iand_imm(b, result, mag_mask), 0),
                       nir_iand_imm(b, src, sign_bit),
                       result);
   }
}

static bool
canonicalize_explicit_f2f16(UNUSED nir_builder *b,
                            nir_alu_instr *alu,
                            void *cb_data)
{
   if (alu->op != nir_op_f2f16)
      return false;

   const bool *rtz = cb_data;
   alu->op = *rtz ? nir_op_f2f16_rtz : nir_op_f2f16_rtne;
   return true;
}

static bool
needs_float_minmax_lowering(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   return alu->def.bit_size == 32 &&
          (alu->op == nir_op_fmin || alu->op == nir_op_fmax) &&
          (nir_alu_instr_is_signed_zero_preserve(alu) ||
           nir_alu_instr_is_nan_preserve(alu));
}

static nir_def *
lower_float_minmax(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *c = nir_ssa_for_alu_src(b, alu, 1);
   if (!nir_is_denorm_flush_to_zero(b->shader->info.float_controls_execution_mode, 32)) {
      for (unsigned i = 0; i < 2; i++) {
         if (!nir_src_is_const(alu->src[i].src))
            continue;
         uint32_t bits =
            nir_src_comp_as_uint(alu->src[i].src, alu->src[i].swizzle[0]);
         bool uniform_const = !(bits & 0x7fffffffu);
         for (unsigned comp = 1; uniform_const && comp < alu->def.num_components; comp++) {
            uint32_t lane =
               nir_src_comp_as_uint(alu->src[i].src, alu->src[i].swizzle[comp]);
            if (lane != bits)
               uniform_const = false;
         }
         if (!uniform_const)
            continue;
         nir_def *zero = i ? c : a;
         nir_def *x = i ? a : c;
         if (!nir_is_denorm_preserve(b->shader->info.float_controls_execution_mode, 32) &&
             (!nir_alu_instr_is_signed_zero_preserve(alu) ||
              bits == (alu->op == nir_op_fmax ? 0u : 0x80000000u))) {
            nir_def *in_range = alu->op == nir_op_fmax ?
               nir_flt(b, zero, x) : nir_flt(b, x, zero);
            return nir_bcsel(b, in_range, x, zero);
         }
         /* Unsigned FP32 encodings from +0 through +inf are contiguous.
          * Signed integer order starts at -0 and reaches -inf before any
          * negative NaN. Select x in the desired interval, or the literal
          * zero otherwise, including its sign for unordered comparisons. */
         nir_def *in_range = alu->op == nir_op_fmax ?
            nir_ult_imm(b, x, 0x7f800001) : nir_ilt_imm(b, x, -0x007fffff);
         return nir_bcsel(b, in_range, x, zero);
      }
   }
   nir_def *abs_a = nir_iand_imm(b, a, 0x7fffffff);
   nir_def *abs_c = nir_iand_imm(b, c, 0x7fffffff);
   nir_def *result = &alu->def;

   /* FP32 min/max must choose the numeric operand when exactly one is NaN.
    * Classify the operands by bits so the hardware compare cannot flush or
    * otherwise modify their values.
    */
   if (nir_alu_instr_is_nan_preserve(alu)) {
      nir_def *infinity = nir_imm_int(b, 0x7f800000);
      result = nir_bcsel(b, nir_ult(b, infinity, abs_c), a, result);
      result = nir_bcsel(b, nir_ult(b, infinity, abs_a), c, result);
   }

   /* Zeroes compare equal in hardware. Choose the negative zero for min and
    * the positive zero for max when the two inputs have different signs.
    */
   if (nir_alu_instr_is_signed_zero_preserve(alu)) {
      nir_def *both_zero = nir_ieq_imm(b, nir_ior(b, abs_a, abs_c), 0);
      nir_def *zero = alu->op == nir_op_fmin ? nir_ior(b, a, c)
                                           : nir_iand(b, a, c);
      result = nir_bcsel(b, both_zero, zero, result);
   }

   return result;
}

static bool mask_inactive_fragment_write(nir_builder *b,
                                         nir_intrinsic_instr *intr,
                                         void *data);

/**
 * \brief Runs pre-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 */
void pco_preprocess_nir(pco_ctx *ctx, nir_shader *nir)
{
   nir_shader_lower_instructions(nir,
                                 needs_rounding_signed_zero_lowering,
                                 lower_rounding_signed_zero,
                                 NULL);
   nir_shader_lower_instructions(nir,
                                 needs_float_minmax_lowering,
                                 lower_float_minmax,
                                 NULL);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.internal &&
       !nir->info.float_controls_execution_mode)
      NIR_PASS(_, nir, nir_shader_alu_pass, preserve_uniform_coordinate_scale,
               nir_metadata_all, NULL);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      nir_shader_intrinsics_pass(nir, check_mem_writes, nir_metadata_all, NULL);

   if (nir->info.stage == MESA_SHADER_COMPUTE)
      NIR_PASS(_, nir, pco_nir_compute_instance_check);

   if (nir->info.internal)
      NIR_PASS(_, nir, nir_lower_returns);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const struct nir_lower_sysvals_to_varyings_options sysvals_to_varyings = {
         .frag_coord = true,
         .point_coord = true,
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals_to_varyings);
      NIR_PASS(_, nir, nir_lower_terminate_to_demote);
      NIR_PASS(_, nir, nir_lower_halt_to_return);
      NIR_PASS(_, nir, nir_lower_returns);

      if (nir->info.internal)
         NIR_PASS(_, nir, nir_lower_helper_writes, true);
      else
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  mask_inactive_fragment_write, nir_metadata_none, NULL);
   }

   NIR_PASS(_, nir, nir_lower_system_values);

   /* Volatile HelperInvocation reads are turned into is_helper_invocation
    * by system-value lowering. Track them after that pass and after all
    * terminate operations have been lowered to demote.
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_,
               nir,
               nir_lower_compute_system_values,
               &(nir_lower_compute_system_values_options){
                  .lower_cs_local_id_to_index = true,
               });
   }

   NIR_PASS(_, nir, pco_nir_lower_subgroups);

   NIR_PASS(_,
            nir,
            nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir),
            nir_var_shader_out | nir_var_shader_in);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_,
            nir,
            nir_split_struct_vars,
            nir_var_function_temp | nir_var_shader_temp);
   NIR_PASS(_,
            nir,
            nir_split_array_vars,
            nir_var_function_temp | nir_var_shader_temp);

   pco_nir_opt(ctx, nir, true);

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_shader_in | nir_var_shader_out,
            UINT32_MAX);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   if (!nir->info.internal) {
      /* TODO: test with different size_threshold values. */
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_scratch,
               8,
               glsl_get_natural_size_align_bytes,
               glsl_get_word_size_align_bytes);
   }

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp,
            UINT32_MAX);

   pco_nir_opt(ctx, nir, true);
   bool rtz16b =
      !PVR_HAS_FEATURE(ctx->dev_info, usc_alu_roundingmode_rne) ||
      nir_is_rounding_mode_rtz(nir->info.float_controls_execution_mode, 16);
   NIR_PASS(_, nir, nir_shader_alu_pass, canonicalize_explicit_f2f16,
            nir_metadata_all, &rtz16b);
   bool lowered_bits = false;
   NIR_PASS(lowered_bits, nir, nir_lower_bit_size, pco_lower_alu_bit_size, NULL);
   if (lowered_bits) {
      nir_shader_lower_instructions(nir,
                                    needs_rounding_signed_zero_lowering,
                                    lower_rounding_signed_zero,
                                    NULL);
      nir_shader_lower_instructions(nir,
                                    needs_float_minmax_lowering,
                                    lower_float_minmax,
                                    NULL);
   }
   NIR_PASS(_, nir, nir_opt_idiv_const, 32);
   NIR_PASS(_,
            nir,
            nir_lower_idiv,
            &(nir_lower_idiv_options){
               .allow_fp16 = false,
            });

   NIR_PASS(_, nir, nir_scale_fdiv);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32, true);

   NIR_PASS(_, nir, nir_remove_dead_derefs);
   NIR_PASS(_, nir, nir_opt_undef);
   NIR_PASS(_, nir, nir_lower_undef_to_zero);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_,
            nir,
            nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp,
            NULL);

   /* Fold constant offset srcs for IO. */
   NIR_PASS(_,
            nir,
            nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io_array_vars_to_elements_no_indirects,
            nir->info.stage == MESA_SHADER_VERTEX);

   pco_nir_opt(ctx, nir, true);

   if (pco_should_print_nir(nir)) {
      puts("after pco_preprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}

static bool can_remove_var(nir_variable *var, UNUSED void *data)
{
   return !var->data.always_active_io;
}

/**
 * \brief Performs linking optimizations on consecutive NIR shader stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 * \param[in,out] producer_data Producer shader data.
 * \param[in,out] consumer_data Consumer shader data.
 */
void pco_link_nir(pco_ctx *ctx,
                  nir_shader *producer,
                  nir_shader *consumer,
                  pco_data *producer_data,
                  pco_data *consumer_data)
{
   pco_nir_link_multiview(producer, consumer, consumer_data);
   pco_nir_link_clip_cull_vars(producer, consumer);

   nir_lower_io_array_vars_to_elements(producer, consumer);
   nir_validate_shader(producer, "after nir_lower_io_array_vars_to_elements");
   nir_validate_shader(consumer, "after nir_lower_io_array_vars_to_elements");

   NIR_PASS(_, producer, nir_lower_io_vars_to_scalar, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_lower_io_vars_to_scalar, nir_var_shader_in);

   pco_nir_opt(ctx, producer, true);
   pco_nir_opt(ctx, consumer, true);

   if (nir_link_opt_varyings(producer, consumer))
      pco_nir_opt(ctx, consumer, true);

   nir_remove_dead_variables_options rdv = {
      .can_remove_var = can_remove_var,
   };

   NIR_PASS(_, producer, nir_remove_dead_variables, nir_var_shader_out, &rdv);
   NIR_PASS(_, consumer, nir_remove_dead_variables, nir_var_shader_in, &rdv);

   bool progress = nir_remove_unused_varyings(producer, consumer);
   nir_compact_varyings(producer, consumer, true);

   if (progress) {
      NIR_PASS(_, producer, nir_lower_global_vars_to_local);
      NIR_PASS(_, consumer, nir_lower_global_vars_to_local);

      NIR_PASS(_,
               producer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);
      NIR_PASS(_,
               consumer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);

      pco_nir_opt(ctx, producer, true);
      pco_nir_opt(ctx, consumer, true);
   }

   NIR_PASS(_, producer, nir_opt_vectorize_io_vars, nir_var_shader_out);
   NIR_PASS(_, producer, nir_opt_combine_stores, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_opt_vectorize_io_vars, nir_var_shader_in);

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

/**
 * \brief Performs reverse linking optimizations on consecutive NIR shader
 * stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 */
void pco_rev_link_nir(pco_ctx *ctx, nir_shader *producer, nir_shader *consumer)
{
   /* Propagate back/adjust the interpolation qualifiers. */
   nir_foreach_shader_in_variable (in_var, consumer) {
      if (in_var->data.location == VARYING_SLOT_POS ||
          in_var->data.location == VARYING_SLOT_PNTC) {
         in_var->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      } else if (in_var->data.interpolation == INTERP_MODE_NONE) {
         in_var->data.interpolation = INTERP_MODE_SMOOTH;
      }

      nir_foreach_shader_out_variable (out_var, producer) {
         if (!varyings_match(out_var, in_var))
            continue;

         out_var->data.interpolation = in_var->data.interpolation;
         break;
      }
   }

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_rev_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_rev_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

/* Keep memory operations ordered when lowering scoped SPIR-V barriers to
 * coherent accesses. Backend writes complete before later storage operations,
 * and reads in these shaders bypass per-USC caches.
 */
static bool protect_vulkan_memory_access(UNUSED nir_builder *b,
                                         nir_intrinsic_instr *intr,
                                         UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
      if (!nir_deref_mode_may_be(nir_src_as_deref(intr->src[0]),
                                 nir_var_mem_ssbo | nir_var_mem_global))
         return false;
      break;

   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_load_global:
   case nir_intrinsic_store_global:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
      break;

   default:
      return false;
   }

   unsigned access = nir_intrinsic_access(intr);
   unsigned ordered = (access | ACCESS_COHERENT | ACCESS_VOLATILE) &
                      ~ACCESS_CAN_REORDER;
   if (ordered == access)
      return false;

   nir_intrinsic_set_access(intr, ordered);
   return true;
}

/*
 * nir_lower_robust_access moves an access past the end of a buffer to its
 * start. That is enough for Vulkan's robustBufferAccess, but Direct3D wants
 * such a store dropped and such a load to give 0, and it takes nothing for
 * the first words of a buffer that is not bound at all. A load still goes to
 * the start, so that it needs no control flow: the driver has readable memory
 * there for unbound buffers too.
 */
static bool lower_ssbo_bounds(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   unsigned index_src, offset_src, bytes;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
      index_src = 0;
      bytes = intr->num_components * intr->def.bit_size / 8;
      break;
   case nir_intrinsic_store_ssbo:
      index_src = 1;
      bytes = intr->num_components * nir_src_bit_size(intr->src[0]) / 8;
      break;
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      index_src = 0;
      bytes = intr->def.bit_size / 8;
      break;
   default:
      return false;
   }
   offset_src = index_src + 1;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *offset = intr->src[offset_src].ssa;
   nir_def *size = nir_get_ssbo_size(b, 32, intr->src[index_src].ssa);
   nir_def *valid = nir_ult(b, offset, size);
   if (bytes > 1)
      valid = nir_iand(b, valid, nir_uge_imm(b, nir_isub(b, size, offset), bytes));

   if (intr->intrinsic == nir_intrinsic_load_ssbo) {
      nir_src_rewrite(&intr->src[offset_src], nir_bcsel(b, valid, offset, nir_imm_int(b, 0)));
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *zero = nir_imm_zero(b, intr->def.num_components, intr->def.bit_size);
      nir_def *value = nir_bcsel(b, valid, &intr->def, zero);
      nir_def_rewrite_uses_after(&intr->def, value);
      return true;
   }

   const bool has_dest = nir_intrinsic_infos[intr->intrinsic].has_dest;
   nir_def *zero = has_dest ? nir_imm_zero(b, intr->def.num_components, intr->def.bit_size) : NULL;
   nir_def *result = NULL;
   nir_push_if(b, valid);
   {
      nir_instr *access = nir_instr_clone(b->shader, &intr->instr);
      nir_builder_instr_insert(b, access);
      if (has_dest)
         result = &nir_instr_as_intrinsic(access)->def;
   }
   nir_pop_if(b, NULL);
   if (has_dest)
      nir_def_rewrite_uses(&intr->def, nir_if_phi(b, result, zero));
   nir_instr_remove(&intr->instr);
   return true;
}

static bool robustness_filter(const nir_intrinsic_instr *intr,
                              const void *data)
{
   const pco_common_data *common = data;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ubo:
      return common->robust_buffer_access || common->robust_uniform_buffer_access;

   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      if (common->native_texture_fetch)
         return false;   /* lower_ssbo_bounds */
      return common->robust_buffer_access || common->robust_storage_buffer_access;

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap: {
      enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
      /* Render-pass input access is constrained by the fragment footprint. */
      return common->robust_image_access &&
             dim != GLSL_SAMPLER_DIM_SUBPASS &&
             dim != GLSL_SAMPLER_DIM_SUBPASS_MS;
   }

   default:
      return false;
   }
}

/* Keep load grouping within a single read-only fragment block. In particular,
 * do this before Vulkan texture derefs become backend array-index sources, so
 * nir_opt_group_loads can identify the actual resource. Resource writes,
 * control flow and non-ordinary sample modes retain their existing order.
 * The post-RA sample scheduler still proves every physical dependency and
 * retains both waits, with at most one request on each DRC.
 */
static bool can_group_sample_loads(nir_shader *nir)
{
   const bool vertex = nir->info.stage == MESA_SHADER_VERTEX;
   if ((!vertex && nir->info.stage != MESA_SHADER_FRAGMENT) || nir->info.internal)
      return false;

   unsigned functions = 0;
   nir_foreach_function_impl (impl, nir) {
      if (++functions != 1 || !impl->function->is_entrypoint)
         return false;
   }
   if (functions != 1)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   unsigned blocks = 0, samples = 0;
   nir_foreach_block (block, impl) {
      if (++blocks != 1)
         return false;
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if ((tex->op != nir_texop_tex && !(vertex && tex->op == nir_texop_txl)) ||
                tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array ||
                tex->is_sparse || tex->is_shadow || tex->texture_non_uniform ||
                tex->sampler_non_uniform || tex->coord_components != 2 ||
                tex->def.bit_size != 32 ||
                nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
               return false;
            for (unsigned s = 0; s < tex->num_srcs; ++s) {
               switch (tex->src[s].src_type) {
               case nir_tex_src_coord:
               case nir_tex_src_texture_deref:
               case nir_tex_src_sampler_deref:
               case nir_tex_src_texture_handle:
               case nir_tex_src_sampler_handle:
                  break;
               case nir_tex_src_lod:
                  if (!vertex || tex->op != nir_texop_txl)
                     return false;
                  break;
               default:
                  return false;
               }
            }
            ++samples;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_store_output:
               continue;
            case nir_intrinsic_store_deref:
               if (!nir_deref_mode_is(nir_src_as_deref(intr->src[0]),
                                      nir_var_shader_out))
                  return false;
               continue;
            case nir_intrinsic_load_deref:
               if (!nir_deref_mode_is_one_of(nir_src_as_deref(intr->src[0]),
                                             nir_var_shader_in | nir_var_uniform))
                  return false;
               break;
            case nir_intrinsic_load_preamble:
               if (!vertex)
                  return false;
               break;
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_ubo_vec4:
            case nir_intrinsic_load_push_constant:
            case nir_intrinsic_load_uniform:
            case nir_intrinsic_load_input:
            case nir_intrinsic_load_interpolated_input:
            case nir_intrinsic_load_barycentric_pixel:
            case nir_intrinsic_load_barycentric_centroid:
            case nir_intrinsic_load_barycentric_sample:
            case nir_intrinsic_load_barycentric_at_sample:
            case nir_intrinsic_load_barycentric_at_offset:
            case nir_intrinsic_vulkan_resource_index:
            case nir_intrinsic_vulkan_resource_reindex:
            case nir_intrinsic_load_vulkan_descriptor:
               break;
            default:
               return false;
            }
            if (!nir_intrinsic_can_reorder(intr))
               return false;
         } else if (instr->type != nir_instr_type_alu &&
                    instr->type != nir_instr_type_load_const &&
                    instr->type != nir_instr_type_deref &&
                    instr->type != nir_instr_type_undef) {
            return false;
         }
      }
   }
   return samples >= 2;
}

/**
 * \brief Lowers a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
/* Rogue buffer loads read dwords. Reuse NIR's aligned load and masked
 * store lowering for integer storage with smaller component sizes.
 */
static nir_mem_access_size_align
pco_mem_access_size(nir_intrinsic_op intrin, uint8_t bytes, uint8_t bit_size,
                    uint32_t align_mul, uint32_t align_offset,
                    bool offset_is_const, enum gl_access_qualifier access,
                    const void *data)
{
   return (nir_mem_access_size_align){
      .num_components = bit_size < 32 ? 1 : MIN2(4, bytes / 4),
      .bit_size = 32,
      .align = 4,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

/* Both uncovered lanes and lanes demoted by the shader are helpers. Keep
 * them available for derivatives and exclude them from external writes.
 */
static bool mask_inactive_fragment_write(nir_builder *b,
                                         nir_intrinsic_instr *intr,
                                         UNUSED void *data)
{
   if (!nir_intrinsic_writes_external_memory(intr))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *coverage = nir_load_sample_mask_in(b);
   nir_def *active = nir_iand(b, nir_ine_imm(b, coverage, 0),
                             nir_inot(b, nir_is_helper_invocation(b, 1)));
   nir_if *covered = nir_push_if(b, active);
   nir_instr_remove(&intr->instr);
   nir_builder_instr_insert(b, &intr->instr);

   const bool has_result = nir_intrinsic_infos[intr->intrinsic].has_dest;
   nir_def *inactive = NULL;
   if (has_result) {
      nir_push_else(b, covered);
      inactive = nir_imm_zero(b, intr->def.num_components, intr->def.bit_size);
   }
   nir_pop_if(b, covered);

   if (has_result) {
      nir_def *result = nir_if_phi(b, &intr->def, inactive);
      nir_def_rewrite_uses(&intr->def, result);
      nir_phi_instr *phi = nir_instr_as_phi(nir_def_instr(result));
      nir_phi_src *written = nir_phi_get_src_from_block(phi, intr->instr.block);
      nir_src_rewrite(&written->src, &intr->def);
   }

   return true;
}

static bool lower_bounded_global_load(nir_builder *b,
                                      nir_intrinsic_instr *intr,
                                      UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_global_bounded)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = intr->src[0].ssa;
   nir_def *bound = intr->src[1].ssa;
   nir_def *offset = intr->src[2].ssa;
   const unsigned channels = intr->def.num_components;
   const unsigned bits = intr->def.bit_size;
   const unsigned bytes = channels * bits / 8;
   nir_def *in_bounds = nir_iand(b, nir_uge_imm(b, bound, bytes),
      nir_uge(b, nir_iadd_imm(b, bound, -(int)bytes), offset));

   nir_if *inside = nir_push_if(b, in_bounds);
   nir_def *addr = nir_iadd(b, base, nir_u2u64(b, offset));
   nir_def *value = nir_load_global(b, channels, bits, addr,
      .access = nir_intrinsic_access(intr),
      .align_mul = nir_intrinsic_align_mul(intr),
      .align_offset = nir_intrinsic_align_offset(intr));
   nir_push_else(b, inside);
   nir_def *zero = nir_imm_zero(b, channels, bits);
   nir_pop_if(b, inside);
   nir_def_replace(&intr->def, nir_if_phi(b, value, zero));
   return true;
}

static bool lower_sub_dword_global_address(nir_builder *b,
                                          nir_intrinsic_instr *intr,
                                          UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global_2x32: {
      if (intr->def.bit_size >= 32)
         return false;

      b->cursor = nir_before_instr(&intr->instr);
      nir_def *value = nir_load_global(
         b, intr->def.num_components, intr->def.bit_size,
         nir_pack_64_2x32(b, intr->src[0].ssa),
         .access = nir_intrinsic_access(intr),
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr));
      nir_def_replace(&intr->def, value);
      return true;
   }
   case nir_intrinsic_store_global_2x32:
      if (intr->src[0].ssa->bit_size >= 32)
         return false;

      b->cursor = nir_before_instr(&intr->instr);
      nir_store_global(b, intr->src[0].ssa,
                       nir_pack_64_2x32(b, intr->src[1].ssa),
                       .write_mask = nir_intrinsic_write_mask(intr),
                       .access = nir_intrinsic_access(intr),
                       .align_mul = nir_intrinsic_align_mul(intr),
                       .align_offset = nir_intrinsic_align_offset(intr));
      nir_instr_remove(&intr->instr);
      return true;
   default:
      return false;
   }
}

static bool pack_global_address(nir_builder *b,
                                nir_intrinsic_instr *intr,
                                UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
      value = nir_load_global_2x32(b, intr->def.num_components, intr->def.bit_size,
         nir_unpack_64_2x32(b, intr->src[0].ssa),
         .access = nir_intrinsic_access(intr),
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr));
      break;
   case nir_intrinsic_store_global:
      nir_store_global_2x32(b, intr->src[0].ssa,
         nir_unpack_64_2x32(b, intr->src[1].ssa),
         .write_mask = nir_intrinsic_write_mask(intr),
         .access = nir_intrinsic_access(intr),
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr));
      nir_instr_remove(&intr->instr);
      return true;
   case nir_intrinsic_global_atomic:
      value = nir_global_atomic_2x32(b, intr->def.bit_size,
         nir_unpack_64_2x32(b, intr->src[0].ssa), intr->src[1].ssa,
         .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   case nir_intrinsic_global_atomic_swap:
      value = nir_global_atomic_swap_2x32(b, intr->def.bit_size,
         nir_unpack_64_2x32(b, intr->src[0].ssa), intr->src[1].ssa, intr->src[2].ssa,
         .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   default:
      return false;
   }
   nir_def_replace(&intr->def, value);
   return true;
}

static bool
lower_physical_pointer_index(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_deref)
      return false;

   nir_deref_instr *deref = nir_instr_as_deref(instr);
   if (deref->deref_type != nir_deref_type_ptr_as_array ||
       !nir_deref_mode_is(deref, nir_var_mem_global))
      return false;

   /* The two-word address format adds a zero-extended offset. Pointer
    * arithmetic can move backwards, including when NIR merges loads.
    * Keep the signed index and full stride product until after the add.
    */
   const unsigned stride = nir_deref_instr_array_stride(deref);
   unsigned align_mul = 0, align_offset = 0;
   nir_get_explicit_deref_align(deref, false, &align_mul, &align_offset);

   b->cursor = nir_before_instr(instr);
   nir_def *base = nir_pack_64_2x32(b, deref->parent.ssa);
   nir_def *index = nir_i2i64(b, deref->arr.index.ssa);
   nir_def *offset = nir_imul_imm(b, index, stride);
   nir_def *addr = nir_unpack_64_2x32(b, nir_iadd(b, base, offset));
   nir_deref_instr *cast = nir_build_deref_cast_with_alignment(
      b, addr, deref->modes, deref->type, stride, align_mul, align_offset);
   nir_def_replace(&deref->def, &cast->def);
   return true;
}

static bool
pco_unorm8_output_format(enum pipe_format fmt)
{
   return fmt == PIPE_FORMAT_R8G8B8A8_UNORM ||
          fmt == PIPE_FORMAT_B8G8R8A8_UNORM ||
          fmt == PIPE_FORMAT_R8G8B8X8_UNORM ||
          fmt == PIPE_FORMAT_B8G8R8X8_UNORM;
}

enum cond_blend_fact_kind {
   COND_BLEND_FACT_NONE = 0,
   COND_BLEND_FACT_EQ,
   COND_BLEND_FACT_GE_ONE,
};

struct cond_blend_fact {
   enum cond_blend_fact_kind kind;
   nir_def *var;
   unsigned comp;
   float val;
};

struct cond_blend_sim_val {
   bool is_const[4];
   float c[4];
   bool dep_dst[4];
   bool is_ge_one[4];
   bool is_finite[4];
};

static struct cond_blend_fact
extract_cond_blend_fact(nir_def *cond, bool is_then)
{
   struct cond_blend_fact fact = { .kind = COND_BLEND_FACT_NONE };
   if (!cond || cond->num_components != 1 || cond->bit_size != 1)
      return fact;

   nir_scalar s = nir_scalar_resolved(cond, 0);
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_inot) {
      is_then = !is_then;
      s = nir_scalar_chase_alu_src(s, 0);
   }
   if (!nir_scalar_is_alu(s))
      return fact;

   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_fneu && op != nir_op_feq &&
       op != nir_op_fge && op != nir_op_flt)
      return fact;

   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);
   if (a.def->bit_size != 32 || b.def->bit_size != 32)
      return fact;

   bool a_const = nir_scalar_is_const(a);
   bool b_const = nir_scalar_is_const(b);
   if (a_const == b_const)
      return fact;

   nir_scalar var_s = a_const ? b : a;
   float kval = nir_scalar_as_float(a_const ? a : b);
   if (!isfinite(kval))
      return fact;

   /* IEEE-754 exactness (including NaN):
    *   fneu(x, k) == false -> x == k (NaN takes true)
    *   feq(x, k)  == true  -> x == k (NaN takes false)
    *   fge(x, >=1.0) == true -> x >= 1.0 (NaN takes false)
    *   flt(>=1.0, x) == true -> x > 1.0  (NaN takes false)
    */
   if (op == nir_op_fneu && !is_then) {
      fact.kind = COND_BLEND_FACT_EQ;
      fact.var = var_s.def;
      fact.comp = var_s.comp;
      fact.val = kval;
   } else if (op == nir_op_feq && is_then) {
      fact.kind = COND_BLEND_FACT_EQ;
      fact.var = var_s.def;
      fact.comp = var_s.comp;
      fact.val = kval;
   } else if (is_then && kval >= 1.0f &&
              ((!a_const && op == nir_op_fge) ||
               (a_const && op == nir_op_flt))) {
      fact.kind = COND_BLEND_FACT_GE_ONE;
      fact.var = var_s.def;
      fact.comp = var_s.comp;
      fact.val = 1.0f;
   }
   return fact;
}

static void
cond_blend_lookup_comp(nir_def *def, unsigned comp,
                       nir_instr **block_instrs,
                       const struct cond_blend_sim_val *sims,
                       unsigned count,
                       const struct cond_blend_fact *fact,
                       bool *is_const, float *c, bool *dep_dst,
                       bool *is_ge_one, bool *is_finite)
{
   *is_const = false;
   *c = 0.0f;
   *dep_dst = false;
   *is_ge_one = false;
   *is_finite = false;

   if (comp >= 4)
      return;

   for (unsigned i = 0; i < count; ++i) {
      nir_def *d = nir_instr_def(block_instrs[i]);
      if (d == def) {
         *is_const = sims[i].is_const[comp];
         *c = sims[i].c[comp];
         *dep_dst = sims[i].dep_dst[comp];
         *is_ge_one = sims[i].is_ge_one[comp];
         *is_finite = sims[i].is_finite[comp];
         return;
      }
   }

   if (nir_def_instr(def)->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(def));
      if (def->bit_size == 32 && comp < def->num_components) {
         float v = uif(lc->value[comp].u32);
         *is_const = true;
         *c = v;
         *is_finite = isfinite(v);
         *is_ge_one = isfinite(v) && v >= 1.0f;
         return;
      }
   }

   if (fact->kind == COND_BLEND_FACT_EQ && def == fact->var && comp == fact->comp) {
      *is_const = true;
      *c = fact->val;
      *is_finite = true;
      *is_ge_one = fact->val >= 1.0f;
   } else if (fact->kind == COND_BLEND_FACT_GE_ONE &&
              def == fact->var && comp == fact->comp) {
      *is_ge_one = true;
   }
}

static bool
cond_blend_branch_is_dst_free(nir_block *opaque_blk,
                              nir_instr **block_instrs, unsigned count,
                              nir_intrinsic_instr *load_dst,
                              nir_intrinsic_instr *unpack_dst,
                              nir_intrinsic_instr *pack_out,
                              const struct cond_blend_fact *fact)
{
   struct cond_blend_sim_val sims[128];
   memset(sims, 0, count * sizeof(*sims));

   for (unsigned i = 0; i < count; ++i) {
      nir_instr *instr = block_instrs[i];
      if (instr == &load_dst->instr)
         continue;
      if (instr == &unpack_dst->instr) {
         for (unsigned ch = 0; ch < 4; ++ch) {
            sims[i].dep_dst[ch] = true;
            sims[i].is_finite[ch] = true; /* UNORM8 tile read is in [0, 1]. */
         }
         continue;
      }
      if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         nir_def *incoming = NULL;
         nir_foreach_phi_src (psrc, phi) {
            if (psrc->pred == opaque_blk) {
               incoming = psrc->src.ssa;
               break;
            }
         }
         if (!incoming)
            return false;
         unsigned ncomp = MIN2(phi->def.num_components, 4u);
         for (unsigned ch = 0; ch < ncomp; ++ch) {
            cond_blend_lookup_comp(incoming, ch, block_instrs, sims, i, fact,
                                   &sims[i].is_const[ch], &sims[i].c[ch],
                                   &sims[i].dep_dst[ch], &sims[i].is_ge_one[ch],
                                   &sims[i].is_finite[ch]);
         }
         continue;
      }
      if (instr->type == nir_instr_type_load_const) {
         nir_load_const_instr *lc = nir_instr_as_load_const(instr);
         unsigned ncomp = MIN2(lc->def.num_components, 4u);
         if (lc->def.bit_size == 32) {
            for (unsigned ch = 0; ch < ncomp; ++ch) {
               float v = uif(lc->value[ch].u32);
               sims[i].is_const[ch] = true;
               sims[i].c[ch] = v;
               sims[i].is_finite[ch] = isfinite(v);
               sims[i].is_ge_one[ch] = isfinite(v) && v >= 1.0f;
            }
         }
         continue;
      }
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      unsigned ncomp = MIN2(alu->def.num_components, 4u);
      unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned ch = 0; ch < ncomp; ++ch) {
         bool sc[4] = {0}, sd[4] = {0}, sge[4] = {0}, sfin[4] = {0};
         float sv[4] = {0};
         for (unsigned s = 0; s < nsrcs && s < 4; ++s) {
            unsigned src_ch = alu->op >= nir_op_vec2 && alu->op <= nir_op_vec4
               ? alu->src[s].swizzle[0]
               : alu->src[s].swizzle[ch];
            if (alu->op >= nir_op_vec2 && alu->op <= nir_op_vec4 && s != ch)
               continue;
            cond_blend_lookup_comp(alu->src[s].src.ssa, src_ch, block_instrs, sims, i, fact,
                                   &sc[s], &sv[s], &sd[s], &sge[s], &sfin[s]);
         }

         switch (alu->op) {
         case nir_op_mov:
            sims[i].is_const[ch] = sc[0];
            sims[i].c[ch] = sv[0];
            sims[i].dep_dst[ch] = sd[0];
            sims[i].is_ge_one[ch] = sge[0];
            sims[i].is_finite[ch] = sfin[0];
            break;
         case nir_op_vec2:
         case nir_op_vec3:
         case nir_op_vec4:
            if (ch < nsrcs) {
               sims[i].is_const[ch] = sc[ch];
               sims[i].c[ch] = sv[ch];
               sims[i].dep_dst[ch] = sd[ch];
               sims[i].is_ge_one[ch] = sge[ch];
               sims[i].is_finite[ch] = sfin[ch];
            }
            break;
         case nir_op_fneg:
            if (sc[0]) {
               sims[i].is_const[ch] = true;
               sims[i].c[ch] = -sv[0];
               sims[i].is_finite[ch] = isfinite(-sv[0]);
               sims[i].is_ge_one[ch] = isfinite(-sv[0]) && -sv[0] >= 1.0f;
            } else {
               sims[i].dep_dst[ch] = sd[0];
               sims[i].is_finite[ch] = sfin[0];
            }
            break;
         case nir_op_fabs:
            if (sc[0]) {
               float v = fabsf(sv[0]);
               sims[i].is_const[ch] = true;
               sims[i].c[ch] = v;
               sims[i].is_finite[ch] = isfinite(v);
               sims[i].is_ge_one[ch] = isfinite(v) && v >= 1.0f;
            } else {
               sims[i].dep_dst[ch] = sd[0];
               sims[i].is_finite[ch] = sfin[0];
            }
            break;
         case nir_op_fsat:
            if (sc[0]) {
               float v = CLAMP(sv[0], 0.0f, 1.0f);
               sims[i].is_const[ch] = true;
               sims[i].c[ch] = v;
               sims[i].is_finite[ch] = true;
               sims[i].is_ge_one[ch] = v >= 1.0f;
            } else if (sge[0]) {
               sims[i].is_const[ch] = true;
               sims[i].c[ch] = 1.0f;
               sims[i].is_finite[ch] = true;
               sims[i].is_ge_one[ch] = true;
            } else {
               sims[i].dep_dst[ch] = sd[0];
            }
            break;
         case nir_op_fadd:
            if (sc[0] && sc[1]) {
               float v = sv[0] + sv[1];
               sims[i].is_const[ch] = true;
               sims[i].c[ch] = v;
               sims[i].is_finite[ch] = isfinite(v);
               sims[i].is_ge_one[ch] = isfinite(v) && v >= 1.0f;
            } else if (sc[0] && sv[0] == 0.0f && !sd[1]) {
               sims[i].is_const[ch] = sc[1];
               sims[i].c[ch] = sv[1];
               sims[i].dep_dst[ch] = false;
               sims[i].is_ge_one[ch] = sge[1];
               sims[i].is_finite[ch] = sfin[1];
            } else if (sc[1] && sv[1] == 0.0f && !sd[0]) {
               sims[i].is_const[ch] = sc[0];
               sims[i].c[ch] = sv[0];
               sims[i].dep_dst[ch] = false;
               sims[i].is_ge_one[ch] = sge[0];
               sims[i].is_finite[ch] = sfin[0];
            } else {
               sims[i].dep_dst[ch] = sd[0] || sd[1];
               sims[i].is_finite[ch] = sfin[0] && sfin[1];
            }
            break;
         case nir_op_fsub:
            if (sc[0] && sc[1]) {
               float v = sv[0] - sv[1];
               sims[i].is_const[ch] = true;
               sims[i].c[ch] = v;
               sims[i].is_finite[ch] = isfinite(v);
               sims[i].is_ge_one[ch] = isfinite(v) && v >= 1.0f;
            } else if (sc[1] && sv[1] == 0.0f && !sd[0]) {
               sims[i].is_const[ch] = sc[0];
               sims[i].c[ch] = sv[0];
               sims[i].dep_dst[ch] = false;
               sims[i].is_ge_one[ch] = sge[0];
               sims[i].is_finite[ch] = sfin[0];
            } else {
               sims[i].dep_dst[ch] = sd[0] || sd[1];
               sims[i].is_finite[ch] = sfin[0] && sfin[1];
            }
            break;
         case nir_op_fmul:
            if (sc[0] && sc[1]) {
               float v = sv[0] * sv[1];
               sims[i].is_const[ch] = true;
               sims[i].c[ch] = v;
               sims[i].is_finite[ch] = isfinite(v);
               sims[i].is_ge_one[ch] = isfinite(v) && v >= 1.0f;
            } else if ((sc[0] && sv[0] == 0.0f && sfin[1]) ||
                       (sc[1] && sv[1] == 0.0f && sfin[0])) {
               sims[i].is_const[ch] = true;
               sims[i].c[ch] = 0.0f;
               sims[i].dep_dst[ch] = false;
               sims[i].is_finite[ch] = true;
            } else if (sc[0] && sv[0] == 1.0f) {
               sims[i].is_const[ch] = sc[1];
               sims[i].c[ch] = sv[1];
               sims[i].dep_dst[ch] = sd[1];
               sims[i].is_ge_one[ch] = sge[1];
               sims[i].is_finite[ch] = sfin[1];
            } else if (sc[1] && sv[1] == 1.0f) {
               sims[i].is_const[ch] = sc[0];
               sims[i].c[ch] = sv[0];
               sims[i].dep_dst[ch] = sd[0];
               sims[i].is_ge_one[ch] = sge[0];
               sims[i].is_finite[ch] = sfin[0];
            } else {
               sims[i].dep_dst[ch] = sd[0] || sd[1];
               sims[i].is_finite[ch] = sfin[0] && sfin[1];
            }
            break;
         case nir_op_ffma:
            if (sc[0] && sc[1] && sc[2]) {
               float v = fmaf(sv[0], sv[1], sv[2]);
               sims[i].is_const[ch] = true;
               sims[i].c[ch] = v;
               sims[i].is_finite[ch] = isfinite(v);
               sims[i].is_ge_one[ch] = isfinite(v) && v >= 1.0f;
            } else if ((sc[0] && sv[0] == 0.0f && sfin[1]) ||
                       (sc[1] && sv[1] == 0.0f && sfin[0])) {
               sims[i].is_const[ch] = sc[2];
               sims[i].c[ch] = sv[2];
               sims[i].dep_dst[ch] = sd[2];
               sims[i].is_ge_one[ch] = sge[2];
               sims[i].is_finite[ch] = sfin[2];
            } else {
               sims[i].dep_dst[ch] = sd[0] || sd[1] || sd[2];
               sims[i].is_finite[ch] = sfin[0] && sfin[1] && sfin[2];
            }
            break;
         default: {
            bool any_dep = false;
            for (unsigned s = 0; s < nsrcs && s < 4; ++s)
               any_dep |= sd[s];
            sims[i].dep_dst[ch] = any_dep;
            break;
         }
         }
      }
   }

   nir_def *final_val = pack_out->src[0].ssa;
   for (unsigned ch = 0; ch < 4; ++ch) {
      bool is_const, dep_dst, is_ge_one, is_finite;
      float c;
      cond_blend_lookup_comp(final_val, ch, block_instrs, sims, count, fact,
                             &is_const, &c, &dep_dst, &is_ge_one, &is_finite);
      if (dep_dst)
         return false;
   }
   return true;
}

/* When an existing top-level nir_if immediately precedes the terminal UNORM8
 * blend epilogue (load_output + unpack_pco -> blend -> pack_pco + store_output)
 * and one side of the branch proves that the blended output is completely
 * independent of unpack_pco (e.g. dst_factor == 0 from src.a == 1 on
 * ONE_MINUS_SRC_ALPHA), sink load_output + unpack_pco and the blend math into
 * the other branch so opaque pixels skip the tile-buffer unpack and blend.
 */
static bool
pco_nir_sink_conditional_blend(nir_shader *nir, const pco_fs_data *fs)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT || nir->info.internal ||
       !pco_unorm8_output_format(fs->output_formats[FRAG_RESULT_DATA0]))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_block *merge = nir_impl_last_block(impl);
   if (!merge || exec_list_is_empty(&merge->instr_list))
      return false;

   struct exec_node *prev_node = exec_node_get_prev(&merge->cf_node.node);
   if (!prev_node || exec_node_is_head_sentinel(prev_node))
      return false;
   nir_cf_node *prev_cf = exec_node_data(nir_cf_node, prev_node, node);
   if (prev_cf->type != nir_cf_node_if)
      return false;
   nir_if *nif = nir_cf_node_as_if(prev_cf);

   nir_block *then_last = nir_if_last_then_block(nif);
   nir_block *else_last = nir_if_last_else_block(nif);
   if (!then_last || !else_last ||
       nir_block_ends_in_jump(then_last) || nir_block_ends_in_jump(else_last))
      return false;

   nir_instr *block_instrs[128];
   unsigned count = 0;
   nir_intrinsic_instr *load_dst = NULL;
   nir_intrinsic_instr *unpack_dst = NULL;
   nir_intrinsic_instr *pack_out = NULL;
   nir_intrinsic_instr *store_out = NULL;
   nir_foreach_instr (instr, merge) {
      if (count >= ARRAY_SIZE(block_instrs))
         return false;
      nir_def *def = nir_instr_def(instr);
      if (def) {
         nir_foreach_use_including_if (use, def) {
            if (nir_src_is_if(use) || nir_src_parent_instr(use)->block != merge)
               return false;
         }
      }

      if (instr->type == nir_instr_type_phi ||
          instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_alu) {
         if (pack_out || store_out)
            return false;
         block_instrs[count++] = instr;
      } else if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_output) {
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (load_dst || pack_out || store_out || !sem.fb_fetch_output ||
                sem.location != FRAG_RESULT_DATA0 ||
                intr->def.bit_size != 32 || intr->def.num_components != 1 ||
                !nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0]) != 0)
               return false;
            load_dst = intr;
            block_instrs[count++] = instr;
         } else if (intr->intrinsic == nir_intrinsic_unpack_pco) {
            if (!load_dst || unpack_dst || pack_out || store_out ||
                intr->src[0].ssa != &load_dst->def ||
                intr->def.bit_size != 32 || intr->def.num_components != 4 ||
                !pco_unorm8_output_format(nir_intrinsic_format(intr)))
               return false;
            unpack_dst = intr;
            block_instrs[count++] = instr;
         } else if (intr->intrinsic == nir_intrinsic_pack_pco) {
            if (!unpack_dst || pack_out || store_out ||
                intr->src[0].ssa->bit_size != 32 ||
                intr->src[0].ssa->num_components != 4 ||
                !pco_unorm8_output_format(nir_intrinsic_format(intr)))
               return false;
            pack_out = intr;
         } else if (intr->intrinsic == nir_intrinsic_store_output) {
            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (!pack_out || store_out || sem.location != FRAG_RESULT_DATA0 ||
                intr->src[0].ssa != &pack_out->def ||
                !nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1]) != 0)
               return false;
            store_out = intr;
         } else {
            return false;
         }
      } else {
         return false;
      }
   }

   if (!load_dst || !unpack_dst || !pack_out || !store_out)
      return false;

   /* load_dst must only feed unpack_dst. */
   nir_foreach_use (use, &load_dst->def) {
      if (nir_src_parent_instr(use) != &unpack_dst->instr)
         return false;
   }

   bool opaque_is_then = false;
   struct cond_blend_fact fact = { .kind = COND_BLEND_FACT_NONE };
   bool found = false;
   for (unsigned side = 0; side < 2; ++side) {
      bool try_then = side == 1;
      nir_block *cand_opaque = try_then ? then_last : else_last;
      struct cond_blend_fact cand_fact =
         extract_cond_blend_fact(nif->condition.ssa, try_then);
      if (cond_blend_branch_is_dst_free(cand_opaque, block_instrs, count,
                                        load_dst, unpack_dst, pack_out, &cand_fact)) {
         opaque_is_then = try_then;
         fact = cand_fact;
         found = true;
         break;
      }
   }
   if (!found)
      return false;

   nir_block *opaque_blk = opaque_is_then ? then_last : else_last;
   nir_block *slow_blk = opaque_is_then ? else_last : then_last;

   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   if (!remap)
      return false;

   nir_builder b_op = nir_builder_at(nir_after_block(opaque_blk));
   nir_builder b_slow = nir_builder_at(nir_after_block(slow_blk));
   nir_builder b_m = nir_builder_at(nir_before_instr(&pack_out->instr));

   /* Ensure store_out's offset lives in merge before moving instructions out. */
   nir_src_rewrite(&store_out->src[1], nir_imm_int(&b_m, 0));

   /* Populate remap table for the dst-free opaque branch. */
   if (fact.kind == COND_BLEND_FACT_EQ) {
      if (fact.var->num_components == 1) {
         _mesa_hash_table_insert(remap, fact.var, nir_imm_float(&b_op, fact.val));
      } else {
         nir_def *comps[4];
         for (unsigned c = 0; c < fact.var->num_components && c < 4; ++c) {
            comps[c] = (c == fact.comp)
               ? nir_imm_float(&b_op, fact.val)
               : nir_channel(&b_op, fact.var, c);
         }
         _mesa_hash_table_insert(remap, fact.var,
                                 nir_vec(&b_op, comps, fact.var->num_components));
      }
   }
   _mesa_hash_table_insert(remap, &unpack_dst->def,
                           nir_imm_vec4(&b_op, 0.0f, 0.0f, 0.0f, 0.0f));

   for (unsigned i = 0; i < count; ++i) {
      nir_instr *instr = block_instrs[i];
      if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         nir_def *op_in = NULL;
         nir_foreach_phi_src (psrc, phi) {
            if (psrc->pred == opaque_blk) {
               op_in = psrc->src.ssa;
               break;
            }
         }
         struct hash_entry *e = _mesa_hash_table_search(remap, op_in);
         _mesa_hash_table_insert(remap, &phi->def, e ? e->data : op_in);
         continue;
      }
      if (instr == &load_dst->instr || instr == &unpack_dst->instr)
         continue;
      if (fact.kind == COND_BLEND_FACT_GE_ONE &&
          instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_fsat) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components == 1 &&
             alu->src[0].src.ssa == fact.var &&
             alu->src[0].swizzle[0] == fact.comp) {
            _mesa_hash_table_insert(remap, &alu->def, nir_imm_float(&b_op, 1.0f));
            continue;
         }
      }
      nir_instr *cloned = nir_instr_clone_deep(nir, instr, remap);
      nir_builder_instr_insert(&b_op, cloned);
   }

   struct hash_entry *op_entry =
      _mesa_hash_table_search(remap, pack_out->src[0].ssa);
   nir_def *opaque_final = op_entry ? op_entry->data : pack_out->src[0].ssa;
   _mesa_hash_table_destroy(remap, NULL);

   /* Rewrite merge phis to their slow-branch incoming values and move all
    * original merge instructions (including load_dst + unpack_dst) into slow_blk. */
   for (unsigned i = 0; i < count; ++i) {
      nir_instr *instr = block_instrs[i];
      if (instr->type != nir_instr_type_phi)
         continue;
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_def *slow_in = NULL;
      nir_foreach_phi_src (psrc, phi) {
         if (psrc->pred == slow_blk) {
            slow_in = psrc->src.ssa;
            break;
         }
      }
      nir_def_rewrite_uses(&phi->def, slow_in);
   }

   nir_src_rewrite(&load_dst->src[0], nir_imm_int(&b_slow, 0));
   for (unsigned i = 0; i < count; ++i) {
      nir_instr *instr = block_instrs[i];
      if (instr->type == nir_instr_type_phi)
         continue;
      nir_instr_move(nir_after_block(slow_blk), instr);
   }
   for (unsigned i = 0; i < count; ++i) {
      if (block_instrs[i]->type == nir_instr_type_phi)
         nir_instr_remove(block_instrs[i]);
   }

   nir_def *slow_final = pack_out->src[0].ssa;
   b_slow.cursor = nir_after_block(slow_blk);
   b_op.cursor = nir_after_block(opaque_blk);

   nir_def *phi_defs[4];
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *s_ch = nir_channel(&b_slow, slow_final, c);
      nir_def *o_ch = nir_channel(&b_op, opaque_final, c);
      nir_phi_instr *phi = nir_phi_instr_create(nir);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, slow_blk, s_ch);
      nir_phi_instr_add_src(phi, opaque_blk, o_ch);
      nir_instr_insert_before_block(merge, &phi->instr);
      phi_defs[c] = &phi->def;
   }

   b_m.cursor = nir_before_instr(&pack_out->instr);
   nir_def *merged = nir_vec(&b_m, phi_defs, 4);
   nir_src_rewrite(&pack_out->src[0], merged);
   nif->control = nir_selection_control_dont_flatten;

   nir_progress(true, impl, nir_metadata_none);

   bool opt_progress;
   do {
      opt_progress = false;
      NIR_PASS(opt_progress, nir, nir_opt_constant_folding);
      NIR_PASS(opt_progress, nir, nir_opt_algebraic);
      NIR_PASS(opt_progress, nir, nir_opt_copy_prop);
      NIR_PASS(opt_progress, nir, nir_opt_dce);
   } while (opt_progress);

   /* On UNORM8 pack_pco, pck.scale.u8888 clamps to [0, 1] directly, so a
    * top-level non-exact fsat on the opaque branch feeding pack_pco via phi is
    * redundant and would otherwise block empty-else hoisting. */
   nir_foreach_phi (phi, merge) {
      nir_foreach_phi_src (psrc, phi) {
         if (psrc->pred != opaque_blk)
            continue;
         nir_def *d = psrc->src.ssa;
         if (nir_def_instr(d)->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(d));
            if (alu->op == nir_op_fsat && !nir_alu_instr_is_exact(alu) &&
                alu->def.num_components == 1) {
               nir_def *raw = alu->src[0].src.ssa;
               if (raw->num_components > 1) {
                  b_op.cursor = nir_after_block(opaque_blk);
                  raw = nir_channel(&b_op, raw, alu->src[0].swizzle[0]);
               }
               nir_src_rewrite(&psrc->src, raw);
            }
         }
      }
   }
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   return true;
}

static bool pco_nir_prepare_packed_u8_blend(nir_shader *nir)
{
   if (nir->info.internal || nir->info.fs.uses_discard ||
       nir->info.fs.uses_fbfetch_output || nir->info.writes_memory ||
       nir->info.float_controls_execution_mode)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_block *last_block = nir_impl_last_block(impl);
   nir_intrinsic_instr *color_store = NULL;

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_terminate:
         case nir_intrinsic_terminate_if:
            return false;
         case nir_intrinsic_store_deref: {
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (nir_deref_mode_is(deref, nir_var_shader_out))
               return false;
            break;
         }
         case nir_intrinsic_store_output: {
            struct nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if ((sem.location != FRAG_RESULT_DATA0 && sem.location != FRAG_RESULT_COLOR) ||
                sem.dual_source_blend_index != 0)
               return false;
            if (color_store || block != last_block ||
                nir_intrinsic_write_mask(intr) != 0xf ||
                nir_intrinsic_component(intr) != 0 ||
                nir_src_num_components(intr->src[0]) != 4 ||
                nir_src_bit_size(intr->src[0]) != 32 ||
                !nir_src_is_const(intr->src[1]) ||
                nir_src_as_uint(intr->src[1]) != 0)
               return false;
            color_store = intr;
            break;
         }
         default:
            break;
         }
      }
   }

   if (!color_store)
      return false;

   nir_builder b = nir_builder_at(nir_before_instr(&color_store->instr));
   nir_def *clamped = nir_fsat(&b, color_store->src[0].ssa);
   nir_src_rewrite(&color_store->src[0], clamped);
   return true;
}

static bool
strip_phase1_input_fsat(nir_builder *b, nir_alu_instr *alu, void *cb_data)
{
   if (alu->op != nir_op_fsat || alu->def.num_components != 1)
      return false;
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(alu->src[0].src.ssa,
                                                       alu->src[0].swizzle[0]));
   nir_instr *def_instr = nir_def_instr(s.def);
   if (def_instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(def_instr);
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;
   nir_def_replace(&alu->def, nir_mov_scalar(b, s));
   return true;
}

void pco_lower_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   if (nir->info.stage == MESA_SHADER_VERTEX && nir->xfb_info)
      pco_nir_link_clip_cull_vars(nir, NULL);

   NIR_PASS(_,
            nir,
            nir_opt_access,
            &(nir_opt_access_options){ .is_vulkan = true });

   NIR_PASS(_, nir, nir_opt_barrier_modes);
   NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);
   if (nir->info.assume_no_data_races) {
      NIR_PASS(_, nir, nir_lower_memory_model);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, protect_vulkan_memory_access,
               nir_metadata_control_flow, NULL);
   }

   const bool allow_shared_spill = nir->info.stage == MESA_SHADER_COMPUTE &&
                                   data->cs.local_mem_dwords != 0;
   if (!allow_shared_spill)
      NIR_PASS(_, nir, pco_nir_lower_barriers, data);

   if (!nir->info.assume_no_data_races)
      NIR_PASS(_, nir, nir_lower_memory_model);

   NIR_PASS(_, nir, nir_opt_licm);

   NIR_PASS(_, nir, nir_lower_memcpy);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_opt_vectorize_io_vars, nir_var_shader_out);

   if (data->common.variable_storage_buffer_pointers) {
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
               nir_address_format_vec2_index_32bit_offset);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
               nir_address_format_64bit_bounded_global);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               lower_bounded_global_load, nir_metadata_none, NULL);
   } else {
      NIR_PASS(_, nir, nir_lower_explicit_io,
               nir_var_mem_ubo | nir_var_mem_ssbo,
               nir_address_format_vec2_index_32bit_offset);
   }

   NIR_PASS(_, nir, nir_shader_instructions_pass, lower_physical_pointer_index,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_global,
            nir_address_format_2x32bit_global);
   NIR_PASS(_, nir, pco_nir_lower_algebraic);

   nir_move_options move_options = nir_move_load_global | nir_move_load_ubo |
                                   nir_move_load_ssbo | nir_move_load_input |
                                   nir_move_load_frag_coord | nir_move_alu |
                                   nir_move_comparisons | nir_move_copies;

   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   if (!nir->info.shared_memory_explicit_layout) {
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_explicit_types,
               nir_var_mem_shared,
               shared_var_info);
   }

   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_push_const | nir_var_mem_shared,
            nir_address_format_32bit_offset);
   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_mem_push_const | nir_var_mem_shared,
            NULL,
            NULL);

   if (allow_shared_spill) {
      /* Leave space for common-store descriptors, workgroup IDs and barriers. */
      const unsigned budget = 3 * data->cs.local_mem_dwords;
      if (nir->info.shared_size > budget) {
         const unsigned slots = PVR_GET_FEATURE_VALUE(ctx->dev_info, usc_slots, 1);
         const unsigned threads = nir->info.workgroup_size[0] *
                                  nir->info.workgroup_size[1] *
                                  nir->info.workgroup_size[2];
         const bool use_pool = threads > ROGUE_MAX_INSTANCES_PER_TASK;
         data->cs.global_shmem_bytes = ALIGN_POT(nir->info.shared_size, 16);
         data->cs.global_shmem_base = ALIGN_POT(data->common.shareds, 2);
         data->common.shareds = data->cs.global_shmem_base + 2;
         data->cs.global_shmem_pool_slots =
            use_pool ? PCO_GLOBAL_SHMEM_POOL_SLOTS : 0;
         data->cs.zero_global_shmem = nir->info.zero_initialize_shared_memory;
         nir->info.shared_size = data->cs.global_shmem_bytes;
         if (use_pool) {
            NIR_PASS(_, nir, nir_lower_returns);
            data->common.uses.atomics = true;
         }
         NIR_PASS(_, nir, pco_nir_lower_shared_io_to_global,
                  data->cs.global_shmem_base, slots,
                  data->cs.global_shmem_pool_slots);
         /* Reserve on-chip coeff dword 0 for the acquired pool slot index and
          * dword 1 for the exiting-slot counter when pooling multi-slot WGs.
          */
         nir->info.shared_size = use_pool ? 8 : 0;
         nir->info.zero_initialize_shared_memory = use_pool;
      }
      /* The linked barrier helper retains its on-chip coefficient counter. */
      NIR_PASS(_, nir, pco_nir_lower_barriers, data);
   }

   NIR_PASS(_, nir, pco_nir_lower_subgroup_cross_lane);

   if (data->common.native_texture_fetch && data->common.robust_buffer_access)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_ssbo_bounds, nir_metadata_none, NULL);

   if (data->common.robust_buffer_access ||
       data->common.robust_uniform_buffer_access ||
       data->common.robust_storage_buffer_access ||
       data->common.robust_image_access)
      NIR_PASS(_, nir, nir_lower_robust_access, robustness_filter, &data->common);

   if (data->common.null_descriptor) {
      NIR_PASS(_,
               nir,
               pco_nir_lower_null_descriptors,
               pco_nir_lower_null_descriptor_all);
   }

   if (can_group_sample_loads(nir)) {
      const bool vertex = nir->info.stage == MESA_SHADER_VERTEX;
      NIR_PASS(_, nir, nir_opt_group_loads,
               vertex ? nir_group_all : nir_group_same_resource_only, vertex ? 64 : 8);
   }

   const nir_lower_mem_access_bit_sizes_options access_sizes = {
      .callback = pco_mem_access_size,
      .modes = nir_var_mem_ubo | nir_var_mem_push_const | nir_var_mem_ssbo |
               nir_var_mem_global | nir_var_mem_shared |
               nir_var_function_temp,
      .may_lower_unaligned_stores_to_atomics = true,
   };
   /* The common memory pass needs scalar addresses to lower sub-dword
    * physical buffer accesses. Keep other physical addresses in PCO's
    * native format and split the lowered addresses after that pass.
    */
   bool sub_dword_global_access = false;
   NIR_PASS(sub_dword_global_access, nir, nir_shader_intrinsics_pass,
            lower_sub_dword_global_address, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &access_sizes);

   NIR_PASS(_, nir, pco_nir_lower_vk, data);
   if (sub_dword_global_access || data->common.variable_storage_buffer_pointers)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               pack_global_address, nir_metadata_control_flow, NULL);
   if (nir->info.stage == MESA_SHADER_FRAGMENT && data->fs.is_phase1_blend) {
      NIR_PASS(_, nir, nir_lower_blend, &data->fs.blend_opts);
      if (util_format_is_unorm(data->fs.output_formats[FRAG_RESULT_DATA0])) {
         NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
         NIR_PASS(_, nir, nir_shader_alu_pass, strip_phase1_input_fsat,
                  nir_metadata_control_flow, NULL);
      }
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, nir, nir_opt_algebraic);
         NIR_PASS(progress, nir, nir_opt_constant_folding);
         NIR_PASS(progress, nir, nir_opt_copy_prop);
         NIR_PASS(progress, nir, nir_opt_dce);
      } while (progress);
      nir_opt_peephole_select_options peep_opts = {
         .limit = 0,
         .discard_ok = true,
      };
      NIR_PASS(_, nir, nir_opt_peephole_select, &peep_opts);
      NIR_PASS(_, nir, pco_nir_pfo, &data->fs);
      NIR_PASS(_, nir, pco_nir_lower_fs_intrinsics);
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
      pco_nir_opt(ctx, nir, true);
      return;
   }

   NIR_PASS(_, nir, pco_nir_lower_io);

   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            glsl_type_size,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   nir_variable_mode vec_modes = nir->info.stage == MESA_SHADER_FRAGMENT
                                    ? nir_var_shader_out
                                    : nir_var_shader_in;
   NIR_PASS(_, nir, nir_lower_io_to_scalar, vec_modes, NULL, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_vectorize_io, vec_modes, false);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_constant_folding);

   /* Internal shaders will be using invalid32 types at this stage. */
   if (!nir->info.internal)
      NIR_PASS(_, nir, nir_unlower_io_to_vars, true);

   if (nir->info.stage == MESA_SHADER_VERTEX)
      NIR_PASS(_, nir, pco_nir_lower_clip_cull_vars);

   NIR_PASS(_, nir, pco_nir_lower_images, data, ctx);
   NIR_PASS(_, nir, pco_nir_lower_atomics, data);
   NIR_PASS(_,
            nir,
            nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_txd_cube_map = true,
               .lower_tg4_offsets = true,
               .lower_txf_offset = data->common.robust_image_access,
            });
   NIR_PASS(_, nir, pco_nir_lower_tex, data, ctx);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* nir_lower_blend marks uses_sample_shading for per-sample tile reads;
       * preserve the shader's actual sample-shading requirement so pixel-rate
       * blended draws still use pixel-center gl_FragCoord.xy (while DOUTU
       * sample rate uses FULL whenever fs.uses.fbfetch is set). */
      bool orig_sample_shading = nir->info.fs.uses_sample_shading;
      NIR_PASS(_, nir, pco_nir_lower_alpha_to_coverage, &data->fs);

      if (data->fs.packed_u8_blend != PCO_PACKED_U8_BLEND_NONE) {
         if (pvr_get_packed_bvnc(ctx->dev_info) == PVR_BVNC_PACK(36, 56, 104, 183) &&
             pco_nir_prepare_packed_u8_blend(nir)) {
            /* Clamp already inserted; skip F32 blend lowering and lower to
             * packed F16SOP U8 blend in pco_group_instrs. */
         } else {
            data->fs.packed_u8_blend = PCO_PACKED_U8_BLEND_NONE;
            NIR_PASS(_, nir, nir_lower_blend, &data->fs.blend_opts);
         }
      } else {
         NIR_PASS(_, nir, nir_lower_blend, &data->fs.blend_opts);
      }
      nir_foreach_shader_out_variable_safe (var, nir) {
         if (var->data.index > 0)
            exec_node_remove(&var->node);
      }
      nir->info.fs.uses_sample_shading = orig_sample_shading;

      nir_opt_peephole_select_options peep_opts = {
         .limit = 0,
         .discard_ok = true,
      };
      NIR_PASS(_, nir, nir_opt_peephole_select, &peep_opts);
      if (!data->fs.is_phase1_blend)
         NIR_PASS(_, nir, pco_nir_lower_interpolation, &data->fs);
      NIR_PASS(_, nir, pco_nir_pfo, &data->fs);
      NIR_PASS(_, nir, pco_nir_lower_fs_intrinsics);
   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* If needed, duplicate the point size for xfb prior to it being clamped.
       */
      NIR_PASS(_, nir, pco_nir_point_size_xfb);

      NIR_PASS(_,
               nir,
               nir_lower_point_size,
               PVR_POINT_SIZE_RANGE_MIN,
               PVR_POINT_SIZE_RANGE_MAX);

      if (!nir->info.internal && !data->vs.omit_default_point_size)
         NIR_PASS(_, nir, pco_nir_point_size);

      NIR_PASS(_, nir, pco_nir_pvi, &data->vs);
      NIR_PASS(_, nir, pco_nir_lower_vs_intrinsics);
   }

   if (data->common.uses.usclib) {
      assert(ctx->usclib);

      nir_link_shader_functions(nir, ctx->usclib);
      NIR_PASS(_, nir, nir_inline_functions);
      nir_remove_non_entrypoints(nir);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_derefs);
      NIR_PASS(_,
               nir,
               nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp,
               NULL);
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_explicit_types,
               nir_var_shader_temp | nir_var_function_temp,
               glsl_get_cl_type_size_align);

      NIR_PASS(_, nir, nir_opt_idiv_const, 32);
      NIR_PASS(_,
               nir,
               nir_lower_idiv,
               &(nir_lower_idiv_options){
                  .allow_fp16 = false,
               });
   }

   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_shader_in | nir_var_shader_out,
            NULL,
            NULL);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dead_write_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   pco_nir_opt(ctx, nir, true);

   vec_modes = nir_var_shader_in;
   /* Fragment shader needs scalar writes after pfo. */
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      vec_modes |= nir_var_shader_out;

   NIR_PASS(_, nir, nir_opt_vectorize_io, vec_modes, false);

   /* Special case for frag coords:
    * - x,y come from (non-consecutive) special regs - always scalar.
    * - z,w are iterated and driver will make sure they're consecutive.
    *   - TODO: keep scalar for now, but add pass to vectorize.
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_,
               nir,
               nir_lower_io_to_scalar,
               nir_var_shader_in,
               frag_in_scalar_filter,
               nir);
   }

   pco_nir_opt(ctx, nir, true);

   if (pco_should_print_nir(nir)) {
      puts("after pco_lower_nir:");
      nir_print_shader(nir, stdout);
   }
}

static bool is_phi_with_undefs(const nir_instr *instr,
                               UNUSED const void *cb_data)
{
   if (instr->type != nir_instr_type_phi)
      return false;

   nir_phi_instr *phi = nir_instr_as_phi(instr);

   nir_foreach_phi_src (phi_src, phi) {
      if (nir_src_is_undef(phi_src->src))
         return true;
   }

   return false;
}

static nir_def *
lower_phi_with_undefs(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   nir_phi_instr *phi = nir_instr_as_phi(instr);

   nir_foreach_phi_src (phi_src, phi) {
      if (nir_src_is_undef(phi_src->src)) {
         b->cursor = nir_after_block(phi_src->pred);
         nir_src_rewrite(&phi_src->src,
                         nir_imm_intN_t(b, 0, phi_src->src.ssa->bit_size));
      }
   }

   return NIR_LOWER_INSTR_PROGRESS;
}

static bool block_in_loop(const nir_block *block)
{
   for (const nir_cf_node *node = &block->cf_node; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

static nir_loop *outermost_loop_for_block(nir_block *block)
{
   nir_loop *outer = NULL;
   for (nir_cf_node *node = &block->cf_node; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         outer = nir_cf_node_as_loop(node);
   }
   return outer;
}

static bool pco_hoist_loop_non_special_consts(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE || nir->info.internal)
      return false;

   struct hoisted_const {
      nir_loop *loop;
      uint32_t val;
      nir_def *def;
   } hoisted[16];
   unsigned num_hoisted = 0;
   bool progress = false;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_loop *outer = outermost_loop_for_block(block);
         if (!outer)
            continue;

         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_load_const)
               continue;

            nir_load_const_instr *nconst = nir_instr_as_load_const(instr);
            if (nconst->def.num_components != 1 || nconst->def.bit_size != 32)
               continue;

            uint32_t val = nir_const_value_as_uint(nconst->value[0], 32);
            if (pco_has_const_reg(val))
               continue;

            nir_def *existing = NULL;
            unsigned loop_count = 0;
            for (unsigned i = 0; i < num_hoisted; i++) {
               if (hoisted[i].loop == outer) {
                  loop_count++;
                  if (hoisted[i].val == val) {
                     existing = hoisted[i].def;
                     break;
                  }
               }
            }

            if (existing) {
               nir_def_rewrite_uses(&nconst->def, existing);
               nir_instr_remove(instr);
               progress = true;
               continue;
            }

            if (loop_count >= 8 || num_hoisted >= ARRAY_SIZE(hoisted))
               continue;

            nir_instr_move(nir_before_cf_node(&outer->cf_node), instr);
            hoisted[num_hoisted++] = (struct hoisted_const){
               .loop = outer,
               .val = val,
               .def = &nconst->def,
            };
            progress = true;
         }
      }

      if (progress)
         nir_progress(true, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool is_barrier_sleep_loop(nir_loop *loop)
{
   foreach_list_typed (nir_cf_node, node, node, &loop->body) {
      if (node->type != nir_cf_node_block)
         continue;
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_mutex_pco &&
                nir_intrinsic_mutex_op_pco(intr) ==
                   PCO_MUTEX_OP_RELEASE_SLEEP)
               return true;
         }
      }
   }
   return false;
}

static uint64_t estimate_cs_cf_list_work(struct exec_list *cf_list)
{
   uint64_t work = 0;
   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               work += 8;
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               switch (alu->op) {
               case nir_op_fsin:
               case nir_op_fcos:
               case nir_op_fsqrt:
               case nir_op_frsq:
               case nir_op_fexp2:
               case nir_op_flog2:
               case nir_op_frcp:
               case nir_op_fdiv:
               case nir_op_fpow:
                  work += 4;
                  break;
               default:
                  work += 1;
                  break;
               }
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_dma_ld_pco:
               case nir_intrinsic_dma_st_pco:
               case nir_intrinsic_dma_st_tiled_pco:
               case nir_intrinsic_load_global:
               case nir_intrinsic_store_global:
               case nir_intrinsic_load_global_2x32:
               case nir_intrinsic_store_global_2x32:
               case nir_intrinsic_load_ssbo:
               case nir_intrinsic_store_ssbo:
               case nir_intrinsic_image_load:
               case nir_intrinsic_image_store:
               case nir_intrinsic_bindless_image_load:
               case nir_intrinsic_bindless_image_store:
                  work += 8;
                  break;
               case nir_intrinsic_ssbo_atomic:
               case nir_intrinsic_ssbo_atomic_swap:
               case nir_intrinsic_global_atomic:
               case nir_intrinsic_global_atomic_swap:
               case nir_intrinsic_global_atomic_2x32:
               case nir_intrinsic_global_atomic_swap_2x32:
               case nir_intrinsic_global_atomic_pco:
               case nir_intrinsic_global_atomic_swap_pco:
               case nir_intrinsic_shared_atomic:
               case nir_intrinsic_shared_atomic_swap:
               case nir_intrinsic_image_atomic:
               case nir_intrinsic_image_atomic_swap:
               case nir_intrinsic_mutex_pco:
               case nir_intrinsic_barrier:
                  work += 16;
                  break;
               default:
                  work += 1;
                  break;
               }
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         uint64_t then_w = estimate_cs_cf_list_work(&nif->then_list);
         uint64_t else_w = estimate_cs_cf_list_work(&nif->else_list);
         work += MAX2(then_w, else_w);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         uint64_t body_w = estimate_cs_cf_list_work(&loop->body);
         uint64_t trips = 256;
         if (loop->info && loop->info->max_trip_count > 0)
            trips = loop->info->max_trip_count;
         else if (loop->info && loop->info->guessed_trip_count > 0)
            trips = loop->info->guessed_trip_count;
         else if (is_barrier_sleep_loop(loop))
            trips = 2;
         uint64_t loop_w = body_w * MIN2(trips, 1000000ULL);
         work += MIN2(loop_w, 100000000ULL);
         break;
      }
      default:
         break;
      }
   }
   return MIN2(work, 100000000ULL);
}

static bool
remat_load_const(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   if (instr->type != nir_instr_type_load_const)
      return false;

   nir_load_const_instr *nconst = nir_instr_as_load_const(instr);

   if (list_is_singular(&nconst->def.uses))
      return false;

   /* nir_foreach_use_safe below skips if-condition uses, and a phi source
    * cannot get a new instruction "before" the phi. Removing the constant
    * would leave such uses pointing at a removed instruction: later code
    * crashed in nir_instr_insert or read a garbage condition (miscompiled
    * D2D glyph shaders). Keep those constants as they are. */
   nir_foreach_use_including_if (src, &nconst->def) {
      if (nir_src_is_if(src) ||
          nir_src_parent_instr(src)->type == nir_instr_type_phi)
         return false;
   }

   if (b->shader->info.stage == MESA_SHADER_COMPUTE &&
       !b->shader->info.internal &&
       nconst->def.num_components == 1 && nconst->def.bit_size == 32 &&
       !pco_has_const_reg(nir_const_value_as_uint(nconst->value[0], 32))) {
      nir_foreach_use (src, &nconst->def) {
         if (block_in_loop(nir_src_parent_instr(src)->block))
            return false;
      }
   }

   nir_foreach_use_safe (src, &nconst->def) {
      nir_instr *use_instr = nir_src_parent_instr(src);
      b->cursor = nir_before_instr(use_instr);

      nir_def *remat_const = nir_build_imm(b,
                                           nconst->def.num_components,
                                           nconst->def.bit_size,
                                           nconst->value);

      nir_src_rewrite(src, remat_const);
   }

   nir_instr_remove(instr);

   return true;
}
/** Select small, statically addressed UBO ranges for PDS preloading.
 *
 * Only unconditional entry-block reads establish the range. A conditional
 * out-of-range read need not execute, so using it to extend a speculative DMA
 * could invalidate otherwise legal reads of a smaller descriptor. This first
 * implementation leaves robust, volatile/coherent, dynamic descriptor,
 * compute, barrier-using and memory-writing shaders on the existing load path.
 * Fragment discard/demote/terminate also retains the original loads.
 */
static void gather_ubo_preloads(nir_shader *nir, pco_common_data *common)
{
   common->num_ubo_preloads = 0;
   if (!debug_get_bool_option("PVR_UBO_PRELOAD", true) || nir->info.internal ||
       (nir->info.stage != MESA_SHADER_VERTEX &&
        nir->info.stage != MESA_SHADER_FRAGMENT) || nir->info.writes_memory ||
       common->uses.barriers || common->robust_uniform_buffer_access ||
       common->null_descriptor)
      return;

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       (!debug_get_bool_option("PVR_FS_UBO_PRELOAD", true) ||
        nir->info.fs.uses_discard))
      return;

   /* The sticky uses.barriers bit above also rejects barriers already removed
    * by pco_nir_lower_barriers. Keep this scan for any remaining barriers.
    */
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier)
            return;
      }
   }

   struct {
      uint32_t packed_desc;
      uint32_t elem;
      uint32_t lo;
      uint32_t hi;
   } ubos[16];
   unsigned num_ubos = 0;

   nir_foreach_instr (instr, nir_start_block(impl)) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_ubo ||
          intr->def.bit_size != 32 || !nir_src_is_const(intr->src[0]) ||
          !nir_src_is_const(intr->src[1]) ||
          (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT)) ||
          nir_src_as_uint(intr->src[1]) % sizeof(uint32_t))
         continue;

      uint32_t packed_desc = nir_src_comp_as_uint(intr->src[0], 0);
      uint32_t elem = nir_src_comp_as_uint(intr->src[0], 1);
      unsigned desc_set;
      unsigned binding;
      pco_unpack_desc(packed_desc, &desc_set, &binding);
      if (desc_set >= ARRAY_SIZE(common->desc_sets) ||
          binding >= common->desc_sets[desc_set].binding_count ||
          !common->desc_sets[desc_set].bindings)
         continue;

      const pco_binding_data *binding_data =
         &common->desc_sets[desc_set].bindings[binding];
      if (!binding_data->can_preload_ubo || elem >= binding_data->descriptor_count)
         continue;

      uint32_t lo = nir_src_as_uint(intr->src[1]) / sizeof(uint32_t);
      uint32_t hi = lo + intr->def.num_components;
      unsigned u;
      for (u = 0; u < num_ubos; ++u) {
         if (ubos[u].packed_desc == packed_desc && ubos[u].elem == elem)
            break;
      }

      if (u == num_ubos) {
         if (num_ubos == ARRAY_SIZE(ubos))
            continue;

         ubos[num_ubos].packed_desc = packed_desc;
         ubos[num_ubos].elem = elem;
         ubos[num_ubos].lo = lo;
         ubos[num_ubos].hi = hi;
         ++num_ubos;
      } else {
         ubos[u].lo = MIN2(ubos[u].lo, lo);
         ubos[u].hi = MAX2(ubos[u].hi, hi);
      }
   }

   unsigned total = 0;
   for (unsigned u = 0;
        u < num_ubos && common->num_ubo_preloads < PCO_MAX_UBO_PRELOADS;
        ++u) {
      /* Align the source down to 16 bytes without extending the end. */
      unsigned lo = ubos[u].lo & ~3U;
      unsigned count = ubos[u].hi - lo;
      if (count > PCO_UBO_PRELOAD_MAX_DWORDS ||
          count > PCO_UBO_PRELOAD_TOTAL_DWORDS - total)
         continue;

      unsigned desc_set;
      unsigned binding;
      pco_unpack_desc(ubos[u].packed_desc, &desc_set, &binding);
      common->ubo_preloads[common->num_ubo_preloads++] = (pco_ubo_preload){
         .desc_set = desc_set,
         .binding = binding,
         .elem = ubos[u].elem,
         .offset = lo,
         .count = count,
      };
      total += count;
   }
}

struct literal_color_bounds {
   float lo, hi;
};

static nir_scalar color_input(const nir_alu_instr *alu, unsigned src,
                             unsigned component)
{
   return nir_scalar_resolved(alu->src[src].src.ssa,
                              alu->src[src].swizzle[component]);
}

static bool get_literal_color_bounds(nir_scalar scalar, unsigned depth,
                                     struct literal_color_bounds *bounds)
{
   if (!depth || scalar.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(scalar)) {
      float value = nir_scalar_as_float(scalar);
      if (signbit(value) || (value != 0.0f && !isnormal(value)))
         return false;
      *bounds = (struct literal_color_bounds){ value, value };
      return true;
   }
   if (!nir_scalar_is_alu(scalar))
      return false;
   const nir_alu_instr *alu = nir_scalar_as_alu(scalar);
   if (alu->fp_math_ctrl & ~nir_fp_preserve_inf)
      return false;

   struct literal_color_bounds a, b, c;
   switch (alu->op) {
   case nir_op_bcsel:
      if (!get_literal_color_bounds(color_input(alu, 1, scalar.comp), depth - 1, &a) ||
          !get_literal_color_bounds(color_input(alu, 2, scalar.comp), depth - 1, &b))
         return false;
      *bounds = (struct literal_color_bounds){ MIN2(a.lo, b.lo), MAX2(a.hi, b.hi) };
      return true;
   case nir_op_ffma:
      if (!get_literal_color_bounds(color_input(alu, 0, scalar.comp), depth - 1, &a) ||
          !get_literal_color_bounds(color_input(alu, 1, scalar.comp), depth - 1, &b) ||
          !get_literal_color_bounds(color_input(alu, 2, scalar.comp), depth - 1, &c))
         return false;
      /* A positive normal addend keeps every result away from denormals.
       * The remaining operands are finite, and all three are nonnegative.
       */
      if (c.lo <= 0.0f)
         return false;
      *bounds = (struct literal_color_bounds){
         fmaf(a.lo, b.lo, c.lo), fmaf(a.hi, b.hi, c.hi),
      };
      return isfinite(bounds->hi);
   default:
      return false;
   }
}

/* Collapse equal literal arms and remove saturation only when every possible
 * source is already an ordinary nonnegative F32 value no greater than one.
 */
static bool simplify_literal_color(nir_builder *b, nir_alu_instr *alu,
                                   UNUSED void *data)
{
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;
   nir_scalar source;
   if (alu->op == nir_op_bcsel) {
      source = color_input(alu, 1, 0);
      nir_scalar other = color_input(alu, 2, 0);
      if (!nir_scalar_is_const(source) || !nir_scalar_is_const(other) ||
          nir_scalar_as_uint(source) != nir_scalar_as_uint(other))
         return false;
   } else if (alu->op == nir_op_fsat) {
      struct literal_color_bounds bounds;
      source = color_input(alu, 0, 0);
      if (!get_literal_color_bounds(source, 6, &bounds) || bounds.hi > 1.0f)
         return false;
   } else {
      return false;
   }
   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_channel(b, source.def, source.comp));
   return true;
}

static bool feeds_texture_coordinate(nir_def *def, unsigned depth)
{
   nir_foreach_use (use, def) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *instr = nir_src_parent_instr(use);
      if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         for (unsigned i = 0; i < tex->num_srcs; ++i)
            if (&tex->src[i].src == use && tex->src[i].src_type == nir_tex_src_coord)
               return true;
      } else if (depth && instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (nir_op_is_vec_or_mov(alu->op) && feeds_texture_coordinate(&alu->def, depth - 1))
            return true;
      }
   }
   return false;
}

static bool constant_ubo_dereference(nir_deref_instr *deref)
{
   if (!nir_deref_mode_is(deref, nir_var_mem_ubo))
      return false;
   for (;;) {
      if (deref->deref_type == nir_deref_type_var)
         return true;
      if (nir_deref_instr_is_arr(deref) && !nir_src_is_const(deref->arr.index))
         return false;
      nir_deref_instr *parent = nir_deref_instr_parent(deref);
      if (parent) {
         deref = parent;
         continue;
      }

      if (deref->deref_type != nir_deref_type_cast ||
          !nir_src_is_intrinsic(deref->parent))
         return false;
      const nir_intrinsic_instr *desc = nir_src_as_intrinsic(deref->parent);
      if (desc->intrinsic != nir_intrinsic_load_vulkan_descriptor ||
          !nir_src_is_intrinsic(desc->src[0]))
         return false;
      const nir_intrinsic_instr *index = nir_src_as_intrinsic(desc->src[0]);
      return index->intrinsic == nir_intrinsic_vulkan_resource_index &&
             nir_src_is_const(index->src[0]);
   }
}

static bool uniform_coordinate_scale(nir_scalar value)
{
   if (!nir_scalar_is_alu(value) || nir_scalar_alu_op(value) != nir_op_fmul)
      return false;
   const nir_alu_instr *mul = nir_scalar_as_alu(value);
   nir_scalar constant = color_input(mul, 0, value.comp);
   nir_scalar uniform = color_input(mul, 1, value.comp);
   if (!nir_scalar_is_const(constant)) {
      nir_scalar swap = constant;
      constant = uniform;
      uniform = swap;
   }
   if (!nir_scalar_is_const(constant) || !nir_scalar_is_intrinsic(uniform))
      return false;
   const uint32_t magnitude = nir_scalar_as_uint(constant) & 0x7fffffffU;
   if (magnitude <= 0x3f800000U || magnitude >= 0x7f800000U || (magnitude & 0x7fffffU))
      return false;
   const nir_intrinsic_instr *load = nir_def_as_intrinsic(uniform.def);
   if (load->intrinsic == nir_intrinsic_load_deref) {
      nir_deref_instr *deref = nir_src_as_deref(load->src[0]);
      return constant_ubo_dereference(deref) &&
             !(nir_intrinsic_access(load) & (ACCESS_VOLATILE | ACCESS_COHERENT));
   }
   return load->intrinsic == nir_intrinsic_load_ubo &&
          nir_src_is_const(load->src[0]) && nir_src_is_const(load->src[1]) &&
          !(nir_intrinsic_access(load) & (ACCESS_VOLATILE | ACCESS_COHERENT));
}

/* Keep a separately specified uniform scale visible to the backend. An
 * explicit fused operation never matches this add of an existing multiply.
 */
static bool preserve_uniform_coordinate_scale(UNUSED nir_builder *b,
                                               nir_alu_instr *alu,
                                               UNUSED void *data)
{
   if (alu->op != nir_op_fadd || alu->def.bit_size != 32 ||
       nir_alu_instr_no_contract(alu))
      return false;
   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      if ((uniform_coordinate_scale(color_input(alu, 0, c)) ||
           uniform_coordinate_scale(color_input(alu, 1, c))) &&
          feeds_texture_coordinate(&alu->def, 3)) {
         alu->fp_math_ctrl |= nir_fp_no_contract | nir_fp_no_transform;
         return true;
      }
   }
   return false;
}

/* Try a pressure-aware order for long straight-line fragment expressions.
 * Limit this to a single color store with read-only inputs. Backend operations
 * with hidden state or side effects need their own scheduler dependencies.
 */
static bool can_schedule_fragment_expression(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!exec_list_is_singular(&impl->body))
      return false;

   unsigned arithmetic = 0, outputs = 0;
   nir_foreach_instr(instr, nir_start_block(impl)) {
      switch (instr->type) {
      case nir_instr_type_alu:
         ++arithmetic;
         continue;
      case nir_instr_type_undef:
      case nir_instr_type_load_const:
         continue;
      case nir_instr_type_intrinsic:
         break;
      default:
         return false;
      }
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_store_output:
         ++outputs;
         break;
      case nir_intrinsic_decl_reg:
      case nir_intrinsic_load_reg:
      case nir_intrinsic_store_reg:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_pack_pco:
      case nir_intrinsic_smp_pco:
         break;
      default:
         return false;
      }
   }
   return arithmetic >= 48 && outputs == 1;
}

static void finish_nir_order(nir_shader *nir)
{
   if (!nir->info.internal || (nir->info.stage == MESA_SHADER_COMPUTE && nir->scratch_size)) {
      nir_shader_instructions_pass(nir,
                                   remat_load_const,
                                   nir_metadata_none,
                                   NULL);
   }

   /* Re-index everything. */
   nir_foreach_function_with_impl (_, impl, nir) {
      nir_index_blocks(impl);
      nir_index_instrs(impl);
      nir_index_ssa_defs(impl);
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

static bool is_hoistable_bcsel_unary(nir_op op)
{
   switch (op) {
   case nir_op_ffract:
   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fabs:
   case nir_op_fneg:
   case nir_op_fsat:
   case nir_op_fsqrt:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fexp2:
   case nir_op_flog2:
      return true;
   default:
      return false;
   }
}

/* Hoist matching single-use pure FP32 unary ops out of bcsel(c, op(a), op(b))
 * into op(bcsel(c, a, b)), and align single-use float compares cmp(x, C) with
 * an exact positive power-of-2 scaled arm fmul(x, 2^e) -> cmp(arm, C * 2^e).
 * Both transformations are bit-exact for all IEEE-754 float32 values. */
static bool simplify_bcsel_unary_and_pow2_cmp(nir_builder *b, nir_alu_instr *alu, void *unused)
{
   if (alu->op != nir_op_bcsel || alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   nir_scalar s_cond = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   nir_scalar s_t = nir_scalar_chase_movs(nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
   nir_scalar s_f = nir_scalar_chase_movs(nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[0]));

   /* Case 1: bcsel(c, op(a), op(b)) -> op(bcsel(c, a, b)). */
   if (nir_scalar_is_alu(s_t) && nir_scalar_is_alu(s_f)) {
      nir_alu_instr *ut = nir_scalar_as_alu(s_t);
      nir_alu_instr *uf = nir_scalar_as_alu(s_f);
      if (ut != uf && ut->op == uf->op && is_hoistable_bcsel_unary(ut->op) &&
          ut->def.num_components == 1 && uf->def.num_components == 1 &&
          ut->def.bit_size == 32 && uf->def.bit_size == 32 &&
          ut->fp_math_ctrl == uf->fp_math_ctrl &&
          ut->src[0].src.ssa->bit_size == 32 && uf->src[0].src.ssa->bit_size == 32 &&
          list_is_singular(&ut->def.uses) && list_is_singular(&uf->def.uses)) {
         nir_scalar at = nir_scalar_chase_alu_src(s_t, 0);
         nir_scalar af = nir_scalar_chase_alu_src(s_f, 0);
         b->cursor = nir_before_instr(&alu->instr);
         b->fp_math_ctrl = ut->fp_math_ctrl;
         nir_def *cond = nir_channel(b, s_cond.def, s_cond.comp);
         nir_def *inner = nir_bcsel(b, cond, nir_channel(b, at.def, at.comp),
                                    nir_channel(b, af.def, af.comp));
         nir_def *hoisted = nir_build_alu1(b, ut->op, inner);
         nir_def_replace(&alu->def, hoisted);
         return true;
      }
   }

   /* Case 2: align single-use cmp(x, C) with an exact positive power-of-2
    * scaled arm fmul(x, 2^e) so P0/P1 ALU + P2 TST/MOVC can fuse in PCO. */
   nir_scalar c_sc = nir_scalar_chase_movs(s_cond);
   if (!nir_scalar_is_alu(c_sc))
      return false;
   nir_alu_instr *cmp = nir_scalar_as_alu(c_sc);
   if ((cmp->op != nir_op_fge && cmp->op != nir_op_flt &&
        cmp->op != nir_op_feq && cmp->op != nir_op_fneu) ||
       cmp->def.num_components != 1 || !list_is_singular(&cmp->def.uses) ||
       cmp->instr.block != alu->instr.block)
      return false;

   nir_scalar c0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(c_sc, 0));
   nir_scalar c1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(c_sc, 1));
   if (c0.def->bit_size != 32 || c1.def->bit_size != 32)
      return false;

   unsigned const_idx = 2;
   if (nir_scalar_is_const(c1) && !nir_scalar_is_const(c0))
      const_idx = 1;
   else if (nir_scalar_is_const(c0) && !nir_scalar_is_const(c1))
      const_idx = 0;
   else
      return false;

   nir_scalar x = const_idx == 1 ? c0 : c1;
   nir_scalar c_lit = const_idx == 1 ? c1 : c0;
   uint32_t c_bits = nir_scalar_as_uint(c_lit);
   unsigned c_exp = (c_bits >> 23) & 0xffu;
   if (c_exp < 16u || c_exp > 238u)
      return false;

   nir_scalar arms[2] = { s_t, s_f };
   for (unsigned i = 0; i < 2; ++i) {
      if (!nir_scalar_is_alu(arms[i]))
         continue;
      nir_alu_instr *mul = nir_scalar_as_alu(arms[i]);
      if (mul->op != nir_op_fmul || mul->def.bit_size != 32 ||
          mul->def.num_components != 1 || mul->instr.block != alu->instr.block)
         continue;
      nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(arms[i], 0));
      nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(arms[i], 1));
      nir_scalar k_lit;
      if (nir_scalar_equal(m0, x) && nir_scalar_is_const(m1))
         k_lit = m1;
      else if (nir_scalar_equal(m1, x) && nir_scalar_is_const(m0))
         k_lit = m0;
      else
         continue;
      uint32_t k_bits = nir_scalar_as_uint(k_lit);
      unsigned k_exp = (k_bits >> 23) & 0xffu;
      /* Exact positive power of 2 in [2^-4, 2^4], excluding 1.0. */
      if ((k_bits & 0x807fffffu) != 0 || k_exp < 123u || k_exp > 131u || k_exp == 127u)
         continue;
      float scaled = nir_scalar_as_float(c_lit) * nir_scalar_as_float(k_lit);
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *scaled_def = nir_imm_float(b, scaled);
      nir_def *mul_def = &mul->def;
      nir_def *new_cmp = nir_build_alu2(b, cmp->op,
                                        const_idx == 1 ? mul_def : scaled_def,
                                        const_idx == 1 ? scaled_def : mul_def);
      nir_src_rewrite(&alu->src[0].src, new_cmp);
      alu->src[0].swizzle[0] = 0;
      return true;
   }
   return false;
}

/* A strict min/max with one finite literal can select that literal on
 * unordered inputs in the same comparison that chooses the extremum.
 * Do this after algebraic optimization so the ordered select reaches
 * instruction selection intact. */
static bool fold_ordered_float_bound(nir_builder *b, nir_alu_instr *alu, void *unused)
{
   if (alu->op != nir_op_bcsel || alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;
   nir_scalar select = nir_get_scalar(&alu->def, 0);
   nir_scalar unordered = nir_scalar_chase_alu_src(select, 0);
   nir_scalar literal = nir_scalar_chase_alu_src(select, 1);
   nir_scalar extremum = nir_scalar_chase_alu_src(select, 2);
   if (!nir_scalar_is_alu(unordered) || nir_scalar_alu_op(unordered) != nir_op_fneu ||
       !nir_scalar_is_const(literal) || !nir_scalar_is_alu(extremum))
      return false;
   nir_op op = nir_scalar_alu_op(extremum);
   if (op != nir_op_fmin && op != nir_op_fmax)
      return false;
   nir_scalar x = nir_scalar_chase_alu_src(unordered, 0);
   if (x.def->bit_size != 32 || !nir_scalar_equal(x, nir_scalar_chase_alu_src(unordered, 1)))
      return false;
   nir_scalar left = nir_scalar_chase_alu_src(extremum, 0);
   nir_scalar right = nir_scalar_chase_alu_src(extremum, 1);
   if (!nir_scalar_equal(x, left))
      SWAP(left, right);
   uint32_t bits = nir_scalar_as_uint(literal);
   if (!nir_scalar_equal(x, left) || !nir_scalar_is_const(right) ||
       nir_scalar_as_uint(right) != bits || (bits & 0x7f800000u) == 0x7f800000u)
      return false;
   /* A tie returns the literal. Keep the original sequence for subnormal
    * bounds and signed-zero ties which could require the other operand. */
   if (!(bits & 0x7f800000u) && (bits != (op == nir_op_fmin ? 0x80000000u : 0u)))
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *input = nir_channel(b, x.def, x.comp);
   nir_def *bound = nir_imm_int(b, bits);
   nir_def *use_input = op == nir_op_fmin ? nir_flt(b, input, bound) : nir_flt(b, bound, input);
   nir_def_replace(&alu->def, nir_bcsel(b, use_input, input, bound));
   return true;
}

void pco_schedule_fragment_alternative(nir_shader *nir)
{
   const nir_schedule_options schedule = { .threshold = 16 };
   NIR_PASS(_, nir, nir_schedule, &schedule);
   finish_nir_order(nir);
}

/* A scalar register snapshot at a branch can keep the register and its copy
 * live across the entire loop. Delay a read to its consumer only if the CFG
 * has a single path back to the original read and no store on that path. */
static bool can_delay_register_read(nir_intrinsic_instr *load, nir_instr *consumer)
{
   nir_intrinsic_instr *reg = nir_reg_get_decl(load->src[0].ssa);
   nir_block *block = consumer->block;
   for (unsigned depth = 0; depth < 8; depth++) {
      nir_foreach_reg_store(use, reg) {
         nir_instr *store = nir_src_parent_instr(use);
         if (store->block == block &&
             (block != consumer->block || store->index < consumer->index) &&
             (block != load->instr.block || store->index > load->instr.index))
            return false;
      }
      if (block == load->instr.block)
         return true;
      if (nir_block_num_preds(block) != 1)
         return false;
      block = *_nir_pred_iter_begin(block);
   }
   return false;
}

static bool delay_register_read(nir_builder *b, nir_intrinsic_instr *load, void *unused)
{
   if (load->intrinsic != nir_intrinsic_load_reg || load->def.num_components != 1)
      return false;
   bool changed = false;
   nir_foreach_use_safe(use, &load->def) {
      nir_instr *consumer = nir_src_parent_instr(use);
      if (consumer->block == load->instr.block || consumer->type == nir_instr_type_phi ||
          !can_delay_register_read(load, consumer))
         continue;
      b->cursor = nir_before_instr(consumer);
      nir_instr *copy = nir_instr_clone(b->shader, &load->instr);
      nir_builder_instr_insert(b, copy);
      nir_src_rewrite(use, &nir_instr_as_intrinsic(copy)->def);
      changed = true;
   }
   return changed;
}

/* nir_convert_from_ssa clusters loop-carried phi stores at the tail of the
 * loop body, keeping both the previous registers and new SSA values live
 * across the entire body. Move a scalar register store immediately after its
 * same-block producer when no other access to that register intervenes. */
static bool hoist_loop_register_stores(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      unsigned registers = 0;
      nir_foreach_reg_decl(reg, impl)
         registers++;
      if (registers < 32) {
         nir_no_progress(impl);
         continue;
      }
      bool impl_progress = false;
      nir_index_instrs(impl);
      nir_foreach_block(block, impl) {
         if (!block_in_loop(block))
            continue;
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
            if (store->intrinsic != nir_intrinsic_store_reg ||
                nir_intrinsic_base(store) != 0 ||
                nir_intrinsic_write_mask(store) != 1 ||
                store->num_components != 1)
               continue;
            nir_intrinsic_instr *reg = nir_reg_get_decl(store->src[1].ssa);
            if (nir_intrinsic_num_components(reg) != 1 ||
                nir_intrinsic_num_array_elems(reg) != 0)
               continue;
            nir_instr *def_instr = nir_def_instr(store->src[0].ssa);
            if (def_instr->block != block ||
                def_instr->type == nir_instr_type_phi ||
                def_instr->type == nir_instr_type_jump ||
                def_instr->type == nir_instr_type_tex ||
                def_instr->index >= instr->index ||
                nir_instr_next(def_instr) == instr)
               continue;
            if (def_instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(def_instr)->intrinsic == nir_intrinsic_decl_reg)
               continue;
            bool ok = true;
            unsigned stores_in_block = 0;
            nir_foreach_use(use, &reg->def) {
               nir_instr *u = nir_src_parent_instr(use);
               if (u->type != nir_instr_type_intrinsic) {
                  ok = false;
                  break;
               }
               nir_intrinsic_instr *ui = nir_instr_as_intrinsic(u);
               if (ui->intrinsic != nir_intrinsic_load_reg &&
                   ui->intrinsic != nir_intrinsic_store_reg) {
                  ok = false;
                  break;
               }
               if (u->block != block)
                  continue;
               if (ui->intrinsic == nir_intrinsic_store_reg && ++stores_in_block > 1) {
                  ok = false;
                  break;
               }
               if (u != instr && u->index > def_instr->index && u->index < instr->index) {
                  ok = false;
                  break;
               }
            }
            if (!ok)
               continue;
            if (nir_instr_move(nir_after_instr(def_instr), instr))
               impl_progress = true;
         }
      }
      nir_progress(impl_progress, impl, nir_metadata_control_flow);
      progress |= impl_progress;
   }
   return progress;
}

static bool alu_default_fp(const nir_alu_instr *alu)
{
   return !(alu->fp_math_ctrl & ~nir_fp_preserve_inf);
}

static bool fsat_default_fp(const nir_alu_instr *alu)
{
   return !(alu->fp_math_ctrl & ~(nir_fp_preserve_inf | nir_fp_preserve_nan));
}

static bool extract_const_mul_scalar(nir_scalar s, float *k_out, nir_scalar *y_out)
{
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul)
      return false;
   const nir_alu_instr *mul = nir_instr_as_alu(nir_def_instr(s.def));
   if (!alu_default_fp(mul))
      return false;
   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);
   if (nir_scalar_is_const(a)) {
      *k_out = nir_scalar_as_float(a);
      *y_out = b;
      return true;
   }
   if (nir_scalar_is_const(b)) {
      *k_out = nir_scalar_as_float(b);
      *y_out = a;
      return true;
   }
   return false;
}

/* Strip post-PFO fsat(fexp2(nonpos)) -> fexp2(nonpos) under default FP math,
 * since exp2(y) is mathematically in (0, 1] whenever y <= 0 (e.g. -c * x^2). */
static bool pco_scalar_is_nonpos_exp2_arg(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      float v = nir_scalar_as_float(s);
      return !isnan(v) && v <= 0.0f;
   }
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if (!alu_default_fp(alu))
      return false;
   if (alu->op == nir_op_fneg) {
      nir_scalar x = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (!nir_scalar_is_alu(x) || x.def->bit_size != 32)
         return false;
      const nir_alu_instr *xalu = nir_instr_as_alu(nir_def_instr(x.def));
      if (!alu_default_fp(xalu))
         return false;
      if (xalu->op == nir_op_fmul) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 1));
         if (nir_scalar_equal(a, b))
            return true;
         for (unsigned side = 0; side < 2; ++side) {
            nir_scalar m = side ? b : a;
            nir_scalar o = side ? a : b;
            float k = 0.0f;
            nir_scalar y;
            if (extract_const_mul_scalar(m, &k, &y) && isfinite(k) && k >= 0.0f &&
                nir_scalar_equal(y, o))
               return true;
         }
      }
      return false;
   }
   if (alu->op == nir_op_fmul) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      for (unsigned side = 0; side < 2; ++side) {
         nir_scalar m = side ? b : a;
         nir_scalar o = side ? a : b;
         float k = 0.0f;
         nir_scalar y;
         if (extract_const_mul_scalar(m, &k, &y) && isfinite(k) && k <= 0.0f &&
             nir_scalar_equal(y, o))
            return true;
      }
   }
   return false;
}

static bool strip_redundant_exp2_fsat(nir_builder *b,
                                      nir_alu_instr *alu,
                                      UNUSED void *data)
{
   if (alu->op != nir_op_fsat || alu->def.bit_size != 32 ||
       alu->def.num_components != 1 || !fsat_default_fp(alu))
      return false;
   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
   if (!nir_scalar_is_alu(s0) || nir_scalar_alu_op(s0) != nir_op_fexp2)
      return false;
   if (!pco_scalar_is_nonpos_exp2_arg(nir_scalar_chase_alu_src(s0, 0)))
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_channel(b, s0.def, s0.comp));
   return true;
}

/* Match 1.0 - a (fadd(1.0, fneg(a)) or fsub(1.0, a)). */
static bool match_one_minus_scalar(nir_scalar s, nir_scalar *a_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32 || s.def->num_components != 1)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
   if ((alu->op != nir_op_fsub && alu->op != nir_op_fadd) || !alu_default_fp(alu))
      return false;
   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   if (alu->op == nir_op_fsub && nir_scalar_is_const(s0) && nir_scalar_as_float(s0) == 1.0f) {
      *a_out = s1;
      return true;
   }
   if (alu->op == nir_op_fadd) {
      for (unsigned side = 0; side < 2; ++side) {
         nir_scalar c = side ? s1 : s0;
         nir_scalar t = side ? s0 : s1;
         if (nir_scalar_is_const(c) && nir_scalar_as_float(c) == 1.0f &&
             nir_scalar_is_alu(t) && nir_scalar_alu_op(t) == nir_op_fneg) {
            *a_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(t, 0));
            return true;
         }
      }
   }
   return false;
}

/* Simplify src*a + dst*(1-a) -> fmad(a, src - dst, dst) for bounded UNORM8
 * f16_unorm8 blending, eliminating the (1-a) scalar op and one blend IG. */
static bool simplify_src_alpha_blend_fmad(nir_builder *b,
                                          nir_alu_instr *alu,
                                          UNUSED void *data)
{
   if (alu->def.bit_size != 32 || alu->def.num_components != 1 || !alu_default_fp(alu))
      return false;
   nir_scalar src, dst, a;
   bool matched = false;
   if (alu->op == nir_op_ffma) {
      nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0));
      nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1));
      nir_scalar add = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 2));
      if (!nir_scalar_is_alu(add) || nir_scalar_alu_op(add) != nir_op_fmul ||
          !alu_default_fp(nir_instr_as_alu(nir_def_instr(add.def))))
         return false;
      nir_scalar k0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(add, 0));
      nir_scalar k1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(add, 1));
      /* Case 1: ffma(dst, 1-a, fmul(src, a)) */
      for (unsigned ms = 0; ms < 2 && !matched; ++ms) {
         nir_scalar om = ms ? m0 : m1;
         nir_scalar dv = ms ? m1 : m0;
         nir_scalar av;
         if (!match_one_minus_scalar(om, &av))
            continue;
         if (nir_scalar_equal(k0, av)) {
            src = k1; dst = dv; a = av; matched = true;
         } else if (nir_scalar_equal(k1, av)) {
            src = k0; dst = dv; a = av; matched = true;
         }
      }
      /* Case 2: ffma(src, a, fmul(dst, 1-a)) */
      for (unsigned ks = 0; ks < 2 && !matched; ++ks) {
         nir_scalar om = ks ? k0 : k1;
         nir_scalar dv = ks ? k1 : k0;
         nir_scalar av;
         if (!match_one_minus_scalar(om, &av))
            continue;
         if (nir_scalar_equal(m0, av)) {
            src = m1; dst = dv; a = av; matched = true;
         } else if (nir_scalar_equal(m1, av)) {
            src = m0; dst = dv; a = av; matched = true;
         }
      }
   }
   if (!matched)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *sd = nir_channel(b, src.def, src.comp);
   nir_def *dd = nir_channel(b, dst.def, dst.comp);
   nir_def *ad = nir_channel(b, a.def, a.comp);
   nir_def *diff = nir_fadd(b, sd, nir_fneg(b, dd));
   nir_def_replace(&alu->def, nir_ffma(b, ad, diff, dd));
   return true;
}

/* Distribute fsat((x + k1 * y) * rcp(k2 * y)) -> fsat((x * (1/k2)) * rcp(y) + (k1/k2))
 * for finite compile-time constants k1, k2 > 0 under default FP math. This removes
 * the serial k2*y multiply before frcp(y) and allows x*(1/k2) to issue in parallel
 * with y (e.g. fwidth derivatives in symmetric smoothstep(-c*fw, c*fw, d)). */
static bool distribute_scaled_rcp_fsat(nir_builder *b,
                                       nir_alu_instr *alu,
                                       UNUSED void *data)
{
   if (alu->op != nir_op_fsat || alu->def.bit_size != 32 ||
       alu->def.num_components != 1 || !fsat_default_fp(alu))
      return false;

   nir_scalar prod = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   if (!nir_scalar_is_alu(prod) || nir_scalar_alu_op(prod) != nir_op_fmul ||
       !alu_default_fp(nir_instr_as_alu(nir_def_instr(prod.def))))
      return false;

   for (unsigned side = 0; side < 2; ++side) {
      nir_scalar inv = nir_scalar_chase_alu_src(prod, side);
      nir_scalar num = nir_scalar_chase_alu_src(prod, 1 - side);
      if (!nir_scalar_is_alu(inv) || nir_scalar_alu_op(inv) != nir_op_frcp ||
          !alu_default_fp(nir_instr_as_alu(nir_def_instr(inv.def))))
         continue;
      if (!nir_scalar_is_alu(num) || !alu_default_fp(nir_instr_as_alu(nir_def_instr(num.def))))
         continue;

      nir_scalar den = nir_scalar_chase_alu_src(inv, 0);
      float k2 = 0.0f;
      nir_scalar y;
      if (!extract_const_mul_scalar(den, &k2, &y))
         continue;
      if (!isfinite(k2) || k2 < 1e-6f || k2 > 1e6f)
         continue;

      float k1 = 0.0f;
      nir_scalar x;
      bool matched = false;
      nir_op num_op = nir_scalar_alu_op(num);
      if (num_op == nir_op_ffma) {
         nir_scalar a = nir_scalar_chase_alu_src(num, 0);
         nir_scalar b_s = nir_scalar_chase_alu_src(num, 1);
         nir_scalar c = nir_scalar_chase_alu_src(num, 2);
         if (nir_scalar_is_const(a) && nir_scalar_equal(b_s, y)) {
            k1 = nir_scalar_as_float(a);
            x = c;
            matched = true;
         } else if (nir_scalar_is_const(b_s) && nir_scalar_equal(a, y)) {
            k1 = nir_scalar_as_float(b_s);
            x = c;
            matched = true;
         }
      } else if (num_op == nir_op_fadd) {
         for (unsigned ns = 0; ns < 2 && !matched; ++ns) {
            nir_scalar term = nir_scalar_chase_alu_src(num, ns);
            nir_scalar other = nir_scalar_chase_alu_src(num, 1 - ns);
            float tk = 0.0f;
            nir_scalar ty;
            if (nir_scalar_equal(term, y)) {
               k1 = 1.0f;
               x = other;
               matched = true;
            } else if (extract_const_mul_scalar(term, &tk, &ty) &&
                       nir_scalar_equal(ty, y)) {
               k1 = tk;
               x = other;
               matched = true;
            }
         }
      }
      if (!matched || !isfinite(k1) || fabsf(k1) > 1e6f)
         continue;

      float inv_k2 = 1.0f / k2;
      float ratio = k1 / k2;
      if (!isfinite(inv_k2) || !isfinite(ratio))
         continue;

      b->cursor = nir_before_instr(&alu->instr);
      nir_def *x_def = x.def->num_components == 1 ? x.def : nir_channel(b, x.def, x.comp);
      nir_def *y_def = y.def->num_components == 1 ? y.def : nir_channel(b, y.def, y.comp);
      nir_def *x_scaled = inv_k2 == 1.0f ? x_def : nir_fmul_imm(b, x_def, inv_k2);
      nir_def *rcp_y = nir_frcp(b, y_def);
      nir_def *res = nir_fsat(b, nir_ffma(b, x_scaled, rcp_y, nir_imm_float(b, ratio)));
      nir_instr_as_alu(nir_def_instr(res))->fp_math_ctrl = alu->fp_math_ctrl;
      nir_def_replace(&alu->def, res);
      return true;
   }
   return false;
}

/**
 * \brief Runs post-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
void pco_postprocess_nir_with_alternative(pco_ctx *ctx, nir_shader *nir,
                                          pco_data *data, nir_shader **alternative)
{
   if (alternative)
      *alternative = NULL;
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, pco_nir_sink_conditional_blend, &data->fs);
   nir_move_options move_options = nir_move_const_undef | nir_move_copies |
                                   nir_move_comparisons | nir_move_alu;
   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   bool progress;
   do {
      progress = false;

      NIR_PASS(_, nir, nir_opt_algebraic_late);
      NIR_PASS(_, nir, pco_nir_lower_algebraic_late);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
   } while (progress);

   pco_nir_opt(ctx, nir, false);

   bool lowered_int = false;
   NIR_PASS(lowered_int, nir, nir_lower_bit_size, pco_lower_alu_bit_size, NULL);
   if (lowered_int) {
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   NIR_PASS(_, nir, pco_hoist_loop_non_special_consts);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.internal &&
       !nir->info.float_controls_execution_mode && fegetround() == FE_TONEAREST) {
      bool changed = false;
      NIR_PASS(changed, nir, nir_shader_alu_pass, simplify_literal_color,
               nir_metadata_control_flow, NULL);
      NIR_PASS(changed, nir, nir_shader_alu_pass, strip_redundant_exp2_fsat,
               nir_metadata_control_flow, NULL);
      if (data->fs.f16_unorm8_outputs && nir->info.fs.uses_fbfetch_output)
         NIR_PASS(changed, nir, nir_shader_alu_pass, simplify_src_alpha_blend_fmad,
                  nir_metadata_control_flow, NULL);
      NIR_PASS(changed, nir, nir_shader_alu_pass, distribute_scaled_rcp_fsat,
               nir_metadata_control_flow, NULL);
      if (changed) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   if (alternative && data->common.native_texture_fetch &&
       !nir_is_denorm_preserve(nir->info.float_controls_execution_mode, 32))
      NIR_PASS(_, nir, pco_guard_unorm_color);

   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
   if ((nir->info.stage == MESA_SHADER_FRAGMENT ||
        nir->info.stage == MESA_SHADER_VERTEX) &&
       !nir->info.internal && !nir->info.float_controls_execution_mode) {
      bool bcsel_changed = false;
      NIR_PASS(bcsel_changed, nir, nir_shader_alu_pass,
               simplify_bcsel_unary_and_pow2_cmp, nir_metadata_control_flow, NULL);
      if (bcsel_changed) {
         NIR_PASS(_, nir, nir_shader_alu_pass,
                  simplify_bcsel_unary_and_pow2_cmp, nir_metadata_control_flow, NULL);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }
   if (nir->info.stage == MESA_SHADER_FRAGMENT && data->common.native_texture_fetch &&
       !nir_is_denorm_preserve(nir->info.float_controls_execution_mode, 32)) {
      NIR_PASS(_, nir, nir_shader_alu_pass, fold_ordered_float_bound,
               nir_metadata_control_flow, NULL);
   }

   /* Temporary: lower phi undefs to zero because at this stage we don't want to
    * lower *all* undefs to zero, but still want to avoid undefined behaviour...
    */
   nir_shader_lower_instructions(nir,
                                 is_phi_with_undefs,
                                 lower_phi_with_undefs,
                                 NULL);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      nir_function_impl *entry = nir_shader_get_entrypoint(nir);
      nir_metadata_require(entry, nir_metadata_loop_analysis, nir_var_all, 0);
      data->cs.work_estimate = estimate_cs_cf_list_work(&entry->body);
   }

   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_move_vec_src_uses_to_dest, false);
   NIR_PASS(_, nir, nir_opt_dce);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && data->common.native_texture_fetch) {
      nir_function_impl *entry = nir_shader_get_entrypoint(nir);
      unsigned registers = 0;
      nir_foreach_instr(instr, nir_start_block(entry)) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_decl_reg)
            registers++;
      }
      if (registers >= 64) {
         nir_index_instrs(entry);
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, delay_register_read,
                  nir_metadata_control_flow, NULL);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   NIR_PASS(_, nir, hoist_loop_register_stores);

   progress = false;
   NIR_PASS(progress, nir, nir_opt_rematerialize_compares);
   if (progress)
      NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_trivialize_registers);

   if (alternative && nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.internal &&
       data->common.native_texture_fetch && can_schedule_fragment_expression(nir))
      *alternative = nir_shader_clone(ralloc_parent(nir), nir);

   finish_nir_order(nir);

   gather_data(nir, data);
   gather_ubo_preloads(nir, &data->common);

   if (pco_should_print_nir(nir)) {
      puts("after pco_postprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}


void pco_postprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   pco_postprocess_nir_with_alternative(ctx, nir, data, NULL);
}
