/* SPDX-License-Identifier: MIT */

/*
 * DxbcNir.h --
 *    The second way from DXBC to the NIR a Gallium driver takes:
 *    DXBC -> dxbc-spirv IR -> SPIR-V -> spirv_to_nir -> NIR in the shape that
 *    tgsi_to_nir() gives (I/O variables, one vec4 per register, load_ubo by
 *    constant buffer slot, texture/sampler indices of the TGSI path).
 *
 *    Plain C interface, no Windows types, so that it builds and runs on the
 *    host as well (see the host test of the frontend).
 */

#ifndef DXBC_NIR_H
#define DXBC_NIR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nir_shader;
struct nir_shader_compiler_options;
struct pipe_stream_output_info;

/* One entry of a DDI stage signature (D3D10DDIARG_SIGNATURE_ENTRY, or the
 * first three fields of D3D11_1DDIARG_SIGNATURE_ENTRY[2]). */
struct dxbc_nir_signature_entry {
   uint32_t system_value;   /* D3D10_SB_NAME */
   uint32_t reg;
   uint8_t mask;            /* xyzw in bits 0..3 */
};

struct dxbc_nir_input {
   /* DDI shader code: code[0] the version token, code[1] the length in
    * DWORDs (the contents of the SHDR / SHEX chunk). */
   const uint32_t *code;

   /* DDI signatures. have_signatures false: none were given, the container
    * gets no ISGN / OSGN and dxbc-spirv declares every register as float. */
   bool have_signatures;
   const struct dxbc_nir_signature_entry *inputs;
   unsigned num_inputs;
   const struct dxbc_nir_signature_entry *outputs;
   unsigned num_outputs;

   /* Texture unit pairing of the TGSI path (Shader_tex_slots): count 0 is
    * identity (unit n = t# n, sampled with s# n). */
   unsigned tex_slot_count;
   const unsigned char *tex_slot_view;
   const signed char *tex_slot_sampler;

   /* Stream output of a geometry shader, NULL if none. register_index of
    * every output is the D3D output register (o#), not a TGSI index. */
   const struct pipe_stream_output_info *stream_output;

   /* The screen's NIR options for the stage. */
   const struct nir_shader_compiler_options *options;

   /* Hull and domain shaders: the patch constant signature (the hull
    * shader's patch constant outputs, the domain shader's patch constant
    * inputs). Read when have_signatures is set. */
   const struct dxbc_nir_signature_entry *patch_constants;
   unsigned num_patch_constants;

   /* Shader model 5 resources: how many shader images and shader buffers
    * the driver has in the stage. 0: a shader that needs any fails. */
   unsigned max_images;
   unsigned max_ssbos;
   /* Compute shaders: the most threads per group the driver runs. */
   unsigned max_threads_per_group;

   /* Where the bindings the frontend has to make go, NULL: not wanted.
    * With tex_slot_count 0 the translation then also picks the texture
    * units itself, as Shader_tex_slots of the TGSI path would. */
   struct dxbc_nir_bindings *bindings;
};

#define DXBC_NIR_MAX_TEX_SLOTS 32
#define DXBC_NIR_MAX_SSBOS 16
enum { DXBC_NIR_CBV, DXBC_NIR_SRV, DXBC_NIR_UAV, DXBC_NIR_SAMPLER };

/*
 * What the frontend binds for a shader of this path, besides constant
 * buffers (cb# n is UBO n).
 *  - texture unit k: t# tex_view[k] sampled with s# tex_sampler[k] (-1: the
 *    unit only loads); tex_count 0: unit n is t# n with s# n (identity);
 *  - shader image n: the typed UAV u# n (bit n of images);
 *  - shader buffer k: raw or structured u# / t# ssbo_reg[k] (ssbo_srv[k]: a
 *    shader resource view t#, else an unordered access view u#).
 */
struct dxbc_nir_bindings {
   unsigned tex_count;
   unsigned char tex_view[DXBC_NIR_MAX_TEX_SLOTS];
   signed char tex_sampler[DXBC_NIR_MAX_TEX_SLOTS];
   uint32_t images;
   uint32_t uavs;              /* every u# the shader accesses */
   unsigned num_ssbos;
   unsigned char ssbo_reg[DXBC_NIR_MAX_SSBOS];
   bool ssbo_srv[DXBC_NIR_MAX_SSBOS];
   bool ssbo_counter[DXBC_NIR_MAX_SSBOS];
   /* Compute: a thread group larger than the driver runs, cut into
    * cs_split_factor groups along dimension cs_split_dim (0: not cut). The
    * dispatch multiplies that group count by the factor; the shader sees
    * the group and thread IDs of the thread group it was written for. */
   unsigned cs_split_dim;
   unsigned cs_split_factor;
   /* Compute: threads of a group as the shader was written. */
   unsigned cs_threads;
   /* DXIL: registers that the shader got under another number: those of
    * register spaces and those above what the driver numbers. */
   unsigned num_moved;
   struct dxbc_nir_moved {
      unsigned char kind;      /* DXBC_NIR_CBV.. */
      unsigned char slot;      /* the number used above */
      unsigned short count;
      uint32_t space;
      uint32_t reg;
   } moved[32];
};

/*
 * Translate a vertex, geometry, pixel, hull, domain or compute shader.
 * Returns NULL and a one-line reason in why if the shader uses something
 * this path does not handle (the caller then takes the TGSI path, or, for
 * the shader model 5 stages, which have no TGSI path, fails the creation).
 *
 * Tessellation: the hull shader keeps what dxbc-spirv puts on it (output
 * control points, domain, partitioning, winding, point mode in
 * nir->info.tess, winding in SPIR-V's sense); the domain shader gets them
 * from dxbc_nir_merge_tess_info() once the pair is known.
 */
struct nir_shader *
dxbc_nir_translate(const struct dxbc_nir_input *in, char *why, size_t why_size);

struct nir_shader *
dxil_nir_translate(const struct dxbc_nir_input *in, uint32_t code_bytes,
                   char *why, size_t why_size);

/*
 * Copy the tessellator state of a hull shader (tcs) into a domain shader
 * (tes), where a Gallium driver reads it: domain if the domain shader has
 * none, partitioning, point mode, output control points and the winding.
 * dxbc-spirv states the winding for a domain whose origin is the upper left
 * corner (Vulkan's default, as D3D's), Gallium's origin is the lower left:
 * the winding flips.
 */
void
dxbc_nir_merge_tess_info(struct nir_shader *tes, const struct nir_shader *tcs);

/*
 * Describe stream output (register_index: D3D output registers) on the NIR of
 * a vertex shader translated without it. position_reg: the register of
 * SV_Position, -1: none.
 */
bool
dxbc_nir_set_stream_output(struct nir_shader *nir, const struct pipe_stream_output_info *so,
                           int position_reg, char *why, size_t why_size);

/*
 * Make a pixel shader for A8_UNORM render targets (bit mask) that are stored
 * as R8_UNORM: such an output gets its alpha in every channel.
 */
bool
dxbc_nir_alpha_to_red(struct nir_shader *nir, unsigned targets);

/*
 * Whether the DXBC -> SPIR-V path is selected for this process: environment
 * variable SUNXI_DXBC=spirv, or (Windows) the file
 * C:\ProgramData\sunxi\dxbcspirv. Read once.
 */
bool
dxbc_nir_enabled(void);

#ifdef __cplusplus
}
#endif

#endif /* DXBC_NIR_H */
