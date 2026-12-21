/* SPDX-License-Identifier: MIT */

/*
 * Sm3Nir.h --
 *    D3D9 Shader Model 1.x/2.0/3.0 (via dxbc-spirv/sm3 -> SPIR-V -> NIR) and
 *    Fixed-Function Pipeline (FFP -> NIR) compiler for the native D3D9 UMD.
 *
 *    No Windows headers: usable from both the Windows ARM64 UMD and host tests.
 */

#ifndef SUNXI_D3D9_SM3_NIR_H
#define SUNXI_D3D9_SM3_NIR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nir_shader;
struct nir_shader_compiler_options;

/*
 * Legacy CBV bindings lowered from dxbc-spirv SM3 built-ins (space 0).
 * All structs use dxbc-spirv's natural 4-byte scalar alignment (ir.h).
 */
enum Sm3CbvSlot {
   SM3_CBV_FLOAT         = 0,  /* float[256][4] (VS) or float[224][4] (PS) */
   SM3_CBV_INT           = 1,  /* int32_t[16][4] */
   SM3_CBV_BOOL          = 2,  /* uint32_t[16] (4-byte stride) */
   SM3_CBV_ALPHA_TEST    = 3,  /* Sm3AlphaTestCbv */
   SM3_CBV_FOG           = 4,  /* Sm3FogCbv */
   SM3_CBV_CLIP_PLANES   = 5,  /* Sm3ClipPlanesCbv */
   SM3_CBV_POINT_ARGS    = 6,  /* Sm3PointArgsCbv */
   SM3_CBV_SAMPLER_STATE = 7,  /* Sm3SamplerStateEntry[16] (PS) or [4] (VS) */
   SM3_CBV_TEXTURE_STAGE = 8,  /* Sm3TextureStageEntry[8] */
   SM3_CBV_COUNT         = 9,
};

/* Varying locations matching dxbc_spv::sm3::IoMap::s_ffLocations (0..11). */
enum Sm3FfVaryingSlot {
   SM3_FF_LOC_NORMAL0   = 0,
   SM3_FF_LOC_TEXCOORD0 = 1,
   /* 1..8 = TEXCOORD0..7 */
   SM3_FF_LOC_COLOR0    = 9,
   SM3_FF_LOC_COLOR1    = 10,
   SM3_FF_LOC_FOG0      = 11,
   SM3_FF_LOC_COUNT     = 12,
};

/* Matches D3DDECLUSAGE / dxbc_spv::sm3::SemanticUsage. */
enum Sm3DeclUsage {
   SM3_USAGE_POSITION     = 0,
   SM3_USAGE_BLENDWEIGHT  = 1,
   SM3_USAGE_BLENDINDICES = 2,
   SM3_USAGE_NORMAL       = 3,
   SM3_USAGE_PSIZE        = 4,
   SM3_USAGE_TEXCOORD     = 5,
   SM3_USAGE_TANGENT      = 6,
   SM3_USAGE_BINORMAL     = 7,
   SM3_USAGE_TESSFACTOR   = 8,
   SM3_USAGE_POSITIONT    = 9,
   SM3_USAGE_COLOR        = 10,
   SM3_USAGE_FOG          = 11,
   SM3_USAGE_DEPTH        = 12,
   SM3_USAGE_SAMPLE       = 13,
};

/* Matches ir::makeLegacyAlphaTestType() -> 12 bytes */
struct Sm3AlphaTestCbv {
   uint32_t compare_op;   /* 0=Never,1=Less,2=Equal,3=LE,4=Greater,5=NE,6=GE,7=Always */
   uint32_t precision;    /* 0 = 8-bit integer precision; >8 = float precision */
   uint32_t alpha_ref;    /* 0..255 */
};

/* Matches ir::makeLegacyFogType() -> 36 bytes */
struct Sm3FogCbv {
   uint32_t enable;
   uint32_t use_z;
   uint32_t mode;         /* 0=None(vertex), 1=Exp, 2=Exp2, 3=Linear */
   float    color[3];     /* RGB 0..1 */
   float    dist_scale;   /* 1.0f / (end - start) */
   float    dist_end;
   float    density;
};

/* Matches ir::makeLegacyClipPlaneType() -> 100 bytes */
struct Sm3ClipPlanesCbv {
   uint32_t count;
   float    plane[6][4];
};

/* Matches ir::makeLegacyPointArgsType() -> 16 bytes */
struct Sm3PointArgsCbv {
   uint32_t is_point_sprite;
   float    point_size;
   float    min_size;
   float    max_size;
};

/* Matches ir::makeLegacySamplerStateType() element -> 28 bytes */
struct Sm3SamplerStateEntry {
   uint32_t tex_type;     /* 0=2D, 1=3D, 2=Cube */
   uint32_t depth_cmp;
   uint32_t projection;
   uint32_t is_null;
   uint32_t gather;
   uint32_t dref_clamp;
   float    dref_scale;
};

/* Matches ir::makeLegacyTextureStageType() element -> 24 bytes */
struct Sm3TextureStageEntry {
   float bump_mat0[2];
   float bump_mat1[2];
   float scale;
   float offset;
};

struct Sm3VsInputElem {
   uint8_t location;      /* VERT_ATTRIB_GENERIC0 + location */
   uint8_t usage;         /* Sm3DeclUsage / D3DDECLUSAGE */
   uint8_t usage_index;
   uint8_t reserved;
};

struct Sm3ShaderMeta {
   bool                 is_ps;
   uint8_t              major;
   uint8_t              minor;
   uint8_t              reserved;
   uint32_t             used_cbv_mask;
   uint32_t             used_sampler_mask;
   uint32_t             const_f_bytes;   /* 0 = dynamic indexing (upload full table) */
   uint32_t             num_vs_inputs;
   struct Sm3VsInputElem vs_inputs[32];
};

/* Translate D3D9 SM 1.x / 2.0 / 3.0 bytecode to Gallium NIR. */
struct nir_shader *
sm3_nir_translate(const uint32_t *code, size_t code_bytes,
                  const struct nir_shader_compiler_options *options,
                  bool enable_clip_planes,
                  struct Sm3ShaderMeta *meta,
                  char *why, size_t why_size);

/* ======================================================================== */
/* Fixed-Function Pipeline (FFP) VS & PS                                    */
/* ======================================================================== */

#define SM3_FFP_MAX_LIGHTS 8
#define SM3_FFP_MAX_STAGES 8

/* Color material source (matches D3DMATERIALCOLORSOURCE: 0=MATERIAL, 1=COLOR1, 2=COLOR2) */
enum Sm3FfpColorSrc {
   SM3_FFP_MCS_MATERIAL = 0,
   SM3_FFP_MCS_COLOR1   = 1,
   SM3_FFP_MCS_COLOR2   = 2,
};

struct Sm3FfpVsKey {
   uint32_t transformed       : 1;  /* XYZRHW pre-transformed vertices */
   uint32_t has_normal        : 1;
   uint32_t has_diffuse       : 1;
   uint32_t has_specular      : 1;
   uint32_t lighting_enable   : 1;
   uint32_t specular_enable   : 1;
   uint32_t normalize_normals : 1;
   uint32_t local_viewer      : 1;
   uint32_t color_vertex      : 1;
   uint32_t diffuse_src       : 2;  /* Sm3FfpColorSrc */
   uint32_t specular_src      : 2;
   uint32_t ambient_src       : 2;
   uint32_t emissive_src      : 2;
   uint32_t fog_enable        : 1;
   uint32_t fog_mode          : 2;  /* 0=none, 1=exp, 2=exp2, 3=linear */
   uint32_t fog_range         : 1;
   uint32_t clip_plane_mask   : 6;
   uint32_t reserved0         : 5;

   uint8_t  texcoord_mask;          /* bit i = vertex decl has TEXCOORDi */
   uint8_t  active_lights_mask;     /* bit i = light i enabled */
   uint8_t  light_type[SM3_FFP_MAX_LIGHTS]; /* 1=POINT, 2=SPOT, 3=DIRECTIONAL */
   uint8_t  tex_transform[SM3_FFP_MAX_STAGES]; /* 0=disable, 1..4=count, bit7=projected */
   uint8_t  texgen[SM3_FFP_MAX_STAGES]; /* 0=passthru, 1=cameranormal, 2=camerapos, 3=reflection */
   uint8_t  texcoord_idx[SM3_FFP_MAX_STAGES]; /* which input TEXCOORDk feeds stage i */
};

struct Sm3FfpLightCbv {
   float diffuse[4];
   float specular[4];
   float ambient[4];
   float position[4];   /* eye-space xyz, range in w */
   float direction[4];  /* eye-space normalized xyz (toward light for dir, spot dir for spot), falloff in w */
   float atten[4];      /* att0, att1, att2, cos(theta/2) */
   float spot[4];       /* cos(phi/2), 1/(cos(theta/2)-cos(phi/2)), 0, 0 */
};

struct Sm3FfpVsCbv {
   float wvp[4][4];             /* row-major World*View*Proj */
   float wv[4][4];              /* row-major World*View */
   float wv_inv_t[4][4];        /* row-major inverse-transpose of upper 3x3 World*View */
   float viewport[4];           /* (2/vp_w, 2/vp_h, vp_x, vp_y) */
   float global_ambient[4];     /* RGBA */
   float mat_diffuse[4];
   float mat_ambient[4];
   float mat_specular[4];       /* rgb, power in w */
   float mat_emissive[4];
   float fog_params[4];         /* (end, 1/(end-start), density, 0) */
   float clip_planes[6][4];
   float tex_mat[SM3_FFP_MAX_STAGES][4][4];
   struct Sm3FfpLightCbv lights[SM3_FFP_MAX_LIGHTS];
};

/* Texture dimension bound at stage */
enum Sm3FfpTexDim {
   SM3_FFP_TEX_NONE = 0,
   SM3_FFP_TEX_2D   = 1,
   SM3_FFP_TEX_CUBE = 2,
   SM3_FFP_TEX_3D   = 3,
};

struct Sm3FfpPsStageKey {
   uint8_t color_op;    /* D3DTEXTUREOP (1=DISABLE .. 26=LERP) */
   uint8_t color_arg0;  /* D3DTA_* */
   uint8_t color_arg1;
   uint8_t color_arg2;
   uint8_t alpha_op;
   uint8_t alpha_arg0;
   uint8_t alpha_arg1;
   uint8_t alpha_arg2;
   uint8_t tex_dim;     /* Sm3FfpTexDim */
   uint8_t projected;   /* divide uv by w/z */
   uint8_t result_arg;  /* 0=CURRENT, 6=TEMP */
   uint8_t pad;
};

struct Sm3FfpPsKey {
   struct Sm3FfpPsStageKey stages[SM3_FFP_MAX_STAGES];
   uint8_t specular_enable;
   uint8_t alpha_test_enable;
   uint8_t alpha_func;      /* D3DCMPFUNC 1..8 */
   uint8_t fog_enable;
   uint8_t fog_table_mode;  /* 0=vertex fog, 1=exp, 2=exp2, 3=linear */
   uint8_t flat_shade;      /* D3DSHADE_FLAT */
   uint8_t pad[2];
};

struct Sm3FfpPsCbv {
   float texture_factor[4];
   float stage_const[SM3_FFP_MAX_STAGES][4];
   float fog_color[4];      /* rgb, 0 */
   float fog_params[4];     /* (end, 1/(end-start), density, alpha_ref_0_to_1) */
};

struct nir_shader *
sm3_build_ffp_vs_nir(const struct Sm3FfpVsKey *key,
                     const struct nir_shader_compiler_options *options,
                     struct Sm3ShaderMeta *meta);

struct nir_shader *
sm3_build_ffp_ps_nir(const struct Sm3FfpPsKey *key,
                     const struct nir_shader_compiler_options *options,
                     struct Sm3ShaderMeta *meta);

#ifdef __cplusplus
}
#endif

#endif /* SUNXI_D3D9_SM3_NIR_H */
