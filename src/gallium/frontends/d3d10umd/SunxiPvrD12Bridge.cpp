/* SPDX-License-Identifier: MIT */
/*
 * SunxiPvrD12Bridge.cpp - What sunxi_gpu_d3d12.dll runs its command lists on:
 * shader translation (DXBC / DXIL -> NIR -> the GPU's code), draws,
 * dispatches, clears, copies and queries on the PowerVR Gallium context. See
 * sunxi_pvr_d12_bridge.h for the memory model.
 */
#include "DxbcNir.h"
#include "Format.h"
#include "OutputMerger.h"
#include "sunxi_bc_emul.h"
#include "sunxi_dxva_h264.h"
#include "sunxi_dxva_hevc.h"

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
#include "util/box.h"
#include "util/mesa-blake3.h"
#include "util/u_inlines.h"
#include "util/u_sampler.h"
#include "util/u_upload_mgr.h"
#include "util/u_memory.h"
#include "util/format/u_format.h"
#include "util/sunxi_trace.h"

#include <windows.h>
#include <cstdio>
#include <cstring>
#include <list>
#include <map>
#include <new>
#include <unordered_set>
#include <vector>

#include "../../../../../drivers/sunxi_gpu/umd/d3d12/sunxi_pvr_d12_bridge.h"

extern "C" struct pipe_screen *d3d10_create_screen(void);
extern "C" bool pvr_native_owns_screen(const struct pipe_screen *screen);
extern "C" bool pvr_native_share_export(struct pipe_context *ctx, struct pipe_resource *resource, uint64_t token);
extern "C" bool pvr_native_share_present(struct pipe_context *ctx, struct pipe_resource *resource);
extern "C" bool pvr_native_share_flush(struct pipe_context *ctx, struct pipe_resource *resource, uint64_t token, uint64_t *seq);
extern "C" struct pipe_resource *pvr_native_share_import(struct pipe_screen *screen,
                                                         const struct pipe_resource *templ,
                                                         uint64_t token, unsigned stride);
extern "C" void pco_disk_cache_control(uint32_t flags);
extern "C" void pco_disk_cache_get_stats(uint64_t *hits, uint64_t *misses, uint64_t *disk_hits);
extern "C" bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle, uint64_t *size,
                                            unsigned *stride);
extern "C" void *pvr_native_os_bo_map(uint32_t handle);
extern "C" void pvr_native_os_sync_map(void *addr);
extern "C" int pvr_native_os_munmap(void *addr, size_t length);
extern "C" bool pvr_native_clear_rect(struct pipe_context *ctx, struct pipe_resource *resource, unsigned level, unsigned layer,
                                      unsigned view_format, const union pipe_color_union *color,
                                      unsigned x, unsigned y, unsigned width, unsigned height);

#define SUNXI_D12_RESOURCE_FLAG_ENGINE (PIPE_RESOURCE_FLAG_DRV_PRIV << 2)

namespace {

constexpr size_t kCsoCacheSlots = 64;

/* A DEFAULT heap allocation that is used as buffers. */
struct D12Buffer {
   uint8_t *base;
   uint64_t bytes;
   struct pipe_resource *res;
   bool gpu_newer;           /* than the CPU shadow */
   bool cpu_newer;
};

struct D12ViewKey {
   uint32_t format, dim, first_mip, num_mips, first_layer, num_layers, swizzle;
};

struct D12Texture {
   SunxiD12Tex id;
   struct pipe_resource *res;
   enum pipe_format source;  /* of the CPU shadow: block compressed formats are kept decoded */
   bool gpu_newer;
   bool cpu_newer;
   bool imported;
   uint64_t share_token;
   std::vector<std::pair<D12ViewKey, struct pipe_sampler_view *>> views;
};

/* What a draw used of an upload heap. Small ranges are streamed; large ones have a
 * buffer of their own that gets the pages that changed. */
struct D12Range {
   struct pipe_resource *res;
   unsigned offset;
};
struct D12Mirror {
   struct pipe_resource *res;
   std::vector<uint8_t> shadow;
   uint64_t execution;       /* the last one that looked at the memory */
   bool gpu_wrote;
};
constexpr uint64_t kStreamBytes = 65536;
constexpr uint64_t kMirrorLife = 256;   /* executions without use */

typedef std::pair<const uint8_t *, uint64_t> D12RangeKey;

template <typename KeyT>
struct PvrCsoCacheEntry {
   bool valid;
   KeyT key;
   void *cso;
};

struct PvrVelemKey {
   unsigned count;
   struct pipe_vertex_element elems[SUNXI_D12_MAX_ELEMS];
};

struct PvrD12Ctx {
   CRITICAL_SECTION lock;
   struct pipe_screen *screen;
   struct pipe_context *pipe;
   void *empty_fs;
   void *sampler_linear;
   struct pipe_resource *zero;                     /* 64 KiB for null descriptors */
   struct pipe_sampler_view *null_views[8];        /* SUNXI_D12_TEX_DIM_*, 7: buffer */
   uint64_t execution;
   uint64_t inline_serial;
   bool shader_writes;                             /* since the last barrier */
   std::map<uint8_t *, D12Buffer> buffers;
   std::list<D12Texture> textures;
   std::unordered_set<void *> cpu_written;         /* textures without an image yet */
   std::map<D12RangeKey, D12Range> ranges;
   std::map<D12RangeKey, D12Mirror> mirrors;
   std::vector<PvrCsoCacheEntry<struct pipe_rasterizer_state>> rast_cache;
   std::vector<PvrCsoCacheEntry<struct pipe_blend_state>> blend_cache;
   std::vector<PvrCsoCacheEntry<struct pipe_depth_stencil_alpha_state>> dsa_cache;
   std::vector<PvrCsoCacheEntry<struct pipe_sampler_state>> samp_cache;
   std::vector<PvrCsoCacheEntry<PvrVelemKey>> velem_cache;
   size_t rast_next, blend_next, dsa_next, samp_next, velem_next;
   struct pipe_framebuffer_state bound_fb;
   bool has_bound_fb;
   struct pipe_stream_output_target *so[SUNXI_D12_MAX_SO];
};

struct PvrD12TesVariant {
   uint32_t key;
   void *cso;
};

/* A pixel shader for dual source blending (kFsDualSource) or A8 targets (a bit each). */
struct PvrD12FsVariant {
   uint32_t key;
   void *cso;
};
static constexpr uint32_t kFsDualSource = 0x100;

struct PvrD12Shader {
   uint32_t stage;
   struct nir_shader *nir;
   void *cso;
   PvrD12FsVariant fs_variants[4];
   bool vertex_so;           /* "geometry shader" that is a vertex shader with stream output */
   bool no_raster;           /* streams only */
   int position_reg;         /* of a vertex shader; -1: none */
   unsigned units;           /* texture units in use */
   uint32_t cbvs;            /* constant buffers in use */
   uint32_t so_strides[SUNXI_D12_MAX_SO];
   struct dxbc_nir_bindings bindings;
   PvrD12TesVariant tes_variants[4];
};

/* A state object for key, from the cache or made by create. */
template <typename KeyT, typename CreateT, typename DeleteT>
static void *CachedCso(std::vector<PvrCsoCacheEntry<KeyT>> &cache, size_t &next, const KeyT &key,
                       CreateT create, DeleteT destroy)
{
   for (auto &e : cache)
      if (e.valid && !memcmp(&e.key, &key, sizeof key))
         return e.cso;
   if (cache.size() < kCsoCacheSlots) {
      cache.push_back({});
      next = cache.size() - 1;
   } else {
      next = (next + 1) % kCsoCacheSlots;
   }
   auto &e = cache[next];
   if (e.valid && e.cso)
      destroy(e.cso);
   e.key = key;
   e.cso = create(&e.key);
   e.valid = e.cso != NULL;
   return e.cso;
}

static bool IsDualSrcFactor(uint32_t b)
{
   return b >= 16u && b <= 19u;
}

static bool IsDualSrcBlend(const SunxiD12DrawDesc *desc)
{
   const SunxiPvrD12RtBlendDesc &b = desc->rt_blends[0];
   return !desc->logic_op_enable && b.blend_enable &&
          (IsDualSrcFactor(b.src_blend) || IsDualSrcFactor(b.dst_blend) ||
           IsDualSrcFactor(b.src_blend_alpha) || IsDualSrcFactor(b.dst_blend_alpha));
}

static void MoveToDualSource(struct nir_shader *nir)
{
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location == FRAG_RESULT_DATA1) {
         var->data.location = FRAG_RESULT_DATA0;
         var->data.index = 1;
      }
   }
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_output) {
               nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
               if (sem.location == FRAG_RESULT_DATA1) {
                  sem.location = FRAG_RESULT_DATA0;
                  sem.dual_source_blend_index = 1;
                  nir_intrinsic_set_io_semantics(intr, sem);
               }
            }
         }
      }
   }
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

/* The pixel shader for a draw; key: kFsDualSource and the A8 targets, 0 for the plain one. */
static void *FsCso(struct pipe_context *pipe, PvrD12Shader *ps, uint32_t key)
{
   if (!key || !ps->nir)
      return ps->cso;
   PvrD12FsVariant *slot = NULL;
   for (auto &v : ps->fs_variants) {
      if (v.key == key)
         return v.cso;
      if (!v.key && !slot)
         slot = &v;
   }
   struct nir_shader *nir = nir_shader_clone(NULL, ps->nir);
   if (!nir)
      return ps->cso;
   if (key & kFsDualSource)
      MoveToDualSource(nir);
   if ((key & 0xff) && !dxbc_nir_alpha_to_red(nir, key & 0xff)) {
      ralloc_free(nir);
      return ps->cso;
   }
   struct pipe_shader_state st = {};
   st.type = PIPE_SHADER_IR_NIR;
   st.ir.nir = nir;
   void *cso = pipe->create_fs_state(pipe, &st);
   if (!cso)
      return ps->cso;
   if (!slot) {
      slot = &ps->fs_variants[0];
      pipe->bind_fs_state(pipe, NULL);
      pipe->delete_fs_state(pipe, slot->cso);
   }
   slot->key = key;
   slot->cso = cso;
   return cso;
}

static uint32_t D12TessKey(const struct nir_shader *hs)
{
   const struct shader_info *i = &hs->info;
   return 1u | ((uint32_t)i->tess._primitive_mode << 1) | ((uint32_t)i->tess.spacing << 4) |
          ((uint32_t)i->tess.ccw << 7) | ((uint32_t)i->tess.point_mode << 8) |
          ((uint32_t)i->tess.tcs_vertices_out << 9);
}

static void *GetOrCreateTesCso(struct pipe_context *pipe, PvrD12Shader *ds, const PvrD12Shader *hs)
{
   if (!pipe || !pipe->create_tes_state || !ds || !ds->nir || !hs || !hs->nir)
      return NULL;
   const uint32_t key = D12TessKey(hs->nir);
   unsigned slot = 0;
   for (unsigned i = 0; i < 4u; ++i) {
      if (ds->tes_variants[i].key == key && ds->tes_variants[i].cso)
         return ds->tes_variants[i].cso;
      if (!ds->tes_variants[i].key && ds->tes_variants[slot].key)
         slot = i;
   }
   if (ds->tes_variants[slot].cso) {
      pipe->bind_tes_state(pipe, NULL);
      pipe->delete_tes_state(pipe, ds->tes_variants[slot].cso);
      ds->tes_variants[slot].key = 0;
      ds->tes_variants[slot].cso = NULL;
   }
   struct nir_shader *nir = nir_shader_clone(NULL, ds->nir);
   if (!nir) return NULL;
   dxbc_nir_merge_tess_info(nir, hs->nir);
   struct pipe_shader_state state = {};
   state.type = PIPE_SHADER_IR_NIR;
   state.ir.nir = nir;
   void *cso = pipe->create_tes_state(pipe, &state);
   if (cso) {
      ds->tes_variants[slot].key = key;
      ds->tes_variants[slot].cso = cso;
   }
   return cso;
}

static enum mesa_prim TranslateTopology(uint32_t topo)
{
   if (topo >= 33u && topo <= 64u)
      return MESA_PRIM_PATCHES;
   switch (topo) {
   case 1: return MESA_PRIM_POINTS;
   case 2: return MESA_PRIM_LINES;
   case 3: return MESA_PRIM_LINE_STRIP;
   case 4: return MESA_PRIM_TRIANGLES;
   case 5: return MESA_PRIM_TRIANGLE_STRIP;
   case 10: return MESA_PRIM_LINES_ADJACENCY;
   case 11: return MESA_PRIM_LINE_STRIP_ADJACENCY;
   case 12: return MESA_PRIM_TRIANGLES_ADJACENCY;
   case 13: return MESA_PRIM_TRIANGLE_STRIP_ADJACENCY;
   default: return MESA_PRIM_TRIANGLES;
   }
}

static unsigned TranslateCompareFunc(uint32_t fn)
{
   switch (fn) {
   case 1: return PIPE_FUNC_NEVER;
   case 2: return PIPE_FUNC_LESS;
   case 3: return PIPE_FUNC_EQUAL;
   case 4: return PIPE_FUNC_LEQUAL;
   case 5: return PIPE_FUNC_GREATER;
   case 6: return PIPE_FUNC_NOTEQUAL;
   case 7: return PIPE_FUNC_GEQUAL;
   case 8: return PIPE_FUNC_ALWAYS;
   default: return PIPE_FUNC_LESS;
   }
}

static unsigned TranslateStencilOp(uint32_t op)
{
   switch (op) {
   case 1: return PIPE_STENCIL_OP_KEEP;
   case 2: return PIPE_STENCIL_OP_ZERO;
   case 3: return PIPE_STENCIL_OP_REPLACE;
   case 4: return PIPE_STENCIL_OP_INCR;
   case 5: return PIPE_STENCIL_OP_DECR;
   case 6: return PIPE_STENCIL_OP_INVERT;
   case 7: return PIPE_STENCIL_OP_INCR_WRAP;
   case 8: return PIPE_STENCIL_OP_DECR_WRAP;
   default: return PIPE_STENCIL_OP_KEEP;
   }
}

struct SubresLayout {
   uint64_t offset;
   uint32_t row_pitch;
   uint64_t slice_pitch;
   uint32_t w, h, d;
};

static SubresLayout CalcSubresLayout(uint32_t w0, uint32_t h0, uint32_t depthOrArr,
                                     uint32_t mipLevels, bool is3d, enum pipe_format fmt,
                                     uint32_t targetMip, uint32_t targetSlice)
{
   w0 = w0 ? w0 : 1u;
   h0 = h0 ? h0 : 1u;
   const uint32_t bw = util_format_get_blockwidth(fmt);
   const uint32_t bh = util_format_get_blockheight(fmt);
   const uint32_t bpb = util_format_get_blocksize(fmt) ? util_format_get_blocksize(fmt) : 4u;
   const uint32_t mips = mipLevels ? mipLevels : 1u;
   const uint32_t arr = is3d ? 1u : (depthOrArr ? depthOrArr : 1u);
   const uint32_t d0 = is3d ? (depthOrArr ? depthOrArr : 1u) : 1u;
   if (targetMip >= mips) targetMip = mips - 1u;
   if (targetSlice >= arr) targetSlice = arr - 1u;

   uint64_t off = 0ULL;
   for (uint32_t s = 0; s < arr; ++s) {
      for (uint32_t m = 0; m < mips; ++m) {
         const uint32_t mw = (w0 >> m) ? (w0 >> m) : 1u;
         const uint32_t mh = (h0 >> m) ? (h0 >> m) : 1u;
         const uint32_t md = is3d ? ((d0 >> m) ? (d0 >> m) : 1u) : 1u;
         const uint32_t nbw = (mw + bw - 1u) / bw;
         const uint32_t nbh = (mh + bh - 1u) / bh;
         const uint32_t rp = (nbw * bpb + 255u) & ~255u;
         const uint64_t sp = (uint64_t)rp * nbh;
         if (s == targetSlice && m == targetMip) {
            return { off, rp, sp, mw, mh, md };
         }
         off += sp * md;
      }
   }
   const uint32_t rp = (((w0 + bw - 1u) / bw) * bpb + 255u) & ~255u;
   return { 0ULL, rp, (uint64_t)rp * ((h0 + bh - 1u) / bh), w0, h0, d0 };
}

static unsigned TranslateBlendFactor(uint32_t b, bool alpha)
{
   switch (b) {
   case 1:  return PIPE_BLENDFACTOR_ZERO;
   case 2:  return PIPE_BLENDFACTOR_ONE;
   case 3:  return PIPE_BLENDFACTOR_SRC_COLOR;
   case 4:  return PIPE_BLENDFACTOR_INV_SRC_COLOR;
   case 5:  return PIPE_BLENDFACTOR_SRC_ALPHA;
   case 6:  return PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   case 7:  return PIPE_BLENDFACTOR_DST_ALPHA;
   case 8:  return PIPE_BLENDFACTOR_INV_DST_ALPHA;
   case 9:  return PIPE_BLENDFACTOR_DST_COLOR;
   case 10: return PIPE_BLENDFACTOR_INV_DST_COLOR;
   case 11: return PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE;
   case 14: return alpha ? PIPE_BLENDFACTOR_CONST_ALPHA : PIPE_BLENDFACTOR_CONST_COLOR;
   case 15: return alpha ? PIPE_BLENDFACTOR_INV_CONST_ALPHA : PIPE_BLENDFACTOR_INV_CONST_COLOR;
   case 16: return PIPE_BLENDFACTOR_SRC1_COLOR;
   case 17: return PIPE_BLENDFACTOR_INV_SRC1_COLOR;
   case 18: return PIPE_BLENDFACTOR_SRC1_ALPHA;
   case 19: return PIPE_BLENDFACTOR_INV_SRC1_ALPHA;
   default: return PIPE_BLENDFACTOR_ONE;
   }
}

static unsigned TranslateLogicOp(uint32_t op)
{
   switch (op) {
   case 0:  return PIPE_LOGICOP_CLEAR;
   case 1:  return PIPE_LOGICOP_SET;
   case 2:  return PIPE_LOGICOP_COPY;
   case 3:  return PIPE_LOGICOP_COPY_INVERTED;
   case 4:  return PIPE_LOGICOP_NOOP;
   case 5:  return PIPE_LOGICOP_INVERT;
   case 6:  return PIPE_LOGICOP_AND;
   case 7:  return PIPE_LOGICOP_NAND;
   case 8:  return PIPE_LOGICOP_OR;
   case 9:  return PIPE_LOGICOP_NOR;
   case 10: return PIPE_LOGICOP_XOR;
   case 11: return PIPE_LOGICOP_EQUIV;
   case 12: return PIPE_LOGICOP_AND_REVERSE;
   case 13: return PIPE_LOGICOP_AND_INVERTED;
   case 14: return PIPE_LOGICOP_OR_REVERSE;
   case 15: return PIPE_LOGICOP_OR_INVERTED;
   default: return PIPE_LOGICOP_COPY;
   }
}

static unsigned TranslateBlendOp(uint32_t op)
{
   switch (op) {
   case 1: return PIPE_BLEND_ADD;
   case 2: return PIPE_BLEND_SUBTRACT;
   case 3: return PIPE_BLEND_REVERSE_SUBTRACT;
   case 4: return PIPE_BLEND_MIN;
   case 5: return PIPE_BLEND_MAX;
   default: return PIPE_BLEND_ADD;
   }
}

static unsigned TranslateWrap(uint32_t m)
{
   switch (m) {
   case 1: return PIPE_TEX_WRAP_REPEAT;
   case 2: return PIPE_TEX_WRAP_MIRROR_REPEAT;
   case 3: return PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   case 4: return PIPE_TEX_WRAP_CLAMP_TO_BORDER;
   case 5: return PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE;
   default: return PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   }
}

static enum pipe_format TranslateDsvFormat(uint32_t dxgiFmt)
{
   switch (dxgiFmt) {
   case 40: /* DXGI_FORMAT_D32_FLOAT */
   case 39: /* DXGI_FORMAT_R32_TYPELESS */
      return PIPE_FORMAT_Z32_FLOAT;
   case 45: /* DXGI_FORMAT_D24_UNORM_S8_UINT */
   case 44: /* DXGI_FORMAT_R24G8_TYPELESS */
      return PIPE_FORMAT_Z24_UNORM_S8_UINT;
   case 55: /* DXGI_FORMAT_D16_UNORM */
   case 53: /* DXGI_FORMAT_R16_TYPELESS */
      return PIPE_FORMAT_Z16_UNORM;
   case 20: /* DXGI_FORMAT_D32_FLOAT_S8X24_UINT */
      return PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   default: {
      enum pipe_format f = FormatTranslate((DXGI_FORMAT)dxgiFmt, true);
      return (f != PIPE_FORMAT_NONE) ? f : PIPE_FORMAT_Z32_FLOAT;
   }
   }
}

/* lowest: the finest level that the view lets a sampler read. */
static void *GetOrCreateSamplerCso(PvrD12Ctx *c, const SunxiPvrD12SamplerBinding &sd, float lowest)
{
   struct pipe_sampler_state ps = {};
   ps.seamless_cube_map = 1;
   ps.wrap_s = TranslateWrap(sd.addr_u);
   ps.wrap_t = TranslateWrap(sd.addr_v);
   ps.wrap_r = TranslateWrap(sd.addr_w);
   const bool isAniso = (sd.filter & 0x40u) != 0u;
   const bool minLin = isAniso || ((sd.filter >> 4) & 0x3u) != 0u;
   const bool magLin = isAniso || ((sd.filter >> 2) & 0x3u) != 0u;
   const bool mipLin = isAniso || (sd.filter & 0x3u) != 0u;
   ps.min_img_filter = minLin ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
   ps.mag_img_filter = magLin ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
   ps.min_mip_filter = mipLin ? PIPE_TEX_MIPFILTER_LINEAR : PIPE_TEX_MIPFILTER_NEAREST;
   ps.max_anisotropy = (isAniso && sd.max_aniso > 1u) ? sd.max_aniso : 0u;
   const uint32_t reduction = (sd.filter >> 7) & 0x3u;
   if (reduction == 1u /* COMPARISON */) {
      ps.compare_mode = PIPE_TEX_COMPARE_R_TO_TEXTURE;
      ps.compare_func = TranslateCompareFunc(sd.compare_func ? sd.compare_func : 4u /* LESS_EQUAL */);
   }
   if (sd.has_lod_range) {
      ps.lod_bias = sd.mip_lod_bias;
      ps.min_lod = sd.min_lod;
      ps.max_lod = sd.max_lod;
   } else {
      ps.lod_bias = 0.0f;
      ps.min_lod = 0.0f;
      ps.max_lod = 3.402823466e+38f;
   }
   if (lowest > ps.min_lod) {
      ps.min_lod = lowest;
      ps.max_lod = MAX2(ps.max_lod, lowest);
   }
   for (int k = 0; k < 4; ++k) ps.border_color.f[k] = sd.border_color[k];
   struct pipe_context *pipe = c->pipe;
   return CachedCso(c->samp_cache, c->samp_next, ps,
      [pipe](const struct pipe_sampler_state *k) { return pipe->create_sampler_state(pipe, k); },
      [pipe](void *s) { pipe->delete_sampler_state(pipe, s); });
}

/* ---- Buffers ---- */

static struct pipe_resource *CreateBuffer(struct pipe_context *pipe, uint64_t bytes)
{
   struct pipe_resource templ;
   memset(&templ, 0, sizeof templ);
   templ.target = PIPE_BUFFER;
   templ.format = PIPE_FORMAT_R8_UNORM;
   templ.width0 = (unsigned)bytes;
   templ.height0 = 1;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.bind = PIPE_BIND_SHADER_BUFFER | PIPE_BIND_SHADER_IMAGE | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_VERTEX_BUFFER |
                PIPE_BIND_INDEX_BUFFER | PIPE_BIND_CONSTANT_BUFFER | PIPE_BIND_STREAM_OUTPUT;
   templ.usage = PIPE_USAGE_DEFAULT;
   return bytes && bytes <= UINT32_MAX ? pipe->screen->resource_create(pipe->screen, &templ) : NULL;
}

static void WriteBuffer(struct pipe_context *pipe, struct pipe_resource *res, uint64_t offset, uint64_t bytes, const void *data)
{
   pipe->buffer_subdata(pipe, res, PIPE_MAP_WRITE, (unsigned)offset, (unsigned)bytes, data);
}

/* What shaders wrote has to be visible to what is not a shader. */
static void FinishShaderWrites(PvrD12Ctx *c)
{
   if (c->shader_writes)
      c->pipe->memory_barrier(c->pipe, PIPE_BARRIER_ALL);
   c->shader_writes = false;
}

/* The buffer of a DEFAULT allocation, with its current contents. */
static D12Buffer *GetBuffer(PvrD12Ctx *c, uint8_t *base, uint64_t bytes)
{
   auto it = c->buffers.find(base);
   if (it != c->buffers.end() && it->second.bytes < bytes) {
      /* The same address with another size: not the same allocation any more. */
      pipe_resource_reference(&it->second.res, NULL);
      c->buffers.erase(it);
      it = c->buffers.end();
   }
   if (it == c->buffers.end()) {
      D12Buffer b = { base, bytes, CreateBuffer(c->pipe, bytes), false, false };
      if (!b.res)
         return NULL;
      for (const void *p : c->cpu_written)
         b.cpu_newer = b.cpu_newer || (p >= base && p < base + bytes);
      if (!b.cpu_newer) {
         /* New memory is zero, without a look at the CPU shadow: that would make its pages resident. */
         struct pipe_transfer *transfer = NULL;
         void *map = pipe_buffer_map(c->pipe, b.res, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE, &transfer);
         if (map) {
            memset(map, 0, (size_t)bytes);
            pipe_buffer_unmap(c->pipe, transfer);
         } else {
            b.cpu_newer = true;
         }
      }
      it = c->buffers.emplace(base, b).first;
   }
   D12Buffer &b = it->second;
   if (b.cpu_newer) {
      WriteBuffer(c->pipe, b.res, 0, b.bytes, b.base);
      b.cpu_newer = false;
   }
   return &b;
}

/* The buffer that contains an address, if there is one. */
static D12Buffer *FindBuffer(PvrD12Ctx *c, const void *ptr)
{
   auto it = c->buffers.upper_bound((uint8_t *)ptr);
   if (it == c->buffers.begin())
      return NULL;
   --it;
   return (const uint8_t *)ptr < it->second.base + it->second.bytes ? &it->second : NULL;
}

/* The CPU changed an upload or readback heap in the middle of an execution. */
static void ForgetRanges(PvrD12Ctx *c, const uint8_t *from, uint64_t bytes)
{
   for (auto it = c->ranges.begin(); it != c->ranges.end();) {
      if (it->first.first < from + bytes && from < it->first.first + it->first.second) {
         pipe_resource_reference(&it->second.res, NULL);
         it = c->ranges.erase(it);
      } else {
         ++it;
      }
   }
   for (auto &m : c->mirrors)
      if (m.first.first < from + bytes && from < m.first.first + m.first.second)
         m.second.execution = 0;
}

/*
 * Where the GPU finds a range of a buffer: *offset in the result, which stays
 * valid until EndExecute. writable: the shader may write it.
 */
static struct pipe_resource *BufferFor(PvrD12Ctx *c, const SunxiD12BufView &v, unsigned *offset, bool writable = false)
{
   *offset = 0;
   if (!v.bytes || !v.base)
      return NULL;
   if (v.kind == SUNXI_D12_MEM_DEFAULT) {
      D12Buffer *b = GetBuffer(c, v.base, v.base_bytes);
      if (!b || v.offset + v.bytes > b->bytes)
         return NULL;
      if (writable)
         b->gpu_newer = c->shader_writes = true;
      *offset = (unsigned)v.offset;
      return b->res;
   }

   const uint8_t *from = v.base + v.offset;
   const D12RangeKey key(from, v.bytes);
   if (v.bytes <= kStreamBytes && !writable) {
      if (v.kind != SUNXI_D12_MEM_INLINE) {
         auto it = c->ranges.find(key);
         if (it != c->ranges.end()) {
            *offset = it->second.offset;
            return it->second.res;
         }
      }
      D12Range r = {};
      void *map = NULL;
      u_upload_alloc_ref(c->pipe->stream_uploader, 0, (unsigned)v.bytes, 256, &r.offset, &r.res, &map);
      if (!r.res || !map)
         return NULL;
      memcpy(map, from, (size_t)v.bytes);
      u_upload_unmap(c->pipe->stream_uploader);
      /* Root constants: the key only has to be unique, for EndExecute to release it. */
      const D12RangeKey k = v.kind == SUNXI_D12_MEM_INLINE ? D12RangeKey(NULL, ++c->inline_serial) : key;
      c->ranges.emplace(k, r);
      *offset = r.offset;
      return r.res;
   }

   D12Mirror &m = c->mirrors[key];
   if (!m.res) {
      m.res = CreateBuffer(c->pipe, v.bytes);
      if (!m.res) {
         c->mirrors.erase(key);
         return NULL;
      }
      m.shadow.assign(from, from + v.bytes);
      WriteBuffer(c->pipe, m.res, 0, v.bytes, m.shadow.data());
   } else if (m.execution != c->execution) {
      const uint64_t page = 4096;
      for (uint64_t at = 0; at < v.bytes;) {
         if (!memcmp(&m.shadow[(size_t)at], from + at, (size_t)MIN2(page, v.bytes - at))) {
            at += page;
            continue;
         }
         const uint64_t start = at;
         while (at < v.bytes && memcmp(&m.shadow[(size_t)at], from + at, (size_t)MIN2(page, v.bytes - at)))
            at += page;
         const uint64_t end = MIN2(at, v.bytes);
         memcpy(&m.shadow[(size_t)start], from + start, (size_t)(end - start));
         WriteBuffer(c->pipe, m.res, start, end - start, &m.shadow[(size_t)start]);
      }
   }
   m.execution = c->execution;
   if (writable)
      m.gpu_wrote = c->shader_writes = true;
   return m.res;
}

/* ---- Textures ---- */

static void UploadTexAllSubresources(struct pipe_context *pipe, const D12Texture &t)
{
   struct pipe_resource *res = t.res;
   const enum pipe_format srcFmt = t.source;
   const bool isBc = (sunxi_bc_decoded_format(srcFmt) != PIPE_FORMAT_NONE);
   const bool is1d = (t.id.type == 1u), is3d = (t.id.type == 3u);
   const uint32_t h0 = is1d ? 1u : t.id.height, layers = is3d ? 1u : t.id.depth_or_array;
   for (uint32_t s = 0; s < layers; ++s) {
      for (uint32_t m = 0; m < t.id.mips; ++m) {
         SubresLayout sl = CalcSubresLayout(t.id.width, h0, t.id.depth_or_array, t.id.mips, is3d, srcFmt, m, s);
         if (t.id.alloc_bytes && sl.offset + sl.slice_pitch * sl.d > t.id.alloc_bytes)
            continue;
         const uint8_t *src = (const uint8_t *)t.id.key + sl.offset;
         struct pipe_box box;
         if (is3d)
            u_box_3d(0, 0, 0, sl.w, sl.h, sl.d, &box);
         else
            u_box_2d_zslice(0, 0, s, sl.w, sl.h, &box);
         if (isBc) {
            const enum pipe_format dstLin = util_format_linear(res->format);
            const enum pipe_format srcLin = util_format_linear(srcFmt);
            const uint32_t dstRp = sl.w * util_format_get_blocksize(res->format);
            const uint64_t dstSp = (uint64_t)dstRp * sl.h;
            std::vector<uint8_t> dec((size_t)(dstSp * sl.d), 0);
            for (uint32_t k = 0; k < sl.d; ++k)
               util_format_translate(dstLin, dec.data() + (size_t)k * dstSp, dstRp, 0, 0,
                                     srcLin, src + (size_t)k * sl.slice_pitch, sl.row_pitch, 0, 0, sl.w, sl.h);
            pipe->texture_subdata(pipe, res, m, PIPE_MAP_WRITE, &box, dec.data(), dstRp, (unsigned)dstSp);
         } else {
            pipe->texture_subdata(pipe, res, m, PIPE_MAP_WRITE, &box, src, sl.row_pitch, (unsigned)sl.slice_pitch);
         }
      }
   }
}

/* The CPU shadow gets what the GPU has. */
static void ReadTexture(PvrD12Ctx *c, D12Texture &t)
{
   if (t.id.samples > 1u || sunxi_bc_decoded_format(t.source) != PIPE_FORMAT_NONE)
      return;
   struct pipe_context *pipe = c->pipe;
   FinishShaderWrites(c);
   const bool is1d = (t.id.type == 1u), is3d = (t.id.type == 3u);
   const uint32_t h0 = is1d ? 1u : t.id.height, layers = is3d ? 1u : t.id.depth_or_array;
   for (uint32_t s = 0; s < layers; ++s) {
      for (uint32_t m = 0; m < t.id.mips; ++m) {
         SubresLayout sl = CalcSubresLayout(t.id.width, h0, t.id.depth_or_array, t.id.mips, is3d, t.res->format, m, s);
         if (t.id.alloc_bytes && sl.offset + sl.slice_pitch * sl.d > t.id.alloc_bytes)
            continue;
         const size_t rowBytes = (size_t)sl.w * util_format_get_blocksize(t.res->format);
         for (uint32_t z = 0; z < sl.d; ++z) {
            struct pipe_box box;
            u_box_2d_zslice(0, 0, is3d ? z : s, sl.w, sl.h, &box);
            struct pipe_transfer *xfer = NULL;
            const uint8_t *map = (const uint8_t *)pipe->texture_map(pipe, t.res, m, PIPE_MAP_READ, &box, &xfer);
            if (!map || !xfer)
               continue;
            uint8_t *dst = (uint8_t *)t.id.key + sl.offset + (size_t)z * sl.slice_pitch;
            for (uint32_t y = 0; y < sl.h; ++y)
               memcpy(dst + (size_t)y * sl.row_pitch, map + (size_t)y * xfer->stride, rowBytes);
            pipe->texture_unmap(pipe, xfer);
         }
      }
   }
}

static bool SameTexture(const SunxiD12Tex &a, const SunxiD12Tex &b)
{
   return a.key == b.key && a.type == b.type && a.width == b.width && a.height == b.height &&
          a.depth_or_array == b.depth_or_array && a.mips == b.mips && a.samples == b.samples;
}

static D12Texture *FindTexture(PvrD12Ctx *c, const void *key)
{
   for (auto &t : c->textures)
      if (t.id.key == key)
         return &t;
   return NULL;
}

static void DropTexture(D12Texture &t)
{
   for (auto &v : t.views)
      pipe_sampler_view_reference(&v.second, NULL);
   t.views.clear();
   pipe_resource_reference(&t.res, NULL);
}

static void UnbindBoundFb(PvrD12Ctx *c)
{
   if (!c->has_bound_fb)
      return;
   struct pipe_framebuffer_state none = {};
   c->pipe->set_framebuffer_state(c->pipe, &none);
   c->has_bound_fb = false;
}

static enum pipe_format TextureFormat(const SunxiD12Tex &id)
{
   if (id.flags & SUNXI_D12_TEX_DEPTH_STENCIL)
      return TranslateDsvFormat(id.dxgi_format);
   const enum pipe_format f = FormatTranslate((DXGI_FORMAT)id.dxgi_format, false);
   return f == PIPE_FORMAT_A8_UNORM ? PIPE_FORMAT_R8_UNORM : f;
}

static bool IsPlanar(uint32_t dxgi)
{
   return dxgi == DXGI_FORMAT_NV12 || dxgi == DXGI_FORMAT_P010 || dxgi == DXGI_FORMAT_P016;
}

/* The image of a texture, with its current contents. */
static D12Texture *GetTexture(PvrD12Ctx *c, const SunxiD12Tex &id, unsigned extraFlags = 0)
{
   if (!id.key || !id.width || !id.height || IsPlanar(id.dxgi_format))
      return NULL;
   for (auto &t : c->textures) {
      if (!SameTexture(t.id, id))
         continue;
      if (t.cpu_newer) {
         UploadTexAllSubresources(c->pipe, t);
         t.cpu_newer = false;
      }
      return &t;
   }

   const enum pipe_format source = TextureFormat(id);
   if (source == PIPE_FORMAT_NONE)
      return NULL;
   const enum pipe_format decoded = sunxi_bc_decoded_format(source);
   struct pipe_resource templ;
   memset(&templ, 0, sizeof templ);
   const uint32_t layers = id.type == 3u ? 1u : id.depth_or_array;
   templ.target = id.type == 3u ? PIPE_TEXTURE_3D :
                  id.type == 1u ? (layers > 1u ? PIPE_TEXTURE_1D_ARRAY : PIPE_TEXTURE_1D) :
                  layers == 1u ? PIPE_TEXTURE_2D :
                  id.width == id.height && layers % 6u == 0u && id.samples <= 1u ?
                     (layers == 6u ? PIPE_TEXTURE_CUBE : PIPE_TEXTURE_CUBE_ARRAY) : PIPE_TEXTURE_2D_ARRAY;
   templ.format = decoded != PIPE_FORMAT_NONE ? decoded : source;
   templ.width0 = id.width;
   templ.height0 = id.type == 1u ? 1u : id.height;
   templ.depth0 = id.type == 3u ? id.depth_or_array : 1u;
   templ.array_size = layers;
   templ.last_level = id.mips - 1u;
   if (id.samples > 1u)
      templ.nr_samples = templ.nr_storage_samples = id.samples;
   templ.usage = PIPE_USAGE_DEFAULT;
   templ.bind = PIPE_BIND_SAMPLER_VIEW;
   if (id.flags & SUNXI_D12_TEX_DEPTH_STENCIL) {
      templ.bind |= PIPE_BIND_DEPTH_STENCIL;
      templ.flags |= PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY;
   } else if ((id.flags & (SUNXI_D12_TEX_RENDER_TARGET | SUNXI_D12_TEX_UNORDERED)) || id.samples > 1u) {
      templ.bind |= PIPE_BIND_RENDER_TARGET;
   }
   if (id.flags & SUNXI_D12_TEX_UNORDERED)
      templ.bind |= PIPE_BIND_SHADER_IMAGE;
   if (id.flags & SUNXI_D12_TEX_SHARED)
      templ.bind |= PIPE_BIND_RENDER_TARGET | PIPE_BIND_SHARED | PIPE_BIND_LINEAR;
   templ.flags |= extraFlags;
   D12Texture t = {};
   t.id = id;
   t.source = source;
   t.res = c->pipe->screen->resource_create(c->pipe->screen, &templ);
   if (!t.res && (templ.bind & PIPE_BIND_SHARED) && (templ.bind & PIPE_BIND_SHADER_IMAGE)) {
      /* Not both: presents then go through the CPU. */
      templ.bind &= ~(PIPE_BIND_SHARED | PIPE_BIND_LINEAR);
      t.res = c->pipe->screen->resource_create(c->pipe->screen, &templ);
   }
   if (!t.res) {
      sunxi_trace_printf("SUNXI_UMD: D3D12 texture %ux%ux%u mips %u samples %u format %u flags 0x%x: no image\n",
                         id.width, id.height, id.depth_or_array, id.mips, id.samples, id.dxgi_format, id.flags);
      return NULL;
   }
   c->textures.push_front(std::move(t));
   D12Texture *r = &c->textures.front();
   if (c->cpu_written.erase(id.key))
      UploadTexAllSubresources(c->pipe, *r);
   return r;
}

static void SetSwizzle(struct pipe_sampler_view *v, uint32_t mapping)
{
   if (!mapping)
      return;
   const unsigned char from[6] = { v->swizzle_r, v->swizzle_g, v->swizzle_b, v->swizzle_a, PIPE_SWIZZLE_0, PIPE_SWIZZLE_1 };
   v->swizzle_r = from[MIN2(mapping & 7u, 5u)];
   v->swizzle_g = from[MIN2(mapping >> 3 & 7u, 5u)];
   v->swizzle_b = from[MIN2(mapping >> 6 & 7u, 5u)];
   v->swizzle_a = from[MIN2(mapping >> 9 & 7u, 5u)];
}

/* The format to see a texture in; for a depth image and A8 also the channels. */
static enum pipe_format ViewFormat(const D12Texture &t, uint32_t dxgi, struct pipe_sampler_view *v)
{
   const struct pipe_resource *res = t.res;
   if (util_format_is_depth_or_stencil(res->format)) {
      const bool stencil = dxgi == DXGI_FORMAT_X24_TYPELESS_G8_UINT || dxgi == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT;
      if (v) {
         v->swizzle_r = stencil ? PIPE_SWIZZLE_0 : PIPE_SWIZZLE_X;
         v->swizzle_g = stencil ? PIPE_SWIZZLE_X : PIPE_SWIZZLE_0;
         v->swizzle_b = PIPE_SWIZZLE_0;
         v->swizzle_a = PIPE_SWIZZLE_1;
      }
      switch (res->format) {
      case PIPE_FORMAT_Z24X8_UNORM:
      case PIPE_FORMAT_Z24_UNORM_S8_UINT:
         return stencil ? PIPE_FORMAT_X24S8_UINT : PIPE_FORMAT_Z24X8_UNORM;
      case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
         return stencil ? PIPE_FORMAT_X32_S8X24_UINT : PIPE_FORMAT_Z32_FLOAT;
      default:
         return res->format;
      }
   }
   enum pipe_format f = dxgi ? FormatTranslate((DXGI_FORMAT)dxgi, false) : res->format;
   const enum pipe_format decoded = sunxi_bc_decoded_format(f);
   if (decoded != PIPE_FORMAT_NONE)
      f = decoded;
   if (f == PIPE_FORMAT_A8_UNORM) {
      if (v) {
         v->swizzle_a = v->swizzle_r;
         v->swizzle_r = v->swizzle_g = v->swizzle_b = PIPE_SWIZZLE_0;
      }
      f = PIPE_FORMAT_R8_UNORM;
   }
   return f == PIPE_FORMAT_NONE || util_format_get_blocksize(f) != util_format_get_blocksize(res->format) ? res->format : f;
}

/* The layers (slices of a volume) of a view, at one of its levels. */
static void ViewLayers(const D12Texture &t, const SunxiD12TexView &v, unsigned level, unsigned *first, unsigned *last)
{
   const unsigned all = t.id.type == 3u ? u_minify(t.id.depth_or_array, level) : t.id.depth_or_array;
   *first = MIN2(v.first_layer, all - 1u);
   *last = v.num_layers ? MIN2(*first + v.num_layers, all) - 1u : all - 1u;
}

static struct pipe_sampler_view *TextureView(PvrD12Ctx *c, const SunxiD12TexView &v)
{
   D12Texture *t = GetTexture(c, v.tex);
   if (!t)
      return NULL;
   const D12ViewKey key = { v.dxgi_format, v.dim, v.first_mip, v.num_mips, v.first_layer, v.num_layers, v.swizzle };
   for (auto &e : t->views)
      if (!memcmp(&e.first, &key, sizeof key))
         return e.second;
   struct pipe_sampler_view tmpl;
   memset(&tmpl, 0, sizeof tmpl);
   tmpl.swizzle_r = PIPE_SWIZZLE_X;
   tmpl.swizzle_g = PIPE_SWIZZLE_Y;
   tmpl.swizzle_b = PIPE_SWIZZLE_Z;
   tmpl.swizzle_a = PIPE_SWIZZLE_W;
   tmpl.format = ViewFormat(*t, v.dxgi_format, &tmpl);
   SetSwizzle(&tmpl, v.swizzle);
   static const enum pipe_texture_target targets[7] = {
      PIPE_TEXTURE_2D, PIPE_TEXTURE_2D_ARRAY, PIPE_TEXTURE_CUBE, PIPE_TEXTURE_CUBE_ARRAY,
      PIPE_TEXTURE_3D, PIPE_TEXTURE_1D, PIPE_TEXTURE_1D_ARRAY };
   tmpl.target = targets[MIN2(v.dim, 6u)];
   tmpl.u.tex.first_level = MIN2(v.first_mip, t->id.mips - 1u);
   tmpl.u.tex.last_level = v.num_mips ? MIN2(v.first_mip + v.num_mips, t->id.mips) - 1u : t->id.mips - 1u;
   if (t->id.type != 3u) {
      unsigned first, last;
      ViewLayers(*t, v, 0, &first, &last);
      tmpl.u.tex.first_layer = first;
      tmpl.u.tex.last_layer = last;
   }
   struct pipe_sampler_view *view = c->pipe->create_sampler_view(c->pipe, t->res, &tmpl);
   if (view)
      t->views.push_back({ key, view });
   else
      sunxi_trace_printf("SUNXI_UMD: D3D12 view of a %ux%ux%u texture (format %s, target %u): format %s, target %u, levels %u-%u, layers %u-%u refused\n",
                         t->id.width, t->id.height, t->id.depth_or_array, util_format_short_name(t->res->format), t->res->target,
                         util_format_short_name(tmpl.format), tmpl.target, tmpl.u.tex.first_level, tmpl.u.tex.last_level,
                         tmpl.u.tex.first_layer, tmpl.u.tex.last_layer);
   return view;
}

/* What a null descriptor gives: zeros. */
static struct pipe_sampler_view *NullView(PvrD12Ctx *c, unsigned dim)
{
   if (dim > 7u)
      dim = SUNXI_D12_TEX_DIM_2D;
   struct pipe_sampler_view **slot = &c->null_views[dim];
   if (*slot)
      return *slot;
   struct pipe_context *pipe = c->pipe;
   struct pipe_sampler_view v;
   memset(&v, 0, sizeof v);
   if (dim == 7u) {
      u_sampler_view_default_template(&v, c->zero, PIPE_FORMAT_R32G32B32A32_FLOAT);
      v.u.buf.offset = 0;
      v.u.buf.size = c->zero->width0;
      *slot = pipe->create_sampler_view(pipe, c->zero, &v);
      return *slot;
   }
   struct pipe_resource templ;
   memset(&templ, 0, sizeof templ);
   static const enum pipe_texture_target targets[7] = {
      PIPE_TEXTURE_2D, PIPE_TEXTURE_2D_ARRAY, PIPE_TEXTURE_CUBE, PIPE_TEXTURE_CUBE_ARRAY,
      PIPE_TEXTURE_3D, PIPE_TEXTURE_1D, PIPE_TEXTURE_1D_ARRAY };
   templ.target = targets[dim];
   templ.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   templ.width0 = templ.height0 = templ.depth0 = 1;
   templ.array_size = dim == SUNXI_D12_TEX_DIM_CUBE || dim == SUNXI_D12_TEX_DIM_CUBE_ARRAY ? 6 : 1;
   templ.bind = PIPE_BIND_SAMPLER_VIEW;
   templ.usage = PIPE_USAGE_DEFAULT;
   struct pipe_resource *res = pipe->screen->resource_create(pipe->screen, &templ);
   if (!res)
      return NULL;
   for (unsigned l = 0; l < templ.array_size; ++l) {
      const uint32_t zero = 0;
      struct pipe_box box;
      u_box_2d_zslice(0, 0, (int)l, 1, 1, &box);
      pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, &zero, 4, 4);
   }
   u_sampler_view_default_template(&v, res, res->format);
   *slot = pipe->create_sampler_view(pipe, res, &v);
   pipe_resource_reference(&res, NULL);
   return *slot;
}

/* ---- What shaders see ---- */

static const SunxiD12Binding *FindBinding(const SunxiD12Stage &s, uint32_t cls, uint32_t reg)
{
   for (uint32_t i = 0; i < s.num_bindings; ++i)
      if (s.bindings[i].cls == cls && s.bindings[i].reg == reg)
         return &s.bindings[i];
   return NULL;
}

/* Views of this draw only, to release after it. */
struct StageViews {
   std::vector<struct pipe_sampler_view *> own;
   ~StageViews()
   {
      for (auto &v : own)
         pipe_sampler_view_reference(&v, NULL);
   }
};

static struct pipe_sampler_view *SrvView(PvrD12Ctx *c, const SunxiD12Binding *b, StageViews &views)
{
   if (!b)
      return NullView(c, SUNXI_D12_TEX_DIM_2D);
   if (!b->is_buffer) {
      struct pipe_sampler_view *v = b->tex.tex.key ? TextureView(c, b->tex) : NULL;
      return v ? v : NullView(c, b->tex.dim);
   }
   unsigned offset;
   struct pipe_resource *res = BufferFor(c, b->buf, &offset);
   if (!res)
      return NullView(c, 7);
   struct pipe_sampler_view tmpl;
   memset(&tmpl, 0, sizeof tmpl);
   tmpl.format = FormatTranslate((DXGI_FORMAT)b->buf.dxgi_format, false);
   if (tmpl.format == PIPE_FORMAT_NONE)
      tmpl.format = PIPE_FORMAT_R32_UINT;
   tmpl.target = PIPE_BUFFER;
   tmpl.u.buf.offset = offset;
   tmpl.u.buf.size = (unsigned)b->buf.bytes;
   tmpl.swizzle_r = PIPE_SWIZZLE_X;
   tmpl.swizzle_g = PIPE_SWIZZLE_Y;
   tmpl.swizzle_b = PIPE_SWIZZLE_Z;
   tmpl.swizzle_a = PIPE_SWIZZLE_W;
   struct pipe_sampler_view *v = c->pipe->create_sampler_view(c->pipe, res, &tmpl);
   if (!v)
      return NullView(c, 7);
   views.own.push_back(v);
   return v;
}

static uint32_t UsedCbvs(const struct nir_shader *nir)
{
   uint32_t mask = 0;
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ubo)
      mask |= var->data.binding < 32 ? 1u << var->data.binding : 0u;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
            if (i->intrinsic != nir_intrinsic_load_ubo && i->intrinsic != nir_intrinsic_load_ubo_vec4)
               continue;
            if (!nir_src_is_const(i->src[0]))
               return 0x3fffu;
            mask |= 1u << (nir_src_as_uint(i->src[0]) & 31u);
         }
      }
   }
   return mask;
}

/* The texture units and constant buffers that the code uses. */
static void NoteUses(PvrD12Shader *sh)
{
   sh->cbvs = UsedCbvs(sh->nir);
   sh->units = 0;
   nir_foreach_function_impl(impl, sh->nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               sh->units = MAX2(sh->units, nir_instr_as_tex(instr)->texture_index + 1);
         }
      }
   }
   sh->units = MIN2(sh->units, (unsigned)DXBC_NIR_MAX_TEX_SLOTS);
}

static void BindStage(PvrD12Ctx *c, mesa_shader_stage stage, const PvrD12Shader *sh, const SunxiD12Stage &s, StageViews &views)
{
   struct pipe_context *pipe = c->pipe;

   for (uint32_t mask = sh->cbvs; mask;) {
      const unsigned reg = u_bit_scan(&mask);
      const SunxiD12Binding *b = FindBinding(s, SUNXI_D12_BIND_CBV, reg);
      struct pipe_constant_buffer cb;
      memset(&cb, 0, sizeof cb);
      if (b) {
         SunxiD12BufView v = b->buf;
         v.bytes = MIN2(v.bytes, (uint64_t)65536) & ~3ull;
         unsigned offset;
         cb.buffer = BufferFor(c, v, &offset);
         cb.buffer_offset = offset;
         cb.buffer_size = (unsigned)v.bytes;
      }
      if (!cb.buffer) {
         cb.buffer = c->zero;
         cb.buffer_offset = 0;
         cb.buffer_size = c->zero->width0;
      }
      if (reg == 0) {
         const unsigned most = c->screen->shader_caps[stage].max_const_buffer0_size;
         if (most)
            cb.buffer_size = MIN2(cb.buffer_size, most);
      }
      pipe->set_constant_buffer(pipe, stage, reg, &cb);
   }

   struct pipe_sampler_view *svs[DXBC_NIR_MAX_TEX_SLOTS] = {};
   void *samplers[DXBC_NIR_MAX_TEX_SLOTS] = {};
   const struct dxbc_nir_bindings &bind = sh->bindings;
   const unsigned units = sh->units;
   for (unsigned u = 0; u < units; ++u) {
      const unsigned t = bind.tex_count ? bind.tex_view[u] : u;
      const int smp = bind.tex_count ? bind.tex_sampler[u] : (int)u;
      const SunxiD12Binding *tb = FindBinding(s, SUNXI_D12_BIND_SRV, t);
      svs[u] = SrvView(c, tb, views);
      const float lowest = tb && !tb->is_buffer ? tb->tex.min_lod - (float)tb->tex.first_mip : 0.0f;
      const SunxiD12Binding *sb = smp >= 0 ? FindBinding(s, SUNXI_D12_BIND_SAMPLER, (uint32_t)smp) : NULL;
      samplers[u] = sb ? GetOrCreateSamplerCso(c, sb->sampler, lowest) : c->sampler_linear;
   }
   if (units) {
      pipe->set_sampler_views(pipe, stage, 0, units, 0, svs);
      pipe->bind_sampler_states(pipe, stage, 0, units, samplers);
   }

   if (bind.images && pipe->set_shader_images) {
      struct pipe_image_view images[32] = {};
      const unsigned count = util_last_bit(bind.images);
      for (uint32_t mask = bind.images; mask;) {
         const unsigned reg = u_bit_scan(&mask);
         const SunxiD12Binding *b = FindBinding(s, SUNXI_D12_BIND_UAV, reg);
         if (!b)
            continue;
         struct pipe_image_view &im = images[reg];
         im.access = im.shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
         if (b->is_buffer) {
            unsigned offset;
            im.resource = BufferFor(c, b->buf, &offset, true);
            im.format = FormatTranslate((DXGI_FORMAT)b->buf.dxgi_format, false);
            im.u.buf.offset = offset;
            im.u.buf.size = (unsigned)b->buf.bytes;
         } else if (D12Texture *t = GetTexture(c, b->tex.tex)) {
            im.resource = t->res;
            im.format = ViewFormat(*t, b->tex.dxgi_format, NULL);
            im.u.tex.level = MIN2(b->tex.first_mip, t->id.mips - 1u);
            unsigned first, last;
            ViewLayers(*t, b->tex, im.u.tex.level, &first, &last);
            im.u.tex.first_layer = first;
            im.u.tex.last_layer = last;
            t->gpu_newer = c->shader_writes = true;
         }
      }
      pipe->set_shader_images(pipe, stage, 0, count, 0, images);
   }

   if (bind.num_ssbos && pipe->set_shader_buffers) {
      struct pipe_shader_buffer ssbos[DXBC_NIR_MAX_SSBOS] = {};
      unsigned writable = 0;
      const unsigned count = MIN2(bind.num_ssbos, (unsigned)DXBC_NIR_MAX_SSBOS);
      for (unsigned k = 0; k < count; ++k) {
         const bool srv = bind.ssbo_srv[k];
         const SunxiD12Binding *b = FindBinding(s, srv ? SUNXI_D12_BIND_SRV : SUNXI_D12_BIND_UAV, bind.ssbo_reg[k]);
         const SunxiD12BufView *v = b ? (bind.ssbo_counter[k] ? &b->counter : &b->buf) : NULL;
         unsigned offset = 0;
         ssbos[k].buffer = v ? BufferFor(c, *v, &offset, !srv) : NULL;
         if (ssbos[k].buffer) {
            ssbos[k].buffer_offset = offset;
            ssbos[k].buffer_size = (unsigned)v->bytes;
            if (!srv)
               writable |= 1u << k;
         } else if (srv) {
            ssbos[k].buffer = c->zero;
            ssbos[k].buffer_size = c->zero->width0;
         }
      }
      pipe->set_shader_buffers(pipe, stage, 0, count, ssbos, writable);
   }
}

static void UnbindStage(PvrD12Ctx *c, mesa_shader_stage stage, const PvrD12Shader *sh)
{
   struct pipe_context *pipe = c->pipe;
   const struct dxbc_nir_bindings &bind = sh->bindings;
   const unsigned units = sh->units;
   if (units)
      pipe->set_sampler_views(pipe, stage, 0, units, 0, NULL);
   if (bind.images && pipe->set_shader_images)
      pipe->set_shader_images(pipe, stage, 0, util_last_bit(bind.images), 0, NULL);
   if (bind.num_ssbos && pipe->set_shader_buffers)
      pipe->set_shader_buffers(pipe, stage, 0, MIN2(bind.num_ssbos, (unsigned)DXBC_NIR_MAX_SSBOS), NULL, 0);
   for (uint32_t mask = sh->cbvs; mask;)
      pipe->set_constant_buffer(pipe, stage, u_bit_scan(&mask), NULL);
}

/* A surface of a target view. */
static bool SurfaceFor(PvrD12Ctx *c, const SunxiD12TexView &v, struct pipe_surface *s, D12Texture **texture)
{
   memset(s, 0, sizeof *s);
   D12Texture *t = GetTexture(c, v.tex);
   if (!t)
      return false;
   s->texture = t->res;
   s->format = util_format_is_depth_or_stencil(t->res->format) ? t->res->format : ViewFormat(*t, v.dxgi_format, NULL);
   s->level = MIN2(v.first_mip, t->id.mips - 1u);
   unsigned first, last;
   ViewLayers(*t, v, s->level, &first, &last);
   s->first_layer = first;
   s->last_layer = last;
   *texture = t;
   return true;
}

static void SetFramebuffer(PvrD12Ctx *c, const struct pipe_framebuffer_state &fb)
{
   if (c->has_bound_fb && !memcmp(&c->bound_fb, &fb, sizeof fb))
      return;
   c->pipe->set_framebuffer_state(c->pipe, &fb);
   c->bound_fb = fb;
   c->has_bound_fb = true;
}

} // namespace

struct D12Lock {
   PvrD12Ctx *c;
   explicit D12Lock(PvrD12Ctx *ctx) : c(ctx) { EnterCriticalSection(&c->lock); }
   ~D12Lock() { LeaveCriticalSection(&c->lock); }
};

extern "C" void __stdcall SunxiD12ShaderUsed(const void *shader, SunxiD12Used *out)
{
   memset(out, 0, sizeof *out);
   const auto *sh = (const PvrD12Shader *)shader;
   if (!sh || !sh->nir)
      return;
   const struct dxbc_nir_bindings &b = sh->bindings;
   out->cbvs = sh->cbvs;
   out->is_vertex = sh->nir->info.stage == MESA_SHADER_VERTEX;
   out->threads = b.cs_threads;
   static_assert(DXBC_NIR_CBV == SUNXI_D12_BIND_CBV && DXBC_NIR_SRV == SUNXI_D12_BIND_SRV && DXBC_NIR_UAV == SUNXI_D12_BIND_UAV &&
                 DXBC_NIR_SAMPLER == SUNXI_D12_BIND_SAMPLER && ARRAY_SIZE(b.moved) <= ARRAY_SIZE(out->moved), "the same registers");
   for (unsigned k = 0; k < b.num_moved; ++k)
      out->moved[out->num_moved++] = { b.moved[k].kind, b.moved[k].slot, b.moved[k].count, b.moved[k].space, b.moved[k].reg };
   for (uint32_t &bytes : out->cbv_bytes)
      bytes = 65536;
   nir_foreach_variable_with_modes(var, sh->nir, nir_var_mem_ubo) {
      const unsigned size = glsl_get_explicit_size(glsl_without_array(var->type), false);
      if (var->data.binding < ARRAY_SIZE(out->cbv_bytes) && size && size < 65536)
         out->cbv_bytes[var->data.binding] = align(size, 256);
   }
   const unsigned units = sh->units;
   for (unsigned u = 0; u < units; ++u) {
      const unsigned t = b.tex_count ? b.tex_view[u] : u;
      const int s = b.tex_count ? b.tex_sampler[u] : (int)u;
      out->srvs[t / 32 & 3] |= 1u << t % 32;
      if (s >= 0 && s < 32)
         out->samplers |= 1u << s;
   }
   out->uavs[0] = b.images;
   for (unsigned k = 0; k < b.num_ssbos && k < DXBC_NIR_MAX_SSBOS; ++k) {
      const unsigned r = b.ssbo_reg[k];
      if (b.ssbo_srv[k])
         out->srvs[r / 32 & 3] |= 1u << r % 32;
      else
         out->uavs[r / 32 & 1] |= 1u << r % 32;
   }
}

extern "C" int __stdcall SunxiD12Dispatch(void *ctx, const SunxiD12DispatchDesc *desc)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !desc || !desc->cs.shader)
      return -1;
   auto *sh = (PvrD12Shader *)desc->cs.shader;
   if (sh->stage != SUNXI_D12_STAGE_CS || !sh->cso)
      return -2;
   if (!desc->indirect.bytes && (!desc->gx || !desc->gy || !desc->gz))
      return 0;
   D12Lock lock(c);
   struct pipe_context *pipe = c->pipe;
   UnbindBoundFb(c);
   struct pipe_grid_info grid;
   memset(&grid, 0, sizeof grid);
   grid.work_dim = 3;
   for (unsigned i = 0; i < 3; ++i)
      grid.block[i] = sh->nir->info.workgroup_size[i];
   uint32_t groups[3] = { desc->gx, desc->gy, desc->gz };
   if (desc->indirect.bytes >= 12) {
      unsigned offset;
      if (sh->bindings.cs_split_factor <= 1 && desc->indirect.kind == SUNXI_D12_MEM_DEFAULT) {
         FinishShaderWrites(c);
         grid.indirect = BufferFor(c, desc->indirect, &offset);
         grid.indirect_offset = offset;
      }
      if (!grid.indirect) {
         const uint8_t *cpu = desc->indirect.base + desc->indirect.offset;
         if (desc->indirect.kind == SUNXI_D12_MEM_DEFAULT) {
            struct pipe_resource *res = BufferFor(c, desc->indirect, &offset);
            if (!res)
               return -3;
            pipe_buffer_read(pipe, res, offset, 12, groups);
         } else {
            memcpy(groups, cpu, 12);
         }
         if (!groups[0] || !groups[1] || !groups[2])
            return 0;
      }
   }
   if (!grid.indirect) {
      for (unsigned i = 0; i < 3; ++i)
         grid.grid[i] = groups[i];
      if (sh->bindings.cs_split_factor > 1)
         grid.grid[sh->bindings.cs_split_dim] *= sh->bindings.cs_split_factor;
   }
   StageViews views;
   BindStage(c, MESA_SHADER_COMPUTE, sh, desc->cs, views);
   pipe->bind_compute_state(pipe, sh->cso);
   pipe->launch_grid(pipe, &grid);
   UnbindStage(c, MESA_SHADER_COMPUTE, sh);
   return 0;
}

static void SetRasterizer(PvrD12Ctx *c, const SunxiD12DrawDesc *d, bool discard)
{
   struct pipe_rasterizer_state r;
   memset(&r, 0, sizeof r);
   r.flatshade_first = 1;
   r.fill_front = r.fill_back = d->wireframe ? PIPE_POLYGON_MODE_LINE : PIPE_POLYGON_MODE_FILL;
   r.cull_face = d->cull_mode == 2 ? PIPE_FACE_FRONT : d->cull_mode == 3 ? PIPE_FACE_BACK : PIPE_FACE_NONE;
   r.front_ccw = d->front_ccw != 0;
   r.scissor = 1;
   r.multisample = 1;
   r.half_pixel_center = 1;
   r.clip_halfz = 1;
   r.depth_clip_near = r.depth_clip_far = !d->depth_clip_disable;
   r.depth_clamp = 1;
   r.point_quad_rasterization = 1;
   r.point_size = 1.0f;
   r.point_line_tri_clip = 1;
   r.line_width = 1.0f;
   r.offset_units = d->depth_bias;
   r.offset_scale = d->slope_scaled_depth_bias;
   r.offset_clamp = d->depth_bias_clamp;
   r.offset_tri = r.offset_line = r.offset_point = r.offset_units != 0.0f || r.offset_scale != 0.0f;
   r.rasterizer_discard = discard;
   struct pipe_context *pipe = c->pipe;
   pipe->bind_rasterizer_state(pipe, CachedCso(c->rast_cache, c->rast_next, r,
      [pipe](const struct pipe_rasterizer_state *k) { return pipe->create_rasterizer_state(pipe, k); },
      [pipe](void *s) { pipe->delete_rasterizer_state(pipe, s); }));
}

/* alphaTargets: the A8 targets, whose alpha is in red (TextureFormat). */
static void SetBlend(PvrD12Ctx *c, const SunxiD12DrawDesc *d, uint32_t alphaTargets)
{
   struct pipe_blend_state b;
   memset(&b, 0, sizeof b);
   b.alpha_to_coverage = d->alpha_to_coverage != 0;
   b.logicop_enable = d->logic_op_enable != 0;
   b.logicop_func = TranslateLogicOp(d->logic_op);
   b.independent_blend_enable = d->independent_blend != 0 || alphaTargets;
   b.max_rt = d->num_rtvs ? d->num_rtvs - 1u : 0u;
   for (unsigned i = 0; i < SUNXI_D12_MAX_RTVS; ++i) {
      const SunxiPvrD12RtBlendDesc &rb = d->rt_blends[d->independent_blend ? i : 0];
      struct pipe_rt_blend_state &rt = b.rt[i];
      const bool alpha = alphaTargets >> i & 1u;
      rt.colormask = !alpha ? rb.write_mask & 15u : rb.write_mask & PIPE_MASK_A ? PIPE_MASK_R : 0;
      if (!rb.blend_enable || b.logicop_enable)
         continue;
      rt.blend_enable = 1;
      rt.rgb_func = TranslateBlendOp(rb.blend_op);
      rt.rgb_src_factor = TranslateBlendFactor(rb.src_blend, false);
      rt.rgb_dst_factor = TranslateBlendFactor(rb.dst_blend, false);
      rt.alpha_func = TranslateBlendOp(rb.blend_op_alpha);
      rt.alpha_src_factor = TranslateBlendFactor(rb.src_blend_alpha, true);
      rt.alpha_dst_factor = TranslateBlendFactor(rb.dst_blend_alpha, true);
      if (alpha) {
         rt.rgb_func = rt.alpha_func;
         rt.rgb_src_factor = AlphaFactorInRed(rt.alpha_src_factor);
         rt.rgb_dst_factor = AlphaFactorInRed(rt.alpha_dst_factor);
      }
   }
   struct pipe_context *pipe = c->pipe;
   pipe->bind_blend_state(pipe, CachedCso(c->blend_cache, c->blend_next, b,
      [pipe](const struct pipe_blend_state *k) { return pipe->create_blend_state(pipe, k); },
      [pipe](void *s) { pipe->delete_blend_state(pipe, s); }));
   struct pipe_blend_color color;
   memcpy(color.color, d->blend_factor, sizeof color.color);
   pipe->set_blend_color(pipe, &color);
   if (pipe->set_sample_mask)
      pipe->set_sample_mask(pipe, d->sample_mask);
}

static void SetDepthStencil(PvrD12Ctx *c, const SunxiD12DrawDesc *d, bool target)
{
   struct pipe_depth_stencil_alpha_state s;
   memset(&s, 0, sizeof s);
   if (target && d->depth_enable) {
      s.depth_enabled = 1;
      s.depth_writemask = d->depth_write != 0;
      s.depth_func = TranslateCompareFunc(d->depth_func);
   }
   if (target && d->stencil_enable) {
      const SunxiPvrD12StencilOpDesc *faces[2] = { &d->stencil_front, &d->stencil_back };
      for (unsigned i = 0; i < 2; ++i) {
         s.stencil[i].enabled = 1;
         s.stencil[i].func = TranslateCompareFunc(faces[i]->func);
         s.stencil[i].fail_op = TranslateStencilOp(faces[i]->fail_op);
         s.stencil[i].zfail_op = TranslateStencilOp(faces[i]->depth_fail_op);
         s.stencil[i].zpass_op = TranslateStencilOp(faces[i]->pass_op);
         s.stencil[i].valuemask = d->stencil_read_mask & 255u;
         s.stencil[i].writemask = d->stencil_write_mask & 255u;
      }
   }
   struct pipe_context *pipe = c->pipe;
   pipe->bind_depth_stencil_alpha_state(pipe, CachedCso(c->dsa_cache, c->dsa_next, s,
      [pipe](const struct pipe_depth_stencil_alpha_state *k) { return pipe->create_depth_stencil_alpha_state(pipe, k); },
      [pipe](void *p) { pipe->delete_depth_stencil_alpha_state(pipe, p); }));
   struct pipe_stencil_ref ref = {};
   ref.ref_value[0] = (uint8_t)d->stencil_ref_front;
   ref.ref_value[1] = (uint8_t)d->stencil_ref_back;
   pipe->set_stencil_ref(pipe, ref);
}

static void SetVertices(PvrD12Ctx *c, const SunxiD12DrawDesc *d)
{
   struct pipe_context *pipe = c->pipe;
   struct pipe_vertex_buffer vbs[SUNXI_D12_MAX_VBS];
   memset(vbs, 0, sizeof vbs);
   unsigned count = MIN2(d->num_vbs, SUNXI_D12_MAX_VBS);
   for (uint32_t i = 0; i < count; ++i) {
      unsigned offset;
      vbs[i].buffer.resource = BufferFor(c, d->vbs[i], &offset);
      vbs[i].buffer_offset = offset;
   }
   PvrVelemKey key;
   memset(&key, 0, sizeof key);
   for (uint32_t i = 0; i < d->num_elems && i < SUNXI_D12_MAX_ELEMS; ++i) {
      const SunxiPvrD12InputElem &e = d->elems[i];
      if (e.input_register >= SUNXI_D12_MAX_ELEMS || e.input_slot >= SUNXI_D12_MAX_VBS)
         continue;
      struct pipe_vertex_element &v = key.elems[e.input_register];
      v.src_offset = e.aligned_byte_offset;
      /* A step rate of 0: the first instance's value for all of them. */
      v.instance_divisor = e.per_instance ? (e.instance_step_rate ? e.instance_step_rate : UINT32_MAX) : 0;
      v.vertex_buffer_index = e.input_slot;
      v.src_format = FormatTranslate((DXGI_FORMAT)e.dxgi_format, false);
      v.src_stride = d->vb_strides[e.input_slot];
      struct pipe_vertex_buffer &vb = vbs[e.input_slot];
      if (!vb.buffer.resource || vb.buffer.resource == c->zero) {   /* nothing bound: it reads 0 */
         vb.buffer.resource = c->zero;
         vb.buffer_offset = 0;
         v.src_offset = 0;
         v.src_stride = 0;
         count = MAX2(count, e.input_slot + 1u);
      }
      key.count = MAX2(key.count, e.input_register + 1u);
   }
   /* Registers without an element hold system values or are not read. The driver takes no gaps. */
   for (unsigned r = 0; r < key.count; ++r) {
      if (key.elems[r].src_format != PIPE_FORMAT_NONE)
         continue;
      for (unsigned k = 0; k < key.count; ++k) {
         if (key.elems[k].src_format == PIPE_FORMAT_NONE)
            continue;
         key.elems[r] = key.elems[k];
         key.elems[r].src_offset &= ~3u;
         key.elems[r].src_format = PIPE_FORMAT_R32_FLOAT;
         break;
      }
   }
   void *cso = CachedCso(c->velem_cache, c->velem_next, key,
      [pipe](const PvrVelemKey *k) { return pipe->create_vertex_elements_state(pipe, k->count, k->elems); },
      [pipe](void *s) { pipe->delete_vertex_elements_state(pipe, s); });
   pipe->bind_vertex_elements_state(pipe, cso);
   pipe->set_vertex_buffers(pipe, count, vbs);
}

/* The 4 byte counter of a stream output buffer. */
static uint32_t ReadCounter(PvrD12Ctx *c, const SunxiD12BufView &v)
{
   uint32_t value = 0;
   unsigned offset;
   if (v.bytes < 4)
      return 0;
   if (v.kind == SUNXI_D12_MEM_DEFAULT) {
      if (struct pipe_resource *res = BufferFor(c, v, &offset))
         pipe_buffer_read(c->pipe, res, offset, 4, &value);
   } else {
      memcpy(&value, v.base + v.offset, 4);
   }
   return value;
}

extern "C" int __stdcall SunxiD12Draw(void *ctx, const SunxiD12DrawDesc *d)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !d)
      return -1;
   if (!d->count || !d->instance_count)
      return 0;
   auto *vs = (PvrD12Shader *)d->stages[SUNXI_D12_STAGE_VS].shader;
   auto *ps = (PvrD12Shader *)d->stages[SUNXI_D12_STAGE_PS].shader;
   auto *gs = (PvrD12Shader *)d->stages[SUNXI_D12_STAGE_GS].shader;
   auto *hs = (PvrD12Shader *)d->stages[SUNXI_D12_STAGE_HS].shader;
   auto *ds = (PvrD12Shader *)d->stages[SUNXI_D12_STAGE_DS].shader;
   if (!vs || !vs->cso || (ps && !ps->cso) || (gs && !gs->cso) || !hs != !ds)
      return -2;
   D12Lock lock(c);
   struct pipe_context *pipe = c->pipe;
   const PvrD12Shader *so = gs;
   if (gs && gs->vertex_so) {
      vs = gs;
      gs = NULL;
   }

   struct pipe_framebuffer_state fb;
   memset(&fb, 0, sizeof fb);
   unsigned width = ~0u, height = ~0u, layers = ~0u, samples = 0;
   uint32_t alphaTargets = 0;
   auto bound = [&](const struct pipe_surface &s, const D12Texture &t) {
      width = MIN2(width, u_minify(t.id.width, s.level));
      height = MIN2(height, t.id.type == 1u ? 1u : u_minify(t.id.height, s.level));
      layers = MIN2(layers, s.last_layer - s.first_layer + 1u);
      samples = MAX2(samples, t.id.samples);
   };
   for (uint32_t i = 0; i < d->num_rtvs && i < SUNXI_D12_MAX_RTVS; ++i) {
      D12Texture *t;
      if (!d->rtvs[i].tex.key)
         continue;
      if (!SurfaceFor(c, d->rtvs[i], &fb.cbufs[i], &t))
         return -3;
      fb.nr_cbufs = i + 1;
      t->gpu_newer = true;
      if ((d->rtvs[i].dxgi_format ? d->rtvs[i].dxgi_format : t->id.dxgi_format) == DXGI_FORMAT_A8_UNORM)
         alphaTargets |= 1u << i;
      bound(fb.cbufs[i], *t);
   }
   if (d->dsv.tex.key) {
      D12Texture *t;
      if (!SurfaceFor(c, d->dsv, &fb.zsbuf, &t))
         return -3;
      if ((d->depth_enable && d->depth_write) || d->stencil_enable)
         t->gpu_newer = true;
      bound(fb.zsbuf, *t);
   }
   if (width == ~0u) {   /* no targets: the size of what is drawn */
      float w = 1, h = 1;
      for (uint32_t i = 0; i < d->num_viewports; ++i) {
         w = MAX2(w, d->viewports[i].x + d->viewports[i].width);
         h = MAX2(h, d->viewports[i].y + d->viewports[i].height);
      }
      width = (unsigned)CLAMP(w, 1.0f, 8192.0f);
      height = (unsigned)CLAMP(h, 1.0f, 8192.0f);
      layers = 1;
      samples = d->sample_count;
   }
   fb.width = width;
   fb.height = height;
   fb.layers = layers;
   fb.samples = samples > 1u ? samples : 0;
   SetFramebuffer(c, fb);

   struct pipe_viewport_state vps[SUNXI_D12_MAX_VIEWPORTS];
   struct pipe_scissor_state scs[SUNXI_D12_MAX_VIEWPORTS];
   memset(vps, 0, sizeof vps);
   memset(scs, 0, sizeof scs);
   const unsigned nvp = CLAMP(MAX2(d->num_viewports, d->num_scissors), 1u, SUNXI_D12_MAX_VIEWPORTS);
   for (unsigned i = 0; i < nvp; ++i) {
      if (i < d->num_viewports) {
         const SunxiD12Viewport &v = d->viewports[i];
         vps[i].scale[0] = v.width * 0.5f;
         vps[i].scale[1] = v.height * -0.5f;
         vps[i].scale[2] = v.max_depth - v.min_depth;
         vps[i].translate[0] = v.x + v.width * 0.5f;
         vps[i].translate[1] = v.y + v.height * 0.5f;
         vps[i].translate[2] = v.min_depth;
      }
      vps[i].swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
      vps[i].swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
      vps[i].swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
      vps[i].swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
      if (i < d->num_scissors) {
         const SunxiD12Rect &r = d->scissors[i];
         scs[i].minx = (unsigned)CLAMP(r.left, 0, (int)width);
         scs[i].miny = (unsigned)CLAMP(r.top, 0, (int)height);
         scs[i].maxx = (unsigned)CLAMP(r.right, (int)scs[i].minx, (int)width);
         scs[i].maxy = (unsigned)CLAMP(r.bottom, (int)scs[i].miny, (int)height);
      }
   }
   pipe->set_viewport_states(pipe, 0, nvp, vps);
   pipe->set_scissor_states(pipe, 0, nvp, scs);

   /* Direct3D: nothing is rasterized without a pixel shader, depth and stencil. */
   const bool zs = fb.zsbuf.texture != NULL;
   SetRasterizer(c, d, (!ps && !(zs && (d->depth_enable || d->stencil_enable))) || (so && so->no_raster));
   SetBlend(c, d, alphaTargets);
   SetDepthStencil(c, d, zs);
   SetVertices(c, d);

   StageViews views;
   BindStage(c, MESA_SHADER_VERTEX, vs, d->stages[SUNXI_D12_STAGE_VS], views);
   if (ps)
      BindStage(c, MESA_SHADER_FRAGMENT, ps, d->stages[SUNXI_D12_STAGE_PS], views);
   if (gs)
      BindStage(c, MESA_SHADER_GEOMETRY, gs, d->stages[SUNXI_D12_STAGE_GS], views);
   void *tes = NULL;
   if (hs) {
      BindStage(c, MESA_SHADER_TESS_CTRL, hs, d->stages[SUNXI_D12_STAGE_HS], views);
      BindStage(c, MESA_SHADER_TESS_EVAL, ds, d->stages[SUNXI_D12_STAGE_DS], views);
      tes = GetOrCreateTesCso(pipe, ds, hs);
      if (!tes)
         return -5;
   }
   pipe->bind_vs_state(pipe, vs->cso);
   if (pipe->bind_tcs_state)
      pipe->bind_tcs_state(pipe, hs ? hs->cso : NULL);
   if (pipe->bind_tes_state)
      pipe->bind_tes_state(pipe, tes);
   if (pipe->bind_gs_state)
      pipe->bind_gs_state(pipe, gs ? gs->cso : NULL);
   pipe->bind_fs_state(pipe, !ps ? c->empty_fs : FsCso(pipe, ps, alphaTargets | (IsDualSrcBlend(d) ? kFsDualSource : 0u)));
   if (d->topology >= 33u && d->topology <= 64u && pipe->set_patch_vertices)
      pipe->set_patch_vertices(pipe, (uint8_t)(d->topology - 32u));

   /* Stream output: append where the counter in the application's buffer says. */
   unsigned numSo = 0;
   if (so && d->num_so && pipe->set_stream_output_targets) {
      unsigned offsets[SUNXI_D12_MAX_SO] = {};
      bool any = false;
      for (uint32_t i = 0; i < d->num_so && i < SUNXI_D12_MAX_SO; ++i) {
         const SunxiD12StreamOut &o = d->so[i];
         if (c->so[i] && d->so_append) {
            offsets[i] = ~0u;
            any = true;
            continue;
         }
         pipe_so_target_reference(&c->so[i], NULL);
         unsigned offset;
         struct pipe_resource *res = BufferFor(c, o.buf, &offset, true);
         if (!res)
            continue;
         const uint32_t filled = MIN2((uint64_t)ReadCounter(c, o.filled), o.buf.bytes);
         c->so[i] = pipe->create_stream_output_target(pipe, res, offset, (unsigned)o.buf.bytes);
         offsets[i] = filled;
         any = any || c->so[i];
      }
      if (any) {
         numSo = MIN2(d->num_so, SUNXI_D12_MAX_SO);
         pipe->set_stream_output_targets(pipe, numSo, c->so, offsets, MESA_PRIM_UNKNOWN);
      }
   }

   struct pipe_draw_info info;
   memset(&info, 0, sizeof info);
   info.mode = TranslateTopology(d->topology);
   info.instance_count = d->instance_count;
   info.start_instance = d->start_instance;
   info.max_index = ~0u;
   struct pipe_draw_start_count_bias draw = {};
   draw.start = d->start;
   draw.count = d->count;
   bool drawable = true;
   if (d->indexed) {
      unsigned offset;
      struct pipe_resource *ib = BufferFor(c, d->ib, &offset);
      info.index_size = d->ib_is_32 ? 4 : 2;
      if (ib) {
         info.index.resource = ib;
         draw.start += offset / info.index_size;
         draw.index_bias = d->base_vertex;
         const bool strip = d->topology == 3u || d->topology == 5u || d->topology == 11u || d->topology == 13u;
         info.primitive_restart = strip && d->strip_cut;
         info.restart_index = d->ib_is_32 ? 0xffffffffu : 0xffffu;
      } else {
         drawable = false;
      }
   }
   if (drawable)
      pipe->draw_vbo(pipe, &info, 0, NULL, &draw, 1);

   if (numSo) {
      /* The counters of the application. */
      for (unsigned i = 0; i < numSo; ++i) {
         if (!c->so[i])
            continue;
         const uint32_t filled = pipe->stream_output_target_offset ? pipe->stream_output_target_offset(c->so[i]) : 0;
         const SunxiD12BufView &f = d->so[i].filled;
         unsigned offset;
         if (f.bytes >= 4 && f.kind == SUNXI_D12_MEM_DEFAULT) {
            if (struct pipe_resource *res = BufferFor(c, f, &offset, true))
               WriteBuffer(pipe, res, offset, 4, &filled);
         } else if (f.bytes >= 4) {
            memcpy(f.base + f.offset, &filled, 4);
         }
      }
      pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_UNKNOWN);
      c->shader_writes = true;
   }

   UnbindStage(c, MESA_SHADER_VERTEX, vs);
   if (ps)
      UnbindStage(c, MESA_SHADER_FRAGMENT, ps);
   if (gs)
      UnbindStage(c, MESA_SHADER_GEOMETRY, gs);
   if (hs) {
      UnbindStage(c, MESA_SHADER_TESS_CTRL, hs);
      UnbindStage(c, MESA_SHADER_TESS_EVAL, ds);
   }
   return 0;
}

/* ---- Clears ---- */

static void ClearColor(enum pipe_format format, const float in[4], union pipe_color_union *out)
{
   for (unsigned i = 0; i < 4; ++i) {
      if (util_format_is_pure_sint(format))
         out->i[i] = in[i] != in[i] ? 0 : in[i] <= -2147483648.0f ? INT32_MIN : in[i] >= 2147483648.0f ? INT32_MAX : (int32_t)in[i];
      else if (util_format_is_pure_uint(format))
         out->ui[i] = !(in[i] >= 0.0f) ? 0 : in[i] >= 4294967296.0f ? UINT32_MAX : (uint32_t)in[i];
      else
         out->f[i] = in[i];
   }
}

/* rects within width x height; false: they cover all of it (or there are none) */
static bool ClipRects(uint32_t n, const SunxiD12Rect *rects, unsigned width, unsigned height, std::vector<SunxiD12Rect> *out)
{
   if (!n || !rects)
      return false;
   for (uint32_t i = 0; i < n; ++i) {
      const SunxiD12Rect r = { MAX2(rects[i].left, 0), MAX2(rects[i].top, 0), MIN2(rects[i].right, (int)width), MIN2(rects[i].bottom, (int)height) };
      if (r.right - r.left == (int)width && r.bottom - r.top == (int)height)
         return false;
      if (r.left < r.right && r.top < r.bottom)
         out->push_back(r);
   }
   return true;
}

static void ClearWhole(PvrD12Ctx *c, const struct pipe_surface &s, const D12Texture &t, unsigned buffers,
                       const struct pipe_scissor_state *scissor, const union pipe_color_union *color, float depth, unsigned stencil)
{
   struct pipe_framebuffer_state fb;
   memset(&fb, 0, sizeof fb);
   fb.width = u_minify(t.id.width, s.level);
   fb.height = t.id.type == 1u ? 1u : u_minify(t.id.height, s.level);
   fb.layers = s.last_layer - s.first_layer + 1u;
   fb.samples = t.id.samples > 1u ? t.id.samples : 0;
   if (buffers & PIPE_CLEAR_DEPTHSTENCIL) {
      fb.zsbuf = s;
   } else {
      fb.cbufs[0] = s;
      fb.nr_cbufs = 1;
   }
   SetFramebuffer(c, fb);
   static const union pipe_color_union none = {};
   c->pipe->clear(c->pipe, buffers, ~0u, 0xff, scissor, color ? color : &none, depth, stencil);
}

extern "C" int __stdcall SunxiD12ClearRtv(void *ctx, const SunxiD12TexView *view, const float color[4],
                                          uint32_t num_rects, const SunxiD12Rect *rects)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !view)
      return -1;
   D12Lock lock(c);
   struct pipe_surface s;
   D12Texture *t;
   if (!SurfaceFor(c, *view, &s, &t))
      return -2;
   t->gpu_newer = true;
   union pipe_color_union cc;
   ClearColor(s.format, color, &cc);
   if (view->dxgi_format == DXGI_FORMAT_A8_UNORM)
      cc.f[0] = cc.f[3];
   std::vector<SunxiD12Rect> parts;
   if (!ClipRects(num_rects, rects, u_minify(t->id.width, s.level), t->id.type == 1u ? 1u : u_minify(t->id.height, s.level), &parts)) {
      ClearWhole(c, s, *t, PIPE_CLEAR_COLOR0, NULL, &cc, 0, 0);
      return 0;
   }
   UnbindBoundFb(c);
   struct pipe_context *pipe = c->pipe;
   for (const SunxiD12Rect &r : parts) {
      const unsigned w = r.right - r.left, h = r.bottom - r.top;
      struct pipe_resource *patch = NULL;
      for (unsigned l = s.first_layer; l <= s.last_layer; ++l) {
         if (!patch && pvr_native_clear_rect(pipe, t->res, s.level, l, s.format, &cc, r.left, r.top, w, h))
            continue;
         /* Refused (samples, volumes): a cleared image of the size, copied into place. */
         if (!patch) {
            D12Texture p = {};
            p.id = t->id;
            p.id.type = 2;
            p.id.width = w;
            p.id.height = h;
            struct pipe_resource templ = *t->res;
            templ.target = PIPE_TEXTURE_2D;
            templ.width0 = w;
            templ.height0 = h;
            templ.depth0 = templ.array_size = 1;
            templ.last_level = 0;
            templ.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
            templ.flags = 0;
            memset(&templ.reference, 0, sizeof templ.reference);
            templ.next = NULL;
            patch = pipe->screen->resource_create(pipe->screen, &templ);
            if (!patch)
               return -3;
            struct pipe_surface ps = {};
            ps.texture = patch;
            ps.format = s.format;
            ClearWhole(c, ps, p, PIPE_CLEAR_COLOR0, NULL, &cc, 0, 0);
            UnbindBoundFb(c);
         }
         struct pipe_box box;
         u_box_2d(0, 0, w, h, &box);
         pipe->resource_copy_region(pipe, t->res, s.level, r.left, r.top, l, patch, 0, &box);
      }
      pipe_resource_reference(&patch, NULL);
   }
   return 0;
}

extern "C" int __stdcall SunxiD12ClearDsv(void *ctx, const SunxiD12TexView *view, uint32_t flags, float depth,
                                          uint32_t stencil, uint32_t num_rects, const SunxiD12Rect *rects)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !view)
      return -1;
   D12Lock lock(c);
   struct pipe_surface s;
   D12Texture *t;
   if (!SurfaceFor(c, *view, &s, &t))
      return -2;
   const struct util_format_description *desc = util_format_description(s.format);
   const unsigned buffers = ((flags & SUNXI_D12_CLEAR_DEPTH) && util_format_has_depth(desc) ? PIPE_CLEAR_DEPTH : 0) |
                            ((flags & SUNXI_D12_CLEAR_STENCIL) && util_format_has_stencil(desc) ? PIPE_CLEAR_STENCIL : 0);
   if (!buffers)
      return 0;
   t->gpu_newer = true;
   std::vector<SunxiD12Rect> parts;
   if (!ClipRects(num_rects, rects, u_minify(t->id.width, s.level), t->id.type == 1u ? 1u : u_minify(t->id.height, s.level), &parts)) {
      ClearWhole(c, s, *t, buffers, NULL, NULL, depth, stencil);
      return 0;
   }
   for (const SunxiD12Rect &r : parts) {
      struct pipe_scissor_state sc = {};
      sc.minx = (unsigned)r.left;
      sc.miny = (unsigned)r.top;
      sc.maxx = (unsigned)r.right;
      sc.maxy = (unsigned)r.bottom;
      ClearWhole(c, s, *t, buffers, &sc, NULL, depth, stencil);
   }
   return 0;
}

/* One element of a UAV clear. Integers go into the channels as they are, whatever the format. */
static unsigned ClearElement(enum pipe_format format, bool isFloat, const uint32_t values[4], uint8_t out[16])
{
   memset(out, 0, 16);
   const struct util_format_description *desc = util_format_description(format);
   const unsigned bytes = util_format_get_blocksize(format);
   if (isFloat) {
      float f[4];
      memcpy(f, values, sizeof f);
      util_format_pack_rgba(format, out, f, 1);
      return bytes;
   }
   for (unsigned i = 0; i < 4; ++i) {
      const unsigned channel = desc->swizzle[i];
      if (channel > 3u || (i && desc->colorspace == UTIL_FORMAT_COLORSPACE_ZS))
         continue;
      const unsigned size = desc->channel[channel].size, shift = desc->channel[channel].shift;
      const uint64_t v = size >= 32u ? values[i] : values[i] & ((1u << size) - 1u);
      for (unsigned b = 0; b < size; ++b)
         if (v >> b & 1u)
            out[(shift + b) / 8] |= 1u << (shift + b) % 8;
   }
   return bytes;
}

extern "C" int __stdcall SunxiD12ClearUav(void *ctx, const SunxiD12Binding *view, uint32_t is_float,
                                          const uint32_t values[4], uint32_t num_rects, const SunxiD12Rect *rects)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !view)
      return -1;
   D12Lock lock(c);
   struct pipe_context *pipe = c->pipe;
   FinishShaderWrites(c);
   uint8_t element[16];
   if (view->is_buffer) {
      const enum pipe_format f = view->buf.is_typed ? FormatTranslate((DXGI_FORMAT)view->buf.dxgi_format, false) : PIPE_FORMAT_R32_UINT;
      const unsigned size = ClearElement(f == PIPE_FORMAT_NONE ? PIPE_FORMAT_R32_UINT : f, is_float != 0, values, element);
      const uint64_t count = view->buf.bytes / size;
      std::vector<SunxiD12Rect> parts;
      if (!ClipRects(num_rects, rects, (unsigned)MIN2(count, (uint64_t)INT32_MAX), 1, &parts))
         parts.push_back({ 0, 0, (int32_t)MIN2(count, (uint64_t)INT32_MAX), 1 });
      unsigned offset;
      struct pipe_resource *res = BufferFor(c, view->buf, &offset, true);
      if (!res)
         return -2;
      std::vector<uint8_t> chunk;
      for (const SunxiD12Rect &r : parts) {
         uint64_t at = (uint64_t)r.left * size, end = (uint64_t)r.right * size;
         if (pipe->clear_buffer && end - at >= 4096 && size != 12) {
            pipe->clear_buffer(pipe, res, (unsigned)(offset + at), (unsigned)(end - at), element, (int)size);
            continue;
         }
         const uint64_t step = MIN2(end - at, (uint64_t)size * 4096);
         if (chunk.size() < step) {
            chunk.resize((size_t)step);
            for (size_t i = 0; i < step; ++i)
               chunk[i] = element[i % size];
         }
         for (; at < end; at += step)
            WriteBuffer(pipe, res, offset + at, MIN2(step, end - at), chunk.data());
      }
      return 0;
   }

   D12Texture *t = GetTexture(c, view->tex.tex);
   if (!t)
      return -2;
   t->gpu_newer = true;
   UnbindBoundFb(c);
   const enum pipe_format f = ViewFormat(*t, view->tex.dxgi_format, NULL);
   const unsigned size = ClearElement(f, is_float != 0, values, element);
   const unsigned level = MIN2(view->tex.first_mip, t->id.mips - 1u);
   const unsigned w = u_minify(t->id.width, level), h = t->id.type == 1u ? 1u : u_minify(t->id.height, level);
   std::vector<SunxiD12Rect> parts;
   if (!ClipRects(num_rects, rects, w, h, &parts))
      parts.push_back({ 0, 0, (int32_t)w, (int32_t)h });
   unsigned first, last;
   ViewLayers(*t, view->tex, level, &first, &last);
   for (const SunxiD12Rect &r : parts) {
      const unsigned rw = r.right - r.left, rh = r.bottom - r.top;
      std::vector<uint8_t> data((size_t)rw * rh * size);
      for (size_t i = 0; i < data.size(); i += size)
         memcpy(&data[i], element, size);
      for (unsigned l = first; l <= last; ++l) {
         struct pipe_box box;
         u_box_2d_zslice(r.left, r.top, (int)l, rw, rh, &box);
         pipe->texture_subdata(pipe, t->res, level, PIPE_MAP_WRITE, &box, data.data(), rw * size, rw * rh * size);
      }
   }
   return 0;
}

/* ---- Copies ---- */

extern "C" int __stdcall SunxiD12CopyBuffer(void *ctx, const SunxiD12BufView *dst, const SunxiD12BufView *src)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !dst || !src || !dst->base || !src->base)
      return -1;
   const uint64_t bytes = MIN2(dst->bytes, src->bytes);
   if (!bytes)
      return 0;
   if (dst->offset + bytes > dst->base_bytes || src->offset + bytes > src->base_bytes)
      return -2;
   D12Lock lock(c);
   struct pipe_context *pipe = c->pipe;
   FinishShaderWrites(c);
   D12Buffer *from = src->kind == SUNXI_D12_MEM_DEFAULT ? GetBuffer(c, src->base, src->base_bytes) : NULL;
   if (src->kind == SUNXI_D12_MEM_DEFAULT && !from)
      return -3;
   const uint8_t *cpu = src->base + src->offset;
   if (dst->kind == SUNXI_D12_MEM_DEFAULT) {
      D12Buffer *to = GetBuffer(c, dst->base, dst->base_bytes);
      if (!to)
         return -3;
      if (from) {
         struct pipe_box box;
         u_box_1d((int)src->offset, (int)bytes, &box);
         pipe->resource_copy_region(pipe, to->res, 0, (unsigned)dst->offset, 0, 0, from->res, 0, &box);
      } else {
         WriteBuffer(pipe, to->res, dst->offset, bytes, cpu);
      }
      to->gpu_newer = true;
      return 0;
   }
   uint8_t *out = dst->base + dst->offset;
   if (from)
      pipe_buffer_read(pipe, from->res, (unsigned)src->offset, (unsigned)bytes, out);
   else
      memmove(out, cpu, (size_t)bytes);
   ForgetRanges(c, out, bytes);
   return 0;
}

/* Rows between memory and one plane of a packed depth and stencil image. */
static unsigned PlaneBytes(enum pipe_format format, unsigned plane)
{
   if (format == PIPE_FORMAT_Z24_UNORM_S8_UINT || format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
      return plane ? 1u : 4u;
   return util_format_get_blocksize(format);
}

static void PlaneRow(enum pipe_format format, unsigned plane, uint8_t *memory, uint8_t *image, unsigned width, bool toMemory)
{
   const unsigned size = util_format_get_blocksize(format);
   if (format == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
      for (unsigned x = 0; x < width; ++x) {
         uint32_t v;
         memcpy(&v, image + x * 4, 4);
         if (toMemory && plane) {
            memory[x] = v >> 24;
         } else if (toMemory) {
            v &= 0xffffffu;
            memcpy(memory + x * 4, &v, 4);
         } else {
            uint32_t m = 0;
            memcpy(&m, memory + x * (plane ? 1 : 4), plane ? 1 : 4);
            v = plane ? (v & 0xffffffu) | m << 24 : (v & 0xff000000u) | (m & 0xffffffu);
            memcpy(image + x * 4, &v, 4);
         }
      }
   } else if (format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
      for (unsigned x = 0; x < width; ++x) {
         uint8_t *p = image + x * 8 + (plane ? 4 : 0), *m = memory + x * (plane ? 1 : 4);
         memcpy(toMemory ? m : p, toMemory ? p : m, plane ? 1 : 4);
      }
   } else {
      memcpy(toMemory ? memory : image, toMemory ? image : memory, (size_t)width * size);
   }
}

extern "C" int __stdcall SunxiD12CopyTexture(void *ctx, const SunxiD12CopyDesc *d)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !d || !d->width || !d->height || !d->depth)
      return -1;
   D12Lock lock(c);
   struct pipe_context *pipe = c->pipe;
   const SunxiD12CopySide *sides[2] = { &d->dst, &d->src };
   for (const SunxiD12CopySide *s : sides) {
      if (!s->tex.key)
         continue;
      const enum pipe_format f = TextureFormat(s->tex);
      if (IsPlanar(s->tex.dxgi_format) || f == PIPE_FORMAT_NONE || sunxi_bc_decoded_format(f) != PIPE_FORMAT_NONE)
         return 1;
   }
   FinishShaderWrites(c);
   UnbindBoundFb(c);
   D12Texture *image[2] = {};
   unsigned level[2] = {}, layer[2] = {}, plane[2] = {};
   for (unsigned i = 0; i < 2; ++i) {
      if (!sides[i]->tex.key)
         continue;
      image[i] = GetTexture(c, sides[i]->tex);
      if (!image[i])
         return -2;
      const unsigned layers = sides[i]->tex.type == 3u ? 1u : sides[i]->tex.depth_or_array, mips = sides[i]->tex.mips;
      level[i] = sides[i]->subresource % mips;
      layer[i] = sides[i]->subresource / mips % layers;
      plane[i] = sides[i]->subresource / (mips * layers);
   }
   D12Texture *dst = image[0], *src = image[1];
   if (dst)
      dst->gpu_newer = true;
   if (dst && src) {
      struct pipe_box box;
      u_box_3d(d->src.x, d->src.y, d->src.z + layer[1], d->width, d->height, d->depth, &box);
      pipe->resource_copy_region(pipe, dst->res, level[0], d->dst.x, d->dst.y, d->dst.z + layer[0], src->res, level[1], &box);
      return 0;
   }
   if (!dst && !src)
      return -1;

   /* Between an image and rows in a buffer. */
   const bool toMemory = src != NULL;
   D12Texture *t = toMemory ? src : dst;
   const SunxiD12CopySide &ts = toMemory ? d->src : d->dst, &bs = toMemory ? d->dst : d->src;
   const unsigned k = toMemory ? 1 : 0;
   const enum pipe_format format = t->res->format;
   const bool packed = PlaneBytes(format, plane[k]) != util_format_get_blocksize(format) || format == PIPE_FORMAT_Z24_UNORM_S8_UINT;
   const size_t rowBytes = (size_t)d->width * PlaneBytes(format, plane[k]);
   const size_t total = (size_t)(d->depth - 1) * bs.slice_pitch + (size_t)(d->height - 1) * bs.row_pitch + rowBytes;
   if (bs.buf.offset + total > bs.buf.base_bytes)
      return -2;
   uint8_t *memory = bs.buf.base + bs.buf.offset;
   std::vector<uint8_t> temporary;
   D12Buffer *b = NULL;
   if (bs.buf.kind == SUNXI_D12_MEM_DEFAULT) {
      b = GetBuffer(c, bs.buf.base, bs.buf.base_bytes);
      if (!b)
         return -2;
      temporary.resize(total);
      memory = temporary.data();
      /* Also for writing: what is between the rows stays. */
      pipe_buffer_read(pipe, b->res, (unsigned)bs.buf.offset, (unsigned)total, memory);
   }
   struct pipe_box box;
   u_box_3d(ts.x, ts.y, ts.z + layer[k], d->width, d->height, d->depth, &box);
   if (!toMemory && !packed) {
      pipe->texture_subdata(pipe, t->res, level[k], PIPE_MAP_WRITE, &box, memory, bs.row_pitch, bs.slice_pitch);
      return 0;
   }
   for (uint32_t z = 0; z < d->depth; ++z) {
      box.z = (int)(ts.z + layer[k] + z);
      box.depth = 1;
      struct pipe_transfer *xfer = NULL;
      uint8_t *map = (uint8_t *)pipe->texture_map(pipe, t->res, level[k], toMemory ? PIPE_MAP_READ : PIPE_MAP_READ_WRITE, &box, &xfer);
      if (!map || !xfer)
         return -3;
      for (uint32_t y = 0; y < d->height; ++y)
         PlaneRow(format, plane[k], memory + (size_t)z * bs.slice_pitch + (size_t)y * bs.row_pitch,
                  map + (size_t)y * xfer->stride, d->width, toMemory);
      pipe->texture_unmap(pipe, xfer);
   }
   if (toMemory && b) {
      WriteBuffer(pipe, b->res, bs.buf.offset, total, memory);
      b->gpu_newer = true;
   } else if (toMemory) {
      ForgetRanges(c, memory, total);
   }
   return 0;
}

extern "C" int __stdcall SunxiD12Resolve(void *ctx, const SunxiD12ResolveDesc *d)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !d)
      return -1;
   D12Lock lock(c);
   FinishShaderWrites(c);
   UnbindBoundFb(c);
   D12Texture *dst = GetTexture(c, d->dst), *src = GetTexture(c, d->src);
   if (!dst || !src)
      return -2;
   dst->gpu_newer = true;
   struct pipe_blit_info blit;
   memset(&blit, 0, sizeof blit);
   blit.src.resource = src->res;
   blit.src.format = ViewFormat(*src, d->dxgi_format, NULL);
   blit.src.level = d->src_subresource % d->src.mips;
   u_box_2d_zslice(d->src_x, d->src_y, d->src_subresource / d->src.mips % d->src.depth_or_array, d->width, d->height, &blit.src.box);
   blit.dst.resource = dst->res;
   blit.dst.format = ViewFormat(*dst, d->dxgi_format, NULL);
   blit.dst.level = d->dst_subresource % d->dst.mips;
   u_box_2d_zslice(d->dst_x, d->dst_y, d->dst_subresource / d->dst.mips % d->dst.depth_or_array, d->width, d->height, &blit.dst.box);
   blit.mask = util_format_is_depth_or_stencil(src->res->format) ? PIPE_MASK_Z : PIPE_MASK_RGBA;
   blit.filter = PIPE_TEX_FILTER_NEAREST;
   struct pipe_resource *between = NULL;
   if (!(dst->res->bind & (PIPE_BIND_RENDER_TARGET | PIPE_BIND_DEPTH_STENCIL))) {
      /* The driver resolves by drawing: into an image of its own first. */
      struct pipe_resource templ = *dst->res;
      memset(&templ.reference, 0, sizeof templ.reference);
      templ.next = NULL;
      templ.target = PIPE_TEXTURE_2D;
      templ.width0 = d->width;
      templ.height0 = d->height;
      templ.depth0 = templ.array_size = 1;
      templ.last_level = 0;
      templ.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
      templ.flags = 0;
      between = c->screen->resource_create(c->screen, &templ);
      if (!between)
         return -3;
      blit.dst.resource = between;
      blit.dst.level = 0;
      u_box_2d(0, 0, d->width, d->height, &blit.dst.box);
   }
   c->pipe->blit(c->pipe, &blit);
   if (between) {
      struct pipe_box box;
      u_box_2d(0, 0, d->width, d->height, &box);
      c->pipe->resource_copy_region(c->pipe, dst->res, d->dst_subresource % d->dst.mips, d->dst_x, d->dst_y,
                                    d->dst_subresource / d->dst.mips % d->dst.depth_or_array, between, 0, &box);
      pipe_resource_reference(&between, NULL);
   }
   return 0;
}

/* ---- Queries ---- */

extern "C" void *__stdcall SunxiD12QueryCreate(void *ctx, uint32_t type)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c)
      return NULL;
   D12Lock lock(c);
   return c->pipe->create_query(c->pipe, type == SUNXI_D12_QUERY_STREAM_OUT ? PIPE_QUERY_SO_STATISTICS : PIPE_QUERY_OCCLUSION_COUNTER, 0);
}

extern "C" void __stdcall SunxiD12QueryDestroy(void *ctx, void *query)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !query)
      return;
   D12Lock lock(c);
   c->pipe->destroy_query(c->pipe, (struct pipe_query *)query);
}

extern "C" void __stdcall SunxiD12QueryBegin(void *ctx, void *query)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !query)
      return;
   D12Lock lock(c);
   c->pipe->begin_query(c->pipe, (struct pipe_query *)query);
}

extern "C" void __stdcall SunxiD12QueryEnd(void *ctx, void *query)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !query)
      return;
   D12Lock lock(c);
   c->pipe->end_query(c->pipe, (struct pipe_query *)query);
}

extern "C" int __stdcall SunxiD12QueryResult(void *ctx, void *query, uint64_t results[2])
{
   results[0] = results[1] = 0;
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !query)
      return -1;
   D12Lock lock(c);
   union pipe_query_result r;
   memset(&r, 0, sizeof r);
   if (!c->pipe->get_query_result(c->pipe, (struct pipe_query *)query, true, &r))
      return -2;
   results[0] = r.so_statistics.num_primitives_written;   /* also u64 */
   results[1] = r.so_statistics.primitives_storage_needed;
   return 0;
}

/* ---- Between command lists and the CPU ---- */

extern "C" void __stdcall SunxiD12Barrier(void *ctx)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c)
      return;
   D12Lock lock(c);
   FinishShaderWrites(c);
}

extern "C" void __stdcall SunxiD12EndExecute(void *ctx)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c)
      return;
   D12Lock lock(c);
   FinishShaderWrites(c);
   for (auto &r : c->ranges)
      pipe_resource_reference(&r.second.res, NULL);
   c->ranges.clear();
   for (auto it = c->mirrors.begin(); it != c->mirrors.end();) {
      D12Mirror &m = it->second;
      if (m.gpu_wrote) {
         pipe_buffer_read(c->pipe, m.res, 0, (unsigned)it->first.second, m.shadow.data());
         memcpy((uint8_t *)it->first.first, m.shadow.data(), (size_t)it->first.second);
         m.gpu_wrote = false;
      }
      if (c->execution - m.execution > kMirrorLife) {
         pipe_resource_reference(&m.res, NULL);
         it = c->mirrors.erase(it);
      } else {
         ++it;
      }
   }
   ++c->execution;
   c->pipe->flush(c->pipe, NULL, PIPE_FLUSH_ASYNC);
}

extern "C" int __stdcall SunxiPvrD12SyncCpu(void *ctx, void *cpu_ptr, uint32_t invalidate_after)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !cpu_ptr)
      return -1;
   D12Lock lock(c);
   bool known = false;
   for (auto &t : c->textures) {
      if (t.id.key != cpu_ptr)
         continue;
      known = true;
      if (t.gpu_newer || t.imported)
         ReadTexture(c, t);
      t.gpu_newer = false;
      t.cpu_newer = (t.cpu_newer || invalidate_after) && !t.imported;
   }
   if (!known && invalidate_after)
      c->cpu_written.insert(cpu_ptr);
   if (D12Buffer *b = FindBuffer(c, cpu_ptr)) {
      if (b->gpu_newer) {
         FinishShaderWrites(c);
         pipe_buffer_read(c->pipe, b->res, 0, (unsigned)b->bytes, b->base);
      }
      b->gpu_newer = false;
      b->cpu_newer = b->cpu_newer || invalidate_after;
   }
   return 0;
}

extern "C" void __stdcall SunxiD12Evict(void *ctx, void *cpu_ptr, uint64_t bytes, const SunxiD12Tex *tex)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !cpu_ptr)
      return;
   D12Lock lock(c);
   uint8_t *from = (uint8_t *)cpu_ptr, *to = from + bytes;
   for (auto it = c->textures.begin(); it != c->textures.end();) {
      uint8_t *key = (uint8_t *)it->id.key;
      if (tex ? !SameTexture(it->id, *tex) : key < from || key >= to) {
         ++it;
         continue;
      }
      UnbindBoundFb(c);
      DropTexture(*it);
      it = c->textures.erase(it);
   }
   if (tex)
      return;
   for (auto it = c->cpu_written.begin(); it != c->cpu_written.end();)
      it = *it >= from && *it < to ? c->cpu_written.erase(it) : std::next(it);
   for (auto it = c->buffers.lower_bound(from); it != c->buffers.end() && it->first < to;) {
      pipe_resource_reference(&it->second.res, NULL);
      it = c->buffers.erase(it);
   }
   for (auto it = c->mirrors.lower_bound(D12RangeKey(from, 0)); it != c->mirrors.end() && it->first.first < to;) {
      pipe_resource_reference(&it->second.res, NULL);
      it = c->mirrors.erase(it);
   }
}

/* DiscardResource: a tile-based GPU need not load or store what it holds. */
extern "C" void __stdcall SunxiPvrD12InvalidateTex(void *ctx, void *cpu_ptr)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !cpu_ptr)
      return;
   D12Lock lock(c);
   D12Texture *t = FindTexture(c, cpu_ptr);
   if (t && c->pipe->invalidate_resource)
      c->pipe->invalidate_resource(c->pipe, t->res);
}

/* ---- Surfaces shared between processes and shown ---- */

static SunxiD12Tex SharedTexture(void *cpu_ptr, uint32_t width, uint32_t height, uint32_t row_pitch, uint32_t dxgi_format)
{
   SunxiD12Tex id = {};
   id.key = cpu_ptr;
   id.type = 2;
   id.width = width;
   id.height = height;
   id.depth_or_array = id.mips = id.samples = 1;
   id.dxgi_format = dxgi_format;
   id.flags = SUNXI_D12_TEX_RENDER_TARGET | SUNXI_D12_TEX_SHARED;
   id.row_pitch = row_pitch;
   id.alloc_bytes = (uint64_t)row_pitch * height;
   return id;
}

extern "C" int __stdcall SunxiPvrD12ShareExport(
   void *ctx, void *cpu_ptr, uint64_t share_token,
   uint32_t width, uint32_t height, uint32_t row_pitch, uint32_t dxgi_format,
   uint32_t is_presentable)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !cpu_ptr || !share_token || !width || !height)
      return -1;
   if (!pvr_native_owns_screen(c->screen))
      return -2;
   D12Lock lock(c);
   D12Texture *t = GetTexture(c, SharedTexture(cpu_ptr, width, height, row_pitch, dxgi_format),
                              is_presentable ? SUNXI_D12_RESOURCE_FLAG_ENGINE : 0u);
   if (!t)
      return -3;
   UnbindBoundFb(c);
   if (!pvr_native_share_export(c->pipe, t->res, share_token))
      return -4;
   t->share_token = share_token;
   return 0;
}

extern "C" int __stdcall SunxiPvrD12ShareImport(
   void *ctx, void *cpu_ptr, uint64_t share_token,
   uint32_t width, uint32_t height, uint32_t share_pitch, uint32_t row_pitch,
   uint32_t dxgi_format)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !cpu_ptr || !share_token || !width || !height)
      return -1;
   if (!pvr_native_owns_screen(c->screen))
      return -2;
   D12Lock lock(c);
   D12Texture *old = FindTexture(c, cpu_ptr);
   if (old && old->imported && old->share_token == share_token)
      return 0;
   enum pipe_format fmt = FormatTranslate((DXGI_FORMAT)dxgi_format, false);
   if (fmt == PIPE_FORMAT_NONE)
      fmt = PIPE_FORMAT_B8G8R8A8_UNORM;
   const unsigned cpp = util_format_get_blocksize(fmt);
   struct pipe_resource templ = {};
   templ.target = PIPE_TEXTURE_2D;
   templ.format = fmt;
   templ.width0 = width;
   templ.height0 = height;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHARED | PIPE_BIND_LINEAR;
   templ.usage = PIPE_USAGE_DEFAULT;
   struct pipe_resource *res = pvr_native_share_import(c->screen, &templ, share_token,
                                                       share_pitch ? share_pitch : ((width * cpp + 63u) & ~63u));
   if (!res)
      return -3;
   for (auto it = c->textures.begin(); it != c->textures.end();) {
      if (it->id.key != cpu_ptr) {
         ++it;
         continue;
      }
      UnbindBoundFb(c);
      DropTexture(*it);
      it = c->textures.erase(it);
   }
   D12Texture t = {};
   t.id = SharedTexture(cpu_ptr, width, height, row_pitch ? row_pitch : ((width * cpp + 255u) & ~255u), dxgi_format);
   t.res = res;
   t.source = fmt;
   t.imported = true;
   t.share_token = share_token;
   c->textures.push_front(std::move(t));
   return 0;
}

/* 0: not possible, 1: *out_seq is the GPU's work to wait for, 2: done. */
extern "C" int __stdcall SunxiPvrD12Present(
   void *ctx, void *cpu_ptr, uint64_t share_token,
   uint32_t width, uint32_t height, uint32_t row_pitch, uint32_t dxgi_format,
   uint32_t force_wait, uint64_t *out_seq)
{
   if (out_seq)
      *out_seq = 0;
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !cpu_ptr || !share_token || !width || !height || !pvr_native_owns_screen(c->screen))
      return 0;
   D12Lock lock(c);
   FinishShaderWrites(c);
   UnbindBoundFb(c);
   D12Texture *t = FindTexture(c, cpu_ptr);
   if (!t || t->id.width != width || t->id.height != height || t->id.samples > 1u)
      t = GetTexture(c, SharedTexture(cpu_ptr, width, height, row_pitch, dxgi_format), SUNXI_D12_RESOURCE_FLAG_ENGINE);
   if (!t)
      return 0;
   if (t->cpu_newer) {
      UploadTexAllSubresources(c->pipe, *t);
      t->cpu_newer = false;
   }
   uint64_t seq = 0;
   if (!force_wait && pvr_native_share_flush(c->pipe, t->res, share_token, &seq)) {
      t->share_token = share_token;
      if (out_seq)
         *out_seq = seq;
      return 1;
   }
   if (pvr_native_share_export(c->pipe, t->res, share_token) && pvr_native_share_present(c->pipe, t->res)) {
      t->share_token = share_token;
      return 2;
   }
   return 0;
}

extern "C" int pvr_native_os_process_gpu_priority(void);

extern "C" void __stdcall SunxiPvrD12DestroyContext(void *ctx)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c)
      return;
   struct pipe_context *pipe = c->pipe;
   if (pipe) {
      UnbindBoundFb(c);
      for (auto &t : c->textures)
         DropTexture(t);
      for (auto &b : c->buffers)
         pipe_resource_reference(&b.second.res, NULL);
      for (auto &r : c->ranges)
         pipe_resource_reference(&r.second.res, NULL);
      for (auto &m : c->mirrors)
         pipe_resource_reference(&m.second.res, NULL);
      for (auto &v : c->null_views)
         pipe_sampler_view_reference(&v, NULL);
      for (auto &s : c->so)
         pipe_so_target_reference(&s, NULL);
      pipe_resource_reference(&c->zero, NULL);
      for (auto &e : c->rast_cache)
         if (e.valid) pipe->delete_rasterizer_state(pipe, e.cso);
      for (auto &e : c->blend_cache)
         if (e.valid) pipe->delete_blend_state(pipe, e.cso);
      for (auto &e : c->dsa_cache)
         if (e.valid) pipe->delete_depth_stencil_alpha_state(pipe, e.cso);
      for (auto &e : c->samp_cache)
         if (e.valid) pipe->delete_sampler_state(pipe, e.cso);
      for (auto &e : c->velem_cache)
         if (e.valid) pipe->delete_vertex_elements_state(pipe, e.cso);
      if (c->sampler_linear)
         pipe->delete_sampler_state(pipe, c->sampler_linear);
      if (c->empty_fs)
         pipe->delete_fs_state(pipe, c->empty_fs);
      pipe->destroy(pipe);
   }
   if (c->screen)
      c->screen->destroy(c->screen);
   DeleteCriticalSection(&c->lock);
   delete c;
}

extern "C" int __stdcall SunxiPvrD12CreateContext(void **outCtx)
{
   if (!outCtx)
      return -1;
   *outCtx = NULL;
   auto *c = new (std::nothrow) PvrD12Ctx();
   if (!c)
      return -1;
   InitializeCriticalSection(&c->lock);
   c->execution = 1;
   c->screen = d3d10_create_screen();
   if (!c->screen || !pvr_native_owns_screen(c->screen)) {   /* not on the CPU: D3D12 has WARP for that */
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: D3D12 needs the GPU, got %s\n", GetCurrentProcessId(),
                         c->screen ? c->screen->get_name(c->screen) : "no screen");
      SunxiPvrD12DestroyContext(c);
      return -2;
   }
   const int gpuPrio = pvr_native_os_process_gpu_priority();
   c->pipe = c->screen->context_create(c->screen, NULL, gpuPrio > 0 ? PIPE_CONTEXT_HIGH_PRIORITY :
                                                        gpuPrio < 0 ? PIPE_CONTEXT_LOW_PRIORITY : 0u);
   if (!c->pipe) {
      SunxiPvrD12DestroyContext(c);
      return -3;
   }
   struct pipe_context *pipe = c->pipe;
   struct pipe_sampler_state samp;
   memset(&samp, 0, sizeof samp);
   samp.seamless_cube_map = 1;
   samp.wrap_s = samp.wrap_t = samp.wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   samp.min_img_filter = samp.mag_img_filter = PIPE_TEX_FILTER_LINEAR;
   samp.min_mip_filter = PIPE_TEX_MIPFILTER_LINEAR;
   samp.max_lod = 3.402823466e+38f;
   c->sampler_linear = pipe->create_sampler_state(pipe, &samp);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, c->screen->nir_options[MESA_SHADER_FRAGMENT], "no pixel shader");
   nir_shader_gather_info(b.shader, b.impl);
   struct pipe_shader_state fs;
   memset(&fs, 0, sizeof fs);
   fs.type = PIPE_SHADER_IR_NIR;
   fs.ir.nir = b.shader;
   c->empty_fs = pipe->create_fs_state(pipe, &fs);

   const std::vector<uint8_t> zeros(65536);
   c->zero = CreateBuffer(pipe, zeros.size());
   if (!c->zero || !c->empty_fs || !c->sampler_linear) {
      SunxiPvrD12DestroyContext(c);
      return -4;
   }
   WriteBuffer(pipe, c->zero, 0, zeros.size(), zeros.data());
   *outCtx = c;
   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: SunxiPvrD12CreateContext OK screen=%s\n",
                      GetCurrentProcessId(), c->screen->get_name(c->screen));
   return 0;
}

static void LowerD3d12RobustSsbo(struct nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      std::vector<nir_intrinsic_instr *> loads;
      std::vector<nir_intrinsic_instr *> stores;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic) continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_ssbo) loads.push_back(intr);
            else if (intr->intrinsic == nir_intrinsic_store_ssbo) stores.push_back(intr);
         }
      }
      if (loads.empty() && stores.empty()) continue;

      nir_builder b = nir_builder_create(impl);
      for (nir_intrinsic_instr *intr : loads) {
         const unsigned accessBytes = (intr->def.num_components * intr->def.bit_size) / 8u;
         if (!accessBytes) continue;
         b.cursor = nir_before_instr(&intr->instr);
         nir_def *sz = nir_get_ssbo_size(&b, 32, intr->src[0].ssa);
         nir_def *ok = nir_iand(&b,
            nir_uge_imm(&b, sz, accessBytes),
            nir_uge(&b, nir_iadd_imm(&b, sz, -(int)accessBytes), intr->src[1].ssa));
         b.cursor = nir_after_instr(&intr->instr);
         nir_def *zero = nir_imm_zero(&b, intr->def.num_components, intr->def.bit_size);
         nir_def *sel = nir_bcsel(&b, ok, &intr->def, zero);
         nir_def_rewrite_uses_after(&intr->def, sel);
      }
      for (nir_intrinsic_instr *intr : stores) {
         const unsigned accessBytes = (nir_src_num_components(intr->src[0]) * nir_src_bit_size(intr->src[0])) / 8u;
         if (!accessBytes) continue;
         b.cursor = nir_before_instr(&intr->instr);
         nir_def *sz = nir_get_ssbo_size(&b, 32, intr->src[1].ssa);
         nir_def *ok = nir_iand(&b,
            nir_uge_imm(&b, sz, accessBytes),
            nir_uge(&b, nir_iadd_imm(&b, sz, -(int)accessBytes), intr->src[2].ssa));
         nir_push_if(&b, ok);
         nir_instr_remove(&intr->instr);
         nir_builder_instr_insert(&b, &intr->instr);
         nir_pop_if(&b, NULL);
      }
      nir_progress(true, impl, nir_metadata_none);
   }
}

/* ============================================================================
 * Layer 2: Persistent D3D12 DXBC/DXIL -> NIR + Bindings Disk & RAM Cache
 * ============================================================================ */

static constexpr uint32_t kD12NirCacheMagic   = 0x4E445853u; /* 'SXDN' */
static constexpr uint32_t kD12NirCacheVersion = 2u;
static constexpr uint32_t kD12NirCacheMaxSize = 1024u * 1024u;
static constexpr size_t   kD12NirRamSlots     = 128u;

struct D12NirCacheHdr {
   uint32_t magic;
   uint32_t version;
   uint64_t build_stamp;
   uint32_t bindings_size;
   uint32_t nir_size;
   blake3_hash payload_hash;
};

struct D12NirRamEntry {
   bool valid;
   blake3_hash key;
   uint64_t lru;
   struct dxbc_nir_bindings bindings;
   uint32_t nir_size;
   uint8_t *nir_bytes;
};

static SRWLOCK g_d12_nir_lock = SRWLOCK_INIT;
static bool g_d12_nir_inited = false;
static bool g_d12_nir_disabled = false;
static uint64_t g_d12_nir_stamp = 0;
static wchar_t g_d12_nir_dir[MAX_PATH] = {};
static uint64_t g_d12_nir_lru = 0;
static D12NirRamEntry g_d12_nir_ram[kD12NirRamSlots] = {};
static uint64_t g_d12_nir_hits = 0;
static uint64_t g_d12_nir_misses = 0;
static uint64_t g_d12_nir_disk_hits = 0;

static uint64_t D12NirComputeModuleStamp()
{
   HMODULE mod = NULL;
   if (GetModuleHandleExW(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
          reinterpret_cast<LPCWSTR>(&D12NirComputeModuleStamp), &mod) && mod) {
      const auto *dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(mod);
      if (dos->e_magic == IMAGE_DOS_SIGNATURE) {
         const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(
            reinterpret_cast<const uint8_t *>(mod) + dos->e_lfanew);
         if (nt->Signature == IMAGE_NT_SIGNATURE) {
            return ((uint64_t)nt->FileHeader.TimeDateStamp << 32) |
                   (uint64_t)nt->OptionalHeader.SizeOfImage;
         }
      }
   }
   return 0x5358444E00000001ULL;
}

static void D12NirEnsureDirTree(const wchar_t *path)
{
   wchar_t tmp[MAX_PATH];
   size_t len = wcslen(path);
   if (!len || len >= MAX_PATH) return;
   memcpy(tmp, path, (len + 1) * sizeof(wchar_t));
   for (size_t i = 3; i < len; ++i) {
      if (tmp[i] == L'\\' || tmp[i] == L'/') {
         wchar_t saved = tmp[i];
         tmp[i] = L'\0';
         CreateDirectoryW(tmp, NULL);
         tmp[i] = saved;
      }
   }
   CreateDirectoryW(tmp, NULL);
}

static void D12NirClearDir(const wchar_t *dir)
{
   if (!dir || !dir[0]) return;
   wchar_t pat[MAX_PATH];
   _snwprintf(pat, MAX_PATH, L"%ls\\*", dir);
   WIN32_FIND_DATAW fd;
   HANDLE h = FindFirstFileW(pat, &fd);
   if (h == INVALID_HANDLE_VALUE) return;
   do {
      if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0)
         continue;
      wchar_t sub[MAX_PATH];
      _snwprintf(sub, MAX_PATH, L"%ls\\%ls", dir, fd.cFileName);
      if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
         D12NirClearDir(sub);
         RemoveDirectoryW(sub);
      } else {
         DeleteFileW(sub);
      }
   } while (FindNextFileW(h, &fd));
   FindClose(h);
}

static void D12NirInitLocked()
{
   if (g_d12_nir_inited) return;
   g_d12_nir_inited = true;
   g_d12_nir_stamp = D12NirComputeModuleStamp();

   wchar_t envBuf[MAX_PATH];
   DWORD n = GetEnvironmentVariableW(L"SUNXI_NO_SHADER_CACHE", envBuf, MAX_PATH);
   if (n > 0 && envBuf[0] == L'1') {
      g_d12_nir_disabled = true;
      return;
   }
#if defined(MESA_DEBUG) && MESA_DEBUG
   if (GetFileAttributesW(L"C:\\ProgramData\\sunxi\\noshadercache") != INVALID_FILE_ATTRIBUTES) {
      g_d12_nir_disabled = true;
      return;
   }
#endif

   g_d12_nir_dir[0] = L'\0';
   n = GetEnvironmentVariableW(L"SUNXI_SHADER_CACHE_DIR", envBuf, MAX_PATH - 16);
   if (n > 0 && n < MAX_PATH - 16) {
      _snwprintf(g_d12_nir_dir, MAX_PATH, L"%ls\\d12nir", envBuf);
   } else {
      n = GetEnvironmentVariableW(L"LOCALAPPDATA", envBuf, MAX_PATH - 36);
      if (n > 0 && n < MAX_PATH - 36) {
         _snwprintf(g_d12_nir_dir, MAX_PATH, L"%ls\\SunxiGpu\\ShaderCache\\d12nir", envBuf);
      } else {
         n = GetTempPathW(MAX_PATH - 36, envBuf);
         if (n > 0 && n < MAX_PATH - 36) {
            if (envBuf[n - 1] == L'\\') envBuf[n - 1] = L'\0';
            _snwprintf(g_d12_nir_dir, MAX_PATH, L"%ls\\SunxiGpu\\ShaderCache\\d12nir", envBuf);
         }
      }
   }
   if (g_d12_nir_dir[0])
      D12NirEnsureDirTree(g_d12_nir_dir);
}

static void D12NirMakePath(const wchar_t *root, const blake3_hash key,
                           wchar_t bucket[MAX_PATH], wchar_t path[MAX_PATH])
{
   char hex[BLAKE3_HEX_LEN];
   wchar_t whex[BLAKE3_HEX_LEN];
   _mesa_blake3_format(hex, key);
   for (int i = 0; i < 64; ++i) whex[i] = (wchar_t)(unsigned char)hex[i];
   whex[64] = L'\0';
   _snwprintf(bucket, MAX_PATH, L"%ls\\%lc%lc", root, whex[0], whex[1]);
   _snwprintf(path, MAX_PATH, L"%ls\\%lc%lc\\%ls.nir", root, whex[0], whex[1], whex);
}

static void D12NirRamInsertLocked(const blake3_hash key, const struct dxbc_nir_bindings *bindings,
                                  const uint8_t *nirBytes, uint32_t nirSize)
{
   if (!nirBytes || !nirSize || nirSize > 256u * 1024u) return;
   size_t victim = 0;
   uint64_t oldest = UINT64_MAX;
   for (size_t i = 0; i < kD12NirRamSlots; ++i) {
      if (g_d12_nir_ram[i].valid && memcmp(g_d12_nir_ram[i].key, key, sizeof(blake3_hash)) == 0) {
         g_d12_nir_ram[i].lru = ++g_d12_nir_lru;
         return;
      }
      if (!g_d12_nir_ram[i].valid) { victim = i; oldest = 0; }
      else if (g_d12_nir_ram[i].lru < oldest) { oldest = g_d12_nir_ram[i].lru; victim = i; }
   }
   uint8_t *copy = (uint8_t *)malloc(nirSize);
   if (!copy) return;
   memcpy(copy, nirBytes, nirSize);
   free(g_d12_nir_ram[victim].nir_bytes);
   g_d12_nir_ram[victim].valid = true;
   memcpy(g_d12_nir_ram[victim].key, key, sizeof(blake3_hash));
   g_d12_nir_ram[victim].lru = ++g_d12_nir_lru;
   g_d12_nir_ram[victim].bindings = *bindings;
   g_d12_nir_ram[victim].nir_size = nirSize;
   g_d12_nir_ram[victim].nir_bytes = copy;
}

static struct nir_shader *D12NirCacheLookup(const blake3_hash key,
                                            const nir_shader_compiler_options *opts,
                                            struct dxbc_nir_bindings *outBindings)
{
   wchar_t root[MAX_PATH] = {};
   uint64_t stamp = 0;
   AcquireSRWLockExclusive(&g_d12_nir_lock);
   D12NirInitLocked();
   if (g_d12_nir_disabled) {
      ReleaseSRWLockExclusive(&g_d12_nir_lock);
      return NULL;
   }
   for (size_t i = 0; i < kD12NirRamSlots; ++i) {
      if (g_d12_nir_ram[i].valid && memcmp(g_d12_nir_ram[i].key, key, sizeof(blake3_hash)) == 0) {
         g_d12_nir_ram[i].lru = ++g_d12_nir_lru;
         struct blob_reader reader;
         blob_reader_init(&reader, g_d12_nir_ram[i].nir_bytes, g_d12_nir_ram[i].nir_size);
         struct nir_shader *nir = nir_deserialize(NULL, opts, &reader);
         if (nir && !reader.overrun) {
            *outBindings = g_d12_nir_ram[i].bindings;
            g_d12_nir_hits++;
            ReleaseSRWLockExclusive(&g_d12_nir_lock);
            return nir;
         }
         if (nir) ralloc_free(nir);
         break;
      }
   }
   wcsncpy(root, g_d12_nir_dir, MAX_PATH - 1);
   stamp = g_d12_nir_stamp;
   ReleaseSRWLockExclusive(&g_d12_nir_lock);

   if (!root[0]) return NULL;
   wchar_t bucket[MAX_PATH], path[MAX_PATH];
   D12NirMakePath(root, key, bucket, path);
   HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                          NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
   if (h == INVALID_HANDLE_VALUE) return NULL;

   LARGE_INTEGER fsz = {};
   if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart < (LONGLONG)sizeof(D12NirCacheHdr) ||
       fsz.QuadPart > (LONGLONG)(sizeof(D12NirCacheHdr) + sizeof(struct dxbc_nir_bindings) + kD12NirCacheMaxSize)) {
      CloseHandle(h);
      return NULL;
   }
   uint8_t *buf = (uint8_t *)malloc((size_t)fsz.QuadPart);
   if (!buf) { CloseHandle(h); return NULL; }
   DWORD got = 0;
   BOOL ok = ReadFile(h, buf, (DWORD)fsz.QuadPart, &got, NULL);
   CloseHandle(h);
   if (!ok || got != (DWORD)fsz.QuadPart) {
      free(buf);
      return NULL;
   }

   const auto *hdr = reinterpret_cast<const D12NirCacheHdr *>(buf);
   const size_t expected = sizeof(*hdr) + sizeof(struct dxbc_nir_bindings) + hdr->nir_size;
   if (hdr->magic != kD12NirCacheMagic || hdr->version != kD12NirCacheVersion ||
       hdr->build_stamp != stamp || hdr->bindings_size != sizeof(struct dxbc_nir_bindings) ||
       !hdr->nir_size || hdr->nir_size > kD12NirCacheMaxSize || expected != (size_t)got) {
      free(buf);
      return NULL;
   }
   blake3_hash checkHash;
   _mesa_blake3_compute(buf + sizeof(*hdr), expected - sizeof(*hdr), checkHash);
   if (memcmp(checkHash, hdr->payload_hash, sizeof(blake3_hash)) != 0) {
      free(buf);
      return NULL;
   }

   const auto *savedBindings = reinterpret_cast<const struct dxbc_nir_bindings *>(buf + sizeof(*hdr));
   const uint8_t *nirPtr = buf + sizeof(*hdr) + sizeof(struct dxbc_nir_bindings);
   struct blob_reader reader;
   blob_reader_init(&reader, nirPtr, hdr->nir_size);
   struct nir_shader *nir = nir_deserialize(NULL, opts, &reader);
   if (!nir || reader.overrun) {
      if (nir) ralloc_free(nir);
      free(buf);
      return NULL;
   }

   *outBindings = *savedBindings;
   AcquireSRWLockExclusive(&g_d12_nir_lock);
   D12NirRamInsertLocked(key, savedBindings, nirPtr, hdr->nir_size);
   g_d12_nir_hits++;
   g_d12_nir_disk_hits++;
   ReleaseSRWLockExclusive(&g_d12_nir_lock);
   free(buf);
   return nir;
}

static void D12NirCacheStore(const blake3_hash key, const struct dxbc_nir_bindings *bindings,
                             const struct nir_shader *nir)
{
   if (!bindings || !nir) return;
   struct blob b;
   blob_init(&b);
   nir_serialize(&b, nir, false);
   if (b.out_of_memory || !b.size || b.size > kD12NirCacheMaxSize) {
      blob_finish(&b);
      return;
   }

   wchar_t root[MAX_PATH] = {};
   uint64_t stamp = 0;
   AcquireSRWLockExclusive(&g_d12_nir_lock);
   D12NirInitLocked();
   if (g_d12_nir_disabled) {
      ReleaseSRWLockExclusive(&g_d12_nir_lock);
      blob_finish(&b);
      return;
   }
   D12NirRamInsertLocked(key, bindings, b.data, (uint32_t)b.size);
   g_d12_nir_misses++;
   wcsncpy(root, g_d12_nir_dir, MAX_PATH - 1);
   stamp = g_d12_nir_stamp;
   ReleaseSRWLockExclusive(&g_d12_nir_lock);

   if (root[0]) {
      wchar_t bucket[MAX_PATH], path[MAX_PATH], tmpPath[MAX_PATH];
      D12NirMakePath(root, key, bucket, path);
      CreateDirectoryW(bucket, NULL);
      _snwprintf(tmpPath, MAX_PATH, L"%ls.%lu.%lu.tmp", path, GetCurrentProcessId(), GetCurrentThreadId());

      const size_t total = sizeof(D12NirCacheHdr) + sizeof(struct dxbc_nir_bindings) + b.size;
      uint8_t *buf = (uint8_t *)malloc(total);
      if (buf) {
         auto *hdr = reinterpret_cast<D12NirCacheHdr *>(buf);
         memset(hdr, 0, sizeof(*hdr));
         hdr->magic = kD12NirCacheMagic;
         hdr->version = kD12NirCacheVersion;
         hdr->build_stamp = stamp;
         hdr->bindings_size = (uint32_t)sizeof(struct dxbc_nir_bindings);
         hdr->nir_size = (uint32_t)b.size;
         memcpy(buf + sizeof(*hdr), bindings, sizeof(struct dxbc_nir_bindings));
         memcpy(buf + sizeof(*hdr) + sizeof(struct dxbc_nir_bindings), b.data, b.size);
         _mesa_blake3_compute(buf + sizeof(*hdr), total - sizeof(*hdr), hdr->payload_hash);

         HANDLE h = CreateFileW(tmpPath, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
         if (h != INVALID_HANDLE_VALUE) {
            DWORD written = 0;
            BOOL ok = WriteFile(h, buf, (DWORD)total, &written, NULL);
            CloseHandle(h);
            if (ok && written == (DWORD)total) {
               if (!MoveFileExW(tmpPath, path, MOVEFILE_REPLACE_EXISTING))
                  DeleteFileW(tmpPath);
            } else {
               DeleteFileW(tmpPath);
            }
         }
         free(buf);
      }
   }
   blob_finish(&b);
}

static void StreamOutput(const SunxiD12SoDesc *so, struct pipe_stream_output_info *info)
{
   unsigned at[SUNXI_D12_MAX_SO] = {};
   for (uint32_t i = 0; i < so->num_entries; ++i) {
      const SunxiD12SoEntry &e = so->entries[i];
      if (e.slot >= SUNXI_D12_MAX_SO || !e.mask)
         continue;
      const unsigned first = ffs(e.mask) - 1, count = util_last_bit(e.mask) - first;
      if (e.reg != ~0u && info->num_outputs < PIPE_MAX_SO_OUTPUTS) {
         struct pipe_stream_output &o = info->output[info->num_outputs++];
         o.register_index = e.reg;
         o.start_component = first;
         o.num_components = count;
         o.output_buffer = e.slot;
         o.dst_offset = at[e.slot];
         o.stream = e.stream;
      }
      at[e.slot] += count;
   }
   for (unsigned i = 0; i < SUNXI_D12_MAX_SO; ++i)
      info->stride[i] = i < so->num_strides && so->strides[i] ? so->strides[i] / 4 : at[i];
}

extern "C" int __stdcall SunxiD12CompileShader(
   void *ctx, uint32_t stage, const uint32_t *code, uint32_t codeBytes,
   const SunxiPvrD12SigEntry *inSigs, uint32_t numIn,
   const SunxiPvrD12SigEntry *outSigs, uint32_t numOut,
   const SunxiD12SoDesc *so, void **outShader, char *errBuf, uint32_t errCap)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !c->pipe || !code || codeBytes < 8 || !outShader) return -1;
   *outShader = NULL;

   mesa_shader_stage ms = MESA_SHADER_COMPUTE;
   if (stage == SUNXI_D12_STAGE_VS) ms = MESA_SHADER_VERTEX;
   else if (stage == SUNXI_D12_STAGE_PS) ms = MESA_SHADER_FRAGMENT;
   else if (stage == SUNXI_D12_STAGE_CS) ms = MESA_SHADER_COMPUTE;
   else if (stage == SUNXI_D12_STAGE_GS) ms = MESA_SHADER_GEOMETRY;
   else if (stage == SUNXI_D12_STAGE_HS) ms = MESA_SHADER_TESS_CTRL;
   else if (stage == SUNXI_D12_STAGE_DS) ms = MESA_SHADER_TESS_EVAL;
   else return -2;

   /* Stream output. The "geometry shader" of a pipeline without one is the code of
    * its vertex shader: the program type in the version token tells. */
   struct pipe_stream_output_info soInfo;
   memset(&soInfo, 0, sizeof soInfo);
   bool vertexSo = false;
   if (so) {
      vertexSo = stage == SUNXI_D12_STAGE_GS && code[0] >> 16 == 1u;
      if (vertexSo)
         ms = MESA_SHADER_VERTEX;
      StreamOutput(so, &soInfo);
   }

   EnterCriticalSection(&c->lock);

   std::vector<dxbc_nir_signature_entry> ins, outs, patches;
   ins.reserve(numIn);
   outs.reserve(numOut);
   for (uint32_t i = 0; i < numIn; ++i) {
      dxbc_nir_signature_entry e = { inSigs[i].system_value, inSigs[i].reg, inSigs[i].mask };
      if (inSigs[i].is_patch_const) patches.push_back(e);
      else ins.push_back(e);
   }
   for (uint32_t i = 0; i < numOut; ++i) {
      dxbc_nir_signature_entry e = { outSigs[i].system_value, outSigs[i].reg, outSigs[i].mask };
      if (outSigs[i].is_patch_const) patches.push_back(e);
      else outs.push_back(e);
   }

   struct dxbc_nir_bindings bindings;
   memset(&bindings, 0, sizeof bindings);
   struct dxbc_nir_input in;
   memset(&in, 0, sizeof in);
   in.code = code;
   in.have_signatures = (!ins.empty() || !outs.empty() || !patches.empty());
   in.inputs = ins.empty() ? NULL : ins.data();
   in.num_inputs = (unsigned)ins.size();
   in.outputs = outs.empty() ? NULL : outs.data();
   in.num_outputs = (unsigned)outs.size();
   in.patch_constants = patches.empty() ? NULL : patches.data();
   in.num_patch_constants = (unsigned)patches.size();
   in.options = c->screen->nir_options[ms];
   in.max_images = c->screen->shader_caps[ms].max_shader_images;
   in.max_ssbos = c->screen->shader_caps[ms].max_shader_buffers;
   in.max_threads_per_group = c->screen->compute_caps.max_threads_per_block;
   in.bindings = &bindings;
   if (so)
      in.stream_output = &soInfo;

   blake3_hash nirCacheKey;
   bool tryNirCache = false;
   {
      AcquireSRWLockExclusive(&g_d12_nir_lock);
      D12NirInitLocked();
      const uint64_t stamp = g_d12_nir_stamp;
      tryNirCache = !g_d12_nir_disabled;
      ReleaseSRWLockExclusive(&g_d12_nir_lock);
      if (tryNirCache) {
         struct mesa_blake3 bh;
         _mesa_blake3_init(&bh);
         _mesa_blake3_update(&bh, &kD12NirCacheMagic, sizeof(kD12NirCacheMagic));
         _mesa_blake3_update(&bh, &kD12NirCacheVersion, sizeof(kD12NirCacheVersion));
         _mesa_blake3_update(&bh, &stamp, sizeof(stamp));
         _mesa_blake3_update(&bh, &stage, sizeof(stage));
         _mesa_blake3_update(&bh, &codeBytes, sizeof(codeBytes));
         _mesa_blake3_update(&bh, code, codeBytes);
         _mesa_blake3_update(&bh, &soInfo, sizeof soInfo);
         _mesa_blake3_update(&bh, &numIn, sizeof(numIn));
         if (numIn && inSigs) _mesa_blake3_update(&bh, inSigs, numIn * sizeof(*inSigs));
         _mesa_blake3_update(&bh, &numOut, sizeof(numOut));
         if (numOut && outSigs) _mesa_blake3_update(&bh, outSigs, numOut * sizeof(*outSigs));
         _mesa_blake3_update(&bh, &in.max_images, sizeof(in.max_images));
         _mesa_blake3_update(&bh, &in.max_ssbos, sizeof(in.max_ssbos));
         _mesa_blake3_update(&bh, &in.max_threads_per_group, sizeof(in.max_threads_per_group));
         _mesa_blake3_final(&bh, nirCacheKey);
      }
   }

   struct nir_shader *nir = tryNirCache ? D12NirCacheLookup(nirCacheKey, in.options, &bindings) : NULL;
   if (!nir) {
      char why[256] = {};
      const bool isDxil =
         (codeBytes >= 24 && code[2] == 0x4C495844u /* 'DXIL' */) ||
         (codeBytes >= 32 && code[0] == 0x43425844u /* 'DXBC' */) ||
         (codeBytes >= 8  && code[0] == 0xDEC04342u /* 'BC\xC0\xDE' */);
      nir = isDxil
         ? dxil_nir_translate(&in, codeBytes, why, sizeof why)
         : dxbc_nir_translate(&in, why, sizeof why);
      if (!nir) {
         if (errBuf && errCap) snprintf(errBuf, errCap, "%s", why);
         sunxi_trace_printf("SUNXI_UMD: D12CompileShader(%s) stage=%u failed: %s\n",
                            isDxil ? "DXIL" : "DXBC", stage, why);
         LeaveCriticalSection(&c->lock);
         return -4;
      }
      /* D3D12 robustBufferAccess2 semantics: OOB SSBO reads return 0, OOB writes are dropped. */
      LowerD3d12RobustSsbo(nir);
      if (getenv("SUNXI_D3D12_DUMP_NIR"))
         nir_print_shader(nir, stderr);
      if (tryNirCache)
         D12NirCacheStore(nirCacheKey, &bindings, nir);
   }

   auto *sh = (PvrD12Shader *)calloc(1, sizeof(PvrD12Shader));
   if (!sh) {
      ralloc_free(nir);
      LeaveCriticalSection(&c->lock);
      return -5;
   }
   sh->stage = stage;
   sh->bindings = bindings;
   sh->vertex_so = vertexSo;
   sh->position_reg = -1;
   for (uint32_t i = 0; i < numOut; ++i)
      if (outSigs[i].system_value == 1 && !outSigs[i].is_patch_const)
         sh->position_reg = (int)outSigs[i].reg;
   sh->no_raster = so && so->rasterized_stream == ~0u;

   if (ms == MESA_SHADER_TESS_EVAL) {
      /* Domain shader tessellator metadata comes from the paired Hull shader;
       * defer create_tes_state to GetOrCreateTesCso() on first draw. */
      sh->nir = nir;
   } else {
      sh->nir = nir_shader_clone(NULL, nir);
      if (ms == MESA_SHADER_COMPUTE) {
         struct pipe_compute_state cs;
         memset(&cs, 0, sizeof cs);
         cs.ir_type = PIPE_SHADER_IR_NIR;
         cs.prog = nir;
         sh->cso = c->pipe->create_compute_state(c->pipe, &cs);
      } else {
         struct pipe_shader_state ps;
         memset(&ps, 0, sizeof ps);
         ps.type = PIPE_SHADER_IR_NIR;
         ps.ir.nir = nir;
         ps.stream_output = soInfo;
         if (ms == MESA_SHADER_VERTEX) sh->cso = c->pipe->create_vs_state(c->pipe, &ps);
         else if (ms == MESA_SHADER_FRAGMENT) sh->cso = c->pipe->create_fs_state(c->pipe, &ps);
         else if (ms == MESA_SHADER_GEOMETRY) sh->cso = c->pipe->create_gs_state ? c->pipe->create_gs_state(c->pipe, &ps) : NULL;
         else if (ms == MESA_SHADER_TESS_CTRL) sh->cso = c->pipe->create_tcs_state ? c->pipe->create_tcs_state(c->pipe, &ps) : NULL;
      }
      if (!sh->cso) {
         if (sh->nir) ralloc_free(sh->nir);
         free(sh);
         if (errBuf && errCap) snprintf(errBuf, errCap, "driver create_shader_state returned NULL");
         LeaveCriticalSection(&c->lock);
         return -6;
      }
   }

   NoteUses(sh);
   *outShader = sh;
   LeaveCriticalSection(&c->lock);
   return 0;
}

/* The vertex shader of a pipeline that has no geometry shader but stream output. */
extern "C" int __stdcall SunxiD12VertexStreamOut(void *ctx, const void *vertex, const SunxiD12SoDesc *so, void **out)
{
   auto *c = (PvrD12Ctx *)ctx;
   const auto *vs = (const PvrD12Shader *)vertex;
   *out = NULL;
   if (!c || !vs || !so || vs->stage != SUNXI_D12_STAGE_VS || !vs->nir)
      return -1;
   D12Lock lock(c);
   struct pipe_shader_state state;
   memset(&state, 0, sizeof state);
   state.type = PIPE_SHADER_IR_NIR;
   StreamOutput(so, &state.stream_output);
   nir_shader *nir = nir_shader_clone(NULL, vs->nir);
   char why[160] = "out of memory";
   if (!nir || !dxbc_nir_set_stream_output(nir, &state.stream_output, vs->position_reg, why, sizeof why)) {
      sunxi_trace_printf("SUNXI_UMD: D3D12 stream output of a vertex shader: %s\n", why);
      ralloc_free(nir);
      return -2;
   }
   auto *sh = (PvrD12Shader *)calloc(1, sizeof(PvrD12Shader));
   if (!sh) {
      ralloc_free(nir);
      return -3;
   }
   sh->stage = SUNXI_D12_STAGE_GS;
   sh->vertex_so = true;
   sh->no_raster = so->rasterized_stream == ~0u;
   sh->bindings = vs->bindings;
   sh->nir = nir_shader_clone(NULL, nir);
   NoteUses(sh);
   state.ir.nir = nir;
   sh->cso = c->pipe->create_vs_state(c->pipe, &state);
   if (!sh->cso) {
      ralloc_free(sh->nir);
      free(sh);
      return -4;
   }
   *out = sh;
   return 0;
}

extern "C" void __stdcall SunxiPvrD12DestroyShader(void *ctx, void *shader)
{
   auto *c = (PvrD12Ctx *)ctx;
   auto *sh = (PvrD12Shader *)shader;
   if (!c || !sh) return;
   EnterCriticalSection(&c->lock);
   if (c->pipe) {
      if (sh->cso) {
         if (sh->stage == SUNXI_D12_STAGE_CS) c->pipe->delete_compute_state(c->pipe, sh->cso);
         else if (sh->stage == SUNXI_D12_STAGE_VS || sh->vertex_so) c->pipe->delete_vs_state(c->pipe, sh->cso);
         else if (sh->stage == SUNXI_D12_STAGE_PS) c->pipe->delete_fs_state(c->pipe, sh->cso);
         else if (sh->stage == SUNXI_D12_STAGE_GS && c->pipe->delete_gs_state) c->pipe->delete_gs_state(c->pipe, sh->cso);
         else if (sh->stage == SUNXI_D12_STAGE_HS && c->pipe->delete_tcs_state) c->pipe->delete_tcs_state(c->pipe, sh->cso);
         else if (sh->stage == SUNXI_D12_STAGE_DS && c->pipe->delete_tes_state) c->pipe->delete_tes_state(c->pipe, sh->cso);
      }
      for (auto &v : sh->fs_variants)
         if (v.cso)
            c->pipe->delete_fs_state(c->pipe, v.cso);
      if (sh->stage == SUNXI_D12_STAGE_DS && c->pipe->delete_tes_state) {
         for (unsigned i = 0; i < 4u; ++i) {
            if (sh->tes_variants[i].cso) {
               c->pipe->delete_tes_state(c->pipe, sh->tes_variants[i].cso);
               sh->tes_variants[i].cso = NULL;
            }
         }
      }
   }
   if (sh->nir) ralloc_free(sh->nir);
   free(sh);
   LeaveCriticalSection(&c->lock);
}

extern "C" void __stdcall SunxiPvrD12CacheControl(uint32_t flags)
{
   wchar_t clearDir[MAX_PATH] = {};
   AcquireSRWLockExclusive(&g_d12_nir_lock);
   D12NirInitLocked();
   if (flags & SUNXI_D12_CACHE_CTRL_DISABLE) g_d12_nir_disabled = true;
   if (flags & SUNXI_D12_CACHE_CTRL_ENABLE) g_d12_nir_disabled = false;
   if (flags & SUNXI_D12_CACHE_CTRL_CLEAR) {
      for (size_t i = 0; i < kD12NirRamSlots; ++i) {
         free(g_d12_nir_ram[i].nir_bytes);
         memset(&g_d12_nir_ram[i], 0, sizeof(g_d12_nir_ram[i]));
      }
      g_d12_nir_hits = 0;
      g_d12_nir_misses = 0;
      g_d12_nir_disk_hits = 0;
      wcsncpy(clearDir, g_d12_nir_dir, MAX_PATH - 1);
   }
   ReleaseSRWLockExclusive(&g_d12_nir_lock);
   if (clearDir[0])
      D12NirClearDir(clearDir);
   pco_disk_cache_control(flags);
}

extern "C" void __stdcall SunxiPvrD12CacheStats(SunxiPvrD12CacheStatsData *out_stats)
{
   if (!out_stats) return;
   memset(out_stats, 0, sizeof(*out_stats));
   pco_disk_cache_get_stats(&out_stats->usc_hits, &out_stats->usc_misses, &out_stats->usc_disk_hits);
   AcquireSRWLockShared(&g_d12_nir_lock);
   out_stats->nir_hits = g_d12_nir_hits;
   out_stats->nir_misses = g_d12_nir_misses;
   out_stats->nir_disk_hits = g_d12_nir_disk_hits;
   ReleaseSRWLockShared(&g_d12_nir_lock);
}

/* ---------- D3D12 Hardware Video Decode Bridge (#79) ---------- */

struct PvrD12VideoDec {
   CRITICAL_SECTION      lock;
   uint32_t              codec;
   uint32_t              width;
   uint32_t              height;
   uint32_t              slice_h;
   uint32_t              surface_count;
   uint32_t              bpc;
   sunxi_dxva_h264      *h264;
   sunxi_dxva_hevc      *hevc;
   struct pipe_resource *dpb_tex;
   uint32_t              bo_handle;
   uint64_t              bo_size;
   unsigned              bo_stride;
   uint8_t              *bo_map;
   sunxi_dxva_surface    surfaces[SUNXI_D12_VDEC_MAX_REFS];
   uint64_t              slot_key[SUNXI_D12_VDEC_MAX_REFS];
   uint64_t              slot_lru[SUNXI_D12_VDEC_MAX_REFS];
   uint64_t              lru_clock;
};

static uint32_t PvrD12VdecMapKey(PvrD12VideoDec *d, uint64_t key,
                                 const uint8_t *pinned, bool allocate)
{
   if (key != 0ULL) {
      for (uint32_t i = 0u; i < d->surface_count; ++i) {
         if (d->slot_key[i] == key) {
            d->slot_lru[i] = ++d->lru_clock;
            return i;
         }
      }
   }
   if (!allocate)
      return d->surface_count;

   uint32_t best = 0u;
   uint64_t bestLru = UINT64_MAX;
   for (uint32_t i = 0u; i < d->surface_count; ++i) {
      if (pinned && pinned[i])
         continue;
      if (d->slot_key[i] == 0ULL) {
         best = i;
         break;
      }
      if (d->slot_lru[i] < bestLru) {
         bestLru = d->slot_lru[i];
         best = i;
      }
   }
   d->slot_key[best] = key;
   d->slot_lru[best] = ++d->lru_clock;
   return best;
}

extern "C" int __stdcall SunxiPvrD12VideoDecodeCreate(
   void *ctx, uint32_t codec, uint32_t width, uint32_t height, void **outDec)
{
   if (!ctx || !outDec || width < 16u || height < 16u)
      return -1;
   *outDec = NULL;
   auto *c = static_cast<PvrD12Ctx *>(ctx);
   if (!c->screen)
      return -1;

   auto *d = static_cast<PvrD12VideoDec *>(calloc(1, sizeof(PvrD12VideoDec)));
   if (!d)
      return -2;
   InitializeCriticalSection(&d->lock);
   d->codec = codec;
   d->width = (width + 1u) & ~1u;
   d->height = (height + 1u) & ~1u;
   d->slice_h = (d->height + 15u) & ~15u;
   d->surface_count = (d->width > 2048u) ? 10u : SUNXI_D12_VDEC_MAX_REFS;
   d->bpc = (codec == SUNXI_D12_VDEC_CODEC_HEVC_MAIN10) ? 2u : 1u;

   int rc = SUNXI_DXVA_UNSUPPORTED;
   if (codec == SUNXI_D12_VDEC_CODEC_H264) {
      rc = sunxi_dxva_h264_create(d->width, d->height, &d->h264);
   } else if (codec == SUNXI_D12_VDEC_CODEC_HEVC_MAIN ||
              codec == SUNXI_D12_VDEC_CODEC_HEVC_MAIN10) {
      rc = sunxi_dxva_hevc_create(d->width, d->height,
                                  codec == SUNXI_D12_VDEC_CODEC_HEVC_MAIN10, &d->hevc);
   }
   if (rc != SUNXI_DXVA_OK) {
      DeleteCriticalSection(&d->lock);
      free(d);
      return rc;
   }

   struct pipe_resource templat;
   memset(&templat, 0, sizeof(templat));
   templat.target = PIPE_TEXTURE_2D;
   templat.format = (d->bpc == 2u) ? PIPE_FORMAT_R16_UNORM : PIPE_FORMAT_R8_UNORM;
   templat.width0 = (d->width + 15u) & ~15u;
   templat.height0 = d->slice_h * 3u / 2u * d->surface_count;
   templat.depth0 = 1u;
   templat.array_size = 1u;
   templat.last_level = 0u;
   templat.nr_samples = 1u;
   templat.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR;

   EnterCriticalSection(&c->lock);
   d->dpb_tex = c->screen->resource_create(c->screen, &templat);
   LeaveCriticalSection(&c->lock);

   if (!d->dpb_tex ||
       !pvr_native_resource_bo_info(d->dpb_tex, &d->bo_handle, &d->bo_size, &d->bo_stride) ||
       !d->bo_handle) {
      if (d->dpb_tex) pipe_resource_reference(&d->dpb_tex, NULL);
      if (d->h264) sunxi_dxva_h264_destroy(d->h264);
      if (d->hevc) sunxi_dxva_hevc_destroy(d->hevc);
      DeleteCriticalSection(&d->lock);
      free(d);
      return -3;
   }

   d->bo_map = static_cast<uint8_t *>(pvr_native_os_bo_map(d->bo_handle));
   if (!d->bo_map) {
      pipe_resource_reference(&d->dpb_tex, NULL);
      if (d->h264) sunxi_dxva_h264_destroy(d->h264);
      if (d->hevc) sunxi_dxva_hevc_destroy(d->hevc);
      DeleteCriticalSection(&d->lock);
      free(d);
      return -4;
   }

   for (uint32_t i = 0u; i < d->surface_count; ++i) {
      d->surfaces[i].resource = d->dpb_tex;
      d->surfaces[i].slice = i;
   }

   *outDec = d;
   return 0;
}

extern "C" void __stdcall SunxiPvrD12VideoDecodeDestroy(void *ctx, void *dec)
{
   (void)ctx;
   if (!dec) return;
   auto *d = static_cast<PvrD12VideoDec *>(dec);
   if (d->bo_map) {
      pvr_native_os_munmap(d->bo_map, static_cast<size_t>(d->bo_size));
      d->bo_map = NULL;
   }
   if (d->dpb_tex) {
      pipe_resource_reference(&d->dpb_tex, NULL);
   }
   if (d->h264) {
      sunxi_dxva_h264_destroy(d->h264);
      d->h264 = NULL;
   }
   if (d->hevc) {
      sunxi_dxva_hevc_destroy(d->hevc);
      d->hevc = NULL;
   }
   DeleteCriticalSection(&d->lock);
   free(d);
}

extern "C" int __stdcall SunxiPvrD12VideoDecodeFrame(
   void *ctx, void *dec, const SunxiPvrD12VideoDecodeDesc *desc)
{
   (void)ctx;
   if (!dec || !desc || !desc->pic_params || !desc->slice_control ||
       !desc->bitstream || desc->bitstream_bytes == 0u) {
      return -1;
   }
   auto *d = static_cast<PvrD12VideoDec *>(dec);
   EnterCriticalSection(&d->lock);

   int rc = SUNXI_DXVA_ERR;
   uint32_t curSlot = 0u;
   uint8_t pinned[SUNXI_D12_VDEC_MAX_REFS] = {};

   if (d->codec == SUNXI_D12_VDEC_CODEC_H264 && d->h264) {
      if (desc->pic_params_bytes < sizeof(DXVA_PicParams_H264) ||
          desc->slice_control_bytes < sizeof(DXVA_Slice_H264_Short)) {
         LeaveCriticalSection(&d->lock);
         return -2;
      }
      DXVA_PicParams_H264 pp;
      memcpy(&pp, desc->pic_params, sizeof(pp));
      const DXVA_Qmatrix_H264 *qm =
         (desc->qmatrix && desc->qmatrix_bytes >= sizeof(DXVA_Qmatrix_H264))
            ? static_cast<const DXVA_Qmatrix_H264 *>(desc->qmatrix)
            : NULL;
      const auto *slices = static_cast<const DXVA_Slice_H264_Short *>(desc->slice_control);
      const unsigned sliceCount = desc->slice_control_bytes / static_cast<unsigned>(sizeof(DXVA_Slice_H264_Short));

      if (desc->dst_key != 0ULL) {
         /* Remap DXVA reference and target indices by stable (resource, subresource) key. */
         for (unsigned i = 0u; i < 16u; ++i) {
            const unsigned used = (pp.UsedForReferenceFlags >> (2u * i)) & 3u;
            if (pp.RefFrameList[i].bPicEntry == 0xFF || used == 0u)
               continue;
            const unsigned appIdx = pp.RefFrameList[i].Index7Bits;
            uint64_t rkey = (appIdx < desc->ref_key_count) ? desc->ref_keys[appIdx] : 0ULL;
            if (rkey != 0ULL) {
               uint32_t mapped = PvrD12VdecMapKey(d, rkey, pinned, false);
               if (mapped < d->surface_count) {
                  pp.RefFrameList[i].Index7Bits = mapped;
                  pinned[mapped] = 1u;
               }
            } else if (appIdx < d->surface_count) {
               pinned[appIdx] = 1u;
            }
         }
         curSlot = PvrD12VdecMapKey(d, desc->dst_key, pinned, true);
         pp.CurrPic.Index7Bits = curSlot;
      } else {
         curSlot = pp.CurrPic.Index7Bits;
         if (curSlot >= d->surface_count) {
            LeaveCriticalSection(&d->lock);
            return -3;
         }
      }

      rc = sunxi_dxva_h264_decode(d->h264, &d->surfaces[curSlot], d->surfaces, d->surface_count,
                                  &pp, qm, slices, sliceCount,
                                  static_cast<const uint8_t *>(desc->bitstream), desc->bitstream_bytes);
   } else if ((d->codec == SUNXI_D12_VDEC_CODEC_HEVC_MAIN ||
               d->codec == SUNXI_D12_VDEC_CODEC_HEVC_MAIN10) && d->hevc) {
      if (desc->pic_params_bytes < sizeof(DXVA_PicParams_HEVC) ||
          desc->slice_control_bytes < sizeof(DXVA_Slice_HEVC_Short)) {
         LeaveCriticalSection(&d->lock);
         return -2;
      }
      DXVA_PicParams_HEVC pp;
      memcpy(&pp, desc->pic_params, sizeof(pp));
      const DXVA_Qmatrix_HEVC *qm =
         (desc->qmatrix && desc->qmatrix_bytes >= sizeof(DXVA_Qmatrix_HEVC))
            ? static_cast<const DXVA_Qmatrix_HEVC *>(desc->qmatrix)
            : NULL;
      const auto *slices = static_cast<const DXVA_Slice_HEVC_Short *>(desc->slice_control);
      const unsigned sliceCount = desc->slice_control_bytes / static_cast<unsigned>(sizeof(DXVA_Slice_HEVC_Short));

      if (desc->dst_key != 0ULL) {
         for (unsigned i = 0u; i < 15u; ++i) {
            if (pp.RefPicList[i].bPicEntry == 0xFF)
               continue;
            const unsigned appIdx = pp.RefPicList[i].Index7Bits;
            uint64_t rkey = (appIdx < desc->ref_key_count) ? desc->ref_keys[appIdx] : 0ULL;
            if (rkey != 0ULL) {
               uint32_t mapped = PvrD12VdecMapKey(d, rkey, pinned, false);
               if (mapped < d->surface_count) {
                  pp.RefPicList[i].Index7Bits = mapped;
                  pinned[mapped] = 1u;
               }
            } else if (appIdx < d->surface_count) {
               pinned[appIdx] = 1u;
            }
         }
         curSlot = PvrD12VdecMapKey(d, desc->dst_key, pinned, true);
         pp.CurrPic.Index7Bits = curSlot;
      } else {
         curSlot = pp.CurrPic.Index7Bits;
         if (curSlot >= d->surface_count) {
            LeaveCriticalSection(&d->lock);
            return -3;
         }
      }

      rc = sunxi_dxva_hevc_decode(d->hevc, &d->surfaces[curSlot], d->surfaces, d->surface_count,
                                  &pp, qm, slices, sliceCount,
                                  static_cast<const uint8_t *>(desc->bitstream), desc->bitstream_bytes);
   }

   if (rc == SUNXI_DXVA_OK && desc->dst_cpu_ptr && desc->dst_width && desc->dst_height) {
      pvr_native_os_sync_map(d->bo_map);
      const uint64_t sliceBytes = static_cast<uint64_t>(d->bo_stride) * d->slice_h * 3u / 2u;
      const uint8_t *srcY = d->bo_map + sliceBytes * curSlot;
      const uint8_t *srcUv = srcY + static_cast<uint64_t>(d->bo_stride) * d->slice_h;
      auto *dstBase = static_cast<uint8_t *>(desc->dst_cpu_ptr);
      uint8_t *dstY = dstBase + desc->dst_y_offset;
      uint8_t *dstUv = dstBase + desc->dst_uv_offset;
      const uint32_t copyW = (desc->dst_width < d->width) ? desc->dst_width : d->width;
      const uint32_t copyH = (desc->dst_height < d->height) ? desc->dst_height : d->height;
      const uint32_t rowBytes = copyW * d->bpc;
      const uint32_t dstPitch = desc->dst_row_pitch ? desc->dst_row_pitch : rowBytes;
      for (uint32_t y = 0u; y < copyH; ++y) {
         memcpy(dstY + static_cast<size_t>(y) * dstPitch,
                srcY + static_cast<size_t>(y) * d->bo_stride, rowBytes);
      }
      for (uint32_t y = 0u; y < copyH / 2u; ++y) {
         memcpy(dstUv + static_cast<size_t>(y) * dstPitch,
                srcUv + static_cast<size_t>(y) * d->bo_stride, rowBytes);
      }
   }

   LeaveCriticalSection(&d->lock);
   return rc;
}

