/* SPDX-License-Identifier: MIT */
/*
 * SunxiPvrD12Bridge.cpp - Exports PowerVR BXM-4-64 MC1 hardware shader
 * compilation (DXBC SM 5.0/5.1 -> SPIR-V -> NIR -> Rogue USC), CDM compute
 * dispatch, and TA/3D graphics rendering (MRT, DSV depth/stencil, Blend,
 * dynamic samplers, persistent GPU resource cache + batched draws) from
 * sunxi_gpu_umd.dll for use by sunxi_gpu_d3d12.dll.
 */
#include "DxbcNir.h"
#include "Format.h"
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
#include "util/u_memory.h"
#include "util/format/u_format.h"
#include "util/sunxi_trace.h"

#include <windows.h>
#include <cstdio>
#include <cstring>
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

#define SUNXI_D12_RESOURCE_FLAG_ENGINE (PIPE_RESOURCE_FLAG_DRV_PRIV << 2)

namespace {

constexpr size_t kTexCacheSlots = 128;
constexpr size_t kBufCacheSlots = 256;
constexpr size_t kCsoCacheSlots = 16;

constexpr unsigned kStorageBufBind =
   PIPE_BIND_SHADER_BUFFER | PIPE_BIND_SHADER_IMAGE | PIPE_BIND_SAMPLER_VIEW;

struct PvrTexCacheEntry {
   void *cpu_ptr;
   enum pipe_texture_target target;
   uint32_t width, height, depth0, array_size, mip_levels, row_pitch, dxgi_format;
   uint32_t sample_count;
   uint64_t alloc_bytes;
   unsigned bind;
   uint64_t hash;
   uint64_t lru;
   bool gpu_depth_valid;
   bool gpu_dirty;
   bool gpu_valid;
   bool gpu_only;
   bool share_exported;
   bool share_imported;
   uint64_t share_token;
   uint64_t dirty_mask;
   struct pipe_resource *res;
};

struct PvrBufCacheEntry {
   void *cpu_ptr;
   uint64_t size_bytes;
   unsigned bind;
   uint64_t hash;
   uint64_t lru;
   bool gpu_dirty;
   bool gpu_only;
   struct pipe_resource *res;
};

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
   void *blend_default;
   void *dsa_default;
   void *sampler_linear;
   void *sampler_point;
   uint64_t lru_clock;
   PvrTexCacheEntry tex_cache[kTexCacheSlots];
   PvrBufCacheEntry buf_cache[kBufCacheSlots];
   PvrCsoCacheEntry<struct pipe_rasterizer_state> rast_cache[kCsoCacheSlots];
   PvrCsoCacheEntry<struct pipe_blend_state> blend_cache[kCsoCacheSlots];
   PvrCsoCacheEntry<struct pipe_depth_stencil_alpha_state> dsa_cache[kCsoCacheSlots];
   PvrCsoCacheEntry<struct pipe_sampler_state> samp_cache[kCsoCacheSlots];
   PvrCsoCacheEntry<PvrVelemKey> velem_cache[kCsoCacheSlots];
   size_t rast_next, blend_next, dsa_next, samp_next, velem_next;
   struct pipe_framebuffer_state bound_fb;
   bool has_bound_fb;
};

struct PvrD12TesVariant {
   uint32_t key;
   void *cso;
};

struct PvrD12Shader {
   uint32_t stage;
   struct nir_shader *nir;
   void *cso;
   void *dual_src_cso;
   struct dxbc_nir_bindings bindings;
   PvrD12TesVariant tes_variants[4];
};

static bool IsDualSrcFactor(uint32_t b)
{
   return b >= 16u && b <= 19u;
}

static bool IsDualSrcBlend(const SunxiPvrD12DrawDesc *desc)
{
   if (!desc || desc->logic_op_enable) return false;
   if (desc->blend_enable &&
       (IsDualSrcFactor(desc->src_blend) || IsDualSrcFactor(desc->dst_blend) ||
        IsDualSrcFactor(desc->src_blend_alpha) || IsDualSrcFactor(desc->dst_blend_alpha)))
      return true;
   if (desc->independent_blend_enable && desc->rt_blends[0].blend_enable &&
       (IsDualSrcFactor(desc->rt_blends[0].src_blend) || IsDualSrcFactor(desc->rt_blends[0].dst_blend) ||
        IsDualSrcFactor(desc->rt_blends[0].src_blend_alpha) || IsDualSrcFactor(desc->rt_blends[0].dst_blend_alpha)))
      return true;
   return false;
}

static void *GetOrCreateDualSrcFsCso(struct pipe_context *pipe, PvrD12Shader *ps)
{
   if (!pipe || !ps || ps->stage != SUNXI_D12_STAGE_PS) return NULL;
   if (ps->dual_src_cso) return ps->dual_src_cso;
   if (!ps->nir) return ps->cso;
   struct nir_shader *nir = nir_shader_clone(NULL, ps->nir);
   if (!nir) return ps->cso;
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
   struct pipe_shader_state st = {};
   st.type = PIPE_SHADER_IR_NIR;
   st.ir.nir = nir;
   ps->dual_src_cso = pipe->create_fs_state(pipe, &st);
   return ps->dual_src_cso ? ps->dual_src_cso : ps->cso;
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

/* Fast sampled FNV-1a fingerprint so static VBs/IBs/textures skip redundant uploads
 * while still catching dynamic CPU buffer edits (uniforms, animated meshes). */
static uint64_t QuickHash(const void *data, size_t bytes)
{
   const uint8_t *p = (const uint8_t *)data;
   uint64_t h = 14695981039346656037ULL ^ (uint64_t)bytes;
   if (!p || !bytes) return h;
   if (bytes <= 256) {
      for (size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
   } else {
      /* Sample head, tail, and 16 evenly spaced 8-byte chunks */
      const size_t step = bytes / 16;
      for (size_t k = 0; k < 16; ++k) {
         size_t off = k * step;
         if (off + 8 <= bytes) {
            uint64_t w;
            memcpy(&w, p + off, 8);
            h ^= w; h *= 1099511628211ULL;
         }
      }
      uint64_t tail = 0;
      memcpy(&tail, p + bytes - 8, 8);
      h ^= tail; h *= 1099511628211ULL;
   }
   return h;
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

static enum pipe_texture_target TranslateTexTarget(uint32_t dim, uint32_t arraySize, uint32_t resIs3d)
{
   if (resIs3d || dim == SUNXI_D12_TEX_DIM_3D) return PIPE_TEXTURE_3D;
   if (dim == SUNXI_D12_TEX_DIM_1D_ARRAY) return PIPE_TEXTURE_1D_ARRAY;
   if (dim == SUNXI_D12_TEX_DIM_1D) return (arraySize > 1u) ? PIPE_TEXTURE_1D_ARRAY : PIPE_TEXTURE_1D;
   if (dim == SUNXI_D12_TEX_DIM_CUBE_ARRAY) return PIPE_TEXTURE_CUBE_ARRAY;
   if (dim == SUNXI_D12_TEX_DIM_CUBE) return (arraySize > 6u) ? PIPE_TEXTURE_CUBE_ARRAY : PIPE_TEXTURE_CUBE;
   if (dim == SUNXI_D12_TEX_DIM_2D_ARRAY || arraySize > 1u) return PIPE_TEXTURE_2D_ARRAY;
   return PIPE_TEXTURE_2D;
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

static struct pipe_resource *CreateUploadBuffer(struct pipe_context *pipe, const void *data,
                                                uint64_t bytes, unsigned bind)
{
   if (!bytes) bytes = 64;
   struct pipe_resource templ;
   memset(&templ, 0, sizeof templ);
   templ.target = PIPE_BUFFER;
   templ.format = PIPE_FORMAT_R8_UNORM;
   templ.width0 = (unsigned)bytes;
   templ.height0 = 1;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.bind = bind;
   templ.usage = PIPE_USAGE_DEFAULT;
   struct pipe_resource *res = pipe->screen->resource_create(pipe->screen, &templ);
   if (res && data) {
      pipe->buffer_subdata(pipe, res, PIPE_MAP_WRITE, 0, (unsigned)bytes, data);
   }
   return res;
}

static bool RangesOverlap(const void *p1, uint64_t s1, const void *p2, uint64_t s2)
{
   if (!p1 || !p2 || !s1 || !s2) return false;
   const uintptr_t a0 = (uintptr_t)p1;
   const uintptr_t a1 = a0 + (uintptr_t)s1;
   const uintptr_t b0 = (uintptr_t)p2;
   const uintptr_t b1 = b0 + (uintptr_t)s2;
   return (a0 < b1) && (b0 < a1);
}

static struct pipe_resource *CreateEmptyBuffer(struct pipe_context *pipe, uint64_t bytes, unsigned bind)
{
   struct pipe_resource templ;
   memset(&templ, 0, sizeof templ);
   templ.target = PIPE_BUFFER;
   templ.format = PIPE_FORMAT_R8_UNORM;
   templ.width0 = (unsigned)(bytes ? bytes : 64);
   templ.height0 = 1;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.bind = bind;
   templ.usage = PIPE_USAGE_DEFAULT;
   return pipe->screen->resource_create(pipe->screen, &templ);
}

static void FlushDirtyBuffers(PvrD12Ctx *c, bool forceCpuReadback = false)
{
   if (!c || !c->pipe) return;
   bool any = false;
   for (size_t i = 0; i < kBufCacheSlots; ++i) {
      if (c->buf_cache[i].res && c->buf_cache[i].gpu_dirty) {
         any = true;
         break;
      }
   }
   if (!any) return;
   c->pipe->memory_barrier(c->pipe, PIPE_BARRIER_ALL);
   for (size_t i = 0; i < kBufCacheSlots; ++i) {
      auto &e = c->buf_cache[i];
      if (!e.res || !e.gpu_dirty) continue;
      if (e.gpu_only && !forceCpuReadback) {
         /* GPU-primary DEFAULT buffer: barrier makes writes visible to subsequent
          * GPU stages without faulting/copying back into the CPU shadow (#81). */
         e.gpu_dirty = false;
         continue;
      }
      if (e.cpu_ptr && e.size_bytes) {
         pipe_buffer_read(c->pipe, e.res, 0, (unsigned)e.size_bytes, e.cpu_ptr);
         e.hash = QuickHash(e.cpu_ptr, (size_t)e.size_bytes);
      }
      e.gpu_dirty = false;
      e.gpu_only = false;
      /* Invalidate any other cache entries overlapping this CPU range (e.g. CBV/VB alias). */
      for (size_t j = 0; j < kBufCacheSlots; ++j) {
         if (j == i || !c->buf_cache[j].res) continue;
         if (RangesOverlap(c->buf_cache[j].cpu_ptr, c->buf_cache[j].size_bytes, e.cpu_ptr, e.size_bytes)) {
            c->buf_cache[j].hash ^= 0x9e3779b97f4a7c15ULL;
         }
      }
   }
}

static struct pipe_resource *GetCachedBufferSlot(PvrD12Ctx *c, void *cpu_ptr, uint64_t bytes,
                                                 unsigned bind, size_t *outSlot,
                                                 bool skipCpuInit = false)
{
   if (!bytes) bytes = 64;
   /* Check if any OTHER dirty GPU buffer overlaps [cpu_ptr, cpu_ptr+bytes).
    * If it's a partial/bind-mismatched overlap, flush dirty buffers first so CPU
    * memory is authoritative before re-uploading. */
   for (size_t i = 0; i < kBufCacheSlots; ++i) {
      const auto &e = c->buf_cache[i];
      if (!e.res || (!e.gpu_dirty && !e.gpu_only)) continue;
      if (e.cpu_ptr == cpu_ptr && e.size_bytes == bytes && (e.bind & bind) == bind)
         continue;
      if (RangesOverlap(e.cpu_ptr, e.size_bytes, cpu_ptr, bytes)) {
         FlushDirtyBuffers(c, true);
         /* Also materialize overlapping gpu_only entries to CPU before alias upload */
         for (size_t k = 0; k < kBufCacheSlots; ++k) {
            auto &ek = c->buf_cache[k];
            if (ek.res && ek.gpu_only && RangesOverlap(ek.cpu_ptr, ek.size_bytes, cpu_ptr, bytes)) {
               if (ek.cpu_ptr && ek.size_bytes) {
                  pipe_buffer_read(c->pipe, ek.res, 0, (unsigned)ek.size_bytes, ek.cpu_ptr);
                  ek.hash = QuickHash(ek.cpu_ptr, (size_t)ek.size_bytes);
               }
               ek.gpu_only = false;
            }
         }
         break;
      }
   }

   size_t victim = 0;
   uint64_t oldest = UINT64_MAX;
   for (size_t i = 0; i < kBufCacheSlots; ++i) {
      auto &e = c->buf_cache[i];
      if (e.res && e.cpu_ptr == cpu_ptr && e.size_bytes == bytes && (e.bind & bind) == bind) {
         e.lru = ++c->lru_clock;
         if (!e.gpu_dirty && !e.gpu_only && cpu_ptr) {
            const uint64_t h = QuickHash(cpu_ptr, (size_t)bytes);
            if (e.hash != h) {
               c->pipe->buffer_subdata(c->pipe, e.res, PIPE_MAP_WRITE, 0, (unsigned)bytes, cpu_ptr);
               e.hash = h;
            }
         }
         if (outSlot) *outSlot = i;
         return e.res;
      }
      if (!e.res) { victim = i; oldest = 0; }
      else if (e.lru < oldest) { oldest = e.lru; victim = i; }
   }
   auto &slot = c->buf_cache[victim];
   if (slot.res && (slot.gpu_dirty || slot.gpu_only)) {
      if (slot.cpu_ptr && slot.size_bytes) {
         c->pipe->memory_barrier(c->pipe, PIPE_BARRIER_ALL);
         pipe_buffer_read(c->pipe, slot.res, 0, (unsigned)slot.size_bytes, slot.cpu_ptr);
      }
      slot.gpu_dirty = false;
      slot.gpu_only = false;
   }
   pipe_resource_reference(&slot.res, NULL);
   if (skipCpuInit) {
      slot.res = CreateEmptyBuffer(c->pipe, bytes, bind);
      slot.hash = 0ULL;
      slot.gpu_only = true;
   } else {
      const uint64_t h = QuickHash(cpu_ptr, (size_t)bytes);
      slot.res = CreateUploadBuffer(c->pipe, cpu_ptr, bytes, bind);
      slot.hash = h;
      slot.gpu_only = false;
   }
   slot.cpu_ptr = cpu_ptr;
   slot.size_bytes = bytes;
   slot.bind = bind;
   slot.lru = ++c->lru_clock;
   slot.gpu_dirty = false;
   if (outSlot) *outSlot = victim;
   return slot.res;
}

static struct pipe_resource *GetCachedBuffer(PvrD12Ctx *c, void *cpu_ptr, uint64_t bytes, unsigned bind)
{
   return GetCachedBufferSlot(c, cpu_ptr, bytes, bind, NULL);
}

static void UploadTexAllSubresources(struct pipe_context *pipe, struct pipe_resource *res,
                                     const void *cpu_ptr, enum pipe_texture_target target,
                                     uint32_t width, uint32_t height, uint32_t depth0,
                                     uint32_t arraySize, uint32_t mipLevels, uint32_t rowPitch,
                                     uint64_t allocBytes, enum pipe_format srcFmt = PIPE_FORMAT_NONE)
{
   if (!pipe || !res || !cpu_ptr) return;
   if (srcFmt == PIPE_FORMAT_NONE) srcFmt = res->format;
   const bool isBc = (sunxi_bc_decoded_format(srcFmt) != PIPE_FORMAT_NONE);
   const bool is1d = (target == PIPE_TEXTURE_1D || target == PIPE_TEXTURE_1D_ARRAY);
   const bool isMulti = (isBc || mipLevels > 1u || arraySize > 1u || depth0 > 1u || target != PIPE_TEXTURE_2D);
   if (!isMulti) {
      struct pipe_box box;
      u_box_2d(0, 0, width ? width : 1u, height ? height : 1u, &box);
      const uint32_t rp = rowPitch ? rowPitch : ((width * util_format_get_blocksize(res->format) + 255u) & ~255u);
      pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, cpu_ptr, rp, rp * (height ? height : 1u));
      return;
   }
   const bool is3d = (target == PIPE_TEXTURE_3D);
   const uint32_t depthOrArr = is3d ? depth0 : arraySize;
   const uint32_t h0 = is1d ? 1u : (height ? height : 1u);
   for (uint32_t s = 0; s < arraySize; ++s) {
      for (uint32_t m = 0; m < mipLevels; ++m) {
         SubresLayout sl = CalcSubresLayout(width, h0, depthOrArr, mipLevels, is3d, srcFmt, m, s);
         const uint64_t needed = sl.offset + sl.slice_pitch * sl.d;
         if (allocBytes && needed > allocBytes) continue;
         const uint8_t *src = (const uint8_t *)cpu_ptr + sl.offset;
         struct pipe_box box;
         if (is3d) {
            u_box_3d(0, 0, 0, sl.w, sl.h, sl.d, &box);
         } else {
            u_box_2d_zslice(0, 0, s, sl.w, is1d ? 1u : sl.h, &box);
         }
         if (isBc) {
            const enum pipe_format dstLin = util_format_linear(res->format);
            const enum pipe_format srcLin = util_format_linear(srcFmt);
            const uint32_t dstBpp = util_format_get_blocksize(res->format);
            const uint32_t dstRp = sl.w * dstBpp;
            const uint64_t dstSp = (uint64_t)dstRp * sl.h;
            std::vector<uint8_t> dec((size_t)(dstSp * sl.d), 0);
            for (uint32_t k = 0; k < sl.d; ++k) {
               util_format_translate(dstLin, dec.data() + (size_t)k * dstSp, dstRp, 0, 0,
                                     srcLin, src + (size_t)k * sl.slice_pitch, sl.row_pitch, 0, 0,
                                     sl.w, sl.h);
            }
            pipe->texture_subdata(pipe, res, m, PIPE_MAP_WRITE, &box, dec.data(), dstRp, (unsigned)dstSp);
         } else {
            pipe->texture_subdata(pipe, res, m, PIPE_MAP_WRITE, &box, src, sl.row_pitch, (unsigned)sl.slice_pitch);
         }
      }
   }
}

static void UnbindBoundFb(PvrD12Ctx *c)
{
   if (!c || !c->pipe || !c->has_bound_fb) return;
   struct pipe_framebuffer_state emptyFb = {};
   c->pipe->set_framebuffer_state(c->pipe, &emptyFb);
   c->has_bound_fb = false;
}

static bool IsResInBoundFb(const PvrD12Ctx *c, const struct pipe_resource *res)
{
   if (!c || !c->has_bound_fb || !res) return false;
   for (unsigned i = 0; i < c->bound_fb.nr_cbufs; ++i) {
      if (c->bound_fb.cbufs[i].texture == res) return true;
   }
   return c->bound_fb.zsbuf.texture == res;
}

static void FlushTexEntry(PvrD12Ctx *c, PvrTexCacheEntry &e)
{
   if (!c || !c->pipe || !e.res || !e.gpu_dirty) return;
   if (e.sample_count > 1u || !e.cpu_ptr) {
      e.gpu_dirty = false;
      e.dirty_mask = 0;
      return;
   }
   UnbindBoundFb(c);
   struct pipe_context *pipe = c->pipe;
   const bool is3d = (e.target == PIPE_TEXTURE_3D);
   const bool is1d = (e.target == PIPE_TEXTURE_1D || e.target == PIPE_TEXTURE_1D_ARRAY);
   const bool isMulti = (e.mip_levels > 1u || e.array_size > 1u || e.depth0 > 1u || e.target != PIPE_TEXTURE_2D);
   const unsigned bpp = util_format_get_blocksize(e.res->format);
   if (!isMulti) {
      struct pipe_box rbox;
      u_box_2d(0, 0, e.width, e.height, &rbox);
      struct pipe_transfer *xfer = NULL;
      void *mapped = pipe->texture_map(pipe, e.res, 0, PIPE_MAP_READ, &rbox, &xfer);
      if (mapped && xfer) {
         const unsigned rowBytes = e.width * bpp;
         const uint32_t rp = e.row_pitch ? e.row_pitch : ((rowBytes + 255u) & ~255u);
         if (rp == (uint32_t)xfer->stride && rowBytes <= (uint32_t)xfer->stride) {
            memcpy(e.cpu_ptr, mapped, (size_t)e.height * rp);
         } else {
            for (uint32_t y = 0; y < e.height; ++y) {
               memcpy((uint8_t *)e.cpu_ptr + (size_t)y * rp,
                      (const uint8_t *)mapped + (size_t)y * xfer->stride, rowBytes);
            }
         }
         pipe->texture_unmap(pipe, xfer);
      }
   } else {
      const uint32_t depthOrArr = is3d ? e.depth0 : e.array_size;
      const uint32_t h0 = is1d ? 1u : (e.height ? e.height : 1u);
      const uint32_t mips = e.mip_levels ? e.mip_levels : 1u;
      const uint32_t arr = e.array_size ? e.array_size : 1u;
      for (uint32_t s = 0; s < arr; ++s) {
         for (uint32_t m = 0; m < mips; ++m) {
            const uint32_t subIdx = s * mips + m;
            if (e.dirty_mask != ~0ULL && subIdx < 64u && !(e.dirty_mask & (1ULL << subIdx)))
               continue;
            SubresLayout sl = CalcSubresLayout(e.width, h0, depthOrArr, mips, is3d, e.res->format, m, s);
            if (e.alloc_bytes && sl.offset + sl.slice_pitch * sl.d > e.alloc_bytes)
               continue;
            const unsigned rowBytes = sl.w * bpp;
            for (uint32_t z = 0; z < sl.d; ++z) {
               struct pipe_box rbox;
               u_box_2d_zslice(0, 0, is3d ? z : s, sl.w, is1d ? 1u : sl.h, &rbox);
               struct pipe_transfer *xfer = NULL;
               void *mapped = pipe->texture_map(pipe, e.res, m, PIPE_MAP_READ, &rbox, &xfer);
               if (mapped && xfer) {
                  uint8_t *dstBase = (uint8_t *)e.cpu_ptr + sl.offset + (size_t)z * sl.slice_pitch;
                  const uint32_t rows = is1d ? 1u : sl.h;
                  for (uint32_t y = 0; y < rows; ++y) {
                     memcpy(dstBase + (size_t)y * sl.row_pitch,
                            (const uint8_t *)mapped + (size_t)y * xfer->stride, rowBytes);
                  }
                  pipe->texture_unmap(pipe, xfer);
               }
            }
         }
      }
   }
   const uint64_t hashBytes = e.alloc_bytes ? e.alloc_bytes
      : ((uint64_t)(e.row_pitch ? e.row_pitch : e.width * bpp) * e.height * e.array_size * e.depth0);
   e.hash = QuickHash(e.cpu_ptr, (size_t)hashBytes);
   e.gpu_dirty = false;
   e.dirty_mask = 0;
}

static void FlushDirtyTextures(PvrD12Ctx *c, void *cpu_ptr_filter = NULL)
{
   if (!c || !c->pipe) return;
   for (size_t i = 0; i < kTexCacheSlots; ++i) {
      auto &e = c->tex_cache[i];
      if (!e.res || !e.gpu_dirty) continue;
      if (cpu_ptr_filter && e.cpu_ptr != cpu_ptr_filter) continue;
      FlushTexEntry(c, e);
   }
}

static struct pipe_resource *GetCachedTex(PvrD12Ctx *c, void *cpu_ptr,
                                          enum pipe_texture_target target,
                                          uint32_t width, uint32_t height,
                                          uint32_t depth0, uint32_t arraySize,
                                          uint32_t mipLevels, uint32_t rowPitch,
                                          uint32_t dxgiFmt, unsigned bind, bool isDepth,
                                          bool uploadIfMiss, bool checkHashUpload,
                                          uint64_t allocBytes = 0ULL,
                                          enum pipe_resource_usage usage = PIPE_USAGE_DEFAULT,
                                          uint32_t sampleCount = 1u,
                                          size_t *outSlot = NULL,
                                          unsigned extraFlags = 0u)
{
   width = width ? width : 1u;
   height = (target == PIPE_TEXTURE_1D || target == PIPE_TEXTURE_1D_ARRAY) ? 1u : (height ? height : 1u);
   depth0 = depth0 ? depth0 : 1u;
   arraySize = arraySize ? arraySize : 1u;
   mipLevels = mipLevels ? mipLevels : 1u;
   const uint32_t sc = (sampleCount > 1u) ? sampleCount : 1u;
   enum pipe_format srcFmt = isDepth ? TranslateDsvFormat(dxgiFmt)
                                     : FormatTranslate((DXGI_FORMAT)dxgiFmt, false);
   if (srcFmt == PIPE_FORMAT_NONE) srcFmt = isDepth ? PIPE_FORMAT_Z32_FLOAT : PIPE_FORMAT_R8G8B8A8_UNORM;
   enum pipe_format bcDecFmt = isDepth ? PIPE_FORMAT_NONE : sunxi_bc_decoded_format(srcFmt);
   enum pipe_format fmt = (bcDecFmt != PIPE_FORMAT_NONE) ? bcDecFmt : srcFmt;
   const bool isMulti = (bcDecFmt != PIPE_FORMAT_NONE || mipLevels > 1u || arraySize > 1u ||
                         depth0 > 1u || target != PIPE_TEXTURE_2D);
   if (sc > 1u) {
      uploadIfMiss = false;
      checkHashUpload = false;
      usage = PIPE_USAGE_DEFAULT;
      bind &= ~PIPE_BIND_LINEAR;
   }
   if (isMulti) {
      usage = PIPE_USAGE_DEFAULT;
      bind &= ~PIPE_BIND_LINEAR;
   }
   const uint64_t hashBytes = allocBytes ? allocBytes
      : ((uint64_t)(rowPitch ? rowPitch : width * util_format_get_blocksize(srcFmt)) * height * arraySize * depth0);

   size_t victim = 0;
   uint64_t oldest = UINT64_MAX;
   for (size_t i = 0; i < kTexCacheSlots; ++i) {
      auto &e = c->tex_cache[i];
      if (e.res && e.cpu_ptr == cpu_ptr && e.target == target &&
          e.width == width && e.height == height && e.depth0 == depth0 &&
          e.array_size == arraySize && e.mip_levels == mipLevels &&
          e.dxgi_format == dxgiFmt && (e.bind & bind) == bind && e.sample_count == sc) {
         e.lru = ++c->lru_clock;
         if (e.gpu_dirty || e.gpu_only || e.share_imported || (isDepth && e.gpu_depth_valid)) {
            if (outSlot) *outSlot = i;
            return e.res;
         }
         const uint64_t h = (checkHashUpload && cpu_ptr) ? QuickHash(cpu_ptr, (size_t)hashBytes) : 0ULL;
         if (uploadIfMiss && (!checkHashUpload || e.hash != h) && cpu_ptr) {
            if (IsResInBoundFb(c, e.res)) UnbindBoundFb(c);
            UploadTexAllSubresources(c->pipe, e.res, cpu_ptr, target, width, height, depth0,
                                     arraySize, mipLevels, rowPitch, allocBytes, srcFmt);
            e.hash = h;
            e.gpu_valid = true;
         }
         if (outSlot) *outSlot = i;
         return e.res;
      }
      if (!e.res) { victim = i; oldest = 0; }
      else if (e.lru < oldest) { oldest = e.lru; victim = i; }
   }

   /* If another cached texture overlaps this CPU range (e.g. Placed Resource aliasing
    * with a different format/dimensions) and is GPU-dirty, flush it first. */
   if (cpu_ptr && hashBytes) {
      for (size_t i = 0; i < kTexCacheSlots; ++i) {
         auto &e = c->tex_cache[i];
         if (!e.res || !e.gpu_dirty || !e.cpu_ptr) continue;
         const uint64_t eBytes = e.alloc_bytes ? e.alloc_bytes
            : ((uint64_t)(e.row_pitch ? e.row_pitch : e.width * 4u) * e.height * e.array_size * e.depth0);
         if (RangesOverlap(e.cpu_ptr, eBytes, cpu_ptr, hashBytes)) {
            FlushTexEntry(c, e);
         }
      }
   }

   auto &slot = c->tex_cache[victim];
   if (slot.res && slot.gpu_dirty && !slot.share_imported) {
      FlushTexEntry(c, slot);
   }
   if (slot.res && IsResInBoundFb(c, slot.res)) {
      UnbindBoundFb(c);
   }
   pipe_resource_reference(&slot.res, NULL);

   const uint64_t h = (checkHashUpload && cpu_ptr) ? QuickHash(cpu_ptr, (size_t)hashBytes) : 0ULL;

   struct pipe_resource templ;
   memset(&templ, 0, sizeof templ);
   templ.target = target;
   templ.format = fmt;
   templ.width0 = width;
   templ.height0 = height;
   templ.depth0 = depth0;
   templ.array_size = arraySize;
   templ.last_level = mipLevels - 1u;
   if (sc > 1u) {
      templ.nr_samples = sc;
      templ.nr_storage_samples = sc;
   }
   templ.bind = bind;
   templ.usage = usage;
   templ.flags = extraFlags;
   if (isDepth && (bind & PIPE_BIND_SAMPLER_VIEW)) {
      templ.flags |= PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY;
   }
   slot.res = c->pipe->screen->resource_create(c->pipe->screen, &templ);
   slot.cpu_ptr = cpu_ptr;
   slot.target = target;
   slot.width = width;
   slot.height = height;
   slot.depth0 = depth0;
   slot.array_size = arraySize;
   slot.mip_levels = mipLevels;
   slot.row_pitch = rowPitch;
   slot.dxgi_format = dxgiFmt;
   slot.sample_count = sc;
   slot.alloc_bytes = allocBytes;
   slot.bind = bind;
   slot.hash = h;
   slot.lru = ++c->lru_clock;
   slot.gpu_depth_valid = false;
   slot.gpu_dirty = false;
   slot.gpu_valid = false;
   slot.gpu_only = false;
   slot.share_exported = false;
   slot.share_imported = false;
   slot.share_token = 0;
   slot.dirty_mask = 0;
   if (slot.res && uploadIfMiss && cpu_ptr) {
      UploadTexAllSubresources(c->pipe, slot.res, cpu_ptr, target, width, height, depth0,
                               arraySize, mipLevels, rowPitch, allocBytes, srcFmt);
      slot.gpu_valid = true;
   }
   if (outSlot) *outSlot = victim;
   return slot.res;
}

static struct pipe_resource *GetCachedTex2D(PvrD12Ctx *c, void *cpu_ptr,
                                            uint32_t width, uint32_t height,
                                            uint32_t rowPitch, uint32_t dxgiFmt,
                                            unsigned bind, bool isDepth,
                                            bool uploadIfMiss, bool checkHashUpload,
                                            enum pipe_resource_usage usage = PIPE_USAGE_DEFAULT,
                                            uint32_t sampleCount = 1u)
{
   return GetCachedTex(c, cpu_ptr, PIPE_TEXTURE_2D, width, height, 1u, 1u, 1u, rowPitch,
                       dxgiFmt, bind, isDepth, uploadIfMiss, checkHashUpload, 0ULL, usage, sampleCount);
}

static void InvalidateCacheForPtr(PvrD12Ctx *c, void *cpu_ptr)
{
   if (!c || !cpu_ptr) return;
   for (size_t i = 0; i < kBufCacheSlots; ++i) {
      if (c->buf_cache[i].res && c->buf_cache[i].cpu_ptr == cpu_ptr) {
         c->buf_cache[i].hash ^= 0x9e3779b97f4a7c15ULL;
      }
   }
   for (size_t i = 0; i < kTexCacheSlots; ++i) {
      if (c->tex_cache[i].res && c->tex_cache[i].cpu_ptr == cpu_ptr) {
         c->tex_cache[i].hash ^= 0x9e3779b97f4a7c15ULL;
      }
   }
}

static struct pipe_resource *CreateUploadTex2D(struct pipe_context *pipe,
                                               const SunxiPvrD12TexBinding &tb,
                                               unsigned bind)
{
   enum pipe_format fmt = FormatTranslate((DXGI_FORMAT)tb.dxgi_format, false);
   if (fmt == PIPE_FORMAT_NONE) fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   const bool is3d = (tb.res_is_3d != 0u || tb.dim == SUNXI_D12_TEX_DIM_3D);
   const uint32_t depth0 = is3d ? (tb.depth_or_array ? tb.depth_or_array : 1u) : 1u;
   const uint32_t arrSize = is3d ? 1u : (tb.depth_or_array ? tb.depth_or_array : 1u);
   const uint32_t mips = tb.mip_levels ? tb.mip_levels : 1u;
   struct pipe_resource templ = {};
   templ.target = TranslateTexTarget(tb.dim, arrSize, is3d ? 1u : 0u);
   templ.format = fmt;
   templ.width0 = tb.width ? tb.width : 1u;
   templ.height0 = (templ.target == PIPE_TEXTURE_1D || templ.target == PIPE_TEXTURE_1D_ARRAY) ? 1u : (tb.height ? tb.height : 1u);
   templ.depth0 = depth0;
   templ.array_size = arrSize;
   templ.last_level = mips - 1u;
   templ.bind = bind;
   templ.usage = PIPE_USAGE_DEFAULT;
   struct pipe_resource *res = pipe->screen->resource_create(pipe->screen, &templ);
   if (res && tb.cpu_ptr) {
      UploadTexAllSubresources(pipe, res, tb.cpu_ptr, templ.target, templ.width0, templ.height0,
                               depth0, arrSize, mips, tb.row_pitch, tb.alloc_bytes, fmt);
   }
   return res;
}

static void ReadbackTex2D(struct pipe_context *pipe, struct pipe_resource *res,
                          const SunxiPvrD12TexBinding &tb)
{
   if (!pipe || !res || !tb.cpu_ptr || !tb.width || !tb.height) return;
   const bool is3d = (res->target == PIPE_TEXTURE_3D);
   const uint32_t mips = tb.mip_levels ? tb.mip_levels : 1u;
   const uint32_t mip = (tb.most_detailed_mip < mips) ? tb.most_detailed_mip : 0u;
   const uint32_t depthOrArr = tb.depth_or_array ? tb.depth_or_array : 1u;
   const uint32_t arrSize = is3d ? 1u : depthOrArr;
   const uint32_t bpp = util_format_get_blocksize(res->format);
   for (uint32_t s = 0; s < arrSize; ++s) {
      SubresLayout sl = CalcSubresLayout(tb.width, tb.height, depthOrArr, mips, is3d, res->format, mip, s);
      const unsigned rowBytes = sl.w * bpp;
      for (uint32_t z = 0; z < sl.d; ++z) {
         struct pipe_box rbox;
         u_box_2d_zslice(0, 0, is3d ? z : s, sl.w, sl.h, &rbox);
         struct pipe_transfer *xfer = NULL;
         void *mapped = pipe->texture_map(pipe, res, mip, PIPE_MAP_READ, &rbox, &xfer);
         if (mapped && xfer) {
            uint8_t *dstBase = (uint8_t *)tb.cpu_ptr + sl.offset + (size_t)z * sl.slice_pitch;
            const unsigned dstPitch = (arrSize == 1u && !is3d && mips == 1u && tb.row_pitch) ? tb.row_pitch : sl.row_pitch;
            if (dstPitch == (unsigned)xfer->stride && rowBytes <= (unsigned)xfer->stride) {
               memcpy(dstBase, mapped, (size_t)sl.h * dstPitch);
            } else {
               for (uint32_t y = 0; y < sl.h; ++y) {
                  memcpy(dstBase + (size_t)y * dstPitch,
                         (const uint8_t *)mapped + (size_t)y * xfer->stride, rowBytes);
               }
            }
            pipe->texture_unmap(pipe, xfer);
         }
      }
   }
}

static void *GetOrCreateSamplerCso(PvrD12Ctx *c, const SunxiPvrD12SamplerBinding &sd)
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
   for (int k = 0; k < 4; ++k) ps.border_color.f[k] = sd.border_color[k];
   for (size_t k = 0; k < kCsoCacheSlots; ++k) {
      if (c->samp_cache[k].valid && memcmp(&c->samp_cache[k].key, &ps, sizeof(ps)) == 0) {
         return c->samp_cache[k].cso;
      }
   }
   size_t s = c->samp_next++ % kCsoCacheSlots;
   if (c->samp_cache[s].valid && c->samp_cache[s].cso)
      c->pipe->delete_sampler_state(c->pipe, c->samp_cache[s].cso);
   c->samp_cache[s].key = ps;
   c->samp_cache[s].cso = c->pipe->create_sampler_state(c->pipe, &ps);
   c->samp_cache[s].valid = true;
   return c->samp_cache[s].cso;
}

static struct pipe_sampler_view *CreateViewForSrvSlot(
   PvrD12Ctx *c, unsigned tReg,
   const SunxiPvrD12TexBinding *texSrvs, uint32_t numTexSrvs,
   const SunxiPvrD12BufBinding *bufSrvs, uint32_t numBufSrvs)
{
   struct pipe_context *pipe = c->pipe;
   for (uint32_t i = 0; i < numTexSrvs && i < SUNXI_D12_MAX_TEX_SRVS; ++i) {
      const auto &t = texSrvs[i];
      if (t.slot != tReg || !t.cpu_ptr || !t.width || !t.height) continue;
      const bool is3d = (t.res_is_3d != 0u || t.dim == SUNXI_D12_TEX_DIM_3D);
      const uint32_t depth0 = is3d ? (t.depth_or_array ? t.depth_or_array : 1u) : 1u;
      const uint32_t arraySize = is3d ? 1u : (t.depth_or_array ? t.depth_or_array : 1u);
      const uint32_t mipLevels = t.mip_levels ? t.mip_levels : 1u;
      const enum pipe_texture_target resTarget = TranslateTexTarget(t.dim, arraySize, is3d ? 1u : 0u);

      /* Reuse GPU-resident depth, rendered color RT, or imported shared texture directly (zero readback/re-upload!) */
      struct pipe_resource *tex = NULL;
      enum pipe_format viewFmt = PIPE_FORMAT_NONE;
      for (size_t k = 0; k < kTexCacheSlots; ++k) {
         auto &e = c->tex_cache[k];
         if (e.res && e.cpu_ptr == t.cpu_ptr &&
             (e.gpu_depth_valid || e.gpu_dirty || e.share_imported) &&
             (e.bind & PIPE_BIND_SAMPLER_VIEW) &&
             e.width == t.width && e.height == t.height && e.depth0 == depth0 &&
             e.array_size == arraySize && e.mip_levels == mipLevels) {
            if (IsResInBoundFb(c, e.res)) UnbindBoundFb(c);
            e.lru = ++c->lru_clock;
            tex = e.res;
            if (e.gpu_depth_valid) {
               viewFmt = e.res->format;
            } else {
               enum pipe_format reqFmt = FormatTranslate((DXGI_FORMAT)t.dxgi_format, false);
               viewFmt = (reqFmt != PIPE_FORMAT_NONE &&
                          util_format_get_blocksize(reqFmt) == util_format_get_blocksize(e.res->format))
                         ? reqFmt : e.res->format;
            }
            break;
         }
      }
      if (!tex) {
         tex = GetCachedTex(c, t.cpu_ptr, resTarget, t.width, t.height, depth0, arraySize,
                            mipLevels, t.row_pitch, t.dxgi_format, PIPE_BIND_SAMPLER_VIEW,
                            false, true, true, t.alloc_bytes);
         if (!tex) return NULL;
         viewFmt = tex->format;
      }

      const uint32_t firstMip = (t.most_detailed_mip < mipLevels) ? t.most_detailed_mip : (mipLevels - 1u);
      uint32_t lastMip = mipLevels - 1u;
      if (t.view_mip_levels && t.view_mip_levels != 0xFFFFFFFFu) {
         uint32_t lm = firstMip + t.view_mip_levels - 1u;
         if (lm < lastMip) lastMip = lm;
      }
      const uint32_t firstLayer = (!is3d && t.first_array_slice < arraySize) ? t.first_array_slice : 0u;
      uint32_t lastLayer = is3d ? 0u : (arraySize - 1u);
      if (!is3d && t.view_array_size && t.view_array_size != 0xFFFFFFFFu) {
         uint32_t ll = firstLayer + t.view_array_size - 1u;
         if (ll < lastLayer) lastLayer = ll;
      }

      enum pipe_texture_target viewTarget = resTarget;
      if (!is3d) {
         if (t.dim == SUNXI_D12_TEX_DIM_1D) viewTarget = PIPE_TEXTURE_1D;
         else if (t.dim == SUNXI_D12_TEX_DIM_1D_ARRAY) viewTarget = PIPE_TEXTURE_1D_ARRAY;
         else if (t.dim == SUNXI_D12_TEX_DIM_CUBE) viewTarget = PIPE_TEXTURE_CUBE;
         else if (t.dim == SUNXI_D12_TEX_DIM_CUBE_ARRAY) viewTarget = PIPE_TEXTURE_CUBE_ARRAY;
         else if (t.dim == SUNXI_D12_TEX_DIM_2D_ARRAY) viewTarget = PIPE_TEXTURE_2D_ARRAY;
         else viewTarget = PIPE_TEXTURE_2D;
      }

      struct pipe_sampler_view tmpl = {};
      tmpl.format = viewFmt;
      tmpl.target = viewTarget;
      tmpl.u.tex.first_level = firstMip;
      tmpl.u.tex.last_level = lastMip;
      tmpl.u.tex.first_layer = firstLayer;
      tmpl.u.tex.last_layer = lastLayer;
      tmpl.swizzle_r = PIPE_SWIZZLE_X;
      tmpl.swizzle_g = PIPE_SWIZZLE_Y;
      tmpl.swizzle_b = PIPE_SWIZZLE_Z;
      tmpl.swizzle_a = PIPE_SWIZZLE_W;
      return pipe->create_sampler_view(pipe, tex, &tmpl);
   }
   for (uint32_t i = 0; i < numBufSrvs && i < SUNXI_D12_MAX_SRVS; ++i) {
      const auto &b = bufSrvs[i];
      if (b.slot != tReg || !b.is_typed || !b.cpu_ptr || !b.size_bytes) continue;
      enum pipe_format fmt = FormatTranslate((DXGI_FORMAT)b.dxgi_format, false);
      if (fmt == PIPE_FORMAT_NONE) fmt = PIPE_FORMAT_R32_FLOAT;
      struct pipe_resource *buf = GetCachedBuffer(c, b.cpu_ptr, b.size_bytes, kStorageBufBind);
      if (!buf) return NULL;
      struct pipe_sampler_view tmpl = {};
      tmpl.format = fmt;
      tmpl.target = PIPE_BUFFER;
      tmpl.u.buf.offset = 0;
      tmpl.u.buf.size = (unsigned)b.size_bytes;
      tmpl.swizzle_r = PIPE_SWIZZLE_X;
      tmpl.swizzle_g = PIPE_SWIZZLE_Y;
      tmpl.swizzle_b = PIPE_SWIZZLE_Z;
      tmpl.swizzle_a = PIPE_SWIZZLE_W;
      return pipe->create_sampler_view(pipe, buf, &tmpl);
   }
   return NULL;
}

static unsigned BindStageTexAndSamplers(
   PvrD12Ctx *c, mesa_shader_stage stage, const PvrD12Shader *sh,
   const SunxiPvrD12TexBinding *texSrvs, uint32_t numTexSrvs,
   const SunxiPvrD12BufBinding *bufSrvs, uint32_t numBufSrvs,
   const SunxiPvrD12SamplerBinding *samplers, uint32_t numSamplers,
   struct pipe_sampler_view *svs[DXBC_NIR_MAX_TEX_SLOTS])
{
   struct pipe_context *pipe = c->pipe;
   void *samps[DXBC_NIR_MAX_TEX_SLOTS] = {};
   unsigned maxSlot = 0;

   auto findSamp = [&](int sReg) -> void * {
      if (sReg >= 0) {
         for (uint32_t i = 0; i < numSamplers && i < SUNXI_D12_MAX_TEX_SRVS; ++i) {
            if ((int)samplers[i].slot == sReg) {
               return GetOrCreateSamplerCso(c, samplers[i]);
            }
         }
      }
      return c->sampler_linear;
   };

   if (sh && sh->bindings.tex_count > 0) {
      const unsigned n = sh->bindings.tex_count < DXBC_NIR_MAX_TEX_SLOTS
                            ? sh->bindings.tex_count : DXBC_NIR_MAX_TEX_SLOTS;
      for (unsigned u = 0; u < n; ++u) {
         svs[u] = CreateViewForSrvSlot(c, sh->bindings.tex_view[u],
                                       texSrvs, numTexSrvs, bufSrvs, numBufSrvs);
         samps[u] = findSamp(sh->bindings.tex_sampler[u]);
      }
      maxSlot = n;
   } else {
      for (uint32_t i = 0; i < numTexSrvs && i < SUNXI_D12_MAX_TEX_SRVS; ++i) {
         const unsigned slot = texSrvs[i].slot;
         if (slot >= DXBC_NIR_MAX_TEX_SLOTS) continue;
         svs[slot] = CreateViewForSrvSlot(c, slot, texSrvs, numTexSrvs, NULL, 0);
         samps[slot] = findSamp((int)slot);
         if (slot + 1 > maxSlot) maxSlot = slot + 1;
      }
      for (uint32_t i = 0; i < numBufSrvs && i < SUNXI_D12_MAX_SRVS; ++i) {
         const unsigned slot = bufSrvs[i].slot;
         if (!bufSrvs[i].is_typed || slot >= DXBC_NIR_MAX_TEX_SLOTS || svs[slot]) continue;
         svs[slot] = CreateViewForSrvSlot(c, slot, NULL, 0, bufSrvs, numBufSrvs);
         samps[slot] = c->sampler_point;
         if (slot + 1 > maxSlot) maxSlot = slot + 1;
      }
      for (uint32_t i = 0; i < numSamplers && i < SUNXI_D12_MAX_TEX_SRVS; ++i) {
         const unsigned slot = samplers[i].slot;
         if (slot >= DXBC_NIR_MAX_TEX_SLOTS) continue;
         samps[slot] = GetOrCreateSamplerCso(c, samplers[i]);
         if (slot + 1 > maxSlot) maxSlot = slot + 1;
      }
   }

   if (maxSlot > 0) {
      pipe->set_sampler_views(pipe, stage, 0, maxSlot, 0, svs);
      pipe->bind_sampler_states(pipe, stage, 0, maxSlot, samps);
   }
   return maxSlot;
}

static void UnbindStageTex(struct pipe_context *pipe, mesa_shader_stage stage,
                           struct pipe_sampler_view *svs[DXBC_NIR_MAX_TEX_SLOTS],
                           unsigned maxSlot)
{
   if (maxSlot > 0) {
      pipe->set_sampler_views(pipe, stage, 0, maxSlot, 0, NULL);
      for (unsigned s = 0; s < maxSlot; ++s) {
         pipe_sampler_view_reference(&svs[s], NULL);
      }
   }
}

} // namespace

extern "C" int pvr_native_os_process_gpu_priority(void);

extern "C" int __stdcall SunxiPvrD12CreateContext(void **outCtx)
{
   if (!outCtx) return -1;
   *outCtx = NULL;
   auto *c = (PvrD12Ctx *)calloc(1, sizeof(PvrD12Ctx));
   if (!c) return -1;
   InitializeCriticalSection(&c->lock);
   c->screen = d3d10_create_screen();
   if (!c->screen) {
      DeleteCriticalSection(&c->lock);
      free(c);
      return -2;
   }
   const int gpuPrio = pvr_native_os_process_gpu_priority();
   const unsigned ctxFlags = (gpuPrio > 0) ? PIPE_CONTEXT_HIGH_PRIORITY
                           : (gpuPrio < 0) ? PIPE_CONTEXT_LOW_PRIORITY : 0u;
   c->pipe = c->screen->context_create(c->screen, NULL, ctxFlags);
   if (!c->pipe) {
      c->screen->destroy(c->screen);
      DeleteCriticalSection(&c->lock);
      free(c);
      return -3;
   }

   struct pipe_blend_state blend;
   memset(&blend, 0, sizeof blend);
   for (unsigned i = 0; i < SUNXI_D12_MAX_RTVS; ++i)
      blend.rt[i].colormask = PIPE_MASK_RGBA;
   c->blend_default = c->pipe->create_blend_state(c->pipe, &blend);

   struct pipe_depth_stencil_alpha_state dsa;
   memset(&dsa, 0, sizeof dsa);
   c->dsa_default = c->pipe->create_depth_stencil_alpha_state(c->pipe, &dsa);

   struct pipe_sampler_state samp;
   memset(&samp, 0, sizeof samp);
   samp.seamless_cube_map = 1;
   samp.wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   samp.wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   samp.wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   samp.min_img_filter = PIPE_TEX_FILTER_LINEAR;
   samp.mag_img_filter = PIPE_TEX_FILTER_LINEAR;
   samp.min_mip_filter = PIPE_TEX_MIPFILTER_LINEAR;
   samp.max_lod = 3.402823466e+38f;
   c->sampler_linear = c->pipe->create_sampler_state(c->pipe, &samp);

   samp.min_img_filter = PIPE_TEX_FILTER_NEAREST;
   samp.mag_img_filter = PIPE_TEX_FILTER_NEAREST;
   samp.min_mip_filter = PIPE_TEX_MIPFILTER_NEAREST;
   c->sampler_point = c->pipe->create_sampler_state(c->pipe, &samp);

   if (c->pipe->set_sample_mask)
      c->pipe->set_sample_mask(c->pipe, ~0u);

   *outCtx = c;
   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: SunxiPvrD12CreateContext OK screen=%s (cached BOs+DSV+Blend+MRT)\n",
                      GetCurrentProcessId(), c->screen->get_name(c->screen));
   return 0;
}

extern "C" void __stdcall SunxiPvrD12DestroyContext(void *ctx)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c) return;
   EnterCriticalSection(&c->lock);
   for (size_t i = 0; i < kTexCacheSlots; ++i) pipe_resource_reference(&c->tex_cache[i].res, NULL);
   for (size_t i = 0; i < kBufCacheSlots; ++i) pipe_resource_reference(&c->buf_cache[i].res, NULL);
   if (c->pipe) {
      for (size_t i = 0; i < kCsoCacheSlots; ++i) {
         if (c->rast_cache[i].valid && c->rast_cache[i].cso) c->pipe->delete_rasterizer_state(c->pipe, c->rast_cache[i].cso);
         if (c->blend_cache[i].valid && c->blend_cache[i].cso) c->pipe->delete_blend_state(c->pipe, c->blend_cache[i].cso);
         if (c->dsa_cache[i].valid && c->dsa_cache[i].cso) c->pipe->delete_depth_stencil_alpha_state(c->pipe, c->dsa_cache[i].cso);
         if (c->samp_cache[i].valid && c->samp_cache[i].cso) c->pipe->delete_sampler_state(c->pipe, c->samp_cache[i].cso);
         if (c->velem_cache[i].valid && c->velem_cache[i].cso) c->pipe->delete_vertex_elements_state(c->pipe, c->velem_cache[i].cso);
      }
      if (c->blend_default) c->pipe->delete_blend_state(c->pipe, c->blend_default);
      if (c->dsa_default) c->pipe->delete_depth_stencil_alpha_state(c->pipe, c->dsa_default);
      if (c->sampler_linear) c->pipe->delete_sampler_state(c->pipe, c->sampler_linear);
      if (c->sampler_point) c->pipe->delete_sampler_state(c->pipe, c->sampler_point);
      c->pipe->destroy(c->pipe);
      c->pipe = NULL;
   }
   if (c->screen) {
      c->screen->destroy(c->screen);
      c->screen = NULL;
   }
   LeaveCriticalSection(&c->lock);
   DeleteCriticalSection(&c->lock);
   free(c);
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
static constexpr uint32_t kD12NirCacheVersion = 1u;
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

extern "C" int __stdcall SunxiPvrD12CompileShader(
   void *ctx, uint32_t stage, const uint32_t *code, uint32_t codeBytes,
   const SunxiPvrD12SigEntry *inSigs, uint32_t numIn,
   const SunxiPvrD12SigEntry *outSigs, uint32_t numOut,
   void **outShader, char *errBuf, uint32_t errCap)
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

   *outShader = sh;
   LeaveCriticalSection(&c->lock);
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
         else if (sh->stage == SUNXI_D12_STAGE_VS) c->pipe->delete_vs_state(c->pipe, sh->cso);
         else if (sh->stage == SUNXI_D12_STAGE_PS) c->pipe->delete_fs_state(c->pipe, sh->cso);
         else if (sh->stage == SUNXI_D12_STAGE_GS && c->pipe->delete_gs_state) c->pipe->delete_gs_state(c->pipe, sh->cso);
         else if (sh->stage == SUNXI_D12_STAGE_HS && c->pipe->delete_tcs_state) c->pipe->delete_tcs_state(c->pipe, sh->cso);
         else if (sh->stage == SUNXI_D12_STAGE_DS && c->pipe->delete_tes_state) c->pipe->delete_tes_state(c->pipe, sh->cso);
      }
      if (sh->dual_src_cso && sh->stage == SUNXI_D12_STAGE_PS) {
         c->pipe->delete_fs_state(c->pipe, sh->dual_src_cso);
         sh->dual_src_cso = NULL;
      }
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

extern "C" int __stdcall SunxiPvrD12Dispatch(void *ctx, const SunxiPvrD12DispatchDesc *desc)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !c->pipe || !desc) return -1;
   if (desc->flags & SUNXI_D12_DISPATCH_FLAG_FLUSH_DIRTY) {
      EnterCriticalSection(&c->lock);
      FlushDirtyBuffers(c);
      LeaveCriticalSection(&c->lock);
      return 0;
   }
   const bool isIndirect = ((desc->flags & SUNXI_D12_DISPATCH_FLAG_INDIRECT) != 0u) &&
                           desc->indirect_cpu_ptr && desc->indirect_size_bytes >= 12u;
   if (!desc->cs || (!isIndirect && (!desc->gx || !desc->gy || !desc->gz))) return -1;
   auto *sh = (PvrD12Shader *)desc->cs;
   if (sh->stage != SUNXI_D12_STAGE_CS || !sh->cso || !sh->nir) return -2;

   EnterCriticalSection(&c->lock);
   UnbindBoundFb(c);
   struct pipe_context *pipe = c->pipe;

   for (uint32_t i = 0; i < desc->num_cbvs && i < SUNXI_D12_MAX_CBVS; ++i) {
      const auto &cb = desc->cbvs[i];
      if (!cb.cpu_ptr || !cb.size_bytes) continue;
      struct pipe_resource *res = GetCachedBuffer(c, cb.cpu_ptr, cb.size_bytes, PIPE_BIND_CONSTANT_BUFFER);
      struct pipe_constant_buffer pcb = {};
      pcb.buffer = res;
      pcb.buffer_size = (unsigned)cb.size_bytes;
      pipe->set_constant_buffer(pipe, MESA_SHADER_COMPUTE, cb.slot, &pcb);
   }

   struct pipe_resource *srvRes[SUNXI_D12_MAX_SRVS] = {};
   struct pipe_resource *uavRes[SUNXI_D12_MAX_UAVS] = {};
   size_t uavCacheSlots[SUNXI_D12_MAX_UAVS] = {};
   bool uavHasSlot[SUNXI_D12_MAX_UAVS] = {};
   struct pipe_resource *texUavRes[SUNXI_D12_MAX_TEX_UAVS] = {};
   for (uint32_t i = 0; i < desc->num_srvs && i < SUNXI_D12_MAX_SRVS; ++i) {
      const auto &s = desc->srvs[i];
      if (!s.cpu_ptr || !s.size_bytes || s.is_typed) continue;
      srvRes[i] = GetCachedBuffer(c, s.cpu_ptr, s.size_bytes, kStorageBufBind);
   }
   for (uint32_t i = 0; i < desc->num_uavs && i < SUNXI_D12_MAX_UAVS; ++i) {
      const auto &u = desc->uavs[i];
      if (!u.cpu_ptr || !u.size_bytes) continue;
      size_t slotIdx = 0;
      uavRes[i] = GetCachedBufferSlot(c, u.cpu_ptr, u.size_bytes, kStorageBufBind, &slotIdx, false);
      if (uavRes[i] && (u.flags & SUNXI_D12_BUF_FLAG_DEFAULT_HEAP)) {
         c->buf_cache[slotIdx].gpu_only = true;
      }
      if (uavRes[i]) {
         uavCacheSlots[i] = slotIdx;
         uavHasSlot[i] = true;
      }
   }
   for (uint32_t i = 0; i < desc->num_tex_uavs && i < SUNXI_D12_MAX_TEX_UAVS; ++i) {
      const auto &tu = desc->tex_uavs[i];
      if (!tu.cpu_ptr || !tu.width || !tu.height || tu.slot >= 8u) continue;
      texUavRes[i] = CreateUploadTex2D(pipe, tu, PIPE_BIND_SHADER_IMAGE | PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   }

   struct pipe_image_view images[8] = {};
   for (uint32_t i = 0; i < desc->num_uavs && i < SUNXI_D12_MAX_UAVS; ++i) {
      const auto &u = desc->uavs[i];
      if (!u.is_typed || !uavRes[i] || u.slot >= 8) continue;
      images[u.slot].resource = uavRes[i];
      images[u.slot].format = FormatTranslate((DXGI_FORMAT)u.dxgi_format, false);
      images[u.slot].access = PIPE_IMAGE_ACCESS_READ_WRITE;
      images[u.slot].shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
      images[u.slot].u.buf.offset = 0;
      images[u.slot].u.buf.size = (unsigned)u.size_bytes;
   }
   for (uint32_t i = 0; i < desc->num_tex_uavs && i < SUNXI_D12_MAX_TEX_UAVS; ++i) {
      const auto &tu = desc->tex_uavs[i];
      if (!texUavRes[i] || tu.slot >= 8u) continue;
      images[tu.slot].resource = texUavRes[i];
      images[tu.slot].format = texUavRes[i]->format;
      images[tu.slot].access = PIPE_IMAGE_ACCESS_READ_WRITE;
      images[tu.slot].shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
      const uint32_t lvl = tu.most_detailed_mip <= texUavRes[i]->last_level ? tu.most_detailed_mip : 0u;
      images[tu.slot].u.tex.level = lvl;
      const uint32_t maxLayers = (texUavRes[i]->target == PIPE_TEXTURE_3D)
         ? ((texUavRes[i]->depth0 >> lvl) ? (texUavRes[i]->depth0 >> lvl) : 1u)
         : texUavRes[i]->array_size;
      const uint32_t firstL = tu.first_array_slice < maxLayers ? tu.first_array_slice : 0u;
      uint32_t lastL = maxLayers - 1u;
      if (tu.view_array_size && tu.view_array_size != 0xFFFFFFFFu) {
         uint32_t ll = firstL + tu.view_array_size - 1u;
         if (ll < lastL) lastL = ll;
      }
      images[tu.slot].u.tex.first_layer = firstL;
      images[tu.slot].u.tex.last_layer = lastL;
   }
   if (pipe->set_shader_images)
      pipe->set_shader_images(pipe, MESA_SHADER_COMPUTE, 0, 8, 0, images);

   struct pipe_sampler_view *csSvs[DXBC_NIR_MAX_TEX_SLOTS] = {};
   const unsigned csMaxTex = BindStageTexAndSamplers(
      c, MESA_SHADER_COMPUTE, sh,
      desc->tex_srvs, desc->num_tex_srvs,
      desc->srvs, desc->num_srvs,
      desc->samplers, desc->num_samplers,
      csSvs);

   struct pipe_shader_buffer ssbos[DXBC_NIR_MAX_SSBOS] = {};
   unsigned writable = 0;
   for (unsigned k = 0; k < sh->bindings.num_ssbos && k < DXBC_NIR_MAX_SSBOS; ++k) {
      unsigned reg = sh->bindings.ssbo_reg[k];
      if (sh->bindings.ssbo_srv[k]) {
         for (uint32_t i = 0; i < desc->num_srvs && i < SUNXI_D12_MAX_SRVS; ++i) {
            if (desc->srvs[i].slot == reg && srvRes[i]) {
               ssbos[k].buffer = srvRes[i];
               ssbos[k].buffer_offset = 0;
               ssbos[k].buffer_size = (unsigned)desc->srvs[i].size_bytes;
               break;
            }
         }
      } else {
         for (uint32_t i = 0; i < desc->num_uavs && i < SUNXI_D12_MAX_UAVS; ++i) {
            if (desc->uavs[i].slot == reg && uavRes[i]) {
               ssbos[k].buffer = uavRes[i];
               ssbos[k].buffer_offset = 0;
               ssbos[k].buffer_size = (unsigned)desc->uavs[i].size_bytes;
               writable |= 1u << k;
               break;
            }
         }
      }
   }
   if (pipe->set_shader_buffers)
      pipe->set_shader_buffers(pipe, MESA_SHADER_COMPUTE, 0, DXBC_NIR_MAX_SSBOS, ssbos, writable);

   pipe->bind_compute_state(pipe, sh->cso);
   struct pipe_grid_info grid = {};
   grid.work_dim = 3;
   grid.block[0] = sh->nir->info.workgroup_size[0];
   grid.block[1] = sh->nir->info.workgroup_size[1];
   grid.block[2] = sh->nir->info.workgroup_size[2];
   if ((desc->flags & SUNXI_D12_DISPATCH_FLAG_INDIRECT) &&
       desc->indirect_cpu_ptr && desc->indirect_size_bytes >= 12u &&
       sh->bindings.cs_split_factor <= 1) {
      struct pipe_resource *indRes = GetCachedBuffer(
         c, desc->indirect_cpu_ptr, desc->indirect_size_bytes, kStorageBufBind);
      if (indRes) {
         grid.indirect = indRes;
         grid.indirect_offset = desc->indirect_offset;
      }
   }
   if (!grid.indirect) {
      grid.grid[0] = desc->gx;
      grid.grid[1] = desc->gy;
      grid.grid[2] = desc->gz;
      if (sh->bindings.cs_split_factor > 1)
         grid.grid[sh->bindings.cs_split_dim] *= sh->bindings.cs_split_factor;
   }

   pipe->launch_grid(pipe, &grid);

   const bool deferReadback =
      ((desc->flags & SUNXI_D12_DISPATCH_FLAG_DEFER_READBACK) != 0u) &&
      (desc->num_tex_uavs == 0u);

   for (uint32_t i = 0; i < desc->num_uavs && i < SUNXI_D12_MAX_UAVS; ++i) {
      if (uavHasSlot[i]) {
         c->buf_cache[uavCacheSlots[i]].gpu_dirty = true;
      }
   }

   if (deferReadback) {
      pipe->memory_barrier(pipe, PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_IMAGE);
   } else {
      pipe->memory_barrier(pipe, PIPE_BARRIER_ALL);
   }

   if (getenv("SUNXI_D3D12_TRACE")) {
      fprintf(stderr, "[d12-bridge] Dispatch (%u,%u,%u) blk=(%u,%u,%u) split=%u/%u tex_cnt=%u imgs=0x%x uavs=0x%x nssbo=%u csMaxTex=%u defer=%u\n",
              grid.grid[0], grid.grid[1], grid.grid[2], grid.block[0], grid.block[1], grid.block[2],
              sh->bindings.cs_split_dim, sh->bindings.cs_split_factor,
              sh->bindings.tex_count, sh->bindings.images, sh->bindings.uavs, sh->bindings.num_ssbos, csMaxTex,
              deferReadback ? 1u : 0u);
      for (unsigned k = 0; k < sh->bindings.tex_count && k < 4; ++k)
         fprintf(stderr, "  texUnit[%u]: t%u s%d sv=%p\n", k, sh->bindings.tex_view[k], sh->bindings.tex_sampler[k], csSvs[k]);
      for (unsigned k = 0; k < sh->bindings.num_ssbos && k < 6; ++k)
         fprintf(stderr, "  ssbo[%u]: %s%u buf=%p sz=%u wr=%u\n", k,
                 sh->bindings.ssbo_srv[k] ? "t" : "u", sh->bindings.ssbo_reg[k],
                 ssbos[k].buffer, ssbos[k].buffer_size, (writable >> k) & 1u);
      for (uint32_t i = 0; i < desc->num_srvs && i < 4; ++i)
         fprintf(stderr, "  inSrv[%u]: slot=%u typed=%u fmt=%u sz=%llu\n", i,
                 desc->srvs[i].slot, desc->srvs[i].is_typed, desc->srvs[i].dxgi_format, (unsigned long long)desc->srvs[i].size_bytes);
      for (uint32_t i = 0; i < desc->num_uavs && i < 6; ++i)
         fprintf(stderr, "  inUav[%u]: slot=%u typed=%u fmt=%u sz=%llu res=%p\n", i,
                 desc->uavs[i].slot, desc->uavs[i].is_typed, desc->uavs[i].dxgi_format, (unsigned long long)desc->uavs[i].size_bytes, uavRes[i]);
      if (desc->num_cbvs > 0 && desc->cbvs[0].cpu_ptr && desc->cbvs[0].size_bytes >= 16) {
         const uint32_t *dw = (const uint32_t *)desc->cbvs[0].cpu_ptr;
         const unsigned nd = (unsigned)(desc->cbvs[0].size_bytes / 4);
         fprintf(stderr, "  cbv0 (slot=%u sz=%llu):", desc->cbvs[0].slot, (unsigned long long)desc->cbvs[0].size_bytes);
         for (unsigned d = 0; d < nd && d < 64; ++d) fprintf(stderr, " %08x", dw[d]);
         fprintf(stderr, "\n");
      }
      if (getenv("SUNXI_D3D12_DUMP_NIR") && desc->num_uavs == 4) {
         nir_print_shader(sh->nir, stderr);
      }
      fflush(stderr);
   }

   if (!deferReadback) {
      FlushDirtyBuffers(c);
      for (uint32_t i = 0; i < desc->num_tex_uavs && i < SUNXI_D12_MAX_TEX_UAVS; ++i) {
         if (texUavRes[i]) {
            ReadbackTex2D(pipe, texUavRes[i], desc->tex_uavs[i]);
            InvalidateCacheForPtr(c, desc->tex_uavs[i].cpu_ptr);
         }
      }
   }

   UnbindStageTex(pipe, MESA_SHADER_COMPUTE, csSvs, csMaxTex);
   if (pipe->set_shader_images) pipe->set_shader_images(pipe, MESA_SHADER_COMPUTE, 0, 8, 0, NULL);
   if (pipe->set_shader_buffers) pipe->set_shader_buffers(pipe, MESA_SHADER_COMPUTE, 0, DXBC_NIR_MAX_SSBOS, NULL, 0);
   for (uint32_t i = 0; i < desc->num_cbvs && i < SUNXI_D12_MAX_CBVS; ++i) {
      pipe->set_constant_buffer(pipe, MESA_SHADER_COMPUTE, desc->cbvs[i].slot, NULL);
   }
   for (uint32_t i = 0; i < SUNXI_D12_MAX_TEX_UAVS; ++i) pipe_resource_reference(&texUavRes[i], NULL);

   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrD12Draw(void *ctx, const SunxiPvrD12DrawDesc *desc)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !c->pipe || !desc) return -1;

   /* Hardware MSAA resolve path (ResolveSubresource / ResolveSubresourceRegion) */
   if (desc->flags & SUNXI_D12_DRAW_FLAG_RESOLVE_MS) {
      if (desc->num_rtvs == 0 || !desc->rtvs[0].cpu_ptr || !desc->rtvs[0].width || !desc->rtvs[0].height ||
          !desc->resolve_dst_cpu_ptr || !desc->resolve_dst_width || !desc->resolve_dst_height)
         return -1;
      EnterCriticalSection(&c->lock);
      FlushDirtyBuffers(c);
      struct pipe_context *pipe = c->pipe;
      const auto &srcRt = desc->rtvs[0];
      const uint32_t sc = (desc->sample_count > 1u) ? desc->sample_count : 1u;
      const unsigned srcBind = (sc > 1u)
         ? (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)
         : (PIPE_BIND_RENDER_TARGET | PIPE_BIND_LINEAR);
      struct pipe_resource *srcRes = GetCachedTex2D(
         c, srcRt.cpu_ptr, srcRt.width, srcRt.height, srcRt.row_pitch, srcRt.dxgi_format,
         srcBind, false, (sc == 1u) && !(desc->flags & SUNXI_D12_DRAW_FLAG_RT_RESIDENT), false,
         (sc > 1u) ? PIPE_USAGE_DEFAULT : PIPE_USAGE_STAGING, sc);
      if (!srcRes) {
         LeaveCriticalSection(&c->lock);
         return -3;
      }
      if (desc->flags & SUNXI_D12_DRAW_FLAG_CLEAR_RTV0) {
         struct pipe_framebuffer_state cfb = {};
         cfb.width = srcRt.width;
         cfb.height = srcRt.height;
         cfb.layers = 1;
         cfb.samples = (sc > 1u) ? sc : 0;
         cfb.nr_cbufs = 1;
         cfb.cbufs[0].texture = srcRes;
         cfb.cbufs[0].format = srcRes->format;
         pipe->set_framebuffer_state(pipe, &cfb);
         union pipe_color_union cc = {};
         for (int k = 0; k < 4; ++k) cc.f[k] = desc->clear_color[k];
         pipe->clear(pipe, PIPE_CLEAR_COLOR0, ~0u, 0xff, NULL, &cc, 1.0f, 0);
      }
      /* Flush/unbind active FB so prior MSAA tile stores complete before resolve blit */
      struct pipe_framebuffer_state emptyFb = {};
      pipe->set_framebuffer_state(pipe, &emptyFb);
      c->has_bound_fb = false;

      const uint32_t dstW = desc->resolve_dst_width;
      const uint32_t dstH = desc->resolve_dst_height;
      const uint32_t rw = desc->resolve_w ? desc->resolve_w : (srcRt.width < dstW ? srcRt.width : dstW);
      const uint32_t rh = desc->resolve_h ? desc->resolve_h : (srcRt.height < dstH ? srcRt.height : dstH);
      const uint32_t sx = desc->resolve_src_x;
      const uint32_t sy = desc->resolve_src_y;
      const uint32_t dx = desc->resolve_dst_x;
      const uint32_t dy = desc->resolve_dst_y;
      const bool fullOverwrite = (dx == 0u && dy == 0u && rw == dstW && rh == dstH);

      size_t dstSlot = 0;
      struct pipe_resource *dstRes = GetCachedTex(
         c, desc->resolve_dst_cpu_ptr, PIPE_TEXTURE_2D, dstW, dstH, 1u, 1u, 1u,
         desc->resolve_dst_row_pitch, desc->resolve_dst_dxgi_format,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR, false,
         !fullOverwrite, false, 0ULL, PIPE_USAGE_DEFAULT, 1u, &dstSlot);
      if (!dstRes) {
         LeaveCriticalSection(&c->lock);
         return -4;
      }

      struct pipe_blit_info blit = {};
      blit.src.resource = srcRes;
      blit.src.level = 0;
      blit.src.format = srcRes->format;
      blit.src.box.x = (int)sx;
      blit.src.box.y = (int)sy;
      blit.src.box.z = 0;
      blit.src.box.width = (int)rw;
      blit.src.box.height = (int)rh;
      blit.src.box.depth = 1;
      blit.dst.resource = dstRes;
      blit.dst.level = 0;
      blit.dst.format = dstRes->format;
      blit.dst.box.x = (int)dx;
      blit.dst.box.y = (int)dy;
      blit.dst.box.z = 0;
      blit.dst.box.width = (int)rw;
      blit.dst.box.height = (int)rh;
      blit.dst.box.depth = 1;
      blit.mask = PIPE_MASK_RGBA;
      blit.filter = PIPE_TEX_FILTER_NEAREST;
      pipe->blit(pipe, &blit);

      if (desc->flags & SUNXI_D12_DRAW_FLAG_DEFER_READBACK) {
         auto &de = c->tex_cache[dstSlot];
         if (de.res == dstRes) {
            de.gpu_dirty = true;
            de.gpu_valid = true;
            de.dirty_mask |= 1ULL;
         }
      } else {
         SunxiPvrD12TexBinding dstTb = {};
         dstTb.cpu_ptr = desc->resolve_dst_cpu_ptr;
         dstTb.width = dstW;
         dstTb.height = dstH;
         dstTb.row_pitch = desc->resolve_dst_row_pitch;
         dstTb.dxgi_format = desc->resolve_dst_dxgi_format;
         ReadbackTex2D(pipe, dstRes, dstTb);
         InvalidateCacheForPtr(c, desc->resolve_dst_cpu_ptr);
      }

      LeaveCriticalSection(&c->lock);
      return 0;
   }

   /* GPU-only clear path (keeps cleared RTs/DSVs 100% GPU-resident without CPU fill/upload) */
   if (desc->flags & SUNXI_D12_DRAW_FLAG_CLEAR_ONLY) {
      EnterCriticalSection(&c->lock);
      struct pipe_context *pipe = c->pipe;
      const uint32_t sampleCount = (desc->sample_count > 1u) ? desc->sample_count : 1u;
      const bool isMsaa = sampleCount > 1u;
      struct pipe_framebuffer_state fb = {};
      size_t rtSlot = 0;
      bool hasRt = false;
      size_t dsvSlot = 0;
      bool hasDsv = false;
      uint32_t fbW = 0, fbH = 0;
      unsigned clearBufs = 0;
      union pipe_color_union cc = {};
      if ((desc->flags & SUNXI_D12_DRAW_FLAG_CLEAR_RTV0) && desc->num_rtvs > 0 &&
          desc->rtvs[0].cpu_ptr && desc->rtvs[0].width && desc->rtvs[0].height) {
         const auto &r = desc->rtvs[0];
         const uint32_t resW = r.res_width ? r.res_width : r.width;
         const uint32_t resH = r.res_height ? r.res_height : r.height;
         const uint32_t resMips = r.res_mip_levels ? r.res_mip_levels : 1u;
         const bool resIs3d = (r.res_is_3d != 0u);
         const bool resIs1d = (r.res_is_1d != 0u);
         const uint32_t resDepth0 = resIs3d ? (r.res_depth_or_array ? r.res_depth_or_array : 1u) : 1u;
         const uint32_t resArray = resIs3d ? 1u : (r.res_depth_or_array ? r.res_depth_or_array : 1u);
         const bool isMultiRt = (resIs1d || resMips > 1u || resArray > 1u || resDepth0 > 1u);
         const enum pipe_texture_target rtTarget = resIs3d ? PIPE_TEXTURE_3D
                                                  : resIs1d ? ((resArray > 1u) ? PIPE_TEXTURE_1D_ARRAY : PIPE_TEXTURE_1D)
                                                  : ((resArray > 1u) ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D);
         const unsigned rtBind = (isMsaa || isMultiRt)
            ? (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)
            : (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR);
         struct pipe_resource *rt0 = GetCachedTex(
            c, r.cpu_ptr, rtTarget, resW, resH, resDepth0, resArray, resMips,
            r.row_pitch, r.dxgi_format, rtBind, false, !isMsaa && isMultiRt, false,
            r.alloc_bytes, PIPE_USAGE_DEFAULT, sampleCount, &rtSlot);
         if (!rt0) {
            LeaveCriticalSection(&c->lock);
            return -3;
         }
         hasRt = true;
         fb.nr_cbufs = 1;
         fb.cbufs[0].texture = rt0;
         fb.cbufs[0].format = rt0->format;
         fb.cbufs[0].level = r.mip_slice < resMips ? r.mip_slice : 0u;
         fb.cbufs[0].first_layer = r.first_array_slice;
         fb.cbufs[0].last_layer = r.first_array_slice;
         fbW = r.width;
         fbH = r.height;
         clearBufs |= PIPE_CLEAR_COLOR0;
         for (int k = 0; k < 4; ++k) cc.f[k] = desc->clear_color[k];
      }
      if ((desc->flags & SUNXI_D12_DRAW_FLAG_CLEAR_DSV) && desc->dsv_cpu_ptr &&
          desc->dsv_width && desc->dsv_height) {
         const uint32_t dsvMips = desc->dsv_res_mip_levels ? desc->dsv_res_mip_levels : 1u;
         const uint32_t dsvArr = desc->dsv_res_depth_or_array ? desc->dsv_res_depth_or_array : 1u;
         const enum pipe_texture_target dsvTarget = (dsvArr > 1u) ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D;
         const unsigned dsvBind = isMsaa ? PIPE_BIND_DEPTH_STENCIL : (PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW);
         struct pipe_resource *dsv = GetCachedTex(
            c, desc->dsv_cpu_ptr, dsvTarget, desc->dsv_width, desc->dsv_height,
            1u, dsvArr, dsvMips, desc->dsv_row_pitch, desc->dsv_dxgi_format,
            dsvBind, true, false, false, 0ULL, PIPE_USAGE_DEFAULT, sampleCount, &dsvSlot);
         if (dsv) {
            hasDsv = true;
            fb.zsbuf.texture = dsv;
            fb.zsbuf.format = dsv->format;
            fb.zsbuf.level = desc->dsv_mip_slice < dsvMips ? desc->dsv_mip_slice : 0u;
            fb.zsbuf.first_layer = desc->dsv_first_array_slice;
            fb.zsbuf.last_layer = desc->dsv_first_array_slice;
            if (!fbW) { fbW = desc->dsv_width; fbH = desc->dsv_height; }
            const struct util_format_description *dfmt = util_format_description(dsv->format);
            if (util_format_has_depth(dfmt)) clearBufs |= PIPE_CLEAR_DEPTH;
            if (util_format_has_stencil(dfmt)) clearBufs |= PIPE_CLEAR_STENCIL;
         }
      }
      if (clearBufs && fbW && fbH) {
         fb.width = fbW;
         fb.height = fbH;
         fb.layers = 1;
         fb.samples = isMsaa ? sampleCount : 0;
         pipe->set_framebuffer_state(pipe, &fb);
         c->bound_fb = fb;
         c->has_bound_fb = true;
         pipe->clear(pipe, clearBufs, ~0u, 0xff, NULL, &cc, desc->clear_depth, desc->clear_stencil);
         if (hasRt) {
            auto &re = c->tex_cache[rtSlot];
            const uint32_t mips = re.mip_levels ? re.mip_levels : 1u;
            const uint32_t subIdx = desc->rtvs[0].first_array_slice * mips + desc->rtvs[0].mip_slice;
            re.gpu_dirty = true;
            re.gpu_valid = true;
            re.dirty_mask |= (subIdx < 64u) ? (1ULL << subIdx) : ~0ULL;
         }
         if (hasDsv) {
            c->tex_cache[dsvSlot].gpu_depth_valid = true;
         }
      }
      LeaveCriticalSection(&c->lock);
      return 0;
   }

   if (!desc->vs || !desc->ps || !desc->count) return -1;
   uint32_t numRtvs = desc->num_rtvs;
   if (numRtvs > SUNXI_D12_MAX_RTVS) numRtvs = SUNXI_D12_MAX_RTVS;
   if (!numRtvs && !desc->dsv_cpu_ptr) return -1;
   auto *vs = (PvrD12Shader *)desc->vs;
   auto *ps = (PvrD12Shader *)desc->ps;
   if (vs->stage != SUNXI_D12_STAGE_VS || ps->stage != SUNXI_D12_STAGE_PS || !vs->cso || !ps->cso)
      return -2;
   auto *gs = (PvrD12Shader *)desc->gs;
   auto *hs = (PvrD12Shader *)desc->hs;
   auto *ds = (PvrD12Shader *)desc->ds;
   if (gs && (gs->stage != SUNXI_D12_STAGE_GS || !gs->cso)) return -2;
   if ((hs && !ds) || (!hs && ds)) return -2;
   if (hs && (hs->stage != SUNXI_D12_STAGE_HS || !hs->cso || !hs->nir)) return -2;
   if (ds && (ds->stage != SUNXI_D12_STAGE_DS || !ds->nir)) return -2;

   EnterCriticalSection(&c->lock);
   FlushDirtyBuffers(c);
   struct pipe_context *pipe = c->pipe;

   const uint32_t sampleCount = (desc->sample_count > 1u) ? desc->sample_count : 1u;
   const bool isMsaa = sampleCount > 1u;
   const bool clearRt0 = (desc->flags & SUNXI_D12_DRAW_FLAG_CLEAR_RTV0) != 0;
   const bool clearDsv = (desc->flags & SUNXI_D12_DRAW_FLAG_CLEAR_DSV) != 0;
   const bool rtResident = (desc->flags & SUNXI_D12_DRAW_FLAG_RT_RESIDENT) != 0;
   const bool dsvResident = (desc->flags & SUNXI_D12_DRAW_FLAG_DSV_RESIDENT) != 0;
   const bool deferReadback = isMsaa || ((desc->flags & SUNXI_D12_DRAW_FLAG_DEFER_READBACK) != 0);

   struct pipe_framebuffer_state fb = {};
   struct pipe_resource *rts[SUNXI_D12_MAX_RTVS] = {};
   size_t rtSlots[SUNXI_D12_MAX_RTVS] = {};
   bool hasRtSlot[SUNXI_D12_MAX_RTVS] = {};
   uint32_t fbW = 0, fbH = 0;
   for (uint32_t i = 0; i < numRtvs; ++i) {
      const auto &r = desc->rtvs[i];
      if (!r.cpu_ptr || !r.width || !r.height) continue;
      const uint32_t resW = r.res_width ? r.res_width : r.width;
      const uint32_t resH = r.res_height ? r.res_height : r.height;
      const uint32_t resMips = r.res_mip_levels ? r.res_mip_levels : 1u;
      const bool resIs3d = (r.res_is_3d != 0u);
      const bool resIs1d = (r.res_is_1d != 0u);
      const uint32_t resDepth0 = resIs3d ? (r.res_depth_or_array ? r.res_depth_or_array : 1u) : 1u;
      const uint32_t resArray = resIs3d ? 1u : (r.res_depth_or_array ? r.res_depth_or_array : 1u);
      const bool isMultiRt = (resIs1d || resMips > 1u || resArray > 1u || resDepth0 > 1u);
      const bool needUpload = !isMsaa && (isMultiRt || !(rtResident || (i == 0 && clearRt0)));
      const enum pipe_texture_target rtTarget = resIs3d ? PIPE_TEXTURE_3D
                                               : resIs1d ? ((resArray > 1u) ? PIPE_TEXTURE_1D_ARRAY : PIPE_TEXTURE_1D)
                                               : ((resArray > 1u) ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D);
      const unsigned rtBind = (isMsaa || isMultiRt)
         ? (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)
         : (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR);
      /* GPU-resident RT: binds as both RTV & SRV across passes with zero readback/re-upload */
      rts[i] = GetCachedTex(c, r.cpu_ptr, rtTarget, resW, resH, resDepth0, resArray, resMips,
                            r.row_pitch, r.dxgi_format, rtBind, false, needUpload, false,
                            r.alloc_bytes, PIPE_USAGE_DEFAULT, sampleCount, &rtSlots[i]);
      if (!rts[i]) {
         LeaveCriticalSection(&c->lock);
         return -3;
      }
      hasRtSlot[i] = true;
      fb.cbufs[fb.nr_cbufs].texture = rts[i];
      fb.cbufs[fb.nr_cbufs].format = rts[i]->format;
      fb.cbufs[fb.nr_cbufs].level = r.mip_slice < resMips ? r.mip_slice : 0u;
      fb.cbufs[fb.nr_cbufs].first_layer = r.first_array_slice;
      fb.cbufs[fb.nr_cbufs].last_layer = r.first_array_slice;
      if (!fbW) { fbW = r.width; fbH = r.height; }
      ++fb.nr_cbufs;
   }

   struct pipe_resource *dsv = NULL;
   size_t dsvSlot = 0;
   bool hasDsvSlot = false;
   if (desc->dsv_cpu_ptr && desc->dsv_width && desc->dsv_height) {
      const bool needUpload = !isMsaa && !(dsvResident || clearDsv);
      const uint32_t dsvMips = desc->dsv_res_mip_levels ? desc->dsv_res_mip_levels : 1u;
      const uint32_t dsvArr = desc->dsv_res_depth_or_array ? desc->dsv_res_depth_or_array : 1u;
      const enum pipe_texture_target dsvTarget = (dsvArr > 1u) ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D;
      const unsigned dsvBind = isMsaa
         ? PIPE_BIND_DEPTH_STENCIL
         : (PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW);
      dsv = GetCachedTex(c, desc->dsv_cpu_ptr, dsvTarget, desc->dsv_width, desc->dsv_height,
                         1u, dsvArr, dsvMips, desc->dsv_row_pitch, desc->dsv_dxgi_format,
                         dsvBind, true, needUpload, false, 0ULL, PIPE_USAGE_DEFAULT, sampleCount, &dsvSlot);
      if (dsv) {
         hasDsvSlot = true;
         fb.zsbuf.texture = dsv;
         fb.zsbuf.format = dsv->format;
         fb.zsbuf.level = desc->dsv_mip_slice < dsvMips ? desc->dsv_mip_slice : 0u;
         fb.zsbuf.first_layer = desc->dsv_first_array_slice;
         fb.zsbuf.last_layer = desc->dsv_first_array_slice;
         const uint32_t dmw = (desc->dsv_width >> fb.zsbuf.level) ? (desc->dsv_width >> fb.zsbuf.level) : 1u;
         const uint32_t dmh = (desc->dsv_height >> fb.zsbuf.level) ? (desc->dsv_height >> fb.zsbuf.level) : 1u;
         if (!fbW) { fbW = dmw; fbH = dmh; }
      }
   }

   fb.width = fbW;
   fb.height = fbH;
   fb.layers = 1;
   fb.samples = isMsaa ? sampleCount : 0;
   if (!(rtResident && c->has_bound_fb && memcmp(&c->bound_fb, &fb, sizeof(fb)) == 0)) {
      pipe->set_framebuffer_state(pipe, &fb);
      c->bound_fb = fb;
      c->has_bound_fb = true;
   }

   /* GPU-side clear fusion (eliminates multi-MB CPU clear + upload!) */
   if (clearRt0 || clearDsv) {
      unsigned clearBufs = 0;
      union pipe_color_union cc = {};
      if (clearRt0 && fb.nr_cbufs > 0) {
         clearBufs |= PIPE_CLEAR_COLOR0;
         for (int k = 0; k < 4; ++k) cc.f[k] = desc->clear_color[k];
      }
      if (clearDsv && dsv) {
         const struct util_format_description *dfmt = util_format_description(dsv->format);
         if (util_format_has_depth(dfmt))
            clearBufs |= PIPE_CLEAR_DEPTH;
         if (util_format_has_stencil(dfmt))
            clearBufs |= PIPE_CLEAR_STENCIL;
      }
      if (clearBufs) {
         pipe->clear(pipe, clearBufs, ~0u, 0xff, NULL, &cc, desc->clear_depth, desc->clear_stencil);
      }
   }

   /* Rasterizer state (cached CSO — avoids per-draw alloc/delete!) */
   struct pipe_rasterizer_state rast = {};
   const unsigned fill = (desc->fill_mode == 2) ? PIPE_POLYGON_MODE_LINE : PIPE_POLYGON_MODE_FILL;
   rast.fill_front = fill;
   rast.fill_back = fill;
   rast.cull_face = (desc->cull_mode == 2) ? PIPE_FACE_FRONT :
                    (desc->cull_mode == 3) ? PIPE_FACE_BACK : PIPE_FACE_NONE;
   rast.front_ccw = desc->front_ccw ? 1 : 0;
   rast.half_pixel_center = 1;
   rast.clip_halfz = 1;
   rast.depth_clip_near = desc->depth_clip_disable ? 0 : 1;
   rast.depth_clip_far = desc->depth_clip_disable ? 0 : 1;
   rast.depth_clamp = 1;
   if (desc->depth_bias != 0 || desc->slope_scaled_depth_bias != 0.0f) {
      rast.offset_tri = 1;
      rast.offset_line = 1;
      rast.offset_point = 1;
      rast.offset_units = (float)desc->depth_bias;
      rast.offset_scale = desc->slope_scaled_depth_bias;
      rast.offset_clamp = desc->depth_bias_clamp;
   }
   rast.scissor = desc->has_scissor ? 1 : 0;
   rast.multisample = isMsaa ? 1 : 0;
   void *rast_cso = NULL;
   for (size_t i = 0; i < kCsoCacheSlots; ++i) {
      if (c->rast_cache[i].valid && memcmp(&c->rast_cache[i].key, &rast, sizeof(rast)) == 0) {
         rast_cso = c->rast_cache[i].cso;
         break;
      }
   }
   if (!rast_cso) {
      size_t s = c->rast_next++ % kCsoCacheSlots;
      if (c->rast_cache[s].valid && c->rast_cache[s].cso) pipe->delete_rasterizer_state(pipe, c->rast_cache[s].cso);
      c->rast_cache[s].key = rast;
      c->rast_cache[s].cso = pipe->create_rasterizer_state(pipe, &rast);
      c->rast_cache[s].valid = true;
      rast_cso = c->rast_cache[s].cso;
   }
   pipe->bind_rasterizer_state(pipe, rast_cso);

   /* Blend state (cached CSO — prevents native_discard_shader_variants per draw!) */
   bool anyCustomBlend = (desc->independent_blend_enable != 0u) ||
                         (desc->blend_enable != 0u) ||
                         (desc->logic_op_enable != 0u) ||
                         (desc->alpha_to_coverage_enable != 0u) ||
                         (desc->write_mask && desc->write_mask != 0xFu);
   if (anyCustomBlend) {
      struct pipe_blend_state bs = {};
      bs.alpha_to_coverage = desc->alpha_to_coverage_enable ? 1 : 0;
      bs.logicop_enable = desc->logic_op_enable ? 1 : 0;
      bs.logicop_func = TranslateLogicOp(desc->logic_op);
      bs.independent_blend_enable = (!bs.logicop_enable && desc->independent_blend_enable) ? 1 : 0;
      if (bs.independent_blend_enable) {
         for (unsigned i = 0; i < SUNXI_D12_MAX_RTVS; ++i) {
            const auto &rb = desc->rt_blends[i];
            bs.rt[i].blend_enable = rb.blend_enable ? 1 : 0;
            bs.rt[i].rgb_func = TranslateBlendOp(rb.blend_op);
            bs.rt[i].rgb_src_factor = TranslateBlendFactor(rb.src_blend, false);
            bs.rt[i].rgb_dst_factor = TranslateBlendFactor(rb.dst_blend, false);
            bs.rt[i].alpha_func = TranslateBlendOp(rb.blend_op_alpha);
            bs.rt[i].alpha_src_factor = TranslateBlendFactor(rb.src_blend_alpha, true);
            bs.rt[i].alpha_dst_factor = TranslateBlendFactor(rb.dst_blend_alpha, true);
            bs.rt[i].colormask = rb.write_mask ? (rb.write_mask & 0xFu) : PIPE_MASK_RGBA;
         }
      } else {
         for (unsigned i = 0; i < SUNXI_D12_MAX_RTVS; ++i)
            bs.rt[i].colormask = PIPE_MASK_RGBA;
         bs.rt[0].blend_enable = (!bs.logicop_enable && desc->blend_enable) ? 1 : 0;
         bs.rt[0].rgb_func = TranslateBlendOp(desc->blend_op);
         bs.rt[0].rgb_src_factor = TranslateBlendFactor(desc->src_blend, false);
         bs.rt[0].rgb_dst_factor = TranslateBlendFactor(desc->dst_blend, false);
         bs.rt[0].alpha_func = TranslateBlendOp(desc->blend_op_alpha);
         bs.rt[0].alpha_src_factor = TranslateBlendFactor(desc->src_blend_alpha, true);
         bs.rt[0].alpha_dst_factor = TranslateBlendFactor(desc->dst_blend_alpha, true);
         bs.rt[0].colormask = desc->write_mask ? (desc->write_mask & 0xFu) : PIPE_MASK_RGBA;
      }
      void *blend_cso = NULL;
      for (size_t i = 0; i < kCsoCacheSlots; ++i) {
         if (c->blend_cache[i].valid && memcmp(&c->blend_cache[i].key, &bs, sizeof(bs)) == 0) {
            blend_cso = c->blend_cache[i].cso;
            break;
         }
      }
      if (!blend_cso) {
         size_t s = c->blend_next++ % kCsoCacheSlots;
         if (c->blend_cache[s].valid && c->blend_cache[s].cso) pipe->delete_blend_state(pipe, c->blend_cache[s].cso);
         c->blend_cache[s].key = bs;
         c->blend_cache[s].cso = pipe->create_blend_state(pipe, &bs);
         c->blend_cache[s].valid = true;
         blend_cso = c->blend_cache[s].cso;
      }
      pipe->bind_blend_state(pipe, blend_cso);
      struct pipe_blend_color bc = {};
      for (int k = 0; k < 4; ++k) bc.color[k] = desc->blend_factor[k];
      pipe->set_blend_color(pipe, &bc);
   } else {
      pipe->bind_blend_state(pipe, c->blend_default);
   }

   /* Depth/Stencil state (cached CSO) */
   if (dsv && (desc->depth_enable || desc->stencil_enable)) {
      struct pipe_depth_stencil_alpha_state dsa = {};
      dsa.depth_enabled = desc->depth_enable ? 1 : 0;
      dsa.depth_writemask = desc->depth_write ? 1 : 0;
      dsa.depth_func = TranslateCompareFunc(desc->depth_func);
      if (desc->stencil_enable) {
         const uint8_t rMask = (desc->stencil_read_mask || desc->stencil_write_mask ||
                                desc->stencil_front.func || desc->stencil_back.func)
            ? (uint8_t)(desc->stencil_read_mask & 0xFFu) : 0xFFu;
         const uint8_t wMask = (desc->stencil_read_mask || desc->stencil_write_mask ||
                                desc->stencil_front.func || desc->stencil_back.func)
            ? (uint8_t)(desc->stencil_write_mask & 0xFFu) : 0xFFu;
         const bool hasExplicitFace = (desc->stencil_front_enable || desc->stencil_back_enable ||
                                       desc->stencil_front.func || desc->stencil_back.func);
         dsa.stencil[0].enabled = (!hasExplicitFace || desc->stencil_front_enable) ? 1 : 0;
         dsa.stencil[0].func = desc->stencil_front.func ? TranslateCompareFunc(desc->stencil_front.func) : PIPE_FUNC_ALWAYS;
         dsa.stencil[0].fail_op = TranslateStencilOp(desc->stencil_front.fail_op);
         dsa.stencil[0].zfail_op = TranslateStencilOp(desc->stencil_front.depth_fail_op);
         dsa.stencil[0].zpass_op = TranslateStencilOp(desc->stencil_front.pass_op);
         dsa.stencil[0].valuemask = rMask;
         dsa.stencil[0].writemask = wMask;

         dsa.stencil[1].enabled = (!hasExplicitFace || desc->stencil_back_enable) ? 1 : 0;
         dsa.stencil[1].func = desc->stencil_back.func ? TranslateCompareFunc(desc->stencil_back.func) : dsa.stencil[0].func;
         dsa.stencil[1].fail_op = desc->stencil_back.fail_op ? TranslateStencilOp(desc->stencil_back.fail_op) : dsa.stencil[0].fail_op;
         dsa.stencil[1].zfail_op = desc->stencil_back.depth_fail_op ? TranslateStencilOp(desc->stencil_back.depth_fail_op) : dsa.stencil[0].zfail_op;
         dsa.stencil[1].zpass_op = desc->stencil_back.pass_op ? TranslateStencilOp(desc->stencil_back.pass_op) : dsa.stencil[0].zpass_op;
         dsa.stencil[1].valuemask = rMask;
         dsa.stencil[1].writemask = wMask;

         struct pipe_stencil_ref sr = {};
         sr.ref_value[0] = (uint8_t)desc->stencil_ref;
         sr.ref_value[1] = (uint8_t)desc->stencil_ref;
         pipe->set_stencil_ref(pipe, sr);
      }
      void *dsa_cso = NULL;
      for (size_t i = 0; i < kCsoCacheSlots; ++i) {
         if (c->dsa_cache[i].valid && memcmp(&c->dsa_cache[i].key, &dsa, sizeof(dsa)) == 0) {
            dsa_cso = c->dsa_cache[i].cso;
            break;
         }
      }
      if (!dsa_cso) {
         size_t s = c->dsa_next++ % kCsoCacheSlots;
         if (c->dsa_cache[s].valid && c->dsa_cache[s].cso) pipe->delete_depth_stencil_alpha_state(pipe, c->dsa_cache[s].cso);
         c->dsa_cache[s].key = dsa;
         c->dsa_cache[s].cso = pipe->create_depth_stencil_alpha_state(pipe, &dsa);
         c->dsa_cache[s].valid = true;
         dsa_cso = c->dsa_cache[s].cso;
      }
      pipe->bind_depth_stencil_alpha_state(pipe, dsa_cso);
   } else {
      pipe->bind_depth_stencil_alpha_state(pipe, c->dsa_default);
   }

   /* Viewport & scissor */
   struct pipe_viewport_state vp = {};
   float vpw = desc->vp_w > 0.0f ? desc->vp_w : (float)fbW;
   float vph = desc->vp_h > 0.0f ? desc->vp_h : (float)fbH;
   vp.scale[0] = vpw * 0.5f;
   vp.scale[1] = -vph * 0.5f;
   vp.scale[2] = desc->vp_max_z - desc->vp_min_z;
   vp.translate[0] = desc->vp_x + vpw * 0.5f;
   vp.translate[1] = desc->vp_y + vph * 0.5f;
   vp.translate[2] = desc->vp_min_z;
   vp.swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
   vp.swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
   vp.swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
   vp.swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   if (desc->has_scissor) {
      struct pipe_scissor_state sc = {};
      sc.minx = (unsigned)(desc->sc_left > 0 ? desc->sc_left : 0);
      sc.miny = (unsigned)(desc->sc_top > 0 ? desc->sc_top : 0);
      sc.maxx = (unsigned)(desc->sc_right > 0 ? desc->sc_right : (int32_t)fbW);
      sc.maxy = (unsigned)(desc->sc_bottom > 0 ? desc->sc_bottom : (int32_t)fbH);
      pipe->set_scissor_states(pipe, 0, 1, &sc);
   }

   /* Vertex elements (cached CSO) & cached vertex buffers */
   PvrVelemKey vkey = {};
   if (desc->num_elems > 0) {
      unsigned maxReg = 0;
      for (uint32_t i = 0; i < desc->num_elems && i < SUNXI_D12_MAX_ELEMS; ++i) {
         const auto &e = desc->elems[i];
         unsigned reg = e.input_register < SUNXI_D12_MAX_ELEMS ? e.input_register : i;
         if (reg + 1 > maxReg) maxReg = reg + 1;
         vkey.elems[reg].src_offset = e.aligned_byte_offset;
         vkey.elems[reg].instance_divisor = e.instance_step_rate;
         vkey.elems[reg].vertex_buffer_index = e.input_slot;
         vkey.elems[reg].src_format = FormatTranslate((DXGI_FORMAT)e.dxgi_format, false);
         vkey.elems[reg].src_stride = (e.input_slot < desc->num_vbs) ? desc->vbs[e.input_slot].stride_bytes : 0;
      }
      vkey.count = maxReg;
   }
   void *velems_cso = NULL;
   for (size_t i = 0; i < kCsoCacheSlots; ++i) {
      if (c->velem_cache[i].valid && memcmp(&c->velem_cache[i].key, &vkey, sizeof(vkey)) == 0) {
         velems_cso = c->velem_cache[i].cso;
         break;
      }
   }
   if (!velems_cso) {
      size_t s = c->velem_next++ % kCsoCacheSlots;
      if (c->velem_cache[s].valid && c->velem_cache[s].cso) pipe->delete_vertex_elements_state(pipe, c->velem_cache[s].cso);
      c->velem_cache[s].key = vkey;
      c->velem_cache[s].cso = pipe->create_vertex_elements_state(pipe, vkey.count, vkey.elems);
      c->velem_cache[s].valid = true;
      velems_cso = c->velem_cache[s].cso;
   }
   pipe->bind_vertex_elements_state(pipe, velems_cso);
   if (desc->num_elems > 0 && desc->num_vbs > 0) {
      struct pipe_vertex_buffer pvbs[SUNXI_D12_MAX_VBS] = {};
      for (uint32_t i = 0; i < desc->num_vbs && i < SUNXI_D12_MAX_VBS; ++i) {
         if (desc->vbs[i].cpu_ptr && desc->vbs[i].size_bytes) {
            pvbs[i].buffer.resource = GetCachedBuffer(c, desc->vbs[i].cpu_ptr,
                                                      desc->vbs[i].size_bytes, PIPE_BIND_VERTEX_BUFFER);
            pvbs[i].buffer_offset = 0;
         }
      }
      pipe->set_vertex_buffers(pipe, desc->num_vbs, pvbs);
   }

   /* CBVs (cached BOs, updated on hash change).
    * pvr_native's default constant buffer (slot 0 on VS/FS/GS) rejects bindings
    * larger than shader_caps[stage].max_const_buffer0_size by silently unbinding
    * them. Clamp per-stage slot-0 sizes (e.g. Root CBVs into large upload heaps)
    * while preserving full UBO sizes for slots >= 1 and TCS/TES. */
   auto bindGfxCbv = [&](mesa_shader_stage st, struct pipe_resource *res, uint32_t slot, uint64_t bytes) {
      struct pipe_constant_buffer pcb = {};
      pcb.buffer = res;
      uint64_t sz = bytes;
      if (slot == 0u && (st == MESA_SHADER_VERTEX || st == MESA_SHADER_FRAGMENT || st == MESA_SHADER_GEOMETRY)) {
         const uint64_t cap = c->screen->shader_caps[st].max_const_buffer0_size;
         if (cap && sz > cap) sz = cap;
      }
      sz &= ~3ULL;
      if (!sz) return;
      pcb.buffer_size = (unsigned)sz;
      pipe->set_constant_buffer(pipe, st, slot, &pcb);
   };
   for (uint32_t i = 0; i < desc->num_cbvs && i < SUNXI_D12_MAX_CBVS; ++i) {
      const auto &cb = desc->cbvs[i];
      if (!cb.cpu_ptr || !cb.size_bytes) continue;
      uint64_t uploadBytes = cb.size_bytes;
      if (cb.slot == 0u && !(hs && ds)) {
         const uint64_t vsCap = c->screen->shader_caps[MESA_SHADER_VERTEX].max_const_buffer0_size;
         const uint64_t fsCap = c->screen->shader_caps[MESA_SHADER_FRAGMENT].max_const_buffer0_size;
         const uint64_t maxCap = (vsCap > fsCap) ? vsCap : fsCap;
         if (maxCap && uploadBytes > maxCap) uploadBytes = maxCap;
      }
      struct pipe_resource *res = GetCachedBuffer(c, cb.cpu_ptr, uploadBytes, PIPE_BIND_CONSTANT_BUFFER);
      bindGfxCbv(MESA_SHADER_VERTEX, res, cb.slot, uploadBytes);
      bindGfxCbv(MESA_SHADER_FRAGMENT, res, cb.slot, uploadBytes);
      if (gs) bindGfxCbv(MESA_SHADER_GEOMETRY, res, cb.slot, uploadBytes);
      if (hs && ds) {
         bindGfxCbv(MESA_SHADER_TESS_CTRL, res, cb.slot, uploadBytes);
         bindGfxCbv(MESA_SHADER_TESS_EVAL, res, cb.slot, uploadBytes);
      }
   }

   /* Texture/Typed-Buffer SRVs + Dynamic/Static Samplers for PS (and VS/GS/HS/DS if needed) */
   struct pipe_sampler_view *psSvs[DXBC_NIR_MAX_TEX_SLOTS] = {};
   const unsigned psMaxTex = BindStageTexAndSamplers(
      c, MESA_SHADER_FRAGMENT, ps,
      desc->tex_srvs, desc->num_tex_srvs,
      desc->buf_srvs, desc->num_buf_srvs,
      desc->samplers, desc->num_samplers,
      psSvs);
   struct pipe_sampler_view *vsSvs[DXBC_NIR_MAX_TEX_SLOTS] = {};
   unsigned vsMaxTex = 0;
   if (vs->bindings.tex_count > 0) {
      vsMaxTex = BindStageTexAndSamplers(
         c, MESA_SHADER_VERTEX, vs,
         desc->tex_srvs, desc->num_tex_srvs,
         desc->buf_srvs, desc->num_buf_srvs,
         desc->samplers, desc->num_samplers,
         vsSvs);
   }
   struct pipe_sampler_view *gsSvs[DXBC_NIR_MAX_TEX_SLOTS] = {};
   unsigned gsMaxTex = 0;
   if (gs && gs->bindings.tex_count > 0) {
      gsMaxTex = BindStageTexAndSamplers(
         c, MESA_SHADER_GEOMETRY, gs,
         desc->tex_srvs, desc->num_tex_srvs,
         desc->buf_srvs, desc->num_buf_srvs,
         desc->samplers, desc->num_samplers,
         gsSvs);
   }
   struct pipe_sampler_view *hsSvs[DXBC_NIR_MAX_TEX_SLOTS] = {};
   unsigned hsMaxTex = 0;
   if (hs && ds && hs->bindings.tex_count > 0) {
      hsMaxTex = BindStageTexAndSamplers(
         c, MESA_SHADER_TESS_CTRL, hs,
         desc->tex_srvs, desc->num_tex_srvs,
         desc->buf_srvs, desc->num_buf_srvs,
         desc->samplers, desc->num_samplers,
         hsSvs);
   }
   struct pipe_sampler_view *dsSvs[DXBC_NIR_MAX_TEX_SLOTS] = {};
   unsigned dsMaxTex = 0;
   if (hs && ds && ds->bindings.tex_count > 0) {
      dsMaxTex = BindStageTexAndSamplers(
         c, MESA_SHADER_TESS_EVAL, ds,
         desc->tex_srvs, desc->num_tex_srvs,
         desc->buf_srvs, desc->num_buf_srvs,
         desc->samplers, desc->num_samplers,
         dsSvs);
   }

   /* PS/VS/GS/HS/DS Buffer SRVs, Buffer UAVs, and RWTexture2D UAVs */
   struct pipe_resource *drawBufSrvRes[SUNXI_D12_MAX_SRVS] = {};
   struct pipe_resource *drawBufUavRes[SUNXI_D12_MAX_UAVS] = {};
   struct pipe_resource *drawTexUavRes[SUNXI_D12_MAX_TEX_UAVS] = {};
   const bool hasDrawUavs = (desc->num_buf_uavs > 0 || desc->num_tex_uavs > 0);
   const bool needPsBindings = hasDrawUavs || ps->bindings.num_ssbos > 0 || ps->bindings.images != 0;
   const bool needVsSsbos = (vs->bindings.num_ssbos > 0 && desc->num_buf_srvs > 0);
   const bool needGsSsbos = (gs && gs->bindings.num_ssbos > 0 && desc->num_buf_srvs > 0);
   const bool needHsSsbos = (hs && ds && hs->bindings.num_ssbos > 0 && desc->num_buf_srvs > 0);
   const bool needDsSsbos = (hs && ds && ds->bindings.num_ssbos > 0 && desc->num_buf_srvs > 0);
   if (needPsBindings || needVsSsbos || needGsSsbos || needHsSsbos || needDsSsbos) {
      for (uint32_t i = 0; i < desc->num_buf_srvs && i < SUNXI_D12_MAX_SRVS; ++i) {
         const auto &s = desc->buf_srvs[i];
         if (!s.cpu_ptr || !s.size_bytes || s.is_typed) continue;
         drawBufSrvRes[i] = GetCachedBuffer(c, s.cpu_ptr, s.size_bytes, PIPE_BIND_SHADER_BUFFER);
      }
      for (uint32_t i = 0; i < desc->num_buf_uavs && i < SUNXI_D12_MAX_UAVS; ++i) {
         const auto &u = desc->buf_uavs[i];
         if (!u.cpu_ptr || !u.size_bytes) continue;
         unsigned bind = u.is_typed ? PIPE_BIND_SHADER_IMAGE : PIPE_BIND_SHADER_BUFFER;
         drawBufUavRes[i] = CreateUploadBuffer(pipe, u.cpu_ptr, u.size_bytes, bind);
      }
      for (uint32_t i = 0; i < desc->num_tex_uavs && i < SUNXI_D12_MAX_TEX_UAVS; ++i) {
         const auto &tu = desc->tex_uavs[i];
         if (!tu.cpu_ptr || !tu.width || !tu.height || tu.slot >= 8u) continue;
         drawTexUavRes[i] = CreateUploadTex2D(pipe, tu, PIPE_BIND_SHADER_IMAGE | PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      }
      if (needPsBindings && pipe->set_shader_images) {
         struct pipe_image_view psImgs[8] = {};
         for (uint32_t i = 0; i < desc->num_buf_uavs && i < SUNXI_D12_MAX_UAVS; ++i) {
            const auto &u = desc->buf_uavs[i];
            if (!u.is_typed || !drawBufUavRes[i] || u.slot >= 8u) continue;
            psImgs[u.slot].resource = drawBufUavRes[i];
            psImgs[u.slot].format = FormatTranslate((DXGI_FORMAT)u.dxgi_format, false);
            psImgs[u.slot].access = PIPE_IMAGE_ACCESS_READ_WRITE;
            psImgs[u.slot].shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
            psImgs[u.slot].u.buf.offset = 0;
            psImgs[u.slot].u.buf.size = (unsigned)u.size_bytes;
         }
         for (uint32_t i = 0; i < desc->num_tex_uavs && i < SUNXI_D12_MAX_TEX_UAVS; ++i) {
            const auto &tu = desc->tex_uavs[i];
            if (!drawTexUavRes[i] || tu.slot >= 8u) continue;
            psImgs[tu.slot].resource = drawTexUavRes[i];
            psImgs[tu.slot].format = drawTexUavRes[i]->format;
            psImgs[tu.slot].access = PIPE_IMAGE_ACCESS_READ_WRITE;
            psImgs[tu.slot].shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
            const uint32_t lvl = tu.most_detailed_mip <= drawTexUavRes[i]->last_level ? tu.most_detailed_mip : 0u;
            psImgs[tu.slot].u.tex.level = lvl;
            const uint32_t maxLayers = (drawTexUavRes[i]->target == PIPE_TEXTURE_3D)
               ? ((drawTexUavRes[i]->depth0 >> lvl) ? (drawTexUavRes[i]->depth0 >> lvl) : 1u)
               : drawTexUavRes[i]->array_size;
            const uint32_t firstL = tu.first_array_slice < maxLayers ? tu.first_array_slice : 0u;
            uint32_t lastL = maxLayers - 1u;
            if (tu.view_array_size && tu.view_array_size != 0xFFFFFFFFu) {
               uint32_t ll = firstL + tu.view_array_size - 1u;
               if (ll < lastL) lastL = ll;
            }
            psImgs[tu.slot].u.tex.first_layer = firstL;
            psImgs[tu.slot].u.tex.last_layer = lastL;
         }
         pipe->set_shader_images(pipe, MESA_SHADER_FRAGMENT, 0, 8, 0, psImgs);
      }
      auto bindStageSsbos = [&](mesa_shader_stage st, const PvrD12Shader *sh) {
         if (!pipe->set_shader_buffers || !sh || sh->bindings.num_ssbos == 0) return;
         struct pipe_shader_buffer ssbos[DXBC_NIR_MAX_SSBOS] = {};
         unsigned writable = 0;
         for (unsigned k = 0; k < sh->bindings.num_ssbos && k < DXBC_NIR_MAX_SSBOS; ++k) {
            unsigned reg = sh->bindings.ssbo_reg[k];
            if (sh->bindings.ssbo_srv[k]) {
               for (uint32_t i = 0; i < desc->num_buf_srvs && i < SUNXI_D12_MAX_SRVS; ++i) {
                  if (desc->buf_srvs[i].slot == reg && drawBufSrvRes[i]) {
                     ssbos[k].buffer = drawBufSrvRes[i];
                     ssbos[k].buffer_offset = 0;
                     ssbos[k].buffer_size = (unsigned)desc->buf_srvs[i].size_bytes;
                     break;
                  }
               }
            } else {
               for (uint32_t i = 0; i < desc->num_buf_uavs && i < SUNXI_D12_MAX_UAVS; ++i) {
                  if (desc->buf_uavs[i].slot == reg && drawBufUavRes[i]) {
                     ssbos[k].buffer = drawBufUavRes[i];
                     ssbos[k].buffer_offset = 0;
                     ssbos[k].buffer_size = (unsigned)desc->buf_uavs[i].size_bytes;
                     writable |= 1u << k;
                     break;
                  }
               }
            }
         }
         pipe->set_shader_buffers(pipe, st, 0, DXBC_NIR_MAX_SSBOS, ssbos, writable);
      };
      bindStageSsbos(MESA_SHADER_FRAGMENT, ps);
      bindStageSsbos(MESA_SHADER_VERTEX, vs);
      if (needGsSsbos) bindStageSsbos(MESA_SHADER_GEOMETRY, gs);
      if (needHsSsbos) bindStageSsbos(MESA_SHADER_TESS_CTRL, hs);
      if (needDsSsbos) bindStageSsbos(MESA_SHADER_TESS_EVAL, ds);
   }

   void *tesCso = NULL;
   if (hs && ds) {
      tesCso = GetOrCreateTesCso(pipe, ds, hs);
      if (!tesCso) {
         LeaveCriticalSection(&c->lock);
         return -7;
      }
   }

   void *fsCso = IsDualSrcBlend(desc) ? GetOrCreateDualSrcFsCso(pipe, ps) : ps->cso;
   pipe->bind_vs_state(pipe, vs->cso);
   if (pipe->bind_tcs_state) pipe->bind_tcs_state(pipe, (hs && ds) ? hs->cso : NULL);
   if (pipe->bind_tes_state) pipe->bind_tes_state(pipe, (hs && ds) ? tesCso : NULL);
   if (pipe->bind_gs_state) pipe->bind_gs_state(pipe, gs ? gs->cso : NULL);
   pipe->bind_fs_state(pipe, fsCso);

   if (desc->topology >= 33u && desc->topology <= 64u && pipe->set_patch_vertices) {
      pipe->set_patch_vertices(pipe, (uint8_t)(desc->topology - 32u));
   }

   struct pipe_draw_info info = {};
   info.mode = TranslateTopology(desc->topology);
   info.instance_count = desc->instance_count ? desc->instance_count : 1;
   info.start_instance = desc->start_instance;
   struct pipe_draw_start_count_bias draw = {};
   draw.start = desc->start;
   draw.count = desc->count;
   draw.index_bias = desc->base_vertex;

   if (desc->indexed && desc->ib_cpu_ptr && desc->ib_size_bytes) {
      info.index_size = (desc->ib_dxgi_format == 57 /* DXGI_FORMAT_R16_UINT */) ? 2 : 4;
      info.index.resource = GetCachedBuffer(c, desc->ib_cpu_ptr, desc->ib_size_bytes, PIPE_BIND_INDEX_BUFFER);
      info.index_bounds_valid = false;
   }

   pipe->draw_vbo(pipe, &info, 0, NULL, &draw, 1);

   if (hasDsvSlot && c->tex_cache[dsvSlot].res == dsv) {
      c->tex_cache[dsvSlot].gpu_depth_valid = true;
   }

   const bool doReadback = !deferReadback || hasDrawUavs;
   if (hasDrawUavs) {
      pipe->memory_barrier(pipe, PIPE_BARRIER_ALL);
      for (uint32_t i = 0; i < desc->num_buf_uavs && i < SUNXI_D12_MAX_UAVS; ++i) {
         if (drawBufUavRes[i] && desc->buf_uavs[i].cpu_ptr && desc->buf_uavs[i].size_bytes) {
            pipe_buffer_read(pipe, drawBufUavRes[i], 0, (unsigned)desc->buf_uavs[i].size_bytes, desc->buf_uavs[i].cpu_ptr);
            InvalidateCacheForPtr(c, desc->buf_uavs[i].cpu_ptr);
         }
      }
      for (uint32_t i = 0; i < desc->num_tex_uavs && i < SUNXI_D12_MAX_TEX_UAVS; ++i) {
         if (drawTexUavRes[i]) {
            ReadbackTex2D(pipe, drawTexUavRes[i], desc->tex_uavs[i]);
            InvalidateCacheForPtr(c, desc->tex_uavs[i].cpu_ptr);
         }
      }
   }

   if (doReadback && !isMsaa) {
      if (numRtvs == 0 && !hasDrawUavs) {
         UnbindBoundFb(c);
         pipe->flush(pipe, NULL, 0);
      }
      for (uint32_t i = 0; i < numRtvs; ++i) {
         const auto &r = desc->rtvs[i];
         if (!rts[i] || !r.cpu_ptr) continue;
         struct pipe_box rbox;
         u_box_2d_zslice(0, 0, r.first_array_slice, r.width, r.height, &rbox);
         struct pipe_transfer *xfer = NULL;
         void *mapped = pipe->texture_map(pipe, rts[i], r.mip_slice, PIPE_MAP_READ, &rbox, &xfer);
         if (mapped && xfer) {
            const unsigned rowBytes = r.width * util_format_get_blocksize(rts[i]->format);
            uint8_t *dstBase = (uint8_t *)r.cpu_ptr + r.subres_offset;
            if (r.row_pitch == (uint32_t)xfer->stride && rowBytes <= (uint32_t)xfer->stride) {
               memcpy(dstBase, mapped, (size_t)r.height * r.row_pitch);
            } else {
               for (uint32_t y = 0; y < r.height; ++y) {
                  memcpy(dstBase + (size_t)y * r.row_pitch,
                         (const uint8_t *)mapped + (size_t)y * xfer->stride, rowBytes);
               }
            }
            pipe->texture_unmap(pipe, xfer);
            InvalidateCacheForPtr(c, r.cpu_ptr);
         }
         if (hasRtSlot[i] && c->tex_cache[rtSlots[i]].res == rts[i]) {
            c->tex_cache[rtSlots[i]].gpu_dirty = false;
            c->tex_cache[rtSlots[i]].dirty_mask = 0;
         }
      }
   } else if (!isMsaa) {
      for (uint32_t i = 0; i < numRtvs; ++i) {
         if (hasRtSlot[i] && c->tex_cache[rtSlots[i]].res == rts[i]) {
            auto &re = c->tex_cache[rtSlots[i]];
            const auto &r = desc->rtvs[i];
            const uint32_t mips = re.mip_levels ? re.mip_levels : 1u;
            const uint32_t subIdx = r.first_array_slice * mips + r.mip_slice;
            re.gpu_dirty = true;
            re.gpu_valid = true;
            re.dirty_mask |= (subIdx < 64u) ? (1ULL << subIdx) : ~0ULL;
         }
      }
   }

   /* Release only per-draw sampler views & temporary UAVs; cached CSOs & BOs stay resident across frames! */
   if (doReadback && !isMsaa) {
      UnbindBoundFb(c);
   }
   if (pipe->bind_gs_state && gs) pipe->bind_gs_state(pipe, NULL);
   if (pipe->bind_tcs_state && hs) pipe->bind_tcs_state(pipe, NULL);
   if (pipe->bind_tes_state && ds) pipe->bind_tes_state(pipe, NULL);
   UnbindStageTex(pipe, MESA_SHADER_FRAGMENT, psSvs, psMaxTex);
   UnbindStageTex(pipe, MESA_SHADER_VERTEX, vsSvs, vsMaxTex);
   UnbindStageTex(pipe, MESA_SHADER_GEOMETRY, gsSvs, gsMaxTex);
   UnbindStageTex(pipe, MESA_SHADER_TESS_CTRL, hsSvs, hsMaxTex);
   UnbindStageTex(pipe, MESA_SHADER_TESS_EVAL, dsSvs, dsMaxTex);
   if (needPsBindings) {
      if (pipe->set_shader_images) pipe->set_shader_images(pipe, MESA_SHADER_FRAGMENT, 0, 8, 0, NULL);
      if (pipe->set_shader_buffers) pipe->set_shader_buffers(pipe, MESA_SHADER_FRAGMENT, 0, DXBC_NIR_MAX_SSBOS, NULL, 0);
   }
   if (needVsSsbos && pipe->set_shader_buffers) {
      pipe->set_shader_buffers(pipe, MESA_SHADER_VERTEX, 0, DXBC_NIR_MAX_SSBOS, NULL, 0);
   }
   if (needGsSsbos && pipe->set_shader_buffers) {
      pipe->set_shader_buffers(pipe, MESA_SHADER_GEOMETRY, 0, DXBC_NIR_MAX_SSBOS, NULL, 0);
   }
   if (needHsSsbos && pipe->set_shader_buffers) {
      pipe->set_shader_buffers(pipe, MESA_SHADER_TESS_CTRL, 0, DXBC_NIR_MAX_SSBOS, NULL, 0);
   }
   if (needDsSsbos && pipe->set_shader_buffers) {
      pipe->set_shader_buffers(pipe, MESA_SHADER_TESS_EVAL, 0, DXBC_NIR_MAX_SSBOS, NULL, 0);
   }
   for (uint32_t i = 0; i < SUNXI_D12_MAX_UAVS; ++i) pipe_resource_reference(&drawBufUavRes[i], NULL);
   for (uint32_t i = 0; i < SUNXI_D12_MAX_TEX_UAVS; ++i) pipe_resource_reference(&drawTexUavRes[i], NULL);
   for (uint32_t i = 0; i < desc->num_cbvs && i < SUNXI_D12_MAX_CBVS; ++i) {
      pipe->set_constant_buffer(pipe, MESA_SHADER_VERTEX, desc->cbvs[i].slot, NULL);
      pipe->set_constant_buffer(pipe, MESA_SHADER_FRAGMENT, desc->cbvs[i].slot, NULL);
      if (gs) pipe->set_constant_buffer(pipe, MESA_SHADER_GEOMETRY, desc->cbvs[i].slot, NULL);
      if (hs && ds) {
         pipe->set_constant_buffer(pipe, MESA_SHADER_TESS_CTRL, desc->cbvs[i].slot, NULL);
         pipe->set_constant_buffer(pipe, MESA_SHADER_TESS_EVAL, desc->cbvs[i].slot, NULL);
      }
   }

   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrD12SyncCpu(void *ctx, void *cpu_ptr, uint32_t invalidate_after)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !c->pipe) return -1;
   EnterCriticalSection(&c->lock);
   if (!cpu_ptr) {
      FlushDirtyBuffers(c, true);
      for (size_t i = 0; i < kBufCacheSlots; ++i) {
         auto &b = c->buf_cache[i];
         if (b.res && b.gpu_only) {
            if (b.cpu_ptr && b.size_bytes) {
               c->pipe->memory_barrier(c->pipe, PIPE_BARRIER_ALL);
               pipe_buffer_read(c->pipe, b.res, 0, (unsigned)b.size_bytes, b.cpu_ptr);
               b.hash = QuickHash(b.cpu_ptr, (size_t)b.size_bytes);
            }
            b.gpu_only = false;
         }
      }
      FlushDirtyTextures(c, NULL);
      if (invalidate_after) {
         for (size_t i = 0; i < kBufCacheSlots; ++i) {
            if (c->buf_cache[i].res) {
               c->buf_cache[i].gpu_only = false;
               c->buf_cache[i].hash ^= 0x9e3779b97f4a7c15ULL;
            }
         }
         for (size_t i = 0; i < kTexCacheSlots; ++i) {
            if (c->tex_cache[i].res && !c->tex_cache[i].share_imported) {
               c->tex_cache[i].gpu_dirty = false;
               c->tex_cache[i].gpu_valid = false;
               c->tex_cache[i].gpu_only = false;
               c->tex_cache[i].gpu_depth_valid = false;
               c->tex_cache[i].dirty_mask = 0;
               c->tex_cache[i].hash ^= 0x9e3779b97f4a7c15ULL;
            }
         }
      }
   } else {
      /* Flush any dirty or gpu_only buffer overlapping cpu_ptr */
      bool needBufFlush = false;
      for (size_t i = 0; i < kBufCacheSlots; ++i) {
         const auto &b = c->buf_cache[i];
         if (b.res && (b.gpu_dirty || b.gpu_only) &&
             (b.cpu_ptr == cpu_ptr || RangesOverlap(b.cpu_ptr, b.size_bytes, cpu_ptr, 64u))) {
            needBufFlush = true;
            break;
         }
      }
      if (needBufFlush) {
         c->pipe->memory_barrier(c->pipe, PIPE_BARRIER_ALL);
         for (size_t i = 0; i < kBufCacheSlots; ++i) {
            auto &b = c->buf_cache[i];
            if (b.res && (b.gpu_dirty || b.gpu_only) &&
                (b.cpu_ptr == cpu_ptr || RangesOverlap(b.cpu_ptr, b.size_bytes, cpu_ptr, 64u))) {
               if (!invalidate_after && b.cpu_ptr && b.size_bytes) {
                  pipe_buffer_read(c->pipe, b.res, 0, (unsigned)b.size_bytes, b.cpu_ptr);
                  b.hash = QuickHash(b.cpu_ptr, (size_t)b.size_bytes);
               }
               b.gpu_dirty = false;
               b.gpu_only = false;
            }
         }
      }

      /* Flush matching GPU-dirty textures (including imported shared textures when CPU reads them) */
      for (size_t i = 0; i < kTexCacheSlots; ++i) {
         auto &e = c->tex_cache[i];
         if (!e.res || e.cpu_ptr != cpu_ptr) continue;
         if (e.gpu_dirty || e.share_imported) {
            const bool wasImp = e.share_imported;
            if (wasImp) e.gpu_dirty = true;
            FlushTexEntry(c, e);
            if (wasImp) {
               e.share_imported = true;
               e.gpu_dirty = false;
            }
         }
         if (invalidate_after && !e.share_imported) {
            if (IsResInBoundFb(c, e.res)) UnbindBoundFb(c);
            e.gpu_dirty = false;
            e.gpu_valid = false;
            e.gpu_only = false;
            e.gpu_depth_valid = false;
            e.dirty_mask = 0;
            e.hash ^= 0x9e3779b97f4a7c15ULL;
         }
      }
      if (invalidate_after) {
         for (size_t i = 0; i < kBufCacheSlots; ++i) {
            if (c->buf_cache[i].res &&
                (c->buf_cache[i].cpu_ptr == cpu_ptr ||
                 RangesOverlap(c->buf_cache[i].cpu_ptr, c->buf_cache[i].size_bytes, cpu_ptr, 64u))) {
               c->buf_cache[i].gpu_only = false;
               c->buf_cache[i].hash ^= 0x9e3779b97f4a7c15ULL;
            }
         }
      }
   }
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" void __stdcall SunxiPvrD12EvictPtr(void *ctx, void *cpu_ptr)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !cpu_ptr) return;
   EnterCriticalSection(&c->lock);
   for (size_t i = 0; i < kTexCacheSlots; ++i) {
      auto &e = c->tex_cache[i];
      if (e.res && e.cpu_ptr == cpu_ptr) {
         if (IsResInBoundFb(c, e.res)) UnbindBoundFb(c);
         pipe_resource_reference(&e.res, NULL);
         memset(&e, 0, sizeof(e));
      }
   }
   for (size_t i = 0; i < kBufCacheSlots; ++i) {
      auto &b = c->buf_cache[i];
      if (b.res && b.cpu_ptr == cpu_ptr) {
         pipe_resource_reference(&b.res, NULL);
         memset(&b, 0, sizeof(b));
      }
   }
   LeaveCriticalSection(&c->lock);
}

/* TBDR discard hint (D3D12 RenderPass DISCARD / DiscardResource): invokes
 * pipe_context::invalidate_resource (PowerVR pvr_native_discard_fragment_zs)
 * to omit off-chip DRAM load/store and drops stale CPU readback flag. */
extern "C" void __stdcall SunxiPvrD12InvalidateTex(void *ctx, void *cpu_ptr)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !c->pipe || !cpu_ptr) return;
   EnterCriticalSection(&c->lock);
   for (size_t i = 0; i < kTexCacheSlots; ++i) {
      auto &e = c->tex_cache[i];
      if (e.res && e.cpu_ptr == cpu_ptr) {
         if (c->pipe->invalidate_resource)
            c->pipe->invalidate_resource(c->pipe, e.res);
         e.gpu_dirty = false;
      }
   }
   LeaveCriticalSection(&c->lock);
}

extern "C" int __stdcall SunxiPvrD12CopyTex(void *ctx, const SunxiPvrD12CopyTexDesc *d)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !c->pipe || !d || !d->src_cpu_ptr || !d->dst_cpu_ptr || !d->width || !d->height)
      return -1;
   EnterCriticalSection(&c->lock);
   /* Only accelerate GPU-to-GPU copy when source is already resident on GPU */
   size_t srcSlot = kTexCacheSlots;
   for (size_t i = 0; i < kTexCacheSlots; ++i) {
      const auto &e = c->tex_cache[i];
      if (e.res && e.cpu_ptr == d->src_cpu_ptr && (e.gpu_dirty || e.gpu_valid || e.share_imported) &&
          e.sample_count == 1u && e.width == d->src_width && e.height == d->src_height) {
         srcSlot = i;
         break;
      }
   }
   if (srcSlot == kTexCacheSlots) {
      LeaveCriticalSection(&c->lock);
      return -2; /* caller falls back to CPU path */
   }

   struct pipe_resource *srcRes = c->tex_cache[srcSlot].res;
   if (IsResInBoundFb(c, srcRes)) UnbindBoundFb(c);

   const uint32_t dstMips = d->dst_mip_levels ? d->dst_mip_levels : 1u;
   const uint32_t dstArr = d->dst_depth_or_array ? d->dst_depth_or_array : 1u;
   const enum pipe_texture_target dstTarget = (dstArr > 1u) ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D;
   const bool fullOverwrite = (d->dst_x == 0u && d->dst_y == 0u &&
                               d->width == d->dst_width && d->height == d->dst_height &&
                               dstMips == 1u && dstArr == 1u);
   const unsigned dstBind = (dstMips > 1u || dstArr > 1u)
      ? (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)
      : (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR);
   size_t dstSlot = 0;
   struct pipe_resource *dstRes = GetCachedTex(
      c, d->dst_cpu_ptr, dstTarget, d->dst_width, d->dst_height, 1u, dstArr, dstMips,
      d->dst_row_pitch, d->dst_dxgi_format, dstBind, false, !fullOverwrite, false,
      0ULL, PIPE_USAGE_DEFAULT, 1u, &dstSlot);
   if (!dstRes) {
      LeaveCriticalSection(&c->lock);
      return -3;
   }
   if (IsResInBoundFb(c, dstRes)) UnbindBoundFb(c);

   struct pipe_blit_info blit = {};
   blit.src.resource = srcRes;
   blit.src.level = d->src_mip;
   blit.src.format = srcRes->format;
   blit.src.box.x = (int)d->src_x;
   blit.src.box.y = (int)d->src_y;
   blit.src.box.z = (int)(d->src_slice + d->src_z);
   blit.src.box.width = (int)d->width;
   blit.src.box.height = (int)d->height;
   blit.src.box.depth = (int)(d->depth ? d->depth : 1u);
   blit.dst.resource = dstRes;
   blit.dst.level = d->dst_mip;
   blit.dst.format = dstRes->format;
   blit.dst.box.x = (int)d->dst_x;
   blit.dst.box.y = (int)d->dst_y;
   blit.dst.box.z = (int)(d->dst_slice + d->dst_z);
   blit.dst.box.width = (int)d->width;
   blit.dst.box.height = (int)d->height;
   blit.dst.box.depth = (int)(d->depth ? d->depth : 1u);
   blit.mask = PIPE_MASK_RGBA;
   blit.filter = PIPE_TEX_FILTER_NEAREST;
   c->pipe->blit(c->pipe, &blit);

   auto &de = c->tex_cache[dstSlot];
   if (de.res == dstRes) {
      const uint32_t subIdx = d->dst_slice * dstMips + d->dst_mip;
      de.gpu_dirty = true;
      de.gpu_valid = true;
      if (fullOverwrite) de.gpu_only = true;
      de.dirty_mask |= (subIdx < 64u) ? (1ULL << subIdx) : ~0ULL;
   }
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrD12ShareExport(
   void *ctx, void *cpu_ptr, uint64_t share_token,
   uint32_t width, uint32_t height, uint32_t row_pitch, uint32_t dxgi_format,
   uint32_t is_presentable)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !c->pipe || !c->screen || !cpu_ptr || !share_token || !width || !height)
      return -1;
   if (!pvr_native_owns_screen(c->screen))
      return -2;
   EnterCriticalSection(&c->lock);
   const unsigned bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHARED | PIPE_BIND_LINEAR;
   const unsigned flags = is_presentable ? SUNXI_D12_RESOURCE_FLAG_ENGINE : 0u;
   size_t slot = 0;
   struct pipe_resource *res = GetCachedTex(
      c, cpu_ptr, PIPE_TEXTURE_2D, width, height, 1u, 1u, 1u,
      row_pitch, dxgi_format, bind, false, false, false,
      0ULL, PIPE_USAGE_DEFAULT, 1u, &slot, flags);
   if (!res) {
      LeaveCriticalSection(&c->lock);
      return -3;
   }
   UnbindBoundFb(c);
   const bool ok = pvr_native_share_export(c->pipe, res, share_token);
   if (ok) {
      c->tex_cache[slot].share_exported = true;
      c->tex_cache[slot].share_token = share_token;
      c->tex_cache[slot].gpu_valid = true;
   }
   LeaveCriticalSection(&c->lock);
   return ok ? 0 : -4;
}

extern "C" int __stdcall SunxiPvrD12ShareImport(
   void *ctx, void *cpu_ptr, uint64_t share_token,
   uint32_t width, uint32_t height, uint32_t share_pitch, uint32_t row_pitch,
   uint32_t dxgi_format)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !c->pipe || !c->screen || !cpu_ptr || !share_token || !width || !height)
      return -1;
   if (!pvr_native_owns_screen(c->screen))
      return -2;
   enum pipe_format fmt = FormatTranslate((DXGI_FORMAT)dxgi_format, false);
   if (fmt == PIPE_FORMAT_NONE) fmt = PIPE_FORMAT_B8G8R8A8_UNORM;
   const unsigned cpp = util_format_get_blocksize(fmt);
   const unsigned stride = share_pitch ? share_pitch : ((width * cpp + 63u) & ~63u);

   EnterCriticalSection(&c->lock);
   /* Reuse if already imported for this cpu_ptr/token */
   for (size_t i = 0; i < kTexCacheSlots; ++i) {
      auto &e = c->tex_cache[i];
      if (e.res && e.cpu_ptr == cpu_ptr && e.share_imported && e.share_token == share_token) {
         e.lru = ++c->lru_clock;
         LeaveCriticalSection(&c->lock);
         return 0;
      }
   }

   struct pipe_resource templ = {};
   templ.target = PIPE_TEXTURE_2D;
   templ.format = fmt;
   templ.width0 = width;
   templ.height0 = height;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.last_level = 0;
   templ.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHARED | PIPE_BIND_LINEAR;
   templ.usage = PIPE_USAGE_DEFAULT;
   struct pipe_resource *res = pvr_native_share_import(c->screen, &templ, share_token, stride);
   if (!res) {
      LeaveCriticalSection(&c->lock);
      return -3;
   }

   /* Pick a free or LRU cache slot */
   size_t victim = 0;
   uint64_t oldest = UINT64_MAX;
   for (size_t i = 0; i < kTexCacheSlots; ++i) {
      auto &e = c->tex_cache[i];
      if (!e.res) { victim = i; oldest = 0; break; }
      if (e.cpu_ptr == cpu_ptr) { victim = i; break; }
      if (e.lru < oldest) { oldest = e.lru; victim = i; }
   }
   auto &slot = c->tex_cache[victim];
   if (slot.res && slot.gpu_dirty && !slot.share_imported) FlushTexEntry(c, slot);
   if (slot.res && IsResInBoundFb(c, slot.res)) UnbindBoundFb(c);
   pipe_resource_reference(&slot.res, NULL);

   slot.res = res;
   slot.cpu_ptr = cpu_ptr;
   slot.target = PIPE_TEXTURE_2D;
   slot.width = width;
   slot.height = height;
   slot.depth0 = 1;
   slot.array_size = 1;
   slot.mip_levels = 1;
   slot.row_pitch = row_pitch ? row_pitch : ((width * cpp + 255u) & ~255u);
   slot.dxgi_format = dxgi_format;
   slot.sample_count = 1;
   slot.alloc_bytes = (uint64_t)slot.row_pitch * height;
   slot.bind = templ.bind;
   slot.hash = 0;
   slot.lru = ++c->lru_clock;
   slot.gpu_depth_valid = false;
   slot.gpu_dirty = false;
   slot.gpu_valid = true;
   slot.share_exported = false;
   slot.share_imported = true;
   slot.share_token = share_token;
   slot.dirty_mask = 0;
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrD12Present(
   void *ctx, void *cpu_ptr, uint64_t share_token,
   uint32_t width, uint32_t height, uint32_t row_pitch, uint32_t dxgi_format,
   uint32_t force_wait, uint64_t *out_seq)
{
   if (out_seq) *out_seq = 0;
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !c->pipe || !c->screen || !cpu_ptr || !share_token || !width || !height)
      return 0;
   if (!pvr_native_owns_screen(c->screen))
      return 0;
   EnterCriticalSection(&c->lock);
   UnbindBoundFb(c);

   /* Find existing GPU-resident texture for cpu_ptr (or upload once if CPU-written) */
   size_t found = kTexCacheSlots;
   for (size_t i = 0; i < kTexCacheSlots; ++i) {
      const auto &e = c->tex_cache[i];
      if (e.res && e.cpu_ptr == cpu_ptr && e.target == PIPE_TEXTURE_2D &&
          e.width == width && e.height == height && e.sample_count == 1u) {
         found = i;
         break;
      }
   }
   struct pipe_resource *res = NULL;
   if (found < kTexCacheSlots) {
      c->tex_cache[found].lru = ++c->lru_clock;
      res = c->tex_cache[found].res;
   } else {
      const unsigned bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHARED | PIPE_BIND_LINEAR;
      res = GetCachedTex(c, cpu_ptr, PIPE_TEXTURE_2D, width, height, 1u, 1u, 1u,
                         row_pitch, dxgi_format, bind, false, true, false,
                         0ULL, PIPE_USAGE_DEFAULT, 1u, &found, SUNXI_D12_RESOURCE_FLAG_ENGINE);
   }
   if (!res) {
      LeaveCriticalSection(&c->lock);
      return 0;
   }

   int rc = 0;
   if (!force_wait) {
      uint64_t seq = 0;
      if (pvr_native_share_flush(c->pipe, res, share_token, &seq)) {
         c->tex_cache[found].share_exported = true;
         c->tex_cache[found].share_token = share_token;
         if (out_seq) *out_seq = seq;
         rc = 1;
      }
   }
   if (rc == 0) {
      if (pvr_native_share_export(c->pipe, res, share_token) &&
          pvr_native_share_present(c->pipe, res)) {
         c->tex_cache[found].share_exported = true;
         c->tex_cache[found].share_token = share_token;
         if (out_seq) *out_seq = 0;
         rc = 2;
      }
   }
   LeaveCriticalSection(&c->lock);
   return rc;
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

extern "C" int __stdcall SunxiPvrD12CopyBuf(void *ctx, const SunxiPvrD12CopyBufDesc *d)
{
   auto *c = static_cast<PvrD12Ctx *>(ctx);
   if (!c || !c->pipe || !d || !d->dst_cpu_ptr || !d->src_cpu_ptr || d->copy_bytes == 0ULL)
      return -1;
   if (d->dst_offset + d->copy_bytes > d->dst_total_bytes ||
       d->src_offset + d->copy_bytes > d->src_total_bytes)
      return -1;

   EnterCriticalSection(&c->lock);

   const bool srcDef = (d->flags & SUNXI_D12_COPYBUF_SRC_DEFAULT) != 0u;
   const bool dstDef = (d->flags & SUNXI_D12_COPYBUF_DST_DEFAULT) != 0u;
   const bool srcUpl = (d->flags & SUNXI_D12_COPYBUF_SRC_UPLOAD) != 0u;
   const bool dstRb  = (d->flags & SUNXI_D12_COPYBUF_DST_READBACK) != 0u;

   /* Find if src is already resident in GPU buffer cache */
   size_t srcSlot = kBufCacheSlots;
   for (size_t i = 0; i < kBufCacheSlots; ++i) {
      const auto &e = c->buf_cache[i];
      if (e.res && e.cpu_ptr == d->src_cpu_ptr && e.size_bytes == d->src_total_bytes) {
         srcSlot = i;
         break;
      }
   }

   /* Case 1: UPLOAD (CPU) -> DEFAULT (GPU BO direct upload without touching dst->CpuBase) */
   if (srcUpl && dstDef) {
      const bool fullWrite = (d->dst_offset == 0ULL && d->copy_bytes == d->dst_total_bytes);
      size_t dstSlot = 0;
      struct pipe_resource *dstRes = GetCachedBufferSlot(
         c, d->dst_cpu_ptr, d->dst_total_bytes,
         kStorageBufBind | PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER | PIPE_BIND_CONSTANT_BUFFER,
         &dstSlot, fullWrite);
      if (!dstRes) {
         LeaveCriticalSection(&c->lock);
         return -2;
      }
      if (c->buf_cache[dstSlot].gpu_dirty) {
         c->pipe->memory_barrier(c->pipe, PIPE_BARRIER_ALL);
         c->buf_cache[dstSlot].gpu_dirty = false;
      }
      c->pipe->buffer_subdata(c->pipe, dstRes, PIPE_MAP_WRITE,
                              static_cast<unsigned>(d->dst_offset),
                              static_cast<unsigned>(d->copy_bytes),
                              static_cast<const uint8_t *>(d->src_cpu_ptr) + d->src_offset);
      c->buf_cache[dstSlot].gpu_only = true;
      c->buf_cache[dstSlot].lru = ++c->lru_clock;
      LeaveCriticalSection(&c->lock);
      return 0;
   }

   /* Case 2: DEFAULT (GPU) -> DEFAULT (GPU) hardware resource_copy_region (zero CPU readback) */
   if (srcDef && dstDef && srcSlot < kBufCacheSlots) {
      struct pipe_resource *srcRes = c->buf_cache[srcSlot].res;
      if (c->buf_cache[srcSlot].gpu_dirty) {
         c->pipe->memory_barrier(c->pipe, PIPE_BARRIER_ALL);
         c->buf_cache[srcSlot].gpu_dirty = false;
      }
      const bool fullWrite = (d->dst_offset == 0ULL && d->copy_bytes == d->dst_total_bytes);
      size_t dstSlot = 0;
      struct pipe_resource *dstRes = GetCachedBufferSlot(
         c, d->dst_cpu_ptr, d->dst_total_bytes,
         kStorageBufBind | PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER | PIPE_BIND_CONSTANT_BUFFER,
         &dstSlot, fullWrite);
      if (!dstRes) {
         LeaveCriticalSection(&c->lock);
         return -2;
      }
      /* Re-validate srcRes in case GetCachedBufferSlot evicted something else */
      if (c->buf_cache[srcSlot].res != srcRes) {
         LeaveCriticalSection(&c->lock);
         return -2;
      }
      struct pipe_box box;
      u_box_1d(static_cast<int>(d->src_offset), static_cast<int>(d->copy_bytes), &box);
      c->pipe->resource_copy_region(c->pipe, dstRes, 0,
                                    static_cast<unsigned>(d->dst_offset), 0, 0,
                                    srcRes, 0, &box);
      c->buf_cache[dstSlot].gpu_dirty = true;
      c->buf_cache[dstSlot].gpu_only = true;
      c->buf_cache[dstSlot].lru = ++c->lru_clock;
      c->buf_cache[srcSlot].lru = ++c->lru_clock;
      LeaveCriticalSection(&c->lock);
      return 0;
   }

   /* Case 3: DEFAULT (GPU) -> READBACK (CPU) direct pipe_buffer_read without touching src->CpuBase */
   if (srcDef && dstRb && srcSlot < kBufCacheSlots &&
       (c->buf_cache[srcSlot].gpu_dirty || c->buf_cache[srcSlot].gpu_only)) {
      if (c->buf_cache[srcSlot].gpu_dirty) {
         c->pipe->memory_barrier(c->pipe, PIPE_BARRIER_ALL);
      }
      pipe_buffer_read(c->pipe, c->buf_cache[srcSlot].res,
                       static_cast<unsigned>(d->src_offset),
                       static_cast<unsigned>(d->copy_bytes),
                       static_cast<uint8_t *>(d->dst_cpu_ptr) + d->dst_offset);
      c->buf_cache[srcSlot].lru = ++c->lru_clock;
      LeaveCriticalSection(&c->lock);
      return 0;
   }

   LeaveCriticalSection(&c->lock);
   return -2; /* caller falls back to CPU path */
}
