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

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "compiler/nir/nir.h"
#include "util/box.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/format/u_format.h"
#include "util/sunxi_trace.h"

#include <windows.h>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../../../../../drivers/display/sunxi_gpu/umd/d3d12/sunxi_pvr_d12_bridge.h"

extern "C" struct pipe_screen *d3d10_create_screen(void);

namespace {

constexpr size_t kTexCacheSlots = 32;
constexpr size_t kBufCacheSlots = 64;
constexpr size_t kCsoCacheSlots = 16;

struct PvrTexCacheEntry {
   void *cpu_ptr;
   uint32_t width, height, row_pitch, dxgi_format;
   unsigned bind;
   uint64_t hash;
   uint64_t lru;
   struct pipe_resource *res;
};

struct PvrBufCacheEntry {
   void *cpu_ptr;
   uint64_t size_bytes;
   unsigned bind;
   uint64_t hash;
   uint64_t lru;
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

struct PvrD12Shader {
   uint32_t stage;
   struct nir_shader *nir;
   void *cso;
   struct dxbc_nir_bindings bindings;
};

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
   switch (topo) {
   case 1: return MESA_PRIM_POINTS;
   case 2: return MESA_PRIM_LINES;
   case 3: return MESA_PRIM_LINE_STRIP;
   case 4: return MESA_PRIM_TRIANGLES;
   case 5: return MESA_PRIM_TRIANGLE_STRIP;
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
   default: return PIPE_BLENDFACTOR_ONE;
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

static struct pipe_resource *GetCachedBuffer(PvrD12Ctx *c, void *cpu_ptr, uint64_t bytes, unsigned bind)
{
   if (!bytes) bytes = 64;
   const uint64_t h = QuickHash(cpu_ptr, (size_t)bytes);
   size_t victim = 0;
   uint64_t oldest = UINT64_MAX;
   for (size_t i = 0; i < kBufCacheSlots; ++i) {
      auto &e = c->buf_cache[i];
      if (e.res && e.cpu_ptr == cpu_ptr && e.size_bytes == bytes && e.bind == bind) {
         e.lru = ++c->lru_clock;
         if (e.hash != h && cpu_ptr) {
            c->pipe->buffer_subdata(c->pipe, e.res, PIPE_MAP_WRITE, 0, (unsigned)bytes, cpu_ptr);
            e.hash = h;
         }
         return e.res;
      }
      if (!e.res) { victim = i; oldest = 0; }
      else if (e.lru < oldest) { oldest = e.lru; victim = i; }
   }
   auto &slot = c->buf_cache[victim];
   pipe_resource_reference(&slot.res, NULL);
   slot.res = CreateUploadBuffer(c->pipe, cpu_ptr, bytes, bind);
   slot.cpu_ptr = cpu_ptr;
   slot.size_bytes = bytes;
   slot.bind = bind;
   slot.hash = h;
   slot.lru = ++c->lru_clock;
   return slot.res;
}

static struct pipe_resource *GetCachedTex2D(PvrD12Ctx *c, void *cpu_ptr,
                                            uint32_t width, uint32_t height,
                                            uint32_t rowPitch, uint32_t dxgiFmt,
                                            unsigned bind, bool isDepth,
                                            bool uploadIfMiss, bool checkHashUpload,
                                            enum pipe_resource_usage usage = PIPE_USAGE_DEFAULT)
{
   enum pipe_format fmt = isDepth ? TranslateDsvFormat(dxgiFmt)
                                  : FormatTranslate((DXGI_FORMAT)dxgiFmt, false);
   if (fmt == PIPE_FORMAT_NONE) fmt = isDepth ? PIPE_FORMAT_Z32_FLOAT : PIPE_FORMAT_R8G8B8A8_UNORM;
   const uint64_t h = (checkHashUpload && cpu_ptr) ? QuickHash(cpu_ptr, (size_t)rowPitch * height) : 0;

   size_t victim = 0;
   uint64_t oldest = UINT64_MAX;
   for (size_t i = 0; i < kTexCacheSlots; ++i) {
      auto &e = c->tex_cache[i];
      if (e.res && e.cpu_ptr == cpu_ptr && e.width == width && e.height == height &&
          e.dxgi_format == dxgiFmt && e.bind == bind) {
         e.lru = ++c->lru_clock;
         if (uploadIfMiss && (!checkHashUpload || e.hash != h) && cpu_ptr) {
            struct pipe_box box;
            u_box_2d(0, 0, width, height, &box);
            c->pipe->texture_subdata(c->pipe, e.res, 0, PIPE_MAP_WRITE, &box, cpu_ptr,
                                     rowPitch, rowPitch * height);
            e.hash = h;
         }
         return e.res;
      }
      if (!e.res) { victim = i; oldest = 0; }
      else if (e.lru < oldest) { oldest = e.lru; victim = i; }
   }

   auto &slot = c->tex_cache[victim];
   pipe_resource_reference(&slot.res, NULL);

   struct pipe_resource templ;
   memset(&templ, 0, sizeof templ);
   templ.target = PIPE_TEXTURE_2D;
   templ.format = fmt;
   templ.width0 = width ? width : 1;
   templ.height0 = height ? height : 1;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.bind = bind;
   templ.usage = usage;
   slot.res = c->pipe->screen->resource_create(c->pipe->screen, &templ);
   slot.cpu_ptr = cpu_ptr;
   slot.width = width;
   slot.height = height;
   slot.row_pitch = rowPitch;
   slot.dxgi_format = dxgiFmt;
   slot.bind = bind;
   slot.hash = h;
   slot.lru = ++c->lru_clock;
   if (slot.res && uploadIfMiss && cpu_ptr) {
      struct pipe_box box;
      u_box_2d(0, 0, templ.width0, templ.height0, &box);
      c->pipe->texture_subdata(c->pipe, slot.res, 0, PIPE_MAP_WRITE, &box, cpu_ptr,
                               rowPitch, rowPitch * templ.height0);
   }
   return slot.res;
}

} // namespace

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
   c->pipe = c->screen->context_create(c->screen, NULL, 0);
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
   samp.wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   samp.wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   samp.wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   samp.min_img_filter = PIPE_TEX_FILTER_LINEAR;
   samp.mag_img_filter = PIPE_TEX_FILTER_LINEAR;
   samp.min_mip_filter = PIPE_TEX_MIPFILTER_NONE;
   c->sampler_linear = c->pipe->create_sampler_state(c->pipe, &samp);

   samp.min_img_filter = PIPE_TEX_FILTER_NEAREST;
   samp.mag_img_filter = PIPE_TEX_FILTER_NEAREST;
   c->sampler_point = c->pipe->create_sampler_state(c->pipe, &samp);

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
   else return -2;

   EnterCriticalSection(&c->lock);

   std::vector<dxbc_nir_signature_entry> ins(numIn), outs(numOut);
   for (uint32_t i = 0; i < numIn; ++i) {
      ins[i].system_value = inSigs[i].system_value;
      ins[i].reg = inSigs[i].reg;
      ins[i].mask = inSigs[i].mask;
   }
   for (uint32_t i = 0; i < numOut; ++i) {
      outs[i].system_value = outSigs[i].system_value;
      outs[i].reg = outSigs[i].reg;
      outs[i].mask = outSigs[i].mask;
   }

   struct dxbc_nir_bindings bindings;
   memset(&bindings, 0, sizeof bindings);
   struct dxbc_nir_input in;
   memset(&in, 0, sizeof in);
   in.code = code;
   in.have_signatures = (numIn > 0 || numOut > 0);
   in.inputs = ins.empty() ? NULL : ins.data();
   in.num_inputs = numIn;
   in.outputs = outs.empty() ? NULL : outs.data();
   in.num_outputs = numOut;
   in.options = c->screen->nir_options[ms];
   in.max_images = c->screen->shader_caps[ms].max_shader_images;
   in.max_ssbos = c->screen->shader_caps[ms].max_shader_buffers;
   in.max_threads_per_group = c->screen->compute_caps.max_threads_per_block;
   in.bindings = &bindings;

   char why[256] = {};
   struct nir_shader *nir = dxbc_nir_translate(&in, why, sizeof why);
   if (!nir) {
      if (errBuf && errCap) snprintf(errBuf, errCap, "%s", why);
      sunxi_trace_printf("SUNXI_UMD: D12CompileShader stage=%u failed: %s\n", stage, why);
      LeaveCriticalSection(&c->lock);
      return -4;
   }

   auto *sh = (PvrD12Shader *)calloc(1, sizeof(PvrD12Shader));
   if (!sh) {
      ralloc_free(nir);
      LeaveCriticalSection(&c->lock);
      return -5;
   }
   sh->stage = stage;
   sh->bindings = bindings;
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
      else sh->cso = c->pipe->create_fs_state(c->pipe, &ps);
   }

   if (!sh->cso) {
      if (sh->nir) ralloc_free(sh->nir);
      free(sh);
      if (errBuf && errCap) snprintf(errBuf, errCap, "driver create_shader_state returned NULL");
      LeaveCriticalSection(&c->lock);
      return -6;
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
   if (c->pipe && sh->cso) {
      if (sh->stage == SUNXI_D12_STAGE_CS) c->pipe->delete_compute_state(c->pipe, sh->cso);
      else if (sh->stage == SUNXI_D12_STAGE_VS) c->pipe->delete_vs_state(c->pipe, sh->cso);
      else if (sh->stage == SUNXI_D12_STAGE_PS) c->pipe->delete_fs_state(c->pipe, sh->cso);
   }
   if (sh->nir) ralloc_free(sh->nir);
   free(sh);
   LeaveCriticalSection(&c->lock);
}

extern "C" int __stdcall SunxiPvrD12Dispatch(void *ctx, const SunxiPvrD12DispatchDesc *desc)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !c->pipe || !desc || !desc->cs || !desc->gx || !desc->gy || !desc->gz) return -1;
   auto *sh = (PvrD12Shader *)desc->cs;
   if (sh->stage != SUNXI_D12_STAGE_CS || !sh->cso || !sh->nir) return -2;

   EnterCriticalSection(&c->lock);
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
   for (uint32_t i = 0; i < desc->num_srvs && i < SUNXI_D12_MAX_SRVS; ++i) {
      const auto &s = desc->srvs[i];
      if (!s.cpu_ptr || !s.size_bytes) continue;
      srvRes[i] = GetCachedBuffer(c, s.cpu_ptr, s.size_bytes, PIPE_BIND_SHADER_BUFFER);
   }
   for (uint32_t i = 0; i < desc->num_uavs && i < SUNXI_D12_MAX_UAVS; ++i) {
      const auto &u = desc->uavs[i];
      if (!u.cpu_ptr || !u.size_bytes) continue;
      unsigned bind = u.is_typed ? PIPE_BIND_SHADER_IMAGE : PIPE_BIND_SHADER_BUFFER;
      uavRes[i] = CreateUploadBuffer(pipe, u.cpu_ptr, u.size_bytes, bind);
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
   if (pipe->set_shader_images)
      pipe->set_shader_images(pipe, MESA_SHADER_COMPUTE, 0, 8, 0, images);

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
   grid.grid[0] = desc->gx;
   grid.grid[1] = desc->gy;
   grid.grid[2] = desc->gz;
   if (sh->bindings.cs_split_factor > 1)
      grid.grid[sh->bindings.cs_split_dim] *= sh->bindings.cs_split_factor;

   pipe->launch_grid(pipe, &grid);
   pipe->memory_barrier(pipe, PIPE_BARRIER_ALL);

   for (uint32_t i = 0; i < desc->num_uavs && i < SUNXI_D12_MAX_UAVS; ++i) {
      if (uavRes[i] && desc->uavs[i].cpu_ptr && desc->uavs[i].size_bytes) {
         pipe_buffer_read(pipe, uavRes[i], 0, (unsigned)desc->uavs[i].size_bytes, desc->uavs[i].cpu_ptr);
      }
   }

   if (pipe->set_shader_images) pipe->set_shader_images(pipe, MESA_SHADER_COMPUTE, 0, 8, 0, NULL);
   if (pipe->set_shader_buffers) pipe->set_shader_buffers(pipe, MESA_SHADER_COMPUTE, 0, DXBC_NIR_MAX_SSBOS, NULL, 0);
   for (uint32_t i = 0; i < desc->num_cbvs && i < SUNXI_D12_MAX_CBVS; ++i) {
      pipe->set_constant_buffer(pipe, MESA_SHADER_COMPUTE, desc->cbvs[i].slot, NULL);
   }
   for (uint32_t i = 0; i < SUNXI_D12_MAX_UAVS; ++i) pipe_resource_reference(&uavRes[i], NULL);

   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrD12Draw(void *ctx, const SunxiPvrD12DrawDesc *desc)
{
   auto *c = (PvrD12Ctx *)ctx;
   if (!c || !c->pipe || !desc || !desc->vs || !desc->ps || !desc->count) return -1;
   uint32_t numRtvs = desc->num_rtvs;
   if (numRtvs > SUNXI_D12_MAX_RTVS) numRtvs = SUNXI_D12_MAX_RTVS;
   if (!numRtvs && !desc->dsv_cpu_ptr) return -1;
   auto *vs = (PvrD12Shader *)desc->vs;
   auto *ps = (PvrD12Shader *)desc->ps;
   if (vs->stage != SUNXI_D12_STAGE_VS || ps->stage != SUNXI_D12_STAGE_PS || !vs->cso || !ps->cso)
      return -2;

   EnterCriticalSection(&c->lock);
   struct pipe_context *pipe = c->pipe;

   const bool clearRt0 = (desc->flags & SUNXI_D12_DRAW_FLAG_CLEAR_RTV0) != 0;
   const bool clearDsv = (desc->flags & SUNXI_D12_DRAW_FLAG_CLEAR_DSV) != 0;
   const bool rtResident = (desc->flags & SUNXI_D12_DRAW_FLAG_RT_RESIDENT) != 0;
   const bool dsvResident = (desc->flags & SUNXI_D12_DRAW_FLAG_DSV_RESIDENT) != 0;
   const bool deferReadback = (desc->flags & SUNXI_D12_DRAW_FLAG_DEFER_READBACK) != 0;

   struct pipe_framebuffer_state fb = {};
   struct pipe_resource *rts[SUNXI_D12_MAX_RTVS] = {};
   uint32_t fbW = 0, fbH = 0;
   for (uint32_t i = 0; i < numRtvs; ++i) {
      const auto &r = desc->rtvs[i];
      if (!r.cpu_ptr || !r.width || !r.height) continue;
      const bool needUpload = !(rtResident || (i == 0 && clearRt0));
      /* Direct linear CPU-cached RT avoids FBC decompression pass + staging copy on readback! */
      rts[i] = GetCachedTex2D(c, r.cpu_ptr, r.width, r.height, r.row_pitch, r.dxgi_format,
                              PIPE_BIND_RENDER_TARGET | PIPE_BIND_LINEAR, false,
                              needUpload, false, PIPE_USAGE_STAGING);
      if (!rts[i]) {
         LeaveCriticalSection(&c->lock);
         return -3;
      }
      fb.cbufs[fb.nr_cbufs].texture = rts[i];
      fb.cbufs[fb.nr_cbufs].format = rts[i]->format;
      fb.cbufs[fb.nr_cbufs].level = 0;
      fb.cbufs[fb.nr_cbufs].first_layer = 0;
      fb.cbufs[fb.nr_cbufs].last_layer = 0;
      if (!fbW) { fbW = r.width; fbH = r.height; }
      ++fb.nr_cbufs;
   }

   struct pipe_resource *dsv = NULL;
   if (desc->dsv_cpu_ptr && desc->dsv_width && desc->dsv_height) {
      const bool needUpload = !(dsvResident || clearDsv);
      dsv = GetCachedTex2D(c, desc->dsv_cpu_ptr, desc->dsv_width, desc->dsv_height,
                           desc->dsv_row_pitch, desc->dsv_dxgi_format,
                           PIPE_BIND_DEPTH_STENCIL, true, needUpload, false);
      if (dsv) {
         fb.zsbuf.texture = dsv;
         fb.zsbuf.format = dsv->format;
         fb.zsbuf.level = 0;
         fb.zsbuf.first_layer = 0;
         fb.zsbuf.last_layer = 0;
         if (!fbW) { fbW = desc->dsv_width; fbH = desc->dsv_height; }
      }
   }

   fb.width = fbW;
   fb.height = fbH;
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
   rast.depth_clip_near = 1;
   rast.depth_clip_far = 1;
   rast.scissor = desc->has_scissor ? 1 : 0;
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
   if (desc->blend_enable || (desc->write_mask && desc->write_mask != 0xFu)) {
      struct pipe_blend_state bs = {};
      for (unsigned i = 0; i < SUNXI_D12_MAX_RTVS; ++i)
         bs.rt[i].colormask = PIPE_MASK_RGBA;
      bs.rt[0].blend_enable = desc->blend_enable ? 1 : 0;
      bs.rt[0].rgb_func = TranslateBlendOp(desc->blend_op);
      bs.rt[0].rgb_src_factor = TranslateBlendFactor(desc->src_blend, false);
      bs.rt[0].rgb_dst_factor = TranslateBlendFactor(desc->dst_blend, false);
      bs.rt[0].alpha_func = TranslateBlendOp(desc->blend_op_alpha);
      bs.rt[0].alpha_src_factor = TranslateBlendFactor(desc->src_blend_alpha, true);
      bs.rt[0].alpha_dst_factor = TranslateBlendFactor(desc->dst_blend_alpha, true);
      bs.rt[0].colormask = desc->write_mask ? (desc->write_mask & 0xFu) : PIPE_MASK_RGBA;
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
         dsa.stencil[0].enabled = 1;
         dsa.stencil[0].func = PIPE_FUNC_ALWAYS;
         dsa.stencil[0].fail_op = PIPE_STENCIL_OP_KEEP;
         dsa.stencil[0].zpass_op = PIPE_STENCIL_OP_KEEP;
         dsa.stencil[0].zfail_op = PIPE_STENCIL_OP_KEEP;
         dsa.stencil[0].valuemask = 0xFF;
         dsa.stencil[0].writemask = 0xFF;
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

   /* CBVs (cached BOs, updated on hash change) */
   for (uint32_t i = 0; i < desc->num_cbvs && i < SUNXI_D12_MAX_CBVS; ++i) {
      const auto &cb = desc->cbvs[i];
      if (!cb.cpu_ptr || !cb.size_bytes) continue;
      struct pipe_resource *res = GetCachedBuffer(c, cb.cpu_ptr, cb.size_bytes, PIPE_BIND_CONSTANT_BUFFER);
      struct pipe_constant_buffer pcb = {};
      pcb.buffer = res;
      pcb.buffer_size = (unsigned)cb.size_bytes;
      pipe->set_constant_buffer(pipe, MESA_SHADER_VERTEX, cb.slot, &pcb);
      pipe->set_constant_buffer(pipe, MESA_SHADER_FRAGMENT, cb.slot, &pcb);
   }

   /* Texture SRVs (cached textures!) + Dynamic/Static Samplers (cached CSOs!) */
   struct pipe_sampler_view *svs[SUNXI_D12_MAX_TEX_SRVS] = {};
   void *samps[SUNXI_D12_MAX_TEX_SRVS] = {};
   unsigned maxSlot = 0;
   for (uint32_t i = 0; i < desc->num_tex_srvs && i < SUNXI_D12_MAX_TEX_SRVS; ++i) {
      const auto &t = desc->tex_srvs[i];
      if (!t.cpu_ptr || !t.width || !t.height || t.slot >= SUNXI_D12_MAX_TEX_SRVS) continue;
      struct pipe_resource *tex = GetCachedTex2D(c, t.cpu_ptr, t.width, t.height, t.row_pitch,
                                                 t.dxgi_format, PIPE_BIND_SAMPLER_VIEW, false,
                                                 true, true);
      if (tex) {
         struct pipe_sampler_view tmpl = {};
         tmpl.format = tex->format;
         tmpl.target = PIPE_TEXTURE_2D;
         tmpl.swizzle_r = PIPE_SWIZZLE_X;
         tmpl.swizzle_g = PIPE_SWIZZLE_Y;
         tmpl.swizzle_b = PIPE_SWIZZLE_Z;
         tmpl.swizzle_a = PIPE_SWIZZLE_W;
         svs[t.slot] = pipe->create_sampler_view(pipe, tex, &tmpl);
         samps[t.slot] = c->sampler_linear;
         if (t.slot + 1 > maxSlot) maxSlot = t.slot + 1;
      }
   }
   for (uint32_t i = 0; i < desc->num_samplers && i < SUNXI_D12_MAX_TEX_SRVS; ++i) {
      const auto &sd = desc->samplers[i];
      if (sd.slot >= SUNXI_D12_MAX_TEX_SRVS) continue;
      struct pipe_sampler_state ps = {};
      ps.wrap_s = TranslateWrap(sd.addr_u);
      ps.wrap_t = TranslateWrap(sd.addr_v);
      ps.wrap_r = TranslateWrap(sd.addr_w);
      const bool minLin = (sd.filter & 0x10u) != 0 || sd.filter == 0x55u;
      const bool magLin = (sd.filter & 0x04u) != 0 || sd.filter == 0x55u;
      ps.min_img_filter = minLin ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
      ps.mag_img_filter = magLin ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
      ps.min_mip_filter = PIPE_TEX_MIPFILTER_NONE;
      ps.max_anisotropy = sd.max_aniso > 1u ? sd.max_aniso : 0u;
      void *scso = NULL;
      for (size_t k = 0; k < kCsoCacheSlots; ++k) {
         if (c->samp_cache[k].valid && memcmp(&c->samp_cache[k].key, &ps, sizeof(ps)) == 0) {
            scso = c->samp_cache[k].cso;
            break;
         }
      }
      if (!scso) {
         size_t s = c->samp_next++ % kCsoCacheSlots;
         if (c->samp_cache[s].valid && c->samp_cache[s].cso) pipe->delete_sampler_state(pipe, c->samp_cache[s].cso);
         c->samp_cache[s].key = ps;
         c->samp_cache[s].cso = pipe->create_sampler_state(pipe, &ps);
         c->samp_cache[s].valid = true;
         scso = c->samp_cache[s].cso;
      }
      samps[sd.slot] = scso;
      if (sd.slot + 1 > maxSlot) maxSlot = sd.slot + 1;
   }
   if (maxSlot > 0) {
      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, maxSlot, 0, svs);
      pipe->bind_sampler_states(pipe, MESA_SHADER_FRAGMENT, 0, maxSlot, samps);
   }

   pipe->bind_vs_state(pipe, vs->cso);
   pipe->bind_fs_state(pipe, ps->cso);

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

   if (!deferReadback) {
      if (numRtvs == 0) {
         pipe->flush(pipe, NULL, 0);
      }
      for (uint32_t i = 0; i < numRtvs; ++i) {
         if (!rts[i] || !desc->rtvs[i].cpu_ptr) continue;
         struct pipe_box rbox;
         u_box_2d(0, 0, desc->rtvs[i].width, desc->rtvs[i].height, &rbox);
         struct pipe_transfer *xfer = NULL;
         void *mapped = pipe->texture_map(pipe, rts[i], 0, PIPE_MAP_READ, &rbox, &xfer);
         if (mapped && xfer) {
            const unsigned rowBytes = desc->rtvs[i].width * util_format_get_blocksize(rts[i]->format);
            if (desc->rtvs[i].row_pitch == (uint32_t)xfer->stride && rowBytes <= (uint32_t)xfer->stride) {
               memcpy(desc->rtvs[i].cpu_ptr, mapped, (size_t)desc->rtvs[i].height * desc->rtvs[i].row_pitch);
            } else {
               for (uint32_t y = 0; y < desc->rtvs[i].height; ++y) {
                  memcpy((uint8_t *)desc->rtvs[i].cpu_ptr + (size_t)y * desc->rtvs[i].row_pitch,
                         (const uint8_t *)mapped + (size_t)y * xfer->stride, rowBytes);
               }
            }
            pipe->texture_unmap(pipe, xfer);
         }
      }
   }

   /* Release only per-draw sampler views; cached CSOs & BOs stay resident across frames! */
   if (!deferReadback) {
      struct pipe_framebuffer_state emptyFb = {};
      pipe->set_framebuffer_state(pipe, &emptyFb);
      c->has_bound_fb = false;
   }
   if (maxSlot > 0) {
      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, maxSlot, 0, NULL);
      for (unsigned s = 0; s < maxSlot; ++s) {
         pipe_sampler_view_reference(&svs[s], NULL);
      }
   }
   for (uint32_t i = 0; i < desc->num_cbvs && i < SUNXI_D12_MAX_CBVS; ++i) {
      pipe->set_constant_buffer(pipe, MESA_SHADER_VERTEX, desc->cbvs[i].slot, NULL);
      pipe->set_constant_buffer(pipe, MESA_SHADER_FRAGMENT, desc->cbvs[i].slot, NULL);
   }

   LeaveCriticalSection(&c->lock);
   return 0;
}
