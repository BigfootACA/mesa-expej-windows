/**************************************************************************
 *
 * Copyright 2012-2021 VMware, Inc.
 * All Rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sub license, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL
 * THE COPYRIGHT HOLDERS, AUTHORS AND/OR ITS SUPPLIERS BE LIABLE FOR ANY CLAIM,
 * DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
 * USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 *
 **************************************************************************/

/*
 * Draw.h --
 *    Functions that render 3D primitives.
 */


#include "Draw.h"
#include "Rasterizer.h"
#include "State.h"
#include "Shader.h"
#include "Resource.h"

#include "Debug.h"

#include "util/os_time.h"
#include "util/u_draw.h"
#include <stdlib.h>
#include "util/u_memory.h"
#include "util/box.h"
#include "util/u_inlines.h"
#include "util/format/u_format.h"
#include "tgsi/tgsi_dump.h"
#include "tgsi/tgsi_ureg.h"

/*
 * Debug: SUNXI_REDPS=<n>[:<k>|:s<k>] replaces the pixel shader of the n-th
 * draw of the process (counted from 0 over Draw/DrawIndexed/DrawInstanced/
 * DrawIndexedInstanced, the numbering of the drawlog's "fb d<n>" lines),
 * keeping everything else:
 *   <n>      opaque red: a pass that still writes nothing loses its
 *            fragments before the pixel shader;
 *   <n>:<k>  (x, y, 0, 1) of the varying GENERIC[k]: shows texcoords;
 *   <n>:s<k> SVIEW[0]/SAMP[0] sampled at GENERIC[k].xy, unweighted.
 */
static void *
SunxiRedFs(struct pipe_context *pipe, int varying, bool sample)
{
   static void *fs;
   if (!fs) {
      struct ureg_program *ureg = ureg_create(MESA_SHADER_FRAGMENT);
      if (!ureg)
         return NULL;
      struct ureg_dst out = ureg_DECL_output(ureg, TGSI_SEMANTIC_COLOR, 0);
      if (varying < 0) {
         ureg_MOV(ureg, out, ureg_imm4f(ureg, 1.0f, 0.0f, 0.0f, 1.0f));
      } else {
         struct ureg_src in = ureg_DECL_fs_input(ureg, TGSI_SEMANTIC_GENERIC, varying,
                                                 TGSI_INTERPOLATE_PERSPECTIVE);
         if (sample) {
            struct ureg_src src[3];
            src[0] = in;
            src[1] = ureg_DECL_sampler_view(ureg, 0, TGSI_TEXTURE_2D, TGSI_RETURN_TYPE_FLOAT,
                                            TGSI_RETURN_TYPE_FLOAT, TGSI_RETURN_TYPE_FLOAT,
                                            TGSI_RETURN_TYPE_FLOAT);
            src[2] = ureg_DECL_sampler(ureg, 0);
            ureg_insn(ureg, TGSI_OPCODE_SAMPLE, &out, 1, src, 3, 0);
         } else {
            ureg_MOV(ureg, ureg_writemask(out, TGSI_WRITEMASK_XY), in);
            ureg_MOV(ureg, ureg_writemask(out, TGSI_WRITEMASK_ZW),
                     ureg_imm4f(ureg, 0.0f, 0.0f, 0.0f, 1.0f));
         }
      }
      ureg_END(ureg);
      fs = ureg_create_shader_and_destroy(ureg, pipe);
   }
   return fs;
}

static bool
SunxiRedPsBegin(Device *pDevice)
{
   static int target = -2, varying = -1;
   static bool sample;
   static unsigned count;
   if (target == -2) {
      const char *e = getenv("SUNXI_REDPS");
      target = e ? atoi(e) : -1;
      const char *c = e ? strchr(e, ':') : NULL;
      if (c) {
         sample = c[1] == 's';
         varying = atoi(c + 1 + sample);
      }
   }
   const unsigned n = count++;
   if (target < 0 || n != (unsigned)target)
      return false;
   void *fs = SunxiRedFs(pDevice->pipe, varying, sample);
   if (!fs)
      return false;
   pDevice->pipe->bind_fs_state(pDevice->pipe, fs);
   pDevice->fs_current = fs;
   return true;
}

static void
SunxiRedPsEnd(Device *pDevice, bool red)
{
   if (red)
      BindPixelShader(pDevice);
}

static unsigned
ClampedUAdd(unsigned a,
            unsigned b)
{
   unsigned c = a + b;
   if (c < a) {
      return 0xffffffff;
   }
   return c;
}


/* stride is required in order to set the element data */
static void
update_velems(Device *pDevice)
{
   if (!pDevice->velems_changed)
      return;

   if(pDevice->element_layout) {
      struct cso_velems_state *state = &pDevice->element_layout->state;
      for (unsigned i = 0; i < state->count; i++)
         state->velems[i].src_stride = pDevice->vertex_strides[state->velems[i].vertex_buffer_index];
      cso_set_vertex_elements(pDevice->cso, state);
   } else {
      /* A NULL input layout means no vertex inputs (shaders that use only
       * SV_VertexID / SV_InstanceID). Bind an empty vertex element state:
       * leaving the old one bound is wrong, and on a new context zink then
       * has none at all and crashes in zink_create_gfx_pipeline. */
      struct cso_velems_state empty;
      memset(&empty, 0, sizeof(empty));
      cso_set_vertex_elements(pDevice->cso, &empty);
   }

   pDevice->velems_changed = false;
}

/*
 * We have to resolve the stream output state for empty geometry shaders.
 * In particular we've remapped the output indices when translating the
 * shaders so now the register_index variables in the stream output
 * state are incorrect and we need to remap them back to the correct
 * state.
 */
/* Debug (SUNXI_DRAWLOG): FNV-1a hash of a buffer's whole contents. */
static uint32_t
SunxiHashBuffer(struct pipe_context *pipe, struct pipe_resource *res,
                const char *dump_name = NULL)
{
   if (!res || res->target != PIPE_BUFFER)
      return 0;
   struct pipe_transfer *xfer = NULL;
   const uint8_t *p = (const uint8_t *)pipe_buffer_map(pipe, res, PIPE_MAP_READ, &xfer);
   if (!p)
      return 0xdeadbeefu;
   uint32_t h = 2166136261u;
   for (unsigned i = 0; i < res->width0; ++i)
      h = (h ^ p[i]) * 16777619u;
   /* SUNXI_DUMPDIR: also write the contents to <dir>\\d<draw>_<name>.bin. */
   const char *dir = getenv("SUNXI_DUMPDIR");
   if (dump_name && dir) {
      char path[MAX_PATH];
      snprintf(path, sizeof(path), "%s\\%s.bin", dir, dump_name);
      FILE *f = fopen(path, "wb");
      if (f) {
         fwrite(p, 1, res->width0, f);
         fclose(f);
      }
   }
   pipe_buffer_unmap(pipe, xfer);
   return h;
}

/*
 * Debug dump mode ("<pid> dump" in C:\ProgramData\sunxi\drawlog). Files go to
 * C:\ProgramData\sunxi\dwmdump; all earlier GPU work is already done.
 * Compiled only in debug builds (MESA_DEBUG).
 */
#if defined(MESA_DEBUG) && MESA_DEBUG
#define SUNXI_DUMP_DIR "C:\\ProgramData\\sunxi\\dwmdump"

/* Write level 0 of a 2D texture as a 32-bit BMP, every step-th texel. 4-byte
 * formats are written as they are (BGRA/RGBA bytes), 1-byte formats as grey. */
static bool
SunxiWriteTextureBmp(struct pipe_context *pipe, struct pipe_resource *res, const char *path,
                     unsigned step)
{
   const unsigned bpp = util_format_get_blocksize(res->format);
   const unsigned w = res->width0, h = res->height0;
   if ((bpp != 4 && bpp != 1) || !w || !h || w > 4096 || h > 4096)
      return false;
   struct pipe_box box;
   u_box_2d(0, 0, w, h, &box);
   struct pipe_transfer *transfer = NULL;
   const uint8_t *map = (const uint8_t *)pipe->texture_map(pipe, res, 0, PIPE_MAP_READ, &box, &transfer);
   if (!map || !transfer)
      return false;
   CreateDirectoryA(SUNXI_DUMP_DIR, NULL);
   FILE *f = fopen(path, "wb");
   if (f) {
      const unsigned ow = w / step, oh = h / step;
      const uint32_t size = ow * oh * 4u;
      uint8_t hdr[54] = {'B', 'M'};
      *(uint32_t *)(hdr + 2) = 54 + size;
      *(uint32_t *)(hdr + 10) = 54;
      *(uint32_t *)(hdr + 14) = 40;
      *(int32_t *)(hdr + 18) = (int32_t)ow;
      *(int32_t *)(hdr + 22) = -(int32_t)oh;
      *(uint16_t *)(hdr + 26) = 1;
      *(uint16_t *)(hdr + 28) = 32;
      *(uint32_t *)(hdr + 34) = size;
      fwrite(hdr, 1, sizeof(hdr), f);
      uint8_t *row = (uint8_t *)malloc(ow * 4u);
      for (unsigned y = 0; row && y < oh; ++y) {
         const uint8_t *s = map + y * step * transfer->stride;
         for (unsigned x = 0; x < ow; ++x) {
            if (bpp == 4) {
               memcpy(&row[x * 4], &s[x * step * 4], 4);
            } else {
               row[x * 4 + 0] = row[x * 4 + 1] = row[x * 4 + 2] = s[x * step];
               row[x * 4 + 3] = 255;
            }
         }
         fwrite(row, 1, ow * 4u, f);
      }
      free(row);
      fclose(f);
   }
   pipe_texture_unmap(pipe, transfer);
   return f != NULL;
}

/* A sampled texture, each one once per process. */
static void
SunxiDumpTextureOnce(struct pipe_context *pipe, struct pipe_resource *res, unsigned d, unsigned slot)
{
   static struct pipe_resource *seen[128];
   static unsigned nseen, epoch;
   if (epoch != SunxiTraceEpoch()) {
      epoch = SunxiTraceEpoch();
      nseen = 0;
   }
   for (unsigned i = 0; i < nseen; ++i)
      if (seen[i] == res)
         return;
   if (nseen >= 128)
      return;
   seen[nseen++] = res;
   char path[MAX_PATH];
   snprintf(path, sizeof(path), SUNXI_DUMP_DIR "\\p%lu_d%u_s%u_%ux%u_f%u.bmp",
            GetCurrentProcessId(), d, slot, res->width0, res->height0, (unsigned)res->format);
   const bool ok = SunxiWriteTextureBmp(pipe, res, path, 1);
   SunxiDrawLog("dump d%u s%u res=%p %ux%u fmt=%u -> %s\n", d, slot, (void *)res,
                res->width0, res->height0, (unsigned)res->format, ok ? path : "(failed)");
}

/* Pixel shader, blend state, PS cb0 and (for the first draws of the process)
 * the render target as it is before this draw, at half size. */
static void
SunxiDumpDrawState(Device *pDevice, unsigned d)
{
   struct pipe_context *pipe = pDevice->pipe;
   const unsigned long pid = GetCurrentProcessId();
   char path[MAX_PATH];

   struct Shader *ps = pDevice->sunxi_ps;
   static struct Shader *seen[512];
   static unsigned nseen, epoch;
   static unsigned rt_dumps;
   if (epoch != SunxiTraceEpoch()) {
      epoch = SunxiTraceEpoch();
      nseen = 0;
      rt_dumps = 0;
   }
   /* DXBC + TGSI of each pixel and vertex shader, once per activation */
   struct Shader *const shaders[2] = {ps, pDevice->bound_vs};
   static const char *const tags[2] = {"ps", "vs"};
   for (unsigned s = 0; s < 2; ++s) {
      struct Shader *sh = shaders[s];
      bool known = !sh;
      for (unsigned i = 0; !known && i < nseen; ++i)
         known = seen[i] == sh;
      if (known || nseen >= ARRAY_SIZE(seen))
         continue;
      seen[nseen++] = sh;
      CreateDirectoryA(SUNXI_DUMP_DIR, NULL);
      if (sh->sunxi_code) {
         snprintf(path, sizeof(path), SUNXI_DUMP_DIR "\\p%lu_%s_%p.bin", pid, tags[s], (void *)sh);
         FILE *f = fopen(path, "wb");
         if (f) {
            fwrite(sh->sunxi_code, sizeof(unsigned), sh->sunxi_code[1], f);
            fclose(f);
         }
      }
      if (sh->state.tokens) {
         const size_t sz = 1u << 17;
         char *text = (char *)calloc(1, sz);
         if (text) {
            tgsi_dump_str(sh->state.tokens, 0, text, sz);
            snprintf(path, sizeof(path), SUNXI_DUMP_DIR "\\p%lu_%s_%p.txt", pid, tags[s], (void *)sh);
            FILE *f = fopen(path, "wb");
            if (f) {
               fwrite(text, 1, strlen(text), f);
               fclose(f);
            }
            free(text);
         }
      }
   }

   const struct pipe_blend_state *b = pDevice->sunxi_blend ? &pDevice->sunxi_blend->sunxi_desc : NULL;
   SunxiDrawLog("state d%u ps=%p blend=%p en=%u rgb=%u:%u:%u a=%u:%u:%u mask=%x ind=%u a2c=%u bc=%.3f,%.3f,%.3f,%.3f\n",
                d, (void *)ps, (void *)pDevice->sunxi_blend,
                b ? (unsigned)b->rt[0].blend_enable : 0u,
                b ? (unsigned)b->rt[0].rgb_func : 0u, b ? (unsigned)b->rt[0].rgb_src_factor : 0u,
                b ? (unsigned)b->rt[0].rgb_dst_factor : 0u,
                b ? (unsigned)b->rt[0].alpha_func : 0u, b ? (unsigned)b->rt[0].alpha_src_factor : 0u,
                b ? (unsigned)b->rt[0].alpha_dst_factor : 0u,
                b ? (unsigned)b->rt[0].colormask : 0xfu,
                b ? (unsigned)b->independent_blend_enable : 0u,
                b ? (unsigned)b->alpha_to_coverage : 0u,
                pDevice->sunxi_blend_color[0], pDevice->sunxi_blend_color[1],
                pDevice->sunxi_blend_color[2], pDevice->sunxi_blend_color[3]);

   struct pipe_resource *cb = pDevice->sunxi_ps_cb[0];
   if (cb && cb->target == PIPE_BUFFER && cb->width0 <= 65536) {
      struct pipe_transfer *xfer = NULL;
      const float *p = (const float *)pipe_buffer_map(pipe, cb, PIPE_MAP_READ, &xfer);
      if (p) {
         snprintf(path, sizeof(path), SUNXI_DUMP_DIR "\\p%lu_d%u_pscb0.bin", pid, d);
         FILE *f = fopen(path, "wb");
         if (f) {
            fwrite(p, 1, cb->width0, f);
            fclose(f);
         }
         const unsigned n = cb->width0 / 4u < 8u ? cb->width0 / 4u : 8u;
         SunxiDrawLog("pscb0 d%u size=%u", d, cb->width0);
         for (unsigned i = 0; i < n; ++i)
            SunxiDrawLog(" %.4f", p[i]);
         SunxiDrawLog("\n");
         pipe_buffer_unmap(pipe, xfer);
      }
   }

   struct pipe_resource *rt = pDevice->fb.nr_cbufs ? pDevice->fb.cbufs[0].texture : NULL;
   if (rt && rt_dumps < 40) {
      ++rt_dumps;
      snprintf(path, sizeof(path), SUNXI_DUMP_DIR "\\p%lu_d%u_rt_before.bmp", pid, d);
      SunxiWriteTextureBmp(pipe, rt, path, 2);
   }
}
#else
static void
SunxiDumpTextureOnce(struct pipe_context *pipe, struct pipe_resource *res, unsigned d, unsigned slot)
{
   (void)pipe;
   (void)res;
   (void)d;
   (void)slot;
}

static void
SunxiDumpDrawState(Device *pDevice, unsigned d)
{
   (void)pDevice;
   (void)d;
}
#endif

/* Debug (SUNXI_DRAWLOG): after all earlier work completed, hash every
 * buffer the next draw reads, to tell non-deterministic inputs apart from
 * non-deterministic execution. */
static void
SunxiLogDrawInputs(Device *pDevice)
{
   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_fence_handle *fence = NULL;
   pipe->flush(pipe, &fence, 0);
   if (fence) {
      pipe->screen->fence_finish(pipe->screen, NULL, fence, OS_TIMEOUT_INFINITE);
      pipe->screen->fence_reference(pipe->screen, &fence, NULL);
   }
   static unsigned draw_no;
   char nm[6][32];
   const unsigned d = draw_no++;
   const char *const tags[6] = {"ib", "vb0", "vb1", "cb0", "cb1", "srv"};
   for (unsigned i = 0; i < 6; ++i)
      snprintf(nm[i], sizeof(nm[i]), "d%u_%s", d, tags[i]);
   SunxiDrawLog("fb d%u %ux%u ncb=%u rt0=%p fmt=%u zs=%p\n", d,
                (unsigned)pDevice->fb.width, (unsigned)pDevice->fb.height,
                (unsigned)pDevice->fb.nr_cbufs,
                pDevice->fb.nr_cbufs ? (void *)pDevice->fb.cbufs[0].texture : NULL,
                pDevice->fb.nr_cbufs ? (unsigned)pDevice->fb.cbufs[0].format : 0u,
                (void *)pDevice->fb.zsbuf.texture);
   if (SunxiDrawDumpEnabled()) {
      SunxiDumpDrawState(pDevice, d);
      /* The bytes the draw fetches first from VB slots 0 and 1 (D2D's glyph
       * instances live at an offset of a shared dynamic buffer). */
      int inst0_base = -1;
      for (unsigned s = 0; s < 2; ++s) {
         const struct pipe_vertex_buffer *vb = &pDevice->vertex_buffers[s];
         struct pipe_resource *res = vb->is_user_buffer ? NULL : vb->buffer.resource;
         if (!res || vb->buffer_offset >= res->width0)
            continue;
         unsigned char bytes[64];
         const unsigned n = MIN2((unsigned)sizeof(bytes), res->width0 - vb->buffer_offset);
         pipe_buffer_read(pipe, res, vb->buffer_offset, n, bytes);
         char hex[64 * 3 + 1];
         for (unsigned i = 0; i < n; ++i)
            snprintf(hex + i * 3, 4, "%02x ", bytes[i]);
         SunxiDrawLog("vbdata d%u slot%u off=%u: %s\n", d, s, vb->buffer_offset, hex);
         if (s == 1 && n >= 16)
            memcpy(&inst0_base, bytes + 12, 4);   /* D2D glyph instance: R32 base at +12 */
      }
      /* PS SRV 0 as a buffer (D2D's glyph cache): how much of its start is
       * non-zero, and the bytes at the first glyph instance's base. */
      struct Resource *g = pDevice->srv_owner[MESA_SHADER_FRAGMENT][0];
      if (g && g->resource && g->resource->target == PIPE_BUFFER) {
         struct pipe_transfer *xfer = NULL;
         const uint8_t *p = (const uint8_t *)pipe_buffer_map(pipe, g->resource, PIPE_MAP_READ, &xfer);
         if (p) {
            const unsigned w = g->resource->width0;
            unsigned nz = 0, last_nz = 0;
            for (unsigned i = 0; i < MIN2(w, 65536u); ++i)
               if (p[i]) { ++nz; last_nz = i; }
            char hex[16 * 3 + 1] = "";
            if (inst0_base >= 0 && (unsigned)inst0_base + 16 <= w)
               for (unsigned i = 0; i < 16; ++i)
                  snprintf(hex + i * 3, 4, "%02x ", p[inst0_base + i]);
            SunxiDrawLog("glyphbuf d%u res=%p w=%u nonzero(64K)=%u last=%u base=%d: %s\n", d,
                         (void *)g->resource, w, nz, last_nz, inst0_base, hex);
            pipe_buffer_unmap(pipe, xfer);
         }
      }
      for (unsigned i = 0; i < 4; ++i) {
         struct Resource *r = pDevice->srv_owner[MESA_SHADER_FRAGMENT][i];
         if (r && r->resource && !r->buffer)
            SunxiDumpTextureOnce(pipe, r->resource, d, i);
      }
   }
   SunxiDrawLog("inputs d%u ib=%08x vb0=%08x vb1=%08x cb0=%08x cb1=%08x", d,
                SunxiHashBuffer(pipe, pDevice->index_buffer, nm[0]),
                SunxiHashBuffer(pipe, pDevice->vertex_buffers[0].is_user_buffer ? NULL : pDevice->vertex_buffers[0].buffer.resource, nm[1]),
                SunxiHashBuffer(pipe, pDevice->vertex_buffers[1].is_user_buffer ? NULL : pDevice->vertex_buffers[1].buffer.resource, nm[2]),
                SunxiHashBuffer(pipe, pDevice->sunxi_vs_cb[0], nm[3]),
                SunxiHashBuffer(pipe, pDevice->sunxi_vs_cb[1], nm[4]));
   for (unsigned i = 0; i < 4; ++i) {
      struct pipe_sampler_view *v = pDevice->sampler_views[MESA_SHADER_VERTEX][i];
      if (v)
         SunxiDrawLog(" vsrv%u=%08x", i, SunxiHashBuffer(pipe, v->texture, i == 0 ? nm[5] : NULL));
   }
   SunxiDrawLog("\n");
   /* The PS views and samplers the draw samples (format, levels, layers,
    * swizzle, sampler CSO; the sampler state is logged by CreateSampler). */
   for (unsigned i = 0; i < 2; ++i) {
      struct pipe_sampler_view *v = pDevice->sampler_views[MESA_SHADER_FRAGMENT][i];
      if (!v)
         continue;
      const struct pipe_resource *t = v->texture;
      SunxiDrawLog("psview d%u slot%u res=%p tgt=%u fmt=%u tex=%ux%u lvls=%u view lvl=%u..%u layer=%u..%u swz=%u%u%u%u smp=%p\n",
                   d, i, (void *)t, (unsigned)v->target, (unsigned)v->format, t ? t->width0 : 0, t ? t->height0 : 0,
                   t ? (unsigned)t->last_level + 1 : 0,
                   v->target == PIPE_BUFFER ? 0 : v->u.tex.first_level, v->target == PIPE_BUFFER ? 0 : v->u.tex.last_level,
                   v->target == PIPE_BUFFER ? 0 : v->u.tex.first_layer, v->target == PIPE_BUFFER ? 0 : v->u.tex.last_layer,
                   v->swizzle_r, v->swizzle_g, v->swizzle_b, v->swizzle_a,
                   pDevice->samplers[MESA_SHADER_FRAGMENT][i]);
   }
}

/* Returns false when the device is lost: the caller must not draw. */
static bool
ResolveState(Device *pDevice)
{
   if (SunxiDeviceLost(pDevice)) {
      SunxiReportDeviceLost(pDevice);
      return false;
   }
   if (SunxiDrawLogEnabled())
      SunxiLogDrawInputs(pDevice);
   /* The blend state may have changed which pixel shader variant is needed. */
   BindPixelShader(pDevice);
   BindRasterizerState(pDevice);
   /* Debug: SUNXI_DRAWFLUSH=1 (test processes only) finishes all earlier GPU
    * work before every draw, so consecutive draws never overlap. */
   static int drawflush = -1;
   if (drawflush < 0) {
      const char *v = getenv("SUNXI_DRAWFLUSH");
      drawflush = v && *v ? atoi(v) : 0;
   }
   if (drawflush) {
      struct pipe_fence_handle *fence = NULL;
      pDevice->pipe->flush(pDevice->pipe, &fence, 0);
      if (fence) {
         if (drawflush == 1)
            pDevice->pipe->screen->fence_finish(pDevice->pipe->screen, NULL, fence,
                                                OS_TIMEOUT_INFINITE);
         pDevice->pipe->screen->fence_reference(pDevice->pipe->screen, &fence, NULL);
      }
   }
   /* Without any target the viewport is what limits the raster (draws that
    * only write unordered access views); stream output needs any size. */
   if (!pDevice->fb.nr_cbufs && !pDevice->fb.zsbuf.texture) {
      const struct pipe_viewport_state *vp = &pDevice->viewport0;
      const float limit = (float)pDevice->pipe->screen->caps.max_texture_2d_size;
      const unsigned width = (unsigned)CLAMP(ceilf(vp->translate[0] + fabsf(vp->scale[0])), 1.0f, limit);
      const unsigned height = (unsigned)CLAMP(ceilf(vp->translate[1] + fabsf(vp->scale[1])), 1.0f, limit);
      if (pDevice->fb.width != width || pDevice->fb.height != height) {
         pDevice->fb.width = width;
         pDevice->fb.height = height;
         pDevice->pipe->set_framebuffer_state(pDevice->pipe, &pDevice->fb);
      }
   }
   /* Every draw: pick up new content of surfaces shared by other processes. */
   SunxiWddmRefreshBoundShared(pDevice);
   SunxiGdiTakeBackBound(pDevice);
   /* ... and the render targets this draw writes now differ from their allocation. */
   for (unsigned i = 0; i < PIPE_MAX_COLOR_BUFS; ++i) {
      if (pDevice->rt_resources[i] && !pDevice->rt_resources[i]->wddm_dirty) {
         pDevice->rt_resources[i]->wddm_dirty = true;
         SunxiWddmNoteDirtyShared(pDevice, pDevice->rt_resources[i]);
      }
   }

   if (!pDevice->nir_shaders && pDevice->bound_empty_gs && pDevice->bound_vs &&
       pDevice->bound_vs->state.tokens) {
      Shader *gs = pDevice->bound_empty_gs;
      Shader *vs = pDevice->bound_vs;
      bool remapped = false;
      struct pipe_context *pipe = pDevice->pipe;
      if (!gs->output_resolved) {
         for (unsigned i = 0; i < gs->state.stream_output.num_outputs; ++i) {
            unsigned mapping =
               ShaderFindOutputMapping(vs, gs->state.stream_output.output[i].register_index);
            if (mapping != gs->state.stream_output.output[i].register_index) {
               gs->state.stream_output.output[i].register_index = mapping;
               remapped = true;
            }
         }
         if (remapped) {
            pipe->delete_gs_state(pipe, gs->handle);
            gs->handle = CreateShaderState(pDevice, MESA_SHADER_GEOMETRY, &gs->state);
         }
         gs->output_resolved = true;
      }
      pipe->bind_gs_state(pipe, gs->handle);
      pDevice->gs_current = gs->handle;
   }
   if (pDevice->nir_shaders)
      BindVertexShader(pDevice);
   BindNullConstants(pDevice, MESA_SHADER_VERTEX);
   BindNullConstants(pDevice, MESA_SHADER_FRAGMENT);
   if (pDevice->bound_gs)
      BindNullConstants(pDevice, MESA_SHADER_GEOMETRY);
   if (pDevice->bound_hs) {
      BindNullConstants(pDevice, MESA_SHADER_TESS_CTRL);
      BindNullConstants(pDevice, MESA_SHADER_TESS_EVAL);
   }
   /* A layout may read other slots: the empty ones among them change. */
   if (pDevice->velems_changed)
      pDevice->vbuffers_changed = true;
   update_velems(pDevice);

   if (pDevice->vbuffers_changed) {
      /* Up to the last slot that holds a buffer, as the interface asks; the
       * PowerVR Gallium driver drops a set longer than its 16 slots. */
      unsigned count = MIN2((unsigned)PIPE_MAX_ATTRIBS,
                            (unsigned)pDevice->pipe->screen->caps.max_vertex_buffers);
      struct pipe_vertex_buffer buffers[PIPE_MAX_ATTRIBS];
      memcpy(buffers, pDevice->vertex_buffers, sizeof buffers);
      /* What an input layout reads from a slot without a buffer is 0. The
       * strides of these slots are 0 too. */
      for (unsigned i = 0; pDevice->element_layout && i < pDevice->element_layout->state.count; i++) {
         struct pipe_vertex_buffer *vb = &buffers[pDevice->element_layout->state.velems[i].vertex_buffer_index];
         if (!vb->is_user_buffer && !vb->buffer.resource) {
            vb->buffer.resource = SunxiZeroBuffer(pDevice);
            vb->buffer_offset = 0;
         }
      }
      while (count && !buffers[count - 1].buffer.resource)
         count--;
      cso_set_vertex_buffers(pDevice->cso, count, buffers);
      pDevice->vbuffers_changed = false;
   }
   return true;
}


static struct pipe_resource *
create_null_index_buffer(struct pipe_context *ctx, uint num_indices,
                         unsigned *restart_index, unsigned *index_size,
                         unsigned *ib_offset)
{
   unsigned buf_size = num_indices * sizeof(unsigned);
   unsigned *buf = (unsigned *)calloc(num_indices, sizeof(unsigned));
   struct pipe_resource *ibuf;

   if (!buf)
      return NULL;

   ibuf = pipe_buffer_create_with_data(ctx,
                                       PIPE_BIND_INDEX_BUFFER,
                                       PIPE_USAGE_IMMUTABLE,
                                       buf_size, buf);
   *index_size = 4;
   *restart_index = 0xffffffff;
   *ib_offset = 0;

   free(buf);

   return ibuf;
}

/*
 * ----------------------------------------------------------------------
 *
 * Draw --
 *
 *    The Draw function draws nonindexed primitives.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
Draw(D3D10DDI_HDEVICE hDevice,   // IN
     UINT VertexCount,           // IN
     UINT StartVertexLocation)   // IN
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_DRAW);

   Device *pDevice = CastDevice(hDevice);

   if (!ResolveState(pDevice))
      return;

   assert(pDevice->primitive < MESA_PRIM_COUNT);
   SunxiDrawLog("Draw mode=%u count=%u start=%u\n", (unsigned)pDevice->primitive,
                VertexCount, StartVertexLocation);
   const bool sunxi_red = SunxiRedPsBegin(pDevice);
   /* Through cso: on the PowerVR screen u_vbuf converts vertex formats. */
   cso_draw_arrays(pDevice->cso,
                   pDevice->primitive,
                   StartVertexLocation,
                   VertexCount);
   SunxiRedPsEnd(pDevice, sunxi_red);
}


/*
 * The cut index restarts a strip. Direct3D also defines it for lists (it
 * drops the primitive it lands in), but a driver that cannot restart the
 * current primitive type rejects the whole draw, so there the index is drawn
 * as an ordinary one. Lists with a cut index in them are not expected.
 */
static bool
SunxiRestartSupported(const Device *pDevice)
{
   return (pDevice->pipe->screen->caps.supported_prim_modes_with_restart &
           BITFIELD_BIT(pDevice->primitive)) != 0;
}


/*
 * ----------------------------------------------------------------------
 *
 * DrawIndexed --
 *
 *    The DrawIndexed function draws indexed primitives.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DrawIndexed(D3D10DDI_HDEVICE hDevice,  // IN
            UINT IndexCount,           // IN
            UINT StartIndexLocation,   // IN
            INT BaseVertexLocation)    // IN
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_DRAW);

   Device *pDevice = CastDevice(hDevice);
   struct pipe_draw_info info;
   struct pipe_draw_start_count_bias draw;
   struct pipe_resource *null_ib = NULL;
   unsigned restart_index = pDevice->restart_index;
   unsigned index_size = pDevice->index_size;
   unsigned ib_offset = pDevice->ib_offset;

   assert(pDevice->primitive < MESA_PRIM_COUNT);

   /* XXX I don't think draw still needs this? */
   if (!pDevice->index_buffer) {
      null_ib =
         create_null_index_buffer(pDevice->pipe,
                                  StartIndexLocation + IndexCount,
                                  &restart_index, &index_size, &ib_offset);
      if (!null_ib)
         return;
   }

   if (!ResolveState(pDevice)) {
      pipe_resource_reference(&null_ib, NULL);
      return;
   }

   util_draw_init_info(&info);
   info.index_size = index_size;
   info.mode = pDevice->primitive;
   draw.start = ClampedUAdd(StartIndexLocation, ib_offset / index_size);
   draw.count = IndexCount;
   info.index.resource = null_ib ? null_ib : pDevice->index_buffer;
   draw.index_bias = BaseVertexLocation;
   info.primitive_restart = SunxiRestartSupported(pDevice);
   info.restart_index = restart_index;

   SunxiDrawLog("Draw%s mode=%u count=%u start=%u bias=%d isize=%u inst=%u/%u\n",
                info.index_size ? "Indexed" : "", (unsigned)info.mode, draw.count,
                draw.start, info.index_size ? draw.index_bias : 0,
                info.index_size, info.start_instance, info.instance_count);
   const bool sunxi_red = SunxiRedPsBegin(pDevice);
   cso_draw_vbo(pDevice->cso, &info, 0, NULL, &draw, 1);
   SunxiRedPsEnd(pDevice, sunxi_red);

   if (null_ib) {
      pipe_resource_reference(&null_ib, NULL);
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * DrawInstanced --
 *
 *    The DrawInstanced function draws particular instances
 *    of nonindexed primitives.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DrawInstanced(D3D10DDI_HDEVICE hDevice,      // IN
              UINT VertexCountPerInstance,   // IN
              UINT InstanceCount,            // IN
              UINT StartVertexLocation,      // IN
              UINT StartInstanceLocation)    // IN
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_DRAW);

   Device *pDevice = CastDevice(hDevice);

   if (!InstanceCount) {
      return;
   }

   if (!ResolveState(pDevice))
      return;

   assert(pDevice->primitive < MESA_PRIM_COUNT);
   SunxiDrawLog("DrawInstanced mode=%u\n", (unsigned)pDevice->primitive);
   const bool sunxi_red = SunxiRedPsBegin(pDevice);
   cso_draw_arrays_instanced(pDevice->cso,
                             pDevice->primitive,
                             StartVertexLocation,
                             VertexCountPerInstance,
                             StartInstanceLocation,
                             InstanceCount);
   SunxiRedPsEnd(pDevice, sunxi_red);
}


/*
 * ----------------------------------------------------------------------
 *
 * DrawIndexedInstanced --
 *
 *    The DrawIndexedInstanced function draws particular
 *    instances of indexed primitives.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DrawIndexedInstanced(D3D10DDI_HDEVICE hDevice,   // IN
                     UINT IndexCountPerInstance, // IN
                     UINT InstanceCount,         // IN
                     UINT StartIndexLocation,    // IN
                     INT BaseVertexLocation,     // IN
                     UINT StartInstanceLocation) // IN
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_DRAW);

   Device *pDevice = CastDevice(hDevice);
   struct pipe_draw_info info;
   struct pipe_draw_start_count_bias draw;
   struct pipe_resource *null_ib = NULL;
   unsigned restart_index = pDevice->restart_index;
   unsigned index_size = pDevice->index_size;
   unsigned ib_offset = pDevice->ib_offset;

   assert(pDevice->primitive < MESA_PRIM_COUNT);

   if (!InstanceCount) {
      return;
   }

   /* XXX I don't think draw still needs this? */
   if (!pDevice->index_buffer) {
      null_ib =
         create_null_index_buffer(pDevice->pipe,
                                  StartIndexLocation + IndexCountPerInstance,
                                  &restart_index, &index_size, &ib_offset);
      if (!null_ib)
         return;
   }

   if (!ResolveState(pDevice)) {
      pipe_resource_reference(&null_ib, NULL);
      return;
   }

   util_draw_init_info(&info);
   info.index_size = index_size;
   info.mode = pDevice->primitive;
   draw.start = ClampedUAdd(StartIndexLocation, ib_offset / index_size);
   draw.count = IndexCountPerInstance;
   info.index.resource = null_ib ? null_ib : pDevice->index_buffer;
   draw.index_bias = BaseVertexLocation;
   info.start_instance = StartInstanceLocation;
   info.instance_count = InstanceCount;
   info.primitive_restart = SunxiRestartSupported(pDevice);
   info.restart_index = restart_index;

   SunxiDrawLog("Draw%s mode=%u count=%u start=%u bias=%d isize=%u inst=%u/%u\n",
                info.index_size ? "Indexed" : "", (unsigned)info.mode, draw.count,
                draw.start, info.index_size ? draw.index_bias : 0,
                info.index_size, info.start_instance, info.instance_count);
   const bool sunxi_red = SunxiRedPsBegin(pDevice);
   cso_draw_vbo(pDevice->cso, &info, 0, NULL, &draw, 1);
   SunxiRedPsEnd(pDevice, sunxi_red);

   if (null_ib) {
      pipe_resource_reference(&null_ib, NULL);
   }
}


/*
 * ----------------------------------------------------------------------
 *
 * DrawAuto --
 *
 *    The DrawAuto function works similarly to the Draw function,
 *    except DrawAuto is used for the special case where vertex
 *    data is written through the stream-output unit and then
 *    recycled as a vertex buffer. The driver determines the number
 *    of primitives, in part, by how much data was written to the
 *    buffer through stream output.
 *
 * ----------------------------------------------------------------------
 */

void APIENTRY
DrawAuto(D3D10DDI_HDEVICE hDevice)  // IN
{
   LOG_ENTRYPOINT();
   SunxiFrameTimer frameTimer(SUNXI_FT_DRAW);

   Device *pDevice = CastDevice(hDevice);
   struct pipe_draw_info info;
   struct pipe_draw_indirect_info indirect;


   if (!pDevice->draw_so_target) {
      LOG_UNSUPPORTED("DrawAuto without a set source buffer!");
      return;
   }

   assert(pDevice->primitive < MESA_PRIM_COUNT);

   if (!ResolveState(pDevice))
      return;

   util_draw_init_info(&info);
   info.mode = pDevice->primitive;
   memset(&indirect, 0, sizeof indirect);
   indirect.count_from_stream_output = pDevice->draw_so_target;

   /* The driver takes the vertex count from the target, not from here. */
   const struct pipe_draw_start_count_bias draw = {};
   cso_draw_vbo(pDevice->cso, &info, 0, &indirect, &draw, 1);
}
