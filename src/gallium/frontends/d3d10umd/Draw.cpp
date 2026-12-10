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
#include "State.h"
#include "Shader.h"
#include "Resource.h"

#include "Debug.h"

#include "util/os_time.h"
#include "util/u_draw.h"
#include <stdlib.h>
#include "util/u_memory.h"
#include "util/u_box.h"
#include "util/u_inlines.h"
#include "util/format/u_format.h"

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
 * Debug ("<pid> dump" in C:\ProgramData\sunxi\drawlog): write a sampled
 * texture to C:\ProgramData\sunxi\dwmdump\d<draw>_s<slot>_<w>x<h>_f<fmt>.bmp,
 * each texture once per process. 4-byte formats are written as they are
 * (BGRA/RGBA bytes), 1-byte formats as grey. All GPU work is already done.
 */
static void
SunxiDumpTextureOnce(struct pipe_context *pipe, struct pipe_resource *res, unsigned d, unsigned slot)
{
   static struct pipe_resource *seen[128];
   static unsigned nseen;
   for (unsigned i = 0; i < nseen; ++i)
      if (seen[i] == res)
         return;
   if (nseen >= 128)
      return;
   seen[nseen++] = res;

   const unsigned bpp = util_format_get_blocksize(res->format);
   const unsigned w = res->width0, h = res->height0;
   if ((bpp != 4 && bpp != 1) || !w || !h || w > 4096 || h > 4096)
      return;
   struct pipe_box box;
   u_box_2d(0, 0, w, h, &box);
   struct pipe_transfer *transfer = NULL;
   const uint8_t *map = (const uint8_t *)pipe->texture_map(pipe, res, 0, PIPE_MAP_READ, &box, &transfer);
   if (!map || !transfer)
      return;
   CreateDirectoryA("C:\\ProgramData\\sunxi\\dwmdump", NULL);
   char path[MAX_PATH];
   snprintf(path, sizeof(path), "C:\\ProgramData\\sunxi\\dwmdump\\p%lu_d%u_s%u_%ux%u_f%u.bmp",
            GetCurrentProcessId(), d, slot, w, h, (unsigned)res->format);
   FILE *f = fopen(path, "wb");
   if (f) {
      const uint32_t size = w * h * 4u;
      uint8_t hdr[54] = {'B', 'M'};
      *(uint32_t *)(hdr + 2) = 54 + size;
      *(uint32_t *)(hdr + 10) = 54;
      *(uint32_t *)(hdr + 14) = 40;
      *(int32_t *)(hdr + 18) = (int32_t)w;
      *(int32_t *)(hdr + 22) = -(int32_t)h;
      *(uint16_t *)(hdr + 26) = 1;
      *(uint16_t *)(hdr + 28) = 32;
      *(uint32_t *)(hdr + 34) = size;
      fwrite(hdr, 1, sizeof(hdr), f);
      uint8_t *row = (uint8_t *)malloc(w * 4u);
      for (unsigned y = 0; row && y < h; ++y) {
         const uint8_t *s = map + y * transfer->stride;
         if (bpp == 4) {
            memcpy(row, s, w * 4u);
         } else {
            for (unsigned x = 0; x < w; ++x) {
               row[x * 4 + 0] = row[x * 4 + 1] = row[x * 4 + 2] = s[x];
               row[x * 4 + 3] = 255;
            }
         }
         fwrite(row, 1, w * 4u, f);
      }
      free(row);
      fclose(f);
   }
   pipe_texture_unmap(pipe, transfer);
   SunxiDrawLog("dump d%u s%u res=%p %ux%u fmt=%u -> %s\n", d, slot, (void *)res, w, h,
                (unsigned)res->format, f ? path : "(open failed)");
}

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
}

static void
ResolveState(Device *pDevice)
{
   if (SunxiDrawLogEnabled())
      SunxiLogDrawInputs(pDevice);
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
   /* Every draw: pick up new content of surfaces shared by other processes. */
   SunxiWddmRefreshBoundShared(pDevice);
   /* ... and the render targets this draw writes now differ from their allocation. */
   for (unsigned i = 0; i < PIPE_MAX_COLOR_BUFS; ++i) {
      if (pDevice->rt_resources[i]) {
         pDevice->rt_resources[i]->wddm_dirty = true;
      }
   }

   if (pDevice->bound_empty_gs && pDevice->bound_vs &&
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
            gs->handle = pipe->create_gs_state(pipe, &gs->state);
         }
         gs->output_resolved = true;
      }
      pipe->bind_gs_state(pipe, gs->handle);
   }
   update_velems(pDevice);

   if (pDevice->vbuffers_changed) {
      cso_set_vertex_buffers(pDevice->cso, PIPE_MAX_ATTRIBS, pDevice->vertex_buffers);
      pDevice->vbuffers_changed = false;
   }
}


static struct pipe_resource *
create_null_index_buffer(struct pipe_context *ctx, uint num_indices,
                         unsigned *restart_index, unsigned *index_size,
                         unsigned *ib_offset)
{
   unsigned buf_size = num_indices * sizeof(unsigned);
   unsigned *buf = (unsigned*)MALLOC(buf_size);
   struct pipe_resource *ibuf;

   memset(buf, 0, buf_size);

   ibuf = pipe_buffer_create_with_data(ctx,
                                       PIPE_BIND_INDEX_BUFFER,
                                       PIPE_USAGE_IMMUTABLE,
                                       buf_size, buf);
   *index_size = 4;
   *restart_index = 0xffffffff;
   *ib_offset = 0;

   FREE(buf);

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

   Device *pDevice = CastDevice(hDevice);

   ResolveState(pDevice);

   assert(pDevice->primitive < MESA_PRIM_COUNT);
   SunxiDrawLog("Draw mode=%u count=%u start=%u\n", (unsigned)pDevice->primitive,
                VertexCount, StartVertexLocation);
   util_draw_arrays(pDevice->pipe,
                    pDevice->primitive,
                    StartVertexLocation,
                    VertexCount);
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
   }

   ResolveState(pDevice);

   util_draw_init_info(&info);
   info.index_size = index_size;
   info.mode = pDevice->primitive;
   draw.start = ClampedUAdd(StartIndexLocation, ib_offset / index_size);
   draw.count = IndexCount;
   info.index.resource = null_ib ? null_ib : pDevice->index_buffer;
   draw.index_bias = BaseVertexLocation;
   info.primitive_restart = true;
   info.restart_index = restart_index;

   SunxiDrawLog("Draw%s mode=%u count=%u start=%u bias=%d isize=%u inst=%u/%u\n",
                info.index_size ? "Indexed" : "", (unsigned)info.mode, draw.count,
                draw.start, info.index_size ? draw.index_bias : 0,
                info.index_size, info.start_instance, info.instance_count);
   pDevice->pipe->draw_vbo(pDevice->pipe, &info, 0, NULL, &draw, 1);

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

   Device *pDevice = CastDevice(hDevice);

   if (!InstanceCount) {
      return;
   }

   ResolveState(pDevice);

   assert(pDevice->primitive < MESA_PRIM_COUNT);
   SunxiDrawLog("DrawInstanced mode=%u\n", (unsigned)pDevice->primitive);
   util_draw_arrays_instanced(pDevice->pipe,
                              pDevice->primitive,
                              StartVertexLocation,
                              VertexCountPerInstance,
                              StartInstanceLocation,
                              InstanceCount);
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
   }

   ResolveState(pDevice);

   util_draw_init_info(&info);
   info.index_size = index_size;
   info.mode = pDevice->primitive;
   draw.start = ClampedUAdd(StartIndexLocation, ib_offset / index_size);
   draw.count = IndexCountPerInstance;
   info.index.resource = null_ib ? null_ib : pDevice->index_buffer;
   draw.index_bias = BaseVertexLocation;
   info.start_instance = StartInstanceLocation;
   info.instance_count = InstanceCount;
   info.primitive_restart = true;
   info.restart_index = restart_index;

   SunxiDrawLog("Draw%s mode=%u count=%u start=%u bias=%d isize=%u inst=%u/%u\n",
                info.index_size ? "Indexed" : "", (unsigned)info.mode, draw.count,
                draw.start, info.index_size ? draw.index_bias : 0,
                info.index_size, info.start_instance, info.instance_count);
   pDevice->pipe->draw_vbo(pDevice->pipe, &info, 0, NULL, &draw, 1);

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

   Device *pDevice = CastDevice(hDevice);
   struct pipe_draw_info info;
   struct pipe_draw_indirect_info indirect;


   if (!pDevice->draw_so_target) {
      LOG_UNSUPPORTED("DrawAuto without a set source buffer!");
      return;
   }

   assert(pDevice->primitive < MESA_PRIM_COUNT);

   ResolveState(pDevice);

   util_draw_init_info(&info);
   info.mode = pDevice->primitive;
   memset(&indirect, 0, sizeof indirect);
   indirect.count_from_stream_output = pDevice->draw_so_target;

   pDevice->pipe->draw_vbo(pDevice->pipe, &info, 0, &indirect, NULL, 1);
}
