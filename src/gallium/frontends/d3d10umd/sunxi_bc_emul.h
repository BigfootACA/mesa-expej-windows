/* SPDX-License-Identifier: MIT */

/*
 * sunxi_bc_emul.h --
 *    Block-compressed (BC1-BC7) textures on a GPU that cannot sample them
 *    (the PowerVR BXM-4-64 has no BCn texture formats).
 *
 * The application sees the compressed format: it writes and maps
 * compressed blocks, at the D3D pitches (a row pitch is one row of 4x4
 * blocks). Those bytes are kept in a CPU shadow (struct sunxi_bc), and
 * every block that is written is decoded into a texture of an uncompressed
 * format the GPU samples (sunxi_bc_decoded_format). The GPU never writes a
 * BCn texture (not renderable, no unordered access), so the shadow stays
 * what the texture holds.
 *
 * The decoders are Mesa's (src/util/format: u_format_s3tc, u_format_rgtc,
 * u_format_bptc; MIT) through util_format_translate, which clips partial
 * blocks at the right and bottom edges. Everything here is plain C without
 * Gallium contexts, so that tests/bc_emul_test.c runs it on the host; the
 * D3D side is in Resource.cpp (SunxiBc*).
 */

#ifndef SUNXI_BC_EMUL_H
#define SUNXI_BC_EMUL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "util/format/u_format.h"


#ifdef __cplusplus
extern "C" {
#endif

/* One subresource of the shadow (D3D order: level + layer * levels). */
struct sunxi_bc_sub {
   size_t offset;          /* into sunxi_bc::data */
   unsigned row_pitch;     /* bytes of one row of blocks */
   unsigned slice_pitch;   /* bytes of one slice (3D) */
   unsigned width, height, depth;   /* texels of this level */
};

struct sunxi_bc {
   enum pipe_format format;   /* the resource's compressed format */
   /* The compressed format the shadow is decoded as: format, or for a
    * typeless BC4 / BC5 / BC6H texture the signedness of the last view
    * (sunxi_bc_set_decode). */
   enum pipe_format decode;
   unsigned block_bytes;
   unsigned levels, layers, subresources;
   struct sunxi_bc_sub *sub;
   uint8_t *data;
   size_t size;
   uint8_t *mapped_write;     /* per subresource: mapped for writing */
};


/*
 * The uncompressed format a texture of this compressed format is stored
 * as, sRGB kept (a view decides how it is read); PIPE_FORMAT_NONE for a
 * format that is not emulated.
 */
static inline enum pipe_format
sunxi_bc_decoded_format(enum pipe_format compressed)
{
   switch (compressed) {
   case PIPE_FORMAT_DXT1_RGBA:
   case PIPE_FORMAT_DXT3_RGBA:
   case PIPE_FORMAT_DXT5_RGBA:
   case PIPE_FORMAT_BPTC_RGBA_UNORM:
      return PIPE_FORMAT_R8G8B8A8_UNORM;
   case PIPE_FORMAT_DXT1_SRGBA:
   case PIPE_FORMAT_DXT3_SRGBA:
   case PIPE_FORMAT_DXT5_SRGBA:
   case PIPE_FORMAT_BPTC_SRGBA:
      return PIPE_FORMAT_R8G8B8A8_SRGB;
   case PIPE_FORMAT_RGTC1_UNORM:
      return PIPE_FORMAT_R8_UNORM;
   case PIPE_FORMAT_RGTC1_SNORM:
      return PIPE_FORMAT_R8_SNORM;
   case PIPE_FORMAT_RGTC2_UNORM:
      return PIPE_FORMAT_R8G8_UNORM;
   case PIPE_FORMAT_RGTC2_SNORM:
      return PIPE_FORMAT_R8G8_SNORM;
   case PIPE_FORMAT_BPTC_RGB_FLOAT:
   case PIPE_FORMAT_BPTC_RGB_UFLOAT:
      return PIPE_FORMAT_R16G16B16A16_FLOAT;
   default:
      return PIPE_FORMAT_NONE;
   }
}


/*
 * A view of format view on a texture created as created: the compressed
 * format to decode the shadow as, if the view reads the same bytes with
 * another signedness (BC4 / BC5 UNORM <-> SNORM, BC6H UF16 <-> SF16, all of
 * one typeless family); otherwise created.
 */
static inline enum pipe_format
sunxi_bc_view_decode(enum pipe_format created, enum pipe_format view)
{
   switch (view) {
   case PIPE_FORMAT_RGTC1_UNORM:
   case PIPE_FORMAT_RGTC1_SNORM:
      return created == PIPE_FORMAT_RGTC1_UNORM || created == PIPE_FORMAT_RGTC1_SNORM ? view : created;
   case PIPE_FORMAT_RGTC2_UNORM:
   case PIPE_FORMAT_RGTC2_SNORM:
      return created == PIPE_FORMAT_RGTC2_UNORM || created == PIPE_FORMAT_RGTC2_SNORM ? view : created;
   case PIPE_FORMAT_BPTC_RGB_FLOAT:
   case PIPE_FORMAT_BPTC_RGB_UFLOAT:
      return created == PIPE_FORMAT_BPTC_RGB_FLOAT || created == PIPE_FORMAT_BPTC_RGB_UFLOAT ? view : created;
   default:
      return created;
   }
}


static inline void
sunxi_bc_fini(struct sunxi_bc *bc)
{
   free(bc->sub);
   free(bc->data);
   free(bc->mapped_write);
   memset(bc, 0, sizeof(*bc));
}


/*
 * Lay out the shadow of a texture: width x height x depth texels at level
 * 0 (depth 1 unless 3D), levels mip levels, layers array slices (6 per cube).
 * All zeros to start with.
 */
static inline bool
sunxi_bc_init(struct sunxi_bc *bc, enum pipe_format format, unsigned width, unsigned height,
              unsigned depth, unsigned levels, unsigned layers)
{
   memset(bc, 0, sizeof(*bc));
   if (sunxi_bc_decoded_format(format) == PIPE_FORMAT_NONE || !width || !height || !depth ||
       !levels || !layers || levels > 16)
      return false;
   const struct util_format_description *desc = util_format_description(format);
   if (!desc || desc->block.width != 4 || desc->block.height != 4)
      return false;
   bc->format = format;
   bc->decode = format;
   bc->block_bytes = desc->block.bits / 8;
   bc->levels = levels;
   bc->layers = layers;
   bc->subresources = levels * layers;
   bc->sub = (struct sunxi_bc_sub *)calloc(bc->subresources, sizeof(*bc->sub));
   bc->mapped_write = (uint8_t *)calloc(bc->subresources, 1);
   if (!bc->sub || !bc->mapped_write) {
      sunxi_bc_fini(bc);
      return false;
   }
   size_t offset = 0;
   for (unsigned layer = 0; layer < layers; layer++) {
      for (unsigned level = 0; level < levels; level++) {
         struct sunxi_bc_sub *s = &bc->sub[level + layer * levels];
         s->width = width >> level ? width >> level : 1;
         s->height = height >> level ? height >> level : 1;
         s->depth = depth >> level ? depth >> level : 1;
         const uint64_t row = (uint64_t)((s->width + 3) / 4) * bc->block_bytes;
         const uint64_t slice = row * ((s->height + 3) / 4);
         const uint64_t bytes = slice * s->depth;
         if (slice > UINT32_MAX || offset + bytes > (size_t)INT32_MAX) {
            sunxi_bc_fini(bc);
            return false;
         }
         s->offset = offset;
         s->row_pitch = (unsigned)row;
         s->slice_pitch = (unsigned)slice;
         offset += (size_t)bytes;
      }
   }
   bc->size = offset;
   bc->data = (uint8_t *)calloc(offset ? offset : 1, 1);
   if (!bc->data) {
      sunxi_bc_fini(bc);
      return false;
   }
   return true;
}


/*
 * Grow a texel box of a subresource to whole blocks and clip it to the
 * level: x and y go down to a block boundary, the far edges up to one or to
 * the level's edge. False if nothing is left.
 */
static inline bool
sunxi_bc_block_box(const struct sunxi_bc *bc, unsigned sub, unsigned *x, unsigned *y, unsigned *z,
                   unsigned *w, unsigned *h, unsigned *d)
{
   if (sub >= bc->subresources)
      return false;
   const struct sunxi_bc_sub *s = &bc->sub[sub];
   if (*x >= s->width || *y >= s->height || *z >= s->depth || !*w || !*h || !*d)
      return false;
   unsigned x1 = *x + *w < s->width ? *x + *w : s->width;
   unsigned y1 = *y + *h < s->height ? *y + *h : s->height;
   unsigned z1 = *z + *d < s->depth ? *z + *d : s->depth;
   *x &= ~3u;
   *y &= ~3u;
   x1 = (x1 + 3) & ~3u;
   y1 = (y1 + 3) & ~3u;
   if (x1 > s->width)
      x1 = s->width;
   if (y1 > s->height)
      y1 = s->height;
   *w = x1 - *x;
   *h = y1 - *y;
   *d = z1 - *z;
   return true;
}


/* The block that holds texel (x, y) of slice z of a subresource. */
static inline uint8_t *
sunxi_bc_block(const struct sunxi_bc *bc, unsigned sub, unsigned x, unsigned y, unsigned z)
{
   const struct sunxi_bc_sub *s = &bc->sub[sub];
   return bc->data + s->offset + (size_t)z * s->slice_pitch + (size_t)(y / 4) * s->row_pitch +
          (size_t)(x / 4) * bc->block_bytes;
}


/*
 * Copy the blocks of a block box (sunxi_bc_block_box) between the shadow and
 * memory laid out with mem_row_pitch bytes per row of blocks and
 * mem_slice_pitch per slice; to_shadow says which way.
 */
static inline void
sunxi_bc_copy_blocks(struct sunxi_bc *bc, unsigned sub, unsigned x, unsigned y, unsigned z,
                     unsigned w, unsigned h, unsigned d, void *mem, size_t mem_row_pitch,
                     size_t mem_slice_pitch, bool to_shadow)
{
   const size_t row_bytes = (size_t)((w + 3) / 4) * bc->block_bytes;
   const unsigned rows = (h + 3) / 4;
   for (unsigned k = 0; k < d; k++) {
      for (unsigned r = 0; r < rows; r++) {
         uint8_t *shadow = sunxi_bc_block(bc, sub, x, y + r * 4, z + k);
         uint8_t *other = (uint8_t *)mem + k * mem_slice_pitch + r * mem_row_pitch;
         if (to_shadow)
            memcpy(shadow, other, row_bytes);
         else
            memcpy(other, shadow, row_bytes);
      }
   }
}


/*
 * Decode a block box of a subresource into memory of the decoded format
 * (sunxi_bc_decoded_format(bc->decode), w x h x d texels, dst_stride bytes
 * per texel row, dst_slice_stride per slice), dst pointing at texel (x, y, z).
 * sRGB is not converted: the bytes are those of the linear twin.
 */
static inline bool
sunxi_bc_decode(const struct sunxi_bc *bc, unsigned sub, unsigned x, unsigned y, unsigned z,
                unsigned w, unsigned h, unsigned d, void *dst, unsigned dst_stride,
                size_t dst_slice_stride)
{
   const enum pipe_format src_format = util_format_linear(bc->decode);
   const enum pipe_format dst_format = util_format_linear(sunxi_bc_decoded_format(bc->decode));
   if (dst_format == PIPE_FORMAT_NONE)
      return false;
   const struct sunxi_bc_sub *s = &bc->sub[sub];
   for (unsigned k = 0; k < d; k++) {
      if (!util_format_translate(dst_format, (uint8_t *)dst + k * dst_slice_stride, dst_stride, 0, 0,
                                 src_format, sunxi_bc_block(bc, sub, x, y, z + k), s->row_pitch,
                                 0, 0, w, h))
         return false;
   }
   return true;
}

#ifdef __cplusplus
}
#endif

#endif /* SUNXI_BC_EMUL_H */
