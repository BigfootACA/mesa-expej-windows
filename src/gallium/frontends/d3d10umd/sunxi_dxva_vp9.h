/*
 * sunxi_dxva_vp9.h: VP9 Profile 0 DXVA decoding (D3D11 video decoder,
 * D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0) on the H.265 block of the
 * Allwinner A733 video engine, through sunxi_gpu's VP9 escape
 * (SunxiGpuEscAccelVeVp9), which decodes one frame into sunxi_gpu buffer
 * objects.
 *
 * The engine decodes the tiles; the CPU side (sunxi_vp9_prob.h) parses the
 * compressed header, keeps the four probability contexts and adapts them
 * from the counts the engine writes. DXVA_PicParams_VP9 carries the
 * uncompressed header; one DXVA_Slice_VPx_Short per frame (the whole frame,
 * superframes split by the host).
 *
 * Same contract as sunxi_dxva_h264.h (surfaces, result codes, synchronous
 * decode). DXVA picture indices are array slices of the output texture.
 * SUNXI_DXVA_UNSUPPORTED: profiles 1-3 (4:2:2 / 4:4:4 / 10-bit), larger
 * than 8192 x 4352.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef SUNXI_DXVA_VP9_H
#define SUNXI_DXVA_VP9_H

#include <stdbool.h>

#include "sunxi_dxva_h264.h"   /* sunxi_dxva_surface, SUNXI_DXVA_* */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sunxi_dxva_vp9 sunxi_dxva_vp9;

/* The kernel offers VP9 frames (SunxiGpuEscAccelQuery: video engine bound, ve_codecs bit 6). */
bool sunxi_dxva_vp9_available(void);

/* A decoder for frames up to width x height (references of other sizes included). */
int sunxi_dxva_vp9_create(unsigned width, unsigned height, sunxi_dxva_vp9 **out);
void sunxi_dxva_vp9_destroy(sunxi_dxva_vp9 *dec);

int sunxi_dxva_vp9_decode(sunxi_dxva_vp9 *dec,
                          const sunxi_dxva_surface *surfaces, unsigned surface_count,
                          const DXVA_PicParams_VP9 *pp,
                          const DXVA_Slice_VPx_Short *slices, unsigned slice_count,
                          const uint8_t *bitstream, size_t bitstream_bytes);

#ifdef __cplusplus
}
#endif

#endif
