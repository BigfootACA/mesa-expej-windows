/*
 * sunxi_dxva_vp8.h: VP8 DXVA decoding (D3D11 video decoder,
 * D3D11_DECODER_PROFILE_VP8_VLD / DXVA_ModeVP8_VLD) on the H.264 block of the
 * Allwinner A733 video engine, through sunxi_gpu's SunxiGpuEscAccelVeVp8
 * escape (gpu/sunxi_gpu_uapi.h), which decodes one frame into sunxi_gpu BOs.
 *
 * Same contract as sunxi_dxva_h264.h (surfaces, result codes, synchronous
 * decode). DXVA picture indices (CurrPic, lst_fb_idx, gld_fb_idx,
 * alt_fb_idx) are array slices of the decoder's NV12 output texture.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef SUNXI_DXVA_VP8_H
#define SUNXI_DXVA_VP8_H

#include <stdbool.h>

#include "sunxi_dxva_h264.h"   /* sunxi_dxva_surface, SUNXI_DXVA_* */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sunxi_dxva_vp8 sunxi_dxva_vp8;

/* The kernel offers VP8 frames (SunxiGpuEscAccelQuery: video engine bound, ve_codecs bit 3). */
bool sunxi_dxva_vp8_available(void);

int sunxi_dxva_vp8_create(unsigned width, unsigned height, sunxi_dxva_vp8 **out);
void sunxi_dxva_vp8_destroy(sunxi_dxva_vp8 *dec);

/*
 * Decode one frame: the picture parameters (frame header values and the
 * probabilities in effect for the frame), the slice entries (normally one)
 * and the bitstream they point into, which holds the whole frame from its
 * 3-byte frame tag on.
 */
int sunxi_dxva_vp8_decode(sunxi_dxva_vp8 *dec,
                          const sunxi_dxva_surface *target,
                          const sunxi_dxva_surface *surfaces, unsigned surface_count,
                          const DXVA_PicParams_VP8 *pp,
                          const DXVA_Slice_VPx_Short *slices, unsigned slice_count,
                          const uint8_t *bitstream, size_t bitstream_bytes);

#ifdef __cplusplus
}
#endif

#endif
