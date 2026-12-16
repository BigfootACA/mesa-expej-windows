/*
 * sunxi_dxva_mpeg12.h: MPEG-2 and MPEG-1 DXVA decoding (D3D11 video decoder,
 * D3D11_DECODER_PROFILE_MPEG2_VLD / _MPEG1_VLD) on the MPEG engine of the
 * Allwinner A733 video engine, through sunxi_gpu's SunxiGpuEscAccelVeMpeg12
 * escape (gpu/sunxi_gpu_uapi.h), which decodes one picture (all its slices)
 * into sunxi_gpu buffer objects.
 *
 * Same contract as sunxi_dxva_h264.h (surfaces, result codes, synchronous
 * decode after the caller flushed the GPU). DXVA picture indices
 * (wDecodedPictureIndex, wForwardRefPictureIndex, wBackwardRefPictureIndex)
 * are array slices of the decoder's NV12 output texture.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef SUNXI_DXVA_MPEG12_H
#define SUNXI_DXVA_MPEG12_H

#include <stdbool.h>

#include "sunxi_dxva_h264.h"   /* sunxi_dxva_surface, SUNXI_DXVA_* */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sunxi_dxva_mpeg12 sunxi_dxva_mpeg12;

/* The kernel offers MPEG-1/2 pictures (SunxiGpuEscAccelQuery: video engine bound, ve_codecs bit 2). */
bool sunxi_dxva_mpeg12_available(void);

/* A decoder for MPEG-2 (mpeg1 false) or MPEG-1 streams of width x height luma samples. */
int sunxi_dxva_mpeg12_create(unsigned width, unsigned height, bool mpeg1, sunxi_dxva_mpeg12 **out);
void sunxi_dxva_mpeg12_destroy(sunxi_dxva_mpeg12 *dec);

/*
 * Decode one picture (a frame or one field) from the buffers of one
 * DecoderBeginFrame / SubmitDecoderBuffers / DecoderEndFrame sequence: the
 * picture parameters, the optional quantisation matrices (NULL: the
 * matrices in effect stay, the defaults of the standard at first), the
 * slice control entries (DXVA_SliceInfo, each slice from its start code)
 * and the bitstream they point into.
 */
int sunxi_dxva_mpeg12_decode(sunxi_dxva_mpeg12 *dec,
                             const sunxi_dxva_surface *target,
                             const sunxi_dxva_surface *surfaces, unsigned surface_count,
                             const DXVA_PictureParameters *pp,
                             const DXVA_QmatrixData *qm,
                             const DXVA_SliceInfo *slices, unsigned slice_count,
                             const uint8_t *bitstream, size_t bitstream_bytes);

#ifdef __cplusplus
}
#endif

#endif
