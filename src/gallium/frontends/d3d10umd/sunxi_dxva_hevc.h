/*
 * sunxi_dxva_hevc.h: HEVC Main DXVA decoding (D3D11 video decoder,
 * D3D11_DECODER_PROFILE_HEVC_VLD_MAIN / DXVA_ModeHEVC_VLD_Main, short slice
 * format) on the H.265 block of the Allwinner A733 video engine, through
 * sunxi_gpu's SunxiGpuEscAccelVeHevc escape (gpu/sunxi_gpu_uapi.h), which
 * decodes one slice segment into sunxi_gpu buffer objects.
 *
 * Same contract as sunxi_dxva_h264.h (surfaces, result codes, synchronous
 * decode after the caller flushed the GPU): an NV12 decode target is one
 * linear R8 native texture with the array slices stacked, DXVA picture
 * indices (CurrPic, RefPicList) are array slices of that texture.
 *
 * HEVC Main 10 (D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10, 10-bit 4:2:0): the
 * target is a P010 texture of the same layout (an R16 texture, slices
 * stacked); the engine decodes into its own 8-bit + 2-bit pictures, which the
 * decoder converts to P010 on the CPU (docs/dxva-d3d12-plan.md §22).
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef SUNXI_DXVA_HEVC_H
#define SUNXI_DXVA_HEVC_H

#include <stdbool.h>

#include "sunxi_dxva_h264.h"   /* sunxi_dxva_surface, SUNXI_DXVA_* */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sunxi_dxva_hevc sunxi_dxva_hevc;

/* The kernel offers HEVC slices (SunxiGpuEscAccelQuery: video engine bound, ve_codecs bit 1). */
bool sunxi_dxva_hevc_available(void);

/* A decoder for coded pictures of width x height luma samples (SampleWidth / SampleHeight); main10:
 * Main 10 (10-bit pictures only, P010 targets), else Main (8-bit, NV12 targets). */
int sunxi_dxva_hevc_create(unsigned width, unsigned height, bool main10, sunxi_dxva_hevc **out);
void sunxi_dxva_hevc_destroy(sunxi_dxva_hevc *dec);

/*
 * Decode one picture from the buffers of one DecoderBeginFrame /
 * SubmitDecoderBuffers / DecoderEndFrame sequence: the picture parameters,
 * the optional inverse quantization matrices (NULL: the defaults of the
 * standard when the picture parameters enable scaling lists), the short
 * slice control entries and the bitstream they point into (each slice
 * segment's BSNALunitDataLocation / SliceBytesInBuffer, with or without a
 * start code). surfaces / surface_count / target as for
 * sunxi_dxva_h264_decode.
 */
int sunxi_dxva_hevc_decode(sunxi_dxva_hevc *dec,
                           const sunxi_dxva_surface *target,
                           const sunxi_dxva_surface *surfaces, unsigned surface_count,
                           const DXVA_PicParams_HEVC *pp,
                           const DXVA_Qmatrix_HEVC *qm,
                           const DXVA_Slice_HEVC_Short *slices, unsigned slice_count,
                           const uint8_t *bitstream, size_t bitstream_bytes);

#ifdef __cplusplus
}
#endif

#endif
