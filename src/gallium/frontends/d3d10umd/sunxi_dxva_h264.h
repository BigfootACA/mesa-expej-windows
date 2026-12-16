/*
 * sunxi_dxva_h264.h: H.264 DXVA decoding (D3D11 video decoder, short slice
 * format, DXVA2_ModeH264_E / D3D11_DECODER_PROFILE_H264_VLD_NOFGT) on the
 * Allwinner A733 Cedar video engine, through sunxi_gpu's
 * SunxiGpuEscAccelVeH264 escape (gpu/sunxi_gpu_uapi.h), which decodes one
 * slice into sunxi_gpu buffer objects.
 *
 * Contract between the D3D11 video DDI (D3D11Video.cpp) and the back end
 * (sunxi_dxva_h264.c). See windows-sunxi/docs/dxva-d3d12-plan.md.
 *
 * Surfaces: a decode target is an NV12 resource of the D3D11 UMD, i.e. one
 * linear R8 native texture with the array slices stacked (Resource.cpp,
 * CreateResource): slice k starts at k * pitch * height * 3 / 2 bytes, luma
 * rows first, then the interleaved CbCr rows, both `pitch` bytes apart. The
 * back end gets the kernel BO handle and the pitch from
 * pvr_native_resource_bo_info(). DXVA picture indices (Index7Bits of CurrPic
 * and RefFrameList) are array slices of the decoder's output texture.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef SUNXI_DXVA_H264_H
#define SUNXI_DXVA_H264_H

#include <stddef.h>
#include <stdint.h>
#include <windows.h>
#include <dxva.h>

#ifdef __cplusplus
extern "C" {
#endif

struct pipe_resource;

typedef struct sunxi_dxva_h264 sunxi_dxva_h264;

/* One decode surface: an NV12 resource and its array slice. */
typedef struct {
   struct pipe_resource *resource;   /* NULL: no surface at this index */
   unsigned slice;
} sunxi_dxva_surface;

enum {
   SUNXI_DXVA_OK = 0,
   SUNXI_DXVA_ERR = -1,            /* malformed input or an engine error */
   SUNXI_DXVA_NO_DEVICE = -2,      /* no video engine behind sunxi_gpu */
   SUNXI_DXVA_UNSUPPORTED = -3,    /* stream outside what the engine does (size, tools) */
   SUNXI_DXVA_NO_MEMORY = -4,
};

/* A decoder for coded pictures of width x height luma samples (the D3D11
 * decoder description's SampleWidth / SampleHeight). */
int sunxi_dxva_h264_create(unsigned width, unsigned height, sunxi_dxva_h264 **out);
void sunxi_dxva_h264_destroy(sunxi_dxva_h264 *dec);

/*
 * Decode one picture (a frame or one field) from the buffers of one
 * DecoderBeginFrame / SubmitDecoderBuffers / DecoderEndFrame sequence:
 * the picture parameters, the optional inverse quantization matrix (NULL:
 * flat / from the picture parameters' scaling flags), the short slice
 * control entries and the bitstream buffer they point into (each slice's
 * BSNALunitDataLocation / SliceBytesInBuffer, starting with a 00 00 01
 * start code). surfaces[i] is the surface of DXVA picture index i (i <
 * surface_count); target is CurrPic's. surface_count is the array size of
 * the decoder's output texture (Resource.nv12_slices), and every surface is
 * a slice of that one resource; the texture may be taller than the decoder
 * (1088 rows for a 1080-row stream): the slice height is
 * height0 * 2 / (3 * surface_count) of the R8 backing. The caller flushed
 * and waited for the GPU before this call. Synchronous: the picture is in the
 * target surface when this returns SUNXI_DXVA_OK.
 */
int sunxi_dxva_h264_decode(sunxi_dxva_h264 *dec,
                           const sunxi_dxva_surface *target,
                           const sunxi_dxva_surface *surfaces, unsigned surface_count,
                           const DXVA_PicParams_H264 *pp,
                           const DXVA_Qmatrix_H264 *qm,
                           const DXVA_Slice_H264_Short *slices, unsigned slice_count,
                           const uint8_t *bitstream, size_t bitstream_bytes);

#ifdef __cplusplus
}
#endif

#endif
