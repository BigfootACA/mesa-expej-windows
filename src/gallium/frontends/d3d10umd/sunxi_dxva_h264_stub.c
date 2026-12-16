/*
 * sunxi_dxva_h264_stub.c: a stand-in for the H.264 DXVA back end
 * (sunxi_dxva_h264.c, contract in sunxi_dxva_h264.h) until it lands, so
 * that the D3D11 video DDI (D3D11Video.cpp) builds and its decoder path can
 * be exercised: decoders are created, every decode reports that there is no
 * video engine. Replaced by sunxi_dxva_h264.c in meson.build.
 *
 * MIT licence, like the rest of the sunxi additions.
 */

#include <stdlib.h>

#include "sunxi_dxva_h264.h"

struct sunxi_dxva_h264 {
   unsigned width;
   unsigned height;
};

int
sunxi_dxva_h264_create(unsigned width, unsigned height, sunxi_dxva_h264 **out)
{
   if (!out)
      return SUNXI_DXVA_ERR;
   *out = NULL;
   if (!width || !height)
      return SUNXI_DXVA_UNSUPPORTED;
   sunxi_dxva_h264 *dec = calloc(1, sizeof(*dec));
   if (!dec)
      return SUNXI_DXVA_NO_MEMORY;
   dec->width = width;
   dec->height = height;
   *out = dec;
   return SUNXI_DXVA_OK;
}

void
sunxi_dxva_h264_destroy(sunxi_dxva_h264 *dec)
{
   free(dec);
}

int
sunxi_dxva_h264_decode(sunxi_dxva_h264 *dec,
                       const sunxi_dxva_surface *target,
                       const sunxi_dxva_surface *surfaces, unsigned surface_count,
                       const DXVA_PicParams_H264 *pp,
                       const DXVA_Qmatrix_H264 *qm,
                       const DXVA_Slice_H264_Short *slices, unsigned slice_count,
                       const uint8_t *bitstream, size_t bitstream_bytes)
{
   (void)target;
   (void)surfaces;
   (void)surface_count;
   (void)pp;
   (void)qm;
   (void)slices;
   (void)slice_count;
   (void)bitstream;
   (void)bitstream_bytes;
   return dec ? SUNXI_DXVA_NO_DEVICE : SUNXI_DXVA_ERR;
}
