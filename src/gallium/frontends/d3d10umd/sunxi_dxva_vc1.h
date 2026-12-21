/*
 * sunxi_dxva_vc1.h: VC-1 / WMV9 decoding on the VC-1 block of the
 * Allwinner A733 video engine, through sunxi_gpu's SunxiGpuEscAccelVeVc1
 * escape (gpu/sunxi_gpu_uapi.h), which decodes one picture's macroblock
 * layer into sunxi_gpu buffer objects.
 *
 * The D3D11 VC1_VLD / VC1_D2010 profiles hand over DXVA_PictureParameters,
 * DXVA_SliceInfo and the bitstream; they do not carry what the engine
 * needs from the picture header (table indices, bitplanes, the quantiser
 * details), so the header is parsed again here (sunxi_vc1_parse.h) and
 * the bitplanes are decoded on the CPU. DXVA's wMBbitOffset is the check
 * that the parse ended where the host's did.
 *
 * Simple / Main profile (WMV3) progressive pictures and Advanced profile
 * (WVC1) progressive, interlaced frame and field pictures. AP slices
 * share one VLD window per frame or field.
 *
 * Surfaces, result codes, synchronous decode: as sunxi_dxva_h264.h.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef SUNXI_DXVA_VC1_H
#define SUNXI_DXVA_VC1_H

#include <stdbool.h>

#include "sunxi_dxva_h264.h"   /* sunxi_dxva_surface, SUNXI_DXVA_*, dxva.h */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sunxi_dxva_vc1 sunxi_dxva_vc1;

/* The kernel offers VC-1 pictures (SunxiGpuEscAccelQuery: video engine bound, ve_codecs bit 8). */
bool sunxi_dxva_vc1_available(void);

/* width / height: the coded picture size (the decoder description's SampleWidth / SampleHeight). */
int sunxi_dxva_vc1_create(unsigned width, unsigned height, sunxi_dxva_vc1 **out);
void sunxi_dxva_vc1_destroy(sunxi_dxva_vc1 *dec);

/*
 * One picture from the DXVA buffers (DXVA VC-1 VLD: the picture
 * parameters, the slice control entries, the bitstream; Simple / Main
 * profile: one entry, the frame data from its first bit, wMBbitOffset
 * 0xFFFF for a skipped P picture).
 */
int sunxi_dxva_vc1_decode_dxva(sunxi_dxva_vc1 *dec, const sunxi_dxva_surface *surfaces, unsigned surface_count,
                               const DXVA_PictureParameters *pp, const DXVA_SliceInfo *slices, unsigned slice_count,
                               const uint8_t *bitstream, size_t bitstream_bytes);

#ifdef __cplusplus
}
#endif

#endif
