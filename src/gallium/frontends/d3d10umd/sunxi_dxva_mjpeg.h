/*
 * sunxi_dxva_mjpeg.h: MJPEG / baseline JPEG DXVA decoding (D3D11 video
 * decoder, DXVA_ModeMJPEG_VLD_420 / _422 / _444) on the MPEG engine of the
 * Allwinner A733 video engine, through sunxi_gpu's SunxiGpuEscAccelVeJpeg
 * escape (gpu/sunxi_gpu_uapi.h), which decodes one picture into an NV12
 * buffer object.
 *
 * The DXVA buffers are those of the Windows SDK's dxva.h (documented on
 * learn.microsoft.com: DXVA_PicParams_MJPEG, DXVA_QMatrix_MJPEG,
 * DXVA_HuffmanTable_MJPEG; D3D11 buffer types PICTURE_PARAMETERS,
 * INVERSE_QUANTIZATION_MATRIX, HUFFMAN_TABLE = 10, BITSTREAM). mingw's
 * dxva.h has the profile GUIDs only, so the structures are restated here
 * from that documentation under SUNXI_ names (static_asserts on the sizes in
 * sunxi_dxva_mjpeg.c). The bitstream holds the scan from its SOS marker
 * (scanOffset[0]); the sampling factors are not in the picture parameters:
 * the decoder profile gives them (4:2:0 = Y 2x2, 4:2:2 = Y 2x1, 4:4:4).
 *
 * The decoder MFT (MFVideoFormat_MJPG) and the camera pipeline call
 * sunxi_mjpeg_parse() to turn a JPEG picture into these structures and the
 * profile, then go through the same D3D11 decoder (or this API directly).
 *
 * Supported: baseline / extended sequential Huffman, 8-bit, one interleaved
 * scan of 3 components (the third using the second one's tables) or one
 * component, 8-bit quantiser values, restart intervals, up to 16384 x 16384.
 * SUNXI_DXVA_UNSUPPORTED: progressive / multi-scan, 12-bit, 16-bit tables,
 * 4 components, other sampling than the profile's.
 *
 * Surfaces, result codes, synchronous decode: as sunxi_dxva_h264.h.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef SUNXI_DXVA_MJPEG_H
#define SUNXI_DXVA_MJPEG_H

#include <stdbool.h>

#include "sunxi_dxva_h264.h"   /* sunxi_dxva_surface, SUNXI_DXVA_* */

#ifdef __cplusplus
extern "C" {
#endif

#pragma pack(push, 1)
typedef struct {
   UINT width;                          /* frame header X */
   UINT height;                         /* frame header Y */
   UCHAR numComponents;                 /* Nf */
   UCHAR bitDepth;                      /* P */
   USHORT reserved16Bits;
   UCHAR quantizationTableSelector[4];  /* Tq of Y, Cb, Cr, A */
   UINT scanOffset[4];                  /* bitstream offset of each scan's SOS marker */
   UINT scanSize[4];                    /* bytes of each scan */
   UCHAR componentIdentifier[4];        /* Ci of Y, Cb, Cr, A */
   USHORT restartInterval;
   USHORT reserved16Bits2;
   UINT reserved32Bits;
   UINT statusReportFeedbackNumber;
} SUNXI_DXVA_PicParams_MJPEG;

typedef struct {
   UINT16 quantvals[4][64];             /* per table slot, DQT (zigzag) order */
} SUNXI_DXVA_QMatrix_MJPEG;

typedef struct {
   UINT8 bits_ac[4][16];
   UINT8 table_ac[4][256];
   UINT8 bits_dc[4][16];
   UINT8 table_dc[4][256];
} SUNXI_DXVA_HuffmanTable_MJPEG;
#pragma pack(pop)

typedef enum {
   SUNXI_MJPEG_420 = 0,
   SUNXI_MJPEG_422 = 1,   /* Y 2x1 */
   SUNXI_MJPEG_444 = 2,
} sunxi_mjpeg_chroma;

typedef struct sunxi_dxva_mjpeg sunxi_dxva_mjpeg;

/* The kernel offers JPEG pictures (SunxiGpuEscAccelQuery: video engine bound, ve_codecs bit 5). */
bool sunxi_dxva_mjpeg_available(void);

int sunxi_dxva_mjpeg_create(unsigned width, unsigned height, sunxi_mjpeg_chroma chroma, sunxi_dxva_mjpeg **out);
void sunxi_dxva_mjpeg_destroy(sunxi_dxva_mjpeg *dec);

/* One picture into surface cur; qm / ht NULL: the Annex K tables. */
int sunxi_dxva_mjpeg_decode(sunxi_dxva_mjpeg *dec, const sunxi_dxva_surface *surfaces, unsigned surface_count,
                            unsigned cur, const SUNXI_DXVA_PicParams_MJPEG *pp, const SUNXI_DXVA_QMatrix_MJPEG *qm,
                            const SUNXI_DXVA_HuffmanTable_MJPEG *ht, const uint8_t *bitstream, size_t bitstream_bytes);

/*
 * For the MFT: a JPEG picture (SOI .. EOI) into the DXVA structures and the
 * profile to decode it with. *has_qm / *has_ht false: the picture has no
 * DQT / DHT (pass NULL: Annex K). scanOffset is relative to jpeg.
 * SUNXI_DXVA_OK, _UNSUPPORTED (decode in software) or _ERR.
 */
int sunxi_mjpeg_parse(const uint8_t *jpeg, size_t bytes, SUNXI_DXVA_PicParams_MJPEG *pp, SUNXI_DXVA_QMatrix_MJPEG *qm,
                      bool *has_qm, SUNXI_DXVA_HuffmanTable_MJPEG *ht, bool *has_ht, sunxi_mjpeg_chroma *chroma);

#ifdef __cplusplus
}
#endif

#endif
