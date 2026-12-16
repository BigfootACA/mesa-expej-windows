/*
 * sunxi_dxva_mpeg4.h: MPEG-4 Part 2 (SP / ASP: XviD, DivX 4/5, libavcodec),
 * MPEG-4 short header, baseline H.263 and Sorenson Spark decoding on the
 * MPEG engine of the Allwinner A733 video engine, through sunxi_gpu's
 * SunxiGpuEscAccelVeMpeg4 escape (gpu/sunxi_gpu_uapi.h), which decodes one
 * video packet / run of GOBs into sunxi_gpu buffer objects.
 *
 * API-independent: the input is a picture parsed by sunxi_mpeg4_parse.h
 * (the engine parameters and the packet list) and its bytes. Callers:
 *  - the decoder MFT (MFVideoFormat_MP4V / XVID / DX50 / DIVX / M4S2, H263,
 *    FLV1): sunxi_mpeg4_parse_config() on the codec private data, then per
 *    sample sunxi_mpeg4_parse_picture() (twice for a DivX packed sample)
 *    and sunxi_dxva_mpeg4_decode() with its reference surfaces (I/P/S:
 *    forward = the newest reference; B: forward = the older, backward = the
 *    newer one; output in display order is the MFT's job). It reaches this
 *    code through the D3D11 video decoder of our user-mode driver, under a
 *    private decoder profile (planned, docs/dxva-d3d12-plan.md §14);
 *  - a D3D11 MPEG4PT2_VLD profile once the DXVA_PicParams_MPEG4_PART2
 *    layout of the Windows SDK's dxva.h is at hand: the DXVA picture
 *    parameters and DXVA_SliceInfo (one per video packet) map onto the same
 *    sunxi_mpeg4_picture.
 *
 * Surfaces, result codes, synchronous decode: as sunxi_dxva_h264.h.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef SUNXI_DXVA_MPEG4_H
#define SUNXI_DXVA_MPEG4_H

#include <stdbool.h>

#include "sunxi_dxva_h264.h"   /* sunxi_dxva_surface, SUNXI_DXVA_* */
#include "sunxi_mpeg4_parse.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SUNXI_DXVA_MPEG4_NONE 0xFFFFu

/*
 * DXVA_PicParams_MPEG4_PART2 of the Windows SDK's um/dxva.h (10.0.28000.0,
 * inside its pack(1) region; mingw's dxva.h does not have it), restated as
 * the interface definition under a SUNXI_ name. The bit fields are kept as
 * their USHORT / UCHAR containers (Microsoft's layout: first field in the
 * lowest bits) and read with the SUNXI_DXVA_MPEG4_* shifts below.
 */
#pragma pack(push, 1)
typedef struct {
   UCHAR short_video_header;
   UCHAR vop_coding_type;
   UCHAR vop_quant;
   USHORT wDecodedPictureIndex;
   USHORT wDeblockedPictureIndex;
   USHORT wForwardRefPictureIndex;
   USHORT wBackwardRefPictureIndex;
   USHORT vop_time_increment_resolution;
   UINT TRB[2];
   UINT TRD[2];
   USHORT wPicFlagBitFields;
   UCHAR profile_and_level_indication;
   UCHAR video_object_layer_verid;
   USHORT vop_width;
   USHORT vop_height;
   USHORT wSpriteBitFields;
   SHORT warping_mv[4][2];
   UCHAR wFcodeBitFields;
   USHORT StatusReportFeedbackNumber;
   USHORT Reserved16BitsA;
   USHORT Reserved16BitsB;
} SUNXI_DXVA_PicParams_MPEG4_PART2;
#pragma pack(pop)

/* wPicFlagBitFields */
#define SUNXI_DXVA_MPEG4_PIC_POSTPROC(f)        ((f) & 3u)
#define SUNXI_DXVA_MPEG4_PIC_INTERLACED(f)      (((f) >> 2) & 1u)
#define SUNXI_DXVA_MPEG4_PIC_QUANT_TYPE(f)      (((f) >> 3) & 1u)
#define SUNXI_DXVA_MPEG4_PIC_QUARTER_SAMPLE(f)  (((f) >> 4) & 1u)
#define SUNXI_DXVA_MPEG4_PIC_RESYNC_DISABLE(f)  (((f) >> 5) & 1u)
#define SUNXI_DXVA_MPEG4_PIC_PARTITIONED(f)     (((f) >> 6) & 1u)
#define SUNXI_DXVA_MPEG4_PIC_RVLC(f)            (((f) >> 7) & 1u)
#define SUNXI_DXVA_MPEG4_PIC_REDUCED_RES(f)     (((f) >> 8) & 1u)
#define SUNXI_DXVA_MPEG4_PIC_VOP_CODED(f)       (((f) >> 9) & 1u)
#define SUNXI_DXVA_MPEG4_PIC_ROUNDING(f)        (((f) >> 10) & 1u)
#define SUNXI_DXVA_MPEG4_PIC_DC_VLC_THR(f)      (((f) >> 11) & 7u)
#define SUNXI_DXVA_MPEG4_PIC_TOP_FIELD_FIRST(f) (((f) >> 14) & 1u)
#define SUNXI_DXVA_MPEG4_PIC_ALT_VSCAN(f)       (((f) >> 15) & 1u)
/* wSpriteBitFields */
#define SUNXI_DXVA_MPEG4_SPRITE_ENABLE(f)       ((f) & 3u)
#define SUNXI_DXVA_MPEG4_SPRITE_POINTS(f)       (((f) >> 2) & 63u)
#define SUNXI_DXVA_MPEG4_SPRITE_ACCURACY(f)     (((f) >> 8) & 3u)
/* wFcodeBitFields */
#define SUNXI_DXVA_MPEG4_FCODE_FORWARD(f)       ((f) & 7u)
#define SUNXI_DXVA_MPEG4_FCODE_BACKWARD(f)      (((f) >> 3) & 7u)
/*
 * Reserved16BitsA: a sunxi extension, read only with short_video_header set
 * (hosts that follow the SDK send 0 there). Baseline H.263 and Sorenson
 * Spark (FLV1) decode through the MPEG-4 profile as short-header pictures
 * (one DXVA_SliceInfo per GOB / picture); they also need the engine's
 * unrestricted MVs and H.263 MV prediction (sunxi_mpeg4_parse.c sets both
 * for H263 and FLV1 streams), and an FLV1 format 1 picture the Sorenson
 * escape codes. sunxi_video_mft.dll sends them.
 */
#define SUNXI_DXVA_MPEG4_EXT_H263_UMV           0x0001u
#define SUNXI_DXVA_MPEG4_EXT_H263_PMV           0x0002u
#define SUNXI_DXVA_MPEG4_EXT_SORENSON_ESC       0x0004u   /* FLV1 picture format 1 */

typedef struct sunxi_dxva_mpeg4 sunxi_dxva_mpeg4;

/* The kernel offers MPEG-4 packets (SunxiGpuEscAccelQuery: video engine bound, ve_codecs bit 4). */
bool sunxi_dxva_mpeg4_available(void);

int sunxi_dxva_mpeg4_create(unsigned width, unsigned height, sunxi_dxva_mpeg4 **out);
void sunxi_dxva_mpeg4_destroy(sunxi_dxva_mpeg4 *dec);

/*
 * Decode one parsed picture into surface cur. fwd: the forward reference
 * (P, S, B), bwd: the backward one (B); SUNXI_DXVA_MPEG4_NONE where there
 * is none. vop: the picture's bytes (pic->bytes from its start code, i.e.
 * the chunk + pic->offset). A not-coded VOP (pic->coded false) decodes
 * nothing: SUNXI_DXVA_OK, the caller shows the last reference again.
 */
int sunxi_dxva_mpeg4_decode(sunxi_dxva_mpeg4 *dec, const sunxi_dxva_surface *surfaces, unsigned surface_count,
                            unsigned cur, unsigned fwd, unsigned bwd,
                            const sunxi_mpeg4_picture *pic, const uint8_t *vop);

/*
 * D3D11 MPEG4PT2_VLD_SIMPLE / _ADVSIMPLE_NOGMC: one VOP from the DXVA
 * buffers. The picture parameters, the optional matrices (DXVA_QmatrixData:
 * [0] intra, [1] non-intra, zigzag order; NULL keeps the ones in effect, the
 * MPEG-4 defaults at first), one DXVA_SliceInfo per video packet / GOB
 * (dwSliceDataLocation + wMBbitOffset bits = its first macroblock,
 * wHorizontal/VerticalPosition its first MB, wNumberMBsInSlice its count or
 * 0, wQuantizerScaleCode its quantiser), and the bitstream they point into.
 * One slice for a VOP with resync markers is split into its packets here.
 * TRB[0] / TRD[0]: the frame distances, TRB[1] / TRD[1]: the field ones in
 * frame periods (as NVDEC's CUVIDMPEG4PICPARAMS; board check with a real
 * host). Sprites (GMC) are refused.
 */
int sunxi_dxva_mpeg4_decode_dxva(sunxi_dxva_mpeg4 *dec, const sunxi_dxva_surface *surfaces, unsigned surface_count,
                                 const SUNXI_DXVA_PicParams_MPEG4_PART2 *pp, const DXVA_QmatrixData *qm,
                                 const DXVA_SliceInfo *slices, unsigned slice_count,
                                 const uint8_t *bitstream, size_t bitstream_bytes);

#ifdef __cplusplus
}
#endif

#endif
