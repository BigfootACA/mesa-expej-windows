/*
 * sunxi_mpeg4_parse.h: header parser for MPEG-4 Part 2 (Simple / Advanced
 * Simple: XviD, DivX 4/5, libavcodec), the MPEG-4 short header, baseline
 * H.263 and Sorenson Spark (FLV1), producing what the A733 video engine's
 * MPEG engine needs per VOP (SUNXI_VE_MPEG4_PARAMS of
 * drivers/multimedia/sunxi_cedar_ve/ve_hw.h) and the list of packets / GOBs
 * the engine decodes one by one (sunxi_dxva_mpeg4.h).
 *
 * The engine does the macroblock layer; everything above it is parsed here
 * on the CPU: VOS / VO / VOL (with quantiser matrices and the DivX / XviD
 * user data that selects the quarter-pel rounding), GOV, VOP, video packet
 * headers (resync markers), short-header / H.263 picture and GOB headers,
 * FLV1 picture headers, and the B-VOP direct-mode distances (TRB / TRD)
 * from the VOP times.
 *
 * Not handled (SUNXI_DXVA_UNSUPPORTED, the caller decodes in software):
 * non-rectangular shapes, scalability, data partitioning / RVLC, sprites
 * other than GMC and GMC with warping points (the affine transform of
 * 14496-2 7.8.4 is not computed yet), complexity estimation headers,
 * NEWPRED, reduced resolution VOPs, not 8-bit video, H.263 PLUSTYPE
 * (H.263+ annexes) and baseline H.263 options (UMV, SAC, AP, PB frames).
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef SUNXI_MPEG4_PARSE_H
#define SUNXI_MPEG4_PARSE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ve_hw.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
   SUNXI_MPEG4_STREAM_MPEG4 = 0,  /* MPEG-4 Part 2 elementary stream (MP4V, XVID, DX50, DIVX, FMP4...), incl. short header */
   SUNXI_MPEG4_STREAM_H263 = 1,   /* ITU-T H.263 (H263, S263) */
   SUNXI_MPEG4_STREAM_FLV1 = 2,   /* Sorenson Spark (FLV1) */
} sunxi_mpeg4_stream;

#define SUNXI_MPEG4_MAX_PACKETS 1024u

/* One engine run: a video packet, a run of GOBs, or the whole VOP. */
typedef struct {
   uint32_t start_bit;     /* the first macroblock bit, from the VOP's first byte (sunxi_mpeg4_picture.offset) */
   uint16_t first_mb;      /* y * width in MBs + x */
   uint16_t mb_count;
   uint8_t quantizer;      /* 1..31 */
} sunxi_mpeg4_packet;

typedef struct {
   SUNXI_VE_MPEG4_PARAMS v;  /* all but Frames[] and the aux addresses */
   unsigned width, height;   /* coded size in pixels */
   bool coded;               /* false: a not-coded VOP (N-VOP): show the last reference again, nothing to decode */
   bool reference;           /* I, P, S; not B nor an FLV1 disposable P */
   uint32_t offset;          /* bytes from the start of the chunk to the VOP (its start code) */
   uint32_t bytes;           /* bytes of the VOP, to the next start code or the end of the chunk */
   int64_t time;             /* in vop_time_increment_resolution ticks (H.263 / FLV1: temporal reference) */
   unsigned packet_count;
   sunxi_mpeg4_packet packets[SUNXI_MPEG4_MAX_PACKETS];
} sunxi_mpeg4_picture;

typedef struct {
   sunxi_mpeg4_stream kind;
   int qpel_override;        /* -1: from the user data, else SUNXI_VE_MPEG4_QPEL_* */

   /* VOL */
   bool have_vol;
   unsigned verid, width, height, time_res, time_bits;
   unsigned interlaced, sprite_enable, warping_points, warping_accuracy, brightness_change;
   unsigned quant_type, quarter_sample, resync_marker_disable, data_partitioned, quant_bits;
   unsigned low_delay;
   uint8_t intra[64], nonintra[64];   /* zigzag order */

   /* user data */
   unsigned divx_version, divx_build, xvid_build;
   bool divx_packed;

   /* time (14496-2 6.3.5, as libavcodec keeps it) */
   int64_t time_base, last_time_base, last_non_b_time, pp_time, t_frame;
   unsigned last_ref_type;   /* the VOP type of the last reference, the co-located type of the next B */
   int last_temporal_ref;
} sunxi_mpeg4_parser;

void sunxi_mpeg4_parser_init(sunxi_mpeg4_parser *p, sunxi_mpeg4_stream kind, int qpel_override);

/* VOS / VO / VOL / user data (the codec private data of MPEG-4); SUNXI_DXVA_OK, _UNSUPPORTED or _ERR. */
int sunxi_mpeg4_parse_config(sunxi_mpeg4_parser *p, const uint8_t *data, size_t bytes);

/*
 * The next picture in data (a sample): headers before it (VOL, GOV, user
 * data) are taken in, the VOP / H.263 / FLV1 picture is parsed into *out,
 * *consumed = the bytes up to the end of that picture (a DivX packed sample
 * holds two VOPs: call again on the rest). SUNXI_DXVA_OK, _UNSUPPORTED
 * (decode in software), _ERR (corrupt), or 1 when no picture is left.
 */
int sunxi_mpeg4_parse_picture(sunxi_mpeg4_parser *p, const uint8_t *data, size_t bytes, size_t *consumed,
                              sunxi_mpeg4_picture *out);

/*
 * A picture with one packet (packets[0]: start bit, quantiser; v filled)
 * that may hold more video packets: the resync markers after packets[0]'s
 * start bit become packets, the counts are closed. For a DXVA host that
 * hands over a whole VOP as one slice. SUNXI_DXVA_OK or _ERR.
 */
int sunxi_mpeg4_find_packets(sunxi_mpeg4_picture *pic, const uint8_t *vop, size_t bytes, unsigned time_resolution);

#ifdef __cplusplus
}
#endif

#endif
