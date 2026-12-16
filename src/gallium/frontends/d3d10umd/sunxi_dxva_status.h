/*
 * sunxi_dxva_status.h: DXVA status reporting for the D3D11 video decoder
 * (ID3D11VideoContext::DecoderExtension with Function
 * SUNXI_DXVA_STATUS_REPORTING, the DXVA_STATUS_REPORTING function of the
 * DXVA H.264 / HEVC / VP8-VP9 specifications).
 *
 * EndFrame (D3D11Video.cpp) records each picture's outcome under the
 * StatusReportFeedbackNumber of its picture parameters; a status query
 * returns the pictures not reported yet, most recent first, as an array of
 * the codec's DXVA_Status_* structures, so a host (Microsoft's decoder MFTs)
 * drops or conceals a picture the engine did not decode instead of showing
 * whatever the surface held.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef SUNXI_DXVA_STATUS_H
#define SUNXI_DXVA_STATUS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUNXI_DXVA_STATUS_REPORTING 7u  /* D3D11_VIDEO_DECODER_EXTENSION.Function */
#define SUNXI_DXVA_STATUS_RING 64u      /* pictures remembered, reported or not */

/* bStatus values of the DXVA specifications. */
#define SUNXI_DXVA_STATUS_OK 0u         /* decoded */
#define SUNXI_DXVA_STATUS_MINOR 1u      /* minor problem, usable */
#define SUNXI_DXVA_STATUS_SIGNIFICANT 2u /* erroneous picture */
#define SUNXI_DXVA_STATUS_SEVERE 3u     /* not decoded */

/* Which DXVA_Status_* structure the queries of a decoder get. */
typedef enum {
   SUNXI_DXVA_STATUS_NONE = 0,         /* the profile has no status reporting: queries are refused */
   SUNXI_DXVA_STATUS_H264,             /* DXVA_Status_H264, 12 bytes */
   SUNXI_DXVA_STATUS_HEVC,             /* DXVA_Status_HEVC, 8 bytes */
   SUNXI_DXVA_STATUS_VPX,              /* DXVA_Status_VPx (VP8, VP9), 10 bytes */
} sunxi_dxva_status_kind;

#pragma pack(push, 1)
/* The DXVA structures (dxva.h), defined here so that nothing depends on which header carries them. */
typedef struct {
   uint32_t StatusReportFeedbackNumber;
   uint8_t CurrPic;                    /* DXVA_PicEntry_H264 */
   uint8_t field_pic_flag;
   uint8_t bDXVA_Func;
   uint8_t bBufType;
   uint8_t bStatus;
   uint8_t bReserved8Bits;
   uint16_t wNumMbsAffected;
} SUNXI_DXVA_Status_H264;

typedef struct {
   uint16_t StatusReportFeedbackNumber;
   uint8_t CurrPic;                    /* DXVA_PicEntry_HEVC */
   uint8_t bBufType;
   uint8_t bStatus;
   uint8_t bReserved8Bits;
   uint16_t wNumMbsAffected;
} SUNXI_DXVA_Status_HEVC;

typedef struct {
   uint32_t StatusReportFeedbackNumber;
   uint8_t CurrPic;                    /* DXVA_PicEntry_VPx */
   uint8_t bBufType;
   uint8_t bStatus;
   uint8_t bReserved8Bits;
   uint16_t wNumMbsAffected;
} SUNXI_DXVA_Status_VPx;
#pragma pack(pop)

typedef struct {
   uint32_t feedback;                  /* StatusReportFeedbackNumber (0: not a picture) */
   uint8_t curr_pic;                   /* CurrPic.bPicEntry of the picture parameters */
   uint8_t field_pic;                  /* H.264 field_pic_flag */
   uint8_t status;                     /* SUNXI_DXVA_STATUS_* */
   uint8_t buf_type;                   /* the DXVA buffer type at fault, 0 */
   uint16_t mbs_affected;              /* macroblocks / CTBs not decoded (0xFFFF: unknown) */
   bool reported;
} sunxi_dxva_status_entry;

typedef struct {
   sunxi_dxva_status_kind kind;
   unsigned next;                      /* the slot the next record goes to */
   unsigned count;                     /* recorded, up to SUNXI_DXVA_STATUS_RING */
   sunxi_dxva_status_entry e[SUNXI_DXVA_STATUS_RING];
} sunxi_dxva_status;

/* An empty record for a decoder of the given kind. */
void sunxi_dxva_status_init(sunxi_dxva_status *s, sunxi_dxva_status_kind kind);

/* The outcome of one picture; the oldest record goes when the ring is full. */
void sunxi_dxva_status_record(sunxi_dxva_status *s, const sunxi_dxva_status_entry *entry);

/*
 * The bStatus for a back end's result (SUNXI_DXVA_OK, _ERR, ...): OK is
 * OK; anything else is SEVERE (the picture, or part of it, was not
 * decoded; the back ends do not tell how much).
 */
uint8_t sunxi_dxva_status_from_result(int result);

/*
 * A status query: the pictures not reported yet, most recent first, as
 * DXVA_Status_* structures of the decoder's kind, as many as fit in bytes;
 * what is left of out is zeroed (feedback number 0: no picture). Those
 * returned count as reported. Returns the number written, or -1 if the
 * decoder has no status reporting, out is NULL or bytes holds not even one.
 */
int sunxi_dxva_status_query(sunxi_dxva_status *s, void *out, size_t bytes);

#ifdef __cplusplus
}
#endif

#endif
