/*
 * sunxi_dxva_status.c: DXVA status reporting. Contract: sunxi_dxva_status.h.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#include <stddef.h>
#include <string.h>

#include "sunxi_dxva_status.h"
#include "sunxi_dxva_h264.h"       /* SUNXI_DXVA_OK and the other results of the back ends */

_Static_assert(sizeof(SUNXI_DXVA_Status_H264) == 12, "DXVA_Status_H264");
_Static_assert(sizeof(SUNXI_DXVA_Status_HEVC) == 8, "DXVA_Status_HEVC");
_Static_assert(sizeof(SUNXI_DXVA_Status_VPx) == 10, "DXVA_Status_VPx");
_Static_assert(offsetof(SUNXI_DXVA_Status_H264, bStatus) == 8, "DXVA_Status_H264.bStatus");
_Static_assert(offsetof(SUNXI_DXVA_Status_HEVC, bStatus) == 4, "DXVA_Status_HEVC.bStatus");
_Static_assert(offsetof(SUNXI_DXVA_Status_VPx, bStatus) == 6, "DXVA_Status_VPx.bStatus");

void sunxi_dxva_status_init(sunxi_dxva_status *s, sunxi_dxva_status_kind kind)
{
   if (!s)
      return;
   memset(s, 0, sizeof(*s));
   s->kind = kind;
}

void sunxi_dxva_status_record(sunxi_dxva_status *s, const sunxi_dxva_status_entry *entry)
{
   if (!s || !entry || s->kind == SUNXI_DXVA_STATUS_NONE)
      return;
   s->e[s->next] = *entry;
   s->e[s->next].reported = false;
   s->next = (s->next + 1u) % SUNXI_DXVA_STATUS_RING;
   if (s->count < SUNXI_DXVA_STATUS_RING)
      s->count++;
}

uint8_t sunxi_dxva_status_from_result(int result)
{
   return result == SUNXI_DXVA_OK ? SUNXI_DXVA_STATUS_OK : SUNXI_DXVA_STATUS_SEVERE;
}

static size_t EntryBytes(sunxi_dxva_status_kind kind)
{
   switch (kind) {
   case SUNXI_DXVA_STATUS_H264: return sizeof(SUNXI_DXVA_Status_H264);
   case SUNXI_DXVA_STATUS_HEVC: return sizeof(SUNXI_DXVA_Status_HEVC);
   case SUNXI_DXVA_STATUS_VPX: return sizeof(SUNXI_DXVA_Status_VPx);
   default: return 0;
   }
}

static void Put(sunxi_dxva_status_kind kind, uint8_t *dst, const sunxi_dxva_status_entry *e)
{
   switch (kind) {
   case SUNXI_DXVA_STATUS_H264: {
      SUNXI_DXVA_Status_H264 r;
      memset(&r, 0, sizeof(r));
      r.StatusReportFeedbackNumber = e->feedback;
      r.CurrPic = e->curr_pic;
      r.field_pic_flag = e->field_pic;
      r.bDXVA_Func = 1;                /* picture decoding */
      r.bBufType = e->buf_type;
      r.bStatus = e->status;
      r.wNumMbsAffected = e->mbs_affected;
      memcpy(dst, &r, sizeof(r));
      break;
   }
   case SUNXI_DXVA_STATUS_HEVC: {
      SUNXI_DXVA_Status_HEVC r;
      memset(&r, 0, sizeof(r));
      r.StatusReportFeedbackNumber = (uint16_t)e->feedback;
      r.CurrPic = e->curr_pic;
      r.bBufType = e->buf_type;
      r.bStatus = e->status;
      r.wNumMbsAffected = e->mbs_affected;
      memcpy(dst, &r, sizeof(r));
      break;
   }
   default: {
      SUNXI_DXVA_Status_VPx r;
      memset(&r, 0, sizeof(r));
      r.StatusReportFeedbackNumber = e->feedback;
      r.CurrPic = e->curr_pic;
      r.bBufType = e->buf_type;
      r.bStatus = e->status;
      r.wNumMbsAffected = e->mbs_affected;
      memcpy(dst, &r, sizeof(r));
      break;
   }
   }
}

int sunxi_dxva_status_query(sunxi_dxva_status *s, void *out, size_t bytes)
{
   if (!s || !out)
      return -1;
   const size_t each = EntryBytes(s->kind);
   if (!each || bytes < each)
      return -1;
   memset(out, 0, bytes);
   const size_t room = bytes / each;
   uint8_t *dst = (uint8_t *)out;
   int written = 0;
   /* Most recent first: back from the slot before next. */
   for (unsigned k = 0; k < s->count && (size_t)written < room; ++k) {
      sunxi_dxva_status_entry *e =
         &s->e[(s->next + SUNXI_DXVA_STATUS_RING - 1u - k) % SUNXI_DXVA_STATUS_RING];
      if (e->reported)
         continue;
      Put(s->kind, dst + (size_t)written * each, e);
      e->reported = true;
      written++;
   }
   return written;
}
