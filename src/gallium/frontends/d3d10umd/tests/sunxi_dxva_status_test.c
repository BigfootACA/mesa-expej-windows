/* SPDX-License-Identifier: MIT */
/*
 * Host test of sunxi_dxva_status.c. From src/gallium/frontends/d3d10umd:
 *
 *   cc -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
 *      -Wall -Wextra -Itests/dxva_host -I. -I../../.. \
 *      -o sunxi_dxva_status_test tests/sunxi_dxva_status_test.c sunxi_dxva_status.c
 *   ./sunxi_dxva_status_test
 *
 * Byte layouts of the three DXVA_Status_* structures (against offsets of
 * the DXVA specifications), most recent first, each picture reported once,
 * a full ring keeping the newest SUNXI_DXVA_STATUS_RING, zero fill of what
 * is left, the refusals.
 */
#include <stdio.h>
#include <string.h>

#include "sunxi_dxva_status.h"
#include "sunxi_dxva_h264.h"

static int g_checks, g_failures;

#define CHECK(cond, ...)                                                         \
   do {                                                                          \
      g_checks++;                                                                \
      if (!(cond)) {                                                             \
         if (g_failures++ < 30) {                                                \
            printf("FAILED %s:%d: %s: ", __FILE__, __LINE__, #cond);             \
            printf(__VA_ARGS__);                                                 \
            printf("\n");                                                        \
         }                                                                       \
      }                                                                          \
   } while (0)

static sunxi_dxva_status_entry E(uint32_t fb, uint8_t pic, uint8_t status)
{
   sunxi_dxva_status_entry e;
   memset(&e, 0, sizeof(e));
   e.feedback = fb;
   e.curr_pic = pic;
   e.status = status;
   e.mbs_affected = status ? 0xFFFFu : 0u;
   return e;
}

static uint32_t Le32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static unsigned Le16(const uint8_t *p) { return p[0] | p[1] << 8; }

static void Layouts(void)
{
   sunxi_dxva_status s;
   uint8_t out[64];

   /* H.264: UINT feedback, CurrPic, field_pic_flag, bDXVA_Func, bBufType, bStatus, reserved, USHORT mbs */
   sunxi_dxva_status_init(&s, SUNXI_DXVA_STATUS_H264);
   sunxi_dxva_status_entry e = E(0x01020304u, 0x85, SUNXI_DXVA_STATUS_SEVERE);
   e.field_pic = 1;
   e.buf_type = 6;
   e.mbs_affected = 0x1234;
   sunxi_dxva_status_record(&s, &e);
   CHECK(sunxi_dxva_status_query(&s, out, 12) == 1, "one H.264 entry");
   CHECK(Le32(out) == 0x01020304u && out[4] == 0x85 && out[5] == 1 && out[6] == 1 && out[7] == 6 && out[8] == 3 &&
            out[9] == 0 && Le16(out + 10) == 0x1234,
         "H.264 bytes %02x %02x %02x %02x %02x %02x %04x", out[4], out[5], out[6], out[7], out[8], out[9], Le16(out + 10));

   /* HEVC: USHORT feedback, CurrPic, bBufType, bStatus, reserved, USHORT mbs */
   sunxi_dxva_status_init(&s, SUNXI_DXVA_STATUS_HEVC);
   e = E(0x00ABCDEFu, 0x07, SUNXI_DXVA_STATUS_SEVERE);
   e.buf_type = 4;
   e.mbs_affected = 0x0102;
   sunxi_dxva_status_record(&s, &e);
   CHECK(sunxi_dxva_status_query(&s, out, 8) == 1, "one HEVC entry");
   CHECK(Le16(out) == 0xCDEF && out[2] == 0x07 && out[3] == 4 && out[4] == 3 && out[5] == 0 && Le16(out + 6) == 0x0102,
         "HEVC bytes");

   /* VPx: UINT feedback, CurrPic, bBufType, bStatus, reserved, USHORT mbs */
   sunxi_dxva_status_init(&s, SUNXI_DXVA_STATUS_VPX);
   e = E(77u, 0x7F, SUNXI_DXVA_STATUS_OK);
   sunxi_dxva_status_record(&s, &e);
   memset(out, 0xEE, sizeof(out));
   CHECK(sunxi_dxva_status_query(&s, out, 25) == 1, "one VPx entry in 25 bytes");
   CHECK(Le32(out) == 77u && out[4] == 0x7F && out[5] == 0 && out[6] == 0 && Le16(out + 8) == 0, "VPx bytes");
   int zero = 1;
   for (unsigned i = 10; i < 25; ++i)
      zero &= out[i] == 0;
   CHECK(zero, "the rest of the buffer is zeroed");
   CHECK(out[25] == 0xEE, "nothing written past the buffer");
}

static void Order(void)
{
   sunxi_dxva_status s;
   SUNXI_DXVA_Status_H264 r[8];
   sunxi_dxva_status_init(&s, SUNXI_DXVA_STATUS_H264);
   for (uint32_t fb = 1; fb <= 5; ++fb) {
      sunxi_dxva_status_entry e = E(fb, (uint8_t)fb, fb == 3 ? SUNXI_DXVA_STATUS_SEVERE : SUNXI_DXVA_STATUS_OK);
      sunxi_dxva_status_record(&s, &e);
   }
   /* room for 2: the two newest */
   CHECK(sunxi_dxva_status_query(&s, r, 2 * sizeof(r[0])) == 2, "2 of 5");
   CHECK(r[0].StatusReportFeedbackNumber == 5 && r[1].StatusReportFeedbackNumber == 4, "most recent first: %u %u",
         r[0].StatusReportFeedbackNumber, r[1].StatusReportFeedbackNumber);
   /* then the rest, still newest first, 3 with its error */
   CHECK(sunxi_dxva_status_query(&s, r, sizeof(r)) == 3, "the 3 left");
   CHECK(r[0].StatusReportFeedbackNumber == 3 && r[0].bStatus == 3 && r[1].StatusReportFeedbackNumber == 2 &&
            r[2].StatusReportFeedbackNumber == 1 && r[3].StatusReportFeedbackNumber == 0,
         "order of the rest %u %u %u, entry 3 status %u", r[0].StatusReportFeedbackNumber,
         r[1].StatusReportFeedbackNumber, r[2].StatusReportFeedbackNumber, r[0].bStatus);
   /* everything reported: an empty answer, zeroed */
   CHECK(sunxi_dxva_status_query(&s, r, sizeof(r)) == 0 && r[0].StatusReportFeedbackNumber == 0, "nothing new");
   /* a new picture after that */
   sunxi_dxva_status_entry e = E(6, 6, SUNXI_DXVA_STATUS_OK);
   sunxi_dxva_status_record(&s, &e);
   CHECK(sunxi_dxva_status_query(&s, r, sizeof(r)) == 1 && r[0].StatusReportFeedbackNumber == 6, "the new one only");
}

static void Ring(void)
{
   sunxi_dxva_status s;
   static SUNXI_DXVA_Status_VPx r[SUNXI_DXVA_STATUS_RING + 8];
   sunxi_dxva_status_init(&s, SUNXI_DXVA_STATUS_VPX);
   const uint32_t total = SUNXI_DXVA_STATUS_RING * 3u + 5u;
   for (uint32_t fb = 1; fb <= total; ++fb) {
      sunxi_dxva_status_entry e = E(fb, (uint8_t)(fb & 0x7F), SUNXI_DXVA_STATUS_OK);
      sunxi_dxva_status_record(&s, &e);
   }
   const int n = sunxi_dxva_status_query(&s, r, sizeof(r));
   CHECK(n == (int)SUNXI_DXVA_STATUS_RING, "a full ring reports %d", n);
   for (int i = 0; i < n; ++i)
      CHECK(r[i].StatusReportFeedbackNumber == total - (uint32_t)i, "ring entry %d: %u", i, r[i].StatusReportFeedbackNumber);
   CHECK(r[n].StatusReportFeedbackNumber == 0, "zero after the ring");
}

static void Refusals(void)
{
   sunxi_dxva_status s;
   uint8_t out[16];
   sunxi_dxva_status_init(&s, SUNXI_DXVA_STATUS_NONE);
   sunxi_dxva_status_entry e = E(1, 1, 0);
   sunxi_dxva_status_record(&s, &e);
   CHECK(s.count == 0, "a decoder without status reporting records nothing");
   CHECK(sunxi_dxva_status_query(&s, out, sizeof(out)) == -1, "and refuses queries");
   sunxi_dxva_status_init(&s, SUNXI_DXVA_STATUS_H264);
   CHECK(sunxi_dxva_status_query(&s, out, 11) == -1, "11 bytes hold no H.264 entry");
   CHECK(sunxi_dxva_status_query(&s, NULL, 64) == -1, "no buffer");
   CHECK(sunxi_dxva_status_query(NULL, out, sizeof(out)) == -1, "no record");
   CHECK(sunxi_dxva_status_query(&s, out, 12) == 0, "nothing recorded: 0");
   sunxi_dxva_status_record(NULL, &e);
   sunxi_dxva_status_record(&s, NULL);
   sunxi_dxva_status_init(NULL, SUNXI_DXVA_STATUS_H264);
   CHECK(sunxi_dxva_status_from_result(SUNXI_DXVA_OK) == SUNXI_DXVA_STATUS_OK, "OK");
   CHECK(sunxi_dxva_status_from_result(SUNXI_DXVA_ERR) == SUNXI_DXVA_STATUS_SEVERE &&
            sunxi_dxva_status_from_result(SUNXI_DXVA_UNSUPPORTED) == SUNXI_DXVA_STATUS_SEVERE &&
            sunxi_dxva_status_from_result(SUNXI_DXVA_NO_MEMORY) == SUNXI_DXVA_STATUS_SEVERE &&
            sunxi_dxva_status_from_result(SUNXI_DXVA_NO_DEVICE) == SUNXI_DXVA_STATUS_SEVERE,
         "failures are severe");
}

int main(void)
{
   Layouts();
   Order();
   Ring();
   Refusals();
   printf("%d checks, %d failures\n", g_checks, g_failures);
   return g_failures ? 1 : 0;
}
