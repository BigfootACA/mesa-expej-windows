/* SPDX-License-Identifier: MIT */
/*
 * sunxi_mjpeg_parse.c: a JPEG picture (SOI .. EOI) into the DXVA MJPEG
 * structures and the profile to decode it with (sunxi_dxva_mjpeg.h). Plain
 * C with no engine or driver dependency, so the decoder MFTs and the camera
 * pipeline can link it on its own; the D3D11 MJPEG decoder in this UMD takes
 * what it produces.
 */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "sunxi_dxva_mjpeg.h"

int sunxi_mjpeg_parse(const uint8_t *j, size_t n, SUNXI_DXVA_PicParams_MJPEG *pp, SUNXI_DXVA_QMatrix_MJPEG *qm,
                      bool *has_qm, SUNXI_DXVA_HuffmanTable_MJPEG *ht, bool *has_ht, sunxi_mjpeg_chroma *chroma)
{
   if (!j || !pp || !qm || !has_qm || !ht || !has_ht || !chroma)
      return SUNXI_DXVA_ERR;
   memset(pp, 0, sizeof(*pp));
   memset(qm, 0, sizeof(*qm));
   memset(ht, 0, sizeof(*ht));
   *has_qm = *has_ht = false;
   *chroma = SUNXI_MJPEG_420;
   if (n < 4 || j[0] != 0xFF || j[1] != 0xD8)
      return SUNXI_DXVA_ERR;
   unsigned hv[3] = { 0, 0, 0 };
   bool sof = false;
   size_t i = 2;
   while (i + 4 <= n) {
      if (j[i] != 0xFF)
         return SUNXI_DXVA_ERR;
      const unsigned m = j[i + 1];
      if (m == 0xFF) {                     /* fill byte */
         i++;
         continue;
      }
      if (m == 0xD8 || (m >= 0xD0 && m <= 0xD7) || m == 0x01) {
         i += 2;
         continue;
      }
      if (m == 0xD9)
         return SUNXI_DXVA_ERR;            /* EOI before a scan */
      const size_t len = (size_t)j[i + 2] << 8 | j[i + 3];
      if (len < 2 || i + 2 + len > n)
         return SUNXI_DXVA_ERR;
      const uint8_t *s = j + i + 4, *e = j + i + 2 + len;
      if (m == 0xC0 || m == 0xC1) {
         if (len < 8)
            return SUNXI_DXVA_ERR;
         pp->bitDepth = s[0];
         pp->height = (UINT)s[1] << 8 | s[2];
         pp->width = (UINT)s[3] << 8 | s[4];
         pp->numComponents = s[5];
         if (pp->numComponents == 0 || pp->numComponents > 4 || len != 8u + 3u * pp->numComponents)
            return SUNXI_DXVA_ERR;
         for (unsigned k = 0; k < pp->numComponents; ++k) {
            pp->componentIdentifier[k] = s[6 + 3 * k];
            if (k < 3)
               hv[k] = s[7 + 3 * k];
            pp->quantizationTableSelector[k] = s[8 + 3 * k];
         }
         sof = true;
      } else if (m >= 0xC2 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
         return SUNXI_DXVA_UNSUPPORTED;    /* progressive, lossless, arithmetic, hierarchical */
      } else if (m == 0xDB) {
         while (s < e) {
            const unsigned pq = s[0] >> 4, tq = s[0] & 15u;
            if (tq > 3 || pq > 1 || s + 1 + 64u * (pq + 1u) > e)
               return SUNXI_DXVA_ERR;
            for (int k = 0; k < 64; ++k)
               qm->quantvals[tq][k] = pq ? (UINT16)(s[1 + 2 * k] << 8 | s[2 + 2 * k]) : s[1 + k];
            s += 1 + 64u * (pq + 1u);
            *has_qm = true;
         }
      } else if (m == 0xC4) {
         while (s < e) {
            const unsigned tc = s[0] >> 4, th = s[0] & 15u;
            if (tc > 1 || th > 3 || s + 17 > e)
               return SUNXI_DXVA_ERR;
            unsigned count = 0;
            for (int k = 0; k < 16; ++k)
               count += s[1 + k];
            if (count > 256 || s + 17 + count > e)
               return SUNXI_DXVA_ERR;
            memcpy(tc ? ht->bits_ac[th] : ht->bits_dc[th], s + 1, 16);
            memcpy(tc ? ht->table_ac[th] : ht->table_dc[th], s + 17, count);
            s += 17 + count;
            *has_ht = true;
         }
      } else if (m == 0xDD) {
         if (len != 4)
            return SUNXI_DXVA_ERR;
         pp->restartInterval = (USHORT)(s[0] << 8 | s[1]);
      } else if (m == 0xDA) {
         if (!sof)
            return SUNXI_DXVA_ERR;
         /* the scan runs to EOI (or the end) */
         size_t end = i + 2 + len;
         while (end + 1 < n && !(j[end] == 0xFF && j[end + 1] == 0xD9))
            end++;
         end = end + 1 < n ? end + 2 : n;
         pp->scanOffset[0] = (UINT)i;
         pp->scanSize[0] = (UINT)(end - i);
         if (pp->numComponents == 3 && (hv[1] != 0x11 || hv[2] != 0x11))
            return SUNXI_DXVA_UNSUPPORTED;
         if (pp->numComponents == 3) {
            if (hv[0] == 0x22)
               *chroma = SUNXI_MJPEG_420;
            else if (hv[0] == 0x21)
               *chroma = SUNXI_MJPEG_422;
            else if (hv[0] == 0x11)
               *chroma = SUNXI_MJPEG_444;
            else
               return SUNXI_DXVA_UNSUPPORTED;
         }
         if (pp->bitDepth != 8 || (pp->numComponents != 1 && pp->numComponents != 3))
            return SUNXI_DXVA_UNSUPPORTED;
         /* a second scan: not baseline interleaved */
         for (size_t k = i + 2 + len; k + 1 < end; ++k)
            if (j[k] == 0xFF && j[k + 1] == 0xDA)
               return SUNXI_DXVA_UNSUPPORTED;
         return SUNXI_DXVA_OK;
      }
      i += 2 + len;
   }
   return SUNXI_DXVA_ERR;
}
