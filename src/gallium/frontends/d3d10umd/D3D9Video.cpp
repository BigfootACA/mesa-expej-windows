/* SPDX-License-Identifier: MIT */

/*
 * D3D9Video.cpp --
 *    WDDM D3D9 DXVA2 Hardware Video Decoding DDI (GetCaps decode queries +
 *    CreateDecodeDevice / DestroyDecodeDevice / SetDecodeRenderTarget /
 *    DecodeBeginFrame / DecodeExecute / DecodeEndFrame / DecodeExtensionExecute)
 *    backed by the Allwinner A733 Cedar Video Engine via sunxi_dxva_*.h.
 */

#include "D3D9Umd.h"
#include "Debug.h"

#include "sunxi_dxva_h264.h"
#include "sunxi_dxva_hevc.h"
#include "sunxi_dxva_mpeg12.h"
#include "sunxi_dxva_vp8.h"
#include "sunxi_dxva_mjpeg.h"
#include "sunxi_dxva_mpeg4.h"
#include "sunxi_dxva_vc1.h"
#include "sunxi_dxva_vp9.h"
#include "sunxi_dxva_status.h"
#include "imagination/vulkan/winsys/wddm/gpu/sunxi_gpu_uapi.h"

#include "util/u_math.h"
#include "util/u_sampler.h"
#include "tgsi/tgsi_ureg.h"
#include "compiler/nir/nir.h"
#include "nir/tgsi_to_nir.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

namespace {

static constexpr D3DDDIFORMAT kFmtNV12 = static_cast<D3DDDIFORMAT>(0x3231564Eu); /* MAKEFOURCC('N','V','1','2') */
static constexpr D3DDDIFORMAT kFmtP010 = static_cast<D3DDDIFORMAT>(0x30313050u); /* MAKEFOURCC('P','0','1','0') */

/* DXVA2 profile GUIDs (identical to D3D11Video.cpp). */
static const GUID kGuidH264VldNoFgt =
   { 0x1b81be68, 0xa0c7, 0x11d3, { 0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5 } };
static const GUID kGuidHevcVldMain =
   { 0x5b11d51b, 0x2f4c, 0x4452, { 0xbc, 0xc3, 0x09, 0xf2, 0xa1, 0x16, 0x0c, 0xc0 } };
static const GUID kGuidHevcVldMain10 =
   { 0x107af0e0, 0xef1a, 0x4d19, { 0xab, 0xa8, 0x67, 0xa1, 0x63, 0x07, 0x3d, 0x13 } };
static const GUID kGuidMpeg2Vld =
   { 0xee27417f, 0x5e28, 0x4e65, { 0xbe, 0xea, 0x1d, 0x26, 0xb5, 0x08, 0xad, 0xc9 } };
static const GUID kGuidMpeg2and1Vld =
   { 0x86695f12, 0x340e, 0x4f04, { 0x9f, 0xd3, 0x92, 0x53, 0xdd, 0x32, 0x74, 0x60 } };
static const GUID kGuidMpeg1Vld =
   { 0x6f3ec719, 0x3735, 0x42cc, { 0x80, 0x63, 0x65, 0xcc, 0x3c, 0xb3, 0x66, 0x16 } };
static const GUID kGuidVp8Vld =
   { 0x90b899ea, 0x3a62, 0x4705, { 0x88, 0xb3, 0x8d, 0xf0, 0x4b, 0x27, 0x44, 0xe7 } };
static const GUID kGuidVp9Profile0 =
   { 0x463707f8, 0xa1d0, 0x4585, { 0x87, 0x6d, 0x83, 0xaa, 0x6d, 0x60, 0xb8, 0x9e } };
static const GUID kGuidMjpeg420 =
   { 0x725cb506, 0x0c29, 0x43c4, { 0x94, 0x40, 0x8e, 0x93, 0x97, 0x90, 0x3a, 0x04 } };
static const GUID kGuidMjpeg422 =
   { 0x5b77b9cd, 0x1a35, 0x4c30, { 0x9f, 0xd8, 0xef, 0x4b, 0x60, 0xc0, 0x35, 0xdd } };
static const GUID kGuidMjpeg444 =
   { 0xd95161f9, 0x0d44, 0x47e6, { 0xbc, 0xf5, 0x1b, 0xfb, 0xfb, 0x26, 0x8f, 0x97 } };
static const GUID kGuidMpeg4Simple =
   { 0xefd64d74, 0xc9e8, 0x41d7, { 0xa5, 0xe9, 0xe9, 0xb0, 0xe3, 0x9f, 0xa3, 0x19 } };
static const GUID kGuidMpeg4AdvSimpleNoGmc =
   { 0xed418a9f, 0x010d, 0x4eda, { 0x9a, 0xe3, 0x9a, 0x65, 0x35, 0x8d, 0x8d, 0x2e } };
static const GUID kGuidVc1Vld =
   { 0x1b81bea3, 0xa0c7, 0x11d3, { 0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5 } };
static const GUID kGuidVc1D2010 =
   { 0x1b81bea4, 0xa0c7, 0x11d3, { 0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5 } };
static const GUID kGuidNoEncrypt =
   { 0x1b81bed0, 0xa0c7, 0x11d3, { 0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5 } };
static const GUID kGuidNull =
   { 0x00000000, 0x0000, 0x0000, { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 } };

/* DXVA2 Video Processor device GUIDs (Progressive + Bob). */
static const GUID kGuidVpProgressive =
   { 0x5a54a0c9, 0xc7ec, 0x4bd9, { 0x8e, 0xde, 0xf3, 0xc7, 0x5d, 0xc4, 0x39, 0x3b } };
static const GUID kGuidVpBob =
   { 0x335aa36e, 0x7884, 0x43a4, { 0x9c, 0x91, 0x7f, 0x87, 0xfa, 0xf3, 0xe3, 0x7e } };

static bool IsVpGuid(const GUID *g) {
   return g && (IsEqualGUID(*g, kGuidVpProgressive) || IsEqualGUID(*g, kGuidVpBob));
}

static bool IsVpRtFormat(D3DDDIFORMAT fmt) {
   return fmt == D3DDDIFMT_X8R8G8B8 || fmt == D3DDDIFMT_A8R8G8B8;
}

static DXVADDI_FIXED32 FloatToFixed32(float v) {
   DXVADDI_FIXED32 f;
   const float fl = floorf(v);
   f.Value = static_cast<SHORT>(fl);
   f.Fraction = static_cast<USHORT>(CLAMP((v - fl) * 65536.0f + 0.5f, 0.0f, 65535.0f));
   return f;
}

static float Fixed32ToFloat(DXVADDI_FIXED32 f) {
   return static_cast<float>(f.Value) + static_cast<float>(f.Fraction) / 65536.0f;
}

static constexpr unsigned kMaxProfiles = 16u;
static constexpr unsigned kMaxSlices = 1024u;
static constexpr unsigned kBitstreamBytes = 4u << 20;
static constexpr size_t   kMaxPictureBytes = 64u << 20;
static constexpr unsigned kMaxSurfaces = 128u;

static bool IsHevcMain10(const GUID *g) { return g && IsEqualGUID(*g, kGuidHevcVldMain10); }
static bool IsHevc(const GUID *g) { return g && (IsEqualGUID(*g, kGuidHevcVldMain) || IsHevcMain10(g)); }
static bool IsMpeg12(const GUID *g) {
   return g && (IsEqualGUID(*g, kGuidMpeg2Vld) || IsEqualGUID(*g, kGuidMpeg2and1Vld) || IsEqualGUID(*g, kGuidMpeg1Vld));
}
static bool IsVp8(const GUID *g) { return g && IsEqualGUID(*g, kGuidVp8Vld); }
static bool IsVp9(const GUID *g) { return g && IsEqualGUID(*g, kGuidVp9Profile0); }
static bool IsMpeg4(const GUID *g) {
   return g && (IsEqualGUID(*g, kGuidMpeg4Simple) || IsEqualGUID(*g, kGuidMpeg4AdvSimpleNoGmc));
}
static bool IsVc1(const GUID *g) {
   return g && (IsEqualGUID(*g, kGuidVc1Vld) || IsEqualGUID(*g, kGuidVc1D2010));
}
static bool IsMjpeg(const GUID *g, sunxi_mjpeg_chroma *chroma = nullptr) {
   if (!g) return false;
   sunxi_mjpeg_chroma c;
   if (IsEqualGUID(*g, kGuidMjpeg420)) c = SUNXI_MJPEG_420;
   else if (IsEqualGUID(*g, kGuidMjpeg422)) c = SUNXI_MJPEG_422;
   else if (IsEqualGUID(*g, kGuidMjpeg444)) c = SUNXI_MJPEG_444;
   else return false;
   if (chroma) *chroma = c;
   return true;
}

static unsigned ListProfiles(GUID *out, unsigned maxCount) {
   unsigned n = 0;
   const GUID *list[kMaxProfiles];
   list[n++] = &kGuidH264VldNoFgt;
   if (sunxi_dxva_hevc_available()) {
      list[n++] = &kGuidHevcVldMain;
      list[n++] = &kGuidHevcVldMain10;
   }
   if (sunxi_dxva_mpeg12_available()) {
      list[n++] = &kGuidMpeg2Vld;
      list[n++] = &kGuidMpeg2and1Vld;
      list[n++] = &kGuidMpeg1Vld;
   }
   if (sunxi_dxva_vp8_available())
      list[n++] = &kGuidVp8Vld;
   if (sunxi_dxva_mjpeg_available()) {
      list[n++] = &kGuidMjpeg420;
      list[n++] = &kGuidMjpeg422;
      list[n++] = &kGuidMjpeg444;
   }
   if (sunxi_dxva_mpeg4_available()) {
      list[n++] = &kGuidMpeg4Simple;
      list[n++] = &kGuidMpeg4AdvSimpleNoGmc;
   }
   if (sunxi_dxva_vp9_available())
      list[n++] = &kGuidVp9Profile0;
   if (sunxi_dxva_vc1_available()) {
      list[n++] = &kGuidVc1D2010;
      list[n++] = &kGuidVc1Vld;
   }
   for (unsigned i = 0; out && i < n && i < maxCount; i++)
      out[i] = *list[i];
   return n;
}

static bool ProfileSupported(const GUID *g) {
   if (!g) return false;
   if (IsEqualGUID(*g, kGuidH264VldNoFgt)) return true;
   if (IsHevc(g)) return sunxi_dxva_hevc_available();
   if (IsMpeg12(g)) return sunxi_dxva_mpeg12_available();
   if (IsVp8(g)) return sunxi_dxva_vp8_available();
   if (IsMjpeg(g)) return sunxi_dxva_mjpeg_available();
   if (IsMpeg4(g)) return sunxi_dxva_mpeg4_available();
   if (IsVp9(g)) return sunxi_dxva_vp9_available();
   if (IsVc1(g)) return sunxi_dxva_vc1_available();
   return false;
}

static D3DDDIFORMAT OutputFormatFor(const GUID *g) {
   return IsHevcMain10(g) ? kFmtP010 : kFmtNV12;
}

static bool DecodeInputSupported(const GUID *g, const DXVADDI_VIDEODESC *desc) {
   if (!ProfileSupported(g) || !desc)
      return false;
   const D3DDDIFORMAT expected = OutputFormatFor(g);
   if (desc->Format != expected && desc->Format != D3DDDIFMT_UNKNOWN)
      return false;
   const UINT w = desc->SampleWidth;
   const UINT h = desc->SampleHeight;
   if (w == 0 || h == 0 || (w & 1u) || (h & 1u))
      return false;
   if (IsHevc(g) || IsVp9(g))
      return w <= 8192u && h <= 4352u;
   if (IsMpeg12(g) || IsVp8(g))
      return w <= 4080u && h <= 4080u;
   if (IsMjpeg(g))
      return w <= 16384u && h <= 16384u;
   if (IsMpeg4(g))
      return w <= 4064u && h <= 4080u;
   if (IsVc1(g))
      return w <= 2048u && h <= 2048u;
   return w <= 4096u && h <= 4096u && (uint64_t)w * h <= (uint64_t)4096u * 2304u;
}

static UINT ConfigBitstreamRawFor(const GUID *g) {
   return (IsHevc(g) || IsMpeg12(g) || IsVp8(g) || IsMjpeg(g) ||
           IsMpeg4(g) || IsVp9(g) || IsVc1(g)) ? 1u : 2u;
}

static HRESULT DxvaToHr(int r) {
   switch (r) {
   case SUNXI_DXVA_OK:          return S_OK;
   case SUNXI_DXVA_NO_MEMORY:   return E_OUTOFMEMORY;
   case SUNXI_DXVA_UNSUPPORTED: return E_INVALIDARG;
   case SUNXI_DXVA_NO_DEVICE:   return E_NOTIMPL;
   default:                     return E_FAIL;
   }
}

struct D3D9DecodeDevice {
   sunxi_dxva_h264   *h264;
   sunxi_dxva_hevc   *hevc;
   sunxi_dxva_mpeg12 *mpeg;
   sunxi_dxva_vp8    *vp8;
   sunxi_dxva_vp9    *vp9;
   sunxi_dxva_mjpeg  *mjpeg;
   sunxi_dxva_mpeg4  *mpeg4;
   sunxi_dxva_vc1    *vc1;

   UINT width;
   UINT height;
   bool in_frame;
   D3D9Resource *target_res;
   UINT          target_sub;

   bool have_pp;
   bool have_qm;
   bool have_ht;
   DXVA_PicParams_H264          pp_h264;
   DXVA_Qmatrix_H264            qm_h264;
   DXVA_PicParams_HEVC          pp_hevc;
   DXVA_Qmatrix_HEVC            qm_hevc;
   DXVA_PictureParameters       pp_mpeg;
   DXVA_QmatrixData             qm_mpeg;
   DXVA_PicParams_VP8           pp_vp8;
   DXVA_PicParams_VP9           pp_vp9;
   SUNXI_DXVA_PicParams_MPEG4_PART2 pp_mpeg4;
   SUNXI_DXVA_PicParams_MJPEG   pp_mjpeg;
   SUNXI_DXVA_QMatrix_MJPEG     qm_mjpeg;
   SUNXI_DXVA_HuffmanTable_MJPEG ht_mjpeg;

   DXVA_Slice_H264_Short *slices;
   unsigned               slice_count;
   unsigned               slice_cap;
   DXVA_SliceInfo        *mslices;
   unsigned               mslice_count;
   unsigned               mslice_cap;
   uint8_t               *bitstream;
   size_t                 bitstream_size;
   size_t                 bitstream_cap;

   sunxi_dxva_status      status;
};

static bool AppendSlices(D3D9DecodeDevice *d, const DXVA_Slice_H264_Short *s,
                         unsigned n, size_t bs_base) {
   if (d->slice_count + n > kMaxSlices)
      return false;
   if (d->slice_count + n > d->slice_cap) {
      unsigned cap = MAX2(d->slice_cap * 2u, MAX2(d->slice_count + n, 64u));
      void *p = realloc(d->slices, cap * sizeof(*d->slices));
      if (!p) return false;
      d->slices = static_cast<DXVA_Slice_H264_Short *>(p);
      d->slice_cap = cap;
   }
   for (unsigned i = 0; i < n; i++) {
      DXVA_Slice_H264_Short e = s[i];
      e.BSNALunitDataLocation += (UINT)bs_base;
      d->slices[d->slice_count++] = e;
   }
   return true;
}

static bool AppendBitstream(D3D9DecodeDevice *d, const uint8_t *src, size_t len) {
   if (len == 0)
      return true;
   if (len > kMaxPictureBytes || d->bitstream_size > kMaxPictureBytes - len)
      return false;
   if (d->bitstream_size + len > d->bitstream_cap) {
      size_t cap = MAX2(d->bitstream_cap * 2u, MAX2(d->bitstream_size + len, 65536u));
      void *p = realloc(d->bitstream, cap);
      if (!p) return false;
      d->bitstream = static_cast<uint8_t *>(p);
      d->bitstream_cap = cap;
   }
   memcpy(d->bitstream + d->bitstream_size, src, len);
   d->bitstream_size += len;
   return true;
}

static void RecordStatus(D3D9DecodeDevice *d, int r) {
   if (d->status.kind == SUNXI_DXVA_STATUS_NONE || !d->have_pp)
      return;
   sunxi_dxva_status_entry e;
   memset(&e, 0, sizeof(e));
   if (d->h264) {
      e.feedback = d->pp_h264.StatusReportFeedbackNumber;
      e.curr_pic = d->pp_h264.CurrPic.bPicEntry;
      e.field_pic = d->pp_h264.field_pic_flag;
   } else if (d->hevc) {
      e.feedback = d->pp_hevc.StatusReportFeedbackNumber;
      e.curr_pic = d->pp_hevc.CurrPic.bPicEntry;
   } else if (d->vp8) {
      e.feedback = d->pp_vp8.StatusReportFeedbackNumber;
      e.curr_pic = d->pp_vp8.CurrPic.bPicEntry;
   } else if (d->vp9) {
      e.feedback = d->pp_vp9.StatusReportFeedbackNumber;
      e.curr_pic = d->pp_vp9.CurrPic.bPicEntry;
   }
   e.status = sunxi_dxva_status_from_result(r);
   e.mbs_affected = (r == SUNXI_DXVA_OK) ? 0u : 0xFFFFu;
   sunxi_dxva_status_record(&d->status, &e);
}

} /* anonymous namespace */

HRESULT
D3D9VideoGetCaps(D3D9Adapter *adapter, CONST D3DDDIARG_GETCAPS *pData)
{
   (void)adapter;
   if (!pData)
      return E_INVALIDARG;

   switch (pData->Type) {
   case D3DDDICAPS_GETDECODEGUIDCOUNT: {
      if (!pData->pData || pData->DataSize < sizeof(UINT))
         return E_INVALIDARG;
      *static_cast<UINT *>(pData->pData) = ListProfiles(nullptr, 0);
      return S_OK;
   }
   case D3DDDICAPS_GETDECODEGUIDS: {
      const unsigned n = ListProfiles(nullptr, 0);
      if (!pData->pData || pData->DataSize < n * sizeof(GUID))
         return E_INVALIDARG;
      ListProfiles(static_cast<GUID *>(pData->pData), pData->DataSize / sizeof(GUID));
      return S_OK;
   }
   case D3DDDICAPS_GETDECODERTFORMATCOUNT: {
      const GUID *g = static_cast<const GUID *>(pData->pInfo);
      if (!pData->pData || pData->DataSize < sizeof(UINT))
         return E_INVALIDARG;
      *static_cast<UINT *>(pData->pData) = ProfileSupported(g) ? 1u : 0u;
      return S_OK;
   }
   case D3DDDICAPS_GETDECODERTFORMATS: {
      const GUID *g = static_cast<const GUID *>(pData->pInfo);
      if (!ProfileSupported(g))
         return E_INVALIDARG;
      if (!pData->pData || pData->DataSize < sizeof(D3DDDIFORMAT))
         return E_INVALIDARG;
      *static_cast<D3DDDIFORMAT *>(pData->pData) = OutputFormatFor(g);
      return S_OK;
   }
   case D3DDDICAPS_GETDECODECONFIGURATIONCOUNT: {
      const auto *in = static_cast<const DXVADDI_DECODEINPUT *>(pData->pInfo);
      if (!pData->pData || pData->DataSize < sizeof(UINT))
         return E_INVALIDARG;
      *static_cast<UINT *>(pData->pData) = (in && DecodeInputSupported(in->pGuid, &in->VideoDesc)) ? 1u : 0u;
      return S_OK;
   }
   case D3DDDICAPS_GETDECODECONFIGURATIONS: {
      const auto *in = static_cast<const DXVADDI_DECODEINPUT *>(pData->pInfo);
      if (!in || !DecodeInputSupported(in->pGuid, &in->VideoDesc))
         return E_INVALIDARG;
      if (!pData->pData || pData->DataSize < sizeof(DXVADDI_CONFIGPICTUREDECODE))
         return E_INVALIDARG;
      auto *cfg = static_cast<DXVADDI_CONFIGPICTUREDECODE *>(pData->pData);
      memset(cfg, 0, sizeof(*cfg));
      cfg->guidConfigBitstreamEncryption = kGuidNoEncrypt;
      cfg->guidConfigMBcontrolEncryption = kGuidNoEncrypt;
      cfg->guidConfigResidDiffEncryption = kGuidNoEncrypt;
      cfg->ConfigBitstreamRaw = ConfigBitstreamRawFor(in->pGuid);
      cfg->ConfigMinRenderTargetBuffCount = 4;
      return S_OK;
   }
   case D3DDDICAPS_GETDECODECOMPRESSEDBUFFERINFOCOUNT: {
      const auto *in = static_cast<const DXVADDI_DECODEINPUT *>(pData->pInfo);
      if (!pData->pData || pData->DataSize < sizeof(UINT))
         return E_INVALIDARG;
      if (!in || !DecodeInputSupported(in->pGuid, &in->VideoDesc)) {
         *static_cast<UINT *>(pData->pData) = 0u;
         return S_OK;
      }
      *static_cast<UINT *>(pData->pData) = IsMjpeg(in->pGuid) ? 5u : 4u;
      return S_OK;
   }
   case D3DDDICAPS_GETDECODECOMPRESSEDBUFFERINFO: {
      const auto *in = static_cast<const DXVADDI_DECODEINPUT *>(pData->pInfo);
      if (!in || !DecodeInputSupported(in->pGuid, &in->VideoDesc))
         return E_INVALIDARG;
      const GUID *g = in->pGuid;
      const UINT count = IsMjpeg(g) ? 5u : 4u;
      if (!pData->pData || pData->DataSize < count * sizeof(DXVADDI_DECODEBUFFERINFO))
         return E_INVALIDARG;
      auto *bi = static_cast<DXVADDI_DECODEBUFFERINFO *>(pData->pData);
      memset(bi, 0, count * sizeof(*bi));

      UINT ppSz = sizeof(DXVA_PicParams_H264);
      UINT qmSz = sizeof(DXVA_Qmatrix_H264);
      UINT slSz = kMaxSlices * sizeof(DXVA_Slice_H264_Short);
      if (IsHevc(g)) {
         ppSz = sizeof(DXVA_PicParams_HEVC);
         qmSz = sizeof(DXVA_Qmatrix_HEVC);
      } else if (IsMpeg12(g) || IsVc1(g)) {
         ppSz = sizeof(DXVA_PictureParameters);
         qmSz = sizeof(DXVA_QmatrixData);
         slSz = kMaxSlices * sizeof(DXVA_SliceInfo);
      } else if (IsVp8(g)) {
         ppSz = sizeof(DXVA_PicParams_VP8);
      } else if (IsVp9(g)) {
         ppSz = sizeof(DXVA_PicParams_VP9);
      } else if (IsMpeg4(g)) {
         ppSz = sizeof(SUNXI_DXVA_PicParams_MPEG4_PART2);
         qmSz = sizeof(DXVA_QmatrixData);
         slSz = kMaxSlices * sizeof(DXVA_SliceInfo);
      } else if (IsMjpeg(g)) {
         ppSz = sizeof(SUNXI_DXVA_PicParams_MJPEG);
         qmSz = sizeof(SUNXI_DXVA_QMatrix_MJPEG);
      }

      bi[0].CompressedBufferType = D3DDDIFMT_PICTUREPARAMSDATA;
      bi[0].CreationWidth        = ppSz;
      bi[0].CreationHeight       = 1;
      bi[0].CreationPool         = D3DDDIPOOL_LOCALVIDMEM;

      bi[1].CompressedBufferType = D3DDDIFMT_INVERSEQUANTIZATIONDATA;
      bi[1].CreationWidth        = qmSz;
      bi[1].CreationHeight       = 1;
      bi[1].CreationPool         = D3DDDIPOOL_LOCALVIDMEM;

      bi[2].CompressedBufferType = D3DDDIFMT_SLICECONTROLDATA;
      bi[2].CreationWidth        = slSz;
      bi[2].CreationHeight       = 1;
      bi[2].CreationPool         = D3DDDIPOOL_LOCALVIDMEM;

      bi[3].CompressedBufferType = D3DDDIFMT_BITSTREAMDATA;
      bi[3].CreationWidth        = kBitstreamBytes;
      bi[3].CreationHeight       = 1;
      bi[3].CreationPool         = D3DDDIPOOL_LOCALVIDMEM;

      if (count == 5u) {
         /* MJPEG Huffman tables: DXVA2_HuffmanTableBufferType (11) -> BASE+11 */
         bi[4].CompressedBufferType = static_cast<D3DDDIFORMAT>(D3DDDIFMT_DXVACOMPBUFFER_BASE + 11);
         bi[4].CreationWidth        = sizeof(SUNXI_DXVA_HuffmanTable_MJPEG);
         bi[4].CreationHeight       = 1;
         bi[4].CreationPool         = D3DDDIPOOL_LOCALVIDMEM;
      }
      return S_OK;
   }
   case D3DDDICAPS_GETVIDEOPROCESSORDEVICEGUIDCOUNT: {
      if (!pData->pData || pData->DataSize < sizeof(UINT))
         return E_INVALIDARG;
      *static_cast<UINT *>(pData->pData) = 2u;
      return S_OK;
   }
   case D3DDDICAPS_GETVIDEOPROCESSORDEVICEGUIDS: {
      if (!pData->pData || pData->DataSize < 2u * sizeof(GUID))
         return E_INVALIDARG;
      GUID *out = static_cast<GUID *>(pData->pData);
      out[0] = kGuidVpProgressive;
      out[1] = kGuidVpBob;
      return S_OK;
   }
   case D3DDDICAPS_GETVIDEOPROCESSORRTFORMATCOUNT: {
      const auto *in = static_cast<const DXVADDI_VIDEOPROCESSORINPUT *>(pData->pInfo);
      if (!pData->pData || pData->DataSize < sizeof(UINT))
         return E_INVALIDARG;
      *static_cast<UINT *>(pData->pData) = (in && IsVpGuid(in->pVideoProcGuid)) ? 2u : 0u;
      return S_OK;
   }
   case D3DDDICAPS_GETVIDEOPROCESSORRTFORMATS: {
      const auto *in = static_cast<const DXVADDI_VIDEOPROCESSORINPUT *>(pData->pInfo);
      if (!in || !IsVpGuid(in->pVideoProcGuid))
         return E_INVALIDARG;
      if (!pData->pData || pData->DataSize < 2u * sizeof(D3DDDIFORMAT))
         return E_INVALIDARG;
      auto *out = static_cast<D3DDDIFORMAT *>(pData->pData);
      out[0] = D3DDDIFMT_X8R8G8B8;
      out[1] = D3DDDIFMT_A8R8G8B8;
      return S_OK;
   }
   case D3DDDICAPS_GETVIDEOPROCESSORRTSUBSTREAMFORMATCOUNT: {
      const auto *in = static_cast<const DXVADDI_VIDEOPROCESSORINPUT *>(pData->pInfo);
      if (!pData->pData || pData->DataSize < sizeof(UINT))
         return E_INVALIDARG;
      *static_cast<UINT *>(pData->pData) = (in && IsVpGuid(in->pVideoProcGuid)) ? 2u : 0u;
      return S_OK;
   }
   case D3DDDICAPS_GETVIDEOPROCESSORRTSUBSTREAMFORMATS: {
      const auto *in = static_cast<const DXVADDI_VIDEOPROCESSORINPUT *>(pData->pInfo);
      if (!in || !IsVpGuid(in->pVideoProcGuid))
         return E_INVALIDARG;
      if (!pData->pData || pData->DataSize < 2u * sizeof(D3DDDIFORMAT))
         return E_INVALIDARG;
      auto *out = static_cast<D3DDDIFORMAT *>(pData->pData);
      out[0] = D3DDDIFMT_A8R8G8B8;
      out[1] = D3DDDIFMT_X8R8G8B8;
      return S_OK;
   }
   case D3DDDICAPS_GETVIDEOPROCESSORCAPS: {
      const auto *in = static_cast<const DXVADDI_VIDEOPROCESSORINPUT *>(pData->pInfo);
      if (!in || !IsVpGuid(in->pVideoProcGuid))
         return E_INVALIDARG;
      if (!pData->pData || pData->DataSize < sizeof(DXVADDI_VIDEOPROCESSORCAPS))
         return E_INVALIDARG;
      auto *caps = static_cast<DXVADDI_VIDEOPROCESSORCAPS *>(pData->pData);
      memset(caps, 0, sizeof(*caps));
      const bool isBob = IsEqualGUID(*in->pVideoProcGuid, kGuidVpBob);
      caps->InputPool = D3DDDIPOOL_LOCALVIDMEM;
      caps->NumForwardRefSamples = 0;
      caps->NumBackwardRefSamples = 0;
      caps->OutputFormat = IsVpRtFormat(in->RenderTargetFormat) ? in->RenderTargetFormat : D3DDDIFMT_X8R8G8B8;
      caps->DeinterlaceTechnology = isBob ? DXVADDI_DEINTERLACETECH_BOBVERTICALSTRETCH
                                          : DXVADDI_DEINTERLACETECH_UNKNOWN;
      caps->ProcAmpControlCaps = DXVADDI_PROCAMP_BRIGHTNESS |
                                 DXVADDI_PROCAMP_CONTRAST |
                                 DXVADDI_PROCAMP_HUE |
                                 DXVADDI_PROCAMP_SATURATION;
      caps->VideoProcessorOperations = DXVADDI_VIDEOPROCESS_YUV2RGB |
                                       DXVADDI_VIDEOPROCESS_STRETCHX |
                                       DXVADDI_VIDEOPROCESS_STRETCHY |
                                       DXVADDI_VIDEOPROCESS_ALPHABLEND |
                                       DXVADDI_VIDEOPROCESS_SUBRECTS |
                                       DXVADDI_VIDEOPROCESS_SUBSTREAMS |
                                       DXVADDI_VIDEOPROCESS_YUV2RGBEXTENDED |
                                       DXVADDI_VIDEOPROCESS_PLANARALPHA |
                                       DXVADDI_VIDEOPROCESS_LINEARSCALING;
      caps->NoiseFilterTechnology = DXVADDI_NOISEFILTERTECH_UNSUPPORTED;
      caps->DetailFilterTechnology = DXVADDI_DETAILFILTERTECH_UNSUPPORTED;
      return S_OK;
   }
   case D3DDDICAPS_GETPROCAMPRANGE: {
      const auto *in = static_cast<const DXVADDI_QUERYPROCAMPINPUT *>(pData->pInfo);
      if (!in || !IsVpGuid(in->pVideoProcGuid))
         return E_INVALIDARG;
      if (!pData->pData || pData->DataSize < sizeof(DXVADDI_VALUERANGE))
         return E_INVALIDARG;
      auto *r = static_cast<DXVADDI_VALUERANGE *>(pData->pData);
      switch (in->ProcAmpCap) {
      case DXVADDI_PROCAMP_BRIGHTNESS:
         r->MinValue = FloatToFixed32(-100.0f);
         r->MaxValue = FloatToFixed32(100.0f);
         r->DefaultValue = FloatToFixed32(0.0f);
         r->StepSize = FloatToFixed32(0.1f);
         return S_OK;
      case DXVADDI_PROCAMP_CONTRAST:
         r->MinValue = FloatToFixed32(0.0f);
         r->MaxValue = FloatToFixed32(10.0f);
         r->DefaultValue = FloatToFixed32(1.0f);
         r->StepSize = FloatToFixed32(0.01f);
         return S_OK;
      case DXVADDI_PROCAMP_HUE:
         r->MinValue = FloatToFixed32(-180.0f);
         r->MaxValue = FloatToFixed32(180.0f);
         r->DefaultValue = FloatToFixed32(0.0f);
         r->StepSize = FloatToFixed32(0.1f);
         return S_OK;
      case DXVADDI_PROCAMP_SATURATION:
         r->MinValue = FloatToFixed32(0.0f);
         r->MaxValue = FloatToFixed32(10.0f);
         r->DefaultValue = FloatToFixed32(1.0f);
         r->StepSize = FloatToFixed32(0.01f);
         return S_OK;
      default:
         return E_INVALIDARG;
      }
   }
   default:
      return S_FALSE;
   }
}

HRESULT APIENTRY
D3D9CreateDecodeDevice(HANDLE hDevice, D3DDDIARG_CREATEDECODEDEVICE *pData)
{
   (void)hDevice;
   if (!pData || !pData->pGuid || !pData->pConfig)
      return E_INVALIDARG;
   if (!DecodeInputSupported(pData->pGuid, &pData->VideoDesc))
      return E_INVALIDARG;

   const DXVADDI_CONFIGPICTUREDECODE *c = pData->pConfig;
   if (c->ConfigBitstreamRaw != ConfigBitstreamRawFor(pData->pGuid) ||
       !(IsEqualGUID(c->guidConfigBitstreamEncryption, kGuidNoEncrypt) ||
         IsEqualGUID(c->guidConfigBitstreamEncryption, kGuidNull)))
      return E_INVALIDARG;

   D3D9DecodeDevice *d = static_cast<D3D9DecodeDevice *>(calloc(1, sizeof(*d)));
   if (!d)
      return E_OUTOFMEMORY;

   const GUID *g = pData->pGuid;
   const UINT w = pData->VideoDesc.SampleWidth;
   const UINT h = pData->VideoDesc.SampleHeight;
   sunxi_mjpeg_chroma chroma = SUNXI_MJPEG_420;
   int r = SUNXI_DXVA_ERR;
   if (IsHevc(g))
      r = sunxi_dxva_hevc_create(w, h, IsHevcMain10(g), &d->hevc);
   else if (IsMpeg12(g))
      r = sunxi_dxva_mpeg12_create(w, h, IsEqualGUID(*g, kGuidMpeg1Vld), &d->mpeg);
   else if (IsVp8(g))
      r = sunxi_dxva_vp8_create(w, h, &d->vp8);
   else if (IsMjpeg(g, &chroma))
      r = sunxi_dxva_mjpeg_create(w, h, chroma, &d->mjpeg);
   else if (IsMpeg4(g))
      r = sunxi_dxva_mpeg4_create(w, h, &d->mpeg4);
   else if (IsVp9(g))
      r = sunxi_dxva_vp9_create(w, h, &d->vp9);
   else if (IsVc1(g))
      r = sunxi_dxva_vc1_create(w, h, &d->vc1);
   else
      r = sunxi_dxva_h264_create(w, h, &d->h264);

   if (r != SUNXI_DXVA_OK) {
      free(d);
      return DxvaToHr(r);
   }

   d->width = w;
   d->height = h;
   sunxi_dxva_status_init(&d->status,
      d->h264 ? SUNXI_DXVA_STATUS_H264 :
      d->hevc ? SUNXI_DXVA_STATUS_HEVC :
      (d->vp8 || d->vp9) ? SUNXI_DXVA_STATUS_VPX :
      SUNXI_DXVA_STATUS_NONE);

   pData->hDecode = d;
   return S_OK;
}

HRESULT APIENTRY
D3D9DestroyDecodeDevice(HANDLE hDevice, HANDLE hDecode)
{
   (void)hDevice;
   D3D9DecodeDevice *d = static_cast<D3D9DecodeDevice *>(hDecode);
   if (!d)
      return S_OK;
   if (d->h264)  sunxi_dxva_h264_destroy(d->h264);
   if (d->hevc)  sunxi_dxva_hevc_destroy(d->hevc);
   if (d->mpeg)  sunxi_dxva_mpeg12_destroy(d->mpeg);
   if (d->vp8)   sunxi_dxva_vp8_destroy(d->vp8);
   if (d->mjpeg) sunxi_dxva_mjpeg_destroy(d->mjpeg);
   if (d->mpeg4) sunxi_dxva_mpeg4_destroy(d->mpeg4);
   if (d->vp9)   sunxi_dxva_vp9_destroy(d->vp9);
   if (d->vc1)   sunxi_dxva_vc1_destroy(d->vc1);
   free(d->slices);
   free(d->mslices);
   free(d->bitstream);
   free(d);
   return S_OK;
}

HRESULT APIENTRY
D3D9SetDecodeRenderTarget(HANDLE hDevice, CONST D3DDDIARG_SETDECODERENDERTARGET *pData)
{
   (void)hDevice;
   if (!pData || !pData->hDecode)
      return E_INVALIDARG;
   D3D9DecodeDevice *d = static_cast<D3D9DecodeDevice *>(pData->hDecode);
   d->target_res = static_cast<D3D9Resource *>(pData->hRenderTarget);
   d->target_sub = pData->SubResourceIndex;
   return S_OK;
}

HRESULT APIENTRY
D3D9DecodeBeginFrame(HANDLE hDevice, D3DDDIARG_DECODEBEGINFRAME *pData)
{
   (void)hDevice;
   if (!pData || !pData->hDecode)
      return E_INVALIDARG;
   D3D9DecodeDevice *d = static_cast<D3D9DecodeDevice *>(pData->hDecode);
   d->in_frame = true;
   d->have_pp = false;
   d->have_qm = false;
   d->have_ht = false;
   d->slice_count = 0;
   d->mslice_count = 0;
   d->bitstream_size = 0;
   return S_OK;
}

HRESULT APIENTRY
D3D9DecodeExecute(HANDLE hDevice, CONST D3DDDIARG_DECODEEXECUTE *pData)
{
   (void)hDevice;
   if (!pData || !pData->hDecode)
      return E_INVALIDARG;
   D3D9DecodeDevice *d = static_cast<D3D9DecodeDevice *>(pData->hDecode);
   if (!d->in_frame)
      return E_INVALIDARG;
   if (pData->NumCompBuffers == 0)
      return S_OK;
   if (!pData->pCompressedBuffers)
      return E_INVALIDARG;

   const size_t bitstream_base = d->bitstream_size;

   for (UINT i = 0; i < pData->NumCompBuffers; i++) {
      const DXVADDI_DECODEBUFFERDESC &b = pData->pCompressedBuffers[i];
      if (b.DataSize == 0)
         continue;
      D3D9Resource *r = static_cast<D3D9Resource *>(b.hBuffer);
      if (!r || !r->is_decode_buf)
         return E_INVALIDARG;
      if ((size_t)b.DataOffset > r->cpu_shadow.size() ||
          (size_t)b.DataSize > r->cpu_shadow.size() - b.DataOffset)
         return E_INVALIDARG;
      const uint8_t *data = r->cpu_shadow.data() + b.DataOffset;

      const unsigned btype = static_cast<unsigned>(b.CompressedBufferType);
      if (btype == D3DDDIFMT_PICTUREPARAMSDATA) {
         void *pp = d->hevc ? (void *)&d->pp_hevc : (d->mpeg || d->vc1) ? (void *)&d->pp_mpeg
                  : d->vp8 ? (void *)&d->pp_vp8 : d->mjpeg ? (void *)&d->pp_mjpeg
                  : d->mpeg4 ? (void *)&d->pp_mpeg4 : d->vp9 ? (void *)&d->pp_vp9 : (void *)&d->pp_h264;
         const size_t ppBytes = d->hevc ? sizeof(d->pp_hevc) : (d->mpeg || d->vc1) ? sizeof(d->pp_mpeg)
                              : d->vp8 ? sizeof(d->pp_vp8) : d->mjpeg ? sizeof(d->pp_mjpeg)
                              : d->mpeg4 ? sizeof(d->pp_mpeg4) : d->vp9 ? sizeof(d->pp_vp9) : sizeof(d->pp_h264);
         if (b.DataSize < ppBytes)
            return E_INVALIDARG;
         memcpy(pp, data, ppBytes);
         d->have_pp = true;
      } else if (btype == D3DDDIFMT_INVERSEQUANTIZATIONDATA) {
         void *qm = d->hevc ? (void *)&d->qm_hevc : (d->mpeg || d->mpeg4) ? (void *)&d->qm_mpeg
                  : d->mjpeg ? (void *)&d->qm_mjpeg : (void *)&d->qm_h264;
         const size_t qmBytes = d->hevc ? sizeof(d->qm_hevc) : (d->mpeg || d->mpeg4) ? sizeof(d->qm_mpeg)
                              : d->mjpeg ? sizeof(d->qm_mjpeg) : sizeof(d->qm_h264);
         if (b.DataSize < qmBytes)
            return E_INVALIDARG;
         memcpy(qm, data, qmBytes);
         d->have_qm = true;
      } else if (btype == D3DDDIFMT_SLICECONTROLDATA) {
         if (d->mjpeg)
            continue;
         if (d->mpeg || d->mpeg4 || d->vc1) {
            const unsigned mcount = b.DataSize / sizeof(DXVA_SliceInfo);
            if (d->mslice_count + mcount > kMaxSlices)
               return E_INVALIDARG;
            if (d->mslice_count + mcount > d->mslice_cap) {
               unsigned cap = MAX2(d->mslice_cap * 2u, MAX2(d->mslice_count + mcount, 64u));
               void *p = realloc(d->mslices, cap * sizeof(*d->mslices));
               if (!p) return E_OUTOFMEMORY;
               d->mslices = static_cast<DXVA_SliceInfo *>(p);
               d->mslice_cap = cap;
            }
            for (unsigned j = 0; j < mcount; j++) {
               DXVA_SliceInfo s;
               memcpy(&s, data + (size_t)j * sizeof(s), sizeof(s));
               s.dwSliceDataLocation += (DWORD)bitstream_base;
               d->mslices[d->mslice_count++] = s;
            }
         } else {
            const unsigned count = b.DataSize / sizeof(DXVA_Slice_H264_Short);
            DXVA_Slice_H264_Short tmp[32];
            for (unsigned done = 0; done < count;) {
               unsigned n = MIN2(count - done, (unsigned)(sizeof(tmp) / sizeof(tmp[0])));
               memcpy(tmp, data + (size_t)done * sizeof(tmp[0]), n * sizeof(tmp[0]));
               if (!AppendSlices(d, tmp, n, bitstream_base))
                  return E_OUTOFMEMORY;
               done += n;
            }
         }
      } else if (btype == D3DDDIFMT_BITSTREAMDATA) {
         if (d->mjpeg && d->bitstream_size)
            return E_INVALIDARG;
         if (!AppendBitstream(d, data, b.DataSize))
            return E_OUTOFMEMORY;
      } else if (btype == (unsigned)(D3DDDIFMT_DXVACOMPBUFFER_BASE + 11)) {
         if (d->mjpeg) {
            if (b.DataSize < sizeof(d->ht_mjpeg))
               return E_INVALIDARG;
            memcpy(&d->ht_mjpeg, data, sizeof(d->ht_mjpeg));
            d->have_ht = true;
         }
      }
   }
   return S_OK;
}

HRESULT APIENTRY
D3D9DecodeEndFrame(HANDLE hDevice, D3DDDIARG_DECODEENDFRAME *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pData->hDecode)
      return E_INVALIDARG;
   D3D9DecodeDevice *d = static_cast<D3D9DecodeDevice *>(pData->hDecode);
   if (!d->in_frame)
      return S_OK;
   d->in_frame = false;

   D3D9Resource *res = d->target_res;
   int r = SUNXI_DXVA_ERR;
   if (!res || !res->is_nv12 || !res->res) {
      r = SUNXI_DXVA_ERR;
   } else if (!d->have_pp ||
              !(d->mjpeg ? 1u : (d->mpeg || d->mpeg4 || d->vc1) ? d->mslice_count : d->slice_count) ||
              !d->bitstream_size) {
      r = SUNXI_DXVA_ERR;
   } else {
      struct pipe_fence_handle *fence = nullptr;
      dev->pipe->flush(dev->pipe, &fence, 0);
      if (fence) {
         dev->pipe->screen->fence_finish(dev->pipe->screen, nullptr, fence, OS_TIMEOUT_INFINITE);
         dev->pipe->screen->fence_reference(dev->pipe->screen, &fence, nullptr);
      }

      sunxi_dxva_surface surfaces[kMaxSurfaces];
      const unsigned count = MIN2(res->nv12_slices, kMaxSurfaces);
      memset(surfaces, 0, sizeof(surfaces));
      for (unsigned k = 0; k < count; k++) {
         surfaces[k].resource = res->res;
         surfaces[k].slice = k;
      }
      sunxi_dxva_surface target;
      target.resource = res->res;
      target.slice = d->target_sub;

      if (d->vp9)
         r = sunxi_dxva_vp9_decode(d->vp9, surfaces, count, &d->pp_vp9,
                                   reinterpret_cast<const DXVA_Slice_VPx_Short *>(d->slices), d->slice_count,
                                   d->bitstream, d->bitstream_size);
      else if (d->vc1)
         r = sunxi_dxva_vc1_decode_dxva(d->vc1, surfaces, count, &d->pp_mpeg, d->mslices, d->mslice_count,
                                        d->bitstream, d->bitstream_size);
      else if (d->mpeg4)
         r = sunxi_dxva_mpeg4_decode_dxva(d->mpeg4, surfaces, count, &d->pp_mpeg4,
                                          d->have_qm ? &d->qm_mpeg : nullptr,
                                          d->mslices, d->mslice_count, d->bitstream, d->bitstream_size);
      else if (d->mjpeg)
         r = sunxi_dxva_mjpeg_decode(d->mjpeg, surfaces, count, d->target_sub, &d->pp_mjpeg,
                                     d->have_qm ? &d->qm_mjpeg : nullptr,
                                     d->have_ht ? &d->ht_mjpeg : nullptr,
                                     d->bitstream, d->bitstream_size);
      else if (d->mpeg)
         r = sunxi_dxva_mpeg12_decode(d->mpeg, &target, surfaces, count, &d->pp_mpeg,
                                      d->have_qm ? &d->qm_mpeg : nullptr, d->mslices, d->mslice_count,
                                      d->bitstream, d->bitstream_size);
      else if (d->vp8)
         r = sunxi_dxva_vp8_decode(d->vp8, &target, surfaces, count, &d->pp_vp8,
                                   reinterpret_cast<const DXVA_Slice_VPx_Short *>(d->slices), d->slice_count,
                                   d->bitstream, d->bitstream_size);
      else if (d->hevc)
         r = sunxi_dxva_hevc_decode(d->hevc, &target, surfaces, count, &d->pp_hevc,
                                    d->have_qm ? &d->qm_hevc : nullptr,
                                    reinterpret_cast<const DXVA_Slice_HEVC_Short *>(d->slices), d->slice_count,
                                    d->bitstream, d->bitstream_size);
      else if (d->h264)
         r = sunxi_dxva_h264_decode(d->h264, &target, surfaces, count, &d->pp_h264,
                                    d->have_qm ? &d->qm_h264 : nullptr, d->slices, d->slice_count,
                                    d->bitstream, d->bitstream_size);
   }

   RecordStatus(d, r);
   return (r == SUNXI_DXVA_NO_MEMORY) ? E_OUTOFMEMORY : S_OK;
}

HRESULT APIENTRY
D3D9DecodeExtensionExecute(HANDLE hDevice, CONST D3DDDIARG_DECODEEXTENSIONEXECUTE *pData)
{
   (void)hDevice;
   if (!pData || !pData->hDecode)
      return E_INVALIDARG;
   D3D9DecodeDevice *d = static_cast<D3D9DecodeDevice *>(pData->hDecode);
   if (pData->Function == SUNXI_DXVA_STATUS_REPORTING) {
      if (!pData->pPrivateOutput || !pData->pPrivateOutput->pData)
         return E_INVALIDARG;
      int n = sunxi_dxva_status_query(&d->status, pData->pPrivateOutput->pData,
                                      pData->pPrivateOutput->DataSize);
      return n >= 0 ? S_OK : E_NOTIMPL;
   }
   return E_NOTIMPL;
}

/* ========================================================================
 * DXVA2 Hardware Video Processor (PowerVR Gallium NV12/P010/RGB Blt)
 * ======================================================================== */

struct D3D9VideoGpu {
   void *vs;
   void *fs_nv12;
   void *fs_rgb;
   void *fs_fill;
   void *sampler;
   void *rast;
   void *dsa;
   void *blend_copy;
   void *blend_alpha;
   void *velems;
};

struct D3D9VideoProcessor {
   bool          is_bob;
   UINT          width;
   UINT          height;
   D3DDDIFORMAT  rt_format;
   bool          in_frame;
   D3D9Resource *target_res;
   UINT          target_sub;
};

namespace {

struct VpVertex {
   float pos[4];
   float tc[4];   /* (u, v, alpha_scale, alpha_bias) or (r, g, b, a) for fill */
   float m[3][4]; /* 3x4 color conversion matrix rows */
};

static void *VpMakeShader(struct pipe_context *pipe, struct ureg_program *ureg, mesa_shader_stage stage) {
   ureg_END(ureg);
   unsigned nr_tokens = 0;
   const struct tgsi_token *tokens = ureg_get_tokens(ureg, &nr_tokens);
   ureg_destroy(ureg);
   if (!tokens)
      return nullptr;
   nir_shader *nir = (nir_shader *)tgsi_to_nir(tokens, pipe->screen, false);
   ureg_free_tokens(tokens);
   if (!nir)
      return nullptr;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               tex->sampler_index = tex->texture_index;
            }
         }
      }
   }
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   struct pipe_shader_state st;
   memset(&st, 0, sizeof(st));
   st.type = PIPE_SHADER_IR_NIR;
   st.ir.nir = nir;
   return (stage == MESA_SHADER_VERTEX) ? pipe->create_vs_state(pipe, &st)
                                        : pipe->create_fs_state(pipe, &st);
}

static void VpSample2D(struct ureg_program *ureg, struct ureg_dst dst, struct ureg_src coord, unsigned unit) {
   struct ureg_src src[3];
   src[0] = coord;
   src[1] = ureg_DECL_sampler_view(ureg, unit, TGSI_TEXTURE_2D, TGSI_RETURN_TYPE_FLOAT,
                                   TGSI_RETURN_TYPE_FLOAT, TGSI_RETURN_TYPE_FLOAT,
                                   TGSI_RETURN_TYPE_FLOAT);
   src[2] = ureg_DECL_sampler(ureg, unit);
   ureg_insn(ureg, TGSI_OPCODE_SAMPLE, &dst, 1, src, 3, 0);
}

static void *VpMakeVs(struct pipe_context *pipe) {
   struct ureg_program *ureg = ureg_create(MESA_SHADER_VERTEX);
   if (!ureg) return nullptr;
   for (unsigned i = 0; i < 5; i++) {
      struct ureg_src in = ureg_DECL_vs_input(ureg, i);
      struct ureg_dst out = (i == 0) ? ureg_DECL_output(ureg, TGSI_SEMANTIC_POSITION, 0)
                                     : ureg_DECL_output(ureg, TGSI_SEMANTIC_GENERIC, i - 1);
      ureg_MOV(ureg, out, in);
   }
   return VpMakeShader(pipe, ureg, MESA_SHADER_VERTEX);
}

static void *VpMakeFs(struct pipe_context *pipe, bool nv12) {
   struct ureg_program *ureg = ureg_create(MESA_SHADER_FRAGMENT);
   if (!ureg) return nullptr;
   struct ureg_src tc = ureg_DECL_fs_input(ureg, TGSI_SEMANTIC_GENERIC, 0, TGSI_INTERPOLATE_PERSPECTIVE);
   struct ureg_src m[3];
   for (unsigned i = 0; i < 3; i++)
      m[i] = ureg_DECL_fs_input(ureg, TGSI_SEMANTIC_GENERIC, 1 + i, TGSI_INTERPOLATE_CONSTANT);
   struct ureg_dst out = ureg_DECL_output(ureg, TGSI_SEMANTIC_COLOR, 0);
   struct ureg_dst t0 = ureg_DECL_temporary(ureg);
   struct ureg_dst t1 = ureg_DECL_temporary(ureg);
   struct ureg_dst v = ureg_DECL_temporary(ureg);

   VpSample2D(ureg, t0, tc, 0);
   if (nv12) {
      VpSample2D(ureg, t1, tc, 1);
      ureg_MOV(ureg, ureg_writemask(v, TGSI_WRITEMASK_X), ureg_scalar(ureg_src(t0), TGSI_SWIZZLE_X));
      ureg_MOV(ureg, ureg_writemask(v, TGSI_WRITEMASK_YZ),
               ureg_swizzle(ureg_src(t1), TGSI_SWIZZLE_X, TGSI_SWIZZLE_X, TGSI_SWIZZLE_Y, TGSI_SWIZZLE_Y));
   } else {
      ureg_MOV(ureg, ureg_writemask(v, TGSI_WRITEMASK_XYZ), ureg_src(t0));
   }
   ureg_MOV(ureg, ureg_writemask(v, TGSI_WRITEMASK_W), ureg_imm1f(ureg, 1.0f));
   for (unsigned i = 0; i < 3; i++)
      ureg_DP4(ureg, ureg_saturate(ureg_writemask(out, TGSI_WRITEMASK_X << i)), ureg_src(v), m[i]);
   ureg_MAD(ureg, ureg_saturate(ureg_writemask(out, TGSI_WRITEMASK_W)),
            ureg_scalar(ureg_src(t0), TGSI_SWIZZLE_W), ureg_scalar(tc, TGSI_SWIZZLE_Z),
            ureg_scalar(tc, TGSI_SWIZZLE_W));
   return VpMakeShader(pipe, ureg, MESA_SHADER_FRAGMENT);
}

static void *VpMakeFillFs(struct pipe_context *pipe) {
   struct ureg_program *ureg = ureg_create(MESA_SHADER_FRAGMENT);
   if (!ureg) return nullptr;
   struct ureg_src col = ureg_DECL_fs_input(ureg, TGSI_SEMANTIC_GENERIC, 0, TGSI_INTERPOLATE_CONSTANT);
   struct ureg_dst out = ureg_DECL_output(ureg, TGSI_SEMANTIC_COLOR, 0);
   ureg_MOV(ureg, ureg_saturate(out), col);
   return VpMakeShader(pipe, ureg, MESA_SHADER_FRAGMENT);
}

static D3D9VideoGpu *VpEnsureGpu(D3D9Device *dev) {
   if (dev->vp_gpu)
      return dev->vp_gpu;
   struct pipe_context *pipe = dev->pipe;
   if (!pipe)
      return nullptr;
   D3D9VideoGpu *g = static_cast<D3D9VideoGpu *>(calloc(1, sizeof(*g)));
   if (!g)
      return nullptr;
   dev->vp_gpu = g;

   g->vs      = VpMakeVs(pipe);
   g->fs_nv12 = VpMakeFs(pipe, true);
   g->fs_rgb  = VpMakeFs(pipe, false);
   g->fs_fill = VpMakeFillFs(pipe);

   struct pipe_sampler_state smp;
   memset(&smp, 0, sizeof(smp));
   smp.wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   smp.wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   smp.wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   smp.min_img_filter = PIPE_TEX_FILTER_LINEAR;
   smp.mag_img_filter = PIPE_TEX_FILTER_LINEAR;
   smp.min_mip_filter = PIPE_TEX_MIPFILTER_NONE;
   g->sampler = pipe->create_sampler_state(pipe, &smp);

   struct pipe_rasterizer_state rast;
   memset(&rast, 0, sizeof(rast));
   rast.flatshade_first = 1;
   rast.cull_face = PIPE_FACE_NONE;
   rast.fill_front = PIPE_POLYGON_MODE_FILL;
   rast.fill_back = PIPE_POLYGON_MODE_FILL;
   rast.half_pixel_center = 1;
   rast.clip_halfz = 1;
   rast.depth_clip_near = 1;
   rast.depth_clip_far = 1;
   rast.point_size = 1.0f;
   rast.line_width = 1.0f;
   g->rast = pipe->create_rasterizer_state(pipe, &rast);

   struct pipe_depth_stencil_alpha_state dsa;
   memset(&dsa, 0, sizeof(dsa));
   g->dsa = pipe->create_depth_stencil_alpha_state(pipe, &dsa);

   struct pipe_blend_state bcopy;
   memset(&bcopy, 0, sizeof(bcopy));
   bcopy.rt[0].colormask = PIPE_MASK_RGBA;
   g->blend_copy = pipe->create_blend_state(pipe, &bcopy);

   struct pipe_blend_state balpha;
   memset(&balpha, 0, sizeof(balpha));
   balpha.rt[0].blend_enable = 1;
   balpha.rt[0].rgb_func = PIPE_BLEND_ADD;
   balpha.rt[0].rgb_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
   balpha.rt[0].rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   balpha.rt[0].alpha_func = PIPE_BLEND_ADD;
   balpha.rt[0].alpha_src_factor = PIPE_BLENDFACTOR_ONE;
   balpha.rt[0].alpha_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   balpha.rt[0].colormask = PIPE_MASK_RGBA;
   g->blend_alpha = pipe->create_blend_state(pipe, &balpha);

   struct pipe_vertex_element ve[5];
   memset(ve, 0, sizeof(ve));
   for (unsigned i = 0; i < 5; i++) {
      ve[i].src_offset = i * 16u;
      ve[i].src_stride = sizeof(VpVertex);
      ve[i].src_format = PIPE_FORMAT_R32G32B32A32_FLOAT;
      ve[i].vertex_buffer_index = 0;
   }
   g->velems = pipe->create_vertex_elements_state(pipe, 5, ve);

   if (!g->vs || !g->fs_nv12 || !g->fs_rgb || !g->fs_fill ||
       !g->sampler || !g->rast || !g->dsa || !g->blend_copy || !g->blend_alpha || !g->velems) {
      D3D9VideoDestroyDevice(dev);
      return nullptr;
   }
   return g;
}

static void BuildYuvToRgbMatrix(DXVADDI_EXTENDEDFORMAT fmt, UINT srcHeight,
                                const DXVADDI_PROCAMPVALUES *pa, float m[3][4]) {
   const bool bt709 = (fmt.VideoTransferMatrix == DXVADDI_VideoTransferMatrix_BT709) ||
                      (fmt.VideoTransferMatrix == DXVADDI_VideoTransferMatrix_Unknown && srcHeight >= 720u);
   const bool full = (fmt.NominalRange == DXVADDI_NominalRange_0_255);

   const float yScale = full ? 1.0f : (255.0f / 219.0f);
   const float yOff   = full ? 0.0f : (16.0f / 255.0f);
   const float cScale = full ? 1.0f : (255.0f / 224.0f);
   const float cOff   = 128.0f / 255.0f;

   /* ITU-R BT.709 (Kr=0.2126, Kb=0.0722) or BT.601 (Kr=0.299, Kb=0.114) */
   const float kr = bt709 ? 0.2126f : 0.2990f;
   const float kb = bt709 ? 0.0722f : 0.1140f;
   const float kg = 1.0f - kr - kb;

   const float r_v = 2.0f * (1.0f - kr);
   const float b_u = 2.0f * (1.0f - kb);
   const float g_u = -2.0f * kb * (1.0f - kb) / kg;
   const float g_v = -2.0f * kr * (1.0f - kr) / kg;

   float bri = 0.0f, con = 1.0f, hue = 0.0f, sat = 1.0f;
   if (pa) {
      bri = Fixed32ToFloat(pa->Brightness) / 255.0f;
      con = Fixed32ToFloat(pa->Contrast);
      hue = Fixed32ToFloat(pa->Hue) * (3.14159265f / 180.0f);
      sat = Fixed32ToFloat(pa->Saturation);
      if (con == 0.0f && sat == 0.0f && bri == 0.0f && hue == 0.0f) {
         /* Uninitialized ProcAmpValues (all zeros): treat as identity. */
         con = 1.0f;
         sat = 1.0f;
      }
   }

   const float cs = cosf(hue) * sat * cScale;
   const float sn = sinf(hue) * sat * cScale;
   const float ys = con * yScale;
   const float yb = bri - ys * yOff;

   /* Combine rotation (U', V') = (cs*U - sn*V, sn*U + cs*V) with YUV->RGB. */
   const float m01 = r_v * sn;
   const float m02 = r_v * cs;
   const float m11 = g_u * cs + g_v * sn;
   const float m12 = -g_u * sn + g_v * cs;
   const float m21 = b_u * cs;
   const float m22 = -b_u * sn;

   m[0][0] = ys;  m[0][1] = m01; m[0][2] = m02; m[0][3] = yb - (m01 + m02) * cOff;
   m[1][0] = ys;  m[1][1] = m11; m[1][2] = m12; m[1][3] = yb - (m11 + m12) * cOff;
   m[2][0] = ys;  m[2][1] = m21; m[2][2] = m22; m[2][3] = yb - (m21 + m22) * cOff;
}

static void BuildIdentityMatrix(float m[3][4]) {
   memset(m, 0, 12 * sizeof(float));
   m[0][0] = 1.0f;
   m[1][1] = 1.0f;
   m[2][2] = 1.0f;
}

static void Ayuv16ToRgba(DXVADDI_AYUVSAMPLE16 bg, float rgba[4]) {
   /* DXVA2 AYUV16 stores 16-bit normalized channels (0..65535); BT.601 studio. */
   const float y = (float)bg.Y / 65535.0f;
   const float u = (float)bg.Cb / 65535.0f;
   const float v = (float)bg.Cr / 65535.0f;
   const float a = (float)bg.Alpha / 65535.0f;
   DXVADDI_EXTENDEDFORMAT fmt = {};
   fmt.VideoTransferMatrix = DXVADDI_VideoTransferMatrix_BT601;
   fmt.NominalRange = DXVADDI_NominalRange_16_235;
   float m[3][4];
   BuildYuvToRgbMatrix(fmt, 480u, nullptr, m);
   for (int i = 0; i < 3; i++)
      rgba[i] = CLAMP(m[i][0] * y + m[i][1] * u + m[i][2] * v + m[i][3], 0.0f, 1.0f);
   rgba[3] = CLAMP(a, 0.0f, 1.0f);
}

static void DrawVpQuad(D3D9Device *dev, const VpVertex verts[4]) {
   struct pipe_resource *vbuf = nullptr;
   unsigned voff = 0;
   u_upload_data_ref(dev->uploader, 0, 4 * sizeof(VpVertex), 16, verts, &voff, &vbuf);
   u_upload_unmap(dev->uploader);
   if (!vbuf)
      return;

   struct pipe_vertex_buffer vb;
   memset(&vb, 0, sizeof(vb));
   vb.buffer_offset = voff;
   vb.buffer.resource = vbuf;
   dev->pipe->set_vertex_buffers(dev->pipe, 1, &vb);

   struct pipe_draw_info info;
   memset(&info, 0, sizeof(info));
   info.mode = MESA_PRIM_TRIANGLE_STRIP;
   info.instance_count = 1;
   struct pipe_draw_start_count_bias draw = { 0, 4, 0 };
   dev->pipe->draw_vbo(dev->pipe, &info, 0, nullptr, &draw, 1);

   dev->pipe->set_vertex_buffers(dev->pipe, 0, nullptr);
   pipe_resource_reference(&vbuf, nullptr);
}

static void FillQuadVerts(VpVertex v[4], const RECT &dst, UINT rtW, UINT rtH,
                          float u0, float v0, float u1, float v1,
                          float aScale, float aBias, const float m[3][4]) {
   const float x0 = (2.0f * (float)dst.left / (float)rtW) - 1.0f;
   const float x1 = (2.0f * (float)dst.right / (float)rtW) - 1.0f;
   const float y0 = 1.0f - (2.0f * (float)dst.top / (float)rtH);
   const float y1 = 1.0f - (2.0f * (float)dst.bottom / (float)rtH);

   const float xs[4] = { x0, x1, x0, x1 };
   const float ys[4] = { y0, y0, y1, y1 };
   const float us[4] = { u0, u1, u0, u1 };
   const float vs[4] = { v0, v0, v1, v1 };
   for (int i = 0; i < 4; i++) {
      v[i].pos[0] = xs[i]; v[i].pos[1] = ys[i]; v[i].pos[2] = 0.0f; v[i].pos[3] = 1.0f;
      v[i].tc[0]  = us[i]; v[i].tc[1]  = vs[i]; v[i].tc[2]  = aScale; v[i].tc[3] = aBias;
      memcpy(v[i].m, m, sizeof(v[i].m));
   }
}

} /* anonymous namespace */

void
D3D9VideoDestroyDevice(D3D9Device *dev)
{
   if (!dev || !dev->vp_gpu)
      return;
   D3D9VideoGpu *g = dev->vp_gpu;
   struct pipe_context *pipe = dev->pipe;
   if (pipe) {
      if (g->vs)          pipe->delete_vs_state(pipe, g->vs);
      if (g->fs_nv12)     pipe->delete_fs_state(pipe, g->fs_nv12);
      if (g->fs_rgb)      pipe->delete_fs_state(pipe, g->fs_rgb);
      if (g->fs_fill)     pipe->delete_fs_state(pipe, g->fs_fill);
      if (g->sampler)     pipe->delete_sampler_state(pipe, g->sampler);
      if (g->rast)        pipe->delete_rasterizer_state(pipe, g->rast);
      if (g->dsa)         pipe->delete_depth_stencil_alpha_state(pipe, g->dsa);
      if (g->blend_copy)  pipe->delete_blend_state(pipe, g->blend_copy);
      if (g->blend_alpha) pipe->delete_blend_state(pipe, g->blend_alpha);
      if (g->velems)      pipe->delete_vertex_elements_state(pipe, g->velems);
   }
   free(g);
   dev->vp_gpu = nullptr;
}

HRESULT APIENTRY
D3D9CreateVideoProcessDevice(HANDLE hDevice, D3DDDIARG_CREATEVIDEOPROCESSDEVICE *pData)
{
   (void)hDevice;
   if (!pData || !IsVpGuid(pData->pVideoProcGuid))
      return E_INVALIDARG;
   if (pData->RenderTargetFormat != D3DDDIFMT_UNKNOWN && !IsVpRtFormat(pData->RenderTargetFormat))
      return E_INVALIDARG;
   D3D9VideoProcessor *vp = static_cast<D3D9VideoProcessor *>(calloc(1, sizeof(*vp)));
   if (!vp)
      return E_OUTOFMEMORY;
   vp->is_bob = IsEqualGUID(*pData->pVideoProcGuid, kGuidVpBob);
   vp->width = pData->VideoDesc.SampleWidth;
   vp->height = pData->VideoDesc.SampleHeight;
   vp->rt_format = pData->RenderTargetFormat;
   pData->hVideoProcess = vp;
   return S_OK;
}

HRESULT APIENTRY
D3D9DestroyVideoProcessDevice(HANDLE hDevice, HANDLE hVideoProcess)
{
   (void)hDevice;
   free(static_cast<D3D9VideoProcessor *>(hVideoProcess));
   return S_OK;
}

HRESULT APIENTRY
D3D9SetVideoProcessRenderTarget(HANDLE hDevice, CONST D3DDDIARG_SETVIDEOPROCESSRENDERTARGET *pData)
{
   (void)hDevice;
   if (!pData || !pData->hVideoProcess)
      return E_INVALIDARG;
   D3D9VideoProcessor *vp = static_cast<D3D9VideoProcessor *>(pData->hVideoProcess);
   vp->target_res = static_cast<D3D9Resource *>(pData->hRenderTarget);
   vp->target_sub = pData->SubResourceIndex;
   return S_OK;
}

HRESULT APIENTRY
D3D9VideoProcessBeginFrame(HANDLE hDevice, HANDLE hVideoProcess)
{
   (void)hDevice;
   if (!hVideoProcess)
      return E_INVALIDARG;
   static_cast<D3D9VideoProcessor *>(hVideoProcess)->in_frame = true;
   return S_OK;
}

HRESULT APIENTRY
D3D9VideoProcessEndFrame(HANDLE hDevice, D3DDDIARG_VIDEOPROCESSENDFRAME *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !pData || !pData->hVideoProcess)
      return E_INVALIDARG;
   static_cast<D3D9VideoProcessor *>(pData->hVideoProcess)->in_frame = false;
   if (dev->pipe)
      dev->pipe->flush(dev->pipe, nullptr, 0);
   return S_OK;
}

HRESULT APIENTRY
D3D9VideoProcessBlt(HANDLE hDevice, CONST D3DDDIARG_VIDEOPROCESSBLT *pData)
{
   D3D9Device *dev = static_cast<D3D9Device *>(hDevice);
   if (!dev || !dev->pipe || !pData || !pData->hVideoProcess)
      return E_INVALIDARG;
   D3D9VideoProcessor *vp = static_cast<D3D9VideoProcessor *>(pData->hVideoProcess);
   D3D9Resource *rt = vp->target_res;
   if (!rt || !rt->res || rt->is_buffer)
      return E_INVALIDARG;

   D3D9VideoGpu *g = VpEnsureGpu(dev);
   if (!g)
      return E_OUTOFMEMORY;

   struct pipe_context *pipe = dev->pipe;
   const UINT rtW = MAX2(rt->width, 1u);
   const UINT rtH = MAX2(rt->height, 1u);

   struct pipe_surface cbuf;
   memset(&cbuf, 0, sizeof(cbuf));
   pipe_resource_reference(&cbuf.texture, rt->res);
   cbuf.format = rt->res->format;
   cbuf.level = 0;
   cbuf.first_layer = 0;
   cbuf.last_layer = 0;

   struct pipe_framebuffer_state fb;
   memset(&fb, 0, sizeof(fb));
   fb.width = rtW;
   fb.height = rtH;
   fb.layers = 1;
   fb.nr_cbufs = 1;
   fb.cbufs[0] = cbuf;
   pipe->set_framebuffer_state(pipe, &fb);
   pipe_resource_reference(&cbuf.texture, nullptr);

   struct pipe_viewport_state vport;
   memset(&vport, 0, sizeof(vport));
   vport.scale[0] = 0.5f * (float)rtW;
   vport.scale[1] = -0.5f * (float)rtH;
   vport.scale[2] = 1.0f;
   vport.translate[0] = 0.5f * (float)rtW;
   vport.translate[1] = 0.5f * (float)rtH;
   vport.translate[2] = 0.0f;
   vport.swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
   vport.swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
   vport.swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
   vport.swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
   pipe->set_viewport_states(pipe, 0, 1, &vport);

   pipe->set_sample_mask(pipe, ~0u);
   pipe->bind_rasterizer_state(pipe, g->rast);
   pipe->bind_depth_stencil_alpha_state(pipe, g->dsa);
   pipe->bind_vertex_elements_state(pipe, g->velems);
   pipe->bind_vs_state(pipe, g->vs);
   if (pipe->bind_gs_state)
      pipe->bind_gs_state(pipe, nullptr);

   RECT targetRect = pData->TargetRect;
   if (targetRect.right <= targetRect.left || targetRect.bottom <= targetRect.top) {
      targetRect.left = 0; targetRect.top = 0;
      targetRect.right = (LONG)rtW; targetRect.bottom = (LONG)rtH;
   }

   /* Step 1: Fill TargetRect with BackgroundColor (AYUV16 -> RGBA). */
   {
      float bgRgba[4];
      Ayuv16ToRgba(pData->BackgroundColor, bgRgba);
      float id[3][4];
      BuildIdentityMatrix(id);
      VpVertex v[4];
      FillQuadVerts(v, targetRect, rtW, rtH, bgRgba[0], bgRgba[1], bgRgba[0], bgRgba[1],
                    bgRgba[2], bgRgba[3], id);
      pipe->bind_blend_state(pipe, g->blend_copy);
      pipe->bind_fs_state(pipe, g->fs_fill);
      DrawVpQuad(dev, v);
   }

   /* Step 2: Blit each source sample (main video NV12/P010/RGB + optional substreams). */
   void *samplers[2] = { g->sampler, g->sampler };
   pipe->bind_sampler_states(pipe, MESA_SHADER_FRAGMENT, 0, 2, samplers);

   for (UINT i = 0; i < pData->NumSrcSurfaces && pData->pSrcSurfaces; i++) {
      const DXVADDI_VIDEOSAMPLE &s = pData->pSrcSurfaces[i];
      D3D9Resource *src = static_cast<D3D9Resource *>(s.SrcResource);
      if (!src || !src->res || src->is_buffer)
         continue;

      const UINT srcW = MAX2(src->width, 1u);
      const UINT srcH = MAX2(src->is_nv12 ? src->nv12_height : src->height, 1u);
      RECT sr = s.SrcRect;
      if (sr.right <= sr.left || sr.bottom <= sr.top) {
         sr.left = 0; sr.top = 0; sr.right = (LONG)srcW; sr.bottom = (LONG)srcH;
      }
      RECT dr = s.DstRect;
      if (dr.right <= dr.left || dr.bottom <= dr.top)
         dr = targetRect;

      const float u0 = (float)sr.left / (float)srcW;
      const float v0 = (float)sr.top / (float)srcH;
      const float u1 = (float)sr.right / (float)srcW;
      const float v1 = (float)sr.bottom / (float)srcH;

      float planarAlpha = Fixed32ToFloat(s.PlanarAlpha);
      if (planarAlpha <= 0.0f && s.PlanarAlpha.ll == 0)
         planarAlpha = 1.0f;
      planarAlpha = CLAMP(planarAlpha, 0.0f, 1.0f);

      const bool isSub = (s.SampleFormat.SampleFormat == DXVADDI_SampleSubStream) || (i > 0);
      const bool useBlend = isSub || (planarAlpha < 0.999f);

      struct pipe_resource *planeRes[2] = { nullptr, nullptr };
      struct pipe_sampler_view *views[2] = { nullptr, nullptr };
      unsigned numViews = 0;
      float m[3][4];

      if (src->is_nv12) {
         uint32_t handle = 0;
         uint64_t boSize = 0;
         unsigned stride = 0;
         if (!pvr_native_resource_bo_info(src->res, &handle, &boSize, &stride) || !stride)
            continue;
         const UINT slice = MIN2(s.SrcSubResourceIndex, src->nv12_slices > 0 ? src->nv12_slices - 1u : 0u);
         const size_t sliceOff = (size_t)stride * (srcH * 3u / 2u) * slice;
         const size_t uvOff = sliceOff + (size_t)stride * srcH;
         const unsigned yFmt  = (src->nv12_bpc == 2u) ? PIPE_FORMAT_R16_UNORM : PIPE_FORMAT_R8_UNORM;
         const unsigned uvFmt = (src->nv12_bpc == 2u) ? PIPE_FORMAT_R16G16_UNORM : PIPE_FORMAT_R8G8_UNORM;

         /* Bob deinterlacing: sample single field (stride*2, half rows) when interlaced. */
         const bool fieldTop = vp->is_bob &&
            (s.SampleFormat.SampleFormat == DXVADDI_SampleFieldSingleEven ||
             s.SampleFormat.SampleFormat == DXVADDI_SampleFieldInterleavedEvenFirst);
         const bool fieldBot = vp->is_bob &&
            (s.SampleFormat.SampleFormat == DXVADDI_SampleFieldSingleOdd ||
             s.SampleFormat.SampleFormat == DXVADDI_SampleFieldInterleavedOddFirst);
         if ((fieldTop || fieldBot) && srcH >= 4u) {
            const size_t yFieldOff  = sliceOff + (fieldBot ? stride : 0u);
            const size_t uvFieldOff = uvOff    + (fieldBot ? stride : 0u);
            const unsigned yRows  = (unsigned)MIN2((uint64_t)(srcH / 2u),
                                                   yFieldOff < boSize ? (boSize - yFieldOff) / (2u * stride) : 0u);
            const unsigned uvRows = (unsigned)MIN2((uint64_t)(srcH / 4u),
                                                   uvFieldOff < boSize ? (boSize - uvFieldOff) / (2u * stride) : 0u);
            if (yRows && uvRows) {
               planeRes[0] = pvr_native_resource_alias(src->res, yFieldOff, yFmt, srcW, yRows, stride * 2u);
               planeRes[1] = pvr_native_resource_alias(src->res, uvFieldOff, uvFmt, srcW / 2u, uvRows, stride * 2u);
            }
         }
         if (!planeRes[0] || !planeRes[1]) {
            pipe_resource_reference(&planeRes[0], nullptr);
            pipe_resource_reference(&planeRes[1], nullptr);
            planeRes[0] = pvr_native_resource_alias(src->res, sliceOff, yFmt, srcW, srcH, stride);
            planeRes[1] = pvr_native_resource_alias(src->res, uvOff, uvFmt, srcW / 2u, srcH / 2u, stride);
         }
         if (!planeRes[0] || !planeRes[1]) {
            pipe_resource_reference(&planeRes[0], nullptr);
            pipe_resource_reference(&planeRes[1], nullptr);
            continue;
         }
         for (unsigned p = 0; p < 2; p++) {
            struct pipe_sampler_view sv;
            u_sampler_view_default_template(&sv, planeRes[p], planeRes[p]->format);
            views[p] = pipe->create_sampler_view(pipe, planeRes[p], &sv);
         }
         if (!views[0] || !views[1]) {
            pipe_sampler_view_reference(&views[0], nullptr);
            pipe_sampler_view_reference(&views[1], nullptr);
            pipe_resource_reference(&planeRes[0], nullptr);
            pipe_resource_reference(&planeRes[1], nullptr);
            continue;
         }
         numViews = 2;
         BuildYuvToRgbMatrix(s.SampleFormat, srcH, &pData->ProcAmpValues, m);
         pipe->bind_fs_state(pipe, g->fs_nv12);
      } else {
         struct pipe_sampler_view sv;
         u_sampler_view_default_template(&sv, src->res, src->res->format);
         sv.target = PIPE_TEXTURE_2D;
         views[0] = pipe->create_sampler_view(pipe, src->res, &sv);
         if (!views[0])
            continue;
         numViews = 1;
         BuildIdentityMatrix(m);
         pipe->bind_fs_state(pipe, g->fs_rgb);
      }

      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, numViews, 0, views);
      pipe->bind_blend_state(pipe, useBlend ? g->blend_alpha : g->blend_copy);

      VpVertex v[4];
      const float aScale = src->is_nv12 ? 0.0f : planarAlpha;
      const float aBias  = src->is_nv12 ? planarAlpha : 0.0f;
      FillQuadVerts(v, dr, rtW, rtH, u0, v0, u1, v1, aScale, aBias, m);
      DrawVpQuad(dev, v);

      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 0, numViews, nullptr);
      for (unsigned p = 0; p < numViews; p++)
         pipe_sampler_view_reference(&views[p], nullptr);
      pipe_resource_reference(&planeRes[0], nullptr);
      pipe_resource_reference(&planeRes[1], nullptr);
   }

   pipe->bind_sampler_states(pipe, MESA_SHADER_FRAGMENT, 0, 0, nullptr);

   /* Invalidate D3D9Device cached pipeline state so any subsequent 3D draw rebinds cleanly. */
   dev->fb_dirty = true;
   dev->blend_dirty = true;
   dev->dsa_dirty = true;
   dev->rast_dirty = true;
   dev->vp_dirty = true;
   dev->scissor_dirty = true;
   dev->samplers_dirty = true;
   dev->textures_dirty = true;

   return S_OK;
}
