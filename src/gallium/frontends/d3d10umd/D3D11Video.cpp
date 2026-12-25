/* SPDX-License-Identifier: MIT */

/*
 * D3D11Video.cpp --
 *    The D3D11.1 video DDI (D3D11_1DDI_VIDEODEVICEFUNCS, handed out by
 *    D3D11_1RetrieveSubObject in D3D11Device.cpp): a DXVA H.264 decoder on
 *    the Allwinner A733 video engine and a video processor drawn with the
 *    GPU.
 *
 * Decoder: one profile, H.264 VLD without film grain (DXVA2_ModeH264_E,
 * D3D11_DECODER_PROFILE_H264_VLD_NOFGT), short slice format, NV12 output,
 * no encryption. The runtime makes the decoder's buffers itself as D3D11
 * buffers (Resource.cpp: CPU-only storage for BIND_DECODER buffers) and the
 * application fills them; SubmitBuffers copies what a picture needs out of
 * them, EndFrame decodes the picture synchronously through the back end of
 * sunxi_dxva_h264.h. HEVC Main (DXVA_ModeHEVC_VLD_Main, short slices, NV12)
 * is the second profile when the kernel reports HEVC slices, decoded through
 * sunxi_dxva_hevc.h the same way. DXVA picture indices are the array slices of the
 * output NV12 texture (the decoder MFTs and FFmpeg allocate one texture
 * array for all surfaces and use the view's ArraySlice as the index).
 *
 * Video processor: one input stream, NV12 / B8G8R8A8 / R8G8B8A8 in, NV12 /
 * B8G8R8A8 / R8G8B8A8 / B8G8R8X8 out. VideoProcessorBlt draws the stream as
 * a textured quad into the output view with the Device's pipe_context: NV12
 * is sampled through the plane views of SunxiNv12Plane and converted with
 * the BT.601 / BT.709 matrix and the range of the stream's colour space; the
 * background colour fills the target rectangle outside the stream's
 * destination rectangle; source / destination / target rectangles and the
 * four rotations are honoured; interlaced NV12 is shown bob-deinterlaced
 * (one field stretched, through field views of the planes). No filters, no
 * luma key, palette, stereo, constriction or planar alpha blending.
 * Everything the blt binds is bound back from the Device's tracked state
 * afterwards (SunxiVideoRestore), so the application's D3D state is intact.
 *
 * Content protection, crypto sessions and authenticated channels are not
 * supported: their creation fails, the queries answer "nothing".
 *
 * The DDI's structures and entry points follow d3d10umddi.h of the WDK.
 */

#include "D3D11Device.h"
#include "Resource.h"
#include "OutputMerger.h"
#include "Shader.h"
#include "State.h"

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

#include "cso_cache/cso_context.h"
#include "tgsi/tgsi_ureg.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_sampler.h"
#include "util/u_queue.h"
#include "util/u_upload_mgr.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>


#if SUPPORT_D3D11

/* The native driver's alias views of a linear texture's BO (Resource.cpp
 * uses them for the NV12 planes). */
extern "C" struct pipe_resource *pvr_native_resource_alias(struct pipe_resource *parent, size_t offset,
                                                           unsigned format, unsigned width,
                                                           unsigned height, unsigned stride);
extern "C" bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle,
                                            uint64_t *size, unsigned *stride);


extern "C" int32_t pvr_native_os_escape(uint32_t op, void *data, uint32_t size);
extern "C" bool pvr_native_owns_screen(const struct pipe_screen *screen);

/* ----------------------------------------------------------------------
 * Constants.
 * ----------------------------------------------------------------------
 */

/* DXVA2_ModeH264_E = D3D11_DECODER_PROFILE_H264_VLD_NOFGT, and DXVA_NoEncrypt.
 * Defined here: the headers' DEFINE_GUIDs are only declarations without
 * INITGUID. */
static const GUID SunxiGuidH264VldNoFgt =
   { 0x1b81be68, 0xa0c7, 0x11d3, { 0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5 } };
/* DXVA_ModeHEVC_VLD_Main = D3D11_DECODER_PROFILE_HEVC_VLD_MAIN (offered only when
 * the kernel reports HEVC slices, sunxi_dxva_hevc_available). */
static const GUID SunxiGuidHevcVldMain =
   { 0x5b11d51b, 0x2f4c, 0x4452, { 0xbc, 0xc3, 0x09, 0xf2, 0xa1, 0x16, 0x0c, 0xc0 } };
/* DXVA_ModeHEVC_VLD_Main10 = D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10: P010 output, offered with
 * HEVC Main (sunxi_dxva_hevc.h; docs/dxva-d3d12-plan.md §22). */
static const GUID SunxiGuidHevcVldMain10 =
   { 0x107af0e0, 0xef1a, 0x4d19, { 0xab, 0xa8, 0x67, 0xa1, 0x63, 0x07, 0x3d, 0x13 } };
/* D3D11_DECODER_PROFILE_MPEG2_VLD, _MPEG2and1_VLD and _MPEG1_VLD (offered
 * only when the kernel reports MPEG-1/2 pictures,
 * sunxi_dxva_mpeg12_available). Microsoft's MPEG Video Decoder MFT refused
 * our device without MPEG2and1_VLD (A7Z, GPU 306). Its picture parameters
 * do not say whether a picture is MPEG-1 or MPEG-2: a decoder of that
 * profile decodes MPEG-2 (the back end logs the first pictures' parameters,
 * so the board shows what an MPEG-1 stream brings). */
static const GUID SunxiGuidMpeg2Vld =
   { 0xee27417f, 0x5e28, 0x4e65, { 0xbe, 0xea, 0x1d, 0x26, 0xb5, 0x08, 0xad, 0xc9 } };
static const GUID SunxiGuidMpeg2and1Vld =
   { 0x86695f12, 0x340e, 0x4f04, { 0x9f, 0xd3, 0x92, 0x53, 0xdd, 0x32, 0x74, 0x60 } };
static const GUID SunxiGuidMpeg1Vld =
   { 0x6f3ec719, 0x3735, 0x42cc, { 0x80, 0x63, 0x65, 0xcc, 0x3c, 0xb3, 0x66, 0x16 } };
/* DXVA_ModeVP8_VLD = D3D11_DECODER_PROFILE_VP8_VLD (when the kernel reports VP8 frames). */
static const GUID SunxiGuidVp8Vld =
   { 0x90b899ea, 0x3a62, 0x4705, { 0x88, 0xb3, 0x8d, 0xf0, 0x4b, 0x27, 0x44, 0xe7 } };
/* DXVA_ModeMJPEG_VLD_420 / _422 / _444 (when the kernel reports JPEG pictures);
 * _4444 (four components) is not offered. */
static const GUID SunxiGuidMjpeg420 =
   { 0x725cb506, 0x0c29, 0x43c4, { 0x94, 0x40, 0x8e, 0x93, 0x97, 0x90, 0x3a, 0x04 } };
static const GUID SunxiGuidMjpeg422 =
   { 0x5b77b9cd, 0x1a35, 0x4c30, { 0x9f, 0xd8, 0xef, 0x4b, 0x60, 0xc0, 0x35, 0xdd } };
/* D3D11_DECODER_PROFILE_MPEG4PT2_VLD_SIMPLE / _ADVSIMPLE_NOGMC (when the kernel
 * reports MPEG-4 packets); _ADVSIMPLE_GMC is not offered (no GMC transform). */
/* D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0 (when the kernel reports VP9 frames); Profile 2 (10-bit) is not offered. */
static const GUID SunxiGuidVp9Profile0 =
   { 0x463707f8, 0xa1d0, 0x4585, { 0x87, 0x6d, 0x83, 0xaa, 0x6d, 0x60, 0xb8, 0x9e } };
static const GUID SunxiGuidMpeg4Simple =
   { 0xefd64d74, 0xc9e8, 0x41d7, { 0xa5, 0xe9, 0xe9, 0xb0, 0xe3, 0x9f, 0xa3, 0x19 } };
static const GUID SunxiGuidMpeg4AdvSimpleNoGmc =
   { 0xed418a9f, 0x010d, 0x4eda, { 0x9a, 0xe3, 0x9a, 0x65, 0x35, 0x8d, 0x8d, 0x2e } };
static const GUID SunxiGuidMjpeg444 =
   { 0xd95161f9, 0x0d44, 0x47e6, { 0xbc, 0xf5, 0x1b, 0xfb, 0xfb, 0x26, 0x8f, 0x97 } };
/* D3D11_DECODER_PROFILE_VC1_VLD (DXVA2_ModeVC1_D) and _VC1_D2010, the same interface (when the kernel
 * reports VC-1 pictures; Simple / Main profile so far, sunxi_dxva_vc1.h). */
static const GUID SunxiGuidVc1Vld =
   { 0x1b81bea3, 0xa0c7, 0x11d3, { 0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5 } };
static const GUID SunxiGuidVc1D2010 =
   { 0x1b81bea4, 0xa0c7, 0x11d3, { 0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5 } };
static const GUID SunxiGuidNoEncrypt =
   { 0x1b81bed0, 0xa0c7, 0x11d3, { 0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5 } };
static const GUID SunxiGuidNull =
   { 0x00000000, 0x0000, 0x0000, { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 } };

/* What the Cedar engine of the A733 decodes (H.264 up to 4K x 2304). */
#define SUNXI_DEC_MAX_WIDTH       4096u
#define SUNXI_DEC_MAX_HEIGHT      4096u
#define SUNXI_DEC_MAX_PIXELS      (4096u * 2304u)
/* HEVC Main on the H.265 block (TRM 14.2: 8192 x 4352). */
#define SUNXI_DEC_HEVC_MAX_WIDTH  8192u
#define SUNXI_DEC_HEVC_MAX_HEIGHT 4352u
/* MPEG-1/2 (MPEG engine) and VP8: 255 macroblocks a dimension (SUNXI_VE_MPEG_MAX_MBS, _VP8_MAX_MBS). */
#define SUNXI_DEC_MPEG_MAX_SIZE   4080u
/* JPEG on the MPEG engine (TRM: 16384 x 16384). */
#define SUNXI_DEC_MJPEG_MAX_SIZE  16384u
/* The profiles SunxiProfiles can list. */
#define SUNXI_DEC_MAX_PROFILES    16u
/* VP9 on the H.265 block (SUNXI_VE_VP9_MAX_WIDTH / _HEIGHT). */
#define SUNXI_DEC_VP9_MAX_WIDTH   8192u
#define SUNXI_DEC_VP9_MAX_HEIGHT  4352u
/* MPEG-4 Part 2: 254 macroblocks wide (SUNXI_VE_MPEG4_MAX_MBS), 255 high. */
#define SUNXI_DEC_MPEG4_MAX_WIDTH  4064u
#define SUNXI_DEC_MPEG4_MAX_HEIGHT 4080u
/* VC-1: 128 macroblocks wide (SUNXI_VE_VC1_MAX_MBS), 8192 macroblocks (sunxi_dxva_vc1.c). */
#define SUNXI_DEC_VC1_MAX_WIDTH    2048u
#define SUNXI_DEC_VC1_MAX_HEIGHT   2048u

/* Sizes of the decoder buffers the runtime creates (GetVideoDecoderBufferInfo). */
#define SUNXI_DEC_MAX_SLICES      1024u
#define SUNXI_DEC_BITSTREAM_BYTES (4u << 20)
/* Upper bound of what one picture may submit in total (several bitstream
 * buffers per picture are appended). */
#define SUNXI_DEC_MAX_PICTURE_BYTES (64u << 20)

/* DXVA picture indices are 7 bits. */
#define SUNXI_DEC_MAX_SURFACES    128u

/* Stream states the processor keeps (MaxStreamStates; only stream 0 is drawn). */
#define SUNXI_VP_MAX_STREAMS      1u


/*
 * ----------------------------------------------------------------------
 * Driver objects (in the runtime's private memory: plain structures).
 * ----------------------------------------------------------------------
 */

struct SunxiDecoderOutputView
{
   Resource *resource;   /* an NV12 resource */
   UINT slice;           /* its array slice: the DXVA picture index of the view */
};

/* Pictures handed to the decoding thread and not yet collected. */
#define SUNXI_DEC_JOBS 3u

struct SunxiVideoDecoder
{
   sunxi_dxva_h264 *dec;        /* H.264, or */
   sunxi_dxva_hevc *hevc;       /* HEVC Main, or */
   sunxi_dxva_mpeg12 *mpeg;     /* MPEG-2 / MPEG-1 */
   DXVA_PictureParameters pp_mpeg;
   DXVA_QmatrixData qm_mpeg;
   DXVA_SliceInfo *mslices;     /* MPEG slice entries (another layout) */
   unsigned mslice_count, mslice_cap;
   sunxi_dxva_vp8 *vp8;         /* VP8 (slice entries in slices: the same layout) */
   DXVA_PicParams_VP8 pp_vp8;
   sunxi_dxva_vp9 *vp9;         /* VP9 Profile 0 (slice entries in slices, as VP8) */
   DXVA_PicParams_VP9 pp_vp9;
   sunxi_dxva_mpeg4 *mpeg4;     /* MPEG-4 Part 2 (DXVA_SliceInfo entries in mslices, matrices in qm_mpeg) */
   SUNXI_DXVA_PicParams_MPEG4_PART2 pp_mpeg4;
   sunxi_dxva_vc1 *vc1;         /* VC-1 (picture parameters in pp_mpeg, DXVA_SliceInfo entries in mslices) */
   sunxi_dxva_mjpeg *mjpeg;     /* MJPEG (no slice entries; a Huffman table buffer) */
   SUNXI_DXVA_PicParams_MJPEG pp_mjpeg;
   SUNXI_DXVA_QMatrix_MJPEG qm_mjpeg;
   SUNXI_DXVA_HuffmanTable_MJPEG ht_mjpeg;
   bool have_ht;
   UINT width, height;
   /* The picture between BeginFrame and EndFrame. */
   bool in_frame;
   SunxiDecoderOutputView *target;
   bool have_pp, have_qm;
   DXVA_PicParams_H264 pp;
   DXVA_Qmatrix_H264 qm;
   DXVA_PicParams_HEVC pp_hevc;
   DXVA_Qmatrix_HEVC qm_hevc;
   /* The slice entries of both codecs have the same layout (static_asserts
    * below): HEVC slices are kept in this array as well. */
   DXVA_Slice_H264_Short *slices;
   unsigned slice_count, slice_cap;
   uint8_t *bitstream;
   size_t bitstream_size, bitstream_cap;
   unsigned failures;   /* decode failures traced so far */
   unsigned submits_traced;   /* SubmitBuffers calls traced so far (buffer types and sizes) */
   unsigned begin_traced, ext_traced;   /* BeginFrame / Extension calls traced so far */
   /* DXVA status reporting (VideoDecoderExtension, function 7): each picture's outcome by feedback number. */
   sunxi_dxva_status status;
   /* Decoding on a thread of its own (SunxiDecodeRun). */
   struct util_queue *queue;
   struct SunxiDecodeJob *jobs;   /* [SUNXI_DEC_JOBS], from the first picture on */
   unsigned next_job;
};

struct SunxiVideoProcessorEnum
{
   D3D11_1DDI_VIDEO_PROCESSOR_CONTENT_DESC desc;
   bool adaptive;
};

struct SunxiVpStream
{
   D3D11_1DDI_VIDEO_FRAME_FORMAT frame_format;
   D3D11_1DDI_VIDEO_PROCESSOR_COLOR_SPACE cs;
   bool cs_set;   /* the application set cs: otherwise the matrix follows the height */
   bool src_rect_enable;
   RECT src_rect;
   bool dst_rect_enable;
   RECT dst_rect;
   bool alpha_enable;
   float alpha;
   D3D11_1DDI_VIDEO_PROCESSOR_ROTATION rotation;   /* IDENTITY when disabled */
};

struct SunxiVideoProcessor
{
   D3D11_1DDI_VIDEO_PROCESSOR_CONTENT_DESC desc;
   bool target_rect_enable;
   RECT target_rect;
   bool bg_ycbcr;
   D3D11_1DDI_VIDEO_COLOR bg;
   D3D11_1DDI_VIDEO_PROCESSOR_COLOR_SPACE out_cs;
   bool out_cs_set;   /* the application set out_cs */
   D3D11_1DDI_VIDEO_PROCESSOR_ALPHA_FILL_MODE alpha_fill;
   SunxiVpStream streams[SUNXI_VP_MAX_STREAMS];
   bool adaptive;
   uint64_t di_stream;
   struct pipe_resource *di_storage[2];
   struct pipe_sampler_view *di_views[2][2];
   SUNXI_GPU_ESC_DI_SURFACE di_output[2];
   SUNXI_GPU_ESC_DI_SURFACE di_input[3];
   unsigned di_frame, di_output_mask;
   bool di_valid, di_bottom_first;
};

/* Sampler views of a processor input: [frame, top field, bottom field][plane]
 * for NV12 (luma, chroma), [0][0] for RGB. Made on first use. */
struct SunxiVpInputView
{
   Resource *resource;
   UINT slice;
   UINT mip;
   struct pipe_sampler_view *views[3][2];
   struct pipe_resource *fields[2][2];   /* NV12 field views of the planes: [field][plane] */
   bool fields_failed;                   /* no field views: interlaced input is shown woven */
};

struct SunxiVpOutputView
{
   Resource *resource;
   UINT mip;
   UINT slice;
};

/* Per device: what the processor draws with (Device::video). */
struct SunxiVideoDevice
{
   void *vs;
   void *fs_nv12, *fs_rgb, *fs_fill;
   void *sampler;
   void *rast, *dsa, *blend_rgba, *blend_rgb;
   struct pipe_resource *vbuf;   /* vertices of the last blt, kept until the next one */
};

/* One vertex of the processor's quads: position, texture coordinate with
 * the alpha terms (alpha = texture alpha * z + w), and the colour matrix
 * rows (rgb = row . (y, cb, cr, 1)), constant across a quad. */
struct SunxiVideoVertex
{
   float pos[4];
   float tc[4];
   float m[3][4];
};
static_assert(sizeof(SunxiVideoVertex) == 80, "five float4 attributes");


static inline SunxiVideoDecoder *
CastDecoder(D3D11_1DDI_HDECODE h)
{
   return static_cast<SunxiVideoDecoder *>(h.pDrvPrivate);
}

static inline SunxiDecoderOutputView *
CastDecoderOutputView(D3D11_1DDI_HVIDEODECODEROUTPUTVIEW h)
{
   return static_cast<SunxiDecoderOutputView *>(h.pDrvPrivate);
}

static inline SunxiVideoProcessorEnum *
CastVpEnum(D3D11_1DDI_HVIDEOPROCESSORENUM h)
{
   return static_cast<SunxiVideoProcessorEnum *>(h.pDrvPrivate);
}

static inline SunxiVideoProcessor *
CastVp(D3D11_1DDI_HVIDEOPROCESSOR h)
{
   return static_cast<SunxiVideoProcessor *>(h.pDrvPrivate);
}

static inline SunxiVpInputView *
CastVpInputView(D3D11_1DDI_HVIDEOPROCESSORINPUTVIEW h)
{
   return static_cast<SunxiVpInputView *>(h.pDrvPrivate);
}

static inline SunxiVpOutputView *
CastVpOutputView(D3D11_1DDI_HVIDEOPROCESSOROUTPUTVIEW h)
{
   return static_cast<SunxiVpOutputView *>(h.pDrvPrivate);
}


/*
 * ----------------------------------------------------------------------
 * Decoder.
 * ----------------------------------------------------------------------
 */

/* The two slice entry types are one layout (the slices array holds either). */
static_assert(sizeof(DXVA_Slice_HEVC_Short) == sizeof(DXVA_Slice_H264_Short), "slice entry size");
static_assert(sizeof(DXVA_Slice_VPx_Short) == sizeof(DXVA_Slice_H264_Short) &&
                 offsetof(DXVA_Slice_VPx_Short, SliceBytesInBuffer) ==
                    offsetof(DXVA_Slice_H264_Short, SliceBytesInBuffer),
              "VP8 slice entry layout");
static_assert(offsetof(DXVA_Slice_HEVC_Short, SliceBytesInBuffer) ==
                 offsetof(DXVA_Slice_H264_Short, SliceBytesInBuffer) &&
              offsetof(DXVA_Slice_HEVC_Short, wBadSliceChopping) ==
                 offsetof(DXVA_Slice_H264_Short, wBadSliceChopping),
              "slice entry layout");

static bool
SunxiIsHevcMain10(const GUID *profile)
{
   return profile && IsEqualGUID(*profile, SunxiGuidHevcVldMain10);
}

/* HEVC Main or Main 10. */
static bool
SunxiIsHevc(const GUID *profile)
{
   return profile && (IsEqualGUID(*profile, SunxiGuidHevcVldMain) || SunxiIsHevcMain10(profile));
}

/* The one output format of a profile: P010 for HEVC Main 10, NV12 for the others. */
static DXGI_FORMAT
SunxiDecoderOutputFormat(const GUID *profile)
{
   return SunxiIsHevcMain10(profile) ? DXGI_FORMAT_P010 : DXGI_FORMAT_NV12;
}

static bool
SunxiIsVp8(const GUID *profile)
{
   return profile && IsEqualGUID(*profile, SunxiGuidVp8Vld);
}

/* MPEG-2 or MPEG-1 VLD. */
static bool
SunxiIsMpeg12(const GUID *profile)
{
   return profile && (IsEqualGUID(*profile, SunxiGuidMpeg2Vld) || IsEqualGUID(*profile, SunxiGuidMpeg2and1Vld) ||
                      IsEqualGUID(*profile, SunxiGuidMpeg1Vld));
}

static bool
SunxiIsVp9(const GUID *profile)
{
   return profile && IsEqualGUID(*profile, SunxiGuidVp9Profile0);
}

/* VC1_VLD or VC1_D2010. */
static bool
SunxiIsVc1(const GUID *profile)
{
   return profile && (IsEqualGUID(*profile, SunxiGuidVc1Vld) || IsEqualGUID(*profile, SunxiGuidVc1D2010));
}

/* MPEG4PT2_VLD_SIMPLE or _ADVSIMPLE_NOGMC. */
static bool
SunxiIsMpeg4(const GUID *profile)
{
   return profile && (IsEqualGUID(*profile, SunxiGuidMpeg4Simple) || IsEqualGUID(*profile, SunxiGuidMpeg4AdvSimpleNoGmc));
}

/* One of the MJPEG VLD profiles; *chroma (may be NULL) the sampling it stands for. */
static bool
SunxiIsMjpeg(const GUID *profile, sunxi_mjpeg_chroma *chroma = NULL)
{
   if (!profile)
      return false;
   sunxi_mjpeg_chroma c;
   if (IsEqualGUID(*profile, SunxiGuidMjpeg420))
      c = SUNXI_MJPEG_420;
   else if (IsEqualGUID(*profile, SunxiGuidMjpeg422))
      c = SUNXI_MJPEG_422;
   else if (IsEqualGUID(*profile, SunxiGuidMjpeg444))
      c = SUNXI_MJPEG_444;
   else
      return false;
   if (chroma)
      *chroma = c;
   return true;
}

/*
 * The profiles this device decodes, in the order they are listed: H.264
 * always, then each further codec when the kernel offers it. Returns the
 * count; profiles may be NULL.
 */
static unsigned
SunxiProfiles(GUID *profiles, unsigned max)
{
   unsigned n = 0;
   const GUID *list[SUNXI_DEC_MAX_PROFILES];
   list[n++] = &SunxiGuidH264VldNoFgt;
   if (sunxi_dxva_hevc_available()) {
      list[n++] = &SunxiGuidHevcVldMain;
      list[n++] = &SunxiGuidHevcVldMain10;
   }
   if (sunxi_dxva_mpeg12_available()) {
      list[n++] = &SunxiGuidMpeg2Vld;
      list[n++] = &SunxiGuidMpeg2and1Vld;
      list[n++] = &SunxiGuidMpeg1Vld;
   }
   if (sunxi_dxva_vp8_available()) {
      list[n++] = &SunxiGuidVp8Vld;
   }
   if (sunxi_dxva_mjpeg_available()) {
      list[n++] = &SunxiGuidMjpeg420;
      list[n++] = &SunxiGuidMjpeg422;
      list[n++] = &SunxiGuidMjpeg444;
   }
   if (sunxi_dxva_mpeg4_available()) {
      list[n++] = &SunxiGuidMpeg4Simple;
      list[n++] = &SunxiGuidMpeg4AdvSimpleNoGmc;
   }
   if (sunxi_dxva_vp9_available()) {
      list[n++] = &SunxiGuidVp9Profile0;
   }
   if (sunxi_dxva_vc1_available()) {
      list[n++] = &SunxiGuidVc1D2010;
      list[n++] = &SunxiGuidVc1Vld;
   }
   for (unsigned i = 0; profiles && i < n && i < max; i++)
      profiles[i] = *list[i];
   return n;
}

static bool
SunxiProfileSupported(const GUID *profile)
{
   if (!profile)
      return false;
   if (IsEqualGUID(*profile, SunxiGuidH264VldNoFgt))
      return true;
   if (SunxiIsHevc(profile))
      return sunxi_dxva_hevc_available();
   if (SunxiIsMpeg12(profile))
      return sunxi_dxva_mpeg12_available();
   if (SunxiIsVp8(profile))
      return sunxi_dxva_vp8_available();
   if (SunxiIsMjpeg(profile))
      return sunxi_dxva_mjpeg_available();
   if (SunxiIsMpeg4(profile))
      return sunxi_dxva_mpeg4_available();
   if (SunxiIsVp9(profile))
      return sunxi_dxva_vp9_available();
   if (SunxiIsVc1(profile))
      return sunxi_dxva_vc1_available();
   return false;
}

static bool
SunxiDecoderDescSupported(const D3D11_1DDI_VIDEO_DECODER_DESC *pDesc)
{
   if (!pDesc || pDesc->OutputFormat != SunxiDecoderOutputFormat(&pDesc->Guid) || !pDesc->SampleWidth ||
       !pDesc->SampleHeight || !SunxiProfileSupported(&pDesc->Guid))
      return false;
   if (SunxiIsHevc(&pDesc->Guid))
      return pDesc->SampleWidth <= SUNXI_DEC_HEVC_MAX_WIDTH && pDesc->SampleHeight <= SUNXI_DEC_HEVC_MAX_HEIGHT;
   if (SunxiIsMpeg12(&pDesc->Guid) || SunxiIsVp8(&pDesc->Guid))
      return pDesc->SampleWidth <= SUNXI_DEC_MPEG_MAX_SIZE && pDesc->SampleHeight <= SUNXI_DEC_MPEG_MAX_SIZE;
   if (SunxiIsMjpeg(&pDesc->Guid))
      return pDesc->SampleWidth <= SUNXI_DEC_MJPEG_MAX_SIZE && pDesc->SampleHeight <= SUNXI_DEC_MJPEG_MAX_SIZE;
   if (SunxiIsMpeg4(&pDesc->Guid))
      return pDesc->SampleWidth <= SUNXI_DEC_MPEG4_MAX_WIDTH && pDesc->SampleHeight <= SUNXI_DEC_MPEG4_MAX_HEIGHT;
   if (SunxiIsVp9(&pDesc->Guid))
      return pDesc->SampleWidth <= SUNXI_DEC_VP9_MAX_WIDTH && pDesc->SampleHeight <= SUNXI_DEC_VP9_MAX_HEIGHT;
   if (SunxiIsVc1(&pDesc->Guid))
      return pDesc->SampleWidth <= SUNXI_DEC_VC1_MAX_WIDTH && pDesc->SampleHeight <= SUNXI_DEC_VC1_MAX_HEIGHT &&
             ((pDesc->SampleWidth + 15u) / 16u) * ((pDesc->SampleHeight + 15u) / 16u) <= 8192u;
   return pDesc->SampleWidth <= SUNXI_DEC_MAX_WIDTH && pDesc->SampleHeight <= SUNXI_DEC_MAX_HEIGHT &&
          (uint64_t)pDesc->SampleWidth * pDesc->SampleHeight <= SUNXI_DEC_MAX_PIXELS;
}


static void APIENTRY
GetVideoDecoderProfileCount(D3D10DDI_HDEVICE hDevice, UINT *pCount)
{
   *pCount = SunxiProfiles(NULL, 0);
}


static void APIENTRY
GetVideoDecoderProfile(D3D10DDI_HDEVICE hDevice, UINT Index, GUID *pProfile)
{
   GUID profiles[SUNXI_DEC_MAX_PROFILES];
   const unsigned n = SunxiProfiles(profiles, SUNXI_DEC_MAX_PROFILES);
   *pProfile = Index < n ? profiles[Index] : SunxiGuidNull;
}


static void APIENTRY
CheckVideoDecoderFormat(D3D10DDI_HDEVICE hDevice, const GUID *pDecodeProfile, DXGI_FORMAT Format,
                        BOOL *pSupported)
{
   *pSupported = SunxiProfileSupported(pDecodeProfile) && Format == SunxiDecoderOutputFormat(pDecodeProfile);
}


static void APIENTRY
GetVideoDecoderConfigCount(D3D10DDI_HDEVICE hDevice, const D3D11_1DDI_VIDEO_DECODER_DESC *pDesc,
                           UINT *pCount)
{
   *pCount = SunxiDecoderDescSupported(pDesc) ? 1 : 0;
}


/*
 * The one configuration: short slice format (ConfigBitstreamRaw 2: the
 * application parses the slice headers only as far as DXVA_Slice_H264_Short
 * needs, the engine parses them), no encryption.
 */
static void APIENTRY
GetVideoDecoderConfig(D3D10DDI_HDEVICE hDevice, const D3D11_1DDI_VIDEO_DECODER_DESC *pDesc,
                      UINT Index, D3D11_1DDI_VIDEO_DECODER_CONFIG *pConfig)
{
   memset(pConfig, 0, sizeof *pConfig);
   if (Index != 0 || !SunxiDecoderDescSupported(pDesc))
      return;
   pConfig->guidConfigBitstreamEncryption = SunxiGuidNoEncrypt;
   pConfig->guidConfigMBcontrolEncryption = SunxiGuidNoEncrypt;
   pConfig->guidConfigResidDiffEncryption = SunxiGuidNoEncrypt;
   /* H.264: 2 = short slice format (1 would be the long one). HEVC has only
    * the short format, which its DXVA specification numbers 1; MPEG-1/2 VLD:
    * 1 = the raw bitstream with DXVA_SliceInfo entries; MJPEG: 1, the scans. */
   pConfig->ConfigBitstreamRaw = (SunxiIsHevc(&pDesc->Guid) || SunxiIsMpeg12(&pDesc->Guid) ||
                                  SunxiIsVp8(&pDesc->Guid) || SunxiIsMjpeg(&pDesc->Guid) ||
                                  SunxiIsMpeg4(&pDesc->Guid) || SunxiIsVp9(&pDesc->Guid) ||
                                  SunxiIsVc1(&pDesc->Guid)) ? 1 : 2;
   /* The decode is synchronous (one picture at a time); the decoders add
    * the stream's DPB size to this themselves. A few surfaces of slack keep
    * a renderer that still shows a picture from stalling the decoder. */
   pConfig->ConfigMinRenderTargetBuffCount = 4;
}


static const struct {
   D3D11_1DDI_VIDEO_DECODER_BUFFER_TYPE type;
   UINT size;
} SunxiDecoderBuffers[] = {
   { D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS, sizeof(DXVA_PicParams_H264) },
   { D3D11_1DDI_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX, sizeof(DXVA_Qmatrix_H264) },
   { D3D11_1DDI_VIDEO_DECODER_BUFFER_SLICE_CONTROL, SUNXI_DEC_MAX_SLICES * sizeof(DXVA_Slice_H264_Short) },
   { D3D11_1DDI_VIDEO_DECODER_BUFFER_BITSTREAM, SUNXI_DEC_BITSTREAM_BYTES },
};


static void APIENTRY
GetVideoDecoderBufferTypeCount(D3D10DDI_HDEVICE hDevice, const D3D11_1DDI_VIDEO_DECODER_DESC *pDesc,
                               UINT *pCount)
{
   /* MJPEG: a fifth one, the Huffman tables (index 4). */
   *pCount = !SunxiDecoderDescSupported(pDesc) ? 0
             : ARRAY_SIZE(SunxiDecoderBuffers) + (SunxiIsMjpeg(&pDesc->Guid) ? 1u : 0u);
   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: GetVideoDecoderBufferTypeCount %ux%u: %u\n", GetCurrentProcessId(),
                      pDesc ? pDesc->SampleWidth : 0u, pDesc ? pDesc->SampleHeight : 0u, *pCount);
}


static void APIENTRY
GetVideoDecoderBufferInfo(D3D10DDI_HDEVICE hDevice, const D3D11_1DDI_VIDEO_DECODER_DESC *pDesc,
                          UINT Index, D3D11_1DDI_VIDEO_DECODER_BUFFER_INFO *pInfo)
{
   memset(pInfo, 0, sizeof *pInfo);
   const bool mjpegTables = pDesc && SunxiIsMjpeg(&pDesc->Guid) && Index == ARRAY_SIZE(SunxiDecoderBuffers);
   if (Index >= ARRAY_SIZE(SunxiDecoderBuffers) && !mjpegTables)
      return;
   if (mjpegTables) {
      pInfo->Type = D3D11_1DDI_VIDEO_DECODER_BUFFER_HUFFMAN_TABLE;
      pInfo->Size = sizeof(SUNXI_DXVA_HuffmanTable_MJPEG);
   } else {
      pInfo->Type = SunxiDecoderBuffers[Index].type;
      pInfo->Size = SunxiDecoderBuffers[Index].size;
   }
   if (mjpegTables) {
      /* the Huffman tables: set above */
   } else if (pDesc && SunxiIsHevc(&pDesc->Guid)) {
      /* The same four buffers with HEVC's structures (the slice entries are as large). */
      if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS)
         pInfo->Size = sizeof(DXVA_PicParams_HEVC);
      else if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX)
         pInfo->Size = sizeof(DXVA_Qmatrix_HEVC);
   } else if (pDesc && (SunxiIsMpeg12(&pDesc->Guid) || SunxiIsVc1(&pDesc->Guid))) {
      /* VC-1 VLD: the same structures (its picture parameters are DXVA_PictureParameters; no matrices) */
      if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS)
         pInfo->Size = sizeof(DXVA_PictureParameters);
      else if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX)
         pInfo->Size = sizeof(DXVA_QmatrixData);
      else if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_SLICE_CONTROL)
         pInfo->Size = SUNXI_DEC_MAX_SLICES * sizeof(DXVA_SliceInfo);
   } else if (pDesc && SunxiIsVp8(&pDesc->Guid)) {
      /* (VP8 has no inverse quantization matrix buffer; the entry stays, unused) */
      if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS)
         pInfo->Size = sizeof(DXVA_PicParams_VP8);
   } else if (pDesc && SunxiIsVp9(&pDesc->Guid)) {
      /* (VP9 has no inverse quantization matrix buffer; slice entries as VP8's) */
      if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS)
         pInfo->Size = sizeof(DXVA_PicParams_VP9);
   } else if (pDesc && SunxiIsMpeg4(&pDesc->Guid)) {
      /* as MPEG-2: DXVA_QmatrixData and one DXVA_SliceInfo a video packet */
      if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS)
         pInfo->Size = sizeof(SUNXI_DXVA_PicParams_MPEG4_PART2);
      else if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX)
         pInfo->Size = sizeof(DXVA_QmatrixData);
      else if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_SLICE_CONTROL)
         pInfo->Size = SUNXI_DEC_MAX_SLICES * sizeof(DXVA_SliceInfo);
   } else if (pDesc && SunxiIsMjpeg(&pDesc->Guid)) {
      /* All five: the scans are found from the picture parameters, but a
       * host may still get a slice control buffer (the runtime fails
       * GetDecoderBuffer for a type not listed here; the Microsoft MJPEG
       * decoder ended every picture with no data while the slice control
       * buffer was missing, maybe for that reason). */
      if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS) {
         pInfo->Size = sizeof(SUNXI_DXVA_PicParams_MJPEG);
      } else if (pInfo->Type == D3D11_1DDI_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX) {
         pInfo->Size = sizeof(SUNXI_DXVA_QMatrix_MJPEG);
      }
   }
   /* The runtime maps these for the decoder (GetDecoderBuffer), so they
    * must be CPU-writable: with DEFAULT the runtime failed CreateVideoDecoder
    * with E_UNEXPECTED before calling the driver. SUNXI_DEC_BUF_USAGE
    * (0 default, 1 immutable, 2 dynamic, 3 staging) overrides it for tests. */
   static int usage = -1;
   if (usage < 0) {
      const char *e = getenv("SUNXI_DEC_BUF_USAGE");
      usage = (e && *e >= '0' && *e <= '3') ? *e - '0' : D3D10_DDI_USAGE_STAGING;
   }
   pInfo->Usage = (UINT)usage;
   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: GetVideoDecoderBufferInfo %u: type %u size %u usage %u\n",
                      GetCurrentProcessId(), Index, (unsigned)pInfo->Type, pInfo->Size, pInfo->Usage);
}


/*
 * Without the IOMMU the engine needs every picture in physically contiguous
 * memory, which a system that has been running for a while may not have. The
 * decoders allocate at the first picture, when an application no longer
 * falls back to software decode, so the memory is tried here: as many
 * pictures as a usual stream holds, all at once, then freed again.
 */
static bool
SunxiDecoderMemoryAvailable(UINT width, UINT height, unsigned bytes_per_sample, unsigned pictures)
{
   SUNXI_GPU_ESC_ACCEL_QUERY q;
   memset(&q, 0, sizeof q);
   if (pvr_native_os_escape(SunxiGpuEscAccelQuery, &q, sizeof q) != 0)
      return true;   /* the decoder's own checks report this */
   if (q.ve_flags & SUNXI_GPU_ACCEL_VE_FLAG_IOMMU)
      return true;

   uint32_t handles[8];
   assert(pictures <= ARRAY_SIZE(handles));
   const uint64_t luma = (uint64_t)align(width, 64) * align(height, 64) * bytes_per_sample;
   unsigned n = 0;
   for (; n < pictures; ++n) {
      SUNXI_GPU_ESC_BO_CREATE c;
      memset(&c, 0, sizeof c);
      c.size_bytes = (luma + luma / 2 + 4095) & ~(uint64_t)4095;
      c.flags = SUNXI_GPU_BO_FLAG_CONTIGUOUS | SUNXI_GPU_BO_FLAG_BELOW_4G;
      if (pvr_native_os_escape(SunxiGpuEscBoCreate, &c, sizeof c) != 0 || !c.bo_handle)
         break;
      handles[n] = c.bo_handle;
   }
   for (unsigned i = 0; i < n; ++i) {
      SUNXI_GPU_ESC_BO_DESTROY r;
      memset(&r, 0, sizeof r);
      r.bo_handle = handles[i];
      (void)pvr_native_os_escape(SunxiGpuEscBoDestroy, &r, sizeof r);
   }
   if (n < pictures)
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: no IOMMU and contiguous memory for only %u of %u %ux%u pictures: "
                         "no hardware decoder\n",
                         GetCurrentProcessId(), n, pictures, width, height);
   return n == pictures;
}


static SIZE_T APIENTRY
CalcPrivateVideoDecoderSize(D3D10DDI_HDEVICE hDevice, const D3D11_1DDIARG_CREATEVIDEODECODER *pCreate)
{
   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CalcPrivateVideoDecoderSize %ux%u\n", GetCurrentProcessId(),
                      pCreate->Desc.SampleWidth, pCreate->Desc.SampleHeight);
   return sizeof(SunxiVideoDecoder);
}


static HRESULT
SunxiDxvaResult(int r)
{
   switch (r) {
   case SUNXI_DXVA_OK:
      return S_OK;
   case SUNXI_DXVA_NO_MEMORY:
      return E_OUTOFMEMORY;
   case SUNXI_DXVA_UNSUPPORTED:
      return E_INVALIDARG;
   case SUNXI_DXVA_NO_DEVICE:
      return E_NOTIMPL;
   default:
      return E_FAIL;
   }
}


static HRESULT APIENTRY
CreateVideoDecoder(D3D10DDI_HDEVICE hDevice, const D3D11_1DDIARG_CREATEVIDEODECODER *pCreate,
                   D3D11_1DDI_HDECODE hDecode, D3D11_1DDI_HRTDECODE hRTDecode)
{
   LOG_ENTRYPOINT();

   SunxiVideoDecoder *d = CastDecoder(hDecode);
   memset(d, 0, sizeof *d);

   if (!SunxiDecoderDescSupported(&pCreate->Desc))
      return E_INVALIDARG;
   const D3D11_1DDI_VIDEO_DECODER_CONFIG *c = &pCreate->Config;
   /* Only the configuration GetVideoDecoderConfig offers. */
   const bool hevc = SunxiIsHevc(&pCreate->Desc.Guid);
   const bool mpeg = SunxiIsMpeg12(&pCreate->Desc.Guid);
   const bool mpeg1 = mpeg && IsEqualGUID(pCreate->Desc.Guid, SunxiGuidMpeg1Vld);
   const bool vp8 = SunxiIsVp8(&pCreate->Desc.Guid);
   sunxi_mjpeg_chroma chroma = SUNXI_MJPEG_420;
   const bool mjpeg = SunxiIsMjpeg(&pCreate->Desc.Guid, &chroma);
   const bool mpeg4 = SunxiIsMpeg4(&pCreate->Desc.Guid);
   const bool vp9 = SunxiIsVp9(&pCreate->Desc.Guid);
   const bool vc1 = SunxiIsVc1(&pCreate->Desc.Guid);
   if (c->ConfigBitstreamRaw != ((hevc || mpeg || vp8 || mjpeg || mpeg4 || vp9 || vc1) ? 1u : 2u) ||
       !(IsEqualGUID(c->guidConfigBitstreamEncryption, SunxiGuidNoEncrypt) ||
         IsEqualGUID(c->guidConfigBitstreamEncryption, SunxiGuidNull)))
      return E_INVALIDARG;

   const UINT w = pCreate->Desc.SampleWidth, h = pCreate->Desc.SampleHeight;
   const bool main10 = SunxiIsHevcMain10(&pCreate->Desc.Guid);
   const unsigned pictures = mjpeg ? 1 : (mpeg || mpeg4 || vc1) ? 3 : vp8 ? 4 : 6;
   if (!SunxiDecoderMemoryAvailable(w, h, main10 ? 2 : 1, pictures))
      return E_OUTOFMEMORY;
   const int r = hevc  ? sunxi_dxva_hevc_create(w, h, main10, &d->hevc)
                 : mpeg ? sunxi_dxva_mpeg12_create(w, h, mpeg1, &d->mpeg)
                 : vp8  ? sunxi_dxva_vp8_create(w, h, &d->vp8)
                 : mjpeg ? sunxi_dxva_mjpeg_create(w, h, chroma, &d->mjpeg)
                 : mpeg4 ? sunxi_dxva_mpeg4_create(w, h, &d->mpeg4)
                 : vp9 ? sunxi_dxva_vp9_create(w, h, &d->vp9)
                 : vc1 ? sunxi_dxva_vc1_create(w, h, &d->vc1)
                        : sunxi_dxva_h264_create(w, h, &d->dec);
   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: CreateVideoDecoder %s %ux%u: %d\n", GetCurrentProcessId(),
                      main10 ? "HEVC Main 10" : hevc ? "HEVC Main" : mpeg1 ? "MPEG-1" : mpeg ? "MPEG-2" : vp8 ? "VP8" : mjpeg ? "MJPEG"
                      : mpeg4 ? "MPEG-4 Part 2" : vp9 ? "VP9" : vc1 ? "VC-1" : "H.264",
                      w, h, r);
   if (r != SUNXI_DXVA_OK) {
      d->dec = NULL;
      d->hevc = NULL;
      d->mpeg = NULL;
      d->vp8 = NULL;
      d->mjpeg = NULL;
      d->mpeg4 = NULL;
      d->vp9 = NULL;
      d->vc1 = NULL;
      return SunxiDxvaResult(r);
   }
   d->width = pCreate->Desc.SampleWidth;
   d->height = pCreate->Desc.SampleHeight;
   /* The DXVA_Status_* layouts known for H.264, HEVC and VP8/VP9; the other profiles refuse status queries. */
   sunxi_dxva_status_init(&d->status, d->dec    ? SUNXI_DXVA_STATUS_H264
                                      : d->hevc ? SUNXI_DXVA_STATUS_HEVC
                                      : (d->vp8 || d->vp9) ? SUNXI_DXVA_STATUS_VPX
                                                           : SUNXI_DXVA_STATUS_NONE);
   return S_OK;
}


static void SunxiDecodeStop(D3D10DDI_HDEVICE hDevice, SunxiVideoDecoder *d);
static void SunxiDecodeDrain(D3D10DDI_HDEVICE hDevice, SunxiVideoDecoder *d);

static void APIENTRY
DestroyVideoDecoder(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HDECODE hDecode)
{
   LOG_ENTRYPOINT();

   SunxiVideoDecoder *d = CastDecoder(hDecode);
   SunxiDecodeStop(hDevice, d);
   if (d->dec)
      sunxi_dxva_h264_destroy(d->dec);
   if (d->hevc)
      sunxi_dxva_hevc_destroy(d->hevc);
   if (d->mpeg)
      sunxi_dxva_mpeg12_destroy(d->mpeg);
   if (d->vp8)
      sunxi_dxva_vp8_destroy(d->vp8);
   if (d->mjpeg)
      sunxi_dxva_mjpeg_destroy(d->mjpeg);
   if (d->mpeg4)
      sunxi_dxva_mpeg4_destroy(d->mpeg4);
   if (d->vp9)
      sunxi_dxva_vp9_destroy(d->vp9);
   if (d->vc1)
      sunxi_dxva_vc1_destroy(d->vc1);
   free(d->slices);
   free(d->mslices);
   free(d->bitstream);
   memset(d, 0, sizeof *d);
}


/* Private NV12 input extension. The runtime supplies the resource DDI
 * handle. Only the kernel sees the bus address of its backing pages. */
static bool SunxiVideoWait(Device *device);

static HRESULT
SunxiEncodeTexture(Device *device, const D3D11_1DDIARG_VIDEODECODEREXTENSION *e)
{
   struct Input { uint64_t mapping; uint32_t slice, width, height, qp, flags, reserved; };
   struct Output { uint32_t stride, rows, bytes, headers; };
   if (!pvr_native_owns_screen(device->pipe->screen) || e->ResourceCount != 1 ||
       !e->pResourceList || !e->pPrivateInputData || e->PrivateInputDataSize != sizeof(Input) ||
       !e->pPrivateOutputData || e->PrivateOutputDataSize != sizeof(Output))
      return E_INVALIDARG;
   Input in;
   memcpy(&in, e->pPrivateInputData, sizeof(in));
   Resource *r = CastResource(e->pResourceList[0]);
   if (!r || !r->resource || !r->nv12 || r->nv12_bpc != 1 || in.slice >= r->nv12_slices ||
       in.reserved || in.width != r->resource->width0 || in.height != r->nv12_height ||
       !in.width || !in.height || ((in.width | in.height) & 15u))
      return E_INVALIDARG;
   SunxiDecodeWait(r, (int)in.slice);
   if (!SunxiVideoWait(device))
      return E_FAIL;
   SUNXI_GPU_ESC_VE_ENCODE req = {};
   uint64_t size = 0;
   if (!pvr_native_resource_bo_info(r->resource, &req.bo_handle, &size, &req.stride) ||
       req.stride < in.width || (req.stride & 15u))
      return E_NOTIMPL;
   const uint64_t layer = (uint64_t)req.stride * in.height * 3 / 2;
   const uint64_t offset = layer * in.slice;
   if (offset > UINT32_MAX || offset > size || layer > size - offset)
      return E_INVALIDARG;
   req.offset = (uint32_t)offset;
   req.rows = in.height;
   req.width = in.width;
   req.height = in.height;
   req.qp = in.qp;
   req.flags = in.flags;
   req.mapping_id = in.mapping;
   const int32_t status = pvr_native_os_escape(SunxiGpuEscAccelVeEncode, &req, sizeof(req));
   if (status)
      return HRESULT_FROM_NT(status);
   const Output out = {req.stride, req.rows, req.bitstream_bytes, req.header_bytes};
   memcpy(e->pPrivateOutputData, &out, sizeof(out));
   return S_OK;
}

static HRESULT APIENTRY
VideoDecoderExtension(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HDECODE hDecode,
                      const D3D11_1DDIARG_VIDEODECODEREXTENSION *pExtension)
{
   SunxiVideoDecoder *d = CastDecoder(hDecode);
   HRESULT hr = E_NOTIMPL;
   if (d && pExtension && pExtension->Function == 0x32455653u) /* SVE2 */
      return SunxiEncodeTexture(CastDevice(hDevice), pExtension);
   if (d && pExtension && pExtension->Function == SUNXI_DXVA_STATUS_REPORTING) {
      /* The pictures not reported yet, most recent first (sunxi_dxva_status.h). */
      SunxiDecodeDrain(hDevice, d);
      const int n = sunxi_dxva_status_query(&d->status, pExtension->pPrivateOutputData,
                                            pExtension->PrivateOutputDataSize);
      /* A profile without status reporting (MPEG-1/2, MPEG-4, MJPEG) answers as
       * before the feature existed: with E_INVALIDARG the MPEG MFT refused our
       * device (SET_D3D_MANAGER E_FAIL, software decode). */
      hr = n < 0 ? E_NOTIMPL : S_OK;
   }
   if (d && d->ext_traced < 8) {
      d->ext_traced++;
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: VideoDecoderExtension function %u, input %u bytes, output %u bytes, "
                         "%u resources: 0x%08lx\n", GetCurrentProcessId(), pExtension ? pExtension->Function : 0u,
                         pExtension ? pExtension->PrivateInputDataSize : 0u,
                         pExtension ? pExtension->PrivateOutputDataSize : 0u,
                         pExtension ? pExtension->ResourceCount : 0u, (unsigned long)hr);
   }
   return hr;
}

/* EndFrame: the picture's outcome under the feedback number of its picture parameters. */
static void
SunxiRecordStatus(const SunxiVideoDecoder *d, int r, sunxi_dxva_status *status)
{
   sunxi_dxva_status_entry e;
   memset(&e, 0, sizeof e);
   if (d->dec) {
      e.feedback = d->pp.StatusReportFeedbackNumber;
      e.curr_pic = d->pp.CurrPic.bPicEntry;
      e.field_pic = d->pp.field_pic_flag;
   } else if (d->hevc) {
      e.feedback = d->pp_hevc.StatusReportFeedbackNumber;
      e.curr_pic = d->pp_hevc.CurrPic.bPicEntry;
   } else if (d->vp8) {
      e.feedback = d->pp_vp8.StatusReportFeedbackNumber;
      e.curr_pic = d->pp_vp8.CurrPic.bPicEntry;
   } else if (d->vp9) {
      e.feedback = d->pp_vp9.StatusReportFeedbackNumber;
      e.curr_pic = d->pp_vp9.CurrPic.bPicEntry;
   } else {
      return;                          /* no status reporting for this profile */
   }
   if (!d->have_pp || e.feedback == 0u)
      return;                          /* nothing to say it under */
   e.status = sunxi_dxva_status_from_result(r);
   e.mbs_affected = e.status == SUNXI_DXVA_STATUS_OK ? 0u : 0xFFFFu;
   sunxi_dxva_status_record(status, &e);
}


static HRESULT APIENTRY
VideoDecoderBeginFrame(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HDECODE hDecode,
                       const D3D11_1DDIARG_VIDEODECODERBEGINFRAME *pBegin)
{
   SunxiVideoDecoder *d = CastDecoder(hDecode);
   SunxiDecoderOutputView *ov = CastDecoderOutputView(pBegin->hOutputView);

   const bool trace = d->begin_traced < 6;
   if (trace) {
      d->begin_traced++;
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: VideoDecoderBeginFrame: view %p (slice %u, NV12 %d, %u slices), "
                         "content key %u bytes\n", GetCurrentProcessId(), (void *)ov, ov ? ov->slice : 0u,
                         ov && ov->resource ? (int)ov->resource->nv12 : -1,
                         ov && ov->resource ? (unsigned)ov->resource->nv12_slices : 0u, pBegin->ContentKeySize);
   }
   /* A content key belongs to a crypto session, which there is none of. */
   if ((pBegin->pContentKey && pBegin->ContentKeySize) ||
       (!d->dec && !d->hevc && !d->mpeg && !d->vp8 && !d->mjpeg && !d->mpeg4 && !d->vp9 && !d->vc1) || !ov || !ov->resource ||
       !ov->resource->nv12) {
      if (trace)
         sunxi_trace_printf("SUNXI_UMD[pid=%lu]: VideoDecoderBeginFrame refused: E_INVALIDARG\n", GetCurrentProcessId());
      return E_INVALIDARG;
   }

   d->in_frame = true;
   d->target = ov;
   d->have_pp = false;
   d->have_qm = false;
   d->have_ht = false;
   d->slice_count = 0;
   d->mslice_count = 0;
   d->bitstream_size = 0;
   return S_OK;
}


static bool
SunxiDecoderAppendSlices(SunxiVideoDecoder *d, const DXVA_Slice_H264_Short *slices, unsigned count,
                         size_t bitstream_base)
{
   if (d->slice_count + count > d->slice_cap) {
      unsigned cap = MAX2(d->slice_cap * 2, MAX2(d->slice_count + count, 64u));
      void *grown = realloc(d->slices, cap * sizeof(*d->slices));
      if (!grown)
         return false;
      d->slices = static_cast<DXVA_Slice_H264_Short *>(grown);
      d->slice_cap = cap;
   }
   for (unsigned i = 0; i < count; i++) {
      DXVA_Slice_H264_Short s = slices[i];
      /* Slice locations count from the start of their bitstream buffer;
       * the buffers of one picture are appended. */
      s.BSNALunitDataLocation += (UINT)bitstream_base;
      d->slices[d->slice_count++] = s;
   }
   return true;
}


static bool
SunxiDecoderAppendBitstream(SunxiVideoDecoder *d, const uint8_t *data, size_t size)
{
   if (d->bitstream_size + size > SUNXI_DEC_MAX_PICTURE_BYTES)
      return false;
   if (d->bitstream_size + size > d->bitstream_cap) {
      size_t cap = MAX2(d->bitstream_cap * 2, MAX2(d->bitstream_size + size, (size_t)256 * 1024));
      void *grown = realloc(d->bitstream, cap);
      if (!grown)
         return false;
      d->bitstream = static_cast<uint8_t *>(grown);
      d->bitstream_cap = cap;
   }
   memcpy(d->bitstream + d->bitstream_size, data, size);
   d->bitstream_size += size;
   return true;
}


/*
 * The application's buffers for the current picture. Copied out of the
 * runtime's buffers at once: the application may refill them for the next
 * picture as soon as this returns.
 */
static HRESULT APIENTRY
VideoDecoderSubmitBuffers(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HDECODE hDecode, UINT NumBuffers,
                          const D3D11_1DDI_VIDEO_DECODER_BUFFER_DESC *pBuffers)
{
   Device *pDevice = CastDevice(hDevice);
   struct pipe_context *pipe = pDevice->pipe;
   SunxiVideoDecoder *d = CastDecoder(hDecode);

   if (!d->in_frame)
      return E_INVALIDARG;

   /* The slice locations of this call refer to this call's bitstream buffer. */
   const size_t bitstream_base = d->bitstream_size;

   /* What the host submits (the first calls of each decoder): a host whose
    * buffers we refuse otherwise shows only as an empty EndFrame. */
   const bool trace = d->submits_traced < 6;
   if (trace) {
      d->submits_traced++;
      char line[256];
      int n = snprintf(line, sizeof line, "SUNXI_UMD[pid=%lu]: SubmitBuffers %u:", GetCurrentProcessId(), NumBuffers);
      for (UINT i = 0; i < NumBuffers && i < 8 && n > 0 && (size_t)n < sizeof line; i++)
         n += snprintf(line + n, sizeof line - (size_t)n, " type %u %u bytes;", (unsigned)pBuffers[i].BufferType,
                       pBuffers[i].DataSize);
      sunxi_trace_printf("%s\n", line);
   }

   for (UINT i = 0; i < NumBuffers; i++) {
      const D3D11_1DDI_VIDEO_DECODER_BUFFER_DESC *b = &pBuffers[i];
      if (b->pIV || b->IVSize || b->PartialEncryption) {
         if (trace)
            sunxi_trace_printf("SUNXI_UMD[pid=%lu]: SubmitBuffers: buffer %u (type %u) encrypted: refused\n",
                               GetCurrentProcessId(), i, (unsigned)b->BufferType);
         return E_INVALIDARG;   /* encrypted: no crypto session can exist */
      }
      if (!b->DataSize)
         continue;
      struct pipe_resource *buf = CastPipeResource(b->hResource);
      if (!buf || buf->target != PIPE_BUFFER || b->DataOffset > buf->width0 ||
          b->DataSize > buf->width0 - b->DataOffset) {
         if (trace)
            sunxi_trace_printf("SUNXI_UMD[pid=%lu]: SubmitBuffers: buffer %u (type %u, offset %u, %u bytes) "
                               "outside its resource (%u bytes): refused\n", GetCurrentProcessId(), i,
                               (unsigned)b->BufferType, b->DataOffset, b->DataSize, buf ? buf->width0 : 0u);
         return E_INVALIDARG;
      }

      struct pipe_transfer *transfer = NULL;
      const uint8_t *data = static_cast<const uint8_t *>(
         pipe_buffer_map_range(pipe, buf, b->DataOffset, b->DataSize, PIPE_MAP_READ, &transfer));
      if (!data)
         return E_OUTOFMEMORY;

      HRESULT hr = S_OK;
      switch (b->BufferType) {
      case D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS: {
         void *pp = d->hevc ? (void *)&d->pp_hevc : (d->mpeg || d->vc1) ? (void *)&d->pp_mpeg
                  : d->vp8  ? (void *)&d->pp_vp8  : d->mjpeg ? (void *)&d->pp_mjpeg
                  : d->mpeg4 ? (void *)&d->pp_mpeg4 : d->vp9 ? (void *)&d->pp_vp9 : (void *)&d->pp;
         const size_t ppBytes = d->hevc ? sizeof(d->pp_hevc) : (d->mpeg || d->vc1) ? sizeof(d->pp_mpeg)
                                : d->vp8  ? sizeof(d->pp_vp8)  : d->mjpeg ? sizeof(d->pp_mjpeg)
                                : d->mpeg4 ? sizeof(d->pp_mpeg4) : d->vp9 ? sizeof(d->pp_vp9) : sizeof(d->pp);
         if (b->DataSize < ppBytes) {
            hr = E_INVALIDARG;
            break;
         }
         memcpy(pp, data, ppBytes);
         d->have_pp = true;
         break;
      }
      case D3D11_1DDI_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX: {
         void *qm = d->hevc ? (void *)&d->qm_hevc : (d->mpeg || d->mpeg4) ? (void *)&d->qm_mpeg
                  : d->mjpeg ? (void *)&d->qm_mjpeg : (void *)&d->qm;
         const size_t qmBytes = d->hevc ? sizeof(d->qm_hevc) : (d->mpeg || d->mpeg4) ? sizeof(d->qm_mpeg)
                                : d->mjpeg ? sizeof(d->qm_mjpeg) : sizeof(d->qm);
         if (b->DataSize < qmBytes) {
            hr = E_INVALIDARG;
            break;
         }
         memcpy(qm, data, qmBytes);
         d->have_qm = true;
         break;
      }
      case D3D11_1DDI_VIDEO_DECODER_BUFFER_SLICE_CONTROL: {
         if (d->mjpeg)
            break;   /* the scans' places are in the picture parameters */
         if (d->mpeg || d->mpeg4 || d->vc1) {
            const unsigned mcount = b->DataSize / sizeof(DXVA_SliceInfo);
            if (d->mslice_count + mcount > SUNXI_DEC_MAX_SLICES) {
               hr = E_INVALIDARG;
               break;
            }
            if (d->mslice_count + mcount > d->mslice_cap) {
               const unsigned cap = MAX2(d->mslice_cap * 2, MAX2(d->mslice_count + mcount, 64u));
               void *grown = realloc(d->mslices, cap * sizeof(*d->mslices));
               if (!grown) {
                  hr = E_OUTOFMEMORY;
                  break;
               }
               d->mslices = static_cast<DXVA_SliceInfo *>(grown);
               d->mslice_cap = cap;
            }
            for (unsigned i = 0; i < mcount; i++) {
               DXVA_SliceInfo s;
               memcpy(&s, data + (size_t)i * sizeof(s), sizeof(s));
               s.dwSliceDataLocation += (DWORD)bitstream_base;
               d->mslices[d->mslice_count++] = s;
            }
            break;
         }
         const unsigned count = b->DataSize / sizeof(DXVA_Slice_H264_Short);
         /* Copied entry by entry: the mapping need not be aligned for it. */
         DXVA_Slice_H264_Short tmp[32];
         for (unsigned done = 0; done < count && SUCCEEDED(hr);) {
            const unsigned n = MIN2(count - done, (unsigned)ARRAY_SIZE(tmp));
            memcpy(tmp, data + (size_t)done * sizeof(tmp[0]), n * sizeof(tmp[0]));
            if (!SunxiDecoderAppendSlices(d, tmp, n, bitstream_base))
               hr = E_OUTOFMEMORY;
            done += n;
         }
         break;
      }
      case D3D11_1DDI_VIDEO_DECODER_BUFFER_BITSTREAM:
         if (d->mjpeg && d->bitstream_size) {
            hr = E_INVALIDARG;   /* MJPEG: scan offsets count from the one bitstream buffer */
            break;
         }
         if (!SunxiDecoderAppendBitstream(d, data, b->DataSize))
            hr = E_OUTOFMEMORY;
         break;
      case D3D11_1DDI_VIDEO_DECODER_BUFFER_HUFFMAN_TABLE:
         if (!d->mjpeg || b->DataSize < sizeof(d->ht_mjpeg)) {
            hr = d->mjpeg ? E_INVALIDARG : S_OK;
            break;
         }
         memcpy(&d->ht_mjpeg, data, sizeof(d->ht_mjpeg));
         d->have_ht = true;
         break;
      default:
         /* Other buffer types are not used by H.264 VLD. */
         break;
      }
      pipe_buffer_unmap(pipe, transfer);
      if (FAILED(hr)) {
         if (trace)
            sunxi_trace_printf("SUNXI_UMD[pid=%lu]: SubmitBuffers: buffer %u (type %u, %u bytes) refused: 0x%08lx\n",
                               GetCurrentProcessId(), i, (unsigned)b->BufferType, b->DataSize, (unsigned long)hr);
         return hr;
      }
   }
   return S_OK;
}


/*
 * Before the engine writes slice `slice` of a decoder texture: GPU work that
 * may still read that slice must be finished. Only that work: a browser draws
 * its pages on the device that decodes, and waiting for the whole queue made
 * every picture as slow as the page (10 ms a picture on its one GPU thread
 * where the engine needs a part of it), until the decoder ran out of free
 * slices for good. The other slices are only read by the engine, as the
 * GPU does.
 *
 * Each call puts a fence on the slices read since the last one; a view that is
 * still bound may be read by the next draws again.
 */
static void
SunxiDecodeWaitTarget(Device *pDevice, Resource *res, unsigned slice)
{
   struct pipe_context *pipe = pDevice->pipe;
   struct pipe_screen *screen = pipe->screen;
   if (!res->dec_fence && res->nv12_slices <= 64u)
      res->dec_fence = static_cast<struct pipe_fence_handle **>(calloc(res->nv12_slices, sizeof(*res->dec_fence)));
   /* The first decode: what the texture was used for before is not known per slice. */
   const bool all = res->dec_full_wait || !res->dec_fence || !res->dec_tracked || slice >= res->nv12_slices;
   res->dec_tracked = res->dec_fence != NULL;

   struct pipe_fence_handle *fence = NULL;
   pipe->flush(pipe, &fence, 0);
   if (res->dec_fence && fence) {
      for (unsigned k = 0; k < res->nv12_slices; k++) {
         if (res->dec_used & (UINT64_C(1) << k))
            screen->fence_reference(screen, &res->dec_fence[k], fence);
      }
      res->dec_used = 0;
      for (unsigned s = 0; s < MESA_SHADER_STAGES; ++s) {
         for (unsigned i = 0; i < PIPE_MAX_SHADER_SAMPLER_VIEWS; ++i) {
            if (pDevice->srv_owner[s][i] == res && pDevice->srv_bound[s][i])
               res->dec_used |= UINT64_C(1) << (pDevice->srv_bound[s][i]->nv12_slice & 63u);
         }
      }
   }
   struct pipe_fence_handle *wait = all ? fence : res->dec_fence[slice];
   if (wait)
      screen->fence_finish(screen, NULL, wait, OS_TIMEOUT_INFINITE);
   if (res->dec_fence && slice < res->nv12_slices)
      screen->fence_reference(screen, &res->dec_fence[slice], NULL);
   if (fence)
      screen->fence_reference(screen, &fence, NULL);
}


/*
 * Decoding runs on a thread of the decoder's own. The engine takes 5 to 11 ms
 * for a 1080p picture, and a browser decodes on the one thread that also
 * draws its pages: with EndFrame waiting for the engine, 1080p at 60 pictures
 * a second left that thread no time, playback ran dry again and again, and
 * in the end the decoder had no free slice for good.
 *
 * EndFrame hands the picture to the thread and returns. Whoever reads the
 * slice next waits for it (SunxiDecodeWait): a view that is bound, the video
 * processor, a copy, a map, a present, the encoder. The table below holds
 * the slices that are not decoded yet, by the image behind the texture, so
 * that a second device of this process that opened it waits as well.
 */
struct SunxiPendingSlice
{
   struct pipe_resource *image;   /* NULL: free entry */
   unsigned slice;
   const SunxiVideoDecoder *owner;
};
static SunxiPendingSlice s_pendingSlices[64];
static volatile LONG s_pendingCount;
static SRWLOCK s_pendingLock = SRWLOCK_INIT;      /* also the status table of every decoder */
static CONDITION_VARIABLE s_pendingDone = CONDITION_VARIABLE_INIT;

struct SunxiDecodeJob
{
   SunxiVideoDecoder in;            /* the picture: a copy of the decoder, with the buffers of its own */
   SunxiVideoDecoder *owner;
   struct pipe_resource *image;     /* a reference */
   unsigned slices, slice;
   int entry;                       /* in s_pendingSlices */
   struct util_queue_fence done;
   bool used;
   int result;
   uint64_t us;
};

/* Waits until slice `slice` of an NV12 / P010 texture is decoded; -1: all of them. */
static void
SunxiDecodeWaitImage(struct pipe_resource *image, int slice, const SunxiVideoDecoder *except)
{
   if (!image || !s_pendingCount)
      return;
   AcquireSRWLockExclusive(&s_pendingLock);
   for (;;) {
      bool found = false;
      for (unsigned i = 0; i < ARRAY_SIZE(s_pendingSlices) && !found; i++)
         found = s_pendingSlices[i].image == image && (slice < 0 || s_pendingSlices[i].slice == (unsigned)slice) &&
                 (!except || s_pendingSlices[i].owner != except);
      if (!found)
         break;
      SleepConditionVariableSRW(&s_pendingDone, &s_pendingLock, INFINITE, 0);
   }
   ReleaseSRWLockExclusive(&s_pendingLock);
}

void
SunxiDecodeWait(struct Resource *res, int slice)
{
   if (res && res->nv12)
      SunxiDecodeWaitImage(res->resource, slice, NULL);
}

/* On the decoder's thread. */
static void
SunxiDecodeRun(void *data, void *global, int thread)
{
   SunxiDecodeJob *job = static_cast<SunxiDecodeJob *>(data);
   SunxiVideoDecoder *d = &job->in;
   const unsigned count = job->slices;
   sunxi_dxva_surface surfaces[SUNXI_DEC_MAX_SURFACES];
   memset(surfaces, 0, sizeof surfaces);
   for (unsigned k = 0; k < count; k++) {
      surfaces[k].resource = job->image;
      surfaces[k].slice = k;
   }
   sunxi_dxva_surface target;
   target.resource = job->image;
   target.slice = job->slice;

   int r;
   const int64_t begin = os_time_get_nano();
   if (d->vp9)
      r = sunxi_dxva_vp9_decode(d->vp9, surfaces, count, &d->pp_vp9,
                                reinterpret_cast<const DXVA_Slice_VPx_Short *>(d->slices), d->slice_count,
                                d->bitstream, d->bitstream_size);
   else if (d->vc1)
      r = sunxi_dxva_vc1_decode_dxva(d->vc1, surfaces, count, &d->pp_mpeg, d->mslices, d->mslice_count,
                                     d->bitstream, d->bitstream_size);
   else if (d->mpeg4)
      r = sunxi_dxva_mpeg4_decode_dxva(d->mpeg4, surfaces, count, &d->pp_mpeg4, d->have_qm ? &d->qm_mpeg : NULL,
                                       d->mslices, d->mslice_count, d->bitstream, d->bitstream_size);
   else if (d->mjpeg)
      r = sunxi_dxva_mjpeg_decode(d->mjpeg, surfaces, count, job->slice, &d->pp_mjpeg,
                                  d->have_qm ? &d->qm_mjpeg : NULL, d->have_ht ? &d->ht_mjpeg : NULL,
                                  d->bitstream, d->bitstream_size);
   else if (d->mpeg)
      r = sunxi_dxva_mpeg12_decode(d->mpeg, &target, surfaces, count, &d->pp_mpeg,
                                   d->have_qm ? &d->qm_mpeg : NULL, d->mslices, d->mslice_count,
                                   d->bitstream, d->bitstream_size);
   else if (d->vp8)
      r = sunxi_dxva_vp8_decode(d->vp8, &target, surfaces, count, &d->pp_vp8,
                                reinterpret_cast<const DXVA_Slice_VPx_Short *>(d->slices), d->slice_count,
                                d->bitstream, d->bitstream_size);
   else if (d->hevc)
      r = sunxi_dxva_hevc_decode(d->hevc, &target, surfaces, count, &d->pp_hevc,
                                 d->have_qm ? &d->qm_hevc : NULL,
                                 reinterpret_cast<const DXVA_Slice_HEVC_Short *>(d->slices), d->slice_count,
                                 d->bitstream, d->bitstream_size);
   else
      r = sunxi_dxva_h264_decode(d->dec, &target, surfaces, count, &d->pp,
                                 d->have_qm ? &d->qm : NULL, d->slices, d->slice_count,
                                 d->bitstream, d->bitstream_size);
   job->us = (uint64_t)((os_time_get_nano() - begin) / 1000);
   job->result = r;

   AcquireSRWLockExclusive(&s_pendingLock);
   SunxiRecordStatus(d, r, &job->owner->status);
   s_pendingSlices[job->entry].image = NULL;
   InterlockedDecrement(&s_pendingCount);
   ReleaseSRWLockExclusive(&s_pendingLock);
   WakeAllConditionVariable(&s_pendingDone);
}

extern "C" uint64_t pvr_native_os_track_seq(unsigned node);

/*
 * A picture that the thread is done with, or that this waits for: what is
 * left to do for it on the device's thread. A failure is traced and leaves
 * the device alone; only a lack of memory is reported to the runtime (with
 * a later picture than the one it hit).
 */
static void
SunxiDecodeHarvest(D3D10DDI_HDEVICE hDevice, SunxiVideoDecoder *owner, SunxiDecodeJob *job)
{
   if (!job->used)
      return;
   util_queue_fence_wait(&job->done);
   job->used = false;
   pipe_resource_reference(&job->image, NULL);
   const SunxiVideoDecoder *d = &job->in;
   const int r = job->result;
   const unsigned entries = (d->mpeg || d->mpeg4 || d->vc1) ? d->mslice_count : d->slice_count;
   if (r == SUNXI_DXVA_OK) {
      SunxiTrackVideoWork(CastDevice(hDevice), 3u, SUNXI_GPU_TRACK_FLAG_DURATION_US, MAX2(job->us, (uint64_t)200));
      static unsigned decoded;
      if (decoded++ < 4)
         sunxi_trace_printf("SUNXI_UMD[pid=%lu]: decoded picture into slice %u (%u slices, %zu bytes)\n",
                            GetCurrentProcessId(), job->slice, entries, d->bitstream_size);
      return;
   }
   if (owner->failures++ < 8)
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: %s decode failed: %d (slice %u, %u slices, %zu bytes)\n",
                         GetCurrentProcessId(), d->hevc ? "HEVC" : d->mpeg ? "MPEG-1/2" : d->vp8 ? "VP8" : d->mjpeg ? "MJPEG" : d->mpeg4 ? "MPEG-4" : d->vp9 ? "VP9" : d->vc1 ? "VC-1" : "H.264",
                         r, job->slice, entries, d->bitstream_size);
   if (r == SUNXI_DXVA_NO_MEMORY)
      SetError(hDevice, E_OUTOFMEMORY);
}

/* Waits for the decoder's pictures. The device's thread. */
static void
SunxiDecodeDrain(D3D10DDI_HDEVICE hDevice, SunxiVideoDecoder *d)
{
   for (unsigned i = 0; d->jobs && i < SUNXI_DEC_JOBS; i++)
      SunxiDecodeHarvest(hDevice, d, &d->jobs[(d->next_job + i) % SUNXI_DEC_JOBS]);
}

/* DestroyVideoDecoder: before the engines' decoders go. */
static void
SunxiDecodeStop(D3D10DDI_HDEVICE hDevice, SunxiVideoDecoder *d)
{
   if (!d->jobs)
      return;
   SunxiDecodeDrain(hDevice, d);
   util_queue_destroy(d->queue);
   for (unsigned i = 0; i < SUNXI_DEC_JOBS; i++) {
      util_queue_fence_destroy(&d->jobs[i].done);
      free(d->jobs[i].in.slices);
      free(d->jobs[i].in.mslices);
      free(d->jobs[i].in.bitstream);
   }
   free(d->jobs);
   free(d->queue);
   d->jobs = NULL;
   d->queue = NULL;
}

static bool
SunxiDecodeStart(SunxiVideoDecoder *d)
{
   if (d->jobs)
      return true;
   d->queue = static_cast<struct util_queue *>(calloc(1, sizeof(*d->queue)));
   SunxiDecodeJob *jobs = static_cast<SunxiDecodeJob *>(calloc(SUNXI_DEC_JOBS, sizeof(*jobs)));
   if (!d->queue || !jobs || !util_queue_init(d->queue, "sunxi-dec", SUNXI_DEC_JOBS, 1, 0, NULL)) {
      free(d->queue);
      free(jobs);
      d->queue = NULL;
      return false;
   }
   for (unsigned i = 0; i < SUNXI_DEC_JOBS; i++)
      util_queue_fence_init(&jobs[i].done);
   d->jobs = jobs;
   return true;
}

static void APIENTRY
VideoDecoderEndFrame(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HDECODE hDecode)
{
   Device *pDevice = CastDevice(hDevice);
   SunxiVideoDecoder *d = CastDecoder(hDecode);

   if (!d->in_frame)
      return;
   d->in_frame = false;

   SunxiDecoderOutputView *ov = d->target;
   d->target = NULL;
   if (SunxiDeviceLost(pDevice)) {
      SunxiReportDeviceLost(pDevice);
      return;
   }
   Resource *res = ov ? ov->resource : NULL;
   const bool nothing =
      (!d->dec && !d->hevc && !d->mpeg && !d->vp8 && !d->mjpeg && !d->mpeg4 && !d->vp9 && !d->vc1) || !res || !res->nv12 ||
      !res->resource || !d->have_pp ||
      !(d->mjpeg ? 1u : (d->mpeg || d->mpeg4 || d->vc1) ? d->mslice_count : d->slice_count) || !d->bitstream_size;
   if (nothing || !SunxiDecodeStart(d)) {
      AcquireSRWLockExclusive(&s_pendingLock);
      SunxiRecordStatus(d, SUNXI_DXVA_ERR, &d->status);
      ReleaseSRWLockExclusive(&s_pendingLock);
      if (d->failures++ < 8)
         sunxi_trace_printf("SUNXI_UMD[pid=%lu]: decode refused: %s (slice %u, %zu bytes)\n", GetCurrentProcessId(),
                            nothing ? "nothing to decode" : "no thread", ov ? ov->slice : 0u, d->bitstream_size);
      if (!nothing)
         SetError(hDevice, E_OUTOFMEMORY);
      return;
   }

   SunxiDecodeWaitTarget(pDevice, res, ov->slice);
   SunxiDecodeWaitImage(res->resource, -1, d);      /* another decoder on the same texture */

   SunxiDecodeJob *job = &d->jobs[d->next_job];
   d->next_job = (d->next_job + 1) % SUNXI_DEC_JOBS;
   SunxiDecodeHarvest(hDevice, d, job);             /* waits when the thread is that far behind */

   /* The picture's buffers go to the job, the job's to the next picture. */
   const SunxiVideoDecoder old = job->in;
   job->in = *d;
   d->slices = old.slices;
   d->slice_cap = old.slice_cap;
   d->mslices = old.mslices;
   d->mslice_cap = old.mslice_cap;
   d->bitstream = old.bitstream;
   d->bitstream_cap = old.bitstream_cap;
   job->owner = d;
   job->image = NULL;
   pipe_resource_reference(&job->image, res->resource);
   job->slices = MIN2(res->nv12_slices, SUNXI_DEC_MAX_SURFACES);
   job->slice = ov->slice;
   job->result = SUNXI_DXVA_ERR;
   job->us = 0;
   job->used = true;

   /* A texture used in ways that nobody waits for, or a view of the slice
    * that is bound already and that the next draw may read: decoded now. */
   bool now = res->dec_full_wait || res->nv12_slices > 64u ||
              ((res->dec_used >> (ov->slice & 63u)) & 1u) != 0u;

   AcquireSRWLockExclusive(&s_pendingLock);
   for (;;) {
      job->entry = -1;
      for (unsigned i = 0; i < ARRAY_SIZE(s_pendingSlices) && job->entry < 0; i++) {
         if (!s_pendingSlices[i].image)
            job->entry = (int)i;
      }
      if (job->entry >= 0)
         break;
      SleepConditionVariableSRW(&s_pendingDone, &s_pendingLock, INFINITE, 0);
   }
   s_pendingSlices[job->entry].image = res->resource;
   s_pendingSlices[job->entry].slice = ov->slice;
   s_pendingSlices[job->entry].owner = d;
   InterlockedIncrement(&s_pendingCount);
   ReleaseSRWLockExclusive(&s_pendingLock);

   util_queue_add_job(d->queue, job, &job->done, SunxiDecodeRun, NULL, 0);
   if (now)
      SunxiDecodeHarvest(hDevice, d, job);
}


static HRESULT APIENTRY
VideoDecoderGetHandle(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HDECODE hDecode, HANDLE *pHandle)
{
   /* The handle is for content protection (authenticated channels). */
   if (pHandle)
      *pHandle = NULL;
   return E_NOTIMPL;
}


static SIZE_T APIENTRY
CalcPrivateVideoDecoderOutputViewSize(D3D10DDI_HDEVICE hDevice,
                                      const D3D11_1DDIARG_CREATEVIDEODECODEROUTPUTVIEW *pCreate)
{
   return sizeof(SunxiDecoderOutputView);
}


static HRESULT APIENTRY
CreateVideoDecoderOutputView(D3D10DDI_HDEVICE hDevice,
                             const D3D11_1DDIARG_CREATEVIDEODECODEROUTPUTVIEW *pCreate,
                             D3D11_1DDI_HVIDEODECODEROUTPUTVIEW hView,
                             D3D11_1DDI_HRTVIDEODECODEROUTPUTVIEW hRTView)
{
   SunxiDecoderOutputView *v = CastDecoderOutputView(hView);
   memset(v, 0, sizeof *v);

   Resource *res = CastResource(pCreate->hDrvResource);
   if (!res || !res->nv12 || !res->resource || pCreate->MipSlice != 0 ||
       pCreate->FirstArraySlice >= res->nv12_slices ||
       !(IsEqualGUID(pCreate->DecodeProfile, SunxiGuidH264VldNoFgt) || SunxiIsHevc(&pCreate->DecodeProfile) ||
         SunxiIsMpeg12(&pCreate->DecodeProfile) || SunxiIsVp8(&pCreate->DecodeProfile) ||
         SunxiIsMjpeg(&pCreate->DecodeProfile) || SunxiIsMpeg4(&pCreate->DecodeProfile) ||
         SunxiIsVp9(&pCreate->DecodeProfile) || SunxiIsVc1(&pCreate->DecodeProfile)))
      return E_INVALIDARG;
   /* P010 (16-bit samples) for HEVC Main 10, NV12 for every other profile. */
   if (res->nv12_bpc != (SunxiIsHevcMain10(&pCreate->DecodeProfile) ? 2u : 1u))
      return E_INVALIDARG;
   v->resource = res;
   v->slice = pCreate->FirstArraySlice;
   return S_OK;
}


static void APIENTRY
DestroyVideoDecoderOutputView(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEODECODEROUTPUTVIEW hView)
{
   memset(CastDecoderOutputView(hView), 0, sizeof(SunxiDecoderOutputView));
}


/*
 * ----------------------------------------------------------------------
 * Video processor: enumerator and capabilities.
 * ----------------------------------------------------------------------
 */

/* Values shared with deinterlacer_validate.h (kernel provider interface 1). */
enum {
   SunxiDiNv12 = 1,
   SunxiDiMotion = 3,
   SunxiDiTopFirst = 0x0001,
   SunxiDiTwoOutputs = 0x0004,
   SunxiDiResetHistory = 0x1000,
   SunxiDiResourceEngine = 1 << 14,
};

static bool
SunxiDiAvailable(Device *device, const D3D11_1DDI_VIDEO_PROCESSOR_CONTENT_DESC &desc)
{
   if (!pvr_native_owns_screen(device->pipe->screen))
      return false;
   SUNXI_GPU_ESC_ACCEL_DI_QUERY q = {};
   if (pvr_native_os_escape(SunxiGpuEscAccelDiQuery, &q, sizeof q) || !q.bound || q.abi != 1 ||
       !(q.modes & (1u << SunxiDiMotion)) || !(q.formats & (1u << SunxiDiNv12)) || !q.size_align)
      return false;
   return desc.InputWidth >= q.min_width && desc.InputWidth <= q.max_width &&
          desc.InputHeight >= q.min_height && desc.InputHeight <= q.max_height &&
          !(desc.InputWidth % q.size_align) && !(desc.InputHeight % q.size_align);
}

static bool
SunxiVideoWait(Device *device)
{
   struct pipe_fence_handle *fence = NULL;
   device->pipe->flush(device->pipe, &fence, 0);
   if (!fence)
      return false;
   bool done = device->pipe->screen->fence_finish(device->pipe->screen, NULL, fence, OS_TIMEOUT_INFINITE);
   device->pipe->screen->fence_reference(device->pipe->screen, &fence, NULL);
   return done;
}

static void
SunxiDiDestroy(Device *device, SunxiVideoProcessor *vp)
{
   if (vp->di_stream) {
      SUNXI_GPU_ESC_ACCEL_DI_CLOSE c = {};
      c.stream = vp->di_stream;
      (void)pvr_native_os_escape(SunxiGpuEscAccelDiClose, &c, sizeof c);
      vp->di_stream = 0;
   }
   for (unsigned f = 0; f < 2; f++) {
      for (unsigned p = 0; p < 2; p++) {
         if (vp->di_views[f][p]) {
            device->pipe->sampler_view_release(device->pipe, vp->di_views[f][p]);
            vp->di_views[f][p] = NULL;
         }
      }
      pipe_resource_reference(&vp->di_storage[f], NULL);
   }
   vp->di_valid = false;
}

static bool
SunxiDiCreate(Device *device, SunxiVideoProcessor *vp)
{
   SUNXI_GPU_ESC_ACCEL_DI_OPEN o = {};
   o.width = vp->desc.InputWidth;
   o.height = vp->desc.InputHeight;
   if (pvr_native_os_escape(SunxiGpuEscAccelDiOpen, &o, sizeof o) || !o.stream)
      return false;
   vp->di_stream = o.stream;
   for (unsigned f = 0; f < 2; f++) {
      /* The engine flag supports 32-bit linear allocations. The parent is
       * storage only, its R8/RG8 aliases describe the two NV12 planes. */
      struct pipe_resource t = {};
      t.target = PIPE_TEXTURE_2D;
      t.format = PIPE_FORMAT_B8G8R8A8_UNORM;
      t.width0 = align(o.width, 64) / 4;
      t.height0 = o.height * 3 / 2;
      t.depth0 = t.array_size = 1;
      t.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR;
      t.usage = PIPE_USAGE_DEFAULT;
      t.flags = SunxiDiResourceEngine;
      vp->di_storage[f] = device->pipe->screen->resource_create(device->pipe->screen, &t);
      uint32_t handle = 0;
      uint64_t bytes = 0;
      unsigned stride = 0;
      if (!vp->di_storage[f] ||
          !pvr_native_resource_bo_info(vp->di_storage[f], &handle, &bytes, &stride) ||
          stride < o.width || bytes < (uint64_t)stride * t.height0)
         goto fail;
      vp->di_output[f].bo = handle;
      vp->di_output[f].format = SunxiDiNv12;
      vp->di_output[f].pitch[0] = vp->di_output[f].pitch[1] = stride;
      vp->di_output[f].offset[1] = (uint64_t)stride * o.height;
      for (unsigned p = 0; p < 2; p++) {
         struct pipe_resource *plane = pvr_native_resource_alias(vp->di_storage[f],
            p ? (size_t)stride * o.height : 0, p ? PIPE_FORMAT_R8G8_UNORM : PIPE_FORMAT_R8_UNORM,
            p ? o.width / 2 : o.width, p ? o.height / 2 : o.height, stride);
         if (!plane)
            goto fail;
         struct pipe_sampler_view view;
         u_sampler_view_default_template(&view, plane, plane->format);
         vp->di_views[f][p] = device->pipe->create_sampler_view(device->pipe, plane, &view);
         pipe_resource_reference(&plane, NULL);
         if (!vp->di_views[f][p])
            goto fail;
      }
   }
   return true;
fail:
   SunxiDiDestroy(device, vp);
   return false;
}

static bool
SunxiDiSurface(SunxiVpInputView *view, unsigned width, unsigned height, SUNXI_GPU_ESC_DI_SURFACE *out)
{
   Resource *r = view ? view->resource : NULL;
   if (!r || !r->nv12 || r->nv12_bpc != 1 || !r->resource || view->mip ||
       view->slice >= r->nv12_slices || r->resource->width0 != width || r->nv12_height != height)
      return false;
   uint32_t handle = 0;
   uint64_t bytes = 0;
   unsigned stride = 0;
   if (!pvr_native_resource_bo_info(r->resource, &handle, &bytes, &stride) || stride < width)
      return false;
   const uint64_t slice_bytes = (uint64_t)stride * r->nv12_height * 3 / 2;
   const uint64_t offset = slice_bytes * view->slice;
   if (offset > bytes || slice_bytes > bytes - offset)
      return false;
   memset(out, 0, sizeof *out);
   out->bo = handle;
   out->format = SunxiDiNv12;
   out->offset[0] = offset;
   out->offset[1] = offset + (uint64_t)stride * r->nv12_height;
   out->pitch[0] = out->pitch[1] = stride;
   return true;
}

static bool
SunxiDiViews(Device *device, SunxiVideoProcessor *vp, const D3D11_1DDI_VIDEO_PROCESSOR_STREAM *ps,
             bool bottom_first, struct pipe_sampler_view *views[2])
{
   if (!vp->adaptive || !vp->di_stream || !ps->PastFrames || !ps->FutureFrames ||
       !ps->pPastSurfaces || !ps->pFutureSurfaces) {
      vp->di_valid = false;
      return false;
   }
   SUNXI_GPU_ESC_DI_SURFACE input[3] = {};
   SunxiVpInputView *iv[3] = { CastVpInputView(ps->pPastSurfaces[ps->PastFrames - 1]),
      CastVpInputView(ps->hInputSurface), CastVpInputView(ps->pFutureSurfaces[0]) };
   for (unsigned i = 0; i < 3; i++) {
      if (!SunxiDiSurface(iv[i], vp->desc.InputWidth, vp->desc.InputHeight, &input[i])) {
         vp->di_valid = false;
         return false;
      }
   }
   const unsigned field = ps->OutputIndex & 1u;
   const unsigned frame = ps->InputFrameOrField / 2u;
   /* Reuse only the other field of the same frame. A repeated field blt
    * may follow a rewrite of the input resource, so it is processed again. */
   const bool cached = vp->di_valid && vp->di_frame == frame && vp->di_bottom_first == bottom_first &&
                       !(vp->di_output_mask & (1u << field)) &&
                       !memcmp(vp->di_input, input, sizeof input);
   if (!cached) {
      /* Wait for prior GPU reads of our intermediate outputs and writes to
       * all inputs. The synchronous escape completes DI DMA before sampling. */
      if (!SunxiVideoWait(device)) {
         vp->di_valid = false;
         return false;
      }
      SUNXI_GPU_ESC_ACCEL_DI r = {};
      r.stream = vp->di_stream;
      r.mode = SunxiDiMotion;
      r.flags = SunxiDiTwoOutputs | (bottom_first ? 0u : SunxiDiTopFirst);
      if (!vp->di_valid || frame != vp->di_frame + 1u || vp->di_bottom_first != bottom_first)
         r.flags |= SunxiDiResetHistory;
      r.width = vp->desc.InputWidth;
      r.height = vp->desc.InputHeight;
      memcpy(r.surfaces, input, sizeof input);
      memcpy(r.surfaces + 3, vp->di_output, sizeof vp->di_output);
      if (pvr_native_os_escape(SunxiGpuEscAccelDi, &r, sizeof r) || r.check) {
         vp->di_valid = false;
         return false;
      }
      memcpy(vp->di_input, input, sizeof input);
      vp->di_frame = frame;
      vp->di_bottom_first = bottom_first;
      vp->di_output_mask = 0;
      vp->di_valid = true;
   }
   vp->di_output_mask |= 1u << field;
   views[0] = vp->di_views[field][0];
   views[1] = vp->di_views[field][1];
   return true;
}


static SIZE_T APIENTRY
CalcPrivateVideoProcessorEnumSize(D3D10DDI_HDEVICE hDevice,
                                  const D3D11_1DDIARG_CREATEVIDEOPROCESSORENUM *pCreate)
{
   return sizeof(SunxiVideoProcessorEnum);
}


static HRESULT APIENTRY
CreateVideoProcessorEnum(D3D10DDI_HDEVICE hDevice, const D3D11_1DDIARG_CREATEVIDEOPROCESSORENUM *pCreate,
                         D3D11_1DDI_HVIDEOPROCESSORENUM hEnum, D3D11_1DDI_HRTVIDEOPROCESSORENUM hRTEnum)
{
   SunxiVideoProcessorEnum *e = CastVpEnum(hEnum);
   memset(e, 0, sizeof *e);
   const D3D11_1DDI_VIDEO_PROCESSOR_CONTENT_DESC *desc = &pCreate->Desc;
   /* Textures are at most 8K on the GPU. */
   if (!desc->InputWidth || !desc->InputHeight || !desc->OutputWidth || !desc->OutputHeight ||
       desc->InputWidth > 8192 || desc->InputHeight > 8192 ||
       desc->OutputWidth > 8192 || desc->OutputHeight > 8192)
      return E_INVALIDARG;
   e->desc = *desc;
   e->adaptive = SunxiDiAvailable(CastDevice(hDevice), *desc);
   return S_OK;
}


static void APIENTRY
DestroyVideoProcessorEnum(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSORENUM hEnum)
{
}


static void APIENTRY
CheckVideoProcessorFormat(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSORENUM hEnum,
                          DXGI_FORMAT Format, UINT *pSupported)
{
   switch (Format) {
   case DXGI_FORMAT_NV12:
      *pSupported = D3D11_1DDI_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT |
                    D3D11_1DDI_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT;
      break;
   case DXGI_FORMAT_P010:   /* same layout, 16-bit samples (nv12_bpc 2) */
      *pSupported = D3D11_1DDI_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT;
      break;
   case DXGI_FORMAT_B8G8R8A8_UNORM:
   case DXGI_FORMAT_R8G8B8A8_UNORM:
      *pSupported = D3D11_1DDI_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT |
                    D3D11_1DDI_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT;
      break;
   case DXGI_FORMAT_B8G8R8X8_UNORM:
      *pSupported = D3D11_1DDI_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT;
      break;
   default:
      *pSupported = 0;
      break;
   }
}


static void APIENTRY
GetVideoProcessorCaps(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSORENUM hEnum,
                      D3D11_1DDI_VIDEO_PROCESSOR_CAPS *pCaps)
{
   memset(pCaps, 0, sizeof *pCaps);
   /* What the blt does: the YCbCr matrix and nominal range of the input,
    * the RGB range of input and output. */
   pCaps->DeviceCaps = D3D11_1DDI_VIDEO_PROCESSOR_DEVICE_CAPS_RGB_RANGE_CONVERSION |
                       D3D11_1DDI_VIDEO_PROCESSOR_DEVICE_CAPS_YCbCr_MATRIX_CONVERSION |
                       D3D11_1DDI_VIDEO_PROCESSOR_DEVICE_CAPS_NOMINAL_RANGE;
   pCaps->FeatureCaps = D3D11_1DDI_VIDEO_PROCESSOR_FEATURE_CAPS_ALPHA_FILL |
                        D3D11_1DDI_VIDEO_PROCESSOR_FEATURE_CAPS_ROTATION;
   pCaps->FilterCaps = 0;
   pCaps->InputFormatCaps = 0;
   pCaps->AutoStreamCaps = 0;
   pCaps->StereoCaps = 0;
   pCaps->RateConversionCapsCount = CastVpEnum(hEnum)->adaptive ? 2 : 1;
   pCaps->MaxInputStreams = 1;
   pCaps->MaxStreamStates = SUNXI_VP_MAX_STREAMS;
}


/* One rate conversion: no frame rate change, bob for interlaced input. */
static void APIENTRY
GetVideoProcessorRateConversionCaps(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSORENUM hEnum,
                                    UINT Index, D3D11_1DDI_VIDEO_PROCESSOR_RATE_CONVERSION_CAPS *pCaps)
{
   memset(pCaps, 0, sizeof *pCaps);
   if (Index == 1 && CastVpEnum(hEnum)->adaptive) {
      pCaps->PastFrames = pCaps->FutureFrames = 1;
      pCaps->ConversionCaps = D3D11_1DDI_VIDEO_PROCESSOR_CONVERSION_CAPS_DEINTERLACE_ADAPTIVE |
                              D3D11_1DDI_VIDEO_PROCESSOR_CONVERSION_CAPS_DEINTERLACE_BOB;
      return;
   }
   if (Index != 0)
      return;
   pCaps->PastFrames = 0;
   pCaps->FutureFrames = 0;
   pCaps->ConversionCaps = D3D11_1DDI_VIDEO_PROCESSOR_CONVERSION_CAPS_DEINTERLACE_BOB;
   pCaps->ITelecineCaps = 0;
   pCaps->CustomRateCount = 0;
}


static void APIENTRY
GetVideoProcessorCustomRate(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSORENUM hEnum,
                            UINT RateConversionIndex, UINT CustomRateIndex,
                            D3D11_1DDI_VIDEO_PROCESSOR_CUSTOM_RATE *pRate)
{
   /* CustomRateCount is 0: never asked for. */
   memset(pRate, 0, sizeof *pRate);
}


static void APIENTRY
GetVideoProcessorFilterRange(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSORENUM hEnum,
                             D3D11_1DDI_VIDEO_PROCESSOR_FILTER Filter,
                             D3D11_1DDI_VIDEO_PROCESSOR_FILTER_RANGE *pRange)
{
   /* FilterCaps is 0: no filter has a range. */
   memset(pRange, 0, sizeof *pRange);
}


/*
 * ----------------------------------------------------------------------
 * Video processor: object and state.
 * ----------------------------------------------------------------------
 */

static SIZE_T APIENTRY
CalcPrivateVideoProcessorSize(D3D10DDI_HDEVICE hDevice, const D3D11_1DDIARG_CREATEVIDEOPROCESSOR *pCreate)
{
   return sizeof(SunxiVideoProcessor);
}


static HRESULT APIENTRY
CreateVideoProcessor(D3D10DDI_HDEVICE hDevice, const D3D11_1DDIARG_CREATEVIDEOPROCESSOR *pCreate,
                     D3D11_1DDI_HVIDEOPROCESSOR hProcessor, D3D11_1DDI_HRTVIDEOPROCESSOR hRTProcessor)
{
   LOG_ENTRYPOINT();

   SunxiVideoProcessor *vp = CastVp(hProcessor);
   memset(vp, 0, sizeof *vp);
   SunxiVideoProcessorEnum *e = CastVpEnum(pCreate->hVideoProcessorEnum);
   if (!e || pCreate->RateConversionCapsIndex > (e->adaptive ? 1u : 0u))
      return E_INVALIDARG;
   vp->desc = e->desc;
   vp->adaptive = pCreate->RateConversionCapsIndex == 1;
   if (vp->adaptive && !SunxiDiCreate(CastDevice(hDevice), vp))
      return E_OUTOFMEMORY;
   /* D3D11 defaults: opaque black background, full range RGB output. */
   vp->bg.RGBA.A = 1.0f;
   vp->alpha_fill = D3D11_1DDI_VIDEO_PROCESSOR_ALPHA_FILL_MODE_OPAQUE;
   for (unsigned i = 0; i < SUNXI_VP_MAX_STREAMS; i++) {
      vp->streams[i].frame_format = D3D11_1DDI_VIDEO_FRAME_FORMAT_PROGRESSIVE;
      vp->streams[i].alpha = 1.0f;
      vp->streams[i].rotation = D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_IDENTITY;
   }
   return S_OK;
}


static void APIENTRY
DestroyVideoProcessor(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor)
{
   SunxiDiDestroy(CastDevice(hDevice), CastVp(hProcessor));
}


static SunxiVpStream *
SunxiStream(D3D11_1DDI_HVIDEOPROCESSOR hProcessor, UINT StreamIndex)
{
   SunxiVideoProcessor *vp = CastVp(hProcessor);
   return vp && StreamIndex < SUNXI_VP_MAX_STREAMS ? &vp->streams[StreamIndex] : NULL;
}


static void APIENTRY
VideoProcessorSetOutputTargetRect(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                  BOOL Enable, const RECT *pRect)
{
   SunxiVideoProcessor *vp = CastVp(hProcessor);
   vp->target_rect_enable = Enable && pRect;
   if (vp->target_rect_enable)
      vp->target_rect = *pRect;
}


static void APIENTRY
VideoProcessorSetOutputBackgroundColor(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                       BOOL YCbCr, const D3D11_1DDI_VIDEO_COLOR *pColor)
{
   SunxiVideoProcessor *vp = CastVp(hProcessor);
   if (!pColor)
      return;
   vp->bg_ycbcr = YCbCr != FALSE;
   vp->bg = *pColor;
}


static void APIENTRY
VideoProcessorSetOutputColorSpace(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                  const D3D11_1DDI_VIDEO_PROCESSOR_COLOR_SPACE *pColorSpace)
{
   if (pColorSpace) {
      CastVp(hProcessor)->out_cs = *pColorSpace;
      CastVp(hProcessor)->out_cs_set = true;
   }
}


static void APIENTRY
VideoProcessorSetOutputAlphaFillMode(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                     D3D11_1DDI_VIDEO_PROCESSOR_ALPHA_FILL_MODE Mode, UINT StreamIndex)
{
   /* SOURCE_STREAM names a stream; there is only stream 0. */
   CastVp(hProcessor)->alpha_fill = Mode;
}


static void APIENTRY
VideoProcessorSetOutputConstriction(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                    BOOL Enable, SIZE Size)
{
   /* No FEATURE_CAPS_CONSTRICTION: ignored. */
}


static void APIENTRY
VideoProcessorSetOutputStereoMode(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                  BOOL Enable)
{
   /* No FEATURE_CAPS_STEREO: ignored. */
}


static HRESULT APIENTRY
VideoProcessorSetOutputExtension(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                 const GUID *pExtensionGuid, UINT DataSize, void *pData)
{
   return E_NOTIMPL;
}


static HRESULT APIENTRY
VideoProcessorGetOutputExtension(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                 const GUID *pExtensionGuid, UINT DataSize, void *pData)
{
   return E_NOTIMPL;
}


static void APIENTRY
VideoProcessorSetStreamFrameFormat(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                   UINT StreamIndex, D3D11_1DDI_VIDEO_FRAME_FORMAT Format)
{
   SunxiVpStream *s = SunxiStream(hProcessor, StreamIndex);
   if (s)
      s->frame_format = Format;
}


static void APIENTRY
VideoProcessorSetStreamColorSpace(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                  UINT StreamIndex, const D3D11_1DDI_VIDEO_PROCESSOR_COLOR_SPACE *pColorSpace)
{
   SunxiVpStream *s = SunxiStream(hProcessor, StreamIndex);
   if (s && pColorSpace) {
      s->cs = *pColorSpace;
      s->cs_set = true;
   }
}


static void APIENTRY
VideoProcessorSetStreamOutputRate(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                  UINT StreamIndex, D3D11_1DDI_VIDEO_PROCESSOR_OUTPUT_RATE Rate,
                                  BOOL RepeatFrame, const DXGI_RATIONAL *pCustomRate)
{
   /* No frame rate conversion: every blt shows the frame or field asked for. */
}


static void APIENTRY
VideoProcessorSetStreamSourceRect(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                  UINT StreamIndex, BOOL Enable, const RECT *pRect)
{
   SunxiVpStream *s = SunxiStream(hProcessor, StreamIndex);
   if (!s)
      return;
   s->src_rect_enable = Enable && pRect;
   if (s->src_rect_enable)
      s->src_rect = *pRect;
}


static void APIENTRY
VideoProcessorSetStreamDestRect(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                UINT StreamIndex, BOOL Enable, const RECT *pRect)
{
   SunxiVpStream *s = SunxiStream(hProcessor, StreamIndex);
   if (!s)
      return;
   s->dst_rect_enable = Enable && pRect;
   if (s->dst_rect_enable)
      s->dst_rect = *pRect;
}


static void APIENTRY
VideoProcessorSetStreamAlpha(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                             UINT StreamIndex, BOOL Enable, FLOAT Alpha)
{
   /* Kept for ALPHA_FILL_MODE_SOURCE_STREAM; there is no planar alpha
    * blending (no FEATURE_CAPS_ALPHA_STREAM). */
   SunxiVpStream *s = SunxiStream(hProcessor, StreamIndex);
   if (!s)
      return;
   s->alpha_enable = Enable != FALSE;
   s->alpha = CLAMP(Alpha, 0.0f, 1.0f);
}


static void APIENTRY
VideoProcessorSetStreamPalette(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                               UINT StreamIndex, UINT Count, const UINT *pEntries)
{
   /* No palettized input format. */
}


static void APIENTRY
VideoProcessorSetStreamPixelAspectRatio(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                        UINT StreamIndex, BOOL Enable,
                                        const DXGI_RATIONAL *pSourceRatio, const DXGI_RATIONAL *pDestRatio)
{
   /* No FEATURE_CAPS_PIXEL_ASPECT_RATIO: the rectangles define the scaling. */
}


static void APIENTRY
VideoProcessorSetStreamLumaKey(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                               UINT StreamIndex, BOOL Enable, FLOAT Lower, FLOAT Upper)
{
   /* No FEATURE_CAPS_LUMA_KEY: ignored. */
}


static void APIENTRY
VideoProcessorSetStreamStereoFormat(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                    UINT StreamIndex, BOOL Enable,
                                    D3D11_1DDI_VIDEO_PROCESSOR_STEREO_FORMAT Format,
                                    BOOL LeftViewFrame0, BOOL BaseViewFrame0,
                                    D3D11_1DDI_VIDEO_PROCESSOR_STEREO_FLIP_MODE FlipMode, int MonoOffset)
{
   /* No FEATURE_CAPS_STEREO: ignored. */
}


static void APIENTRY
VideoProcessorSetStreamAutoProcessingMode(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                          UINT StreamIndex, BOOL Enable)
{
   /* AutoStreamCaps is 0: there is no automatic processing to switch. */
}


static void APIENTRY
VideoProcessorSetStreamFilter(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                              UINT StreamIndex, D3D11_1DDI_VIDEO_PROCESSOR_FILTER Filter,
                              BOOL Enable, int Level)
{
   /* FilterCaps is 0: ignored. */
}


static HRESULT APIENTRY
VideoProcessorSetStreamExtension(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                 UINT StreamIndex, const GUID *pExtensionGuid, UINT DataSize, void *pData)
{
   return E_NOTIMPL;
}


static HRESULT APIENTRY
VideoProcessorGetStreamExtension(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                 UINT StreamIndex, const GUID *pExtensionGuid, UINT DataSize, void *pData)
{
   return E_NOTIMPL;
}


static void APIENTRY
VideoProcessorSetStreamRotation(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                                UINT StreamIndex, BOOL Enable, D3D11_1DDI_VIDEO_PROCESSOR_ROTATION Rotation)
{
   SunxiVpStream *s = SunxiStream(hProcessor, StreamIndex);
   if (!s)
      return;
   s->rotation = Enable && (unsigned)Rotation <= D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_270 ?
                 Rotation : D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_IDENTITY;
}


/*
 * ----------------------------------------------------------------------
 * Video processor: input and output views.
 * ----------------------------------------------------------------------
 */

static SIZE_T APIENTRY
CalcPrivateVideoProcessorInputViewSize(D3D10DDI_HDEVICE hDevice,
                                       const D3D11_1DDIARG_CREATEVIDEOPROCESSORINPUTVIEW *pCreate)
{
   return sizeof(SunxiVpInputView);
}


static HRESULT APIENTRY
CreateVideoProcessorInputView(D3D10DDI_HDEVICE hDevice,
                              const D3D11_1DDIARG_CREATEVIDEOPROCESSORINPUTVIEW *pCreate,
                              D3D11_1DDI_HVIDEOPROCESSORINPUTVIEW hView,
                              D3D11_1DDI_HRTVIDEOPROCESSORINPUTVIEW hRTView)
{
   SunxiVpInputView *v = CastVpInputView(hView);
   memset(v, 0, sizeof *v);

   Resource *res = CastResource(pCreate->hDrvResource);
   if (!res || !res->resource || res->buffer)
      return E_INVALIDARG;
   if (res->nv12) {
      if (pCreate->MipSlice != 0 || pCreate->FirstArraySlice >= res->nv12_slices)
         return E_INVALIDARG;
   } else {
      const struct pipe_resource *r = res->resource;
      if ((r->target != PIPE_TEXTURE_2D && r->target != PIPE_TEXTURE_2D_ARRAY) ||
          pCreate->MipSlice > r->last_level || pCreate->FirstArraySlice >= r->array_size ||
          r->nr_samples > 1 || util_format_is_depth_or_stencil(r->format) ||
          util_format_is_compressed(r->format))
         return E_INVALIDARG;
   }
   v->resource = res;
   v->slice = pCreate->FirstArraySlice;
   v->mip = pCreate->MipSlice;
   return S_OK;
}


static void APIENTRY
DestroyVideoProcessorInputView(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSORINPUTVIEW hView)
{
   struct pipe_context *pipe = CastPipeContext(hDevice);
   SunxiVpInputView *v = CastVpInputView(hView);
   for (unsigned m = 0; m < 3; m++) {
      for (unsigned p = 0; p < 2; p++) {
         if (v->views[m][p])
            pipe->sampler_view_release(pipe, v->views[m][p]);
      }
   }
   for (unsigned f = 0; f < 2; f++) {
      for (unsigned p = 0; p < 2; p++)
         pipe_resource_reference(&v->fields[f][p], NULL);
   }
   memset(v, 0, sizeof *v);
}


static SIZE_T APIENTRY
CalcPrivateVideoProcessorOutputViewSize(D3D10DDI_HDEVICE hDevice,
                                        const D3D11_1DDIARG_CREATEVIDEOPROCESSOROUTPUTVIEW *pCreate)
{
   return sizeof(SunxiVpOutputView);
}


static HRESULT APIENTRY
CreateVideoProcessorOutputView(D3D10DDI_HDEVICE hDevice,
                               const D3D11_1DDIARG_CREATEVIDEOPROCESSOROUTPUTVIEW *pCreate,
                               D3D11_1DDI_HVIDEOPROCESSOROUTPUTVIEW hView,
                               D3D11_1DDI_HRTVIDEOPROCESSOROUTPUTVIEW hRTView)
{
   SunxiVpOutputView *v = CastVpOutputView(hView);
   memset(v, 0, sizeof *v);

   Device *pDevice = CastDevice(hDevice);
   struct pipe_screen *screen = pDevice->pipe->screen;
   Resource *res = CastResource(pCreate->hDrvResource);
   if (!res || !res->resource || res->buffer)
      return E_INVALIDARG;
   if (res->nv12) {
      res->dec_full_wait = true;
      SunxiDecodeWait(res, -1);
      /* Drawn plane by plane (VideoProcessorBlt). A browser scales video
       * into an NV12 swap chain when the screen takes NV12 overlays, and
       * gives up its whole GPU process when it gets no view of the buffer. */
      if (res->nv12_bpc != 1u || pCreate->MipSlice || pCreate->FirstArraySlice >= res->nv12_slices)
         return E_INVALIDARG;
      v->resource = res;
      v->slice = pCreate->FirstArraySlice;
      return S_OK;
   }
   const struct pipe_resource *r = res->resource;
   if ((r->target != PIPE_TEXTURE_2D && r->target != PIPE_TEXTURE_2D_ARRAY) ||
       pCreate->MipSlice > r->last_level || pCreate->FirstArraySlice >= r->array_size ||
       r->nr_samples > 1 ||
       !screen->is_format_supported(screen, r->format, r->target, 0, 0, PIPE_BIND_RENDER_TARGET))
      return E_INVALIDARG;
   v->resource = res;
   v->mip = pCreate->MipSlice;
   v->slice = pCreate->FirstArraySlice;
   return S_OK;
}


static void APIENTRY
DestroyVideoProcessorOutputView(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOROUTPUTVIEW hView)
{
   memset(CastVpOutputView(hView), 0, sizeof(SunxiVpOutputView));
}


/* The blt waits for nothing it reads: GPU work is ordered in the context. */
static void APIENTRY
VideoProcessorInputViewReadAfterWriteHazard(D3D10DDI_HDEVICE hDevice,
                                            D3D11_1DDI_HVIDEOPROCESSORINPUTVIEW hView,
                                            D3D10DDI_HRESOURCE hResource)
{
}


/*
 * ----------------------------------------------------------------------
 * Video processor: drawing.
 * ----------------------------------------------------------------------
 */

static void *
SunxiVideoShader(Device *pDevice, struct ureg_program *ureg, mesa_shader_stage stage)
{
   ureg_END(ureg);
   unsigned nr_tokens = 0;
   const struct tgsi_token *tokens = ureg_get_tokens(ureg, &nr_tokens);
   ureg_destroy(ureg);
   if (!tokens)
      return NULL;
   struct pipe_shader_state state;
   memset(&state, 0, sizeof state);
   state.tokens = tokens;
   /* The frontend's TGSI path: translated to NIR for the PowerVR driver. */
   void *handle = CreateShaderState(pDevice, stage, &state);
   ureg_free_tokens(tokens);
   return handle;
}


/* The vertex shader: position and the four other attributes passed on. */
static void *
SunxiVideoMakeVs(Device *pDevice)
{
   struct ureg_program *ureg = ureg_create(MESA_SHADER_VERTEX);
   if (!ureg)
      return NULL;
   for (unsigned i = 0; i < 5; i++) {
      struct ureg_src in = ureg_DECL_vs_input(ureg, i);
      struct ureg_dst out = i == 0 ? ureg_DECL_output(ureg, TGSI_SEMANTIC_POSITION, 0) :
                                     ureg_DECL_output(ureg, TGSI_SEMANTIC_GENERIC, i - 1);
      ureg_MOV(ureg, out, in);
   }
   return SunxiVideoShader(pDevice, ureg, MESA_SHADER_VERTEX);
}


static void
SunxiVideoSample(struct ureg_program *ureg, struct ureg_dst dst, struct ureg_src coord, unsigned unit)
{
   struct ureg_src src[3];
   src[0] = coord;
   src[1] = ureg_DECL_sampler_view(ureg, unit, TGSI_TEXTURE_2D, TGSI_RETURN_TYPE_FLOAT,
                                   TGSI_RETURN_TYPE_FLOAT, TGSI_RETURN_TYPE_FLOAT,
                                   TGSI_RETURN_TYPE_FLOAT);
   src[2] = ureg_DECL_sampler(ureg, unit);
   ureg_insn(ureg, TGSI_OPCODE_SAMPLE, &dst, 1, src, 3, 0);
}


/*
 * The pixel shaders. nv12: luma from unit 0 (R8), chroma from unit 1
 * (R8G8); otherwise RGB(A) from unit 0. Both take the colour through the
 * matrix of the vertices (rgb = row . (in, 1)) and the alpha as
 * texture alpha * tc.z + tc.w (the luma view's alpha is 1).
 */
static void *
SunxiVideoMakeFs(Device *pDevice, bool nv12)
{
   struct ureg_program *ureg = ureg_create(MESA_SHADER_FRAGMENT);
   if (!ureg)
      return NULL;
   struct ureg_src tc = ureg_DECL_fs_input(ureg, TGSI_SEMANTIC_GENERIC, 0, TGSI_INTERPOLATE_PERSPECTIVE);
   struct ureg_src m[3];
   for (unsigned i = 0; i < 3; i++)
      m[i] = ureg_DECL_fs_input(ureg, TGSI_SEMANTIC_GENERIC, 1 + i, TGSI_INTERPOLATE_CONSTANT);
   struct ureg_dst out = ureg_DECL_output(ureg, TGSI_SEMANTIC_COLOR, 0);
   struct ureg_dst t0 = ureg_DECL_temporary(ureg);
   struct ureg_dst t1 = ureg_DECL_temporary(ureg);
   struct ureg_dst v = ureg_DECL_temporary(ureg);

   SunxiVideoSample(ureg, t0, tc, 0);
   if (nv12) {
      SunxiVideoSample(ureg, t1, tc, 1);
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
   return SunxiVideoShader(pDevice, ureg, MESA_SHADER_FRAGMENT);
}


/* The background: the colour the vertices carry in tc. */
static void *
SunxiVideoMakeFillFs(Device *pDevice)
{
   struct ureg_program *ureg = ureg_create(MESA_SHADER_FRAGMENT);
   if (!ureg)
      return NULL;
   struct ureg_src color = ureg_DECL_fs_input(ureg, TGSI_SEMANTIC_GENERIC, 0, TGSI_INTERPOLATE_CONSTANT);
   struct ureg_dst out = ureg_DECL_output(ureg, TGSI_SEMANTIC_COLOR, 0);
   ureg_MOV(ureg, ureg_saturate(out), color);
   return SunxiVideoShader(pDevice, ureg, MESA_SHADER_FRAGMENT);
}


void
SunxiVideoDestroyDevice(Device *pDevice)
{
   SunxiVideoDevice *v = pDevice->video;
   if (!v)
      return;
   struct pipe_context *pipe = pDevice->pipe;
   if (v->vs)
      pipe->delete_vs_state(pipe, v->vs);
   if (v->fs_nv12)
      pipe->delete_fs_state(pipe, v->fs_nv12);
   if (v->fs_rgb)
      pipe->delete_fs_state(pipe, v->fs_rgb);
   if (v->fs_fill)
      pipe->delete_fs_state(pipe, v->fs_fill);
   if (v->sampler)
      pipe->delete_sampler_state(pipe, v->sampler);
   if (v->rast)
      pipe->delete_rasterizer_state(pipe, v->rast);
   if (v->dsa)
      pipe->delete_depth_stencil_alpha_state(pipe, v->dsa);
   if (v->blend_rgba)
      pipe->delete_blend_state(pipe, v->blend_rgba);
   if (v->blend_rgb)
      pipe->delete_blend_state(pipe, v->blend_rgb);
   pipe_resource_reference(&v->vbuf, NULL);
   free(v);
   pDevice->video = NULL;
}


/* The processor's shaders and states, made at the first blt. */
static SunxiVideoDevice *
SunxiVideoGet(Device *pDevice)
{
   if (pDevice->video)
      return pDevice->video;

   struct pipe_context *pipe = pDevice->pipe;
   SunxiVideoDevice *v = static_cast<SunxiVideoDevice *>(calloc(1, sizeof(SunxiVideoDevice)));
   if (!v)
      return NULL;
   pDevice->video = v;

   v->vs = SunxiVideoMakeVs(pDevice);
   v->fs_nv12 = SunxiVideoMakeFs(pDevice, true);
   v->fs_rgb = SunxiVideoMakeFs(pDevice, false);
   v->fs_fill = SunxiVideoMakeFillFs(pDevice);

   struct pipe_sampler_state sampler;
   memset(&sampler, 0, sizeof sampler);
   sampler.wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   sampler.wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   sampler.wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   sampler.min_img_filter = PIPE_TEX_FILTER_LINEAR;
   sampler.mag_img_filter = PIPE_TEX_FILTER_LINEAR;
   sampler.min_mip_filter = PIPE_TEX_MIPFILTER_NONE;
   v->sampler = pipe->create_sampler_state(pipe, &sampler);

   /* As the frontend's rasterizer states (Rasterizer.cpp), no culling, no
    * scissor. */
   struct pipe_rasterizer_state rast;
   memset(&rast, 0, sizeof rast);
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
   v->rast = pipe->create_rasterizer_state(pipe, &rast);

   struct pipe_depth_stencil_alpha_state dsa;
   memset(&dsa, 0, sizeof dsa);
   v->dsa = pipe->create_depth_stencil_alpha_state(pipe, &dsa);

   struct pipe_blend_state blend;
   memset(&blend, 0, sizeof blend);
   blend.rt[0].colormask = PIPE_MASK_RGBA;
   v->blend_rgba = pipe->create_blend_state(pipe, &blend);
   /* ALPHA_FILL_MODE_DESTINATION: the target keeps its alpha. */
   blend.rt[0].colormask = PIPE_MASK_RGB;
   v->blend_rgb = pipe->create_blend_state(pipe, &blend);

   if (!v->vs || !v->fs_nv12 || !v->fs_rgb || !v->fs_fill || !v->sampler || !v->rast || !v->dsa ||
       !v->blend_rgba || !v->blend_rgb) {
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: video processor states failed: vs=%p fs=%p/%p/%p\n",
                         GetCurrentProcessId(), v->vs, v->fs_nv12, v->fs_rgb, v->fs_fill);
      SunxiVideoDestroyDevice(pDevice);
      return NULL;
   }
   return v;
}


/*
 * rgb = M (y, cb, cr, 1) for YCbCr of the given matrix and nominal range
 * into RGB of the given range (studio: 16..235).
 */
static void
SunxiYCbCrMatrix(bool bt709, bool full_range_in, bool studio_out, float m[3][4])
{
   const float kr = bt709 ? 0.2126f : 0.299f;
   const float kb = bt709 ? 0.0722f : 0.114f;
   const float kg = 1.0f - kr - kb;
   /* Y' = sy (Y - oy), C' = sc (C - oc) */
   const float sy = full_range_in ? 1.0f : 255.0f / 219.0f;
   const float oy = full_range_in ? 0.0f : 16.0f / 255.0f;
   const float sc = full_range_in ? 1.0f : 255.0f / 224.0f;
   const float oc = 128.0f / 255.0f;
   const float k[3][3] = {
      { 1.0f, 0.0f, 2.0f * (1.0f - kr) },
      { 1.0f, -2.0f * kb * (1.0f - kb) / kg, -2.0f * kr * (1.0f - kr) / kg },
      { 1.0f, 2.0f * (1.0f - kb), 0.0f },
   };
   const float os = studio_out ? 219.0f / 255.0f : 1.0f;
   const float oo = studio_out ? 16.0f / 255.0f : 0.0f;
   for (unsigned r = 0; r < 3; r++) {
      const float a0 = k[r][0] * sy * os;
      const float a1 = k[r][1] * sc * os;
      const float a2 = k[r][2] * sc * os;
      m[r][0] = a0;
      m[r][1] = a1;
      m[r][2] = a2;
      m[r][3] = oo - (a0 * oy + a1 * oc + a2 * oc);
   }
}


/* rgb = M (r, g, b, 1): RGB range conversion (studio: 16..235). */
static void
SunxiRgbMatrix(bool studio_in, bool studio_out, float m[3][4])
{
   float s = 1.0f, o = 0.0f;
   if (studio_in && !studio_out) {
      s = 255.0f / 219.0f;
      o = -16.0f / 219.0f;
   } else if (!studio_in && studio_out) {
      s = 219.0f / 255.0f;
      o = 16.0f / 255.0f;
   }
   memset(m, 0, sizeof(float) * 12);
   for (unsigned r = 0; r < 3; r++) {
      m[r][r] = s;
      m[r][3] = o;
   }
}


/* rgb (0..1, full range) -> Y'CbCr of the given matrix and nominal range. */
static void
SunxiRgbToYCbCr(bool bt709, bool full_range, float k[3][4])
{
   const float kr = bt709 ? 0.2126f : 0.299f;
   const float kb = bt709 ? 0.0722f : 0.114f;
   const float kg = 1.0f - kr - kb;
   const float sy = full_range ? 1.0f : 219.0f / 255.0f;
   const float oy = full_range ? 0.0f : 16.0f / 255.0f;
   const float sc = full_range ? 1.0f : 224.0f / 255.0f;
   const float cb = sc / (2.0f * (1.0f - kb)), cr = sc / (2.0f * (1.0f - kr));
   const float rows[3][4] = {
      { kr * sy, kg * sy, kb * sy, oy },
      { -kr * cb, -kg * cb, (1.0f - kb) * cb, 128.0f / 255.0f },
      { (1.0f - kr) * cr, -kg * cr, -kb * cr, 128.0f / 255.0f },
   };
   memcpy(k, rows, sizeof rows);
}


/* m = k m: what m makes of its input as rgb, as k's Y'CbCr. */
static void
SunxiMatrixThen(const float k[3][4], float m[3][4])
{
   float r[3][4];
   for (unsigned i = 0; i < 3; i++) {
      for (unsigned c = 0; c < 4; c++)
         r[i][c] = k[i][0] * m[0][c] + k[i][1] * m[1][c] + k[i][2] * m[2][c];
      r[i][3] += k[i][3];
   }
   memcpy(m, r, sizeof r);
}


static bool
SunxiRectEmpty(const RECT &r)
{
   return r.right <= r.left || r.bottom <= r.top;
}


static RECT
SunxiRectIntersect(const RECT &a, const RECT &b)
{
   RECT r;
   r.left = MAX2(a.left, b.left);
   r.top = MAX2(a.top, b.top);
   r.right = MIN2(a.right, b.right);
   r.bottom = MIN2(a.bottom, b.bottom);
   return r;
}


/* A quad of 4 vertices (triangle strip) covering rect of a W x H target. */
static void
SunxiQuad(SunxiVideoVertex *q, const RECT &rect, unsigned W, unsigned H)
{
   const float x0 = 2.0f * rect.left / W - 1.0f, x1 = 2.0f * rect.right / W - 1.0f;
   const float y0 = 1.0f - 2.0f * rect.top / H, y1 = 1.0f - 2.0f * rect.bottom / H;
   const float xs[4] = { x0, x1, x0, x1 };
   const float ys[4] = { y0, y0, y1, y1 };
   for (unsigned i = 0; i < 4; i++) {
      q[i].pos[0] = xs[i];
      q[i].pos[1] = ys[i];
      q[i].pos[2] = 0.0f;
      q[i].pos[3] = 1.0f;
   }
}


/*
 * The sampler views of an input for the frame (mode 0) or one field
 * (mode 1 top, 2 bottom; NV12 only). views[1] is NULL for RGB input.
 * False when the views cannot be made.
 */
static bool
SunxiInputViews(Device *pDevice, SunxiVpInputView *iv, unsigned mode, struct pipe_sampler_view *views[2])
{
   struct pipe_context *pipe = pDevice->pipe;
   Resource *res = iv->resource;

   views[0] = views[1] = NULL;
   if (!res || !res->resource)
      return false;

   if (!res->nv12) {
      /* A view that a rotation of the resource's identity left behind. */
      if (iv->views[0][0] && iv->views[0][0]->texture != res->resource) {
         pipe->sampler_view_release(pipe, iv->views[0][0]);
         iv->views[0][0] = NULL;
      }
      if (!iv->views[0][0]) {
         struct pipe_sampler_view templ;
         u_sampler_view_default_template(&templ, res->resource, res->resource->format);
         templ.target = PIPE_TEXTURE_2D;
         templ.u.tex.first_level = templ.u.tex.last_level = iv->mip;
         templ.u.tex.first_layer = templ.u.tex.last_layer = iv->slice;
         iv->views[0][0] = pipe->create_sampler_view(pipe, res->resource, &templ);
      }
      views[0] = iv->views[0][0];
      return views[0] != NULL;
   }

   for (unsigned p = 0; p < 2; p++) {
      if (iv->views[mode][p]) {
         views[p] = iv->views[mode][p];
         continue;
      }
      struct pipe_resource *plane = NULL;
      if (mode == 0) {
         plane = SunxiNv12Plane(res, iv->slice, p);
      } else {
         /* A field: every other row of the plane, as its own texture
          * (half the rows, twice the stride), sampled with the frame's
          * coordinates, which stretches it to the frame's height. */
         struct pipe_resource **field = &iv->fields[mode - 1][p];
         if (!*field && !iv->fields_failed) {
            struct pipe_resource *r = res->resource;
            uint32_t handle = 0;
            uint64_t size = 0;
            unsigned stride = 0;
            const unsigned h = res->nv12_height;
            unsigned rows = p == 0 ? h / 2 : h / 4;
            size_t offset = 0;
            if (rows && pvr_native_resource_bo_info(r, &handle, &size, &stride) && stride) {
               offset = (size_t)stride * h * 3 / 2 * iv->slice;
               if (p == 1)
                  offset += (size_t)stride * h;
               if (mode == 2)
                  offset += stride;
               /* The alias spans rows * 2 * stride bytes: the bottom field
                * of the last slice's chroma would end one row past the
                * BO. One row less is not visible. */
               rows = offset < size ?
                  (unsigned)MIN2((uint64_t)rows, (size - offset) / (2u * (uint64_t)stride)) : 0;
            } else {
               rows = 0;
            }
            if (rows) {
               *field = p == 0 ?
                  pvr_native_resource_alias(r, offset, res->nv12_bpc == 2u ? PIPE_FORMAT_R16_UNORM : PIPE_FORMAT_R8_UNORM,
                                            r->width0, rows, stride * 2) :
                  pvr_native_resource_alias(r, offset,
                                            res->nv12_bpc == 2u ? PIPE_FORMAT_R16G16_UNORM : PIPE_FORMAT_R8G8_UNORM,
                                            r->width0 / 2, rows, stride * 2);
            }
            if (!*field) {
               iv->fields_failed = true;
               sunxi_trace_printf("SUNXI_UMD[pid=%lu]: NV12 field views failed: interlaced video is woven\n",
                                  GetCurrentProcessId());
            }
         }
         plane = *field;
      }
      if (!plane)
         return false;
      struct pipe_sampler_view templ;
      u_sampler_view_default_template(&templ, plane, plane->format);
      iv->views[mode][p] = pipe->create_sampler_view(pipe, plane, &templ);
      if (!iv->views[mode][p])
         return false;
      views[p] = iv->views[mode][p];
   }
   return true;
}


/*
 * Bind back what the application had bound, from the Device's tracked
 * state (State.h) and the frontend's own binding functions.
 */
static void
SunxiVideoRestore(Device *pDevice, unsigned so_count)
{
   struct pipe_context *pipe = pDevice->pipe;

   pipe->set_framebuffer_state(pipe, &pDevice->fb);

   pipe->bind_vs_state(pipe, pDevice->vs_current);
   if (pDevice->gs_current)
      pipe->bind_gs_state(pipe, pDevice->gs_current);
   if (pDevice->bound_tes && pipe->bind_tcs_state && pipe->bind_tes_state) {
      pipe->bind_tcs_state(pipe, pDevice->bound_hs ? pDevice->bound_hs->handle : NULL);
      pipe->bind_tes_state(pipe, pDevice->bound_tes);
   }
   /* fs_current is the blt's shader: BindPixelShader binds the right one. */
   BindPixelShader(pDevice);
   BindShaderResources(pDevice, MESA_SHADER_FRAGMENT);
   BindSamplers(pDevice, MESA_SHADER_FRAGMENT);

   pipe->bind_rasterizer_state(pipe, pDevice->rast_current);
   BindBlendState(pDevice);
   pipe->set_sample_mask(pipe, pDevice->sample_mask);
   pipe->bind_depth_stencil_alpha_state(pipe, pDevice->dsa_current);
   pipe->set_viewport_states(pipe, 0, 1, &pDevice->viewport0);

   /* The input layout and vertex buffers go again with the next draw. */
   pDevice->velems_changed = true;
   pDevice->vbuffers_changed = true;

   if (so_count) {
      /* Appending: the targets go on where they stopped. */
      unsigned offsets[PIPE_MAX_SO_BUFFERS];
      for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++)
         offsets[i] = (unsigned)-1;
      pipe->set_stream_output_targets(pipe, so_count, pDevice->so_targets, offsets, MESA_PRIM_UNKNOWN);
   }
   if (pDevice->pPredicate && pipe->render_condition) {
      const enum pipe_render_cond_flag wait =
         pDevice->pPredicate->Flags & D3D10DDI_QUERY_MISCFLAG_PREDICATEHINT ?
         PIPE_RENDER_COND_NO_WAIT : PIPE_RENDER_COND_WAIT;
      pipe->render_condition(pipe, pDevice->pPredicate->handle, pDevice->PredicateValue, wait);
   }
}


/*
 * Draw quads (4 vertices each) into the output surface with the given pixel
 * shaders: quad i with fs[i] and views[i] (2 slots; NULL for none).
 */
static bool
SunxiVideoDraw(Device *pDevice, SunxiVideoDevice *v, const struct pipe_surface *surface,
               unsigned W, unsigned H, bool keep_dst_alpha,
               const SunxiVideoVertex *verts, unsigned quads,
               void *const *fs, struct pipe_sampler_view *(*views)[2])
{
   struct pipe_context *pipe = pDevice->pipe;

   /* The vertices, through the stream uploader: no stall on a buffer an
    * earlier blt still reads. */
   unsigned offset = 0;
   struct pipe_resource *vbuf = NULL;
   u_upload_data_ref(pipe->stream_uploader, 0, quads * 4 * sizeof(SunxiVideoVertex), 16, verts,
                     &offset, &vbuf);
   u_upload_unmap(pipe->stream_uploader);
   if (!vbuf)
      return false;
   /* Kept until the next blt: u_vbuf remembers the binding without a
    * reference until the application's next draw binds its own buffers. */
   pipe_resource_reference(&v->vbuf, NULL);
   v->vbuf = vbuf;

   /* Stream output and predication do not apply to the blt. */
   unsigned so_count = 0;
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++) {
      if (pDevice->so_targets[i])
         so_count = i + 1;
   }
   if (!pipe->set_stream_output_targets)
      so_count = 0;
   if (so_count)
      pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_UNKNOWN);
   if (pDevice->pPredicate && pipe->render_condition)
      pipe->render_condition(pipe, NULL, false, PIPE_RENDER_COND_WAIT);

   struct pipe_framebuffer_state fb;
   memset(&fb, 0, sizeof fb);
   fb.width = W;
   fb.height = H;
   fb.nr_cbufs = 1;
   fb.cbufs[0] = *surface;
   pipe->set_framebuffer_state(pipe, &fb);

   pipe->bind_vs_state(pipe, v->vs);
   if (pDevice->gs_current)
      pipe->bind_gs_state(pipe, NULL);
   if (pDevice->bound_tes && pipe->bind_tcs_state && pipe->bind_tes_state) {
      pipe->bind_tcs_state(pipe, NULL);
      pipe->bind_tes_state(pipe, NULL);
   }
   pipe->bind_rasterizer_state(pipe, v->rast);
   pipe->bind_blend_state(pipe, keep_dst_alpha ? v->blend_rgb : v->blend_rgba);
   pipe->set_sample_mask(pipe, ~0u);
   pipe->bind_depth_stencil_alpha_state(pipe, v->dsa);

   struct pipe_viewport_state vp;
   memset(&vp, 0, sizeof vp);
   vp.scale[0] = W / 2.0f;
   vp.scale[1] = -(H / 2.0f);
   vp.scale[2] = 1.0f;
   vp.translate[0] = W / 2.0f;
   vp.translate[1] = H / 2.0f;
   vp.translate[2] = 0.0f;
   vp.swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
   vp.swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
   vp.swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
   vp.swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   struct cso_velems_state velems;
   memset(&velems, 0, sizeof velems);
   velems.count = 5;
   for (unsigned i = 0; i < 5; i++) {
      velems.velems[i].src_offset = i * 16;
      velems.velems[i].src_format = PIPE_FORMAT_R32G32B32A32_FLOAT;
      velems.velems[i].vertex_buffer_index = 0;
      velems.velems[i].src_stride = sizeof(SunxiVideoVertex);
   }
   cso_set_vertex_elements(pDevice->cso, &velems);
   struct pipe_vertex_buffer vb;
   memset(&vb, 0, sizeof vb);
   vb.buffer.resource = vbuf;
   vb.buffer_offset = offset;
   cso_set_vertex_buffers(pDevice->cso, 1, &vb);

   void *samplers[2] = { v->sampler, v->sampler };
   pipe->bind_sampler_states(pipe, MESA_SHADER_FRAGMENT, 0, 2, samplers);
   for (unsigned q = 0; q < quads; q++) {
      pipe->bind_fs_state(pipe, fs[q]);
      pDevice->fs_current = fs[q];
      struct pipe_sampler_view *sv[2] = { views[q][0], views[q][1] };
      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 2, 0, sv);
      cso_draw_arrays(pDevice->cso, MESA_PRIM_TRIANGLE_STRIP, q * 4, 4);
   }

   SunxiVideoRestore(pDevice, so_count);
   return true;
}


/*
 * Draw stream 0 into the output view: the background over the target
 * rectangle wherever the stream's destination rectangle does not cover it,
 * then the stream.
 */
static HRESULT APIENTRY
VideoProcessorBlt(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                  D3D11_1DDI_HVIDEOPROCESSOROUTPUTVIEW hOutputView, UINT OutputFrame, UINT StreamCount,
                  const D3D11_1DDI_VIDEO_PROCESSOR_STREAM *pStreams)
{
   Device *pDevice = CastDevice(hDevice);
   SunxiVideoProcessor *vp = CastVp(hProcessor);
   LARGE_INTEGER vpT0 = {};
   QueryPerformanceCounter(&vpT0);
   const uint64_t vpSeqBefore = pvr_native_os_track_seq(0u);
   SunxiVpOutputView *ov = CastVpOutputView(hOutputView);

   if (SunxiDeviceLost(pDevice)) {
      SunxiReportDeviceLost(pDevice);
      return S_OK;
   }
   if (!vp || !ov || !ov->resource || !ov->resource->resource)
      return E_INVALIDARG;
   SunxiVideoDevice *v = SunxiVideoGet(pDevice);
   if (!v)
      return E_OUTOFMEMORY;

   /* The resource's current image: swap chain buffers change theirs. */
   Resource *dstRes = ov->resource;
   struct pipe_resource *dst = dstRes->resource;
   struct pipe_surface surface;
   memset(&surface, 0, sizeof surface);
   surface.texture = dst;
   surface.format = dst->format;
   surface.level = ov->mip;
   surface.first_layer = ov->slice;
   surface.last_layer = ov->slice;
   const bool dstNv12 = dstRes->nv12;
   const unsigned W = u_minify(dst->width0, ov->mip);
   const unsigned H = dstNv12 ? dstRes->nv12_height : u_minify(dst->height0, ov->mip);

   RECT full;
   full.left = 0;
   full.top = 0;
   full.right = (LONG)W;
   full.bottom = (LONG)H;
   const RECT target = vp->target_rect_enable ? SunxiRectIntersect(vp->target_rect, full) : full;
   if (SunxiRectEmpty(target))
      return S_OK;

   const D3D11_1DDI_VIDEO_PROCESSOR_COLOR_SPACE &ocs = vp->out_cs;
   /* An NV12 target takes no RGB: its colours are made as full range RGB and then turned. */
   const bool studio_out = ocs.RGB_Range != 0 && !dstNv12;
   bool out709 = vp->out_cs_set ? ocs.YCbCr_Matrix != 0 : H >= 720;
   bool outFull = vp->out_cs_set && ocs.Nominal_Range == D3D11_1DDI_VIDEO_PROCESSOR_NOMINAL_RANGE_0_255;
   const D3D11_1DDI_VIDEO_PROCESSOR_ALPHA_FILL_MODE fill = vp->alpha_fill;

   SunxiVideoVertex verts[8];
   void *fs[2];
   struct pipe_sampler_view *views[2][2];
   memset(verts, 0, sizeof verts);
   memset(views, 0, sizeof views);
   unsigned quads = 0;

   /* The stream (stream 0; MaxInputStreams is 1). */
   bool stream_drawn = false;
   RECT visible = target;
   SunxiVideoVertex stream_quad[4];
   void *stream_fs = NULL;
   struct pipe_sampler_view *stream_views[2] = { NULL, NULL };
   const D3D11_1DDI_VIDEO_PROCESSOR_STREAM *ps = StreamCount && pStreams ? &pStreams[0] : NULL;
   SunxiVpInputView *iv = ps && ps->Enable ? CastVpInputView(ps->hInputSurface) : NULL;
   Resource *srcRes = iv ? iv->resource : NULL;
   if (srcRes && srcRes->resource) {
      const SunxiVpStream &st = vp->streams[0];
      const bool nv12 = srcRes->nv12;
      if (nv12)
      {
         srcRes->dec_used |= UINT64_C(1) << (iv->slice & 63u);
         SunxiDecodeWait(srcRes, st.frame_format == D3D11_1DDI_VIDEO_FRAME_FORMAT_PROGRESSIVE ? (int)iv->slice : -1);
      }
      const unsigned inW = nv12 ? srcRes->resource->width0 : u_minify(srcRes->resource->width0, iv->mip);
      const unsigned inH = nv12 ? srcRes->nv12_height : u_minify(srcRes->resource->height0, iv->mip);
      RECT in;
      in.left = 0;
      in.top = 0;
      in.right = (LONG)inW;
      in.bottom = (LONG)inH;
      const RECT src = st.src_rect_enable ? SunxiRectIntersect(st.src_rect, in) : in;
      /* Without a destination rectangle the stream fills the target. */
      const RECT dstRect = st.dst_rect_enable ? st.dst_rect : target;
      visible = SunxiRectIntersect(dstRect, target);

      /* Bob: one field per blt, the first one for even output frames. */
      unsigned mode = 0;
      if (nv12 && st.frame_format != D3D11_1DDI_VIDEO_FRAME_FORMAT_PROGRESSIVE) {
         const unsigned second = ps->OutputIndex & 1;
         const bool bottom_first = st.frame_format == D3D11_1DDI_VIDEO_FRAME_FORMAT_INTERLACED_BOTTOM_FIELD_FIRST;
         mode = 1 + (second ^ (bottom_first ? 1u : 0u));
      }
      /* Content of a surface another process shares, as at draw time. */
      if (!nv12 && pDevice->has_wddm_context && srcRes->wddm_opened && srcRes->hAllocation) {
         SunxiWddmSyncResourceFromAlloc(pDevice, srcRes);
         srcRes->wddm_refresh_serial = pDevice->present_serial + 1;
      }
      bool have_views = false;
      if (mode && srcRes->nv12_bpc == 1u) {
         const bool bottom_first = st.frame_format == D3D11_1DDI_VIDEO_FRAME_FORMAT_INTERLACED_BOTTOM_FIELD_FIRST;
         have_views = SunxiDiViews(pDevice, vp, ps, bottom_first, stream_views);
      } else {
         vp->di_valid = false;
      }
      if (!have_views)
         have_views = SunxiInputViews(pDevice, iv, mode, stream_views);
      if (!have_views && mode) {
         mode = 0;   /* no field views: weave */
         have_views = SunxiInputViews(pDevice, iv, 0, stream_views);
      }

      if (!SunxiRectEmpty(src) && !SunxiRectEmpty(dstRect) && !SunxiRectEmpty(visible) && have_views) {
         SunxiQuad(stream_quad, visible, W, H);
         /* Each corner's place in the destination rectangle (s, t), turned
          * into the source rectangle by the rotation (the picture turns
          * clockwise). */
         const float dw = (float)(dstRect.right - dstRect.left);
         const float dh = (float)(dstRect.bottom - dstRect.top);
         const LONG cx[4] = { visible.left, visible.right, visible.left, visible.right };
         const LONG cy[4] = { visible.top, visible.top, visible.bottom, visible.bottom };
         for (unsigned i = 0; i < 4; i++) {
            const float s = (cx[i] - dstRect.left) / dw;
            const float t = (cy[i] - dstRect.top) / dh;
            float a, b;
            switch (st.rotation) {
            case D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_90:
               a = t;
               b = 1.0f - s;
               break;
            case D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_180:
               a = 1.0f - s;
               b = 1.0f - t;
               break;
            case D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_270:
               a = 1.0f - t;
               b = s;
               break;
            default:
               a = s;
               b = t;
               break;
            }
            stream_quad[i].tc[0] = (src.left + a * (src.right - src.left)) / inW;
            stream_quad[i].tc[1] = (src.top + b * (src.bottom - src.top)) / inH;
         }

         /* Alpha = texture alpha * z + w. */
         float az = 0.0f, aw = 1.0f;
         switch (fill) {
         case D3D11_1DDI_VIDEO_PROCESSOR_ALPHA_FILL_MODE_BACKGROUND:
            aw = vp->bg.RGBA.A;   /* the A of both colour forms */
            break;
         case D3D11_1DDI_VIDEO_PROCESSOR_ALPHA_FILL_MODE_SOURCE_STREAM:
            az = st.alpha_enable ? st.alpha : 1.0f;
            aw = 0.0f;
            break;
         default:
            break;
         }

         float m[3][4];
         if (nv12) {
            /* Without a colour space from the application: BT.709 for HD,
             * BT.601 below, limited range. */
            const bool bt709 = st.cs_set ? st.cs.YCbCr_Matrix != 0 : inH >= 720;
            const bool full_in = st.cs_set && st.cs.Nominal_Range == D3D11_1DDI_VIDEO_PROCESSOR_NOMINAL_RANGE_0_255;
            SunxiYCbCrMatrix(bt709, full_in, studio_out, m);
            if (!vp->out_cs_set) {
               out709 = bt709;   /* as it came */
               outFull = full_in;
            }
         } else {
            SunxiRgbMatrix(st.cs_set && st.cs.RGB_Range != 0, studio_out, m);
         }
         if (dstNv12) {
            float k[3][4];
            SunxiRgbToYCbCr(out709, outFull, k);
            SunxiMatrixThen(k, m);
         }
         for (unsigned i = 0; i < 4; i++) {
            stream_quad[i].tc[2] = az;
            stream_quad[i].tc[3] = aw;
            memcpy(stream_quad[i].m, m, sizeof m);
         }
         stream_fs = nv12 ? v->fs_nv12 : v->fs_rgb;
         stream_drawn = true;
      }
   }

   /* The background, unless the stream covers the whole target. */
   const bool covered = stream_drawn && visible.left <= target.left && visible.top <= target.top &&
                        visible.right >= target.right && visible.bottom >= target.bottom;
   if (!covered) {
      float rgba[4];
      if (vp->bg_ycbcr) {
         float m[3][4];
         const float ycc[4] = { vp->bg.YCbCr.Y, vp->bg.YCbCr.Cb, vp->bg.YCbCr.Cr, 1.0f };
         SunxiYCbCrMatrix(ocs.YCbCr_Matrix != 0,
                          ocs.Nominal_Range == D3D11_1DDI_VIDEO_PROCESSOR_NOMINAL_RANGE_0_255,
                          studio_out, m);
         for (unsigned r = 0; r < 3; r++)
            rgba[r] = m[r][0] * ycc[0] + m[r][1] * ycc[1] + m[r][2] * ycc[2] + m[r][3];
         rgba[3] = vp->bg.YCbCr.A;
      } else {
         float m[3][4];
         const float rgb[3] = { vp->bg.RGBA.R, vp->bg.RGBA.G, vp->bg.RGBA.B };
         SunxiRgbMatrix(false, studio_out, m);
         for (unsigned r = 0; r < 3; r++)
            rgba[r] = m[r][r] * rgb[r] + m[r][3];
         rgba[3] = vp->bg.RGBA.A;
      }
      if (dstNv12 && vp->bg_ycbcr) {
         rgba[0] = vp->bg.YCbCr.Y;
         rgba[1] = vp->bg.YCbCr.Cb;
         rgba[2] = vp->bg.YCbCr.Cr;
      } else if (dstNv12) {
         float k[3][4];
         const float rgb[3] = { rgba[0], rgba[1], rgba[2] };
         SunxiRgbToYCbCr(out709, outFull, k);
         for (unsigned r = 0; r < 3; r++)
            rgba[r] = k[r][0] * rgb[0] + k[r][1] * rgb[1] + k[r][2] * rgb[2] + k[r][3];
      }
      if (fill == D3D11_1DDI_VIDEO_PROCESSOR_ALPHA_FILL_MODE_OPAQUE)
         rgba[3] = 1.0f;
      SunxiVideoVertex *q = &verts[quads * 4];
      SunxiQuad(q, target, W, H);
      for (unsigned i = 0; i < 4; i++)
         memcpy(q[i].tc, rgba, sizeof rgba);
      fs[quads] = v->fs_fill;
      quads++;
   }
   if (stream_drawn) {
      memcpy(&verts[quads * 4], stream_quad, sizeof stream_quad);
      fs[quads] = stream_fs;
      views[quads][0] = stream_views[0];
      views[quads][1] = stream_views[1];
      quads++;
   }

   bool drawn = true;
   if (!dstNv12) {
      drawn = SunxiVideoDraw(pDevice, v, &surface, W, H,
                             fill == D3D11_1DDI_VIDEO_PROCESSOR_ALPHA_FILL_MODE_DESTINATION,
                             verts, quads, fs, views);
   } else {
      /* The same quads into each plane: luma takes the first row of the
       * matrix (and of the background) as its red, chroma the other two as
       * red and green. */
      for (unsigned p = 0; p < 2 && drawn; p++) {
         struct pipe_resource *plane = SunxiNv12Plane(dstRes, ov->slice, p);
         if (!plane)
            return E_OUTOFMEMORY;
         if (p == 1) {
            for (unsigned i = 0; i < quads * 4; i++) {
               memmove(verts[i].m[0], verts[i].m[1], 2 * sizeof verts[i].m[0]);
               if (fs[i / 4] == v->fs_fill) {
                  verts[i].tc[0] = verts[i].tc[1];
                  verts[i].tc[1] = verts[i].tc[2];
               }
            }
         }
         memset(&surface, 0, sizeof surface);
         surface.texture = plane;
         surface.format = plane->format;
         drawn = SunxiVideoDraw(pDevice, v, &surface, plane->width0, plane->height0, false, verts, quads, fs, views);
      }
   }
   if (!drawn)
      return E_OUTOFMEMORY;

   /* The target now differs from its allocation, as after a draw. */
   dstRes->wddm_dirty = true;
   SunxiWddmNoteDirtyShared(pDevice, dstRes);
   if (pDevice->pipe) {
      pDevice->pipe->flush(pDevice->pipe, NULL, PIPE_FLUSH_ASYNC);
      const uint64_t vpSeqAfter = pvr_native_os_track_seq(0u);
      if (vpSeqAfter > vpSeqBefore) {
         SunxiTrackVideoWork(pDevice, 4u, 0u, vpSeqAfter);
      } else {
         LARGE_INTEGER vpT1 = {}, vpFreq = {};
         QueryPerformanceCounter(&vpT1);
         QueryPerformanceFrequency(&vpFreq);
         uint64_t vpUs = vpFreq.QuadPart
            ? (uint64_t)((vpT1.QuadPart - vpT0.QuadPart) * 1000000LL / vpFreq.QuadPart)
            : 500ULL;
         if (vpUs < 200ULL)
            vpUs = 200ULL;
         SunxiTrackVideoWork(pDevice, 4u, SUNXI_GPU_TRACK_FLAG_DURATION_US, vpUs);
      }
   }
   return S_OK;
}


/*
 * ----------------------------------------------------------------------
 * Content protection, crypto sessions, authenticated channels, capture:
 * none.
 * ----------------------------------------------------------------------
 */

static HRESULT APIENTRY
GetContentProtectionCaps(D3D10DDI_HDEVICE hDevice, const GUID *pCryptoType, const GUID *pDecodeProfile,
                         D3D11_1DDI_VIDEO_CONTENT_PROTECTION_CAPS *pCaps)
{
   if (pCaps)
      memset(pCaps, 0, sizeof *pCaps);
   /* No crypto type is supported; without one: no protection caps. */
   return pCryptoType ? E_INVALIDARG : S_OK;
}


static HRESULT APIENTRY
GetCryptoKeyExchangeType(D3D10DDI_HDEVICE hDevice, const GUID *pCryptoType, const GUID *pDecodeProfile,
                         UINT Index, GUID *pKeyExchangeType)
{
   if (pKeyExchangeType)
      *pKeyExchangeType = SunxiGuidNull;
   return E_INVALIDARG;   /* KeyExchangeTypeCount is 0 */
}


static SIZE_T APIENTRY
CalcPrivateCryptoSessionSize(D3D10DDI_HDEVICE hDevice, const D3D11_1DDIARG_CREATECRYPTOSESSION *pCreate)
{
   return sizeof(UINT);
}


static HRESULT APIENTRY
CreateCryptoSession(D3D10DDI_HDEVICE hDevice, const D3D11_1DDIARG_CREATECRYPTOSESSION *pCreate,
                    D3D11_1DDI_HCRYPTOSESSION hSession, D3D11_1DDI_HRTCRYPTOSESSION hRTSession)
{
   return E_NOTIMPL;
}


static void APIENTRY
DestroyCryptoSession(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HCRYPTOSESSION hSession)
{
}


static void APIENTRY
GetCertificateSize(D3D10DDI_HDEVICE hDevice, const D3D11_1DDI_CERTIFICATE_INFO *pInfo, UINT *pSize)
{
   if (pSize)
      *pSize = 0;
}


static void APIENTRY
GetCertificate(D3D10DDI_HDEVICE hDevice, const D3D11_1DDI_CERTIFICATE_INFO *pInfo, UINT Size,
               BYTE *pCertificate)
{
   if (pCertificate && Size)
      memset(pCertificate, 0, Size);
}


static HRESULT APIENTRY
NegotiateCryptoSessionKeyExchange(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HCRYPTOSESSION hSession,
                                  UINT DataSize, BYTE *pData)
{
   return E_NOTIMPL;
}


static void APIENTRY
EncryptionBlt(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HCRYPTOSESSION hSession, D3D10DDI_HRESOURCE hSrc,
              D3D10DDI_HRESOURCE hDst, UINT IVSize, const VOID *pIV)
{
}


static void APIENTRY
DecryptionBlt(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HCRYPTOSESSION hSession, D3D10DDI_HRESOURCE hSrc,
              D3D10DDI_HRESOURCE hDst, const D3D11_1DDI_ENCRYPTED_BLOCK_INFO *pBlockInfo,
              UINT ContentKeySize, const VOID *pContentKey, UINT IVSize, const VOID *pIV)
{
}


static void APIENTRY
StartSessionKeyRefresh(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HCRYPTOSESSION hSession,
                       UINT RandomNumberSize, VOID *pRandomNumber)
{
   if (pRandomNumber && RandomNumberSize)
      memset(pRandomNumber, 0, RandomNumberSize);
}


static void APIENTRY
FinishSessionKeyRefresh(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HCRYPTOSESSION hSession)
{
}


static void APIENTRY
GetEncryptionBltKey(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HCRYPTOSESSION hSession, UINT KeySize,
                    VOID *pReadbackKey)
{
   if (pReadbackKey && KeySize)
      memset(pReadbackKey, 0, KeySize);
}


static SIZE_T APIENTRY
CalcPrivateAuthenticatedChannelSize(D3D10DDI_HDEVICE hDevice,
                                    const D3D11_1DDIARG_CREATEAUTHENTICATEDCHANNEL *pCreate)
{
   return sizeof(UINT);
}


static HRESULT APIENTRY
CreateAuthenticatedChannel(D3D10DDI_HDEVICE hDevice, D3D11_1DDIARG_CREATEAUTHENTICATEDCHANNEL *pCreate,
                           D3D11_1DDI_HAUTHCHANNEL hChannel, D3D11_1DDI_HRTAUTHCHANNEL hRTChannel)
{
   return E_NOTIMPL;
}


static void APIENTRY
DestroyAuthenticatedChannel(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HAUTHCHANNEL hChannel)
{
}


static HRESULT APIENTRY
NegotiateAuthenticatedChannelKeyExchange(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HAUTHCHANNEL hChannel,
                                         UINT DataSize, VOID *pData)
{
   return E_NOTIMPL;
}


static HRESULT APIENTRY
QueryAuthenticatedChannel(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HAUTHCHANNEL hChannel, UINT InputDataSize,
                          const VOID *pInputData, UINT OutputDataSize, VOID *pOutputData)
{
   return E_NOTIMPL;
}


static HRESULT APIENTRY
ConfigureAuthenticatedChannel(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HAUTHCHANNEL hChannel,
                              UINT InputDataSize, const VOID *pInputData,
                              D3D11_1DDI_AUTHENTICATED_CONFIGURE_OUTPUT *pOutputData)
{
   return E_NOTIMPL;
}


static HRESULT APIENTRY
CryptoSessionGetHandle(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HCRYPTOSESSION hSession, HANDLE *pHandle)
{
   if (pHandle)
      *pHandle = NULL;
   return E_NOTIMPL;
}


static void APIENTRY
GetCaptureHandle(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_GETCAPTUREHANDLEDATA *pData)
{
   /* No capture of video surfaces. */
   if (pData) {
      pData->hAllocation = 0;
      pData->DataOffset = 0;
      pData->DataSize = 0;
   }
}


/*
 * ----------------------------------------------------------------------
 * The table.
 * ----------------------------------------------------------------------
 */

void
D3D11FillVideoFuncs(D3D11_1DDI_VIDEODEVICEFUNCS *p)
{
   p->pfnGetVideoDecoderProfileCount = GetVideoDecoderProfileCount;
   p->pfnGetVideoDecoderProfile = GetVideoDecoderProfile;
   p->pfnCheckVideoDecoderFormat = CheckVideoDecoderFormat;
   p->pfnGetVideoDecoderConfigCount = GetVideoDecoderConfigCount;
   p->pfnGetVideoDecoderConfig = GetVideoDecoderConfig;
   p->pfnGetVideoDecoderBufferTypeCount = GetVideoDecoderBufferTypeCount;
   p->pfnGetVideoDecoderBufferInfo = GetVideoDecoderBufferInfo;
   p->pfnCalcPrivateVideoDecoderSize = CalcPrivateVideoDecoderSize;
   p->pfnCreateVideoDecoder = CreateVideoDecoder;
   p->pfnDestroyVideoDecoder = DestroyVideoDecoder;
   p->pfnVideoDecoderExtension = VideoDecoderExtension;
   p->pfnVideoDecoderBeginFrame = VideoDecoderBeginFrame;
   p->pfnVideoDecoderEndFrame = VideoDecoderEndFrame;
   p->pfnVideoDecoderSubmitBuffers = VideoDecoderSubmitBuffers;
   p->pfnCalcPrivateVideoProcessorEnumSize = CalcPrivateVideoProcessorEnumSize;
   p->pfnCreateVideoProcessorEnum = CreateVideoProcessorEnum;
   p->pfnDestroyVideoProcessorEnum = DestroyVideoProcessorEnum;
   p->pfnCheckVideoProcessorFormat = CheckVideoProcessorFormat;
   p->pfnGetVideoProcessorCaps = GetVideoProcessorCaps;
   p->pfnGetVideoProcessorRateConversionCaps = GetVideoProcessorRateConversionCaps;
   p->pfnGetVideoProcessorCustomRate = GetVideoProcessorCustomRate;
   p->pfnGetVideoProcessorFilterRange = GetVideoProcessorFilterRange;
   p->pfnCalcPrivateVideoProcessorSize = CalcPrivateVideoProcessorSize;
   p->pfnCreateVideoProcessor = CreateVideoProcessor;
   p->pfnDestroyVideoProcessor = DestroyVideoProcessor;
   p->pfnVideoProcessorSetOutputTargetRect = VideoProcessorSetOutputTargetRect;
   p->pfnVideoProcessorSetOutputBackgroundColor = VideoProcessorSetOutputBackgroundColor;
   p->pfnVideoProcessorSetOutputColorSpace = VideoProcessorSetOutputColorSpace;
   p->pfnVideoProcessorSetOutputAlphaFillMode = VideoProcessorSetOutputAlphaFillMode;
   p->pfnVideoProcessorSetOutputConstriction = VideoProcessorSetOutputConstriction;
   p->pfnVideoProcessorSetOutputStereoMode = VideoProcessorSetOutputStereoMode;
   p->pfnVideoProcessorSetOutputExtension = VideoProcessorSetOutputExtension;
   p->pfnVideoProcessorGetOutputExtension = VideoProcessorGetOutputExtension;
   p->pfnVideoProcessorSetStreamFrameFormat = VideoProcessorSetStreamFrameFormat;
   p->pfnVideoProcessorSetStreamColorSpace = VideoProcessorSetStreamColorSpace;
   p->pfnVideoProcessorSetStreamOutputRate = VideoProcessorSetStreamOutputRate;
   p->pfnVideoProcessorSetStreamSourceRect = VideoProcessorSetStreamSourceRect;
   p->pfnVideoProcessorSetStreamDestRect = VideoProcessorSetStreamDestRect;
   p->pfnVideoProcessorSetStreamAlpha = VideoProcessorSetStreamAlpha;
   p->pfnVideoProcessorSetStreamPalette = VideoProcessorSetStreamPalette;
   p->pfnVideoProcessorSetStreamPixelAspectRatio = VideoProcessorSetStreamPixelAspectRatio;
   p->pfnVideoProcessorSetStreamLumaKey = VideoProcessorSetStreamLumaKey;
   p->pfnVideoProcessorSetStreamStereoFormat = VideoProcessorSetStreamStereoFormat;
   p->pfnVideoProcessorSetStreamAutoProcessingMode = VideoProcessorSetStreamAutoProcessingMode;
   p->pfnVideoProcessorSetStreamFilter = VideoProcessorSetStreamFilter;
   p->pfnVideoProcessorSetStreamExtension = VideoProcessorSetStreamExtension;
   p->pfnVideoProcessorGetStreamExtension = VideoProcessorGetStreamExtension;
   p->pfnVideoProcessorBlt = VideoProcessorBlt;
   p->pfnCalcPrivateVideoDecoderOutputViewSize = CalcPrivateVideoDecoderOutputViewSize;
   p->pfnCreateVideoDecoderOutputView = CreateVideoDecoderOutputView;
   p->pfnDestroyVideoDecoderOutputView = DestroyVideoDecoderOutputView;
   p->pfnCalcPrivateVideoProcessorInputViewSize = CalcPrivateVideoProcessorInputViewSize;
   p->pfnCreateVideoProcessorInputView = CreateVideoProcessorInputView;
   p->pfnDestroyVideoProcessorInputView = DestroyVideoProcessorInputView;
   p->pfnCalcPrivateVideoProcessorOutputViewSize = CalcPrivateVideoProcessorOutputViewSize;
   p->pfnCreateVideoProcessorOutputView = CreateVideoProcessorOutputView;
   p->pfnDestroyVideoProcessorOutputView = DestroyVideoProcessorOutputView;
   p->pfnVideoProcessorInputViewReadAfterWriteHazard = VideoProcessorInputViewReadAfterWriteHazard;
   p->pfnGetContentProtectionCaps = GetContentProtectionCaps;
   p->pfnGetCryptoKeyExchangeType = GetCryptoKeyExchangeType;
   p->pfnCalcPrivateCryptoSessionSize = CalcPrivateCryptoSessionSize;
   p->pfnCreateCryptoSession = CreateCryptoSession;
   p->pfnDestroyCryptoSession = DestroyCryptoSession;
   p->pfnGetCertificateSize = GetCertificateSize;
   p->pfnGetCertificate = GetCertificate;
   p->pfnNegotiateCryptoSessionKeyExchange = NegotiateCryptoSessionKeyExchange;
   p->pfnEncryptionBlt = EncryptionBlt;
   p->pfnDecryptionBlt = DecryptionBlt;
   p->pfnStartSessionKeyRefresh = StartSessionKeyRefresh;
   p->pfnFinishSessionKeyRefresh = FinishSessionKeyRefresh;
   p->pfnGetEncryptionBltKey = GetEncryptionBltKey;
   p->pfnCalcPrivateAuthenticatedChannelSize = CalcPrivateAuthenticatedChannelSize;
   p->pfnCreateAuthenticatedChannel = CreateAuthenticatedChannel;
   p->pfnDestroyAuthenticatedChannel = DestroyAuthenticatedChannel;
   p->pfnNegotiateAuthenticatedChannelKeyExchange = NegotiateAuthenticatedChannelKeyExchange;
   p->pfnQueryAuthenticatedChannel = QueryAuthenticatedChannel;
   p->pfnConfigureAuthenticatedChannel = ConfigureAuthenticatedChannel;
   p->pfnVideoDecoderGetHandle = VideoDecoderGetHandle;
   p->pfnCryptoSessionGetHandle = CryptoSessionGetHandle;
   p->pfnVideoProcessorSetStreamRotation = VideoProcessorSetStreamRotation;
   p->pfnGetCaptureHandle = GetCaptureHandle;
}

#endif   /* SUPPORT_D3D11 */
