/* SPDX-License-Identifier: MIT */
/*
 * Vulkan Video Decode (VK_KHR_video_queue, VK_KHR_video_decode_queue,
 * VK_KHR_video_decode_h264, VK_KHR_video_decode_h265) backed by Allwinner
 * Cedar VE hardware via sunxi_gpu.sys WDDM escapes (SunxiGpuEscAccelVeH264 /
 * SunxiGpuEscAccelVeHevc).
 */

#ifdef _WIN32

#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <winioctl.h>

#include "pvr_video.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_cmd_buffer.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_query.h"
#include "pvr_queue.h"
#include "winsys/wddm/pvr_wddm.h"
#include "winsys/wddm/ve/ve_hw.h"

/* Allwinner A733 VE2 encoder IOCTL contract (ACPI\RADXA901). */
#define PVR_VE_ENC_FILE_DEVICE         0x8023u
#define PVR_IOCTL_VE_ENC_RATE          CTL_CODE(PVR_VE_ENC_FILE_DEVICE, 0x819, METHOD_BUFFERED, FILE_WRITE_ACCESS)
#define PVR_IOCTL_VE_ENC_APP_INPLACE   CTL_CODE(PVR_VE_ENC_FILE_DEVICE, 0x81C, METHOD_OUT_DIRECT, FILE_WRITE_ACCESS)
#define PVR_VE_ENC_MAX_WIDTH           3840u
#define PVR_VE_ENC_MAX_HEIGHT          2160u
#define PVR_VE_ENC_GOP_MAX_WIDTH       768u
#define PVR_VE_ENC_GOP_MAX_HEIGHT      432u
#define PVR_VE_ENC_GOP_MAX             30u
#define PVR_VE_ENC_FLAG_HIGH_PROFILE   0x1u
#define PVR_VE_ENC_FLAG_GOP_START      0x2u
#define PVR_VE_ENC_FLAG_P_FRAME        0x4u
#define PVR_VE_ENC_FLAG_HEVC           0x8u

typedef struct {
   ULONG BitsPerSecond;
   ULONG FrameRateNum;
   ULONG FrameRateDen;
} PVR_VE_ENC_RATE_IN;

typedef struct {
   ULONG Width, Height;
   ULONG Stride;
   ULONG FrameBytes;
   ULONG Qp;
   ULONG Cabac;
   ULONG Flags;
} PVR_VE_ENC_NV12_IN;

typedef struct {
   LONG  Status;
   ULONG IrqStatus;
   ULONG HeaderBytes;
   ULONG BitstreamBytes;
   ULONG LenBits;
   ULONG AvcStatus;
   ULONG ElapsedUs;
   ULONG Reserved;
} PVR_VE_ENC_NV12_OUT;

static HANDLE pvr_ve_enc_open_device(void)
{
   typedef DWORD (WINAPI *PFN_CM_Get_Device_Interface_List_SizeW)(PULONG, LPGUID, LPCWSTR, ULONG);
   typedef DWORD (WINAPI *PFN_CM_Get_Device_Interface_ListW)(LPGUID, LPCWSTR, LPWSTR, ULONG, ULONG);
   static const GUID kVeEncGuid = {
      0x06e9eb3f, 0x7263, 0x46bf, { 0x87, 0x5e, 0x5b, 0x35, 0x33, 0x52, 0xb0, 0xb9 }
   };
   HMODULE cfg = LoadLibraryW(L"cfgmgr32.dll");
   if (!cfg)
      return INVALID_HANDLE_VALUE;
   PFN_CM_Get_Device_Interface_List_SizeW pSize =
      (PFN_CM_Get_Device_Interface_List_SizeW)GetProcAddress(cfg, "CM_Get_Device_Interface_List_SizeW");
   PFN_CM_Get_Device_Interface_ListW pList =
      (PFN_CM_Get_Device_Interface_ListW)GetProcAddress(cfg, "CM_Get_Device_Interface_ListW");
   HANDLE h = INVALID_HANDLE_VALUE;
   if (pSize && pList) {
      GUID g = kVeEncGuid;
      ULONG chars = 0;
      if (pSize(&chars, &g, NULL, 0) == 0 && chars > 1u) {
         wchar_t *buf = (wchar_t *)calloc(chars, sizeof(wchar_t));
         if (buf) {
            if (pList(&g, NULL, buf, chars, 0) == 0 && buf[0] != L'\0') {
               h = CreateFileW(buf, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               NULL, OPEN_EXISTING, 0, NULL);
               if (h == INVALID_HANDLE_VALUE) {
                  h = CreateFileW(buf, GENERIC_WRITE, FILE_SHARE_WRITE,
                                  NULL, OPEN_EXISTING, 0, NULL);
               }
            }
            free(buf);
         }
      }
   }
   FreeLibrary(cfg);
   return h;
}

#include "util/format/u_format.h"
#include "util/u_math.h"
#include "vk_command_pool.h"
#include "vk_log.h"
#include "vk_util.h"
#include "vk_video.h"

#define PVR_VE_BITSTREAM_TAIL 256u

static inline uint32_t pvr_align_up32(uint32_t v, uint32_t a)
{
   return (v + a - 1u) & ~(a - 1u);
}

static inline uint32_t pvr_ceil_log2(uint32_t v)
{
   uint32_t r = 0;
   if (v <= 1u)
      return 0;
   v -= 1u;
   while (v > 0) {
      r++;
      v >>= 1;
   }
   return r;
}

static uint32_t pvr_ve_bo_flags(const struct pvr_winsys *ws, bool cpu_access)
{
   uint32_t flags = 0;
   if (cpu_access)
      flags |= SUNXI_GPU_BO_FLAG_WC;
   if (!(ws->features.video_decode_flags & SUNXI_GPU_ACCEL_VE_FLAG_IOMMU))
      flags |= SUNXI_GPU_BO_FLAG_CONTIGUOUS | SUNXI_GPU_BO_FLAG_BELOW_4G;
   return flags;
}

/*
 * Allocate a KMD-owned (non-VidMm, non-Foreign) BO directly via SunxiGpuEscBoCreate.
 * Cedar VE refuses DXGKRNL VidMm ("Foreign") BOs with STATUS_INVALID_DEVICE_REQUEST
 * even when IOMMU is active, so all VE bitstream/work/MV/DPB BOs must bypass VidMm.
 */
static int32_t pvr_ve_alloc_bo(struct pvr_wddm_winsys *ws,
                               uint64_t size_bytes,
                               uint32_t flags,
                               uint32_t *out_handle)
{
   SUNXI_GPU_ESC_BO_CREATE r;
   memset(&r, 0, sizeof(r));
   r.size_bytes = (size_bytes + 4095ULL) & ~4095ULL;
   r.flags = flags;
   int32_t s = SunxiWddmEscape(ws->adapter, SunxiGpuEscBoCreate, &r, (uint32_t)sizeof(r));
   if (s == 0 && out_handle)
      *out_handle = r.bo_handle;
   return s;
}

/* =========================================================================
 * Lightweight RBSP bitstream reader (strips 0x00 0x00 0x03 EPBs on the fly)
 * ========================================================================= */

struct pvr_rbsp_reader {
   const uint8_t *data;
   uint32_t len;
   uint32_t byte_pos;
   uint32_t zeros;
   uint8_t cur_byte;
   uint32_t bits_left;
   uint32_t rbsp_bits; /* exact bit offset from start of NAL header w/o EPB */
   bool err;
};

static void rbsp_init(struct pvr_rbsp_reader *r,
                      const uint8_t *nal,
                      uint32_t nal_len,
                      uint32_t header_bytes)
{
   memset(r, 0, sizeof(*r));
   r->data = nal;
   r->len = nal_len;
   r->byte_pos = header_bytes;
   r->rbsp_bits = header_bytes * 8u;
   if (header_bytes > nal_len)
      r->err = true;
}

static uint8_t rbsp_next_byte(struct pvr_rbsp_reader *r)
{
   while (r->byte_pos < r->len) {
      uint8_t b = r->data[r->byte_pos++];
      if (r->zeros == 2u && b == 0x03u) {
         r->zeros = 0;
         continue;
      }
      if (b == 0x00u) {
         if (r->zeros < 2u)
            r->zeros++;
      } else {
         r->zeros = 0;
      }
      return b;
   }
   r->err = true;
   return 0;
}

static uint32_t rbsp_u(struct pvr_rbsp_reader *r, uint32_t n)
{
   uint32_t val = 0;
   for (uint32_t i = 0; i < n; i++) {
      if (r->bits_left == 0u) {
         r->cur_byte = rbsp_next_byte(r);
         r->bits_left = 8u;
      }
      r->bits_left--;
      val = (val << 1) | ((r->cur_byte >> r->bits_left) & 1u);
      r->rbsp_bits++;
   }
   return val;
}

static uint32_t rbsp_ue(struct pvr_rbsp_reader *r)
{
   uint32_t zeros = 0;
   while (!r->err && zeros < 31u && rbsp_u(r, 1u) == 0u)
      zeros++;
   if (zeros == 0u)
      return 0u;
   uint32_t suf = rbsp_u(r, zeros);
   return ((1u << zeros) - 1u) + suf;
}

static int32_t rbsp_se(struct pvr_rbsp_reader *r)
{
   uint32_t v = rbsp_ue(r);
   if (v == 0u)
      return 0;
   return (v & 1u) ? (int32_t)((v + 1u) >> 1) : -(int32_t)(v >> 1);
}

static const uint8_t *strip_start_code(const uint8_t *buf,
                                       uint32_t len,
                                       uint32_t *out_len)
{
   if (len >= 4u && buf[0] == 0u && buf[1] == 0u && buf[2] == 0u &&
       buf[3] == 1u) {
      *out_len = len - 4u;
      return buf + 4u;
   }
   if (len >= 3u && buf[0] == 0u && buf[1] == 0u && buf[2] == 1u) {
      *out_len = len - 3u;
      return buf + 3u;
   }
   *out_len = len;
   return buf;
}

/* =========================================================================
 * Physical device video capabilities & formats
 * ========================================================================= */

static bool pvr_video_profile_supported(const struct pvr_physical_device *pdevice,
                                        const VkVideoProfileInfoKHR *profile)
{
   if (!profile)
      return false;

   if (profile->chromaSubsampling != VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR)
      return false;
   if (profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR ||
       profile->chromaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR)
      return false;

   uint32_t dec_codecs = pdevice->ws->features.video_decode_codecs;
   uint32_t enc_codecs = pdevice->ws->features.video_encode_codecs;
   if (profile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR)
      return (dec_codecs & (1u << 0)) != 0u;
   if (profile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR)
      return (dec_codecs & (1u << 1)) != 0u;
   if (profile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR)
      return (enc_codecs & (1u << 0)) != 0u;
   if (profile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR)
      return (enc_codecs & (1u << 1)) != 0u;
   return false;
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_GetPhysicalDeviceVideoCapabilitiesKHR(VkPhysicalDevice physicalDevice,
                                          const VkVideoProfileInfoKHR *pVideoProfile,
                                          VkVideoCapabilitiesKHR *pCapabilities)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   if (!pvr_video_profile_supported(pdevice, pVideoProfile))
      return vk_error(pdevice, VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR);

   const bool is_encode =
      pVideoProfile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR ||
      pVideoProfile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR;

   uint32_t max_w = is_encode ? pdevice->ws->features.video_encode_max_width
                              : pdevice->ws->features.video_decode_max_width;
   uint32_t max_h = is_encode ? pdevice->ws->features.video_encode_max_height
                              : pdevice->ws->features.video_decode_max_height;
   if (max_w == 0u) max_w = is_encode ? PVR_VE_ENC_MAX_WIDTH : 4096u;
   if (max_h == 0u) max_h = is_encode ? PVR_VE_ENC_MAX_HEIGHT : 2160u;

   pCapabilities->flags = 0;
   pCapabilities->minBitstreamBufferOffsetAlignment = is_encode ? 1 : 256;
   pCapabilities->minBitstreamBufferSizeAlignment = 1;
   pCapabilities->pictureAccessGranularity.width = 16;
   pCapabilities->pictureAccessGranularity.height = 16;
   pCapabilities->minCodedExtent.width = 16;
   pCapabilities->minCodedExtent.height = 16;
   pCapabilities->maxCodedExtent.width = max_w;
   pCapabilities->maxCodedExtent.height = max_h;
   pCapabilities->maxDpbSlots = is_encode ? 2u : PVR_VIDEO_MAX_DPB_SLOTS;
   pCapabilities->maxActiveReferencePictures = is_encode ? 1u : PVR_VIDEO_MAX_DPB_SLOTS;

   if (pVideoProfile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR) {
      strncpy(pCapabilities->stdHeaderVersion.extensionName,
              VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_EXTENSION_NAME,
              sizeof(pCapabilities->stdHeaderVersion.extensionName) - 1u);
      pCapabilities->stdHeaderVersion.specVersion =
         VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_SPEC_VERSION;
   } else if (pVideoProfile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR) {
      strncpy(pCapabilities->stdHeaderVersion.extensionName,
              VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_EXTENSION_NAME,
              sizeof(pCapabilities->stdHeaderVersion.extensionName) - 1u);
      pCapabilities->stdHeaderVersion.specVersion =
         VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_SPEC_VERSION;
   } else if (pVideoProfile->videoCodecOperation == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR) {
      strncpy(pCapabilities->stdHeaderVersion.extensionName,
              VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_EXTENSION_NAME,
              sizeof(pCapabilities->stdHeaderVersion.extensionName) - 1u);
      pCapabilities->stdHeaderVersion.specVersion =
         VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_SPEC_VERSION;
   } else {
      strncpy(pCapabilities->stdHeaderVersion.extensionName,
              VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_EXTENSION_NAME,
              sizeof(pCapabilities->stdHeaderVersion.extensionName) - 1u);
      pCapabilities->stdHeaderVersion.specVersion =
         VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_SPEC_VERSION;
   }

   vk_foreach_struct (ext, pCapabilities->pNext) {
      switch (ext->sType) {
      case VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR: {
         VkVideoDecodeCapabilitiesKHR *dec = (VkVideoDecodeCapabilitiesKHR *)ext;
         dec->flags = VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR |
                      VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_DISTINCT_BIT_KHR;
         break;
      }
      case VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR: {
         VkVideoDecodeH264CapabilitiesKHR *h264 =
            (VkVideoDecodeH264CapabilitiesKHR *)ext;
         h264->maxLevelIdc = STD_VIDEO_H264_LEVEL_IDC_5_1;
         h264->fieldOffsetGranularity.x = 0;
         h264->fieldOffsetGranularity.y = 0;
         break;
      }
      case VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_CAPABILITIES_KHR: {
         VkVideoDecodeH265CapabilitiesKHR *h265 =
            (VkVideoDecodeH265CapabilitiesKHR *)ext;
         h265->maxLevelIdc = STD_VIDEO_H265_LEVEL_IDC_5_1;
         break;
      }
      case VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR: {
         VkVideoEncodeCapabilitiesKHR *enc = (VkVideoEncodeCapabilitiesKHR *)ext;
         enc->flags = 0;
         enc->rateControlModes =
            VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DEFAULT_KHR |
            VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR |
            VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR;
         enc->maxRateControlLayers = 1;
         enc->maxBitrate = 50000000ULL;
         enc->maxQualityLevels = 1;
         enc->encodeInputPictureGranularity.width = 16;
         enc->encodeInputPictureGranularity.height = 16;
         enc->supportedEncodeFeedbackFlags =
            VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR |
            VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR |
            VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_HAS_OVERRIDES_BIT_KHR;
         break;
      }
      case VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_CAPABILITIES_KHR: {
         VkVideoEncodeH264CapabilitiesKHR *h264 =
            (VkVideoEncodeH264CapabilitiesKHR *)ext;
         h264->flags = 0;
         h264->maxLevelIdc = STD_VIDEO_H264_LEVEL_IDC_5_1;
         h264->maxSliceCount = 1;
         h264->maxPPictureL0ReferenceCount = 1;
         h264->maxBPictureL0ReferenceCount = 0;
         h264->maxL1ReferenceCount = 0;
         h264->maxTemporalLayerCount = 1;
         h264->expectDyadicTemporalLayerPattern = VK_FALSE;
         h264->minQp = 0;
         h264->maxQp = 51;
         h264->prefersGopRemainingFrames = VK_FALSE;
         h264->requiresGopRemainingFrames = VK_FALSE;
         h264->stdSyntaxFlags =
            VK_VIDEO_ENCODE_H264_STD_ENTROPY_CODING_MODE_FLAG_SET_BIT_KHR |
            VK_VIDEO_ENCODE_H264_STD_ENTROPY_CODING_MODE_FLAG_UNSET_BIT_KHR;
         break;
      }
      case VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_CAPABILITIES_KHR: {
         VkVideoEncodeH265CapabilitiesKHR *h265 =
            (VkVideoEncodeH265CapabilitiesKHR *)ext;
         h265->flags = 0;
         h265->maxLevelIdc = STD_VIDEO_H265_LEVEL_IDC_5_1;
         h265->maxSliceSegmentCount = 1;
         h265->maxTiles.width = 1;
         h265->maxTiles.height = 1;
         h265->ctbSizes = VK_VIDEO_ENCODE_H265_CTB_SIZE_32_BIT_KHR;
         h265->transformBlockSizes =
            VK_VIDEO_ENCODE_H265_TRANSFORM_BLOCK_SIZE_4_BIT_KHR |
            VK_VIDEO_ENCODE_H265_TRANSFORM_BLOCK_SIZE_8_BIT_KHR |
            VK_VIDEO_ENCODE_H265_TRANSFORM_BLOCK_SIZE_16_BIT_KHR;
         h265->maxPPictureL0ReferenceCount = 1;
         h265->maxBPictureL0ReferenceCount = 0;
         h265->maxL1ReferenceCount = 0;
         h265->maxSubLayerCount = 1;
         h265->expectDyadicTemporalSubLayerPattern = VK_FALSE;
         h265->minQp = 0;
         h265->maxQp = 51;
         h265->prefersGopRemainingFrames = VK_FALSE;
         h265->requiresGopRemainingFrames = VK_FALSE;
         h265->stdSyntaxFlags = 0;
         break;
      }
      default:
         break;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_GetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceVideoEncodeQualityLevelInfoKHR *pQualityLevelInfo,
   VkVideoEncodeQualityLevelPropertiesKHR *pQualityLevelProperties)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   if (!pQualityLevelInfo ||
       !pvr_video_profile_supported(pdevice, pQualityLevelInfo->pVideoProfile))
      return vk_error(pdevice, VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR);

   pQualityLevelProperties->preferredRateControlMode =
      VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR;
   pQualityLevelProperties->preferredRateControlLayerCount = 1;

   vk_foreach_struct (ext, pQualityLevelProperties->pNext) {
      switch (ext->sType) {
      case VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_QUALITY_LEVEL_PROPERTIES_KHR: {
         VkVideoEncodeH264QualityLevelPropertiesKHR *h264 =
            (VkVideoEncodeH264QualityLevelPropertiesKHR *)ext;
         h264->preferredRateControlFlags = 0;
         h264->preferredGopFrameCount = PVR_VE_ENC_GOP_MAX;
         h264->preferredIdrPeriod = PVR_VE_ENC_GOP_MAX;
         h264->preferredConsecutiveBFrameCount = 0;
         h264->preferredTemporalLayerCount = 1;
         h264->preferredConstantQp.qpI = 26;
         h264->preferredConstantQp.qpP = 26;
         h264->preferredConstantQp.qpB = 26;
         h264->preferredMaxL0ReferenceCount = 1;
         h264->preferredMaxL1ReferenceCount = 0;
         h264->preferredStdEntropyCodingModeFlag = VK_TRUE;
         break;
      }
      case VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_QUALITY_LEVEL_PROPERTIES_KHR: {
         VkVideoEncodeH265QualityLevelPropertiesKHR *h265 =
            (VkVideoEncodeH265QualityLevelPropertiesKHR *)ext;
         h265->preferredRateControlFlags = 0;
         h265->preferredGopFrameCount = PVR_VE_ENC_GOP_MAX;
         h265->preferredIdrPeriod = PVR_VE_ENC_GOP_MAX;
         h265->preferredConsecutiveBFrameCount = 0;
         h265->preferredSubLayerCount = 1;
         h265->preferredConstantQp.qpI = 26;
         h265->preferredConstantQp.qpP = 26;
         h265->preferredConstantQp.qpB = 26;
         h265->preferredMaxL0ReferenceCount = 1;
         h265->preferredMaxL1ReferenceCount = 0;
         break;
      }
      default:
         break;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_GetPhysicalDeviceVideoFormatPropertiesKHR(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceVideoFormatInfoKHR *pVideoFormatInfo,
   uint32_t *pVideoFormatPropertyCount,
   VkVideoFormatPropertiesKHR *pVideoFormatProperties)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   const VkVideoProfileListInfoKHR *profile_list =
      vk_find_struct_const(pVideoFormatInfo->pNext, VIDEO_PROFILE_LIST_INFO_KHR);
   if (profile_list) {
      for (uint32_t i = 0; i < profile_list->profileCount; i++) {
         if (!pvr_video_profile_supported(pdevice, &profile_list->pProfiles[i]))
            return vk_error(pdevice, VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR);
      }
   }

   VK_OUTARRAY_MAKE_TYPED(VkVideoFormatPropertiesKHR,
                          out,
                          pVideoFormatProperties,
                          pVideoFormatPropertyCount);

   vk_outarray_append_typed (VkVideoFormatPropertiesKHR, &out, p) {
      p->format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
      p->componentMapping.r = VK_COMPONENT_SWIZZLE_IDENTITY;
      p->componentMapping.g = VK_COMPONENT_SWIZZLE_IDENTITY;
      p->componentMapping.b = VK_COMPONENT_SWIZZLE_IDENTITY;
      p->componentMapping.a = VK_COMPONENT_SWIZZLE_IDENTITY;
      p->imageCreateFlags = 0;
      p->imageType = VK_IMAGE_TYPE_2D;
      p->imageTiling = VK_IMAGE_TILING_OPTIMAL;
      p->imageUsageFlags = pVideoFormatInfo->imageUsage |
                           VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   }

   return vk_outarray_status(&out);
}

/* =========================================================================
 * Video session lifecycle
 * ========================================================================= */

static void pvr_video_session_free_bos(struct pvr_wddm_winsys *ws,
                                       struct pvr_video_session *session)
{
   if (session->bitstream_map && session->bitstream_bo) {
      SunxiWddmBoCpuUnmap(ws->adapter, session->bitstream_bo);
      session->bitstream_map = NULL;
   }
   if (session->bitstream_bo) {
      SunxiWddmBoDestroy(ws->adapter, session->bitstream_bo);
      session->bitstream_bo = 0;
   }
   if (session->work_bo) {
      SunxiWddmBoDestroy(ws->adapter, session->work_bo);
      session->work_bo = 0;
   }
   for (uint32_t i = 0; i < ARRAY_SIZE(session->mv_col_bo); i++) {
      if (session->mv_col_bo[i]) {
         SunxiWddmBoDestroy(ws->adapter, session->mv_col_bo[i]);
         session->mv_col_bo[i] = 0;
      }
   }
   for (uint32_t i = 0; i < ARRAY_SIZE(session->dpb_bo); i++) {
      if (session->dpb_map[i] && session->dpb_bo[i]) {
         SunxiWddmBoCpuUnmap(ws->adapter, session->dpb_bo[i]);
         session->dpb_map[i] = NULL;
      }
      if (session->dpb_bo[i]) {
         SunxiWddmBoDestroy(ws->adapter, session->dpb_bo[i]);
         session->dpb_bo[i] = 0;
      }
   }
   if (session->req_buf) {
      free(session->req_buf);
      session->req_buf = NULL;
   }
   if (session->ve_enc_handle && session->ve_enc_handle != INVALID_HANDLE_VALUE) {
      CloseHandle((HANDLE)session->ve_enc_handle);
      session->ve_enc_handle = NULL;
   }
   if (session->enc_scratch) {
      free(session->enc_scratch);
      session->enc_scratch = NULL;
      session->enc_scratch_bytes = 0;
   }
}

static VkResult pvr_video_ensure_dpb_bo(struct pvr_wddm_winsys *ws,
                                        struct pvr_video_session *session,
                                        uint32_t slot)
{
   if (slot >= ARRAY_SIZE(session->dpb_bo))
      return VK_ERROR_UNKNOWN;
   if (session->dpb_bo[slot] && session->dpb_map[slot])
      return VK_SUCCESS;

   uint32_t handle = 0;
   uint32_t flags = pvr_ve_bo_flags(&ws->base, true);
   if (pvr_ve_alloc_bo(ws, session->dpb_size, flags, &handle) < 0 || !handle)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   void *map = NULL;
   if (SunxiWddmBoCpuMap(ws->adapter, handle, &map) < 0 || !map) {
      SunxiWddmBoDestroy(ws->adapter, handle);
      return VK_ERROR_MEMORY_MAP_FAILED;
   }
   memset(map, 0, session->dpb_size);
   SunxiWddmBoSync(ws->adapter, handle, 0, 0);

   session->dpb_bo[slot] = handle;
   session->dpb_map[slot] = map;
   return VK_SUCCESS;
}

static VkResult pvr_video_ensure_bitstream_bo(struct pvr_wddm_winsys *ws,
                                              struct pvr_video_session *session,
                                              uint32_t needed_bytes)
{
   uint32_t want = pvr_align_up32(needed_bytes + PVR_VE_BITSTREAM_TAIL + 4096u, 4096u);
   if (session->bitstream_bo && session->bitstream_cap >= want)
      return VK_SUCCESS;

   if (session->bitstream_map && session->bitstream_bo) {
      SunxiWddmBoCpuUnmap(ws->adapter, session->bitstream_bo);
      session->bitstream_map = NULL;
   }
   if (session->bitstream_bo) {
      SunxiWddmBoDestroy(ws->adapter, session->bitstream_bo);
      session->bitstream_bo = 0;
   }

   uint32_t handle = 0;
   uint32_t flags = pvr_ve_bo_flags(&ws->base, true);
   if (pvr_ve_alloc_bo(ws, want, flags, &handle) < 0 || !handle)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   void *map = NULL;
   if (SunxiWddmBoCpuMap(ws->adapter, handle, &map) < 0 || !map) {
      SunxiWddmBoDestroy(ws->adapter, handle);
      return VK_ERROR_MEMORY_MAP_FAILED;
   }

   session->bitstream_bo = handle;
   session->bitstream_map = map;
   session->bitstream_cap = want;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_CreateVideoSessionKHR(VkDevice _device,
                          const VkVideoSessionCreateInfoKHR *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkVideoSessionKHR *pVideoSession)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_wddm_winsys *ws = to_pvr_wddm_winsys(device->ws);

   if (!pvr_video_profile_supported(device->pdevice, pCreateInfo->pVideoProfile))
      return vk_error(device, VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR);

   struct pvr_video_session *session =
      vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*session), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!session)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_video_session_init(&device->vk, &session->vk, pCreateInfo);
   if (result != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, pAllocator, session);
      return result;
   }

   uint32_t max_w = MAX2(pCreateInfo->maxCodedExtent.width, 64u);
   uint32_t max_h = MAX2(pCreateInfo->maxCodedExtent.height, 64u);
   session->max_width = max_w;
   session->max_height = max_h;

   const VkVideoCodecOperationFlagBitsKHR op =
      pCreateInfo->pVideoProfile->videoCodecOperation;
   if (op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR ||
       op == VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR) {
      session->is_encode = true;
      session->is_encode_h265 = (op == VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR);
      HANDLE h = pvr_ve_enc_open_device();
      if (h == INVALID_HANDLE_VALUE) {
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto fail;
      }
      session->ve_enc_handle = (void *)h;
      session->enc_fps_num = 30u;
      session->enc_fps_den = 1u;
      *pVideoSession = pvr_video_session_to_handle(session);
      return VK_SUCCESS;
   }

   bool is_h265 = (op == VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR);
   uint32_t work_bytes = 0;
   uint32_t mv_col_bytes = 0;
   uint32_t mv_slots = 0;

   if (!is_h265) {
      uint32_t w_mbs = (max_w + 15u) / 16u;
      uint32_t h_mbs = (max_h + 15u) / 16u;
      SUNXI_VE_H264_BUFFER_SIZES sz;
      SunxiVeHwH264BufferSizes(w_mbs, h_mbs, true, false, &sz);
      session->pic_info_off = 0;
      session->neighbor_off = pvr_align_up32(sz.PicInfoBytes, 4096u);
      /* 16 KiB slack so KMD can align NeighborPhys to 16 KiB boundary. */
      session->deblock_off =
         session->neighbor_off + 0x4000u + pvr_align_up32(sz.NeighborBytes, 4096u);
      session->intra_pred_off =
         session->deblock_off + pvr_align_up32(sz.DeblockBytes, 4096u);
      work_bytes = (uint32_t)(session->intra_pred_off +
                              pvr_align_up32(sz.IntraPredBytes, 4096u));
      session->mv_col_field_bytes = sz.MvColFieldBytes;
      mv_col_bytes = pvr_align_up32(sz.MvColFieldBytes * 2u, 4096u);
      mv_slots = SUNXI_VE_H264_MAX_FRAMES;
      session->req_buf_size =
         (uint32_t)(sizeof(SUNXI_GPU_ESC_ACCEL_VE_H264) + sizeof(SUNXI_VE_SLICE_DESC));
   } else {
      SUNXI_VE_HEVC_BUFFER_SIZES sz;
      /* log2CtbSize = 4 gives largest MvColBytes; safe for CTB 16/32/64. */
      SunxiVeHwHevcBufferSizes(max_w, max_h, 4u, &sz);
      session->neighbor_off = 0;
      /* 4 KiB slack for 256-byte boundary adjustment in KMD. */
      session->entry_points_off =
         pvr_align_up32(sz.NeighborBytes + 0x1000u, 4096u);
      work_bytes = (uint32_t)(session->entry_points_off +
                              pvr_align_up32(SUNXI_VE_HEVC_MAX_ENTRY_POINTS * 16u, 4096u));
      mv_col_bytes = pvr_align_up32(sz.MvColBytes, 4096u);
      mv_slots = SUNXI_VE_HEVC_MAX_FRAMES;
      session->req_buf_size =
         (uint32_t)(sizeof(SUNXI_GPU_ESC_ACCEL_VE_HEVC) + sizeof(SUNXI_VE_HEVC_SLICE_DESC));
   }

   session->mv_col_size = mv_col_bytes;
   session->dpb_pitch = pvr_align_up32(max_w, 32u);
   uint32_t dpb_h_aligned = pvr_align_up32(max_h, 16u);
   session->dpb_y_bytes = pvr_align_up32(session->dpb_pitch * dpb_h_aligned, 4096u);
   session->dpb_size = pvr_align_up32(
      session->dpb_y_bytes + session->dpb_pitch * (dpb_h_aligned / 2u), 4096u);

   session->req_buf = calloc(1, session->req_buf_size);
   if (!session->req_buf) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail;
   }

   uint32_t bo_flags = pvr_ve_bo_flags(&ws->base, true);
   if (pvr_ve_alloc_bo(ws, work_bytes, bo_flags, &session->work_bo) < 0 ||
       !session->work_bo) {
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto fail;
   }
   void *wmap = NULL;
   if (SunxiWddmBoCpuMap(ws->adapter, session->work_bo, &wmap) >= 0 && wmap) {
      memset(wmap, 0, work_bytes);
      SunxiWddmBoCpuUnmap(ws->adapter, session->work_bo);
   }

   for (uint32_t i = 0; i < mv_slots; i++) {
      if (pvr_ve_alloc_bo(ws, mv_col_bytes, bo_flags, &session->mv_col_bo[i]) < 0 ||
          !session->mv_col_bo[i]) {
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         goto fail;
      }
      void *mmap_ptr = NULL;
      if (SunxiWddmBoCpuMap(ws->adapter, session->mv_col_bo[i], &mmap_ptr) >= 0 &&
          mmap_ptr) {
         memset(mmap_ptr, 0, mv_col_bytes);
         SunxiWddmBoCpuUnmap(ws->adapter, session->mv_col_bo[i]);
      }
   }

   result = pvr_video_ensure_bitstream_bo(ws, session, 2u * 1024u * 1024u);
   if (result != VK_SUCCESS)
      goto fail;

   *pVideoSession = pvr_video_session_to_handle(session);
   return VK_SUCCESS;

fail:
   pvr_video_session_free_bos(ws, session);
   vk_video_session_finish(&session->vk);
   vk_free2(&device->vk.alloc, pAllocator, session);
   return vk_error(device, result);
}

VKAPI_ATTR void VKAPI_CALL
pvr_DestroyVideoSessionKHR(VkDevice _device,
                           VkVideoSessionKHR videoSession,
                           const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_video_session, session, videoSession);

   if (!session)
      return;

   struct pvr_wddm_winsys *ws = to_pvr_wddm_winsys(device->ws);
   pvr_video_session_free_bos(ws, session);
   vk_video_session_finish(&session->vk);
   vk_free2(&device->vk.alloc, pAllocator, session);
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_GetVideoSessionMemoryRequirementsKHR(
   VkDevice _device,
   VkVideoSessionKHR videoSession,
   uint32_t *pMemoryRequirementsCount,
   VkVideoSessionMemoryRequirementsKHR *pMemoryRequirements)
{
   (void)_device;
   (void)videoSession;
   (void)pMemoryRequirements;
   *pMemoryRequirementsCount = 0;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_BindVideoSessionMemoryKHR(
   VkDevice _device,
   VkVideoSessionKHR videoSession,
   uint32_t bindSessionMemoryInfoCount,
   const VkBindVideoSessionMemoryInfoKHR *pBindSessionMemoryInfos)
{
   (void)_device;
   (void)videoSession;
   (void)bindSessionMemoryInfoCount;
   (void)pBindSessionMemoryInfos;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_CreateVideoSessionParametersKHR(
   VkDevice _device,
   const VkVideoSessionParametersCreateInfoKHR *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkVideoSessionParametersKHR *pVideoSessionParameters)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct vk_video_session_parameters *params =
      vk_video_session_parameters_create(&device->vk, pCreateInfo, pAllocator,
                                         sizeof(*params));
   if (!params)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   *pVideoSessionParameters = vk_video_session_parameters_to_handle(params);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_UpdateVideoSessionParametersKHR(
   VkDevice _device,
   VkVideoSessionParametersKHR videoSessionParameters,
   const VkVideoSessionParametersUpdateInfoKHR *pUpdateInfo)
{
   (void)_device;
   VK_FROM_HANDLE(vk_video_session_parameters, params, videoSessionParameters);
   return vk_video_session_parameters_update(params, pUpdateInfo);
}

VKAPI_ATTR void VKAPI_CALL
pvr_DestroyVideoSessionParametersKHR(VkDevice _device,
                                     VkVideoSessionParametersKHR videoSessionParameters,
                                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(vk_video_session_parameters, params, videoSessionParameters);
   if (!params)
      return;
   vk_video_session_parameters_destroy(&device->vk, pAllocator, params);
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_GetEncodedVideoSessionParametersKHR(
   VkDevice _device,
   const VkVideoEncodeSessionParametersGetInfoKHR *pVideoSessionParametersInfo,
   VkVideoEncodeSessionParametersFeedbackInfoKHR *pFeedbackInfo,
   size_t *pDataSize,
   void *pData)
{
   (void)_device;
   if (!pVideoSessionParametersInfo || !pDataSize)
      return VK_ERROR_UNKNOWN;
   VK_FROM_HANDLE(vk_video_session_parameters, params,
                  pVideoSessionParametersInfo->videoSessionParameters);
   if (!params)
      return VK_ERROR_UNKNOWN;

   uint8_t tmp[4096];
   size_t total = 0;

   if (params->op == VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR) {
      const VkVideoEncodeH264SessionParametersGetInfoKHR *h264_get =
         vk_find_struct_const(pVideoSessionParametersInfo->pNext,
                              VIDEO_ENCODE_H264_SESSION_PARAMETERS_GET_INFO_KHR);
      if (h264_get) {
         if (h264_get->writeStdSPS) {
            const StdVideoH264SequenceParameterSet *sps =
               vk_video_find_h264_enc_std_sps(params, h264_get->stdSPSId);
            if (sps) {
               size_t sz = 0;
               vk_video_encode_h264_sps(sps, sizeof(tmp) - total, &sz, tmp + total);
               total += sz;
            }
         }
         if (h264_get->writeStdPPS) {
            const StdVideoH264PictureParameterSet *pps =
               vk_video_find_h264_enc_std_pps(params, h264_get->stdPPSId);
            if (pps) {
               size_t sz = 0;
               bool high = (params->h264_enc.profile_idc == STD_VIDEO_H264_PROFILE_IDC_HIGH);
               vk_video_encode_h264_pps(pps, high, sizeof(tmp) - total, &sz, tmp + total);
               total += sz;
            }
         }
      }
   } else if (params->op == VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR) {
      const VkVideoEncodeH265SessionParametersGetInfoKHR *h265_get =
         vk_find_struct_const(pVideoSessionParametersInfo->pNext,
                              VIDEO_ENCODE_H265_SESSION_PARAMETERS_GET_INFO_KHR);
      if (h265_get) {
         if (h265_get->writeStdVPS) {
            const StdVideoH265VideoParameterSet *vps =
               vk_video_find_h265_enc_std_vps(params, h265_get->stdVPSId);
            if (vps) {
               size_t sz = 0;
               vk_video_encode_h265_vps(vps, sizeof(tmp) - total, &sz, tmp + total);
               total += sz;
            }
         }
         if (h265_get->writeStdSPS) {
            const StdVideoH265SequenceParameterSet *sps =
               vk_video_find_h265_enc_std_sps(params, h265_get->stdSPSId);
            if (sps) {
               size_t sz = 0;
               vk_video_encode_h265_sps(sps, sizeof(tmp) - total, &sz, tmp + total);
               total += sz;
            }
         }
         if (h265_get->writeStdPPS) {
            const StdVideoH265PictureParameterSet *pps =
               vk_video_find_h265_enc_std_pps(params, h265_get->stdPPSId);
            if (pps) {
               size_t sz = 0;
               vk_video_encode_h265_pps(pps, sizeof(tmp) - total, &sz, tmp + total);
               total += sz;
            }
         }
      }
   }

   if (pFeedbackInfo) {
      pFeedbackInfo->hasOverrides = VK_FALSE;
      vk_foreach_struct (ext, pFeedbackInfo->pNext) {
         if (ext->sType == VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_FEEDBACK_INFO_KHR) {
            VkVideoEncodeH264SessionParametersFeedbackInfoKHR *fb =
               (VkVideoEncodeH264SessionParametersFeedbackInfoKHR *)ext;
            fb->hasStdSPSOverrides = VK_FALSE;
            fb->hasStdPPSOverrides = VK_FALSE;
         } else if (ext->sType == VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_FEEDBACK_INFO_KHR) {
            VkVideoEncodeH265SessionParametersFeedbackInfoKHR *fb =
               (VkVideoEncodeH265SessionParametersFeedbackInfoKHR *)ext;
            fb->hasStdVPSOverrides = VK_FALSE;
            fb->hasStdSPSOverrides = VK_FALSE;
            fb->hasStdPPSOverrides = VK_FALSE;
         }
      }
   }

   if (!pData) {
      *pDataSize = total;
      return VK_SUCCESS;
   }
   size_t copy = MIN2(*pDataSize, total);
   if (copy > 0)
      memcpy(pData, tmp, copy);
   *pDataSize = copy;
   return (copy < total) ? VK_INCOMPLETE : VK_SUCCESS;
}

/* =========================================================================
 * Command buffer recording
 * ========================================================================= */

void pvr_video_free_decode_sub_cmd(struct pvr_cmd_buffer *cmd_buffer,
                                   struct pvr_sub_cmd_video_decode *cmd)
{
   if (cmd->slice_offsets) {
      vk_free(&cmd_buffer->vk.pool->alloc, cmd->slice_offsets);
      cmd->slice_offsets = NULL;
   }
}

VKAPI_ATTR void VKAPI_CALL
pvr_CmdBeginVideoCodingKHR(VkCommandBuffer commandBuffer,
                           const VkVideoBeginCodingInfoKHR *pBeginInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_video_session, session, pBeginInfo->videoSession);
   VK_FROM_HANDLE(vk_video_session_parameters, params,
                  pBeginInfo->videoSessionParameters);

   struct pvr_cmd_video_state *vs = &cmd_buffer->state.video;
   struct pvr_query_pool *fb_pool = vs->feedback_pool;
   uint32_t fb_query = vs->feedback_query;
   memset(vs, 0, sizeof(*vs));
   vs->session = session;
   vs->params = params;
   vs->feedback_pool = fb_pool;
   vs->feedback_query = fb_query;

   for (uint32_t i = 0; i < pBeginInfo->referenceSlotCount; i++) {
      const VkVideoReferenceSlotInfoKHR *slot = &pBeginInfo->pReferenceSlots[i];
      if (slot->slotIndex >= 0 && slot->slotIndex < (int32_t)PVR_VIDEO_MAX_DPB_SLOTS &&
          slot->pPictureResource) {
         VK_FROM_HANDLE(pvr_image_view, iview, slot->pPictureResource->imageViewBinding);
         vs->bound_refs[slot->slotIndex].valid = true;
         vs->bound_refs[slot->slotIndex].view = iview;
         vs->bound_refs[slot->slotIndex].layer =
            slot->pPictureResource->baseArrayLayer;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
pvr_CmdControlVideoCodingKHR(VkCommandBuffer commandBuffer,
                             const VkVideoCodingControlInfoKHR *pCodingControlInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_cmd_video_state *vs = &cmd_buffer->state.video;
   if (!vs->session || !pCodingControlInfo)
      return;

   if (pCodingControlInfo->flags & VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR) {
      vs->session->enc_gop_open = false;
      vs->session->enc_gop_idx = 0;
   }
   if (pCodingControlInfo->flags & VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR) {
      const VkVideoEncodeRateControlInfoKHR *rc =
         vk_find_struct_const(pCodingControlInfo->pNext, VIDEO_ENCODE_RATE_CONTROL_INFO_KHR);
      if (rc) {
         if (rc->rateControlMode == VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR &&
             rc->layerCount > 0u && rc->pLayers) {
            vs->session->enc_rate_cbr = true;
            uint64_t bps = rc->pLayers[0].averageBitrate;
            vs->session->enc_cbr_bps = (bps > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)bps;
            vs->session->enc_fps_num = rc->pLayers[0].frameRateNumerator ? rc->pLayers[0].frameRateNumerator : 30u;
            vs->session->enc_fps_den = rc->pLayers[0].frameRateDenominator ? rc->pLayers[0].frameRateDenominator : 1u;
         } else {
            vs->session->enc_rate_cbr = false;
            vs->session->enc_cbr_bps = 0u;
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
pvr_CmdEndVideoCodingKHR(VkCommandBuffer commandBuffer,
                         const VkVideoEndCodingInfoKHR *pEndCodingInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   (void)pEndCodingInfo;
   struct pvr_query_pool *fb_pool = cmd_buffer->state.video.feedback_pool;
   uint32_t fb_query = cmd_buffer->state.video.feedback_query;
   memset(&cmd_buffer->state.video, 0, sizeof(cmd_buffer->state.video));
   cmd_buffer->state.video.feedback_pool = fb_pool;
   cmd_buffer->state.video.feedback_query = fb_query;
}

VKAPI_ATTR void VKAPI_CALL
pvr_CmdEncodeVideoKHR(VkCommandBuffer commandBuffer,
                      const VkVideoEncodeInfoKHR *pEncodeInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, dst_buf, pEncodeInfo->dstBuffer);
   struct pvr_cmd_video_state *vs = &cmd_buffer->state.video;

   if (!vs->session || !vs->session->is_encode || !dst_buf || !dst_buf->vma || !dst_buf->vma->bo)
      return;
   if (pEncodeInfo->srcPictureResource.imageViewBinding == VK_NULL_HANDLE)
      return;

   struct pvr_sub_cmd_video_encode *sub = NULL;
   VkResult result = pvr_cmd_buffer_add_video_encode_sub_cmd(cmd_buffer, &sub);
   if (result != VK_SUCCESS || !sub)
      return;

   VK_FROM_HANDLE(pvr_image_view, src_view,
                  pEncodeInfo->srcPictureResource.imageViewBinding);
   sub->session = vs->session;
   sub->params = vs->params;
   sub->src_image = (struct pvr_image *)pvr_image_view_get_image(src_view);
   sub->src_layer = pEncodeInfo->srcPictureResource.baseArrayLayer;
   sub->coded_width = pEncodeInfo->srcPictureResource.codedExtent.width;
   sub->coded_height = pEncodeInfo->srcPictureResource.codedExtent.height;
   sub->dst_bo = dst_buf->vma->bo;
   sub->dst_offset = dst_buf->vma->bo_offset + pEncodeInfo->dstBufferOffset;
   sub->dst_range = pEncodeInfo->dstBufferRange;
   sub->is_h265 = vs->session->is_encode_h265;
   sub->qp = 26u;
   sub->cabac = 1u;
   sub->high_profile = (!sub->is_h265 &&
                        vs->session->vk.h264.profile_idc == STD_VIDEO_H264_PROFILE_IDC_HIGH);
   sub->rate_cbr = vs->session->enc_rate_cbr;
   sub->cbr_bps = vs->session->enc_cbr_bps;
   sub->fps_num = vs->session->enc_fps_num ? vs->session->enc_fps_num : 30u;
   sub->fps_den = vs->session->enc_fps_den ? vs->session->enc_fps_den : 1u;
   sub->feedback_pool = vs->feedback_pool;
   sub->feedback_query = vs->feedback_query;

   if (!sub->is_h265) {
      const VkVideoEncodeH264PictureInfoKHR *h264_pic =
         vk_find_struct_const(pEncodeInfo->pNext, VIDEO_ENCODE_H264_PICTURE_INFO_KHR);
      if (h264_pic) {
         if (h264_pic->pStdPictureInfo) {
            sub->is_p_frame =
               (h264_pic->pStdPictureInfo->primary_pic_type == STD_VIDEO_H264_PICTURE_TYPE_P) &&
               (pEncodeInfo->referenceSlotCount > 0u);
         }
         if (h264_pic->naluSliceEntryCount > 0u && h264_pic->pNaluSliceEntries) {
            int32_t cqp = h264_pic->pNaluSliceEntries[0].constantQp;
            if (cqp >= 0 && cqp <= 51)
               sub->qp = (uint32_t)cqp;
         }
         if (vs->params && h264_pic->pStdPictureInfo) {
            const StdVideoH264PictureParameterSet *pps =
               vk_video_find_h264_enc_std_pps(vs->params, h264_pic->pStdPictureInfo->pic_parameter_set_id);
            if (pps)
               sub->cabac = pps->flags.entropy_coding_mode_flag ? 1u : 0u;
         }
      }
   } else {
      const VkVideoEncodeH265PictureInfoKHR *h265_pic =
         vk_find_struct_const(pEncodeInfo->pNext, VIDEO_ENCODE_H265_PICTURE_INFO_KHR);
      if (h265_pic) {
         if (h265_pic->pStdPictureInfo) {
            sub->is_p_frame =
               (h265_pic->pStdPictureInfo->pic_type == STD_VIDEO_H265_PICTURE_TYPE_P) &&
               (pEncodeInfo->referenceSlotCount > 0u);
         }
         if (h265_pic->naluSliceSegmentEntryCount > 0u && h265_pic->pNaluSliceSegmentEntries) {
            int32_t cqp = h265_pic->pNaluSliceSegmentEntries[0].constantQp;
            if (cqp >= 0 && cqp <= 51)
               sub->qp = (uint32_t)cqp;
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
pvr_CmdDecodeVideoKHR(VkCommandBuffer commandBuffer,
                      const VkVideoDecodeInfoKHR *pDecodeInfo)
{
   VK_FROM_HANDLE(pvr_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, src_buf, pDecodeInfo->srcBuffer);
   struct pvr_cmd_video_state *vs = &cmd_buffer->state.video;

   if (!vs->session || !src_buf || !src_buf->vma || !src_buf->vma->bo)
      return;

   struct pvr_sub_cmd_video_decode *sub = NULL;
   VkResult result = pvr_cmd_buffer_add_video_decode_sub_cmd(cmd_buffer, &sub);
   if (result != VK_SUCCESS || !sub)
      return;

   sub->session = vs->session;
   sub->params = vs->params;
   sub->src_bo = src_buf->vma->bo;
   sub->src_offset = src_buf->vma->bo_offset + pDecodeInfo->srcBufferOffset;
   sub->src_range = pDecodeInfo->srcBufferRange;

   if (pDecodeInfo->dstPictureResource.imageViewBinding != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(pvr_image_view, dst_view,
                     pDecodeInfo->dstPictureResource.imageViewBinding);
      sub->dst_image = (struct pvr_image *)pvr_image_view_get_image(dst_view);
      sub->dst_layer = pDecodeInfo->dstPictureResource.baseArrayLayer;
   }

   sub->setup_slot_index = -1;
   if (pDecodeInfo->pSetupReferenceSlot &&
       pDecodeInfo->pSetupReferenceSlot->pPictureResource) {
      sub->setup_slot_index = pDecodeInfo->pSetupReferenceSlot->slotIndex;
      VK_FROM_HANDLE(pvr_image_view, setup_view,
                     pDecodeInfo->pSetupReferenceSlot->pPictureResource->imageViewBinding);
      sub->setup_image = (struct pvr_image *)pvr_image_view_get_image(setup_view);
      sub->setup_layer = pDecodeInfo->pSetupReferenceSlot->pPictureResource->baseArrayLayer;

      const VkVideoDecodeH264DpbSlotInfoKHR *h264_setup =
         vk_find_struct_const(pDecodeInfo->pSetupReferenceSlot->pNext,
                              VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR);
      if (h264_setup && h264_setup->pStdReferenceInfo)
         sub->h264_setup_ref = *h264_setup->pStdReferenceInfo;

      const VkVideoDecodeH265DpbSlotInfoKHR *h265_setup =
         vk_find_struct_const(pDecodeInfo->pSetupReferenceSlot->pNext,
                              VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR);
      if (h265_setup && h265_setup->pStdReferenceInfo)
         sub->h265_setup_ref = *h265_setup->pStdReferenceInfo;
   }

   sub->ref_count = 0;
   for (uint32_t i = 0;
        i < pDecodeInfo->referenceSlotCount && sub->ref_count < PVR_VIDEO_MAX_DPB_SLOTS;
        i++) {
      const VkVideoReferenceSlotInfoKHR *rs = &pDecodeInfo->pReferenceSlots[i];
      if (rs->slotIndex < 0 || !rs->pPictureResource)
         continue;
      struct pvr_video_decode_ref_slot *dst_ref = &sub->refs[sub->ref_count++];
      memset(dst_ref, 0, sizeof(*dst_ref));
      dst_ref->slot_index = rs->slotIndex;
      VK_FROM_HANDLE(pvr_image_view, rv, rs->pPictureResource->imageViewBinding);
      dst_ref->image = (struct pvr_image *)pvr_image_view_get_image(rv);
      dst_ref->layer = rs->pPictureResource->baseArrayLayer;

      const VkVideoDecodeH264DpbSlotInfoKHR *h264_ref =
         vk_find_struct_const(rs->pNext, VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR);
      if (h264_ref && h264_ref->pStdReferenceInfo)
         dst_ref->h264 = *h264_ref->pStdReferenceInfo;

      const VkVideoDecodeH265DpbSlotInfoKHR *h265_ref =
         vk_find_struct_const(rs->pNext, VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR);
      if (h265_ref && h265_ref->pStdReferenceInfo)
         dst_ref->h265 = *h265_ref->pStdReferenceInfo;
   }

   const VkVideoDecodeH264PictureInfoKHR *h264_pic =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_DECODE_H264_PICTURE_INFO_KHR);
   const VkVideoDecodeH265PictureInfoKHR *h265_pic =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_DECODE_H265_PICTURE_INFO_KHR);

   if (h264_pic && h264_pic->pStdPictureInfo) {
      sub->is_h265 = false;
      sub->h264_pic = *h264_pic->pStdPictureInfo;
      sub->slice_count = h264_pic->sliceCount;
      if (sub->slice_count > 0u && h264_pic->pSliceOffsets) {
         sub->slice_offsets =
            vk_alloc(&cmd_buffer->vk.pool->alloc,
                     sub->slice_count * sizeof(uint32_t), 4,
                     VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
         if (sub->slice_offsets) {
            memcpy(sub->slice_offsets, h264_pic->pSliceOffsets,
                   sub->slice_count * sizeof(uint32_t));
         }
      }
   } else if (h265_pic && h265_pic->pStdPictureInfo) {
      sub->is_h265 = true;
      sub->h265_pic = *h265_pic->pStdPictureInfo;
      sub->slice_count = h265_pic->sliceSegmentCount;
      if (sub->slice_count > 0u && h265_pic->pSliceSegmentOffsets) {
         sub->slice_offsets =
            vk_alloc(&cmd_buffer->vk.pool->alloc,
                     sub->slice_count * sizeof(uint32_t), 4,
                     VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
         if (sub->slice_offsets) {
            memcpy(sub->slice_offsets, h265_pic->pSliceSegmentOffsets,
                   sub->slice_count * sizeof(uint32_t));
         }
      }
   }
}

/* =========================================================================
 * Helper: extract BO handle + plane offsets from a VkImage (NV12)
 * ========================================================================= */

static bool pvr_video_image_planes(struct pvr_image *img,
                                   uint32_t layer,
                                   uint32_t *out_bo_handle,
                                   uint64_t *out_luma_off,
                                   uint64_t *out_chroma_off,
                                   uint32_t *out_y_pitch,
                                   uint32_t *out_uv_pitch)
{
   if (!img || !img->vma || !img->vma->bo || img->plane_count < 2u)
      return false;
   struct pvr_wddm_winsys_bo *wbo = to_pvr_wddm_winsys_bo(img->vma->bo);
   *out_bo_handle = wbo->handle;
   *out_luma_off = img->vma->bo_offset + img->planes[0].offset +
                   (uint64_t)layer * img->planes[0].layer_size;
   *out_chroma_off = img->vma->bo_offset + img->planes[1].offset +
                     (uint64_t)layer * img->planes[1].layer_size;
   *out_y_pitch = img->planes[0].mip_levels[0].pitch;
   *out_uv_pitch = img->planes[1].mip_levels[0].pitch;
   return true;
}

static void pvr_video_copy_dpb_to_image(struct pvr_wddm_winsys *ws,
                                        struct pvr_video_session *session,
                                        uint32_t dpb_slot,
                                        struct pvr_image *dst_img,
                                        uint32_t dst_layer,
                                        uint32_t coded_h)
{
   if (!dst_img || dpb_slot >= ARRAY_SIZE(session->dpb_bo) ||
       !session->dpb_bo[dpb_slot] || !session->dpb_map[dpb_slot])
      return;

   uint32_t d_bo = 0, d_y_pitch = 0, d_uv_pitch = 0;
   uint64_t d_y = 0, d_uv = 0;
   if (!pvr_video_image_planes(dst_img, dst_layer, &d_bo, &d_y, &d_uv,
                               &d_y_pitch, &d_uv_pitch))
      return;

   uint8_t *d_map = NULL;
   bool d_need_unmap = false;
   if (dst_img->vma->bo->map) {
      d_map = (uint8_t *)dst_img->vma->bo->map;
   } else if (SunxiWddmBoCpuMap(ws->adapter, d_bo, (void **)&d_map) >= 0) {
      d_need_unmap = true;
   }

   if (d_map) {
      const uint8_t *s_map = (const uint8_t *)session->dpb_map[dpb_slot];
      uint32_t copy_yw = MIN2(session->dpb_pitch, d_y_pitch);
      uint32_t copy_uvw = MIN2(session->dpb_pitch, d_uv_pitch);
      uint32_t rows = MIN2(pvr_align_up32(coded_h, 16u),
                           dst_img->planes[0].physical_extent.height);
      for (uint32_t r = 0; r < rows; r++)
         memcpy(d_map + d_y + (uint64_t)r * d_y_pitch,
                s_map + (uint64_t)r * session->dpb_pitch, copy_yw);
      uint32_t uv_rows = MIN2(rows / 2u, dst_img->planes[1].physical_extent.height);
      for (uint32_t r = 0; r < uv_rows; r++)
         memcpy(d_map + d_uv + (uint64_t)r * d_uv_pitch,
                s_map + session->dpb_y_bytes + (uint64_t)r * session->dpb_pitch, copy_uvw);
      MemoryBarrier();
      SunxiWddmBoSync(ws->adapter, d_bo, 0, 0);
   }

   if (d_need_unmap)
      SunxiWddmBoCpuUnmap(ws->adapter, d_bo);
}

/* =========================================================================
 * H.264 slice header parser & Cedar VE submission
 * ========================================================================= */

struct pvr_h264_ref_cand {
   uint32_t ve_slot;
   int32_t poc;
   int32_t pic_num;
   bool is_long_term;
   uint32_t long_term_pic_num;
};

static void pvr_h264_build_ref_lists(const struct pvr_sub_cmd_video_decode *cmd,
                                     const StdVideoH264SequenceParameterSet *sps,
                                     uint8_t slice_type,
                                     const uint32_t slot_map[PVR_VIDEO_MAX_DPB_SLOTS],
                                     struct pvr_rbsp_reader *r,
                                     uint32_t num_l0,
                                     uint32_t num_l1,
                                     uint8_t out_list[2][SUNXI_VE_H264_MAX_REFS])
{
   struct pvr_h264_ref_cand cands[PVR_VIDEO_MAX_DPB_SLOTS];
   uint32_t ncand = 0;
   uint32_t max_fn = 1u << (sps->log2_max_frame_num_minus4 + 4u);
   int32_t cur_fn = (int32_t)cmd->h264_pic.frame_num;
   int32_t cur_poc = MIN2(cmd->h264_pic.PicOrderCnt[0], cmd->h264_pic.PicOrderCnt[1]);

   for (uint32_t i = 0; i < cmd->ref_count; i++) {
      const struct pvr_video_decode_ref_slot *rs = &cmd->refs[i];
      if (!rs->image || rs->slot_index < 0 ||
          rs->slot_index >= (int32_t)PVR_VIDEO_MAX_DPB_SLOTS)
         continue;
      struct pvr_h264_ref_cand *c = &cands[ncand++];
      c->ve_slot = slot_map[rs->slot_index];
      c->poc = MIN2(rs->h264.PicOrderCnt[0], rs->h264.PicOrderCnt[1]);
      c->is_long_term = rs->h264.flags.used_for_long_term_reference != 0u;
      if (c->is_long_term) {
         c->long_term_pic_num = rs->h264.FrameNum;
         c->pic_num = 0;
      } else {
         int32_t fn = (int32_t)rs->h264.FrameNum;
         c->pic_num = (fn > cur_fn) ? (fn - (int32_t)max_fn) : fn;
         c->long_term_pic_num = 0;
      }
   }

   uint32_t l0[SUNXI_VE_H264_MAX_REFS];
   uint32_t l1[SUNXI_VE_H264_MAX_REFS];
   uint32_t l0_cnt = 0, l1_cnt = 0;
   memset(l0, 0, sizeof(l0));
   memset(l1, 0, sizeof(l1));

   if (slice_type == 0u) { /* P slice */
      uint32_t st_idx[PVR_VIDEO_MAX_DPB_SLOTS], st_n = 0;
      uint32_t lt_idx[PVR_VIDEO_MAX_DPB_SLOTS], lt_n = 0;
      for (uint32_t i = 0; i < ncand; i++) {
         if (cands[i].is_long_term) lt_idx[lt_n++] = i;
         else st_idx[st_n++] = i;
      }
      /* Short-term descending pic_num */
      for (uint32_t i = 0; i < st_n; i++)
         for (uint32_t j = i + 1u; j < st_n; j++)
            if (cands[st_idx[j]].pic_num > cands[st_idx[i]].pic_num) {
               uint32_t t = st_idx[i]; st_idx[i] = st_idx[j]; st_idx[j] = t;
            }
      /* Long-term ascending long_term_pic_num */
      for (uint32_t i = 0; i < lt_n; i++)
         for (uint32_t j = i + 1u; j < lt_n; j++)
            if (cands[lt_idx[j]].long_term_pic_num < cands[lt_idx[i]].long_term_pic_num) {
               uint32_t t = lt_idx[i]; lt_idx[i] = lt_idx[j]; lt_idx[j] = t;
            }
      for (uint32_t i = 0; i < st_n; i++) l0[l0_cnt++] = st_idx[i];
      for (uint32_t i = 0; i < lt_n; i++) l0[l0_cnt++] = lt_idx[i];
   } else if (slice_type == 1u) { /* B slice */
      uint32_t before[PVR_VIDEO_MAX_DPB_SLOTS], nb = 0;
      uint32_t after[PVR_VIDEO_MAX_DPB_SLOTS], na = 0;
      uint32_t lt[PVR_VIDEO_MAX_DPB_SLOTS], nl = 0;
      for (uint32_t i = 0; i < ncand; i++) {
         if (cands[i].is_long_term) lt[nl++] = i;
         else if (cands[i].poc <= cur_poc) before[nb++] = i;
         else after[na++] = i;
      }
      /* before: descending POC */
      for (uint32_t i = 0; i < nb; i++)
         for (uint32_t j = i + 1u; j < nb; j++)
            if (cands[before[j]].poc > cands[before[i]].poc) {
               uint32_t t = before[i]; before[i] = before[j]; before[j] = t;
            }
      /* after: ascending POC */
      for (uint32_t i = 0; i < na; i++)
         for (uint32_t j = i + 1u; j < na; j++)
            if (cands[after[j]].poc < cands[after[i]].poc) {
               uint32_t t = after[i]; after[i] = after[j]; after[j] = t;
            }
      /* lt: ascending */
      for (uint32_t i = 0; i < nl; i++)
         for (uint32_t j = i + 1u; j < nl; j++)
            if (cands[lt[j]].long_term_pic_num < cands[lt[i]].long_term_pic_num) {
               uint32_t t = lt[i]; lt[i] = lt[j]; lt[j] = t;
            }
      for (uint32_t i = 0; i < nb; i++) l0[l0_cnt++] = before[i];
      for (uint32_t i = 0; i < na; i++) l0[l0_cnt++] = after[i];
      for (uint32_t i = 0; i < nl; i++) l0[l0_cnt++] = lt[i];

      for (uint32_t i = 0; i < na; i++) l1[l1_cnt++] = after[i];
      for (uint32_t i = 0; i < nb; i++) l1[l1_cnt++] = before[i];
      for (uint32_t i = 0; i < nl; i++) l1[l1_cnt++] = lt[i];

      if (l1_cnt > 1u && l1_cnt == l0_cnt &&
          memcmp(l0, l1, l1_cnt * sizeof(uint32_t)) == 0) {
         uint32_t t = l1[0]; l1[0] = l1[1]; l1[1] = t;
      }
   }

   /* Parse ref_pic_list_modification() */
   for (uint32_t list = 0; list < 2u; list++) {
      if (list == 0u && slice_type == 2u) continue;
      if (list == 1u && slice_type != 1u) continue;
      uint32_t mod_flag = rbsp_u(r, 1u);
      if (!mod_flag) continue;
      uint32_t *arr = (list == 0u) ? l0 : l1;
      uint32_t active = (list == 0u) ? num_l0 : num_l1;
      uint32_t ref_idx = 0;
      int32_t pred = cur_fn;
      for (;;) {
         uint32_t op = rbsp_ue(r);
         if (op == 3u || r->err) break;
         int32_t found = -1;
         if (op == 0u || op == 1u) {
            uint32_t diff = rbsp_ue(r) + 1u;
            if (op == 0u) {
               pred -= (int32_t)diff;
               if (pred < 0) pred += (int32_t)max_fn;
            } else {
               pred += (int32_t)diff;
               if (pred >= (int32_t)max_fn) pred -= (int32_t)max_fn;
            }
            int32_t target = (pred > cur_fn) ? (pred - (int32_t)max_fn) : pred;
            for (uint32_t i = 0; i < ncand; i++) {
               if (!cands[i].is_long_term && cands[i].pic_num == target) {
                  found = (int32_t)i;
                  break;
               }
            }
         } else if (op == 2u) {
            uint32_t lt_num = rbsp_ue(r);
            for (uint32_t i = 0; i < ncand; i++) {
               if (cands[i].is_long_term && cands[i].long_term_pic_num == lt_num) {
                  found = (int32_t)i;
                  break;
               }
            }
         }
         if (found >= 0 && ref_idx < SUNXI_VE_H264_MAX_REFS) {
            uint32_t limit = MIN2(active, SUNXI_VE_H264_MAX_REFS - 1u);
            for (uint32_t k = limit; k > ref_idx; k--)
               arr[k] = arr[k - 1u];
            arr[ref_idx++] = (uint32_t)found;
            if (list == 0u && ref_idx > l0_cnt) l0_cnt = ref_idx;
            if (list == 1u && ref_idx > l1_cnt) l1_cnt = ref_idx;
         }
      }
   }

   for (uint32_t i = 0; i < num_l0 && i < SUNXI_VE_H264_MAX_REFS; i++) {
      uint32_t ci = (i < l0_cnt) ? l0[i] : 0u;
      out_list[0][i] = (ncand > 0u) ? (uint8_t)(cands[ci].ve_slot << 1) : 0u;
   }
   for (uint32_t i = 0; i < num_l1 && i < SUNXI_VE_H264_MAX_REFS; i++) {
      uint32_t ci = (i < l1_cnt) ? l1[i] : 0u;
      out_list[1][i] = (ncand > 0u) ? (uint8_t)(cands[ci].ve_slot << 1) : 0u;
   }
}

static VkResult pvr_video_decode_h264(struct pvr_wddm_winsys *ws,
                                      struct pvr_sub_cmd_video_decode *cmd,
                                      const uint8_t *src_ptr)
{
   struct pvr_video_session *session = cmd->session;
   const StdVideoH264SequenceParameterSet *sps =
      vk_video_find_h264_dec_std_sps(cmd->params, cmd->h264_pic.seq_parameter_set_id);
   const StdVideoH264PictureParameterSet *pps =
      vk_video_find_h264_dec_std_pps(cmd->params, cmd->h264_pic.pic_parameter_set_id);
   if (!sps || !pps)
      return VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR;

   struct pvr_image *cur_img = cmd->setup_image ? cmd->setup_image : cmd->dst_image;
   uint32_t cur_layer = cmd->setup_image ? cmd->setup_layer : cmd->dst_layer;
   if (!cur_img)
      return VK_ERROR_UNKNOWN;

   /* Map Vulkan DPB slot indices -> Cedar VE frame slots 0..17 */
   uint32_t slot_map[PVR_VIDEO_MAX_DPB_SLOTS];
   memset(slot_map, 0, sizeof(slot_map));

   uint32_t cur_ve_slot = (cmd->setup_slot_index >= 0 &&
                           cmd->setup_slot_index < (int32_t)PVR_VIDEO_MAX_DPB_SLOTS)
                             ? (uint32_t)cmd->setup_slot_index
                             : 16u;

   VkResult dpb_res = pvr_video_ensure_dpb_bo(ws, session, cur_ve_slot);
   if (dpb_res != VK_SUCCESS)
      return dpb_res;

   uint32_t slice_cnt = cmd->slice_count > 0u ? cmd->slice_count : 1u;

   for (uint32_t s = 0; s < slice_cnt; s++) {
      uint32_t off = cmd->slice_offsets ? cmd->slice_offsets[s] : 0u;
      uint32_t end = (cmd->slice_offsets && s + 1u < slice_cnt)
                        ? cmd->slice_offsets[s + 1u]
                        : (uint32_t)cmd->src_range;
      if (off >= end || end > cmd->src_range)
         return VK_ERROR_UNKNOWN;

      uint32_t nal_len = 0;
      const uint8_t *nal = strip_start_code(src_ptr + off, end - off, &nal_len);
      while (nal_len > 0u && nal[nal_len - 1u] == 0u)
         nal_len--;
      if (nal_len < 2u)
         return VK_ERROR_UNKNOWN;

      VkResult res = pvr_video_ensure_bitstream_bo(ws, session, nal_len);
      if (res != VK_SUCCESS)
         return res;

      memcpy(session->bitstream_map, nal, nal_len);
      memset((uint8_t *)session->bitstream_map + nal_len, 0, PVR_VE_BITSTREAM_TAIL);
      MemoryBarrier();

      uint8_t nal_ref_idc = (nal[0] >> 5) & 3u;
      uint8_t nal_unit_type = nal[0] & 0x1fu;
      bool is_idr = (nal_unit_type == 5u);

      struct pvr_rbsp_reader br;
      rbsp_init(&br, nal, nal_len, 1u);

      uint32_t first_mb_in_slice = rbsp_ue(&br);
      uint32_t slice_type_raw = rbsp_ue(&br);
      uint8_t slice_type = (uint8_t)(slice_type_raw % 5u);
      if (slice_type > 2u) slice_type = 2u;
      (void)rbsp_ue(&br); /* pps_id */
      (void)rbsp_u(&br, sps->log2_max_frame_num_minus4 + 4u);

      uint8_t field_pic = 0, bottom_field = 0;
      if (!sps->flags.frame_mbs_only_flag) {
         field_pic = (uint8_t)rbsp_u(&br, 1u);
         if (field_pic)
            bottom_field = (uint8_t)rbsp_u(&br, 1u);
      }
      if (is_idr)
         (void)rbsp_ue(&br); /* idr_pic_id */

      if (sps->pic_order_cnt_type == 0) {
         (void)rbsp_u(&br, sps->log2_max_pic_order_cnt_lsb_minus4 + 4u);
         if (pps->flags.bottom_field_pic_order_in_frame_present_flag && !field_pic)
            (void)rbsp_se(&br);
      } else if (sps->pic_order_cnt_type == 1 &&
                 !sps->flags.delta_pic_order_always_zero_flag) {
         (void)rbsp_se(&br);
         if (pps->flags.bottom_field_pic_order_in_frame_present_flag && !field_pic)
            (void)rbsp_se(&br);
      }
      if (pps->flags.redundant_pic_cnt_present_flag)
         (void)rbsp_ue(&br);

      uint8_t direct_spatial = 0;
      if (slice_type == 1u)
         direct_spatial = (uint8_t)rbsp_u(&br, 1u);

      uint32_t num_l0 = 0, num_l1 = 0;
      if (slice_type == 0u || slice_type == 1u) {
         num_l0 = pps->num_ref_idx_l0_default_active_minus1 + 1u;
         if (slice_type == 1u)
            num_l1 = pps->num_ref_idx_l1_default_active_minus1 + 1u;
         if (rbsp_u(&br, 1u)) {
            num_l0 = rbsp_ue(&br) + 1u;
            if (slice_type == 1u)
               num_l1 = rbsp_ue(&br) + 1u;
         }
      }

      SUNXI_GPU_ESC_ACCEL_VE_H264 *req = (SUNXI_GPU_ESC_ACCEL_VE_H264 *)session->req_buf;
      SUNXI_VE_SLICE_DESC *d = (SUNXI_VE_SLICE_DESC *)(req + 1);
      memset(session->req_buf, 0, session->req_buf_size);

      req->desc_abi = SUNXI_VE_SLICE_DESC_ABI;
      req->desc_bytes = (uint32_t)sizeof(*d);
      req->bitstream_bo = session->bitstream_bo;
      req->pic_info_bo = session->work_bo;
      req->neighbor_bo = session->work_bo;
      req->deblock_bo = session->work_bo;
      req->intra_pred_bo = session->work_bo;

      /* Populate DPB slots first so slot_map is ready */
      for (uint32_t i = 0; i < cmd->ref_count; i++) {
         const struct pvr_video_decode_ref_slot *rs = &cmd->refs[i];
         if (!rs->image || rs->slot_index < 0 ||
             rs->slot_index >= (int32_t)PVR_VIDEO_MAX_DPB_SLOTS)
            continue;
         uint32_t vs_idx = (uint32_t)rs->slot_index;
         slot_map[rs->slot_index] = vs_idx;
         if (pvr_video_ensure_dpb_bo(ws, session, vs_idx) != VK_SUCCESS)
            continue;
         req->frames[vs_idx].picture_bo = session->dpb_bo[vs_idx];
         req->frames[vs_idx].mv_col_bo = session->mv_col_bo[vs_idx];
         SUNXI_VE_H264_FRAME *f = &d->H264.Frames[vs_idx];
         f->LumaPhys = 0;
         f->ChromaPhys = session->dpb_y_bytes;
         f->MvColPhys = 0;
         f->MvColFieldBytes = session->mv_col_field_bytes;
         f->TopFieldOrderCnt = rs->h264.PicOrderCnt[0];
         f->BottomFieldOrderCnt = rs->h264.PicOrderCnt[1];
         f->Structure = SUNXI_VE_H264_PIC_FRAME;
         f->TopIsReference = rs->h264.flags.top_field_flag ? 1u : 1u;
         f->BottomIsReference = rs->h264.flags.bottom_field_flag ? 1u : 1u;
      }

      /* Current picture slot */
      req->frames[cur_ve_slot].picture_bo = session->dpb_bo[cur_ve_slot];
      req->frames[cur_ve_slot].mv_col_bo = session->mv_col_bo[cur_ve_slot];
      SUNXI_VE_H264_FRAME *cf = &d->H264.Frames[cur_ve_slot];
      cf->LumaPhys = 0;
      cf->ChromaPhys = session->dpb_y_bytes;
      cf->MvColPhys = 0;
      cf->MvColFieldBytes = session->mv_col_field_bytes;
      cf->TopFieldOrderCnt = cmd->h264_pic.PicOrderCnt[0];
      cf->BottomFieldOrderCnt = cmd->h264_pic.PicOrderCnt[1];
      cf->Structure = SUNXI_VE_H264_PIC_FRAME;
      cf->TopIsReference = 1u;
      cf->BottomIsReference = 1u;

      pvr_h264_build_ref_lists(cmd, sps, slice_type, slot_map, &br,
                               num_l0, num_l1, d->H264.RefList);

      /* pred_weight_table() */
      if ((pps->flags.weighted_pred_flag && slice_type == 0u) ||
          (pps->weighted_bipred_idc == 1u && slice_type == 1u)) {
         d->H264.UseWeightTable = 1u;
         d->H264.LumaLog2WeightDenom = (uint8_t)rbsp_ue(&br);
         d->H264.ChromaLog2WeightDenom = (uint8_t)rbsp_ue(&br);
         int16_t def_lw = (int16_t)(1u << d->H264.LumaLog2WeightDenom);
         int16_t def_cw = (int16_t)(1u << d->H264.ChromaLog2WeightDenom);
         for (uint32_t list = 0; list < (slice_type == 1u ? 2u : 1u); list++) {
            uint32_t n = (list == 0u) ? num_l0 : num_l1;
            for (uint32_t i = 0; i < n && i < SUNXI_VE_H264_MAX_REFS; i++) {
               SUNXI_VE_H264_WEIGHT *w = &d->H264.Weights[list][i];
               if (rbsp_u(&br, 1u)) {
                  w->LumaWeight = (int16_t)rbsp_se(&br);
                  w->LumaOffset = (int16_t)rbsp_se(&br);
               } else {
                  w->LumaWeight = def_lw;
                  w->LumaOffset = 0;
               }
               if (rbsp_u(&br, 1u)) {
                  w->ChromaWeight[0] = (int16_t)rbsp_se(&br);
                  w->ChromaOffset[0] = (int16_t)rbsp_se(&br);
                  w->ChromaWeight[1] = (int16_t)rbsp_se(&br);
                  w->ChromaOffset[1] = (int16_t)rbsp_se(&br);
               } else {
                  w->ChromaWeight[0] = def_cw;
                  w->ChromaOffset[0] = 0;
                  w->ChromaWeight[1] = def_cw;
                  w->ChromaOffset[1] = 0;
               }
            }
         }
      }

      /* dec_ref_pic_marking() */
      if (is_idr) {
         (void)rbsp_u(&br, 1u);
         (void)rbsp_u(&br, 1u);
      } else if (nal_ref_idc != 0u) {
         if (rbsp_u(&br, 1u)) {
            for (;;) {
               uint32_t op = rbsp_ue(&br);
               if (op == 0u || br.err) break;
               if (op == 1u || op == 3u) (void)rbsp_ue(&br);
               if (op == 2u) (void)rbsp_ue(&br);
               if (op == 3u || op == 6u) (void)rbsp_ue(&br);
               if (op == 4u) (void)rbsp_ue(&br);
            }
         }
      }

      uint8_t cabac_init_idc = 0;
      if (pps->flags.entropy_coding_mode_flag && slice_type != 2u)
         cabac_init_idc = (uint8_t)rbsp_ue(&br);

      int32_t slice_qp_delta = rbsp_se(&br);
      uint8_t disable_deblock = 0;
      int8_t alpha = 0, beta = 0;
      if (pps->flags.deblocking_filter_control_present_flag) {
         disable_deblock = (uint8_t)rbsp_ue(&br);
         if (disable_deblock != 1u) {
            alpha = (int8_t)rbsp_se(&br);
            beta = (int8_t)rbsp_se(&br);
         }
      }

      if (br.err)
         return VK_ERROR_UNKNOWN;

      d->Codec = SunxiVeCodecH264;
      d->BitstreamPhys = 0;
      d->BitstreamBytes = nal_len;
      d->SliceDataBitOffset = br.rbsp_bits;
      d->PicInfoPhys = session->pic_info_off;
      d->NeighborPhys = session->neighbor_off;
      d->DeblockPhys = session->deblock_off;
      d->IntraPredPhys = session->intra_pred_off;
      d->Pitch = session->dpb_pitch;

      d->H264.PicWidthInMbs = (uint16_t)(sps->pic_width_in_mbs_minus1 + 1u);
      d->H264.PicHeightInMapUnits = (uint16_t)(sps->pic_height_in_map_units_minus1 + 1u);
      d->H264.ChromaFormatIdc = 1u;
      d->H264.FrameMbsOnly = sps->flags.frame_mbs_only_flag ? 1u : 0u;
      d->H264.MbAdaptiveFrameField = sps->flags.mb_adaptive_frame_field_flag ? 1u : 0u;
      d->H264.Direct8x8Inference = sps->flags.direct_8x8_inference_flag ? 1u : 0u;

      d->H264.EntropyCodingMode = pps->flags.entropy_coding_mode_flag ? 1u : 0u;
      d->H264.Transform8x8Mode = pps->flags.transform_8x8_mode_flag ? 1u : 0u;
      d->H264.ConstrainedIntraPred = pps->flags.constrained_intra_pred_flag ? 1u : 0u;
      d->H264.WeightedPred = pps->flags.weighted_pred_flag ? 1u : 0u;
      d->H264.WeightedBipredIdc = pps->weighted_bipred_idc;
      d->H264.NumRefIdxL0DefaultActive = pps->num_ref_idx_l0_default_active_minus1 + 1u;
      d->H264.NumRefIdxL1DefaultActive = pps->num_ref_idx_l1_default_active_minus1 + 1u;
      d->H264.ChromaQpIndexOffset = pps->chroma_qp_index_offset;
      d->H264.SecondChromaQpIndexOffset = pps->second_chroma_qp_index_offset;

      d->H264.SliceType = slice_type;
      d->H264.NalRefIdc = nal_ref_idc;
      d->H264.FieldPic = field_pic;
      d->H264.BottomField = bottom_field;
      d->H264.FirstSliceOfPicture = (s == 0u) ? 1u : 0u;
      d->H264.DirectSpatialMvPred = direct_spatial;
      d->H264.CabacInitIdc = cabac_init_idc;
      d->H264.DisableDeblockingFilterIdc = disable_deblock;
      d->H264.SliceAlphaC0OffsetDiv2 = alpha;
      d->H264.SliceBetaOffsetDiv2 = beta;
      d->H264.SliceQp = (uint8_t)CLAMP(26 + pps->pic_init_qp_minus26 + slice_qp_delta, 0, 51);
      d->H264.NumRefIdxL0Active = (uint8_t)num_l0;
      d->H264.NumRefIdxL1Active = (uint8_t)num_l1;
      d->H264.FirstMbInSlice = first_mb_in_slice;
      d->H264.CurrentFrame = (uint8_t)cur_ve_slot;

      if (sps->flags.seq_scaling_matrix_present_flag ||
          pps->flags.pic_scaling_matrix_present_flag) {
         StdVideoH264ScalingLists sl;
         vk_video_derive_h264_scaling_list(sps, pps, &sl);
         d->H264.UseScalingLists = 1u;
         memcpy(d->H264.Scaling4x4, sl.ScalingList4x4, sizeof(d->H264.Scaling4x4));
         memcpy(d->H264.Scaling8x8[0], sl.ScalingList8x8[0], 64u);
         memcpy(d->H264.Scaling8x8[1], sl.ScalingList8x8[1], 64u);
      }

      int32_t st = SunxiWddmEscape(ws->adapter, SunxiGpuEscAccelVeH264,
                                   session->req_buf, session->req_buf_size);
      if (st < 0 || req->check != 0u || req->fits == 0u ||
          (req->irq_status & SUNXI_VE_H264_STAT_ERROR)) {
         mesa_loge("pvr_video H.264 decode failed: st=0x%x check=%u fits=%u irq=0x%x mbs=%u "
                   "(nal0=0x%02x len=%u bitoff=%u stype=%u qp=%u cabac=%u t8x8=%u mbs=%ux%u pitch=%u)",
                   st, req->check, req->fits, req->irq_status, req->decoded_mbs,
                   nal[0], nal_len, d->SliceDataBitOffset, d->H264.SliceType, d->H264.SliceQp,
                   d->H264.EntropyCodingMode, d->H264.Transform8x8Mode,
                   d->H264.PicWidthInMbs, d->H264.PicHeightInMapUnits, d->Pitch);
         return VK_ERROR_DEVICE_LOST;
      }
   }

   SunxiWddmBoSync(ws->adapter, session->dpb_bo[cur_ve_slot], 0, 0);
   uint32_t coded_h = (sps->pic_height_in_map_units_minus1 + 1u) * 16u;
   pvr_video_copy_dpb_to_image(ws, session, cur_ve_slot,
                               cmd->dst_image, cmd->dst_layer, coded_h);
   if (cmd->setup_image &&
       (cmd->setup_image != cmd->dst_image || cmd->setup_layer != cmd->dst_layer)) {
      pvr_video_copy_dpb_to_image(ws, session, cur_ve_slot,
                                  cmd->setup_image, cmd->setup_layer, coded_h);
   }
   return VK_SUCCESS;
}

/* =========================================================================
 * H.265 (HEVC) slice segment header parser & Cedar VE submission
 * ========================================================================= */

static uint32_t hevc_parse_inline_st_rps(struct pvr_rbsp_reader *r,
                                         const StdVideoH265SequenceParameterSet *sps,
                                         uint32_t *out_num_neg_used,
                                         uint32_t *out_num_pos_used)
{
   uint32_t used_neg = 0, used_pos = 0;
   uint32_t inter_pred = 0;
   if (sps && sps->num_short_term_ref_pic_sets != 0u)
      inter_pred = rbsp_u(r, 1u);
   if (inter_pred) {
      uint32_t delta_idx_minus1 = rbsp_ue(r);
      uint32_t ref_idx = (sps->num_short_term_ref_pic_sets > delta_idx_minus1 + 1u)
                            ? (sps->num_short_term_ref_pic_sets - (delta_idx_minus1 + 1u))
                            : 0u;
      (void)rbsp_u(r, 1u); /* delta_rps_sign */
      (void)rbsp_ue(r);    /* abs_delta_rps_minus1 */
      uint32_t num_delta_pocs = 0;
      if (sps->pShortTermRefPicSet && ref_idx < sps->num_short_term_ref_pic_sets) {
         num_delta_pocs = sps->pShortTermRefPicSet[ref_idx].num_negative_pics +
                          sps->pShortTermRefPicSet[ref_idx].num_positive_pics;
      }
      for (uint32_t j = 0; j <= num_delta_pocs; j++) {
         uint32_t used = rbsp_u(r, 1u);
         if (used)
            used_neg++;
         else
            (void)rbsp_u(r, 1u); /* use_delta_flag */
      }
      *out_num_neg_used = used_neg;
      *out_num_pos_used = 0;
      return used_neg;
   }
   uint32_t num_neg = rbsp_ue(r);
   uint32_t num_pos = rbsp_ue(r);
   for (uint32_t i = 0; i < num_neg; i++) {
      (void)rbsp_ue(r);
      if (rbsp_u(r, 1u))
         used_neg++;
   }
   for (uint32_t i = 0; i < num_pos; i++) {
      (void)rbsp_ue(r);
      if (rbsp_u(r, 1u))
         used_pos++;
   }
   *out_num_neg_used = used_neg;
   *out_num_pos_used = used_pos;
   return used_neg + used_pos;
}

static VkResult pvr_video_decode_h265(struct pvr_wddm_winsys *ws,
                                      struct pvr_sub_cmd_video_decode *cmd,
                                      const uint8_t *src_ptr)
{
   struct pvr_video_session *session = cmd->session;
   const StdVideoH265SequenceParameterSet *sps =
      vk_video_find_h265_dec_std_sps(cmd->params, cmd->h265_pic.pps_seq_parameter_set_id);
   const StdVideoH265PictureParameterSet *pps =
      vk_video_find_h265_dec_std_pps(cmd->params, cmd->h265_pic.pps_pic_parameter_set_id);
   if (!sps || !pps)
      return VK_ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR;

   struct pvr_image *cur_img = cmd->setup_image ? cmd->setup_image : cmd->dst_image;
   if (!cur_img)
      return VK_ERROR_UNKNOWN;

   uint32_t cur_dpb_slot = (cmd->setup_slot_index >= 0 &&
                            cmd->setup_slot_index < (int32_t)PVR_VIDEO_MAX_DPB_SLOTS)
                              ? (uint32_t)cmd->setup_slot_index
                              : SUNXI_VE_HEVC_CUR_FRAME;
   VkResult dpb_res = pvr_video_ensure_dpb_bo(ws, session, cur_dpb_slot);
   if (dpb_res != VK_SUCCESS)
      return dpb_res;

   uint32_t ctb_log2 = (uint32_t)sps->log2_min_luma_coding_block_size_minus3 + 3u +
                       sps->log2_diff_max_min_luma_coding_block_size;
   uint32_t ctb_size = 1u << ctb_log2;
   uint32_t w_ctbs = (sps->pic_width_in_luma_samples + ctb_size - 1u) / ctb_size;
   uint32_t h_ctbs = (sps->pic_height_in_luma_samples + ctb_size - 1u) / ctb_size;
   uint32_t pic_ctbs = w_ctbs * h_ctbs;

   /* Map Vulkan slotIndex -> Cedar VE HEVC ref slot 0..15 */
   int8_t vk_to_ve_slot[PVR_VIDEO_MAX_DPB_SLOTS];
   memset(vk_to_ve_slot, -1, sizeof(vk_to_ve_slot));

   uint32_t slice_cnt = cmd->slice_count > 0u ? cmd->slice_count : 1u;

   for (uint32_t s = 0; s < slice_cnt; s++) {
      uint32_t off = cmd->slice_offsets ? cmd->slice_offsets[s] : 0u;
      uint32_t end = (cmd->slice_offsets && s + 1u < slice_cnt)
                        ? cmd->slice_offsets[s + 1u]
                        : (uint32_t)cmd->src_range;
      if (off >= end || end > cmd->src_range)
         return VK_ERROR_UNKNOWN;

      uint32_t nal_len = 0;
      const uint8_t *nal = strip_start_code(src_ptr + off, end - off, &nal_len);
      while (nal_len > 0u && nal[nal_len - 1u] == 0u)
         nal_len--;
      if (nal_len < 3u)
         return VK_ERROR_UNKNOWN;

      VkResult res = pvr_video_ensure_bitstream_bo(ws, session, nal_len);
      if (res != VK_SUCCESS)
         return res;

      memcpy(session->bitstream_map, nal, nal_len);
      memset((uint8_t *)session->bitstream_map + nal_len, 0, PVR_VE_BITSTREAM_TAIL);
      MemoryBarrier();

      uint8_t nal_unit_type = (nal[0] >> 1) & 0x3fu;
      uint8_t temporal_id_p1 = nal[1] & 0x07u;

      struct pvr_rbsp_reader br;
      rbsp_init(&br, nal, nal_len, 2u);

      uint8_t first_slice = (uint8_t)rbsp_u(&br, 1u);
      if (nal_unit_type >= 16u && nal_unit_type <= 23u)
         (void)rbsp_u(&br, 1u); /* no_output_of_prior_pics_flag */
      (void)rbsp_ue(&br); /* pps_id */

      uint8_t dependent_slice = 0;
      uint32_t slice_seg_addr = 0;
      if (!first_slice) {
         if (pps->flags.dependent_slice_segments_enabled_flag)
            dependent_slice = (uint8_t)rbsp_u(&br, 1u);
         uint32_t addr_bits = pvr_ceil_log2(pic_ctbs);
         if (addr_bits > 0u)
            slice_seg_addr = rbsp_u(&br, addr_bits);
      }

      SUNXI_GPU_ESC_ACCEL_VE_HEVC *req = (SUNXI_GPU_ESC_ACCEL_VE_HEVC *)session->req_buf;
      SUNXI_VE_HEVC_SLICE_DESC *d = (SUNXI_VE_HEVC_SLICE_DESC *)(req + 1);
      memset(session->req_buf, 0, session->req_buf_size);

      req->desc_abi = SUNXI_VE_HEVC_SLICE_DESC_ABI;
      req->desc_bytes = (uint32_t)sizeof(*d);
      req->bitstream_bo = session->bitstream_bo;
      req->neighbor_bo = session->work_bo;
      /* Always provide entry_points_bo: A733 H.265 block faults at address 0 otherwise. */
      req->entry_points_bo = session->work_bo;
      req->secondary_bo = 0;

      uint8_t slice_type = SUNXI_VE_HEVC_SLICE_I;
      uint8_t slice_temporal_mvp = 0;
      uint8_t slice_sao_luma = 0, slice_sao_chroma = 0;
      uint32_t num_l0 = 0, num_l1 = 0;
      uint8_t mvd_l1_zero = 0, cabac_init = 0;
      uint8_t col_from_l0 = 1u, col_ref_idx = 0;
      uint8_t five_minus_merge = 0;
      int8_t slice_qp_delta = 0, slice_cb_qp = 0, slice_cr_qp = 0;
      uint8_t df_disabled = pps->flags.pps_deblocking_filter_disabled_flag ? 1u : 0u;
      int8_t beta_div2 = pps->pps_beta_offset_div2;
      int8_t tc_div2 = pps->pps_tc_offset_div2;
      uint8_t lf_across_slices = pps->flags.pps_loop_filter_across_slices_enabled_flag ? 1u : 0u;
      uint8_t rpl_mod[2] = { 0, 0 };
      uint32_t list_entry[2][SUNXI_VE_HEVC_MAX_REFS];
      memset(list_entry, 0, sizeof(list_entry));

      uint32_t num_pic_total_curr = 0;

      if (!dependent_slice) {
         if (pps->num_extra_slice_header_bits > 0u)
            (void)rbsp_u(&br, pps->num_extra_slice_header_bits);
         slice_type = (uint8_t)rbsp_ue(&br);
         if (pps->flags.output_flag_present_flag)
            (void)rbsp_u(&br, 1u);
         if (sps->flags.separate_colour_plane_flag)
            (void)rbsp_u(&br, 2u);

         if (nal_unit_type != 19u && nal_unit_type != 20u) {
            (void)rbsp_u(&br, sps->log2_max_pic_order_cnt_lsb_minus4 + 4u);
            uint32_t st_rps_sps = rbsp_u(&br, 1u);
            if (!st_rps_sps) {
               uint32_t un = 0, up = 0;
               num_pic_total_curr += hevc_parse_inline_st_rps(&br, sps, &un, &up);
            } else {
               uint32_t idx = 0;
               if (sps->num_short_term_ref_pic_sets > 1u)
                  idx = rbsp_u(&br, pvr_ceil_log2(sps->num_short_term_ref_pic_sets));
               if (sps->pShortTermRefPicSet && idx < sps->num_short_term_ref_pic_sets) {
                  const StdVideoH265ShortTermRefPicSet *rps =
                     &sps->pShortTermRefPicSet[idx];
                  for (uint32_t k = 0; k < rps->num_negative_pics; k++)
                     if (rps->used_by_curr_pic_s0_flag & (1u << k))
                        num_pic_total_curr++;
                  for (uint32_t k = 0; k < rps->num_positive_pics; k++)
                     if (rps->used_by_curr_pic_s1_flag & (1u << k))
                        num_pic_total_curr++;
               }
            }
            if (sps->flags.long_term_ref_pics_present_flag) {
               uint32_t num_lt_sps = (sps->num_long_term_ref_pics_sps > 0u) ? rbsp_ue(&br) : 0u;
               uint32_t num_lt_pics = rbsp_ue(&br);
               uint32_t total_lt = num_lt_sps + num_lt_pics;
               uint32_t poc_bits = sps->log2_max_pic_order_cnt_lsb_minus4 + 4u;
               for (uint32_t i = 0; i < total_lt; i++) {
                  if (i < num_lt_sps) {
                     uint32_t lt_idx = (sps->num_long_term_ref_pics_sps > 1u)
                                          ? rbsp_u(&br, pvr_ceil_log2(sps->num_long_term_ref_pics_sps))
                                          : 0u;
                     if (sps->pLongTermRefPicsSps &&
                         (sps->pLongTermRefPicsSps->used_by_curr_pic_lt_sps_flag & (1u << lt_idx)))
                        num_pic_total_curr++;
                  } else {
                     (void)rbsp_u(&br, poc_bits);
                     if (rbsp_u(&br, 1u))
                        num_pic_total_curr++;
                  }
                  if (rbsp_u(&br, 1u))
                     (void)rbsp_ue(&br);
               }
            }
            if (sps->flags.sps_temporal_mvp_enabled_flag)
               slice_temporal_mvp = (uint8_t)rbsp_u(&br, 1u);
         }

         if (sps->flags.sample_adaptive_offset_enabled_flag) {
            slice_sao_luma = (uint8_t)rbsp_u(&br, 1u);
            slice_sao_chroma = (uint8_t)rbsp_u(&br, 1u);
         }

         if (slice_type == SUNXI_VE_HEVC_SLICE_P ||
             slice_type == SUNXI_VE_HEVC_SLICE_B) {
            num_l0 = pps->num_ref_idx_l0_default_active_minus1 + 1u;
            if (slice_type == SUNXI_VE_HEVC_SLICE_B)
               num_l1 = pps->num_ref_idx_l1_default_active_minus1 + 1u;
            if (rbsp_u(&br, 1u)) {
               num_l0 = rbsp_ue(&br) + 1u;
               if (slice_type == SUNXI_VE_HEVC_SLICE_B)
                  num_l1 = rbsp_ue(&br) + 1u;
            }
            if (pps->flags.lists_modification_present_flag && num_pic_total_curr > 1u) {
               uint32_t entry_bits = pvr_ceil_log2(num_pic_total_curr);
               rpl_mod[0] = (uint8_t)rbsp_u(&br, 1u);
               if (rpl_mod[0]) {
                  for (uint32_t i = 0; i < num_l0 && i < SUNXI_VE_HEVC_MAX_REFS; i++)
                     list_entry[0][i] = rbsp_u(&br, entry_bits);
               }
               if (slice_type == SUNXI_VE_HEVC_SLICE_B) {
                  rpl_mod[1] = (uint8_t)rbsp_u(&br, 1u);
                  if (rpl_mod[1]) {
                     for (uint32_t i = 0; i < num_l1 && i < SUNXI_VE_HEVC_MAX_REFS; i++)
                        list_entry[1][i] = rbsp_u(&br, entry_bits);
                  }
               }
            }
            if (slice_type == SUNXI_VE_HEVC_SLICE_B)
               mvd_l1_zero = (uint8_t)rbsp_u(&br, 1u);
            if (pps->flags.cabac_init_present_flag)
               cabac_init = (uint8_t)rbsp_u(&br, 1u);
            if (slice_temporal_mvp) {
               if (slice_type == SUNXI_VE_HEVC_SLICE_B)
                  col_from_l0 = (uint8_t)rbsp_u(&br, 1u);
               if ((col_from_l0 && num_l0 > 1u) ||
                   (!col_from_l0 && num_l1 > 1u))
                  col_ref_idx = (uint8_t)rbsp_ue(&br);
            }
            if ((pps->flags.weighted_pred_flag && slice_type == SUNXI_VE_HEVC_SLICE_P) ||
                (pps->flags.weighted_bipred_flag && slice_type == SUNXI_VE_HEVC_SLICE_B)) {
               uint32_t luma_denom = rbsp_ue(&br);
               int32_t delta_chroma = rbsp_se(&br);
               d->Hevc.LumaLog2WeightDenom = (uint8_t)luma_denom;
               d->Hevc.ChromaLog2WeightDenom = (uint8_t)(luma_denom + delta_chroma);
               for (uint32_t list = 0;
                    list < (slice_type == SUNXI_VE_HEVC_SLICE_B ? 2u : 1u); list++) {
                  uint32_t n = (list == 0u) ? num_l0 : num_l1;
                  uint8_t lw_flag[16] = {0}, cw_flag[16] = {0};
                  for (uint32_t i = 0; i < n && i < 16u; i++)
                     lw_flag[i] = (uint8_t)rbsp_u(&br, 1u);
                  for (uint32_t i = 0; i < n && i < 16u; i++)
                     cw_flag[i] = (uint8_t)rbsp_u(&br, 1u);
                  for (uint32_t i = 0; i < n && i < 16u; i++) {
                     if (lw_flag[i]) {
                        d->Hevc.LumaWeight[list][i].DeltaWeight = (int8_t)rbsp_se(&br);
                        d->Hevc.LumaWeight[list][i].Offset = (int8_t)rbsp_se(&br);
                     }
                     if (cw_flag[i]) {
                        for (uint32_t c = 0; c < 2u; c++) {
                           int32_t dw = rbsp_se(&br);
                           int32_t doff = rbsp_se(&br);
                           int32_t cw = (1 << d->Hevc.ChromaLog2WeightDenom) + dw;
                           int32_t off_c = CLAMP(doff - ((128 * cw) >> d->Hevc.ChromaLog2WeightDenom) + 128, -128, 127);
                           d->Hevc.ChromaWeight[list][i][c].DeltaWeight = (int8_t)dw;
                           d->Hevc.ChromaWeight[list][i][c].Offset = (int8_t)off_c;
                        }
                     }
                  }
               }
            }
            five_minus_merge = (uint8_t)rbsp_ue(&br);
         }

         slice_qp_delta = (int8_t)rbsp_se(&br);
         if (pps->flags.pps_slice_chroma_qp_offsets_present_flag) {
            slice_cb_qp = (int8_t)rbsp_se(&br);
            slice_cr_qp = (int8_t)rbsp_se(&br);
         }
         if (pps->flags.pps_slice_act_qp_offsets_present_flag) {
            (void)rbsp_se(&br); (void)rbsp_se(&br); (void)rbsp_se(&br);
         }
         uint32_t df_override = 0;
         if (pps->flags.deblocking_filter_override_enabled_flag)
            df_override = rbsp_u(&br, 1u);
         if (df_override) {
            df_disabled = (uint8_t)rbsp_u(&br, 1u);
            if (!df_disabled) {
               beta_div2 = (int8_t)rbsp_se(&br);
               tc_div2 = (int8_t)rbsp_se(&br);
            }
         }
         if (pps->flags.pps_loop_filter_across_slices_enabled_flag &&
             (slice_sao_luma || slice_sao_chroma || !df_disabled))
            lf_across_slices = (uint8_t)rbsp_u(&br, 1u);
      }

      if (pps->flags.tiles_enabled_flag || pps->flags.entropy_coding_sync_enabled_flag) {
         uint32_t num_ep = rbsp_ue(&br);
         if (num_ep > 0u) {
            uint32_t off_len = rbsp_ue(&br) + 1u;
            for (uint32_t i = 0; i < num_ep; i++)
               (void)rbsp_u(&br, off_len);
         }
      }
      if (pps->flags.slice_segment_header_extension_present_flag) {
         uint32_t ext_len = rbsp_ue(&br);
         for (uint32_t i = 0; i < ext_len; i++)
            (void)rbsp_u(&br, 8u);
      }

      /* byte_alignment(): 1 stop bit + zero bits to byte boundary */
      (void)rbsp_u(&br, 1u);
      while ((br.rbsp_bits & 7u) != 0u && !br.err)
         (void)rbsp_u(&br, 1u);

      if (br.err)
         return VK_ERROR_UNKNOWN;

      /* Populate reference slots 0..15 */
      for (uint32_t i = 0; i < cmd->ref_count && i < SUNXI_VE_HEVC_MAX_REFS; i++) {
         const struct pvr_video_decode_ref_slot *rs = &cmd->refs[i];
         if (!rs->image || rs->slot_index < 0 ||
             rs->slot_index >= (int32_t)PVR_VIDEO_MAX_DPB_SLOTS)
            continue;
         uint32_t ve_slot = (uint32_t)rs->slot_index;
         vk_to_ve_slot[rs->slot_index] = (int8_t)ve_slot;
         if (pvr_video_ensure_dpb_bo(ws, session, ve_slot) != VK_SUCCESS)
            continue;
         req->frames[ve_slot].picture_bo = session->dpb_bo[ve_slot];
         req->frames[ve_slot].mv_col_bo = session->mv_col_bo[ve_slot];
         d->Hevc.Frames[ve_slot].LumaPhys = 0;
         d->Hevc.Frames[ve_slot].ChromaPhys = session->dpb_y_bytes;
         d->Hevc.Frames[ve_slot].MvColPhys = 0;
         d->Hevc.Frames[ve_slot].PicOrderCnt = rs->h265.PicOrderCntVal;
         d->Hevc.Frames[ve_slot].LongTerm = rs->h265.flags.used_for_long_term_reference ? 1u : 0u;
      }

      /* Current picture goes into slot 16 (SUNXI_VE_HEVC_CUR_FRAME) */
      req->frames[SUNXI_VE_HEVC_CUR_FRAME].picture_bo = session->dpb_bo[cur_dpb_slot];
      req->frames[SUNXI_VE_HEVC_CUR_FRAME].mv_col_bo = session->mv_col_bo[cur_dpb_slot];
      d->Hevc.Frames[SUNXI_VE_HEVC_CUR_FRAME].LumaPhys = 0;
      d->Hevc.Frames[SUNXI_VE_HEVC_CUR_FRAME].ChromaPhys = session->dpb_y_bytes;
      d->Hevc.Frames[SUNXI_VE_HEVC_CUR_FRAME].MvColPhys = 0;
      d->Hevc.Frames[SUNXI_VE_HEVC_CUR_FRAME].PicOrderCnt = cmd->h265_pic.PicOrderCntVal;
      d->Hevc.Frames[SUNXI_VE_HEVC_CUR_FRAME].LongTerm = 0;

      /* Build HEVC RefPicListTemp0 / Temp1 from RefPicSetStCurrBefore/After/LtCurr */
      uint8_t temp0[SUNXI_VE_HEVC_MAX_REFS], temp1[SUNXI_VE_HEVC_MAX_REFS];
      uint32_t t0 = 0, t1 = 0;
      for (uint32_t i = 0; i < STD_VIDEO_DECODE_H265_REF_PIC_SET_LIST_SIZE; i++) {
         uint8_t idx = cmd->h265_pic.RefPicSetStCurrBefore[i];
         if (idx != 0xffu && idx < PVR_VIDEO_MAX_DPB_SLOTS && vk_to_ve_slot[idx] >= 0 && t0 < 16u)
            temp0[t0++] = (uint8_t)vk_to_ve_slot[idx];
      }
      for (uint32_t i = 0; i < STD_VIDEO_DECODE_H265_REF_PIC_SET_LIST_SIZE; i++) {
         uint8_t idx = cmd->h265_pic.RefPicSetStCurrAfter[i];
         if (idx != 0xffu && idx < PVR_VIDEO_MAX_DPB_SLOTS && vk_to_ve_slot[idx] >= 0 && t0 < 16u)
            temp0[t0++] = (uint8_t)vk_to_ve_slot[idx];
      }
      for (uint32_t i = 0; i < STD_VIDEO_DECODE_H265_REF_PIC_SET_LIST_SIZE; i++) {
         uint8_t idx = cmd->h265_pic.RefPicSetLtCurr[i];
         if (idx != 0xffu && idx < PVR_VIDEO_MAX_DPB_SLOTS && vk_to_ve_slot[idx] >= 0 && t0 < 16u)
            temp0[t0++] = (uint8_t)vk_to_ve_slot[idx];
      }

      for (uint32_t i = 0; i < STD_VIDEO_DECODE_H265_REF_PIC_SET_LIST_SIZE; i++) {
         uint8_t idx = cmd->h265_pic.RefPicSetStCurrAfter[i];
         if (idx != 0xffu && idx < PVR_VIDEO_MAX_DPB_SLOTS && vk_to_ve_slot[idx] >= 0 && t1 < 16u)
            temp1[t1++] = (uint8_t)vk_to_ve_slot[idx];
      }
      for (uint32_t i = 0; i < STD_VIDEO_DECODE_H265_REF_PIC_SET_LIST_SIZE; i++) {
         uint8_t idx = cmd->h265_pic.RefPicSetStCurrBefore[i];
         if (idx != 0xffu && idx < PVR_VIDEO_MAX_DPB_SLOTS && vk_to_ve_slot[idx] >= 0 && t1 < 16u)
            temp1[t1++] = (uint8_t)vk_to_ve_slot[idx];
      }
      for (uint32_t i = 0; i < STD_VIDEO_DECODE_H265_REF_PIC_SET_LIST_SIZE; i++) {
         uint8_t idx = cmd->h265_pic.RefPicSetLtCurr[i];
         if (idx != 0xffu && idx < PVR_VIDEO_MAX_DPB_SLOTS && vk_to_ve_slot[idx] >= 0 && t1 < 16u)
            temp1[t1++] = (uint8_t)vk_to_ve_slot[idx];
      }

      if (t0 > 0u) {
         for (uint32_t i = 0; i < num_l0 && i < SUNXI_VE_HEVC_MAX_REFS; i++)
            d->Hevc.RefPicList[0][i] = rpl_mod[0] ? temp0[list_entry[0][i] % t0] : temp0[i % t0];
      }
      if (t1 > 0u) {
         for (uint32_t i = 0; i < num_l1 && i < SUNXI_VE_HEVC_MAX_REFS; i++)
            d->Hevc.RefPicList[1][i] = rpl_mod[1] ? temp1[list_entry[1][i] % t1] : temp1[i % t1];
      }

      d->BitstreamPhys = 0;
      d->BitstreamBytes = nal_len;
      d->SliceDataBitOffset = br.rbsp_bits;
      d->NeighborPhys = session->neighbor_off;
      d->EntryPointsPhys = session->entry_points_off;
      d->Pitch = session->dpb_pitch;

      d->Hevc.PicWidth = (uint16_t)sps->pic_width_in_luma_samples;
      d->Hevc.PicHeight = (uint16_t)sps->pic_height_in_luma_samples;
      d->Hevc.ChromaFormatIdc = 1u;
      d->Hevc.BitDepthLumaMinus8 = sps->bit_depth_luma_minus8;
      d->Hevc.BitDepthChromaMinus8 = sps->bit_depth_chroma_minus8;
      d->Hevc.Log2MinCbSizeMinus3 = sps->log2_min_luma_coding_block_size_minus3;
      d->Hevc.Log2DiffMaxMinCbSize = sps->log2_diff_max_min_luma_coding_block_size;
      d->Hevc.Log2MinTbSizeMinus2 = sps->log2_min_luma_transform_block_size_minus2;
      d->Hevc.Log2DiffMaxMinTbSize = sps->log2_diff_max_min_luma_transform_block_size;
      d->Hevc.MaxTransformHierarchyDepthInter = sps->max_transform_hierarchy_depth_inter;
      d->Hevc.MaxTransformHierarchyDepthIntra = sps->max_transform_hierarchy_depth_intra;
      d->Hevc.AmpEnabled = sps->flags.amp_enabled_flag ? 1u : 0u;
      d->Hevc.SaoEnabled = sps->flags.sample_adaptive_offset_enabled_flag ? 1u : 0u;
      d->Hevc.PcmEnabled = sps->flags.pcm_enabled_flag ? 1u : 0u;
      d->Hevc.PcmBitDepthLumaMinus1 = sps->pcm_sample_bit_depth_luma_minus1;
      d->Hevc.PcmBitDepthChromaMinus1 = sps->pcm_sample_bit_depth_chroma_minus1;
      d->Hevc.Log2MinPcmCbSizeMinus3 = sps->log2_min_pcm_luma_coding_block_size_minus3;
      d->Hevc.Log2DiffMaxMinPcmCbSize = sps->log2_diff_max_min_pcm_luma_coding_block_size;
      d->Hevc.PcmLoopFilterDisabled = sps->flags.pcm_loop_filter_disabled_flag ? 1u : 0u;
      d->Hevc.StrongIntraSmoothing = sps->flags.strong_intra_smoothing_enabled_flag ? 1u : 0u;
      d->Hevc.SpsTemporalMvp = sps->flags.sps_temporal_mvp_enabled_flag ? 1u : 0u;

      if (sps->flags.scaling_list_enabled_flag) {
         const StdVideoH265ScalingLists *sl = NULL;
         vk_video_derive_h265_scaling_list(sps, pps, &sl);
         if (sl) {
            d->Hevc.ScalingListEnabled = 1u;
            memcpy(d->Hevc.Scaling4x4, sl->ScalingList4x4, sizeof(d->Hevc.Scaling4x4));
            memcpy(d->Hevc.Scaling8x8, sl->ScalingList8x8, sizeof(d->Hevc.Scaling8x8));
            memcpy(d->Hevc.Scaling16x16, sl->ScalingList16x16, sizeof(d->Hevc.Scaling16x16));
            memcpy(d->Hevc.Scaling32x32, sl->ScalingList32x32, sizeof(d->Hevc.Scaling32x32));
            memcpy(d->Hevc.ScalingDc16x16, sl->ScalingListDCCoef16x16, sizeof(d->Hevc.ScalingDc16x16));
            memcpy(d->Hevc.ScalingDc32x32, sl->ScalingListDCCoef32x32, sizeof(d->Hevc.ScalingDc32x32));
         }
      }

      d->Hevc.SignDataHiding = pps->flags.sign_data_hiding_enabled_flag ? 1u : 0u;
      d->Hevc.ConstrainedIntraPred = pps->flags.constrained_intra_pred_flag ? 1u : 0u;
      d->Hevc.TransformSkip = pps->flags.transform_skip_enabled_flag ? 1u : 0u;
      d->Hevc.CuQpDeltaEnabled = pps->flags.cu_qp_delta_enabled_flag ? 1u : 0u;
      d->Hevc.DiffCuQpDeltaDepth = pps->diff_cu_qp_delta_depth;
      d->Hevc.InitQpMinus26 = pps->init_qp_minus26;
      d->Hevc.PpsCbQpOffset = pps->pps_cb_qp_offset;
      d->Hevc.PpsCrQpOffset = pps->pps_cr_qp_offset;
      d->Hevc.WeightedPred = pps->flags.weighted_pred_flag ? 1u : 0u;
      d->Hevc.WeightedBipred = pps->flags.weighted_bipred_flag ? 1u : 0u;
      d->Hevc.TransquantBypass = pps->flags.transquant_bypass_enabled_flag ? 1u : 0u;
      d->Hevc.TilesEnabled = pps->flags.tiles_enabled_flag ? 1u : 0u;
      d->Hevc.EntropyCodingSync = pps->flags.entropy_coding_sync_enabled_flag ? 1u : 0u;
      d->Hevc.LoopFilterAcrossTiles = pps->flags.loop_filter_across_tiles_enabled_flag ? 1u : 0u;
      d->Hevc.PpsLoopFilterAcrossSlices = pps->flags.pps_loop_filter_across_slices_enabled_flag ? 1u : 0u;
      d->Hevc.Log2ParallelMergeLevelMinus2 = pps->log2_parallel_merge_level_minus2;

      d->Hevc.NalUnitType = nal_unit_type;
      d->Hevc.NuhTemporalIdPlus1 = temporal_id_p1;
      d->Hevc.FirstSliceSegmentInPic = first_slice;
      d->Hevc.DependentSliceSegment = dependent_slice;
      d->Hevc.SliceType = slice_type;
      d->Hevc.SliceSaoLuma = slice_sao_luma;
      d->Hevc.SliceSaoChroma = slice_sao_chroma;
      d->Hevc.SliceTemporalMvp = slice_temporal_mvp;
      d->Hevc.NumRefIdxL0Active = (uint8_t)num_l0;
      d->Hevc.NumRefIdxL1Active = (uint8_t)num_l1;
      d->Hevc.MvdL1Zero = mvd_l1_zero;
      d->Hevc.CabacInit = cabac_init;
      d->Hevc.CollocatedFromL0 = col_from_l0;
      d->Hevc.CollocatedRefIdx = col_ref_idx;
      d->Hevc.FiveMinusMaxNumMergeCand = five_minus_merge;
      d->Hevc.SliceQpDelta = slice_qp_delta;
      d->Hevc.SliceCbQpOffset = slice_cb_qp;
      d->Hevc.SliceCrQpOffset = slice_cr_qp;
      d->Hevc.SliceDeblockingFilterDisabled = df_disabled;
      d->Hevc.SliceBetaOffsetDiv2 = beta_div2;
      d->Hevc.SliceTcOffsetDiv2 = tc_div2;
      d->Hevc.SliceLoopFilterAcrossSlices = lf_across_slices;
      d->Hevc.SliceSegmentAddress = slice_seg_addr;

      if (d->Hevc.TilesEnabled || d->Hevc.EntropyCodingSync) {
         d->Hevc.TileStartX = 0;
         d->Hevc.TileStartY = 0;
         d->Hevc.TileEndX = (uint16_t)(w_ctbs - 1u);
         d->Hevc.TileEndY = (uint16_t)(h_ctbs - 1u);
      }

      int32_t st = SunxiWddmEscape(ws->adapter, SunxiGpuEscAccelVeHevc,
                                   session->req_buf, session->req_buf_size);
      if (st < 0 || req->check != 0u || req->fits == 0u ||
          (req->irq_status & SUNXI_VE_HEVC_STAT_ERROR)) {
         mesa_loge("pvr_video HEVC decode failed: st=0x%x check=%u fits=%u irq=0x%x ctbs=%u "
                   "(nal0=0x%02x ntype=%u len=%u bitoff=%u stype=%u qp=%d+%d l0=%u ref0=%u merge=%u %ux%u pitch=%u)",
                   st, req->check, req->fits, req->irq_status, req->decoded_ctbs,
                   nal[0], nal_unit_type, nal_len, d->SliceDataBitOffset, d->Hevc.SliceType,
                   (int)d->Hevc.InitQpMinus26, (int)d->Hevc.SliceQpDelta,
                   d->Hevc.NumRefIdxL0Active, d->Hevc.RefPicList[0][0], d->Hevc.FiveMinusMaxNumMergeCand,
                   d->Hevc.PicWidth, d->Hevc.PicHeight, d->Pitch);
         return VK_ERROR_DEVICE_LOST;
      }
   }

   SunxiWddmBoSync(ws->adapter, session->dpb_bo[cur_dpb_slot], 0, 0);
   pvr_video_copy_dpb_to_image(ws, session, cur_dpb_slot,
                               cmd->dst_image, cmd->dst_layer,
                               sps->pic_height_in_luma_samples);
   if (cmd->setup_image &&
       (cmd->setup_image != cmd->dst_image || cmd->setup_layer != cmd->dst_layer)) {
      pvr_video_copy_dpb_to_image(ws, session, cur_dpb_slot,
                                  cmd->setup_image, cmd->setup_layer,
                                  sps->pic_height_in_luma_samples);
   }
   return VK_SUCCESS;
}

/* =========================================================================
 * Queue submission entry point
 * ========================================================================= */

VkResult pvr_video_process_decode_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_video_decode *cmd)
{
   (void)queue;
   struct pvr_wddm_winsys *ws = to_pvr_wddm_winsys(device->ws);
   if (!cmd || !cmd->session || !cmd->params || !cmd->src_bo)
      return VK_ERROR_UNKNOWN;

   struct pvr_wddm_winsys_bo *src_wbo = to_pvr_wddm_winsys_bo(cmd->src_bo);
   uint8_t *src_map = (uint8_t *)cmd->src_bo->map;
   bool need_unmap = false;
   if (!src_map) {
      if (SunxiWddmBoCpuMap(ws->adapter, src_wbo->handle, (void **)&src_map) < 0 || !src_map)
         return VK_ERROR_MEMORY_MAP_FAILED;
      need_unmap = true;
   }

   SunxiWddmBoSync(ws->adapter, src_wbo->handle, cmd->src_offset, cmd->src_range);

   VkResult result;
   if (!cmd->is_h265)
      result = pvr_video_decode_h264(ws, cmd, src_map + cmd->src_offset);
   else
      result = pvr_video_decode_h265(ws, cmd, src_map + cmd->src_offset);

   if (need_unmap)
      SunxiWddmBoCpuUnmap(ws->adapter, src_wbo->handle);

   return result;
}

static void pvr_video_write_encode_feedback(struct pvr_query_pool *pool,
                                            uint32_t query,
                                            uint64_t bytes_written,
                                            VkQueryResultStatusKHR status)
{
   if (!pool || query >= pool->query_count ||
       pool->query_type != VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR)
      return;
   uint64_t *vals =
      (uint64_t *)pvr_bo_suballoc_get_map_addr(pool->result_buffer) +
      (size_t)query * 4u;
   vals[0] = 0ULL;
   vals[1] = bytes_written;
   vals[2] = 0ULL;
   vals[3] = (uint64_t)status;
   uint32_t *avail =
      (uint32_t *)pvr_bo_suballoc_get_map_addr(pool->availability_buffer);
   __atomic_store_n(&avail[query], 1u, __ATOMIC_RELEASE);
}

VkResult pvr_video_process_encode_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_video_encode *cmd)
{
   (void)queue;
   struct pvr_wddm_winsys *ws = to_pvr_wddm_winsys(device->ws);
   if (!cmd || !cmd->session || !cmd->src_image || !cmd->dst_bo) {
      if (cmd)
         pvr_video_write_encode_feedback(cmd->feedback_pool, cmd->feedback_query,
                                         0ULL, VK_QUERY_RESULT_STATUS_ERROR_KHR);
      return VK_ERROR_UNKNOWN;
   }

   struct pvr_video_session *session = cmd->session;
   HANDLE h = (HANDLE)session->ve_enc_handle;
   if (!h || h == INVALID_HANDLE_VALUE) {
      h = pvr_ve_enc_open_device();
      session->ve_enc_handle = (void *)h;
      if (h == INVALID_HANDLE_VALUE) {
         pvr_video_write_encode_feedback(cmd->feedback_pool, cmd->feedback_query,
                                         0ULL, VK_QUERY_RESULT_STATUS_ERROR_KHR);
         return VK_ERROR_DEVICE_LOST;
      }
   }

   uint32_t w = cmd->coded_width ? cmd->coded_width : cmd->src_image->vk.extent.width;
   uint32_t h_px = cmd->coded_height ? cmd->coded_height : cmd->src_image->vk.extent.height;
   if (w < 16u || h_px < 16u || w > PVR_VE_ENC_MAX_WIDTH || h_px > PVR_VE_ENC_MAX_HEIGHT ||
       (w & 1u) || (h_px & 1u)) {
      pvr_video_write_encode_feedback(cmd->feedback_pool, cmd->feedback_query,
                                      0ULL, VK_QUERY_RESULT_STATUS_ERROR_KHR);
      return VK_ERROR_UNKNOWN;
   }

   uint32_t s_bo = 0, s_y_pitch = 0, s_uv_pitch = 0;
   uint64_t s_y = 0, s_uv = 0;
   if (!pvr_video_image_planes(cmd->src_image, cmd->src_layer, &s_bo,
                               &s_y, &s_uv, &s_y_pitch, &s_uv_pitch)) {
      pvr_video_write_encode_feedback(cmd->feedback_pool, cmd->feedback_query,
                                      0ULL, VK_QUERY_RESULT_STATUS_ERROR_KHR);
      return VK_ERROR_UNKNOWN;
   }

   uint32_t want_bps = cmd->rate_cbr ? cmd->cbr_bps : 0u;
   uint32_t want_num = cmd->fps_num ? cmd->fps_num : 30u;
   uint32_t want_den = cmd->fps_den ? cmd->fps_den : 1u;
   if (want_bps != session->enc_last_cbr_bps ||
       (want_bps != 0u && (want_num != session->enc_last_fps_num ||
                           want_den != session->enc_last_fps_den))) {
      PVR_VE_ENC_RATE_IN rin;
      memset(&rin, 0, sizeof(rin));
      rin.BitsPerSecond = want_bps;
      rin.FrameRateNum = want_bps ? want_num : 0u;
      rin.FrameRateDen = want_bps ? want_den : 0u;
      DWORD br = 0;
      if (DeviceIoControl(h, PVR_IOCTL_VE_ENC_RATE, &rin, sizeof(rin), NULL, 0, &br, NULL)) {
         session->enc_last_cbr_bps = want_bps;
         session->enc_last_fps_num = want_num;
         session->enc_last_fps_den = want_den;
         session->enc_gop_open = false;
         session->enc_gop_idx = 0;
      }
   }

   uint32_t stride = w;
   uint32_t frame_bytes = stride * (h_px + h_px / 2u);
   size_t min_payload = (frame_bytes > (2u * 1024u * 1024u)) ? frame_bytes : (2u * 1024u * 1024u);
   size_t need_scratch = sizeof(PVR_VE_ENC_NV12_OUT) + min_payload;
   if (session->enc_scratch_bytes < need_scratch || !session->enc_scratch) {
      uint8_t *nb = (uint8_t *)realloc(session->enc_scratch, need_scratch);
      if (!nb) {
         pvr_video_write_encode_feedback(cmd->feedback_pool, cmd->feedback_query,
                                         0ULL, VK_QUERY_RESULT_STATUS_ERROR_KHR);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      session->enc_scratch = nb;
      session->enc_scratch_bytes = need_scratch;
   }

   uint8_t *s_map = NULL;
   bool s_need_unmap = false;
   if (cmd->src_image->vma->bo->map) {
      s_map = (uint8_t *)cmd->src_image->vma->bo->map;
   } else if (SunxiWddmBoCpuMap(ws->adapter, s_bo, (void **)&s_map) >= 0) {
      s_need_unmap = true;
   }
   if (!s_map) {
      pvr_video_write_encode_feedback(cmd->feedback_pool, cmd->feedback_query,
                                      0ULL, VK_QUERY_RESULT_STATUS_ERROR_KHR);
      return VK_ERROR_MEMORY_MAP_FAILED;
   }
   SunxiWddmBoSync(ws->adapter, s_bo, 0, 0);

   uint8_t *dst_nv12 = session->enc_scratch + sizeof(PVR_VE_ENC_NV12_OUT);
   for (uint32_t r = 0; r < h_px; r++) {
      memcpy(dst_nv12 + (size_t)r * stride,
             s_map + s_y + (uint64_t)r * s_y_pitch, w);
   }
   uint8_t *dst_uv = dst_nv12 + (size_t)stride * h_px;
   for (uint32_t r = 0; r < h_px / 2u; r++) {
      memcpy(dst_uv + (size_t)r * stride,
             s_map + s_uv + (uint64_t)r * s_uv_pitch, w);
   }
   if (s_need_unmap)
      SunxiWddmBoCpuUnmap(ws->adapter, s_bo);

   uint32_t flags = 0u;
   if (cmd->is_h265)
      flags |= PVR_VE_ENC_FLAG_HEVC;
   else if (cmd->high_profile)
      flags |= PVR_VE_ENC_FLAG_HIGH_PROFILE;

   const bool gop_capable =
      (w <= PVR_VE_ENC_GOP_MAX_WIDTH && h_px <= PVR_VE_ENC_GOP_MAX_HEIGHT) && !cmd->high_profile;
   const bool want_p = cmd->is_p_frame && gop_capable && session->enc_gop_open &&
                       (session->enc_gop_idx < PVR_VE_ENC_GOP_MAX);
   const bool want_gop_start = gop_capable && !want_p;
   if (want_p)
      flags |= PVR_VE_ENC_FLAG_P_FRAME;
   else if (want_gop_start)
      flags |= PVR_VE_ENC_FLAG_GOP_START;

   PVR_VE_ENC_NV12_IN in_desc;
   memset(&in_desc, 0, sizeof(in_desc));
   in_desc.Width = w;
   in_desc.Height = h_px;
   in_desc.Stride = stride;
   in_desc.FrameBytes = frame_bytes;
   in_desc.Qp = (cmd->qp <= 51u) ? cmd->qp : 26u;
   in_desc.Cabac = (cmd->is_h265 || want_gop_start || want_p) ? 1u : cmd->cabac;
   in_desc.Flags = flags;

   memset(session->enc_scratch, 0, sizeof(PVR_VE_ENC_NV12_OUT));
   DWORD ret_bytes = 0;
   BOOL ok = DeviceIoControl(h, PVR_IOCTL_VE_ENC_APP_INPLACE,
                             &in_desc, sizeof(in_desc),
                             session->enc_scratch, (DWORD)session->enc_scratch_bytes,
                             &ret_bytes, NULL);
   const PVR_VE_ENC_NV12_OUT *out_desc = (const PVR_VE_ENC_NV12_OUT *)session->enc_scratch;
   if (!ok || out_desc->Status != 0 || out_desc->BitstreamBytes == 0u) {
      session->enc_gop_open = false;
      session->enc_gop_idx = 0;
      mesa_loge("pvr_video VE2 encode failed ok=%d gle=%lu st=0x%08lx bytes=%lu",
                ok ? 1 : 0, GetLastError(), (unsigned long)out_desc->Status, out_desc->BitstreamBytes);
      pvr_video_write_encode_feedback(cmd->feedback_pool, cmd->feedback_query,
                                      0ULL, VK_QUERY_RESULT_STATUS_ERROR_KHR);
      return VK_ERROR_DEVICE_LOST;
   }

   struct pvr_wddm_winsys_bo *dst_wbo = to_pvr_wddm_winsys_bo(cmd->dst_bo);
   uint8_t *dst_map = (uint8_t *)cmd->dst_bo->map;
   bool dst_need_unmap = false;
   if (!dst_map) {
      if (SunxiWddmBoCpuMap(ws->adapter, dst_wbo->handle, (void **)&dst_map) < 0 || !dst_map) {
         pvr_video_write_encode_feedback(cmd->feedback_pool, cmd->feedback_query,
                                         0ULL, VK_QUERY_RESULT_STATUS_ERROR_KHR);
         return VK_ERROR_MEMORY_MAP_FAILED;
      }
      dst_need_unmap = true;
   }

   uint64_t avail = cmd->dst_range ? cmd->dst_range : (cmd->dst_bo->size - cmd->dst_offset);
   uint64_t copy_len = MIN2((uint64_t)out_desc->BitstreamBytes, avail);
   if (copy_len > 0ULL) {
      memcpy(dst_map + cmd->dst_offset,
             session->enc_scratch + sizeof(PVR_VE_ENC_NV12_OUT),
             (size_t)copy_len);
      SunxiWddmBoSync(ws->adapter, dst_wbo->handle, cmd->dst_offset, copy_len);
   }
   if (dst_need_unmap)
      SunxiWddmBoCpuUnmap(ws->adapter, dst_wbo->handle);

   if (want_gop_start) {
      session->enc_gop_open = true;
      session->enc_gop_idx = 1u;
   } else if (want_p) {
      session->enc_gop_idx++;
   } else {
      session->enc_gop_open = false;
      session->enc_gop_idx = 0;
   }

   VkQueryResultStatusKHR fb_st =
      (copy_len == out_desc->BitstreamBytes)
         ? VK_QUERY_RESULT_STATUS_COMPLETE_KHR
         : VK_QUERY_RESULT_STATUS_INSUFFICIENT_BITSTREAM_BUFFER_RANGE_KHR;
   pvr_video_write_encode_feedback(cmd->feedback_pool, cmd->feedback_query,
                                   copy_len, fb_st);
   return VK_SUCCESS;
}

void pvr_bc_free_decode_sub_cmd(struct pvr_cmd_buffer *cmd_buffer,
                                struct pvr_sub_cmd_bc_decode *cmd)
{
   if (cmd->staging_bo) {
      pvr_bo_free(cmd_buffer->device, cmd->staging_bo);
      cmd->staging_bo = NULL;
   }
   if (cmd->regions) {
      vk_free(&cmd_buffer->vk.pool->alloc, cmd->regions);
      cmd->regions = NULL;
   }
   if (cmd->staging_offsets) {
      vk_free(&cmd_buffer->vk.pool->alloc, cmd->staging_offsets);
      cmd->staging_offsets = NULL;
   }
}

VkResult pvr_bc_process_decode_cmd(struct pvr_device *device,
                                   struct pvr_sub_cmd_bc_decode *cmd)
{
   struct pvr_wddm_winsys *ws = to_pvr_wddm_winsys(device->ws);
   if (!cmd || !cmd->src_bo || !cmd->dst_image || !cmd->staging_bo ||
       !cmd->regions || !cmd->staging_offsets)
      return VK_ERROR_UNKNOWN;

   struct pvr_wddm_winsys_bo *src_wbo = to_pvr_wddm_winsys_bo(cmd->src_bo);
   uint8_t *src_map = (uint8_t *)cmd->src_bo->map;
   bool src_need_unmap = false;
   if (!src_map) {
      if (SunxiWddmBoCpuMap(ws->adapter, src_wbo->handle, (void **)&src_map) < 0 || !src_map)
         return VK_ERROR_MEMORY_MAP_FAILED;
      src_need_unmap = true;
   }
   SunxiWddmBoSync(ws->adapter, src_wbo->handle, 0, 0);

   uint8_t *dst_map = (uint8_t *)cmd->staging_bo->bo->map;
   if (!dst_map) {
      if (src_need_unmap)
         SunxiWddmBoCpuUnmap(ws->adapter, src_wbo->handle);
      return VK_ERROR_MEMORY_MAP_FAILED;
   }

   const enum pipe_format src_pfmt = vk_format_to_pipe_format(cmd->dst_image->vk.format);
   const enum pipe_format dst_pfmt = vk_format_to_pipe_format(pvr_bc_backing_format(cmd->dst_image->vk.format));
   const uint32_t bw = util_format_get_blockwidth(src_pfmt);
   const uint32_t bh = util_format_get_blockheight(src_pfmt);
   const uint32_t bsz = util_format_get_blocksize(src_pfmt);
   const uint32_t dst_cpp = util_format_get_blocksize(dst_pfmt);

   for (uint32_t r = 0; r < cmd->region_count; r++) {
      const VkBufferImageCopy2 *reg = &cmd->regions[r];
      const uint32_t w = reg->imageExtent.width;
      const uint32_t h = reg->imageExtent.height;
      const uint32_t depth = reg->imageExtent.depth;
      const uint32_t layers =
         vk_image_subresource_layer_count(&cmd->dst_image->vk, &reg->imageSubresource);
      const uint32_t buf_row_texels = reg->bufferRowLength ? reg->bufferRowLength : w;
      const uint32_t buf_img_rows = reg->bufferImageHeight ? reg->bufferImageHeight : h;
      const uint32_t src_row_stride = DIV_ROUND_UP(buf_row_texels, bw) * bsz;
      const uint64_t src_slice_bytes =
         (uint64_t)DIV_ROUND_UP(buf_img_rows, bh) * src_row_stride;
      const uint64_t src_layer_bytes = src_slice_bytes * depth;

      const uint32_t dst_row_stride = w * dst_cpp;
      const uint64_t dst_slice_bytes = (uint64_t)dst_row_stride * h;
      const uint64_t dst_layer_bytes = dst_slice_bytes * depth;

      const uint8_t *src_base = src_map + cmd->src_bo_offset + reg->bufferOffset;
      uint8_t *dst_base = dst_map + cmd->staging_offsets[r];

      for (uint32_t j = 0; j < layers; j++) {
         for (uint32_t z = 0; z < depth; z++) {
            const uint8_t *sp = src_base + j * src_layer_bytes + z * src_slice_bytes;
            uint8_t *dp = dst_base + j * dst_layer_bytes + z * dst_slice_bytes;
            util_format_translate(dst_pfmt, dp, dst_row_stride, 0, 0,
                                  src_pfmt, sp, src_row_stride, 0, 0,
                                  w, h);
         }
      }
   }

   struct pvr_wddm_winsys_bo *stg_wbo = to_pvr_wddm_winsys_bo(cmd->staging_bo->bo);
   SunxiWddmBoSync(ws->adapter, stg_wbo->handle, 0, 0);

   if (src_need_unmap)
      SunxiWddmBoCpuUnmap(ws->adapter, src_wbo->handle);
   return VK_SUCCESS;
}

#endif /* _WIN32 */
