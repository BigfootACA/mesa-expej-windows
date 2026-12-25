/*
 * Copyright © 2015 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "util/cnd_monotonic.h"
#include "util/log.h"
#include "util/timespec.h"
#include "util/sunxi_plane_hint.h"
#include "util/u_thread.h"
#include "vk_format.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_util.h"
#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"

#define D3D12_IGNORE_SDK_LAYERS
#include <dxgi1_5.h>
#include <d3d11.h>
#include <directx/d3d12.h>
#include <dxguids/dxguids.h>

#include <dcomp.h>

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wint-to-pointer-cast"      // warning: cast to pointer from integer of different size
#endif

struct wsi_win32;

struct wsi_win32 {
   struct wsi_interface                     base;

   struct wsi_device *wsi;

   const VkAllocationCallbacks *alloc;
   VkPhysicalDevice physical_device;
   struct {
      IDXGIFactory4 *factory;
      IDCompositionDevice *dcomp;
   } dxgi;
};

enum wsi_win32_image_state {
   WSI_IMAGE_IDLE,
   WSI_IMAGE_DRAWING,
   WSI_IMAGE_QUEUED,
};

struct wsi_win32_image {
   struct wsi_image base;
   enum wsi_win32_image_state state;
   struct wsi_win32_swapchain *chain;
   struct {
      ID3D12Resource *swapchain_res;
   } dxgi;
   struct {
      HDC dc;
      HBITMAP bmp;
      int bmp_row_pitch;
      void *ppvBits;
   } sw;
   /* D3D11 presenter: the shared texture the frame is blitted into, and the
    * query that tells when D3D11's copy out of it is done. */
   struct {
      ID3D11Texture2D *tex;
      ID3D11Query *copied;
      bool pending;
      bool skipped;   /* this present's blit was not submitted (wsi_win32_skip_blit) */
   } d3d11;
};

struct wsi_win32_surface {
   VkIcdSurfaceWin32 base;

   /* The first time a swapchain is created against this surface, a DComp
    * target/visual will be created for it and that swapchain will be bound.
    * When a new swapchain is created, we delay changing the visual's content
    * until that swapchain has completed its first present once, otherwise the
    * window will flash white. When the currently-bound swapchain is destroyed,
    * the visual's content is unset.
    */
   IDCompositionTarget *target;
   IDCompositionVisual *visual;
   struct wsi_win32_swapchain *current_swapchain;
};

struct wsi_win32_swapchain {
   struct wsi_swapchain         base;
   IDXGISwapChain3            *dxgi;
   struct wsi_win32           *wsi;
   wsi_win32_surface          *surface;
   mtx_t                      acquire_mutex;
   struct u_cnd_monotonic     acquire_cond;
   uint64_t                     flip_sequence;
   uint32_t                     next_image;
   VkResult                     status;
   VkExtent2D                 extent;
   HWND wnd;
   HDC chain_dc;
   /* D3D11 presenter (no D3D12 queue, but the driver can import a shared D3D11
    * texture's memory): a flip-model swapchain on a D3D11 device of the same
    * adapter; each present copies the image's shared texture into its back buffer. */
   struct {
      ID3D11Device *dev;
      ID3D11DeviceContext *ctx;
      IDXGISwapChain1 *swap;
      IDXGISwapChain3 *swap3;
      IDXGISwapChain4 *swap4;
      DXGI_FORMAT dxgi_format;
      bool allow_tearing;
      bool hdr_dirty;
      DXGI_HDR_METADATA_HDR10 hdr_meta;
      /* A worker does wait-copy-present (the only user of ctx/swap), so the
       * application thread goes on to its next frame while the GPU finishes
       * this one. queue: image indices in present order. */
      thrd_t thread;
      bool started, stop;
      mtx_t lock;
      cnd_t cond;
      uint32_t queue[16];
      uint32_t head, count;
      bool presenting;   /* the worker holds a frame (present + DwmFlush) */
      VkSubresourceLayout plane_layout;
      VkImageDrmFormatModifierExplicitCreateInfoEXT explicit_mod;
   } d3d11;
   struct wsi_win32_image     images[0];
};

/* No D3D12 queue, but the driver imports shared D3D11 textures: the D3D11 presenter. */
static bool
wsi_win32_d3d11_capable(const struct wsi_device *wsi_device)
{
   return !wsi_device->sw && !wsi_device->win32.get_d3d12_command_queue &&
          wsi_device->win32.create_image_memory;
}

VKAPI_ATTR VkBool32 VKAPI_CALL
wsi_GetPhysicalDeviceWin32PresentationSupportKHR(VkPhysicalDevice physicalDevice,
                                                 uint32_t queueFamilyIndex)
{
   VK_FROM_HANDLE(vk_physical_device, pdevice, physicalDevice);
   struct wsi_device *wsi_device = pdevice->wsi_device;
   return (wsi_device->queue_supports_blit & BITFIELD64_BIT(queueFamilyIndex)) != 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
wsi_CreateWin32SurfaceKHR(VkInstance _instance,
                          const VkWin32SurfaceCreateInfoKHR *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkSurfaceKHR *pSurface)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   wsi_win32_surface *surface;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR);

   surface = (wsi_win32_surface *)vk_zalloc2(&instance->alloc, pAllocator, sizeof(*surface), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

   if (surface == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   surface->base.base.platform = VK_ICD_WSI_PLATFORM_WIN32;

   surface->base.hinstance = pCreateInfo->hinstance;
   surface->base.hwnd = pCreateInfo->hwnd;

   *pSurface = VkIcdSurfaceBase_to_handle(&surface->base.base);

   return VK_SUCCESS;
}

void
wsi_win32_surface_destroy(VkIcdSurfaceBase *icd_surface, VkInstance _instance,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   wsi_win32_surface *surface = (wsi_win32_surface *)icd_surface;
   if (surface->visual)
      surface->visual->Release();
   if (surface->target)
      surface->target->Release();
   vk_free2(&instance->alloc, pAllocator, icd_surface);
}

static VkResult
wsi_win32_surface_get_support(VkIcdSurfaceBase *surface,
                              struct wsi_device *wsi_device,
                              uint32_t queueFamilyIndex,
                              VkBool32* pSupported)
{
   *pSupported = true;

   return VK_SUCCESS;
}

static VkResult
wsi_win32_surface_get_capabilities(VkIcdSurfaceBase *surf,
                                   struct wsi_device *wsi_device,
                                   VkSurfaceCapabilitiesKHR* caps)
{
   VkIcdSurfaceWin32 *surface = (VkIcdSurfaceWin32 *)surf;

   RECT win_rect;
   if (!GetClientRect(surface->hwnd, &win_rect))
      return VK_ERROR_SURFACE_LOST_KHR;

   caps->minImageCount = 1;

   if (!wsi_device->sw && wsi_device->win32.get_d3d12_command_queue) {
      /* DXGI doesn't support random presenting order (images need to
       * be presented in the order they were acquired), so we can't
       * expose more than two image per swapchain.
       */
      caps->minImageCount = caps->maxImageCount = 2;
   } else if (wsi_win32_d3d11_capable(wsi_device)) {
      /* D3D11 presenter: images go through their own shared textures, any order.
       * Default to 4 images (1 presenting + 3 rotating round-robin on GPU) so
       * TA/3D pipelining never stalls on an image held by the presenter worker;
       * overrideable via SUNXI_WSI_IMAGES (2..8). */
      uint32_t min_imgs = 4;
      const char *env_imgs = getenv("SUNXI_WSI_IMAGES");
      if (env_imgs) {
         int v = atoi(env_imgs);
         if (v >= 2 && v <= 8)
            min_imgs = (uint32_t)v;
      }
      caps->minImageCount = min_imgs;
      caps->maxImageCount = 8;
   } else {
      caps->minImageCount = 1;
      /* Software callbacke, there is no real maximum */
      caps->maxImageCount = 0;
   }

   caps->currentExtent = {
      (uint32_t)win_rect.right - (uint32_t)win_rect.left,
      (uint32_t)win_rect.bottom - (uint32_t)win_rect.top
   };
   caps->minImageExtent = { 1u, 1u };
   caps->maxImageExtent = {
      wsi_device->maxImageDimension2D,
      wsi_device->maxImageDimension2D,
   };

   caps->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->maxImageArrayLayers = 1;

   caps->supportedCompositeAlpha =
      VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR |
      VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR |
      VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR;

   caps->supportedUsageFlags = wsi_caps_get_image_usage();

   VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);
   if (pdevice->supported_extensions.EXT_attachment_feedback_loop_layout)
      caps->supportedUsageFlags |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   return VK_SUCCESS;
}

static VkResult
wsi_win32_surface_get_capabilities2(VkIcdSurfaceBase *surface,
                                    struct wsi_device *wsi_device,
                                    const void *info_next,
                                    VkSurfaceCapabilities2KHR* caps)
{
   assert(caps->sType == VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR);

   const VkSurfacePresentModeKHR *present_mode =
      (const VkSurfacePresentModeKHR *)vk_find_struct_const(info_next, SURFACE_PRESENT_MODE_KHR);

   VkResult result =
      wsi_win32_surface_get_capabilities(surface, wsi_device,
                                      &caps->surfaceCapabilities);

   vk_foreach_struct(ext, caps->pNext) {
      switch (ext->sType) {
      case VK_STRUCTURE_TYPE_SURFACE_PROTECTED_CAPABILITIES_KHR: {
         VkSurfaceProtectedCapabilitiesKHR *protected_cap = (VkSurfaceProtectedCapabilitiesKHR *)ext;
         protected_cap->supportsProtected = VK_FALSE;
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_KHR: {
         /* Unsupported. */
         VkSurfacePresentScalingCapabilitiesEXT *scaling =
            (VkSurfacePresentScalingCapabilitiesEXT *)ext;
         scaling->supportedPresentScaling = 0;
         scaling->supportedPresentGravityX = 0;
         scaling->supportedPresentGravityY = 0;
         scaling->minScaledImageExtent = caps->surfaceCapabilities.minImageExtent;
         scaling->maxScaledImageExtent = caps->surfaceCapabilities.maxImageExtent;
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR: {
         /* Unsupported, just report the input present mode. */
         VkSurfacePresentModeCompatibilityKHR *compat =
            (VkSurfacePresentModeCompatibilityKHR *)ext;
         if (compat->pPresentModes) {
            if (compat->presentModeCount) {
               assert(present_mode);
               compat->pPresentModes[0] = present_mode->presentMode;
               compat->presentModeCount = 1;
            }
         } else {
            if (!present_mode)
               wsi_common_vk_warn_once("Use of VkSurfacePresentModeCompatibilityKHR "
                                       "without a VkSurfacePresentModeKHR set. This is an "
                                       "application bug.\n");
            compat->presentModeCount = 1;
         }
         break;
      }

      case VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT: {
         VkPresentTimingSurfaceCapabilitiesEXT *wait = (VkPresentTimingSurfaceCapabilitiesEXT *)ext;

         wait->presentStageQueries = 0;
         wait->presentTimingSupported = VK_FALSE;
         wait->presentAtAbsoluteTimeSupported = VK_FALSE;
         wait->presentAtRelativeTimeSupported = VK_FALSE;
         break;
      }

      default:
         /* Ignored */
         break;
      }
   }

   return result;
}


static const struct {
   VkFormat     format;
} available_surface_formats[] = {
   { VK_FORMAT_B8G8R8A8_SRGB },
   { VK_FORMAT_B8G8R8A8_UNORM },
};

static DXGI_FORMAT
wsi_win32_vk_to_dxgi_format(VkFormat fmt)
{
   switch (fmt) {
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
      return DXGI_FORMAT_B8G8R8A8_UNORM;
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
      return DXGI_FORMAT_R8G8B8A8_UNORM;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return DXGI_FORMAT_R10G10B10A2_UNORM;
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      return DXGI_FORMAT_R16G16B16A16_FLOAT;
   default:
      return DXGI_FORMAT_UNKNOWN;
   }
}

static DXGI_COLOR_SPACE_TYPE
wsi_win32_vk_to_dxgi_colorspace(VkColorSpaceKHR cs)
{
   switch (cs) {
   case VK_COLOR_SPACE_HDR10_ST2084_EXT:
      return DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
   case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
      return DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
   default:
      return DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
   }
}

static uint16_t
wsi_win32_hdr_u16_scaled(float v, float scale, uint16_t max_val)
{
   if (!(v > 0.0f))
      return 0;
   float s = v * scale + 0.5f;
   if (s >= (float)max_val)
      return max_val;
   return (uint16_t)s;
}

static uint32_t
wsi_win32_hdr_u32_scaled(float v, float scale, uint32_t max_val)
{
   if (!(v > 0.0f))
      return 0;
   double s = (double)v * (double)scale + 0.5;
   if (s >= (double)max_val)
      return max_val;
   return (uint32_t)s;
}

static void
wsi_win32_d3d11_set_hdr_metadata(struct wsi_swapchain *drv_chain,
                                 const VkHdrMetadataEXT *metadata)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   if (!chain->d3d11.swap4 || !metadata)
      return;

   DXGI_HDR_METADATA_HDR10 hdr10 = {};
   hdr10.RedPrimary[0] = wsi_win32_hdr_u16_scaled(metadata->displayPrimaryRed.x, 50000.0f, 50000u);
   hdr10.RedPrimary[1] = wsi_win32_hdr_u16_scaled(metadata->displayPrimaryRed.y, 50000.0f, 50000u);
   hdr10.GreenPrimary[0] = wsi_win32_hdr_u16_scaled(metadata->displayPrimaryGreen.x, 50000.0f, 50000u);
   hdr10.GreenPrimary[1] = wsi_win32_hdr_u16_scaled(metadata->displayPrimaryGreen.y, 50000.0f, 50000u);
   hdr10.BluePrimary[0] = wsi_win32_hdr_u16_scaled(metadata->displayPrimaryBlue.x, 50000.0f, 50000u);
   hdr10.BluePrimary[1] = wsi_win32_hdr_u16_scaled(metadata->displayPrimaryBlue.y, 50000.0f, 50000u);
   hdr10.WhitePoint[0] = wsi_win32_hdr_u16_scaled(metadata->whitePoint.x, 50000.0f, 50000u);
   hdr10.WhitePoint[1] = wsi_win32_hdr_u16_scaled(metadata->whitePoint.y, 50000.0f, 50000u);
   hdr10.MaxMasteringLuminance = wsi_win32_hdr_u32_scaled(metadata->maxLuminance, 1.0f, 65535u);
   hdr10.MinMasteringLuminance = wsi_win32_hdr_u32_scaled(metadata->minLuminance, 10000.0f, 0xffffffffu);
   hdr10.MaxContentLightLevel = wsi_win32_hdr_u16_scaled(metadata->maxContentLightLevel, 1.0f, 65535u);
   hdr10.MaxFrameAverageLightLevel = wsi_win32_hdr_u16_scaled(metadata->maxFrameAverageLightLevel, 1.0f, 65535u);

   mtx_lock(&chain->d3d11.lock);
   chain->d3d11.hdr_meta = hdr10;
   if (!chain->d3d11.started) {
      chain->d3d11.swap4->SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, sizeof(hdr10), &hdr10);
      chain->d3d11.hdr_dirty = false;
   } else {
      chain->d3d11.hdr_dirty = true;
   }
   mtx_unlock(&chain->d3d11.lock);
}


static void
get_sorted_vk_formats(struct wsi_device *wsi_device, VkFormat *sorted_formats)
{
   for (unsigned i = 0; i < ARRAY_SIZE(available_surface_formats); i++)
      sorted_formats[i] = available_surface_formats[i].format;

   if (wsi_device->force_bgra8_unorm_first) {
      for (unsigned i = 0; i < ARRAY_SIZE(available_surface_formats); i++) {
         if (sorted_formats[i] == VK_FORMAT_B8G8R8A8_UNORM) {
            sorted_formats[i] = sorted_formats[0];
            sorted_formats[0] = VK_FORMAT_B8G8R8A8_UNORM;
            break;
         }
      }
   }
}

static uint32_t
wsi_win32_collect_surface_formats(struct wsi_device *wsi_device,
                                  VkSurfaceFormatKHR *dst,
                                  uint32_t max_count)
{
   uint32_t n = 0;
   VkFormat sorted_formats[ARRAY_SIZE(available_surface_formats)];
   get_sorted_vk_formats(wsi_device, sorted_formats);

   for (unsigned i = 0; i < ARRAY_SIZE(sorted_formats) && n < max_count; i++) {
      dst[n].format = sorted_formats[i];
      dst[n].colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      n++;
   }

   if (wsi_win32_d3d11_capable(wsi_device)) {
      static const VkSurfaceFormatKHR extra_sdr[] = {
         { VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
         { VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
         { VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
      };
      for (unsigned i = 0; i < ARRAY_SIZE(extra_sdr) && n < max_count; i++)
         dst[n++] = extra_sdr[i];

      VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);
      if (pdevice && pdevice->instance &&
          pdevice->instance->enabled_extensions.EXT_swapchain_colorspace) {
         static const VkSurfaceFormatKHR extra_hdr[] = {
            { VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT },
            { VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT },
         };
         for (unsigned i = 0; i < ARRAY_SIZE(extra_hdr) && n < max_count; i++)
            dst[n++] = extra_hdr[i];
      }
   }
   return n;
}

static VkResult
wsi_win32_surface_get_formats(VkIcdSurfaceBase *icd_surface,
                              struct wsi_device *wsi_device,
                              uint32_t* pSurfaceFormatCount,
                              VkSurfaceFormatKHR* pSurfaceFormats)
{
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormatKHR, out, pSurfaceFormats, pSurfaceFormatCount);

   VkSurfaceFormatKHR fmts[12];
   uint32_t count = wsi_win32_collect_surface_formats(wsi_device, fmts, ARRAY_SIZE(fmts));

   for (unsigned i = 0; i < count; i++) {
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, f) {
         *f = fmts[i];
      }
   }

   return vk_outarray_status(&out);
}

static VkResult
wsi_win32_surface_get_formats2(VkIcdSurfaceBase *icd_surface,
                               struct wsi_device *wsi_device,
                               const void *info_next,
                               uint32_t* pSurfaceFormatCount,
                               VkSurfaceFormat2KHR* pSurfaceFormats)
{
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormat2KHR, out, pSurfaceFormats, pSurfaceFormatCount);

   VkSurfaceFormatKHR fmts[12];
   uint32_t count = wsi_win32_collect_surface_formats(wsi_device, fmts, ARRAY_SIZE(fmts));

   for (unsigned i = 0; i < count; i++) {
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, f) {
         assert(f->sType == VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR);
         f->surfaceFormat = fmts[i];
      }
   }

   return vk_outarray_status(&out);
}

static const VkPresentModeKHR present_modes_gdi[] = {
   VK_PRESENT_MODE_FIFO_KHR,
};
static const VkPresentModeKHR present_modes_dxgi[] = {
   VK_PRESENT_MODE_IMMEDIATE_KHR,
   VK_PRESENT_MODE_MAILBOX_KHR,
   VK_PRESENT_MODE_FIFO_KHR,
};

static VkResult
wsi_win32_surface_get_present_modes(VkIcdSurfaceBase *surface,
                                    struct wsi_device *wsi_device,
                                    uint32_t* pPresentModeCount,
                                    VkPresentModeKHR* pPresentModes)
{
   const VkPresentModeKHR *array;
   size_t array_size;
   if (wsi_win32_d3d11_capable(wsi_device)) {
      array = present_modes_dxgi;
      array_size = ARRAY_SIZE(present_modes_dxgi);
   } else if (wsi_device->sw || !wsi_device->win32.get_d3d12_command_queue) {
      array = present_modes_gdi;
      array_size = ARRAY_SIZE(present_modes_gdi);
   } else {
      array = present_modes_dxgi;
      array_size = ARRAY_SIZE(present_modes_dxgi);
   }

   if (pPresentModes == NULL) {
      *pPresentModeCount = array_size;
      return VK_SUCCESS;
   }

   *pPresentModeCount = MIN2(*pPresentModeCount, array_size);
   typed_memcpy(pPresentModes, array, *pPresentModeCount);

   if (*pPresentModeCount < array_size)
      return VK_INCOMPLETE;
   else
      return VK_SUCCESS;
}

static VkResult
wsi_win32_surface_get_present_rectangles(VkIcdSurfaceBase *surface,
                                      struct wsi_device *wsi_device,
                                      uint32_t* pRectCount,
                                      VkRect2D* pRects)
{
   VK_OUTARRAY_MAKE_TYPED(VkRect2D, out, pRects, pRectCount);

   vk_outarray_append_typed(VkRect2D, &out, rect) {
      /* We don't know a size so just return the usual "I don't know." */
      *rect = {
         { 0, 0 },
         { UINT32_MAX, UINT32_MAX },
      };
   }

   return vk_outarray_status(&out);
}

static VkResult
wsi_create_dxgi_image_mem(const struct wsi_swapchain *drv_chain,
                          const struct wsi_image_info *info,
                          struct wsi_image *image)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   const struct wsi_device *wsi = chain->base.wsi;

   assert(chain->base.blit.type != WSI_SWAPCHAIN_BUFFER_BLIT);

   struct wsi_win32_image *win32_image =
      container_of(image, struct wsi_win32_image, base);
   uint32_t image_idx =
      ((uintptr_t)win32_image - (uintptr_t)chain->images) /
      sizeof(*win32_image);
   if (FAILED(chain->dxgi->GetBuffer(image_idx,
                                     IID_PPV_ARGS(&win32_image->dxgi.swapchain_res))))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   VkResult result =
      wsi->win32.create_image_memory(chain->base.device,
                                     win32_image->dxgi.swapchain_res,
                                     &chain->base.alloc,
                                     chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT ?
                                     &image->memory : &image->blit.memory);
   if (result != VK_SUCCESS)
      return result;

   if (chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT)
      return VK_SUCCESS;

   VkImageCreateInfo create = info->create;

   create.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
   create.initialLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

   result = wsi->CreateImage(chain->base.device, &create,
                             &chain->base.alloc, &image->blit.image);
   if (result != VK_SUCCESS)
      return result;

   result = wsi->BindImageMemory(chain->base.device, image->blit.image,
                                 image->blit.memory, 0);
   if (result != VK_SUCCESS)
      return result;

   VkMemoryRequirements reqs;
   wsi->GetImageMemoryRequirements(chain->base.device, image->image, &reqs);

   const VkMemoryDedicatedAllocateInfo memory_dedicated_info = {
      VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      nullptr,
      image->blit.image,
      VK_NULL_HANDLE,
   };
   const VkMemoryAllocateInfo memory_info = {
      VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      &memory_dedicated_info,
      reqs.size,
      info->select_image_memory_type(wsi, reqs.memoryTypeBits),
   };

   return wsi->AllocateMemory(chain->base.device, &memory_info,
                              &chain->base.alloc, &image->memory);
}

enum wsi_swapchain_blit_type
wsi_dxgi_image_needs_blit(const struct wsi_device *wsi,
                          const struct wsi_dxgi_image_params *params,
                          VkDevice device)
{
   if (wsi->win32.requires_blits && wsi->win32.requires_blits(device))
      return WSI_SWAPCHAIN_IMAGE_BLIT;
   else if (params->storage_image)
      return WSI_SWAPCHAIN_IMAGE_BLIT;
   return WSI_SWAPCHAIN_NO_BLIT;
}

VkResult
wsi_dxgi_configure_image(const struct wsi_swapchain *chain,
                         const VkSwapchainCreateInfoKHR *pCreateInfo,
                         const struct wsi_dxgi_image_params *params,
                         struct wsi_image_info *info)
{
   VkResult result =
      wsi_configure_image(chain, pCreateInfo, 0, info);
   if (result != VK_SUCCESS)
      return result;

   info->create_mem = wsi_create_dxgi_image_mem;

   if (chain->blit.type != WSI_SWAPCHAIN_NO_BLIT) {
      wsi_configure_image_blit_image(chain, info);
      info->select_image_memory_type = wsi_select_device_memory_type;
      info->select_blit_dst_memory_type = wsi_select_device_memory_type;
   }

   return VK_SUCCESS;
}

/*
 * D3D11 presenter, per image: a shared D3D11 texture on our adapter whose
 * pages the driver imports as the buffer-blit destination (the frame is
 * copied there, linear, at the texture's pitch), plus the image's own memory.
 */
static VkResult
wsi_win32_create_d3d11_image_mem(const struct wsi_swapchain *drv_chain,
                                 const struct wsi_image_info *info,
                                 struct wsi_image *image)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   struct wsi_win32_image *win32_image = container_of(image, struct wsi_win32_image, base);
   const struct wsi_device *wsi = chain->base.wsi;
   VkResult result;

   D3D11_TEXTURE2D_DESC desc = {};
   desc.Width = info->create.extent.width;
   desc.Height = info->create.extent.height;
   desc.MipLevels = 1;
   desc.ArraySize = 1;
   desc.Format = chain->d3d11.dxgi_format ? chain->d3d11.dxgi_format : DXGI_FORMAT_B8G8R8A8_UNORM;
   desc.SampleDesc.Count = 1;
   desc.Usage = D3D11_USAGE_DEFAULT;
   desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
   desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED;
   if (FAILED(chain->d3d11.dev->CreateTexture2D(&desc, NULL, &win32_image->d3d11.tex)))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   D3D11_QUERY_DESC qdesc = { D3D11_QUERY_EVENT, 0 };
   if (FAILED(chain->d3d11.dev->CreateQuery(&qdesc, &win32_image->d3d11.copied)))
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   const bool no_blit = chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT;
   result = wsi->win32.create_image_memory(chain->base.device, win32_image->d3d11.tex,
                                           &chain->base.alloc,
                                           no_blit ? &image->memory : &image->blit.memory);
   if (result != VK_SUCCESS)
      return result;

   image->num_planes = 1;
   image->sizes[0] = info->linear_size;
   image->row_pitches[0] = info->linear_stride;
   image->offsets[0] = 0;

   if (no_blit)
      return VK_SUCCESS;

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = NULL,
      .flags = 0,
      .size = info->linear_size,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   result = wsi->CreateBuffer(chain->base.device, &buffer_info, &chain->base.alloc, &image->blit.buffer);
   if (result != VK_SUCCESS)
      return result;
   result = wsi->BindBufferMemory(chain->base.device, image->blit.buffer, image->blit.memory, 0);
   if (result != VK_SUCCESS)
      return result;

   VkMemoryRequirements reqs;
   wsi->GetImageMemoryRequirements(chain->base.device, image->image, &reqs);
   const VkMemoryDedicatedAllocateInfo memory_dedicated_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .pNext = NULL,
      .image = image->image,
      .buffer = VK_NULL_HANDLE,
   };
   const VkMemoryAllocateInfo memory_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &memory_dedicated_info,
      .allocationSize = reqs.size,
      .memoryTypeIndex = info->select_image_memory_type(wsi, reqs.memoryTypeBits),
   };
   return wsi->AllocateMemory(chain->base.device, &memory_info, &chain->base.alloc, &image->memory);
}

static VkResult
wsi_win32_image_init(VkDevice device_h,
                     struct wsi_win32_swapchain *chain,
                     const VkSwapchainCreateInfoKHR *create_info,
                     const VkAllocationCallbacks *allocator,
                     struct wsi_win32_image *image)
{
   VkResult result = wsi_create_image(&chain->base, &chain->base.image_info,
                                      &image->base);
   if (result != VK_SUCCESS)
      return result;

   VkIcdSurfaceWin32 *win32_surface = (VkIcdSurfaceWin32 *)create_info->surface;
   chain->wnd = win32_surface->hwnd;
   image->chain = chain;

   if (chain->dxgi || chain->d3d11.swap)
      return VK_SUCCESS;

   chain->chain_dc = GetDC(chain->wnd);
   image->sw.dc = CreateCompatibleDC(chain->chain_dc);
   HBITMAP bmp = NULL;

   BITMAPINFO info = { 0 };
   info.bmiHeader.biSize = sizeof(BITMAPINFO);
   info.bmiHeader.biWidth = create_info->imageExtent.width;
   info.bmiHeader.biHeight = -create_info->imageExtent.height;
   info.bmiHeader.biPlanes = 1;
   info.bmiHeader.biBitCount = 32;
   info.bmiHeader.biCompression = BI_RGB;

   bmp = CreateDIBSection(image->sw.dc, &info, DIB_RGB_COLORS, &image->sw.ppvBits, NULL, 0);
   assert(bmp && image->sw.ppvBits);

   SelectObject(image->sw.dc, bmp);

   BITMAP header;
   int status = GetObject(bmp, sizeof(BITMAP), &header);
   (void)status;
   image->sw.bmp_row_pitch = header.bmWidthBytes;
   image->sw.bmp = bmp;

   return VK_SUCCESS;
}

static void
wsi_win32_image_finish(struct wsi_win32_swapchain *chain,
                       const VkAllocationCallbacks *allocator,
                       struct wsi_win32_image *image)
{
   if (image->dxgi.swapchain_res)
      image->dxgi.swapchain_res->Release();
   if (image->d3d11.copied)
      image->d3d11.copied->Release();
   if (image->d3d11.tex)
      image->d3d11.tex->Release();

   if (image->sw.dc)
      DeleteDC(image->sw.dc);
   if(image->sw.bmp)
      DeleteObject(image->sw.bmp);
   wsi_destroy_image(&chain->base, &image->base);
}

static VkResult
wsi_win32_swapchain_destroy(struct wsi_swapchain *drv_chain,
                            const VkAllocationCallbacks *allocator)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *) drv_chain;

   /* D3D11 presenter: the worker presents what is queued, then leaves. */
   if (chain->d3d11.started) {
      mtx_lock(&chain->d3d11.lock);
      chain->d3d11.stop = true;
      cnd_broadcast(&chain->d3d11.cond);
      mtx_unlock(&chain->d3d11.lock);
      thrd_join(chain->d3d11.thread, NULL);
   }
   if (chain->d3d11.swap) {
      mtx_destroy(&chain->d3d11.lock);
      cnd_destroy(&chain->d3d11.cond);
   }

   for (uint32_t i = 0; i < chain->base.image_count; i++)
      wsi_win32_image_finish(chain, allocator, &chain->images[i]);

   DeleteDC(chain->chain_dc);

   if (chain->surface->current_swapchain == chain)
      chain->surface->current_swapchain = NULL;

   if (chain->dxgi)
      chain->dxgi->Release();
   if (chain->d3d11.ctx)
      chain->d3d11.ctx->Release();
   if (chain->d3d11.swap4)
      chain->d3d11.swap4->Release();
   if (chain->d3d11.swap3)
      chain->d3d11.swap3->Release();
   if (chain->d3d11.swap)
      chain->d3d11.swap->Release();
   if (chain->d3d11.dev)
      chain->d3d11.dev->Release();

   wsi_swapchain_finish(&chain->base);

   u_cnd_monotonic_destroy(&chain->acquire_cond);
   mtx_destroy(&chain->acquire_mutex);

   vk_free(allocator, chain);
   return VK_SUCCESS;
}

static struct wsi_image *
wsi_win32_get_wsi_image(struct wsi_swapchain *drv_chain,
                        uint32_t image_index)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *) drv_chain;

   return &chain->images[image_index].base;
}

static void
wsi_win32_set_image_idle(struct wsi_win32_swapchain *chain,
                         struct wsi_win32_image *image)
{
   if (!chain->dxgi)
      mtx_lock(&chain->acquire_mutex);

   image->state = WSI_IMAGE_IDLE;

   if (!chain->dxgi) {
      u_cnd_monotonic_broadcast(&chain->acquire_cond);
      mtx_unlock(&chain->acquire_mutex);
   }
}

static VkResult
wsi_win32_release_images(struct wsi_swapchain *drv_chain,
                         uint32_t count, const uint32_t *indices)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *)drv_chain;

   if (chain->status == VK_ERROR_SURFACE_LOST_KHR)
      return chain->status;

   for (uint32_t i = 0; i < count; i++) {
      uint32_t index = indices[i];
      assert(index < chain->base.image_count);
      assert(chain->images[index].state == WSI_IMAGE_DRAWING);
      wsi_win32_set_image_idle(chain, &chain->images[index]);
   }

   return VK_SUCCESS;
}

static bool
wsi_win32_find_idle_image(struct wsi_win32_swapchain *chain,
                          uint32_t *out_image_index)
{
   const uint32_t count = chain->base.image_count;
   for (uint32_t n = 0; n < count; n++) {
      const uint32_t i = (chain->next_image + n) % count;
      if (chain->images[i].state == WSI_IMAGE_IDLE) {
         *out_image_index = i;
         chain->images[i].state = WSI_IMAGE_DRAWING;
         chain->next_image = (i + 1) % count;
         return true;
      }
   }
   return false;
}

static VkResult
wsi_win32_acquire_idle_cpu_image_locked(struct wsi_win32_swapchain *chain,
                                        const VkAcquireNextImageInfoKHR *info,
                                        uint32_t *out_image_index)
{
   if (wsi_win32_find_idle_image(chain, out_image_index))
      return VK_SUCCESS;

   if (info->timeout == 0)
      return VK_NOT_READY;

   const uint64_t abs_timeout = os_time_get_absolute_timeout(info->timeout);
   struct timespec abs_timespec;
   timespec_from_nsec(&abs_timespec, abs_timeout);
   do {
      int ret = u_cnd_monotonic_timedwait(
         &chain->acquire_cond, &chain->acquire_mutex, &abs_timespec);
      if (ret == thrd_timedout)
         return VK_TIMEOUT;
      else if (ret != thrd_success)
         return VK_ERROR_OUT_OF_DATE_KHR;
   } while (!wsi_win32_find_idle_image(chain, out_image_index));

   return VK_SUCCESS;
}

static inline VkResult
wsi_win32_acquire_idle_cpu_image(struct wsi_win32_swapchain *chain,
                                 const VkAcquireNextImageInfoKHR *info,
                                 uint32_t *out_image_index)
{
   mtx_lock(&chain->acquire_mutex);
   VkResult result = wsi_win32_acquire_idle_cpu_image_locked(chain, info,
                                                             out_image_index);
   mtx_unlock(&chain->acquire_mutex);
   return result;
}

static VkResult
wsi_win32_acquire_next_image(struct wsi_swapchain *drv_chain,
                             const VkAcquireNextImageInfoKHR *info,
                             uint32_t *image_index)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *)drv_chain;

   /* Bail early if the swapchain is broken */
   if (chain->status != VK_SUCCESS)
      return chain->status;

   /* acquire timeout has to be explicitly handled for sw wsi */
   /* (D3D11 presenter: an image turns idle only once D3D11's copy out of its
    * shared texture is done, see wsi_win32_d3d11_present_image.) */
   if (!chain->dxgi)
      return wsi_win32_acquire_idle_cpu_image(chain, info, image_index);

   if (wsi_win32_find_idle_image(chain, image_index))
      return VK_SUCCESS;

   assert(chain->dxgi);
   uint32_t index = chain->dxgi->GetCurrentBackBufferIndex();
   if (chain->images[index].state == WSI_IMAGE_DRAWING) {
      index = (index + 1) % chain->base.image_count;
      assert(chain->images[index].state == WSI_IMAGE_QUEUED);
   }
   if (chain->wsi->wsi->WaitForFences(chain->base.device, 1,
                                      &chain->base.fences[index],
                                      false, info->timeout) != VK_SUCCESS)
      return VK_TIMEOUT;

   *image_index = index;
   chain->images[index].state = WSI_IMAGE_DRAWING;
   return VK_SUCCESS;
}

static VkResult
wsi_win32_queue_present_dxgi(struct wsi_win32_swapchain *chain,
                             struct wsi_win32_image *image,
                             const VkPresentRegionKHR *damage)
{
   uint32_t rect_count = damage ? damage->rectangleCount : 0;
   STACK_ARRAY(RECT, rects, rect_count);

   for (uint32_t r = 0; r < rect_count; r++) {
      rects[r].left = damage->pRectangles[r].offset.x;
      rects[r].top = damage->pRectangles[r].offset.y;
      rects[r].right = damage->pRectangles[r].offset.x + damage->pRectangles[r].extent.width;
      rects[r].bottom = damage->pRectangles[r].offset.y + damage->pRectangles[r].extent.height;
   }

   DXGI_PRESENT_PARAMETERS params = {
      rect_count,
      rects,
   };

   image->state = WSI_IMAGE_QUEUED;
   UINT sync_interval = chain->base.present_mode == VK_PRESENT_MODE_FIFO_KHR ? 1 : 0;
   UINT present_flags = chain->base.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR ?
      DXGI_PRESENT_ALLOW_TEARING : 0;

   HRESULT hres = chain->dxgi->Present1(sync_interval, present_flags, &params);
   switch (hres) {
   case DXGI_ERROR_DEVICE_REMOVED: return VK_ERROR_DEVICE_LOST;
   case E_OUTOFMEMORY: return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   default:
      if (FAILED(hres))
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      break;
   }

   if (chain->surface->current_swapchain != chain) {
      chain->surface->visual->SetContent(chain->dxgi);
      chain->wsi->dxgi.dcomp->Commit();
      chain->surface->current_swapchain = chain;
   }

   /* Mark the other image idle */
   chain->status = VK_SUCCESS;
   return VK_SUCCESS;
}

/* D3D11 presenter, one image: its blit is done, D3D11 copies the shared
 * texture into the back buffer on the GPU and flips (DWM takes the buffer as it
 * is); the image turns idle once that copy has run (the next frame is blitted
 * into the same texture). Worker thread (or inline without one). */
static void
wsi_win32_d3d11_present_image(struct wsi_win32_swapchain *chain, uint32_t image_index)
{
   struct wsi_win32_image *image = &chain->images[image_index];
   const struct wsi_device *wsi = chain->base.wsi;
   if (wsi->WaitForFences(chain->base.device, 1, &chain->base.fences[image_index], true,
                          UINT64_MAX) != VK_SUCCESS)
      chain->status = VK_ERROR_DEVICE_LOST;
   ID3D11Texture2D *back = NULL;
   if (chain->status == VK_SUCCESS && SUCCEEDED(chain->d3d11.swap->GetBuffer(0, IID_PPV_ARGS(&back)))) {
      chain->d3d11.ctx->CopyResource(back, image->d3d11.tex);
      chain->d3d11.ctx->End(image->d3d11.copied);
      back->Release();
      if (chain->d3d11.swap4) {
         bool apply_hdr = false;
         DXGI_HDR_METADATA_HDR10 hdr10 = {};
         mtx_lock(&chain->d3d11.lock);
         if (chain->d3d11.hdr_dirty) {
            hdr10 = chain->d3d11.hdr_meta;
            chain->d3d11.hdr_dirty = false;
            apply_hdr = true;
         }
         mtx_unlock(&chain->d3d11.lock);
         if (apply_hdr)
            chain->d3d11.swap4->SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, sizeof(hdr10), &hdr10);
      }
      const UINT sync = chain->base.present_mode == VK_PRESENT_MODE_FIFO_KHR ? 1u : 0u;
      const UINT present_flags = (chain->d3d11.allow_tearing && sync == 0u) ? DXGI_PRESENT_ALLOW_TEARING : 0u;
      DXGI_PRESENT_PARAMETERS params = {};
      HRESULT hr = chain->d3d11.swap->Present1(sync, present_flags, &params);
      if (hr == DXGI_ERROR_INVALID_CALL && present_flags != 0u)
         hr = chain->d3d11.swap->Present(sync, 0u);
      if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET)
         chain->status = VK_ERROR_DEVICE_LOST;
      else if (FAILED(hr))
         chain->status = VK_ERROR_OUT_OF_DATE_KHR;
      BOOL done = FALSE;
      unsigned spins = 0;
      while (chain->d3d11.ctx->GetData(image->d3d11.copied, &done, sizeof(done), 0) == S_FALSE) {
         if (++spins < 16)
            SwitchToThread();
         else
            Sleep(1);
      }
   } else if (chain->status == VK_SUCCESS) {
      chain->status = VK_ERROR_OUT_OF_DATE_KHR;
   }
   wsi_win32_set_image_idle(chain, image);
}

/* DwmFlush, looked up at run time (no dwmapi import in the ICD). */
static void
wsi_win32_dwm_flush(void)
{
   typedef HRESULT (WINAPI *dwm_flush_fn)(void);
   static dwm_flush_fn fn;
   static bool looked_up;
   if (!looked_up) {
      HMODULE dwm = LoadLibraryA("dwmapi.dll");
      fn = dwm ? (dwm_flush_fn)(void *)GetProcAddress(dwm, "DwmFlush") : NULL;
      looked_up = true;
   }
   if (!fn || FAILED(fn()))
      Sleep(1);
}

static int
wsi_win32_d3d11_worker(void *data)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)data;
   for (;;) {
      mtx_lock(&chain->d3d11.lock);
      while (!chain->d3d11.count && !chain->d3d11.stop)
         cnd_wait(&chain->d3d11.cond, &chain->d3d11.lock);
      if (!chain->d3d11.count) {
         mtx_unlock(&chain->d3d11.lock);
         return 0;
      }
      const uint32_t index = chain->d3d11.queue[chain->d3d11.head];
      chain->d3d11.head = (chain->d3d11.head + 1) % ARRAY_SIZE(chain->d3d11.queue);
      chain->d3d11.count--;
      chain->d3d11.presenting = true;
      cnd_broadcast(&chain->d3d11.cond);
      mtx_unlock(&chain->d3d11.lock);
      wsi_win32_d3d11_present_image(chain, index);
      /* Mailbox, non-tearing immediate, and windowed immediate (which DWM
       * always composites at monitor refresh anyway): pace the presenter to
       * DwmFlush so only shown frames pay the transfer blit + CopyResource.
       * Fullscreen tearing immediate presents unpaced for lowest latency / VRR. */
      bool pace_dwm = !chain->d3d11.allow_tearing;
      if (!pace_dwm && chain->surface && chain->surface->base.hwnd) {
         RECT wr = {};
         HMONITOR mon = MonitorFromWindow(chain->surface->base.hwnd, MONITOR_DEFAULTTONEAREST);
         MONITORINFO mi = { sizeof(mi) };
         if (GetWindowRect(chain->surface->base.hwnd, &wr) && mon && GetMonitorInfoA(mon, &mi)) {
            const bool covers_monitor =
               wr.left <= mi.rcMonitor.left && wr.top <= mi.rcMonitor.top &&
               wr.right >= mi.rcMonitor.right && wr.bottom >= mi.rcMonitor.bottom;
            if (!covers_monitor)
               pace_dwm = true;
         }
      }
      if (chain->base.present_mode != VK_PRESENT_MODE_FIFO_KHR &&
          pace_dwm &&
          chain->status == VK_SUCCESS)
         wsi_win32_dwm_flush();
      mtx_lock(&chain->d3d11.lock);
      chain->d3d11.presenting = false;
      mtx_unlock(&chain->d3d11.lock);
   }
}

/* Mailbox / immediate on the D3D11 presenter: while the worker holds or has
 * queued a frame, a new one would only replace it at the next composition,
 * so drop the new frame before its blit (an image-to-linear transfer job of
 * ~0.6 ms at 800x600) is submitted. Only about one frame per composition is
 * then blitted; the application renders at GPU speed (vkmark: one transfer
 * job per frame halved its frame rate). */
static bool
wsi_win32_skip_blit(struct wsi_swapchain *drv_chain, uint32_t image_index)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *) drv_chain;
   if (!chain->d3d11.swap || chain->base.present_mode == VK_PRESENT_MODE_FIFO_KHR ||
       !chain->d3d11.started)
      return false;
   mtx_lock(&chain->d3d11.lock);
   const bool skip = chain->d3d11.presenting || chain->d3d11.count;
   mtx_unlock(&chain->d3d11.lock);
   chain->images[image_index].d3d11.skipped = skip;
   return skip;
}

static VkResult
wsi_win32_queue_present(struct wsi_swapchain *drv_chain,
                        uint32_t image_index,
                        uint64_t present_id,
                        const VkPresentRegionKHR *damage)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *) drv_chain;
   assert(image_index < chain->base.image_count);
   struct wsi_win32_image *image = &chain->images[image_index];

   assert(image->state == WSI_IMAGE_DRAWING);

   if (chain->dxgi)
      return wsi_win32_queue_present_dxgi(chain, image, damage);

   if (chain->d3d11.swap) {
      if (image->d3d11.skipped) {
         /* Mailbox with a busy presenter: no blit was submitted, the frame
          * is dropped and the image goes back to the application. */
         image->d3d11.skipped = false;
         wsi_win32_set_image_idle(chain, image);
         return chain->status;
      }
      /* To the worker, in order; the application goes on with its next frame. */
      if (!chain->d3d11.started) {
         if (thrd_create(&chain->d3d11.thread, wsi_win32_d3d11_worker, chain) != thrd_success) {
            wsi_win32_d3d11_present_image(chain, image_index);   /* no worker: inline */
            return chain->status;
         }
         chain->d3d11.started = true;
      }
      mtx_lock(&chain->d3d11.lock);
      if (chain->base.present_mode != VK_PRESENT_MODE_FIFO_KHR) {
         if (chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT &&
             (chain->d3d11.presenting || chain->d3d11.count)) {
            /* Mailbox with a busy presenter: NO_BLIT does not call skip_blit,
             * so drop this frame here (matching wsi_win32_skip_blit for all
             * image counts) instead of thrashing queue[]. */
            mtx_unlock(&chain->d3d11.lock);
            wsi_win32_set_image_idle(chain, image);
            return chain->status;
         }
         /* Mailbox: the new frame replaces any not yet presented (those
          * images go back to the application; their fences are waited on
          * before reuse by the common WSI code). */
         while (chain->d3d11.count) {
            const uint32_t old = chain->d3d11.queue[chain->d3d11.head];
            chain->d3d11.head = (chain->d3d11.head + 1) % ARRAY_SIZE(chain->d3d11.queue);
            chain->d3d11.count--;
            wsi_win32_set_image_idle(chain, &chain->images[old]);
         }
      }
      while (chain->d3d11.count == ARRAY_SIZE(chain->d3d11.queue))
         cnd_wait(&chain->d3d11.cond, &chain->d3d11.lock);
      chain->d3d11.queue[(chain->d3d11.head + chain->d3d11.count) % ARRAY_SIZE(chain->d3d11.queue)] = image_index;
      chain->d3d11.count++;
      cnd_broadcast(&chain->d3d11.cond);
      mtx_unlock(&chain->d3d11.lock);
      return chain->status;
   }

   char *ptr = (char *)image->base.cpu_map;
   char *dptr = (char *)image->sw.ppvBits;

   for (unsigned h = 0; h < chain->extent.height; h++) {
      memcpy(dptr, ptr, chain->extent.width * 4);
      dptr += image->sw.bmp_row_pitch;
      ptr += image->base.row_pitches[0];
   }
   if (!StretchBlt(chain->chain_dc, 0, 0, chain->extent.width, chain->extent.height, image->sw.dc, 0, 0, chain->extent.width, chain->extent.height, SRCCOPY))
      chain->status = VK_ERROR_MEMORY_MAP_FAILED;

   wsi_win32_set_image_idle(chain, image);

   return chain->status;
}

static VkResult
wsi_win32_surface_create_swapchain_dxgi(
   wsi_win32_surface *surface,
   VkDevice device,
   struct wsi_win32 *wsi,
   const VkSwapchainCreateInfoKHR *create_info,
   struct wsi_win32_swapchain *chain)
{
   IDXGIFactory4 *factory = wsi->dxgi.factory;
   ID3D12CommandQueue *queue =
      (ID3D12CommandQueue *)wsi->wsi->win32.get_d3d12_command_queue(device);

   DXGI_ALPHA_MODE alpha_mode;
   switch (create_info->compositeAlpha) {
   case VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR:
      alpha_mode = DXGI_ALPHA_MODE_IGNORE;
      break;
   case VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR:
      alpha_mode = DXGI_ALPHA_MODE_PREMULTIPLIED;
      break;
   case VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR:
      alpha_mode = DXGI_ALPHA_MODE_STRAIGHT;
      break;
   default:
      alpha_mode = DXGI_ALPHA_MODE_UNSPECIFIED;
      break;
   }

   DXGI_SWAP_CHAIN_DESC1 desc = {
      create_info->imageExtent.width,
      create_info->imageExtent.height,
      DXGI_FORMAT_B8G8R8A8_UNORM,
      create_info->imageArrayLayers > 1,  // Stereo
      { 1 },                              // SampleDesc
      0,                                  // Usage (filled in below)
      create_info->minImageCount,
      DXGI_SCALING_STRETCH,
      DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
      alpha_mode,
      chain->base.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR ?
         DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u
   };

   if (create_info->imageUsage &
       (VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
      desc.BufferUsage |= DXGI_USAGE_SHADER_INPUT;

   if (create_info->imageUsage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
      desc.BufferUsage |= DXGI_USAGE_RENDER_TARGET_OUTPUT;

   IDXGISwapChain1 *swapchain1;
   if (FAILED(factory->CreateSwapChainForComposition(queue, &desc, NULL, &swapchain1)) ||
       FAILED(swapchain1->QueryInterface(&chain->dxgi)))
      return VK_ERROR_INITIALIZATION_FAILED;

   swapchain1->Release();

   if (!surface->target &&
       FAILED(wsi->dxgi.dcomp->CreateTargetForHwnd(surface->base.hwnd, false, &surface->target)))
      return VK_ERROR_INITIALIZATION_FAILED;

   if (!surface->visual) {
      if (FAILED(wsi->dxgi.dcomp->CreateVisual(&surface->visual)) ||
          FAILED(surface->target->SetRoot(surface->visual)) ||
          FAILED(surface->visual->SetContent(chain->dxgi)) ||
          FAILED(wsi->dxgi.dcomp->Commit()))
         return VK_ERROR_INITIALIZATION_FAILED;

      surface->current_swapchain = chain;
   }
   return VK_SUCCESS;
}

/*
 * D3D11 presenter: a D3D11 device on the driver's adapter (vendor 'RADX', the
 * first hardware one DXGI lists) and a flip-model swapchain for the window.
 * Then the swapchain images use buffer blits into shared D3D11 textures
 * (wsi_win32_create_d3d11_image_mem) at a 64-byte row pitch, as our D3D UMD
 * lays shared textures out. False: the GDI path stays.
 */
static bool
wsi_win32_create_d3d11_presenter(struct wsi_win32_swapchain *chain, struct wsi_win32 *wsi,
                                 const VkSwapchainCreateInfoKHR *create_info)
{
   const DXGI_FORMAT dxgi_fmt = wsi_win32_vk_to_dxgi_format(create_info->imageFormat);
   const uint32_t bpp = vk_format_get_blocksize(create_info->imageFormat);
   if (chain->base.blit.type != WSI_SWAPCHAIN_BUFFER_BLIT ||
       dxgi_fmt == DXGI_FORMAT_UNKNOWN || (bpp != 4u && bpp != 8u))
      return false;
   HMODULE d3d11_mod = LoadLibraryA("d3d11.dll");
   PFN_D3D11_CREATE_DEVICE create_device =
      d3d11_mod ? (PFN_D3D11_CREATE_DEVICE)GetProcAddress(d3d11_mod, "D3D11CreateDevice") : NULL;
   if (!create_device)
      return false;
   IDXGIAdapter1 *adapter = NULL, *found = NULL;
   for (UINT i = 0; !found && wsi->dxgi.factory->EnumAdapters1(i, &adapter) == S_OK; ++i) {
      DXGI_ADAPTER_DESC1 desc;
      if (SUCCEEDED(adapter->GetDesc1(&desc)) && desc.VendorId == 0x58444152u &&
          !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
         found = adapter;
      else
         adapter->Release();
   }
   if (!found)
      return false;
   static const D3D_FEATURE_LEVEL levels[] = {
      D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0,
   };
   HRESULT hr = create_device(found, D3D_DRIVER_TYPE_UNKNOWN, NULL, 0, levels, ARRAY_SIZE(levels),
                              D3D11_SDK_VERSION, &chain->d3d11.dev, NULL, &chain->d3d11.ctx);
   found->Release();
   if (FAILED(hr))
      return false;

   BOOL tearing_supported = FALSE;
   if (chain->base.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR) {
      IDXGIFactory5 *factory5 = NULL;
      if (SUCCEEDED(wsi->dxgi.factory->QueryInterface(IID_PPV_ARGS(&factory5)))) {
         if (FAILED(factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                                                  &tearing_supported, sizeof(tearing_supported))))
            tearing_supported = FALSE;
         factory5->Release();
      }
   }

   DXGI_SWAP_CHAIN_DESC1 desc = {};
   desc.Width = create_info->imageExtent.width;
   desc.Height = create_info->imageExtent.height;
   desc.Format = dxgi_fmt;
   desc.SampleDesc.Count = 1;
   desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
   desc.BufferCount = 2;
   desc.Scaling = DXGI_SCALING_STRETCH;
   desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
   desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
   if (tearing_supported)
      desc.Flags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;

   sunxi_plane_swap_chain(1);
   hr = wsi->dxgi.factory->CreateSwapChainForHwnd(chain->d3d11.dev, chain->surface->base.hwnd,
                                                  &desc, NULL, NULL, &chain->d3d11.swap);
   if (FAILED(hr) && tearing_supported) {
      tearing_supported = FALSE;
      desc.Flags &= ~DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
      hr = wsi->dxgi.factory->CreateSwapChainForHwnd(chain->d3d11.dev, chain->surface->base.hwnd,
                                                     &desc, NULL, NULL, &chain->d3d11.swap);
   }
   sunxi_plane_swap_chain(0);
   if (FAILED(hr)) {
      chain->d3d11.ctx->Release();
      chain->d3d11.dev->Release();
      chain->d3d11.ctx = NULL;
      chain->d3d11.dev = NULL;
      return false;
   }
   chain->d3d11.dxgi_format = dxgi_fmt;
   chain->d3d11.allow_tearing = tearing_supported != FALSE;

   chain->d3d11.swap->QueryInterface(IID_PPV_ARGS(&chain->d3d11.swap3));
   chain->d3d11.swap->QueryInterface(IID_PPV_ARGS(&chain->d3d11.swap4));
   if (chain->d3d11.swap3 &&
       create_info->imageColorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
      DXGI_COLOR_SPACE_TYPE dxgi_cs = wsi_win32_vk_to_dxgi_colorspace(create_info->imageColorSpace);
      UINT cs_sup = 0;
      if (SUCCEEDED(chain->d3d11.swap3->CheckColorSpaceSupport(dxgi_cs, &cs_sup)) &&
          (cs_sup & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) {
         chain->d3d11.swap3->SetColorSpace1(dxgi_cs);
      }
   }

   if (mtx_init(&chain->d3d11.lock, mtx_plain) != thrd_success ||
       cnd_init(&chain->d3d11.cond) != thrd_success) {
      if (chain->d3d11.swap4) { chain->d3d11.swap4->Release(); chain->d3d11.swap4 = NULL; }
      if (chain->d3d11.swap3) { chain->d3d11.swap3->Release(); chain->d3d11.swap3 = NULL; }
      chain->d3d11.swap->Release();
      chain->d3d11.ctx->Release();
      chain->d3d11.dev->Release();
      chain->d3d11.swap = NULL;
      chain->d3d11.ctx = NULL;
      chain->d3d11.dev = NULL;
      return false;
   }

   chain->base.set_hdr_metadata = wsi_win32_d3d11_set_hdr_metadata;

   /* The shared texture's pitch and size. Render directly into it (no-blit
    * linear image with explicit 64-byte-aligned rowPitch) unless disabled by
    * SUNXI_WSI_NO_BLIT=0 or WSI_DEBUG=buffer. */
   struct wsi_image_info *info = &chain->base.image_info;
   info->linear_stride = align(create_info->imageExtent.width * bpp, 64u);
   info->linear_size = (uint64_t)info->linear_stride * create_info->imageExtent.height;
   info->create_mem = wsi_win32_create_d3d11_image_mem;

   /* Default to OPTIMAL (twiddled + FBC) swapchain images with skip_blit in
    * mailbox/immediate modes so only displayed frames (~60 Hz) pay a blit to
    * linear D3D11. Set SUNXI_WSI_NO_BLIT=1 to force direct linear rendering. */
   const char *no_blit_env = getenv("SUNXI_WSI_NO_BLIT");
   const bool no_blit = (no_blit_env && no_blit_env[0] == '1') &&
                        !(WSI_DEBUG & WSI_DEBUG_BUFFER) &&
                        create_info->imageArrayLayers == 1;
   if (no_blit) {
      chain->base.blit.type = WSI_SWAPCHAIN_NO_BLIT;
      info->wsi.blit_src = false;
      info->finish_create = NULL;
      info->create.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
      chain->d3d11.plane_layout = (VkSubresourceLayout) {
         .offset = 0,
         .size = info->linear_size,
         .rowPitch = info->linear_stride,
         .arrayPitch = 0,
         .depthPitch = 0,
      };
      chain->d3d11.explicit_mod = (VkImageDrmFormatModifierExplicitCreateInfoEXT) {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
         .pNext = NULL,
         .drmFormatModifier = 0ULL /* DRM_FORMAT_MOD_LINEAR */,
         .drmFormatModifierPlaneCount = 1,
         .pPlaneLayouts = &chain->d3d11.plane_layout,
      };
      __vk_append_struct(&info->create, &chain->d3d11.explicit_mod);
   }
   return true;
}

static VkResult
wsi_win32_surface_create_swapchain(
   VkIcdSurfaceBase *icd_surface,
   VkDevice device,
   struct wsi_device *wsi_device,
   const VkSwapchainCreateInfoKHR *create_info,
   const VkAllocationCallbacks *allocator,
   struct wsi_swapchain **swapchain_out)
{
   wsi_win32_surface *surface = (wsi_win32_surface *)icd_surface;
   struct wsi_win32 *wsi =
      (struct wsi_win32 *) wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32];

   assert(create_info->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR);

   const unsigned num_images = create_info->minImageCount;
   struct wsi_win32_swapchain *chain;
   size_t size = sizeof(*chain) + num_images * sizeof(chain->images[0]);

   chain = (wsi_win32_swapchain *)vk_zalloc(allocator, size,
                     8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

   if (chain == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   int ret = mtx_init(&chain->acquire_mutex, mtx_plain);
   if (ret != thrd_success) {
      vk_free(allocator, chain);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   ret = u_cnd_monotonic_init(&chain->acquire_cond);
   if (ret != thrd_success) {
      mtx_destroy(&chain->acquire_mutex);
      vk_free(allocator, chain);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   struct wsi_dxgi_image_params dxgi_image_params = {
      { WSI_IMAGE_TYPE_DXGI },
   };
   dxgi_image_params.storage_image = (create_info->imageUsage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;

   struct wsi_cpu_image_params cpu_image_params = {
      { WSI_IMAGE_TYPE_CPU },
   };

   bool supports_dxgi = wsi->dxgi.factory &&
                        wsi->dxgi.dcomp &&
                        wsi->wsi->win32.get_d3d12_command_queue;
   struct wsi_base_image_params *image_params = supports_dxgi ?
      &dxgi_image_params.base : &cpu_image_params.base;

   VkResult result = wsi_swapchain_init(wsi_device, &chain->base, device,
                                        create_info, image_params,
                                        allocator);
   if (result != VK_SUCCESS) {
      u_cnd_monotonic_destroy(&chain->acquire_cond);
      mtx_destroy(&chain->acquire_mutex);
      vk_free(allocator, chain);
      return result;
   }

   chain->base.destroy = wsi_win32_swapchain_destroy;
   chain->base.get_wsi_image = wsi_win32_get_wsi_image;
   chain->base.acquire_next_image = wsi_win32_acquire_next_image;
   chain->base.release_images = wsi_win32_release_images;
   chain->base.queue_present = wsi_win32_queue_present;
   chain->base.skip_blit = wsi_win32_skip_blit;
   chain->base.present_mode = wsi_swapchain_get_present_mode(wsi_device, create_info);
   chain->extent = create_info->imageExtent;

   chain->wsi = wsi;
   chain->status = VK_SUCCESS;

   chain->surface = surface;

   if (image_params->image_type == WSI_IMAGE_TYPE_DXGI) {
      result = wsi_win32_surface_create_swapchain_dxgi(surface, device, wsi, create_info, chain);
      if (result != VK_SUCCESS)
         goto fail;
   } else if (wsi_win32_d3d11_capable(wsi_device) && wsi->dxgi.factory) {
      const bool d3d11 = wsi_win32_create_d3d11_presenter(chain, wsi, create_info);
      mesa_logi("wsi/win32: %s",
                d3d11 ? (chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT
                            ? "D3D11 flip-model presenter (zero-copy no-blit)"
                            : "D3D11 flip-model presenter (buffer blit)")
                      : "GDI presenter (no D3D11 presenter)");
   }

   for (uint32_t image = 0; image < num_images; image++) {
      result = wsi_win32_image_init(device, chain,
                                    create_info, allocator,
                                    &chain->images[image]);
      if (result != VK_SUCCESS)
         goto fail;

      chain->base.image_count++;
   }

   *swapchain_out = &chain->base;

   return VK_SUCCESS;

fail:
   if (surface->visual) {
      surface->visual->SetContent(NULL);
      surface->current_swapchain = NULL;
      wsi->dxgi.dcomp->Commit();
   }
   wsi_win32_swapchain_destroy(&chain->base, allocator);
   return result;
}

static IDXGIFactory4 *
dxgi_get_factory(bool debug)
{
   HMODULE dxgi_mod = LoadLibraryA("DXGI.DLL");
   if (!dxgi_mod) {
      return NULL;
   }

   typedef HRESULT(WINAPI *PFN_CREATE_DXGI_FACTORY2)(UINT flags, REFIID riid, void **ppFactory);
   PFN_CREATE_DXGI_FACTORY2 CreateDXGIFactory2;

   CreateDXGIFactory2 = (PFN_CREATE_DXGI_FACTORY2)GetProcAddress(dxgi_mod, "CreateDXGIFactory2");
   if (!CreateDXGIFactory2) {
      return NULL;
   }

   UINT flags = 0;
   if (debug)
      flags |= DXGI_CREATE_FACTORY_DEBUG;

   IDXGIFactory4 *factory;
   HRESULT hr = CreateDXGIFactory2(flags, IID_PPV_ARGS(&factory));
   if (FAILED(hr)) {
      return NULL;
   }

   return factory;
}

static IDCompositionDevice *
dcomp_get_device()
{
   HMODULE dcomp_mod = LoadLibraryA("DComp.DLL");
   if (!dcomp_mod) {
      return NULL;
   }

   typedef HRESULT (STDAPICALLTYPE *PFN_DCOMP_CREATE_DEVICE)(IDXGIDevice *, REFIID, void **);
   PFN_DCOMP_CREATE_DEVICE DCompositionCreateDevice;

   DCompositionCreateDevice = (PFN_DCOMP_CREATE_DEVICE)GetProcAddress(dcomp_mod, "DCompositionCreateDevice");
   if (!DCompositionCreateDevice) {
      return NULL;
   }

   IDCompositionDevice *device;
   HRESULT hr = DCompositionCreateDevice(NULL, IID_PPV_ARGS(&device));
   if (FAILED(hr)) {
      return NULL;
   }

   return device;
}

VkResult
wsi_win32_init_wsi(struct wsi_device *wsi_device,
                   const VkAllocationCallbacks *alloc,
                   VkPhysicalDevice physical_device)
{
   struct wsi_win32 *wsi;
   VkResult result;

   wsi = (wsi_win32 *)vk_zalloc(alloc, sizeof(*wsi), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!wsi) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail;
   }

   wsi->physical_device = physical_device;
   wsi->alloc = alloc;
   wsi->wsi = wsi_device;

   if (!wsi_device->sw) {
      wsi->dxgi.factory = dxgi_get_factory(WSI_DEBUG & WSI_DEBUG_DXGI);
      if (!wsi->dxgi.factory) {
         vk_free(alloc, wsi);
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto fail;
      }
      /* DirectComposition is unavailable in Session 0 (e.g. OpenSSH/services);
       * keep dcomp NULL so offscreen compute, Vulkan Video, and the D3D11
       * presenter continue to work while DXGI composition checks wsi->dxgi.dcomp. */
      wsi->dxgi.dcomp = dcomp_get_device();
   }

   wsi->base.get_support = wsi_win32_surface_get_support;
   wsi->base.get_capabilities2 = wsi_win32_surface_get_capabilities2;
   wsi->base.get_formats = wsi_win32_surface_get_formats;
   wsi->base.get_formats2 = wsi_win32_surface_get_formats2;
   wsi->base.get_present_modes = wsi_win32_surface_get_present_modes;
   wsi->base.get_present_rectangles = wsi_win32_surface_get_present_rectangles;
   wsi->base.create_swapchain = wsi_win32_surface_create_swapchain;

   wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32] = &wsi->base;

   return VK_SUCCESS;

fail:
   wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32] = NULL;

   return result;
}

void
wsi_win32_finish_wsi(struct wsi_device *wsi_device,
                  const VkAllocationCallbacks *alloc)
{
   struct wsi_win32 *wsi =
      (struct wsi_win32 *)wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32];
   if (!wsi)
      return;

   if (wsi->dxgi.factory)
      wsi->dxgi.factory->Release();
   if (wsi->dxgi.dcomp)
      wsi->dxgi.dcomp->Release();

   vk_free(alloc, wsi);
}
