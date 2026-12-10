/* SPDX-License-Identifier: MIT */
#pragma once

#include <stdint.h>

#define SUNXI_WDDM_ALLOC_MAGIC      0x5358414Cu /* 'SXAL' */

#define SUNXI_WDDM_ALLOC_PRIMARY     (1u << 0)
#define SUNXI_WDDM_ALLOC_SHARED      (1u << 1)
#define SUNXI_WDDM_ALLOC_PRESENTABLE (1u << 2)
#define SUNXI_WDDM_ALLOC_SHADOW      (1u << 3)
#define SUNXI_WDDM_ALLOC_STAGING     (1u << 4)

typedef struct SUNXI_WDDM_ALLOC_PRIV {
    uint32_t magic;
    uint32_t flags;
    uint32_t width;
    uint32_t height;
    uint32_t pitch;
    uint32_t dxgi_format;
    uint32_t d3dddi_format;
    uint32_t mip_levels;
    uint32_t array_size;
    uint32_t bind_flags;
    uint32_t usage;
    uint32_t vidpn_source_id;
    uint64_t size_bytes;
} SUNXI_WDDM_ALLOC_PRIV;

#ifdef __cplusplus
static_assert(sizeof(SUNXI_WDDM_ALLOC_PRIV) == 56u, "SUNXI_WDDM_ALLOC_PRIV ABI mismatch");
#else
_Static_assert(sizeof(SUNXI_WDDM_ALLOC_PRIV) == 56u, "SUNXI_WDDM_ALLOC_PRIV ABI mismatch");
#endif
