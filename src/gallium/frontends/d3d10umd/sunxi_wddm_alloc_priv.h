/* SPDX-License-Identifier: MIT */
/*
 * Shared between sunxi_gpu.sys and sunxi_gpu_umd.dll. Keep this file
 * byte-identical with external/mesa/src/gallium/frontends/d3d10umd/
 * sunxi_wddm_alloc_priv.h.
 */
#pragma once

#if !defined(_KERNEL_MODE)
#include <stdint.h>
typedef uint32_t sunxi_u32_t;
typedef uint64_t sunxi_u64_t;
#else
typedef UINT32 sunxi_u32_t;
typedef UINT64 sunxi_u64_t;
#endif

#define SUNXI_WDDM_ALLOC_MAGIC      0x5358414Cu /* 'SXAL' */

#define SUNXI_WDDM_ALLOC_PRIMARY     (1u << 0)
#define SUNXI_WDDM_ALLOC_SHARED      (1u << 1)
#define SUNXI_WDDM_ALLOC_PRESENTABLE (1u << 2)
#define SUNXI_WDDM_ALLOC_SHADOW      (1u << 3)
#define SUNXI_WDDM_ALLOC_STAGING     (1u << 4)
/*
 * share_token is not a share-store token but the key that names this primary
 * in SunxiGpuEscScanoutBind (sunxi_gpu_uapi.h, "Direct scan-out"). Never set
 * together with SUNXI_WDDM_ALLOC_SHARED.
 */
#define SUNXI_WDDM_ALLOC_SCANOUT_KEY (1u << 5)

typedef struct SUNXI_WDDM_ALLOC_PRIV {
    sunxi_u32_t magic;
    sunxi_u32_t flags;
    sunxi_u32_t width;
    sunxi_u32_t height;
    sunxi_u32_t pitch;
    sunxi_u32_t dxgi_format;
    sunxi_u32_t d3dddi_format;
    sunxi_u32_t mip_levels;
    sunxi_u32_t array_size;
    sunxi_u32_t bind_flags;
    sunxi_u32_t usage;
    sunxi_u32_t vidpn_source_id;
    sunxi_u64_t size_bytes;
    /*
     * Shared surfaces: a token the creating UMD picks (unique per surface).
     * Every process that opens the resource receives this private data, so
     * producer and consumers name the surface by it in the share escapes.
     * 0 = not shared through the KMD share store.
     */
    sunxi_u64_t share_token;
} SUNXI_WDDM_ALLOC_PRIV;

/*
 * Share store escapes (pfnEscapeCb, D3DKMTEscape). Consumers cannot
 * pfnLockCb an allocation opened from another process (E_INVALIDARG for any
 * flags), and these allocations are never resident in a GPU segment, so the
 * KMD keeps the published pixels of each shared surface itself.
 *
 *   WRITE: copy `height` rows of `row_bytes` from user_ptr (stride `pitch`)
 *          into the store of share_token; generation is bumped (out).
 *   READ:  user_ptr == 0: only return the current generation (0 = nothing
 *          published yet). Otherwise copy the stored rows to user_ptr.
 *
 * The leading six words have the layout of SUNXI_GPU_ESC_HEADER.
 *
 * reserved is 0 in a request. In the reply it carries SUNXI_WDDM_SHARE_REPLY_*
 * bits (a kernel driver that knows none leaves it 0).
 */
/*
 * A present blt whose source was published reads the store, not the source's
 * allocation: the publisher need not copy the surface into its allocation
 * as well.
 */
#define SUNXI_WDDM_SHARE_REPLY_BLT_FROM_STORE (1u << 0)
#define SUNXI_WDDM_SHARE_ESC_MAGIC   0x53584750u /* == SUNXI_GPU_UAPI_MAGIC 'SXGP' */
#define SUNXI_WDDM_SHARE_ESC_VERSION 1u
#define SUNXI_WDDM_SHARE_ESC_WRITE   22u
#define SUNXI_WDDM_SHARE_ESC_READ    23u

typedef struct SUNXI_WDDM_SHARE_ESC {
    sunxi_u32_t magic;
    sunxi_u32_t version;
    sunxi_u32_t op;
    sunxi_u32_t status;        /* out: NTSTATUS */
    sunxi_u32_t payload_bytes;
    sunxi_u32_t reserved;      /* in: 0; out: SUNXI_WDDM_SHARE_REPLY_* */
    sunxi_u64_t share_token;
    sunxi_u64_t user_ptr;      /* rows in the calling process */
    sunxi_u32_t pitch;         /* bytes between rows at user_ptr */
    sunxi_u32_t height;
    sunxi_u32_t row_bytes;
    sunxi_u32_t generation;    /* out */
} SUNXI_WDDM_SHARE_ESC;

#ifdef __cplusplus
static_assert(sizeof(SUNXI_WDDM_ALLOC_PRIV) == 64u, "SUNXI_WDDM_ALLOC_PRIV ABI mismatch");
static_assert(sizeof(SUNXI_WDDM_SHARE_ESC) == 56u, "SUNXI_WDDM_SHARE_ESC ABI mismatch");
#else
_Static_assert(sizeof(SUNXI_WDDM_ALLOC_PRIV) == 64u, "SUNXI_WDDM_ALLOC_PRIV ABI mismatch");
_Static_assert(sizeof(SUNXI_WDDM_SHARE_ESC) == 56u, "SUNXI_WDDM_SHARE_ESC ABI mismatch");
#endif
