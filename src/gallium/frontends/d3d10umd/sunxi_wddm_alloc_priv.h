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
/*
 * A GDI surface (D3DKMDT_STANDARDALLOCATION_GDISURFACE, GDI hardware
 * acceleration): drawn by the kernel driver (DxgkDdiRenderKm) and, for the
 * TEXTURE type, the window's redirection surface DWM samples. share_token is
 * the kernel's (bit 63); bind_flags = its D3DKMDT_GDISURFACETYPE. Opened with
 * SUNXI_WDDM_SHARE_ESC_GDIPAGES for a zero-copy import of its pages.
 */
#define SUNXI_WDDM_ALLOC_GDI         (1u << 6)
/*
 * Mesa winsys D3DKMT VidMm-backed BO (TODO #43): share_token carries a
 * per-process VidMm token (bit 62 set, bit 63 clear). KMD captures its leaf
 * PFNs in WddmUpdatePageTable and exposes them to SunxiGpuEscBoCreate with
 * SUNXI_GPU_BO_FLAG_VIDMM_TOKEN (zero duplicate physical pages, full Windows
 * VidMm / Task Manager GPU memory accounting).
 */
#define SUNXI_WDDM_ALLOC_MESA_BO     (1u << 7)
#define SUNXI_WDDM_ALLOC_CACHED      (1u << 8)
/*
 * A swap chain buffer of our own OpenGL or Vulkan library: its window may have
 * an overlay plane (the kernel driver's Parameters\WddmMpo = 1 leaves other
 * application windows to DWM's composition).
 */
#define SUNXI_WDDM_ALLOC_PLANE       (1u << 9)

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
/* Zero-copy (docs/bringup/zero-copy-surfaces.md, P3): the last present blt
 * from this surface went BO to BO on the G2D. Its producer may stop
 * publishing it to the store while this stays set. */
#define SUNXI_WDDM_SHARE_REPLY_ZC_BLT (1u << 1)
/* Someone read this token from the store in the last second (a process that
 * did not import it, or a present blt that fell back to the store): its
 * producer must keep publishing even though it exported the surface. */
#define SUNXI_WDDM_SHARE_REPLY_STORE_READERS (1u << 2)
/* QUERY (1.0.0.208): the surface this token was last presented to (a DXGKRNL
 * staging surface) can be written by the GPU, under a target other than the
 * one the caller named (QUERY pitch 2, height): ask SUNXI_WDDM_SHARE_ESC_GPUDST. */
#define SUNXI_WDDM_SHARE_REPLY_GPU_DST (1u << 3)
/* QUERY (1.0.0.247): the token was queried for at least a second (1.0.0.742: or
 * presented twice with pitch 3 and never read by a present blt) and no present
 * blt read it in the last one (flip-model presents: DWM composes from the
 * imported BO). A producer of a non-primary surface may skip the store. */
#define SUNXI_WDDM_SHARE_REPLY_NO_BLT (1u << 4)
/* QUERY pitch=3 (1.0.0.517): this token is bound into g_Scanout for DE352
 * hardware MPO overlay scanout, so producer must finish GPU work on CPU. */
#define SUNXI_WDDM_SHARE_REPLY_MPO_SCANOUT (1u << 5)
/* QUERY pitch = 5 (1.0.0.737): GDI has this Direct3D surface open (GetDC with
 * GDI hardware acceleration), so it may have drawn into the allocation.
 * 1.0.0.752: returns once the drawing GDI has recorded so far is done. */
#define SUNXI_WDDM_SHARE_REPLY_GDI_OPEN (1u << 6)
#define SUNXI_WDDM_SHARE_ESC_MAGIC   0x53584750u /* == SUNXI_GPU_UAPI_MAGIC 'SXGP' */
#define SUNXI_WDDM_SHARE_ESC_VERSION 1u
#define SUNXI_WDDM_SHARE_ESC_WRITE   22u
#define SUNXI_WDDM_SHARE_ESC_READ    23u
/* Only the reply bits for share_token; no size fields, nothing copied.
 * With pitch = 1 (1.0.0.203): the present of this surface that follows is
 * pipelined: user_ptr is the GPU submit sequence its frame ends with (0 =
 * done already); the kernel driver's G2D job waits for it, not the caller. */
#define SUNXI_WDDM_SHARE_ESC_QUERY   37u /* 24 is SunxiGpuEscDebugStall */
/* Returns once no pipelined present copy of share_token is pending (or
 * after about a quarter second): before the surface is rendered again. */
#define SUNXI_WDDM_SHARE_ESC_WAITCOPY 38u
/*
 * GPU-written presents (1.0.0.208). The surface share_token was last
 * presented to, offered for SunxiGpuEscBoImport: out user_ptr = its import
 * token, pitch, height, row_bytes (= width * 4), payload_bytes = its
 * D3DDDIFORMAT, generation = its target id. The caller imports it, draws
 * each frame into it on the GPU (RGBA to BGRA), and presents with QUERY
 * pitch = 2, user_ptr = the GPU sequence that frame ends with, height = the
 * target id: the kernel driver then only waits for the GPU and completes the
 * present, no copy. A target that has moved or gone points at a dummy page
 * (its writes are lost) and QUERY answers SUNXI_WDDM_SHARE_REPLY_GPU_DST.
 */
#define SUNXI_WDDM_SHARE_ESC_GPUDST  39u
/*
 * GDI hardware acceleration (1.0.0.221). The pages of the GDI surface named
 * share_token (SUNXI_WDDM_ALLOC_GDI, its own kernel token), offered for
 * SunxiGpuEscBoImport like a GPU-written target: out user_ptr = the import
 * token, pitch, height, row_bytes, payload_bytes = D3DDDIFORMAT, generation =
 * the target id. A process that opened the surface (DWM) samples it with no
 * copy. Pages that move afterwards are replaced by a dummy page (black until
 * the surface is opened again).
 */
#define SUNXI_WDDM_SHARE_ESC_GDIPAGES 40u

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
