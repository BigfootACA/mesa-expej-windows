#pragma once
/* SPDX-License-Identifier: MIT */
#include "../dod/edid.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Shared KMD <-> UMD (Mesa pvr / sunxi_gpu_umd) WDDM Escape ABI.
 * All structures are fixed-width, naturally aligned, and versioned so both
 * 64-bit ARM64 kernel and user-mode Vulkan/D3D12/OpenGL drivers share one ABI.
 */
#define SUNXI_GPU_UAPI_MAGIC          0x53584750u /* 'SXGP' */
#define SUNXI_GPU_UAPI_VERSION        1u

typedef enum {
    SunxiGpuEscDevQuery       = 1,
    SunxiGpuEscBoCreate       = 2,
    SunxiGpuEscBoDestroy      = 3,
    SunxiGpuEscVmCreate       = 4,
    SunxiGpuEscVmDestroy      = 5,
    SunxiGpuEscVmMap          = 6,
    SunxiGpuEscVmUnmap        = 7,
    SunxiGpuEscCtxCreate      = 8,
    SunxiGpuEscCtxDestroy     = 9,
    SunxiGpuEscFreeListCreate = 10,
    SunxiGpuEscHwrtCreate     = 11,
    SunxiGpuEscSubmit         = 12,
    SunxiGpuEscFenceQuery         = 13,
    SunxiGpuEscNopPing            = 14,
    SunxiGpuEscDisplayPlanesQuery = 15,
    SunxiGpuEscDisplayPlanesCommit = 16,
    SunxiGpuEscFreeListDestroy    = 17,
    SunxiGpuEscHwrtDestroy        = 18,
    SunxiGpuEscMmuFlush           = 19,
    SunxiGpuEscBoCpuMap           = 20,
    SunxiGpuEscBoCpuUnmap         = 21,
    SunxiGpuEscFenceWait          = 28, /* block until a fence completes (STATUS_NOT_SUPPORTED before 1.0.0.140) */
    SunxiGpuEscBoSync             = 29, /* CPU cache maintenance of a CPU_CACHED BO (STATUS_NOT_SUPPORTED before 1.0.0.142) */
    SunxiGpuEscOrphanRelease      = 30, /* BOs of a stopped device, see below (STATUS_NOT_SUPPORTED before 1.0.0.143) */
} SUNXI_GPU_ESC_OP;

/*
 * ORPHAN_RELEASE. When the device stops (driver update, restart, removal),
 * the buffers that a process has mapped stay mapped, and their memory stays
 * allocated, because the process may still be writing through the mappings.
 * Each lifetime of the device has a generation number. A process reads it
 * when it opens the adapter (generation = 0 only asks), and once nothing of
 * it touches the mappings of an earlier generation any more, it passes that
 * generation here: the kernel driver unmaps and frees them. A process that
 * never does keeps the memory until it exits.
 * With user_va (1.0.0.145; ignored before) only the buffer mapped at that
 * address in the calling process is released, whatever its generation: for
 * a mapping that the user-mode driver has given up (its munmap), while other
 * buffers of the generation are still in use.
 */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t op;
    uint32_t status;
    uint32_t payload_bytes;
    uint32_t reserved;
    uint32_t generation;          /* in: generation to release for the calling process; 0 = none */
    uint32_t current_generation;  /* out: generation of the running device */
    uint64_t released_bytes;      /* out */
    uint64_t orphan_bytes;        /* out: still held, all processes */
    uint64_t user_va;             /* in: 0, or the mapping to release (generation is ignored then) */
} SUNXI_GPU_ESC_ORPHAN_RELEASE;

typedef enum {
    SunxiGpuDmGeom = 1,
    SunxiGpuDmFrag = 2,
    SunxiGpuDmCdm  = 3,
    SunxiGpuDmTdm  = 4,
    SunxiGpuDmTq3d = 5,
} SUNXI_GPU_DM_TYPE;

#define SUNXI_GPU_SUBMIT_FLAG_COMBINED_GEOM_FRAG (1u << 0)
#define SUNXI_GPU_SUBMIT_FLAG_FRAG_PR            (1u << 1)

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t op;          /* SUNXI_GPU_ESC_OP */
    uint32_t status;      /* NTSTATUS / 0 = success */
    uint32_t payload_bytes;
    uint32_t reserved;
} SUNXI_GPU_ESC_HEADER;

/* 1. DEV_QUERY */
typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t arch;             /* 1 = PowerVR, 2 = Mali */
    uint32_t feature_mask;     /* Active SUNXI_GPU_FEAT_* bitmask */
    uint32_t power_ready;      /* 1 = verified power lease held & GPU ready */
    uint32_t fw_booted;        /* 1 = firmware booted and responding to KCCB */
    uint64_t bvnc;             /* Live packed BVNC (0 if unprobed) */
    uint32_t core_clock_hz;
    uint32_t phys_bus_width;
    uint32_t virt_bus_width;
    uint32_t slc_cache_line_bytes;
    uint32_t num_clusters;
    uint32_t cache_coherent;   /* 0 on A733 (WC non-coherent UMA) */
    char core_name[64];
    char fw_name[32];
} SUNXI_GPU_ESC_DEV_QUERY;

/* 2. BO_CREATE / BO_DESTROY */
#define SUNXI_GPU_BO_FLAG_UNCACHED    (1u << 0)
#define SUNXI_GPU_BO_FLAG_WC          (1u << 1)
#define SUNXI_GPU_BO_FLAG_BELOW_4G    (1u << 2)
/*
 * The CPU mapping is cached instead of write-combined. Reading a
 * write-combined mapping runs at about 145 MB/s on the A733, which made every
 * read-back of a 1080p frame cost 49 ms. The GPU is not cache coherent with
 * the CPUs, so the user-mode driver must call SunxiGpuEscBoSync
 *  - after the CPU wrote the buffer and before the GPU reads or writes it, and
 *  - after the GPU wrote the buffer and before the CPU reads it.
 * A kernel driver before 1.0.0.142 ignores the flag (the mapping is
 * write-combined, and BoSync is refused, which is then harmless).
 */
#define SUNXI_GPU_BO_FLAG_CPU_CACHED  (1u << 3)

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t bo_handle;    /* in: a BO this process has mapped */
    uint32_t reserved;
    uint64_t offset;       /* in: bytes from the start of the BO */
    uint64_t size;         /* in: bytes; 0 = to the end of the BO */
} SUNXI_GPU_ESC_BO_SYNC;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint64_t size_bytes;   /* in (rounded up to 4 KiB) */
    uint32_t flags;        /* in */
    uint32_t bo_handle;    /* out */
    uint64_t phys_addr;    /* out (diagnostic / kernel-internal) */
} SUNXI_GPU_ESC_BO_CREATE;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t bo_handle;    /* in */
    uint32_t reserved;
} SUNXI_GPU_ESC_BO_DESTROY;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t bo_handle;    /* in */
    uint32_t reserved;
    uint64_t user_va;      /* out (process-local WC/UC VA) */
} SUNXI_GPU_ESC_BO_CPU_MAP;

/* 3. VM_CREATE / VM_DESTROY / VM_MAP / VM_UNMAP */
typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t vm_handle;    /* out */
    uint32_t reserved;
    uint64_t pc_phys_addr; /* out */
} SUNXI_GPU_ESC_VM_CREATE;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t vm_handle;    /* in */
    uint32_t reserved;
} SUNXI_GPU_ESC_VM_DESTROY;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t vm_handle;    /* in */
    uint32_t bo_handle;    /* in (ignored on unmap) */
    uint64_t gpu_va;       /* in (4 KiB aligned, < 2^40) */
    uint64_t bo_offset;    /* in (4 KiB aligned) */
    uint64_t size_bytes;   /* in (4 KiB aligned) */
    uint32_t mmu_flags;    /* in (PVR_MMU_FLAG_*) */
    uint32_t reserved;
} SUNXI_GPU_ESC_VM_MAP;

/* 4. CTX_CREATE / CTX_DESTROY */
typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t vm_handle;    /* in */
    uint32_t ctx_type;     /* in: 1=Render(GEOM+FRAG), 2=Compute(CDM), 3=Transfer(TDM) */
    uint32_t priority;     /* in */
    uint32_t ctx_handle;   /* out */
} SUNXI_GPU_ESC_CTX_CREATE;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t ctx_handle;   /* in */
    uint32_t reserved;
} SUNXI_GPU_ESC_CTX_DESTROY;

/* 4b. FREELIST / HWRT CREATE & DESTROY */
typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t vm_handle;         /* in */
    uint32_t init_pages;        /* in */
    uint32_t max_pages;         /* in */
    uint32_t grow_pages;        /* in */
    uint64_t base_dev_addr;     /* in (GPU VA of PB page-index BO) */
    uint32_t freelist_handle;   /* out */
    uint32_t reserved;
} SUNXI_GPU_ESC_FREELIST_CREATE;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t freelist_handle;   /* in */
    uint32_t reserved;
} SUNXI_GPU_ESC_FREELIST_DESTROY;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t vm_handle;               /* in */
    uint32_t local_freelist_handle;   /* in */
    uint32_t global_freelist_handle;  /* in */
    uint32_t max_rts;                 /* in (1 for standard RT) */
    uint32_t screen_pixel_max;        /* in */
    uint32_t tpc_stride;              /* in */
    uint64_t multi_sample_ctl;        /* in */
    uint64_t flipped_multi_sample_ctl;/* in */
    uint32_t tpc_size;                /* in */
    uint32_t te_screen;               /* in */
    uint32_t mtile_stride;            /* in */
    uint32_t teaa;                    /* in */
    uint32_t te_mtile1;               /* in */
    uint32_t te_mtile2;               /* in */
    uint32_t isp_merge_lower_x;       /* in */
    uint32_t isp_merge_lower_y;       /* in */
    uint32_t isp_merge_upper_x;       /* in */
    uint32_t isp_merge_upper_y;       /* in */
    uint32_t isp_merge_scale_x;       /* in */
    uint32_t isp_merge_scale_y;       /* in */
    uint32_t rgn_header_size;         /* in */
    uint32_t isp_mtile_size;          /* in */
    uint64_t pm_mlist_dev_addr[2];    /* in */
    uint64_t vheap_table_dev_addr;    /* in */
    uint64_t tail_ptrs_dev_addr;      /* in */
    uint64_t macrotile_array_dev_addr[2]; /* in */
    uint64_t rgn_header_dev_addr[2];  /* in */
    uint64_t rtc_dev_addr;            /* in */
    uint32_t hwrt_handle;             /* out */
    uint32_t reserved;
} SUNXI_GPU_ESC_HWRT_CREATE;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t hwrt_handle;       /* in */
    uint32_t reserved;
} SUNXI_GPU_ESC_HWRT_DESTROY;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t cache_flags;       /* in (0 = flush all pending) */
    uint32_t reserved;
} SUNXI_GPU_ESC_MMU_FLUSH;

/*
 * 5. SUBMIT / FENCE_QUERY / NOP_PING
 * Variable-length command payload follows SUNXI_GPU_ESC_SUBMIT in the Escape buffer:
 *   [SUNXI_GPU_ESC_SUBMIT][cmd_bytes of primary DM payload][frag_bytes if COMBINED_GEOM_FRAG]
 */
typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t ctx_handle;       /* in */
    uint32_t dm;               /* in: SUNXI_GPU_DM_TYPE */
    uint32_t hwrt_handle;      /* in (0 if CDM/TDM/NULL) */
    uint32_t hwrt_index;       /* in (0 or 1 for double-buffered HWRT) */
    uint32_t ext_job_ref;      /* in */
    uint32_t flags;            /* in: SUNXI_GPU_SUBMIT_FLAG_* */
    uint32_t cmd_bytes;        /* in: bytes of primary command stream following struct */
    uint32_t frag_bytes;       /* in: bytes of paired FRAG command stream (when COMBINED) */
    uint64_t wait_fence;       /* in */
    uint64_t signal_fence;     /* out */
} SUNXI_GPU_ESC_SUBMIT;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint64_t fence_seq;        /* in */
    uint64_t completed_seq;    /* out */
    uint32_t signaled;         /* out (0/1) */
    uint32_t reserved;
} SUNXI_GPU_ESC_FENCE_QUERY;

/*
 * FENCE_WAIT: like FENCE_QUERY, but sleeps in the kernel until the fence
 * completes (woken by the GPU interrupt), a hard reset starts or timeout_ms
 * passes. One call waits at most SUNXI_GPU_FENCE_WAIT_MAX_MS, because the
 * escape keeps the adapter busy for mode changes; the caller loops until
 * signaled or its own deadline. timeout_ms 0 is a plain query.
 */
#define SUNXI_GPU_FENCE_WAIT_MAX_MS 32u

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint64_t fence_seq;        /* in */
    uint64_t completed_seq;    /* out */
    uint32_t timeout_ms;       /* in */
    uint32_t signaled;         /* out (0/1) */
} SUNXI_GPU_ESC_FENCE_WAIT;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t ping_seq;         /* in/out */
    uint32_t kccb_slot;        /* out */
    uint32_t fw_acked;         /* out */
    uint32_t reserved;
} SUNXI_GPU_ESC_NOP_PING;

/* 6. DE352 Multi-Plane Overlay (MPO) Query & Commit */
typedef struct {
    uint32_t enabled;
    uint32_t channel;             /* DE352_CHANNEL_ID: 0=VI0, 1=VI1, 2=UI0, 3=UI1, 4=UI3 */
    uint32_t format;              /* DE352_PIXEL_FORMAT: 0=ARGB, 1=ABGR, 2=XRGB, 3=XBGR, 4=RGB565, 5=NV12, 6=NV21, 7=YUYV */
    uint32_t z_order;
    uint32_t global_alpha;        /* 0..255 */
    uint32_t flags;               /* bit0=ignore_pixel_alpha, bit1=premultiplied */
    uint32_t src_x;
    uint32_t src_y;
    uint32_t src_w;
    uint32_t src_h;
    int32_t  dst_x;
    int32_t  dst_y;
    uint32_t dst_w;
    uint32_t dst_h;
    uint64_t phys_addr[2];
    uint32_t pitch[2];
} SUNXI_GPU_ESC_PLANE_ITEM;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t source_id;           /* in */
    uint32_t max_planes;          /* out (4 on disp0, 1 on disp1) */
    uint32_t active_overlays;     /* out */
    uint32_t hw_cursor_enabled;   /* out (0/1) */
    uint32_t hw_cursor_visible;   /* out (0/1) */
    uint32_t max_cursor_dim;      /* out (64) */
    uint32_t supported_formats;   /* out bitmask of (1u << DE352_PIXEL_FORMAT) */
    uint32_t reserved;
} SUNXI_GPU_ESC_DISPLAY_PLANES_QUERY;

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t source_id;           /* in */
    uint32_t overlay_count;       /* in (0 = clear overlays, 1..3 = set overlays) */
    SUNXI_GPU_ESC_PLANE_ITEM overlays[4];
} SUNXI_GPU_ESC_DISPLAY_PLANES_COMMIT;

#ifdef __cplusplus
}
#endif
