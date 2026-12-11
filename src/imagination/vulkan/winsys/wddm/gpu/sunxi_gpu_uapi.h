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
    /* 22, 23: SUNXI_WDDM_SHARE_ESC_WRITE/READ, see sunxi_wddm_alloc_priv.h */
    /*
     * Test hooks for the GPU watchdog; refused (STATUS_NOT_SUPPORTED) unless
     * the registry value Parameters\GpuDebugEscapes is 1.
     */
    SunxiGpuEscDebugStall         = 24, /* fake a job that never completes */
    SunxiGpuEscDebugRecover       = 25, /* ask the watchdog for a hard reset now */
    SunxiGpuEscResetQuery         = 26, /* hard reset statistics (always allowed) */
    SunxiGpuEscStats              = 27, /* firmware object usage (always allowed) */
    SunxiGpuEscFenceWait          = 28, /* block until a fence completes (STATUS_NOT_SUPPORTED before 1.0.0.140) */
    SunxiGpuEscBoSync             = 29, /* CPU cache maintenance of a CPU_CACHED BO (STATUS_NOT_SUPPORTED before 1.0.0.142) */
    SunxiGpuEscOrphanRelease      = 30, /* BOs of a stopped device, see below (STATUS_NOT_SUPPORTED before 1.0.0.143) */
    SunxiGpuEscAccelQuery         = 31, /* which 2D / video engines are bound (always allowed), see "Accelerators" below */
    SunxiGpuEscAccelG2d           = 32, /* one G2D operation between SUNXI_GPU_BO_FLAG_CONTIGUOUS BOs */
    SunxiGpuEscScanoutBind        = 33, /* scan a primary out of a BO, see "Direct scan-out" below (STATUS_NOT_SUPPORTED before 1.0.0.159) */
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
/*
 * One physically contiguous run of pages (at most 64 MiB; creation fails
 * instead of falling back to scattered pages). The PowerVR never needs this,
 * it has an MMU. The G2D and the Cedar video engine run without an IOMMU and
 * take physical addresses, so they can only work on such BOs; so can a DE352
 * overlay plane (SUNXI_GPU_ESC_PLANE_ITEM::phys_addr). The BO is otherwise an
 * ordinary BO: it maps into a GPU address space and into the process alike,
 * which is what lets a decoded or converted picture be sampled without a
 * copy. BO_CREATE returns its physical address. Add BELOW_4G for the video
 * engine, whose address registers are 32 bits wide. A kernel driver that
 * does not know the flag ignores it: test SunxiGpuEscAccelQuery first.
 */
#define SUNXI_GPU_BO_FLAG_CONTIGUOUS  (1u << 4)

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

/*
 * 5b. GPU watchdog: DEBUG_STALL / DEBUG_RECOVER / RESET_QUERY.
 * A hard reset restarts the firmware in place: jobs in flight are dropped
 * (their fences complete), every context / free list / HWRT keeps working.
 */
typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint64_t fence_seq;        /* out (DEBUG_STALL): the fence that will never complete by itself */
    uint32_t reset_count;      /* out: hard resets since the adapter started */
    uint32_t reset_failures;   /* out: hard resets whose firmware reboot failed */
    uint32_t dropped_jobs;     /* out: jobs lost in hard resets */
    uint32_t banned_contexts;  /* out: contexts refused after repeated resets */
    uint32_t device_lost;      /* out: 1 = the watchdog gave up, restart the device */
    uint32_t job_stall_ms;     /* out: no-progress time that triggers a reset (0 = check off) */
} SUNXI_GPU_ESC_RESET_INFO;

/*
 * 5c. STATS: firmware objects in use, for all processes together. Every
 * kind has a fixed table in the KMD and every object takes whole pages of
 * the 16 MiB firmware heap; a create escape fails with
 * STATUS_INSUFFICIENT_RESOURCES once either runs out.
 * Index: 0 = memory contexts, 1 = free lists, 2 = HWRT data sets,
 * 3 = contexts (render / compute / transfer).
 */
#define SUNXI_GPU_STATS_KINDS 4u
typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t in_use[SUNXI_GPU_STATS_KINDS];     /* out: objects alive now */
    uint32_t peak[SUNXI_GPU_STATS_KINDS];       /* out: most alive at once since the adapter started */
    uint32_t limit[SUNXI_GPU_STATS_KINDS];      /* out: table size */
    uint32_t table_full[SUNXI_GPU_STATS_KINDS]; /* out: creates refused because the table was full */
    uint32_t alloc_failed[SUNXI_GPU_STATS_KINDS]; /* out: creates that failed to get firmware heap or memory */
    uint32_t fw_heap_pages_used;                /* out: 4 KiB pages of the firmware heap in use */
    uint32_t fw_heap_pages_peak;                /* out */
    uint32_t fw_heap_pages_total;               /* out: pages available to objects */
    uint32_t bos;                               /* out: buffer objects alive */
    uint32_t mem_vms;                           /* out: GPU address spaces alive */
    uint32_t mem_ctxs;                          /* out */
} SUNXI_GPU_ESC_STATS;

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

/*
 * 7. Accelerators: the G2D (sunxi_g2d, ACPI\RADXA910) and the Cedar video
 * engine (sunxi_cedar_ve, ACPI\RADXA900). They are separate drivers that own
 * their registers, interrupt and power; sunxi_gpu binds their kernel
 * interfaces when they arrive and lets them work on GPU BOs. Neither engine
 * is behind an IOMMU here, so every buffer must be a
 * SUNXI_GPU_BO_FLAG_CONTIGUOUS BO, and the kernel checks every rectangle
 * and plane against the BO before it hands out a physical address.
 */
typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t abi;               /* out: 1; 0 or STATUS_NOT_SUPPORTED = a kernel driver without accelerators */
    uint32_t enabled;           /* out: registry Parameters\AccelClients (bit 0 = bind the G2D, bit 1 = bind the video engine) */
    uint32_t g2d_bound;         /* out: 0/1 */
    uint32_t g2d_ip_version;    /* out */
    uint32_t g2d_caps;          /* out: SUNXI_GPU_ACCEL_G2D_CAP_* */
    uint32_t g2d_max_width;     /* out */
    uint32_t g2d_max_height;    /* out */
    uint32_t g2d_max_rot_dim;   /* out */
    uint32_t ve_bound;          /* out: 0/1 */
    uint32_t ve_ip_version;     /* out */
    uint32_t ve_codecs;         /* out: bit 0 = H.264, bit 1 = HEVC, as the video engine driver reports them */
    uint32_t ve_max_width;      /* out */
    uint32_t ve_max_height;     /* out */
    uint32_t reserved;
    uint64_t g2d_jobs;          /* out: G2D operations completed since the adapter started */
    uint64_t g2d_failures;      /* out: refused by the checks, or failed in the engine */
    uint64_t ve_done;           /* out: completions the video engine reported */
} SUNXI_GPU_ESC_ACCEL_QUERY;

#define SUNXI_GPU_ACCEL_G2D_CAP_FILL       (1u << 0)
#define SUNXI_GPU_ACCEL_G2D_CAP_BLIT       (1u << 1)
#define SUNXI_GPU_ACCEL_G2D_CAP_ROTATE     (1u << 2)
#define SUNXI_GPU_ACCEL_G2D_CAP_BLEND      (1u << 3)
#define SUNXI_GPU_ACCEL_G2D_CAP_SCALE_CSC  (1u << 4)

/* Pixel formats (the values of SUNXI_G2D_FMT_* in sunxi_g2d/g2d_hw.h). */
#define SUNXI_GPU_ACCEL_FMT_BGRA8   1u  /* B8G8R8A8 / B8G8R8X8 in memory order */
#define SUNXI_GPU_ACCEL_FMT_RGB565  2u
#define SUNXI_GPU_ACCEL_FMT_NV12    3u  /* plane 0 = Y, plane 1 = interleaved UV at half height */
#define SUNXI_GPU_ACCEL_FMT_NV21    4u
#define SUNXI_GPU_ACCEL_FMT_YUYV    5u

typedef struct {
    uint32_t bo_handle;         /* a SUNXI_GPU_BO_FLAG_CONTIGUOUS BO */
    uint32_t format;            /* SUNXI_GPU_ACCEL_FMT_* */
    uint32_t width;             /* of the whole surface, in pixels */
    uint32_t height;
    uint32_t pitch[2];          /* bytes per row of plane 0 and of plane 1 (NV12 / NV21 only) */
    uint64_t offset[2];         /* of each plane from the start of the BO */
} SUNXI_GPU_ACCEL_SURFACE;

#define SUNXI_GPU_ACCEL_G2D_FILL       1u  /* dst rectangle = fill_argb */
#define SUNXI_GPU_ACCEL_G2D_BLIT       2u  /* src rectangle -> dst rectangle, same format, no scaling */
#define SUNXI_GPU_ACCEL_G2D_BLEND      3u  /* dst = src (blend_mode) bg; the three surfaces whole, same size and format */
#define SUNXI_GPU_ACCEL_G2D_ROTATE     4u  /* whole src -> whole dst; dst is height x width for 90 and 270 degrees */
#define SUNXI_GPU_ACCEL_G2D_SCALE_CSC  5u  /* whole src -> whole dst, any size, format conversion (e.g. NV12 -> BGRA8) */

#define SUNXI_GPU_ACCEL_G2D_FLAG_BT709 (1u << 0)  /* SCALE_CSC: BT.709 matrix instead of BT.601 */

typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint32_t op;                /* in: SUNXI_GPU_ACCEL_G2D_* */
    uint32_t flags;             /* in: SUNXI_GPU_ACCEL_G2D_FLAG_* */
    SUNXI_GPU_ACCEL_SURFACE src; /* in: BLIT, BLEND, ROTATE, SCALE_CSC */
    SUNXI_GPU_ACCEL_SURFACE bg;  /* in: BLEND */
    SUNXI_GPU_ACCEL_SURFACE dst; /* in */
    uint32_t src_x;             /* in: BLIT */
    uint32_t src_y;
    uint32_t dst_x;             /* in: FILL, BLIT */
    uint32_t dst_y;
    uint32_t width;             /* in: FILL, BLIT: size of the rectangle */
    uint32_t height;
    uint32_t fill_argb;         /* in: FILL */
    uint32_t blend_mode;        /* in: BLEND: 0 src, 1 src-over, 2 dst-over, 3 src-in, 4 dst-in, 5 add */
    uint32_t alpha_mode;        /* in: BLEND: 0 pixel alpha, 1 global_alpha, 2 pixel x global */
    uint32_t global_alpha;      /* in: BLEND: 0..255 */
    uint32_t rotate_mode;       /* in: ROTATE: 0 none, 1 = 90, 2 = 180, 3 = 270 degrees, 4 flip H, 5 flip V */
    uint32_t reserved;
} SUNXI_GPU_ESC_ACCEL_G2D;

/*
 * Direct scan-out. On a WDDM 2.x adapter a primary lives in scattered
 * aperture pages, which the display engine cannot scan out (no IOMMU), so
 * every flip used to copy the frame twice on the CPU: the user-mode driver
 * from its render target into the allocation, the kernel driver from there
 * into the firmware's frame buffer (8 MiB each at 1080p, the second one in
 * the flip itself). Instead the user-mode driver renders the primary into a
 * SUNXI_GPU_BO_FLAG_CONTIGUOUS BO and names that BO here; a flip of the
 * primary then points the display engine at the BO and copies nothing.
 *
 * The primary is named by the key its allocation was created with
 * (SUNXI_WDDM_ALLOC_SCANOUT_KEY, sunxi_wddm_alloc_priv.h). The frame starts
 * at offset 0 of the BO, in the format of the primary, rows `pitch` bytes
 * apart. The user-mode driver sends this before every present of the
 * primary, after the GPU finished the frame: binding again what is bound
 * costs nothing.
 *
 * bo_handle 0 takes the binding away (the allocation going away does the
 * same). The kernel driver keeps the pages while the display engine still
 * shows them and says so in on_screen: the BO cannot be destroyed until a
 * later flip moved the screen elsewhere (BO_DESTROY answers
 * STATUS_DEVICE_BUSY), so ask again, with the same key, before freeing it.
 */
typedef struct {
    SUNXI_GPU_ESC_HEADER hdr;
    uint64_t key;               /* in: scan-out key of the primary's allocation */
    uint32_t bo_handle;         /* in: a SUNXI_GPU_BO_FLAG_CONTIGUOUS BO; 0 = take the binding away */
    uint32_t width;             /* in: of the frame, in pixels (32 bits per pixel) */
    uint32_t height;
    uint32_t pitch;             /* in: bytes per row */
    uint32_t on_screen;         /* out, bo_handle 0: 1 = pages of this key are still shown and kept */
    uint32_t reserved;
} SUNXI_GPU_ESC_SCANOUT_BIND;

#ifdef __cplusplus
}
#endif
