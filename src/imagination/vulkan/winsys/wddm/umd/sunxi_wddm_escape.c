/* SPDX-License-Identifier: MIT */
#include "sunxi_wddm_escape.h"
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

/* Minimal binary-exact D3DKMT ABI definitions (from d3dkmthk.h, zero WDK dependency). */
typedef uint32_t SUNXI_D3DKMT_HANDLE;

typedef struct {
    SUNXI_D3DKMT_HANDLE hAdapter;
    LUID AdapterLuid;
    uint32_t NumOfSources;
    int32_t bPresentMoveRegionsPreferred;
} SUNXI_D3DKMT_ADAPTERINFO;

typedef struct {
    uint32_t NumAdapters;
    SUNXI_D3DKMT_ADAPTERINFO *pAdapters;
} SUNXI_D3DKMT_ENUMADAPTERS2;

typedef struct {
    SUNXI_D3DKMT_HANDLE hAdapter;
} SUNXI_D3DKMT_CLOSEADAPTER;

typedef struct {
    SUNXI_D3DKMT_HANDLE hAdapter;
    SUNXI_D3DKMT_HANDLE hDevice;
    uint32_t Type; /* 0 = D3DKMT_ESCAPE_DRIVERPRIVATE */
    uint32_t Flags;
    void *pPrivateDriverData;
    uint32_t PrivateDriverDataSize;
    SUNXI_D3DKMT_HANDLE hContext;
} SUNXI_D3DKMT_ESCAPE;

typedef int32_t (WINAPI *PFN_D3DKMTEnumAdapters2)(SUNXI_D3DKMT_ENUMADAPTERS2 *);
typedef int32_t (WINAPI *PFN_D3DKMTCloseAdapter)(const SUNXI_D3DKMT_CLOSEADAPTER *);
typedef int32_t (WINAPI *PFN_D3DKMTEscape)(const SUNXI_D3DKMT_ESCAPE *);

/* Binary-exact WDDM 2.x D3DKMT structs for VidMm BO management (TODO #43).
 * Layout matches Windows Kits 10 d3dkmthk.h on both 64-bit (_WIN64) and
 * 32-bit x86 WOW64 (!_WIN64). */
typedef struct {
    union {
        SUNXI_D3DKMT_HANDLE hAdapter;
        void *pAdapter;
#ifdef _WIN64
        uint64_t align;
#endif
    };
    uint32_t Flags;
    SUNXI_D3DKMT_HANDLE hDevice;
    void *pCommandBuffer;
    uint32_t CommandBufferSize;
#ifdef _WIN64
    uint32_t _pad0;
#endif
    void *pAllocationList;
    uint32_t AllocationListSize;
#ifdef _WIN64
    uint32_t _pad1;
#endif
    void *pPatchLocationList;
    uint32_t PatchLocationListSize;
#ifdef _WIN64
    uint32_t _pad2;
#endif
} SUNXI_D3DKMT_CREATEDEVICE;

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
} SUNXI_D3DKMT_DESTROYDEVICE;

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    uint32_t Priority;
    SUNXI_D3DKMT_HANDLE hPagingQueue;
    SUNXI_D3DKMT_HANDLE hSyncObject;
    void *FenceValueCPUVirtualAddress;
    uint32_t PhysicalAdapterIndex;
#ifdef _WIN64
    uint32_t _pad0;
#endif
} SUNXI_D3DKMT_CREATEPAGINGQUEUE;

typedef struct {
    SUNXI_D3DKMT_HANDLE hPagingQueue;
} SUNXI_D3DDDI_DESTROYPAGINGQUEUE;

typedef struct {
    SUNXI_D3DKMT_HANDLE hAllocation;
#ifdef _WIN64
    uint32_t _pad0;
#endif
    union {
#ifdef _WIN64
        uint64_t align;
#endif
        HANDLE hSection;
        const void *pSystemMem;
    };
    void *pPrivateDriverData;
    uint32_t PrivateDriverDataSize;
    uint32_t VidPnSourceId;
    uint32_t Flags;
#ifdef _WIN64
    uint32_t _pad1;
#endif
    uint64_t GpuVirtualAddress;
    uintptr_t Priority;
    uintptr_t Reserved[5];
} SUNXI_D3DDDI_ALLOCATIONINFO2;

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    SUNXI_D3DKMT_HANDLE hResource;
    SUNXI_D3DKMT_HANDLE hGlobalShare;
#ifdef _WIN64
    uint32_t _pad0;
#endif
    const void *pPrivateRuntimeData;
    uint32_t PrivateRuntimeDataSize;
#ifdef _WIN64
    uint32_t _pad1;
#endif
    const void *pPrivateDriverData;
    uint32_t PrivateDriverDataSize;
    uint32_t NumAllocations;
    SUNXI_D3DDDI_ALLOCATIONINFO2 *pAllocationInfo2;
    uint32_t Flags;
#ifdef _WIN64
    uint32_t _pad2;
#endif
    HANDLE hPrivateRuntimeResourceHandle;
} SUNXI_D3DKMT_CREATEALLOCATION;

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    SUNXI_D3DKMT_HANDLE hResource;
    const SUNXI_D3DKMT_HANDLE *phAllocationList;
    uint32_t AllocationCount;
    uint32_t Flags;
} SUNXI_D3DKMT_DESTROYALLOCATION2;

typedef struct {
    SUNXI_D3DKMT_HANDLE hPagingQueue;
    uint32_t NumAllocations;
    const SUNXI_D3DKMT_HANDLE *AllocationList;
    const uint32_t *PriorityList;
    uint32_t Flags;
#ifdef _WIN64
    uint32_t _pad0;
#endif
    uint64_t PagingFenceValue;
    uint64_t NumBytesToTrim;
} SUNXI_D3DDDI_MAKERESIDENT;

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    uint32_t NumAllocations;
    const SUNXI_D3DKMT_HANDLE *AllocationList;
    uint32_t Flags;
#ifdef _WIN64
    uint32_t _pad0;
#endif
    uint64_t NumBytesToTrim;
} SUNXI_D3DKMT_EVICT;

typedef struct {
    SUNXI_D3DKMT_HANDLE hPagingQueue;
    uint32_t _pad0;
    uint64_t BaseAddress;
    uint64_t MinimumAddress;
    uint64_t MaximumAddress;
    SUNXI_D3DKMT_HANDLE hAllocation;
    uint32_t _pad1;
    uint64_t OffsetInPages;
    uint64_t SizeInPages;
    uint64_t Protection;
    uint64_t DriverProtection;
    uint32_t Reserved0;
    uint32_t _pad2;
    uint64_t Reserved1;
    uint64_t VirtualAddress;
    uint64_t PagingFenceValue;
} SUNXI_D3DDDI_MAPGPUVIRTUALADDRESS;

typedef struct {
    SUNXI_D3DKMT_HANDLE hAdapter;
    uint32_t _pad0;
    uint64_t BaseAddress;
    uint64_t Size;
} SUNXI_D3DKMT_FREEGPUVIRTUALADDRESS;

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    SUNXI_D3DKMT_HANDLE hAllocation;
    uint32_t Flags;
#ifdef _WIN64
    uint32_t _pad0;
#endif
    void *pData;
} SUNXI_D3DKMT_LOCK2;

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    SUNXI_D3DKMT_HANDLE hAllocation;
} SUNXI_D3DKMT_UNLOCK2;

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    uint32_t ObjectCount;
    const SUNXI_D3DKMT_HANDLE *ObjectHandleArray;
    const uint64_t *FenceValueArray;
    HANDLE hAsyncEvent;
    uint32_t Flags;
#ifdef _WIN64
    uint32_t _pad0;
#endif
} SUNXI_D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU;

/* Binary-exact WDDM 2.x D3DKMT structs for native VidSch submission (#70). */
#define SUNXI_D3DDDI_MONITORED_FENCE        5u
#define SUNXI_D3DDDI_MAX_BROADCAST_CONTEXT  64u
#define SUNXI_D3DDDI_MAX_WRITTEN_PRIMARIES  16u

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    uint32_t NodeOrdinal;
    uint32_t EngineAffinity;
    uint32_t Flags;
    void *pPrivateDriverData;
    uint32_t PrivateDriverDataSize;
    uint32_t ClientHint;
    SUNXI_D3DKMT_HANDLE hContext;
#ifdef _WIN64
    uint32_t _pad0;
#endif
} SUNXI_D3DKMT_CREATECONTEXTVIRTUAL;

typedef struct {
    SUNXI_D3DKMT_HANDLE hContext;
} SUNXI_D3DKMT_DESTROYCONTEXT;

typedef struct {
    uint32_t Type;
    uint32_t Flags;
    union {
        struct {
            uint64_t InitialFenceValue;
            void *FenceValueCPUVirtualAddress;
#ifndef _WIN64
            uint32_t _pad_ptr;
#endif
            uint64_t FenceValueGPUVirtualAddress;
            uint32_t EngineAffinity;
            uint32_t Padding;
        } MonitoredFence;
        uint64_t Reserved[8];
    };
    SUNXI_D3DKMT_HANDLE SharedHandle;
    uint32_t _pad_tail;
} SUNXI_D3DDDI_SYNCHRONIZATIONOBJECTINFO2;

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    uint32_t _pad0;
    SUNXI_D3DDDI_SYNCHRONIZATIONOBJECTINFO2 Info;
    SUNXI_D3DKMT_HANDLE hSyncObject;
    uint32_t _pad1;
} SUNXI_D3DKMT_CREATESYNCHRONIZATIONOBJECT2;

typedef struct {
    SUNXI_D3DKMT_HANDLE hSyncObject;
} SUNXI_D3DKMT_DESTROYSYNCHRONIZATIONOBJECT;

typedef struct {
    uint64_t Commands;
    uint32_t CommandLength;
    uint32_t Flags;
    uint64_t PresentHistoryToken;
    uint32_t BroadcastContextCount;
    SUNXI_D3DKMT_HANDLE BroadcastContext[SUNXI_D3DDDI_MAX_BROADCAST_CONTEXT];
#ifdef _WIN64
    uint32_t _pad0;
#endif
    void *pPrivateDriverData;
    uint32_t PrivateDriverDataSize;
    uint32_t NumPrimaries;
    SUNXI_D3DKMT_HANDLE WrittenPrimaries[SUNXI_D3DDDI_MAX_WRITTEN_PRIMARIES];
    uint32_t NumHistoryBuffers;
#ifdef _WIN64
    uint32_t _pad1;
#endif
    SUNXI_D3DKMT_HANDLE *HistoryBufferArray;
} SUNXI_D3DKMT_SUBMITCOMMAND;

typedef struct {
    SUNXI_D3DKMT_HANDLE hContext;
    uint32_t ObjectCount;
    const SUNXI_D3DKMT_HANDLE *ObjectHandleArray;
#ifndef _WIN64
    uint32_t _pad0;
#endif
    union {
        const uint64_t *MonitoredFenceValueArray;
        uint64_t FenceValue;
        uint64_t Reserved[8];
    };
} SUNXI_D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU;

typedef struct {
    uint32_t ObjectCount;
#ifdef _WIN64
    uint32_t _pad0;
#endif
    const SUNXI_D3DKMT_HANDLE *ObjectHandleArray;
    uint32_t Flags;
    uint32_t BroadcastContextCount;
    const SUNXI_D3DKMT_HANDLE *BroadcastContextArray;
#ifndef _WIN64
    uint32_t _pad1;
#endif
    union {
        uint64_t FenceValue;
        HANDLE CpuEventHandle;
        const uint64_t *MonitoredFenceValueArray;
        uint64_t Reserved[8];
    };
} SUNXI_D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2;

#ifdef _WIN64
_Static_assert(sizeof(SUNXI_D3DKMT_CREATEDEVICE) == 64u, "CREATEDEVICE 64");
_Static_assert(sizeof(SUNXI_D3DKMT_CREATEPAGINGQUEUE) == 32u, "CREATEPAGINGQUEUE 64");
_Static_assert(sizeof(SUNXI_D3DDDI_ALLOCATIONINFO2) == 96u, "ALLOCATIONINFO2 64");
_Static_assert(sizeof(SUNXI_D3DKMT_CREATEALLOCATION) == 72u, "CREATEALLOCATION 64");
_Static_assert(sizeof(SUNXI_D3DDDI_MAKERESIDENT) == 48u, "MAKERESIDENT 64");
_Static_assert(sizeof(SUNXI_D3DKMT_EVICT) == 32u, "EVICT 64");
_Static_assert(sizeof(SUNXI_D3DDDI_MAPGPUVIRTUALADDRESS) == 104u, "MAPGPUVA 64");
_Static_assert(sizeof(SUNXI_D3DKMT_LOCK2) == 24u, "LOCK2 64");
_Static_assert(sizeof(SUNXI_D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU) == 40u, "WAITCPU 64");
_Static_assert(sizeof(SUNXI_D3DKMT_CREATECONTEXTVIRTUAL) == 40u, "CREATECONTEXTVIRTUAL 64");
_Static_assert(sizeof(SUNXI_D3DDDI_SYNCHRONIZATIONOBJECTINFO2) == 80u, "SYNCINFO2 64");
_Static_assert(sizeof(SUNXI_D3DKMT_CREATESYNCHRONIZATIONOBJECT2) == 96u, "CREATESYNC2 64");
_Static_assert(sizeof(SUNXI_D3DKMT_SUBMITCOMMAND) == 384u, "SUBMITCOMMAND 64");
_Static_assert(sizeof(SUNXI_D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU) == 80u, "WAITGPU 64");
_Static_assert(sizeof(SUNXI_D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2) == 96u, "SIGNALGPU2 64");
#else
_Static_assert(sizeof(SUNXI_D3DKMT_CREATEDEVICE) == 36u, "CREATEDEVICE 32");
_Static_assert(sizeof(SUNXI_D3DKMT_CREATEPAGINGQUEUE) == 24u, "CREATEPAGINGQUEUE 32");
_Static_assert(sizeof(SUNXI_D3DDDI_ALLOCATIONINFO2) == 56u, "ALLOCATIONINFO2 32");
_Static_assert(sizeof(SUNXI_D3DKMT_CREATEALLOCATION) == 44u, "CREATEALLOCATION 32");
_Static_assert(sizeof(SUNXI_D3DDDI_MAKERESIDENT) == 40u, "MAKERESIDENT 32");
_Static_assert(sizeof(SUNXI_D3DKMT_EVICT) == 24u, "EVICT 32");
_Static_assert(sizeof(SUNXI_D3DDDI_MAPGPUVIRTUALADDRESS) == 104u, "MAPGPUVA 32");
_Static_assert(sizeof(SUNXI_D3DKMT_LOCK2) == 16u, "LOCK2 32");
_Static_assert(sizeof(SUNXI_D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU) == 24u, "WAITCPU 32");
_Static_assert(sizeof(SUNXI_D3DKMT_CREATECONTEXTVIRTUAL) == 32u, "CREATECONTEXTVIRTUAL 32");
_Static_assert(sizeof(SUNXI_D3DDDI_SYNCHRONIZATIONOBJECTINFO2) == 80u, "SYNCINFO2 32");
_Static_assert(sizeof(SUNXI_D3DKMT_CREATESYNCHRONIZATIONOBJECT2) == 96u, "CREATESYNC2 32");
_Static_assert(sizeof(SUNXI_D3DKMT_SUBMITCOMMAND) == 368u, "SUBMITCOMMAND 32");
_Static_assert(sizeof(SUNXI_D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU) == 80u, "WAITGPU 32");
_Static_assert(sizeof(SUNXI_D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2) == 88u, "SIGNALGPU2 32");
#endif

typedef struct {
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
    uint64_t share_token;
} SUNXI_KMT_ALLOC_PRIV;

_Static_assert(sizeof(SUNXI_KMT_ALLOC_PRIV) == 64u, "SUNXI_KMT_ALLOC_PRIV ABI mismatch");

#define SUNXI_KMT_ALLOC_MAGIC    0x5358414Cu /* 'SXAL' */
#define SUNXI_KMT_ALLOC_MESA_BO  (1u << 7)
#define SUNXI_KMT_ALLOC_CACHED   (1u << 8)

typedef int32_t (WINAPI *PFN_D3DKMTCreateDevice)(SUNXI_D3DKMT_CREATEDEVICE *);
typedef int32_t (WINAPI *PFN_D3DKMTDestroyDevice)(const SUNXI_D3DKMT_DESTROYDEVICE *);
typedef int32_t (WINAPI *PFN_D3DKMTCreatePagingQueue)(SUNXI_D3DKMT_CREATEPAGINGQUEUE *);
typedef int32_t (WINAPI *PFN_D3DKMTDestroyPagingQueue)(SUNXI_D3DDDI_DESTROYPAGINGQUEUE *);
typedef int32_t (WINAPI *PFN_D3DKMTCreateAllocation2)(SUNXI_D3DKMT_CREATEALLOCATION *);
typedef int32_t (WINAPI *PFN_D3DKMTDestroyAllocation2)(const SUNXI_D3DKMT_DESTROYALLOCATION2 *);
typedef int32_t (WINAPI *PFN_D3DKMTMakeResident)(SUNXI_D3DDDI_MAKERESIDENT *);
typedef int32_t (WINAPI *PFN_D3DKMTEvict)(SUNXI_D3DKMT_EVICT *);
typedef int32_t (WINAPI *PFN_D3DKMTMapGpuVirtualAddress)(SUNXI_D3DDDI_MAPGPUVIRTUALADDRESS *);
typedef int32_t (WINAPI *PFN_D3DKMTFreeGpuVirtualAddress)(const SUNXI_D3DKMT_FREEGPUVIRTUALADDRESS *);
typedef int32_t (WINAPI *PFN_D3DKMTLock2)(SUNXI_D3DKMT_LOCK2 *);
typedef int32_t (WINAPI *PFN_D3DKMTUnlock2)(const SUNXI_D3DKMT_UNLOCK2 *);
typedef int32_t (WINAPI *PFN_D3DKMTWaitForSyncFromCpu)(const SUNXI_D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU *);
typedef int32_t (WINAPI *PFN_D3DKMTCreateContextVirtual)(SUNXI_D3DKMT_CREATECONTEXTVIRTUAL *);
typedef int32_t (WINAPI *PFN_D3DKMTDestroyContext)(const SUNXI_D3DKMT_DESTROYCONTEXT *);
typedef int32_t (WINAPI *PFN_D3DKMTCreateSyncObj2)(SUNXI_D3DKMT_CREATESYNCHRONIZATIONOBJECT2 *);
typedef int32_t (WINAPI *PFN_D3DKMTDestroySyncObj)(const SUNXI_D3DKMT_DESTROYSYNCHRONIZATIONOBJECT *);
typedef int32_t (WINAPI *PFN_D3DKMTSubmitCommand)(const SUNXI_D3DKMT_SUBMITCOMMAND *);
typedef int32_t (WINAPI *PFN_D3DKMTWaitForSyncFromGpu)(const SUNXI_D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU *);
typedef int32_t (WINAPI *PFN_D3DKMTSignalSyncFromGpu2)(const SUNXI_D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 *);

#define SUNXI_VIDSCH_NODE_COUNT 3u /* 0=3D, 1=Compute, 2=Copy */

typedef struct {
    uint32_t bo_handle;
    SUNXI_D3DKMT_HANDLE hAlloc;
    uint64_t gpu_va;
    uint64_t size_bytes;
} SUNXI_VIDMM_BO_ENTRY;

#define SUNXI_VIDMM_TABLE_CAP 16384u

struct SUNXI_WDDM_ADAPTER {
    HMODULE gdi32;
    PFN_D3DKMTEnumAdapters2 pEnumAdapters2;
    PFN_D3DKMTCloseAdapter  pCloseAdapter;
    PFN_D3DKMTEscape        pEscape;
    SUNXI_D3DKMT_HANDLE     hAdapter;
    LUID                    luid;

    /* D3DKMT VidMm state (TODO #43) */
    int                              vidmm_ready;
    PFN_D3DKMTCreateDevice           pCreateDevice;
    PFN_D3DKMTDestroyDevice          pDestroyDevice;
    PFN_D3DKMTCreatePagingQueue      pCreatePagingQueue;
    PFN_D3DKMTDestroyPagingQueue     pDestroyPagingQueue;
    PFN_D3DKMTCreateAllocation2      pCreateAllocation2;
    PFN_D3DKMTDestroyAllocation2     pDestroyAllocation2;
    PFN_D3DKMTMakeResident           pMakeResident;
    PFN_D3DKMTEvict                  pEvict;
    PFN_D3DKMTMapGpuVirtualAddress   pMapGpuVa;
    PFN_D3DKMTFreeGpuVirtualAddress  pFreeGpuVa;
    PFN_D3DKMTLock2                  pLock2;
    PFN_D3DKMTUnlock2                pUnlock2;
    PFN_D3DKMTWaitForSyncFromCpu     pWaitForSyncFromCpu;
    SUNXI_D3DKMT_HANDLE              hDevice;
    SUNXI_D3DKMT_HANDLE              hPagingQueue;
    SUNXI_D3DKMT_HANDLE              hPagingSync;
    const volatile uint64_t         *pPagingFence;
    SRWLOCK                          vidmm_lock;
    SUNXI_VIDMM_BO_ENTRY            *vidmm_table;

    /* Read-only KMD-mapped user fence progress page (op 61, 0-syscall polling) */
    const volatile SUNXI_GPU_USER_FENCE_PAGE *user_fence_page;

    /* D3DKMT native VidSch submission state (#70) */
    int                              vidsch_cap;
    int                              vidsch_init_done;
    int                              vidsch_ready;
    PFN_D3DKMTCreateContextVirtual   pCreateContextVirtual;
    PFN_D3DKMTDestroyContext         pDestroyContext;
    PFN_D3DKMTCreateSyncObj2         pCreateSyncObj2;
    PFN_D3DKMTDestroySyncObj         pDestroySyncObj;
    PFN_D3DKMTSubmitCommand          pSubmitCommand;
    PFN_D3DKMTWaitForSyncFromGpu     pWaitForSyncFromGpu;
    PFN_D3DKMTSignalSyncFromGpu2     pSignalSyncFromGpu2;
    SUNXI_D3DKMT_HANDLE              vidsch_cmd_alloc;
    uint64_t                         vidsch_cmd_va;
    SUNXI_D3DKMT_HANDLE              vidsch_ctx[SUNXI_VIDSCH_NODE_COUNT];
    SUNXI_D3DKMT_HANDLE              vidsch_sync[SUNXI_VIDSCH_NODE_COUNT];
    const volatile uint64_t         *vidsch_fence_va[SUNXI_VIDSCH_NODE_COUNT];
    uint64_t                         vidsch_next_val[SUNXI_VIDSCH_NODE_COUNT];
    HANDLE                           vidsch_wait_events[8];
    SRWLOCK                          vidsch_lock;
};

static volatile LONG g_vidmm_token_seq = 0;

static void VidMmWaitPagingFence(SUNXI_WDDM_ADAPTER *a, uint64_t fenceVal)
{
    if (!a || !fenceVal || !a->pPagingFence) return;
    if (*a->pPagingFence >= fenceVal) return;
    if (!a->pWaitForSyncFromCpu || !a->hDevice || !a->hPagingSync) return;
    SUNXI_D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU w;
    memset(&w, 0, sizeof(w));
    w.hDevice = a->hDevice;
    w.ObjectCount = 1u;
    w.ObjectHandleArray = &a->hPagingSync;
    w.FenceValueArray = &fenceVal;
    (void)a->pWaitForSyncFromCpu(&w);
}

static void VidMmInit(SUNXI_WDDM_ADAPTER *a, const SUNXI_GPU_ESC_DEV_QUERY *q)
{
    if (!a || !a->gdi32 || !q) return;
    if (!(q->hdr.reserved & SUNXI_GPU_DEV_CAP_VIDMM_BO)) return;
    char env[16] = {0};
    if (GetEnvironmentVariableA("SUNXI_VIDMM", env, sizeof(env)) > 0 && env[0] == '0') return;
#if defined(MESA_DEBUG) && MESA_DEBUG
    if (GetFileAttributesA("C:\\ProgramData\\sunxi\\novidmm") != INVALID_FILE_ATTRIBUTES) return;
#endif

    a->pCreateDevice       = (PFN_D3DKMTCreateDevice)GetProcAddress(a->gdi32, "D3DKMTCreateDevice");
    a->pDestroyDevice      = (PFN_D3DKMTDestroyDevice)GetProcAddress(a->gdi32, "D3DKMTDestroyDevice");
    a->pCreatePagingQueue  = (PFN_D3DKMTCreatePagingQueue)GetProcAddress(a->gdi32, "D3DKMTCreatePagingQueue");
    a->pDestroyPagingQueue = (PFN_D3DKMTDestroyPagingQueue)GetProcAddress(a->gdi32, "D3DKMTDestroyPagingQueue");
    a->pCreateAllocation2  = (PFN_D3DKMTCreateAllocation2)GetProcAddress(a->gdi32, "D3DKMTCreateAllocation2");
    a->pDestroyAllocation2 = (PFN_D3DKMTDestroyAllocation2)GetProcAddress(a->gdi32, "D3DKMTDestroyAllocation2");
    a->pMakeResident       = (PFN_D3DKMTMakeResident)GetProcAddress(a->gdi32, "D3DKMTMakeResident");
    a->pEvict              = (PFN_D3DKMTEvict)GetProcAddress(a->gdi32, "D3DKMTEvict");
    a->pMapGpuVa           = (PFN_D3DKMTMapGpuVirtualAddress)GetProcAddress(a->gdi32, "D3DKMTMapGpuVirtualAddress");
    a->pFreeGpuVa          = (PFN_D3DKMTFreeGpuVirtualAddress)GetProcAddress(a->gdi32, "D3DKMTFreeGpuVirtualAddress");
    a->pLock2              = (PFN_D3DKMTLock2)GetProcAddress(a->gdi32, "D3DKMTLock2");
    a->pUnlock2            = (PFN_D3DKMTUnlock2)GetProcAddress(a->gdi32, "D3DKMTUnlock2");
    a->pWaitForSyncFromCpu = (PFN_D3DKMTWaitForSyncFromCpu)GetProcAddress(a->gdi32, "D3DKMTWaitForSynchronizationObjectFromCpu");
    if (!a->pCreateDevice || !a->pDestroyDevice || !a->pCreatePagingQueue || !a->pDestroyPagingQueue ||
        !a->pCreateAllocation2 || !a->pDestroyAllocation2 || !a->pMakeResident || !a->pEvict ||
        !a->pMapGpuVa || !a->pFreeGpuVa || !a->pLock2 || !a->pUnlock2 || !a->pWaitForSyncFromCpu) {
        return;
    }

    SUNXI_D3DKMT_CREATEDEVICE cd;
    memset(&cd, 0, sizeof(cd));
    cd.hAdapter = a->hAdapter;
    if (a->pCreateDevice(&cd) < 0 || !cd.hDevice) return;

    SUNXI_D3DKMT_CREATEPAGINGQUEUE cpq;
    memset(&cpq, 0, sizeof(cpq));
    cpq.hDevice = cd.hDevice;
    cpq.Priority = 0u; /* D3DDDI_PAGINGQUEUE_PRIORITY_NORMAL */
    if (a->pCreatePagingQueue(&cpq) < 0 || !cpq.hPagingQueue) {
        SUNXI_D3DKMT_DESTROYDEVICE dd = { cd.hDevice };
        a->pDestroyDevice(&dd);
        return;
    }

    SUNXI_VIDMM_BO_ENTRY *tbl = (SUNXI_VIDMM_BO_ENTRY *)calloc(SUNXI_VIDMM_TABLE_CAP, sizeof(*tbl));
    if (!tbl) {
        SUNXI_D3DDDI_DESTROYPAGINGQUEUE dpq = { cpq.hPagingQueue };
        SUNXI_D3DKMT_DESTROYDEVICE dd = { cd.hDevice };
        a->pDestroyPagingQueue(&dpq);
        a->pDestroyDevice(&dd);
        return;
    }

    a->hDevice = cd.hDevice;
    a->hPagingQueue = cpq.hPagingQueue;
    a->hPagingSync = cpq.hSyncObject;
    a->pPagingFence = (const volatile uint64_t *)cpq.FenceValueCPUVirtualAddress;
    InitializeSRWLock(&a->vidmm_lock);
    a->vidmm_table = tbl;
    a->vidmm_ready = 1;
}

static void VidSchShutdown(SUNXI_WDDM_ADAPTER *a)
{
    if (!a) return;
    a->vidsch_ready = 0;
    for (uint32_t i = 0u; i < 8u; ++i) {
        HANDLE ev = (HANDLE)InterlockedExchangePointer((PVOID volatile *)&a->vidsch_wait_events[i], NULL);
        if (ev) CloseHandle(ev);
    }
    for (uint32_t n = 0u; n < SUNXI_VIDSCH_NODE_COUNT; ++n) {
        if (a->vidsch_sync[n] && a->pDestroySyncObj) {
            SUNXI_D3DKMT_DESTROYSYNCHRONIZATIONOBJECT ds = { a->vidsch_sync[n] };
            (void)a->pDestroySyncObj(&ds);
        }
        a->vidsch_sync[n] = 0u;
        a->vidsch_fence_va[n] = NULL;
        if (a->vidsch_ctx[n] && a->pDestroyContext) {
            SUNXI_D3DKMT_DESTROYCONTEXT dc = { a->vidsch_ctx[n] };
            (void)a->pDestroyContext(&dc);
        }
        a->vidsch_ctx[n] = 0u;
    }
    if (a->vidsch_cmd_va && a->pFreeGpuVa) {
        SUNXI_D3DKMT_FREEGPUVIRTUALADDRESS fva;
        memset(&fva, 0, sizeof(fva));
        fva.hAdapter = a->hAdapter;
        fva.BaseAddress = a->vidsch_cmd_va;
        fva.Size = 4096ULL;
        (void)a->pFreeGpuVa(&fva);
        a->vidsch_cmd_va = 0ULL;
    }
    if (a->vidsch_cmd_alloc && a->hDevice) {
        if (a->pEvict) {
            SUNXI_D3DKMT_EVICT ev;
            memset(&ev, 0, sizeof(ev));
            ev.hDevice = a->hDevice;
            ev.NumAllocations = 1u;
            ev.AllocationList = &a->vidsch_cmd_alloc;
            (void)a->pEvict(&ev);
        }
        if (a->pDestroyAllocation2) {
            SUNXI_D3DKMT_DESTROYALLOCATION2 da;
            memset(&da, 0, sizeof(da));
            da.hDevice = a->hDevice;
            da.phAllocationList = &a->vidsch_cmd_alloc;
            da.AllocationCount = 1u;
            (void)a->pDestroyAllocation2(&da);
        }
        a->vidsch_cmd_alloc = 0u;
    }
}

static void VidSchInitLocked(SUNXI_WDDM_ADAPTER *a)
{
    if (!a || !a->gdi32 || !a->vidmm_ready || !a->vidsch_cap) return;
    /* Direct SunxiGpuEscSubmit uses single-syscall hardware MIPS firmware UFO
     * waits with full WAIT_ON_FRAG / GEOM_FENCE overlap and avoids VidSch's
     * 3-syscall + cross-node CPU stall + VidSchWorkerThread hop. Keep native
     * VidSch available via SUNXI_VIDSCH=1 for conformance/scheduler testing. */
    char env[16] = {0};
    if (GetEnvironmentVariableA("SUNXI_VIDSCH", env, sizeof(env)) <= 0 || env[0] != '1') return;

    a->pCreateContextVirtual = (PFN_D3DKMTCreateContextVirtual)GetProcAddress(a->gdi32, "D3DKMTCreateContextVirtual");
    a->pDestroyContext       = (PFN_D3DKMTDestroyContext)GetProcAddress(a->gdi32, "D3DKMTDestroyContext");
    a->pCreateSyncObj2       = (PFN_D3DKMTCreateSyncObj2)GetProcAddress(a->gdi32, "D3DKMTCreateSynchronizationObject2");
    a->pDestroySyncObj       = (PFN_D3DKMTDestroySyncObj)GetProcAddress(a->gdi32, "D3DKMTDestroySynchronizationObject");
    a->pSubmitCommand        = (PFN_D3DKMTSubmitCommand)GetProcAddress(a->gdi32, "D3DKMTSubmitCommand");
    a->pWaitForSyncFromGpu   = (PFN_D3DKMTWaitForSyncFromGpu)GetProcAddress(a->gdi32, "D3DKMTWaitForSynchronizationObjectFromGpu");
    a->pSignalSyncFromGpu2   = (PFN_D3DKMTSignalSyncFromGpu2)GetProcAddress(a->gdi32, "D3DKMTSignalSynchronizationObjectFromGpu2");
    if (!a->pCreateContextVirtual || !a->pDestroyContext || !a->pCreateSyncObj2 || !a->pDestroySyncObj ||
        !a->pSubmitCommand || !a->pWaitForSyncFromGpu || !a->pSignalSyncFromGpu2) {
        return;
    }

    /* 1. Single resident 4 KiB dummy command buffer with a valid VidMm GPU VA. */
    SUNXI_KMT_ALLOC_PRIV ap;
    memset(&ap, 0, sizeof(ap));
    ap.magic = SUNXI_KMT_ALLOC_MAGIC;
    ap.width = 64u;
    ap.height = 16u;
    ap.pitch = 256u;
    ap.mip_levels = 1u;
    ap.array_size = 1u;
    ap.size_bytes = 4096ULL;

    SUNXI_D3DDDI_ALLOCATIONINFO2 ai;
    memset(&ai, 0, sizeof(ai));
    ai.pPrivateDriverData = &ap;
    ai.PrivateDriverDataSize = (uint32_t)sizeof(ap);

    SUNXI_D3DKMT_CREATEALLOCATION ca;
    memset(&ca, 0, sizeof(ca));
    ca.hDevice = a->hDevice;
    ca.NumAllocations = 1u;
    ca.pAllocationInfo2 = &ai;
    if (a->pCreateAllocation2(&ca) < 0 || !ai.hAllocation) {
        return;
    }
    a->vidsch_cmd_alloc = ai.hAllocation;

    SUNXI_D3DDDI_MAKERESIDENT mr;
    memset(&mr, 0, sizeof(mr));
    mr.hPagingQueue = a->hPagingQueue;
    mr.NumAllocations = 1u;
    mr.AllocationList = &a->vidsch_cmd_alloc;
    int32_t st = a->pMakeResident(&mr);
    if (st == 0x00000103 /* STATUS_PENDING */) {
        VidMmWaitPagingFence(a, mr.PagingFenceValue);
        st = 0;
    }
    if (st < 0) {
        VidSchShutdown(a);
        return;
    }

    SUNXI_D3DDDI_MAPGPUVIRTUALADDRESS mva;
    memset(&mva, 0, sizeof(mva));
    mva.hPagingQueue = a->hPagingQueue;
    mva.MinimumAddress = 0x0001000000ULL;
    mva.MaximumAddress = 0x00FFFFFFFFFULL;
    mva.hAllocation = a->vidsch_cmd_alloc;
    mva.OffsetInPages = 0ULL;
    mva.SizeInPages = 1ULL;
    mva.Protection = 1ULL; /* Write = 1 */
    st = a->pMapGpuVa(&mva);
    if (st == 0x00000103 /* STATUS_PENDING */) {
        VidMmWaitPagingFence(a, mva.PagingFenceValue);
        st = 0;
    }
    if (st < 0 || !mva.VirtualAddress) {
        VidSchShutdown(a);
        return;
    }
    a->vidsch_cmd_va = mva.VirtualAddress;

    /* 2. Three virtual contexts (Node 0=3D, 1=Compute, 2=Copy) + monitored fences. */
    SUNXI_WDDM_VIDSCH_CTX_PRIV cp;
    memset(&cp, 0, sizeof(cp));
    cp.magic = SUNXI_WDDM_VIDSCH_CTX_MAGIC;
    cp.version = 1u;

    for (uint32_t n = 0u; n < SUNXI_VIDSCH_NODE_COUNT; ++n) {
        SUNXI_D3DKMT_CREATECONTEXTVIRTUAL cc;
        memset(&cc, 0, sizeof(cc));
        cc.hDevice = a->hDevice;
        cc.NodeOrdinal = n;
        cc.EngineAffinity = 1u;
        cc.pPrivateDriverData = &cp;
        cc.PrivateDriverDataSize = (uint32_t)sizeof(cp);
        if (a->pCreateContextVirtual(&cc) < 0 || !cc.hContext) {
            VidSchShutdown(a);
            return;
        }
        a->vidsch_ctx[n] = cc.hContext;

        SUNXI_D3DKMT_CREATESYNCHRONIZATIONOBJECT2 cs;
        memset(&cs, 0, sizeof(cs));
        cs.hDevice = a->hDevice;
        cs.Info.Type = SUNXI_D3DDDI_MONITORED_FENCE;
        cs.Info.MonitoredFence.InitialFenceValue = 0ULL;
        cs.Info.MonitoredFence.EngineAffinity = 1u;
        if (a->pCreateSyncObj2(&cs) < 0 || !cs.hSyncObject || !cs.Info.MonitoredFence.FenceValueCPUVirtualAddress) {
            VidSchShutdown(a);
            return;
        }
        a->vidsch_sync[n] = cs.hSyncObject;
        a->vidsch_fence_va[n] = (const volatile uint64_t *)cs.Info.MonitoredFence.FenceValueCPUVirtualAddress;
        a->vidsch_next_val[n] = 0ULL;
    }

    a->vidsch_ready = 1;
}

static void VidSchEnsureInit(SUNXI_WDDM_ADAPTER *a)
{
    if (!a || !a->vidsch_cap || a->vidsch_init_done) return;
    AcquireSRWLockExclusive(&a->vidsch_lock);
    if (!a->vidsch_init_done) {
        VidSchInitLocked(a);
        a->vidsch_init_done = 1;
    }
    ReleaseSRWLockExclusive(&a->vidsch_lock);
}

void SunxiWddmReleaseVidSch(SUNXI_WDDM_ADAPTER *a)
{
    if (!a) return;
    AcquireSRWLockExclusive(&a->vidsch_lock);
    VidSchShutdown(a);
    a->vidsch_init_done = 0;
    ReleaseSRWLockExclusive(&a->vidsch_lock);
}

static inline uint32_t VidSchNodeForDm(uint32_t dm)
{
    if (dm == SunxiGpuDmCdm) return 1u;
    if (dm == SunxiGpuDmTdm || dm == SunxiGpuDmTq3d) return 2u;
    return 0u;
}

static inline int VidSchIsTaggedFence(uint64_t fenceSeq)
{
    return (fenceSeq & SUNXI_VIDSCH_FENCE_TAG) != 0ULL;
}

static inline uint64_t VidSchMakeFence(uint32_t node, uint64_t val)
{
    return SUNXI_VIDSCH_FENCE_TAG | ((uint64_t)(node & 7u) << 56) | (val & 0x00FFFFFFFFFFFFFFULL);
}

static inline uint32_t VidSchFenceNode(uint64_t fenceSeq)
{
    return (uint32_t)((fenceSeq >> 56) & 7u);
}

static inline uint64_t VidSchFenceVal(uint64_t fenceSeq)
{
    return fenceSeq & 0x00FFFFFFFFFFFFFFULL;
}

static int VidSchFenceQueryLocal(SUNXI_WDDM_ADAPTER *a, uint64_t fenceSeq, bool *outSignaled)
{
    if (!a || !a->vidsch_ready || !VidSchIsTaggedFence(fenceSeq)) return 0;
    const uint32_t node = VidSchFenceNode(fenceSeq);
    const uint64_t val = VidSchFenceVal(fenceSeq);
    if (node >= SUNXI_VIDSCH_NODE_COUNT || !a->vidsch_fence_va[node]) {
        if (outSignaled) *outSignaled = true;
        return 1;
    }
    const uint64_t cur = *a->vidsch_fence_va[node];
    if (outSignaled) *outSignaled = (cur >= val);
    return 1;
}

static int32_t VidSchFenceWaitOnceLocal(SUNXI_WDDM_ADAPTER *a, uint64_t fenceSeq, uint32_t timeoutMs, bool *outSignaled)
{
    bool sig = false;
    if (!VidSchFenceQueryLocal(a, fenceSeq, &sig)) {
        return (int32_t)0xC000000Du;
    }
    if (sig || timeoutMs == 0u) {
        if (outSignaled) *outSignaled = sig;
        return 0;
    }
    const uint32_t node = VidSchFenceNode(fenceSeq);
    const uint64_t val = VidSchFenceVal(fenceSeq);
    /* Short userspace spin on the mapped monitored fence before paying a
     * kernel transition (~15-30 us); near-complete jobs finish in a few us. */
    if (a->vidsch_fence_va[node]) {
        for (int spin = 0; spin < 64; ++spin) {
            if (*a->vidsch_fence_va[node] >= val) {
                if (outSignaled) *outSignaled = true;
                return 0;
            }
            YieldProcessor();
        }
    }
    const SUNXI_D3DKMT_HANDLE syncObj = a->vidsch_sync[node];
    if (!syncObj || !a->pWaitForSyncFromCpu) {
        if (outSignaled) *outSignaled = true;
        return 0;
    }

    HANDLE ev = NULL;
    for (uint32_t i = 0u; i < 8u; ++i) {
        ev = (HANDLE)InterlockedExchangePointer((PVOID volatile *)&a->vidsch_wait_events[i], NULL);
        if (ev) {
            ResetEvent(ev);
            break;
        }
    }
    if (!ev) {
        ev = CreateEventW(NULL, TRUE, FALSE, NULL);
    }
    if (!ev) {
        Sleep(1u);
        (void)VidSchFenceQueryLocal(a, fenceSeq, &sig);
        if (outSignaled) *outSignaled = sig;
        return 0;
    }
    SUNXI_D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU w;
    memset(&w, 0, sizeof(w));
    w.hDevice = a->hDevice;
    w.ObjectCount = 1u;
    w.ObjectHandleArray = &syncObj;
    w.FenceValueArray = &val;
    w.hAsyncEvent = ev;
    int32_t st = a->pWaitForSyncFromCpu(&w);
    bool ev_reusable = false;
    if (st >= 0) {
        DWORD wr = WaitForSingleObject(ev, timeoutMs);
        ev_reusable = (wr == WAIT_OBJECT_0);
        sig = (*a->vidsch_fence_va[node] >= val);
        st = 0;
    }
    if (ev_reusable) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (InterlockedCompareExchangePointer((PVOID volatile *)&a->vidsch_wait_events[i], ev, NULL) == NULL) {
                ev = NULL;
                break;
            }
        }
    }
    if (ev) CloseHandle(ev);
    if (outSignaled) *outSignaled = sig;
    return st;
}

/* Try submitting via WDDM native VidSch (D3DKMTSubmitCommand + monitored fence).
 * Returns 1 if handled (status in *outStatus), 0 to fall back to SunxiGpuEscSubmit. */
static int VidSchTrySubmit(
    SUNXI_WDDM_ADAPTER *a,
    const SUNXI_GPU_ESC_SUBMIT *req,
    const SUNXI_GPU_ESC_WAIT_LIST *waits,
    const void *cmdPayload,
    const void *fragPayload,
    uint64_t *outSignalFence,
    uint64_t *outCompleted,
    int32_t *outStatus)
{
    if (!a || !req) return 0;
    if (req->flags & SUNXI_GPU_SUBMIT_FLAG_RAW_KMD_FENCE) return 0;
    VidSchEnsureInit(a);
    if (!a->vidsch_ready) return 0;
    const uint32_t node = VidSchNodeForDm(req->dm);
    if (node >= SUNXI_VIDSCH_NODE_COUNT || !a->vidsch_ctx[node] || !a->vidsch_sync[node]) return 0;

    const bool batch = (req->flags & SUNXI_GPU_SUBMIT_FLAG_BATCH) != 0u;
    if (req->cmd_bytes > (batch ? SUNXI_GPU_SUBMIT_BATCH_MAX_BYTES : 4096u) || req->frag_bytes > 4096u) {
        return 0;
    }

    /* Separate VidSch monitored-fence waits from raw KMD fence waits. */
    uint64_t maxNodeWait[SUNXI_VIDSCH_NODE_COUNT] = { 0ULL, 0ULL, 0ULL };
    uint64_t rawWaits[SUNXI_GPU_SUBMIT_MAX_WAITS + 1u];
    uint32_t rawCount = 0u;

    uint64_t allWaits[SUNXI_GPU_SUBMIT_MAX_WAITS + 1u];
    uint32_t allCount = 0u;
    if (req->wait_fence) allWaits[allCount++] = req->wait_fence;
    if (waits) {
        for (uint32_t i = 0u; i < waits->count && i < SUNXI_GPU_SUBMIT_MAX_WAITS; ++i) {
            if (waits->fences[i]) allWaits[allCount++] = waits->fences[i];
        }
    }
    for (uint32_t i = 0u; i < allCount; ++i) {
        const uint64_t wf = allWaits[i];
        if (VidSchIsTaggedFence(wf)) {
            const uint32_t wn = VidSchFenceNode(wf);
            const uint64_t wv = VidSchFenceVal(wf);
            if (wn < SUNXI_VIDSCH_NODE_COUNT && a->vidsch_fence_va[wn] && *a->vidsch_fence_va[wn] < wv) {
                if (wn != node && wv > maxNodeWait[wn]) {
                    maxNodeWait[wn] = wv;
                }
            }
        } else if (rawCount < SUNXI_GPU_SUBMIT_MAX_WAITS + 1u) {
            rawWaits[rawCount++] = wf;
        }
    }

    const int needRawWaitList = (rawCount > 1u);
    const uint32_t headBytes = (uint32_t)sizeof(SUNXI_WDDM_VIDSCH_PRIV) +
                               (needRawWaitList ? (uint32_t)sizeof(SUNXI_GPU_ESC_WAIT_LIST) : 0u);
    const uint32_t totalBytes = headBytes + req->cmd_bytes + (batch ? 0u : req->frag_bytes);
    if (totalBytes > SUNXI_WDDM_VIDSCH_PRIV_MAX) {
        return 0;
    }

    uint8_t privBuf[SUNXI_WDDM_VIDSCH_PRIV_MAX];
    SUNXI_WDDM_VIDSCH_PRIV *vp = (SUNXI_WDDM_VIDSCH_PRIV *)privBuf;
    vp->magic = SUNXI_WDDM_VIDSCH_PRIV_MAGIC;
    vp->total_bytes = totalBytes;
    vp->req = *req;
    vp->req.flags &= ~(SUNXI_GPU_SUBMIT_FLAG_WAIT_LIST | SUNXI_GPU_SUBMIT_FLAG_RAW_KMD_FENCE);
    vp->req.wait_fence = (rawCount >= 1u) ? rawWaits[0] : 0ULL;
    if (needRawWaitList) {
        vp->req.flags |= SUNXI_GPU_SUBMIT_FLAG_WAIT_LIST;
        SUNXI_GPU_ESC_WAIT_LIST *wl = (SUNXI_GPU_ESC_WAIT_LIST *)(privBuf + sizeof(SUNXI_WDDM_VIDSCH_PRIV));
        memset(wl, 0, sizeof(*wl));
        wl->count = rawCount - 1u;
        for (uint32_t i = 0u; i < wl->count; ++i) wl->fences[i] = rawWaits[i + 1u];
    }
    if (req->cmd_bytes > 0u) {
        if (cmdPayload) memcpy(privBuf + headBytes, cmdPayload, req->cmd_bytes);
        else memset(privBuf + headBytes, 0, req->cmd_bytes);
    }
    if (!batch && req->frag_bytes > 0u) {
        if (fragPayload) memcpy(privBuf + headBytes + req->cmd_bytes, fragPayload, req->frag_bytes);
        else memset(privBuf + headBytes + req->cmd_bytes, 0, req->frag_bytes);
    }

    SUNXI_D3DKMT_HANDLE waitObjs[SUNXI_VIDSCH_NODE_COUNT];
    uint64_t waitVals[SUNXI_VIDSCH_NODE_COUNT];
    uint32_t waitCount = 0u;
    for (uint32_t n = 0u; n < SUNXI_VIDSCH_NODE_COUNT; ++n) {
        if (maxNodeWait[n] != 0ULL && a->vidsch_sync[n]) {
            waitObjs[waitCount] = a->vidsch_sync[n];
            waitVals[waitCount] = maxNodeWait[n];
            ++waitCount;
        }
    }

    const SUNXI_D3DKMT_HANDLE ctx = a->vidsch_ctx[node];
    int32_t st = 0;
    uint64_t sigVal = 0ULL;

    AcquireSRWLockExclusive(&a->vidsch_lock);
    if (waitCount > 0u) {
        SUNXI_D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU wfg;
        memset(&wfg, 0, sizeof(wfg));
        wfg.hContext = ctx;
        wfg.ObjectCount = waitCount;
        wfg.ObjectHandleArray = waitObjs;
        wfg.MonitoredFenceValueArray = waitVals;
        st = a->pWaitForSyncFromGpu(&wfg);
    }
    if (st >= 0) {
        SUNXI_D3DKMT_SUBMITCOMMAND sc;
        memset(&sc, 0, sizeof(sc));
        sc.Commands = a->vidsch_cmd_va;
        sc.CommandLength = 4u;
        sc.BroadcastContextCount = 1u;
        sc.BroadcastContext[0] = ctx;
        sc.pPrivateDriverData = privBuf;
        sc.PrivateDriverDataSize = totalBytes;
        st = a->pSubmitCommand(&sc);
    }
    if (st >= 0) {
        sigVal = ++a->vidsch_next_val[node];
        SUNXI_D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 sg;
        memset(&sg, 0, sizeof(sg));
        sg.ObjectCount = 1u;
        sg.ObjectHandleArray = &a->vidsch_sync[node];
        sg.BroadcastContextCount = 1u;
        sg.BroadcastContextArray = &ctx;
        sg.MonitoredFenceValueArray = &sigVal;
        st = a->pSignalSyncFromGpu2(&sg);
    }
    ReleaseSRWLockExclusive(&a->vidsch_lock);

    if (st < 0) {
        /* If VidSch submission failed cleanly before signaling, fall back to Escape. */
        return 0;
    }
    if (outSignalFence) *outSignalFence = VidSchMakeFence(node, sigVal);
    if (outCompleted) *outCompleted = 0ULL;
    if (outStatus) *outStatus = 0;
    return 1;
}

static void VidMmReleaseEntry(SUNXI_WDDM_ADAPTER *a, const SUNXI_VIDMM_BO_ENTRY *e)
{
    if (!a || !a->vidmm_ready || !e || !e->hAlloc) return;
    if (e->gpu_va && e->size_bytes) {
        SUNXI_D3DKMT_FREEGPUVIRTUALADDRESS fva;
        memset(&fva, 0, sizeof(fva));
        fva.hAdapter = a->hAdapter;
        fva.BaseAddress = e->gpu_va;
        fva.Size = e->size_bytes;
        (void)a->pFreeGpuVa(&fva);
    }
    SUNXI_D3DKMT_EVICT ev;
    memset(&ev, 0, sizeof(ev));
    ev.hDevice = a->hDevice;
    ev.NumAllocations = 1u;
    ev.AllocationList = &e->hAlloc;
    (void)a->pEvict(&ev);

    SUNXI_D3DKMT_DESTROYALLOCATION2 da;
    memset(&da, 0, sizeof(da));
    da.hDevice = a->hDevice;
    da.phAllocationList = &e->hAlloc;
    da.AllocationCount = 1u;
    (void)a->pDestroyAllocation2(&da);
}

static void VidMmShutdown(SUNXI_WDDM_ADAPTER *a)
{
    if (!a || !a->vidmm_ready) return;
    if (a->vidmm_table) {
        for (uint32_t i = 0u; i < SUNXI_VIDMM_TABLE_CAP; ++i) {
            if (a->vidmm_table[i].bo_handle && a->vidmm_table[i].hAlloc) {
                VidMmReleaseEntry(a, &a->vidmm_table[i]);
            }
        }
        free(a->vidmm_table);
        a->vidmm_table = NULL;
    }
    if (a->hPagingQueue && a->pDestroyPagingQueue) {
        SUNXI_D3DDDI_DESTROYPAGINGQUEUE dpq = { a->hPagingQueue };
        (void)a->pDestroyPagingQueue(&dpq);
        a->hPagingQueue = 0u;
    }
    if (a->hDevice && a->pDestroyDevice) {
        SUNXI_D3DKMT_DESTROYDEVICE dd = { a->hDevice };
        (void)a->pDestroyDevice(&dd);
        a->hDevice = 0u;
    }
    a->vidmm_ready = 0;
}

/*
 * Where the search for a handle starts. The low bits of a handle are its place
 * in the kernel's table of 16384 (SUNXI_GPU_BO_INDEX_BITS), so live handles
 * start at different places.
 */
static uint32_t VidMmHome(uint32_t boHandle)
{
    return boHandle & (SUNXI_VIDMM_TABLE_CAP - 1u);
}

static int VidMmInsert(SUNXI_WDDM_ADAPTER *a, const SUNXI_VIDMM_BO_ENTRY *e)
{
    if (!a || !a->vidmm_table || !e || !e->bo_handle) return 0;
    const uint32_t mask = SUNXI_VIDMM_TABLE_CAP - 1u;
    const uint32_t idx = VidMmHome(e->bo_handle);
    AcquireSRWLockExclusive(&a->vidmm_lock);
    for (uint32_t i = 0u; i < SUNXI_VIDMM_TABLE_CAP; ++i) {
        SUNXI_VIDMM_BO_ENTRY *slot = &a->vidmm_table[(idx + i) & mask];
        if (slot->bo_handle == 0u || slot->bo_handle == e->bo_handle) {
            *slot = *e;
            ReleaseSRWLockExclusive(&a->vidmm_lock);
            return 1;
        }
    }
    ReleaseSRWLockExclusive(&a->vidmm_lock);
    return 0;
}

static int VidMmLookup(SUNXI_WDDM_ADAPTER *a, uint32_t boHandle, SUNXI_VIDMM_BO_ENTRY *out)
{
    if (!a || !a->vidmm_ready || !a->vidmm_table || !boHandle) return 0;
    const uint32_t mask = SUNXI_VIDMM_TABLE_CAP - 1u;
    const uint32_t idx = VidMmHome(boHandle);
    AcquireSRWLockShared(&a->vidmm_lock);
    for (uint32_t i = 0u; i < SUNXI_VIDMM_TABLE_CAP; ++i) {
        const SUNXI_VIDMM_BO_ENTRY *slot = &a->vidmm_table[(idx + i) & mask];
        if (slot->bo_handle == 0u) break;
        if (slot->bo_handle == boHandle) {
            if (out) *out = *slot;
            ReleaseSRWLockShared(&a->vidmm_lock);
            return 1;
        }
    }
    ReleaseSRWLockShared(&a->vidmm_lock);
    return 0;
}

static int VidMmRemove(SUNXI_WDDM_ADAPTER *a, uint32_t boHandle, SUNXI_VIDMM_BO_ENTRY *out)
{
    if (!a || !a->vidmm_ready || !a->vidmm_table || !boHandle) return 0;
    const uint32_t mask = SUNXI_VIDMM_TABLE_CAP - 1u;
    uint32_t hole = VidMmHome(boHandle), i;
    AcquireSRWLockExclusive(&a->vidmm_lock);
    for (i = 0u; i < SUNXI_VIDMM_TABLE_CAP; ++i, hole = (hole + 1u) & mask) {
        if (a->vidmm_table[hole].bo_handle == 0u || a->vidmm_table[hole].bo_handle == boHandle) break;
    }
    if (i == SUNXI_VIDMM_TABLE_CAP || a->vidmm_table[hole].bo_handle == 0u) {
        ReleaseSRWLockExclusive(&a->vidmm_lock);
        return 0;
    }
    if (out) *out = a->vidmm_table[hole];
    /*
     * Later entries of the same run move into the hole, so that a search still
     * may stop at the first empty place. An entry can move when its home is not
     * between the hole (excluded) and its place.
     */
    uint32_t next = hole;
    for (i = 1u; i < SUNXI_VIDMM_TABLE_CAP; ++i) {
        next = (next + 1u) & mask;
        const SUNXI_VIDMM_BO_ENTRY *e = &a->vidmm_table[next];
        if (e->bo_handle == 0u) break;
        if (((next - VidMmHome(e->bo_handle)) & mask) >= ((next - hole) & mask)) {
            a->vidmm_table[hole] = *e;
            hole = next;
        }
    }
    memset(&a->vidmm_table[hole], 0, sizeof(a->vidmm_table[hole]));
    ReleaseSRWLockExclusive(&a->vidmm_lock);
    return 1;
}

static int VidMmTryBoCreate(
    SUNXI_WDDM_ADAPTER *a,
    uint64_t sizeBytes,
    uint32_t flags,
    uint32_t *outHandle,
    uint64_t *outPhys)
{
    if (!a || !a->vidmm_ready) return 0;
    if (flags & (SUNXI_GPU_BO_FLAG_CONTIGUOUS | SUNXI_GPU_BO_FLAG_UNCACHED |
                 SUNXI_GPU_BO_FLAG_CPU_CACHED | SUNXI_GPU_BO_FLAG_VIDMM_TOKEN |
                 SUNXI_GPU_BO_FLAG_TFBC_16X4)) {
        return 0;
    }
    const uint64_t aligned = (sizeBytes + 4095ULL) & ~4095ULL;
    if (aligned < 4096ULL || aligned > (64ULL << 20)) return 0;

    const uint64_t seq = (uint64_t)(uint32_t)InterlockedIncrement(&g_vidmm_token_seq);
    const uint64_t pid = (uint64_t)(GetCurrentProcessId() & 0x3FFFFFFFu);
    const uint64_t token = 0x4000000000000000ULL | (pid << 32) | seq;

    SUNXI_KMT_ALLOC_PRIV priv;
    memset(&priv, 0, sizeof(priv));
    priv.magic = SUNXI_KMT_ALLOC_MAGIC;
    priv.flags = SUNXI_KMT_ALLOC_MESA_BO;
    priv.size_bytes = aligned;
    priv.share_token = token;

    SUNXI_D3DDDI_ALLOCATIONINFO2 ai;
    memset(&ai, 0, sizeof(ai));
    ai.pPrivateDriverData = &priv;
    ai.PrivateDriverDataSize = (uint32_t)sizeof(priv);

    SUNXI_D3DKMT_CREATEALLOCATION ca;
    memset(&ca, 0, sizeof(ca));
    ca.hDevice = a->hDevice;
    ca.NumAllocations = 1u;
    ca.pAllocationInfo2 = &ai;
    if (a->pCreateAllocation2(&ca) < 0 || !ai.hAllocation) {
        return 0;
    }

    SUNXI_VIDMM_BO_ENTRY ent;
    memset(&ent, 0, sizeof(ent));
    ent.hAlloc = ai.hAllocation;
    ent.size_bytes = aligned;

    SUNXI_D3DDDI_MAKERESIDENT mr;
    memset(&mr, 0, sizeof(mr));
    mr.hPagingQueue = a->hPagingQueue;
    mr.NumAllocations = 1u;
    mr.AllocationList = &ent.hAlloc;
    int32_t st = a->pMakeResident(&mr);
    if (st == 0x00000103 /* STATUS_PENDING */) {
        VidMmWaitPagingFence(a, mr.PagingFenceValue);
        st = 0;
    }
    if (st < 0) {
        SUNXI_D3DKMT_DESTROYALLOCATION2 da;
        memset(&da, 0, sizeof(da));
        da.hDevice = a->hDevice;
        da.phAllocationList = &ent.hAlloc;
        da.AllocationCount = 1u;
        (void)a->pDestroyAllocation2(&da);
        return 0;
    }

    SUNXI_D3DDDI_MAPGPUVIRTUALADDRESS mva;
    memset(&mva, 0, sizeof(mva));
    mva.hPagingQueue = a->hPagingQueue;
    mva.MinimumAddress = 0x0001000000ULL;
    mva.MaximumAddress = 0x00FFFFFFFFFULL;
    mva.hAllocation = ent.hAlloc;
    mva.OffsetInPages = 0ULL;
    mva.SizeInPages = aligned >> 12;
    mva.Protection = 1ULL; /* Write = 1 */
    st = a->pMapGpuVa(&mva);
    if (st == 0x00000103 /* STATUS_PENDING */) {
        VidMmWaitPagingFence(a, mva.PagingFenceValue);
        st = 0;
    }
    if (st < 0 || !mva.VirtualAddress) {
        VidMmReleaseEntry(a, &ent);
        return 0;
    }
    ent.gpu_va = mva.VirtualAddress;

    SUNXI_GPU_ESC_BO_CREATE r;
    memset(&r, 0, sizeof(r));
    r.size_bytes = aligned;
    r.flags = flags | SUNXI_GPU_BO_FLAG_VIDMM_TOKEN;
    r.phys_addr = token;
    st = SunxiWddmEscape(a, SunxiGpuEscBoCreate, &r, (uint32_t)sizeof(r));
    if (st != 0 || !r.bo_handle) {
        VidMmReleaseEntry(a, &ent);
        return 0;
    }

    ent.bo_handle = r.bo_handle;
    if (!VidMmInsert(a, &ent)) {
        SUNXI_GPU_ESC_BO_DESTROY dr;
        memset(&dr, 0, sizeof(dr));
        dr.bo_handle = r.bo_handle;
        (void)SunxiWddmEscape(a, SunxiGpuEscBoDestroy, &dr, (uint32_t)sizeof(dr));
        VidMmReleaseEntry(a, &ent);
        return 0;
    }

    if (outHandle) *outHandle = r.bo_handle;
    if (outPhys) *outPhys = r.phys_addr;
    return 1;
}

int32_t SunxiWddmEscape(
    SUNXI_WDDM_ADAPTER *adapter,
    uint32_t op,
    void *buf,
    uint32_t bufBytes)
{
    if (!adapter || !adapter->pEscape || !buf || bufBytes < sizeof(SUNXI_GPU_ESC_HEADER)) {
        return (int32_t)0xC000000Du; /* STATUS_INVALID_PARAMETER */
    }
    SUNXI_GPU_ESC_HEADER *hdr = (SUNXI_GPU_ESC_HEADER *)buf;
    hdr->magic = SUNXI_GPU_UAPI_MAGIC;
    hdr->version = SUNXI_GPU_UAPI_VERSION;
    hdr->op = op;
    hdr->status = 0u;
    hdr->payload_bytes = bufBytes - (uint32_t)sizeof(SUNXI_GPU_ESC_HEADER);
    hdr->reserved = 0u;

    SUNXI_D3DKMT_ESCAPE esc;
    memset(&esc, 0, sizeof(esc));
    esc.hAdapter = adapter->hAdapter;
    esc.Type = 0u; /* D3DKMT_ESCAPE_DRIVERPRIVATE */
    esc.pPrivateDriverData = buf;
    esc.PrivateDriverDataSize = bufBytes;

    int32_t st = adapter->pEscape(&esc);
    if (st < 0) return st;
    return (int32_t)hdr->status;
}

SUNXI_WDDM_ADAPTER *SunxiWddmOpenAdapter(SUNXI_GPU_ESC_DEV_QUERY *outQuery)
{
    HMODULE gdi = LoadLibraryA("gdi32.dll");
    if (!gdi) return NULL;

    PFN_D3DKMTEnumAdapters2 pEnum = (PFN_D3DKMTEnumAdapters2)GetProcAddress(gdi, "D3DKMTEnumAdapters2");
    PFN_D3DKMTCloseAdapter pClose = (PFN_D3DKMTCloseAdapter)GetProcAddress(gdi, "D3DKMTCloseAdapter");
    PFN_D3DKMTEscape pEsc = (PFN_D3DKMTEscape)GetProcAddress(gdi, "D3DKMTEscape");
    if (!pEnum || !pClose || !pEsc) {
        FreeLibrary(gdi);
        return NULL;
    }

    SUNXI_D3DKMT_ENUMADAPTERS2 ea;
    memset(&ea, 0, sizeof(ea));
    if (pEnum(&ea) < 0 || ea.NumAdapters == 0u) {
        FreeLibrary(gdi);
        return NULL;
    }

    SUNXI_D3DKMT_ADAPTERINFO *infos = (SUNXI_D3DKMT_ADAPTERINFO *)calloc(
        ea.NumAdapters, sizeof(SUNXI_D3DKMT_ADAPTERINFO));
    if (!infos) {
        FreeLibrary(gdi);
        return NULL;
    }
    ea.pAdapters = infos;
    if (pEnum(&ea) < 0) {
        free(infos);
        FreeLibrary(gdi);
        return NULL;
    }

    SUNXI_WDDM_ADAPTER *found = NULL;
    for (uint32_t i = 0u; i < ea.NumAdapters; ++i) {
        if (!found) {
            SUNXI_WDDM_ADAPTER cand;
            memset(&cand, 0, sizeof(cand));
            cand.gdi32 = gdi;
            cand.pEnumAdapters2 = pEnum;
            cand.pCloseAdapter = pClose;
            cand.pEscape = pEsc;
            cand.hAdapter = infos[i].hAdapter;
            cand.luid = infos[i].AdapterLuid;

            SUNXI_GPU_ESC_DEV_QUERY q;
            memset(&q, 0, sizeof(q));
            if (SunxiWddmDevQuery(&cand, &q) == 0 && q.feature_mask != 0u) {
                found = (SUNXI_WDDM_ADAPTER *)calloc(1u, sizeof(*found));
                if (found) {
                    *found = cand;
                    InitializeSRWLock(&found->vidsch_lock);
                    VidMmInit(found, &q);
                    found->vidsch_cap = (found->vidmm_ready && (q.hdr.reserved & SUNXI_GPU_DEV_CAP_VIDSCH)) ? 1 : 0;
                    if (q.hdr.reserved & SUNXI_GPU_DEV_CAP_FENCE_PAGE) {
                        SUNXI_GPU_ESC_FENCE_MAP fm;
                        memset(&fm, 0, sizeof(fm));
                        if (SunxiWddmEscape(found, SunxiGpuEscFenceMap, &fm, (uint32_t)sizeof(fm)) == 0 &&
                            fm.user_va != 0ULL && fm.map_bytes >= sizeof(SUNXI_GPU_USER_FENCE_PAGE)) {
                            const volatile SUNXI_GPU_USER_FENCE_PAGE *uf =
                                (const volatile SUNXI_GPU_USER_FENCE_PAGE *)(uintptr_t)fm.user_va;
                            if (uf->magic == SUNXI_GPU_USER_FENCE_MAGIC &&
                                uf->slot_count >= 64u && (uf->slot_count & (uf->slot_count - 1u)) == 0u) {
                                found->user_fence_page = uf;
                            } else {
                                UnmapViewOfFile((LPCVOID)(uintptr_t)fm.user_va);
                            }
                        }
                    }
                    if (outQuery) *outQuery = q;
                    continue;
                }
            }
        }
        SUNXI_D3DKMT_CLOSEADAPTER ca;
        ca.hAdapter = infos[i].hAdapter;
        pClose(&ca);
    }

    free(infos);
    if (!found) {
        FreeLibrary(gdi);
    }
    return found;
}

void SunxiWddmCloseAdapter(SUNXI_WDDM_ADAPTER *adapter)
{
    if (!adapter) return;
    VidSchShutdown(adapter);
    VidMmShutdown(adapter);
    if (adapter->user_fence_page) {
        UnmapViewOfFile((LPCVOID)adapter->user_fence_page);
        adapter->user_fence_page = NULL;
    }
    if (adapter->pCloseAdapter && adapter->hAdapter) {
        SUNXI_D3DKMT_CLOSEADAPTER ca;
        ca.hAdapter = adapter->hAdapter;
        adapter->pCloseAdapter(&ca);
    }
    if (adapter->gdi32) {
        FreeLibrary(adapter->gdi32);
    }
    free(adapter);
}

static void SleepMsImpl(uint32_t ms) { Sleep(ms); }
static uint64_t NowMsImpl(void) { return GetTickCount64(); }

#else
/* Host non-Windows stub for syntax/unit-test builds on Linux. */
struct SUNXI_WDDM_ADAPTER { int dummy; };
SUNXI_WDDM_ADAPTER *SunxiWddmOpenAdapter(SUNXI_GPU_ESC_DEV_QUERY *outQuery)
{
    (void)outQuery;
    return NULL;
}
void SunxiWddmCloseAdapter(SUNXI_WDDM_ADAPTER *adapter) { free(adapter); }
void SunxiWddmReleaseVidSch(SUNXI_WDDM_ADAPTER *adapter) { (void)adapter; }
int32_t SunxiWddmEscape(SUNXI_WDDM_ADAPTER *a, uint32_t op, void *buf, uint32_t bufBytes)
{
    (void)a; (void)op; (void)buf; (void)bufBytes;
    return (int32_t)0xC00000BBu; /* STATUS_NOT_SUPPORTED */
}
static void SleepMsImpl(uint32_t ms) { (void)ms; }
static uint64_t NowMsImpl(void) { static uint64_t now; return now += 2u; }
#endif

int32_t SunxiWddmDevQuery(SUNXI_WDDM_ADAPTER *a, SUNXI_GPU_ESC_DEV_QUERY *out)
{
    if (!out) return (int32_t)0xC000000Du;
    memset(out, 0, sizeof(*out));
    return SunxiWddmEscape(a, SunxiGpuEscDevQuery, out, (uint32_t)sizeof(*out));
}

int32_t SunxiWddmNopPing(SUNXI_WDDM_ADAPTER *a, SUNXI_GPU_ESC_NOP_PING *out)
{
    if (!out) return (int32_t)0xC000000Du;
    memset(out, 0, sizeof(*out));
    return SunxiWddmEscape(a, SunxiGpuEscNopPing, out, (uint32_t)sizeof(*out));
}

int32_t SunxiWddmDisplayPlanesQuery(SUNXI_WDDM_ADAPTER *a, uint32_t sourceId, SUNXI_GPU_ESC_DISPLAY_PLANES_QUERY *out)
{
    if (!out) return (int32_t)0xC000000Du;
    memset(out, 0, sizeof(*out));
    out->source_id = sourceId;
    return SunxiWddmEscape(a, SunxiGpuEscDisplayPlanesQuery, out, (uint32_t)sizeof(*out));
}

int32_t SunxiWddmBoCreate(SUNXI_WDDM_ADAPTER *a, uint64_t sizeBytes, uint32_t flags, uint32_t *outHandle, uint64_t *outPhys)
{
#ifdef _WIN32
    if (!(flags & SUNXI_WDDM_BO_DRIVER_PAGES) &&
        VidMmTryBoCreate(a, sizeBytes, flags, outHandle, outPhys)) {
        return 0;
    }
#endif
    SUNXI_GPU_ESC_BO_CREATE r;
    memset(&r, 0, sizeof(r));
    r.size_bytes = sizeBytes;
    r.flags = flags & ~SUNXI_WDDM_BO_DRIVER_PAGES;
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscBoCreate, &r, (uint32_t)sizeof(r));
    if (s == 0) {
        if (outHandle) *outHandle = r.bo_handle;
        if (outPhys) *outPhys = r.phys_addr;
    }
    return s;
}

int32_t SunxiWddmBoExport(SUNXI_WDDM_ADAPTER *a, uint32_t handle, uint64_t shareToken)
{
    SUNXI_GPU_ESC_BO_EXPORT r;
    memset(&r, 0, sizeof(r));
    r.share_token = shareToken;
    r.bo_handle = handle;
    return SunxiWddmEscape(a, SunxiGpuEscBoExport, &r, (uint32_t)sizeof(r));
}

int32_t SunxiWddmBoImport(SUNXI_WDDM_ADAPTER *a, uint64_t shareToken, uint32_t *outHandle,
                          uint64_t *outSize, uint32_t *outFlags)
{
    SUNXI_GPU_ESC_BO_IMPORT r;
    memset(&r, 0, sizeof(r));
    r.share_token = shareToken;
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscBoImport, &r, (uint32_t)sizeof(r));
    if (s == 0) {
        if (outHandle) *outHandle = r.bo_handle;
        if (outSize) *outSize = r.size_bytes;
        if (outFlags) *outFlags = r.flags;
    }
    return s;
}

int32_t SunxiWddmBoDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t handle)
{
    SUNXI_GPU_ESC_BO_DESTROY r;
    memset(&r, 0, sizeof(r));
    r.bo_handle = handle;
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscBoDestroy, &r, (uint32_t)sizeof(r));
#ifdef _WIN32
    SUNXI_VIDMM_BO_ENTRY ent;
    if (VidMmRemove(a, handle, &ent)) {
        VidMmReleaseEntry(a, &ent);
    }
#endif
    return s;
}

int32_t SunxiWddmBoCpuMap(SUNXI_WDDM_ADAPTER *a, uint32_t handle, void **outPtr)
{
    if (!outPtr) return (int32_t)0xC000000Du;
#ifdef _WIN32
    SUNXI_VIDMM_BO_ENTRY ent;
    if (VidMmLookup(a, handle, &ent)) {
        SUNXI_D3DKMT_LOCK2 lk;
        memset(&lk, 0, sizeof(lk));
        lk.hDevice = a->hDevice;
        lk.hAllocation = ent.hAlloc;
        int32_t ls = a->pLock2(&lk);
        if (ls == 0 && lk.pData) {
            *outPtr = lk.pData;
            return 0;
        }
        return ls < 0 ? ls : (int32_t)0xC000009Au;
    }
#endif
    SUNXI_GPU_ESC_BO_CPU_MAP r;
    memset(&r, 0, sizeof(r));
    r.bo_handle = handle;
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscBoCpuMap, &r, (uint32_t)sizeof(r));
    if (s == 0) *outPtr = (void *)(uintptr_t)r.user_va;
    return s;
}

int32_t SunxiWddmBoCpuUnmap(SUNXI_WDDM_ADAPTER *a, uint32_t handle)
{
#ifdef _WIN32
    SUNXI_VIDMM_BO_ENTRY ent;
    if (VidMmLookup(a, handle, &ent)) {
        SUNXI_D3DKMT_UNLOCK2 ulk;
        memset(&ulk, 0, sizeof(ulk));
        ulk.hDevice = a->hDevice;
        ulk.hAllocation = ent.hAlloc;
        return a->pUnlock2(&ulk);
    }
#endif
    SUNXI_GPU_ESC_BO_DESTROY r;
    memset(&r, 0, sizeof(r));
    r.bo_handle = handle;
    return SunxiWddmEscape(a, SunxiGpuEscBoCpuUnmap, &r, (uint32_t)sizeof(r));
}

int32_t SunxiWddmBoSync(SUNXI_WDDM_ADAPTER *a, uint32_t handle, uint64_t offset, uint64_t size)
{
    SUNXI_GPU_ESC_BO_SYNC r;
    memset(&r, 0, sizeof(r));
    r.bo_handle = handle;
    r.offset = offset;
    r.size = size;
    return SunxiWddmEscape(a, SunxiGpuEscBoSync, &r, (uint32_t)sizeof(r));
}

int32_t SunxiWddmOrphanRelease(SUNXI_WDDM_ADAPTER *a, uint32_t generation, uint64_t userVa,
                               uint32_t *outCurrent, uint64_t *outReleased)
{
    SUNXI_GPU_ESC_ORPHAN_RELEASE r;
    memset(&r, 0, sizeof(r));
    r.generation = userVa ? 0u : generation;
    r.user_va = userVa;
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscOrphanRelease, &r, (uint32_t)sizeof(r));
    if (outCurrent) *outCurrent = s == 0 ? r.current_generation : 0u;
    if (outReleased) *outReleased = s == 0 ? r.released_bytes : 0u;
    return s;
}

int32_t SunxiWddmScanoutBindEx(SUNXI_WDDM_ADAPTER *a, uint64_t key, uint32_t handle,
                               uint32_t width, uint32_t height, uint32_t pitch, uint32_t flags,
                               uint32_t *outOnScreen)
{
    SUNXI_GPU_ESC_SCANOUT_BIND r;
    memset(&r, 0, sizeof(r));
    r.key = key;
    r.bo_handle = handle;
    r.width = width;
    r.height = height;
    r.pitch = pitch;
    r.flags = flags;
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscScanoutBind, &r, (uint32_t)sizeof(r));
    if (outOnScreen) *outOnScreen = s == 0 ? r.on_screen : 0u;
    return s;
}

int32_t SunxiWddmScanoutBind(SUNXI_WDDM_ADAPTER *a, uint64_t key, uint32_t handle,
                             uint32_t width, uint32_t height, uint32_t pitch, uint32_t *outOnScreen)
{
    return SunxiWddmScanoutBindEx(a, key, handle, width, height, pitch, 0u, outOnScreen);
}

int32_t SunxiWddmVmCreate(SUNXI_WDDM_ADAPTER *a, uint32_t *outHandle, uint64_t *outPcPhys)
{
    SUNXI_GPU_ESC_VM_CREATE r;
    memset(&r, 0, sizeof(r));
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscVmCreate, &r, (uint32_t)sizeof(r));
    if (s == 0) {
        if (outHandle) *outHandle = r.vm_handle;
        if (outPcPhys) *outPcPhys = r.pc_phys_addr;
    }
    return s;
}

int32_t SunxiWddmVmDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t handle)
{
    SUNXI_GPU_ESC_VM_DESTROY r;
    memset(&r, 0, sizeof(r));
    r.vm_handle = handle;
    return SunxiWddmEscape(a, SunxiGpuEscVmDestroy, &r, (uint32_t)sizeof(r));
}

int32_t SunxiWddmVmMap(
    SUNXI_WDDM_ADAPTER *a,
    uint32_t vmHandle,
    uint32_t boHandle,
    uint64_t gpuVa,
    uint64_t boOffset,
    uint64_t sizeBytes,
    uint32_t mmuFlags)
{
    SUNXI_GPU_ESC_VM_MAP r;
    memset(&r, 0, sizeof(r));
    r.vm_handle = vmHandle;
    r.bo_handle = boHandle;
    r.gpu_va = gpuVa;
    r.bo_offset = boOffset;
    r.size_bytes = sizeBytes;
    r.mmu_flags = mmuFlags;
    return SunxiWddmEscape(a, SunxiGpuEscVmMap, &r, (uint32_t)sizeof(r));
}

int32_t SunxiWddmVmUnmap(
    SUNXI_WDDM_ADAPTER *a,
    uint32_t vmHandle,
    uint64_t gpuVa,
    uint64_t sizeBytes)
{
    SUNXI_GPU_ESC_VM_MAP r;
    memset(&r, 0, sizeof(r));
    r.vm_handle = vmHandle;
    r.gpu_va = gpuVa;
    r.size_bytes = sizeBytes;
    return SunxiWddmEscape(a, SunxiGpuEscVmUnmap, &r, (uint32_t)sizeof(r));
}

int32_t SunxiWddmFreeListCreate(SUNXI_WDDM_ADAPTER *a, SUNXI_GPU_ESC_FREELIST_CREATE *req)
{
    if (!req) return (int32_t)0xC000000Du;
    return SunxiWddmEscape(a, SunxiGpuEscFreeListCreate, req, (uint32_t)sizeof(*req));
}

int32_t SunxiWddmFreeListDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t flHandle)
{
    SUNXI_GPU_ESC_FREELIST_DESTROY r;
    memset(&r, 0, sizeof(r));
    r.freelist_handle = flHandle;
    return SunxiWddmEscape(a, SunxiGpuEscFreeListDestroy, &r, (uint32_t)sizeof(r));
}

int32_t SunxiWddmHwrtCreate(SUNXI_WDDM_ADAPTER *a, SUNXI_GPU_ESC_HWRT_CREATE *req)
{
    if (!req) return (int32_t)0xC000000Du;
    return SunxiWddmEscape(a, SunxiGpuEscHwrtCreate, req, (uint32_t)sizeof(*req));
}

int32_t SunxiWddmHwrtDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t hwrtHandle)
{
    SUNXI_GPU_ESC_HWRT_DESTROY r;
    memset(&r, 0, sizeof(r));
    r.hwrt_handle = hwrtHandle;
    return SunxiWddmEscape(a, SunxiGpuEscHwrtDestroy, &r, (uint32_t)sizeof(r));
}

int32_t SunxiWddmCtxCreateEx(
    SUNXI_WDDM_ADAPTER *a,
    uint32_t vmHandle,
    uint32_t ctxType,
    uint32_t priority,
    uint64_t callstackAddr,
    const void *staticState,
    uint32_t staticStateBytes,
    uint32_t *outHandle)
{
    SUNXI_GPU_ESC_CTX_CREATE_EX r;
    memset(&r, 0, sizeof(r));
    r.base.vm_handle = vmHandle;
    r.base.ctx_type = ctxType;
    r.base.priority = priority;
    r.callstack_addr = callstackAddr;
    if (staticState && staticStateBytes > 0u && staticStateBytes <= sizeof(r.static_state)) {
        memcpy(r.static_state, staticState, staticStateBytes);
        r.static_state_bytes = staticStateBytes;
    }
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscCtxCreate, &r, (uint32_t)sizeof(r));
    if (s == 0 && outHandle) *outHandle = r.base.ctx_handle;
    return s;
}

int32_t SunxiWddmCtxCreate(
    SUNXI_WDDM_ADAPTER *a,
    uint32_t vmHandle,
    uint32_t ctxType,
    uint32_t priority,
    uint32_t *outHandle)
{
    return SunxiWddmCtxCreateEx(a, vmHandle, ctxType, priority, 0ull, NULL, 0u, outHandle);
}

int32_t SunxiWddmCtxDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t ctxHandle)
{
    SUNXI_GPU_ESC_CTX_DESTROY r;
    memset(&r, 0, sizeof(r));
    r.ctx_handle = ctxHandle;
    return SunxiWddmEscape(a, SunxiGpuEscCtxDestroy, &r, (uint32_t)sizeof(r));
}

int32_t SunxiWddmMmuFlush(SUNXI_WDDM_ADAPTER *a, uint32_t cacheFlags)
{
    SUNXI_GPU_ESC_MMU_FLUSH r;
    memset(&r, 0, sizeof(r));
    r.cache_flags = cacheFlags;
    return SunxiWddmEscape(a, SunxiGpuEscMmuFlush, &r, (uint32_t)sizeof(r));
}

int32_t SunxiWddmSubmitEx(
    SUNXI_WDDM_ADAPTER *a,
    const SUNXI_GPU_ESC_SUBMIT *req,
    const void *cmdPayload,
    const void *fragPayload,
    uint64_t *outSignalFence,
    uint64_t *outCompleted)
{
    if (!req) return (int32_t)0xC000000Du;
#ifdef _WIN32
    int32_t vsStatus = 0;
    if (VidSchTrySubmit(a, req, NULL, cmdPayload, fragPayload, outSignalFence, outCompleted, &vsStatus)) {
        return vsStatus;
    }
    SUNXI_GPU_ESC_SUBMIT localReq = *req;
    localReq.flags &= ~SUNXI_GPU_SUBMIT_FLAG_RAW_KMD_FENCE;
    if (VidSchIsTaggedFence(localReq.wait_fence)) {
        uint64_t done = 0ULL;
        (void)SunxiWddmFenceWait(a, localReq.wait_fence, 5000u, &done);
        localReq.wait_fence = 0ULL;
    }
    req = &localReq;
#endif
    /* BATCH: frag_bytes is the size of each command in cmd_bytes, no fragment payload. */
    const bool batch = (req->flags & SUNXI_GPU_SUBMIT_FLAG_BATCH) != 0u;
    if (req->cmd_bytes > (batch ? SUNXI_GPU_SUBMIT_BATCH_MAX_BYTES : 4096u) || req->frag_bytes > 4096u)
        return (int32_t)0xC000000Du;
    const uint32_t total = (uint32_t)sizeof(SUNXI_GPU_ESC_SUBMIT) + req->cmd_bytes + (batch ? 0u : req->frag_bytes);
    uint8_t stackBuf[2048];
    uint8_t *buf = total <= sizeof(stackBuf) ? stackBuf : (uint8_t *)malloc(total);
    if (!buf) return (int32_t)0xC000009Au;

    memcpy(buf, req, sizeof(*req));
    if (req->cmd_bytes > 0u) {
        if (cmdPayload) memcpy(buf + sizeof(*req), cmdPayload, req->cmd_bytes);
        else memset(buf + sizeof(*req), 0, req->cmd_bytes);
    }
    if (!batch && req->frag_bytes > 0u) {
        if (fragPayload) memcpy(buf + sizeof(*req) + req->cmd_bytes, fragPayload, req->frag_bytes);
        else memset(buf + sizeof(*req) + req->cmd_bytes, 0, req->frag_bytes);
    }

    int32_t s = SunxiWddmEscape(a, SunxiGpuEscSubmit, buf, total);
    if (s == 0) {
        const SUNXI_GPU_ESC_SUBMIT *out = (const SUNXI_GPU_ESC_SUBMIT *)buf;
        if (outSignalFence) *outSignalFence = out->signal_fence;
        if (outCompleted) *outCompleted = out->wait_fence;
    }
    if (buf != stackBuf) free(buf);
    return s;
}

int32_t SunxiWddmSubmit(
    SUNXI_WDDM_ADAPTER *a,
    const SUNXI_GPU_ESC_SUBMIT *req,
    const void *cmdPayload,
    const void *fragPayload,
    uint64_t *outSignalFence)
{
    return SunxiWddmSubmitEx(a, req, cmdPayload, fragPayload, outSignalFence, NULL);
}

int32_t SunxiWddmSubmitWaitListEx(
    SUNXI_WDDM_ADAPTER *a,
    const SUNXI_GPU_ESC_SUBMIT *req,
    const SUNXI_GPU_ESC_WAIT_LIST *waits,
    const void *cmdPayload,
    const void *fragPayload,
    uint64_t *outSignalFence,
    uint64_t *outCompleted)
{
    if (!req || !waits || waits->count > SUNXI_GPU_SUBMIT_MAX_WAITS) return (int32_t)0xC000000Du;
#ifdef _WIN32
    int32_t vsStatus = 0;
    if (VidSchTrySubmit(a, req, waits, cmdPayload, fragPayload, outSignalFence, outCompleted, &vsStatus)) {
        return vsStatus;
    }
    SUNXI_GPU_ESC_SUBMIT localReq = *req;
    SUNXI_GPU_ESC_WAIT_LIST localWaits;
    memset(&localWaits, 0, sizeof(localWaits));
    localReq.flags &= ~SUNXI_GPU_SUBMIT_FLAG_RAW_KMD_FENCE;
    if (VidSchIsTaggedFence(localReq.wait_fence)) {
        uint64_t done = 0ULL;
        (void)SunxiWddmFenceWait(a, localReq.wait_fence, 5000u, &done);
        localReq.wait_fence = 0ULL;
    }
    for (uint32_t i = 0u; i < waits->count; ++i) {
        if (VidSchIsTaggedFence(waits->fences[i])) {
            uint64_t done = 0ULL;
            (void)SunxiWddmFenceWait(a, waits->fences[i], 5000u, &done);
        } else if (waits->fences[i]) {
            localWaits.fences[localWaits.count++] = waits->fences[i];
        }
    }
    req = &localReq;
    waits = &localWaits;
    if (waits->count == 0u) {
        localReq.flags = (localReq.flags & ~SUNXI_GPU_SUBMIT_FLAG_WAIT_LIST) | SUNXI_GPU_SUBMIT_FLAG_RAW_KMD_FENCE;
        return SunxiWddmSubmitEx(a, &localReq, cmdPayload, fragPayload, outSignalFence, outCompleted);
    }
#endif
    const bool batch = (req->flags & SUNXI_GPU_SUBMIT_FLAG_BATCH) != 0u;
    if (req->cmd_bytes > (batch ? SUNXI_GPU_SUBMIT_BATCH_MAX_BYTES : 4096u) || req->frag_bytes > 4096u)
        return (int32_t)0xC000000Du;
    const uint32_t head = (uint32_t)(sizeof(SUNXI_GPU_ESC_SUBMIT) + sizeof(SUNXI_GPU_ESC_WAIT_LIST));
    const uint32_t total = head + req->cmd_bytes + (batch ? 0u : req->frag_bytes);
    uint8_t stackBuf[2048];
    uint8_t *buf = total <= sizeof(stackBuf) ? stackBuf : (uint8_t *)malloc(total);
    if (!buf) return (int32_t)0xC000009Au;

    memcpy(buf, req, sizeof(*req));
    ((SUNXI_GPU_ESC_SUBMIT *)buf)->flags |= SUNXI_GPU_SUBMIT_FLAG_WAIT_LIST;
    memcpy(buf + sizeof(*req), waits, sizeof(*waits));
    if (req->cmd_bytes > 0u) {
        if (cmdPayload) memcpy(buf + head, cmdPayload, req->cmd_bytes);
        else memset(buf + head, 0, req->cmd_bytes);
    }
    if (!batch && req->frag_bytes > 0u) {
        if (fragPayload) memcpy(buf + head + req->cmd_bytes, fragPayload, req->frag_bytes);
        else memset(buf + head + req->cmd_bytes, 0, req->frag_bytes);
    }

    int32_t s = SunxiWddmEscape(a, SunxiGpuEscSubmit, buf, total);
    if (s == 0) {
        const SUNXI_GPU_ESC_SUBMIT *out = (const SUNXI_GPU_ESC_SUBMIT *)buf;
        if (outSignalFence) *outSignalFence = out->signal_fence;
        if (outCompleted) *outCompleted = out->wait_fence;
    }
    if (buf != stackBuf) free(buf);
    return s;
}

int32_t SunxiWddmSubmitWaitList(
    SUNXI_WDDM_ADAPTER *a,
    const SUNXI_GPU_ESC_SUBMIT *req,
    const SUNXI_GPU_ESC_WAIT_LIST *waits,
    const void *cmdPayload,
    const void *fragPayload,
    uint64_t *outSignalFence)
{
    return SunxiWddmSubmitWaitListEx(a, req, waits, cmdPayload, fragPayload, outSignalFence, NULL);
}

#ifdef _WIN32
static inline int UserFenceCheck(
    SUNXI_WDDM_ADAPTER *a,
    uint64_t fenceSeq,
    uint64_t *outCompleted)
{
    const volatile SUNXI_GPU_USER_FENCE_PAGE *uf = a ? a->user_fence_page : NULL;
    if (!uf) return 0;
    const uint64_t cur = __atomic_load_n(&uf->completed_seq, __ATOMIC_ACQUIRE);
    if (outCompleted) *outCompleted = cur;
    if (fenceSeq == 0ULL || fenceSeq <= cur) return 1;
    const uint32_t mask = uf->slot_count - 1u;
    const uint64_t slotSeq = __atomic_load_n(&uf->signaled_seq[fenceSeq & mask], __ATOMIC_ACQUIRE);
    return (slotSeq == fenceSeq) ? 1 : 0;
}
#endif

int32_t SunxiWddmFenceQuery(
    SUNXI_WDDM_ADAPTER *a,
    uint64_t fenceSeq,
    uint64_t *outCompleted,
    bool *outSignaled)
{
#ifdef _WIN32
    if (VidSchIsTaggedFence(fenceSeq)) {
        bool sig = true;
        (void)VidSchFenceQueryLocal(a, fenceSeq, &sig);
        if (outCompleted) *outCompleted = 0ULL;
        if (outSignaled) *outSignaled = sig;
        return 0;
    }
    uint64_t ufDone = 0ULL;
    if (UserFenceCheck(a, fenceSeq, &ufDone)) {
        if (outCompleted) *outCompleted = ufDone;
        if (outSignaled) *outSignaled = true;
        return 0;
    }
#endif
    SUNXI_GPU_ESC_FENCE_QUERY r;
    memset(&r, 0, sizeof(r));
    r.fence_seq = fenceSeq;
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscFenceQuery, &r, (uint32_t)sizeof(r));
    if (s == 0) {
        if (outCompleted) *outCompleted = r.completed_seq;
        if (outSignaled) *outSignaled = (r.signaled != 0u);
    }
    return s;
}

/* Not zero once the kernel driver refused FENCE_WAIT (it is older than 1.0.0.140). */
static volatile long g_noFenceWait;

int32_t SunxiWddmFenceWaitOnce(
    SUNXI_WDDM_ADAPTER *a,
    uint64_t fenceSeq,
    uint32_t timeoutMs,
    uint64_t *outCompleted,
    bool *outSignaled)
{
#ifdef _WIN32
    if (VidSchIsTaggedFence(fenceSeq)) {
        if (outCompleted) *outCompleted = 0ULL;
        return VidSchFenceWaitOnceLocal(a, fenceSeq, timeoutMs, outSignaled);
    }
    if (a && a->user_fence_page) {
        uint64_t ufDone = 0ULL;
        if (UserFenceCheck(a, fenceSeq, &ufDone)) {
            if (outCompleted) *outCompleted = ufDone;
            if (outSignaled) *outSignaled = true;
            return 0;
        }
    }
#endif
    if (!g_noFenceWait) {
        SUNXI_GPU_ESC_FENCE_WAIT r;
        memset(&r, 0, sizeof(r));
        r.fence_seq = fenceSeq;
        r.timeout_ms = timeoutMs;
        int32_t s = SunxiWddmEscape(a, SunxiGpuEscFenceWait, &r, (uint32_t)sizeof(r));
        if (s == 0) {
            if (outCompleted) *outCompleted = r.completed_seq;
            if (outSignaled) *outSignaled = (r.signaled != 0u);
            return 0;
        }
        if (s != (int32_t)0xC00000BBu) return s; /* not STATUS_NOT_SUPPORTED */
        g_noFenceWait = 1;
    }

    /* Older kernel driver: look, and sleep a little if there is time to. */
    bool signaled = false;
    int32_t s = SunxiWddmFenceQuery(a, fenceSeq, outCompleted, &signaled);
    if (s < 0) return s;
    if (outSignaled) *outSignaled = signaled;
    if (!signaled && timeoutMs != 0u) SleepMsImpl(timeoutMs < 2u ? timeoutMs : 2u);
    return 0;
}

int32_t SunxiWddmFenceWait(
    SUNXI_WDDM_ADAPTER *a,
    uint64_t fenceSeq,
    uint32_t timeoutMs,
    uint64_t *outCompleted)
{
    const uint64_t start = NowMsImpl();
    uint64_t done = 0ULL;
    bool signaled = false;
    while (true) {
        const uint64_t elapsed = NowMsImpl() - start;
        const uint32_t left = elapsed >= timeoutMs ? 0u : (uint32_t)(timeoutMs - elapsed);
        /* With no time left this is a last look. */
        int32_t s = SunxiWddmFenceWaitOnce(
            a, fenceSeq, left < SUNXI_GPU_FENCE_WAIT_MAX_MS ? left : SUNXI_GPU_FENCE_WAIT_MAX_MS,
            &done, &signaled);
        if (s < 0) return s;
        if (signaled) {
            if (outCompleted) *outCompleted = done;
            return 0;
        }
        if (left == 0u) {
            if (outCompleted) *outCompleted = done;
            return (int32_t)0xC00000B5u; /* STATUS_IO_TIMEOUT */
        }
    }
}

#ifdef _WIN32
/*
 * The share token of a WDDM shared resource (a D3D11 texture created by our
 * own D3D UMD with D3D11_RESOURCE_MISC_SHARED), from its KMT global share
 * handle: the allocation's private driver data (SUNXI_WDDM_ALLOC_PRIV) is
 * read with D3DKMTOpenResource on a D3DKMT device of this adapter, then the
 * opened resource is closed again. Used by the Win32 WSI's D3D11 presenter
 * (the Vulkan image is blitted into that texture's BO, imported by token).
 */
typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    SUNXI_D3DKMT_HANDLE hGlobalShare;
    void *pPrivateRuntimeData;
    uint32_t PrivateRuntimeDataSize;
    uint32_t TotalPrivateDriverDataSize;
    uint32_t ResourcePrivateDriverDataSize;
    uint32_t NumAllocations;
} SUNXI_D3DKMT_QUERYRESOURCEINFO;
typedef struct {
    SUNXI_D3DKMT_HANDLE hAllocation;
    const void *pPrivateDriverData;
    uint32_t PrivateDriverDataSize;
} SUNXI_D3DDDI_OPENALLOCATIONINFO;
typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    SUNXI_D3DKMT_HANDLE hGlobalShare;
    uint32_t NumAllocations;
    SUNXI_D3DDDI_OPENALLOCATIONINFO *pOpenAllocationInfo;
    void *pPrivateRuntimeData;
    uint32_t PrivateRuntimeDataSize;
    void *pResourcePrivateDriverData;
    uint32_t ResourcePrivateDriverDataSize;
    void *pTotalPrivateDriverDataBuffer;
    uint32_t TotalPrivateDriverDataBufferSize;
    SUNXI_D3DKMT_HANDLE hResource;
} SUNXI_D3DKMT_OPENRESOURCE;
typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    SUNXI_D3DKMT_HANDLE hResource;
    const SUNXI_D3DKMT_HANDLE *phAllocationList;
    uint32_t AllocationCount;
} SUNXI_D3DKMT_DESTROYALLOCATION;
typedef int32_t (WINAPI *PFN_D3DKMTQueryResourceInfo)(SUNXI_D3DKMT_QUERYRESOURCEINFO *);
typedef int32_t (WINAPI *PFN_D3DKMTOpenResource)(SUNXI_D3DKMT_OPENRESOURCE *);
typedef int32_t (WINAPI *PFN_D3DKMTDestroyAllocation)(const SUNXI_D3DKMT_DESTROYALLOCATION *);

static SUNXI_D3DKMT_HANDLE g_kmtDevice;   /* one per process, never destroyed */
static SRWLOCK g_kmtLock = SRWLOCK_INIT;

int32_t SunxiWddmSharedToken(SUNXI_WDDM_ADAPTER *a, uint32_t globalShare, SUNXI_WDDM_SHARED_INFO *out)
{
    if (!a || !a->gdi32 || !globalShare || !out) return (int32_t)0xC000000Du;
    memset(out, 0, sizeof(*out));
    PFN_D3DKMTCreateDevice pCreate = (PFN_D3DKMTCreateDevice)GetProcAddress(a->gdi32, "D3DKMTCreateDevice");
    PFN_D3DKMTQueryResourceInfo pQuery = (PFN_D3DKMTQueryResourceInfo)GetProcAddress(a->gdi32, "D3DKMTQueryResourceInfo");
    PFN_D3DKMTOpenResource pOpen = (PFN_D3DKMTOpenResource)GetProcAddress(a->gdi32, "D3DKMTOpenResource");
    PFN_D3DKMTDestroyAllocation pDestroy = (PFN_D3DKMTDestroyAllocation)GetProcAddress(a->gdi32, "D3DKMTDestroyAllocation");
    if (!pCreate || !pQuery || !pOpen || !pDestroy) return (int32_t)0xC00000BBu; /* STATUS_NOT_SUPPORTED */

    AcquireSRWLockExclusive(&g_kmtLock);
    if (!g_kmtDevice) {
        SUNXI_D3DKMT_CREATEDEVICE cd;
        memset(&cd, 0, sizeof(cd));
        cd.hAdapter = a->hAdapter;
        if (pCreate(&cd) >= 0) g_kmtDevice = cd.hDevice;
    }
    const SUNXI_D3DKMT_HANDLE dev = g_kmtDevice;
    ReleaseSRWLockExclusive(&g_kmtLock);
    if (!dev) return (int32_t)0xC0000001u;

    SUNXI_D3DKMT_QUERYRESOURCEINFO q;
    memset(&q, 0, sizeof(q));
    q.hDevice = dev;
    q.hGlobalShare = globalShare;
    int32_t st = pQuery(&q);
    if (st < 0) return st;
    if (q.NumAllocations != 1u || q.TotalPrivateDriverDataSize < sizeof(out->priv))
        return (int32_t)0xC00000BBu;

    void *runtime = calloc(1, q.PrivateRuntimeDataSize ? q.PrivateRuntimeDataSize : 1u);
    void *resPriv = calloc(1, q.ResourcePrivateDriverDataSize ? q.ResourcePrivateDriverDataSize : 1u);
    void *total = calloc(1, q.TotalPrivateDriverDataSize);
    void *allocPriv = calloc(1, q.TotalPrivateDriverDataSize);
    if (!runtime || !resPriv || !total || !allocPriv) {
        free(runtime); free(resPriv); free(total); free(allocPriv);
        return (int32_t)0xC0000017u; /* STATUS_NO_MEMORY */
    }
    SUNXI_D3DDDI_OPENALLOCATIONINFO oa;
    memset(&oa, 0, sizeof(oa));
    oa.pPrivateDriverData = allocPriv;
    oa.PrivateDriverDataSize = q.TotalPrivateDriverDataSize;
    SUNXI_D3DKMT_OPENRESOURCE o;
    memset(&o, 0, sizeof(o));
    o.hDevice = dev;
    o.hGlobalShare = globalShare;
    o.NumAllocations = 1u;
    o.pOpenAllocationInfo = &oa;
    o.pPrivateRuntimeData = runtime;
    o.PrivateRuntimeDataSize = q.PrivateRuntimeDataSize;
    o.pResourcePrivateDriverData = resPriv;
    o.ResourcePrivateDriverDataSize = q.ResourcePrivateDriverDataSize;
    o.pTotalPrivateDriverDataBuffer = total;
    o.TotalPrivateDriverDataBufferSize = q.TotalPrivateDriverDataSize;
    st = pOpen(&o);
    if (st >= 0) {
        /* The allocation's private data comes back through the open-allocation entry. */
        const uint8_t *p = (const uint8_t *)(oa.pPrivateDriverData ? oa.pPrivateDriverData : total);
        memcpy(out->priv, p, sizeof(out->priv));
        SUNXI_D3DKMT_DESTROYALLOCATION d;
        memset(&d, 0, sizeof(d));
        d.hDevice = dev;
        d.hResource = o.hResource;
        (void)pDestroy(&d);
    }
    free(runtime); free(resPriv); free(total); free(allocPriv);
    return st;
}

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    HANDLE hNtHandle;
    void *pPrivateRuntimeData;
    uint32_t PrivateRuntimeDataSize;
    uint32_t TotalPrivateDriverDataSize;
    uint32_t ResourcePrivateDriverDataSize;
    uint32_t NumAllocations;
} SUNXI_D3DKMT_QUERYRESOURCEINFOFROMNTHANDLE;

typedef struct {
    SUNXI_D3DKMT_HANDLE hAllocation;
    const void *pPrivateDriverData;
    uint32_t PrivateDriverDataSize;
    uint64_t GpuVirtualAddress;
    uintptr_t Reserved[6];
} SUNXI_D3DDDI_OPENALLOCATIONINFO2;

typedef struct {
    SUNXI_D3DKMT_HANDLE hDevice;
    HANDLE hNtHandle;
    uint32_t NumAllocations;
    SUNXI_D3DDDI_OPENALLOCATIONINFO2 *pOpenAllocationInfo2;
    uint32_t PrivateRuntimeDataSize;
    void *pPrivateRuntimeData;
    uint32_t ResourcePrivateDriverDataSize;
    void *pResourcePrivateDriverData;
    uint32_t TotalPrivateDriverDataBufferSize;
    void *pTotalPrivateDriverDataBuffer;
    SUNXI_D3DKMT_HANDLE hResource;
    SUNXI_D3DKMT_HANDLE hKeyedMutex;
    void *pKeyedMutexPrivateRuntimeData;
    uint32_t KeyedMutexPrivateRuntimeDataSize;
    SUNXI_D3DKMT_HANDLE hSyncObject;
} SUNXI_D3DKMT_OPENRESOURCEFROMNTHANDLE;

typedef struct {
    uint16_t Length;
    uint16_t MaximumLength;
    wchar_t *Buffer;
} SUNXI_UNICODE_STRING;

typedef struct {
    uint32_t Length;
    HANDLE RootDirectory;
    SUNXI_UNICODE_STRING *ObjectName;
    uint32_t Attributes;
    void *SecurityDescriptor;
    void *SecurityQualityOfService;
} SUNXI_OBJECT_ATTRIBUTES;

typedef int32_t (WINAPI *PFN_D3DKMTCreateAllocation2Local)(SUNXI_D3DKMT_CREATEALLOCATION *);
typedef int32_t (WINAPI *PFN_D3DKMTShareObjects)(uint32_t, const SUNXI_D3DKMT_HANDLE *,
                                                 const SUNXI_OBJECT_ATTRIBUTES *, uint32_t, HANDLE *);
typedef int32_t (WINAPI *PFN_D3DKMTQueryResourceInfoFromNtHandle)(SUNXI_D3DKMT_QUERYRESOURCEINFOFROMNTHANDLE *);
typedef int32_t (WINAPI *PFN_D3DKMTOpenResourceFromNtHandle)(SUNXI_D3DKMT_OPENRESOURCEFROMNTHANDLE *);

static SUNXI_D3DKMT_HANDLE sunxi_ensure_kmt_device(SUNXI_WDDM_ADAPTER *a)
{
    if (!a || !a->gdi32) return 0u;
    if (a->vidmm_ready && a->hDevice) return a->hDevice;
    PFN_D3DKMTCreateDevice pCreate = (PFN_D3DKMTCreateDevice)GetProcAddress(a->gdi32, "D3DKMTCreateDevice");
    if (!pCreate) return 0u;
    AcquireSRWLockExclusive(&g_kmtLock);
    if (!g_kmtDevice) {
        SUNXI_D3DKMT_CREATEDEVICE cd;
        memset(&cd, 0, sizeof(cd));
        cd.hAdapter = a->hAdapter;
        if (pCreate(&cd) >= 0) g_kmtDevice = cd.hDevice;
    }
    const SUNXI_D3DKMT_HANDLE dev = g_kmtDevice;
    ReleaseSRWLockExclusive(&g_kmtLock);
    return dev;
}

int32_t SunxiWddmSharedCreate(SUNXI_WDDM_ADAPTER *a, uint64_t sizeBytes, uint64_t shareToken,
                              int ntHandle, uint32_t *outResource, uint32_t *outGlobalShare)
{
    if (!a || !a->gdi32 || !shareToken || !outResource) return (int32_t)0xC000000Du;
    *outResource = 0u;
    if (outGlobalShare) *outGlobalShare = 0u;
    PFN_D3DKMTCreateAllocation2Local pCreateAlloc =
        (PFN_D3DKMTCreateAllocation2Local)GetProcAddress(a->gdi32, "D3DKMTCreateAllocation2");
    if (!pCreateAlloc) return (int32_t)0xC00000BBu;
    const SUNXI_D3DKMT_HANDLE dev = sunxi_ensure_kmt_device(a);
    if (!dev) return (int32_t)0xC0000001u;

    SUNXI_KMT_ALLOC_PRIV priv;
    memset(&priv, 0, sizeof(priv));
    priv.magic = SUNXI_KMT_ALLOC_MAGIC;
    priv.width = 1u;
    priv.height = 1u;
    priv.pitch = 4u;
    priv.mip_levels = 1u;
    priv.array_size = 1u;
    priv.size_bytes = (sizeBytes + 4095ULL) & ~4095ULL;
    priv.share_token = shareToken;

    SUNXI_D3DDDI_ALLOCATIONINFO2 ai;
    memset(&ai, 0, sizeof(ai));
    ai.pPrivateDriverData = &priv;
    ai.PrivateDriverDataSize = (uint32_t)sizeof(priv);

    SUNXI_D3DKMT_CREATEALLOCATION ca;
    memset(&ca, 0, sizeof(ca));
    ca.hDevice = dev;
    ca.NumAllocations = 1u;
    ca.pAllocationInfo2 = &ai;
    /* CreateResource (0x1) | CreateShared (0x2) | optionally NtSecuritySharing (0x40) */
    ca.Flags = 0x1u | 0x2u | (ntHandle ? 0x40u : 0u);

    int32_t st = pCreateAlloc(&ca);
    if (st >= 0) {
        *outResource = ca.hResource;
        if (outGlobalShare) *outGlobalShare = ca.hGlobalShare;
    }
    return st;
}

int32_t SunxiWddmSharedToNtHandle(SUNXI_WDDM_ADAPTER *a, uint32_t hResource,
                                  const void *secAttr, uint32_t access,
                                  const wchar_t *name, void **outNtHandle)
{
    if (!a || !a->gdi32 || !hResource || !outNtHandle) return (int32_t)0xC000000Du;
    *outNtHandle = NULL;
    PFN_D3DKMTShareObjects pShare =
        (PFN_D3DKMTShareObjects)GetProcAddress(a->gdi32, "D3DKMTShareObjects");
    if (!pShare) return (int32_t)0xC00000BBu;

    SUNXI_UNICODE_STRING uName;
    memset(&uName, 0, sizeof(uName));
    SUNXI_OBJECT_ATTRIBUTES oa;
    memset(&oa, 0, sizeof(oa));
    oa.Length = (uint32_t)sizeof(oa);
    if (name && name[0]) {
        size_t len = wcslen(name);
        uName.Length = (uint16_t)(len * sizeof(wchar_t));
        uName.MaximumLength = (uint16_t)((len + 1u) * sizeof(wchar_t));
        uName.Buffer = (wchar_t *)name;
        oa.ObjectName = &uName;
    }
    if (secAttr) {
        const SECURITY_ATTRIBUTES *sa = (const SECURITY_ATTRIBUTES *)secAttr;
        oa.SecurityDescriptor = sa->lpSecurityDescriptor;
        if (sa->bInheritHandle) oa.Attributes |= 0x00000002u; /* OBJ_INHERIT */
    }
    SUNXI_D3DKMT_HANDLE obj = hResource;
    HANDLE hNt = NULL;
    int32_t st = pShare(1u, &obj, &oa, access ? access : 0x10000000u /* GENERIC_ALL */, &hNt);
    if (st >= 0) *outNtHandle = hNt;
    return st;
}

int32_t SunxiWddmSharedDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t hResource)
{
    if (!a || !a->gdi32 || !hResource) return 0;
    PFN_D3DKMTDestroyAllocation pDestroy =
        (PFN_D3DKMTDestroyAllocation)GetProcAddress(a->gdi32, "D3DKMTDestroyAllocation");
    const SUNXI_D3DKMT_HANDLE dev = sunxi_ensure_kmt_device(a);
    if (!pDestroy || !dev) return (int32_t)0xC00000BBu;
    SUNXI_D3DKMT_DESTROYALLOCATION d;
    memset(&d, 0, sizeof(d));
    d.hDevice = dev;
    d.hResource = hResource;
    return pDestroy(&d);
}

int32_t SunxiWddmSharedTokenFromNtHandle(SUNXI_WDDM_ADAPTER *a, void *ntHandle,
                                         SUNXI_WDDM_SHARED_INFO *out, uint32_t *outResource)
{
    if (!a || !a->gdi32 || !ntHandle || !out) return (int32_t)0xC000000Du;
    memset(out, 0, sizeof(*out));
    if (outResource) *outResource = 0u;
    PFN_D3DKMTQueryResourceInfoFromNtHandle pQuery =
        (PFN_D3DKMTQueryResourceInfoFromNtHandle)GetProcAddress(a->gdi32, "D3DKMTQueryResourceInfoFromNtHandle");
    PFN_D3DKMTOpenResourceFromNtHandle pOpen =
        (PFN_D3DKMTOpenResourceFromNtHandle)GetProcAddress(a->gdi32, "D3DKMTOpenResourceFromNtHandle");
    PFN_D3DKMTDestroyAllocation pDestroy =
        (PFN_D3DKMTDestroyAllocation)GetProcAddress(a->gdi32, "D3DKMTDestroyAllocation");
    if (!pQuery || !pOpen || !pDestroy) return (int32_t)0xC00000BBu;
    const SUNXI_D3DKMT_HANDLE dev = sunxi_ensure_kmt_device(a);
    if (!dev) return (int32_t)0xC0000001u;

    SUNXI_D3DKMT_QUERYRESOURCEINFOFROMNTHANDLE q;
    memset(&q, 0, sizeof(q));
    q.hDevice = dev;
    q.hNtHandle = (HANDLE)ntHandle;
    int32_t st = pQuery(&q);
    if (st < 0) return st;
    if (q.NumAllocations != 1u || q.TotalPrivateDriverDataSize < sizeof(out->priv))
        return (int32_t)0xC00000BBu;

    void *runtime = calloc(1, q.PrivateRuntimeDataSize ? q.PrivateRuntimeDataSize : 1u);
    void *resPriv = calloc(1, q.ResourcePrivateDriverDataSize ? q.ResourcePrivateDriverDataSize : 1u);
    void *total = calloc(1, q.TotalPrivateDriverDataSize);
    void *allocPriv = calloc(1, q.TotalPrivateDriverDataSize);
    if (!runtime || !resPriv || !total || !allocPriv) {
        free(runtime); free(resPriv); free(total); free(allocPriv);
        return (int32_t)0xC0000017u;
    }

    SUNXI_D3DDDI_OPENALLOCATIONINFO2 oa2;
    memset(&oa2, 0, sizeof(oa2));
    oa2.pPrivateDriverData = allocPriv;
    oa2.PrivateDriverDataSize = q.TotalPrivateDriverDataSize;

    SUNXI_D3DKMT_OPENRESOURCEFROMNTHANDLE o;
    memset(&o, 0, sizeof(o));
    o.hDevice = dev;
    o.hNtHandle = (HANDLE)ntHandle;
    o.NumAllocations = 1u;
    o.pOpenAllocationInfo2 = &oa2;
    o.PrivateRuntimeDataSize = q.PrivateRuntimeDataSize;
    o.pPrivateRuntimeData = runtime;
    o.ResourcePrivateDriverDataSize = q.ResourcePrivateDriverDataSize;
    o.pResourcePrivateDriverData = resPriv;
    o.TotalPrivateDriverDataBufferSize = q.TotalPrivateDriverDataSize;
    o.pTotalPrivateDriverDataBuffer = total;

    st = pOpen(&o);
    if (st >= 0) {
        const uint8_t *p = (const uint8_t *)(oa2.pPrivateDriverData ? oa2.pPrivateDriverData : total);
        memcpy(out->priv, p, sizeof(out->priv));
        if (outResource) {
            *outResource = o.hResource;
        } else {
            SUNXI_D3DKMT_DESTROYALLOCATION d;
            memset(&d, 0, sizeof(d));
            d.hDevice = dev;
            d.hResource = o.hResource;
            (void)pDestroy(&d);
        }
    }
    free(runtime); free(resPriv); free(total); free(allocPriv);
    return st;
}
#endif
