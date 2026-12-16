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

struct SUNXI_WDDM_ADAPTER {
    HMODULE gdi32;
    PFN_D3DKMTEnumAdapters2 pEnumAdapters2;
    PFN_D3DKMTCloseAdapter  pCloseAdapter;
    PFN_D3DKMTEscape        pEscape;
    SUNXI_D3DKMT_HANDLE     hAdapter;
    LUID                    luid;
};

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
    SUNXI_GPU_ESC_BO_CREATE r;
    memset(&r, 0, sizeof(r));
    r.size_bytes = sizeBytes;
    r.flags = flags;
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
    return SunxiWddmEscape(a, SunxiGpuEscBoDestroy, &r, (uint32_t)sizeof(r));
}

int32_t SunxiWddmBoCpuMap(SUNXI_WDDM_ADAPTER *a, uint32_t handle, void **outPtr)
{
    if (!outPtr) return (int32_t)0xC000000Du;
    SUNXI_GPU_ESC_BO_CPU_MAP r;
    memset(&r, 0, sizeof(r));
    r.bo_handle = handle;
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscBoCpuMap, &r, (uint32_t)sizeof(r));
    if (s == 0) *outPtr = (void *)(uintptr_t)r.user_va;
    return s;
}

int32_t SunxiWddmBoCpuUnmap(SUNXI_WDDM_ADAPTER *a, uint32_t handle)
{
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

int32_t SunxiWddmScanoutBind(SUNXI_WDDM_ADAPTER *a, uint64_t key, uint32_t handle,
                             uint32_t width, uint32_t height, uint32_t pitch, uint32_t *outOnScreen)
{
    SUNXI_GPU_ESC_SCANOUT_BIND r;
    memset(&r, 0, sizeof(r));
    r.key = key;
    r.bo_handle = handle;
    r.width = width;
    r.height = height;
    r.pitch = pitch;
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscScanoutBind, &r, (uint32_t)sizeof(r));
    if (outOnScreen) *outOnScreen = s == 0 ? r.on_screen : 0u;
    return s;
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

int32_t SunxiWddmCtxCreate(
    SUNXI_WDDM_ADAPTER *a,
    uint32_t vmHandle,
    uint32_t ctxType,
    uint32_t priority,
    uint32_t *outHandle)
{
    SUNXI_GPU_ESC_CTX_CREATE r;
    memset(&r, 0, sizeof(r));
    r.vm_handle = vmHandle;
    r.ctx_type = ctxType;
    r.priority = priority;
    int32_t s = SunxiWddmEscape(a, SunxiGpuEscCtxCreate, &r, (uint32_t)sizeof(r));
    if (s == 0 && outHandle) *outHandle = r.ctx_handle;
    return s;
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

int32_t SunxiWddmSubmit(
    SUNXI_WDDM_ADAPTER *a,
    const SUNXI_GPU_ESC_SUBMIT *req,
    const void *cmdPayload,
    const void *fragPayload,
    uint64_t *outSignalFence)
{
    if (!req) return (int32_t)0xC000000Du;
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
    if (s == 0 && outSignalFence) {
        *outSignalFence = ((const SUNXI_GPU_ESC_SUBMIT *)buf)->signal_fence;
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
    if (!req || !waits || waits->count > SUNXI_GPU_SUBMIT_MAX_WAITS) return (int32_t)0xC000000Du;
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
    if (s == 0 && outSignalFence) {
        *outSignalFence = ((const SUNXI_GPU_ESC_SUBMIT *)buf)->signal_fence;
    }
    if (buf != stackBuf) free(buf);
    return s;
}

int32_t SunxiWddmFenceQuery(
    SUNXI_WDDM_ADAPTER *a,
    uint64_t fenceSeq,
    uint64_t *outCompleted,
    bool *outSignaled)
{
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
    SUNXI_D3DKMT_HANDLE hAdapter;
    uint32_t pad0;
    uint32_t Flags;
    SUNXI_D3DKMT_HANDLE hDevice;
    void *pCommandBuffer;
    uint32_t CommandBufferSize;
    void *pAllocationList;
    uint32_t AllocationListSize;
    void *pPatchLocationList;
    uint32_t PatchLocationListSize;
} SUNXI_D3DKMT_CREATEDEVICE;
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
typedef int32_t (WINAPI *PFN_D3DKMTCreateDevice)(SUNXI_D3DKMT_CREATEDEVICE *);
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
#endif
