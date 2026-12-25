#pragma once
/* SPDX-License-Identifier: MIT */
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "../gpu/sunxi_gpu_uapi.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Shared User-Mode WDDM Escape Transport for sunxi_gpu.sys.
 * Used by both sunxi_gpu_probe.exe and the expej-mesa Windows pvr_winsys backend.
 * Dynamically resolves D3DKMT* entry points from gdi32.dll so it builds cleanly
 * with MSVC, clang-cl, or MinGW without requiring kernel WDK headers.
 */

typedef struct SUNXI_WDDM_ADAPTER SUNXI_WDDM_ADAPTER;

/* Discover and open the first WDDM adapter answering SunxiGpuEscDevQuery. */
SUNXI_WDDM_ADAPTER *SunxiWddmOpenAdapter(SUNXI_GPU_ESC_DEV_QUERY *outQuery);
void SunxiWddmCloseAdapter(SUNXI_WDDM_ADAPTER *adapter);
void SunxiWddmReleaseVidSch(SUNXI_WDDM_ADAPTER *adapter);

/* Raw Escape call (populates hdr.magic/version/op/payload_bytes automatically). */
int32_t SunxiWddmEscape(
    SUNXI_WDDM_ADAPTER *adapter,
    uint32_t op,
    void *buf,
    uint32_t bufBytes);

/* Typed UAPI helpers (return NTSTATUS: 0 == STATUS_SUCCESS, <0 == error) */
int32_t SunxiWddmDevQuery(SUNXI_WDDM_ADAPTER *a, SUNXI_GPU_ESC_DEV_QUERY *out);
int32_t SunxiWddmNopPing(SUNXI_WDDM_ADAPTER *a, SUNXI_GPU_ESC_NOP_PING *out);
int32_t SunxiWddmDisplayPlanesQuery(SUNXI_WDDM_ADAPTER *a, uint32_t sourceId, SUNXI_GPU_ESC_DISPLAY_PLANES_QUERY *out);

/* SunxiWddmBoCreate flag, not sent to the kernel: no VidMm allocation. */
#define SUNXI_WDDM_BO_DRIVER_PAGES (1u << 31)
int32_t SunxiWddmBoCreate(SUNXI_WDDM_ADAPTER *a, uint64_t sizeBytes, uint32_t flags, uint32_t *outHandle, uint64_t *outPhys);
/* Zero-copy surfaces (sunxi_gpu_uapi.h "Shared surfaces"): offer an own BO under a share token; get a GPU-only alias of one. */
int32_t SunxiWddmBoExport(SUNXI_WDDM_ADAPTER *a, uint32_t handle, uint64_t shareToken);
/* The private data of a WDDM shared resource (the kernel driver's SUNXI_WDDM_ALLOC_PRIV:
 * pitch at byte 16, size_bytes at 48, share_token at 56), from its KMT share handle. */
typedef struct { uint8_t priv[64]; } SUNXI_WDDM_SHARED_INFO;
int32_t SunxiWddmSharedToken(SUNXI_WDDM_ADAPTER *a, uint32_t globalShare, SUNXI_WDDM_SHARED_INFO *out);
int32_t SunxiWddmSharedCreate(SUNXI_WDDM_ADAPTER *a, uint64_t sizeBytes, uint64_t shareToken,
                              int ntHandle, uint32_t *outResource, uint32_t *outGlobalShare);
int32_t SunxiWddmSharedToNtHandle(SUNXI_WDDM_ADAPTER *a, uint32_t hResource,
                                  const void *secAttr, uint32_t access,
                                  const wchar_t *name, void **outNtHandle);
int32_t SunxiWddmSharedDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t hResource);
int32_t SunxiWddmSharedTokenFromNtHandle(SUNXI_WDDM_ADAPTER *a, void *ntHandle,
                                         SUNXI_WDDM_SHARED_INFO *out, uint32_t *outResource);
int32_t SunxiWddmBoImport(SUNXI_WDDM_ADAPTER *a, uint64_t shareToken, uint32_t *outHandle,
                          uint64_t *outSize, uint32_t *outFlags);
int32_t SunxiWddmBoDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t handle);
int32_t SunxiWddmBoCpuMap(SUNXI_WDDM_ADAPTER *a, uint32_t handle, void **outPtr);
int32_t SunxiWddmBoCpuUnmap(SUNXI_WDDM_ADAPTER *a, uint32_t handle);
/* CPU cache maintenance of a BO created with SUNXI_GPU_BO_FLAG_CPU_CACHED (size 0: to its end). */
int32_t SunxiWddmBoSync(SUNXI_WDDM_ADAPTER *a, uint32_t handle, uint64_t offset, uint64_t size);
/* Reads the generation of the kernel device and has buffers of a stopped device that
 * this process still has mapped unmapped and freed: with userVa the one mapped there,
 * else, with generation != 0, all of that earlier generation (sunxi_gpu_uapi.h). */
int32_t SunxiWddmOrphanRelease(SUNXI_WDDM_ADAPTER *a, uint32_t generation, uint64_t userVa,
                               uint32_t *outCurrent, uint64_t *outReleased);
/* Direct scan-out (sunxi_gpu_uapi.h): the primary named key is shown from this contiguous
 * BO; handle 0 takes the binding away and says whether its pages are still on screen. */
int32_t SunxiWddmScanoutBind(SUNXI_WDDM_ADAPTER *a, uint64_t key, uint32_t handle,
                             uint32_t width, uint32_t height, uint32_t pitch, uint32_t *outOnScreen);
int32_t SunxiWddmScanoutBindEx(SUNXI_WDDM_ADAPTER *a, uint64_t key, uint32_t handle,
                               uint32_t width, uint32_t height, uint32_t pitch, uint32_t flags,
                               uint32_t *outOnScreen);

int32_t SunxiWddmVmCreate(SUNXI_WDDM_ADAPTER *a, uint32_t *outHandle, uint64_t *outPcPhys);
int32_t SunxiWddmVmDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t handle);
int32_t SunxiWddmVmMap(
    SUNXI_WDDM_ADAPTER *a,
    uint32_t vmHandle,
    uint32_t boHandle,
    uint64_t gpuVa,
    uint64_t boOffset,
    uint64_t sizeBytes,
    uint32_t mmuFlags);
int32_t SunxiWddmVmUnmap(
    SUNXI_WDDM_ADAPTER *a,
    uint32_t vmHandle,
    uint64_t gpuVa,
    uint64_t sizeBytes);

int32_t SunxiWddmFreeListCreate(SUNXI_WDDM_ADAPTER *a, SUNXI_GPU_ESC_FREELIST_CREATE *req);
int32_t SunxiWddmFreeListDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t flHandle);

int32_t SunxiWddmHwrtCreate(SUNXI_WDDM_ADAPTER *a, SUNXI_GPU_ESC_HWRT_CREATE *req);
int32_t SunxiWddmHwrtDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t hwrtHandle);

int32_t SunxiWddmCtxCreate(
    SUNXI_WDDM_ADAPTER *a,
    uint32_t vmHandle,
    uint32_t ctxType,
    uint32_t priority,
    uint32_t *outHandle);
int32_t SunxiWddmCtxCreateEx(
    SUNXI_WDDM_ADAPTER *a,
    uint32_t vmHandle,
    uint32_t ctxType,
    uint32_t priority,
    uint64_t callstackAddr,
    const void *staticState,
    uint32_t staticStateBytes,
    uint32_t *outHandle);
int32_t SunxiWddmCtxDestroy(SUNXI_WDDM_ADAPTER *a, uint32_t ctxHandle);

int32_t SunxiWddmMmuFlush(SUNXI_WDDM_ADAPTER *a, uint32_t cacheFlags);

int32_t SunxiWddmSubmit(
    SUNXI_WDDM_ADAPTER *a,
    const SUNXI_GPU_ESC_SUBMIT *req,
    const void *cmdPayload,
    const void *fragPayload,
    uint64_t *outSignalFence);
int32_t SunxiWddmSubmitEx(
    SUNXI_WDDM_ADAPTER *a,
    const SUNXI_GPU_ESC_SUBMIT *req,
    const void *cmdPayload,
    const void *fragPayload,
    uint64_t *outSignalFence,
    uint64_t *outCompleted);
/* SUBMIT with SUNXI_GPU_SUBMIT_FLAG_WAIT_LIST: only for a kernel driver with SUNXI_GPU_DEV_CAP_WAIT_LIST. */
int32_t SunxiWddmSubmitWaitList(
    SUNXI_WDDM_ADAPTER *a,
    const SUNXI_GPU_ESC_SUBMIT *req,
    const SUNXI_GPU_ESC_WAIT_LIST *waits,
    const void *cmdPayload,
    const void *fragPayload,
    uint64_t *outSignalFence);
int32_t SunxiWddmSubmitWaitListEx(
    SUNXI_WDDM_ADAPTER *a,
    const SUNXI_GPU_ESC_SUBMIT *req,
    const SUNXI_GPU_ESC_WAIT_LIST *waits,
    const void *cmdPayload,
    const void *fragPayload,
    uint64_t *outSignalFence,
    uint64_t *outCompleted);

int32_t SunxiWddmFenceQuery(
    SUNXI_WDDM_ADAPTER *a,
    uint64_t fenceSeq,
    uint64_t *outCompleted,
    bool *outSignaled);

/*
 * One sleep in the kernel driver until the fence completes, at most
 * timeoutMs (capped at SUNXI_GPU_FENCE_WAIT_MAX_MS; 0 only looks). Returns 0
 * with *outSignaled telling which. With a kernel driver that has no
 * FENCE_WAIT it looks and sleeps for a moment instead.
 */
int32_t SunxiWddmFenceWaitOnce(
    SUNXI_WDDM_ADAPTER *a,
    uint64_t fenceSeq,
    uint32_t timeoutMs,
    uint64_t *outCompleted,
    bool *outSignaled);

/* Waits until the fence completes; STATUS_IO_TIMEOUT after timeoutMs. */
int32_t SunxiWddmFenceWait(
    SUNXI_WDDM_ADAPTER *a,
    uint64_t fenceSeq,
    uint32_t timeoutMs,
    uint64_t *outCompleted);

#ifdef __cplusplus
}
#endif
