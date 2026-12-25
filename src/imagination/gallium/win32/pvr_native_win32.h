/* SPDX-License-Identifier: MIT */
/*
 * The PowerVR Gallium driver is written against the Linux DRM driver: it
 * holds file descriptors and calls ioctl, mmap, poll and close on them. On
 * Windows this header is included before each of its source files and sends
 * those calls to pvr_native_wddm.c, which serves them from sunxi_gpu.sys.
 * The driver sources stay as they are upstream.
 */
#ifndef PVR_NATIVE_WIN32_H
#define PVR_NATIVE_WIN32_H

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

/* Linux ioctl request numbers, as the drm-uapi headers build them. */
#undef _IOC
#undef _IO
#undef _IOR
#undef _IOW
#undef _IOWR
#define _IOC(dir, type, nr, size) \
   (((unsigned long)(dir) << 30) | ((unsigned long)(size) << 16) | \
    ((unsigned long)(type) << 8) | (unsigned long)(nr))
#define _IO(type, nr)        _IOC(0u, (type), (nr), 0u)
#define _IOW(type, nr, t)    _IOC(1u, (type), (nr), sizeof(t))
#define _IOR(type, nr, t)    _IOC(2u, (type), (nr), sizeof(t))
#define _IOWR(type, nr, t)   _IOC(3u, (type), (nr), sizeof(t))

#ifndef ETIME
#define ETIME 137
#endif
#ifndef EOPNOTSUPP
#define EOPNOTSUPP 130
#endif

#define F_DUPFD_CLOEXEC 1030
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif

/* The C runtime's clock_gettime comes from winpthreads, which is not linked. */
int pvr_native_os_clock_gettime(int clock, struct timespec *now);
#define clock_gettime pvr_native_os_clock_gettime

/* The driver reports what it rejects (a draw, a submission) on stderr, which
 * a service such as DWM does not have: stderr output goes to the trace. */
int pvr_native_os_fprintf(FILE *stream, const char *format, ...);
#ifndef PVR_NATIVE_WIN32_NO_REDIRECT
#define fprintf pvr_native_os_fprintf
#endif

void *pvr_native_os_memmem(const void *haystack, size_t haystack_len, const void *needle,
                           size_t needle_len);
#define memmem pvr_native_os_memmem

struct pvr_native_os_pollfd {
   int fd;
   short events;
   short revents;
};

/* Open the adapter; the result is used like the DRM render node's fd. */
int pvr_native_os_open(void);

/* True when the adapter behind this device descriptor is gone: an escape
 * reported STATUS_DEVICE_REMOVED, or the descriptor belongs to an adapter
 * generation that has since been replaced. */
bool pvr_native_os_device_removed(int fd);
bool pvr_native_os_probe_removed(int fd);
void pvr_native_os_dll_detach(void);

int pvr_native_os_ioctl(int fd, unsigned long request, void *arg);
void *pvr_native_os_mmap(void *addr, size_t length, int prot, int flags, int fd,
                         int64_t offset);
int pvr_native_os_munmap(void *addr, size_t length);
/* DRM_IOCTL_PVR_CREATE_BO flag, Windows only: map the buffer cached instead
 * of write-combined. Reading a write-combined mapping is slow (145 MB/s on
 * the A733). The GPU is not cache coherent with the CPUs, so the owner calls
 * pvr_native_os_sync_map() on the mapping after it wrote the buffer and
 * before the GPU uses it, and after the GPU wrote it and before reading it. */
#define PVR_NATIVE_BO_CPU_CACHED (1ull << 63)
void pvr_native_os_sync_map(void *addr);
void pvr_native_os_sync_map_range(void *addr, uint64_t offset, uint64_t size);
/* DRM_IOCTL_PVR_CREATE_BO flag, Windows only: one physically contiguous run
 * of pages below 4 GiB, for a primary the display engine scans out of the
 * buffer itself (it has no IOMMU). Creation fails if there is no such run. */
#define PVR_NATIVE_BO_CONTIGUOUS (1ull << 62)
/* With PVR_NATIVE_BO_CONTIGUOUS: for an engine behind the IOMMU (the G2D),
 * not the display engine: SUNXI_GPU_BO_FLAG_IOMMU_OK. */
#define PVR_NATIVE_BO_ENGINE (1ull << 61)
#define PVR_NATIVE_BO_VE_INPUT (1ull << 60) /* physical, below 4 GiB */
#define PVR_NATIVE_BO_TFBC_16X4 (1ull << 59) /* metadata: SUNXI_GPU_BO_FLAG_TFBC_16X4 */
/* Pages of the kernel driver, not of VidMm, whose pages may move: the kernel
 * driver never gives VidMm pages to an engine, so a decoder could not write
 * into them (each picture was decoded elsewhere and copied by the CPU). */
#define PVR_NATIVE_BO_DRIVER_PAGES (1ull << 58)
#define PVR_NATIVE_IMPORT_FLAG_TFBC_16X4 (1u << 8) /* matches SUNXI_GPU_BO_FLAG_TFBC_16X4 */
/* The primary named key (the d3d10umd frontend picks it) is shown from this
 * buffer from its next flip on; handle 0 takes that away. Returns 0, or 1 if
 * handle is 0 and pages that were bound to key are still on screen (the
 * buffer cannot be freed yet: ask again), or -errno. */
#define PVR_NATIVE_SCANOUT_FLAG_TFBC_16X4 (1u << 0)
#define PVR_NATIVE_SCANOUT_FLAG_RGBA      (1u << 1)
int pvr_native_os_scanout_bind(uint64_t key, uint32_t handle, uint32_t width, uint32_t height,
                               uint32_t pitch);
int pvr_native_os_scanout_bind_ex(uint64_t key, uint32_t handle, uint32_t width, uint32_t height,
                                  uint32_t pitch, uint32_t flags);
bool pvr_native_os_tfbd_supported(void);
bool pvr_native_os_share_fence_supported(void);
/* The next job submitted through fd waits for the kernel driver's fence seq. */
void pvr_native_os_add_wait_seq(int fd, uint64_t seq);
/* Zero-copy surfaces (sunxi_gpu_uapi.h "Shared surfaces"). Export: offer this
 * process's buffer under a surface's share token. Import: a new buffer handle
 * (GEM-closed like any other) on the pages offered under token; GPU-only, it
 * has no CPU mapping. 0 or -errno. */
int pvr_native_os_share_export(uint32_t handle, uint64_t token);
/* True when C:\ProgramData\sunxi\<name> exists (a switch for all processes). */
bool pvr_native_os_switch(const char *name);
/* Windows equivalent of Linux uclamp_min: disable EcoQoS throttling and prefer big cores. */
void pvr_native_os_boost_thread(bool driver_thread);
int pvr_native_os_share_import(uint64_t token, uint32_t *handle, uint64_t *size, uint32_t *out_flags);
int pvr_native_os_shared_token(uint32_t global_share, uint64_t *token, uint32_t *pitch);
void pvr_native_os_addr_report(const char *tag, const void *addr);
struct pipe_resource *pvr_native_resource_alias(struct pipe_resource *parent, size_t offset,
                                                unsigned format, unsigned width,
                                                unsigned height, unsigned stride);
bool pvr_native_resource_bo_info(struct pipe_resource *resource, uint32_t *handle, uint64_t *size,
                                 unsigned *stride);
/* D3D11 video (d3d10umd sunxi_dxva_h264.c, which repeats these declarations:
 * it does not include this file). A sunxi_gpu escape on the driver's adapter,
 * for the decoder's own buffers and the video engine: only BO_CREATE,
 * BO_DESTROY, BO_CPU_MAP, BO_CPU_UNMAP, BO_SYNC, ACCEL_QUERY and
 * ACCEL_VE_H264, never on a BO of the driver. Returns the NTSTATUS (0 = done;
 * STATUS_DEVICE_REMOVED without an adapter). */
int32_t pvr_native_os_escape(uint32_t op, void *data, uint32_t size);
/* The CPU mapping of a BO of the driver (pvr_native_resource_bo_info's
 * handle), from the start of the BO; NULL if it fails. Shared and counted
 * like pvr_native_os_mmap: end it with pvr_native_os_munmap, keep a cached
 * buffer coherent with pvr_native_os_sync_map. */
void *pvr_native_os_bo_map(uint32_t handle);
uint64_t pvr_native_os_sync_seq(uint32_t handle);
/* pipe_resource::flags of a primary the d3d10umd frontend would like shown
 * from its own storage (PIPE_RESOURCE_FLAG_DRV_PRIV). The frontend repeats
 * this value and the two declarations below: it does not include this file. */
#define PVR_NATIVE_RESOURCE_FLAG_SCANOUT (1 << 12)
/* With it: no such storage, no resource (the frontend asks again later for a
 * primary that did not get it, and does not want an ordinary image then). */
#define PVR_NATIVE_RESOURCE_FLAG_SCANOUT_ONLY (1 << 13)
/* A zero-copy surface: one run for the G2D, which translates through the
 * IOMMU, so scattered pages at an IOVA serve (PVR_NATIVE_BO_ENGINE); the
 * physical runs stay for the display engine's primaries. */
#define PVR_NATIVE_RESOURCE_FLAG_ENGINE (1 << 14)
#define PVR_NATIVE_RESOURCE_FLAG_VE_INPUT (1 << 15)
/* Primary on disp0 (UI0) eligible for DE352 TFBD compressed 16x4 scanout. */
#define PVR_NATIVE_RESOURCE_FLAG_SCANOUT_TFBD (1 << 16)
/* Pictures the video engine decodes into: PVR_NATIVE_BO_DRIVER_PAGES. */
#define PVR_NATIVE_RESOURCE_FLAG_DRIVER_PAGES (1 << 17)
/* A buffer that is only mapped and copied, never bound (a Direct3D staging buffer). */
#define PVR_NATIVE_RESOURCE_FLAG_COPY_ONLY (1 << 18)
struct pipe_context;
union pipe_color_union;
struct pipe_resource;
struct pipe_screen;
bool pvr_native_owns_screen(const struct pipe_screen *screen);
void pvr_native_add_wait_seq(struct pipe_screen *screen, uint64_t seq);
/* Is this image in storage the display engine can show? */
bool pvr_native_scanout_capable(const struct pipe_resource *resource);
bool pvr_native_scanout_present(struct pipe_context *ctx, struct pipe_resource *resource, uint64_t key);
int pvr_native_scanout_release(uint64_t key);
/* Zero-copy surfaces (docs/bringup/zero-copy-surfaces.md). Export: make the
 * 2D texture linear and uncompressed and offer its pages under token. Present:
 * the GPU is done and every pixel is in the offered pages (re-offers new pages
 * after a layout change). Import: a GPU-only texture on the pages offered under
 * token, with the stride the WDDM allocation gives; NULL if any of it fails.
 * The frontend repeats these declarations: it does not include this file. */
bool pvr_native_share_export(struct pipe_context *ctx, struct pipe_resource *resource, uint64_t token);
bool pvr_native_share_present(struct pipe_context *ctx, struct pipe_resource *resource);
bool pvr_native_share_exported(struct pipe_resource *resource, uint64_t token);
bool pvr_native_share_flush(struct pipe_context *ctx, struct pipe_resource *resource, uint64_t token, uint64_t *seq);
bool pvr_native_share_rotate(struct pipe_context *ctx, struct pipe_resource *resource);
void pvr_native_share_set_explicit(struct pipe_resource *resource);
bool pvr_native_draw_copy(struct pipe_context *ctx, struct pipe_resource *dst, struct pipe_resource *src);
bool pvr_native_draw_copy_async(struct pipe_context *ctx, struct pipe_resource *dst, struct pipe_resource *src);
bool pvr_native_importable(const struct pipe_resource *templ);
/* No sampler reads levels of the resource finer than lod. */
void pvr_native_set_min_lod(struct pipe_context *ctx, struct pipe_resource *resource, float lod);
/* Clear a rectangle on the GPU; false: not possible for this image, nothing was done. */
bool pvr_native_clear_rect(struct pipe_context *ctx, struct pipe_resource *resource, unsigned level, unsigned layer,
                           unsigned format, const union pipe_color_union *color,
                           unsigned x, unsigned y, unsigned width, unsigned height);
struct pipe_resource *pvr_native_share_import(struct pipe_screen *screen, const struct pipe_resource *templ,
                                              uint64_t token, unsigned stride);
/* GPU-written presents (kernel driver SUNXI_WDDM_SHARE_ESC_GPUDST). */
struct pipe_resource *pvr_native_gpu_target_import(struct pipe_screen *screen, const struct pipe_resource *templ,
                                                   uint64_t token, unsigned stride);
bool pvr_native_gpu_target_copy(struct pipe_context *ctx, struct pipe_resource *resource, unsigned dst_x, unsigned dst_y,
                                struct pipe_resource *target, uint64_t *seq);
/* Since the process started: jobs sent, waits for jobs, microseconds in
 * those waits, waits that slept in the kernel driver. */
void pvr_native_os_stats(uint64_t stats[4]);
/* GPU engine time for the OS (sunxi_gpu_uapi.h SUNXI_GPU_TRACK_CMD). Supported:
 * the kernel driver holds tracking packets (DEV_QUERY SUNXI_GPU_DEV_CAP_TRACK)
 * and C:\ProgramData\sunxi\notrack does not exist (read once per process).
 * Seq: the newest job sequence submitted for WDDM node 0 (3D), 1 (compute)
 * or 2 (copy), 0 = none. The d3d10umd frontend repeats these declarations. */
bool pvr_native_os_track_supported(void);
bool pvr_native_os_video_nodes_supported(void);
uint64_t pvr_native_os_track_seq(unsigned node);
bool pvr_native_os_mpo_supported(void);
int pvr_native_os_process_gpu_priority(void);
int pvr_native_os_close(int fd);
int pvr_native_os_fcntl(int fd, int cmd, int arg);
int pvr_native_os_poll(struct pvr_native_os_pollfd *fds, unsigned count,
                       int timeout_ms);
int pvr_native_os_ppoll(struct pvr_native_os_pollfd *fds, unsigned count,
                        const struct timespec *timeout, const void *sigmask);

#ifndef PVR_NATIVE_WIN32_NO_REDIRECT
#define pollfd pvr_native_os_pollfd
#define ioctl pvr_native_os_ioctl
#define mmap pvr_native_os_mmap
#define munmap pvr_native_os_munmap
#define close pvr_native_os_close
#define fcntl pvr_native_os_fcntl
#define poll pvr_native_os_poll
#define ppoll pvr_native_os_ppoll
#endif

#endif
