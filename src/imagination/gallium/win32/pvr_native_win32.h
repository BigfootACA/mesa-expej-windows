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
/* DRM_IOCTL_PVR_CREATE_BO flag, Windows only: one physically contiguous run
 * of pages below 4 GiB, for a primary the display engine scans out of the
 * buffer itself (it has no IOMMU). Creation fails if there is no such run. */
#define PVR_NATIVE_BO_CONTIGUOUS (1ull << 62)
/* The primary named key (the d3d10umd frontend picks it) is shown from this
 * buffer from its next flip on; handle 0 takes that away. Returns 0, or 1 if
 * handle is 0 and pages that were bound to key are still on screen (the
 * buffer cannot be freed yet: ask again), or -errno. */
int pvr_native_os_scanout_bind(uint64_t key, uint32_t handle, uint32_t width, uint32_t height,
                               uint32_t pitch);
/* pipe_resource::flags of a primary the d3d10umd frontend would like shown
 * from its own storage (PIPE_RESOURCE_FLAG_DRV_PRIV). The frontend repeats
 * this value and the two declarations below: it does not include this file. */
#define PVR_NATIVE_RESOURCE_FLAG_SCANOUT (1 << 12)
/* With it: no such storage, no resource (the frontend asks again later for a
 * primary that did not get it, and does not want an ordinary image then). */
#define PVR_NATIVE_RESOURCE_FLAG_SCANOUT_ONLY (1 << 13)
struct pipe_context;
struct pipe_resource;
struct pipe_screen;
bool pvr_native_owns_screen(const struct pipe_screen *screen);
/* Is this image in storage the display engine can show? */
bool pvr_native_scanout_capable(const struct pipe_resource *resource);
bool pvr_native_scanout_present(struct pipe_context *ctx, struct pipe_resource *resource, uint64_t key);
int pvr_native_scanout_release(uint64_t key);
/* Since the process started: jobs sent, waits for jobs, microseconds in
 * those waits, waits that slept in the kernel driver. */
void pvr_native_os_stats(uint64_t stats[4]);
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
