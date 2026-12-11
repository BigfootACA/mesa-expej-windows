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
