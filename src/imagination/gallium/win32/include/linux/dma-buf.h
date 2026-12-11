/* SPDX-License-Identifier: MIT */
/* Windows: see pvr_native_win32.h. There are no dma-bufs; the calls fail. */
#ifndef PVR_NATIVE_WIN32_DMA_BUF_H
#define PVR_NATIVE_WIN32_DMA_BUF_H

#include <stdint.h>

struct dma_buf_export_sync_file {
   uint32_t flags;
   int32_t fd;
};

struct dma_buf_import_sync_file {
   uint32_t flags;
   int32_t fd;
};

#define DMA_BUF_SYNC_READ (1 << 0)
#define DMA_BUF_SYNC_WRITE (2 << 0)
#define DMA_BUF_SYNC_RW (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE)

#define DMA_BUF_BASE 'b'
#define DMA_BUF_IOCTL_EXPORT_SYNC_FILE _IOWR(DMA_BUF_BASE, 2, struct dma_buf_export_sync_file)
#define DMA_BUF_IOCTL_IMPORT_SYNC_FILE _IOW(DMA_BUF_BASE, 3, struct dma_buf_import_sync_file)

#endif
