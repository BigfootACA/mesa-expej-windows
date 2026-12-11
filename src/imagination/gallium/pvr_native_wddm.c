/* SPDX-License-Identifier: MIT */
/*
 * Windows back end of the PowerVR Gallium driver.
 *
 * The driver is written against the Linux DRM driver. Its ioctl, mmap, poll
 * and close calls arrive here (see win32/pvr_native_win32.h) and are served by
 * sunxi_gpu.sys through D3DKMTEscape:
 *
 *  - the device fd, sync file fds and DRM sync objects exist only in this
 *    file; a sync object or sync file holds the fence number of a job;
 *  - sunxi_gpu.sys takes firmware command structures where the DRM driver
 *    takes streams, makes a job wait for one fence only, and runs geometry
 *    and fragment as one job without a partial render command;
 *  - there are no dma-bufs: resources are not shared through this file.
 */
#define PVR_NATIVE_WIN32_NO_REDIRECT
#include "win32/pvr_native_win32.h"

#include <assert.h>
#include <io.h>
#include <stdarg.h>
#include <stdbool.h>
#include <string.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "drm-uapi/drm.h"
#include "drm-uapi/pvr_drm.h"
#include <linux/dma-buf.h>
#include <linux/sync_file.h>
#include <poll.h>
#include <sys/mman.h>

#include "common/pvr_device_info.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/sunxi_trace.h"
#include "util/u_atomic.h"
#include "util/u_math.h"

/* The address type the hwdef headers below use for the same headers. */
#include "pvr_types.h"
#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)
#include "csbgen/rogue/cr.h"
#include "csbgen/rogue/kmd_stream.h"
#include "csbgen/rogue/vdm.h"
#undef __pvr_make_address
#undef __pvr_get_address
#undef __pvr_address_type

#include "hwdef/rogue_hw_defs.h"
#include "hwdef/rogue_hw_utils.h"
#include "pvr_rogue_fwif.h"
#include "vulkan/winsys/wddm/gpu/pvr_mmu.h"
#include "vulkan/winsys/wddm/umd/sunxi_wddm_escape.h"

#define pvr_cmd_length(x) ROGUE_##x##_length
#define pvr_csb_unpack(_src, cmd)            \
   ({                                        \
      struct ROGUE_##cmd _name;              \
      ROGUE_##cmd##_unpack((_src), &_name);  \
      _name;                                 \
   })
#define wddm_pack(_dst, cmd, name)                                 \
   for (struct ROGUE_##cmd name = { ROGUE_##cmd##_header },        \
                           *_loop_terminate = &name;               \
        _loop_terminate != NULL;                                   \
        ({                                                         \
           ROGUE_##cmd##_pack((_dst), &name);                      \
           _loop_terminate = NULL;                                 \
        }))

#include "win32/pvr_native_wddm_stream.h"

enum {
   FD_BASE = 0x40000000,
   FD_COUNT = 8192,
};

enum fd_kind {
   FD_FREE = 0,
   FD_DEVICE,
   FD_SYNC_FILE,
};

/* The completion of a job. Without a fence a sync object was never used. */
struct fence {
   bool valid;
   bool signaled;
   uint64_t seq;
};

struct fd_slot {
   enum fd_kind kind;
   struct fence fence;
   unsigned generation; /* adapter generation the descriptor was opened under */
};

struct sync_slot {
   bool used;
   struct fence fence;
};

struct bo {
   uint32_t handle;
   uint32_t mmu_flags;
   uint64_t size;
   void *map;
   unsigned map_count;
   bool cached; /* cached CPU mapping, kept coherent with pvr_native_os_sync_map() */
};

/*
 * A removed adapter of an earlier generation, kept until the last of its
 * device descriptors is closed (the screens on it are destroyed): then its
 * handle is closed, which lets the kernel tear the old adapter instance down
 * and give back its memory.
 */
struct old_generation {
   unsigned generation;
   uint32_t kernel_generation;      /* of the kernel device it was opened on; 0: unknown */
   SUNXI_WDDM_ADAPTER *adapter;     /* NULL: slot free */
   struct hash_table_u64 *bos;
   struct hash_table_u64 *maps;
   struct hash_table_u64 *free_lists;
};

#define OLD_GENERATIONS 8

static struct {
   SRWLOCK lock;
   SUNXI_WDDM_ADAPTER *adapter;
   /* Bumped when a removed adapter is replaced (see pvr_native_os_open):
    * descriptors from an older generation only get -ENODEV. */
   unsigned generation;
   uint32_t kernel_generation;
   struct old_generation old[OLD_GENERATIONS];
   SUNXI_GPU_ESC_DEV_QUERY query;
   struct pvr_device_info info;
   struct fd_slot fds[FD_COUNT];
   unsigned fd_next;
   struct sync_slot *syncs;
   unsigned sync_count;
   struct hash_table_u64 *bos;  /* GEM handle -> struct bo */
   struct hash_table_u64 *maps; /* CPU address -> struct bo */
   struct hash_table_u64 *free_lists; /* free list handle -> address space handle */
   uint32_t job_num;
   /* CPU addresses of buffers of a removed adapter that the driver has
    * unmapped, and that the kernel driver has not been told yet: see
    * dead_maps_flush(). */
   uintptr_t *dead_maps;
   unsigned dead_map_count, dead_map_capacity;
} g = { .lock = SRWLOCK_INIT };

/* Heaps of the 40-bit address space, as sunxi_gpu.sys lays them out. */
static const struct drm_pvr_heap wddm_heaps[DRM_PVR_HEAP_COUNT] = {
   [DRM_PVR_HEAP_GENERAL] = { UINT64_C(0x8000000000), UINT64_C(0x2000000000), 0, 12 },
   [DRM_PVR_HEAP_PDS_CODE_DATA] = { UINT64_C(0xda00000000), UINT64_C(0x100000000), 0, 12 },
   [DRM_PVR_HEAP_USC_CODE] = { UINT64_C(0xe000000000), UINT64_C(0x100000000), 0, 12 },
   [DRM_PVR_HEAP_RGNHDR] = { UINT64_C(0xdbf0000000), UINT64_C(0x10000000), 0, 12 },
   [DRM_PVR_HEAP_VIS_TEST] = { UINT64_C(0xf200000000), UINT64_C(0x00200000), 0, 12 },
   [DRM_PVR_HEAP_TRANSFER_FRAG] = { UINT64_C(0xe400000000), UINT64_C(0x400000000), 0, 12 },
};

static const struct drm_pvr_static_data_area wddm_static_areas[] = {
   { DRM_PVR_STATIC_DATA_AREA_FENCE, DRM_PVR_HEAP_GENERAL, 128, 0 },
   { DRM_PVR_STATIC_DATA_AREA_YUV_CSC, DRM_PVR_HEAP_GENERAL, 1024, 128 },
   { DRM_PVR_STATIC_DATA_AREA_VDM_SYNC, DRM_PVR_HEAP_PDS_CODE_DATA, 128, 0 },
   { DRM_PVR_STATIC_DATA_AREA_EOT, DRM_PVR_HEAP_PDS_CODE_DATA, 128, 128 },
   { DRM_PVR_STATIC_DATA_AREA_VDM_SYNC, DRM_PVR_HEAP_USC_CODE, 128, 0 },
};

static void trace(const char *format, ...)
{
   char line[256];
   va_list args;
   va_start(args, format);
   int used = snprintf(line, sizeof(line), "SUNXI_NATIVE[pid=%lu]: ", GetCurrentProcessId());
   vsnprintf(line + used, sizeof(line) - used, format, args);
   va_end(args);
   sunxi_trace_write(line);
}

int pvr_native_os_fprintf(FILE *stream, const char *format, ...)
{
   char line[512];
   va_list args;
   va_start(args, format);
   const int length = vsnprintf(line, sizeof(line), format, args);
   va_end(args);
   if (stream != stderr)
      return fputs(line, stream) < 0 ? -1 : length;
   trace("%s", line);
   return length;
}

/* Set once an escape reports that the current adapter is gone (driver
 * update, PnP restart). Screens on it then report a reset, so the D3D
 * frontend returns DEVICEREMOVED instead of out-of-memory (DWM fail-fasts on
 * that); the runtime's next adapter open gets a new adapter generation. */
static volatile LONG device_removed;

static int nt_errno(int32_t status)
{
   switch ((uint32_t)status) {
   case 0u:
      return 0;
   case 0xC00002B6u: /* STATUS_DEVICE_REMOVED */
   case 0xC01E0003u: /* STATUS_GRAPHICS_ADAPTER_WAS_RESET */
      if (!InterlockedExchange(&device_removed, 1))
         trace("pvr-native: adapter removed (0x%08x), reporting a device reset\n", (unsigned)status);
      return -ENODEV;
   case 0xC000000Du: /* STATUS_INVALID_PARAMETER */
      return -EINVAL;
   case 0xC000009Au: /* STATUS_INSUFFICIENT_RESOURCES */
   case 0xC0000017u: /* STATUS_NO_MEMORY */
      return -ENOMEM;
   case 0xC0000225u: /* STATUS_NOT_FOUND */
      return -ENOENT;
   case 0xC00000B5u: /* STATUS_IO_TIMEOUT */
      return -ETIME;
   default:
      return -EIO;
   }
}

static void lock(void)
{
   AcquireSRWLockExclusive(&g.lock);
}

static void unlock(void)
{
   ReleaseSRWLockExclusive(&g.lock);
}

void *pvr_native_os_memmem(const void *haystack, size_t haystack_len, const void *needle,
                           size_t needle_len)
{
   if (!needle_len)
      return (void *)haystack;
   for (const uint8_t *at = haystack; haystack_len >= needle_len; at++, haystack_len--) {
      if (!memcmp(at, needle, needle_len))
         return (void *)at;
   }
   return NULL;
}

static int64_t now_ns(void)
{
   static LARGE_INTEGER frequency;
   LARGE_INTEGER counter;
   if (!frequency.QuadPart)
      QueryPerformanceFrequency(&frequency);
   QueryPerformanceCounter(&counter);
   return counter.QuadPart / frequency.QuadPart * 1000000000 +
          counter.QuadPart % frequency.QuadPart * 1000000000 / frequency.QuadPart;
}

/* Every clock is the monotonic one: the driver only measures intervals and
 * builds the deadlines of DRM_IOCTL_SYNCOBJ_WAIT, which are compared with
 * now_ns(). */
int pvr_native_os_clock_gettime(UNUSED int clock, struct timespec *now)
{
   const int64_t ns = now_ns();
   now->tv_sec = ns / 1000000000;
   now->tv_nsec = ns % 1000000000;
   return 0;
}

/* One step of a wait: yield first, a job often completes within a millisecond. */
static void wait_step(unsigned *steps)
{
   if ((*steps)++ < 64)
      SwitchToThread();
   else
      Sleep(1);
}

/* True once the job behind seq has completed. A failed query means the
 * adapter is gone; nothing will complete later, so do not wait for it. */
static bool fence_query(uint64_t seq)
{
   uint64_t completed = 0;
   bool signaled = false;
   /* A removed adapter completes nothing more: report done, never wait. */
   if (!seq || !g.adapter || InterlockedCompareExchange(&device_removed, 0, 0) ||
       SunxiWddmFenceQuery(g.adapter, seq, &completed, &signaled) < 0)
      return true;
   return signaled;
}

/* See win32/pvr_native_win32.h. */
int pvr_native_os_scanout_bind(uint64_t key, uint32_t handle, uint32_t width, uint32_t height,
                               uint32_t pitch)
{
   lock();
   SUNXI_WDDM_ADAPTER *adapter = g.adapter;
   unlock();
   if (!adapter || InterlockedCompareExchange(&device_removed, 0, 0))
      return -ENODEV;
   uint32_t on_screen = 0;
   const int32_t status = SunxiWddmScanoutBind(adapter, key, handle, width, height, pitch, &on_screen);
   static volatile long logged;
   if (status && InterlockedIncrement(&logged) <= 8)
      trace("scan-out of key 0x%llx from buffer %u: NTSTATUS 0x%08x\n", (unsigned long long)key, handle,
            (unsigned)status);
   if (status)
      return nt_errno(status);
   return !handle && on_screen ? 1 : 0;
}

/* One step of a wait for jobs, of which seq is the oldest one still running
 * (0: none is known, for example nothing was submitted yet). The kernel
 * driver wakes this thread from the GPU interrupt when that job completes;
 * it returns after a few tens of milliseconds at the latest, and the caller
 * looks at everything again. */
/* For pvr_native_os_stats(): jobs sent, waits for jobs (each of one or more
 * steps), the time in those steps and how many of them slept in the kernel
 * driver. */
static int64_t stat_jobs, stat_waits, stat_wait_ns, stat_kernel_waits;

void pvr_native_os_stats(uint64_t stats[4])
{
   stats[0] = (uint64_t)p_atomic_read(&stat_jobs);
   stats[1] = (uint64_t)p_atomic_read(&stat_waits);
   stats[2] = (uint64_t)p_atomic_read(&stat_wait_ns) / 1000;
   stats[3] = (uint64_t)p_atomic_read(&stat_kernel_waits);
}

static void wait_fence_step_untimed(uint64_t seq, int64_t deadline_ns, unsigned *steps);

static void wait_fence_step(uint64_t seq, int64_t deadline_ns, unsigned *steps)
{
   if (!*steps)
      p_atomic_inc(&stat_waits);
   const int64_t before = now_ns();
   wait_fence_step_untimed(seq, deadline_ns, steps);
   p_atomic_add(&stat_wait_ns, now_ns() - before);
}

static void wait_fence_step_untimed(uint64_t seq, int64_t deadline_ns, unsigned *steps)
{
   uint64_t completed = 0;
   bool signaled = false;
   if (!seq) {
      wait_step(steps);
      return;
   }
   /* A small job completes sooner than a kernel wait and its wake-up take.
    * The caller looks at the fence (one escape) around every step: let it
    * look a few times before this thread goes to the kernel driver to be
    * woken by the interrupt. */
   if (*steps < 8) {
      (*steps)++;
      SwitchToThread();
      return;
   }
   int64_t ms = SUNXI_GPU_FENCE_WAIT_MAX_MS;
   if (deadline_ns != INT64_MAX)
      ms = CLAMP((deadline_ns - now_ns() + 999999) / 1000000, 1, (int64_t)SUNXI_GPU_FENCE_WAIT_MAX_MS);
   p_atomic_inc(&stat_kernel_waits);
   if (SunxiWddmFenceWaitOnce(g.adapter, seq, (uint32_t)ms, &completed, &signaled) < 0)
      wait_step(steps);
}

/* ---- File descriptors ---- */

static struct fd_slot *fd_slot(int fd, enum fd_kind kind)
{
   if (fd < FD_BASE || fd >= FD_BASE + FD_COUNT || g.fds[fd - FD_BASE].kind != kind)
      return NULL;
   return &g.fds[fd - FD_BASE];
}

static bool fd_is_ours(int fd)
{
   return fd >= FD_BASE && fd < FD_BASE + FD_COUNT;
}

/* Caller holds the lock. */
static int fd_alloc(enum fd_kind kind, struct fence fence)
{
   for (unsigned i = 0; i < FD_COUNT; i++) {
      unsigned index = (g.fd_next + i) % FD_COUNT;
      if (g.fds[index].kind == FD_FREE) {
         g.fds[index] = (struct fd_slot){ .kind = kind, .fence = fence, .generation = g.generation };
         g.fd_next = index + 1;
         return FD_BASE + (int)index;
      }
   }
   return -EMFILE;
}

/* Caller holds the lock. The device descriptors open on a generation. */
static unsigned generation_fds(unsigned generation)
{
   unsigned count = 0;
   for (unsigned i = 0; i < FD_COUNT; i++)
      count += g.fds[i].kind == FD_DEVICE && g.fds[i].generation == generation;
   return count;
}

/* Caller holds the lock. Takes an old generation that no descriptor uses
 * any more out of g.old; the caller closes it with release_old_generation. */
static bool take_unused_old_generation(unsigned generation, struct old_generation *out)
{
   for (unsigned i = 0; i < OLD_GENERATIONS; i++) {
      if (g.old[i].adapter && g.old[i].generation == generation && !generation_fds(generation)) {
         *out = g.old[i];
         memset(&g.old[i], 0, sizeof(g.old[i]));
         return true;
      }
   }
   return false;
}

/*
 * When the device stops, the kernel driver leaves the buffers that this
 * process has mapped in place, memory included: the process could still be
 * writing through the mappings. Once the driver unmaps one (the application
 * has destroyed what was in it), nothing touches it any more and the kernel
 * driver can take it away. That needs an adapter that is alive, so the
 * address waits here until there is one. Applications keep adapters and
 * devices of a removed generation for as long as they like (Explorer never
 * closes the adapter), so waiting for the whole generation to go is not
 * enough: a desktop session kept 285 MB per device restart.
 */
static void dead_map_add_locked(void *addr)
{
   if (g.dead_map_count == g.dead_map_capacity) {
      const unsigned capacity = g.dead_map_capacity ? g.dead_map_capacity * 2 : 256;
      uintptr_t *maps = realloc(g.dead_maps, capacity * sizeof(*maps));
      if (!maps)
         return; /* stays with the kernel driver until the process exits */
      g.dead_maps = maps;
      g.dead_map_capacity = capacity;
   }
   g.dead_maps[g.dead_map_count++] = (uintptr_t)addr;
}

static void dead_maps_flush(void)
{
   lock();
   SUNXI_WDDM_ADAPTER *adapter = InterlockedCompareExchange(&device_removed, 0, 0) ? NULL : g.adapter;
   uintptr_t *maps = NULL;
   unsigned count = 0;
   if (adapter && g.dead_map_count) {
      maps = g.dead_maps;
      count = g.dead_map_count;
      g.dead_maps = NULL;
      g.dead_map_count = g.dead_map_capacity = 0;
   }
   unlock();
   if (!count)
      return;
   uint64_t total = 0;
   unsigned done = 0;
   int32_t status = 0;
   for (unsigned i = 0; i < count; i++) {
      uint64_t released = 0;
      status = SunxiWddmOrphanRelease(adapter, 0, maps[i], NULL, &released);
      if (status)
         break;
      total += released;
      done += released != 0;
   }
   free(maps);
   static volatile long flushes;
   const long n = InterlockedIncrement(&flushes);
   if (n <= 16 || !(n & 255) || status)
      trace("pvr-native: %u unmapped buffers of a removed adapter: %u released, %llu KiB, NTSTATUS 0x%08x (#%ld)\n",
            count, done, (unsigned long long)(total >> 10), (unsigned)status, n);
}

static void release_old_generation(struct old_generation *old)
{
   /* No escapes on the removed adapter (they can block while the kernel
    * stops it); closing the handle frees what the generation still had. */
   trace("pvr-native: closing the removed adapter of generation %u\n", old->generation);
   hash_table_u64_foreach(old->bos, entry)
      free(entry.data);
   _mesa_hash_table_u64_destroy(old->bos);
   _mesa_hash_table_u64_destroy(old->maps);
   _mesa_hash_table_u64_destroy(old->free_lists);
   SunxiWddmCloseAdapter(old->adapter);

   /* The kernel driver left this generation's buffers mapped, and their
    * memory allocated, when the device stopped: this process could still
    * have been writing through the mappings. Nothing of it does any more
    * (the last descriptor of the generation is closed), so have them
    * unmapped and freed, through the adapter that is alive now. Without
    * that the memory stays until the process exits (210 MB per device
    * restart for a desktop session). */
   if (!old->kernel_generation)
      return;
   lock();
   SUNXI_WDDM_ADAPTER *adapter = InterlockedCompareExchange(&device_removed, 0, 0) ? NULL : g.adapter;
   unlock();
   if (!adapter)
      return;
   uint64_t released = 0;
   const int32_t status = SunxiWddmOrphanRelease(adapter, old->kernel_generation, 0, NULL, &released);
   trace("pvr-native: generation %u (kernel %u): %llu KiB released, NTSTATUS 0x%08x\n", old->generation,
         old->kernel_generation, (unsigned long long)(released >> 10), (unsigned)status);
}

bool pvr_native_os_device_removed(int fd)
{
   lock();
   const bool old = fd_is_ours(fd) && g.fds[fd - FD_BASE].kind == FD_DEVICE &&
                    g.fds[fd - FD_BASE].generation != g.generation;
   unlock();
   return old || InterlockedCompareExchange(&device_removed, 0, 0) != 0;
}

int pvr_native_os_open(void)
{
   lock();
   struct old_generation unused = { 0 };
   if (g.adapter && InterlockedCompareExchange(&device_removed, 0, 0)) {
      /* The adapter was removed: start a new generation on a fresh one.
       * The old one is kept until its screens close their descriptors
       * (pvr_native_os_close); their ioctls are refused from now on. */
      trace("pvr-native: replacing the removed adapter (generation %u)\n", g.generation + 1);
      const struct old_generation old = {
         .generation = g.generation, .kernel_generation = g.kernel_generation, .adapter = g.adapter,
         .bos = g.bos, .maps = g.maps, .free_lists = g.free_lists,
      };
      if (!generation_fds(g.generation)) {
         unused = old;
      } else {
         unsigned i = 0;
         while (i < OLD_GENERATIONS && g.old[i].adapter)
            i++;
         if (i < OLD_GENERATIONS)
            g.old[i] = old;
         else
            trace("pvr-native: too many removed adapters in use, leaking generation %u\n", g.generation);
      }
      g.adapter = NULL;
      g.bos = g.maps = g.free_lists = NULL;
      g.generation++;
      InterlockedExchange(&device_removed, 0);
   }
   if (!g.adapter) {
      SUNXI_GPU_ESC_DEV_QUERY query;
      memset(&query, 0, sizeof(query));
      SUNXI_WDDM_ADAPTER *adapter = SunxiWddmOpenAdapter(&query);
      if (!adapter || !query.fw_booted || pvr_device_info_init(&g.info, query.bvnc)) {
         trace("no usable adapter (adapter=%p fw_booted=%u bvnc=0x%llx)\n", (void *)adapter,
               adapter ? query.fw_booted : 0u, adapter ? (unsigned long long)query.bvnc : 0ull);
         if (adapter)
            SunxiWddmCloseAdapter(adapter);
         unlock();
         if (unused.adapter)
            release_old_generation(&unused);
         errno = ENODEV;
         return -1;
      }
      g.query = query;
      g.bos = _mesa_hash_table_u64_create(NULL);
      g.maps = _mesa_hash_table_u64_create(NULL);
      g.free_lists = _mesa_hash_table_u64_create(NULL);
      g.adapter = adapter;
      /* Which lifetime of the kernel device the buffers made from now on
       * belong to (0 with a kernel driver before 1.0.0.143, which does not
       * keep them either). See release_old_generation. */
      g.kernel_generation = 0;
      (void)SunxiWddmOrphanRelease(adapter, 0, 0, &g.kernel_generation, NULL);
   }
   int fd = fd_alloc(FD_DEVICE, (struct fence){ 0 });
   unlock();
   dead_maps_flush();
   if (unused.adapter)
      release_old_generation(&unused);
   if (fd < 0) {
      errno = -fd;
      return -1;
   }
   return fd;
}

int pvr_native_os_close(int fd)
{
   if (!fd_is_ours(fd))
      return _close(fd);
   lock();
   struct fd_slot *slot = &g.fds[fd - FD_BASE];
   const bool open = slot->kind != FD_FREE;
   const bool device = slot->kind == FD_DEVICE;
   const unsigned generation = slot->generation;
   slot->kind = FD_FREE;
   struct old_generation old;
   const bool release = device && generation != g.generation &&
                        take_unused_old_generation(generation, &old);
   unlock();
   if (release)
      release_old_generation(&old);
   if (!open) {
      errno = EBADF;
      return -1;
   }
   return 0;
}

int pvr_native_os_fcntl(int fd, int cmd, UNUSED int arg)
{
   if (cmd != F_DUPFD_CLOEXEC) {
      errno = EINVAL;
      return -1;
   }
   if (!fd_is_ours(fd))
      return _dup(fd);
   lock();
   const struct fd_slot slot = g.fds[fd - FD_BASE];
   int copy = slot.kind == FD_FREE ? -EBADF : fd_alloc(slot.kind, slot.fence);
   if (copy >= 0)
      g.fds[copy - FD_BASE].generation = slot.generation; /* a copy stays on its generation */
   unlock();
   if (copy < 0) {
      errno = -copy;
      return -1;
   }
   return copy;
}

/* True when the sync file has signaled; otherwise *pending is lowered to the
 * sequence number of its job if that is older. */
static bool sync_file_ready(int fd, bool *valid, uint64_t *pending)
{
   lock();
   struct fd_slot *slot = fd_slot(fd, FD_SYNC_FILE);
   const struct fence fence = slot ? slot->fence : (struct fence){ 0 };
   const bool old = slot && slot->generation != g.generation;
   unlock();
   *valid = slot != NULL;
   if (!slot)
      return false;
   /* A fence of an older adapter generation is not comparable with the
    * sequence numbers of the current one. */
   if (fence.signaled || !fence.valid || old)
      return true;
   if (!fence_query(fence.seq)) {
      if (!*pending || fence.seq < *pending)
         *pending = fence.seq;
      return false;
   }
   lock();
   slot = fd_slot(fd, FD_SYNC_FILE);
   if (slot && slot->fence.seq == fence.seq)
      slot->fence.signaled = true;
   unlock();
   return true;
}

int pvr_native_os_poll(struct pvr_native_os_pollfd *fds, unsigned count, int timeout_ms)
{
   const int64_t deadline = timeout_ms < 0 ? INT64_MAX : now_ns() + (int64_t)timeout_ms * 1000000;
   unsigned steps = 0;
   for (;;) {
      int ready = 0;
      uint64_t pending = 0;
      for (unsigned i = 0; i < count; i++) {
         fds[i].revents = 0;
         if (fds[i].fd < 0)
            continue;
         bool valid;
         if (sync_file_ready(fds[i].fd, &valid, &pending))
            fds[i].revents = fds[i].events & POLLIN;
         else if (!valid)
            fds[i].revents = POLLNVAL;
         if (fds[i].revents)
            ready++;
      }
      if (ready || now_ns() >= deadline)
         return ready;
      wait_fence_step(pending, deadline, &steps);
   }
}

int pvr_native_os_ppoll(struct pvr_native_os_pollfd *fds, unsigned count,
                        const struct timespec *timeout, UNUSED const void *sigmask)
{
   int timeout_ms = -1;
   if (timeout) {
      const int64_t ms = (int64_t)timeout->tv_sec * 1000 + (timeout->tv_nsec + 999999) / 1000000;
      timeout_ms = (int)MIN2(ms, INT32_MAX);
   }
   return pvr_native_os_poll(fds, count, timeout_ms);
}

/* ---- Sync objects ---- */

/* Caller holds the lock. */
static struct sync_slot *sync_slot(uint32_t handle)
{
   if (!handle || handle > g.sync_count || !g.syncs[handle - 1].used)
      return NULL;
   return &g.syncs[handle - 1];
}

static bool sync_read(uint32_t handle, struct fence *fence)
{
   lock();
   const struct sync_slot *slot = sync_slot(handle);
   if (slot)
      *fence = slot->fence;
   unlock();
   return slot != NULL;
}

static void sync_write(uint32_t handle, struct fence fence)
{
   lock();
   struct sync_slot *slot = sync_slot(handle);
   if (slot)
      slot->fence = fence;
   unlock();
}

/* Remember that the job behind seq has completed. */
static void sync_mark_signaled(uint32_t handle, uint64_t seq)
{
   lock();
   struct sync_slot *slot = sync_slot(handle);
   if (slot && slot->fence.valid && slot->fence.seq == seq)
      slot->fence.signaled = true;
   unlock();
}

static int syncobj_create(struct drm_syncobj_create *args)
{
   const struct fence fence = {
      .valid = (args->flags & DRM_SYNCOBJ_CREATE_SIGNALED) != 0,
      .signaled = true,
   };
   lock();
   unsigned index = 0;
   while (index < g.sync_count && g.syncs[index].used)
      index++;
   if (index == g.sync_count) {
      const unsigned count = g.sync_count ? g.sync_count * 2 : 256;
      struct sync_slot *syncs = realloc(g.syncs, count * sizeof(*syncs));
      if (!syncs) {
         unlock();
         return -ENOMEM;
      }
      memset(&syncs[g.sync_count], 0, (count - g.sync_count) * sizeof(*syncs));
      g.syncs = syncs;
      g.sync_count = count;
   }
   g.syncs[index] = (struct sync_slot){ .used = true, .fence = fence };
   unlock();
   args->handle = index + 1;
   return 0;
}

static int syncobj_destroy(const struct drm_syncobj_destroy *args)
{
   lock();
   struct sync_slot *slot = sync_slot(args->handle);
   if (slot)
      slot->used = false;
   unlock();
   return slot ? 0 : -ENOENT;
}

static int syncobj_wait(struct drm_syncobj_wait *args)
{
   const uint32_t *handles = (const uint32_t *)(uintptr_t)args->handles;
   const bool all = (args->flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL) != 0;
   const bool for_submit = (args->flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT) != 0;
   if (!args->count_handles)
      return -EINVAL;

   unsigned steps = 0;
   for (;;) {
      unsigned signaled = 0;
      uint64_t pending = 0;
      bool unsubmitted = false;
      for (unsigned i = 0; i < args->count_handles; i++) {
         struct fence fence;
         if (!sync_read(handles[i], &fence))
            return -ENOENT;
         if (!fence.valid) {
            if (!for_submit)
               return -EINVAL;
            unsubmitted = true;
            continue;
         }
         if (!fence.signaled) {
            if (!fence_query(fence.seq)) {
               if (!pending || fence.seq < pending)
                  pending = fence.seq;
               continue;
            }
            sync_mark_signaled(handles[i], fence.seq);
         }
         if (!signaled++)
            args->first_signaled = i;
      }
      if (signaled == args->count_handles || (!all && signaled))
         return 0;
      if (args->timeout_nsec <= 0 || now_ns() >= args->timeout_nsec)
         return -ETIME;
      /* A sync object without a job yet gets one from another thread: the
       * kernel knows nothing about that, so keep looking. */
      wait_fence_step(unsubmitted ? 0 : pending, args->timeout_nsec, &steps);
   }
}

static int syncobj_export(struct drm_syncobj_handle *args)
{
   if (!(args->flags & DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE))
      return -EOPNOTSUPP;
   lock();
   const struct sync_slot *slot = sync_slot(args->handle);
   int fd = !slot ? -ENOENT : !slot->fence.valid ? -EINVAL : fd_alloc(FD_SYNC_FILE, slot->fence);
   unlock();
   if (fd < 0)
      return fd;
   args->fd = fd;
   return 0;
}

static int syncobj_import(const struct drm_syncobj_handle *args)
{
   if (!(args->flags & DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE))
      return -EOPNOTSUPP;
   lock();
   const struct fd_slot *file = fd_slot(args->fd, FD_SYNC_FILE);
   struct sync_slot *slot = sync_slot(args->handle);
   if (file && slot)
      slot->fence = file->fence;
   unlock();
   return !file ? -EBADF : !slot ? -ENOENT : 0;
}

/* ---- Device queries ---- */

static uint32_t wddm_num_phantoms(void)
{
   return DIV_ROUND_UP(PVR_GET_FEATURE_VALUE(&g.info, num_clusters, 1U), 4U);
}

static uint32_t wddm_common_store_partition_space_size(void)
{
   const uint32_t max_partitions = PVR_GET_FEATURE_VALUE(&g.info, max_partitions, 0U);
   const uint32_t tile_size_x = PVR_GET_FEATURE_VALUE(&g.info, tile_size_x, 0U);
   const uint32_t tile_size_y = PVR_GET_FEATURE_VALUE(&g.info, tile_size_y, 0U);

   if (tile_size_x == 16U && tile_size_y == 16U) {
      return tile_size_x * tile_size_y * max_partitions *
             PVR_GET_FEATURE_VALUE(&g.info, usc_min_output_registers_per_pix, 0U);
   }
   return max_partitions * 1024U;
}

static uint32_t wddm_common_store_alloc_region_size(void)
{
   const uint32_t common_store_size_in_dwords =
      PVR_GET_FEATURE_VALUE(&g.info, common_store_size_in_dwords, 512U * 4U * 4U);
   uint32_t alloc_region_size =
      common_store_size_in_dwords - (256U * 4U) - wddm_common_store_partition_space_size();

   if (PVR_HAS_QUIRK(&g.info, 44079))
      return MIN2((768U * 4U * 4U) - (256U * 4U), alloc_region_size);
   return alloc_region_size;
}

static uint32_t wddm_max_coeffs(void)
{
   uint32_t max_coeff_additional_portion = ROGUE_MAX_VERTEX_SHARED_REGISTERS;
   uint32_t pending_allocation_shared_regs = 2U * 1024U;
   uint32_t pending_allocation_coeff_regs = 0U;
   const uint32_t tiles_in_flight = PVR_GET_FEATURE_VALUE(&g.info, isp_max_tiles_in_flight, 0U);
   const uint32_t max_coeff_pixel_portion =
      DIV_ROUND_UP(tiles_in_flight, wddm_num_phantoms()) * ROGUE_MAX_PIXEL_SHARED_REGISTERS;

   if (PVR_HAS_QUIRK(&g.info, 48492) && !PVR_HAS_FEATURE(&g.info, compute_overlap))
      pending_allocation_coeff_regs = 2U * 1024U;
   if (PVR_HAS_ENHANCEMENT(&g.info, 38748))
      pending_allocation_shared_regs = 0U;
   if (PVR_HAS_ENHANCEMENT(&g.info, 38020))
      max_coeff_additional_portion += ROGUE_MAX_COMPUTE_SHARED_REGISTERS;

   return wddm_common_store_alloc_region_size() + pending_allocation_coeff_regs -
          (max_coeff_pixel_portion + max_coeff_additional_portion + pending_allocation_shared_regs);
}

static uint32_t wddm_cdm_max_local_mem_size_regs(void)
{
   uint32_t available_coeffs_in_dwords = wddm_max_coeffs();
   if (PVR_HAS_QUIRK(&g.info, 48492) && PVR_HAS_FEATURE(&g.info, roguexe) &&
       !PVR_HAS_FEATURE(&g.info, compute_overlap))
      available_coeffs_in_dwords -= ROGUE_CSRM_LINE_SIZE_IN_DWORDS * 2U;
   return MIN2(available_coeffs_in_dwords, ROGUE_MAX_PER_KERNEL_LOCAL_MEM_SIZE_REGS);
}

/* Copy a query result the way the DRM driver does: as much as fits. */
static int query_out(struct drm_pvr_ioctl_dev_query_args *args, const void *data, uint32_t size)
{
   memcpy((void *)(uintptr_t)args->pointer, data, MIN2(args->size, size));
   args->size = size;
   return 0;
}

static int query_array(struct drm_pvr_ioctl_dev_query_args *args, const void *items,
                       uint32_t item_size, uint32_t item_count)
{
   struct drm_pvr_obj_array array = { 0 };
   memcpy(&array, (const void *)(uintptr_t)args->pointer, MIN2(args->size, sizeof(array)));
   if (!array.array) {
      array.count = item_count;
      array.stride = item_size;
   } else {
      array.count = MIN2(array.count, item_count);
      for (uint32_t i = 0; i < array.count; i++) {
         memcpy((uint8_t *)(uintptr_t)array.array + (size_t)i * array.stride,
                (const uint8_t *)items + (size_t)i * item_size, MIN2(array.stride, item_size));
      }
   }
   return query_out(args, &array, sizeof(array));
}

static int dev_query(struct drm_pvr_ioctl_dev_query_args *args)
{
   switch (args->type) {
   case DRM_PVR_DEV_QUERY_GPU_INFO_GET: {
      const struct drm_pvr_dev_query_gpu_info info = {
         .gpu_id = g.query.bvnc,
         .num_phantoms = wddm_num_phantoms(),
      };
      if (!args->pointer) {
         args->size = sizeof(info);
         return 0;
      }
      return query_out(args, &info, sizeof(info));
   }
   case DRM_PVR_DEV_QUERY_RUNTIME_INFO_GET: {
      uint32_t min_pages = 50u;
      if (PVR_HAS_FEATURE(&g.info, roguexe))
         min_pages = PVR_HAS_QUIRK(&g.info, 66011) ? 40u : 25u;
      const struct drm_pvr_dev_query_runtime_info info = {
         .free_list_min_pages = min_pages,
         .free_list_max_pages = 0x80000u,
         .common_store_alloc_region_size = wddm_common_store_alloc_region_size(),
         .common_store_partition_space_size = wddm_common_store_partition_space_size(),
         .max_coeffs = wddm_max_coeffs(),
         .cdm_max_local_mem_size_regs = wddm_cdm_max_local_mem_size_regs(),
      };
      if (!args->pointer) {
         args->size = sizeof(info);
         return 0;
      }
      return query_out(args, &info, sizeof(info));
   }
   case DRM_PVR_DEV_QUERY_HEAP_INFO_GET:
      if (!args->pointer) {
         args->size = sizeof(struct drm_pvr_dev_query_heap_info);
         return 0;
      }
      return query_array(args, wddm_heaps, sizeof(wddm_heaps[0]), ARRAY_SIZE(wddm_heaps));
   case DRM_PVR_DEV_QUERY_STATIC_DATA_AREAS_GET:
      if (!args->pointer) {
         args->size = sizeof(struct drm_pvr_dev_query_static_data_areas);
         return 0;
      }
      return query_array(args, wddm_static_areas, sizeof(wddm_static_areas[0]),
                         ARRAY_SIZE(wddm_static_areas));
   default:
      /* Timestamps and the Expej sync object extension. */
      return -EINVAL;
   }
}

/* ---- Buffers and address spaces ---- */

static int bo_create(struct drm_pvr_ioctl_create_bo_args *args)
{
   if (!args->size ||
       (args->flags & ~(DRM_PVR_BO_FLAGS_MASK | PVR_NATIVE_BO_CPU_CACHED | PVR_NATIVE_BO_CONTIGUOUS)))
      return -EINVAL;
   struct bo *bo = calloc(1, sizeof(*bo));
   if (!bo)
      return -ENOMEM;

   const bool bypass = (args->flags & DRM_PVR_BO_BYPASS_DEVICE_CACHE) != 0;
   /* A cached CPU mapping: the owner calls pvr_native_os_sync_map() around
    * its CPU accesses (sunxi_gpu_uapi.h, SUNXI_GPU_BO_FLAG_CPU_CACHED). */
   bo->cached = !bypass && (args->flags & PVR_NATIVE_BO_CPU_CACHED) != 0;
   uint64_t phys = 0;
   /* For the display engine: one run of pages, below 4 GiB (its primary
    * plane has only ever been given such addresses). A kernel driver before
    * 1.0.0.155 ignores the flag; binding the buffer for scan-out fails then. */
   const uint32_t contiguous = (args->flags & PVR_NATIVE_BO_CONTIGUOUS) && !bypass ?
      SUNXI_GPU_BO_FLAG_CONTIGUOUS | SUNXI_GPU_BO_FLAG_BELOW_4G : 0;
   int32_t status = SunxiWddmBoCreate(g.adapter, args->size,
                                      (bypass ? SUNXI_GPU_BO_FLAG_UNCACHED :
                                       bo->cached ? SUNXI_GPU_BO_FLAG_CPU_CACHED : SUNXI_GPU_BO_FLAG_WC) | contiguous,
                                      &bo->handle, &phys);
   if (status || !bo->handle) {
      trace("buffer of %llu bytes: NTSTATUS 0x%08x\n", (unsigned long long)args->size, (unsigned)status);
      free(bo);
      return status ? nt_errno(status) : -ENOMEM;
   }
   bo->size = args->size;
   if (bo->cached) {
      static volatile long created;
      const long n = InterlockedIncrement(&created);
      if (n <= 4 || !(n & 1023))
         trace("cached buffer #%ld: handle %u, %llu bytes\n", n, bo->handle, (unsigned long long)args->size);
   }
   if (bypass)
      bo->mmu_flags |= PVR_MMU_FLAG_SLC_BYPASS;
   if (args->flags & DRM_PVR_BO_PM_FW_PROTECT)
      bo->mmu_flags |= PVR_MMU_FLAG_PM_PROTECT;

   lock();
   _mesa_hash_table_u64_insert(g.bos, bo->handle, bo);
   unlock();
   args->handle = bo->handle;
   return 0;
}

static int bo_close(const struct drm_gem_close *args)
{
   lock();
   struct bo *bo = _mesa_hash_table_u64_search(g.bos, args->handle);
   if (bo) {
      _mesa_hash_table_u64_remove(g.bos, args->handle);
      if (bo->map)
         _mesa_hash_table_u64_remove(g.maps, (uintptr_t)bo->map);
   }
   unlock();
   if (!bo)
      return -ENOENT;
   if (bo->map)
      (void)SunxiWddmBoCpuUnmap(g.adapter, bo->handle);
   (void)SunxiWddmBoDestroy(g.adapter, bo->handle);
   free(bo);
   return 0;
}

static int bo_mmap_offset(struct drm_pvr_ioctl_get_bo_mmap_offset_args *args)
{
   lock();
   const bool found = _mesa_hash_table_u64_search(g.bos, args->handle) != NULL;
   unlock();
   if (!found)
      return -ENOENT;
   args->offset = (uint64_t)args->handle << 12;
   return 0;
}

void *pvr_native_os_mmap(UNUSED void *addr, size_t length, UNUSED int prot, UNUSED int flags,
                         int fd, int64_t offset)
{
   void *result = MAP_FAILED;
   lock();
   const struct fd_slot *slot = fd_slot(fd, FD_DEVICE);
   struct bo *bo = slot && slot->generation == g.generation && g.bos &&
                   !InterlockedCompareExchange(&device_removed, 0, 0) ?
                   _mesa_hash_table_u64_search(g.bos, (uint64_t)offset >> 12) : NULL;
   if (!bo || length > bo->size) {
      errno = EINVAL;
   } else if (bo->map) {
      bo->map_count++;
      result = bo->map;
   } else {
      void *map = NULL;
      int32_t status = SunxiWddmBoCpuMap(g.adapter, bo->handle, &map);
      if (status || !map) {
         trace("map of buffer %u: NTSTATUS 0x%08x\n", bo->handle, (unsigned)status);
         errno = ENOMEM;
      } else {
         bo->map = map;
         bo->map_count = 1;
         _mesa_hash_table_u64_insert(g.maps, (uintptr_t)map, bo);
         result = map;
      }
   }
   unlock();
   return result;
}

/* CPU cache maintenance of a mapping of a buffer created with
 * PVR_NATIVE_BO_CPU_CACHED: dirty lines reach the memory and the lines read
 * so far are dropped. Nothing to do for any other mapping. */
void pvr_native_os_sync_map(void *addr)
{
   lock();
   const struct bo *bo = g.maps ? _mesa_hash_table_u64_search(g.maps, (uintptr_t)addr) : NULL;
   const uint32_t handle = bo && bo->cached ? bo->handle : 0;
   SUNXI_WDDM_ADAPTER *adapter = g.adapter;
   unlock();
   if (!handle || InterlockedCompareExchange(&device_removed, 0, 0))
      return;
   LARGE_INTEGER before, after, frequency;
   QueryPerformanceCounter(&before);
   const int32_t status = SunxiWddmBoSync(adapter, handle, 0, 0);
   QueryPerformanceCounter(&after);
   static volatile long logged, synced;
   static volatile LONG64 ticks;
   const LONG64 total = InterlockedAdd64(&ticks, after.QuadPart - before.QuadPart);
   const long n = InterlockedIncrement(&synced);
   if (n <= 4 || !(n & 1023)) {
      QueryPerformanceFrequency(&frequency);
      trace("cache sync #%ld: buffer %u, NTSTATUS 0x%08x, %lld us, mean %lld us\n", n, handle, (unsigned)status,
            (long long)((after.QuadPart - before.QuadPart) * 1000000 / frequency.QuadPart),
            (long long)(total * 1000000 / frequency.QuadPart / n));
   }
   /* 0xC00000BB: a kernel driver before 1.0.0.142; the mapping is write-combined there. */
   if (status && (uint32_t)status != 0xC00000BBu && InterlockedIncrement(&logged) <= 8)
      trace("cache sync of buffer %u: NTSTATUS 0x%08x\n", handle, (unsigned)status);
}

int pvr_native_os_munmap(void *addr, UNUSED size_t length)
{
   lock();
   struct bo *bo = g.maps ? _mesa_hash_table_u64_search(g.maps, (uintptr_t)addr) : NULL;
   uint32_t unmap = 0;
   SUNXI_WDDM_ADAPTER *adapter = g.adapter;
   bool dead = false;
   if (bo && !--bo->map_count) {
      _mesa_hash_table_u64_remove(g.maps, (uintptr_t)addr);
      bo->map = NULL;
      /* No escape on a removed adapter: the kernel driver keeps the mapping
       * until it is told that nothing uses it (dead_maps_flush). */
      if (!InterlockedCompareExchange(&device_removed, 0, 0))
         unmap = bo->handle;
      else
         dead = true;
   }
   for (unsigned i = 0; !bo && i < OLD_GENERATIONS; i++) {
      if (!g.old[i].adapter)
         continue;
      bo = _mesa_hash_table_u64_search(g.old[i].maps, (uintptr_t)addr);
      if (bo && !--bo->map_count) {
         _mesa_hash_table_u64_remove(g.old[i].maps, (uintptr_t)addr);
         bo->map = NULL;
         dead = true;
      }
   }
   if (dead)
      dead_map_add_locked(addr);
   unlock();
   if (!bo) {
      errno = EINVAL;
      return -1;
   }
   if (unmap)
      (void)SunxiWddmBoCpuUnmap(adapter, unmap);
   if (dead)
      dead_maps_flush();
   return 0;
}

static int vm_map(const struct drm_pvr_ioctl_vm_map_args *args)
{
   lock();
   const struct bo *bo = _mesa_hash_table_u64_search(g.bos, args->handle);
   const uint32_t mmu_flags = bo ? bo->mmu_flags : 0;
   unlock();
   if (!bo)
      return -ENOENT;
   int32_t status = SunxiWddmVmMap(g.adapter, args->vm_context_handle, args->handle,
                                   args->device_addr, args->offset, args->size, mmu_flags);
   if (status) {
      trace("map of buffer %u at 0x%llx (%llu bytes): NTSTATUS 0x%08x\n", args->handle,
            (unsigned long long)args->device_addr, (unsigned long long)args->size, (unsigned)status);
   }
   return nt_errno(status);
}

static int context_create(struct drm_pvr_ioctl_create_context_args *args)
{
   uint32_t type;
   switch (args->type) {
   case DRM_PVR_CTX_TYPE_RENDER:
      type = 1u;
      break;
   case DRM_PVR_CTX_TYPE_COMPUTE:
      type = 2u;
      break;
   case DRM_PVR_CTX_TYPE_TRANSFER_FRAG:
      type = 4u;
      break;
   default:
      return -EINVAL;
   }
   const uint32_t priority = args->priority < 0 ? 0u : args->priority > 0 ? 2u : 1u;
   uint32_t handle = 0;
   /* sunxi_gpu.sys builds the context's static state itself. */
   int32_t status = SunxiWddmCtxCreate(g.adapter, args->vm_context_handle, type, priority, &handle);
   if (status || !handle) {
      trace("context of type %u: NTSTATUS 0x%08x\n", args->type, (unsigned)status);
      return status ? nt_errno(status) : -ENOMEM;
   }
   args->handle = handle;
   return 0;
}

static int free_list_create(struct drm_pvr_ioctl_create_free_list_args *args)
{
   SUNXI_GPU_ESC_FREELIST_CREATE request;
   memset(&request, 0, sizeof(request));
   request.vm_handle = args->vm_context_handle;
   request.init_pages = args->initial_num_pages;
   request.max_pages = args->max_num_pages;
   request.grow_pages = args->grow_num_pages;
   request.base_dev_addr = args->free_list_gpu_addr;
   int32_t status = SunxiWddmFreeListCreate(g.adapter, &request);
   if (status || !request.freelist_handle) {
      trace("free list of %u pages: NTSTATUS 0x%08x\n", args->max_num_pages, (unsigned)status);
      return status ? nt_errno(status) : -ENOMEM;
   }
   lock();
   _mesa_hash_table_u64_insert(g.free_lists, request.freelist_handle,
                               (void *)(uintptr_t)args->vm_context_handle);
   unlock();
   args->handle = request.freelist_handle;
   return 0;
}

static int free_list_destroy(const struct drm_pvr_ioctl_destroy_free_list_args *args)
{
   lock();
   _mesa_hash_table_u64_remove(g.free_lists, args->handle);
   unlock();
   return nt_errno(SunxiWddmFreeListDestroy(g.adapter, args->handle));
}

static uint64_t wddm_multisamplectl(uint32_t samples, bool y_flip)
{
   static const struct {
      uint8_t x[8];
      uint8_t y[8];
   } positions[4] = {
      { .x = { 8 }, .y = { 8 } },
      { .x = { 12, 4 }, .y = { 12, 4 } },
      { .x = { 6, 14, 2, 10 }, .y = { 2, 6, 10, 14 } },
      { .x = { 9, 7, 13, 5, 3, 1, 11, 15 }, .y = { 5, 11, 9, 3, 13, 7, 15, 1 } },
   };
   const unsigned idx = util_logbase2(samples);
   const uint8_t *x = positions[idx].x;
   const uint8_t *y = positions[idx].y;
   uint64_t value = 0;
#define SAMPLE_Y(i) (y_flip ? 16u - y[i] : y[i])
   wddm_pack (&value, CR_PPP_MULTISAMPLECTL, v) {
      if (samples >= 8) {
         v.msaa_x7 = x[7];
         v.msaa_x6 = x[6];
         v.msaa_x5 = x[5];
         v.msaa_x4 = x[4];
         v.msaa_y7 = SAMPLE_Y(7);
         v.msaa_y6 = SAMPLE_Y(6);
         v.msaa_y5 = SAMPLE_Y(5);
         v.msaa_y4 = SAMPLE_Y(4);
      }
      if (samples >= 4) {
         v.msaa_x3 = x[3];
         v.msaa_x2 = x[2];
         v.msaa_y3 = SAMPLE_Y(3);
         v.msaa_y2 = SAMPLE_Y(2);
      }
      if (samples >= 2) {
         v.msaa_x1 = x[1];
         v.msaa_y1 = SAMPLE_Y(1);
      }
      v.msaa_x0 = x[0];
      v.msaa_y0 = SAMPLE_Y(0);
   }
#undef SAMPLE_Y
   return value;
}

/* The register values of a render target; see pvr_arch_rt_mtile_info_init()
 * and the Vulkan driver's WDDM winsys. */
static int hwrt_create(struct drm_pvr_ioctl_create_hwrt_dataset_args *args)
{
   const struct pvr_device_info *info = &g.info;
   const uint32_t samples = args->samples;
   if (!args->width || !args->height || !util_is_power_of_two_nonzero(samples) || samples > 8)
      return -EINVAL;

   const uint32_t tiles_x = DIV_ROUND_UP(args->width, PVR_GET_FEATURE_VALUE(info, tile_size_x, 1));
   const uint32_t tiles_y = DIV_ROUND_UP(args->height, PVR_GET_FEATURE_VALUE(info, tile_size_y, 1));
   const bool simple = PVR_HAS_FEATURE(info, simple_internal_parameter_format);
   uint32_t mtile_x1, mtile_y1, x_tile_max, y_tile_max;
   if (simple) {
      /* 16 macrotiles, each a multiple of a 2x2 tile group. */
      mtile_x1 = DIV_ROUND_UP(tiles_x, 8) * 2;
      mtile_y1 = DIV_ROUND_UP(tiles_y, 8) * 2;
      x_tile_max = ALIGN_POT(tiles_x, 2) - 1;
      y_tile_max = ALIGN_POT(tiles_y, 2) - 1;
   } else {
      mtile_x1 = ALIGN_POT(DIV_ROUND_UP(tiles_x, 4), 4);
      mtile_y1 = ALIGN_POT(DIV_ROUND_UP(tiles_y, 4), 4);
      x_tile_max = tiles_x - 1;
      y_tile_max = tiles_y - 1;
   }

   const uint32_t spp = PVR_GET_FEATURE_VALUE(info, isp_samples_per_pixel, 1);
   uint32_t te_aa = 0, te_mtile1 = 0, te_mtile2 = 0, te_screen = 0, ppp_screen = 0, isp_mtile_size = 0;
   wddm_pack (&te_aa, CR_TE_AA, v) {
      if (spp == 1) {
         v.y = samples >= 2;
         v.x = samples >= 4;
      } else if (spp == 2) {
         v.x2 = samples >= 2;
         v.y = samples >= 4;
         v.x = samples >= 8;
      } else if (spp == 4) {
         v.x2 = samples >= 2;
         v.y2 = samples >= 4;
         v.y = samples >= 8;
      }
   }
   wddm_pack (&te_mtile1, CR_TE_MTILE1, v) {
      v.x1 = mtile_x1;
      if (!simple) {
         v.x2 = mtile_x1 * 2;
         v.x3 = mtile_x1 * 3;
      }
   }
   wddm_pack (&te_mtile2, CR_TE_MTILE2, v) {
      v.y1 = mtile_y1;
      if (!simple) {
         v.y2 = mtile_y1 * 2;
         v.y3 = mtile_y1 * 3;
      }
   }
   wddm_pack (&te_screen, CR_TE_SCREEN, v) {
      v.xmax = x_tile_max;
      v.ymax = y_tile_max;
   }
   wddm_pack (&ppp_screen, CR_PPP_SCREEN, v) {
      v.pixxmax = args->width - 1;
      v.pixymax = args->height - 1;
   }
   wddm_pack (&isp_mtile_size, CR_ISP_MTILE_SIZE, v) {
      v.x = mtile_x1;
      v.y = mtile_y1;
      if (spp == 1) {
         v.x <<= samples >= 4;
         v.y <<= samples >= 2;
      } else if (spp == 2) {
         v.x <<= samples >= 8;
         v.y <<= samples >= 4;
      } else if (spp == 4) {
         v.y <<= samples >= 8;
      }
   }

   SUNXI_GPU_ESC_HWRT_CREATE request;
   memset(&request, 0, sizeof(request));
   /* A render target lives in the address space of its free lists. */
   lock();
   request.vm_handle = (uint32_t)(uintptr_t)_mesa_hash_table_u64_search(
      g.free_lists, args->free_list_handles[PVR_DRM_HWRT_FREE_LIST_LOCAL]);
   unlock();
   if (!request.vm_handle)
      return -ENOENT;
   request.local_freelist_handle = args->free_list_handles[PVR_DRM_HWRT_FREE_LIST_LOCAL];
   request.global_freelist_handle = args->free_list_handles[PVR_DRM_HWRT_FREE_LIST_GLOBAL];
   request.max_rts = args->layers ? args->layers : 1u;
   request.screen_pixel_max = ppp_screen;
   request.multi_sample_ctl = wddm_multisamplectl(samples, false);
   request.flipped_multi_sample_ctl = wddm_multisamplectl(samples, true);
   request.tpc_stride = args->geom_data_args.tpc_stride;
   request.tpc_size = args->geom_data_args.tpc_size;
   request.te_screen = te_screen;
   request.mtile_stride = mtile_x1 * mtile_y1;
   request.teaa = te_aa;
   request.te_mtile1 = te_mtile1;
   request.te_mtile2 = te_mtile2;
   request.isp_merge_lower_x = args->isp_merge_lower_x;
   request.isp_merge_lower_y = args->isp_merge_lower_y;
   request.isp_merge_upper_x = args->isp_merge_upper_x;
   request.isp_merge_upper_y = args->isp_merge_upper_y;
   request.isp_merge_scale_x = args->isp_merge_scale_x;
   request.isp_merge_scale_y = args->isp_merge_scale_y;
   request.rgn_header_size = args->region_header_size;
   request.isp_mtile_size = isp_mtile_size;
   request.vheap_table_dev_addr = args->geom_data_args.vheap_table_dev_addr;
   request.tail_ptrs_dev_addr = args->geom_data_args.tpc_dev_addr;
   request.rtc_dev_addr = args->geom_data_args.rtc_dev_addr;
   for (unsigned i = 0; i < 2; i++) {
      request.pm_mlist_dev_addr[i] = args->rt_data_args[i].pm_mlist_dev_addr;
      request.macrotile_array_dev_addr[i] = args->rt_data_args[i].macrotile_array_dev_addr;
      request.rgn_header_dev_addr[i] = args->rt_data_args[i].region_header_dev_addr;
   }

   int32_t status = SunxiWddmHwrtCreate(g.adapter, &request);
   if (status || !request.hwrt_handle) {
      trace("render target %ux%u: NTSTATUS 0x%08x\n", args->width, args->height, (unsigned)status);
      return status ? nt_errno(status) : -ENOMEM;
   }
   args->handle = request.hwrt_handle;
   return 0;
}

/* ---- Jobs ---- */

static const struct drm_pvr_sync_op *job_sync_op(const struct drm_pvr_job *job, unsigned index)
{
   return (const struct drm_pvr_sync_op *)((const uint8_t *)(uintptr_t)job->sync_ops.array +
                                           (size_t)index * job->sync_ops.stride);
}

/*
 * What a group of jobs that becomes one job here has to wait for.
 *
 * sunxi_gpu.sys makes a job wait for one fence. Fences of different firmware
 * queues complete out of order, so with several of them pending, wait here
 * until everything up to the latest has completed (sunxi_gpu.sys counts
 * completion contiguously) and submit without a wait.
 */
static int jobs_wait_fence(const struct drm_pvr_job *const *jobs, unsigned count, uint64_t extra,
                           uint64_t *wait_fence)
{
   uint32_t own[16];
   unsigned own_count = 0;
   uint64_t first = 0, latest = 0;
   unsigned pending = 0; /* 0, 1, or 2 for several different fences */

   if (extra && !fence_query(extra)) {
      first = latest = extra;
      pending = 1;
   }
   for (unsigned j = 0; j < count; j++) {
      const struct drm_pvr_job *job = jobs[j];
      for (unsigned i = 0; i < job->sync_ops.count; i++) {
         const struct drm_pvr_sync_op *op = job_sync_op(job, i);
         if (op->flags & DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_MASK)
            return -EOPNOTSUPP;
         if (op->flags & DRM_PVR_SYNC_OP_FLAG_SIGNAL)
            continue;
         /* A sync object that an earlier job of the group signals. */
         bool internal = false;
         for (unsigned k = 0; k < own_count; k++)
            internal |= own[k] == op->handle;
         if (internal)
            continue;

         struct fence fence;
         if (!sync_read(op->handle, &fence))
            return -ENOENT;
         if (!fence.valid) {
            trace("job waits for sync object %u, which has no fence\n", op->handle);
            return -EINVAL;
         }
         if (fence.signaled)
            continue;
         if (fence_query(fence.seq)) {
            sync_mark_signaled(op->handle, fence.seq);
            continue;
         }
         if (!pending) {
            first = fence.seq;
            pending = 1;
         } else if (fence.seq != first) {
            pending = 2;
         }
         latest = MAX2(latest, fence.seq);
      }
      for (unsigned i = 0; i < job->sync_ops.count; i++) {
         const struct drm_pvr_sync_op *op = job_sync_op(job, i);
         if ((op->flags & DRM_PVR_SYNC_OP_FLAG_SIGNAL) && own_count < ARRAY_SIZE(own))
            own[own_count++] = op->handle;
      }
   }

   if (pending <= 1) {
      *wait_fence = latest;
      return 0;
   }
   uint64_t completed = 0;
   int32_t status = SunxiWddmFenceWait(g.adapter, latest, 5000u, &completed);
   if (status) {
      trace("wait for fence %llu (completed %llu): NTSTATUS 0x%08x\n", (unsigned long long)latest,
            (unsigned long long)completed, (unsigned)status);
      return -EIO;
   }
   *wait_fence = 0;
   return 0;
}

static void jobs_signal(const struct drm_pvr_job *const *jobs, unsigned count, uint64_t seq)
{
   const struct fence fence = { .valid = true, .signaled = seq == 0, .seq = seq };
   for (unsigned j = 0; j < count; j++) {
      for (unsigned i = 0; i < jobs[j]->sync_ops.count; i++) {
         const struct drm_pvr_sync_op *op = job_sync_op(jobs[j], i);
         if (op->flags & DRM_PVR_SYNC_OP_FLAG_SIGNAL)
            sync_write(op->handle, fence);
      }
   }
}

static const uint8_t *job_stream(const struct drm_pvr_job *job)
{
   return (const uint8_t *)(uintptr_t)job->cmd_stream;
}

static int submit(const SUNXI_GPU_ESC_SUBMIT *request, const void *command, const void *fragment,
                  uint64_t *signal_fence)
{
   int32_t status = SunxiWddmSubmit(g.adapter, request, command, fragment, signal_fence);
   p_atomic_inc(&stat_jobs);
   if (status) {
      trace("job for queue %u of context %u: NTSTATUS 0x%08x\n", request->dm, request->ctx_handle,
            (unsigned)status);
      return -EIO;
   }
   return 0;
}

/* Geometry, partial render and fragment of one render. sunxi_gpu.sys has no
 * partial render command, so the middle job only contributes its waits. */
static int submit_render(const struct drm_pvr_job *geometry, const struct drm_pvr_job *partial,
                         const struct drm_pvr_job *fragment)
{
   const uint32_t job_num = p_atomic_inc_return(&g.job_num);

   struct rogue_fwif_cmd_ta geometry_cmd;
   memset(&geometry_cmd, 0, sizeof(geometry_cmd));
   geometry_cmd.cmd_shared.cmn.frame_num = job_num;
   const uint8_t *stream = job_stream(geometry);
   uint32_t main_len = wddm_geometry_cmd_stream_load(&geometry_cmd, stream, geometry->cmd_stream_len);
   if (main_len < geometry->cmd_stream_len) {
      const uint32_t *ext = (const uint32_t *)(stream + main_len);
      if (pvr_csb_unpack(ext, KMD_STREAM_EXTHDR_GEOM0).has_brn49927)
         geometry_cmd.regs.tpu = ext[pvr_cmd_length(KMD_STREAM_EXTHDR_GEOM0)];
   }
   if (geometry->flags & DRM_PVR_SUBMIT_JOB_GEOM_CMD_FIRST)
      geometry_cmd.flags |= ROGUE_FWIF_TAFLAGS_FIRSTKICK;
   if (geometry->flags & DRM_PVR_SUBMIT_JOB_GEOM_CMD_LAST)
      geometry_cmd.flags |= ROGUE_FWIF_TAFLAGS_LASTKICK;
   if (geometry->flags & DRM_PVR_SUBMIT_JOB_GEOM_CMD_SINGLE_CORE)
      geometry_cmd.flags |= ROGUE_FWIF_TAFLAGS_SINGLE_CORE;

   struct rogue_fwif_cmd_3d fragment_cmd;
   memset(&fragment_cmd, 0, sizeof(fragment_cmd));
   fragment_cmd.cmd_shared.cmn.frame_num = job_num;
   stream = job_stream(fragment);
   main_len = wddm_fragment_cmd_stream_load(&fragment_cmd, stream, fragment->cmd_stream_len, &g.info);
   if (main_len < fragment->cmd_stream_len) {
      const uint32_t *ext = (const uint32_t *)(stream + main_len);
      if (pvr_csb_unpack(ext, KMD_STREAM_EXTHDR_FRAG0).has_brn49927)
         fragment_cmd.regs.tpu = ext[pvr_cmd_length(KMD_STREAM_EXTHDR_FRAG0)];
   }
   static const struct {
      uint32_t drm, firmware;
   } fragment_flags[] = {
      { DRM_PVR_SUBMIT_JOB_FRAG_CMD_SINGLE_CORE, ROGUE_FWIF_RENDERFLAGS_SINGLE_CORE },
      { DRM_PVR_SUBMIT_JOB_FRAG_CMD_DEPTHBUFFER, ROGUE_FWIF_RENDERFLAGS_DEPTHBUFFER },
      { DRM_PVR_SUBMIT_JOB_FRAG_CMD_STENCILBUFFER, ROGUE_FWIF_RENDERFLAGS_STENCILBUFFER },
      { DRM_PVR_SUBMIT_JOB_FRAG_CMD_PREVENT_CDM_OVERLAP, ROGUE_FWIF_RENDERFLAGS_PREVENT_CDM_OVERLAP },
      { DRM_PVR_SUBMIT_JOB_FRAG_CMD_SCRATCHBUFFER, ROGUE_FWIF_RENDERFLAGS_SPMSCRATCHBUFFER },
      { DRM_PVR_SUBMIT_JOB_FRAG_CMD_GET_VIS_RESULTS, ROGUE_FWIF_RENDERFLAGS_GETVISRESULTS },
      { DRM_PVR_SUBMIT_JOB_FRAG_CMD_DISABLE_PIXELMERGE, ROGUE_FWIF_RENDERFLAGS_DISABLE_PIXELMERGE },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(fragment_flags); i++) {
      if (fragment->flags & fragment_flags[i].drm)
         fragment_cmd.flags |= fragment_flags[i].firmware;
   }

   const struct drm_pvr_job *jobs[3] = { geometry };
   unsigned count = 1;
   if (partial)
      jobs[count++] = partial;
   jobs[count++] = fragment;

   SUNXI_GPU_ESC_SUBMIT request;
   memset(&request, 0, sizeof(request));
   request.ctx_handle = geometry->context_handle;
   request.dm = SunxiGpuDmGeom;
   request.hwrt_handle = geometry->hwrt.set_handle;
   request.hwrt_index = geometry->hwrt.data_index & 1u;
   request.ext_job_ref = job_num;
   request.flags = SUNXI_GPU_SUBMIT_FLAG_COMBINED_GEOM_FRAG;
   request.cmd_bytes = sizeof(geometry_cmd);
   request.frag_bytes = sizeof(fragment_cmd);
   int ret = jobs_wait_fence(jobs, count, 0, &request.wait_fence);
   if (ret)
      return ret;

   uint64_t seq = 0;
   ret = submit(&request, &geometry_cmd, &fragment_cmd, &seq);
   if (!ret)
      jobs_signal(jobs, count, seq);
   return ret;
}

static int submit_compute(const struct drm_pvr_job *job)
{
   if (job->flags & DRM_PVR_SUBMIT_JOB_COMPUTE_CMD_TIMESTAMP)
      return -EOPNOTSUPP;

   const uint32_t job_num = p_atomic_inc_return(&g.job_num);
   struct rogue_fwif_cmd_compute cmd;
   memset(&cmd, 0, sizeof(cmd));
   cmd.cmn.frame_num = job_num;
   const uint8_t *stream = job_stream(job);
   const uint32_t main_len = wddm_compute_cmd_stream_load(&cmd, stream, job->cmd_stream_len, &g.info);
   if (main_len < job->cmd_stream_len) {
      const uint32_t *ext = (const uint32_t *)(stream + main_len);
      if (pvr_csb_unpack(ext, KMD_STREAM_EXTHDR_COMPUTE0).has_brn49927)
         cmd.regs.tpu = ext[pvr_cmd_length(KMD_STREAM_EXTHDR_COMPUTE0)];
   }
   if (job->flags & DRM_PVR_SUBMIT_JOB_COMPUTE_CMD_PREVENT_ALL_OVERLAP)
      cmd.flags |= ROGUE_FWIF_COMPUTE_FLAG_PREVENT_ALL_OVERLAP;
   if (job->flags & DRM_PVR_SUBMIT_JOB_COMPUTE_CMD_SINGLE_CORE)
      cmd.flags |= ROGUE_FWIF_COMPUTE_FLAG_SINGLE_CORE;

   SUNXI_GPU_ESC_SUBMIT request;
   memset(&request, 0, sizeof(request));
   request.ctx_handle = job->context_handle;
   request.dm = SunxiGpuDmCdm;
   request.ext_job_ref = job_num;
   request.cmd_bytes = sizeof(cmd);
   int ret = jobs_wait_fence(&job, 1, 0, &request.wait_fence);
   if (ret)
      return ret;

   uint64_t seq = 0;
   ret = submit(&request, &cmd, NULL, &seq);
   if (!ret)
      jobs_signal(&job, 1, seq);
   return ret;
}

/* previous: the fence of the transfer job before this one in the same call;
 * the firmware runs them in order only when told to. */
static int submit_transfer(const struct drm_pvr_job *job, uint64_t previous, uint64_t *seq)
{
   const uint32_t job_num = p_atomic_inc_return(&g.job_num);
   struct rogue_fwif_cmd_transfer cmd;
   memset(&cmd, 0, sizeof(cmd));
   cmd.cmn.frame_num = job_num;
   wddm_transfer_cmd_stream_load(&cmd, job_stream(job), job->cmd_stream_len, &g.info);
   if (job->flags & DRM_PVR_SUBMIT_JOB_TRANSFER_CMD_SINGLE_CORE)
      cmd.flags |= ROGUE_FWIF_CMDTRANSFER_SINGLE_CORE;

   SUNXI_GPU_ESC_SUBMIT request;
   memset(&request, 0, sizeof(request));
   request.ctx_handle = job->context_handle;
   request.dm = SunxiGpuDmTq3d;
   request.ext_job_ref = job_num;
   request.cmd_bytes = sizeof(cmd);
   int ret = jobs_wait_fence(&job, 1, previous, &request.wait_fence);
   if (ret)
      return ret;

   ret = submit(&request, &cmd, NULL, seq);
   if (!ret)
      jobs_signal(&job, 1, *seq);
   return ret;
}

static int submit_jobs(const struct drm_pvr_ioctl_submit_jobs_args *args)
{
   const uint8_t *base = (const uint8_t *)(uintptr_t)args->jobs.array;
   const uint32_t count = args->jobs.count;
#define JOB(i) ((const struct drm_pvr_job *)(base + (size_t)(i) * args->jobs.stride))
   uint64_t transfer = 0;

   for (uint32_t i = 0; i < count;) {
      const struct drm_pvr_job *job = JOB(i);
      int ret;
      switch (job->type) {
      case DRM_PVR_JOB_TYPE_GEOMETRY: {
         const struct drm_pvr_job *partial = NULL, *fragment = NULL;
         uint32_t next = i + 1;
         for (; next < count && JOB(next)->type == DRM_PVR_JOB_TYPE_FRAGMENT &&
                JOB(next)->context_handle == job->context_handle; next++) {
            if (JOB(next)->flags & DRM_PVR_SUBMIT_JOB_FRAG_CMD_PARTIAL_RENDER)
               partial = JOB(next);
            else
               fragment = JOB(next);
         }
         if (!fragment) {
            trace("geometry job without its fragment job\n");
            return -EOPNOTSUPP;
         }
         ret = submit_render(job, partial, fragment);
         i = next;
         break;
      }
      case DRM_PVR_JOB_TYPE_COMPUTE:
         ret = submit_compute(job);
         i++;
         break;
      case DRM_PVR_JOB_TYPE_TRANSFER_FRAG:
         ret = submit_transfer(job, transfer, &transfer);
         i++;
         break;
      default:
         trace("job of type %u on its own\n", job->type);
         return -EOPNOTSUPP;
      }
      if (ret)
         return ret;
   }
#undef JOB
   return 0;
}

/* ---- ioctl ---- */

static int device_ioctl(unsigned long request, void *arg)
{
   switch (request) {
   case DRM_IOCTL_PVR_DEV_QUERY:
      return dev_query(arg);
   case DRM_IOCTL_PVR_CREATE_BO:
      return bo_create(arg);
   case DRM_IOCTL_GEM_CLOSE:
      return bo_close(arg);
   case DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET:
      return bo_mmap_offset(arg);
   case DRM_IOCTL_PVR_CREATE_VM_CONTEXT: {
      struct drm_pvr_ioctl_create_vm_context_args *args = arg;
      uint64_t page_catalogue = 0;
      int32_t status = SunxiWddmVmCreate(g.adapter, &args->handle, &page_catalogue);
      if (status)
         trace("address space: NTSTATUS 0x%08x\n", (unsigned)status);
      return nt_errno(status);
   }
   case DRM_IOCTL_PVR_DESTROY_VM_CONTEXT:
      return nt_errno(SunxiWddmVmDestroy(
         g.adapter, ((const struct drm_pvr_ioctl_destroy_vm_context_args *)arg)->handle));
   case DRM_IOCTL_PVR_VM_MAP:
      return vm_map(arg);
   case DRM_IOCTL_PVR_VM_UNMAP: {
      const struct drm_pvr_ioctl_vm_unmap_args *args = arg;
      return nt_errno(SunxiWddmVmUnmap(g.adapter, args->vm_context_handle, args->device_addr, args->size));
   }
   case DRM_IOCTL_PVR_CREATE_CONTEXT:
      return context_create(arg);
   case DRM_IOCTL_PVR_DESTROY_CONTEXT:
      return nt_errno(SunxiWddmCtxDestroy(
         g.adapter, ((const struct drm_pvr_ioctl_destroy_context_args *)arg)->handle));
   case DRM_IOCTL_PVR_CREATE_FREE_LIST:
      return free_list_create(arg);
   case DRM_IOCTL_PVR_DESTROY_FREE_LIST:
      return free_list_destroy(arg);
   case DRM_IOCTL_PVR_CREATE_HWRT_DATASET:
      return hwrt_create(arg);
   case DRM_IOCTL_PVR_DESTROY_HWRT_DATASET:
      return nt_errno(SunxiWddmHwrtDestroy(
         g.adapter, ((const struct drm_pvr_ioctl_destroy_hwrt_dataset_args *)arg)->handle));
   case DRM_IOCTL_PVR_SUBMIT_JOBS:
      return submit_jobs(arg);
   case DRM_IOCTL_SYNCOBJ_CREATE:
      return syncobj_create(arg);
   case DRM_IOCTL_SYNCOBJ_DESTROY:
      return syncobj_destroy(arg);
   case DRM_IOCTL_SYNCOBJ_WAIT:
      return syncobj_wait(arg);
   case DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD:
      return syncobj_export(arg);
   case DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE:
      return syncobj_import(arg);
   default:
      /* dma-buf export and import, the Expej sync object extension. */
      return -EOPNOTSUPP;
   }
}

int pvr_native_os_ioctl(int fd, unsigned long request, void *arg)
{
   lock();
   const enum fd_kind kind = fd_is_ours(fd) ? g.fds[fd - FD_BASE].kind : FD_FREE;
   /* A descriptor of an older generation, or of this one once its adapter
    * reported removal: no escapes any more (one on a removed adapter can
    * block while the kernel stops it, and a destroy that blocks hangs the
    * caller, e.g. the RDP display driver's host). */
   const bool stale = kind != FD_FREE && (g.fds[fd - FD_BASE].generation != g.generation ||
                                          InterlockedCompareExchange(&device_removed, 0, 0));
   unlock();

   int ret;
   if (stale && kind == FD_DEVICE)
      ret = -ENODEV; /* a screen of a removed adapter */
   else if (kind == FD_DEVICE)
      ret = device_ioctl(request, arg);
   else if (kind == FD_SYNC_FILE)
      ret = request == SYNC_IOC_FILE_INFO ? 0 : -EINVAL;
   else
      ret = -EBADF;
   if (ret < 0) {
      errno = -ret;
      return -1;
   }
   return 0;
}
