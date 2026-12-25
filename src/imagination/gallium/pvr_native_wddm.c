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
#include "pvr_dead_maps.h"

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
   uint64_t share_token; /* offered to other importers under this, 0: not */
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

#define OLD_GENERATIONS 64
#define DEAD_GENERATIONS 64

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
    * dead_maps_flush(), pvr_dead_maps.h. */
   struct pvr_dead_maps dead;
   /* Kernel generations of closed old adapters whose bulk orphan release
    * could not be sent yet (no live adapter at close time). Drained by
    * dead_maps_flush() once a live adapter is available. */
   uint32_t dead_gens[DEAD_GENERATIONS];
   unsigned dead_gen_count;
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
/* The highest kernel fence sequence known to be complete (this adapter generation):
 * a fence at or below it is done without asking the kernel driver (an escape each,
 * and buffer renames poll several retired fences per map). */
static volatile LONG64 known_completed_seq;
/* Newest sequence submitted per WDDM node, for tracking packets: see track_note(). */
static volatile LONG64 track_seq[3];
/* The newest job of each screen (device descriptor) of this process, with the
 * lock held; see screen_order_wait(). */
#define ORDER_SCREENS 8
static struct {
   int fd;
   uint64_t seq;
} screen_jobs[ORDER_SCREENS];
static unsigned screen_job_count;
static bool screens_ordered;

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

static void note_completed_seq(uint64_t completed)
{
   if (!completed || (completed & SUNXI_VIDSCH_FENCE_TAG))
      return;
   for (;;) {
      const LONG64 known = __atomic_load_n(&known_completed_seq, __ATOMIC_ACQUIRE);
      if ((uint64_t)known >= completed ||
          InterlockedCompareExchange64(&known_completed_seq, (LONG64)completed, known) == known)
         break;
   }
}

/* True once the job behind seq has completed. A failed query means the
 * adapter is gone; nothing will complete later, so do not wait for it. */
static bool fence_query(uint64_t seq)
{
   uint64_t completed = 0;
   bool signaled = false;
   /* A removed adapter completes nothing more: report done, never wait. */
   if (!seq)
      return true;
   if (!(seq & SUNXI_VIDSCH_FENCE_TAG) &&
       seq <= (uint64_t)__atomic_load_n(&known_completed_seq, __ATOMIC_ACQUIRE))
      return true;
   if (!g.adapter || __atomic_load_n(&device_removed, __ATOMIC_ACQUIRE) ||
       SunxiWddmFenceQuery(g.adapter, seq, &completed, &signaled) < 0)
      return true;
   note_completed_seq(completed);
   return signaled;
}

/* See win32/pvr_native_win32.h. */
int pvr_native_os_scanout_bind_ex(uint64_t key, uint32_t handle, uint32_t width, uint32_t height,
                                  uint32_t pitch, uint32_t flags)
{
   lock();
   SUNXI_WDDM_ADAPTER *adapter = g.adapter;
   unlock();
   if (!adapter || InterlockedCompareExchange(&device_removed, 0, 0))
      return -ENODEV;
   uint32_t kmd_flags = 0u;
   if (flags & PVR_NATIVE_SCANOUT_FLAG_TFBC_16X4)
      kmd_flags |= SUNXI_GPU_SCANOUT_FLAG_TFBC_16X4;
   if (flags & PVR_NATIVE_SCANOUT_FLAG_RGBA)
      kmd_flags |= SUNXI_GPU_SCANOUT_FLAG_RGBA;
   uint32_t on_screen = 0;
   const int32_t status = SunxiWddmScanoutBindEx(adapter, key, handle, width, height, pitch, kmd_flags, &on_screen);
   static volatile long logged;
   if (status && InterlockedIncrement(&logged) <= 8)
      trace("scan-out of key 0x%llx from buffer %u (flags 0x%x): NTSTATUS 0x%08x\n",
            (unsigned long long)key, handle, kmd_flags, (unsigned)status);
   if (status)
      return nt_errno(status);
   return !handle && on_screen ? 1 : 0;
}

int pvr_native_os_scanout_bind(uint64_t key, uint32_t handle, uint32_t width, uint32_t height,
                               uint32_t pitch)
{
   return pvr_native_os_scanout_bind_ex(key, handle, width, height, pitch, 0u);
}

/* Windows equivalent of Linux sched_setattr(uclamp_min=512): disable EcoQoS
 * power throttling on the GL rendering thread without restricting CPU affinity,
 * so Windows PPM runs GL on high-performance cores while still allowing spill. */
void pvr_native_os_boost_thread(bool driver_thread)
{
   static __thread bool done;
   if (done)
      return;
   done = true;

   char env[16] = {0};
   const char *var = driver_thread ? "PVR_UCLAMP_DRIVER_MIN" : "PVR_UCLAMP_MIN";
   if (GetEnvironmentVariableA(var, env, sizeof(env)) > 0 && env[0] == '0')
      return;
   if (driver_thread && GetEnvironmentVariableA("PVR_UCLAMP_MIN", env, sizeof(env)) > 0 && env[0] == '0')
      return;

   typedef BOOL (WINAPI *PFN_SetThreadInformation)(HANDLE, DWORD, LPVOID, DWORD);
   static volatile LONG s_init = 0;
   static PFN_SetThreadInformation s_setThreadInfo = NULL;
   if (InterlockedCompareExchange(&s_init, 1, 0) == 0) {
      HMODULE k32 = GetModuleHandleA("kernel32.dll");
      if (k32)
         s_setThreadInfo = (PFN_SetThreadInformation)GetProcAddress(k32, "SetThreadInformation");
      InterlockedExchange(&s_init, 2);
   } else {
      while (InterlockedCompareExchange(&s_init, 0, 0) != 2)
         YieldProcessor();
   }

   if (s_setThreadInfo) {
      struct { ULONG Version; ULONG ControlMask; ULONG StateMask; } tps = { 1u, 1u, 0u };
      /* ThreadPowerThrottling = 3, ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED */
      s_setThreadInfo(GetCurrentThread(), 3u, &tps, sizeof(tps));
   }
}

/* A switch for every process that loads the driver (DWM and applications get
 * no environment from us): true when C:\ProgramData\sunxi\<name> exists. */
bool pvr_native_os_switch(const char *name)
{
#if defined(MESA_DEBUG) && MESA_DEBUG
   char path[MAX_PATH];
   if (!name || snprintf(path, sizeof(path), "C:\\ProgramData\\sunxi\\%s", name) >= (int)sizeof(path))
      return false;
   return GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES;
#else
   (void)name;
   return false;
#endif
}

int pvr_native_os_share_export(uint32_t handle, uint64_t token)
{
   lock();
   SUNXI_WDDM_ADAPTER *adapter = g.adapter;
   struct bo *ours = _mesa_hash_table_u64_search(g.bos, handle);
   if (ours)
      ours->share_token = token;
   unlock();
   if (!adapter || InterlockedCompareExchange(&device_removed, 0, 0))
      return -ENODEV;
   if (!ours)
      return -ENOENT;
   const int32_t status = SunxiWddmBoExport(adapter, handle, token);
   static volatile long logged;
   if (InterlockedIncrement(&logged) <= 8 || status)
      trace("surface 0x%llx shared from buffer %u: NTSTATUS 0x%08x\n", (unsigned long long)token, handle,
            (unsigned)status);
   return status ? nt_errno(status) : 0;
}

/* Debug: an address as module + offset (for llvm-symbolizer) to the trace. */
void pvr_native_os_addr_report(const char *tag, const void *addr)
{
   HMODULE mod = NULL;
   char name[MAX_PATH] = {0};
   uintptr_t off = (uintptr_t)addr;
   if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          (LPCSTR)addr, &mod) && mod) {
      GetModuleFileNameA(mod, name, sizeof(name));
      off -= (uintptr_t)mod;
   }
   const char *base = strrchr(name, '\\');
   trace("%s: %s+0x%llx\n", tag, base ? base + 1 : (name[0] ? name : "?"), (unsigned long long)off);
}

/* The share token and pitch of a D3D resource shared under a global (KMT)
 * handle, from its WDDM allocation's private data: the WGL frontend renders
 * into D3D11 textures it shares this way. 0 or -errno. */
int pvr_native_os_shared_token(uint32_t global_share, uint64_t *token, uint32_t *pitch)
{
   lock();
   SUNXI_WDDM_ADAPTER *adapter = g.adapter;
   unlock();
   if (!adapter || InterlockedCompareExchange(&device_removed, 0, 0))
      return -ENODEV;
   SUNXI_WDDM_SHARED_INFO info;
   const int32_t status = SunxiWddmSharedToken(adapter, global_share, &info);
   if (status)
      return nt_errno(status);
   uint64_t t = 0;
   uint32_t p = 0;
   memcpy(&p, info.priv + 16, sizeof(p));
   memcpy(&t, info.priv + 56, sizeof(t));
   if (!t)
      return -ENOENT;
   *token = t;
   *pitch = p;
   return 0;
}

int pvr_native_os_share_import(uint64_t token, uint32_t *handle, uint64_t *size, uint32_t *out_flags)
{
   lock();
   SUNXI_WDDM_ADAPTER *adapter = g.adapter;
   unlock();
   if (!adapter || InterlockedCompareExchange(&device_removed, 0, 0))
      return -ENODEV;
   struct bo *bo = calloc(1, sizeof(*bo));
   if (!bo)
      return -ENOMEM;
   uint32_t flags = 0;
   const int32_t status = SunxiWddmBoImport(adapter, token, &bo->handle, &bo->size, &flags);
   static volatile long logged;
   if (InterlockedIncrement(&logged) <= 8 || status)
      trace("surface 0x%llx imported: buffer %u, %llu bytes, flags 0x%x, NTSTATUS 0x%08x\n",
            (unsigned long long)token, bo->handle, (unsigned long long)bo->size, flags, (unsigned)status);
   if (status || !bo->handle) {
      free(bo);
      return status ? nt_errno(status) : -ENOENT;
   }
   /* GPU-only: the kernel driver refuses a CPU mapping of an import. */
   if (flags & SUNXI_GPU_BO_FLAG_UNCACHED)
      bo->mmu_flags |= PVR_MMU_FLAG_SLC_BYPASS;
   lock();
   _mesa_hash_table_u64_insert(g.bos, bo->handle, bo);
   unlock();
   *handle = bo->handle;
   *size = bo->size;
   if (out_flags)
      *out_flags = flags;
   return 0;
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
   (*steps)++;
   int64_t ms = SUNXI_GPU_FENCE_WAIT_MAX_MS;
   if (deadline_ns != INT64_MAX)
      ms = CLAMP((deadline_ns - now_ns() + 999999) / 1000000, 1, (int64_t)SUNXI_GPU_FENCE_WAIT_MAX_MS);
   p_atomic_inc(&stat_kernel_waits);
   if (SunxiWddmFenceWaitOnce(g.adapter, seq, (uint32_t)ms, &completed, &signaled) < 0) {
      wait_step(steps);
      return;
   }
   note_completed_seq(completed);
   if (signaled && seq > completed)
      note_completed_seq(seq);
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

/* Threads that use g.adapter without the lock and without a descriptor.
 * Changed with the lock held; pvr_native_os_close leaves the adapter open
 * while there are any. */
static unsigned adapter_users;

static void adapter_release(void)
{
   lock();
   adapter_users--;
   unlock();
}

/* Caller holds the lock. */
static bool syncs_in_use(void)
{
   for (unsigned i = 0; i < g.sync_count; i++)
      if (g.syncs[i].used)
         return true;
   return false;
}

/* Caller holds the lock. Nothing of the process needs the adapter: no
 * descriptor (also none of a fence), sync object, buffer or mapping. */
static bool adapter_unused(void)
{
   if (adapter_users || _mesa_hash_table_u64_num_entries(g.bos) || _mesa_hash_table_u64_num_entries(g.maps) ||
       _mesa_hash_table_u64_num_entries(g.free_lists))
      return false;
   for (unsigned i = 0; i < FD_COUNT; i++)
      if (g.fds[i].kind != FD_FREE)
         return false;
   return !syncs_in_use();
}

/* Caller holds the lock. Takes an old generation that no descriptor uses
 * any more out of g.old; the caller closes it with release_generation. */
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
/*
 * Process-persistent dead-orphan queue living on GetProcessHeap(), anchored by
 * a per-process environment variable ("__SUNXI_PVR_DEAD_Q_V1" = "<pid>:<ptr>").
 *
 * On WDDM device restart, dxgi.dll unloads sunxi_gpu_umd.dll (FreeLibrary) as
 * soon as the last CloseAdapter() returns — before the new adapter is started —
 * wiping DLL-static g.dead / g.dead_gens before a live adapter exists to call
 * SunxiGpuEscOrphanRelease. Storing unmapped dead user_vas and closed dead
 * kernel generations on GetProcessHeap() survives FreeLibrary -> LoadLibrary
 * (and even driver version upgrades) inside dwm.exe, ShellExperienceHost.exe,
 * RustDesk.exe, and AppContainer processes without needing kernel object ACLs.
 */
#define PVR_PROC_DEAD_ENV      "__SUNXI_PVR_DEAD_Q_V1"
#define PVR_PROC_DEAD_MAGIC    0x53584451u /* 'SXDQ' */
#define PVR_PROC_DEAD_VERSION  1u
#define PVR_PROC_DEAD_MAX_GENS 128u
#define PVR_PROC_DEAD_MAX_MAPS 16384u

struct pvr_proc_dead_queue {
   uint32_t magic;
   uint32_t version;
   DWORD pid;
   volatile LONG spin;
   uint32_t gen_count;
   uint32_t gens[PVR_PROC_DEAD_MAX_GENS];
   uint32_t active_count;
   struct {
      uint32_t kgen;
      int32_t refs;
   } active[PVR_PROC_DEAD_MAX_GENS];
   uint32_t map_count;
   uint32_t map_cap;
   uintptr_t *maps; /* allocated on GetProcessHeap() */
};

static struct pvr_proc_dead_queue *volatile g_proc_dead;

static void proc_dead_lock(struct pvr_proc_dead_queue *q)
{
   while (InterlockedExchange(&q->spin, 1) != 0)
      SwitchToThread();
}

static void proc_dead_unlock(struct pvr_proc_dead_queue *q)
{
   InterlockedExchange(&q->spin, 0);
}

static struct pvr_proc_dead_queue *proc_dead_queue_get(bool create)
{
   struct pvr_proc_dead_queue *cached = g_proc_dead;
   if (cached)
      return cached;

   const DWORD self_pid = GetCurrentProcessId();
   char buf[64];
   const DWORD len = GetEnvironmentVariableA(PVR_PROC_DEAD_ENV, buf, sizeof(buf));
   if (len > 0 && len < sizeof(buf)) {
      unsigned long parsed_pid = 0;
      unsigned long long parsed_ptr = 0;
      if (sscanf(buf, "%lx:%llx", &parsed_pid, &parsed_ptr) == 2 &&
          (DWORD)parsed_pid == self_pid && parsed_ptr != 0) {
         struct pvr_proc_dead_queue *q = (struct pvr_proc_dead_queue *)(uintptr_t)parsed_ptr;
         if (q->magic == PVR_PROC_DEAD_MAGIC && q->version == PVR_PROC_DEAD_VERSION &&
             q->pid == self_pid) {
            InterlockedCompareExchangePointer((PVOID volatile *)&g_proc_dead, q, NULL);
            return g_proc_dead;
         }
      }
   }
   if (!create)
      return NULL;

   HANDLE heap = GetProcessHeap();
   if (!heap)
      return NULL;
   struct pvr_proc_dead_queue *q = (struct pvr_proc_dead_queue *)HeapAlloc(heap, HEAP_ZERO_MEMORY, sizeof(*q));
   if (!q)
      return NULL;
   q->magic = PVR_PROC_DEAD_MAGIC;
   q->version = PVR_PROC_DEAD_VERSION;
   q->pid = self_pid;
   snprintf(buf, sizeof(buf), "%lx:%llx", (unsigned long)self_pid, (unsigned long long)(uintptr_t)q);
   SetEnvironmentVariableA(PVR_PROC_DEAD_ENV, buf);
   if (InterlockedCompareExchangePointer((PVOID volatile *)&g_proc_dead, q, NULL) != NULL) {
      /* Another thread in this DLL won the race; keep the published pointer. */
   }
   return g_proc_dead;
}

static void proc_dead_gen_add_locked(struct pvr_proc_dead_queue *q, uint32_t kgen)
{
   if (!kgen)
      return;
   for (uint32_t i = 0; i < q->gen_count; i++) {
      if (q->gens[i] == kgen)
         return;
   }
   if (q->gen_count < PVR_PROC_DEAD_MAX_GENS)
      q->gens[q->gen_count++] = kgen;
}

static void proc_dead_gen_acquire(uint32_t kgen)
{
   if (!kgen)
      return;
   struct pvr_proc_dead_queue *q = proc_dead_queue_get(true);
   if (!q)
      return;
   proc_dead_lock(q);
   for (uint32_t i = 0; i < q->active_count; i++) {
      if (q->active[i].kgen == kgen) {
         q->active[i].refs++;
         proc_dead_unlock(q);
         return;
      }
   }
   if (q->active_count < PVR_PROC_DEAD_MAX_GENS) {
      q->active[q->active_count].kgen = kgen;
      q->active[q->active_count].refs = 1;
      q->active_count++;
   }
   proc_dead_unlock(q);
}

static void proc_dead_gen_release(uint32_t kgen, bool is_removed)
{
   if (!kgen)
      return;
   struct pvr_proc_dead_queue *q = proc_dead_queue_get(true);
   if (!q)
      return;
   proc_dead_lock(q);
   bool last = true;
   for (uint32_t i = 0; i < q->active_count; i++) {
      if (q->active[i].kgen == kgen) {
         q->active[i].refs--;
         if (q->active[i].refs > 0) {
            last = false;
         } else {
            q->active[i] = q->active[--q->active_count];
         }
         break;
      }
   }
   if (is_removed && last)
      proc_dead_gen_add_locked(q, kgen);
   proc_dead_unlock(q);
}

static void proc_dead_map_add(uintptr_t addr)
{
   if (!addr)
      return;
   struct pvr_proc_dead_queue *q = proc_dead_queue_get(true);
   if (!q)
      return;
   proc_dead_lock(q);
   if (q->map_count < PVR_PROC_DEAD_MAX_MAPS) {
      if (q->map_count == q->map_cap) {
         HANDLE heap = GetProcessHeap();
         const uint32_t new_cap = q->map_cap ? q->map_cap * 2u : 256u;
         uintptr_t *next = q->maps
            ? (uintptr_t *)HeapReAlloc(heap, 0, q->maps, (size_t)new_cap * sizeof(*next))
            : (uintptr_t *)HeapAlloc(heap, 0, (size_t)new_cap * sizeof(*next));
         if (next) {
            q->maps = next;
            q->map_cap = new_cap;
         }
      }
      if (q->map_count < q->map_cap)
         q->maps[q->map_count++] = addr;
   }
   proc_dead_unlock(q);
}

static void dead_map_add_locked(void *addr)
{
   pvr_dead_maps_add(&g.dead, (uintptr_t)addr);
   proc_dead_map_add((uintptr_t)addr);
}

static int32_t dead_map_release(void *ctx, uintptr_t addr, uint64_t *released)
{
   return SunxiWddmOrphanRelease((SUNXI_WDDM_ADAPTER *)ctx, 0, addr, NULL, released);
}

/*
 * One flusher at a time sends the releases outside the lock. What the
 * kernel driver did not take (a failed escape and everything after it) goes
 * back into the queue for the next safe open or munmap. Nothing is lost and
 * nothing spins (pvr_dead_maps.h).
 */
static void dead_gen_add_locked(uint32_t kgen)
{
   if (!kgen)
      return;
   for (unsigned i = 0; i < g.dead_gen_count; i++) {
      if (g.dead_gens[i] == kgen)
         return;
   }
   if (g.dead_gen_count < DEAD_GENERATIONS)
      g.dead_gens[g.dead_gen_count++] = kgen;
}

static void dead_maps_flush(void)
{
   lock();
   SUNXI_WDDM_ADAPTER *adapter = InterlockedCompareExchange(&device_removed, 0, 0) ? NULL : g.adapter;
   const uint32_t cur_kgen = g.kernel_generation;
   uint32_t gens[PVR_PROC_DEAD_MAX_GENS];
   unsigned gen_count = 0;
   if (adapter && g.dead_gen_count) {
      gen_count = MIN2(g.dead_gen_count, (unsigned)ARRAY_SIZE(gens));
      memcpy(gens, g.dead_gens, gen_count * sizeof(gens[0]));
      g.dead_gen_count = 0;
   }
   unsigned count = 0;
   struct pvr_dead_map *v = adapter ? pvr_dead_maps_begin(&g.dead, &count) : NULL;
   if (adapter)
      adapter_users++;
   unlock();

   /* Also take any generations/maps persisted across DLL unload/reload. */
   uintptr_t *proc_maps = NULL;
   uint32_t proc_map_count = 0;
   if (adapter) {
      struct pvr_proc_dead_queue *q = proc_dead_queue_get(false);
      if (q) {
         proc_dead_lock(q);
         for (uint32_t i = 0; i < q->gen_count; i++) {
            const uint32_t kg = q->gens[i];
            if (!kg || (cur_kgen && kg >= cur_kgen))
               continue;
            bool dup = false;
            for (unsigned j = 0; j < gen_count; j++) {
               if (gens[j] == kg) {
                  dup = true;
                  break;
               }
            }
            if (!dup && gen_count < ARRAY_SIZE(gens))
               gens[gen_count++] = kg;
         }
         q->gen_count = 0;
         if (q->map_count) {
            proc_maps = q->maps;
            proc_map_count = q->map_count;
            q->maps = NULL;
            q->map_count = 0;
            q->map_cap = 0;
         }
         proc_dead_unlock(q);
      }
   }

   if (adapter && gen_count) {
      for (unsigned i = 0; i < gen_count; i++) {
         if (cur_kgen && gens[i] >= cur_kgen)
            continue;
         uint64_t released = 0;
         const int32_t gst = SunxiWddmOrphanRelease(adapter, gens[i], 0, NULL, &released);
         if (gst != 0) {
            lock();
            for (unsigned j = i; j < gen_count; j++)
               dead_gen_add_locked(gens[j]);
            unlock();
            struct pvr_proc_dead_queue *q = proc_dead_queue_get(true);
            if (q) {
               proc_dead_lock(q);
               for (unsigned j = i; j < gen_count; j++)
                  proc_dead_gen_add_locked(q, gens[j]);
               proc_dead_unlock(q);
            }
            break;
         }
         if (released)
            trace("pvr-native: deferred generation (kernel %u): %llu KiB released\n",
                  gens[i], (unsigned long long)(released >> 10));
      }
   }

   if (adapter && proc_maps && proc_map_count) {
      uint64_t total_released = 0;
      unsigned acked = 0;
      uint32_t i = 0;
      for (; i < proc_map_count; i++) {
         uint64_t released = 0;
         const int32_t mst = SunxiWddmOrphanRelease(adapter, 0, proc_maps[i], NULL, &released);
         if (mst != 0)
            break;
         if (released) {
            acked++;
            total_released += released;
         }
      }
      if (i < proc_map_count) {
         for (uint32_t j = i; j < proc_map_count; j++)
            proc_dead_map_add(proc_maps[j]);
      }
      if (total_released)
         trace("pvr-native: persisted dead maps (%u checked): %u released (%llu KiB)\n",
               proc_map_count, acked, (unsigned long long)(total_released >> 10));
      HeapFree(GetProcessHeap(), 0, proc_maps);
   } else if (proc_maps) {
      HeapFree(GetProcessHeap(), 0, proc_maps);
   }

   if (!v) {
      if (adapter)
         adapter_release();
      return;
   }
   struct pvr_dead_map_stats d;
   int32_t status;
   const unsigned done = pvr_dead_maps_release(v, count, dead_map_release, adapter, &status, &d);
   lock();
   adapter_users--;
   pvr_dead_maps_end(&g.dead, v, count, done, &d);
   const struct pvr_dead_map_stats st = g.dead.st;
   const unsigned left = g.dead.count;
   unlock();
   static volatile long flushes;
   const long n = InterlockedIncrement(&flushes);
   if (n <= 16 || !(n & 255) || status)
      trace("pvr-native: %u unmapped buffers of a removed adapter: %u released (%llu KiB), %u unknown, NTSTATUS 0x%08x, "
            "%u queued again (#%ld; in all queued %llu, attempts %llu, failures %llu, acked %llu, zero-release %llu, "
            "dropped %llu, %llu KiB)\n",
            count, (unsigned)d.acked, (unsigned long long)(d.bytes >> 10), (unsigned)d.zero_release, (unsigned)status,
            left, n, (unsigned long long)st.queued, (unsigned long long)st.attempts, (unsigned long long)st.failures,
            (unsigned long long)st.acked, (unsigned long long)st.zero_release, (unsigned long long)st.dropped,
            (unsigned long long)(st.bytes >> 10));
}

static void release_generation(struct old_generation *old, bool removed)
{
   /* No escapes on the removed adapter (they can block while the kernel
    * stops it); closing the handle frees what the generation still had. */
   trace("pvr-native: closing the %s adapter of generation %u (kernel %u)\n", removed ? "removed" : "unused",
         old->generation, old->kernel_generation);
   if (old->maps) {
      hash_table_u64_foreach(old->maps, entry)
         proc_dead_map_add((uintptr_t)entry.key);
      _mesa_hash_table_u64_destroy(old->maps);
   }
   if (old->bos) {
      hash_table_u64_foreach(old->bos, entry)
         free(entry.data);
      _mesa_hash_table_u64_destroy(old->bos);
   }
   if (old->free_lists)
      _mesa_hash_table_u64_destroy(old->free_lists);
   if (old->adapter)
      SunxiWddmCloseAdapter(old->adapter);

   /* Persist generation release (only queued if this was the last DLL instance
    * in this process holding old->kernel_generation). Also flush immediately if
    * a live adapter already exists. */
   if (!old->kernel_generation)
      return;
   proc_dead_gen_release(old->kernel_generation, removed);
   if (removed)
      dead_maps_flush();
}

void pvr_native_os_dll_detach(void)
{
   /* Called from DllMain(DLL_PROCESS_DETACH, lpvReserved == NULL).
    * Never call D3DKMT APIs or take the loader lock here: only record any
    * still-tracked mappings/generations on GetProcessHeap() so the next loaded
    * instance of sunxi_gpu_umd/wgl can release them through KMD OrphanVault. */
   const bool removed = InterlockedCompareExchange(&device_removed, 0, 0) != 0;
   if (removed && g.maps) {
      hash_table_u64_foreach(g.maps, entry)
         proc_dead_map_add((uintptr_t)entry.key);
   }
   if (g.kernel_generation)
      proc_dead_gen_release(g.kernel_generation, removed);
   for (unsigned i = 0; i < OLD_GENERATIONS; i++) {
      if (!g.old[i].adapter)
         continue;
      if (g.old[i].maps) {
         hash_table_u64_foreach(g.old[i].maps, entry)
            proc_dead_map_add((uintptr_t)entry.key);
      }
      if (g.old[i].kernel_generation)
         proc_dead_gen_release(g.old[i].kernel_generation, true);
   }
}

bool pvr_native_os_device_removed(int fd)
{
   lock();
   const bool old = fd_is_ours(fd) && g.fds[fd - FD_BASE].kind == FD_DEVICE &&
                    g.fds[fd - FD_BASE].generation != g.generation;
   unlock();
   return old || InterlockedCompareExchange(&device_removed, 0, 0) != 0;
}

bool pvr_native_os_probe_removed(int fd)
{
   if (pvr_native_os_device_removed(fd))
      return true;
   lock();
   SUNXI_WDDM_ADAPTER *probe_adp = g.adapter;
   uint32_t probe_gen = g.kernel_generation;
   if (probe_adp)
      adapter_users++;
   unlock();
   if (!probe_adp)
      return true;
   uint32_t cur_gen = 0;
   const int32_t pst = SunxiWddmOrphanRelease(probe_adp, 0, 0, &cur_gen, NULL);
   adapter_release();
   if (pst != 0 || (probe_gen != 0 && cur_gen != 0 && cur_gen != probe_gen)) {
      if (!InterlockedExchange(&device_removed, 1))
         trace("pvr-native: probe detected stale adapter (st=0x%08x gen %u->%u)\n",
               (unsigned)pst, probe_gen, cur_gen);
      return true;
   }
   return false;
}

int pvr_native_os_open(void)
{
   lock();
   SUNXI_WDDM_ADAPTER *probe_adp = (g.adapter && !InterlockedCompareExchange(&device_removed, 0, 0)) ? g.adapter : NULL;
   uint32_t probe_gen = g.kernel_generation;
   if (probe_adp)
      adapter_users++;
   unlock();
   if (probe_adp) {
      uint32_t cur_gen = 0;
      const int32_t pst = SunxiWddmOrphanRelease(probe_adp, 0, 0, &cur_gen, NULL);
      adapter_release();
      if (pst != 0 || (probe_gen != 0 && cur_gen != 0 && cur_gen != probe_gen)) {
         if (!InterlockedExchange(&device_removed, 1))
            trace("pvr-native: open detected stale adapter (st=0x%08x gen %u->%u)\n",
                  (unsigned)pst, probe_gen, cur_gen);
      }
   }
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
      InterlockedExchange64(&known_completed_seq, 0);   /* sequences restart with the new adapter */
      screen_job_count = 0;
      for (unsigned n = 0; n < ARRAY_SIZE(track_seq); n++)
         InterlockedExchange64(&track_seq[n], 0);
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
            release_generation(&unused, true);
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
       * keep them either). See release_generation. */
      g.kernel_generation = 0;
      (void)SunxiWddmOrphanRelease(adapter, 0, 0, &g.kernel_generation, NULL);
      if (g.kernel_generation)
         proc_dead_gen_acquire(g.kernel_generation);
   }
   int fd = fd_alloc(FD_DEVICE, (struct fence){ 0 });
   unlock();
   dead_maps_flush();
   if (unused.adapter)
      release_generation(&unused, true);
   if (fd < 0) {
      errno = -fd;
      return -1;
   }
   return fd;
}

/* Caller holds the lock. Takes the current generation out of g: the next open
 * starts another one on a new adapter. */
static struct old_generation take_current_generation(void)
{
   const struct old_generation current = {
      .generation = g.generation, .kernel_generation = g.kernel_generation, .adapter = g.adapter,
      .bos = g.bos, .maps = g.maps, .free_lists = g.free_lists,
   };
   g.adapter = NULL;
   g.bos = g.maps = g.free_lists = NULL;
   g.kernel_generation = 0;
   g.generation++;
   InterlockedExchange64(&known_completed_seq, 0);
   screen_job_count = 0;
   for (unsigned n = 0; n < ARRAY_SIZE(track_seq); n++)
      InterlockedExchange64(&track_seq[n], 0);
   InterlockedExchange(&device_removed, 0);
   if (g.syncs && !syncs_in_use()) {
      free(g.syncs);
      g.syncs = NULL;
      g.sync_count = 0;
   }
   return current;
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
   struct old_generation old = { 0 };
   bool release = false, removed = true;
   SUNXI_WDDM_ADAPTER *idle_adapter = NULL;
   if (device && generation != g.generation) {
      release = take_unused_old_generation(generation, &old);
   } else if (open && generation == g.generation && g.adapter && !generation_fds(g.generation)) {
      if (InterlockedCompareExchange(&device_removed, 0, 0)) {
         /* Last descriptor on the removed current adapter closed before any new
          * adapter was opened (e.g. DWM/ShellExperienceHost/RustDesk right before
          * dxgi.dll unloads sunxi_gpu_umd.dll). Tear it down now and persist its
          * kernel_generation + mapped BOs on GetProcessHeap() so the next open
          * (even after FreeLibrary -> LoadLibrary) releases every orphan. */
         old = take_current_generation();
         release = true;
      } else if (adapter_unused()) {
         /* The same before a normal unload: DllMain may not call the graphics
          * kernel, so an adapter that is still open then stays open, with its
          * fence page and buffer table, for the life of the process. */
         old = take_current_generation();
         release = true;
         removed = false;
      } else if (device) {
         /* Last device fd closed: release any lazily created VidSch contexts before
          * dxgi.dll potentially unloads the UMD DLL via FreeLibrary. */
         idle_adapter = g.adapter;
      }
   }
   unlock();
   if (idle_adapter)
      SunxiWddmReleaseVidSch(idle_adapter);
   if (release)
      release_generation(&old, removed);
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

/* The kernel driver's submit sequence a sync object stands for; 0 when it
 * is signaled or unknown (nothing to wait for). For a wait done by the
 * kernel driver itself (zero-copy present, SUNXI_WDDM_SHARE_ESC_QUERY). */
uint64_t pvr_native_os_sync_seq(uint32_t handle)
{
   struct fence f;
   if (!sync_read(handle, &f) || !f.valid || f.signaled || !f.seq)
      return 0;
   if (f.seq & SUNXI_VIDSCH_FENCE_TAG) {
      if (g.adapter && !__atomic_load_n(&device_removed, __ATOMIC_ACQUIRE)) {
         uint64_t completed = 0;
         (void)SunxiWddmFenceWait(g.adapter, f.seq, 5000u, &completed);
      }
      sync_mark_signaled(handle, f.seq);
      return 0;
   }
   return f.seq;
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
            if (args->count_handles == 1 && args->timeout_nsec > 0 && steps == 0 &&
                fence.seq && !(fence.seq & SUNXI_VIDSCH_FENCE_TAG) &&
                fence.seq > (uint64_t)__atomic_load_n(&known_completed_seq, __ATOMIC_ACQUIRE)) {
               /* Skip an extra FENCE_QUERY escape on a freshly submitted single-fence
                * blocking wait (e.g. glFinish); FENCE_WAIT checks completion first. */
               pending = fence.seq;
               continue;
            }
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

static uint64_t wddm_timestamp_ns(void)
{
   static LARGE_INTEGER freq;
   if (!freq.QuadPart)
      QueryPerformanceFrequency(&freq);
   LARGE_INTEGER now;
   QueryPerformanceCounter(&now);
   const uint64_t ticks = (uint64_t)now.QuadPart;
   const uint64_t f = (uint64_t)freq.QuadPart;
   if (!f)
      return 1u;
   const uint64_t ns = (ticks / f) * 1000000000ull +
                       ((ticks % f) * 1000000000ull) / f;
   return ns ? ns : 1u;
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
   case DRM_PVR_DEV_QUERY_TIMESTAMP: {
      const uint64_t now = wddm_timestamp_ns();
      if (!args->pointer) {
         args->size = sizeof(now);
         return 0;
      }
      return query_out(args, &now, sizeof(now));
   }
   default:
      /* Expej sync object extension. */
      return -EINVAL;
   }
}

/* ---- Buffers and address spaces ---- */

static int bo_create(struct drm_pvr_ioctl_create_bo_args *args)
{
   if (!args->size ||
       (args->flags & ~(DRM_PVR_BO_FLAGS_MASK | PVR_NATIVE_BO_CPU_CACHED | PVR_NATIVE_BO_CONTIGUOUS |
                        PVR_NATIVE_BO_ENGINE | PVR_NATIVE_BO_VE_INPUT | PVR_NATIVE_BO_TFBC_16X4 |
                        PVR_NATIVE_BO_DRIVER_PAGES)))
      return -EINVAL;
   struct bo *bo = calloc(1, sizeof(*bo));
   if (!bo)
      return -ENOMEM;

   const bool bypass = (args->flags & DRM_PVR_BO_BYPASS_DEVICE_CACHE) != 0;
   /* A cached CPU mapping: the owner calls pvr_native_os_sync_map() around
    * its CPU accesses (sunxi_gpu_uapi.h, SUNXI_GPU_BO_FLAG_CPU_CACHED). */
   bo->cached = !bypass &&
                (args->flags & (PVR_NATIVE_BO_CPU_CACHED | DRM_PVR_BO_CPU_CACHED)) != 0;
   uint64_t phys = 0;
   /* For the display engine: one run of pages, below 4 GiB (its primary
    * plane has only ever been given such addresses). A kernel driver before
    * 1.0.0.155 ignores the flag; binding the buffer for scan-out fails then. */
   /* PVR_NATIVE_BO_ENGINE: for the G2D, which translates: IOMMU pages first.
    * A primary for the display engine: below 4 GiB first (the spare runs
    * are there), then a run anywhere in DRAM (its planes take 40-bit
    * addresses, de352_planes.c haddr): the third primary of a DWM found no
    * run below 4 GiB and was copied at every flip (1.0.0.202). */
   const bool engine = (args->flags & PVR_NATIVE_BO_ENGINE) != 0;
   const uint32_t contiguous = (args->flags & PVR_NATIVE_BO_CONTIGUOUS) && !bypass ?
      SUNXI_GPU_BO_FLAG_CONTIGUOUS | SUNXI_GPU_BO_FLAG_BELOW_4G |
         ((args->flags & PVR_NATIVE_BO_VE_INPUT) ? 0u :
          engine ? SUNXI_GPU_BO_FLAG_IOMMU_OK : SUNXI_GPU_BO_FLAG_HIGH_OK) : 0;
   const uint32_t tfbc_flag = (args->flags & PVR_NATIVE_BO_TFBC_16X4) ? SUNXI_GPU_BO_FLAG_TFBC_16X4 : 0u;
   int32_t status = SunxiWddmBoCreate(g.adapter, args->size,
                                      (bypass ? SUNXI_GPU_BO_FLAG_UNCACHED :
                                       bo->cached ? SUNXI_GPU_BO_FLAG_CPU_CACHED : SUNXI_GPU_BO_FLAG_WC) |
                                         contiguous | tfbc_flag |
                                         ((args->flags & PVR_NATIVE_BO_DRIVER_PAGES) ? SUNXI_WDDM_BO_DRIVER_PAGES : 0u),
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
void pvr_native_os_sync_map_range(void *addr, uint64_t offset, uint64_t size)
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
   const int32_t status = SunxiWddmBoSync(adapter, handle, offset, size);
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

void pvr_native_os_sync_map(void *addr)
{
   pvr_native_os_sync_map_range(addr, 0, 0);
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
   if (unmap) {
      const int32_t ust = SunxiWddmBoCpuUnmap(adapter, unmap);
      if (ust != 0) {
         (void)nt_errno(ust);
         lock();
         dead_map_add_locked(addr);
         unlock();
         dead = true;
      }
   }
   if (dead)
      dead_maps_flush();
   return 0;
}

/* See win32/pvr_native_win32.h. The same mapping as pvr_native_os_mmap
 * (shared with the driver, counted), for a caller that has the handle but
 * no device descriptor: the D3D11 video decoder copying into a texture. */
void *pvr_native_os_bo_map(uint32_t handle)
{
   void *result = NULL;
   lock();
   struct bo *bo = g.bos && !InterlockedCompareExchange(&device_removed, 0, 0) ?
                   _mesa_hash_table_u64_search(g.bos, handle) : NULL;
   if (bo && bo->map) {
      bo->map_count++;
      result = bo->map;
   } else if (bo) {
      void *map = NULL;
      const int32_t status = SunxiWddmBoCpuMap(g.adapter, bo->handle, &map);
      if (status || !map) {
         trace("map of buffer %u: NTSTATUS 0x%08x\n", bo->handle, (unsigned)status);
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

/* See win32/pvr_native_win32.h. Buffers made through it are not the
 * driver's: a BO of the driver cannot be mapped, unmapped or destroyed
 * here (that would undo the driver's own bookkeeping). */
int32_t pvr_native_os_escape(uint32_t op, void *data, uint32_t size)
{
   switch (op) {
   case SunxiGpuEscBoCreate:
   case SunxiGpuEscBoDestroy:
   case SunxiGpuEscBoCpuMap:
   case SunxiGpuEscBoCpuUnmap:
   case SunxiGpuEscBoSync:
   case SunxiGpuEscAccelQuery:
   case SunxiGpuEscAccelVeEncode:
   case SunxiGpuEscAccelVeH264:
   /* The other Cedar VE codecs (D3D11 video back ends): refused here until
    * 1.0.0.307, so VP8/VP9/HEVC/MPEG decoded nothing although ve_codecs
    * advertised them. */
   case SunxiGpuEscAccelVeHevc:
   case SunxiGpuEscAccelVeMpeg12:
   case SunxiGpuEscAccelVeVp8:
   case SunxiGpuEscAccelVeMpeg4:
   case SunxiGpuEscAccelVeJpeg:
   case SunxiGpuEscAccelVeVp9:
   case SunxiGpuEscAccelVeVc1:
   case SunxiGpuEscAccelDiQuery:
   case SunxiGpuEscAccelDiOpen:
   case SunxiGpuEscAccelDiClose:
   case SunxiGpuEscAccelDi:
      break;
   default:
      return (int32_t)0xC00000BBu; /* STATUS_NOT_SUPPORTED */
   }
   if (!data || size < sizeof(SUNXI_GPU_ESC_HEADER))
      return (int32_t)0xC000000Du; /* STATUS_INVALID_PARAMETER */
   lock();
   SUNXI_WDDM_ADAPTER *adapter = g.adapter;
   bool drivers = false;
   if ((op == SunxiGpuEscBoDestroy || op == SunxiGpuEscBoCpuMap || op == SunxiGpuEscBoCpuUnmap) && g.bos) {
      /* bo_handle follows the header in all three requests */
      if (size < sizeof(SUNXI_GPU_ESC_BO_DESTROY)) {
         unlock();
         return (int32_t)0xC000000Du;
      }
      drivers = _mesa_hash_table_u64_search(g.bos, ((const SUNXI_GPU_ESC_BO_DESTROY *)data)->bo_handle) != NULL;
   }
   const bool live = adapter && !InterlockedCompareExchange(&device_removed, 0, 0);
   if (live && !drivers)
      adapter_users++;
   unlock();
   if (!live)
      return (int32_t)0xC00002B6u; /* STATUS_DEVICE_REMOVED */
   if (drivers)
      return (int32_t)0xC0000022u; /* STATUS_ACCESS_DENIED */
   const int32_t status = SunxiWddmEscape(adapter, op, data, size);
   adapter_release();
   if (status)
      (void)nt_errno(status); /* notes a removed adapter */
   return status;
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
   uint64_t fw_state[SUNXI_GPU_CTX_STATIC_STATE_QWORDS];
   uint32_t fw_state_bytes = 0u;
   memset(fw_state, 0, sizeof(fw_state));
   if (type == 1u && args->static_context_state &&
       args->static_context_state_len >= 24u * sizeof(uint64_t)) {
      /* DRM static render state stream: [0]=size, [1]=vdm_base, [2]=vdm_resume, [3]=ta_base,
       * then 2 * 10 qwords (store0..4, resume0..4). Firmware PVR_FWIF_GEOM_REGS_CSWITCH
       * stores (store0..2, resume0..2, store3..4, resume3..4) per state slot. */
      const uint64_t *st = (const uint64_t *)(uintptr_t)args->static_context_state;
      fw_state[0] = st[1];
      fw_state[1] = st[2];
      fw_state[2] = st[3];
      for (unsigned i = 0; i < 2u; ++i) {
         const uint64_t *t = st + 4u + 10u * i;
         uint64_t *dst = fw_state + 3u + 10u * i;
         dst[0] = t[0]; /* store_task0 */
         dst[1] = t[1]; /* store_task1 */
         dst[2] = t[2]; /* store_task2 */
         dst[3] = t[5]; /* resume_task0 */
         dst[4] = t[6]; /* resume_task1 */
         dst[5] = t[7]; /* resume_task2 */
         dst[6] = t[3]; /* store_task3 */
         dst[7] = t[4]; /* store_task4 */
         dst[8] = t[8]; /* resume_task3 */
         dst[9] = t[9]; /* resume_task4 */
      }
      fw_state_bytes = 23u * sizeof(uint64_t);
   } else if (type == 2u && args->static_context_state &&
              args->static_context_state_len >= 8u * sizeof(uint64_t)) {
      /* DRM static compute state stream: [0]=size, [1..7] match PVR_FWIF_CDM_REGS_CSWITCH 1:1. */
      const uint64_t *st = (const uint64_t *)(uintptr_t)args->static_context_state;
      memcpy(fw_state, st + 1u, 7u * sizeof(uint64_t));
      fw_state_bytes = 7u * sizeof(uint64_t);
   }
   int32_t status = SunxiWddmCtxCreateEx(g.adapter, args->vm_context_handle, type, priority,
                                         type == 1u ? args->callstack_addr : 0ull,
                                         fw_state_bytes ? fw_state : NULL, fw_state_bytes,
                                         &handle);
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
 * sunxi_gpu.sys makes a job wait for one fence, and since 1.0.0.347 also for
 * a wait list of further ones (SUNXI_GPU_DEV_CAP_WAIT_LIST). Fences of
 * different firmware queues complete out of order, so with several of them
 * pending and no wait list, wait here until everything up to the latest has
 * completed (sunxi_gpu.sys counts completion contiguously) and submit
 * without a wait.
 */
/* Jobs that waited for several fences on the GPU (wait list), and the times
 * the CPU had to wait instead (no SUNXI_GPU_DEV_CAP_WAIT_LIST, the
 * C:\ProgramData\sunxi\nowaitlist switch, or too many fences). */
static int64_t stat_wait_lists, stat_cpu_waits;

/* Whether the kernel driver takes a wait list (DEV_QUERY capability). */
static bool wait_list_supported(void)
{
   static volatile LONG off = -1;   /* the switch, read once per process */
   if (off < 0)
      InterlockedExchange(&off, pvr_native_os_switch("nowaitlist") ? 1 : 0);
   lock();
   const bool kernel = g.adapter && (g.query.hdr.reserved & SUNXI_GPU_DEV_CAP_WAIT_LIST) != 0;
   unlock();
   return kernel && !off;
}

/* Whether the kernel driver supports fragment-only waits on combined renders. */
static bool wait_on_frag_supported(void)
{
   static volatile LONG off = -1;
   if (off < 0)
      InterlockedExchange(&off, pvr_native_os_switch("nowaitonfrag") ? 1 : 0);
   lock();
   const bool kernel = g.adapter && (g.query.hdr.reserved & SUNXI_GPU_DEV_CAP_WAIT_ON_FRAG) != 0;
   unlock();
   return kernel && !off;
}

static bool job_has_pending_wait(const struct drm_pvr_job *job)
{
   for (unsigned i = 0; i < job->sync_ops.count; i++) {
      const struct drm_pvr_sync_op *op = job_sync_op(job, i);
      if ((op->flags & DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_MASK) ||
          (op->flags & DRM_PVR_SYNC_OP_FLAG_SIGNAL))
         continue;
      struct fence fence;
      if (!sync_read(op->handle, &fence) || !fence.valid)
         return true;
      if (fence.signaled)
         continue;
      if (fence_query(fence.seq)) {
         sync_mark_signaled(op->handle, fence.seq);
         continue;
      }
      return true;
   }
   return false;
}

/* Cross-process GPU wait fences queued by consumers (e.g. DWM sampling a
 * flip-model surface published asynchronously via SHARE_ESC_QUERY pitch=3/4).
 * Drained into the next GPU submit's WAIT_LIST of the same descriptor (screen)
 * so the PowerVR firmware waits in hardware with zero CPU blocking on either
 * process. */
static struct {
   uint64_t seq;
   int fd;
} ext_waits[2 * SUNXI_GPU_SUBMIT_MAX_WAITS];
static unsigned ext_wait_count;
/* The descriptor of the ioctl that this thread is in. */
static __thread int ioctl_fd = -1;

void pvr_native_os_add_wait_seq(int fd, uint64_t seq)
{
   if (!seq || fence_query(seq))
      return;
   uint64_t evict = 0;
   lock();
   bool dup = false;
   unsigned same = 0, oldest = 0;
   for (unsigned i = ext_wait_count; i-- > 0;) {
      if (ext_waits[i].fd != fd)
         continue;
      dup |= ext_waits[i].seq == seq;
      same++;
      oldest = i;
   }
   if (!dup) {
      /* No room: the CPU waits for the oldest one instead. */
      if (same == SUNXI_GPU_SUBMIT_MAX_WAITS || ext_wait_count == ARRAY_SIZE(ext_waits)) {
         evict = ext_waits[oldest].seq;
         ext_wait_count--;
         memmove(&ext_waits[oldest], &ext_waits[oldest + 1],
                 (ext_wait_count - oldest) * sizeof(ext_waits[0]));
      }
      ext_waits[ext_wait_count].fd = fd;
      ext_waits[ext_wait_count++].seq = seq;
   }
   unlock();
   if (evict && !fence_query(evict) && g.adapter && !__atomic_load_n(&device_removed, __ATOMIC_ACQUIRE)) {
      uint64_t completed = 0;
      SunxiWddmFenceWait(g.adapter, evict, 5000u, &completed);
      note_completed_seq(completed);
   }
}

/*
 * The order between the screens of this process. Each screen is a queue on
 * the GPU of its own, and nothing says which jobs use a surface that devices
 * of two screens share (Direct3D wants a flush between the two, which tells
 * the driver nothing). So from the first such surface on, a job waits for the
 * newest job of every other screen: the order all devices had when they
 * shared one screen. Without such a surface the screens run independently.
 * Fills seqs (ORDER_SCREENS entries), returns the count.
 */
static unsigned screen_order_wait(uint64_t *seqs)
{
   unsigned n = 0;
   lock();
   for (unsigned i = 0; screens_ordered && i < screen_job_count; i++) {
      if (screen_jobs[i].fd != ioctl_fd)
         seqs[n++] = screen_jobs[i].seq;
   }
   unlock();
   return n;
}

/* The newest job of the screen this thread submits for is seq. */
static void screen_order_note(uint64_t seq)
{
   lock();
   unsigned i = 0;
   while (i < screen_job_count && screen_jobs[i].fd != ioctl_fd)
      i++;
   if (i == ORDER_SCREENS) {
      /* More screens than slots: the one with the oldest job goes. */
      i = 0;
      for (unsigned k = 1; k < ORDER_SCREENS; k++) {
         if (screen_jobs[k].seq < screen_jobs[i].seq)
            i = k;
      }
   } else if (i == screen_job_count) {
      screen_jobs[screen_job_count++].seq = 0;
   }
   screen_jobs[i].fd = ioctl_fd;
   screen_jobs[i].seq = MAX2(screen_jobs[i].seq, seq);
   unlock();
}

static int jobs_wait_fence(const struct drm_pvr_job *const *jobs, unsigned count, uint64_t extra,
                           uint64_t *wait_fence, SUNXI_GPU_ESC_WAIT_LIST *list)
{
   uint32_t own[16];
   unsigned own_count = 0;
   uint64_t first = 0, latest = 0;
   unsigned pending = 0; /* 0, 1, or 2 for several different fences */
   /* The different pending fences, for a wait list; more than fit = overflow. */
   uint64_t distinct[SUNXI_GPU_SUBMIT_MAX_WAITS + 1];
   unsigned distinct_count = 0;
   bool overflow = false;

   if (list)
      memset(list, 0, sizeof(*list));

   /* Drain any pending cross-process external wait fences first. */
   uint64_t ext_local[SUNXI_GPU_SUBMIT_MAX_WAITS + ORDER_SCREENS];
   unsigned ext_n = screen_order_wait(ext_local);
   if (__atomic_load_n(&ext_wait_count, __ATOMIC_ACQUIRE) > 0) {
      lock();
      unsigned kept = 0;
      for (unsigned i = 0; i < ext_wait_count; i++) {
         if (ext_waits[i].fd == ioctl_fd && ext_n < ARRAY_SIZE(ext_local))
            ext_local[ext_n++] = ext_waits[i].seq;
         else
            ext_waits[kept++] = ext_waits[i];
      }
      ext_wait_count = kept;
      unlock();
   }
   for (unsigned i = 0; i < ext_n; i++) {
      const uint64_t s = ext_local[i];
      if (!s || fence_query(s))
         continue;
      if (!pending) {
         first = s;
         pending = 1;
      } else if (s != first) {
         pending = 2;
      }
      latest = MAX2(latest, s);
      bool known = false;
      for (unsigned k = 0; k < distinct_count; k++)
         known |= distinct[k] == s;
      if (!known) {
         if (distinct_count < ARRAY_SIZE(distinct))
            distinct[distinct_count++] = s;
         else
            overflow = true;
      }
   }

   if (extra && !fence_query(extra)) {
      if (!pending) {
         first = extra;
         pending = 1;
      } else if (extra != first) {
         pending = 2;
      }
      latest = MAX2(latest, extra);
      bool known = false;
      for (unsigned k = 0; k < distinct_count; k++)
         known |= distinct[k] == extra;
      if (!known) {
         if (distinct_count < ARRAY_SIZE(distinct))
            distinct[distinct_count++] = extra;
         else
            overflow = true;
      }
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
         bool known = false;
         for (unsigned k = 0; k < distinct_count; k++)
            known |= distinct[k] == fence.seq;
         if (!known) {
            if (distinct_count < ARRAY_SIZE(distinct))
               distinct[distinct_count++] = fence.seq;
            else
               overflow = true;
         }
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
   /* sunxi_gpu.sys 1.0.0.347+: the GPU waits for all of them. */
   if (list && !overflow && wait_list_supported()) {
      *wait_fence = distinct[0];
      list->count = distinct_count - 1;
      for (unsigned k = 1; k < distinct_count; k++)
         list->fences[k - 1] = distinct[k];
      p_atomic_inc(&stat_wait_lists);
      return 0;
   }
   p_atomic_inc(&stat_cpu_waits);
   for (unsigned k = 0; k < distinct_count; k++) {
      if (fence_query(distinct[k]))
         continue;
      uint64_t completed = 0;
      int32_t status = SunxiWddmFenceWait(g.adapter, distinct[k], 5000u, &completed);
      if (status) {
         trace("wait for fence %llu (completed %llu): NTSTATUS 0x%08x\n", (unsigned long long)distinct[k],
               (unsigned long long)completed, (unsigned)status);
         return -EIO;
      }
      note_completed_seq(completed);
   }
   if (overflow && !fence_query(latest)) {
      uint64_t completed = 0;
      int32_t status = SunxiWddmFenceWait(g.adapter, latest, 5000u, &completed);
      if (status) {
         trace("wait for fence %llu (completed %llu): NTSTATUS 0x%08x\n", (unsigned long long)latest,
               (unsigned long long)completed, (unsigned)status);
         return -EIO;
      }
      note_completed_seq(completed);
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

/*
 * GPU engine time for the OS (sunxi_gpu_uapi.h SUNXI_GPU_TRACK_CMD): the
 * newest sequence submitted per WDDM node, 0 = 3D (combined render, TQ 3D),
 * 1 = compute (CDM), 2 = copy (TDM). The d3d10umd frontend sends a tracking
 * packet for it on its own context of that node after a flush.
 */
static void track_note(uint32_t dm, uint64_t seq)
{
   if (!seq || (seq & SUNXI_VIDSCH_FENCE_TAG))
      return;
   const unsigned node = dm == SunxiGpuDmCdm ? 1 : (dm == SunxiGpuDmTdm || dm == SunxiGpuDmTq3d) ? 2 : 0;
   for (;;) {
      const LONG64 cur = InterlockedCompareExchange64(&track_seq[node], 0, 0);
      if ((uint64_t)cur >= seq ||
          InterlockedCompareExchange64(&track_seq[node], (LONG64)seq, cur) == cur)
         break;
   }
}

/* See win32/pvr_native_win32.h. */
bool pvr_native_os_track_supported(void)
{
   static volatile LONG off = -1;   /* the switch, read once per process */
   if (off < 0)
      InterlockedExchange(&off, pvr_native_os_switch("notrack") ? 1 : 0);
   lock();
   const bool kernel = g.adapter && (g.query.hdr.reserved & SUNXI_GPU_DEV_CAP_TRACK) != 0;
   unlock();
   return kernel && !off && !InterlockedCompareExchange(&device_removed, 0, 0);
}

bool pvr_native_os_video_nodes_supported(void)
{
   if (!pvr_native_os_track_supported())
      return false;
   lock();
   const bool kernel = g.adapter && (g.query.hdr.reserved & SUNXI_GPU_DEV_CAP_VIDEO_NODES) != 0;
   unlock();
   return kernel;
}

uint64_t pvr_native_os_track_seq(unsigned node)
{
   return node < ARRAY_SIZE(track_seq) ? (uint64_t)InterlockedCompareExchange64(&track_seq[node], 0, 0) : 0;
}

bool pvr_native_os_mpo_supported(void)
{
   static volatile LONG off = -1;
   if (off < 0)
      InterlockedExchange(&off, pvr_native_os_switch("nompo") ? 1 : 0);
   lock();
   const bool kernel = g.adapter && (g.query.hdr.reserved & SUNXI_GPU_DEV_CAP_MPO) != 0;
   unlock();
   return kernel && !off && !InterlockedCompareExchange(&device_removed, 0, 0);
}

bool pvr_native_os_tfbd_supported(void)
{
   static volatile LONG off = -1;
   if (off < 0)
      InterlockedExchange(&off, pvr_native_os_switch("notfbd") ? 1 : 0);
   lock();
   const bool kernel = g.adapter && (g.query.hdr.reserved & SUNXI_GPU_DEV_CAP_SCANOUT_TFBD) != 0;
   unlock();
   return kernel && !off && !InterlockedCompareExchange(&device_removed, 0, 0);
}

bool pvr_native_os_share_fence_supported(void)
{
   static volatile LONG off = -1;
   if (off < 0)
      InterlockedExchange(&off, pvr_native_os_switch("nosharefence") ? 1 : 0);
   lock();
   const bool kernel = g.adapter &&
                       (g.query.hdr.reserved & (SUNXI_GPU_DEV_CAP_SHARE_FENCE | SUNXI_GPU_DEV_CAP_WAIT_LIST)) ==
                          (SUNXI_GPU_DEV_CAP_SHARE_FENCE | SUNXI_GPU_DEV_CAP_WAIT_LIST);
   unlock();
   return kernel && !off && !InterlockedCompareExchange(&device_removed, 0, 0);
}

int pvr_native_os_process_gpu_priority(void)
{
   if (pvr_native_os_switch("noctxprio"))
      return 0;
   char env[32];
   DWORD envLen = GetEnvironmentVariableA("SUNXI_GPU_PRIORITY", env, (DWORD)sizeof(env));
   if (envLen > 0 && envLen < sizeof(env)) {
      if (_stricmp(env, "high") == 0 || strcmp(env, "2") == 0)
         return 1;
      if (_stricmp(env, "low") == 0 || strcmp(env, "0") == 0)
         return -1;
      if (_stricmp(env, "normal") == 0 || strcmp(env, "1") == 0)
         return 0;
   }
   /* Desktop Window Manager always gets high GPU priority so long app shaders
    * cannot stall desktop composition when hardware context switching is on. */
   char modPath[MAX_PATH];
   DWORD modLen = GetModuleFileNameA(NULL, modPath, (DWORD)sizeof(modPath));
   if (modLen > 0 && modLen < sizeof(modPath)) {
      const char *base = strrchr(modPath, '\\');
      base = base ? base + 1 : modPath;
      if (_stricmp(base, "dwm.exe") == 0)
         return 1;
   }
   /* Query Windows WDDM process GPU scheduling priority class (0=Idle, 1=BelowNormal,
    * 2=Normal, 3=AboveNormal, 4=High, 5=Realtime). */
   typedef LONG (APIENTRY *PFN_GetProcSchedPrio)(HANDLE, UINT *);
   static volatile LONG s_resolved = 0;
   static PFN_GetProcSchedPrio s_fn = NULL;
   if (!InterlockedCompareExchange(&s_resolved, 0, 0)) {
      HMODULE hm = GetModuleHandleA("gdi32.dll");
      PFN_GetProcSchedPrio fn = hm ? (PFN_GetProcSchedPrio)GetProcAddress(hm, "D3DKMTGetProcessSchedulingPriorityClass") : NULL;
      if (!fn) {
         hm = GetModuleHandleA("win32u.dll");
         fn = hm ? (PFN_GetProcSchedPrio)GetProcAddress(hm, "D3DKMTGetProcessSchedulingPriorityClass") : NULL;
      }
      s_fn = fn;
      InterlockedExchange(&s_resolved, 1);
   }
   if (s_fn) {
      UINT prioClass = 2u;
      if (s_fn(GetCurrentProcess(), &prioClass) == 0) {
         if (prioClass >= 4u)
            return 1;
         if (prioClass <= 1u)
            return -1;
      }
   }
   const DWORD winPrio = GetPriorityClass(GetCurrentProcess());
   if (winPrio == REALTIME_PRIORITY_CLASS || winPrio == HIGH_PRIORITY_CLASS)
      return 1;
   if (winPrio == IDLE_PRIORITY_CLASS || winPrio == BELOW_NORMAL_PRIORITY_CLASS)
      return -1;
   return 0;
}

static int submit(const SUNXI_GPU_ESC_SUBMIT *request, const SUNXI_GPU_ESC_WAIT_LIST *waits,
                  const void *command, const void *fragment, uint64_t *signal_fence)
{
   const bool has_completed = (g.query.hdr.reserved & SUNXI_GPU_DEV_CAP_SUBMIT_COMPLETED) != 0u;
   uint64_t completed = 0;
   int32_t status = waits && waits->count ?
      SunxiWddmSubmitWaitListEx(g.adapter, request, waits, command, fragment, signal_fence,
                                has_completed ? &completed : NULL) :
      SunxiWddmSubmitEx(g.adapter, request, command, fragment, signal_fence,
                        has_completed ? &completed : NULL);
   const int64_t jobs = p_atomic_inc_return(&stat_jobs);
   if ((jobs & 4095) == 0 && (p_atomic_read(&stat_wait_lists) || p_atomic_read(&stat_cpu_waits)))
      trace("%lld jobs: %lld waited for several fences on the GPU, %lld on the CPU\n", (long long)jobs,
            (long long)p_atomic_read(&stat_wait_lists), (long long)p_atomic_read(&stat_cpu_waits));
   if (status) {
      trace("job for queue %u of context %u: NTSTATUS 0x%08x\n", request->dm, request->ctx_handle,
            (unsigned)status);
      return -EIO;
   }
   if (has_completed && completed)
      note_completed_seq(completed);
   track_note(request->dm, *signal_fence);
   screen_order_note(*signal_fence);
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
   SUNXI_GPU_ESC_WAIT_LIST waits;
   const bool frag_only_wait = wait_on_frag_supported() && !screens_ordered && !job_has_pending_wait(geometry);
   int ret = jobs_wait_fence(jobs, count, 0, &request.wait_fence, &waits);
   if (ret)
      return ret;
   if (frag_only_wait && request.wait_fence)
      request.flags |= SUNXI_GPU_SUBMIT_FLAG_WAIT_ON_FRAG;
   const bool geom_fence = (g.query.hdr.reserved & SUNXI_GPU_DEV_CAP_GEOM_FENCE) != 0u;
   if (geom_fence)
      request.flags |= SUNXI_GPU_SUBMIT_FLAG_GEOM_FENCE;

   uint64_t seq = 0;
   ret = submit(&request, &waits, &geometry_cmd, &fragment_cmd, &seq);
   if (!ret) {
      if (geom_fence && seq > 1u && !(seq & SUNXI_VIDSCH_FENCE_TAG)) {
         jobs_signal(&geometry, 1, seq - 1u);
         jobs_signal(jobs + 1, count - 1, seq);
      } else {
         jobs_signal(jobs, count, seq);
      }
   }
   return ret;
}

static int submit_compute(const struct drm_pvr_job *job)
{
   if (job->flags & DRM_PVR_SUBMIT_JOB_COMPUTE_CMD_TIMESTAMP) {
      if (job->cmd_stream_len < 2u * sizeof(uint32_t))
         return -EINVAL;
      const uint32_t *ts_stream = (const uint32_t *)job_stream(job);
      const uint32_t bo_handle = ts_stream[0];
      const uint32_t bo_offset = ts_stream[1];
      uint64_t wait_fence = 0;
      int ret = jobs_wait_fence(&job, 1, 0, &wait_fence, NULL);
      if (ret)
         return ret;
      if (wait_fence) {
         uint64_t completed = 0;
         int32_t status = SunxiWddmFenceWait(g.adapter, wait_fence, 5000u, &completed);
         if (status)
            return nt_errno(status);
      }
      const uint64_t now = wddm_timestamp_ns();
      lock();
      struct bo *bo = _mesa_hash_table_u64_search(g.bos, bo_handle);
      const bool ok = bo && bo->map && (uint64_t)bo_offset + sizeof(uint64_t) <= bo->size;
      if (ok) {
         *(volatile uint64_t *)((uint8_t *)bo->map + bo_offset) = now;
         MemoryBarrier();
      }
      unlock();
      if (!ok)
         return -ENOENT;
      jobs_signal(&job, 1, 0);
      return 0;
   }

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
   SUNXI_GPU_ESC_WAIT_LIST waits;
   int ret = jobs_wait_fence(&job, 1, 0, &request.wait_fence, &waits);
   if (ret)
      return ret;

   uint64_t seq = 0;
   ret = submit(&request, &waits, &cmd, NULL, &seq);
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
   SUNXI_GPU_ESC_WAIT_LIST waits;
   int ret = jobs_wait_fence(&job, 1, previous, &request.wait_fence, &waits);
   if (ret)
      return ret;

   ret = submit(&request, &waits, &cmd, NULL, seq);
   if (!ret)
      jobs_signal(&job, 1, *seq);
   return ret;
}

/* Whether the kernel driver runs several transfer commands behind one kick
 * (DEV_QUERY SUNXI_GPU_DEV_CAP_BATCH; switch C:\ProgramData\sunxi\nobatch). */
static bool batch_supported(void)
{
   static volatile LONG off = -1;   /* the switch, read once per process */
   if (off < 0)
      InterlockedExchange(&off, pvr_native_os_switch("nobatch") ? 1 : 0);
   lock();
   const bool kernel = g.adapter && (g.query.hdr.reserved & SUNXI_GPU_DEV_CAP_BATCH) != 0;
   unlock();
   return kernel && !off;
}

/* Transfer jobs that follow each other on one context (a mipmap chain): one
 * submission, so one kick and one firmware CCB pass instead of one per level.
 * The firmware runs a queue's commands in order, so the waits between them
 * go away; the last command's fence signals every job of the group. */
static int submit_transfers(const struct drm_pvr_job *const *jobs, unsigned count, uint64_t previous,
                            uint64_t *seq)
{
   struct rogue_fwif_cmd_transfer cmds[SUNXI_GPU_SUBMIT_BATCH_MAX_CMDS];
   uint32_t job_num = 0;
   for (unsigned k = 0; k < count; k++) {
      job_num = p_atomic_inc_return(&g.job_num);
      memset(&cmds[k], 0, sizeof(cmds[k]));
      cmds[k].cmn.frame_num = job_num;
      wddm_transfer_cmd_stream_load(&cmds[k], job_stream(jobs[k]), jobs[k]->cmd_stream_len, &g.info);
      if (jobs[k]->flags & DRM_PVR_SUBMIT_JOB_TRANSFER_CMD_SINGLE_CORE)
         cmds[k].flags |= ROGUE_FWIF_CMDTRANSFER_SINGLE_CORE;
   }

   SUNXI_GPU_ESC_SUBMIT request;
   memset(&request, 0, sizeof(request));
   request.ctx_handle = jobs[0]->context_handle;
   request.dm = SunxiGpuDmTq3d;
   request.ext_job_ref = job_num;
   request.flags = SUNXI_GPU_SUBMIT_FLAG_BATCH;
   request.cmd_bytes = count * sizeof(cmds[0]);
   request.frag_bytes = sizeof(cmds[0]);
   SUNXI_GPU_ESC_WAIT_LIST waits;
   int ret = jobs_wait_fence(jobs, count, previous, &request.wait_fence, &waits);
   if (ret)
      return ret;

   ret = submit(&request, &waits, cmds, NULL, seq);
   if (!ret)
      jobs_signal(jobs, count, *seq);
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
      case DRM_PVR_JOB_TYPE_TRANSFER_FRAG: {
         const struct drm_pvr_job *group[SUNXI_GPU_SUBMIT_BATCH_MAX_CMDS] = { job };
         unsigned n = 1;
         if (batch_supported()) {
            for (; i + n < count && n < ARRAY_SIZE(group) &&
                   (n + 1) * sizeof(struct rogue_fwif_cmd_transfer) <= SUNXI_GPU_SUBMIT_BATCH_MAX_BYTES &&
                   JOB(i + n)->type == DRM_PVR_JOB_TYPE_TRANSFER_FRAG &&
                   JOB(i + n)->context_handle == job->context_handle; n++)
               group[n] = JOB(i + n);
         }
         ret = n > 1 ? submit_transfers(group, n, transfer, &transfer) : submit_transfer(job, transfer, &transfer);
         i += n;
         break;
      }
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

/* Stats (C:\\ProgramData\\sunxi\\nativestats): count and time per DRM ioctl
 * number, to the trace every 8192 ioctls of the process. */
static volatile LONG64 ioctl_count[256], ioctl_ticks[256];
static volatile LONG ioctl_total;

static void ioctl_report(void)
{
   LARGE_INTEGER f;
   QueryPerformanceFrequency(&f);
   char line[1024];
   int len = snprintf(line, sizeof(line), "ioctls (nr count us) over 8192:");
   for (unsigned nr = 0; nr < 256 && len > 0 && len < (int)sizeof(line) - 40; ++nr) {
      const LONG64 n = InterlockedExchange64(&ioctl_count[nr], 0);
      const LONG64 t = InterlockedExchange64(&ioctl_ticks[nr], 0);
      if (n)
         len += snprintf(line + len, sizeof(line) - len, " 0x%02x:%lld/%lld", nr, (long long)n,
                         (long long)(t * 1000000 / f.QuadPart));
   }
   if (pvr_native_os_switch("nativestats"))
      trace("%s\n", line);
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
   else if (kind == FD_DEVICE) {
      ioctl_fd = fd;
      static volatile LONG stats_on = -1;
      LONG st = stats_on;
      if (st < 0) {
         st = pvr_native_os_switch("nativestats") ? 1 : 0;
         InterlockedExchange(&stats_on, st);
      }
      if (st) {
         LARGE_INTEGER t0, t1;
         QueryPerformanceCounter(&t0);
         ret = device_ioctl(request, arg);
         QueryPerformanceCounter(&t1);
         const unsigned nr = (unsigned)(request & 0xff);
         InterlockedIncrement64(&ioctl_count[nr]);
         InterlockedAdd64(&ioctl_ticks[nr], t1.QuadPart - t0.QuadPart);
         if (InterlockedIncrement(&ioctl_total) % 8192 == 0)
            ioctl_report();
      } else {
         ret = device_ioctl(request, arg);
      }
   } else if (kind == FD_SYNC_FILE)
      ret = request == SYNC_IOC_FILE_INFO ? 0 : -EINVAL;
   else
      ret = -EBADF;
   if (ret < 0) {
      errno = -ret;
      return -1;
   }
   return 0;
}
