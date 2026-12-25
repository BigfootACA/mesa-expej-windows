/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

/**
 * \file pco.c
 *
 * \brief Main compiler interface.
 */

#include "compiler/glsl_types.h"
#include "nir_serialize.h"
#include "pco.h"
#include "pco_internal.h"
#include "util/blob.h"
#include "util/hash_table.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/ralloc.h"
#include "util/shader_stats.h"
#include "util/u_thread.h"

#include <assert.h>
#include <stdbool.h>
#include <inttypes.h>
#include <stdio.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

struct pco_internal_cache_entry {
   struct list_head link;
   uint8_t key[32];
   pco_data data;
   unsigned binary_size;
   uint8_t binary[];
};

static uint32_t pco_internal_cache_hash(const void *key)
{
   return _mesa_hash_data(key, 32);
}

static bool pco_internal_cache_equal(const void *a, const void *b)
{
   return memcmp(a, b, 32) == 0;
}

static void pco_internal_cache_entry_free(struct hash_entry *entry)
{
   free(entry->data);
}

/**
 * \brief PCO compiler context destructor.
 *
 * \param[in,out] ptr PCO compiler context pointer.
 */
static void pco_ctx_destructor(void *ptr)
{
   pco_ctx *ctx = ptr;
   if (util_queue_is_initialized(&ctx->compile_queue))
      util_queue_destroy(&ctx->compile_queue);
   if (debug_get_bool_option("PCO_INTERNAL_CACHE_STATS", false))
      fprintf(stderr, "PCO internal cache: hits=%" PRIu64 " misses=%" PRIu64 "\n",
              ctx->internal_cache_hits, ctx->internal_cache_misses);
   if (ctx->internal_cache)
      _mesa_hash_table_destroy(ctx->internal_cache, pco_internal_cache_entry_free);
   simple_mtx_destroy(&ctx->internal_cache_mutex);
   glsl_type_singleton_decref();
}

void pco_ctx_enable_compile_queue(pco_ctx *ctx)
{
   util_queue_init(&ctx->compile_queue, "pvr-compile", 8, 1, 0, NULL);
}

struct pco_compile_job {
   pco_ctx *ctx;
   nir_shader *nir;
   pco_data *data;
   void *mem_ctx;
   pco_shader *result;
};

/* ============================================================================
 * Persistent Rogue USC Shader Disk Cache (shared across D3D12/D3D11/D3D9/GL/CL/VK)
 * ============================================================================ */

#ifdef _WIN32
#define PCO_DISK_CACHE_MAGIC   0x53585553u /* 'SXUS' */
#define PCO_DISK_CACHE_VERSION 1u
#define PCO_DISK_CACHE_MAX_BIN (256u * 1024u)
#define PCO_RAM_CACHE_SLOTS    256u

struct pco_disk_cache_hdr {
   uint32_t magic;
   uint32_t version;
   uint64_t build_stamp;
   uint32_t data_size;
   uint32_t stats_size;
   uint32_t binary_size;
   uint32_t reserved;
   blake3_hash payload_hash;
};

struct pco_ram_cache_entry {
   bool valid;
   blake3_hash key;
   uint64_t lru;
   pco_data data;
   struct pvr_stats stats;
   unsigned binary_size;
   uint8_t *binary;
};

static SRWLOCK g_pco_dc_lock = SRWLOCK_INIT;
static bool g_pco_dc_inited = false;
static bool g_pco_dc_disabled = false;
static uint64_t g_pco_dc_stamp = 0;
static wchar_t g_pco_dc_dir[MAX_PATH];
static uint64_t g_pco_dc_lru = 0;
static struct pco_ram_cache_entry g_pco_ram_cache[PCO_RAM_CACHE_SLOTS];
static uint64_t g_pco_dc_hits = 0;
static uint64_t g_pco_dc_misses = 0;
static uint64_t g_pco_dc_disk_hits = 0;

static uint64_t pco_compute_module_stamp(void)
{
   HMODULE mod = NULL;
   if (GetModuleHandleExW(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
          (LPCWSTR)&pco_compute_module_stamp, &mod) && mod) {
      const IMAGE_DOS_HEADER *dos = (const IMAGE_DOS_HEADER *)mod;
      if (dos->e_magic == IMAGE_DOS_SIGNATURE) {
         const IMAGE_NT_HEADERS *nt =
            (const IMAGE_NT_HEADERS *)((const uint8_t *)mod + dos->e_lfanew);
         if (nt->Signature == IMAGE_NT_SIGNATURE) {
            return ((uint64_t)nt->FileHeader.TimeDateStamp << 32) |
                   (uint64_t)nt->OptionalHeader.SizeOfImage;
         }
      }
   }
   return 0x5358555300000001ULL;
}

static void pco_ensure_dir_tree(const wchar_t *path)
{
   wchar_t tmp[MAX_PATH];
   size_t len = wcslen(path);
   if (!len || len >= MAX_PATH) return;
   memcpy(tmp, path, (len + 1) * sizeof(wchar_t));
   for (size_t i = 3; i < len; ++i) {
      if (tmp[i] == L'\\' || tmp[i] == L'/') {
         wchar_t saved = tmp[i];
         tmp[i] = L'\0';
         CreateDirectoryW(tmp, NULL);
         tmp[i] = saved;
      }
   }
   CreateDirectoryW(tmp, NULL);
}

static void pco_dc_init_locked(void)
{
   if (g_pco_dc_inited) return;
   g_pco_dc_inited = true;
   g_pco_dc_stamp = pco_compute_module_stamp();

   wchar_t envBuf[MAX_PATH];
   DWORD n = GetEnvironmentVariableW(L"SUNXI_NO_SHADER_CACHE", envBuf, MAX_PATH);
   if (n > 0 && envBuf[0] == L'1') {
      g_pco_dc_disabled = true;
      return;
   }
#if defined(MESA_DEBUG) && MESA_DEBUG
   if (GetFileAttributesW(L"C:\\ProgramData\\sunxi\\noshadercache") != INVALID_FILE_ATTRIBUTES) {
      g_pco_dc_disabled = true;
      return;
   }
#endif

   g_pco_dc_dir[0] = L'\0';
   n = GetEnvironmentVariableW(L"SUNXI_SHADER_CACHE_DIR", envBuf, MAX_PATH - 16);
   if (n > 0 && n < MAX_PATH - 16) {
      _snwprintf(g_pco_dc_dir, MAX_PATH, L"%ls\\usc", envBuf);
   } else {
      n = GetEnvironmentVariableW(L"LOCALAPPDATA", envBuf, MAX_PATH - 32);
      if (n > 0 && n < MAX_PATH - 32) {
         _snwprintf(g_pco_dc_dir, MAX_PATH, L"%ls\\SunxiGpu\\ShaderCache\\usc", envBuf);
      } else {
         n = GetTempPathW(MAX_PATH - 32, envBuf);
         if (n > 0 && n < MAX_PATH - 32) {
            if (envBuf[n - 1] == L'\\') envBuf[n - 1] = L'\0';
            _snwprintf(g_pco_dc_dir, MAX_PATH, L"%ls\\SunxiGpu\\ShaderCache\\usc", envBuf);
         }
      }
   }
   if (g_pco_dc_dir[0])
      pco_ensure_dir_tree(g_pco_dc_dir);
}

static void pco_dc_clear_dir(const wchar_t *dir)
{
   if (!dir || !dir[0]) return;
   wchar_t pat[MAX_PATH];
   _snwprintf(pat, MAX_PATH, L"%ls\\*", dir);
   WIN32_FIND_DATAW fd;
   HANDLE h = FindFirstFileW(pat, &fd);
   if (h == INVALID_HANDLE_VALUE) return;
   do {
      if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0)
         continue;
      wchar_t sub[MAX_PATH];
      _snwprintf(sub, MAX_PATH, L"%ls\\%ls", dir, fd.cFileName);
      if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
         pco_dc_clear_dir(sub);
         RemoveDirectoryW(sub);
      } else {
         DeleteFileW(sub);
      }
   } while (FindNextFileW(h, &fd));
   FindClose(h);
}

static bool pco_dc_can_cache(const nir_shader *nir, const pco_data *data)
{
   if (!nir || !data) return false;
   if ((nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_GEOMETRY) &&
       data->vs.xfb_info != NULL)
      return false;
   for (unsigned i = 0; i < ARRAY_SIZE(data->common.desc_sets); ++i) {
      if (data->common.desc_sets[i].bindings != NULL)
         return false;
   }
   return true;
}

static bool pco_dc_compute_key(pco_ctx *ctx, const nir_shader *nir, const pco_data *data,
                               blake3_hash out_key)
{
   struct blob b;
   blob_init(&b);
   nir_serialize(&b, nir, true);
   if (b.out_of_memory || !b.size) {
      blob_finish(&b);
      return false;
   }
   struct mesa_blake3 h;
   _mesa_blake3_init(&h);
   const uint32_t magic = PCO_DISK_CACHE_MAGIC;
   const uint32_t ver = PCO_DISK_CACHE_VERSION;
   const uint64_t bvnc = ctx->dev_info
      ? (((uint64_t)ctx->dev_info->ident.b << 48) |
         ((uint64_t)ctx->dev_info->ident.v << 32) |
         ((uint64_t)ctx->dev_info->ident.n << 16) |
         (uint64_t)ctx->dev_info->ident.c)
      : 0ULL;
   _mesa_blake3_update(&h, &magic, sizeof(magic));
   _mesa_blake3_update(&h, &ver, sizeof(ver));
   _mesa_blake3_update(&h, &g_pco_dc_stamp, sizeof(g_pco_dc_stamp));
   _mesa_blake3_update(&h, &bvnc, sizeof(bvnc));
   _mesa_blake3_update(&h, data, sizeof(*data));
   _mesa_blake3_update(&h, b.data, b.size);
   _mesa_blake3_final(&h, out_key);
   blob_finish(&b);
   return true;
}

static void pco_dc_make_path(const wchar_t *root, const blake3_hash key,
                             wchar_t bucket[MAX_PATH], wchar_t filepath[MAX_PATH])
{
   char hex[BLAKE3_HEX_LEN];
   wchar_t whex[BLAKE3_HEX_LEN];
   _mesa_blake3_format(hex, key);
   for (int i = 0; i < 64; ++i)
      whex[i] = (wchar_t)(unsigned char)hex[i];
   whex[64] = L'\0';
   _snwprintf(bucket, MAX_PATH, L"%ls\\%lc%lc", root, whex[0], whex[1]);
   _snwprintf(filepath, MAX_PATH, L"%ls\\%lc%lc\\%ls.usc", root, whex[0], whex[1], whex);
}

static pco_shader *pco_dc_build_shader(pco_ctx *ctx, nir_shader *nir, void *mem_ctx,
                                       const pco_data *out_data,
                                       const struct pvr_stats *out_stats,
                                       const void *bin_data, unsigned bin_size)
{
   pco_shader *shader = pco_shader_create(ctx, nir, mem_ctx);
   if (!shader) return NULL;
   shader->data = *out_data;
   shader->is_grouped = true;
   shader->binary_stats = *out_stats;
   util_dynarray_init(&shader->binary, shader);
   void *dst = util_dynarray_resize_bytes(&shader->binary, bin_size, 1);
   if (!dst) {
      ralloc_free(shader);
      return NULL;
   }
   memcpy(dst, bin_data, bin_size);
   return shader;
}

static void pco_ram_cache_insert_locked(const blake3_hash key, const pco_data *data,
                                        const struct pvr_stats *stats,
                                        const void *bin, unsigned bin_size)
{
   if (!bin || !bin_size || bin_size > 64u * 1024u) return;
   size_t victim = 0;
   uint64_t oldest = UINT64_MAX;
   for (size_t i = 0; i < PCO_RAM_CACHE_SLOTS; ++i) {
      if (g_pco_ram_cache[i].valid && memcmp(g_pco_ram_cache[i].key, key, sizeof(blake3_hash)) == 0) {
         g_pco_ram_cache[i].lru = ++g_pco_dc_lru;
         return;
      }
      if (!g_pco_ram_cache[i].valid) { victim = i; oldest = 0; }
      else if (g_pco_ram_cache[i].lru < oldest) { oldest = g_pco_ram_cache[i].lru; victim = i; }
   }
   uint8_t *copy = (uint8_t *)malloc(bin_size);
   if (!copy) return;
   memcpy(copy, bin, bin_size);
   free(g_pco_ram_cache[victim].binary);
   g_pco_ram_cache[victim].valid = true;
   memcpy(g_pco_ram_cache[victim].key, key, sizeof(blake3_hash));
   g_pco_ram_cache[victim].lru = ++g_pco_dc_lru;
   g_pco_ram_cache[victim].data = *data;
   g_pco_ram_cache[victim].stats = *stats;
   g_pco_ram_cache[victim].binary_size = bin_size;
   g_pco_ram_cache[victim].binary = copy;
}

static pco_shader *pco_dc_lookup(pco_ctx *ctx, nir_shader *nir, const blake3_hash key, void *mem_ctx)
{
   wchar_t root[MAX_PATH] = {0};
   uint64_t stamp = 0;
   AcquireSRWLockExclusive(&g_pco_dc_lock);
   pco_dc_init_locked();
   if (g_pco_dc_disabled) {
      ReleaseSRWLockExclusive(&g_pco_dc_lock);
      return NULL;
   }
   for (size_t i = 0; i < PCO_RAM_CACHE_SLOTS; ++i) {
      if (g_pco_ram_cache[i].valid && memcmp(g_pco_ram_cache[i].key, key, sizeof(blake3_hash)) == 0) {
         g_pco_ram_cache[i].lru = ++g_pco_dc_lru;
         g_pco_dc_hits++;
         pco_shader *sh = pco_dc_build_shader(ctx, nir, mem_ctx,
                                              &g_pco_ram_cache[i].data,
                                              &g_pco_ram_cache[i].stats,
                                              g_pco_ram_cache[i].binary,
                                              g_pco_ram_cache[i].binary_size);
         ReleaseSRWLockExclusive(&g_pco_dc_lock);
         return sh;
      }
   }
   wcsncpy(root, g_pco_dc_dir, MAX_PATH - 1);
   stamp = g_pco_dc_stamp;
   ReleaseSRWLockExclusive(&g_pco_dc_lock);

   if (!root[0]) return NULL;
   wchar_t bucket[MAX_PATH], path[MAX_PATH];
   pco_dc_make_path(root, key, bucket, path);
   HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                          NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
   if (h == INVALID_HANDLE_VALUE)
      return NULL;

   LARGE_INTEGER fsz = {0};
   if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart < (LONGLONG)sizeof(struct pco_disk_cache_hdr) ||
       fsz.QuadPart > (LONGLONG)(sizeof(struct pco_disk_cache_hdr) + sizeof(pco_data) +
                                 sizeof(struct pvr_stats) + PCO_DISK_CACHE_MAX_BIN)) {
      CloseHandle(h);
      return NULL;
   }
   uint8_t *buf = (uint8_t *)malloc((size_t)fsz.QuadPart);
   if (!buf) { CloseHandle(h); return NULL; }
   DWORD got = 0;
   BOOL ok = ReadFile(h, buf, (DWORD)fsz.QuadPart, &got, NULL);
   CloseHandle(h);
   if (!ok || got != (DWORD)fsz.QuadPart) {
      free(buf);
      return NULL;
   }

   const struct pco_disk_cache_hdr *hdr = (const struct pco_disk_cache_hdr *)buf;
   const size_t expected = sizeof(*hdr) + sizeof(pco_data) + sizeof(struct pvr_stats) + hdr->binary_size;
   if (hdr->magic != PCO_DISK_CACHE_MAGIC || hdr->version != PCO_DISK_CACHE_VERSION ||
       hdr->build_stamp != stamp || hdr->data_size != sizeof(pco_data) ||
       hdr->stats_size != sizeof(struct pvr_stats) || !hdr->binary_size ||
       hdr->binary_size > PCO_DISK_CACHE_MAX_BIN || expected != (size_t)got) {
      free(buf);
      return NULL;
   }

   blake3_hash check_hash;
   _mesa_blake3_compute(buf + sizeof(*hdr), expected - sizeof(*hdr), check_hash);
   if (memcmp(check_hash, hdr->payload_hash, sizeof(blake3_hash)) != 0) {
      free(buf);
      return NULL;
   }

   const pco_data *out_data = (const pco_data *)(buf + sizeof(*hdr));
   const struct pvr_stats *out_stats = (const struct pvr_stats *)(buf + sizeof(*hdr) + sizeof(pco_data));
   const uint8_t *bin_data = buf + sizeof(*hdr) + sizeof(pco_data) + sizeof(struct pvr_stats);

   pco_shader *sh = pco_dc_build_shader(ctx, nir, mem_ctx, out_data, out_stats, bin_data, hdr->binary_size);
   if (sh) {
      AcquireSRWLockExclusive(&g_pco_dc_lock);
      pco_ram_cache_insert_locked(key, out_data, out_stats, bin_data, hdr->binary_size);
      g_pco_dc_hits++;
      g_pco_dc_disk_hits++;
      ReleaseSRWLockExclusive(&g_pco_dc_lock);
   }
   free(buf);
   return sh;
}

static void pco_dc_store(const blake3_hash key, pco_shader *shader)
{
   if (!shader || !shader->binary.size || shader->binary.size > PCO_DISK_CACHE_MAX_BIN)
      return;
   if ((shader->stage == MESA_SHADER_VERTEX || shader->stage == MESA_SHADER_GEOMETRY) &&
       shader->data.vs.xfb_info != NULL)
      return;
   for (unsigned i = 0; i < ARRAY_SIZE(shader->data.common.desc_sets); ++i) {
      if (shader->data.common.desc_sets[i].bindings != NULL)
         return;
   }

   struct pvr_stats stats = pco_get_pvr_stats(shader);
   wchar_t root[MAX_PATH] = {0};
   uint64_t stamp = 0;
   AcquireSRWLockExclusive(&g_pco_dc_lock);
   pco_dc_init_locked();
   if (g_pco_dc_disabled) {
      ReleaseSRWLockExclusive(&g_pco_dc_lock);
      return;
   }
   pco_ram_cache_insert_locked(key, &shader->data, &stats, shader->binary.data, (unsigned)shader->binary.size);
   g_pco_dc_misses++;
   wcsncpy(root, g_pco_dc_dir, MAX_PATH - 1);
   stamp = g_pco_dc_stamp;
   ReleaseSRWLockExclusive(&g_pco_dc_lock);

   if (!root[0]) return;
   wchar_t bucket[MAX_PATH], path[MAX_PATH], tmpPath[MAX_PATH];
   pco_dc_make_path(root, key, bucket, path);
   CreateDirectoryW(bucket, NULL);
   _snwprintf(tmpPath, MAX_PATH, L"%ls.%lu.%lu.tmp", path, GetCurrentProcessId(), GetCurrentThreadId());

   const size_t total = sizeof(struct pco_disk_cache_hdr) + sizeof(pco_data) +
                        sizeof(struct pvr_stats) + shader->binary.size;
   uint8_t *buf = (uint8_t *)malloc(total);
   if (!buf) return;
   struct pco_disk_cache_hdr *hdr = (struct pco_disk_cache_hdr *)buf;
   memset(hdr, 0, sizeof(*hdr));
   hdr->magic = PCO_DISK_CACHE_MAGIC;
   hdr->version = PCO_DISK_CACHE_VERSION;
   hdr->build_stamp = stamp;
   hdr->data_size = (uint32_t)sizeof(pco_data);
   hdr->stats_size = (uint32_t)sizeof(struct pvr_stats);
   hdr->binary_size = (uint32_t)shader->binary.size;
   memcpy(buf + sizeof(*hdr), &shader->data, sizeof(pco_data));
   memcpy(buf + sizeof(*hdr) + sizeof(pco_data), &stats, sizeof(struct pvr_stats));
   memcpy(buf + sizeof(*hdr) + sizeof(pco_data) + sizeof(struct pvr_stats),
          shader->binary.data, shader->binary.size);
   _mesa_blake3_compute(buf + sizeof(*hdr), total - sizeof(*hdr), hdr->payload_hash);

   HANDLE h = CreateFileW(tmpPath, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
   if (h != INVALID_HANDLE_VALUE) {
      DWORD written = 0;
      BOOL ok = WriteFile(h, buf, (DWORD)total, &written, NULL);
      CloseHandle(h);
      if (ok && written == (DWORD)total) {
         if (!MoveFileExW(tmpPath, path, MOVEFILE_REPLACE_EXISTING))
            DeleteFileW(tmpPath);
      } else {
         DeleteFileW(tmpPath);
      }
   }
   free(buf);
}

void pco_disk_cache_control(uint32_t flags)
{
   wchar_t clearDir[MAX_PATH] = {0};
   AcquireSRWLockExclusive(&g_pco_dc_lock);
   pco_dc_init_locked();
   if (flags & PCO_DISK_CACHE_CTRL_DISABLE) g_pco_dc_disabled = true;
   if (flags & PCO_DISK_CACHE_CTRL_ENABLE) g_pco_dc_disabled = false;
   if (flags & PCO_DISK_CACHE_CTRL_CLEAR) {
      for (size_t i = 0; i < PCO_RAM_CACHE_SLOTS; ++i) {
         free(g_pco_ram_cache[i].binary);
         memset(&g_pco_ram_cache[i], 0, sizeof(g_pco_ram_cache[i]));
      }
      g_pco_dc_hits = 0;
      g_pco_dc_misses = 0;
      g_pco_dc_disk_hits = 0;
      wcsncpy(clearDir, g_pco_dc_dir, MAX_PATH - 1);
   }
   ReleaseSRWLockExclusive(&g_pco_dc_lock);
   if (clearDir[0])
      pco_dc_clear_dir(clearDir);
}

void pco_disk_cache_get_stats(uint64_t *hits, uint64_t *misses, uint64_t *disk_hits)
{
   AcquireSRWLockShared(&g_pco_dc_lock);
   if (hits) *hits = g_pco_dc_hits;
   if (misses) *misses = g_pco_dc_misses;
   if (disk_hits) *disk_hits = g_pco_dc_disk_hits;
   ReleaseSRWLockShared(&g_pco_dc_lock);
}
#else
void pco_disk_cache_control(uint32_t flags) { (void)flags; }
void pco_disk_cache_get_stats(uint64_t *hits, uint64_t *misses, uint64_t *disk_hits)
{
   if (hits) *hits = 0;
   if (misses) *misses = 0;
   if (disk_hits) *disk_hits = 0;
}
#endif

static void pco_run_compile_job(void *arg)
{
   struct pco_compile_job *job = arg;
#ifdef _WIN32
   blake3_hash cache_key;
   bool use_cache = pco_dc_can_cache(job->nir, job->data);
   if (use_cache) {
      AcquireSRWLockExclusive(&g_pco_dc_lock);
      pco_dc_init_locked();
      const bool disabled = g_pco_dc_disabled;
      ReleaseSRWLockExclusive(&g_pco_dc_lock);
      if (disabled) {
         use_cache = false;
      } else if (pco_dc_compute_key(job->ctx, job->nir, job->data, cache_key)) {
         job->result = pco_dc_lookup(job->ctx, job->nir, cache_key, job->mem_ctx);
         if (job->result)
            return;
      } else {
         use_cache = false;
      }
   }
#endif
   job->result = pco_trans_nir(job->ctx, job->nir, job->data, job->mem_ctx);
   if (job->result) {
      if (pco_process_ir(job->ctx, job->result)) {
         pco_encode_ir(job->ctx, job->result);
#ifdef _WIN32
         if (use_cache)
            pco_dc_store(cache_key, job->result);
#endif
      } else {
         ralloc_free(job->result);
         job->result = NULL;
      }
   }
}

struct pco_worker_call {
   void (*execute)(void *);
   void *data;
};

static void pco_worker_execute(void *arg, void *unused, int thread_index)
{
   struct pco_worker_call *call = arg;
   call->execute(call->data);
}

/* Lowering and code generation share one allocation arena and stay ordered
 * with the caller. A nested stage already owns the compiler thread. */
void pco_run_on_compiler(pco_ctx *ctx, void (*execute)(void *), void *data)
{
   if (!util_queue_is_initialized(&ctx->compile_queue) ||
       u_thread_is_self(ctx->compile_queue.threads[0])) {
      execute(data);
      return;
   }
   struct pco_worker_call call = { execute, data };
   struct util_queue_fence fence;
   util_queue_fence_init(&fence);
   util_queue_add_job(&ctx->compile_queue, &call, &fence, pco_worker_execute, NULL, 0);
   util_queue_fence_wait(&fence);
   util_queue_fence_destroy(&fence);
}

static void pco_queued_call_free(void *arg, void *unused, int thread_index)
{
   free(arg);
}

bool pco_queue_on_compiler(pco_ctx *ctx, struct util_queue_fence *fence,
                           void (*execute)(void *), void *data)
{
   if (!util_queue_is_initialized(&ctx->compile_queue))
      return false;
   struct pco_worker_call *call = malloc(sizeof(*call));
   if (!call)
      return false;
   *call = (struct pco_worker_call){ execute, data };
   util_queue_add_job(&ctx->compile_queue, call, fence, pco_worker_execute, pco_queued_call_free, 0);
   return true;
}

bool pco_on_compiler_thread(pco_ctx *ctx)
{
   return util_queue_is_initialized(&ctx->compile_queue) &&
          u_thread_is_self(ctx->compile_queue.threads[0]);
}

pco_shader *pco_compile_shader(pco_ctx *ctx, nir_shader *nir, pco_data *data, void *mem_ctx)
{
   struct pco_compile_job job = { .ctx = ctx, .nir = nir, .data = data, .mem_ctx = mem_ctx };
   pco_run_on_compiler(ctx, pco_run_compile_job, &job);
   return job.result;
}

/**
 * \brief Allocates and sets up a PCO compiler context.
 *
 * \param[in] dev_info Device info.
 * \param[in] mem_ctx Ralloc memory allocation context.
 * \return The PCO compiler context, or NULL on failure.
 */
pco_ctx *pco_ctx_create(const struct pvr_device_info *dev_info, void *mem_ctx)
{
   pco_ctx *ctx = rzalloc_size(mem_ctx, sizeof(*ctx));
   if (!ctx)
      return NULL;

   ctx->dev_info = dev_info;
   simple_mtx_init(&ctx->internal_cache_mutex, mtx_plain);
   list_inithead(&ctx->internal_cache_lru);
   if (debug_get_bool_option("PCO_INTERNAL_CACHE", true))
      ctx->internal_cache = _mesa_hash_table_create(NULL,
                                                   pco_internal_cache_hash,
                                                   pco_internal_cache_equal);

   pco_debug_init();

#ifndef NDEBUG
   /* Ensure NIR debug variables are processed. */
   nir_process_debug_variable();
#endif /* NDEBUG */

   glsl_type_singleton_init_or_ref();
   ralloc_set_destructor(ctx, pco_ctx_destructor);

   return ctx;
}

void pco_ctx_setup_usclib(pco_ctx *ctx, const void *data, unsigned size)
{
   struct blob_reader blob_reader;
   blob_reader_init(&blob_reader, data, size);
   ctx->usclib = nir_deserialize(ctx, pco_nir_options(), &blob_reader);
}

/**
 * \brief Updates the device info for a PCO compiler context.
 *
 * \param[in,out] ctx PCO compiler context.
 * \param[in] dev_info Device info.
 */
void pco_ctx_update_dev_info(pco_ctx *ctx,
                             const struct pvr_device_info *dev_info)
{
   simple_mtx_lock(&ctx->internal_cache_mutex);
   if (ctx->internal_cache)
      _mesa_hash_table_clear(ctx->internal_cache, pco_internal_cache_entry_free);
   list_inithead(&ctx->internal_cache_lru);
   ctx->dev_info = dev_info;
   simple_mtx_unlock(&ctx->internal_cache_mutex);
}

/**
 * \brief Allocates and sets up a PCO shader from a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in] nir The NIR shader.
 * \return The PCO shader, or NULL on failure.
 */
pco_shader *pco_shader_create(pco_ctx *ctx, nir_shader *nir, void *mem_ctx)
{
   pco_shader *shader = rzalloc_size(mem_ctx, sizeof(*shader));
   if (!shader)
      return NULL;

   shader->ctx = ctx;
   shader->nir = nir;
   shader->stage = nir->info.stage;
   shader->name = ralloc_strdup(shader, nir->info.name);
   shader->is_internal = nir->info.internal;
   shader->is_grouped = false;
   list_inithead(&shader->funcs);

   return shader;
}

bool pco_internal_shader_cache_enabled(pco_ctx *ctx)
{
   return ctx->internal_cache != NULL;
}

pco_shader *pco_internal_shader_cache_get(pco_ctx *ctx,
                                          const uint8_t key[32],
                                          nir_shader *nir)
{
   pco_shader *shader = NULL;
   if (!ctx->internal_cache)
      return NULL;

   simple_mtx_lock(&ctx->internal_cache_mutex);
   struct hash_entry *entry = _mesa_hash_table_search(ctx->internal_cache, key);
   if (entry) {
      struct pco_internal_cache_entry *cached = entry->data;
      shader = pco_shader_create(ctx, nir, NULL);
      if (shader) {
         shader->data = cached->data;
         shader->is_grouped = true;
         util_dynarray_init(&shader->binary, shader);
         void *binary = util_dynarray_resize_bytes(&shader->binary,
                                                    cached->binary_size, 1);
         if (binary) {
            memcpy(binary, cached->binary, cached->binary_size);
            ralloc_steal(shader, nir);
            list_del(&cached->link);
            list_addtail(&cached->link, &ctx->internal_cache_lru);
            ctx->internal_cache_hits++;
         } else {
            ralloc_free(shader);
            shader = NULL;
         }
      }
   }
   if (!shader)
      ctx->internal_cache_misses++;
   simple_mtx_unlock(&ctx->internal_cache_mutex);
   return shader;
}

void pco_internal_shader_cache_put(pco_ctx *ctx,
                                    const uint8_t key[32],
                                    const pco_shader *shader)
{
   /* Bound memory use even if an application generates many unique variants. */
   if (!ctx->internal_cache || !shader->binary.size ||
       shader->binary.size > 64 * 1024)
      return;
   for (unsigned i = 0; i < ARRAY_SIZE(shader->data.common.desc_sets); i++)
      if (shader->data.common.desc_sets[i].bindings)
         return;

   struct pco_internal_cache_entry *cached =
      malloc(sizeof(*cached) + shader->binary.size);
   if (!cached)
      return;
   memcpy(cached->key, key, 32);
   cached->data = shader->data;
   cached->binary_size = shader->binary.size;
   memcpy(cached->binary, shader->binary.data, shader->binary.size);

   simple_mtx_lock(&ctx->internal_cache_mutex);
   if (_mesa_hash_table_search(ctx->internal_cache, key)) {
      free(cached);
      simple_mtx_unlock(&ctx->internal_cache_mutex);
      return;
   }
   if (ctx->internal_cache->entries >= 256) {
      struct pco_internal_cache_entry *old =
         list_first_entry(&ctx->internal_cache_lru,
                           struct pco_internal_cache_entry, link);
      list_del(&old->link);
      _mesa_hash_table_remove_key(ctx->internal_cache, old->key);
      free(old);
   }
   if (_mesa_hash_table_insert(ctx->internal_cache, cached->key, cached))
      list_addtail(&cached->link, &ctx->internal_cache_lru);
   else
      free(cached);
   simple_mtx_unlock(&ctx->internal_cache_mutex);
}

/**
 * \brief Sets up a PCO cf node.
 *
 * \param[in,out] cf_node PCO cf node.
 * \param[in] type CF node type.
 */
static inline void init_cf_node(pco_cf_node *cf_node,
                                enum pco_cf_node_type type)
{
   cf_node->type = type;
   cf_node->parent = NULL;
}

/**
 * \brief Allocates and sets up a PCO function.
 *
 * \param[in,out] shader PCO shader.
 * \param[in] type The function type.
 * \param[in] num_params The number of parameters.
 * \return The PCO function, or NULL on failure.
 */
pco_func *pco_func_create(pco_shader *shader,
                          enum pco_func_type type,
                          unsigned num_params)
{
   pco_func *func = rzalloc_size(shader, sizeof(*func));
   pco_func *preamble = pco_preamble(shader);

   /* Add the function to the shader; preamble goes first, then entrypoint.
    * The rest of the functions will get appended.
    */
   if (type == PCO_FUNC_TYPE_PREAMBLE) {
      assert(!preamble);
      list_add(&func->link, &shader->funcs);
   } else if (type == PCO_FUNC_TYPE_ENTRYPOINT) {
      assert(!pco_entrypoint(shader));
      if (!preamble)
         list_add(&func->link, &shader->funcs);
      else
         list_add(&func->link, &preamble->link);
   } else {
      list_addtail(&func->link, &shader->funcs);
   }

   init_cf_node(&func->cf_node, PCO_CF_NODE_TYPE_FUNC);
   func->parent_shader = shader;
   func->type = type;
   func->index = shader->next_func++;

   list_inithead(&func->body);

   func->num_params = num_params;
   if (num_params) {
      func->params =
         rzalloc_array_size(func, sizeof(*func->params), num_params);
   }

   func->vec_infos = _mesa_hash_table_u64_create(func);

   func->enc_offset = ~0U;

   return func;
}

/**
 * \brief Allocates and sets up a PCO block.
 *
 * \param[in,out] func Parent function.
 * \return The PCO block, or NULL on failure.
 */
pco_block *pco_block_create(pco_func *func)
{
   pco_block *block = rzalloc_size(func, sizeof(*block));

   init_cf_node(&block->cf_node, PCO_CF_NODE_TYPE_BLOCK);
   block->parent_func = func;
   list_inithead(&block->instrs);
   block->index = func->next_block++;

   return block;
}

/**
 * \brief Allocates and sets up a PCO if construct.
 *
 * \param[in,out] func Parent function.
 * \return The PCO if construct, or NULL on failure.
 */
pco_if *pco_if_create(pco_func *func)
{
   pco_if *pif = rzalloc_size(func, sizeof(*pif));

   init_cf_node(&pif->cf_node, PCO_CF_NODE_TYPE_IF);
   pif->parent_func = func;
   list_inithead(&pif->prologue);
   list_inithead(&pif->then_body);
   list_inithead(&pif->interlogue);
   list_inithead(&pif->else_body);
   list_inithead(&pif->epilogue);
   pif->index = func->next_if++;

   return pif;
}

/**
 * \brief Allocates and sets up a PCO loop.
 *
 * \param[in,out] func Parent function.
 * \return The PCO loop, or NULL on failure.
 */
pco_loop *pco_loop_create(pco_func *func)
{
   pco_loop *loop = rzalloc_size(func, sizeof(*loop));

   init_cf_node(&loop->cf_node, PCO_CF_NODE_TYPE_LOOP);
   loop->parent_func = func;
   list_inithead(&loop->prologue);
   list_inithead(&loop->body);
   list_inithead(&loop->interlogue);
   list_inithead(&loop->epilogue);
   loop->index = func->next_loop++;

   return loop;
}

/**
 * \brief Allocates and sets up a PCO instruction.
 *
 * \param[in,out] func Parent function.
 * \param[in] num_dests Number of destinations.
 * \param[in] num_srcs Number of sources.
 * \return The PCO instruction, or NULL on failure.
 */
pco_instr *
pco_instr_create(pco_func *func, unsigned num_dests, unsigned num_srcs)
{
   pco_instr *instr;
   unsigned size = sizeof(*instr);
   size += num_dests * sizeof(*instr->dest);
   size += num_srcs * sizeof(*instr->src);

   instr = rzalloc_size(func, size);

   instr->parent_func = func;

   instr->num_dests = num_dests;
   instr->dest = (pco_ref *)(instr + 1);

   instr->num_srcs = num_srcs;
   instr->src = instr->dest + num_dests;

   list_inithead(&instr->phi_srcs);

   instr->index = func->next_instr++;

   return instr;
}

/**
 * \brief Allocates and sets up a PCO instruction group.
 *
 * \param[in,out] func Parent function.
 * \return The PCO instruction group, or NULL on failure.
 */
pco_igrp *pco_igrp_create(pco_func *func)
{
   pco_igrp *igrp = rzalloc_size(func, sizeof(*igrp));

   igrp->parent_func = func;
   igrp->index = func->next_igrp++;

   return igrp;
}

/**
 * \brief Deletes a PCO instruction.
 *
 * \param[in,out] instr PCO instruction.
 */
void pco_instr_delete(pco_instr *instr)
{
   list_del(&instr->link);
   ralloc_free(instr);
}

/**
 * \brief Returns the shader data.
 *
 * \param[in] shader PCO shader.
 */
pco_data *pco_shader_data(pco_shader *shader)
{
   return &shader->data;
}

/**
 * \brief Returns precompilation data for a shader.
 *
 * \param[in] shader PCO shader.
 * \return The precompilation data.
 */
pco_precomp_data pco_get_precomp_data(pco_shader *shader)
{
   assert(pco_shader_binary_size(shader));

   unsigned size_dwords = pco_shader_binary_size(shader) / sizeof(uint32_t);
   assert(size_dwords <= UINT16_MAX);
   assert(DIV_ROUND_UP(shader->data.common.scratch, 4) <= UINT16_MAX);

   assert(!shader->data.common.spilled_temps);

   return (pco_precomp_data){
      .temps = shader->data.common.temps,
      .vtxins = shader->data.common.vtxins,
      .coeffs = shader->data.common.coeffs,
      .shareds = shader->data.common.shareds,
      .size_dwords = size_dwords,
      .scratch_dwords = DIV_ROUND_UP(shader->data.common.scratch, 4),
      .scratch_base = shader->data.common.scratch_info.start,
   };
}

/**
 * \brief Returns statistics for a shader.
 *
 * \param[in] shader PCO shader.
 * \return The shader statistics.
 */
struct pvr_stats pco_get_pvr_stats(pco_shader *shader)
{
   assert(shader->is_grouped);
   if (shader->binary_stats.rogue.code_size)
      return shader->binary_stats;

   unsigned shader_size = pco_shader_binary_size(shader);
   assert(shader_size > 0);

   unsigned loop_count = 0;
   unsigned igrp_count = 0;

   unsigned main_count = 0;
   unsigned bitwise_count = 0;
   unsigned control_count = 0;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_loop_in_func (loop, func) {
         loop_count++;
      }
      pco_foreach_igrp_in_func (igrp, func) {
         igrp_count++;
         switch (igrp->hdr.alutype) {
         case PCO_ALUTYPE_MAIN:
            main_count++;
            break;

         case PCO_ALUTYPE_BITWISE:
            bitwise_count++;
            break;

         case PCO_ALUTYPE_CONTROL:
            control_count++;
            break;

         default:
            UNREACHABLE("Invalid pco_alutype");
         }
      }
   }

   return (struct pvr_stats){
      .isa = PVR_STAT_ROGUE,
      .rogue = (struct rogue_stats) {
         .code_size = shader_size,
         .scratch_size = shader->data.common.scratch,
         .spill_count = shader->data.common.spilled_temps,
         .temp_count = shader->data.common.temps,
         .vtxin_count = shader->data.common.vtxins,
         .loop_count = loop_count,
         .inst_group_count = igrp_count,
         .main_inst_group_count = main_count,
         .bitwise_inst_group_count = bitwise_count,
         .control_inst_group_count = control_count,
      },
   };
}

/* Keep the compiled binary and layout for draw-time queries. Once a driver
 * has selected its final variant the allocation trees for its functions,
 * instructions, and separate uniform program are no longer needed. */
void pco_discard_encoded_ir(pco_shader *shader)
{
   shader->binary_stats = pco_get_pvr_stats(shader);
   list_for_each_entry_safe (pco_func, func, &shader->funcs, link) {
      list_del(&func->link);
      ralloc_free(func);
   }
   ralloc_free(shader->uniform_preamble);
   shader->uniform_preamble = NULL;
   shader->nir = NULL;
}

/* Fragment task temps are allocated in groups of four. Trading extra
 * instructions for fewer live temps is worthwhile only if it reduces the
 * product of machine instruction groups and allocated register blocks.
 */
bool pco_prefer_lower_pressure(pco_shader *baseline, pco_shader *candidate)
{
   struct rogue_stats a = pco_get_pvr_stats(baseline).rogue;
   struct rogue_stats b = pco_get_pvr_stats(candidate).rogue;
   unsigned old_blocks = DIV_ROUND_UP(a.temp_count, 4);
   unsigned new_blocks = DIV_ROUND_UP(b.temp_count, 4);
   return !b.spill_count && b.scratch_size <= a.scratch_size && new_blocks < old_blocks &&
          (uint64_t)new_blocks * b.inst_group_count < (uint64_t)old_blocks * a.inst_group_count;
}

enum pco_pck_format pco_pipe_to_pck_format(enum pipe_format format,
                                           bool *scale,
                                           bool *roundzero,
                                           bool *split)
{
   enum pco_pck_format pck_format = ~0;
   *scale = false;
   *roundzero = false;
   *split = false;

   switch (format) {
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_R8G8B8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
      pck_format = PCO_PCK_FORMAT_U8888;
      *scale = true;
      break;

   case PIPE_FORMAT_R8_SNORM:
   case PIPE_FORMAT_R8G8_SNORM:
   case PIPE_FORMAT_R8G8B8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
      pck_format = PCO_PCK_FORMAT_S8888;
      *scale = true;
      break;

   case PIPE_FORMAT_R11G11B10_FLOAT:
      pck_format = PCO_PCK_FORMAT_F111110;
      break;

   /* TODO: better way to do the 1x2 component. */
   case PIPE_FORMAT_R10G10B10A2_UNORM:
      pck_format = PCO_PCK_FORMAT_U1010102;
      *scale = true;
      break;

   /* TODO: better way to do the 1x2 component. */
   case PIPE_FORMAT_R10G10B10A2_SNORM:
      pck_format = PCO_PCK_FORMAT_S1010102;
      *scale = true;
      break;

   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16B16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      pck_format = PCO_PCK_FORMAT_F16F16;
      *split = true;
      break;

   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_R16G16_UNORM:
   case PIPE_FORMAT_R16G16B16_UNORM:
   case PIPE_FORMAT_R16G16B16A16_UNORM:
      pck_format = PCO_PCK_FORMAT_U1616;
      *scale = true;
      *split = true;
      break;

   case PIPE_FORMAT_R16_SNORM:
   case PIPE_FORMAT_R16G16_SNORM:
   case PIPE_FORMAT_R16G16B16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
      pck_format = PCO_PCK_FORMAT_S1616;
      *scale = true;
      *split = true;
      break;

   default:
      break;
   }

   return pck_format;
}
