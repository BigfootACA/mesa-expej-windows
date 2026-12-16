/*
 * The queue of CPU addresses of buffers of a removed adapter that this
 * process has unmapped and that the kernel driver has not been told about
 * yet (pvr_native_wddm.c, dead_maps_flush). It has no locking and no
 * Windows calls, so it can be tested on the host
 * (tests/pvr_dead_maps_test.c).
 *
 * Rules (TODO #10, helper report #456):
 * - One flusher at a time. pvr_dead_maps_begin hands the whole queue to the
 *   caller, under the caller's lock, and returns NULL while a flush is running.
 * - The releases run outside the lock, in order, and stop at the first failure.
 *   There is no spinning: a later safe open or munmap flushes again.
 * - pvr_dead_maps_end, under the lock, drops what the kernel acknowledged.
 *   The failed entry and the untried tail go back ahead of what was added
 *   meanwhile, so an escape failure loses nothing.
 * - An entry that failed PVR_DEAD_MAP_MAX_FAILURES flushes is dropped (counted).
 * - Status 0 with nothing released means the kernel driver does not know the
 *   address (another generation, already freed). That entry is not retried and
 *   is counted apart, not as released bytes.
 *
 * MIT licence, like the rest of the sunxi additions.
 */
#ifndef PVR_DEAD_MAPS_H
#define PVR_DEAD_MAPS_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PVR_DEAD_MAP_MAX_FAILURES 3u

struct pvr_dead_map {
   uintptr_t addr;
   unsigned failures; /* flushes in which its release failed */
};

struct pvr_dead_map_stats {
   uint64_t queued;       /* entries added */
   uint64_t attempts;     /* release escapes sent */
   uint64_t failures;     /* of them failed (nonzero status) */
   uint64_t acked;        /* released something */
   uint64_t zero_release; /* status 0, nothing released: not retried */
   uint64_t dropped;      /* given up: too many failures, or no memory */
   uint64_t bytes;        /* released by the acknowledged ones */
};

struct pvr_dead_maps {
   struct pvr_dead_map *v;
   unsigned count, capacity;
   bool flushing;
   struct pvr_dead_map_stats st;
};

/* The kernel driver's release of one address: 0 or an NTSTATUS, and what it freed. */
typedef int32_t (*pvr_dead_map_release_fn)(void *ctx, uintptr_t addr, uint64_t *released);

static inline bool
pvr_dead_maps_push(struct pvr_dead_maps *q, uintptr_t addr, unsigned failures)
{
   if (q->count == q->capacity) {
      const unsigned capacity = q->capacity ? q->capacity * 2u : 256u;
      struct pvr_dead_map *v = (struct pvr_dead_map *)realloc(q->v, capacity * sizeof(*v));
      if (!v)
         return false;
      q->v = v;
      q->capacity = capacity;
   }
   q->v[q->count].addr = addr;
   q->v[q->count].failures = failures;
   q->count++;
   return true;
}

/* Under the lock. Without memory the mapping stays with the kernel driver until the process exits. */
static inline void
pvr_dead_maps_add(struct pvr_dead_maps *q, uintptr_t addr)
{
   q->st.queued++;
   if (!pvr_dead_maps_push(q, addr, 0u))
      q->st.dropped++;
}

/* Under the lock: the whole queue for this flusher, or NULL (empty, or another one is flushing). */
static inline struct pvr_dead_map *
pvr_dead_maps_begin(struct pvr_dead_maps *q, unsigned *count)
{
   *count = 0u;
   if (q->flushing || q->count == 0u)
      return NULL;
   struct pvr_dead_map *v = q->v;
   *count = q->count;
   q->v = NULL;
   q->count = q->capacity = 0u;
   q->flushing = true;
   return v;
}

/*
 * Outside the lock: releases v[0..count) in order, stopping at the first
 * failure. Returns how many were done (the index of the failed one), the
 * failing status in *status (0 if none), and the counts in *delta.
 */
static inline unsigned
pvr_dead_maps_release(struct pvr_dead_map *v, unsigned count, pvr_dead_map_release_fn fn, void *ctx,
                      int32_t *status, struct pvr_dead_map_stats *delta)
{
   memset(delta, 0, sizeof(*delta));
   *status = 0;
   for (unsigned i = 0; i < count; i++) {
      uint64_t released = 0;
      delta->attempts++;
      const int32_t st = fn(ctx, v[i].addr, &released);
      if (st) {
         delta->failures++;
         v[i].failures++;
         *status = st;
         return i;
      }
      if (released) {
         delta->acked++;
         delta->bytes += released;
      } else {
         delta->zero_release++;
      }
   }
   return count;
}

/*
 * Under the lock: puts back v[done..count). The failed entry goes back
 * unless it failed too often. The untried ones go back as they are, ahead
 * of what was added during the flush. Adds *delta, ends the flush, frees v.
 */
static inline void
pvr_dead_maps_end(struct pvr_dead_maps *q, struct pvr_dead_map *v, unsigned count, unsigned done,
                  const struct pvr_dead_map_stats *delta)
{
   q->st.attempts += delta->attempts;
   q->st.failures += delta->failures;
   q->st.acked += delta->acked;
   q->st.zero_release += delta->zero_release;
   q->st.bytes += delta->bytes;
   unsigned first = done;
   if (first < count && v[first].failures >= PVR_DEAD_MAP_MAX_FAILURES) {
      q->st.dropped++;
      first++;
   }
   const unsigned back = count - first;
   if (back) {
      struct pvr_dead_map *merged = (struct pvr_dead_map *)malloc((size_t)(back + q->count) * sizeof(*merged));
      if (merged) {
         memcpy(merged, v + first, back * sizeof(*merged));
         if (q->count)
            memcpy(merged + back, q->v, q->count * sizeof(*merged));
         free(q->v);
         q->v = merged;
         q->count += back;
         q->capacity = q->count;
      } else {
         q->st.dropped += back;
      }
   }
   free(v);
   q->flushing = false;
}

#endif /* PVR_DEAD_MAPS_H */
