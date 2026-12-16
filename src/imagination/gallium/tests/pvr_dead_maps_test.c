/*
 * Host test of pvr_dead_maps.h (the removed adapter's unmapped buffers queue).
 *   cc -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -I.. pvr_dead_maps_test.c -o t && ./t
 */
#include <stdio.h>

#include "pvr_dead_maps.h"

static int failures;
#define CHECK(c, ...)                                                    \
   do {                                                                  \
      if (!(c)) {                                                        \
         failures++;                                                     \
         printf("FAIL %s:%d: ", __FILE__, __LINE__);                     \
         printf(__VA_ARGS__);                                            \
         printf("\n");                                                   \
      }                                                                  \
   } while (0)

/* The fake kernel driver: per address, how often it must still fail, what it releases, how often acknowledged. */
#define N 8
static struct {
   uintptr_t addr;
   int fail;
   uint64_t bytes;
   unsigned acks;
} k[N];

static int32_t Release(void *ctx, uintptr_t addr, uint64_t *released)
{
   (void)ctx;
   for (unsigned i = 0; i < N; i++) {
      if (k[i].addr != addr)
         continue;
      if (k[i].fail) {
         k[i].fail--;
         return (int32_t)0xC0000001u;
      }
      *released = k[i].bytes;
      if (k[i].bytes)
         k[i].acks++;
      k[i].bytes = 0; /* freed: a second release finds nothing */
      return 0;
   }
   return 0; /* unknown address: status 0, nothing released */
}

/* One flush as dead_maps_flush does it (lock = nothing here). */
static int32_t Flush(struct pvr_dead_maps *q, unsigned *taken)
{
   unsigned count;
   struct pvr_dead_map *v = pvr_dead_maps_begin(q, &count);
   *taken = count;
   if (!v)
      return 0;
   struct pvr_dead_map_stats d;
   int32_t st;
   const unsigned done = pvr_dead_maps_release(v, count, Release, NULL, &st, &d);
   pvr_dead_maps_end(q, v, count, done, &d);
   return st;
}

static void Reset(void)
{
   memset(k, 0, sizeof(k));
   for (unsigned i = 0; i < N; i++) {
      k[i].addr = 0x10000u * (i + 1u);
      k[i].bytes = 4096u * (i + 1u);
   }
}

/* Three entries, the second fails once: only the first goes; after that the two are acknowledged once each. */
static void TestSecondFails(void)
{
   Reset();
   struct pvr_dead_maps q = { 0 };
   for (unsigned i = 0; i < 3; i++)
      pvr_dead_maps_add(&q, k[i].addr);
   k[1].fail = 1;
   unsigned taken;
   CHECK(Flush(&q, &taken) != 0, "the failure is reported");
   CHECK(taken == 3, "taken %u", taken);
   CHECK(q.count == 2 && q.v[0].addr == k[1].addr && q.v[1].addr == k[2].addr, "queue %u: the failed one and the tail",
         q.count);
   CHECK(q.v[0].failures == 1 && q.v[1].failures == 0, "failure counts %u %u", q.v[0].failures, q.v[1].failures);
   CHECK(k[0].acks == 1 && k[1].acks == 0 && k[2].acks == 0, "acks %u %u %u", k[0].acks, k[1].acks, k[2].acks);
   CHECK(Flush(&q, &taken) == 0 && taken == 2 && q.count == 0, "second flush: taken %u, left %u", taken, q.count);
   CHECK(k[0].acks == 1 && k[1].acks == 1 && k[2].acks == 1, "acks %u %u %u", k[0].acks, k[1].acks, k[2].acks);
   CHECK(q.st.queued == 3 && q.st.attempts == 4 && q.st.failures == 1 && q.st.acked == 3 && q.st.zero_release == 0 &&
            q.st.dropped == 0 && q.st.bytes == 4096u * 6u,
         "stats queued %llu attempts %llu failures %llu acked %llu zero %llu dropped %llu bytes %llu",
         (unsigned long long)q.st.queued, (unsigned long long)q.st.attempts, (unsigned long long)q.st.failures,
         (unsigned long long)q.st.acked, (unsigned long long)q.st.zero_release, (unsigned long long)q.st.dropped,
         (unsigned long long)q.st.bytes);
   CHECK(!q.flushing, "flush ended");
   free(q.v);
}

/* What is added while a flush runs stays, behind what the flush puts back; a second flusher gets nothing. */
static void TestConcurrentAdd(void)
{
   Reset();
   struct pvr_dead_maps q = { 0 };
   pvr_dead_maps_add(&q, k[0].addr);
   pvr_dead_maps_add(&q, k[1].addr);
   unsigned count, count2;
   struct pvr_dead_map *v = pvr_dead_maps_begin(&q, &count);
   CHECK(v && count == 2 && q.flushing, "begin");
   pvr_dead_maps_add(&q, k[2].addr); /* another thread's munmap */
   CHECK(pvr_dead_maps_begin(&q, &count2) == NULL && count2 == 0, "one flusher at a time");
   k[0].fail = 1;
   struct pvr_dead_map_stats d;
   int32_t st;
   const unsigned done = pvr_dead_maps_release(v, count, Release, NULL, &st, &d);
   CHECK(done == 0 && st != 0, "done %u", done);
   pvr_dead_maps_end(&q, v, count, done, &d);
   CHECK(q.count == 3 && q.v[0].addr == k[0].addr && q.v[1].addr == k[1].addr && q.v[2].addr == k[2].addr,
         "order after the flush: %u entries", q.count);
   unsigned taken;
   CHECK(Flush(&q, &taken) == 0 && taken == 3 && q.count == 0, "everything released: left %u", q.count);
   CHECK(k[0].acks == 1 && k[1].acks == 1 && k[2].acks == 1, "acks %u %u %u", k[0].acks, k[1].acks, k[2].acks);
   free(q.v);
}

/* An address the kernel driver does not know: counted as zero-release, not retried, no bytes. */
static void TestZeroRelease(void)
{
   Reset();
   struct pvr_dead_maps q = { 0 };
   pvr_dead_maps_add(&q, 0xDEAD0000u);
   pvr_dead_maps_add(&q, k[3].addr);
   unsigned taken;
   CHECK(Flush(&q, &taken) == 0 && q.count == 0, "left %u", q.count);
   CHECK(q.st.zero_release == 1 && q.st.acked == 1 && q.st.bytes == k[3].acks * 4096u * 4u, "zero %llu acked %llu",
         (unsigned long long)q.st.zero_release, (unsigned long long)q.st.acked);
   free(q.v);
}

/* An entry that keeps failing is given up after PVR_DEAD_MAP_MAX_FAILURES flushes; the rest is not blocked for ever. */
static void TestGiveUp(void)
{
   Reset();
   struct pvr_dead_maps q = { 0 };
   pvr_dead_maps_add(&q, k[4].addr);
   pvr_dead_maps_add(&q, k[5].addr);
   k[4].fail = 1000;
   unsigned taken;
   for (unsigned i = 0; i < PVR_DEAD_MAP_MAX_FAILURES; i++)
      CHECK(Flush(&q, &taken) != 0, "flush %u fails", i);
   CHECK(q.st.dropped == 1 && q.count == 1 && q.v[0].addr == k[5].addr, "dropped %llu, left %u",
         (unsigned long long)q.st.dropped, q.count);
   CHECK(Flush(&q, &taken) == 0 && q.count == 0 && k[5].acks == 1, "the tail released");
   free(q.v);
}

/* Many entries (growth) all released once. */
static void TestMany(void)
{
   struct pvr_dead_maps q = { 0 };
   for (unsigned i = 0; i < 1000; i++)
      pvr_dead_maps_add(&q, 0x1000u * (i + 1000u));
   unsigned taken;
   CHECK(Flush(&q, &taken) == 0 && taken == 1000 && q.count == 0, "taken %u", taken);
   CHECK(q.st.attempts == 1000 && q.st.zero_release == 1000, "attempts %llu", (unsigned long long)q.st.attempts);
   CHECK(pvr_dead_maps_begin(&q, &taken) == NULL, "empty queue");
   free(q.v);
}

int main(void)
{
   TestSecondFails();
   TestConcurrentAdd();
   TestZeroRelease();
   TestGiveUp();
   TestMany();
   if (failures) {
      printf("%d failure(s)\n", failures);
      return 1;
   }
   printf("pvr_dead_maps_test: all passed\n");
   return 0;
}
