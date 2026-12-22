/*
 * Copyright © 2025 Imagination Technologies Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef __pvr_address_type
#define __pvr_address_type uint64_t
#define __pvr_get_address(addr) addr
#define __pvr_make_address(addr) addr
#endif /* __pvr_address_type */

#include "csbgen/rogue/cdm.h"
#include "hwdef/rogue_hw_defs.h"
#include "libcl.h"

/*
 * Emulates atomic operations by serializing execution to each slot via a 
 * mutex, and to each instance via a per-instance loop.
 */
#define usclib_foreach_instance_atomic()                                                                                   \
   nir_mutex_pco(PCO_MUTEX_ID_ATOMIC_EMU, PCO_MUTEX_OP_LOCK);                                                              \
   for (bool __done = false; !__done; ({ nir_mutex_pco(PCO_MUTEX_ID_ATOMIC_EMU, PCO_MUTEX_OP_RELEASE); __done = true; }))  \
      for (uint __u = 0; __u < ROGUE_MAX_INSTANCES_PER_TASK; ++__u)                                                        \
         if (__u == nir_load_instance_num_pco())                                                                           

uint32_t
usclib_emu_ssbo_atomic_comp_swap(uint2 ssbo_buffer, uint ssbo_offset, uint compare, uint data)
{
   uint32_t result;

   usclib_foreach_instance_atomic() {
      uint32_t pre_val = nir_load_ssbo(ssbo_buffer, ssbo_offset, ACCESS_COHERENT, 4, 0, 0);
      result = pre_val;

      uint32_t post_val = (pre_val == compare) ? data : pre_val;
      nir_store_ssbo(post_val, ssbo_buffer, ssbo_offset, 0x1, ACCESS_COHERENT, 4, 0, 0);
   }

   return result;
}

uint32_t
usclib_emu_global_atomic_comp_swap(uint2 addr, uint compare, uint data)
{
   uint32_t result;

   usclib_foreach_instance_atomic() {
      uint32_t pre_val = nir_dma_ld_pco(1, addr);
      result = pre_val;

      uint32_t post_val = (pre_val == compare) ? data : pre_val;
      nir_dma_st_pco(false, addr, post_val); 
   }

   return result;
}

void
usclib_barrier(uint num_slots, uint counter_offset)
{
   /* Pack epoch + arrivals in a single zero-initialized shared dword so a fast
    * slot re-entering a barrier in a loop cannot advance arrivals and trap
    * waking slots from the previous iteration. For power-of-two slot counts
    * (2..32), a simple monotonic counter (epoch = state >> shift) avoids
    * masking and branching around the store inside the mutex critical section.
    */
   #define load_barrier_state() nir_load_shared(counter_offset, 0, 0, 4, 0)
   #define store_barrier_state(value) nir_store_shared(value, counter_offset, 0, 0, 0x1, 4, 0)

   bool is_inst_zero = !nir_load_instance_num_pco();
   uint shift = (num_slots == 2U) ? 1U :
                (num_slots == 4U) ? 2U :
                (num_slots == 8U) ? 3U :
                (num_slots == 16U) ? 4U :
                (num_slots == 32U) ? 5U : 8U;
   bool is_pow2 = shift != 8U;

   nir_mutex_pco(PCO_MUTEX_ID_BARRIER, PCO_MUTEX_OP_LOCK);

   uint state = load_barrier_state();
   uint epoch = state >> shift;
   uint next;
   bool all_slots_done;

   if (is_pow2) {
      next = state + 1U;
      all_slots_done = (next & (num_slots - 1U)) == 0U;
   } else {
      uint count = (state & 0xffU) + 1U;
      all_slots_done = count == num_slots;
      next = all_slots_done ? ((epoch + 1U) << 8) : ((epoch << 8) | count);
   }

   if (is_inst_zero)
      store_barrier_state(next);

   /* Keep the final release at the same control-flow nesting as mutex.lock:
    * Rogue mutex instructions ignore PE, so splitting the release across both
    * arms of an if/else leaks the barrier mutex whenever a slot reaches the
    * barrier with all lanes masked off (e.g. after a divergent loop break) and
    * br.allinst skips both arms. Every slot emits RELEASE_WAKEUP so waking
    * slots chain-wake the remaining sleepers.
    */
   if (!all_slots_done) {
      do {
         nir_mutex_pco(PCO_MUTEX_ID_BARRIER, PCO_MUTEX_OP_RELEASE_SLEEP);
         nir_mutex_pco(PCO_MUTEX_ID_BARRIER, PCO_MUTEX_OP_LOCK);
      } while ((load_barrier_state() >> shift) == epoch);
   }

   nir_mutex_pco(PCO_MUTEX_ID_BARRIER, PCO_MUTEX_OP_RELEASE_WAKEUP);
}

void
usclib_zero_init_wg_mem(uint count)
{
   for (unsigned u = 0; u < count; ++u)
      nir_store_shared(0, u * sizeof(uint32_t), 0, 0, 0x1, 4, 0);
}
