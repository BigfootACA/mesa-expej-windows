/* SPDX-License-Identifier: MIT */
/*
 * The OpenGL and Vulkan libraries show their windows through a DXGI swap
 * chain of their own. A present thread waits for its buffers, not the
 * application, so it may have an overlay plane although DWM returns the
 * buffers late then; that saves DWM's composition of the window. Around the
 * creation of such a swap chain they tell the Direct3D driver of the process,
 * which marks the buffers for the kernel driver (SUNXI_WDDM_ALLOC_PLANE).
 */
#ifndef SUNXI_PLANE_HINT_H
#define SUNXI_PLANE_HINT_H

#include <windows.h>

typedef void (__cdecl *PFN_SUNXI_PLANE_SWAP_CHAIN)(int on);

/* For the calling thread, until called with 0. After the device was created: that loads the driver. */
static inline void
sunxi_plane_swap_chain(int on)
{
   HMODULE umd = GetModuleHandleA(sizeof(void *) == 4 ? "sunxi_gpu_umd_x86.dll" : "sunxi_gpu_umd.dll");
   PFN_SUNXI_PLANE_SWAP_CHAIN set =
      umd ? (PFN_SUNXI_PLANE_SWAP_CHAIN)(void *)GetProcAddress(umd, "SunxiPlaneSwapChain") : NULL;
   if (set)
      set(on);
}

#endif
