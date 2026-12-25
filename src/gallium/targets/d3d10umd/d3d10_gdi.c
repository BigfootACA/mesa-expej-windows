/**************************************************************************
 *
 * Copyright 2012-2021 VMware, Inc.
 * All Rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sub license, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL
 * THE COPYRIGHT HOLDERS, AUTHORS AND/OR ITS SUPPLIERS BE LIABLE FOR ANY CLAIM,
 * DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
 * USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 *
 *
 **************************************************************************/


#include "util/u_debug.h"
#include "util/sunxi_trace.h"
#include <stdio.h>
#include <signal.h>
#include "pipe/p_screen.h"
#include "target-helpers/inline_debug_helper.h"
#include "llvmpipe/lp_public.h"
#include "softpipe/sp_public.h"
#ifdef GALLIUM_ZINK
#include "zink/zink_public.h"
#endif
#ifdef GALLIUM_POWERVR
#include "imagination/gallium/pvr_native_screen.h"
int pvr_native_os_open(void);
int pvr_native_os_close(int fd);
void pvr_native_os_dll_detach(void);
#endif
#include "sw/gdi/gdi_sw_winsys.h"

#include "winddk_compat.h"
#include <d3dkmthk.h>

extern struct pipe_screen *
d3d10_create_screen(void);

typedef void (__cdecl *sunxi_signal_handler)(int);
static sunxi_signal_handler sunxi_previous_sigabrt;

static void
sunxi_sigabrt_handler(int sig)
{
   char line[512];
   char proc[MAX_PATH] = {0};
   GetModuleFileNameA(NULL, proc, MAX_PATH);
   snprintf(line, sizeof(line), "SUNXI_UMD[pid=%lu proc=%s]: SIGABRT (%d) backtrace:\n",
            GetCurrentProcessId(), proc, sig);
   sunxi_trace_write(line);

   void *frames[16];
   USHORT n = CaptureStackBackTrace(0, 16, frames, NULL);
   for (USHORT i = 0; i < n; ++i) {
      HMODULE mod = NULL;
      char modName[MAX_PATH] = {0};
      uintptr_t rva = (uintptr_t)frames[i];
      if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                             GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                             (LPCSTR)frames[i], &mod) && mod) {
         GetModuleFileNameA(mod, modName, MAX_PATH);
         rva = (uintptr_t)frames[i] - (uintptr_t)mod;
      }
      snprintf(line, sizeof(line), "  #%02u %s + 0x%llx (%p)\n",
               (unsigned)i, modName[0] ? modName : "?", (unsigned long long)rva, frames[i]);
      sunxi_trace_write(line);
   }
   /* The C runtime is shared with the application: its own handler, too. */
   if (sunxi_previous_sigabrt != SIG_DFL && sunxi_previous_sigabrt != SIG_IGN && sunxi_previous_sigabrt != SIG_ERR)
      sunxi_previous_sigabrt(sig);
}

BOOL WINAPI
DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved)
{
   (void)hinstDLL;
   if (fdwReason == DLL_PROCESS_ATTACH) {
      sunxi_previous_sigabrt = signal(SIGABRT, sunxi_sigabrt_handler);
   } else if (fdwReason == DLL_PROCESS_DETACH && lpvReserved == NULL) {
#ifdef GALLIUM_POWERVR
      pvr_native_os_dll_detach();
#endif
      /* Nothing of the process may point into this module any more. */
      const sunxi_signal_handler current = signal(SIGABRT, SIG_DFL);
      const sunxi_signal_handler next = current == sunxi_sigabrt_handler ? sunxi_previous_sigabrt : current;
      if (next != SIG_DFL && next != SIG_ERR)
         signal(SIGABRT, next);
      sunxi_trace_shutdown();
   }
   return TRUE;
}

static HDC
d3d10_gdi_acquire_hdc(void *winsys_drawable_handle) {
   D3DKMT_PRESENT *pPresentInfo = (D3DKMT_PRESENT *)winsys_drawable_handle;

   HWND hWnd = pPresentInfo->hWindow;
   return GetDC(hWnd);
}

static void
d3d10_gdi_release_hdc(void *winsys_drawable_handle, HDC hDC) {
   D3DKMT_PRESENT *pPresentInfo = (D3DKMT_PRESENT *)winsys_drawable_handle;

   HWND hWnd = pPresentInfo->hWindow;
   ReleaseDC(hWnd, hDC);
}

struct pipe_screen *
d3d10_create_screen(void)
{
   const char *default_driver;
   const char *driver;
   struct pipe_screen *screen = NULL;
   struct sw_winsys *winsys;

#ifdef GALLIUM_POWERVR
   /* The PowerVR Gallium driver is the default (it runs the desktop since
    * 1.0.0.129). Zink on the PowerVR Vulkan driver is the fallback when it
    * cannot create a screen, or by choice: the environment variable
    * SUNXI_GALLIUM=zink (any value other than "powervr") for one process, a
    * file named C:\ProgramData\sunxi\zink for every process that creates its
    * first device afterwards. */
   const char *gallium = getenv("SUNXI_GALLIUM");
#if defined(MESA_DEBUG) && MESA_DEBUG
   const bool use_powervr = gallium
      ? !strcmp(gallium, "powervr")
      : GetFileAttributesA("C:\\ProgramData\\sunxi\\zink") == INVALID_FILE_ATTRIBUTES;
#else
   const bool use_powervr = !gallium || !strcmp(gallium, "powervr");
#endif
   if (use_powervr) {
      int fd = pvr_native_os_open();
      if (fd >= 0) {
         screen = pvr_native_create_screen(fd);
         pvr_native_set_direct3d(screen);
         pvr_native_os_close(fd);
      }
      char msg[256];
      snprintf(msg, sizeof(msg), "SUNXI_UMD[pid=%lu]: PowerVR Gallium screen %s%s\n",
               GetCurrentProcessId(), screen ? "ready: " : "unavailable",
               screen && screen->get_name ? screen->get_name(screen) : "");
      sunxi_trace_write(msg);
      if (screen)
         return debug_screen_wrap(screen);
   }
#endif

#ifdef GALLIUM_ZINK
   driver = debug_get_option("GALLIUM_DRIVER", "zink");
   if (strcmp(driver, "zink") == 0) {
      screen = zink_create_screen(NULL, NULL);
      if (screen) {
         char msg[256];
         snprintf(msg, sizeof(msg), "SUNXI_UMD[pid=%lu]: Zink screen ready: %s\n",
                  GetCurrentProcessId(), screen->get_name ? screen->get_name(screen) : "zink");
         sunxi_trace_write(msg);
         return debug_screen_wrap(screen);
      }
      sunxi_trace_write("SUNXI_UMD: Zink unavailable, falling back to software\n");
   }
#endif

   winsys = gdi_create_sw_winsys(d3d10_gdi_acquire_hdc, d3d10_gdi_release_hdc);
   if(!winsys)
      goto no_winsys;

#ifdef GALLIUM_LLVMPIPE
   default_driver = "llvmpipe";
#else
   default_driver = "softpipe";
#endif

   driver = debug_get_option("GALLIUM_DRIVER", default_driver);

#ifdef GALLIUM_LLVMPIPE
   if (strcmp(driver, "llvmpipe") == 0) {
      screen = llvmpipe_create_screen( winsys );
   }
#else
   (void)driver;
#endif

   if (screen == NULL) {
      screen = softpipe_create_screen( winsys );
      fprintf(stderr, "G1 D3D10 software screen: %s\n", screen ? screen->get_name(screen) : "(unavailable)");
   }

   if (screen == NULL)
      goto no_screen;

   return debug_screen_wrap( screen );

no_screen:
   winsys->destroy(winsys);
no_winsys:
   return NULL;
}
