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
 **************************************************************************/

/*
 * Adpater.cpp --
 *    Driver entry point.
 */


#include "DriverIncludes.h"
#include "Device.h"
#include "State.h"

#include "Debug.h"

#include "util/u_memory.h"


EXTERN_C struct pipe_screen *
d3d10_create_screen(void);


static HRESULT APIENTRY CloseAdapter(D3D10DDI_HADAPTER hAdapter);

static unsigned long numAdapters = 0;
static SRWLOCK g_screenLock = SRWLOCK_INIT;
static struct pipe_screen *g_sharedScreen = NULL;
static unsigned long g_sharedScreenRefs = 0;
/* A device on the shared screen saw its adapter go away (SunxiDeviceLost).
 * The next adapter open detaches that screen and creates a new one; the
 * detached screen stays with the adapters that still use it and is
 * destroyed when the last of them closes (its winsys then closes the removed
 * adapter, which gives its memory back). */
static volatile LONG g_sharedScreenLost = 0;
static struct {
   struct pipe_screen *screen;
   unsigned long refs;
} g_lostScreens[8];

void
SunxiNoteScreenLost(void)
{
   InterlockedExchange(&g_sharedScreenLost, 1);
}

/* The g_lostScreens slot of screen, or -1. */
static int
LostScreenSlot(struct pipe_screen *screen)
{
   for (unsigned i = 0; i < ARRAY_SIZE(g_lostScreens); i++)
      if (g_lostScreens[i].screen == screen)
         return (int)i;
   return -1;
}

static struct pipe_screen *
AcquireSharedScreen(void)
{
   AcquireSRWLockExclusive(&g_screenLock);
   if (g_sharedScreen && InterlockedExchange(&g_sharedScreenLost, 0)) {
      /* No free slot: the screen is leaked (never destroyed). */
      int slot = LostScreenSlot(NULL);
      if (slot >= 0) {
         g_lostScreens[slot].screen = g_sharedScreen;
         g_lostScreens[slot].refs = g_sharedScreenRefs;
      }
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: adapter lost, new screen for the next adapter\n",
                         GetCurrentProcessId());
      g_sharedScreen = NULL;
      g_sharedScreenRefs = 0;
   }
   if (!g_sharedScreen) {
      g_sharedScreen = d3d10_create_screen();
   }
   if (g_sharedScreen) {
      ++g_sharedScreenRefs;
   }
   struct pipe_screen *s = g_sharedScreen;
   ReleaseSRWLockExclusive(&g_screenLock);
   return s;
}

static void
ReleaseSharedScreen(struct pipe_screen *screen)
{
   if (!screen) return;
   AcquireSRWLockExclusive(&g_screenLock);
   if (screen == g_sharedScreen && g_sharedScreenRefs > 0) {
      if (--g_sharedScreenRefs == 0) {
         struct pipe_screen *toDestroy = g_sharedScreen;
         g_sharedScreen = NULL;
         ReleaseSRWLockExclusive(&g_screenLock);
         toDestroy->destroy(toDestroy);
         return;
      }
      ReleaseSRWLockExclusive(&g_screenLock);
      return;
   }
   /* Every screen comes from AcquireSharedScreen: one that is neither shared
    * nor in g_lostScreens is a lost screen without a slot, left alone. */
   const int slot = LostScreenSlot(screen);
   bool destroy = false;
   if (slot >= 0 && g_lostScreens[slot].refs && !--g_lostScreens[slot].refs) {
      g_lostScreens[slot].screen = NULL;
      destroy = true;
   }
   ReleaseSRWLockExclusive(&g_screenLock);
   if (destroy) {
      if (slot >= 0)
         sunxi_trace_printf("SUNXI_UMD[pid=%lu]: destroying the screen of a lost adapter\n",
                            GetCurrentProcessId());
      screen->destroy(screen);
   }
}
#if 0
static unsigned long memdbg_no = 0;
#endif

/*
 * ----------------------------------------------------------------------
 *
 * OpenAdapterCommon --
 *
 *    Common code for OpenAdapter10 and OpenAdapter10_2
 *
 * ----------------------------------------------------------------------
 */


static HRESULT
OpenAdapterCommon(__inout D3D10DDIARG_OPENADAPTER *pOpenData)   // IN
{
#if 0
   if (numAdapters == 0) {
      memdbg_no = debug_memory_begin();
   }
#endif
   ++numAdapters;

   Adapter *pAdaptor = (Adapter *)calloc(sizeof *pAdaptor, 1);
   if (!pAdaptor) {
      --numAdapters;
      return E_OUTOFMEMORY;
   }

   /* What starting a D3D program costs here (the first open in a process
    * creates the screen; later ones share it). */
   const ULONGLONG before = GetTickCount64();
   pAdaptor->screen = AcquireSharedScreen();
   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: OpenAdapter #%u: screen in %llu ms\n", GetCurrentProcessId(),
                      (unsigned)numAdapters, (unsigned long long)(GetTickCount64() - before));
   if (!pAdaptor->screen) {
      free(pAdaptor);
      --numAdapters;
      return E_OUTOFMEMORY;
   }

   pAdaptor->hRTAdapter = pOpenData->hRTAdapter.handle;
   pOpenData->hAdapter.pDrvPrivate = pAdaptor;

   pOpenData->pAdapterFuncs->pfnCalcPrivateDeviceSize = CalcPrivateDeviceSize;
   pOpenData->pAdapterFuncs->pfnCreateDevice = CreateDevice;
   pOpenData->pAdapterFuncs->pfnCloseAdapter = CloseAdapter;

   return S_OK;
}


/*
 * ----------------------------------------------------------------------
 *
 * OpenAdapter10 --
 *
 *    The OpenAdapter10 function creates a graphics adapter object
 *    that is referenced in subsequent calls.
 *
 * ----------------------------------------------------------------------
 */


EXTERN_C HRESULT APIENTRY
OpenAdapter10(__inout D3D10DDIARG_OPENADAPTER *pOpenData)   // IN
{
   LOG_ENTRYPOINT();

   /*
    * This is checked here and not on the common code because MSDN docs
    * state that it should be ignored on OpenAdapter10_2.
    */
   switch (pOpenData->Interface) {
   case D3D10_0_DDI_INTERFACE_VERSION:
   case D3D10_0_x_DDI_INTERFACE_VERSION:
   case D3D10_0_7_DDI_INTERFACE_VERSION:
#if SUPPORT_D3D10_1
   case D3D10_1_DDI_INTERFACE_VERSION:
   case D3D10_1_x_DDI_INTERFACE_VERSION:
   case D3D10_1_7_DDI_INTERFACE_VERSION:
#endif
#if SUPPORT_D3D11
   case D3D11_0_DDI_INTERFACE_VERSION:
   case D3D11_0_7_DDI_INTERFACE_VERSION:
#endif
      break;
   default:
      if (0) {
         DebugPrintf("%s: unsupported interface version 0x%08x\n",
                     __func__, pOpenData->Interface);
      }
      return E_FAIL;
   }

   return OpenAdapterCommon(pOpenData);
}


static const UINT64
SupportedDDIInterfaceVersions[] = {
   D3D10_0_DDI_SUPPORTED,
   D3D10_0_x_DDI_SUPPORTED,
   D3D10_0_7_DDI_SUPPORTED,
#if SUPPORT_D3D10_1
   D3D10_1_DDI_SUPPORTED,
   D3D10_1_x_DDI_SUPPORTED,
   D3D10_1_7_DDI_SUPPORTED,
#endif
#if SUPPORT_D3D11
   D3D11_0_DDI_SUPPORTED,
   D3D11_0_7_DDI_SUPPORTED,
#endif
};


/*
 * ----------------------------------------------------------------------
 *
 * GetSupportedVersions --
 *
 *    Return a list of interface versions supported by the graphics
 *    adapter.
 *
 * ----------------------------------------------------------------------
 */

static HRESULT APIENTRY
GetSupportedVersions(D3D10DDI_HADAPTER hAdapter,
                     UINT32 *puEntries,
                     UINT64 *pSupportedDDIInterfaceVersions)
{
   LOG_ENTRYPOINT();

   if (pSupportedDDIInterfaceVersions &&
       *puEntries < ARRAYSIZE(SupportedDDIInterfaceVersions)) {
      return E_OUTOFMEMORY;
   }

   *puEntries = ARRAYSIZE(SupportedDDIInterfaceVersions);

   if (pSupportedDDIInterfaceVersions) {
      memcpy(pSupportedDDIInterfaceVersions,
             SupportedDDIInterfaceVersions,
             sizeof SupportedDDIInterfaceVersions);
   }

   return S_OK;
}


/*
 * ----------------------------------------------------------------------
 *
 * GetCaps --
 *
 *    Return the capabilities of the graphics adapter.
 *
 * ----------------------------------------------------------------------
 */

static HRESULT APIENTRY
GetCaps(D3D10DDI_HADAPTER hAdapter,
        const D3D10_2DDIARG_GETCAPS *pData)
{
   LOG_ENTRYPOINT();
   memset(pData->pData, 0, pData->DataSize);
   return S_OK;
}


/*
 * ----------------------------------------------------------------------
 *
 * OpenAdapter10_2 --
 *
 *    The OpenAdapter10_2 function creates a graphics adapter object
 *    that is referenced in subsequent calls.
 *
 * ----------------------------------------------------------------------
 */


EXTERN_C HRESULT APIENTRY
OpenAdapter10_2(__inout D3D10DDIARG_OPENADAPTER *pOpenData)   // IN
{
   LOG_ENTRYPOINT();

   HRESULT hr = OpenAdapterCommon(pOpenData);

   if (SUCCEEDED(hr)) {
      pOpenData->pAdapterFuncs_2->pfnGetSupportedVersions = GetSupportedVersions;
      pOpenData->pAdapterFuncs_2->pfnGetCaps = GetCaps;
   }

   return hr;
}


/*
 * ----------------------------------------------------------------------
 *
 * CloseAdapter --
 *
 *    The CloseAdapter function releases resources for a
 *    graphics adapter object.
 *
 * ----------------------------------------------------------------------
 */

HRESULT APIENTRY
CloseAdapter(D3D10DDI_HADAPTER hAdapter)  // IN
{
   LOG_ENTRYPOINT();

   Adapter *pAdapter = CastAdapter(hAdapter);
   ReleaseSharedScreen(pAdapter->screen);
   free(pAdapter);

   --numAdapters;
#if 0
   if (numAdapters == 0) {
      debug_memory_end(memdbg_no);
   }
#endif

   return S_OK;
}
