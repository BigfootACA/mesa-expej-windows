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
#include "D3D11Device.h"
#include "State.h"

#include "Debug.h"
#include "Resource.h"
#include "SharedScreen.h"

#include "util/u_memory.h"


EXTERN_C struct pipe_screen *
d3d10_create_screen(void);
extern "C" bool pvr_native_owns_screen(const struct pipe_screen *screen);
extern "C" bool pvr_native_os_probe_removed(int fd);
extern "C" int pvr_native_os_process_gpu_priority(void);


static HRESULT APIENTRY CloseAdapter(D3D10DDI_HADAPTER hAdapter);

static unsigned long numAdapters = 0;
static SRWLOCK g_screenLock = SRWLOCK_INIT;
/* A screen is one queue on the GPU. A program that draws with one device,
 * reads the frame back and shows it through the swap chain of another had to
 * wait for the present of the last frame before each new one while all its
 * devices were on one screen, though the two are unrelated. So Direct3D 9 has
 * a screen of its own, and the Direct3D 10 and 11 devices are spread over two
 * (each costs memory). What devices of different screens share goes through
 * the zero-copy import, as between processes, and puts the jobs of the
 * screens in order (pvr_native_wddm.c, screen_order_wait). DWM's devices also
 * share surfaces that cannot be imported (its glyph atlas, see SunxiAliasGet)
 * and stay on one screen. */
static struct {
   struct pipe_screen *screen;
   unsigned long refs;
   unsigned long devices;   /* those refs that came from SunxiAcquireDeviceScreen */
   volatile LONG lost;
} g_shared[SUNXI_SCREEN_COUNT];
/* A device saw its adapter go away (SunxiDeviceLost). The next use of each
 * screen detaches it and creates a new one; the detached screen stays with
 * the adapters and devices that still use it and is destroyed when the last
 * of them closes (its winsys then closes the removed adapter, which gives its
 * memory back). */
static struct {
   struct pipe_screen *screen;
   unsigned long refs;
} g_lostScreens[64];

void
SunxiNoteScreenLost(void)
{
   for (unsigned i = 0; i < SUNXI_SCREEN_COUNT; i++)
      InterlockedExchange(&g_shared[i].lost, 1);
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

/* g_screenLock held. *purge: a screen for SunxiAliasPurgeScreen, without the lock. */
static struct pipe_screen *
AcquireScreenLocked(enum SunxiScreen which, struct pipe_screen **purge)
{
   auto *cur = &g_shared[which];
   /* The adapter is gone for every screen: opening it again for one of them
    * makes the others look good to the probe. */
   if (cur->screen && pvr_native_owns_screen(cur->screen) && pvr_native_os_probe_removed(-1))
      SunxiNoteScreenLost();
   if (cur->screen && cur->lost) {
      /* No free slot: the screen is leaked (never destroyed). */
      int slot = LostScreenSlot(NULL);
      if (slot >= 0) {
         g_lostScreens[slot].screen = cur->screen;
         g_lostScreens[slot].refs = cur->refs;
      }
      *purge = cur->screen;
      sunxi_trace_printf("SUNXI_UMD[pid=%lu]: adapter lost, new screen for the next adapter\n",
                         GetCurrentProcessId());
      cur->screen = NULL;
      cur->refs = 0;
      cur->devices = 0;
   }
   if (!cur->screen) {
      InterlockedExchange(&cur->lost, 0);
      cur->screen = d3d10_create_screen();
   }
   if (cur->screen)
      ++cur->refs;
   return cur->screen;
}

struct pipe_screen *
SunxiAcquireSharedScreen(enum SunxiScreen which)
{
   struct pipe_screen *purgeScreen = NULL;
   AcquireSRWLockExclusive(&g_screenLock);
   struct pipe_screen *s = AcquireScreenLocked(which, &purgeScreen);
   ReleaseSRWLockExclusive(&g_screenLock);
   if (purgeScreen)
      SunxiAliasPurgeScreen(purgeScreen);
   return s;
}

struct pipe_screen *
SunxiAcquireDeviceScreen(struct pipe_screen *adapterScreen)
{
   const bool single = pvr_native_os_process_gpu_priority() > 0;   /* DWM */
   struct pipe_screen *purgeScreen = NULL, *s = NULL;
   AcquireSRWLockExclusive(&g_screenLock);
   /* An adapter on a lost screen: its new devices are as lost. */
   if (adapterScreen && adapterScreen == g_shared[SUNXI_SCREEN_MAIN].screen) {
      const enum SunxiScreen which =
         !single && g_shared[SUNXI_SCREEN_MAIN].devices > g_shared[SUNXI_SCREEN_SECOND].devices ?
         SUNXI_SCREEN_SECOND : SUNXI_SCREEN_MAIN;
      if (which == SUNXI_SCREEN_SECOND) {
         s = AcquireScreenLocked(which, &purgeScreen);
      } else {
         s = adapterScreen;
         ++g_shared[which].refs;
      }
      if (s)
         ++g_shared[which].devices;
   }
   ReleaseSRWLockExclusive(&g_screenLock);
   if (purgeScreen)
      SunxiAliasPurgeScreen(purgeScreen);
   return s;
}

void
SunxiReleaseDeviceScreen(struct pipe_screen *screen)
{
   if (!screen) return;
   AcquireSRWLockExclusive(&g_screenLock);
   for (unsigned i = 0; i < SUNXI_SCREEN_COUNT; i++) {
      if (g_shared[i].screen == screen && g_shared[i].devices)
         --g_shared[i].devices;
   }
   ReleaseSRWLockExclusive(&g_screenLock);
   SunxiReleaseSharedScreen(screen);
}

void
SunxiReleaseSharedScreen(struct pipe_screen *screen)
{
   if (!screen) return;
   AcquireSRWLockExclusive(&g_screenLock);
   for (unsigned i = 0; i < SUNXI_SCREEN_COUNT; i++) {
      if (g_shared[i].screen != screen || !g_shared[i].refs)
         continue;
      if (--g_shared[i].refs == 0) {
         g_shared[i].screen = NULL;
         ReleaseSRWLockExclusive(&g_screenLock);
         SunxiAliasPurgeScreen(screen);
         screen->destroy(screen);
         return;
      }
      ReleaseSRWLockExclusive(&g_screenLock);
      return;
   }
   /* Every screen comes from SunxiAcquireSharedScreen: one that is neither shared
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
      SunxiAliasPurgeScreen(screen);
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
   pAdaptor->screen = SunxiAcquireSharedScreen(SUNXI_SCREEN_MAIN);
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
   case D3D11_1_DDI_INTERFACE_VERSION:
   case D3DWDDM1_3_DDI_INTERFACE_VERSION:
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


/*
 * The 10.x versions first: with the kill switch only they are reported,
 * exactly as before the D3D11 DDI existed here.
 */
#if SUPPORT_D3D11
extern "C" bool pvr_native_os_mpo_supported(void);
#define SUNXI_NUM_D3D11_VERSIONS 3
#else
#define SUNXI_NUM_D3D11_VERSIONS 0
#endif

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
   D3D11_1_DDI_SUPPORTED,
   D3DWDDM1_3_DDI_SUPPORTED,
#endif
};


#if SUPPORT_D3D11
/*
 * Which DDI the adapter offers, looked at once per process. Both the D3D11
 * DDI and Feature Level 11_0 / 11_1 (SunxiFl11Wanted) are offered by default
 * since 1.0.0.646 (SM4 shaders remain on the proven TGSI path while SM5/CS/
 * HS/DS/UAV route through DXBC->SPIR-V->NIR). Emergency kill-switches:
 *   environment SUNXI_FL11=0                 disable FL 11_0/11_1 (fall back to 10_1)
 *   C:\ProgramData\sunxi\nofl11 present      disable FL 11_0/11_1 globally
 *   C:\ProgramData\sunxi\d3d10ddi present    D3D10.x only, whatever else is set
 *   environment SUNXI_FL11=1 / fl11 file     force FL 11_0/11_1 on
 */
bool
SunxiFl11Wanted(void)
{
   static volatile LONG s_wanted = -1;
   LONG wanted = InterlockedCompareExchange(&s_wanted, -1, -1);
   if (wanted < 0) {
      char env[4];
      const DWORD len = GetEnvironmentVariableA("SUNXI_FL11", env, sizeof(env));
      if (len == 1)
         wanted = env[0] == '1';
#if defined(MESA_DEBUG) && MESA_DEBUG
      else if (GetFileAttributesA("C:\\ProgramData\\sunxi\\nofl11") != INVALID_FILE_ATTRIBUTES)
         wanted = 0;
#endif
      else
         wanted = 1;
      InterlockedCompareExchange(&s_wanted, wanted, -1);
   }
   return wanted != 0;
}

bool
SunxiD3D10DdiOnly(void)
{
   static volatile LONG s_only = -1;
   LONG only = InterlockedCompareExchange(&s_only, -1, -1);
   if (only < 0) {
      char env[8];
      const DWORD len = GetEnvironmentVariableA("SUNXI_D3D_DDI", env, sizeof(env));
      /* Offered by default since 1.0.0.306 (desktop, DWM and the shell ran
       * on it on the A7Z; DXVA needs it for every app). */
      const char *why = "offered (default)";
      only = 0;
#if defined(MESA_DEBUG) && MESA_DEBUG
      if (GetFileAttributesA("C:\\ProgramData\\sunxi\\d3d10ddi") != INVALID_FILE_ATTRIBUTES) {
         only = 1;
         why = "disabled by d3d10ddi, offering D3D10.x only";
      } else
#endif
      if (len == 2 && env[0] == '1' && env[1] == '1') {
         only = 0;
         why = "offered (SUNXI_D3D_DDI=11)";
#if defined(MESA_DEBUG) && MESA_DEBUG
      } else if (GetFileAttributesA("C:\\ProgramData\\sunxi\\d3d11ddi") != INVALID_FILE_ATTRIBUTES) {
         only = 0;
         why = "offered (d3d11ddi)";
#endif
      } else if (SunxiFl11Wanted()) {
         only = 0;
         why = "offered (feature level 11_0 switch fl11 / SUNXI_FL11)";
      }
      if (InterlockedCompareExchange(&s_only, only, -1) == -1)
         DebugPrintf("SUNXI_UMD[pid=%lu]: D3D11 DDI %s\n", GetCurrentProcessId(), why);
   }
   return only != 0;
}
#endif


/*
 * ----------------------------------------------------------------------
 *
 * GetSupportedVersions --
 *
 *    Return a list of interface versions supported by the graphics
 *    adapter.
 *
 *    Two calls: the first with pSupportedDDIInterfaceVersions NULL asks
 *    for the count, the second passes an array of *puEntries elements.
 *
 * ----------------------------------------------------------------------
 */

static HRESULT APIENTRY
GetSupportedVersions(D3D10DDI_HADAPTER hAdapter,
                     UINT32 *puEntries,
                     UINT64 *pSupportedDDIInterfaceVersions)
{
   LOG_ENTRYPOINT();

   UINT32 count = ARRAYSIZE(SupportedDDIInterfaceVersions);
#if SUPPORT_D3D11
   if (SunxiD3D10DdiOnly())
      count -= SUNXI_NUM_D3D11_VERSIONS;
   else if (!pvr_native_os_mpo_supported())
      count -= 1;
#endif

   if (!puEntries) {
      return E_INVALIDARG;
   }

   if (pSupportedDDIInterfaceVersions &&
       *puEntries < count) {
      return E_OUTOFMEMORY;
   }

   *puEntries = count;
   if (pSupportedDDIInterfaceVersions)
      DebugPrintf("SUNXI_UMD[pid=%lu]: GetSupportedVersions: %u versions\n", GetCurrentProcessId(),
                  (unsigned)count);

   if (pSupportedDDIInterfaceVersions) {
      memcpy(pSupportedDDIInterfaceVersions,
             SupportedDDIInterfaceVersions,
             count * sizeof SupportedDDIInterfaceVersions[0]);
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
 *    Every answer starts zeroed ("not supported"); the D3D11 caps that
 *    need another answer are filled in below. With the kill switch the
 *    answers stay all zero, as before the D3D11 DDI.
 *
 * ----------------------------------------------------------------------
 */

static HRESULT APIENTRY
GetCaps(D3D10DDI_HADAPTER hAdapter,
        const D3D10_2DDIARG_GETCAPS *pData)
{
   LOG_ENTRYPOINT();
   memset(pData->pData, 0, pData->DataSize);
   DebugPrintf("SUNXI_UMD[pid=%lu]: GetCaps type %u size %u\n", GetCurrentProcessId(),
               (unsigned)pData->Type, (unsigned)pData->DataSize);

#if SUPPORT_D3D11
   if (!pData->pData || SunxiD3D10DdiOnly())
      return S_OK;

   switch (pData->Type) {
   case D3D11DDICAPS_THREADING:
      /* No free-threaded creates and no driver command lists: the runtime
       * serializes the DDI and emulates deferred contexts. 0 (zeroed). */
      break;
   case D3D11DDICAPS_SHADER:
      /* No doubles. Compute plus raw / structured buffers on shader model
       * 4.x only together with feature level 11_0 (SunxiLevel11Supported):
       * with 11_0 advertised and this cap 0 the runtime gave up after this
       * query (D3D11CreateDevice DXGI_ERROR_DRIVER_INTERNAL_ERROR, no
       * CalcPrivateDeviceSize). SUNXI_SHADER_CAPS=<hex> overrides it (tests). */
      if (pData->DataSize >= sizeof(D3D11DDI_SHADER_CAPS)) {
         D3D11DDI_SHADER_CAPS *caps = (D3D11DDI_SHADER_CAPS *)pData->pData;
         Adapter *pAdapter = CastAdapter(hAdapter);
         if (pAdapter && SunxiLevel11Supported(pAdapter->screen))
            caps->Caps = D3D11DDICAPS_SHADER_COMPUTE_PLUS_RAW_AND_STRUCTURED_BUFFERS_IN_SHADER_4_X;
         char env[16];
         if (GetEnvironmentVariableA("SUNXI_SHADER_CAPS", env, sizeof(env)) > 0)
            caps->Caps = (UINT)strtoul(env, NULL, 16);
         DebugPrintf("SUNXI_UMD[pid=%lu]: shader caps 0x%x\n", GetCurrentProcessId(), caps->Caps);
      }
      break;
   case D3D11DDICAPS_3DPIPELINESUPPORT:
      /* Feature levels 10_0 and 10_1 (8192 textures, 256 layers, 4x MSAA,
       * 256 threads per group are below 11_0; BC6H/BC7 are decoded on the
       * CPU, Resource.cpp SunxiBc*). 11_0 only when asked for
       * (SunxiLevel11Supported: the fl11 switch, or d3d11ddi + dxbcspirv):
       * hull, domain and compute shaders and UAVs exist only on the DXBC ->
       * SPIR-V path, and the limits above stay (larger thread groups with
       * barriers are refused at shader creation). docs/d3d11-fl11.md lists
       * the deviations. The mask has to be contiguous from 10_0 up. */
      if (pData->DataSize >= sizeof(D3D11DDI_3DPIPELINESUPPORT_CAPS)) {
         D3D11DDI_3DPIPELINESUPPORT_CAPS *caps = (D3D11DDI_3DPIPELINESUPPORT_CAPS *)pData->pData;
         caps->Caps = D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(D3D11DDI_3DPIPELINELEVEL_10_0) |
                      D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(D3D11DDI_3DPIPELINELEVEL_10_1);
         Adapter *pAdapter = CastAdapter(hAdapter);
         if (pAdapter && SunxiLevel11Supported(pAdapter->screen)) {
            caps->Caps |= D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(D3D11DDI_3DPIPELINELEVEL_11_0) |
                          D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(D3D11_1DDI_3DPIPELINELEVEL_11_1);
         }
      }
      break;
   case D3D11_1DDICAPS_D3D11_OPTIONS:
      if (pData->DataSize >= sizeof(D3D11_1DDI_D3D11_OPTIONS_DATA)) {
         D3D11_1DDI_D3D11_OPTIONS_DATA *opts = (D3D11_1DDI_D3D11_OPTIONS_DATA *)pData->pData;
         /* PowerVR Gallium implements all 16 bitwise logic ops via nir_lower_blend. */
         opts->OutputMergerLogicOp = TRUE;
         opts->AssignDebugBinarySupport = FALSE;
      }
      break;
   case D3D11_1DDICAPS_ARCHITECTURE_INFO:
      /* TileBasedDeferredRenderer FALSE, although the PowerVR GPU is one:
       * TRUE moves D2D, DWM and XAML onto tile-deferred rendering
       * strategies; another D3D11 driver (Triton, tritonDDI.c) found that
       * this cost text labels and title bars in Explorer and the Start
       * menu. Not validated here either. FALSE (zeroed). */
      break;
   case D3D11_1DDICAPS_SHADER_MIN_PRECISION_SUPPORT:
      /* No 10- or 16-bit minimum precision: the runtime runs min16float
       * and friends at 32 bits. 0 / 0 (zeroed). */
      break;
   default:
      break;
   }
#endif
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
   SunxiReleaseSharedScreen(pAdapter->screen);
   free(pAdapter);

   --numAdapters;
#if 0
   if (numAdapters == 0) {
      debug_memory_end(memdbg_no);
   }
#endif

   return S_OK;
}
