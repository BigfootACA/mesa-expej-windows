/* SPDX-License-Identifier: MIT */
#include "sunxi_trace.h"

#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <evntprov.h>

static const GUID sunxi_trace_guid = {
   0x683e834b, 0xe81c, 0x4186, {0x98, 0x17, 0x33, 0x45, 0xf4, 0xde, 0x20, 0x81}};

static REGHANDLE sunxi_trace_handle;
/* 0: not registered, 1: registering, 2: registered, 3: failed */
static volatile LONG sunxi_trace_state;

static bool
sunxi_trace_ready(void)
{
   LONG state = sunxi_trace_state;
   if (state == 0) {
      if (InterlockedCompareExchange(&sunxi_trace_state, 1, 0) == 0) {
         const ULONG err = EventRegister(&sunxi_trace_guid, NULL, NULL, &sunxi_trace_handle);
         InterlockedExchange(&sunxi_trace_state, err == ERROR_SUCCESS ? 2 : 3);
      }
      state = sunxi_trace_state;
   }
   /* Messages from other threads while one registers are dropped. */
   return state == 2 && EventProviderEnabled(sunxi_trace_handle, 4, 0);
}

bool
sunxi_trace_enabled(void)
{
   return sunxi_trace_ready();
}

void
sunxi_trace_write(const char *msg)
{
   if (!msg || !sunxi_trace_ready())
      return;

   WCHAR wbuf[1024];
   int n = MultiByteToWideChar(CP_UTF8, 0, msg, -1, wbuf, ARRAYSIZE(wbuf));
   if (n == 0) {
      /* Too long (or not UTF-8): keep the start of it. */
      n = MultiByteToWideChar(CP_ACP, 0, msg, (int)strnlen(msg, ARRAYSIZE(wbuf) - 1), wbuf,
                              ARRAYSIZE(wbuf) - 1);
      wbuf[n > 0 ? n : 0] = 0;
   }
   EventWriteString(sunxi_trace_handle, 4, 0, wbuf);
}

void
sunxi_trace_printf(const char *format, ...)
{
   if (!sunxi_trace_ready())
      return;

   char buf[1024];
   va_list ap;
   va_start(ap, format);
   vsnprintf(buf, sizeof(buf), format, ap);
   va_end(ap);
   sunxi_trace_write(buf);
}

void
sunxi_trace_shutdown(void)
{
   if (InterlockedExchange(&sunxi_trace_state, 3) == 2)
      EventUnregister(sunxi_trace_handle);
}

#else

bool
sunxi_trace_enabled(void)
{
   return false;
}

void
sunxi_trace_write(const char *msg)
{
   (void)msg;
}

void
sunxi_trace_printf(const char *format, ...)
{
   (void)format;
}

void
sunxi_trace_shutdown(void)
{
}

#endif
