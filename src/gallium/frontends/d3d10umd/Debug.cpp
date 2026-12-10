#include "Debug.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>


#if MESA_DEBUG

unsigned st_debug = 0;

static const
struct debug_named_value st_debug_flags[] = {
   {"oldtexops", ST_DEBUG_OLD_TEX_OPS, "oldtexops"},
   {"tgsi", ST_DEBUG_TGSI, "tgsi"},
   DEBUG_NAMED_VALUE_END
};
void
st_debug_parse(void)
{
   st_debug = debug_get_flags_option("ST_DEBUG", st_debug_flags, st_debug);
}

#endif


void
DebugPrintf(const char *format, ...)
{
    char buf[4096];

    va_list ap;
    va_start(ap, format);
    vsnprintf(buf, sizeof buf, format, ap);
    va_end(ap);

    OutputDebugStringA(buf);
}


/**
 * Produce a human readable message from HRESULT.
 *
 * @sa http://msdn.microsoft.com/en-us/library/ms679351(VS.85).aspx
 */
void
CheckHResult(HRESULT hr, const char *function, unsigned line)
{
   if (FAILED(hr)) {
      LPSTR lpMessageBuffer = NULL;

      FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER |
                     FORMAT_MESSAGE_FROM_SYSTEM,
                     NULL,
                     hr,
                     MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
                     (LPSTR)&lpMessageBuffer,
                     0,
                     NULL);

      DebugPrintf("%s: %u: 0x%08lX: %s", function, line, hr, lpMessageBuffer);

      LocalFree(lpMessageBuffer);
   }
}


void
AssertFail(const char *expr,
           const char *file,
           unsigned line,
           const char *function)
{
   DebugPrintf("%s:%u:%s: Assertion `%s' failed.\n", file, line, function, expr);
#if defined(__GNUC__)
   __builtin_debugtrap();
#elif defined(_MSC_VER)
   __debugbreak();
#else
   DebugBreak();
#endif
}


/*
 * Per-process draw trace.
 *  - SUNXI_DRAWLOG=1 in the environment (test programs): to stderr.
 *  - C:\ProgramData\sunxi\drawlog exists (DWM and other processes that
 *    cannot be restarted with a new environment): to the debugger, toggled
 *    at run time (checked once a second). If the file holds a decimal pid,
 *    only that process traces.
 */
static int s_drawlogEnv = -1;
static bool s_drawDump;   /* "<pid> dump" in the trigger file: also dump sampled textures */

static bool
SunxiDrawLogFileOn(void)
{
   HANDLE h = CreateFileA("C:\\ProgramData\\sunxi\\drawlog", GENERIC_READ,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
   if (h == INVALID_HANDLE_VALUE)
      return false;
   char buf[32] = {0};
   DWORD got = 0;
   ReadFile(h, buf, sizeof(buf) - 1, &got, NULL);
   CloseHandle(h);
   const unsigned long pid = strtoul(buf, NULL, 10);
   s_drawDump = strstr(buf, "dump") != NULL;
   return pid == 0 || pid == GetCurrentProcessId();
}

bool
SunxiDrawDumpEnabled(void)
{
   return SunxiDrawLogEnabled() && s_drawDump;
}

bool
SunxiDrawLogEnabled(void)
{
   if (s_drawlogEnv < 0) {
      const char *v = getenv("SUNXI_DRAWLOG");
      s_drawlogEnv = v && *v && *v != '0';
   }
   if (s_drawlogEnv)
      return true;
   static ULONGLONG lastCheck;
   static bool fileOn;
   const ULONGLONG now = GetTickCount64();
   if (now - lastCheck >= 1000) {
      lastCheck = now;
      fileOn = SunxiDrawLogFileOn();
   }
   return fileOn;
}

void
SunxiDrawLog(const char *format, ...)
{
   if (!SunxiDrawLogEnabled())
      return;
   va_list ap;
   va_start(ap, format);
   if (s_drawlogEnv) {
      vfprintf(stderr, format, ap);
      fflush(stderr);
   } else {
      char buf[1024];
      int n = snprintf(buf, sizeof(buf), "SUNXI_DRAW[%lu]: ", GetCurrentProcessId());
      if (n > 0 && n < (int)sizeof(buf))
         vsnprintf(buf + n, sizeof(buf) - n, format, ap);
      OutputDebugStringA(buf);
   }
   va_end(ap);
}
