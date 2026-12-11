#include "Debug.h"
#include "util/sunxi_trace.h"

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

    sunxi_trace_write(buf);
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
static bool s_shareOnly;  /* "<pid|names> share": only the share pub/read dumps, no draw log
                           * (logging every DWM draw over KDNET stalls the board) */

static bool
SunxiDrawLogFileOn(void)
{
   HANDLE h = CreateFileA("C:\\ProgramData\\sunxi\\drawlog", GENERIC_READ,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
   if (h == INVALID_HANDLE_VALUE)
      return false;
   char buf[64] = {0};
   DWORD got = 0;
   ReadFile(h, buf, sizeof(buf) - 1, &got, NULL);
   CloseHandle(h);
   s_drawDump = strstr(buf, "dump") != NULL;
   s_shareOnly = strstr(buf, "share") != NULL;
   /* First word: a pid (0 = every process) or an executable name such as
    * "taskmgr.exe", which also catches a process before its pid is known. */
   char word[48] = {0};
   unsigned n = 0;
   while (buf[n] && buf[n] != ' ' && buf[n] != '\r' && buf[n] != '\n' && n < sizeof(word) - 1) {
      word[n] = buf[n];
      ++n;
   }
   if (word[0] >= '0' && word[0] <= '9') {
      const unsigned long pid = strtoul(word, NULL, 10);
      return pid == 0 || pid == GetCurrentProcessId();
   }
   /* "taskmgr.exe,dwm.exe": any of several comma-separated names */
   char exe[MAX_PATH] = {0};
   GetModuleFileNameA(NULL, exe, sizeof(exe));
   const char *base = strrchr(exe, '\\');
   base = base ? base + 1 : exe;
   for (char *name = strtok(word, ","); name; name = strtok(NULL, ",")) {
      if (_stricmp(base, name) == 0)
         return true;
   }
   return false;
}

/* Bumped each time the trigger file starts matching this process, so the
 * per-process dump limits (40 render targets, textures and shaders once)
 * start over for every activation of a long-lived process such as DWM. */
static volatile LONG s_traceEpoch;

unsigned
SunxiTraceEpoch(void)
{
   return (unsigned)s_traceEpoch;
}

/* The trigger file names this process (checked at most once a second). */
static bool
SunxiTraceFileMatched(void)
{
   static ULONGLONG lastCheck;
   static bool fileOn;
   const ULONGLONG now = GetTickCount64();
   if (now - lastCheck >= 1000) {
      lastCheck = now;
      const bool on = SunxiDrawLogFileOn();
      if (on && !fileOn)
         InterlockedIncrement(&s_traceEpoch);
      fileOn = on;
   }
   return fileOn;
}

bool
SunxiDrawDumpEnabled(void)
{
   return SunxiDrawLogEnabled() && s_drawDump;
}

bool
SunxiShareDumpEnabled(void)
{
   return SunxiTraceFileMatched() && (s_drawDump || s_shareOnly);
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
   return SunxiTraceFileMatched() && !s_shareOnly;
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
      sunxi_trace_write(buf);
   }
   va_end(ap);
}


/* See Debug.h. */
extern "C" void pvr_native_os_stats(uint64_t stats[4]);

static volatile LONG64 s_frameTicks[SUNXI_FT_COUNT];
static volatile LONG s_frameCalls[SUNXI_FT_COUNT];

void
SunxiFrameTimeAdd(enum SunxiFrameStage stage, LONG64 ticks)
{
   InterlockedAdd64(&s_frameTicks[stage], ticks);
   InterlockedIncrement(&s_frameCalls[stage]);
}

/*
 * At the start of every Present of this process. Two devices that present
 * at once (none known) would share the figures.
 */
void
SunxiFrameTimePresent(void)
{
   static volatile LONG s_presents;
   static LONG64 s_lastAt, s_lastTicks[SUNXI_FT_COUNT];
   static LONG s_lastCalls[SUNXI_FT_COUNT];
   static uint64_t s_lastStats[4];
   enum { every = 64 };

   const LONG n = InterlockedIncrement(&s_presents);
   if (n % every)
      return;
   const LONG64 now = SunxiFrameTicks();
   LONG64 ticks[SUNXI_FT_COUNT];
   LONG calls[SUNXI_FT_COUNT];
   for (unsigned i = 0; i < SUNXI_FT_COUNT; ++i) {
      ticks[i] = s_frameTicks[i];
      calls[i] = s_frameCalls[i];
   }
   uint64_t stats[4] = { 0, 0, 0, 0 };
   pvr_native_os_stats(stats);

   if (s_lastAt) {
      LARGE_INTEGER freq;
      QueryPerformanceFrequency(&freq);
      const double us = 1e6 / (double)freq.QuadPart / every;
      double t[SUNXI_FT_COUNT], sum = 0.0;
      for (unsigned i = 0; i < SUNXI_FT_COUNT; ++i) {
         t[i] = (double)(ticks[i] - s_lastTicks[i]) * us;
         sum += t[i];
      }
      const double period = (double)(now - s_lastAt) * us;
      sunxi_trace_printf("FRTIME pid=%lu n=%ld per frame us: period=%.0f (%.1f fps) "
                         "draw=%.0f x%.1f flush=%.0f x%.1f map=%.0f x%.1f copy=%.0f x%.1f rotate=%.0f "
                         "present-flush=%.0f present-publish=%.0f present-cb=%.0f other=%.0f; "
                         "GPU: jobs %.1f, waits %.1f taking %.0f us, kernel waits %.1f\n",
                         GetCurrentProcessId(), n, period, period > 0.0 ? 1e6 / period : 0.0,
                         t[SUNXI_FT_DRAW], (double)(calls[SUNXI_FT_DRAW] - s_lastCalls[SUNXI_FT_DRAW]) / every,
                         t[SUNXI_FT_FLUSH], (double)(calls[SUNXI_FT_FLUSH] - s_lastCalls[SUNXI_FT_FLUSH]) / every,
                         t[SUNXI_FT_MAP], (double)(calls[SUNXI_FT_MAP] - s_lastCalls[SUNXI_FT_MAP]) / every,
                         t[SUNXI_FT_COPY], (double)(calls[SUNXI_FT_COPY] - s_lastCalls[SUNXI_FT_COPY]) / every,
                         t[SUNXI_FT_ROTATE], t[SUNXI_FT_PRESENT_FLUSH], t[SUNXI_FT_PRESENT_PUBLISH],
                         t[SUNXI_FT_PRESENT_CB], period - sum,
                         (double)(stats[0] - s_lastStats[0]) / every,
                         (double)(stats[1] - s_lastStats[1]) / every,
                         (double)(stats[2] - s_lastStats[2]) / every,
                         (double)(stats[3] - s_lastStats[3]) / every);
   }
   s_lastAt = now;
   for (unsigned i = 0; i < SUNXI_FT_COUNT; ++i) {
      s_lastTicks[i] = ticks[i];
      s_lastCalls[i] = calls[i];
   }
   memcpy(s_lastStats, stats, sizeof(stats));
}
