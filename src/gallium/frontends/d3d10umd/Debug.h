#pragma once

#ifdef __MINGW32__
#undef WIN32_LEAN_AND_MEAN /* for DEFINE_GUID macro */
#define _NO_OLDNAMES       /* avoid defining ssize_t */
#include <stdio.h>         /* for vsnprintf */
#undef fileno              /* we redefine this in vm_basic_defs.h */
#endif

#include <windows.h>
#include "util/u_debug.h"
#include "util/sunxi_trace.h"

#ifdef __cplusplus
extern "C" {
#endif


#define ST_DEBUG_OLD_TEX_OPS   (1 <<  0)
#define ST_DEBUG_TGSI          (1 <<  1)


#if MESA_DEBUG
extern unsigned st_debug;
#else
#define st_debug 0
#endif


#if MESA_DEBUG
void st_debug_parse(void);
#else
#define st_debug_parse() ((void)0)
#endif


void
DebugPrintf(const char *format, ...);

bool
SunxiDrawLogEnabled(void);

bool
SunxiDrawDumpEnabled(void);

bool
SunxiShareDumpEnabled(void);

unsigned
SunxiTraceEpoch(void);

void
SunxiDrawLog(const char *format, ...);

/*
 * Where a frame's time goes: the driver entry points that can take long add
 * their time to a stage, and every 64th Present traces the means per frame
 * (FRTIME). What is left of the frame period is the application itself and
 * entry points that are not timed.
 */
enum SunxiFrameStage {
   SUNXI_FT_DRAW,           /* Draw* */
   SUNXI_FT_FLUSH,          /* Flush */
   SUNXI_FT_MAP,            /* ResourceMap and its variants */
   SUNXI_FT_COPY,           /* ResourceCopy, ResourceCopyRegion, Blt */
   SUNXI_FT_ROTATE,         /* RotateResourceIdentities */
   SUNXI_FT_PRESENT_FLUSH,  /* Present: flush of the frame */
   SUNXI_FT_PRESENT_PUBLISH,/* Present: surfaces to the WDDM allocations and the share store */
   SUNXI_FT_PRESENT_CB,     /* Present: the runtime's present callback */
   SUNXI_FT_BIND,           /* SetShaderResources, SetRenderTargets, ClearRenderTargetView */
   SUNXI_FT_UPDATE,         /* ResourceUpdateSubResourceUP */
   /*
    * From here on: time that is already inside one of the stages above (or
    * may be), traced on a line of its own and not part of the sum.
    */
   SUNXI_FT_INSIDE_FIRST,
   SUNXI_FT_CONSUME = SUNXI_FT_INSIDE_FIRST, /* SunxiWddmSyncResourceFromAlloc: a surface of another process */
   SUNXI_FT_PUBLISH,        /* SunxiWddmSyncResourceToAlloc: a surface for other processes, wherever it is called */
   SUNXI_FT_COUNT
};

void
SunxiFrameTimeAdd(enum SunxiFrameStage stage, LONG64 ticks);

void
SunxiFrameTimePresent(void);

static inline LONG64
SunxiFrameTicks(void)
{
   LARGE_INTEGER t;
   QueryPerformanceCounter(&t);
   return t.QuadPart;
}

#ifdef __cplusplus
struct SunxiFrameTimer {
   enum SunxiFrameStage stage;
   bool active;
   LONG64 start;
   explicit SunxiFrameTimer(enum SunxiFrameStage s)
      : stage(s), active(sunxi_trace_enabled()), start(active ? SunxiFrameTicks() : 0) {}
   ~SunxiFrameTimer() { if (active) SunxiFrameTimeAdd(stage, SunxiFrameTicks() - start); }
};
#endif


void
CheckHResult(HRESULT hr, const char *function, unsigned line);


#define CHECK_NTSTATUS(status) \
   CheckNTStatus(status, __func__, __LINE__)


#define CHECK_HRESULT(hr) \
   CheckHResult(hr, __func__, __LINE__)


void
AssertFail(const char *expr, const char *file, unsigned line, const char *function);


#ifndef NDEBUG
#define ASSERT(expr) ((expr) ? (void)0 : AssertFail(#expr, __FILE__, __LINE__, __func__))
#else
#define ASSERT(expr) do { } while (0 && (expr))
#endif


/* C:\ProgramData\sunxi\ddilog (checked once per process): the first 600
 * DDI entry points each process calls go to the trace. */
void SunxiLogEntry(const char *func);
#define LOG_ENTRYPOINT() SunxiLogEntry(__func__)

#if !defined(NDEBUG)
#define LOG_UNSUPPORTED_ENTRYPOINT() DebugPrintf("%s XXX\n", __func__)
#define LOG_UNSUPPORTED(expr) \
   do { if (expr) DebugPrintf("%s:%d XXX %s\n", __func__, __LINE__, #expr); } while(0)
#else
#define LOG_UNSUPPORTED_ENTRYPOINT() (void)0
#define LOG_UNSUPPORTED(expr) do { (void)(expr); } while(0)
#endif


#ifdef __cplusplus
}
#endif

