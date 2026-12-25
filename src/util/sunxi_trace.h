/* SPDX-License-Identifier: MIT */
#ifndef SUNXI_TRACE_H
#define SUNXI_TRACE_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Debug messages of the sunxi GPU stack (d3d10umd, zink, PowerVR ICD) go to
 * ETW, provider "WindowsSunxi.Driver" {683e834b-e81c-4186-9817-3345f4de2081}
 * (the KMD's TraceLogging provider), as string events at level 4, instead
 * of OutputDebugString: with a kernel debugger attached every debug string
 * goes over KDNET and slowed the whole board to a crawl. Nothing is written
 * unless a trace session enables the provider.
 */
bool sunxi_trace_enabled(void);
void sunxi_trace_write(const char *msg);
void sunxi_trace_printf(const char *format, ...)
#if defined(__GNUC__) || defined(__clang__)
   __attribute__((format(printf, 1, 2)))
#endif
   ;
/* From DllMain, before the module is unloaded: no messages after this. */
void sunxi_trace_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif
