/* SPDX-License-Identifier: MIT */
#ifndef PVR_WGL_PUBLIC_H
#define PVR_WGL_PUBLIC_H

#include <windows.h>

#ifdef __cplusplus
extern "C" {
#endif

struct pipe_screen;
struct stw_winsys_framebuffer;

/* A flip-model DXGI framebuffer for a window (pvr_wgl_framebuffer.cpp); NULL
 * when the pixel format does not fit, then stw presents through GDI. */
struct stw_winsys_framebuffer *
pvr_wgl_create_framebuffer(struct pipe_screen *screen, HWND hWnd, int iPixelFormat);

#ifdef __cplusplus
}
#endif

#endif
