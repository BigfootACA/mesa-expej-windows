/* SPDX-License-Identifier: MIT */
/*
 * SharedScreen.h -- the pipe_screens of a process (Adapter.cpp).
 */
#ifndef SUNXI_SHARED_SCREEN_H
#define SUNXI_SHARED_SCREEN_H

enum SunxiScreen {
   SUNXI_SCREEN_MAIN,     /* the Direct3D 10 / 11 adapters and their first device */
   SUNXI_SCREEN_SECOND,   /* the next Direct3D 10 / 11 device (SunxiAcquireDeviceScreen) */
   SUNXI_SCREEN_D3D9,
   SUNXI_SCREEN_COUNT
};

struct pipe_screen *SunxiAcquireSharedScreen(enum SunxiScreen which);
void SunxiReleaseSharedScreen(struct pipe_screen *screen);

/* The screen of a new Direct3D 10 / 11 device; NULL: the one of its adapter. */
struct pipe_screen *SunxiAcquireDeviceScreen(struct pipe_screen *adapterScreen);
void SunxiReleaseDeviceScreen(struct pipe_screen *screen);

#endif
