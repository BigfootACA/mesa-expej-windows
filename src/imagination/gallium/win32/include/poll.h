/* SPDX-License-Identifier: MIT */
/* Windows: see pvr_native_win32.h. */
#ifndef PVR_NATIVE_WIN32_POLL_H
#define PVR_NATIVE_WIN32_POLL_H

#undef POLLIN
#undef POLLOUT
#undef POLLERR
#undef POLLHUP
#undef POLLNVAL
#define POLLIN 0x001
#define POLLOUT 0x004
#define POLLERR 0x008
#define POLLHUP 0x010
#define POLLNVAL 0x020

#endif
