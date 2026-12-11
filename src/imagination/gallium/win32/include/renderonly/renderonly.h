/* SPDX-License-Identifier: MIT */
/* Windows: there is no KMS device to scan out through. See pvr_native_win32.h. */
#ifndef PVR_NATIVE_WIN32_RENDERONLY_H
#define PVR_NATIVE_WIN32_RENDERONLY_H

#include <stdbool.h>
#include <stddef.h>

struct pipe_resource;
struct winsys_handle;
struct renderonly_scanout;

struct renderonly {
   void (*destroy)(struct renderonly *ro);
};

static inline struct renderonly_scanout *
renderonly_scanout_for_resource(struct pipe_resource *rsc, struct renderonly *ro,
                                struct winsys_handle *out_handle)
{
   (void)rsc;
   (void)ro;
   (void)out_handle;
   return NULL;
}

static inline void
renderonly_scanout_destroy(struct renderonly_scanout *scanout, struct renderonly *ro)
{
   (void)scanout;
   (void)ro;
}

static inline bool
renderonly_get_handle(struct renderonly_scanout *scanout, struct winsys_handle *handle)
{
   (void)scanout;
   (void)handle;
   return false;
}

static inline struct renderonly_scanout *
renderonly_create_gpu_import_for_resource(struct pipe_resource *rsc, struct renderonly *ro,
                                          struct winsys_handle *out_handle)
{
   (void)rsc;
   (void)ro;
   (void)out_handle;
   return NULL;
}

#endif
