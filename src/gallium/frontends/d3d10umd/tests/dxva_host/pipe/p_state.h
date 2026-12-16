/* SPDX-License-Identifier: MIT */

/*
 * For the host test of sunxi_dxva_h264.c only: the members of
 * struct pipe_resource it reads (width0, height0 of the stacked NV12
 * texture), without the rest of Gallium (whose real header needs Mesa's
 * generated format tables). Not the Gallium header.
 */

#ifndef SUNXI_DXVA_HOST_P_STATE_H
#define SUNXI_DXVA_HOST_P_STATE_H

#include <stdint.h>

struct pipe_resource {
   uint32_t width0;
   uint32_t height0;
   uint16_t depth0;
   uint16_t array_size;
};

#endif
