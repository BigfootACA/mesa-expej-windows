#pragma once
/* SPDX-License-Identifier: MIT */
#ifdef SUNXI_WDM
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef signed int int32_t;
typedef unsigned long long uint64_t;
#ifndef _SIZE_T_DEFINED
typedef unsigned long long size_t;
#define _SIZE_T_DEFINED
#endif
#ifndef __cplusplus
typedef unsigned char bool;
#define true 1
#define false 0
#endif
#else
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#endif

#define DOD_MAX_MODES 32u

#define DOD_TIMING_HSYNC_POS 1u
#define DOD_TIMING_VSYNC_POS 2u

typedef struct {
    uint32_t hz;
    uint32_t width;
    uint32_t hfront;
    uint32_t hsync;
    uint32_t hback;
    uint32_t height;
    uint32_t vfront;
    uint32_t vsync;
    uint32_t vback;
    uint32_t flags;
    uint32_t vic;
} DOD_TIMING;

typedef struct {
    bool valid;
    bool is_hdmi;
    uint32_t mode_count;
    DOD_TIMING modes[DOD_MAX_MODES];
} DOD_EDID_INFO;

#ifdef __cplusplus
extern "C" {
#endif

bool DodEdidChecksumOk(const uint8_t *block128);
bool DodEdidParse(const uint8_t *edid, size_t length, DOD_EDID_INFO *out);
bool DodTimingEqual(const DOD_TIMING *a, const DOD_TIMING *b);

#ifdef __cplusplus
}
#endif
