/* SPDX-License-Identifier: MIT */

/*
 * The few Windows types sunxi_dxva_h264.h / dxva.h use, for the host test
 * of sunxi_dxva_h264.c (tests/sunxi_dxva_h264_test.c). Not a Windows header.
 */

#ifndef SUNXI_DXVA_HOST_WINDOWS_H
#define SUNXI_DXVA_HOST_WINDOWS_H

#include <stddef.h>
#include <stdint.h>

typedef uint8_t BYTE;
typedef uint8_t UCHAR;
typedef int8_t CHAR;            /* signed, as on Windows */
typedef uint16_t WORD;
typedef uint16_t USHORT;
typedef int16_t SHORT;
typedef uint32_t DWORD;
typedef uint32_t UINT;
typedef int32_t INT;
typedef int32_t LONG;
typedef int32_t BOOL;
typedef uint8_t UINT8;
typedef uint16_t UINT16;

#endif
