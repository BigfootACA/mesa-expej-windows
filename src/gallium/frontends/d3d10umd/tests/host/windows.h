/* SPDX-License-Identifier: MIT */

/*
 * The few Windows types the shader translation files of the frontend
 * (ShaderParse.c, ShaderTGSI.c, ShaderDump.cpp, Debug.h) use, for the host
 * test (tests/meson.build). Not a Windows header.
 */

#ifndef D3D10UMD_HOST_WINDOWS_H
#define D3D10UMD_HOST_WINDOWS_H

#include <stddef.h>
#include <stdint.h>

typedef uint8_t BYTE;
typedef uint16_t WORD;
typedef uint32_t DWORD;
typedef uint32_t UINT;
typedef uint32_t UINT32;
typedef int32_t INT;
typedef int32_t LONG;
typedef int32_t BOOL;
typedef int32_t HRESULT;
typedef int32_t NTSTATUS;
typedef int64_t LONG64;
typedef size_t SIZE_T;
typedef void VOID;

typedef union {
   int64_t QuadPart;
} LARGE_INTEGER;

#ifndef CONST
#define CONST const
#endif
#ifndef APIENTRY
#define APIENTRY
#endif

static inline BOOL
QueryPerformanceCounter(LARGE_INTEGER *t)
{
   t->QuadPart = 0;
   return 1;
}

#endif
