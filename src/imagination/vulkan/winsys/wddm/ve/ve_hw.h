/* SPDX-License-Identifier: MIT */
#ifndef SUNXI_VE_HW_H
#define SUNXI_VE_HW_H

#ifdef _KERNEL_MODE
#include <ntddk.h>
typedef INT8   int8_t;
typedef UINT8  uint8_t;
typedef INT16  int16_t;
typedef UINT16 uint16_t;
typedef INT32  int32_t;
typedef UINT32 uint32_t;
typedef UINT64 uint64_t;
#ifndef __cplusplus
typedef BOOLEAN bool;
#ifndef true
#define true  TRUE
#define false FALSE
#endif
#endif
#else
#include <stdbool.h>
#include <stdint.h>
#endif

/*
 * Register layer of the Allwinner A733 (sun60iw2) video engine, decoder
 * side: H.264 slice decoding.
 *
 * The decoder of the A733 is the classic "Cedar" engine: the H.264 block
 * sits at +0x200 and is programmed the way the mainline Linux driver
 * (Cedrus) programs an H6. That was established by reading the vendor's
 * user-mode decoder for this chip against Cedrus and the BSP kernel driver
 * (windows-sunxi/out/ref/ve-notes/h264-a733-programming.md); only register
 * facts are taken from those, no code. Nothing here has run on the chip
 * yet: where the vendor library and Cedrus differ, a SUNXI_VE_QUIRK_* bit
 * selects the behaviour, so that both can be tried on the board.
 *
 * The engine has no register for address bits above 31 (the BSP reaches it
 * through an IOMMU). Without an IOMMU every buffer handed to it must lie
 * below 4 GiB; SunxiVeHwCheckSlice refuses anything else.
 *
 * HEVC Main (8-bit 4:2:0) slice decoding is in ve_hw_hevc.c, on the
 * engine's H.265 block at +0x500 (VE_MODE 4), programmed as Cedrus programs
 * it (mainline drivers/staging/media/sunxi/cedrus/cedrus_h265.c and
 * cedrus_regs.h, torvalds/linux 09a36f3815fa; GPL-2.0, used as a register
 * reference only: the register facts are restated here, no code is taken).
 * Its section of this header cites the line of cedrus_regs.h for every
 * register and field; nothing of it has run on the A733 yet either.
 */

/* Decoder window: 0x01C0E000. Everything used here is in its first 4 KiB. */
#define SUNXI_VE_MIN_MMIO_BYTES        0x1000u

/* ---- top level ---------------------------------------------------------- */
#define SUNXI_VE_MODE                  0x0000u
#define SUNXI_VE_RESET                 0x0004u
#define SUNXI_VE_TOP_1C                0x001Cu  /* bit 8 is cleared by the vendor's reset */
#define SUNXI_VE_BUF_CTRL              0x0050u
#define SUNXI_VE_DBLK_BUF              0x0054u
#define SUNXI_VE_INTRAPRED_BUF         0x0058u
#define SUNXI_VE_PRIMARY_CHROMA_LEN    0x00C4u
#define SUNXI_VE_PRIMARY_STRIDE        0x00C8u
#define SUNXI_VE_CHROMA_LEN            0x00CCu
#define SUNXI_VE_SECONDARY_OUT         0x00E8u
#define SUNXI_VE_PRIMARY_OUT_FMT       0x00ECu
#define SUNXI_VE_DEC_IP_VERSION        0x00E0u  /* new parts: 20 bits */
#define SUNXI_VE_ENC_IP_VERSION        0x00E4u
#define SUNXI_VE_VERSION               0x00F0u  /* old parts: chip id in [31:16] */

#define SUNXI_VE_MODE_ENGINE_MASK      0x0000000Fu
#define SUNXI_VE_MODE_ENGINE_H264      0x00000001u
#define SUNXI_VE_MODE_ENGINE_VC1       0x00000002u   /* the VC-1 block at VE+0x300 (vc1 notes §1.2) */
#define SUNXI_VE_MODE_ENGINE_OFF       0x00000007u
#define SUNXI_VE_VC1_BASE              0x0300u
#define SUNXI_VE_MODE_BIT10            (1u << 10)   /* set by the vendor on two of the three candidate IP versions */
#define SUNXI_VE_MODE_DDR_BW_128       (3u << 16)
#define SUNXI_VE_MODE_REC_WR_2MB       (1u << 20)
#define SUNXI_VE_MODE_WIDTH_OVER_2048  (1u << 21)
#define SUNXI_VE_MODE_WIDTH_4096       (1u << 22)

#define SUNXI_VE_RESET_DECODER         (1u << 16)

/* In the encoder's top block, which shares the window; reset of the register sequencer ("VCU"). */
#define SUNXI_VE_VCU_CTRL              0x0804u
#define SUNXI_VE_VCU_CTRL_PULSE        ((1u << 0) | (1u << 4))

/* BUF_CTRL: where the deblocking ([1:0]) and intra prediction ([3:2]) line buffers live. */
#define SUNXI_VE_BUF_CTRL_MASK         0x0000000Fu
#define SUNXI_VE_BUF_CTRL_DBLK_MIXED   (1u << 0)
#define SUNXI_VE_BUF_CTRL_INTRA_MIXED  (1u << 2)

#define SUNXI_VE_PRIMARY_OUT_FMT_MASK  (7u << 4)
#define SUNXI_VE_PRIMARY_OUT_FMT_NV12  (4u << 4)    /* 0 (reset) = 32x32 tiled */
#define SUNXI_VE_PRIMARY_OUT_CLEAR     ((7u << 4) | 7u | (1u << 16) | (1u << 17))

/* ---- H.264 block -------------------------------------------------------- */
#define SUNXI_VE_H264_SPS              0x0200u
#define SUNXI_VE_H264_PPS              0x0204u
#define SUNXI_VE_H264_SHS              0x0208u
#define SUNXI_VE_H264_SHS2             0x020Cu
#define SUNXI_VE_H264_SHS_WP           0x0210u
#define SUNXI_VE_H264_SHS_QP           0x021Cu
#define SUNXI_VE_H264_CTRL             0x0220u
#define SUNXI_VE_H264_TRIGGER          0x0224u
#define SUNXI_VE_H264_STATUS           0x0228u
#define SUNXI_VE_H264_CUR_MB_NUM       0x022Cu
#define SUNXI_VE_H264_VLD_ADDR         0x0230u
#define SUNXI_VE_H264_VLD_OFFSET       0x0234u
#define SUNXI_VE_H264_VLD_LEN          0x0238u
#define SUNXI_VE_H264_VLD_END          0x023Cu
#define SUNXI_VE_H264_SDROT_CTRL       0x0240u
#define SUNXI_VE_H264_OUTPUT_FRAME_IDX 0x024Cu
#define SUNXI_VE_H264_PIC_INFO_BUF     0x0250u
#define SUNXI_VE_H264_NEIGHBOR_BUF     0x0254u
#define SUNXI_VE_H264_MB_ADDR          0x0260u
#define SUNXI_VE_H264_BASIC_BITS       0x02DCu
#define SUNXI_VE_H264_SRAM_OFFSET      0x02E0u
#define SUNXI_VE_H264_SRAM_DATA        0x02E4u  /* the offset advances by 4 with every write */

#define SUNXI_VE_H264_CTRL_INT_SLICE   (1u << 0)
#define SUNXI_VE_H264_CTRL_INT_ERROR   (1u << 1)
#define SUNXI_VE_H264_CTRL_INT_DATA    (1u << 2)
#define SUNXI_VE_H264_CTRL_INT_MASK    0x00000007u
#define SUNXI_VE_H264_CTRL_BIT10       (1u << 10)   /* the vendor's value after every reset; purpose unknown */

#define SUNXI_VE_H264_TRIG_FLUSH_BITS  3u           /* | count << 8, at most 32 at a time */
#define SUNXI_VE_H264_TRIG_INIT_VLD    7u
#define SUNXI_VE_H264_TRIG_DECODE      8u

#define SUNXI_VE_H264_STAT_SLICE_DONE  (1u << 0)
#define SUNXI_VE_H264_STAT_ERROR       (1u << 1)
#define SUNXI_VE_H264_STAT_DATA_REQ    (1u << 2)
#define SUNXI_VE_H264_STAT_INT_MASK    0x00000007u
#define SUNXI_VE_H264_STAT_VLD_BUSY    (1u << 8)
#define SUNXI_VE_H264_STAT_DMA_BUSY    (1u << 22)   /* polled by the vendor only */

#define SUNXI_VE_H264_VLD_ADDR_VALID   (1u << 28)
#define SUNXI_VE_H264_VLD_ADDR_LAST    (1u << 29)
#define SUNXI_VE_H264_VLD_ADDR_FIRST   (1u << 30)

#define SUNXI_VE_H264_QP_DEFAULT_SCALING (1u << 24)

/* The engine's table memory, written through SRAM_OFFSET / SRAM_DATA (byte offsets). */
#define SUNXI_VE_H264_SRAM_WEIGHTS       0x000u   /* per list: 32 luma words, then 32 pairs of chroma words */
#define SUNXI_VE_H264_SRAM_WEIGHT_LIST   0x180u   /* bytes of one list */
#define SUNXI_VE_H264_SRAM_FRAMES        0x400u   /* 32 bytes a frame slot */
#define SUNXI_VE_H264_SRAM_REF_LIST0     0x640u
#define SUNXI_VE_H264_SRAM_REF_LIST1     0x664u
#define SUNXI_VE_H264_SRAM_SCALING_8X8_0 0x800u
#define SUNXI_VE_H264_SRAM_SCALING_8X8_1 0x840u
#define SUNXI_VE_H264_SRAM_SCALING_4X4   0x880u

#define SUNXI_VE_H264_MAX_FRAMES       18u      /* slots of the frame list */
#define SUNXI_VE_H264_MAX_REFS         32u      /* entries of a reference list */

/*
 * Where the vendor library and Cedrus do different things. Each bit selects
 * the vendor's way; SUNXI_VE_QUIRKS_DEFAULT is the starting point for the
 * first test on the board.
 */
#define SUNXI_VE_QUIRK_MODE_BIT10        (1u << 0)  /* VE_MODE bit 10 */
#define SUNXI_VE_QUIRK_CTRL_BIT10        (1u << 1)  /* H264 CTRL = 0x400 after reset, kept set */
#define SUNXI_VE_QUIRK_FRAME_FIELD_FLAGS (1u << 2)  /* frame list word 2, [1:0] and [5:4] = 2 for a field that is no reference */
#define SUNXI_VE_QUIRK_VLD_END_LAST_BYTE (1u << 3)  /* VLD_END = last byte, not one past it */
#define SUNXI_VE_QUIRK_KEEP_SDROT        (1u << 4)  /* do not write SDROT_CTRL = 0 */
#define SUNXI_VE_QUIRK_WAIT_DMA_IDLE     (1u << 5)  /* poll STATUS bit 22 before the bitstream is set up */
#define SUNXI_VE_QUIRK_VCU_PULSE         (1u << 6)  /* with every reset, pulse bits 0 and 4 of +0x804 as the BSP kernel driver does */
#define SUNXI_VE_QUIRKS_DEFAULT          (SUNXI_VE_QUIRK_CTRL_BIT10 | SUNXI_VE_QUIRK_VCU_PULSE)

typedef enum {
    SunxiVeCodecH264 = 1u,
    SunxiVeCodecHevc = 2u,      /* SUNXI_VE_HEVC_SLICE_DESC (ve_hw_hevc.c), never in a SUNXI_VE_SLICE_DESC */
    SunxiVeCodecMpeg12 = 3u,    /* SUNXI_VE_MPEG12_DESC (ve_hw_mpeg12.c) */
    SunxiVeCodecVp8 = 4u,       /* SUNXI_VE_VP8_DESC (ve_hw_vp8.c) */
    SunxiVeCodecMpeg4 = 5u,     /* SUNXI_VE_MPEG4_DESC (ve_hw_mpeg4.c): MPEG-4 Part 2, H.263, Sorenson */
    SunxiVeCodecJpeg = 6u,      /* SUNXI_VE_JPEG_DESC (ve_hw_jpeg.c): baseline JPEG / MJPEG */
    SunxiVeCodecVp9 = 7u,       /* SUNXI_VE_VP9_DESC (ve_hw_vp9.h / .c): VP9 Profile 0 on the H.265 block */
    SunxiVeCodecVc1 = 8u        /* SUNXI_VE_VC1_DESC (ve_hw_vc1.c): VC-1 / WMV9 on the VC-1 block */
} SUNXI_VE_CODEC;

typedef struct {
    void *Context;
    uint32_t (*Read32)(void *ctx, uint32_t offset);
    void (*Write32)(void *ctx, uint32_t offset, uint32_t value);
} SUNXI_VE_HW_IO;

#define SUNXI_VE_H264_PIC_FRAME        0u
#define SUNXI_VE_H264_PIC_FIELD        1u       /* coded as two fields */
#define SUNXI_VE_H264_PIC_MBAFF        2u

/* A slot of the frame list: the picture being decoded, or one it may refer to. */
typedef struct {
    uint64_t LumaPhys;          /* 0 = empty slot */
    uint64_t ChromaPhys;        /* interleaved CbCr (NV12) */
    uint64_t MvColPhys;         /* co-located motion data: top field, then the bottom field at + MvColFieldBytes */
    uint32_t MvColFieldBytes;
    int32_t  TopFieldOrderCnt;
    int32_t  BottomFieldOrderCnt;
    uint8_t  Structure;         /* SUNXI_VE_H264_PIC_* */
    uint8_t  TopIsReference;    /* used with SUNXI_VE_QUIRK_FRAME_FIELD_FLAGS only */
    uint8_t  BottomIsReference;
    uint8_t  Reserved;
} SUNXI_VE_H264_FRAME;

typedef struct {
    int16_t LumaWeight;
    int16_t LumaOffset;
    int16_t ChromaWeight[2];
    int16_t ChromaOffset[2];
} SUNXI_VE_H264_WEIGHT;

/*
 * One slice, with everything the engine wants from the parameter sets and
 * the slice header. The names are those of the H.264 syntax elements; a
 * count is the real count, not "minus 1".
 */
typedef struct {
    /* sequence parameter set */
    uint16_t PicWidthInMbs;             /* 1..256 */
    uint16_t PicHeightInMapUnits;       /* 1..256 */
    uint8_t  ChromaFormatIdc;           /* 1: only 4:2:0 is decoded */
    uint8_t  FrameMbsOnly;
    uint8_t  MbAdaptiveFrameField;
    uint8_t  Direct8x8Inference;

    /* picture parameter set */
    uint8_t  EntropyCodingMode;         /* 1 = CABAC */
    uint8_t  Transform8x8Mode;
    uint8_t  ConstrainedIntraPred;
    uint8_t  WeightedPred;
    uint8_t  WeightedBipredIdc;         /* 0..2 */
    uint8_t  NumRefIdxL0DefaultActive;  /* 1..32 */
    uint8_t  NumRefIdxL1DefaultActive;
    int8_t   ChromaQpIndexOffset;       /* -12..12 */
    int8_t   SecondChromaQpIndexOffset;

    /* slice header */
    uint8_t  SliceType;                 /* 0 = P, 1 = B, 2 = I */
    uint8_t  NalRefIdc;
    uint8_t  FieldPic;
    uint8_t  BottomField;
    uint8_t  FirstSliceOfPicture;
    uint8_t  DirectSpatialMvPred;
    uint8_t  CabacInitIdc;              /* 0..2 */
    uint8_t  DisableDeblockingFilterIdc;/* 0..2 */
    int8_t   SliceAlphaC0OffsetDiv2;    /* -6..6 */
    int8_t   SliceBetaOffsetDiv2;
    uint8_t  SliceQp;                   /* 26 + pic_init_qp_minus26 + slice_qp_delta: 0..51 */
    uint8_t  NumRefIdxL0Active;         /* in effect for this slice: 0 (I), else 1..32 */
    uint8_t  NumRefIdxL1Active;         /* 0 unless B */
    uint32_t FirstMbInSlice;

    /* explicit weighted prediction (P with WeightedPred, B with WeightedBipredIdc == 1) */
    uint8_t  UseWeightTable;
    uint8_t  LumaLog2WeightDenom;       /* 0..7 */
    uint8_t  ChromaLog2WeightDenom;
    SUNXI_VE_H264_WEIGHT Weights[2][SUNXI_VE_H264_MAX_REFS];

    /* RefPicList0/1 after modification: (frame slot << 1) | 1 for a bottom field */
    uint8_t  RefList[2][SUNXI_VE_H264_MAX_REFS];

    /* scaling lists in raster order; without them the engine uses flat 16 */
    uint8_t  UseScalingLists;
    uint8_t  Scaling4x4[6][16];
    uint8_t  Scaling8x8[2][64];         /* intra Y, inter Y */

    uint8_t  CurrentFrame;              /* slot of the picture being decoded */
    SUNXI_VE_H264_FRAME Frames[SUNXI_VE_H264_MAX_FRAMES];
} SUNXI_VE_H264_PARAMS;

/*
 * A slice and the memory it uses. All addresses are what the engine emits,
 * 32 bits: physical, or IOVAs when VE_DEC0/1 translate through the IOMMU
 * (sunxi_cedar_ve_interface.h, version 3); the caller keeps the memory in
 * place until the slice is done.
 */
typedef struct {
    SUNXI_VE_CODEC Codec;

    /*
     * The NAL unit of the slice, from its header byte (no start code), with
     * its emulation prevention bytes. BitstreamPhys is 16-byte aligned.
     * SliceDataBitOffset: bits from the NAL header byte to slice_data(),
     * counted without the emulation prevention bytes (the engine removes
     * them as it reads).
     */
    uint64_t BitstreamPhys;
    uint32_t BitstreamBytes;
    uint32_t SliceDataBitOffset;

    /* Work memory of the engine, per decoder instance (sizes: SunxiVeHwH264BufferSizes). */
    uint64_t PicInfoPhys;
    uint64_t NeighborPhys;              /* 16 KiB aligned */
    uint64_t DeblockPhys;               /* needed above 2048 pixels of width, else may be 0 */
    uint64_t IntraPredPhys;

    /*
     * Bytes per row of luma and of chroma, every frame (ABI 2): a multiple
     * of 16 from PicWidthInMbs * 16 up to 0xFFF0; 0 = PicWidthInMbs * 16
     * (as before ABI 2). Callers should give a multiple of 32: on the A733
     * a 720-wide stream decoded at pitch 720 came out wrong from its first
     * inter picture on (references read back wrong: refs16 / sd-ref1 on
     * the A7Z, GPU 304/305), while 736 and 704 decoded right.
     */
    uint32_t Pitch;
    uint32_t Reserved;                  /* 0 */

    SUNXI_VE_H264_PARAMS H264;
} SUNXI_VE_SLICE_DESC;

typedef enum {
    SunxiVeSliceOk = 0,
    SunxiVeSliceBadArgument,
    SunxiVeSliceUnsupported,        /* codec, chroma format, slice type, size */
    SunxiVeSliceAddressAbove4G,
    SunxiVeSliceBadAlignment,
    SunxiVeSliceBadValue,           /* a syntax element out of its range */
    SunxiVeSliceBadFrame            /* current or referenced frame slot empty or out of range */
} SUNXI_VE_SLICE_CHECK;

typedef struct {
    uint32_t PicInfoBytes;
    uint32_t NeighborBytes;         /* to be 16 KiB aligned */
    uint32_t DeblockBytes;
    uint32_t IntraPredBytes;
    uint32_t MvColFieldBytes;       /* of one field; a frame slot has two */
} SUNXI_VE_H264_BUFFER_SIZES;

/*
 * 0 if the engine does not answer. New parts (the A733): the decoder and
 * encoder IP versions, (dec << 32) | enc; old parts: the chip id.
 */
uint64_t SunxiVeHwReadVersion(const SUNXI_VE_HW_IO *io);

/*
 * Resets the decoder and leaves it set up for H.264 at the given picture
 * width (0 if not known yet). Clocks, reset line and power are the
 * caller's.
 */
void SunxiVeHwReset(const SUNXI_VE_HW_IO *io, uint32_t quirks, uint32_t picWidth);

/* The same, leaving the given engine selected (VE_MODE[3:0]: SUNXI_VE_MODE_ENGINE_H264 / _HEVC / _MPEG). */
void SunxiVeHwResetEngine(const SUNXI_VE_HW_IO *io, uint32_t quirks, uint32_t picWidth, uint32_t engine);

/* Work memory the engine needs for a stream of this size. */
void SunxiVeHwH264BufferSizes(
    uint32_t picWidthInMbs, uint32_t picHeightInMapUnits, bool frameMbsOnly, bool direct8x8Inference,
    SUNXI_VE_H264_BUFFER_SIZES *out);

/* Everything SunxiVeHwStartSlice relies on. Run it on a private copy of what user mode sent. */
SUNXI_VE_SLICE_CHECK SunxiVeHwCheckSlice(const SUNXI_VE_SLICE_DESC *desc);

/* Changes whenever SUNXI_VE_SLICE_DESC or SUNXI_VE_SLICE_EXTENTS does. */
#define SUNXI_VE_SLICE_DESC_ABI 2u          /* 2: Pitch */

/* The pitch a slice is decoded at (desc->Pitch, or PicWidthInMbs * 16 for 0); 0 if Pitch is not allowed. */
uint32_t SunxiVeHwSlicePitch(const SUNXI_VE_SLICE_DESC *desc);

/*
 * How many bytes of the caller's memory follow each address of a
 * SUNXI_VE_SLICE_DESC (the frame slots in the order of H264.Frames; an
 * empty slot is not looked at).
 */
typedef struct {
    uint64_t Bitstream;
    uint64_t PicInfo;
    uint64_t Neighbor;
    uint64_t Deblock;
    uint64_t IntraPred;
    struct {
        uint64_t Luma;
        uint64_t Chroma;
        uint64_t MvCol;
    } Frames[SUNXI_VE_H264_MAX_FRAMES];
} SUNXI_VE_SLICE_EXTENTS;

/*
 * The IOMMU, where the engine translates at all, has one page table for
 * every master (and maps DRAM at itself), so it confines nothing: what the
 * engine reads and writes for this slice must lie inside the caller's
 * buffers, counted in the address space of the slice. true if it does, for a slice
 * that passed SunxiVeHwCheckSlice. The frames: 4:2:0 in two planes, rows
 * of PicWidthInMbs * 16 bytes, all the macroblock rows of the frame.
 */
bool SunxiVeHwSliceFits(const SUNXI_VE_SLICE_DESC *desc, const SUNXI_VE_SLICE_EXTENTS *ext);

/*
 * Programs one checked slice and starts it; the engine then raises its
 * interrupt. false: the engine's bit reader did not come back (nothing was
 * started; reset it).
 */
bool SunxiVeHwStartSlice(const SUNXI_VE_HW_IO *io, uint32_t quirks, const SUNXI_VE_SLICE_DESC *desc);

/*
 * In the interrupt: SUNXI_VE_H264_STAT_* of what happened (0 = not ours),
 * acknowledged, with the engine's interrupts switched off until the next
 * slice.
 */
uint32_t SunxiVeHwAckIrq(const SUNXI_VE_HW_IO *io);

/* Macroblocks the engine has decoded of the current picture. */
uint32_t SunxiVeHwDecodedMbs(const SUNXI_VE_HW_IO *io);

/* ======================================================================== */
/* HEVC (ve_hw_hevc.c)                                                      */
/* ======================================================================== */

/*
 * Register map of the H.265 block. "regs:N" = line N of Cedrus'
 * cedrus_regs.h at 09a36f3815fa (out/codec-refs/linux-cedrus), the source
 * of every value here; "h265:N" = line N of cedrus_h265.c, where the
 * sequence comes from. The A733's vendor register map puts the H.265
 * group at +0x500 as well (libVE.so mVeRegisterGroupMap3, docs §9.1).
 */
#define SUNXI_VE_MODE_ENGINE_HEVC         0x00000004u   /* regs:45 */

#define SUNXI_VE_HEVC_NAL_HDR             0x0500u       /* regs:258; [8:6] temporal id + 1, [5:0] type (regs:260-263) */
#define SUNXI_VE_HEVC_SPS                 0x0504u       /* regs:268, fields regs:270-293 */
#define SUNXI_VE_HEVC_PIC_SIZE            0x0508u       /* regs:295; [13:0] width, [29:16] height (regs:297-298) */
#define SUNXI_VE_HEVC_PCM_CTRL            0x050Cu       /* regs:300, fields regs:302-312 */
#define SUNXI_VE_HEVC_PPS_CTRL0           0x0510u       /* regs:314, fields regs:316-328 */
#define SUNXI_VE_HEVC_PPS_CTRL1           0x0514u       /* regs:330, fields regs:332-341 */
#define SUNXI_VE_HEVC_SCALING_LIST_CTRL0  0x0518u       /* regs:343 */
#define SUNXI_VE_HEVC_SLICE_HDR0          0x0520u       /* regs:350, fields regs:352-374 */
#define SUNXI_VE_HEVC_SLICE_HDR1          0x0524u       /* regs:376, fields regs:378-391 */
#define SUNXI_VE_HEVC_SLICE_HDR2          0x0528u       /* regs:393, fields regs:395-400 */
#define SUNXI_VE_HEVC_CTB_ADDR            0x052Cu       /* regs:402; [25:16] y, [9:0] x (regs:404-405) */
#define SUNXI_VE_HEVC_CTRL                0x0530u       /* regs:407 */
#define SUNXI_VE_HEVC_TRIGGER             0x0534u       /* regs:424 */
#define SUNXI_VE_HEVC_STATUS              0x0538u       /* regs:439 */
#define SUNXI_VE_HEVC_CTB_NUM             0x053Cu       /* regs:467: CTBs decoded of the picture */
#define SUNXI_VE_HEVC_BITS_ADDR           0x0540u       /* regs:469; base >> 8 in [27:0] (regs:474) */
#define SUNXI_VE_HEVC_BITS_OFFSET         0x0544u       /* regs:476, in bits from the base */
#define SUNXI_VE_HEVC_BITS_LEN            0x0548u       /* regs:477, in bits from the offset */
#define SUNXI_VE_HEVC_BITS_END_ADDR       0x054Cu       /* regs:479; address >> 8 (regs:481) */
#define SUNXI_VE_HEVC_SDRT_CTRL           0x0550u       /* regs:483 */
#define SUNXI_VE_HEVC_SDRT_LUMA           0x0554u       /* regs:484 */
#define SUNXI_VE_HEVC_SDRT_CHROMA         0x0558u       /* regs:485 */
#define SUNXI_VE_HEVC_OUTPUT_FRAME_IDX    0x055Cu       /* regs:487 */
#define SUNXI_VE_HEVC_NEIGHBOR_ADDR       0x0560u       /* regs:489; address >> 8 (regs:491) */
#define SUNXI_VE_HEVC_ENTRY_POINT_ADDR    0x0564u       /* regs:493; address >> 8 (h265:738) */
#define SUNXI_VE_HEVC_TILE_START_CTB      0x0568u       /* regs:494; (y << 16) | x (h265:389) */
#define SUNXI_VE_HEVC_TILE_END_CTB        0x056Cu       /* regs:495; (y << 16) | x, inclusive (h265:390-392) */
#define SUNXI_VE_HEVC_SCALING_DC0         0x0578u       /* regs:496 */
#define SUNXI_VE_HEVC_SCALING_DC1         0x057Cu       /* regs:497 */
#define SUNXI_VE_HEVC_LOW_ADDR            0x0580u       /* regs:499 (libvdpau-sunxi h265.c:834 writes 0) */
#define SUNXI_VE_HEVC_OFFSET_FIRST_OUT    0x0584u       /* regs:501: 10-bit only */
#define SUNXI_VE_HEVC_10BIT_CONFIGURE     0x058Cu       /* regs:515: 10-bit only */
#define SUNXI_VE_HEVC_SRAM_OFFSET         0x05E0u       /* regs:526 */
#define SUNXI_VE_HEVC_SRAM_DATA           0x05E4u       /* regs:538; the offset advances by 4 with every write */

/* SPS (regs:270-293) */
#define SUNXI_VE_HEVC_SPS_STRONG_INTRA_SMOOTHING  (1u << 26)
#define SUNXI_VE_HEVC_SPS_TEMPORAL_MVP            (1u << 25)
#define SUNXI_VE_HEVC_SPS_SAO                     (1u << 24)
#define SUNXI_VE_HEVC_SPS_AMP                     (1u << 23)
/* [22:20] max_transform_hierarchy_depth_intra, [19:17] _inter, [16:15] log2_diff_max_min_transform_block_size,
 * [14:13] log2_min_transform_block_size_minus2, [12:11] log2_diff_max_min_luma_coding_block_size,
 * [10:9] log2_min_luma_coding_block_size_minus3, [8:6] bit_depth_chroma_minus8, [5:3] bit_depth_luma_minus8,
 * [1:0] chroma_format_idc */

/* PCM_CTRL (regs:302-312): [15] pcm_enabled, [14] pcm_loop_filter_disabled, [11:10] log2_diff_max_min_pcm,
 * [9:8] log2_min_pcm_minus3, [7:4] pcm_bit_depth_chroma_minus1, [3:0] pcm_bit_depth_luma_minus1 */
#define SUNXI_VE_HEVC_PCM_ENABLED                 (1u << 15)
#define SUNXI_VE_HEVC_PCM_LOOP_FILTER_DISABLED    (1u << 14)

/* PPS_CTRL0 (regs:316-328): [29:24] pps_cr_qp_offset, [21:16] pps_cb_qp_offset, [14:8] init_qp_minus26,
 * [5:4] diff_cu_qp_delta_depth */
#define SUNXI_VE_HEVC_PPS0_CU_QP_DELTA            (1u << 3)
#define SUNXI_VE_HEVC_PPS0_TRANSFORM_SKIP         (1u << 2)
#define SUNXI_VE_HEVC_PPS0_CONSTRAINED_INTRA      (1u << 1)
#define SUNXI_VE_HEVC_PPS0_SIGN_DATA_HIDING       (1u << 0)

/* PPS_CTRL1 (regs:332-341): [10:8] log2_parallel_merge_level_minus2 */
#define SUNXI_VE_HEVC_PPS1_LF_ACROSS_SLICES       (1u << 6)
#define SUNXI_VE_HEVC_PPS1_LF_ACROSS_TILES        (1u << 5)
#define SUNXI_VE_HEVC_PPS1_ENTROPY_SYNC           (1u << 4)
#define SUNXI_VE_HEVC_PPS1_TILES                  (1u << 3)
#define SUNXI_VE_HEVC_PPS1_TRANSQUANT_BYPASS      (1u << 2)
#define SUNXI_VE_HEVC_PPS1_WEIGHTED_BIPRED        (1u << 1)
#define SUNXI_VE_HEVC_PPS1_WEIGHTED_PRED          (1u << 0)

/* SCALING_LIST_CTRL0 (regs:345-348) */
#define SUNXI_VE_HEVC_SCALING_FROM_SRAM           (1u << 31)    /* the lists written at SUNXI_VE_HEVC_SRAM_SCALING */
#define SUNXI_VE_HEVC_SCALING_FLAT                (1u << 30)    /* Cedrus' "DEFAULT", written when scaling_list_enabled_flag is 0 (h265:754) */

/* SLICE_HDR0 (regs:352-374): [29:28] picture structure (0 = frame), [26:24] five_minus_max_num_merge_cand,
 * [23:20] num_ref_idx_l1_active_minus1, [19:16] _l0_, [15:12] collocated_ref_idx, [5:4] colour_plane_id,
 * [3:2] slice_type (0 B, 1 P, 2 I) */
#define SUNXI_VE_HEVC_SLICE0_COLLOCATED_FROM_L0   (1u << 11)
#define SUNXI_VE_HEVC_SLICE0_CABAC_INIT           (1u << 10)
#define SUNXI_VE_HEVC_SLICE0_MVD_L1_ZERO          (1u << 9)
#define SUNXI_VE_HEVC_SLICE0_SAO_CHROMA           (1u << 8)
#define SUNXI_VE_HEVC_SLICE0_SAO_LUMA             (1u << 7)
#define SUNXI_VE_HEVC_SLICE0_TEMPORAL_MVP         (1u << 6)
#define SUNXI_VE_HEVC_SLICE0_DEPENDENT            (1u << 1)
#define SUNXI_VE_HEVC_SLICE0_FIRST_IN_PIC         (1u << 0)

/* SLICE_HDR1 (regs:378-391): [31:28] slice_tc_offset_div2, [27:24] slice_beta_offset_div2,
 * [20:16] slice_cr_qp_offset, [12:8] slice_cb_qp_offset, [6:0] slice_qp_delta */
#define SUNXI_VE_HEVC_SLICE1_DEBLOCKING_DISABLED  (1u << 23)
#define SUNXI_VE_HEVC_SLICE1_LF_ACROSS_SLICES     (1u << 22)
/*
 * Cedrus calls bit 21 NOT_LOW_DELAY (regs:380) but sets it when no
 * reference follows the current picture in output order (h265:725-726
 * with cedrus_h265_is_low_delay, h265:333-353, which answers 1 for a
 * later reference); libvdpau-sunxi sets it for NumPocStCurrAfter == 0
 * (h265.c:809). So it is the spec's NoBackwardPredFlag (8.5.3.2.2).
 */
#define SUNXI_VE_HEVC_SLICE1_NO_BACKWARD_PRED     (1u << 21)

/* SLICE_HDR2 (regs:395-400): [21:8] num_entry_point_offsets, [6:4] ChromaLog2WeightDenom, [2:0] luma_log2_weight_denom */

/* CTRL (regs:409-422): Cedrus writes the three interrupt enables and nothing else (h265:829). */
#define SUNXI_VE_HEVC_CTRL_IRQ_MASK               0x00000007u   /* finish, error, data request */
/* Vendor HEVC_FUNC_CTRL (libawh265.so DWARF): bit 9 write_sc_rt_pic, the secondary (scale/rotate) output on. */
#define SUNXI_VE_HEVC_CTRL_SECONDARY_OUT          (1u << 9)
/* 10BIT_CONFIGURE (regs:505-515, vendor DWARF): [10:0] 2-bit stride of the first output, [21:11] of the
 * second, [22] 2-bit output of the second, [24:23] second output format (0 8+2, 1 P010, 2 10-bit 4x4 tiled). */
#define SUNXI_VE_HEVC_10BIT_FIRST_STRIDE(s)       ((s) & 0x7FFu)
#define SUNXI_VE_HEVC_10BIT_SECOND_P010           (1u << 23)

/* TRIGGER (regs:426-437) */
#define SUNXI_VE_HEVC_TRIG_FLUSH_BITS             3u            /* | count << 8 (6 bits), at most 32 at a time (h265:240-256) */
#define SUNXI_VE_HEVC_TRIG_SHOW_BITS              1u            /* | count << 8: the next bits into BITS_READ, not consumed */
#define SUNXI_VE_HEVC_BITS_READ                   0x05DCu       /* cedrus VE_DEC_H265_BITS_READ */
#define SUNXI_VE_HEVC_TRIG_INIT_SWDEC             7u
#define SUNXI_VE_HEVC_TRIG_DEC_SLICE              8u

/* STATUS (regs:441-465): the low three bits mean what SUNXI_VE_H264_STAT_* mean. */
#define SUNXI_VE_HEVC_STAT_SUCCESS                (1u << 0)
#define SUNXI_VE_HEVC_STAT_ERROR                  (1u << 1)
#define SUNXI_VE_HEVC_STAT_DATA_REQ               (1u << 2)
#define SUNXI_VE_HEVC_STAT_INT_MASK               0x00000007u   /* VE_DEC_H265_STATUS_CHECK_MASK */
#define SUNXI_VE_HEVC_STAT_VLD_BUSY               (1u << 8)

/* BITS_ADDR flags (regs:471-473) */
#define SUNXI_VE_HEVC_BITS_FIRST                  (1u << 30)
#define SUNXI_VE_HEVC_BITS_LAST                   (1u << 29)
#define SUNXI_VE_HEVC_BITS_VALID                  (1u << 28)

/* Table memory, byte offsets (regs:528-536); addresses in it are >> 8 (regs:540). */
#define SUNXI_VE_HEVC_SRAM_WEIGHT_LUMA_L0         0x000u    /* two references a word: delta weight, offset, ... */
#define SUNXI_VE_HEVC_SRAM_WEIGHT_CHROMA_L0       0x020u    /* one reference a word: Cb weight, offset, Cr weight, offset */
#define SUNXI_VE_HEVC_SRAM_WEIGHT_LUMA_L1         0x060u
#define SUNXI_VE_HEVC_SRAM_WEIGHT_CHROMA_L1       0x080u
#define SUNXI_VE_HEVC_SRAM_FRAMES                 0x400u    /* 0x20 a frame: POC top, bottom, MV top, bottom, luma, chroma (h265:30-37) */
#define SUNXI_VE_HEVC_SRAM_FRAME_BYTES            0x020u
#define SUNXI_VE_HEVC_SRAM_SCALING                0x800u    /* 8x8 x6, 32x32 x2, 16x16 x6, 4x4 x6, column by column (h265:270-331) */
#define SUNXI_VE_HEVC_SRAM_REF_LIST0              0xC00u    /* four entries a word, the first in the low byte (h265:172-200) */
#define SUNXI_VE_HEVC_SRAM_REF_LIST1              0xC10u
#define SUNXI_VE_HEVC_REF_LONG_TERM               0x80u     /* regs:541 */

/*
 * Frame slots. A slice names its references by slot (RefPicList); slots
 * 0..15 are references, slot SUNXI_VE_HEVC_CUR_FRAME the picture being
 * decoded, as in Cedrus (h265:768-777, which puts the output at index
 * V4L2_HEVC_DPB_ENTRIES_NUM_MAX = 16). Nothing persists in the engine
 * between slices: the slots are written again for every slice.
 */
#define SUNXI_VE_HEVC_MAX_REFS            16u
#define SUNXI_VE_HEVC_MAX_FRAMES          17u
#define SUNXI_VE_HEVC_CUR_FRAME           16u
#define SUNXI_VE_HEVC_ADDR_ALIGN          256u      /* every address the engine takes as >> 8 */
#define SUNXI_VE_HEVC_MAX_WIDTH           8192u     /* TRM 14.2: 8192 x 4352 */
#define SUNXI_VE_HEVC_MAX_HEIGHT          4352u
/* Entry points the engine is given at most (its own field has 14 bits; the table memory is the caller's). */
#define SUNXI_VE_HEVC_MAX_ENTRY_POINTS    1024u
#define SUNXI_VE_HEVC_ENTRY_WPP_BYTES     4u        /* entropy_coding_sync: the offset (h265:395-396) */
#define SUNXI_VE_HEVC_ENTRY_TILE_BYTES    16u       /* tiles: offset, 0, tile start, tile end (h265:397-412) */

#define SUNXI_VE_HEVC_SLICE_B             0u
#define SUNXI_VE_HEVC_SLICE_P             1u
#define SUNXI_VE_HEVC_SLICE_I             2u

typedef struct {
    uint64_t LumaPhys;          /* 0 = empty slot; SUNXI_VE_HEVC_ADDR_ALIGN aligned */
    uint64_t ChromaPhys;        /* interleaved CbCr (NV12), aligned likewise */
    uint64_t MvColPhys;         /* the picture's co-located motion data, aligned likewise */
    int32_t  PicOrderCnt;       /* PicOrderCntVal */
    uint8_t  LongTerm;          /* a long-term reference of this picture */
    uint8_t  Reserved[3];
} SUNXI_VE_HEVC_FRAME;

/* One entry of pred_weight_table(): delta_*_weight (0 if its flag is 0) and the offset. */
typedef struct {
    int8_t DeltaWeight;
    int8_t Offset;              /* luma_offset; for chroma the derived ChromaOffset (7-56), -128..127 */
} SUNXI_VE_HEVC_WEIGHT;

/*
 * One slice segment, with what the engine wants from the SPS, the PPS and
 * the slice segment header. Names are those of the H.265 syntax elements;
 * a count is the real count, not "minus 1". Main profile: 8-bit 4:2:0.
 */
typedef struct {
    /* sequence parameter set */
    uint16_t PicWidth;                          /* pic_width_in_luma_samples */
    uint16_t PicHeight;
    uint8_t  ChromaFormatIdc;                   /* 1 */
    uint8_t  BitDepthLumaMinus8;                /* 0 */
    uint8_t  BitDepthChromaMinus8;              /* 0 */
    uint8_t  Log2MinCbSizeMinus3;
    uint8_t  Log2DiffMaxMinCbSize;
    uint8_t  Log2MinTbSizeMinus2;
    uint8_t  Log2DiffMaxMinTbSize;
    uint8_t  MaxTransformHierarchyDepthInter;
    uint8_t  MaxTransformHierarchyDepthIntra;
    uint8_t  AmpEnabled;
    uint8_t  SaoEnabled;
    uint8_t  PcmEnabled;
    uint8_t  PcmBitDepthLumaMinus1;
    uint8_t  PcmBitDepthChromaMinus1;
    uint8_t  Log2MinPcmCbSizeMinus3;
    uint8_t  Log2DiffMaxMinPcmCbSize;
    uint8_t  PcmLoopFilterDisabled;
    uint8_t  StrongIntraSmoothing;
    uint8_t  SpsTemporalMvp;
    uint8_t  ScalingListEnabled;                /* the lists below are used (SRAM) */

    /* picture parameter set */
    uint8_t  SignDataHiding;
    uint8_t  ConstrainedIntraPred;
    uint8_t  TransformSkip;
    uint8_t  CuQpDeltaEnabled;
    uint8_t  DiffCuQpDeltaDepth;
    int8_t   InitQpMinus26;
    int8_t   PpsCbQpOffset;
    int8_t   PpsCrQpOffset;
    uint8_t  WeightedPred;
    uint8_t  WeightedBipred;
    uint8_t  TransquantBypass;
    uint8_t  TilesEnabled;
    uint8_t  EntropyCodingSync;
    uint8_t  LoopFilterAcrossTiles;
    uint8_t  PpsLoopFilterAcrossSlices;
    uint8_t  Log2ParallelMergeLevelMinus2;

    /* slice segment header */
    uint8_t  NalUnitType;
    uint8_t  NuhTemporalIdPlus1;
    uint8_t  FirstSliceSegmentInPic;
    uint8_t  DependentSliceSegment;
    uint8_t  SliceType;                         /* SUNXI_VE_HEVC_SLICE_* */
    uint8_t  SliceSaoLuma;
    uint8_t  SliceSaoChroma;
    uint8_t  SliceTemporalMvp;
    uint8_t  NumRefIdxL0Active;                 /* 0 for I, else 1..16 */
    uint8_t  NumRefIdxL1Active;                 /* 0 unless B */
    uint8_t  MvdL1Zero;
    uint8_t  CabacInit;
    uint8_t  CollocatedFromL0;
    uint8_t  CollocatedRefIdx;
    uint8_t  FiveMinusMaxNumMergeCand;
    int8_t   SliceQpDelta;
    int8_t   SliceCbQpOffset;
    int8_t   SliceCrQpOffset;
    uint8_t  SliceDeblockingFilterDisabled;
    int8_t   SliceBetaOffsetDiv2;
    int8_t   SliceTcOffsetDiv2;
    uint8_t  SliceLoopFilterAcrossSlices;
    uint8_t  LumaLog2WeightDenom;
    uint8_t  ChromaLog2WeightDenom;             /* luma + delta_chroma_log2_weight_denom */
    uint8_t  Reserved0;
    uint32_t SliceSegmentAddress;               /* in CTBs, raster order */

    /*
     * Tiles / wavefronts (TilesEnabled or EntropyCodingSync): the tile
     * that holds the first CTB of the slice segment, in CTBs, inclusive
     * (with tiles off: the whole picture); NumEntryPoints entries at
     * EntryPointsPhys, SUNXI_VE_HEVC_ENTRY_WPP_BYTES or _TILE_BYTES each.
     */
    uint16_t TileStartX, TileStartY, TileEndX, TileEndY;
    uint16_t NumEntryPoints;
    uint16_t Reserved1;

    /* pred_weight_table() of the slice, [list][reference] ([..][..][0] Cb, [1] Cr) */
    SUNXI_VE_HEVC_WEIGHT LumaWeight[2][SUNXI_VE_HEVC_MAX_REFS];
    SUNXI_VE_HEVC_WEIGHT ChromaWeight[2][SUNXI_VE_HEVC_MAX_REFS][2];

    /* RefPicList0/1 as frame slots 0..15 */
    uint8_t  RefPicList[2][SUNXI_VE_HEVC_MAX_REFS];

    /* ScalingFactor lists in raster order (ScalingListEnabled); 32x32: matrixId 0 and 3 */
    uint8_t  Scaling4x4[6][16];
    uint8_t  Scaling8x8[6][64];
    uint8_t  Scaling16x16[6][64];
    uint8_t  Scaling32x32[2][64];
    uint8_t  ScalingDc16x16[6];
    uint8_t  ScalingDc32x32[2];

    SUNXI_VE_HEVC_FRAME Frames[SUNXI_VE_HEVC_MAX_FRAMES];
} SUNXI_VE_HEVC_PARAMS;

/*
 * A slice segment and the memory it uses: addresses as for H.264 (what
 * the engine emits, physical or IOVAs), kept in place until it is done.
 */
typedef struct {
    /*
     * The NAL unit from its two header bytes on (no start code), with its
     * emulation prevention bytes, on a 256-byte boundary (the engine takes the
     * address >> 8 and would read the bytes before it). SliceDataBitOffset: bits
     * from the NAL header to slice_segment_data(), after byte_alignment(),
     * counted without emulation prevention bytes (the engine drops them as
     * it reads): a multiple of 8.
     */
    uint64_t BitstreamPhys;
    uint32_t BitstreamBytes;
    uint32_t SliceDataBitOffset;
    uint64_t NeighborPhys;              /* aligned; SUNXI_VE_HEVC_BUFFER_SIZES.NeighborBytes */
    uint64_t EntryPointsPhys;           /* aligned; 0 when NumEntryPoints is 0 */
    uint32_t Pitch;                     /* bytes per row of luma and of chroma, every frame: a multiple of 16 */
    /*
     * 10-bit (BitDepth*Minus8 2): every frame holds 8-bit NV12 followed by the
     * low two bits of each sample, TwoBitStride bytes a row, luma rows then
     * chroma rows (Cedrus cedrus_h265.c:816-826); TwoBitOffset: bytes from
     * the frame's LumaPhys to that plane, the same for every frame, a multiple
     * of 256. Both 0 for 8-bit. SUNXI_VE_HEVC_TWOBIT_STRIDE gives the stride.
     */
    uint32_t TwoBitOffset;
    uint32_t TwoBitStride;
    /*
     * The secondary (scale / rotate) output, written besides the frame:
     * SUNXI_VE_HEVC_SECONDARY_NONE, or _P010 (10-bit only, 16-bit samples,
     * the value in the high ten bits; 10BIT_CONFIGURE second_out_format 1).
     * Same size as the picture, no rotation. Addresses on 256-byte boundaries.
     */
    uint64_t SecondaryLumaPhys;
    uint64_t SecondaryChromaPhys;
    uint32_t SecondaryPitch;            /* bytes a row of luma and of chroma, a multiple of 16 */
    uint32_t SecondaryFormat;
    SUNXI_VE_HEVC_PARAMS Hevc;
} SUNXI_VE_HEVC_SLICE_DESC;

#define SUNXI_VE_HEVC_SECONDARY_NONE      0u
#define SUNXI_VE_HEVC_SECONDARY_P010      1u
/* Bytes a row of the 2-bit plane (cedrus_h265.c:44-54, 817). */
#define SUNXI_VE_HEVC_TWOBIT_STRIDE(width) ((((width) / 4u) + 31u) & ~31u)

/* Changes whenever SUNXI_VE_HEVC_SLICE_DESC or SUNXI_VE_HEVC_SLICE_EXTENTS does. 'H' 'V' 2. */
#define SUNXI_VE_HEVC_SLICE_DESC_ABI 0x48560002u

typedef struct {
    uint64_t Bitstream;
    uint64_t Neighbor;
    uint64_t EntryPoints;
    struct {
        uint64_t Luma;
        uint64_t Chroma;
        uint64_t MvCol;
    } Frames[SUNXI_VE_HEVC_MAX_FRAMES];
    uint64_t SecondaryLuma;             /* 0 when SecondaryFormat is NONE */
    uint64_t SecondaryChroma;
} SUNXI_VE_HEVC_SLICE_EXTENTS;

typedef struct {
    uint32_t NeighborBytes;
    uint32_t MvColBytes;                /* of one picture */
    uint32_t LumaRows;                  /* rows of luma the engine may write: PicHeight rounded up to 16 */
    uint32_t CtbSize;
} SUNXI_VE_HEVC_BUFFER_SIZES;

/* The bit reader fetches ahead of the bits it was told to use (as for H.264). */
#define SUNXI_VE_HEVC_BITSTREAM_TAIL      64u

/* Work memory for a stream of this size (log2CtbSize = 4..6). */
void SunxiVeHwHevcBufferSizes(uint32_t picWidth, uint32_t picHeight, uint32_t log2CtbSize,
                              SUNXI_VE_HEVC_BUFFER_SIZES *out);

/* Everything SunxiVeHwHevcStartSlice relies on; on a private copy of what user mode sent. */
SUNXI_VE_SLICE_CHECK SunxiVeHwHevcCheckSlice(const SUNXI_VE_HEVC_SLICE_DESC *desc);

/*
 * What the engine reads and writes for a checked slice lies inside the
 * caller's buffers (SunxiVeHwSliceFits for HEVC): the bitstream up to the
 * end of the 256-byte block the engine is told ends it, plus read-ahead;
 * NumEntryPoints entries; every filled slot's planes (rows of Pitch bytes,
 * LumaRows of luma and half as many of chroma) and its motion data.
 */
bool SunxiVeHwHevcSliceFits(const SUNXI_VE_HEVC_SLICE_DESC *desc, const SUNXI_VE_HEVC_SLICE_EXTENTS *ext);

/* Programs one checked slice segment and starts it. false: the bit reader did not come back (reset). */
bool SunxiVeHwHevcStartSlice(const SUNXI_VE_HW_IO *io, uint32_t quirks, const SUNXI_VE_HEVC_SLICE_DESC *desc);

/* In the interrupt while an HEVC slice runs: SUNXI_VE_HEVC_STAT_* (0 = not ours), acknowledged, interrupts off. */
uint32_t SunxiVeHwHevcAckIrq(const SUNXI_VE_HW_IO *io);

/* CTBs the engine has decoded of the current picture. */
uint32_t SunxiVeHwHevcDecodedCtbs(const SUNXI_VE_HW_IO *io);

/* After a failed or timed-out HEVC slice, before SunxiVeHwReset: the H.265 block's interrupts off and cleared. */
void SunxiVeHwHevcQuiesce(const SUNXI_VE_HW_IO *io);

/* ======================================================================== */
/* MPEG-1 / MPEG-2 (ve_hw_mpeg12.c)                                         */
/* ======================================================================== */

/*
 * The MPEG engine at +0x100 (VE_MODE 0). "regs:N" = line N of Cedrus'
 * cedrus_regs.h, "mpeg2:N" = cedrus_mpeg2.c (both 09a36f3815fa); "hal:N" =
 * Allwinner's own LGPL-2.1 HAL, sunxi-cedarx/SOURCE/plugin/vdecoder/mpeg2/
 * mpeg2Hal.c of out/codec-refs/aw-media-codec (a912bbe), for field pictures
 * and MPEG-1; "vdpau:N" = libvdpau-sunxi mpeg12.c (ebdf7844efbb). Register
 * facts only. The engine decodes a whole picture (all its slices, from the
 * first slice start code on) in one run: the hardware VLD finds the slice
 * start codes itself (mpeg2:180-190).
 */
#define SUNXI_VE_MODE_ENGINE_MPEG         0x00000000u   /* regs:47 */

#define SUNXI_VE_MPEG_PIC_HDR             0x0100u   /* regs:93, fields regs:95-119 */
#define SUNXI_VE_MPEG_CODED_SIZE          0x0108u   /* regs:121: [15:8] width, [7:0] height, in macroblocks (regs:123-126) */
#define SUNXI_VE_MPEG_BOUND_SIZE          0x010Cu   /* regs:128: [27:16] width, [11:0] height, in pixels (regs:130-131) */
#define SUNXI_VE_MPEG_MB_ADDR             0x0110u   /* regs:133 */
#define SUNXI_VE_MPEG_CTRL                0x0114u   /* regs:138 */
#define SUNXI_VE_MPEG_TRIGGER             0x0118u   /* regs:154 */
#define SUNXI_VE_MPEG_STATUS              0x011Cu   /* regs:191 */
#define SUNXI_VE_MPEG_VLD_ADDR            0x0128u   /* regs:222: as the H.264 VLD_ADDR (regs:224-233) */
#define SUNXI_VE_MPEG_VLD_OFFSET          0x012Cu   /* regs:235, bits */
#define SUNXI_VE_MPEG_VLD_LEN             0x0130u   /* regs:236, bits */
#define SUNXI_VE_MPEG_VLD_END             0x0134u   /* regs:237, a byte address */

/* MPEG-1/2, MPEG-4 and JPEG share VLD_ADDR. Bits 3:0 hold address
 * bits 31:28 (cedrus_regs.h:227-233). Only MPEG-4 auxiliary buffers
 * have the separate 31-bit limit. Callers validate alignment and range. */
static inline uint32_t SunxiVeHwMpegVldAddr(uint32_t base)
{
    return (base & 0x0FFFFFF0u) | (base >> 28) | SUNXI_VE_H264_VLD_ADDR_FIRST |
           SUNXI_VE_H264_VLD_ADDR_LAST | SUNXI_VE_H264_VLD_ADDR_VALID;
}

#define SUNXI_VE_MPEG_REC_LUMA            0x0148u   /* regs:239 */
#define SUNXI_VE_MPEG_REC_CHROMA          0x014Cu   /* regs:240 */
#define SUNXI_VE_MPEG_FWD_LUMA            0x0150u   /* regs:241 */
#define SUNXI_VE_MPEG_FWD_CHROMA          0x0154u   /* regs:242 */
#define SUNXI_VE_MPEG_BWD_LUMA            0x0158u   /* regs:243 */
#define SUNXI_VE_MPEG_BWD_CHROMA          0x015Cu   /* regs:244 */
#define SUNXI_VE_MPEG_IQ_INPUT            0x0180u   /* regs:246: [14] intra, [13:8] index (zigzag position), [7:0] weight */
#define SUNXI_VE_MPEG_ERROR               0x01C4u   /* regs:253 */
#define SUNXI_VE_MPEG_CRT_MB              0x01C8u   /* regs:254: macroblocks decoded */

/* PIC_HDR: [30:28] picture_coding_type, f_code[s][t] at 24 - 4t - 8s (regs:96-98), [11:10] intra_dc_precision,
 * [9:8] picture_structure, then one bit each (regs:104-119): */
#define SUNXI_VE_MPEG_HDR_TOP_FIELD_FIRST     (1u << 7)
#define SUNXI_VE_MPEG_HDR_FRAME_PRED_DCT      (1u << 6)
#define SUNXI_VE_MPEG_HDR_CONCEALMENT_MV      (1u << 5)
#define SUNXI_VE_MPEG_HDR_Q_SCALE_TYPE        (1u << 4)
#define SUNXI_VE_MPEG_HDR_INTRA_VLC           (1u << 3)
#define SUNXI_VE_MPEG_HDR_ALTERNATE_SCAN      (1u << 2)
#define SUNXI_VE_MPEG_HDR_FULL_PEL_FORWARD    (1u << 1)
#define SUNXI_VE_MPEG_HDR_FULL_PEL_BACKWARD   (1u << 0)

/* CTRL (regs:140-152) */
#define SUNXI_VE_MPEG_CTRL_MC_CACHE           (1u << 31)
#define SUNXI_VE_MPEG_CTRL_MC_NO_WRITEBACK    (1u << 7)
#define SUNXI_VE_MPEG_CTRL_IRQ_MASK           0x00000038u   /* finish [3], error [4], data request [5] */

/* TRIGGER (regs:156-176) */
#define SUNXI_VE_MPEG_TRIG_MB_BOUNDARY        (1u << 31)
#define SUNXI_VE_MPEG_TRIG_MPEG1              (1u << 24)
#define SUNXI_VE_MPEG_TRIG_MPEG2              (2u << 24)
#define SUNXI_VE_MPEG_TRIG_HW_VLD             0x0000000Fu   /* hardware VLD, a whole picture */

/* STATUS (regs:193-219): the low three bits mean what SUNXI_VE_H264_STAT_* mean. */
#define SUNXI_VE_MPEG_STAT_SUCCESS            (1u << 0)
#define SUNXI_VE_MPEG_STAT_ERROR              (1u << 1)
#define SUNXI_VE_MPEG_STAT_DATA_REQ           (1u << 2)
#define SUNXI_VE_MPEG_STAT_INT_MASK           0x00000007u

#define SUNXI_VE_MPEG_IQ_INTRA                (1u << 14)    /* regs:248 */

#define SUNXI_VE_MPEG_PIC_I                   1u
#define SUNXI_VE_MPEG_PIC_P                   2u
#define SUNXI_VE_MPEG_PIC_B                   3u
#define SUNXI_VE_MPEG_TOP_FIELD               1u
#define SUNXI_VE_MPEG_BOTTOM_FIELD            2u
#define SUNXI_VE_MPEG_FRAME                   3u

#define SUNXI_VE_MPEG_CUR                     0u    /* Frames[]: the picture decoded */
#define SUNXI_VE_MPEG_FWD                     1u    /* forward reference; LumaPhys 0 = the current frame (hal:300-367) */
#define SUNXI_VE_MPEG_BWD                     2u    /* backward reference; likewise */
#define SUNXI_VE_MPEG_FRAMES                  3u
#define SUNXI_VE_MPEG_MAX_MBS                 255u  /* CODED_SIZE has 8 bits a dimension */
#define SUNXI_VE_MPEG_ADDR_ALIGN              256u  /* not known to be needed by the engine; the same rule as HEVC */
/* The current frame (also the rotate/scale output, JPEG_OUT_LUMA / CHROMA): the engine drops the low 10 bits
 * there. Measured 2026-12-14: FLV1 320x240, array slice 1 at +115200 (256- but not 1024-aligned) came out
 * 512 bytes low. A frame that is not aligned is refused; the UMD then decodes into its own buffers. */
#define SUNXI_VE_MPEG_OUT_ALIGN               1024u
#define SUNXI_VE_MPEG_BITSTREAM_TAIL          64u

typedef struct {
    uint64_t LumaPhys;
    uint64_t ChromaPhys;        /* interleaved CbCr */
} SUNXI_VE_MPEG12_FRAME;

/*
 * One picture (a frame, or one field of a field-coded frame), 4:2:0.
 * Field pictures write their field of the current frame. The second field
 * of a P frame predicts from the first one through the backward reference,
 * which the caller sets to the current frame (the vendor HAL's reference
 * rotation, hal:138-150, makes the current frame the backward reference of
 * every non-B picture).
 */
typedef struct {
    uint8_t  Mpeg1;                     /* MPEG-1 (ISO 11172-2): frame pictures, no picture coding extension */
    uint8_t  PictureCodingType;         /* SUNXI_VE_MPEG_PIC_* (no MPEG-1 D pictures) */
    uint8_t  PictureStructure;          /* SUNXI_VE_MPEG_TOP_FIELD .. _FRAME */
    uint8_t  SecondField;               /* the second field of its frame */
    uint16_t WidthInMbs;                /* of the frame, 1..255 */
    uint16_t HeightInMbs;               /* of the frame; even for field pictures */
    uint8_t  FCode[2][2];               /* f_code[s][t]; MPEG-1: [0][*] = forward_f_code, [1][*] = backward_f_code */
    uint8_t  IntraDcPrecision;
    uint8_t  TopFieldFirst;             /* of the frame (field pictures: derived here from structure and SecondField) */
    uint8_t  FramePredFrameDct;
    uint8_t  ConcealmentMotionVectors;
    uint8_t  QScaleType;
    uint8_t  IntraVlcFormat;
    uint8_t  AlternateScan;
    uint8_t  FullPelForward;            /* MPEG-1 */
    uint8_t  FullPelBackward;
    uint8_t  Reserved[3];
    uint8_t  IntraMatrix[64];           /* in zigzag scan order, as coded */
    uint8_t  NonIntraMatrix[64];
    SUNXI_VE_MPEG12_FRAME Frames[SUNXI_VE_MPEG_FRAMES];
} SUNXI_VE_MPEG12_PARAMS;

typedef struct {
    /* The picture's slices with their start codes, from the first one on; 16-byte aligned. */
    uint64_t BitstreamPhys;
    uint32_t BitstreamBytes;
    uint32_t Pitch;                     /* bytes per row of luma and of chroma: a multiple of 16 */
    SUNXI_VE_MPEG12_PARAMS Mpeg;
} SUNXI_VE_MPEG12_DESC;

/* 'M' 'P' 1 */
#define SUNXI_VE_MPEG12_DESC_ABI 0x4D500001u

typedef struct {
    uint64_t Bitstream;
    struct {
        uint64_t Luma;
        uint64_t Chroma;
    } Frames[SUNXI_VE_MPEG_FRAMES];
} SUNXI_VE_MPEG12_EXTENTS;

SUNXI_VE_SLICE_CHECK SunxiVeHwMpeg12CheckPicture(const SUNXI_VE_MPEG12_DESC *desc);
/* The bitstream plus read-ahead, every frame named: rows of Pitch bytes, HeightInMbs * 16 of luma, half of chroma. */
bool SunxiVeHwMpeg12PictureFits(const SUNXI_VE_MPEG12_DESC *desc, const SUNXI_VE_MPEG12_EXTENTS *ext);
/* Programs one checked picture and starts it (nothing to wait for before the trigger: always true). */
bool SunxiVeHwMpeg12StartPicture(const SUNXI_VE_HW_IO *io, uint32_t quirks, const SUNXI_VE_MPEG12_DESC *desc);
uint32_t SunxiVeHwMpeg12AckIrq(const SUNXI_VE_HW_IO *io);
uint32_t SunxiVeHwMpeg12DecodedMbs(const SUNXI_VE_HW_IO *io);
void SunxiVeHwMpeg12Quiesce(const SUNXI_VE_HW_IO *io);

/* ======================================================================== */
/* VP8 (ve_hw_vp8.c)                                                        */
/* ======================================================================== */

/*
 * VP8 runs on the H.264 block (VE_MODE 1) with its VP8 bit set. "regs:N" =
 * cedrus_regs.h, "vp8:N" = cedrus_vp8.c (09a36f3815fa). The engine's
 * boolean decoder has to walk the frame header itself before the frame is
 * decoded (Cedrus could not make it skip the header, vp8:682-690), so the
 * register layer reads the header bit by bit through VP8_GET_BITS and has
 * the engine apply the coefficient probability updates (VP8_UPDATE_COEF)
 * to the probability table in memory (vp8:525-592).
 *
 * The probability table (SUNXI_VE_VP8_ENTROPY_BYTES, in a caller buffer):
 * the frame's coefficient probabilities at 0 ([4][8][3] entries of 11 bytes
 * 16 bytes apart, a band 64 bytes), the constant tables of the VP8
 * specification at 0x800 (coefficient update probabilities in the same
 * layout, then key frame mode probabilities, trees, ... in the engine's
 * layout, vp8:834-851), and the frame's mode / MV / skip probabilities at
 * 0x1008..0x1052 (vp8:594-622). The caller (user mode) writes it.
 */
#define SUNXI_VE_H264_CTRL_VP8            (1u << 29)    /* regs:569 */
#define SUNXI_VE_H264_TRIG_VP8_GET_BITS   15u           /* regs:582: | (count - 1) << 16 | probability << 24 */
#define SUNXI_VE_H264_TRIG_VP8_UPDATE_COEF 14u          /* regs:583 */
#define SUNXI_VE_H264_TRIG_VP8_DECODE     10u           /* regs:584 */
#define SUNXI_VE_H264_STAT_VP8_UPPROB_BUSY (1u << 17)   /* regs:594 */
#define SUNXI_VE_H264_ERROR_CASE          0x02B8u       /* regs:614 */

#define SUNXI_VE_VP8_PPS                  0x0214u       /* regs:619, fields regs:620-641 */
#define SUNXI_VE_VP8_QP_DELTA             0x0218u       /* regs:643: [31:27] uv_ac, [26:22] uv_dc, [21:17] y2_ac, [16:12] y2_dc, [11:7] y1_dc, [6:0] base */
#define SUNXI_VE_VP8_PART_SIZE_OFFSET     0x021Cu       /* regs:651: byte offset of the partition sizes */
#define SUNXI_VE_VP8_ENTROPY_ADDR         0x0250u       /* regs:652 */
#define SUNXI_VE_VP8_FIRST_PART_LEN       0x0254u       /* regs:653, bits */
#define SUNXI_VE_VP8_FSIZE                0x0258u       /* regs:655: [15:8] width, [7:0] height in macroblocks */
#define SUNXI_VE_VP8_PICSIZE              0x025Cu       /* regs:661: [27:16] width, [11:0] height in pixels */
#define SUNXI_VE_VP8_REC_LUMA             0x02ACu       /* regs:665 */
#define SUNXI_VE_VP8_FWD_LUMA             0x02B0u       /* regs:666: the last frame */
#define SUNXI_VE_VP8_BWD_LUMA             0x02B4u       /* regs:667: the golden frame */
#define SUNXI_VE_VP8_REC_CHROMA           0x02D0u       /* regs:668 */
#define SUNXI_VE_VP8_FWD_CHROMA           0x02D4u       /* regs:669 */
#define SUNXI_VE_VP8_BWD_CHROMA           0x02D8u       /* regs:670 */
#define SUNXI_VE_VP8_ALT_LUMA             0x02E8u       /* regs:671 */
#define SUNXI_VE_VP8_ALT_CHROMA           0x02ECu       /* regs:672 */
#define SUNXI_VE_VP8_SEGMENT_QUANT        0x02F0u       /* regs:674: one byte a segment, segment 0 low (regs:677-680) */
#define SUNXI_VE_VP8_SEGMENT_LF           0x02F4u       /* regs:675 */
#define SUNXI_VE_VP8_REF_LF_DELTA         0x02F8u       /* regs:682: 7 bits a delta at 0, 8, 16, 24 (regs:685-688) */
#define SUNXI_VE_VP8_MODE_LF_DELTA        0x02FCu       /* regs:683 */

/* PPS (regs:620-641) */
#define SUNXI_VE_VP8_PPS_P_FRAME              (1u << 31)
#define SUNXI_VE_VP8_PPS_LAST_SHARPNESS_SHIFT 28u
#define SUNXI_VE_VP8_PPS_LAST_P_FRAME         (1u << 27)
#define SUNXI_VE_VP8_PPS_ALTREF_SIGN_BIAS     (1u << 26)
#define SUNXI_VE_VP8_PPS_GOLDEN_SIGN_BIAS     (1u << 25)
#define SUNXI_VE_VP8_PPS_RELOAD_PROBS         (1u << 24)
#define SUNXI_VE_VP8_PPS_MB_NO_COEFF_SKIP     (1u << 22)
#define SUNXI_VE_VP8_PPS_PARTITIONS_SHIFT     20u
#define SUNXI_VE_VP8_PPS_LF_DELTA_UPDATE      (1u << 19)
#define SUNXI_VE_VP8_PPS_LF_DELTA_ENABLE      (1u << 18)
#define SUNXI_VE_VP8_PPS_LF_LEVEL_SHIFT       12u
#define SUNXI_VE_VP8_PPS_LF_SIMPLE            (1u << 11)
#define SUNXI_VE_VP8_PPS_SHARPNESS_SHIFT      8u
#define SUNXI_VE_VP8_PPS_LAST_LF_SIMPLE       (1u << 7)
#define SUNXI_VE_VP8_PPS_SEGMENTATION         (1u << 6)
#define SUNXI_VE_VP8_PPS_SEGMENT_ABS          (1u << 5)
#define SUNXI_VE_VP8_PPS_UPDATE_SEGMENT_MAP   (1u << 4)
#define SUNXI_VE_VP8_PPS_FULL_PIXEL           (1u << 3)
#define SUNXI_VE_VP8_PPS_BILINEAR             (1u << 2)
#define SUNXI_VE_VP8_PPS_FILTER_SIMPLE        (1u << 1)
#define SUNXI_VE_VP8_PPS_LPF_DISABLE          (1u << 0)

#define SUNXI_VE_VP8_ENTROPY_BYTES        0x2400u       /* vp8:28 */
#define SUNXI_VE_VP8_ENTROPY_CONSTANTS    0x0800u       /* vp8:849 */
#define SUNXI_VE_VP8_MAX_MBS              255u
#define SUNXI_VE_VP8_ADDR_ALIGN           256u
#define SUNXI_VE_VP8_BITSTREAM_TAIL       64u

#define SUNXI_VE_VP8_CUR                  0u
#define SUNXI_VE_VP8_LAST                 1u
#define SUNXI_VE_VP8_GOLDEN               2u
#define SUNXI_VE_VP8_ALTREF               3u
#define SUNXI_VE_VP8_FRAMES               4u

typedef struct {
    uint64_t LumaPhys;          /* references: 0 = the current frame (key frames have none) */
    uint64_t ChromaPhys;
} SUNXI_VE_VP8_FRAME;

/* One VP8 frame: what the engine wants of the frame header; probabilities are in the table. */
typedef struct {
    uint16_t Width, Height;             /* pixels, 1..4080 */
    uint8_t  KeyFrame;
    uint8_t  Version;                   /* 0..3 */
    uint8_t  SegmentationEnabled;
    uint8_t  UpdateMbSegmentationMap;
    uint8_t  SegmentAbsDelta;           /* segment_feature_mode: 1 = absolute values */
    int8_t   SegmentQuant[4];
    int8_t   SegmentLf[4];
    uint8_t  FilterSimple;              /* filter_type */
    uint8_t  FilterLevel;               /* 0..63 */
    uint8_t  Sharpness;                 /* 0..7 */
    uint8_t  LfDeltaEnabled;
    uint8_t  LfDeltaUpdate;
    int8_t   RefLfDelta[4];             /* -63..63 */
    int8_t   ModeLfDelta[4];
    uint8_t  Log2Partitions;            /* 0..3 */
    uint8_t  BaseQIndex;                /* 0..127 */
    int8_t   Y1DcDelta, Y2DcDelta, Y2AcDelta, UvDcDelta, UvAcDelta;   /* -15..15 */
    uint8_t  SignBiasGolden;
    uint8_t  SignBiasAltref;
    uint8_t  MbNoCoeffSkip;
    /* of the last frame that had loop filtering on (vp8:822-829) */
    uint8_t  LastFilterSimple;
    uint8_t  LastFrameP;
    uint8_t  LastSharpness;
    uint8_t  Reserved[3];
    uint32_t FirstPartSize;             /* bytes of the first partition */
    SUNXI_VE_VP8_FRAME Frames[SUNXI_VE_VP8_FRAMES];
} SUNXI_VE_VP8_PARAMS;

typedef struct {
    uint64_t BitstreamPhys;             /* the whole frame from the frame tag on; 16-byte aligned */
    uint32_t BitstreamBytes;
    uint32_t Pitch;                     /* a multiple of 16 */
    uint64_t EntropyPhys;               /* the probability table, SUNXI_VE_VP8_ENTROPY_BYTES, aligned */
    SUNXI_VE_VP8_PARAMS Vp8;
} SUNXI_VE_VP8_DESC;

/* 'V' '8' 1 */
#define SUNXI_VE_VP8_DESC_ABI 0x56380001u

typedef struct {
    uint64_t Bitstream;
    uint64_t Entropy;
    struct {
        uint64_t Luma;
        uint64_t Chroma;
    } Frames[SUNXI_VE_VP8_FRAMES];
} SUNXI_VE_VP8_EXTENTS;

SUNXI_VE_SLICE_CHECK SunxiVeHwVp8CheckFrame(const SUNXI_VE_VP8_DESC *desc);
bool SunxiVeHwVp8FrameFits(const SUNXI_VE_VP8_DESC *desc, const SUNXI_VE_VP8_EXTENTS *ext);
/* Programs one checked frame, walks its header through the engine and starts it. false: the engine stalled. */
bool SunxiVeHwVp8StartFrame(const SUNXI_VE_HW_IO *io, uint32_t quirks, const SUNXI_VE_VP8_DESC *desc);
uint32_t SunxiVeHwVp8AckIrq(const SUNXI_VE_HW_IO *io);     /* the H.264 block's status: SunxiVeHwAckIrq */

/* ======================================================================== */
/* MPEG-4 Part 2 / H.263 / Sorenson Spark (ve_hw_mpeg4.c)                   */
/* ======================================================================== */

/*
 * The MPEG engine (VE_MODE 0) with TRIGGER dec_format 4. "m4reg" =
 * Allwinner's LGPL-2.1 mp4_register.h, "m4hal:N" = mp4_hal.c, "m4xvid:N" =
 * mp4_dec_xvid.c, "m4com:N" = mp4_deccommon.c, all in
 * sunxi-cedarx/SOURCE/plugin/vdecoder/mpeg4/ of out/codec-refs/aw-media-codec
 * (a912bbe); "notes" = out/ref/ve-notes/mpeg4-a733-programming.md. Register
 * facts only.
 *
 * One job decodes one video packet (MPEG-4 with resync markers), one GOB
 * (short header / H.263) or a whole VOP (no resync markers): the engine
 * starts at FirstMb, at bit StartBit, and stops after MbCount macroblocks
 * (GOB-level start, m4hal:640-678, m4xvid:207-277). The CPU parses the
 * VOP, packet and GOB headers. Hardware: MB-layer VLD, MV and AC/DC
 * prediction, IQ, IDCT, MC (quarter-pel, field, GMC); no data partitioning,
 * no RVLC (notes §0). The MB-info, DC/AC and not-coded-flag buffers carry
 * state from a P-VOP to the B-VOPs after it: one set per stream.
 */
#define SUNXI_VE_MPEG4_VOP_HDR            0x0104u   /* m4reg MVOPHR */
#define SUNXI_VE_MPEG4_FSIZE              0x0108u   /* [7:0] height, [15:8] width, [23:16] stored width (even), in MBs */
#define SUNXI_VE_MPEG4_PICSIZE            0x010Cu   /* [11:0] height, [27:16] width: the boundary, in pixels */
#define SUNXI_VE_MPEG4_TRB_TRD_FIELD      0x0120u   /* [7:0] TRD, [15:8] TRB (interlaced B) */
#define SUNXI_VE_MPEG4_TRB_TRD_FRAME      0x0124u   /* [15:0] TRD, [31:16] TRB */
#define SUNXI_VE_MPEG4_MBH_ADDR           0x0138u   /* [30:10]: 1 KiB units */
#define SUNXI_VE_MPEG4_DCAC_ADDR          0x013Cu
#define SUNXI_VE_MPEG4_NCF_ADDR           0x0144u
#define SUNXI_VE_MPEG4_SPRITE_CHROMA_X0   0x0160u   /* full 32-bit signed */
#define SUNXI_VE_MPEG4_SPRITE_CHROMA_Y0   0x0164u
#define SUNXI_VE_MPEG4_SPRITE_LUMA_OFFSET 0x0168u   /* [15:0] Y0, [31:16] X0 */
#define SUNXI_VE_MPEG4_SPRITE_LUMA_DX     0x016Cu   /* [15:0] XY, [31:16] XX */
#define SUNXI_VE_MPEG4_SPRITE_LUMA_DY     0x0170u   /* [15:0] YY, [31:16] YX */
#define SUNXI_VE_MPEG4_SPRITE_SHIFT       0x0174u   /* [4:0] luma, [12:8] chroma, [23:16] bit 0 of the 8 deltas, [31] halved */
#define SUNXI_VE_MPEG4_SPRITE_CHROMA_DX   0x0178u
#define SUNXI_VE_MPEG4_SPRITE_CHROMA_DY   0x017Cu
#define SUNXI_VE_MPEG4_QC_INPUT           0x0184u   /* [5:0] quantiser */
#define SUNXI_VE_MPEG4_MV5                0x01A8u   /* S-VOP: GMC luma MV, [14:0] y, [30:16] x (m4hal:316-321) */
#define SUNXI_VE_MPEG4_MV6                0x01ACu   /* S-VOP: GMC chroma MV */

/* VOP_HDR (m4reg mp4regMVOPHR) */
#define SUNXI_VE_MPEG4_HDR_ALT_VSCAN       (1u << 6)
#define SUNXI_VE_MPEG4_HDR_TOP_FIELD_FIRST (1u << 7)
#define SUNXI_VE_MPEG4_HDR_SORENSON_ESC    (1u << 11)  /* FLV1 format 1 escapes (x2 libawmpeg4normal Mp4SetVopInfo: version & 1, m4reg r0) */
#define SUNXI_VE_MPEG4_HDR_H263_UMV        (1u << 12)
#define SUNXI_VE_MPEG4_HDR_H263_ADV_INTRA  (1u << 13)  /* H.263 Annex I */
#define SUNXI_VE_MPEG4_HDR_H263_MOD_QUANT  (1u << 14)  /* H.263 Annex T */
#define SUNXI_VE_MPEG4_HDR_H263_PMV        (1u << 15)
#define SUNXI_VE_MPEG4_HDR_H263_ESCAPE     (1u << 16)
#define SUNXI_VE_MPEG4_HDR_ROUNDING        (1u << 17)
#define SUNXI_VE_MPEG4_HDR_RESYNC_DISABLE  (1u << 22)
#define SUNXI_VE_MPEG4_HDR_QUARTER_SAMPLE  (1u << 23)
#define SUNXI_VE_MPEG4_HDR_QUANT_MPEG      (1u << 24)
#define SUNXI_VE_MPEG4_HDR_INTERLACED      (1u << 30)
#define SUNXI_VE_MPEG4_HDR_SHORT_HEADER    (1u << 31)

/* CTRL (m4reg mp4regVECTRL) */
#define SUNXI_VE_MPEG4_CTRL_NCF_OUT        (1u << 12)  /* P-VOPs write the not-coded flags */
#define SUNXI_VE_MPEG4_CTRL_QP_AC_DC_OUT   (1u << 14)
#define SUNXI_VE_MPEG4_CTRL_FIELD_HALF_PEL (1u << 19)
#define SUNXI_VE_MPEG4_CTRL_FIELD_QPEL_SHIFT 20u
#define SUNXI_VE_MPEG4_CTRL_MV1_QPEL_SHIFT 22u
#define SUNXI_VE_MPEG4_CTRL_MV4_QPEL_SHIFT 24u

#define SUNXI_VE_MPEG_TRIG_GOB_VLD         0x0000000Du  /* hardware VLD, MbCount macroblocks from MB_ADDR */
#define SUNXI_VE_MPEG_TRIG_MPEG4           (4u << 24)

#define SUNXI_VE_MPEG4_VOP_I               0u
#define SUNXI_VE_MPEG4_VOP_P               1u
#define SUNXI_VE_MPEG4_VOP_B               2u
#define SUNXI_VE_MPEG4_VOP_S               3u    /* sprite (GMC) */

/* The encoder family, for the quarter-pel chroma rounding (m4hal:330-390; DXVA does not carry it). */
#define SUNXI_VE_MPEG4_QPEL_XVID           0u    /* also libavcodec, DivX 4/5 decoded as XviD */
#define SUNXI_VE_MPEG4_QPEL_DIVX503        1u    /* DivX 5.03 and later, or no DivX version */
#define SUNXI_VE_MPEG4_QPEL_DIVX_OLD       2u    /* DivX before 5.03 */

#define SUNXI_VE_MPEG4_CUR                 0u    /* Frames[] (SUNXI_VE_MPEG12_FRAME): the picture decoded */
#define SUNXI_VE_MPEG4_FWD                 1u    /* past reference: P, S, B */
#define SUNXI_VE_MPEG4_BWD                 2u    /* future reference: B */
#define SUNXI_VE_MPEG4_FRAMES              3u
#define SUNXI_VE_MPEG4_MAX_MBS             254u  /* FSIZE: the stored width, rounded up to even, has 8 bits */
#define SUNXI_VE_MPEG4_AUX_ALIGN           1024u
#define SUNXI_VE_MPEG4_AUX_LIMIT           0x80000000ULL  /* the aux address fields end at bit 30 (m4reg mp4regDecBufADDR) */

typedef struct {
    uint16_t WidthInMbs;                /* 1..254 */
    uint16_t HeightInMbs;               /* 1..255 */
    uint16_t BoundaryWidth;             /* PICSIZE, pixels: the MB-aligned size; the coded size for DivX < 5 (m4hal:283-296) */
    uint16_t BoundaryHeight;
    uint8_t  VopCodingType;             /* SUNXI_VE_MPEG4_VOP_* */
    uint8_t  ColocatedVopType;          /* B: the type of the backward reference */
    uint8_t  ShortVideoHeader;          /* H.263 baseline syntax (short header, H.263, Sorenson) */
    uint8_t  H263Escape;                /* the H.263 escape code: H.263, Sorenson, short header */
    uint8_t  H263Umv;                   /* H.263 streams (m4hal:265-269) */
    uint8_t  H263Pmv;                   /* H.263 MV prediction */
    uint8_t  H263AdvancedIntra;         /* Annex I */
    uint8_t  H263ModifiedQuant;         /* Annex T */
    uint8_t  FcodeForward;              /* 1..7 (0 in an I-VOP) */
    uint8_t  FcodeBackward;             /* 1..7 in a B-VOP */
    uint8_t  IntraDcVlcThr;             /* 0..7 */
    uint8_t  RoundingType;
    uint8_t  Interlaced;
    uint8_t  TopFieldFirst;
    uint8_t  AlternateVerticalScan;
    uint8_t  ResyncMarkerDisable;
    uint8_t  QuarterSample;
    uint8_t  QuantType;                 /* 1: MPEG matrices below */
    uint8_t  QpelRounding;              /* SUNXI_VE_MPEG4_QPEL_* */
    uint8_t  WarpingPoints;             /* S-VOP: 0..3 */
    uint8_t  WarpingAccuracy;           /* 0..3 */
    uint8_t  SpriteLumaShift;           /* 0..31 */
    uint8_t  SpriteChromaShift;
    uint8_t  SorensonEscape;            /* FLV1 picture format 1: Sorenson escape codes (VOP_HDR bit 11) */
    uint16_t Trd;                       /* B-VOP, frame (m4hal:420-430) */
    uint16_t Trb;
    uint8_t  TrdField;                  /* B-VOP, interlaced */
    uint8_t  TrbField;
    int16_t  GmcLumaMv[2];              /* S-VOP: x, y */
    int16_t  GmcChromaMv[2];
    int16_t  SpriteLumaX0;              /* S-VOP affine transform, computed by the CPU from the trajectories */
    int16_t  SpriteLumaY0;
    int32_t  SpriteChromaX0;
    int32_t  SpriteChromaY0;
    int32_t  SpriteLuma[4];             /* XX, XY, YX, YY; halved into the registers when one needs more than 16 bits */
    int32_t  SpriteChroma[4];
    uint8_t  IntraMatrix[64];           /* QuantType 1: in zigzag order, as coded in the VOL */
    uint8_t  NonIntraMatrix[64];
    SUNXI_VE_MPEG12_FRAME Frames[SUNXI_VE_MPEG4_FRAMES];
    uint64_t MbInfoPhys;                /* SunxiVeHwMpeg4AuxBytes(); 1 KiB aligned, below 2 GiB */
    uint64_t DcAcPhys;
    uint64_t NotCodedPhys;
} SUNXI_VE_MPEG4_PARAMS;

typedef struct {
    /* The VOP from its start code on (or the whole frame chunk); 16-byte aligned. */
    uint64_t BitstreamPhys;
    uint32_t BitstreamBytes;
    uint32_t Pitch;                     /* bytes per row of luma and of chroma: a multiple of 16 */
    uint32_t StartBit;                  /* the packet's / GOB's first macroblock bit, from BitstreamPhys */
    uint16_t FirstMb;                   /* its first macroblock, y * WidthInMbs + x */
    uint16_t MbCount;                   /* macroblocks in it */
    uint8_t  Quantizer;                 /* 1..31: vop_quant, quant_scale of the packet, GQUANT */
    uint8_t  Reserved[7];
    SUNXI_VE_MPEG4_PARAMS Mpeg4;
} SUNXI_VE_MPEG4_DESC;

/* 'M' '4' 1 */
#define SUNXI_VE_MPEG4_DESC_ABI 0x4D340001u

typedef struct {
    uint64_t Bitstream;
    struct {
        uint64_t Luma;
        uint64_t Chroma;
    } Frames[SUNXI_VE_MPEG4_FRAMES];
    uint64_t MbInfo;
    uint64_t DcAc;
    uint64_t NotCoded;
} SUNXI_VE_MPEG4_EXTENTS;

typedef struct {
    uint32_t MbInfo;
    uint32_t DcAc;
    uint32_t NotCoded;
} SUNXI_VE_MPEG4_AUX_SIZES;

/* The aux buffer sizes for a picture size (notes §3, = the vendor's mp4_create_fbm). */
SUNXI_VE_MPEG4_AUX_SIZES SunxiVeHwMpeg4AuxBytes(uint32_t widthInMbs, uint32_t heightInMbs);
SUNXI_VE_SLICE_CHECK SunxiVeHwMpeg4CheckPacket(const SUNXI_VE_MPEG4_DESC *desc);
bool SunxiVeHwMpeg4PacketFits(const SUNXI_VE_MPEG4_DESC *desc, const SUNXI_VE_MPEG4_EXTENTS *ext);
/* Programs one checked packet and starts it (always true). Status, decoded MBs, quiesce: the MPEG-1/2 ones. */
bool SunxiVeHwMpeg4StartPacket(const SUNXI_VE_HW_IO *io, uint32_t quirks, const SUNXI_VE_MPEG4_DESC *desc);

/* ======================================================================== */
/* Baseline JPEG / MJPEG (ve_hw_jpeg.c)                                     */
/* ======================================================================== */

/*
 * JPEG runs on the MPEG engine (VE_MODE 0) too: on the A733 the vendor
 * library picks the MPEG-engine JPEG decoder, not the 0xE00 block. "mjhal:N"
 * = Allwinner's LGPL-2.1 mjpeg_hal.c (sunxi-cedarx/SOURCE/plugin/vdecoder/
 * mjpeg/, aw-media-codec a912bbe), "regs:N" = cedrus_regs.h (09a36f3815fa),
 * "notes" = out/ref/ve-notes/mjpeg-a733-programming.md. One job = one
 * baseline / extended sequential Huffman picture with one interleaved scan,
 * written as linear NV12 through the rotate/scale output (notes §2.2, §6).
 * The CPU parses the markers and builds the Huffman SRAM image (notes §3.2).
 */
#define SUNXI_VE_JPEG_MCU                 0x01B8u   /* [31:16] MCU rows - 1, [15:0] MCU columns - 1 */
#define SUNXI_VE_JPEG_RESTART             0x01C0u   /* [15:0] restart interval, [31] one component (x2) */
#define SUNXI_VE_JPEG_RESTART_GREY        (1u << 31)
#define SUNXI_VE_JPEG_OUT_LUMA            0x01CCu   /* regs:255 ROT_LUMA */
#define SUNXI_VE_JPEG_OUT_CHROMA          0x01D0u   /* regs:256 ROT_CHROMA */
#define SUNXI_VE_JPEG_SCALE               0x01D4u   /* [9:8] horizontal, [11:10] vertical downscale; 0 = 1:1 */
#define SUNXI_VE_JPEG_SRAM_OFFSET         0x01E0u
#define SUNXI_VE_JPEG_SRAM_DATA           0x01E4u   /* auto-increment */

/* 0x0CC is the rotate/scale output's line stride in JPEG mode: [15:0] luma, [31:16] chroma (notes §2.2). */
#define SUNXI_VE_SECONDARY_STRIDE         SUNXI_VE_CHROMA_LEN
/* SECONDARY_OUT (0x0E8, regs:66-72): [31:30] = 1 "format in PRIMARY_OUT_FMT[2:0]", bit 29, [27:0] chroma length */
#define SUNXI_VE_SECONDARY_OUT_EXT        (1u << 30)
#define SUNXI_VE_SECONDARY_OUT_BIT29      (1u << 29)
#define SUNXI_VE_SECONDARY_OUT_FMT_NV12   4u        /* PRIMARY_OUT_FMT[2:0] (regs:86) */

#define SUNXI_VE_JPEG_CTRL_NO_WRITEBACK   (1u << 7)
#define SUNXI_VE_JPEG_CTRL_ROTATE_OUT     (1u << 8)    /* regs:144 */
#define SUNXI_VE_JPEG_CTRL_FORCE_420      (1u << 18)   /* 4:2:2 / 4:4:4 into 4:2:0 output (x2, IC > 0x1638) */
#define SUNXI_VE_JPEG_CTRL_IRQ_MASK       0x0000007Cu  /* bits 2..6 as the vendor sets them (mjhal:193-216) */

#define SUNXI_VE_MPEG_TRIG_JPEG           (3u << 24)   /* regs:166 */
#define SUNXI_VE_MPEG_TRIG_CHROMA_SHIFT   27u
#define SUNXI_VE_MPEG_TRIG_HW_JPEG_VLD    0x0000000Eu  /* regs:177 */

#define SUNXI_VE_JPEG_STAT_ROTATE_DONE    (1u << 3)    /* regs:212 */
#define SUNXI_VE_JPEG_STAT_RESTART_ERROR  (1u << 20)   /* regs:199 */
#define SUNXI_VE_JPEG_STAT_ACK            0x0000000Fu

/* Formats (TRIGGER [29:27], notes §2.1); the MCU is 8 * Hmax by 8 * Vmax pixels. */
#define SUNXI_VE_JPEG_420                 0u    /* Y 2x2 */
#define SUNXI_VE_JPEG_411                 1u    /* Y 4x1 */
#define SUNXI_VE_JPEG_422                 2u    /* Y 2x1 */
#define SUNXI_VE_JPEG_444                 3u
#define SUNXI_VE_JPEG_422T                4u    /* Y 1x2 */
#define SUNXI_VE_JPEG_400                 5u    /* one component */

#define SUNXI_VE_JPEG_HUFFMAN_WORDS       512u  /* the SRAM image: 2048 bytes (notes §3.2) */
#define SUNXI_VE_JPEG_MAX_MCUS            65536u
#define SUNXI_VE_JPEG_ADDR_ALIGN          256u

typedef struct {
    uint8_t  Format;                    /* SUNXI_VE_JPEG_*; one component: the format its sampling gives (x2 SetJpegFormat) */
    uint8_t  Grey;                      /* one component (RESTART bit 31) */
    uint16_t RestartInterval;           /* MCUs, 0 = none */
    uint32_t McuColumns;                /* 1..65536 */
    uint32_t McuRows;
    uint8_t  QuantLuma[64];             /* the first component's table, zigzag order (DQT order), 1..255 */
    uint8_t  QuantChroma[64];           /* the second component's (the third shares it) */
    uint32_t Huffman[SUNXI_VE_JPEG_HUFFMAN_WORDS];
    SUNXI_VE_MPEG12_FRAME Output;
} SUNXI_VE_JPEG_PARAMS;

typedef struct {
    /* A buffer holding the scan; 16-byte aligned. */
    uint64_t BitstreamPhys;
    uint32_t BitstreamBytes;
    uint32_t DataOffset;                /* bytes to the first entropy-coded byte (after the SOS header) */
    uint32_t Pitch;                     /* a multiple of 16 */
    uint32_t Reserved;
    SUNXI_VE_JPEG_PARAMS Jpeg;
} SUNXI_VE_JPEG_DESC;

/* 'J' 'P' 1 */
#define SUNXI_VE_JPEG_DESC_ABI 0x4A500001u

typedef struct {
    uint64_t Bitstream;
    uint64_t Luma;
    uint64_t Chroma;
} SUNXI_VE_JPEG_EXTENTS;

/* The MCU size in pixels of a format (0 for an unknown one). */
uint32_t SunxiVeHwJpegMcuWidth(uint32_t format);
uint32_t SunxiVeHwJpegMcuHeight(uint32_t format);
SUNXI_VE_SLICE_CHECK SunxiVeHwJpegCheckPicture(const SUNXI_VE_JPEG_DESC *desc);
/* NV12 rows of Pitch bytes: McuRows * MCU height of luma, half of chroma. */
bool SunxiVeHwJpegPictureFits(const SUNXI_VE_JPEG_DESC *desc, const SUNXI_VE_JPEG_EXTENTS *ext);
bool SunxiVeHwJpegStartPicture(const SUNXI_VE_HW_IO *io, uint32_t quirks, const SUNXI_VE_JPEG_DESC *desc);
/* Normalised to the low three bits: done (status 0 or 3), error (1 or restart error), data request. */
uint32_t SunxiVeHwJpegAckIrq(const SUNXI_VE_HW_IO *io);
void SunxiVeHwJpegQuiesce(const SUNXI_VE_HW_IO *io);

/*
 * ---- VC-1 / WMV9 (SP, MP, AP) on the VC-1 block, VE+0x300, VE_MODE[3:0] = 2 ----
 * Register facts: out/ref/ve-notes/vc1-a733-programming.md (the notes), from
 * the DWARF build of Allwinner's libawwmv3; the block's presence on the A733
 * checked with IOCTL_SUNXI_VE_PROBE_VC1 (docs/dxva-d3d12-plan.md §23).
 * The CPU parses the picture header and decodes the bitplanes; the request
 * carries the header registers as words (V+00..V+14, V+68, V+6C) and the
 * driver checks the DMA addresses and starts the engine at the macroblock layer.
 */
#define SUNXI_VE_VC1_EPHS               0x0300u   /* notes §2.2 */
#define SUNXI_VE_VC1_PIC_CTRL           0x0304u   /* §2.3 */
#define SUNXI_VE_VC1_PIC_QP             0x0308u   /* §2.4 */
#define SUNXI_VE_VC1_PIC_MV             0x030Cu   /* §2.5 */
#define SUNXI_VE_VC1_PIC_INTENCOMP      0x0310u   /* §2.6 */
#define SUNXI_VE_VC1_PIC_INTERLACE      0x0314u   /* §2.7 */
#define SUNXI_VE_VC1_PICHDRLEN          0x0318u   /* always 0 */
#define SUNXI_VE_VC1_FSIZE              0x031Cu   /* [15:8] width, [7:0] height, in MBs (not minus 1) */
#define SUNXI_VE_VC1_PICSIZE            0x0320u   /* [27:16] width, [11:0] height, pixels */
#define SUNXI_VE_VC1_DEC_CTRL           0x0324u
#define SUNXI_VE_VC1_START_TYPE         0x0328u   /* [3:0] command, [13:8] bit count */
#define SUNXI_VE_VC1_STATUS             0x032Cu
#define SUNXI_VE_VC1_VBV_BASE           0x0330u
#define SUNXI_VE_VC1_VLD_OFFSET         0x0334u
#define SUNXI_VE_VC1_VLD_LEN            0x0338u
#define SUNXI_VE_VC1_VBV_END            0x033Cu
#define SUNXI_VE_VC1_REC_LUMA           0x0340u   /* luma at 0x340/48/50, chroma at +4 (notes §2.10: the vendor, not the wiki) */
#define SUNXI_VE_VC1_REC_CHROMA         0x0344u
#define SUNXI_VE_VC1_FWD_LUMA           0x0348u
#define SUNXI_VE_VC1_FWD_CHROMA         0x034Cu
#define SUNXI_VE_VC1_BWD_LUMA           0x0350u   /* the most recent anchor (notes §2.8) */
#define SUNXI_VE_VC1_BWD_CHROMA         0x0354u
#define SUNXI_VE_VC1_DCAC_ADDR          0x035Cu
#define SUNXI_VE_VC1_BITPLANE_ADDR      0x0360u
#define SUNXI_VE_VC1_MVINFO_ADDR        0x0364u
#define SUNXI_VE_VC1_ICB0               0x0368u
#define SUNXI_VE_VC1_ICF0               0x036Cu
#define SUNXI_VE_VC1_BITS_DATA          0x03DCu

#define SUNXI_VE_VC1_CMD_GET_BITS       2u
#define SUNXI_VE_VC1_CMD_INIT_VLD       7u
#define SUNXI_VE_VC1_CMD_DECODE         8u
#define SUNXI_VE_VC1_STAT_DONE          (1u << 0)
#define SUNXI_VE_VC1_STAT_ERROR         (1u << 1)
#define SUNXI_VE_VC1_STAT_DATA_REQ      (1u << 2)
#define SUNXI_VE_VC1_STAT_INT_MASK      7u
#define SUNXI_VE_VC1_STAT_BITS_BUSY     (1u << 22)
#define SUNXI_VE_VC1_CTRL_IRQ_MASK      7u        /* DEC_CTRL: done, error, VLD data request */
#define SUNXI_VE_VC1_CTRL_MCRI_CACHE    (1u << 10)
#define SUNXI_VE_VC1_EPHS_EPTB_BYPASS   (1u << 15)  /* SP/MP: no emulation prevention bytes */
#define SUNXI_VE_VC1_EPHS_STARTCODE     (1u << 16)  /* AP */
#define SUNXI_VE_VC1_EPHS_MASK          0x0001FFFFu
#define SUNXI_VE_VC1_PIC_INTERLACE_MASK 0xFFFFFFFFu

#define SUNXI_VE_VC1_CUR                0u        /* Frames[] (SUNXI_VE_MPEG12_FRAME) */
#define SUNXI_VE_VC1_FWD                1u        /* V+48: the older anchor (B: past reference) */
#define SUNXI_VE_VC1_BWD                2u        /* V+50: the most recent anchor (P: its reference; B: the future one) */
#define SUNXI_VE_VC1_FRAMES             3u
#define SUNXI_VE_VC1_MAX_MBS            128u      /* 2048 pixels: wider needs the top-level line buffers (notes §1.3) */
/* One aux buffer per decoder (notes §3.1): bitplanes at +0, DC/AC prediction at +16 KiB, MV info at +32 KiB. */
#define SUNXI_VE_VC1_AUX_BYTES          0x18000u
#define SUNXI_VE_VC1_AUX_BITPLANE       0x0000u
#define SUNXI_VE_VC1_AUX_DCAC           0x4000u
#define SUNXI_VE_VC1_AUX_MVINFO         0x8000u
#define SUNXI_VE_VC1_AUX_ALIGN          1024u
#define SUNXI_VE_VC1_BITPLANE_BYTES     0x3800u   /* 7 planes x 2 KiB halves (§3.2) */

typedef struct {
    uint16_t WidthInMbs;                /* 1..128 */
    uint16_t HeightInMbs;               /* 1..255 */
    uint16_t Width;                     /* PICSIZE: the coded size in pixels */
    uint16_t Height;
    /* The header registers as the CPU built them (notes §2.2-2.7); masked here, not interpreted. */
    uint32_t Ephs;
    uint32_t PicCtrl;
    uint32_t PicQp;
    uint32_t PicMv;
    uint32_t IntenComp;
    uint32_t Interlace;
    uint32_t IcB0;
    uint32_t IcF0;
    SUNXI_VE_MPEG12_FRAME Frames[SUNXI_VE_VC1_FRAMES];
    uint64_t AuxPhys;                   /* SUNXI_VE_VC1_AUX_BYTES, 1 KiB aligned, below 4 GiB */
} SUNXI_VE_VC1_PARAMS;

typedef struct {
    uint64_t BitstreamPhys;             /* the picture (AP: from its start code); 16-byte aligned */
    uint32_t BitstreamBytes;
    uint32_t Pitch;                     /* bytes per row of luma and of chroma: a multiple of 16 */
    uint32_t StartBit;                  /* the macroblock layer's first bit, from BitstreamPhys */
    uint32_t Reserved;
    SUNXI_VE_VC1_PARAMS Vc1;
} SUNXI_VE_VC1_DESC;

/* 'V' '1' 1 */
#define SUNXI_VE_VC1_DESC_ABI 0x56310001u

typedef struct {
    uint64_t Bitstream;
    struct {
        uint64_t Luma;
        uint64_t Chroma;
    } Frames[SUNXI_VE_VC1_FRAMES];
    uint64_t Aux;
} SUNXI_VE_VC1_EXTENTS;

SUNXI_VE_SLICE_CHECK SunxiVeHwVc1CheckPicture(const SUNXI_VE_VC1_DESC *desc);
bool SunxiVeHwVc1PictureFits(const SUNXI_VE_VC1_DESC *desc, const SUNXI_VE_VC1_EXTENTS *ext);
/* Sets the engine up and starts the macroblock layer; false if the bit reader stayed busy. */
bool SunxiVeHwVc1StartPicture(const SUNXI_VE_HW_IO *io, uint32_t quirks, const SUNXI_VE_VC1_DESC *desc);
/* The interrupt bits (SUNXI_VE_VC1_STAT_INT_MASK) that were set, acknowledged and disabled. */
uint32_t SunxiVeHwVc1AckIrq(const SUNXI_VE_HW_IO *io);
void SunxiVeHwVc1Quiesce(const SUNXI_VE_HW_IO *io);

#endif
