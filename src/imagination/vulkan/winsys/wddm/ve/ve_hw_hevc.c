/* SPDX-License-Identifier: MIT */
#include "ve_hw.h"

/*
 * HEVC Main slice decoding on the H.265 block of the A733 video engine
 * (ve_hw.h, section "HEVC"). The order of the register writes and the
 * meaning of every field are those of Cedrus' cedrus_h265_setup()
 * (cedrus_h265.c:417-832 at 09a36f3815fa) and of the output format and
 * engine setup it relies on (cedrus_hw.c:34-129, cedrus_dst_format_set and
 * cedrus_engine_enable); register facts only, restated in our own code.
 *
 * Where we differ from Cedrus, and why:
 *  - The slice data offset is known exactly (the user-mode parser stops
 *    after byte_alignment()), so the bit reader is told to skip it in one
 *    go; Cedrus skips to the last header byte and reads it back to find
 *    the alignment bit (cedrus_h265.c:533-557).
 *  - The current picture always takes slot 16 and references slots 0..15,
 *    as in Cedrus, but every slot is named by the caller and checked.
 *  - SDRT (scale-down/rotate) registers are zeroed as libvdpau-sunxi does
 *    (h265.c:828-830) unless SUNXI_VE_QUIRK_KEEP_SDROT; the 10-bit output
 *    registers are zeroed for 8-bit streams (Cedrus leaves them alone and
 *    sets them only for 10-bit, cedrus_h265.c:816-826), so an earlier
 *    10-bit stream cannot leave a 2-bit plane write switched on.
 *  - VE_DEC_H265_LOW_ADDR (+0x580) is written 0 as libvdpau-sunxi does
 *    (h265.c:834): every address here is 256-byte aligned.
 */

#define VE_BUSY_POLLS       10000u
#define VE_MAX_BITSTREAM    (32u * 1024u * 1024u)
#define VE_ADDR_LIMIT       0x100000000ULL
/* Cedrus' neighbour buffer, 794 KiB (cedrus_h265.c:26), "doubled for the H6" by later BSPs (cedrus_h265.c:19-24). */
#define VE_NEIGHBOR_UNIT    (794u * 1024u)
/* Motion data per CTB (cedrus_h265.c:28). */
#define VE_MVCOL_PER_CTB    160u

static uint32_t Rd(const SUNXI_VE_HW_IO *io, uint32_t off)
{
    return io->Read32(io->Context, off);
}

static void Wr(const SUNXI_VE_HW_IO *io, uint32_t off, uint32_t value)
{
    io->Write32(io->Context, off, value);
}

static uint32_t AlignUp(uint32_t v, uint32_t a)
{
    return (v + a - 1u) & ~(a - 1u);
}

static uint32_t DivUp(uint32_t v, uint32_t d)
{
    return (v + d - 1u) / d;
}

static bool Below4G(uint64_t addr, uint64_t bytes)
{
    return addr < VE_ADDR_LIMIT && bytes <= VE_ADDR_LIMIT - addr;
}

static bool Aligned(uint64_t addr)
{
    return (addr & (SUNXI_VE_HEVC_ADDR_ALIGN - 1u)) == 0u;
}

static bool In8(int8_t v, int lo, int hi)
{
    return v >= lo && v <= hi;
}

/* SHIFT_AND_MASK_BITS (cedrus_regs.h:13-14) for a field [hi:lo]. */
static uint32_t Field(uint32_t v, uint32_t hi, uint32_t lo)
{
    const uint32_t mask = (hi >= 31u) ? (0xFFFFFFFFu << lo) : (((1u << (hi + 1u)) - 1u) & (0xFFFFFFFFu << lo));
    return (v << lo) & mask;
}

static uint32_t Flag(uint8_t v, uint32_t bit)
{
    return v ? bit : 0u;
}

static uint32_t CtbLog2(const SUNXI_VE_HEVC_PARAMS *p)
{
    return (uint32_t)p->Log2MinCbSizeMinus3 + 3u + p->Log2DiffMaxMinCbSize;
}

/* VE_MODE for the H.265 block (cedrus_hw.c:34-70): as for H.264 with engine 4. */
static uint32_t HevcMode(uint32_t quirks, uint32_t picWidth)
{
    uint32_t mode = SUNXI_VE_MODE_ENGINE_HEVC | SUNXI_VE_MODE_DDR_BW_128 | SUNXI_VE_MODE_REC_WR_2MB;
    if (picWidth > 2048u) mode |= SUNXI_VE_MODE_WIDTH_OVER_2048;
    if (picWidth > 4095u) mode |= SUNXI_VE_MODE_WIDTH_4096;
    if (quirks & SUNXI_VE_QUIRK_MODE_BIT10) mode |= SUNXI_VE_MODE_BIT10;
    return mode;
}

void SunxiVeHwHevcBufferSizes(uint32_t picWidth, uint32_t picHeight, uint32_t log2CtbSize,
                              SUNXI_VE_HEVC_BUFFER_SIZES *out)
{
    if (!out) return;
    if (log2CtbSize < 4u || log2CtbSize > 6u) log2CtbSize = 4u;    /* the largest motion data */
    const uint32_t ctb = 1u << log2CtbSize;
    out->CtbSize = ctb;
    /* Two units up to 4096 pixels of width (the H6 BSP's size), twice that beyond: not known, generous. */
    out->NeighborBytes = AlignUp((picWidth > 4096u ? 4u : 2u) * VE_NEIGHBOR_UNIT, 0x1000u);
    /*
     * One CTB row more than the picture has: the engine reads a reference's
     * motion data past its last CTB (A733 board, 2026-12-14: 344x200 Main 10,
     * CTB 64, 24 x 160 = 3840 bytes in a 4096-byte buffer, IOMMU fault at its
     * end and the P picture stalled in its last CTB; Cedrus keeps all of them
     * in one buffer, where that read lands in the next picture's).
     */
    out->MvColBytes = AlignUp(DivUp(picWidth, ctb) * (DivUp(picHeight, ctb) + 1u) * VE_MVCOL_PER_CTB, 1024u);
    /* Cedrus' capture buffers have align16(height) rows of luma (cedrus_hw.c:88-90, chroma behind align16(width) x align16(height)). */
    out->LumaRows = AlignUp(picHeight, 16u);
}

static bool ScalingOk(const uint8_t *v, uint32_t n)
{
    for (uint32_t i = 0u; i < n; ++i)
        if (v[i] == 0u) return false;
    return true;
}

SUNXI_VE_SLICE_CHECK SunxiVeHwHevcCheckSlice(const SUNXI_VE_HEVC_SLICE_DESC *desc)
{
    if (!desc) return SunxiVeSliceBadArgument;
    const SUNXI_VE_HEVC_PARAMS *p = &desc->Hevc;

    /* ---- kind and size of stream ---- */
    /* Main (8-bit) and Main 10: luma and chroma of one depth, 4:2:0. */
    if (p->ChromaFormatIdc != 1u || p->BitDepthLumaMinus8 != p->BitDepthChromaMinus8 ||
        (p->BitDepthLumaMinus8 != 0u && p->BitDepthLumaMinus8 != 2u)) {
        return SunxiVeSliceUnsupported;
    }
    if (p->PicWidth < 8u || p->PicWidth > SUNXI_VE_HEVC_MAX_WIDTH ||
        p->PicHeight < 8u || p->PicHeight > SUNXI_VE_HEVC_MAX_HEIGHT) {
        return SunxiVeSliceUnsupported;
    }
    if (p->Log2MinCbSizeMinus3 > 3u || p->Log2DiffMaxMinCbSize > 3u) return SunxiVeSliceBadValue;
    const uint32_t minCbLog2 = (uint32_t)p->Log2MinCbSizeMinus3 + 3u;
    const uint32_t ctbLog2 = CtbLog2(p);
    if (ctbLog2 < 4u || ctbLog2 > 6u) return SunxiVeSliceUnsupported;     /* Main: CTBs of 16, 32, 64 */
    if ((p->PicWidth & ((1u << minCbLog2) - 1u)) != 0u || (p->PicHeight & ((1u << minCbLog2) - 1u)) != 0u) {
        return SunxiVeSliceBadValue;
    }
    if (p->Log2MinTbSizeMinus2 > 3u || p->Log2DiffMaxMinTbSize > 3u) return SunxiVeSliceBadValue;
    const uint32_t minTbLog2 = (uint32_t)p->Log2MinTbSizeMinus2 + 2u;
    const uint32_t maxTbLog2 = minTbLog2 + p->Log2DiffMaxMinTbSize;
    if (minTbLog2 >= minCbLog2 || maxTbLog2 > 5u || maxTbLog2 > ctbLog2) return SunxiVeSliceBadValue;
    if (p->MaxTransformHierarchyDepthInter > ctbLog2 - minTbLog2 ||
        p->MaxTransformHierarchyDepthIntra > ctbLog2 - minTbLog2) {
        return SunxiVeSliceBadValue;
    }
    if (p->PcmEnabled) {
        const uint32_t pcmMin = (uint32_t)p->Log2MinPcmCbSizeMinus3 + 3u;
        const uint32_t pcmMax = pcmMin + p->Log2DiffMaxMinPcmCbSize;
        const uint32_t pcmLimit = ctbLog2 < 5u ? ctbLog2 : 5u;
        if (p->PcmBitDepthLumaMinus1 > 7u || p->PcmBitDepthChromaMinus1 > 7u || p->Log2MinPcmCbSizeMinus3 > 2u ||
            p->Log2DiffMaxMinPcmCbSize > 2u || pcmMin < minCbLog2 || pcmMax > pcmLimit) {
            return SunxiVeSliceBadValue;
        }
    }
    const uint32_t widthCtbs = DivUp(p->PicWidth, 1u << ctbLog2);
    const uint32_t heightCtbs = DivUp(p->PicHeight, 1u << ctbLog2);

    /* ---- picture parameter set ---- */
    if (p->DiffCuQpDeltaDepth > p->Log2DiffMaxMinCbSize) return SunxiVeSliceBadValue;
    if (!In8(p->InitQpMinus26, -26, 25) || !In8(p->PpsCbQpOffset, -12, 12) || !In8(p->PpsCrQpOffset, -12, 12)) {
        return SunxiVeSliceBadValue;
    }
    if ((uint32_t)p->Log2ParallelMergeLevelMinus2 + 2u > ctbLog2) return SunxiVeSliceBadValue;
    /* Cedrus has one entry point layout or the other (cedrus_h265.c:394-413); Main v1 allows only one of them. */
    if (p->TilesEnabled && p->EntropyCodingSync) return SunxiVeSliceUnsupported;
    if (p->ScalingListEnabled &&
        (!ScalingOk(&p->Scaling4x4[0][0], sizeof(p->Scaling4x4)) || !ScalingOk(&p->Scaling8x8[0][0], sizeof(p->Scaling8x8)) ||
         !ScalingOk(&p->Scaling16x16[0][0], sizeof(p->Scaling16x16)) ||
         !ScalingOk(&p->Scaling32x32[0][0], sizeof(p->Scaling32x32)) ||
         !ScalingOk(p->ScalingDc16x16, sizeof(p->ScalingDc16x16)) || !ScalingOk(p->ScalingDc32x32, sizeof(p->ScalingDc32x32)))) {
        return SunxiVeSliceBadValue;
    }

    /* ---- slice segment header ---- */
    if (p->NalUnitType > 21u || (p->NalUnitType > 9u && p->NalUnitType < 16u)) return SunxiVeSliceBadValue;
    if (p->NuhTemporalIdPlus1 == 0u || p->NuhTemporalIdPlus1 > 7u) return SunxiVeSliceBadValue;
    if (p->SliceType > SUNXI_VE_HEVC_SLICE_I) return SunxiVeSliceBadValue;
    if (p->SliceSegmentAddress >= widthCtbs * heightCtbs) return SunxiVeSliceBadValue;
    if (p->FirstSliceSegmentInPic && (p->SliceSegmentAddress != 0u || p->DependentSliceSegment)) {
        return SunxiVeSliceBadValue;
    }
    const bool isB = p->SliceType == SUNXI_VE_HEVC_SLICE_B;
    const bool isI = p->SliceType == SUNXI_VE_HEVC_SLICE_I;
    const uint32_t refs0 = isI ? 0u : p->NumRefIdxL0Active;
    const uint32_t refs1 = isB ? p->NumRefIdxL1Active : 0u;
    if (!isI && (refs0 == 0u || refs0 > SUNXI_VE_HEVC_MAX_REFS)) return SunxiVeSliceBadValue;
    if (isB && (refs1 == 0u || refs1 > SUNXI_VE_HEVC_MAX_REFS)) return SunxiVeSliceBadValue;
    if (p->SliceTemporalMvp && !p->SpsTemporalMvp) return SunxiVeSliceBadValue;
    if (p->SliceTemporalMvp && !isI) {
        const uint32_t colRefs = (isB && !p->CollocatedFromL0) ? refs1 : refs0;
        if (p->CollocatedRefIdx >= colRefs) return SunxiVeSliceBadValue;
    }
    if (p->FiveMinusMaxNumMergeCand > 4u) return SunxiVeSliceBadValue;
    const int sliceQp = 26 + p->InitQpMinus26 + p->SliceQpDelta;
    if (sliceQp < 0 || sliceQp > 51) return SunxiVeSliceBadValue;
    if (!In8(p->SliceCbQpOffset, -12, 12) || !In8(p->SliceCrQpOffset, -12, 12) ||
        p->PpsCbQpOffset + p->SliceCbQpOffset < -12 || p->PpsCbQpOffset + p->SliceCbQpOffset > 12 ||
        p->PpsCrQpOffset + p->SliceCrQpOffset < -12 || p->PpsCrQpOffset + p->SliceCrQpOffset > 12) {
        return SunxiVeSliceBadValue;
    }
    if (!In8(p->SliceBetaOffsetDiv2, -6, 6) || !In8(p->SliceTcOffsetDiv2, -6, 6)) return SunxiVeSliceBadValue;
    if (p->LumaLog2WeightDenom > 7u || p->ChromaLog2WeightDenom > 7u) return SunxiVeSliceBadValue;

    /* ---- tiles / wavefronts ---- */
    if (p->TilesEnabled || p->EntropyCodingSync) {
        if (p->TileStartX > p->TileEndX || p->TileEndX >= widthCtbs ||
            p->TileStartY > p->TileEndY || p->TileEndY >= heightCtbs) {
            return SunxiVeSliceBadValue;
        }
        const uint32_t x = p->SliceSegmentAddress % widthCtbs, y = p->SliceSegmentAddress / widthCtbs;
        if (x < p->TileStartX || x > p->TileEndX || y < p->TileStartY || y > p->TileEndY) return SunxiVeSliceBadValue;
        if (p->NumEntryPoints > SUNXI_VE_HEVC_MAX_ENTRY_POINTS) return SunxiVeSliceUnsupported;
        if (p->NumEntryPoints != 0u) {
            if (desc->EntryPointsPhys == 0ULL) return SunxiVeSliceBadArgument;
            if (!Aligned(desc->EntryPointsPhys)) return SunxiVeSliceBadAlignment;
            if (!Below4G(desc->EntryPointsPhys, 1u)) return SunxiVeSliceAddressAbove4G;
        }
    } else if (p->NumEntryPoints != 0u) {
        return SunxiVeSliceBadValue;
    }

    /* ---- bitstream ---- */
    if (desc->BitstreamPhys == 0ULL || desc->BitstreamBytes < 3u || desc->BitstreamBytes > VE_MAX_BITSTREAM) {
        return SunxiVeSliceBadArgument;
    }
    if (!Aligned(desc->BitstreamPhys)) return SunxiVeSliceBadAlignment;
    if (!Below4G(desc->BitstreamPhys, (uint64_t)desc->BitstreamBytes + SUNXI_VE_HEVC_BITSTREAM_TAIL + 256u)) {
        return SunxiVeSliceAddressAbove4G;
    }
    if (desc->SliceDataBitOffset < 16u || (desc->SliceDataBitOffset & 7u) != 0u ||
        desc->SliceDataBitOffset >= desc->BitstreamBytes * 8u) {
        return SunxiVeSliceBadValue;    /* the NAL header alone is 16 bits */
    }

    /* ---- work memory and output layout ---- */
    if (desc->NeighborPhys == 0ULL) return SunxiVeSliceBadArgument;
    if (!Aligned(desc->NeighborPhys)) return SunxiVeSliceBadAlignment;
    if (!Below4G(desc->NeighborPhys, 1u)) return SunxiVeSliceAddressAbove4G;
    /* PRIMARY_STRIDE: luma in [15:0], chroma (half of it) in [31:16] (cedrus_regs.h:63-64). */
    if ((desc->Pitch & 15u) != 0u || desc->Pitch < AlignUp(p->PicWidth, 16u) || desc->Pitch > 0xFFF0u) {
        return SunxiVeSliceBadValue;
    }
    /* 10-bit: the 2-bit plane behind the NV12 of every frame (10BIT_CONFIGURE [10:0], OFFSET_FIRST_OUT). */
    if (p->BitDepthLumaMinus8 != 0u) {
        const uint32_t nv12 = desc->Pitch * AlignUp(p->PicHeight, 16u) / 2u * 3u;
        if (desc->TwoBitStride < SUNXI_VE_HEVC_TWOBIT_STRIDE(AlignUp(p->PicWidth, 16u)) ||
            desc->TwoBitStride > 0x7E0u || (desc->TwoBitStride & 31u) != 0u ||
            desc->TwoBitOffset < nv12 || !Aligned(desc->TwoBitOffset)) {
            return SunxiVeSliceBadValue;
        }
    } else if (desc->TwoBitOffset != 0u || desc->TwoBitStride != 0u) {
        return SunxiVeSliceBadValue;
    }
    /* The secondary output: P010 of a 10-bit stream, or none. */
    if (desc->SecondaryFormat == SUNXI_VE_HEVC_SECONDARY_P010) {
        if (p->BitDepthLumaMinus8 == 0u) return SunxiVeSliceUnsupported;
        if (desc->SecondaryLumaPhys == 0ULL || desc->SecondaryChromaPhys == 0ULL) return SunxiVeSliceBadArgument;
        if (!Aligned(desc->SecondaryLumaPhys) || !Aligned(desc->SecondaryChromaPhys)) return SunxiVeSliceBadAlignment;
        if (!Below4G(desc->SecondaryLumaPhys, 1u) || !Below4G(desc->SecondaryChromaPhys, 1u)) {
            return SunxiVeSliceAddressAbove4G;
        }
        if ((desc->SecondaryPitch & 15u) != 0u || desc->SecondaryPitch < AlignUp(p->PicWidth, 16u) * 2u ||
            desc->SecondaryPitch > 0xFFF0u) {
            return SunxiVeSliceBadValue;
        }
    } else if (desc->SecondaryFormat != SUNXI_VE_HEVC_SECONDARY_NONE || desc->SecondaryLumaPhys != 0ULL ||
               desc->SecondaryChromaPhys != 0ULL || desc->SecondaryPitch != 0u) {
        return SunxiVeSliceBadValue;
    }

    /* ---- frames: every filled slot, the current one, and every one a list names ---- */
    for (uint32_t i = 0u; i < SUNXI_VE_HEVC_MAX_FRAMES; ++i) {
        const SUNXI_VE_HEVC_FRAME *f = &p->Frames[i];
        if (f->LumaPhys == 0ULL) continue;
        if (f->ChromaPhys == 0ULL || f->MvColPhys == 0ULL) return SunxiVeSliceBadFrame;
        if (!Aligned(f->LumaPhys) || !Aligned(f->ChromaPhys) || !Aligned(f->MvColPhys)) return SunxiVeSliceBadAlignment;
        if (!Below4G(f->LumaPhys, 1u) || !Below4G(f->ChromaPhys, 1u) || !Below4G(f->MvColPhys, 1u)) {
            return SunxiVeSliceAddressAbove4G;
        }
    }
    if (p->Frames[SUNXI_VE_HEVC_CUR_FRAME].LumaPhys == 0ULL) return SunxiVeSliceBadFrame;
    for (uint32_t list = 0u; list < 2u; ++list) {
        const uint32_t n = list == 0u ? refs0 : refs1;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t slot = p->RefPicList[list][i];
            if (slot >= SUNXI_VE_HEVC_MAX_REFS || p->Frames[slot].LumaPhys == 0ULL) return SunxiVeSliceBadFrame;
        }
    }
    return SunxiVeSliceOk;
}

/* Bytes from BitstreamPhys to the end of the last 256-byte block the engine is told the stream lies in. */
static uint64_t BitstreamSpan(const SUNXI_VE_HEVC_SLICE_DESC *desc)
{
    const uint64_t last = (desc->BitstreamPhys + desc->BitstreamBytes + SUNXI_VE_HEVC_BITSTREAM_TAIL - 1u) >> 8;
    return ((last + 1u) << 8) - desc->BitstreamPhys;
}

bool SunxiVeHwHevcSliceFits(const SUNXI_VE_HEVC_SLICE_DESC *desc, const SUNXI_VE_HEVC_SLICE_EXTENTS *ext)
{
    if (!desc || !ext) return false;
    const SUNXI_VE_HEVC_PARAMS *p = &desc->Hevc;
    SUNXI_VE_HEVC_BUFFER_SIZES sz;
    SunxiVeHwHevcBufferSizes(p->PicWidth, p->PicHeight, CtbLog2(p), &sz);

    if (ext->Bitstream < BitstreamSpan(desc)) return false;
    if (ext->Neighbor < sz.NeighborBytes) return false;
    if (p->NumEntryPoints != 0u) {
        const uint64_t entry = p->TilesEnabled ? SUNXI_VE_HEVC_ENTRY_TILE_BYTES : SUNXI_VE_HEVC_ENTRY_WPP_BYTES;
        if (ext->EntryPoints < entry * p->NumEntryPoints) return false;
    }
    const uint64_t luma = (uint64_t)desc->Pitch * sz.LumaRows;
    for (uint32_t i = 0u; i < SUNXI_VE_HEVC_MAX_FRAMES; ++i) {
        if (p->Frames[i].LumaPhys == 0ULL) continue;
        if (ext->Frames[i].Luma < luma || ext->Frames[i].Chroma < luma / 2u || ext->Frames[i].MvCol < sz.MvColBytes) {
            return false;
        }
        /* The 2-bit plane, from LumaPhys on: luma rows then chroma rows. */
        if (desc->TwoBitOffset != 0u &&
            ext->Frames[i].Luma < (uint64_t)desc->TwoBitOffset + (uint64_t)desc->TwoBitStride * sz.LumaRows / 2u * 3u) {
            return false;
        }
    }
    if (desc->SecondaryFormat != SUNXI_VE_HEVC_SECONDARY_NONE) {
        const uint64_t sluma = (uint64_t)desc->SecondaryPitch * sz.LumaRows;
        if (ext->SecondaryLuma < sluma || ext->SecondaryChroma < sluma / 2u) return false;
    }
    return true;
}

/* ---- table memory ---------------------------------------------------------- */

static void SramSeek(const SUNXI_VE_HW_IO *io, uint32_t byteOffset)
{
    Wr(io, SUNXI_VE_HEVC_SRAM_OFFSET, byteOffset);
}

static void SramPut(const SUNXI_VE_HW_IO *io, uint32_t word)
{
    Wr(io, SUNXI_VE_HEVC_SRAM_DATA, word);
}

static uint32_t Bytes4(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3)
{
    return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
}

/* One n x n raster list, column by column, four rows to a word (cedrus_h265.c:293-330). */
static void PutListByColumns(const SUNXI_VE_HW_IO *io, const uint8_t *raster, uint32_t n)
{
    for (uint32_t x = 0u; x < n; ++x) {
        for (uint32_t y = 0u; y < n; y += 4u) {
            SramPut(io, Bytes4(raster[y * n + x], raster[(y + 1u) * n + x], raster[(y + 2u) * n + x],
                               raster[(y + 3u) * n + x]));
        }
    }
}

/* DC coefficients, then the lists: 8x8, 32x32, 16x16, 4x4 (cedrus_h265.c:270-331). */
static void WriteScalingLists(const SUNXI_VE_HW_IO *io, const SUNXI_VE_HEVC_PARAMS *p)
{
    Wr(io, SUNXI_VE_HEVC_SCALING_DC0,
       Bytes4(p->ScalingDc16x16[0], p->ScalingDc16x16[1], p->ScalingDc32x32[0], p->ScalingDc32x32[1]));
    Wr(io, SUNXI_VE_HEVC_SCALING_DC1,
       Bytes4(p->ScalingDc16x16[2], p->ScalingDc16x16[3], p->ScalingDc16x16[4], p->ScalingDc16x16[5]));
    SramSeek(io, SUNXI_VE_HEVC_SRAM_SCALING);
    for (uint32_t i = 0u; i < 6u; ++i) PutListByColumns(io, p->Scaling8x8[i], 8u);
    for (uint32_t i = 0u; i < 2u; ++i) PutListByColumns(io, p->Scaling32x32[i], 8u);
    for (uint32_t i = 0u; i < 6u; ++i) PutListByColumns(io, p->Scaling16x16[i], 8u);
    for (uint32_t i = 0u; i < 6u; ++i) PutListByColumns(io, p->Scaling4x4[i], 4u);
}

/* Six words a slot (cedrus_h265.c:30-37, 115-150): frames are never field pictures here. */
static void WriteFrame(const SUNXI_VE_HW_IO *io, uint32_t slot, const SUNXI_VE_HEVC_FRAME *f)
{
    SramSeek(io, SUNXI_VE_HEVC_SRAM_FRAMES + SUNXI_VE_HEVC_SRAM_FRAME_BYTES * slot);
    SramPut(io, (uint32_t)f->PicOrderCnt);
    SramPut(io, (uint32_t)f->PicOrderCnt);
    SramPut(io, (uint32_t)(f->MvColPhys >> 8));
    SramPut(io, (uint32_t)(f->MvColPhys >> 8));
    SramPut(io, (uint32_t)(f->LumaPhys >> 8));
    SramPut(io, (uint32_t)(f->ChromaPhys >> 8));
}

/* Four slots a word, long-term references marked (cedrus_h265.c:172-200). */
static void WriteRefList(const SUNXI_VE_HW_IO *io, uint32_t sramOffset, const SUNXI_VE_HEVC_PARAMS *p,
                         const uint8_t *list, uint32_t count)
{
    uint8_t v[SUNXI_VE_HEVC_MAX_REFS] = { 0 };
    for (uint32_t i = 0u; i < count; ++i) {
        v[i] = list[i];
        if (p->Frames[list[i]].LongTerm) v[i] |= SUNXI_VE_HEVC_REF_LONG_TERM;
    }
    SramSeek(io, sramOffset);
    for (uint32_t i = 0u; i < count; i += 4u) SramPut(io, Bytes4(v[i], v[i + 1u], v[i + 2u], v[i + 3u]));
}

/* Luma two references a word, chroma one (cedrus_h265.c:202-238). */
static void WriteWeights(const SUNXI_VE_HW_IO *io, const SUNXI_VE_HEVC_PARAMS *p, uint32_t list, uint32_t count,
                         uint32_t lumaOffset, uint32_t chromaOffset)
{
    const SUNXI_VE_HEVC_WEIGHT *l = p->LumaWeight[list];
    SramSeek(io, lumaOffset);
    for (uint32_t i = 0u; i < count; i += 2u) {
        const bool second = i + 1u < count;
        SramPut(io, Bytes4((uint8_t)l[i].DeltaWeight, (uint8_t)l[i].Offset,
                           second ? (uint8_t)l[i + 1u].DeltaWeight : 0u, second ? (uint8_t)l[i + 1u].Offset : 0u));
    }
    SramSeek(io, chromaOffset);
    for (uint32_t i = 0u; i < count; ++i) {
        const SUNXI_VE_HEVC_WEIGHT *c = p->ChromaWeight[list][i];
        SramPut(io, Bytes4((uint8_t)c[0].DeltaWeight, (uint8_t)c[0].Offset, (uint8_t)c[1].DeltaWeight,
                           (uint8_t)c[1].Offset));
    }
}

static bool WaitBitReader(const SUNXI_VE_HW_IO *io)
{
    for (uint32_t i = 0u; i < VE_BUSY_POLLS; ++i) {
        if ((Rd(io, SUNXI_VE_HEVC_STATUS) & SUNXI_VE_HEVC_STAT_VLD_BUSY) == 0u) return true;
    }
    return false;
}

/* Flushes count bits from the bit reader, at most 32 a trigger. */
static bool SkipBits(const SUNXI_VE_HW_IO *io, uint32_t count)
{
    for (uint32_t left = count; left != 0u;) {
        const uint32_t n = left > 32u ? 32u : left;
        Wr(io, SUNXI_VE_HEVC_TRIGGER, SUNXI_VE_HEVC_TRIG_FLUSH_BITS | (n << 8));
        if (!WaitBitReader(io)) return false;
        left -= n;
    }
    return true;
}

/* NoBackwardPredFlag: no reference of the slice's lists follows the current picture (8.5.3.2.2). */
static bool NoBackwardPred(const SUNXI_VE_HEVC_PARAMS *p, uint32_t refs0, uint32_t refs1)
{
    const int32_t cur = p->Frames[SUNXI_VE_HEVC_CUR_FRAME].PicOrderCnt;
    for (uint32_t i = 0u; i < refs0; ++i)
        if (p->Frames[p->RefPicList[0][i]].PicOrderCnt > cur) return false;
    for (uint32_t i = 0u; i < refs1; ++i)
        if (p->Frames[p->RefPicList[1][i]].PicOrderCnt > cur) return false;
    return true;
}

bool SunxiVeHwHevcStartSlice(const SUNXI_VE_HW_IO *io, uint32_t quirks, const SUNXI_VE_HEVC_SLICE_DESC *desc)
{
    if (!io || !io->Read32 || !io->Write32 || !desc) return false;
    const SUNXI_VE_HEVC_PARAMS *p = &desc->Hevc;
    const bool isB = p->SliceType == SUNXI_VE_HEVC_SLICE_B;
    const bool isI = p->SliceType == SUNXI_VE_HEVC_SLICE_I;
    const uint32_t refs0 = isI ? 0u : p->NumRefIdxL0Active;
    const uint32_t refs1 = isB ? p->NumRefIdxL1Active : 0u;
    const uint32_t ctbLog2 = CtbLog2(p);
    const uint32_t widthCtbs = DivUp(p->PicWidth, 1u << ctbLog2);
    SUNXI_VE_HEVC_BUFFER_SIZES sz;
    SunxiVeHwHevcBufferSizes(p->PicWidth, p->PicHeight, ctbLog2, &sz);

    /* ---- engine (cedrus_hw.c:34-72) and output, untiled NV12 (cedrus_hw.c:79-110) ---- */
    Wr(io, SUNXI_VE_MODE, HevcMode(quirks, p->PicWidth));
    Wr(io, SUNXI_VE_BUF_CTRL, Rd(io, SUNXI_VE_BUF_CTRL) & ~SUNXI_VE_BUF_CTRL_MASK);   /* line buffers inside */
    Wr(io, SUNXI_VE_PRIMARY_OUT_FMT,
       (Rd(io, SUNXI_VE_PRIMARY_OUT_FMT) & ~SUNXI_VE_PRIMARY_OUT_FMT_MASK) | SUNXI_VE_PRIMARY_OUT_FMT_NV12);
    Wr(io, SUNXI_VE_PRIMARY_CHROMA_LEN, desc->Pitch * sz.LumaRows / 4u);
    Wr(io, SUNXI_VE_PRIMARY_STRIDE, Field(desc->Pitch, 15u, 0u) | Field(desc->Pitch / 2u, 31u, 16u));
    if ((quirks & SUNXI_VE_QUIRK_KEEP_SDROT) == 0u) {
        Wr(io, SUNXI_VE_HEVC_SDRT_CTRL, 0u);
        Wr(io, SUNXI_VE_HEVC_SDRT_LUMA, 0u);
        Wr(io, SUNXI_VE_HEVC_SDRT_CHROMA, 0u);
    }
    /* 10-bit: where the 2-bit plane of every frame starts, its stride (cedrus_h265.c:816-826). */
    uint32_t tenBit = 0u;
    if (p->BitDepthLumaMinus8 != 0u) tenBit = SUNXI_VE_HEVC_10BIT_FIRST_STRIDE(desc->TwoBitStride);
    /*
     * The secondary output (P010): as the vendor library's HevcSetOutputConfigReg
     * (docs/dxva-d3d12-plan.md §22) and the MPEG paths' rotate/scale output
     * (ve_hw_mpeg4.c): FUNC_CTRL bit 9, no rotation or scaling, the
     * addresses >> 8, the top-level format and stride; P010 in 10BIT_CONFIGURE.
     */
    if (desc->SecondaryFormat == SUNXI_VE_HEVC_SECONDARY_P010) {
        const uint32_t chromaLen = desc->SecondaryPitch * sz.LumaRows / 4u;
        Wr(io, SUNXI_VE_PRIMARY_OUT_FMT, (Rd(io, SUNXI_VE_PRIMARY_OUT_FMT) & ~(SUNXI_VE_PRIMARY_OUT_FMT_MASK | 7u)) |
                                             SUNXI_VE_PRIMARY_OUT_FMT_NV12 | SUNXI_VE_SECONDARY_OUT_FMT_NV12);
        Wr(io, SUNXI_VE_SECONDARY_OUT, SUNXI_VE_SECONDARY_OUT_EXT | (chromaLen & 0x0FFFFFFFu));
        Wr(io, SUNXI_VE_SECONDARY_STRIDE, Field(desc->SecondaryPitch, 15u, 0u) | Field(desc->SecondaryPitch / 2u, 31u, 16u));
        Wr(io, SUNXI_VE_HEVC_SDRT_CTRL, 0u);
        Wr(io, SUNXI_VE_HEVC_SDRT_LUMA, (uint32_t)(desc->SecondaryLumaPhys >> 8));
        Wr(io, SUNXI_VE_HEVC_SDRT_CHROMA, (uint32_t)(desc->SecondaryChromaPhys >> 8));
        tenBit |= SUNXI_VE_HEVC_10BIT_SECOND_P010;
    }
    Wr(io, SUNXI_VE_HEVC_OFFSET_FIRST_OUT, desc->TwoBitOffset);
    Wr(io, SUNXI_VE_HEVC_10BIT_CONFIGURE, tenBit);
    Wr(io, SUNXI_VE_HEVC_LOW_ADDR, 0u);

    /* ---- bitstream (cedrus_h265.c:490-509): the whole NAL unit ---- */
    const uint64_t bs = desc->BitstreamPhys;
    Wr(io, SUNXI_VE_HEVC_BITS_OFFSET, 0u);
    Wr(io, SUNXI_VE_HEVC_BITS_LEN, desc->BitstreamBytes * 8u);
    Wr(io, SUNXI_VE_HEVC_BITS_ADDR,
       Field((uint32_t)(bs >> 8), 27u, 0u) | SUNXI_VE_HEVC_BITS_VALID | SUNXI_VE_HEVC_BITS_LAST | SUNXI_VE_HEVC_BITS_FIRST);
    Wr(io, SUNXI_VE_HEVC_BITS_END_ADDR, (uint32_t)((bs + BitstreamSpan(desc) - 1u) >> 8));

    /* ---- where the slice segment starts (cedrus_h265.c:511-528) ---- */
    const uint32_t ctbX = p->SliceSegmentAddress % widthCtbs, ctbY = p->SliceSegmentAddress / widthCtbs;
    Wr(io, SUNXI_VE_HEVC_CTB_ADDR, Field(ctbY, 25u, 16u) | Field(ctbX, 9u, 0u));
    if (p->TilesEnabled || p->EntropyCodingSync) {
        Wr(io, SUNXI_VE_HEVC_TILE_START_CTB, ((uint32_t)p->TileStartY << 16) | p->TileStartX);
        Wr(io, SUNXI_VE_HEVC_TILE_END_CTB, ((uint32_t)p->TileEndY << 16) | p->TileEndX);
    } else {
        Wr(io, SUNXI_VE_HEVC_TILE_START_CTB, 0u);
        Wr(io, SUNXI_VE_HEVC_TILE_END_CTB, 0u);
    }
    if (p->FirstSliceSegmentInPic) Wr(io, SUNXI_VE_HEVC_CTB_NUM, 0u);

    /*
     * ---- bit reader to the END of the slice header (cedrus_h265.c:530-557) ----
     * The engine wants to start before byte_alignment() and consumes the
     * "1 + zeros" itself: up to the last byte before slice_segment_data(),
     * look at it, and skip only the slice-header bits it holds (the bits
     * above its lowest set bit). Started at slice_segment_data() itself, the
     * A733 failed every slice at CTB 0 (A7Z, VE 22.0.0.19, all streams).
     */
    Wr(io, SUNXI_VE_HEVC_TRIGGER, SUNXI_VE_HEVC_TRIG_INIT_SWDEC);
    if (!SkipBits(io, desc->SliceDataBitOffset - 8u)) return false;
    Wr(io, SUNXI_VE_HEVC_TRIGGER, SUNXI_VE_HEVC_TRIG_SHOW_BITS | (8u << 8));
    if (!WaitBitReader(io)) return false;
    const uint32_t padding = Rd(io, SUNXI_VE_HEVC_BITS_READ) & 0xFFu;
    if (padding == 0u) return false;                /* byte_alignment() has a one */
    uint32_t alignBits = 1u;                        /* the one ... */
    while ((padding & (1u << (alignBits - 1u))) == 0u) ++alignBits;   /* ... and the zeros below it */
    if (!SkipBits(io, 8u - alignBits)) return false;

    /* ---- parameter sets (cedrus_h265.c:559-666) ---- */
    Wr(io, SUNXI_VE_HEVC_NAL_HDR, Field(p->NuhTemporalIdPlus1, 8u, 6u) | Field(p->NalUnitType, 5u, 0u));
    Wr(io, SUNXI_VE_HEVC_SPS,
       Flag(p->StrongIntraSmoothing, SUNXI_VE_HEVC_SPS_STRONG_INTRA_SMOOTHING) |
       Flag(p->SpsTemporalMvp, SUNXI_VE_HEVC_SPS_TEMPORAL_MVP) |
       Flag(p->SaoEnabled, SUNXI_VE_HEVC_SPS_SAO) |
       Flag(p->AmpEnabled, SUNXI_VE_HEVC_SPS_AMP) |
       Field(p->MaxTransformHierarchyDepthIntra, 22u, 20u) |
       Field(p->MaxTransformHierarchyDepthInter, 19u, 17u) |
       Field(p->Log2DiffMaxMinTbSize, 16u, 15u) |
       Field(p->Log2MinTbSizeMinus2, 14u, 13u) |
       Field(p->Log2DiffMaxMinCbSize, 12u, 11u) |
       Field(p->Log2MinCbSizeMinus3, 10u, 9u) |
       Field(p->BitDepthChromaMinus8, 8u, 6u) |
       Field(p->BitDepthLumaMinus8, 5u, 3u) |
       Field(p->ChromaFormatIdc, 1u, 0u));
    Wr(io, SUNXI_VE_HEVC_PCM_CTRL,
       Flag(p->PcmEnabled, SUNXI_VE_HEVC_PCM_ENABLED) |
       Flag(p->PcmLoopFilterDisabled, SUNXI_VE_HEVC_PCM_LOOP_FILTER_DISABLED) |
       Field(p->Log2DiffMaxMinPcmCbSize, 11u, 10u) |
       Field(p->Log2MinPcmCbSizeMinus3, 9u, 8u) |
       Field(p->PcmBitDepthChromaMinus1, 7u, 4u) |
       Field(p->PcmBitDepthLumaMinus1, 3u, 0u));
    Wr(io, SUNXI_VE_HEVC_PPS_CTRL0,
       Field((uint32_t)(int32_t)p->PpsCrQpOffset, 29u, 24u) |
       Field((uint32_t)(int32_t)p->PpsCbQpOffset, 21u, 16u) |
       Field((uint32_t)(int32_t)p->InitQpMinus26, 14u, 8u) |
       Field(p->DiffCuQpDeltaDepth, 5u, 4u) |
       Flag(p->CuQpDeltaEnabled, SUNXI_VE_HEVC_PPS0_CU_QP_DELTA) |
       Flag(p->TransformSkip, SUNXI_VE_HEVC_PPS0_TRANSFORM_SKIP) |
       Flag(p->ConstrainedIntraPred, SUNXI_VE_HEVC_PPS0_CONSTRAINED_INTRA) |
       Flag(p->SignDataHiding, SUNXI_VE_HEVC_PPS0_SIGN_DATA_HIDING));
    Wr(io, SUNXI_VE_HEVC_PPS_CTRL1,
       Field(p->Log2ParallelMergeLevelMinus2, 10u, 8u) |
       Flag(p->PpsLoopFilterAcrossSlices, SUNXI_VE_HEVC_PPS1_LF_ACROSS_SLICES) |
       Flag(p->LoopFilterAcrossTiles, SUNXI_VE_HEVC_PPS1_LF_ACROSS_TILES) |
       Flag(p->EntropyCodingSync, SUNXI_VE_HEVC_PPS1_ENTROPY_SYNC) |
       Flag(p->TilesEnabled, SUNXI_VE_HEVC_PPS1_TILES) |
       Flag(p->TransquantBypass, SUNXI_VE_HEVC_PPS1_TRANSQUANT_BYPASS) |
       Flag(p->WeightedBipred, SUNXI_VE_HEVC_PPS1_WEIGHTED_BIPRED) |
       Flag(p->WeightedPred, SUNXI_VE_HEVC_PPS1_WEIGHTED_PRED));

    /* ---- slice segment header (cedrus_h265.c:668-746) ---- */
    Wr(io, SUNXI_VE_HEVC_SLICE_HDR0,
       Field(0u, 29u, 28u) |                                    /* a frame */
       Field(p->FiveMinusMaxNumMergeCand, 26u, 24u) |
       Field(refs1 ? refs1 - 1u : 0u, 23u, 20u) |
       Field(refs0 ? refs0 - 1u : 0u, 19u, 16u) |
       Field(p->CollocatedRefIdx, 15u, 12u) |
       Field(0u, 5u, 4u) |                                      /* colour_plane_id */
       Field(p->SliceType, 3u, 2u) |
       Flag(p->CollocatedFromL0, SUNXI_VE_HEVC_SLICE0_COLLOCATED_FROM_L0) |
       Flag(p->CabacInit, SUNXI_VE_HEVC_SLICE0_CABAC_INIT) |
       Flag(p->MvdL1Zero, SUNXI_VE_HEVC_SLICE0_MVD_L1_ZERO) |
       Flag(p->SliceSaoChroma, SUNXI_VE_HEVC_SLICE0_SAO_CHROMA) |
       Flag(p->SliceSaoLuma, SUNXI_VE_HEVC_SLICE0_SAO_LUMA) |
       Flag(p->SliceTemporalMvp, SUNXI_VE_HEVC_SLICE0_TEMPORAL_MVP) |
       Flag(p->DependentSliceSegment, SUNXI_VE_HEVC_SLICE0_DEPENDENT) |
       Flag(p->FirstSliceSegmentInPic, SUNXI_VE_HEVC_SLICE0_FIRST_IN_PIC));
    Wr(io, SUNXI_VE_HEVC_SLICE_HDR1,
       Field((uint32_t)(int32_t)p->SliceTcOffsetDiv2, 31u, 28u) |
       Field((uint32_t)(int32_t)p->SliceBetaOffsetDiv2, 27u, 24u) |
       Flag(p->SliceDeblockingFilterDisabled, SUNXI_VE_HEVC_SLICE1_DEBLOCKING_DISABLED) |
       Flag(p->SliceLoopFilterAcrossSlices, SUNXI_VE_HEVC_SLICE1_LF_ACROSS_SLICES) |
       ((!isI && NoBackwardPred(p, refs0, refs1)) ? SUNXI_VE_HEVC_SLICE1_NO_BACKWARD_PRED : 0u) |
       Field((uint32_t)(int32_t)p->SliceCrQpOffset, 20u, 16u) |
       Field((uint32_t)(int32_t)p->SliceCbQpOffset, 12u, 8u) |
       Field((uint32_t)(int32_t)p->SliceQpDelta, 6u, 0u));
    Wr(io, SUNXI_VE_HEVC_SLICE_HDR2,
       Field(p->NumEntryPoints, 21u, 8u) |
       Field(p->ChromaLog2WeightDenom, 6u, 4u) |
       Field(p->LumaLog2WeightDenom, 2u, 0u));
    Wr(io, SUNXI_VE_HEVC_ENTRY_POINT_ADDR, (uint32_t)(desc->EntryPointsPhys >> 8));
    Wr(io, SUNXI_VE_HEVC_PIC_SIZE, Field(p->PicWidth, 13u, 0u) | Field(p->PicHeight, 29u, 16u));

    /* ---- scaling lists (cedrus_h265.c:748-756) ---- */
    if (p->ScalingListEnabled) {
        WriteScalingLists(io, p);
        Wr(io, SUNXI_VE_HEVC_SCALING_LIST_CTRL0, SUNXI_VE_HEVC_SCALING_FROM_SRAM);
    } else {
        Wr(io, SUNXI_VE_HEVC_SCALING_LIST_CTRL0, SUNXI_VE_HEVC_SCALING_FLAT);
    }

    /* ---- memory, frames, lists, weights (cedrus_h265.c:758-814) ---- */
    Wr(io, SUNXI_VE_HEVC_NEIGHBOR_ADDR, (uint32_t)(desc->NeighborPhys >> 8));
    for (uint32_t i = 0u; i < SUNXI_VE_HEVC_MAX_FRAMES; ++i) {
        if (p->Frames[i].LumaPhys != 0ULL) WriteFrame(io, i, &p->Frames[i]);
    }
    Wr(io, SUNXI_VE_HEVC_OUTPUT_FRAME_IDX, SUNXI_VE_HEVC_CUR_FRAME);
    if (!isI) {
        WriteRefList(io, SUNXI_VE_HEVC_SRAM_REF_LIST0, p, p->RefPicList[0], refs0);
        if (p->WeightedPred || p->WeightedBipred) {
            WriteWeights(io, p, 0u, refs0, SUNXI_VE_HEVC_SRAM_WEIGHT_LUMA_L0, SUNXI_VE_HEVC_SRAM_WEIGHT_CHROMA_L0);
        }
    }
    if (isB) {
        WriteRefList(io, SUNXI_VE_HEVC_SRAM_REF_LIST1, p, p->RefPicList[1], refs1);
        if (p->WeightedBipred) {
            WriteWeights(io, p, 1u, refs1, SUNXI_VE_HEVC_SRAM_WEIGHT_LUMA_L1, SUNXI_VE_HEVC_SRAM_WEIGHT_CHROMA_L1);
        }
    }

    /* ---- go: nothing pending, interrupts on (cedrus_h265.c:829), decode (cedrus_h265.c:902) ---- */
    Wr(io, SUNXI_VE_HEVC_STATUS, SUNXI_VE_HEVC_STAT_INT_MASK);
    Wr(io, SUNXI_VE_HEVC_CTRL, SUNXI_VE_HEVC_CTRL_IRQ_MASK |
                                   (desc->SecondaryFormat != SUNXI_VE_HEVC_SECONDARY_NONE ? SUNXI_VE_HEVC_CTRL_SECONDARY_OUT : 0u));
    Wr(io, SUNXI_VE_HEVC_TRIGGER, SUNXI_VE_HEVC_TRIG_DEC_SLICE);
    return true;
}

/* cedrus_h265_irq_status / _irq_disable / _irq_clear (cedrus_h265.c:57-88). */
uint32_t SunxiVeHwHevcAckIrq(const SUNXI_VE_HW_IO *io)
{
    if (!io || !io->Read32 || !io->Write32) return 0u;
    const uint32_t hit = Rd(io, SUNXI_VE_HEVC_STATUS) & SUNXI_VE_HEVC_STAT_INT_MASK;
    if (hit == 0u) return 0u;
    Wr(io, SUNXI_VE_HEVC_CTRL, Rd(io, SUNXI_VE_HEVC_CTRL) & ~SUNXI_VE_HEVC_CTRL_IRQ_MASK);
    Wr(io, SUNXI_VE_HEVC_STATUS, SUNXI_VE_HEVC_STAT_INT_MASK);
    return hit;
}

uint32_t SunxiVeHwHevcDecodedCtbs(const SUNXI_VE_HW_IO *io)
{
    if (!io || !io->Read32) return 0u;
    return Rd(io, SUNXI_VE_HEVC_CTB_NUM);
}

void SunxiVeHwHevcQuiesce(const SUNXI_VE_HW_IO *io)
{
    if (!io || !io->Read32 || !io->Write32) return;
    Wr(io, SUNXI_VE_MODE, (Rd(io, SUNXI_VE_MODE) & ~SUNXI_VE_MODE_ENGINE_MASK) | SUNXI_VE_MODE_ENGINE_HEVC);
    Wr(io, SUNXI_VE_HEVC_CTRL, Rd(io, SUNXI_VE_HEVC_CTRL) & ~SUNXI_VE_HEVC_CTRL_IRQ_MASK);
    Wr(io, SUNXI_VE_HEVC_STATUS, SUNXI_VE_HEVC_STAT_INT_MASK);
}
