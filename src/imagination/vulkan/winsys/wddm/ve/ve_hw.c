/* SPDX-License-Identifier: MIT */
#include "ve_hw.h"

/* Reads of STATUS while the engine's bit reader works; it answers within a few. */
#define VE_BUSY_POLLS       10000u
#define VE_MAX_BITSTREAM    (32u * 1024u * 1024u)
#define VE_ADDR_LIMIT       0x100000000ULL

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

static uint32_t Max32(uint32_t a, uint32_t b)
{
    return a > b ? a : b;
}

/* Rows of macroblocks of a whole frame. */
static uint32_t FrameHeightInMbs(const SUNXI_VE_H264_PARAMS *p)
{
    return (uint32_t)p->PicHeightInMapUnits * (p->FrameMbsOnly ? 1u : 2u);
}

static uint32_t ModeValue(uint32_t quirks, uint32_t picWidth)
{
    uint32_t mode = SUNXI_VE_MODE_ENGINE_H264 | SUNXI_VE_MODE_DDR_BW_128 | SUNXI_VE_MODE_REC_WR_2MB;
    if (picWidth > 2048u) mode |= SUNXI_VE_MODE_WIDTH_OVER_2048;
    if (picWidth > 4095u) mode |= SUNXI_VE_MODE_WIDTH_4096;
    if (quirks & SUNXI_VE_QUIRK_MODE_BIT10) mode |= SUNXI_VE_MODE_BIT10;
    return mode;
}

uint64_t SunxiVeHwReadVersion(const SUNXI_VE_HW_IO *io)
{
    if (!io || !io->Read32) return 0ULL;

    /* Old parts put the chip id (0x16xx, 0x17xx) into the top half of one register. */
    const uint32_t old = Rd(io, SUNXI_VE_VERSION);
    const uint32_t chip = old >> 16;
    if (old != 0x16670040u && chip >= 0x1600u && chip <= 0x17FFu) return chip;

    const uint32_t dec = Rd(io, SUNXI_VE_DEC_IP_VERSION) & 0x000FFFFFu;
    const uint32_t enc = Rd(io, SUNXI_VE_ENC_IP_VERSION) & 0x000FFFFFu;
    if ((dec == 0u && enc == 0u) || (dec == 0x000FFFFFu && enc == 0x000FFFFFu)) return 0ULL;
    return ((uint64_t)dec << 32) | enc;
}

void SunxiVeHwReset(const SUNXI_VE_HW_IO *io, uint32_t quirks, uint32_t picWidth)
{
    SunxiVeHwResetEngine(io, quirks, picWidth, SUNXI_VE_MODE_ENGINE_H264);
}

void SunxiVeHwResetEngine(const SUNXI_VE_HW_IO *io, uint32_t quirks, uint32_t picWidth, uint32_t engine)
{
    if (!io || !io->Read32 || !io->Write32) return;
    if (engine > SUNXI_VE_MODE_ENGINE_MASK || engine == SUNXI_VE_MODE_ENGINE_OFF) engine = SUNXI_VE_MODE_ENGINE_H264;

    if (quirks & SUNXI_VE_QUIRK_VCU_PULSE) {
        const uint32_t vcu = Rd(io, SUNXI_VE_VCU_CTRL);
        Wr(io, SUNXI_VE_VCU_CTRL, vcu | SUNXI_VE_VCU_CTRL_PULSE);
        Wr(io, SUNXI_VE_VCU_CTRL, vcu & ~SUNXI_VE_VCU_CTRL_PULSE);
    }

    /*
     * Engine off, a pulse on the decoder's reset bit, engine on again: the
     * engine of the codec about to run, as the vendor's VeReset enables the
     * decoder of the stream's codec type (enableDecoder, notes h264 §5)
     * rather than switching VE_MODE[3:0] afterwards.
     */
    Wr(io, SUNXI_VE_MODE, (Rd(io, SUNXI_VE_MODE) & ~SUNXI_VE_MODE_ENGINE_MASK) | SUNXI_VE_MODE_ENGINE_OFF);
    const uint32_t rst = Rd(io, SUNXI_VE_RESET);
    Wr(io, SUNXI_VE_RESET, rst | SUNXI_VE_RESET_DECODER);
    Wr(io, SUNXI_VE_RESET, rst & ~SUNXI_VE_RESET_DECODER);
    Wr(io, SUNXI_VE_MODE, (ModeValue(quirks, picWidth) & ~SUNXI_VE_MODE_ENGINE_MASK) | engine);

    /* What the reset bit leaves alone: output format and the line buffer setup. */
    Wr(io, SUNXI_VE_TOP_1C, Rd(io, SUNXI_VE_TOP_1C) & ~(1u << 8));
    Wr(io, SUNXI_VE_PRIMARY_CHROMA_LEN, 0u);
    Wr(io, SUNXI_VE_PRIMARY_STRIDE, 0u);
    Wr(io, SUNXI_VE_CHROMA_LEN, 0u);
    Wr(io, SUNXI_VE_SECONDARY_OUT, 0u);
    Wr(io, SUNXI_VE_PRIMARY_OUT_FMT, Rd(io, SUNXI_VE_PRIMARY_OUT_FMT) & ~SUNXI_VE_PRIMARY_OUT_CLEAR);
    Wr(io, SUNXI_VE_BUF_CTRL, Rd(io, SUNXI_VE_BUF_CTRL) & ~SUNXI_VE_BUF_CTRL_MASK);
    Wr(io, SUNXI_VE_DBLK_BUF, 0u);

    /* Interrupts off, nothing pending. */
    Wr(io, SUNXI_VE_H264_CTRL, (quirks & SUNXI_VE_QUIRK_CTRL_BIT10) ? SUNXI_VE_H264_CTRL_BIT10 : 0u);
    Wr(io, SUNXI_VE_H264_STATUS, SUNXI_VE_H264_STAT_INT_MASK);
}

void SunxiVeHwH264BufferSizes(
    uint32_t picWidthInMbs, uint32_t picHeightInMapUnits, bool frameMbsOnly, bool direct8x8Inference,
    SUNXI_VE_H264_BUFFER_SIZES *out)
{
    if (!out) return;
    const uint32_t width = picWidthInMbs * 16u;
    const uint32_t rows = picHeightInMapUnits * (frameMbsOnly ? 1u : 2u);

    /*
     * The larger of what the vendor library and Cedrus allocate for each
     * (they agree to within a constant). 18 = the slots of the frame list.
     */
    const uint32_t picInfo = (width > 2048u)
        ? rows * 128u + SUNXI_VE_H264_MAX_FRAMES * 0x4000u
        : rows * 64u + SUNXI_VE_H264_MAX_FRAMES * 0x1000u;
    out->PicInfoBytes = AlignUp(Max32(picInfo, 0x20800u), 0x1000u);
    out->NeighborBytes = 0x8000u;
    out->DeblockBytes = AlignUp(Max32(0x1740u + picWidthInMbs * 192u, AlignUp(width, 32u) * 12u), 0x1000u);
    out->IntraPredBytes = AlignUp(Max32(0x13B0u + picWidthInMbs * 80u, AlignUp(width, 64u) * 10u), 0x1000u);
    out->MvColFieldBytes = AlignUp(((rows + 1u) / 2u) * picWidthInMbs * (direct8x8Inference ? 32u : 64u), 1024u);
}

/* An address the engine can be given, with room for bytes behind it. */
static bool Below4G(uint64_t phys, uint64_t bytes)
{
    return phys < VE_ADDR_LIMIT && bytes <= VE_ADDR_LIMIT - phys;
}

static bool InRange8(int8_t v, int8_t lo, int8_t hi)
{
    return v >= lo && v <= hi;
}

uint32_t SunxiVeHwSlicePitch(const SUNXI_VE_SLICE_DESC *desc)
{
    if (!desc) return 0u;
    const uint32_t width = (uint32_t)desc->H264.PicWidthInMbs * 16u;
    if (desc->Pitch == 0u) return width;
    if ((desc->Pitch & 15u) != 0u || desc->Pitch < width || desc->Pitch > 0xFFF0u) return 0u;
    return desc->Pitch;
}

SUNXI_VE_SLICE_CHECK SunxiVeHwCheckSlice(const SUNXI_VE_SLICE_DESC *desc)
{
    if (!desc) return SunxiVeSliceBadArgument;
    if (desc->Codec != SunxiVeCodecH264) return SunxiVeSliceUnsupported;
    const SUNXI_VE_H264_PARAMS *p = &desc->H264;

    /* size and kind of stream */
    if (p->PicWidthInMbs == 0u || p->PicWidthInMbs > 256u ||
        p->PicHeightInMapUnits == 0u || p->PicHeightInMapUnits > 256u) {
        return SunxiVeSliceUnsupported;
    }
    if (p->ChromaFormatIdc != 1u || p->SliceType > 2u) return SunxiVeSliceUnsupported;
    const uint32_t frameRows = FrameHeightInMbs(p);
    if (frameRows > 256u) return SunxiVeSliceUnsupported;
    const uint32_t width = (uint32_t)p->PicWidthInMbs * 16u;
    if (desc->Reserved != 0u) return SunxiVeSliceBadArgument;
    if (SunxiVeHwSlicePitch(desc) == 0u) return SunxiVeSliceBadValue;

    /* bitstream */
    if (desc->BitstreamPhys == 0ULL || desc->BitstreamBytes == 0u || desc->BitstreamBytes > VE_MAX_BITSTREAM) {
        return SunxiVeSliceBadArgument;
    }
    if ((desc->BitstreamPhys & 0xFULL) != 0ULL) return SunxiVeSliceBadAlignment;
    if (!Below4G(desc->BitstreamPhys, (uint64_t)desc->BitstreamBytes + 1u)) return SunxiVeSliceAddressAbove4G;
    if (desc->SliceDataBitOffset < 8u || desc->SliceDataBitOffset >= desc->BitstreamBytes * 8u) {
        return SunxiVeSliceBadValue;    /* the NAL header alone is 8 bits */
    }

    /* work memory */
    if (desc->PicInfoPhys == 0ULL || desc->NeighborPhys == 0ULL) return SunxiVeSliceBadArgument;
    if ((desc->NeighborPhys & 0x3FFFULL) != 0ULL) return SunxiVeSliceBadAlignment;
    if (width > 2048u && (desc->DeblockPhys == 0ULL || desc->IntraPredPhys == 0ULL)) return SunxiVeSliceBadArgument;
    if (!Below4G(desc->PicInfoPhys, 1u) || !Below4G(desc->NeighborPhys, 1u) ||
        !Below4G(desc->DeblockPhys, 1u) || !Below4G(desc->IntraPredPhys, 1u)) {
        return SunxiVeSliceAddressAbove4G;
    }

    /* syntax elements: each is packed into a bit field below */
    if (p->FrameMbsOnly && (p->MbAdaptiveFrameField || p->FieldPic)) return SunxiVeSliceBadValue;
    if (p->BottomField && !p->FieldPic) return SunxiVeSliceBadValue;
    if (p->WeightedBipredIdc > 2u || p->CabacInitIdc > 2u || p->DisableDeblockingFilterIdc > 2u ||
        p->SliceQp > 51u || p->LumaLog2WeightDenom > 7u || p->ChromaLog2WeightDenom > 7u) {
        return SunxiVeSliceBadValue;
    }
    if (!InRange8(p->ChromaQpIndexOffset, -12, 12) || !InRange8(p->SecondChromaQpIndexOffset, -12, 12) ||
        !InRange8(p->SliceAlphaC0OffsetDiv2, -6, 6) || !InRange8(p->SliceBetaOffsetDiv2, -6, 6)) {
        return SunxiVeSliceBadValue;
    }
    if (p->NumRefIdxL0DefaultActive == 0u || p->NumRefIdxL0DefaultActive > SUNXI_VE_H264_MAX_REFS ||
        p->NumRefIdxL1DefaultActive == 0u || p->NumRefIdxL1DefaultActive > SUNXI_VE_H264_MAX_REFS) {
        return SunxiVeSliceBadValue;
    }
    const uint32_t picRows = p->FieldPic ? frameRows / 2u : frameRows;
    if (p->FirstMbInSlice >= (uint32_t)p->PicWidthInMbs * picRows) return SunxiVeSliceBadValue;

    const uint32_t refs0 = (p->SliceType == 2u) ? 0u : p->NumRefIdxL0Active;
    const uint32_t refs1 = (p->SliceType == 1u) ? p->NumRefIdxL1Active : 0u;
    if (p->SliceType != 2u && (refs0 == 0u || refs0 > SUNXI_VE_H264_MAX_REFS)) return SunxiVeSliceBadValue;
    if (p->SliceType == 1u && (refs1 == 0u || refs1 > SUNXI_VE_H264_MAX_REFS)) return SunxiVeSliceBadValue;

    /* frames: every slot that is filled, the current one, and every one a list names */
    for (uint32_t i = 0u; i < SUNXI_VE_H264_MAX_FRAMES; ++i) {
        const SUNXI_VE_H264_FRAME *f = &p->Frames[i];
        if (f->LumaPhys == 0ULL) continue;
        if (f->ChromaPhys == 0ULL || f->MvColPhys == 0ULL || f->MvColFieldBytes == 0u ||
            f->Structure > SUNXI_VE_H264_PIC_MBAFF) {
            return SunxiVeSliceBadFrame;
        }
        if (!Below4G(f->LumaPhys, 1u) || !Below4G(f->ChromaPhys, 1u) ||
            !Below4G(f->MvColPhys, (uint64_t)f->MvColFieldBytes * 2u)) {
            return SunxiVeSliceAddressAbove4G;
        }
    }
    if (p->CurrentFrame >= SUNXI_VE_H264_MAX_FRAMES || p->Frames[p->CurrentFrame].LumaPhys == 0ULL) {
        return SunxiVeSliceBadFrame;
    }
    for (uint32_t list = 0u; list < 2u; ++list) {
        const uint32_t n = list == 0u ? refs0 : refs1;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t slot = (uint32_t)p->RefList[list][i] >> 1;
            if (slot >= SUNXI_VE_H264_MAX_FRAMES || p->Frames[slot].LumaPhys == 0ULL) return SunxiVeSliceBadFrame;
        }
    }
    return SunxiVeSliceOk;
}

/* The bit reader fetches ahead of the bits it was told to use. */
#define VE_BITSTREAM_READ_AHEAD 64u

bool SunxiVeHwSliceFits(const SUNXI_VE_SLICE_DESC *desc, const SUNXI_VE_SLICE_EXTENTS *ext)
{
    if (!desc || !ext || desc->Codec != SunxiVeCodecH264) return false;
    const SUNXI_VE_H264_PARAMS *p = &desc->H264;
    SUNXI_VE_H264_BUFFER_SIZES sz;
    SunxiVeHwH264BufferSizes(p->PicWidthInMbs, p->PicHeightInMapUnits, p->FrameMbsOnly != 0u,
                             p->Direct8x8Inference != 0u, &sz);

    if (ext->Bitstream < (uint64_t)desc->BitstreamBytes + VE_BITSTREAM_READ_AHEAD) return false;
    if (ext->PicInfo < sz.PicInfoBytes || ext->Neighbor < sz.NeighborBytes) return false;
    if (desc->DeblockPhys != 0ULL && ext->Deblock < sz.DeblockBytes) return false;
    if (desc->IntraPredPhys != 0ULL && ext->IntraPred < sz.IntraPredBytes) return false;

    const uint32_t pitch = SunxiVeHwSlicePitch(desc);
    if (pitch == 0u) return false;
    const uint64_t luma = (uint64_t)pitch * FrameHeightInMbs(p) * 16u;
    for (uint32_t i = 0u; i < SUNXI_VE_H264_MAX_FRAMES; ++i) {
        const SUNXI_VE_H264_FRAME *f = &p->Frames[i];
        if (f->LumaPhys == 0ULL) continue;
        if (ext->Frames[i].Luma < luma || ext->Frames[i].Chroma < luma / 2u) return false;
        /* Two fields of motion data, the second one MvColFieldBytes after the first. */
        if (f->MvColFieldBytes < sz.MvColFieldBytes ||
            ext->Frames[i].MvCol < (uint64_t)f->MvColFieldBytes + sz.MvColFieldBytes) {
            return false;
        }
    }
    return true;
}

/* ---- the engine's table memory ------------------------------------------ */

static void SramSeek(const SUNXI_VE_HW_IO *io, uint32_t byteOffset)
{
    Wr(io, SUNXI_VE_H264_SRAM_OFFSET, byteOffset);
}

static void SramPut(const SUNXI_VE_HW_IO *io, uint32_t word)
{
    Wr(io, SUNXI_VE_H264_SRAM_DATA, word);
}

/* count bytes (a multiple of 4), four to a word, the first in the low byte. */
static void SramPutBytes(const SUNXI_VE_HW_IO *io, const uint8_t *bytes, uint32_t count)
{
    for (uint32_t i = 0u; i + 3u < count; i += 4u) {
        SramPut(io, (uint32_t)bytes[i] | ((uint32_t)bytes[i + 1u] << 8) |
                    ((uint32_t)bytes[i + 2u] << 16) | ((uint32_t)bytes[i + 3u] << 24));
    }
}

static void WriteScalingLists(const SUNXI_VE_HW_IO *io, const SUNXI_VE_H264_PARAMS *p)
{
    SramSeek(io, SUNXI_VE_H264_SRAM_SCALING_8X8_0);
    SramPutBytes(io, p->Scaling8x8[0], 64u);
    SramSeek(io, SUNXI_VE_H264_SRAM_SCALING_8X8_1);
    SramPutBytes(io, p->Scaling8x8[1], 64u);
    for (uint32_t k = 0u; k < 6u; ++k) {
        SramSeek(io, SUNXI_VE_H264_SRAM_SCALING_4X4 + 16u * k);
        SramPutBytes(io, p->Scaling4x4[k], 16u);
    }
}

/* All 18 slots, empty ones as zeros: a slot holds 8 words. */
static void WriteFrameList(const SUNXI_VE_HW_IO *io, uint32_t quirks, const SUNXI_VE_H264_PARAMS *p)
{
    SramSeek(io, SUNXI_VE_H264_SRAM_FRAMES);
    for (uint32_t i = 0u; i < SUNXI_VE_H264_MAX_FRAMES; ++i) {
        const SUNXI_VE_H264_FRAME *f = &p->Frames[i];
        if (f->LumaPhys == 0ULL) {
            for (uint32_t w = 0u; w < 8u; ++w) SramPut(io, 0u);
            continue;
        }
        uint32_t info = (uint32_t)f->Structure << 8;
        if (quirks & SUNXI_VE_QUIRK_FRAME_FIELD_FLAGS) {
            if (!f->TopIsReference) info |= 2u;
            if (!f->BottomIsReference) info |= 2u << 4;
        }
        SramPut(io, (uint32_t)f->TopFieldOrderCnt);
        SramPut(io, (uint32_t)f->BottomFieldOrderCnt);
        SramPut(io, info);
        SramPut(io, (uint32_t)f->LumaPhys);
        SramPut(io, (uint32_t)f->ChromaPhys);
        SramPut(io, (uint32_t)f->MvColPhys);
        SramPut(io, (uint32_t)(f->MvColPhys + f->MvColFieldBytes));
        SramPut(io, 0u);
    }
}

static void WriteRefList(const SUNXI_VE_HW_IO *io, uint32_t sramOffset, const uint8_t *list, uint32_t count)
{
    uint8_t bytes[SUNXI_VE_H264_MAX_REFS];
    for (uint32_t i = 0u; i < SUNXI_VE_H264_MAX_REFS; ++i) bytes[i] = (i < count) ? list[i] : 0u;
    SramSeek(io, sramOffset);
    SramPutBytes(io, bytes, SUNXI_VE_H264_MAX_REFS);
}

static uint32_t WeightWord(int32_t weight, int32_t offset)
{
    return ((uint32_t)weight & 0x1FFu) | (((uint32_t)offset & 0x1FFu) << 16);
}

/* Both lists in full; an entry past the active count gets the default weight. */
static void WriteWeights(const SUNXI_VE_HW_IO *io, const SUNXI_VE_H264_PARAMS *p, uint32_t refs0, uint32_t refs1)
{
    Wr(io, SUNXI_VE_H264_SHS_WP,
       ((uint32_t)p->ChromaLog2WeightDenom << 4) | (uint32_t)p->LumaLog2WeightDenom);

    const int32_t lumaDefault = 1 << p->LumaLog2WeightDenom;
    const int32_t chromaDefault = 1 << p->ChromaLog2WeightDenom;
    for (uint32_t list = 0u; list < 2u; ++list) {
        const uint32_t n = list == 0u ? refs0 : refs1;
        SramSeek(io, SUNXI_VE_H264_SRAM_WEIGHTS + list * SUNXI_VE_H264_SRAM_WEIGHT_LIST);
        for (uint32_t i = 0u; i < SUNXI_VE_H264_MAX_REFS; ++i) {
            const SUNXI_VE_H264_WEIGHT *w = &p->Weights[list][i];
            SramPut(io, i < n ? WeightWord(w->LumaWeight, w->LumaOffset) : WeightWord(lumaDefault, 0));
        }
        for (uint32_t i = 0u; i < SUNXI_VE_H264_MAX_REFS; ++i) {
            const SUNXI_VE_H264_WEIGHT *w = &p->Weights[list][i];
            for (uint32_t c = 0u; c < 2u; ++c) {
                SramPut(io, i < n ? WeightWord(w->ChromaWeight[c], w->ChromaOffset[c]) : WeightWord(chromaDefault, 0));
            }
        }
    }
}

/* The bit reader is busy for a moment after each command. */
static bool WaitBitReader(const SUNXI_VE_HW_IO *io)
{
    for (uint32_t i = 0u; i < VE_BUSY_POLLS; ++i) {
        if ((Rd(io, SUNXI_VE_H264_STATUS) & SUNXI_VE_H264_STAT_VLD_BUSY) == 0u) return true;
    }
    return false;
}

bool SunxiVeHwStartSlice(const SUNXI_VE_HW_IO *io, uint32_t quirks, const SUNXI_VE_SLICE_DESC *desc)
{
    if (!io || !io->Read32 || !io->Write32 || !desc || desc->Codec != SunxiVeCodecH264) return false;
    const SUNXI_VE_H264_PARAMS *p = &desc->H264;

    const uint32_t width = (uint32_t)p->PicWidthInMbs * 16u;
    const uint32_t height = FrameHeightInMbs(p) * 16u;
    const bool isP = p->SliceType == 0u;
    const bool isB = p->SliceType == 1u;
    const uint32_t refs0 = (isP || isB) ? p->NumRefIdxL0Active : 0u;
    const uint32_t refs1 = isB ? p->NumRefIdxL1Active : 0u;

    /* ---- engine and its memory ---- */
    Wr(io, SUNXI_VE_MODE, ModeValue(quirks, width));
    if ((quirks & SUNXI_VE_QUIRK_KEEP_SDROT) == 0u) Wr(io, SUNXI_VE_H264_SDROT_CTRL, 0u);
    Wr(io, SUNXI_VE_H264_PIC_INFO_BUF, (uint32_t)desc->PicInfoPhys);
    Wr(io, SUNXI_VE_H264_NEIGHBOR_BUF, (uint32_t)desc->NeighborPhys);
    if (width > 2048u) {
        /* Too wide for the line buffers inside the engine: part of them is in memory. */
        Wr(io, SUNXI_VE_BUF_CTRL,
           (Rd(io, SUNXI_VE_BUF_CTRL) & ~SUNXI_VE_BUF_CTRL_MASK) |
           SUNXI_VE_BUF_CTRL_DBLK_MIXED | SUNXI_VE_BUF_CTRL_INTRA_MIXED);
        Wr(io, SUNXI_VE_DBLK_BUF, (uint32_t)desc->DeblockPhys);
        Wr(io, SUNXI_VE_INTRAPRED_BUF, (uint32_t)desc->IntraPredPhys);
    }

    /* ---- output: untiled NV12, both strides in luma units, rows of the slice's pitch ---- */
    uint32_t pitch = SunxiVeHwSlicePitch(desc);
    if (pitch == 0u) pitch = width;     /* (SunxiVeHwCheckSlice refuses such a slice) */
    Wr(io, SUNXI_VE_PRIMARY_OUT_FMT,
       (Rd(io, SUNXI_VE_PRIMARY_OUT_FMT) & ~SUNXI_VE_PRIMARY_OUT_FMT_MASK) | SUNXI_VE_PRIMARY_OUT_FMT_NV12);
    Wr(io, SUNXI_VE_PRIMARY_CHROMA_LEN, pitch * height / 4u);
    Wr(io, SUNXI_VE_PRIMARY_STRIDE, pitch | ((pitch / 2u) << 16));

    /* ---- picture ---- */
    if (p->FirstSliceOfPicture) {
        Wr(io, SUNXI_VE_H264_CUR_MB_NUM, 0u);
        Wr(io, SUNXI_VE_H264_MB_ADDR, 0u);
    }
    Wr(io, SUNXI_VE_H264_OUTPUT_FRAME_IDX, p->CurrentFrame);
    if (p->UseScalingLists) WriteScalingLists(io, p);
    WriteFrameList(io, quirks, p);

    /* ---- bitstream: the whole NAL unit, then skip to slice_data() ---- */
    if (quirks & SUNXI_VE_QUIRK_WAIT_DMA_IDLE) {
        for (uint32_t i = 0u; i < VE_BUSY_POLLS; ++i) {
            if ((Rd(io, SUNXI_VE_H264_STATUS) & SUNXI_VE_H264_STAT_DMA_BUSY) == 0u) break;
        }
    }
    const uint32_t bs = (uint32_t)desc->BitstreamPhys;
    Wr(io, SUNXI_VE_H264_VLD_LEN, desc->BitstreamBytes * 8u);
    Wr(io, SUNXI_VE_H264_VLD_OFFSET, 0u);
    Wr(io, SUNXI_VE_H264_VLD_END,
       bs + desc->BitstreamBytes - ((quirks & SUNXI_VE_QUIRK_VLD_END_LAST_BYTE) ? 1u : 0u));
    /* The register takes address bits 31:28 in its low nibble; the top nibble is flags. */
    Wr(io, SUNXI_VE_H264_VLD_ADDR,
       (bs & 0x0FFFFFF0u) | (bs >> 28) |
       SUNXI_VE_H264_VLD_ADDR_FIRST | SUNXI_VE_H264_VLD_ADDR_VALID | SUNXI_VE_H264_VLD_ADDR_LAST);
    Wr(io, SUNXI_VE_H264_TRIGGER, SUNXI_VE_H264_TRIG_INIT_VLD);

    for (uint32_t left = desc->SliceDataBitOffset; left != 0u;) {
        const uint32_t n = left > 32u ? 32u : left;
        Wr(io, SUNXI_VE_H264_TRIGGER, SUNXI_VE_H264_TRIG_FLUSH_BITS | (n << 8));
        if (!WaitBitReader(io)) return false;
        left -= n;
    }

    /* ---- slice ---- */
    if (p->UseWeightTable && (isP || isB)) WriteWeights(io, p, refs0, refs1);
    if (isP || isB) WriteRefList(io, SUNXI_VE_H264_SRAM_REF_LIST0, p->RefList[0], refs0);
    if (isB) WriteRefList(io, SUNXI_VE_H264_SRAM_REF_LIST1, p->RefList[1], refs1);

    Wr(io, SUNXI_VE_H264_SPS,
       ((uint32_t)p->ChromaFormatIdc << 19) |
       ((p->FrameMbsOnly ? 1u : 0u) << 18) |
       ((p->MbAdaptiveFrameField ? 1u : 0u) << 17) |
       ((p->Direct8x8Inference ? 1u : 0u) << 16) |
       (((uint32_t)p->PicWidthInMbs - 1u) << 8) |
       ((uint32_t)p->PicHeightInMapUnits - 1u));

    Wr(io, SUNXI_VE_H264_PPS,
       ((p->EntropyCodingMode ? 1u : 0u) << 15) |
       (((uint32_t)p->NumRefIdxL0DefaultActive - 1u) << 10) |
       (((uint32_t)p->NumRefIdxL1DefaultActive - 1u) << 5) |
       ((p->WeightedPred ? 1u : 0u) << 4) |
       ((uint32_t)p->WeightedBipredIdc << 2) |
       ((p->ConstrainedIntraPred ? 1u : 0u) << 1) |
       (p->Transform8x8Mode ? 1u : 0u));

    /* In an MBAFF frame the engine counts rows of single macroblocks. */
    const uint32_t mbaffShift = (p->MbAdaptiveFrameField && !p->FieldPic) ? 1u : 0u;
    const uint32_t mbX = p->FirstMbInSlice % p->PicWidthInMbs;
    const uint32_t mbY = (p->FirstMbInSlice / p->PicWidthInMbs) << mbaffShift;
    Wr(io, SUNXI_VE_H264_SHS,
       ((mbX & 0xFFu) << 24) | ((mbY & 0xFFu) << 16) |
       ((p->NalRefIdc ? 1u : 0u) << 12) |
       ((uint32_t)p->SliceType << 8) |
       ((p->FirstSliceOfPicture ? 1u : 0u) << 5) |
       ((p->FieldPic ? 1u : 0u) << 4) |
       ((p->BottomField ? 1u : 0u) << 3) |
       ((p->DirectSpatialMvPred ? 1u : 0u) << 2) |
       (uint32_t)p->CabacInitIdc);

    /* The counts in effect are given, so the engine is always told to override the defaults. */
    Wr(io, SUNXI_VE_H264_SHS2,
       ((refs0 ? refs0 - 1u : 0u) << 24) |
       ((refs1 ? refs1 - 1u : 0u) << 16) |
       (1u << 12) |
       ((uint32_t)p->DisableDeblockingFilterIdc << 8) |
       (((uint32_t)p->SliceAlphaC0OffsetDiv2 & 0xFu) << 4) |
       ((uint32_t)p->SliceBetaOffsetDiv2 & 0xFu));

    Wr(io, SUNXI_VE_H264_SHS_QP,
       (p->UseScalingLists ? 0u : SUNXI_VE_H264_QP_DEFAULT_SCALING) |
       (((uint32_t)p->SecondChromaQpIndexOffset & 0x3Fu) << 16) |
       (((uint32_t)p->ChromaQpIndexOffset & 0x3Fu) << 8) |
       (uint32_t)p->SliceQp);

    /* ---- go: nothing pending, interrupts on, decode ---- */
    Wr(io, SUNXI_VE_H264_STATUS, SUNXI_VE_H264_STAT_INT_MASK);
    Wr(io, SUNXI_VE_H264_CTRL, Rd(io, SUNXI_VE_H264_CTRL) | SUNXI_VE_H264_CTRL_INT_MASK);
    Wr(io, SUNXI_VE_H264_TRIGGER, SUNXI_VE_H264_TRIG_DECODE);
    return true;
}

uint32_t SunxiVeHwAckIrq(const SUNXI_VE_HW_IO *io)
{
    if (!io || !io->Read32 || !io->Write32) return 0u;
    const uint32_t hit = Rd(io, SUNXI_VE_H264_STATUS) & SUNXI_VE_H264_STAT_INT_MASK;
    if (hit == 0u) return 0u;
    Wr(io, SUNXI_VE_H264_CTRL, Rd(io, SUNXI_VE_H264_CTRL) & ~SUNXI_VE_H264_CTRL_INT_MASK);
    Wr(io, SUNXI_VE_H264_STATUS, SUNXI_VE_H264_STAT_INT_MASK);
    return hit;
}

uint32_t SunxiVeHwDecodedMbs(const SUNXI_VE_HW_IO *io)
{
    if (!io || !io->Read32) return 0u;
    return Rd(io, SUNXI_VE_H264_CUR_MB_NUM);
}
