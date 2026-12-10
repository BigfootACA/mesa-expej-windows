#pragma once
/* SPDX-License-Identifier: MIT */
#include "../dod/edid.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Imagination Rogue / BXM-4-64 40-bit 3-level GPU MMU (PC -> PD -> PT).
 *   PC (Page Catalogue): 1024 entries x 32-bit (4 KiB), VA[39:30]
 *   PD (Page Directory):  512 entries x 64-bit (4 KiB), VA[29:21]
 *   PT (Page Table):      512 entries x 64-bit (4 KiB), VA[20:12]
 */
#define PVR_MMU_PAGE_SHIFT          12u
#define PVR_MMU_PAGE_SIZE           4096u
#define PVR_MMU_PC_ENTRIES          1024u
#define PVR_MMU_PD_ENTRIES          512u
#define PVR_MMU_PT_ENTRIES          512u
#define PVR_MMU_VA_MAX              (1ULL << 40)

/* Page Catalogue Entry (32-bit) */
#define PVR_MMU_PCE_VALID           0x00000001u
#define PVR_MMU_PCE_PENDING         0x00000002u
#define PVR_MMU_PCE_PD_BASE_SHIFT   4u   /* bits [31:4] = PA[39:12] */

/* Page Directory Entry (64-bit) */
#define PVR_MMU_PDE_VALID           0x0000000000000001ULL
#define PVR_MMU_PDE_PAGE_SIZE_4KB   0x0000000000000000ULL /* bits [3:1] = 0 */
#define PVR_MMU_PDE_PT_BASE_MASK    0x000000FFFFFFF000ULL /* 4KB-aligned PT base in bits [39:12] */

/* Page Table Entry (64-bit) */
#define PVR_MMU_PTE_VALID           0x0000000000000001ULL
#define PVR_MMU_PTE_READ_ONLY       0x0000000000000002ULL
#define PVR_MMU_PTE_CACHE_COHERENT  0x0000000000000004ULL
#define PVR_MMU_PTE_SLC_BYPASS      0x0000000000000008ULL
#define PVR_MMU_PTE_PM_SRC          0x0000000000000010ULL
#define PVR_MMU_PTE_PM_META_PROTECT 0x4000000000000000ULL
#define PVR_MMU_PTE_PA_MASK         0x000000FFFFFFF000ULL

/* Mapping flags */
#define PVR_MMU_FLAG_READ_ONLY      (1u << 0)
#define PVR_MMU_FLAG_SLC_BYPASS     (1u << 1)
#define PVR_MMU_FLAG_PM_PROTECT     (1u << 2)

typedef struct {
    void *cpu_ptr;      /* 4 KiB page virtual address */
    uint64_t phys_addr; /* 4 KiB aligned physical address (< 2^40) */
} PVR_MMU_PAGE;

typedef struct {
    bool (*alloc_page)(void *ctx, PVR_MMU_PAGE *out_page);
    void (*free_page)(void *ctx, const PVR_MMU_PAGE *page);
    void (*flush_page)(void *ctx, const PVR_MMU_PAGE *page);
    void *(*alloc_meta)(void *ctx, size_t bytes);
    void (*free_meta)(void *ctx, void *ptr);
    void *ctx;
} PVR_MMU_ALLOCATOR;

typedef struct PVR_MMU_PT_NODE {
    PVR_MMU_PAGE page;
    uint32_t ref_count;
} PVR_MMU_PT_NODE;

typedef struct PVR_MMU_PD_NODE {
    PVR_MMU_PAGE page;
    uint32_t ref_count;
    PVR_MMU_PT_NODE *pts[PVR_MMU_PD_ENTRIES];
} PVR_MMU_PD_NODE;

typedef struct {
    PVR_MMU_ALLOCATOR alloc;
    PVR_MMU_PAGE pc_page;
    PVR_MMU_PD_NODE *pds[PVR_MMU_PC_ENTRIES];
    uint64_t mapped_pages;
    bool initialized;
} PVR_MMU_CONTEXT;

/* Pure entry encoders / decoders (inline testable). */
static __inline uint32_t PvrMmuEncodePce(uint64_t pd_phys)
{
    return (uint32_t)(((pd_phys >> 12) << PVR_MMU_PCE_PD_BASE_SHIFT) | PVR_MMU_PCE_VALID);
}

static __inline uint64_t PvrMmuEncodePde4k(uint64_t pt_phys)
{
    return (pt_phys & PVR_MMU_PDE_PT_BASE_MASK) | PVR_MMU_PDE_PAGE_SIZE_4KB | PVR_MMU_PDE_VALID;
}

static __inline uint64_t PvrMmuEncodePte4k(uint64_t page_phys, uint32_t flags)
{
    uint64_t pte = (page_phys & PVR_MMU_PTE_PA_MASK) | PVR_MMU_PTE_VALID;
    if (flags & PVR_MMU_FLAG_READ_ONLY)  pte |= PVR_MMU_PTE_READ_ONLY;
    if (flags & PVR_MMU_FLAG_SLC_BYPASS) pte |= PVR_MMU_PTE_SLC_BYPASS;
    if (flags & PVR_MMU_FLAG_PM_PROTECT) pte |= PVR_MMU_PTE_PM_META_PROTECT;
    return pte;
}

bool PvrMmuInit(PVR_MMU_CONTEXT *mmu, const PVR_MMU_ALLOCATOR *alloc);
void PvrMmuDestroy(PVR_MMU_CONTEXT *mmu);
uint64_t PvrMmuPcPhysAddr(const PVR_MMU_CONTEXT *mmu);

bool PvrMmuMapPage(PVR_MMU_CONTEXT *mmu, uint64_t gpu_va, uint64_t phys_addr, uint32_t flags);
bool PvrMmuMapRange(PVR_MMU_CONTEXT *mmu, uint64_t gpu_va, const uint64_t *phys_pages,
                    uint32_t page_count, uint32_t flags);
void PvrMmuUnmapRange(PVR_MMU_CONTEXT *mmu, uint64_t gpu_va, uint32_t page_count);
bool PvrMmuLookup(const PVR_MMU_CONTEXT *mmu, uint64_t gpu_va, uint64_t *out_phys, uint64_t *out_pte);

#ifdef __cplusplus
}
#endif
