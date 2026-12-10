// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <cstddef>
#include <optional>
#include "common/common_types.h"
#include "core/memory.h"

namespace Memory {

/// Number of 4 KiB pages covered by main memory (New 3DS FCRAM) plus VRAM.
inline constexpr std::size_t GPU_CELL_PAGES =
    (FCRAM_N3DS_SIZE + VRAM_SIZE) >> CITRA_PAGE_BITS;

/// Maps a physical address in FCRAM or VRAM to its dense page index [0, GPU_CELL_PAGES).
inline std::optional<std::size_t> CellPage(PAddr paddr) {
    if (paddr >= FCRAM_PADDR && paddr < FCRAM_N3DS_PADDR_END) {
        return static_cast<std::size_t>((paddr - FCRAM_PADDR) >> CITRA_PAGE_BITS);
    }
    if (paddr >= VRAM_PADDR && paddr < VRAM_PADDR_END) {
        return static_cast<std::size_t>((FCRAM_N3DS_SIZE >> CITRA_PAGE_BITS) +
                                        ((paddr - VRAM_PADDR) >> CITRA_PAGE_BITS));
    }
    return std::nullopt;
}

/// Inverse of CellPage: physical base address of a dense page index.
inline PAddr CellPageAddress(std::size_t page) {
    constexpr std::size_t fcram_pages = FCRAM_N3DS_SIZE >> CITRA_PAGE_BITS;
    if (page < fcram_pages) {
        return FCRAM_PADDR + static_cast<PAddr>(page << CITRA_PAGE_BITS);
    }
    return VRAM_PADDR + static_cast<PAddr>((page - fcram_pages) << CITRA_PAGE_BITS);
}

/// Bitmask of the 64-byte cells covering byte offsets [first, last] within a 4 KiB page.
inline constexpr u64 CellMask(u32 first, u32 last) {
    return (~u64{0} >> (63 - (last >> 6))) & (~u64{0} << (first >> 6));
}

/// Bitmask of byte offsets [first, last] within a 64-byte cell.
inline constexpr u64 ByteMask(u32 first, u32 last) {
    return (~u64{0} >> (63 - last)) & (~u64{0} << first);
}

} // namespace Memory
