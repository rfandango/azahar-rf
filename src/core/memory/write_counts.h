// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <cstddef>
#include <vector>
#include "common/common_types.h"
#include "core/memory/page_address.h"

namespace Memory {

/**
 * Per-page GPU and CPU write counters and 64-byte cell masks.
 *
 * Thread discipline:
 *  - All methods run on the GPU side (decoder thread, or emulation thread with decoder idle).
 *  - Owned by value inside MemorySystem::Impl; every method is inline for zero runtime cost.
 */
class WriteCounts {
public:
    void Resize(std::size_t page_count) {
        gpu_counts.resize(page_count);
        gpu_cells.resize(page_count);
        cpu_counts.resize(page_count);
        cpu_cells.resize(page_count);
    }

    void Reset() {
        std::fill(gpu_counts.begin(), gpu_counts.end(), u32{0});
        std::fill(gpu_cells.begin(), gpu_cells.end(), u64{0});
        std::fill(cpu_counts.begin(), cpu_counts.end(), u32{0});
        std::fill(cpu_cells.begin(), cpu_cells.end(), u64{0});
    }

    void NoteGpuWritten(PAddr addr, u32 size) {
        if (size == 0) {
            return;
        }
        const u64 last = u64{addr} + size - 1;
        for (u64 at = addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
            if (const auto page = CellPage(static_cast<PAddr>(at))) {
                const u32 first = at < addr ? addr & CITRA_PAGE_MASK : 0;
                const u32 end = at + CITRA_PAGE_MASK > last
                                    ? static_cast<u32>(last) & CITRA_PAGE_MASK
                                    : CITRA_PAGE_MASK;
                gpu_counts[*page]++;
                gpu_cells[*page] |= CellMask(first, end);
            }
        }
    }

    u32 GpuCount(PAddr addr, u32 size) const {
        u32 count = 0;
        if (size != 0) {
            const u64 last = u64{addr} + size - 1;
            for (u64 at = addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
                if (const auto page = CellPage(static_cast<PAddr>(at))) {
                    const u32 first = at < addr ? addr & CITRA_PAGE_MASK : 0;
                    const u32 end = at + CITRA_PAGE_MASK > last
                                        ? static_cast<u32>(last) & CITRA_PAGE_MASK
                                        : CITRA_PAGE_MASK;
                    if ((gpu_cells[*page] & CellMask(first, end)) != 0) {
                        count += gpu_counts[*page];
                    }
                }
            }
        }
        return count;
    }

    void NoteCpuWritten(PAddr addr, u32 size) {
        if (size == 0) {
            return;
        }
        const u64 last = u64{addr} + size - 1;
        for (u64 at = addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
            if (const auto page = CellPage(static_cast<PAddr>(at))) {
                const u32 first = at < addr ? addr & CITRA_PAGE_MASK : 0;
                const u32 end = at + CITRA_PAGE_MASK > last
                                    ? static_cast<u32>(last) & CITRA_PAGE_MASK
                                    : CITRA_PAGE_MASK;
                cpu_counts[*page]++;
                cpu_cells[*page] |= CellMask(first, end);
            }
        }
    }

    u32 CpuCount(PAddr addr, u32 size) const {
        u32 count = 0;
        if (size != 0) {
            const u64 last = u64{addr} + size - 1;
            for (u64 at = addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
                if (const auto page = CellPage(static_cast<PAddr>(at))) {
                    const u32 first = at < addr ? addr & CITRA_PAGE_MASK : 0;
                    const u32 end = at + CITRA_PAGE_MASK > last
                                        ? static_cast<u32>(last) & CITRA_PAGE_MASK
                                        : CITRA_PAGE_MASK;
                    if ((cpu_cells[*page] & CellMask(first, end)) != 0) {
                        count += cpu_counts[*page];
                    }
                }
            }
        }
        return count;
    }

private:
    std::vector<u32> gpu_counts;
    std::vector<u64> gpu_cells;
    std::vector<u32> cpu_counts;
    std::vector<u64> cpu_cells;
};

} // namespace Memory
