// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>
#include "common/common_types.h"
#include "common/trace_markers.h"
#include "core/memory/page_address.h"

namespace Memory {

/**
 * Isolated zero-cost 64-byte cell and byte-edge coverage tracker for MemorySystem (Phase 2 C-1).
 *
 * Tracks per-page 64-byte cell bitmasks of rasterizer surface coverage (`surface_cells`) and
 * GPU-written regions (`written_cells`), plus a fixed-size open-addressed hash table (`edges`)
 * for sub-64-byte boundary cells shared with the native-code runner.
 *
 * All mutations occur under the caller's `write_guard_mutex`; readers on the emulation thread
 * are lock-free with acquire/release ordering on `EdgeSlot::key`.
 */
class CellMarks {
public:
    static constexpr std::size_t EDGE_SLOTS = 8192;
    static constexpr std::size_t EDGE_PROBES = 16;
    static constexpr u64 EDGE_GIVEN_UP = ~u64{0};

    struct EdgeSlot {
        std::atomic<u64> key;
        std::atomic<u64> covered;
        std::atomic<u64> written;
        std::atomic<u64> for_write;
        std::atomic<u64> for_read;
    };
    static_assert(sizeof(EdgeSlot) == 5 * sizeof(u64));
    static_assert(EDGE_SLOTS == std::size_t{1} << 13);

    void Resize(std::size_t page_count) {
        surface_cells.assign(page_count, 0);
        written_cells.assign(page_count, 0);
        edge_cells.assign(page_count, 0);
    }

    /// Resets all surface, written, and edge coverage state in place (for save-state load reuse).
    void Reset(std::mutex& guard_mutex) {
        std::scoped_lock lock{guard_mutex};
        std::fill(surface_cells.begin(), surface_cells.end(), u64{0});
        std::fill(written_cells.begin(), written_cells.end(), u64{0});
        std::fill(edge_cells.begin(), edge_cells.end(), u64{0});
        if (edges != nullptr) {
            for (std::size_t i = 0; i < EDGE_SLOTS; ++i) {
                edges[i].key.store(0, std::memory_order_relaxed);
                edges[i].covered.store(0, std::memory_order_relaxed);
                edges[i].written.store(0, std::memory_order_relaxed);
                edges[i].for_write.store(0, std::memory_order_relaxed);
                edges[i].for_read.store(0, std::memory_order_relaxed);
            }
        }
    }

    void AttachEdges(EdgeSlot* external_edges) {
        if (external_edges != nullptr) {
            edges = external_edges;
            std::uninitialized_value_construct_n(edges, EDGE_SLOTS);
        } else {
            own_edges = std::make_unique<EdgeSlot[]>(EDGE_SLOTS);
            edges = own_edges.get();
        }
    }

    [[nodiscard]] bool Empty() const noexcept {
        return surface_cells.empty();
    }

    [[nodiscard]] static constexpr bool WholeCells() noexcept {
        return false;
    }

    [[nodiscard]] static u32 EdgeHash(u32 cell) noexcept {
        return (cell * 0x9E3779B1u) >> 19;
    }

    [[nodiscard]] EdgeSlot* FindEdge(u32 cell) const noexcept {
        const u64 key = u64{cell} + 1;
        u32 at = EdgeHash(cell);
        for (std::size_t probe = 0; probe < EDGE_PROBES; probe++) {
            const u64 have = edges[at].key.load(std::memory_order_acquire);
            if (have == key) {
                return &edges[at];
            }
            if (have == 0) {
                break;
            }
            at = (at + 1) & (EDGE_SLOTS - 1);
        }
        return nullptr;
    }

    [[nodiscard]] EdgeSlot* TakeEdge(std::size_t page, u32 cell_of_page) noexcept {
        const u32 cell = static_cast<u32>(page * 64 + cell_of_page);
        if (EdgeSlot* const have = FindEdge(cell)) {
            return have;
        }
        const u64 bit = u64{1} << cell_of_page;
        u32 at = EdgeHash(cell);
        for (std::size_t probe = 0; probe < EDGE_PROBES; probe++) {
            EdgeSlot& slot = edges[at];
            const u64 have = slot.key.load(std::memory_order_relaxed);
            if (have == 0 || have == EDGE_GIVEN_UP) {
                slot.covered.store((surface_cells[page] & bit) != 0 ? ~u64{0} : 0,
                                   std::memory_order_relaxed);
                slot.written.store((written_cells[page] & bit) != 0 ? ~u64{0} : 0,
                                   std::memory_order_relaxed);
                slot.for_write.store(~u64{0}, std::memory_order_relaxed);
                slot.for_read.store(~u64{0}, std::memory_order_relaxed);
                slot.key.store(u64{cell} + 1, std::memory_order_release);
                edge_cells[page] |= bit;
                return &slot;
            }
            at = (at + 1) & (EDGE_SLOTS - 1);
        }
        return nullptr;
    }

    void SettleEdge(std::size_t page, u32 cell_of_page, EdgeSlot& slot) noexcept {
        const u64 covered = slot.covered.load(std::memory_order_relaxed);
        const u64 written = slot.written.load(std::memory_order_relaxed);
        if ((covered == 0 || covered == ~u64{0}) && (written == 0 || written == ~u64{0})) {
            edge_cells[page] &= ~(u64{1} << cell_of_page);
            slot.key.store(EDGE_GIVEN_UP, std::memory_order_release);
        }
    }

    [[nodiscard]] u64 CoveredBytes(std::size_t page, u32 cell_of_page) const noexcept {
        const u64 bit = u64{1} << cell_of_page;
        if ((surface_cells[page] & bit) == 0) {
            return 0;
        }
        if ((edge_cells[page] & bit) == 0 || WholeCells()) {
            return ~u64{0};
        }
        const EdgeSlot* const slot = FindEdge(static_cast<u32>(page * 64 + cell_of_page));
        return slot ? slot->covered.load(std::memory_order_relaxed) : ~u64{0};
    }

    [[nodiscard]] u64 WrittenBytes(std::size_t page, u32 cell_of_page) const noexcept {
        const u64 bit = u64{1} << cell_of_page;
        if ((written_cells[page] & bit) == 0) {
            return 0;
        }
        if ((edge_cells[page] & bit) == 0 || WholeCells()) {
            return ~u64{0};
        }
        const EdgeSlot* const slot = FindEdge(static_cast<u32>(page * 64 + cell_of_page));
        return slot ? slot->written.load(std::memory_order_relaxed) : ~u64{0};
    }

    [[nodiscard]] bool TouchesCovered(std::size_t page, u32 first, u32 last) const noexcept {
        u64 hit = surface_cells[page] & CellMask(first, last);
        if (hit == 0) {
            return false;
        }
        if ((hit & ~edge_cells[page]) != 0) {
            return true;
        }
        for (; hit != 0; hit &= hit - 1) {
            const u32 cell = static_cast<u32>(std::countr_zero(hit));
            const u32 from = std::max(first, cell * 64) - cell * 64;
            const u32 to = std::min(last, cell * 64 + 63) - cell * 64;
            if ((CoveredBytes(page, cell) & ByteMask(from, to)) != 0) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool TouchesWritten(std::size_t page, u32 first, u32 last) const noexcept {
        u64 hit = written_cells[page] & CellMask(first, last);
        if (hit == 0) {
            return false;
        }
        if ((hit & ~edge_cells[page]) != 0) {
            return true;
        }
        for (; hit != 0; hit &= hit - 1) {
            const u32 cell = static_cast<u32>(std::countr_zero(hit));
            const u32 from = std::max(first, cell * 64) - cell * 64;
            const u32 to = std::min(last, cell * 64 + 63) - cell * 64;
            if ((WrittenBytes(page, cell) & ByteMask(from, to)) != 0) {
                return true;
            }
        }
        return false;
    }

    void SetCoveredBytes(std::mutex& mutex, std::size_t page, u32 first, u32 last, bool covered) {
        std::scoped_lock lock{mutex};
        u64 whole = CellMask(first, last);
        for (const u32 cell : {first >> 6, last >> 6}) {
            const u64 bit = u64{1} << cell;
            const u64 bytes = ByteMask(std::max(first, cell * 64) - cell * 64,
                                       std::min(last, cell * 64 + 63) - cell * 64);
            if (bytes == ~u64{0} || (whole & bit) == 0) {
                continue;
            }
            whole &= ~bit;
            if (covered) {
                if ((surface_cells[page] & bit) != 0 && (edge_cells[page] & bit) == 0) {
                    continue;
                }
                if (EdgeSlot* const slot = TakeEdge(page, cell)) {
                    slot->covered.store(slot->covered.load(std::memory_order_relaxed) | bytes,
                                        std::memory_order_relaxed);
                    SettleEdge(page, cell, *slot);
                }
                surface_cells[page] |= bit;
                continue;
            }
            EdgeSlot* const slot = (edge_cells[page] & bit) != 0
                                       ? FindEdge(static_cast<u32>(page * 64 + cell))
                                       : nullptr;
            if (!slot) {
                surface_cells[page] &= ~bit;
                continue;
            }
            const u64 left = slot->covered.load(std::memory_order_relaxed) & ~bytes;
            slot->covered.store(left, std::memory_order_relaxed);
            if (left == 0) {
                surface_cells[page] &= ~bit;
            }
            SettleEdge(page, cell, *slot);
        }
        for (u64 slots = whole & edge_cells[page]; slots != 0; slots &= slots - 1) {
            const u32 cell = static_cast<u32>(std::countr_zero(slots));
            if (EdgeSlot* const slot = FindEdge(static_cast<u32>(page * 64 + cell))) {
                slot->covered.store(covered ? ~u64{0} : 0, std::memory_order_relaxed);
                SettleEdge(page, cell, *slot);
            }
        }
        if (covered) {
            surface_cells[page] |= whole;
        } else {
            surface_cells[page] &= ~whole;
        }
    }

    [[nodiscard]] bool WritesAllOf(std::size_t page, u32 first, u32 last) const noexcept {
        const u64 cells = CellMask(first, last);
        if ((written_cells[page] & cells) != cells) {
            return false;
        }
        for (u64 partial = cells & edge_cells[page]; partial != 0; partial &= partial - 1) {
            const u32 cell = static_cast<u32>(std::countr_zero(partial));
            const u64 bytes = ByteMask(std::max(first, cell * 64) - cell * 64,
                                       std::min(last, cell * 64 + 63) - cell * 64);
            const EdgeSlot* const slot = FindEdge(static_cast<u32>(page * 64 + cell));
            if (slot && (slot->written.load(std::memory_order_relaxed) & bytes) != bytes) {
                return false;
            }
        }
        return true;
    }

    void AddWrittenBytes(std::mutex& mutex, std::size_t page, u32 first, u32 last) {
        if (WritesAllOf(page, first, last)) {
            return;
        }
        std::scoped_lock lock{mutex};
        u64 whole = CellMask(first, last);
        for (const u32 cell : {first >> 6, last >> 6}) {
            const u64 bit = u64{1} << cell;
            const u64 bytes = ByteMask(std::max(first, cell * 64) - cell * 64,
                                       std::min(last, cell * 64 + 63) - cell * 64);
            if (bytes == ~u64{0} || (whole & bit) == 0) {
                continue;
            }
            whole &= ~bit;
            if ((written_cells[page] & bit) != 0 && (edge_cells[page] & bit) == 0) {
                continue;
            }
            if (EdgeSlot* const slot = TakeEdge(page, cell)) {
                slot->written.store(slot->written.load(std::memory_order_relaxed) | bytes,
                                    std::memory_order_relaxed);
                SettleEdge(page, cell, *slot);
            }
            written_cells[page] |= bit;
        }
        for (u64 slots = whole & edge_cells[page]; slots != 0; slots &= slots - 1) {
            const u32 cell = static_cast<u32>(std::countr_zero(slots));
            if (EdgeSlot* const slot = FindEdge(static_cast<u32>(page * 64 + cell))) {
                slot->written.store(~u64{0}, std::memory_order_relaxed);
                SettleEdge(page, cell, *slot);
            }
        }
        written_cells[page] |= whole;
    }

    void ClearCoveredBytes(std::mutex& mutex) {
        std::scoped_lock lock{mutex};
        for (std::size_t at = 0; at < EDGE_SLOTS; at++) {
            const u64 key = edges[at].key.load(std::memory_order_relaxed);
            if (key == 0 || key == EDGE_GIVEN_UP) {
                continue;
            }
            edges[at].covered.store(0, std::memory_order_relaxed);
            SettleEdge(static_cast<std::size_t>((key - 1) / 64), static_cast<u32>((key - 1) % 64),
                       edges[at]);
        }
        std::fill(surface_cells.begin(), surface_cells.end(), u64{0});
    }

    [[nodiscard]] u64 SurfaceCellWord(std::size_t page) const noexcept {
        return surface_cells[page];
    }
    [[nodiscard]] u64 WrittenCellWord(std::size_t page) const noexcept {
        return written_cells[page];
    }
    [[nodiscard]] u64 EdgeCellWord(std::size_t page) const noexcept {
        return edge_cells[page];
    }
    [[nodiscard]] std::size_t PageCount() const noexcept {
        return edge_cells.size();
    }

private:
    std::vector<u64> surface_cells;
    std::vector<u64> written_cells;
    std::vector<u64> edge_cells;
    EdgeSlot* edges{};
    std::unique_ptr<EdgeSlot[]> own_edges;
};

} // namespace Memory
