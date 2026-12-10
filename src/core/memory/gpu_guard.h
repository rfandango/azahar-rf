// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>
#include "common/checked.h"
#include "common/common_types.h"
#include "common/hash.h"
#include "core/memory.h"
#include "core/memory/guard_policy.h"
#include "core/memory/page_address.h"

namespace Memory {

/**
 * GPU decoder memory guard and volatile-page snapshot policy (plan D1).
 *
 * Isolates the GPU command-decoder reference tracking, volatile page snapshotting, narrow-copy
 * prediction, quiet-page re-arming, and A3 unannounced-writer checks from MemorySystem.
 *
 * Thread & lock discipline (enforced by A2 CHECKED_ROLE / CHECKED_GPU_SIDE):
 *  - Emulation thread only: `reference_state`, `to_arm`, `to_arm_transfer`, `to_shut`,
 *    `gpu_wrote`, `volatile_pages`, `looks_taken`, `armed_again_at`, `snapshot_wanted`,
 *    `follow_*`, `narrowed_out`, `forgotten_count`, `armed_again_count`, `written_again_count`,
 *    `gpu_written_figures`, `gpu_written_pages`, and A3 `checked_armed_*`.
 *  - GPU side only (decoder thread, or emulation thread with decoder idle): `reference_noted`,
 *    `gpu_reader`, `written_cells_noted`, `written_bytes_noted`, `noted_stretches`,
 *    `snapshot_pages`, `snapshot_bytes`, `snapshot_slot`, `snapshot_read`, `stitched`.
 *  - Shared under `reference_mutex`: `new_references`, `new_transfer_references`, `new_written`,
 *    `new_written_stretches`, `unheld_pages`, `forgotten_pages`.
 *  - Lock-free atomics: `track_references`, `note_written_anew`, `volatile_flag`,
 *    `volatile_count`, `has_unheld`, `unheld_reads`, `first_reads`, `snapshot_turn`,
 *    `snapshot_last_read`, `snapshot_given_sum`, `snapshot_read_sum`, `has_forgotten`,
 *    and A3 `checked_gpu_touched`.
 *  - Written by GPU side, read heuristically by Emulation thread: `reference_kind`,
 *    `reference_cells` (monotonically growing bitmask).
 *
 * Zero-cost contract:
 *  - Owned by value inside MemorySystem::Impl (no virtual dispatch, no heap indirection).
 *  - `GpuRead` stays inline in this header for the decoder's per-draw/per-texture hot path.
 *  - A3 checksum state compiles out completely without `AZAHAR_CHECKED`.
 */
class GpuGuard {
public:
    /// Heuristic policy thresholds (owned by GuardPolicy; aliased here for callers).
    using Thresholds = GuardPolicy::Thresholds;

    /// Lightweight non-owning callbacks into MemorySystem's page-table layer (zero allocation).
    struct PageHost {
        void (*mark_region)(void* ctx, PAddr addr, u32 size, bool mark, int kind){};
        void (*add_written_bytes)(void* ctx, std::size_t page, u32 first, u32 last){};
        void (*refresh_write_guard)(void* ctx, std::size_t page){};
        u8* (*get_physical_ptr)(void* ctx, PAddr addr){};
        void* ctx{};
    };

    void Resize(std::size_t page_count);
    /// Resets all reference tracking, volatile snapshots, and A3 check state in place
    /// (called with the GPU decoder idle when reusing MemorySystem across save-state loads).
    void Reset();

    void SetTrackReferences(bool track) {
        track_references.store(track);
    }

    bool TracksReferences() const {
        return track_references.load(std::memory_order_relaxed);
    }

    void SetGpuReader(bool transfer);
    void NoteGpuReference(PAddr addr, u32 size, GpuReference kind);
    void NoteGpuWritten(PAddr addr, u32 size);

    void OnVBlank(u64 vblank) {
        if (vblank >= next_note_written) {
            next_note_written = vblank + Thresholds::WRITTEN_NOTED_EVERY;
            note_written_anew.store(true, std::memory_order_relaxed);
        }
    }

    void ArmReferences(const PageHost& host, u64 vblank, bool for_list, bool for_transfer,
                       u64 queued_before, u64 done, PAddr source_addr, u32 source_size,
                       std::span<const std::pair<PAddr, u32>> written, bool narrow,
                       std::vector<u32>& snapshot_pages_out, std::vector<u8>& snapshot_bytes_out);

    void Disarm(const PageHost& host, u64 vblank, PAddr addr, u32 size, bool written);
    void DisarmAll(const PageHost& host);
    void WantVolatile(PAddr addr, u32 size, u64 vblank);

    bool BeginWantedCopies(u64 vblank);
    void NoteDrawsFollowed(u32 draws, u64 vblank);

    bool HasVolatileIn(PAddr addr, u32 size) const {
        const auto [from, to] = VolatileIn(addr, size);
        return to > from;
    }

    void WantCopyOf(PAddr addr, u32 size) {
        const auto [from, to] = VolatileIn(addr, size);
        for (std::size_t index = from; index < to; index++) {
            volatile_pages[index].wanted = true;
        }
    }

    void UseSnapshot(const std::vector<u32>& pages, const u8* bytes) {
        CHECKED_GPU_SIDE("MemorySystem::UseGpuSnapshot");
        snapshot_pages = &pages;
        snapshot_bytes = bytes;
        snapshot_read.assign(pages.size(), 0);
        for (std::size_t i = 0; i < pages.size(); i++) {
            snapshot_slot[pages[i]] = static_cast<u16>(i + 1);
        }
    }

    void DropSnapshot() {
        CHECKED_GPU_SIDE("MemorySystem::DropGpuSnapshot");
        if (!snapshot_pages) {
            return;
        }
        for (const u32 page : *snapshot_pages) {
            snapshot_slot[page] = 0;
        }
        u64 read = 0;
        const u32 turn = snapshot_turn.fetch_add(1, std::memory_order_relaxed);
        for (std::size_t i = 0; i < snapshot_read.size(); i++) {
            if (snapshot_read[i] != 0) {
                read++;
                snapshot_last_read[(*snapshot_pages)[i]].store(turn, std::memory_order_relaxed);
            }
        }
        snapshot_given_sum.fetch_add(snapshot_pages->size(), std::memory_order_relaxed);
        snapshot_read_sum.fetch_add(read, std::memory_order_relaxed);
        snapshot_pages = nullptr;
        snapshot_bytes = nullptr;
        stitched.clear();
    }

    /// Hot path (decoder thread): returns snapshot bytes for volatile pages, or `direct`.
    const u8* GpuRead(PAddr addr, u32 size, const u8* direct) {
        CHECKED_GPU_SIDE("MemorySystem::GpuRead");
        if (gpu_reader == 1 && size != 0 && direct != nullptr &&
            volatile_count.load(std::memory_order_relaxed) != 0) {
            NoteUnheldRead(addr, size);
        }
        if (!snapshot_pages || size == 0 || !direct) [[likely]] {
            return direct;
        }
        const auto first = CellPage(addr);
        const auto last = CellPage(addr + size - 1);
        if (!first || !last || *last < *first) {
            return direct;
        }
        const std::vector<u16>& slot = snapshot_slot;
        bool any = false;
        bool all = true;
        for (std::size_t page = *first; page <= *last; page++) {
            if (slot[page] != 0) {
                any = true;
                snapshot_read[slot[page] - 1u] = 1;
            } else {
                all = false;
            }
        }
        if (!any) {
            return direct;
        }
        const u32 in_page = addr & CITRA_PAGE_MASK;
        if (all) {
            return snapshot_bytes + std::size_t{slot[*first] - 1u} * CITRA_PAGE_SIZE + in_page;
        }
        std::vector<u8>& whole = stitched.emplace_back(size);
        u32 done = 0;
        for (std::size_t page = *first; page <= *last; page++) {
            const u32 from = page == *first ? in_page : 0;
            const u32 take = std::min(size - done, CITRA_PAGE_SIZE - from);
            const u8* const source =
                slot[page] != 0
                    ? snapshot_bytes + std::size_t{slot[page] - 1u} * CITRA_PAGE_SIZE + from
                    : direct + done;
            std::memcpy(whole.data() + done, source, take);
            done += take;
        }
        return whole.data();
    }

    /// Used by MemorySystem::Impl::AccessKind to classify waits on armed pages.
    bool ReferenceTouchesCells(std::size_t page, u64 cell_mask) const {
        return (reference_cells[page] & cell_mask) != 0;
    }

    GpuReference ReferenceKind(std::size_t page) const {
        return static_cast<GpuReference>(reference_kind[page]);
    }

    void NoteWriteToGpuWritten(PAddr paddr, u32 size, u64 vblank, bool touches_covered);

    std::pair<u64, u64> TakeNarrowFigures() {
        return {std::exchange(narrowed_out, 0),
                unheld_reads.exchange(0, std::memory_order_relaxed)};
    }

    std::array<u32, 5> TakeFirstReadFigures() {
        std::array<u32, 5> figures;
        for (std::size_t kind = 0; kind < figures.size(); kind++) {
            figures[kind] = first_reads[kind].exchange(0, std::memory_order_relaxed);
        }
        return figures;
    }

    std::pair<u32, u64> TakeSnapshotFigures() {
        return {static_cast<u32>(volatile_pages.size()), std::exchange(snapshot_bytes_copied, 0)};
    }

    std::pair<u64, u64> TakeSnapshotReadFigures() {
        return {snapshot_given_sum.exchange(0, std::memory_order_relaxed),
                snapshot_read_sum.exchange(0, std::memory_order_relaxed)};
    }

    MemorySystem::VolatileAges VolatileAgesNow();
    MemorySystem::GpuWrittenFigures TakeGpuWrittenFigures(u64 vblank);

#ifdef AZAHAR_CHECKED
    void CheckedClearArmedRange(PAddr addr, u32 size) {
        if (size == 0) {
            return;
        }
        const u64 last = u64{addr} + size - 1;
        for (u64 at = addr & ~CITRA_PAGE_MASK; at <= last; at += CITRA_PAGE_SIZE) {
            if (const auto page = CellPage(static_cast<PAddr>(at))) {
                checked_armed_valid[*page] = 0;
            }
        }
    }
#endif

private:
    struct VolatilePage {
        u32 page{};
        u32 same{};
        u32 looks_needed{1};
        u64 next_look{};
        u64 checksum{};
        u64 disarm_after{~u64{0}};
        u32 read_turn{};
        u64 read_vblank{};
        bool wanted{};
        u64 always_until{};
    };

    struct NotedStretch {
        u64 stretch{};
        u32 what{};
    };

    void NoteWrittenStretch(std::size_t page, u32 first, u32 last);
    void NoteGpuPages(PAddr addr, u32 size, u8 bit, GpuReference kind);
    void AddVolatile(std::size_t page, u64 vblank);

    std::pair<std::size_t, std::size_t> VolatileIn(PAddr addr, u32 size) const {
        if (size == 0 || volatile_pages.empty()) {
            return {0, 0};
        }
        const auto first = CellPage(addr);
        const auto last = CellPage(addr + size - 1);
        if (!first || !last || *last < *first) {
            return {0, volatile_pages.size()};
        }
        const auto by_page = [](const VolatilePage& entry, std::size_t page) {
            return entry.page < page;
        };
        const auto from =
            std::lower_bound(volatile_pages.begin(), volatile_pages.end(), *first, by_page);
        const auto to = std::lower_bound(from, volatile_pages.end(), *last + 1, by_page);
        return {static_cast<std::size_t>(from - volatile_pages.begin()),
                static_cast<std::size_t>(to - volatile_pages.begin())};
    }

    void NoteUnheldRead(PAddr addr, u32 size) {
        const auto first = CellPage(addr);
        const auto last = CellPage(addr + size - 1);
        if (!first || !last || *last < *first) {
            return;
        }
        for (std::size_t page = *first; page <= *last; page++) {
            if (volatile_flag[page].load(std::memory_order_relaxed) == 0 ||
                (snapshot_pages != nullptr && snapshot_slot[page] != 0)) {
                continue;
            }
            unheld_reads.fetch_add(1, std::memory_order_relaxed);
            if (volatile_flag[page].exchange(2, std::memory_order_relaxed) == 1) {
                std::scoped_lock lock{reference_mutex};
                unheld_pages.push_back(static_cast<u32>(page));
                has_unheld.store(true, std::memory_order_relaxed);
            }
        }
    }

#ifdef AZAHAR_CHECKED
    void CheckedArmPage(const PageHost& host, std::size_t page);
    void CheckedVerifyPage(const PageHost& host, std::size_t page, const char* when);
    void CheckedSweepArmed(const PageHost& host);

    std::vector<u64> checked_armed_hash;
    std::vector<u8> checked_armed_valid;
    std::vector<u32> checked_armed_list;
    std::size_t checked_armed_cursor{};
    std::unique_ptr<std::atomic<u8>[]> checked_gpu_touched;
#endif

    std::atomic<bool> track_references{false};
    std::mutex reference_mutex;
    std::vector<u32> new_references;
    std::vector<u32> new_transfer_references;
    std::vector<u32> new_written;
    std::vector<u8> reference_noted;
    u8 gpu_reader{1};
    std::vector<u8> reference_kind;
    std::vector<u64> reference_cells;
    std::vector<u64> written_cells_noted;
    std::unordered_map<u32, u64> written_bytes_noted;
    std::vector<std::array<u32, 3>> new_written_stretches;
    std::vector<u8> reference_state;
    std::vector<u32> to_arm;
    std::vector<u32> to_arm_transfer;
    std::vector<u32> to_shut;
    std::vector<u64> gpu_wrote;
    std::atomic<bool> note_written_anew{false};
    u64 next_note_written{};
    MemorySystem::GpuWrittenFigures gpu_written_figures;
    std::unordered_map<u32, u32> gpu_written_pages;
    std::vector<VolatilePage> volatile_pages;
    std::unique_ptr<std::atomic<u8>[]> volatile_flag;
    std::atomic<u32> volatile_count{0};
    std::vector<u32> unheld_pages;
    std::atomic<bool> has_unheld{false};
    std::atomic<u64> unheld_reads{};
    std::array<std::atomic<u32>, 5> first_reads{};
    u64 narrowed_out{};
    GuardPolicy policy{};
    std::vector<VolatilePage*> snapshot_wanted;
    u64 snapshot_bytes_copied{};
    const std::vector<u32>* snapshot_pages{};
    const u8* snapshot_bytes{};
    std::vector<u16> snapshot_slot;
    std::vector<u8> snapshot_read;
    std::atomic<u64> snapshot_given_sum{};
    std::atomic<u64> snapshot_read_sum{};
    std::atomic<u32> snapshot_turn{1};
    std::unique_ptr<std::atomic<u32>[]> snapshot_last_read;
    std::deque<std::vector<u8>> stitched;
    std::vector<u8> looks_taken;
    std::vector<u64> armed_again_at;
    u32 armed_again_count{};
    u32 written_again_count{};
    std::vector<u32> forgotten_pages;
    std::atomic<bool> has_forgotten{false};
    u32 forgotten_count{};
    std::array<NotedStretch, 4096> noted_stretches{};
};

} // namespace Memory
