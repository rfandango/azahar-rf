// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>
#include "common/common_types.h"

namespace Core {

/**
 * Dirty-page undo log for 3DS guest RAM (FCRAM + VRAM + N3DS extra RAM + DSP RAM).
 *
 * Stores original 4 KiB page contents BEFORE the first write to each page during a
 * speculative Run-Ahead frame:
 * - Commit(): O(1) discard of undo entries (zero RAM restored; speculative writes stay).
 * - Rollback(): replays only the modified 4 KiB pages back into guest RAM and reports
 *   their physical byte ranges so the GPU rasterizer cache can invalidate only those pages.
 *
 * Maintains a bounded "hot set" of frequently-written pages that are pre-copied at the
 * start of speculation with zero page faults / zero mprotect calls, plus optional
 * POSIX mprotect + chained SIGSEGV write-protection on AddressSpaceView for cold pages
 * (leaving SharedBacking itself untouched so VK_EXT_external_memory_host stays safe).
 */
class RunAheadRamDelta {
public:
    static constexpr std::size_t PAGE_SIZE = 4096;
    static constexpr std::size_t PAGE_BITS = 12;
    /// Maximum concurrent undo-log slots in the ring (matches RunAheadPolicy::MAX_RUN_AHEAD_FRAMES).
    static constexpr std::uint32_t MAX_SLOTS = 2;

    struct Region {
        u8* base{};
        std::size_t size{};
        u32 paddr_base{}; ///< Physical address base (0 if non-GPU region, e.g. DSP RAM)
        bool gpu_visible{};
        bool always_hot{}; ///< Always pre-copied upfront (e.g. 512 KiB DSP RAM)
    };

    struct RestoredPage {
        u32 paddr{};
        u32 size{};
        bool gpu_visible{};
    };

    struct FaultView {
        u8* view_base{};
        std::size_t view_size{};
        /// Pointer to PageTable::pointers.raw (1,048,576 entries) to map view vaddr -> backing ptr.
        u8* const* page_ptrs{};
    };

    RunAheadRamDelta();
    ~RunAheadRamDelta();

    RunAheadRamDelta(const RunAheadRamDelta&) = delete;
    RunAheadRamDelta& operator=(const RunAheadRamDelta&) = delete;

    /// Binds guest RAM regions (FCRAM, VRAM, N3DS extra, DSP) and allocates the undo slab lazily.
    void Configure(std::span<const Region> regions, std::uint32_t max_undo_pages,
                   std::uint32_t max_hot_pages);

    /// Registers/updates the active AddressSpaceView for hardware write-protection of cold pages.
    /// Pass empty FaultView to disable hardware write-protection (software RecordWrite only).
    void SetFaultView(const FaultView& view);

    /// Disarms cold-page protection and invalidates the cached FaultView so the next
    /// SetFaultView() call rebuilds `mapped_runs` (required after a VMA rollback).
    void InvalidateFaultView();

    /// Begins a new speculative frame slot in the N-slot ring: lazily allocates the slot slab,
    /// backs up always-hot regions + hot-set pages, and arms cold-page write protection.
    void BeginSpeculation();

    /// Seals the currently active speculative slot without popping older slots (used between
    /// intermediate priming frames when run-ahead depth N > 1). Clears per-page dirty_flags so
    /// the next speculative frame can capture subsequent writes to the same pages.
    void SealActiveSlot();

    /// Records an impending software/HLE/GPU write to [ptr, ptr + size) inside a configured region.
    /// Safe to call multiple times for the same page; only the first write captures the original
    /// 4 KiB page.
    void RecordWritePtr(const void* ptr, std::size_t size);

    /// Records an impending write by physical address (for GPU-visible FCRAM/VRAM writes).
    void RecordWritePAddr(u32 paddr, std::size_t size);

    /// Records that [vaddr_offset, vaddr_offset + length) in `view_base` was (re)mapped writable
    /// (e.g. by PageTable::Pointers::ApplyToView when RasterizerCache un-marks a surface or the
    /// guest maps new memory). Ensures those view pages are added to `mapped_runs` and re-armed
    /// to PROT_READ on the next speculative frame instead of staying permanently writable.
    void NoteViewMappedWritable(const u8* view_base, std::size_t vaddr_offset, std::size_t length);

    /// Handles a SIGSEGV write fault at `fault_addr` inside the active FaultView.
    /// Async-signal-safe: captures original 4 KiB page into the pre-allocated undo slab,
    /// restores PROT_READ|PROT_WRITE on the faulting view page, and returns true if handled.
    bool HandleFault(void* fault_addr);

    /// Commits the oldest speculative slot in O(1): updates hot-set tracking on the just-finished
    /// frame, pops the oldest slot (when `keep_armed` is true) or clears all slots and disarms
    /// write protection (when `keep_armed` is false).
    void Commit(bool keep_armed = false);

    /// Reconstructs the canonical RAM state at the oldest buffered slot by replaying all N
    /// buffered undo slots in reverse chronological order. Appends sorted, deduplicated restored
    /// GPU-visible page ranges to `out_restored` (if non-null). When `keep_armed` is true, leaves
    /// cold write-protection armed in passthrough-unprotect mode during canonical re-simulation.
    void Rollback(std::vector<RestoredPage>* out_restored = nullptr, bool keep_armed = false);

    /// Disarms protection and clears all state (e.g. on reset or save-state load).
    void Reset();

    bool IsTracking() const {
        return tracking.load(std::memory_order_acquire);
    }

    bool Overflowed() const;

    std::uint32_t BufferedSlotCount() const {
        return ring_count;
    }

    std::uint32_t DirtyPageCount() const {
        const std::uint32_t raw = undo_count.load(std::memory_order_relaxed);
        return raw < max_undo_pages ? raw : max_undo_pages;
    }

    std::uint32_t HotPageCount() const {
        return static_cast<std::uint32_t>(hot_pages.size());
    }

    std::uint32_t LastFaultCount() const {
        return last_fault_count;
    }

    /// Global active instance pointer for the chained POSIX SIGSEGV handler.
    static RunAheadRamDelta* ActiveFaultInstance();

private:
    struct UndoEntry {
        std::uint32_t global_page{};
        u8* backing_ptr{};
        u32 paddr{};
        bool gpu_visible{};
        bool always_hot{};
        bool from_fault{};
    };

    struct MappedRun {
        std::size_t start_vp{};
        std::size_t end_vp{};
    };

    struct UndoSlot {
        std::vector<u8> slab;
        std::vector<UndoEntry> entries;
        std::uint32_t count{};
        std::uint32_t pre_captured_count{};
        bool overflowed{};
    };

    bool CapturePage(std::uint32_t global_page, u8* backing_ptr, u32 paddr, bool gpu_visible,
                     bool always_hot = false, bool from_fault = false);
    bool FindGlobalPageByPtr(const u8* ptr, std::uint32_t& out_global_page,
                             u8*& out_backing_page, u32& out_paddr, bool& out_gpu_visible) const;
    void RebuildMappedRuns();
    void DrainPendingWritableRuns(bool protect_cold_pages);
    void MergeMappedRun(std::size_t start_vp, std::size_t end_vp);
    void ClearDirtyFlagsForSlot(const UndoSlot& slot);
    void UpdateHotSet(const UndoSlot& slot);
    void ArmColdProtection();
    void RearmUnprotectedPages();
    void DisarmColdProtection();
    void InstallSignalHandlerIfNeeded();
    void UninstallSignalHandlerIfNeeded();

    std::vector<Region> regions;
    std::vector<std::uint32_t> region_page_offsets;
    std::uint32_t total_pages{};
    std::vector<MappedRun> mapped_runs;

    std::uint32_t max_undo_pages{};
    std::uint32_t max_hot_pages{};

    /// Pre-allocated N-slot undo ring (lazily allocated per slot so N=1 uses only 1 slot).
    std::array<UndoSlot, MAX_SLOTS> slots;
    std::uint32_t ring_head{};
    std::uint32_t ring_count{};
    std::uint32_t active_slot_idx{};
    bool has_active_slot{};
    /// Direct raw pointers to the currently recording slot for async-signal-safe CapturePage().
    u8* active_slab_ptr{};
    UndoEntry* active_entries_ptr{};
    std::atomic<std::uint32_t> undo_count{0};

    /// Per-global-page atomic dirty state for the current speculative frame (~68 KiB):
    /// 0 = clean, 1 = capture in progress, 2 = captured in undo_slab.
    /// Lock-free and async-signal-safe across concurrent Emulation Thread + GPU Thread writes.
    std::unique_ptr<std::atomic<u8>[]> dirty_flags;
    /// Per-global-page hot-set membership & streak counters.
    std::vector<u8> is_hot;
    std::vector<u8> dirty_streak;
    std::vector<u8> clean_streak;
    std::vector<std::uint32_t> hot_pages;
    bool hot_pages_sorted{true};
    /// Last faulted view page pointer for each global page so demotion can re-arm just that
    /// page via RearmUnprotectedPages() without triggering a full ArmColdProtection() scan.
    std::vector<void*> page_view_ptr;

    /// View pages temporarily un-protected during the current frame (for O(dirty) re-arm).
    std::vector<void*> unprotected_view_pages;
    std::atomic<std::uint32_t> unprotected_view_count{0};
    bool view_armed{};

    /// View ranges mapped writable via ApplyToView since the last BeginSpeculation/Disarm.
    std::mutex pending_runs_mutex;
    std::vector<MappedRun> pending_writable_runs;

    FaultView fault_view{};
    std::atomic<bool> tracking{false};
    std::atomic<bool> passthrough_unprotect{false};
    std::atomic<bool> overflowed{false};
    std::atomic<std::uint32_t> frame_faults{0};
    std::uint32_t last_fault_count{};
    std::uint32_t pre_captured_count{};
    std::uint32_t commit_count{};
};

} // namespace Core
