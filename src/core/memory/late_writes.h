// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>
#include "common/common_types.h"
#include "core/memory/page_address.h"

namespace Memory {

/**
 * Late small readbacks policy & delivery queue (isolated from MemorySystem).
 *
 * For small surfaces the game reads back every frame, the rasterizer posts bytes asynchronously
 * (Post) and they are copied into guest memory at the next VBlank (Apply) while the game's
 * reads of that range are exempted from waiting on the GPU (IsExempt).
 *
 * Thread discipline:
 *  - `ranges` and `vblank`: Emulation thread mutates; `write_guard_mutex` protects structural
 *    mutations of `ranges` because RefreshWriteGuard reads `ranges` under `write_guard_mutex`.
 *  - `pending` and `has_pending`: Any thread posts under `mutex`; Emulation thread swaps in Apply.
 *  - Owned by value inside MemorySystem::Impl; zero virtual dispatch, inline hot path.
 */
class LateWrites {
public:
    struct Thresholds {
        /// VBlanks without a late write after which a stretch is read the usual way again
        /// (tuned for per-frame small GPU readbacks such as lens flare / visibility queries).
        static constexpr u64 RANGE_VBLANKS = 12;
        /// Maximum simultaneous late-readback stretches tracked before evicting the oldest.
        static constexpr std::size_t MAX_RANGES = 16;
    };

    struct Range {
        PAddr addr{};
        u32 size{};
        u64 last_vblank{};
    };

    u64 VBlank() const {
        return vblank;
    }

    void Reset(std::mutex& ranges_mutex) {
        {
            std::scoped_lock lock{ranges_mutex};
            ranges.clear();
        }
        {
            std::scoped_lock lock{mutex};
            pending.clear();
            has_pending.store(false, std::memory_order_relaxed);
        }
        vblank = 0;
    }

    u64 AdvanceVBlank() {
        return ++vblank;
    }

    const std::vector<Range>& Ranges() const {
        return ranges;
    }

    bool IsExempt(PAddr paddr, u32 size) const {
        for (const Range& range : ranges) {
            if (paddr >= range.addr && u64{paddr} + size <= u64{range.addr} + range.size &&
                vblank - range.last_vblank <= Thresholds::RANGE_VBLANKS) {
                return true;
            }
        }
        return false;
    }

    /// Refreshes an existing range or appends a new one (holding `ranges_mutex` only if inserting).
    /// Calls `on_refresh(addr, size)` for any evicted or newly exempted range.
    template <typename RefreshFn>
    void ExemptReads(PAddr addr, u32 size, std::mutex& ranges_mutex, RefreshFn&& on_refresh) {
        if (size == 0) {
            return;
        }
        for (Range& range : ranges) {
            if (range.addr == addr && range.size == size) {
                const bool was_over = vblank - range.last_vblank > Thresholds::RANGE_VBLANKS;
                range.last_vblank = vblank;
                if (was_over) {
                    on_refresh(addr, size);
                }
                return;
            }
        }
        std::optional<Range> dropped;
        {
            std::scoped_lock lock{ranges_mutex};
            if (ranges.size() >= Thresholds::MAX_RANGES) {
                dropped = ranges.front();
                ranges.erase(ranges.begin());
            }
            ranges.push_back({addr, size, vblank});
        }
        if (dropped) {
            on_refresh(dropped->addr, dropped->size);
        }
        on_refresh(addr, size);
    }

    void Post(PAddr addr, std::vector<u8>&& bytes) {
        std::scoped_lock lock{mutex};
        pending.emplace_back(addr, std::move(bytes));
        has_pending.store(true, std::memory_order_release);
    }

    /// Delivers posted late writes into guest memory and invokes `on_refresh(addr, size)` for
    /// ranges whose exemption state changed, and `on_written(addr, size)` after each copy.
    template <typename GetPtrFn, typename RefreshFn, typename WrittenFn>
    void Apply(GetPtrFn&& get_ptr, RefreshFn&& on_refresh, WrittenFn&& on_written) {
        for (const Range& range : ranges) {
            if (vblank - range.last_vblank == Thresholds::RANGE_VBLANKS + 1) {
                on_refresh(range.addr, range.size);
            }
        }
        if (!has_pending.load(std::memory_order_acquire)) {
            return;
        }
        std::vector<std::pair<PAddr, std::vector<u8>>> writes;
        {
            std::scoped_lock lock{mutex};
            writes.swap(pending);
            has_pending.store(false, std::memory_order_relaxed);
        }
        for (const auto& [addr, bytes] : writes) {
            for (Range& range : ranges) {
                if (addr >= range.addr &&
                    u64{addr} + bytes.size() <= u64{range.addr} + range.size &&
                    vblank - range.last_vblank <= Thresholds::RANGE_VBLANKS + 1) {
                    if (u8* const target = get_ptr(addr)) {
                        std::memcpy(target, bytes.data(), bytes.size());
                        on_written(addr, static_cast<u32>(bytes.size()));
                    }
                    const bool was_over = vblank - range.last_vblank > Thresholds::RANGE_VBLANKS;
                    range.last_vblank = vblank;
                    if (was_over) {
                        on_refresh(range.addr, range.size);
                    }
                    break;
                }
            }
        }
    }

private:
    std::vector<Range> ranges;
    u64 vblank{};
    std::mutex mutex;
    std::vector<std::pair<PAddr, std::vector<u8>>> pending;
    std::atomic<bool> has_pending{false};
};

} // namespace Memory
