// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include "common/common_types.h"

namespace VideoCore {

/**
 * Isolated zero-cost recurring small-readback promotion policy for RasterizerCache.
 *
 * Identifies small single-level colour or depth/stencil targets (`<= LATE_PIXELS`) that the guest
 * reads back on at least `LATE_STREAK` recurring frames (within `LATE_FRAME_GAP` frames of the
 * previous read), promoting them to asynchronous one-frame-late readbacks so the CPU avoids
 * stalling on the GPU.
 *
 * Pure C++ with no Vulkan or RasterizerCache dependencies for headless unit testing.
 */
class LateReadbackPolicy {
public:
    struct Thresholds {
        /// Max pixel count of a small colour or depth/stencil target eligible for async
        /// one-frame-late readback.
        static constexpr u32 LATE_PIXELS = 256;
        /// Consecutive recurring readback frames required before promoting to late readback.
        static constexpr u32 LATE_STREAK = 8;
        /// Max frame gap between two reads to continue the recurring-readback streak.
        static constexpr u64 LATE_FRAME_GAP = 4;
        /// Max tracked recurring small readback surfaces.
        static constexpr std::size_t MAX_ENTRIES = 16;
    };

    struct Entry {
        PAddr addr{};
        u32 size{};
        u64 last_read_frame{};
        u32 streak{};
        bool late{};
    };

    struct Decision {
        bool promoted{};
        bool newly_promoted{};
        std::size_t slot{};
    };

    [[nodiscard]] static constexpr bool IsEligible(u32 width, u32 height, u32 levels) noexcept {
        return levels == 1 && static_cast<u64>(width) * height <= Thresholds::LATE_PIXELS;
    }

    /// Records a guest CPU readback of `(addr, size)` on `frame`.
    [[nodiscard]] Decision NoteRead(PAddr addr, u32 size, u64 frame) noexcept {
        std::size_t slot = count;
        for (std::size_t i = 0; i < count; i++) {
            if (entries[i].addr == addr && entries[i].size == size) {
                slot = i;
                break;
            }
        }
        if (slot == count) {
            if (count >= Thresholds::MAX_ENTRIES) {
                return {};
            }
            entries[count] = Entry{.addr = addr, .size = size};
            slot = count++;
        }
        Entry& entry = entries[slot];
        if (frame != entry.last_read_frame) {
            entry.streak = (entry.last_read_frame != 0 &&
                            frame - entry.last_read_frame <= Thresholds::LATE_FRAME_GAP)
                               ? entry.streak + 1
                               : 1;
            entry.last_read_frame = frame;
        }
        if (entry.streak < Thresholds::LATE_STREAK) {
            return Decision{.promoted = false, .newly_promoted = false, .slot = slot};
        }
        const bool newly = !entry.late;
        entry.late = true;
        return Decision{.promoted = true, .newly_promoted = newly, .slot = slot};
    }

    [[nodiscard]] std::size_t Count() const noexcept {
        return count;
    }

    [[nodiscard]] const Entry& EntryAt(std::size_t index) const noexcept {
        return entries[index];
    }

    void Reset() noexcept {
        entries = {};
        count = 0;
    }

private:
    std::array<Entry, Thresholds::MAX_ENTRIES> entries{};
    std::size_t count{};
};

} // namespace VideoCore
