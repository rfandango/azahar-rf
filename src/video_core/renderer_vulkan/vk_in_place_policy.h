// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <chrono>
#include <functional>
#include <optional>
#include <utility>
#include <vector>
#include "common/common_types.h"

namespace Vulkan {

/**
 * Isolated zero-Vulkan page state machine for reading guest vertex and index data in place
 * (directly from GuestMemory rather than copying each draw).
 *
 * - A page is first watched for `CALM_FRAMES` frames while still copied; once it survives
 *   untouched, it promotes to `InPlace` and calls `settle` once.
 * - A CPU write to a watched page ends in-place reading, returns the GPU tick the write must
 *   wait for (or 0), and backs off with exponential retry (`RETRY_FRAMES << failures`).
 * - A page read too often via slow paths (`READ_LIMIT` within `READ_WINDOW`) is also given up.
 *
 * Pure C++ header with no `<vulkan/vulkan.hpp>` dependency so it can be unit-tested headlessly.
 */
class InPlaceData {
public:
    /// Has a stretch of emulated memory watched or no longer, see
    /// Memory::MemorySystem::RasterizerMarkRegionWatched
    using Mark = std::function<void(PAddr addr, u32 size, bool watch)>;
    /// Called for a page that is read in place from now on. May be empty.
    using Settle = std::function<void(PAddr addr, u32 size)>;

    InPlaceData(Mark mark, Settle settle, bool log);

    /// Whether a draw whose commands go to the GPU under `tick` may read the `size` bytes at
    /// `addr` in place
    [[nodiscard]] bool Use(PAddr addr, u32 size, u64 tick);

    /// The emulation is about to write the stretch. Returns the tick the GPU has to be done
    /// with before it may, zero if there is nothing to wait for. `gpu_tick` is how far the
    /// GPU is known to have come.
    [[nodiscard]] u64 OnWrite(PAddr addr, u32 size, u64 gpu_tick);

    /// The emulation reads the stretch the long way
    void OnRead(PAddr addr, u32 size);

    /// A write waited this long for the GPU
    void NoteWait(std::chrono::nanoseconds duration) {
        ++waits;
        waited += duration;
    }

    /// Once a frame
    void OnFrame();

    /// Gives up every page and starts over, when the rasterizer's caches are dropped
    void Reset();

    /// Counts up whenever a page stops being read in place. While it stands still, nothing
    /// that was read in place has been written: what was worked out from such data (the
    /// range of a draw's indices) still holds.
    [[nodiscard]] u64 Generation() const {
        return generation;
    }

private:
    enum class State : u8 {
        Unknown, ///< Not drawn from yet
        Trial,   ///< Watched; its data is copied until it has been left alone long enough
        InPlace, ///< Watched; its data is read where it is
        Copied,  ///< Written or read too often while watched: copied, tried anew later
    };

    struct Page {
        u64 last_use{};    ///< Tick of the last draw that reads it in place
        u32 frame{};       ///< Trial: the last frame it was drawn from
        u32 retry{};       ///< Copied: the frame from which it is tried anew
        u32 read_window{}; ///< The stretch of frames `reads` belongs to
        u16 calm{};        ///< Trial: frames it was drawn from since it is watched
        u16 reads{};
        State state{State::Unknown};
        u8 failures{}; ///< How often a trial or the use in place ended
    };

    [[nodiscard]] std::optional<std::pair<u32, u32>> PagesOf(PAddr addr, u32 size) const;
    [[nodiscard]] static PAddr AddressOf(u32 page);
    void GiveUp(u32 index);

    Mark mark;
    Settle settle;
    bool log;
    std::vector<Page> pages;
    u32 frame{};
    u32 watched{};
    u64 generation{1};
    // Since the last line in the log
    u32 report_frames{};
    u32 begun{};
    u32 promoted{};
    u32 ended_by_write{};
    u32 ended_by_read{};
    u32 waits{};
    std::chrono::nanoseconds waited{};
};

} // namespace Vulkan
