// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <cstddef>
#include "common/common_types.h"

namespace Memory {

/**
 * Isolated zero-cost predictor policy for GpuGuard (Phase 2 C-1).
 *
 * Separates heuristic prediction decisions (volatile-page cap, quiet re-arm backoff, expiry,
 * narrow-copy profitability window, GPU-written page return) from synchronization, page-table
 * marking, and snapshot buffer mechanics inside GpuGuard.
 *
 * Pure C++ with no locks or MemorySystem dependencies so it can be unit-tested headlessly.
 */
class GuardPolicy {
public:
    struct Thresholds {
        /// Cap on simultaneous volatile pages copied per hand-over.
        static constexpr std::size_t MAX_VOLATILE_PAGES = 1024;
        /// VBlanks between checks of whether a volatile page has gone quiet (Resident Evil:
        /// Revelations copied 1.9..9 MB/VBlank after room loads before quiet re-arm).
        static constexpr u64 LOOK_EVERY = 16;
        /// Max consecutive quiet looks before re-arming a page that repeatedly went volatile again.
        static constexpr u32 MOST_LOOKS = 64;
        /// Quiet VBlanks after re-arming before resetting `looks_needed` back to 1.
        static constexpr u64 CALM_AFTER = 900;
        /// VBlanks without the decoder reading a volatile page's copy before forgetting it
        /// (Kid Icarus: Uprising left 192 of 387 pages unused after state load).
        static constexpr u64 FORGET_AFTER = 900;
        /// VBlanks a page read without a copy (narrow-copy miss) is forced-copied for every list.
        static constexpr u64 ALWAYS_COPIED_FOR = 600;
        /// Narrow-copy profitability window (lists) before re-evaluating whether to pause.
        static constexpr u32 FOLLOW_WINDOW = 64;
        /// Minimum draws saved per copied page for narrow-copy tracking to beat copying whole pages.
        static constexpr u64 DRAWS_A_PAGE = 4;
        /// Initial VBlanks to pause narrow-copy tracking when a window fails to break even.
        static constexpr u64 FOLLOW_PAUSE_FIRST = 300;
        /// Maximum VBlanks narrow-copy tracking pauses after repeated unprofitable windows.
        static constexpr u64 FOLLOW_PAUSE_MOST = 1800;
        /// VBlanks between re-noting GPU-written pages so stale ones can be returned to the game.
        static constexpr u64 WRITTEN_NOTED_EVERY = 120;
        /// VBlanks without a GPU write before a page written by the game is returned to it.
        static constexpr u64 WRITTEN_FOR = 240;
    };

    /// Pure volatile-page backoff decision when a previously re-armed page is written again.
    [[nodiscard]] static u32 LooksNeededOnRepromotion(u8 previous_looks, u64 quiet_vblanks) noexcept {
        if (quiet_vblanks > Thresholds::CALM_AFTER) {
            return 1;
        }
        return std::min<u32>(static_cast<u32>(previous_looks) * 2u, Thresholds::MOST_LOOKS);
    }

    /// Whether a GPU-written page has been idle long enough to hand back to the game on write.
    [[nodiscard]] static bool ShouldGiveBackWritten(u64 age_vblanks) noexcept {
        return age_vblanks > Thresholds::WRITTEN_FOR;
    }

    /// Whether narrow-copy draw following is currently unpaused at `vblank`.
    [[nodiscard]] bool IsDrawFollowingActive(u64 vblank) const noexcept {
        return vblank >= follow_paused_until;
    }

    /// Records how many volatile page copies were avoided on a narrowed list hand-over.
    void NoteSavedCopies(u64 saved) noexcept {
        follow_saved += saved;
    }

    /// Records draws scanned on a list; every FOLLOW_WINDOW lists evaluates profitability and
    /// backs off if scanning draws costs more than copying the skipped pages.
    void NoteDrawsFollowed(u32 draws, u64 vblank) noexcept {
        follow_draws += draws;
        if (++follow_lists < Thresholds::FOLLOW_WINDOW) {
            return;
        }
        if (follow_saved * Thresholds::DRAWS_A_PAGE < follow_draws) {
            follow_paused_until = vblank + follow_pause;
            follow_pause = std::min(follow_pause * 2, Thresholds::FOLLOW_PAUSE_MOST);
        } else {
            follow_pause = Thresholds::FOLLOW_PAUSE_FIRST;
        }
        follow_draws = 0;
        follow_saved = 0;
        follow_lists = 0;
    }

    [[nodiscard]] u64 PausedUntil() const noexcept {
        return follow_paused_until;
    }

    void Reset() noexcept {
        follow_lists = 0;
        follow_draws = 0;
        follow_saved = 0;
        follow_pause = Thresholds::FOLLOW_PAUSE_FIRST;
        follow_paused_until = 0;
    }

private:
    u32 follow_lists{};
    u64 follow_draws{};
    u64 follow_saved{};
    u64 follow_pause{Thresholds::FOLLOW_PAUSE_FIRST};
    u64 follow_paused_until{};
};

} // namespace Memory
