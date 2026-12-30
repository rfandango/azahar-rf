// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <utility>
#include "common/common_types.h"

namespace VideoCore {

/**
 * Isolated zero-cost render-ahead pacing policy for GPU (Phase 2 C-3).
 *
 * Some games do not wait for VBlank: they render into one of several top-screen buffers as fast
 * as the modelled GPU finishes their work and show the newest at each VBlank (e.g. Luigi's
 * Mansion: Dark Moon producing 4 images per 3 VBlanks). Holding the completion of a second image
 * within one VBlank period paces the game to VBlank, while requiring a sustained history
 * (`PERIODS_AHEAD`) avoids delaying light startup bursts (e.g. A Link Between Worlds after its
 * opening dream).
 *
 * Pure C++ with no GPU/GSP/Pica dependencies so it can be unit-tested headlessly.
 */
class PacingPolicy {
public:
    struct Thresholds {
        /// Number of recent VBlank periods (in the 32-period rolling window) that must finish a
        /// second top-screen image before pacing engages (avoids false positives on startup bursts
        /// such as A Link Between Worlds at 120 Hz while catching Luigi's Mansion: Dark Moon).
        static constexpr int PERIODS_AHEAD = 4;
    };

    /// Records a top-screen left-eye buffer address displayed to the user.
    void NoteShown(PAddr left) noexcept {
        if (left == 0) {
            return;
        }
        if (std::ranges::find(shown, left) == shown.end()) {
            shown[shown_next++ % shown.size()] = left;
        }
    }

    void SetStride(u32 stride_) noexcept {
        stride = stride_;
    }

    [[nodiscard]] u32 Stride() const noexcept {
        return stride;
    }

    /// Returns the bytes a display transfer writes. The output size in its registers is the one
    /// before downscaling: a transfer that averages 2x1 or 2x2 pixels writes a half or a quarter
    /// of it.
    [[nodiscard]] static constexpr u32 TransferExtent(u32 width, u32 height, u32 bytes_per_pixel,
                                                      bool halves_width,
                                                      bool halves_height) noexcept {
        return (halves_width ? width / 2 : width) * (halves_height ? height / 2 : height) *
               bytes_per_pixel;
    }

    /// Returns the displayed top-screen buffer overlapped by `[output_start, output_start +
    /// output_extent)`, or 0 if the transfer does not target a known displayed top-screen buffer.
    [[nodiscard]] PAddr FindShownTarget(PAddr output_start, u32 output_extent,
                                        u32 buffer_size) const noexcept {
        if (output_start == 0) {
            return 0;
        }
        PAddr target = 0;
        for (const PAddr buffer : shown) {
            if (buffer != 0 && output_start < buffer + buffer_size &&
                buffer < output_start + output_extent) {
                target = buffer;
            }
        }
        return target;
    }

    /// Notes that a second top-screen image finished within the current VBlank period and returns
    /// whether the game has demonstrated sustained render-ahead behaviour.
    [[nodiscard]] bool NoteAheadAndCheck() noexcept {
        ahead_now = true;
        return std::popcount(ahead_history) >= Thresholds::PERIODS_AHEAD;
    }

    /// Evaluates whether a completing transfer into `target` should be held until the next VBlank.
    [[nodiscard]] bool ShouldHold(PAddr target, bool paced_enabled) noexcept {
        return paced_enabled && target != 0 && filled != 0 && filled != target && held == 0 &&
               NoteAheadAndCheck();
    }

    /// Marks `target` as held until VBlank with the interrupt `delay`.
    void Hold(PAddr target, u64 delay) noexcept {
        held = target;
        held_delay = delay;
    }

    /// Marks `target` as filled during the current VBlank period.
    void NoteFilled(PAddr target) noexcept {
        if (target != 0) {
            filled = target;
        }
    }

    /// Marks that the one-time pacing info log has been emitted; returns true on the first call.
    [[nodiscard]] bool MarkReported() noexcept {
        return !std::exchange(reported, true);
    }

    /// Advances the rolling VBlank window at VBlank end.
    void EndPeriod() noexcept {
        ahead_history = (ahead_history << 1) | (ahead_now ? 1u : 0u);
        ahead_now = false;
    }

    [[nodiscard]] bool HasHeld() const noexcept {
        return held != 0;
    }

    [[nodiscard]] u64 HeldDelay() const noexcept {
        return held_delay;
    }

    /// Releases the currently held transfer (moving it into `filled`).
    void ReleaseHeld() noexcept {
        filled = std::exchange(held, 0);
    }

    void ClearFilled() noexcept {
        filled = 0;
    }

    /// Resets transient pacing state on settings/state-load boundary when no transfer is held.
    void ResetTransient() noexcept {
        if (held == 0) {
            filled = 0;
            ahead_history = 0;
            ahead_now = false;
        }
    }

    /// Full reset (e.g. `GPU::ClearAll`).
    void ResetAll() noexcept {
        *this = PacingPolicy{};
    }

private:
    std::array<PAddr, 4> shown{};
    u32 shown_next{};
    PAddr filled{};
    PAddr held{};
    u64 held_delay{};
    u32 ahead_history{};
    bool ahead_now{};
    bool reported{};
    u32 stride{};
};

} // namespace VideoCore
