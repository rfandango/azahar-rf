// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include "common/common_types.h"
#include "common/logging/log.h"

namespace Vulkan {

/**
 * Isolated zero-cost per-target A/B timing policy for depth-first rendering.
 *
 * Alternates frames with and without depth-first rendering in a balanced (with, without,
 * without, with) trial window so drift cancels out, compares GPU pass times, keeps the winner
 * with exponential backoff on losses, and periodically re-tests.
 *
 * Pure C++ with no Vulkan handles so it can be unit-tested headlessly.
 */
class DepthFirstPolicy {
public:
    struct Thresholds {
        /// Minimum eligible solid draws in the prior frame for a pass to enter A/B trials
        /// (Luigi's Mansion ~12 small draws stays off; MH4U scene has 80+ solid draws).
        static constexpr u32 MIN_ELIGIBLE = 12;
        /// Frames per turn in the 4-turn (with, without, without, with) trial.
        static constexpr u32 TURN_FRAMES = 8;
        /// Total frames of A/B trial turns before evaluating GPU pass times.
        static constexpr u32 TRIAL_FRAMES = 4 * TURN_FRAMES;
        /// Extra frames to wait for trailing GPU timestamp queries to retire.
        static constexpr u32 WAIT_FRAMES = 30;
        /// Minimum timed passes in each arm required to accept a trial decision.
        static constexpr u32 MIN_PASSES = 10;
        /// Frames a winning decision holds before re-trialing (~20 s at 60 fps).
        static constexpr u32 HOLD_FRAMES = 1200;
        /// Maximum hold backoff after repeated losing trials (~5 min at 60 fps).
        static constexpr u32 LONGEST_HOLD = 16 * HOLD_FRAMES;
        /// Warm-up frames a newly seen target runs normally before its first trial (avoids
        /// measuring during scene-load shader compilation).
        static constexpr u32 WARM_FRAMES = 180;
        /// Speedup margin required for depth-first to beat plain rendering (3% > turn noise).
        static constexpr double WIN_RATIO = 0.97;
    };

    struct Target {
        enum class State : u8 { Trying, On, Off };
        u64 framebuffer{};
        /// Packed viewport rectangle so distinct sub-passes in the same buffer track separately.
        u64 area{};
        u64 frame{};
        /// Eligible draws in the current and previous frames.
        u32 eligible{};
        u32 eligible_before{};
        State state{State::Off};
        u32 frames{};
        bool on_now{};
        bool decided_before{};
        bool decided_on{};
        /// Frames the current decision holds before the next trial.
        u32 hold{Thresholds::WARM_FRAMES};
        /// Accumulated GPU pass times in nanoseconds ([0] without, [1] with depth-first).
        std::array<u64, 2> time_ns{};
        std::array<u32, 2> passes{};
    };

    /// Looks up a known target without inserting one (used for non-eligible draws).
    Target* Known(u64 framebuffer, u64 area, u64 frame) {
        for (Target& target : targets) {
            if (target.framebuffer == framebuffer && target.area == area) {
                if (target.frame != frame) {
                    NextFrame(target, frame);
                }
                return &target;
            }
        }
        return nullptr;
    }

    /// Looks up or allocates (LRU) a target entry and advances it to `frame`.
    Target& TargetFor(u64 framebuffer, u64 area, u64 frame) {
        Target* found = nullptr;
        Target* oldest = &targets[0];
        for (Target& target : targets) {
            if (target.framebuffer == framebuffer && target.area == area) {
                found = &target;
                break;
            }
            if (target.frame < oldest->frame) {
                oldest = &target;
            }
        }
        if (!found) {
            *oldest = Target{};
            // Targets sharing a framebuffer synchronize trial phases so pass times are pure.
            for (const Target& other : targets) {
                if (&other != oldest && other.framebuffer == framebuffer && other.frame != 0) {
                    *oldest = other;
                    oldest->eligible = 0;
                    oldest->eligible_before = 0;
                    break;
                }
            }
            oldest->framebuffer = framebuffer;
            oldest->area = area;
            found = oldest;
        }
        if (found->frame != frame) {
            NextFrame(*found, frame);
        }
        return *found;
    }

    /// Records GPU pass timing from RenderManager for any target on `framebuffer` in a trial.
    void NotePassTime(u64 framebuffer, bool with_depth_first, u64 time_ns, u32 passes) {
        const std::size_t arm = with_depth_first ? 1 : 0;
        for (Target& target : targets) {
            if (target.framebuffer == framebuffer && target.state == Target::State::Trying) {
                target.time_ns[arm] += time_ns;
                target.passes[arm] += passes;
            }
        }
    }

    void Reset() {
        targets = {};
    }

    [[nodiscard]] std::array<Target, 8>& Targets() noexcept {
        return targets;
    }

private:
    void NextFrame(Target& target, u64 frame) {
        using State = Target::State;
        target.eligible_before = target.eligible;
        target.eligible = 0;
        target.frame = frame;
        target.frames++;
        if (target.state != State::Trying) {
            target.on_now = target.state == State::On;
            if (target.frames <= target.hold) {
                return;
            }
            target.state = State::Trying;
            target.frames = 1;
            target.time_ns = {};
            target.passes = {};
        }
        if (target.frames <= Thresholds::TRIAL_FRAMES) {
            // With, without, without, with: linear drift cancels across arms.
            const u32 turn = (target.frames - 1) / Thresholds::TURN_FRAMES;
            target.on_now = turn == 0 || turn == 3;
            return;
        }
        target.on_now = false;
        const bool measured =
            target.passes[0] >= Thresholds::MIN_PASSES && target.passes[1] >= Thresholds::MIN_PASSES;
        if (!measured && target.frames <= Thresholds::TRIAL_FRAMES + Thresholds::WAIT_FRAMES) {
            return;
        }
        const double without =
            measured ? static_cast<double>(target.time_ns[0]) / target.passes[0] : 0.0;
        const double with =
            measured ? static_cast<double>(target.time_ns[1]) / target.passes[1] : 0.0;
        const bool on = measured && with < Thresholds::WIN_RATIO * without;
        if (measured && (!target.decided_before || on != target.decided_on)) {
            LOG_INFO(Render_Vulkan,
                     "Depth first for the passes into {:X}: {:.2f} ms a pass against {:.2f} "
                     "without, over {} and {} passes of about {} such draws: {}",
                     target.framebuffer, with / 1e6, without / 1e6, target.passes[1],
                     target.passes[0], target.eligible_before,
                     on ? "kept for now" : "left for now");
        }
        target.decided_before = target.decided_before || measured;
        target.decided_on = measured ? on : target.decided_on;
        target.state = on ? State::On : State::Off;
        target.hold =
            on ? Thresholds::HOLD_FRAMES
               : std::min(std::max(target.hold, Thresholds::HOLD_FRAMES / 2) * 2,
                          Thresholds::LONGEST_HOLD);
        target.frames = 0;
        target.on_now = on;
    }

    std::array<Target, 8> targets{};
};

} // namespace Vulkan
