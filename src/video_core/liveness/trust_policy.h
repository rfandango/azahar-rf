// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <unordered_map>
#include "common/common_types.h"

namespace VideoCore {

/// Summary verdict for one work-step key produced by a two-frame liveness analysis.
struct LivenessOutcome {
    u64 key{};
    bool needed{};
    bool kept_for_later{};
};

/**
 * Isolated zero-cost trust, streak, and exponential-backoff policy for FrameLiveness.
 *
 * Decides when a work key has been unneeded for enough consecutive frames (`REQUIRED_UNNEEDED`)
 * to start omitting it, manages exponential distrust backoff (`DISTRUST_FRAMES` doubled up to
 * `MAX_DISTRUST_DOUBLINGS`, resetting after `CALM_MULTIPLIER * last_distrust` quiet frames) on
 * misprediction, applies hysteresis (`CHANGE_HELD_FOR`) to active-omission transitions, and ages
 * stale verdict entries (`FORGET_AFTER`).
 *
 * Pure C++ with no GPU, PICA, or Vulkan dependencies so it can be unit-tested headlessly.
 */
class LivenessTrustPolicy {
public:
    struct Thresholds {
        /// Consecutive two-frame looks finding a work key unneeded before leaving it out.
        static constexpr u16 REQUIRED_UNNEEDED = 30;
        /// Initial frames to render everything after a wrong guess (Kid Icarus: 600 caused 180s
        /// lost across 4 scene changes; 150 bounds cost while still catching repeated transitions).
        static constexpr u32 DISTRUST_FRAMES = 150;
        /// Maximum doublings of DISTRUST_FRAMES on back-to-back wrong guesses (150 * 2^5 = 4800).
        static constexpr u32 MAX_DISTRUST_DOUBLINGS = 5;
        /// Multiplier of `last_distrust` quiet frames required to reset exponential backoff to 0.
        static constexpr u64 CALM_MULTIPLIER = 8;
        /// Frames without seeing a work key before evicting its verdict entry.
        static constexpr u32 FORGET_AFTER = 600;
        /// Hysteresis frames before transitioning `leaving_out` state for status reporting.
        static constexpr u32 CHANGE_HELD_FOR = 60;
    };

    enum class LeavingTransition : u8 {
        None,
        Started,
        Stopped,
    };

    struct Verdict {
        u16 unneeded_streak{};
        u32 last_frame{};
        bool kept_for_later{};
    };

    /// Queries whether `key` has reached REQUIRED_UNNEEDED regardless of distrust (for outline log).
    [[nodiscard]] bool HasReachedUnneeded(u64 key) const noexcept {
        const auto it = verdicts.find(key);
        return it != verdicts.end() && it->second.unneeded_streak >= Thresholds::REQUIRED_UNNEEDED;
    }

    /// Queries whether `key` is currently trusted to be left out (and whether it was retained
    /// solely as `kept_for_later`).
    [[nodiscard]] bool ShouldLeaveOut(u64 key, bool& kept_for_later) const noexcept {
        kept_for_later = false;
        const auto it = verdicts.find(key);
        if (it == verdicts.end()) {
            return false;
        }
        kept_for_later = it->second.kept_for_later;
        return distrust == 0 && it->second.unneeded_streak >= Thresholds::REQUIRED_UNNEEDED;
    }

    /// Updates per-key streaks from the outcomes of a converged two-frame look at `frame`.
    void ApplyOutcomes(u32 frame, std::span<const LivenessOutcome> outcomes) {
        for (const LivenessOutcome& outcome : outcomes) {
            Verdict& verdict = verdicts[outcome.key];
            verdict.last_frame = frame;
            verdict.kept_for_later = outcome.kept_for_later;
            if (outcome.needed) {
                verdict.unneeded_streak = 0;
            } else if (verdict.unneeded_streak < std::numeric_limits<u16>::max()) {
                verdict.unneeded_streak++;
            }
        }
    }

    /// Resets all unneeded streaks (called when a frame had too many steps or solver did not
    /// converge).
    void ResetStreaks() noexcept {
        for (auto& [key, verdict] : verdicts) {
            verdict.unneeded_streak = 0;
        }
    }

    /// Records a misprediction: arms exponential distrust backoff, resets all streaks, and returns
    /// the new distrust frame count.
    u32 NoteMispredicted() noexcept {
        if (frames_since_wrong_guess >= u64{last_distrust} * Thresholds::CALM_MULTIPLIER) {
            distrust_doublings = 0;
        }
        distrust = Thresholds::DISTRUST_FRAMES
                   << std::min(distrust_doublings, Thresholds::MAX_DISTRUST_DOUBLINGS);
        distrust_doublings++;
        last_distrust = distrust;
        frames_since_wrong_guess = 0;
        wrong_guesses++;
        ResetStreaks();
        return distrust;
    }

    /// Evaluates active-omission hysteresis for the frame that just ended.
    [[nodiscard]] LeavingTransition NoteFrameOmissions(bool any_left_out) noexcept {
        if (any_left_out == leaving_out) {
            leaving_out_changing -= std::min(leaving_out_changing, 1u);
            return LeavingTransition::None;
        }
        if (++leaving_out_changing >= Thresholds::CHANGE_HELD_FOR) {
            leaving_out_changing = 0;
            leaving_out = any_left_out;
            return leaving_out ? LeavingTransition::Started : LeavingTransition::Stopped;
        }
        return LeavingTransition::None;
    }

    /// Advances distrust and calm counters at end of frame.
    void TickFrame() noexcept {
        if (distrust != 0) {
            distrust--;
        }
        frames_since_wrong_guess = std::min<u64>(frames_since_wrong_guess + 1, u64{1} << 40);
    }

    /// Evicts verdict entries not seen for more than `FORGET_AFTER` frames.
    void EvictStale(u32 frame) {
        std::erase_if(verdicts, [frame](const auto& entry) {
            return frame - entry.second.last_frame > Thresholds::FORGET_AFTER;
        });
    }

    /// Clears learned verdicts and active distrust when FrameLiveness toggles off/on.
    void Forget() {
        verdicts.clear();
        distrust = 0;
        leaving_out = false;
        leaving_out_changing = 0;
    }

    void Reset() {
        verdicts.clear();
        distrust = 0;
        distrust_doublings = 0;
        last_distrust = 0;
        frames_since_wrong_guess = 0;
        leaving_out = false;
        leaving_out_changing = 0;
    }

    [[nodiscard]] u32 Distrust() const noexcept {
        return distrust;
    }

    [[nodiscard]] u32 WrongGuesses() const noexcept {
        return wrong_guesses;
    }

    [[nodiscard]] std::size_t KnownCount() const noexcept {
        return verdicts.size();
    }

    [[nodiscard]] bool LeavingOut() const noexcept {
        return leaving_out;
    }

private:
    std::unordered_map<u64, Verdict> verdicts;
    u32 distrust{};
    u32 wrong_guesses{};
    u32 distrust_doublings{};
    u32 last_distrust{};
    u64 frames_since_wrong_guess{};
    bool leaving_out{};
    u32 leaving_out_changing{};
};

} // namespace VideoCore
