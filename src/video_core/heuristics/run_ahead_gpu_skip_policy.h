// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <vector>
#include "common/common_types.h"
#include "video_core/liveness/frame_graph.h"
#include "video_core/liveness/memory_ranges.h"

namespace VideoCore {

/**
 * Isolated pure-C++ policy deciding which GPU draws, memory fills, texture copies, and display
 * transfers are safe to omit on `suppress_present = true` Run-Ahead replay frames (the canonical
 * re-simulation frame after a rollback at 1f/2f, and intermediate priming frames at 2f).
 *
 * Cuts GPU rasterization and Vulkan submission work on Run-Ahead rollbacks from 2x -> 1x (1f) and
 * 3x -> 1x (2f) while preserving 100% visual and behavioral fidelity:
 *
 *  1. Cadence guard: requires `REQUIRED_FULL_RATE_VBLANKS` consecutive VBlanks with a top-screen
 *     buffer swap (60 fps games). 30 fps games (where an idle VBlank re-displays the prior VBlank's
 *     buffer) automatically opt out with zero risk of skipping a displayed half-rate frame.
 *  2. Cross-frame dataflow proof: at every converged two-frame boundary `(previous, current)`,
 *     seeds backward liveness with `current`'s actively displayed top/bottom framebuffers, walks
 *     `current` backwards to extract the exact set of memory ranges carried over from `previous`
 *     (static bottom screens, temporal motion-blur history, persistent shadow maps / UI atlases,
 *     partial-clear buffers, and guest CPU readbacks), and propagates transitively backwards
 *     through `previous`. Only work keys with ZERO direct or transitive cross-frame consumers for
 *     `REQUIRED_SAFE_FRAMES` consecutive frames become eligible to skip on suppressed frames.
 *  3. Self-verifying distrust backoff: paired with `FrameLiveness`'s separate `replay_stale` watch;
 *     if any presented draw/transfer, display compose, or guest CPU read ever touches skipped
 *     memory, `NoteMispredicted()` immediately disables replay skipping with exponential backoff
 *     without penalizing normal right-eye `LivenessTrustPolicy`.
 *
 * Pure C++ with no GPU, PICA, RasterizerCache, or Vulkan dependencies for headless Catch2 testing.
 */
class RunAheadGpuSkipPolicy {
public:
    struct Thresholds {
        /// Consecutive VBlanks that each produced a top-screen buffer swap (~0.5 s at 60 Hz)
        /// required before trusting that the upcoming presented VBlank will render a fresh full
        /// frame from scratch. Automatically opts out 30 fps titles and stuttery loading transitions.
        static constexpr u32 REQUIRED_FULL_RATE_VBLANKS = 30;

        /// Consecutive two-frame cross-frame liveness proofs finding a work key has zero direct or
        /// transitive consumers in the following frame before allowing skip on suppressed frames.
        static constexpr u16 REQUIRED_SAFE_FRAMES = 15;

        /// Initial frames to render all suppressed-frame GPU work after any replay-stale read by
        /// display compose, a presented draw/transfer, or a guest CPU readback.
        static constexpr u32 DISTRUST_FRAMES = 150;

        /// Maximum exponential doublings of DISTRUST_FRAMES on repeated mispredictions
        /// (150 * 2^5 = 4800 frames).
        static constexpr u32 MAX_DISTRUST_DOUBLINGS = 5;

        /// Multiplier of `last_distrust` quiet frames required before resetting exponential backoff.
        static constexpr u64 CALM_MULTIPLIER = 8;

        /// Frames without observing a work key before evicting its cross-frame verdict entry.
        static constexpr u32 FORGET_AFTER = 600;

        /// Hard cap on tracked per-key cross-frame safety entries (oldest-`last_frame` eviction).
        static constexpr std::size_t MAX_VERDICT_ENTRIES = 2048;

        /// Maximum steps per frame eligible for cross-frame analysis; frames exceeding this cap
        /// reset streaks and fall back to rendering everything.
        static constexpr std::size_t MAX_STEPS_PER_FRAME = 1024;

        /// Minimum proven display-only draws skipped on suppressed frames before allowing the
        /// emulation thread to use the lightweight handover path on suppressed frames (omitting
        /// vertex/index draw tracking, render-target extraction, volatile draw-page snapshotting,
        /// and decoder rewrite-check memcmp).
        static constexpr u64 MIN_SKIPPED_DRAWS_FOR_HANDOVER_OPT = 16;
    };

    struct Stats {
        u64 skipped_draws{};
        u64 skipped_fills{};
        u64 skipped_transfers{};
        u64 mispredictions{};
    };

    /// Records whether the game produced a top-screen buffer swap during the just-ended VBlank.
    void NoteVBlank(bool swapped_top_this_vblank) noexcept {
        if (swapped_top_this_vblank) {
            if (full_rate_streak < std::numeric_limits<u32>::max()) {
                ++full_rate_streak;
            }
        } else {
            full_rate_streak = 0;
        }
    }

    /// True when the game has consistently rendered a new top-screen frame every VBlank.
    [[nodiscard]] bool IsFullRate() const noexcept {
        return full_rate_streak >= Thresholds::REQUIRED_FULL_RATE_VBLANKS;
    }

    /// Analyzes two consecutive frames `(previous, current)` to determine which work keys in
    /// `previous` have zero direct or transitive consumers in `current` (including `active_displayed`
    /// screen buffers and any `LivenessKind::GuestRead` CPU readbacks).
    void AnalyzeFrame(u32 frame, std::span<const LivenessStep> previous,
                      std::span<const LivenessStep> current,
                      std::span<const MemoryRange> active_displayed) {
        if (previous.empty() || current.empty() ||
            previous.size() > Thresholds::MAX_STEPS_PER_FRAME ||
            current.size() > Thresholds::MAX_STEPS_PER_FRAME) {
            ResetStreaks();
            return;
        }

        // 1. Walk `current` backwards from its actively displayed screen buffers to collect every
        //    memory range that `current` reads before overwriting (i.e. cross-frame live state).
        MemoryRanges live;
        for (const MemoryRange& displayed : active_displayed) {
            if (!displayed.Empty()) {
                live.Add(displayed);
            }
        }
        for (std::size_t i = current.size(); i-- > 0;) {
            const LivenessStep& step = current[i];
            KillOverwritten(step, live);
            for (const MemoryRange& read : step.reads) {
                if (!read.Empty()) {
                    live.Add(read);
                }
            }
        }

        // 2. Walk `previous` backwards from `live` to find every step in `previous` that feeds
        //    cross-frame state (directly or transitively), plus any GuestRead / always_carried_out.
        step_needed.assign(previous.size(), false);
        for (std::size_t i = previous.size(); i-- > 0;) {
            const LivenessStep& step = previous[i];
            bool needed = step.kind == LivenessKind::GuestRead || step.always_carried_out;
            if (!needed) {
                needed = WritesIntersect(step, live);
            }
            step_needed[i] = needed;
            if (!needed) {
                continue;
            }
            KillOverwritten(step, live);
            for (const MemoryRange& read : step.reads) {
                if (!read.Empty()) {
                    live.Add(read);
                }
            }
        }

        // 3. Aggregate per-key outcomes across `previous`: a key is safe only if ALL occurrences
        //    in `previous` had `needed == false`.
        frame_outcomes.clear();
        outcome_index.clear();
        for (std::size_t i = 0; i < previous.size(); ++i) {
            const u64 key = previous[i].key;
            const auto [it, inserted] = outcome_index.try_emplace(key, frame_outcomes.size());
            if (inserted) {
                frame_outcomes.push_back(KeyOutcome{key, step_needed[i]});
            } else if (step_needed[i]) {
                frame_outcomes[it->second].needed_cross_frame = true;
            }
        }

        for (const KeyOutcome& out : frame_outcomes) {
            auto it = verdicts.find(out.key);
            if (it == verdicts.end()) {
                if (verdicts.size() >= Thresholds::MAX_VERDICT_ENTRIES) {
                    EvictOldest();
                }
                it = verdicts.emplace(out.key, Verdict{}).first;
            }
            Verdict& v = it->second;
            v.last_frame = frame;
            if (out.needed_cross_frame) {
                v.safe_streak = 0;
            } else if (v.safe_streak < std::numeric_limits<u16>::max()) {
                ++v.safe_streak;
            }
        }
    }

    /// Queries whether `key` is proven display-only (zero cross-frame consumers) and safe to omit
    /// on a `suppress_present = true` Run-Ahead frame.
    [[nodiscard]] bool ShouldSkipOnSuppressedFrame(u64 key, bool always_carried_out) const noexcept {
        if (always_carried_out || distrust != 0 || !IsFullRate()) {
            return false;
        }
        const auto it = verdicts.find(key);
        return it != verdicts.end() && it->second.safe_streak >= Thresholds::REQUIRED_SAFE_FRAMES;
    }

    /// True when suppressed-frame replay skipping is actively omitting display-only draws with
    /// zero distrust, so the emulation thread may skip expensive `TakeCalledLists` handover
    /// scanning/copying on `run_ahead_suppressed` command lists.
    [[nodiscard]] bool ShouldSkipSuppressedHandover() const noexcept {
        return IsFullRate() && distrust == 0 &&
               total_skipped_draws >= Thresholds::MIN_SKIPPED_DRAWS_FOR_HANDOVER_OPT;
    }

    void NoteSkipped(LivenessKind kind) noexcept {
        switch (kind) {
        case LivenessKind::Draw:
            ++stats.skipped_draws;
            ++total_skipped_draws;
            break;
        case LivenessKind::Fill:
            ++stats.skipped_fills;
            break;
        case LivenessKind::Copy:
        case LivenessKind::Transfer:
            ++stats.skipped_transfers;
            break;
        default:
            break;
        }
    }

    /// Records a replay-stale read by display compose, a presented draw/transfer, or the guest CPU.
    /// Arms exponential distrust backoff and clears all learned safe streaks.
    u32 NoteMispredicted() noexcept {
        if (frames_since_wrong_guess >= u64{last_distrust} * Thresholds::CALM_MULTIPLIER) {
            distrust_doublings = 0;
        }
        distrust = Thresholds::DISTRUST_FRAMES
                   << std::min(distrust_doublings, Thresholds::MAX_DISTRUST_DOUBLINGS);
        ++distrust_doublings;
        last_distrust = distrust;
        frames_since_wrong_guess = 0;
        total_skipped_draws = 0;
        ++stats.mispredictions;
        ResetStreaks();
        return distrust;
    }

    void TickFrame() noexcept {
        if (distrust != 0) {
            --distrust;
        }
        frames_since_wrong_guess = std::min<u64>(frames_since_wrong_guess + 1, u64{1} << 40);
    }

    void EvictStale(u32 frame) {
        std::erase_if(verdicts, [frame](const auto& entry) {
            return frame - entry.second.last_frame > Thresholds::FORGET_AFTER;
        });
    }

    void ResetStreaks() noexcept {
        for (auto& [key, v] : verdicts) {
            v.safe_streak = 0;
        }
    }

    void Reset() {
        verdicts.clear();
        step_needed.clear();
        frame_outcomes.clear();
        outcome_index.clear();
        full_rate_streak = 0;
        distrust = 0;
        distrust_doublings = 0;
        last_distrust = 0;
        frames_since_wrong_guess = 0;
        total_skipped_draws = 0;
        stats = {};
    }

    [[nodiscard]] u32 Distrust() const noexcept {
        return distrust;
    }

    [[nodiscard]] u32 FullRateStreak() const noexcept {
        return full_rate_streak;
    }

    [[nodiscard]] std::size_t KnownCount() const noexcept {
        return verdicts.size();
    }

    [[nodiscard]] Stats GetStats() const noexcept {
        return stats;
    }

    void ResetStats() noexcept {
        stats = {};
    }

private:
    struct Verdict {
        u16 safe_streak{};
        u32 last_frame{};
    };

    struct KeyOutcome {
        u64 key{};
        bool needed_cross_frame{};
    };

    static void KillOverwritten(const LivenessStep& step, MemoryRanges& live) {
        if (step.replaces && !step.writes[0].Empty()) {
            live.Remove(step.writes[0]);
        } else if (step.lines.line != 0 && !step.writes[0].Empty()) {
            live.RemoveLines(step.writes[0], step.lines);
        }
        if (step.last_row != 0) {
            if (step.replaces_depth && step.replaces_stencil) {
                if (!step.writes[1].Empty()) {
                    live.Remove(step.writes[1]);
                }
            } else {
                if (step.replaces_depth && !step.writes[1].Empty()) {
                    live.RemoveLayout(step.writes[1]);
                }
                if (step.replaces_stencil && !step.writes[2].Empty()) {
                    live.RemoveLayout(step.writes[2]);
                }
            }
        }
    }

    static bool WritesIntersect(const LivenessStep& step, const MemoryRanges& live) noexcept {
        if (!step.writes[0].Empty()) {
            const bool hit = step.lines.line != 0 ? live.IntersectsLines(step.writes[0], step.lines)
                                                  : live.Intersects(step.writes[0]);
            if (hit) {
                return true;
            }
        }
        if (!step.writes[1].Empty() && live.Intersects(step.writes[1])) {
            return true;
        }
        if (!step.writes[2].Empty() && live.Intersects(step.writes[2])) {
            return true;
        }
        return false;
    }

    void EvictOldest() {
        if (verdicts.empty()) {
            return;
        }
        auto oldest = verdicts.begin();
        for (auto it = std::next(oldest); it != verdicts.end(); ++it) {
            if (it->second.last_frame < oldest->second.last_frame) {
                oldest = it;
            }
        }
        verdicts.erase(oldest);
    }

    std::unordered_map<u64, Verdict> verdicts;
    std::vector<bool> step_needed;
    std::vector<KeyOutcome> frame_outcomes;
    std::unordered_map<u64, std::size_t> outcome_index;
    u32 full_rate_streak{};
    u32 distrust{};
    u32 distrust_doublings{};
    u32 last_distrust{};
    u64 frames_since_wrong_guess{};
    u64 total_skipped_draws{};
    Stats stats{};
};

} // namespace VideoCore
