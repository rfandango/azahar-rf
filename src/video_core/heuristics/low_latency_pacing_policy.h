// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include "common/common_types.h"

namespace VideoCore {

/**
 * Isolated zero-cost Low-Latency Pacing policy for FramePacer.
 *
 * Replaces stock FramePacer's additive dual-peak-hold (`max(minimum_lead) + max(work_allowance)`)
 * with a joint rolling 90th-percentile total-need estimator (`display_time - handed_over -
 * image_wait - present_margin`), tighter queue caps, faster excess-lead draining, and adaptive
 * miss/slip backoff so latency drops by 1-2 refreshes without inducing stutter.
 *
 * Pure C++ with no Vulkan or FramePacer dependencies for headless unit testing.
 */
class LowLatencyPacingPolicy {
public:
    struct Thresholds {
        /// Rolling samples retained for joint GPU+compositor total-need percentile estimation.
        static constexpr std::size_t WINDOW_SIZE = 32;
        /// Minimum display-margin reports required before switching from fallback to measured need.
        static constexpr u32 MIN_REPORTS = 8;
        /// Percentile numerator (95%) used so isolated single-frame spikes do not inflate lead
        /// while recurring GPU jitter is still covered without frame drops.
        static constexpr std::size_t PERCENTILE_NUM = 19;
        /// Percentile denominator (20 -> 95th percentile) for total-need estimation.
        static constexpr std::size_t PERCENTILE_DEN = 20;
        /// Target ready-before-latch margin (ns) above p95 total need when reports are available.
        static constexpr s64 READY_TARGET_NS = 2'000'000;
        /// Extra slack (ns) below wanted lead before counting a frame as slipped.
        static constexpr s64 SLIP_SLACK_NS = 1'500'000;
        /// Backoff added (ns) when a frame actually misses its scheduled refresh.
        static constexpr s64 MISS_STEP_NS = 1'500'000;
        /// Backoff added (ns) when a frame slips past its needed lead.
        static constexpr s64 SLIP_STEP_NS = 1'000'000;
        /// Maximum adaptive backoff (ns) added on repeated misses/slips.
        static constexpr s64 MAX_BACKOFF_NS = 8'000'000;
        /// Consecutive clean on-time frames required before decaying backoff by one step.
        static constexpr u32 CALM_FRAMES = 90;
        /// Backoff decay (ns) after each calm window.
        static constexpr s64 CALM_DECAY_NS = 500'000;
        /// Max lead cap in image periods (2.0 frames vs stock 3.0 frames; gives miss backoff room
        /// on heavy GPU scenes where GPU+compositor physically exceed 1.5 refreshes).
        static constexpr double MOST_LEAD_FRAMES = 2.0;
        /// Max excess queued-ahead lead in image periods before restarting schedule (vs stock 2.0).
        static constexpr double MOST_QUEUED_AHEAD_FRAMES = 0.75;
        /// Steady-state speed correction limit (0.6% vs stock 0.3%) for faster phase alignment.
        static constexpr double MAX_CORRECTION = 0.006;
        /// Catch-up speed correction limit (1.8% vs stock 1.0%) when >half a refresh ahead.
        static constexpr double MAX_CATCH_UP = 0.018;
        /// Proportional correction gain (0.25% per 5 ms error, vs stock 0.1% per 5 ms).
        static constexpr double CORRECTION_GAIN = 0.0025 / 5'000'000.0;
        /// Fallback base lead offset (ns) above half a refresh when presentMargin is unavailable.
        static constexpr s64 NO_REPORT_BASE_NS = 2'000'000;
        /// Fallback jitter cushion (ns) when presentMargin is unavailable.
        static constexpr s64 NO_REPORT_MARGIN_NS = 2'000'000;
    };

    struct Targets {
        s64 wanted_lead_ns{};
        s64 needed_lead_ns{};
        s64 most_lead_ns{};
        s64 most_queued_ahead_ns{};
        double max_correction{};
        double max_catch_up{};
        double correction_gain{};
    };

    /// Records a displayed frame's joint GPU+compositor total need (`display_time - handed_over -
    /// image_wait - present_margin`) when margin telemetry is available, and whether it missed.
    void NoteDisplayed(s64 total_need_ns, bool has_margin, bool missed_refresh) noexcept {
        if (has_margin) {
            total_needs[sample_count % Thresholds::WINDOW_SIZE] = std::max<s64>(total_need_ns, 0);
            sample_count++;
        }
        if (missed_refresh) {
            miss_backoff_ns = std::min(miss_backoff_ns + Thresholds::MISS_STEP_NS,
                                       Thresholds::MAX_BACKOFF_NS);
            calm_streak = 0;
        } else if (++calm_streak >= Thresholds::CALM_FRAMES) {
            miss_backoff_ns = std::max<s64>(miss_backoff_ns - Thresholds::CALM_DECAY_NS, 0);
            calm_streak = 0;
        }
    }

    /// Records a scheduling slip (frame handed over too late for its scheduled refresh).
    void NoteSlip() noexcept {
        miss_backoff_ns =
            std::min(miss_backoff_ns + Thresholds::SLIP_STEP_NS, Thresholds::MAX_BACKOFF_NS);
        calm_streak = 0;
    }

    /// Computes low-latency scheduling targets for the current display period and image step.
    [[nodiscard]] Targets ComputeTargets(double period_ns, double step_ns, bool has_reports,
                                         s64 fallback_min_lead_ns,
                                         s64 fallback_work_ns) const noexcept {
        const s64 min_floor = std::max<s64>(1, static_cast<s64>(period_ns / 8.0));
        const s64 most_lead = std::max<s64>(
            min_floor, std::llround(Thresholds::MOST_LEAD_FRAMES * step_ns));
        const s64 most_queued_ahead = std::max<s64>(
            min_floor, std::llround(Thresholds::MOST_QUEUED_AHEAD_FRAMES * step_ns));

        s64 wanted_lead = 0;
        s64 needed_lead = 0;
        if (has_reports && sample_count >= Thresholds::MIN_REPORTS) {
            const s64 base_need = std::clamp(PercentileTotalNeed(), min_floor, most_lead);
            wanted_lead = std::min(base_need + Thresholds::READY_TARGET_NS + miss_backoff_ns,
                                   most_lead);
            needed_lead = std::max(
                wanted_lead - (Thresholds::READY_TARGET_NS + Thresholds::SLIP_SLACK_NS), min_floor);
        } else {
            const s64 clamped_min = std::min(
                fallback_min_lead_ns,
                static_cast<s64>(period_ns / 2.0) + Thresholds::NO_REPORT_BASE_NS);
            const s64 clamped_work = std::clamp<s64>(fallback_work_ns, 0, most_lead);
            wanted_lead = std::min(
                clamped_min + clamped_work + Thresholds::NO_REPORT_MARGIN_NS + miss_backoff_ns,
                most_lead);
            needed_lead = std::max(
                wanted_lead - (Thresholds::NO_REPORT_MARGIN_NS + Thresholds::SLIP_SLACK_NS),
                min_floor);
        }

        return Targets{
            .wanted_lead_ns = wanted_lead,
            .needed_lead_ns = needed_lead,
            .most_lead_ns = most_lead,
            .most_queued_ahead_ns = most_queued_ahead,
            .max_correction = Thresholds::MAX_CORRECTION,
            .max_catch_up = Thresholds::MAX_CATCH_UP,
            .correction_gain = Thresholds::CORRECTION_GAIN,
        };
    }

    [[nodiscard]] s64 MissBackoffNs() const noexcept {
        return miss_backoff_ns;
    }

    [[nodiscard]] u32 SampleCount() const noexcept {
        return sample_count;
    }

    void Reset() noexcept {
        total_needs = {};
        sample_count = 0;
        miss_backoff_ns = 0;
        calm_streak = 0;
    }

private:
    [[nodiscard]] s64 PercentileTotalNeed() const noexcept {
        const std::size_t n = std::min<std::size_t>(sample_count, Thresholds::WINDOW_SIZE);
        if (n == 0) {
            return 0;
        }
        std::array<s64, Thresholds::WINDOW_SIZE> sorted{};
        std::copy_n(total_needs.begin(), n, sorted.begin());
        const std::size_t idx =
            std::min(n - 1, (n * Thresholds::PERCENTILE_NUM) / Thresholds::PERCENTILE_DEN);
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(idx),
                         sorted.begin() + static_cast<std::ptrdiff_t>(n));
        return sorted[idx];
    }

    std::array<s64, Thresholds::WINDOW_SIZE> total_needs{};
    u32 sample_count{};
    s64 miss_backoff_ns{};
    u32 calm_streak{};
};

} // namespace VideoCore
