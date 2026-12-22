// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include "common/common_types.h"

namespace Core {

/**
 * Isolated zero-cost Auto Frame Delay policy for FrameLimiter.
 *
 * Minimizes input-to-display latency by anchoring sleeps to the frame's hand-over deadline
 * (`deadline - predicted_work - safety_margin`) instead of the frame's wake-up time, so HID input
 * polling happens as late as safely possible before each VBlank deadline:
 *  - Tracks per-parity (even/odd VBlank) rolling 90th-percentile work times so 30 FPS games that
 *    alternate heavy render VBlanks and light idle VBlanks eliminate sawtooth hand-over jitter.
 *  - Automatically backs off and falls back to global max-parity budgeting if a frame overruns its
 *    prediction (e.g. scene transition or 30 FPS parity flip), recovering gently after calm frames.
 *  - On VSync-blocked displays without display-timing pacing (where SwapBuffers eats the sleep
 *    interval), computes a bounded pre-poll delay from active CPU work time.
 *
 * Pure C++ with no CoreTiming, OS sleep, or Vulkan dependencies for headless unit testing.
 */
class AutoFrameDelayPolicy {
public:
    struct Thresholds {
        /// Rolling samples retained per VBlank parity for 90th-percentile work estimation.
        static constexpr std::size_t WINDOW_SIZE = 16;
        /// Percentile numerator (90%) used to ignore single-frame spikes without under-budgeting.
        static constexpr std::size_t PERCENTILE_NUM = 9;
        /// Percentile denominator (10 -> 90th percentile) for work-time estimation.
        static constexpr std::size_t PERCENTILE_DEN = 10;
        /// Minimum total samples before trusting per-parity work separation over global p90.
        static constexpr u32 WARMUP_SAMPLES = 8;
        /// Baseline safety cushion (us) added above p90 work so normal jitter never misses VBlank.
        static constexpr s64 SAFETY_MARGIN_US = 1200;
        /// Minimum predicted work budget (us) to guard against sub-millisecond sleep overshoot.
        static constexpr s64 MIN_WORK_BUDGET_US = 500;
        /// Overrun above predicted work (us) that triggers immediate backoff and parity distrust.
        static constexpr s64 OVERRUN_TOLERANCE_US = 500;
        /// Backoff increment (us) added immediately when a frame overruns its predicted budget.
        static constexpr s64 OVERRUN_STEP_US = 1000;
        /// Maximum adaptive backoff (us) added on repeated overruns.
        static constexpr s64 MAX_BACKOFF_US = 4000;
        /// Consecutive clean frames before decaying overrun backoff by one step.
        static constexpr u32 CALM_FRAMES = 60;
        /// Backoff reduction (us) applied after each calm window.
        static constexpr s64 CALM_DECAY_US = 250;
        /// Frames to fall back to global max-parity budget after a work overrun / parity flip.
        static constexpr u32 PARITY_DISTRUST_FRAMES = 32;
        /// Max emulated delta or wall interval (us) accepted before re-anchoring after a pause.
        static constexpr s64 MAX_CONTINUOUS_US = 100'000;
        /// Minimum work-time difference (us) between even and odd VBlanks to activate parity split.
        static constexpr s64 PARITY_DIFF_MIN_US = 2000;
        /// Max decrease (us) per frame in predicted work budget to avoid sudden sleep-duration jumps.
        static constexpr s64 MAX_BUDGET_DECREASE_US = 250;
        /// Safety cushion (us) for VSync-blocked pre-poll delay when display timing is unavailable.
        static constexpr s64 VSYNC_SAFETY_MARGIN_US = 2000;
        /// Lower wall-time ratio (%) of a frame period that indicates VSync-blocked presentation.
        static constexpr s64 VSYNC_BLOCKED_MIN_PCT = 85;
        /// Upper wall-time ratio (%) above which VSync-blocked mode backs off (missed refresh).
        static constexpr s64 VSYNC_BLOCKED_MAX_PCT = 108;
        /// Max CPU utilization ratio (%) eligible for VSync-blocked pre-poll delay.
        static constexpr s64 VSYNC_MAX_CPU_PCT = 75;
        /// Max share (%) of a frame period allowed as a VSync-blocked pre-poll delay.
        static constexpr s64 VSYNC_MAX_DELAY_PCT = 70;
        /// Safety margin (us) subtracted from the target hand-over deadline during pre-present
        /// alignment so OS timer overshoot never pushes a calm Run-Ahead frame past its deadline.
        static constexpr s64 HANDOVER_ALIGN_MARGIN_US = 500;
    };

    struct Input {
        s64 now_us{};
        s64 emulated_dt_us{};
        double sleep_scale{1.0};
        s64 actual_work_us{};
        s64 actual_cpu_us{};
        s64 max_lag_us{25'000};
        bool vsync_enabled{};
        bool pacing_active{};
        /// Minimum work budget (us) to reserve ahead of the deadline (e.g. Run-Ahead rollback
        /// headroom) so bimodal calm/rollback workloads wake up early enough for a rollback
        /// without missing VSync. Zero when Run-Ahead is inactive.
        s64 min_work_budget_us{};
    };

    struct Decision {
        s64 sleep_us{};
        s64 predicted_work_us{};
        bool on_schedule{};
        bool vsync_delay_applied{};
    };

    [[nodiscard]] Decision ComputeSleep(const Input& in) noexcept {
        if (in.emulated_dt_us <= 0 || in.sleep_scale <= 0.0 ||
            in.emulated_dt_us > Thresholds::MAX_CONTINUOUS_US ||
            in.actual_work_us < 0 || in.actual_work_us > Thresholds::MAX_CONTINUOUS_US) {
            deadline_valid = false;
            last_predicted_us = 0;
            return {};
        }

        const s64 period_us = std::max<s64>(
            1, std::llround(static_cast<double>(in.emulated_dt_us) / in.sleep_scale));
        const std::size_t parity = static_cast<std::size_t>(frame_index & 1u);

        // Evaluate whether the frame that just finished overran its predicted work budget.
        if (last_predicted_us > 0) {
            const bool overran =
                in.actual_work_us > last_predicted_us + Thresholds::OVERRUN_TOLERANCE_US;
            const bool vsync_missed =
                last_vsync_delay &&
                in.actual_work_us * 100 > period_us * Thresholds::VSYNC_BLOCKED_MAX_PCT;
            if (overran || vsync_missed) {
                overrun_backoff_us = std::min(overrun_backoff_us + Thresholds::OVERRUN_STEP_US,
                                              Thresholds::MAX_BACKOFF_US);
                parity_distrust_frames = Thresholds::PARITY_DISTRUST_FRAMES;
                calm_streak = 0;
            } else {
                if (parity_distrust_frames > 0) {
                    parity_distrust_frames--;
                }
                if (++calm_streak >= Thresholds::CALM_FRAMES) {
                    overrun_backoff_us =
                        std::max<s64>(overrun_backoff_us - Thresholds::CALM_DECAY_US, 0);
                    calm_streak = 0;
                }
            }
        } else if (parity_distrust_frames > 0) {
            parity_distrust_frames--;
        }

        // Record actual work and CPU durations into bounded rolling windows.
        RecordSample(parity_samples[parity], parity_counts[parity], in.actual_work_us);
        if (in.actual_cpu_us > 0) {
            RecordSample(cpu_samples, cpu_count, in.actual_cpu_us);
        }
        total_samples++;

        const std::size_t next_parity = static_cast<std::size_t>((frame_index + 1u) & 1u);
        frame_index++;

        const s64 raw_est_us = EstimateWorkUs(next_parity);
        s64 predicted_budget_us = std::clamp(
            raw_est_us + Thresholds::SAFETY_MARGIN_US + overrun_backoff_us,
            Thresholds::MIN_WORK_BUDGET_US, std::max(Thresholds::MIN_WORK_BUDGET_US, period_us));
        // When parity split is inactive, slew-rate limit decreases in predicted budget so a single
        // transient spike receding never injects a multi-millisecond sleep jump.
        if (last_predicted_us > 0 && !ParitySplitActive() &&
            predicted_budget_us < last_predicted_us - Thresholds::MAX_BUDGET_DECREASE_US) {
            predicted_budget_us = last_predicted_us - Thresholds::MAX_BUDGET_DECREASE_US;
        }
        const s64 min_budget_us = std::clamp(in.min_work_budget_us, s64{0},
                                             std::max(Thresholds::MIN_WORK_BUDGET_US, period_us));
        predicted_budget_us = std::max(predicted_budget_us, min_budget_us);

        if (!deadline_valid) {
            // Anchor the ideal hand-over deadline to the first observed VBlank hand-over.
            deadline_us = in.now_us;
            deadline_valid = true;
        }
        deadline_us += period_us;
        if (deadline_us < in.now_us - in.max_lag_us) {
            deadline_us = in.now_us - in.max_lag_us;
        } else if (deadline_us > in.now_us + period_us + in.max_lag_us) {
            deadline_us = in.now_us + period_us;
        }

        const s64 wake_us = deadline_us - predicted_budget_us;
        s64 sleep_us = wake_us - in.now_us;
        bool vsync_delay_applied = false;

        // VSync-blocked fallback (when display-timing pacing is unavailable and SwapBuffers/FIFO
        // already consumed the VBlank wait, leaving `sleep_us <= 0` despite low active CPU time).
        if (sleep_us <= 0 && !in.pacing_active && in.vsync_enabled &&
            in.actual_work_us * 100 >= period_us * Thresholds::VSYNC_BLOCKED_MIN_PCT &&
            in.actual_work_us * 100 <= period_us * Thresholds::VSYNC_BLOCKED_MAX_PCT &&
            in.actual_cpu_us > 0 &&
            in.actual_cpu_us * 100 < period_us * Thresholds::VSYNC_MAX_CPU_PCT &&
            cpu_count >= Thresholds::WARMUP_SAMPLES / 2) {
            const s64 cpu_p90 = Percentile(cpu_samples, cpu_count);
            const s64 cpu_budget = cpu_p90 + Thresholds::VSYNC_SAFETY_MARGIN_US + overrun_backoff_us;
            if (period_us > cpu_budget) {
                const s64 max_delay = period_us * Thresholds::VSYNC_MAX_DELAY_PCT / 100;
                sleep_us = std::min(period_us - cpu_budget, max_delay);
                vsync_delay_applied = sleep_us > 0;
            }
        }

        last_predicted_us = predicted_budget_us;
        last_min_work_budget_us = min_budget_us;
        last_period_us = period_us;
        last_sleep_us = std::max<s64>(sleep_us, 0);
        last_vsync_delay = vsync_delay_applied;
        return Decision{
            .sleep_us = last_sleep_us,
            .predicted_work_us = predicted_budget_us,
            .on_schedule = sleep_us > 0,
            .vsync_delay_applied = vsync_delay_applied,
        };
    }

    /**
     * When a minimum work budget is active (e.g. Run-Ahead rollback headroom), calm frames finish
     * several milliseconds earlier than rollback frames. Aligning hand-over to
     * `deadline_us - HANDOVER_ALIGN_MARGIN_US` keeps consecutive Queue(present) intervals locked
     * to a constant 16.67 ms phase without adding latency on input-changed rollback frames.
     */
    [[nodiscard]] s64 ComputeHandoverAlignUs(s64 now_us, s64 elapsed_work_us = 0) const noexcept {
        if (!deadline_valid || last_min_work_budget_us <= 0 || last_period_us <= 0) {
            return 0;
        }
        const s64 spent_us = last_sleep_us + std::max<s64>(0, elapsed_work_us);
        const s64 max_align_us = std::max<s64>(0, last_period_us - spent_us);
        const s64 target_us = deadline_us - Thresholds::HANDOVER_ALIGN_MARGIN_US;
        return std::clamp(target_us - now_us, s64{0}, max_align_us);
    }

    [[nodiscard]] s64 OverrunBackoffUs() const noexcept {
        return overrun_backoff_us;
    }

    [[nodiscard]] u32 ParityDistrustFrames() const noexcept {
        return parity_distrust_frames;
    }

    void Reset() noexcept {
        parity_samples = {};
        parity_counts = {};
        cpu_samples = {};
        cpu_count = 0;
        frame_index = 0;
        total_samples = 0;
        deadline_us = 0;
        deadline_valid = false;
        last_predicted_us = 0;
        last_min_work_budget_us = 0;
        last_period_us = 0;
        last_sleep_us = 0;
        last_vsync_delay = false;
        overrun_backoff_us = 0;
        calm_streak = 0;
        parity_distrust_frames = 0;
    }

private:
    using Window = std::array<s64, Thresholds::WINDOW_SIZE>;

    static void RecordSample(Window& window, u32& count, s64 value) noexcept {
        window[count % Thresholds::WINDOW_SIZE] = value;
        count++;
    }

    [[nodiscard]] static s64 Percentile(const Window& window, u32 count) noexcept {
        const std::size_t n = std::min<std::size_t>(count, Thresholds::WINDOW_SIZE);
        if (n == 0) {
            return 0;
        }
        Window sorted{};
        std::copy_n(window.begin(), n, sorted.begin());
        const std::size_t idx =
            std::min(n - 1, (n * Thresholds::PERCENTILE_NUM) / Thresholds::PERCENTILE_DEN);
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(idx),
                         sorted.begin() + static_cast<std::ptrdiff_t>(n));
        return sorted[idx];
    }

    [[nodiscard]] bool ParitySplitActive() const noexcept {
        if (total_samples < Thresholds::WARMUP_SAMPLES || parity_distrust_frames > 0 ||
            parity_counts[0] == 0 || parity_counts[1] == 0) {
            return false;
        }
        const s64 p0 = Percentile(parity_samples[0], parity_counts[0]);
        const s64 p1 = Percentile(parity_samples[1], parity_counts[1]);
        return std::abs(p0 - p1) >= Thresholds::PARITY_DIFF_MIN_US;
    }

    [[nodiscard]] s64 EstimateWorkUs(std::size_t next_parity) const noexcept {
        const s64 p0 = Percentile(parity_samples[0], parity_counts[0]);
        const s64 p1 = Percentile(parity_samples[1], parity_counts[1]);
        if (!ParitySplitActive()) {
            return std::max(p0, p1);
        }
        return next_parity == 0 ? p0 : p1;
    }

    std::array<Window, 2> parity_samples{};
    std::array<u32, 2> parity_counts{};
    Window cpu_samples{};
    u32 cpu_count{};
    u64 frame_index{};
    u32 total_samples{};
    s64 deadline_us{};
    bool deadline_valid{};
    s64 last_predicted_us{};
    s64 last_min_work_budget_us{};
    s64 last_period_us{};
    s64 last_sleep_us{};
    bool last_vsync_delay{};
    s64 overrun_backoff_us{};
    u32 calm_streak{};
    u32 parity_distrust_frames{};
};

} // namespace Core
