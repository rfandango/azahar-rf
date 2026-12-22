// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <cmath>
#include "common/common_types.h"

namespace VideoCore {

/// Pure-C++ policy governing direct Android ASurfaceControl + AHARDWAREBUFFER_USAGE_FRONT_BUFFER
/// scanout for both primary and secondary displays. Evaluates whether the active display mode
/// provides a wide enough idle blanking porch for tear-free front-buffer writes, computes
/// phase-locked copy schedules with nanosecond monotonic-slot tracking (immune to crystal-drift
/// integer truncation), tracks secondary-display hardware CRTC clocks from release-fence
/// timestamps, derives voluntary-sleep-adjusted margins for FramePacer, and auto-disengages
/// gracefully back to standard VkSwapchainKHR FIFO on unsupported clocks or sustained wraps.
class FrontBufferPacingPolicy {
public:
    struct Thresholds {
        /// Minimum active VSync period (14.0 ms, ~71.4 Hz) required to engage direct front-buffer
        /// scanout. Active 90/120/144 Hz modes leave <1 ms between consecutive panel transfers
        /// (e.g. 0.63 ms on a 120 Hz Command Mode panel with 7.70 ms TransferTime), which is
        /// shorter than a full-screen GPU copy (~1.2-1.5 ms) and inevitably tears.
        static constexpr s64 MIN_ACTIVE_PERIOD_NS = 14'000'000;

        /// Maximum active VSync period (25.0 ms, 40 Hz) accepted as a valid display clock;
        /// rejects corrupt or idle-throttled display timing before computing phase modulo.
        static constexpr s64 MAX_ACTIVE_PERIOD_NS = 25'000'000;

        /// Minimum ratio (1.8x) of the panel's maximum supported refresh rate to its active
        /// refresh rate (e.g. a >=120 Hz panel running in 60 Hz mode). On both Command Mode and
        /// VFP-stretched Video Mode panels, operating at <= half the native link clock completes
        /// active pixel transfer in <= half a frame (~7.4-8.3 ms), leaving >=8 ms of idle porch
        /// for a tear-free copy; a 60 Hz-max panel at 60 Hz only has ~0.5-1.0 ms of blanking.
        static constexpr double MIN_MAX_TO_ACTIVE_RATIO = 1.8;

        /// Upper cap (4.0x) on the max-to-active refresh ratio used when estimating active scanout
        /// transfer duration so exotic high-refresh panels retain a conservative safety guard.
        static constexpr double MAX_RATIO_CAP = 4.0;

        /// Guard time (0.70 ms) added past the estimated active scanout/DSI transfer duration on
        /// the primary display (period / ratio, e.g. 8.33 ms on a 120 Hz panel at 60 Hz -> ~9.03 ms
        /// safe start) so the GPU copy begins strictly after the display controller finishes
        /// reading the front buffer.
        static constexpr s64 TRANSFER_GUARD_NS = 700'000;

        /// Safety margin (1.80 ms) reserved before the primary display's next hardware VSync TE
        /// pulse so a ~1.0-1.6 ms standalone front-buffer copy plus foreign-queue release barrier
        /// always finishes before the next scanout/transfer begins.
        static constexpr s64 END_MARGIN_NS = 1'800'000;

        /// Guard time (1.20 ms) added past a secondary Command Mode display's hardware CRTC
        /// release-fence TX_DONE timestamp so CPU front-buffer writes never graze the tail of the
        /// outgoing MIPI DSI transfer.
        static constexpr s64 SECONDARY_START_GUARD_NS = 1'200'000;

        /// Safety margin (1.00 ms) reserved before a secondary display's next TE pulse (at the end
        /// of the estimated idle porch) so a ~0.3-0.8 ms CPU memcpy + cache flush always finishes
        /// tear-free before scanout resumes.
        static constexpr s64 SECONDARY_END_MARGIN_NS = 1'000'000;

        /// Minimum usable idle window width (3.00 ms) between safe_start and safe_end required
        /// to engage direct front-buffer scanout cleanly with headroom for frame-time jitter.
        static constexpr s64 MIN_IDLE_WINDOW_NS = 3'000'000;

        /// Cushion (2.50 ms) subtracted from the effective pacer margin so FramePacer +
        /// AutoFrameDelay center primary offscreen render completion in the middle of the tear-free
        /// idle window (~9-11 ms), absorbing +/-3 ms of GPU jitter with zero sleep and zero wraps.
        static constexpr s64 PACER_WINDOW_CUSHION_NS = 2'500'000;

        /// Maximum secondary source pixel count (1280x960 = 1,228,800 pixels, ~4.9 MiB RGBA8)
        /// permitted for the zero-GPU-contention CPU front-buffer copy path; larger external
        /// secondary surfaces gracefully fall back to standard VkSwapchainKHR FIFO.
        static constexpr u64 MAX_SECONDARY_CPU_COPY_PIXELS = 1280ULL * 960ULL;

        /// Minimum number of refresh periods (5) between two secondary CRTC release-fence probes
        /// required to estimate the secondary display's true period without single-frame jitter.
        static constexpr s64 MIN_SECONDARY_PROBE_REFRESHES = 5;

        /// Maximum number of refresh periods (300, ~5s at 60 Hz) between two secondary CRTC
        /// release-fence probes accepted for period smoothing; larger gaps re-anchor only.
        static constexpr s64 MAX_SECONDARY_PROBE_REFRESHES = 300;

        /// Minimum number of secondary frames (120, ~2s at 60 Hz) allowed to establish a hardware
        /// CRTC clock lock via release-fence probes before automatically disengaging secondary
        /// direct front-buffer and falling back cleanly to VkSwapchainKHR FIFO.
        static constexpr u32 SECONDARY_CLOCK_LOCK_TIMEOUT_FRAMES = 120;

        /// Number of frames (120, ~2s at 60 Hz) between lightweight secondary CRTC clock re-anchor
        /// probes once locked, keeping phase drift under <0.1 ms with negligible SurfaceFlinger
        /// overhead (0.5 probe transactions/sec).
        static constexpr u32 SECONDARY_REANCHOR_INTERVAL_FRAMES = 120;

        /// Number of consecutive frames whose front-buffer copy wraps past the target VSync TE
        /// pulse before the policy automatically disengages direct front-buffer scanout for the
        /// session and falls back to timed-FIFO VkSwapchainKHR presentation.
        static constexpr u32 MAX_CONSECUTIVE_WRAPS = 8;

        /// Minimum number of clean, non-wrapping frames required to decrement the consecutive-wrap
        /// counter by one, preventing intermittent oscillation from hiding persistent tearing.
        static constexpr u32 WRAP_DECAY_CLEAN_FRAMES = 1;
    };

    struct EligibilityInputs {
        bool enabled = false;
        bool is_main_window = true;
        bool is_low_refresh_rate = false;
        bool is_vsync_enabled = true;
        double frame_limit_percent = 100.0;
        s64 active_period_ns = 0;
        double active_refresh_hz = 0.0;
        double max_supported_refresh_hz = 0.0;
        bool platform_supported = false;
        u32 src_width = 0;
        u32 src_height = 0;
    };

    struct EligibilityDecision {
        bool allow = false;
        s64 safe_start_ns = 0;
        s64 safe_end_ns = 0;
        s64 idle_porch_ns = 0;
    };

    struct CopySchedule {
        s64 sleep_until_ns = 0;
        s64 target_cycle_base_ns = 0;
        s64 target_vsync_ns = 0;
        bool deferred_for_monotonic_slot = false;
    };

    struct CompletionFeedback {
        s64 margin_ns = 0;
        s64 effective_pacer_margin_ns = 0;
        bool wrapped = false;
        bool should_fallback = false;
    };

    struct SecondaryClockState {
        s64 anchor_ns = 0;
        s64 period_ns = 0;
        bool locked = false;
    };

    /// Pure eligibility and idle-window evaluation for the current display & emulator state.
    [[nodiscard]] EligibilityDecision EvaluateEligibility(const EligibilityInputs& in) const {
        if (disengaged_for_session || !in.enabled || in.is_low_refresh_rate ||
            !in.is_vsync_enabled || !in.platform_supported) {
            return {};
        }
        // Only engage at normal 100% speed; turbo/slowdown should use standard unpaced presentation.
        if (in.frame_limit_percent != 100.0) {
            return {};
        }
        if (in.active_period_ns < Thresholds::MIN_ACTIVE_PERIOD_NS ||
            in.active_period_ns > Thresholds::MAX_ACTIVE_PERIOD_NS) {
            return {};
        }
        if (in.active_refresh_hz <= 0.0 || in.max_supported_refresh_hz <= 0.0) {
            return {};
        }
        const double ratio = in.max_supported_refresh_hz / in.active_refresh_hz;
        if (ratio < Thresholds::MIN_MAX_TO_ACTIVE_RATIO) {
            return {};
        }
        if (!in.is_main_window && in.src_width > 0 && in.src_height > 0) {
            const u64 pixels = static_cast<u64>(in.src_width) * static_cast<u64>(in.src_height);
            if (pixels > Thresholds::MAX_SECONDARY_CPU_COPY_PIXELS) {
                return {};
            }
        }

        // Active transfer takes ~period / ratio (e.g. 16.67 ms / 2.0 = 8.33 ms on a 120 Hz panel
        // running at 60 Hz; ~6.94 ms on a 144 Hz panel at 60 Hz).
        const double bounded_ratio = std::min(ratio, Thresholds::MAX_RATIO_CAP);
        const s64 estimated_transfer_ns =
            static_cast<s64>(static_cast<double>(in.active_period_ns) / bounded_ratio);
        const s64 idle_porch_ns = in.active_period_ns - estimated_transfer_ns;

        s64 safe_start_ns = 0;
        s64 safe_end_ns = 0;
        if (in.is_main_window) {
            // Primary clock anchor is hardware VSync TE (start of active transfer):
            // idle porch spans [estimated_transfer_ns .. active_period_ns].
            safe_start_ns = estimated_transfer_ns + Thresholds::TRANSFER_GUARD_NS;
            safe_end_ns = in.active_period_ns - Thresholds::END_MARGIN_NS;
        } else {
            // Secondary clock anchor is CRTC release fence TX_DONE (end of active transfer):
            // idle porch spans [0 .. idle_porch_ns] before the next TE pulse.
            safe_start_ns = Thresholds::SECONDARY_START_GUARD_NS;
            safe_end_ns = idle_porch_ns - Thresholds::SECONDARY_END_MARGIN_NS;
        }

        if (safe_end_ns - safe_start_ns < Thresholds::MIN_IDLE_WINDOW_NS) {
            return {};
        }

        return EligibilityDecision{
            .allow = true,
            .safe_start_ns = safe_start_ns,
            .safe_end_ns = safe_end_ns,
            .idle_porch_ns = idle_porch_ns,
        };
    }

    /// Computes when to write the front buffer so the copy lands strictly inside
    /// [safe_start_ns, safe_end_ns] of a monotonic hardware refresh cycle.
    /// For primary displays, cycle_end_offset_ns == period_ns (anchor is TE, next TE is +period).
    /// For secondary displays, cycle_end_offset_ns == idle_porch_ns (anchor is TX_DONE, next TE is
    /// +idle_porch_ns).
    [[nodiscard]] CopySchedule ComputeCopySchedule(s64 now_ns, s64 clock_anchor_ns, s64 period_ns,
                                                   s64 safe_start_ns, s64 safe_end_ns,
                                                   s64 cycle_end_offset_ns = 0) const {
        CopySchedule out{};
        out.sleep_until_ns = now_ns;
        if (clock_anchor_ns <= 0 || period_ns <= 0) {
            return out;
        }
        const s64 te_offset_ns = cycle_end_offset_ns > 0 ? cycle_end_offset_ns : period_ns;

        const s64 diff = now_ns - clock_anchor_ns;
        const s64 k = diff >= 0 ? (diff / period_ns) : -((-diff + period_ns - 1) / period_ns);
        const s64 cycle_base = clock_anchor_ns + k * period_ns;
        const s64 phase_ns = now_ns - cycle_base;

        s64 target_cycle_base = cycle_base;
        s64 target_ns = now_ns;
        if (phase_ns < safe_start_ns) {
            target_ns = cycle_base + safe_start_ns;
        } else if (phase_ns > safe_end_ns) {
            target_cycle_base = cycle_base + period_ns;
            target_ns = target_cycle_base + safe_start_ns;
        }

        s64 target_vsync = target_cycle_base + te_offset_ns;
        // Compare target_vsync directly in nanoseconds with half-period tolerance instead of
        // integer-dividing by nominal period_ns: real panel crystals (e.g. 16.656 ms vs nominal
        // 16.667 ms) otherwise cross division boundaries every ~25-30s and falsely defer a frame.
        if (has_last_target && target_vsync <= last_target_vsync_ns + period_ns / 2) {
            const s64 deficit = (last_target_vsync_ns + period_ns) - target_vsync;
            const s64 advance = std::max<s64>(1, (deficit + period_ns / 2) / period_ns);
            target_cycle_base += advance * period_ns;
            target_vsync += advance * period_ns;
            target_ns = target_cycle_base + safe_start_ns;
            out.deferred_for_monotonic_slot = true;
        }

        out.sleep_until_ns = std::max(now_ns, target_ns);
        out.target_cycle_base_ns = target_cycle_base;
        out.target_vsync_ns = target_vsync;
        return out;
    }

    /// Records copy completion against target_vsync_ns, computes the true work margin for
    /// FramePacer (adding back voluntary phase-sleep minus center-of-window cushion), and tracks
    /// sustained VSync wraps to trigger automatic fallback if needed.
    [[nodiscard]] CompletionFeedback RecordCopyComplete(s64 done_ns, s64 target_vsync_ns,
                                                        s64 sleep_ns) {
        CompletionFeedback fb{};
        if (target_vsync_ns <= 0) {
            return fb;
        }

        has_last_target = true;
        last_target_vsync_ns = target_vsync_ns;

        const s64 raw_margin_ns = target_vsync_ns - done_ns;
        fb.margin_ns = std::max<s64>(0, raw_margin_ns);
        fb.wrapped = raw_margin_ns < 0;

        // Add back voluntary sleep spent waiting for the active transfer window so FramePacer
        // measures real CPU+GPU work rather than phase-wait time, and subtract the center-of-window
        // cushion so copies land mid-porch (~9-11 ms) with +/-3 ms jitter headroom.
        const s64 clamped_sleep_ns = std::max<s64>(0, sleep_ns);
        fb.effective_pacer_margin_ns = std::max<s64>(
            0, raw_margin_ns + clamped_sleep_ns - Thresholds::PACER_WINDOW_CUSHION_NS);

        if (fb.wrapped) {
            clean_streak = 0;
            if (++consecutive_wraps >= Thresholds::MAX_CONSECUTIVE_WRAPS) {
                disengaged_for_session = true;
            }
        } else {
            if (consecutive_wraps > 0 && ++clean_streak >= Thresholds::WRAP_DECAY_CLEAN_FRAMES) {
                consecutive_wraps--;
                clean_streak = 0;
            }
        }
        fb.should_fallback = disengaged_for_session;
        return fb;
    }

    /// Updates the secondary display's hardware CRTC clock from a signaled release-fence timestamp
    /// (CLOCK_MONOTONIC nanoseconds) and returns the current lock state.
    SecondaryClockState RecordSecondaryReleaseFence(s64 fence_timestamp_ns,
                                                    s64 nominal_period_ns) noexcept {
        if (fence_timestamp_ns <= 0) {
            return GetSecondaryClockState();
        }
        const s64 prev = secondary_prev_anchor_ns;
        secondary_prev_anchor_ns = fence_timestamp_ns;
        secondary_anchor_ns = fence_timestamp_ns;

        if (prev > 0 && fence_timestamp_ns > prev) {
            const s64 dt = fence_timestamp_ns - prev;
            const double est_period =
                secondary_period_ns > 0
                    ? static_cast<double>(secondary_period_ns)
                    : (nominal_period_ns > 0 ? static_cast<double>(nominal_period_ns)
                                             : 16'666'667.0);
            const s64 k = static_cast<s64>(std::llround(static_cast<double>(dt) / est_period));
            if (k >= Thresholds::MIN_SECONDARY_PROBE_REFRESHES &&
                k <= Thresholds::MAX_SECONDARY_PROBE_REFRESHES) {
                const s64 measured = static_cast<s64>(std::llround(static_cast<double>(dt) / k));
                if (measured >= Thresholds::MIN_ACTIVE_PERIOD_NS &&
                    measured <= Thresholds::MAX_ACTIVE_PERIOD_NS) {
                    secondary_period_ns =
                        secondary_period_ns > 0 ? (secondary_period_ns * 3 + measured) / 4
                                                : measured;
                }
            }
        }
        return GetSecondaryClockState();
    }

    /// Advances the secondary frame counter and reports whether a lightweight CRTC clock probe
    /// should be dispatched on this frame and whether the secondary clock failed to lock in time.
    struct SecondaryProbeDecision {
        bool send_probe = false;
        bool timed_out_fallback = false;
    };

    [[nodiscard]] SecondaryProbeDecision StepSecondaryFrame() noexcept {
        SecondaryProbeDecision out{};
        secondary_frame_count++;
        if (!HasLockedSecondaryClock() &&
            secondary_frame_count >= Thresholds::SECONDARY_CLOCK_LOCK_TIMEOUT_FRAMES) {
            disengaged_for_session = true;
            out.timed_out_fallback = true;
            return out;
        }
        // Quick 3-sample startup lock (frames 10, 25, 40), then periodic re-anchor every 120 frames.
        out.send_probe =
            secondary_frame_count == 10 || secondary_frame_count == 25 ||
            secondary_frame_count == 40 ||
            (secondary_frame_count >= Thresholds::SECONDARY_REANCHOR_INTERVAL_FRAMES &&
             (secondary_frame_count % Thresholds::SECONDARY_REANCHOR_INTERVAL_FRAMES) == 0);
        return out;
    }

    [[nodiscard]] SecondaryClockState GetSecondaryClockState() const noexcept {
        return SecondaryClockState{
            .anchor_ns = secondary_anchor_ns,
            .period_ns = secondary_period_ns,
            .locked = HasLockedSecondaryClock(),
        };
    }

    [[nodiscard]] bool HasLockedSecondaryClock() const noexcept {
        return secondary_anchor_ns > 0 && secondary_period_ns >= Thresholds::MIN_ACTIVE_PERIOD_NS &&
               secondary_period_ns <= Thresholds::MAX_ACTIVE_PERIOD_NS;
    }

    [[nodiscard]] bool IsDisengaged() const noexcept {
        return disengaged_for_session;
    }

    /// Clears all session state (slot history, secondary clock lock, wrap counters, and fallback
    /// latch) on surface recreation, mode switch, reset, or save-state load.
    void Reset() {
        has_last_target = false;
        last_target_vsync_ns = 0;
        consecutive_wraps = 0;
        clean_streak = 0;
        disengaged_for_session = false;
        secondary_anchor_ns = 0;
        secondary_prev_anchor_ns = 0;
        secondary_period_ns = 0;
        secondary_frame_count = 0;
    }

private:
    bool has_last_target = false;
    s64 last_target_vsync_ns = 0;
    u32 consecutive_wraps = 0;
    u32 clean_streak = 0;
    bool disengaged_for_session = false;
    s64 secondary_anchor_ns = 0;
    s64 secondary_prev_anchor_ns = 0;
    s64 secondary_period_ns = 0;
    u64 secondary_frame_count = 0;
};

} // namespace VideoCore
