// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace Core {

/**
 * Pure-C++ decision policy for Lazy-Rollback Run-Ahead emulation.
 *
 * Instead of saving/restoring full snapshots every frame, Run-Ahead holds an undo log
 * of only the pages mutated during the speculative frame (t -> t+1) and buffers that
 * frame's audio output:
 * - If real input at the next host tick matches the speculated input (typically 85-95%
 *   of frames), the speculative state is committed in O(1) with zero rollback and 1.0x CPU.
 * - If real input changed (or speculation was aborted by a non-speculative event such as
 *   a save write or VMA remap), the undo log reconstructs the canonical state on demand,
 *   steps one canonical frame with the true input, and steps one new speculative frame.
 *
 * Also handles analog/touch input quantization (to suppress 1-LSB stick jitter from
 * triggering spurious rollbacks), hard safety opt-outs (LLE DSP, NCE, interpolation
 * mods, networking, undo-log overflow), and frame-budget overload auto-disengagement
 * with hysteresis recovery.
 */
class RunAheadPolicy {
public:
    struct Thresholds {
        /// Maximum supported run-ahead depth in emulated frames; 1-2 frames match typical
        /// 3DS game internal input-to-render pipelines (16.7-33.3 ms at 60 FPS) while keeping
        /// rollback CPU bursts inside the 16.67 ms 60 Hz budget and avoiding excessive snap-back.
        static constexpr std::uint32_t MAX_RUN_AHEAD_FRAMES = 2;

        /// Quantization step (out of 0x9A = 154) for Circle Pad / C-Stick axes when testing
        /// whether analog input changed; filters 1-2 LSB sensor jitter so resting or
        /// gently held sticks do not trigger spurious rollbacks every frame.
        static constexpr std::int32_t ANALOG_QUANTUM = 3;

        /// Deadzone radius (out of 0x9A = 154) around center where Circle Pad / C-Stick
        /// readings collapse to 0 for input-change detection.
        static constexpr std::int32_t ANALOG_DEADZONE = 6;

        /// Pixel tolerance on touchscreen coordinates (320x240 logical space) for
        /// held-touch stability so micro-jitter under a resting stylus does not roll back.
        static constexpr std::int32_t TOUCH_DELTA_TOLERANCE = 2;

        /// Numerator of the frame-budget ceiling (96%, ~16.0 ms at 60 Hz) above which a frame is
        /// counted as overloaded; allows 1f rollbacks completing within the 60 Hz budget (14-16 ms)
        /// to stay engaged without flapping 1f <-> 0f while still catching sustained frame overruns.
        static constexpr std::int64_t OVERLOAD_BUDGET_NUM = 96;

        /// Denominator for OVERLOAD_BUDGET_NUM.
        static constexpr std::int64_t OVERLOAD_BUDGET_DEN = 100;

        /// Consecutive overloaded frames required before auto-disengaging Run-Ahead so
        /// transient shader/scene spikes or brief rollback bursts do not flap speculation off.
        static constexpr std::uint32_t OVERLOAD_STREAK_LIMIT = 6;

        /// Minimum frames to remain disengaged after CPU overload before re-probing,
        /// avoiding rapid oscillation in sustained heavy scenes.
        static constexpr std::uint32_t OVERLOAD_COOLDOWN_FRAMES = 90;

        /// Numerator of the recovery budget threshold (60%) that must be met during
        /// cooldown end before re-engaging Run-Ahead.
        static constexpr std::int64_t RECOVERY_BUDGET_NUM = 60;

        /// Denominator for RECOVERY_BUDGET_NUM.
        static constexpr std::int64_t RECOVERY_BUDGET_DEN = 100;

        /// Maximum dirty 4 KiB pages allowed in a single speculative frame (8192 = 32 MiB);
        /// exceeding this (e.g. scene/loading memset) aborts speculation cleanly.
        static constexpr std::uint32_t MAX_DIRTY_PAGES = 8192;

        /// Consecutive frames a page must be dirtied to be promoted into the zero-fault
        /// pre-copied hot set; 1 promotes periodic multi-frame writers immediately (bounded by
        /// MAX_HOT_PAGES and HOT_DEMOTE_IDLE) to eliminate per-frame mprotect TLB shootdowns.
        static constexpr std::uint32_t HOT_PROMOTE_STREAK = 1;

        /// Consecutive clean frames before a hot-set page is demoted back to cold
        /// write-protected tracking; 64 (~1.0 s at 60 FPS) keeps rotating 20-60 frame scratch
        /// buffers in the zero-fault hot set while still shedding stale scene pages quickly.
        static constexpr std::uint32_t HOT_DEMOTE_IDLE = 64;

        /// Period (in committed speculative frames) between hot-set memcmp demotion scans;
        /// checking every 4th commit cuts steady-state Commit() memory bandwidth by 75% while
        /// preserving the ~16-frame scene-change demotion latency.
        static constexpr std::uint32_t HOT_DEMOTE_CHECK_INTERVAL = 4;

        /// Cap on the pre-copied hot set (1024 pages = 4 MiB) so steady-state hot-set
        /// backup stays under ~0.15 ms on mobile LPDDR5.
        static constexpr std::uint32_t MAX_HOT_PAGES = 1024;

        /// Initial rollback wall-work seed (us) for 1-frame Run-Ahead before a real rollback is
        /// observed, sized to cover Restore + Canonical + Checkpoint + Speculative on mobile SoCs.
        static constexpr std::int64_t ROLLBACK_BUDGET_SEED_1F_US = 11'500;

        /// Initial rollback wall-work seed (us) for 2-frame Run-Ahead before a real rollback is
        /// observed, sized for 1 canonical + 2 checkpoints + 2 speculative steps.
        static constexpr std::int64_t ROLLBACK_BUDGET_SEED_2F_US = 13'500;

        /// Safety headroom (us) added on top of observed rollback work when advising
        /// AutoFrameDelay how early to wake up ahead of the VBlank hand-over deadline.
        static constexpr std::int64_t ROLLBACK_BUDGET_MARGIN_US = 1'500;

        /// Maximum share (%) of the frame budget reserved for rollback wake-up so post-present
        /// pacing sleep retains at least ~1.3 ms of slack at 60 Hz while absorbing heavy rollbacks.
        static constexpr std::int64_t ROLLBACK_BUDGET_MAX_PCT = 92;

        /// Right-shift exponent (1/32 per rollback) for decaying observed rollback work downward
        /// when scenes lighten, avoiding sudden wake-up jumps.
        static constexpr std::uint32_t ROLLBACK_BUDGET_DECAY_SHIFT = 5;

        /// Number of VBlanks to pre-reserve rollback wake-up headroom in AutoFrameDelay before
        /// issuing Action::Prime so priming never executes right after a full calm-frame sleep.
        static constexpr std::uint32_t PRIME_PREWARM_FRAMES = 1;

        /// Minimum frames (3 s at 60 Hz) to remain stepped down from 2f to 1f after sustained
        /// rollback overload before probing 2f again, preventing 2f <-> 0f overload flapping.
        static constexpr std::uint32_t STEP_DOWN_COOLDOWN_FRAMES = 180;

        /// Maximum exponential backoff shift applied to STEP_DOWN_COOLDOWN_FRAMES on repeated
        /// 2f -> 1f step-downs (3 s -> 6 s -> 12 s -> 24 s) so borderline scenes settle at 1f
        /// instead of oscillating 2f <-> 1f every few seconds.
        static constexpr std::uint32_t STEP_DOWN_MAX_BACKOFF_LEVEL = 3;

        /// Consecutive frames (10 s at 60 Hz) held stably at full configured depth without a
        /// step-down before resetting exponential step-down backoff back to 0.
        static constexpr std::uint32_t STEP_DOWN_BACKOFF_RESET_FRAMES = 600;

        /// Numerator of the maximum observed 1f rollback work fraction (75%, ~12.5 ms at 60 Hz)
        /// allowed when probing 1f -> 2f recovery during active input; above this, adding a
        /// second speculative frame would immediately re-trigger 2f overload.
        static constexpr std::int64_t STEP_UP_ROLLBACK_BUDGET_NUM = 75;

        /// Denominator for STEP_UP_ROLLBACK_BUDGET_NUM.
        static constexpr std::int64_t STEP_UP_ROLLBACK_BUDGET_DEN = 100;

        /// Frames (3 s at 60 Hz) after a rollback with configured depth >= 2 to maintain the
        /// ADPF work floor across interleaved calm commit frames so the OS governor does not
        /// downclock the prime core between stick/button bursts.
        static constexpr std::uint32_t ADPF_BOOST_HOLD_FRAMES = 180;

        /// Minimum observed rollback work share (% of frame budget, ~10.8 ms at 60 Hz) before
        /// engaging the ADPF clock floor; light titles whose rollbacks already fit well below
        /// budget incur zero extra clock boost.
        static constexpr std::int64_t ADPF_BOOST_TRIGGER_PCT = 65;

        /// Maximum frame-budget share (% at 60 Hz, ~13.0 ms vs ADPF's 8.33 ms target) reported
        /// as the ADPF work floor during active heavy 2f rollbacks so Android keeps the prime
        /// core boosted instead of parking it at mid-clock on calm frames.
        static constexpr std::int64_t ADPF_HINT_FLOOR_MAX_PCT = 78;

        /// Consecutive input-change rollbacks at depth >= 2 before deferring the intermediate
        /// (Slot 1) checkpoint during continuous stick/touch bursts; skips ~2.3 ms of redundant
        /// serialization and hot-set backup every rollback frame while input keeps changing.
        static constexpr std::uint32_t DEFER_SECOND_CKPT_STREAK = 2;

        /// Maximum read-only FS File::Read size (64 KiB) completed synchronously with zero
        /// simulated delay while Run-Ahead is active; prevents periodic BGM/SFX streaming reads
        /// from leaving unserializable AsyncWakeUpCallback timers pending across VBlanks and
        /// repeatedly disengaging Run-Ahead (~1.6x/s in streaming titles) while keeping large
        /// uncached archive/level loads asynchronous on host threads.
        static constexpr std::size_t SYNC_FILE_READ_MAX_BYTES = 64 * 1024;
    };

    struct InputSnapshot {
        std::uint32_t buttons{};
        std::int16_t circle_x{};
        std::int16_t circle_y{};
        std::int16_t cstick_x{};
        std::int16_t cstick_y{};
        std::uint16_t touch_x{};
        std::uint16_t touch_y{};
        bool touch_valid{};
    };

    enum class Action {
        /// Run normal emulation (Run-Ahead disabled, unsafe, or auto-disengaged).
        Bypass,
        /// Currently speculative, but must exit cleanly: commit or rollback then run normal.
        DisengageAndBypass,
        /// Not yet speculative: run 1 canonical frame (audio ON, video OFF) + checkpoint +
        /// 1 speculative frame (audio buffered, video ON).
        Prime,
        /// Already 1 frame ahead and real input matches speculated input: commit buffered
        /// audio, discard undo log in O(1), checkpoint, and step 1 speculative frame (1.0x CPU).
        CommitAndStep,
        /// Already 1 frame ahead, but real input changed (or speculation aborted): replay
        /// undo log + restore non-RAM checkpoint, discard speculative audio, run 1 canonical
        /// frame + checkpoint + 1 speculative frame.
        RollbackAndResim,
    };

    struct FrameInput {
        /// Configured run-ahead frame count (0 = off, 1..MAX_RUN_AHEAD_FRAMES).
        std::uint32_t configured_frames{};
        /// True when emulation is in a safe state for speculation (HLE DSP, no NCE,
        /// no active networking/wireless, no active interpolation FPS mod, no pending save state).
        bool eligible{};
        /// True if the previous speculative frame encountered an un-speculatable side effect
        /// (e.g. FS save write, VMA remap, or dirty-page undo-log overflow).
        bool speculation_aborted{};
        /// Current real host input sampled at the start of this tick.
        InputSnapshot current_input{};
        /// Wall-clock emulation + checkpoint CPU work time of the previous tick (us).
        std::int64_t last_work_us{};
        /// Target frame interval (e.g. 16667 us at 60 Hz, 33333 us at 30 Hz).
        std::int64_t frame_budget_us{};
        /// True when the previous depth >= 2 step deferred its intermediate checkpoint (coalescing
        /// both speculative frames into Slot 0). On the first calm input-match frame, the policy
        /// requests one non-deferred RollbackAndResim to re-materialize the full 2-slot ring.
        bool intermediate_checkpoint_deferred{};
    };

    struct Decision {
        Action action{Action::Bypass};
        bool input_changed{};
        bool auto_disengaged{};
        /// Active target run-ahead depth (1..MAX_RUN_AHEAD_FRAMES) when priming/speculating.
        std::uint32_t target_depth{};
        /// True when a depth >= 2 rollback should skip capturing the intermediate (Slot 1)
        /// checkpoint and coalesce both speculative frames into Slot 0 during a continuous burst.
        bool defer_intermediate_checkpoint{};
    };

    struct Stats {
        std::uint64_t frames_primed{};
        std::uint64_t frames_committed{};
        std::uint64_t frames_rolled_back{};
        std::uint64_t frames_aborted{};
        std::uint64_t overload_disengages{};
        std::uint64_t depth_step_downs{};
        std::uint64_t deferred_intermediate_checkpoints{};
    };

    static std::int32_t QuantizeAxis(std::int16_t value) {
        const std::int32_t v = static_cast<std::int32_t>(value);
        if (v > -Thresholds::ANALOG_DEADZONE && v < Thresholds::ANALOG_DEADZONE) {
            return 0;
        }
        return v / Thresholds::ANALOG_QUANTUM;
    }

    static bool HasInputChanged(const InputSnapshot& a, const InputSnapshot& b) {
        if (a.buttons != b.buttons) {
            return true;
        }
        if (QuantizeAxis(a.circle_x) != QuantizeAxis(b.circle_x) ||
            QuantizeAxis(a.circle_y) != QuantizeAxis(b.circle_y)) {
            return true;
        }
        if (QuantizeAxis(a.cstick_x) != QuantizeAxis(b.cstick_x) ||
            QuantizeAxis(a.cstick_y) != QuantizeAxis(b.cstick_y)) {
            return true;
        }
        if (a.touch_valid != b.touch_valid) {
            return true;
        }
        if (a.touch_valid) {
            const std::int32_t dx =
                static_cast<std::int32_t>(a.touch_x) - static_cast<std::int32_t>(b.touch_x);
            const std::int32_t dy =
                static_cast<std::int32_t>(a.touch_y) - static_cast<std::int32_t>(b.touch_y);
            if (dx < -Thresholds::TOUCH_DELTA_TOLERANCE ||
                dx > Thresholds::TOUCH_DELTA_TOLERANCE ||
                dy < -Thresholds::TOUCH_DELTA_TOLERANCE ||
                dy > Thresholds::TOUCH_DELTA_TOLERANCE) {
                return true;
            }
        }
        return false;
    }

    Decision DecideFrame(const FrameInput& in) {
        const std::uint32_t wanted =
            std::min(in.configured_frames, Thresholds::MAX_RUN_AHEAD_FRAMES);

        // Learn actual rollback wall-work from the just-completed frame when the previous
        // decision triggered RollbackAndResim.
        if (last_decision_was_rollback && speculating && in.last_work_us > 0) {
            if (in.last_work_us >= observed_rollback_work_us) {
                observed_rollback_work_us = in.last_work_us;
            } else {
                const std::int64_t diff = observed_rollback_work_us - in.last_work_us;
                observed_rollback_work_us -= diff >> Thresholds::ROLLBACK_BUDGET_DECAY_SHIFT;
            }
            if (wanted >= 2) {
                if (in.last_work_us >= adpf_boost_work_us) {
                    adpf_boost_work_us = in.last_work_us;
                } else {
                    const std::int64_t diff = adpf_boost_work_us - in.last_work_us;
                    adpf_boost_work_us -= diff >> Thresholds::ROLLBACK_BUDGET_DECAY_SHIFT;
                }
                adpf_boost_frames_remaining = Thresholds::ADPF_BOOST_HOLD_FRAMES;
            }
        }
        last_decision_was_rollback = false;

        configured_depth = wanted;
        if (wanted < 2) {
            adpf_boost_frames_remaining = 0;
            adpf_boost_work_us = 0;
        } else if (adpf_boost_frames_remaining > 0) {
            --adpf_boost_frames_remaining;
            if (adpf_boost_frames_remaining == 0) {
                adpf_boost_work_us = 0;
            }
        }

        // Update overload / step-down / cooldown state when frame timing is valid.
        if (in.frame_budget_us > 0 && in.last_work_us > 0) {
            const std::int64_t overload_limit =
                (in.frame_budget_us * Thresholds::OVERLOAD_BUDGET_NUM) /
                Thresholds::OVERLOAD_BUDGET_DEN;
            const std::int64_t recovery_limit =
                (in.frame_budget_us * Thresholds::RECOVERY_BUDGET_NUM) /
                Thresholds::RECOVERY_BUDGET_DEN;

            if (cooldown_remaining > 0) {
                --cooldown_remaining;
                if (cooldown_remaining == 0 && in.last_work_us > recovery_limit) {
                    // Still heavy: keep waiting before re-probing.
                    cooldown_remaining = Thresholds::OVERLOAD_COOLDOWN_FRAMES / 2;
                }
            } else if (step_down_cooldown_remaining > 0) {
                if (wanted <= 1) {
                    step_down_cooldown_remaining = 0;
                } else {
                    --step_down_cooldown_remaining;
                    if (step_down_cooldown_remaining == 0) {
                        const std::int64_t step_up_rb_limit =
                            (in.frame_budget_us * Thresholds::STEP_UP_ROLLBACK_BUDGET_NUM) /
                            Thresholds::STEP_UP_ROLLBACK_BUDGET_DEN;
                        const bool recent_rb_too_heavy =
                            frames_since_last_rollback < Thresholds::STEP_DOWN_COOLDOWN_FRAMES &&
                            observed_rollback_work_us > step_up_rb_limit;
                        if (in.last_work_us > recovery_limit || recent_rb_too_heavy) {
                            step_down_cooldown_remaining = Thresholds::STEP_DOWN_COOLDOWN_FRAMES / 2;
                        }
                    }
                }
                if (speculating && in.last_work_us > overload_limit) {
                    if (++overload_streak >= Thresholds::OVERLOAD_STREAK_LIMIT) {
                        cooldown_remaining = Thresholds::OVERLOAD_COOLDOWN_FRAMES;
                        step_down_cooldown_remaining = 0;
                        overload_streak = 0;
                        ++stats.overload_disengages;
                    }
                } else {
                    overload_streak = 0;
                }
            } else if (speculating && in.last_work_us > overload_limit) {
                if (++overload_streak >= Thresholds::OVERLOAD_STREAK_LIMIT) {
                    overload_streak = 0;
                    if (active_depth > 1) {
                        // Gracefully step down 2f -> 1f with exponential backoff instead of
                        // hard-disengaging to 0f or flapping 2f <-> 1f every 3 seconds.
                        step_down_cooldown_remaining =
                            Thresholds::STEP_DOWN_COOLDOWN_FRAMES << step_down_backoff_level;
                        if (step_down_backoff_level < Thresholds::STEP_DOWN_MAX_BACKOFF_LEVEL) {
                            ++step_down_backoff_level;
                        }
                        stable_full_depth_frames = 0;
                        ++stats.depth_step_downs;
                    } else {
                        cooldown_remaining = Thresholds::OVERLOAD_COOLDOWN_FRAMES;
                        ++stats.overload_disengages;
                    }
                }
            } else {
                overload_streak = 0;
            }
        }

        if (wanted <= 1) {
            step_down_cooldown_remaining = 0;
            step_down_backoff_level = 0;
            stable_full_depth_frames = 0;
        } else if (speculating && active_depth >= wanted && step_down_cooldown_remaining == 0) {
            if (stable_full_depth_frames < Thresholds::STEP_DOWN_BACKOFF_RESET_FRAMES) {
                ++stable_full_depth_frames;
            }
            if (stable_full_depth_frames >= Thresholds::STEP_DOWN_BACKOFF_RESET_FRAMES) {
                step_down_backoff_level = 0;
            }
        }
        const std::uint32_t effective_wanted =
            step_down_cooldown_remaining > 0 ? std::min(wanted, std::uint32_t{1}) : wanted;
        const bool auto_disengaged = cooldown_remaining > 0;
        const bool can_run = effective_wanted > 0 && in.eligible && !auto_disengaged;

        if (!can_run) {
            prewarm_frames = 0;
            // Pre-reserve wake-up budget on the final cooldown frame so re-priming does not hitch.
            prewarm_depth =
                (in.eligible && effective_wanted > 0 && cooldown_remaining > 0 &&
                 cooldown_remaining <= Thresholds::PRIME_PREWARM_FRAMES)
                    ? effective_wanted
                    : 0;
            if (speculating) {
                speculating = false;
                active_depth = 0;
                rollback_streak = 0;
                observed_rollback_work_us = 0;
                adpf_boost_frames_remaining = 0;
                adpf_boost_work_us = 0;
                frames_since_last_rollback = Thresholds::STEP_DOWN_COOLDOWN_FRAMES;
                return Decision{
                    .action = Action::DisengageAndBypass,
                    .input_changed = HasInputChanged(last_speculated_input, in.current_input),
                    .auto_disengaged = auto_disengaged,
                    .target_depth = 0,
                };
            }
            rollback_streak = 0;
            return Decision{
                .action = Action::Bypass,
                .input_changed = false,
                .auto_disengaged = auto_disengaged,
                .target_depth = 0,
            };
        }

        if (!speculating) {
            if (prewarm_frames < Thresholds::PRIME_PREWARM_FRAMES) {
                ++prewarm_frames;
                prewarm_depth = effective_wanted;
                return Decision{
                    .action = Action::Bypass,
                    .input_changed = false,
                    .auto_disengaged = false,
                    .target_depth = 0,
                };
            }
            prewarm_frames = 0;
            prewarm_depth = 0;
            speculating = true;
            // Always enter speculation at depth 1 (1 emulated frame in 1 host VBlank) so priming
            // or re-priming after a transient async disengage never jumps multiple frames in one
            // VBlank or creates an audio/FPS surplus; depth ramps 1 -> 2 on the next calm frame.
            active_depth = 1;
            rollback_streak = 0;
            frames_since_last_rollback = Thresholds::STEP_DOWN_COOLDOWN_FRAMES;
            last_speculated_input = in.current_input;
            ++stats.frames_primed;
            return Decision{
                .action = Action::Prime,
                .input_changed = false,
                .auto_disengaged = false,
                .target_depth = active_depth,
            };
        }

        // Seamless live depth step-down (2f -> 1f) takes effect immediately on any frame.
        // Ramping up (1f -> 2f) waits for a calm CommitAndStep below so the ring grows by
        // +1 slot in 1 host VBlank with zero emulated-time or audio surplus.
        if (effective_wanted < active_depth) {
            active_depth = effective_wanted;
            observed_rollback_work_us = 0;
        }

        const bool changed = HasInputChanged(last_speculated_input, in.current_input);
        last_speculated_input = in.current_input;

        if (in.speculation_aborted) {
            ++stats.frames_aborted;
            rollback_streak = 0;
            frames_since_last_rollback = 0;
            last_decision_was_rollback = true;
            return Decision{
                .action = Action::RollbackAndResim,
                .input_changed = changed,
                .auto_disengaged = false,
                .target_depth = active_depth,
                .defer_intermediate_checkpoint = false,
            };
        }

        if (!changed) {
            rollback_streak = 0;
            if (in.intermediate_checkpoint_deferred) {
                // Continuous input burst ended: re-materialize the full 2-slot checkpoint ring
                // once so subsequent calm frames resume O(1) CommitAndStep with zero audio gap.
                ++stats.frames_rolled_back;
                frames_since_last_rollback = 0;
                last_decision_was_rollback = true;
                return Decision{
                    .action = Action::RollbackAndResim,
                    .input_changed = false,
                    .auto_disengaged = false,
                    .target_depth = active_depth,
                    .defer_intermediate_checkpoint = false,
                };
            }
            if (frames_since_last_rollback < std::numeric_limits<std::uint32_t>::max()) {
                ++frames_since_last_rollback;
            }
            if (effective_wanted > active_depth) {
                ++active_depth;
                observed_rollback_work_us = 0;
                stable_full_depth_frames = 0;
            }
            ++stats.frames_committed;
            return Decision{
                .action = Action::CommitAndStep,
                .input_changed = false,
                .auto_disengaged = false,
                .target_depth = active_depth,
            };
        }

        ++stats.frames_rolled_back;
        frames_since_last_rollback = 0;
        if (rollback_streak < std::numeric_limits<std::uint32_t>::max()) {
            ++rollback_streak;
        }
        const bool defer_ckpt =
            active_depth >= 2 && rollback_streak >= Thresholds::DEFER_SECOND_CKPT_STREAK;
        if (defer_ckpt) {
            ++stats.deferred_intermediate_checkpoints;
        }
        last_decision_was_rollback = true;
        return Decision{
            .action = Action::RollbackAndResim,
            .input_changed = true,
            .auto_disengaged = false,
            .target_depth = active_depth,
            .defer_intermediate_checkpoint = defer_ckpt,
        };
    }

    /**
     * Recommended minimum work budget (us) for AutoFrameDelay so the emulation thread wakes early
     * enough before each VBlank deadline to absorb a worst-case input rollback (or upcoming Prime)
     * without slipping. Returns 0 when Run-Ahead is neither speculating nor pre-warming.
     */
    std::int64_t RecommendedWorkBudgetUs(std::int64_t frame_budget_us) const {
        const std::uint32_t budget_depth = speculating ? active_depth : prewarm_depth;
        if (budget_depth == 0 || frame_budget_us <= 0) {
            return 0;
        }
        const std::int64_t seed = budget_depth >= 2 ? Thresholds::ROLLBACK_BUDGET_SEED_2F_US
                                                    : Thresholds::ROLLBACK_BUDGET_SEED_1F_US;
        const std::int64_t base = speculating ? std::max(seed, observed_rollback_work_us) : seed;
        const std::int64_t max_budget = (frame_budget_us * Thresholds::ROLLBACK_BUDGET_MAX_PCT) /
                                        Thresholds::OVERLOAD_BUDGET_DEN;
        return std::min(base + Thresholds::ROLLBACK_BUDGET_MARGIN_US, max_budget);
    }

    /**
     * Recommended ADPF work-duration floor (us) while configured at >= 2f and actively seeing
     * heavy rollbacks. Prevents Android's ADPF PID controller from downclocking the prime core
     * on interleaved calm commit frames (~6 ms) between stick/button bursts. Returns 0 when
     * Run-Ahead is off, at 1f, idle, or when rollbacks already fit lightly below budget.
     */
    [[nodiscard]] std::int64_t RecommendedAdpfWorkFloorUs(std::int64_t frame_budget_us) const {
        if (!speculating || configured_depth < 2 || adpf_boost_frames_remaining == 0 ||
            frame_budget_us <= 0) {
            return 0;
        }
        const std::int64_t trigger_us =
            (frame_budget_us * Thresholds::ADPF_BOOST_TRIGGER_PCT) /
            Thresholds::OVERLOAD_BUDGET_DEN;
        if (adpf_boost_work_us <= trigger_us) {
            return 0;
        }
        const std::int64_t max_floor_us =
            (frame_budget_us * Thresholds::ADPF_HINT_FLOOR_MAX_PCT) /
            Thresholds::OVERLOAD_BUDGET_DEN;
        return std::min(adpf_boost_work_us, max_floor_us);
    }

    /// Returns true when a read-only FS File::Read should complete synchronously with zero
    /// simulated delay while Run-Ahead is active, avoiding transient async disengagements on
    /// cached or small (<= SYNC_FILE_READ_MAX_BYTES) streaming audio/SFX reads.
    [[nodiscard]] static constexpr bool ShouldCompleteReadSynchronously(
        bool run_ahead_active, bool cache_ready, std::size_t length) noexcept {
        return run_ahead_active && (cache_ready || length <= Thresholds::SYNC_FILE_READ_MAX_BYTES);
    }

    bool IsSpeculating() const {
        return speculating;
    }

    std::uint32_t ActiveDepth() const {
        return active_depth;
    }

    const InputSnapshot& LastSpeculatedInput() const {
        return last_speculated_input;
    }

    void UpdateSpeculatedInput(const InputSnapshot& input) {
        last_speculated_input = input;
    }

    /// Synchronizes policy state when the caller must disengage early (e.g. mid-prime abort
    /// or async operation), while preserving cooldown and telemetry counters.
    void ForceDisengage() {
        speculating = false;
        active_depth = 0;
        rollback_streak = 0;
        prewarm_frames = 0;
        prewarm_depth = 0;
        last_decision_was_rollback = false;
        observed_rollback_work_us = 0;
        adpf_boost_frames_remaining = 0;
        adpf_boost_work_us = 0;
        frames_since_last_rollback = Thresholds::STEP_DOWN_COOLDOWN_FRAMES;
    }

    const Stats& GetStats() const {
        return stats;
    }

    void ResetStats() {
        stats = {};
    }

    void Reset() {
        speculating = false;
        active_depth = 0;
        configured_depth = 0;
        overload_streak = 0;
        rollback_streak = 0;
        cooldown_remaining = 0;
        step_down_cooldown_remaining = 0;
        step_down_backoff_level = 0;
        stable_full_depth_frames = 0;
        frames_since_last_rollback = Thresholds::STEP_DOWN_COOLDOWN_FRAMES;
        adpf_boost_frames_remaining = 0;
        prewarm_frames = 0;
        prewarm_depth = 0;
        last_decision_was_rollback = false;
        observed_rollback_work_us = 0;
        adpf_boost_work_us = 0;
        last_speculated_input = {};
        stats = {};
    }

private:
    bool speculating{};
    std::uint32_t active_depth{};
    std::uint32_t configured_depth{};
    std::uint32_t overload_streak{};
    std::uint32_t rollback_streak{};
    std::uint32_t cooldown_remaining{};
    std::uint32_t step_down_cooldown_remaining{};
    std::uint32_t step_down_backoff_level{};
    std::uint32_t stable_full_depth_frames{};
    std::uint32_t frames_since_last_rollback{Thresholds::STEP_DOWN_COOLDOWN_FRAMES};
    std::uint32_t adpf_boost_frames_remaining{};
    std::uint32_t prewarm_frames{};
    std::uint32_t prewarm_depth{};
    bool last_decision_was_rollback{};
    std::int64_t observed_rollback_work_us{};
    std::int64_t adpf_boost_work_us{};
    InputSnapshot last_speculated_input{};
    Stats stats{};
};

} // namespace Core
