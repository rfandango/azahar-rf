// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <chrono>
#include "common/common_types.h"
#include "common/resolution_scale.h"

namespace VideoCore {

/**
 * Isolated zero-cost dynamic resolution & console-GPU-model pacing controller for RendererBase.
 *
 * Aggregates host GPU busy time, emulation GPU-wait time, host work, and emulated time across
 * `LOAD_WINDOW` VBlanks, then decides:
 *  1. Whether the console GPU delay model should cost the game frames (`ModelAction`).
 *  2. Whether the resolution scale reduction should step down under GPU overload or step back up
 *     when headroom returns (`ScaleAction`), with settling windows and exponential raise patience.
 *
 * Pure C++ with no Core::System, Settings, or Renderer dependencies for headless unit testing.
 */
class ResolutionPolicy {
public:
    struct Thresholds {
        /// VBlanks the GPU's load is summed over before evaluating a governor window.
        static constexpr u32 LOAD_WINDOW = 30;
        /// Full-rate GPU load below which the console GPU delay model stops costing VBlanks.
        static constexpr float MODEL_ROOM_LOAD = 0.85f;
        /// GPU load above which the console GPU delay model is allowed to set the game's pace.
        static constexpr float MODEL_FULL_LOAD = 0.93f;
        /// Consecutive windows speaking for a model toggle before flipping it.
        static constexpr u32 MODEL_CHANGE_WINDOWS = 2;
        /// Consecutive overloaded windows with emulation behind before stepping scale down.
        static constexpr u32 OVERLOADED_WINDOWS = 3;
        /// Consecutive roomy windows (pixel-scaled load <= ROOM_LOAD) before stepping scale up.
        static constexpr u32 ROOMY_WINDOWS = 10;
        /// Initial calm windows without GPU waits before trying a scale raise.
        static constexpr u32 CALM_WINDOWS = 60;
        /// Maximum calm windows after repeated failed raises (exponential backoff cap).
        static constexpr u32 MAX_CALM_WINDOWS = 1200;
        /// Windows a raised scale must survive before resetting raise patience back to CALM_WINDOWS.
        static constexpr u32 PROVEN_WINDOWS = 40;
        /// Windows ignored immediately after any scale change while cost settles.
        static constexpr u32 SETTLING_WINDOWS = 2;
        /// GPU busy share from which the GPU can be what holds emulation back.
        static constexpr float BUSY_LOAD = 0.85f;
        /// Emulation GPU-wait share from which emulation counts as held back by the GPU.
        static constexpr float HELD_BACK = 0.10f;
        /// Projected next-scale GPU load ceiling for an immediate "room for it" raise.
        static constexpr float ROOM_LOAD = 0.80f;
        /// Margin multiplier above 1.0 on work/emulated ratio to count emulation as behind.
        static constexpr double BEHIND_MARGIN = 1.003;
    };

    enum class ScaleAction : u8 {
        None,
        Lowered,
        RaisedRoom,
        RaisedTry,
    };

    struct WindowMetrics {
        float load{};
        float waited{};
        float frame_rate{};
        bool behind{};
    };

    struct Decision {
        bool window_ready{};
        WindowMetrics metrics{};
        bool model_changed{};
        bool model_costs_frames{};
        ScaleAction scale_action{ScaleAction::None};
        u32 reduction{};
    };

    /// Maximum whole-factor reduction allowed for `asked` (down to half, never to 1x).
    [[nodiscard]] static constexpr u32 MostReduction(Common::ResolutionScale asked) noexcept {
        return asked <= Common::ResolutionScale::Whole(2)
                   ? 0
                   : asked.Steps() / (2 * Common::ResolutionScale::STEPS);
    }

    [[nodiscard]] static constexpr Common::ResolutionScale Reduced(Common::ResolutionScale asked,
                                                                   u32 reduction) noexcept {
        return Common::ResolutionScale::FromSteps(asked.Steps() -
                                                  reduction * Common::ResolutionScale::STEPS);
    }

    [[nodiscard]] bool IsWindowOpen() const noexcept {
        return window_open;
    }

    /// Accumulates time the emulation thread spent waiting on the GPU during an open window.
    void NoteGpuWait(std::chrono::nanoseconds delta) noexcept {
        if (window_open) {
            window_waited += delta;
        }
    }

    /// Closes the current accumulation window (e.g. when GPU timing is unavailable).
    void CloseWindow() noexcept {
        window_open = false;
    }

    /// Feeds one VBlank sample into the `LOAD_WINDOW` accumulator; returns a completed
    /// `WindowMetrics` once `LOAD_WINDOW` samples have been gathered.
    [[nodiscard]] bool AccumulateVBlank(std::chrono::steady_clock::time_point now,
                                        std::chrono::nanoseconds gpu_busy,
                                        std::chrono::microseconds host_work,
                                        std::chrono::microseconds emulated, u64 game_frames,
                                        double speed_limit, WindowMetrics& out) noexcept {
        const auto restart = [&] {
            window_open = true;
            window_start = now;
            window_vblanks = 0;
            window_busy = {};
            window_waited = {};
            window_work = {};
            window_emulated = {};
            window_game_frames = game_frames;
        };
        if (!window_open) {
            restart();
            return false;
        }
        window_busy += gpu_busy;
        window_work += host_work;
        window_emulated += emulated;
        if (++window_vblanks < Thresholds::LOAD_WINDOW) {
            return false;
        }
        const double wall = std::chrono::duration<double>(now - window_start).count();
        const auto share = [wall](std::chrono::nanoseconds time) {
            return wall > 0.0
                       ? static_cast<float>(std::chrono::duration<double>(time).count() / wall)
                       : 0.0f;
        };
        out.load = share(window_busy);
        out.waited = share(window_waited);
        out.behind = speed_limit > 0.0 &&
                     static_cast<double>(window_work.count()) >
                         static_cast<double>(window_emulated.count()) / speed_limit *
                             Thresholds::BEHIND_MARGIN;
        out.frame_rate = static_cast<float>(game_frames - window_game_frames) /
                         static_cast<float>(Thresholds::LOAD_WINDOW);
        restart();
        return true;
    }

    /// Pure window-level evaluation (unit-testable directly with synthetic `WindowMetrics`).
    [[nodiscard]] Decision EvaluateWindow(const WindowMetrics& m, Common::ResolutionScale asked,
                                          u32 current_reduction, bool governs, bool models,
                                          bool current_model_costs, double speed_limit) noexcept {
        Decision out{};
        out.window_ready = true;
        out.metrics = m;
        out.model_costs_frames = current_model_costs;

        if (models) {
            const float at_full_rate = m.load / std::clamp(m.frame_rate, 0.25f, 1.f);
            const bool speaks_for_change =
                current_model_costs ? (!m.behind && at_full_rate < Thresholds::MODEL_ROOM_LOAD)
                                    : (m.behind || m.load > Thresholds::MODEL_FULL_LOAD);
            model_change_windows = speaks_for_change ? model_change_windows + 1 : 0;
            if (model_change_windows >= Thresholds::MODEL_CHANGE_WINDOWS) {
                model_change_windows = 0;
                out.model_changed = true;
                out.model_costs_frames = !current_model_costs;
            }
        } else {
            out.model_costs_frames = false;
            model_change_windows = 0;
        }

        const u32 most_reduction = MostReduction(asked);
        u32 reduction = std::min(current_reduction, most_reduction);
        out.reduction = reduction;

        if (!governs || speed_limit <= 0.0 || speed_limit > 1.0) {
            if (!governs) {
                out.reduction = 0;
            }
            overloaded_windows = roomy_windows = calm_windows = 0;
            return out;
        }
        if (settling_windows != 0) {
            settling_windows--;
            return out;
        }
        if (raise_patience == 0) {
            raise_patience = Thresholds::CALM_WINDOWS;
        }
        if (raise_unproven && ++windows_since_raise >= Thresholds::PROVEN_WINDOWS) {
            raise_unproven = false;
            raise_patience = Thresholds::CALM_WINDOWS;
        }

        if (m.waited >= Thresholds::HELD_BACK && m.load >= Thresholds::BUSY_LOAD) {
            roomy_windows = calm_windows = 0;
            if (m.behind && ++overloaded_windows >= Thresholds::OVERLOADED_WINDOWS &&
                reduction < most_reduction) {
                reduction++;
                out.reduction = reduction;
                out.scale_action = ScaleAction::Lowered;
                overloaded_windows = 0;
                settling_windows = Thresholds::SETTLING_WINDOWS;
                if (raise_unproven) {
                    raise_unproven = false;
                    raise_patience =
                        std::min(raise_patience * 2, Thresholds::MAX_CALM_WINDOWS);
                }
            }
            return out;
        }
        overloaded_windows = 0;
        if (reduction == 0) {
            roomy_windows = calm_windows = 0;
            return out;
        }

        const float scale = Reduced(asked, reduction).Factor();
        const float pixels = ((scale + 1.f) * (scale + 1.f)) / (scale * scale);
        roomy_windows = m.load * pixels <= Thresholds::ROOM_LOAD ? roomy_windows + 1 : 0;
        calm_windows = m.waited < Thresholds::HELD_BACK ? calm_windows + 1 : 0;
        const bool room = roomy_windows >= Thresholds::ROOMY_WINDOWS;
        if (room || calm_windows >= raise_patience) {
            reduction--;
            out.reduction = reduction;
            out.scale_action = room ? ScaleAction::RaisedRoom : ScaleAction::RaisedTry;
            roomy_windows = calm_windows = 0;
            settling_windows = Thresholds::SETTLING_WINDOWS;
            windows_since_raise = 0;
            raise_unproven = true;
        }
        return out;
    }

    [[nodiscard]] u32 RaisePatience() const noexcept {
        return raise_patience == 0 ? Thresholds::CALM_WINDOWS : raise_patience;
    }

    void Reset() noexcept {
        *this = ResolutionPolicy{};
    }

private:
    bool window_open{};
    std::chrono::steady_clock::time_point window_start{};
    u32 window_vblanks{};
    std::chrono::nanoseconds window_busy{};
    std::chrono::nanoseconds window_waited{};
    std::chrono::microseconds window_work{};
    std::chrono::microseconds window_emulated{};
    u64 window_game_frames{};
    u32 model_change_windows{};
    u32 overloaded_windows{};
    u32 roomy_windows{};
    u32 calm_windows{};
    u32 settling_windows{};
    u32 windows_since_raise{};
    bool raise_unproven{};
    u32 raise_patience{};
};

} // namespace VideoCore
