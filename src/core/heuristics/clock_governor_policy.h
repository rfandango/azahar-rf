// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include "common/common_types.h"

namespace Core {

/**
 * Isolated zero-cost dynamic processor-clock governor policy for Core::Timing.
 *
 * Measures host work and thread CPU load over `STRETCH_VBLANKS` VBlanks against emulated time
 * and the busiest guest core's active share. Steps down the granted N3DS/O3DS clock multiplier
 * when the host cannot sustain real time (down to `LEAST`, or 1.0 when `console_floor` is set),
 * and steps it back up gradually (`STEP_UP`) when headroom returns.
 *
 * Pure C++ with no Timing, Settings, or TraceMarkers dependencies for headless unit testing.
 */
class ClockGovernorPolicy {
public:
    struct Thresholds {
        /// Max single-VBlank host work (us) before rejecting the sample as a pause/state load.
        static constexpr s64 NOT_A_MEASURE_US = 250'000;
        /// VBlanks per measurement stretch (~1/6 s at 60 Hz).
        static constexpr u32 STRETCH_VBLANKS = 10;
        /// Host load threshold above which the granted clock is reduced.
        static constexpr double TOO_MUCH = 0.93;
        /// Target host load aimed for when scaling the granted clock.
        static constexpr double AIM = 0.85;
        /// Host load below which the granted clock may step back up.
        static constexpr double ROOM = 0.80;
        /// Minimum active share of the busiest guest core to treat host load as CPU-bound.
        static constexpr double ALL_OF_IT = 0.9;
        /// Maximum multiplicative step-up per stretch.
        static constexpr double STEP_UP = 1.1;
        /// Minimum granted clock floor (fraction of Old 3DS 268 MHz clock).
        static constexpr double LEAST = 0.4;
        /// Consecutive overloaded stretches required before stepping below 1.0x O3DS clock.
        static constexpr u32 FOR_A_WHILE = 3;
        /// Minimum multiplicative step-down per stretch when dropping below 1.0x O3DS clock.
        static constexpr double STEP_DOWN = 0.75;
    };

    /// Pure stretch-level clock update (directly unit-testable with synthetic load values).
    [[nodiscard]] double EvaluateStretch(double granted, double asked, double load, double own_load,
                                         double busiest, bool console_floor) noexcept {
        const double least = console_floor ? 1.0 : Thresholds::LEAST;
        if (granted < least) {
            return least;
        }
        if (granted > 1.0) {
            if (load > Thresholds::TOO_MUCH && busiest > Thresholds::ALL_OF_IT) {
                return std::clamp(granted * Thresholds::AIM / load, 1.0, asked);
            }
            if (load < Thresholds::ROOM && granted < asked) {
                return std::min(
                    asked, granted * std::min(Thresholds::STEP_UP,
                                              Thresholds::AIM / std::max(load, 0.01)));
            }
            return granted;
        }
        if (own_load > Thresholds::TOO_MUCH && busiest > Thresholds::ALL_OF_IT) {
            if (++overloaded >= Thresholds::FOR_A_WHILE) {
                return std::clamp(std::max(granted * Thresholds::AIM / own_load,
                                           granted * Thresholds::STEP_DOWN),
                                  least, granted);
            }
            return granted;
        }
        overloaded = 0;
        if (granted < 1.0) {
            if (own_load < Thresholds::ROOM) {
                return std::min(
                    1.0, granted * std::min(Thresholds::STEP_UP,
                                            Thresholds::AIM / std::max(own_load, 0.01)));
            }
            return granted;
        }
        if (load < Thresholds::ROOM && granted < asked) {
            return std::min(
                asked, granted * std::min(Thresholds::STEP_UP,
                                          Thresholds::AIM / std::max(load, 0.01)));
        }
        return granted;
    }

    /// Accumulates one VBlank and evaluates when `STRETCH_VBLANKS` samples have elapsed.
    /// `sample_core_ticks(core, ticks_out, idle_ticks_out)` reads per-core counters lazily only at
    /// stretch boundaries.
    template <typename SampleCoreFn>
    [[nodiscard]] double StepVBlank(double granted, double asked, s64 emulated_us_in,
                                    s64 work_us_in, s64 cpu_us_in, double speed_limit,
                                    bool console_floor, std::size_t core_count,
                                    SampleCoreFn&& sample_core_ticks) noexcept {
        if (emulated_us_in <= 0 || work_us_in > Thresholds::NOT_A_MEASURE_US || speed_limit <= 0.0) {
            Reset();
            return granted;
        }
        emulated_us += emulated_us_in;
        work_us += work_us_in;
        cpu_us += cpu_us_in;
        if (++vblanks < Thresholds::STRETCH_VBLANKS) {
            return granted;
        }

        double busiest = 0.0;
        const std::size_t cores = std::min(core_count, ticks.size());
        for (std::size_t core = 0; core < cores; core++) {
            u64 t = 0;
            u64 idle = 0;
            sample_core_ticks(core, t, idle);
            const u64 passed = t - ticks[core];
            const u64 idled = idle - idle_ticks[core];
            if (has_baseline && passed > 0) {
                busiest = std::max(busiest, 1.0 - static_cast<double>(idled) / passed);
            }
            ticks[core] = t;
            idle_ticks[core] = idle;
        }

        const double load =
            static_cast<double>(work_us) * speed_limit / static_cast<double>(emulated_us);
        const double own_load =
            static_cast<double>(cpu_us) * speed_limit / static_cast<double>(emulated_us);
        const bool measured = has_baseline;
        vblanks = 0;
        emulated_us = 0;
        work_us = 0;
        cpu_us = 0;
        has_baseline = true;
        if (!measured) {
            return granted;
        }
        return EvaluateStretch(granted, asked, load, own_load, busiest, console_floor);
    }

    void Reset() noexcept {
        *this = ClockGovernorPolicy{};
    }

private:
    u32 vblanks{};
    s64 emulated_us{};
    s64 work_us{};
    s64 cpu_us{};
    u32 overloaded{};
    bool has_baseline{};
    std::array<u64, 4> ticks{};
    std::array<u64, 4> idle_ticks{};
};

} // namespace Core
