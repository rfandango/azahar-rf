// Copyright 2016 Citra Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include "audio_core/audio_types.h"
#include "audio_core/hle/shared_memory.h"
#include "common/common_types.h"
#include "core/run_ahead_archive.h"

namespace AudioCore::HLE {

/// Preprocessing filters. There is an independent set of filters for each Source.
class SourceFilters final {
public:
    SourceFilters() {
        Reset();
    }

    /// Reset internal state.
    void Reset();

    /**
     * Enable/Disable filters
     * See also: SourceConfiguration::Configuration::simple_filter_enabled,
     *           SourceConfiguration::Configuration::biquad_filter_enabled.
     * @param simple If true, enables the simple filter. If false, disables it.
     * @param biquad If true, enables the biquad filter. If false, disables it.
     */
    void Enable(bool simple, bool biquad);

    /**
     * Configure simple filter.
     * @param config Configuration from DSP shared memory.
     */
    void Configure(SourceConfiguration::Configuration::SimpleFilter config);

    /**
     * Configure biquad filter.
     * @param config Configuration from DSP shared memory.
     */
    void Configure(SourceConfiguration::Configuration::BiquadFilter config);

    /**
     * Processes a frame in-place.
     * @param frame Audio samples to process. Modified in-place.
     */
    void ProcessFrame(StereoFrame16& frame);

    void SaveRunAhead(Core::RunAheadWriter& w) const {
        w.WritePod(simple_filter_enabled);
        w.WritePod(biquad_filter_enabled);
        simple_filter.SaveRunAhead(w);
        biquad_filter.SaveRunAhead(w);
    }

    bool LoadRunAhead(Core::RunAheadReader& r) {
        return r.ReadPod(simple_filter_enabled) && r.ReadPod(biquad_filter_enabled) &&
               simple_filter.LoadRunAhead(r) && biquad_filter.LoadRunAhead(r);
    }

private:
    bool simple_filter_enabled;
    bool biquad_filter_enabled;

    struct SimpleFilter {
        SimpleFilter() {
            Reset();
        }

        /// Resets internal state.
        void Reset();

        /**
         * Configures this filter with application settings.
         * @param config Configuration from DSP shared memory.
         */
        void Configure(SourceConfiguration::Configuration::SimpleFilter config);

        /**
         * Processes a single stereo PCM16 sample.
         * @param x0 Input sample
         * @return Output sample
         */
        std::array<s16, 2> ProcessSample(const std::array<s16, 2>& x0);

        void SaveRunAhead(Core::RunAheadWriter& w) const {
            w.WritePod(a1);
            w.WritePod(b0);
            w.WritePod(y1);
        }

        bool LoadRunAhead(Core::RunAheadReader& r) {
            return r.ReadPod(a1) && r.ReadPod(b0) && r.ReadPod(y1);
        }

    private:
        // Configuration
        s32 a1, b0;
        // Internal state
        std::array<s16, 2> y1;
    } simple_filter;

    struct BiquadFilter {
        BiquadFilter() {
            Reset();
        }

        /// Resets internal state.
        void Reset();

        /**
         * Configures this filter with application settings.
         * @param config Configuration from DSP shared memory.
         */
        void Configure(SourceConfiguration::Configuration::BiquadFilter config);

        /**
         * Processes a single stereo PCM16 sample.
         * @param x0 Input sample
         * @return Output sample
         */
        std::array<s16, 2> ProcessSample(const std::array<s16, 2>& x0);

        void SaveRunAhead(Core::RunAheadWriter& w) const {
            w.WritePod(a1);
            w.WritePod(a2);
            w.WritePod(b0);
            w.WritePod(b1);
            w.WritePod(b2);
            w.WritePod(x1);
            w.WritePod(x2);
            w.WritePod(y1);
            w.WritePod(y2);
        }

        bool LoadRunAhead(Core::RunAheadReader& r) {
            return r.ReadPod(a1) && r.ReadPod(a2) && r.ReadPod(b0) && r.ReadPod(b1) &&
                   r.ReadPod(b2) && r.ReadPod(x1) && r.ReadPod(x2) && r.ReadPod(y1) &&
                   r.ReadPod(y2);
        }

    private:
        // Configuration
        s32 a1, a2, b0, b1, b2;
        // Internal state
        std::array<s16, 2> x1;
        std::array<s16, 2> x2;
        std::array<s16, 2> y1;
        std::array<s16, 2> y2;
    } biquad_filter;
};

} // namespace AudioCore::HLE
