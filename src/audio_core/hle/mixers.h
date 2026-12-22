// Copyright 2016-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <boost/serialization/array.hpp>
#include <boost/serialization/binary_object.hpp>
#include "audio_core/audio_types.h"
#include "audio_core/hle/effects.h"
#include "audio_core/hle/shared_memory.h"
#include "core/run_ahead_archive.h"

namespace AudioCore::HLE {

class Mixers final {
public:
    Mixers() {
        Reset();
    }

    void Reset();

    void Sleep();
    void Wakeup();

    DspStatus Tick(DspConfiguration& config, const IntermediateMixSamples& read_samples,
                   IntermediateMixSamples& write_samples, const std::array<QuadFrame32, 3>& input);

    void SaveRunAhead(Core::RunAheadWriter& w) const {
        w.WritePod(current_frame);
        w.WritePod(state.intermediate_mixer_volume);
        w.WritePod(state.aux_bus_enable);
        w.WritePod(state.intermediate_mix_buffer);
        for (const auto& d : state.delay_effect) {
            d.SaveRunAhead(w);
        }
        w.WritePod(state.output_format);
    }

    bool LoadRunAhead(Core::RunAheadReader& r) {
        if (!r.ReadPod(current_frame) || !r.ReadPod(state.intermediate_mixer_volume) ||
            !r.ReadPod(state.aux_bus_enable) || !r.ReadPod(state.intermediate_mix_buffer)) {
            return false;
        }
        for (auto& d : state.delay_effect) {
            if (!d.LoadRunAhead(r)) {
                return false;
            }
        }
        return r.ReadPod(state.output_format);
    }

    /// Mixes a frame the application has not been asked for yet, see Source::TickAhead. An
    /// auxiliary bus that goes by way of the application is silent for it: the application has
    /// had nothing to send back.
    void TickAhead(const std::array<QuadFrame32, 3>& input);

    /// As Tick, without a frame: see Source::TickWithoutFrame.
    DspStatus TickWithoutFrame(DspConfiguration& config) {
        ParseConfig(config);
        return GetCurrentStatus();
    }

    StereoFrame16 GetOutput() const {
        return current_frame;
    }

private:
    StereoFrame16 current_frame = {};
    StereoFrame16 backup_frame = {}; // TODO(PabloMK7): Check if we actually need this

    using OutputFormat = DspConfiguration::OutputFormat;

    struct MixerState {
        std::array<float, 3> intermediate_mixer_volume = {};

        std::array<bool, 2> aux_bus_enable = {};
        std::array<QuadFrame32, 3> intermediate_mix_buffer = {};

        // Effect index i applies to intermediate_mix_buffer[i + 1].
        std::array<DelayEffect, 2> delay_effect = {};
        std::array<ReverbEffect, 2> reverb_effect = {};

        OutputFormat output_format = OutputFormat::Stereo;

        template <class Archive>
        void serialize(Archive& ar, const unsigned int) {
            ar & intermediate_mixer_volume;
            ar & aux_bus_enable;
            ar & intermediate_mix_buffer;
            ar & delay_effect;
            ar & reverb_effect;
            ar & output_format;
        }
    };

    MixerState state;
    MixerState backup_state;

    /// Whether an auxiliary bus was silent in the last frame for being mixed ahead of the
    /// application, see TickAhead. Not part of a save state: it lasts for a hold-up.
    std::array<bool, 2> aux_silent = {};

    /// INTERNAL: Update our internal state based on the current config.
    void ParseConfig(DspConfiguration& config);
    /// INTERNAL: Read samples from shared memory that have been modified by the ARM11.
    void AuxReturn(const IntermediateMixSamples& read_samples);
    /// INTERNAL: Write samples to shared memory for the ARM11 to modify.
    void AuxSend(IntermediateMixSamples& write_samples, const std::array<QuadFrame32, 3>& input);
    /// INTERNAL: Apply the delay and reverb effects.
    void ApplyEffects();
    /// INTERNAL: Mix current_frame.
    void MixCurrentFrame();
    /// INTERNAL: Downmix from quadraphonic to stereo based on status.output_format and accumulate
    /// into current_frame.
    void DownmixAndMixIntoCurrentFrame(float gain, const QuadFrame32& samples);
    /// INTERNAL: Generate DspStatus based on internal state.
    DspStatus GetCurrentStatus() const;

    template <class Archive>
    void serialize(Archive& ar, const unsigned int) {
        ar & current_frame;
        ar & backup_frame;
        ar & state;
        ar & backup_state;
    }
    friend class boost::serialization::access;
};

} // namespace AudioCore::HLE
