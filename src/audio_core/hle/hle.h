// Copyright 2017-2025 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <memory>
#include <vector>
#include <boost/serialization/export.hpp>
#include "audio_core/audio_types.h"
#include "audio_core/dsp_interface.h"
#include "common/common_types.h"
#include "core/hle/service/dsp/dsp_dsp.h"
#include "core/memory.h"

namespace Core {
class RunAheadReader;
class RunAheadWriter;
class Timing;
}

namespace Memory {
class MemorySystem;
}

namespace AudioCore {

class DspHle final : public DspInterface {
public:
    explicit DspHle(Core::System& system);
    explicit DspHle(Core::System& system, Memory::MemorySystem& memory, Core::Timing& timing);
    ~DspHle();

    u16 RecvData(u32 register_number) override;
    bool RecvDataIsReady(u32 register_number) const override;
    void SetSemaphore(u16 semaphore_value) override;
    std::vector<u8> PipeRead(DspPipe pipe_number, std::size_t length) override;
    std::size_t GetPipeReadableSize(DspPipe pipe_number) const override;
    void PipeWrite(DspPipe pipe_number, std::span<const u8> buffer) override;

    void SetInterruptHandler(
        std::function<void(Service::DSP::InterruptType type, DspPipe pipe)> handler) override;

    void LoadComponent(std::span<const u8> buffer) override;
    void UnloadComponent() override;

    /// Silences audio mixing and detaches timing/service callbacks before reusing DspHle across a
    /// save-state load (avoids tearing down and reopening the host Cubeb audio stream).
    /// Pass `reset_aac = false` for Run-Ahead rollbacks so FAAD2 keeps its MDCT overlap-add state.
    void PrepareForStateLoad(bool reset_aac = true);
    /// Re-registers the DSP audio tick callback after Core::Timing has been reset.
    void RebindTiming();
    /// Re-enables audio mixing after both DspHle and MemorySystem state have been restored.
    void FinishStateLoad();

    /// Flat binary Run-Ahead checkpoint save/restore (bypasses Boost.Serialization and
    /// skips the 256 KiB backup_dsp_memory blob handled by RunAheadRamDelta).
    void SaveRunAheadState(Core::RunAheadWriter& w);
    bool LoadRunAheadState(Core::RunAheadReader& r);

protected:
    bool ProduceFrameAhead() override;

private:
    struct Impl;
    friend struct Impl;
    std::unique_ptr<Impl> impl;

    template <class Archive>
    void serialize(Archive& ar, const unsigned int);
    friend class boost::serialization::access;
};

} // namespace AudioCore
