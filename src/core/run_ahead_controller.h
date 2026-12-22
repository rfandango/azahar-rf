// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>
#include "common/common_types.h"
#include "core/heuristics/run_ahead_policy.h"
#include "core/run_ahead_checkpoint_context.h"
#include "core/run_ahead_ram.h"

namespace Core {

class System;

/// Owns the Lazy-Rollback Delta Run-Ahead state machine, checkpoint ring, VMA snapshots,
/// RAM dirty-page tracker, and checkpoint preservation context on behalf of `Core::System`.
class RunAheadController {
public:
    explicit RunAheadController(System& system);
    ~RunAheadController();

    RunAheadController(const RunAheadController&) = delete;
    RunAheadController& operator=(const RunAheadController&) = delete;

    /// Called by GPU::VBlankCallback at the end of each emulated VBlank period.
    void NoteFrameBoundary();

    /// True when a VBlank boundary has been flagged and needs handling at the top of RunLoop.
    /// Also true when a speculative frame has to be given up before its end.
    [[nodiscard]] bool IsBoundaryPending() const noexcept {
        return boundary_pending || IsStopRequested();
    }

    /// True once a speculative frame has given the game a made-up result (such as success for a
    /// file it did not create). The game must not run on with it: the frame is rolled back at once.
    [[nodiscard]] bool IsStopRequested() const noexcept {
        return stop_requested.load(std::memory_order_acquire);
    }

    /// True whenever Run-Ahead is actively engaged (speculating or replaying canonical).
    [[nodiscard]] bool IsActive() const noexcept {
        return phase != Phase::Idle;
    }

    /// True while executing a speculative Run-Ahead frame (side effects like disk writes or
    /// VMA remaps must defer/abort speculation rather than committing irreversible state).
    [[nodiscard]] bool IsSpeculating() const noexcept {
        return phase == Phase::RunningSpeculative || phase == Phase::PrimingSpeculative;
    }

    /// True when side effects have to be left out because the frame will be rolled back. Not so
    /// once the undo log has overflowed: such a frame is kept, so what it does has to be done for
    /// real.
    [[nodiscard]] bool MustLeaveOutSideEffects() const {
        return IsSpeculating() && !ram.Overflowed();
    }

    /// Current active Run-Ahead frame depth (0 when idle/bypassed, 1 or 2 while engaged).
    [[nodiscard]] u32 ActiveDepth() const noexcept {
        return active_depth.load(std::memory_order_relaxed);
    }

    /// Recommended ADPF work-duration floor in microseconds (0 when inactive, at 1f, or idle).
    [[nodiscard]] s64 AdpfWorkFloorUs() const noexcept {
        return adpf_work_floor_us.load(std::memory_order_relaxed);
    }

    /// Marks the active speculative frame as aborted and stops the game, so that the frame is
    /// rolled back before the game can act on the result it was given.
    void NoteSpeculationAbort();

    /// Signals a process VMA / page-table mutation during speculation, requesting abort and full
    /// VMA + page-table restoration on rollback.
    void NoteVmaMutation();

    /// Processes a pending VBlank boundary at the top of `System::RunLoop()`.
    void ProcessBoundary();

    /// Cleanly disengages Run-Ahead, committing speculative audio/RAM state if active.
    void Disengage(bool keep_audio_margin = false);

    /// Disengages ahead of a save state. A speculative frame that left out a side effect (such as a
    /// write to a save file) is rolled back first, so that the save state does not contain it.
    void DisengageForSaveState();

    /// Full teardown on `System::Shutdown()`: disengages and releases all slabs/buffers/handles.
    void Reset();

private:
    enum class Phase : u8 {
        Idle,
        RunningCanonicalThenSpec,
        PrimingSpeculative,
        RunningSpeculative,
    };

    struct VmaSnapshots;

    [[nodiscard]] bool IsEligible() const;
    void StepAtBoundary();
    [[nodiscard]] bool BeginSpeculativeStep(bool suppress_present);
    [[nodiscard]] bool CaptureCheckpoint();
    [[nodiscard]] bool RestoreCheckpoint(bool keep_ram_armed = true);
    void RollbackAndDisengage(bool keep_audio_margin = false);
    /// Whether the speculative frame left out a side effect and can still be rolled back
    [[nodiscard]] bool MustRollBack() const;
    void ReleaseDynamicBuffers();
    void LogTelemetryIfDue();

    System& system;

    RunAheadPolicy policy;
    RunAheadRamDelta ram;
    RunAheadCheckpointContext checkpoint_context;
    Phase phase{Phase::Idle};
    u32 target_depth{0};
    u32 remaining_prime{0};
    bool defer_intermediate_ckpt{false};
    bool ring_coalesced{false};
    RunAheadPolicy::InputSnapshot frozen_input{};
    struct CheckpointSlot {
        std::vector<u8> flat_buf;
        std::vector<u8> boost_buf;
        std::size_t boost_size{0};
    };
    std::array<CheckpointSlot, RunAheadRamDelta::MAX_SLOTS> checkpoint_ring;
    std::unique_ptr<VmaSnapshots> vma_snapshots;
    u32 ckpt_ring_head{0};
    u32 ckpt_ring_count{0};
    std::size_t last_ckpt_flat_bytes{0};
    std::size_t last_ckpt_sm_bytes{0};
    std::size_t last_ckpt_arch_bytes{0};
    std::size_t last_ckpt_kern_bytes{0};
    std::vector<RunAheadRamDelta::RestoredPage> restored_pages;
    bool boundary_pending{false};
    std::atomic<bool> speculation_aborted{false};
    std::atomic<bool> stop_requested{false};
    std::atomic<bool> vma_mutated{false};
    bool ram_configured{false};
    u64 last_ckpt_us{0};
    u64 last_rb_us{0};
    u64 ckpt_us_sum{0};
    u64 ckpt_flat_us_sum{0};
    u64 ckpt_sm_us_sum{0};
    u64 ckpt_arch_us_sum{0};
    u64 ckpt_kern_us_sum{0};
    u64 ckpt_count{0};
    u64 rb_us_sum{0};
    u64 rb_flat_us_sum{0};
    u64 rb_sm_us_sum{0};
    u64 rb_arch_us_sum{0};
    u64 rb_kern_us_sum{0};
    u64 rb_count{0};
    u64 dirty_pages_sum{0};
    u64 faults_sum{0};
    u64 telemetry_active_steps{0};
    u64 telemetry_frames{0};
    u64 async_disengages{0};
    std::atomic<u32> active_depth{0};
    std::atomic<s64> adpf_work_floor_us{0};
};

} // namespace Core
