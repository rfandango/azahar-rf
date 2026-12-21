// Copyright 2014-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <boost/serialization/array.hpp>
#include <fmt/format.h>
#include "audio_core/dsp_interface.h"
#include "audio_core/hle/hle.h"
#include "audio_core/lle/lle.h"
#include "common/arch.h"
#include "common/archives.h"
#include "common/hitch_tracker.h"
#include "common/logging/log.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/tar_file.h"
#include "common/trace_markers.h"
#include "core/arm/arm_interface.h"
#include "core/arm/exclusive_monitor.h"
#include "core/hle/service/am/am.h"
#include "core/hle/service/cam/cam.h"
#include "core/hle/service/cfg/cfg.h"
#include "core/hle/service/hid/hid.h"
#include "core/hle/service/ir/ir_user.h"
#ifdef CITRA_NCE
#include "core/arm/nce/arm_nce.h"
#include "core/arm/nce/nce_session.h"
#include "core/arm/nce/nce_support.h"
#endif
#if CITRA_ARCH(x86_64) || CITRA_ARCH(arm64)
#include "core/arm/dynarmic/arm_dynarmic.h"
#endif
#if CITRA_ARCH(arm64)
#include "core/arm/dynarmic/ahead_translation.h"
#endif
#include "core/arm/dynarmic/jit_code_cache.h"
#include "core/arm/dyncom/arm_dyncom.h"
#ifdef HAVE_FASTINTERP
#include "core/arm/fastinterp/fastinterp.h"
#endif
#include "core/cheats/cheats.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/dumping/backend.h"
#include "core/file_sys/bundled_mods.h"
#include "core/file_sys/ncch_container.h"
#include "core/frontend/image_interface.h"
#ifdef ENABLE_GDBSTUB
#include "core/gdbstub/gdbstub.h"
#endif
#include "core/global.h"
#include "core/hle/kernel/ipc_debugger/recorder.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/process.h"
#include "core/hle/kernel/thread.h"
#include "core/hle/service/apt/applet_manager.h"
#include "core/hle/service/apt/apt.h"
#include "core/hle/service/fs/archive.h"
#include "core/hle/service/fs/fs_user.h"
#include "core/hle/service/gsp/gsp.h"
#include "core/hle/service/gsp/gsp_gpu.h"
#include "core/hle/service/ir/ir_rst.h"
#include "core/hle/service/mic/mic_u.h"
#include "core/hle/service/plgldr/plgldr.h"
#include "core/hle/service/service.h"
#include "core/hle/service/sm/sm.h"
#include "core/hw/aes/key.h"
#include "core/loader/boot_code.h"
#include "core/loader/loader.h"
#include "core/movie.h"
#include "core/savestate.h"
#ifdef ENABLE_SCRIPTING
#include "core/rpc/server.h"
#endif
#include "network/network.h"
#include "video_core/custom_textures/custom_tex_manager.h"
#include "video_core/gpu.h"
#include "video_core/renderer_base.h"

namespace Core {

/*static*/ System System::s_instance;

template <>
Core::System& Global() {
    return System::GetInstance();
}

template <>
Kernel::KernelSystem& Global() {
    return System::GetInstance().Kernel();
}

template <>
Core::Timing& Global() {
    return System::GetInstance().CoreTiming();
}

System::System() : movie{*this}, cheat_engine{*this}, run_ahead{*this} {
    // Process pending work instead of just sleeping while waiting for the next frame
    frame_limiter.SetWaitCallback([this](std::chrono::steady_clock::time_point deadline) {
#ifdef CITRA_NCE
        // Where the game's code runs natively and a test asked for it: the runner's thread, which
        // would rest for a run meanwhile, sleeps for about as long as this thread waits
        if (nce_naps && nce_session) {
            const auto wait = std::chrono::duration_cast<std::chrono::microseconds>(
                deadline - std::chrono::steady_clock::now());
            if (wait.count() > 0) {
                nce_session->GetHost().Nap(static_cast<u32>(wait.count()));
            }
        }
#endif
        ProcessPendingWorkUntil(deadline);
    });
}

System::~System() = default;

/**
 * Executes the thread currently scheduled on the given core. Runs a full slice when tight_loop is
 * set, a single instruction otherwise, or a single instruction if a debugger asked to step it.
 */
static void ExecuteCore(ARM_Interface& core, Kernel::Thread* thread, bool tight_loop) {
#ifdef ENABLE_GDBSTUB
    if (thread->gdb_single_step) [[unlikely]] {
        // Keep a reference to the thread in case it just exits.
        const auto thread_ref = Kernel::SharedFrom(thread);
        core.Step();
        GDBStub::OnSingleStepComplete(thread);
        return;
    }
#endif
    if (tight_loop) {
        core.Run();
    } else {
        core.Step();
    }
}

#ifdef CITRA_ENABLE_TRACE_MARKERS
namespace {

/// Profiling builds: what the slices the cores are given look like, in the log every ten
/// seconds. A slice costs the JIT next to nothing to begin and end; code run natively
/// (ARM_Native) pays a hand-over for each, so what cuts them short is worth knowing: a core that
/// is behind the others and runs alone until it is not, or what is next on a core's timer.
struct SliceTally {
    static constexpr s64 SHORT = 8'000;

    std::chrono::steady_clock::time_point since{};
    u64 checks = 0;
    u64 catch_ups = 0;
    u64 catch_up_ticks = 0;
    std::array<u64, 4> catch_ups_by_core{};
    u64 rounds = 0;
    u64 short_rounds = 0;
    u64 short_ticks = 0;
    std::array<u64, 4> short_by_core{};
    /// (By name, not by where the name is kept: a save state loaded makes the events anew)
    std::unordered_map<std::string, u64> short_by_event;
    /// Short rounds whose event was the one that made the round before short as well; and what
    /// the core that set a short round did with it: nothing to run, ran all of it, ran less
    u64 short_same_event = 0;
    s64 last_short_event = -1;
    u64 short_idle = 0;
    u64 short_ran_all = 0;
    u64 short_ran_less = 0;
    u64 short_ran_less_ticks = 0;

    void Report() {
        if ((++checks & 0xFF) != 0) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (since == std::chrono::steady_clock::time_point{}) {
            since = now;
            return;
        }
        const double seconds = std::chrono::duration<double>(now - since).count();
        if (seconds < 10.0) {
            return;
        }
        std::string events;
        for (int i = 0; i < 4 && !short_by_event.empty(); i++) {
            const auto most = std::max_element(
                short_by_event.begin(), short_by_event.end(),
                [](const auto& a, const auto& b) { return a.second < b.second; });
            events += fmt::format(" {} {:.0f}/s;", most->first, most->second / seconds);
            short_by_event.erase(most);
        }
        LOG_INFO(Core,
                 "Slices: {:.0f} rounds/s of all cores, {:.0f}/s under {} ticks ({:.0f} ticks "
                 "each; set by core 0 {:.0f}/s, 1 {:.0f}/s, 2 {:.0f}/s, 3 {:.0f}/s; next on that "
                 "core's timer:{}; the same event as the short round before {:.0f}/s; that core "
                 "then had nothing to run {:.0f}/s, ran all of it {:.0f}/s, ran less {:.0f}/s, "
                 "{:.0f} ticks each); {:.0f}/s of a core behind the others run alone ({:.0f} ticks "
                 "each; core 0 {:.0f}/s, 1 {:.0f}/s, 2 {:.0f}/s, 3 {:.0f}/s)",
                 rounds / seconds, short_rounds / seconds, SHORT,
                 short_rounds != 0 ? static_cast<double>(short_ticks) / short_rounds : 0.0,
                 short_by_core[0] / seconds, short_by_core[1] / seconds,
                 short_by_core[2] / seconds, short_by_core[3] / seconds, events,
                 short_same_event / seconds, short_idle / seconds, short_ran_all / seconds,
                 short_ran_less / seconds,
                 short_ran_less != 0 ? static_cast<double>(short_ran_less_ticks) / short_ran_less
                                     : 0.0,
                 catch_ups / seconds,
                 catch_ups != 0 ? static_cast<double>(catch_up_ticks) / catch_ups : 0.0,
                 catch_ups_by_core[0] / seconds, catch_ups_by_core[1] / seconds,
                 catch_ups_by_core[2] / seconds, catch_ups_by_core[3] / seconds);
        const u64 keep = checks;
        const s64 keep_event = last_short_event;
        *this = {};
        checks = keep;
        last_short_event = keep_event;
        since = now;
    }
};

SliceTally& Tally() {
    static SliceTally tally;
    return tally;
}

} // Anonymous namespace
#endif

System::ResultStatus System::RunLoop(bool tight_loop) {
    status = ResultStatus::Success;

    if (!IsPoweredOn()) {
        return ResultStatus::ErrorNotInitialized;
    }

#ifdef ENABLE_GDBSTUB
    if (GDBStub::IsServerEnabled()) {
        // The break flag is only set if GDB is connected,
        // we can do clearing here safely. If it is ever
        // used outside, move the clearing outside the if.
        for (auto& cpu_core : cpu_cores) {
            cpu_core->ClearBreakFlag();
        }
    }
#endif

    ProcessPendingWork();
    if (gpu) {
        gpu->DeliverInterrupts();
    }

    Signal signal{Signal::None};
    u32 param{};
    if (has_pending_signal.load(std::memory_order_acquire)) [[unlikely]] {
        std::scoped_lock lock{signal_mutex};
        if (current_signal != Signal::None) {
            signal = current_signal;
            param = signal_param;
            current_signal = Signal::None;
        }
        has_pending_signal.store(false, std::memory_order_relaxed);
    }
    switch (signal) {
    case Signal::Reset: {
        if (app_loader && app_loader->DoingInitialSetup()) {
            // Treat reset as shutdown if we are doing the initial setup
            return ResultStatus::ShutdownRequested;
        }
        Reset();
        return ResultStatus::Success;
    }
    case Signal::Shutdown:
        return ResultStatus::ShutdownRequested;
    case Signal::Load: {
        if (save_state_request_status != SaveStateStatus::NONE) {
            LOG_ERROR(Core, "A pending save state operation has not finished yet");
            status_details = "A pending save state operation has not finished yet";
            return ResultStatus::ErrorSavestate;
        }
        u64 title_id{};
        if (app_loader) {
            app_loader->ReadProgramId(title_id);
        }
        auto info = GetSaveStateInfo(title_id, movie.GetCurrentMovieID(), param);
        if (info.slot == std::numeric_limits<u32>::max()) {
            // Should not happen
            status_details = "Failed to load savestate";
            return ResultStatus::ErrorSavestate;
        }
        if (info.status == Core::SaveStateInfo::ValidationStatus::BuildMismatch) {
            status_details = info.build_name;
            return ResultStatus::ErrorSavestateBuildMismatch;
        }
        save_state_slot = param;
        save_state_request_time = std::chrono::steady_clock::now();
        save_state_request_status = SaveStateStatus::LOADING;
        break;
    }
    case Signal::Save: {
        if (save_state_request_status != SaveStateStatus::NONE) {
            LOG_ERROR(Core, "A pending save state operation has not finished yet");
            status_details = "A pending save state operation has not finished yet";
            return ResultStatus::ErrorSavestate;
        }
        save_state_slot = param;
        save_state_request_time = std::chrono::steady_clock::now();
        save_state_request_status = SaveStateStatus::SAVING;
        break;
    }
    default:
        break;
    }

    if (save_state_request_status == SaveStateStatus::LOADING && kernel.get() &&
        !kernel->AreAsyncOperationsPending()) {
        run_ahead.Disengage();
        const u32 slot = save_state_slot;
        save_state_request_status = SaveStateStatus::NONE;
        LOG_INFO(Core, "Begin load of slot {}", slot);
        try {
            System::LoadState(slot);
            LOG_INFO(Core, "Load completed");
        } catch (const std::exception& e) {
            LOG_ERROR(Core, "Error loading: {}", e.what());
            status_details = e.what();
            return ResultStatus::ErrorSavestate;
        }
        frame_limiter.WaitOnce();
        return ResultStatus::Success;
    } else if (save_state_request_status == SaveStateStatus::SAVING && kernel.get() &&
               !kernel->AreAsyncOperationsPending()) {
        run_ahead.Disengage();
        save_state_request_status = SaveStateStatus::NONE;
        const u32 slot = save_state_slot;
        LOG_INFO(Core, "Begin save to slot {}", slot);
        try {
            System::SaveState(slot);
            LOG_INFO(Core, "Save completed");
        } catch (const std::exception& e) {
            LOG_ERROR(Core, "Error saving: {}", e.what());
            status_details = e.what();
            return ResultStatus::ErrorSavestate;
        }
        frame_limiter.WaitOnce();
        return ResultStatus::Success;
    } else if (save_state_request_status != SaveStateStatus::NONE &&
               (std::chrono::steady_clock::now() - save_state_request_time) >
                   std::chrono::seconds(5)) {
        save_state_request_status = SaveStateStatus::NONE;
        LOG_ERROR(Core, "Cannot perform save state operation due to pending async operations");
        status_details = "Cannot perform save state operation due to pending async operations";
        return ResultStatus::ErrorSavestate;
    }

    if (run_ahead.IsBoundaryPending()) {
        run_ahead.ProcessBoundary();
    }

    // All cores should have executed the same amount of ticks. If this is not the case an event was
    // scheduled with a cycles_into_future smaller then the current downcount.
    // So we have to get those cores to the same global time first.
    // Scan read-only first so small JIT overshoots (<= min_delay) don't pay redundant Advance +
    // Reschedule work before falling through to the synchronized round below.
    const u64 global_ticks = timing->GetGlobalTicks();
    s64 max_delay = 0;
    for (const auto& cpu_core : cpu_cores) {
        const u64 core_ticks = cpu_core->GetTimer().GetTicks();
        if (core_ticks < global_ticks) {
            const s64 delay = static_cast<s64>(global_ticks - core_ticks);
            if (max_delay < delay) {
                max_delay = delay;
            }
        }
    }

    // jit sometimes overshoot by a few ticks which might lead to a minimal desync in the cores.
    // This small difference shouldn't make it necessary to sync the cores and would only cost
    // performance. Thus we don't sync delays below min_delay
    // (A profiling build's test may have the JIT run a session of native execution for a while,
    // to set the two side by side: the JIT's rules hold then)
    const bool jit_for_a_test = (Common::TraceMarkers::Experiments5() &
                                 Common::TraceMarkers::NoNativeExecution) != 0;
    const s64 min_delay = jit_for_a_test ? s64{JIT_SYNC_SLACK_TICKS} : sync_slack_ticks;
#ifdef CITRA_ENABLE_TRACE_MARKERS
    SliceTally& tally = Tally();
    tally.Report();
#endif
    if (max_delay > min_delay) {
        // Advance lagging cores and prefer catching up a busy core before any idle lagging core
        // so idle cores never jump ahead of a busy core that may wake them.
        ARM_Interface* best_busy_core = nullptr;
        Kernel::Thread* best_busy_thread = nullptr;
        s64 best_busy_delay = 0;
        for (auto& cpu_core : cpu_cores) {
            auto& timer = cpu_core->GetTimer();
            if (timer.GetTicks() >= global_ticks) {
                continue;
            }
            if (timer.AdvanceFast()) {
                running_core = cpu_core.get();
                kernel->SetRunningCPU(running_core);
                timer.FireDueEvents();
            }
            if (run_ahead.IsBoundaryPending()) {
                return status;
            }
            auto& tm = kernel->GetThreadManager(cpu_core->GetID());
            if (tm.GetCurrentThread() != nullptr || tm.HaveReadyThreads()) {
                running_core = cpu_core.get();
                kernel->SetRunningCPU(running_core);
                cpu_core->PrepareReschedule();
                tm.Reschedule();
            }
            Kernel::Thread* thread = tm.GetCurrentThread();
            if (thread != nullptr) {
                const s64 delay = static_cast<s64>(global_ticks - timer.GetTicks());
                if (best_busy_core == nullptr || delay > best_busy_delay) {
                    best_busy_delay = delay;
                    best_busy_core = cpu_core.get();
                    best_busy_thread = thread;
                }
            }
        }

        if (best_busy_core != nullptr && best_busy_delay == max_delay) {
            best_busy_core->GetTimer().SetNextSlice(best_busy_delay);
#ifdef CITRA_ENABLE_TRACE_MARKERS
            tally.catch_ups++;
            tally.catch_up_ticks += static_cast<u64>(best_busy_delay);
            tally.catch_ups_by_core[best_busy_core->GetID() & 3]++;
#endif
            LOG_TRACE(Core_ARM11, "Core {} running (delayed) for {} ticks", best_busy_core->GetID(),
                      best_busy_core->GetTimer().GetDowncount());
            running_core = best_busy_core;
            kernel->SetRunningCPU(running_core);
            const u64 start_ticks = best_busy_core->GetTimer().GetTicks();
            // The thread may be gone once it has run
            const u32 thread_id = best_busy_thread->GetThreadId();
            const u32 thread_priority = best_busy_thread->GetPriority();
            ExecuteCore(*best_busy_core, best_busy_thread, tight_loop);
            Common::Hitches::NoteGuestSlice(
                static_cast<u32>(best_busy_core->GetID()), false, thread_id, thread_priority,
                best_busy_core->GetTimer().GetTicks() - start_ticks);
            if (status != ResultStatus::Success) {
                return status;
            }
            Reschedule();
        } else {
            // Advance lagging idle cores together up to the earliest next timer event among them,
            // capped at global_ticks (and at any busy lagging core's ticks so idle cores never
            // jump ahead of a busy core).
            u64 target_ticks =
                best_busy_core != nullptr ? best_busy_core->GetTimer().GetTicks() : global_ticks;
            for (const auto& cpu_core : cpu_cores) {
                const auto& timer = cpu_core->GetTimer();
                const u64 core_ticks = timer.GetTicks();
                if (core_ticks < target_ticks) {
                    const u64 next_limit = core_ticks + static_cast<u64>(timer.GetMaxSliceLength());
                    target_ticks = std::min(target_ticks, next_limit);
                }
            }
            for (auto& cpu_core : cpu_cores) {
                auto& timer = cpu_core->GetTimer();
                const u64 core_ticks = timer.GetTicks();
                if (core_ticks >= target_ticks ||
                    kernel->GetThreadManager(cpu_core->GetID()).GetCurrentThread() != nullptr) {
                    continue;
                }
                const s64 step = static_cast<s64>(target_ticks - core_ticks);
                timer.SetNextSlice(step);
#ifdef CITRA_ENABLE_TRACE_MARKERS
                tally.catch_ups++;
                tally.catch_up_ticks += static_cast<u64>(step);
                tally.catch_ups_by_core[cpu_core->GetID() & 3]++;
#endif
                LOG_TRACE(Core_ARM11, "Core {} idling (delayed) for {} ticks", cpu_core->GetID(),
                          timer.GetDowncount());
                timer.Idle();
                Common::Hitches::NoteGuestSlice(static_cast<u32>(cpu_core->GetID()), true, 0, 0,
                                                timer.GetTicks() - core_ticks);
            }
        }
    } else {
        // Now all cores are at the same global time. Advance timers and determine the round's
        // upper bound max_slice, skipping SetRunningCPU + Reschedule on idle cores with empty
        // ready queues.
        ASSERT(cpu_cores.size() <= 4);
        std::array<Kernel::Thread*, 4> round_threads{};
        bool anything_to_run = false;
        s64 max_slice = Timing::MAX_SLICE_LENGTH;
#ifdef CITRA_ENABLE_TRACE_MARKERS
        const ARM_Interface* shortest = nullptr;
#endif
        for (std::size_t i = 0; i < cpu_cores.size(); ++i) {
            auto& cpu_core = cpu_cores[i];
            auto& timer = cpu_core->GetTimer();
            if (timer.AdvanceFast()) {
                running_core = cpu_core.get();
                kernel->SetRunningCPU(running_core);
                timer.FireDueEvents();
            }
            if (run_ahead.IsBoundaryPending()) {
                return status;
            }
            auto& tm = kernel->GetThreadManager(cpu_core->GetID());
            if (tm.GetCurrentThread() != nullptr || tm.HaveReadyThreads()) {
                running_core = cpu_core.get();
                kernel->SetRunningCPU(running_core);
                cpu_core->PrepareReschedule();
                tm.Reschedule();
            }
            round_threads[i] = tm.GetCurrentThread();
            anything_to_run |= (round_threads[i] != nullptr);
            const s64 core_max = timer.GetMaxSliceLength();
#ifdef CITRA_ENABLE_TRACE_MARKERS
            if (core_max < max_slice) {
                shortest = cpu_core.get();
            }
#endif
            max_slice = std::min(max_slice, core_max);
        }
        if (run_ahead.IsBoundaryPending()) {
            return status;
        }
#ifdef CITRA_ENABLE_TRACE_MARKERS
        tally.rounds++;
        if (max_slice < SliceTally::SHORT && shortest != nullptr) {
            tally.short_rounds++;
            tally.short_ticks += static_cast<u64>(max_slice);
            tally.short_by_core[shortest->GetID() & 3]++;
            const std::string* const next = shortest->GetTimer().GetNextEventName();
            tally.short_by_event[next ? *next : std::string{"nothing"}]++;
            const s64 when = shortest->GetTimer().GetNextEventTime();
            if (when == tally.last_short_event) {
                tally.short_same_event++;
            }
            tally.last_short_event = when;
        } else {
            shortest = nullptr;
        }
#endif
        // Where the game's code runs natively, a slice costs a hand-over between two processors
        // to begin and end: one that another core's next event would cut very short is given
        // its least length instead. The core whose event it is still stops there (its own slice
        // ends with what is next on its timer) and catches up alone afterwards; what its event
        // does for another core's threads reaches them that much later, at the most.
        if (max_slice < least_round_ticks && !jit_for_a_test) {
            max_slice = least_round_ticks;
        }
        // With commands still on their way through the thread that decodes them and no core
        // with anything to run, the next thing to happen is the interrupt that says they are
        // done. Emulated time is not to run on to whatever comes after it.
        if (!anything_to_run && gpu && gpu->HasPendingWork() && !gpu->CompletesEarly()) {
            gpu->WaitIdle(VideoCore::GPU::WaitReason::NothingToRun);
            return status;
        }

        // Run busy cores first so an early SVC/yield on a busy core shrinks max_slice before idle
        // cores advance, preventing idle cores from jumping ahead of busy cores and triggering
        // needless catch-up iterations (and ensuring threads woken on idle cores wake promptly).
        for (std::size_t i = 0; i < cpu_cores.size(); ++i) {
            Kernel::Thread* thread = round_threads[i];
            if (thread == nullptr) {
                continue;
            }
            auto& cpu_core = cpu_cores[i];
            cpu_core->GetTimer().SetNextSlice(max_slice);
            const u64 start_ticks = cpu_core->GetTimer().GetTicks();
            LOG_TRACE(Core_ARM11, "Core {} running for {} ticks", cpu_core->GetID(),
                      cpu_core->GetTimer().GetDowncount());
            running_core = cpu_core.get();
            kernel->SetRunningCPU(running_core);
            // The thread may be gone once it has run
            const u32 thread_id = thread->GetThreadId();
            const u32 thread_priority = thread->GetPriority();
#ifdef CITRA_ENABLE_TRACE_MARKERS
            const s64 given = max_slice;
#endif
            // In the rare case the break flag is set (due to exception thrown)
            // there is probably no need to adjust the timer accordingly.
            ExecuteCore(*cpu_core, thread, tight_loop);
            max_slice = static_cast<s64>(cpu_core->GetTimer().GetTicks() - start_ticks);
#ifdef CITRA_ENABLE_TRACE_MARKERS
            if (cpu_core.get() == shortest) {
                if (max_slice >= given) {
                    tally.short_ran_all++;
                } else {
                    tally.short_ran_less++;
                    tally.short_ran_less_ticks += static_cast<u64>(max_slice);
                }
            }
#endif
            Common::Hitches::NoteGuestSlice(static_cast<u32>(cpu_core->GetID()), false, thread_id,
                                            thread_priority, max_slice);
            if (status != ResultStatus::Success) {
                return status;
            }
            Reschedule();
        }

        // Advance idle cores by the resulting max_slice. Idle() only advances downcount and cannot
        // wake threads, so SetRunningCPU / PrepareReschedule / Reschedule are not needed here.
        for (std::size_t i = 0; i < cpu_cores.size(); ++i) {
            if (round_threads[i] != nullptr) {
                continue;
            }
            auto& cpu_core = cpu_cores[i];
            auto& timer = cpu_core->GetTimer();
            timer.SetNextSlice(max_slice);
            const u64 start_ticks = timer.GetTicks();
            LOG_TRACE(Core_ARM11, "Core {} idling", cpu_core->GetID());
            timer.Idle();
            const s64 idled = static_cast<s64>(timer.GetTicks() - start_ticks);
#ifdef CITRA_ENABLE_TRACE_MARKERS
            if (cpu_core.get() == shortest) {
                tally.short_idle++;
            }
#endif
            Common::Hitches::NoteGuestSlice(static_cast<u32>(cpu_core->GetID()), true, 0, 0, idled);
        }
    }

    return status;
}

void System::ProcessPendingWork() {
    // Processes work that needs to run on the emulation thread. This function is called from
    // two places, the RunLoop slice and during the frame limiter wait period.
    // To wake up the frame limiter so that it processes more work, other threads must call
    // NotifyPendingWork.

#ifdef ENABLE_GDBSTUB
    if (GDBStub::IsServerEnabled()) {
        GDBStub::HandlePackets(*this);
    }
#endif

#ifdef ENABLE_SCRIPTING
    if (rpc_server) {
        rpc_server->ProcessCoreRequests();
    }
#endif
}

void System::ProcessPendingWorkUntil(std::chrono::steady_clock::time_point deadline) {
    do {
        ProcessPendingWork();
    } while (pending_work_event.WaitUntil(deadline));
}

void System::NotifyPendingWork() {
    pending_work_event.Set();
}

bool System::SendSignal(System::Signal signal, u32 param) {
    std::scoped_lock lock{signal_mutex};
    if (current_signal != signal && current_signal != Signal::None) {
        LOG_ERROR(Core, "Unable to {} as {} is ongoing", signal, current_signal);
        return false;
    }
    current_signal = signal;
    signal_param = param;
    has_pending_signal.store(true, std::memory_order_release);
    return true;
}

System::ResultStatus System::SingleStep() {
    return RunLoop(false);
}

System::ResultStatus System::Load(Frontend::EmuWindow& emu_window, const std::string& filepath,
                                  Frontend::EmuWindow* secondary_window) {
    Settings::ResetTemporaryFrameLimit();
    FileUtil::SetCurrentRomPath(filepath);
    if (early_app_loader) {
        app_loader = std::move(early_app_loader);
    } else {
        app_loader = Loader::GetLoader(filepath);
    }
    if (!app_loader) {
        LOG_CRITICAL(Core, "Failed to obtain loader for {}", filepath);
        return ResultStatus::ErrorGetLoader;
    }

    u64_le program_id = 0;
    app_loader->ReadProgramId(program_id);
    if (restore_plugin_context.has_value() && restore_plugin_context->is_enabled &&
        restore_plugin_context->use_user_load_parameters) {
        if (restore_plugin_context->user_load_parameters.low_title_Id ==
                static_cast<u32_le>(program_id) &&
            restore_plugin_context->user_load_parameters.plugin_memory_strategy ==
                Service::PLGLDR::PLG_LDR::PluginMemoryStrategy::PLG_STRATEGY_MODE3) {
            app_loader->SetKernelMemoryModeOverride(Kernel::MemoryMode::Dev2);
        }
    }

    Kernel::MemoryMode app_mem_mode;
    Kernel::MemoryMode system_mem_mode;
    bool used_default_mem_mode = false;
    Kernel::New3dsHwCapabilities app_n3ds_hw_capabilities;

    if (m_mem_mode) {
        // Use memory mode set by the FIRM launch parameters
        system_mem_mode = static_cast<Kernel::MemoryMode>(m_mem_mode.value());
        m_mem_mode = {};
    } else {
        // Use default memory mode based on the n3ds setting
        system_mem_mode = Settings::values.is_new_3ds.GetValue() ? Kernel::MemoryMode::NewProd
                                                                 : Kernel::MemoryMode::Prod;
        used_default_mem_mode = true;
    }

    {
        auto memory_mode = app_loader->LoadKernelMemoryMode();
        if (memory_mode.second != Loader::ResultStatus::Success) {
            LOG_CRITICAL(Core, "Failed to determine system mode (Error {})!",
                         static_cast<int>(memory_mode.second));

            switch (memory_mode.second) {
            case Loader::ResultStatus::ErrorEncrypted:
                return ResultStatus::ErrorLoader_ErrorEncrypted;
            case Loader::ResultStatus::ErrorInvalidFormat:
                return ResultStatus::ErrorLoader_ErrorInvalidFormat;
            case Loader::ResultStatus::ErrorGbaTitle:
                return ResultStatus::ErrorLoader_ErrorGbaTitle;
            case Loader::ResultStatus::ErrorArtic:
                return ResultStatus::ErrorArticDisconnected;
            default:
                return ResultStatus::ErrorSystemMode;
            }
        }

        ASSERT(memory_mode.first);
        app_mem_mode = memory_mode.first.value();
    }

    auto n3ds_hw_caps = app_loader->LoadNew3dsHwCapabilities();
    ASSERT(n3ds_hw_caps.first);
    app_n3ds_hw_capabilities = n3ds_hw_caps.first.value();

    if (!Settings::values.is_new_3ds.GetValue() && app_loader->IsN3DSExclusive()) {
        return ResultStatus::ErrorN3DSApplication;
    }

    // If the default mem mode has been used, we do not come from a FIRM launch. On real HW
    // however, the home menu is in charge or setting the proper memory mode when launching
    // applications by doing a FIRM launch. Since we launch the application without going
    // through the home menu, we need to emulate the FIRM launch having happened and set the
    // proper memory mode.
    if (used_default_mem_mode) {

        // If we are on the Old 3DS prod mode and the application memory mode does not match, we
        // need to adjust it. We do not need adjustment if we are on the New 3DS prod mode, as that
        // one overrides all the Old 3DS memory modes.
        if (system_mem_mode == Kernel::MemoryMode::Prod && app_mem_mode != system_mem_mode) {
            system_mem_mode = app_mem_mode;
        }

        // If we are on the New 3DS prod mode, and the application needs the New 3DS extended
        // memory mode (only CTRAging is known to do this), adjust the memory mode.
        else if (system_mem_mode == Kernel::MemoryMode::NewProd &&
                 app_n3ds_hw_capabilities.memory_mode == Kernel::New3dsMemoryMode::NewDev1) {
            system_mem_mode = Kernel::MemoryMode::NewDev1;
        }
    }

    u32 num_cores = 2;
    if (Settings::values.is_new_3ds) {
        num_cores = 4;
    }
    ResultStatus init_result{Init(emu_window, secondary_window, system_mem_mode, num_cores)};
    if (init_result != ResultStatus::Success) {
        LOG_CRITICAL(Core, "Failed to initialize system (Error {})!",
                     static_cast<u32>(init_result));
        System::Shutdown();
        return init_result;
    }

    kernel->UpdateCPUAndMemoryState(program_id, app_mem_mode, app_n3ds_hw_capabilities);

    // Restore any parameters that should be carried through a reset.
    if (auto apt = Service::APT::GetModule(*this)) {
        if (restore_deliver_arg.has_value()) {
            apt->GetAppletManager()->SetDeliverArg(restore_deliver_arg);
            restore_deliver_arg.reset();
        }
        if (restore_sys_menu_arg.has_value()) {
            apt->GetAppletManager()->SetSysMenuArg(restore_sys_menu_arg.value());
            restore_sys_menu_arg.reset();
        }
        apt->SetWirelessRebootInfoBuffer(restore_wireless_reboot_info);
    }

    if (restore_plugin_context.has_value()) {
        if (auto plg_ldr = Service::PLGLDR::GetService(*this)) {
            plg_ldr->SetPluginLoaderContext(restore_plugin_context.value());
        }
        restore_plugin_context.reset();
    }

    if (restore_ipc_recorder) {
        kernel->RestoreIPCRecorder(std::move(restore_ipc_recorder));
    }

    LoadAMTitles();

    std::shared_ptr<Kernel::Process> process;
    const Loader::ResultStatus load_result{app_loader->Load(process)};
    if (Loader::ResultStatus::Success != load_result) {
        LOG_CRITICAL(Core, "Failed to load ROM (Error {})!", load_result);
        System::Shutdown();

        switch (load_result) {
        case Loader::ResultStatus::ErrorEncrypted:
            return ResultStatus::ErrorLoader_ErrorEncrypted;
        case Loader::ResultStatus::ErrorInvalidFormat:
            return ResultStatus::ErrorLoader_ErrorInvalidFormat;
        case Loader::ResultStatus::ErrorGbaTitle:
            return ResultStatus::ErrorLoader_ErrorGbaTitle;
        case Loader::ResultStatus::ErrorPatches:
            return ResultStatus::ErrorLoader_ErrorPatches;
        case Loader::ResultStatus::ErrorPatchesInvalidTitle:
            return ResultStatus::ErrorLoader_ErrorPatchesInvalidTitle;
        case Loader::ResultStatus::ErrorArtic:
            return ResultStatus::ErrorArticDisconnected;
        default:
            return ResultStatus::ErrorLoader;
        }
    }
    kernel->SetCurrentProcess(process);
#if CITRA_ARCH(arm64)
    if (ahead_translation) {
        ahead_translation->Begin(*process);
    }
#endif
    title_id = 0;
    if (app_loader->ReadProgramId(title_id) != Loader::ResultStatus::Success) {
        LOG_ERROR(Core, "Failed to find title id for ROM (Error {})",
                  static_cast<u32>(load_result));
    }

    cheat_engine.LoadCheatFile(title_id);
    cheat_engine.Connect(process->process_id);
    followed_title_id = title_id;

    perf_stats = std::make_unique<PerfStats>(title_id);

    if (Settings::values.dump_textures) {
        custom_tex_manager->PrepareDumping(title_id);
    }
    if (!custom_textures_left_to_frontend) {
        FindCustomTextures();
    }

    status = ResultStatus::Success;
    m_emu_window = &emu_window;
    m_secondary_window = secondary_window;
    m_filepath = filepath;

    // Reset counters and set time origin to current frame
    [[maybe_unused]] const PerfStats::Results result = GetAndResetPerfStats();
    perf_stats->BeginSystemFrame();
    return status;
}

void System::FollowTitle(const Kernel::Process& process) {
    if (!process.codeset) {
        return;
    }
    const u64 program_id = process.codeset->program_id;
    const u32 category = static_cast<u32>(program_id >> 32);
    const bool application = category == 0x00040000 || category == 0x00040002;
    if ((!application && program_id != title_id) || program_id == followed_title_id) {
        return;
    }
    followed_title_id = program_id;
    LOG_INFO(Core, "Cheats and custom textures of {:016X} in use", program_id);
    cheat_engine.Follow(program_id, process.process_id);
    if (Settings::values.custom_textures || Settings::values.dump_textures) {
        auto& gpu_ = GPU();
        [[maybe_unused]] const auto idle = gpu_.WaitIdle();
        if (Settings::values.dump_textures) {
            custom_tex_manager->PrepareDumping(program_id);
        }
        if (Settings::values.custom_textures) {
            custom_tex_manager->FindCustomTextures(program_id);
        }
    }
}

void System::FindCustomTextures() {
    if (Settings::values.custom_textures) {
        custom_tex_manager->FindCustomTextures();
    }
}

void System::PrepareReschedule() {
    running_core->PrepareReschedule();
    curr_core_reschedule_pending = true;
}

PerfStats::Results System::GetAndResetPerfStats() {
    if (!perf_stats || !timing) {
        return PerfStats::Results{};
    }
    const auto presented_us = perf_stats->LastPresentedSystemTimeUs();
    const auto system_us = presented_us.count() > 0 ? presented_us : timing->GetGlobalTimeUs();
    auto results = perf_stats->GetAndResetStats(system_us);
    results.run_ahead_depth = run_ahead.ActiveDepth();
    return results;
}

PerfStats::Results System::GetLastPerfStats() {
    if (!perf_stats) {
        return PerfStats::Results{};
    }
    auto results = perf_stats->GetLastStats();
    results.run_ahead_depth = run_ahead.ActiveDepth();
    return results;
}

double System::GetStableFrameTimeScale() {
    // From the speed over the last second or so rather than the length of the last two frames,
    // which swings with every frame a game does more of its work in.
    //
    // Producing sound more often takes it from the game faster than the game means to give
    // it. A game that runs a little slow copes with that; one that stood still for a moment
    // must not have its sound drained to make up for it. So the scale has a ceiling, below
    // which sound slows down with the game after all, and it only rises gradually: by the
    // time it could have risen far, the pause that made the speed look low is forgotten.
    constexpr double HIGHEST = 1.6;
    constexpr double RISE_PER_SECOND = 0.5;
    constexpr double LONGEST_STEP = 0.02;

    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::min(
        std::chrono::duration<double>(now - audio_time_scale_updated).count(), LONGEST_STEP);
    audio_time_scale_updated = now;

    const double emu_speed = frame_limiter.GetEmulationSpeed();
    if (dsp_core && dsp_core->IsRunAheadAudioActive() && Settings::GetFrameLimit() == 100.0 &&
        emu_speed >= 0.95 && emu_speed <= 1.05) {
        // Keep the emulated DSP clock locked 1:1 to the ARM11/GPU VBlank crystal during
        // display-rate-locked Run-Ahead (e.g. 120.2 Hz -> 100.45% speed). Slowing DSP ticks down
        // to 100.0% while MixFrameAhead is disabled causes gameplay VBlanks to drift progressively
        // ahead of music (~270 ms/min in rhythm games).
        audio_time_scale.store(1.0, std::memory_order_relaxed);
        return 1.0;
    }

    const double wanted = std::clamp(1.0 / emu_speed, 0.1, HIGHEST);
    double scale = audio_time_scale.load(std::memory_order_relaxed);
    scale = wanted > scale ? std::min(wanted, scale + RISE_PER_SECOND * elapsed) : wanted;
    audio_time_scale.store(scale, std::memory_order_relaxed);
    return scale;
}

double System::GetAudioProductionSpeed() const {
    const double speed = frame_limiter.GetEmulationSpeed();
    return IsAudioRealtime() ? speed * audio_time_scale.load(std::memory_order_relaxed) : speed;
}

bool System::IsAudioRealtime() const {
    return Settings::values.enable_realtime_audio.GetValue() ||
           (Common::TraceMarkers::Experiments() & Common::TraceMarkers::RealtimeAudio) != 0;
}

void System::Reschedule() {
    if (!curr_core_reschedule_pending) {
        return;
    }

    curr_core_reschedule_pending = false;
    kernel->GetThreadManager(running_core->GetID()).Reschedule();
}

void System::LoadAMTitles() {
    auto am = Service::AM::GetModule(*this);
    if (!am) {
        return;
    }
    bool bundle_registered = false;
    if (!GetCartridge().empty()) {
        auto tar = FileUtil::TarArchive::OpenTarArchive(GetCartridge());
        if (tar) {
            tar.reset();
            am->GetBundleCIAHandler()->RegisterBundle(GetCartridge());
            bundle_registered = true;
        }
    }
    if (!bundle_registered) {
        app_loader->LoadBundle();
    }
    am->ScanForAllTitles();
}

System::ResultStatus System::Init(Frontend::EmuWindow& emu_window,
                                  Frontend::EmuWindow* secondary_window,
                                  Kernel::MemoryMode memory_mode, u32 num_cores) {
    const bool reusing_hw = memory && timing && gpu && dsp_core && custom_tex_manager;
    // Notification for system initialization (only when GPU/surface recreation will happen).
    if (!reusing_hw && on_init_callback) {
        on_init_callback(true);
    }
    SCOPE_EXIT({
        if (!reusing_hw && on_init_callback) {
            on_init_callback(false);
        }
    });

    LOG_DEBUG(HW_Memory, "initialized OK");

    if (reusing_hw) {
        timing->Reset(num_cores, Settings::values.cpu_clock_percentage.GetValue(),
                      movie.GetOverrideBaseTicks());
    } else {
        memory = std::make_unique<Memory::MemorySystem>(*this);
        timing = std::make_unique<Timing>(num_cores, Settings::values.cpu_clock_percentage.GetValue(),
                                          movie.GetOverrideBaseTicks());
    }

    kernel = std::make_unique<Kernel::KernelSystem>(
        *memory, *timing, [this] { PrepareReschedule(); }, memory_mode, num_cores,
        movie.GetOverrideInitTime());

    exclusive_monitor = MakeExclusiveMonitor(*memory, num_cores);
    cpu_cores.reserve(num_cores);
    if (Settings::values.use_cpu_jit) {
#if CITRA_ARCH(x86_64) || CITRA_ARCH(arm64)
#if CITRA_ARCH(arm64)
        // The code the recompiler produces is kept per title, across loads of a save state and
        // for later sessions. Only the arm64 recompiler can make use of it.
        u64 program_id = 0;
        if (app_loader) {
            app_loader->ReadProgramId(program_id);
        }
        const bool keep_code = program_id != 0 && !(Common::TraceMarkers::Experiments() &
                                                    Common::TraceMarkers::NoJitCodeCache);
        if (!keep_code) {
            jit_code_cache.reset();
        } else if (!jit_code_cache || jit_code_cache->GetProgramId() != program_id) {
            jit_code_cache.reset();
            jit_code_cache = std::make_unique<JitCodeCache>(program_id, memory->UsesHostMmu());
        }
        const bool translate_ahead =
            keep_code && memory->UsesHostMmu() &&
            (Common::TraceMarkers::Experiments4() & Common::TraceMarkers::NoAheadTranslation) == 0;
        if (!translate_ahead) {
            ahead_translation.reset();
        } else if (!ahead_translation || ahead_translation->GetProgramId() != program_id) {
            ahead_translation.reset();
            ahead_translation = std::make_shared<AheadTranslation>(program_id);
        }
#endif
#ifdef CITRA_NCE
        // Where the host's processor runs the game's code itself: the JIT only for what it
        // cannot run as the console would
        nce_session = NCE::Session::Start(*memory, num_cores);
        sync_slack_ticks = nce_session ? NCE::Tunable("sync_ticks", NATIVE_SYNC_SLACK_TICKS)
                                       : JIT_SYNC_SLACK_TICKS;
        least_round_ticks = nce_session ? NCE::Tunable("round_ticks", NATIVE_LEAST_ROUND_TICKS) : 0;
        nce_naps = nce_session && NCE::Tunable("nap", 0) != 0;
        if (nce_session) {
            for (u32 i = 0; i < num_cores; ++i) {
                cpu_cores.push_back(std::make_shared<ARM_Native>(
                    *this, *memory, i, timing->GetTimer(i), *exclusive_monitor, *nce_session));
            }
        } else
#endif
        {
            for (u32 i = 0; i < num_cores; ++i) {
                cpu_cores.push_back(std::make_shared<ARM_Dynarmic>(
                    *this, *memory, i, timing->GetTimer(i), *exclusive_monitor));
            }
        }
#else
        for (u32 i = 0; i < num_cores; ++i) {
            cpu_cores.push_back(
                std::make_shared<ARM_DynCom>(*this, *memory, USER32MODE, i, timing->GetTimer(i)));
        }
        LOG_WARNING(Core, "CPU JIT requested, but Dynarmic not available");
#endif
#ifdef HAVE_FASTINTERP
    } else if (Settings::values.use_fastinterp) {
        for (u32 i = 0; i < num_cores; ++i) {
            cpu_cores.push_back(std::make_shared<FastInterp::ARM_FastInterp>(*this, *memory, i,
                                                                             timing->GetTimer(i)));
        }
#endif
    } else {
        for (u32 i = 0; i < num_cores; ++i) {
            cpu_cores.push_back(
                std::make_shared<ARM_DynCom>(*this, *memory, USER32MODE, i, timing->GetTimer(i)));
        }
    }
    running_core = cpu_cores[0].get();
    // The runner has the emulated memory by now, if it is there; the host GPU, made below, must
    // not find a descriptor of it open in this process (Common::SharedBacking)
    memory->CloseHostPoolDescriptor();

    kernel->SetCPUs(cpu_cores);
    kernel->SetRunningCPU(cpu_cores[0].get());

    const auto audio_emulation = Settings::values.audio_emulation.GetValue();
    if (reusing_hw) {
        static_cast<AudioCore::DspHle*>(dsp_core.get())->RebindTiming();
    } else if (audio_emulation == Settings::AudioEmulation::HLE) {
        dsp_core = std::make_unique<AudioCore::DspHle>(*this);
    } else {
        const bool multithread = audio_emulation == Settings::AudioEmulation::LLEMultithreaded;
        dsp_core = std::make_unique<AudioCore::DspLle>(*this, multithread);
    }

    dsp_core->SetSink(Settings::values.output_type.GetValue(),
                      Settings::values.output_device.GetValue());
    dsp_core->EnableStretching(Settings::values.enable_audio_stretching.GetValue());

    const bool loading_state = save_state_status == SaveStateStatus::LOADING;
    service_manager = std::make_unique<Service::SM::ServiceManager>(*this);
    archive_manager = std::make_unique<Service::FS::ArchiveManager>(*this, !loading_state);

    u64 loading_title_id = 0;
    app_loader->ReadProgramId(loading_title_id);
    HW::AES::InitKeys();
    // On save-state loads, ServiceManager, ArchiveManager, and Kernel named_ports are immediately
    // replaced by deserialization; skip constructing 35+ throwaway HLE services and ports here.
    if (!loading_state) {
        Service::Init(*this, loading_title_id, lle_modules, !app_loader->DoingInitialSetup());
    }
#ifdef ENABLE_GDBSTUB
    GDBStub::DeferStart();
#endif

    if (!registered_image_interface) {
        registered_image_interface = std::make_shared<Frontend::ImageInterface>();
    }

    auto gsp = service_manager->GetService<Service::GSP::GSP_GPU>("gsp::Gpu");
    if (reusing_hw) {
        gpu->RebindTiming();
    } else {
        custom_tex_manager = std::make_unique<VideoCore::CustomTexManager>(*this);
        gpu = std::make_unique<VideoCore::GPU>(*this, emu_window, secondary_window);
    }
    if (gsp) {
        gpu->SetInterruptHandler([gsp](Service::GSP::InterruptId interrupt_id, u64 wait_delay_ns) {
            gsp->SignalInterrupt(interrupt_id, wait_delay_ns);
        });
    }

    auto plg_ldr = Service::PLGLDR::GetService(*this);
    if (plg_ldr) {
        plg_ldr->SetEnabled(Settings::values.plugin_loader_enabled.GetValue());
        plg_ldr->SetAllowGameChangeState(Settings::values.allow_plugin_loader.GetValue());
    }

    SetInfoLEDColor({});

    LOG_DEBUG(Core, "Initialized OK");

    is_powered_on = true;

#ifdef ENABLE_SCRIPTING
    // Started last and stopped first in Shutdown, so requests never see a partially built system
    if (Settings::values.enable_rpc_server.GetValue()) {
        rpc_server = std::make_unique<RPC::Server>(*this);
    }
#endif

    return ResultStatus::Success;
}

VideoCore::GPU& System::GPU() {
    return *gpu;
}

Service::SM::ServiceManager& System::ServiceManager() {
    return *service_manager;
}

const Service::SM::ServiceManager& System::ServiceManager() const {
    return *service_manager;
}

Service::FS::ArchiveManager& System::ArchiveManager() {
    return *archive_manager;
}

const Service::FS::ArchiveManager& System::ArchiveManager() const {
    return *archive_manager;
}

Kernel::KernelSystem& System::Kernel() {
    return *kernel;
}

const Kernel::KernelSystem& System::Kernel() const {
    return *kernel;
}

bool System::KernelRunning() {
    return kernel != nullptr;
}

Timing& System::CoreTiming() {
    return *timing;
}

const Timing& System::CoreTiming() const {
    return *timing;
}

Memory::MemorySystem& System::Memory() {
    return *memory;
}

const Memory::MemorySystem& System::Memory() const {
    return *memory;
}

Cheats::CheatEngine& System::CheatEngine() {
    return cheat_engine;
}

const Cheats::CheatEngine& System::CheatEngine() const {
    return cheat_engine;
}

void System::RegisterVideoDumper(std::shared_ptr<VideoDumper::Backend> dumper) {
    video_dumper = std::move(dumper);
}

VideoCore::CustomTexManager& System::CustomTexManager() {
    return *custom_tex_manager;
}

const VideoCore::CustomTexManager& System::CustomTexManager() const {
    return *custom_tex_manager;
}

Core::Movie& System::Movie() {
    return movie;
}

const Core::Movie& System::Movie() const {
    return movie;
}

void System::RegisterMiiSelector(std::shared_ptr<Frontend::MiiSelector> mii_selector) {
    registered_mii_selector = std::move(mii_selector);
}

void System::RegisterSoftwareKeyboard(std::shared_ptr<Frontend::SoftwareKeyboard> swkbd) {
    registered_swkbd = std::move(swkbd);
}

void System::RegisterImageInterface(std::shared_ptr<Frontend::ImageInterface> image_interface) {
    registered_image_interface = std::move(image_interface);
}

void System::Shutdown(bool is_deserializing) {
    run_ahead.Reset();

#ifdef ENABLE_SCRIPTING
    // Stop the RPC server before anything its requests may touch is torn down
    rpc_server.reset();
#endif

    // Shutdown emulation session
    is_powered_on = false;

    // On save-state loads, keep host hardware objects alive (Vulkan device/swapchains/shader
    // caches, Cubeb audio sink, 274 MiB SharedBacking, Timing, CustomTexManager) so loading a
    // state doesn't pay ~1.5s+ of teardown, Cubeb reopen, and shader/pipeline cache rebuilds.
    const bool reuse_hw =
        is_deserializing && memory && timing && gpu && custom_tex_manager &&
        !Core::NCE::NativeExecutionWanted() &&
        Settings::values.audio_emulation.GetValue() == Settings::AudioEmulation::HLE &&
        dynamic_cast<AudioCore::DspHle*>(dsp_core.get()) != nullptr;

    if (reuse_hw) {
        gpu->ClearAll(false);
        gpu->PrepareForStateLoad();
        static_cast<AudioCore::DspHle*>(dsp_core.get())->PrepareForStateLoad();
    } else {
        gpu.reset();
        custom_tex_manager.reset();
    }
    if (!is_deserializing) {
        lle_modules.clear();
#ifdef ENABLE_GDBSTUB
        GDBStub::Shutdown();
#endif
        perf_stats.reset();
        app_loader.reset();
    }
    archive_manager.reset();
    service_manager.reset();
    if (!reuse_hw) {
        dsp_core.reset();
    }
    kernel.reset();
    cpu_cores.clear();
    nce_session.reset();
    if (jit_code_cache) {
        if (is_deserializing) {
            // Kept for the cores that are about to be made again
            jit_code_cache->Flush();
        } else {
            jit_code_cache.reset();
        }
    }
#if CITRA_ARCH(arm64)
    if (ahead_translation) {
        // Likewise
        if (is_deserializing) {
            ahead_translation->Flush();
        } else {
            ahead_translation.reset();
        }
    }
#endif
    exclusive_monitor.reset();
    if (!reuse_hw) {
        timing.reset();
    }

    if (video_dumper && video_dumper->IsDumping()) {
        video_dumper->StopDumping();
    }

    if (auto room_member = Network::GetRoomMember().lock()) {
        Network::GameInfo game_info{};
        room_member->SendGameInfo(game_info);
    }

    if (reuse_hw) {
        memory->ResetForStateLoad();
    } else {
        memory.reset();
    }

    SetInfoLEDColor({});

    LOG_DEBUG(Core, "Shutdown OK");
}

void System::Reset() {
    // This is NOT a proper reset, but a temporary workaround by shutting down the system and
    // reloading.
    // TODO: Properly implement the reset

    // Save the APT deliver arg and plugin loader context across resets.
    // This is needed as we don't currently support proper app jumping.
    if (auto apt = Service::APT::GetModule(*this)) {
        restore_deliver_arg = apt->GetAppletManager()->ReceiveDeliverArg();
        restore_sys_menu_arg = apt->GetAppletManager()->GetSysMenuArg();
        restore_wireless_reboot_info = apt->GetWirelessRebootInfoBuffer();
    }
    if (auto plg_ldr = Service::PLGLDR::GetService(*this)) {
        restore_plugin_context = plg_ldr->GetPluginLoaderContext();
    }

    restore_ipc_recorder = std::move(kernel->BackupIPCRecorder());

    Shutdown();

    if (!m_chainloadpath.empty()) {
        m_filepath = m_chainloadpath;
        m_chainloadpath.clear();
    }

    // Reload the system with the same setting
    [[maybe_unused]] const System::ResultStatus result =
        Load(*m_emu_window, m_filepath, m_secondary_window);
}

void System::ApplySettings() {
#ifdef ENABLE_GDBSTUB
    if (override_gdb_port != -1) {
        GDBStub::SetServerPort(override_gdb_port);
        GDBStub::ToggleServer(true);
    } else {
        GDBStub::SetServerPort(Settings::values.gdbstub_port.GetValue());
        GDBStub::ToggleServer(Settings::values.use_gdbstub.GetValue());
    }
#endif

    if (gpu) {
#ifndef ANDROID
        gpu->Renderer().UpdateCurrentFramebufferLayout();
#endif
        auto& settings = gpu->Renderer().Settings();
        settings.bg_color_update_requested = true;
        settings.shader_update_requested = true;
    }

    if (IsPoweredOn()) {
        CoreTiming().UpdateClockSpeed(Settings::values.cpu_clock_percentage.GetValue());
        dsp_core->SetSink(Settings::values.output_type.GetValue(),
                          Settings::values.output_device.GetValue());
        dsp_core->EnableStretching(Settings::values.enable_audio_stretching.GetValue());

        auto hid = Service::HID::GetModule(*this);
        if (hid) {
            hid->ReloadInputDevices();
        }

        auto apt = Service::APT::GetModule(*this);
        if (apt) {
            apt->GetAppletManager()->ReloadInputDevices();
        }

        auto ir_user = service_manager->GetService<Service::IR::IR_USER>("ir:USER");
        if (ir_user)
            ir_user->ReloadInputDevices();
        auto ir_rst = service_manager->GetService<Service::IR::IR_RST>("ir:rst");
        if (ir_rst)
            ir_rst->ReloadInputDevices();

        auto cam = Service::CAM::GetModule(*this);
        if (cam) {
            cam->ReloadCameraDevices();
        }

        Service::MIC::ReloadMic(*this);
    }

    auto plg_ldr = Service::PLGLDR::GetService(*this);
    if (plg_ldr) {
        plg_ldr->SetEnabled(Settings::values.plugin_loader_enabled.GetValue());
        plg_ldr->SetAllowGameChangeState(Settings::values.allow_plugin_loader.GetValue());
    }
}

void System::RegisterAppLoaderEarly(std::unique_ptr<Loader::AppLoader>& loader) {
    early_app_loader = std::move(loader);
}

void System::InsertCartridge(const std::string& path) {
    FileSys::NCCHContainer cartridge_container(path);
    if (cartridge_container.LoadHeader() == Loader::ResultStatus::Success &&
        cartridge_container.IsNCSD()) {
        inserted_cartridge = path;
    }
}

void System::EjectCartridge() {
    inserted_cartridge.clear();
}

bool System::IsInitialSetup() {
    return app_loader && app_loader->DoingInitialSetup();
}

void System::DebugUnscheduleAllThreadsFromFrontend(bool unschedule) {
    if (!is_powered_on)
        return;

    for (auto proc : kernel->GetProcessList()) {
        if (unschedule) {
            proc->SetUnscheduleMode(Kernel::UnscheduleMode::FRONTEND);
        } else {
            proc->ClearUnscheduleMode(Kernel::UnscheduleMode::FRONTEND);
        }
    }
}

template <class Archive>
void System::serialize(Archive& ar, const unsigned int file_version) {

    if (Archive::is_loading::value) {
        save_state_status = SaveStateStatus::LOADING;
    } else {
        save_state_status = SaveStateStatus::SAVING;
    }

    u32 num_cores;
    if (Archive::is_saving::value) {
        num_cores = this->GetNumCores();
    }
    ar & num_cores;

    ar & lle_modules;
    Kernel::MemoryMode mem_mode{};
    if (!Archive::is_loading::value) {
        mem_mode = kernel->GetMemoryMode();
    }
    ar & mem_mode;

    using SteadyClock = std::chrono::steady_clock;
    const auto t_start = SteadyClock::now();
    SteadyClock::time_point t_shutdown = t_start;
    SteadyClock::time_point t_init = t_start;

    bool reused_hw = false;
    if (Archive::is_loading::value) {
        // When loading, we want to make sure any lingering state gets cleared out before we begin.
        // Shutdown, but persist host hardware objects (Vulkan, Cubeb, SharedBacking) when safe...
        Shutdown(true);
        t_shutdown = SteadyClock::now();
        reused_hw = memory != nullptr && gpu != nullptr;

        [[maybe_unused]] const System::ResultStatus result =
            Init(*m_emu_window, m_secondary_window, mem_mode, num_cores);
        t_init = SteadyClock::now();
    }

    // Flush on save, don't flush on load (reused GPU was already cleared cleanly in Shutdown(true))
    const bool should_flush = !Archive::is_loading::value;
    if (should_flush || !reused_hw) {
        gpu->ClearAll(should_flush);
    }
    if (Archive::is_saving::value) {
        // Before anything that would have to record it is written
        gpu->FinishHeldTransfer();
    }
    ar&* timing.get();
    for (u32 i = 0; i < num_cores; i++) {
        ar&* cpu_cores[i].get();
    }
    const auto t_cores = SteadyClock::now();
    ar&* service_manager.get();
    ar&* archive_manager.get();

    // NOTE: DSP doesn't like being destroyed and recreated. So instead we do an inline
    // serialization; this means that the DSP Settings need to match for loading to work.
    auto dsp_hle = dynamic_cast<AudioCore::DspHle*>(dsp_core.get());
    SCOPE_EXIT({
        if (Archive::is_loading::value && dsp_hle && reused_hw) {
            dsp_hle->FinishStateLoad();
        }
    });
    if (dsp_hle) {
        ar&* dsp_hle;
    } else {
        throw std::runtime_error("LLE audio not supported for save states");
    }
    const auto t_services = SteadyClock::now();

    ar&* memory.get();
    if (Archive::is_loading::value && dsp_hle && reused_hw) {
        dsp_hle->FinishStateLoad();
    }
    const auto t_memory = SteadyClock::now();
    ar&* kernel.get();
    ar&* gpu.get();
    ar & movie;
    const auto t_kernel_gpu = SteadyClock::now();

    // This needs to be set from somewhere - might as well be here!
    if (Archive::is_loading::value) {
        // The game's code as this boot made it (with the mod chosen now), not as the boot that
        // saved the state did
        Loader::BootCode::Restore(*this);

        u32 cheats_pid;
        ar & cheats_pid;
        timing->UnlockEventQueue();
        cheat_engine.Connect(cheats_pid);

        if (Settings::values.custom_textures) {
            custom_tex_manager->FindCustomTextures();
        }

        // The title lists and bundles of AM are not saved, they come from the host files.
        LoadAMTitles();

        // Reconcile deferred live host resources (camera capture, microphone sampling) after a
        // full savestate load.
        service_manager->ReconcileHostResourcesAfterStateLoad();

        // Re-register gpu callback, because gsp service changed after service_manager got
        // serialized
        auto gsp = service_manager->GetService<Service::GSP::GSP_GPU>("gsp::Gpu");
        gpu->SetInterruptHandler([gsp](Service::GSP::InterruptId interrupt_id, u64 wait_delay_ns) {
            gsp->SignalInterrupt(interrupt_id, wait_delay_ns);
        });

        if (auto plg_ldr = Service::PLGLDR::GetService(*this)) {
            plg_ldr->SetEnabled(Settings::values.plugin_loader_enabled.GetValue());
            plg_ldr->SetAllowGameChangeState(Settings::values.allow_plugin_loader.GetValue());
        }

        // Apply per program settings and switch the shader cache to the title running when the
        // savestate was created.
        // TODO(PabloMK7): Find better way to obtain the program ID.
        const u32 thread_id = gsp->GetActiveClientThreadId();
        if (thread_id != std::numeric_limits<u32>::max()) {
            const auto thread = kernel->GetThreadByID(thread_id);
            if (thread) {
                const std::shared_ptr<Kernel::Process> process = thread->owner_process.lock();
                if (process) {
                    gpu->ApplyPerProgramSettings(process->codeset->program_id);
                    gpu->Renderer().Rasterizer()->SwitchDiskResources(process->codeset->program_id);
                    followed_title_id = 0;
                    FollowTitle(*process);
                }
            }
        }

        const auto ms = [](SteadyClock::time_point a, SteadyClock::time_point b) {
            return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
        };
        const auto t_post = SteadyClock::now();
        LOG_INFO(Core,
                 "LoadState phases (reuse_hw={}): shutdown {} ms, init {} ms, cores {} ms, "
                 "services {} ms, memory {} ms, kernel+gpu {} ms, post {} ms",
                 reused_hw, ms(t_start, t_shutdown), ms(t_shutdown, t_init), ms(t_init, t_cores),
                 ms(t_cores, t_services), ms(t_services, t_memory), ms(t_memory, t_kernel_gpu),
                 ms(t_kernel_gpu, t_post));
    } else {
        u32 cheats_pid = cheat_engine.GetConnectedPID();
        ar & cheats_pid;
    }

    save_state_status = SaveStateStatus::NONE;
}

SERIALIZE_IMPL(System)

} // namespace Core
