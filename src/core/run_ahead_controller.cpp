// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <chrono>
#include <cstring>
#include <istream>
#include <map>
#include <optional>
#include <ostream>
#include <streambuf>
#include <thread>
#include <unordered_map>
#include "audio_core/dsp_interface.h"
#include "audio_core/hle/hle.h"
#include "common/archives.h"
#include "common/logging/log.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/arm/arm_interface.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/dumping/backend.h"
#include "core/file_sys/bundled_mods.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/process.h"
#include "core/hle/kernel/vm_manager.h"
#include "core/hle/service/apt/applet_manager.h"
#include "core/hle/service/apt/apt.h"
#include "core/hle/service/fs/archive.h"
#include "core/hle/service/gsp/gsp_gpu.h"
#include "core/hle/service/hid/hid.h"
#include "core/hle/service/plgldr/plgldr.h"
#include "core/hle/service/sm/sm.h"
#include "core/memory.h"
#include "core/movie.h"
#include "core/run_ahead_archive.h"
#include "core/run_ahead_controller.h"
#include "network/network.h"
#include "video_core/gpu.h"

namespace Core {

struct RunAheadController::VmaSnapshots {
    std::array<std::unordered_map<u32, std::map<VAddr, Kernel::VirtualMemoryArea>>,
               RunAheadRamDelta::MAX_SLOTS>
        slots;

    void Clear() {
        for (auto& snap : slots) {
            snap.clear();
        }
    }
};

namespace {

/// Fast buffered std::streambuf writing directly into a pre-sized std::vector<u8> via setp().
/// Avoids per-field virtual xsputn calls AND never zero-fills existing buffer capacity on reuse.
class VectorOutBuf final : public std::streambuf {
public:
    explicit VectorOutBuf(std::vector<u8>& buf_) : buf(buf_) {
        if (buf.size() < 256 * 1024) {
            buf.resize(256 * 1024);
        }
        char* const base = reinterpret_cast<char*>(buf.data());
        setp(base, base + buf.size());
    }

    std::size_t WrittenSize() const {
        return static_cast<std::size_t>(pptr() - pbase());
    }

protected:
    int_type overflow(int_type ch) override {
        if (ch == traits_type::eof()) {
            return traits_type::not_eof(ch);
        }
        Grow(1);
        *pptr() = static_cast<char>(ch);
        pbump(1);
        return ch;
    }

    std::streamsize xsputn(const char* s, std::streamsize n) override {
        if (n <= 0) {
            return 0;
        }
        const std::size_t avail = static_cast<std::size_t>(epptr() - pptr());
        if (static_cast<std::size_t>(n) > avail) {
            Grow(static_cast<std::size_t>(n));
        }
        std::memcpy(pptr(), s, static_cast<std::size_t>(n));
        pbump(static_cast<int>(n));
        return n;
    }

private:
    void Grow(std::size_t needed) {
        const std::size_t used = WrittenSize();
        const std::size_t new_size = std::max(buf.size() * 2, used + needed + 64 * 1024);
        buf.resize(new_size);
        char* const base = reinterpret_cast<char*>(buf.data());
        setp(base, base + buf.size());
        pbump(static_cast<int>(used));
    }

    std::vector<u8>& buf;
};

/// Zero-copy std::streambuf reading directly from an existing byte span.
class VectorInBuf final : public std::streambuf {
public:
    VectorInBuf(const u8* data, std::size_t size) {
        char* const begin = reinterpret_cast<char*>(const_cast<u8*>(data));
        setg(begin, begin, begin + size);
    }
};

} // namespace

RunAheadController::RunAheadController(System& system_) : system(system_) {}

RunAheadController::~RunAheadController() = default;

void RunAheadController::NoteFrameBoundary() {
    if (phase != Phase::Idle || Settings::values.run_ahead_frames.GetValue() > 0) {
        boundary_pending = true;
    }
}

void RunAheadController::NoteSpeculationAbort() {
    if (!IsSpeculating()) {
        return;
    }
    speculation_aborted.store(true, std::memory_order_release);
    stop_requested.store(true, std::memory_order_release);
    // File operations can get here from a worker thread, which must not touch the running core
    if (std::this_thread::get_id() == system.GetCoreLoopThreadId() && system.running_core) {
        system.PrepareReschedule();
    }
}

void RunAheadController::NoteVmaMutation() {
    if (IsSpeculating()) {
        vma_mutated.store(true, std::memory_order_release);
        speculation_aborted.store(true, std::memory_order_release);
    }
}

bool RunAheadController::MustRollBack() const {
    return IsSpeculating() && speculation_aborted.load(std::memory_order_acquire) &&
           !ram.Overflowed();
}

void RunAheadController::DisengageForSaveState() {
    if (MustRollBack()) {
        RollbackAndDisengage();
    } else {
        Disengage();
    }
}

void RunAheadController::ProcessBoundary() {
    if (IsStopRequested() && system.kernel) {
        if (system.kernel->AreAsyncOperationsPending()) {
            // A rollback has to wait for them. RunLoop holds the game until then.
            return;
        }
        const bool keep_margin = Settings::values.run_ahead_frames.GetValue() > 0;
        if (MustRollBack()) {
            RollbackAndDisengage(keep_margin);
        } else {
            LOG_ERROR(Core, "[RUNAHEAD] A frame that had to be rolled back could not be");
            Disengage(keep_margin);
        }
        return;
    }
    if (!boundary_pending || system.save_state_request_status != System::SaveStateStatus::NONE ||
        !system.kernel) {
        return;
    }
    if (system.kernel->AreAsyncOperationsPending()) {
        // Async completions are Core::Timing events that need RunLoop to keep ticking;
        // disengage cleanly until the async operation finishes while keeping the audio margin.
        if (phase != Phase::Idle) {
            ++async_disengages;
        }
        Disengage(/*keep_audio_margin=*/Settings::values.run_ahead_frames.GetValue() > 0);
    } else {
        StepAtBoundary();
    }
}

void RunAheadController::Reset() {
    Disengage();
    ReleaseDynamicBuffers();
    policy.Reset();
    async_disengages = 0;
    active_depth.store(0, std::memory_order_relaxed);
    adpf_work_floor_us.store(0, std::memory_order_relaxed);
}

void RunAheadController::ReleaseDynamicBuffers() {
    if (ram_configured) {
        ram.Reset();
        ram_configured = false;
    }
    vma_snapshots.reset();
    for (auto& slot : checkpoint_ring) {
        std::vector<u8>{}.swap(slot.flat_buf);
        std::vector<u8>{}.swap(slot.boost_buf);
        slot.boost_size = 0;
    }
    std::vector<RunAheadRamDelta::RestoredPage>{}.swap(restored_pages);
    checkpoint_context.Reset();
}

bool RunAheadController::IsEligible() const {
    if (!system.is_powered_on || !system.memory || !system.timing || !system.gpu ||
        !system.dsp_core || !system.kernel || !system.service_manager || !system.archive_manager ||
        system.cpu_cores.empty()) {
        return false;
    }
    if (system.nce_session != nullptr) {
        return false;
    }
    if (Settings::values.audio_emulation.GetValue() != Settings::AudioEmulation::HLE ||
        dynamic_cast<AudioCore::DspHle*>(system.dsp_core.get()) == nullptr) {
        return false;
    }
    if (FileSys::BundledMods::RefreshMultiplier() > 1) {
        return false;
    }
    if (system.movie.GetPlayMode() != Core::Movie::PlayMode::None) {
        return false;
    }
    if (system.video_dumper && system.video_dumper->IsDumping()) {
        return false;
    }
    if (auto room_member = Network::GetRoomMember().lock()) {
        if (room_member->IsConnected()) {
            return false;
        }
    }
    if (system.kernel->AreAsyncOperationsPending() ||
        system.save_state_request_status != System::SaveStateStatus::NONE) {
        return false;
    }
    if (const auto apt = Service::APT::GetModule(system)) {
        if (const auto& mgr = apt->GetAppletManager(); mgr && mgr->HasActiveOrLoadedApplet()) {
            return false;
        }
    }
    return Service::HID::GetModule(system) != nullptr;
}

void RunAheadController::Disengage(bool keep_audio_margin) {
    if (phase == Phase::Idle && !ram.IsTracking() && ckpt_ring_count == 0) {
        if (!keep_audio_margin && system.dsp_core) {
            system.dsp_core->SetRunAheadAudioMode(0);
        }
        boundary_pending = false;
        speculation_aborted.store(false, std::memory_order_relaxed);
        stop_requested.store(false, std::memory_order_relaxed);
        return;
    }
    if (system.dsp_core) {
        system.dsp_core->SetRunAheadAudioMuted(false);
        if (!keep_audio_margin) {
            system.dsp_core->SetRunAheadAudioMode(0);
        }
    }
    if (system.gpu) {
        system.gpu->SetRunAheadSuppressPresent(false);
    }
    if (system.service_manager) {
        if (auto hid = Service::HID::GetModule(system)) {
            hid->SetRunAheadFrozenInput(std::nullopt);
        }
    }
    if (system.memory) {
        system.memory->SetRunAheadRamDelta(nullptr);
    }
    ram.Commit(/*keep_armed=*/false);
    checkpoint_context.ClearStashedDiskFiles();
    if (vma_snapshots) {
        vma_snapshots->Clear();
    }
    if (system.timing) {
        // Re-anchor FrameLimiter's emulated clock so a mid-rollback or mid-prime disengage
        // never presents a <= 0 or 2x emulated_dt_us to AutoFrameDelay on the next VBlank.
        system.frame_limiter.SyncEmulatedTime(system.timing->GetGlobalTimeUs());
    }
    ckpt_ring_head = 0;
    ckpt_ring_count = 0;
    ring_coalesced = false;
    target_depth = 0;
    remaining_prime = 0;
    defer_intermediate_ckpt = false;
    phase = Phase::Idle;
    boundary_pending = false;
    speculation_aborted.store(false, std::memory_order_relaxed);
    stop_requested.store(false, std::memory_order_relaxed);
    vma_mutated.store(false, std::memory_order_relaxed);
    policy.ForceDisengage();
    active_depth.store(0, std::memory_order_relaxed);
    adpf_work_floor_us.store(0, std::memory_order_relaxed);
    if (!keep_audio_margin) {
        // Preserve the wake-up / handover-alignment budget across transient async/abort pauses
        // when Run-Ahead remains enabled so the next calm Bypass frame does not hand over early.
        system.frame_limiter.SetRunAheadWorkBudget(std::chrono::microseconds::zero());
    }
}

void RunAheadController::RollbackAndDisengage(bool keep_audio_margin) {
    if (!system.kernel || !system.kernel->AreAsyncOperationsPending()) {
        if (RestoreCheckpoint(/*keep_ram_armed=*/false)) {
            if (system.dsp_core) {
                system.dsp_core->SetRunAheadAudioMuted(false);
                if (!keep_audio_margin) {
                    system.dsp_core->SetRunAheadAudioMode(0);
                }
            }
            if (system.gpu) {
                system.gpu->SetRunAheadSuppressPresent(false);
            }
            if (system.service_manager) {
                if (auto hid = Service::HID::GetModule(system)) {
                    hid->SetRunAheadFrozenInput(std::nullopt);
                }
            }
            if (system.timing) {
                system.frame_limiter.SyncEmulatedTime(system.timing->GetGlobalTimeUs());
            }
            target_depth = 0;
            remaining_prime = 0;
            phase = Phase::Idle;
            boundary_pending = false;
            speculation_aborted.store(false, std::memory_order_relaxed);
            stop_requested.store(false, std::memory_order_relaxed);
            vma_mutated.store(false, std::memory_order_relaxed);
            policy.ForceDisengage();
            active_depth.store(0, std::memory_order_relaxed);
            adpf_work_floor_us.store(0, std::memory_order_relaxed);
            if (!keep_audio_margin) {
                system.frame_limiter.SetRunAheadWorkBudget(std::chrono::microseconds::zero());
            }
            return;
        }
    }
    Disengage(keep_audio_margin);
}

bool RunAheadController::CaptureCheckpoint() {
    auto* const dsp_hle = dynamic_cast<AudioCore::DspHle*>(system.dsp_core.get());
    if (!dsp_hle || !system.memory || !system.timing || !system.gpu || !system.kernel ||
        !system.service_manager || !system.archive_manager ||
        ckpt_ring_count >= RunAheadRamDelta::MAX_SLOTS) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto us_since = [](auto a, auto b) -> u64 {
        return static_cast<u64>(
            std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
    };

    if (!ram_configured) {
        system.memory->ConfigureRunAheadRamDelta(ram);
        ram_configured = true;
    }
    system.memory->UpdateRunAheadFaultView(ram);

    const u32 slot_idx = (ckpt_ring_head + ckpt_ring_count) % RunAheadRamDelta::MAX_SLOTS;
    if (!vma_snapshots) {
        vma_snapshots = std::make_unique<VmaSnapshots>();
    }
    auto& vma_snap = vma_snapshots->slots[slot_idx];
    vma_snap.clear();
    for (const auto& proc : system.kernel->GetProcessList()) {
        if (proc && !proc->vm_manager.vma_map.empty()) {
            vma_snap.emplace(proc->process_id, proc->vm_manager.vma_map);
        }
    }
    if (ckpt_ring_count == 0) {
        vma_mutated.store(false, std::memory_order_relaxed);
    }
    auto& slot = checkpoint_ring[slot_idx];
    if (slot.flat_buf.capacity() < 512 * 1024) {
        slot.flat_buf.reserve(512 * 1024);
    }
    if (slot.boost_buf.capacity() < 256 * 1024) {
        slot.boost_buf.reserve(256 * 1024);
    }

    u64 flat_us = 0;
    u64 sm_us = 0;
    u64 arch_us = 0;
    u64 kern_us = 0;
    std::size_t sm_bytes = 0;
    std::size_t arch_bytes = 0;
    std::size_t kern_bytes = 0;
    try {
        RunAheadCheckpointContext::Scope ckpt_scope(checkpoint_context, system.memory.get());
        system.save_state_status = System::SaveStateStatus::SAVING;
        SCOPE_EXIT({ system.save_state_status = System::SaveStateStatus::NONE; });

        // Overlap CPU-side serialization (flat Timing/CPU/DSP/Memory + Boost SM/Archive/Kernel)
        // with the GPU decoder thread finishing the just-ended frame. Wait for GPU idle right
        // before serializing flat GPU registers & capturing RAM; if WaitIdle delivers a rare late
        // GPU interrupt or held transfer (mutating GSP/Timing), retry once.
        for (int attempt = 0; attempt < 2; ++attempt) {
            slot.flat_buf.clear();
            RunAheadWriter flat_writer(slot.flat_buf);

            const auto tf0 = std::chrono::steady_clock::now();
            const u32 num_cores = system.GetNumCores();
            system.timing->SaveRunAheadState(flat_writer);
            for (u32 i = 0; i < num_cores; ++i) {
                system.cpu_cores[i]->SaveRunAheadState(flat_writer);
            }
            dsp_hle->SaveRunAheadState(flat_writer);
            system.memory->SaveRunAheadState(flat_writer);
            const auto tf1 = std::chrono::steady_clock::now();

            VectorOutBuf out_buf(slot.boost_buf);
            std::ostream os(&out_buf);
            oarchive ar(os, boost::archive::no_header | boost::archive::no_codecvt);

            const auto tsm0 = std::chrono::steady_clock::now();
            system.service_manager->SetRunAheadCheckpointSlot(slot_idx);
            ar&* system.service_manager.get();
            const std::size_t pos_sm = out_buf.WrittenSize();
            const auto tsm1 = std::chrono::steady_clock::now();

            ar&* system.archive_manager.get();
            const std::size_t pos_arch = out_buf.WrittenSize();
            const auto ta1 = std::chrono::steady_clock::now();

            ar&* system.kernel.get();
            const std::size_t pos_kern = out_buf.WrittenSize();
            slot.boost_size = pos_kern;
            const auto tk1 = std::chrono::steady_clock::now();

            if (system.gpu->WaitIdleAndNoteDeliveries() && attempt == 0) {
                continue;
            }

            const auto tg0 = std::chrono::steady_clock::now();
            system.gpu->SaveRunAheadState(flat_writer);
            const auto tg1 = std::chrono::steady_clock::now();
            flat_us = us_since(tf0, tf1) + us_since(tg0, tg1);
            sm_us = us_since(tsm0, tsm1);
            arch_us = us_since(tsm1, ta1);
            kern_us = us_since(ta1, tk1);
            sm_bytes = pos_sm;
            arch_bytes = pos_arch - pos_sm;
            kern_bytes = pos_kern - pos_arch;
            break;
        }
    } catch (const std::exception& e) {
        LOG_ERROR(Core, "[RUNAHEAD] Checkpoint capture failed: {}", e.what());
        return false;
    }

    ++ckpt_ring_count;
    last_ckpt_flat_bytes = slot.flat_buf.size();
    last_ckpt_sm_bytes = sm_bytes;
    last_ckpt_arch_bytes = arch_bytes;
    last_ckpt_kern_bytes = kern_bytes;
    system.memory->SetRunAheadRamDelta(&ram);
    ram.BeginSpeculation();
    speculation_aborted.store(false, std::memory_order_relaxed);
    stop_requested.store(false, std::memory_order_relaxed);

    const auto t1 = std::chrono::steady_clock::now();
    last_ckpt_us = us_since(t0, t1);
    ckpt_us_sum += last_ckpt_us;
    ckpt_flat_us_sum += flat_us;
    ckpt_sm_us_sum += sm_us;
    ckpt_arch_us_sum += arch_us;
    ckpt_kern_us_sum += kern_us;
    ++ckpt_count;
    return true;
}

bool RunAheadController::RestoreCheckpoint(bool keep_ram_armed) {
    auto* const dsp_hle = dynamic_cast<AudioCore::DspHle*>(system.dsp_core.get());
    if (!dsp_hle || !system.memory || !system.timing || !system.gpu || !system.kernel ||
        ckpt_ring_count == 0) {
        return false;
    }
    const auto& oldest_slot = checkpoint_ring[ckpt_ring_head];
    if (oldest_slot.flat_buf.empty() || oldest_slot.boost_size == 0) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto us_since = [](auto a, auto b) -> u64 {
        return static_cast<u64>(
            std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
    };
    u64 flat_us = 0;
    u64 sm_us = 0;
    u64 arch_us = 0;
    u64 kern_us = 0;

    // Mute hidden canonical/priming replay frames until the presented Run-Ahead frame begins.
    system.dsp_core->SetRunAheadAudioMuted(true);

    const u32 num_cores = system.GetNumCores();

    // Prepare in-place reload: preserve Vulkan, Cubeb, SharedBacking, PageTables, cpu_cores,
    // Dynarmic JIT code caches, exclusive_monitor, ArchiveManager factories, and CustomTexManager.
    // Keep RunAheadCheckpointContext active across teardown + construction + deserialization AND
    // ServiceManager::FinishRunAheadRestore() so old destructors (~Process, ~SharedMemory,
    // ~AppletManager, ~CAM::Module, GSP_GPU::ClientDisconnected) do not wipe live FCRAM,
    // preserved PageTables, or newly restored Core::Timing events.
    RunAheadCheckpointContext::Scope ckpt_scope(checkpoint_context, system.memory.get());
    system.save_state_status = System::SaveStateStatus::LOADING;
    SCOPE_EXIT({
        system.save_state_status = System::SaveStateStatus::NONE;
        if (system.service_manager) {
            system.service_manager->DiscardRunAheadRestoreState();
        }
    });

    {
        std::unordered_map<u32, std::vector<u8>> saved_codeset_memories;
        std::unordered_map<u32, std::map<VAddr, Kernel::VirtualMemoryArea>> saved_vma_maps;
        for (const auto& proc : system.kernel->GetProcessList()) {
            if (!proc) {
                continue;
            }
            if (proc->codeset && !proc->codeset->memory.empty()) {
                saved_codeset_memories.emplace(proc->process_id, std::move(proc->codeset->memory));
            }
            if (!proc->vm_manager.vma_map.empty()) {
                saved_vma_maps.emplace(proc->process_id, std::move(proc->vm_manager.vma_map));
            }
        }

        // Overlap CPU/HLE/Kernel state teardown & deserialization with the GPU decoder thread
        // finishing composition of the just-presented frame. Keep RunAheadRamDelta armed until
        // after `PrepareForRunAheadAfterTimingRestore()` (`WaitIdle`) so any trailing decoder
        // writes to guest RAM are still captured and cleanly rolled back.
        // Pass reset_aac=false so FAAD2 keeps its live MDCT overlap-add state across rollbacks.
        dsp_hle->PrepareForStateLoad(/*reset_aac=*/false);
        system.service_manager->PrepareForRunAheadRestore(ckpt_ring_head);
        system.kernel->PrepareForRunAheadRestore();

        system.timing->Reset(num_cores, Settings::values.cpu_clock_percentage.GetValue(),
                             system.movie.GetOverrideBaseTicks(), /*keep_event_types=*/true);
        system.kernel->SetRunningCPU(system.cpu_cores[0].get());
        for (auto& core : system.cpu_cores) {
            core->ClearExclusiveState();
        }
        dsp_hle->RebindTiming();

        try {
            RunAheadReader flat_reader(oldest_slot.flat_buf);
            const auto tf0 = std::chrono::steady_clock::now();
            if (!system.timing->LoadRunAheadState(flat_reader)) {
                LOG_ERROR(Core, "[RUNAHEAD] Flat Timing restore failed");
                return false;
            }
            for (u32 i = 0; i < num_cores; ++i) {
                if (!system.cpu_cores[i]->LoadRunAheadState(flat_reader)) {
                    LOG_ERROR(Core, "[RUNAHEAD] Flat CPU core {} restore failed", i);
                    return false;
                }
            }
            if (!dsp_hle->LoadRunAheadState(flat_reader) ||
                !system.memory->LoadRunAheadState(flat_reader)) {
                LOG_ERROR(Core, "[RUNAHEAD] Flat DSP/Memory restore failed");
                return false;
            }
            const auto tf1 = std::chrono::steady_clock::now();

            VectorInBuf in_buf(oldest_slot.boost_buf.data(), oldest_slot.boost_size);
            std::istream is(&in_buf);
            iarchive ar(is, boost::archive::no_header | boost::archive::no_codecvt);

            const auto tsm0 = std::chrono::steady_clock::now();
            ar&* system.service_manager.get();
            const auto tsm1 = std::chrono::steady_clock::now();
            ar&* system.archive_manager.get();
            const auto ta1 = std::chrono::steady_clock::now();
            ar&* system.kernel.get();
            const auto tk1 = std::chrono::steady_clock::now();

            // Decoder thread has usually finished composing during the CPU restore above.
            system.gpu->PrepareForRunAheadAfterTimingRestore();

            restored_pages.clear();
            ram.Rollback(&restored_pages, /*keep_armed=*/keep_ram_armed);
            system.memory->SetRunAheadRamDelta(nullptr);

            // Targeted RasterizerCache invalidation for GPU-visible pages restored by the undo log.
            system.gpu->InvalidateRunAheadPages(restored_pages);
            dsp_hle->FinishStateLoad();

            const auto tg0 = std::chrono::steady_clock::now();
            if (!system.gpu->LoadRunAheadState(flat_reader)) {
                LOG_ERROR(Core, "[RUNAHEAD] Flat GPU restore failed");
                return false;
            }
            system.gpu->SyncNextVBlankTicks();
            const auto tg1 = std::chrono::steady_clock::now();
            flat_us = us_since(tf0, tf1) + us_since(tg0, tg1);
            sm_us = us_since(tsm0, tsm1);
            arch_us = us_since(tsm1, ta1);
            kern_us = us_since(ta1, tk1);
        } catch (const std::exception& e) {
            LOG_ERROR(Core, "[RUNAHEAD] Checkpoint restore failed: {}", e.what());
            return false;
        }

        system.timing->UnlockEventQueue();
        system.running_core = system.cpu_cores[0].get();
        system.kernel->SetRunningCPU(system.running_core);
        system.curr_core_reschedule_pending = false;

        // Transfer live host resources (input devices, cameras, mic, FS async worker, AM caches,
        // CFG buffer) via each replaced service's virtual `TransferHostStateFrom()` hook and
        // release old handler references while `ckpt_scope` is still active.
        system.service_manager->FinishRunAheadRestore();

        const bool did_mutate_vma = vma_mutated.exchange(false, std::memory_order_acq_rel);
        if (did_mutate_vma) {
            ram.InvalidateFaultView();
        }
        for (const auto& proc : system.kernel->GetProcessList()) {
            if (!proc) {
                continue;
            }
            if (proc->codeset) {
                if (auto it = saved_codeset_memories.find(proc->process_id);
                    it != saved_codeset_memories.end()) {
                    proc->codeset->memory = std::move(it->second);
                }
            }
            if (did_mutate_vma && vma_snapshots) {
                auto& ckpt_vmas = vma_snapshots->slots[ckpt_ring_head];
                auto ckpt_it = ckpt_vmas.find(proc->process_id);
                auto prev_it = saved_vma_maps.find(proc->process_id);
                if (ckpt_it != ckpt_vmas.end()) {
                    static const std::map<VAddr, Kernel::VirtualMemoryArea> empty_vma_map;
                    proc->vm_manager.RestoreVMAMapForRunAhead(
                        std::move(ckpt_it->second),
                        prev_it != saved_vma_maps.end() ? prev_it->second : empty_vma_map);
                } else if (prev_it != saved_vma_maps.end()) {
                    proc->vm_manager.vma_map = std::move(prev_it->second);
                }
            } else if (auto it = saved_vma_maps.find(proc->process_id);
                       it != saved_vma_maps.end()) {
                proc->vm_manager.vma_map = std::move(it->second);
            }
        }
        if (vma_snapshots) {
            vma_snapshots->Clear();
        }
    }

    if (auto gsp = system.service_manager->GetService<Service::GSP::GSP_GPU>("gsp::Gpu")) {
        system.gpu->SetInterruptHandler(
            [gsp](Service::GSP::InterruptId interrupt_id, u64 wait_delay_ns) {
                gsp->SignalInterrupt(interrupt_id, wait_delay_ns);
            });
    }

    if (auto plg_ldr = Service::PLGLDR::GetService(system)) {
        plg_ldr->SetEnabled(Settings::values.plugin_loader_enabled.GetValue());
        plg_ldr->SetAllowGameChangeState(Settings::values.allow_plugin_loader.GetValue());
    }

    // Note: cheat_engine stays alive in place and timing->Reset(..., keep_event_types=true) +
    // `ar&* timing` already restores its exact CheatCore::run_event without calling Connect()
    // (which would leak an extra immortal CheatCore::run_event on every rollback).
    ckpt_ring_head = 0;
    ckpt_ring_count = 0;
    ring_coalesced = false;

    const auto t1 = std::chrono::steady_clock::now();
    last_rb_us = us_since(t0, t1);
    rb_us_sum += last_rb_us;
    rb_flat_us_sum += flat_us;
    rb_sm_us_sum += sm_us;
    rb_arch_us_sum += arch_us;
    rb_kern_us_sum += kern_us;
    ++rb_count;
    return true;
}

bool RunAheadController::BeginSpeculativeStep(bool suppress_present) {
    system.gpu->SetRunAheadSuppressPresent(suppress_present);
    system.dsp_core->SetRunAheadAudioMuted(suppress_present);
    return CaptureCheckpoint();
}

void RunAheadController::StepAtBoundary() {
    boundary_pending = false;

    if (IsSpeculating() && ram.Overflowed()) {
        // More pages were written than the undo log holds, so the memory can not be put back as it
        // was. The frame itself is sound: keep it.
        if (speculation_aborted.load(std::memory_order_acquire)) {
            LOG_ERROR(Core, "[RUNAHEAD] Undo log overflowed in a frame that had to be rolled back");
        }
        Disengage(/*keep_audio_margin=*/Settings::values.run_ahead_frames.GetValue() > 0);
        return;
    }

    // Case 1: Intermediate priming frame finished (depth N > 1, present was suppressed).
    // Seal the just-finished RAM undo slot and immediately start the next speculative frame on
    // the same host VSync until all N ring slots are filled.
    if (phase == Phase::PrimingSpeculative) {
        const bool aborted =
            speculation_aborted.exchange(false, std::memory_order_acq_rel) || ram.Overflowed();
        const bool keep_margin = Settings::values.run_ahead_frames.GetValue() > 0;
        if (aborted) {
            // Never commit an aborted priming frame (whose FS writes / VMA remaps / VRAM backups
            // were skipped or mutated): roll back to the checkpoint and execute canonically.
            RollbackAndDisengage(keep_margin);
            return;
        }
        if (remaining_prime == 0 || !IsEligible()) {
            Disengage(keep_margin);
            return;
        }
        if (defer_intermediate_ckpt && remaining_prime == 1) {
            // Continuous 2f rollback burst: skip the redundant Slot-1 checkpoint + BeginSpeculation
            // and keep recording writes for T+2->T+3 into Slot 0's undo log (~2.3 ms saved/frame).
            system.frame_limiter.SyncEmulatedTime(system.timing->GetGlobalTimeUs());
            --remaining_prime;
            system.gpu->SetRunAheadSuppressPresent(false);
            system.dsp_core->SetRunAheadAudioMuted(false);
            ring_coalesced = true;
            phase = Phase::RunningSpeculative;
            return;
        }
        ram.SealActiveSlot();
        system.frame_limiter.SyncEmulatedTime(system.timing->GetGlobalTimeUs());
        const bool suppress_next = (remaining_prime > 1);
        --remaining_prime;
        if (BeginSpeculativeStep(suppress_next)) {
            phase = suppress_next ? Phase::PrimingSpeculative : Phase::RunningSpeculative;
        } else {
            Disengage(/*keep_audio_margin=*/Settings::values.run_ahead_frames.GetValue() > 0);
        }
        return;
    }

    // Case 2: The canonical frame after a rollback just finished (live audio, present suppressed).
    // Immediately re-enter speculation for N frames on the same VSync!
    if (phase == Phase::RunningCanonicalThenSpec) {
        const u32 requested = std::min<u32>(
            static_cast<u32>(std::max(0, Settings::values.run_ahead_frames.GetValue())),
            RunAheadPolicy::Thresholds::MAX_RUN_AHEAD_FRAMES);
        const u32 depth = std::min(requested, target_depth);
        auto hid = Service::HID::GetModule(system);
        if (depth == 0 || !IsEligible() || !hid) {
            Disengage(/*keep_audio_margin=*/requested > 0);
            return;
        }
        const auto fresh_input = hid->SampleLiveHostInput();
        frozen_input = fresh_input;
        hid->SetRunAheadFrozenInput(fresh_input);
        policy.UpdateSpeculatedInput(fresh_input);

        // Anchor FrameLimiter's emulated clock to the end of the canonical frame so a depth
        // step-down rollback (e.g. 2f -> 1f) still reports a clean 1-frame emulated_dt_us.
        system.frame_limiter.SyncEmulatedTime(system.timing->GetGlobalTimeUs());

        const bool suppress_next = (depth > 1);
        remaining_prime = depth - 1;
        if (BeginSpeculativeStep(suppress_next)) {
            phase = suppress_next ? Phase::PrimingSpeculative : Phase::RunningSpeculative;
        } else {
            Disengage(/*keep_audio_margin=*/requested > 0);
        }
        return;
    }

    // Case 3: Normal host VSync boundary (Idle or end of RunningSpeculative frame at depth N).
    const u32 requested =
        static_cast<u32>(std::max(0, Settings::values.run_ahead_frames.GetValue()));
    const bool eligible = (requested > 0) && IsEligible();
    auto hid = eligible ? Service::HID::GetModule(system) : nullptr;

    RunAheadPolicy::FrameInput inputs{};
    inputs.configured_frames = requested;
    inputs.eligible = eligible && (hid != nullptr);
    inputs.speculation_aborted =
        speculation_aborted.exchange(false, std::memory_order_acq_rel) || ram.Overflowed();
    if (hid != nullptr) {
        inputs.current_input = hid->SampleLiveHostInput();
    }
    const s64 work_us = system.frame_limiter.LastIntervalWork().count();
    const s64 budget_us = system.frame_limiter.LastIntervalEmulated().count();
    inputs.last_work_us = std::max<s64>(0, work_us);
    inputs.frame_budget_us = budget_us > 1000 ? budget_us : 16667;
    inputs.intermediate_checkpoint_deferred = ring_coalesced;

    const auto decision = policy.DecideFrame(inputs);

    switch (decision.action) {
    case RunAheadPolicy::Action::Bypass:
    case RunAheadPolicy::Action::DisengageAndBypass:
        if (decision.action == RunAheadPolicy::Action::DisengageAndBypass &&
            inputs.speculation_aborted) {
            RollbackAndDisengage(/*keep_audio_margin=*/inputs.configured_frames > 0);
        } else {
            Disengage(/*keep_audio_margin=*/inputs.configured_frames > 0);
        }
        if (inputs.configured_frames == 0) {
            for (auto& core : system.cpu_cores) {
                core->SyncRunAheadJitMode(false);
            }
            if (ram_configured) {
                // Release undo slabs, checkpoint buffers, and preserved FDs immediately when
                // disabled live.
                ReleaseDynamicBuffers();
            }
        } else if (decision.action == RunAheadPolicy::Action::Bypass && inputs.eligible) {
            // If Run-Ahead was just toggled ON live from the runtime drawer, rebuild the JIT
            // during the pre-warm Bypass frame while MixFrameAhead is still active so the one-time
            // block recompile never drains the audio FIFO or causes a pitch-drop glitch.
            for (auto& core : system.cpu_cores) {
                core->SyncRunAheadJitMode(true);
            }
        }
        break;
    case RunAheadPolicy::Action::Prime: {
        // Ensure JIT blocks were compiled without config.page_table/code_cache/translated_ahead
        // if the user toggled Run-Ahead on live mid-game from the runtime drawer. If any core had
        // to flush its JIT right now, let this one frame warm up canonically with MixFrameAhead
        // active instead of entering speculative audio capture on a cold JIT cache.
        bool jit_rebuilt = false;
        for (auto& core : system.cpu_cores) {
            jit_rebuilt |= core->SyncRunAheadJitMode(true);
        }
        if (jit_rebuilt) {
            policy.ForceDisengage();
            break;
        }
        system.dsp_core->SetRunAheadAudioMode(decision.target_depth);
        target_depth = decision.target_depth;
        defer_intermediate_ckpt = false;
        frozen_input = inputs.current_input;
        hid->SetRunAheadFrozenInput(inputs.current_input);
        const bool suppress_next = (target_depth > 1);
        remaining_prime = target_depth - 1;
        if (BeginSpeculativeStep(suppress_next)) {
            phase = suppress_next ? Phase::PrimingSpeculative : Phase::RunningSpeculative;
        } else {
            Disengage(/*keep_audio_margin=*/inputs.configured_frames > 0);
        }
        break;
    }
    case RunAheadPolicy::Action::CommitAndStep: {
        const u32 dirty_now = ram.DirtyPageCount();
        target_depth = decision.target_depth;
        defer_intermediate_ckpt = false;
        system.dsp_core->SetRunAheadAudioMode(decision.target_depth);
        const bool was_coalesced = ring_coalesced;
        const bool ramping_up =
            decision.target_depth > ckpt_ring_count && ckpt_ring_count > 0 && !was_coalesced;
        if (was_coalesced) {
            // Slot 0 covers both coalesced speculative frames: commit the coalesced slot cleanly,
            // then step 1 frame so the next calm frame ramps 1f -> 2f cleanly.
            ram.Commit(/*keep_armed=*/true);
            if (ckpt_ring_count > 0) {
                ckpt_ring_head = (ckpt_ring_head + 1) % RunAheadRamDelta::MAX_SLOTS;
                --ckpt_ring_count;
            }
            ring_coalesced = false;
        } else if (ramping_up) {
            // Grow the checkpoint ring by +1 slot in 1 host VBlank (1f -> 2f) without popping
            // Slot 0, keeping 60 Hz pacing and live audio strictly continuous.
            ram.SealActiveSlot();
        } else {
            // Always commit at least the oldest speculative frame; when stepping down (e.g. 2f ->
            // 1f) on a calm frame, drain extra buffered slots so the ring shrinks seamlessly
            // without disengaging to 0f.
            do {
                ram.Commit(/*keep_armed=*/true);
                if (ckpt_ring_count > 0) {
                    ckpt_ring_head = (ckpt_ring_head + 1) % RunAheadRamDelta::MAX_SLOTS;
                    --ckpt_ring_count;
                }
            } while (ckpt_ring_count >= decision.target_depth && ckpt_ring_count > 0);
        }
        dirty_pages_sum += dirty_now;
        faults_sum += ram.LastFaultCount();
        ++telemetry_active_steps;

        frozen_input = inputs.current_input;
        hid->SetRunAheadFrozenInput(inputs.current_input);
        const u32 needed =
            was_coalesced
                ? 1u
                : (decision.target_depth > ckpt_ring_count
                       ? (decision.target_depth - ckpt_ring_count)
                       : 1u);
        const bool suppress_next = (needed > 1);
        remaining_prime = needed - 1;
        if (BeginSpeculativeStep(suppress_next)) {
            phase = suppress_next ? Phase::PrimingSpeculative : Phase::RunningSpeculative;
        } else {
            Disengage(/*keep_audio_margin=*/inputs.configured_frames > 0);
        }
        break;
    }
    case RunAheadPolicy::Action::RollbackAndResim: {
        const u32 dirty_now = ram.DirtyPageCount();
        target_depth = decision.target_depth;
        defer_intermediate_ckpt = decision.defer_intermediate_checkpoint;
        system.dsp_core->SetRunAheadAudioMode(decision.target_depth);
        if (RestoreCheckpoint()) {
            dirty_pages_sum += dirty_now;
            faults_sum += ram.LastFaultCount();
            ++telemetry_active_steps;
            frozen_input = inputs.current_input;
            if (auto new_hid = Service::HID::GetModule(system)) {
                new_hid->SetRunAheadFrozenInput(inputs.current_input);
            }
            system.dsp_core->SetRunAheadAudioMuted(true);
            system.gpu->SetRunAheadSuppressPresent(true);
            phase = Phase::RunningCanonicalThenSpec;
        } else {
            Disengage(/*keep_audio_margin=*/inputs.configured_frames > 0);
        }
        break;
    }
    }

    active_depth.store(policy.IsSpeculating() ? policy.ActiveDepth() : 0u,
                       std::memory_order_relaxed);
    adpf_work_floor_us.store(policy.RecommendedAdpfWorkFloorUs(inputs.frame_budget_us),
                             std::memory_order_relaxed);
    system.frame_limiter.SetRunAheadWorkBudget(
        std::chrono::microseconds{policy.RecommendedWorkBudgetUs(inputs.frame_budget_us)});

    LogTelemetryIfDue();
}

void RunAheadController::LogTelemetryIfDue() {
    ++telemetry_frames;
    constexpr u64 TELEMETRY_PERIOD = 300;
    if (telemetry_frames < TELEMETRY_PERIOD) {
        return;
    }
    const auto stats = policy.GetStats();
    const u64 active_steps = stats.frames_committed + stats.frames_rolled_back;
    const double commit_pct =
        active_steps > 0 ? (100.0 * static_cast<double>(stats.frames_committed) / active_steps)
                         : 0.0;
    const double avg_ckpt_us =
        ckpt_count > 0 ? static_cast<double>(ckpt_us_sum) / ckpt_count : 0.0;
    const double avg_ckpt_flat_us =
        ckpt_count > 0 ? static_cast<double>(ckpt_flat_us_sum) / ckpt_count : 0.0;
    const double avg_ckpt_sm_us =
        ckpt_count > 0 ? static_cast<double>(ckpt_sm_us_sum) / ckpt_count : 0.0;
    const double avg_ckpt_arch_us =
        ckpt_count > 0 ? static_cast<double>(ckpt_arch_us_sum) / ckpt_count : 0.0;
    const double avg_ckpt_kern_us =
        ckpt_count > 0 ? static_cast<double>(ckpt_kern_us_sum) / ckpt_count : 0.0;
    const double avg_rb_us = rb_count > 0 ? static_cast<double>(rb_us_sum) / rb_count : 0.0;
    const double avg_rb_flat_us =
        rb_count > 0 ? static_cast<double>(rb_flat_us_sum) / rb_count : 0.0;
    const double avg_rb_sm_us = rb_count > 0 ? static_cast<double>(rb_sm_us_sum) / rb_count : 0.0;
    const double avg_rb_arch_us =
        rb_count > 0 ? static_cast<double>(rb_arch_us_sum) / rb_count : 0.0;
    const double avg_rb_kern_us =
        rb_count > 0 ? static_cast<double>(rb_kern_us_sum) / rb_count : 0.0;
    const double avg_dirty =
        telemetry_active_steps > 0
            ? static_cast<double>(dirty_pages_sum) / telemetry_active_steps
            : 0.0;
    const double avg_faults =
        telemetry_active_steps > 0 ? static_cast<double>(faults_sum) / telemetry_active_steps : 0.0;

    LOG_INFO(Core,
             "[RUNAHEAD] active={} depth={} commits={} ({:.1f}%) rollbacks={} defer={} primes={} "
             "async={} aborts={} overload={} stepdowns={} ckpt={:.0f}us (flat={:.0f}us/{:.0f}KiB "
             "sm={:.0f}us/{:.0f}KiB arch={:.0f}us/{:.0f}KiB kern={:.0f}us/{:.0f}KiB) "
             "rb={:.0f}us (flat={:.0f}us sm={:.0f}us arch={:.0f}us kern={:.0f}us) "
             "dirty={:.0f}pg hot={}pg faults={:.1f}/f",
             policy.IsSpeculating(), policy.ActiveDepth(), stats.frames_committed, commit_pct,
             stats.frames_rolled_back, stats.deferred_intermediate_checkpoints, stats.frames_primed,
             async_disengages, stats.frames_aborted, stats.overload_disengages,
             stats.depth_step_downs, avg_ckpt_us, avg_ckpt_flat_us,
             static_cast<double>(last_ckpt_flat_bytes) / 1024.0, avg_ckpt_sm_us,
             static_cast<double>(last_ckpt_sm_bytes) / 1024.0, avg_ckpt_arch_us,
             static_cast<double>(last_ckpt_arch_bytes) / 1024.0, avg_ckpt_kern_us,
             static_cast<double>(last_ckpt_kern_bytes) / 1024.0, avg_rb_us, avg_rb_flat_us,
             avg_rb_sm_us, avg_rb_arch_us, avg_rb_kern_us, avg_dirty, ram.HotPageCount(),
             avg_faults);

    telemetry_frames = 0;
    ckpt_us_sum = 0;
    ckpt_flat_us_sum = 0;
    ckpt_sm_us_sum = 0;
    ckpt_arch_us_sum = 0;
    ckpt_kern_us_sum = 0;
    ckpt_count = 0;
    rb_us_sum = 0;
    rb_flat_us_sum = 0;
    rb_sm_us_sum = 0;
    rb_arch_us_sum = 0;
    rb_kern_us_sum = 0;
    rb_count = 0;
    dirty_pages_sum = 0;
    faults_sum = 0;
    telemetry_active_steps = 0;
}

} // namespace Core
