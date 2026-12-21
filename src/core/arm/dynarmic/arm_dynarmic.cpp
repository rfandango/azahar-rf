// Copyright 2016-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <csignal>
#include <cstring>
#include <string>
#include <optional>
#include <span>
#include <dynarmic/interface/A32/a32.h>
#include <dynarmic/interface/code_cache.h>
#include <dynarmic/interface/optimization_flags.h>
#include <fmt/format.h>
#include "common/assert.h"
#include "common/diagnostics.h"
#include "common/logging/log.h"
#include "common/microprofile.h"
#include "common/trace_markers.h"
#include "common/arch.h"
#if CITRA_ARCH(arm64)
#include "core/arm/dynarmic/ahead_translation.h"
#endif
#include "core/arm/dynarmic/arm_dynarmic.h"
#include "core/arm/dynarmic/arm_dynarmic_cp15.h"
#include "core/arm/dynarmic/arm_exclusive_monitor.h"
#include "core/arm/dynarmic/arm_tick_counts.h"
#include "core/arm/dynarmic/jit_code_cache.h"
#include "core/arm/exception_handler.h"
#include "core/core.h"
#include "core/core_timing.h"
#ifdef ENABLE_GDBSTUB
#include "core/gdbstub/gdbstub.h"
#endif
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/process.h"
#include "core/hle/kernel/svc.h"
#include "core/hle/kernel/vm_manager.h"
#include "core/memory.h"

#ifndef SIGILL
constexpr u32 SIGILL = 4;
#endif

#ifndef SIGTRAP
constexpr u32 SIGTRAP = 5;
#endif

namespace Core {

class DynarmicUserCallbacks final : public Dynarmic::A32::UserCallbacks {
public:
    explicit DynarmicUserCallbacks(ARM_Dynarmic& parent)
        : parent(parent), svc_context(parent.system), memory(parent.memory) {}
    ~DynarmicUserCallbacks() = default;

    std::optional<std::uint32_t> MemoryReadCode(VAddr vaddr) override {
        return memory.Read32OrNullopt(vaddr);
    }

    bool MemoryHoldsCode(VAddr vaddr, const std::uint32_t* words, std::size_t count) override {
        auto& pointers = parent.current_page_table->GetPointerArray();
        while (count != 0) {
            const u32 offset = vaddr & Memory::CITRA_PAGE_MASK;
            const std::size_t here =
                std::min<std::size_t>(count, (Memory::CITRA_PAGE_SIZE - offset) / 4);
            if (const u8* const page = pointers[vaddr >> Memory::CITRA_PAGE_BITS]) {
                if (std::memcmp(page + offset, words, here * 4) != 0) {
                    return false;
                }
            } else if (!UserCallbacks::MemoryHoldsCode(vaddr, words, here)) {
                return false;
            }
            vaddr += static_cast<u32>(here * 4);
            words += here;
            count -= here;
        }
        return true;
    }

    std::uint8_t MemoryRead8(VAddr vaddr) override {
        return memory.Read8(vaddr);
    }
    std::uint16_t MemoryRead16(VAddr vaddr) override {
        return memory.Read16(vaddr);
    }
    std::uint32_t MemoryRead32(VAddr vaddr) override {
        return memory.Read32(vaddr);
    }
    std::uint64_t MemoryRead64(VAddr vaddr) override {
        return memory.Read64(vaddr);
    }

    void MemoryWrite8(VAddr vaddr, std::uint8_t value) override {
        memory.Write8(vaddr, value);
    }
    void MemoryWrite16(VAddr vaddr, std::uint16_t value) override {
        memory.Write16(vaddr, value);
    }
    void MemoryWrite32(VAddr vaddr, std::uint32_t value) override {
        memory.Write32(vaddr, value);
    }
    void MemoryWrite64(VAddr vaddr, std::uint64_t value) override {
        memory.Write64(vaddr, value);
    }

    /// The word at `vaddr` is of the running process's code or of the constants loaded with
    /// it, in memory the process cannot write. Nothing else: memory the system writes and the
    /// process only reads (the shared page with the clock, the configuration block, a block
    /// shared with a service) is read-only to the game and changes all the same. Whoever
    /// patches such a word in the game's place (loading a module, a cheat) says so to the
    /// recompiler by its address (Core::System::InvalidateCacheRange).
    bool IsReadOnlyMemory(VAddr vaddr) override {
        if (!parent.fold_read_only_loads) {
            return false;
        }
        const std::shared_ptr<Kernel::Process>& process =
            parent.system.Kernel().GetCurrentProcess();
        if (!process) {
            return false;
        }
        const auto vma = process->vm_manager.FindVMA(vaddr);
        if (vma == process->vm_manager.vma_map.end()) {
            return false;
        }
        const Kernel::VirtualMemoryArea& area = vma->second;
        return area.type == Kernel::VMAType::BackingMemory &&
               area.meminfo_state == Kernel::MemoryState::Code &&
               (static_cast<u8>(area.permissions) &
                static_cast<u8>(Kernel::VMAPermission::Write)) == 0 &&
               u64{vaddr} + 4 <= u64{area.base} + area.size;
    }

    bool MemoryWriteExclusive8(u32 vaddr, u8 value, u8 expected) override {
        return memory.WriteExclusive8(vaddr, value, expected);
    }
    bool MemoryWriteExclusive16(u32 vaddr, u16 value, u16 expected) override {
        return memory.WriteExclusive16(vaddr, value, expected);
    }
    bool MemoryWriteExclusive32(u32 vaddr, u32 value, u32 expected) override {
        return memory.WriteExclusive32(vaddr, value, expected);
    }
    bool MemoryWriteExclusive64(u32 vaddr, u64 value, u64 expected) override {
        return memory.WriteExclusive64(vaddr, value, expected);
    }

    void InterpreterFallback(VAddr pc, std::size_t num_instructions) override {
        // Should never happen.
        UNREACHABLE_MSG("InterpeterFallback reached with pc = 0x{:08x}, code = 0x{:08x}, num = {}",
                        pc, MemoryReadCode(pc).value(), num_instructions);
    }

    void CallSVC(std::uint32_t swi) override {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        // (timed only in a call of Run that is timed: see TIMED_RUNS)
        const u64 t0 = timing ? HostTicks() : 0;
        svc_context.CallSVC(swi);
        if (timing) {
            svc_host_ticks += HostTicks() - t0;
        }
        NoteSupervisorCall(swi);
#else
        svc_context.CallSVC(swi);
#endif
    }

#ifdef CITRA_ENABLE_TRACE_MARKERS
    /// The host's generic timer and its ticks a second. Not read for every call: on some hosts
    /// the kernel does the read for the program, at a fifth of a microsecond, which for a game
    /// that calls the kernel a hundred thousand times a second would be a good part of what is
    /// measured. One call of Run in TIMED_RUNS is timed, its supervisor calls with it, and
    /// stands for the others.
    static constexpr u64 TIMED_RUNS = 16;
    bool timing = false;
    u64 timed_runs = 0;
    static u64 HostTicks() {
#if defined(__aarch64__)
        u64 value;
        asm volatile("mrs %0, cntvct_el0" : "=r"(value));
        return value;
#else
        return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count());
#endif
    }
    static double HostTicksASecond() {
#if defined(__aarch64__)
        u64 value;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(value));
        return static_cast<double>(value);
#else
        return 1e9;
#endif
    }

    /// Profiling builds: how often this core's program calls the kernel, how long the core ran
    /// and how much emulated time it counted, in the log every ten seconds, to set against the
    /// same game run natively (Core::ARM_Native's counts), whose emulated time per instruction is
    /// an estimate
    void NoteSupervisorCall(std::uint32_t swi) {
        using Clock = std::chrono::steady_clock;
        svc_calls++;
        svc_by_number[swi & 0x7F]++;
        if ((svc_calls & 0x3F) != 1) {
            return;
        }
        const auto now = Clock::now();
        if (svc_since == Clock::time_point{}) {
            svc_since = now;
            return;
        }
        const double seconds = std::chrono::duration<double>(now - svc_since).count();
        if (seconds < 10.0) {
            return;
        }
        std::string top;
        for (int i = 0; i < 5; i++) {
            const auto most = std::max_element(svc_by_number.begin(), svc_by_number.end());
            if (*most == 0) {
                break;
            }
            top += fmt::format(" {:02X}:{:.0f}", most - svc_by_number.begin(), *most / seconds);
            *most = 0;
        }
        const double to_ms = timed_runs != 0
                                 ? 1e3 / HostTicksASecond() / seconds * static_cast<double>(run_calls) /
                                       static_cast<double>(timed_runs)
                                 : 0.0;
        std::string halts;
        for (std::size_t bit = 0; bit < runs_halted_by.size(); bit++) {
            if (runs_halted_by[bit] != 0) {
                halts += fmt::format(" bit {}: {:.0f}/s;", bit, runs_halted_by[bit] / seconds);
            }
        }
        // (A run that comes back with time left and was not halted has counted its time in
        // other ticks than the timer's: see Core::Timing::Timer::GetInstructionTicksLeft)
        LOG_INFO(Core_ARM11,
                 "JIT core {}: {:.0f} supervisor calls/s; by number:{}; {:.0f} runs/s using "
                 "{:.1f}M ticks/s; ms/s in this core's Run: {:.1f} in all, {:.1f} supervisor calls; "
                 "runs that came back with time left {:.0f}/s ({:.0f} ticks left each), {:.0f}/s "
                 "of them not halted; halted {:.0f}/s (by reason:{})",
                 parent.GetID(), svc_calls / seconds, top, run_calls / seconds,
                 run_guest_ticks / 1e6 / seconds, run_host_ticks * to_ms, svc_host_ticks * to_ms,
                 runs_with_time_left / seconds,
                 runs_with_time_left != 0 ? static_cast<double>(time_left) / runs_with_time_left
                                          : 0.0,
                 runs_left_unhalted / seconds, runs_halted / seconds, halts);
        svc_calls = 0;
        svc_by_number = {};
        svc_since = now;
        runs_with_time_left = 0;
        runs_left_unhalted = 0;
        time_left = 0;
        runs_halted = 0;
        runs_halted_by = {};
        run_calls = 0;
        timed_runs = 0;
        run_guest_ticks = 0;
        run_host_ticks = 0;
        svc_host_ticks = 0;
    }
    u64 svc_calls = 0;
    std::array<u64, 128> svc_by_number{};
    std::chrono::steady_clock::time_point svc_since{};
    u64 run_calls = 0;
    u64 run_guest_ticks = 0;
    u64 run_host_ticks = 0;
    u64 svc_host_ticks = 0;
    /// How runs ended: with time of their slice left, and halted (by Dynarmic's reason bits)
    u64 runs_with_time_left = 0;
    u64 runs_left_unhalted = 0;
    u64 time_left = 0;
    u64 runs_halted = 0;
    std::array<u64, 32> runs_halted_by{};
#endif

    void ExceptionRaised(VAddr pc, Dynarmic::A32::Exception exception) override {
        switch (exception) {
        case Dynarmic::A32::Exception::UndefinedInstruction:
        case Dynarmic::A32::Exception::UnpredictableInstruction:
        case Dynarmic::A32::Exception::DecodeError:
        case Dynarmic::A32::Exception::NoExecuteFault:
            break;
        case Dynarmic::A32::Exception::Breakpoint:
#ifdef ENABLE_GDBSTUB
            if (GDBStub::IsConnected()) {
                parent.SetPC(pc);
                parent.ServeBreak(SIGTRAP);
                return;
            }
#endif
            break;
        case Dynarmic::A32::Exception::SendEvent:
        case Dynarmic::A32::Exception::SendEventLocal:
        case Dynarmic::A32::Exception::WaitForInterrupt:
        case Dynarmic::A32::Exception::WaitForEvent:
        case Dynarmic::A32::Exception::Yield:
        case Dynarmic::A32::Exception::PreloadData:
        case Dynarmic::A32::Exception::PreloadDataWithIntentToWrite:
        case Dynarmic::A32::Exception::PreloadInstruction:
            return;
        }

        static constexpr auto ExceptionToString = [](Dynarmic::A32::Exception e) -> std::string {
            switch (e) {
            case Dynarmic::A32::Exception::UndefinedInstruction:
                return "UndefinedInstruction";
            case Dynarmic::A32::Exception::UnpredictableInstruction:
                return "UnpredictableInstruction";
            case Dynarmic::A32::Exception::DecodeError:
                return "DecodeError";
            case Dynarmic::A32::Exception::NoExecuteFault:
                return "NoExecuteFault";
            case Dynarmic::A32::Exception::Breakpoint:
                return "Breakpoint";
            default:
                return fmt::format("Unknown({})", e);
            }
        };

        parent.SetPC(pc);
#ifdef ENABLE_GDBSTUB
        if (GDBStub::IsConnected()) {
            parent.ServeBreak(SIGILL);
        } else
#endif
        {
            Core::ExceptionType exc_type;
            switch (exception) {
            case Dynarmic::A32::Exception::UndefinedInstruction:
            case Dynarmic::A32::Exception::UnpredictableInstruction:
            case Dynarmic::A32::Exception::DecodeError:
            case Dynarmic::A32::Exception::NoExecuteFault:
                exc_type = Core::ExceptionType::UndefinedInstruction;
                break;
            case Dynarmic::A32::Exception::Breakpoint:
                exc_type = Core::ExceptionType::Break;
                break;
            default:
                exc_type = Core::ExceptionType::UndefinedInstruction;
                break;
            }
            Core::LogException(parent.system, exc_type);
        }
    }

#if CITRA_ARCH(arm64)
    void TranslatedOnDemand(std::uint64_t location) override {
        if (AheadTranslation* const ahead = parent.system.GetAheadTranslation()) {
            ahead->NoteOnDemand(location, parent.system.Kernel().GetCurrentProcess().get());
        }
    }

    void TakenAheadCompared(std::uint32_t pc, const char* difference) override {
        if (*difference == '\0') {
            LOG_INFO(Core_ARM11, "Translated ahead and taken at {:08X}: the same now", pc);
        } else {
            LOG_WARNING(Core_ARM11, "Translated ahead and taken at {:08X}: {}", pc, difference);
        }
    }
#endif

    void AddTicks(std::uint64_t ticks) override {
        Common::TraceMarkers::NoteGuestTicks(ticks);
        parent.GetTimer().AddTicks(ticks);
    }
    std::uint64_t GetTicksRemaining() override {
        if ((Common::TraceMarkers::Experiments6() & Common::TraceMarkers::LegacySliceTicks) != 0)
            [[unlikely]] {
            s64 ticks = parent.GetTimer().GetDowncount();
            return static_cast<u64>(ticks <= 0 ? 0 : ticks);
        }
        // In the ticks the recompiled code counts and hands to AddTicks, which are not the
        // timer's where the processor's clock is not the console's own
        return parent.GetTimer().GetInstructionTicksLeft();
    }
    std::uint64_t GetTicksForCode(bool is_thumb, VAddr pc, std::uint32_t instruction) override {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        NoteHintInstruction(is_thumb, pc, instruction);
#endif
        if ((Common::TraceMarkers::Experiments3() & Common::TraceMarkers::CountGuestInstructions) !=
            0) [[unlikely]] {
            return 1;
        }
        return Core::TicksForInstruction(is_thumb, instruction);
    }

#ifdef CITRA_ENABLE_TRACE_MARKERS
    /// Says which of the instructions a program waits with (YIELD, WFE, WFI, SEV) the
    /// recompiler comes across: it translates them to nothing, so a program that waits in a
    /// loop of them runs that loop for all the time it is given.
    static void NoteHintInstruction(bool is_thumb, VAddr pc, std::uint32_t instruction) {
        const std::uint32_t hint =
            is_thumb ? ((instruction & 0xFF0F) == 0xBF00 ? (instruction >> 4) & 0xF : 0)
                     : ((instruction & 0x0FFFFFF0) == 0x0320F000 ? instruction & 0xF : 0);
        if (hint < 1 || hint > 4) {
            return;
        }
        static constexpr std::array<const char*, 5> names{"", "YIELD", "WFE", "WFI", "SEV"};
        static std::array<std::atomic<u32>, 5> counts{};
        const u32 count = ++counts[hint];
        // The first few of each, then every time the count doubles
        if (count <= 4 || (count & (count - 1)) == 0) {
            LOG_INFO(Core_ARM11,
                     "Guest code waits with {} at {:08X} ({}): {} places translated so far",
                     names[hint], pc, is_thumb ? "Thumb" : "ARM", count);
        }
    }
#endif

    ARM_Dynarmic& parent;
    Kernel::SVCContext svc_context;
    Memory::MemorySystem& memory;
};

/// The title's code cache as one core's recompilers see it. The code they produce refers to
/// that core's coprocessor state by address; here those addresses become positions in the
/// state, which mean the same for every core and in every run.
class DynarmicCodeCache final : public Dynarmic::CodeCache {
public:
    explicit DynarmicCodeCache(JitCodeCache& store_, const CP15State& cp15_state)
        : store{store_}, cp15_base{reinterpret_cast<u64>(&cp15_state)} {}

    std::span<const std::byte> Lookup(std::uint64_t location, std::size_t index) override {
        return store.Lookup(location, index);
    }

    void Store(std::uint64_t location, std::span<const std::byte> block) override {
        store.Store(location, block);
    }

    std::optional<std::uint64_t> PointerToId(std::uint64_t pointer) override {
        if (pointer < cp15_base || pointer - cp15_base >= sizeof(CP15State)) {
            return std::nullopt;
        }
        return pointer - cp15_base;
    }

    std::optional<std::uint64_t> IdToPointer(std::uint64_t id) override {
        if (id >= sizeof(CP15State)) {
            return std::nullopt;
        }
        return cp15_base + id;
    }

private:
    JitCodeCache& store;
    u64 cp15_base;
};

ARM_Dynarmic::ARM_Dynarmic(Core::System& system_, Memory::MemorySystem& memory_, u32 core_id_,
                           std::shared_ptr<Core::Timing::Timer> timer_,
                           Core::ExclusiveMonitor& exclusive_monitor_)
    : ARM_Interface(core_id_, timer_), system(system_), memory(memory_),
      cb(std::make_unique<DynarmicUserCallbacks>(*this)),
      exclusive_monitor{dynamic_cast<Core::DynarmicExclusiveMonitor&>(exclusive_monitor_)} {
    if (auto page_table = memory.GetCurrentPageTable()) {
        SetPageTable(page_table);
    }
}

ARM_Dynarmic::~ARM_Dynarmic() = default;

MICROPROFILE_DEFINE(ARM_Jit, "ARM JIT", "ARM JIT", MP_RGB(255, 64, 64));

void ARM_Dynarmic::Run() {
    // (Asked without a copy of the shared pointer: that was two counted steps for every run)
    ASSERT(memory.IsCurrentPageTable(current_page_table));
    MICROPROFILE_SCOPE(ARM_Jit);
    CITRA_TRACE_SCOPE_DETAIL("ARM::Run");
    if (break_flag) [[unlikely]] {
        return;
    }

#ifdef CITRA_ENABLE_TRACE_MARKERS
    cb->timing = cb->run_calls % DynarmicUserCallbacks::TIMED_RUNS == 0;
    const u64 host_before = cb->timing ? DynarmicUserCallbacks::HostTicks() : 0;
    const u64 guest_before = GetTimer().GetTicks();
    const u32 halted = static_cast<u32>(jit->Run());
    if (cb->timing) {
        cb->run_host_ticks += DynarmicUserCallbacks::HostTicks() - host_before;
        cb->timed_runs++;
        cb->timing = false;
    }
    cb->run_guest_ticks += GetTimer().GetTicks() - guest_before;
    cb->run_calls++;
    if (const s64 left = GetTimer().GetDowncount(); left > 0) {
        cb->runs_with_time_left++;
        cb->time_left += static_cast<u64>(left);
        if (halted == 0) {
            cb->runs_left_unhalted++;
        }
    }
    if (halted != 0) {
        cb->runs_halted++;
        for (u32 bits = halted; bits != 0; bits &= bits - 1) {
            cb->runs_halted_by[static_cast<std::size_t>(std::countr_zero(bits))]++;
        }
    }
#else
    jit->Run();
#endif
#ifdef CITRA_ENABLE_TRACE_MARKERS
    // A write into the stretch watched for a test (Memory::MemorySystem::SetDebugWatch) stopped
    // the recompiler: its registers are the program's again, near the store
    VAddr address;
    u32 value;
    if (memory.TakeDebugWatchHit(address, value)) {
        const auto& regs = jit->Regs();
        // Return addresses on the stack: words in the code whose instruction before is a call
        std::string calls;
        const auto process = system.Kernel().GetCurrentProcess();
        if (process && process->codeset) {
            const VAddr code_start = process->codeset->CodeSegment().addr;
            const VAddr code_end = code_start + process->codeset->CodeSegment().size;
            for (u32 i = 0, found = 0; i < 160 && found < 14; i++) {
                const VAddr at = regs[13] + 4 * i;
                if (!memory.IsValidVirtualAddress(*process, at)) {
                    break;
                }
                const u32 word = memory.Read32(at);
                if (word < code_start + 4 || word >= code_end || (word & 3) != 0) {
                    continue;
                }
                const u32 before = memory.Read32(word - 4);
                const bool is_call = (before & 0x0F000000) == 0x0B000000 ||
                                     (before & 0xFE000000) == 0xFA000000 ||
                                     (before & 0x0FFFFFF0) == 0x012FFF30;
                if (is_call) {
                    calls += fmt::format(" {:08X}", word);
                    found++;
                }
            }
        }
        LOG_INFO(Core_ARM11,
                 "Watched write {:08X} = {:08X}: stopped at pc {:08X} lr {:08X} sp {:08X} r0 {:08X} "
                 "r1 {:08X} r2 {:08X} r3 {:08X} r4 {:08X} r5 {:08X}; calls on the stack:{}",
                 address, value, regs[15], regs[14], regs[13], regs[0], regs[1], regs[2], regs[3],
                 regs[4], regs[5], calls);
    }
#endif
}

void ARM_Dynarmic::Step() {
    if (break_flag) [[unlikely]] {
        return;
    }

    jit->Step();
}

void ARM_Dynarmic::SetPC(u32 pc) {
    if (jit) {
        jit->Regs()[15] = pc;
    }
}

u32 ARM_Dynarmic::GetPC() const {
    return jit ? jit->Regs()[15] : 0;
}

u32 ARM_Dynarmic::GetReg(int index) const {
    return jit ? jit->Regs()[index] : 0;
}

void ARM_Dynarmic::SetReg(int index, u32 value) {
    if (jit) {
        jit->Regs()[index] = value;
    }
}

u32 ARM_Dynarmic::GetVFPReg(int index) const {
    return jit ? jit->ExtRegs()[index] : 0;
}

void ARM_Dynarmic::SetVFPReg(int index, u32 value) {
    if (jit) {
        jit->ExtRegs()[index] = value;
    }
}

u32 ARM_Dynarmic::GetVFPSystemReg(VFPSystemRegister reg) const {
    switch (reg) {
    case VFP_FPSCR:
        return jit ? jit->Fpscr() : 0;
    case VFP_FPEXC:
        return fpexc;
    default:
        UNREACHABLE_MSG("Unknown VFP system register: {}", reg);
    }

    return UINT_MAX;
}

void ARM_Dynarmic::SetVFPSystemReg(VFPSystemRegister reg, u32 value) {
    switch (reg) {
    case VFP_FPSCR:
        if (jit) {
            jit->SetFpscr(value);
        }
        return;
    case VFP_FPEXC:
        fpexc = value;
        return;
    default:
        UNREACHABLE_MSG("Unknown VFP system register: {}", reg);
    }
}

u32 ARM_Dynarmic::GetCPSR() const {
    return jit ? jit->Cpsr() : 0;
}

void ARM_Dynarmic::SetCPSR(u32 cpsr) {
    if (jit) {
        jit->SetCpsr(cpsr);
    }
}

u32 ARM_Dynarmic::GetCP15Register(CP15Register reg) const {
    switch (reg) {
    case CP15_THREAD_UPRW:
        return cp15_state.cp15_thread_uprw;
    case CP15_THREAD_URO:
        return cp15_state.cp15_thread_uro;
    default:
        UNREACHABLE_MSG("Unknown CP15 register: {}", reg);
    }

    return 0;
}

void ARM_Dynarmic::SetCP15Register(CP15Register reg, u32 value) {
    switch (reg) {
    case CP15_THREAD_UPRW:
        cp15_state.cp15_thread_uprw = value;
        return;
    case CP15_THREAD_URO:
        cp15_state.cp15_thread_uro = value;
        return;
    default:
        UNREACHABLE_MSG("Unknown CP15 register: {}", reg);
    }
}

void ARM_Dynarmic::SaveContext(ThreadContext& ctx) {
    ctx.cpu_registers = jit->Regs();
    ctx.cpsr = jit->Cpsr();
    ctx.fpu_registers = jit->ExtRegs();
    ctx.fpscr = jit->Fpscr();
    ctx.fpexc = fpexc;
}

void ARM_Dynarmic::LoadContext(const ThreadContext& ctx) {
    jit->Regs() = ctx.cpu_registers;
    jit->SetCpsr(ctx.cpsr);
    jit->ExtRegs() = ctx.fpu_registers;
    jit->SetFpscr(ctx.fpscr);
    fpexc = ctx.fpexc;
}

void ARM_Dynarmic::PrepareReschedule() {
    if (jit && jit->IsExecuting()) {
        jit->HaltExecution();
    }
}

void ARM_Dynarmic::ClearInstructionCache() {
    for (const auto& j : jits) {
        j.second->ClearCache();
    }
}

void ARM_Dynarmic::InvalidateCacheRange(u32 start_address, std::size_t length) {
    if (jit) {
        jit->InvalidateCacheRange(start_address, length);
    }
}

void ARM_Dynarmic::DumpBlockLocations(std::FILE* out) const {
    for (const auto& [page_table, table_jit] : jits) {
        for (const Dynarmic::A32::Jit::BlockLocation& block : table_jit->GetBlockLocations()) {
            fmt::print(out, "{:x} {:x} {:x} {:x}\n", GetID(), block.host_address, block.host_size,
                       block.location);
        }
    }
}

void ARM_Dynarmic::DumpRecompiledCode(std::FILE* out) const {
    const auto write = [out](const auto& value) { std::fwrite(&value, sizeof(value), 1, out); };
    for (const auto& [page_table, table_jit] : jits) {
        for (const Dynarmic::A32::Jit::BlockLocation& block : table_jit->GetBlockLocations()) {
            write(u32{0x4B4C4252}); // "RBLK"
            write(static_cast<u32>(GetID()));
            write(static_cast<u64>(block.host_address));
            write(static_cast<u64>(block.location));
            write(static_cast<u32>(block.host_size));
            write(static_cast<u32>(block.instruction_offsets.size()));
            for (const auto& [offset, pc] : block.instruction_offsets) {
                write(static_cast<u32>(offset));
                write(static_cast<u32>(pc));
            }
            std::fwrite(reinterpret_cast<const void*>(block.host_address), 1, block.host_size, out);
        }
    }
}

void ARM_Dynarmic::ClearExclusiveState() {
    if (jit) {
        jit->ClearExclusiveState();
    }
}

std::shared_ptr<Memory::PageTable> ARM_Dynarmic::GetPageTable() const {
    return current_page_table;
}

void ARM_Dynarmic::SetPageTable(const std::shared_ptr<Memory::PageTable>& page_table) {
    // An idle core with no process mapped never executes guest code; defer JIT creation until a
    // real page table is installed instead of allocating throwaway code caches during Init/load.
    if (!page_table) {
        current_page_table = nullptr;
        jit = nullptr;
        return;
    }
    // The table that is set already means the same recompiler with the registers it has:
    // nothing to save, look up and load back. This is called at every switch between the
    // emulated cores, which mostly run threads of one process.
    if (jit != nullptr && current_page_table == page_table) {
        return;
    }
    current_page_table = page_table;
    ThreadContext ctx{};
    if (jit) {
        SaveContext(ctx);
    }

    auto iter = jits.find(current_page_table);
    if (iter != jits.end()) {
        jit = iter->second.get();
        LoadContext(ctx);
        return;
    }

    auto new_jit = MakeJit();
    jit = new_jit.get();
    LoadContext(ctx);
    jits.emplace(current_page_table, std::move(new_jit));
}

bool ARM_Dynarmic::SyncRunAheadJitMode(bool enable) {
    if (jit_built_for_run_ahead == enable) {
        return false;
    }
    jit_built_for_run_ahead = enable;
    if (jits.empty()) {
        return false;
    }
    ThreadContext ctx{};
    const bool had_active_jit = (jit != nullptr);
    if (had_active_jit) {
        SaveContext(ctx);
    }
    jit = nullptr;
    jits.clear();
    if (had_active_jit && current_page_table) {
        auto new_jit = MakeJit();
        jit = new_jit.get();
        LoadContext(ctx);
        jits.emplace(current_page_table, std::move(new_jit));
    }
    return true;
}

void ARM_Dynarmic::ServeBreak([[maybe_unused]] int signal) {
#ifdef ENABLE_GDBSTUB
    GDBStub::Break(signal);
#endif
}

std::unique_ptr<Dynarmic::A32::Jit> ARM_Dynarmic::MakeJit() {
    Dynarmic::A32::UserConfig config;
    config.callbacks = cb.get();
    const bool run_ahead_enabled = Settings::values.run_ahead_frames.GetValue() > 0;
    jit_built_for_run_ahead = run_ahead_enabled;
    if (!run_ahead_enabled && !code_cache) {
        if (JitCodeCache* const store = system.GetJitCodeCache()) {
            code_cache = std::make_unique<DynarmicCodeCache>(*store, cp15_state);
        }
    }
    config.code_cache = run_ahead_enabled ? nullptr : code_cache.get();
    if ((Common::TraceMarkers::Experiments3() & Common::TraceMarkers::CountGuestInstructions) != 0)
        [[unlikely]] {
        // The stored code counts time as it was made to
        config.code_cache = nullptr;
    }
    if (current_page_table) {
        // Host MMU access, if it is in use: an access goes straight to the address in the
        // host's view of the address space, and where that faults (nothing of the emulated
        // system's memory is there) the block is made again with a look into the page table
        // for that access. When Run-Ahead is enabled, leave config.page_table null alongside
        // fastmem so rare fallback stores go through MemoryWrite* (which logs dirty pages)
        // instead of writing directly to SharedBacking and bypassing AddressSpaceView PROT_READ.
        if (u8* const view = current_page_table->pointers.HostView()) {
            config.fastmem_pointer = reinterpret_cast<std::uintptr_t>(view);
            config.fastmem_guard_size = current_page_table->pointers.HostViewGuard();
            config.page_access = current_page_table->pointers.HostViewAccess();
            if (!run_ahead_enabled) {
                config.page_table = &current_page_table->GetPointerArray();
            }
        } else {
            config.page_table = &current_page_table->GetPointerArray();
        }
    }
    config.coprocessors[15] = std::make_shared<DynarmicCP15>(cp15_state);
    config.define_unpredictable_behaviour = true;

    // FastDispatch stays enabled in the recompiler's dispatcher.

    // Where the guest's registers are while its code runs: in the host's, unless the
    // profiling switch asks for the state in memory as it used to be
    config.pin_guest_registers =
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::GuestRegistersInMemory) == 0;
    config.write_into_guest_registers =
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::GuestRegisterMoves) == 0;
    config.fold_conditional_branches =
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::LoneConditionalBranches) == 0;
    config.guest_flags_in_host_flags =
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::GuestFlagsInMemory) == 0;
    config.fp_status_in_host =
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::FpStatusInMemory) == 0;
    config.fp_registers_through_general =
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::FpRegistersThroughFp) == 0;
    config.look_up_blocks_in_place =
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::ReturnPredictionList) == 0;
    config.pin_guest_fp_registers = (Common::TraceMarkers::Experiments3() &
                                     Common::TraceMarkers::GuestFpRegistersInMemory) == 0;
    config.conditional_instructions_in_blocks =
        (Common::TraceMarkers::Experiments3() &
         Common::TraceMarkers::ConditionalInstructionsSplitBlocks) == 0;
    // Loads of constants next to the code are folded as constants.
    fold_read_only_loads = true;
    config.fold_read_only_loads = fold_read_only_loads;
    config.share_host_addresses =
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::ShareHostAddresses) != 0;
#ifdef CITRA_ENABLE_TRACE_MARKERS
    // Profiling builds: a watched write stops the program at the end of the block of its store:
    // every block goes back to the dispatcher, which looks for a stop (stored code has its blocks
    // linked). With the legacy translator.
    if ((Common::TraceMarkers::Experiments5() & Common::TraceMarkers::PreciseMemoryHalts) != 0) {
        config.optimizations &= ~(Dynarmic::OptimizationFlag::BlockLinking |
                                  Dynarmic::OptimizationFlag::ReturnStackBuffer |
                                  Dynarmic::OptimizationFlag::FastDispatch);
        config.look_up_blocks_in_place = false;
        config.code_cache = nullptr;
    }
#endif

#if CITRA_ARCH(arm64) && defined(__linux__)
    config.translate_directly = true;
    config.direct_translation_without =
        (Common::TraceMarkers::Experiments4() & Common::TraceMarkers::TranslationWithout) / 256;
    if (AheadTranslation* const ahead = system.GetAheadTranslation();
        ahead && config.translate_directly && !run_ahead_enabled) {
        config.translated_ahead = &ahead->Translated();
    }
#ifdef CITRA_ENABLE_TRACE_MARKERS
    // Profiling builds, for finding a fault in code translated ahead: `debug.azahar.ahead_take`
    // = "FIRST-LAST" (hex) takes only pieces whose entry lies there, "alone" none along with
    // the one asked for, "FIRST-LAST alone" both. Read when a game's recompiler is made.
    if (const auto take = Common::Diagnostics::Property("debug.azahar.ahead_take");
        take && !take->empty()) {
        config.ahead_take_alone = take->find("alone") != std::string::npos;
        config.ahead_verify = take->find("verify") != std::string::npos;
        if (const std::size_t dash = take->find('-'); dash != std::string::npos) {
            config.ahead_take_first =
                static_cast<u32>(std::strtoul(take->substr(0, dash).c_str(), nullptr, 16));
            config.ahead_take_last =
                static_cast<u32>(std::strtoul(take->substr(dash + 1).c_str(), nullptr, 16));
        }
        LOG_INFO(Core_ARM11, "Code translated ahead taken from {:08X} to {:08X}{}{}",
                 config.ahead_take_first, config.ahead_take_last,
                 config.ahead_take_alone ? ", none along" : "",
                 config.ahead_verify ? ", each translated again to compare" : "");
    }
#endif
#endif

    // A table of code by address is 16 GiB of address space, and a recompiler can have three on
    // every core. The HOME Menu, the applets and the system modules, which do little, do without:
    // a game, the HOME Menu and an applet (the friend list over a game) did not fit in the 512 GiB
    // of a host with 39-bit addresses.
    if (current_page_table) {
        for (const auto& process : system.Kernel().GetProcessList()) {
            if (process->vm_manager.page_table != current_page_table || !process->codeset) {
                continue;
            }
            const u32 category = static_cast<u32>(process->codeset->program_id >> 32);
            if (category == 0x00040030 || category == 0x00040130) {
                config.tables_of_code_by_address = false;
            }
            break;
        }
    }

    // Multi-process state
    config.processor_id = GetID();
    config.global_monitor = &exclusive_monitor.monitor;

    return std::make_unique<Dynarmic::A32::Jit>(config);
}

} // namespace Core
