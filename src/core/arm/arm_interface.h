// Copyright 2014-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <cstddef>
#include <cstdio>
#include <memory>
#include <boost/serialization/binary_object.hpp>
#include <boost/serialization/shared_ptr.hpp>
#include <boost/serialization/split_member.hpp>
#include <boost/serialization/version.hpp>
#include "common/common_types.h"
#include "core/arm/skyeye_common/arm_regformat.h"
#include "core/arm/skyeye_common/vfp/asm_vfp.h"
#include "core/core_timing.h"
#include "core/memory.h"
#include "core/run_ahead_archive.h"

namespace Memory {
struct PageTable;
};

namespace Core {

/// Generic ARM11 CPU interface
class ARM_Interface : NonCopyable {
public:
    explicit ARM_Interface(u32 id, std::shared_ptr<Core::Timing::Timer> timer)
        : timer(timer), id(id) {};
    virtual ~ARM_Interface() {}

    struct ThreadContext {
        u32 GetStackPointer() const {
            return cpu_registers[13];
        }
        void SetStackPointer(u32 value) {
            cpu_registers[13] = value;
        }

        u32 GetLinkRegister() const {
            return cpu_registers[14];
        }
        void SetLinkRegister(u32 value) {
            cpu_registers[14] = value;
        }

        u32 GetProgramCounter() const {
            return cpu_registers[15];
        }
        void SetProgramCounter(u32 value) {
            cpu_registers[15] = value;
        }

        std::array<u32, 16> cpu_registers{};
        u32 cpsr{};
        std::array<u32, 64> fpu_registers{};
        u32 fpscr{};
        u32 fpexc{};

    private:
        friend class boost::serialization::access;

        template <class Archive>
        void serialize(Archive& ar, const unsigned int file_version) {
            if (file_version >= 2) {
                ar& boost::serialization::make_binary_object(cpu_registers.data(),
                                                             sizeof(cpu_registers));
                ar& boost::serialization::make_binary_object(fpu_registers.data(),
                                                             sizeof(fpu_registers));
                ar & cpsr;
                ar & fpscr;
                ar & fpexc;
                return;
            }
            ar & cpu_registers;
            ar & fpu_registers;
            ar & cpsr;
            ar & fpscr;
            ar & fpexc;
        }
    };

    /// Runs the CPU until an event happens
    virtual void Run() = 0;

    /// Step CPU by one instruction
    virtual void Step() = 0;

    /// Clear all instruction cache
    virtual void ClearInstructionCache() = 0;

    /**
     * Invalidate the code cache at a range of addresses.
     * @param start_address The starting address of the range to invalidate.
     * @param length The length (in bytes) of the range to invalidate.
     */
    virtual void InvalidateCacheRange(u32 start_address, std::size_t length) = 0;

    /**
     * For profiling: writes a line for each block of recompiled code, with the number of this
     * core, the address and the size of the block's host code and its location (the address
     * in the game in the low 32 bits), all in hexadecimal. Nothing without a recompiler.
     */
    virtual void DumpBlockLocations([[maybe_unused]] std::FILE* out) const {}

    /**
     * For profiling: writes the blocks' host code, each with what DumpBlockLocations says of it
     * and, where that is known, where the code of each of the game's instructions begins.
     * Nothing without a recompiler.
     */
    virtual void DumpRecompiledCode([[maybe_unused]] std::FILE* out) const {}

    /// Clears the exclusive monitor's state.
    virtual void ClearExclusiveState() = 0;

    /// Notify CPU emulation that page tables have changed
    virtual void SetPageTable(const std::shared_ptr<Memory::PageTable>& page_table) = 0;

    /// Notify CPU emulation that a page table is gone with its process, so that what was kept
    /// for it can go too
    virtual void ForgetPageTable(const std::shared_ptr<Memory::PageTable>& /*page_table*/) {}

    /// Rebuilds JIT state if Run-Ahead was toggled on/off live while a game is already running so
    /// fastmem fallback blocks never bypass AddressSpaceView write protection.
    /// Returns true if an active JIT instance was rebuilt and needs a warm-up frame.
    virtual bool SyncRunAheadJitMode(bool /*enable*/) {
        return false;
    }

    /**
     * Set the Program Counter to an address
     * @param addr Address to set PC to
     */
    virtual void SetPC(u32 addr) = 0;

    /**
     * Get the current Program Counter
     * @return Returns current PC
     */
    virtual u32 GetPC() const = 0;

    /**
     * Get an ARM register
     * @param index Register index (0-15)
     * @return Returns the value in the register
     */
    virtual u32 GetReg(int index) const = 0;

    /**
     * Set an ARM register
     * @param index Register index (0-15)
     * @param value Value to set register to
     */
    virtual void SetReg(int index, u32 value) = 0;

    /**
     * Gets the value of a VFP register
     * @param index Register index (0-31)
     * @return Returns the value in the register
     */
    virtual u32 GetVFPReg(int index) const = 0;

    /**
     * Sets a VFP register to the given value
     * @param index Register index (0-31)
     * @param value Value to set register to
     */
    virtual void SetVFPReg(int index, u32 value) = 0;

    /**
     * Gets the current value within a given VFP system register
     * @param reg The VFP system register
     * @return The value within the VFP system register
     */
    virtual u32 GetVFPSystemReg(VFPSystemRegister reg) const = 0;

    /**
     * Sets the VFP system register to the given value
     * @param reg   The VFP system register
     * @param value Value to set the VFP system register to
     */
    virtual void SetVFPSystemReg(VFPSystemRegister reg, u32 value) = 0;

    /**
     * Get the current CPSR register
     * @return Returns the value of the CPSR register
     */
    virtual u32 GetCPSR() const = 0;

    /**
     * Set the current CPSR register
     * @param cpsr Value to set CPSR to
     */
    virtual void SetCPSR(u32 cpsr) = 0;

    /**
     * Gets the value stored in a CP15 register.
     * @param reg The CP15 register to retrieve the value from.
     * @return the value stored in the given CP15 register.
     */
    virtual u32 GetCP15Register(CP15Register reg) const = 0;

    /**
     * Stores the given value into the indicated CP15 register.
     * @param reg   The CP15 register to store the value into.
     * @param value The value to store into the CP15 register.
     */
    virtual void SetCP15Register(CP15Register reg, u32 value) = 0;

    /**
     * Saves the current CPU context
     * @param ctx Thread context to save
     */
    virtual void SaveContext(ThreadContext& ctx) = 0;

    /**
     * Loads a CPU context
     * @param ctx Thread context to load
     */
    virtual void LoadContext(const ThreadContext& ctx) = 0;

    /// Prepare core for thread reschedule (if needed to correctly handle state)
    virtual void PrepareReschedule() = 0;

    /**
     * Whether the backend allows to break with single instruction accuracy
     * when Run() is used. If false is returned, the user should expect
     * innaccuracies with memory watchpoints access exceptions.
     */
    virtual bool HasSingleInstructionBreakAccuracy() = 0;

    Core::Timing::Timer& GetTimer() {
        return *timer;
    }

    const Core::Timing::Timer& GetTimer() const {
        return *timer;
    }

    /// For a core that another runs for (Core::ARM_Native's JIT): it counts on that one's timer,
    /// which loading a save state replaces
    void ShareTimer(const std::shared_ptr<Core::Timing::Timer>& other) {
        timer = other;
    }

    const std::shared_ptr<Core::Timing::Timer>& GetTimerPointer() const {
        return timer;
    }

    u32 GetID() const {
        return id;
    }

    /**
     * Sets the core to not being runnable until its break condition is handled.
     */
    void SetBreakFlag() {
        break_flag = true;
    }

    /*
     * Sets the core being runnable after its break condition was handled.
     */
    void ClearBreakFlag() {
        break_flag = false;
    }

    /// Flat binary Run-Ahead checkpoint save/restore (preserves JIT code cache and Timer object).
    void SaveRunAheadState(RunAheadWriter& w) const {
        struct FlatState {
            u32 id;
            u32 pt_idx;
            std::array<u32, 15> gpr;
            u32 pc;
            u32 cpsr;
            std::array<u32, 64> vfp;
            u32 fpscr;
            u32 fpexc;
            u32 cp15_uprw;
            u32 cp15_uro;
            u8 break_flag;
        } state{};
        state.id = id;
        state.pt_idx = Memory::MemorySystem::ActivePreservedPageTableIndex(GetPageTable());
        for (int i = 0; i < 15; ++i) {
            state.gpr[i] = GetReg(i);
        }
        state.pc = GetPC();
        state.cpsr = GetCPSR();
        for (int i = 0; i < 64; ++i) {
            state.vfp[i] = GetVFPReg(i);
        }
        state.fpscr = GetVFPSystemReg(VFP_FPSCR);
        state.fpexc = GetVFPSystemReg(VFP_FPEXC);
        state.cp15_uprw = GetCP15Register(CP15_THREAD_UPRW);
        state.cp15_uro = GetCP15Register(CP15_THREAD_URO);
        state.break_flag = break_flag ? 1u : 0u;
        w.WritePod(state);
    }

    bool LoadRunAheadState(RunAheadReader& r) {
        struct FlatState {
            u32 id;
            u32 pt_idx;
            std::array<u32, 15> gpr;
            u32 pc;
            u32 cpsr;
            std::array<u32, 64> vfp;
            u32 fpscr;
            u32 fpexc;
            u32 cp15_uprw;
            u32 cp15_uro;
            u8 break_flag;
        } state{};
        if (!r.ReadPod(state)) {
            return false;
        }
        id = state.id;
        break_flag = state.break_flag != 0;
        SetPageTable(Memory::MemorySystem::ActivePreservedPageTable(state.pt_idx));
        for (int i = 0; i < 15; ++i) {
            SetReg(i, state.gpr[i]);
        }
        SetPC(state.pc);
        SetCPSR(state.cpsr);
        for (int i = 0; i < 64; ++i) {
            SetVFPReg(i, state.vfp[i]);
        }
        SetVFPSystemReg(VFP_FPSCR, state.fpscr);
        SetVFPSystemReg(VFP_FPEXC, state.fpexc);
        SetCP15Register(CP15_THREAD_UPRW, state.cp15_uprw);
        SetCP15Register(CP15_THREAD_URO, state.cp15_uro);
        return true;
    }

protected:
    // This us used for serialization. Returning nullptr is valid if page tables are not used.
    virtual std::shared_ptr<Memory::PageTable> GetPageTable() const = 0;

    std::shared_ptr<Core::Timing::Timer> timer;

    bool break_flag{};

private:
    u32 id;

    friend class boost::serialization::access;

    template <class Archive>
    void save(Archive& ar, const unsigned int file_version) const {
        ar << timer;
        ar << id;
        ar << break_flag;
        const auto page_table = GetPageTable();
        ar << page_table;
        for (int i = 0; i < 15; i++) {
            const auto r = GetReg(i);
            ar << r;
        }
        const auto pc = GetPC();
        ar << pc;
        const auto cpsr = GetCPSR();
        ar << cpsr;
        for (int i = 0; i < 64; i++) {
            const auto r = GetVFPReg(i);
            ar << r;
        }
        for (std::size_t i = 0; i < VFPSystemRegister::VFP_SYSTEM_REGISTER_COUNT; i++) {
            const auto reg = static_cast<VFPSystemRegister>(i);
            u32 r = 0;
            switch (reg) {
            case VFP_FPSCR:
            case VFP_FPEXC:
                r = GetVFPSystemReg(reg);
            default:
                break;
            }
            ar << r;
        }
        for (std::size_t i = 0; i < CP15Register::CP15_REGISTER_COUNT; i++) {
            const auto reg = static_cast<CP15Register>(i);
            u32 r = 0;
            switch (reg) {
            case CP15_THREAD_UPRW:
            case CP15_THREAD_URO:
                r = GetCP15Register(reg);
            default:
                break;
            }
            ar << r;
        }
    }

    template <class Archive>
    void load(Archive& ar, const unsigned int file_version) {
        ClearInstructionCache();
        ar >> timer;
        ar >> id;
        ar >> break_flag;
        std::shared_ptr<Memory::PageTable> page_table{};
        ar >> page_table;
        SetPageTable(page_table);
        u32 r;
        for (int i = 0; i < 15; i++) {
            ar >> r;
            SetReg(i, r);
        }
        ar >> r;
        SetPC(r);
        ar >> r;
        SetCPSR(r);
        for (int i = 0; i < 64; i++) {
            ar >> r;
            SetVFPReg(i, r);
        }
        for (std::size_t i = 0; i < VFPSystemRegister::VFP_SYSTEM_REGISTER_COUNT; i++) {
            ar >> r;
            const auto reg = static_cast<VFPSystemRegister>(i);
            switch (reg) {
            case VFP_FPSCR:
            case VFP_FPEXC:
                SetVFPSystemReg(reg, r);
            default:
                break;
            }
        }
        for (std::size_t i = 0; i < CP15Register::CP15_REGISTER_COUNT; i++) {
            ar >> r;
            const auto reg = static_cast<CP15Register>(i);
            switch (reg) {
            case CP15_THREAD_UPRW:
            case CP15_THREAD_URO:
                SetCP15Register(reg, r);
            default:
                break;
            }
        }
    }

    BOOST_SERIALIZATION_SPLIT_MEMBER()
};

} // namespace Core

BOOST_CLASS_VERSION(Core::ARM_Interface, 1)
BOOST_CLASS_VERSION(Core::ARM_Interface::ThreadContext, 2)
