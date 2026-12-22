// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <utility>
#include <vector>
#include "common/common_types.h"
#include "video_core/pica/regs_internal.h"

namespace Memory {
class MemorySystem;
}

namespace Pica {

/**
 * Isolated zero-cost command-list hand-over scanner and called-list copy tracker.
 *
 * At hand-over on the emulation thread, walks a command list's jumps and copies any called
 * sub-lists before the guest can overwrite them (optionally also telling MemorySystem which
 * vertex/index buffers draws will read). On the decoder thread, hands those copies back in order.
 */
class ListHandover {
public:
    /// A list another list jumps to, as it was when the first was handed over.
    struct CalledListCopy {
        PAddr addr;
        u32 size;
        /// Where its bytes begin among the bytes taken along.
        u32 offset;
    };

    /// Registers tracked across handed-over lists so jump targets, draw reads, and render targets
    /// can be followed without touching the decoder thread's live registers.
    struct ListScanState {
        enum : u32 { IrqRequest, IrqCompare, IrqAutostop, Size0, Size1, Addr0, Addr1, Count };
        std::array<u32, Count> regs{};
        /// First VERTEX_REGS registers of PipelineRegs (attributes, loaders, index array, draw triggers).
        static constexpr u32 VERTEX_REGS = 0x30;
        std::array<u32, VERTEX_REGS> vertex{};
        /// Draws followed so far, for whoever follows to take.
        u32 draws_followed{};
        /// Framebuffer format/address/dims registers (always followed).
        enum : u32 { FbDepthFormat, FbColorFormat, FbDepthAddr, FbColorAddr, FbDims, FbCount };
        std::array<u32, FbCount> framebuffer{};
    };

    /// Counters for called lists decoded from copies vs. fallen back to guest memory.
    struct CalledListFigures {
        u32 from_copy;
        u32 rewritten;
        u32 past_the_copies;
        u32 another_list;
    };

    /// Extra slack bytes copied after a list so commands with oversized extra_data_length read
    /// safely from the copy buffer just as on console.
    static constexpr u32 LIST_SLACK = 260 * sizeof(u32);

    /// Captures scan state from live PICA internal registers (only when no list is being decoded).
    [[nodiscard]] static ListScanState ScanStateFrom(const RegsInternal& regs);

    /// Walks `bytes[0..size)` following jumps and collecting copies of called lists, draw reads,
    /// and framebuffer targets.
    static bool TakeCalledLists(Memory::MemorySystem& memory, const u8* bytes, u32 size,
                                u32 readable, ListScanState& state, bool follow_draws,
                                std::vector<CalledListCopy>& lists, std::vector<u8>& taken,
                                std::vector<std::pair<PAddr, u32>>* targets = nullptr);

    void UseCommandListCopy(const u8* copy) noexcept {
        list_copy = copy;
    }

    const u8* TakeCommandListCopy() noexcept {
        return std::exchange(list_copy, nullptr);
    }

    void ClearCommandListCopy() noexcept {
        list_copy = nullptr;
    }

    void UseCalledLists(const std::vector<CalledListCopy>* lists, const u8* bytes) noexcept {
        called_lists = lists;
        called_bytes = bytes;
        called_next = 0;
    }

    [[nodiscard]] std::size_t NextCalledIndex() const noexcept {
        return called_next;
    }

    void SetNextCalledIndex(std::size_t index) noexcept {
        called_next = index;
    }

    void SetRunAheadSuppressed(bool suppressed) noexcept {
        run_ahead_suppressed = suppressed;
    }

    /// Returns the handed-over copy of a jumped-to list if it matches, or nullptr.
    const u8* TakenCalledList(Memory::MemorySystem& memory, PAddr addr, u32 size);

    CalledListFigures TakeFigures() noexcept {
        return {called_from_copy.exchange(0, std::memory_order_relaxed),
                called_rewritten.exchange(0, std::memory_order_relaxed),
                called_past_copies.exchange(0, std::memory_order_relaxed),
                called_another.exchange(0, std::memory_order_relaxed)};
    }

private:
    const u8* list_copy{};
    const std::vector<CalledListCopy>* called_lists{};
    const u8* called_bytes{};
    std::size_t called_next{};
    bool run_ahead_suppressed{false};
    std::atomic<u32> called_from_copy{};
    std::atomic<u32> called_rewritten{};
    std::atomic<u32> called_past_copies{};
    std::atomic<u32> called_another{};
};

} // namespace Pica
