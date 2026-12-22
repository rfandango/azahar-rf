// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// A command list at the moment the game hands it over to the decoder thread: what it reads
// found by following its registers, and the lists it calls taken along. Part of PicaCore
// (pica_core.h).

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <nihstro/shader_bytecode.h>
#include "common/arch.h"
#include "common/archives.h"
#include "common/checked.h"
#include "common/diagnostics.h"
#include "common/file_util.h"
#include "common/hash.h"
#include "common/hitch_tracker.h"
#include "common/math_util.h"
#include "common/microprofile.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/trace_markers.h"
#include "core/core.h"
#include "core/memory.h"
#include "video_core/debug_utils/debug_utils.h"
#include "video_core/frame_state_dump.h"
#include "video_core/pica/output_vertex.h"
#include "video_core/pica/pica_core.h"
#include "video_core/pica/pica_core_internal.h"
#include "video_core/pica/used_of_light.h"
#include "video_core/pica/vertex_loader.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/shader/debug_data.h"
#include "video_core/shader/shader.h"
#include "video_core/shader/shader_interpreter.h"
#include "video_core/work_rules.h"

namespace Pica {

using namespace DebugUtils;

namespace {

/// The first of the two registers that start a jump, among the places of SCAN_SLOTS
constexpr s8 SCAN_JUMP = static_cast<s8>(PicaCore::ListScanState::Count);
/// And the first of the registers a draw's vertices and indices are found by, which are the
/// first of the pipeline's (ListScanState::vertex), with the register that is
constexpr s8 SCAN_VERTEX = SCAN_JUMP + 2;
constexpr u32 SCAN_VERTEX_FIRST = PICA_REG_INDEX(pipeline);
/// And the first of the registers that say where draws write (ListScanState::framebuffer)
constexpr s8 SCAN_FB = static_cast<s8>(SCAN_VERTEX + PicaCore::ListScanState::VERTEX_REGS);
constexpr std::array<u32, PicaCore::ListScanState::FbCount> SCAN_FB_REGS{
    PICA_REG_INDEX(framebuffer.framebuffer.depth_format),
    PICA_REG_INDEX(framebuffer.framebuffer.color_format),
    PICA_REG_INDEX(framebuffer.framebuffer.depth_buffer_address),
    PICA_REG_INDEX(framebuffer.framebuffer.color_buffer_address),
    PICA_REG_INDEX(framebuffer.framebuffer.color_buffer_address) + 1,
};
static_assert(PICA_REG_INDEX(pipeline.trigger_draw_indexed) <
              SCAN_VERTEX_FIRST + PicaCore::ListScanState::VERTEX_REGS);
static_assert(PICA_REG_INDEX(pipeline.command_buffer.size[0]) >=
              SCAN_VERTEX_FIRST + PicaCore::ListScanState::VERTEX_REGS);

/// For each register what TakeCalledLists has to do with it: -1 nothing, a place in
/// ListScanState::regs for one it follows, SCAN_JUMP and SCAN_JUMP + 1 for the two that start
/// a jump
constexpr std::array<s8, RegsInternal::NUM_REGS> SCAN_SLOTS = [] {
    using State = PicaCore::ListScanState;
    std::array<s8, RegsInternal::NUM_REGS> slots{};
    for (s8& slot : slots) {
        slot = -1;
    }
    slots[PICA_REG_INDEX(irq_request)] = State::IrqRequest;
    slots[PICA_REG_INDEX(irq_compare)] = State::IrqCompare;
    slots[PICA_REG_INDEX(irq_autostop)] = State::IrqAutostop;
    slots[PICA_REG_INDEX(pipeline.command_buffer.size[0])] = State::Size0;
    slots[PICA_REG_INDEX(pipeline.command_buffer.size[0]) + 1] = State::Size1;
    slots[PICA_REG_INDEX(pipeline.command_buffer.addr[0])] = State::Addr0;
    slots[PICA_REG_INDEX(pipeline.command_buffer.addr[0]) + 1] = State::Addr1;
    slots[PICA_REG_INDEX(pipeline.command_buffer.trigger[0])] = SCAN_JUMP;
    slots[PICA_REG_INDEX(pipeline.command_buffer.trigger[0]) + 1] = SCAN_JUMP + 1;
    for (u32 i = 0; i < State::VERTEX_REGS; i++) {
        slots[SCAN_VERTEX_FIRST + i] = static_cast<s8>(SCAN_VERTEX + i);
    }
    for (u32 i = 0; i < State::FbCount; i++) {
        slots[SCAN_FB_REGS[i]] = static_cast<s8>(SCAN_FB + i);
    }
    return slots;
}();

/// Whether any of the registers `low` to `high` is one that says where draws write
constexpr bool RunHasFbSlot(u32 low, u32 high) {
    return low <= SCAN_FB_REGS[PicaCore::ListScanState::FbDims] &&
           high >= SCAN_FB_REGS[PicaCore::ListScanState::FbDepthFormat];
}

/// Whether any of the registers `low` to `high` is one TakeCalledLists has to do with
constexpr bool RunHasScanSlot(u32 low, u32 high) {
    const auto has = [low, high](u32 reg) { return low <= reg && reg <= high; };
    return has(PICA_REG_INDEX(irq_request)) || has(PICA_REG_INDEX(irq_compare)) ||
           has(PICA_REG_INDEX(irq_autostop)) ||
           (low <= PICA_REG_INDEX(pipeline.command_buffer.trigger[0]) + 1 &&
            high >= PICA_REG_INDEX(pipeline.command_buffer.size[0]));
}

/// And whether any of them is one a draw's vertices and indices are found by
constexpr bool RunHasVertexSlot(u32 low, u32 high) {
    return low < SCAN_VERTEX_FIRST + PicaCore::ListScanState::VERTEX_REGS &&
           high >= SCAN_VERTEX_FIRST;
}

/// A draw is about to be found in a list that is handed over: tells the memory system what
/// vertex and index data it reads, which is what LoadVertices and the rasterizers'
/// AnalyzeVertexArray read for it (or more), so that the pages of it the game keeps writing
/// are copied for the list. `words` are the pipeline's first registers as the lists leave
/// them.
void WantDrawReads(Memory::MemorySystem& memory,
                   const std::array<u32, PicaCore::ListScanState::VERTEX_REGS>& words,
                   bool indexed) {
    // Read as the pipeline's own registers are (what lies behind the first of them is not
    // looked at)
    PipelineRegs pipeline;
    std::memcpy(static_cast<void*>(&pipeline), words.data(), sizeof(words));
    const u32 count = pipeline.num_vertices;
    if (count == 0) {
        return;
    }
    const auto& attributes = pipeline.vertex_attributes;
    const PAddr base = attributes.GetPhysicalBaseAddress();
    u32 lowest = pipeline.vertex_offset;
    u32 highest = pipeline.vertex_offset + count - 1;
    if (indexed) {
        const bool index_u16 = static_cast<u32>(pipeline.index_array.format.Value()) != 0;
        const PAddr index_addr = base + pipeline.index_array.offset;
        const u32 index_bytes = count * (index_u16 ? 2 : 1);
        memory.WantCopyOf(index_addr, index_bytes);
        // Which vertices it reads is in the indices. They are looked through only if a
        // volatile page lies where the vertices of some loader can be at all.
        bool any = false;
        for (const auto& loader : attributes.attribute_loaders) {
            any |= loader.component_count != 0 && loader.byte_count != 0 &&
                   memory.HasVolatileIn(base + loader.data_offset, 0x10000 * loader.byte_count);
        }
        if (!any) {
            return;
        }
        const u8* const indices = memory.GetPhysicalPointer(index_addr);
        if (indices == nullptr) {
            // (The decoder draws nothing then)
            return;
        }
        if (memory.PhysicalBytesFrom(index_addr) < index_bytes) {
            // Indices that run out of the memory they are in: any vertex
            lowest = 0;
            highest = 0xFFFF;
        } else if (index_u16) {
            const auto [least, most] = Common::FindMinMax(
                std::span<const u16>{reinterpret_cast<const u16*>(indices), count});
            lowest = least;
            highest = most;
        } else {
            const auto [least, most] = Common::FindMinMax(std::span<const u8>{indices, count});
            lowest = least;
            highest = most;
        }
    }
    for (const auto& loader : attributes.attribute_loaders) {
        if (loader.component_count != 0 && loader.byte_count != 0) {
            memory.WantCopyOf(base + loader.data_offset + lowest * loader.byte_count,
                              (highest - lowest + 1) * loader.byte_count);
        }
    }
}

} // Anonymous namespace

Pica::ListHandover::ListScanState ListHandover::ScanStateFrom(const RegsInternal& regs) {
    const auto& reg = regs.reg_array;
    ListScanState state;
    for (u32 id = 0; id < RegsInternal::NUM_REGS; id++) {
        if (const s8 slot = SCAN_SLOTS[id]; slot >= 0 && slot < SCAN_JUMP) {
            state.regs[slot] = reg[id];
        }
    }
    for (u32 i = 0; i < ListScanState::VERTEX_REGS; i++) {
        state.vertex[i] = reg[SCAN_VERTEX_FIRST + i];
    }
    for (u32 i = 0; i < ListScanState::FbCount; i++) {
        state.framebuffer[i] = reg[SCAN_FB_REGS[i]];
    }
    return state;
}

bool ListHandover::TakeCalledLists(Memory::MemorySystem& memory, const u8* bytes, u32 size,
                                   u32 readable, ListScanState& state, bool follow_draws,
                                   std::vector<CalledListCopy>& lists, std::vector<u8>& taken,
                                   std::vector<std::pair<PAddr, u32>>* targets) {
    // The buffers draws write into as the registers name them now (with sizes that cannot be
    // a buffer's taken as no buffer: the registers may be on the way from one to another)
    const auto note_targets = [&] {
        if (targets == nullptr) {
            return;
        }
        using State = ListScanState;
        const u32 dims = state.framebuffer[State::FbDims];
        const u32 width = dims & 0x7FF;
        const u32 height = ((dims >> 12) & 0x3FF) + 1;
        if (width == 0 || width > 1024 || height > 1024) {
            return;
        }
        constexpr std::array<u32, 8> COLOUR_BYTES{4, 3, 2, 2, 2, 4, 4, 4};
        constexpr std::array<u32, 4> DEPTH_BYTES{2, 2, 3, 4};
        const auto add = [&](u32 location, u32 bytes_per_pixel) {
            const PAddr addr = (location & 0x0FFFFFFF) * 8;
            const u32 span = width * height * bytes_per_pixel;
            if (addr == 0) {
                return;
            }
            for (const auto& [known, known_size] : *targets) {
                if (known == addr && known_size >= span) {
                    return;
                }
            }
            // (More than a frame draws into: the rest are not told)
            if (targets->size() < 32) {
                targets->emplace_back(addr, span);
            }
        };
        add(state.framebuffer[State::FbColorAddr],
            COLOUR_BYTES[(state.framebuffer[State::FbColorFormat] >> 16) & 7]);
        add(state.framebuffer[State::FbDepthAddr],
            DEPTH_BYTES[state.framebuffer[State::FbDepthFormat] & 3]);
    };
    note_targets();

    // More than any game's frame has (Kirby: Planet Robobot jumps some 3000 times a frame).
    // A list that jumps to itself would go on for ever.
    constexpr std::size_t MOST_LISTS = 32768;
    constexpr std::size_t MOST_BYTES = 16 << 20;

    // The list being followed: its words, how many of them are the list and how many may be
    // read. This walks as ProcessCmdList does, down to what that does with a command whose
    // parameters reach beyond its list, so that the two come by the same jumps.
    const u32* head = reinterpret_cast<const u32*>(bytes);
    u32 length = size / sizeof(u32);
    u32 words = std::max(readable, size) / sizeof(u32);
    u32 index = 0;
    bool stop = false;
    bool all = true;
    // Of the list jumped to that the walk is in (none while it is in the list handed over):
    // where it is in memory and in `taken`, how much of it is there to take and was taken
    bool in_taken = false;
    PAddr taken_addr = 0;
    std::size_t taken_offset = 0;
    u32 taken_in_memory = 0;
    u32 taken_bytes = 0;

    const auto handle = [&](u32 id, u32 value, u32 mask) {
        const s8 slot = SCAN_SLOTS[id];
        if (slot >= SCAN_FB) {
            // Where draws write
            const u32 write_mask = ExpandBitsToBytes[mask];
            u32& word = state.framebuffer[static_cast<u32>(slot - SCAN_FB)];
            const u32 before = word;
            word = (word & ~write_mask) | (value & write_mask);
            if (word != before) {
                note_targets();
            }
            return;
        }
        if (slot >= SCAN_VERTEX) {
            // Where a draw's vertices and indices are, and the draw itself
            const u32 write_mask = ExpandBitsToBytes[mask];
            u32& word = state.vertex[static_cast<u32>(slot - SCAN_VERTEX)];
            word = (word & ~write_mask) | (value & write_mask);
            if (id == PICA_REG_INDEX(pipeline.trigger_draw) ||
                id == PICA_REG_INDEX(pipeline.trigger_draw_indexed)) {
                state.draws_followed++;
                WantDrawReads(memory, state.vertex,
                              id == PICA_REG_INDEX(pipeline.trigger_draw_indexed));
            }
            return;
        }
        if (slot < SCAN_JUMP) {
            const u32 write_mask = ExpandBitsToBytes[mask];
            state.regs[slot] = (state.regs[slot] & ~write_mask) | (value & write_mask);
            // The interrupt a list ends with: the decoder stops there
            stop = static_cast<u32>(slot) == ListScanState::IrqRequest &&
                   any_byte_match(state.regs[ListScanState::IrqRequest],
                                  state.regs[ListScanState::IrqCompare]) &&
                   state.regs[ListScanState::IrqAutostop] != 0;
            return;
        }
        // A jump: the list goes on in another one
        const u32 which = static_cast<u32>(slot - SCAN_JUMP);
        const PAddr addr = 8 * (state.regs[ListScanState::Addr0 + which] & 0x0FFFFFFF);
        const u32 list_size = 8 * (state.regs[ListScanState::Size0 + which] & 0x000FFFFF);
        const u32 in_memory = memory.PhysicalBytesFrom(addr);
        if (list_size == 0 || in_memory < list_size) {
            // Nothing there to go on with: the decoder ends the list here as well
            stop = true;
            return;
        }
        if (lists.size() >= MOST_LISTS || taken.size() + list_size > MOST_BYTES) {
            all = false;
            stop = true;
            return;
        }
        // The list and the two words after it, which the decoder reads where a list has an
        // odd number of words. More of what follows only once a command reaches there.
        const u32 take = std::min(in_memory, list_size + 8);
        const std::size_t offset = (taken.size() + 7) & ~std::size_t{7};
        taken.resize(offset);
        const u8* const from = memory.GetPhysicalPointer(addr);
        taken.insert(taken.end(), from, from + take);
        lists.push_back(CalledListCopy{addr, list_size, static_cast<u32>(offset)});
        in_taken = true;
        taken_addr = addr;
        taken_offset = offset;
        taken_in_memory = in_memory;
        taken_bytes = take;
        // (`taken` may have moved: the walk is in it only from here to the next jump)
        head = reinterpret_cast<const u32*>(taken.data() + offset);
        length = list_size / sizeof(u32);
        words = take / sizeof(u32);
        index = 0;
    };

    while (index < length && !stop) {
        if (index % 2 != 0) {
            index++;
        }
        if (index + 1 >= words) {
            break;
        }
        const u32 value = head[index];
        const CommandHeader header{head[index + 1]};
        index += 2;
        const u32 id = header.cmd_id;
        const u32 count = header.extra_data_length;
        const s8 own_slot = id < RegsInternal::NUM_REGS ? SCAN_SLOTS[id] : s8{-1};
        const bool followed =
            own_slot >= 0 && (own_slot < SCAN_VERTEX || own_slot >= SCAN_FB || follow_draws);
        if (followed) [[unlikely]] {
            handle(id, value, header.parameter_mask);
            if (stop) {
                break;
            }
        }
        if (count == 0) {
            continue;
        }
        // The parameters that follow, read where the list is now: after a jump that is the
        // beginning of the list jumped to
        const u32 first = index;
        index += count;
        if (first + count > words && in_taken) [[unlikely]] {
            // It says it has more parameters than its list has room for. They are read from
            // what follows the list in memory, which is taken along now: the list is the last
            // in `taken`, so it is added on.
            const u32 want = std::min<u64>(taken_in_memory, u64{first + count} * sizeof(u32) + 8);
            if (want > taken_bytes) {
                const u8* const from = memory.GetPhysicalPointer(taken_addr);
                taken.insert(taken.end(), from + taken_bytes, from + want);
                taken_bytes = want;
                head = reinterpret_cast<const u32*>(taken.data() + taken_offset);
                words = want / sizeof(u32);
            }
        }
        const u32 have = first < words ? std::min(count, words - first) : 0;
        if (have == 0) {
            continue;
        }
        if (!header.group_commands) {
            // The same register again and again: it keeps the last, and what writing it sets
            // off comes to the same however often
            if (followed) [[unlikely]] {
                handle(id, head[first + have - 1], header.parameter_mask);
            }
            continue;
        }
        // The registers after it, one after the other. Those followed are picked out first:
        // a jump among them moves the walk, and the rest are still the old list's.
        if (!RunHasScanSlot(id + 1, id + have) && !RunHasFbSlot(id + 1, id + have) &&
            !(follow_draws && RunHasVertexSlot(id + 1, id + have))) [[likely]] {
            continue;
        }
        // (No more of them than there are places in SCAN_SLOTS)
        std::array<std::pair<u32, u32>, 64> found;
        u32 found_count = 0;
        for (u32 i = 0; i < have && id + 1 + i < RegsInternal::NUM_REGS; i++) {
            const s8 slot = SCAN_SLOTS[id + 1 + i];
            if (slot >= 0 && (slot < SCAN_VERTEX || slot >= SCAN_FB || follow_draws) &&
                found_count < found.size()) {
                found[found_count++] = {id + 1 + i, head[first + i]};
            }
        }
        for (u32 i = 0; i < found_count && !stop; i++) {
            handle(found[i].first, found[i].second, header.parameter_mask);
        }
    }
    // Whatever the decoder reads behind the last list is in the buffer: also where a list
    // ends with the memory it is in, and nothing could be taken of what follows
    if (!taken.empty()) {
        taken.resize(taken.size() + LIST_SLACK);
    }
    return all;
}

const u8* ListHandover::TakenCalledList(Memory::MemorySystem& memory, PAddr addr, u32 size) {
    if (called_lists == nullptr) {
        return nullptr;
    }
    // The copies are in the order of the jumps. (The one before once more: a jump that is
    // written several times over.)
    const auto is = [&](std::size_t at) {
        return at < called_lists->size() && (*called_lists)[at].addr == addr &&
               (*called_lists)[at].size == size;
    };
    const u8* copy = nullptr;
    if (is(called_next)) {
        copy = called_bytes + (*called_lists)[called_next].offset;
        called_next++;
    } else if (called_next != 0 && is(called_next - 1)) {
        copy = called_bytes + (*called_lists)[called_next - 1].offset;
    }
    if (copy == nullptr) {
        (called_next >= called_lists->size() ? called_past_copies : called_another)
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    called_from_copy.fetch_add(1, std::memory_order_relaxed);
    if (run_ahead_suppressed) {
        return copy;
    }
    // For the log: whether the game has written to the list since it handed it over
    if (const u8* const now = memory.GetPhysicalPointer(addr);
        now != nullptr && std::memcmp(copy, now, size) != 0) {
        called_rewritten.fetch_add(1, std::memory_order_relaxed);
        static std::atomic<u32> told{};
        if (told.fetch_add(1, std::memory_order_relaxed) < 6) {
            LOG_INFO(HW_GPU,
                     "A list a command list jumps to ({:08X}, {} bytes) was written to by the "
                     "game between its hand-over and its decoding; decoded as it was at "
                     "hand-over",
                     addr, size);
        }
    }
    return copy;
}

} // namespace Pica
