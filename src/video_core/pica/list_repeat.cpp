// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// Command lists a game sends again unchanged: their result kept and put back in place of
// drawing them again (PicaCore::ListRepeat in pica_core_internal.h). Part of PicaCore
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

/// Nibbles a texel of a texture format takes in memory, the ETC ones included (4 and 8 bits)
u32 TextureNibbles(TexturingRegs::TextureFormat format) {
    switch (format) {
    case TexturingRegs::TextureFormat::ETC1:
        return 1;
    case TexturingRegs::TextureFormat::ETC1A4:
        return 2;
    default:
        return TexturingRegs::NibblesPerPixel(format);
    }
}

} // Anonymous namespace

PicaCore::ListRepeatFigures PicaCore::TakeListRepeatFigures() {
    ListRepeat& repeat = *list_repeat;
    ListRepeatFigures figures{repeat.repeated.exchange(0, std::memory_order_relaxed),
                              repeat.draws_left_out.exchange(0, std::memory_order_relaxed),
                              repeat.different_runs.exchange(0, std::memory_order_relaxed),
                              repeat.not_put_back.exchange(0, std::memory_order_relaxed),
                              repeat.kept_results.exchange(0, std::memory_order_relaxed),
                              {},
                              repeat.verified.exchange(0, std::memory_order_relaxed),
                              repeat.verified_different.exchange(0, std::memory_order_relaxed)};
    for (u32 i = 0; i < ListRepeatEndCount; i++) {
        figures.ends[i] = repeat.ends[i].exchange(0, std::memory_order_relaxed);
        figures.bottom_ends[i] = repeat.bottom_ends[i].exchange(0, std::memory_order_relaxed);
    }
    for (u32 i = 0; i < PriorRuleCount; i++) {
        figures.prior_colour[i] = repeat.prior_colour[i].exchange(0, std::memory_order_relaxed);
        figures.prior_depth[i] = repeat.prior_depth[i].exchange(0, std::memory_order_relaxed);
    }
    figures.bottom_repeated = repeat.bottom_repeated.exchange(0, std::memory_order_relaxed);
    figures.bottom_draws_left_out =
        repeat.bottom_draws_left_out.exchange(0, std::memory_order_relaxed);
    figures.found_by_role = repeat.found_by_role.exchange(0, std::memory_order_relaxed);
    figures.kept_colour_only = repeat.kept_colour_only.exchange(0, std::memory_order_relaxed);
    return figures;
}

void PicaCore::ForgetListRepeats() {
    for (ListRepeat::Record& record : list_repeat->records) {
        if (record.kept && rasterizer != nullptr) {
            rasterizer->ReleaseListResult(static_cast<u32>(&record - list_repeat->records.data()));
        }
        record = {};
    }
    list_repeat->role_counts.clear();
    list_repeat->transfer_clock = list_repeat->clock;
    // (What memory holds is new, and not by writes that were counted)
    list_repeat->fills = {};
    list_repeat->results = {};
}

void PicaCore::VerifyKeptImage(PAddr list, u32 slot) {
    ListRepeat& repeat = *list_repeat;
    const ListRepeat::AtTarget at_target{regs.internal, repeat.records[slot].target};
    const u32 differing = rasterizer->VerifyListResult(slot, repeat.records[slot].area);
    repeat.verified.fetch_add(1, std::memory_order_relaxed);
    if (differing != 0) {
        repeat.verified_different.fetch_add(1, std::memory_order_relaxed);
    }
    if (differing != 0 && repeat.verify_told.size() < 32 &&
        std::ranges::find(repeat.verify_told, list) == repeat.verify_told.end()) {
        repeat.verify_told.push_back(list);
        LOG_WARNING(HW_GPU,
                    "List {:08X} drawn again to compare: {} pixels differ from what would have "
                    "been put back (image of {} draws of {})",
                    list,
                    differing == ~0u ? std::string{"could not compare,"}
                                     : fmt::format("{}", differing),
                    repeat.records[slot].kept_draws, repeat.records[slot].keys.size());
    }
}

u32 PicaCore::KeepRunImage(u32 slot, u32 draws) {
    ListRepeat& repeat = *list_repeat;
    ListRepeat::Record& record = repeat.records[slot];
    if (!ListRepeatPolicy::HasEnoughDrawsToKeep(draws)) {
        return FewDraws;
    }
    // The target holds the run's picture only if every draw of it was drawn. One the renderer
    // left out, while its pipeline or the source of its vertex shader was made in the
    // background, is not in it, and would be missing from every frame the image is put back
    // in, for as long as the list comes unchanged: Luigi's Mansion 2 sends the list of its
    // touch screen unchanged on the screen a mission is chosen on, and started with shader
    // caches that did not have its 373 draws that screen stayed black until a button was
    // pressed (the image was kept in the third or fourth frame, of a run that had all of them
    // left out). The run after this one is the same and is asked again.
    if (rasterizer->DrawsNotDrawn() != repeat.not_drawn_before) {
        return DrawLeftOut;
    }
    // Depth and stencil only where a draw wrote them: else they hold what they held before,
    // which the first draw's key has (or no draw went by)
    const bool keep_depth = repeat.with_depth && repeat.writes_depth;
    const ListRepeat::AtTarget at_target{regs.internal, repeat.target};
    // Room for one more kept image: one whose list has not come for a while gives way, if there
    // is one
    const auto kept_count =
        std::ranges::count_if(repeat.records, [](const ListRepeat::Record& r) { return r.kept; });
    if (kept_count >= static_cast<std::ptrdiff_t>(ListRepeat::MOST_KEPT)) {
        ListRepeat::Record* oldest = nullptr;
        for (ListRepeat::Record& r : repeat.records) {
            if (r.kept && (oldest == nullptr || r.used < oldest->used)) {
                oldest = &r;
            }
        }
        if (oldest->used + ListRepeat::RECENT >= repeat.clock) {
            if (!repeat.no_room_told) {
                repeat.no_room_told = true;
                LOG_INFO(HW_GPU,
                         "List {:08X}: no room to keep its result, {} kept of lists all "
                         "sent lately",
                         record.addr, kept_count);
            }
            return NoRoom;
        }
        oldest->kept = false;
        rasterizer->ReleaseListResult(static_cast<u32>(oldest - repeat.records.data()));
    }
    // Within the memory set aside: kept results of lists that have not come for a little while
    // give way, the oldest first, then those that leave out fewer draws than this one would
    while (!rasterizer->ListResultFits(slot, repeat.area, keep_depth)) {
        ListRepeat::Record* oldest = nullptr;
        ListRepeat::Record* smallest = nullptr;
        for (ListRepeat::Record& r : repeat.records) {
            if (!r.kept || &r == &record) {
                continue;
            }
            if (r.used + ListRepeat::IN_USE < repeat.clock &&
                (oldest == nullptr || r.used < oldest->used)) {
                oldest = &r;
            }
            if (r.kept_draws < draws &&
                (smallest == nullptr || r.kept_draws < smallest->kept_draws)) {
                smallest = &r;
            }
        }
        ListRepeat::Record* const giving_way = oldest != nullptr ? oldest : smallest;
        if (giving_way == nullptr) {
            return OverBudget;
        }
        giving_way->kept = false;
        rasterizer->ReleaseListResult(static_cast<u32>(giving_way - repeat.records.data()));
    }
    if (!rasterizer->CaptureListResult(slot, repeat.area, keep_depth)) {
        return CaptureFailed;
    }
    record.kept = true;
    record.kept_draws = draws;
    record.area = repeat.area;
    record.target = repeat.target;
    record.with_depth = repeat.with_depth;
    record.keep_depth = keep_depth;
    if (!keep_depth) {
        repeat.kept_colour_only.fetch_add(1, std::memory_order_relaxed);
    }
    // What the geometry shader's draws so far left, as they left it
    record.kept_gs = repeat.used_gs;
    if (repeat.used_gs) {
        record.kept_gs_b15 = gs_setup.uniforms.b[15];
        if (!record.kept_gs_unit) {
            record.kept_gs_unit = std::make_shared<GeometryShaderUnit>();
        }
        *record.kept_gs_unit = gs_unit;
    }
    repeat.kept_results.fetch_add(1, std::memory_order_relaxed);
    return Same;
}

void PicaCore::NoteTransfer() {
    ListRepeat& repeat = *list_repeat;
    repeat.role_counts.clear();
    repeat.transfer_clock = repeat.clock;
}

std::optional<u64> PicaCore::ListRole(const u8* head, u32 size) const {
    constexpr u32 depth_at = PICA_REG_INDEX(framebuffer.framebuffer.depth_buffer_address);
    constexpr u32 colour_at = PICA_REG_INDEX(framebuffer.framebuffer.color_buffer_address);
    constexpr u32 size_at = colour_at + 1;
    constexpr u32 view_x_at = PICA_REG_INDEX(rasterizer.viewport_size_x);
    constexpr u32 view_y_at = PICA_REG_INDEX(rasterizer.viewport_size_y);
    constexpr u32 draw_at = PICA_REG_INDEX(pipeline.trigger_draw);
    constexpr u32 draw_indexed_at = PICA_REG_INDEX(pipeline.trigger_draw_indexed);
    constexpr u32 jump_at = PICA_REG_INDEX(pipeline.command_buffer.trigger[0]);
    static_assert(colour_at == depth_at + 1);
    const auto& reg_array = regs.internal.reg_array;
    std::array<u32, 5> where{reg_array[depth_at], reg_array[colour_at], reg_array[size_at],
                             reg_array[view_x_at], reg_array[view_y_at]};
    const u32* const words = reinterpret_cast<const u32*>(head);
    const u32 length = size / sizeof(u32);
    u32 at = 0;
    while (at + 1 < length) {
        const u32 first = words[at];
        const CommandHeader header{words[at + 1]};
        at += 2;
        const u32 mask = ExpandBitsToBytes[header.parameter_mask];
        const u32 count = header.extra_data_length;
        for (u32 i = 0; i <= count; i++) {
            if (i > 0 && at >= length) {
                return 0;
            }
            const u32 id = header.cmd_id + (header.group_commands ? i : 0);
            const u32 value = i == 0 ? first : words[at++];
            switch (id) {
            case depth_at:
            case colour_at:
            case size_at:
                where[id - depth_at] = (where[id - depth_at] & ~mask) | (value & mask);
                break;
            case view_x_at:
                where[3] = (where[3] & ~mask) | (value & mask);
                break;
            case view_y_at:
                where[4] = (where[4] & ~mask) | (value & mask);
                break;
            case draw_at:
            case draw_indexed_at:
                return Common::HashCombine(u64{where[0]}, u64{where[1]}, u64{where[2]},
                                           u64{where[3]}, u64{where[4]}) |
                       1;
            case jump_at:
            case jump_at + 1:
                return 0;
            default:
                break;
            }
        }
        at += at % 2;
    }
    // (A list whose last command runs on past its end is followed as one that may draw)
    return at <= length ? std::nullopt : std::optional<u64>{0};
}

namespace {
/// What PriorRules go by: every write to a stretch, the emulated GPU's and the game's (both
/// counts only grow, so their sum is the same only where neither changed)
u32 ContentWrites(const Memory::MemorySystem& memory, PAddr addr, u32 size) {
    return memory.GpuWriteCount(addr, size) + memory.CpuWriteCount(addr, size);
}
} // namespace

void PicaCore::NoteMemoryFill(PAddr start, PAddr end, u32 value, u32 mode) {
    ListRepeat& repeat = *list_repeat;
    if (end <= start) {
        return;
    }
    repeat.fills[repeat.next_fill] = {start, end, value, mode,
                                      ContentWrites(memory, start, end - start)};
    repeat.next_fill = (repeat.next_fill + 1) % static_cast<u32>(repeat.fills.size());
}

/**
 * The rules that tell what the area of a list's target held before its first draw, so that a
 * run whose draws leave part of it as it was can still be put back: what it held is part of the
 * first draw's key. Colour and depth are told apart (games clear them with fills of their own).
 * Each rule gives a key for what was there, or does not apply; the first that applies is taken.
 * A rule for another case is added here and to PicaCore::PriorRule.
 */
struct PicaCore::PriorRules {
    /// The buffers of the target the registers name now, and the area of it the list's draws
    /// can reach (in the viewport's terms)
    struct Buffer {
        PAddr addr;
        u32 bytes;
        bool overwritten;
        Common::Rectangle<s32> area;
    };

    /// The first draw makes all of its area over: nothing of before is left to know
    static std::optional<u64> FirstDraw(PicaCore&, const Buffer& buffer) {
        return buffer.overwritten ? std::optional<u64>{0} : std::nullopt;
    }

    /// A memory fill made all of the buffer over, and the emulated GPU wrote nothing there
    /// since: it holds the fill's value throughout
    static std::optional<u64> Fill(PicaCore& pica, const Buffer& buffer) {
        if (buffer.addr == 0 || buffer.bytes == 0) {
            return std::nullopt;
        }
        for (const ListRepeat::Fill& fill : pica.list_repeat->fills) {
            if (fill.end > fill.start && fill.start <= buffer.addr &&
                u64{buffer.addr} + buffer.bytes <= fill.end &&
                ContentWrites(pica.memory, fill.start, fill.end - fill.start) == fill.count_after) {
                return Common::HashCombine(u64{fill.start}, u64{fill.end}, u64{fill.value},
                                           u64{fill.mode});
            }
        }
        return std::nullopt;
    }

    /// A run of a list whose draws were all keyed drew in the buffer last, over all of the area
    /// (outside its own area it left what was there, which is not known), and the emulated GPU
    /// wrote nothing there since: the area holds what those keys tell
    static std::optional<u64> ListResult(PicaCore& pica, const Buffer& buffer) {
        if (buffer.addr == 0 || buffer.bytes == 0) {
            return std::nullopt;
        }
        for (const ListRepeat::Result& result : pica.list_repeat->results) {
            const bool colour = result.colour == buffer.addr && result.colour_bytes == buffer.bytes;
            const bool depth = result.depth_known && result.depth == buffer.addr &&
                               result.depth_bytes == buffer.bytes;
            if (result.key == 0 || (!colour && !depth) || buffer.area.left < result.area.left ||
                buffer.area.right > result.area.right || buffer.area.bottom < result.area.bottom ||
                buffer.area.top > result.area.top ||
                ContentWrites(pica.memory, buffer.addr, buffer.bytes) !=
                    (colour ? result.colour_count : result.depth_count)) {
                continue;
            }
            return Common::HashCombine(result.key, u64{colour ? 1u : 2u});
        }
        return std::nullopt;
    }

    /// The first rule that tells what the buffer held, and which (PicaCore::PriorRule)
    static std::optional<std::pair<u64, u32>> Known(PicaCore& pica, const Buffer& buffer) {
        using Rule = std::optional<u64> (*)(PicaCore&, const Buffer&);
        static constexpr std::array<Rule, PriorRuleCount> rules{&FirstDraw, &Fill, &ListResult};
        for (u32 rule = 0; rule < rules.size(); rule++) {
            if (const auto key = rules[rule](pica, buffer)) {
                return std::pair{Common::HashCombine(*key, u64{rule}), rule};
            }
        }
        return std::nullopt;
    }
};

Common::Rectangle<s32> PicaCore::RepeatDrawArea() const {
    const auto& rasterizer_regs = regs.internal.rasterizer;
    Common::Rectangle<s32> area = rasterizer_regs.GetViewportRect();
    if (rasterizer_regs.scissor_test.mode == RasterizerRegs::ScissorMode::Include) {
        const auto& scissor = rasterizer_regs.scissor_test;
        area.left = std::max<s32>(area.left, static_cast<s32>(scissor.x1.Value()));
        area.bottom = std::max<s32>(area.bottom, static_cast<s32>(scissor.y1.Value()));
        area.right = std::min<s32>(area.right, static_cast<s32>(scissor.x2.Value()) + 1);
        area.top = std::min<s32>(area.top, static_cast<s32>(scissor.y2.Value()) + 1);
    }
    return area;
}

void PicaCore::NoteListResult(u32 slot) {
    ListRepeat& repeat = *list_repeat;
    const ListRepeat::Record& record = repeat.records[slot];
    if (record.keys.empty() || record.colour_addr == 0 || record.colour_bytes == 0) {
        return;
    }
    u64 key = Common::HashCombine(u64{record.colour_addr}, u64{record.depth_addr});
    for (const u64 draw : record.keys) {
        key = Common::HashCombine(key, draw);
    }
    ListRepeat::Result& result = repeat.results[repeat.next_result];
    repeat.next_result = (repeat.next_result + 1) % static_cast<u32>(repeat.results.size());
    result = {
        .key = key | 1,
        .area = record.area,
        .colour = record.colour_addr,
        .colour_bytes = record.colour_bytes,
        .colour_count = ContentWrites(memory, record.colour_addr, record.colour_bytes),
        .depth_known = record.with_depth && record.depth_addr != 0 && record.depth_bytes != 0,
        .depth = record.depth_addr,
        .depth_bytes = record.depth_bytes,
        .depth_count = ContentWrites(memory, record.depth_addr, record.depth_bytes),
    };
}

std::optional<u64> PicaCore::PriorContentKey(Facts& facts, const Common::Rectangle<s32>& area,
                                             bool& with_depth) {
    ListRepeat& repeat = *list_repeat;
    const auto& framebuffer = regs.internal.framebuffer.framebuffer;
    const u32 pixels = framebuffer.GetWidth() * framebuffer.GetHeight();
    const bool covers = facts.CoversViewportExactly();
    const PriorRules::Buffer colour{
        framebuffer.GetColorBufferPhysicalAddress(),
        pixels * FramebufferRegs::BytesPerColorPixel(framebuffer.color_format),
        facts.MayOverwriteColour() && covers, area};
    const PriorRules::Buffer depth{
        framebuffer.GetDepthBufferPhysicalAddress(),
        pixels * FramebufferRegs::BytesPerDepthPixel(framebuffer.depth_format),
        facts.MayOverwriteDepth() && covers, area};
    const auto colour_known = PriorRules::Known(*this, colour);
    if (!colour_known) {
        return std::nullopt;
    }
    u64 key = colour_known->first;
    const auto depth_known = PriorRules::Known(*this, depth);
    with_depth = depth_known.has_value();
    if (depth_known) {
        key = Common::HashCombine(key, depth_known->first, u64{0x6470});
    }
    if (!repeat.checking) {
        repeat.prior_colour[colour_known->second].fetch_add(1, std::memory_order_relaxed);
        if (depth_known) {
            repeat.prior_depth[depth_known->second].fetch_add(1, std::memory_order_relaxed);
        }
    }
    return key;
}
bool PicaCore::RunListChecking(const u8* head, u32 size) {
    ListRepeat& repeat = *list_repeat;
    ListRepeat::Record& record = *repeat.record;
    if (!repeat.snapshot) {
        repeat.snapshot = std::make_unique<ListRepeat::Snapshot>();
    }
    // What the run changes of the state, to put it back should the list be different
    ListRepeat::Snapshot& state = *repeat.snapshot;
    state.regs = regs;
    state.dirty_regs = dirty_regs;
    state.gs_unit = gs_unit;
    state.vs_setup = vs_setup;
    state.gs_setup = gs_setup;
    state.proctex = proctex;
    state.lighting = lighting;
    state.fog = fog;
    state.input_default_attributes = input_default_attributes;
    state.immediate = immediate;
    state.delay_generator = delay_generator;
    state.primitive_assembler = primitive_assembler;
    state.called_next = list_handover.NextCalledIndex();
    state.lighting_lut_writes = lighting_lut_writes;

    repeat.checking = true;
    repeat.at = 0;
    repeat.gs_seen = false;
    repeat.different = false;
    repeat.held.clear();
    repeat.textures.clear();
    repeat.vertices = 0;
    repeat.texture_bytes = 0;
    cmd_list.Reset(record.addr, head, size);
    RunCommands();
    repeat.checking = false;
    if (repeat.switched) {
        // Put back up to where the list goes on changing, and drawn from there
        repeat.switched = false;
        record.check_failures = 0;
        return true;
    }

    bool same =
        !repeat.different && repeat.at == record.keys.size() && primitive_assembler.IsEmpty();
    if (same &&
        (Common::TraceMarkers::Experiments4() & Common::TraceMarkers::VerifyListRepeat) != 0 &&
        (repeat.verify_turn++ % ListRepeat::VERIFY_EVERY) == 0) {
        // Drawn after all, and compared with what would have been put back (ProcessCmdList)
        repeat.verify_pending = true;
        same = false;
    }
    if (same) {
        if (work_rules != nullptr) {
            work_rules->OtherWork();
        }
        const ListRepeat::AtTarget at_target{regs.internal, record.target};
        same = rasterizer->RestoreListResult(static_cast<u32>(&record - repeat.records.data()),
                                             record.area, record.keep_depth);
        if (!same) {
            repeat.not_put_back.fetch_add(1, std::memory_order_relaxed);
            rasterizer->ReleaseListResult(static_cast<u32>(&record - repeat.records.data()));
            record.kept = false;
        }
    }
    if (same) {
        for (const auto& [id, delay] : repeat.held) {
            signal_interrupt(id, delay);
        }
        repeat.held.clear();
        record.check_failures = 0;
        if (record.kept_gs && record.kept_gs_unit) {
            gs_setup.uniforms.b[15] = record.kept_gs_b15;
            gs_setup.uniforms_dirty = true;
            gs_unit = *record.kept_gs_unit;
        }
        NoteListResult(static_cast<u32>(&record - repeat.records.data()));
        repeat.repeated.fetch_add(1, std::memory_order_relaxed);
        repeat.draws_left_out.fetch_add(static_cast<u32>(repeat.at), std::memory_order_relaxed);
        if (ListRepeat::IsBottomScreen(record.area)) {
            repeat.bottom_repeated.fetch_add(1, std::memory_order_relaxed);
            repeat.bottom_draws_left_out.fetch_add(static_cast<u32>(repeat.at),
                                                   std::memory_order_relaxed);
        }
        CITRA_FRAME_DUMP("list repeated: {} draws not made", repeat.at);
        return true;
    }

    // Different: the state goes back to what it was, and the list is carried out as usual
    regs = state.regs;
    dirty_regs = state.dirty_regs;
    gs_unit = state.gs_unit;
    vs_setup = state.vs_setup;
    gs_setup = state.gs_setup;
    proctex = state.proctex;
    lighting = state.lighting;
    fog = state.fog;
    input_default_attributes = state.input_default_attributes;
    immediate = state.immediate;
    delay_generator = state.delay_generator;
    primitive_assembler = state.primitive_assembler;
    list_handover.SetNextCalledIndex(state.called_next);
    lighting_lut_writes = state.lighting_lut_writes;
    // (Uniforms the rasterizer saw before the list are what is back: told to look again)
    vs_setup.uniforms_dirty = true;
    vs_setup.uniforms_epoch++;
    gs_setup.uniforms_dirty = true;
    gs_setup.uniforms_epoch++;
    repeat.held.clear();
    if (repeat.verify_pending) {
        return false;
    }
    repeat.different_runs.fetch_add(1, std::memory_order_relaxed);
    rasterizer->ReleaseListResult(static_cast<u32>(&record - repeat.records.data()));
    record.kept = false;
    // A list found different when checked is not kept again at once, and the longer the more
    // often that happened: keeping it costs a copy each time
    record.check_failures = std::min<u32>(record.check_failures + 1, 5);
    record.record_after =
        ListRepeatPolicy::NextRecordAfterCheckFailure(repeat.clock, record.check_failures);
    return false;
}

bool PicaCore::RepeatOnDraw(bool is_indexed, Facts& facts) {
    ListRepeat& repeat = *list_repeat;
    const auto& r = regs.internal;
    if (repeat.checking) {
        ListRepeat::Record& record = *repeat.record;
        if (!repeat.different && repeat.at == record.kept_draws &&
            record.kept_draws < record.keys.size()) {
            // The draws so far are those the kept image is of: it is put back, and this draw
            // and the rest of the list are drawn as usual. (To check: drawn from the start,
            // and compared with the image at this draw.)
            if ((Common::TraceMarkers::Experiments4() & Common::TraceMarkers::VerifyListRepeat) !=
                    0 &&
                (repeat.verify_turn++ % ListRepeat::VERIFY_EVERY) == 0) {
                repeat.verify_pending = true;
                repeat.different = true;
                return true;
            }
            const u32 slot = static_cast<u32>(&record - repeat.records.data());
            if (work_rules != nullptr) {
                work_rules->OtherWork();
            }
            const bool put_back = [&] {
                const ListRepeat::AtTarget at_target{regs.internal, record.target};
                return rasterizer->RestoreListResult(slot, record.area, record.keep_depth);
            }();
            if (!put_back) {
                repeat.not_put_back.fetch_add(1, std::memory_order_relaxed);
                repeat.different = true;
                return true;
            }
            if (record.kept_gs && record.kept_gs_unit) {
                gs_setup.uniforms.b[15] = record.kept_gs_b15;
                gs_setup.uniforms_dirty = true;
                gs_unit = *record.kept_gs_unit;
            }
            for (const auto& [id, delay] : repeat.held) {
                signal_interrupt(id, delay);
            }
            repeat.held.clear();
            repeat.repeated.fetch_add(1, std::memory_order_relaxed);
            repeat.draws_left_out.fetch_add(record.kept_draws, std::memory_order_relaxed);
            if (ListRepeat::IsBottomScreen(record.area)) {
                repeat.bottom_repeated.fetch_add(1, std::memory_order_relaxed);
                repeat.bottom_draws_left_out.fetch_add(record.kept_draws,
                                                       std::memory_order_relaxed);
            }
            CITRA_FRAME_DUMP("list repeated: {} draws not made, the rest drawn", record.kept_draws);
            repeat.switched = true;
            repeat.checking = false;
            repeat.record = nullptr;
            return false;
        }
        // As a draw carried out would
        delay_generator.AddVertices(r.pipeline.num_vertices, r.pipeline.triangle_topology);
        if (repeat.different) {
            return true;
        }
        u64 key{};
        bool made = repeat.at < repeat.record->keys.size() && primitive_assembler.IsEmpty() &&
                    RepeatDrawKey(is_indexed, key);
        if (made && repeat.at == 0) {
            bool with_depth = false;
            const std::optional<u64> before = PriorContentKey(facts, RepeatDrawArea(), with_depth);
            made = before.has_value() && with_depth == repeat.record->with_depth;
            key = Common::HashCombine(key, before.value_or(0));
        }
        if (!made || key != repeat.record->keys[repeat.at]) {
            repeat.different = true;
            // Where the check found the run different, told the first time for each list
            const PAddr list = repeat.record->addr;
            if (repeat.told.size() < 64 &&
                std::ranges::find(repeat.told, std::pair{list, u32{Differed}}) ==
                    repeat.told.end()) {
                repeat.told.emplace_back(list, u32{Differed});
                std::string differ;
                if (repeat.at < repeat.record->key_parts.size() && key != 0) {
                    for (u32 part = 0; part < ListRepeat::KEY_PARTS; part++) {
                        if (repeat.parts[part] != repeat.record->key_parts[repeat.at][part]) {
                            differ += fmt::format(" {}", part);
                        }
                    }
                }
                LOG_INFO(HW_GPU,
                         "List {:08X} checked and different at draw {} of {}: assembler {}, "
                         "key {}, parts{}",
                         list, repeat.at, repeat.record->keys.size(),
                         primitive_assembler.IsEmpty() ? "empty" : "busy",
                         key == 0 ? "not made" : "made", differ);
            }
            return true;
        }
        repeat.at++;
        return true;
    }
    if (repeat.first_view) {
        // Where the list draws first, kept whatever becomes of the run: what screen it is for
        repeat.first_view = false;
        repeat.view = r.rasterizer.GetViewportRect();
        repeat.view_color = r.framebuffer.framebuffer.GetColorBufferPhysicalAddress();
    }
    if (!repeat.repeatable) {
        return false;
    }
    const auto stop = [&repeat](u32 why) {
        repeat.why_text += fmt::format(" (stopped at draw {})", repeat.keys.size());
        repeat.repeatable = false;
        repeat.keys.clear();
        repeat.key_parts.clear();
        repeat.why = why;
        return false;
    };
    // One target, an area of it that the first draw overwrites, and every draw within it
    const auto& framebuffer = r.framebuffer.framebuffer;
    const auto& merger = r.framebuffer.output_merger;
    if (r.framebuffer.IsShadowRendering() || framebuffer.IsFlipped()) {
        return stop(ShadowOrFlipped);
    }
    if (!primitive_assembler.IsEmpty()) {
        return stop(AssemblerBusy);
    }
    const auto scissor_mode = r.rasterizer.scissor_test.mode.Value();
    if (scissor_mode != RasterizerRegs::ScissorMode::Include &&
        scissor_mode != RasterizerRegs::ScissorMode::Disabled) {
        return stop(ScissorExcluding);
    }
    const Common::Rectangle<s32> area = RepeatDrawArea();
    const bool uses_depth =
        merger.depth_test_enable || merger.depth_write_enable || merger.stencil_test.enable;
    u64 prior = 0;
    if (repeat.first) {
        // What the draws do not make over of the area has to be known: what a fill left there
        bool with_depth = false;
        const std::optional<u64> before = PriorContentKey(facts, area, with_depth);
        if (!before) {
            return stop(!facts.MayOverwriteColour() ? FirstNotOverwriting : FirstNotCovering);
        }
        prior = *before;
        repeat.first = false;
        repeat.area = area;
        repeat.target = {r.framebuffer, r.rasterizer};
        repeat.color = framebuffer.GetColorBufferPhysicalAddress();
        repeat.depth = framebuffer.GetDepthBufferPhysicalAddress();
        repeat.color_bytes = framebuffer.GetWidth() * framebuffer.GetHeight() *
                             FramebufferRegs::BytesPerColorPixel(framebuffer.color_format);
        repeat.depth_bytes = framebuffer.GetWidth() * framebuffer.GetHeight() *
                             FramebufferRegs::BytesPerDepthPixel(framebuffer.depth_format);
        repeat.color_format = static_cast<u32>(framebuffer.color_format.Value());
        repeat.depth_format = static_cast<u32>(framebuffer.depth_format.Value());
        repeat.target_width = framebuffer.GetWidth();
        repeat.target_height = framebuffer.GetHeight();
        // Depth and stencil are kept too where the first draw makes all of them over or a fill
        // did; where neither, no draw of the list may go by them
        repeat.with_depth = with_depth;
    } else {
        if (framebuffer.GetColorBufferPhysicalAddress() != repeat.color ||
            framebuffer.GetDepthBufferPhysicalAddress() != repeat.depth ||
            static_cast<u32>(framebuffer.color_format.Value()) != repeat.color_format ||
            static_cast<u32>(framebuffer.depth_format.Value()) != repeat.depth_format ||
            framebuffer.GetWidth() != repeat.target_width ||
            framebuffer.GetHeight() != repeat.target_height) {
            return stop(OtherTarget);
        }
        if (area.left < repeat.area.left || area.right > repeat.area.right ||
            area.bottom < repeat.area.bottom || area.top > repeat.area.top) {
            return stop(OutsideArea);
        }
    }
    if (uses_depth && !repeat.with_depth) {
        return stop(DepthNotKept);
    }
    // At the end of the draws that stayed the same the last time: their image is kept (or, to
    // check, compared with the one kept), the draws shaded here so far drawn first
    ListRepeat::Record& record = *repeat.record;
    const u32 index = static_cast<u32>(repeat.keys.size());
    const u32 slot = static_cast<u32>(&record - repeat.records.data());
    if (index > 0 && repeat.verify_pending && record.kept && index == record.kept_draws &&
        record.kept_draws < record.keys.size()) {
        FlushSoftwareBatch();
        repeat.verify_pending = false;
        VerifyKeptImage(record.addr, slot);
    } else if (index > 0 && !record.kept && repeat.kept_during == 0 && index == record.stable) {
        FlushSoftwareBatch();
        if (KeepRunImage(slot, index) == Same) {
            repeat.kept_during = index;
        }
    }
    u64 key{};
    if (!RepeatDrawKey(is_indexed, key)) {
        return stop(repeat.why);
    }
    if (repeat.keys.empty()) {
        key = Common::HashCombine(key, prior);
    }
    repeat.keys.push_back(key);
    repeat.key_parts.push_back(repeat.parts);
    // (as the software rasterizer writes them: depth where its write is on, stencil where the
    // test is, both only where the target lets them be written)
    repeat.writes_depth =
        repeat.writes_depth || (framebuffer.allow_depth_stencil_write != 0 &&
                                (merger.depth_write_enable || merger.stencil_test.enable));
    return false;
}

bool PicaCore::RepeatDrawKey(bool is_indexed, u64& key) {
    ListRepeat& repeat = *list_repeat;
    const auto fail = [&repeat](u32 why) {
        repeat.why = why;
        return false;
    };
    const auto& r = regs.internal;
    const auto& pipeline = r.pipeline;
    const u32 count = pipeline.num_vertices;
    repeat.vertices += count;
    if (count == 0 || repeat.vertices > ListRepeat::MOST_VERTICES) {
        return fail(TooManyVertices);
    }
    // Every register: what the draw goes by is somewhere in them. The key is made of parts, so
    // that where two runs differ can be told: the registers in twelve blocks, the programs and
    // their uniforms, the tables, the vertex data and the textures.
    std::array<u64, ListRepeat::KEY_PARTS>& parts = repeat.parts;
    // Left out of them: what only uploads data that is keyed on its own (programs, uniforms,
    // tables, default attributes), the interrupt and command buffer registers, and what a part
    // that is switched off would go by (the lights of a draw without lighting, a texture unit
    // that is off, the procedural texture). What a list draws after the scene then does not
    // change with the lights the scene left set (Monster Hunter's panel, while one plays).
    std::array<u32, RegsInternal::NUM_REGS> masked = r.reg_array;
    const auto clear = [&masked](std::size_t first, std::size_t bytes) {
        std::fill_n(masked.begin() + first, bytes / sizeof(u32), 0u);
    };
    clear(0, PICA_REG_INDEX(rasterizer) * sizeof(u32));
    clear(PICA_REG_INDEX(pipeline.command_buffer), sizeof(r.pipeline.command_buffer));
    clear(PICA_REG_INDEX(pipeline.vs_default_attributes_setup),
          sizeof(r.pipeline.vs_default_attributes_setup));
    for (const std::size_t unit : {PICA_REG_INDEX(gs), PICA_REG_INDEX(vs)}) {
        const std::size_t base = unit - PICA_REG_INDEX(vs);
        clear(base + PICA_REG_INDEX(vs.uniform_setup), sizeof(r.vs.uniform_setup));
        clear(base + PICA_REG_INDEX(vs.program), sizeof(r.vs.program));
        clear(base + PICA_REG_INDEX(vs.swizzle_patterns), sizeof(r.vs.swizzle_patterns));
    }
    clear(PICA_REG_INDEX(lighting.lut_config), sizeof(r.lighting.lut_config));
    clear(PICA_REG_INDEX(lighting.lut_data), sizeof(r.lighting.lut_data));
    clear(PICA_REG_INDEX(texturing.fog_lut_offset), sizeof(u32));
    clear(PICA_REG_INDEX(texturing.fog_lut_data), sizeof(r.texturing.fog_lut_data));
    clear(PICA_REG_INDEX(texturing.proctex_lut_config), sizeof(r.texturing.proctex_lut_config));
    clear(PICA_REG_INDEX(texturing.proctex_lut_data), sizeof(r.texturing.proctex_lut_data));
    if (r.lighting.disable) {
        const u32 disable = masked[PICA_REG_INDEX(lighting.disable)];
        clear(PICA_REG_INDEX(lighting), sizeof(r.lighting));
        masked[PICA_REG_INDEX(lighting.disable)] = disable;
    }
    if (!r.texturing.main_config.texture3_enable) {
        clear(PICA_REG_INDEX(texturing.proctex),
              (PICA_REG_INDEX(texturing.proctex_lut_data) - PICA_REG_INDEX(texturing.proctex)) *
                      sizeof(u32) +
                  sizeof(r.texturing.proctex_lut_data));
    }
    if (!r.texturing.main_config.texture0_enable) {
        clear(PICA_REG_INDEX(texturing.texture0), sizeof(r.texturing.texture0));
        clear(PICA_REG_INDEX(texturing.texture0_format), sizeof(u32));
    }
    if (!r.texturing.main_config.texture1_enable) {
        clear(PICA_REG_INDEX(texturing.texture1), sizeof(r.texturing.texture1));
        clear(PICA_REG_INDEX(texturing.texture1_format), sizeof(u32));
    }
    if (!r.texturing.main_config.texture2_enable) {
        clear(PICA_REG_INDEX(texturing.texture2), sizeof(r.texturing.texture2));
        clear(PICA_REG_INDEX(texturing.texture2_format), sizeof(u32));
    }
    // Where the vertex and index data are: what the draw reads there is keyed below, byte for
    // byte, so that a list whose data moves along with it in memory (Metal Gear Solid writes
    // its touch screen's lists a little further on every frame) is still the same
    clear(PICA_REG_INDEX(pipeline.vertex_attributes.base_address), sizeof(u32));
    constexpr u32 loader_words =
        sizeof(r.pipeline.vertex_attributes.attribute_loaders[0]) / sizeof(u32);
    for (u32 loader = 0; loader < 12; loader++) {
        clear(PICA_REG_INDEX(pipeline.vertex_attributes.attribute_loaders[0].data_offset) +
                  loader * loader_words,
              sizeof(u32));
    }
    masked[PICA_REG_INDEX(pipeline.index_array)] &= 0xF0000000u; // (the format stays)
    /// Splits PICA internal registers into 12 equal blocks for per-block draw-key diffing.
    constexpr u32 BLOCK = RegsInternal::NUM_REGS / 12;
    for (u32 block = 0; block < 12; block++) {
        parts[block] = Common::ComputeHash64(&masked[block * BLOCK], BLOCK * sizeof(u32));
    }
    u64 h = 0;
    // The programs, and what they read of their uniforms: program, bools and ints, floats
    const auto shader = [&](ShaderSetup& setup, u32 main, bool mask_b15, u32 part) {
        auto bools = setup.uniforms.b;
        if (mask_b15) {
            bools[15] = false;
        }
        parts[part] = Common::HashCombine(setup.GetProgramCodeHash(), setup.GetSwizzleDataHash());
        parts[part + 1] =
            Common::HashCombine(Common::ComputeHash64(&bools, sizeof(bools)),
                                Common::ComputeHash64(&setup.uniforms.i, sizeof(setup.uniforms.i)));
        const std::array<u64, 2> read = program_analysis.ProgramUniformsRead(setup, main);
        u64 floats = 0;
        for (u32 i = 0; i < setup.uniforms.f.size(); i++) {
            if (((read[i / 64] >> (i % 64)) & 1) != 0) {
                floats =
                    Common::HashCombine(floats, Common::ComputeHash64(&setup.uniforms.f[i],
                                                                      sizeof(setup.uniforms.f[i])));
            }
        }
        parts[part + 2] = floats;
    };
    parts[15] = parts[16] = parts[17] = 0;
    parts[22] = parts[23] = parts[24] = parts[25] = 0;
    // A small draw the host shades: what its vertex shader gives, worked out here, rather than
    // the program and what it reads (a quad that clears the screen whose shader also reads the
    // scene's uniforms, of no effect on its corners, would otherwise change with the camera)
    const bool by_outputs =
        pipeline.use_gs == PipelineRegs::UseGS::No && count <= 16 && primitive_assembler.IsEmpty();
    std::optional<u64> outputs;
    if (by_outputs) {
        outputs = SmallDrawOutputs(is_indexed);
    }
    if (outputs) {
        parts[12] = *outputs;
        parts[13] = parts[14] = 0;
    } else {
        shader(vs_setup, r.vs.main_offset, false, 12);
    }
    if (pipeline.use_gs != PipelineRegs::UseGS::No) {
        // Only the mode that hands vertices to the shader's inputs: the others put them in its
        // float uniforms, which then hold what the draws carried out before left there
        if (pipeline.gs_config.mode != PipelineRegs::GSMode::Point) {
            return fail(GsUniformInput);
        }
        if (!geometry_pipeline.IsEmpty()) {
            return fail(GsBusyAtEnd);
        }
        repeat.used_gs = true;
        // The pipeline sets b15 after every invocation and the shader unit keeps its registers
        // from one to the next: what the draws before in the list left there is told by their
        // keys. Before the first such draw they are what the list began with, keyed here.
        const bool first_gs = !repeat.gs_seen;
        repeat.gs_seen = true;
        shader(gs_setup, r.gs.main_offset, !first_gs, 15);
        if (first_gs) {
            // What the shader unit holds as the list begins: its temporaries, its outputs, its
            // address registers, conditions and inputs, its emitter
            const GeometryShaderUnit& unit = gs_unit;
            // (of its temporaries only those the program can read before it writes them: what
            // other lists' geometry left in the rest is of no matter)
            const u32 read_first =
                program_analysis.GsTemporariesReadFirst(gs_setup, regs.internal.gs.main_offset);
            for (u32 reg = 0; reg < unit.temporary.size(); reg++) {
                if (((read_first >> reg) & 1) != 0) {
                    parts[22] = Common::HashCombine(
                        parts[22],
                        Common::ComputeHash64(&unit.temporary[reg], sizeof(unit.temporary[reg])));
                }
            }
            parts[23] =
                Common::HashCombine(Common::ComputeHash64(unit.output.data(), sizeof(unit.output)),
                                    u64{unit.output_bank});
            parts[24] = Common::HashCombine(
                Common::ComputeHash64(unit.address_registers, sizeof(unit.address_registers)),
                Common::ComputeHash64(unit.conditional_code, sizeof(unit.conditional_code)),
                Common::ComputeHash64(unit.input.data(), sizeof(unit.input)));
            parts[25] = Common::HashCombine(
                u64{unit.emitter.emit_state.raw}, u64{unit.emitter.output_mask},
                Common::ComputeHash64(unit.emitter.buffer.data(), sizeof(unit.emitter.buffer)));
        }
    }
    parts[18] = Common::ComputeHash64(&input_default_attributes, sizeof(input_default_attributes));
    // The tables
    if (!r.lighting.disable) {
        if (repeat.lut_hash_writes != lighting_lut_writes) {
            repeat.lut_hash = Common::ComputeHash64(&lighting.luts, sizeof(lighting.luts));
            repeat.lut_hash_writes = lighting_lut_writes;
        }
        h = Common::HashCombine(h, repeat.lut_hash);
    }
    if (r.texturing.fog_mode != TexturingRegs::FogMode::None) {
        h = Common::HashCombine(h, Common::ComputeHash64(&fog.lut, sizeof(fog.lut)));
    }
    if (r.texturing.main_config.texture3_enable) {
        const auto* first = reinterpret_cast<const u8*>(&proctex.noise_table);
        const auto* end = reinterpret_cast<const u8*>(&proctex.color_diff_table) +
                          sizeof(proctex.color_diff_table);
        h = Common::HashCombine(h, Common::ComputeHash64(first, end - first));
    }
    parts[19] = std::exchange(h, 0);

    // The vertex and index data, as the draw reads them
    const auto& attributes = pipeline.vertex_attributes;
    const PAddr base = attributes.GetPhysicalBaseAddress();
    u32 lowest = pipeline.vertex_offset;
    u32 highest = pipeline.vertex_offset + count - 1;
    if (is_indexed) {
        const bool index_u16 = static_cast<u32>(pipeline.index_array.format.Value()) != 0;
        const PAddr index_addr = base + pipeline.index_array.offset;
        const u32 index_bytes = count * (index_u16 ? 2 : 1);
        if (memory.PhysicalBytesFrom(index_addr) < index_bytes) {
            return fail(IndexData);
        }
        const u8* indices = memory.GpuRead(index_addr, index_bytes);
        if (indices == nullptr) {
            return fail(IndexData);
        }
        memory.NoteGpuReference(index_addr, index_bytes, Memory::GpuReference::IndexData);
        h = Common::HashCombine(h, Common::ComputeHash64(indices, index_bytes));
        if (index_u16) {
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
        if (loader.component_count == 0 || loader.byte_count == 0) {
            continue;
        }
        const PAddr addr = base + loader.data_offset + lowest * loader.byte_count;
        const u32 bytes = (highest - lowest + 1) * loader.byte_count;
        if (memory.PhysicalBytesFrom(addr) < bytes) {
            return fail(VertexData);
        }
        const u8* data = memory.GpuRead(addr, bytes);
        if (data == nullptr) {
            return fail(VertexData);
        }
        memory.NoteGpuReference(addr, bytes, Memory::GpuReference::VertexData);
        h = Common::HashCombine(h, Common::ComputeHash64(data, bytes));
    }
    parts[20] = std::exchange(h, 0);

    // The textures: what is in memory, and how often the GPU wrote there (what it renders is
    // newer than memory). The list's own target only where the draw reads what the list drew
    // itself before, inside the area the first draw overwrote.
    const auto& framebuffer = r.framebuffer.framebuffer;
    const PAddr own_color = framebuffer.GetColorBufferPhysicalAddress();
    const PAddr own_depth = framebuffer.GetDepthBufferPhysicalAddress();
    const u32 fb_width = framebuffer.GetWidth();
    const u32 fb_height = framebuffer.GetHeight();
    const u32 color_bytes =
        fb_width * fb_height * FramebufferRegs::BytesPerColorPixel(framebuffer.color_format);
    const u32 depth_bytes =
        fb_width * fb_height * FramebufferRegs::BytesPerDepthPixel(framebuffer.depth_format);
    const auto overlaps = [](PAddr a, u32 a_size, PAddr b, u32 b_size) {
        return a_size != 0 && b_size != 0 && u64{a} < u64{b} + b_size && u64{b} < u64{a} + a_size;
    };
    const bool first_draw = repeat.checking ? repeat.at == 0 : repeat.keys.empty();
    const Common::Rectangle<s32>& area = repeat.checking ? repeat.record->area : repeat.area;
    using TextureType = TexturingRegs::TextureConfig::TextureType;
    const auto textures = r.texturing.GetTextures();
    for (u32 unit = 0; unit < textures.size(); unit++) {
        const auto& texture = textures[unit];
        if (!texture.enabled) {
            continue;
        }
        const TextureType type = unit == 0 ? texture.config.type.Value() : TextureType::Texture2D;
        if (type == TextureType::Shadow2D || type == TextureType::ShadowCube) {
            return fail(ShadowTexture);
        }
        const u32 width = texture.config.width;
        const u32 height = texture.config.height;
        const u32 nibbles = TextureNibbles(texture.format);
        const u32 bytes = width * height * nibbles / 2;
        std::array<PAddr, 6> faces{texture.config.GetPhysicalAddress()};
        u32 face_count = 1;
        if (type == TextureType::TextureCube) {
            using Face = TexturingRegs::CubeFace;
            face_count = 6;
            for (u32 face = 0; face < 6; face++) {
                faces[face] = r.texturing.GetCubePhysicalAddress(static_cast<Face>(face));
            }
        }
        for (u32 face = 0; face < face_count; face++) {
            const PAddr addr = faces[face];
            if (overlaps(addr, bytes, own_depth, depth_bytes)) {
                return fail(OwnDepthRead);
            }
            if (overlaps(addr, bytes, own_color, color_bytes)) {
                // The target itself, the way the draw reads it (texture coordinate set)
                const u32 set = unit == 2 && r.texturing.main_config.texture2_use_coord1 ? 1 : unit;
                Common::Vec2<f32> low{};
                Common::Vec2<f32> high{};
                if (first_draw || type != TextureType::Texture2D || addr != own_color ||
                    width != fb_width || height != fb_height ||
                    nibbles * 4 !=
                        FramebufferRegs::BytesPerColorPixel(framebuffer.color_format) * 8 ||
                    !SmallDrawTextureSpan(is_indexed, set, low, high) || low.x < 0.f ||
                    low.y < 0.f || high.x > 1.f || high.y > 1.f) {
                    if (!repeat.checking) {
                        repeat.why_text += fmt::format(
                            "; unit {} reads the target {:08X} ({:08X} {}x{} format {}): first "
                            "{}, type {}, span {},{}-{},{}, {} vertices, gs {}",
                            unit, addr, own_color, width, height, static_cast<u32>(texture.format),
                            first_draw, static_cast<u32>(type), low.x, low.y, high.x, high.y,
                            regs.internal.pipeline.num_vertices,
                            static_cast<u32>(regs.internal.pipeline.use_gs.Value()));
                    }
                    return fail(OwnColourRead);
                }
                // A filtered read takes in the texel beside as well
                const bool linear =
                    texture.config.mag_filter == TexturingRegs::TextureConfig::Linear ||
                    texture.config.min_filter == TexturingRegs::TextureConfig::Linear;
                const f32 margin = linear ? 1.f : 0.f;
                if (low.x * width - margin < static_cast<f32>(area.left) ||
                    high.x * width + margin > static_cast<f32>(area.right) ||
                    low.y * height - margin < static_cast<f32>(area.bottom) ||
                    high.y * height + margin > static_cast<f32>(area.top)) {
                    return fail(OwnColourOutside);
                }
                h = Common::HashCombine(h, u64{0x6F776E}); // "own"
                continue;
            }
            const u32 writes = memory.GpuWriteCount(addr, bytes);
            u64 content{};
            const auto known = std::ranges::find_if(repeat.textures, [&](const auto& t) {
                return t.addr == addr && t.size == bytes && t.writes == writes;
            });
            if (known != repeat.textures.end()) {
                content = known->hash;
            } else {
                repeat.texture_bytes += bytes;
                if (bytes == 0 || repeat.texture_bytes > ListRepeat::MOST_TEXTURE_BYTES ||
                    memory.PhysicalBytesFrom(addr) < bytes) {
                    if (!repeat.checking) {
                        repeat.why_text += fmt::format(
                            "; unit {} texture {:08X} {}x{} format {} type {}: {} bytes, {} in "
                            "all, {} textures before, {} bytes in its memory",
                            unit, addr, width, height, static_cast<u32>(texture.format),
                            static_cast<u32>(type), bytes, repeat.texture_bytes,
                            repeat.textures.size(), memory.PhysicalBytesFrom(addr));
                    }
                    return fail(TooManyTextureBytes);
                }
                const u8* data = memory.GpuRead(addr, bytes);
                if (data == nullptr) {
                    return fail(TextureData);
                }
                memory.NoteGpuReference(addr, bytes, Memory::GpuReference::Texture);
                content = Common::HashCombine(Common::ComputeHash64(data, bytes), u64{writes});
                repeat.textures.push_back({addr, bytes, writes, content});
            }
            h = Common::HashCombine(h, content);
        }
    }
    parts[21] = h;
    key = Common::ComputeHash64(parts.data(), sizeof(parts));
    return true;
}

} // namespace Pica
