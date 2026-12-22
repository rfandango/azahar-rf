// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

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
#include "video_core/pica/pica_debug.h"
#include "video_core/pica/used_of_light.h"
#include "video_core/pica/vertex_loader.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/shader/debug_data.h"
#include "video_core/shader/shader.h"
#include "video_core/shader/shader_interpreter.h"
#include "video_core/work_rules.h"

namespace Pica {

namespace {

/// For the hitch summary: how much of a list that a command list calls into is what was at
/// that address the last time it was called. Emulation thread only.
void MeasureCalledList(const u8* data, u32 size, PAddr address) {
    static std::unordered_map<PAddr, std::vector<u32>> last_lists;
    if (!data || size < 4) {
        return;
    }
    // A game that calls into ever new places is not to fill the memory with them
    if (last_lists.size() > 4096) {
        last_lists.clear();
    }
    std::vector<u32> list(size / 4);
    std::memcpy(list.data(), data, list.size() * 4);
    std::vector<u32>& previous = last_lists[address];
    const std::size_t common = std::min(list.size(), previous.size());
    u32 same = 0;
    for (std::size_t i = 0; i < common; i++) {
        same += list[i] == previous[i];
    }
    Common::Hitches::NoteCalledListWords(static_cast<u32>(list.size()), same,
                                         list.size() == previous.size() && same == list.size());
    previous = std::move(list);
}

/// For the hitch summary: whether a draw finds the registers as they were the last time a draw
/// was issued from the same place of the same command list, and if not, where they differ.
/// Left out of the comparison are the registers that data only passes through on its way
/// elsewhere (uniform values, shader code, lookup tables, fixed attributes), the ones that say
/// where the command list is, and the two a draw is started with. Emulation thread only.
void MeasureDrawSite(PAddr list, u32 index, const std::array<u32, 0x300>& now) {
    using Common::Hitches::DrawSite;
    static std::unordered_map<u64, std::array<u32, 0x300>> last_registers;
    static const std::array<bool, 0x300> passes_through = [] {
        std::array<bool, 0x300> flags{};
        const auto mark = [&flags](u32 first, u32 last) {
            for (u32 id = first; id <= last; id++) {
                flags[id] = true;
            }
        };
        mark(0x000, 0x03F); // Interrupts and the end of a list
        mark(0x0AF, 0x0B7); // Procedural texture tables
        mark(0x0E6, 0x0EF); // Fog table
        mark(0x1C5, 0x1CF); // Lighting tables
        mark(0x22E, 0x22F); // The two a draw is started with
        mark(0x232, 0x235); // Fixed attribute
        mark(0x238, 0x23D); // Where the command list is
        mark(0x25F, 0x25F); // Primitive restart
        mark(0x290, 0x298); // Geometry shader uniforms
        mark(0x29B, 0x2A3); // Geometry shader code
        mark(0x2A5, 0x2AD); // Geometry shader operand descriptors
        mark(0x2C0, 0x2C8); // Vertex shader uniforms
        mark(0x2CB, 0x2D3); // Vertex shader code
        mark(0x2D5, 0x2DD); // Vertex shader operand descriptors
        return flags;
    }();

    if (last_registers.size() > 20000) {
        last_registers.clear();
    }
    Common::Hitches::NoteDrawSite(DrawSite::Draws);
    const auto [it, fresh] = last_registers.try_emplace((static_cast<u64>(list) << 32) | index);
    if (fresh) {
        Common::Hitches::NoteDrawSite(DrawSite::Fresh);
    } else {
        const std::array<u32, 0x300>& before = it->second;
        std::array<bool, 0x300 / 0x40> differs{};
        bool any = false;
        for (u32 id = 0; id < 0x300; id++) {
            if (now[id] != before[id] && !passes_through[id]) {
                differs[id / 0x40] = true;
                any = true;
            }
        }
        if (!any) {
            Common::Hitches::NoteDrawSite(DrawSite::Same);
        } else {
            if (differs[1]) {
                Common::Hitches::NoteDrawSite(DrawSite::Rasterizer);
            }
            if (differs[2] || differs[3]) {
                Common::Hitches::NoteDrawSite(DrawSite::Texturing);
            }
            if (differs[4]) {
                Common::Hitches::NoteDrawSite(DrawSite::Framebuffer);
            }
            if (differs[5] || differs[6] || differs[7]) {
                Common::Hitches::NoteDrawSite(DrawSite::Lighting);
            }
            if (differs[8] || differs[9]) {
                Common::Hitches::NoteDrawSite(DrawSite::Geometry);
            }
            if (differs[10]) {
                Common::Hitches::NoteDrawSite(DrawSite::GeometryShader);
            }
            if (differs[11]) {
                Common::Hitches::NoteDrawSite(DrawSite::VertexShader);
            }
        }
    }
    it->second = now;
}

} // Anonymous namespace

MICROPROFILE_DEFINE(GPU_Drawing, "GPU", "Drawing", MP_RGB(50, 50, 240));

using namespace DebugUtils;

// Class representing implementation details of each internal register
// The set/get pattern is used instead of a bitfield union to allow
// constexpr evaluation.
class RegImplInfo {
private:
    using NeedsSpecialHandlingBF = BitField<0, 1, u16>;
    using SupportsBatchBF = BitField<1, 1, u16>;
    using RegsUntilSpecialBF = BitField<2, 14, u16>;

    u16 raw{};

public:
    constexpr bool NeedsSpecialHandling() const {
        return NeedsSpecialHandlingBF::ExtractValue(raw) != 0;
    }

    constexpr void SetNeedsSpecialHandling() {
        raw = (raw & ~NeedsSpecialHandlingBF::mask) | NeedsSpecialHandlingBF::FormatValue(1);
    }

    constexpr bool SupportsBatch() const {
        return SupportsBatchBF::ExtractValue(raw) != 0;
    }

    constexpr void SetSupportsBatch() {
        raw = (raw & ~SupportsBatchBF::mask) | SupportsBatchBF::FormatValue(1);
    }

    constexpr u16 RegsUntilSpecial() const {
        return RegsUntilSpecialBF::ExtractValue(raw);
    }

    constexpr void SetRegsUntilSpecial(u16 value) {
        raw = (raw & ~RegsUntilSpecialBF::mask) | RegsUntilSpecialBF::FormatValue(value);
    }
};

PicaCore::PicaCore(Memory::MemorySystem& memory_, std::shared_ptr<DebugContext> debug_context_)
    : memory{memory_}, debug_context{std::move(debug_context_)},
      geometry_pipeline{regs.internal, gs_unit, gs_setup},
      shader_engine{CreateEngine(Settings::values.use_shader_jit.GetValue())},
      few_vertices_engine{CreateEngine(false)}, list_repeat{std::make_unique<ListRepeat>()} {
    InitializeRegs();
    dirty_regs.SetAllDirty();

    const auto submit_vertex = [this](const AttributeBuffer& buffer) {
        const auto add_triangle = [this](const OutputVertex& v0, const OutputVertex& v1,
                                         const OutputVertex& v2) {
            rasterizer->AddTriangle(v0, v1, v2);
        };
        const auto vertex = OutputVertex(regs.internal.rasterizer, buffer);
        primitive_assembler.SubmitVertex(vertex, add_triangle);
    };

    gs_unit.SetVertexHandlers(submit_vertex, [this]() { primitive_assembler.SetWinding(); });
    geometry_pipeline.SetVertexHandler(submit_vertex);

    primitive_assembler.Reconfigure(PipelineRegs::TriangleTopology::List);
}

PicaCore::~PicaCore() = default;

void PicaCore::InitializeRegs() {
    // Values initialized by GSP
    regs.internal.irq_autostop = 1;
    regs.internal.irq_mask = 0xFFFFFFF0;
    // Older versions of libctru didn't initialize this, initialize it here to avoid endless black
    // screen. Not needed on actual hardware due to previous software already having set it up
    regs.internal.irq_compare = 0x12345678;

    auto& framebuffer_top = regs.framebuffer_config[0];
    auto& framebuffer_sub = regs.framebuffer_config[1];

    // Set framebuffer defaults from nn::gx::Initialize
    framebuffer_top.address_left1 = 0x181E6000;
    framebuffer_top.address_left2 = 0x1822C800;
    framebuffer_top.address_right1 = 0x18273000;
    framebuffer_top.address_right2 = 0x182B9800;
    framebuffer_sub.address_left1 = 0x1848F000;
    framebuffer_sub.address_left2 = 0x184C7800;

    framebuffer_top.width.Assign(240);
    framebuffer_top.height.Assign(400);
    framebuffer_top.stride = 3 * 240;
    framebuffer_top.color_format.Assign(PixelFormat::RGB8);
    framebuffer_top.active_fb = 0;

    framebuffer_sub.width.Assign(240);
    framebuffer_sub.height.Assign(320);
    framebuffer_sub.stride = 3 * 240;
    framebuffer_sub.color_format.Assign(PixelFormat::RGB8);
    framebuffer_sub.active_fb = 0;

    // Tales of Abyss expects this register to have the following default values.
    auto& gs = regs.internal.gs;
    gs.max_input_attribute_index.Assign(1);
    gs.shader_mode.Assign(ShaderRegs::ShaderMode::VS);
}

void PicaCore::BindRasterizer(VideoCore::RasterizerInterface* rasterizer) {
    this->rasterizer = rasterizer;
}

void PicaCore::SetInterruptHandler(Service::GSP::InterruptHandler& signal_interrupt) {
    this->signal_interrupt = signal_interrupt;
}

static consteval std::array<RegImplInfo, RegsInternal::NUM_REGS> BuildRegImplFlagsLUT() {
    std::array<RegImplInfo, RegsInternal::NUM_REGS> table{};

    // Marks the register as needing special handling.
    const auto mark_special = [&table](u32 index) { table[index].SetNeedsSpecialHandling(); };

    // Marks the register as supporting batch writes.
    const auto mark_batch = [&table](u32 index) { table[index].SetSupportsBatch(); };

    // Single registers
    mark_special(PICA_REG_INDEX(irq_request));
    mark_special(PICA_REG_INDEX(pipeline.triangle_topology));
    mark_special(PICA_REG_INDEX(pipeline.restart_primitive));
    mark_special(PICA_REG_INDEX(pipeline.vs_default_attributes_setup.index));
    mark_special(PICA_REG_INDEX(pipeline.trigger_draw));
    mark_special(PICA_REG_INDEX(pipeline.trigger_draw_indexed));
    mark_special(PICA_REG_INDEX(gs.bool_uniforms));
    mark_special(PICA_REG_INDEX(vs.output_mask));
    mark_special(PICA_REG_INDEX(vs.bool_uniforms));

    // Array based registers
    for (u32 i = 0; i < 2; ++i) {
        mark_special(PICA_REG_INDEX(pipeline.command_buffer.trigger[0]) + i);
    }
    for (u32 i = 0; i < 3; ++i) {
        mark_special(PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[0]) + i);
        mark_batch(PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[0]) + i);
    }
    for (u32 i = 0; i < 4; ++i) {
        mark_special(PICA_REG_INDEX(vs.int_uniforms[0]) + i);
        mark_special(PICA_REG_INDEX(gs.int_uniforms[0]) + i);
    }
    for (u32 i = 0; i < 8; ++i) {
        mark_special(PICA_REG_INDEX(gs.uniform_setup.set_value[0]) + i);
        mark_batch(PICA_REG_INDEX(gs.uniform_setup.set_value[0]) + i);
        mark_special(PICA_REG_INDEX(vs.uniform_setup.set_value[0]) + i);
        mark_batch(PICA_REG_INDEX(vs.uniform_setup.set_value[0]) + i);
        mark_special(PICA_REG_INDEX(gs.program.set_word[0]) + i);
        mark_batch(PICA_REG_INDEX(gs.program.set_word[0]) + i);
        mark_special(PICA_REG_INDEX(vs.program.set_word[0]) + i);
        mark_batch(PICA_REG_INDEX(vs.program.set_word[0]) + i);
        mark_special(PICA_REG_INDEX(gs.swizzle_patterns.set_word[0]) + i);
        mark_batch(PICA_REG_INDEX(gs.swizzle_patterns.set_word[0]) + i);
        mark_special(PICA_REG_INDEX(vs.swizzle_patterns.set_word[0]) + i);
        mark_batch(PICA_REG_INDEX(vs.swizzle_patterns.set_word[0]) + i);
        mark_special(PICA_REG_INDEX(lighting.lut_data[0]) + i);
        mark_batch(PICA_REG_INDEX(lighting.lut_data[0]) + i);
        mark_special(PICA_REG_INDEX(texturing.fog_lut_data[0]) + i);
        mark_batch(PICA_REG_INDEX(texturing.fog_lut_data[0]) + i);
        mark_special(PICA_REG_INDEX(texturing.proctex_lut_data[0]) + i);
        mark_batch(PICA_REG_INDEX(texturing.proctex_lut_data[0]) + i);
    }

    // Build distances to next special register.
    u16 regs_since_special = std::numeric_limits<u16>::max();
    for (size_t i = RegsInternal::NUM_REGS; i-- > 0;) {
        if (table[i].NeedsSpecialHandling()) {
            regs_since_special = 0;
        }
        table[i].SetRegsUntilSpecial(regs_since_special);
        if (regs_since_special != std::numeric_limits<u16>::max()) {
            regs_since_special++;
        }
    }

    return table;
}

static constexpr std::array<RegImplInfo, RegsInternal::NUM_REGS> reg_impl_flags_lut =
    BuildRegImplFlagsLUT();

/**
 * This is the main loop for processing GPU command lists. On Azahar, it's the most
 * CPU expensive function (excluding the inner Draw calls) due to applications submitting
 * 10-50 command lists per frame, each with hundreds of commands in them. For this reason,
 * it is important that this function is well optimized to reduce the load on the CPU.
 *
 * Each command in the list has the following properties:
 *  - Commands come in [value (32 bit), header (32 bit)] pairs, most of the time.
 *  - The register ID that the 32 bit value should be written to is stored in the header.
 *  - The mask of bits that should be written comes in the header
 *    (to be able to write individual bytes of the 4-byte register)
 *  - Commands can have an extra length N, which means that N extra words follow
 *    after the header word.
 *    - If group_command is set in the header, N sequential registers are
 *      written to starting from the ID + 1 specified in the header.
 *    - If group_command is not set, the same register is written
 *      to with the N extra words. This is used for things like shader uploads
 *      which has a single register ID.
 *
 * Regarding implementation details, we store all register values in an array,
 * as well as a dirty array to indicate which registers have changed since
 * the last draw. Some registers need special handling, as they are "trigger"
 * registers that start the draw, or store the data in the shader units.
 *
 * To be able to determine if a register is special, we use a lookup table
 * generated by BuildRegImplFlagsLUT(). This allows determining if a register
 * is special or not in O(1). This LUT also determines if a register has
 * support for batch handling (extra_data_length != 0 && group_command == 0)
 * and the amount of commands away from the next special register, useful for
 * sequential writes (extra_data_length != 0 && group_command == 1).
 *
 * As much as possible, we want to target the following optimizations:
 *  - We should prevent branches and jumps to functions if they are not needed.
 *  - We should clearly separate special command handling from normal commands
 *    that are much cheaper to handle.
 *  - Commands with extra length should be processed in batch if possible.
 *  - Vectorization should be used as much as possible.
 *
 * On the other hand, if PICA debugging is enabled we should avoid optimizations
 * that would make debugging more complicated.
 */
void PicaCore::ProcessCmdList(PAddr list, u32 size, bool ignore_list) [[hot]] {
    CHECKED_GPU_SIDE("PicaCore::ProcessCmdList");
    if (ignore_list) {
        list_handover.ClearCommandListCopy();
        signal_interrupt(Service::GSP::InterruptId::P3D, delay_generator.CalculateAndResetDelay());
        return;
    }

    const u8* head = list_handover.TakeCommandListCopy();
    if (head == nullptr) {
        head = memory.GetPhysicalPointer(list);
    }

    // A list sent again unchanged need not be drawn again: see ListRepeat
    ListRepeat& repeat = *list_repeat;
    repeat.record = nullptr;
    const bool followed = head != nullptr && !debug_context && !run_ahead_suppressed &&
                          rasterizer->KeepsListResults()
#ifdef CITRA_ENABLE_TRACE_MARKERS
                          && !VideoCore::FrameStateDump::IsActive()
#endif
        ;
    // Where it draws. A list that draws nothing has nothing to put back, and is given no record:
    // games send many (a dozen a frame and more), which would push out those of lists that do.
    const std::optional<u64> drawn_at = followed ? ListRole(head, size) : std::nullopt;
    if (followed && !drawn_at) {
        repeat.ends[NoDraws].fetch_add(1, std::memory_order_relaxed);
    } else if (followed) {
        repeat.clock++;
        // How many lists that draw there came before it since the last transfer
        const u64 role = *drawn_at;
        u32 ordinal = 0;
        if (role != 0) {
            auto count = std::ranges::find(repeat.role_counts, role, &std::pair<u64, u32>::first);
            if (count == repeat.role_counts.end()) {
                if (repeat.role_counts.size() >= 64) {
                    repeat.role_counts.clear();
                }
                repeat.role_counts.emplace_back(role, 0);
                count = std::prev(repeat.role_counts.end());
            }
            ordinal = count->second++;
        }
        // Its record: the one of its address, else the nearest one of a list that drew where it
        // draws, in its place, that has not come since the last transfer, a little before or
        // after it in memory and of about its size. (Its keys say whether it is the same.)
        // Games that send from two buffers in turn have a list of the other buffer come in
        // between, far off: that one is not taken (Monster Hunter 4's stay where they are).
        auto found = std::ranges::find_if(repeat.records, [&](const ListRepeat::Record& r) {
            return r.addr == list && r.size == size && r.used != 0;
        });
        if (found == repeat.records.end() && role != 0) {
            u32 nearest = ListRepeat::MOST_MOVED + 1;
            for (auto r = repeat.records.begin(); r != repeat.records.end(); ++r) {
                const u32 distance = r->addr > list ? r->addr - list : list - r->addr;
                if (r->role == role && r->ordinal == ordinal && r->used != 0 &&
                    r->used <= repeat.transfer_clock && distance < nearest &&
                    ListRepeatPolicy::RoleMoveAcceptable(distance, r->size, size)) {
                    nearest = distance;
                    found = r;
                }
            }
            if (found != repeat.records.end()) {
                found->addr = list;
                found->size = size;
                repeat.found_by_role.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (found == repeat.records.end()) {
            found = std::ranges::min_element(repeat.records, {}, &ListRepeat::Record::used);
            if (found->kept) {
                rasterizer->ReleaseListResult(static_cast<u32>(found - repeat.records.begin()));
            }
            *found = ListRepeat::Record{.addr = list, .size = size};
        }
        found->role = role;
        found->ordinal = ordinal;
        found->used = repeat.clock;
        repeat.record = &*found;
        if (found->kept && found->repeatable && RunListChecking(head, size)) {
            repeat.record = nullptr;
            return;
        }
        if (repeat.clock < found->record_after) {
            // It changes from one run to the next: not keyed for a while
            repeat.record = nullptr;
            repeat.ends[BackedOff].fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        repeat.ends[NotFollowed].fetch_add(1, std::memory_order_relaxed);
    }
    if (repeat.record != nullptr) {
        repeat.checking = false;
        repeat.keys.clear();
        repeat.key_parts.clear();
        repeat.textures.clear();
        repeat.repeatable = true;
        repeat.why = Same;
        repeat.first = true;
        repeat.used_gs = false;
        repeat.gs_seen = false;
        repeat.kept_during = 0;
        repeat.not_drawn_before = rasterizer->DrawsNotDrawn();
        repeat.first_view = true;
        repeat.view = {};
        repeat.view_color = 0;
        repeat.writes_depth = false;
        repeat.vertices = 0;
        repeat.texture_bytes = 0;
    }
    cmd_list.Reset(list, head, size);
    RunCommands();

    if (repeat.verify_pending) {
        // The list found unchanged was drawn after all: what it drew against what was kept
        repeat.verify_pending = false;
        ListRepeat::Record* const record =
            &*std::ranges::find_if(repeat.records, [&](const ListRepeat::Record& r) {
                return r.addr == list && r.size == size && r.used == repeat.clock;
            });
        if (record->kept && record->kept_draws >= record->keys.size()) {
            VerifyKeptImage(list, static_cast<u32>(record - repeat.records.data()));
        }
    }

    if (ListRepeat::Record* const record = repeat.record) {
        // The run was recorded: kept if it was the run before as well
        repeat.record = nullptr;
        const bool repeatable = repeat.repeatable && !repeat.keys.empty() &&
                                primitive_assembler.IsEmpty() && geometry_pipeline.IsEmpty();
        const bool same = repeatable && record->repeatable && repeat.keys == record->keys;
        u32 end = repeat.why;
        if (repeat.repeatable) {
            end = repeat.keys.empty()              ? NoDraws
                  : !primitive_assembler.IsEmpty() ? AssemblerAtEnd
                  : !geometry_pipeline.IsEmpty()   ? GsBusyAtEnd
                  : !same && record->keys.empty()  ? FirstRun
                  : !same                          ? Differed
                                                   : Same;
        }
        const u32 slot = static_cast<u32>(record - repeat.records.data());
        // The draws at the start that are the same as the run before
        u32 leading = 0;
        if (repeatable && record->repeatable) {
            const std::size_t draws = std::min(repeat.keys.size(), record->keys.size());
            while (leading < draws && repeat.keys[leading] == record->keys[leading]) {
                leading++;
            }
        }
        if (same) {
            record->changed = 0;
            // All of it: an image of the whole run, in place of one of its first draws
            const u32 all = static_cast<u32>(repeat.keys.size());
            if (record->kept && record->kept_draws != all) {
                rasterizer->ReleaseListResult(slot);
                record->kept = false;
            }
            if (!record->kept) {
                end = KeepRunImage(slot, all);
            }
        } else {
            // The kept image stays good where it is of this run's first draws: kept during it,
            // or kept before of draws this run made the same (its keys replace those below)
            const bool image_of_this_run =
                record->kept &&
                (repeat.kept_during == record->kept_draws ||
                 (record->kept_draws < record->keys.size() && leading >= record->kept_draws));
            if (record->kept && !image_of_this_run) {
                rasterizer->ReleaseListResult(slot);
                record->kept = false;
            }
            if (repeat.keys.size() >= 64 && record->keys.size() >= 64 && repeat.long_told < 40 &&
                leading < repeat.keys.size()) {
                // Measuring: where long lists differ from run to run
                repeat.long_told++;
                std::string differ;
                if (leading < repeat.key_parts.size() && leading < record->key_parts.size()) {
                    for (u32 part = 0; part < ListRepeat::KEY_PARTS; part++) {
                        if (repeat.key_parts[leading][part] != record->key_parts[leading][part]) {
                            differ += fmt::format(" {}", part);
                        }
                    }
                }
                LOG_INFO(HW_GPU,
                         "List {:08X} of {} draws differed from its run before at draw {}"
                         " (parts{}), kept image of {} draws",
                         list, repeat.keys.size(), leading, differ,
                         record->kept ? record->kept_draws : 0u);
            }
            record->stable = ListRepeatPolicy::ShouldKeepPrefix(leading) ? leading : 0;
            if (record->stable == 0) {
                record->changed =
                    std::min<u32>(record->changed + 1, ListRepeatPolicy::Thresholds::MAX_CHANGED_STREAK);
                if (const u64 next =
                        ListRepeatPolicy::NextRecordAfterDiff(repeat.clock, record->changed);
                    next != 0) {
                    record->record_after = next;
                }
            } else {
                record->changed = 0;
            }
        }
        if (end == Differed) {
            // Where the run differs from the one before: the first draw, and its parts
            const std::size_t draws = std::min(repeat.keys.size(), record->keys.size());
            std::size_t at = 0;
            while (at < draws && repeat.keys[at] == record->keys[at]) {
                at++;
            }
            std::string differ;
            if (at < draws && at < repeat.key_parts.size() && at < record->key_parts.size()) {
                for (u32 part = 0; part < ListRepeat::KEY_PARTS; part++) {
                    if (repeat.key_parts[at][part] != record->key_parts[at][part]) {
                        differ += fmt::format(" {}", part);
                    }
                }
            }
            repeat.why_text += fmt::format("; {} draws against {}, first different draw {}, "
                                           "parts{}",
                                           repeat.keys.size(), record->keys.size(), at, differ);
        }
        record->repeatable = repeatable;
        record->keys = repeat.keys;
        record->key_parts = repeat.key_parts;
        if (repeatable && rasterizer->DrawsNotDrawn() == repeat.not_drawn_before) {
            // Every draw keyed, and drawn: what the run left is known, for the lists after it
            record->with_depth = repeat.with_depth;
            record->colour_addr = repeat.color;
            record->depth_addr = repeat.depth;
            record->colour_bytes = repeat.color_bytes;
            record->depth_bytes = repeat.depth_bytes;
            if (!record->kept) {
                record->area = repeat.area;
            }
            NoteListResult(slot);
        }
        repeat.ends[end].fetch_add(1, std::memory_order_relaxed);
        if (ListRepeat::IsBottomScreen(repeat.view)) {
            repeat.bottom_ends[end].fetch_add(1, std::memory_order_relaxed);
        }
        if (end == Differed && ListRepeat::IsBottomScreen(repeat.view) && repeat.bottom_told < 40 &&
            repeat.clock >= repeat.bottom_told_clock + 400) {
            // Measuring: where the bottom screen's lists differ while one plays, now and then
            repeat.bottom_told++;
            repeat.bottom_told_clock = repeat.clock;
            LOG_INFO(HW_GPU, "Bottom-screen list {:08X} ({} bytes, role {:016X}/{}) differed{}",
                     list, size, record->role, record->ordinal, repeat.why_text);
        }
        if (end != Same && (end != FirstRun || ListRepeat::IsBottomScreen(repeat.view)) &&
            repeat.told.size() < 96 &&
            std::ranges::find(repeat.told, std::pair{list, end}) == repeat.told.end()) {
            repeat.told.emplace_back(list, end);
            LOG_INFO(HW_GPU,
                     "List {:08X} ({} bytes) not kept: reason {} after {} draws{}; first draw into "
                     "{:08X}, viewport {}x{}{}",
                     list, size, end, repeat.keys.size(), repeat.why_text, repeat.view_color,
                     std::abs(repeat.view.GetWidth()), std::abs(repeat.view.GetHeight()),
                     ListRepeat::IsBottomScreen(repeat.view) ? " (bottom screen)" : "");
        }
        repeat.why_text.clear();
    }
}

void PicaCore::RunCommands() [[hot]] {
    bool stop_requested = false;
    bool skip_fast_path = false;
    const ListRepeat& repeat = *list_repeat;
    while (cmd_list.current_index < cmd_list.length) {
        if (stop_requested) [[unlikely]] {
            break;
        }
        if (repeat.checking && repeat.different) [[unlikely]] {
            // A list being checked turned out different: it is carried out anew
            break;
        }
        if (cmd_list.current_index % 2 != 0) {
            cmd_list.current_index++;
        }

        // Early path that processes commands in batches of 4. If any of the commands
        // needs special handling or has extra length it stops and falls back to the
        // slower path. This pattern allows the compiler to auto-vectorize the function
        // if the current ISA allows it (that's why we process in batches of 4
        // as most SIMD operations work with 128 bit registers). MSVC is not able to
        // auto-vectorize this part with SSE4.2, due to the LUT read, instead it just
        // unrolls the loop. Other ISAs and/or compilers may be able to do it,
        // that's why it was decided to keep the structure like this.
        if (!debug_context) [[likely]] {
            if (!skip_fast_path) {
                constexpr u32 batch_size = 4;
                u32 index = cmd_list.current_index;
                u32 ids[batch_size], values[batch_size], masks[batch_size];
                u32 run = 0;

                while (run < batch_size && index + 1 < cmd_list.length) {
                    const u32 value = cmd_list.head[index];
                    const CommandHeader header{cmd_list.head[index + 1]};

                    // If extra handling is needed stop and fallback to slower path.
                    if (header.extra_data_length != 0 || header.cmd_id >= RegsInternal::NUM_REGS ||
                        reg_impl_flags_lut[header.cmd_id].NeedsSpecialHandling()) {
                        skip_fast_path = true;
                        break;
                    }

                    ids[run] = header.cmd_id;
                    values[run] = value;
                    masks[run] = header.parameter_mask;
                    ++run;
                    index += 2;
                }

                // Process the commands that we have read so far (up to 4).
                if (run > 0) {
                    delay_generator.AddCommands(run);
                    for (u32 i = 0; i < run; ++i) {
                        const u32 id = ids[i];
                        const u32 write_mask = ExpandBitsToBytes[masks[i]];
                        const u32 old_value = regs.internal.reg_array[id];
                        const u32 new_value = (old_value & ~write_mask) | (values[i] & write_mask);
                        // Games set their materials anew before every draw, mostly to what
                        // they are: that is not a change
                        if (new_value == old_value) {
                            continue;
                        }
                        if (sw_batch_open && id < FIRST_VERTEX_REG) [[unlikely]] {
                            FlushSoftwareBatch();
                        }
                        regs.internal.reg_array[id] = new_value;
                        dirty_regs.Set(id);
                    }
                    cmd_list.current_index = index;

                    // Continue from the while loop in case we reached the end of the list.
                    continue;
                }
            }
        }
        // Slow path, command needs special handling.

        skip_fast_path = false;

        // Read the header and the value to write.
        const u32 value = cmd_list.head[cmd_list.current_index++];
        const CommandHeader header{cmd_list.head[cmd_list.current_index++]};

        // Write to the requested PICA register.
        WriteInternalReg(header.cmd_id, value, header.parameter_mask, stop_requested);

        // Write any extra paramters as well.
        const u32 count = header.extra_data_length;
        if (count == 0)
            continue;

        if (debug_context) [[unlikely]] {
            // Fallback to per word register writes if debugging is
            // enabled.
            for (u32 i = 0; i < count; ++i) {
                if (stop_requested) [[unlikely]] {
                    break;
                }
                const u32 cmd = header.cmd_id + (header.group_commands ? i + 1 : 0);
                const u32 extra_value = cmd_list.head[cmd_list.current_index++];
                WriteInternalReg(cmd, extra_value, header.parameter_mask, stop_requested);
            }
        } else {
            // Handle commands with extra length.
            const u32* extra = &cmd_list.head[cmd_list.current_index];
            cmd_list.current_index += count;

            if (!header.group_commands) {
                // Same register written count times in a row (program/swizzle upload, LUT, etc.).
                WriteInternalRegBatch(header.cmd_id, extra, count, header.parameter_mask,
                                      stop_requested);
            } else {
                // Sequential registers written from header.cmd_id+1 to header.cmd_id+count.
                WriteInternalRegSequential(header.cmd_id + 1, extra, count, header.parameter_mask,
                                           stop_requested);
            }
        }
    }
    FlushSoftwareBatch();
}

void PicaCore::FlushSoftwareBatch() {
    if (!sw_batch_open) {
        return;
    }
    sw_batch_open = false;
    sw_batch_draws = 0;
    rasterizer->DrawTriangles();
}

// Handle registers which our backend support batch writes.
void PicaCore::HandleSpecialRegBatch(u32 id, const u32* values, u32 count) {
    switch (id) {
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[0]):
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[1]):
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[2]): {
        for (u32 i = 0; i < count; i++) {
            SubmitImmediate(values[i]);
        }
        break;
    }
    case PICA_REG_INDEX(gs.uniform_setup.set_value[0]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[1]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[2]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[3]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[4]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[5]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[6]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[7]): {
        gs_setup.WriteUniformFloatRegRange(regs.internal.gs, values, count);
        break;
    }
    case PICA_REG_INDEX(gs.program.set_word[0]):
    case PICA_REG_INDEX(gs.program.set_word[1]):
    case PICA_REG_INDEX(gs.program.set_word[2]):
    case PICA_REG_INDEX(gs.program.set_word[3]):
    case PICA_REG_INDEX(gs.program.set_word[4]):
    case PICA_REG_INDEX(gs.program.set_word[5]):
    case PICA_REG_INDEX(gs.program.set_word[6]):
    case PICA_REG_INDEX(gs.program.set_word[7]): {
        u32& offset = regs.internal.gs.program.offset;
        if (offset + count > 4096) {
            LOG_ERROR(HW_GPU, "Invalid GS program offset {} count {}", offset, count);
        } else {
            gs_setup.UpdateProgramCodeRange(offset, values, count);
            offset += count;
        }
        break;
    }
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[0]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[1]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[2]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[3]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[4]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[5]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[6]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[7]): {
        u32& offset = regs.internal.gs.swizzle_patterns.offset;
        if (offset + count > gs_setup.GetSwizzleData().size()) {
            LOG_ERROR(HW_GPU, "Invalid GS swizzle pattern offset {} count {}", offset, count);
        } else {
            gs_setup.UpdateSwizzleDataRange(offset, values, count);
            offset += count;
        }
        break;
    }
    case PICA_REG_INDEX(vs.uniform_setup.set_value[0]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[1]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[2]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[3]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[4]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[5]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[6]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[7]): {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        // Profiling builds, in a frame dump: which constants the commands at which address set
        // (for finding the game's code that writes them)
        if (VideoCore::FrameStateDump::IsActive()) [[unlikely]] {
            VideoCore::FrameStateDump::Line(fmt::format(
                "  uniforms from c{} ({} words) set by the command at {:08X}",
                regs.internal.vs.uniform_setup.index.Value(), count,
                cmd_list.addr + cmd_list.current_index * 4));
        }
#endif
        const auto range = vs_setup.WriteUniformFloatRegRange(regs.internal.vs, values, count);
        if (range && !regs.internal.pipeline.gs_unit_exclusive_configuration &&
            regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
            for (u32 i = 0; i < range->count; ++i) {
                const u32 idx = range->first_index + i;
                gs_setup.uniforms.f[idx] = vs_setup.uniforms.f[idx];
            }
        }
        break;
    }
    case PICA_REG_INDEX(vs.program.set_word[0]):
    case PICA_REG_INDEX(vs.program.set_word[1]):
    case PICA_REG_INDEX(vs.program.set_word[2]):
    case PICA_REG_INDEX(vs.program.set_word[3]):
    case PICA_REG_INDEX(vs.program.set_word[4]):
    case PICA_REG_INDEX(vs.program.set_word[5]):
    case PICA_REG_INDEX(vs.program.set_word[6]):
    case PICA_REG_INDEX(vs.program.set_word[7]): {
        u32& offset = regs.internal.vs.program.offset;
        if (offset + count > 512) {
            LOG_ERROR(HW_GPU, "Invalid VS program offset {} count {}", offset, count);
        } else {
            vs_setup.UpdateProgramCodeRange(offset, values, count);
            if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
                regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
                gs_setup.UpdateProgramCodeRange(offset, values, count);
            }
            offset += count;
        }
        break;
    }
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[0]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[1]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[2]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[3]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[4]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[5]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[6]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[7]): {
        u32& offset = regs.internal.vs.swizzle_patterns.offset;
        if (offset + count > vs_setup.GetSwizzleData().size()) {
            LOG_ERROR(HW_GPU, "Invalid VS swizzle pattern offset {} count {}", offset, count);
        } else {
            vs_setup.UpdateSwizzleDataRange(offset, values, count);
            if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
                regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
                gs_setup.UpdateSwizzleDataRange(offset, values, count);
            }
            offset += count;
        }
        break;
    }
    case PICA_REG_INDEX(lighting.lut_data[0]):
    case PICA_REG_INDEX(lighting.lut_data[1]):
    case PICA_REG_INDEX(lighting.lut_data[2]):
    case PICA_REG_INDEX(lighting.lut_data[3]):
    case PICA_REG_INDEX(lighting.lut_data[4]):
    case PICA_REG_INDEX(lighting.lut_data[5]):
    case PICA_REG_INDEX(lighting.lut_data[6]):
    case PICA_REG_INDEX(lighting.lut_data[7]): {
        auto& lut_config = regs.internal.lighting.lut_config;
        lighting_lut_writes++;

        for (u32 i = 0; i < count; i++) {
            const u32 prev =
                std::exchange(lighting
                                  .luts[lut_config.type][(lut_config.index + i) %
                                                         lighting.luts[lut_config.type].size()]
                                  .raw,
                              values[i]);
            lighting.lut_dirty |= (prev != values[i]) << lut_config.type;
        }
        lut_config.index.Assign(lut_config.index + count);
        break;
    }
    case PICA_REG_INDEX(texturing.fog_lut_data[0]):
    case PICA_REG_INDEX(texturing.fog_lut_data[1]):
    case PICA_REG_INDEX(texturing.fog_lut_data[2]):
    case PICA_REG_INDEX(texturing.fog_lut_data[3]):
    case PICA_REG_INDEX(texturing.fog_lut_data[4]):
    case PICA_REG_INDEX(texturing.fog_lut_data[5]):
    case PICA_REG_INDEX(texturing.fog_lut_data[6]):
    case PICA_REG_INDEX(texturing.fog_lut_data[7]): {
        for (u32 i = 0; i < count; i++) {
            const u32 prev = std::exchange(
                fog.lut[(regs.internal.texturing.fog_lut_offset + i) % 128].raw, values[i]);
            fog.lut_dirty |= prev != values[i];
        }
        regs.internal.texturing.fog_lut_offset.Assign(regs.internal.texturing.fog_lut_offset +
                                                      count);
        break;
    }
    case PICA_REG_INDEX(texturing.proctex_lut_data[0]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[1]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[2]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[3]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[4]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[5]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[6]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[7]): {
        auto& index = regs.internal.texturing.proctex_lut_config.index;
        const auto lut_table = regs.internal.texturing.proctex_lut_config.ref_table.Value();

        for (u32 i = 0; i < count; i++) {

            const auto sync_lut = [&](auto& proctex_table) {
                const u32 prev =
                    std::exchange(proctex_table[(index + i) % proctex_table.size()].raw, values[i]);
                proctex.table_dirty |= (prev != values[i]) << u32(lut_table);
            };

            switch (lut_table) {
            case TexturingRegs::ProcTexLutTable::Noise:
                sync_lut(proctex.noise_table);
                break;
            case TexturingRegs::ProcTexLutTable::ColorMap:
                sync_lut(proctex.color_map_table);
                break;
            case TexturingRegs::ProcTexLutTable::AlphaMap:
                sync_lut(proctex.alpha_map_table);
                break;
            case TexturingRegs::ProcTexLutTable::Color:
                sync_lut(proctex.color_table);
                break;
            case TexturingRegs::ProcTexLutTable::ColorDiff:
                sync_lut(proctex.color_diff_table);
                break;
            }
        }
        index.Assign(index + count);
        break;
    }
    }
}

// Handle special registers. This function should also include the
// registers that support batch processing can be submitted
// individually.
void PicaCore::HandleSpecialReg(u32 id, u32 value, bool& stop_requested) {
    switch (id) {
    // Trigger IRQ
    case PICA_REG_INDEX(irq_request):
        // TODO(PabloMK7): This logic is not fully accurate, but close enough:
        // https://problemkaputt.de/gbatek-3ds-gpu-internal-registers-finalize-interrupt-registers.htm
        if (any_byte_match(regs.internal.reg_array[id], regs.internal.irq_compare)) [[likely]] {
            if (list_repeat->checking) {
                // Raised once the list turns out the same, see RunListChecking
                list_repeat->held.emplace_back(Service::GSP::InterruptId::P3D,
                                               delay_generator.CalculateAndResetDelay());
            } else {
                signal_interrupt(Service::GSP::InterruptId::P3D,
                                 delay_generator.CalculateAndResetDelay());
            }
            if (regs.internal.irq_autostop) [[likely]] {
                stop_requested = true;
            }
        }
        break;

    case PICA_REG_INDEX(pipeline.triangle_topology):
        primitive_assembler.Reconfigure(regs.internal.pipeline.triangle_topology);
        break;

    case PICA_REG_INDEX(pipeline.restart_primitive):
        primitive_assembler.Reset();
        break;

    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.index):
        immediate.Reset();
        break;

    // Load default vertex input attributes
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[0]):
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[1]):
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[2]):
        SubmitImmediate(value);
        break;

    case PICA_REG_INDEX(pipeline.gpu_mode):
        // This register likely just enables vertex processing and doesn't need any special handling
        break;

    case PICA_REG_INDEX(pipeline.command_buffer.trigger[0]):
    case PICA_REG_INDEX(pipeline.command_buffer.trigger[1]): {
        // (A list that jumps to others is followed into them for repeating: their draws are
        // keyed as any are, and a check that finds the list different puts `called_next` back,
        // so that the run that follows takes the same copies of them again.)
        const u32 index = static_cast<u32>(id - PICA_REG_INDEX(pipeline.command_buffer.trigger[0]));
        const PAddr addr = regs.internal.pipeline.command_buffer.GetPhysicalAddress(index);
        u32 size = regs.internal.pipeline.command_buffer.GetSize(index);
        // The list as it was when the one that jumps to it was handed over, if it was taken
        // along then: the game may have been told since that all of this is done, and be
        // writing its next lists to the same place
        const u8* head =
            size != 0 ? list_handover.TakenCalledList(memory, addr, size) : nullptr;
        if (head == nullptr && size != 0) {
            if (memory.PhysicalBytesFrom(addr) >= size) {
                head = memory.GpuRead(addr, size);
                memory.NoteGpuReference(addr, size, Memory::GpuReference::CalledList);
            }
            if (head == nullptr) {
                static std::atomic<u32> told{};
                if (told.fetch_add(1, std::memory_order_relaxed) < 8) {
                    LOG_ERROR(HW_GPU,
                              "A command list jumps to {:08X} ({} bytes), which is not in the "
                              "emulated memory: the list ends there",
                              addr, size);
                }
            }
        }
        if (head == nullptr) {
            // Nothing to carry out. (What the command that jumped has left of parameters is
            // read from the beginning of the list jumped to: nothing but zeroes here.)
            static constexpr std::array<u32, LIST_SLACK / sizeof(u32)> NOTHING{};
            head = reinterpret_cast<const u8*>(NOTHING.data());
            size = 0;
        }
        if ((Common::TraceMarkers::Experiments2() & Common::TraceMarkers::MeasureCommandLists) != 0)
            [[unlikely]] {
            MeasureCalledList(head, size, addr);
        }
        cmd_list.Reset(addr, head, size);
        break;
    }

    // It seems like these trigger vertex rendering
    case PICA_REG_INDEX(pipeline.trigger_draw):
    case PICA_REG_INDEX(pipeline.trigger_draw_indexed): {
        const bool is_indexed = (id == PICA_REG_INDEX(pipeline.trigger_draw_indexed));
        DrawArrays(is_indexed);
        break;
    }

    case PICA_REG_INDEX(gs.bool_uniforms):
        gs_setup.WriteUniformBoolReg(regs.internal.gs.bool_uniforms.Value());
        break;

    case PICA_REG_INDEX(gs.int_uniforms[0]):
    case PICA_REG_INDEX(gs.int_uniforms[1]):
    case PICA_REG_INDEX(gs.int_uniforms[2]):
    case PICA_REG_INDEX(gs.int_uniforms[3]): {
        const u32 index = (id - PICA_REG_INDEX(gs.int_uniforms[0]));
        gs_setup.WriteUniformIntReg(index, regs.internal.gs.GetIntUniform(index));
        break;
    }

    case PICA_REG_INDEX(gs.uniform_setup.set_value[0]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[1]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[2]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[3]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[4]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[5]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[6]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[7]): {
        gs_setup.WriteUniformFloatReg(regs.internal.gs, value);
        break;
    }

    case PICA_REG_INDEX(gs.program.set_word[0]):
    case PICA_REG_INDEX(gs.program.set_word[1]):
    case PICA_REG_INDEX(gs.program.set_word[2]):
    case PICA_REG_INDEX(gs.program.set_word[3]):
    case PICA_REG_INDEX(gs.program.set_word[4]):
    case PICA_REG_INDEX(gs.program.set_word[5]):
    case PICA_REG_INDEX(gs.program.set_word[6]):
    case PICA_REG_INDEX(gs.program.set_word[7]): {
        u32& offset = regs.internal.gs.program.offset;
        if (offset >= 4096) {
            LOG_ERROR(HW_GPU, "Invalid GS program offset {}", offset);
        } else {
            gs_setup.UpdateProgramCode(offset, value);
            offset++;
        }
        break;
    }

    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[0]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[1]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[2]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[3]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[4]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[5]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[6]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[7]): {
        u32& offset = regs.internal.gs.swizzle_patterns.offset;
        if (offset >= gs_setup.GetSwizzleData().size()) {
            LOG_ERROR(HW_GPU, "Invalid GS swizzle pattern offset {}", offset);
        } else {
            gs_setup.UpdateSwizzleData(offset, value);
            offset++;
        }
        break;
    }

    case PICA_REG_INDEX(vs.output_mask):
        if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
            regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
            regs.internal.gs.output_mask.Assign(value);
        }
        break;

    case PICA_REG_INDEX(vs.bool_uniforms):
        vs_setup.WriteUniformBoolReg(regs.internal.vs.bool_uniforms.Value());
        if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
            regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
            gs_setup.WriteUniformBoolReg(regs.internal.vs.bool_uniforms.Value());
        }
        break;

    case PICA_REG_INDEX(vs.int_uniforms[0]):
    case PICA_REG_INDEX(vs.int_uniforms[1]):
    case PICA_REG_INDEX(vs.int_uniforms[2]):
    case PICA_REG_INDEX(vs.int_uniforms[3]): {
        const u32 index = (id - PICA_REG_INDEX(vs.int_uniforms[0]));
        vs_setup.WriteUniformIntReg(index, regs.internal.vs.GetIntUniform(index));
        if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
            regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
            gs_setup.WriteUniformIntReg(index, regs.internal.vs.GetIntUniform(index));
        }
        break;
    }

    case PICA_REG_INDEX(vs.uniform_setup.set_value[0]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[1]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[2]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[3]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[4]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[5]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[6]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[7]): {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        if (VideoCore::FrameStateDump::IsActive()) [[unlikely]] {
            VideoCore::FrameStateDump::Line(fmt::format(
                "  uniforms from c{} (1 word) set by the command at {:08X}",
                regs.internal.vs.uniform_setup.index.Value(),
                cmd_list.addr + cmd_list.current_index * 4));
        }
#endif
        const auto index = vs_setup.WriteUniformFloatReg(regs.internal.vs, value);
        if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
            regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No && index) {
            gs_setup.uniforms.f[index.value()] = vs_setup.uniforms.f[index.value()];
        }
        break;
    }

    case PICA_REG_INDEX(vs.program.set_word[0]):
    case PICA_REG_INDEX(vs.program.set_word[1]):
    case PICA_REG_INDEX(vs.program.set_word[2]):
    case PICA_REG_INDEX(vs.program.set_word[3]):
    case PICA_REG_INDEX(vs.program.set_word[4]):
    case PICA_REG_INDEX(vs.program.set_word[5]):
    case PICA_REG_INDEX(vs.program.set_word[6]):
    case PICA_REG_INDEX(vs.program.set_word[7]): {
        u32& offset = regs.internal.vs.program.offset;
        if (offset >= 512) {
            LOG_ERROR(HW_GPU, "Invalid VS program offset {}", offset);
        } else {
            vs_setup.UpdateProgramCode(offset, value);
            if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
                regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
                gs_setup.UpdateProgramCode(offset, value);
            }
            offset++;
        }
        break;
    }

    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[0]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[1]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[2]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[3]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[4]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[5]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[6]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[7]): {
        u32& offset = regs.internal.vs.swizzle_patterns.offset;
        if (offset >= vs_setup.GetSwizzleData().size()) {
            LOG_ERROR(HW_GPU, "Invalid VS swizzle pattern offset {}", offset);
        } else {
            vs_setup.UpdateSwizzleData(offset, value);
            if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
                regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
                gs_setup.UpdateSwizzleData(offset, value);
            }
            offset++;
        }
        break;
    }

    case PICA_REG_INDEX(lighting.lut_data[0]):
    case PICA_REG_INDEX(lighting.lut_data[1]):
    case PICA_REG_INDEX(lighting.lut_data[2]):
    case PICA_REG_INDEX(lighting.lut_data[3]):
    case PICA_REG_INDEX(lighting.lut_data[4]):
    case PICA_REG_INDEX(lighting.lut_data[5]):
    case PICA_REG_INDEX(lighting.lut_data[6]):
    case PICA_REG_INDEX(lighting.lut_data[7]): {
        auto& lut_config = regs.internal.lighting.lut_config;
        lighting_lut_writes++;

        const u32 prev = std::exchange(lighting.luts[lut_config.type][lut_config.index].raw, value);
        lighting.lut_dirty |= (prev != value) << lut_config.type;
        lut_config.index.Assign(lut_config.index + 1);
        break;
    }

    case PICA_REG_INDEX(texturing.fog_lut_data[0]):
    case PICA_REG_INDEX(texturing.fog_lut_data[1]):
    case PICA_REG_INDEX(texturing.fog_lut_data[2]):
    case PICA_REG_INDEX(texturing.fog_lut_data[3]):
    case PICA_REG_INDEX(texturing.fog_lut_data[4]):
    case PICA_REG_INDEX(texturing.fog_lut_data[5]):
    case PICA_REG_INDEX(texturing.fog_lut_data[6]):
    case PICA_REG_INDEX(texturing.fog_lut_data[7]): {
        const u32 prev =
            std::exchange(fog.lut[regs.internal.texturing.fog_lut_offset % 128].raw, value);
        fog.lut_dirty |= prev != value;
        regs.internal.texturing.fog_lut_offset.Assign(regs.internal.texturing.fog_lut_offset + 1);
        break;
    }

    case PICA_REG_INDEX(texturing.proctex_lut_data[0]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[1]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[2]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[3]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[4]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[5]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[6]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[7]): {
        auto& index = regs.internal.texturing.proctex_lut_config.index;
        const auto lut_table = regs.internal.texturing.proctex_lut_config.ref_table.Value();

        const auto sync_lut = [&](auto& proctex_table) {
            const u32 prev = std::exchange(proctex_table[index % proctex_table.size()].raw, value);
            proctex.table_dirty |= (prev != value) << u32(lut_table);
        };

        switch (lut_table) {
        case TexturingRegs::ProcTexLutTable::Noise:
            sync_lut(proctex.noise_table);
            break;
        case TexturingRegs::ProcTexLutTable::ColorMap:
            sync_lut(proctex.color_map_table);
            break;
        case TexturingRegs::ProcTexLutTable::AlphaMap:
            sync_lut(proctex.alpha_map_table);
            break;
        case TexturingRegs::ProcTexLutTable::Color:
            sync_lut(proctex.color_table);
            break;
        case TexturingRegs::ProcTexLutTable::ColorDiff:
            sync_lut(proctex.color_diff_table);
            break;
        }
        index.Assign(index + 1);
        break;
    }
    default:
        break;
    }
}

// Handle batch register writes
void PicaCore::WriteInternalRegBatch(u32 id, const u32* values, u32 count, u32 mask,
                                     bool& stop_requested) {
    if (id >= RegsInternal::NUM_REGS) [[unlikely]] {
        // Writes to OOB registers are no-op.
        LOG_DEBUG(HW_GPU,
                  "Commandlist tried to write to invalid register 0x{:03X} repeated 0x{:04X} times"
                  "(mask: {:X})",
                  id, count, mask);
        return;
    }

    if (sw_batch_open && id < FIRST_VERTEX_REG) [[unlikely]] {
        FlushSoftwareBatch();
    }
    delay_generator.AddCommands(count);
    const u32 write_mask = ExpandBitsToBytes[mask];
    // Only write the last value to the register array.
    // Batch handlers should take this in mind.
    regs.internal.reg_array[id] =
        (regs.internal.reg_array[id] & ~write_mask) | (values[count - 1] & write_mask);
    dirty_regs.Set(id);

    if (reg_impl_flags_lut[id].SupportsBatch()) {
        // If the register supports batch then call the handler.
        HandleSpecialRegBatch(id, values, count);
    } else if (reg_impl_flags_lut[id].NeedsSpecialHandling()) [[unlikely]] {
        // Unlikely as all special regs that make sense to use batch mode already
        // support batch handling.
        for (u32 i = 0; i < count && !stop_requested; ++i) {
            HandleSpecialReg(id, values[i], stop_requested);
        }
    }
}

// Handle sequential register writes.
void PicaCore::WriteInternalRegSequential(u32 id, const u32* __restrict values, u32 count, u32 mask,
                                          bool& stop_requested) {
    if (id + count > RegsInternal::NUM_REGS) [[unlikely]] {
        // Writes to OOB registers are no-op.
        LOG_DEBUG(
            HW_GPU,
            "Commandlist tried to write to invalid register range 0x{:03X}-0x{:03X} (mask: {:X})",
            id, id + count, mask);
        if (id >= RegsInternal::NUM_REGS) {
            return;
        } else {
            count = RegsInternal::NUM_REGS - id;
        }
    }
    const u32 write_mask = ExpandBitsToBytes[mask];
    u32* __restrict dst = &regs.internal.reg_array[id];
    u32 offset = 0;

    // This code is structured so that it uses the LUT to get the distance from the
    // register ID to the next special register. Then copies the range of normal registers
    // until it reaches the special register which is handled individually, and so on.
    while (offset < count) {
        if (stop_requested) [[unlikely]] {
            break;
        }
        const u32 reg = id + offset;
        // Distance to the next special register, capped by how many writes
        // are actually left in this write. If this register is special this is 0.
        const u32 batch_count =
            std::min<u32>(reg_impl_flags_lut[reg].RegsUntilSpecial(), count - offset);
        if (batch_count > 0) {
            delay_generator.AddCommands(batch_count);

            // Allows the compiler to auto-vectorize thanks to the __restrict keywords.
            // Verified in MSVC that vectorization is happening.
            u32* __restrict batch_dst = dst + offset;
            const u32* __restrict batch_src = values + offset;
            // Only if any of them changes (see the single writes above)
            u32 difference = 0;
            for (u32 i = 0; i < batch_count; ++i) {
                difference |= (batch_dst[i] ^ batch_src[i]) & write_mask;
            }
            if (difference != 0) {
                if (sw_batch_open && reg < FIRST_VERTEX_REG) [[unlikely]] {
                    FlushSoftwareBatch();
                }
                for (u32 i = 0; i < batch_count; ++i) {
                    batch_dst[i] = (batch_dst[i] & ~write_mask) | (batch_src[i] & write_mask);
                }
                dirty_regs.SetRange(reg, batch_count);
            }
            offset += batch_count;
        }
        // Whatever register stopped the batch (if we didn't reach the end)
        // needs individual handling, then resume batching after it.
        if (offset < count) {
            WriteInternalReg(id + offset, values[offset], mask, stop_requested);
            ++offset;
        }
    }
}

// Handle individual command write.
void PicaCore::WriteInternalReg(u32 id, u32 value, u32 mask, bool& stop_requested) {
    if (id >= RegsInternal::NUM_REGS) [[unlikely]] {
        // Writes to OOB registers are no-op.
        LOG_DEBUG(
            HW_GPU,
            "Commandlist tried to write to invalid register 0x{:03X} (value: {:08X}, mask: {:X})",
            id, value, mask);
        return;
    }

    delay_generator.AddCommands(1);

    // TODO: Figure out how register masking acts on e.g. vs.uniform_setup.set_value
    const u32 old_value = regs.internal.reg_array[id];
    const u32 write_mask = ExpandBitsToBytes[mask];
    const u32 new_value = (old_value & ~write_mask) | (value & write_mask);
    const bool special = reg_impl_flags_lut[id].NeedsSpecialHandling();
    if (!special && new_value == old_value && !debug_context) [[likely]] {
        // A plain register set to what it is: nothing changes
        return;
    }
    if (sw_batch_open && id < FIRST_VERTEX_REG) [[unlikely]] {
        FlushSoftwareBatch();
    }
    regs.internal.reg_array[id] = new_value;

    if (debug_context) [[unlikely]] {
        // Track register write.
        DebugUtils::OnPicaRegWrite(id, mask, regs.internal.reg_array[id]);
        // Track events.
        debug_context->OnEvent(DebugContext::Event::PicaCommandLoaded, &id);
    }

    if (special) {
        HandleSpecialReg(id, value, stop_requested);
    }

    dirty_regs.Set(id);

    if (debug_context) [[unlikely]] {
        debug_context->OnEvent(DebugContext::Event::PicaCommandProcessed, &id);
    }
}

void PicaCore::SubmitImmediate(u32 value) {
    // Push to word to the queue. This returns true when a full attribute is formed.
    if (!immediate.queue.Push(value)) {
        return;
    }

    constexpr std::size_t IMMEDIATE_MODE_INDEX = 0xF;

    auto& setup = regs.internal.pipeline.vs_default_attributes_setup;
    if (setup.index > IMMEDIATE_MODE_INDEX) {
        LOG_ERROR(HW_GPU, "Invalid VS default attribute index {}", setup.index);
        return;
    }

    // Retrieve the attribute and place it in the default attribute buffer.
    const auto attribute = immediate.queue.Get();
    if (setup.index < IMMEDIATE_MODE_INDEX) {
        input_default_attributes[setup.index] = attribute;
        setup.index++;
        return;
    }

    // When index is 0xF the attribute is used for immediate mode drawing.
    immediate.input_vertex[immediate.current_attribute] = attribute;
    if (immediate.current_attribute < regs.internal.pipeline.max_input_attrib_index) {
        immediate.current_attribute++;
        return;
    }

    // We formed a vertex, flush.
    DrawImmediate();
}

void PicaCore::DrawImmediate() {
    if (ListRepeat& repeat = *list_repeat; repeat.record != nullptr) [[unlikely]] {
        // Vertices given one at a time are not keyed: such a list is drawn as it comes
        if (repeat.repeatable && !repeat.checking) {
            repeat.why = Immediate;
        }
        repeat.repeatable = false;
        if (repeat.checking) {
            repeat.different = true;
            return;
        }
    }
    CITRA_TRACE_COUNT(SwVertices);

    // Vertices given one at a time are left as they are for a top screen of another shape
    if (wide_screen.GetScales() != WideScales{}) {
        FlushSoftwareBatch();
        wide_screen.SetScales(WideScales{});
    }

    // Compile the vertex shader.
    shader_engine->SetupBatch(vs_setup, regs.internal.vs.main_offset);

    // Track vertex in the debug recorder.
    if (debug_context) {
        debug_context->OnEvent(DebugContext::Event::VertexShaderInvocation,
                               std::addressof(immediate.input_vertex));
    }

    ShaderUnit shader_unit;
    AttributeBuffer output{};

    // Invoke the vertex shader for the vertex.
    shader_unit.LoadInput(regs.internal.vs, immediate.input_vertex);
    shader_engine->Run(vs_setup, shader_unit);
    shader_unit.WriteOutput(regs.internal.vs, output);

    // Reconfigure geometry pipeline if needed.
    if (immediate.reset_geometry_pipeline) {
        geometry_pipeline.Reconfigure();
        immediate.reset_geometry_pipeline = false;
    }

    // Send to geometry pipeline.
    ASSERT(!geometry_pipeline.NeedIndexInput());
    geometry_pipeline.Setup(shader_engine.get());
    geometry_pipeline.SubmitVertex(output);

    // Flush the immediate triangle. Its vertices are with the rasterizer already, so it is
    // carried out in any case.
    TellRulesOfImmediateDraw();
    sw_batch_open = false;
    sw_batch_draws = 0;
    rasterizer->DrawTriangles();
    immediate.current_attribute = 0;

    if (debug_context) {
        debug_context->OnEvent(DebugContext::Event::FinishedPrimitiveBatch, nullptr);
    }
}

void PicaCore::TellRulesOfImmediateDraw() {
    if (work_rules != nullptr) {
        Facts facts{*this, false, true};
        work_rules->LeavesOutDraw(facts);
    }
}

void PicaCore::DrawArrays(bool is_indexed) {
    MICROPROFILE_SCOPE(GPU_Drawing);
    CITRA_TRACE_SCOPE_DETAIL("PICA::DrawArrays");
    if ((Common::TraceMarkers::Experiments2() & Common::TraceMarkers::MeasureCommandLists) != 0)
        [[unlikely]] {
        MeasureDrawSite(cmd_list.addr, cmd_list.current_index, regs.internal.reg_array);
    }

    // In a list that is followed for repeating: keyed, and nothing more where it is checked
    if (list_repeat->record != nullptr) {
        Facts repeat_facts{*this, is_indexed, false};
        if (RepeatOnDraw(is_indexed, repeat_facts)) {
            return;
        }
    }

    // The scales for a top screen shown at another shape than the console's. Draws shaded here
    // that wait to be drawn together go out with the scales they were given.
    if (const WideScales scales = DecideWideScales(is_indexed); scales != wide_screen.GetScales()) {
        FlushSoftwareBatch();
        wide_screen.SetScales(scales);
    }

    // A draw that need not be made is left out: one whose result nobody sees, one that only
    // makes over again what is there (VideoCore::WorkRules). The registers were written as
    // usual.
    Facts facts{*this, is_indexed, false};
    if (work_rules != nullptr && work_rules->LeavesOutDraw(facts)) {
        CITRA_FRAME_DUMP("draw left out: {}", work_rules->LastWhy());
        return;
    }

    // Track vertex in the debug recorder.
    if (debug_context) {
        debug_context->OnEvent(DebugContext::Event::IncomingPrimitiveBatch, nullptr);
    }

#ifdef CITRA_ENABLE_TRACE_MARKERS
    // Measurement aids: drop whole classes of draws to see what they cost or hide.
    if (const u32 experiments = Common::TraceMarkers::Experiments(); experiments != 0)
        [[unlikely]] {
        const auto& output_merger = regs.internal.framebuffer.output_merger;
        const bool lit = !regs.internal.lighting.disable;
        const bool flat = !lit && !output_merger.depth_test_enable;
        const bool effect = !lit && !flat && !output_merger.depth_write_enable;
        const bool solid = !lit && !flat && !effect;
        if ((lit && (experiments & Common::TraceMarkers::SkipLitDraws)) ||
            (flat && (experiments & Common::TraceMarkers::SkipFlatDraws)) ||
            (effect && (experiments & Common::TraceMarkers::SkipEffectDraws)) ||
            (solid && (experiments & Common::TraceMarkers::SkipUnlitSolidDraws))) {
            return;
        }
    }
    if ((Common::TraceMarkers::Experiments4() & Common::TraceMarkers::OnlyOpaqueDraws) != 0)
        [[unlikely]] {
        using Factor = FramebufferRegs::BlendFactor;
        const auto& merger = regs.internal.framebuffer.output_merger;
        const bool blends =
            merger.alphablend_enable && (merger.alpha_blending.factor_source_rgb != Factor::One ||
                                         merger.alpha_blending.factor_dest_rgb != Factor::Zero);
        const bool opaque = merger.depth_test_enable && merger.depth_write_enable &&
                            regs.internal.framebuffer.framebuffer.allow_depth_stencil_write != 0 &&
                            !merger.alpha_test.enable && !blends;
        if (!opaque) {
            return;
        }
    }
#endif

    const bool accelerate_draw = [this] {
        // Geometry shaders cannot be accelerated due to register preservation.
        if (regs.internal.pipeline.use_gs == PipelineRegs::UseGS::Yes) {
            return false;
        }

        // TODO (wwylele): for Strip/Fan topology, if the primitive assember is not restarted
        // after this draw call, the buffered vertex from this draw should "leak" to the next
        // draw, in which case we should buffer the vertex into the software primitive assember,
        // or disable accelerate draw completely. However, there is not game found yet that does
        // this, so this is left unimplemented for now. Revisit this when an issue is found in
        // games.

        bool accelerate_draw =
            Settings::values.use_hw_shader && primitive_assembler.IsEmpty() &&
            (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::CpuVertexShading) == 0;
        const auto topology = primitive_assembler.GetTopology();
        if (topology == PipelineRegs::TriangleTopology::Shader ||
            topology == PipelineRegs::TriangleTopology::List) {
            accelerate_draw = accelerate_draw && (regs.internal.pipeline.num_vertices % 3) == 0;
        }
        return accelerate_draw;
    }();

    // Add vertices to the delay generator.
    delay_generator.AddVertices(regs.internal.pipeline.num_vertices,
                                regs.internal.pipeline.triangle_topology);

#ifdef CITRA_ENABLE_TRACE_MARKERS
    if (VideoCore::FrameStateDump::IsActive()) [[unlikely]] {
        VideoCore::FrameStateDump::Draw(regs.internal, accelerate_draw, is_indexed,
                                        vs_setup.GetProgramCodeHash());
        PicaDebug::DumpSmallDraw(*this, memory, *shader_engine, is_indexed);
        PicaDebug::DumpGeometryProgram(*this);
    }
#endif

    // A pixel of the target is several of the host's, which are all overwritten only by
    // triangles that reach the edges of the viewport, not just the middle of its last pixels
    const bool may_overwrite_color = facts.MayOverwriteColour();
    const bool may_overwrite_depth = facts.MayOverwriteDepth();
    const bool overwrites =
        (may_overwrite_color || may_overwrite_depth) && facts.CoversViewportExactly();
    // A backdrop: every pixel of the viewport gets a new depth from it, by the pixel's middle
    // (a mesh of hundreds of vertices drawn with the depth test at always), and with it a new
    // stencil, or the stencil is left as it was. Looked at only for a renderer that has a use
    // for it: a mesh's vertices are shaded here to find out.
    const bool resets_depth_values =
        !(overwrites && may_overwrite_depth) &&
        (may_overwrite_depth || facts.MayOverwriteDepthValues()) &&
        rasterizer->WantsDepthResets(may_overwrite_depth) && facts.CoversViewport();
    const bool tells_overwrite = overwrites || resets_depth_values;
    // A draw that takes the buffer it goes into as a texture, at the pixel each fragment is
    // written to (a filter over the picture done in place): the renderer is told which units
    const u32 own_pixel_units = OwnPixelUnitsOfDraw(is_indexed);
    // Draws shaded on the CPU that are waiting to be drawn together go first, before a draw
    // that is not added to them: one the host shades, or one the rasterizer is told about
    if (sw_batch_open && (accelerate_draw || tells_overwrite || own_pixel_units != 0)) {
        FlushSoftwareBatch();
    }
    // Build immutable per-draw hints on the stack (no stateful NoteDraw* side-channel setters).
    VideoCore::DrawHints hints{};
    hints.overwrites_color = overwrites && may_overwrite_color;
    hints.overwrites_depth = overwrites && may_overwrite_depth;
    hints.resets_depth = resets_depth_values;
    hints.own_pixel_units = own_pixel_units;

    VideoCore::DrawTexelBounds texel_bounds;
    if (accelerate_draw) {
        if (rasterizer->IsUpscaled()) {
            const auto cull = SubpixelCullFlatDraw(is_indexed);
            if (cull.any_culled) {
                hints.subpixel_all_culled = cull.all_culled;
                hints.subpixel_cull_mask = cull.culled_triangle_mask;
            }
        }
        hints.texel_step_units = TexelStepUnitsOfDraw(is_indexed);
        if (hints.texel_step_units == 0) {
            const u32 multi_units = MultiDrawTexelStepUnits(is_indexed);
            if (multi_units != 0) {
                hints.texel_step_units = multi_units;
                hints.native_blur_target = true;
            }
        } else {
            blur_tap_detector.Reset();
        }
        if (TexelBoundsOfDraw(is_indexed, texel_bounds)) {
            hints.texel_bounds = &texel_bounds;
        }
        // A draw over all of its area whose colour comes from its vertices can be a clear in all
        // but name (a quad games clear a target with).
        if (hints.overwrites_color) {
            const bool reads_vertex_colour = [this] {
                using Source = TexturingRegs::TevStageConfig::Source;
                for (const auto& stage : regs.internal.texturing.GetTevStages()) {
                    for (const Source source :
                         {stage.color_source1.Value(), stage.color_source2.Value(),
                          stage.color_source3.Value(), stage.alpha_source1.Value(),
                          stage.alpha_source2.Value(), stage.alpha_source3.Value()}) {
                        if (source == Source::PrimaryColor) {
                            return true;
                        }
                    }
                }
                return false;
            }();
            if (reads_vertex_colour) {
                hints.vertex_colour = VertexColourOfDraw(is_indexed);
            }
        }
        // A draw over all of its area that leaves one depth there can be a clear of depth.
        if (hints.overwrites_depth) {
            hints.vertex_depth = VertexDepthOfDraw(is_indexed);
        }
    }

    // Attempt to use hardware vertex shaders if possible.
    if (accelerate_draw && rasterizer->AccelerateDrawBatch(is_indexed, hints)) {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        LogLeftOutDraw(is_indexed);
#endif
        CITRA_TRACE_COUNT(HwDraws);
        return;
    }

    CITRA_FRAME_DUMP("  draw: vertex shading on the CPU");
    CITRA_TRACE_COUNT(SwDraws);
    CITRA_TRACE_COUNT_N(SwVertices, regs.internal.pipeline.num_vertices);

    // We cannot accelerate the draw, so load and execute the vertex shader for each vertex.
    {
        CITRA_TRACE_SCOPE_DETAIL("PICA::SoftwareVertexShading");
        LoadVertices(is_indexed);
    }

    // The triangles are with the rasterizer. Draws like this one come in runs (sprites, a
    // quad each): they are drawn together, see FlushSoftwareBatch, unless this one has to be
    // seen on its own.
    bool on_its_own = tells_overwrite || own_pixel_units != 0 || debug_context ||
                      ++sw_batch_draws >= MAX_BATCHED_DRAWS;
#ifdef CITRA_ENABLE_TRACE_MARKERS
    on_its_own |= VideoCore::FrameStateDump::IsActive();
#endif
    if (on_its_own) {
        sw_batch_open = false;
        sw_batch_draws = 0;
        hints.texel_bounds = nullptr;
        hints.vertex_colour.reset();
        hints.vertex_depth.reset();
        hints.texel_step_units = 0;
        rasterizer->DrawTriangles(hints);
    } else {
        sw_batch_open = true;
    }

    if (debug_context) {
        debug_context->OnEvent(DebugContext::Event::FinishedPrimitiveBatch, nullptr);
    }
}

void PicaCore::LoadVertices(bool is_indexed) {
    // Read and validate vertex information from the loaders
    const auto& pipeline = regs.internal.pipeline;
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto loader = VertexLoader(memory, pipeline);
    regs.internal.rasterizer.ValidateSemantics();

    // Locate index buffer.
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (index_address_8 == nullptr) {
        // Mario & Luigi: Superstar Saga sets an invalid base address
        // for the vertex attributes. Return early if that is the case.
        return;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    // What is read here is read when the list is decoded, which may be after the game was
    // told it is done
    if (pipeline.num_vertices != 0) {
        u32 lowest = pipeline.vertex_offset;
        u32 highest = pipeline.vertex_offset + pipeline.num_vertices - 1;
        if (is_indexed) {
            memory.NoteGpuReference(base_address + index_info.offset,
                                    pipeline.num_vertices * (index_u16 ? 2 : 1),
                                    Memory::GpuReference::IndexData);
            lowest = 0xFFFF;
            highest = 0;
            for (u32 index = 0; index < pipeline.num_vertices; ++index) {
                const u32 vertex = index_u16 ? index_address_16[index] : index_address_8[index];
                lowest = std::min(lowest, vertex);
                highest = std::max(highest, vertex);
            }
        }
        for (const auto& attribute_loader : pipeline.vertex_attributes.attribute_loaders) {
            if (attribute_loader.component_count != 0 && attribute_loader.byte_count != 0) {
                memory.NoteGpuReference(base_address + attribute_loader.data_offset +
                                            lowest * attribute_loader.byte_count,
                                        (highest - lowest + 1) * attribute_loader.byte_count,
                                        Memory::GpuReference::VertexData);
            }
        }
    }

    // Simple circular-replacement vertex cache
    const std::size_t VERTEX_CACHE_SIZE = 64;
    std::array<bool, VERTEX_CACHE_SIZE> vertex_cache_valid{};
    std::array<u16, VERTEX_CACHE_SIZE> vertex_cache_ids;
    std::array<AttributeBuffer, VERTEX_CACHE_SIZE> vertex_cache;
    u32 vertex_cache_pos = 0;

    // Compile the vertex shader for this batch.
    ShaderUnit shader_unit;
    AttributeBuffer vs_output;
    // A batch of a few hundred vertices is interpreted in less time than the recompiler
    // takes for a shader it has not seen, so it does not wait for it
    constexpr u32 FEW_VERTICES = 512;
    ShaderEngine* engine = shader_engine.get();
    if (pipeline.num_vertices <= FEW_VERTICES && pipeline.use_gs == PipelineRegs::UseGS::No) {
        engine = &EngineForFewVertices();
    } else {
        shader_engine->SetupBatch(vs_setup, regs.internal.vs.main_offset);
    }

    // Setup geometry pipeline in case we are using a geometry shader.
    geometry_pipeline.Reconfigure();
    geometry_pipeline.Setup(shader_engine.get());
    ASSERT(!geometry_pipeline.NeedIndexInput() || is_indexed);

    for (u32 index = 0; index < pipeline.num_vertices; ++index) {
        // Indexed rendering doesn't use the start offset
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);

        bool vertex_cache_hit = false;
        if (is_indexed) {
            if (geometry_pipeline.NeedIndexInput()) {
                geometry_pipeline.SubmitIndex(vertex);
                continue;
            }

            for (u32 i = 0; i < VERTEX_CACHE_SIZE; ++i) {
                if (vertex_cache_valid[i] && vertex == vertex_cache_ids[i]) {
                    vs_output = vertex_cache[i];
                    vertex_cache_hit = true;
                    break;
                }
            }
        }

        if (!vertex_cache_hit) {
            // Initialize data for the current vertex
            AttributeBuffer input;
            loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);

            // Record vertex processing to the debugger.
            if (debug_context) {
                debug_context->OnEvent(DebugContext::Event::VertexShaderInvocation,
                                       std::addressof(input));
            }

            // Invoke the vertex shader for this vertex.
            shader_unit.LoadInput(regs.internal.vs, input);
            engine->Run(vs_setup, shader_unit);
            shader_unit.WriteOutput(regs.internal.vs, vs_output);

            // Cache the vertex when doing indexed rendering.
            if (is_indexed) {
                vertex_cache[vertex_cache_pos] = vs_output;
                vertex_cache_valid[vertex_cache_pos] = true;
                vertex_cache_ids[vertex_cache_pos] = vertex;
                vertex_cache_pos = (vertex_cache_pos + 1) % VERTEX_CACHE_SIZE;
            }
        }

        // Send to geometry pipeline
        geometry_pipeline.SubmitVertex(vs_output);
    }
}

PicaCore::RenderPropertiesGuess PicaCore::GuessCmdRenderProperties(PAddr list, u32 size) {
    constexpr size_t max_iterations = 0x100;

    RenderPropertiesGuess find_info{};

    find_info.vp_height = regs.internal.rasterizer.viewport_size_y.Value();
    find_info.paddr = regs.internal.framebuffer.framebuffer.color_buffer_address.Value() * 8;

    // Initialize command list tracking.
    const u8* head = memory.GetPhysicalPointer(list);
    if (head == nullptr) {
        return find_info;
    }
    cmd_list.Reset(list, head, size);

    auto process_write = [this, &find_info](u32 cmd_id, u32 value) {
        switch (cmd_id) {
        case PICA_REG_INDEX(rasterizer.viewport_size_y):
            find_info.vp_height = value;
            find_info.vp_heigh_found = true;
            break;
        case PICA_REG_INDEX(framebuffer.framebuffer.color_buffer_address):
            find_info.paddr = value * 8;
            find_info.paddr_found = true;
            break;
        case PICA_REG_INDEX(pipeline.trigger_draw):
        case PICA_REG_INDEX(pipeline.trigger_draw_indexed):
            find_info.has_draw = true;
            break;
        [[unlikely]] case PICA_REG_INDEX(pipeline.command_buffer.trigger[0]):
        [[unlikely]] case PICA_REG_INDEX(pipeline.command_buffer.trigger[1]): {
            const u32 index =
                static_cast<u32>(cmd_id - PICA_REG_INDEX(pipeline.command_buffer.trigger[0]));
            const PAddr addr = regs.internal.pipeline.command_buffer.GetPhysicalAddress(index);
            const u32 size = regs.internal.pipeline.command_buffer.GetSize(index);
            const u8* head = memory.GetPhysicalPointer(addr);
            if (head != nullptr) {
                cmd_list.Reset(addr, head, size);
            }
            break;
        }
        default:
            break;
        }
        return find_info.vp_heigh_found && find_info.paddr_found && find_info.has_draw;
    };

    size_t iterations = 0;
    while (cmd_list.current_index < cmd_list.length && iterations < max_iterations) {
        // Align read pointer to 8 bytes
        if (cmd_list.current_index % 2 != 0) {
            cmd_list.current_index++;
        }

        // Read the header and the value to write.
        const u32 value = cmd_list.head[cmd_list.current_index++];
        const CommandHeader header{cmd_list.head[cmd_list.current_index++]};

        // Write to the requested PICA register.
        if (process_write(header.cmd_id, value))
            break;

        // Write any extra paramters as well.
        for (u32 i = 0; i < header.extra_data_length; ++i) {
            const u32 cmd = header.cmd_id + (header.group_commands ? i + 1 : 0);
            const u32 extra_value = cmd_list.head[cmd_list.current_index++];
            if (process_write(cmd, extra_value))
                break;
        }

        iterations++;
    }

    return find_info;
}

bool PicaCore::CommandList::LoadRunAhead(Core::RunAheadReader& r, Memory::MemorySystem& mem) {
    if (!r.ReadPod(addr) || !r.ReadPod(length) || !r.ReadPod(current_index)) {
        return false;
    }
    const u8* ptr = mem.GetPhysicalPointer(addr);
    head = reinterpret_cast<const u32*>(ptr);
    return true;
}

template <class Archive>
void PicaCore::CommandList::serialize(Archive& ar, const u32 file_version) {
    ar & addr;
    ar & length;
    ar & current_index;
    if (Archive::is_loading::value) {
        const u8* ptr = Core::System::GetInstance().Memory().GetPhysicalPointer(addr);
        head = reinterpret_cast<const u32*>(ptr);
    }
}

SERIALIZE_IMPL(PicaCore::CommandList)

} // namespace Pica
