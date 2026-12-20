// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

// What the files that PicaCore's member functions are spread over share and no one else
// is to see: the types the class only names in pica_core.h, and a few helpers. Included by
// pica_core.cpp and the files beside it that are part of the class (draw_facts.cpp,
// list_repeat.cpp, program_analysis.cpp, wide_screen.cpp, list_handover.cpp, pica_debug.cpp).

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
#include "video_core/pica/used_of_light.h"
#include "video_core/pica/vertex_loader.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/shader/debug_data.h"
#include "video_core/shader/shader.h"
#include "video_core/shader/shader_interpreter.h"
#include "video_core/work_rules.h"

namespace Pica {

using namespace DebugUtils;

/// Widens what a vertex shader put out for a wider screen (wide_screen_policy.h)
inline void WidenShaded(const WideScales& scales, OutputVertex& vertex) noexcept {
    WideScreenPolicy::WidenVertex(scales, vertex);
}

union CommandHeader {
    u32 hex;
    BitField<0, 16, u32> cmd_id;
    BitField<16, 4, u32> parameter_mask;
    BitField<20, 8, u32> extra_data_length;
    BitField<31, 1, u32> group_commands;
};
static_assert(sizeof(CommandHeader) == sizeof(u32), "CommandHeader has incorrect size!");

/**
 * Command lists a game sends again unchanged.
 *
 * A game redraws what has not changed, frame after frame. Monster Hunter 4 Ultimate makes its
 * touch screen anew with one list of some 214 draws every frame, in the buffer it draws the top
 * screen in next, though nothing on it moves: two lists take turns, each the same as the one
 * two frames before, draw for draw. On an Adreno 610 at 1.5x that is a fifth of the GPU's frame,
 * and the vertices of most of those draws are shaded on the processor.
 *
 * Such a list is recorded when it is carried out: a key for each of its draws over everything
 * the pixels it makes go by (RepeatDrawKey), and whether its result could be put back without
 * drawing: one colour and depth target, its first draw overwriting all of an area of it, every
 * later draw within that area, nothing read of the target that the list did not draw itself
 * first. When a run has the keys of the run before at its address, the colour and depth of the
 * area are kept (RasterizerInterface::CaptureListResult). The next time the list comes it is run
 * without drawing (RunListChecking): its registers are written as always, its draws are only
 * keyed and compared. If every one is the same, the area gets back what was kept
 * (RestoreListResult) and the draws are not made, nor their vertices shaded. If one is not, what
 * the run changed is put back as it was and the list is carried out as usual. The interrupts
 * the list raises are held while it is checked, and raised as they would have been.
 */
struct PicaCore::ListRepeat : ListRepeatPolicy::Thresholds {
    /// The registers that tell a renderer which target a draw goes into
    struct Target {
        FramebufferRegs framebuffer{};
        RasterizerRegs rasterizer{};
    };
    /**
     * Has the registers name the target of a run's draws while the renderer keeps its picture or
     * puts it back, which it does in the target they name. What they name where the list ends
     * need not be that: a list can set the next one's target after its last draw. The HOME Menu
     * draws the plates behind its icons with such a list: the next target's picture was kept and
     * put back in their place, and the plates stayed as the fill before the list left them.
     */
    class AtTarget {
    public:
        AtTarget(RegsInternal& regs_, const Target& target)
            : regs{regs_}, now{regs_.framebuffer, regs_.rasterizer} {
            regs.framebuffer = target.framebuffer;
            regs.rasterizer = target.rasterizer;
        }
        ~AtTarget() {
            regs.framebuffer = now.framebuffer;
            regs.rasterizer = now.rasterizer;
        }
        AtTarget(const AtTarget&) = delete;
        AtTarget& operator=(const AtTarget&) = delete;

    private:
        RegsInternal& regs;
        Target now;
    };

    /// A draw's key is made of these parts (see RepeatDrawKey): the registers in twelve blocks;
    /// the vertex shader's program, its bools and ints, its floats read; the same of the
    /// geometry shader; the default attributes; the tables; the vertex data; the textures
    static constexpr u32 KEY_PARTS = 26;
    using KeyParts = std::array<u64, KEY_PARTS>;
    struct Record {
        PAddr addr{};
        u32 size{};
        /// When it was last used (`clock`), for which record gives way to a new list
        u64 used{};
        /// The keys of the draws of its last run that was carried out, and their parts
        std::vector<u64> keys;
        std::vector<KeyParts> key_parts;
        /// Whether that run's result can be put back without drawing, and was kept
        bool repeatable{};
        bool kept{};
        /// The area of the target its first draw overwrote, in the viewport's terms; whether
        /// what depth and stencil held before was known (and so part of the first key), and
        /// whether they are kept with the colour: only where a draw of the image writes them,
        /// as otherwise they stay what they were
        Common::Rectangle<s32> area{};
        bool with_depth{};
        bool keep_depth{};
        /// The buffers of that target, and their sizes (as PriorRules looks at them)
        PAddr colour_addr{};
        PAddr depth_addr{};
        u32 colour_bytes{};
        u32 depth_bytes{};
        /// The target the kept image is of
        Target target{};
        /// Where the list draws (ListRole) and how many lists that drew there had come since
        /// the last transfer when it came: a list sent from another place each time is found
        /// by these (Metal Gear Solid's touch screen comes from two buffers in turn, a little
        /// further on in them every frame)
        u64 role{};
        u32 ordinal{};
        /// Runs in a row that were not the run before, and the clock before which it is not
        /// recorded again: a list that changes every frame costs no keys for long
        u32 changed{};
        u64 record_after{};
        /// Checks in a row that found it different (put back resets it)
        u32 check_failures{};
        /// The draws of the run the kept image is of: all of them, or the first ones where the
        /// list's later draws change from run to run (Monster Hunter's map marker on a panel
        /// of 214 draws): those are checked, the image put back, and the rest drawn as usual
        u32 kept_draws{};
        /// The draws at the start found the same as the run before, the last time it differed:
        /// the next recorded run keeps its image there, if they are enough (MIN_PREFIX)
        u32 stable{};
        /// What the geometry shader's draws up to the kept image left that a draw carried out
        /// changes and the registers do not tell: b15, which the pipeline sets after every
        /// invocation, and the shader unit, whose registers last from one invocation to the
        /// next. Put back with the image, as the draws would have left them.
        bool kept_gs{};
        bool kept_gs_b15{};
        std::shared_ptr<GeometryShaderUnit> kept_gs_unit;
    };
    /// Measuring: runs of long lists told where they differed; whether a lack of room was told;
    /// bottom-screen runs told where they differed, and when the last was
    u32 long_told{};
    bool no_room_told{};
    u32 bottom_told{};
    u64 bottom_told_clock{};
    std::array<Record, RECORDS> records{};
    u64 clock{};

    /// The run under way: its record (none: the list is not followed), whether it is checked,
    /// the keys of its draws, whether it can still be put back, where it draws
    Record* record{};
    bool checking{};
    std::vector<u64> keys;
    std::vector<KeyParts> key_parts;
    KeyParts parts{};
    bool repeatable{};
    bool first{};
    bool used_gs{};
    /// The draws the image kept during this recorded run is of (0: none kept during it), and
    /// whether a checked run went over to drawing at the kept image's end
    u32 kept_during{};
    bool switched{};
    /// Whether a draw of the run so far went through the geometry shader (recorded or checked)
    bool gs_seen{};
    /// Where the run's first draw goes: its viewport and colour target. A viewport of 240x320
    /// is the bottom screen's (the top one's is 240x400): those runs are counted on their own.
    bool first_view{};
    Common::Rectangle<s32> view{};
    PAddr view_color{};
    /// What the renderer said it had not drawn when the run began (RasterizerInterface::
    /// DrawsNotDrawn): a run during which that counts up has not left what its draws tell
    u64 not_drawn_before{};
    std::array<std::atomic<u32>, ListRepeatEndCount> bottom_ends{};
    std::atomic<u32> bottom_repeated{};
    std::atomic<u32> bottom_draws_left_out{};
    /// The last memory fills carried out, and the emulated GPU's write count of what each filled
    /// right after it: a buffer whose count is still that holds the fill's value throughout
    struct Fill {
        PAddr start{};
        PAddr end{};
        u32 value{};
        u32 mode{};
        u32 count_after{};
    };
    std::array<Fill, 8> fills{};
    u32 next_fill{};
    /// The last runs whose draws were all keyed (recorded whole, or checked and put back):
    /// what they left in the area of their target is what their keys tell, for as long as the
    /// emulated GPU's write count of each buffer is what it was right after. (Captain Toad
    /// draws its touch screen with one list over what another drew.)
    struct Result {
        u64 key{};
        Common::Rectangle<s32> area{};
        PAddr colour{};
        u32 colour_bytes{};
        u32 colour_count{};
        /// Depth is known after the run where it was known before it (`with_depth`)
        bool depth_known{};
        PAddr depth{};
        u32 depth_bytes{};
        u32 depth_count{};
    };
    std::array<Result, 4> results{};
    u32 next_result{};
    /// Recorded runs whose colour and depth each of PriorRules told the prior content of
    std::array<std::atomic<u32>, PriorRuleCount> prior_colour{};
    std::array<std::atomic<u32>, PriorRuleCount> prior_depth{};
    static bool IsBottomScreen(const Common::Rectangle<s32>& view) noexcept {
        return ListRepeatPolicy::IsBottomScreen(view);
    }

    Common::Rectangle<s32> area{};
    /// The target of the run's draws, as its first draw found it
    Target target{};
    PAddr color{};
    PAddr depth{};
    u32 color_bytes{};
    u32 depth_bytes{};
    u32 color_format{};
    u32 depth_format{};
    u32 target_width{};
    u32 target_height{};
    bool with_depth{};
    /// Whether a draw of the run so far writes depth or stencil
    bool writes_depth{};
    u32 vertices{};
    u32 texture_bytes{};
    /// Lists come since the last transfer, for each place they draw to (ListRole), and the
    /// clock at that transfer: a record used after it is not taken for another list
    std::vector<std::pair<u64, u32>> role_counts;
    u64 transfer_clock{};
    std::atomic<u32> found_by_role{};
    std::atomic<u32> kept_colour_only{};
    /// Checking: the draws compared so far, and whether one was different
    std::size_t at{};
    bool different{};
    std::vector<std::pair<Service::GSP::InterruptId, u64>> held;
    /// Hashes of the textures already looked at in the run: address, size, GPU writes, hash
    struct TextureHash {
        PAddr addr;
        u32 size;
        u32 writes;
        u64 hash;
    };
    std::vector<TextureHash> textures;
    /// The hash of the lighting tables, and the count of their writes it was made at
    u32 lut_hash_writes{~0u};
    u64 lut_hash{};

    /// What a checked run changes, to be put back where it turns out different
    struct Snapshot {
        decltype(PicaCore::regs) regs;
        decltype(PicaCore::dirty_regs) dirty_regs;
        decltype(PicaCore::gs_unit) gs_unit;
        decltype(PicaCore::vs_setup) vs_setup;
        decltype(PicaCore::gs_setup) gs_setup;
        decltype(PicaCore::proctex) proctex;
        decltype(PicaCore::lighting) lighting;
        decltype(PicaCore::fog) fog;
        decltype(PicaCore::input_default_attributes) input_default_attributes;
        decltype(PicaCore::immediate) immediate;
        decltype(PicaCore::delay_generator) delay_generator;
        decltype(PicaCore::primitive_assembler) primitive_assembler;
        std::size_t called_next{};
        u32 lighting_lut_writes{};
    };
    std::unique_ptr<Snapshot> snapshot;

    std::atomic<u32> repeated{};
    std::atomic<u32> draws_left_out{};
    std::atomic<u32> different_runs{};
    std::atomic<u32> not_put_back{};
    std::atomic<u32> kept_results{};
    /// How the recorded runs ended (ListRepeatEnd), counted: why a list is not kept
    u32 why{};
    std::array<std::atomic<u32>, ListRepeatEndCount> ends{};
    /// What stopped the run, told in the log the first time for each list and reason
    std::string why_text;
    std::vector<std::pair<PAddr, u32>> told;
    /// Checking aid (VerifyListRepeat): a list found unchanged that is drawn after all, to
    /// compare; how many were, how many came out different, and the lists told of
    bool verify_pending{};
    u32 verify_turn{};
    std::atomic<u32> verified{};
    std::atomic<u32> verified_different{};
    std::vector<PAddr> verify_told;
};

// Expand a 4-bit mask to 4-byte mask, e.g. 0b0101 -> 0x00FF00FF
inline constexpr std::array<u32, 16> ExpandBitsToBytes = {
    0x00000000, 0x000000ff, 0x0000ff00, 0x0000ffff, 0x00ff0000, 0x00ff00ff, 0x00ffff00, 0x00ffffff,
    0xff000000, 0xff0000ff, 0xff00ff00, 0xff00ffff, 0xffff0000, 0xffff00ff, 0xffffff00, 0xffffffff,
};

template <typename Func>
void PicaCore::ForTwinRegisters(bool clears, Func&& func, bool light_vectors) const {
    const auto& texturing = regs.internal.texturing;
    // What the fragments go by. Culling, viewport, depth range and scissor, and the output
    // map as far as it is used
    func(0x040, 0x050);
    func(0x050, 0x050 + std::min<u32>(regs.internal.rasterizer.vs_output_total, 7));
    func(0x057, 0x070);
    // The texture units that are on (what an idle one holds was left there by earlier draws
    // and differs between the two passes), and the combiner
    func(0x080, 0x081);
    if (texturing.main_config.texture0_enable) {
        func(0x081, 0x08F);
    }
    if (texturing.main_config.texture1_enable) {
        func(0x091, 0x097);
    }
    if (texturing.main_config.texture2_enable) {
        func(0x099, 0x09F);
    }
    if (texturing.main_config.texture3_enable) {
        func(0x0A8, 0x0AE);
    }
    // (The fog's colour and the gas where the draw has fog, and what is left there by other draws
    // where it has none. Not the fog table's port, which holds what was last put through it: that
    // was before the draw or after the one before it, as it comes, and what a draw goes by is the
    // table, see TwinState)
    func(0x0C0, PICA_REG_INDEX(texturing.fog_color));
    if (texturing.fog_mode != TexturingRegs::FogMode::None) {
        func(PICA_REG_INDEX(texturing.fog_color), PICA_REG_INDEX(texturing.fog_lut_offset));
    }
    func(PICA_REG_INDEX(texturing.fog_lut_data[0]) + 8, 0x100);
    // Blending, the tests and the masks; the target
    func(0x100, 0x108);
    func(0x116, 0x11F);
    // Whether the fragments are lit at all
    func(PICA_REG_INDEX(lighting.disable), PICA_REG_INDEX(lighting.disable) + 1);
    if (clears) {
        // A clear done with a quad: which program of the vertex shader's memory it runs does
        // not matter, and what else that memory holds changes between the two
        return;
    }
    // The lights; where the vertices and indices are and how many; the stages after the
    // vertex shader; the vertex shader's configuration
    if (const auto& lighting = regs.internal.lighting; !lighting.disable) {
        // The lights that are on, as with the texture units (Metal Gear Solid: Snake Eater 3D
        // draws most of a scene with the first of two, and the second holds what the frame
        // before or this frame last set)
        for (u32 index = 0; index <= lighting.max_light_index; index++) {
            // (Its colours say whether the rest of it is used)
            const u32 light = 0x140 + lighting.light_enable.GetNum(index) * 0x10;
            const UsedOfLight used = UsedOf(lighting, index);
            func(light, light + 0x04);
            if (used.vector) {
                if (light_vectors) {
                    func(light + 0x04, light + 0x06);
                }
                func(light + 0x09, light + 0x0A);
            }
            if (used.spot && light_vectors) {
                func(light + 0x06, light + 0x08);
            }
            if (used.distance) {
                func(light + 0x0A, light + 0x0C);
            }
        }
        func(0x1C0, 0x1C5);
        func(0x1D0, 0x1D3);
        func(0x1D9, 0x1DA);
    }
    func(0x200, 0x22B);
    func(0x242, 0x243);
    func(0x244, 0x245);
    func(0x24A, 0x24B);
    func(0x251, 0x254);
    func(0x25E, 0x25F);
    // The vertex shader's bool uniforms; its int uniforms as far as its program counts a loop
    // by them (see IntUniformsRead); the rest of its configuration
    func(0x2B0, 0x2B1);
    auto* self = const_cast<PicaCore*>(this);
    const u32 ints_read =
        self->program_analysis.IntUniformsRead(self->vs_setup, regs.internal.vs.main_offset);
    for (u32 index = 0; index < 4; index++) {
        if (((ints_read >> index) & 1) != 0) {
            func(0x2B1 + index, 0x2B2 + index);
        }
    }
    func(0x2B5, 0x2BE);
    if (regs.internal.pipeline.use_gs != PipelineRegs::UseGS::No) {
        func(0x280, 0x28E);
    }
}

inline bool any_byte_match(u32 a, u32 b) {
    return ((a & 0xFF) == (b & 0xFF)) || (((a >> 8) & 0xFF) == ((b >> 8) & 0xFF)) ||
           (((a >> 16) & 0xFF) == ((b >> 16) & 0xFF)) || (((a >> 24) & 0xFF) == ((b >> 24) & 0xFF));
}

/// What a draw overwrites if its triangles cover the viewport: every pixel of the colour
/// buffer in the area it is confined to, every pixel of depth and stencil there
struct Overwrites {
    bool color{};
    bool depth{};
    /// Every pixel's depth there, whatever becomes of its stencil
    bool depth_values{};
};

inline Overwrites MayOverwriteArea(const RegsInternal& regs) {
    using Func = FramebufferRegs::CompareFunc;
    const auto& framebuffer = regs.framebuffer.framebuffer;
    const auto& merger = regs.framebuffer.output_merger;
    const auto& rasterizer = regs.rasterizer;

    // Few triangles, and no fragment of them is dropped. Whether they cover the viewport and
    // face the way that is drawn is looked at with their vertices, in CoversViewport.
    if (regs.pipeline.num_vertices > PicaCore::MAX_COVER_VERTICES_LARGE ||
        merger.alpha_test.enable || rasterizer.clip_enable ||
        merger.fragment_operation_mode != FramebufferRegs::FragmentOperationMode::Default) {
        return {};
    }
    if (merger.depth_test_enable && merger.depth_test_func != Func::Always) {
        return {};
    }
    const bool has_stencil = regs.framebuffer.HasStencil();
    const bool tests_stencil = has_stencil && merger.stencil_test.enable;
    if (tests_stencil && merger.stencil_test.func != Func::Always) {
        return {};
    }
    // The scissor leaves all of the viewport
    const auto& scissor = rasterizer.scissor_test;
    if (scissor.mode == RasterizerRegs::ScissorMode::Exclude) {
        return {};
    }
    if (scissor.mode == RasterizerRegs::ScissorMode::Include) {
        const auto viewport = rasterizer.GetViewportRect();
        if (static_cast<s32>(scissor.x1) > viewport.left ||
            static_cast<s32>(scissor.y1) > viewport.bottom ||
            static_cast<s32>(scissor.x2) + 1 < viewport.right ||
            static_cast<s32>(scissor.y2) + 1 < viewport.top) {
            return {};
        }
    }

    Overwrites result;
    // All of each pixel is written, and nothing of what it held goes into the result
    if (framebuffer.allow_color_write != 0 && merger.red_enable && merger.green_enable &&
        merger.blue_enable && merger.alpha_enable) {
        if (merger.alphablend_enable) {
            const auto& blending = merger.alpha_blending;
            result.color = blending.factor_source_rgb == FramebufferRegs::BlendFactor::One &&
                           blending.factor_source_a == FramebufferRegs::BlendFactor::One &&
                           blending.factor_dest_rgb == FramebufferRegs::BlendFactor::Zero &&
                           blending.factor_dest_a == FramebufferRegs::BlendFactor::Zero &&
                           blending.blend_equation_rgb == FramebufferRegs::BlendEquation::Add &&
                           blending.blend_equation_a == FramebufferRegs::BlendEquation::Add;
        } else {
            result.color = merger.logic_op == FramebufferRegs::LogicOp::Copy;
        }
    }
    // Depth and stencil are one buffer, so both have to be all new
    const bool may_write = framebuffer.allow_depth_stencil_write != 0;
    bool new_stencil = true;
    if (has_stencil) {
        using Action = FramebufferRegs::StencilAction;
        const Action action = merger.stencil_test.action_depth_pass;
        new_stencil = tests_stencil && may_write && merger.stencil_test.write_mask == 0xFF &&
                      (action == Action::Replace || action == Action::Zero);
    }
    result.depth = may_write && merger.depth_write_enable && new_stencil;
    result.depth_values = may_write && merger.depth_write_enable;
    return result;
}

/// The draw about to be made, as the rules that leave work out get to ask about it. What
/// costs something is worked out when first asked for and kept.
class PicaCore::Facts final : public VideoCore::DrawFacts {
public:
    Facts(PicaCore& pica_, bool is_indexed_, bool immediate_)
        : pica{pica_}, is_indexed{is_indexed_}, immediate{immediate_} {}

    const RegsInternal& Regs() const override {
        return pica.regs.internal;
    }
    bool IsImmediate() const override {
        return immediate;
    }
    bool MayOverwriteColour() override {
        return May().color;
    }
    bool MayOverwriteDepth() override {
        return May().depth;
    }
    bool MayOverwriteDepthValues() override {
        return May().depth_values;
    }
    bool CoversViewport() override {
        if (!IsLarge()) {
            Cover();
            return covers;
        }
        LargeCover();
        return large_covers;
    }
    bool CoversViewportExactly() override {
        if (!IsLarge()) {
            Cover();
            return covers && exactly;
        }
        LargeCover();
        return large_covers && large_exact;
    }
    bool CoverTestIsCostly() const override {
        return !immediate && IsLarge();
    }
    bool ViewportSpansTarget() override {
        const auto& rasterizer = pica.regs.internal.rasterizer;
        return rasterizer.viewport_corner.x <= 0 &&
               static_cast<f32>(rasterizer.viewport_corner.x) +
                       f24::FromRaw(rasterizer.viewport_size_x).ToFloat32() * 2.f >=
                   static_cast<f32>(pica.regs.internal.framebuffer.framebuffer.GetWidth());
    }
    bool TextureRows(VideoCore::DrawTextureRows& rows) override {
        return !immediate && pica.TextureRowsOfDraw(is_indexed, rows);
    }
    bool CopiesPixels(VideoCore::DrawPixelCopy& copy) override {
        return !immediate && pica.PixelCopyOfDraw(is_indexed, copy);
    }
    u64 StateHash(bool as_clear) override {
        const std::size_t which = as_clear ? 1 : 0;
        if (!hash_known[which]) {
            hash[which] = pica.TwinState(as_clear);
            hash_known[which] = true;
        }
        return hash[which];
    }
    u64 StateHashButLightVectors() override {
        if (!hash_but_known) {
            hash_but = pica.TwinState(false, false);
            hash_but_known = true;
        }
        return hash_but;
    }
    void ForStateRegisters(bool as_clear,
                           const std::function<void(u32, u32)>& stretch) const override {
        pica.ForTwinRegisters(as_clear, stretch);
    }
    const FloatUniforms& Uniforms() const override {
        return pica.vs_setup.uniforms.f;
    }
    const UniformSet& UniformsRead() override {
        return pica.program_analysis.FloatUniformsCompared(pica.regs.internal, pica.vs_setup,
                                                           *pica.few_vertices_engine);
    }
    const UniformSet& UniformsZeroSign() override {
        return pica.program_analysis.FloatUniformsZeroSign(pica.regs.internal, pica.vs_setup,
                                                           *pica.few_vertices_engine);
    }
    bool OutputHash(u64& hash) override {
        if (!output_known) {
            output_ok = !immediate && pica.SmallDrawOutputHash(is_indexed, output_hash);
            output_known = true;
        }
        hash = output_hash;
        return output_ok;
    }

private:
    const Overwrites& May() {
        if (!may_known) {
            // (Nothing is known of the triangles of an immediate draw)
            may = immediate ? Overwrites{} : MayOverwriteArea(pica.regs.internal);
            may_known = true;
        }
        return may;
    }
    bool IsLarge() const {
        return pica.regs.internal.pipeline.num_vertices > MAX_COVER_VERTICES;
    }
    void Cover() {
        if (!cover_known) {
            covers = !immediate && pica.CoversViewport(is_indexed, &exactly);
            cover_known = true;
        }
    }
    void LargeCover() {
        if (!large_known) {
            large_covers = !immediate && (May().color || May().depth_values) &&
                           pica.LargeMeshCoversPixels(is_indexed, StateHash(false), &large_exact);
            large_known = true;
        }
    }

    PicaCore& pica;
    bool is_indexed;
    bool immediate;
    bool may_known{};
    bool cover_known{};
    bool covers{};
    bool exactly{};
    bool large_known{};
    bool large_covers{};
    bool large_exact{};
    bool output_known{};
    bool output_ok{};
    u64 output_hash{};
    Overwrites may;
    std::array<bool, 2> hash_known{};
    u64 hash_but{};
    bool hash_but_known{};
    std::array<u64, 2> hash{};
};

} // namespace Pica
