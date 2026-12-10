// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// Full-area constant-colour and depth/stencil clear substitution for RasterizerVulkan (Phase 2 C-3).

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include "common/hitch_tracker.h"
#include "video_core/frame_state_dump.h"
#include "video_core/renderer_vulkan/vk_clear_substitution.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Vulkan {

std::optional<std::array<u8, 4>> ConstantDrawColour(
    const Pica::RegsInternal& regs, const std::optional<std::array<u8, 4>>& vertex_colour,
    u32* why, bool depth_stencil_cleared) {
    using Colour = std::array<u8, 4>;
    using Rgb = std::array<u8, 3>;
    using Stage = Pica::TexturingRegs::TevStageConfig;
    const auto no = [why](u32 reason) -> std::optional<Colour> {
        if (why) {
            *why = reason;
        }
        return std::nullopt;
    };
    const auto& merger = regs.framebuffer.output_merger;
    if (merger.fragment_operation_mode != Pica::FramebufferRegs::FragmentOperationMode::Default ||
        regs.texturing.fog_mode != Pica::TexturingRegs::FogMode::None) {
        return no(1);
    }
    if (merger.alpha_test.enable &&
        merger.alpha_test.func != Pica::FramebufferRegs::CompareFunc::Always) {
        return no(2);
    }
    if (merger.stencil_test.enable &&
        !(depth_stencil_cleared &&
          merger.stencil_test.func == Pica::FramebufferRegs::CompareFunc::Always)) {
        return no(3);
    }
    if (merger.depth_test_enable &&
        merger.depth_test_func != Pica::FramebufferRegs::CompareFunc::Always) {
        return no(4);
    }
    if (merger.depth_write_enable && !depth_stencil_cleared) {
        return no(5);
    }
    if (!merger.red_enable || !merger.green_enable || !merger.blue_enable ||
        !merger.alpha_enable || regs.framebuffer.framebuffer.allow_color_write == 0) {
        return no(6);
    }
    if (regs.rasterizer.scissor_test.mode == Pica::RasterizerRegs::ScissorMode::Exclude) {
        return no(7);
    }
    if (merger.alphablend_enable) {
        using Equation = Pica::FramebufferRegs::BlendEquation;
        using Factor = Pica::FramebufferRegs::BlendFactor;
        const auto& blend = merger.alpha_blending;
        if (blend.blend_equation_rgb != Equation::Add || blend.blend_equation_a != Equation::Add ||
            blend.factor_source_rgb != Factor::One || blend.factor_dest_rgb != Factor::Zero ||
            blend.factor_source_a != Factor::One || blend.factor_dest_a != Factor::Zero) {
            return no(8);
        }
    } else if (merger.logic_op != Pica::FramebufferRegs::LogicOp::Copy) {
        return no(9);
    }

    const auto& buffer_colour = regs.texturing.tev_combiner_buffer_color;
    const auto& buffer_input = regs.texturing.tev_combiner_buffer_input;
    // As the shader begins: the combiner buffer empty, its next value the buffer colour, and
    // the output zero
    Colour output{};
    Colour buffer{};
    Colour next{static_cast<u8>(buffer_colour.r), static_cast<u8>(buffer_colour.g),
                static_cast<u8>(buffer_colour.b), static_cast<u8>(buffer_colour.a)};
    const auto inverse = [](u8 v) { return static_cast<u8>(255 - v); };
    const auto stages = regs.texturing.GetTevStages();
    for (u32 index = 0; index < stages.size(); index++) {
        const Stage& stage = stages[index];
        const bool passes_through =
            stage.color_op == Stage::Operation::Replace &&
            stage.alpha_op == Stage::Operation::Replace &&
            stage.color_source1 == Stage::Source::Previous &&
            stage.alpha_source1 == Stage::Source::Previous &&
            stage.color_modifier1 == Stage::ColorModifier::SourceColor &&
            stage.alpha_modifier1 == Stage::AlphaModifier::SourceAlpha &&
            stage.GetColorMultiplier() == 1 && stage.GetAlphaMultiplier() == 1;
        if (!passes_through) {
            const auto exact = [](Stage::Operation op) {
                return op == Stage::Operation::Replace || op == Stage::Operation::Add ||
                       op == Stage::Operation::Subtract;
            };
            if (!exact(stage.color_op) || !exact(stage.alpha_op)) {
                return no(10);
            }
            // What a source holds. (The first stage's "previous" is its third source, as in
            // the shader.)
            Stage::Source unknown{};
            const auto source = [&](Stage::Source from,
                                    Stage::Source third) -> std::optional<Colour> {
                if (index == 0 && from == Stage::Source::Previous) {
                    from = third;
                }
                switch (from) {
                case Stage::Source::Constant:
                    return Colour{static_cast<u8>(stage.const_r), static_cast<u8>(stage.const_g),
                                  static_cast<u8>(stage.const_b), static_cast<u8>(stage.const_a)};
                case Stage::Source::Previous:
                    return output;
                case Stage::Source::PreviousBuffer:
                    return buffer;
                case Stage::Source::PrimaryColor:
                    if (vertex_colour) {
                        return *vertex_colour;
                    }
                    unknown = from;
                    return std::nullopt;
                default:
                    unknown = from;
                    return std::nullopt;
                }
            };
            const auto colour_operand = [&](Stage::Source from,
                                            Stage::ColorModifier modifier) -> std::optional<Rgb> {
                const auto in = source(from, stage.color_source3);
                if (!in) {
                    return std::nullopt;
                }
                const Colour& c = *in;
                switch (modifier) {
                case Stage::ColorModifier::SourceColor:
                    return Rgb{c[0], c[1], c[2]};
                case Stage::ColorModifier::OneMinusSourceColor:
                    return Rgb{inverse(c[0]), inverse(c[1]), inverse(c[2])};
                case Stage::ColorModifier::SourceAlpha:
                    return Rgb{c[3], c[3], c[3]};
                case Stage::ColorModifier::OneMinusSourceAlpha:
                    return Rgb{inverse(c[3]), inverse(c[3]), inverse(c[3])};
                case Stage::ColorModifier::SourceRed:
                    return Rgb{c[0], c[0], c[0]};
                case Stage::ColorModifier::OneMinusSourceRed:
                    return Rgb{inverse(c[0]), inverse(c[0]), inverse(c[0])};
                case Stage::ColorModifier::SourceGreen:
                    return Rgb{c[1], c[1], c[1]};
                case Stage::ColorModifier::OneMinusSourceGreen:
                    return Rgb{inverse(c[1]), inverse(c[1]), inverse(c[1])};
                case Stage::ColorModifier::SourceBlue:
                    return Rgb{c[2], c[2], c[2]};
                case Stage::ColorModifier::OneMinusSourceBlue:
                    return Rgb{inverse(c[2]), inverse(c[2]), inverse(c[2])};
                default:
                    unknown = Stage::Source{};
                    return std::nullopt;
                }
            };
            const auto alpha_operand = [&](Stage::Source from,
                                           Stage::AlphaModifier modifier) -> std::optional<u8> {
                const auto in = source(from, stage.alpha_source3);
                if (!in) {
                    return std::nullopt;
                }
                const Colour& a = *in;
                switch (modifier) {
                case Stage::AlphaModifier::SourceAlpha:
                    return a[3];
                case Stage::AlphaModifier::OneMinusSourceAlpha:
                    return inverse(a[3]);
                case Stage::AlphaModifier::SourceRed:
                    return a[0];
                case Stage::AlphaModifier::OneMinusSourceRed:
                    return inverse(a[0]);
                case Stage::AlphaModifier::SourceGreen:
                    return a[1];
                case Stage::AlphaModifier::OneMinusSourceGreen:
                    return inverse(a[1]);
                case Stage::AlphaModifier::SourceBlue:
                    return a[2];
                case Stage::AlphaModifier::OneMinusSourceBlue:
                    return inverse(a[2]);
                default:
                    unknown = Stage::Source{};
                    return std::nullopt;
                }
            };
            const auto failed = [&]() {
                const bool texture = unknown >= Stage::Source::Texture0 &&
                                     unknown <= Stage::Source::Texture3;
                return no(unknown == Stage::Source::PrimaryColor ? 11 : texture ? 12 : 13);
            };
            const auto combine = [](Stage::Operation op, u8 first, u8 second) -> u8 {
                switch (op) {
                case Stage::Operation::Add:
                    return static_cast<u8>(std::min<u32>(u32{first} + second, 255));
                case Stage::Operation::Subtract:
                    return static_cast<u8>(first > second ? first - second : 0);
                default:
                    return first;
                }
            };
            const auto c1 = colour_operand(stage.color_source1, stage.color_modifier1);
            const auto c2 = stage.color_op != Stage::Operation::Replace
                                ? colour_operand(stage.color_source2, stage.color_modifier2)
                                : std::optional<Rgb>{Rgb{}};
            if (!c1 || !c2) {
                return failed();
            }
            const auto a1 = alpha_operand(stage.alpha_source1, stage.alpha_modifier1);
            const auto a2 = stage.alpha_op != Stage::Operation::Replace
                                ? alpha_operand(stage.alpha_source2, stage.alpha_modifier2)
                                : std::optional<u8>{u8{0}};
            if (!a1 || !a2) {
                return failed();
            }
            const auto scaled = [](u8 v, u32 multiplier) {
                return static_cast<u8>(std::min<u32>(u32{v} * multiplier, 255));
            };
            const u32 colour_multiplier = stage.GetColorMultiplier();
            for (u32 c = 0; c < 3; c++) {
                output[c] = scaled(combine(stage.color_op, (*c1)[c], (*c2)[c]), colour_multiplier);
            }
            output[3] = scaled(combine(stage.alpha_op, *a1, *a2), stage.GetAlphaMultiplier());
        }
        buffer = next;
        if (buffer_input.TevStageUpdatesCombinerBufferColor(index)) {
            next[0] = output[0];
            next[1] = output[1];
            next[2] = output[2];
        }
        if (buffer_input.TevStageUpdatesCombinerBufferAlpha(index)) {
            next[3] = output[3];
        }
    }
    return output;
}

void RasterizerVulkan::DrawAsClear(const Framebuffer* framebuffer,
                                   const Common::Rectangle<u32>& draw_rect,
                                   const Common::Rectangle<s32>& area,
                                   const std::array<u8, 4>& colour) {
    // (Draws of the pass that are held back come before it)
    FlushHeldDraws();
    // (As a draw would: a pass that begins here does not load the colour it overwrites. It
    // samples nothing.)
    renderpass_cache.NoteDrawReads({});
    renderpass_cache.BeginRendering(framebuffer, draw_rect, true, false);
    const vk::ClearAttachment attachment = {
        .aspectMask = vk::ImageAspectFlagBits::eColor,
        .colorAttachment = 0,
        .clearValue = vk::ClearValue{.color = vk::ClearColorValue{std::array<float, 4>{
                                         colour[0] / 255.f, colour[1] / 255.f, colour[2] / 255.f,
                                         colour[3] / 255.f}}},
    };
    const vk::ClearRect rect = {
        .rect = vk::Rect2D{.offset = {area.left, area.bottom},
                           .extent = {static_cast<u32>(area.right - area.left),
                                      static_cast<u32>(area.top - area.bottom)}},
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    scheduler.Record([attachment, rect](vk::CommandBuffer cmdbuf) {
        cmdbuf.clearAttachments(attachment, rect);
    });
    CITRA_FRAME_DUMP("  vk draw done as a clear of {}x{} to {:02X}{:02X}{:02X}{:02X}",
                     rect.rect.extent.width, rect.rect.extent.height, colour[0], colour[1],
                     colour[2], colour[3]);
    Common::Hitches::NoteDrawAsClear(u64{rect.rect.extent.width} * rect.rect.extent.height);
}

bool RasterizerVulkan::DrawAsDepthClear(const Framebuffer* framebuffer,
                                        const Common::Rectangle<s32>& area, float depth,
                                        u8 stencil,
                                        const std::optional<std::array<u8, 4>>& colour) {
    if (colour && !framebuffer->color_id) {
        return false;
    }
    // (Draws of the pass that are held back come before it)
    FlushHeldDraws();
    if (render_area_granularity.width == 0) {
        render_area_granularity =
            instance.GetDevice().getRenderAreaGranularity(framebuffer->RenderPass());
        render_area_granularity.width = std::max(render_area_granularity.width, 1u);
        render_area_granularity.height = std::max(render_area_granularity.height, 1u);
    }
    // The pass's own area: `area` in whole granules, where a tiled GPU stores what it rendered
    // the fast way. An edge on the framebuffer's needs none (what is past it is padding).
    const s32 unit_x = static_cast<s32>(render_area_granularity.width);
    const s32 unit_y = static_cast<s32>(render_area_granularity.height);
    const vk::Extent2D extent = framebuffer->Extent();
    const auto down = [](s32 v, s32 unit) { return v / unit * unit; };
    const auto up = [](s32 v, s32 unit) { return (v + unit - 1) / unit * unit; };
    Common::Rectangle<s32> core{
        up(area.left, unit_x),
        area.top == static_cast<s32>(extent.height) ? area.top : down(area.top, unit_y),
        area.right == static_cast<s32>(extent.width) ? area.right : down(area.right, unit_x),
        up(area.bottom, unit_y)};
    if (core.right <= core.left || core.top <= core.bottom) {
        core = area;
    }
    // What `area` has beyond it, in up to four strips
    std::array<Common::Rectangle<s32>, 4> strips{};
    u32 num_strips = 0;
    if (core.left > area.left) {
        strips[num_strips++] = {area.left, area.top, core.left, area.bottom};
    }
    if (area.right > core.right) {
        strips[num_strips++] = {core.right, area.top, area.right, area.bottom};
    }
    if (core.bottom > area.bottom) {
        strips[num_strips++] = {core.left, core.bottom, core.right, area.bottom};
    }
    if (area.top > core.top) {
        strips[num_strips++] = {core.left, area.top, core.right, core.top};
    }

    Surface& depth_surface = res_cache.GetSurface(framebuffer->depth_id);
    Surface* const colour_surface = colour ? &res_cache.GetSurface(framebuffer->color_id) : nullptr;
    // All of `area` is cleared below, in pieces: a copy that waits to be put within it (a
    // list's depth put back, TextureRuntime::CopyWhenUsed) is given up before the first piece
    // would carry it out
    runtime.NoteAreaOverwritten(depth_surface, Common::Rectangle<u32>{
                                                   static_cast<u32>(area.left),
                                                   static_cast<u32>(area.top),
                                                   static_cast<u32>(area.right),
                                                   static_cast<u32>(area.bottom)});
    const auto clear = [&](const Common::Rectangle<s32>& rect) {
        const Common::Rectangle<u32> texture_rect{
            static_cast<u32>(rect.left), static_cast<u32>(rect.top), static_cast<u32>(rect.right),
            static_cast<u32>(rect.bottom)};
        VideoCore::TextureClear depth_clear{.texture_level = 0, .texture_rect = texture_rect};
        depth_clear.value.depth = depth;
        depth_clear.value.stencil = stencil;
        runtime.ClearTexture(depth_surface, depth_clear);
        if (colour_surface) {
            VideoCore::TextureClear colour_clear{.texture_level = 0, .texture_rect = texture_rect};
            colour_clear.value.color =
                Common::Vec4f{(*colour)[0] / 255.f, (*colour)[1] / 255.f, (*colour)[2] / 255.f,
                              (*colour)[3] / 255.f};
            runtime.ClearTexture(*colour_surface, colour_clear);
        }
    };
    // The strips at once, on their own; then the pass's area, held back for the pass to begin
    // with (RenderManager::BeginRendering). Where it cannot, the clears are carried out before
    // it and it loads what they left: the draws after see the same either way.
    if (num_strips > 0) {
        renderpass_cache.SetClearDeferral(false);
        for (u32 i = 0; i < num_strips; i++) {
            clear(strips[i]);
        }
        renderpass_cache.SetClearDeferral(true);
    }
    clear(core);
    const Common::Rectangle<u32> pass_rect{static_cast<u32>(core.left), static_cast<u32>(core.top),
                                           static_cast<u32>(core.right),
                                           static_cast<u32>(core.bottom)};
    renderpass_cache.NoteDrawReads({});
    renderpass_cache.BeginRendering(framebuffer, pass_rect, false, false);
    CITRA_FRAME_DUMP("  vk draw done as the clears its pass begins with: depth {} stencil {:02X} "
                     "colour {} over {}x{} at {},{}, {} strips beyond it cleared first",
                     depth, stencil,
                     colour ? fmt::format("{:02X}{:02X}{:02X}{:02X}", (*colour)[0], (*colour)[1],
                                          (*colour)[2], (*colour)[3])
                            : std::string{"kept"},
                     core.right - core.left, core.top - core.bottom, core.left, core.bottom,
                     num_strips);
    Common::Hitches::NoteDrawAsClear(u64(area.right - area.left) * u64(area.top - area.bottom));
    return true;
}

} // namespace Vulkan
