// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// Depth-first solid-draw pass reordering and A/B timing integration for RasterizerVulkan.

#include <algorithm>
#include <array>
#include <vector>
#include "common/logging/log.h"
#include "common/trace_markers.h"
#include "video_core/frame_state_dump.h"
#include "video_core/renderer_vulkan/vk_depth_first.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Vulkan {

void RasterizerVulkan::HoldOrRecord(HeldDraw& draw) {
    DepthFirst& state = *depth_first;
    const u32 experiments = Common::TraceMarkers::Experiments4();
    const u32 variants = Common::TraceMarkers::Experiments5();
    const bool log_order = (variants & Common::TraceMarkers::DepthFirstOrderLog) != 0;
    // With the driver that does not hang with it, or where it is asked for: see the note on
    // the driver's hang in the header
    const bool asked_for = depth_first_by_default ||
                           (experiments & Common::TraceMarkers::AlwaysDepthFirst) != 0 ||
                           (variants & Common::TraceMarkers::DepthFirstByTurns) != 0;
    if (state.ends_run || !asked_for || (experiments & Common::TraceMarkers::NoDepthFirst) != 0) {
        // (What was held is before it in the game's order)
        FlushHeldDraws();
        RecordHeld(draw, false);
        if (log_order) {
            state.order += state.veils ? 'V' : state.ends_run ? 'X' : state.eligible ? 'e' : '.';
        }
        return;
    }
    const bool always = (experiments & Common::TraceMarkers::AlwaysDepthFirst) != 0;
    // (The viewport, as four whole numbers in one)
    const auto& viewport = draw.info.dynamic_info.viewport;
    const u64 area = (static_cast<u64>(static_cast<u16>(viewport.left)) << 48) |
                     (static_cast<u64>(static_cast<u16>(viewport.top)) << 32) |
                     (static_cast<u64>(static_cast<u16>(viewport.right)) << 16) |
                     static_cast<u64>(static_cast<u16>(viewport.bottom));
    if (state.eligible) {
        DepthFirst::Target& target =
            state.policy.TargetFor(renderpass_cache.OpenFramebuffer(), area, frame_count);
        target.eligible++;
        const bool worth_it = always || target.eligible_before >= DepthFirst::MIN_ELIGIBLE;
        const bool wanted = worth_it && (always || target.on_now);
        bool made = false;
        if (wanted) {
            state.holding = true;
            made = MakeDepthFirst(draw);
        }
        if (worth_it) {
            // (For the times of passes with and without, see NotePassTime. A pass in which a
            // draw's pipelines were not there yet is neither: both marks, and it is not counted)
            renderpass_cache.NoteDepthFirst(made ? 1 : 2);
        }
    } else if (!state.holding && (variants & Common::TraceMarkers::DepthFirstFromFirstSuch) == 0) {
        // Held from the pass's first draw on, where depth will be drawn first: the draws for
        // depth alone then come before every draw that writes colour, which is what lets the
        // driver keep its coarse depth test for the pass (a draw for depth alone after one that
        // tests depth and writes colour turns its writing off for the rest of the pass: Turnip,
        // "Depth write + no color writes")
        DepthFirst::Target* const target =
            state.policy.Known(renderpass_cache.OpenFramebuffer(), area, frame_count);
        if (target && target->eligible_before >= DepthFirst::MIN_ELIGIBLE &&
            (always || target->on_now)) {
            state.holding = true;
        }
    }
    if (log_order) {
        state.order += draw.first_pipeline ? 'D' : (state.eligible ? 'e' : '.');
        if (state.holding && !draw.first_pipeline && !state.eligible) {
            state.order.back() = 'h';
        }
    }
    if (!state.holding) {
        RecordHeld(draw, false);
        return;
    }
    state.held.push_back(draw);
}

void RasterizerVulkan::PassEnds() {
    FlushHeldDraws();
    DepthFirst& state = *depth_first;
    if (state.order.empty()) {
        return;
    }
    // (Now and then, and of passes with something to draw first)
    const auto such = std::count_if(state.order.begin(), state.order.end(),
                                    [](char letter) { return letter == 'D' || letter == 'e'; });
    if (frame_count % 512 == 0 && such >= DepthFirst::MIN_ELIGIBLE) {
        LOG_INFO(Render_Vulkan,
                 "Depth first, the draws of a pass into {:X} (D depth first, e could be, h held, "
                 ". as it comes, X ends a run, V as X: writes depth and lets colour through, | "
                 "held ones recorded): {}",
                 renderpass_cache.OpenFramebuffer(), state.order);
    }
    state.order.clear();
}

bool RasterizerVulkan::MakeDepthFirst(HeldDraw& draw) {
    using Pica::Shader::Generator::ProgramType;
    // For its depth alone: no colour written, and the fragment shader that goes with that
    const u32 variants = Common::TraceMarkers::Experiments5();
    const PipelineCache::ChosenShader shader = pipeline_cache.ChosenFor(ProgramType::FS);
    if ((variants & Common::TraceMarkers::DepthFirstOwnShader) == 0) {
        pipeline_cache.UseFragmentShader(regs, user_config, true, depth_first->host_scissor, true,
                                         0);
    }
    PipelineInfo first = draw.info;
    first.state.blending.color_write_mask = 0;
    GraphicsPipeline* const first_pipeline = pipeline_cache.FindPipeline(first, false, false);
    pipeline_cache.RestoreShader(ProgramType::FS, shader);
    // In its place in the order: shaded where it is what the depth drawn first left. Its own
    // test, "less or equal" with the depth written again, lets through the same pixels (its
    // depth is there already) and needs no pipeline of its own, but writing the depth a second
    // time costs: Monster Hunter's scene pass 5.83 ms at "equal" against 5.99 (Adreno 650, 7x).
    PipelineInfo then = draw.info;
    GraphicsPipeline* then_pipeline = draw.pipeline;
    if ((variants & Common::TraceMarkers::DepthFirstKeepsTest) == 0) {
        then.state.depth_stencil.depth_compare_op.Assign(Pica::FramebufferRegs::CompareFunc::Equal);
        then.state.depth_stencil.depth_write_enable.Assign(0);
        then_pipeline = pipeline_cache.FindPipeline(then, false, false);
    }
    if (!first_pipeline || !then_pipeline) {
        // (Not built yet: drawn as it is this time, which is as right)
        return false;
    }
    draw.first_info = first;
    draw.first_pipeline = first_pipeline;
    draw.info = then;
    draw.pipeline = then_pipeline;
    return true;
}

void RasterizerVulkan::RecordHeld(const HeldDraw& draw, bool first) {
    if (draw.reads_target && !first) {
        // What the draws before it wrote to the colour attachment has to be there for it
        renderpass_cache.RecordColorInputBarrier();
    }
    pipeline_cache.BindFound(first ? draw.first_pipeline : draw.pipeline,
                             first ? draw.first_info : draw.info, draw.bindings,
                             draw.accelerated ? draw.params.vertex_count : draw.stream_count);
    if (!draw.accelerated) {
        scheduler.Record([this, offset = draw.stream_offset,
                          vertex_count = draw.stream_count](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindVertexBuffers(0, stream_buffer.Handle(), offset);
            cmdbuf.draw(vertex_count, 1, 0, 0);
        });
        return;
    }
    scheduler.Record([this, params = draw.params, index = draw.index](vk::CommandBuffer cmdbuf) {
        std::array<vk::DeviceSize, 16> offsets;
        std::transform(params.bindings.begin(), params.bindings.end(), offsets.begin(),
                       [](u32 offset) { return static_cast<vk::DeviceSize>(offset); });
        if (params.in_guest_memory != 0) {
            std::array<vk::Buffer, 16> buffers = vertex_buffers;
            for (u32 i = 0; i < params.binding_count; i++) {
                if ((params.in_guest_memory >> i) & 1) {
                    buffers[i] = guest_memory.Handle();
                }
            }
            cmdbuf.bindVertexBuffers(0, params.binding_count, buffers.data(), offsets.data());
        } else {
            cmdbuf.bindVertexBuffers(0, params.binding_count, vertex_buffers.data(),
                                     offsets.data());
        }
        if (params.is_indexed) {
            cmdbuf.bindIndexBuffer(index.buffer, index.offset, index.type);
            cmdbuf.drawIndexed(params.vertex_count, 1, 0, params.vertex_offset, 0);
        } else {
            cmdbuf.draw(params.vertex_count, 1, 0, 0);
        }
    });
}

void RasterizerVulkan::FlushHeldDraws() {
    DepthFirst& state = *depth_first;
    if (!state.holding) {
        return;
    }
    state.holding = false;
    // (Taken out first: recording must find nothing held)
    std::vector<HeldDraw> draws;
    draws.swap(state.held);
    const u32 variants = Common::TraceMarkers::Experiments5();
    u32 firsts = 0;
    // For depth alone the order is free, the nearest depth is left whichever way: the last draw
    // first. A game that draws what is near last (Monster Hunter 4: its solid draws shade a
    // pixel 2.6 times for the 0.9 times that are seen) then has the near depth down before the
    // far draws come, and they are turned away by the depth test where they would have been
    // drawn and drawn over.
    const bool in_game_order = (variants & Common::TraceMarkers::DepthFirstInGameOrder) != 0;
    for (u32 turn = 0; turn < ((variants & Common::TraceMarkers::DepthFirstTwice) ? 2u : 1u);
         turn++) {
        for (std::size_t i = 0; i < draws.size(); i++) {
            const HeldDraw& draw = draws[in_game_order ? i : draws.size() - 1 - i];
            if (draw.first_pipeline) {
                RecordHeld(draw, true);
                firsts++;
            }
        }
    }
    const bool twice = (variants & Common::TraceMarkers::DepthFirstPlaceTwice) != 0;
    for (const HeldDraw& draw : draws) {
        RecordHeld(draw, false);
        if (twice && draw.first_pipeline) [[unlikely]] {
            RecordHeld(draw, false);
        }
    }
    if ((variants & Common::TraceMarkers::DepthFirstOrderLog) != 0) {
        state.order += '|';
    }
    CITRA_FRAME_DUMP("  vk {} draws that were held recorded, depth first for {} of them",
                     draws.size(), firsts);
    draws.clear();
    state.held.swap(draws);
}

void RasterizerVulkan::NotePassTime(const GpuPassMeter::Sum& sum) {
    const u32 mode = sum.target.depth_first;
    if (mode != 1 && mode != 2) {
        return;
    }
    depth_first->policy.NotePassTime(sum.target.framebuffer, mode == 1,
                                     static_cast<u64>(sum.time.count()), sum.passes);
}

} // namespace Vulkan
