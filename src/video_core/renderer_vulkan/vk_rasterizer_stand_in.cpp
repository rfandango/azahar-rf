// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// Stand-in fragment shader fallback, CPU-vertex stand-in budgeting, and small-draw wait policy
// for RasterizerVulkan (Phase 2 C-3).

#include <algorithm>
#include <chrono>
#include <cstring>
#include "common/hash.h"
#include "common/logging/log.h"
#include "common/trace_markers.h"
#include "video_core/pica/pica_core.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_shader_timing.h"

namespace Vulkan {

using Pica::Shader::Generator::ProgramType;

bool RasterizerVulkan::StandInOnCpu(u32 vertices) {
    if ((Common::TraceMarkers::Experiments5() & Common::TraceMarkers::StandInNoCpuVertices) != 0) {
        return false;
    }
    const double current_draw_ms =
        stand_in_cpu_draw
            ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                        stand_in_cpu_started)
                  .count()
            : 0.0;
    if (stand_in_cpu_frame_ms + current_draw_ms >= STAND_IN_CPU_MS_A_FRAME ||
        stand_in_cpu_vertices + vertices > STAND_IN_CPU_VERTICES_A_FRAME) {
        return false;
    }
    // What will draw the triangles: the stand-in, where it is in use and knows the draw, if the
    // draw's own fragment shader cannot. Without the stand-in only that shader can, in a
    // pipeline with the pass-through vertex shader: the draw is taken if that pipeline is there
    // now, which it is when only the vertex side was missing (the fragment part is built, and
    // the two are put together without the driver compiling anything). A GPU the stand-in is
    // not used on, one that cannot shade coarsely, left every such draw out.
    const bool stand_in_draws = stand_in && StandInEntryOfDraw(StandInRateOfDraw()) != nullptr;
    if (!stand_in_draws && !OwnPipelineForCpuVertices()) {
        return false;
    }
    if (stand_in_cpu_draw) {
        // (One of the same batch came before)
        EndStandInCpuShading();
    }
    stand_in_cpu_vertices += vertices;
    stand_in_cpu_logged_vertices += vertices;
    stand_in_cpu_taken++;
    stand_in_cpu_draw = true;
    stand_in_cpu_started = std::chrono::steady_clock::now();
    return true;
}

bool RasterizerVulkan::OwnPipelineForCpuVertices() {
    // The pipeline DrawTriangles will ask for: the draw's state and fragment shader as they are
    // now, with what triangles shaded here are drawn with
    const PipelineCache::ChosenShader vs = pipeline_cache.ChosenFor(ProgramType::VS);
    const PipelineCache::ChosenShader gs = pipeline_cache.ChosenFor(ProgramType::GS);
    PipelineInfo info = pipeline_info;
    info.state.rasterization.topology.Assign(Pica::PipelineRegs::TriangleTopology::List);
    info.state.vertex_layout = software_layout;
    pipeline_cache.UseTrivialVertexShader(pica.DrawsWide());
    pipeline_cache.UseTrivialGeometryShader();
    // (Not waited for; if it has to be built, that begins here and it is there for the frames
    // that follow)
    GraphicsPipeline* const pipeline = pipeline_cache.FindPipeline(info, false, false);
    pipeline_cache.RestoreShader(ProgramType::VS, vs);
    pipeline_cache.RestoreShader(ProgramType::GS, gs);
    return pipeline != nullptr;
}

void RasterizerVulkan::EndStandInCpuShading() {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                stand_in_cpu_started)
                          .count();
    stand_in_cpu_shading_ms += ms;
    stand_in_cpu_frame_ms += ms;
    stand_in_cpu_longest_ms = std::max(stand_in_cpu_longest_ms, ms);
}

RasterizerVulkan::StandInEntry* RasterizerVulkan::StandInEntryOfDraw(u32 rate) {
    if (stand_in_configs.size() >= 4096) {
        stand_in_configs.clear();
    }
    // (By the shader, by what unit 0 holds, by how coarsely the draw is shaded, and by
    // user_config: draws whose colour nobody reads share a shader whatever kind of texture is
    // bound there, and the stand-in has to declare that kind; and the configuration says the rate)
    const PipelineCache::ChosenShader own = pipeline_cache.ChosenFor(ProgramType::FS);
    const auto bound_to_unit_0 = regs.texturing.texture0.type.Value();
    const auto [it, is_new] = stand_in_configs.try_emplace(Common::HashCombine(
        own.hash, u64{static_cast<u32>(bound_to_unit_0)}, u64{rate}, u64{user_config.raw}));
    StandInEntry& entry = it->second;
    if (is_new) {
        // The configuration the draw's own shader is made of (ShaderDiskCache::UseFragmentShader)
        Pica::Shader::FSConfig fs{regs};
        fs.lighting.FoldFlatTables(static_cast<u32>(stand_in_draw.flat_tables),
                                   static_cast<u32>(stand_in_draw.flat_tables >> 32));
        fs.framebuffer.depth_from_viewport.Assign(stand_in_draw.depth_from_viewport);
        fs.texture.rows_from_top.Assign(stand_in_draw.rows_from_top);
        fs.texture.own_pixel.Assign(stand_in_draw.own_pixel);
        if (stand_in_draw.host_scissor &&
            fs.framebuffer.scissor_test_mode == Pica::RasterizerRegs::ScissorMode::Include) {
            fs.framebuffer.scissor_test_mode.Assign(Pica::RasterizerRegs::ScissorMode::Disabled);
        }
        if (stand_in_draw.color_unused) {
            fs.KeepDepthOnly();
        }
        fs.ApplyProfile(stand_in_profile);
        entry.known =
            StandIn::Configure(fs, user_config, bound_to_unit_0, rate, entry.config, entry.variant);
        if (!entry.known) {
            const char* const why = StandIn::WhyNotKnown(fs, user_config, bound_to_unit_0);
            LOG_INFO(Render_Vulkan, "Stand-in fragment shader: a draw it does not know ({})",
                     why ? why : "unknown");
        }
    }
    return entry.known ? &entry : nullptr;
}

GraphicsPipeline* RasterizerVulkan::FindStandIn(PipelineInfo& info,
                                                PipelineCache::Bindings& bindings,
                                                PipelineCache::ChosenShader& own) {
    own = pipeline_cache.ChosenFor(ProgramType::FS);
    const u32 rate = StandInRateOfDraw();
    StandInEntry* const found = StandInEntryOfDraw(rate);
    if (!found) {
        stand_in_not_known++;
        return nullptr;
    }
    StandInEntry& entry = *found;

    pipeline_cache.RestoreShader(
        ProgramType::FS, {stand_in->ShaderOf(entry.variant), StandIn::IdOf(entry.variant, rate)});
    info = pipeline_info;
    // Put together from the draw's vertex stage and the stand-in's fragment stage if both are
    // built. If not, the vertex stage is new as well: the pipeline is built from here on, ahead
    // of those that draws can be left out for (it needs the vertex stage only, which the
    // draw's own pipeline waits for too), and the draw is left out this time.
    GraphicsPipeline* const pipeline = pipeline_cache.FindPipeline(info, true, false);
    if (!pipeline || !pipeline->IsDone()) {
        pipeline_cache.RestoreShader(ProgramType::FS, own);
        stand_in_not_ready++;
        return nullptr;
    }

    // The fragment stage's block with the stand-in's configuration after it, where the set of
    // such draws has it
    auto [data, offset, invalidate] =
        uniform_buffer.Map(uniform_size_aligned_stand_in, uniform_buffer_alignment);
    std::memcpy(data, &fs_data, sizeof(fs_data));
    std::memcpy(data + sizeof(fs_data), &entry.config, sizeof(entry.config));
    uniform_buffer.Commit(uniform_size_aligned_stand_in);
    if (invalidate) {
        // The buffer began anew with this: the draw's other blocks are written again
        vs_data_dirty = true;
        fs_data_dirty = true;
        pica.vs_setup.uniforms_dirty = true;
        UploadUniforms(true);
    }
    bindings = pipeline_cache.CurrentBindings();
    bindings.sets[0] = stand_in_buffer_set;
    bindings.offsets[2] = static_cast<u32>(offset);
    stand_in_draws++;
    return pipeline;
}

u32 RasterizerVulkan::StandInRateOfDraw() const {
    // Shaded coarsely where the GPU can, in squares no larger than a pixel of the console at the
    // scale the draw's own target has. Not every target has the scale games are rendered at: a
    // shadow map keeps the console's size (RasterizerCache::GetFramebufferSurfaces), and is
    // drawn to between the draws of the scene.
    const u32 whole_scale = draw_framebuffer->Scale().Steps() / Common::ResolutionScale::STEPS;
    u32 rate = std::min(instance.MaxShadingRateLog2(), whole_scale >= 4   ? 2u
                                                       : whole_scale >= 2 ? 1u
                                                                          : 0u);
    if ((Common::TraceMarkers::Experiments5() & Common::TraceMarkers::StandInAtFullRate) != 0) {
        rate = 0;
    }
    return StandInShadingRateFor(rate, pipeline_info.state.attachments.sample_count);
}

void RasterizerVulkan::RefreshStandIn() {
    // (Its parts are asked for anew in the shader cache of another title)
    if (stand_in_warmed_for != pipeline_cache.DiskCacheIdentity()) {
        stand_in_warmed_for = pipeline_cache.DiskCacheIdentity();
        stand_in_warmed.clear();
    }
    const u32 rate = StandInRateOfDraw();
    const bool wide = pica.DrawsWide();
    const u64 key = Common::HashCombine(Common::ComputeStructHash64(pipeline_info.state.attachments),
                                        u64{rate}, u64{wide ? 1u : 0u});
    if (stand_in_warmed.contains(key)) {
        return;
    }
    if (stand_in_warmed.size() >= 64) {
        return;
    }
    const bool first = stand_in_warmed.empty();
    stand_in_warmed.insert(key);
    if (first) {
        LOG_INFO(Render_Vulkan,
                 "Stand-in fragment shader: one fragment for {0}x{0} pixels in targets at {1}x "
                 "(the GPU does up to {2}x{2})",
                 1u << rate, draw_framebuffer->Scale().Steps() / Common::ResolutionScale::STEPS,
                 1u << instance.MaxShadingRateLog2());
    }
    WarmStandIn(rate, wide);
}

void RasterizerVulkan::WarmStandIn(u32 rate, bool wide) {
    // Pre-build stand-in fragment GPL parts for the actual attachment tuple and pass-through VS
    // (narrow or 16:9 wide) of the draw being prepared, so targets with RGB8/RGB565, no depth,
    // own-pixel input attachment, or shadow maps do not miss the stand-in on their first cold draw.
    const PipelineCache::ChosenShader vs = pipeline_cache.ChosenFor(ProgramType::VS);
    const PipelineCache::ChosenShader gs = pipeline_cache.ChosenFor(ProgramType::GS);
    const PipelineCache::ChosenShader fs = pipeline_cache.ChosenFor(ProgramType::FS);
    PipelineInfo info = pipeline_info;
    info.state.vertex_layout = software_layout;
    info.state.rasterization.topology.Assign(Pica::PipelineRegs::TriangleTopology::List);
    pipeline_cache.UseTrivialVertexShader(wide);
    pipeline_cache.UseTrivialGeometryShader();
    const auto warm = [&](u32 variant, u32 variant_rate) {
        pipeline_cache.RestoreShader(
            ProgramType::FS, {stand_in->ShaderOf(variant), StandIn::IdOf(variant, variant_rate)});
        pipeline_cache.FindPipeline(info, false, false);
    };
    const auto& att = info.state.attachments;
    if (att.color == VideoCore::PixelFormat::Invalid &&
        att.depth == VideoCore::PixelFormat::Invalid) {
        for (u32 v = STAND_IN_SHADOW_BASE; v < STAND_IN_SHADOW_BASE + 3; v++) {
            warm(v, 0);
        }
    } else {
        for (u32 v = 0; v < STAND_IN_PLAIN_VARIANTS; v++) {
            warm(v, rate);
        }
        if (att.color_input != 0) {
            warm(STAND_IN_OWN_PIXEL_FAST_VARIANT, 0);
        }
    }
    pipeline_cache.RestoreShader(ProgramType::VS, vs);
    pipeline_cache.RestoreShader(ProgramType::GS, gs);
    pipeline_cache.RestoreShader(ProgramType::FS, fs);
}

bool RasterizerVulkan::SmallDrawMustShow(bool is_indexed) {
    // What is drawn once has to be drawn: nothing would bring it back
    if (!target_redrawn) {
        LOG_SHADER_TIMING("Small draw waits for its pipeline: its target is not drawn anew");
        return true;
    }
    // A quarter of the viewport and more is a pass over the screen, which what is drawn
    // after it builds on; less is a sprite, a glyph or a particle
    constexpr float PASS_SHARE = 0.25f;
    const float share = pica.SmallDrawViewportShare(is_indexed);
    if (share >= PASS_SHARE) {
        // Unless all it does is lay something over what is there: blended with the picture
        // below and leaving depth and stencil as they are, a fade, a tint or a glow comes a
        // frame late as unnoticed as a sprite does. What replaces the picture cannot.
        const auto& blending = pipeline_info.state.blending;
        const bool overlay =
            blending.blend_enable != 0 &&
            blending.dst_color_blend_factor != Pica::FramebufferRegs::BlendFactor::Zero &&
            !pipeline_info.IsDepthWriteEnabled();
        LOG_SHADER_TIMING("Small draw {} its pipeline: {:.0f}% of the viewport{}",
                          overlay ? "left out without" : "waits for", share * 100.f,
                          overlay ? ", laid over what is there" : "");
        return !overlay;
    }
    LOG_SHADER_TIMING("Small draw left out without its pipeline: {:.0f}% of the viewport",
                      share * 100.f);
    return false;
}

} // namespace Vulkan
