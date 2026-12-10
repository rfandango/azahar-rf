// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <string>
#include <vector>
#include "common/common_types.h"
#include "video_core/renderer_vulkan/vk_depth_first_policy.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"

namespace Vulkan {

struct DrawParams {
    u32 vertex_count;
    s32 vertex_offset;
    u32 binding_count;
    std::array<u32, 16> bindings;
    u16 in_guest_memory; ///< See RasterizerVulkan::bindings_in_guest_memory
    bool is_indexed;
};

/// A draw put together and held back for depth-first reordering.
struct RasterizerVulkan::HeldDraw {
    /// As drawn in game order (with depth test "equal" and depth write off when depth-first).
    PipelineInfo info{};
    GraphicsPipeline* pipeline{};
    /// Depth-only pass drawn before the run; null if not drawn depth-first.
    PipelineInfo first_info{};
    GraphicsPipeline* first_pipeline{};
    PipelineCache::Bindings bindings{};
    bool accelerated{};
    DrawParams params{};
    IndexBinding index{};
    u32 stream_offset{};
    u32 stream_count{};
    /// Shader reads the colour attachment at the pixel it writes to.
    bool reads_target{};
};

struct RasterizerVulkan::DepthFirst {
    using Target = DepthFirstPolicy::Target;
    static constexpr u32 MIN_ELIGIBLE = DepthFirstPolicy::Thresholds::MIN_ELIGIBLE;

    DepthFirstPolicy policy{};
    std::vector<HeldDraw> held;
    bool holding{};
    /// Checking aid (DepthFirstOrderLog): draws of the pass under way, a letter each.
    std::string order;
    // Per-draw flags populated in RasterizerVulkan::Draw.
    bool eligible{};
    bool ends_run{};
    bool veils{};
    bool host_scissor{};
};

} // namespace Vulkan
