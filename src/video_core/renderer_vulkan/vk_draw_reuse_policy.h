// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <unordered_map>
#include "common/common_types.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/shader/generator/pica_fs_config.h"

namespace Vulkan {

/**
 * Zero-cost state structures for Vulkan draw-site caching, descriptor reuse, attachment
 * retention, and redrawn-target detection (isolated from RasterizerVulkan).
 */
struct DrawSite {
    /// Log2 slot count of the direct-mapped draw-site cache (4096 slots).
    static constexpr u32 SITE_BITS = 12;

    bool filled{};
    u64 shaping{};
    u64 vs_code_hash{};
    u64 vs_swizzle_hash{};
    const void* shader_cache{};
    /// Pica::PicaCore::DrawsWide
    bool wide{};
    Pica::Shader::UserConfig user_config{};
    PipelineCache::ChosenShader vs;
    PipelineCache::ChosenShader gs;
    PipelineCache::ChosenShader fs;
    bool has_vs{};
    bool has_gs{};
    bool has_fs{};
    bool fs_depth_from_viewport{};
    bool fs_host_scissor{};
    bool fs_color_unused{};
    u8 fs_rows_from_top{};
    u8 fs_own_pixel{};
    /// Lighting tables that held 0 and 1 throughout (low and high halves) when chosen.
    u64 fs_flat_tables{};
    /// Lowest and highest vertex index, valid while has_index_range && index_generation match.
    bool has_index_range{};
    u32 index_min{};
    u32 index_max{};
    u64 index_generation{};
};

/// Texture descriptor binding snapshot for cross-draw descriptor set reuse.
struct TextureBinding {
    vk::ImageView view{};
    vk::Sampler sampler{};
    bool operator==(const TextureBinding&) const = default;
};

struct LastTextureSet {
    std::array<TextureBinding, 4> bindings{};
    u64 tick{};
    bool valid{};
};

/// Guest render target and attachment flags from the previous draw, used to keep attachments
/// bound across consecutive draws that toggle colour or depth writes.
struct BoundTarget {
    PAddr color_addr{};
    PAddr depth_addr{};
    u32 width{};
    u32 height{};
    u32 color_format{};
    u32 depth_format{};
    bool color{};
    bool depth{};
    bool valid{};
};

/// Tracks the last two frames each render target was drawn to so async-shader deferral knows
/// whether a target is redrawn every frame (safe to skip a missing small draw) vs. drawn once.
struct TargetUse {
    u64 last{};
    u64 before{};
};

} // namespace Vulkan
