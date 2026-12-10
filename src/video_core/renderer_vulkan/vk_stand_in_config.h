// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <array>
#include <cstddef>

#include "common/common_types.h"
#include "common/vector_math.h"
#include "video_core/shader/generator/pica_fs_config.h"
#include "video_core/shader/generator/shader_uniforms.h"

namespace Vulkan {

/// What pipelines know the stand-in fragment shaders by (Vulkan::StandIn), where they have the
/// hash of a configuration for any other: this number plus the variant, plus STAND_IN_VARIANT_STRIDE
/// times how coarsely the pipeline shades (StandInShaderId)
constexpr u64 STAND_IN_SHADER_ID = 0x5354414E44494E00ULL;
constexpr u32 STAND_IN_VARIANT_STRIDE = 32;
constexpr bool IsStandInShader(u64 fragment_shader_id) {
    return fragment_shader_id >= STAND_IN_SHADER_ID &&
           fragment_shader_id < STAND_IN_SHADER_ID + 4 * STAND_IN_VARIANT_STRIDE;
}
/// Variants 0..11 are the hot plain forms (6 lit, 6 unlit); 12..16 add procedural textures and
/// custom normal maps while still supporting coarse shading (STAND_IN_COARSE_VARIANTS = 17).
/// Variants 17..25 (shadow targets, own-pixel subpass reads, and min/max blend emulation) always
/// shade at full 1x1 pixel rate.
constexpr u32 STAND_IN_LIT_VARIANTS = 6;
constexpr u32 STAND_IN_PLAIN_VARIANTS = 2 * STAND_IN_LIT_VARIANTS; // 12 (0..11)
constexpr u32 STAND_IN_PROCTEX_LIT_BASE = STAND_IN_PLAIN_VARIANTS; // 12..14 (TEX0_KIND 0..2)
constexpr u32 STAND_IN_PROCTEX_UNLIT_VARIANT = 15;                 // 15 (TEX0_KIND 0, LIT 0)
constexpr u32 STAND_IN_CUSTOM_NORMAL_VARIANT = 16;                 // 16 (TEX0_KIND 0, LIT 1)
constexpr u32 STAND_IN_COARSE_VARIANTS = 17;                       // 0..16 allow coarse shading
constexpr u32 STAND_IN_SHADOW_BASE = STAND_IN_COARSE_VARIANTS;     // 17..19 (TEX0_KIND 0..2)
constexpr u32 STAND_IN_OWN_PIXEL_FAST_VARIANT = 20;                // 20 (LIT 0, OWN_PIXEL 1)
constexpr u32 STAND_IN_OWN_PIXEL_FULL_VARIANT = 21;                // 21 (LIT 1, PROCTEX 1, OWN_PIXEL)
constexpr u32 STAND_IN_BLEND_FAST_VARIANT = 22;                    // 22 (LIT 0, BLEND_EMUL 1)
constexpr u32 STAND_IN_BLEND_FULL_BASE = 23;                       // 23..25 (TEX0_KIND 0..2)
constexpr u32 STAND_IN_TOTAL_VARIANTS = 26;

/// The id of a variant in a pipeline that shades one fragment for a square of pixels with a side
/// of two to the power `rate_log2` (0: a pixel each). The stand-in takes several times as long as
/// the shader it stands in for, for the frames it is drawn with; shaded coarsely it takes a
/// fraction of that, and the squares are chosen no larger than a pixel of the console. The rate
/// is in the id because it is part of the pipeline: a game draws to targets of more than one
/// scale in a frame, and each pipeline has to have the rate of its own.
constexpr u64 StandInShaderId(u32 variant, u32 rate_log2) {
    return STAND_IN_SHADER_ID + variant +
           STAND_IN_VARIANT_STRIDE * (variant < STAND_IN_COARSE_VARIANTS ? rate_log2 : 0);
}
constexpr u32 StandInShadingRateOf(u64 fragment_shader_id) {
    return IsStandInShader(fragment_shader_id)
               ? static_cast<u32>((fragment_shader_id - STAND_IN_SHADER_ID) /
                                  STAND_IN_VARIANT_STRIDE)
               : 0u;
}
/// The coarsest rate a target with so many samples can have, of the rate wanted: the GPUs that
/// shade coarsely at all do four by four for one sample only, two by two for up to four
constexpr u32 StandInShadingRateFor(u32 log2_of_side, u32 samples) {
    const u32 most = samples > 4 ? 0u : samples > 1 ? 1u : 2u;
    return log2_of_side < most ? log2_of_side : most;
}

/// One combiner stage as the stand-in fragment shader reads it (Stage in
/// host_shaders/vulkan_stand_in.frag, where the members are described)
struct StandInStage {
    Common::Vec4i red;
    Common::Vec4i green;
    Common::Vec4i blue;
    Common::Vec4i alpha;
    Common::Vec4f color_sign;
    Common::Vec4f color_add;
    Common::Vec4f alpha_sign;
    Common::Vec4f alpha_add;
};
static_assert(sizeof(StandInStage) == 128);

/// What a generated fragment shader has built in, as the stand-in reads it from the uniform
/// block (the si_ members of fs_data in host_shaders/vulkan_stand_in.frag)
struct StandInConfig {
    Common::Vec4i frame;
    std::array<Common::Vec4i, 3> units;
    Common::Vec4i lighting;
    Common::Vec4i shadow;
    std::array<Common::Vec4i, 7> luts;
    std::array<Common::Vec4f, 7> lut_values;
    std::array<Common::Vec4i, 8> lights;
    Common::Vec4i stage_count;
    std::array<StandInStage, 6> stages;
    Common::Vec4i proctex_0;
    Common::Vec4i proctex_1;
    Common::Vec4f proctex_2;
    Common::Vec4i blend;
};
static_assert(sizeof(StandInConfig) == 1296);

/// The fragment stage's uniform block of a draw that is drawn with the stand-in
struct StandInUniformData {
    Pica::Shader::Generator::FSUniformData fs;
    StandInConfig config;
};
static_assert(offsetof(StandInUniformData, config) ==
              sizeof(Pica::Shader::Generator::FSUniformData));
static_assert(sizeof(StandInUniformData) < 16384);

/// Pure configuration and coverage queries (usable from headless tests without Vulkan headers).
bool StandInConfigure(const Pica::Shader::FSConfig& fs, const Pica::Shader::UserConfig& user,
                      Pica::TexturingRegs::TextureConfig::TextureType bound_to_unit_0,
                      u32 rate_log2, StandInConfig& config, u32& variant);

const char* StandInWhyNotKnown(const Pica::Shader::FSConfig& fs,
                               const Pica::Shader::UserConfig& user,
                               Pica::TexturingRegs::TextureConfig::TextureType bound_to_unit_0);

} // namespace Vulkan
