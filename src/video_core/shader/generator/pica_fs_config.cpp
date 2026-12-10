// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <cstring>
#include "common/settings.h"
#include "common/trace_markers.h"
#include "video_core/pica_types.h"
#include "video_core/shader/generator/pica_fs_config.h"

namespace Pica::Shader {

std::optional<ViewportDepthRange> GetViewportDepthRange(const Pica::RasterizerRegs& regs) {
    if (regs.depthmap_enable != Pica::RasterizerRegs::DepthBuffering::ZBuffering) {
        return std::nullopt;
    }
    const float scale = f24::FromRaw(regs.viewport_depth_range).ToFloat32();
    const float offset = f24::FromRaw(regs.viewport_depth_near_plane).ToFloat32();
    // The rasterized depth is -z/w in [0, 1], so depth = offset - scale * rasterized_depth.
    const float min_depth = offset;
    const float max_depth = offset - scale;
    const auto representable = [](float bound) { return bound >= 0.f && bound <= 1.f; };
    if (!representable(min_depth) || !representable(max_depth)) {
        return std::nullopt;
    }
    return ViewportDepthRange{min_depth, max_depth};
}

FramebufferConfig::FramebufferConfig(const Pica::RegsInternal& regs) {
    const auto& output_merger = regs.framebuffer.output_merger;
    scissor_test_mode.Assign(regs.rasterizer.scissor_test.mode);
    depthmap_enable.Assign(regs.rasterizer.depthmap_enable);
    shadow_rendering.Assign(regs.framebuffer.IsShadowRendering());
    alpha_test_func.Assign(output_merger.alpha_test.enable
                               ? output_merger.alpha_test.func.Value()
                               : Pica::FramebufferRegs::CompareFunc::Always);

    alphablend_enable.Assign(output_merger.alphablend_enable);
    requested_logic_op = output_merger.logic_op;

    logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);

    if (alphablend_enable) {
        requested_rgb_blend.eq = output_merger.alpha_blending.blend_equation_rgb.Value();
        requested_rgb_blend.src_factor = output_merger.alpha_blending.factor_source_rgb;
        requested_rgb_blend.dst_factor = output_merger.alpha_blending.factor_dest_rgb;

        requested_alpha_blend.eq = output_merger.alpha_blending.blend_equation_a.Value();
        requested_alpha_blend.src_factor = output_merger.alpha_blending.factor_source_a;
        requested_alpha_blend.dst_factor = output_merger.alpha_blending.factor_dest_a;
    }
}

void FramebufferConfig::ApplyProfile(const Profile& profile) {
    // Emulate logic op in the shader if needed and not supported.
    if (!profile.has_logic_op && !alphablend_enable) {
        logic_op.Assign(requested_logic_op);
    }

    if (!alphablend_enable) {
        return;
    }

    // Check if we don't need blend min/max emulation.
    if (profile.has_blend_minmax_factor) {
        requested_rgb_blend.SetMinMaxEmulationDisabled();
        requested_alpha_blend.SetMinMaxEmulationDisabled();
    } else if (profile.is_vulkan) {
        // VK_BLEND_OP_MIN/MAX ignore the blend factors, unlike the PICA hardware.
        if (requested_rgb_blend.UsesNoOpFactors()) {
            requested_rgb_blend.SetMinMaxEmulationDisabled();
        }
        if (requested_alpha_blend.UsesNoOpFactors()) {
            requested_alpha_blend.SetMinMaxEmulationDisabled();
        }
    }
}

TextureConfig::TextureConfig(const Pica::TexturingRegs& regs) {
    texture0_type.Assign(regs.texture0.type);
    texture2_use_coord1.Assign(regs.main_config.texture2_use_coord1 != 0);
    combiner_buffer_input.Assign(regs.tev_combiner_buffer_input.update_mask_rgb.Value() |
                                 regs.tev_combiner_buffer_input.update_mask_a.Value() << 4);
    fog_mode.Assign(regs.fog_mode);
    fog_flip.Assign(regs.fog_flip != 0);
    shadow_texture_orthographic.Assign(regs.shadow.orthographic != 0);

    const auto pica_textures = regs.GetTextures();
    u32 one_level = 0;
    for (u32 tex_index = 0; tex_index < 3; tex_index++) {
        requested_wrap[tex_index].s = pica_textures[tex_index].config.wrap_s;
        requested_wrap[tex_index].t = pica_textures[tex_index].config.wrap_t;

        texture_border_color[tex_index].enable_s.Assign(false);
        texture_border_color[tex_index].enable_t.Assign(false);

        // A texture without smaller levels is sampled at its only one whatever the level of
        // detail comes to, so that need not be worked out: most of what games sample is like
        // that, everything they render into first of all. A unit that is off gets a texture
        // of one level, and only plain 2D textures are sampled with a level of detail.
        const auto& texture = pica_textures[tex_index];
        const bool plain_2d =
            tex_index != 0 || regs.texture0.type == Pica::TexturingRegs::TextureConfig::Texture2D;
        if (!texture.enabled || !plain_2d || texture.config.lod.max_level == 0) {
            one_level |= 1u << tex_index;
        }
    }
    // A resolution factor of 0 follows the window, which is above the console's as a rule
    const bool gpu_picks_level = Settings::values.resolution_factor.GetValue() != 1.f;
    single_level.Assign(one_level);
    hardware_lod.Assign(gpu_picks_level);

    const auto& stages = regs.GetTevStages();
    for (std::size_t i = 0; i < tev_stages.size(); i++) {
        const auto& tev_stage = stages[i];
        tev_stages[i].sources_raw = tev_stage.sources_raw;
        tev_stages[i].modifiers_raw = tev_stage.modifiers_raw;
        tev_stages[i].ops_raw = tev_stage.ops_raw;
        tev_stages[i].scales_raw = tev_stage.scales_raw;
        if (tev_stage.color_op == Pica::TexturingRegs::TevStageConfig::Operation::Dot3_RGBA) {
            tev_stages[i].sources_raw &= 0xFFF;
            tev_stages[i].modifiers_raw &= 0xFFF;
            tev_stages[i].ops_raw &= 0xF;
        }
    }
}

void TextureConfig::ApplyProfile(const Profile& profile) {
    // Emulate custom border color if needed and not supported.
    if (profile.has_custom_border_color) {
        return;
    }

    for (u32 i = 0; i < 3; i++) {
        texture_border_color[i].enable_s.Assign(
            requested_wrap[i].s == Pica::TexturingRegs::TextureConfig::WrapMode::ClampToBorder);

        texture_border_color[i].enable_t.Assign(
            requested_wrap[i].t == Pica::TexturingRegs::TextureConfig::WrapMode::ClampToBorder);
    }
}

LightConfig::LightConfig(const Pica::LightingRegs& regs) {
    if (regs.disable) {
        return;
    }

    enable.Assign(1);
    src_num.Assign(regs.max_light_index + 1);
    config.Assign(regs.config0.config);
    enable_primary_alpha.Assign(regs.config0.enable_primary_alpha);
    enable_secondary_alpha.Assign(regs.config0.enable_secondary_alpha);
    bump_mode.Assign(regs.config0.bump_mode);
    bump_selector.Assign(regs.config0.bump_selector);
    bump_renorm.Assign(regs.config0.disable_bump_renorm == 0);
    clamp_highlights.Assign(regs.config0.clamp_highlights != 0);

    enable_shadow.Assign(regs.config0.enable_shadow != 0);
    if (enable_shadow) {
        shadow_primary.Assign(regs.config0.shadow_primary != 0);
        shadow_secondary.Assign(regs.config0.shadow_secondary != 0);
        shadow_invert.Assign(regs.config0.shadow_invert != 0);
        shadow_alpha.Assign(regs.config0.shadow_alpha != 0);
        shadow_selector.Assign(regs.config0.shadow_selector);
    }

    for (u32 light_index = 0; light_index <= regs.max_light_index; ++light_index) {
        const u32 num = regs.light_enable.GetNum(light_index);
        const auto& light = regs.light[num];
        lights[light_index].num.Assign(num);
        lights[light_index].directional.Assign(light.config.directional != 0);
        lights[light_index].two_sided_diffuse.Assign(light.config.two_sided_diffuse != 0);
        lights[light_index].geometric_factor_0.Assign(light.config.geometric_factor_0 != 0);
        lights[light_index].geometric_factor_1.Assign(light.config.geometric_factor_1 != 0);
        lights[light_index].dist_atten_enable.Assign(!regs.IsDistAttenDisabled(num));
        lights[light_index].spot_atten_enable.Assign(!regs.IsSpotAttenDisabled(num));
        lights[light_index].shadow_enable.Assign(!regs.IsShadowDisabled(num));
        const auto is_black = [](const Pica::LightingRegs::LightColor& color) {
            return color.r == 0 && color.g == 0 && color.b == 0;
        };
        lights[light_index].specular_0_zero.Assign(is_black(light.specular_0));
        lights[light_index].specular_1_zero.Assign(is_black(light.specular_1));
        lights[light_index].diffuse_zero.Assign(is_black(light.diffuse));
        lights[light_index].ambient_zero.Assign(is_black(light.ambient));
    }

    lut_d0.enable.Assign(regs.config1.disable_lut_d0 == 0);
    if (lut_d0.enable) {
        lut_d0.abs_input.Assign(regs.abs_lut_input.disable_d0 == 0);
        lut_d0.type.Assign(regs.lut_input.d0.Value());
        lut_d0.SetScale(regs.lut_scale.GetScale(regs.lut_scale.d0));
    }

    lut_d1.enable.Assign(regs.config1.disable_lut_d1 == 0);
    if (lut_d1.enable) {
        lut_d1.abs_input.Assign(regs.abs_lut_input.disable_d1 == 0);
        lut_d1.type.Assign(regs.lut_input.d1.Value());
        lut_d1.SetScale(regs.lut_scale.GetScale(regs.lut_scale.d1));
    }

    // This is a dummy field due to lack of the corresponding register
    lut_sp.enable.Assign(1);
    lut_sp.abs_input.Assign(regs.abs_lut_input.disable_sp == 0);
    lut_sp.type.Assign(regs.lut_input.sp.Value());
    lut_sp.SetScale(regs.lut_scale.GetScale(regs.lut_scale.sp));

    lut_fr.enable.Assign(regs.config1.disable_lut_fr == 0);
    if (lut_fr.enable) {
        lut_fr.abs_input.Assign(regs.abs_lut_input.disable_fr == 0);
        lut_fr.type.Assign(regs.lut_input.fr.Value());
        lut_fr.SetScale(regs.lut_scale.GetScale(regs.lut_scale.fr));
    }

    lut_rr.enable.Assign(regs.config1.disable_lut_rr == 0);
    if (lut_rr.enable) {
        lut_rr.abs_input.Assign(regs.abs_lut_input.disable_rr == 0);
        lut_rr.type.Assign(regs.lut_input.rr.Value());
        lut_rr.SetScale(regs.lut_scale.GetScale(regs.lut_scale.rr));
    }

    lut_rg.enable.Assign(regs.config1.disable_lut_rg == 0);
    if (lut_rg.enable) {
        lut_rg.abs_input.Assign(regs.abs_lut_input.disable_rg == 0);
        lut_rg.type.Assign(regs.lut_input.rg.Value());
        lut_rg.SetScale(regs.lut_scale.GetScale(regs.lut_scale.rg));
    }

    lut_rb.enable.Assign(regs.config1.disable_lut_rb == 0);
    if (lut_rb.enable) {
        lut_rb.abs_input.Assign(regs.abs_lut_input.disable_rb == 0);
        lut_rb.type.Assign(regs.lut_input.rb.Value());
        lut_rb.SetScale(regs.lut_scale.GetScale(regs.lut_scale.rb));
    }
}

void LightConfig::FoldFlatTables(u32 zero, u32 one) {
    if (!enable || (zero | one) == 0) {
        return;
    }
    using Sampler = Pica::LightingRegs::LightingSampler;
    using Regs = Pica::LightingRegs;
    const auto supported = [&](Sampler sampler) {
        return Regs::IsLightingSamplerSupported(config, sampler);
    };
    const auto bit = [](u32 mask, u32 table) { return ((mask >> table) & 1) != 0; };

    // The tables the lights share: a flat one is a constant, what it is looked up by goes
    const auto fold = [&](LutConfig& lut, Sampler sampler) {
        const u32 table = static_cast<u32>(sampler);
        if (!lut.enable || !supported(sampler)) {
            return;
        }
        if (bit(zero, table)) {
            lut.flat.Assign(LutConfig::FlatZero);
        } else if (bit(one, table)) {
            lut.flat.Assign(LutConfig::FlatOne);
        } else {
            return;
        }
        lut.abs_input.Assign(0);
        lut.type.Assign(Pica::LightingRegs::LightingLutInput::NH);
    };
    fold(lut_d0, Sampler::Distribution0);
    fold(lut_d1, Sampler::Distribution1);
    fold(lut_fr, Sampler::Fresnel);
    fold(lut_rr, Sampler::ReflectRed);
    fold(lut_rg, Sampler::ReflectGreen);
    fold(lut_rb, Sampler::ReflectBlue);

    // The first specular term is D0 times a colour, the second D1 times the reflection, whose
    // green and blue are the red one's where they are not looked up
    const bool d0_zero = lut_d0.flat == LutConfig::FlatZero;
    const bool rr_zero = lut_rr.flat == LutConfig::FlatZero;
    const bool rg_zero = lut_rg.enable && supported(Sampler::ReflectGreen)
                             ? lut_rg.flat == LutConfig::FlatZero
                             : rr_zero;
    const bool rb_zero = lut_rb.enable && supported(Sampler::ReflectBlue)
                             ? lut_rb.flat == LutConfig::FlatZero
                             : rr_zero;
    const bool spec1_zero = lut_d1.flat == LutConfig::FlatZero || (rr_zero && rg_zero && rb_zero);

    // Both attenuations scale every term of their light
    const auto zero_light = [](Light& light) {
        light.specular_0_zero.Assign(1);
        light.specular_1_zero.Assign(1);
        light.diffuse_zero.Assign(1);
        light.ambient_zero.Assign(1);
        light.dist_atten_enable.Assign(0);
        light.spot_atten_enable.Assign(0);
        light.spot_one.Assign(0);
    };
    for (u32 light_index = 0; light_index < src_num; ++light_index) {
        Light& light = lights[light_index];
        const u32 num = light.num;
        if (d0_zero) {
            light.specular_0_zero.Assign(1);
        }
        if (spec1_zero) {
            light.specular_1_zero.Assign(1);
        }
        if (light.dist_atten_enable) {
            const u32 table = static_cast<u32>(Regs::DistanceAttenuationSampler(num));
            if (bit(zero, table)) {
                zero_light(light);
            } else if (bit(one, table)) {
                // The attenuation is the table's value itself
                light.dist_atten_enable.Assign(0);
            }
        }
        if (light.spot_atten_enable && supported(Sampler::SpotlightAttenuation)) {
            const u32 table = static_cast<u32>(Regs::SpotlightAttenuationSampler(num));
            if (bit(zero, table)) {
                zero_light(light);
            } else if (bit(one, table)) {
                if (lut_sp.GetScale() == 1.f) {
                    light.spot_atten_enable.Assign(0);
                } else {
                    light.spot_one.Assign(1);
                }
            }
        }
    }
}

ProcTexConfig::ProcTexConfig(const Pica::TexturingRegs& regs) {
    if (!regs.main_config.texture3_enable) {
        return;
    }

    enable.Assign(1);
    coord.Assign(regs.main_config.texture3_coordinates);
    u_clamp.Assign(regs.proctex.u_clamp);
    v_clamp.Assign(regs.proctex.v_clamp);
    color_combiner.Assign(regs.proctex.color_combiner);
    alpha_combiner.Assign(regs.proctex.alpha_combiner);
    separate_alpha.Assign(regs.proctex.separate_alpha);
    noise_enable.Assign(regs.proctex.noise_enable);
    u_shift.Assign(regs.proctex.u_shift);
    v_shift.Assign(regs.proctex.v_shift);
    lut_width = regs.proctex_lut.width;
    lut_offset0 = regs.proctex_lut_offset.level0;
    lut_offset1 = regs.proctex_lut_offset.level1;
    lut_offset2 = regs.proctex_lut_offset.level2;
    lut_offset3 = regs.proctex_lut_offset.level3;
    lod_min = regs.proctex_lut.lod_min;
    lod_max = regs.proctex_lut.lod_max;
    lut_filter.Assign(regs.proctex_lut.filter);
}

FSConfig::FSConfig(const Pica::RegsInternal& regs)
    : framebuffer{regs}, texture{regs.texturing}, lighting{regs.lighting}, proctex{regs.texturing} {
}

void FSConfig::KeepDepthOnly() {
    const auto scissor = framebuffer.scissor_test_mode.Value();
    const auto depthmap = framebuffer.depthmap_enable.Value();
    const u32 from_viewport = framebuffer.depth_from_viewport.Value();
    // The configuration is hashed and compared as bytes
    std::memset(static_cast<void*>(this), 0, sizeof(*this));
    framebuffer.scissor_test_mode.Assign(scissor);
    framebuffer.depthmap_enable.Assign(depthmap);
    framebuffer.depth_from_viewport.Assign(from_viewport);
    framebuffer.alpha_test_func.Assign(Pica::FramebufferRegs::CompareFunc::Always);
    framebuffer.logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);
    framebuffer.requested_logic_op = Pica::FramebufferRegs::LogicOp::Copy;
    framebuffer.color_unused.Assign(1);
}

} // namespace Pica::Shader
