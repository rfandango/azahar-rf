// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include "common/common_types.h"
#include "video_core/pica/regs_internal.h"

namespace Pica {

/**
 * Pure-C++ policy computing which hardware-enabled PICA200 texture units (0..2) are actually
 * sampled by the current fragment stage (TEV combiner stages, lighting bump map, or lighting
 * shadow texture).
 *
 * Some titles (e.g. Dragon Quest XI's sky dome) leave `texture0_enable = 1` pointing at VRAM
 * address 0x18000000 (the active color framebuffer) on untextured draws whose TEV stages only
 * use PrimaryColor and Constant. Skipping unreferenced units avoids bogus framebuffer self-blits,
 * spurious render-pass splits, premature DownscaledTargetPolicy invalidations, and false
 * FrameLiveness dependencies.
 */
class TextureUsagePolicy {
public:
    struct Thresholds {
        /// Number of PICA200 sampled texture units (units 0, 1, 2; unit 3 is procedural ProcTex).
        static constexpr u32 NUM_TEXTURE_UNITS = 3;

        /// Bitmask covering all PICA200 sampled texture units (bits 0..2).
        static constexpr u32 ALL_TEXTURE_UNITS_MASK = (1u << NUM_TEXTURE_UNITS) - 1u;
    };

    /// Returns a 3-bit mask of PICA texture units (bits 0..2) that are both hardware-enabled and
    /// actually referenced by the fragment stage (TEV, bump mapping, or shadow lookup).
    [[nodiscard]] static u32 SampledUnits(const RegsInternal& regs) noexcept {
        using TextureType = TexturingRegs::TextureConfig::TextureType;
        const auto& main_config = regs.texturing.main_config;

        u32 enabled_mask = 0;
        if (main_config.texture0_enable != 0 &&
            regs.texturing.texture0.type.Value() != TextureType::Disabled) {
            enabled_mask |= 1u << 0;
        }
        if (main_config.texture1_enable != 0) {
            enabled_mask |= 1u << 1;
        }
        if (main_config.texture2_enable != 0) {
            enabled_mask |= 1u << 2;
        }
        if (enabled_mask == 0) {
            return 0;
        }

        u32 referenced_mask = 0;
        using Stage = TexturingRegs::TevStageConfig;
        using Source = Stage::Source;
        using Operation = Stage::Operation;

        const auto mark_source = [&](Source src) {
            switch (src) {
            case Source::Texture0:
                referenced_mask |= 1u << 0;
                break;
            case Source::Texture1:
                referenced_mask |= 1u << 1;
                break;
            case Source::Texture2:
                referenced_mask |= 1u << 2;
                break;
            default:
                break;
            }
        };

        const auto operand_count = [](Operation op) -> u32 {
            switch (op) {
            case Operation::Replace:
                return 1;
            case Operation::Modulate:
            case Operation::Add:
            case Operation::AddSigned:
            case Operation::Subtract:
            case Operation::Dot3_RGB:
            case Operation::Dot3_RGBA:
                return 2;
            case Operation::Lerp:
            case Operation::MultiplyThenAdd:
            case Operation::AddThenMultiply:
            default:
                // Conservatively inspect all 3 operands for unknown/unmapped opcodes.
                return 3;
            }
        };

        for (const auto& stage : regs.texturing.GetTevStages()) {
            const u32 c_ops = operand_count(stage.color_op.Value());
            mark_source(stage.color_source1.Value());
            if (c_ops >= 2) {
                mark_source(stage.color_source2.Value());
            }
            if (c_ops >= 3) {
                mark_source(stage.color_source3.Value());
            }

            const u32 a_ops = operand_count(stage.alpha_op.Value());
            mark_source(stage.alpha_source1.Value());
            if (a_ops >= 2) {
                mark_source(stage.alpha_source2.Value());
            }
            if (a_ops >= 3) {
                mark_source(stage.alpha_source3.Value());
            }
        }

        if (!regs.lighting.disable) {
            const auto bump_mode = regs.lighting.config0.bump_mode.Value();
            if (bump_mode == LightingRegs::LightingBumpMode::NormalMap ||
                bump_mode == LightingRegs::LightingBumpMode::TangentMap) {
                const u32 sel = regs.lighting.config0.bump_selector.Value();
                if (sel < Thresholds::NUM_TEXTURE_UNITS) {
                    referenced_mask |= 1u << sel;
                }
            }
            if (regs.lighting.config0.enable_shadow != 0) {
                const u32 sel = regs.lighting.config0.shadow_selector.Value();
                if (sel < Thresholds::NUM_TEXTURE_UNITS) {
                    referenced_mask |= 1u << sel;
                }
            }
        }

        return enabled_mask & referenced_mask & Thresholds::ALL_TEXTURE_UNITS_MASK;
    }

    [[nodiscard]] static bool IsUnitSampled(const RegsInternal& regs, u32 unit) noexcept {
        if (unit >= Thresholds::NUM_TEXTURE_UNITS) {
            return false;
        }
        return ((SampledUnits(regs) >> unit) & 1u) != 0;
    }

    /// Returns true when fragment lighting is hardware-enabled AND at least one active TEV
    /// combiner operand actually reads PrimaryFragmentColor or SecondaryFragmentColor.
    /// Draws that leave `lighting.disable == 0` stale from an earlier 3D pass while combining
    /// only PrimaryColor / Texture / Constant have zero lighting effect on PICA200 hardware.
    [[nodiscard]] static bool UsesFragmentLighting(const RegsInternal& regs) noexcept {
        if (regs.lighting.disable) {
            return false;
        }

        using Stage = TexturingRegs::TevStageConfig;
        using Source = Stage::Source;
        using Operation = Stage::Operation;

        const auto operand_count = [](Operation op) -> u32 {
            switch (op) {
            case Operation::Replace:
                return 1;
            case Operation::Modulate:
            case Operation::Add:
            case Operation::AddSigned:
            case Operation::Subtract:
            case Operation::Dot3_RGB:
            case Operation::Dot3_RGBA:
                return 2;
            case Operation::Lerp:
            case Operation::MultiplyThenAdd:
            case Operation::AddThenMultiply:
            default:
                return 3;
            }
        };

        const auto is_light_source = [](Source src) noexcept {
            return src == Source::PrimaryFragmentColor || src == Source::SecondaryFragmentColor;
        };

        const auto stages = regs.texturing.GetTevStages();
        for (u32 stage_index = 0; stage_index < stages.size(); ++stage_index) {
            const auto& stage = stages[stage_index];
            const auto resolve_color = [&](Source src) noexcept {
                return (stage_index == 0 && src == Source::Previous) ? stage.color_source3.Value()
                                                                     : src;
            };
            const auto resolve_alpha = [&](Source src) noexcept {
                return (stage_index == 0 && src == Source::Previous) ? stage.alpha_source3.Value()
                                                                     : src;
            };

            const u32 c_ops = operand_count(stage.color_op.Value());
            if (is_light_source(resolve_color(stage.color_source1.Value())) ||
                (c_ops >= 2 && is_light_source(resolve_color(stage.color_source2.Value()))) ||
                (c_ops >= 3 && is_light_source(resolve_color(stage.color_source3.Value())))) {
                return true;
            }

            const u32 a_ops = operand_count(stage.alpha_op.Value());
            if (is_light_source(resolve_alpha(stage.alpha_source1.Value())) ||
                (a_ops >= 2 && is_light_source(resolve_alpha(stage.alpha_source2.Value()))) ||
                (a_ops >= 3 && is_light_source(resolve_alpha(stage.alpha_source3.Value())))) {
                return true;
            }
        }

        return false;
    }
};

} // namespace Pica
