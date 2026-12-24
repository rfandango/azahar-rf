// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <optional>
#include "common/hash.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/shader/generator/profile.h"

#define LAYOUT_HASH static_cast<u64>(sizeof(T)), static_cast<u64>(alignof(T))
#define FIELD_HASH(x) static_cast<u64>(offsetof(T, x)), static_cast<u64>(sizeof(x))

namespace Pica::Shader {

/**
 * WARNING!
 *
 * The following structs are saved to the disk as cache entries!
 * Any modification to their members will invalidate the cache, breaking their
 * transferable properties.
 *
 * Only modify the entries if such modifications are justified.
 * If the struct is modified in a way that results in the exact same layout
 * (for example, replacing an u8 with another u8 in the same place), then bump
 * the struct's STRUCT_VERSION value.
 */

struct BlendConfig {
    Pica::FramebufferRegs::BlendEquation eq;
    Pica::FramebufferRegs::BlendFactor src_factor;
    Pica::FramebufferRegs::BlendFactor dst_factor;

    static consteval u64 StructHash() {
        constexpr u64 STRUCT_VERSION = 0;

        using T = BlendConfig;
        return Common::HashCombine(STRUCT_VERSION,

                                   // layout
                                   LAYOUT_HASH,

                                   // fields
                                   FIELD_HASH(eq), FIELD_HASH(src_factor), FIELD_HASH(dst_factor));
    }

    void SetMinMaxEmulationDisabled() {
        // If we don't need min/max emulation, set the blend equation
        // to "-1" as a clear marker that this config is disabled.
        eq = static_cast<Pica::FramebufferRegs::BlendEquation>(UINT32_MAX);
    }

    bool RequiresMinMaxEmulation() const {
        return eq == Pica::FramebufferRegs::BlendEquation::Min ||
               eq == Pica::FramebufferRegs::BlendEquation::Max;
    }

    bool UsesNoOpFactors() const {
        return src_factor == Pica::FramebufferRegs::BlendFactor::One &&
               dst_factor == Pica::FramebufferRegs::BlendFactor::One;
    }
};
static_assert(std::has_unique_object_representations_v<BlendConfig>);

/// Viewport depth bounds that reproduce the PICA depth mapping of a Z-buffered draw.
struct ViewportDepthRange {
    float min_depth;
    float max_depth;
};

/// PICA maps depth as z/w * scale + offset. With Z-buffering that is linear in the rasterized
/// depth, so the viewport transform can do it whenever both ends land in [0, 1]. Fragment
/// shaders then leave depth alone, which keeps early depth testing. W-buffering and other ranges
/// return nullopt and keep the per-fragment depth write.
std::optional<ViewportDepthRange> GetViewportDepthRange(const Pica::RasterizerRegs& regs);

struct FramebufferConfig {
    explicit FramebufferConfig(const Pica::RegsInternal& regs);

    union {
        u32 raw{};
        BitField<0, 3, Pica::FramebufferRegs::CompareFunc> alpha_test_func;
        BitField<3, 2, Pica::RasterizerRegs::ScissorMode> scissor_test_mode;
        BitField<5, 1, Pica::RasterizerRegs::DepthBuffering> depthmap_enable;
        BitField<6, 4, Pica::FramebufferRegs::LogicOp> logic_op;
        BitField<10, 1, u32> shadow_rendering;
        BitField<11, 1, u32> alphablend_enable;
        /// The renderer maps depth through the viewport (see GetViewportDepthRange), so the
        /// shader must not write depth itself. Set by renderers that support it.
        BitField<12, 1, u32> depth_from_viewport;
        /// Nothing reads the colour the shader would compute: no colour is written and the
        /// alpha test passes whatever it is. The shader then only places the fragment
        /// (scissor) and gives it its depth. See FSConfig::KeepDepthOnly.
        BitField<13, 1, u32> color_unused;
    };
    BlendConfig requested_rgb_blend{};
    BlendConfig requested_alpha_blend{};

    Pica::FramebufferRegs::LogicOp requested_logic_op{};

    void ApplyProfile(const Profile& profile);

    static consteval u64 StructHash() {
        constexpr u64 STRUCT_VERSION = 0;

        using T = FramebufferConfig;
        return Common::HashCombine(
            STRUCT_VERSION,

            // layout
            LAYOUT_HASH,

            // fields
            FIELD_HASH(alpha_test_func), FIELD_HASH(scissor_test_mode), FIELD_HASH(depthmap_enable),
            FIELD_HASH(logic_op), FIELD_HASH(shadow_rendering), FIELD_HASH(alphablend_enable),
            FIELD_HASH(depth_from_viewport), FIELD_HASH(color_unused),
            FIELD_HASH(requested_rgb_blend), FIELD_HASH(requested_alpha_blend),
            FIELD_HASH(requested_logic_op),

            // nested layout
            BlendConfig::StructHash());
    }
};
static_assert(std::has_unique_object_representations_v<FramebufferConfig>);

struct TevStageConfigRaw {
    u32 sources_raw;
    u32 modifiers_raw;
    u32 ops_raw;
    u32 scales_raw;
    operator Pica::TexturingRegs::TevStageConfig() const noexcept {
        return {
            .sources_raw = sources_raw,
            .modifiers_raw = modifiers_raw,
            .ops_raw = ops_raw,
            .const_color = 0,
            .scales_raw = scales_raw,
        };
    }

    static consteval u64 StructHash() {
        constexpr u64 STRUCT_VERSION = 0;

        using T = TevStageConfigRaw;
        return Common::HashCombine(STRUCT_VERSION,

                                   // layout
                                   LAYOUT_HASH,

                                   // fields
                                   FIELD_HASH(sources_raw), FIELD_HASH(modifiers_raw),
                                   FIELD_HASH(ops_raw), FIELD_HASH(scales_raw));
    }
};
static_assert(std::has_unique_object_representations_v<TevStageConfigRaw>);

union TextureBorder {
    u32 raw{};
    BitField<0, 1, u32> enable_s;
    BitField<1, 1, u32> enable_t;

    static consteval u64 StructHash() {
        constexpr u64 STRUCT_VERSION = 0;

        using T = TextureBorder;
        return Common::HashCombine(STRUCT_VERSION,

                                   // layout
                                   LAYOUT_HASH,

                                   // fields
                                   FIELD_HASH(enable_s), FIELD_HASH(enable_t),

                                   // nested layout
                                   BlendConfig::StructHash());
    }
};
static_assert(std::has_unique_object_representations_v<TextureBorder>);

struct TextureConfig {
    explicit TextureConfig(const Pica::TexturingRegs& regs);

    union {
        u32 raw{};
        BitField<0, 3, Pica::TexturingRegs::TextureConfig::TextureType> texture0_type;
        BitField<3, 1, u32> texture2_use_coord1;
        BitField<4, 8, u32> combiner_buffer_input;
        BitField<12, 3, Pica::TexturingRegs::FogMode> fog_mode;
        BitField<15, 1, u32> fog_flip;
        BitField<16, 1, u32> shadow_texture_orthographic;
        /// A bit for each texture unit whose texture has one level only. Such a texture is
        /// sampled at that level, with no level of detail to work out for every fragment.
        BitField<17, 3, u32> single_level;
        /// The GPU picks the level of detail of the other textures itself. Set when rendering
        /// above the console's resolution: derivatives are then taken per host pixel, which
        /// already puts the level log2(scale) below the console's, so that reproducing the
        /// console's formula for it by hand buys nothing, and that takes a round of derivative
        /// operations on the GPU's texture unit for every sample.
        BitField<20, 1, u32> hardware_lod;
        /// A bit for each texture unit whose texture has its rows from the top: an ETC1 texture
        /// the Vulkan renderer keeps in its blocks (VideoCore::SurfaceBase::keeps_etc_blocks).
        /// Set by the renderer from the surface it binds, not from the registers; the shader
        /// turns t over for those units only.
        BitField<21, 3, u32> rows_from_top;
        /// A bit for each texture unit whose texture is the colour buffer the draw goes into,
        /// taken at the very pixel each fragment is written to (a filter over the picture done
        /// in place). Set by the Vulkan renderer for draws it has told so of
        /// (VideoCore::RasterizerInterface::NoteDrawReadsOwnPixel): the shader reads the pixel
        /// from the framebuffer for those units and samples no texture.
        BitField<24, 3, u32> own_pixel;
        /// A bit for each texture unit whose texture is sampled at its texels' centres where the
        /// draw is flat: gl_FragCoord.w the same over the triangle, as for an orthographic
        /// projection (UI, HUD, text), and the texture drawn about at its own size. Set by the
        /// Vulkan renderer with Texture Sampling "Nearest Neighbor (UI Only)", for textures
        /// from the game's data at native scale: not for render targets or copies of them
        /// (bloom, blur and other full-screen effects stay smooth).
        /// Not in StructHash: it was 0 in every stored shader, so they stay valid.
        BitField<29, 3, u32> nearest_for_ui;
        /// With nearest_for_ui: the draw is tested against the depth of the scene, so it counts
        /// as UI only where gl_FragCoord.w is 1 (orthographic, as an icon over the scene). An
        /// effect in the world drawn flat towards the camera (Super Mario 3D Land's fireballs)
        /// has a w of its own.
        BitField<27, 1, u32> nearest_for_ui_depth_tested;
    };
    std::array<TextureBorder, 3> texture_border_color{};
    std::array<TevStageConfigRaw, 6> tev_stages{};

    struct TextureWrap {
        Pica::TexturingRegs::TextureConfig::WrapMode s;
        Pica::TexturingRegs::TextureConfig::WrapMode t;

        static consteval u64 StructHash() {
            constexpr u64 STRUCT_VERSION = 0;

            using T = TextureWrap;
            return Common::HashCombine(STRUCT_VERSION,

                                       // layout
                                       LAYOUT_HASH,

                                       // fields
                                       FIELD_HASH(s), FIELD_HASH(t));
        }
    };
    std::array<TextureWrap, 3> requested_wrap{};

    void ApplyProfile(const Profile& profile);

    static consteval u64 StructHash() {
        constexpr u64 STRUCT_VERSION = 0;

        using T = TextureConfig;
        return Common::HashCombine(
            STRUCT_VERSION,

            // layout
            LAYOUT_HASH,

            // fields
            FIELD_HASH(texture0_type), FIELD_HASH(texture2_use_coord1),
            FIELD_HASH(combiner_buffer_input), FIELD_HASH(fog_mode), FIELD_HASH(fog_flip),
            FIELD_HASH(shadow_texture_orthographic), FIELD_HASH(single_level),
            FIELD_HASH(hardware_lod), FIELD_HASH(rows_from_top), FIELD_HASH(own_pixel),
            FIELD_HASH(texture_border_color), FIELD_HASH(tev_stages), FIELD_HASH(requested_wrap),

            // nested layout
            TextureBorder::StructHash(), TevStageConfigRaw::StructHash(),
            TextureWrap::StructHash());
    }
};
static_assert(std::has_unique_object_representations_v<TextureConfig>);

union Light {
    u16 raw;
    BitField<0, 3, u16> num;
    BitField<3, 1, u16> directional;
    BitField<4, 1, u16> two_sided_diffuse;
    BitField<5, 1, u16> dist_atten_enable;
    BitField<6, 1, u16> spot_atten_enable;
    BitField<7, 1, u16> geometric_factor_0;
    BitField<8, 1, u16> geometric_factor_1;
    BitField<9, 1, u16> shadow_enable;
    // Which of the light's colours are zero. A term that is multiplied by such a colour is
    // left out of the shader, with the table lookups that only feed it: games give every
    // material the lights of the scene and leave the terms it does not have black (the
    // registers hold material times light), and a lookup is the costly part of a light.
    BitField<10, 1, u16> specular_0_zero;
    BitField<11, 1, u16> specular_1_zero;
    BitField<12, 1, u16> diffuse_zero;
    BitField<13, 1, u16> ambient_zero;
    // The light's spot table holds 1 in every entry with no slope: its attenuation is the
    // table's scale, no lookup (LightConfig::FoldFlatTables)
    BitField<14, 1, u16> spot_one;

    static consteval u64 StructHash() {
        constexpr u64 STRUCT_VERSION = 5;

        using T = Light;
        return Common::HashCombine(STRUCT_VERSION,

                                   // layout
                                   LAYOUT_HASH,

                                   // fields
                                   FIELD_HASH(num), FIELD_HASH(directional),
                                   FIELD_HASH(two_sided_diffuse), FIELD_HASH(dist_atten_enable),
                                   FIELD_HASH(spot_atten_enable), FIELD_HASH(geometric_factor_0),
                                   FIELD_HASH(geometric_factor_1), FIELD_HASH(shadow_enable),
                                   FIELD_HASH(specular_0_zero), FIELD_HASH(specular_1_zero),
                                   FIELD_HASH(diffuse_zero), FIELD_HASH(ambient_zero),
                                   FIELD_HASH(spot_one));
    }
};
static_assert(std::has_unique_object_representations_v<Light>);

struct LutConfig {
    /// A table whose entries all hold one value with no slope gives that value for any input:
    /// 0 or 1 are put in the shader in place of the lookup
    static constexpr u32 FlatNone = 0;
    static constexpr u32 FlatZero = 1;
    static constexpr u32 FlatOne = 2;

    union {
        u32 raw;
        BitField<0, 1, u32> enable;
        BitField<1, 1, u32> abs_input;
        BitField<2, 3, Pica::LightingRegs::LightingLutInput> type;
        BitField<5, 2, u32> flat;
    };

    // Needed for std::has_unique_object_representations_v
    u32 scale_bits;
    inline f32 GetScale() const noexcept {
        return std::bit_cast<f32>(scale_bits);
    }
    inline void SetScale(f32 value) noexcept {
        scale_bits = std::bit_cast<u32>(value);
    }

    static consteval u64 StructHash() {
        constexpr u64 STRUCT_VERSION = 1;

        using T = LutConfig;
        return Common::HashCombine(STRUCT_VERSION,

                                   // layout
                                   LAYOUT_HASH,

                                   // fields
                                   FIELD_HASH(enable), FIELD_HASH(abs_input), FIELD_HASH(type),
                                   FIELD_HASH(flat), FIELD_HASH(scale_bits));
    }
};
static_assert(std::has_unique_object_representations_v<LutConfig>);

struct LightConfig {
    explicit LightConfig(const Pica::LightingRegs& regs);

    /// Puts in what the tables that hold one value in every entry, with no slope, give: `zero`
    /// and `one` have a bit for each of the 24 tables (Pica::LightingRegs::LightingSampler)
    /// that holds 0 or 1 so. A zero in a light's attenuation makes the light add nothing, in a
    /// distribution table its specular term; a one leaves the factor at the table's scale.
    /// Either way the lookup is gone, with the vectors and dot products only it needed.
    void FoldFlatTables(u32 zero, u32 one);

    union {
        u32 raw{};
        BitField<0, 1, u32> enable;
        BitField<1, 4, u32> src_num;
        BitField<5, 2, Pica::LightingRegs::LightingBumpMode> bump_mode;
        BitField<7, 2, u32> bump_selector;
        BitField<9, 1, u32> bump_renorm;
        BitField<10, 1, u32> clamp_highlights;
        BitField<11, 4, Pica::LightingRegs::LightingConfig> config;
        BitField<15, 1, u32> enable_primary_alpha;
        BitField<16, 1, u32> enable_secondary_alpha;
        BitField<17, 1, u32> enable_shadow;
        BitField<18, 1, u32> shadow_primary;
        BitField<19, 1, u32> shadow_secondary;
        BitField<20, 1, u32> shadow_invert;
        BitField<21, 1, u32> shadow_alpha;
        BitField<22, 2, u32> shadow_selector;
    };
    LutConfig lut_d0{};
    LutConfig lut_d1{};
    LutConfig lut_sp{};
    LutConfig lut_fr{};
    LutConfig lut_rr{};
    LutConfig lut_rg{};
    LutConfig lut_rb{};
    std::array<Light, 8> lights{};

    static consteval u64 StructHash() {
        constexpr u64 STRUCT_VERSION = 0;

        using T = LightConfig;
        return Common::HashCombine(
            STRUCT_VERSION,

            // layout
            LAYOUT_HASH,

            // fields
            FIELD_HASH(enable), FIELD_HASH(src_num), FIELD_HASH(bump_mode),
            FIELD_HASH(bump_selector), FIELD_HASH(bump_renorm), FIELD_HASH(clamp_highlights),
            FIELD_HASH(config), FIELD_HASH(enable_primary_alpha),
            FIELD_HASH(enable_secondary_alpha), FIELD_HASH(enable_shadow),
            FIELD_HASH(shadow_primary), FIELD_HASH(shadow_secondary), FIELD_HASH(shadow_invert),
            FIELD_HASH(shadow_alpha), FIELD_HASH(shadow_selector), FIELD_HASH(lut_d0),
            FIELD_HASH(lut_d1), FIELD_HASH(lut_sp), FIELD_HASH(lut_fr), FIELD_HASH(lut_rr),
            FIELD_HASH(lut_rg), FIELD_HASH(lut_rb), FIELD_HASH(lights),

            // nested layout
            LutConfig::StructHash(), Light::StructHash());
    }
};
static_assert(std::has_unique_object_representations_v<LightConfig>);

struct ProcTexConfig {
    explicit ProcTexConfig(const Pica::TexturingRegs& regs);

    union {
        u32 raw{};
        BitField<0, 1, u32> enable;
        BitField<1, 2, u32> coord;
        BitField<3, 3, Pica::TexturingRegs::ProcTexClamp> u_clamp;
        BitField<6, 3, Pica::TexturingRegs::ProcTexClamp> v_clamp;
        BitField<9, 4, Pica::TexturingRegs::ProcTexCombiner> color_combiner;
        BitField<13, 4, Pica::TexturingRegs::ProcTexCombiner> alpha_combiner;
        BitField<17, 3, Pica::TexturingRegs::ProcTexFilter> lut_filter;
        BitField<20, 1, u32> separate_alpha;
        BitField<21, 1, u32> noise_enable;
        BitField<22, 2, Pica::TexturingRegs::ProcTexShift> u_shift;
        BitField<24, 2, Pica::TexturingRegs::ProcTexShift> v_shift;
    };
    s32 lut_width{};
    s32 lut_offset0{};
    s32 lut_offset1{};
    s32 lut_offset2{};
    s32 lut_offset3{};
    u16 lod_min{};
    u16 lod_max{};

    static consteval u64 StructHash() {
        constexpr u64 STRUCT_VERSION = 0;

        using T = ProcTexConfig;
        return Common::HashCombine(
            STRUCT_VERSION,

            // layout
            LAYOUT_HASH,

            // fields
            FIELD_HASH(enable), FIELD_HASH(coord), FIELD_HASH(u_clamp), FIELD_HASH(v_clamp),
            FIELD_HASH(color_combiner), FIELD_HASH(alpha_combiner), FIELD_HASH(lut_filter),
            FIELD_HASH(separate_alpha), FIELD_HASH(noise_enable), FIELD_HASH(u_shift),
            FIELD_HASH(v_shift), FIELD_HASH(lut_width), FIELD_HASH(lut_offset0),
            FIELD_HASH(lut_offset1), FIELD_HASH(lut_offset2), FIELD_HASH(lut_offset3),
            FIELD_HASH(lod_min), FIELD_HASH(lod_max));
    }
};
static_assert(std::has_unique_object_representations_v<ProcTexConfig>);

union UserConfig {
    u32 raw{};
    BitField<0, 1, u32> use_custom_normal;

    // Whether a FSConfig + UserConfig combination can be
    // cached to disk. Right now, this is true if the
    // UserConfig was default constructed
    bool IsCacheable() const {
        return raw == u32{};
    }
};
static_assert(std::has_unique_object_representations_v<UserConfig>);

struct FSConfig {
    explicit FSConfig(const Pica::RegsInternal& regs);

    [[nodiscard]] bool TevStageUpdatesCombinerBufferColor(u32 stage_index) const {
        return (stage_index < 4) && (texture.combiner_buffer_input & (1 << stage_index));
    }

    [[nodiscard]] bool TevStageUpdatesCombinerBufferAlpha(u32 stage_index) const {
        return (stage_index < 4) && ((texture.combiner_buffer_input >> 4) & (1 << stage_index));
    }

    [[nodiscard]] bool UsesSpirvIncompatibleConfig() const {
        const auto texture0_type = texture.texture0_type.Value();
        return texture0_type == Pica::TexturingRegs::TextureConfig::ShadowCube ||
               framebuffer.shadow_rendering.Value() ||
               // Min/max blend emulation is only implemented in the GLSL generator.
               framebuffer.requested_rgb_blend.RequiresMinMaxEmulation() ||
               framebuffer.requested_alpha_blend.RequiresMinMaxEmulation();
    }

    void ApplyProfile(const Profile& profile) {
        framebuffer.ApplyProfile(profile);
        texture.ApplyProfile(profile);
    }

    /// For a draw whose colour nobody reads (FramebufferConfig::color_unused): drops everything
    /// that only shapes the colour, so that all such draws share one small shader for each way
    /// of doing scissor and depth. Games draw stencil masks and depth-only geometry with the
    /// lighting and combiner state of the scene still set, and a GPU that cannot tell the
    /// result is unused runs that whole program for every pixel of the mask.
    void KeepDepthOnly();

    bool operator==(const FSConfig& other) const noexcept {
        return std::memcmp(this, &other, sizeof(FSConfig)) == 0;
    }

    std::size_t Hash() const noexcept {
        return Common::ComputeHash64(this, sizeof(FSConfig));
    }

    FramebufferConfig framebuffer;
    TextureConfig texture;
    LightConfig lighting;
    ProcTexConfig proctex;

    static consteval u64 StructHash() {
        // v4: 4-bit lighting LUT fractional delta quantization (8.4 fixed-point input).
        constexpr u64 STRUCT_VERSION = 4;

        using T = FSConfig;
        return Common::HashCombine(STRUCT_VERSION,

                                   // layout
                                   LAYOUT_HASH,

                                   // fields
                                   FIELD_HASH(framebuffer), FIELD_HASH(texture),
                                   FIELD_HASH(lighting), FIELD_HASH(proctex),

                                   // nested layout
                                   FramebufferConfig::StructHash(), TextureConfig::StructHash(),
                                   LightConfig::StructHash(), ProcTexConfig::StructHash());
    }
};
static_assert(std::has_unique_object_representations_v<FSConfig>);
static_assert(std::is_trivially_copyable_v<FSConfig>);

} // namespace Pica::Shader

namespace std {
template <>
struct hash<Pica::Shader::FSConfig> {
    std::size_t operator()(const Pica::Shader::FSConfig& k) const noexcept {
        return k.Hash();
    }
};
} // namespace std

#undef FIELD_HASH
#undef LAYOUT_HASH
