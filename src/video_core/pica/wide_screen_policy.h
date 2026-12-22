// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <string_view>
#include "common/common_types.h"
#include "video_core/pica/output_vertex.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/pica/texture_usage_policy.h"
#include "video_core/pica_types.h"

namespace Pica {

/// Per-draw clip-space scales applied in the host vertex stage when the top screen is shown
/// wider than the console's native 5:3 (e.g. 16:9 -> factor 15/16).
struct WideScales {
    f32 x{1.f};
    f32 y{1.f};
    f32 flat{1.f};
    /// True when flat (w == 1) 2D vertices squeezed by `flat != 1.0` should snap along the
    /// squeezed axis to exact host pixel boundaries so integer guest quad edges cannot land on
    /// Vulkan half-integer pixel centers (`N + 0.5`) and sample out-of-tile transparent texels.
    bool snap_flat{};
    bool operator==(const WideScales&) const = default;
};

/// Viewport-box bounds in normalized device coordinates [-1, 1], clamped to the viewport,
/// plus unclamped extent and clip-W / NDC-Z spread for screen-parallel overlay detection.
struct DrawBox {
    f32 left{};
    f32 right{};
    f32 bottom{};
    f32 top{};
    f32 max_abs_ndc{};
    f32 min_w{};
    f32 max_w{};
    f32 min_z{};
    f32 max_z{};
};

/**
 * Isolated zero-cost policy for 16:9 (arbitrary aspect) top-screen rendering.
 *
 * Detects the game's perspective projection matrix in vertex-shader float uniforms, preserves
 * proportions of flat HUD draws on the top screen while leaving full-screen fades/filters and
 * bottom-screen draws untouched, and supports per-game overrides from
 * `load/mods/<title id>/widescreen.txt`.
 *
 * Hot path: `Decide` checks `draws_wide` inline; when disabled or factor == 1.0 it returns
 * immediately. All diagnostic counters compile out in release builds.
 */
class WideScreenPolicy {
public:
    struct Thresholds {
        /// Relative tolerance when matching a projection matrix's aspect ratio against known ratios.
        static constexpr f32 RATIO_TOLERANCE = 0.006f;
        /// Tolerance for checking row 3 of a perspective matrix equals (0, 0, +/-1, 0).
        static constexpr f32 PROJECTION_Z_TOLERANCE = 1e-3f;
        /// NDC edge threshold above which a small flat quad counts as a full-screen fade/filter.
        static constexpr f32 FULL_SCREEN_EDGE = 0.98f;
        /// Maximum unclamped |NDC| extent for a perspective full-screen overlay quad (allows
        /// stereoscopic parallax overscan while rejecting close-up 3D world geometry).
        static constexpr f32 OVERLAY_MAX_NDC = 1.25f;
        /// Relative clip-W spread tolerance for a quad to count as parallel to the screen plane.
        static constexpr f32 SCREEN_PARALLEL_W_TOLERANCE = 1e-3f;
        /// NDC depth spread tolerance for a quad to count as parallel to the screen plane.
        static constexpr f32 SCREEN_PARALLEL_Z_TOLERANCE = 1e-3f;
        /// Clip-W tolerance around 1.0 identifying a flat (non-perspective) vertex (matches ApplyWide).
        static constexpr f32 FLAT_W_TOLERANCE = 1e-4f;
        /// Vertex cap for small flat-quad full-screen checks (up to 2 triangles).
        static constexpr u32 MAX_SMALL_DRAW_VERTICES = 6;
        /// Vertex cap (32 quads of 6 vertices) for multi-quad full-screen flat overlays such as
        /// Persona Q2's 20-quad (120-vertex) cutscene background blur.
        static constexpr u32 MAX_MULTI_QUAD_VERTICES = 192;
        /// Minimum unclamped NDC width and height (out of 2.0) each quad in a multi-quad flat
        /// overlay must span, distinguishing full-screen offset blurs from batched HUD sprites.
        static constexpr f32 MULTI_QUAD_MIN_SPAN = 1.90f;
        /// Minimum clamped NDC reach on all four sides required per quad so offset full-screen
        /// blur quads remain centered on the viewport (permits up to +/-20% screen-size shifts).
        static constexpr f32 MULTI_QUAD_CENTER_EDGE = 0.80f;
        /// Maximum unclamped |NDC| extent per vertex in a multi-quad flat overlay (permits wide
        /// blur overscan while rejecting oversized 3D geometry).
        static constexpr f32 MULTI_QUAD_MAX_ABS_NDC = 1.35f;
        /// Draws between periodic widescreen classification logs in profile builds.
        static constexpr u32 STATS_LOG_EVERY = 16384;
    };

    void SetFactor(f32 value) noexcept {
        factor.store(value, std::memory_order_relaxed);
    }

    [[nodiscard]] const WideScales& GetScales() const noexcept {
        return scales;
    }

    void SetScales(WideScales next) noexcept {
        scales = next;
    }

    [[nodiscard]] bool DrawsWide() const noexcept {
        return draws_wide;
    }

    [[nodiscard]] bool IsEnabled() const noexcept {
        return enabled;
    }

    [[nodiscard]] bool KeepsFlatShape() const noexcept {
        return keeps_flat_shape;
    }

    [[nodiscard]] const std::array<f32, 4>& Ratios() const noexcept {
        return ratios;
    }

    void Reset() noexcept {
        enabled = true;
        keeps_flat_shape = true;
        axis = -1;
        epoch_seen = 0;
        ratios = {5.f / 3.f, 0.f, 0.f, 0.f};
        scales = {};
        draws_wide = false;
    }

    /// Parses lines of "key = value" from a widescreen.txt override file (pure, unit-testable).
    void ParseConfig(std::string_view text);

    /// Resets per-game overrides, applies built-in game ratios, and reads `widescreen.txt`.
    void LoadPatch(u64 program_id);

    /// Pure heuristic: finds the clip axis (0 or 1) squeezed by a 5:3 (or override) perspective
    /// projection matrix among float uniforms, or -1 if none is present.
    [[nodiscard]] static s8 FindProjectionAxis(const Uniforms& uniforms,
                                               const std::array<f32, 4>& ratios);

    /// Returns the host half-viewport height (`viewport_height * 0.5`) used to snap squeezed
    /// flat-2D Y coordinates to exact host pixel boundaries (`floor(y * half_h + 0.5) / half_h`),
    /// preventing integer guest quad edges from landing on Vulkan half-integer pixel centers
    /// (`N + 0.5`) where the top-left fill rule evaluates exact boundary UVs and nearest filtering
    /// samples adjacent out-of-tile transparent atlas texels (e.g. Fire Emblem: Awakening dialogue
    /// boxes in 16:9). Returns 0 when snapping is inactive or the viewport is not aligned to whole
    /// host pixels.
    [[nodiscard]] static f32 FlatSnapHalfHeight(const WideScales& scales, f32 viewport_y,
                                                f32 viewport_height) noexcept {
        if (!scales.snap_flat || scales.flat == 1.f) {
            return 0.f;
        }
        if (!std::isfinite(viewport_y) || !std::isfinite(viewport_height) ||
            viewport_height <= 0.f) {
            return 0.f;
        }
        const f32 half_height = viewport_height * 0.5f;
        if (viewport_y != std::floor(viewport_y) || half_height != std::floor(half_height)) {
            return 0.f;
        }
        return half_height;
    }

    /// Applies clip-space scaling to a CPU-shaded vertex (mirrors ApplyWide in host shaders).
    static void WidenVertex(const WideScales& scales, OutputVertex& vertex,
                            f32 flat_snap_half_height = 0.f) noexcept {
        if (scales == WideScales{}) {
            return;
        }
        if (std::abs(vertex.pos.w.ToFloat32() - 1.f) < Thresholds::FLAT_W_TOLERANCE) {
            f32 y = vertex.pos.y.ToFloat32() * scales.flat;
            if (flat_snap_half_height > 0.f) {
                y = std::floor(y * flat_snap_half_height + 0.5f) / flat_snap_half_height;
            }
            vertex.pos.y = f24::FromFloat32(y);
        } else {
            vertex.pos.x = f24::FromFloat32(vertex.pos.x.ToFloat32() * scales.x);
            vertex.pos.y = f24::FromFloat32(vertex.pos.y.ToFloat32() * scales.y);
        }
    }

    /// Pure heuristic: returns true when a small draw on the whole top screen is an unlit,
    /// non-depth-writing (depth test or depth write disabled), screen-parallel full-screen overlay
    /// quad drawn through a perspective shader (e.g. atmospheric tint or NW4C layout fade placed at
    /// constant eye-space depth).
    [[nodiscard]] static bool IsFullScreenPerspectiveOverlay(const RegsInternal& regs,
                                                             const DrawBox& box) noexcept {
        const auto& om = regs.framebuffer.output_merger;
        if (!regs.lighting.disable || (om.depth_test_enable && om.depth_write_enable)) {
            return false;
        }
        if (box.left > -Thresholds::FULL_SCREEN_EDGE || box.right < Thresholds::FULL_SCREEN_EDGE ||
            box.bottom > -Thresholds::FULL_SCREEN_EDGE || box.top < Thresholds::FULL_SCREEN_EDGE) {
            return false;
        }
        if (!(box.min_w > 0.f) || box.max_w < box.min_w) {
            return false;
        }
        if (box.max_abs_ndc > Thresholds::OVERLAY_MAX_NDC) {
            return false;
        }
        const f32 w_spread = box.max_w - box.min_w;
        const f32 z_spread = box.max_z - box.min_z;
        return w_spread <= Thresholds::SCREEN_PARALLEL_W_TOLERANCE * box.max_w &&
               z_spread <= Thresholds::SCREEN_PARALLEL_Z_TOLERANCE;
    }

    /// Pure heuristic: returns true when a small flat quad on the whole top screen is an
    /// untextured, unlit, unconditional color+depth clear quad flush against a viewport corner
    /// (e.g. clearing a corner scratchpad before rendering bloom/post-process tiles copied out
    /// at fixed VRAM offsets).
    [[nodiscard]] static bool IsCornerScratchClearQuad(const RegsInternal& regs,
                                                       const DrawBox& box) noexcept {
        if (!regs.lighting.disable) {
            return false;
        }
        const auto& om = regs.framebuffer.output_merger;
        if (om.depth_test_enable || !om.depth_write_enable || om.alpha_test.enable ||
            om.stencil_test.enable) {
            return false;
        }
        if (!om.red_enable || !om.green_enable || !om.blue_enable) {
            return false;
        }
        if (om.alphablend_enable) {
            const auto& blend = om.alpha_blending;
            if (blend.blend_equation_rgb != FramebufferRegs::BlendEquation::Add ||
                blend.factor_source_rgb != FramebufferRegs::BlendFactor::One ||
                blend.factor_dest_rgb != FramebufferRegs::BlendFactor::Zero) {
                return false;
            }
        } else if (om.logic_op != FramebufferRegs::LogicOp::Copy) {
            return false;
        }
        const auto& tc = regs.texturing.main_config;
        if (tc.texture0_enable || tc.texture1_enable || tc.texture2_enable) {
            return false;
        }
        if (box.min_w > 0.f && (std::abs(box.min_w - 1.f) > Thresholds::FLAT_W_TOLERANCE ||
                                std::abs(box.max_w - 1.f) > Thresholds::FLAT_W_TOLERANCE)) {
            return false;
        }
        const bool touches_x_edge = box.left <= -Thresholds::FULL_SCREEN_EDGE ||
                                    box.right >= Thresholds::FULL_SCREEN_EDGE;
        const bool touches_y_edge = box.bottom <= -Thresholds::FULL_SCREEN_EDGE ||
                                    box.top >= Thresholds::FULL_SCREEN_EDGE;
        return touches_x_edge && touches_y_edge;
    }

    /// Pure heuristic: returns true when a draw with a detected perspective projection matrix is
    /// unambiguously a 3D lit mesh rather than a flat 2D HUD/filter/clear quad that merely left a
    /// stale projection matrix in the uniform bank. Keeping `flat == y` on such draws eliminates
    /// the `|w - 1.0| < FLAT_W_TOLERANCE` cliff in ApplyWide/WidenVertex so animated 3D meshes
    /// whose clip-space `w` crosses 1.0 (e.g. Mario Golf's 480x400 Toad or shadow-sampling 3D
    /// geometry) never spike individual vertices horizontally.
    [[nodiscard]] static bool IsLitPerspectiveMesh(const RegsInternal& regs) noexcept {
        if (!TextureUsagePolicy::UsesFragmentLighting(regs)) {
            return false;
        }
        const auto& om = regs.framebuffer.output_merger;
        return om.depth_test_enable || om.depth_write_enable;
    }

    /// Pure helper: returns true when `box` represents flat (w == 1) vertices (or has unpopulated
    /// `min_w == 0` in synthetic tests).
    [[nodiscard]] static bool IsFlatBox(const DrawBox& box) noexcept {
        return box.min_w == 0.f ||
               (std::abs(box.min_w - 1.f) < Thresholds::FLAT_W_TOLERANCE &&
                std::abs(box.max_w - 1.f) < Thresholds::FLAT_W_TOLERANCE);
    }

    /// Pure structural pre-filter: returns true when a draw may be a multi-quad full-screen flat
    /// overlay (e.g. a 2D bokeh/blur pass composed of 2..32 offset full-screen quads) worth
    /// verifying quad-by-quad. Rejects depth-writing 3D meshes and non-quad draws in O(1).
    [[nodiscard]] static bool MayBeMultiQuadFullScreenFlat(const RegsInternal& regs) noexcept {
        using Topology = PipelineRegs::TriangleTopology;
        const auto& pipeline = regs.pipeline;
        const u32 count = pipeline.num_vertices;
        if (pipeline.use_gs != PipelineRegs::UseGS::No ||
            (pipeline.triangle_topology != Topology::List &&
             pipeline.triangle_topology != Topology::Shader)) {
            return false;
        }
        if (count <= Thresholds::MAX_SMALL_DRAW_VERTICES ||
            count > Thresholds::MAX_MULTI_QUAD_VERTICES || (count % 6u) != 0u) {
            return false;
        }
        return !regs.framebuffer.output_merger.depth_write_enable;
    }

    /// Incremental per-quad validator for multi-quad full-screen flat overlays. Callers shade 6
    /// vertices per quad and abort on the first failing quad (rejecting batched HUD sprites after
    /// only 6 vertices).
    class MultiQuadFlatClassifier {
    public:
        void BeginQuad() noexcept {
            q_min_x = std::numeric_limits<f32>::max();
            q_max_x = std::numeric_limits<f32>::lowest();
            q_min_y = std::numeric_limits<f32>::max();
            q_max_y = std::numeric_limits<f32>::lowest();
            q_left = 1.f;
            q_right = -1.f;
            q_bottom = 1.f;
            q_top = -1.f;
            q_valid = true;
            q_verts = 0;
        }

        void AddVertex(f32 clip_x, f32 clip_y, f32 clip_z, f32 clip_w) noexcept {
            ++q_verts;
            if (!q_valid) {
                return;
            }
            if (!std::isfinite(clip_w) ||
                std::abs(clip_w - 1.f) >= Thresholds::FLAT_W_TOLERANCE) {
                q_valid = false;
                return;
            }
            const f32 x = clip_x / clip_w;
            const f32 y = clip_y / clip_w;
            const f32 z = clip_z / clip_w;
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
                std::abs(x) > Thresholds::MULTI_QUAD_MAX_ABS_NDC ||
                std::abs(y) > Thresholds::MULTI_QUAD_MAX_ABS_NDC) {
                q_valid = false;
                return;
            }
            q_min_x = std::min(q_min_x, x);
            q_max_x = std::max(q_max_x, x);
            q_min_y = std::min(q_min_y, y);
            q_max_y = std::max(q_max_y, y);
            const f32 cx = std::clamp(x, -1.f, 1.f);
            const f32 cy = std::clamp(y, -1.f, 1.f);
            q_left = std::min(q_left, cx);
            q_right = std::max(q_right, cx);
            q_bottom = std::min(q_bottom, cy);
            q_top = std::max(q_top, cy);
        }

        [[nodiscard]] bool FinishQuad() noexcept {
            if (!q_valid || q_verts != 6u) {
                return false;
            }
            // Off-viewport edge-feathering skirt quads (zero visible area inside [-1, 1], e.g.
            // Persona Q2's 10-pixel alpha=0 framing strips around each full-screen blur quad) are
            // accepted without contributing to viewport coverage.
            if (q_max_x <= -1.f || q_min_x >= 1.f || q_max_y <= -1.f || q_min_y >= 1.f) {
                return true;
            }
            if ((q_max_x - q_min_x) < Thresholds::MULTI_QUAD_MIN_SPAN ||
                (q_max_y - q_min_y) < Thresholds::MULTI_QUAD_MIN_SPAN) {
                return false;
            }
            if (q_left > -Thresholds::MULTI_QUAD_CENTER_EDGE ||
                q_right < Thresholds::MULTI_QUAD_CENTER_EDGE ||
                q_bottom > -Thresholds::MULTI_QUAD_CENTER_EDGE ||
                q_top < Thresholds::MULTI_QUAD_CENTER_EDGE) {
                return false;
            }
            u_left = std::min(u_left, q_left);
            u_right = std::max(u_right, q_right);
            u_bottom = std::min(u_bottom, q_bottom);
            u_top = std::max(u_top, q_top);
            ++quads;
            return true;
        }

        [[nodiscard]] bool CoversViewport() const noexcept {
            return quads >= 2u && u_left <= -Thresholds::FULL_SCREEN_EDGE &&
                   u_right >= Thresholds::FULL_SCREEN_EDGE &&
                   u_bottom <= -Thresholds::FULL_SCREEN_EDGE &&
                   u_top >= Thresholds::FULL_SCREEN_EDGE;
        }

    private:
        f32 q_min_x{};
        f32 q_max_x{};
        f32 q_min_y{};
        f32 q_max_y{};
        f32 q_left{1.f};
        f32 q_right{-1.f};
        f32 q_bottom{1.f};
        f32 q_top{-1.f};
        bool q_valid{false};
        u32 q_verts{};

        f32 u_left{1.f};
        f32 u_right{-1.f};
        f32 u_bottom{1.f};
        f32 u_top{-1.f};
        u32 quads{};
    };

    struct DefaultNoMultiQuad {
        constexpr bool operator()() const noexcept {
            return false;
        }
    };

    /// Decides scales for the draw about to be issued. Templated callbacks avoid virtual/heap cost.
    template <typename TakesGpuPictureFn, typename SmallDrawBoxFn,
              typename MultiQuadFlatFn = DefaultNoMultiQuad>
    [[nodiscard]] WideScales Decide(const RegsInternal& regs, const ShaderSetup& vs_setup,
                                    TakesGpuPictureFn&& takes_gpu_picture,
                                    SmallDrawBoxFn&& small_draw_box,
                                    MultiQuadFlatFn&& is_multi_quad_full_screen_flat = {}) {
        WideScales out;
        const f32 current_factor = factor.load(std::memory_order_relaxed);
        draws_wide = current_factor != 1.f && enabled;
        if (!draws_wide) {
            return out;
        }

        // Bottom screen (240x320 either orientation) always keeps its native shape.
        const auto& rasterizer = regs.rasterizer;
        const f32 half_width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32();
        const f32 half_height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32();
        if ((half_width == 120.f && half_height == 160.f) ||
            (half_width == 160.f && half_height == 120.f)) {
            NoteBottomScreen();
            return out;
        }

        if (epoch_seen != vs_setup.uniforms_epoch) {
            epoch_seen = vs_setup.uniforms_epoch;
            axis = FindProjectionAxis(vs_setup.uniforms, ratios);
        }
        if (axis == 0) {
            out.x = current_factor;
        } else if (axis == 1) {
            out.y = current_factor;
        }

        bool full_screen_flat_verified = false;
        const bool whole_top_screen = half_width == 120.f && half_height == 200.f &&
                                      rasterizer.viewport_corner.x == 0 &&
                                      rasterizer.viewport_corner.y == 0;
        if (whole_top_screen) {
            const bool gpu_picture = keeps_flat_shape && takes_gpu_picture();
            if (keeps_flat_shape) {
                out.flat = gpu_picture ? 1.f : current_factor;
                if (gpu_picture) {
                    NoteGpuPictureFlat();
                }
            }
            const auto& om = regs.framebuffer.output_merger;
            const bool need_flat_check = keeps_flat_shape && !gpu_picture;
            const bool need_perspective_check =
                axis >= 0 && regs.lighting.disable &&
                !(om.depth_test_enable && om.depth_write_enable);
            if ((need_flat_check || need_perspective_check) &&
                regs.pipeline.num_vertices <= Thresholds::MAX_SMALL_DRAW_VERTICES) {
                DrawBox box{};
                if (small_draw_box(box)) {
                    bool full_screen_flat = false;
                    if (need_flat_check &&
                        ((box.bottom <= -Thresholds::FULL_SCREEN_EDGE &&
                          box.top >= Thresholds::FULL_SCREEN_EDGE) ||
                         IsCornerScratchClearQuad(regs, box))) {
                        out.flat = 1.f;
                        full_screen_flat = true;
                        full_screen_flat_verified = IsFlatBox(box);
                        NoteFullScreenFlat();
                    }
                    if (need_perspective_check && IsFullScreenPerspectiveOverlay(regs, box)) {
                        out.x = 1.f;
                        out.y = 1.f;
                        if (!full_screen_flat) {
                            NoteFullScreenFlat();
                        }
                    }
                }
            } else if (need_flat_check && MayBeMultiQuadFullScreenFlat(regs) &&
                       is_multi_quad_full_screen_flat()) {
                out.flat = 1.f;
                full_screen_flat_verified = true;
                NoteFullScreenFlat();
            }
        }
        const bool lit_3d_mesh = IsLitPerspectiveMesh(regs);
        if (out.x == 1.f && out.y != 1.f && out.flat != out.y && !full_screen_flat_verified &&
            lit_3d_mesh) {
            out.flat = out.y;
        }
        if (whole_top_screen && out.flat != 1.f && !lit_3d_mesh) {
            out.snap_flat = true;
        }
        NoteDecision(current_factor, out);
        return out;
    }

private:
#ifdef CITRA_ENABLE_TRACE_MARKERS
    struct Stats {
        std::array<u32, 6> counts{};
    };
    void NoteBottomScreen() noexcept {
        stats.counts[4]++;
    }
    void NoteGpuPictureFlat() noexcept {
        stats.counts[5]++;
    }
    void NoteFullScreenFlat() noexcept {
        stats.counts[3]++;
    }
    void NoteDecision(f32 current_factor, const WideScales& out);
#else
    struct Stats {};
    void NoteBottomScreen() noexcept {}
    void NoteGpuPictureFlat() noexcept {}
    void NoteFullScreenFlat() noexcept {}
    void NoteDecision(f32, const WideScales&) noexcept {}
#endif

    std::atomic<f32> factor{1.f};
    bool draws_wide{};
    WideScales scales{};
    s8 axis{-1};
    u32 epoch_seen{};
    bool enabled{true};
    bool keeps_flat_shape{true};
    std::array<f32, 4> ratios{5.f / 3.f, 0.f, 0.f, 0.f};
    [[no_unique_address]] Stats stats{};
};

} // namespace Pica
