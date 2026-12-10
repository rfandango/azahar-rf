// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <string_view>
#include "common/common_types.h"
#include "video_core/pica/output_vertex.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/pica_types.h"

namespace Pica {

/// Per-draw clip-space scales applied in the host vertex stage when the top screen is shown
/// wider than the console's native 5:3 (e.g. 16:9 -> factor 15/16).
struct WideScales {
    f32 x{1.f};
    f32 y{1.f};
    f32 flat{1.f};
    bool operator==(const WideScales&) const = default;
};

/// Viewport-box bounds in normalized device coordinates [-1, 1], clamped to the viewport.
struct DrawBox {
    f32 left{};
    f32 right{};
    f32 bottom{};
    f32 top{};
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
        /// Vertex cap for small flat-quad full-screen checks (up to 2 triangles).
        static constexpr u32 MAX_SMALL_DRAW_VERTICES = 6;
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

    /// Applies clip-space scaling to a CPU-shaded vertex (mirrors ApplyWide in host shaders).
    static void WidenVertex(const WideScales& scales, OutputVertex& vertex) noexcept {
        if (scales == WideScales{}) {
            return;
        }
        if (std::abs(vertex.pos.w.ToFloat32() - 1.f) < 0.0001f) {
            vertex.pos.y = f24::FromFloat32(vertex.pos.y.ToFloat32() * scales.flat);
        } else {
            vertex.pos.x = f24::FromFloat32(vertex.pos.x.ToFloat32() * scales.x);
            vertex.pos.y = f24::FromFloat32(vertex.pos.y.ToFloat32() * scales.y);
        }
    }

    /// Decides scales for the draw about to be issued. Templated callbacks avoid virtual/heap cost.
    template <typename TakesGpuPictureFn, typename SmallDrawBoxFn>
    [[nodiscard]] WideScales Decide(const RegsInternal& regs, const ShaderSetup& vs_setup,
                                    TakesGpuPictureFn&& takes_gpu_picture,
                                    SmallDrawBoxFn&& small_draw_box) {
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

        const bool whole_top_screen = half_width == 120.f && half_height == 200.f &&
                                      rasterizer.viewport_corner.x == 0 &&
                                      rasterizer.viewport_corner.y == 0;
        if (keeps_flat_shape && whole_top_screen) {
            out.flat = current_factor;
            if (takes_gpu_picture()) {
                out.flat = 1.f;
                NoteGpuPictureFlat();
            } else if (regs.pipeline.num_vertices <= Thresholds::MAX_SMALL_DRAW_VERTICES) {
                DrawBox box{};
                if (small_draw_box(box) && box.bottom <= -Thresholds::FULL_SCREEN_EDGE &&
                    box.top >= Thresholds::FULL_SCREEN_EDGE) {
                    out.flat = 1.f;
                    NoteFullScreenFlat();
                }
            }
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
