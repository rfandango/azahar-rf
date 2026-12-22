// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <cmath>
#include <span>
#include "common/common_types.h"

namespace VideoCore {

/**
 * Isolated zero-cost sub-pixel flat-2D triangle culling policy for upscaled rendering.
 *
 * Some 3DS games hide or collapse inactive 2D HUD banners to a sub-pixel strip centered on an
 * integer guest pixel boundary (e.g. Ridge Racer 3D draws a collapsed warning bar spanning
 * x in [129.75, 130.25], y in [28, 372]). At native 1x resolution, pixel centers lie at
 * half-integers (129.5, 130.5), so zero 1x pixel centers fall inside [129.75, 130.25] and real
 * hardware produces zero fragments. Above 1x, host pixel centers subdivide the gap and rasterize
 * a visible stray line.
 *
 * For orthographic flat 2D triangle lists (unlit, no depth test, constant positive w), any
 * triangle whose guest-pixel X or Y bounding interval strictly misses every 1x half-integer pixel
 * center (with margin) can never cover any pixel on real hardware and is culled above 1x.
 *
 * Pure C++ with no Vulkan, OpenGL, RasterizerCache, or PicaCore dependencies for headless testing.
 */
class SubpixelCullPolicy {
public:
    struct Thresholds {
        /// Max triangles per flat 2D draw inspected for sub-pixel culling (fits in a 64-bit mask;
        /// 64 triangles = 32 quads = 192 vertices, covering typical 2D HUD batches).
        static constexpr u32 MAX_TRIANGLES = 64;
        /// Max vertices per inspected flat 2D draw (3 vertices per triangle in list topology).
        static constexpr u32 MAX_VERTICES = MAX_TRIANGLES * 3;
        /// Relative tolerance on clip-space w across vertices to confirm an orthographic 2D draw
        /// (excludes perspective-projected 3D geometry where sub-pixel detail should upscale).
        static constexpr f32 ORTHO_W_TOLERANCE = 1e-5f;
        /// Safety margin in guest pixels around 1x half-integer pixel centers so triangles
        /// touching or nearly touching a native pixel center are always preserved.
        static constexpr f32 PIXEL_CENTER_MARGIN = 1.f / 256.f;
    };

    struct Decision {
        bool any_culled{};
        bool all_culled{};
        u64 culled_triangle_mask{};
        u32 kept_vertex_count{};
    };

    /// Returns true if the closed interval `[min_coord, max_coord]` (expanded by
    /// `PIXEL_CENTER_MARGIN`) contains no 1x pixel center `k + 0.5` for any integer `k`.
    [[nodiscard]] static bool AxisMissesNativePixelCenters(f32 min_coord, f32 max_coord) noexcept {
        if (!std::isfinite(min_coord) || !std::isfinite(max_coord) || max_coord < min_coord) {
            return false;
        }
        const f32 lo = min_coord - Thresholds::PIXEL_CENTER_MARGIN;
        const f32 hi = max_coord + Thresholds::PIXEL_CENTER_MARGIN;
        const f32 first_center = std::ceil(lo - 0.5f) + 0.5f;
        return first_center > hi;
    }

    /// Evaluates a flat 2D triangle list given per-vertex guest framebuffer coordinates `(px, py)`
    /// and clip-space `w`. Returns which triangles strictly miss all 1x pixel centers.
    [[nodiscard]] static Decision EvaluateTriangleList(std::span<const f32> px,
                                                       std::span<const f32> py,
                                                       std::span<const f32> w) noexcept {
        const std::size_t count = px.size();
        if (count < 3 || count > Thresholds::MAX_VERTICES || (count % 3) != 0 ||
            py.size() != count || w.size() != count) {
            return {};
        }

        const f32 first_w = w[0];
        if (!std::isfinite(first_w) || !(first_w > 0.f)) {
            return {};
        }
        const f32 w_tol = Thresholds::ORTHO_W_TOLERANCE * first_w;
        for (std::size_t i = 1; i < count; ++i) {
            if (!std::isfinite(w[i]) || std::abs(w[i] - first_w) > w_tol) {
                return {};
            }
        }

        const u32 num_triangles = static_cast<u32>(count / 3);
        u64 culled_mask = 0;
        u32 kept_triangles = 0;
        for (u32 tri = 0; tri < num_triangles; ++tri) {
            const std::size_t base = std::size_t{tri} * 3;
            const f32 x0 = px[base], x1 = px[base + 1], x2 = px[base + 2];
            const f32 y0 = py[base], y1 = py[base + 1], y2 = py[base + 2];
            if (!std::isfinite(x0) || !std::isfinite(x1) || !std::isfinite(x2) ||
                !std::isfinite(y0) || !std::isfinite(y1) || !std::isfinite(y2)) {
                return {};
            }
            const f32 min_x = std::min({x0, x1, x2});
            const f32 max_x = std::max({x0, x1, x2});
            const f32 min_y = std::min({y0, y1, y2});
            const f32 max_y = std::max({y0, y1, y2});
            if (AxisMissesNativePixelCenters(min_x, max_x) ||
                AxisMissesNativePixelCenters(min_y, max_y)) {
                culled_mask |= u64{1} << tri;
            } else {
                kept_triangles++;
            }
        }

        if (culled_mask == 0) {
            return {};
        }
        return Decision{
            .any_culled = true,
            .all_culled = kept_triangles == 0,
            .culled_triangle_mask = culled_mask,
            .kept_vertex_count = kept_triangles * 3,
        };
    }

    void Reset() noexcept {}
};

} // namespace VideoCore
