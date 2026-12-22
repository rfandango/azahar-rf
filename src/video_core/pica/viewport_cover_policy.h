// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include "common/common_types.h"
#include "common/vector_math.h"

namespace Pica {

/**
 * Pure-C++ bounded boundary-coverage evaluator for large opaque backdrop meshes (e.g. 3D sky
 * domes with 37..1024 vertices).
 *
 * Pairwise with interior pixel-center coverage (`LargeMeshCoversPixels`), verifies that the union
 * of clipped triangles continuously covers all four outer viewport boundary lines inset by
 * `EDGE_INSET`, guaranteeing every upscaled host subpixel is overwritten without stale border
 * pixels and allowing the rasterizer to skip loading/downloading prior framebuffer contents.
 */
class ViewportEdgeCoverage {
public:
    struct Thresholds {
        /// Inset (0.01 guest pixels) from [0, width] x [0, height], matching MeshCoversViewport
        /// so triangles reaching the exact outer viewport boundary cover all upscaled subpixels.
        static constexpr f32 EDGE_INSET = 0.01f;

        /// Maximum gap (1e-3 guest pixels) allowed between adjacent boundary spans to absorb
        /// floating-point clip seams without admitting real uncovered subpixels.
        static constexpr f32 MAX_EDGE_GAP = 1e-3f;

        /// Bounded per-edge span capacity; exceeding it conservatively reports not-exact.
        static constexpr std::size_t MAX_EDGE_SPANS = 256;
    };

    struct Span {
        f32 low{};
        f32 high{};
    };

    void Reset() noexcept {
        counts.fill(0);
        overflowed = false;
    }

    /// Accumulates one clipped convex polygon's intersections with the four outer viewport edges.
    void AddPolygon(const Common::Vec2<f32>* points, std::size_t count, f32 width,
                    f32 height) noexcept {
        if (overflowed || count < 3 || width <= 2.f * Thresholds::EDGE_INSET ||
            height <= 2.f * Thresholds::EDGE_INSET) {
            return;
        }
        const f32 inset = Thresholds::EDGE_INSET;
        IntersectHorizontal(0, inset, inset, width - inset, points, count);
        IntersectHorizontal(1, height - inset, inset, width - inset, points, count);
        IntersectVertical(2, inset, inset, height - inset, points, count);
        IntersectVertical(3, width - inset, inset, height - inset, points, count);
    }

    /// Returns true iff all four viewport edges are continuously covered from `EDGE_INSET` to
    /// `limit - EDGE_INSET` with no gap wider than `MAX_EDGE_GAP`.
    [[nodiscard]] bool CoversAllEdges(f32 width, f32 height) const noexcept {
        if (overflowed || width <= 2.f * Thresholds::EDGE_INSET ||
            height <= 2.f * Thresholds::EDGE_INSET) {
            return false;
        }
        const f32 inset = Thresholds::EDGE_INSET;
        return EdgeCovered(0, inset, width - inset) && EdgeCovered(1, inset, width - inset) &&
               EdgeCovered(2, inset, height - inset) && EdgeCovered(3, inset, height - inset);
    }

private:
    void PushSpan(std::size_t edge, f32 lo, f32 hi) noexcept {
        if (!(hi > lo)) {
            return;
        }
        if (counts[edge] >= Thresholds::MAX_EDGE_SPANS) {
            overflowed = true;
            return;
        }
        spans[edge][counts[edge]++] = Span{.low = lo, .high = hi};
    }

    void IntersectHorizontal(std::size_t edge, f32 line_y, f32 min_x, f32 max_x,
                             const Common::Vec2<f32>* points, std::size_t count) noexcept {
        f32 lo = std::numeric_limits<f32>::max();
        f32 hi = std::numeric_limits<f32>::lowest();
        for (std::size_t i = 0; i < count; ++i) {
            const auto& a = points[i];
            const auto& b = points[(i + 1) % count];
            const bool a_below = a.y <= line_y;
            const bool b_below = b.y <= line_y;
            if (a.y == line_y && b.y == line_y) {
                lo = std::min({lo, a.x, b.x});
                hi = std::max({hi, a.x, b.x});
            } else if (a_below != b_below) {
                const f32 t = (line_y - a.y) / (b.y - a.y);
                const f32 x = a.x + (b.x - a.x) * t;
                lo = std::min(lo, x);
                hi = std::max(hi, x);
            } else if (a.y == line_y) {
                lo = std::min(lo, a.x);
                hi = std::max(hi, a.x);
            }
        }
        if (hi > lo) {
            PushSpan(edge, std::max(lo, min_x), std::min(hi, max_x));
        }
    }

    void IntersectVertical(std::size_t edge, f32 line_x, f32 min_y, f32 max_y,
                           const Common::Vec2<f32>* points, std::size_t count) noexcept {
        f32 lo = std::numeric_limits<f32>::max();
        f32 hi = std::numeric_limits<f32>::lowest();
        for (std::size_t i = 0; i < count; ++i) {
            const auto& a = points[i];
            const auto& b = points[(i + 1) % count];
            const bool a_left = a.x <= line_x;
            const bool b_left = b.x <= line_x;
            if (a.x == line_x && b.x == line_x) {
                lo = std::min({lo, a.y, b.y});
                hi = std::max({hi, a.y, b.y});
            } else if (a_left != b_left) {
                const f32 t = (line_x - a.x) / (b.x - a.x);
                const f32 y = a.y + (b.y - a.y) * t;
                lo = std::min(lo, y);
                hi = std::max(hi, y);
            } else if (a.x == line_x) {
                lo = std::min(lo, a.y);
                hi = std::max(hi, a.y);
            }
        }
        if (hi > lo) {
            PushSpan(edge, std::max(lo, min_y), std::min(hi, max_y));
        }
    }

    [[nodiscard]] bool EdgeCovered(std::size_t edge, f32 start, f32 end) const noexcept {
        const u32 n = counts[edge];
        if (n == 0) {
            return false;
        }
        std::array<Span, Thresholds::MAX_EDGE_SPANS> sorted;
        for (u32 i = 0; i < n; ++i) {
            sorted[i] = spans[edge][i];
        }
        std::sort(sorted.begin(), sorted.begin() + n,
                  [](const Span& a, const Span& b) { return a.low < b.low; });
        f32 covered = start;
        for (u32 i = 0; i < n; ++i) {
            if (sorted[i].low > covered + Thresholds::MAX_EDGE_GAP) {
                return false;
            }
            covered = std::max(covered, sorted[i].high);
            if (covered + Thresholds::MAX_EDGE_GAP >= end) {
                return true;
            }
        }
        return covered + Thresholds::MAX_EDGE_GAP >= end;
    }

    std::array<std::array<Span, Thresholds::MAX_EDGE_SPANS>, 4> spans{};
    std::array<u32, 4> counts{};
    bool overflowed = false;
};

} // namespace Pica
