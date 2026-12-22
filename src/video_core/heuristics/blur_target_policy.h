// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>
#include "common/common_types.h"

namespace VideoCore {

/**
 * Isolated zero-cost multi-draw blur tap detector for PicaCore.
 *
 * Detects consecutive flat, blended quads targeting the same small colour buffer from the same
 * small 2D texture with an identical 1:1 axis-aligned pixel-to-texel Jacobian shifted by a small
 * guest-texel offset (e.g. Stella Glow's 8-tap additive bloom pass on 64x64 targets). Works
 * identically whether taps shift vertex positions or texture coordinates.
 *
 * Pure C++ with no Vulkan, RasterizerCache, or PicaCore dependencies for headless unit testing.
 */
class BlurTapDetector {
public:
    struct Thresholds {
        /// Max pixel count of a small blur buffer (128x256, strictly smaller than either 3DS
        /// screen: bottom 240x320 = 76,800 px, top 240x400 = 96,000 px).
        static constexpr u32 MAX_BLUR_PIXELS = 128 * 256;
        /// Minimum fraction of viewport width and height the quad must span (excludes small
        /// sprites drawn inside an offscreen atlas).
        static constexpr f32 MIN_COVERAGE_RATIO = 0.5f;
        /// Minimum 2x triangle area in guest pixels required to fit a non-degenerate affine map.
        static constexpr f32 MIN_TRIANGLE_DET = 1.f;
        /// Max deviation from a 1:1 axis-aligned or transposed pixel-to-texel Jacobian.
        static constexpr f32 JACOBIAN_TOLERANCE = 1.f / 32.f;
        /// Max guest-texel residual between fitted affine mapping and any vertex of the quad.
        static constexpr f32 VERTEX_FIT_TOLERANCE = 1.f / 16.f;
        /// Minimum guest-texel origin shift between two consecutive blur taps.
        static constexpr f32 LEAST_TEXEL_STEP = 0.25f;
        /// Maximum guest-texel origin shift between two consecutive blur taps (covers ±1.25 to
        /// ±2.0 pixel rings such as Stella Glow's 2.5-texel step between diagonal taps).
        static constexpr f32 MOST_TEXEL_STEP = 4.0f;
    };

    struct TapDraw {
        PAddr dst_addr{};
        u32 dst_width{};
        u32 dst_height{};
        PAddr src_addr{};
        u32 src_width{};
        u32 src_height{};
        u32 src_format{};
        f32 vp_width{};
        f32 vp_height{};
        u32 count{};
        std::array<f32, 6> px{};
        std::array<f32, 6> py{};
        std::array<f32, 6> tx{};
        std::array<f32, 6> ty{};
    };

    /// Evaluates a candidate flat blended draw; returns true if it steps by a small guest-texel
    /// offset from the immediately preceding tap between the same source and target buffers.
    [[nodiscard]] bool NoteDraw(const TapDraw& draw) noexcept {
        if (draw.dst_addr == 0 || draw.src_addr == 0 || draw.count < 3 || draw.count > 6 ||
            u64{draw.dst_width} * draw.dst_height > Thresholds::MAX_BLUR_PIXELS ||
            u64{draw.src_width} * draw.src_height > Thresholds::MAX_BLUR_PIXELS ||
            draw.vp_width < 1.f || draw.vp_height < 1.f) {
            Reset();
            return false;
        }

        f32 min_px = draw.px[0], max_px = draw.px[0];
        f32 min_py = draw.py[0], max_py = draw.py[0];
        for (u32 i = 0; i < draw.count; ++i) {
            if (!std::isfinite(draw.px[i]) || !std::isfinite(draw.py[i]) ||
                !std::isfinite(draw.tx[i]) || !std::isfinite(draw.ty[i])) {
                Reset();
                return false;
            }
            min_px = std::min(min_px, draw.px[i]);
            max_px = std::max(max_px, draw.px[i]);
            min_py = std::min(min_py, draw.py[i]);
            max_py = std::max(max_py, draw.py[i]);
        }

        if ((max_px - min_px) < draw.vp_width * Thresholds::MIN_COVERAGE_RATIO ||
            (max_py - min_py) < draw.vp_height * Thresholds::MIN_COVERAGE_RATIO) {
            Reset();
            return false;
        }

        // Fit the 2D affine mapping (px, py) -> (tx, ty) from the largest-area vertex triple.
        u32 i0 = 0, i1 = 1, i2 = 2;
        f32 best_det = 0.f;
        for (u32 a = 0; a < draw.count; ++a) {
            for (u32 b = a + 1; b < draw.count; ++b) {
                for (u32 c = b + 1; c < draw.count; ++c) {
                    const f32 det = (draw.px[b] - draw.px[a]) * (draw.py[c] - draw.py[a]) -
                                    (draw.px[c] - draw.px[a]) * (draw.py[b] - draw.py[a]);
                    if (std::abs(det) > std::abs(best_det)) {
                        best_det = det;
                        i0 = a;
                        i1 = b;
                        i2 = c;
                    }
                }
            }
        }
        if (std::abs(best_det) < Thresholds::MIN_TRIANGLE_DET) {
            Reset();
            return false;
        }

        const f32 dpx1 = draw.px[i1] - draw.px[i0], dpy1 = draw.py[i1] - draw.py[i0];
        const f32 dpx2 = draw.px[i2] - draw.px[i0], dpy2 = draw.py[i2] - draw.py[i0];
        const f32 dtx1 = draw.tx[i1] - draw.tx[i0], dty1 = draw.ty[i1] - draw.ty[i0];
        const f32 dtx2 = draw.tx[i2] - draw.tx[i0], dty2 = draw.ty[i2] - draw.ty[i0];
        const f32 inv_det = 1.f / best_det;
        const f32 a_xx = (dtx1 * dpy2 - dtx2 * dpy1) * inv_det;
        const f32 a_xy = (-dtx1 * dpx2 + dtx2 * dpx1) * inv_det;
        const f32 a_yx = (dty1 * dpy2 - dty2 * dpy1) * inv_det;
        const f32 a_yy = (-dty1 * dpx2 + dty2 * dpx1) * inv_det;
        const f32 b_x = draw.tx[i0] - a_xx * draw.px[i0] - a_xy * draw.py[i0];
        const f32 b_y = draw.ty[i0] - a_yx * draw.px[i0] - a_yy * draw.py[i0];

        const f32 jac_tol = Thresholds::JACOBIAN_TOLERANCE;
        const bool aligned = std::abs(std::abs(a_xx) - 1.f) <= jac_tol &&
                             std::abs(a_xy) <= jac_tol && std::abs(a_yx) <= jac_tol &&
                             std::abs(std::abs(a_yy) - 1.f) <= jac_tol;
        const bool transposed = std::abs(a_xx) <= jac_tol &&
                                std::abs(std::abs(a_xy) - 1.f) <= jac_tol &&
                                std::abs(std::abs(a_yx) - 1.f) <= jac_tol &&
                                std::abs(a_yy) <= jac_tol;
        if (!aligned && !transposed) {
            Reset();
            return false;
        }

        for (u32 i = 0; i < draw.count; ++i) {
            const f32 fit_tx = a_xx * draw.px[i] + a_xy * draw.py[i] + b_x;
            const f32 fit_ty = a_yx * draw.px[i] + a_yy * draw.py[i] + b_y;
            if (std::abs(fit_tx - draw.tx[i]) > Thresholds::VERTEX_FIT_TOLERANCE ||
                std::abs(fit_ty - draw.ty[i]) > Thresholds::VERTEX_FIT_TOLERANCE) {
                Reset();
                return false;
            }
        }

        bool matched = false;
        if (last.valid && last.dst_addr == draw.dst_addr && last.dst_width == draw.dst_width &&
            last.dst_height == draw.dst_height && last.src_addr == draw.src_addr &&
            last.src_width == draw.src_width && last.src_height == draw.src_height &&
            last.src_format == draw.src_format && std::abs(last.a_xx - a_xx) <= jac_tol &&
            std::abs(last.a_xy - a_xy) <= jac_tol && std::abs(last.a_yx - a_yx) <= jac_tol &&
            std::abs(last.a_yy - a_yy) <= jac_tol) {
            const f32 step = std::max(std::abs(b_x - last.b_x), std::abs(b_y - last.b_y));
            matched = step >= Thresholds::LEAST_TEXEL_STEP && step <= Thresholds::MOST_TEXEL_STEP;
        }

        last = LastTap{
            .valid = true,
            .dst_addr = draw.dst_addr,
            .dst_width = draw.dst_width,
            .dst_height = draw.dst_height,
            .src_addr = draw.src_addr,
            .src_width = draw.src_width,
            .src_height = draw.src_height,
            .src_format = draw.src_format,
            .a_xx = a_xx,
            .a_xy = a_xy,
            .a_yx = a_yx,
            .a_yy = a_yy,
            .b_x = b_x,
            .b_y = b_y,
        };
        return matched;
    }

    void Reset() noexcept {
        last.valid = false;
    }

private:
    struct LastTap {
        bool valid{};
        PAddr dst_addr{};
        u32 dst_width{};
        u32 dst_height{};
        PAddr src_addr{};
        u32 src_width{};
        u32 src_height{};
        u32 src_format{};
        f32 a_xx{};
        f32 a_xy{};
        f32 a_yx{};
        f32 a_yy{};
        f32 b_x{};
        f32 b_y{};
    };
    LastTap last{};
};

/**
 * Isolated zero-cost native-scale blur target policy for RasterizerCache.
 *
 * Tracks small offscreen colour buffers used by multi-draw blur filters so they stay at native 1x
 * scale (where guest-texel offsets blur smoothly instead of stamping separated ghost copies).
 * Buffers ever drawn with a depth buffer opt out permanently (until evicted) and stale entries
 * expire after `BUFFER_MEMORY_VBLANKS` so reused VRAM addresses revert cleanly.
 *
 * Pure C++ with no Vulkan or RasterizerCache dependencies for headless unit testing.
 */
class BlurTargetPolicy {
public:
    struct Thresholds {
        /// Max pixel count of a tracked blur target (matches BlurTapDetector::MAX_BLUR_PIXELS).
        static constexpr u32 MAX_BLUR_PIXELS = BlurTapDetector::Thresholds::MAX_BLUR_PIXELS;
        /// Cap on simultaneous tracked native-scale blur targets (LRU eviction beyond this cap).
        static constexpr std::size_t MAX_NATIVE_BLUR_TARGETS = 16;
        /// VBlanks without a matching blur tap before a tracked target expires (matches
        /// RasterizerCache::BUFFER_MEMORY_VBLANKS).
        static constexpr u64 BUFFER_MEMORY_VBLANKS = 8;
    };

    struct Entry {
        PAddr addr{};
        u32 width{};
        u32 height{};
        bool with_depth{};
        u64 seen{};
    };

    struct NoteResult {
        bool src_added{};
        bool dst_added{};
    };

    [[nodiscard]] bool Empty() const noexcept {
        return targets.empty();
    }

    [[nodiscard]] std::size_t Count() const noexcept {
        return targets.size();
    }

    /// Records the source and destination buffers of a multi-draw blur pair observed on `frame`.
    NoteResult NoteBlurPair(PAddr src_addr, u32 src_width, u32 src_height, PAddr dst_addr,
                            u32 dst_width, u32 dst_height, u64 frame) {
        if (u64{src_width} * src_height > Thresholds::MAX_BLUR_PIXELS ||
            u64{dst_width} * dst_height > Thresholds::MAX_BLUR_PIXELS) {
            return {};
        }
        const auto remember = [&](PAddr addr, u32 width, u32 height) {
            const auto known = std::ranges::find_if(targets, [&](const Entry& entry) {
                return entry.addr == addr && entry.width == width && entry.height == height;
            });
            if (known != targets.end()) {
                known->seen = frame;
                return false;
            }
            const Entry entry{addr, width, height, false, frame};
            if (targets.size() < Thresholds::MAX_NATIVE_BLUR_TARGETS) {
                targets.push_back(entry);
            } else {
                *std::ranges::min_element(targets, {}, &Entry::seen) = entry;
            }
            return true;
        };
        const bool src_added = remember(src_addr, src_width, src_height);
        const bool dst_added = remember(dst_addr, dst_width, dst_height);
        return NoteResult{src_added, dst_added};
    }

    /// Notes a framebuffer draw to `(addr, width, height)` on `frame` and returns true if this
    /// target should render at native 1x scale.
    [[nodiscard]] bool EvaluateFramebuffer(PAddr addr, u32 width, u32 height, bool using_depth,
                                           u64 frame) noexcept {
        if (targets.empty()) {
            return false;
        }
        const auto it = std::ranges::find_if(targets, [&](const Entry& entry) {
            return entry.addr == addr && entry.width == width && entry.height == height &&
                   frame - entry.seen <= Thresholds::BUFFER_MEMORY_VBLANKS;
        });
        if (it == targets.end()) {
            return false;
        }
        it->with_depth = it->with_depth || using_depth;
        return !it->with_depth;
    }

    /// Returns true if `(addr, width, height)` is currently an active native-scale blur target.
    [[nodiscard]] bool IsNativeBlurTarget(PAddr addr, u32 width, u32 height,
                                          u64 frame) const noexcept {
        if (targets.empty()) {
            return false;
        }
        return std::ranges::any_of(targets, [&](const Entry& entry) {
            return entry.addr == addr && entry.width == width && entry.height == height &&
                   !entry.with_depth && frame - entry.seen <= Thresholds::BUFFER_MEMORY_VBLANKS;
        });
    }

    void Reset() noexcept {
        targets.clear();
    }

private:
    std::vector<Entry> targets;
};

/**
 * Isolated zero-cost single-draw multi-unit filter & bloom-pyramid detector for PicaCore.
 *
 * Detects two classes of small GPU-produced filter textures bound on multiple texture units of
 * a single flat quad (<= 6 vertices, constant clip W):
 *  1. Multi-tap blur filters (axis-aligned or rotated/diagonal, e.g. Majora's Mask 3D ±1 texel
 *     or Fire Emblem: Awakening (±0.5, ∓1.5) / (±1.5, ±0.5) rotated 5-tap blur).
 *  2. Multi-level mip-atlas pyramid combines (same small linearly-filtered texture sampled at
 *     multiple sub-rects scaled by >= 1.8x on both axes, e.g. Fire Emblem's 60x100 + 30x50 +
 *     15x25 bloom atlas combine).
 *
 * Pure C++ with no Vulkan, RasterizerCache, or PicaCore dependencies for headless unit testing.
 */
class MultiUnitFilterDetector {
public:
    struct Thresholds {
        /// Max pixel count of a small filter/bloom atlas texture (matches BlurTapDetector).
        static constexpr u32 MAX_FILTER_PIXELS = BlurTapDetector::Thresholds::MAX_BLUR_PIXELS;
        /// Max per-vertex deviation from a constant texel offset between two blur taps.
        static constexpr f32 STEP_TOLERANCE = 1.f / 16.f;
        /// Minimum Euclidean guest-texel step distance between two blur taps in one draw.
        static constexpr f32 LEAST_TEXEL_STEP = 0.5f;
        /// Maximum Euclidean guest-texel step distance between two blur taps in one draw
        /// (covers axis-aligned ±1..±2 and rotated 5-tap pairs up to (±3.0, ±1.0) = 3.16).
        static constexpr f32 MOST_TEXEL_STEP = 3.5f;
        /// Minimum texel span of a mip-atlas sub-rect to avoid degenerate UVs.
        static constexpr f32 MIN_ATLAS_SPAN = 4.f;
        /// Minimum magnification ratio on both X and Y between two units sampling the same small
        /// texture to classify it as a multi-level bloom/blur pyramid atlas (e.g. 2x / 4x).
        static constexpr f32 MIN_PYRAMID_MAG_RATIO = 1.8f;
        /// Maximum relative difference between X and Y magnification ratios of two pyramid levels.
        static constexpr f32 MAX_PYRAMID_ASPECT_DIFF = 0.25f;
    };

    struct UnitInfo {
        bool enabled{};
        bool is_2d{};
        bool linear_filter{};
        PAddr addr{};
        u32 width{};
        u32 height{};
        u32 format{};
        std::array<f32, 6> tx{};
        std::array<f32, 6> ty{};
    };

    struct Draw {
        u32 count{};
        std::array<UnitInfo, 3> units{};
    };

    /// Fast pre-check before vertex shading: returns a bitmask of texture units that belong to
    /// any eligible same-small-texture pair (or 0 if the draw cannot match).
    [[nodiscard]] static u32 CandidateUnits(const Draw& draw) noexcept {
        if (draw.count < 3 || draw.count > 6) {
            return 0;
        }
        u32 candidates = 0;
        for (u32 a = 0; a < 3; ++a) {
            for (u32 b = a + 1; b < 3; ++b) {
                if (SameSmallTexture(draw, a, b)) {
                    candidates |= (1u << a) | (1u << b);
                }
            }
        }
        return candidates;
    }

    /// Returns a bitmask of texture units (bits 0..2) that participate in a single-draw multi-tap
    /// blur filter or multi-level bloom-pyramid combine on a small texture.
    [[nodiscard]] static u32 DetectUnits(const Draw& draw) noexcept {
        if (draw.count < 3 || draw.count > 6) {
            return 0;
        }

        u32 matched = 0;
        for (u32 a = 0; a < 3; ++a) {
            for (u32 b = a + 1; b < 3; ++b) {
                if (!SameSmallTexture(draw, a, b)) {
                    continue;
                }
                const auto& ua = draw.units[a];
                const auto& ub = draw.units[b];

                // 1. Constant small texel step (axis-aligned or rotated/diagonal blur taps).
                const f32 step_x = ub.tx[0] - ua.tx[0];
                const f32 step_y = ub.ty[0] - ua.ty[0];
                bool constant = std::isfinite(step_x) && std::isfinite(step_y);
                for (u32 i = 1; i < draw.count && constant; ++i) {
                    constant =
                        std::abs((ub.tx[i] - ua.tx[i]) - step_x) <= Thresholds::STEP_TOLERANCE &&
                        std::abs((ub.ty[i] - ua.ty[i]) - step_y) <= Thresholds::STEP_TOLERANCE;
                }
                if (constant) {
                    const f32 dist = std::hypot(step_x, step_y);
                    if (dist >= Thresholds::LEAST_TEXEL_STEP &&
                        dist <= Thresholds::MOST_TEXEL_STEP) {
                        matched |= (1u << a) | (1u << b);
                        continue;
                    }
                }

                // 2. Multi-level pyramid-atlas combine (linearly filtered sub-rects scaled by
                // >= 1.8x on both axes with matching aspect ratio, e.g. 60x100 vs 30x50 vs 15x25).
                if (!ua.linear_filter || !ub.linear_filter) {
                    continue;
                }
                f32 a_min_x = ua.tx[0], a_max_x = ua.tx[0], a_min_y = ua.ty[0], a_max_y = ua.ty[0];
                f32 b_min_x = ub.tx[0], b_max_x = ub.tx[0], b_min_y = ub.ty[0], b_max_y = ub.ty[0];
                bool finite = true;
                for (u32 i = 0; i < draw.count; ++i) {
                    if (!std::isfinite(ua.tx[i]) || !std::isfinite(ua.ty[i]) ||
                        !std::isfinite(ub.tx[i]) || !std::isfinite(ub.ty[i])) {
                        finite = false;
                        break;
                    }
                    a_min_x = std::min(a_min_x, ua.tx[i]);
                    a_max_x = std::max(a_max_x, ua.tx[i]);
                    a_min_y = std::min(a_min_y, ua.ty[i]);
                    a_max_y = std::max(a_max_y, ua.ty[i]);
                    b_min_x = std::min(b_min_x, ub.tx[i]);
                    b_max_x = std::max(b_max_x, ub.tx[i]);
                    b_min_y = std::min(b_min_y, ub.ty[i]);
                    b_max_y = std::max(b_max_y, ub.ty[i]);
                }
                if (!finite) {
                    continue;
                }
                const f32 span_ax = a_max_x - a_min_x;
                const f32 span_ay = a_max_y - a_min_y;
                const f32 span_bx = b_max_x - b_min_x;
                const f32 span_by = b_max_y - b_min_y;
                if (span_ax < Thresholds::MIN_ATLAS_SPAN || span_ay < Thresholds::MIN_ATLAS_SPAN ||
                    span_bx < Thresholds::MIN_ATLAS_SPAN || span_by < Thresholds::MIN_ATLAS_SPAN) {
                    continue;
                }
                const f32 rx = span_ax >= span_bx ? span_ax / span_bx : span_bx / span_ax;
                const f32 ry = span_ay >= span_by ? span_ay / span_by : span_by / span_ay;
                const bool same_order = (span_ax >= span_bx) == (span_ay >= span_by);
                if (same_order && rx >= Thresholds::MIN_PYRAMID_MAG_RATIO &&
                    ry >= Thresholds::MIN_PYRAMID_MAG_RATIO &&
                    std::abs(rx - ry) <= Thresholds::MAX_PYRAMID_ASPECT_DIFF * std::max(rx, ry)) {
                    matched |= (1u << a) | (1u << b);
                }
            }
        }
        return matched;
    }

private:
    [[nodiscard]] static bool SameSmallTexture(const Draw& draw, u32 a, u32 b) noexcept {
        const auto& one = draw.units[a];
        const auto& other = draw.units[b];
        return one.enabled && other.enabled && (a != 0 || one.is_2d) &&
               one.addr == other.addr && one.width == other.width &&
               one.height == other.height && one.format == other.format &&
               one.width != 0 && one.height != 0 &&
               u64{one.width} * one.height <= Thresholds::MAX_FILTER_PIXELS;
    }
};

/**
 * Isolated zero-cost policy for small GPU-produced buffers stepped through by their texels
 * (single-draw multi-tap blur filters and multi-level bloom-pyramid atlases).
 *
 * Tracks small buffers flagged by `MultiUnitFilterDetector` with LRU eviction and VBlank expiry,
 * opts out any buffer drawn with a depth buffer, and decides when a tiled single-level texture
 * copy from an upscaled render target should resolve to averaged native 1x console detail.
 *
 * Pure C++ with no Vulkan or RasterizerCache dependencies for headless unit testing.
 */
class TexelSteppedPolicy {
public:
    struct Thresholds {
        /// Max pixel count of a small texel-stepped filter buffer (128x256, strictly smaller
        /// than either 3DS screen: bottom 240x320, top 240x400).
        static constexpr u32 MAX_TEXEL_STEPPED_PIXELS = BlurTapDetector::Thresholds::MAX_BLUR_PIXELS;
        /// Cap on simultaneous tracked texel-stepped buffers (LRU eviction beyond this cap).
        static constexpr std::size_t MAX_TRACKED_BUFFERS = 16;
        /// VBlanks without a matching filter draw before a tracked buffer expires (matches
        /// RasterizerCache::BUFFER_MEMORY_VBLANKS).
        static constexpr u64 BUFFER_MEMORY_VBLANKS = BlurTargetPolicy::Thresholds::BUFFER_MEMORY_VBLANKS;
    };

    struct Entry {
        PAddr addr{};
        u32 width{};
        u32 height{};
        bool with_depth{};
        u64 seen{};
    };

    struct TextureCopyRequest {
        PAddr dst_addr{};
        u32 dst_width{};
        u32 dst_height{};
        bool src_is_native{};
        bool dst_is_tiled{};
        u32 dst_levels{};
        u32 output_gap{};
        u64 frame{};
    };

    [[nodiscard]] bool Empty() const noexcept {
        return buffers.empty();
    }

    [[nodiscard]] std::size_t Count() const noexcept {
        return buffers.size();
    }

    /// Records a small buffer sampled by a multi-unit texel-stepped filter on `frame`.
    /// Returns true if a new entry was inserted (for one-time diagnostic logging).
    bool NoteBuffer(PAddr addr, u32 width, u32 height, u64 frame) {
        if (addr == 0 || width == 0 || height == 0 ||
            u64{width} * height > Thresholds::MAX_TEXEL_STEPPED_PIXELS) {
            return false;
        }
        const auto known = std::ranges::find_if(buffers, [&](const Entry& entry) {
            return entry.addr == addr && entry.width == width && entry.height == height;
        });
        if (known != buffers.end()) {
            known->seen = frame;
            return false;
        }
        const Entry entry{addr, width, height, false, frame};
        if (buffers.size() < Thresholds::MAX_TRACKED_BUFFERS) {
            buffers.push_back(entry);
        } else {
            *std::ranges::min_element(buffers, {}, &Entry::seen) = entry;
        }
        return true;
    }

    /// Opts out a tracked buffer if it is ever rendered as a framebuffer with a depth buffer.
    void NoteDepthUse(PAddr addr, u32 width, u32 height, u64 frame) noexcept {
        if (buffers.empty()) {
            return;
        }
        const auto it = std::ranges::find_if(buffers, [&](const Entry& entry) {
            return entry.addr == addr && entry.width == width && entry.height == height &&
                   frame >= entry.seen && frame - entry.seen <= Thresholds::BUFFER_MEMORY_VBLANKS;
        });
        if (it != buffers.end()) {
            it->with_depth = true;
        }
    }

    /// Returns true if `(addr, width, height)` is actively tracked and has not opted out via depth.
    [[nodiscard]] bool IsTracked(PAddr addr, u32 width, u32 height, u64 frame) const noexcept {
        if (buffers.empty()) {
            return false;
        }
        return std::ranges::any_of(buffers, [&](const Entry& entry) {
            return entry.addr == addr && entry.width == width && entry.height == height &&
                   !entry.with_depth && frame >= entry.seen &&
                   frame - entry.seen <= Thresholds::BUFFER_MEMORY_VBLANKS;
        });
    }

    /// Decides whether an upscaled single-level tiled texture copy into `(dst_addr, dst_width,
    /// dst_height)` should resolve to averaged native 1x console detail.
    [[nodiscard]] bool ShouldDownscaleTextureCopy(const TextureCopyRequest& req) const noexcept {
        if (req.src_is_native || !req.dst_is_tiled || req.dst_levels != 1 || req.output_gap != 0) {
            return false;
        }
        return IsTracked(req.dst_addr, req.dst_width, req.dst_height, req.frame);
    }

    void Reset() noexcept {
        buffers.clear();
    }

private:
    std::vector<Entry> buffers;
};

} // namespace VideoCore
