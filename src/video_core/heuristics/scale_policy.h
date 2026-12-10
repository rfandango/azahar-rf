// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>
#include <boost/icl/interval.hpp>
#include <fmt/format.h>
#include "common/common_types.h"
#include "common/logging/log.h"
#include "common/math_util.h"
#include "common/resolution_scale.h"
#include "video_core/pica/regs_external.h"
#include "video_core/pica/regs_framebuffer.h"
#include "video_core/pica/regs_rasterizer.h"

namespace VideoCore {

/**
 * Isolated zero-cost per-screen resolution scale policy for RasterizerCache (Phase 2 C-4).
 *
 * Games frequently draw both top and bottom screens into one colour buffer in turn and copy each
 * out to its display buffer, so per-screen scaling tracks *uses* (buffer + area + copy-after
 * phase) rather than buffer addresses alone. A use marked for the bottom screen and not for the
 * top renders at `bottom_scale`; anything else keeps `top_scale`.
 *
 * Pure C++ with no Vulkan/OpenGL/SurfaceRuntime dependencies so it can be unit-tested headlessly.
 * Telemetry counters and periodic formatting compile out completely when
 * `CITRA_ENABLE_TRACE_MARKERS` is off.
 */
class ScalePolicy {
public:
    using SurfaceInterval = boost::icl::right_open_interval<PAddr>;

    struct Thresholds {
        /// Frames after a copy-out mark during which a TargetUse stays tagged for that screen.
        static constexpr u64 TARGET_USE_MARK_FRAMES = 30;
        /// Frames of inactivity before an unused TargetUse entry is evicted on periodic cleanup.
        static constexpr u64 TARGET_USE_KEPT_FRAMES = 600;
        /// Cap on simultaneous tracked TargetUse entries (LRU eviction beyond this cap).
        static constexpr std::size_t MOST_TARGET_USES = 32;
        /// Frames after a screen register names a display buffer that it stays attributed to that
        /// screen (covers triple-buffered swaps such as A Link Between Worlds).
        static constexpr u64 SHOWN_BUFFER_FRAMES = 600;
        /// VBlanks between TargetUse eviction & profile telemetry summaries.
        static constexpr u64 REPORT_EVERY_FRAMES = 300;
    };

    struct TargetUse {
        PAddr color_addr{};
        u32 width{};
        u32 height{};
        u32 color_format{};
        Common::Rectangle<s32> area{};
        SurfaceInterval rows{};
        bool pending{};
        u64 used{};
        std::array<u64, 2> marked{};
        u32 draws{};
        int after{-1};
        u64 drawn{};
    };

    struct ShownBuffer {
        PAddr addr{};
        u32 bytes{};
        u32 screen{};
        u64 seen{};
    };

    struct BufferOut {
        PAddr addr{};
        int screen{-1};
        u64 frame{};
    };

    [[nodiscard]] static bool ScreensDiffer(Common::ResolutionScale top_scale,
                                            Common::ResolutionScale bottom_scale) noexcept {
        return bottom_scale != top_scale;
    }

    /// Computes the scissored draw area within the viewport (matches Super Mario 3D Land's stored
    /// item drawn through a top-screen viewport clipped to bottom-screen rows).
    [[nodiscard]] static Common::Rectangle<s32> DrawnArea(
        const Common::Rectangle<s32>& viewport, Pica::RasterizerRegs::ScissorMode scissor_mode,
        s32 x1, s32 y1, s32 x2, s32 y2) noexcept {
        if (scissor_mode != Pica::RasterizerRegs::ScissorMode::Include) {
            return viewport;
        }
        const Common::Rectangle<s32> area = {
            std::max<s32>(viewport.left, x1),
            std::min<s32>(viewport.top, y2 + 1),
            std::min<s32>(viewport.right, x2 + 1),
            std::max<s32>(viewport.bottom, y1),
        };
        return area.right > area.left && area.top > area.bottom ? area : viewport;
    }

    /// Records the display buffers currently named by the two screen framebuffer configs.
    void NoteScreenBuffers(const Pica::FramebufferConfig* screen_buffers) noexcept {
        if (screen_buffers == nullptr) {
            return;
        }
        for (u32 screen = 0; screen < 2; screen++) {
            const Pica::FramebufferConfig& buffers = screen_buffers[screen];
            const u32 bytes = buffers.stride * buffers.height;
            if (bytes == 0) {
                continue;
            }
            const std::array<PAddr, 4> named = {
                static_cast<PAddr>(buffers.address_left1),
                static_cast<PAddr>(buffers.address_left2),
                screen == 0 ? static_cast<PAddr>(buffers.address_right1) : PAddr{0},
                screen == 0 ? static_cast<PAddr>(buffers.address_right2) : PAddr{0},
            };
            for (const PAddr addr : named) {
                NoteShownBuffer(addr, bytes, screen);
            }
        }
    }

    /// Records a single display buffer address as belonging to `screen` (0 top, 1 bottom).
    void NoteShownBuffer(PAddr addr, u32 bytes, u32 screen) noexcept {
        if (addr == 0 || bytes == 0) {
            return;
        }
        auto found = std::ranges::find(shown_buffers, addr, &ShownBuffer::addr);
        if (found == shown_buffers.end()) {
            found = std::ranges::min_element(shown_buffers, {}, &ShownBuffer::seen);
        }
        *found = ShownBuffer{
            .addr = addr,
            .bytes = bytes,
            .screen = screen,
            .seen = use_frame,
        };
    }

    /// Returns which screen's display buffer `dest` overlaps (0 top, 1 bottom, -1 none).
    /// A transfer may start before the shown rows (e.g. copying 416 rows when the LCD shows 400
    /// rows starting 16 rows in, as in New Super Mario Bros. 2 and Luigi's Mansion: Dark Moon),
    /// or write columns/rows into the middle of a shown buffer, so interval overlap is checked.
    [[nodiscard]] int ScreenOfBuffer(const SurfaceInterval& dest,
                                     const Pica::FramebufferConfig* screen_buffers = nullptr) {
        if (screen_buffers != nullptr) {
            NoteScreenBuffers(screen_buffers);
        }
        if (boost::icl::is_empty(dest)) {
            return -1;
        }
        const ShownBuffer* found = nullptr;
        u64 best_overlap = 0;
        for (const ShownBuffer& buffer : shown_buffers) {
            if (buffer.seen == 0 || use_frame - buffer.seen > Thresholds::SHOWN_BUFFER_FRAMES) {
                continue;
            }
            const SurfaceInterval shown{buffer.addr, buffer.addr + buffer.bytes};
            const u64 overlap = boost::icl::length(dest & shown);
            if (overlap == 0) {
                continue;
            }
            if (found == nullptr || buffer.seen > found->seen ||
                (buffer.seen == found->seen &&
                 (overlap > best_overlap ||
                  (overlap == best_overlap && buffer.screen < found->screen)))) {
                found = &buffer;
                best_overlap = overlap;
            }
        }
        return found != nullptr ? static_cast<int>(found->screen) : -1;
    }

    /// Returns which screen's display buffer `addr` lies in (0 top, 1 bottom, -1 none).
    [[nodiscard]] int ScreenOfBuffer(PAddr addr,
                                     const Pica::FramebufferConfig* screen_buffers = nullptr) {
        if (addr == std::numeric_limits<PAddr>::max()) {
            return -1;
        }
        return ScreenOfBuffer(SurfaceInterval{addr, addr + 1}, screen_buffers);
    }

    /// Looks up or creates the TargetUse for `(addr, width, height, format, area)` and marks it
    /// drawn to in the current frame. `compute_rows` is invoked lazily only when creating a new use.
    template <typename ComputeRowsFn>
    TargetUse& NoteTargetUse(PAddr addr, u32 width, u32 height, u32 format,
                             const Common::Rectangle<s32>& area,
                             const Common::Rectangle<s32>& viewport, ComputeRowsFn&& compute_rows) {
        int after = -1;
        for (const BufferOut& out : buffer_outs) {
            if (out.addr == addr && out.frame != 0) {
                after = out.screen;
                break;
            }
        }
        const auto is_it = [&](const TargetUse& use) {
            return use.color_addr == addr && use.width == width && use.height == height &&
                   use.color_format == format && use.area.left == area.left &&
                   use.area.top == area.top && use.area.right == area.right &&
                   use.area.bottom == area.bottom && use.after == after;
        };
        if (last_target_use >= target_uses.size() || !is_it(target_uses[last_target_use])) {
            auto found = std::ranges::find_if(target_uses, is_it);
            if (found == target_uses.end()) {
                if (target_uses.size() < Thresholds::MOST_TARGET_USES) {
                    target_uses.emplace_back();
                    found = std::prev(target_uses.end());
                } else {
                    found = std::ranges::min_element(target_uses, {}, &TargetUse::used);
                }
                const SurfaceInterval use_rows = compute_rows();
                std::array<u64, 2> marked{};
                if (area.left != viewport.left || area.top != viewport.top ||
                    area.right != viewport.right || area.bottom != viewport.bottom) {
                    const TargetUse* around = nullptr;
                    for (const TargetUse& other : target_uses) {
                        if (&other == &*found || other.color_addr != addr || other.width != width ||
                            other.height != height || other.color_format != format ||
                            other.after != after || !boost::icl::contains(other.rows, use_rows)) {
                            continue;
                        }
                        if (around == nullptr ||
                            boost::icl::length(other.rows) < boost::icl::length(around->rows)) {
                            around = &other;
                        }
                    }
                    if (around != nullptr) {
                        marked = around->marked;
                    }
                }
                *found = TargetUse{
                    .color_addr = addr,
                    .width = width,
                    .height = height,
                    .color_format = format,
                    .area = area,
                    .rows = use_rows,
                    .marked = marked,
                    .after = after,
                };
            }
            last_target_use = static_cast<std::size_t>(found - target_uses.begin());
        }
        TargetUse& use = target_uses[last_target_use];
        use.used = use_frame;
        use.pending = true;
        use.draws++;
        use.drawn = ++use_draws;
        return use;
    }

    /// Returns the scale at which `use` should be rendered.
    [[nodiscard]] Common::ResolutionScale ScaleOf(
        const TargetUse& use, Common::ResolutionScale top_scale,
        Common::ResolutionScale bottom_scale) const noexcept {
        if (!ScreensDiffer(top_scale, bottom_scale)) {
            return top_scale;
        }
        const auto marked = [&](u32 screen) {
            return use.marked[screen] != 0 &&
                   use_frame - use.marked[screen] <= Thresholds::TARGET_USE_MARK_FRAMES;
        };
        return marked(1) && !marked(0) ? bottom_scale : top_scale;
    }

    /// Records that `source` was copied out to a display buffer of `screen` (0 top, 1 bottom).
    void NoteCopiedOut(const SurfaceInterval& source, int screen) noexcept {
        if (screen < 0) {
            return;
        }
        if (screen == 1) {
            NoteBottomCopy();
        }
        const u64 read = boost::icl::length(source);
        TargetUse* last = nullptr;
        for (TargetUse& use : target_uses) {
            const u64 inside = boost::icl::length(use.rows & source);
            if (inside == 0) {
                continue;
            }
            auto out = std::ranges::find(buffer_outs, use.color_addr, &BufferOut::addr);
            if (out == buffer_outs.end()) {
                out = std::ranges::min_element(buffer_outs, {}, &BufferOut::frame);
            }
            *out = BufferOut{use.color_addr, screen, use_frame};
            if (!use.pending) {
                continue;
            }
            if (inside * 10 >= read * 9 && (last == nullptr || use.drawn > last->drawn)) {
                last = &use;
            }
            const u64 rows = boost::icl::length(use.rows);
            if (rows != 0 && inside * 10 >= rows * 9) {
                use.marked[screen] = use_frame;
                use.pending = false;
            }
        }
        if (last != nullptr && last->pending) {
            last->marked[screen] = use_frame;
            last->pending = false;
        }
    }

    /// Advances frame counter, notes display buffers, and periodically evicts stale uses / logs.
    void TickFrame(const Pica::FramebufferConfig* screen_buffers,
                   Common::ResolutionScale top_scale, Common::ResolutionScale bottom_scale) {
        use_frame++;
        NoteScreenBuffers(screen_buffers);
        if (use_frame % Thresholds::REPORT_EVERY_FRAMES == 0) {
            ReportTargetUses(top_scale, bottom_scale);
        }
    }

    void ReportTargetUses(Common::ResolutionScale top_scale, Common::ResolutionScale bottom_scale) {
        std::erase_if(target_uses, [this](const TargetUse& use) {
            return use_frame - use.used > Thresholds::TARGET_USE_KEPT_FRAMES;
        });
        last_target_use = target_uses.size();
#ifdef CITRA_ENABLE_TRACE_MARKERS
        std::string text;
        for (TargetUse& use : target_uses) {
            const auto ago = [&](u32 screen) {
                return use.marked[screen] == 0 ? std::string{"never"}
                                               : fmt::format("{}", use_frame - use.marked[screen]);
            };
            text += fmt::format("; {:08X} {}x{} area {},{}-{},{}: {} draws, at {}x, copied to the "
                                "top screen {} and to the bottom screen {} frames ago, drawn after "
                                "a copy to {}",
                                use.color_addr, use.width, use.height, use.area.left,
                                use.area.bottom, use.area.right, use.area.top, use.draws,
                                ScaleOf(use, top_scale, bottom_scale), ago(0), ago(1),
                                use.after == 0   ? "the top screen"
                                : use.after == 1 ? "the bottom screen"
                                                 : "neither");
            use.draws = 0;
        }
        LOG_INFO(HW_GPU,
                 "Target uses in 300 VBlanks (top screen at {}x, bottom screen at {}x; {} pictures "
                 "copied to the bottom screen's buffers, {:.2f} M host pixels brought from an image "
                 "of one scale into one of another, {} times another format's bits were not taken "
                 "across scales){}",
                 top_scale, bottom_scale, stats.bottom_copies,
                 static_cast<double>(stats.pixels_between_scales) / 1e6,
                 stats.reinterprets_between_scales, text);
        stats = {};
#else
        (void)top_scale;
        (void)bottom_scale;
#endif
    }

    void NotePixelsBetweenScales(u64 pixels) noexcept {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        stats.pixels_between_scales += pixels;
#else
        (void)pixels;
#endif
    }

    void NoteReinterpretBetweenScales() noexcept {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        stats.reinterprets_between_scales++;
#endif
    }

    void Reset() noexcept {
        target_uses.clear();
        last_target_use = 0;
        buffer_outs = {};
        shown_buffers = {};
        use_frame = 1;
        use_draws = 0;
#ifdef CITRA_ENABLE_TRACE_MARKERS
        stats = {};
#endif
    }

private:
#ifdef CITRA_ENABLE_TRACE_MARKERS
    struct Stats {
        u64 pixels_between_scales{};
        u32 bottom_copies{};
        u32 reinterprets_between_scales{};
    };
    void NoteBottomCopy() noexcept {
        stats.bottom_copies++;
    }
#else
    struct Stats {};
    void NoteBottomCopy() noexcept {}
#endif

    std::vector<TargetUse> target_uses;
    std::size_t last_target_use{};
    u64 use_frame{1};
    u64 use_draws{};
    std::array<BufferOut, 16> buffer_outs{};
    std::array<ShownBuffer, 16> shown_buffers{};
    [[no_unique_address]] Stats stats{};
};

} // namespace VideoCore
