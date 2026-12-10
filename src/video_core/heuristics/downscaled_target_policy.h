// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>
#include <boost/icl/interval.hpp>
#include "common/common_types.h"
#include "common/math_util.h"
#include "video_core/rasterizer_cache/surface_params.h"

namespace VideoCore {

/**
 * Isolated zero-cost half-scale target predictor for RasterizerCache.
 *
 * Tracks render targets (and sub-row ranges of shared buffers) whose output is halved by a
 * display transfer along X or X+Y, while guarding against full-size uses of the same stride
 * (Luigi's Mansion: Dark Moon) and per-viewport split-screen reuse (Majora's Mask 3D, Dragon
 * Quest VIII).
 *
 * Pure C++ with no Vulkan or RasterizerCache dependencies for headless unit testing.
 */
class DownscaledTargetPolicy {
public:
    struct Thresholds {
        /// Max distinct downscaled target regions remembered before evicting the oldest.
        static constexpr std::size_t MAX_DOWNSCALED_TARGETS = 8;
        /// Distinct viewports tracked per target to separate mixed full/half-scale screens.
        static constexpr std::size_t MAX_VIEWPORTS = 4;
    };

    struct ScaleDecision {
        bool found{};
        bool half_x{};
        bool half_y{};
    };

    using SurfaceInterval = boost::icl::right_open_interval<PAddr>;

    [[nodiscard]] bool Empty() const noexcept {
        return targets.empty();
    }

    /// Records a display transfer reading `src_params` with `half_x`/`half_y` downscaling.
    /// Returns true if cached target-lookup epochs must be invalidated.
    bool NoteDisplayTransferSource(const SurfaceParams& src_params, bool half_x, bool half_y) {
        if (!half_x && !half_y) {
            return NoteFullSizeUse(src_params);
        }
        bool changed = false;
        DownscaledTarget* target = FindTarget(src_params);
        if (!target) {
            changed = true;
            if (targets.size() == Thresholds::MAX_DOWNSCALED_TARGETS) {
                targets.erase(targets.begin());
            }
            target = &targets.emplace_back(DownscaledTarget{.rows = src_params});
        }
        bool& shrunk = half_y ? target->shrunk_xy : target->shrunk_x;
        if (!shrunk) {
            shrunk = true;
            changed = true;
        }
        return changed;
    }

    /// Records a full-size read/display of `params` (same format and stride invalidates half-scale
    /// for overlapping targets). Returns true if any target state changed.
    bool NoteFullSizeUse(const SurfaceParams& params) {
        if (targets.empty()) {
            return false;
        }
        bool changed = false;
        for (DownscaledTarget& target : targets) {
            if (target.used_at_full_size || target.rows.pixel_format != params.pixel_format ||
                target.rows.addr >= params.end || params.addr >= target.rows.end) {
                continue;
            }
            if (target.rows.stride != params.stride) {
                continue;
            }
            target.used_at_full_size = true;
            changed = true;
        }
        return changed;
    }

    /// Evaluates whether draws into `color_params` within `viewport` should render at half scale.
    [[nodiscard]] ScaleDecision EvaluateScale(const SurfaceParams& color_params,
                                              const Common::Rectangle<u32>& viewport) {
        if (targets.empty()) {
            return {};
        }
        const SurfaceInterval reach = color_params.GetSubRectInterval(viewport);
        if (boost::icl::is_empty(reach)) {
            return {};
        }
        bool found = false;
        bool half_x = true;
        bool half_y = true;
        for (DownscaledTarget& target : targets) {
            if (!color_params.CanSubRect(target.rows)) {
                continue;
            }
            Common::Rectangle<u32> rows = color_params.GetSubRect(target.rows);
            rows.left = 0;
            rows.right = color_params.width;
            const SurfaceInterval shrunk = color_params.GetSubRectInterval(rows);
            if ((shrunk & reach) != reach) {
                continue;
            }
            if (target.shrunk_x || target.shrunk_xy || target.used_at_full_size) {
                target.half_x = !target.used_at_full_size;
                target.half_y = !target.used_at_full_size && !target.shrunk_x;
                for (std::size_t i = 0; i < target.drawn_count; i++) {
                    target.NoteOutcome(target.drawn[i], target.half_x, target.half_y);
                }
                target.drawn_count = 0;
                target.shrunk_x = target.shrunk_xy = target.used_at_full_size = false;
            }
            target.NoteDrawn(viewport);
            bool target_half_x = target.half_x;
            bool target_half_y = target.half_y;
            if (const auto* outcome = target.OutcomeOf(viewport)) {
                target_half_x = outcome->half_x;
                target_half_y = outcome->half_y;
            }
            found = true;
            half_x = half_x && target_half_x;
            half_y = half_y && target_half_y;
        }
        return ScaleDecision{.found = found, .half_x = half_x, .half_y = half_y};
    }

    void Reset() {
        targets.clear();
    }

private:
    struct DownscaledTarget {
        SurfaceParams rows;
        bool half_x{};
        bool half_y{};
        bool shrunk_x{};
        bool shrunk_xy{};
        bool used_at_full_size{};

        struct ViewportOutcome {
            Common::Rectangle<u32> viewport;
            bool half_x{};
            bool half_y{};
        };
        std::array<Common::Rectangle<u32>, Thresholds::MAX_VIEWPORTS> drawn{};
        std::size_t drawn_count{};
        std::array<ViewportOutcome, Thresholds::MAX_VIEWPORTS> outcomes{};
        std::size_t outcome_count{};

        void NoteDrawn(const Common::Rectangle<u32>& viewport) {
            for (std::size_t i = 0; i < drawn_count; i++) {
                if (drawn[i] == viewport) {
                    return;
                }
            }
            if (drawn_count < Thresholds::MAX_VIEWPORTS) {
                drawn[drawn_count++] = viewport;
            }
        }

        void NoteOutcome(const Common::Rectangle<u32>& viewport, bool x, bool y) {
            std::size_t i = 0;
            while (i < outcome_count && outcomes[i].viewport != viewport) {
                i++;
            }
            if (i == Thresholds::MAX_VIEWPORTS) {
                std::shift_left(outcomes.begin(), outcomes.end(), 1);
                i = Thresholds::MAX_VIEWPORTS - 1;
            } else if (i == outcome_count) {
                outcome_count++;
            }
            outcomes[i] = ViewportOutcome{viewport, x, y};
        }

        const ViewportOutcome* OutcomeOf(const Common::Rectangle<u32>& viewport) const {
            for (std::size_t i = 0; i < outcome_count; i++) {
                if (outcomes[i].viewport == viewport) {
                    return &outcomes[i];
                }
            }
            return nullptr;
        }
    };

    DownscaledTarget* FindTarget(const SurfaceParams& rows) {
        const auto it = std::ranges::find_if(targets, [&](const DownscaledTarget& target) {
            return target.rows.addr == rows.addr && target.rows.width == rows.width &&
                   target.rows.height == rows.height && target.rows.stride == rows.stride &&
                   target.rows.pixel_format == rows.pixel_format;
        });
        return it != targets.end() ? &*it : nullptr;
    }

    std::vector<DownscaledTarget> targets;
};

} // namespace VideoCore
