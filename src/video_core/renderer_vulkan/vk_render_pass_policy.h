// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the misc/licenses/gplv3.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <unordered_map>
#include <boost/container/static_vector.hpp>
#include <fmt/format.h>
#include "common/common_types.h"
#include "common/logging/log.h"

namespace Vulkan {

/// Pure pixel-space rectangle (matches vk::Rect2D layout without Vulkan header coupling).
struct PassRect {
    s32 x{};
    s32 y{};
    u32 width{};
    u32 height{};

    constexpr bool operator==(const PassRect&) const noexcept = default;
};

[[nodiscard]] constexpr bool RectContains(const PassRect& outer, const PassRect& inner) noexcept {
    return outer.x <= inner.x && outer.y <= inner.y &&
           outer.x + static_cast<s32>(outer.width) >= inner.x + static_cast<s32>(inner.width) &&
           outer.y + static_cast<s32>(outer.height) >= inner.y + static_cast<s32>(inner.height);
}

[[nodiscard]] constexpr bool RectIntersects(const PassRect& a, const PassRect& b) noexcept {
    return a.x < b.x + static_cast<s32>(b.width) && b.x < a.x + static_cast<s32>(a.width) &&
           a.y < b.y + static_cast<s32>(b.height) && b.y < a.y + static_cast<s32>(a.height);
}

/// Subtracts `cut` from `rect` when `cut` spans one full axis of `rect` and trims one end of the
/// other axis, leaving a single rectangle. Returns true if `rect` was trimmed.
[[nodiscard]] constexpr bool RectCutOff(PassRect& rect, const PassRect& cut) noexcept {
    const s32 x0 = rect.x;
    const s32 x1 = x0 + static_cast<s32>(rect.width);
    const s32 y0 = rect.y;
    const s32 y1 = y0 + static_cast<s32>(rect.height);
    const s32 cx0 = cut.x;
    const s32 cx1 = cx0 + static_cast<s32>(cut.width);
    const s32 cy0 = cut.y;
    const s32 cy1 = cy0 + static_cast<s32>(cut.height);
    if (cx0 <= x0 && cx1 >= x1) {
        if (cy0 <= y0 && cy1 < y1) {
            rect.y = cy1;
            rect.height = static_cast<u32>(y1 - cy1);
            return true;
        }
        if (cy1 >= y1 && cy0 > y0) {
            rect.height = static_cast<u32>(cy0 - y0);
            return true;
        }
    }
    if (cy0 <= y0 && cy1 >= y1) {
        if (cx0 <= x0 && cx1 < x1) {
            rect.x = cx1;
            rect.width = static_cast<u32>(x1 - cx1);
            return true;
        }
        if (cx1 >= x1 && cx0 > x0) {
            rect.width = static_cast<u32>(cx0 - x0);
            return true;
        }
    }
    return false;
}

/**
 * Isolated zero-cost depth-store elision predictor for RenderManager.
 *
 * Tracks per-depth-image pass regions whose stored depth/stencil was overwritten or cleared before
 * anything read it. After `UNREAD_TO_TRUST` consecutive unread passes over the same area, allows
 * the pass to omit its depth store. If a dropped region is later read (by a draw that tests depth
 * in a loading pass or by an external copy/blit/readback), backs off for `PASSES_AFTER_MISS`
 * passes on the first miss and disables store elision permanently for that image on the second.
 *
 * Pure C++ with no Vulkan device or scheduler dependencies so it can be unit-tested headlessly.
 */
class DepthStorePolicy {
public:
    struct Thresholds {
        /// Consecutive unread passes over an area before omitting depth store (~1 s of frames).
        static constexpr u8 UNREAD_TO_TRUST = 60;
        /// Passes to back off on an image after a first dropped-depth read miss (~1 min at 1000/s).
        static constexpr u64 PASSES_AFTER_MISS = 60000;
        /// Cap on tracked depth images before clearing stale entries as images churn.
        static constexpr std::size_t MAX_TRACKED_IMAGES = 64;
        /// Distinct render areas tracked per depth image.
        static constexpr std::size_t MAX_PASSES_PER_IMAGE = 4;
        /// Outstanding unread/dropped depth regions tracked per depth image.
        static constexpr std::size_t MAX_LEFT_PER_IMAGE = 8;
    };

    struct BeginResult {
        s32 pass_index{-1};
        bool may_omit_store{};
        bool loaded_dropped{};
    };

    /// Records that a pass begins on `image` over `area`, either loading or discarding/clearing.
    [[nodiscard]] BeginResult BeginPass(u64 image, const PassRect& area, bool loads,
                                        u64 passes_begun) {
        if (depth_uses.size() > Thresholds::MAX_TRACKED_IMAGES) {
            depth_uses.clear();
        }
        DepthUse& use = depth_uses[image];
        bool loaded_dropped = false;
        for (std::size_t i = 0; i < use.left.size();) {
            DepthLeft& left = use.left[i];
            if (!RectIntersects(left.rect, area)) {
                i++;
                continue;
            }
            if (!loads && RectContains(area, left.rect)) {
                if (left.pass >= 0 && use.passes[left.pass].unread < 255) {
                    use.passes[left.pass].unread++;
                }
            } else if (!loads && RectCutOff(left.rect, area)) {
                i++;
                continue;
            } else if (left.dropped) {
                // Depth that was not stored is loaded, or partially overwritten without leaving a
                // clean rectangle: not read until a draw actually tests against it.
                loaded_dropped = loaded_dropped || loads;
                i++;
                continue;
            } else {
                ReadDepthLeft(use, left,
                              loads ? "a pass loads it"
                                    : "not read, but a pass overwrites a part of it that leaves no "
                                      "rectangle to follow",
                              passes_begun);
            }
            use.left.erase(use.left.begin() + i);
        }

        s32 pass_index = -1;
        for (u32 i = 0; i < use.num_passes; i++) {
            if (use.passes[i].area == area) {
                pass_index = static_cast<s32>(i);
                break;
            }
        }
        if (pass_index < 0 && use.num_passes < use.passes.size()) {
            use.passes[use.num_passes] = DepthPass{.area = area, .unread = 0};
            pass_index = static_cast<s32>(use.num_passes++);
        }

        const bool may_omit = pass_index >= 0 &&
                              use.passes[pass_index].unread >= Thresholds::UNREAD_TO_TRUST &&
                              passes_begun >= use.trusted_from;
        return BeginResult{
            .pass_index = pass_index,
            .may_omit_store = may_omit,
            .loaded_dropped = loaded_dropped,
        };
    }

    /// Records what a finished pass left behind in `area` (`stored == false` means store omitted).
    void EndPass(u64 image, s32 index, const PassRect& area, bool stored, const char* ended_by,
                 u64 passes_begun) {
        DepthUse& use = depth_uses[image];
        // Any dropped region inside this pass's area that remained unread now belongs to this pass.
        for (std::size_t i = 0; i < use.left.size();) {
            const DepthLeft& left = use.left[i];
            if (!left.dropped || !RectContains(area, left.rect)) {
                i++;
                continue;
            }
            if (left.pass >= 0 && use.passes[left.pass].unread < 255) {
                use.passes[left.pass].unread++;
            }
            use.left.erase(use.left.begin() + i);
        }
        if (use.left.size() == use.left.capacity()) {
            // Evict a stored entry first; only evict a dropped entry if all slots are dropped.
            auto out = std::ranges::find_if(use.left, [](const auto& left) { return !left.dropped; });
            if (out == use.left.end()) {
                out = use.left.begin();
            }
            ReadDepthLeft(use, *out, "not read, but there is no room to follow it", passes_begun);
            use.left.erase(out);
        }
        use.left.push_back(DepthLeft{
            .rect = area,
            .pass = static_cast<s8>(index),
            .dropped = !stored,
            .ended_by = ended_by,
        });
    }

    /// A draw inside an open pass that loaded dropped depth actually tested depth/stencil in
    /// `where`. Returns true if any other dropped regions inside `pass_area` remain untested.
    [[nodiscard]] bool NoteDepthTested(u64 image, const PassRect& pass_area, const PassRect& where,
                                       u64 passes_begun) {
        const auto it = depth_uses.find(image);
        if (it == depth_uses.end()) {
            return false;
        }
        DepthUse& use = it->second;
        bool more = false;
        for (std::size_t i = 0; i < use.left.size();) {
            if (!use.left[i].dropped || !RectIntersects(use.left[i].rect, pass_area)) {
                i++;
                continue;
            }
            if (!RectIntersects(use.left[i].rect, where)) {
                more = true;
                i++;
                continue;
            }
            ReadDepthLeft(use, use.left[i], "a draw of a pass that loaded it tests against it",
                          passes_begun);
            use.left.erase(use.left.begin() + i);
        }
        return more;
    }

    /// External read (copy, blit, conversion, readback) of `image` over `within` (nullptr = all).
    void NoteExternalRead(u64 image, const PassRect* within, const char* by, u64 passes_begun) {
        const auto it = depth_uses.find(image);
        if (it == depth_uses.end()) {
            return;
        }
        DepthUse& use = it->second;
        for (std::size_t i = 0; i < use.left.size();) {
            if (within && !RectIntersects(use.left[i].rect, *within)) {
                i++;
                continue;
            }
            ReadDepthLeft(use, use.left[i], by ? by : "a copy, a blit or a read back", passes_begun);
            use.left.erase(use.left.begin() + i);
        }
    }

    /// Standalone clear outside a pass overwrites earlier left-behind depth unread.
    void NoteCleared(u64 image, const PassRect& area) {
        const auto it = depth_uses.find(image);
        if (it == depth_uses.end()) {
            return;
        }
        DepthUse& use = it->second;
        for (std::size_t i = 0; i < use.left.size();) {
            DepthLeft& left = use.left[i];
            if (!RectIntersects(left.rect, area)) {
                i++;
                continue;
            }
            if (RectContains(area, left.rect)) {
                if (left.pass >= 0 && use.passes[left.pass].unread < 255) {
                    use.passes[left.pass].unread++;
                }
                use.left.erase(use.left.begin() + i);
                continue;
            }
            (void)RectCutOff(left.rect, area);
            i++;
        }
    }

    /// Permanently disables store elision for `image`. Returns true on the first call for `image`.
    bool AlwaysStore(u64 image) {
        DepthUse& use = depth_uses[image];
        if (use.trusted_from != std::numeric_limits<u64>::max()) {
            use.trusted_from = std::numeric_limits<u64>::max();
            return true;
        }
        return false;
    }

    /// Whether any unstored depth region still exists in `image` overlapping `within` (or anywhere).
    [[nodiscard]] bool HasLeftUnstored(u64 image, const PassRect* within = nullptr) const {
        const auto it = depth_uses.find(image);
        if (it == depth_uses.end()) {
            return false;
        }
        return std::ranges::any_of(it->second.left, [within](const DepthLeft& left) {
            return left.dropped && (!within || RectIntersects(left.rect, *within));
        });
    }

    /// Number of dropped-depth read misses recorded for `image` (for diagnostics and tests).
    [[nodiscard]] u8 MissCount(u64 image) const {
        const auto it = depth_uses.find(image);
        return it == depth_uses.end() ? u8{0} : it->second.misses;
    }

    void Reset() {
        depth_uses.clear();
    }

private:
    struct DepthPass {
        PassRect area{};
        u8 unread{};
    };

    struct DepthLeft {
        PassRect rect{};
        s8 pass{-1};
        bool dropped{};
        const char* ended_by{};
    };

    struct DepthUse {
        std::array<DepthPass, Thresholds::MAX_PASSES_PER_IMAGE> passes{};
        u32 num_passes{};
        boost::container::static_vector<DepthLeft, Thresholds::MAX_LEFT_PER_IMAGE> left;
        u64 trusted_from{};
        u8 misses{};
    };

    void ReadDepthLeft(DepthUse& use, const DepthLeft& left, const char* by, u64 passes_begun) {
        if (left.pass >= 0) {
            use.passes[left.pass].unread = 0;
        }
        if (!left.dropped) {
            return;
        }
        const bool for_good = use.misses != 0;
        LOG_WARNING(Render_Vulkan,
                    "Depth of a pass over {}x{} at {},{} was left unstored and is read ({}; the "
                    "pass was ended by {}): none of this image is left out {}",
                    left.rect.width, left.rect.height, left.rect.x, left.rect.y, by,
                    left.ended_by ? left.ended_by : "?",
                    for_good ? std::string{"any more"}
                             : fmt::format("for the next {} passes", Thresholds::PASSES_AFTER_MISS));
        for (DepthPass& known : use.passes) {
            known.unread = 0;
        }
        use.trusted_from = for_good ? std::numeric_limits<u64>::max()
                                    : passes_begun + Thresholds::PASSES_AFTER_MISS;
        if (use.misses < 255) {
            use.misses++;
        }
    }

    std::unordered_map<u64, DepthUse> depth_uses;
};

/**
 * Isolated zero-cost pass-suspension ("comes back") predictor for RenderManager.
 *
 * Tracks targets whose render pass was left for another target and soon resumed by loading its
 * colour attachment with no non-draw commands (`other_work`) in between. Predicts whether it is
 * profitable to suspend (hold) a pass rather than store and reload its tiles, and backs off for
 * `COMES_BACK_BLOCKED_FOR` passes after `MAX_FAILURES` consecutive wasted suspensions.
 */
class PassSuspendPolicy {
public:
    struct Thresholds {
        /// Max passes between leaving a target and loading it again to count as coming back.
        static constexpr u64 COMES_BACK_WITHIN = 64;
        /// How long (in passes) a target remains predicted to come back after last confirmation.
        static constexpr u64 COMES_BACK_FOR = 2000;
        /// Backoff duration (in passes) after MAX_FAILURES consecutive wasted suspensions.
        static constexpr u64 COMES_BACK_BLOCKED_FOR = 4000;
        /// Consecutive wasted suspensions before blocking a target.
        static constexpr u8 MAX_FAILURES = 3;
        /// Ring buffer capacity of tracked target keys.
        static constexpr std::size_t RING_SIZE = 16;
    };

    void NotePassLeft(u64 target, u64 passes_begun) noexcept {
        ComesBack* const entry = Entry(target, true);
        entry->left = true;
        entry->left_at = passes_begun;
        entry->left_work = other_work;
    }

    void NotePassBeginsLoading(u64 target, u64 passes_begun) noexcept {
        ComesBack* const entry = Entry(target, false);
        if (!entry || !entry->left || passes_begun < entry->blocked_until) {
            return;
        }
        if (passes_begun - entry->left_at <= Thresholds::COMES_BACK_WITHIN &&
            other_work == entry->left_work) {
            entry->came_back_at = passes_begun + 1;
        }
        entry->left = false;
    }

    void NotePassWentOn(u64 target, bool went_on, u64 passes_begun) noexcept {
        ComesBack* const entry = Entry(target, false);
        if (!entry) {
            return;
        }
        if (went_on) {
            entry->came_back_at = passes_begun + 1;
            entry->failures = 0;
        } else if (++entry->failures >= Thresholds::MAX_FAILURES) {
            entry->failures = 0;
            entry->came_back_at = 0;
            entry->blocked_until = passes_begun + Thresholds::COMES_BACK_BLOCKED_FOR;
        }
    }

    [[nodiscard]] bool ComesBackTo(u64 target, u64 passes_begun) const noexcept {
        const ComesBack* const entry = FindEntry(target);
        return entry && entry->came_back_at != 0 &&
               passes_begun + 1 - entry->came_back_at <= Thresholds::COMES_BACK_FOR;
    }

    void NoteOtherWork() noexcept {
        other_work++;
    }

    void Reset() noexcept {
        comes_back = {};
        comes_back_next = 0;
        other_work = 0;
    }

private:
    struct ComesBack {
        u64 target{};
        bool left{};
        u64 left_at{};
        u64 left_work{};
        u64 came_back_at{};
        u64 blocked_until{};
        u8 failures{};
    };

    const ComesBack* FindEntry(u64 target) const noexcept {
        for (const ComesBack& entry : comes_back) {
            if (entry.target == target) {
                return &entry;
            }
        }
        return nullptr;
    }

    ComesBack* Entry(u64 target, bool make) noexcept {
        for (ComesBack& entry : comes_back) {
            if (entry.target == target) {
                return &entry;
            }
        }
        if (!make) {
            return nullptr;
        }
        ComesBack& entry = comes_back[comes_back_next++ % comes_back.size()];
        entry = ComesBack{.target = target};
        return &entry;
    }

    std::array<ComesBack, Thresholds::RING_SIZE> comes_back{};
    u32 comes_back_next{};
    u64 other_work{};
};

} // namespace Vulkan
