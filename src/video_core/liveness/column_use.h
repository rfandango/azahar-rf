// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include "common/common_types.h"
#include "video_core/liveness/memory_ranges.h"

namespace VideoCore {

/**
 * Isolated zero-cost column-usage and shared-depth trackers for FrameLiveness (Phase 2 C-3).
 *
 * - `ColumnUseTracker`: Tracks how many columns of a colour or depth buffer draws actually reach
 *   (games draw a 240-column screen into a 256-wide buffer; a draw spanning the in-use columns
 *   replaces what the buffer held). Invalidates when non-draw writes or conflicting layouts touch
 *   the range.
 * - `DepthUseTracker`: Tracks whether a depth buffer has been paired with more than one colour
 *   buffer within `SHARED_FOR` frames.
 *
 * Pure C++ with no Pica register or GPU dependencies so it can be unit-tested headlessly.
 */
class ColumnUseTracker {
public:
    struct Thresholds {
        /// Frames per column-usage measurement stretch before rolling `now` into `before`.
        static constexpr u32 COLUMN_STRETCH = 64;
    };

    struct DrawKey {
        PAddr colour{};
        PAddr depth{};
        u32 size{};
        u32 formats{};
        u32 right{};
        u32 frame{};
        bool operator==(const DrawKey&) const = default;
    };

    /// Records how far a draw reaches into its colour/depth buffers. Returns false if the draw
    /// matches the immediately preceding draw (fast-path dedup).
    bool NoteDraw(const DrawKey& draw, const MemoryRange& colour_buffer,
                  const MemoryRange& depth_buffer) noexcept {
        if (draw == last_draw) {
            return false;
        }
        last_draw = draw;

        if (!colour_buffer.Empty()) {
            TrackBuffer(colour_buffer, draw.right, draw.frame);
        }
        if (!depth_buffer.Empty()) {
            TrackBuffer(depth_buffer, draw.right, draw.frame);
        }
        return true;
    }

    /// Marks overlapping column-use records as whole-written (e.g. by a transfer, fill, or
    /// differently laid-out surface) at `frame`.
    void NoteWholeWrite(const MemoryRange& range, u32 frame, PAddr except_start = 0) noexcept {
        for (ColumnUse& use : uses) {
            if (use.buffer.Overlaps(range) &&
                (except_start == 0 || use.buffer.start != except_start ||
                 use.buffer.layout != range.layout)) {
                use.whole_frame = frame;
            }
        }
    }

    /// Whether a viewport `[viewport_left, viewport_right]` spans all columns in use of the buffer
    /// `(addr, layout)` at `frame`.
    [[nodiscard]] bool ViewportSpansColumnsInUse(PAddr addr, u32 layout, s32 viewport_left,
                                                 f32 viewport_right, u32 frame) const noexcept {
        const auto use = std::ranges::find_if(uses, [&](const ColumnUse& known) {
            return known.buffer.start == addr && known.buffer.layout == layout;
        });
        return use != uses.end() && use->before != 0 &&
               frame - use->whole_frame > Thresholds::COLUMN_STRETCH && viewport_left <= 0 &&
               viewport_right >= static_cast<f32>(std::max(use->now, use->before));
    }

    void Clear() noexcept {
        uses = {};
        last_draw = {};
    }

private:
    void TrackBuffer(const MemoryRange& buffer, u32 right, u32 frame) noexcept {
        ColumnUse* use = nullptr;
        for (ColumnUse& known : uses) {
            if (known.buffer.start == buffer.start && known.buffer.layout == buffer.layout) {
                use = &known;
            }
        }
        // The same memory as a surface with other rows or layout: its columns are not those of this one.
        NoteWholeWrite(buffer, frame, use != nullptr ? buffer.start : 0);
        const u32 stretch = frame / Thresholds::COLUMN_STRETCH;
        if (use == nullptr) {
            use = &*std::ranges::min_element(uses, {}, &ColumnUse::last_frame);
            *use = ColumnUse{.buffer = buffer, .stretch = stretch, .whole_frame = frame};
        }
        if (use->stretch != stretch) {
            use->before = use->stretch + 1 == stretch ? use->now : 0;
            use->now = 0;
            use->stretch = stretch;
        }
        use->buffer.end = std::max(use->buffer.end, buffer.end);
        use->now = std::max(use->now, right);
        use->last_frame = frame;
    }

    struct ColumnUse {
        MemoryRange buffer;
        u32 now{};
        u32 before{};
        u32 stretch{};
        u32 whole_frame{};
        u32 last_frame{};
    };

    std::array<ColumnUse, 12> uses{};
    DrawKey last_draw{};
};

class DepthUseTracker {
public:
    struct Thresholds {
        /// Frames after the last change of colour partner that a depth buffer counts as shared.
        static constexpr u32 SHARED_FOR = 8;
    };

    /// Records a `(depth, colour)` pairing at `frame` and returns whether `depth` has been shared
    /// across multiple colour buffers within `SHARED_FOR` frames.
    [[nodiscard]] bool NotePairing(PAddr depth, PAddr colour, u32 frame) noexcept {
        if (depth == 0 || colour == 0) {
            return false;
        }
        DepthUse* use = nullptr;
        for (DepthUse& known : uses) {
            if (known.depth == depth) {
                use = &known;
            }
        }
        if (use == nullptr) {
            use = &uses[next++ % uses.size()];
            *use = DepthUse{.depth = depth, .colour = colour};
            return false;
        }
        if (use->colour != colour) {
            use->colour = colour;
            use->changed_frame = frame;
            use->shared = true;
        }
        return use->shared && frame - use->changed_frame <= Thresholds::SHARED_FOR;
    }

    void Clear() noexcept {
        uses = {};
        next = 0;
    }

private:
    struct DepthUse {
        PAddr depth{};
        PAddr colour{};
        u32 changed_frame{};
        bool shared{};
    };

    std::array<DepthUse, 4> uses{};
    u32 next{};
};

} // namespace VideoCore
