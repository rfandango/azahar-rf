// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <functional>
#include <boost/container/small_vector.hpp>
#include "common/common_types.h"

namespace VideoCore {

/// What a piece of memory is used as: plain bytes, or a surface with rows of a certain length
/// and pixels of a certain size. Games use the same memory for several surfaces in a frame,
/// and the pixels of one are not an image for another whose rows have another length.
namespace MemoryLayout {
enum Kind : u32 {
    Bytes = 0,   ///< Copies, fills and reads by the game
    Colour = 1,  ///< The colour buffer of a draw, or the source of a display transfer
    Depth = 2,   ///< The depth values of a draw's depth/stencil buffer
    Texture = 3, ///< What a draw samples
    Stencil = 4, ///< The stencil values of a draw's depth/stencil buffer
};
constexpr u32 Make(Kind kind, u32 width, u32 bits_per_pixel) {
    return (kind << 28) | (bits_per_pixel << 16) | width;
}
constexpr Kind KindOf(u32 layout) {
    return static_cast<Kind>(layout >> 28);
}
/// The length of a row and the size of a pixel
constexpr u32 PixelsOf(u32 layout) {
    return layout & 0x0FFFFFFF;
}
} // namespace MemoryLayout

/// A piece of guest memory and what it is used as
struct MemoryRange {
    PAddr start{};
    PAddr end{};
    u32 layout{};

    bool Empty() const {
        return start >= end;
    }
    /// Whether the two share memory
    bool Overlaps(const MemoryRange& other) const {
        return start < other.end && other.start < end;
    }
    /// Whether what is stored as one can be read as the other
    bool SameImage(const MemoryRange& other) const {
        using namespace MemoryLayout;
        if (layout == 0 || other.layout == 0) {
            return true;
        }
        const Kind kind = KindOf(layout);
        const Kind other_kind = KindOf(other.layout);
        if (kind == Texture || other_kind == Texture) {
            // A texture may be laid over colours with rows of another length and still be
            // of use, to average them for one. Over depth or stencil only where the rows line up.
            const Kind drawn_as = kind == Texture ? other_kind : kind;
            return (drawn_as != Depth && drawn_as != Stencil) ||
                   PixelsOf(layout) == PixelsOf(other.layout);
        }
        return layout == other.layout;
    }
    bool operator==(const MemoryRange&) const = default;
};

/// Lines of bytes with gaps between them, as a texture copy writes them: `line` bytes
/// written, `gap` bytes left alone, and so on from `origin` (an image of 240 columns copied
/// into rows of 256). None if `line` is zero.
struct LinePattern {
    PAddr origin{};
    u32 line{};
    u32 gap{};

    /// Whether the lines of the two are the same bytes wherever both have lines
    bool SameLines(const LinePattern& other) const {
        if (line == 0 || line != other.line || gap != other.gap) {
            return false;
        }
        const PAddr apart = origin > other.origin ? origin - other.origin : other.origin - origin;
        return apart % (line + gap) == 0;
    }
    bool operator==(const LinePattern&) const = default;
};

/// Takes the memory of `range` out of `pieces`, each of which has its range where `range_of` says.
/// When `same_layout_only` is true, only pieces with the exact same `layout` as `range` are cut.
template <typename Pieces, typename Projection>
void CutOutRange(Pieces& pieces, const MemoryRange& range, Projection range_of,
                 bool same_layout_only = false) {
    for (auto it = pieces.begin(); it != pieces.end();) {
        const MemoryRange& cur = std::invoke(range_of, *it);
        if (!cur.Overlaps(range) || (same_layout_only && cur.layout != range.layout)) {
            ++it;
            continue;
        }
        const auto old = *it;
        const MemoryRange& was = std::invoke(range_of, old);
        if (was.start < range.start && was.end > range.end) {
            // Cut out of the middle
            std::invoke(range_of, *it).end = range.start;
            auto rest = old;
            std::invoke(range_of, rest).start = range.end;
            it = pieces.insert(it + 1, rest);
            ++it;
        } else if (was.start < range.start) {
            std::invoke(range_of, *it).end = range.start;
            ++it;
        } else if (was.end > range.end) {
            std::invoke(range_of, *it).start = range.end;
            ++it;
        } else {
            it = pieces.erase(it);
        }
    }
}

/// Pieces of guest memory, kept sorted and merged per layout
class MemoryRanges {
public:
    bool Empty() const {
        return ranges.empty() && gaps.empty();
    }
    std::size_t Size() const {
        return ranges.size() + gaps.size();
    }
    /// Whether any of them shares memory with the range and can be read as it
    bool Intersects(const MemoryRange& range) const;
    /// The same for what a copy writes into the range in lines: of a piece of which only the
    /// gaps between such lines are left (RemoveLines), a copy with the same lines touches
    /// nothing
    bool IntersectsLines(const MemoryRange& range, const LinePattern& lines) const;
    /// The range from the first to the last byte it has in common with those that can be
    /// read as it; empty if there is none
    MemoryRange Hull(const MemoryRange& range) const;
    void Add(MemoryRange range);
    /// Takes the memory of the range out, whatever it is laid out as
    void Remove(const MemoryRange& range);
    /// Takes the memory of the range out for pieces with the exact same layout only (e.g.
    /// overwriting depth values without touching stencil, raw bytes, or texture reads)
    void RemoveLayout(const MemoryRange& range);
    /// Takes the lines out of the memory of the range, which is what a copy with gaps
    /// replaces: what the pieces hold of the range is left for the gaps alone.
    void RemoveLines(const MemoryRange& range, const LinePattern& lines);
    void Clear() {
        ranges.clear();
        gaps.clear();
    }
    /// Each piece in turn, those of which only gaps are left among them
    template <typename Function>
    void ForEach(Function&& function) const {
        for (const MemoryRange& range : ranges) {
            function(range);
        }
        for (const Gaps& piece : gaps) {
            function(piece.range);
        }
    }
    bool operator==(const MemoryRanges&) const = default;

private:
    /// A piece of which the gaps between the lines are all that is left
    struct Gaps {
        MemoryRange range;
        LinePattern lines;
        bool operator==(const Gaps&) const = default;
    };
    /// Cap on strided line-gap pieces tracked per MemoryRanges before coarsening to whole ranges.
    static constexpr std::size_t MAX_GAPS = 16;
    void SortGaps();

    boost::container::small_vector<MemoryRange, 16> ranges;
    /// Sorted, and merged per layout and lines, so that the same pieces are the same value
    boost::container::small_vector<Gaps, 4> gaps;
};

} // namespace VideoCore
