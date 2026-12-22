// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <functional>
#include <tuple>
#include "video_core/liveness/memory_ranges.h"

namespace VideoCore {

bool MemoryRanges::Intersects(const MemoryRange& range) const {
    return std::ranges::any_of(ranges,
                               [&range](const MemoryRange& other) {
                                   return other.Overlaps(range) && other.SameImage(range);
                               }) ||
           std::ranges::any_of(gaps, [&range](const Gaps& piece) {
               return piece.range.Overlaps(range) && piece.range.SameImage(range);
           });
}

bool MemoryRanges::IntersectsLines(const MemoryRange& range, const LinePattern& lines) const {
    return std::ranges::any_of(ranges,
                               [&range](const MemoryRange& other) {
                                   return other.Overlaps(range) && other.SameImage(range);
                               }) ||
           std::ranges::any_of(gaps, [&range, &lines](const Gaps& piece) {
               return piece.range.Overlaps(range) && piece.range.SameImage(range) &&
                      !piece.lines.SameLines(lines);
           });
}

MemoryRange MemoryRanges::Hull(const MemoryRange& range) const {
    MemoryRange hull{};
    const auto take = [&hull, &range](const MemoryRange& other) {
        if (!other.Overlaps(range) || !other.SameImage(range)) {
            return;
        }
        const PAddr start = std::max(other.start, range.start);
        const PAddr end = std::min(other.end, range.end);
        if (hull.Empty()) {
            hull = {start, end, range.layout};
        } else {
            hull.start = std::min(hull.start, start);
            hull.end = std::max(hull.end, end);
        }
    };
    for (const MemoryRange& other : ranges) {
        take(other);
    }
    for (const Gaps& piece : gaps) {
        take(piece.range);
    }
    return hull;
}

void MemoryRanges::Add(MemoryRange range) {
    if (range.Empty()) {
        return;
    }
    // Sorted by layout, then by where they start. Everything of its layout that it overlaps or
    // touches becomes one with it.
    const auto first = std::ranges::find_if(ranges, [&range](const MemoryRange& other) {
        return other.layout > range.layout ||
               (other.layout == range.layout && other.end >= range.start);
    });
    auto last = first;
    while (last != ranges.end() && last->layout == range.layout && last->start <= range.end) {
        range.start = std::min(range.start, last->start);
        range.end = std::max(range.end, last->end);
        ++last;
    }
    if (first == last) {
        ranges.insert(first, range);
    } else {
        *first = range;
        ranges.erase(first + 1, last);
    }
}

void MemoryRanges::Remove(const MemoryRange& range) {
    if (range.Empty()) {
        return;
    }
    CutOutRange(ranges, range, std::identity{});
    if (!gaps.empty()) {
        CutOutRange(gaps, range, &Gaps::range);
        SortGaps();
    }
}

void MemoryRanges::RemoveLayout(const MemoryRange& range) {
    if (range.Empty()) {
        return;
    }
    CutOutRange(ranges, range, std::identity{}, true);
    if (!gaps.empty()) {
        CutOutRange(gaps, range, &Gaps::range, true);
        SortGaps();
    }
}

void MemoryRanges::SortGaps() {
    std::ranges::sort(gaps, [](const Gaps& a, const Gaps& b) {
        return std::tie(a.range.start, a.range.end, a.range.layout, a.lines.origin, a.lines.line,
                        a.lines.gap) < std::tie(b.range.start, b.range.end, b.range.layout,
                                                b.lines.origin, b.lines.line, b.lines.gap);
    });
}

void MemoryRanges::RemoveLines(const MemoryRange& range, const LinePattern& lines) {
    if (range.Empty() || lines.line == 0) {
        return;
    }
    boost::container::small_vector<Gaps, 4> left;
    for (const MemoryRange& other : ranges) {
        if (other.Overlaps(range)) {
            left.push_back(Gaps{
                {std::max(other.start, range.start), std::min(other.end, range.end), other.layout},
                lines});
        }
    }
    if (left.empty() || gaps.size() + left.size() > MAX_GAPS) {
        return;
    }
    CutOutRange(ranges, range, std::identity{});
    for (Gaps piece : left) {
        // With what is there of its layout and its lines that it overlaps or touches it
        // becomes one, as ranges do
        for (auto it = gaps.begin(); it != gaps.end();) {
            if (it->range.layout == piece.range.layout && it->lines == piece.lines &&
                it->range.start <= piece.range.end && piece.range.start <= it->range.end) {
                piece.range.start = std::min(piece.range.start, it->range.start);
                piece.range.end = std::max(piece.range.end, it->range.end);
                it = gaps.erase(it);
            } else {
                ++it;
            }
        }
        gaps.push_back(piece);
    }
    SortGaps();
}

} // namespace VideoCore
