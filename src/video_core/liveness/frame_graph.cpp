// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <cmath>
#include <limits>
#include "common/alignment.h"
#include "video_core/liveness/frame_graph.h"

namespace VideoCore {

u64 LivenessGraphSolver::HashSteps(std::span<const LivenessStep> steps) noexcept {
    u64 hash = steps.size();
    for (const LivenessStep& step : steps) {
        hash = MixHash(hash, step.key ^ (step.shown ? 1 : 0));
        hash = MixHash(hash, (static_cast<u64>(step.writes[0].start) << 32) | step.writes[0].end);
    }
    return hash;
}

MemoryRange LivenessGraphSolver::RowsOf(const LivenessStep& step, u32 buffer, u32 first,
                                        u32 last) noexcept {
    return {step.buffer_start[buffer] + first * step.row_bytes[buffer],
            step.buffer_start[buffer] + last * step.row_bytes[buffer], step.buffer_layout[buffer]};
}

bool LivenessGraphSolver::NeededRows(const LivenessStep& step, const MemoryRanges& live, u32& first,
                                     u32& last) noexcept {
    if (step.shown) {
        first = step.first_row;
        last = step.last_row;
        return true;
    }
    first = std::numeric_limits<u32>::max();
    last = 0;
    for (u32 buffer = 0; buffer < step.writes.size(); buffer++) {
        const MemoryRange hull = live.Hull(step.writes[buffer]);
        if (hull.Empty()) {
            continue;
        }
        const u32 bytes = step.row_bytes[buffer];
        first = std::min(first, (hull.start - step.buffer_start[buffer]) / bytes);
        last = std::max(last, (hull.end - step.buffer_start[buffer] + bytes - 1) / bytes);
    }
    if (last <= first) {
        return false;
    }
    first = std::max(Common::AlignDown(first, Thresholds::TILE_ROWS), step.first_row);
    last = std::min(Common::AlignUp(last, Thresholds::TILE_ROWS), step.last_row);
    return last > first;
}

bool LivenessGraphSolver::TransferRows(const LivenessStep& step, const MemoryRanges& live,
                                       std::span<const LivenessShownPlace> shown_places,
                                       bool images, u32& first, u32& last) noexcept {
    if (images && step.is_image) {
        first = step.first_row;
        last = step.last_row;
        return true;
    }
    MemoryRange wanted = live.Hull(step.writes[0]);
    if (!images && step.shown) {
        for (const LivenessShownPlace& place : shown_places) {
            if (!place.range.Overlaps(step.writes[0])) {
                continue;
            }
            const PAddr start = std::max(place.range.start, step.writes[0].start);
            const PAddr end = std::min(place.range.end, step.writes[0].end);
            if (wanted.Empty()) {
                wanted = MemoryRange{start, end};
            } else {
                wanted.start = std::min(wanted.start, start);
                wanted.end = std::max(wanted.end, end);
            }
        }
    }
    if (wanted.Empty()) {
        return false;
    }
    const u32 bytes = step.row_bytes[0];
    first = std::max(
        Common::AlignDown((wanted.start - step.buffer_start[0]) / bytes, Thresholds::TILE_ROWS),
        step.first_row);
    last = std::min(Common::AlignUp((wanted.end - step.buffer_start[0] + bytes - 1) / bytes,
                                    Thresholds::TILE_ROWS),
                    step.last_row);
    return last > first;
}

void LivenessGraphSolver::AddReadsFor(const LivenessStep& step, u32 first, u32 last,
                                      MemoryRanges& live) {
    for (std::size_t index = 0; index < step.reads.size(); index++) {
        const MemoryRange& read = step.reads[index];
        const LivenessLink link = index < step.links.size() ? step.links[index] : LivenessLink{};
        switch (link.how) {
        case LivenessLink::How::Rows:
            live.Add(RowsOf(step, link.buffer, first, last));
            break;
        case LivenessLink::How::Mapped: {
            const f32 one_end = link.scale * static_cast<f32>(first) + link.offset;
            const f32 other_end = link.scale * static_cast<f32>(last) + link.offset;
            const f32 rows = static_cast<f32>(link.rows);
            const f32 low = std::min(one_end, other_end) + Thresholds::ROW_SLACK;
            const f32 high = std::max(one_end, other_end) - Thresholds::ROW_SLACK;
            const auto add = [&live, &read, &link, rows](f32 from, f32 to) {
                const u32 low_row = Common::AlignDown(
                    static_cast<u32>(std::floor(std::clamp(from, 0.f, rows))),
                    Thresholds::TILE_ROWS);
                const u32 high_row = std::min(
                    link.rows,
                    Common::AlignUp(static_cast<u32>(std::ceil(std::clamp(to, 0.f, rows))),
                                    Thresholds::TILE_ROWS));
                if (high_row > low_row) {
                    live.Add(
                        MemoryRange{read.start + low_row * link.row_bytes,
                                    std::min(read.end, read.start + high_row * link.row_bytes),
                                    read.layout});
                }
            };
            if (link.edge == LivenessLink::Edge::Stops) {
                add(std::min(low, rows - 1.f), std::max(high, 1.f));
                break;
            }
            if (link.PastEdge(first, last)) {
                if (low < -rows || high > 2.f * rows) {
                    live.Add(read);
                    break;
                }
                const bool mirrors = link.edge == LivenessLink::Edge::Mirrors;
                if (low < 0.f) {
                    mirrors ? add(0.f, -low) : add(rows + low, rows);
                }
                if (high > rows) {
                    mirrors ? add(2.f * rows - high, rows) : add(0.f, high - rows);
                }
            }
            add(low, high);
            break;
        }
        default:
            live.Add(read);
            break;
        }
    }
}

bool LivenessGraphSolver::StaleRows(const LivenessStep& step, const MemoryRanges& stale, u32& first,
                                    u32& last, const MemoryRange*& stale_read) noexcept {
    first = std::numeric_limits<u32>::max();
    last = 0;
    for (std::size_t index = 0; index < step.reads.size(); index++) {
        const MemoryRange& read = step.reads[index];
        const MemoryRange hull = stale.Hull(read);
        if (hull.Empty()) {
            continue;
        }
        const LivenessLink link = index < step.links.size() ? step.links[index] : LivenessLink{};
        u32 from = step.first_row;
        u32 to = step.last_row;
        if (link.how == LivenessLink::How::Rows) {
            const u32 bytes = step.row_bytes[link.buffer];
            const PAddr start = step.buffer_start[link.buffer];
            from = Common::AlignDown((hull.start - start) / bytes, Thresholds::TILE_ROWS);
            to = Common::AlignUp((hull.end - start + bytes - 1) / bytes, Thresholds::TILE_ROWS);
        } else if (link.how == LivenessLink::How::Mapped) {
            const f32 rows = static_cast<f32>(link.rows);
            const f32 texture_from = static_cast<f32>((hull.start - read.start) / link.row_bytes);
            const f32 texture_to =
                static_cast<f32>((hull.end - read.start + link.row_bytes - 1) / link.row_bytes);
            const f32 most = static_cast<f32>(step.last_row);
            from = step.last_row;
            to = step.first_row;
            const auto take = [&link, &step, &from, &to, most](f32 from_row, f32 to_row) {
                const f32 one_end = (from_row - link.offset) / link.scale;
                const f32 other_end = (to_row - link.offset) / link.scale;
                const f32 low =
                    std::clamp(std::min(one_end, other_end) + Thresholds::ROW_SLACK, 0.f, most);
                const f32 high =
                    std::clamp(std::max(one_end, other_end) - Thresholds::ROW_SLACK, 0.f, most);
                const u32 low_row = std::max(
                    Common::AlignDown(static_cast<u32>(std::floor(low)), Thresholds::TILE_ROWS),
                    step.first_row);
                const u32 high_row = std::min(
                    Common::AlignUp(static_cast<u32>(std::ceil(high)), Thresholds::TILE_ROWS),
                    step.last_row);
                if (high_row > low_row) {
                    from = std::min(from, low_row);
                    to = std::max(to, high_row);
                }
            };
            if (link.edge == LivenessLink::Edge::Stops) {
                constexpr f32 FAR_AWAY = 1e9f;
                take(texture_from <= 0.f ? -FAR_AWAY : texture_from,
                     texture_to >= rows ? FAR_AWAY : texture_to);
            } else if (!link.PastEdge(step.first_row, step.last_row)) {
                take(texture_from, texture_to);
            } else {
                const f32 one_end = link.scale * static_cast<f32>(step.first_row) + link.offset;
                const f32 other_end = link.scale * static_cast<f32>(step.last_row) + link.offset;
                if (std::min(one_end, other_end) < -rows ||
                    std::max(one_end, other_end) > 2.f * rows) {
                    from = step.first_row;
                    to = step.last_row;
                } else {
                    const bool mirrors = link.edge == LivenessLink::Edge::Mirrors;
                    const f32 below_from = mirrors ? -texture_to : texture_from - rows;
                    const f32 below_to = mirrors ? -texture_from : texture_to - rows;
                    const f32 above_from = mirrors ? 2.f * rows - texture_to : texture_from + rows;
                    const f32 above_to = mirrors ? 2.f * rows - texture_from : texture_to + rows;
                    take(texture_from, texture_to);
                    if (below_from < -1.f) {
                        take(below_from, std::min(below_to, -1.f));
                    }
                    if (above_to > rows + 1.f) {
                        take(std::max(above_from, rows + 1.f), above_to);
                    }
                }
            }
        }
        from = std::max(from, step.first_row);
        to = std::min(to, step.last_row);
        if (to <= from) {
            continue;
        }
        first = std::min(first, from);
        last = std::max(last, to);
        stale_read = &read;
    }
    return last > first;
}

bool LivenessGraphSolver::IsCopy(const LivenessStep& step) noexcept {
    if (step.kind != LivenessKind::Draw) {
        return step.kind == LivenessKind::Copy || step.kind == LivenessKind::Transfer;
    }
    const u32 row_pixels = step.buffer_layout[0] & 0xFFFF;
    return !step.writes[0].Empty() &&
           (step.last_row - step.first_row) * row_pixels >= Thresholds::SCREEN_PIXELS &&
           std::ranges::any_of(step.links, [](const LivenessLink& link) {
               return link.how != LivenessLink::How::Rows;
           });
}

bool LivenessGraphSolver::GoBack(const std::vector<LivenessStep>& previous,
                                 const std::vector<LivenessStep>& current,
                                 std::span<const LivenessShownPlace> shown_places, bool images,
                                 std::vector<bool>& found) {
    const std::size_t total = previous.size() + current.size();
    found.assign(total, false);
    MemoryRanges live;
    for (int round = 0; round < Thresholds::MAX_ROUNDS; round++) {
        const MemoryRanges at_end = live;
        for (std::size_t index = total; index-- > 0;) {
            const LivenessStep& step = StepAt(previous, current, index);
            if (step.last_row != 0) {
                u32 first = 0;
                u32 last = 0;
                found[index] =
                    step.kind == LivenessKind::Transfer
                        ? TransferRows(step, live, shown_places, images, first, last)
                        : NeededRows(step, live, first, last);
                if (!found[index]) {
                    continue;
                }
                if (step.replaces) {
                    live.Remove(step.writes[0]);
                }
                if (step.replaces_depth && step.replaces_stencil) {
                    live.Remove(step.writes[1]);
                } else {
                    if (step.replaces_depth) {
                        live.RemoveLayout(step.writes[1]);
                    }
                    if (step.replaces_stencil) {
                        live.RemoveLayout(step.writes[2]);
                    }
                }
                AddReadsFor(step, first, last, live);
                continue;
            }
            const bool in_lines = step.lines.line != 0;
            found[index] = (images ? step.is_image : step.shown) ||
                           (in_lines ? live.IntersectsLines(step.writes[0], step.lines)
                                     : live.Intersects(step.writes[0])) ||
                           live.Intersects(step.writes[1]) || live.Intersects(step.writes[2]);
            if (!found[index]) {
                continue;
            }
            if (step.replaces) {
                live.Remove(step.writes[0]);
            } else if (in_lines) {
                live.RemoveLines(step.writes[0], step.lines);
            }
            for (const MemoryRange& read : step.reads) {
                live.Add(read);
            }
        }
        if (live == at_end) {
            return true;
        }
    }
    return false;
}

bool LivenessGraphSolver::IsFilledAgain(const std::vector<LivenessStep>& previous,
                                        const std::vector<LivenessStep>& current,
                                        std::size_t index) noexcept {
    const MemoryRange& filled = StepAt(previous, current, index).writes[0];
    const std::size_t total = previous.size() + current.size();
    for (std::size_t after = 1; after <= current.size(); after++) {
        const std::size_t next = index + after;
        const LivenessStep& step =
            StepAt(previous, current, next < total ? next : next - current.size());
        if (step.kind != LivenessKind::Fill) {
            return false;
        }
        if (step.writes[0].start <= filled.start && step.writes[0].end >= filled.end) {
            return true;
        }
    }
    return false;
}

void LivenessGraphSolver::KeepForLater(const std::vector<LivenessStep>& previous,
                                       const std::vector<LivenessStep>& current) {
    const std::size_t total = needed.size();
    for_later.assign(total, false);
    MemoryRanges unseen;
    for (int round = 0; round < 2; round++) {
        for (std::size_t index = 0; index < total; index++) {
            const LivenessStep& step = StepAt(previous, current, index);
            if (!needed[index] &&
                (in_image[index] ||
                 std::ranges::any_of(step.reads, [&unseen](const MemoryRange& read) {
                     return unseen.Intersects(read);
                 }))) {
                for_later[index] = false;
                for (const MemoryRange& write : step.writes) {
                    unseen.Add(write);
                }
                continue;
            }
            for_later[index] = !needed[index];
            if (step.renews) {
                unseen.Remove(step.writes[0]);
            }
            if (step.replaces_depth && step.replaces_stencil) {
                unseen.Remove(step.writes[1]);
            } else {
                if (step.replaces_depth) {
                    unseen.RemoveLayout(step.writes[1]);
                }
                if (step.replaces_stencil) {
                    unseen.RemoveLayout(step.writes[2]);
                }
            }
        }
    }
    MemoryRanges read_later;
    for (std::size_t index = 0; index < total; index++) {
        const LivenessStep& step = StepAt(previous, current, index);
        if (!for_later[index] || IsCopy(step)) {
            continue;
        }
        if (step.kind == LivenessKind::Fill && IsFilledAgain(previous, current, index)) {
            for_later[index] = false;
            continue;
        }
        for (const MemoryRange& read : step.reads) {
            read_later.Add(read);
        }
    }
    for (bool again = true; again;) {
        again = false;
        for (std::size_t index = 0; index < total; index++) {
            const LivenessStep& step = StepAt(previous, current, index);
            if (!for_later[index] || needed[index] || !IsCopy(step) ||
                !read_later.Intersects(step.writes[0])) {
                continue;
            }
            needed[index] = true;
            again = true;
            for (const MemoryRange& read : step.reads) {
                read_later.Add(read);
            }
        }
    }
    for (std::size_t index = 0; index < total; index++) {
        if (for_later[index] && IsCopy(StepAt(previous, current, index))) {
            for_later[index] = needed[index];
        } else if (for_later[index]) {
            needed[index] = true;
        }
    }
}

LivenessGraphSolver::SolveResult LivenessGraphSolver::Solve(
    const std::vector<LivenessStep>& previous, u64 previous_hash,
    const std::vector<LivenessStep>& current, u64 current_hash,
    std::span<const LivenessShownPlace> shown_places) {
    for (const KeptLook& kept : kept_looks) {
        if (!kept.valid || kept.after_hash != current_hash || kept.before_hash != previous_hash ||
            kept.before != previous || kept.after != current) {
            continue;
        }
        looks_repeated++;
        looks_in_a_row = 0;
        needed = kept.needed;
        return SolveResult{
            .converged = true,
            .from_cache = true,
            .outcomes = kept.outcome,
            .needed = &needed,
        };
    }

    looks_made++;
    looks_in_a_row = std::min<u32>(looks_in_a_row + 1, 1u << 20);
    const bool keep = previous.size() <= Thresholds::MOST_KEPT_STEPS &&
                      current.size() <= Thresholds::MOST_KEPT_STEPS &&
                      (looks_in_a_row <= Thresholds::KEEP_ALWAYS_UP_TO ||
                       looks_in_a_row % Thresholds::KEEP_STRIDE_AFTER == 0);

    if (!GoBack(previous, current, shown_places, false, needed) ||
        !GoBack(previous, current, shown_places, true, in_image)) {
        return SolveResult{.converged = false, .from_cache = false, .outcomes = {}, .needed = nullptr};
    }
    KeepForLater(previous, current);

    const std::size_t total = previous.size() + current.size();
    last_outcomes.clear();
    outcome_index.clear();
    for (std::size_t index = 0; index < total; index++) {
        const u64 key = StepAt(previous, current, index).key;
        const auto [it, inserted] = outcome_index.try_emplace(key, last_outcomes.size());
        if (inserted) {
            last_outcomes.push_back(LivenessOutcome{
                .key = key,
                .needed = needed[index],
                .kept_for_later = for_later[index],
            });
        } else {
            LivenessOutcome& out = last_outcomes[it->second];
            out.needed = out.needed || needed[index];
            out.kept_for_later = out.kept_for_later || for_later[index];
        }
    }

    if (keep) {
        KeptLook& kept = kept_looks[kept_next++ % Thresholds::KEPT_LOOKS];
        kept.before = previous;
        kept.after = current;
        kept.before_hash = previous_hash;
        kept.after_hash = current_hash;
        kept.needed = needed;
        kept.outcome = last_outcomes;
        kept.valid = true;
    }

    return SolveResult{
        .converged = true,
        .from_cache = false,
        .outcomes = last_outcomes,
        .needed = &needed,
    };
}

void LivenessGraphSolver::Reset() {
    needed.clear();
    in_image.clear();
    for_later.clear();
    last_outcomes.clear();
    outcome_index.clear();
    for (KeptLook& kept : kept_looks) {
        kept.valid = false;
    }
    kept_next = 0;
    looks_in_a_row = 0;
}

} // namespace VideoCore
