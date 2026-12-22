// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Diagnostic explanation and outline logging for FrameLiveness (split from frame_liveness.cpp).

#include <algorithm>
#include <array>
#include <string>
#include <vector>
#include "common/logging/log.h"
#include "common/trace_markers.h"
#include "video_core/frame_liveness.h"

namespace VideoCore {

void FrameLiveness::Explain() const {
    // The look once more, with who reads what kept beside what is read
    struct Wanted {
        MemoryRange range;
        std::size_t reader;
    };
    static constexpr std::array<const char*, static_cast<std::size_t>(Kind::Count)> names{
        "draw", "copy", "transfer", "fill", "read by the game"};
    const std::size_t total = previous.size() + current.size();
    constexpr bool lines_replace = true;
    const auto describe = [this](std::size_t index) {
        const Step& step = StepAt(index);
        std::string text = fmt::format("#{} {}", index, names[static_cast<std::size_t>(step.kind)]);
        if (!step.writes[0].Empty()) {
            text += fmt::format(" into {:08X}-{:08X}", step.writes[0].start, step.writes[0].end);
        }
        if (!step.writes[1].Empty()) {
            text += fmt::format(" and {:08X}-{:08X}", step.writes[1].start, step.writes[1].end);
        }
        if (step.last_row != 0) {
            text += fmt::format(" rows {}-{}", step.first_row, step.last_row);
        }
        return text;
    };
    MemoryRanges live;
    std::vector<Wanted> who;
    std::vector<std::string> lines;
    for (int round = 0; round < LivenessGraphSolver::Thresholds::MAX_ROUNDS; round++) {
        const MemoryRanges at_end = live;
        lines.clear();
        std::vector<u64> told;
        for (std::size_t index = total; index-- > 0;) {
            const Step& step = StepAt(index);
            // Who reads what it writes: the step nearest after it that does
            const Wanted* reader = nullptr;
            for (const Wanted& wanted : who) {
                for (const MemoryRange& write : step.writes) {
                    if (!write.Empty() && wanted.range.Overlaps(write) &&
                        wanted.range.SameImage(write) &&
                        (reader == nullptr || wanted.reader < reader->reader)) {
                        reader = &wanted;
                    }
                }
            }
            bool found = false;
            u32 first = 0;
            u32 last = 0;
            MemoryRanges reads;
            if (step.last_row != 0) {
                found = step.kind == Kind::Transfer
                            ? LivenessGraphSolver::TransferRows(step, live, shown_places, false,
                                                                first, last)
                            : LivenessGraphSolver::NeededRows(step, live, first, last);
                if (found) {
                    LivenessGraphSolver::AddReadsFor(step, first, last, reads);
                }
            } else {
                const bool in_lines = lines_replace && step.lines.line != 0;
                found = step.shown ||
                        (in_lines ? live.IntersectsLines(step.writes[0], step.lines)
                                  : live.Intersects(step.writes[0])) ||
                        live.Intersects(step.writes[1]) || live.Intersects(step.writes[2]);
                if (found) {
                    for (const MemoryRange& read : step.reads) {
                        reads.Add(read);
                    }
                }
            }
            if (index >= previous.size() && std::ranges::find(told, step.key) == told.end()) {
                told.push_back(step.key);
                std::string line = describe(index);
                if (!found) {
                    line += ": not needed";
                } else {
                    line += step.last_row != 0 ? fmt::format(": needed for rows {}-{}", first, last)
                                               : std::string{": needed"};
                    if (reader != nullptr) {
                        line += fmt::format(", read at {:08X}-{:08X} (layout {:X}) by {}",
                                            reader->range.start, reader->range.end,
                                            reader->range.layout, describe(reader->reader));
                    } else if (step.shown) {
                        line += ", on display";
                    }
                }
                lines.push_back(std::move(line));
            }
            if (!found) {
                continue;
            }
            const auto forget = [&who](const MemoryRange& range, bool same_layout_only = false) {
                CutOutRange(who, range, &Wanted::range, same_layout_only);
            };
            if (step.replaces) {
                live.Remove(step.writes[0]);
                forget(step.writes[0]);
            } else if (step.last_row == 0 && lines_replace && step.lines.line != 0) {
                live.RemoveLines(step.writes[0], step.lines);
            }
            if (step.last_row != 0) {
                if (step.replaces_depth && step.replaces_stencil) {
                    live.Remove(step.writes[1]);
                    forget(step.writes[1]);
                } else {
                    if (step.replaces_depth) {
                        live.RemoveLayout(step.writes[1]);
                        forget(step.writes[1], true);
                    }
                    if (step.replaces_stencil) {
                        live.RemoveLayout(step.writes[2]);
                        forget(step.writes[2], true);
                    }
                }
            }
            reads.ForEach([&](const MemoryRange& read) {
                live.Add(read);
                who.push_back(Wanted{read, index});
            });
        }
        if (live == at_end) {
            break;
        }
    }
    LOG_INFO(HW_GPU, "Unseen work, the last frame's {} steps by kind, last to first ({} kinds):",
             current.size(), lines.size());
    for (const std::string& line : lines) {
        LOG_INFO(HW_GPU, "Unseen work:   {}", line);
    }
}

#ifdef CITRA_ENABLE_TRACE_MARKERS
void FrameLiveness::NoteDifference() {
    difference_steps = {static_cast<u32>(previous.size()), static_cast<u32>(current.size())};
    difference_index = 0;
    difference_kind = Kind::Count;
    difference_what = "the number of steps";
    const std::size_t both = std::min(previous.size(), current.size());
    for (std::size_t index = 0; index < both; index++) {
        const Step& a = previous[index];
        const Step& b = current[index];
        if (a == b) {
            continue;
        }
        difference_index = static_cast<u32>(index);
        difference_kind = b.kind;
        difference_what = a.kind != b.kind ? "the kind of work"
                          : a.key != b.key
                              ? (a.writes == b.writes && a.reads == b.reads ? "the key alone"
                                 : a.writes != b.writes ? "the key and what is written"
                                                        : "the key and what is read")
                          : a.shown != b.shown   ? "whether it is shown"
                          : a.reads != b.reads   ? "what it reads"
                          : a.links != b.links   ? "how its reads go with its rows"
                          : a.writes != b.writes ? "what it writes"
                          : (a.first_row != b.first_row || a.last_row != b.last_row) ? "its rows"
                                                                                     : "its flags";
        return;
    }
}

void FrameLiveness::LogOutline() const {
    const auto& needed = solver.LastNeeded();
    const std::size_t offset = previous.size();
    if (needed.size() != offset + current.size()) {
        return;
    }
    static constexpr std::array<const char*, static_cast<std::size_t>(Kind::Count)> names{
        "draws", "copy", "transfer", "fill", "read by the game"};
    const auto index = [](Kind kind) { return static_cast<std::size_t>(kind); };
    LOG_INFO(HW_GPU,
             "Unseen work, a frame in outline: a transfer is left out but none of the {} draws "
             "({} fills, {} transfers, {} copies)",
             seen[index(Kind::Draw)], seen[index(Kind::Fill)], seen[index(Kind::Transfer)],
             seen[index(Kind::Copy)]);
    u32 lines = 0;
    for (std::size_t i = 0; i < current.size() && lines < 28; lines++) {
        const Step& step = current[i];
        if (step.kind == Kind::Draw) {
            // Draws one after the other to the same buffers, as one line
            std::size_t end = i;
            u32 needed_ones = 0;
            u32 replacing = 0;
            u32 replacing_depth = 0;
            while (end < current.size() && current[end].kind == Kind::Draw &&
                   current[end].buffer_start == step.buffer_start) {
                needed_ones += needed[offset + end] ? 1 : 0;
                replacing += current[end].replaces ? 1 : 0;
                replacing_depth += current[end].replaces_depth ? 1 : 0;
                end++;
            }
            LOG_INFO(HW_GPU,
                     "Unseen work, outline: {} kinds of draw to colour {:08X}, depth {:08X}: {} "
                     "needed, {} replace the colour the target held and {} its depth, the first "
                     "writes {:08X}-{:08X}",
                     end - i, step.buffer_start[0], step.buffer_start[1], needed_ones, replacing,
                     replacing_depth, step.writes[0].start, step.writes[0].end);
            i = end;
            continue;
        }
        const bool out = trust_policy.HasReachedUnneeded(step.key);
        const MemoryRange read = step.reads.empty() ? MemoryRange{} : step.reads[0];
        LOG_INFO(HW_GPU, "Unseen work, outline: {} from {:08X}-{:08X} to {:08X}-{:08X}: {}{}",
                 names[index(step.kind)], read.start, read.end, step.writes[0].start,
                 step.writes[0].end,
                 step.shown           ? "shown"
                 : needed[offset + i] ? "needed"
                                      : "not needed",
                 out ? ", left out" : "");
        i++;
    }
}
#endif

} // namespace VideoCore
