// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <unordered_map>
#include <vector>
#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include "common/common_types.h"
#include "video_core/liveness/memory_ranges.h"
#include "video_core/liveness/trust_policy.h"

namespace VideoCore {

enum class LivenessKind : u8 { Draw, Copy, Transfer, Fill, GuestRead, Count };

/// How something a draw reads maps to the rows of its target.
struct LivenessLink {
    enum class How : u8 {
        Whole,  ///< Any of it may go into any row
        Rows,   ///< What the target held, colour or depth: row for row
        Mapped, ///< A texture whose rows go with those of the target in a straight line
    };
    How how{How::Whole};
    /// Rows: 0 for the colour buffer, 1 for depth values, 2 for stencil values
    u8 buffer{};
    /// Mapped: row of the texture = scale * row of the target + offset, both as rows of memory
    f32 scale{};
    f32 offset{};
    u32 row_bytes{};
    u32 rows{};
    /// Mapped: wrap mode past the texture's edge
    enum class Edge : u8 { Stops, Repeats, Mirrors };
    Edge edge{Edge::Stops};
    bool operator==(const LivenessLink&) const = default;

    /// Mapped: whether rows [first, last] of the target sample past the texture's edge by > 1 row.
    [[nodiscard]] bool PastEdge(u32 first, u32 last) const noexcept {
        const f32 one_end = scale * static_cast<f32>(first) + offset;
        const f32 other_end = scale * static_cast<f32>(last) + offset;
        return std::min(one_end, other_end) < -1.f ||
               std::max(one_end, other_end) > static_cast<f32>(rows) + 1.f;
    }
};

/// One GPU work item (draw, copy, transfer, fill, or guest read) in the two-frame dataflow graph.
struct LivenessStep {
    u64 key{};
    std::array<MemoryRange, 3> writes{};
    boost::container::static_vector<MemoryRange, 12> reads;
    boost::container::static_vector<LivenessLink, 12> links;
    u32 first_row{};
    u32 last_row{};
    std::array<PAddr, 3> buffer_start{};
    std::array<u32, 3> row_bytes{};
    std::array<u32, 3> buffer_layout{};
    LinePattern lines{};
    LivenessKind kind{};
    bool replaces{};
    bool replaces_depth{};
    bool replaces_stencil{};
    bool renews{};
    bool shown{};
    bool always_carried_out{};
    bool is_image{};
    bool operator==(const LivenessStep&) const = default;
};

struct LivenessShownPlace {
    MemoryRange range;
    u32 last_frame{};
};

/**
 * Isolated zero-cost two-frame backward dataflow solver & look memoizer for FrameLiveness.
 *
 * Operates purely on `LivenessStep`, `MemoryRanges`, and `LivenessShownPlace` with zero GPU,
 * PICA, Settings, or Vulkan dependencies so the entire backward liveness pass, row-mapped
 * dual-eye propagation, gapped line-copy replacement, `KeepForLater` retention, stale-row
 * propagation, and 4-slot `KeptLook` cache can be unit-tested headlessly.
 */
class LivenessGraphSolver {
public:
    struct Thresholds {
        /// Maximum backward fixed-point iterations over the two-frame step list before giving up.
        static constexpr int MAX_ROUNDS = 8;
        /// Rows are kept in memory eight at a time (8x8 PICA tiles).
        static constexpr u32 TILE_ROWS = 8;
        /// Pixel count of the smaller 3DS screen (240x320) used to classify full-screen copy draws.
        static constexpr u32 SCREEN_PIXELS = 240 * 320;
        /// Coordinate slack (in rows) when mapping texture V coordinates back to target rows.
        static constexpr f32 ROW_SLACK = 1.f / 32.f;
        /// Number of recent two-frame analyses cached to cover double/triple buffer alternation.
        static constexpr std::size_t KEPT_LOOKS = 4;
        /// Maximum steps per frame eligible for caching in `kept_looks`.
        static constexpr std::size_t MOST_KEPT_STEPS = 1024;
        /// Consecutive cache-miss looks before throttling cache insertions to 1 in KEEP_STRIDE.
        static constexpr u32 KEEP_ALWAYS_UP_TO = 32;
        /// Cache insertion stride after KEEP_ALWAYS_UP_TO consecutive misses.
        static constexpr u32 KEEP_STRIDE_AFTER = 8;
    };

    struct SolveResult {
        bool converged{};
        bool from_cache{};
        std::span<const LivenessOutcome> outcomes;
        const std::vector<bool>* needed{};
    };

    [[nodiscard]] static constexpr u64 MixHash(u64 hash, u64 value) noexcept {
        hash ^= value + 0x9E3779B97F4A7C15ULL + (hash << 12) + (hash >> 4);
        hash *= 0xBF58476D1CE4E5B9ULL;
        return hash ^ (hash >> 31);
    }

    [[nodiscard]] static u64 HashSteps(std::span<const LivenessStep> steps) noexcept;

    [[nodiscard]] static MemoryRange RowsOf(const LivenessStep& step, u32 buffer, u32 first,
                                            u32 last) noexcept;

    [[nodiscard]] static bool NeededRows(const LivenessStep& step, const MemoryRanges& live,
                                         u32& first, u32& last) noexcept;

    [[nodiscard]] static bool TransferRows(const LivenessStep& step, const MemoryRanges& live,
                                           std::span<const LivenessShownPlace> shown_places,
                                           bool images, u32& first, u32& last) noexcept;

    static void AddReadsFor(const LivenessStep& step, u32 first, u32 last, MemoryRanges& live);

    [[nodiscard]] static bool StaleRows(const LivenessStep& step, const MemoryRanges& stale,
                                        u32& first, u32& last,
                                        const MemoryRange*& stale_read) noexcept;

    [[nodiscard]] static bool IsCopy(const LivenessStep& step) noexcept;

    /// Runs the two-frame backward liveness solver (checking the 4-slot `kept_looks` cache first).
    [[nodiscard]] SolveResult Solve(const std::vector<LivenessStep>& previous, u64 previous_hash,
                                    const std::vector<LivenessStep>& current, u64 current_hash,
                                    std::span<const LivenessShownPlace> shown_places);

    void Reset();

    void ResetStats() noexcept {
        looks_repeated = 0;
        looks_made = 0;
    }

    [[nodiscard]] u32 LooksRepeated() const noexcept {
        return looks_repeated;
    }

    [[nodiscard]] u32 LooksMade() const noexcept {
        return looks_made;
    }

    [[nodiscard]] const std::vector<bool>& LastNeeded() const noexcept {
        return needed;
    }

private:
    struct KeptLook {
        std::vector<LivenessStep> before;
        std::vector<LivenessStep> after;
        u64 before_hash{};
        u64 after_hash{};
        std::vector<LivenessOutcome> outcome;
        std::vector<bool> needed;
        bool valid{};
    };

    static const LivenessStep& StepAt(const std::vector<LivenessStep>& previous,
                                      const std::vector<LivenessStep>& current,
                                      std::size_t index) noexcept {
        return index < previous.size() ? previous[index] : current[index - previous.size()];
    }

    static bool GoBack(const std::vector<LivenessStep>& previous,
                       const std::vector<LivenessStep>& current,
                       std::span<const LivenessShownPlace> shown_places, bool images,
                       std::vector<bool>& found);

    static bool IsFilledAgain(const std::vector<LivenessStep>& previous,
                              const std::vector<LivenessStep>& current,
                              std::size_t index) noexcept;

    void KeepForLater(const std::vector<LivenessStep>& previous,
                      const std::vector<LivenessStep>& current);

    std::vector<bool> needed;
    std::vector<bool> in_image;
    std::vector<bool> for_later;
    std::vector<LivenessOutcome> last_outcomes;
    std::unordered_map<u64, std::size_t> outcome_index;
    std::array<KeptLook, Thresholds::KEPT_LOOKS> kept_looks;
    u32 kept_next{};
    u32 looks_in_a_row{};
    u32 looks_repeated{};
    u32 looks_made{};
};

} // namespace VideoCore
