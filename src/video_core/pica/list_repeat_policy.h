// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <cstdlib>
#include "common/common_types.h"
#include "common/math_util.h"

namespace Pica {

/// How a recorded run of a command list ended for list-repeat tracking.
enum ListRepeatEnd : u32 {
    Same,
    Differed,
    FirstRun,
    ShadowOrFlipped,
    AssemblerBusy,
    ScissorExcluding,
    FirstNotOverwriting,
    FirstNotCovering,
    OtherTarget,
    OutsideArea,
    DepthNotKept,
    TooManyVertices,
    IndexData,
    VertexData,
    ShadowTexture,
    OwnDepthRead,
    OwnColourRead,
    OwnColourOutside,
    TooManyTextureBytes,
    TextureData,
    Immediate,
    Jumped, // (no longer an end: a list is followed into those it jumps to)
    NoDraws,
    AssemblerAtEnd,
    CaptureFailed,
    NotFollowed,
    BackedOff,
    GsUniformInput,
    GsBusyAtEnd,
    /// Its image was not kept: too few draws to be worth it, too many lists kept that came
    /// lately, or no memory left of what is set aside.
    FewDraws,
    NoRoom,
    OverBudget,
    /// Its image was not kept: the renderer left a draw of the run out (KeepRunImage).
    DrawLeftOut,
    ListRepeatEndCount,
};

/// Rules that identify what a list's target area held before its first draw (PriorRules).
enum PriorRule : u32 { PriorFirstDraw, PriorFill, PriorListResult, PriorRuleCount };

/// Periodic telemetry snapshot returned by `PicaCore::TakeListRepeatFigures()`.
struct ListRepeatFigures {
    u32 repeated{};
    u32 draws_left_out{};
    u32 different{};
    u32 not_put_back{};
    u32 kept{};
    std::array<u32, ListRepeatEndCount> ends{};
    u32 verified{};
    u32 verified_different{};
    /// The same for lists whose first draw has the bottom screen's viewport (240x320).
    std::array<u32, ListRepeatEndCount> bottom_ends{};
    u32 bottom_repeated{};
    u32 bottom_draws_left_out{};
    /// Recorded runs whose colour, and whose depth, each rule told the prior content of.
    std::array<u32, PriorRuleCount> prior_colour{};
    std::array<u32, PriorRuleCount> prior_depth{};
    /// Lists found by where they draw, not by their address (ListRole).
    u32 found_by_role{};
    /// Images kept of colour alone, the draws writing no depth or stencil.
    u32 kept_colour_only{};
};

/**
 * Isolated zero-cost heuristic policy for repeating command-list detection (Phase 2 C-2).
 *
 * Centralizes all named thresholds, bottom-screen viewport classification, role-move acceptance,
 * prefix-keep minimums, and exponential backoff timing as pure inline helpers with zero runtime
 * indirection and full headless unit-test coverage.
 */
struct ListRepeatPolicy {
    struct Thresholds {
        /// Ring size of tracked command lists (MH4U/MGS send 10+ lists between repeats).
        static constexpr std::size_t RECORDS = 64;
        /// Max kept list images live in the renderer at once (matches renderer's kept-image slots).
        static constexpr std::size_t MOST_KEPT = 8;
        /// When VerifyListRepeat is active, redraw and compare every Nth repeating list run.
        static constexpr u32 VERIFY_EVERY = 4;
        /// Runs before a kept result may give way to a new list (avoids alternating-list thrash).
        static constexpr u64 RECENT = 2 * RECORDS;
        /// Runs within which a kept result counts as actively in use for budget eviction.
        static constexpr u64 IN_USE = 16;
        /// Fewest matching leading draws worth keeping as a stable prefix when tail draws change.
        static constexpr u32 MIN_PREFIX = 16;
        /// Fewest draws worth keeping an image of at all (restore copy costs ~1 full-area draw).
        static constexpr u32 MIN_KEPT_DRAWS = 4;
        /// Max address shift for matching a moving list by role (MGS shifts a few hundred bytes).
        static constexpr u32 MOST_MOVED = 64 * 1024;
        /// Max total vertices per list before skipping key hashing (cheaper to draw directly).
        static constexpr u32 MOST_VERTICES = 65536;
        /// Max texture bytes hashed per list before skipping key hashing.
        static constexpr u32 MOST_TEXTURE_BYTES = 4 * 1024 * 1024;
        /// Max consecutive differing-run streak counted for exponential backoff (2^8 = 256 lists).
        static constexpr u32 MAX_CHANGED_STREAK = 8;
    };

    /// Classifies a viewport as the 3DS bottom screen (240x320 either orientation, +16 px margin
    /// for panels such as Monster Hunter 4's 248x328).
    [[nodiscard]] static bool IsBottomScreen(const Common::Rectangle<s32>& view) noexcept {
        const s32 width = std::abs(view.GetWidth());
        const s32 height = std::abs(view.GetHeight());
        const auto near = [](s32 value, s32 size) { return value >= size && value <= size + 16; };
        return (near(width, 240) && near(height, 320)) || (near(width, 320) && near(height, 240));
    }

    /// Whether a list found by draw role moved and resized within acceptable tolerance.
    [[nodiscard]] static bool RoleMoveAcceptable(u32 distance, u32 prev_size,
                                                 u32 new_size) noexcept {
        const u32 size_change = prev_size > new_size ? prev_size - new_size : new_size - prev_size;
        return distance <= Thresholds::MOST_MOVED && size_change <= new_size / 4;
    }

    /// Whether `leading_same` draws at the start of a list justify keeping a prefix image.
    [[nodiscard]] static bool ShouldKeepPrefix(u32 leading_same) noexcept {
        return leading_same >= Thresholds::MIN_PREFIX;
    }

    /// Whether `draws` is enough work to amortize capturing and restoring a kept image.
    [[nodiscard]] static bool HasEnoughDrawsToKeep(u32 draws) noexcept {
        return draws >= Thresholds::MIN_KEPT_DRAWS;
    }

    /// Exponential backoff target clock after consecutive differing runs (`changed_streak >= 2`).
    [[nodiscard]] static u64 NextRecordAfterDiff(u64 clock, u32 changed_streak) noexcept {
        if (changed_streak < 2) {
            return 0;
        }
        const u32 clamped = std::min(changed_streak, Thresholds::MAX_CHANGED_STREAK);
        return clock + (u64{1} << clamped);
    }

    /// Exponential backoff target clock after a checked run unexpectedly differed.
    [[nodiscard]] static u64 NextRecordAfterCheckFailure(u64 clock, u32 check_failures) noexcept {
        return clock + (u64{4} << (2 * check_failures));
    }
};

} // namespace Pica
