// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "video_core/liveness/column_use.h"
#include "video_core/liveness/frame_graph.h"
#include "video_core/liveness/trust_policy.h"

namespace {

using namespace VideoCore;

const LivenessOutcome* FindOutcome(std::span<const LivenessOutcome> outcomes, u64 key) {
    const auto it = std::ranges::find(outcomes, key, &LivenessOutcome::key);
    return it == outcomes.end() ? nullptr : &*it;
}

TEST_CASE("LivenessGraphSolver: two-frame liveness, dead eye drop, and KeepForLater",
          "[video_core][liveness]") {
    LivenessGraphSolver solver;

    constexpr PAddr LEFT_BUF = 0x18000000;
    constexpr PAddr RIGHT_BUF = 0x18080000;
    constexpr PAddr SHADOW_BUF = 0x18100000;
    constexpr PAddr DISP_LEFT = 0x18200000;
    constexpr PAddr DISP_RIGHT = 0x18280000;
    constexpr u32 BUF_BYTES = 240 * 400 * 4;

    const std::vector<LivenessShownPlace> shown_places{
        LivenessShownPlace{MemoryRange{DISP_LEFT, DISP_LEFT + BUF_BYTES}, 1},
    };

    auto make_frame = [&] {
        std::vector<LivenessStep> steps;

        // 1. Shadow map draw (key 10): unread in this frame, goes into no image -> KeepForLater!
        LivenessStep shadow{};
        shadow.key = 10;
        shadow.kind = LivenessKind::Draw;
        shadow.writes[0] = MemoryRange{SHADOW_BUF, SHADOW_BUF + 0x10000};
        shadow.replaces = true;
        shadow.renews = true;
        steps.push_back(shadow);

        // 2. Left eye scene draw (key 20) -> copied to shown display buffer (key 21) -> NEEDED!
        LivenessStep left_draw{};
        left_draw.key = 20;
        left_draw.kind = LivenessKind::Draw;
        left_draw.writes[0] = MemoryRange{LEFT_BUF, LEFT_BUF + BUF_BYTES};
        left_draw.replaces = true;
        left_draw.renews = true;
        steps.push_back(left_draw);

        LivenessStep left_xfer{};
        left_xfer.key = 21;
        left_xfer.kind = LivenessKind::Transfer;
        left_xfer.reads.push_back(MemoryRange{LEFT_BUF, LEFT_BUF + BUF_BYTES});
        left_xfer.writes[0] = MemoryRange{DISP_LEFT, DISP_LEFT + BUF_BYTES};
        left_xfer.shown = true;
        left_xfer.is_image = true;
        left_xfer.replaces = true;
        steps.push_back(left_xfer);

        // 3. Right eye scene draw (key 30) -> copied to unseen eye image (key 31) -> UNNEEDED!
        LivenessStep right_draw{};
        right_draw.key = 30;
        right_draw.kind = LivenessKind::Draw;
        right_draw.writes[0] = MemoryRange{RIGHT_BUF, RIGHT_BUF + BUF_BYTES};
        right_draw.replaces = true;
        right_draw.renews = true;
        steps.push_back(right_draw);

        LivenessStep right_xfer{};
        right_xfer.key = 31;
        right_xfer.kind = LivenessKind::Transfer;
        right_xfer.reads.push_back(MemoryRange{RIGHT_BUF, RIGHT_BUF + BUF_BYTES});
        right_xfer.writes[0] = MemoryRange{DISP_RIGHT, DISP_RIGHT + BUF_BYTES};
        right_xfer.shown = false;
        right_xfer.is_image = true;
        right_xfer.replaces = true;
        steps.push_back(right_xfer);

        return steps;
    };

    const auto prev = make_frame();
    const auto curr = make_frame();
    const u64 h_prev = LivenessGraphSolver::HashSteps(prev);
    const u64 h_curr = LivenessGraphSolver::HashSteps(curr);

    const auto res1 = solver.Solve(prev, h_prev, curr, h_curr, shown_places);
    REQUIRE(res1.converged);
    CHECK_FALSE(res1.from_cache);
    CHECK(solver.LooksMade() == 1);
    CHECK(solver.LooksRepeated() == 0);

    // Left eye draw & transfer are needed (not kept_for_later).
    const auto* out_left_draw = FindOutcome(res1.outcomes, 20);
    const auto* out_left_xfer = FindOutcome(res1.outcomes, 21);
    REQUIRE(out_left_draw != nullptr);
    REQUIRE(out_left_xfer != nullptr);
    CHECK(out_left_draw->needed);
    CHECK_FALSE(out_left_draw->kept_for_later);
    CHECK(out_left_xfer->needed);

    // Right eye draw & transfer go into an unseen image -> NOT needed (dropped!).
    const auto* out_right_draw = FindOutcome(res1.outcomes, 30);
    const auto* out_right_xfer = FindOutcome(res1.outcomes, 31);
    REQUIRE(out_right_draw != nullptr);
    REQUIRE(out_right_xfer != nullptr);
    CHECK_FALSE(out_right_draw->needed);
    CHECK_FALSE(out_right_xfer->needed);

    // Shadow map draw goes into no image and is unread now -> kept_for_later (marked needed).
    const auto* out_shadow = FindOutcome(res1.outcomes, 10);
    REQUIRE(out_shadow != nullptr);
    CHECK(out_shadow->needed);
    CHECK(out_shadow->kept_for_later);

    // Repeating the identical two-frame pair hits the 4-slot KeptLook memo cache.
    const auto res2 = solver.Solve(prev, h_prev, curr, h_curr, shown_places);
    REQUIRE(res2.converged);
    CHECK(res2.from_cache);
    CHECK(solver.LooksRepeated() == 1);
    CHECK(solver.LooksMade() == 1);
}

TEST_CASE("LivenessGraphSolver: dual-eye row-mapped buffer and gapped copy line replacement",
          "[video_core][liveness]") {
    LivenessGraphSolver solver;

    // Dual-eye buffer holding 80 rows (40 rows eye 0, 40 rows eye 1), 1024 B/row.
    constexpr PAddr DUAL_BUF = 0x18000000;
    constexpr PAddr OUT_BUF = 0x18040000;
    constexpr u32 ROW_BYTES = 1024;
    constexpr u32 ROWS = 80;
    constexpr u32 HALF = 40;

    // Draw A writes rows [0, 40) (shown eye); Draw B writes rows [40, 80) (unseen eye).
    LivenessStep draw_eye0{};
    draw_eye0.key = 100;
    draw_eye0.kind = LivenessKind::Draw;
    draw_eye0.first_row = 0;
    draw_eye0.last_row = HALF;
    draw_eye0.buffer_start[0] = DUAL_BUF;
    draw_eye0.row_bytes[0] = ROW_BYTES;
    draw_eye0.writes[0] = MemoryRange{DUAL_BUF, DUAL_BUF + HALF * ROW_BYTES};
    draw_eye0.replaces = true;

    LivenessStep draw_eye1{};
    draw_eye1.key = 101;
    draw_eye1.kind = LivenessKind::Draw;
    draw_eye1.first_row = HALF;
    draw_eye1.last_row = ROWS;
    draw_eye1.buffer_start[0] = DUAL_BUF;
    draw_eye1.row_bytes[0] = ROW_BYTES;
    draw_eye1.writes[0] = MemoryRange{DUAL_BUF + HALF * ROW_BYTES, DUAL_BUF + ROWS * ROW_BYTES};
    draw_eye1.replaces = true;

    // Post-process pass over rows [0, 40) sampling DUAL_BUF with 1:1 row mapping -> only needs eye 0!
    LivenessStep post{};
    post.key = 102;
    post.kind = LivenessKind::Draw;
    post.first_row = 0;
    post.last_row = HALF;
    post.buffer_start[0] = OUT_BUF;
    post.row_bytes[0] = ROW_BYTES;
    post.writes[0] = MemoryRange{OUT_BUF, OUT_BUF + HALF * ROW_BYTES};
    post.reads.push_back(MemoryRange{DUAL_BUF, DUAL_BUF + ROWS * ROW_BYTES});
    post.links.push_back(LivenessLink{
        .how = LivenessLink::How::Mapped,
        .scale = 1.f,
        .offset = 0.f,
        .row_bytes = ROW_BYTES,
        .rows = ROWS,
        .edge = LivenessLink::Edge::Stops,
    });
    post.shown = true;
    post.is_image = true;
    post.replaces = true;

    // Transfer of eye 1 to unseen image makes eye 1 part of an image (not kept_for_later).
    LivenessStep unseen_xfer{};
    unseen_xfer.key = 103;
    unseen_xfer.kind = LivenessKind::Transfer;
    unseen_xfer.reads.push_back(draw_eye1.writes[0]);
    unseen_xfer.writes[0] = MemoryRange{0x18100000, 0x18100000 + HALF * ROW_BYTES};
    unseen_xfer.shown = false;
    unseen_xfer.is_image = true;
    unseen_xfer.replaces = true;

    const std::vector<LivenessStep> frame{draw_eye0, draw_eye1, post, unseen_xfer};
    const u64 h = LivenessGraphSolver::HashSteps(frame);
    const auto res = solver.Solve(frame, h, frame, h, {});
    REQUIRE(res.converged);
    CHECK(FindOutcome(res.outcomes, 100)->needed);
    CHECK_FALSE(FindOutcome(res.outcomes, 101)->needed);

    // StaleRows verifies row-mapped staleness: stale rows [40, 80) do NOT taint post [0, 40),
    // while stale rows [0, 16) DO taint post rows [0, 16).
    MemoryRanges stale_eye1;
    stale_eye1.Add(MemoryRange{DUAL_BUF + HALF * ROW_BYTES, DUAL_BUF + ROWS * ROW_BYTES});
    u32 first = 0;
    u32 last = 0;
    const MemoryRange* stale_read = nullptr;
    CHECK_FALSE(LivenessGraphSolver::StaleRows(post, stale_eye1, first, last, stale_read));

    MemoryRanges stale_eye0_top;
    stale_eye0_top.Add(MemoryRange{DUAL_BUF, DUAL_BUF + 16 * ROW_BYTES});
    CHECK(LivenessGraphSolver::StaleRows(post, stale_eye0_top, first, last, stale_read));
    CHECK(first == 0);
    CHECK(last == 16);

    // Gapped copy line replacement (Castlevania regression): copy 1 into same lines is overwritten
    // by copy 2 before shown read -> copy 1 is NOT needed!
    LivenessGraphSolver gap_solver;
    constexpr PAddr SCRATCH = 0x18300000;
    constexpr u32 STRIDE = 256;
    constexpr u32 LINE = 240;
    constexpr u32 COUNT = 4;
    const LinePattern pattern{.origin = SCRATCH, .line = LINE, .gap = STRIDE - LINE};
    const MemoryRange scratch_range{SCRATCH, SCRATCH + COUNT * STRIDE};

    LivenessStep copy_unseen{};
    copy_unseen.key = 200;
    copy_unseen.kind = LivenessKind::Copy;
    copy_unseen.writes[0] = scratch_range;
    copy_unseen.lines = pattern;
    copy_unseen.is_image = true;

    LivenessStep copy_shown{};
    copy_shown.key = 201;
    copy_shown.kind = LivenessKind::Copy;
    copy_shown.writes[0] = scratch_range;
    copy_shown.lines = pattern;

    LivenessStep consumer{};
    consumer.key = 202;
    consumer.kind = LivenessKind::Transfer;
    consumer.reads.push_back(scratch_range);
    consumer.writes[0] = MemoryRange{0x18400000, 0x18401000};
    consumer.shown = true;
    consumer.is_image = true;

    const std::vector<LivenessStep> gap_frame{copy_unseen, copy_shown, consumer};
    const u64 gh = LivenessGraphSolver::HashSteps(gap_frame);
    const auto gap_res = gap_solver.Solve(gap_frame, gh, gap_frame, gh, {});
    REQUIRE(gap_res.converged);
    CHECK_FALSE(FindOutcome(gap_res.outcomes, 200)->needed);
    CHECK(FindOutcome(gap_res.outcomes, 201)->needed);
}

TEST_CASE("LivenessTrustPolicy: unneeded streak, exponential distrust backoff, calm reset, expiry",
          "[video_core][liveness]") {
    LivenessTrustPolicy policy;
    const std::array<LivenessOutcome, 1> unneeded_outcome{
        LivenessOutcome{.key = 42, .needed = false, .kept_for_later = false},
    };

    bool kept = false;
    // Needs REQUIRED_UNNEEDED (30) consecutive unneeded looks before leaving out.
    for (u32 f = 1; f < LivenessTrustPolicy::Thresholds::REQUIRED_UNNEEDED; ++f) {
        policy.ApplyOutcomes(f, unneeded_outcome);
        CHECK_FALSE(policy.ShouldLeaveOut(42, kept));
    }
    policy.ApplyOutcomes(LivenessTrustPolicy::Thresholds::REQUIRED_UNNEEDED, unneeded_outcome);
    CHECK(policy.ShouldLeaveOut(42, kept));
    CHECK_FALSE(kept);

    // First misprediction: 150 frames distrust, resets streaks so key 42 is NOT left out.
    CHECK(policy.NoteMispredicted() == LivenessTrustPolicy::Thresholds::DISTRUST_FRAMES);
    CHECK(policy.WrongGuesses() == 1);
    CHECK_FALSE(policy.ShouldLeaveOut(42, kept));

    // Second back-to-back misprediction doubles distrust to 300.
    CHECK(policy.NoteMispredicted() == LivenessTrustPolicy::Thresholds::DISTRUST_FRAMES * 2);
    CHECK(policy.WrongGuesses() == 2);

    // Advance CALM_MULTIPLIER * 300 = 2400 quiet frames -> backoff resets to base 150!
    for (u64 i = 0; i < LivenessTrustPolicy::Thresholds::DISTRUST_FRAMES * 2 *
                            LivenessTrustPolicy::Thresholds::CALM_MULTIPLIER;
         ++i) {
        policy.TickFrame();
    }
    CHECK(policy.Distrust() == 0);
    CHECK(policy.NoteMispredicted() == LivenessTrustPolicy::Thresholds::DISTRUST_FRAMES);

    // Hysteresis on active omissions transitions after CHANGE_HELD_FOR frames.
    for (u32 i = 1; i < LivenessTrustPolicy::Thresholds::CHANGE_HELD_FOR; ++i) {
        CHECK(policy.NoteFrameOmissions(true) == LivenessTrustPolicy::LeavingTransition::None);
    }
    CHECK(policy.NoteFrameOmissions(true) == LivenessTrustPolicy::LeavingTransition::Started);
    CHECK(policy.LeavingOut());

    // Evicts verdicts unseen for > FORGET_AFTER frames.
    policy.EvictStale(LivenessTrustPolicy::Thresholds::REQUIRED_UNNEEDED +
                      LivenessTrustPolicy::Thresholds::FORGET_AFTER + 1);
    CHECK(policy.KnownCount() == 0);
}

TEST_CASE("LivenessGraphSolver: separate Depth and Stencil layouts and RemoveLayout guards",
          "[video_core][liveness]") {
    constexpr PAddr DEPTH_BUF = 0x18300000;
    constexpr PAddr BOT_COL = 0x18000000;
    constexpr PAddr LEFT_COL = 0x181DF000;
    constexpr PAddr RIGHT_COL = 0x1825F000;
    constexpr PAddr DISP_BOT = 0x18400000;
    constexpr PAddr DISP_LEFT = 0x18480000;
    constexpr PAddr DISP_RIGHT = 0x18500000;
    constexpr u32 WIDTH = 240;
    constexpr u32 ROW_BYTES = WIDTH * 4;
    const u32 col_layout = MemoryLayout::Make(MemoryLayout::Colour, WIDTH, 32);
    const u32 depth_layout = MemoryLayout::Make(MemoryLayout::Depth, WIDTH, 32);
    const u32 stencil_layout = MemoryLayout::Make(MemoryLayout::Stencil, WIDTH, 32);
    const u32 tex_same = MemoryLayout::Make(MemoryLayout::Texture, WIDTH, 32);
    const u32 tex_other = MemoryLayout::Make(MemoryLayout::Texture, 128, 32);

    // 1. MemoryRange::SameImage & MemoryRanges::RemoveLayout invariants.
    {
        const MemoryRange d_range{DEPTH_BUF, DEPTH_BUF + 0x1000, depth_layout};
        const MemoryRange s_range{DEPTH_BUF, DEPTH_BUF + 0x1000, stencil_layout};
        const MemoryRange b_range{DEPTH_BUF, DEPTH_BUF + 0x1000, 0};
        const MemoryRange t_same{DEPTH_BUF, DEPTH_BUF + 0x1000, tex_same};
        const MemoryRange t_other{DEPTH_BUF, DEPTH_BUF + 0x1000, tex_other};

        CHECK_FALSE(d_range.SameImage(s_range));
        CHECK(d_range.SameImage(b_range));
        CHECK(s_range.SameImage(b_range));
        CHECK(d_range.SameImage(t_same));
        CHECK(s_range.SameImage(t_same));
        CHECK_FALSE(d_range.SameImage(t_other));
        CHECK_FALSE(s_range.SameImage(t_other));

        MemoryRanges live;
        live.Add(d_range);
        live.Add(s_range);
        live.Add(b_range);
        live.Add(t_same);

        // Removing Depth layout only must keep Stencil, Bytes, and Texture intact.
        live.RemoveLayout(d_range);
        CHECK(live.Intersects(s_range));
        CHECK(live.Intersects(b_range));
        CHECK(live.Intersects(t_same));
        // (Bytes is still present, so Intersects(d_range) is true via Bytes; verify with only D+S.)
        MemoryRanges ds_only;
        ds_only.Add(d_range);
        ds_only.Add(s_range);
        ds_only.RemoveLayout(d_range);
        CHECK_FALSE(ds_only.Intersects(d_range));
        CHECK(ds_only.Intersects(s_range));
        // Full Remove cuts all layouts.
        live.Remove(d_range);
        CHECK(live.Empty());
    }

    auto make_draw = [&](u64 key, PAddr col, u32 first_row, u32 last_row, bool rep_col,
                         bool rep_depth, bool rep_stencil, bool use_stencil, bool write_stencil) {
        LivenessStep step{};
        step.key = key;
        step.kind = LivenessKind::Draw;
        step.first_row = first_row;
        step.last_row = last_row;
        step.buffer_start = {col, DEPTH_BUF, use_stencil ? DEPTH_BUF : 0u};
        step.row_bytes = {ROW_BYTES, ROW_BYTES, use_stencil ? ROW_BYTES : 0u};
        step.buffer_layout = {col_layout, depth_layout, use_stencil ? stencil_layout : 0u};
        step.writes[0] = LivenessGraphSolver::RowsOf(step, 0, first_row, last_row);
        step.writes[1] = LivenessGraphSolver::RowsOf(step, 1, first_row, last_row);
        step.replaces = rep_col;
        step.renews = rep_col;
        step.replaces_depth = rep_depth;
        if (use_stencil && write_stencil) {
            step.writes[2] = LivenessGraphSolver::RowsOf(step, 2, first_row, last_row);
            step.replaces_stencil = rep_stencil;
        }
        if (!rep_col) {
            step.reads.push_back(step.writes[0]);
            step.links.push_back(LivenessLink{.how = LivenessLink::How::Rows, .buffer = 0});
        }
        if (!rep_depth) {
            step.reads.push_back(step.writes[1]);
            step.links.push_back(LivenessLink{.how = LivenessLink::How::Rows, .buffer = 1});
        }
        if (use_stencil && !rep_stencil) {
            step.reads.push_back(LivenessGraphSolver::RowsOf(step, 2, first_row, last_row));
            step.links.push_back(LivenessLink{.how = LivenessLink::How::Rows, .buffer = 2});
        }
        return step;
    };

    auto make_xfer = [&](u64 key, PAddr src, PAddr dst, u32 first_row, u32 last_row, bool shown) {
        LivenessStep step{};
        step.key = key;
        step.kind = LivenessKind::Transfer;
        const MemoryRange src_range{src + first_row * ROW_BYTES, src + last_row * ROW_BYTES,
                                    col_layout};
        step.reads.push_back(src_range);
        step.writes[0] = MemoryRange{dst, dst + (last_row - first_row) * ROW_BYTES};
        step.shown = shown;
        step.is_image = true;
        step.replaces = true;
        return step;
    };

    const std::vector<LivenessShownPlace> shown_places{
        LivenessShownPlace{MemoryRange{DISP_BOT, DISP_BOT + 320 * ROW_BYTES}, 1},
        LivenessShownPlace{MemoryRange{DISP_LEFT, DISP_LEFT + 400 * ROW_BYTES}, 1},
    };

    // 2. Positive case (Nintendogs + Cats): bottom screen uses stencil on rows [96, 416),
    // left/right eyes share DEPTH_BUF on rows [16, 416) with depth-only clear (st=0).
    // Right eye draws & transfer must all be dropped!
    {
        LivenessGraphSolver solver;
        const std::vector<LivenessStep> frame{
            make_draw(1, BOT_COL, 96, 416, true, true, true, true, true),
            make_draw(2, BOT_COL, 96, 416, false, false, false, true, true),
            make_xfer(3, BOT_COL, DISP_BOT, 96, 416, true),
            make_draw(10, LEFT_COL, 16, 416, true, true, false, false, false),
            make_draw(11, LEFT_COL, 16, 416, false, false, false, false, false),
            make_xfer(12, LEFT_COL, DISP_LEFT, 16, 416, true),
            make_draw(20, RIGHT_COL, 16, 416, true, true, false, false, false),
            make_draw(21, RIGHT_COL, 16, 416, false, false, false, false, false),
            make_xfer(22, RIGHT_COL, DISP_RIGHT, 16, 416, false),
        };
        const u64 h = LivenessGraphSolver::HashSteps(frame);
        const auto res = solver.Solve(frame, h, frame, h, shown_places);
        REQUIRE(res.converged);
        CHECK(FindOutcome(res.outcomes, 1)->needed);
        CHECK(FindOutcome(res.outcomes, 2)->needed);
        CHECK(FindOutcome(res.outcomes, 10)->needed);
        CHECK(FindOutcome(res.outcomes, 11)->needed);
        CHECK_FALSE(FindOutcome(res.outcomes, 20)->needed);
        CHECK_FALSE(FindOutcome(res.outcomes, 21)->needed);
        CHECK_FALSE(FindOutcome(res.outcomes, 22)->needed);
    }

    // 3. Rejection guard: if the left eye reads Stencil without clearing it first, and the right
    // eye wrote Stencil, a depth-only clear in the left eye MUST NOT kill the Stencil dependency,
    // so the right eye stencil writer stays needed.
    {
        LivenessGraphSolver solver;
        const std::vector<LivenessStep> frame{
            make_draw(10, LEFT_COL, 16, 416, true, true, false, false, false),
            make_draw(11, LEFT_COL, 16, 416, false, false, false, true, false),
            make_xfer(12, LEFT_COL, DISP_LEFT, 16, 416, true),
            make_draw(20, RIGHT_COL, 16, 416, true, true, false, true, true),
            make_xfer(22, RIGHT_COL, DISP_RIGHT, 16, 416, false),
        };
        const u64 h = LivenessGraphSolver::HashSteps(frame);
        const auto res = solver.Solve(frame, h, frame, h, shown_places);
        REQUIRE(res.converged);
        CHECK(FindOutcome(res.outcomes, 10)->needed);
        CHECK(FindOutcome(res.outcomes, 11)->needed);
        CHECK(FindOutcome(res.outcomes, 20)->needed);
        CHECK_FALSE(FindOutcome(res.outcomes, 22)->needed);
    }
}

TEST_CASE("ColumnUseTracker: tracks depth buffer in-use columns and invalidates on whole write",
          "[video_core][liveness]") {
    ColumnUseTracker tracker;
    constexpr PAddr COL = 0x18000000;
    constexpr PAddr DEPTH = 0x18300000;
    constexpr u32 WIDTH = 256;
    constexpr u32 HEIGHT = 416;
    constexpr u32 BYTES = WIDTH * HEIGHT * 4;
    const u32 col_layout = MemoryLayout::Make(MemoryLayout::Colour, WIDTH, 32);
    const u32 depth_layout = MemoryLayout::Make(MemoryLayout::Depth, WIDTH, 32);
    const MemoryRange col_range{COL, COL + BYTES, col_layout};
    const MemoryRange depth_range{DEPTH, DEPTH + BYTES, depth_layout};

    constexpr u32 STRETCH = ColumnUseTracker::Thresholds::COLUMN_STRETCH;

    // Frame 1: draw uses columns [0, 240) of 256-wide colour and depth buffers.
    tracker.NoteDraw(ColumnUseTracker::DrawKey{.colour = COL,
                                               .depth = DEPTH,
                                               .size = (WIDTH << 16) | HEIGHT,
                                               .formats = 3,
                                               .right = 240,
                                               .frame = 1},
                     col_range, depth_range);
    // Not yet past COLUMN_STRETCH: must return false.
    CHECK_FALSE(tracker.ViewportSpansColumnsInUse(DEPTH, depth_layout, 0, 240.f, 1));

    // Next stretch (frame = STRETCH + 2): `before` is now 240 and frame - whole_frame > STRETCH.
    tracker.NoteDraw(ColumnUseTracker::DrawKey{.colour = COL,
                                               .depth = DEPTH,
                                               .size = (WIDTH << 16) | HEIGHT,
                                               .formats = 3,
                                               .right = 240,
                                               .frame = STRETCH + 2},
                     col_range, depth_range);
    CHECK(tracker.ViewportSpansColumnsInUse(COL, col_layout, 0, 240.f, STRETCH + 2));
    CHECK(tracker.ViewportSpansColumnsInUse(DEPTH, depth_layout, 0, 240.f, STRETCH + 2));
    CHECK_FALSE(tracker.ViewportSpansColumnsInUse(DEPTH, depth_layout, 0, 239.f, STRETCH + 2));

    // A non-draw write (e.g. MemoryFill / TextureCopy) touching DEPTH invalidates it immediately.
    tracker.NoteWholeWrite(MemoryRange{DEPTH, DEPTH + 0x1000, 0}, STRETCH + 2);
    CHECK_FALSE(tracker.ViewportSpansColumnsInUse(DEPTH, depth_layout, 0, 240.f, STRETCH + 2));
    // Colour buffer at disjoint address remains unaffected.
    CHECK(tracker.ViewportSpansColumnsInUse(COL, col_layout, 0, 240.f, STRETCH + 2));
}

} // namespace
