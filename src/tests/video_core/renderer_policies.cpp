// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <cstdlib>
#include <fstream>
#include <catch2/catch_test_macros.hpp>
#include <nihstro/shader_bytecode.h>
#include "video_core/heuristics/blur_target_policy.h"
#include "video_core/heuristics/downscaled_target_policy.h"
#include "video_core/heuristics/late_readback_policy.h"
#include "video_core/heuristics/pacing_policy.h"
#include "video_core/heuristics/resolution_policy.h"
#include "video_core/heuristics/scale_policy.h"
#include "video_core/heuristics/subpixel_cull_policy.h"
#include "video_core/liveness/column_use.h"
#include "video_core/liveness/memory_ranges.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/renderer_vulkan/vk_clear_substitution.h"
#include "video_core/renderer_vulkan/vk_depth_first_policy.h"
#include "video_core/renderer_vulkan/vk_in_place_policy.h"
#include "video_core/renderer_vulkan/vk_memory_budget_policy.h"
#include "video_core/renderer_vulkan/vk_render_pass_policy.h"
#include "video_core/renderer_vulkan/vk_stand_in_config.h"
#include "video_core/shader/generator/glsl_shader_gen.h"
#include "video_core/shader/generator/shader_gen.h"
#include "video_core/shader/generator/spv_vs_shader_gen.h"

namespace {

TEST_CASE("DepthFirstPolicy A/B trial turns, win margin, and loss backoff", "[video_core]") {
    using Policy = Vulkan::DepthFirstPolicy;
    using T = Policy::Thresholds;
    Policy policy;

    const u64 fb = 0x18000000ULL;
    const u64 area = 0x0000000000F00190ULL;

    SECTION("Warm-up stays off, then runs balanced (with, without, without, with) trial and keeps winner") {
        // Warm-up frames (1..WARM_FRAMES): must stay off.
        u64 frame = 1;
        for (; frame <= T::WARM_FRAMES; frame++) {
            auto& target = policy.TargetFor(fb, area, frame);
            target.eligible = 20;
            CHECK(target.state == Policy::Target::State::Off);
            CHECK_FALSE(target.on_now);
        }

        // Trial turns (32 frames): turns 0 and 3 ON, turns 1 and 2 OFF.
        for (u32 trial_frame = 1; trial_frame <= T::TRIAL_FRAMES; trial_frame++, frame++) {
            auto& target = policy.TargetFor(fb, area, frame);
            target.eligible = 20;
            CHECK(target.state == Policy::Target::State::Trying);
            const u32 turn = (trial_frame - 1) / T::TURN_FRAMES;
            const bool expected_on = (turn == 0 || turn == 3);
            CHECK(target.on_now == expected_on);
            // Report GPU pass time: 5.5 ms with depth-first vs. 6.3 ms without (>3% win).
            policy.NotePassTime(fb, expected_on, expected_on ? 5'500'000ULL : 6'300'000ULL, 1);
        }

        // Next frame after trial finishes: decides On and holds for HOLD_FRAMES.
        auto& decided = policy.TargetFor(fb, area, frame);
        CHECK(decided.state == Policy::Target::State::On);
        CHECK(decided.on_now);
        CHECK(decided.hold == T::HOLD_FRAMES);
    }

    SECTION("Small or negative gain leaves depth-first off and doubles hold backoff") {
        u64 frame = 1;
        for (; frame <= T::WARM_FRAMES; frame++) {
            policy.TargetFor(fb, area, frame).eligible = 20;
        }
        // Trial where depth-first is only 1% faster (below 3% WIN_RATIO margin).
        for (u32 i = 0; i < T::TRIAL_FRAMES; i++, frame++) {
            auto& target = policy.TargetFor(fb, area, frame);
            target.eligible = 20;
            policy.NotePassTime(fb, target.on_now, target.on_now ? 6'000'000ULL : 6'050'000ULL, 1);
        }
        auto& decided = policy.TargetFor(fb, area, frame);
        CHECK(decided.state == Policy::Target::State::Off);
        CHECK_FALSE(decided.on_now);
        CHECK(decided.hold == T::HOLD_FRAMES);

        // Advance through hold period and lose a second trial -> hold doubles.
        const u32 first_hold = decided.hold;
        for (u32 i = 0; i < first_hold; i++) {
            frame++;
            policy.TargetFor(fb, area, frame).eligible = 20;
        }
        for (u32 i = 0; i < T::TRIAL_FRAMES; i++) {
            frame++;
            auto& target = policy.TargetFor(fb, area, frame);
            target.eligible = 20;
            policy.NotePassTime(fb, target.on_now, target.on_now ? 6'500'000ULL : 6'000'000ULL, 1);
        }
        frame++;
        auto& decided2 = policy.TargetFor(fb, area, frame);
        CHECK(decided2.state == Policy::Target::State::Off);
        CHECK(decided2.hold == first_hold * 2);
    }
}

TEST_CASE("MemoryRanges interval merging, cutting, layout compatibility, and line gaps",
          "[video_core]") {
    using namespace VideoCore;
    const u32 colour240 = MemoryLayout::Make(MemoryLayout::Colour, 240, 32);
    const u32 depth240 = MemoryLayout::Make(MemoryLayout::Depth, 240, 24);
    const u32 depth128 = MemoryLayout::Make(MemoryLayout::Depth, 128, 24);
    const u32 tex240 = MemoryLayout::Make(MemoryLayout::Texture, 240, 32);

    SECTION("Merges adjacent/overlapping same-layout ranges and splits on middle Remove") {
        MemoryRanges set;
        set.Add({0x18000000, 0x18001000, colour240});
        set.Add({0x18001000, 0x18002000, colour240});
        CHECK(set.Size() == 1);

        // Middle cut splits into two pieces.
        set.Remove({0x18000800, 0x18001200, 0});
        CHECK(set.Size() == 2);
        CHECK(set.Intersects({0x18000000, 0x18000800, colour240}));
        CHECK_FALSE(set.Intersects({0x18000800, 0x18001200, colour240}));
        CHECK(set.Intersects({0x18001200, 0x18002000, colour240}));

        // Hull spans outer bounds clipped to query.
        const auto hull = set.Hull({0x18000400, 0x18001800, colour240});
        CHECK(hull.start == 0x18000400);
        CHECK(hull.end == 0x18001800);
    }

    SECTION("Layout compatibility: texture matches colour, depth requires matching pixel row layout") {
        MemoryRanges set;
        set.Add({0x18010000, 0x18020000, depth240});
        CHECK_FALSE(set.Intersects({0x18010000, 0x18020000, colour240}));
        CHECK_FALSE(set.Intersects({0x18010000, 0x18020000, depth128}));
        CHECK(set.Intersects({0x18010000, 0x18020000, depth240}));
        CHECK(set.Intersects({0x18010000, 0x18020000, 0})); // raw Bytes always compatible

        MemoryRanges colour_set;
        colour_set.Add({0x18030000, 0x18040000, colour240});
        CHECK(colour_set.Intersects({0x18030000, 0x18040000, tex240}));
    }

    SECTION("RemoveLines leaves gaps that do not intersect identical line-pattern copies") {
        MemoryRanges set;
        set.Add({0x18050000, 0x18060000, colour240});
        const LinePattern pat{0x18050000, 960, 64}; // 240 px RGBA8 + 16 px stride gap
        set.RemoveLines({0x18050000, 0x18060000, colour240}, pat);

        // Same line pattern writes only the already-removed lines -> no intersection.
        CHECK_FALSE(set.IntersectsLines({0x18050000, 0x18060000, colour240}, pat));
        // Whole-range check still sees the remaining gaps.
        CHECK(set.Intersects({0x18050000, 0x18060000, colour240}));
        // A different line pattern still intersects the gaps.
        const LinePattern other_pat{0x18050000, 480, 32};
        CHECK(set.IntersectsLines({0x18050000, 0x18060000, colour240}, other_pat));
    }
}

TEST_CASE("PacingPolicy render-ahead detection and hold/release lifecycle", "[video_core]") {
    VideoCore::PacingPolicy pace;
    constexpr PAddr fb0 = 0x18000000;
    constexpr PAddr fb1 = 0x18100000;
    constexpr u32 fb_size = 240 * 400 * 3;
    pace.NoteShown(fb0);
    pace.NoteShown(fb1);

    CHECK(pace.FindShownTarget(fb0, fb_size, fb_size) == fb0);
    CHECK(pace.FindShownTarget(fb1, fb_size, fb_size) == fb1);
    CHECK(pace.FindShownTarget(0x18400000, fb_size, fb_size) == 0);

    // First PERIODS_AHEAD periods that finish 2 images in 1 VBlank build history without holding.
    for (int i = 0; i < VideoCore::PacingPolicy::Thresholds::PERIODS_AHEAD; ++i) {
        pace.NoteFilled(fb0);
        CHECK_FALSE(pace.ShouldHold(fb1, true));
        pace.NoteFilled(fb1);
        pace.EndPeriod();
        pace.ClearFilled();
    }

    // Once history has PERIODS_AHEAD bits set, a second image in one period is held until VBlank.
    pace.NoteFilled(fb0);
    CHECK(pace.ShouldHold(fb1, true));
    CHECK_FALSE(pace.ShouldHold(fb1, false));
    pace.Hold(fb1, 12345);
    CHECK(pace.HasHeld());
    CHECK(pace.HeldDelay() == 12345);
    pace.EndPeriod();
    pace.ReleaseHeld();
    CHECK_FALSE(pace.HasHeld());

    // ResetTransient clears filled and history when nothing is held.
    pace.ResetTransient();
    pace.NoteFilled(fb0);
    CHECK_FALSE(pace.ShouldHold(fb1, true));
}

TEST_CASE("PacingPolicy takes a downscaled transfer for the size it writes", "[video_core]") {
    using VideoCore::PacingPolicy;
    // Picross 3D: Round 2 renders its bottom screen at 480x640 and has the transfer average it to
    // 240x320. The bottom screen's buffer lies between two buffers of the top screen.
    constexpr PAddr top0 = 0x20003120;
    constexpr PAddr bottom0 = 0x20049630;
    constexpr PAddr top1 = 0x200C7F50;
    constexpr u32 top_size = 240 * 400 * 3;
    PacingPolicy pace;
    pace.NoteShown(top0);
    pace.NoteShown(top1);

    CHECK(PacingPolicy::TransferExtent(240, 400, 3, false, false) == top_size);
    CHECK(PacingPolicy::TransferExtent(480, 400, 3, true, false) == top_size);
    constexpr u32 bottom_size = PacingPolicy::TransferExtent(480, 640, 3, true, true);
    CHECK(bottom_size == 240 * 320 * 3);

    // Not an image for the top screen. By the size before downscaling it reached into top1, and
    // the game was held back to two images in three VBlanks.
    CHECK(pace.FindShownTarget(bottom0, bottom_size, top_size) == 0);
    CHECK(pace.FindShownTarget(bottom0, 480 * 640 * 3, top_size) == top1);
}

TEST_CASE("ColumnUseTracker and DepthUseTracker standalone behavior", "[video_core]") {
    using namespace VideoCore;
    ColumnUseTracker cols;
    const u32 layout = MemoryLayout::Make(MemoryLayout::Colour, 256, 32);
    const MemoryRange fb{0x18000000, 0x18000000 + 256 * 400 * 4, layout};

    // Draw 240 columns in stretch 0 (frames 1..63), then stretch 1 (frame 64) rolls now -> before.
    ColumnUseTracker::DrawKey key{.colour = 0x18000000, .right = 240, .frame = 1};
    CHECK(cols.NoteDraw(key, fb, {}));
    CHECK_FALSE(cols.NoteDraw(key, fb, {})); // exact duplicate fast-path dedup
    CHECK_FALSE(cols.ViewportSpansColumnsInUse(0x18000000, layout, 0, 240.f, 10));

    key.frame = ColumnUseTracker::Thresholds::COLUMN_STRETCH + 2;
    CHECK(cols.NoteDraw(key, fb, {}));
    CHECK(cols.ViewportSpansColumnsInUse(0x18000000, layout, 0, 240.f, key.frame));
    CHECK_FALSE(cols.ViewportSpansColumnsInUse(0x18000000, layout, 0, 200.f, key.frame));

    // A non-draw whole write invalidates the column span until another full stretch elapses.
    cols.NoteWholeWrite({0x18000000, 0x18001000, 0}, key.frame);
    CHECK_FALSE(cols.ViewportSpansColumnsInUse(0x18000000, layout, 0, 240.f, key.frame));

    // DepthUseTracker: pairing one depth buffer with two colour buffers marks it shared for SHARED_FOR frames.
    DepthUseTracker depths;
    CHECK_FALSE(depths.NotePairing(0x18200000, 0x18000000, 10));
    CHECK_FALSE(depths.NotePairing(0x18200000, 0x18000000, 11));
    CHECK(depths.NotePairing(0x18200000, 0x18100000, 12));
    CHECK(depths.NotePairing(0x18200000, 0x18100000, 12 + DepthUseTracker::Thresholds::SHARED_FOR));
    CHECK_FALSE(depths.NotePairing(0x18200000, 0x18100000,
                                   12 + DepthUseTracker::Thresholds::SHARED_FOR + 1));
}

TEST_CASE("Vulkan::ConstantDrawColour static TEV evaluation", "[video_core]") {
    Pica::RegsInternal regs{};
    auto& fb = regs.framebuffer.framebuffer;
    auto& om = regs.framebuffer.output_merger;
    fb.allow_color_write.Assign(1);
    om.red_enable.Assign(1);
    om.green_enable.Assign(1);
    om.blue_enable.Assign(1);
    om.alpha_enable.Assign(1);
    om.logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);

    // Stage 0 outputs constant RGBA (0x20, 0x40, 0x60, 0xFF); stages 1..5 pass through Previous.
    auto& s0 = regs.texturing.tev_stage0;
    s0.color_op.Assign(Pica::TexturingRegs::TevStageConfig::Operation::Replace);
    s0.alpha_op.Assign(Pica::TexturingRegs::TevStageConfig::Operation::Replace);
    s0.color_source1.Assign(Pica::TexturingRegs::TevStageConfig::Source::Constant);
    s0.alpha_source1.Assign(Pica::TexturingRegs::TevStageConfig::Source::Constant);
    s0.const_r.Assign(0x20);
    s0.const_g.Assign(0x40);
    s0.const_b.Assign(0x60);
    s0.const_a.Assign(0xFF);
    for (auto* pass : {&regs.texturing.tev_stage1, &regs.texturing.tev_stage2,
                       &regs.texturing.tev_stage3, &regs.texturing.tev_stage4,
                       &regs.texturing.tev_stage5}) {
        pass->color_op.Assign(Pica::TexturingRegs::TevStageConfig::Operation::Replace);
        pass->alpha_op.Assign(Pica::TexturingRegs::TevStageConfig::Operation::Replace);
        pass->color_source1.Assign(Pica::TexturingRegs::TevStageConfig::Source::Previous);
        pass->alpha_source1.Assign(Pica::TexturingRegs::TevStageConfig::Source::Previous);
    }

    u32 why = 0;
    const auto c = Vulkan::ConstantDrawColour(regs, std::nullopt, &why);
    REQUIRE(c.has_value());
    CHECK(*c == std::array<u8, 4>{0x20, 0x40, 0x60, 0xFF});

    // Enabling depth write rejects plain colour clear (reason 5), unless depth_stencil_cleared is true.
    om.depth_write_enable.Assign(1);
    CHECK_FALSE(Vulkan::ConstantDrawColour(regs, std::nullopt, &why, false).has_value());
    CHECK(why == 5);
    CHECK(Vulkan::ConstantDrawColour(regs, std::nullopt, &why, true).has_value());
}

TEST_CASE("ScalePolicy per-screen target attribution, scissor inheritance, and expiry",
          "[video_core]") {
    using namespace VideoCore;
    ScalePolicy policy;
    const Common::ResolutionScale top_scale = Common::ResolutionScale::FromSteps(16);    // 4x
    const Common::ResolutionScale bottom_scale = Common::ResolutionScale::FromSteps(4);  // 1x
    const ScalePolicy::SurfaceInterval rows{0x18000000, 0x1804B000};
    const Common::Rectangle<s32> vp{0, 320, 240, 0};

    // Register top (screen 0) and bottom (screen 1) display buffers.
    policy.NoteShownBuffer(0x18100000, 240 * 400 * 3, 0);
    policy.NoteShownBuffer(0x18200000, 240 * 320 * 3, 1);
    CHECK(policy.ScreenOfBuffer(0x18100000) == 0);
    CHECK(policy.ScreenOfBuffer(0x18200000) == 1);
    CHECK(policy.ScreenOfBuffer(0x18300000) == -1);

    // Frame 1 (initial phase `after == -1`): unmarked use defaults to top_scale, then copy to
    // bottom screen marks it and records `buffer_outs.screen == 1`.
    auto& first_use = policy.NoteTargetUse(0x18000000, 240, 320, 0, vp, vp, [&] { return rows; });
    CHECK(policy.ScaleOf(first_use, top_scale, bottom_scale) == top_scale);
    policy.NoteCopiedOut(rows, 1);
    CHECK(policy.ScaleOf(first_use, top_scale, bottom_scale) == bottom_scale);

    // Frame 2 (steady-state phase `after == 1`): drawn and copied to bottom screen.
    policy.TickFrame(nullptr, top_scale, bottom_scale);
    auto& steady = policy.NoteTargetUse(0x18000000, 240, 320, 0, vp, vp, [&] { return rows; });
    policy.NoteCopiedOut(rows, 1);
    CHECK(policy.ScaleOf(steady, top_scale, bottom_scale) == bottom_scale);

    // A scissored sub-draw inside the steady-state bottom-marked use (`after == 1`) inherits
    // bottom_scale immediately on creation.
    const Common::Rectangle<s32> scissored{16, 200, 200, 16};
    const ScalePolicy::SurfaceInterval sub_rows{0x18002000, 0x18030000};
    auto& sub =
        policy.NoteTargetUse(0x18000000, 240, 320, 0, scissored, vp, [&] { return sub_rows; });
    CHECK(policy.ScaleOf(sub, top_scale, bottom_scale) == bottom_scale);

    // Equal top and bottom scales always return top_scale.
    CHECK(policy.ScaleOf(sub, top_scale, top_scale) == top_scale);

    // After TARGET_USE_MARK_FRAMES + 1 frames without refresh, bottom mark expires back to
    // top_scale.
    for (u64 i = 0; i <= ScalePolicy::Thresholds::TARGET_USE_MARK_FRAMES; ++i) {
        policy.TickFrame(nullptr, top_scale, bottom_scale);
    }
    const auto& refreshed =
        policy.NoteTargetUse(0x18000000, 240, 320, 0, vp, vp, [&] { return rows; });
    CHECK(policy.ScaleOf(refreshed, top_scale, bottom_scale) == top_scale);
}

TEST_CASE("ScalePolicy matches display transfers with leading padded rows", "[video_core]") {
    using namespace VideoCore;
    ScalePolicy policy;
    const Common::ResolutionScale top_scale = Common::ResolutionScale::FromSteps(18);   // 4.5x
    const Common::ResolutionScale bottom_scale = Common::ResolutionScale::FromSteps(4); // 1x

    // New Super Mario Bros. 2 transfers 256x416 (0x34000 bytes) starting 16 rows (0x2000 bytes)
    // before the 400 visible rows shown by the top LCD, immediately adjacent to a bottom buffer.
    policy.NoteShownBuffer(0x18002000, 0x32000, 0);
    policy.NoteShownBuffer(0x18036000, 0x32000, 0);
    policy.NoteShownBuffer(0x18068000, 0x28000, 1);

    CHECK(policy.ScreenOfBuffer(ScalePolicy::SurfaceInterval{0x18000000, 0x18034000}) == 0);
    CHECK(policy.ScreenOfBuffer(ScalePolicy::SurfaceInterval{0x18034000, 0x18068000}) == 0);
    CHECK(policy.ScreenOfBuffer(ScalePolicy::SurfaceInterval{0x18068000, 0x18090000}) == 1);

    // Top screen renders into 180B8000 (256x416, visible rows 180BA000..180EBF00), transfers to
    // top display buffer (0x18000000..0x18034000), and then an overlapping slice
    // (180C4000..180EC000) is transferred to the bottom display buffer with no bottom draws.
    // The top target must stay at top_scale rather than being misattributed to bottom_scale.
    const Common::Rectangle<s32> top_vp{0, 400, 240, 0};
    const ScalePolicy::SurfaceInterval top_rows{0x180BA000, 0x180EBF00};
    for (int frame = 0; frame < 5; ++frame) {
        auto& use =
            policy.NoteTargetUse(0x180B8000, 256, 416, 3, top_vp, top_vp, [&] { return top_rows; });
        CHECK(policy.ScaleOf(use, top_scale, bottom_scale) == top_scale);

        const int top_screen =
            policy.ScreenOfBuffer(ScalePolicy::SurfaceInterval{0x18000000, 0x18034000});
        REQUIRE(top_screen == 0);
        policy.NoteCopiedOut(ScalePolicy::SurfaceInterval{0x180B8000, 0x180EC000}, top_screen);

        const int bot_screen =
            policy.ScreenOfBuffer(ScalePolicy::SurfaceInterval{0x18068000, 0x18090000});
        REQUIRE(bot_screen == 1);
        policy.NoteCopiedOut(ScalePolicy::SurfaceInterval{0x180C4000, 0x180EC000}, bot_screen);

        CHECK(policy.ScaleOf(use, top_scale, bottom_scale) == top_scale);
        policy.TickFrame(nullptr, top_scale, bottom_scale);
    }
}

TEST_CASE("DepthStorePolicy unread streak, partial CutOff, miss backoff, and AlwaysStore",
          "[video_core]") {
    using namespace Vulkan;
    DepthStorePolicy policy;
    constexpr u64 IMG = 0xDEADBEEF;
    const PassRect full{0, 0, 240, 400};
    const PassRect top_half{0, 0, 240, 200};
    const PassRect bot_half{0, 200, 240, 200};

    // 1. Warm up UNREAD_TO_TRUST (60) passes that each overwrite without loading.
    u64 pass_num = 1;
    for (u32 i = 0; i < DepthStorePolicy::Thresholds::UNREAD_TO_TRUST; ++i) {
        const auto res = policy.BeginPass(IMG, full, /*loads=*/false, pass_num++);
        CHECK(res.pass_index == 0);
        CHECK_FALSE(res.may_omit_store);
        CHECK_FALSE(res.loaded_dropped);
        policy.EndPass(IMG, res.pass_index, full, /*stored=*/true, "next", pass_num);
    }

    // 2. Pass 61 overwrites pass 60 -> unread reaches 60 -> may_omit_store becomes true!
    const auto omit = policy.BeginPass(IMG, full, /*loads=*/false, pass_num++);
    CHECK(omit.pass_index == 0);
    CHECK(omit.may_omit_store);
    policy.EndPass(IMG, omit.pass_index, full, /*stored=*/false, "end", pass_num);
    CHECK(policy.HasLeftUnstored(IMG, &full));

    // 3. Partial clear of top_half trims dropped rect to bot_half (via RectCutOff).
    policy.NoteCleared(IMG, top_half);
    CHECK_FALSE(policy.HasLeftUnstored(IMG, &top_half));
    CHECK(policy.HasLeftUnstored(IMG, &bot_half));

    // 4. Loading pass + draw testing depth in bot_half triggers first miss -> 60,000-pass backoff!
    const auto load_res = policy.BeginPass(IMG, full, /*loads=*/true, pass_num++);
    CHECK(load_res.loaded_dropped);
    CHECK_FALSE(policy.NoteDepthTested(IMG, full, bot_half, pass_num));
    CHECK(policy.MissCount(IMG) == 1);
    CHECK_FALSE(policy.HasLeftUnstored(IMG));

    // Even after 60 more unread passes, store elision stays blocked during PASSES_AFTER_MISS.
    for (u32 i = 0; i <= DepthStorePolicy::Thresholds::UNREAD_TO_TRUST; ++i) {
        const auto res = policy.BeginPass(IMG, full, /*loads=*/false, pass_num++);
        CHECK_FALSE(res.may_omit_store);
        policy.EndPass(IMG, res.pass_index, full, /*stored=*/true, "next", pass_num);
    }

    // 5. After backoff expires, elision resumes; a 2nd miss disables it permanently.
    pass_num += DepthStorePolicy::Thresholds::PASSES_AFTER_MISS;
    const auto resumed = policy.BeginPass(IMG, full, /*loads=*/false, pass_num++);
    CHECK(resumed.may_omit_store);
    policy.EndPass(IMG, resumed.pass_index, full, /*stored=*/false, "end", pass_num);
    policy.NoteExternalRead(IMG, &full, "blit", pass_num);
    CHECK(policy.MissCount(IMG) == 2);

    // AlwaysStore permanently blocks a fresh image.
    constexpr u64 IMG2 = 0xCAFEBABE;
    CHECK(policy.AlwaysStore(IMG2));
    CHECK_FALSE(policy.AlwaysStore(IMG2));
    for (u32 i = 0; i <= DepthStorePolicy::Thresholds::UNREAD_TO_TRUST; ++i) {
        const auto res = policy.BeginPass(IMG2, full, /*loads=*/false, pass_num++);
        CHECK_FALSE(res.may_omit_store);
        policy.EndPass(IMG2, res.pass_index, full, /*stored=*/true, "next", pass_num);
    }
}

TEST_CASE("PassSuspendPolicy comes-back learning, other_work interruption, and failure backoff",
          "[video_core]") {
    using namespace Vulkan;
    PassSuspendPolicy policy;
    constexpr u64 TARGET = 0x10002;

    CHECK_FALSE(policy.ComesBackTo(TARGET, 10));

    // Interrupted by non-draw work (other_work): does NOT learn comes-back.
    policy.NotePassLeft(TARGET, 10);
    policy.NoteOtherWork();
    policy.NotePassBeginsLoading(TARGET, 15);
    CHECK_FALSE(policy.ComesBackTo(TARGET, 15));

    // Clean leave + reload within COMES_BACK_WITHIN (64) passes: learns comes-back!
    policy.NotePassLeft(TARGET, 20);
    policy.NotePassBeginsLoading(TARGET, 30);
    CHECK(policy.ComesBackTo(TARGET, 30));

    // 3 consecutive wasted suspensions block TARGET for COMES_BACK_BLOCKED_FOR passes.
    policy.NotePassWentOn(TARGET, false, 35);
    CHECK(policy.ComesBackTo(TARGET, 35));
    policy.NotePassWentOn(TARGET, false, 36);
    CHECK(policy.ComesBackTo(TARGET, 36));
    policy.NotePassWentOn(TARGET, false, 37);
    CHECK_FALSE(policy.ComesBackTo(TARGET, 37));

    // Blocked even if it leaves and reloads before COMES_BACK_BLOCKED_FOR elapses.
    policy.NotePassLeft(TARGET, 50);
    policy.NotePassBeginsLoading(TARGET, 55);
    CHECK_FALSE(policy.ComesBackTo(TARGET, 55));

    // After COMES_BACK_BLOCKED_FOR elapses, learning works again.
    const u64 after_block = 37 + PassSuspendPolicy::Thresholds::COMES_BACK_BLOCKED_FOR;
    policy.NotePassLeft(TARGET, after_block);
    policy.NotePassBeginsLoading(TARGET, after_block + 5);
    CHECK(policy.ComesBackTo(TARGET, after_block + 5));
}

TEST_CASE("ResolutionPolicy: overload step-down, roomy step-up, patience doubling, and model flip",
          "[video_core]") {
    using namespace VideoCore;
    using T = ResolutionPolicy::Thresholds;
    ResolutionPolicy policy;
    const auto asked = Common::ResolutionScale::Whole(4); // max reduction = 2 (down to 2x)
    CHECK(ResolutionPolicy::MostReduction(asked) == 2);

    const ResolutionPolicy::WindowMetrics hot{
        .load = 0.96f, .waited = 0.25f, .frame_rate = 0.9f, .behind = true};
    const ResolutionPolicy::WindowMetrics cool{
        .load = 0.30f, .waited = 0.0f, .frame_rate = 1.0f, .behind = false};

    // 1. Overload for OVERLOADED_WINDOWS (3) lowers reduction 0 -> 1 and flips GPU model on after 2.
    u32 reduction = 0;
    bool model_costs = false;
    for (u32 i = 0; i < T::OVERLOADED_WINDOWS - 1; ++i) {
        const auto d = policy.EvaluateWindow(hot, asked, reduction, true, true, model_costs, 1.0);
        CHECK(d.scale_action == ResolutionPolicy::ScaleAction::None);
        model_costs = d.model_costs_frames;
    }
    CHECK(model_costs); // flipped after MODEL_CHANGE_WINDOWS (2)
    const auto drop = policy.EvaluateWindow(hot, asked, reduction, true, true, model_costs, 1.0);
    CHECK(drop.scale_action == ResolutionPolicy::ScaleAction::Lowered);
    CHECK(drop.reduction == 1);
    reduction = drop.reduction;

    // 2. Settling windows ignore load before roomy windows count toward raise.
    for (u32 i = 0; i < T::SETTLING_WINDOWS; ++i) {
        const auto d = policy.EvaluateWindow(cool, asked, reduction, true, true, model_costs, 1.0);
        CHECK(d.scale_action == ResolutionPolicy::ScaleAction::None);
    }
    for (u32 i = 0; i < T::ROOMY_WINDOWS - 1; ++i) {
        const auto d = policy.EvaluateWindow(cool, asked, reduction, true, true, model_costs, 1.0);
        CHECK(d.scale_action == ResolutionPolicy::ScaleAction::None);
    }
    const auto raised = policy.EvaluateWindow(cool, asked, reduction, true, true, model_costs, 1.0);
    CHECK(raised.scale_action == ResolutionPolicy::ScaleAction::RaisedRoom);
    CHECK(raised.reduction == 0);
    reduction = raised.reduction;

    // 3. Failing immediately after an unproven raise doubles raise_patience (60 -> 120).
    for (u32 i = 0; i < T::SETTLING_WINDOWS; ++i) {
        (void)policy.EvaluateWindow(hot, asked, reduction, true, false, false, 1.0);
    }
    for (u32 i = 0; i < T::OVERLOADED_WINDOWS; ++i) {
        const auto d = policy.EvaluateWindow(hot, asked, reduction, true, false, false, 1.0);
        reduction = d.reduction;
    }
    CHECK(reduction == 1);
    CHECK(policy.RaisePatience() == T::CALM_WINDOWS * 2);
}

TEST_CASE("DownscaledTargetPolicy: half-scale X/XY, stride-safe full-size use, per-viewport split",
          "[video_core]") {
    using namespace VideoCore;
    DownscaledTargetPolicy policy;

    auto make_params = [](PAddr addr, u32 w, u32 h, u32 stride) {
        SurfaceParams p{};
        p.addr = addr;
        p.width = w;
        p.height = h;
        p.stride = stride;
        p.is_tiled = true;
        p.pixel_format = PixelFormat::RGBA8;
        p.UpdateParams();
        return p;
    };

    const auto buf = make_params(0x18000000, 480, 400, 480);
    const Common::Rectangle<u32> full_vp{0, 400, 480, 0};
    const Common::Rectangle<u32> small_vp{0, 320, 240, 0};

    // 1. Half-X display transfer marks target half_x only.
    CHECK(policy.NoteDisplayTransferSource(buf, /*half_x=*/true, /*half_y=*/false));
    const auto d1 = policy.EvaluateScale(buf, full_vp);
    CHECK(d1.found);
    CHECK(d1.half_x);
    CHECK_FALSE(d1.half_y);

    // 2. Full-size use with a DIFFERENT stride (Luigi's Mansion) does NOT invalidate half-scale!
    const auto diff_stride = make_params(0x18000000, 240, 320, 240);
    CHECK_FALSE(policy.NoteFullSizeUse(diff_stride));

    // 3. Full-size use with the SAME stride invalidates half-scale for small_vp while preserving
    // full_vp's recorded half-scale outcome (Majora's Mask split-screen).
    (void)policy.EvaluateScale(buf, small_vp);
    CHECK(policy.NoteFullSizeUse(buf));
    const auto d_small = policy.EvaluateScale(buf, small_vp);
    CHECK(d_small.found);
    CHECK_FALSE(d_small.half_x);
    CHECK_FALSE(d_small.half_y);
}

TEST_CASE("LateReadbackPolicy: pixel cap, streak promotion, gap reset, and once-only notify",
          "[video_core]") {
    using namespace VideoCore;
    using T = LateReadbackPolicy::Thresholds;
    LateReadbackPolicy policy;

    CHECK(LateReadbackPolicy::IsEligible(16, 16, 1));
    CHECK_FALSE(LateReadbackPolicy::IsEligible(32, 32, 1));
    CHECK_FALSE(LateReadbackPolicy::IsEligible(8, 8, 2));

    constexpr PAddr ADDR = 0x18050000;
    constexpr u32 SIZE = 1024;

    // Reads with a gap > LATE_FRAME_GAP reset streak instead of promoting.
    CHECK_FALSE(policy.NoteRead(ADDR, SIZE, 1).promoted);
    CHECK_FALSE(policy.NoteRead(ADDR, SIZE, 10).promoted);

    // Build LATE_STREAK (8) consecutive recurring frames -> promotes on frame 8!
    for (u64 f = 11; f < 10 + T::LATE_STREAK - 1; ++f) {
        const auto d = policy.NoteRead(ADDR, SIZE, f);
        CHECK_FALSE(d.promoted);
        CHECK_FALSE(d.newly_promoted);
    }
    const auto first_promote = policy.NoteRead(ADDR, SIZE, 10 + T::LATE_STREAK - 1);
    CHECK(first_promote.promoted);
    CHECK(first_promote.newly_promoted);

    // Subsequent reads stay promoted with newly_promoted == false.
    const auto second = policy.NoteRead(ADDR, SIZE, 10 + T::LATE_STREAK);
    CHECK(second.promoted);
    CHECK_FALSE(second.newly_promoted);
}

TEST_CASE("Vulkan::InPlaceData: calm trial promotion, write invalidation, and GPU wait tick",
          "[video_core]") {
    u32 watch_on = 0;
    u32 watch_off = 0;
    u32 settled = 0;
    Vulkan::InPlaceData in_place{
        [&](PAddr, u32, bool watch) { (watch ? watch_on : watch_off)++; },
        [&](PAddr, u32) { settled++; },
        /*log=*/false,
    };

    constexpr PAddr VERT_ADDR = 0x20004000; // FCRAM page
    constexpr u32 VERT_SIZE = 256;

    // 1. Fresh page enters Trial (copied for CALM_FRAMES = 30 frames), watched once.
    CHECK_FALSE(in_place.Use(VERT_ADDR, VERT_SIZE, /*tick=*/1));
    CHECK(watch_on == 1);
    for (u32 f = 1; f < 30; ++f) {
        in_place.OnFrame();
        CHECK_FALSE(in_place.Use(VERT_ADDR, VERT_SIZE, /*tick=*/1 + f));
    }

    // 2. On frame 30 it promotes to InPlace and settles once!
    in_place.OnFrame();
    CHECK(in_place.Use(VERT_ADDR, VERT_SIZE, /*tick=*/50));
    CHECK(settled == 1);
    const u64 gen_before = in_place.Generation();

    // 3. CPU write while GPU is at tick 40 (< last_use 50) returns wait tick 50, unwatches,
    // bumps generation, and forces copied mode again.
    CHECK(in_place.OnWrite(VERT_ADDR, VERT_SIZE, /*gpu_tick=*/40) == 50);
    CHECK(watch_off == 1);
    CHECK(in_place.Generation() == gen_before + 1);
    CHECK_FALSE(in_place.Use(VERT_ADDR, VERT_SIZE, /*tick=*/51));
}

TEST_CASE("Vulkan::StandIn::Configure covers Gas, LogicOp, ProcTex, OwnPixel, BlendEmul, CustomNormal",
          "[video_core]") {
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using BlendEq = Pica::FramebufferRegs::BlendEquation;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;
    using Source = Pica::TexturingRegs::TevStageConfig::Source;

    Pica::RegsInternal regs{};
    regs.lighting.disable.Assign(1);
    regs.framebuffer.output_merger.alphablend_enable.Assign(1);
    regs.texturing.tev_stage0.color_op.Assign(Pica::TexturingRegs::TevStageConfig::Operation::Replace);
    regs.texturing.tev_stage0.color_source1.Assign(Source::PrimaryColor);

    const auto make_fs = [&] {
        Pica::Shader::FSConfig fs{regs};
        fs.framebuffer.depth_from_viewport.Assign(1);
        return fs;
    };

    Vulkan::StandInConfig cfg{};
    u32 variant = 0;
    Pica::Shader::UserConfig user{};

    SECTION("Plain unlit + Gas fog + LogicOp emulation stay in hot plain variants") {
        auto fs = make_fs();
        fs.texture.fog_mode.Assign(Pica::TexturingRegs::FogMode::Gas);
        fs.framebuffer.logic_op.Assign(LogicOp::CopyInverted);
        REQUIRE(Vulkan::StandInConfigure(fs, user, TextureType::Texture2D, 2, cfg, variant));
        CHECK(variant == Vulkan::STAND_IN_LIT_VARIANTS);
        CHECK(cfg.frame.w == 3);
        CHECK(cfg.stage_count.y == 2);
        CHECK(cfg.stage_count.z == 3);
        CHECK(Vulkan::StandInShadingRateOf(Vulkan::StandInShaderId(variant, 2)) == 2);
    }

    SECTION("ProcTex selects dedicated unlit/lit ProcTex variants with coarse shading") {
        auto pt_regs = regs;
        pt_regs.texturing.tev_stage0.color_source1.Assign(Source::Texture3);
        Pica::Shader::FSConfig fs{pt_regs};
        fs.framebuffer.depth_from_viewport.Assign(1);
        fs.proctex.enable.Assign(1);
        fs.proctex.lut_width = 128;
        fs.proctex.noise_enable.Assign(1);
        fs.proctex.separate_alpha.Assign(1);
        REQUIRE(Vulkan::StandInConfigure(fs, user, TextureType::Texture2D, 2, cfg, variant));
        CHECK(variant == Vulkan::STAND_IN_PROCTEX_UNLIT_VARIANT);
        CHECK((cfg.proctex_0.x & 1) == 1);
        CHECK((cfg.proctex_0.x & 8) == 8);
        CHECK((cfg.proctex_0.x & 16) == 16);
        CHECK(cfg.proctex_0.w == 128);
        CHECK(cfg.stage_count.y == 2);

        fs.lighting.enable.Assign(1);
        REQUIRE(Vulkan::StandInConfigure(fs, user, TextureType::Shadow2D, 2, cfg, variant));
        CHECK(variant == Vulkan::STAND_IN_PROCTEX_LIT_BASE + 1);
        CHECK(Vulkan::StandInShadingRateOf(Vulkan::StandInShaderId(variant, 2)) == 2);

        // Shadow target with ProcTex also covered (at forced 1x1 rate).
        fs.framebuffer.shadow_rendering.Assign(1);
        REQUIRE(Vulkan::StandInConfigure(fs, user, TextureType::Texture2D, 2, cfg, variant));
        CHECK(variant == Vulkan::STAND_IN_SHADOW_BASE);
        CHECK(cfg.stage_count.y == 0);
        CHECK(Vulkan::StandInShadingRateOf(Vulkan::StandInShaderId(variant, 2)) == 0);
    }

    SECTION("OwnPixel and BlendEmul select fast unlit vs full variants and force 1x1 rate") {
        auto fs = make_fs();
        fs.texture.own_pixel.Assign(1);
        REQUIRE(Vulkan::StandInConfigure(fs, user, TextureType::Texture2D, 2, cfg, variant));
        CHECK(variant == Vulkan::STAND_IN_OWN_PIXEL_FAST_VARIANT);
        CHECK(cfg.stage_count.w == 1);
        CHECK(cfg.stage_count.y == 0);
        CHECK(Vulkan::StandInShadingRateOf(Vulkan::StandInShaderId(variant, 2)) == 0);

        fs.lighting.enable.Assign(1);
        REQUIRE(Vulkan::StandInConfigure(fs, user, TextureType::Texture2D, 2, cfg, variant));
        CHECK(variant == Vulkan::STAND_IN_OWN_PIXEL_FULL_VARIANT);
        CHECK(cfg.stage_count.y == 0);

        auto fs_blend = make_fs();
        fs_blend.framebuffer.requested_rgb_blend.eq = BlendEq::Min;
        fs_blend.framebuffer.requested_rgb_blend.src_factor = BlendFactor::SourceAlpha;
        fs_blend.framebuffer.requested_rgb_blend.dst_factor = BlendFactor::One;
        REQUIRE(Vulkan::StandInConfigure(fs_blend, user, TextureType::Texture2D, 2, cfg, variant));
        CHECK(variant == Vulkan::STAND_IN_BLEND_FAST_VARIANT);
        CHECK(cfg.blend.x == 1);
        CHECK((cfg.blend.y & 255) == static_cast<s32>(BlendFactor::SourceAlpha));
        CHECK((cfg.blend.y >> 8) == static_cast<s32>(BlendFactor::One));
        CHECK(cfg.stage_count.y == 0);
        CHECK(Vulkan::StandInShadingRateOf(Vulkan::StandInShaderId(variant, 2)) == 0);
    }

    SECTION("CustomNormal and ShadowCube refusal") {
        auto fs = make_fs();
        fs.lighting.enable.Assign(1);
        user.use_custom_normal.Assign(1);
        REQUIRE(Vulkan::StandInConfigure(fs, user, TextureType::Texture2D, 2, cfg, variant));
        CHECK(variant == Vulkan::STAND_IN_CUSTOM_NORMAL_VARIANT);
        CHECK(cfg.lighting.y == 3);
        CHECK(cfg.stage_count.y == 2);

        user.raw = 0;
        CHECK_FALSE(Vulkan::StandInConfigure(fs, user, TextureType::ShadowCube, 2, cfg, variant));
        CHECK(Vulkan::StandInWhyNotKnown(fs, user, TextureType::ShadowCube) != nullptr);
    }
}

TEST_CASE("SPIRV::GenerateVertexShader emits valid SPIR-V 1.3 across all PICA VS ops and control flow",
          "[video_core]") {
    using namespace Pica::Shader::Generator;
    using nihstro::Instruction;
    using nihstro::OpCode;

    const auto make_swizzle = [](u32 dest_mask, u32 s1x = 0, u32 s1y = 1, u32 s1z = 2, u32 s1w = 3,
                                 bool neg1 = false, u32 s2x = 0, u32 s2y = 1, u32 s2z = 2,
                                 u32 s2w = 3, bool neg2 = false, u32 s3x = 0, u32 s3y = 1,
                                 u32 s3z = 2, u32 s3w = 3, bool neg3 = false) -> u32 {
        const u32 s1 = (s1x << 6) | (s1y << 4) | (s1z << 2) | s1w;
        const u32 s2 = (s2x << 6) | (s2y << 4) | (s2z << 2) | s2w;
        const u32 s3 = (s3x << 6) | (s3y << 4) | (s3z << 2) | s3w;
        return (dest_mask & 0xFu) | (neg1 ? (1u << 4) : 0u) | (s1 << 5) |
               (neg2 ? (1u << 13) : 0u) | (s2 << 14) | (neg3 ? (1u << 22) : 0u) | (s3 << 23);
    };

    const auto arith = [](OpCode::Id op, u32 dest, u32 src1, u32 src2, u32 swz, u32 addr = 0) -> u32 {
        Instruction ins{};
        ins.opcode.Assign(op);
        ins.common.dest.Assign(dest);
        ins.common.src1.Assign(src1);
        ins.common.src2.Assign(src2);
        ins.common.operand_desc_id.Assign(swz);
        ins.common.address_register_index.Assign(addr);
        return ins.hex;
    };

    const auto mad_op = [](OpCode::Id op, u32 dest, u32 src1, u32 src2, u32 src3, u32 swz,
                           u32 addr = 0) -> u32 {
        Instruction ins{};
        ins.opcode.Assign(op);
        ins.mad.dest.Assign(dest);
        ins.mad.src1.Assign(src1);
        ins.mad.src2.Assign(src2);
        ins.mad.src3.Assign(src3);
        ins.mad.operand_desc_id.Assign(swz);
        ins.mad.address_register_index.Assign(addr);
        return ins.hex;
    };

    const auto flow = [](OpCode::Id op, u32 dest, u32 num, u32 uniform_id = 0,
                         Instruction::FlowControlType::Op cop =
                             Instruction::FlowControlType::Op::JustX,
                         u32 refx = 1, u32 refy = 1) -> u32 {
        Instruction ins{};
        ins.opcode.Assign(op);
        ins.flow_control.dest_offset.Assign(dest);
        ins.flow_control.num_instructions.Assign(num);
        ins.flow_control.bool_uniform_id.Assign(uniform_id);
        ins.flow_control.op.Assign(cop);
        ins.flow_control.refx.Assign(refx);
        ins.flow_control.refy.Assign(refy);
        return ins.hex;
    };

    const auto check_spv = [](const char* tag, const Pica::ShaderSetup& setup,
                              const PicaVSConfig& cfg, const ExtraVSConfig& extra) {
        const auto spv = SPIRV::GenerateVertexShader(setup, cfg, extra);
        REQUIRE(spv.size() >= 10);
        CHECK(spv[0] == 0x07230203u); // SPIR-V magic
        CHECK(spv[1] == 0x00010300u); // SPIR-V 1.3
        if (const char* dump_dir = std::getenv("AZAHAR_DUMP_TEST_SPV"); dump_dir && *dump_dir) {
            const std::string spv_path = std::string(dump_dir) + "/" + tag + ".spv";
            std::ofstream out(spv_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(spv.data()),
                      static_cast<std::streamsize>(spv.size() * sizeof(u32)));
            const std::string glsl = GLSL::GenerateVertexShader(setup, cfg, extra);
            if (!glsl.empty()) {
                const std::string glsl_path = std::string(dump_dir) + "/" + tag + ".vert";
                std::ofstream gout(glsl_path);
                gout << "#version 450\n#define VULKAN 1\n" << glsl;
            }
        }
        return spv;
    };

    const auto make_base_config = [](Pica::RegsInternal& regs, Pica::ShaderSetup& setup,
                                     bool wide = false) {
        regs.rasterizer.vs_output_total.Assign(3);
        regs.vs.output_mask.Assign(0x7);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::POSITION_W);
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::COLOR_R);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::COLOR_G);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::COLOR_B);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::COLOR_A);
        regs.rasterizer.vs_output_attributes[2].map_x.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::TEXCOORD0_U);
        regs.rasterizer.vs_output_attributes[2].map_y.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::TEXCOORD0_V);
        PicaVSConfig cfg{regs, setup};
        cfg.state.wide_top_screen = wide ? 1 : 0;
        return cfg;
    };

    const auto make_extra = [](bool sanitize_mul, bool use_gs, bool clip_planes) {
        ExtraVSConfig extra{};
        extra.use_clip_planes = clip_planes ? 1 : 0;
        extra.use_geometry_shader = use_gs ? 1 : 0;
        extra.sanitize_mul = sanitize_mul ? 1 : 0;
        extra.separable_shader = 1;
        extra.load_flags.fill(AttribLoadFlags::Float);
        extra.load_flags[1] = AttribLoadFlags::Sint | AttribLoadFlags::ZeroW;
        extra.load_flags[2] = AttribLoadFlags::Uint;
        return extra;
    };

    SECTION("Full arithmetic, swizzles, partial masks, sanitize_mul, wide, clip, GS passthrough") {
        Pica::RegsInternal regs{};
        Pica::ShaderSetup setup{};
        Pica::SwizzleData swz{};
        swz[0] = make_swizzle(0xF);                                // xyzw, identity
        swz[1] = make_swizzle(0x8, 3, 2, 1, 0, true);              // .x only, negated wzyx
        swz[2] = make_swizzle(0xE, 0, 1, 2, 3, false, 1, 1, 1, 1); // .xyz (3 comps)
        swz[3] = make_swizzle(0x3, 0, 1, 2, 3, false, 0, 1, 2, 3, true); // .zw (2 comps)
        setup.UpdateSwizzleData(swz, 4);

        Pica::ProgramCode code{};
        u32 pc = 0;
        code[pc++] = arith(OpCode::Id::MOV, 0x10, 0x00, 0x00, 0);          // r0 = v0
        code[pc++] = arith(OpCode::Id::ADD, 0x11, 0x01, 0x20, 0);          // r1 = v1 + c0
        code[pc++] = arith(OpCode::Id::MUL, 0x12, 0x10, 0x11, 0);          // r2 = r0 * r1
        code[pc++] = arith(OpCode::Id::FLR, 0x12, 0x12, 0x00, 2);          // r2.xyz = floor(r2)
        code[pc++] = arith(OpCode::Id::MAX, 0x12, 0x12, 0x02, 3);          // r2.zw = max(r2, -v2)
        code[pc++] = arith(OpCode::Id::MIN, 0x12, 0x12, 0x21, 0);          // r2 = min(r2, c1)
        code[pc++] = arith(OpCode::Id::DP3, 0x13, 0x10, 0x22, 1);          // r3.x = dp3
        code[pc++] = arith(OpCode::Id::DP4, 0x13, 0x10, 0x23, 2);          // r3.xyz = dp4
        code[pc++] = arith(OpCode::Id::DPH, 0x13, 0x10, 0x24, 3);          // r3.zw = dph
        code[pc++] = arith(OpCode::Id::RCP, 0x14, 0x13, 0x00, 1);          // r4.x = 1/r3.x
        code[pc++] = arith(OpCode::Id::RSQ, 0x14, 0x13, 0x00, 2);          // r4.xyz = rsq
        code[pc++] = arith(OpCode::Id::EX2, 0x15, 0x14, 0x00, 1);          // r5.x = exp2
        code[pc++] = arith(OpCode::Id::LG2, 0x15, 0x15, 0x00, 3);          // r5.zw = log2
        code[pc++] = arith(OpCode::Id::SGE, 0x16, 0x10, 0x11, 0);          // r6 = sge
        code[pc++] = arith(OpCode::Id::SLT, 0x16, 0x16, 0x12, 2);          // r6.xyz = slt
        code[pc++] = mad_op(OpCode::Id::MAD, 0x00, 0x10, 0x11, 0x25, 0);   // o0 = r0*r1 + c5
        code[pc++] = mad_op(OpCode::Id::MADI, 0x01, 0x12, 0x26, 0x16, 2);  // o1.xyz = mad inv
        code[pc++] = arith(OpCode::Id::MOV, 0x02, 0x15, 0x00, 3);          // o2.zw = r5
        code[pc++] = flow(OpCode::Id::END, 0, 0);
        setup.UpdateProgramCode(code, pc);

        const auto cfg = make_base_config(regs, setup, true);
        check_spv("vs_arith_fast", setup, cfg, make_extra(false, false, true));
        check_spv("vs_arith_sane", setup, cfg, make_extra(true, false, true));
        check_spv("vs_arith_gs", setup, cfg, make_extra(false, true, false));
    }

    SECTION("MOVA, relative uniform addressing, LOOP, CMP, IFC/IFU, CALL, forward & backward JMP") {
        Pica::RegsInternal regs{};
        Pica::ShaderSetup setup{};
        Pica::SwizzleData swz{};
        swz[0] = make_swizzle(0xF);
        swz[1] = make_swizzle(0xC); // .xy for MOVA
        setup.UpdateSwizzleData(swz, 2);

        // Program 1: MOVA + LOOP + CMP + IFC/IFU + CALL + forward JMP (straight_jumps = true)
        Pica::ProgramCode code{};
        u32 pc = 0;
        code[pc++] = arith(OpCode::Id::MOVA, 0x00, 0x00, 0x00, 1); // addr.xy = ivec2(v0)
        code[pc++] = arith(OpCode::Id::MOV, 0x10, 0x20, 0x00, 0, 1); // r0 = c[0 + a0.x]
        code[pc++] = arith(OpCode::Id::ADD, 0x10, 0x10, 0x21, 0, 2); // r0 += c[1 + a0.y]
        // LOOP i0 from pc+1 (4) to dest_offset (5) inclusive
        code[pc++] = flow(OpCode::Id::LOOP, 5, 0, 0);
        code[pc++] = arith(OpCode::Id::ADD, 0x10, 0x10, 0x22, 0, 3); // r0 += c[2 + aL]
        code[pc++] = arith(OpCode::Id::NOP, 0, 0, 0, 0);
        // CMP with different x/y ops
        {
            Instruction cmp{};
            cmp.opcode.Assign(OpCode::Id::CMP);
            cmp.common.src1.Assign(0x10);
            cmp.common.src2.Assign(0x23);
            cmp.common.operand_desc_id.Assign(0);
            cmp.common.compare_op.x.Assign(Instruction::Common::CompareOpType::Op::LessThan);
            cmp.common.compare_op.y.Assign(Instruction::Common::CompareOpType::Op::GreaterEqual);
            code[pc++] = cmp.hex;
        }
        // IFC (pc=7): if=[8..9), else=[9..10)
        code[pc++] = flow(OpCode::Id::IFC, 9, 1, 0, Instruction::FlowControlType::Op::And, 1, 0);
        code[pc++] = arith(OpCode::Id::ADD, 0x10, 0x10, 0x24, 0); // pc=8
        code[pc++] = arith(OpCode::Id::MUL, 0x10, 0x10, 0x25, 0); // pc=9
        // CALLU b1 -> sub at [15..17)
        code[pc++] = flow(OpCode::Id::CALLU, 15, 2, 1); // pc=10
        // Forward JMPC -> pc=13
        code[pc++] = flow(OpCode::Id::JMPC, 13, 0, 0, Instruction::FlowControlType::Op::JustX, 1, 1);
        code[pc++] = arith(OpCode::Id::ADD, 0x10, 0x10, 0x26, 0); // pc=12
        code[pc++] = arith(OpCode::Id::MOV, 0x00, 0x10, 0x00, 0); // pc=13
        code[pc++] = flow(OpCode::Id::END, 0, 0);                 // pc=14
        // Subroutine [15..17)
        code[pc++] = arith(OpCode::Id::ADD, 0x10, 0x10, 0x27, 0); // pc=15
        code[pc++] = arith(OpCode::Id::MOV, 0x01, 0x10, 0x00, 0); // pc=16
        setup.UpdateProgramCode(code, pc);

        auto cfg = make_base_config(regs, setup, false);
        check_spv("vs_flow_forward", setup, cfg, make_extra(false, false, true));
        // Also test bool specialization resolving CALLU
        cfg.state.bool_uniform_mask = 0x2;
        cfg.state.bool_uniform_values = 0x2;
        check_spv("vs_flow_spec", setup, cfg, make_extra(true, false, false));

        // Program 2: Backward jump (straight_jumps = false -> OpSwitch inside loop)
        Pica::ProgramCode back_code{};
        u32 bpc = 0;
        back_code[bpc++] = arith(OpCode::Id::MOV, 0x10, 0x00, 0x00, 0); // pc=0
        // pc=1: loop target
        back_code[bpc++] = arith(OpCode::Id::ADD, 0x10, 0x10, 0x20, 0); // pc=1
        back_code[bpc++] = flow(OpCode::Id::JMPU, 1, 0, 0);             // pc=2: if b0 jump back to 1
        back_code[bpc++] = arith(OpCode::Id::MOV, 0x00, 0x10, 0x00, 0); // pc=3
        back_code[bpc++] = flow(OpCode::Id::END, 0, 0);                 // pc=4
        Pica::ShaderSetup back_setup{};
        back_setup.UpdateSwizzleData(swz, 2);
        back_setup.UpdateProgramCode(back_code, bpc);
        const auto back_cfg = make_base_config(regs, back_setup, false);
        check_spv("vs_flow_backward", back_setup, back_cfg, make_extra(false, false, false));

        // Program 3: Non-ending program cleanly returns empty vector
        Pica::ProgramCode bad_code{};
        bad_code[0] = arith(OpCode::Id::MOV, 0x00, 0x00, 0x00, 0);
        Pica::ShaderSetup bad_setup{};
        bad_setup.UpdateSwizzleData(swz, 2);
        bad_setup.UpdateProgramCode(bad_code, 1);
        const auto bad_cfg = make_base_config(regs, bad_setup, false);
        CHECK(SPIRV::GenerateVertexShader(bad_setup, bad_cfg, make_extra(false, false, false))
                  .empty());
    }

    SECTION("TrivialVertexShader (narrow/wide, clip on/off) and FixedGeometryShader (clip on/off)") {
        const auto check_blob = [](const char* tag, const std::vector<u32>& spv,
                                   const std::string& glsl, const char* ext) {
            REQUIRE(spv.size() >= 10);
            CHECK(spv[0] == 0x07230203u); // SPIR-V magic
            CHECK(spv[1] == 0x00010300u); // SPIR-V 1.3
            if (const char* dump_dir = std::getenv("AZAHAR_DUMP_TEST_SPV");
                dump_dir && *dump_dir) {
                const std::string spv_path = std::string(dump_dir) + "/" + tag + ".spv";
                std::ofstream out(spv_path, std::ios::binary);
                out.write(reinterpret_cast<const char*>(spv.data()),
                          static_cast<std::streamsize>(spv.size() * sizeof(u32)));
                if (!glsl.empty()) {
                    const std::string glsl_path = std::string(dump_dir) + "/" + tag + ext;
                    std::ofstream gout(glsl_path);
                    gout << "#version 450\n#define VULKAN 1\n" << glsl;
                }
            }
        };

        check_blob("vs_trivial_narrow_clip", SPIRV::GenerateTrivialVertexShader(true, false),
                   GLSL::GenerateTrivialVertexShader(true, true, false), ".vert");
        check_blob("vs_trivial_wide_clip", SPIRV::GenerateTrivialVertexShader(true, true),
                   GLSL::GenerateTrivialVertexShader(true, true, true), ".vert");
        check_blob("vs_trivial_narrow_noclip", SPIRV::GenerateTrivialVertexShader(false, false),
                   GLSL::GenerateTrivialVertexShader(false, true, false), ".vert");

        Pica::RegsInternal gs_regs{};
        Pica::ShaderSetup gs_setup{};
        make_base_config(gs_regs, gs_setup, false);
        gs_regs.rasterizer.vs_output_total.Assign(4);
        gs_regs.vs.output_mask.Assign(0xF);
        gs_regs.rasterizer.vs_output_attributes[3].map_x.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::QUATERNION_X);
        gs_regs.rasterizer.vs_output_attributes[3].map_y.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::QUATERNION_Y);
        gs_regs.rasterizer.vs_output_attributes[3].map_z.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::QUATERNION_Z);
        gs_regs.rasterizer.vs_output_attributes[3].map_w.Assign(
            Pica::RasterizerRegs::VSOutputAttributes::QUATERNION_W);
        const PicaFixedGSConfig gs_cfg{gs_regs};
        const ExtraFixedGSConfig gs_clip{1, 1};
        const ExtraFixedGSConfig gs_noclip{0, 1};

        check_blob("gs_fixed_clip", SPIRV::GenerateFixedGeometryShader(gs_cfg, gs_clip),
                   GLSL::GenerateFixedGeometryShader(gs_cfg, gs_clip), ".geom");
        check_blob("gs_fixed_noclip", SPIRV::GenerateFixedGeometryShader(gs_cfg, gs_noclip),
                   GLSL::GenerateFixedGeometryShader(gs_cfg, gs_noclip), ".geom");
    }
}

TEST_CASE("BlurTapDetector recognizes vertex- and UV-shifted multi-draw taps and enforces guards",
          "[video_core]") {
    using Detector = VideoCore::BlurTapDetector;
    using TapDraw = Detector::TapDraw;
    Detector detector;

    const auto make_flipped_quad = [](f32 dx, f32 dy, PAddr src = 0x18400100,
                                      PAddr dst = 0x18404180, u32 size = 64) {
        const f32 s = static_cast<f32>(size);
        return TapDraw{
            .dst_addr = dst,
            .dst_width = size,
            .dst_height = size,
            .src_addr = src,
            .src_width = size,
            .src_height = size,
            .src_format = 0,
            .vp_width = s,
            .vp_height = s,
            .count = 4,
            .px = {s + dx, dx, s + dx, dx, 0.f, 0.f},
            .py = {dy, dy, s + dy, s + dy, 0.f, 0.f},
            .tx = {0.f, s, 0.f, s, 0.f, 0.f},
            .ty = {s, s, 0.f, 0.f, 0.f, 0.f},
        };
    };

    SECTION("Vertex-shifted 8-tap bloom ring (Stella Glow pattern)") {
        const std::array<std::pair<f32, f32>, 8> offsets = {{
            {-1.25f, -1.25f},
            {-1.25f, +1.25f},
            {+1.25f, +1.25f},
            {+1.25f, -1.25f},
            {0.f, +1.25f},
            {0.f, -1.25f},
            {+1.25f, 0.f},
            {-1.25f, 0.f},
        }};
        REQUIRE_FALSE(detector.NoteDraw(make_flipped_quad(offsets[0].first, offsets[0].second)));
        for (std::size_t i = 1; i < offsets.size(); ++i) {
            CHECK(detector.NoteDraw(make_flipped_quad(offsets[i].first, offsets[i].second)));
        }
    }

    SECTION("UV-shifted upright taps match identically") {
        const auto make_uv_quad = [](f32 du, f32 dv) {
            return TapDraw{
                .dst_addr = 0x18404180,
                .dst_width = 64,
                .dst_height = 64,
                .src_addr = 0x18400100,
                .src_width = 64,
                .src_height = 64,
                .src_format = 0,
                .vp_width = 64.f,
                .vp_height = 64.f,
                .count = 4,
                .px = {0.f, 64.f, 0.f, 64.f, 0.f, 0.f},
                .py = {0.f, 0.f, 64.f, 64.f, 0.f, 0.f},
                .tx = {du, 64.f + du, du, 64.f + du, 0.f, 0.f},
                .ty = {dv, dv, 64.f + dv, 64.f + dv, 0.f, 0.f},
            };
        };
        REQUIRE_FALSE(detector.NoteDraw(make_uv_quad(0.f, 0.f)));
        CHECK(detector.NoteDraw(make_uv_quad(1.f, 0.f)));
        CHECK(detector.NoteDraw(make_uv_quad(2.f, 0.f)));
    }

    SECTION("Rejects screen-sized targets, tiny sprites, scaled draws, and out-of-range steps") {
        // Screen-sized target (240x320 > MAX_BLUR_PIXELS)
        TapDraw screen = make_flipped_quad(0.f, 0.f);
        screen.dst_width = 240;
        screen.dst_height = 320;
        REQUIRE_FALSE(detector.NoteDraw(screen));
        screen = make_flipped_quad(1.f, 0.f);
        screen.dst_width = 240;
        screen.dst_height = 320;
        CHECK_FALSE(detector.NoteDraw(screen));

        // Tiny 16x16 sprite inside 64x64 viewport (< 50% coverage)
        const auto make_sprite = [](f32 dx) {
            return TapDraw{
                .dst_addr = 0x18404180,
                .dst_width = 64,
                .dst_height = 64,
                .src_addr = 0x18400100,
                .src_width = 64,
                .src_height = 64,
                .src_format = 0,
                .vp_width = 64.f,
                .vp_height = 64.f,
                .count = 4,
                .px = {dx, dx + 16.f, dx, dx + 16.f, 0.f, 0.f},
                .py = {0.f, 0.f, 16.f, 16.f, 0.f, 0.f},
                .tx = {0.f, 16.f, 0.f, 16.f, 0.f, 0.f},
                .ty = {0.f, 0.f, 16.f, 16.f, 0.f, 0.f},
            };
        };
        REQUIRE_FALSE(detector.NoteDraw(make_sprite(0.f)));
        CHECK_FALSE(detector.NoteDraw(make_sprite(1.f)));

        // Non-1:1 downsampling quad (2x texels per pixel)
        TapDraw scaled = make_flipped_quad(0.f, 0.f);
        for (f32& v : scaled.tx) {
            v *= 2.f;
        }
        REQUIRE_FALSE(detector.NoteDraw(scaled));
        TapDraw scaled2 = make_flipped_quad(1.f, 0.f);
        for (f32& v : scaled2.tx) {
            v *= 2.f;
        }
        CHECK_FALSE(detector.NoteDraw(scaled2));

        // Zero shift and oversized shift (> MOST_TEXEL_STEP)
        REQUIRE_FALSE(detector.NoteDraw(make_flipped_quad(0.f, 0.f)));
        CHECK_FALSE(detector.NoteDraw(make_flipped_quad(0.f, 0.f)));
        CHECK_FALSE(detector.NoteDraw(make_flipped_quad(8.f, 0.f)));

        // Reset clears streak
        REQUIRE_FALSE(detector.NoteDraw(make_flipped_quad(0.f, 0.f)));
        detector.Reset();
        CHECK_FALSE(detector.NoteDraw(make_flipped_quad(1.f, 0.f)));
    }
}

TEST_CASE("BlurTargetPolicy tracks native-scale blur buffers, depth opt-out, expiry, LRU, and reset",
          "[video_core]") {
    using Policy = VideoCore::BlurTargetPolicy;
    using T = Policy::Thresholds;
    Policy policy;

    const PAddr src = 0x18400100;
    const PAddr dst = 0x18404180;

    SECTION("Records pair, refreshes without re-adding, and expires after BUFFER_MEMORY_VBLANKS") {
        const auto first = policy.NoteBlurPair(src, 64, 64, dst, 64, 64, 10);
        CHECK(first.src_added);
        CHECK(first.dst_added);
        CHECK(policy.Count() == 2);

        const auto again = policy.NoteBlurPair(src, 64, 64, dst, 64, 64, 11);
        CHECK_FALSE(again.src_added);
        CHECK_FALSE(again.dst_added);

        CHECK(policy.IsNativeBlurTarget(src, 64, 64, 11));
        CHECK(policy.IsNativeBlurTarget(dst, 64, 64, 11 + T::BUFFER_MEMORY_VBLANKS));
        CHECK_FALSE(policy.IsNativeBlurTarget(dst, 64, 64, 11 + T::BUFFER_MEMORY_VBLANKS + 1));
    }

    SECTION("Depth use permanently opts that buffer out without affecting its partner") {
        (void)policy.NoteBlurPair(src, 64, 64, dst, 64, 64, 20);
        CHECK(policy.EvaluateFramebuffer(src, 64, 64, false, 20));
        CHECK_FALSE(policy.EvaluateFramebuffer(src, 64, 64, true, 20));
        CHECK_FALSE(policy.IsNativeBlurTarget(src, 64, 64, 20));
        CHECK(policy.EvaluateFramebuffer(dst, 64, 64, false, 20));
        CHECK(policy.IsNativeBlurTarget(dst, 64, 64, 20));
    }

    SECTION("Rejects oversized buffers, evicts LRU at cap, and Reset clears all state") {
        const auto big = policy.NoteBlurPair(0x18000000, 256, 512, dst, 64, 64, 1);
        CHECK_FALSE(big.src_added);
        CHECK_FALSE(big.dst_added);
        CHECK(policy.Empty());

        for (u32 i = 0; i < T::MAX_NATIVE_BLUR_TARGETS; ++i) {
            (void)policy.NoteBlurPair(0x18400000 + i * 0x1000, 64, 64,
                                      0x18400000 + i * 0x1000, 64, 64, 100 + i);
        }
        CHECK(policy.Count() == T::MAX_NATIVE_BLUR_TARGETS);
        const auto evict = policy.NoteBlurPair(0x18500000, 64, 64, 0x18500000, 64, 64, 200);
        CHECK(evict.src_added);
        CHECK(policy.Count() == T::MAX_NATIVE_BLUR_TARGETS);
        CHECK_FALSE(policy.IsNativeBlurTarget(0x18400000, 64, 64, 200));
        CHECK(policy.IsNativeBlurTarget(0x18500000, 64, 64, 200));

        policy.Reset();
        CHECK(policy.Empty());
    }
}

TEST_CASE("SubpixelCullPolicy culls flat 2D triangles missing 1x pixel centers and guards boundaries",
          "[video_core]") {
    using Policy = VideoCore::SubpixelCullPolicy;

    SECTION("Ridge Racer draw 130: keeps visible HUD quad and culls collapsed 0.5px banner") {
        const std::array<f32, 12> px = {
            47.f,   23.f,   47.f,   47.f,   23.f,   23.f,
            130.25f, 129.75f, 130.25f, 130.25f, 129.75f, 129.75f,
        };
        const std::array<f32, 12> py = {
            400.f, 400.f, 288.f, 288.f, 400.f, 288.f,
            372.f, 372.f, 28.f,  28.f,  372.f, 28.f,
        };
        const std::array<f32, 12> w = {
            1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
        };

        const auto d = Policy::EvaluateTriangleList(px, py, w);
        CHECK(d.any_culled);
        CHECK_FALSE(d.all_culled);
        CHECK(d.culled_triangle_mask == 0b1100ULL);
        CHECK(d.kept_vertex_count == 6);
    }

    SECTION("All-culled single quad sets all_culled on either X or Y collapse") {
        const std::array<f32, 6> px = {130.25f, 129.75f, 130.25f, 130.25f, 129.75f, 129.75f};
        const std::array<f32, 6> py = {372.f, 372.f, 28.f, 28.f, 372.f, 28.f};
        const std::array<f32, 6> w = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
        const auto dx = Policy::EvaluateTriangleList(px, py, w);
        CHECK(dx.any_culled);
        CHECK(dx.all_culled);
        CHECK(dx.kept_vertex_count == 0);

        // Swap X and Y: vertical collapsed strip [199.75, 200.25]
        const auto dy = Policy::EvaluateTriangleList(py, px, w);
        CHECK(dy.any_culled);
        CHECK(dy.all_culled);
    }

    SECTION("Preserves intervals touching or straddling any 1x half-integer pixel center") {
        CHECK(Policy::AxisMissesNativePixelCenters(129.75f, 130.25f));
        CHECK(Policy::AxisMissesNativePixelCenters(0.0f, 0.4f));
        CHECK_FALSE(Policy::AxisMissesNativePixelCenters(129.5f, 130.0f));
        CHECK_FALSE(Policy::AxisMissesNativePixelCenters(130.0f, 130.5f));
        CHECK_FALSE(Policy::AxisMissesNativePixelCenters(129.0f, 130.0f));
        CHECK_FALSE(Policy::AxisMissesNativePixelCenters(129.4f, 129.6f));
    }

    SECTION("Rejects perspective draws (varying w) and malformed inputs") {
        const std::array<f32, 3> px = {130.25f, 129.75f, 130.25f};
        const std::array<f32, 3> py = {372.f, 372.f, 28.f};
        const std::array<f32, 3> varying_w = {1.f, 1.f, 2.f};
        const auto d = Policy::EvaluateTriangleList(px, py, varying_w);
        CHECK_FALSE(d.any_culled);
        CHECK_FALSE(d.all_culled);

        const std::array<f32, 3> bad_w = {0.f, 0.f, 0.f};
        CHECK_FALSE(Policy::EvaluateTriangleList(px, py, bad_w).any_culled);
    }
}

TEST_CASE("MultiUnitFilterDetector identifies blur taps and bloom pyramid combines",
          "[video_core]") {
    using VideoCore::MultiUnitFilterDetector;
    auto make_quad = [](PAddr addr, u32 w, u32 h, f32 u0, f32 v0, f32 u1, f32 v1,
                        bool linear = true) {
        MultiUnitFilterDetector::UnitInfo u{};
        u.enabled = true;
        u.is_2d = true;
        u.linear_filter = linear;
        u.addr = addr;
        u.width = w;
        u.height = h;
        u.format = 0;
        u.tx = {u0, u1, u0, u1, u0, u1};
        u.ty = {v0, v0, v1, v0, v1, v1};
        return u;
    };

    SECTION("Axis-aligned and rotated/diagonal multi-tap blur draws match") {
        MultiUnitFilterDetector::Draw axis{};
        axis.count = 6;
        axis.units[0] = make_quad(0x18422000, 32, 64, 0.f, 0.f, 32.f, 64.f);
        axis.units[1] = make_quad(0x18422000, 32, 64, 1.f, 0.f, 33.f, 64.f);
        CHECK(MultiUnitFilterDetector::DetectUnits(axis) == 0b011u);

        MultiUnitFilterDetector::Draw diag1{};
        diag1.count = 6;
        diag1.units[0] = make_quad(0x18422000, 16, 32, 0.f, 0.f, 15.f, 25.f);
        diag1.units[1] = make_quad(0x18422000, 16, 32, 0.5f, -1.5f, 15.5f, 23.5f);
        diag1.units[2] = make_quad(0x18422000, 16, 32, -0.5f, 1.5f, 14.5f, 26.5f);
        CHECK(MultiUnitFilterDetector::DetectUnits(diag1) == 0b111u);

        MultiUnitFilterDetector::Draw diag2{};
        diag2.count = 6;
        diag2.units[0] = make_quad(0x18422000, 16, 32, 1.5f, 0.5f, 16.5f, 25.5f);
        diag2.units[1] = make_quad(0x18422000, 16, 32, -1.5f, -0.5f, 13.5f, 24.5f);
        CHECK(MultiUnitFilterDetector::DetectUnits(diag2) == 0b011u);
    }

    SECTION("Multi-level bloom pyramid atlas combine matches (Fire Emblem draw 156)") {
        MultiUnitFilterDetector::Draw pyramid{};
        pyramid.count = 6;
        pyramid.units[0] = make_quad(0x18412000, 128, 128, 0.f, 0.f, 60.f, 100.f);
        pyramid.units[1] = make_quad(0x18412000, 128, 128, 64.f, 0.f, 94.f, 50.f);
        pyramid.units[2] = make_quad(0x18412000, 128, 128, 96.f, 0.f, 111.f, 25.f);
        CHECK(MultiUnitFilterDetector::DetectUnits(pyramid) == 0b111u);
    }

    SECTION("Rejection guards exclude unrelated multi-unit draws") {
        MultiUnitFilterDetector::Draw nearest{};
        nearest.count = 6;
        nearest.units[0] = make_quad(0x18412000, 128, 128, 0.f, 0.f, 60.f, 100.f, false);
        nearest.units[1] = make_quad(0x18412000, 128, 128, 64.f, 0.f, 94.f, 50.f, false);
        CHECK(MultiUnitFilterDetector::DetectUnits(nearest) == 0u);

        MultiUnitFilterDetector::Draw far_apart{};
        far_apart.count = 6;
        far_apart.units[0] = make_quad(0x18412000, 128, 128, 0.f, 0.f, 32.f, 32.f);
        far_apart.units[1] = make_quad(0x18412000, 128, 128, 32.f, 0.f, 64.f, 32.f);
        CHECK(MultiUnitFilterDetector::DetectUnits(far_apart) == 0u);

        MultiUnitFilterDetector::Draw full_scene{};
        full_scene.count = 6;
        full_scene.units[0] = make_quad(0x18368000, 256, 512, 0.f, 0.f, 240.f, 400.f);
        full_scene.units[1] = make_quad(0x18368000, 256, 512, 1.f, 0.f, 241.f, 400.f);
        CHECK(MultiUnitFilterDetector::DetectUnits(full_scene) == 0u);

        MultiUnitFilterDetector::Draw diff_addr{};
        diff_addr.count = 6;
        diff_addr.units[0] = make_quad(0x18412000, 128, 128, 0.f, 0.f, 60.f, 100.f);
        diff_addr.units[1] = make_quad(0x18422000, 128, 128, 64.f, 0.f, 94.f, 50.f);
        CHECK(MultiUnitFilterDetector::CandidateUnits(diff_addr) == 0u);
        CHECK(MultiUnitFilterDetector::DetectUnits(diff_addr) == 0u);

        MultiUnitFilterDetector::Draw skewed{};
        skewed.count = 6;
        skewed.units[0] = make_quad(0x18412000, 128, 128, 0.f, 0.f, 60.f, 100.f);
        skewed.units[1] = make_quad(0x18412000, 128, 128, 64.f, 0.f, 94.f, 100.f);
        CHECK(MultiUnitFilterDetector::CandidateUnits(skewed) == 0b011u);
        CHECK(MultiUnitFilterDetector::DetectUnits(skewed) == 0u);
    }
}

TEST_CASE("TexelSteppedPolicy tracks small filter targets, expires, evicts LRU, and opts out on depth",
          "[video_core]") {
    using VideoCore::TexelSteppedPolicy;
    TexelSteppedPolicy policy;

    auto make_copy_req = [](PAddr addr, u32 w, u32 h, u64 frame) {
        return TexelSteppedPolicy::TextureCopyRequest{
            .dst_addr = addr,
            .dst_width = w,
            .dst_height = h,
            .src_is_native = false,
            .dst_is_tiled = true,
            .dst_levels = 1,
            .output_gap = 0,
            .frame = frame,
        };
    };

    SECTION("Positive tracking, texture copy downscale decision, and rejection guards") {
        CHECK(policy.Empty());
        CHECK(policy.NoteBuffer(0x18412000, 128, 128, 10));
        // Refreshing an existing entry updates timestamp without claiming a new insertion.
        CHECK_FALSE(policy.NoteBuffer(0x18412000, 128, 128, 12));
        CHECK(policy.Count() == 1);
        CHECK(policy.IsTracked(0x18412000, 128, 128, 12));

        const auto valid = make_copy_req(0x18412000, 128, 128, 12);
        CHECK(policy.ShouldDownscaleTextureCopy(valid));

        auto native_src = valid;
        native_src.src_is_native = true;
        CHECK_FALSE(policy.ShouldDownscaleTextureCopy(native_src));

        auto linear_dst = valid;
        linear_dst.dst_is_tiled = false;
        CHECK_FALSE(policy.ShouldDownscaleTextureCopy(linear_dst));

        auto multi_level = valid;
        multi_level.dst_levels = 2;
        CHECK_FALSE(policy.ShouldDownscaleTextureCopy(multi_level));

        auto gapped = valid;
        gapped.output_gap = 64;
        CHECK_FALSE(policy.ShouldDownscaleTextureCopy(gapped));

        // Oversized or degenerate buffers are never accepted.
        CHECK_FALSE(policy.NoteBuffer(0x18000000, 240, 400, 12));
        CHECK_FALSE(policy.NoteBuffer(0x18420000, 0, 128, 12));
        CHECK_FALSE(policy.NoteBuffer(0, 128, 128, 12));
        CHECK(policy.Count() == 1);
    }

    SECTION("Depth opt-out disables downscaling until evicted or reset") {
        CHECK(policy.NoteBuffer(0x18412000, 128, 128, 10));
        CHECK(policy.ShouldDownscaleTextureCopy(make_copy_req(0x18412000, 128, 128, 10)));

        policy.NoteDepthUse(0x18412000, 128, 128, 11);
        CHECK_FALSE(policy.IsTracked(0x18412000, 128, 128, 11));
        CHECK_FALSE(policy.ShouldDownscaleTextureCopy(make_copy_req(0x18412000, 128, 128, 11)));

        // Re-observing a filter draw does not undo the depth opt-out on the same entry.
        CHECK_FALSE(policy.NoteBuffer(0x18412000, 128, 128, 12));
        CHECK_FALSE(policy.IsTracked(0x18412000, 128, 128, 12));
    }

    SECTION("VBlank expiry, LRU eviction at capacity, and Reset") {
        constexpr u64 ttl = TexelSteppedPolicy::Thresholds::BUFFER_MEMORY_VBLANKS;
        CHECK(policy.NoteBuffer(0x18412000, 128, 128, 100));
        CHECK(policy.IsTracked(0x18412000, 128, 128, 100 + ttl));
        CHECK_FALSE(policy.IsTracked(0x18412000, 128, 128, 100 + ttl + 1));

        policy.Reset();
        CHECK(policy.Empty());
        CHECK_FALSE(policy.IsTracked(0x18412000, 128, 128, 100));

        // Fill past MAX_TRACKED_BUFFERS and confirm oldest-seen entry is evicted.
        constexpr std::size_t cap = TexelSteppedPolicy::Thresholds::MAX_TRACKED_BUFFERS;
        for (std::size_t i = 0; i < cap; ++i) {
            CHECK(policy.NoteBuffer(static_cast<PAddr>(0x18400000 + i * 0x1000), 64, 64, 10 + i));
        }
        CHECK(policy.Count() == cap);
        // Refresh entry 0 so entry 1 becomes the least recently seen.
        CHECK_FALSE(policy.NoteBuffer(0x18400000, 64, 64, 10 + cap));
        CHECK(policy.NoteBuffer(0x18500000, 64, 64, 11 + cap));
        CHECK(policy.Count() == cap);
        CHECK(policy.IsTracked(0x18400000, 64, 64, 11 + cap));
        CHECK_FALSE(policy.IsTracked(0x18401000, 64, 64, 11 + cap));
        CHECK(policy.IsTracked(0x18500000, 64, 64, 11 + cap));
    }
}

TEST_CASE("VulkanMemoryBudgetPolicy tiers and zero impact on >=8 GiB devices", "[video_core]") {
    using Policy = Vulkan::VulkanMemoryBudgetPolicy;
    using T = Policy::Thresholds;

    SECTION("Unknown RAM and 8+ GiB devices stay on Standard tier unchanged") {
        for (const u64 ram : {
                 u64{0},
                 T::MID_RAM_MAX_BYTES + 1,
                 u64{7300} << 20,  // Typical Android 8 GB phone usable RAM (~7.1 GiB)
                 u64{8192} << 20,  // 8 GiB
                 u64{12288} << 20, // 12 GiB
                 u64{32768} << 20, // 32 GiB desktop
             }) {
            const auto d = Policy::Evaluate({.total_physical_memory_bytes = ram});
            CHECK(d.tier == Policy::Tier::Standard);
            CHECK(d.upload_buffer_bytes == T::STANDARD_UPLOAD_BUFFER_BYTES);
            CHECK(d.download_buffer_bytes == T::STANDARD_DOWNLOAD_BUFFER_BYTES);
            CHECK(d.stream_buffer_bytes == T::STANDARD_STREAM_BUFFER_BYTES);
            CHECK(d.uniform_buffer_bytes == T::STANDARD_UNIFORM_BUFFER_BYTES);
            CHECK(d.image_memory_block_bytes == T::STANDARD_IMAGE_MEMORY_BLOCK_BYTES);
            CHECK(d.vma_preferred_large_heap_block_bytes == T::STANDARD_VMA_BLOCK_BYTES);
        }
    }

    SECTION("6 GB devices use Mid tier") {
        for (const u64 ram : {
                 T::LOW_RAM_MAX_BYTES + 1,
                 u64{5600} << 20, // Typical Android 6 GB phone usable RAM (~5.5 GiB)
                 T::MID_RAM_MAX_BYTES,
             }) {
            const auto d = Policy::Evaluate({.total_physical_memory_bytes = ram});
            CHECK(d.tier == Policy::Tier::Mid);
            CHECK(d.upload_buffer_bytes == T::MID_UPLOAD_BUFFER_BYTES);
            CHECK(d.download_buffer_bytes == T::STANDARD_DOWNLOAD_BUFFER_BYTES);
            CHECK(d.stream_buffer_bytes == T::MID_STREAM_BUFFER_BYTES);
            CHECK(d.uniform_buffer_bytes == T::STANDARD_UNIFORM_BUFFER_BYTES);
            CHECK(d.image_memory_block_bytes == T::MID_IMAGE_MEMORY_BLOCK_BYTES);
            CHECK(d.vma_preferred_large_heap_block_bytes == T::MID_VMA_BLOCK_BYTES);
        }
    }

    SECTION("3-4 GB devices use Low tier with >=512 MiB upfront savings") {
        for (const u64 ram : {
                 u64{2800} << 20, // 3 GB Android phone usable RAM
                 u64{3700} << 20, // 4 GB Redmi Note 8 usable RAM (Issue #10)
                 u64{4096} << 20, // 4 GiB exact
                 T::LOW_RAM_MAX_BYTES,
             }) {
            const auto d = Policy::Evaluate({.total_physical_memory_bytes = ram});
            CHECK(d.tier == Policy::Tier::Low);
            CHECK(d.upload_buffer_bytes == T::LOW_UPLOAD_BUFFER_BYTES);
            CHECK(d.download_buffer_bytes == T::LOW_DOWNLOAD_BUFFER_BYTES);
            CHECK(d.stream_buffer_bytes == T::LOW_STREAM_BUFFER_BYTES);
            CHECK(d.uniform_buffer_bytes == T::LOW_UNIFORM_BUFFER_BYTES);
            CHECK(d.image_memory_block_bytes == T::LOW_IMAGE_MEMORY_BLOCK_BYTES);
            CHECK(d.vma_preferred_large_heap_block_bytes == T::LOW_VMA_BLOCK_BYTES);
            // Low-tier upload buffer must still fit a full 4096x4096 RGBA8 texture (64 MiB).
            CHECK(d.upload_buffer_bytes >= (64ull << 20));
            // Upfront Vulkan pools + stream buffers must stay well under 160 MiB on 4 GB devices.
            const u64 upfront = d.upload_buffer_bytes + d.download_buffer_bytes +
                                d.stream_buffer_bytes + d.uniform_buffer_bytes +
                                d.image_memory_block_bytes + d.vma_preferred_large_heap_block_bytes;
            CHECK(upfront <= (160ull << 20));
        }
    }

    SECTION("TierName and Reset") {
        Policy policy;
        policy.Reset();
        CHECK(std::string_view{Policy::TierName(Policy::Tier::Low)} == "low");
        CHECK(std::string_view{Policy::TierName(Policy::Tier::Mid)} == "mid");
        CHECK(std::string_view{Policy::TierName(Policy::Tier::Standard)} == "standard");
    }
}

} // namespace
