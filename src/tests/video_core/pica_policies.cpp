// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include "video_core/pica/list_repeat_policy.h"
#include "video_core/pica/program_analysis.h"
#include "video_core/pica/wide_screen_policy.h"

namespace Pica {
namespace {

u32 ToF24Raw(f32 v) {
    const u32 bits = std::bit_cast<u32>(v);
    if ((bits & 0x7FFFFFFFu) == 0) {
        return 0;
    }
    const u32 sign = (bits >> 31) << 23;
    const u32 exp = (((bits >> 23) & 0xFFu) - 127u + 63u) & 0x7Fu;
    const u32 mant = (bits >> 7) & 0xFFFFu;
    return sign | (exp << 16) | mant;
}

Uniforms MakeProjectionUniforms(std::size_t base, f32 m00, f32 m01, f32 m10, f32 m11, f32 m32) {
    Uniforms u{};
    u.f[base].x = f24::FromFloat32(m00);
    u.f[base].y = f24::FromFloat32(m01);
    u.f[base + 1].x = f24::FromFloat32(m10);
    u.f[base + 1].y = f24::FromFloat32(m11);
    u.f[base + 3].z = f24::FromFloat32(m32);
    return u;
}

TEST_CASE("WideScreenPolicy projection detection, config parsing, and draw decisions",
          "[video_core]") {
    SECTION("FindProjectionAxis distinguishes turned 5:3, upright 5:3, shadow 1:1, and custom") {
        const std::array<f32, 4> default_ratios{5.f / 3.f, 0.f, 0.f, 0.f};

        // Turned top screen (portrait 240x400): scale on y is smaller (1.2) than x (2.0) -> ratio 5:3, axis 1.
        const auto turned = MakeProjectionUniforms(4, 0.f, 2.0f, 1.2f, 0.f, -1.f);
        CHECK(WideScreenPolicy::FindProjectionAxis(turned, default_ratios) == 1);

        // Upright buffer: x scale smaller (1.2) than y scale (2.0) -> ratio 5:3, axis 0.
        const auto upright = MakeProjectionUniforms(0, 1.2f, 0.f, 0.f, 2.0f, -1.f);
        CHECK(WideScreenPolicy::FindProjectionAxis(upright, default_ratios) == 0);

        // Square shadow projection (1:1) must not be widened.
        const auto shadow = MakeProjectionUniforms(8, 1.5f, 0.f, 0.f, 1.5f, -1.f);
        CHECK(WideScreenPolicy::FindProjectionAxis(shadow, default_ratios) == -1);

        // Split-half projection (10:3) rejected by default, accepted with custom ratio.
        const auto split = MakeProjectionUniforms(2, 0.f, 2.0f, 0.6f, 0.f, -1.f);
        CHECK(WideScreenPolicy::FindProjectionAxis(split, default_ratios) == -1);
        const std::array<f32, 4> custom_ratios{5.f / 3.f, 10.f / 3.f, 0.f, 0.f};
        CHECK(WideScreenPolicy::FindProjectionAxis(split, custom_ratios) == 1);
    }

    SECTION("ParseConfig handles overrides, comments, whitespace, and Reset") {
        WideScreenPolicy policy;
        policy.ParseConfig("# Luigi-style override\n"
                           "  ratio = 3.3333 # comment\n"
                           "HUD = stretch\n"
                           "widen = off\n");
        CHECK_FALSE(policy.IsEnabled());
        CHECK_FALSE(policy.KeepsFlatShape());
        CHECK(policy.Ratios()[1] > 3.33f);
        CHECK(policy.Ratios()[1] < 3.34f);

        policy.Reset();
        CHECK(policy.IsEnabled());
        CHECK(policy.KeepsFlatShape());
        CHECK(policy.Ratios()[1] == 0.f);
    }

    SECTION("Decide preserves bottom screen, full-screen fades, and GPU-texture filters") {
        WideScreenPolicy policy;
        RegsInternal regs{};
        ShaderSetup vs_setup{};
        vs_setup.uniforms = MakeProjectionUniforms(0, 0.f, 2.0f, 1.2f, 0.f, -1.f);
        vs_setup.uniforms_epoch = 1;

        // Top screen viewport: 240x400 (half 120x200 at origin 0,0).
        regs.rasterizer.viewport_size_x.Assign(ToF24Raw(120.f));
        regs.rasterizer.viewport_size_y.Assign(ToF24Raw(200.f));
        regs.rasterizer.viewport_corner.x.Assign(0);
        regs.rasterizer.viewport_corner.y.Assign(0);
        regs.pipeline.num_vertices = 24;

        // Factor 1.0 -> identity fast path.
        policy.SetFactor(1.f);
        CHECK(policy.Decide(regs, vs_setup, [] { return false; }, [](DrawBox&) { return false; }) ==
              WideScales{});
        CHECK_FALSE(policy.DrawsWide());

        // Factor 15/16 (16:9) -> perspective y and flat HUD both scaled.
        constexpr f32 factor = 15.f / 16.f;
        policy.SetFactor(factor);
        const WideScales hud =
            policy.Decide(regs, vs_setup, [] { return false; }, [](DrawBox&) { return false; });
        CHECK(policy.DrawsWide());
        CHECK(hud.x == 1.f);
        CHECK(hud.y == factor);
        CHECK(hud.flat == factor);

        // Draw sampling a GPU-produced texture leaves flat unscaled (post-process filter).
        const WideScales filter =
            policy.Decide(regs, vs_setup, [] { return true; }, [](DrawBox&) { return false; });
        CHECK(filter.y == factor);
        CHECK(filter.flat == 1.f);

        // Small quad spanning full screen height leaves flat unscaled (fade/background).
        regs.pipeline.num_vertices = 4;
        const WideScales fade = policy.Decide(
            regs, vs_setup, [] { return false; },
            [](DrawBox& box) {
                box = {-1.f, 1.f, -1.f, 1.f};
                return true;
            });
        CHECK(fade.y == factor);
        CHECK(fade.flat == 1.f);

        // Bottom screen viewport (240x320 -> half 120x160) is untouched even with 5:3 uniforms left over.
        regs.rasterizer.viewport_size_x.Assign(ToF24Raw(120.f));
        regs.rasterizer.viewport_size_y.Assign(ToF24Raw(160.f));
        const WideScales bottom =
            policy.Decide(regs, vs_setup, [] { return false; }, [](DrawBox&) { return false; });
        CHECK(bottom == WideScales{});
    }
}

TEST_CASE("ProgramAnalysis static bytecode walkers", "[video_core]") {
    SECTION("WalkUniformsRead tracks direct uniforms, IFU branches, LOOP ints, and indexed reads") {
        // Encode synthetic PICA instructions:
        //   0: IFU b0, dest=3, count=1 (if b0: run [1..3), else run [3..4))
        //   1: ADD r0, c5 (reg 0x25 in src1 bits [18:12])
        //   2: LOOP i2, dest=2
        //   3: ADD r0, c70 (reg 0x66 in src1 bits [18:12])
        //   4: END (opcode 0x22)
        const u32 ifu_b0 = (0x27u << 26) | (0u << 22) | (3u << 10) | 1u;
        const u32 add_c5 = (0x00u << 26) | ((0x20u + 5u) << 12);
        const u32 loop_i2 = (0x29u << 26) | (2u << 22) | (2u << 10);
        const u32 add_c70 = (0x00u << 26) | ((0x20u + 70u) << 12);
        const u32 end_op = (0x22u << 26);
        const std::array<u32, 5> code{ifu_b0, add_c5, loop_i2, add_c70, end_op};

        ProgramAnalysis::UniformSet set{};
        bool indexed = false;
        u32 ints = 0;

        // b0 == 1 -> takes [1..3): reads c5 and loop i2, skips c70.
        REQUIRE(ProgramAnalysis::WalkUniformsRead(code, 0, 1u, true, set, indexed, ints));
        CHECK((set[0] & (u64{1} << 5)) != 0);
        CHECK((set[1] & (u64{1} << (70 - 64))) == 0);
        CHECK(ints == (1u << 2));
        CHECK_FALSE(indexed);

        // b0 == 0 -> takes [3..4): reads c70, skips c5 and i2.
        REQUIRE(ProgramAnalysis::WalkUniformsRead(code, 0, 0u, true, set, indexed, ints));
        CHECK((set[0] & (u64{1} << 5)) == 0);
        CHECK((set[1] & (u64{1} << (70 - 64))) != 0);
        CHECK(ints == 0u);

        // by_bools == false -> walks both sides.
        REQUIRE(ProgramAnalysis::WalkUniformsRead(code, 0, 0u, false, set, indexed, ints));
        CHECK((set[0] & (u64{1} << 5)) != 0);
        CHECK((set[1] & (u64{1} << (70 - 64))) != 0);
        CHECK(ints == (1u << 2));

        // Indexed uniform read sets indexed_read.
        const u32 add_indexed = (0x00u << 26) | (1u << 19) | ((0x20u + 10u) << 12);
        const std::array<u32, 2> indexed_code{add_indexed, end_op};
        REQUIRE(ProgramAnalysis::WalkUniformsRead(indexed_code, 0, 0u, true, set, indexed, ints));
        CHECK(indexed);
    }

    SECTION("ComputeTemporariesReadFirst distinguishes written vs. read-before-write temps") {
        // Swizzle 0: dest mask all 4 components (0xF in bits [3:0]).
        const std::array<u32, 1> swizzles{0xFu};
        // 0: MOV r2, v0  -> writes all 4 components of r2 (dest = 0x12 in bits [25:21], src1 = v0)
        // 1: ADD r4, r2, r3 -> reads r2 (already written) and r3 (NOT written yet)
        // 2: END
        const u32 mov_r2_v0 = (0x13u << 26) | (0x12u << 21) | (0x00u << 12) | 0u;
        const u32 add_r4_r2_r3 =
            (0x00u << 26) | (0x14u << 21) | (0x12u << 12) | (0x13u << 7) | 0u;
        const u32 end_op = (0x22u << 26);
        const std::array<u32, 3> code{mov_r2_v0, add_r4_r2_r3, end_op};

        const u32 mask = ProgramAnalysis::ComputeTemporariesReadFirst(code, swizzles, 0);
        CHECK((mask & (1u << 2)) == 0);
        CHECK((mask & (1u << 3)) != 0);
    }
}

TEST_CASE("ListRepeatPolicy bottom-screen, role-move, prefix, and backoff helpers",
          "[video_core]") {
    using T = ListRepeatPolicy::Thresholds;

    // Bottom screen: 240x320 or 320x240 with up to +16 px margin; top screen 240x400 excluded.
    CHECK(ListRepeatPolicy::IsBottomScreen(Common::Rectangle<s32>{0, 320, 240, 0}));
    CHECK(ListRepeatPolicy::IsBottomScreen(Common::Rectangle<s32>{0, 328, 248, 0}));
    CHECK(ListRepeatPolicy::IsBottomScreen(Common::Rectangle<s32>{0, 240, 320, 0}));
    CHECK_FALSE(ListRepeatPolicy::IsBottomScreen(Common::Rectangle<s32>{0, 400, 240, 0}));
    CHECK_FALSE(ListRepeatPolicy::IsBottomScreen(Common::Rectangle<s32>{0, 340, 240, 0}));

    // Role-move acceptance: distance <= MOST_MOVED and size change <= new_size / 4.
    CHECK(ListRepeatPolicy::RoleMoveAcceptable(512, 4096, 4096));
    CHECK(ListRepeatPolicy::RoleMoveAcceptable(T::MOST_MOVED, 4000, 4000));
    CHECK_FALSE(ListRepeatPolicy::RoleMoveAcceptable(T::MOST_MOVED + 1, 4000, 4000));
    CHECK_FALSE(ListRepeatPolicy::RoleMoveAcceptable(128, 2000, 4000));

    // Prefix and min draw thresholds.
    CHECK_FALSE(ListRepeatPolicy::ShouldKeepPrefix(T::MIN_PREFIX - 1));
    CHECK(ListRepeatPolicy::ShouldKeepPrefix(T::MIN_PREFIX));
    CHECK_FALSE(ListRepeatPolicy::HasEnoughDrawsToKeep(T::MIN_KEPT_DRAWS - 1));
    CHECK(ListRepeatPolicy::HasEnoughDrawsToKeep(T::MIN_KEPT_DRAWS));

    // Backoff schedules: diff backoff kicks in at streak >= 2 and clamps at MAX_CHANGED_STREAK.
    CHECK(ListRepeatPolicy::NextRecordAfterDiff(100, 1) == 0);
    CHECK(ListRepeatPolicy::NextRecordAfterDiff(100, 2) == 104);
    CHECK(ListRepeatPolicy::NextRecordAfterDiff(100, 5) == 132);
    CHECK(ListRepeatPolicy::NextRecordAfterDiff(100, 20) == 100 + (u64{1} << T::MAX_CHANGED_STREAK));
    CHECK(ListRepeatPolicy::NextRecordAfterCheckFailure(100, 1) == 116);
    CHECK(ListRepeatPolicy::NextRecordAfterCheckFailure(100, 2) == 164);
}

} // namespace
} // namespace Pica
