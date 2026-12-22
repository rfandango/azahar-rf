// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#include <cstring>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "core/heuristics/run_ahead_policy.h"
#include "core/run_ahead_archive.h"
#include "core/run_ahead_ram.h"

namespace Core {

TEST_CASE("RunAheadPolicy: prime, commit on steady input, rollback on change", "[core][run_ahead]") {
    RunAheadPolicy policy;

    RunAheadPolicy::InputSnapshot idle{};
    RunAheadPolicy::FrameInput in{
        .configured_frames = 1,
        .eligible = true,
        .speculation_aborted = false,
        .current_input = idle,
        .last_work_us = 6000,
        .frame_budget_us = 16667,
    };

    // First PRIME_PREWARM_FRAMES eligible frames bypass while pre-reserving wake-up budget so
    // AutoFrameDelay wakes early before Action::Prime executes.
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::PRIME_PREWARM_FRAMES; ++i) {
        auto pre = policy.DecideFrame(in);
        REQUIRE(pre.action == RunAheadPolicy::Action::Bypass);
        REQUIRE(policy.RecommendedWorkBudgetUs(16667) > 0);
    }

    // Next eligible frame primes speculation (1 canonical + 1 speculative).
    auto d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::Prime);
    REQUIRE(policy.IsSpeculating());

    // Unchanged input -> O(1) commit + 1 speculative frame (1.0x CPU).
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE_FALSE(d.input_changed);

    // 1-LSB Circle Pad jitter inside deadzone stays committed (no spurious rollback).
    in.current_input.circle_x = 4;
    in.current_input.circle_y = -5;
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::CommitAndStep);

    // Digital button press triggers on-demand rollback + re-sim.
    in.current_input.buttons = 0x1;
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::RollbackAndResim);
    REQUIRE(d.input_changed);

    // Holding the button steady commits again without rollback.
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE_FALSE(d.input_changed);

    // Touch micro-jitter within tolerance stays committed; larger move rolls back.
    in.current_input.touch_valid = true;
    in.current_input.touch_x = 120;
    in.current_input.touch_y = 100;
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::RollbackAndResim);

    in.current_input.touch_x = 122;
    in.current_input.touch_y = 99;
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::CommitAndStep);

    in.current_input.touch_x = 128;
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::RollbackAndResim);

    REQUIRE(policy.GetStats().frames_primed == 1);
    REQUIRE(policy.GetStats().frames_committed == 4);
    REQUIRE(policy.GetStats().frames_rolled_back == 3);
}

TEST_CASE("RunAheadPolicy: abort, safety opt-out, overload disengage, and Reset",
          "[core][run_ahead]") {
    RunAheadPolicy policy;

    RunAheadPolicy::FrameInput in{
        .configured_frames = 1,
        .eligible = true,
        .speculation_aborted = false,
        .current_input = {},
        .last_work_us = 5000,
        .frame_budget_us = 16667,
    };

    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::PRIME_PREWARM_FRAMES; ++i) {
        REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Bypass);
    }
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Prime);

    // Speculation abort (e.g. FS save write or undo-log overflow) forces rollback even on steady input.
    in.speculation_aborted = true;
    auto d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::RollbackAndResim);
    REQUIRE(policy.GetStats().frames_aborted == 1);
    in.speculation_aborted = false;

    // Sustained CPU overload (> 96% of budget for OVERLOAD_STREAK_LIMIT frames) auto-disengages.
    in.last_work_us = 16200;
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::OVERLOAD_STREAK_LIMIT - 1; ++i) {
        REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::CommitAndStep);
    }
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::DisengageAndBypass);
    REQUIRE(d.auto_disengaged);
    REQUIRE_FALSE(policy.IsSpeculating());
    REQUIRE(policy.GetStats().overload_disengages == 1);

    // Stays bypassed during cooldown, pre-reserves wake-up budget at cooldown end, then re-primes.
    in.last_work_us = 8000;
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::OVERLOAD_COOLDOWN_FRAMES - 1; ++i) {
        d = policy.DecideFrame(in);
        REQUIRE(d.action == RunAheadPolicy::Action::Bypass);
        REQUIRE(d.auto_disengaged);
    }
    // Cooldown ends -> prewarm frame(s), then Prime.
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::PRIME_PREWARM_FRAMES; ++i) {
        d = policy.DecideFrame(in);
        REQUIRE(d.action == RunAheadPolicy::Action::Bypass);
        REQUIRE_FALSE(d.auto_disengaged);
        REQUIRE(policy.RecommendedWorkBudgetUs(16667) > 0);
    }
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::Prime);
    REQUIRE_FALSE(d.auto_disengaged);

    // Ineligible (e.g. LLE DSP, NCE, networking, or FPS interpolation mod) disengages cleanly.
    in.eligible = false;
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::DisengageAndBypass);
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Bypass);

    // Reset clears all state and stats.
    policy.Reset();
    REQUIRE_FALSE(policy.IsSpeculating());
    REQUIRE(policy.GetStats().frames_primed == 0);
}

TEST_CASE("RunAheadRamDelta: dirty-page undo log commit, rollback, hot-set, and overflow",
          "[core][run_ahead]") {
    constexpr std::size_t FCRAM_SZ = 16 * RunAheadRamDelta::PAGE_SIZE;
    constexpr std::size_t DSP_SZ = 2 * RunAheadRamDelta::PAGE_SIZE;
    std::vector<u8> fcram(FCRAM_SZ, 0x11);
    std::vector<u8> dsp(DSP_SZ, 0x22);

    RunAheadRamDelta delta;
    const RunAheadRamDelta::Region regions[] = {
        {fcram.data(), fcram.size(), 0x20000000u, true, false},
        {dsp.data(), dsp.size(), 0u, false, true},
    };
    delta.Configure(regions, /*max_undo_pages=*/8, /*max_hot_pages=*/4);

    // Frame 1: mutate page 3 of FCRAM and page 0 of DSP, then Rollback.
    delta.BeginSpeculation();
    REQUIRE(delta.DirtyPageCount() == 2); // 2 always-hot DSP pages
    delta.RecordWritePtr(fcram.data() + 3 * 4096 + 100, 16);
    std::memset(fcram.data() + 3 * 4096 + 100, 0xAA, 16);
    dsp[64] = 0xBB;
    // Duplicate write to same page does not allocate another undo slot.
    delta.RecordWritePtr(fcram.data() + 3 * 4096 + 200, 4);
    fcram[3 * 4096 + 200] = 0xCC;
    REQUIRE(delta.DirtyPageCount() == 3);

    std::vector<RunAheadRamDelta::RestoredPage> restored;
    delta.Rollback(&restored);
    REQUIRE(fcram[3 * 4096 + 100] == 0x11);
    REQUIRE(fcram[3 * 4096 + 200] == 0x11);
    REQUIRE(dsp[64] == 0x22);
    // Only the GPU-visible FCRAM page is reported for rasterizer cache invalidation.
    REQUIRE(restored.size() == 1);
    REQUIRE(restored[0].paddr == 0x20000000u + 3 * 4096u);
    REQUIRE(restored[0].size == 4096u);

    // Frame 2 & 3: commit same FCRAM page 3 twice (HOT_PROMOTE_STREAK = 2; Rollback intentionally
    // skips UpdateHotSet to stay off the rollback critical path) -> promotes to hot set.
    delta.BeginSpeculation();
    delta.RecordWritePtr(fcram.data() + 3 * 4096, 8);
    fcram[3 * 4096] = 0x55;
    delta.Commit();
    REQUIRE(fcram[3 * 4096] == 0x55);

    delta.BeginSpeculation();
    delta.RecordWritePtr(fcram.data() + 3 * 4096, 8);
    fcram[3 * 4096] = 0x56;
    delta.Commit();
    REQUIRE(fcram[3 * 4096] == 0x56);
    REQUIRE(delta.HotPageCount() >= 1);

    // Frame 4: page 3 is now pre-captured automatically in hot set without needing RecordWritePtr!
    delta.BeginSpeculation();
    fcram[3 * 4096] = 0x99;
    delta.Rollback(&restored, /*keep_armed=*/true);
    REQUIRE(fcram[3 * 4096] == 0x56);

    // Overflow guard: dirtying more than max_undo_pages flags Overflowed() without crashing.
    delta.BeginSpeculation();
    for (std::size_t p = 0; p < 12; ++p) {
        delta.RecordWritePtr(fcram.data() + p * 4096, 4);
        fcram[p * 4096] = 0x77;
    }
    REQUIRE(delta.Overflowed());
    delta.Reset();
    REQUIRE_FALSE(delta.IsTracking());
    REQUIRE(delta.HotPageCount() == 0);
}

TEST_CASE("RunAheadPolicy: multi-frame depth clamping and live depth switching",
          "[core][run_ahead]") {
    RunAheadPolicy policy;

    // Clamps configured_frames above MAX_RUN_AHEAD_FRAMES (2).
    RunAheadPolicy::FrameInput in{};
    in.configured_frames = 5;
    in.eligible = true;
    in.frame_budget_us = 16667;
    in.last_work_us = 4000;

    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::PRIME_PREWARM_FRAMES; ++i) {
        REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Bypass);
    }
    // Gradual priming: enters at depth 1 in 1 host VBlank (zero multi-frame jump / audio surplus),
    // then ramps 1 -> 2 on the next calm CommitAndStep, clamped at MAX_RUN_AHEAD_FRAMES (2).
    auto d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::Prime);
    REQUIRE(d.target_depth == 1);
    REQUIRE(policy.ActiveDepth() == 1);

    // First calm commit ramps 1 -> 2 (clamped at MAX_RUN_AHEAD_FRAMES).
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE(d.target_depth == RunAheadPolicy::Thresholds::MAX_RUN_AHEAD_FRAMES);
    REQUIRE(policy.ActiveDepth() == 2);

    // Steady commit preserves depth 2.
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE(d.target_depth == 2);

    // Live depth change (2 -> 1 -> 2) transitions seamlessly without disengaging to 0.
    in.configured_frames = 1;
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE(d.target_depth == 1);
    REQUIRE(policy.ActiveDepth() == 1);
    REQUIRE(policy.IsSpeculating());

    // Changing input while ramping up (1 -> 2 requested) stays at depth 1 so rollbacks never
    // leap +1 emulated frame; the next calm frame ramps seamlessly to depth 2.
    in.configured_frames = 2;
    in.current_input.buttons = 1;
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::RollbackAndResim);
    REQUIRE(d.target_depth == 1);
    REQUIRE(policy.ActiveDepth() == 1);

    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE(d.target_depth == 2);
    REQUIRE(policy.ActiveDepth() == 2);
    REQUIRE(policy.IsSpeculating());
}

TEST_CASE("RunAheadPolicy: 2f overload steps down gracefully to 1f and recovers after calm window",
          "[core][run_ahead]") {
    RunAheadPolicy policy;
    RunAheadPolicy::FrameInput in{};
    in.configured_frames = 2;
    in.eligible = true;
    in.frame_budget_us = 16667;
    in.last_work_us = 4500;

    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::PRIME_PREWARM_FRAMES; ++i) {
        REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Bypass);
    }
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Prime);
    REQUIRE(policy.ActiveDepth() == 1);
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE(policy.ActiveDepth() == 2);

    // Sustained 2f rollback overload (> 96% of budget) steps down to 1f instead of hard-disengaging.
    in.last_work_us = 16200;
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::OVERLOAD_STREAK_LIMIT - 1; ++i) {
        in.current_input.buttons ^= 1u;
        auto d = policy.DecideFrame(in);
        REQUIRE(d.action == RunAheadPolicy::Action::RollbackAndResim);
        REQUIRE(d.target_depth == 2);
    }
    in.current_input.buttons ^= 1u;
    auto d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::RollbackAndResim);
    REQUIRE(d.target_depth == 1);
    REQUIRE(policy.ActiveDepth() == 1);
    REQUIRE(policy.IsSpeculating());
    REQUIRE(policy.GetStats().depth_step_downs == 1);
    REQUIRE(policy.GetStats().overload_disengages == 0);

    // Stays at depth 1 across STEP_DOWN_COOLDOWN_FRAMES - 1 calm frames, then steps back up to 2f.
    in.last_work_us = 5000;
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::STEP_DOWN_COOLDOWN_FRAMES - 1; ++i) {
        d = policy.DecideFrame(in);
        REQUIRE(d.action == RunAheadPolicy::Action::CommitAndStep);
        REQUIRE(d.target_depth == 1);
    }
    d = policy.DecideFrame(in);
    REQUIRE(d.action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE(d.target_depth == 2);
    REQUIRE(policy.ActiveDepth() == 2);
}

TEST_CASE("RunAheadRamDelta: N-slot ring sliding commit and reverse multi-slot rollback",
          "[core][run_ahead]") {
    std::vector<u8> fcram(16 * 4096, 0x10);
    RunAheadRamDelta delta;
    std::array<RunAheadRamDelta::Region, 1> regions{{
        {.base = fcram.data(),
         .size = fcram.size(),
         .paddr_base = 0x20000000u,
         .gpu_visible = true,
         .always_hot = false},
    }};
    delta.Configure(regions, /*max_undo_pages=*/8, /*max_hot_pages=*/4);

    // Prime 2 slots (t -> t+1 -> t+2), mutating page 2 across both slots and page 5 in slot 1.
    // Slot 0: page 2: 0x10 -> 0x20
    delta.BeginSpeculation();
    delta.RecordWritePtr(fcram.data() + 2 * 4096, 4);
    fcram[2 * 4096] = 0x20;
    delta.SealActiveSlot();
    REQUIRE(delta.BufferedSlotCount() == 1);

    // Slot 1: page 2: 0x20 -> 0x30, page 5: 0x10 -> 0x51
    delta.BeginSpeculation();
    delta.RecordWritePtr(fcram.data() + 2 * 4096, 4);
    delta.RecordWritePtr(fcram.data() + 5 * 4096, 4);
    fcram[2 * 4096] = 0x30;
    fcram[5 * 4096] = 0x51;
    REQUIRE(delta.BufferedSlotCount() == 2);

    // Sliding commit (keep_armed=true): drops slot 0 (t -> t+1), keeps slot 1 (t+1 -> t+2).
    delta.Commit(/*keep_armed=*/true);
    REQUIRE(delta.BufferedSlotCount() == 1);

    // Start slot 2 (wraps around in the 2-slot ring): page 2: 0x30 -> 0x10, page 7: 0x10 -> 0x71.
    delta.BeginSpeculation();
    delta.RecordWritePtr(fcram.data() + 2 * 4096, 4);
    delta.RecordWritePtr(fcram.data() + 7 * 4096, 4);
    fcram[2 * 4096] = 0x10;
    fcram[7 * 4096] = 0x71;
    REQUIRE(delta.BufferedSlotCount() == 2);

    // Rollback both slots back to canonical time t+1 (where page 2 was 0x20, page 5 & 7 were 0x10).
    std::vector<RunAheadRamDelta::RestoredPage> restored;
    delta.Rollback(&restored, /*keep_armed=*/false);
    REQUIRE(delta.BufferedSlotCount() == 0);
    REQUIRE(fcram[2 * 4096] == 0x20);
    REQUIRE(fcram[5 * 4096] == 0x10);
    REQUIRE(fcram[7 * 4096] == 0x10);

    // Restored pages must be sorted ascending and deduplicated across the 2 slots.
    REQUIRE(restored.size() == 3);
    REQUIRE(restored[0].paddr == 0x20000000u + 2 * 4096u);
    REQUIRE(restored[1].paddr == 0x20000000u + 5 * 4096u);
    REQUIRE(restored[2].paddr == 0x20000000u + 7 * 4096u);
}

TEST_CASE("RunAheadPolicy rollback work budget tracks observed rollback spikes and resets cleanly",
          "[core][run_ahead]") {
    RunAheadPolicy policy;
    constexpr std::int64_t BUDGET_US = 16'667;

    // Inactive -> 0 budget so AutoFrameDelay is untouched when Run-Ahead is off.
    REQUIRE(policy.RecommendedWorkBudgetUs(BUDGET_US) == 0);

    RunAheadPolicy::FrameInput in{};
    in.configured_frames = 1;
    in.eligible = true;
    in.frame_budget_us = BUDGET_US;
    in.last_work_us = 4'500;
    in.current_input.buttons = 0;

    // Prewarm + Prime at depth 1 -> seeded at ROLLBACK_BUDGET_SEED_1F_US + margin.
    const std::int64_t expected_seed_1f =
        std::min(RunAheadPolicy::Thresholds::ROLLBACK_BUDGET_SEED_1F_US +
                     RunAheadPolicy::Thresholds::ROLLBACK_BUDGET_MARGIN_US,
                 (BUDGET_US * RunAheadPolicy::Thresholds::ROLLBACK_BUDGET_MAX_PCT) / 100);
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::PRIME_PREWARM_FRAMES; ++i) {
        REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Bypass);
        REQUIRE(policy.RecommendedWorkBudgetUs(BUDGET_US) == expected_seed_1f);
    }
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Prime);
    REQUIRE(policy.RecommendedWorkBudgetUs(BUDGET_US) == expected_seed_1f);

    // Trigger a rollback; next frame reports 12.2 ms rollback work -> budget rises immediately.
    in.current_input.buttons = 1;
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::RollbackAndResim);
    in.last_work_us = 12'200;
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE(policy.RecommendedWorkBudgetUs(BUDGET_US) ==
            12'200 + RunAheadPolicy::Thresholds::ROLLBACK_BUDGET_MARGIN_US);

    // Heavy rollback work clamps at ROLLBACK_BUDGET_MAX_PCT of frame budget.
    in.current_input.buttons = 2;
    in.last_work_us = 4'500;
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::RollbackAndResim);
    in.last_work_us = 16'000;
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE(policy.RecommendedWorkBudgetUs(BUDGET_US) ==
            (BUDGET_US * RunAheadPolicy::Thresholds::ROLLBACK_BUDGET_MAX_PCT) / 100);

    // Disengage clears budget back to 0.
    in.configured_frames = 0;
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::DisengageAndBypass);
    REQUIRE(policy.RecommendedWorkBudgetUs(BUDGET_US) == 0);
}

TEST_CASE("RunAheadRamDelta InvalidateFaultView cleanly resets view after VMA rollback",
          "[core][run_ahead]") {
    std::vector<u8> fcram(4 * 4096, 0x33);
    RunAheadRamDelta delta;
    std::array<RunAheadRamDelta::Region, 1> regions = {{
        {fcram.data(), fcram.size(), 0x20000000u, true, false},
    }};
    delta.Configure(regions, 32, 16);

    delta.BeginSpeculation();
    delta.RecordWritePtr(fcram.data() + 4096, 16);
    fcram[4096] = 0x77;

    std::vector<RunAheadRamDelta::RestoredPage> restored;
    delta.Rollback(&restored, /*keep_armed=*/true);
    REQUIRE(fcram[4096] == 0x33);
    REQUIRE(restored.size() == 1);

    // Simulating a VMA mutation rollback: invalidating the fault view must leave delta ready for
    // subsequent speculation without leaking stale view or passthrough state.
    delta.InvalidateFaultView();
    delta.BeginSpeculation();
    delta.RecordWritePtr(fcram.data() + 2 * 4096, 8);
    fcram[2 * 4096] = 0x88;
    delta.Rollback(&restored, /*keep_armed=*/false);
    REQUIRE(fcram[2 * 4096] == 0x33);
    REQUIRE(restored.size() == 1);
    REQUIRE(restored[0].paddr == 0x20000000u + 2 * 4096u);
}

TEST_CASE("RunAheadPolicy: defers intermediate checkpoint during continuous 2f rollback bursts",
          "[core][run_ahead]") {
    RunAheadPolicy policy;
    RunAheadPolicy::FrameInput in{};
    in.configured_frames = 2;
    in.eligible = true;
    in.frame_budget_us = 16'667;
    in.last_work_us = 6'000;

    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::PRIME_PREWARM_FRAMES; ++i) {
        REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Bypass);
    }
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Prime);
    REQUIRE(policy.ActiveDepth() == 1);
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE(policy.ActiveDepth() == 2);

    // First single-frame input change (e.g. button tap) keeps full 2-slot checkpoint ring.
    in.current_input.circle_x = 20;
    const auto d1 = policy.DecideFrame(in);
    REQUIRE(d1.action == RunAheadPolicy::Action::RollbackAndResim);
    REQUIRE(d1.target_depth == 2);
    REQUIRE_FALSE(d1.defer_intermediate_checkpoint);

    // Subsequent consecutive input changes (continuous analog sweep) defer Slot-1 checkpoint.
    in.current_input.circle_x = 40;
    const auto d2 = policy.DecideFrame(in);
    REQUIRE(d2.action == RunAheadPolicy::Action::RollbackAndResim);
    REQUIRE(d2.defer_intermediate_checkpoint);

    in.intermediate_checkpoint_deferred = true;
    in.current_input.circle_x = 60;
    const auto d3 = policy.DecideFrame(in);
    REQUIRE(d3.action == RunAheadPolicy::Action::RollbackAndResim);
    REQUIRE(d3.defer_intermediate_checkpoint);
    REQUIRE(policy.GetStats().deferred_intermediate_checkpoints == 2);

    // When continuous input stops while ring is coalesced, policy requests one non-deferred
    // RollbackAndResim to re-materialize Slot 1 cleanly before resuming O(1) CommitAndStep.
    const auto d_stop = policy.DecideFrame(in);
    REQUIRE(d_stop.action == RunAheadPolicy::Action::RollbackAndResim);
    REQUIRE_FALSE(d_stop.input_changed);
    REQUIRE_FALSE(d_stop.defer_intermediate_checkpoint);

    // Next calm frame resumes O(1) CommitAndStep.
    in.intermediate_checkpoint_deferred = false;
    const auto d_calm = policy.DecideFrame(in);
    REQUIRE(d_calm.action == RunAheadPolicy::Action::CommitAndStep);
    REQUIRE_FALSE(d_calm.defer_intermediate_checkpoint);

    // Depth 1f never defers intermediate checkpoint (there is no Slot 1).
    in.configured_frames = 1;
    in.current_input.circle_x = 80;
    REQUIRE_FALSE(policy.DecideFrame(in).defer_intermediate_checkpoint);
    in.current_input.circle_x = 100;
    REQUIRE_FALSE(policy.DecideFrame(in).defer_intermediate_checkpoint);
}

TEST_CASE("RunAheadPolicy: sync file read helper avoids async disengages on small/cached reads",
          "[core][run_ahead]") {
    constexpr std::size_t CAP = RunAheadPolicy::Thresholds::SYNC_FILE_READ_MAX_BYTES;
    // Inactive Run-Ahead never alters File::Read scheduling.
    REQUIRE_FALSE(RunAheadPolicy::ShouldCompleteReadSynchronously(false, true, 1024));
    REQUIRE_FALSE(RunAheadPolicy::ShouldCompleteReadSynchronously(false, false, 1024));
    // Active Run-Ahead completes cached reads (any size) and small uncached reads synchronously.
    REQUIRE(RunAheadPolicy::ShouldCompleteReadSynchronously(true, true, CAP * 4));
    REQUIRE(RunAheadPolicy::ShouldCompleteReadSynchronously(true, false, CAP));
    // Large uncached reads stay asynchronous to avoid stalling the emulation thread.
    REQUIRE_FALSE(RunAheadPolicy::ShouldCompleteReadSynchronously(true, false, CAP + 1));
}

TEST_CASE("RunAheadPolicy: step-down uses exponential backoff and rollback-headroom gate",
          "[core][run_ahead]") {
    RunAheadPolicy policy;
    constexpr std::int64_t BUDGET_US = 16'667;
    RunAheadPolicy::FrameInput in{};
    in.configured_frames = 2;
    in.eligible = true;
    in.frame_budget_us = BUDGET_US;
    in.last_work_us = 4'500;

    auto prime_to_2f = [&]() {
        for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::PRIME_PREWARM_FRAMES; ++i) {
            REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Bypass);
        }
        REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::Prime);
        REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::CommitAndStep);
        REQUIRE(policy.ActiveDepth() == 2);
    };

    auto trigger_2f_stepdown = [&]() {
        in.last_work_us = 16'300;
        for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::OVERLOAD_STREAK_LIMIT; ++i) {
            in.current_input.buttons ^= 1u;
            (void)policy.DecideFrame(in);
        }
        REQUIRE(policy.ActiveDepth() == 1);
    };

    prime_to_2f();

    // 1st step-down: base cooldown (180 frames).
    trigger_2f_stepdown();
    REQUIRE(policy.GetStats().depth_step_downs == 1);

    // During cooldown, a heavy 1f rollback (13.5 ms > 75% = 12.5 ms) blocks immediate 1f -> 2f
    // step-up even if the cooldown expires on a calm 5 ms commit frame.
    in.last_work_us = 5'000;
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::STEP_DOWN_COOLDOWN_FRAMES - 10; ++i) {
        REQUIRE(policy.DecideFrame(in).target_depth == 1);
    }
    in.current_input.buttons ^= 1u;
    REQUIRE(policy.DecideFrame(in).action == RunAheadPolicy::Action::RollbackAndResim);
    in.last_work_us = 13'500; // recorded as 1f rollback work
    REQUIRE(policy.DecideFrame(in).target_depth == 1);
    in.last_work_us = 5'000;
    for (std::uint32_t i = 0; i < 8; ++i) {
        REQUIRE(policy.DecideFrame(in).target_depth == 1);
    }
    // Cooldown boundary reached, but recent 1f rollback was 13.5 ms -> stays at 1f!
    REQUIRE(policy.ActiveDepth() == 1);

    // Once calm frames pass beyond STEP_DOWN_COOLDOWN_FRAMES without heavy rollbacks, recovers 2f.
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::STEP_DOWN_COOLDOWN_FRAMES * 2; ++i) {
        (void)policy.DecideFrame(in);
    }
    REQUIRE(policy.ActiveDepth() == 2);

    // 2nd step-down before STEP_DOWN_BACKOFF_RESET_FRAMES doubles cooldown to 2x (360 frames).
    trigger_2f_stepdown();
    REQUIRE(policy.GetStats().depth_step_downs == 2);
    in.last_work_us = 5'000;
    for (std::uint32_t i = 0; i < (RunAheadPolicy::Thresholds::STEP_DOWN_COOLDOWN_FRAMES * 2) - 1;
         ++i) {
        REQUIRE(policy.DecideFrame(in).target_depth == 1);
    }
    REQUIRE(policy.DecideFrame(in).target_depth == 2);
    REQUIRE(policy.ActiveDepth() == 2);

    // Holding 2f stably for STEP_DOWN_BACKOFF_RESET_FRAMES resets backoff back to 1x (180 frames).
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::STEP_DOWN_BACKOFF_RESET_FRAMES; ++i) {
        REQUIRE(policy.DecideFrame(in).target_depth == 2);
    }
    trigger_2f_stepdown();
    REQUIRE(policy.GetStats().depth_step_downs == 3);
    in.last_work_us = 5'000;
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::STEP_DOWN_COOLDOWN_FRAMES - 1; ++i) {
        REQUIRE(policy.DecideFrame(in).target_depth == 1);
    }
    REQUIRE(policy.DecideFrame(in).target_depth == 2);
}

TEST_CASE("RunAheadPolicy: ADPF work floor boosts only on heavy >=2f rollbacks and decays cleanly",
          "[core][run_ahead]") {
    RunAheadPolicy policy;
    constexpr std::int64_t BUDGET_US = 16'667;
    const std::int64_t max_floor =
        (BUDGET_US * RunAheadPolicy::Thresholds::ADPF_HINT_FLOOR_MAX_PCT) / 100;

    // Off -> strictly 0.
    REQUIRE(policy.RecommendedAdpfWorkFloorUs(BUDGET_US) == 0);

    RunAheadPolicy::FrameInput in{};
    in.configured_frames = 1;
    in.eligible = true;
    in.frame_budget_us = BUDGET_US;
    in.last_work_us = 5'000;

    // 1f never requests an ADPF boost even on heavy rollbacks.
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::PRIME_PREWARM_FRAMES; ++i) {
        (void)policy.DecideFrame(in);
    }
    (void)policy.DecideFrame(in); // Prime 1f
    in.current_input.buttons = 1;
    (void)policy.DecideFrame(in); // Rollback
    in.last_work_us = 15'000;
    (void)policy.DecideFrame(in);
    REQUIRE(policy.RecommendedAdpfWorkFloorUs(BUDGET_US) == 0);

    // Switch to 2f: light rollbacks (<= 65% = 10.8 ms) stay at 0.
    in.configured_frames = 2;
    in.last_work_us = 5'000;
    (void)policy.DecideFrame(in); // ramp 1f -> 2f
    REQUIRE(policy.ActiveDepth() == 2);
    in.current_input.buttons = 2;
    (void)policy.DecideFrame(in); // Rollback
    in.last_work_us = 9'500;
    (void)policy.DecideFrame(in);
    REQUIRE(policy.RecommendedAdpfWorkFloorUs(BUDGET_US) == 0);

    // Heavy 2f rollback (16.5 ms) engages ADPF floor clamped to ADPF_HINT_FLOOR_MAX_PCT (13 ms),
    // and holds across interleaved calm commit frames.
    in.current_input.buttons = 3;
    (void)policy.DecideFrame(in); // Rollback
    in.last_work_us = 16'500;
    (void)policy.DecideFrame(in); // Calm commit observing 16.5 ms rollback work
    REQUIRE(policy.RecommendedAdpfWorkFloorUs(BUDGET_US) == max_floor);

    // Decays cleanly back to 0 after ADPF_BOOST_HOLD_FRAMES calm frames.
    in.last_work_us = 5'000;
    for (std::uint32_t i = 0; i < RunAheadPolicy::Thresholds::ADPF_BOOST_HOLD_FRAMES; ++i) {
        (void)policy.DecideFrame(in);
    }
    REQUIRE(policy.RecommendedAdpfWorkFloorUs(BUDGET_US) == 0);

    // Disengage / Reset clears floor immediately.
    in.current_input.buttons = 4;
    (void)policy.DecideFrame(in);
    in.last_work_us = 16'500;
    (void)policy.DecideFrame(in);
    REQUIRE(policy.RecommendedAdpfWorkFloorUs(BUDGET_US) == max_floor);
    policy.Reset();
    REQUIRE(policy.RecommendedAdpfWorkFloorUs(BUDGET_US) == 0);
}

TEST_CASE("RunAheadWriter/Reader: round-trip PODs, vectors, zero-copy spans, and bounds checks",
          "[core][run_ahead]") {
    std::vector<u8> buf;
    RunAheadWriter w(buf);

    const u32 a = 0xDEADBEEFu;
    const s64 b = -1234567890123LL;
    const std::vector<u16> vec = {10, 20, 30, 40, 50};
    const std::vector<u32> empty_vec;
    w.WritePod(a);
    w.WritePod(b);
    w.WriteVectorPod(vec);
    w.WriteVectorPod(empty_vec);
    u8* raw = w.ReserveBytes(4);
    raw[0] = 1;
    raw[1] = 2;
    raw[2] = 3;
    raw[3] = 4;

    RunAheadReader r(buf);
    u32 ra = 0;
    s64 rb = 0;
    std::vector<u16> rvec;
    std::vector<u32> rempty = {99};
    REQUIRE(r.ReadPod(ra));
    REQUIRE(r.ReadPod(rb));
    REQUIRE(r.ReadVectorPod(rvec));
    REQUIRE(r.ReadVectorPod(rempty));
    const u8* rraw = r.ConsumeBytes(4);
    REQUIRE(rraw != nullptr);
    REQUIRE(ra == a);
    REQUIRE(rb == b);
    REQUIRE(rvec == vec);
    REQUIRE(rempty.empty());
    REQUIRE(rraw[0] == 1);
    REQUIRE(rraw[3] == 4);
    REQUIRE(r.Remaining() == 0);
    REQUIRE_FALSE(r.Failed());

    // Overrun triggers failure cleanly without throwing or UB.
    u32 extra = 0;
    REQUIRE_FALSE(r.ReadPod(extra));
    REQUIRE(r.Failed());
}

} // namespace Core
