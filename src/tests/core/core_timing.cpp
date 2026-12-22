// Copyright 2016 Dolphin Emulator Project / 2017 Dolphin Emulator Project
// Licensed under GPLv2+
// Refer to the license.txt file included.

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <bitset>
#include <sstream>
#include <string>
#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include "common/file_util.h"
#include "common/thread_queue_list.h"
#include "core/core.h"
#include "core/core_timing.h"

// Numbers are chosen randomly to make sure the correct one is given.
static constexpr std::array<u64, 5> CB_IDS{{42, 144, 93, 1026, UINT64_C(0xFFFF7FFFF7FFFF)}};
static constexpr int MAX_SLICE_LENGTH =
    BASE_CLOCK_RATE_ARM11 / 234; // Copied from CoreTiming internals

static std::bitset<CB_IDS.size()> callbacks_ran_flags;
static u64 expected_callback = 0;
static s64 lateness = 0;

template <unsigned int IDX>
void CallbackTemplate(std::uintptr_t user_data, s64 cycles_late) {
    static_assert(IDX < CB_IDS.size(), "IDX out of range");
    callbacks_ran_flags.set(IDX);
    REQUIRE(CB_IDS[IDX] == user_data);
    REQUIRE(CB_IDS[IDX] == expected_callback);
    REQUIRE(lateness == cycles_late);
}

static void AdvanceAndCheck(Core::Timing& timing, u32 idx, int downcount, int expected_lateness = 0,
                            int cpu_downcount = 0) {
    callbacks_ran_flags = 0;
    expected_callback = CB_IDS[idx];
    lateness = expected_lateness;

    timing.GetTimer(0)->AddTicks(timing.GetTimer(0)->GetDowncount() -
                                 cpu_downcount); // Pretend we executed X cycles of instructions.

    timing.GetTimer(0)->Advance();
    timing.GetTimer(0)->SetNextSlice();

    REQUIRE(decltype(callbacks_ran_flags)().set(idx) == callbacks_ran_flags);
    REQUIRE(downcount == timing.GetTimer(0)->GetDowncount());
}

TEST_CASE("CoreTiming[BasicOrder]", "[core]") {
    Core::Timing timing(1, 100);

    Core::TimingEventType* cb_a = timing.RegisterEvent("callbackA", CallbackTemplate<0>);
    Core::TimingEventType* cb_b = timing.RegisterEvent("callbackB", CallbackTemplate<1>);
    Core::TimingEventType* cb_c = timing.RegisterEvent("callbackC", CallbackTemplate<2>);
    Core::TimingEventType* cb_d = timing.RegisterEvent("callbackD", CallbackTemplate<3>);
    Core::TimingEventType* cb_e = timing.RegisterEvent("callbackE", CallbackTemplate<4>);

    // Enter slice 0
    timing.GetTimer(0)->Advance();
    timing.GetTimer(0)->SetNextSlice();

    // D -> B -> C -> A -> E
    timing.ScheduleEvent(1000, cb_a, CB_IDS[0], 0);
    REQUIRE(1000 == timing.GetTimer(0)->GetDowncount());
    timing.ScheduleEvent(500, cb_b, CB_IDS[1], 0);
    REQUIRE(500 == timing.GetTimer(0)->GetDowncount());
    timing.ScheduleEvent(800, cb_c, CB_IDS[2], 0);
    REQUIRE(500 == timing.GetTimer(0)->GetDowncount());
    timing.ScheduleEvent(100, cb_d, CB_IDS[3], 0);
    REQUIRE(100 == timing.GetTimer(0)->GetDowncount());
    timing.ScheduleEvent(1200, cb_e, CB_IDS[4], 0);
    REQUIRE(100 == timing.GetTimer(0)->GetDowncount());

    AdvanceAndCheck(timing, 3, 400);
    AdvanceAndCheck(timing, 1, 300);
    AdvanceAndCheck(timing, 2, 200);
    AdvanceAndCheck(timing, 0, 200);
    AdvanceAndCheck(timing, 4, MAX_SLICE_LENGTH);
}

namespace SharedSlotTest {
static unsigned int counter = 0;

template <unsigned int ID>
void FifoCallback(std::uintptr_t user_data, s64 cycles_late) {
    static_assert(ID < CB_IDS.size(), "ID out of range");
    callbacks_ran_flags.set(ID);
    REQUIRE(CB_IDS[ID] == user_data);
    REQUIRE(ID == counter);
    REQUIRE(lateness == cycles_late);
    ++counter;
}
} // namespace SharedSlotTest

TEST_CASE("CoreTiming[SharedSlot]", "[core]") {
    using namespace SharedSlotTest;

    Core::Timing timing(1, 100);

    Core::TimingEventType* cb_a = timing.RegisterEvent("callbackA", FifoCallback<0>);
    Core::TimingEventType* cb_b = timing.RegisterEvent("callbackB", FifoCallback<1>);
    Core::TimingEventType* cb_c = timing.RegisterEvent("callbackC", FifoCallback<2>);
    Core::TimingEventType* cb_d = timing.RegisterEvent("callbackD", FifoCallback<3>);
    Core::TimingEventType* cb_e = timing.RegisterEvent("callbackE", FifoCallback<4>);

    timing.ScheduleEvent(1000, cb_a, CB_IDS[0], 0);
    timing.ScheduleEvent(1000, cb_b, CB_IDS[1], 0);
    timing.ScheduleEvent(1000, cb_c, CB_IDS[2], 0);
    timing.ScheduleEvent(1000, cb_d, CB_IDS[3], 0);
    timing.ScheduleEvent(1000, cb_e, CB_IDS[4], 0);

    // Enter slice 0
    timing.GetTimer(0)->Advance();
    timing.GetTimer(0)->SetNextSlice();
    REQUIRE(1000 == timing.GetTimer(0)->GetDowncount());

    callbacks_ran_flags = 0;
    counter = 0;
    lateness = 0;
    timing.GetTimer(0)->AddTicks(timing.GetTimer(0)->GetDowncount());
    timing.GetTimer(0)->Advance();
    timing.GetTimer(0)->SetNextSlice();
    REQUIRE(MAX_SLICE_LENGTH == timing.GetTimer(0)->GetDowncount());
    REQUIRE(0x1FULL == callbacks_ran_flags.to_ullong());
}

TEST_CASE("CoreTiming[PredictableLateness]", "[core]") {
    Core::Timing timing(1, 100);

    Core::TimingEventType* cb_a = timing.RegisterEvent("callbackA", CallbackTemplate<0>);
    Core::TimingEventType* cb_b = timing.RegisterEvent("callbackB", CallbackTemplate<1>);

    // Enter slice 0
    timing.GetTimer(0)->Advance();
    timing.GetTimer(0)->SetNextSlice();

    timing.ScheduleEvent(100, cb_a, CB_IDS[0], 0);
    timing.ScheduleEvent(200, cb_b, CB_IDS[1], 0);

    AdvanceAndCheck(timing, 0, 90, 10, -10); // (100 - 10)
    AdvanceAndCheck(timing, 1, MAX_SLICE_LENGTH, 50, -50);
}

namespace ChainSchedulingTest {
static int reschedules = 0;

static void RescheduleCallback(Core::Timing& timing, std::uintptr_t user_data, s64 cycles_late) {
    --reschedules;
    REQUIRE(reschedules >= 0);
    REQUIRE(lateness == cycles_late);

    if (reschedules > 0)
        timing.ScheduleEvent(1000, reinterpret_cast<Core::TimingEventType*>(user_data), user_data);
}
} // namespace ChainSchedulingTest

TEST_CASE("CoreTiming[ChainScheduling]", "[core]") {
    using namespace ChainSchedulingTest;

    Core::Timing timing(1, 100);

    Core::TimingEventType* cb_a = timing.RegisterEvent("callbackA", CallbackTemplate<0>);
    Core::TimingEventType* cb_b = timing.RegisterEvent("callbackB", CallbackTemplate<1>);
    Core::TimingEventType* cb_c = timing.RegisterEvent("callbackC", CallbackTemplate<2>);
    Core::TimingEventType* cb_rs = timing.RegisterEvent(
        "callbackReschedule", [&timing](std::uintptr_t user_data, s64 cycles_late) {
            RescheduleCallback(timing, user_data, cycles_late);
        });

    // Enter slice 0
    timing.GetTimer(0)->Advance();
    timing.GetTimer(0)->SetNextSlice();

    timing.ScheduleEvent(800, cb_a, CB_IDS[0], 0);
    timing.ScheduleEvent(1000, cb_b, CB_IDS[1], 0);
    timing.ScheduleEvent(2200, cb_c, CB_IDS[2], 0);
    timing.ScheduleEvent(1000, cb_rs, reinterpret_cast<u64>(cb_rs), 0);
    REQUIRE(800 == timing.GetTimer(0)->GetDowncount());

    reschedules = 3;
    AdvanceAndCheck(timing, 0, 200);  // cb_a
    AdvanceAndCheck(timing, 1, 1000); // cb_b, cb_rs
    REQUIRE(2 == reschedules);

    timing.GetTimer(0)->AddTicks(timing.GetTimer(0)->GetDowncount());
    timing.GetTimer(0)->Advance();
    timing.GetTimer(0)->SetNextSlice(); // cb_rs
    REQUIRE(1 == reschedules);
    REQUIRE(200 == timing.GetTimer(0)->GetDowncount());

    AdvanceAndCheck(timing, 2, 800); // cb_c

    timing.GetTimer(0)->AddTicks(timing.GetTimer(0)->GetDowncount());
    timing.GetTimer(0)->Advance();
    timing.GetTimer(0)->SetNextSlice(); // cb_rs
    REQUIRE(0 == reschedules);
    REQUIRE(MAX_SLICE_LENGTH == timing.GetTimer(0)->GetDowncount());
}

TEST_CASE("ClockGovernorPolicy: N3DS throttle, O3DS burst immunity, floor, and step-up",
          "[core]") {
    Core::ClockGovernorPolicy policy;
    using T = Core::ClockGovernorPolicy::Thresholds;

    // 1. N3DS (asked=3.0): overloaded + CPU-bound (> ALL_OF_IT) steps down proportionally.
    const double throttled =
        policy.EvaluateStretch(/*granted=*/3.0, /*asked=*/3.0, /*load=*/1.2, /*own_load=*/1.2,
                               /*busiest=*/0.95, /*console_floor=*/false);
    CHECK(throttled < 3.0);
    CHECK(throttled >= 1.0);

    // 2. When load < ROOM, steps up gradually capped by STEP_UP (1.1x).
    const double raised = policy.EvaluateStretch(throttled, 3.0, 0.5, 0.5, 0.95, false);
    CHECK(raised > throttled);
    CHECK(raised <= throttled * T::STEP_UP + 1e-6);

    // 3. At O3DS clock (1.0): requires FOR_A_WHILE (3) consecutive overloaded own_load stretches
    // before dropping below 1.0x (immune to 1-2 stretch JIT bursts).
    policy.Reset();
    for (u32 i = 1; i < T::FOR_A_WHILE; ++i) {
        CHECK(policy.EvaluateStretch(1.0, 1.0, 1.3, 1.3, 0.95, false) == 1.0);
    }
    const double below = policy.EvaluateStretch(1.0, 1.0, 1.3, 1.3, 0.95, false);
    CHECK(below < 1.0);
    CHECK(below >= T::LEAST);

    // 4. ConsoleClockFloor clamps granted back up to 1.0x immediately.
    CHECK(policy.EvaluateStretch(below, 1.0, 1.3, 1.3, 0.95, /*console_floor=*/true) == 1.0);

    // 5. Pause rejection (> NOT_A_MEASURE_US) resets accumulator and preserves granted.
    policy.Reset();
    const double kept = policy.StepVBlank(2.5, 3.0, 16667, T::NOT_A_MEASURE_US + 1, 1000, 1.0,
                                          false, 1, [](std::size_t, u64&, u64&) {});
    CHECK(kept == 2.5);
}

TEST_CASE("CoreTiming: AdvanceFast and FireDueEvents match Advance", "[core]") {
    Core::Timing timing(2, 100);
    int fired = 0;
    s64 last_late = -1;
    Core::TimingEventType* cb = timing.RegisterEvent(
        "fast_cb", [&](std::uintptr_t, s64 cycles_late) {
            ++fired;
            last_late = cycles_late;
        });

    auto timer0 = timing.GetTimer(0);
    timer0->Advance();
    timer0->SetNextSlice(1000);
    timing.ScheduleEvent(500, cb, 0, 0);

    // Advance partway: no event due yet.
    timer0->AddTicks(300);
    REQUIRE_FALSE(timer0->AdvanceFast());
    REQUIRE(fired == 0);

    // Idle through the rest of the 200-tick window to reach the event.
    timer0->SetNextSlice(200);
    timer0->Idle();
    REQUIRE(timer0->GetIdleTicks() == 200);
    REQUIRE(timer0->AdvanceFast());
    REQUIRE(timer0->GetIdleTicks() == 0);
    REQUIRE(fired == 0);
    timer0->FireDueEvents();
    REQUIRE(fired == 1);
    REQUIRE(last_late == 0);
}

TEST_CASE("ThreadQueueList: bitmask priority operations and serialization round-trip", "[core]") {
    Common::ThreadQueueList<int, 64> q;
    REQUIRE(q.empty());
    REQUIRE(q.get_first() == 0);
    REQUIRE(q.pop_first().second == 0);
    REQUIRE(q.pop_first_better(0).second == 0);
    REQUIRE(q.pop_first_better(63).second == 0);

    q.prepare(63);
    q.push_back(63, 100);
    q.prepare(0);
    q.push_back(0, 1);
    q.prepare(24);
    q.push_back(24, 24);
    q.push_front(24, 23);

    REQUIRE_FALSE(q.empty());
    REQUIRE(q.get_first() == 1);
    // Nothing is strictly better than priority 0.
    REQUIRE(q.pop_first_better(0).second == 0);
    // Priority 0 is better than priority 1.
    auto [p0, v0] = q.pop_first_better(1);
    REQUIRE(p0 == 0);
    REQUIRE(v0 == 1);
    REQUIRE(q.get_first() == 23);

    // Move item from 63 to 10, then round-trip through Boost serialization.
    q.move(100, 63, 10);
    REQUIRE(q.get_first() == 100);

    std::stringstream ss;
    {
        boost::archive::binary_oarchive oa(ss);
        oa << q;
    }
    Common::ThreadQueueList<int, 64> loaded;
    {
        boost::archive::binary_iarchive ia(ss);
        ia >> loaded;
    }
    REQUIRE_FALSE(loaded.empty());
    REQUIRE(loaded.get_first() == 100);
    REQUIRE(loaded.pop_first_better(24) == std::pair<unsigned int, int>{10u, 100});
    REQUIRE(loaded.pop_first() == std::pair<unsigned int, int>{24u, 23});
    REQUIRE(loaded.pop_first() == std::pair<unsigned int, int>{24u, 24});
    REQUIRE(loaded.empty());
    REQUIRE(loaded.get_first() == 0);

    q.remove(10, 100);
    q.remove(24, 23);
    q.remove(24, 24);
    REQUIRE(q.empty());
}

// TODO: Add tests for multiple timers
