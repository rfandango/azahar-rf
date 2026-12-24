// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "core/hle/service/am/am.h"

namespace {

constexpr u64 HEALTH_AND_SAFETY = 0x0004001000022300ULL;
constexpr u64 HEALTH_AND_SAFETY_NEW = 0x0004001020022300ULL;
constexpr u64 ESHOP = 0x0004001000022900ULL;
constexpr u64 NEW_ONLY = 0x0004003020023100ULL;

std::vector<u64> Listed(std::vector<u64_le> title_ids, bool is_new_3ds) {
    Service::AM::RemoveOtherModelVersions(title_ids, is_new_3ds);
    return {title_ids.begin(), title_ids.end()};
}

} // namespace

TEST_CASE("AM: a system title installed for both models is listed once", "[core][am]") {
    const std::vector<u64_le> installed{HEALTH_AND_SAFETY, ESHOP, HEALTH_AND_SAFETY_NEW, NEW_ONLY};
    REQUIRE(Listed(installed, true) == std::vector<u64>{ESHOP, HEALTH_AND_SAFETY_NEW, NEW_ONLY});
    REQUIRE(Listed(installed, false) == std::vector<u64>{HEALTH_AND_SAFETY, ESHOP, NEW_ONLY});
}

TEST_CASE("AM: a system title installed for one model only stays listed", "[core][am]") {
    for (const bool is_new_3ds : {false, true}) {
        REQUIRE(Listed({HEALTH_AND_SAFETY}, is_new_3ds) == std::vector<u64>{HEALTH_AND_SAFETY});
        REQUIRE(Listed({HEALTH_AND_SAFETY_NEW}, is_new_3ds) ==
                std::vector<u64>{HEALTH_AND_SAFETY_NEW});
    }
}

TEST_CASE("AM: the versions of a system title for other regions stay listed", "[core][am]") {
    constexpr u64 USA = 0x0004001000021300ULL;
    constexpr u64 USA_NEW = 0x0004001020021300ULL;
    const std::vector<u64_le> installed{USA, HEALTH_AND_SAFETY, USA_NEW, HEALTH_AND_SAFETY_NEW};
    REQUIRE(Listed(installed, true) == std::vector<u64>{USA_NEW, HEALTH_AND_SAFETY_NEW});
    REQUIRE(Listed(installed, false) == std::vector<u64>{USA, HEALTH_AND_SAFETY});
}
