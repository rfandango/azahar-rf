// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#include <cstring>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "core/file_sys/home_menu_options.h"

namespace Options = FileSys::HomeMenuOptions;

namespace {
constexpr u64 HOME_MENU = 0x0004003000009802;
constexpr u32 TEXT_SIZE = 0x100;

/// Made-up code with the places the options change: at 0x00, 0x20, 0x40 and 0x60
std::vector<u8> MakeCode() {
    std::vector<u32> words(0x1000 / 4);
    const auto put = [&words](std::size_t at, std::initializer_list<u32> list) {
        std::copy(list.begin(), list.end(), words.begin() + at / 4);
    };
    put(0x00, {0xE59F000C, 0xE5900000, 0xE5900000, 0xE1D000B2, 0xE12FFF1E});
    put(0x20, {0xE59F1024, 0xE5911000, 0xE5912000, 0xE1D220B2, 0xE1520000, 0x0A000003, 0xE3A02001,
               0xE5C12008});
    put(0x40, {0xE3140C03, 0xE2041B02, 0x13A07001, 0x03A07000});
    // (bl to 0xC0)
    put(0x60, {0xE594027C, 0xE28F1FA1, 0xEB000014, 0xE5840318, 0xE594027C, 0xE28F1F89, 0xEB000010});
    std::vector<u8> code(words.size() * 4);
    std::memcpy(code.data(), words.data(), code.size());
    return code;
}

u32 Word(const std::vector<u8>& code, std::size_t at) {
    u32 value;
    std::memcpy(&value, code.data() + at, sizeof(value));
    return value;
}
} // namespace

TEST_CASE("HomeMenuOptions::IsCameraApplication", "[core][file_sys]") {
    REQUIRE(Options::IsCameraApplication(0x0004001000022400)); // Nintendo 3DS Camera
    REQUIRE(Options::IsCameraApplication(0x0004001000021400)); // of another region
    REQUIRE(Options::IsCameraApplication(0x0004001000022D00)); // Face Raiders
    REQUIRE(Options::IsCameraApplication(0x0004001020022D00)); // for the New 3DS
    REQUIRE(Options::IsCameraApplication(0x0004001000022E00)); // AR Games
    REQUIRE_FALSE(Options::IsCameraApplication(0x0004001000022500)); // Nintendo 3DS Sound
    REQUIRE_FALSE(Options::IsCameraApplication(0x0004001000022000)); // System Settings
    REQUIRE_FALSE(Options::IsCameraApplication(0x000400100002D400));
    REQUIRE_FALSE(Options::IsCameraApplication(0x0004000000022400));
}

TEST_CASE("HomeMenuOptions::ApplyToCode", "[core][file_sys]") {
    const auto original = MakeCode();
    auto code = original;

    SECTION("nothing chosen") {
        Options::Set({});
        Options::ApplyToCode(HOME_MENU, code, TEXT_SIZE, false);
        REQUIRE(code == original);
    }
    SECTION("another program") {
        Options::Set({.hide_card_slot = true, .disable_camera = true});
        Options::ApplyToCode(0x0004000000125600, code, TEXT_SIZE, false);
        REQUIRE(code == original);
    }
    SECTION("the card slot") {
        Options::Set({.hide_card_slot = true});
        Options::ApplyToCode(HOME_MENU, code, TEXT_SIZE, false);
        REQUIRE(Word(code, 0x00) == 0xE3A00F5A);
        REQUIRE(Word(code, 0x04) == 0xE12FFF1E);
        REQUIRE(Word(code, 0x20) == 0xE12FFF1E);
        REQUIRE(Word(code, 0x48) == Word(original, 0x48));
    }
    SECTION("the card slot with a card in it") {
        Options::Set({.hide_card_slot = true});
        Options::ApplyToCode(HOME_MENU, code, TEXT_SIZE, true);
        REQUIRE(code == original);
    }
    SECTION("the camera") {
        Options::Set({.disable_camera = true});
        Options::ApplyToCode(HOME_MENU, code, TEXT_SIZE, false);
        REQUIRE(Word(code, 0x00) == Word(original, 0x00));
        REQUIRE(Word(code, 0x48) == 0x13A07000);
        REQUIRE(Word(code, 0x6C) == 0xEB000023);  // bl 0x100
        REQUIRE(Word(code, 0x110) == 0xEBFFFFEA); // bl 0xC0
        REQUIRE(Word(code, 0x128) == 0xEB000001); // bl 0x134
        REQUIRE(Word(code, 0x13C) == 0xEBFFFFDF); // bl 0xC0
        // What the three "add r1, pc, #..." point at
        const auto name = [&code](std::size_t at) {
            return reinterpret_cast<const char*>(code.data() + at + 8 + (Word(code, at) & 0xFF));
        };
        REQUIRE(std::strcmp(name(0x10C), "N_R_00") == 0);
        REQUIRE(std::strcmp(name(0x124), "CameraBase_00") == 0);
        REQUIRE(std::strcmp(name(0x12C), "CameraBaseS_00") == 0);
    }
    SECTION("a place found twice") {
        std::memcpy(code.data() + 0xA0, code.data(), 0x14);
        const auto ambiguous = code;
        Options::Set({.hide_card_slot = true});
        Options::ApplyToCode(HOME_MENU, code, TEXT_SIZE, false);
        REQUIRE(code == ambiguous);
    }
    Options::Set({});
}
