// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <optional>
#include "common/alignment.h"
#include "common/logging/log.h"
#include "core/file_sys/home_menu_options.h"

namespace FileSys::HomeMenuOptions {

namespace {

std::mutex mutex;
Options current;

constexpr std::array<u64, 6> HOME_MENU_TITLE_IDS{
    0x0004003000008202, // JPN
    0x0004003000008F02, // USA
    0x0004003000009802, // EUR
    0x000400300000A102, // CHN
    0x000400300000A902, // KOR
    0x000400300000B102, // TWN
};

constexpr u32 PAGE_SIZE = 0x1000;

/// An instruction to look for. The bits outside of the mask differ between versions.
struct Pattern {
    u32 value;
    u32 mask = 0xFFFFFFFF;
};
/// The offset of a load relative to pc, and the target of a branch
constexpr u32 ANY_OFFSET = 0xFFFFF000;
constexpr u32 ANY_TARGET = 0xFF000000;

u32 Read(std::span<const u8> code, std::size_t offset) {
    u32 value;
    std::memcpy(&value, code.data() + offset, sizeof(value));
    return value;
}

void Write(std::span<u8> code, std::size_t offset, u32 value) {
    std::memcpy(code.data() + offset, &value, sizeof(value));
}

/// Where the instructions are, if they are there exactly once
std::optional<u32> Find(std::span<const u8> text, std::span<const Pattern> pattern) {
    std::optional<u32> found;
    for (std::size_t at = 0; at + pattern.size() * 4 <= text.size(); at += 4) {
        bool matches = true;
        for (std::size_t i = 0; matches && i < pattern.size(); i++) {
            matches = (Read(text, at + i * 4) & pattern[i].mask) ==
                      (pattern[i].value & pattern[i].mask);
        }
        if (matches) {
            if (found) {
                return std::nullopt;
            }
            found = static_cast<u32>(at);
        }
    }
    return found;
}

u32 Branch(u32 opcode, u32 from, u32 to) {
    return opcode | (((to - from - 8) >> 2) & 0x00FFFFFF);
}

u32 BranchTarget(u32 instruction, u32 from) {
    // (The 24 bits are signed)
    return from + 8 + static_cast<u32>(static_cast<s32>(instruction << 8) >> 6);
}

bool HideCardSlot(std::span<u8> code, u32 text_size) {
    // s16 GetSavedCardPosition()
    static constexpr std::array<Pattern, 5> get_position{{
        {0xE59F0000, ANY_OFFSET}, // ldr r0, [pc, #...]
        {0xE5900000},             // ldr r0, [r0]
        {0xE5900000},             // ldr r0, [r0]
        {0xE1D000B2},             // ldrh r0, [r0, #2]
        {0xE12FFF1E},             // bx lr
    }};
    // void SetSavedCardPosition(s16 position)
    static constexpr std::array<Pattern, 8> set_position{{
        {0xE59F1000, ANY_OFFSET}, // ldr r1, [pc, #...]
        {0xE5911000},             // ldr r1, [r1]
        {0xE5912000},             // ldr r2, [r1]
        {0xE1D220B2},             // ldrh r2, [r2, #2]
        {0xE1520000},             // cmp r2, r0
        {0x0A000000, ANY_TARGET}, // beq ...
        {0xE3A02001},             // mov r2, #1
        {0xE5C12008},             // strb r2, [r1, #8]
    }};
    const auto text = code.first(text_size);
    const auto get = Find(text, get_position);
    const auto set = Find(text, set_position);
    if (!get || !set) {
        return false;
    }

    // The menu shows 360 places, 0 to 359, and has room for one more. There the slot exists, as
    // the menu expects, but is not shown.
    Write(code, *get, 0xE3A00F5A);     // mov r0, #360
    Write(code, *get + 4, 0xE12FFF1E); // bx lr
    // Its position is kept for when it is shown again, and for other emulators with these files
    Write(code, *set, 0xE12FFF1E); // bx lr
    return true;
}

bool DisableCamera(std::span<u8> code, u32 text_size) {
    // l_or_r = (pressed & (L | R)) != 0, and Y alongside it. What follows for l_or_r: L and R each
    // bring up the hint of how to start the camera, and both start it.
    static constexpr std::array<Pattern, 4> l_or_r{{
        {0xE3140C03}, // tst r4, #0x300
        {0xE2041B02}, // and r1, r4, #0x800
        {0x13A07001}, // movne r7, #1
        {0x03A07000}, // moveq r7, #0
    }};
    // wrapper = layout->FindPane("N_Wrapper_00"), as the top screen's layout is made
    static constexpr std::array<Pattern, 7> layout_made{{
        {0xE594027C},             // ldr r0, [r4, #0x27c]
        {0xE28F1000, ANY_OFFSET}, // add r1, pc, #...
        {0xEB000000, ANY_TARGET}, // bl FindPane
        {0xE5840318},             // str r0, [r4, #0x318]
        {0xE594027C},             // ldr r0, [r4, #0x27c]
        {0xE28F1000, ANY_OFFSET}, // add r1, pc, #...
        {0xEB000000, ANY_TARGET}, // bl FindPane
    }};
    const auto text = code.first(text_size);
    const auto buttons = Find(text, l_or_r);
    const auto layout = Find(text, layout_made);
    if (!buttons || !layout) {
        return false;
    }

    // Run as the layout is made, at the end of the instructions' last page. Hides the pane with the
    // camera and "L + R". The bar behind it is one picture as wide as the screen, with a raised
    // corner for this prompt and one for that of Y, each a texture of its own with the coordinates
    // clamped outside of the corner. The first is the right corner's: with its left coordinate on
    // the right too there is no corner.
    const u32 find_pane = BranchTarget(Read(code, *layout + 8), *layout + 8);
    const u32 hide = Common::AlignUp(text_size, 4);
    const std::array<u32, 33> hide_prompt{
        0xE5840318,                               // str r0, [r4, #0x318]
        0xE92D4010,                               // push {r4, lr}
        0xE594027C,                               // ldr r0, [r4, #0x27c]
        0xE28F1048,                               // add r1, pc, #0x48
        Branch(0xEB000000, hide + 16, find_pane), // bl FindPane
        0xE3500000,                               // cmp r0, #0
        0x15D010B7,                               // ldrbne r1, [r0, #0xb7]
        0x13C11001,                               // bicne r1, r1, #1 (visible)
        0x15C010B7,                               // strbne r1, [r0, #0xb7]
        0xE28F1038,                               // add r1, pc, #0x38
        Branch(0xEB000000, hide + 40, hide + 52), // bl no_corner
        0xE28F1040,                               // add r1, pc, #0x40
        0xE8BD4010,                               // pop {r4, lr}
        0xE92D4010,                               // no_corner: push {r4, lr}
        0xE594027C,                               // ldr r0, [r4, #0x27c]
        Branch(0xEB000000, hide + 60, find_pane), // bl FindPane
        0xE3500000,                               // cmp r0, #0
        0x15900150,                               // ldrne r0, [r0, #0x150] (coordinates)
        0x13500000,                               // cmpne r0, #0
        0x15901000,                               // ldrne r1, [r0] (left)
        0x15801008,                               // strne r1, [r0, #8] (right, at the top)
        0x15801018,                               // strne r1, [r0, #0x18] (and at the bottom)
        0xE8BD8010,                               // pop {r4, pc}
        // clang-format off
        0x5F525F4E, 0x00003030,                         // "N_R_00"
        0x656D6143, 0x61426172, 0x305F6573, 0x00000030, // "CameraBase_00"
        0x656D6143, 0x61426172, 0x5F536573, 0x00003030, // "CameraBaseS_00", its shadow
        // clang-format on
    };
    const u32 size = static_cast<u32>(sizeof(hide_prompt));
    if (hide + size > Common::AlignUp(text_size, PAGE_SIZE) || hide + size > code.size() ||
        std::ranges::any_of(code.subspan(hide, size), [](u8 byte) { return byte != 0; })) {
        return false;
    }
    std::memcpy(code.data() + hide, hide_prompt.data(), size);
    Write(code, *layout + 12, Branch(0xEB000000, *layout + 12, hide)); // bl

    // L and R are never pressed, as far as the camera goes
    Write(code, *buttons + 8, 0x13A07000); // movne r7, #0
    return true;
}

} // Anonymous namespace

void Set(const Options& options) {
    std::scoped_lock lock{mutex};
    current = options;
}

Options Get() {
    std::scoped_lock lock{mutex};
    return current;
}

bool IsCameraApplication(u64 title_id) {
    // 00040010'mmm2ruvv: mmm 000 or 200 (New 3DS), r region, u application, vv version
    if ((title_id >> 32) != 0x00040010 || (title_id & 0xDFFF0000) != 0x00020000) {
        return false;
    }
    // (Regions are 0 to 8. Others are not applications but system modules.)
    const u32 region = static_cast<u32>(title_id >> 12) & 0xF;
    const u32 application = static_cast<u32>(title_id >> 8) & 0xF;
    if (region > 8) {
        return false;
    }
    return application == 0x4 || application == 0xD || application == 0xE;
}

void ApplyToCode(u64 program_id, std::span<u8> code, u32 text_size, bool card_inserted) {
    if (std::ranges::find(HOME_MENU_TITLE_IDS, program_id) == HOME_MENU_TITLE_IDS.end() ||
        text_size > code.size()) {
        return;
    }
    const Options options = Get();
    if (options.hide_card_slot && !card_inserted && !HideCardSlot(code, text_size)) {
        LOG_WARNING(Service_FS, "The game card slot of this HOME Menu version can't be hidden");
    }
    if (options.disable_camera && !DisableCamera(code, text_size)) {
        LOG_WARNING(Service_FS, "The camera of this HOME Menu version can't be disabled");
    }
}

} // namespace FileSys::HomeMenuOptions
