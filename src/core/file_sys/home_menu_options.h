// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <span>
#include "common/common_types.h"

/// What the user leaves out of the HOME Menu. Set by the frontend before a title is started.
namespace FileSys::HomeMenuOptions {

struct Options {
    /// No place for the game card: the icons can use its space
    bool hide_card_slot = false;
    /// No camera applications, and no camera on L + R
    bool disable_camera = false;
};

void Set(const Options& options);
Options Get();

/// Whether the title is one of the applications disable_camera hides: Nintendo 3DS Camera,
/// Face Raiders and AR Games, of any region and console model
bool IsCameraApplication(u64 title_id);

/**
 * Changes the HOME Menu's code for the options. The places are found by the instructions there, so
 * that it does not depend on the version or region: an option whose places are not all found, each
 * exactly once, leaves the code as it is.
 *
 * @param code the program's code as mapped
 * @param text_size the size of its instructions. The rest of their last page is free.
 * @param card_inserted whether there is a game card, which needs its place
 */
void ApplyToCode(u64 program_id, std::span<u8> code, u32 text_size, bool card_inserted);

} // namespace FileSys::HomeMenuOptions
