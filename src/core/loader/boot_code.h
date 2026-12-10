// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>
#include "common/common_types.h"

namespace Core {
class System;
}

namespace Loader::BootCode {

/**
 * The game's code as a boot made it, put back after a save state is loaded.
 *
 * A save state holds the game's code and its memory as they were when it was saved, so loading
 * one brings back the code of the boot that saved it: without the mod chosen for the game now
 * (Mods screen, or the user's own patch files), or with one no longer chosen, or with an older
 * version of it, and without the memory the mod keeps its own state in. A mod then did nothing
 * in a session that began with a state, or ran with memory that was not there.
 *
 * So the loader keeps what it made of the game's code at boot, next to the code as the
 * cartridge has it, and after a load the game's process gets, of its code and read-only data,
 * the places a patch writes as this boot made them (and those the patch of the boot that saved
 * the state wrote, taken out again), the memory a mod needs beyond the game's .bss, and, of its
 * writable data, what the patches set where the game has not changed it since, and the values a
 * mod keeps otherwise than the game where the game sets them only once (a scene's frame rate:
 * FileSys::BundledMods::ValueChange), its mods' way or the game's. Only for a state
 * of the same version of the game: its code may differ from the cartridge's by what patches
 * write, and by no more.
 *
 * The rest of the code stays as the state has it. A game writes its own code as it runs (one
 * that links modules into itself has hundreds of its branches set to where they landed), and
 * that is the game's state like the rest of its memory.
 */

struct Segment {
    std::size_t offset = 0;
    u32 addr = 0;
    u32 size = 0;
};

/// A stretch of the code as mapped: where it begins in it and how many bytes it has
using Stretch = std::pair<u32, u32>;

/// The stretches an IPS patch writes
std::vector<Stretch> IpsStretches(const std::vector<u8>& ips);

/**
 * Keeps the code a boot made for the game.
 * @param segments  text, read-only data, data (with .bss), as the process maps them
 * @param made      the code as mapped, patches applied, .bss included
 * @param cartridge the same without the patches
 * @param own_data_size the data segment's size with only the game's own .bss
 * @param patch     what patched it, for the log (empty: nothing)
 * @param written   the stretches the patch wrote, where they are known (empty: found by where
 *                  made and cartridge differ)
 */
void Keep(u64 program_id, const std::array<Segment, 3>& segments, std::vector<u8> made,
          std::vector<u8> cartridge, u32 own_data_size, std::string patch,
          std::vector<Stretch> written);

/// After a save state was loaded: gives the game's process the code this boot made, see above
void Restore(Core::System& system);

} // namespace Loader::BootCode
