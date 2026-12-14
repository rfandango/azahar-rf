// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <optional>
#include <span>
#include <string>
#include <vector>
#include "common/common_types.h"

struct ExHeader_Header;

namespace FileSys::BundledMods {

/**
 * The app's built-in mods: patches that come with the app instead of files in the user's
 * load/mods folder (frame-rate mods, and add-ons such as a free camera). The frontend unpacks them
 * to a folder of its own, one folder a title (16 hex digits) and one a mod in it, each with a
 * mod.ini and, for most, a code.ips:
 *
 *   [mod]
 *   name = 120 FPS
 *   refresh = 2            ; the emulated display at 2 x 60 Hz while the mod is in use
 *   bss = 0x80684          ; the .bss the patch's own state needs (optional)
 *   exheader = <sha256>    ; the game's extended header, its .bss size taken as 0
 *   code_hash = <sha256>   ; optional SHA-256 of decompressed .code (distribution-independent)
 *   state = 004BEEFC 4 1 2 when 004BEF00 4 2   ; a value it keeps otherwise (see ValueChange)
 *
 * A game uses the ones ticked for it on the Mods screen (Settings::values.fps_mod: their folders
 * joined by '+', "fps60+freecam"), together: their code patches as one, the largest .bss and
 * display rate of them. Each only if the game's extended header is the one the mod was made for
 * (an update, another region or revision leaves it out, with a notice, as a patch for other code
 * would break the game), and only if it writes none of the code a mod before it writes (left out,
 * with a notice).
 */

/// Where the frontend has the mods. Empty: none.
void SetRoot(std::string root);

/// What LoadExec of a game does with the chosen mods.
struct Use {
    /// The .bss the mods need (0: the game's own)
    u32 bss_size = 0;
    /// Their code patches as one, to apply in place of the user's patch files (empty: none)
    std::vector<u8> ips;
    /// Whether a mod is in use at all
    bool active = false;
    /// Their names, as the Mods screen shows them, joined by " + "
    std::string name;
};

/**
 * Picks the mods chosen for the game being started, checks each against the game's extended
 * header and against the others' code, and makes the fastest refresh rate among them the
 * emulated display's. Called on every boot: with no mod chosen, or none that fits, the display
 * is at 60 Hz.
 */
Use Begin(u64 program_id, const ExHeader_Header& exheader, std::span<const u8> code = {});

/// The emulated display's multiplier the mod in use wants (1: none)
u32 RefreshMultiplier();

/// Cancels the active built-in mod (e.g. if its code patch conflicted with an external mod)
void Cancel();

/// A notice for the user from the last boot or save state load (a chosen mod left out, and
/// why), once; empty if none
std::string TakeNotice();

/// Leaves a notice for the user, in place of one not taken yet
void AddNotice(std::string text);

/// Where a value of the game's is: at an address, or through a pointer the game keeps at one
struct Place {
    u32 address = 0;
    /// address holds a pointer; the value is offset bytes after where it points
    bool through_pointer = false;
    u32 offset = 0;
    /// Its bytes: 1, 2 or 4
    u32 size = 4;

    bool operator==(const Place&) const = default;
};

/// A condition of a value change: the value at a place is (or, with equal false, is not) value
struct Condition {
    Place place;
    u32 value = 0;
    bool equal = true;

    bool operator==(const Condition&) const = default;
};

/**
 * A value of the game's that a save state needs changed, as it was saved by a boot with other mods
 * than this one's.
 *
 * A mod can keep a value of the game's otherwise than the game does where the game sets it only
 * once, at boot or as a scene begins (a frame rate, VBlanks a frame): its code is not run again
 * for it after a load, so the value stays as the state's boot left it, its mod's or the game's own,
 * until the game sets it again. Its mod.ini names each, one a line, in hex:
 *
 *   state = WHERE SIZE MOD_VALUE GAME_VALUE [when WHERE SIZE VALUE [and WHERE SIZE VALUE]...]
 *
 * WHERE an address, or [ADDRESS]+OFFSET through the pointer the game keeps at ADDRESS.
 *
 * Without "when" the value is changed only from what a mod of the state's boot, or the game,
 * keeps there (from), and only where the state's boot used other mods than this one: the state's
 * mods are told by the patch bytes of its code, so the value of an older version of a mod is left.
 *
 * With "when" the rule is the scene's own: wherever all its conditions hold (a VALUE with '!'
 * before it: the value is not VALUE), the value is set outright, to the mod's value if this boot
 * uses a mod with a rule for that place, else to the game's, whatever the state holds and
 * whichever boot saved it. For a value the game sets as a scene begins and the scene can be told
 * from memory: Fire Emblem: Awakening keeps its VBlanks a frame (1 or 2) beside the most steps a
 * frame (1 or 2), which it always sets together, so where the most steps are 2 its own is 2. Its
 * frame-rate mods make some of those scenes 60 and leave others at 30; a state saved by a boot
 * with an older version of a mod, whose patch bytes are not this one's, still gets the right one.
 * Of several rules for one place whose conditions hold, the last one's.
 */
struct ValueChange {
    Place place;
    /// All must hold for the change to be made
    std::vector<Condition> when;
    /// The values it is changed from: any other is the game's own for another case, left as it is.
    /// Not looked at where absolute.
    std::vector<u32> from;
    u32 to = 0;
    /// Set outright wherever its conditions hold (a rule with "when")
    bool absolute = false;
    /// The mod's name, and whether it is put in (false: taken out), for the log
    std::string mod;
    bool put_in = true;
};

/**
 * The value changes a save state needs after its code was made as this boot made it: of this
 * game's mods, those that the code the state's boot made (state_code, as its process's code set
 * has it) holds the patch of and this boot does not use have their values put back to the game's,
 * and those this boot uses that it does not hold have theirs set.
 */
std::vector<ValueChange> StateValueChanges(const std::vector<u8>& state_code);

} // namespace FileSys::BundledMods
