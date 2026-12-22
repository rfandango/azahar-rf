// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#include <algorithm>
#include <mutex>
#include <optional>
#include <utility>
#include <fmt/format.h>
#include "common/logging/log.h"
#include "core/arm/arm_interface.h"
#include "core/core.h"
#include "core/file_sys/bundled_mods.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/process.h"
#include "core/hle/kernel/vm_manager.h"
#include "core/loader/boot_code.h"
#include "core/memory.h"

namespace Loader::BootCode {

namespace {

/// The most a state's code (text and read-only data) may differ from the cartridge's by and be
/// taken for the same version of the game with other patches: the patches that come with the
/// app write a few kilobytes, an update of a game changes most of its code
constexpr std::size_t MAX_PATCHED_BYTES = 256 * 1024;

struct Kept {
    u64 program_id = 0;
    std::array<Segment, 3> segments{};
    std::vector<u8> made;
    std::vector<u8> cartridge;
    u32 own_data_size = 0;
    std::string patch;
    std::vector<Stretch> written;
};

/// The most zero bytes of the cartridge's code between two places a patch changed that are
/// taken for the patch's as well, where the stretches it wrote are not known
constexpr u32 MAX_PATCH_GAP = 1024;

/// How many of the places a game wrote into its own code the log is told the addresses of
constexpr std::size_t MAX_PLACES_TOLD = 8;

std::mutex mutex;
Kept kept;

/// Bytes at which a and b differ over [offset, offset + size) (each as far as it reaches)
std::size_t CountDiffering(const std::vector<u8>& a, const std::vector<u8>& b, std::size_t offset,
                           std::size_t size) {
    std::size_t count = 0;
    for (std::size_t i = offset; i < offset + size; i++) {
        const bool in_a = i < a.size();
        const bool in_b = i < b.size();
        if (in_a != in_b || (in_a && a[i] != b[i])) {
            count++;
        }
    }
    return count;
}

/// Where a value is in the game's memory, if it is mapped (and the pointer to it is)
std::optional<VAddr> Locate(Memory::MemorySystem& memory, const Kernel::Process& process,
                            const FileSys::BundledMods::Place& place) {
    if (!memory.IsValidVirtualAddress(process, place.address)) {
        return std::nullopt;
    }
    if (!place.through_pointer) {
        return place.address;
    }
    u32 pointer = 0;
    memory.ReadBlock(process, place.address, &pointer, sizeof(pointer));
    const VAddr address = pointer + place.offset;
    if (pointer == 0 || !memory.IsValidVirtualAddress(process, address) ||
        !memory.IsValidVirtualAddress(process, address + place.size - 1)) {
        return std::nullopt;
    }
    return address;
}

u32 ReadValue(Memory::MemorySystem& memory, const Kernel::Process& process, VAddr address,
              u32 size) {
    u32 value = 0;
    memory.ReadBlock(process, address, &value, size);
    return value;
}

void Refuse(const std::string& why) {
    LOG_WARNING(Loader, "Save state: the game's code left as the state has it: {}", why);
    if (!kept.patch.empty()) {
        FileSys::BundledMods::AddNotice(
            fmt::format("{} is not in use after loading this save state: {}. Start the game "
                        "anew to use it.",
                        kept.patch, why));
    }
}

} // namespace

std::vector<Stretch> IpsStretches(const std::vector<u8>& ips) {
    // (As FileSys::Patch::ApplyIpsPatch reads it)
    std::vector<Stretch> stretches;
    if (ips.size() < 8 || !std::equal(ips.begin(), ips.begin() + 5, "PATCH")) {
        return stretches;
    }
    std::size_t cursor = 5;
    const std::size_t end = ips.size() - 3;
    while (cursor + 5 <= ips.size() && cursor < end) {
        if (ips[cursor] == 'E' && ips[cursor + 1] == 'O' && ips[cursor + 2] == 'F') {
            break;
        }
        const u32 offset = ips[cursor] << 16 | ips[cursor + 1] << 8 | ips[cursor + 2];
        u32 length = ips[cursor + 3] << 8 | ips[cursor + 4];
        if (length == 0) {
            // (One value so many times)
            if (cursor + 8 > ips.size()) {
                break;
            }
            length = ips[cursor + 5] << 8 | ips[cursor + 6];
            cursor += 8;
        } else {
            cursor += 5 + length;
        }
        stretches.emplace_back(offset, length);
    }
    return stretches;
}

void Keep(u64 program_id, const std::array<Segment, 3>& segments, std::vector<u8> made,
          std::vector<u8> cartridge, u32 own_data_size, std::string patch,
          std::vector<Stretch> written) {
    std::scoped_lock lock{mutex};
    kept = Kept{
        .program_id = program_id,
        .segments = segments,
        .made = std::move(made),
        .cartridge = std::move(cartridge),
        .own_data_size = own_data_size,
        .patch = std::move(patch),
        .written = std::move(written),
    };
}

void Restore(Core::System& system) {
    std::scoped_lock lock{mutex};
    if (kept.program_id == 0) {
        return;
    }
    std::shared_ptr<Kernel::Process> process;
    for (const auto& candidate : system.Kernel().GetProcessList()) {
        if (candidate->codeset && candidate->codeset->program_id == kept.program_id) {
            process = candidate;
            break;
        }
    }
    if (!process) {
        return;
    }
    Kernel::CodeSet& state = *process->codeset;
    const Segment& text = kept.segments[0];
    const Segment& ro = kept.segments[1];
    const Segment& data = kept.segments[2];

    // The same version of the game: its code laid out as this boot's, and the same but for what
    // patches wrote
    for (std::size_t i = 0; i < 2; i++) {
        if (state.segments[i].addr != kept.segments[i].addr ||
            state.segments[i].size != kept.segments[i].size ||
            state.segments[i].offset != kept.segments[i].offset) {
            Refuse("it was saved with another version of the game");
            return;
        }
    }
    if (state.DataSegment().addr != data.addr || state.DataSegment().offset != data.offset) {
        Refuse("it was saved with another version of the game");
        return;
    }
    const std::size_t differing =
        CountDiffering(state.memory, kept.cartridge, text.offset, text.size) +
        CountDiffering(state.memory, kept.cartridge, ro.offset, ro.size);
    if (differing > MAX_PATCHED_BYTES) {
        Refuse("it was saved with another version of the game");
        return;
    }

    auto& memory = system.Memory();

    // The memory a mod keeps its own state in, after the game's .bss, where the state has less
    const u32 state_data_size = state.DataSegment().size;
    u32 mapped = 0;
    if (state_data_size < data.size) {
        VAddr out{};
        const Result result = process->HeapAllocate(
            &out, data.addr + state_data_size, data.size - state_data_size,
            Kernel::VMAPermission::ReadWrite, Kernel::MemoryState::Private, true);
        if (result != ResultSuccess) {
            Refuse("the memory it needs is not free in it");
            return;
        }
        mapped = data.size - state_data_size;
    }

    // Text and read-only data. What this boot's patch writes is made as this boot made it, all
    // of it: a patch keeps code of its own in the empty end of a segment and values among that
    // code that it changes as it runs, and with only some of its bytes set the code of one
    // version is left mixed with what another left there. Outside it, what the patch of the
    // boot that saved the state wrote is taken out again where the game has left it so. The
    // rest stays as the state has it: a game writes its own code as it runs (one that links
    // modules into itself at run time has hundreds of its branches set to where they landed,
    // and with the code as a boot begins with they lead nowhere: with all of this boot's code
    // put over the state's, Pokemon Omega Ruby and Ultra Moon stopped with a panic right after
    // any state was loaded), and that is the game's state like the rest of its memory.
    const auto started_as = [&state](std::size_t at) -> u8 {
        return at < state.memory.size() ? state.memory[at] : 0;
    };
    const std::size_t code_end =
        std::min(kept.made.size(), std::max(text.offset + text.size, ro.offset + ro.size));
    std::vector<u8> ours(code_end, 0);
    if (!kept.written.empty()) {
        for (const auto& [offset, size] : kept.written) {
            for (std::size_t at = offset; at < std::min<std::size_t>(offset + size, code_end);
                 at++) {
                ours[at] = 1;
            }
        }
    } else {
        // (The stretches are not known: the words that differ from the cartridge's, and the
        // zero bytes of the cartridge between two of them, a patch's own code among the
        // emptiness it was put into)
        std::size_t last = code_end;
        for (std::size_t at = 0; at < code_end; at++) {
            const u8 cartridge = at < kept.cartridge.size() ? kept.cartridge[at] : 0;
            if (kept.made[at] == cartridge) {
                continue;
            }
            const std::size_t word = at & ~std::size_t{3};
            if (last != code_end && word > last && word - last <= MAX_PATCH_GAP &&
                std::all_of(kept.cartridge.begin() + std::min(last, kept.cartridge.size()),
                            kept.cartridge.begin() + std::min(word, kept.cartridge.size()),
                            [](u8 byte) { return byte == 0; })) {
                std::fill(ours.begin() + last, ours.begin() + word, 1);
            }
            last = std::min(word + 4, code_end);
            std::fill(ours.begin() + word, ours.begin() + last, 1);
        }
    }
    std::vector<std::pair<VAddr, u32>> rewritten;
    std::size_t rewritten_bytes = 0;
    std::size_t own_bytes = 0;
    std::size_t own_places = 0;
    std::string own_where;
    std::vector<u8> current;
    for (const Segment* segment : {&text, &ro}) {
        current.resize(segment->size);
        memory.ReadBlock(*process, segment->addr, current.data(), segment->size);
        const u8* want = kept.made.data() + segment->offset;
        const auto to_write = [&](u32 i) {
            const std::size_t at = segment->offset + i;
            if (at < code_end && ours[at] != 0) {
                return current[i] != want[i];
            }
            const u8 started = started_as(at);
            return want[i] != started && current[i] == started;
        };
        bool in_own_place = false;
        u32 i = 0;
        while (i < segment->size) {
            if (!to_write(i)) {
                // What the game wrote itself, outside this boot's patch
                const std::size_t at = segment->offset + i;
                const bool own =
                    !(at < code_end && ours[at] != 0) && current[i] != started_as(at);
                if (own) {
                    own_bytes++;
                    if (!in_own_place && own_places < MAX_PLACES_TOLD) {
                        own_where += fmt::format(" {:08X}", segment->addr + i);
                    }
                    own_places += in_own_place ? 0 : 1;
                }
                in_own_place = own;
                i++;
                continue;
            }
            in_own_place = false;
            u32 end = i + 1;
            while (end < segment->size && to_write(end)) {
                end++;
            }
            memory.WriteBlock(*process, segment->addr + i, want + i, end - i);
            rewritten.emplace_back(segment->addr + i, end - i);
            rewritten_bytes += end - i;
            i = end;
        }
    }

    const std::size_t code_places = rewritten.size();

    // Of the writable data: what this boot's patches set, and what the state's boot's patches
    // set that this boot's did not, where the game still has the value it started with
    std::size_t data_bytes = 0;
    const u32 data_size = std::min(data.size, state_data_size);
    current.resize(data_size);
    memory.ReadBlock(*process, data.addr, current.data(), data_size);
    for (u32 i = 0; i < data_size; i++) {
        const std::size_t at = data.offset + i;
        const u8 cartridge = at < kept.cartridge.size() ? kept.cartridge[at] : 0;
        const u8 want = at < kept.made.size() ? kept.made[at] : 0;
        const u8 started = at < state.memory.size() ? state.memory[at] : 0;
        if ((want == cartridge && started == cartridge) || started == want ||
            current[i] != started) {
            continue;
        }
        memory.WriteBlock(*process, data.addr + i, &want, 1);
        data_bytes++;
    }

    // Where the code changed, or its memory is new, the mod's own memory starts as this boot
    // made it: what an older version of it, or another mod, left there would be read the wrong
    // way. As this boot made it, which is not empty: a patch puts its own code there where the
    // game's has no room for it, and left as mapped the game's calls into it ran through empty
    // memory to its end (Fire Emblem: Awakening with its frame-rate mod chosen after the state
    // was saved).
    if ((rewritten_bytes != 0 || mapped != 0) && data.size > kept.own_data_size) {
        const std::size_t from = data.offset + kept.own_data_size;
        std::vector<u8> own(data.size - kept.own_data_size, 0);
        if (from < kept.made.size()) {
            std::copy_n(kept.made.begin() + from, std::min(own.size(), kept.made.size() - from),
                        own.begin());
        }
        memory.WriteBlock(*process, data.addr + kept.own_data_size, own.data(), own.size());
        rewritten.emplace_back(data.addr + kept.own_data_size, static_cast<u32>(own.size()));
    }

    // Values of the game's that a mod keeps otherwise than the game, where the game sets them once
    // (at boot, or as a scene begins) and the code above is not run again for them: as the
    // state's boot left them, its mods' or the game's own (Fire Emblem: Awakening stayed at 60
    // frames a second with its 120 FPS mod after a state saved without it: the scene's VBlanks a
    // frame were the game's 2). Its mods are told by the code its boot made.
    std::size_t values_changed = 0;
    for (const auto& change : FileSys::BundledMods::StateValueChanges(state.memory)) {
        const auto address = Locate(memory, *process, change.place);
        if (!address) {
            continue;
        }
        const bool holds = std::all_of(change.when.begin(), change.when.end(), [&](const auto& c) {
            const auto at = Locate(memory, *process, c.place);
            return at && (ReadValue(memory, *process, *at, c.place.size) == c.value) == c.equal;
        });
        if (!holds) {
            continue;
        }
        const u32 value = ReadValue(memory, *process, *address, change.place.size);
        if (change.absolute) {
            // The scene's own (see FileSys::BundledMods::ValueChange)
            if (value == change.to) {
                LOG_INFO(Loader, "Save state: {}: {:08X} is {:X} already, as this scene has it",
                         change.mod, *address, value);
                continue;
            }
        } else if (std::find(change.from.begin(), change.from.end(), value) == change.from.end()) {
            LOG_INFO(Loader, "Save state: {} {}: {:08X} left at {:X}, which it does not keep",
                     change.mod, change.put_in ? "put in" : "taken out", *address, value);
            continue;
        }
        memory.WriteBlock(*process, *address, &change.to, change.place.size);
        values_changed++;
        LOG_INFO(Loader, "Save state: {} {}: {:08X} from {:X} to {:X}", change.mod,
                 change.put_in ? "put in" : "taken out", *address, value, change.to);
    }

    // The process's code set as this boot's, for states saved from here on
    const std::size_t total = std::max(kept.made.size(), state.memory.size());
    state.memory.resize(total, 0);
    std::copy(kept.made.begin(), kept.made.end(), state.memory.begin());
    if (kept.made.size() < state.memory.size()) {
        std::fill(state.memory.begin() + kept.made.size(), state.memory.end(), 0);
    }
    state.DataSegment().size = std::max(state_data_size, data.size);

    for (const auto& [address, size] : rewritten) {
        for (u32 core = 0; core < system.GetNumCores(); core++) {
            system.GetCore(core).InvalidateCacheRange(address, size);
        }
    }

    // (What the game wrote into its code itself stays as the state has it)
    const std::string own_note =
        own_bytes == 0 ? std::string{}
                       : fmt::format("; {} bytes of code in {} places outside the patch that the "
                                     "game wrote itself are left as they are (the first at{})",
                                     own_bytes, own_places, own_where);
    if (rewritten_bytes == 0 && data_bytes == 0 && mapped == 0 && values_changed == 0) {
        LOG_INFO(Loader, "Save state: the game's code is this boot's ({}){}",
                 kept.patch.empty() ? "no patch" : kept.patch, own_note);
        return;
    }
    LOG_INFO(Loader,
             "Save state: the game's code made as this boot made it ({}): {} bytes of code in {} "
             "places rewritten, {} bytes of data, {} bytes of memory mapped for the mod{}",
             kept.patch.empty() ? "no patch" : kept.patch, rewritten_bytes, code_places,
             data_bytes, mapped, own_note);
}

} // namespace Loader::BootCode
