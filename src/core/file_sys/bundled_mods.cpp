// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#include <algorithm>
#include <array>
#include <atomic>
#include <map>
#include <utility>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <cryptopp/sha.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include "common/logging/log.h"
#include "common/settings.h"
#include "core/file_sys/bundled_mods.h"
#include "core/file_sys/ncch_container.h"
#include "core/loader/boot_code.h"

namespace FileSys::BundledMods {

namespace {

std::mutex mutex;
std::string root;
std::string notice;
std::atomic<u32> refresh_multiplier{1};

/// Where in the extended header the .bss size is (left out of the header's check: the mod
/// raises it itself)
constexpr std::size_t BSS_SIZE_OFFSET = 0x3C;

/// A whole file of the app's own storage: read directly, not through FileUtil, which on Android
/// takes every path for one in the user's folder
bool ReadWholeFile(const std::string& path, std::string& out) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return false;
    }
    std::ostringstream contents;
    contents << file.rdbuf();
    out = contents.str();
    return true;
}

std::string Trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

/// The key = value lines of a mod.ini (comments after ';' or '#')
std::vector<std::pair<std::string, std::string>> ReadIni(const std::string& text) {
    std::vector<std::pair<std::string, std::string>> values;
    std::istringstream lines{text};
    std::string line;
    while (std::getline(lines, line)) {
        line = line.substr(0, line.find_first_of(";#"));
        const auto equals = line.find('=');
        if (equals == std::string::npos) {
            continue;
        }
        values.emplace_back(Trim(line.substr(0, equals)), Trim(line.substr(equals + 1)));
    }
    return values;
}

std::string Sha256Hex(const u8* data, std::size_t size) {
    std::array<u8, CryptoPP::SHA256::DIGESTSIZE> digest;
    CryptoPP::SHA256().CalculateDigest(digest.data(), data, size);
    std::string hex;
    hex.reserve(digest.size() * 2);
    for (const u8 b : digest) {
        hex += fmt::format("{:02x}", b);
    }
    return hex;
}

std::string ExheaderHash(const ExHeader_Header& exheader) {
    std::array<u8, sizeof(ExHeader_Header)> bytes;
    std::memcpy(bytes.data(), &exheader, bytes.size());
    std::memset(bytes.data() + BSS_SIZE_OFFSET, 0, sizeof(u32));
    return Sha256Hex(bytes.data(), bytes.size());
}

std::string CodeHash(std::span<const u8> code) {
    if (code.empty()) {
        return {};
    }
    return Sha256Hex(code.data(), code.size());
}

/// An IPS patch's records, without "PATCH" before them and "EOF" after (as
/// Loader::BootCode::IpsStretches reads them)
std::string IpsRecords(const std::string& ips) {
    if (ips.size() < 8 || ips.compare(0, 5, "PATCH") != 0) {
        return {};
    }
    std::size_t cursor = 5;
    while (cursor + 5 <= ips.size() && ips.compare(cursor, 3, "EOF") != 0) {
        const std::size_t length = static_cast<u8>(ips[cursor + 3]) << 8 |
                                   static_cast<u8>(ips[cursor + 4]);
        cursor += length == 0 ? 8 : 5 + length;
    }
    return ips.substr(5, std::min(cursor, ips.size()) - 5);
}

/// Whether two lists of stretches (offset, length) share a byte
bool Overlap(const std::vector<Loader::BootCode::Stretch>& a,
             const std::vector<Loader::BootCode::Stretch>& b) {
    for (const auto& [a_at, a_size] : a) {
        for (const auto& [b_at, b_size] : b) {
            if (a_at < b_at + b_size && b_at < a_at + a_size) {
                return true;
            }
        }
    }
    return false;
}

/// An IPS patch's effective final bytes as non-overlapping (offset, bytes) runs (matching
/// FileSys::Patch::ApplyIpsPatch, where later records overwrite earlier ones at the same offset)
std::vector<std::pair<u32, std::string>> IpsBytes(const std::string& ips) {
    std::vector<std::pair<u32, std::string>> records;
    if (ips.size() < 8 || ips.compare(0, 5, "PATCH") != 0) {
        return records;
    }
    const auto byte = [&ips](std::size_t at) { return static_cast<u32>(static_cast<u8>(ips[at])); };
    std::map<u32, char> flattened;
    std::size_t cursor = 5;
    while (cursor + 5 <= ips.size() && ips.compare(cursor, 3, "EOF") != 0) {
        const u32 offset = byte(cursor) << 16 | byte(cursor + 1) << 8 | byte(cursor + 2);
        const std::size_t length = byte(cursor + 3) << 8 | byte(cursor + 4);
        if (length == 0) {
            // (One value so many times)
            if (cursor + 8 > ips.size()) {
                break;
            }
            const std::size_t count = byte(cursor + 5) << 8 | byte(cursor + 6);
            const char fill = ips[cursor + 7];
            for (std::size_t k = 0; k < count; k++) {
                flattened[offset + static_cast<u32>(k)] = fill;
            }
            cursor += 8;
        } else {
            if (cursor + 5 + length > ips.size()) {
                break;
            }
            for (std::size_t k = 0; k < length; k++) {
                flattened[offset + static_cast<u32>(k)] = ips[cursor + 5 + k];
            }
            cursor += 5 + length;
        }
    }
    for (const auto& [offset, ch] : flattened) {
        if (!records.empty() &&
            records.back().first + static_cast<u32>(records.back().second.size()) == offset) {
            records.back().second.push_back(ch);
        } else {
            records.emplace_back(offset, std::string(1, ch));
        }
    }
    return records;
}

/// One of the mods made for the game being run (its version), for save states
struct Known {
    std::string id;
    std::string name;
    /// What its patch writes, by offset into the code as mapped
    std::vector<std::pair<u32, std::string>> bytes;
    /// The values it keeps otherwise than the game (mod.ini "state")
    struct Value {
        Place place;
        std::vector<Condition> when;
        u32 mod_value = 0;
        u32 game_value = 0;
    };
    std::vector<Value> values;
    /// Whether this mod is a 16:9 top-screen companion add-on (mod.ini "wide = 1")
    bool wide = false;
    /// Whether this boot uses it
    bool in_use = false;
};
std::vector<Known> known;

/// "WHERE SIZE" of a mod.ini state line: an address, or [ADDRESS]+OFFSET, in hex; 1, 2 or 4 bytes
std::optional<Place> ParsePlace(const std::string& where, const std::string& size) {
    Place place;
    try {
        if (!where.empty() && where.front() == '[') {
            const auto close = where.find(']');
            if (close == std::string::npos) {
                return std::nullopt;
            }
            place.address = static_cast<u32>(std::stoul(where.substr(1, close - 1), nullptr, 16));
            place.through_pointer = true;
            const auto plus = where.find('+', close);
            place.offset = plus == std::string::npos
                               ? 0
                               : static_cast<u32>(std::stoul(where.substr(plus + 1), nullptr, 16));
        } else {
            place.address = static_cast<u32>(std::stoul(where, nullptr, 16));
        }
        place.size = static_cast<u32>(std::stoul(size, nullptr, 10));
    } catch (const std::exception&) {
        return std::nullopt;
    }
    if (place.size != 1 && place.size != 2 && place.size != 4) {
        return std::nullopt;
    }
    return place;
}

/// A mod.ini state line:
/// "WHERE SIZE MOD_VALUE GAME_VALUE [when WHERE SIZE VALUE [and WHERE SIZE VALUE]...]"
std::optional<Known::Value> ParseValue(const std::string& line) {
    std::istringstream in{line};
    std::vector<std::string> words;
    for (std::string word; in >> word;) {
        words.push_back(word);
    }
    // Four words, then a condition of four ("when"/"and", WHERE, SIZE, VALUE) at a time
    if (words.size() < 4 || (words.size() - 4) % 4 != 0) {
        return std::nullopt;
    }
    Known::Value value;
    const auto place = ParsePlace(words[0], words[1]);
    if (!place) {
        return std::nullopt;
    }
    value.place = *place;
    try {
        value.mod_value = static_cast<u32>(std::stoul(words[2], nullptr, 16));
        value.game_value = static_cast<u32>(std::stoul(words[3], nullptr, 16));
        for (std::size_t i = 4; i < words.size(); i += 4) {
            if (words[i] != (i == 4 ? "when" : "and")) {
                return std::nullopt;
            }
            Condition condition;
            const auto where = ParsePlace(words[i + 1], words[i + 2]);
            if (!where) {
                return std::nullopt;
            }
            condition.place = *where;
            std::string number = words[i + 3];
            if (!number.empty() && number.front() == '!') {
                condition.equal = false;
                number.erase(0, 1);
            }
            condition.value = static_cast<u32>(std::stoul(number, nullptr, 16));
            value.when.push_back(condition);
        }
    } catch (const std::exception&) {
        return std::nullopt;
    }
    return value;
}

/// Matches a mod.ini against the booted game's extended header hash and decompressed .code hash.
/// Supports `exheader` + `variant = <exheader> <ips_file> [bss]` (checked first so override
/// exheaders like Project Restoration take precedence) and distribution-independent `code_hash` +
/// `code_variant = <code_hash> <ips_file> [bss]` (matching cartridge, eShop, CIA, and decrypted
/// dumps with identical executable code).
struct MatchedVariant {
    bool matched = false;
    std::string ips_file{"code.ips"};
    u32 bss = 0;
    std::string primary_expected;
};

MatchedVariant MatchVariant(const std::vector<std::pair<std::string, std::string>>& entries,
                            const std::string& actual_header, const std::string& actual_code) {
    MatchedVariant result;
    u32 default_bss = 0;
    std::string primary_code_expected;
    for (const auto& [key, value] : entries) {
        if (key == "exheader") {
            result.primary_expected = value;
        } else if (key == "code_hash") {
            primary_code_expected = value;
        } else if (key == "bss") {
            default_bss = static_cast<u32>(std::stoul(value, nullptr, 0));
        }
    }
    if (!result.primary_expected.empty() && actual_header == result.primary_expected) {
        result.matched = true;
        result.bss = default_bss;
        return result;
    }
    const auto match_variant_lines = [&](const char* variant_key, const std::string& actual) {
        for (const auto& [key, value] : entries) {
            if (key != variant_key) {
                continue;
            }
            std::istringstream in{value};
            std::string hash, ips_name, bss_str;
            if (!(in >> hash >> ips_name)) {
                continue;
            }
            if (hash != actual) {
                continue;
            }
            result.matched = true;
            result.ips_file = (ips_name == "-") ? std::string{} : ips_name;
            result.bss = (in >> bss_str) ? static_cast<u32>(std::stoul(bss_str, nullptr, 0))
                                         : default_bss;
            return true;
        }
        return false;
    };
    if (match_variant_lines("variant", actual_header)) {
        return result;
    }
    if (!actual_code.empty()) {
        if (!primary_code_expected.empty() && actual_code == primary_code_expected) {
            result.matched = true;
            result.bss = default_bss;
            return result;
        }
        if (match_variant_lines("code_variant", actual_code)) {
            return result;
        }
    }
    return result;
}

/// The mods made for this version of the game (its extended header's or code's hash), whether
/// chosen or not: a save state may come from a boot that used any of them
void Survey(u64 title_id, const std::string& header, const std::string& code_hash) {
    known.clear();
    std::error_code ec;
    const std::filesystem::path dir{fmt::format("{}{:016X}", root, title_id)};
    for (const auto& entry : std::filesystem::directory_iterator{dir, ec}) {
        if (!entry.is_directory(ec)) {
            continue;
        }
        const std::string folder = entry.path().string() + "/";
        std::string ini_text;
        if (!ReadWholeFile(folder + "mod.ini", ini_text)) {
            continue;
        }
        const auto entries = ReadIni(ini_text);
        const auto match = MatchVariant(entries, header, code_hash);
        if (!match.matched) {
            continue;
        }
        Known mod;
        mod.id = entry.path().filename().string();
        mod.name = mod.id;
        for (const auto& [key, value] : entries) {
            if (key == "name") {
                mod.name = value;
            } else if (key == "wide") {
                mod.wide = value != "0";
            } else if (key == "state") {
                if (const auto parsed = ParseValue(value)) {
                    mod.values.push_back(*parsed);
                } else {
                    LOG_WARNING(Loader, "Built-in mod {} for {:016X}: state line not understood: {}",
                                mod.id, title_id, value);
                }
            }
        }
        if (!match.ips_file.empty()) {
            std::string ips;
            ReadWholeFile(folder + match.ips_file, ips);
            mod.bytes = IpsBytes(ips);
        }
        known.push_back(std::move(mod));
    }
}

} // namespace

void SetRoot(std::string new_root) {
    std::scoped_lock lock{mutex};
    root = std::move(new_root);
    if (!root.empty() && root.back() != '/') {
        root += '/';
    }
}

Use Begin(u64 program_id, const ExHeader_Header& exheader, std::span<const u8> code) {
    std::scoped_lock lock{mutex};
    refresh_multiplier = 1;
    known.clear();
    if (root.empty()) {
        return {};
    }
    // (Updates are the game's title with 0xE in the high word: their header is another, so the
    // check below leaves the mod out for them)
    constexpr u64 UPDATE_MASK = 0x0000000e'00000000;
    const u64 title_id = (program_id & 0x000000ff'00000000) == UPDATE_MASK
                             ? program_id & ~UPDATE_MASK
                             : program_id;
    const std::string actual = ExheaderHash(exheader);
    const std::string actual_code = CodeHash(code);
    // (With none chosen too: a save state from a boot with one has its values put back)
    Survey(title_id, actual, actual_code);
    const bool wide_active = Settings::values.wide_top_screen.GetValue();
    std::vector<std::string> requested;
    std::istringstream ids{Settings::values.fps_mod.GetValue()};
    for (std::string id; std::getline(ids, id, '+');) {
        if (!id.empty() && std::ranges::find(requested, id) == requested.end()) {
            requested.push_back(std::move(id));
        }
    }
    if (wide_active) {
        // When 16:9 top screen is active (global or per-game), always include any matching 16:9
        // companion add-on for this game.
        for (const Known& mod : known) {
            if (mod.wide && std::ranges::find(requested, mod.id) == requested.end()) {
                requested.push_back(mod.id);
            }
        }
    }
    if (requested.empty()) {
        return {};
    }

    // Each mod the setting names ("fps60+freecam") plus any auto-included 16:9 add-on, in order:
    // what the ones taken so far write, their records, the names of those taken, and why others
    // were left out
    Use use;
    u32 refresh = 1;
    std::vector<Loader::BootCode::Stretch> written;
    std::string records;
    std::vector<std::string> names;
    std::vector<std::string> left_out;
    for (const std::string& id : requested) {
        const std::string dir = fmt::format("{}{:016X}/{}/", root, title_id, id);
        std::string ini_text;
        if (!ReadWholeFile(dir + "mod.ini", ini_text)) {
            LOG_WARNING(Loader, "Built-in mod {} chosen for {:016X} is not there", id, title_id);
            continue;
        }
        const auto entries = ReadIni(ini_text);
        std::string name = id;
        u32 mod_refresh = 1;
        bool mod_wide = false;
        for (const auto& [key, value] : entries) {
            if (key == "name") {
                name = value;
            } else if (key == "refresh") {
                mod_refresh =
                    std::clamp<u32>(static_cast<u32>(std::stoul(value, nullptr, 0)), 1, 2);
            } else if (key == "wide") {
                mod_wide = value != "0";
            }
        }
        if (mod_wide && !wide_active) {
            LOG_INFO(Loader, "Built-in mod {} ({}) skipped: 16:9 top screen is off", id, name);
            continue;
        }
        const auto match = MatchVariant(entries, actual, actual_code);
        if (!match.matched) {
            LOG_WARNING(Loader,
                        "Built-in mod {} ({}) left out: made for another version of {:016X} "
                        "(header {}, code {}, the mod's {})",
                        id, name, title_id, actual, actual_code, match.primary_expected);
            left_out.push_back(fmt::format("{} was not used: it is for another version of this "
                                           "game (region, revision or update data).",
                                           name));
            continue;
        }
        const u32 bss = match.bss;
        std::string ips;
        if (!match.ips_file.empty()) {
            ReadWholeFile(dir + match.ips_file, ips);
        }
        const auto stretches =
            Loader::BootCode::IpsStretches(std::vector<u8>(ips.begin(), ips.end()));
        if (Overlap(written, stretches)) {
            // (Two patches that write the same code: the second would undo some of the first)
            LOG_WARNING(Loader, "Built-in mod {} ({}) left out: it patches code that {} patches",
                        id, name, fmt::join(names, " + "));
            left_out.push_back(fmt::format("{} was not used: it changes the same code as {}.",
                                           name, fmt::join(names, " + ")));
            continue;
        }
        written.insert(written.end(), stretches.begin(), stretches.end());
        records += IpsRecords(ips);
        names.push_back(name);
        for (Known& mod : known) {
            mod.in_use = mod.in_use || mod.id == id;
        }
        use.bss_size = std::max(use.bss_size, bss);
        refresh = std::max(refresh, mod_refresh);
        LOG_INFO(Loader, "Built-in mod {} ({}) for {:016X}: code patch {} bytes, .bss 0x{:X}", id,
                 name, title_id, ips.size(), bss);
    }
    if (!left_out.empty()) {
        notice = fmt::format("{}", fmt::join(left_out, " "));
    }
    if (names.empty()) {
        return {};
    }
    use.active = true;
    use.name = fmt::format("{}", fmt::join(names, " + "));
    if (!records.empty()) {
        const std::string ips = "PATCH" + records + "EOF";
        use.ips.assign(ips.begin(), ips.end());
    }
    refresh_multiplier = refresh;
    LOG_INFO(Loader, "Built-in mods for {:016X}: {} (code patch {} bytes, .bss 0x{:X}, {} Hz)",
             title_id, use.name, use.ips.size(), use.bss_size, 60 * refresh);
    return use;
}

u32 RefreshMultiplier() {
    return refresh_multiplier.load(std::memory_order_relaxed);
}

void Cancel() {
    std::scoped_lock lock{mutex};
    refresh_multiplier.store(1, std::memory_order_relaxed);
    for (Known& mod : known) {
        mod.in_use = false;
    }
}

std::string TakeNotice() {
    std::scoped_lock lock{mutex};
    return std::exchange(notice, {});
}

void AddNotice(std::string text) {
    std::scoped_lock lock{mutex};
    notice = std::move(text);
}

std::vector<ValueChange> StateValueChanges(const std::vector<u8>& state_code) {
    std::scoped_lock lock{mutex};
    // The mods the state's boot used: every byte their patch writes is in the code it made (a mod
    // that writes no code is not told, and keeps no value)
    std::vector<bool> in_state(known.size());
    for (std::size_t i = 0; i < known.size(); i++) {
        const auto& bytes = known[i].bytes;
        in_state[i] = !bytes.empty() && std::all_of(bytes.begin(), bytes.end(), [&](const auto& r) {
            return r.first + r.second.size() <= state_code.size() &&
                   std::memcmp(state_code.data() + r.first, r.second.data(), r.second.size()) == 0;
        });
    }
    const auto kept_by = [&](const Place& place, bool by_this_boot, bool by_the_state) {
        std::vector<u32> values;
        for (std::size_t i = 0; i < known.size(); i++) {
            if ((by_this_boot && known[i].in_use) || (by_the_state && in_state[i])) {
                for (const auto& value : known[i].values) {
                    if (value.place == place) {
                        values.push_back(value.mod_value);
                    }
                }
            }
        }
        return values;
    };
    std::vector<ValueChange> changes;
    // Rules with conditions (see ValueChange): the scene's own, whichever boot saved the state. Those
    // of the mods this boot uses, where one of them has rules for the place; else the game's values
    // of any known mod's rules for it (the same rules, once each).
    const auto absolute_from_use = [&](const Place& place) {
        return std::any_of(known.begin(), known.end(), [&](const Known& mod) {
            return mod.in_use && std::any_of(mod.values.begin(), mod.values.end(), [&](const auto& v) {
                       return !v.when.empty() && v.place == place;
                   });
        });
    };
    for (const Known& mod : known) {
        for (const auto& value : mod.values) {
            if (value.when.empty()) {
                continue;
            }
            const bool by_use = absolute_from_use(value.place);
            if (by_use && !mod.in_use) {
                continue;
            }
            ValueChange change{.place = value.place,
                               .when = value.when,
                               .to = by_use ? value.mod_value : value.game_value,
                               .absolute = true,
                               .mod = by_use ? mod.name : std::string{"no mod"},
                               .put_in = by_use};
            const bool seen = std::any_of(changes.begin(), changes.end(), [&](const ValueChange& c) {
                return c.place == change.place && c.when == change.when && c.to == change.to;
            });
            if (!seen) {
                changes.push_back(std::move(change));
            }
        }
    }
    for (std::size_t i = 0; i < known.size(); i++) {
        const Known& mod = known[i];
        if (in_state[i] == mod.in_use) {
            continue;
        }
        for (const auto& value : mod.values) {
            if (!value.when.empty()) {
                continue;
            }
            ValueChange change{.place = value.place,
                               .mod = mod.name,
                               .put_in = mod.in_use};
            if (mod.in_use) {
                // The game's value, or another mod's the state's boot kept there, becomes this one's
                change.from = kept_by(value.place, false, true);
                change.from.push_back(value.game_value);
                change.to = value.mod_value;
            } else {
                // Back to the game's, unless a mod of this boot keeps it (it sets its own)
                if (!kept_by(value.place, true, false).empty()) {
                    continue;
                }
                change.from = {value.mod_value};
                change.to = value.game_value;
            }
            changes.push_back(std::move(change));
        }
    }
    return changes;
}

} // namespace FileSys::BundledMods
