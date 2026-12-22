// Copyright 2020-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <array>
#include <chrono>
#include <limits>
#include <sstream>
#include <string_view>
#include <cryptopp/hex.h>
#include <fmt/ranges.h>
#include "common/archives.h"
#include "common/file_util.h"
#include "common/logging/log.h"
#include "common/scm_rev.h"
#include "common/swap.h"
#include "common/zstd_compression.h"
#include "core/core.h"
#include "core/loader/loader.h"
#include "core/movie.h"
#include "core/savestate.h"
#include "network/network.h"

namespace Core {

#pragma pack(push, 1)
struct CSTHeader {
    std::array<u8, 4> filetype{};    /// Unique Identifier to check the file type (always "CST"0x1B)
    u64_le program_id{};             /// ID of the ROM being executed. Also called title_id
    std::array<u8, 20> revision{};   /// Git hash of the revision this savestate was created with
    u64_le time{};                   /// The time when this save state was created
    std::array<u8, 20> build_name{}; /// The build name (Canary/Nightly) with the version number
    u32_le zero{};                   /// Should be zero, just in case.
    std::array<u8, 20> build_version{}; /// Latest build version, used as compatibility.
    u32_le zero_2{};                    /// Should be zero, just in case.

    std::array<u8, 168> reserved{}; /// Make heading 256 bytes so it has consistent size
};
static_assert(sizeof(CSTHeader) == 256, "CSTHeader should be 256 bytes");
#pragma pack(pop)

constexpr std::array<u8, 4> header_magic_bytes{{'C', 'S', 'T', 0x1B}};

static std::string GetSaveStatePath(u64 program_id, u64 movie_id, u32 slot) {
    if (movie_id) {
        return fmt::format("{}{:016X}.movie{:016X}.{:02d}.cst",
                           FileUtil::GetUserPath(FileUtil::UserPath::StatesDir), program_id,
                           movie_id, slot);
    } else {
        return fmt::format("{}{:016X}.{:02d}.cst",
                           FileUtil::GetUserPath(FileUtil::UserPath::StatesDir), program_id, slot);
    }
}

static bool ValidateSaveState(const CSTHeader& header, SaveStateInfo& info, u64 program_id,
                              u64 movie_id) {
    const auto path = GetSaveStatePath(program_id, movie_id, info.slot);
    if (header.filetype != header_magic_bytes) {
        LOG_WARNING(Core, "Invalid save state file {}", path);
        return false;
    }
    info.time = header.time;

    if (header.program_id != program_id) {
        LOG_WARNING(Core, "Save state file isn't for the current game {}", path);
        return false;
    }
    const std::string revision = fmt::format("{:02x}", fmt::join(header.revision, ""));
    const std::string build_name =
        header.zero == 0 ? reinterpret_cast<const char*>(header.build_name.data()) : "";
    const std::string build_version =
        header.zero_2 == 0 ? reinterpret_cast<const char*>(header.build_version.data()) : "";

    if (revision == Common::g_scm_rev) {
        info.status = SaveStateInfo::ValidationStatus::OK;
    } else {
        info.build_name = build_name;
        info.build_version = build_version;

        const std::string_view current_build_version{Common::g_build_version};
        // Pre-fix System::SaveState() left header.build_version zeroed (empty), so treat an empty
        // build_version as compatible with untagged dev builds ("0").
        const bool build_matches = current_build_version == info.build_version ||
                                   (info.build_version.empty() && current_build_version == "0");
        info.status = build_matches ? SaveStateInfo::ValidationStatus::RevisionMismatch
                                    : SaveStateInfo::ValidationStatus::BuildMismatch;
    }
    return true;
}

std::vector<SaveStateInfo> ListSaveStates(u64 program_id, u64 movie_id) {
    std::vector<SaveStateInfo> result;
    result.reserve(SaveStateSlotCount);
    for (u32 slot = 0; slot <= SaveStateSlotCount; ++slot) {
        const auto path = GetSaveStatePath(program_id, movie_id, slot);
        if (!FileUtil::Exists(path)) {
            continue;
        }

        SaveStateInfo info;
        info.slot = slot;

        FileUtil::IOFile file(path, "rb");
        if (!file) {
            LOG_ERROR(Core, "Could not open file {}", path);
            continue;
        }
        CSTHeader header;
        if (file.GetSize() < sizeof(header)) {
            LOG_ERROR(Core, "File too small {}", path);
            continue;
        }
        if (file.ReadBytes(&header, sizeof(header)) != sizeof(header)) {
            LOG_ERROR(Core, "Could not read from file {}", path);
            continue;
        }
        if (!ValidateSaveState(header, info, program_id, movie_id)) {
            continue;
        }

        result.emplace_back(std::move(info));
    }
    return result;
}

SaveStateInfo GetSaveStateInfo(u64 program_id, u64 movie_id, u32 slot) {
    SaveStateInfo info{};
    info.slot = std::numeric_limits<u32>::max();

    const auto path = GetSaveStatePath(program_id, movie_id, slot);
    if (!FileUtil::Exists(path)) {
        return info;
    }

    FileUtil::IOFile file(path, "rb");
    if (!file) {
        LOG_ERROR(Core, "Could not open file {}", path);
        return info;
    }
    CSTHeader header;
    if (file.GetSize() < sizeof(header)) {
        LOG_ERROR(Core, "File too small {}", path);
        return info;
    }
    if (file.ReadBytes(&header, sizeof(header)) != sizeof(header)) {
        LOG_ERROR(Core, "Could not read from file {}", path);
        return info;
    }
    if (ValidateSaveState(header, info, program_id, movie_id)) {
        info.slot = slot;
    }
    return info;
}

void System::SaveState(u32 slot) const {
    if (app_loader) {
        if (!app_loader->SupportsSaveStates()) {
            throw std::runtime_error("Savestates are not supported by the current application "
                                     "loader (Artic Base).");
        }
    }

    const u64 movie_id = movie.GetCurrentMovieID();
    const auto path = GetSaveStatePath(title_id, movie_id, slot);
    if (!FileUtil::CreateFullPath(path)) {
        throw std::runtime_error("Could not create path " + path);
    }

    const bool use_atomic_tmp = FileUtil::CanAtomicRename();
    const std::string write_path = use_atomic_tmp ? (path + ".azahar_tmp") : path;

    FileUtil::IOFile file(write_path, "wb");
    if (!file.IsOpen()) {
        throw std::runtime_error("Could not open file " + write_path);
    }

    // Serialize and compress straight to the file: the full uncompressed state is never held in
    // memory. Holding it (plus the compressed copy) spiked transient memory use by several
    // hundred MB per save, enough for low-memory killers to take the app down on devices with
    // little RAM. The load path already streams the same way.
    try {
        CSTHeader header{};
        header.filetype = header_magic_bytes;
        header.program_id = title_id;
        std::string rev_bytes;
        CryptoPP::StringSource ss(Common::g_scm_rev, true,
                                  new CryptoPP::HexDecoder(new CryptoPP::StringSink(rev_bytes)));
        std::memcpy(header.revision.data(), rev_bytes.data(), sizeof(header.revision));
        header.time = std::chrono::duration_cast<std::chrono::seconds>(
                          std::chrono::system_clock::now().time_since_epoch())
                          .count();
        const std::string build_fullname = Common::g_build_fullname;
        std::memset(header.build_name.data(), 0, sizeof(header.build_name));
        std::memcpy(header.build_name.data(), build_fullname.c_str(),
                    std::min(build_fullname.length(), sizeof(header.build_name) - 1));

        const std::string build_version = Common::g_build_version;
        std::memset(header.build_version.data(), 0, sizeof(header.build_version));
        std::memcpy(header.build_version.data(), build_version.c_str(),
                    std::min(build_version.length(), sizeof(header.build_version) - 1));

        if (file.WriteBytes(&header, sizeof(header)) != sizeof(header)) {
            throw std::runtime_error("Could not write to file " + path);
        }

        Common::Compression::ZstdOStreamBuf zstd_buf{
            [&file](const u8* src, std::size_t len) -> std::size_t {
                const std::size_t written = file.WriteBytes(src, len);
                if (!file.IsGood()) {
                    return std::numeric_limits<std::size_t>::max();
                }
                return written;
            }};
        std::ostream sstream{&zstd_buf};
        sstream.exceptions(std::ios_base::badbit);

        oarchive oa{sstream};
        oa&* this;

        if (!zstd_buf.Complete() || !(file.IsGood() && file.Sync() && file.Close())) {
            throw std::runtime_error("Could not write to file " + path);
        }
    } catch (...) {
        file.Close();
        if (use_atomic_tmp) {
            FileUtil::Delete(write_path);
        }
        throw;
    }

    if (use_atomic_tmp) {
        if (!FileUtil::Rename(write_path, path)) {
            FileUtil::Delete(write_path);
            throw std::runtime_error("Could not atomically commit save state " + path);
        }
        FileUtil::SyncDirectory(std::string(FileUtil::GetParentPath(path)));
    }
}

void System::LoadState(u32 slot) {
    if (app_loader) {
        if (!app_loader->SupportsSaveStates()) {
            throw std::runtime_error("Savestates are not supported by the current application "
                                     "loader (Artic Base)");
        }
    }
    auto room_member = Network::GetRoomMember().lock();
    if (room_member && room_member->IsConnected()) {
        throw std::runtime_error("Unable to load while connected to multiplayer");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const u64 movie_id = movie.GetCurrentMovieID();
    const auto path = GetSaveStatePath(title_id, movie_id, slot);

    FileUtil::IOFile file(path, "rb");
    if (!file) {
        throw std::runtime_error("Could not open file at " + path);
    }

    // load header
    CSTHeader header;
    if (file.ReadBytes(&header, sizeof(header)) != sizeof(header)) {
        throw std::runtime_error("Could not read from file at " + path);
    }

    // validate header
    SaveStateInfo info;
    info.slot = slot;
    if (!ValidateSaveState(header, info, title_id, movie_id) ||
        info.status == SaveStateInfo::ValidationStatus::BuildMismatch) {
        throw std::runtime_error("Invalid savestate");
    }

    // Verify compressed payload starts with a valid ZSTD frame magic before tearing down System.
    constexpr std::array<u8, 4> zstd_magic{0x28, 0xB5, 0x2F, 0xFD};
    std::array<u8, 4> payload_magic{};
    if (file.ReadBytes(payload_magic.data(), payload_magic.size()) != payload_magic.size() ||
        payload_magic != zstd_magic || !file.Seek(static_cast<s64>(sizeof(header)), SEEK_SET)) {
        throw std::runtime_error("Corrupted or truncated savestate payload");
    }

    const auto t_header = std::chrono::steady_clock::now();
    Common::Compression::ZstdIStreamBuf zstd_buf{
        [&file](u8* dst, std::size_t len) -> std::size_t {
            const std::size_t n = file.ReadBytes(dst, len);
            if (!file.IsGood()) {
                return std::numeric_limits<std::size_t>::max();
            }
            return n;
        }};
    std::istream sstream{&zstd_buf};
    sstream.exceptions(std::ios_base::badbit);

    // Deserialize directly from streaming ZSTD decompression (zero full-state RAM copies)
    iarchive ia{sstream};
    ia&* this;
    // Drain end-of-frame trailer so ZSTD always verifies the content checksum and frame completion.
    zstd_buf.sgetc();

    const auto t_done = std::chrono::steady_clock::now();
    const auto total_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_done - t0).count();
    const auto header_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_header - t0).count();
    const auto deser_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_done - t_header).count();
    LOG_INFO(Core, "LoadState slot {} finished in {} ms (header {} ms, stream+restore {} ms)", slot,
             total_ms, header_ms, deser_ms);
}

std::vector<u8> System::SaveStateBuffer() const {
    std::ostringstream sstream{std::ios_base::binary};
    // Serialize
    oarchive oa{sstream};
    oa&* this;

    const std::string& str{sstream.str()};
    const auto data = std::span<const u8>{reinterpret_cast<const u8*>(str.data()), str.size()};
    auto buffer = Common::Compression::CompressDataZSTDDefault(data);
    if (buffer.empty()) {
        throw std::runtime_error("Could not compress save state");
    }

    CSTHeader header{};
    header.filetype = header_magic_bytes;
    header.program_id = title_id;
    std::string rev_bytes;
    CryptoPP::StringSource ss(Common::g_scm_rev, true,
                              new CryptoPP::HexDecoder(new CryptoPP::StringSink(rev_bytes)));
    std::memcpy(header.revision.data(), rev_bytes.data(), sizeof(header.revision));
    header.time = std::chrono::duration_cast<std::chrono::seconds>(
                      std::chrono::system_clock::now().time_since_epoch())
                      .count();
    const std::string build_fullname = Common::g_build_fullname;
    std::memset(header.build_name.data(), 0, sizeof(header.build_name));
    std::memcpy(header.build_name.data(), build_fullname.c_str(),
                std::min(build_fullname.length(), sizeof(header.build_name) - 1));

    const std::string build_version = Common::g_build_version;
    std::memset(header.build_version.data(), 0, sizeof(header.build_version));
    std::memcpy(header.build_version.data(), build_version.c_str(),
                std::min(build_version.length(), sizeof(header.build_version) - 1));

    std::vector<u8> result((u8*)&header, (u8*)&header + sizeof(header));
    std::copy(buffer.begin(), buffer.end(), std::back_inserter(result));

    return result;
}

bool System::LoadStateBuffer(std::vector<u8> buffer) {
    CSTHeader header;

    if (buffer.size() < sizeof(header)) {
        LOG_ERROR(Core, "Save state too small");
        return false;
    }

    header = *((CSTHeader*)buffer.data());

    if (header.filetype != header_magic_bytes) {
        LOG_ERROR(Core, "Invalid save state");
        return false;
    }

    if (header.program_id != title_id) {
        LOG_ERROR(Core, "Save state isn't for the current game");
        return false;
    }
    std::string revision = fmt::format("{:02x}", fmt::join(header.revision, ""));
    if (revision != Common::g_scm_rev) {
        LOG_ERROR(Core,
                  "Save state file created from a different revision (core: {}, savestate: {})",
                  Common::g_scm_rev, revision);
        return false;
    }

    const std::span<const u8> compressed{buffer.data() + sizeof(CSTHeader),
                                         buffer.size() - sizeof(CSTHeader)};
    constexpr std::array<u8, 4> zstd_magic{0x28, 0xB5, 0x2F, 0xFD};
    if (compressed.size() < zstd_magic.size() ||
        !std::equal(zstd_magic.begin(), zstd_magic.end(), compressed.begin())) {
        LOG_ERROR(Core, "Corrupted or truncated save state payload");
        return false;
    }
    Common::Compression::ZstdIStreamBuf zstd_buf{compressed};
    std::istream sstream{&zstd_buf};
    sstream.exceptions(std::ios_base::badbit);

    // Deserialize
    iarchive ia{sstream};
    ia&* this;
    // Drain end-of-frame trailer so ZSTD always verifies the content checksum and frame completion.
    zstd_buf.sgetc();

    return true;
}

} // namespace Core
