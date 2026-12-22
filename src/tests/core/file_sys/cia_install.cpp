// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "common/alignment.h"
#include "common/file_util.h"
#include "common/swap.h"
#include "core/file_sys/cia_container.h"
#include "core/file_sys/ncch_container.h"
#include "core/file_sys/signature.h"
#include "core/file_sys/ticket.h"
#include "core/file_sys/title_metadata.h"
#include "core/hle/service/am/am.h"

namespace Service::AM {

namespace {

struct ContentSpec {
    u16 index = 0;
    bool present = true;
    bool tmd_encrypted = false;
    bool ncch_no_crypto = true;
};

std::string NativeTestPath(const std::filesystem::path& p) {
#ifdef ANDROID
    return "!" + p.string();
#else
    return p.string();
#endif
}

std::vector<u8> BuildSyntheticCia(u64 title_id, const std::vector<ContentSpec>& contents) {
    // 1. Minimal Ticket (Rsa2048Sha256)
    constexpr u32 SIG_BODY_START = 0x140;
    constexpr u32 CONTENT_INDEX_SIZE = 0x28;
    std::vector<u8> tik(SIG_BODY_START + sizeof(FileSys::Ticket::Body) + CONTENT_INDEX_SIZE, 0);
    const u32_be sig_type = FileSys::SignatureType::Rsa2048Sha256;
    std::memcpy(tik.data(), &sig_type, sizeof(sig_type));
    FileSys::Ticket::Body tik_body{};
    tik_body.title_id = title_id;
    std::memcpy(tik.data() + SIG_BODY_START, &tik_body, sizeof(tik_body));
    const u32_be ci_size = CONTENT_INDEX_SIZE;
    std::memcpy(tik.data() + SIG_BODY_START + sizeof(tik_body) + sizeof(u32), &ci_size,
                sizeof(ci_size));

    // 2. Minimal TMD (Rsa2048Sha256)
    const std::size_t tmd_size = SIG_BODY_START + sizeof(FileSys::TitleMetadata::Body) +
                                 contents.size() * sizeof(FileSys::TitleMetadata::ContentChunk);
    std::vector<u8> tmd(tmd_size, 0);
    std::memcpy(tmd.data(), &sig_type, sizeof(sig_type));
    FileSys::TitleMetadata::Body tmd_body{};
    tmd_body.title_id = title_id;
    tmd_body.content_count = static_cast<u16>(contents.size());
    std::memcpy(tmd.data() + SIG_BODY_START, &tmd_body, sizeof(tmd_body));

    // 3. Build NCCH payloads for present contents + CIA header
    FileSys::CIAHeader hdr{};
    hdr.header_size = sizeof(FileSys::CIAHeader);
    hdr.tik_size = static_cast<u32>(tik.size());
    hdr.tmd_size = static_cast<u32>(tmd.size());

    std::vector<u8> content_blob;
    for (std::size_t i = 0; i < contents.size(); ++i) {
        const auto& spec = contents[i];
        FileSys::TitleMetadata::ContentChunk chunk{};
        chunk.id = static_cast<u32>(i);
        chunk.index = spec.index;
        chunk.type = spec.tmd_encrypted ? FileSys::TMDContentTypeFlag::Encrypted : 0;
        chunk.size = sizeof(NCCH_Header);
        std::memcpy(tmd.data() + SIG_BODY_START + sizeof(tmd_body) + i * sizeof(chunk), &chunk,
                    sizeof(chunk));

        if (spec.present) {
            hdr.SetContentPresent(static_cast<u16>(i));
            NCCH_Header ncch{};
            ncch.magic = FileUtil::MakeMagic('N', 'C', 'C', 'H');
            ncch.program_id = title_id;
            ncch.no_crypto.Assign(spec.ncch_no_crypto ? 1 : 0);
            const std::size_t old_size = content_blob.size();
            content_blob.resize(old_size + sizeof(ncch));
            std::memcpy(content_blob.data() + old_size, &ncch, sizeof(ncch));
        }
    }
    hdr.content_size = content_blob.size();

    // 4. Assemble aligned CIA image
    const std::size_t tik_off = Common::AlignUp(hdr.header_size, FileSys::CIA_SECTION_ALIGNMENT);
    const std::size_t tmd_off =
        Common::AlignUp(tik_off + hdr.tik_size, FileSys::CIA_SECTION_ALIGNMENT);
    const std::size_t content_off =
        Common::AlignUp(tmd_off + hdr.tmd_size, FileSys::CIA_SECTION_ALIGNMENT);

    std::vector<u8> cia(content_off + content_blob.size(), 0);
    std::memcpy(cia.data(), &hdr, sizeof(hdr));
    std::memcpy(cia.data() + tik_off, tik.data(), tik.size());
    std::memcpy(cia.data() + tmd_off, tmd.data(), tmd.size());
    if (!content_blob.empty()) {
        std::memcpy(cia.data() + content_off, content_blob.data(), content_blob.size());
    }
    return cia;
}

struct TempCiaFile {
    std::filesystem::path path;

    TempCiaFile(const char* name, const std::vector<u8>& data)
        : path(std::filesystem::temp_directory_path() / name) {
        std::ofstream out{path, std::ios::binary};
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }

    ~TempCiaFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    std::string NativePath() const {
        return NativeTestPath(path);
    }
};

} // namespace

TEST_CASE("CIA install reports ErrorEncrypted for unencrypted TMD with encrypted inner NCCH",
          "[core][am][cia]") {
    constexpr u64 DLC_TITLE_ID = 0x0004008C000E5C00ULL;
    const auto cia = BuildSyntheticCia(
        DLC_TITLE_ID, {
                          {.index = 0, .present = true, .tmd_encrypted = false, .ncch_no_crypto = false},
                      });
    TempCiaFile file{"azahar_test_ncch_enc.cia", cia};

    bool is_compressed = false;
    bool is_bundle = false;
    CHECK(CheckCIAToInstall(file.NativePath(), is_compressed, is_bundle) ==
          InstallStatus::ErrorEncrypted);
    CHECK(InstallCIA(file.NativePath()) == InstallStatus::ErrorEncrypted);
}

TEST_CASE("NCCHCryptoFile flags IsEncryptedError when blocking unauthorized encrypted NCCH",
          "[core][am][cia]") {
    const auto out_path = std::filesystem::temp_directory_path() / "azahar_test_ncch_out.app";
    NCCH_Header ncch{};
    ncch.magic = FileUtil::MakeMagic('N', 'C', 'C', 'H');
    ncch.no_crypto.Assign(0);

    {
        NCCHCryptoFile crypto_file{NativeTestPath(out_path), false};
        crypto_file.Write(reinterpret_cast<const u8*>(&ncch), sizeof(ncch));
        CHECK(crypto_file.IsError());
        CHECK(crypto_file.IsEncryptedError());
    }
    std::error_code ec;
    std::filesystem::remove(out_path, ec);
}

TEST_CASE("CheckCIAToInstall skips absent contents in partial DLC CIAs", "[core][am][cia]") {
    constexpr u64 DLC_TITLE_ID = 0x0004008C00113200ULL;

    // Index 0 is present and decrypted; index 1 is absent from the CIA (even with TMD encrypted
    // flag set, as in partial DLC dumps fixed by upstream #979).
    const auto valid_partial_dlc = BuildSyntheticCia(
        DLC_TITLE_ID, {
                          {.index = 0, .present = true, .tmd_encrypted = false, .ncch_no_crypto = true},
                          {.index = 1, .present = false, .tmd_encrypted = true, .ncch_no_crypto = false},
                      });
    TempCiaFile valid_file{"azahar_test_partial_dlc_ok.cia", valid_partial_dlc};

    bool is_compressed = false;
    bool is_bundle = false;
    CHECK(CheckCIAToInstall(valid_file.NativePath(), is_compressed, is_bundle) ==
          InstallStatus::Success);

    // Index 0 is absent; index 1 is present and NCCH-encrypted -> must still report ErrorEncrypted.
    const auto enc_partial_dlc = BuildSyntheticCia(
        DLC_TITLE_ID, {
                          {.index = 0, .present = false, .tmd_encrypted = false, .ncch_no_crypto = true},
                          {.index = 1, .present = true, .tmd_encrypted = false, .ncch_no_crypto = false},
                      });
    TempCiaFile enc_file{"azahar_test_partial_dlc_enc.cia", enc_partial_dlc};

    CHECK(CheckCIAToInstall(enc_file.NativePath(), is_compressed, is_bundle) ==
          InstallStatus::ErrorEncrypted);
    CHECK(InstallCIA(enc_file.NativePath()) == InstallStatus::ErrorEncrypted);
}

} // namespace Service::AM
