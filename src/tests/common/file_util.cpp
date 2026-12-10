// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <array>
#include <cstring>
#include <filesystem>
#include <istream>
#include <limits>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/file_util.h"
#include "common/string_util.h"
#include "common/zstd_compression.h"
#include "core/file_sys/disk_archive.h"
#include "core/file_sys/path_parser.h"
#include "core/file_sys/savedata_archive.h"

TEST_CASE("SplitFilename83 Sanity", "[common]") {
    std::string filename = "long_ass_file_name.cci";
    std::array<char, 9> short_name;
    std::array<char, 4> extension;

    FileUtil::SplitFilename83(filename, short_name, extension);

    filename = Common::ToUpper(filename);
    std::string expected_short_name = filename.substr(0, 6).append("~1");
    std::string expected_extension = filename.substr(filename.find('.') + 1, 3);

    REQUIRE(std::memcmp(short_name.data(), expected_short_name.data(), short_name.size()) == 0);
    REQUIRE(std::memcmp(extension.data(), expected_extension.data(), extension.size()) == 0);
}

TEST_CASE("IOFile IsGood and Sync", "[common]") {
    const auto dir =
        std::filesystem::temp_directory_path() / "azahar_test_iofile_safeguards";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "sample.bin").string();

    {
        FileUtil::IOFile out(path, "wb");
        REQUIRE(out.IsOpen());
        const std::array<u8, 8> payload{1, 2, 3, 4, 5, 6, 7, 8};
        REQUIRE(out.WriteBytes(payload.data(), payload.size()) == payload.size());
        REQUIRE(out.IsGood());
        REQUIRE(out.Sync());
        REQUIRE(out.Close());
    }
    REQUIRE(FileUtil::SyncDirectory(dir.string()));

    {
        FileUtil::IOFile in(path, "rb");
        REQUIRE(in.IsOpen());
        std::array<u8, 16> buf{};
        // Short read at EOF is not a stream error: IsGood() must remain true.
        REQUIRE(in.ReadBytes(buf.data(), buf.size()) == 8);
        REQUIRE(in.IsGood());
        // Writing to a read-only handle must fail and clear IsGood().
        const u8 b = 0xAA;
        REQUIRE(in.WriteBytes(&b, 1) == 0);
        REQUIRE_FALSE(in.IsGood());
    }

    std::filesystem::remove_all(dir);
}

TEST_CASE("ZstdIStreamBuf detects corruption, truncation, and IO errors", "[common]") {
    std::vector<u8> raw(64 * 1024);
    for (std::size_t i = 0; i < raw.size(); ++i) {
        raw[i] = static_cast<u8>((i * 37 + 11) & 0xFF);
    }

    auto compressed = Common::Compression::CompressDataZSTDDefault(raw);
    REQUIRE_FALSE(compressed.empty());

    // Valid round-trip
    {
        Common::Compression::ZstdIStreamBuf zbuf{std::span<const u8>{compressed}};
        std::istream is{&zbuf};
        std::vector<u8> out(raw.size());
        is.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
        REQUIRE(is.gcount() == static_cast<std::streamsize>(raw.size()));
        REQUIRE(out == raw);
    }

    // Corrupted checksum/payload must throw
    {
        auto corrupted = compressed;
        corrupted[corrupted.size() - 2] ^= 0x55;
        Common::Compression::ZstdIStreamBuf zbuf{std::span<const u8>{corrupted}};
        std::istream is{&zbuf};
        is.exceptions(std::ios_base::badbit);
        std::vector<u8> out(raw.size());
        REQUIRE_THROWS_AS(
            (is.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size())),
             zbuf.sgetc()),
            std::runtime_error);
    }

    // Direct large-block path (>= 128 KiB) must also detect corrupted trailing checksum
    {
        std::vector<u8> big(128 * 1024, 0xAB);
        auto big_compressed = Common::Compression::CompressDataZSTDDefault(big);
        REQUIRE_FALSE(big_compressed.empty());
        big_compressed.back() ^= 0xFF;
        Common::Compression::ZstdIStreamBuf zbuf{std::span<const u8>{big_compressed}};
        std::vector<u8> out(big.size());
        REQUIRE_THROWS_AS(
            (zbuf.sgetn(reinterpret_cast<char*>(out.data()),
                        static_cast<std::streamsize>(out.size())),
             zbuf.sgetc()),
            std::runtime_error);
    }

    // Truncated stream must throw instead of silently returning EOF
    {
        auto truncated = compressed;
        truncated.resize(truncated.size() / 2);
        Common::Compression::ZstdIStreamBuf zbuf{std::span<const u8>{truncated}};
        std::istream is{&zbuf};
        is.exceptions(std::ios_base::badbit);
        std::vector<u8> out(raw.size());
        REQUIRE_THROWS_AS(
            (is.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size())),
             zbuf.sgetc()),
            std::runtime_error);
    }

    // I/O error sentinel (SIZE_MAX) must throw cleanly
    {
        Common::Compression::ZstdIStreamBuf zbuf{
            [](u8*, std::size_t) -> std::size_t { return std::numeric_limits<std::size_t>::max(); }};
        std::istream is{&zbuf};
        is.exceptions(std::ios_base::badbit);
        char c = 0;
        REQUIRE_THROWS_AS(is.read(&c, 1), std::runtime_error);
    }
}

TEST_CASE("SaveDataArchive read, write, and resize error handling", "[core][file_sys]") {
    const auto dir =
        std::filesystem::temp_directory_path() / "azahar_test_savedata_lowrisk";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string mount = dir.string() + "/";

    FileSys::SaveDataArchive archive(mount);
    const FileSys::Path file_path("/Chapter0");
    REQUIRE(archive.CreateFile(file_path, 16, 0).IsSuccess());

    FileSys::Mode rw_mode{};
    rw_mode.read_flag.Assign(1);
    rw_mode.write_flag.Assign(1);

    {
        auto res = archive.OpenFile(file_path, rw_mode, 0);
        REQUIRE(res.Succeeded());
        auto f = std::move(res).Unwrap();
        const std::array<u8, 16> init_data{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        auto w = f->Write(0, init_data.size(), true, false, init_data.data());
        REQUIRE(w.Succeeded());
        REQUIRE(*w == init_data.size());
        REQUIRE(f->SetSize(32));
        REQUIRE(f->GetSize() == 32);
        REQUIRE(f->Close());
    }

    {
        FileSys::Mode ro_mode{};
        ro_mode.read_flag.Assign(1);
        auto r_res = archive.OpenFile(file_path, ro_mode, 0);
        REQUIRE(r_res.Succeeded());
        std::array<u8, 16> out{};
        auto n = (*r_res)->Read(0, out.size(), out.data());
        REQUIRE(n.Succeeded());
        REQUIRE(*n == 16);
        REQUIRE(out[0] == 0);
        REQUIRE(out[15] == 15);
        // Reading at EOF must succeed with 0 bytes (not fail on IsGood).
        auto eof_n = (*r_res)->Read(32, out.size(), out.data());
        REQUIRE(eof_n.Succeeded());
        REQUIRE(*eof_n == 0);
        REQUIRE((*r_res)->Close());
    }

    std::filesystem::remove_all(dir);
}

#if defined(__APPLE__)

TEST_CASE("NormalizeNFDToNFC Sanity", "[common]") {
    const std::string decomposed = "i\xCC\x81";
    const std::string composed = "\xC3\xAD";

    REQUIRE(Common::NormalizeNFDToNFC(decomposed) == composed);
}
#endif