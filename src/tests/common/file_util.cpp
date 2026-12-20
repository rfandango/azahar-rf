// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <istream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#include "common/file_derived.h"
#include "common/file_util.h"
#include "common/string_util.h"
#include "common/zstd_compression.h"
#include "core/file_sys/disk_archive.h"
#include "core/file_sys/path_parser.h"
#include "core/file_sys/romfs_reader.h"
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

TEST_CASE("Z3DSReadIOFile concurrent OpenCopy over dup'd fd:// handles", "[common]") {
    const auto dir = std::filesystem::temp_directory_path() / "azahar_test_z3ds_dup_fd";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "sample.zcci").string();

    constexpr std::size_t TOTAL_SIZE = 512 * 1024;
    constexpr std::size_t FRAME_SIZE = 16 * 1024;
    std::vector<u8> payload(TOTAL_SIZE);
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<u8>((i * 131 + (i >> 8) * 17 + 7) & 0xFF);
    }

    // Create a multi-frame Z3DS file (use fd:// on POSIX/Android so standalone Android tests
    // exercise the exact same fd:// dup() path without requiring JVM/SAF).
    {
#if !defined(_WIN32)
        const int write_fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        REQUIRE(write_fd >= 0);
        auto raw_out = std::make_unique<FileUtil::IOFile>("fd://" + std::to_string(write_fd), "wb");
#else
        auto raw_out = std::make_unique<FileUtil::IOFile>(path, "wb");
#endif
        REQUIRE(raw_out->IsOpen());
        const std::array<u8, 4> magic{'N', 'C', 'S', 'D'};
        FileUtil::Z3DSWriteIOFile zout(std::move(raw_out), magic, FRAME_SIZE);
        REQUIRE(zout.WriteBytes(payload.data(), payload.size()) == payload.size());
        REQUIRE(zout.Close());
#if !defined(_WIN32)
        ::close(write_fd);
#endif
    }

    // Open via fd://<fd> (the Android SAF path that duplicates one shared kernel file description)
    {
#if !defined(_WIN32)
        const int raw_fd = ::open(path.c_str(), O_RDONLY);
        REQUIRE(raw_fd >= 0);
        const std::string fd_uri = "fd://" + std::to_string(raw_fd);
        FileUtil::IOFile base_fd_holder(fd_uri, "rb");
#else
        FileUtil::IOFile base_fd_holder(path, "rb");
        const int base_fd = base_fd_holder.GetFd();
        REQUIRE(base_fd >= 0);
        const std::string fd_uri = "fd://" + std::to_string(base_fd);
#endif
        REQUIRE(base_fd_holder.IsOpen());

        auto underlying = std::make_unique<FileUtil::IOFile>(fd_uri, "rb");
        REQUIRE(underlying->IsOpen());

        // Verify GetSize() on read-only handles preserves the shared file offset on POSIX
        REQUIRE(base_fd_holder.Seek(1234, SEEK_SET));
        REQUIRE(underlying->GetSize() > 0);
#if !defined(_WIN32)
        REQUIRE(base_fd_holder.Tell() == 1234);
#endif

        FileUtil::Z3DSReadIOFile reader0(std::move(underlying));
        REQUIRE(reader0.IsGood());
        REQUIRE(reader0.GetSize() == TOTAL_SIZE);

        std::vector<std::unique_ptr<FileUtil::IOFileBase>> readers;
        readers.push_back(reader0.OpenCopy());
        readers.push_back(reader0.OpenCopy());
        readers.push_back(reader0.OpenCopy());
        for (const auto& r : readers) {
            REQUIRE(r->IsGood());
            REQUIRE(r->GetSize() == TOTAL_SIZE);
        }

        std::atomic<bool> stop_perturbing{false};
        std::atomic<int> failures{0};

        // Hammer the shared kernel file offset directly (simulating another dup'd handle seeking
        // to SEEK_END / random positions while ZSTD_seekable_decompress is active).
        std::thread perturber([&] {
            FileUtil::IOFile sibling(fd_uri, "rb");
            std::array<u8, 64> scratch{};
            while (!stop_perturbing.load(std::memory_order_relaxed)) {
                sibling.Seek(0, SEEK_END);
                sibling.GetSize();
                sibling.Seek(0, SEEK_SET);
                sibling.ReadBytes(scratch.data(), scratch.size());
            }
        });

        auto worker = [&](FileUtil::IOFileBase* r, u32 seed, bool read_at_only) {
            u32 state = seed;
            std::vector<u8> buf(FRAME_SIZE * 2);
            for (int iter = 0; iter < 400; ++iter) {
                state = state * 1664525u + 1013904223u;
                const std::size_t off = (state >> 4) % (TOTAL_SIZE - 1);
                state = state * 1664525u + 1013904223u;
                const std::size_t len =
                    std::min<std::size_t>(1 + ((state >> 8) % (FRAME_SIZE * 2)), TOTAL_SIZE - off);

                std::size_t got = 0;
                if (!read_at_only && (iter & 3) == 0) {
                    if (!r->Seek(static_cast<s64>(off), SEEK_SET)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    got = r->ReadBytes(buf.data(), len);
                } else {
                    got = r->ReadAtBytes(buf.data(), len, off);
                }
                if (got != len || std::memcmp(buf.data(), payload.data() + off, len) != 0) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        };

        std::vector<std::thread> threads;
        threads.emplace_back(worker, &reader0, 0x1111u, false);
        threads.emplace_back(worker, readers[0].get(), 0x2222u, false);
        threads.emplace_back(worker, readers[1].get(), 0x3333u, false);
        threads.emplace_back(worker, readers[2].get(), 0x4444u, false);
        // Also stress same-instance ReadAt concurrency alongside sequential Read/Seek on reader0
        threads.emplace_back(worker, &reader0, 0x5555u, true);

        for (auto& t : threads) {
            t.join();
        }
        stop_perturbing.store(true, std::memory_order_relaxed);
        perturber.join();

        REQUIRE(failures.load() == 0);

        // Explicit Close() followed by destructor must be safe (no double-free of seekable)
        REQUIRE(reader0.Close());
        readers.clear();
        base_fd_holder.Close();
#if !defined(_WIN32)
        ::close(raw_fd);
#endif
    }

    std::filesystem::remove_all(dir);
}

TEST_CASE("DirectRomFSReader retries incomplete pages without joining across a gap", "[common]") {
    // A read spanning two pages hits an I/O short read just before the page boundary.
    class ShortReadFile final : public FileUtil::IOFile {
    public:
        u64 GetSize() const override {
            return 8192 + 2;
        }

        std::size_t ReadAtImpl(void* data, std::size_t length, std::size_t offset) override {
            if (offset == 0 && first) {
                first = false;
                length = std::min<std::size_t>(length, 8191);
            } else if (offset == 8192) {
                length = std::min<std::size_t>(length, 2);
            }
            std::memset(data, offset == 0 ? 0x11 : 0x22, length);
            return length;
        }

    private:
        bool first = true;
    };

    FileSys::DirectRomFSReader reader{std::make_unique<ShortReadFile>()};
    std::array<u8, 4> data{};
    CHECK(reader.ReadFile(8190, data.size(), data.data()) == 1);
    CHECK(data == std::array<u8, 4>{0x11, 0, 0, 0});
    CHECK_FALSE(reader.CacheReady(0, 8192));
    CHECK_FALSE(reader.CacheReady(8192, 2));

    REQUIRE(reader.ReadFile(8190, data.size(), data.data()) == data.size());
    CHECK(data == std::array<u8, 4>{0x11, 0x11, 0x22, 0x22});
    CHECK(reader.CacheReady(8190, data.size()));
}

TEST_CASE("DirectRomFSReader CacheReady accuracy and concurrent thread-safety", "[common]") {
    const auto dir = std::filesystem::temp_directory_path() / "azahar_test_romfs_reader";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "romfs.bin").string();

    // 320 KiB + 137 bytes (non-page-aligned tail, larger than the 256 KiB cache)
    constexpr std::size_t TOTAL_SIZE = 320 * 1024 + 137;
    std::vector<u8> ground_truth(TOTAL_SIZE);
    for (std::size_t i = 0; i < TOTAL_SIZE; ++i) {
        ground_truth[i] = static_cast<u8>((i * 131u + 17u) & 0xFFu);
    }
    {
        FileUtil::IOFile out(path, "wb");
        REQUIRE(out.IsOpen());
        REQUIRE(out.WriteBytes(ground_truth.data(), ground_truth.size()) == ground_truth.size());
    }

    auto io = std::make_unique<FileUtil::IOFile>(path, "rb");
    REQUIRE(io->IsOpen());
    FileSys::DirectRomFSReader reader(std::move(io));

    // Zero-length & past-EOF are immediately ready; >8 KiB always bypasses cache.
    REQUIRE(reader.CacheReady(0, 0));
    REQUIRE(reader.CacheReady(TOTAL_SIZE, 64));
    REQUIRE_FALSE(reader.CacheReady(0, 8193));

    // Cold small read reports CacheReady == false, then true after populating the page.
    REQUIRE_FALSE(reader.CacheReady(0x1F00, 0x200)); // straddles page 0 and page 1
    std::array<u8, 0x200> span_buf{};
    REQUIRE(reader.ReadFile(0x1F00, 0x200, span_buf.data()) == 0x200);
    REQUIRE(std::memcmp(span_buf.data(), ground_truth.data() + 0x1F00, 0x200) == 0);
    REQUIRE(reader.CacheReady(0x1F00, 0x200));
    REQUIRE(reader.CacheReady(0x0000, 0x2000));
    REQUIRE(reader.CacheReady(0x2000, 0x2000));
    REQUIRE_FALSE(reader.CacheReady(0x4000, 0x10));

    // Tail read past EOF clamps cleanly.
    std::array<u8, 256> tail_buf{};
    REQUIRE(reader.ReadFile(TOTAL_SIZE - 50, 256, tail_buf.data()) == 50);
    REQUIRE(std::memcmp(tail_buf.data(), ground_truth.data() + TOTAL_SIZE - 50, 50) == 0);

    // Multi-threaded stress: mix concurrent CacheReady, small cached reads, straddling reads,
    // and large >8 KiB uncached reads.
    std::atomic<u32> mismatches{0};
    auto worker = [&](u32 seed) {
        std::vector<u8> buf(16384);
        u32 rng = seed;
        for (int iter = 0; iter < 300; ++iter) {
            rng = rng * 1664525u + 1013904223u;
            const std::size_t len = (iter % 5 == 0) ? (8193u + (rng % 4096u)) : (1u + (rng % 8192u));
            rng = rng * 1664525u + 1013904223u;
            const std::size_t off = rng % (TOTAL_SIZE - 1);
            const std::size_t expected = std::min(len, TOTAL_SIZE - off);
            (void)reader.CacheReady(off, len);
            const std::size_t got = reader.ReadFile(off, len, buf.data());
            if (got != expected ||
                std::memcmp(buf.data(), ground_truth.data() + off, expected) != 0) {
                mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        }
    };

    std::vector<std::thread> threads;
    for (u32 t = 0; t < 4; ++t) {
        threads.emplace_back(worker, 0x1001u * (t + 1));
    }
    for (auto& t : threads) {
        t.join();
    }
    REQUIRE(mismatches.load() == 0);

    std::filesystem::remove_all(dir);
}

#if defined(__APPLE__)

TEST_CASE("NormalizeNFDToNFC Sanity", "[common]") {
    const std::string decomposed = "i\xCC\x81";
    const std::string composed = "\xC3\xAD";

    REQUIRE(Common::NormalizeNFDToNFC(decomposed) == composed);
}
#endif