// Copyright Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// Loading of save states: damaged files, failures, and what is not part of a state

#include <cstring>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "common/archives.h"
#include "common/file_util.h"
#include "common/scm_rev.h"
#include "common/settings.h"
#include "common/zstd_compression.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/shared_page.h"

namespace {

/// A save state file of this revision in slot 1 of title 0, in a directory of its own
struct StateFile {
    std::filesystem::path dir;
    std::string old_dir = FileUtil::GetUserPath(FileUtil::UserPath::StatesDir);

    explicit StateFile(const std::vector<u8>& payload) {
        dir = std::filesystem::temp_directory_path() / "azahar_savestate_test";
        std::filesystem::create_directories(dir);
        FileUtil::UpdateUserPath(FileUtil::UserPath::StatesDir, dir.string());

        std::vector<u8> data(256);
        std::memcpy(data.data(), "CST\x1B", 4);
        const std::string revision = Common::g_scm_rev;
        for (std::size_t i = 0; i < 20 && i * 2 + 1 < revision.size(); ++i) {
            data[12 + i] = static_cast<u8>(std::stoul(revision.substr(i * 2, 2), nullptr, 16));
        }
        data.insert(data.end(), payload.begin(), payload.end());
        FileUtil::IOFile file{(dir / "0000000000000000.01.cst").string(), "wb"};
        REQUIRE(file.WriteBytes(data.data(), data.size()) == data.size());
    }
    ~StateFile() {
        if (!old_dir.empty() && FileUtil::IsDirectory(old_dir)) {
            FileUtil::UpdateUserPath(FileUtil::UserPath::StatesDir, old_dir);
        }
        std::filesystem::remove_all(dir);
    }
};

} // namespace

TEST_CASE("SharedPage keeps the console clock across a save state load", "[core][savestate]") {
    const auto old_clock = Settings::values.init_clock.GetValue();
    const auto old_time = Settings::values.init_time.GetValue();
    Settings::values.init_clock = Settings::InitClock::FixedTime;
    Settings::values.init_time = 1'600'000'000;

    Core::Timing timing(1, 100);
    Core::Timing load_timing(1, 100, timing.GetTicks());
    SharedPage::Handler booted{timing, 0};
    // Memory that is not zero, as the save state loader may be given
    alignas(SharedPage::Handler) static u8 storage[sizeof(SharedPage::Handler)];
    std::memset(storage, 0xA5, sizeof(storage));
    auto* const loaded =
        ::new (storage) SharedPage::Handler(load_timing, SharedPage::Handler::DeserializeTag{}, 0);
    const u64 booted_time = booted.GetSystemTimeSince2000();
    const u64 loaded_time = loaded->GetSystemTimeSince2000();
    loaded->~Handler();

    Settings::values.init_clock = old_clock;
    Settings::values.init_time = old_time;

    REQUIRE(booted_time != 0);
    REQUIRE(loaded_time == booted_time);
}

TEST_CASE("A damaged save state is found before it is loaded", "[core][savestate]") {
    std::vector<u8> raw(3 * 1024 * 1024);
    for (std::size_t i = 0; i < raw.size(); ++i) {
        raw[i] = static_cast<u8>((i * i) >> 7);
    }
    const auto good = Common::Compression::CompressDataZSTDDefault(raw);
    Core::System system;

    SECTION("cut short") {
        auto payload = good;
        payload.resize(payload.size() - 1);
        const StateFile file{payload};
        CHECK_THROWS_WITH(system.LoadState(1), "Truncated ZSTD stream");
    }
    SECTION("bad checksum") {
        auto payload = good;
        payload.back() ^= 0xFF;
        const StateFile file{payload};
        CHECK_THROWS_WITH(system.LoadState(1),
                          Catch::Matchers::ContainsSubstring("ZSTD_decompressStream failed"));
    }
    SECTION("nothing after the header") {
        const StateFile file{{}};
        CHECK_THROWS_WITH(system.LoadState(1), "Empty ZSTD stream");
    }
    SECTION("undamaged") {
        const StateFile file{good};
        // Gets as far as the archive's own signature, which this payload does not have
        CHECK_THROWS_AS(system.LoadState(1), boost::archive::archive_exception);
    }
}

TEST_CASE("A failed save or load leaves no save state in progress", "[core][savestate]") {
    const auto old_audio = Settings::values.audio_emulation.GetValue();
    Settings::values.audio_emulation = Settings::AudioEmulation::LLE;
    Core::System system;
    // No DSP at all, so not one that can be saved
    CHECK_THROWS_AS(system.SaveStateBuffer(), std::runtime_error);
    CHECK(system.GetSaveStateStatus() == Core::System::SaveStateStatus::NONE);

    // Enough of an archive for the load to begin: its signature, and the class's own header
    std::ostringstream stream;
    {
        oarchive ar{stream};
        CHECK_THROWS_AS(ar & system, std::runtime_error);
    }
    std::istringstream in{stream.str()};
    iarchive ar{in};
    CHECK_THROWS_WITH(ar & system, "LLE audio not supported for save states");
    CHECK(system.GetSaveStateStatus() == Core::System::SaveStateStatus::NONE);
    Settings::values.audio_emulation = old_audio;
}
