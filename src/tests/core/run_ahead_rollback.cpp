// Copyright Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// What a Run-Ahead rollback has to keep or put back

#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <catch2/catch_test_macros.hpp>
#include "common/archives.h"
#include "common/file_util.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/config_mem.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/shared_page.h"
#include "core/memory.h"
#include "core/run_ahead_checkpoint_context.h"

namespace {

template <typename T>
std::string SaveToString(const T& value) {
    std::ostringstream stream;
    {
        oarchive ar{stream};
        ar << value;
    }
    return stream.str();
}

template <typename T>
void LoadFromString(const std::string& data, T& value) {
    std::istringstream stream{data};
    iarchive ar{stream};
    ar >> value;
}

} // namespace

TEST_CASE("SharedPage is restored in place by a Run-Ahead rollback", "[core][run_ahead]") {
    Core::Timing timing(1, 100);
    SharedPage::Handler page{timing, 1'600'000'000};
    page.Set3DSlider(0.25f);
    const std::string checkpoint = SaveToString(page);
    const u64 time = page.GetSystemTimeSince2000();

    page.Set3DSlider(0.75f);
    LoadFromString(checkpoint, page);
    REQUIRE(page.GetSharedPage().sliderstate_3d == 0.25f);
    REQUIRE(page.GetSystemTimeSince2000() == time);
}

TEST_CASE("Run-Ahead rollback keeps the pages the game has mapped", "[core][run_ahead][kernel]") {
    Core::Timing timing(1, 100);
    Core::System system;
    Memory::MemorySystem memory{system};
    Kernel::KernelSystem kernel(memory, timing, [] {}, Kernel::MemoryMode::NewProd, 1);

    // Page tables survive a rollback and hold pointers to these
    auto* const shared_page = &kernel.GetSharedPageHandler();
    auto* const config_mem = &kernel.GetConfigMemHandler();
    kernel.PrepareForRunAheadRestore();
    REQUIRE(&kernel.GetSharedPageHandler() == shared_page);
    REQUIRE(&kernel.GetConfigMemHandler() == config_mem);
}

TEST_CASE("Run-Ahead does not hand back a closed file", "[core][run_ahead]") {
    const std::string path =
        (std::filesystem::temp_directory_path() / "azahar_run_ahead_closed_file.tmp").string();
    Core::RunAheadCheckpointContext context;

    context.StashDiskFile(1, std::make_unique<FileUtil::IOFile>(path, "wb"));
    REQUIRE(context.TakeDiskFile(1) != nullptr);

    auto closed = std::make_unique<FileUtil::IOFile>(path, "r+b");
    REQUIRE(closed->Close());
    context.StashDiskFile(1, std::move(closed));
    REQUIRE(context.TakeDiskFile(1) == nullptr);

    FileUtil::Delete(path);
}
