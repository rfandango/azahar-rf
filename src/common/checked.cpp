// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include "common/checked.h"

#ifdef AZAHAR_CHECKED

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#include "common/diagnostics.h"
#include "common/logging/backend.h"
#include "common/logging/log.h"

namespace Common::Checked {

namespace {

thread_local Role role = Role::Other;
std::atomic<bool> decoder_busy{false};

enum class Mode { Log, Stop, StopAll };

Mode ReadMode() {
    const auto value = Common::Diagnostics::Property("debug.azahar.checks");
    if (!value || value->empty()) {
        return Mode::Stop;
    }
    if (*value == "stop-all") {
        return Mode::StopAll;
    }
    return *value == "log" ? Mode::Log : Mode::Stop;
}

/// A place a check failed at, and how often
struct Place {
    const char* file;
    int line;
    std::uint64_t times;
};
std::mutex places_mutex;
std::vector<Place> places;

/// Counts the failure and says whether it is one to write down: the first at its place, and
/// then the 2nd, 4th, 8th...
std::uint64_t Count(const char* file, int line, bool& write) {
    std::scoped_lock lock{places_mutex};
    for (Place& place : places) {
        if (place.line == line && place.file == file) {
            ++place.times;
            write = (place.times & (place.times - 1)) == 0;
            return place.times;
        }
    }
    places.push_back({file, line, 1});
    write = true;
    return 1;
}

const char* FileName(const char* path) {
    const char* slash = std::strrchr(path, '/');
    const char* backslash = std::strrchr(path, '\\');
    const char* last = slash > backslash ? slash : backslash;
    return last ? last + 1 : path;
}

void Failed(bool convention, const char* file, int line, const char* condition,
            const std::string& detail) {
    // Read anew each time: a failure is rare, and the setting is then one that can be changed
    // while a game runs
    const Mode mode = ReadMode();
    const bool stop = mode == Mode::StopAll || (convention && mode == Mode::Stop);
    bool write = false;
    const std::uint64_t times = Count(file, line, write);
    if (write || stop) {
        LOG_CRITICAL(Debug, "{} ({}:{}, {}), time {}: {}",
                     convention ? "A convention does not hold" : "A guess was wrong",
                     FileName(file), line, condition, times, detail);
    }
    if (stop) {
        Common::Log::Stop();
        std::abort();
    }
}

} // namespace

void SetRole(Role role_) {
    role = role_;
}

Role CurrentRole() {
    return role;
}

const char* RoleName(Role role_) {
    switch (role_) {
    case Role::Emulation:
        return "emulation";
    case Role::Decoder:
        return "decoder";
    case Role::VulkanWorker:
        return "Vulkan worker";
    case Role::Present:
        return "present";
    case Role::Other:
        break;
    }
    return "another";
}

void SetDecoderBusy(bool busy) {
    decoder_busy.store(busy, std::memory_order_release);
}

bool DecoderBusy() {
    return decoder_busy.load(std::memory_order_acquire);
}

bool OnGpuSide() {
    return role == Role::Decoder || !DecoderBusy();
}

void Broken(const char* file, int line, const char* condition, const std::string& detail) {
    Failed(true, file, line, condition, detail);
}

void WrongGuess(const char* file, int line, const char* condition, const std::string& detail) {
    Failed(false, file, line, condition, detail);
}

} // namespace Common::Checked

#endif // AZAHAR_CHECKED
