// Copyright 2019-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>
#include <android/native_window_jni.h>
#include <fmt/format.h>
#include <sched.h>
#include "common/android_utils.h"
#include "common/logging/log.h"
#include "common/settings.h"
#include "common/trace_markers.h"
#ifdef CITRA_ENABLE_TRACE_MARKERS
#include <thread>
#include <utility>
#include <sys/system_properties.h>
#endif
#include "common/hitch_tracker.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/file_sys/delay_generator.h"
#include "core/frontend/camera/factory.h"
#include "core/frontend/camera/interface.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/process.h"
#include "core/hle/kernel/wait_trace.h"
#include "core/hle/service/cam/cam.h"
#include "core/loader/loader.h"
#include "core/memory.h"
#include "core/movie.h"
#include "core/savestate.h"
#include "input_common/main.h"
#include "jni/config.h"
#include "jni/emu_window/emu_window.h"
#include "jni/id_cache.h"
#include "jni/input_manager.h"
#include "network/network.h"
#include "video_core/gpu.h"
#include "video_core/renderer_base.h"

bool EmuWindow_Android::OnSurfaceChanged(ANativeWindow* surface) {
    int temp_width = (surface == nullptr) ? 0 : ANativeWindow_getWidth(surface);
    int temp_height = (surface == nullptr) ? 0 : ANativeWindow_getHeight(surface);
    if (render_window == surface && temp_width == window_width && temp_height == window_height) {
        return false;
    }
    StopPresenting();
    window_width = temp_width;
    window_height = temp_height;
    render_window = surface;
    window_info.type = Frontend::WindowSystemType::Android;
    window_info.render_surface = surface;
    OnFramebufferSizeChanged();
    return true;
}

bool EmuWindow_Android::OnTouchEvent(int x, int y, bool pressed) {
    if (pressed) {
        return TouchPressed((unsigned)std::max(x, 0), (unsigned)std::max(y, 0));
    }

    TouchReleased();
    return true;
}

void EmuWindow_Android::OnTouchMoved(int x, int y) {
    TouchMoved((unsigned)std::max(x, 0), (unsigned)std::max(y, 0));
}

namespace {

struct CoreSets {
    cpu_set_t all;
    cpu_set_t fast;
};

/// Finds the cores outside the slowest cluster. Empty if the cores are all alike, or if fewer
/// than two would be left.
std::optional<CoreSets> FindFastCores() {
    std::vector<long> max_freqs;
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        std::ifstream file{
            fmt::format("/sys/devices/system/cpu/cpu{}/cpufreq/cpuinfo_max_freq", cpu)};
        long max_freq{};
        if (!(file >> max_freq)) {
            break;
        }
        max_freqs.push_back(max_freq);
    }
    if (max_freqs.empty()) {
        return std::nullopt;
    }

    const long slowest = *std::ranges::min_element(max_freqs);
    CoreSets sets;
    CPU_ZERO(&sets.all);
    CPU_ZERO(&sets.fast);
    for (std::size_t cpu = 0; cpu < max_freqs.size(); cpu++) {
        CPU_SET(cpu, &sets.all);
        if (max_freqs[cpu] > slowest) {
            CPU_SET(cpu, &sets.fast);
        }
    }
    if (CPU_COUNT(&sets.fast) < 2) {
        return std::nullopt;
    }
    return sets;
}

/// Keeps the calling thread, the emulation thread, off the slowest cores.
///
/// The thread works in bursts and sleeps in between (frame limiter, waiting for the GPU), so the
/// scheduler takes it for a light task and now and then moves it to the slow cluster, where a
/// frame's work takes several times longer. The performance hint below asks for the opposite,
/// but not every device acts on it.
void KeepOffSlowCores() {
#ifdef CITRA_ENABLE_TRACE_MARKERS
    // Profiling builds put the thread on the cores a system property names instead, to see on
    // this device's slow cores what a device made of such cores gets from a change:
    // `adb shell setprop debug.azahar.emu_cores f` (a mask in hex, read when the game starts).
    static const unsigned long asked = [] {
        char value[PROP_VALUE_MAX]{};
        return __system_property_get("debug.azahar.emu_cores", value) > 0
                   ? std::strtoul(value, nullptr, 16)
                   : 0ul;
    }();
    if (asked != 0) {
        static thread_local bool placed = false;
        if (!placed) {
            placed = true;
            cpu_set_t set;
            CPU_ZERO(&set);
            for (int cpu = 0; cpu < 64; cpu++) {
                if ((asked >> cpu) & 1) {
                    CPU_SET(cpu, &set);
                }
            }
            const int result = sched_setaffinity(0, sizeof(set), &set);
            LOG_INFO(Frontend, "Emulation thread put on the cores of mask {:x} on request: {}",
                     asked, result == 0 ? "done" : "refused");
        }
        return;
    }
#endif
    static const std::optional<CoreSets> cores = FindFastCores();
    if (!cores) {
        return;
    }
    static thread_local bool placed = false;
    if (placed) {
        return;
    }
    placed = true;
    const cpu_set_t& set = cores->fast;
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        LOG_WARNING(Frontend, "Could not set the cores of the emulation thread: {}", errno);
    } else {
        LOG_INFO(Frontend, "Emulation thread runs on {} of {} cores", CPU_COUNT(&set),
                 CPU_COUNT(&cores->all));
    }
}

#ifdef CITRA_ENABLE_TRACE_MARKERS
/// Profiling builds load a save state when asked through a system property, so that a scene
/// can be reached without touching the device: `adb shell setprop debug.azahar.load_state 1`.
/// Acts when the value changes; zero asks for nothing.
void PollLoadStateRequest() {
    static int last_slot = 0;
    char value[PROP_VALUE_MAX]{};
    const int slot =
        __system_property_get("debug.azahar.load_state", value) > 0 ? std::atoi(value) : 0;
    if (slot == last_slot) {
        return;
    }
    last_slot = slot;
    if (slot > 0) {
        // (A slot with nothing in it is not asked for: the load fails and the game stands still)
        Core::System& system = Core::System::GetInstance();
        u64 title_id{};
        if (system.IsPoweredOn() &&
            system.GetAppLoader().ReadProgramId(title_id) == Loader::ResultStatus::Success) {
            const auto states = Core::ListSaveStates(title_id, system.Movie().GetCurrentMovieID());
            const bool there = std::ranges::any_of(
                states, [slot](const auto& state) { return static_cast<int>(state.slot) == slot; });
            if (!there) {
                LOG_INFO(Frontend, "No save state in slot {}: nothing is loaded", slot);
                return;
            }
        }
        LOG_INFO(Frontend, "Loading save state {} on request", slot);
        system.SendSignal(Core::System::Signal::Load, slot);
    }
}

/// The same for saving one: `adb shell setprop debug.azahar.save_state 1`, for a scene reached
/// by pressing through a game to be reached by loading from then on. A value already there when
/// the game starts is not acted on: it would save over the slot before anything is shown.
void PollSaveStateRequest() {
    static bool seen = false;
    static int last_slot = 0;
    char value[PROP_VALUE_MAX]{};
    const int slot =
        __system_property_get("debug.azahar.save_state", value) > 0 ? std::atoi(value) : 0;
    if (!seen) {
        seen = true;
        last_slot = slot;
        return;
    }
    if (slot == last_slot) {
        return;
    }
    last_slot = slot;
    if (slot > 0) {
        LOG_INFO(Frontend, "Saving save state {} on request", slot);
        Core::System::GetInstance().SendSignal(Core::System::Signal::Save, slot);
    }
}

/// Writes where the recompiler has the host code of each block of the game when
/// `debug.azahar.dump_blocks` changes, for telling the samples a CPU profile has in recompiled
/// code apart by the game's own code. The file, recompiler-blocks.txt next to the frame
/// dumps, has a line for each block, see ARM_Interface::DumpBlockLocations.
void PollBlockDumpRequest() {
    static int last_request = 0;
    char value[PROP_VALUE_MAX]{};
    const int request =
        __system_property_get("debug.azahar.dump_blocks", value) > 0 ? std::atoi(value) : 0;
    if (request == last_request) {
        return;
    }
    last_request = request;
    auto& system = Core::System::GetInstance();
    if (request <= 0 || !system.IsPoweredOn()) {
        return;
    }
    std::string package;
    if (std::FILE* file = std::fopen("/proc/self/cmdline", "r")) {
        char data[256]{};
        const std::size_t read = std::fread(data, 1, sizeof(data) - 1, file);
        std::fclose(file);
        package.assign(data, strnlen(data, read));
    }
    const std::string dir = fmt::format("/sdcard/Android/data/{}/files", package);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::string path = dir + "/recompiler-blocks.txt";
    std::FILE* const out = std::fopen(path.c_str(), "w");
    if (!out) {
        LOG_ERROR(Frontend, "Could not write {}", path);
        return;
    }
    // On the emulation thread, between two stretches of emulated time: no core is running
    for (u32 core = 0; core < system.GetNumCores(); core++) {
        system.GetCore(core).DumpBlockLocations(out);
    }
    std::fclose(out);
    const std::string code_path = dir + "/recompiler-code.bin";
    if (std::FILE* const code = std::fopen(code_path.c_str(), "wb")) {
        for (u32 core = 0; core < system.GetNumCores(); core++) {
            system.GetCore(core).DumpRecompiledCode(code);
        }
        std::fclose(code);
    }
    LOG_INFO(Frontend, "Wrote the recompiler's blocks to {}", path);
    // With it, for a count of what ran between two of these: the emulated time so far
    LOG_INFO(Frontend, "Guest time so far: {} ticks at {} ns (request {})",
             Common::TraceMarkers::GuestTicks(),
             std::chrono::duration_cast<std::chrono::nanoseconds>(
                 std::chrono::steady_clock::now().time_since_epoch())
                 .count(),
             request);
}

/// The app's own folder on the shared storage (where the frame dumps go), made if it is not there
std::string AppFilesDir() {
    std::string package;
    if (std::FILE* file = std::fopen("/proc/self/cmdline", "r")) {
        char data[256]{};
        const std::size_t read = std::fread(data, 1, sizeof(data) - 1, file);
        std::fclose(file);
        package.assign(data, strnlen(data, read));
    }
    const std::string dir = fmt::format("/sdcard/Android/data/{}/files", package);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return dir;
}

/// Starts a trace of what the game waits for (Kernel::WaitTrace) when
/// `debug.azahar.wait_trace` changes to a number of VBlanks: wait-trace.txt and the game's
/// code next to the frame dumps.
void PollWaitTraceRequest() {
    static int last_request = 0;
    char value[PROP_VALUE_MAX]{};
    const int request =
        __system_property_get("debug.azahar.wait_trace", value) > 0 ? std::atoi(value) : 0;
    if (request == last_request) {
        return;
    }
    last_request = request;
    auto& system = Core::System::GetInstance();
    if (request <= 0 || !system.IsPoweredOn()) {
        return;
    }
    Kernel::WaitTrace::Start(system, static_cast<u32>(request), AppFilesDir());
}

/// The words of `text` ("A:B,C:D" or "A,B", hex) as pairs; the second is 0 where there is none
std::vector<std::pair<u32, u32>> ParseWords(std::string_view text) {
    std::vector<std::pair<u32, u32>> words;
    while (!text.empty()) {
        const std::size_t comma = text.find(',');
        const std::string item{text.substr(0, comma)};
        text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
        const std::size_t colon = item.find(':');
        const u32 first =
            static_cast<u32>(std::strtoul(item.substr(0, colon).c_str(), nullptr, 16));
        const u32 second =
            colon == std::string::npos
                ? 0
                : static_cast<u32>(std::strtoul(item.substr(colon + 1).c_str(), nullptr, 16));
        words.emplace_back(first, second);
    }
    return words;
}

/// Trace points (Kernel::WaitTrace::ArmPoints) when `debug.azahar.trace_points` changes: "ADDR,..."
/// (hex), "w:ADDR,..." with the waits of the game's threads as well; empty takes them out and
/// writes trace-points.txt next to the frame dumps. A value already there when the app starts is
/// left alone.
void PollTracePointsRequest() {
    char value[PROP_VALUE_MAX]{};
    std::string request =
        __system_property_get("debug.azahar.trace_points", value) > 0 ? std::string{value} : "";
    static std::string last = request;
    if (request == last) {
        return;
    }
    last = request;
    auto& system = Core::System::GetInstance();
    if (!system.IsPoweredOn()) {
        return;
    }
    if (request.empty() || request == "0") {
        Kernel::WaitTrace::DisarmPoints(system);
        return;
    }
    const bool with_waits = request.starts_with("w:");
    if (with_waits) {
        request.erase(0, 2);
    }
    std::vector<VAddr> addresses;
    for (const auto& [address, unused] : ParseWords(request)) {
        addresses.push_back(address);
    }
    Kernel::WaitTrace::ArmPoints(system, addresses, with_waits, AppFilesDir());
}

/// A measuring aid: `debug.azahar.read_slope` = the ns per byte a RomFS read takes in place of the
/// default (FileSys::debug_romfs_ns_per_byte), 0 or empty for the default
void PollReadSlopeRequest() {
    char value[PROP_VALUE_MAX]{};
    const u32 slope = __system_property_get("debug.azahar.read_slope", value) > 0
                          ? static_cast<u32>(std::strtoul(value, nullptr, 10))
                          : 0;
    if (FileSys::debug_romfs_ns_per_byte.exchange(slope, std::memory_order_relaxed) != slope) {
        LOG_INFO(Frontend, "RomFS reads take {} ns per byte (0 = the default)", slope);
    }
}

/// Writes words into the game's memory when `debug.azahar.poke` changes ("ADDR:VALUE,...",
/// hex), for trying a patch on a running game: the recompiled code of each word is thrown away.
/// A value already there when the app starts is left alone (one from an earlier round would be
/// written into the next game as it starts)
void PollPokeRequest() {
    char value[PROP_VALUE_MAX]{};
    const std::string request =
        __system_property_get("debug.azahar.poke", value) > 0 ? std::string{value} : "";
    static std::string last = request;
    if (request == last) {
        return;
    }
    last = request;
    auto& system = Core::System::GetInstance();
    const auto process = system.IsPoweredOn() ? system.Kernel().GetCurrentProcess() : nullptr;
    if (request.empty() || !process) {
        return;
    }
    auto& memory = system.Memory();
    for (const auto& [address, word] : ParseWords(request)) {
        if (!memory.IsValidVirtualAddress(*process, address)) {
            LOG_WARNING(Frontend, "Poke {:08X}: not an address of the game", address);
            continue;
        }
        const u32 before = memory.Read32(*process, address);
        memory.Write32(*process, address, word);
        for (u32 core = 0; core < system.GetNumCores(); core++) {
            system.GetCore(core).InvalidateCacheRange(address, 4);
        }
        LOG_INFO(Frontend, "Poke {:08X}: {:08X} -> {:08X}", address, before, word);
    }
}

/// Writes of the game into a stretch logged with where they came from: `debug.azahar.watch` =
/// "ADDR:SIZE" (hex, the game's addresses), empty for none. See Memory::MemorySystem::SetDebugWatch.
void PollWatchRequest() {
    static std::string last;
    static VAddr watched_start = 0;
    static u32 watched_size = 0;
    char value[PROP_VALUE_MAX]{};
    const std::string request =
        __system_property_get("debug.azahar.watch", value) > 0 ? std::string{value} : "";
    if (request == last) {
        return;
    }
    last = request;
    auto& system = Core::System::GetInstance();
    const auto process = system.IsPoweredOn() ? system.Kernel().GetCurrentProcess() : nullptr;
    if (!process) {
        return;
    }
    auto& memory = system.Memory();
    if (watched_size != 0) {
        memory.UnregisterWatchpoint(*process, watched_start, watched_size);
        memory.SetDebugWatch(0, 0);
        watched_size = 0;
    }
    const auto colon = request.find(':');
    if (colon == std::string::npos) {
        return;
    }
    watched_start = static_cast<VAddr>(std::strtoul(request.substr(0, colon).c_str(), nullptr, 16));
    watched_size = static_cast<u32>(std::strtoul(request.substr(colon + 1).c_str(), nullptr, 16));
    if (watched_size == 0) {
        return;
    }
    memory.RegisterWatchpoint(*process, watched_start, watched_size);
    memory.SetDebugWatch(watched_start, watched_size);
    for (u32 core = 0; core < system.GetNumCores(); core++) {
        system.GetCore(core).InvalidateCacheRange(watched_start, watched_size);
    }
    LOG_INFO(Frontend, "Writes into {:08X}+{:X} are watched", watched_start, watched_size);
}

/// The words at some addresses in the log for a number of frames: `debug.azahar.peek` =
/// "COUNT:ADDR,ADDR,..." (hex)
void PollPeekRequest() {
    static std::string last;
    static u32 left = 0;
    static std::vector<u32> addresses;
    char value[PROP_VALUE_MAX]{};
    const std::string request =
        __system_property_get("debug.azahar.peek", value) > 0 ? std::string{value} : "";
    if (request != last) {
        last = request;
        addresses.clear();
        left = 0;
        const std::size_t colon = request.find(':');
        if (colon != std::string::npos) {
            left = static_cast<u32>(std::strtoul(request.substr(0, colon).c_str(), nullptr, 16));
            for (const auto& [address, unused] : ParseWords(request.substr(colon + 1))) {
                addresses.push_back(address);
            }
        }
    }
    auto& system = Core::System::GetInstance();
    const auto process = system.IsPoweredOn() ? system.Kernel().GetCurrentProcess() : nullptr;
    if (left == 0 || addresses.empty() || !process) {
        return;
    }
    left--;
    auto& memory = system.Memory();
    std::string text;
    for (const u32 address : addresses) {
        text += memory.IsValidVirtualAddress(*process, address)
                    ? fmt::format(" {:08X}={:08X}", address, memory.Read32(*process, address))
                    : fmt::format(" {:08X}=?", address);
    }
    LOG_INFO(Frontend, "Peek frame {}:{}", Common::Hitches::CurrentGameFrame(), text);
}

/// Writes a stretch of the game's memory to a file when `debug.azahar.memdump` changes
/// ("ADDR:SIZE" hex, and anything after a second colon as a label): mem-LABEL-ADDR.bin next to
/// the frame dumps, for finding what changes from frame to frame
void PollMemDumpRequest() {
    static std::string last;
    char value[PROP_VALUE_MAX]{};
    const std::string request =
        __system_property_get("debug.azahar.memdump", value) > 0 ? std::string{value} : "";
    if (request == last) {
        return;
    }
    last = request;
    auto& system = Core::System::GetInstance();
    const auto process = system.IsPoweredOn() ? system.Kernel().GetCurrentProcess() : nullptr;
    if (request.empty() || !process) {
        return;
    }
    if (request.starts_with("maps")) {
        // ("maps": the game's memory areas in the log, for finding its heaps)
        for (const auto& [base, area] : process->vm_manager.vma_map) {
            if (area.type != Kernel::VMAType::Free) {
                LOG_INFO(Frontend, "Memory area {:08X}+{:08X} state {} permissions {}", area.base,
                         area.size, static_cast<u32>(area.meminfo_state),
                         static_cast<u32>(area.permissions));
            }
        }
        return;
    }
    const std::size_t first = request.find(':');
    const std::size_t second = first == std::string::npos ? first : request.find(':', first + 1);
    if (first == std::string::npos) {
        return;
    }
    u32 address = static_cast<u32>(std::strtoul(request.substr(0, first).c_str(), nullptr, 16));
    u32 size = static_cast<u32>(
        std::strtoul(request.substr(first + 1, second - first - 1).c_str(), nullptr, 16));
    if (request.starts_with("data:") && process->codeset) {
        // ("data:0:LABEL": the game's data segment with its zeroed part, wherever it lies)
        address = static_cast<u32>(process->codeset->DataSegment().addr);
        size = process->codeset->DataSegment().size;
    }
    const std::string label = second == std::string::npos ? "" : request.substr(second + 1);
    std::vector<u8> bytes(size);
    auto& memory = system.Memory();
    for (u32 offset = 0; offset < size; offset += 4) {
        const u32 word = memory.IsValidVirtualAddress(*process, address + offset)
                             ? memory.Read32(*process, address + offset)
                             : 0;
        std::memcpy(bytes.data() + offset, &word, std::min<u32>(4, size - offset));
    }
    std::string package;
    if (std::FILE* file = std::fopen("/proc/self/cmdline", "r")) {
        char data[256]{};
        const std::size_t read = std::fread(data, 1, sizeof(data) - 1, file);
        std::fclose(file);
        package.assign(data, strnlen(data, read));
    }
    const std::string path =
        fmt::format("/sdcard/Android/data/{}/files/mem-{}-{:08X}.bin", package, label, address);
    if (std::FILE* const out = std::fopen(path.c_str(), "wb")) {
        std::fwrite(bytes.data(), 1, bytes.size(), out);
        std::fclose(out);
    }
    LOG_INFO(Frontend, "Memory {:08X}+{:X} written to {} at game frame {}, emulated tick {}",
             address, size, path, Common::Hitches::CurrentGameFrame(),
             system.CoreTiming().GetGlobalTicks());
}

/// Applies the settings anew when `debug.azahar.reapply` changes, as the app does on another
/// thread when one of them is changed while a game runs, the layout of the screens for one.
void PollReapplyRequest() {
    static int last_request = 0;
    char value[PROP_VALUE_MAX]{};
    const int request =
        __system_property_get("debug.azahar.reapply", value) > 0 ? std::atoi(value) : 0;
    if (request == last_request) {
        return;
    }
    last_request = request;
    if (request > 0) {
        LOG_INFO(Frontend, "Applying the settings anew on request");
        std::thread([] { Core::System::GetInstance().ApplySettings(); }).detach();
    }
}

/// Reads the settings files and applies them when `debug.azahar.reload_settings` changes, as the
/// app does after a setting was changed in its settings screen while a game runs
/// (NativeLibrary.reloadSettings): the files first, then the same applying, off the emulation
/// thread.
void PollReloadSettingsRequest() {
    static int last_request = 0;
    char value[PROP_VALUE_MAX]{};
    const int request =
        __system_property_get("debug.azahar.reload_settings", value) > 0 ? std::atoi(value) : 0;
    if (request == last_request) {
        return;
    }
    last_request = request;
    if (request > 0) {
        LOG_INFO(Frontend, "Reading the settings files and applying them on request");
        std::thread([] {
            auto& system = Core::System::GetInstance();
            u64 program_id{};
            if (system.IsPoweredOn()) {
                system.GetAppLoader().ReadProgramId(program_id);
            }
            Config config(program_id);
            system.ApplySettings();
            LOG_INFO(Frontend, "Settings files read and applied");
        }).detach();
    }
}

/// Switches the layout of the screens when `debug.azahar.layout` changes, between the single
/// screen and what it was, the way the app does it for a layout picked in game: on another
/// thread, the settings applied anew and the framebuffer layout updated.
void PollLayoutRequest() {
    static int last_request = 0;
    static Settings::LayoutOption other = Settings::LayoutOption::SingleScreen;
    char value[PROP_VALUE_MAX]{};
    const int request =
        __system_property_get("debug.azahar.layout", value) > 0 ? std::atoi(value) : 0;
    if (request == last_request) {
        return;
    }
    last_request = request;
    if (request <= 0) {
        return;
    }
    const Settings::LayoutOption current = Settings::values.layout_option.GetValue();
    if (current == other) {
        other = Settings::LayoutOption::LargeScreen;
    }
    LOG_INFO(Frontend, "Switching the screen layout from {} to {} on request",
             static_cast<u32>(current), static_cast<u32>(other));
    Settings::values.layout_option = std::exchange(other, current);
    std::thread([] {
        auto& system = Core::System::GetInstance();
        system.ApplySettings();
        if (system.IsPoweredOn()) {
            system.GPU().Renderer().UpdateCurrentFramebufferLayout(false);
        }
    }).detach();
}

/// Does what a game's start of a capture does with a camera that gives a picture of the user's
/// (the "image" kind, which a device without cameras gets for its own too), when
/// `debug.azahar.camera_pick` changes to a number above 0: such a camera is started and read
/// once, here on the emulation thread (made at the first such number, let go when the switch
/// goes back to 0, as a game keeps its cameras from the driver's start to its end). Where no
/// picture is chosen yet the system's chooser opens over the game and this thread waits for the
/// user, as in the game's call: for checking that every way out of the chooser lets the game
/// go on, and that a chooser left without a picture does not come again for the same camera.
void PollCameraPickRequest() {
    static int last_request = 0;
    static std::unique_ptr<Camera::CameraInterface> camera;
    char value[PROP_VALUE_MAX]{};
    const int request =
        __system_property_get("debug.azahar.camera_pick", value) > 0 ? std::atoi(value) : 0;
    if (request == last_request) {
        return;
    }
    last_request = request;
    if (request <= 0) {
        camera.reset();
        return;
    }
    LOG_INFO(Frontend, "Starting a capture from a picture of the user's on request");
    if (!camera) {
        camera = Camera::CreateCamera("image", "", Service::CAM::Flip::NoFlip);
        camera->SetFormat(Service::CAM::OutputFormat::YUV422);
        camera->SetResolution(Service::CAM::Resolution{640, 480, 0, 0, 639, 479});
    }
    camera->StartCapture();
    const std::vector<u16> frame = camera->ReceiveFrame();
    const bool black = std::ranges::all_of(frame, [](u16 pixel) { return pixel == 0x8000; });
    LOG_INFO(Frontend, "The capture gave a frame of {} pixels, {}; a picture is there: {}",
             frame.size(), black ? "all black" : "not all black", camera->IsPreviewAvailable());
}
#endif

} // Anonymous namespace

void EmuWindow_Android::ReportFrameWork() {
    if (is_secondary) {
        return;
    }
    KeepOffSlowCores();
#ifdef CITRA_ENABLE_TRACE_MARKERS
    PollLoadStateRequest();
    PollSaveStateRequest();
    PollBlockDumpRequest();
    PollWaitTraceRequest();
    PollTracePointsRequest();
    PollReadSlopeRequest();
    PollPokeRequest();
    PollWatchRequest();
    PollPeekRequest();
    PollMemDumpRequest();
    PollReapplyRequest();
    PollReloadSettingsRequest();
    PollLayoutRequest();
    PollCameraPickRequest();
#endif
    auto& system = Core::System::GetInstance();
    if (!system.perf_stats) {
        return;
    }

    // The way the emulator works causes Android to see the thread do a big
    // CPU burst followed by a sleep (due to the frame limiter). This makes
    // the OS see the thread sleeping for a long time, and puts it on slow
    // cores with reduced frequency, then when the next burst happens it
    // may do so in the slow core.
    // To prevent this we hint the OS that we are targetting half of what
    // the current frame time took so that it puts us in the beefy cores.
    constexpr double TARGET_RATIO = 0.5;

    const double frame_limit = Settings::GetFrameLimit();
    const double speed = frame_limit > 0 ? frame_limit / 100.0 : 1.0;
    const std::chrono::duration<double> frame_time{1.0 / (SCREEN_REFRESH_RATE * speed)};
    const auto target =
        std::chrono::duration_cast<std::chrono::nanoseconds>(frame_time * TARGET_RATIO);
    if (!performance_hint) {
        performance_hint = std::make_unique<PerformanceHintSession>(target);
    }
    // The GPU's time goes with the work where the system takes it, for the system to give the
    // GPU the clock a frame needs (it otherwise goes by the GPU's load alone). Asked of the
    // renderer every time: loading a save state makes a new one, which did not measure it.
    if (performance_hint->ReportsGpuTime()) {
        system.GPU().Renderer().WantGpuTime(true);
    }
    auto actual_work = system.perf_stats->GetLastSystemFrameTime();
    if (const s64 ra_floor_us = system.GetRunAheadAdpfWorkFloorUs(); ra_floor_us > 0) [[unlikely]] {
        actual_work = std::max(actual_work, std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::microseconds{ra_floor_us}));
    }
    performance_hint->ReportWork(actual_work, target,
                                 system.GPU().Renderer().LastVBlankGpuTime());
}

void EmuWindow_Android::OnFramebufferSizeChanged() {
    const bool is_portrait_mode = (AndroidUtils::IsPortraitMode() && !is_secondary);
    UpdateCurrentFramebufferLayout(window_width, window_height, is_portrait_mode);
}

EmuWindow_Android::EmuWindow_Android(ANativeWindow* surface, bool is_secondary)
    : EmuWindow{is_secondary}, host_window(surface) {
    LOG_DEBUG(Frontend, "Initializing EmuWindow_Android");
    if (!surface) {
        LOG_CRITICAL(Frontend, "surface is nullptr");
        return;
    }

    window_width = ANativeWindow_getWidth(surface);
    window_height = ANativeWindow_getHeight(surface);
}

EmuWindow_Android::~EmuWindow_Android() {
    DestroyWindowSurface();
    DestroyContext();
}

void EmuWindow_Android::MakeCurrent() {
    core_context->MakeCurrent();
}

void EmuWindow_Android::DoneCurrent() {
    core_context->DoneCurrent();
}
