// Copyright 2014-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <boost/optional.hpp>
#include <boost/serialization/version.hpp>
#include "common/common_types.h"
#include "common/thread.h"
#include "common/vector_math.h"
#include "core/arm/arm_interface.h"
#include "core/cheats/cheats.h"
#include "core/hle/service/apt/applet_manager.h"
#include "core/hle/service/plgldr/plgldr.h"
#include "core/movie.h"
#include "core/perf_stats.h"
#include "core/run_ahead_controller.h"

namespace Frontend {
class EmuWindow;
class ImageInterface;
class MiiSelector;
class SoftwareKeyboard;
} // namespace Frontend

namespace Memory {
class MemorySystem;
}

namespace AudioCore {
class DspInterface;
}

namespace Core::RPC {
class Server;
}

namespace Service {
namespace SM {
class ServiceManager;
}
namespace FS {
class ArchiveManager;
}
} // namespace Service

namespace Kernel {
class KernelSystem;
class Process;
struct New3dsHwCapabilities;
enum class MemoryMode : u8;
} // namespace Kernel

namespace VideoDumper {
class Backend;
}

namespace VideoCore {
class CustomTexManager;
class GPU;
} // namespace VideoCore

namespace Pica {
class DebugContext;
}

namespace Loader {
class AppLoader;
}

namespace Core {

class AheadTranslation;
class ARM_Interface;
class JitCodeCache;
class ExclusiveMonitor;
class Timing;
namespace NCE {
class Session;
}

class System {
public:
    /**
     * Gets the instance of the System singleton class.
     * @returns Reference to the instance of the System singleton class.
     */
    [[nodiscard]] static System& GetInstance() {
        return s_instance;
    }

    /// Enumeration representing the return values of the System Initialize and Load process.
    enum class ResultStatus : u32 {
        Success,                    ///< Succeeded
        ErrorNotInitialized,        ///< Error trying to use core prior to initialization
        ErrorGetLoader,             ///< Error finding the correct application loader
        ErrorSystemMode,            ///< Error determining the system mode
        ErrorLoader,                ///< Error loading the specified application
        ErrorLoader_ErrorEncrypted, ///< Error loading the specified application due to encryption
        ErrorLoader_ErrorInvalidFormat, ///< Error loading the specified application due to an
                                        /// invalid format
        ErrorLoader_ErrorGbaTitle, ///< Error loading the specified application as it is GBA Virtual
                                   ///< Console
        ErrorLoader_ErrorPatches,  ///< Generic error while loading patches for an application
        ErrorLoader_ErrorPatchesInvalidTitle, ///< A patch was loaded for the incorrect application
        ErrorSystemFiles,                     ///< Error in finding system files
        ErrorSavestate,                       ///< Error saving or loading
        ErrorArticDisconnected,               ///< Error when artic base disconnects
        ErrorN3DSApplication,        ///< Error launching New 3DS application in Old 3DS mode
        ErrorCoreExceptionRaised,    ///< The CPU emulation raised an exception
        ErrorSavestateBuildMismatch, ///< Tried to load savestate from a different Azahar version
        ShutdownRequested,           ///< Emulated program requested a system shutdown
        ErrorShaderCacheCrash,       ///< The emulator crashed the last time it built the disk
                                     ///< shader cache
        ErrorUnknown                 ///< Any other error
    };

    explicit System();
    ~System();

    /**
     * Run the core CPU loop
     * This function runs the core for the specified number of CPU instructions before trying to
     * update hardware. This is much faster than SingleStep (and should be equivalent), as the CPU
     * is not required to do a full dispatch with each instruction. NOTE: the number of instructions
     * requested is not guaranteed to run, as this will be interrupted preemptively if a hardware
     * update is requested (e.g. on a thread switch).
     * @param tight_loop If false, the CPU single-steps.
     * @return Result status, indicating whethor or not the operation succeeded.
     */
    [[nodiscard]] ResultStatus RunLoop(bool tight_loop = true);

    /**
     * Runs one pass of all the work that must happen on the emulation thread outside of guest
     * execution (such as GDB or scripting requests). Called by RunLoop between slices and from
     * the frame limiter.
     */
    void ProcessPendingWork();

    /**
     * Runs ProcessPendingWork until the deadline, sleeping in between until either the deadline
     * passes or NotifyPendingWork is called. The frame limiter calls this instead of sleeping.
     * Must be called from the emulation thread.
     */
    void ProcessPendingWorkUntil(std::chrono::steady_clock::time_point deadline);

    /**
     * Wakes up the emulation thread if it is waiting in ProcessPendingWorkUntil, so that newly
     * queued work is processed right away. This function is thread safe.
     */
    void NotifyPendingWork();

    /**
     * Step the CPU one instruction
     * @return Result status, indicating whethor or not the operation succeeded.
     */
    [[nodiscard]] ResultStatus SingleStep();

    /// Shutdown the emulated system.
    void Shutdown(bool is_deserializing = false);

    /// Shutdown and then load again
    void Reset();

    enum class Signal : u32 { None, Shutdown, Reset, Save, Load };

    bool SendSignal(Signal signal, u32 param = 0);

    /// Request reset of the system
    void RequestReset(const std::string& chainload = "", std::optional<u8> mem_mode = {}) {
        m_chainloadpath = chainload;
        m_mem_mode = mem_mode;
        SendSignal(Signal::Reset);
    }

    /// Request shutdown of the system
    void RequestShutdown() {
        SendSignal(Signal::Shutdown);
    }

    /**
     * Load an executable application.
     * @param emu_window Reference to the host-system window used for video output and keyboard
     *                   input.
     * @param filepath String path to the executable application to load on the host file system.
     * @returns ResultStatus code, indicating if the operation succeeded.
     */
    [[nodiscard]] ResultStatus Load(Frontend::EmuWindow& emu_window, const std::string& filepath,
                                    Frontend::EmuWindow* secondary_window = {});

    /**
     * Indicates if the emulated system is powered on (all subsystems initialized and able to run an
     * application).
     * @returns True if the emulated system is powered on, otherwise false.
     */
    [[nodiscard]] bool IsPoweredOn() const {
        return is_powered_on;
    }

    /// Prepare the core emulation for a reschedule
    void PrepareReschedule();

    [[nodiscard]] PerfStats::Results GetAndResetPerfStats();

    void ReportArticTraffic(u32 bytes) {
        if (perf_stats) {
            perf_stats->AddArticBaseTraffic(bytes);
        }
    }

    void ReportPerfArticEvent(PerfStats::PerfArticEventBits event, bool set) {
        if (perf_stats) {
            perf_stats->ReportPerfArticEvent(event, set);
        }
    }

    [[nodiscard]] PerfStats::Results GetLastPerfStats();

    /// How many times longer than it should the emulation takes for a frame lately. Called
    /// by the emulated sound hardware each time it produces sound, to do so that much more
    /// often when it is to keep up with real time.
    double GetStableFrameTimeScale();

    /// Whether sound is to be produced in step with real time rather than with emulated time,
    /// so that it keeps its speed when the game does not
    bool IsAudioRealtime() const;

    /// How fast sound is being produced, relative to real time
    double GetAudioProductionSpeed() const;

    /**
     * Gets a reference to the emulated CPU.
     * @returns A reference to the emulated CPU.
     */

    [[nodiscard]] ARM_Interface& GetRunningCore() {
        return *running_core;
    };

    /**
     * Gets a reference to the emulated CPU.
     * @param core_id The id of the core requested.
     * @returns A reference to the emulated CPU.
     */

    [[nodiscard]] ARM_Interface& GetCore(u32 core_id) {
        return *cpu_cores[core_id];
    };

    [[nodiscard]] const ARM_Interface& GetCore(u32 core_id) const {
        return *cpu_cores[core_id];
    };

    [[nodiscard]] u32 GetNumCores() const {
        return static_cast<u32>(cpu_cores.size());
    }

    void InvalidateCacheRange(u32 start_address, std::size_t length) {
        for (const auto& cpu : cpu_cores) {
            cpu->InvalidateCacheRange(start_address, length);
        }
    }

    /**
     * Gets a reference to the emulated DSP.
     * @returns A reference to the emulated DSP.
     */
    [[nodiscard]] AudioCore::DspInterface& DSP() {
        return *dsp_core;
    }

    [[nodiscard]] VideoCore::GPU& GPU();

    /**
     * Gets a reference to the service manager.
     * @returns A reference to the service manager.
     */
    [[nodiscard]] Service::SM::ServiceManager& ServiceManager();

    /**
     * Gets a const reference to the service manager.
     * @returns A const reference to the service manager.
     */
    [[nodiscard]] const Service::SM::ServiceManager& ServiceManager() const;

    /// Gets a reference to the archive manager
    [[nodiscard]] Service::FS::ArchiveManager& ArchiveManager();

    /// Gets a const reference to the archive manager
    [[nodiscard]] const Service::FS::ArchiveManager& ArchiveManager() const;

    /// Gets a reference to the kernel
    [[nodiscard]] Kernel::KernelSystem& Kernel();

    /// Gets a const reference to the kernel
    [[nodiscard]] const Kernel::KernelSystem& Kernel() const;

    /// Get kernel is running
    [[nodiscard]] bool KernelRunning();

    /// Gets a reference to the timing system
    [[nodiscard]] Timing& CoreTiming();

    /// Gets a const reference to the timing system
    [[nodiscard]] const Timing& CoreTiming() const;

    /// Gets a reference to the memory system
    [[nodiscard]] Memory::MemorySystem& Memory();

    /// Gets a const reference to the memory system
    [[nodiscard]] const Memory::MemorySystem& Memory() const;

    /// Gets a reference to the cheat engine
    [[nodiscard]] Cheats::CheatEngine& CheatEngine();

    /// Gets a const reference to the cheat engine
    [[nodiscard]] const Cheats::CheatEngine& CheatEngine() const;

    /// Gets a reference to the custom texture cache system
    [[nodiscard]] VideoCore::CustomTexManager& CustomTexManager();

    /// Gets a const reference to the custom texture cache system
    [[nodiscard]] const VideoCore::CustomTexManager& CustomTexManager() const;

    /// Gets a reference to the movie recorder
    [[nodiscard]] Core::Movie& Movie();

    /// Gets a const reference to the movie recorder
    [[nodiscard]] const Core::Movie& Movie() const;

    /// Video Dumper interface

    void RegisterVideoDumper(std::shared_ptr<VideoDumper::Backend> video_dumper);

    [[nodiscard]] std::shared_ptr<VideoDumper::Backend> GetVideoDumper() const {
        return video_dumper;
    }

    std::unique_ptr<PerfStats> perf_stats;
    FrameLimiter frame_limiter;

    /// What GetStableFrameTimeScale() last returned, and when
    std::atomic<double> audio_time_scale{1.0};
    std::chrono::steady_clock::time_point audio_time_scale_updated{};

    /// The code the recompiler produced for the running title, where that is kept
    [[nodiscard]] JitCodeCache* GetJitCodeCache() const {
        return jit_code_cache.get();
    }

    /// What translates the running title's code before it is asked for, if there is one
    [[nodiscard]] AheadTranslation* GetAheadTranslation() const {
        return ahead_translation.get();
    }

    void SetStatus(ResultStatus new_status, const char* details = nullptr) {
        status = new_status;
        if (details) {
            status_details = details;
        }
    }

    [[nodiscard]] ResultStatus GetStatus() const {
        return status;
    }

    [[nodiscard]] const std::string& GetStatusDetails() const {
        return status_details;
    }

    [[nodiscard]] Loader::AppLoader& GetAppLoader() const {
        return *app_loader;
    }

    /// Frontend Applets

    void RegisterMiiSelector(std::shared_ptr<Frontend::MiiSelector> mii_selector);

    void RegisterSoftwareKeyboard(std::shared_ptr<Frontend::SoftwareKeyboard> swkbd);

    [[nodiscard]] std::shared_ptr<Frontend::MiiSelector> GetMiiSelector() const {
        return registered_mii_selector;
    }

    [[nodiscard]] std::shared_ptr<Frontend::SoftwareKeyboard> GetSoftwareKeyboard() const {
        return registered_swkbd;
    }

    /// Image interface

    void RegisterImageInterface(std::shared_ptr<Frontend::ImageInterface> image_interface);

    [[nodiscard]] std::shared_ptr<Frontend::ImageInterface> GetImageInterface() const {
        return registered_image_interface;
    }

    /// Function for checking OS microphone permissions.
    void RegisterMicPermissionCheck(const std::function<bool()>& permission_func) {
        mic_permission_func = permission_func;
    }

    /// Fires the callback when System::Init() is called. Called with
    /// true when initialization starts, and with false once its done.
    void RegisterOnInitCallback(const std::function<void(bool)>& init_callback) {
        on_init_callback = init_callback;
    }

    /// Has Load() leave the custom textures of the title unlooked for: the frontend does it
    /// itself with FindCustomTextures() once Load() has returned. Looking for them lists the
    /// whole texture pack, which takes seconds where the files are reached through a storage
    /// service (7.6 s for 6763 files on Android), and a frontend may hold a lock around Load()
    /// that its user interface waits for.
    void LeaveCustomTexturesToFrontend() {
        custom_textures_left_to_frontend = true;
    }
    /// Looks for the custom textures of the title, if they are in use
    void FindCustomTextures();

    [[nodiscard]] bool HasMicPermission() {
        return !mic_permission_func || mic_permission_granted ||
               (mic_permission_granted = mic_permission_func());
    }

    enum class SaveStateStatus {
        NONE,
        LOADING,
        SAVING,
    };

    SaveStateStatus GetSaveStateStatus() {
        return save_state_status;
    }

    void SaveState(u32 slot) const;

    void LoadState(u32 slot);

    std::vector<u8> SaveStateBuffer() const;

    bool LoadStateBuffer(std::vector<u8> buffer);

    /// Applies any changes to settings to this core instance.
    void ApplySettings();

    void RegisterAppLoaderEarly(std::unique_ptr<Loader::AppLoader>& loader);

    void InsertCartridge(const std::string& path);

    void EjectCartridge();

    const std::string& GetCartridge() const {
        return inserted_cartridge;
    }

    bool IsInitialSetup();

    // This returns the 3DS notification LED RGB value.
    // Keep in mind this is used as a PWM duty cycle on real HW,
    // so the percieved LED brightness is not linear.
    const Common::Vec3<u8>& GetInfoLEDColor() const {
        return info_led_color;
    }

    void SetInfoLEDColor(const Common::Vec3<u8>& color) {
        if (color == info_led_color)
            return;

        info_led_color = color;
        if (info_led_color_changed) {
            info_led_color_changed();
        }
    }

    /// The frontend loads the settings of a title the HOME Menu is about to start: called with
    /// its title ID and media type before its process is made. False if the frontend starts the
    /// title on its own instead, as it needs settings that only a new emulation can take.
    void RegisterApplicationStarting(const std::function<bool(u64, u8)>& func) {
        application_starting_func = func;
    }

    /// Runs the cheats and uses the custom textures of the process that took the GPU, where it is
    /// an application or the program booted (the HOME Menu): a game started from the HOME Menu
    /// has its own, and the HOME Menu has its own again when it is gone back to
    void FollowTitle(const Kernel::Process& process);

    bool NoteApplicationStarting(u64 title_id, u8 media_type) {
        return !application_starting_func || application_starting_func(title_id, media_type);
    }

    void RegisterInfoLEDColorChanged(const std::function<void()>& func) {
        info_led_color_changed = func;
    }

    void SetDebugNextProcessFlag() {
        debug_next_process = true;
    }

    bool GetDebugNextProcessFlag() {
        return debug_next_process;
    }

    void ClearDebugNextProcessFlag() {
        debug_next_process = false;
    }

    void DebugUnscheduleAllThreadsFromFrontend(bool unschedule);

    void SetGDBPortOverride(int port) {
        override_gdb_port = port;
    }

    void RegisterCoreLoopThreadId() {
        core_loop_thread_id = std::this_thread::get_id();
    }

    std::thread::id GetCoreLoopThreadId() {
        return core_loop_thread_id;
    }

    /// Called by GPU::VBlankCallback at the end of each emulated VBlank period.
    void NoteRunAheadFrameBoundary() {
        run_ahead.NoteFrameBoundary();
    }

    /// True while executing a speculative Run-Ahead frame (side effects like disk writes or
    /// VMA remaps must defer/abort speculation rather than committing irreversible state).
    bool IsRunAheadSpeculating() const {
        return run_ahead.IsSpeculating();
    }

    /// True whenever Run-Ahead is actively engaged (speculating or replaying canonical).
    bool IsRunAheadActive() const {
        return run_ahead.IsActive();
    }

    /// Marks the active speculative Run-Ahead frame as aborted so the frame boundary forces a
    /// clean rollback and canonical re-execution.
    void NoteRunAheadSpeculationAbort() {
        run_ahead.NoteSpeculationAbort();
    }

    /// Signals that a process VMA / page table was mutated during a Run-Ahead speculative frame,
    /// requesting both speculation abort and full VMA + page-table restoration on rollback.
    void NoteRunAheadVmaMutation() {
        run_ahead.NoteVmaMutation();
    }

    /// Recommended ADPF work-duration floor in microseconds for Run-Ahead >= 2f (0 when off/idle).
    [[nodiscard]] s64 GetRunAheadAdpfWorkFloorUs() const noexcept {
        return run_ahead.AdpfWorkFloorUs();
    }

private:
    /**
     * Initialize the emulated system.
     * @param emu_window Reference to the host-system window used for video output and keyboard
     *                   input.
     * @param system_mode The system mode.
     * @return ResultStatus code, indicating if the operation succeeded.
     */
    [[nodiscard]] ResultStatus Init(Frontend::EmuWindow& emu_window,
                                    Frontend::EmuWindow* secondary_window,
                                    Kernel::MemoryMode memory_mode, u32 num_cores);

    /// Reschedule the core emulation
    void Reschedule();

    /// Registers the bundle being run, if any, and scans the installed titles in AM. Done at boot
    /// and after a savestate load, which creates AM again.
    void LoadAMTitles();

    /// AppLoader used to load the current executing application
    std::unique_ptr<Loader::AppLoader> app_loader;

    // Temporary app loader passed from frontend
    std::unique_ptr<Loader::AppLoader> early_app_loader;

    /// Path for current inserted cartridge
    std::string inserted_cartridge;

    /// ARM11 CPU core
    /// Declared before the cores, which use it for as long as they exist
    std::unique_ptr<JitCodeCache> jit_code_cache;
    /// (Shared for its type to be unknown here: there is none but on one kind of host)
    std::shared_ptr<AheadTranslation> ahead_translation;
    /// Native code execution's runner, where the game's code runs natively (Core::ARM_Native).
    /// Declared before the cores, which use it. (Shared for the same reason.)
    std::shared_ptr<NCE::Session> nce_session;
    /// How far a core may be behind the others, in ticks, before it is run alone to catch up
    /// (RunLoop). The JIT overshoots a slice by a few ticks. Code run natively is timed by the
    /// host's clock and ends a slice some microseconds late.
    static constexpr long JIT_SYNC_SLACK_TICKS = 100;
    static constexpr long NATIVE_SYNC_SLACK_TICKS = 100;
    s64 sync_slack_ticks = JIT_SYNC_SLACK_TICKS;
    /// The least slice a round of all cores is given where the game's code runs natively, in
    /// ticks (RunLoop); 0: whatever the next event of any core leaves
    static constexpr long NATIVE_LEAST_ROUND_TICKS = 0;
    s64 least_round_ticks = 0;
    /// Whether the runner's thread is told of the frame limiter's waits, to sleep through them
    /// (a profiling build's test: its processor then idles deeply, and is slower when it wakes)
    bool nce_naps = false;
    std::vector<std::shared_ptr<ARM_Interface>> cpu_cores;
    ARM_Interface* running_core = nullptr;

    /// DSP core
    std::unique_ptr<AudioCore::DspInterface> dsp_core;

    /// When true, signals that a reschedule should happen
    bool curr_core_reschedule_pending{};

    std::unique_ptr<VideoCore::GPU> gpu;

    /// Service manager
    std::unique_ptr<Service::SM::ServiceManager> service_manager;

    /// Frontend applets
    std::shared_ptr<Frontend::MiiSelector> registered_mii_selector;
    std::shared_ptr<Frontend::SoftwareKeyboard> registered_swkbd;

    /// Movie recorder
    Core::Movie movie;

    /// Cheats manager
    Cheats::CheatEngine cheat_engine;

    /// Video dumper backend
    std::shared_ptr<VideoDumper::Backend> video_dumper;

    /// Custom texture cache system
    std::unique_ptr<VideoCore::CustomTexManager> custom_tex_manager;
    bool custom_textures_left_to_frontend{};

    /// Image interface
    std::shared_ptr<Frontend::ImageInterface> registered_image_interface;

#ifdef ENABLE_SCRIPTING
    /// RPC Server for scripting support
    std::unique_ptr<RPC::Server> rpc_server;
#endif

    std::unique_ptr<Service::FS::ArchiveManager> archive_manager;

    std::unique_ptr<Memory::MemorySystem> memory;
    std::unique_ptr<Kernel::KernelSystem> kernel;
    std::unique_ptr<Timing> timing;

    std::unique_ptr<Core::ExclusiveMonitor> exclusive_monitor;

private:
    static System s_instance;

    Common::Event pending_work_event;

    std::atomic_bool is_powered_on{};

    SaveStateStatus save_state_status = SaveStateStatus::NONE;
    SaveStateStatus save_state_request_status = SaveStateStatus::NONE;
    u32 save_state_slot = 0;
    std::chrono::steady_clock::time_point save_state_request_time{};

    ResultStatus status = ResultStatus::Success;
    std::string status_details = "";
    /// Saved variables for reset
    Frontend::EmuWindow* m_emu_window;
    Frontend::EmuWindow* m_secondary_window;
    std::string m_filepath;
    std::string m_chainloadpath;
    std::optional<u8> m_mem_mode;
    u64 title_id;
    /// The title FollowTitle last followed
    u64 followed_title_id = 0;

    std::atomic<bool> has_pending_signal{false};
    std::mutex signal_mutex;
    Signal current_signal{Signal::None};
    u32 signal_param{};

    std::function<bool()> mic_permission_func;
    bool mic_permission_granted = false;

    std::function<void(bool)> on_init_callback;
    std::function<bool(u64, u8)> application_starting_func;

    boost::optional<Service::APT::DeliverArg> restore_deliver_arg;
    boost::optional<Service::APT::SysMenuArg> restore_sys_menu_arg;
    boost::optional<Service::PLGLDR::PLG_LDR::PluginLoaderContext> restore_plugin_context;
    std::unique_ptr<IPCDebugger::Recorder> restore_ipc_recorder;
    std::vector<u8> restore_wireless_reboot_info;

    std::vector<u64> lle_modules;

    Common::Vec3<u8> info_led_color;
    std::function<void()> info_led_color_changed;

    bool debug_next_process;
    int override_gdb_port = -1;

    std::thread::id core_loop_thread_id{};

    friend class RunAheadController;
    RunAheadController run_ahead;

    friend class boost::serialization::access;
    template <typename Archive>
    void serialize(Archive& ar, const unsigned int file_version);
};

[[nodiscard]] inline ARM_Interface& GetRunningCore() {
    return System::GetInstance().GetRunningCore();
}

[[nodiscard]] inline ARM_Interface& GetCore(u32 core_id) {
    return System::GetInstance().GetCore(core_id);
}

[[nodiscard]] inline u32 GetNumCores() {
    return System::GetInstance().GetNumCores();
}

} // namespace Core

BOOST_CLASS_VERSION(Core::System, 1)
