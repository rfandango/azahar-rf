// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include "common/hitch_tracker.h"
#include "common/logging/log.h"
#include "common/settings.h"
#include "common/thread.h"
#include "common/trace_markers.h"
#include "video_core/frame_pacer.h"
#include "video_core/heuristics/front_buffer_pacing_policy.h"
#include "video_core/renderer_vulkan/vk_front_buffer.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

#ifdef ANDROID
#include <android/choreographer.h>
#include <android/hardware_buffer.h>
#include <android/looper.h>
#include <android/native_window.h>
#include <android/surface_control.h>
#include <dlfcn.h>
#include <errno.h>
#include <linux/sync_file.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan_android.h>
#endif

namespace Vulkan {

namespace {

std::atomic<f32> g_primary_active_refresh_hz{0.0f};
std::atomic<f32> g_primary_max_supported_refresh_hz{0.0f};
std::atomic<f32> g_secondary_active_refresh_hz{0.0f};
std::atomic<f32> g_secondary_max_supported_refresh_hz{0.0f};

#ifdef ANDROID
constexpr u64 FRONT_BUFFER_AHB_USAGE_BIT = 1ULL << 32; // AHARDWAREBUFFER_USAGE_FRONT_BUFFER

struct AndroidFrontApi {
    void* lib{};
    int (*is_supported_ahb)(const AHardwareBuffer_Desc*){};
    int (*alloc_ahb)(const AHardwareBuffer_Desc*, AHardwareBuffer**){};
    void (*rel_ahb)(AHardwareBuffer*){};
    void (*desc_ahb)(const AHardwareBuffer*, AHardwareBuffer_Desc*){};
    int (*lock_ahb)(AHardwareBuffer*, uint64_t, int32_t, const ARect*, void**){};
    int (*unlock_ahb)(AHardwareBuffer*, int32_t*){};
    int32_t (*win_w)(ANativeWindow*){};
    int32_t (*win_h)(ANativeWindow*){};
    ASurfaceControl* (*create_sc)(ANativeWindow*, const char*){};
    void (*rel_sc)(ASurfaceControl*){};
    ASurfaceTransaction* (*tx_create)(){};
    void (*tx_delete)(ASurfaceTransaction*){};
    void (*tx_apply)(ASurfaceTransaction*){};
    void (*tx_vis)(ASurfaceTransaction*, ASurfaceControl*, enum ASurfaceTransactionVisibility){};
    void (*tx_reparent)(ASurfaceTransaction*, ASurfaceControl*, ASurfaceControl*){};
    void (*tx_z)(ASurfaceTransaction*, ASurfaceControl*, int32_t){};
    void (*tx_buf)(ASurfaceTransaction*, ASurfaceControl*, AHardwareBuffer*, int){};
    void (*tx_transp)(ASurfaceTransaction*, ASurfaceControl*,
                      enum ASurfaceTransactionTransparency){};
    void (*tx_geom)(ASurfaceTransaction*, ASurfaceControl*, const ARect&, const ARect&, int32_t){};
    void (*tx_damage)(ASurfaceTransaction*, ASurfaceControl*, const ARect*, uint32_t){};
    void (*tx_on_complete)(ASurfaceTransaction*, void*, ASurfaceTransaction_OnComplete){};
    int (*stats_prev_rel_fd)(ASurfaceTransactionStats*, ASurfaceControl*){};

    ALooper* (*looper_prepare)(int){};
    int (*looper_poll_once)(int, int*, int*, void**){};
    void (*looper_wake)(ALooper*){};
    AChoreographer* (*chor_get)(){};
    void (*chor_post_vsync)(AChoreographer*, AChoreographer_vsyncCallback, void*){};
    void (*chor_reg_rr)(AChoreographer*, AChoreographer_refreshRateCallback, void*){};
    void (*chor_unreg_rr)(AChoreographer*, AChoreographer_refreshRateCallback, void*){};
    int64_t (*chor_get_frame_time)(const AChoreographerFrameCallbackData*){};
    size_t (*chor_get_pref_idx)(const AChoreographerFrameCallbackData*){};
    int64_t (*chor_get_exp_pres)(const AChoreographerFrameCallbackData*, size_t){};

    bool core_loaded = false;
    bool vsync_loaded = false;
    bool secondary_loaded = false;
    bool front_ahb_supported = false;
    bool front_cpu_ahb_supported = false;
};

const AndroidFrontApi& GetAndroidFrontApi() {
    static const AndroidFrontApi api = [] {
        AndroidFrontApi a{};
        a.lib = dlopen("libandroid.so", RTLD_NOW);
        if (!a.lib) {
            return a;
        }
        auto load = [&]<typename Fn>(Fn& out, const char* sym) {
            out = reinterpret_cast<Fn>(dlsym(a.lib, sym));
        };
        load(a.is_supported_ahb, "AHardwareBuffer_isSupported");
        load(a.alloc_ahb, "AHardwareBuffer_allocate");
        load(a.rel_ahb, "AHardwareBuffer_release");
        load(a.desc_ahb, "AHardwareBuffer_describe");
        load(a.lock_ahb, "AHardwareBuffer_lock");
        load(a.unlock_ahb, "AHardwareBuffer_unlock");
        load(a.win_w, "ANativeWindow_getWidth");
        load(a.win_h, "ANativeWindow_getHeight");
        load(a.create_sc, "ASurfaceControl_createFromWindow");
        load(a.rel_sc, "ASurfaceControl_release");
        load(a.tx_create, "ASurfaceTransaction_create");
        load(a.tx_delete, "ASurfaceTransaction_delete");
        load(a.tx_apply, "ASurfaceTransaction_apply");
        load(a.tx_vis, "ASurfaceTransaction_setVisibility");
        load(a.tx_reparent, "ASurfaceTransaction_reparent");
        load(a.tx_z, "ASurfaceTransaction_setZOrder");
        load(a.tx_buf, "ASurfaceTransaction_setBuffer");
        load(a.tx_transp, "ASurfaceTransaction_setBufferTransparency");
        load(a.tx_geom, "ASurfaceTransaction_setGeometry");
        load(a.tx_damage, "ASurfaceTransaction_setDamageRegion");
        load(a.tx_on_complete, "ASurfaceTransaction_setOnComplete");
        load(a.stats_prev_rel_fd, "ASurfaceTransactionStats_getPreviousReleaseFenceFd");

        load(a.looper_prepare, "ALooper_prepare");
        load(a.looper_poll_once, "ALooper_pollOnce");
        load(a.looper_wake, "ALooper_wake");
        load(a.chor_get, "AChoreographer_getInstance");
        load(a.chor_post_vsync, "AChoreographer_postVsyncCallback");
        load(a.chor_reg_rr, "AChoreographer_registerRefreshRateCallback");
        load(a.chor_unreg_rr, "AChoreographer_unregisterRefreshRateCallback");
        load(a.chor_get_frame_time, "AChoreographerFrameCallbackData_getFrameTimeNanos");
        load(a.chor_get_pref_idx,
             "AChoreographerFrameCallbackData_getPreferredFrameTimelineIndex");
        load(a.chor_get_exp_pres,
             "AChoreographerFrameCallbackData_getFrameTimelineExpectedPresentationTimeNanos");

        a.core_loaded = a.alloc_ahb && a.rel_ahb && a.win_w && a.win_h && a.create_sc && a.rel_sc &&
                        a.tx_create && a.tx_delete && a.tx_apply && a.tx_vis && a.tx_z &&
                        a.tx_buf && a.tx_transp && a.tx_geom;
        a.vsync_loaded =
            a.looper_prepare && a.looper_poll_once && a.looper_wake && a.chor_get &&
            a.chor_post_vsync &&
            ((a.chor_get_pref_idx && a.chor_get_exp_pres) || a.chor_get_frame_time);
        a.secondary_loaded = a.core_loaded && a.desc_ahb && a.lock_ahb && a.unlock_ahb &&
                             a.tx_on_complete && a.stats_prev_rel_fd;

        if (a.core_loaded && a.is_supported_ahb) {
            if (a.vsync_loaded) {
                AHardwareBuffer_Desc desc{};
                desc.width = 256;
                desc.height = 256;
                desc.layers = 1;
                desc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
                desc.usage = AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER |
                             AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
                             AHARDWAREBUFFER_USAGE_COMPOSER_OVERLAY | FRONT_BUFFER_AHB_USAGE_BIT;
                a.front_ahb_supported = a.is_supported_ahb(&desc) != 0;
            }
            if (a.secondary_loaded) {
                AHardwareBuffer_Desc cpu_desc{};
                cpu_desc.width = 256;
                cpu_desc.height = 256;
                cpu_desc.layers = 1;
                cpu_desc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
                cpu_desc.usage = AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                                 AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
                                 AHARDWAREBUFFER_USAGE_COMPOSER_OVERLAY |
                                 FRONT_BUFFER_AHB_USAGE_BIT;
                a.front_cpu_ahb_supported = a.is_supported_ahb(&cpu_desc) != 0;
            }
        }
        return a;
    }();
    return api;
}

s64 MonotonicNowNs() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<s64>(ts.tv_sec) * 1'000'000'000LL + static_cast<s64>(ts.tv_nsec);
}

void SleepUntilMonotonicNs(s64 target_ns) {
    struct timespec ts{};
    ts.tv_sec = static_cast<time_t>(target_ns / 1'000'000'000LL);
    ts.tv_nsec = static_cast<long>(target_ns % 1'000'000'000LL);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
    }
}

vk::ImageSubresourceLayers MakeSubresourceLayers() {
    return vk::ImageSubresourceLayers{
        .aspectMask = vk::ImageAspectFlagBits::eColor,
        .mipLevel = 0,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
}

/// Thread-safe, bounded mailbox bridging SurfaceFlinger's asynchronous OnComplete binder callbacks
/// to the owning FrontBuffer::Impl without risking use-after-free on probe_sc teardown.
struct SecondaryProbeMailbox {
    std::mutex mutex;
    std::array<s64, 8> timestamps{};
    u32 count = 0;
    bool alive = true;
};

struct ProbeDispatchCtx {
    std::shared_ptr<SecondaryProbeMailbox> mailbox;
    ASurfaceControl* probe_sc{};
};
#endif

} // namespace

void SetDisplayRefreshRates(f32 active_hz, f32 max_supported_hz, bool is_secondary) {
    if (is_secondary) {
        g_secondary_active_refresh_hz.store(active_hz > 0.0f ? active_hz : 0.0f,
                                            std::memory_order_relaxed);
        g_secondary_max_supported_refresh_hz.store(
            max_supported_hz > 0.0f ? max_supported_hz : 0.0f, std::memory_order_relaxed);
    } else {
        if (active_hz > 0.0f) {
            g_primary_active_refresh_hz.store(active_hz, std::memory_order_relaxed);
        }
        if (max_supported_hz > 0.0f) {
            g_primary_max_supported_refresh_hz.store(max_supported_hz, std::memory_order_relaxed);
        }
    }
}

bool FrontBuffer::IsDisplayEligibleNow(bool is_main_window, bool is_low_refresh_rate,
                                       bool is_vsync_enabled, double frame_limit_percent) {
#ifdef ANDROID
    const bool enabled = Settings::IsDirectFrontBufferEnabled();
    if (!enabled) {
        return false;
    }
    const auto& api = GetAndroidFrontApi();
    const double active_hz = static_cast<double>(
        (is_main_window ? g_primary_active_refresh_hz : g_secondary_active_refresh_hz)
            .load(std::memory_order_relaxed));
    const double max_hz = static_cast<double>(
        (is_main_window ? g_primary_max_supported_refresh_hz : g_secondary_max_supported_refresh_hz)
            .load(std::memory_order_relaxed));
    const s64 period_ns =
        active_hz > 0.0 ? static_cast<s64>(1'000'000'000.0 / active_hz + 0.5) : 0;

    VideoCore::FrontBufferPacingPolicy policy;
    return policy
        .EvaluateEligibility({
            .enabled = enabled,
            .is_main_window = is_main_window,
            .is_low_refresh_rate = is_low_refresh_rate,
            .is_vsync_enabled = is_vsync_enabled,
            .frame_limit_percent = frame_limit_percent,
            .active_period_ns = period_ns,
            .active_refresh_hz = active_hz,
            .max_supported_refresh_hz = max_hz,
            .platform_supported =
                is_main_window ? api.front_ahb_supported : api.front_cpu_ahb_supported,
        })
        .allow;
#else
    (void)is_main_window;
    (void)is_low_refresh_rate;
    (void)is_vsync_enabled;
    (void)frame_limit_percent;
    return false;
#endif
}

struct FrontBuffer::Impl {
    const Instance& instance;
    Scheduler& scheduler;
    VideoCore::FrontBufferPacingPolicy policy;

#ifdef ANDROID
    std::mutex mutex;
    ASurfaceControl* sc{};
    AHardwareBuffer* ahb{};
    vk::Image image{};
    vk::DeviceMemory memory{};
    vk::Fence render_done_fence{};
    void* bound_window{};
    u32 width{};
    u32 height{};
    u32 pre_rotation{};
    bool ready = false;
    bool visible = false;
    bool first_frame = true;
    bool platform_failed = false;

    // Primary display VSync tracking (AChoreographer)
    std::jthread vsync_thread;
    std::atomic<ALooper*> vsync_looper{nullptr};
    std::atomic<s64> hw_vsync_ns{0};
    std::atomic<s64> vsync_period_ns{0};

    // Secondary display zero-GPU-contention CPU-copy & CRTC release-fence probe resources
    bool cpu_copy_mode = false;
    bool logged_secondary_lock = false;
    u32 ahb_stride = 0;
    VkBuffer staging_buf = VK_NULL_HANDLE;
    VmaAllocation staging_alloc = nullptr;
    void* staging_mapped = nullptr;
    u64 staging_size = 0;
    ASurfaceControl* probe_sc{};
    std::array<AHardwareBuffer*, 2> probe_ahb{};
    u32 probe_idx = 0;
    std::shared_ptr<SecondaryProbeMailbox> probe_mailbox;

    Impl(const Instance& instance_, Scheduler& scheduler_)
        : instance{instance_}, scheduler{scheduler_} {}

    ~Impl() {
        StopVsyncThread();
        std::scoped_lock lock{mutex};
        DestroyResourcesLocked();
    }

    static void OnRefreshRate(int64_t period_ns, void* data) {
        auto* self = static_cast<Impl*>(data);
        if (period_ns > 1'000'000 && period_ns < 100'000'000) {
            self->vsync_period_ns.store(period_ns, std::memory_order_relaxed);
        }
    }

    static void OnVsync(const AChoreographerFrameCallbackData* cb_data, void* data) {
        auto* self = static_cast<Impl*>(data);
        if (!self->vsync_looper.load(std::memory_order_acquire)) {
            return;
        }
        const auto& api = GetAndroidFrontApi();
        s64 ts = 0;
        if (api.chor_get_pref_idx && api.chor_get_exp_pres) {
            const size_t idx = api.chor_get_pref_idx(cb_data);
            ts = api.chor_get_exp_pres(cb_data, idx);
        }
        if (ts == 0 && api.chor_get_frame_time) {
            ts = api.chor_get_frame_time(cb_data);
        }
        if (ts > 0) {
            self->hw_vsync_ns.store(ts, std::memory_order_release);
        }
        if (AChoreographer* chor = api.chor_get()) {
            api.chor_post_vsync(chor, &Impl::OnVsync, self);
        }
    }

    static void OnRelProbeComplete(void* raw_ctx, ASurfaceTransactionStats* stats) {
        std::unique_ptr<ProbeDispatchCtx> ctx{static_cast<ProbeDispatchCtx*>(raw_ctx)};
        if (!ctx || !ctx->mailbox) {
            return;
        }
        const auto& api = GetAndroidFrontApi();
        if (!api.stats_prev_rel_fd) {
            return;
        }

        int fd = -1;
        {
            std::scoped_lock mb_lock{ctx->mailbox->mutex};
            if (!ctx->mailbox->alive || !ctx->probe_sc) {
                return;
            }
            fd = api.stats_prev_rel_fd(stats, ctx->probe_sc);
        }
        if (fd < 0) {
            return;
        }

        struct pollfd pfd{fd, POLLIN, 0};
        poll(&pfd, 1, 50);

        struct sync_fence_info finfo[4]{};
        struct sync_file_info sinfo{};
        sinfo.num_fences = 4;
        sinfo.sync_fence_info = reinterpret_cast<__u64>(finfo);
        s64 fts = 0;
        if (ioctl(fd, SYNC_IOC_FILE_INFO, &sinfo) == 0 && sinfo.num_fences > 0) {
            const u32 count = std::min<u32>(sinfo.num_fences, 4u);
            for (u32 i = 0; i < count; ++i) {
                fts = std::max<s64>(fts, static_cast<s64>(finfo[i].timestamp_ns));
            }
        }
        close(fd);

        if (fts <= 0) {
            return;
        }
        std::scoped_lock mb_lock{ctx->mailbox->mutex};
        if (!ctx->mailbox->alive) {
            return;
        }
        if (ctx->mailbox->count < ctx->mailbox->timestamps.size()) {
            ctx->mailbox->timestamps[ctx->mailbox->count++] = fts;
        } else {
            // Bounded ring-shift: retain the most recent timestamps if callbacks burst.
            for (std::size_t i = 1; i < ctx->mailbox->timestamps.size(); ++i) {
                ctx->mailbox->timestamps[i - 1] = ctx->mailbox->timestamps[i];
            }
            ctx->mailbox->timestamps.back() = fts;
        }
    }

    void DrainSecondaryProbeTimestampsLocked(s64 nominal_period_ns) {
        if (!probe_mailbox) {
            return;
        }
        std::array<s64, 8> local_ts{};
        u32 count = 0;
        {
            std::scoped_lock mb_lock{probe_mailbox->mutex};
            count = probe_mailbox->count;
            for (u32 i = 0; i < count; ++i) {
                local_ts[i] = probe_mailbox->timestamps[i];
            }
            probe_mailbox->count = 0;
        }
        for (u32 i = 0; i < count; ++i) {
            const auto clk = policy.RecordSecondaryReleaseFence(local_ts[i], nominal_period_ns);
            if (clk.locked && !logged_secondary_lock) {
                logged_secondary_lock = true;
                LOG_INFO(Render_Vulkan,
                         "Secondary direct front-buffer CRTC clock locked (period {:.3f} ms / "
                         "{:.2f} Hz)",
                         static_cast<double>(clk.period_ns) / 1'000'000.0,
                         1'000'000'000.0 / static_cast<double>(clk.period_ns));
            }
        }
    }

    void StartVsyncThread() {
        const auto& api = GetAndroidFrontApi();
        if (vsync_thread.joinable() || !api.vsync_loaded) {
            return;
        }
        vsync_thread = std::jthread([this](std::stop_token token) {
            Common::SetCurrentThreadName("FrontBufferVsync");
            const auto& api_local = GetAndroidFrontApi();
            ALooper* looper = api_local.looper_prepare(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS);
            vsync_looper.store(looper, std::memory_order_release);
            AChoreographer* chor = api_local.chor_get();
            if (chor) {
                if (api_local.chor_reg_rr) {
                    api_local.chor_reg_rr(chor, &Impl::OnRefreshRate, this);
                }
                api_local.chor_post_vsync(chor, &Impl::OnVsync, this);
            }
            while (!token.stop_requested()) {
                api_local.looper_poll_once(100, nullptr, nullptr, nullptr);
            }
            vsync_looper.store(nullptr, std::memory_order_release);
            if (chor && api_local.chor_unreg_rr) {
                api_local.chor_unreg_rr(chor, &Impl::OnRefreshRate, this);
            }
        });
    }

    void StopVsyncThread() {
        if (vsync_thread.joinable()) {
            vsync_thread.request_stop();
            if (ALooper* looper = vsync_looper.load(std::memory_order_acquire)) {
                GetAndroidFrontApi().looper_wake(looper);
            }
            vsync_thread.join();
        }
    }

    void SendScanoutHeartbeatLocked() const {
        const auto& api = GetAndroidFrontApi();
        if (!sc || !ahb || !api.tx_create || !api.tx_buf || !api.tx_apply || !api.tx_delete) {
            return;
        }
        // Re-commit the same pinned front buffer with full damage so Command Mode display
        // controllers (e.g. Qualcomm SDM3) keep scanning out at 60 Hz instead of idling down.
        ASurfaceTransaction* tx = api.tx_create();
        api.tx_buf(tx, sc, ahb, -1);
        if (api.tx_damage) {
            const ARect dmg{0, 0, static_cast<int32_t>(width), static_cast<int32_t>(height)};
            api.tx_damage(tx, sc, &dmg, 1);
        }
        api.tx_apply(tx);
        api.tx_delete(tx);
    }

    void HideLocked() {
        const auto& api = GetAndroidFrontApi();
        if ((sc || probe_sc) && visible && api.tx_create && api.tx_vis && api.tx_apply &&
            api.tx_delete) {
            ASurfaceTransaction* tx = api.tx_create();
            if (sc) {
                api.tx_vis(tx, sc, ASURFACE_TRANSACTION_VISIBILITY_HIDE);
            }
            if (probe_sc) {
                api.tx_vis(tx, probe_sc, ASURFACE_TRANSACTION_VISIBILITY_HIDE);
            }
            api.tx_apply(tx);
            api.tx_delete(tx);
            visible = false;
        }
    }

    void ShowLocked() {
        const auto& api = GetAndroidFrontApi();
        if (sc && ahb && !visible && api.tx_create && api.tx_vis && api.tx_buf && api.tx_apply &&
            api.tx_delete) {
            ASurfaceTransaction* tx = api.tx_create();
            api.tx_vis(tx, sc, ASURFACE_TRANSACTION_VISIBILITY_SHOW);
            api.tx_buf(tx, sc, ahb, -1);
            if (probe_sc && probe_ahb[probe_idx]) {
                api.tx_vis(tx, probe_sc, ASURFACE_TRANSACTION_VISIBILITY_SHOW);
                api.tx_buf(tx, probe_sc, probe_ahb[probe_idx], -1);
            }
            api.tx_apply(tx);
            api.tx_delete(tx);
            visible = true;
        }
    }

    void DestroyResourcesLocked() {
        // Invalidate the probe mailbox first so no late SurfaceFlinger binder callback can touch
        // probe_sc while it is being reparented and released.
        if (probe_mailbox) {
            {
                std::scoped_lock mb_lock{probe_mailbox->mutex};
                probe_mailbox->alive = false;
                probe_mailbox->count = 0;
            }
            probe_mailbox.reset();
        }
        HideLocked();
        const vk::Device device = instance.GetDevice();
        if (device && (render_done_fence || image || memory || staging_buf)) {
            std::scoped_lock gpu_lock{scheduler.submit_mutex, scheduler.present_mutex};
            device.waitIdle();
            if (staging_buf) {
                vmaDestroyBuffer(instance.GetAllocator(), staging_buf, staging_alloc);
                staging_buf = VK_NULL_HANDLE;
                staging_alloc = nullptr;
                staging_mapped = nullptr;
                staging_size = 0;
            }
            if (render_done_fence) {
                device.destroyFence(render_done_fence);
                render_done_fence = vk::Fence{};
            }
            if (image) {
                device.destroyImage(image);
                image = vk::Image{};
            }
            if (memory) {
                device.freeMemory(memory);
                memory = vk::DeviceMemory{};
            }
        }
        const auto& api = GetAndroidFrontApi();
        if (probe_sc) {
            if (api.tx_create && api.tx_reparent && api.tx_apply && api.tx_delete) {
                ASurfaceTransaction* tx = api.tx_create();
                api.tx_reparent(tx, probe_sc, nullptr);
                api.tx_apply(tx);
                api.tx_delete(tx);
            }
            if (api.rel_sc) {
                api.rel_sc(probe_sc);
            }
            probe_sc = nullptr;
        }
        for (auto*& pahb : probe_ahb) {
            if (pahb && api.rel_ahb) {
                api.rel_ahb(pahb);
                pahb = nullptr;
            }
        }
        if (sc) {
            if (api.tx_create && api.tx_reparent && api.tx_apply && api.tx_delete) {
                ASurfaceTransaction* tx = api.tx_create();
                api.tx_reparent(tx, sc, nullptr);
                api.tx_apply(tx);
                api.tx_delete(tx);
            }
            if (api.rel_sc) {
                api.rel_sc(sc);
            }
            sc = nullptr;
        }
        if (ahb && api.rel_ahb) {
            api.rel_ahb(ahb);
            ahb = nullptr;
        }
        bound_window = nullptr;
        width = 0;
        height = 0;
        pre_rotation = 0;
        ahb_stride = 0;
        probe_idx = 0;
        cpu_copy_mode = false;
        logged_secondary_lock = false;
        ready = false;
        visible = false;
        first_frame = true;
    }

    static bool ClearAhbTransparent(const AndroidFrontApi& api, AHardwareBuffer* buf) {
        if (!buf || !api.desc_ahb || !api.lock_ahb || !api.unlock_ahb) {
            return false;
        }
        AHardwareBuffer_Desc actual{};
        api.desc_ahb(buf, &actual);
        void* ptr = nullptr;
        if (api.lock_ahb(buf, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &ptr) != 0 ||
            !ptr) {
            return false;
        }
        const std::size_t stride_px = actual.stride > 0 ? actual.stride : actual.width;
        std::memset(ptr, 0, stride_px * static_cast<std::size_t>(actual.height) * 4u);
        api.unlock_ahb(buf, nullptr);
        return true;
    }

    bool InitSecondaryCpuLocked(ANativeWindow* window, u32 w, u32 h, u32 rot) {
        const auto& api = GetAndroidFrontApi();
        if (!api.front_cpu_ahb_supported || !window || w == 0 || h == 0) {
            platform_failed = true;
            return false;
        }

        AHardwareBuffer_Desc desc{};
        desc.width = w;
        desc.height = h;
        desc.layers = 1;
        desc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
        desc.usage = AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                     AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
                     AHARDWAREBUFFER_USAGE_COMPOSER_OVERLAY | FRONT_BUFFER_AHB_USAGE_BIT;
        if (api.alloc_ahb(&desc, &ahb) != 0 || !ahb) {
            LOG_WARNING(Render_Vulkan,
                        "Secondary direct front-buffer disabled: CPU-writable FRONT_BUFFER AHB "
                        "allocation failed");
            platform_failed = true;
            return false;
        }
        AHardwareBuffer_Desc actual{};
        api.desc_ahb(ahb, &actual);
        ahb_stride = actual.stride > 0 ? actual.stride : w;

        // Small host-cached staging buffer for GPU->CPU readback so the phase-locked write to
        // the secondary front buffer never contends with primary rendering on single-queue GPUs.
        staging_size = static_cast<u64>(w) * static_cast<u64>(h) * 4ULL;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = staging_size;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        aci.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo ainfo{};
        if (vmaCreateBuffer(instance.GetAllocator(), &bci, &aci, &staging_buf, &staging_alloc,
                            &ainfo) != VK_SUCCESS ||
            !ainfo.pMappedData) {
            LOG_WARNING(Render_Vulkan,
                        "Secondary direct front-buffer disabled: staging buffer allocation failed");
            DestroyResourcesLocked();
            platform_failed = true;
            return false;
        }
        staging_mapped = ainfo.pMappedData;

        sc = api.create_sc(window, "AzaharSecondaryFrontBuffer");
        if (!sc) {
            LOG_WARNING(Render_Vulkan,
                        "Secondary direct front-buffer disabled: ASurfaceControl creation failed");
            DestroyResourcesLocked();
            platform_failed = true;
            return false;
        }

        // Tiny 4x4 transparent probe layer used to query the secondary display's hardware CRTC
        // release fence timestamp (ASurfaceTransactionStats_getPreviousReleaseFenceFd).
        probe_sc = api.create_sc(window, "AzaharSecondaryClockProbe");
        AHardwareBuffer_Desc pdesc{};
        pdesc.width = 4;
        pdesc.height = 4;
        pdesc.layers = 1;
        pdesc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
        pdesc.usage = AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                      AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
                      AHARDWAREBUFFER_USAGE_COMPOSER_OVERLAY;
        if (!probe_sc || api.alloc_ahb(&pdesc, &probe_ahb[0]) != 0 ||
            api.alloc_ahb(&pdesc, &probe_ahb[1]) != 0 || !probe_ahb[0] || !probe_ahb[1] ||
            !ClearAhbTransparent(api, probe_ahb[0]) || !ClearAhbTransparent(api, probe_ahb[1])) {
            LOG_WARNING(Render_Vulkan,
                        "Secondary direct front-buffer disabled: CRTC clock probe setup failed");
            DestroyResourcesLocked();
            platform_failed = true;
            return false;
        }

        const int32_t ww = api.win_w(window);
        const int32_t wh = api.win_h(window);
        int32_t xform = 0;
        if (rot == 90) {
            xform = ANATIVEWINDOW_TRANSFORM_ROTATE_270;
        } else if (rot == 270) {
            xform = ANATIVEWINDOW_TRANSFORM_ROTATE_90;
        } else if (rot == 180) {
            xform = ANATIVEWINDOW_TRANSFORM_ROTATE_180;
        }
        const ARect src_rect{0, 0, static_cast<int32_t>(w), static_cast<int32_t>(h)};
        const ARect dst_rect{0, 0, ww > 0 ? ww : static_cast<int32_t>(w),
                             wh > 0 ? wh : static_cast<int32_t>(h)};
        const ARect probe_rect{0, 0, 4, 4};

        ASurfaceTransaction* tx = api.tx_create();
        api.tx_vis(tx, sc, ASURFACE_TRANSACTION_VISIBILITY_SHOW);
        api.tx_z(tx, sc, 1);
        api.tx_transp(tx, sc, ASURFACE_TRANSACTION_TRANSPARENCY_OPAQUE);
        api.tx_geom(tx, sc, src_rect, dst_rect, xform);
        api.tx_buf(tx, sc, ahb, -1);

        api.tx_vis(tx, probe_sc, ASURFACE_TRANSACTION_VISIBILITY_SHOW);
        api.tx_z(tx, probe_sc, 2);
        api.tx_transp(tx, probe_sc, ASURFACE_TRANSACTION_TRANSPARENCY_TRANSLUCENT);
        api.tx_geom(tx, probe_sc, probe_rect, probe_rect, 0);
        api.tx_buf(tx, probe_sc, probe_ahb[0], -1);

        api.tx_apply(tx);
        api.tx_delete(tx);

        probe_mailbox = std::make_shared<SecondaryProbeMailbox>();
        probe_idx = 0;
        bound_window = window;
        width = w;
        height = h;
        pre_rotation = rot;
        cpu_copy_mode = true;
        logged_secondary_lock = false;
        ready = true;
        visible = true;
        first_frame = true;
        LOG_INFO(Render_Vulkan,
                 "Secondary direct front-buffer CPU-copy scanout active ({}x{}, stride {}, "
                 "window {}x{}, rot {}, xform {})",
                 w, h, ahb_stride, ww, wh, rot, xform);
        return true;
    }

    bool InitResourcesLocked(ANativeWindow* window, u32 w, u32 h, u32 rot, bool is_main_window) {
        DestroyResourcesLocked();
        if (!is_main_window) {
            return InitSecondaryCpuLocked(window, w, h, rot);
        }

        const auto& api = GetAndroidFrontApi();
        if (!api.core_loaded || !api.vsync_loaded || !api.front_ahb_supported || !window ||
            w == 0 || h == 0) {
            platform_failed = true;
            return false;
        }

        const vk::Device device = instance.GetDevice();
        auto get_ahb_props = reinterpret_cast<PFN_vkGetAndroidHardwareBufferPropertiesANDROID>(
            device.getProcAddr("vkGetAndroidHardwareBufferPropertiesANDROID"));
        if (!get_ahb_props) {
            LOG_WARNING(
                Render_Vulkan,
                "Direct front-buffer disabled: VK_ANDROID_external_memory_android_hardware_buffer "
                "unavailable");
            platform_failed = true;
            return false;
        }

        AHardwareBuffer_Desc desc{};
        desc.width = w;
        desc.height = h;
        desc.layers = 1;
        desc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
        desc.usage = AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER |
                     AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
                     AHARDWAREBUFFER_USAGE_COMPOSER_OVERLAY | FRONT_BUFFER_AHB_USAGE_BIT;
        if (api.alloc_ahb(&desc, &ahb) != 0 || !ahb) {
            LOG_WARNING(Render_Vulkan,
                        "Direct front-buffer disabled: AHardwareBuffer_allocate failed");
            platform_failed = true;
            return false;
        }

        VkAndroidHardwareBufferPropertiesANDROID ahb_props{};
        ahb_props.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
        if (get_ahb_props(static_cast<VkDevice>(device), ahb, &ahb_props) != VK_SUCCESS) {
            DestroyResourcesLocked();
            platform_failed = true;
            return false;
        }

        VkExternalMemoryImageCreateInfo ext_img_ci{};
        ext_img_ci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
        ext_img_ci.handleTypes =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;

        VkImageCreateInfo img_ci{};
        img_ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        img_ci.pNext = &ext_img_ci;
        img_ci.imageType = VK_IMAGE_TYPE_2D;
        img_ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        img_ci.extent = {w, h, 1};
        img_ci.mipLevels = 1;
        img_ci.arrayLayers = 1;
        img_ci.samples = VK_SAMPLE_COUNT_1_BIT;
        img_ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        img_ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        img_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        img_ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImage raw_img = VK_NULL_HANDLE;
        if (VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateImage(static_cast<VkDevice>(device), &img_ci,
                                                        nullptr, &raw_img) != VK_SUCCESS) {
            DestroyResourcesLocked();
            platform_failed = true;
            return false;
        }
        image = raw_img;

        u32 mem_type_idx = 0;
        const auto mem_props = instance.GetPhysicalDevice().getMemoryProperties();
        bool found_mem = false;
        for (u32 i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((ahb_props.memoryTypeBits & (1u << i)) &&
                (mem_props.memoryTypes[i].propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal)) {
                mem_type_idx = i;
                found_mem = true;
                break;
            }
        }
        if (!found_mem) {
            for (u32 i = 0; i < mem_props.memoryTypeCount; ++i) {
                if (ahb_props.memoryTypeBits & (1u << i)) {
                    mem_type_idx = i;
                    found_mem = true;
                    break;
                }
            }
        }
        if (!found_mem) {
            DestroyResourcesLocked();
            platform_failed = true;
            return false;
        }

        VkImportAndroidHardwareBufferInfoANDROID import_info{};
        import_info.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
        import_info.buffer = ahb;

        VkMemoryDedicatedAllocateInfo ded_info{};
        ded_info.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        ded_info.pNext = &import_info;
        ded_info.image = raw_img;

        VkMemoryAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc_info.pNext = &ded_info;
        alloc_info.allocationSize = ahb_props.allocationSize;
        alloc_info.memoryTypeIndex = mem_type_idx;

        VkDeviceMemory raw_mem = VK_NULL_HANDLE;
        if (VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateMemory(
                static_cast<VkDevice>(device), &alloc_info, nullptr, &raw_mem) != VK_SUCCESS) {
            LOG_WARNING(Render_Vulkan,
                        "Direct front-buffer disabled: vkAllocateMemory(ImportAHB) failed");
            DestroyResourcesLocked();
            platform_failed = true;
            return false;
        }
        memory = raw_mem;

        if (VULKAN_HPP_DEFAULT_DISPATCHER.vkBindImageMemory(static_cast<VkDevice>(device), raw_img,
                                                            raw_mem, 0) != VK_SUCCESS) {
            DestroyResourcesLocked();
            platform_failed = true;
            return false;
        }

        render_done_fence = device.createFence({});

        sc = api.create_sc(window, "AzaharFrontBuffer");
        if (!sc) {
            LOG_WARNING(Render_Vulkan,
                        "Direct front-buffer disabled: ASurfaceControl_createFromWindow failed");
            DestroyResourcesLocked();
            platform_failed = true;
            return false;
        }

        const int32_t ww = api.win_w(window);
        const int32_t wh = api.win_h(window);
        int32_t xform = 0;
        if (rot == 90) {
            xform = ANATIVEWINDOW_TRANSFORM_ROTATE_270;
        } else if (rot == 270) {
            xform = ANATIVEWINDOW_TRANSFORM_ROTATE_90;
        } else if (rot == 180) {
            xform = ANATIVEWINDOW_TRANSFORM_ROTATE_180;
        }
        const ARect src_rect{0, 0, static_cast<int32_t>(w), static_cast<int32_t>(h)};
        const ARect dst_rect{0, 0, ww > 0 ? ww : static_cast<int32_t>(w),
                             wh > 0 ? wh : static_cast<int32_t>(h)};

        ASurfaceTransaction* tx = api.tx_create();
        api.tx_vis(tx, sc, ASURFACE_TRANSACTION_VISIBILITY_SHOW);
        api.tx_z(tx, sc, 1);
        api.tx_transp(tx, sc, ASURFACE_TRANSACTION_TRANSPARENCY_OPAQUE);
        api.tx_geom(tx, sc, src_rect, dst_rect, xform);
        api.tx_buf(tx, sc, ahb, -1);
        api.tx_apply(tx);
        api.tx_delete(tx);

        StartVsyncThread();

        bound_window = window;
        width = w;
        height = h;
        pre_rotation = rot;
        cpu_copy_mode = false;
        ready = true;
        visible = true;
        first_frame = true;
        LOG_INFO(Render_Vulkan,
                 "Direct front-buffer scanout active ({}x{}, window {}x{}, rot {}, xform {})", w, h,
                 ww, wh, rot, xform);
        return true;
    }
#else
    Impl(const Instance& instance_, Scheduler& scheduler_)
        : instance{instance_}, scheduler{scheduler_} {}
#endif
};

FrontBuffer::FrontBuffer(const Instance& instance, Scheduler& scheduler)
    : impl{std::make_unique<Impl>(instance, scheduler)} {}

FrontBuffer::~FrontBuffer() = default;

void FrontBuffer::OnSurfaceLost() {
#ifdef ANDROID
    std::scoped_lock lock{impl->mutex};
    impl->DestroyResourcesLocked();
    impl->policy.Reset();
#endif
}

void FrontBuffer::Hide() {
#ifdef ANDROID
    std::scoped_lock lock{impl->mutex};
    impl->HideLocked();
#endif
}

void FrontBuffer::ResetPolicy() {
#ifdef ANDROID
    std::scoped_lock lock{impl->mutex};
    impl->policy.Reset();
    impl->logged_secondary_lock = false;
#endif
}

bool FrontBuffer::Present(const FrameInput& in, bool is_main_window, bool is_low_refresh_rate,
                          bool is_vsync_enabled, double frame_limit_percent,
                          VideoCore::FramePacer& pacer) {
#ifdef ANDROID
    std::scoped_lock lock{impl->mutex};
    const auto& api = GetAndroidFrontApi();
    const bool enabled = Settings::IsDirectFrontBufferEnabled();

    const double reported_active_hz = static_cast<double>(
        (is_main_window ? g_primary_active_refresh_hz : g_secondary_active_refresh_hz)
            .load(std::memory_order_relaxed));
    const double max_hz = static_cast<double>(
        (is_main_window ? g_primary_max_supported_refresh_hz : g_secondary_max_supported_refresh_hz)
            .load(std::memory_order_relaxed));
    const s64 nominal_period_ns = reported_active_hz > 0.0
                                      ? static_cast<s64>(1'000'000'000.0 / reported_active_hz + 0.5)
                                      : 0;

    if (!is_main_window) {
        impl->DrainSecondaryProbeTimestampsLocked(nominal_period_ns);
    }

    // Derive live period & refresh rate from AChoreographer (primary) or CRTC release fences
    // (secondary) once locked, falling back to Java Display.getMode().
    s64 period_ns = 0;
    if (is_main_window) {
        period_ns = impl->vsync_period_ns.load(std::memory_order_relaxed);
    } else {
        const auto clk = impl->policy.GetSecondaryClockState();
        if (clk.locked) {
            period_ns = clk.period_ns;
        }
    }
    double active_hz = reported_active_hz;
    if (period_ns > 0) {
        active_hz = 1'000'000'000.0 / static_cast<double>(period_ns);
    } else {
        period_ns = nominal_period_ns;
    }

    const bool platform_ok =
        (is_main_window ? api.front_ahb_supported : api.front_cpu_ahb_supported) &&
        !impl->platform_failed;

    const auto eligibility = impl->policy.EvaluateEligibility({
        .enabled = enabled,
        .is_main_window = is_main_window,
        .is_low_refresh_rate = is_low_refresh_rate,
        .is_vsync_enabled = is_vsync_enabled,
        .frame_limit_percent = frame_limit_percent,
        .active_period_ns = period_ns,
        .active_refresh_hz = active_hz,
        .max_supported_refresh_hz = max_hz,
        .platform_supported = platform_ok,
        .src_width = in.src_width,
        .src_height = in.src_height,
    });

    if (!eligibility.allow) {
        impl->HideLocked();
        return false;
    }

    auto* window = static_cast<ANativeWindow*>(in.native_window);
    const u32 target_w = is_main_window ? in.dst_width : in.src_width;
    const u32 target_h = is_main_window ? in.dst_height : in.src_height;
    if (!window || target_w == 0 || target_h == 0) {
        impl->HideLocked();
        return false;
    }
    if (!impl->ready || impl->bound_window != window || impl->width != target_w ||
        impl->height != target_h || impl->pre_rotation != in.pre_rotation) {
        if (!impl->InitResourcesLocked(window, target_w, target_h, in.pre_rotation,
                                       is_main_window)) {
            return false;
        }
        impl->policy.Reset();
        impl->logged_secondary_lock = false;
    } else if (!impl->visible) {
        impl->ShowLocked();
    }

    CITRA_TRACE_SCOPE("Vulkan::FrontBufferPresent");
    const vk::Device device = impl->instance.GetDevice();

    // Secondary display zero-GPU-contention CPU-copy path: copies the small offscreen image to a
    // host-cached staging buffer, sleeps strictly on CPU for the secondary panel's independent
    // CRTC idle porch, and writes directly into the CPU-writable linear FRONT_BUFFER AHB.
    if (!is_main_window && impl->cpu_copy_mode) {
        const vk::CommandBuffer cmdbuf = in.cmdbuf;
        cmdbuf.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        const vk::ImageMemoryBarrier pre_barrier{
            .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
            .dstAccessMask = vk::AccessFlagBits::eTransferRead,
            .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
            .newLayout = vk::ImageLayout::eTransferSrcOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = in.src_image,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        };
        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput,
                               vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barrier);

        const vk::BufferImageCopy region{
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = MakeSubresourceLayers(),
            .imageOffset = {0, 0, 0},
            .imageExtent = {impl->width, impl->height, 1},
        };
        cmdbuf.copyImageToBuffer(in.src_image, vk::ImageLayout::eTransferSrcOptimal,
                                 vk::Buffer{impl->staging_buf}, region);

        const vk::BufferMemoryBarrier post_barrier{
            .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
            .dstAccessMask = vk::AccessFlagBits::eHostRead,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = vk::Buffer{impl->staging_buf},
            .offset = 0,
            .size = impl->staging_size,
        };
        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                               vk::PipelineStageFlagBits::eHost, {}, {}, post_barrier, {});
        cmdbuf.end();

        const vk::PipelineStageFlags wait_stage = vk::PipelineStageFlagBits::eTransfer;
        const vk::SubmitInfo readback_submit{
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &in.render_ready,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmdbuf,
        };
        {
            std::scoped_lock queue_lock{impl->scheduler.submit_mutex};
            impl->instance.GetGraphicsQueue().submit(readback_submit, in.present_done);
        }
        (void)device.waitForFences(in.present_done, true, UINT64_MAX);
        vmaInvalidateAllocation(impl->instance.GetAllocator(), impl->staging_alloc, 0,
                                VK_WHOLE_SIZE);

        // From this point on, in.render_ready is consumed and in.present_done is signaled, so
        // this call MUST return true; any failure/disengagement hides overlays and takes effect
        // cleanly on the next frame.
        impl->DrainSecondaryProbeTimestampsLocked(nominal_period_ns);
        const auto clk = impl->policy.GetSecondaryClockState();
        VideoCore::FrontBufferPacingPolicy::CopySchedule schedule{};
        s64 sleep_ns = 0;
        if (clk.locked) {
            const s64 before_sleep_ns = MonotonicNowNs();
            schedule = impl->policy.ComputeCopySchedule(
                before_sleep_ns, clk.anchor_ns, clk.period_ns, eligibility.safe_start_ns,
                eligibility.safe_end_ns, eligibility.idle_porch_ns);
            if (schedule.sleep_until_ns > before_sleep_ns) {
                SleepUntilMonotonicNs(schedule.sleep_until_ns);
                sleep_ns = schedule.sleep_until_ns - before_sleep_ns;
            }
        }

        void* dst_ptr = nullptr;
        if (api.lock_ahb(impl->ahb, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &dst_ptr) !=
                0 ||
            !dst_ptr) {
            LOG_WARNING(Render_Vulkan,
                        "Secondary direct front-buffer disengaged: AHardwareBuffer_lock failed; "
                        "falling back to swapchain FIFO");
            impl->platform_failed = true;
            impl->HideLocked();
            return true;
        }
        const auto* src_bytes = static_cast<const u8*>(impl->staging_mapped);
        auto* dst_bytes = static_cast<u8*>(dst_ptr);
        const std::size_t row_bytes = static_cast<std::size_t>(impl->width) * 4u;
        const std::size_t dst_pitch = static_cast<std::size_t>(impl->ahb_stride) * 4u;
        if (dst_pitch == row_bytes) {
            std::memcpy(dst_bytes, src_bytes, row_bytes * impl->height);
        } else {
            for (u32 y = 0; y < impl->height; ++y) {
                std::memcpy(dst_bytes + y * dst_pitch, src_bytes + y * row_bytes, row_bytes);
            }
        }
        api.unlock_ahb(impl->ahb, nullptr);
        const s64 done_ns = MonotonicNowNs();

        impl->SendScanoutHeartbeatLocked();

        if (clk.locked) {
            const auto feedback =
                impl->policy.RecordCopyComplete(done_ns, schedule.target_vsync_ns, sleep_ns);
            if (feedback.should_fallback) {
                LOG_WARNING(Render_Vulkan,
                            "Secondary direct front-buffer disengaged after {} consecutive VSync "
                            "wraps; falling back to swapchain FIFO",
                            VideoCore::FrontBufferPacingPolicy::Thresholds::MAX_CONSECUTIVE_WRAPS);
                impl->HideLocked();
                return true;
            }
        }

        const auto probe_dec = impl->policy.StepSecondaryFrame();
        if (probe_dec.timed_out_fallback) {
            LOG_WARNING(Render_Vulkan,
                        "Secondary direct front-buffer disengaged: hardware CRTC release-fence "
                        "clock did not lock within {} frames; falling back to swapchain FIFO",
                        VideoCore::FrontBufferPacingPolicy::Thresholds::
                            SECONDARY_CLOCK_LOCK_TIMEOUT_FRAMES);
            impl->HideLocked();
            return true;
        }
        if (probe_dec.send_probe && impl->probe_sc && impl->probe_mailbox && impl->probe_ahb[0] &&
            impl->probe_ahb[1] && api.tx_on_complete) {
            impl->probe_idx ^= 1u;
            auto* ctx = new ProbeDispatchCtx{
                .mailbox = impl->probe_mailbox,
                .probe_sc = impl->probe_sc,
            };
            ASurfaceTransaction* ptx = api.tx_create();
            api.tx_buf(ptx, impl->probe_sc, impl->probe_ahb[impl->probe_idx], -1);
            api.tx_on_complete(ptx, ctx, &Impl::OnRelProbeComplete);
            api.tx_apply(ptx);
            api.tx_delete(ptx);
        }
        return true;
    }

    // Primary display GPU-copy path: waits for offscreen 3D rendering to complete, phase-locks
    // the fast standalone front-buffer copy into the panel's idle porch, and feeds FramePacer.
    if (in.present_id != 0) {
        Common::Hitches::NotePresentQueued(in.present_id, in.game_frame, in.submitted,
                                           in.desired_time);
    }

    // Stage 1: Wait until the offscreen 3D frame has completely finished on graphics_queue so the
    // phase check reflects actual GPU completion (never touching the front buffer mid-render).
    {
        device.resetFences(impl->render_done_fence);
        const vk::PipelineStageFlags wait_stage = vk::PipelineStageFlagBits::eTransfer;
        const vk::SubmitInfo render_wait_submit{
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &in.render_ready,
            .pWaitDstStageMask = &wait_stage,
        };
        {
            std::scoped_lock submit_lock{impl->scheduler.submit_mutex};
            impl->instance.GetGraphicsQueue().submit(render_wait_submit, impl->render_done_fence);
        }
        (void)device.waitForFences(impl->render_done_fence, true, UINT64_MAX);
    }

    // Stage 2: Phase-lock the fast standalone front-buffer copy into [safe_start_ns, safe_end_ns].
    const s64 hw_vsync_ns = impl->hw_vsync_ns.load(std::memory_order_acquire);
    const s64 before_sleep_ns = MonotonicNowNs();
    const auto schedule = impl->policy.ComputeCopySchedule(
        before_sleep_ns, hw_vsync_ns, period_ns, eligibility.safe_start_ns,
        eligibility.safe_end_ns);
    s64 sleep_ns = 0;
    if (schedule.sleep_until_ns > before_sleep_ns) {
        SleepUntilMonotonicNs(schedule.sleep_until_ns);
        sleep_ns = schedule.sleep_until_ns - before_sleep_ns;
    }

    const vk::CommandBuffer cmdbuf = in.cmdbuf;
    cmdbuf.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});

    const std::array pre_barriers{
        vk::ImageMemoryBarrier{
            .srcAccessMask = vk::AccessFlagBits::eNone,
            .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
            .oldLayout =
                impl->first_frame ? vk::ImageLayout::eUndefined : vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eTransferDstOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = impl->image,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        },
        vk::ImageMemoryBarrier{
            .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
            .dstAccessMask = vk::AccessFlagBits::eTransferRead,
            .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
            .newLayout = vk::ImageLayout::eTransferSrcOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = in.src_image,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        },
    };
    cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput,
                           vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
                           {}, {}, pre_barriers);

    if (in.src_width == impl->width && in.src_height == impl->height) {
        const vk::ImageCopy region{
            .srcSubresource = MakeSubresourceLayers(),
            .srcOffset = {0, 0, 0},
            .dstSubresource = MakeSubresourceLayers(),
            .dstOffset = {0, 0, 0},
            .extent = {impl->width, impl->height, 1},
        };
        cmdbuf.copyImage(in.src_image, vk::ImageLayout::eTransferSrcOptimal, impl->image,
                         vk::ImageLayout::eTransferDstOptimal, region);
    } else {
        const vk::ImageBlit region{
            .srcSubresource = MakeSubresourceLayers(),
            .srcOffsets =
                std::array{
                    vk::Offset3D{0, 0, 0},
                    vk::Offset3D{static_cast<s32>(in.src_width), static_cast<s32>(in.src_height),
                                 1},
                },
            .dstSubresource = MakeSubresourceLayers(),
            .dstOffsets =
                std::array{
                    vk::Offset3D{0, 0, 0},
                    vk::Offset3D{static_cast<s32>(impl->width), static_cast<s32>(impl->height), 1},
                },
        };
        cmdbuf.blitImage(in.src_image, vk::ImageLayout::eTransferSrcOptimal, impl->image,
                         vk::ImageLayout::eTransferDstOptimal, region,
                         in.filter_linear ? vk::Filter::eLinear : vk::Filter::eNearest);
    }

    const vk::ImageMemoryBarrier post_barrier{
        .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
        .dstAccessMask = vk::AccessFlagBits::eNone,
        .oldLayout = vk::ImageLayout::eTransferDstOptimal,
        .newLayout = vk::ImageLayout::eGeneral,
        .srcQueueFamilyIndex = impl->instance.GetGraphicsQueueFamilyIndex(),
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
        .image = impl->image,
        .subresourceRange{
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                           vk::PipelineStageFlagBits::eBottomOfPipe, {}, {}, {}, post_barrier);
    cmdbuf.end();
    impl->first_frame = false;

    const vk::SubmitInfo blit_submit{
        .commandBufferCount = 1,
        .pCommandBuffers = &cmdbuf,
    };
    {
        const bool own_queue = impl->instance.HasSeparatePresentQueue();
        std::scoped_lock queue_lock{own_queue ? impl->scheduler.present_mutex
                                              : impl->scheduler.submit_mutex};
        (own_queue ? impl->instance.GetPresentQueue() : impl->instance.GetGraphicsQueue())
            .submit(blit_submit, in.present_done);
    }
    (void)device.waitForFences(in.present_done, true, UINT64_MAX);
    const s64 done_ns = MonotonicNowNs();

    impl->SendScanoutHeartbeatLocked();

    const auto feedback =
        impl->policy.RecordCopyComplete(done_ns, schedule.target_vsync_ns, sleep_ns);

    if (schedule.target_vsync_ns > 0 && in.present_id != 0) {
        pacer.NoteDisplayed(in.present_id, static_cast<u64>(schedule.target_vsync_ns),
                            feedback.effective_pacer_margin_ns);
        Common::Hitches::NotePresentShown(in.present_id, static_cast<u64>(schedule.target_vsync_ns),
                                          static_cast<u64>(feedback.margin_ns));
    }

    if (feedback.should_fallback) {
        LOG_WARNING(Render_Vulkan,
                    "Direct front-buffer scanout disengaged after {} consecutive VSync wraps; "
                    "falling back to timed-FIFO swapchain",
                    VideoCore::FrontBufferPacingPolicy::Thresholds::MAX_CONSECUTIVE_WRAPS);
        impl->HideLocked();
    }
    return true;
#else
    (void)in;
    (void)is_main_window;
    (void)is_low_refresh_rate;
    (void)is_vsync_enabled;
    (void)frame_limit_percent;
    (void)pacer;
    return false;
#endif
}

} // namespace Vulkan
