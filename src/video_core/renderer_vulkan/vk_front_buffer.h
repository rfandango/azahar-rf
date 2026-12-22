// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <chrono>
#include <memory>
#include "common/common_types.h"
#include "video_core/renderer_vulkan/vk_common.h"

namespace VideoCore {
class FramePacer;
}

namespace Vulkan {

class Instance;
class Scheduler;

/// Stores the primary or secondary Android display's active refresh rate and maximum supported
/// refresh rate (in Hz) reported from Java Display.getMode() / Display.getSupportedModes().
/// Passing 0 for the secondary display clears its eligibility (e.g. detached / hidden virtual
/// display). Thread-safe.
void SetDisplayRefreshRates(f32 active_hz, f32 max_supported_hz, bool is_secondary = false);

/// Direct Android front-buffer presenter backed by ASurfaceControl +
/// AHARDWAREBUFFER_USAGE_FRONT_BUFFER + VK_ANDROID_external_memory_android_hardware_buffer.
/// Delegates all eligibility, phase-locking, margin, and wrap-fallback decisions to
/// VideoCore::FrontBufferPacingPolicy. No-op on non-Android platforms.
class FrontBuffer {
public:
    struct FrameInput {
        void* native_window = nullptr;
        vk::Image src_image{};
        vk::CommandBuffer cmdbuf{};
        vk::Semaphore render_ready{};
        vk::Fence present_done{};
        u32 src_width = 0;
        u32 src_height = 0;
        u32 dst_width = 0;
        u32 dst_height = 0;
        u32 pre_rotation = 0;
        u32 present_id = 0;
        u64 game_frame = 0;
        std::chrono::steady_clock::time_point submitted{};
        u64 desired_time = 0;
        bool filter_linear = true;
    };

    /// Checks whether the current display mode and Android runtime satisfy
    /// FrontBufferPacingPolicy eligibility right now (used at PresentWindow creation so 120 Hz
    /// modes, 60 Hz-max panels, or unsupported drivers keep the zero-copy direct-to-swapchain
    /// path from frame 0).
    [[nodiscard]] static bool IsDisplayEligibleNow(bool is_main_window, bool is_low_refresh_rate,
                                                   bool is_vsync_enabled,
                                                   double frame_limit_percent);

    FrontBuffer(const Instance& instance, Scheduler& scheduler);
    ~FrontBuffer();

    FrontBuffer(const FrontBuffer&) = delete;
    FrontBuffer& operator=(const FrontBuffer&) = delete;

    /// Presents one rendered offscreen frame into the pinned live front buffer, phase-locked to
    /// the target display's hardware VSync / CRTC idle window. Returns true if presented directly;
    /// returns false (and hides any front-buffer overlays) when ineligible, unsupported, or
    /// auto-disengaged so the caller seamlessly falls back to VkSwapchainKHR.
    [[nodiscard]] bool Present(const FrameInput& in, bool is_main_window, bool is_low_refresh_rate,
                               bool is_vsync_enabled, double frame_limit_percent,
                               VideoCore::FramePacer& pacer);

    /// Tears down the child ASurfaceControl and imported AHardwareBuffer when the parent
    /// ANativeWindow is being destroyed or recreated, and resets session policy state.
    void OnSurfaceLost();

    /// Hides the child ASurfaceControl overlay (without destroying GPU allocations) so the parent
    /// VkSwapchainKHR becomes visible immediately on fallback or mode switch.
    void Hide();

    /// Resets pacing/wrap policy state (e.g. on emulator reset or save-state load).
    void ResetPolicy();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace Vulkan
