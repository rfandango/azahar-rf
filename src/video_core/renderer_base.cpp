// Copyright 2015-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include "common/diagnostics.h"
#include "common/hitch_tracker.h"
#include "common/logging/log.h"
#include "common/settings.h"
#include "common/trace_markers.h"
#include "core/core.h"
#include "core/frontend/emu_window.h"
#include "core/hle/service/hid/hid.h"
#include "core/tracer/recorder.h"
#include "video_core/debug_utils/debug_utils.h"
#include "video_core/frame_state_dump.h"
#include "video_core/renderer_base.h"

namespace VideoCore {

RendererBase::RendererBase(Core::System& system_, Frontend::EmuWindow& window,
                           Frontend::EmuWindow* secondary_window_)
    : system{system_}, render_window{window}, secondary_window{secondary_window_} {}

RendererBase::~RendererBase() = default;

Common::ResolutionScale RendererBase::AskedResolutionScaleFactor() {
    const auto graphics_api = Settings::GetWorkingGraphicsAPI();
    if (graphics_api == Settings::GraphicsAPI::Software) {
        // Software renderer always render at native resolution
        return {};
    }

    const float scale_factor = Settings::values.resolution_factor.GetValue();
    return scale_factor != 0.f ? Common::ResolutionScale::Closest(scale_factor)
                               : render_window.GetFramebufferLayout().GetScalingRatio();
}

Common::ResolutionScale RendererBase::GetResolutionScaleFactor() {
    const Common::ResolutionScale asked = AskedResolutionScaleFactor();
    const u32 reduction = scale_reduction.load(std::memory_order_relaxed);
    return ResolutionPolicy::Reduced(
        asked, std::min(reduction, ResolutionPolicy::MostReduction(asked)));
}

Common::ResolutionScale RendererBase::GetBottomResolutionScaleFactor() {
    const Common::ResolutionScale top = GetResolutionScaleFactor();
    // (Where the screens are told apart: the Vulkan rasterizer tells the cache the display's
    // buffers, see VideoCore::RasterizerCache::SetScreenBuffers)
    if (Settings::GetWorkingGraphicsAPI() != Settings::GraphicsAPI::Vulkan) {
        return top;
    }
#ifdef CITRA_ENABLE_TRACE_MARKERS
    // For measuring: debug.azahar.bottom_scale, the scale in quarters (16 is 4x), comes before
    // the setting where it is set; nothing or 0 leaves it to the setting. Read anew every so
    // many calls, so that it can be changed while a game runs (the cache asks once a frame).
    static std::atomic<u32> steps{0};
    static std::atomic<u32> calls{0};
    if ((calls.fetch_add(1, std::memory_order_relaxed) & 31) == 0) {
        const auto value = Common::Diagnostics::Property("debug.azahar.bottom_scale");
        const unsigned long asked =
            value && !value->empty() ? std::strtoul(value->c_str(), nullptr, 10) : 0;
        steps.store(asked > 18 * Common::ResolutionScale::STEPS ? 0 : static_cast<u32>(asked),
                    std::memory_order_relaxed);
    }
    if (const u32 own = steps.load(std::memory_order_relaxed);
        own >= Common::ResolutionScale::STEPS) {
        return Common::ResolutionScale::FromSteps(own);
    }
#endif
    // The setting: 0 for the top screen's scale, which dynamic resolution lowers and raises
    // for both screens; a scale of its own stays as it is set
    const float own = Settings::values.bottom_resolution_factor.GetValue();
    return own >= 1.f ? Common::ResolutionScale::Closest(own) : top;
}

void RendererBase::GovernResolution() {
    const bool governs = Settings::values.dynamic_resolution.GetValue();
    // Also followed for the model of the console's GPU time, see ModelledGpuCostsFrames
    const bool models = Settings::values.simulate_3ds_gpu_timings.GetValue();
    const auto busy = TakeGpuTime(governs || models || Common::Hitches::IsEnabled() ||
                                  gpu_time_wanted.load(std::memory_order_relaxed));
    last_vblank_gpu_ns.store(busy ? busy->count() : 0, std::memory_order_relaxed);
    if (!busy) {
        scale_reduction.store(0, std::memory_order_relaxed);
        resolution_policy.CloseWindow();
        modelled_gpu_costs_frames.store(false, std::memory_order_relaxed);
        return;
    }

    const double limit = Settings::GetFrameLimit() / 100.0;
    ResolutionPolicy::WindowMetrics metrics{};
    if (!resolution_policy.AccumulateVBlank(
            std::chrono::steady_clock::now(), *busy, system.frame_limiter.LastIntervalWork(),
            system.frame_limiter.LastIntervalEmulated(), system.perf_stats->GetGameFrameCount(),
            limit, metrics)) {
        return;
    }

    const Common::ResolutionScale asked = AskedResolutionScaleFactor();
    const u32 current_reduction = scale_reduction.load(std::memory_order_relaxed);
    const bool current_model_costs = modelled_gpu_costs_frames.load(std::memory_order_relaxed);

    const auto decision = resolution_policy.EvaluateWindow(
        metrics, asked, current_reduction, governs, models, current_model_costs, limit);

    if (decision.model_changed) {
        modelled_gpu_costs_frames.store(decision.model_costs_frames, std::memory_order_relaxed);
        LOG_INFO(Render,
                 "Host GPU {:.0f}% busy with {:.2f} frames of the game a VBlank{}: the model "
                 "of the console's GPU time {}",
                 metrics.load * 100.f, metrics.frame_rate,
                 metrics.behind ? ", the emulation behind" : "",
                 current_model_costs ? "is kept from costing the game VBlanks from now on"
                                     : "sets the game's pace from now on");
    } else if (!models) {
        modelled_gpu_costs_frames.store(false, std::memory_order_relaxed);
    }

    const u32 shown_reduction =
        std::min(current_reduction, ResolutionPolicy::MostReduction(asked));
    Common::Hitches::SetHostGpu({
        .load = metrics.load,
        .waited = metrics.waited,
        .scale = ResolutionPolicy::Reduced(asked, shown_reduction).Factor(),
        .asked_scale = asked.Factor(),
    });

    if (decision.reduction != current_reduction) {
        scale_reduction.store(decision.reduction, std::memory_order_relaxed);
    }
    if (decision.scale_action == ResolutionPolicy::ScaleAction::Lowered) {
        LOG_INFO(Render,
                 "Resolution scale lowered to {}x of {}x: the GPU was at work {:.0f}% of "
                 "the time and the emulation waited for it {:.0f}%",
                 ResolutionPolicy::Reduced(asked, decision.reduction), asked,
                 100.0f * metrics.load, 100.0f * metrics.waited);
    } else if (decision.scale_action == ResolutionPolicy::ScaleAction::RaisedRoom ||
               decision.scale_action == ResolutionPolicy::ScaleAction::RaisedTry) {
        const bool room = decision.scale_action == ResolutionPolicy::ScaleAction::RaisedRoom;
        LOG_INFO(Render,
                 "Resolution scale raised to {}x of {}x ({}): the GPU was at work {:.0f}% of "
                 "the time",
                 ResolutionPolicy::Reduced(asked, decision.reduction), asked,
                 room ? "room for it" : "as a try", 100.0f * metrics.load);
    }
}

u8 RendererBase::GetSampleCount() const {
    return Settings::GetAntiAliasingSampleCount(Settings::values.antialiasing.GetValue());
}

void RendererBase::UpdateCurrentFramebufferLayout(bool is_portrait_mode) {
    const auto update_layout = [is_portrait_mode](Frontend::EmuWindow& window) {
        const Layout::FramebufferLayout& layout = window.GetFramebufferLayout();
        window.UpdateCurrentFramebufferLayout(layout.width, layout.height, is_portrait_mode);
    };
    update_layout(render_window);
    if (secondary_window != nullptr) {
        update_layout(*secondary_window);
    }
}

namespace {

/// VBlanks without a known change after which an image is presented at every VBlank again. A
/// game that stopped swapping buffers may be drawing into the ones on display, and what else
/// goes into the image (settings, for one) is not followed either.
constexpr u32 MAX_UNCHANGED_VBLANKS = 6;

bool SameLayout(const Layout::FramebufferLayout& a, const Layout::FramebufferLayout& b) {
    return a.width == b.width && a.height == b.height &&
           a.top_screen_enabled == b.top_screen_enabled &&
           a.bottom_screen_enabled == b.bottom_screen_enabled && a.top_screen == b.top_screen &&
           a.bottom_screen == b.bottom_screen && a.is_rotated == b.is_rotated &&
           a.additional_screen_enabled == b.additional_screen_enabled &&
           a.additional_screen_is_bottom == b.additional_screen_is_bottom &&
           a.additional_screen == b.additional_screen && a.top_opacity == b.top_opacity &&
           a.bottom_opacity == b.bottom_opacity;
}

} // Anonymous namespace

bool RendererBase::ShouldPresentImage() {
    const bool screen_changed = screen_revision != presented_revision;
    presented_revision = screen_revision;
    unchanged_vblanks = screen_changed ? 0 : unchanged_vblanks + 1;

    const Layout::FramebufferLayout& layout = render_window.GetFramebufferLayout();
    bool layout_changed = !SameLayout(layout, presented_layout);
    presented_layout = layout;
    if (secondary_window) {
        const Layout::FramebufferLayout& secondary = secondary_window->GetFramebufferLayout();
        layout_changed |= !SameLayout(secondary, presented_secondary_layout);
        presented_secondary_layout = secondary;
    }

    const bool requested = settings.screenshot_requested || settings.bg_color_update_requested ||
                           settings.shader_update_requested;
    return screen_changed || layout_changed || requested ||
           unchanged_vblanks >= MAX_UNCHANGED_VBLANKS;
}

void RendererBase::EndFrame() {
    EndFrameParts(true, true);
}

void RendererBase::EndEmulatedFrame() {
    EndFrameParts(true, false);
}

void RendererBase::EndGpuFrame() {
    EndFrameParts(false, true);
}

void RendererBase::EndFrameParts(bool emulation, bool gpu) {
    if (emulation) {
        // One "EmuFrame" async slice per emulated VBlank period, excluding GPU throttling and
        // frame limiting below.
        CITRA_TRACE_ASYNC_END("EmuFrame", current_frame);
        CITRA_TRACE_END_FRAME();
        CITRA_FRAME_DUMP_VBLANK();
        Common::Hitches::EndVBlank();

        current_frame++;

        system.perf_stats->NotePresentedSystemTime(system.CoreTiming().GetGlobalTimeUs());
        system.perf_stats->EndSystemFrame();

        render_window.PollEvents();
    }

    if (gpu) {
        // Wait for the GPU to finish and to be at most one game frame behind.
        // Below 60 FPS a guest frame spans several VBlanks, and its GPU work may still run
        // while the next one is emulated.
        const u64 game_frames = system.perf_stats->GetGameFrameCount();
        if (game_frames != limited_game_frames) {
            limited_game_frames = game_frames;
            if (Settings::values.use_limit_frames_ahead_of_gpu.GetValue() ||
                AlwaysLimitsFramesAheadOfGpu()) {
                CITRA_TRACE_SCOPE("LimitFramesAheadOfGpu");
                CITRA_HITCH_SCOPE_ABSORB(GpuBehind);
                if (resolution_policy.IsWindowOpen()) {
                    const auto wait_start = std::chrono::steady_clock::now();
                    LimitFramesAheadOfGpu();
                    resolution_policy.NoteGpuWait(std::chrono::steady_clock::now() - wait_start);
                } else {
                    LimitFramesAheadOfGpu();
                }
            }
        }
    }

    if (emulation) {
        {
            CITRA_TRACE_SCOPE("FrameLimiter");
            CITRA_HITCH_SCOPE_ABSORB(Limiter);
            system.frame_limiter.DoFrameLimiting(system.CoreTiming().GetGlobalTimeUs());
        }
        system.CoreTiming().GovernProcessorClock(
            system.frame_limiter.LastIntervalEmulated(), system.frame_limiter.LastIntervalWork(),
            system.frame_limiter.LastIntervalCpu(), Settings::GetFrameLimit() / 100.0);
    }
    if (gpu) {
        GovernResolution();
    }

    if (emulation) {
        // On fast enough devices, the time limiter sleep spans most of the 16ms period
        // between VBlank events. If an input event lands in that period, then the change
        // will not reflect in HID until the next HID event. For applications that only
        // check the input just after VBlank, it will cause them to lose the event until
        // the next frame. Sacrifice HID timing accuracy for input latency by triggering
        // the event just after VBlank (frame limiting behaviour is not accurate anyways).
        if (const auto hid = Service::HID::GetModule(system)) {
            hid->RestartPadUpdates();
        }

        system.perf_stats->BeginSystemFrame();
        CITRA_TRACE_ASYNC_BEGIN("EmuFrame", current_frame);
    }
}

bool RendererBase::IsScreenshotPending() const {
    return settings.screenshot_requested;
}

void RendererBase::RequestScreenshot(void* data, std::function<void(bool)> callback,
                                     const Layout::FramebufferLayout& layout) {
    if (settings.screenshot_requested) {
        LOG_ERROR(Render, "A screenshot is already requested or in progress, ignoring the request");
        return;
    }
    settings.screenshot_bits = data;
    settings.screenshot_complete_callback = callback;
    settings.screenshot_framebuffer_layout = layout;
    settings.screenshot_requested = true;
}
} // namespace VideoCore
