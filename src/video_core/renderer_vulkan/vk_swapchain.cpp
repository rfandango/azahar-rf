// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <array>
#include <limits>
#include <utility>
#include "common/diagnostics.h"
#include "common/hitch_tracker.h"
#include "common/logging/log.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "common/trace_markers.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_swapchain.h"

MICROPROFILE_DEFINE(Vulkan_Acquire, "Vulkan", "Swapchain Acquire", MP_RGB(185, 66, 245));
MICROPROFILE_DEFINE(Vulkan_Present, "Vulkan", "Swapchain Present", MP_RGB(66, 185, 245));

namespace Vulkan {

namespace {

/// The share of the display's lines and columns to be drawn
u32 WantedOutputPercent() {
#ifdef ANDROID
    return Common::Diagnostics::ComparesHalfOutput()
               ? 50
               : Settings::values.output_resolution.GetValue();
#else
    return 100;
#endif
}

/// The native scale the images are made for (in 1/4096ths), or 0 where the share of the output
/// resolution is as small or smaller, or the screens are as large as the display
u32 AppliedNative(u32 native, u32 percent) {
    return native != 0 && native * 100 < percent * 4096 ? native : 0;
}

} // Anonymous namespace

bool Swapchain::IsOutputOutdated() const {
    const u32 percent = WantedOutputPercent();
    const u32 native = AppliedNative(native_scale.load(std::memory_order_relaxed), percent);
    if ((native == 0) != (applied_native == 0)) {
        return true;
    }
    if (native != 0) {
        // (Not for every small change, such as one of the layout by a pixel)
        return native * 50 > applied_native * 51 || native * 51 < applied_native * 50;
    }
    return output_percent != percent;
}

bool Swapchain::IsPresentModeOutdated() const {
    return speed_decides_mode && WantsUnpacedPresent(Settings::GetFrameLimit()) != applied_unpaced;
}

bool Swapchain::WantsUnpacedPresent(double frame_limit) {
    return frame_limit > 100 || frame_limit == 0; // 0 = unthrottled
}

void Swapchain::SetNativeScale(float scale) {
    const u32 value = scale > 0.f ? std::clamp(static_cast<u32>(scale * 4096.f + 0.5f), 1u, 4096u)
                                  : 0u;
    native_scale.store(value, std::memory_order_relaxed);
}

Swapchain::Swapchain(const Instance& instance_, u32 width, u32 height, vk::SurfaceKHR surface_,
                     bool low_refresh_rate)
    : instance{instance_}, surface{surface_} {
    FindPresentFormat();
    SetPresentMode();
    Create(width, height, surface, low_refresh_rate);
}

Swapchain::~Swapchain() {
    Destroy();
    instance.GetInstance().destroySurfaceKHR(surface);
}

void Swapchain::Create(u32 width_, u32 height_, vk::SurfaceKHR surface_, bool low_refresh_rate_) {
    width = width_;
    height = height_;
    surface = surface_;
    low_refresh_rate = low_refresh_rate_;
    needs_recreation = false;

    Destroy();

    SetPresentMode();
    if (needs_recreation) {
        return;
    }

    SetSurfaceProperties();
    if (needs_recreation) {
        return;
    }

    const std::array queue_family_indices = {
        instance.GetGraphicsQueueFamilyIndex(),
        instance.GetPresentQueueFamilyIndex(),
    };

    const bool exclusive = queue_family_indices[0] == queue_family_indices[1];
    const u32 queue_family_indices_count = exclusive ? 1u : 2u;
    const vk::SharingMode sharing_mode =
        exclusive ? vk::SharingMode::eExclusive : vk::SharingMode::eConcurrent;
    const vk::SwapchainCreateInfoKHR swapchain_info = {
        .surface = surface,
        .minImageCount = image_count,
        .imageFormat = surface_format.format,
        .imageColorSpace = surface_format.colorSpace,
        .imageExtent = extent,
        .imageArrayLayers = 1,
        .imageUsage = vk::ImageUsageFlagBits::eColorAttachment |
                      vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst,
        .imageSharingMode = sharing_mode,
        .queueFamilyIndexCount = queue_family_indices_count,
        .pQueueFamilyIndices = queue_family_indices.data(),
        .preTransform = transform,
        .compositeAlpha = composite_alpha,
        .presentMode = present_mode,
        .clipped = true,
        .oldSwapchain = nullptr,
    };

    try {
        swapchain = instance.GetDevice().createSwapchainKHR(swapchain_info);
    } catch (vk::SurfaceLostKHRError&) {
        LOG_ERROR(Render_Vulkan, "Surface lost during swapchain creation");
        needs_recreation = true;
        return;
    } catch (vk::SystemError& err) {
        LOG_CRITICAL(Render_Vulkan, "{}", err.what());
        throw;
    }

    refresh_period = {};
    if (instance.IsDisplayTimingSupported()) {
        vk::RefreshCycleDurationGOOGLE cycle{};
        if (instance.GetDevice().getRefreshCycleDurationGOOGLE(swapchain, &cycle) ==
            vk::Result::eSuccess) {
            refresh_period = std::chrono::nanoseconds{cycle.refreshDuration};
        }
    }

    SetupImages();
    RefreshSemaphores();
    LOG_INFO(Render_Vulkan, "Swapchain with {} images, present mode {}, refresh period {} ns",
             image_count, GetPresentModeName(), refresh_period.count());
}

bool Swapchain::AcquireNextImage() {
    if (needs_recreation) {
        return false;
    }

    MICROPROFILE_SCOPE(Vulkan_Acquire);
    CITRA_TRACE_SCOPE("vkAcquireNextImageKHR");
    const vk::Device device = instance.GetDevice();
    const vk::Result result =
        device.acquireNextImageKHR(swapchain, std::numeric_limits<u64>::max(),
                                   image_acquired[frame_index], VK_NULL_HANDLE, &image_index);

    switch (result) {
    case vk::Result::eSuccess:
        break;
    case vk::Result::eSuboptimalKHR:
    case vk::Result::eErrorSurfaceLostKHR:
    case vk::Result::eErrorOutOfDateKHR:
        needs_recreation = true;
        break;
    default:
        LOG_CRITICAL(Render_Vulkan, "Swapchain acquire returned unknown result {}", result);
        UNREACHABLE();
        break;
    }

    return !needs_recreation;
}

std::optional<u32> Swapchain::Acquire(vk::Semaphore semaphore,
                                      std::chrono::nanoseconds timeout) {
    if (needs_recreation) {
        return std::nullopt;
    }

    MICROPROFILE_SCOPE(Vulkan_Acquire);
    CITRA_TRACE_SCOPE("vkAcquireNextImageKHR");
    u32 image{};
    const vk::Result result = instance.GetDevice().acquireNextImageKHR(
        swapchain, static_cast<u64>(timeout.count()), semaphore, VK_NULL_HANDLE, &image);
    switch (result) {
    case vk::Result::eSuccess:
    case vk::Result::eSuboptimalKHR:
        // (An image that only suits the display less well is an image)
        return image;
    case vk::Result::eTimeout:
    case vk::Result::eNotReady:
        return std::nullopt;
    case vk::Result::eErrorSurfaceLostKHR:
    case vk::Result::eErrorOutOfDateKHR:
        needs_recreation = true;
        return std::nullopt;
    default:
        LOG_CRITICAL(Render_Vulkan, "Swapchain acquire returned unknown result {}", result);
        needs_recreation = true;
        return std::nullopt;
    }
}

void Swapchain::Present(u32 present_id, u64 desired_time) {
    Present(image_index, present_ready[image_index], present_id, desired_time);
    frame_index = (frame_index + 1) % image_count;
}

void Swapchain::Present(u32 image, vk::Semaphore ready, u32 present_id, u64 desired_time) {
    // Have the display record when it shows the image, and show it at the time asked for
    const vk::PresentTimeGOOGLE present_time = {
        .presentID = present_id,
        .desiredPresentTime = desired_time,
    };
    const vk::PresentTimesInfoGOOGLE present_times = {
        .swapchainCount = 1,
        .pTimes = &present_time,
    };
    const bool timed = present_id != 0 && instance.IsDisplayTimingSupported();

    const vk::PresentInfoKHR present_info = {
        .pNext = timed ? &present_times : nullptr,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &ready,
        .swapchainCount = 1,
        .pSwapchains = &swapchain,
        .pImageIndices = &image,
    };

    MICROPROFILE_SCOPE(Vulkan_Present);
    CITRA_TRACE_SCOPE("vkQueuePresentKHR");
    try {
        [[maybe_unused]] vk::Result result = instance.GetPresentQueue().presentKHR(present_info);
    } catch (vk::OutOfDateKHRError&) {
        needs_recreation = true;
        return;
    } catch (vk::SurfaceLostKHRError&) {
        needs_recreation = true;
        return;
    } catch (const vk::SystemError& err) {
        LOG_CRITICAL(Render_Vulkan, "Swapchain presentation failed {}", err.what());
        UNREACHABLE();
    }
}

std::span<const vk::PastPresentationTimingGOOGLE> Swapchain::TakePresentTimings() {
    if (!instance.IsDisplayTimingSupported() || !swapchain || needs_recreation) {
        return {};
    }
    u32 count = static_cast<u32>(past_timings.size());
    const vk::Result result = instance.GetDevice().getPastPresentationTimingGOOGLE(
        swapchain, &count, past_timings.data());
    if (result != vk::Result::eSuccess && result != vk::Result::eIncomplete) {
        return {};
    }
    return std::span{past_timings}.first(count);
}

void Swapchain::FindPresentFormat() {
    const auto formats = instance.GetPhysicalDevice().getSurfaceFormatsKHR(surface);

    // If there is a single undefined surface format, the device doesn't care, so we'll just use
    // RGBA.
    if (formats[0].format == vk::Format::eUndefined) {
        surface_format.format = vk::Format::eR8G8B8A8Unorm;
        surface_format.colorSpace = vk::ColorSpaceKHR::eSrgbNonlinear;
        return;
    }

    // Try to find a suitable format.
    for (const vk::SurfaceFormatKHR& sformat : formats) {
        vk::Format format = sformat.format;
        if (format != vk::Format::eR8G8B8A8Unorm && format != vk::Format::eB8G8R8A8Unorm) {
            continue;
        }

        surface_format.format = format;
        surface_format.colorSpace = sformat.colorSpace;
        return;
    }

    UNREACHABLE_MSG("Unable to find required swapchain format!");
}

void Swapchain::SetPresentMode() {
    speed_decides_mode = false;
    std::vector<vk::PresentModeKHR> modes;
    try {
        modes = instance.GetPhysicalDevice().getSurfacePresentModesKHR(surface);
    } catch (vk::SurfaceLostKHRError&) {
        LOG_ERROR(Render_Vulkan, "Surface lost during swapchain creation");
        needs_recreation = true;
        return;
    }

    const bool use_vsync =
        Settings::values.use_vsync.GetValue() &&
        !(Common::TraceMarkers::Experiments() & Common::TraceMarkers::LegacyPresentMode);
    const auto find_mode = [&modes](vk::PresentModeKHR requested) {
        const auto it =
            std::find_if(modes.begin(), modes.end(),
                         [&requested](vk::PresentModeKHR mode) { return mode == requested; });

        return it != modes.end();
    };

    present_mode = vk::PresentModeKHR::eFifo;
    const bool has_immediate = find_mode(vk::PresentModeKHR::eImmediate);
    const bool has_mailbox = find_mode(vk::PresentModeKHR::eMailbox);
    if (!has_immediate && !has_mailbox) {
        LOG_WARNING(Render_Vulkan, "Forcing Fifo present mode as no alternatives are available");
        return;
    }

    // If the user has disabled vsync use immediate mode for the least latency.
    // This may have screen tearing.
    if (!use_vsync) {
        present_mode =
            has_immediate ? vk::PresentModeKHR::eImmediate : vk::PresentModeKHR::eMailbox;
        return;
    }

    // The speed limit picks the mode from here on: the swapchain is to be made anew when it
    // changes across 100% (turbo on or off), see IsPresentModeOutdated. (A swapchain made at
    // the normal speed shows an image at each refresh at most, which holds turbo to the
    // display's rate, 200% on a 120 Hz display, whatever its limit.)
    applied_unpaced = WantsUnpacedPresent(Settings::GetFrameLimit());
    speed_decides_mode = !low_refresh_rate;

    // If vsync is enabled attempt to use mailbox mode in case the user wants to speedup/slowdown
    // the game. If mailbox is not available use immediate and warn about it.
    if (use_vsync && (applied_unpaced || low_refresh_rate)) {
        present_mode = has_mailbox ? vk::PresentModeKHR::eMailbox : vk::PresentModeKHR::eImmediate;
        if (!has_mailbox) {
            LOG_WARNING(
                Render_Vulkan,
                "Vsync enabled while frame limiting and no mailbox support, expect tearing");
        }
        return;
    }
}

void Swapchain::SetSurfaceProperties() {
    vk::SurfaceCapabilitiesKHR capabilities;
    try {
        capabilities = instance.GetPhysicalDevice().getSurfaceCapabilitiesKHR(surface);
    } catch (vk::SurfaceLostKHRError&) {
        LOG_ERROR(Render_Vulkan, "Surface lost during swapchain creation");
        needs_recreation = true;
        return;
    }

    extent = capabilities.currentExtent;
    if (capabilities.currentExtent.width == std::numeric_limits<u32>::max()) {
        extent.width = std::max(capabilities.minImageExtent.width,
                                std::min(capabilities.maxImageExtent.width, width));
        extent.height = std::max(capabilities.minImageExtent.height,
                                 std::min(capabilities.maxImageExtent.height, height));
    }

    // Select number of images in swap chain, we prefer one buffer in the background to work on
    image_count = capabilities.minImageCount + 1;
    if (IsFifo() && instance.IsDisplayTimingSupported()) {
        // Images are queued ahead of the refresh they are meant for: room for one more
        image_count++;
    }
    if (capabilities.maxImageCount > 0) {
        image_count = std::min(image_count, capabilities.maxImageCount);
    }

    // Where the panel lies turned, the images are made the way it lies and what is drawn
    // into them is turned instead (see GetPreRotation). Otherwise upright if possible.
    transform = vk::SurfaceTransformFlagBitsKHR::eIdentity;
    pre_rotation = 0;
    const bool turn_here =
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::LegacyDisplayRotation) == 0;
    if (turn_here && capabilities.currentTransform == vk::SurfaceTransformFlagBitsKHR::eRotate90) {
        pre_rotation = 90;
    } else if (turn_here &&
               capabilities.currentTransform == vk::SurfaceTransformFlagBitsKHR::eRotate180) {
        pre_rotation = 180;
    } else if (turn_here &&
               capabilities.currentTransform == vk::SurfaceTransformFlagBitsKHR::eRotate270) {
        pre_rotation = 270;
    }
    if (pre_rotation != 0) {
        transform = capabilities.currentTransform;
        if (pre_rotation != 180) {
            // The surface's size is given as it is seen, the images are as the panel lies
            std::swap(extent.width, extent.height);
        }
    } else if (!(capabilities.supportedTransforms & transform)) {
        transform = capabilities.currentTransform;
    }
    // Android shows an image of another size than its surface's enlarged to that, where it can with the
    // scaler of the display's hardware
    output_percent = WantedOutputPercent();
    applied_native = AppliedNative(native_scale.load(std::memory_order_relaxed), output_percent);
    if (applied_native != 0) {
        // As large as the screens are in the game's own pixels
        output_percent = 100;
        const auto reduce = [&](u32 size, u32 lowest, u32 highest) {
            const u32 reduced = std::max(
                static_cast<u32>((static_cast<u64>(size) * applied_native + 2048) / 4096) & ~1u,
                2u);
            return std::clamp(reduced, lowest, highest);
        };
        extent.width = reduce(extent.width, capabilities.minImageExtent.width,
                              capabilities.maxImageExtent.width);
        extent.height = reduce(extent.height, capabilities.minImageExtent.height,
                               capabilities.maxImageExtent.height);
    } else if (output_percent < 100) {
        applied_native = 0;
        const auto reduce = [&](u32 size, u32 lowest, u32 highest) {
            const u32 reduced = std::max((size * output_percent / 100) & ~1u, 2u);
            return std::clamp(reduced, lowest, highest);
        };
        extent.width = reduce(extent.width, capabilities.minImageExtent.width,
                              capabilities.maxImageExtent.width);
        extent.height = reduce(extent.height, capabilities.minImageExtent.height,
                               capabilities.maxImageExtent.height);
    }
    LOG_INFO(Render_Vulkan,
             "Swapchain: the surface is {}x{} and its transform {}; images of {}x{}, what is "
             "drawn into them turned by {} degrees",
             capabilities.currentExtent.width, capabilities.currentExtent.height,
             vk::to_string(capabilities.currentTransform), extent.width, extent.height,
             pre_rotation);

    // Opaque is not supported everywhere.
    composite_alpha = vk::CompositeAlphaFlagBitsKHR::eOpaque;
    if (!(capabilities.supportedCompositeAlpha & vk::CompositeAlphaFlagBitsKHR::eOpaque)) {
        composite_alpha = vk::CompositeAlphaFlagBitsKHR::eInherit;
    }
}

void Swapchain::Destroy() {
    vk::Device device = instance.GetDevice();
    if (swapchain) {
        device.destroySwapchainKHR(swapchain);
        swapchain = VK_NULL_HANDLE;
    }
    // (As many as there are: none, where the swapchain could not be made after the last time)
    for (const vk::Semaphore semaphore : image_acquired) {
        device.destroySemaphore(semaphore);
    }
    for (const vk::Semaphore semaphore : present_ready) {
        device.destroySemaphore(semaphore);
    }
    image_acquired.clear();
    present_ready.clear();
    images.clear();
}

void Swapchain::RefreshSemaphores() {
    const vk::Device device = instance.GetDevice();
    image_acquired.resize(image_count);
    present_ready.resize(image_count);

    for (vk::Semaphore& semaphore : image_acquired) {
        semaphore = device.createSemaphore({});
    }
    for (vk::Semaphore& semaphore : present_ready) {
        semaphore = device.createSemaphore({});
    }

    if (instance.HasDebuggingToolAttached()) {
        for (u32 i = 0; i < image_count; ++i) {
            SetObjectName(device, image_acquired[i], "Swapchain Semaphore: image_acquired {}", i);
            SetObjectName(device, present_ready[i], "Swapchain Semaphore: present_ready {}", i);
        }
    }
}

void Swapchain::SetupImages() {
    vk::Device device = instance.GetDevice();
    images = device.getSwapchainImagesKHR(swapchain);
    image_count = static_cast<u32>(images.size());

    if (instance.HasDebuggingToolAttached()) {
        for (u32 i = 0; i < image_count; ++i) {
            SetObjectName(device, images[i], "Swapchain Image {}", i);
        }
    }
}

} // namespace Vulkan
