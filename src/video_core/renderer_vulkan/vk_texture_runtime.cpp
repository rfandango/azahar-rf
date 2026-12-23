// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include "common/hitch_tracker.h"
#include "video_core/renderer_vulkan/vk_texture_runtime.h"

#include <algorithm>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <tuple>
#include <vector>
#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <vulkan/vulkan.hpp>
#include "video_core/custom_textures/custom_tex_manager.h"
#include "video_core/rasterizer_cache/pixel_format.h"
#include "video_core/rasterizer_cache/surface_params.h"
#include "video_core/renderer_vulkan/vk_blit_helper.h"
#include "video_core/renderer_vulkan/vk_descriptor_update_queue.h"
#include "video_core/renderer_vulkan/vk_stream_buffer.h"

#include <fmt/format.h>
#include "common/alignment.h"
#include "common/literals.h"
#include "common/microprofile.h"
#include "common/scope_exit.h"
#include "common/trace_markers.h"
#include "core/memory.h"
#include "video_core/custom_textures/material.h"
#include "video_core/frame_state_dump.h"
#include "video_core/rasterizer_cache/texture_codec.h"
#include "video_core/rasterizer_cache/utils.h"
#include "video_core/renderer_vulkan/pica_to_vk.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_render_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_runtime.h"

#include <vk_mem_alloc.h>
#include <vulkan/vulkan_format_traits.hpp>

MICROPROFILE_DEFINE(Vulkan_ImageAlloc, "Vulkan", "Texture Allocation", MP_RGB(192, 52, 235));

namespace Vulkan {

namespace {

using VideoCore::MapType;
using VideoCore::PixelFormat;
using VideoCore::SurfaceType;
using VideoCore::TextureType;
using namespace Common::Literals;

struct RecordParams {
    vk::ImageAspectFlags aspect;
    vk::Filter filter;
    vk::PipelineStageFlags pipeline_flags;
    vk::AccessFlags src_access;
    vk::AccessFlags dst_access;
    vk::Image src_image;
    vk::Image dst_image;
};

// Defined with the blits that wait, see TextureRuntime::BlitTextures
bool IsOneToOne(const VideoCore::TextureBlit& blit);
Common::Rectangle<u32> SourceOf(const VideoCore::TextureBlit& blit,
                                const Common::Rectangle<u32>& rect);

vk::Filter MakeFilter(VideoCore::PixelFormat pixel_format) {
    switch (pixel_format) {
    case VideoCore::PixelFormat::D16:
    case VideoCore::PixelFormat::D24:
    case VideoCore::PixelFormat::D24S8:
        return vk::Filter::eNearest;
    default:
        return vk::Filter::eLinear;
    }
}

[[nodiscard]] vk::ClearValue MakeClearValue(VideoCore::ClearValue clear) {
    static_assert(sizeof(VideoCore::ClearValue) == sizeof(vk::ClearValue));

    vk::ClearValue value{};
    std::memcpy(&value, &clear, sizeof(vk::ClearValue));
    return value;
}

[[nodiscard]] vk::ClearColorValue MakeClearColorValue(Common::Vec4f color) {
    return vk::ClearColorValue{
        .float32 = std::array{color[0], color[1], color[2], color[3]},
    };
}

[[nodiscard]] vk::ClearDepthStencilValue MakeClearDepthStencilValue(VideoCore::ClearValue clear) {
    return vk::ClearDepthStencilValue{
        .depth = clear.depth,
        .stencil = clear.stencil,
    };
}

u32 UnpackDepthStencil(const VideoCore::StagingData& data, vk::Format dest) {
    u32 depth_offset = 0;
    u32 stencil_offset = 4 * data.size / 5;
    const auto& mapped = data.mapped;

    switch (dest) {
    case vk::Format::eD24UnormS8Uint: {
        for (; stencil_offset < data.size; depth_offset += 4) {
            u8* ptr = mapped.data() + depth_offset;
            const u32 d24s8 = VideoCore::LoadFromBytes<u32>(ptr);
            const u32 d24 = d24s8 >> 8;
            mapped[stencil_offset] = d24s8 & 0xFF;
            std::memcpy(ptr, &d24, 4);
            stencil_offset++;
        }
        break;
    }
    case vk::Format::eD32SfloatS8Uint: {
        for (; stencil_offset < data.size; depth_offset += 4) {
            u8* ptr = mapped.data() + depth_offset;
            const u32 d24s8 = VideoCore::LoadFromBytes<u32>(ptr);
            const float d32 = (d24s8 >> 8) / 16777215.f;
            mapped[stencil_offset] = d24s8 & 0xFF;
            std::memcpy(ptr, &d32, 4);
            stencil_offset++;
        }
        break;
    }
    default:
        LOG_ERROR(Render_Vulkan, "Unimplemented convertion for depth format {}",
                  vk::to_string(dest));
        UNREACHABLE();
    }

    ASSERT(depth_offset == 4 * data.size / 5);
    return depth_offset;
}

void MakeInitBarriers(vk::ImageAspectFlags aspect, u32 num_images,
                      std::span<const vk::Image> images,
                      std::span<vk::ImageMemoryBarrier> out_barriers) {
    for (u32 i = 0; i < num_images; i++) {
        out_barriers[i] = vk::ImageMemoryBarrier{
            .srcAccessMask = vk::AccessFlagBits::eNone,
            .dstAccessMask = vk::AccessFlagBits::eNone,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = images[i],
            .subresourceRange{
                .aspectMask = aspect,
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        };
    }
}

void MakeInitBarriers(vk::ImageAspectFlags aspect, std::span<const vk::Image> images,
                      std::span<vk::ImageMemoryBarrier> out_barriers) {
    MakeInitBarriers(aspect, images.size(), images, out_barriers);
}

/// Whether a new image of this format is written once in full when it is made, see InitImages.
/// Not one in a block-compressed format, which cannot be cleared and is uploaded whole.
bool WritesNewImages(vk::Format format) {
    return !vk::isCompressed(format) &&
           (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::UnwrittenImages) == 0;
}

/// Brings new images into the layout they are used in (at most four), and writes the ones in
/// `written` once in full.
///
/// An image nothing was written to is not harmless to draw into or to load. Where the GPU
/// keeps side data for an image (an Adreno's framebuffer compression has flags for every block
/// of pixels, which it consults when it writes into a block and not only when it reads one), a
/// new image has there whatever its memory held before, and once a game has run a while the
/// memory of a new image is memory the allocator has handed out before. A render pass that
/// begins on such an image without a clear (its first draw covers the viewport, or it loads
/// what is there) has the GPU take those bytes for flags. With a Turnip that does not
/// initialise them itself, an Adreno 650 locked up so that the whole device reset: Shinobi 3D
/// at the scene change after its opening video, four times out of four (2026-11-23); the
/// image was the second image of a colour target, made for a full-screen effect that samples
/// what it draws over. Clearing all of an image writes every block and its flags.
void InitImages(vk::CommandBuffer cmdbuf, vk::ImageAspectFlags aspect,
                std::span<const vk::Image> images, std::span<const vk::Image> written) {
    std::array<vk::ImageMemoryBarrier, 4> barriers;
    MakeInitBarriers(aspect, images, barriers);
    if (!written.empty()) {
        for (std::size_t i = 0; i < images.size(); i++) {
            barriers[i].dstAccessMask = vk::AccessFlagBits::eTransferWrite;
        }
    }
    cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                           written.empty() ? vk::PipelineStageFlagBits::eTopOfPipe
                                           : vk::PipelineStageFlagBits::eTransfer,
                           vk::DependencyFlagBits::eByRegion, 0, nullptr, 0, nullptr,
                           static_cast<u32>(images.size()), barriers.data());
    const vk::ImageSubresourceRange range = {
        .aspectMask = aspect,
        .baseMipLevel = 0,
        .levelCount = VK_REMAINING_MIP_LEVELS,
        .baseArrayLayer = 0,
        .layerCount = VK_REMAINING_ARRAY_LAYERS,
    };
    for (const vk::Image image : written) {
        if (aspect & vk::ImageAspectFlagBits::eColor) {
            cmdbuf.clearColorImage(image, vk::ImageLayout::eGeneral, vk::ClearColorValue{}, range);
        } else {
            cmdbuf.clearDepthStencilImage(image, vk::ImageLayout::eGeneral,
                                          vk::ClearDepthStencilValue{}, range);
        }
    }
}

vk::ImageSubresourceRange MakeSubresourceRange(vk::ImageAspectFlags aspect, u32 level = 0,
                                               u32 levels = 1, u32 layer = 0) {
    return vk::ImageSubresourceRange{
        .aspectMask = aspect,
        .baseMipLevel = level,
        .levelCount = levels,
        .baseArrayLayer = layer,
        .layerCount = VK_REMAINING_ARRAY_LAYERS,
    };
}

/// The colour format a plain image of a depth format's size is measured with, see
/// ReportCompression
vk::Format PlainTwinFormat(vk::Format format) {
    switch (format) {
    case vk::Format::eD16Unorm:
        return vk::Format::eR16Uint;
    case vk::Format::eD32SfloatS8Uint:
        return vk::Format::eR32G32Uint;
    default:
        return vk::Format::eR32Uint;
    }
}

/// Says in the log, once for each kind of render target, whether the driver compresses it. The
/// kind is probed at 1024x1024, where compression's metadata (about a 256th of the pixels'
/// bytes) is clearly more than what sizes are rounded to. A colour image is held against the
/// same image with views of any format, which a driver cannot compress. A depth image keeps
/// its compression that way (it has no other format to be viewed as), so it is held against a
/// plain colour image of as many bytes a pixel, plus the buffer Turnip keeps with every depth
/// image for its early depth test (LRZ: 16 bits for each 8x8 block, rows and columns in 32s).
/// The depth buffer's compression on the Adreno 610 is what this is for: unknown for both
/// drivers there.
void ReportCompression(const Instance& instance, const vk::ImageCreateInfo& info) {
    if (info.mipLevels != 1 || info.samples != vk::SampleCountFlagBits::e1 ||
        !(info.usage & (vk::ImageUsageFlagBits::eColorAttachment |
                        vk::ImageUsageFlagBits::eDepthStencilAttachment))) {
        return;
    }
    static std::mutex mutex;
    static std::vector<std::tuple<vk::Format, vk::ImageUsageFlags, vk::ImageCreateFlags, bool>>
        seen;
    std::scoped_lock lock{mutex};
    const auto kind = std::make_tuple(info.format, info.usage, info.flags, info.pNext != nullptr);
    if (seen.size() >= 16 || std::ranges::find(seen, kind) != seen.end()) {
        return;
    }
    seen.push_back(kind);
    const vk::Device device = instance.GetDevice();
    constexpr u32 SIDE = 1024;
    const auto measure = [&](vk::ImageCreateInfo probe) -> vk::DeviceSize {
        probe.extent = vk::Extent3D{SIDE, SIDE, 1};
        try {
            const vk::Image image = device.createImage(probe);
            const vk::DeviceSize size = device.getImageMemoryRequirements(image).size;
            device.destroyImage(image);
            return size;
        } catch (const vk::SystemError&) {
            return 0;
        }
    };
    const bool depth = static_cast<bool>(info.usage & vk::ImageUsageFlagBits::eDepthStencilAttachment);
    const vk::DeviceSize size = measure(info);
    vk::ImageCreateInfo plain_info = info;
    plain_info.pNext = nullptr;
    plain_info.flags |= vk::ImageCreateFlagBits::eMutableFormat;
    vk::DeviceSize plain = 0;
    vk::DeviceSize extra = 0;
    if (depth) {
        plain_info.format = PlainTwinFormat(info.format);
        plain_info.usage = vk::ImageUsageFlagBits::eColorAttachment |
                           vk::ImageUsageFlagBits::eTransferSrc |
                           vk::ImageUsageFlagBits::eTransferDst;
        plain = measure(plain_info);
        if (instance.GetDriverID() == vk::DriverIdKHR::eMesaTurnip) {
            const auto blocks = [](u32 pixels) { return Common::AlignUp((pixels + 7) / 8, 32u); };
            extra = vk::DeviceSize{blocks(SIDE)} * blocks(SIDE) * 2;
        }
    } else {
        plain = measure(plain_info);
    }
    // What is left of a depth image without compression is what the depth-test buffer's own
    // bookkeeping and the rounding to pages come to (4 KiB at most); compression's metadata at
    // this size is 8 KiB or more
    constexpr vk::DeviceSize LEFT_WITH_METADATA = 6 * 1024;
    const char* verdict = "not known";
    if (size != 0 && plain != 0 && !depth) {
        verdict = size > plain ? "compressed" : "not compressed";
    } else if (size != 0 && plain != 0 && extra != 0) {
        const vk::DeviceSize left = size > plain + extra ? size - plain - extra : 0;
        verdict = left >= LEFT_WITH_METADATA ? "compressed" : "not compressed";
    } else if (depth && size != 0 && plain != 0) {
        verdict = "see the sizes (the depth-test buffer of this driver is not known)";
    }
    LOG_INFO(Render_Vulkan,
             "Images: {} targets like one of {}x{} ({}{}): at 1024x1024 {} KiB, a plain image {} "
             "KiB{}: {}",
             vk::to_string(info.format), info.extent.width, info.extent.height,
             vk::to_string(info.usage),
             info.pNext ? ", with its stencil's own use or a list of view formats" : "",
             size / 1024, plain / 1024,
             extra != 0 ? fmt::format(" and {} KiB for the early depth test", extra / 1024) : "",
             verdict);
}

} // Anonymous namespace

void Handle::Create(u32 width, u32 height, u32 levels, TextureType type, vk::Format format,
                    vk::SampleCountFlagBits samples, vk::ImageUsageFlags usage,
                    vk::ImageCreateFlags flags, vk::ImageAspectFlags aspect, bool need_format_list,
                    std::string_view debug_name, bool stencil_sampled) {

    Destroy();

    const bool is_cube_map = type == TextureType::CubeMap && instance.IsLayeredRenderingSupported();
    if (!is_cube_map) {
        flags &= ~vk::ImageCreateFlagBits::eCubeCompatible;
    }

    this->width = width;
    this->height = height;
    this->levels = levels;
    this->layers = is_cube_map ? 6 : 1;

    const std::array format_list = {
        vk::Format::eR8G8B8A8Unorm,
        vk::Format::eR32Uint,
    };
    const vk::ImageFormatListCreateInfo image_format_list = {
        .viewFormatCount = static_cast<u32>(format_list.size()),
        .pViewFormats = format_list.data(),
    };

    // What the stencil is used for, where that is less than what the depth is used for
    const vk::ImageStencilUsageCreateInfo stencil_usage = {
        .stencilUsage =
            usage & ~(vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eInputAttachment),
    };
    const bool separate_stencil = !stencil_sampled && !need_format_list &&
                                  instance.IsSeparateStencilUsageSupported() &&
                                  static_cast<bool>(aspect & vk::ImageAspectFlagBits::eStencil) &&
                                  stencil_usage.stencilUsage != usage;
    const void* const next =
        need_format_list ? static_cast<const void*>(&image_format_list)
                         : (separate_stencil ? static_cast<const void*>(&stencil_usage) : nullptr);

    const vk::ImageCreateInfo image_info = {
        .pNext = next,
        .flags = flags,
        .imageType = vk::ImageType::e2D,
        .format = format,
        .extent = {width, height, 1},
        .mipLevels = levels,
        .arrayLayers = layers,
        .samples = samples,
        .usage = usage,
    };

    const VmaAllocationCreateInfo alloc_info = {
        .flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        .requiredFlags = 0,
        .preferredFlags = 0,
        .pool = VK_NULL_HANDLE,
        .pUserData = nullptr,
    };

    VkImage unsafe_image{};
    VkImageCreateInfo unsafe_image_info = static_cast<VkImageCreateInfo>(image_info);

    // From the blocks asked for ahead where it can be, so that this thread does not wait for the
    // kernel to hand memory over
    ImageMemory* const blocks = instance.Images();
    if (!blocks || !blocks->Create(unsafe_image_info, unsafe_image, place)) {
        VkResult result = vmaCreateImage(instance.GetAllocator(), &unsafe_image_info, &alloc_info,
                                         &unsafe_image, &allocation, nullptr);
        if (result != VK_SUCCESS) [[unlikely]] {
            LOG_CRITICAL(Render_Vulkan, "Failed allocating image with error {}", result);
            UNREACHABLE();
        }
    }

    image = vk::Image{unsafe_image};
    ReportCompression(instance, image_info);

    const vk::ImageViewCreateInfo view_info = {
        .image = image,
        .viewType = is_cube_map ? vk::ImageViewType::eCube : vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange{
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    };
    image_views[ViewType::Sample] = instance.GetDevice().createImageView(view_info);
    if (levels == 1) {
        image_views[ViewType::Mip0] = image_views[ViewType::Sample];
    }

    if (!debug_name.empty() && instance.HasDebuggingToolAttached()) {
        SetObjectName(instance.GetDevice(), image, debug_name);
        SetObjectName(instance.GetDevice(), image_views[ViewType::Sample], "{} View({})",
                      debug_name, vk::to_string(aspect));
    }
}

void Handle::Destroy() {
    const auto device = instance.GetDevice();

    // Image views
    if (auto view = image_views[ViewType::Sample]) {
        device.destroyImageView(view);
    }
    if (auto view = image_views[ViewType::Mip0]; view && view != image_views[ViewType::Sample]) {
        device.destroyImageView(view);
    }
    if (auto view = image_views[ViewType::Storage]) {
        device.destroyImageView(view);
    }
    if (auto view = image_views[ViewType::Depth]) {
        device.destroyImageView(view);
    }
    if (auto view = image_views[ViewType::Stencil]) {
        device.destroyImageView(view);
    }
    if (auto view = image_views[ViewType::Opaque]) {
        device.destroyImageView(view);
    }

    image_views = {};

    if (framebuffer) {
        device.destroyFramebuffer(framebuffer);
        framebuffer = VK_NULL_HANDLE;
    }

    if (place) {
        instance.Images()->Destroy(image, place);
    } else if (allocation) {
        vmaDestroyImage(instance.GetAllocator(), image, allocation);
    }

    image = VK_NULL_HANDLE;
    allocation = VK_NULL_HANDLE;
}

TextureRuntime::TextureRuntime(Memory::MemorySystem& memory_, const Instance& instance,
                               Scheduler& scheduler, RenderManager& renderpass_cache,
                               DescriptorUpdateQueue& update_queue, u32 num_swapchain_images_)
    : memory{memory_}, instance{instance}, scheduler{scheduler},
      renderpass_cache{renderpass_cache},
      blit_helper{instance, scheduler, renderpass_cache, update_queue},
      upload_buffer{instance, scheduler, vk::BufferUsageFlagBits::eTransferSrc,
                    instance.GetMemoryBudget().upload_buffer_bytes, BufferType::Upload},
      download_buffer{instance, scheduler,
                      vk::BufferUsageFlagBits::eTransferDst |
                          vk::BufferUsageFlagBits::eStorageBuffer,
                      instance.GetMemoryBudget().download_buffer_bytes, BufferType::Download},
      num_swapchain_images{num_swapchain_images_}, etc_block_traits{instance.GetEtcBlockTraits()} {}

TextureRuntime::~TextureRuntime() = default;

VideoCore::StagingData TextureRuntime::FindStaging(u32 size, bool upload) {
    StreamBuffer& buffer = upload ? upload_buffer : download_buffer;
    const auto [data, offset, invalidate] = buffer.Map(size, 16);
    return VideoCore::StagingData{
        .size = size,
        .offset = offset,
        .mapped = std::span{data, size},
    };
}

void TextureRuntime::InvalidateStaging(const VideoCore::StagingData& staging) {
    download_buffer.Invalidate(staging.offset, staging.size);
}

u64 TextureRuntime::GetResourceTick() {
    return scheduler.GetMasterSemaphore()->CurrentTick();
}

u64 TextureRuntime::GetResourceFreeTick() {
    // Ensure we are getting the latest GpuTick value to reduce garbage-collection latency and
    // allows the deletion of resources immediately when they are done being used.
    scheduler.GetMasterSemaphore()->Refresh();
    return scheduler.GetMasterSemaphore()->KnownGpuTick();
}

void TextureRuntime::Finish() {
    scheduler.Flush();
}

void TextureRuntime::Retire(Handle&& handle) {
    retired.emplace_back(std::move(handle), GetResourceTick());
}

void TextureRuntime::FreeRetired() {
    if (retired.empty()) {
        return;
    }
    // As for the surfaces the cache has sentenced: one used in a tick the GPU has not finished
    // stays. Destroyed before it is dropped from the list, because moving a Handle onto
    // another does not release what the other holds.
    const u64 free_tick = GetResourceFreeTick();
    for (auto& [handle, last_used_tick] : retired) {
        if (free_tick > last_used_tick) {
            handle.Destroy();
        }
    }
    std::erase_if(retired, [free_tick](const auto& entry) { return free_tick > entry.second; });
}

void TextureRuntime::NoteStorageUse(PAddr addr, u32 width, u32 height, bool r32_view) {
    // A game has a handful of these at a time. What is noted and no longer true costs one
    // surface its framebuffer compression until it leaves the list.
    static constexpr std::size_t MAX_STORAGE_USES = 64;
    const StorageUse use{addr, width, height};
    if (r32_view && std::ranges::find(r32_view_uses, use) == r32_view_uses.end()) {
        r32_view_uses.push_back(use);
    }
    if (std::ranges::find(storage_uses, use) != storage_uses.end()) {
        return;
    }
    if (storage_uses.size() == MAX_STORAGE_USES) {
        std::erase(r32_view_uses, storage_uses.front());
        storage_uses.erase(storage_uses.begin());
    }
    storage_uses.push_back(use);
}

TextureRuntime::StorageNeed TextureRuntime::HadStorageUse(PAddr addr, u32 width,
                                                          u32 height) const {
    const StorageUse use{addr, width, height};
    if (std::ranges::find(storage_uses, use) == storage_uses.end()) {
        return StorageNeed::None;
    }
    return std::ranges::find(r32_view_uses, use) != r32_view_uses.end() ? StorageNeed::R32View
                                                                        : StorageNeed::Writes;
}

void TextureRuntime::NoteStencilUse(PAddr addr, u32 width, u32 height) {
    static constexpr std::size_t MAX_STENCIL_USES = 64;
    const StorageUse use{addr, width, height};
    if (std::ranges::find(stencil_uses, use) != stencil_uses.end()) {
        return;
    }
    if (stencil_uses.size() == MAX_STENCIL_USES) {
        stencil_uses.erase(stencil_uses.begin());
    }
    stencil_uses.push_back(use);
}

bool TextureRuntime::HadStencilUse(PAddr addr, u32 width, u32 height) const {
    return std::ranges::find(stencil_uses, StorageUse{addr, width, height}) != stencil_uses.end();
}

void TextureRuntime::NoteCostlySwaps(PAddr addr, u32 width, u32 height) {
    static constexpr std::size_t MAX_COSTLY_SWAP_USES = 64;
    const StorageUse use{addr, width, height};
    if (std::ranges::find(costly_swap_uses, use) != costly_swap_uses.end()) {
        return;
    }
    if (costly_swap_uses.size() == MAX_COSTLY_SWAP_USES) {
        costly_swap_uses.erase(costly_swap_uses.begin());
    }
    costly_swap_uses.push_back(use);
}

bool TextureRuntime::HadCostlySwaps(PAddr addr, u32 width, u32 height) const {
    return std::ranges::find(costly_swap_uses, StorageUse{addr, width, height}) !=
           costly_swap_uses.end();
}

void TextureRuntime::NoteRead(const Surface& surface, const Common::Rectangle<u32>* within,
                              const char* by) {
    if (surface.type != VideoCore::SurfaceType::DepthStencil) {
        return;
    }
    if (!within) {
        renderpass_cache.NoteDepthRead(surface.RawImage(), nullptr, by);
        return;
    }
    const vk::Rect2D area = {
        .offset{.x = static_cast<s32>(std::min(within->left, within->right)),
                .y = static_cast<s32>(std::min(within->bottom, within->top))},
        .extent{.width = within->GetWidth(), .height = within->GetHeight()},
    };
    renderpass_cache.NoteDepthRead(surface.RawImage(), &area, by);
}

bool TextureRuntime::Reinterpret(Surface& source, Surface& dest,
                                 const VideoCore::TextureCopy& copy) {
    NoteRead(source, nullptr, "a conversion to another format");
    const PixelFormat src_format = source.pixel_format;
    const PixelFormat dst_format = dest.pixel_format;
    ASSERT_MSG(src_format != dst_format, "Reinterpretation with the same format is invalid");
    dest.NoteAllWritten();

    if (!source.traits.needs_conversion && !dest.traits.needs_conversion &&
        source.type == dest.type) {
        CopyTextures(source, dest, copy);
        return true;
    }

    if (src_format == PixelFormat::D24S8 && dst_format == PixelFormat::RGBA8) {
        // The conversion writes the destination as a storage image, in its own format.
        dest.MakeStorageCapable(false);
        if (!dest.HasStorageUsage()) {
            return false;
        }
        return blit_helper.ConvertDS24S8ToRGBA8(source, dest, copy);
    }

    if (src_format == PixelFormat::D16 && dst_format == PixelFormat::RG8 &&
        source.sample_count == 1 && dest.sample_count == 1) {
        // A game copies its 16-bit depth buffer into a texture and samples it as two bytes a
        // texel, for a blur by distance or a fog. Without this the depth image was read back
        // from the GPU, which waits for all the GPU has queued, laid out again on the CPU and
        // loaded into the texture at the console's resolution, every time the game drew with it
        // (Dead or Alive: Dimensions, once a frame in the scenes it tells its story in). The
        // conversion writes the destination as a storage image, in its own format.
        dest.MakeStorageCapable(false);
        if (!dest.HasStorageUsage()) {
            return false;
        }
        return blit_helper.ConvertD16ToRG8(source, dest, copy);
    }

    if (src_format == PixelFormat::RG8 && dst_format == PixelFormat::D16 &&
        source.sample_count == 1 && dest.sample_count == 1) {
        return blit_helper.ConvertRG8ToD16(source, dest, copy);
    }

    if (src_format == PixelFormat::RGBA8 && dst_format == PixelFormat::D24S8 &&
        source.sample_count == 1 && dest.sample_count == 1) {
        return blit_helper.ConvertRGBA8ToDS24S8(source, dest, copy);
    }

    if (src_format == PixelFormat::RGBA4 && dst_format == PixelFormat::RGB5A1 &&
        source.sample_count == 1 && dest.sample_count == 1) {
        return blit_helper.ConvertRGBA4ToRGB5A1(source, dest, copy);
    }

    LOG_WARNING(Render_Vulkan, "Unimplemented reinterpretation {}({}) -> {}({})",
                VideoCore::PixelFormatAsString(src_format), vk::to_string(source.traits.native),
                VideoCore::PixelFormatAsString(dst_format), vk::to_string(dest.traits.native));
    return false;
}

bool TextureRuntime::ClearTexture(Surface& surface, const VideoCore::TextureClear& clear) {
    if (surface.keeps_etc_blocks) [[unlikely]] {
        // (A fill of an ETC1 texture goes through guest memory, see SurfaceBase::CanFill)
        LOG_ERROR(Render_Vulkan, "A clear of an image of ETC1 blocks was left out");
        return false;
    }
    if (HasPendingBlits() && clear.texture_level == 0 && clear.texture_layer == 0) {
        if (clear.texture_rect == surface.GetScaledRect()) {
            DropBlitInto(surface.SerialIfAny());
        } else {
            // (a copy that waits to be put where the clear goes will not be seen either)
            DropCopiesWithin(surface.SerialIfAny(), clear.texture_rect);
        }
    }
    if (clear.texture_level == 0 && clear.texture_layer == 0) {
        // (All of the rectangle is overwritten: a surface that blits wait to read goes on in
        // another image and leaves them this one, see Surface::HandOver)
        surface.NoteOverwritten(clear.texture_rect);
        surface.NoteWritten(clear.texture_rect);
    } else {
        surface.NoteAllWritten();
    }
    Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Clear,
                                     u64{clear.texture_rect.GetWidth()} *
                                         clear.texture_rect.GetHeight());
    // A clear that comes up while a draw gets its target ready is held back: the render
    // pass of the draw can do it as it begins
    const bool defer = renderpass_cache.DefersClears() && surface.GetSampleCount() == 1 &&
                       clear.texture_level == 0 && clear.texture_layer == 0;
    if (!defer) {
        renderpass_cache.EndRendering();
    }
    const auto carry_out_or_defer = [&](std::function<void()>&& carry_out) {
        if (!defer) {
            if ((Common::TraceMarkers::Experiments6() & Common::TraceMarkers::PassLog) != 0)
                [[unlikely]] {
                LOG_INFO(Render_Vulkan, "PassLog: a clear of image {:X} (surface @{:08X}) at once",
                         reinterpret_cast<u64>(static_cast<VkImage>(surface.RawImage())),
                         surface.addr);
            }
            carry_out();
            return;
        }
        renderpass_cache.DeferClear(DeferredClear{
            .image = surface.RawImage(),
            .area{
                .offset{
                    .x = static_cast<s32>(clear.texture_rect.left),
                    .y = static_cast<s32>(clear.texture_rect.bottom),
                },
                .extent{
                    .width = clear.texture_rect.GetWidth(),
                    .height = clear.texture_rect.GetHeight(),
                },
            },
            .value = MakeClearValue(clear.value),
            .carry_out = std::move(carry_out),
        });
    };

    // (As it is: what waited to be put there has been seen to above, and what of the surface is
    // still in an image it left is fetched only where the clear does not cover it)
    const RecordParams params = {
        .aspect = surface.Aspect(),
        .pipeline_flags = surface.PipelineStageFlags(),
        .src_access = surface.AccessFlags(),
        .src_image = surface.RawImage(),
    };

    // MSAA images should always use a render-pass to clear both the MSAA texture and the regular
    // texture at the same time

    if (clear.texture_rect == surface.GetScaledRect() && (surface.GetSampleCount() == 1)) {
        carry_out_or_defer([this, params, clear] {
            scheduler.Record([params, clear](vk::CommandBuffer cmdbuf) {
                const vk::ImageSubresourceRange range = {
                    .aspectMask = params.aspect,
                    .baseMipLevel = clear.texture_level,
                    .levelCount = 1,
                    .baseArrayLayer = clear.texture_layer,
                    .layerCount = 1,
                };

                const vk::ImageMemoryBarrier pre_barrier = {
                    .srcAccessMask = params.src_access,
                    .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                    .oldLayout = vk::ImageLayout::eGeneral,
                    .newLayout = vk::ImageLayout::eTransferDstOptimal,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = params.src_image,
                    .subresourceRange = range,
                };

                const vk::ImageMemoryBarrier post_barrier = {
                    .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                    .dstAccessMask = params.src_access,
                    .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                    .newLayout = vk::ImageLayout::eGeneral,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = params.src_image,
                    .subresourceRange = range,
                };

                cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                                       vk::DependencyFlagBits::eByRegion, {}, {}, pre_barrier);

                const bool is_color =
                    static_cast<bool>(params.aspect & vk::ImageAspectFlagBits::eColor);
                if (is_color) {
                    cmdbuf.clearColorImage(params.src_image, vk::ImageLayout::eTransferDstOptimal,
                                           MakeClearColorValue(clear.value.color), range);
                } else {
                    cmdbuf.clearDepthStencilImage(params.src_image,
                                                  vk::ImageLayout::eTransferDstOptimal,
                                                  MakeClearDepthStencilValue(clear.value), range);
                }

                cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                                       vk::DependencyFlagBits::eByRegion, {}, {}, post_barrier);
            });
        });
        return true;
    }

    carry_out_or_defer(ClearWithRenderpass(surface, clear));
    return true;
}

std::function<void()> TextureRuntime::ClearWithRenderpass(Surface& surface,
                                                          const VideoCore::TextureClear& clear) {
    const bool is_color = surface.type != VideoCore::SurfaceType::Depth &&
                          surface.type != VideoCore::SurfaceType::DepthStencil;

    const auto color_format = is_color ? surface.pixel_format : PixelFormat::Invalid;
    const auto depth_format = is_color ? PixelFormat::Invalid : surface.pixel_format;
    const auto render_pass =
        renderpass_cache.GetRenderpass(color_format, depth_format, true, surface.GetSampleCount());

    const RecordParams params = {
        .aspect = surface.Aspect(),
        .pipeline_flags = surface.PipelineStageFlags(),
        .src_access = surface.AccessFlags(),
        .src_image = surface.RawImage(),
    };

    // Ensure we get the MSAA framebuffer if we are are doing an MSAA texture
    const vk::Framebuffer framebuffer =
        surface.Framebuffer((surface.GetSampleCount() > 1) ? Type::MultiSampled : Type::Current);

    return [this, params, is_color, clear, render_pass, framebuffer] {
        scheduler.Record(
            [params, is_color, clear, render_pass, framebuffer](vk::CommandBuffer cmdbuf) {
                const vk::AccessFlags access_flag =
                    is_color ? vk::AccessFlagBits::eColorAttachmentRead |
                                   vk::AccessFlagBits::eColorAttachmentWrite
                             : vk::AccessFlagBits::eDepthStencilAttachmentRead |
                                   vk::AccessFlagBits::eDepthStencilAttachmentWrite;

                const vk::PipelineStageFlags pipeline_flags =
                    is_color ? vk::PipelineStageFlagBits::eColorAttachmentOutput
                             : vk::PipelineStageFlagBits::eEarlyFragmentTests;

                const vk::ImageMemoryBarrier pre_barrier = {
                    .srcAccessMask = params.src_access,
                    .dstAccessMask = access_flag,
                    .oldLayout = vk::ImageLayout::eGeneral,
                    .newLayout = vk::ImageLayout::eGeneral,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = params.src_image,
                    .subresourceRange = MakeSubresourceRange(params.aspect, clear.texture_level, 1,
                                                             clear.texture_layer),
                };

                const vk::ImageMemoryBarrier post_barrier = {
                    .srcAccessMask = access_flag,
                    .dstAccessMask = params.src_access,
                    .oldLayout = vk::ImageLayout::eGeneral,
                    .newLayout = vk::ImageLayout::eGeneral,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = params.src_image,
                    .subresourceRange = MakeSubresourceRange(params.aspect, clear.texture_level),
                };

                const vk::Rect2D render_area = {
                    .offset{
                        .x = static_cast<s32>(clear.texture_rect.left),
                        .y = static_cast<s32>(clear.texture_rect.bottom),
                    },
                    .extent{
                        .width = clear.texture_rect.GetWidth(),
                        .height = clear.texture_rect.GetHeight(),
                    },
                };

                const auto clear_value = MakeClearValue(clear.value);
                std::array<vk::ClearValue, 2> clear_values = {clear_value, clear_value};

                const vk::RenderPassBeginInfo renderpass_begin_info = {
                    .renderPass = render_pass,
                    .framebuffer = framebuffer,
                    .renderArea = render_area,
                    .clearValueCount = static_cast<u32>(clear_values.size()),
                    .pClearValues = clear_values.data(),
                };

                cmdbuf.pipelineBarrier(params.pipeline_flags, pipeline_flags,
                                       vk::DependencyFlagBits::eByRegion, {}, {}, pre_barrier);

                cmdbuf.beginRenderPass(renderpass_begin_info, vk::SubpassContents::eInline);
                cmdbuf.endRenderPass();

                cmdbuf.pipelineBarrier(pipeline_flags, params.pipeline_flags,
                                       vk::DependencyFlagBits::eByRegion, {}, {}, post_barrier);
            });
    };
}

namespace {

/// Records copies between two images that are in the general layout
void RecordCopies(Scheduler& scheduler, const RecordParams& params,
                  boost::container::small_vector<vk::ImageCopy, 2> copies);

} // Anonymous namespace

bool TextureRuntime::CopyTextures(Surface& source, Surface& dest,
                                  std::span<const VideoCore::TextureCopy> copies) {
    if (source.type == VideoCore::SurfaceType::DepthStencil) {
        // (Each copy says what it reads: depth that was left unstored elsewhere is not read)
        for (const VideoCore::TextureCopy& copy : copies) {
            const Common::Rectangle<u32> read{
                copy.src_offset.x, copy.src_offset.y + copy.extent.height,
                copy.src_offset.x + copy.extent.width, copy.src_offset.y};
            NoteRead(source, copy.src_level == 0 ? &read : nullptr, "a copy");
        }
    }
    // Images of ETC1 blocks have their rows from the top (SurfaceBase::keeps_etc_blocks)
    boost::container::small_vector<VideoCore::TextureCopy, 8> etc_copies;
    if (source.keeps_etc_blocks || dest.keeps_etc_blocks) [[unlikely]] {
        if (!source.keeps_etc_blocks || !dest.keeps_etc_blocks) {
            return CopyFromEtcBlocks(source, dest, copies);
        }
        for (VideoCore::TextureCopy copy : copies) {
            copy.src_offset.y = std::max(1u, source.height >> copy.src_level) -
                                copy.src_offset.y - copy.extent.height;
            copy.dst_offset.y = std::max(1u, dest.height >> copy.dst_level) - copy.dst_offset.y -
                                copy.extent.height;
            etc_copies.push_back(copy);
        }
        copies = etc_copies;
    }
    if (HasPendingBlits() && &source != &dest) {
        const PendingBlit* into = FindBlitInto(source.SerialIfAny());
        const bool level_zero = std::ranges::all_of(copies, [](const auto& copy) {
            return copy.src_level == 0 && copy.dst_level == 0 && copy.src_layer == 0 &&
                   copy.dst_layer == 0;
        });
        if (into && level_zero && IsOneToOne(into->blit) &&
            into->src_serial != dest.SerialIfAny() && dest.sample_count == 1 &&
            dest.Aspect() == vk::ImageAspectFlagBits::eColor && dest.traits.blit_support) {
            // (a copy of it: the list may change below)
            const PendingBlit from = *into;
            dest.NoteAllWritten();
            renderpass_cache.EndRendering();
            for (const VideoCore::TextureCopy& copy : copies) {
                PendingBlit piece = from;
                piece.dst_serial = 0;
                piece.dst_image = dest.RawImage();
                piece.dst_access = dest.AccessFlags();
                piece.stages = from.stages | dest.PipelineStageFlags();
                const Common::Rectangle<u32> read{
                    copy.src_offset.x, copy.src_offset.y + copy.extent.height,
                    copy.src_offset.x + copy.extent.width, copy.src_offset.y};
                piece.blit = VideoCore::TextureBlit{
                    .src_level = 0,
                    .dst_level = 0,
                    .src_layer = 0,
                    .dst_layer = 0,
                    .src_rect = SourceOf(from.blit, read),
                    .dst_rect = Common::Rectangle<u32>{copy.dst_offset.x,
                                                       copy.dst_offset.y + copy.extent.height,
                                                       copy.dst_offset.x + copy.extent.width,
                                                       copy.dst_offset.y},
                };
                CITRA_FRAME_DUMP("  vk copy of {}x{} reads through a blit that waits",
                                 copy.extent.width, copy.extent.height);
                RecordPendingBlit(piece);
            }
            return true;
        }
    }
    // What a copy overwrites of a surface that is in part still in an image it left
    // (Surface::HandOver) need not be fetched: each rectangle is told of by itself then
    // (Also a copy from one part of the surface to another, which games make of their render
    // targets: what it reads of the surface is fetched, and no more)
    const bool within = &source == &dest;
    const bool in_parts =
        !dest.lazy_parts.empty() && std::ranges::all_of(copies, [within](const auto& copy) {
            return copy.dst_level == 0 && copy.dst_layer == 0 &&
                   (!within || (copy.src_level == 0 && copy.src_layer == 0));
        });
    if (in_parts) {
        for (const VideoCore::TextureCopy& copy : copies) {
            if (within) {
                const Common::Rectangle<u32> read{
                    copy.src_offset.x, copy.src_offset.y + copy.extent.height,
                    copy.src_offset.x + copy.extent.width, copy.src_offset.y};
                dest.TakeLazyParts(&read);
            }
            const Common::Rectangle<u32> rect{
                copy.dst_offset.x, copy.dst_offset.y + copy.extent.height,
                copy.dst_offset.x + copy.extent.width, copy.dst_offset.y};
            dest.CutLazyParts(rect.left, rect.bottom, rect.right, rect.top);
            dest.NoteWritten(rect);
        }
    } else {
        dest.NoteAllWritten();
    }
    for (const VideoCore::TextureCopy& copy : copies) {
        Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Copy,
                                         u64{copy.extent.width} * copy.extent.height);
    }
    renderpass_cache.EndRendering();

    const RecordParams params = {
        .aspect = source.Aspect(),
        .filter = MakeFilter(source.pixel_format),
        .pipeline_flags = source.PipelineStageFlags() | dest.PipelineStageFlags(),
        .src_access = source.AccessFlags(),
        .dst_access = dest.AccessFlags(),
        .src_image = in_parts && within ? source.RawImage() : source.Image(),
        .dst_image = in_parts ? dest.RawImage() : dest.Image(),
    };

    boost::container::small_vector<vk::ImageCopy, 2> vk_copies;
    std::ranges::transform(copies, std::back_inserter(vk_copies), [&](const auto& copy) {
        return vk::ImageCopy{
            .srcSubresource{
                .aspectMask = params.aspect,
                .mipLevel = copy.src_level,
                .baseArrayLayer = copy.src_layer,
                .layerCount = 1,
            },
            .srcOffset = {static_cast<s32>(copy.src_offset.x), static_cast<s32>(copy.src_offset.y),
                          0},
            .dstSubresource{
                .aspectMask = params.aspect,
                .mipLevel = copy.dst_level,
                .baseArrayLayer = copy.dst_layer,
                .layerCount = 1,
            },
            .dstOffset = {static_cast<s32>(copy.dst_offset.x), static_cast<s32>(copy.dst_offset.y),
                          0},
            .extent = {copy.extent.width, copy.extent.height, 1},
        };
    });

    RecordCopies(scheduler, params, std::move(vk_copies));
    return true;
}

namespace {

void RecordCopies(Scheduler& scheduler, const RecordParams& params,
                  boost::container::small_vector<vk::ImageCopy, 2> copies) {
    scheduler.Record([params, copies = std::move(copies)](vk::CommandBuffer cmdbuf) {
        const bool self_copy = params.src_image == params.dst_image;
        const vk::ImageLayout new_src_layout =
            self_copy ? vk::ImageLayout::eGeneral : vk::ImageLayout::eTransferSrcOptimal;
        const vk::ImageLayout new_dst_layout =
            self_copy ? vk::ImageLayout::eGeneral : vk::ImageLayout::eTransferDstOptimal;

        const std::array pre_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = params.src_access,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = new_src_layout,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, VK_REMAINING_MIP_LEVELS),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = params.dst_access,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = new_dst_layout,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, VK_REMAINING_MIP_LEVELS),
            },
        };
        const std::array post_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eNone,
                .oldLayout = new_src_layout,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, VK_REMAINING_MIP_LEVELS),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = params.dst_access,
                .oldLayout = new_dst_layout,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, VK_REMAINING_MIP_LEVELS),
            },
        };

        cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barriers);

        cmdbuf.copyImage(params.src_image, new_src_layout, params.dst_image, new_dst_layout,
                         copies);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barriers);
    });
}

} // Anonymous namespace

bool TextureRuntime::CanRelayoutTextures(const Surface& source,
                                         const Surface& dest) const noexcept {
    // The conversion writes the destination as a storage image.
    return dest.pixel_format == PixelFormat::RGBA8 &&
           instance.GetTraits(PixelFormat::RGBA8).storage_support &&
           (source.pixel_format == PixelFormat::RGBA8 || source.pixel_format == PixelFormat::RGB8 ||
            source.pixel_format == PixelFormat::D24S8) &&
           source.sample_count == 1 && dest.sample_count == 1 && !source.IsCustom() &&
           !dest.IsCustom();
}

bool TextureRuntime::RelayoutTextures(Surface& source, Surface& dest,
                                      const VideoCore::TextureRelayout& relayout) {
    // The conversion writes the destination as a storage image, in its own format.
    dest.MakeStorageCapable(false);
    dest.NoteAllWritten();
    Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Relayout,
                                     u64{relayout.dst_rect.GetWidth()} *
                                         relayout.dst_rect.GetHeight());
    return blit_helper.Relayout(source, dest, relayout);
}

namespace {

/// Records a blit between two images that are in the general layout
void RecordBlit(Scheduler& scheduler, const RecordParams& params,
                const VideoCore::TextureBlit& blit) {
    scheduler.Record([params, blit](vk::CommandBuffer cmdbuf) {
        const std::array source_offsets = {
            vk::Offset3D{static_cast<s32>(blit.src_rect.left),
                         static_cast<s32>(blit.src_rect.bottom), 0},
            vk::Offset3D{static_cast<s32>(blit.src_rect.right), static_cast<s32>(blit.src_rect.top),
                         1},
        };

        const std::array dest_offsets = {
            vk::Offset3D{static_cast<s32>(blit.dst_rect.left),
                         static_cast<s32>(blit.dst_rect.bottom), 0},
            vk::Offset3D{static_cast<s32>(blit.dst_rect.right), static_cast<s32>(blit.dst_rect.top),
                         1},
        };

        const vk::ImageBlit blit_area = {
            .srcSubresource{
                .aspectMask = params.aspect,
                .mipLevel = blit.src_level,
                .baseArrayLayer = blit.src_layer,
                .layerCount = 1,
            },
            .srcOffsets = source_offsets,
            .dstSubresource{
                .aspectMask = params.aspect,
                .mipLevel = blit.dst_level,
                .baseArrayLayer = blit.dst_layer,
                .layerCount = 1,
            },
            .dstOffsets = dest_offsets,
        };

        const std::array read_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = params.src_access,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, blit.src_level),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = params.dst_access,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, blit.dst_level),
            },
        };
        const std::array write_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = params.src_access,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, blit.src_level),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = params.dst_access,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, blit.dst_level),
            },
        };

        cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, read_barriers);

        cmdbuf.blitImage(params.src_image, vk::ImageLayout::eTransferSrcOptimal, params.dst_image,
                         vk::ImageLayout::eTransferDstOptimal, blit_area, params.filter);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, write_barriers);
    });
}

/// Whether a pixel of the blit's destination is a pixel of its source, turned over or not
bool IsOneToOne(const VideoCore::TextureBlit& blit) {
    const auto span = [](u32 a, u32 b) { return a > b ? a - b : b - a; };
    return blit.src_level == 0 && blit.dst_level == 0 && blit.src_layer == 0 &&
           blit.dst_layer == 0 &&
           span(blit.src_rect.left, blit.src_rect.right) ==
               span(blit.dst_rect.left, blit.dst_rect.right) &&
           span(blit.src_rect.top, blit.src_rect.bottom) ==
               span(blit.dst_rect.top, blit.dst_rect.bottom);
}

/// Where in the source of a one-to-one blit a rectangle of its destination comes from. Left
/// and right, or top and bottom, come out the other way round where the blit turns over.
Common::Rectangle<u32> SourceOf(const VideoCore::TextureBlit& blit,
                                const Common::Rectangle<u32>& rect) {
    const auto map = [](u32 value, u32 dst_from, u32 dst_to, u32 src_from, u32 src_to) {
        const s64 direction = (dst_to >= dst_from) == (src_to >= src_from) ? 1 : -1;
        return static_cast<u32>(s64{src_from} + direction * (s64{value} - s64{dst_from}));
    };
    const auto& dst = blit.dst_rect;
    const auto& src = blit.src_rect;
    return Common::Rectangle<u32>{
        map(rect.left, dst.left, dst.right, src.left, src.right),
        map(rect.top, dst.bottom, dst.top, src.bottom, src.top),
        map(rect.right, dst.left, dst.right, src.left, src.right),
        map(rect.bottom, dst.bottom, dst.top, src.bottom, src.top),
    };
}

u64 PixelsOf(const VideoCore::TextureBlit& blit) {
    return u64{blit.dst_rect.GetWidth()} * blit.dst_rect.GetHeight();
}

} // Anonymous namespace

void TextureRuntime::LetGoOf(std::shared_ptr<HeldImage>& held) {
    if (!held) {
        return;
    }
    if (held->users != 0) {
        held->users--;
    }
    if (held.use_count() == 1 && held->handle) {
        // (Its surface is gone: nobody takes it back)
        Retire(std::move(held->handle));
    }
    held.reset();
}

u64 TextureRuntime::PixelsOfBlitsReading(u64 serial) const {
    u64 most = 0;
    for (const PendingBlit& pending : pending_blits) {
        if (serial != 0 && pending.src_serial == serial && !pending.held) {
            most = std::max(most, PixelsOf(pending.blit));
        }
    }
    return most;
}

u32 TextureRuntime::HoldBlitsReading(u64 serial, const std::shared_ptr<HeldImage>& held) {
    u32 count = 0;
    for (PendingBlit& pending : pending_blits) {
        if (pending.src_serial == serial && !pending.held) {
            pending.held = held;
            count++;
        }
    }
    return count;
}

void TextureRuntime::CarryOutForHandOver(u64 serial) {
    for (std::size_t i = 0; i < pending_copies.size();) {
        if (pending_copies[i].src_serial != serial && pending_copies[i].dst_serial != serial) {
            i++;
            continue;
        }
        const PendingCopy pending = pending_copies[i];
        pending_copies.erase(pending_copies.begin() + i);
        CITRA_FRAME_DUMP("  vk the copy that waited is carried out: the surface changes images");
        renderpass_cache.EndRendering();
        RecordPendingCopy(pending);
    }
    for (std::size_t i = 0; i < pending_blits.size();) {
        if (pending_blits[i].dst_serial != serial) {
            i++;
            continue;
        }
        PendingBlit pending = pending_blits[i];
        pending_blits.erase(pending_blits.begin() + i);
        CITRA_FRAME_DUMP("  vk the blit that waited is carried out: its destination changes "
                         "images");
        renderpass_cache.EndRendering();
        RecordPendingBlit(pending);
        LetGoOf(pending.held);
    }
}

void TextureRuntime::CarryOutHeldBlits(u64 serial) {
    for (std::size_t i = 0; i < pending_blits.size();) {
        if (pending_blits[i].src_serial != serial || !pending_blits[i].held) {
            i++;
            continue;
        }
        PendingBlit pending = pending_blits[i];
        pending_blits.erase(pending_blits.begin() + i);
        CITRA_FRAME_DUMP("  vk the blit that waited is carried out: the image it was left is "
                         "let go of");
        renderpass_cache.EndRendering();
        RecordPendingBlit(pending);
        LetGoOf(pending.held);
    }
}

std::optional<TextureRuntime::ShownSource> TextureRuntime::ShownThroughBlit(
    const Surface& surface, const Common::Rectangle<u32>& rect) const {
    if (pending_blits.empty()) {
        return std::nullopt;
    }
    const PendingBlit* const into = FindBlitInto(surface.SerialIfAny());
    if (!into || !into->src_view || !IsOneToOne(into->blit)) {
        return std::nullopt;
    }
    return ShownSource{
        .view = into->src_view,
        .image = into->src_image,
        .width = into->src_width,
        .height = into->src_height,
        .format = into->src_format,
        .rect = SourceOf(into->blit, rect),
    };
}

const TextureRuntime::PendingBlit* TextureRuntime::FindBlitInto(u64 serial) const {
    if (serial == 0) {
        return nullptr;
    }
    for (const PendingBlit& pending : pending_blits) {
        if (pending.dst_serial == serial) {
            return &pending;
        }
    }
    return nullptr;
}

void TextureRuntime::RecordPendingBlit(const PendingBlit& pending) {
    const RecordParams params = {
        .aspect = pending.aspect,
        .filter = vk::Filter::eNearest,
        .pipeline_flags = pending.stages,
        .src_access = pending.src_access,
        .dst_access = pending.dst_access,
        .src_image = pending.src_image,
        .dst_image = pending.dst_image,
    };
    RecordBlit(scheduler, params, pending.blit);
    Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Blit, PixelsOf(pending.blit));
    NoteLateUse(pending.src_serial);
}

void TextureRuntime::NoteLateUse(u64 serial) {
    const u64 tick = GetResourceTick();
    for (auto& [surface, last] : late_uses) {
        if (surface == serial) {
            last = tick;
            return;
        }
    }
    if (late_uses.size() >= 256) {
        const u64 free_tick = GetResourceFreeTick();
        std::erase_if(late_uses, [free_tick](const auto& use) { return free_tick > use.second; });
    }
    late_uses.emplace_back(serial, tick);
}

void TextureRuntime::RecordPendingCopy(const PendingCopy& pending) {
    const RecordParams params = {
        .aspect = pending.aspect,
        .pipeline_flags = pending.stages,
        .src_access = pending.src_access,
        .dst_access = pending.dst_access,
        .src_image = pending.src_image,
        .dst_image = pending.dst_image,
    };
    const VideoCore::TextureCopy& copy = pending.copy;
    const vk::ImageSubresourceLayers layers = {
        .aspectMask = pending.aspect,
        .mipLevel = 0,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    boost::container::small_vector<vk::ImageCopy, 2> copies;
    copies.push_back(vk::ImageCopy{
        .srcSubresource = layers,
        .srcOffset = {static_cast<s32>(copy.src_offset.x), static_cast<s32>(copy.src_offset.y), 0},
        .dstSubresource = layers,
        .dstOffset = {static_cast<s32>(copy.dst_offset.x), static_cast<s32>(copy.dst_offset.y), 0},
        .extent = {copy.extent.width, copy.extent.height, 1},
    });
    RecordCopies(scheduler, params, std::move(copies));
    Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Copy,
                                     u64{copy.extent.width} * copy.extent.height);
}

void TextureRuntime::CopyWhenUsed(Surface& source, Surface& dest,
                                  const VideoCore::TextureCopy& copy) {
    NoteRead(source, nullptr, "a copy that waits to be used");
    const bool waits =
        &source != &dest && !source.keeps_etc_blocks && !dest.keeps_etc_blocks &&
        source.sample_count == 1 && dest.sample_count == 1 && copy.src_level == 0 &&
        copy.dst_level == 0 && copy.src_layer == 0 && copy.dst_layer == 0 &&
        source.Aspect() == dest.Aspect() &&
        !(dest.Aspect() & vk::ImageAspectFlagBits::eColor) &&
        (Common::TraceMarkers::Experiments5() & Common::TraceMarkers::EagerDepthPutBack) == 0;
    if (!waits) {
        CopyTextures(source, dest, copy);
        return;
    }
    const u64 serial = dest.Serial();
    // What waited to be put where this one goes will not be seen; anything else that waits to
    // be put into the surface or read from it goes first (NoteAllWritten), as for a copy made
    // at once, which is also what marks the surface's second image as out of date
    DropCopiesWithin(serial, Common::Rectangle<u32>{copy.dst_offset.x,
                                                    copy.dst_offset.y + copy.extent.height,
                                                    copy.dst_offset.x + copy.extent.width,
                                                    copy.dst_offset.y});
    dest.NoteAllWritten();
    CITRA_FRAME_DUMP("  vk copy of {}x{} waits until what it makes is used", copy.extent.width,
                     copy.extent.height);
    pending_copies.push_back(PendingCopy{
        .dst_serial = serial,
        .src_serial = source.Serial(),
        .src_image = source.Image(),
        .dst_image = dest.RawImage(),
        .aspect = source.Aspect(),
        .stages = source.PipelineStageFlags() | dest.PipelineStageFlags(),
        .src_access = source.AccessFlags(),
        .dst_access = dest.AccessFlags(),
        .copy = copy,
    });
}

void TextureRuntime::DropCopiesWithin(u64 serial, const Common::Rectangle<u32>& rect) {
    if (serial == 0 || pending_copies.empty()) {
        return;
    }
    const u32 x0 = std::min(rect.left, rect.right);
    const u32 x1 = std::max(rect.left, rect.right);
    const u32 y0 = std::min(rect.bottom, rect.top);
    const u32 y1 = std::max(rect.bottom, rect.top);
    std::erase_if(pending_copies, [&](const PendingCopy& pending) {
        const VideoCore::TextureCopy& copy = pending.copy;
        if (pending.dst_serial != serial || copy.dst_offset.x < x0 || copy.dst_offset.y < y0 ||
            copy.dst_offset.x + copy.extent.width > x1 ||
            copy.dst_offset.y + copy.extent.height > y1) {
            return false;
        }
        CITRA_FRAME_DUMP("  vk the copy that waited is given up: nothing read what it would "
                         "have made");
        Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Spared,
                                         u64{copy.extent.width} * copy.extent.height);
        return true;
    });
}

void TextureRuntime::NoteAreaOverwritten(Surface& surface, const Common::Rectangle<u32>& rect) {
    DropCopiesWithin(surface.SerialIfAny(), rect);
    if (surface.Aspect() == vk::ImageAspectFlagBits::eColor) {
        surface.NoteOverwritten(rect);
    }
}

void TextureRuntime::CarryOutBlitsInto(u64 serial) {
    for (std::size_t i = 0; i < pending_copies.size();) {
        if (pending_copies[i].dst_serial != serial) {
            i++;
            continue;
        }
        // (taken off the list first, as below)
        const PendingCopy pending = pending_copies[i];
        pending_copies.erase(pending_copies.begin() + i);
        CITRA_FRAME_DUMP("  vk the copy that waited is carried out: its destination is used");
        renderpass_cache.EndRendering();
        RecordPendingCopy(pending);
    }
    for (std::size_t i = 0; i < pending_blits.size(); i++) {
        if (pending_blits[i].dst_serial != serial) {
            continue;
        }
        // (taken off the list first: what follows may ask about it again)
        PendingBlit pending = pending_blits[i];
        pending_blits.erase(pending_blits.begin() + i);
        CITRA_FRAME_DUMP("  vk the blit that waited is carried out: its destination is used");
        renderpass_cache.EndRendering();
        RecordPendingBlit(pending);
        LetGoOf(pending.held);
        return;
    }
}

void TextureRuntime::CarryOutBlitsFrom(u64 serial) {
    for (std::size_t i = 0; i < pending_copies.size();) {
        if (pending_copies[i].src_serial != serial) {
            i++;
            continue;
        }
        const PendingCopy pending = pending_copies[i];
        pending_copies.erase(pending_copies.begin() + i);
        CITRA_FRAME_DUMP("  vk the copy that waited is carried out: its source changes");
        renderpass_cache.EndRendering();
        RecordPendingCopy(pending);
    }
    for (std::size_t i = 0; i < pending_blits.size();) {
        // (One that was left the image it reads has nothing to do with the surface any more)
        if (pending_blits[i].src_serial != serial || pending_blits[i].held) {
            i++;
            continue;
        }
        const PendingBlit pending = pending_blits[i];
        pending_blits.erase(pending_blits.begin() + i);
        CITRA_FRAME_DUMP("  vk the blit that waited is carried out: its source changes");
        renderpass_cache.EndRendering();
        RecordPendingBlit(pending);
    }
}

void TextureRuntime::DropBlitInto(u64 serial) {
    if (serial == 0) {
        return;
    }
    std::erase_if(pending_copies, [serial](const PendingCopy& pending) {
        if (pending.dst_serial != serial) {
            return false;
        }
        CITRA_FRAME_DUMP("  vk the copy that waited is given up: nothing read what it would "
                         "have made");
        Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Spared,
                                         u64{pending.copy.extent.width} *
                                             pending.copy.extent.height);
        return true;
    });
    for (std::size_t i = 0; i < pending_blits.size(); i++) {
        if (pending_blits[i].dst_serial == serial) {
            CITRA_FRAME_DUMP("  vk the blit that waited is given up: nothing read what it "
                             "would have made");
            Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Spared,
                                             PixelsOf(pending_blits[i].blit));
            LetGoOf(pending_blits[i].held);
            pending_blits.erase(pending_blits.begin() + i);
            return;
        }
    }
}

void TextureRuntime::NoteSurfaceRemoved(Surface& surface) {
    if (HasPendingBlits()) {
        DropBlitInto(surface.SerialIfAny());
    }
    // (What it held of these pixels is of no use to whoever has the surface next: nothing of
    // it is fetched any more)
    for (Surface::LazyPart& part : surface.lazy_parts) {
        LetGoOf(part.from);
    }
    surface.lazy_parts.clear();
    NoteNoPartsLeftBehind(surface.addr);
}

bool TextureRuntime::MayTakeOverNow(const Surface& surface) const {
    if (surface.type == VideoCore::SurfaceType::Texture || surface.IsCustom()) {
        return false;
    }
    const u64 serial = surface.SerialIfAny();
    return serial == 0 ||
           (std::ranges::none_of(pending_blits,
                                 [serial](const PendingBlit& pending) {
                                     return pending.src_serial == serial;
                                 }) &&
            std::ranges::none_of(pending_copies, [serial](const PendingCopy& pending) {
                return pending.src_serial == serial;
            }));
}

bool TextureRuntime::StillNeeded(Surface& surface) {
    const u64 serial = surface.SerialIfAny();
    if (serial == 0) {
        return false;
    }
    for (const PendingBlit& pending : pending_blits) {
        if (pending.src_serial == serial) {
            return true;
        }
    }
    for (const PendingCopy& pending : pending_copies) {
        if (pending.src_serial == serial) {
            return true;
        }
    }
    const u64 free_tick = GetResourceFreeTick();
    for (std::size_t i = 0; i < late_uses.size(); i++) {
        if (late_uses[i].first != serial) {
            continue;
        }
        if (free_tick <= late_uses[i].second) {
            return true;
        }
        late_uses.erase(late_uses.begin() + i);
        return false;
    }
    return false;
}

void TextureRuntime::BlitAveraged(Surface& source, Surface& dest,
                                  const VideoCore::TextureBlit& blit) {
    renderpass_cache.EndRendering();
    using Rect = Common::Rectangle<u32>;
    constexpr vk::AccessFlags OWN_ACCESS =
        vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
    const vk::PipelineStageFlags surface_stages = source.PipelineStageFlags() |
                                                  dest.PipelineStageFlags() |
                                                  vk::PipelineStageFlagBits::eTransfer;
    // One blit with the pixels it merges averaged. Halving exactly, a linear blit samples
    // between two pixels each way: their average.
    const auto step = [&](vk::Image from, vk::AccessFlags from_access, u32 from_level,
                          const Rect& from_rect, vk::Image to, vk::AccessFlags to_access,
                          u32 to_level, const Rect& to_rect) {
        const RecordParams params = {
            .aspect = vk::ImageAspectFlagBits::eColor,
            .filter = vk::Filter::eLinear,
            .pipeline_flags = surface_stages,
            .src_access = from_access,
            .dst_access = to_access,
            .src_image = from,
            .dst_image = to,
        };
        const VideoCore::TextureBlit part = {
            .src_level = from_level,
            .dst_level = to_level,
            .src_layer = 0,
            .dst_layer = 0,
            .src_rect = from_rect,
            .dst_rect = to_rect,
        };
        Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Blit, PixelsOf(part));
        RecordBlit(scheduler, params, part);
    };

    // What the transfer makes of its source: half of it each way, in the source's own pixels
    u32 width = std::max(blit.src_rect.GetWidth() / 2, 1u);
    u32 height = std::max(blit.src_rect.GetHeight() / 2, 1u);
    const u32 detail_width = blit.detail_width != 0 ? blit.detail_width : width;
    const u32 detail_height = blit.detail_height != 0 ? blit.detail_height : height;
    if (width <= detail_width && height <= detail_height) {
        // That is no more than the detail asked for (the console's own scale, or no detail
        // named): use the exact truncating PICA200 box-filter & narrow-format shader when it
        // applies, otherwise fall back to a linear hardware blit.
        if (blit_helper.BlitDisplayTransferAveraged(source, dest, blit)) {
            return;
        }
        step(source.Image(), source.AccessFlags(), blit.src_level, blit.src_rect, dest.Image(),
             dest.AccessFlags(), blit.dst_level, blit.dst_rect);
        return;
    }

    // Halved again and again in an image of its own, each time by exactly two, as long as
    // that leaves at least the detail asked for
    if (!average_pyramid || average_pyramid.width < width || average_pyramid.height < height) {
        const u32 new_width = std::max(width, average_pyramid.width);
        const u32 new_height = std::max(height, average_pyramid.height);
        if (average_pyramid) {
            Retire(std::move(average_pyramid));
        }
        average_pyramid.Create(new_width, new_height,
                               static_cast<u32>(std::bit_width(std::max(new_width, new_height))),
                               VideoCore::TextureType::Texture2D, vk::Format::eR8G8B8A8Unorm,
                               vk::SampleCountFlagBits::e1,
                               vk::ImageUsageFlagBits::eTransferSrc |
                                   vk::ImageUsageFlagBits::eTransferDst |
                                   vk::ImageUsageFlagBits::eSampled,
                               {}, vk::ImageAspectFlagBits::eColor, false, "Average pyramid");
        scheduler.Record([image = average_pyramid.image](vk::CommandBuffer cmdbuf) {
            const std::array images{image};
            InitImages(cmdbuf, vk::ImageAspectFlagBits::eColor, images, images);
        });
    }
    const vk::Image pyramid = average_pyramid.image;
    u32 level = 0;
    step(source.Image(), source.AccessFlags(), blit.src_level, blit.src_rect, pyramid, OWN_ACCESS,
         0, Rect{0, height, width, 0});
    u32 halvings = 1;
    while (width / 2 >= detail_width && height / 2 >= detail_height &&
           level + 1 < average_pyramid.levels) {
        step(pyramid, OWN_ACCESS, level, Rect{0, height, width, 0}, pyramid, OWN_ACCESS, level + 1,
             Rect{0, height / 2, width / 2, 0});
        width /= 2;
        height /= 2;
        level++;
        halvings++;
    }

    // What is left over the detail asked for (a scale that is no power of two) goes in a
    // last step, into an image of exactly that size: enlarging from part of a larger image
    // would take in what lies beside the part at its edges
    vk::Image from = pyramid;
    u32 from_level = level;
    if (width != detail_width || height != detail_height) {
        const u64 key = (u64{detail_width} << 32) | detail_height;
        auto it = std::ranges::find(average_details, key, &std::pair<u64, Handle>::first);
        if (it == average_details.end()) {
            if (average_details.size() == 8) {
                Retire(std::move(average_details.front().second));
                average_details.erase(average_details.begin());
            }
            it = average_details.emplace(average_details.end(), key, Handle{instance});
            it->second.Create(detail_width, detail_height, 1, VideoCore::TextureType::Texture2D,
                              vk::Format::eR8G8B8A8Unorm, vk::SampleCountFlagBits::e1,
                              vk::ImageUsageFlagBits::eTransferSrc |
                                  vk::ImageUsageFlagBits::eTransferDst |
                                  vk::ImageUsageFlagBits::eSampled,
                              {}, vk::ImageAspectFlagBits::eColor, false, "Average detail");
            scheduler.Record([image = it->second.image](vk::CommandBuffer cmdbuf) {
                const std::array images{image};
                InitImages(cmdbuf, vk::ImageAspectFlagBits::eColor, images, images);
            });
        }
        step(pyramid, OWN_ACCESS, level, Rect{0, height, width, 0}, it->second.image, OWN_ACCESS, 0,
             Rect{0, detail_height, detail_width, 0});
        from = it->second.image;
        from_level = 0;
        width = detail_width;
        height = detail_height;
    }
    CITRA_FRAME_DUMP("  vk transfer averaged: halved {} times to {}x{}, then into {}x{}", halvings,
                     width, height, blit.dst_rect.GetWidth(), blit.dst_rect.GetHeight());
    step(from, OWN_ACCESS, from_level, Rect{0, height, width, 0}, dest.Image(), dest.AccessFlags(),
         blit.dst_level, blit.dst_rect);
}

vk::ImageView TextureRuntime::AveragedSampleView(Surface& source, vk::Image& out_image) {
    const u32 detail_width = std::max(source.width, 1u);
    const u32 detail_height = std::max(source.height, 1u);
    const u32 src_width = source.GetScaledWidth();
    const u32 src_height = source.GetScaledHeight();

    auto it = std::ranges::find_if(averaged_sample_images, [&](const AveragedSample& entry) {
        return entry.src_serial == source.serial.value && entry.handle.width == detail_width &&
               entry.handle.height == detail_height;
    });
    if (it != averaged_sample_images.end() && it->src_tick == source.modification_tick) {
        out_image = it->handle.image;
        return it->handle.image_views[ViewType::Sample];
    }

    NoteRead(source, nullptr, "averaged downsample");
    renderpass_cache.EndRendering();

    if (it == averaged_sample_images.end()) {
        static constexpr std::size_t MAX_AVERAGED_SAMPLES = 4;
        if (averaged_sample_images.size() == MAX_AVERAGED_SAMPLES) {
            Retire(std::move(averaged_sample_images.front().handle));
            averaged_sample_images.erase(averaged_sample_images.begin());
        }
        averaged_sample_images.emplace_back(instance);
        it = averaged_sample_images.end() - 1;
        it->handle.Create(detail_width, detail_height, 1, VideoCore::TextureType::Texture2D,
                          vk::Format::eR8G8B8A8Unorm, vk::SampleCountFlagBits::e1,
                          vk::ImageUsageFlagBits::eTransferSrc |
                              vk::ImageUsageFlagBits::eTransferDst |
                              vk::ImageUsageFlagBits::eSampled,
                          {}, vk::ImageAspectFlagBits::eColor, false, "Averaged sample");
        scheduler.Record([image = it->handle.image](vk::CommandBuffer cmdbuf) {
            const std::array images{image};
            InitImages(cmdbuf, vk::ImageAspectFlagBits::eColor, images, images);
        });
    }
    it->src_serial = source.serial.value;
    it->src_tick = source.modification_tick;

    using Rect = Common::Rectangle<u32>;
    constexpr vk::AccessFlags PYRAMID_ACCESS =
        vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
    constexpr vk::AccessFlags SAMPLE_ACCESS = vk::AccessFlagBits::eTransferRead |
                                              vk::AccessFlagBits::eTransferWrite |
                                              vk::AccessFlagBits::eShaderRead;
    const vk::PipelineStageFlags stages = source.PipelineStageFlags() |
                                          vk::PipelineStageFlagBits::eTransfer |
                                          vk::PipelineStageFlagBits::eFragmentShader;
    const auto step = [&](vk::Image from, vk::AccessFlags from_access, u32 from_level,
                          const Rect& from_rect, vk::Image to, vk::AccessFlags to_access,
                          u32 to_level, const Rect& to_rect) {
        const RecordParams params = {
            .aspect = vk::ImageAspectFlagBits::eColor,
            .filter = vk::Filter::eLinear,
            .pipeline_flags = stages,
            .src_access = from_access,
            .dst_access = to_access,
            .src_image = from,
            .dst_image = to,
        };
        const VideoCore::TextureBlit part = {
            .src_level = from_level,
            .dst_level = to_level,
            .src_layer = 0,
            .dst_layer = 0,
            .src_rect = from_rect,
            .dst_rect = to_rect,
        };
        Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Blit, PixelsOf(part));
        RecordBlit(scheduler, params, part);
    };

    const Rect src_rect{0, src_height, src_width, 0};
    const Rect dst_rect{0, detail_height, detail_width, 0};
    u32 width = std::max(src_width / 2, 1u);
    u32 height = std::max(src_height / 2, 1u);
    if (width <= detail_width && height <= detail_height) {
        step(source.Image(), source.AccessFlags(), 0, src_rect, it->handle.image, SAMPLE_ACCESS, 0,
             dst_rect);
    } else {
        if (!average_pyramid || average_pyramid.width < width || average_pyramid.height < height) {
            const u32 new_width = std::max(width, average_pyramid.width);
            const u32 new_height = std::max(height, average_pyramid.height);
            if (average_pyramid) {
                Retire(std::move(average_pyramid));
            }
            average_pyramid.Create(new_width, new_height,
                                   static_cast<u32>(std::bit_width(std::max(new_width, new_height))),
                                   VideoCore::TextureType::Texture2D, vk::Format::eR8G8B8A8Unorm,
                                   vk::SampleCountFlagBits::e1,
                                   vk::ImageUsageFlagBits::eTransferSrc |
                                       vk::ImageUsageFlagBits::eTransferDst |
                                       vk::ImageUsageFlagBits::eSampled,
                                   {}, vk::ImageAspectFlagBits::eColor, false, "Average pyramid");
            scheduler.Record([image = average_pyramid.image](vk::CommandBuffer cmdbuf) {
                const std::array images{image};
                InitImages(cmdbuf, vk::ImageAspectFlagBits::eColor, images, images);
            });
        }
        const vk::Image pyramid = average_pyramid.image;
        u32 level = 0;
        step(source.Image(), source.AccessFlags(), 0, src_rect, pyramid, PYRAMID_ACCESS, 0,
             Rect{0, height, width, 0});
        while (width / 2 >= detail_width && height / 2 >= detail_height &&
               level + 1 < average_pyramid.levels) {
            step(pyramid, PYRAMID_ACCESS, level, Rect{0, height, width, 0}, pyramid, PYRAMID_ACCESS,
                 level + 1, Rect{0, height / 2, width / 2, 0});
            width /= 2;
            height /= 2;
            level++;
        }
        step(pyramid, PYRAMID_ACCESS, level, Rect{0, height, width, 0}, it->handle.image,
             SAMPLE_ACCESS, 0, dst_rect);
    }

    CITRA_FRAME_DUMP("  vk blur input averaged: {}x{} -> {}x{}", src_width, src_height,
                     detail_width, detail_height);
    out_image = it->handle.image;
    return it->handle.image_views[ViewType::Sample];
}

bool TextureRuntime::BlitTextures(Surface& source, Surface& dest,
                                  const VideoCore::TextureBlit& blit) {
    NoteRead(source, blit.src_level == 0 ? &blit.src_rect : nullptr, "a blit");
    if (source.keeps_etc_blocks || dest.keeps_etc_blocks) [[unlikely]] {
        const u32 width = blit.src_rect.GetWidth();
        const u32 height = blit.src_rect.GetHeight();
        const bool same_size =
            width == blit.dst_rect.GetWidth() && height == blit.dst_rect.GetHeight();
        if (dest.keeps_etc_blocks || !same_size) {
            // Blocks are only copied, from blocks, at the same size (a texture whose smallest
            // level is not whole tiles is taken out of a larger one so)
            if (source.keeps_etc_blocks && dest.keeps_etc_blocks && same_size) {
                return CopyTextures(
                    source, dest,
                    VideoCore::TextureCopy{
                        .src_level = blit.src_level,
                        .dst_level = blit.dst_level,
                        .src_layer = blit.src_layer,
                        .dst_layer = blit.dst_layer,
                        .src_offset = {std::min(blit.src_rect.left, blit.src_rect.right),
                                       std::min(blit.src_rect.bottom, blit.src_rect.top)},
                        .dst_offset = {std::min(blit.dst_rect.left, blit.dst_rect.right),
                                       std::min(blit.dst_rect.bottom, blit.dst_rect.top)},
                        .extent = {width, height},
                    });
            }
            LOG_ERROR(Render_Vulkan, "A blit of {}x{} {} ETC1 blocks was left out", width, height,
                      dest.keeps_etc_blocks ? "into" : "out of");
            return false;
        }
        return CopyFromEtcBlocks(
            source, dest,
            std::array{VideoCore::TextureCopy{
                .src_level = blit.src_level,
                .dst_level = blit.dst_level,
                .src_layer = blit.src_layer,
                .dst_layer = blit.dst_layer,
                .src_offset = {std::min(blit.src_rect.left, blit.src_rect.right),
                               std::min(blit.src_rect.bottom, blit.src_rect.top)},
                .dst_offset = {std::min(blit.dst_rect.left, blit.dst_rect.right),
                               std::min(blit.dst_rect.bottom, blit.dst_rect.top)},
                .extent = {width, height},
            }});
    }
    const bool is_depth_stencil = source.type == VideoCore::SurfaceType::DepthStencil;
    const bool whole = blit.dst_level == 0 && blit.dst_layer == 0 &&
                       std::min(blit.dst_rect.left, blit.dst_rect.right) == 0 &&
                       std::max(blit.dst_rect.left, blit.dst_rect.right) == dest.GetScaledWidth() &&
                       std::min(blit.dst_rect.top, blit.dst_rect.bottom) == 0 &&
                       std::max(blit.dst_rect.top, blit.dst_rect.bottom) == dest.GetScaledHeight();
    if (whole && HasPendingBlits()) {
        // What waited to be put there will not be seen
        DropBlitInto(dest.SerialIfAny());
    }
    dest.NoteAllWritten();

    // A transfer that halves: with its pixels averaged, and at once (what waits to be read
    // where it is shown is read pixel by pixel)
    if (blit.averages && !is_depth_stencil && source.sample_count == 1 && dest.sample_count == 1 &&
        source.Aspect() == vk::ImageAspectFlagBits::eColor &&
        dest.Aspect() == vk::ImageAspectFlagBits::eColor && source.traits.blit_support &&
        dest.traits.blit_support &&
        (blit.detail_width != 0 || blit.src_rect.GetWidth() != blit.dst_rect.GetWidth() ||
         blit.src_rect.GetHeight() != blit.dst_rect.GetHeight())) {
        if (HasPendingBlits()) {
            CarryOutBlitsInto(source.SerialIfAny());
        }
        BlitAveraged(source, dest, blit);
        return true;
    }

    const bool plain =
        !is_depth_stencil && &source != &dest && source.sample_count == 1 &&
        dest.sample_count == 1 && blit.src_level == 0 && blit.dst_level == 0 &&
        blit.src_layer == 0 && blit.dst_layer == 0 &&
        source.Aspect() == vk::ImageAspectFlagBits::eColor &&
        dest.Aspect() == vk::ImageAspectFlagBits::eColor;
    if (plain && (whole || HasPendingBlits())) {
        PendingBlit entry{
            .dst_serial = dest.Serial(),
            .src_serial = source.Serial(),
            .src_image = {},
            .dst_image = dest.RawImage(),
            .aspect = source.Aspect(),
            .stages = source.PipelineStageFlags() | dest.PipelineStageFlags(),
            .src_access = source.AccessFlags(),
            .dst_access = dest.AccessFlags(),
            .blit = blit,
        };
        // The source waits for a blit itself: this one reads where that one reads
        bool through = false;
        if (const PendingBlit* into = FindBlitInto(source.SerialIfAny())) {
            if (IsOneToOne(into->blit) && into->src_serial != entry.dst_serial) {
                entry.src_serial = into->src_serial;
                entry.src_image = into->src_image;
                entry.src_access = into->src_access;
                entry.stages = into->stages | dest.PipelineStageFlags();
                entry.blit.src_rect = SourceOf(into->blit, blit.src_rect);
                entry.src_view = into->src_view;
                entry.src_width = into->src_width;
                entry.src_height = into->src_height;
                entry.src_format = into->src_format;
                entry.held = into->held;
                through = true;
            } else {
                CarryOutBlitsInto(source.SerialIfAny());
            }
        }
        if (!through) {
            // (What of the rectangle is still in an image the source left is fetched first)
            source.TakeLazyParts(&blit.src_rect);
            entry.src_image = source.RawImage();
            // (A destination without alpha has alpha one throughout: so has what is shown for it)
            entry.src_view = source.RawSampleView(dest.pixel_format == PixelFormat::RGB8 ||
                                                  dest.pixel_format == PixelFormat::RGB565);
            entry.src_width = source.ImageExtent().width;
            entry.src_height = source.ImageExtent().height;
            entry.src_format = source.traits.native;
        }
        if (whole) {
            CITRA_FRAME_DUMP("  vk blit of {}x{} waits until what it makes is used{}",
                             blit.dst_rect.GetWidth(), blit.dst_rect.GetHeight(),
                             through ? " (it reads through another that waits)" : "");
            if (entry.held) {
                entry.held->users++;
            }
            pending_blits.push_back(entry);
            return true;
        }
        if (through) {
            CITRA_FRAME_DUMP("  vk blit reads through one that waits");
            renderpass_cache.EndRendering();
            RecordPendingBlit(entry);
            return true;
        }
    }
    Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Blit, PixelsOf(blit));
    const auto& depth_traits = instance.GetTraits(source.pixel_format);
    if (is_depth_stencil && !depth_traits.blit_support) {
        return blit_helper.BlitDepthStencil(source, dest, blit);
    }

    renderpass_cache.EndRendering();

    // Only resolve color MSAA surfaces that have unresolved writes in Type::MultiSampled.
    // MSAA renderpasses (including ClearWithRenderpass) already resolve via pResolveAttachments /
    // pDepthStencilResolveAttachment at endRenderPass, and vkCmdResolveImage is invalid on
    // depth/stencil images. Skip resolving dest when the blit completely overwrites it.
    if (source.NeedsMsaaResolve() && source.Aspect() == vk::ImageAspectFlagBits::eColor) {
        blit_helper.ResolveTexture(source);
    }
    const bool dest_overwritten = blit.dst_level == 0 && blit.dst_rect == dest.GetScaledRect();
    if (dest.NeedsMsaaResolve() && dest.Aspect() == vk::ImageAspectFlagBits::eColor) {
        if (dest_overwritten) {
            dest.ClearMsaaDirty();
        } else {
            blit_helper.ResolveTexture(dest);
        }
    }

    const RecordParams params = {
        .aspect = source.Aspect(),
        .filter = vk::Filter::eNearest,
        .pipeline_flags = source.PipelineStageFlags() | dest.PipelineStageFlags(),
        .src_access = source.AccessFlags(),
        .dst_access = dest.AccessFlags(),
        .src_image = source.Image(),
        .dst_image = dest.Image(),
    };

    RecordBlit(scheduler, params, blit);

    return true;
}

bool TextureRuntime::CopyFromEtcBlocks(Surface& source, Surface& dest,
                                       std::span<const VideoCore::TextureCopy> copies) {
    if (!source.keeps_etc_blocks || dest.keeps_etc_blocks || !dest.traits.blit_support ||
        dest.sample_count > 1) {
        LOG_ERROR(Render_Vulkan, "A copy from {} pixels into ETC1 blocks was left out",
                  VideoCore::PixelFormatAsString(source.pixel_format));
        return false;
    }
    dest.NoteAllWritten();
    renderpass_cache.EndRendering();
    const RecordParams params = {
        .aspect = vk::ImageAspectFlagBits::eColor,
        .filter = vk::Filter::eNearest,
        .pipeline_flags = source.PipelineStageFlags() | dest.PipelineStageFlags(),
        .src_access = source.AccessFlags(),
        .dst_access = dest.AccessFlags(),
        .src_image = source.Image(),
        .dst_image = dest.Image(),
    };
    for (const VideoCore::TextureCopy& copy : copies) {
        Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Copy,
                                         u64{copy.extent.width} * copy.extent.height);
        // The source's rows go from the top: the blit reads them from the other edge
        const u32 level_height = std::max(1u, source.height >> copy.src_level);
        RecordBlit(scheduler, params,
                   VideoCore::TextureBlit{
                       .src_level = copy.src_level,
                       .dst_level = copy.dst_level,
                       .src_layer = copy.src_layer,
                       .dst_layer = copy.dst_layer,
                       .src_rect = Common::Rectangle<u32>{copy.src_offset.x,
                                                          level_height - copy.src_offset.y -
                                                              copy.extent.height,
                                                          copy.src_offset.x + copy.extent.width,
                                                          level_height - copy.src_offset.y},
                       .dst_rect = Common::Rectangle<u32>{copy.dst_offset.x,
                                                          copy.dst_offset.y + copy.extent.height,
                                                          copy.dst_offset.x + copy.extent.width,
                                                          copy.dst_offset.y},
                   });
    }
    return true;
}

void TextureRuntime::GenerateMipmaps(Surface& surface) {
    surface.NoteAllWritten();
    if (VideoCore::IsCustomFormatCompressed(surface.custom_format)) {
        LOG_ERROR(Render_Vulkan, "Generating mipmaps for compressed formats unsupported!");
        return;
    }

    renderpass_cache.EndRendering();

    auto [width, height] = surface.RealExtent();
    const u32 levels = surface.levels;
    for (u32 i = 1; i < levels; i++) {
        const Common::Rectangle<u32> src_rect{0, height, width, 0};
        width = width > 1 ? width >> 1 : 1;
        height = height > 1 ? height >> 1 : 1;
        const Common::Rectangle<u32> dst_rect{0, height, width, 0};

        const VideoCore::TextureBlit blit = {
            .src_level = i - 1,
            .dst_level = i,
            .src_rect = src_rect,
            .dst_rect = dst_rect,
        };
        BlitTextures(surface, surface, blit);
    }
}

bool TextureRuntime::NeedsConversion(const Surface& surface) const {
    const FormatTraits& traits = surface.traits;
    return traits.needs_conversion &&
           // DepthStencil formats are handled elsewhere due to de-interleaving.
           traits.aspect != (vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil);
}

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceParams& params,
                 const VideoCore::SurfaceFlagBits& initial_flag_bits)
    : SurfaceBase{params, initial_flag_bits}, runtime{runtime_}, instance{runtime_.GetInstance()},
      scheduler{runtime_.GetScheduler()}, traits{instance.GetTraits(pixel_format)},
      handles{Handle(instance), Handle(instance), Handle(instance), Handle(instance),
              Handle(instance)} {
    if (pixel_format == VideoCore::PixelFormat::Invalid || !traits.transfer_support) {
        return;
    }

    if (True(flags & VideoCore::SurfaceFlagBits::ShadowSource) &&
        traits.native != vk::Format::eR8G8B8A8Unorm) {
        // If the surface is a shadow source, it needs conversion
        // to be forced as it always has to be RGBA8
        traits = instance.GetTraits(VideoCore::PixelFormat::RGBA8);
        traits.needs_conversion = true;
    }

    // An ETC1 texture at the console's size keeps its blocks for the GPU to decode. Not a cube
    // (its faces are copied in as they are, the other way up to the cube's own) and not one that
    // is enlarged or filtered (a filter writes pixels). If any block uses differential mode with
    // 5-bit mod-32 channel wrap, decode on CPU instead so we preserve full 5-bit PICA200 precision
    // (hardware ETC2 would reinterpret overflowing diff blocks as T/H/Planar mode, and transcoding
    // to 4-bit individual mode loses 1 bit).
    if (pixel_format == VideoCore::PixelFormat::ETC1 && runtime.EtcBlockTraits() &&
        texture_type == VideoCore::TextureType::Texture2D && !IsScaled() && sample_count == 1 &&
        False(flags & VideoCore::SurfaceFlagBits::ShadowSource)) {
        bool has_overflowing_etc1 = false;
        const u32 check_size = end > addr ? (end - addr) : 0u;
        if (check_size > 0 && runtime.GetMemory().PhysicalBytesFrom(addr) >= check_size) {
            if (const u8* guest_ptr = runtime.GetMemory().GpuRead(addr, check_size)) {
                has_overflowing_etc1 =
                    VideoCore::HasOverflowingETC1Block(std::span<const u8>{guest_ptr, check_size});
            }
        }
        if (!has_overflowing_etc1) {
            traits = *runtime.EtcBlockTraits();
            keeps_etc_blocks = true;
        }
    }

    // A shadow map is read through an R32 view and written as a storage image. An image
    // created for that gets no framebuffer compression on some GPUs (an Adreno 6xx leaves it
    // off for an image with storage usage, an Adreno 6xx or 7xx for one with a view format of
    // another kind), and compression is worth a third of the frame where memory traffic is the
    // limit. So only a surface known to be a shadow source starts out that way, and one of
    // guest pixels that needed it before; one of guest pixels that a conversion wrote as a
    // storage image starts out with storage usage alone; any other gets such images when it
    // turns out to need them, see MakeStorageCapable.
    const TextureRuntime::StorageNeed had_need =
        traits.native == vk::Format::eR8G8B8A8Unorm ? runtime.HadStorageUse(addr, width, height)
                                                    : TextureRuntime::StorageNeed::None;
    const bool is_mutable =
        traits.native == vk::Format::eR8G8B8A8Unorm &&
        (True(flags & VideoCore::SurfaceFlagBits::ShadowSource) ||
         had_need == TextureRuntime::StorageNeed::R32View);
    const bool is_written_as_storage = had_need == TextureRuntime::StorageNeed::Writes;

    const vk::Format format = traits.native;

    ASSERT_MSG(format != vk::Format::eUndefined && levels >= 1,
               "Image allocation parameters are invalid");

    boost::container::static_vector<vk::Image, 3> raw_images;

    vk::ImageCreateFlags flags{};
    if (texture_type == VideoCore::TextureType::CubeMap) {
        flags |= vk::ImageCreateFlagBits::eCubeCompatible;
    }
    if (is_mutable) {
        flags |= vk::ImageCreateFlagBits::eMutableFormat;
    }

    // Ensure color formats have the color attachment bit set for framebuffers
    auto usage = traits.usage;
    const bool is_color =
        (traits.aspect & vk::ImageAspectFlagBits::eColor) != vk::ImageAspectFlags{};
    if (is_color && !keeps_etc_blocks) {
        usage |= vk::ImageUsageFlagBits::eColorAttachment;
    }
    if ((is_mutable || is_written_as_storage) && traits.storage_support) {
        usage |= vk::ImageUsageFlagBits::eStorage;
    }

    const bool need_format_list = is_mutable && instance.IsImageFormatListSupported();
    image_usage = usage;
    image_flags = flags;
    image_format_list = need_format_list;
    has_image_params = true;
    // The stencil of a depth and stencil surface is declared as sampled only for guest pixels
    // whose stencil was sampled before, see MakeStencilSampleable
    image_stencil_sampled = !static_cast<bool>(traits.aspect & vk::ImageAspectFlagBits::eStencil) ||
                            !instance.IsSeparateStencilUsageSupported() ||
                            runtime.HadStencilUse(addr, width, height);
    handles[Type::Base].Create(width, height, levels, texture_type, format,
                               vk::SampleCountFlagBits::e1, usage, flags, traits.aspect,
                               need_format_list, DebugName(false), image_stencil_sampled);
    raw_images.emplace_back(handles[Type::Base].image);

    // The image at the surface's scale (smaller than the guest's along an axis where a target
    // has half of the console's own resolution there)
    if (IsScaled()) {
        handles[Type::Scaled].Create(GetScaledWidth(), GetScaledHeight(), levels, texture_type,
                                     format, vk::SampleCountFlagBits::e1, usage, flags,
                                     traits.aspect, need_format_list, DebugName(true),
                                     image_stencil_sampled);
        raw_images.emplace_back(handles[Type::Scaled].image);
    }

    // Upscaled+MSAA image
    if (sample_count > 1) {
        handles[Type::MultiSampled].Create(
            GetScaledWidth(), GetScaledHeight(), levels, texture_type, format,
            vk::SampleCountFlagBits(sample_count), traits.usage, flags, traits.aspect,
            need_format_list, DebugName(true, false, sample_count));
        raw_images.emplace_back(handles[Type::MultiSampled].image);
    }

    current = IsScaled() ? Type::Scaled : Type::Base;

    runtime.renderpass_cache.EndRendering();
    scheduler.Record([raw_images, aspect = traits.aspect,
                      write = WritesNewImages(format)](vk::CommandBuffer cmdbuf) {
        InitImages(cmdbuf, aspect, raw_images,
                   write ? std::span<const vk::Image>{raw_images} : std::span<const vk::Image>{});
    });
}

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceBase& surface,
                 const VideoCore::Material* mat)
    : SurfaceBase{surface}, runtime{runtime_}, instance{runtime_.GetInstance()},
      scheduler{runtime_.GetScheduler()}, traits{instance.GetTraits(mat->format)},
      handles{Handle(instance), Handle(instance), Handle(instance), Handle(instance),
              Handle(instance)} {
    // The pack's texture is pixels, the right way up, whatever the guest's was
    keeps_etc_blocks = false;
    if (!traits.transfer_support) {
        return;
    }

    const bool has_normal = mat && mat->Map(MapType::Normal);
    const vk::Format format = traits.native;

    boost::container::static_vector<vk::Image, 4> raw_images;

    vk::ImageCreateFlags flags{};
    if (texture_type == VideoCore::TextureType::CubeMap) {
        flags |= vk::ImageCreateFlagBits::eCubeCompatible;
    }

    const std::string debug_name = DebugName(false, true);
    handles[Type::Base].Create(mat->width, mat->height, levels, texture_type, format,
                               vk::SampleCountFlagBits::e1, traits.usage, flags, traits.aspect,
                               false, debug_name);
    raw_images.emplace_back(handles[Type::Base].image);

    // The pack's picture is the one that is shown, at the pack's size: it has no second image at
    // the surface's scale. (A texture filter gives every texture the resolution scale, for the
    // image it enlarges the game's own pixels into; UploadCustom writes the first image only,
    // and such a second one was shown, never written: black textures with a filter on.)
    if (sample_count > 1) {
        handles[Type::MultiSampled].Create(
            GetScaledWidth(), GetScaledHeight(), levels, texture_type, format,
            vk::SampleCountFlagBits(sample_count), traits.usage, flags, traits.aspect, false,
            DebugName(!res_scale.IsNative(), true, sample_count));
        raw_images.emplace_back(handles[Type::MultiSampled].image);
    }
    if (has_normal) {
        handles[Type::Custom].Create(mat->width, mat->height, levels, texture_type, format,
                                     vk::SampleCountFlagBits::e1, traits.usage, flags,
                                     traits.aspect, false, debug_name);
        raw_images.emplace_back(handles[Type::Custom].image);
    }

    current = Type::Base;

    boost::container::static_vector<vk::Image, 4> written_images;
    if (WritesNewImages(format)) {
        written_images = raw_images;
    }

    runtime.renderpass_cache.EndRendering();
    scheduler.Record(
        [raw_images, written_images, aspect = traits.aspect](vk::CommandBuffer cmdbuf) {
            InitImages(cmdbuf, aspect, raw_images, written_images);
        });

    custom_format = mat->format;
    material = mat;
}

void Surface::Upload(const VideoCore::BufferTextureCopy& upload,
                     const VideoCore::StagingData& staging) {
    NoteAllWritten();
    runtime.renderpass_cache.EndRendering();

    const RecordParams params = {
        .aspect = Aspect(),
        .pipeline_flags = PipelineStageFlags(),
        .src_access = AccessFlags(),
        .src_image = Image(Type::Base),
    };

    // An image of ETC1 blocks has its rows from the top (SurfaceBase::keeps_etc_blocks)
    const u32 level_height = std::max(1u, height >> upload.texture_level);
    const s32 row = keeps_etc_blocks
                        ? static_cast<s32>(level_height - upload.texture_rect.top)
                        : static_cast<s32>(upload.texture_rect.bottom);
    scheduler.Record([buffer = runtime.upload_buffer.Handle(), format = traits.native, params,
                      staging, upload, row](vk::CommandBuffer cmdbuf) {
        boost::container::static_vector<vk::BufferImageCopy, 2> buffer_image_copies;

        const auto rect = upload.texture_rect;
        buffer_image_copies.emplace_back(vk::BufferImageCopy{
            .bufferOffset = upload.buffer_offset,
            .bufferRowLength = rect.GetWidth(),
            .bufferImageHeight = rect.GetHeight(),
            .imageSubresource{
                .aspectMask = params.aspect,
                .mipLevel = upload.texture_level,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .imageOffset = {static_cast<s32>(rect.left), row, 0},
            .imageExtent = {rect.GetWidth(), rect.GetHeight(), 1},
        });

        if (params.aspect & vk::ImageAspectFlagBits::eStencil) {
            buffer_image_copies[0].imageSubresource.aspectMask = vk::ImageAspectFlagBits::eDepth;

            vk::BufferImageCopy& stencil_copy =
                buffer_image_copies.emplace_back(buffer_image_copies[0]);
            stencil_copy = buffer_image_copies[0];
            stencil_copy.bufferOffset += UnpackDepthStencil(staging, format);
            stencil_copy.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eStencil;
        }

        const vk::ImageMemoryBarrier read_barrier = {
            .srcAccessMask = params.src_access,
            .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eTransferDstOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = params.src_image,
            .subresourceRange = MakeSubresourceRange(params.aspect, upload.texture_level),
        };
        const vk::ImageMemoryBarrier write_barrier = {
            .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
            .dstAccessMask = params.src_access,
            .oldLayout = vk::ImageLayout::eTransferDstOptimal,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = params.src_image,
            .subresourceRange = MakeSubresourceRange(params.aspect, upload.texture_level),
        };

        cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, read_barrier);

        cmdbuf.copyBufferToImage(buffer, params.src_image, vk::ImageLayout::eTransferDstOptimal,
                                 buffer_image_copies);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, write_barrier);
    });

    runtime.upload_buffer.Commit(staging.size);

    if (IsScaled()) {
        ASSERT_MSG(handles[Type::Scaled], "Scaled allocation missing during upload");

        const VideoCore::TextureBlit blit = {
            .src_level = upload.texture_level,
            .dst_level = upload.texture_level,
            .src_rect = upload.texture_rect,
            .dst_rect = Scaling().Rect(upload.texture_rect),
        };
        // The texture filters assume the same scale in both directions.
        if ((type != SurfaceType::Color && type != SurfaceType::Texture) || half_scale_x ||
            half_scale_y || !runtime.blit_helper.Filter(*this, blit)) {
            BlitScale(blit, true);
        }
    }
}

void Surface::UploadCustom(const VideoCore::Material* material, u32 level) {
    NoteAllWritten();
    const u32 width = material->width;
    const u32 height = material->height;
    const auto color = material->textures[0];
    const Common::Rectangle rect{0U, height, width, 0U};

    const auto upload = [&](Type type, VideoCore::CustomTexture* texture) {
        const u32 custom_size = static_cast<u32>(texture->data.size());
        const RecordParams params = {
            .aspect = vk::ImageAspectFlagBits::eColor,
            .pipeline_flags = PipelineStageFlags(),
            .src_access = AccessFlags(),
            .src_image = Image(type),
        };

        // All supported custom texel block sizes divide 16.
        const auto [data, offset, invalidate] = runtime.upload_buffer.Map(custom_size, 16);
        std::memcpy(data, texture->data.data(), custom_size);
        runtime.upload_buffer.Commit(custom_size);

        scheduler.Record([buffer = runtime.upload_buffer.Handle(), level, params, rect,
                          offset = offset](vk::CommandBuffer cmdbuf) {
            const vk::BufferImageCopy buffer_image_copy = {
                .bufferOffset = offset,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource{
                    .aspectMask = params.aspect,
                    .mipLevel = level,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .imageOffset = {static_cast<s32>(rect.left), static_cast<s32>(rect.bottom), 0},
                .imageExtent = {rect.GetWidth(), rect.GetHeight(), 1},
            };

            const vk::ImageMemoryBarrier read_barrier = {
                .srcAccessMask = params.src_access,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, level),
            };
            const vk::ImageMemoryBarrier write_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = params.src_access,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, level),
            };

            cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, read_barrier);

            cmdbuf.copyBufferToImage(buffer, params.src_image, vk::ImageLayout::eTransferDstOptimal,
                                     buffer_image_copy);

            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, write_barrier);
        });
    };

    upload(Type::Base, color);
    if (auto* texture = material->Map(MapType::Normal); texture && handles[Type::Custom].image) {
        upload(Type::Custom, texture);
    }
}

void Surface::Download(const VideoCore::BufferTextureCopy& download,
                       const VideoCore::StagingData& staging, bool wait) {
    runtime.NoteRead(*this, nullptr, "a download to the game's memory");
    SCOPE_EXIT({
        if (wait) {
            scheduler.Finish();
        }
        runtime.download_buffer.Commit(staging.size);
    });

    runtime.renderpass_cache.EndRendering();

    if (pixel_format == PixelFormat::D24S8) {
        runtime.blit_helper.DepthToBuffer(*this, runtime.download_buffer.Handle(), download);
        return;
    }

    // (A texture pack's picture has no image at a scale, see its constructor)
    if (IsScaled() && handles[Type::Scaled]) {
        const VideoCore::TextureBlit blit = {
            .src_level = download.texture_level,
            .dst_level = download.texture_level,
            .src_rect = Scaling().Rect(download.texture_rect),
            .dst_rect = download.texture_rect,
        };

        BlitScale(blit, false);
    }

    const RecordParams params = {
        .aspect = Aspect(),
        .pipeline_flags = PipelineStageFlags(),
        .src_access = AccessFlags(),
        .src_image = Image(Type::Base),
    };

    scheduler.Record(
        [buffer = runtime.download_buffer.Handle(), params, download](vk::CommandBuffer cmdbuf) {
            const auto rect = download.texture_rect;
            const vk::BufferImageCopy buffer_image_copy = {
                .bufferOffset = download.buffer_offset,
                .bufferRowLength = rect.GetWidth(),
                .bufferImageHeight = rect.GetHeight(),
                .imageSubresource{
                    .aspectMask = params.aspect,
                    .mipLevel = download.texture_level,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .imageOffset = {static_cast<s32>(rect.left), static_cast<s32>(rect.bottom), 0},
                .imageExtent = {rect.GetWidth(), rect.GetHeight(), 1},
            };

            const vk::ImageMemoryBarrier read_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, download.texture_level),
            };
            const vk::ImageMemoryBarrier image_write_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, download.texture_level),
            };
            const vk::MemoryBarrier memory_write_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
            };

            cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, read_barrier);

            cmdbuf.copyImageToBuffer(params.src_image, vk::ImageLayout::eTransferSrcOptimal, buffer,
                                     buffer_image_copy);

            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                                   vk::DependencyFlagBits::eByRegion, memory_write_barrier, {},
                                   image_write_barrier);
        });
}

void Surface::ScaleUp(Common::ResolutionScale new_scale, u8 new_sample_count) {
    runtime.NoteRead(*this, nullptr, "a change of its scale");
    if (keeps_etc_blocks) [[unlikely]] {
        // Only a texture at the console's size keeps its blocks, and nothing larger is made of
        // the same guest pixels while it does (a texture filter enlarges them all)
        LOG_ERROR(Render_Vulkan, "An image of ETC1 blocks was not enlarged");
        return;
    }
    NoteAllWritten();
    // (The images it left are of the old size)
    DropHeldImages();
    // Of the kind the surface's images are, see the constructor
    const bool is_mutable =
        has_image_params &&
        static_cast<bool>(image_flags & vk::ImageCreateFlagBits::eMutableFormat);
    const vk::ImageUsageFlags scaled_usage = has_image_params ? image_usage : traits.usage;
    const bool format_list = has_image_params && image_format_list;

    vk::ImageCreateFlags flags{};
    if (texture_type == VideoCore::TextureType::CubeMap) {
        flags |= vk::ImageCreateFlagBits::eCubeCompatible;
    }
    if (is_mutable) {
        flags |= vk::ImageCreateFlagBits::eMutableFormat;
    }

    const bool res_scale_modified = res_scale != new_scale;
    if (res_scale_modified && !new_scale.IsNative()) {
        res_scale = new_scale;

        // The surface moves to another image. What was recorded so far can be for the one it
        // was in, and for the second one that goes with it.
        RetireForNewImages(Type::Scaled);
        RetireForNewImages(Type::Copy);
        handles[Type::Scaled].Create(GetScaledWidth(), GetScaledHeight(), levels, texture_type,
                                     traits.native, vk::SampleCountFlagBits::e1, scaled_usage,
                                     flags, traits.aspect, format_list, DebugName(true),
                                     image_stencil_sampled);
        current = Type::Scaled;
        image_generation++;

        runtime.renderpass_cache.EndRendering();
        scheduler.Record([raw_images = std::array{Image()}, aspect = traits.aspect,
                          write = WritesNewImages(traits.native)](vk::CommandBuffer cmdbuf) {
            InitImages(cmdbuf, aspect, raw_images,
                       write ? std::span<const vk::Image>{raw_images}
                             : std::span<const vk::Image>{});
        });

        for (u32 level = 0; level < levels; level++) {
            const VideoCore::TextureBlit blit = {
                .src_level = level,
                .dst_level = level,
                .src_rect = GetRect(level),
                .dst_rect = GetScaledRect(level),
            };
            BlitScale(blit, true);
        }
    }

    if ((res_scale_modified || sample_count != new_sample_count) && new_sample_count > 1) {
        sample_count = new_sample_count;
        msaa_resolve_dirty = false;
        RetireForNewImages(Type::MultiSampled);
        image_generation++;
        handles[Type::MultiSampled].Create(
            GetScaledWidth(), GetScaledHeight(), levels, texture_type, traits.native,
            vk::SampleCountFlagBits(sample_count), traits.usage, flags, traits.aspect, false,
            DebugName(IsScaled(), false, sample_count));

        // The multi-sampled image is just a transient image that is almost always immediately
        // resolved into the current image, and should not be representative of the entire surface!
        //
        // current = Type::MultiSampled;

        runtime.renderpass_cache.EndRendering();
        scheduler.Record([raw_images = std::array{Image(Type::MultiSampled)},
                          aspect = traits.aspect,
                          write = WritesNewImages(traits.native)](vk::CommandBuffer cmdbuf) {
            InitImages(cmdbuf, aspect, raw_images,
                       write ? std::span<const vk::Image>{raw_images}
                             : std::span<const vk::Image>{});
        });
    }
}

u32 Surface::GetInternalBytesPerPixel() const {
    // Request 5 bytes for D24S8 as well because we can use the
    // extra space when deinterleaving the data during upload
    if (traits.native == vk::Format::eD24UnormS8Uint) {
        return 5;
    }

    return vk::blockSize(traits.native);
}

vk::AccessFlags Surface::AccessFlags() const noexcept {
    const bool is_color = static_cast<bool>(Aspect() & vk::ImageAspectFlagBits::eColor);
    const vk::AccessFlags attachment_flags =
        is_color
            ? vk::AccessFlagBits::eColorAttachmentRead | vk::AccessFlagBits::eColorAttachmentWrite
            : vk::AccessFlagBits::eDepthStencilAttachmentRead |
                  vk::AccessFlagBits::eDepthStencilAttachmentWrite;

    return vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eTransferRead |
           vk::AccessFlagBits::eTransferWrite |
           (is_framebuffer ? attachment_flags : vk::AccessFlagBits::eNone) |
           (is_storage ? vk::AccessFlagBits::eShaderWrite : vk::AccessFlagBits::eNone);
}

vk::PipelineStageFlags Surface::PipelineStageFlags() const noexcept {
    const bool is_color = static_cast<bool>(Aspect() & vk::ImageAspectFlagBits::eColor);
    const vk::PipelineStageFlags attachment_flags =
        is_color ? vk::PipelineStageFlagBits::eColorAttachmentOutput
                 : vk::PipelineStageFlagBits::eEarlyFragmentTests |
                       vk::PipelineStageFlagBits::eLateFragmentTests;

    return vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eFragmentShader |
           (is_framebuffer ? attachment_flags : vk::PipelineStageFlagBits::eNone) |
           (is_storage ? vk::PipelineStageFlagBits::eComputeShader
                       : vk::PipelineStageFlagBits::eNone);
}

bool Surface::MakeStorageCapable(bool r32_view) {
    if (!has_image_params || !traits.storage_support ||
        traits.native != vk::Format::eR8G8B8A8Unorm) {
        return false;
    }
    if (HasStorageUsage() && (HasR32View() || !r32_view)) {
        return false;
    }
    runtime.renderpass_cache.EndRendering();
    NoteAllWritten();

    image_usage |= vk::ImageUsageFlagBits::eStorage;
    if (r32_view) {
        image_flags |= vk::ImageCreateFlagBits::eMutableFormat;
        image_format_list = instance.IsImageFormatListSupported();
    }

    RemakeImages();
    runtime.NoteStorageUse(addr, width, height, r32_view);
    LOG_INFO(Render_Vulkan, "Surface {}x{} @{:08X} was given images {}", GetScaledWidth(),
             GetScaledHeight(), addr,
             r32_view ? "a shadow map can use" : "a compute shader can write");
    return true;
}

bool Surface::MakeStencilSampleable() {
    if (image_stencil_sampled || !has_image_params) {
        return false;
    }
    runtime.renderpass_cache.EndRendering();
    NoteAllWritten();

    image_stencil_sampled = true;

    RemakeImages();
    runtime.NoteStencilUse(addr, width, height);
    LOG_INFO(Render_Vulkan, "Surface {}x{} @{:08X} was given images whose stencil can be sampled",
             GetScaledWidth(), GetScaledHeight(), addr);
    return true;
}

bool Surface::MakeReadInPlace() {
    if (!CanSwapForOverwrite()) {
        return false;
    }
    if (image_usage & vk::ImageUsageFlagBits::eInputAttachment) {
        return true;
    }
    if (serial.value != 0 && runtime.HasPendingBlits()) [[unlikely]] {
        // The surface gets other images: the blits that wait hold them by name
        runtime.CarryOutBlitsFrom(serial.value);
        runtime.CarryOutBlitsInto(serial.value);
    }
    runtime.renderpass_cache.EndRendering();
    NoteAllWritten();

    image_usage |= vk::ImageUsageFlagBits::eInputAttachment;

    RemakeImages();
    LOG_INFO(Render_Vulkan,
             "Surface {}x{} @{:08X} was given images a render pass can read as it draws to them",
             GetScaledWidth(), GetScaledHeight(), addr);
    return true;
}

namespace {

/// A rectangle of an image, x0 < x1 and y0 < y1 unless it is empty
struct Box {
    u32 x0;
    u32 y0;
    u32 x1;
    u32 y1;
    bool Empty() const {
        return x0 >= x1 || y0 >= y1;
    }
    bool Touches(const Box& other) const {
        return x0 < other.x1 && other.x0 < x1 && y0 < other.y1 && other.y0 < y1;
    }
    bool Holds(const Box& other) const {
        return x0 <= other.x0 && y0 <= other.y0 && x1 >= other.x1 && y1 >= other.y1;
    }
};

Box BoxOf(const Common::Rectangle<u32>& rect, u32 width, u32 height) {
    return Box{std::min(std::min(rect.left, rect.right), width),
               std::min(std::min(rect.bottom, rect.top), height),
               std::min(std::max(rect.left, rect.right), width),
               std::min(std::max(rect.bottom, rect.top), height)};
}

enum class Cut { Untouched, Gone, Shrunk, NoRectangle };

/// Takes `cut` off `box`, if what is left is one rectangle
Cut CutBox(Box& box, const Box& cut) {
    if (!box.Touches(cut)) {
        return Cut::Untouched;
    }
    if (cut.Holds(box)) {
        return Cut::Gone;
    }
    if (cut.x0 <= box.x0 && cut.x1 >= box.x1) {
        if (cut.y0 <= box.y0) {
            box.y0 = cut.y1;
            return Cut::Shrunk;
        }
        if (cut.y1 >= box.y1) {
            box.y1 = cut.y0;
            return Cut::Shrunk;
        }
    }
    if (cut.y0 <= box.y0 && cut.y1 >= box.y1) {
        if (cut.x0 <= box.x0) {
            box.x0 = cut.x1;
            return Cut::Shrunk;
        }
        if (cut.x1 >= box.x1) {
            box.x1 = cut.x0;
            return Cut::Shrunk;
        }
    }
    return Cut::NoRectangle;
}

} // Anonymous namespace

vk::ImageView Surface::RawSampleView(bool opaque) {
    Handle& handle = handles[current];
    const ViewType view_type = opaque ? ViewType::Opaque : ViewType::Sample;
    if (!handle.image_views[view_type]) {
        const vk::ImageViewCreateInfo view_info = {
            .image = handle.image,
            .viewType = vk::ImageViewType::e2D,
            .format = traits.native,
            .components{
                .a = opaque ? vk::ComponentSwizzle::eOne : vk::ComponentSwizzle::eIdentity,
            },
            .subresourceRange{
                .aspectMask = traits.aspect,
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        };
        handle.image_views[view_type] = instance.GetDevice().createImageView(view_info);
    }
    return handle.image_views[view_type];
}

void Surface::CutLazyParts(u32 x0, u32 y0, u32 x1, u32 y1) {
    const Box cut{std::min(x0, x1), std::min(y0, y1), std::max(x0, x1), std::max(y0, y1)};
    for (std::size_t i = 0; i < lazy_parts.size();) {
        LazyPart& part = lazy_parts[i];
        Box box{part.x0, part.y0, part.x1, part.y1};
        switch (CutBox(box, cut)) {
        case Cut::Gone:
            CITRA_FRAME_DUMP("  vk a part of {}x{} that was still in the image the surface left "
                             "is overwritten: not fetched",
                             part.x1 - part.x0, part.y1 - part.y0);
            runtime.LetGoOf(part.from);
            lazy_parts.erase(lazy_parts.begin() + i);
            continue;
        case Cut::Shrunk:
            part.x0 = box.x0;
            part.y0 = box.y0;
            part.x1 = box.x1;
            part.y1 = box.y1;
            break;
        default:
            // (Untouched, or what is left is no rectangle: it stays whole and is fetched before
            // the write, see NoteWritten)
            break;
        }
        i++;
    }
    PartsLeftChanged();
}

void Surface::PartsLeftChanged() {
    if (lazy_parts.empty()) {
        runtime.NoteNoPartsLeftBehind(addr);
    } else {
        runtime.NotePartsLeftBehind(addr, end);
    }
}

void Surface::TakeLazyParts(const Common::Rectangle<u32>* within) {
    if (lazy_parts.empty()) {
        return;
    }
    const Box wanted = within ? BoxOf(*within, GetScaledWidth(), GetScaledHeight())
                              : Box{0, 0, GetScaledWidth(), GetScaledHeight()};
    boost::container::small_vector<LazyPart, 8> taken;
    for (std::size_t i = 0; i < lazy_parts.size();) {
        const LazyPart& part = lazy_parts[i];
        if (!wanted.Touches(Box{part.x0, part.y0, part.x1, part.y1})) {
            i++;
            continue;
        }
        taken.push_back(std::move(lazy_parts[i]));
        lazy_parts.erase(lazy_parts.begin() + i);
    }
    if (taken.empty()) {
        return;
    }
    PartsLeftChanged();
    runtime.renderpass_cache.EndRendering();
    for (LazyPart& part : taken) {
        const RecordParams params = {
            .aspect = Aspect(),
            .pipeline_flags = PipelineStageFlags(),
            .src_access = AccessFlags(),
            .dst_access = AccessFlags(),
            .src_image = part.from->handle.image,
            .dst_image = handles[current].image,
        };
        const vk::ImageSubresourceLayers layers = {
            .aspectMask = Aspect(),
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        };
        boost::container::small_vector<vk::ImageCopy, 2> copies;
        copies.push_back(vk::ImageCopy{
            .srcSubresource = layers,
            .srcOffset = {static_cast<s32>(part.x0), static_cast<s32>(part.y0), 0},
            .dstSubresource = layers,
            .dstOffset = {static_cast<s32>(part.x0), static_cast<s32>(part.y0), 0},
            .extent = {part.x1 - part.x0, part.y1 - part.y0, 1},
        });
        CITRA_FRAME_DUMP("  vk a part of {}x{} at {},{} is fetched from the image the surface left",
                         part.x1 - part.x0, part.y1 - part.y0, part.x0, part.y0);
        RecordCopies(scheduler, params, std::move(copies));
        Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::Copy,
                                         u64{part.x1 - part.x0} * (part.y1 - part.y0));
        runtime.LetGoOf(part.from);
    }
}

bool Surface::NoteOverwritten(const Common::Rectangle<u32>& rect) {
    const Box box = BoxOf(rect, GetScaledWidth(), GetScaledHeight());
    if (box.Empty()) {
        return false;
    }
    if (!lazy_parts.empty()) {
        CutLazyParts(box.x0, box.y0, box.x1, box.y1);
    }
    return HandOver(rect);
}

bool Surface::HandOver(const Common::Rectangle<u32>& rect) {
    if (serial.value == 0 || !CanSwapForOverwrite()) {
        return false;
    }
    const u64 waiting = runtime.PixelsOfBlitsReading(serial.value);
    const u32 width = GetScaledWidth();
    const u32 height = GetScaledHeight();
    const Box box = BoxOf(rect, width, height);
    // Only where a picture's worth is overwritten: what stays behind of the surface has to be
    // fetched sooner or later, and for a small write that is more than the blit would move
    if (waiting == 0 || box.Empty() || u64{box.x1 - box.x0} * (box.y1 - box.y0) * 2 < waiting) {
        return false;
    }
    // An image to go on in: one the surface left that nothing needs any more, or a new one
    std::shared_ptr<HeldImage> other;
    for (const std::shared_ptr<HeldImage>& image : held_images) {
        if (image->users == 0) {
            other = image;
            break;
        }
    }
    const bool made = !other;
    if (made) {
        if (held_images.size() >= MAX_HELD_IMAGES) {
            return false;
        }
        other = std::make_shared<HeldImage>(instance);
        other->handle.Create(width, height, levels, texture_type, traits.native,
                             vk::SampleCountFlagBits::e1, image_usage, image_flags, traits.aspect,
                             image_format_list, {}, image_stencil_sampled);
        other->slot = next_image_slot++;
        if (next_image_slot == copy_slot) {
            // (The numbers come round: nothing made for an earlier image must be taken for one
            // of these)
            next_image_slot = 1;
            image_generation++;
        }
        held_images.push_back(other);
    }
    runtime.renderpass_cache.EndRendering();
    // Whatever else waits to be read from the image or put into it goes first
    runtime.CarryOutForHandOver(serial.value);
    if (made) {
        scheduler.Record([images = std::array{other->handle.image}, aspect = traits.aspect,
                          write = WritesNewImages(traits.native)](vk::CommandBuffer cmdbuf) {
            InitImages(cmdbuf, aspect, images,
                       write ? std::span<const vk::Image>{images} : std::span<const vk::Image>{});
        });
    }

    // What the surface holds outside the rectangle stays in the image it leaves until it is
    // needed: the strips beside the rectangle over all the rows, and what is below and above
    // it between them (the same pieces each time a game overwrites the same rectangle, so
    // that those of the time before, where they still wait, stand for these).
    CutLazyParts(box.x0, box.y0, box.x1, box.y1);
    TakeLazyParts(&rect);
    if (lazy_parts.size() + 4 > lazy_parts.capacity()) {
        TakeLazyParts();
    }
    boost::container::static_vector<Box, 4> pieces;
    if (box.x0 > 0) {
        pieces.push_back(Box{0, 0, box.x0, height});
    }
    if (box.x1 < width) {
        pieces.push_back(Box{box.x1, 0, width, height});
    }
    if (box.y0 > 0) {
        pieces.push_back(Box{box.x0, 0, box.x1, box.y0});
    }
    if (box.y1 < height) {
        pieces.push_back(Box{box.x0, box.y1, box.x1, height});
    }
    for (std::size_t i = 0; i < pieces.size();) {
        const Box piece = pieces[i];
        bool held_whole = false;
        bool held_in_part = false;
        for (const LazyPart& part : lazy_parts) {
            const Box waiting{part.x0, part.y0, part.x1, part.y1};
            if (waiting.Holds(piece)) {
                held_whole = true;
            } else if (waiting.Touches(piece)) {
                held_in_part = true;
            }
        }
        if (held_whole) {
            // (It is still where the part that waits has it)
            pieces.erase(pieces.begin() + i);
            continue;
        }
        if (held_in_part) {
            // (Fetched into the image that is left, which then has all of the piece)
            const Common::Rectangle<u32> area{piece.x0, piece.y1, piece.x1, piece.y0};
            TakeLazyParts(&area);
        }
        i++;
    }

    std::swap(handles[current], other->handle);
    std::swap(image_slot, other->slot);
    // (`other` is the image the surface was in from here on)
    other->users = runtime.HoldBlitsReading(serial.value, other);
    if ((Common::TraceMarkers::Experiments6() & Common::TraceMarkers::PassLog) != 0) [[unlikely]] {
        LOG_INFO(Render_Vulkan,
                 "PassLog: surface @{:08X} leaves image {:X} to {} blits and goes on in {} image "
                 "{:X} ({} images held)",
                 addr, reinterpret_cast<u64>(static_cast<VkImage>(other->handle.image)),
                 other->users, made ? "a new" : "the kept",
                 reinterpret_cast<u64>(static_cast<VkImage>(handles[current].image)),
                 held_images.size());
    }
    for (const Box& piece : pieces) {
        lazy_parts.push_back(LazyPart{piece.x0, piece.y0, piece.x1, piece.y1, other});
        other->users++;
    }
    PartsLeftChanged();
    // (The second image, see SwapForOverwrite, is as far from this one as can be told)
    copy_differs_all = true;
    CITRA_FRAME_DUMP("  vk the surface @{:08X} leaves its image to {} blits that wait and goes on "
                     "in {} one: {}x{} at {},{} is overwritten, {} parts stay behind",
                     addr, other->users - static_cast<u32>(pieces.size()),
                     made ? "a new" : "another", box.x1 - box.x0, box.y1 - box.y0, box.x0, box.y0,
                     pieces.size());
    return true;
}

void Surface::DropHeldImages() {
    if (held_images.empty() && lazy_parts.empty()) {
        return;
    }
    TakeLazyParts();
    if (serial.value != 0) {
        runtime.CarryOutHeldBlits(serial.value);
    }
    for (std::shared_ptr<HeldImage>& image : held_images) {
        if (image->handle) {
            runtime.Retire(std::move(image->handle));
        }
    }
    held_images.clear();
}

void Surface::RetireForNewImages(Type type) {
    // The framebuffer of the multisampled image is for the one it resolves into as well
    Handle& multisampled = handles[Type::MultiSampled];
    if (multisampled.framebuffer) {
        Handle old{instance};
        old.framebuffer = std::exchange(multisampled.framebuffer, VK_NULL_HANDLE);
        runtime.Retire(std::move(old));
    }
    if (handles[type]) {
        runtime.Retire(std::move(handles[type]));
    }
}

void Surface::RemakeImages() {
    runtime.NoteRead(*this, nullptr, "new images made of it");
    // (The images it left are of the old kind too)
    DropHeldImages();
    // The second image holds nothing that lasts: it is made again when it is needed
    RetireForNewImages(Type::Copy);
    for (const Type type : {Type::Base, Type::Scaled}) {
        Handle& handle = handles[type];
        if (!handle) {
            continue;
        }
        Handle fresh{instance};
        fresh.Create(handle.width, handle.height, handle.levels, texture_type, traits.native,
                     vk::SampleCountFlagBits::e1, image_usage, image_flags, traits.aspect,
                     image_format_list, DebugName(type == Type::Scaled), image_stencil_sampled);

        const RecordParams params = {
            .aspect = Aspect(),
            .pipeline_flags = PipelineStageFlags(),
            .src_access = AccessFlags(),
            .src_image = handle.image,
            .dst_image = fresh.image,
        };
        scheduler.Record([params, levels = handle.levels, layers = handle.layers,
                          width = handle.width, height = handle.height](vk::CommandBuffer cmdbuf) {
            const vk::ImageSubresourceRange range = {
                .aspectMask = params.aspect,
                .baseMipLevel = 0,
                .levelCount = levels,
                .baseArrayLayer = 0,
                .layerCount = layers,
            };
            const std::array pre_barriers = {
                vk::ImageMemoryBarrier{
                    .srcAccessMask = params.src_access,
                    .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                    .oldLayout = vk::ImageLayout::eGeneral,
                    .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = params.src_image,
                    .subresourceRange = range,
                },
                vk::ImageMemoryBarrier{
                    .srcAccessMask = vk::AccessFlagBits::eNone,
                    .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                    .oldLayout = vk::ImageLayout::eUndefined,
                    .newLayout = vk::ImageLayout::eTransferDstOptimal,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = params.dst_image,
                    .subresourceRange = range,
                },
            };
            const vk::ImageMemoryBarrier post_barrier = {
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = params.src_access,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = range,
            };
            boost::container::small_vector<vk::ImageCopy, 3> image_copies;
            for (u32 level = 0; level < levels; level++) {
                const vk::ImageSubresourceLayers subresource = {
                    .aspectMask = params.aspect,
                    .mipLevel = level,
                    .baseArrayLayer = 0,
                    .layerCount = layers,
                };
                image_copies.push_back(vk::ImageCopy{
                    .srcSubresource = subresource,
                    .srcOffset = {0, 0, 0},
                    .dstSubresource = subresource,
                    .dstOffset = {0, 0, 0},
                    .extent = {std::max(width >> level, 1u), std::max(height >> level, 1u), 1},
                });
            }
            cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, pre_barriers);
            cmdbuf.copyImage(params.src_image, vk::ImageLayout::eTransferSrcOptimal,
                             params.dst_image, vk::ImageLayout::eTransferDstOptimal, image_copies);
            cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                                   vk::DependencyFlagBits::eByRegion, {}, {}, post_barrier);
        });

        // Commands recorded so far use the old image, and so may views handed out for it
        RetireForNewImages(type);
        handle = std::move(fresh);
    }
    image_generation++;
}

bool Surface::EnsureCopyHandle() {
    auto& copy_handle = handles[Type::Copy];
    if (copy_handle) {
        return false;
    }
    if (has_image_params) {
        // Of the same kind as the image the surface is in, so that the two can change places
        copy_handle.Create(GetScaledWidth(), GetScaledHeight(), levels, texture_type, traits.native,
                           vk::SampleCountFlagBits::e1, image_usage, image_flags, traits.aspect,
                           image_format_list, {}, image_stencil_sampled);
    } else {
        vk::ImageCreateFlags flags{};
        if (texture_type == VideoCore::TextureType::CubeMap) {
            flags |= vk::ImageCreateFlagBits::eCubeCompatible;
        }
        copy_handle.Create(GetScaledWidth(), GetScaledHeight(), levels, texture_type, traits.native,
                           vk::SampleCountFlagBits::e1, traits.usage, flags, traits.aspect, false);
    }
    // Nothing is in it yet
    copy_differs_all = true;
    if (!WritesNewImages(traits.native)) {
        return true;
    }
    // Written once in full before anything else is done with it, see InitImages: a full-screen
    // effect drawn in place makes this image the colour target of a render pass that neither
    // loads nor clears. It is in the general layout after that.
    runtime.renderpass_cache.EndRendering();
    scheduler.Record([images = std::array{copy_handle.image}, aspect = traits.aspect](
                         vk::CommandBuffer cmdbuf) { InitImages(cmdbuf, aspect, images, images); });
    return false;
}

bool Surface::CanSwapForOverwrite() const noexcept {
    return has_image_params && levels == 1 && sample_count == 1 &&
           texture_type == VideoCore::TextureType::Texture2D &&
           traits.aspect == vk::ImageAspectFlagBits::eColor &&
           current == (IsScaled() ? Type::Scaled : Type::Base);
}

vk::ImageView Surface::SwapForOverwrite(const Common::Rectangle<u32>& rect) noexcept {
    if (serial.value != 0 && runtime.HasPendingBlits()) [[unlikely]] {
        // The surface's images change places: the blits that wait hold them by name
        runtime.CarryOutBlitsFrom(serial.value);
        runtime.CarryOutBlitsInto(serial.value);
    }
    const vk::ImageLayout copy_layout =
        EnsureCopyHandle() ? vk::ImageLayout::eUndefined : vk::ImageLayout::eGeneral;
    auto& copy_handle = handles[Type::Copy];

    runtime.renderpass_cache.EndRendering();

    // What is outside the rectangle, in up to four pieces: below, above, left and right
    const u32 width = GetScaledWidth();
    const u32 height = GetScaledHeight();
    const u32 left = std::min(std::min(rect.left, rect.right), width);
    const u32 right = std::min(std::max(rect.left, rect.right), width);
    const u32 bottom = std::min(std::min(rect.bottom, rect.top), height);
    const u32 top = std::min(std::max(rect.bottom, rect.top), height);
    std::array<vk::ImageCopy, 4> regions{};
    u32 num_regions = 0;
    const auto keep = [&regions, &num_regions](u32 x0, u32 y0, u32 x1, u32 y1) {
        if (x0 >= x1 || y0 >= y1) {
            return;
        }
        const vk::ImageSubresourceLayers layers = {
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        };
        regions[num_regions++] = vk::ImageCopy{
            .srcSubresource = layers,
            .srcOffset = {static_cast<s32>(x0), static_cast<s32>(y0), 0},
            .dstSubresource = layers,
            .dstOffset = {static_cast<s32>(x0), static_cast<s32>(y0), 0},
            .extent = {x1 - x0, y1 - y0, 1},
        };
    };
    // Only where the two images may differ: what was written to the first since the two last
    // changed places (or the second was brought up to date). The rest is the same in both.
    u32 from_x = 0;
    u32 from_y = 0;
    u32 to_x = width;
    u32 to_y = height;
    if (!copy_differs_all) {
        from_x = std::min(differs_x0, width);
        to_x = std::min(differs_x1, width);
        from_y = std::min(differs_y0, height);
        to_y = std::min(differs_y1, height);
    }
    keep(from_x, from_y, to_x, std::min(bottom, to_y));
    keep(from_x, std::max(top, from_y), to_x, to_y);
    keep(from_x, std::max(bottom, from_y), std::min(left, to_x), std::min(top, to_y));
    keep(std::max(right, from_x), std::max(bottom, from_y), to_x, std::min(top, to_y));
#ifdef CITRA_ENABLE_TRACE_MARKERS
    if (VideoCore::FrameStateDump::IsActive()) {
        u64 copied = 0;
        for (u32 i = 0; i < num_regions; i++) {
            copied += u64(regions[i].extent.width) * regions[i].extent.height;
        }
        CITRA_FRAME_DUMP("  vk of the {} pixels outside the rectangle {} are copied",
                         u64(width) * height - u64(right - left) * (top - bottom), copied);
    }
#endif
    {
        u64 moved = 0;
        for (u32 i = 0; i < num_regions; i++) {
            moved += u64{regions[i].extent.width} * regions[i].extent.height;
        }
        Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::SecondImage, moved);
        // (See SwapsCost. The first time, when the second image is made, says nothing.)
        if (copy_layout == vk::ImageLayout::eGeneral) {
            const bool costly = moved * 16 >= u64{width} * height;
            swap_history = static_cast<u8>((swap_history << 1) | (costly ? 1 : 0));
            if (std::popcount(swap_history) >= 3) {
                // (This surface is given up and made anew as the game goes from scene to scene:
                // the next one of these guest pixels need not find out again)
                runtime.NoteCostlySwaps(addr, this->width, this->height);
            }
        }
    }
    // From here on the two differ within the rectangle at the most: the draw fills it in the
    // one, the other keeps what was there
    copy_differs_all = false;
    differs_x0 = left;
    differs_x1 = right;
    differs_y0 = bottom;
    differs_y1 = top;

    const RecordParams params = {
        .aspect = Aspect(),
        .pipeline_flags = PipelineStageFlags(),
        .src_access = AccessFlags(),
        .src_image = Image(),
        .dst_image = copy_handle.image,
    };
    scheduler.Record([params, copy_layout, regions, num_regions](vk::CommandBuffer cmdbuf) {
        const std::array pre_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, 1),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eShaderRead,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = copy_layout,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, 1),
            },
        };
        // From here on the image the surface was in is sampled and the other one drawn to
        const std::array post_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = vk::AccessFlagBits::eShaderRead,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, 1),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, 1),
            },
        };
        cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barriers);
        if (num_regions != 0) {
            cmdbuf.copyImage(params.src_image, vk::ImageLayout::eTransferSrcOptimal,
                             params.dst_image, vk::ImageLayout::eTransferDstOptimal, num_regions,
                             regions.data());
        }
        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barriers);
    });
    CITRA_FRAME_DUMP_GPU_TIME(scheduler, "copy of what is outside the rectangle");

    std::swap(handles[current], copy_handle);
    std::swap(image_slot, copy_slot);
    swapped = !swapped;
    return ImageView(ViewType::Sample, Type::Copy);
}

vk::ImageView Surface::CopyImageView() noexcept {
    if (serial.value != 0 && runtime.HasPendingBlits()) [[unlikely]] {
        runtime.CarryOutBlitsFrom(serial.value);
        runtime.CarryOutBlitsInto(serial.value);
    }
    auto& copy_handle = handles[Type::Copy];
    const vk::ImageLayout copy_layout =
        EnsureCopyHandle() ? vk::ImageLayout::eUndefined : vk::ImageLayout::eGeneral;

    // Only where the second image may differ from the first: mostly what one draw wrote
    // since the last time
    const bool partial = !copy_differs_all && levels == 1;
    vk::Offset3D partial_offset{};
    vk::Extent3D partial_extent{};
    if (partial) {
        const u32 x0 = std::min(differs_x0, GetScaledWidth());
        const u32 x1 = std::min(differs_x1, GetScaledWidth());
        const u32 y0 = std::min(differs_y0, GetScaledHeight());
        const u32 y1 = std::min(differs_y1, GetScaledHeight());
        if (x0 >= x1 || y0 >= y1) {
            // Nothing was written since: the copy is as the surface is
            return copy_handle.image_views[ViewType::Sample];
        }
        partial_offset = vk::Offset3D{static_cast<s32>(x0), static_cast<s32>(y0), 0};
        partial_extent = vk::Extent3D{x1 - x0, y1 - y0, 1};
    }
    copy_differs_all = false;
    differs_x0 = 0;
    differs_x1 = 0;
    differs_y0 = 0;
    differs_y1 = 0;
    Common::Hitches::NotePixelsMoved(Common::Hitches::PixelMove::SecondImage,
                                     partial ? u64{partial_extent.width} * partial_extent.height
                                             : u64{GetScaledWidth()} * GetScaledHeight());

    CITRA_FRAME_DUMP("  vk full-surface copy {}x{} levels {} @{:08X} (ends the render pass){}",
                     GetScaledWidth(), GetScaledHeight(), levels, addr,
                     partial
                         ? fmt::format(", of it only {}x{} at {},{}", partial_extent.width,
                                       partial_extent.height, partial_offset.x, partial_offset.y)
                         : std::string{});
    runtime.renderpass_cache.EndRendering();

    const RecordParams params = {
        .aspect = Aspect(),
        .pipeline_flags = PipelineStageFlags(),
        .src_access = AccessFlags(),
        .src_image = Image(),
        .dst_image = copy_handle.image,
    };

    scheduler.Record([params, copy_layout, levels = this->levels, width = GetScaledWidth(),
                      height = GetScaledHeight(), partial, partial_offset,
                      partial_extent](vk::CommandBuffer cmdbuf) {
        std::array pre_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, levels),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eShaderRead,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = copy_layout,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, levels),
            },
        };
        std::array post_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.src_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, levels),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eShaderRead,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = params.dst_image,
                .subresourceRange = MakeSubresourceRange(params.aspect, 0, levels),
            },
        };

        boost::container::small_vector<vk::ImageCopy, 3> image_copies;
        for (u32 level = 0; level < levels; level++) {
            image_copies.push_back(vk::ImageCopy{
                .srcSubresource{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .mipLevel = level,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .srcOffset = {0, 0, 0},
                .dstSubresource{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .mipLevel = level,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
                .dstOffset = {0, 0, 0},
                .extent = {width >> level, height >> level, 1},
            });
        }
        if (partial) {
            image_copies[0].srcOffset = partial_offset;
            image_copies[0].dstOffset = partial_offset;
            image_copies[0].extent = partial_extent;
        }

        cmdbuf.pipelineBarrier(params.pipeline_flags, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barriers);

        cmdbuf.copyImage(params.src_image, vk::ImageLayout::eTransferSrcOptimal, params.dst_image,
                         vk::ImageLayout::eTransferDstOptimal, image_copies);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, params.pipeline_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barriers);
    });
    CITRA_FRAME_DUMP_GPU_TIME(scheduler, "full-surface copy");

    return copy_handle.image_views[ViewType::Sample];
}

vk::ImageView Surface::ImageView(ViewType view_type, Type type,
                                 const Common::Rectangle<u32>* sampled_within) noexcept {
    if (serial.value != 0 && runtime.HasPendingBlits()) [[unlikely]] {
        runtime.CarryOutBlitsInto(serial.value);
    }
    if (!lazy_parts.empty() && view_type != ViewType::Mip0) [[unlikely]] {
        // What is sampled may be any of the surface, unless the draw has said where its texels
        // lie. (Not for the view it is drawn to through: a draw says where it writes,
        // NoteWritten.)
        TakeLazyParts(sampled_within);
    }
    auto& handle = handles[type == Type::Current ? current : type];
    if (auto image_view = handle.image_views[view_type]) {
        return image_view;
    }

    auto aspect = traits.aspect;

    if (view_type == ViewType::Storage) {
        ASSERT_MSG(traits.storage_support,
                   "Creating a storage-view for format({}) which doesn't have storage-support!",
                   vk::to_string(traits.native));
        // The surface's images change here if they are not of the kind that has such a view
        MakeStorageCapable(true);
        is_storage = true;
    }
    if (view_type == ViewType::Depth || view_type == ViewType::Stencil) {
        ASSERT(this->type == SurfaceType::DepthStencil);
        // A stencil view is asked for only where the stencil cannot be copied into a buffer for
        // a shader to read instead (a multisampled image, or one larger than that buffer; see
        // BlitHelper::CopyStencil): the images of the surface change here if theirs cannot have
        // it. Their stencil is then not compressed on GPUs that sample it from depth and
        // stencil as one (the Adreno 610). The depth alone can always be sampled.
        if (view_type == ViewType::Stencil) {
            MakeStencilSampleable();
        }
        aspect = view_type == ViewType::Depth ? vk::ImageAspectFlagBits::eDepth
                                              : vk::ImageAspectFlagBits::eStencil;
    }

    const vk::ImageViewCreateInfo view_info = {
        .image = handle.image,
        .viewType = vk::ImageViewType::e2D,
        .format = view_type == ViewType::Storage ? vk::Format::eR32Uint : traits.native,
        .subresourceRange{
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = (view_type == ViewType::Mip0 || view_type == ViewType::Storage)
                              ? 1u
                              : VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    };
    handle.image_views[view_type] = instance.GetDevice().createImageView(view_info);
    return handle.image_views[view_type];
}

vk::Framebuffer Surface::Framebuffer(Type type) noexcept {
    if (serial.value != 0 && runtime.HasPendingBlits()) [[unlikely]] {
        runtime.CarryOutBlitsInto(serial.value);
    }
    type = (type == Type::Current) ? current : type;
    auto& handle = handles[type];
    if (handle.framebuffer) {
        return handle.framebuffer;
    }

    const bool is_depth =
        this->type == SurfaceType::Depth || this->type == SurfaceType::DepthStencil;
    const auto color_format = is_depth ? PixelFormat::Invalid : pixel_format;
    const auto depth_format = is_depth ? pixel_format : PixelFormat::Invalid;

    boost::container::small_vector<vk::ImageView, 2> image_views;
    if (sample_count > 1) {
        // Main surface + MSAA surface
        image_views.emplace_back(ImageView(ViewType::Mip0, current));
        image_views.emplace_back(ImageView(ViewType::Mip0, Type::MultiSampled));
    } else {
        image_views.emplace_back(ImageView(ViewType::Mip0, type));
    }

    const vk::FramebufferCreateInfo framebuffer_info = {
        .renderPass =
            runtime.renderpass_cache.GetRenderpass(color_format, depth_format, false, sample_count),
        .attachmentCount = static_cast<u32>(image_views.size()),
        .pAttachments = image_views.data(),
        .width = handle.width,
        .height = handle.height,
        .layers = handle.layers,
    };
    handle.framebuffer = instance.GetDevice().createFramebuffer(framebuffer_info);
    return handle.framebuffer;
}

void Surface::BlitScale(const VideoCore::TextureBlit& blit, bool up_scale) {
    runtime.NoteRead(*this, nullptr, "a blit between its scales");
    const bool is_depth_stencil = pixel_format == PixelFormat::D24S8;
    if (is_depth_stencil && !traits.blit_support) {
        LOG_WARNING(Render_Vulkan, "Depth scale unsupported by hardware");
        return;
    }

    const auto src_type = up_scale ? Type::Base : Type::Scaled;
    const auto dst_type = up_scale ? Type::Scaled : Type::Base;
    if (dst_type == current) {
        NoteAllWritten();
    }

    scheduler.Record([src_image = Image(src_type), aspect = Aspect(), filter = vk::Filter::eNearest,
                      dst_image = Image(dst_type), blit](vk::CommandBuffer render_cmdbuf) {
        const std::array source_offsets = {
            vk::Offset3D{static_cast<s32>(blit.src_rect.left),
                         static_cast<s32>(blit.src_rect.bottom), 0},
            vk::Offset3D{static_cast<s32>(blit.src_rect.right), static_cast<s32>(blit.src_rect.top),
                         1},
        };

        const std::array dest_offsets = {
            vk::Offset3D{static_cast<s32>(blit.dst_rect.left),
                         static_cast<s32>(blit.dst_rect.bottom), 0},
            vk::Offset3D{static_cast<s32>(blit.dst_rect.right), static_cast<s32>(blit.dst_rect.top),
                         1},
        };

        const vk::ImageBlit blit_area = {
            .srcSubresource{
                .aspectMask = aspect,
                .mipLevel = blit.src_level,
                .baseArrayLayer = blit.src_layer,
                .layerCount = 1,
            },
            .srcOffsets = source_offsets,
            .dstSubresource{
                .aspectMask = aspect,
                .mipLevel = blit.dst_level,
                .baseArrayLayer = blit.dst_layer,
                .layerCount = 1,
            },
            .dstOffsets = dest_offsets,
        };

        const std::array read_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = MakeSubresourceRange(aspect, blit.src_level),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eShaderRead |
                                 vk::AccessFlagBits::eDepthStencilAttachmentRead |
                                 vk::AccessFlagBits::eColorAttachmentRead |
                                 vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = MakeSubresourceRange(aspect, blit.dst_level),
            },
        };
        const std::array write_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eMemoryRead,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = MakeSubresourceRange(aspect, blit.src_level),
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eMemoryRead,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = MakeSubresourceRange(aspect, blit.dst_level),
            },
        };

        render_cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                                      vk::PipelineStageFlagBits::eTransfer,
                                      vk::DependencyFlagBits::eByRegion, {}, {}, read_barriers);

        render_cmdbuf.blitImage(src_image, vk::ImageLayout::eTransferSrcOptimal, dst_image,
                                vk::ImageLayout::eTransferDstOptimal, blit_area, filter);

        render_cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                      vk::PipelineStageFlagBits::eAllCommands,
                                      vk::DependencyFlagBits::eByRegion, {}, {}, write_barriers);
    });
}

Framebuffer::Framebuffer(TextureRuntime& runtime, const VideoCore::FramebufferParams& params,
                         Surface* color, Surface* depth)
    : VideoCore::FramebufferParams{params}, instance{runtime.GetInstance()},
      scale{color ? color->Scaling() : (depth ? depth->Scaling() : VideoCore::SurfaceScale{})},
      sample_count{color ? color->sample_count : (depth ? depth->sample_count : u8(1u))} {
    auto& renderpass_cache = runtime.GetRenderpassCache();
    if (shadow_rendering && !color) {
        return;
    }

    width = height = std::numeric_limits<u32>::max();

    u32 num_attachments{};
    std::array<vk::ImageView, 4> attachments;

    const auto prepare = [&](u32 index, Surface* surface) {
        const auto extent = surface->RealExtent();
        width = std::min(width, extent.width);
        height = std::min(height, extent.height);
        formats[index] = surface->pixel_format;
        // (As it is: a draw says what it writes and reads of its targets, see
        // RasterizerVulkan::Draw, and making a framebuffer reads nothing)
        images[index] = surface->RawImage();
        aspects[index] = surface->Aspect();
        image_views[index] = surface->FramebufferView();
    };

    if (shadow_rendering) {
        const auto extent = color->RealExtent();
        width = extent.width;
        height = extent.height;
        render_pass = renderpass_cache.GetRenderpass(PixelFormat::Invalid, PixelFormat::Invalid,
                                                     false, sample_count);
        color->MakeStorageCapable(true);
        images[0] = color->Image();
        image_views[0] = color->StorageView();
        aspects[0] = vk::ImageAspectFlagBits::eColor;
    } else {
        if (color) {
            prepare(0, color);
            attachments[num_attachments++] = image_views[0];
        }
        if (depth) {
            prepare(1, depth);
            attachments[num_attachments++] = image_views[1];
        }

        // MSAA attachments
        if (sample_count > 1) {
            if (color) {
                images[2] = color->Image(Type::MultiSampled);
                image_views[2] = color->ImageView(ViewType::Mip0, Type::MultiSampled);
                aspects[2] = color->Aspect();
                attachments[num_attachments++] = image_views[2];
            }
            if (depth) {
                images[3] = depth->Image(Type::MultiSampled);
                image_views[3] = depth->ImageView(ViewType::Mip0, Type::MultiSampled);
                aspects[3] = depth->Aspect();
                attachments[num_attachments++] = image_views[3];
            }
        }
        // (For a colour surface that is read in place, the passes that have it as an input)
        render_pass = renderpass_cache.GetRenderpass(formats[0], formats[1], false, sample_count,
                                                     color_input);
    }

    const vk::FramebufferCreateInfo framebuffer_info = {
        .renderPass = render_pass,
        .attachmentCount = num_attachments,
        .pAttachments = attachments.data(),
        .width = width,
        .height = height,
        .layers = 1,
    };
    framebuffer = instance.GetDevice().createFramebuffer(framebuffer_info);
}

Framebuffer::~Framebuffer() {
    if (framebuffer) {
        instance.GetDevice().destroyFramebuffer(framebuffer);
    }
}

Sampler::Sampler(TextureRuntime& runtime, const VideoCore::SamplerParams& params) {
    using TextureConfig = VideoCore::SamplerParams::TextureConfig;

    const Instance& instance = runtime.GetInstance();
    const vk::PhysicalDeviceProperties properties = instance.GetPhysicalDevice().getProperties();
    const bool use_border_color =
        instance.IsCustomBorderColorSupported() && (params.wrap_s == TextureConfig::ClampToBorder ||
                                                    params.wrap_t == TextureConfig::ClampToBorder);

    const auto color = PicaToVK::ColorRGBA8(params.border_color);
    const vk::SamplerCustomBorderColorCreateInfoEXT border_color_info = {
        .customBorderColor = MakeClearColorValue(color),
        .format = vk::Format::eUndefined,
    };

    const vk::Filter mag_filter = PicaToVK::TextureFilterMode(params.mag_filter);
    const vk::Filter min_filter = PicaToVK::TextureFilterMode(params.min_filter);
    const vk::SamplerMipmapMode mipmap_mode = PicaToVK::TextureMipFilterMode(params.mip_filter);
    const vk::SamplerAddressMode wrap_u = PicaToVK::WrapMode(params.wrap_s);
    const vk::SamplerAddressMode wrap_v = PicaToVK::WrapMode(params.wrap_t);
    const float lod_min = static_cast<float>(params.lod_min);
    const float lod_max = static_cast<float>(params.lod_max);

    // Do not apply anisotropic filtering if nearest filtering is used at all, as drivers
    // are only recommended (not enforced) to follow the mag/min filter in such cases.
    // Adreno drivers are an example of this, as they force linear filtering when using
    // anisotropic filtering.
    const bool use_anisotropy = instance.IsAnisotropicFilteringSupported() &&
                                mag_filter == vk::Filter::eLinear &&
                                min_filter == vk::Filter::eLinear;

    const vk::SamplerCreateInfo sampler_info = {
        .pNext = use_border_color ? &border_color_info : nullptr,
        .magFilter = mag_filter,
        .minFilter = min_filter,
        .mipmapMode = mipmap_mode,
        .addressModeU = wrap_u,
        .addressModeV = wrap_v,
        .mipLodBias = 0,
        .anisotropyEnable = use_anisotropy,
        .maxAnisotropy = use_anisotropy ? properties.limits.maxSamplerAnisotropy : 1.0f,
        .compareEnable = false,
        .compareOp = vk::CompareOp::eAlways,
        .minLod = lod_min,
        .maxLod = lod_max,
        .borderColor =
            use_border_color ? vk::BorderColor::eFloatCustomEXT : vk::BorderColor::eIntOpaqueBlack,
        .unnormalizedCoordinates = false,
    };
    sampler = instance.GetDevice().createSamplerUnique(sampler_info);
}

Sampler::~Sampler() = default;

DebugScope::DebugScope(TextureRuntime& runtime, Common::Vec4f color, std::string_view label)
    : scheduler{runtime.GetScheduler()},
      has_debug_tool{runtime.GetInstance().HasDebuggingToolAttached()} {
    if (!has_debug_tool) {
        return;
    }
    scheduler.Record([color, label = std::string(label)](vk::CommandBuffer cmdbuf) {
        const vk::DebugUtilsLabelEXT debug_label = {
            .pLabelName = label.data(),
            .color = std::array{color[0], color[1], color[2], color[3]},
        };
        cmdbuf.beginDebugUtilsLabelEXT(debug_label);
    });
}

DebugScope::~DebugScope() {
    if (!has_debug_tool) {
        return;
    }
    scheduler.Record([](vk::CommandBuffer cmdbuf) { cmdbuf.endDebugUtilsLabelEXT(); });
}

} // namespace Vulkan
