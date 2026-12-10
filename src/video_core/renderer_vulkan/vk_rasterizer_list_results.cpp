// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

// Captured command-list result images (capture, restore, retirement, and verification) for
// RasterizerVulkan.

#include <algorithm>
#include <cstring>
#include <string_view>
#include <vector>
#include "common/logging/log.h"
#include "common/trace_markers.h"
#include "video_core/frame_state_dump.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"

namespace Vulkan {

bool RasterizerVulkan::KeepsListResults() const {
    return true;
}

void RasterizerVulkan::RetireListImage(std::unique_ptr<Surface>& image) {
    if (!retired_list_images.empty()) {
        const u64 free_tick = runtime.GetResourceFreeTick();
        std::erase_if(retired_list_images,
                      [free_tick](const auto& entry) { return free_tick > entry.second; });
    }
    if (image) {
        if (runtime.HasPendingBlits()) {
            // (what waits to be read from it, TextureRuntime::CopyWhenUsed, is read first)
            runtime.CarryOutBlitsFrom(image->SerialIfAny());
        }
        retired_list_images.emplace_back(std::move(image), runtime.GetResourceTick());
    }
}

u64 RasterizerVulkan::KeptListBytes(u32 slot, const Common::Rectangle<u32>& rect,
                                    bool depth) const {
    u64 held = u64{rect.GetWidth()} * rect.GetHeight() * 4 * (depth ? 2 : 1);
    for (u32 other = 0; other < kept_list_results.size(); other++) {
        for (const auto* image :
             {kept_list_results[other].color.get(), kept_list_results[other].depth.get()}) {
            if (other != slot && image != nullptr) {
                held += u64{image->width} * image->height * 4;
            }
        }
    }
    return held;
}

bool RasterizerVulkan::ListResultFits(u32 slot, const Common::Rectangle<s32>& area, bool depth) {
    auto fb_helper = res_cache.GetFramebufferSurfaces(true, depth);
    fb_helper.SetWrittenAttachments(false, false);
    return KeptListBytes(slot, fb_helper.RectOf(area), depth) <= KEPT_LIST_BUDGET;
}

void RasterizerVulkan::ReleaseListResult(u32 slot) {
    if (slot < kept_list_results.size()) {
        RetireListImage(kept_list_results[slot].color);
        RetireListImage(kept_list_results[slot].depth);
    }
}

u32 RasterizerVulkan::VerifyListResult(u32 slot, const Common::Rectangle<s32>& area) {
    if (slot >= kept_list_results.size() || !kept_list_results[slot].color) {
        return ~0u;
    }
    auto fb_helper = res_cache.GetFramebufferSurfaces(true, false);
    fb_helper.SetWrittenAttachments(false, false);
    const Framebuffer* framebuffer = fb_helper.Framebuffer();
    if (!framebuffer->color_id || framebuffer->Samples() > 1) {
        return ~0u;
    }
    const Common::Rectangle<u32> rect = fb_helper.RectOf(area);
    Surface& kept = *kept_list_results[slot].color;
    Surface& target = res_cache.GetSurface(framebuffer->color_id);
    if (kept.pixel_format != target.pixel_format || kept.width != rect.GetWidth() ||
        kept.height != rect.GetHeight()) {
        return ~0u;
    }
    // What the draws left, as an image of the kept one's size
    if (!verify_image || verify_image->pixel_format != kept.pixel_format ||
        verify_image->width != kept.width || verify_image->height != kept.height) {
        VideoCore::SurfaceParams params;
        params.width = kept.width;
        params.height = kept.height;
        params.stride = params.width;
        params.levels = 1;
        params.pixel_format = kept.pixel_format;
        params.type = kept.type;
        params.UpdateParams();
        RetireListImage(verify_image);
        verify_image = std::make_unique<Surface>(runtime, params);
    }
    const VideoCore::TextureCopy copy = {
        .src_level = framebuffer->color_level,
        .dst_level = 0,
        .src_layer = 0,
        .dst_layer = 0,
        .src_offset = {rect.left, rect.bottom},
        .dst_offset = {0, 0},
        .extent = {rect.GetWidth(), rect.GetHeight()},
    };
    if (!runtime.CopyTextures(target, *verify_image, copy)) {
        return ~0u;
    }
    // Both read back in stripes of rows the download buffer holds, and compared
    const u32 bytes_per_pixel = kept.GetInternalBytesPerPixel();
    const u32 row_bytes = kept.width * bytes_per_pixel;
    const u32 rows_at_once = std::max<u32>(1, (4u << 20) / row_bytes);
    std::vector<u8> kept_bytes;
    u32 differing = 0;
    for (u32 row = 0; row < kept.height; row += rows_at_once) {
        const u32 rows = std::min(rows_at_once, kept.height - row);
        const u32 bytes = rows * row_bytes;
        const Common::Rectangle<u32> stripe{0, row + rows, kept.width, row};
        const auto read = [&](Surface& image, std::vector<u8>& out) {
            const VideoCore::StagingData staging = runtime.FindStaging(bytes, false);
            image.Download({staging.offset, bytes, stripe, 0}, staging, true);
            runtime.InvalidateStaging(staging);
            out.assign(staging.mapped.begin(), staging.mapped.begin() + bytes);
        };
        std::vector<u8> drawn_bytes;
        read(kept, kept_bytes);
        read(*verify_image, drawn_bytes);
        for (u32 at = 0; at < bytes; at += bytes_per_pixel) {
            if (std::memcmp(&kept_bytes[at], &drawn_bytes[at], bytes_per_pixel) != 0) {
                differing++;
            }
        }
    }
    return differing;
}

bool RasterizerVulkan::CaptureListResult(u32 slot, const Common::Rectangle<s32>& area, bool depth) {
    if (slot >= kept_list_results.size()) {
        return false;
    }
    // Why an image could not be kept, told once for each reason
    const auto cannot = [this](u32 why, std::string_view text) {
        if ((capture_failures_told & (1u << why)) == 0) {
            capture_failures_told |= 1u << why;
            LOG_INFO(Render_Vulkan, "A list's result could not be kept: {}", text);
        }
        return false;
    };
    auto fb_helper = res_cache.GetFramebufferSurfaces(true, depth);
    // Nothing is drawn here: the target stays as the draws left it
    fb_helper.SetWrittenAttachments(false, false);
    const Framebuffer* framebuffer = fb_helper.Framebuffer();
    if (!framebuffer->color_id) {
        return cannot(0, "no colour target");
    }
    if (depth && !framebuffer->depth_id) {
        return cannot(1, "no depth target where depth is kept");
    }
    if (framebuffer->Samples() > 1) {
        return cannot(2, "multisampled");
    }
    const Common::Rectangle<u32> rect = fb_helper.RectOf(area);
    if (rect.GetWidth() == 0 || rect.GetHeight() == 0) {
        return cannot(3, "an empty area");
    }
    const u64 held = KeptListBytes(slot, rect, depth);
    if (held > KEPT_LIST_BUDGET) {
        return cannot(4, fmt::format("over the budget ({} MiB with this one)", held >> 20));
    }
    KeptListResult& kept = kept_list_results[slot];
    const auto keep = [&](VideoCore::SurfaceId id, u32 level, std::unique_ptr<Surface>& image) {
        Surface& surface = res_cache.GetSurface(id);
        if (!image || image->pixel_format != surface.pixel_format ||
            image->width != rect.GetWidth() || image->height != rect.GetHeight()) {
            // An image of the area's size in the host's pixels, of no guest memory
            VideoCore::SurfaceParams params;
            params.width = rect.GetWidth();
            params.height = rect.GetHeight();
            params.stride = params.width;
            params.levels = 1;
            params.pixel_format = surface.pixel_format;
            params.type = surface.type;
            params.UpdateParams();
            RetireListImage(image);
            image = std::make_unique<Surface>(runtime, params);
        }
        const VideoCore::TextureCopy copy = {
            .src_level = level,
            .dst_level = 0,
            .src_layer = 0,
            .dst_layer = 0,
            .src_offset = {rect.left, rect.bottom},
            .dst_offset = {0, 0},
            .extent = {rect.GetWidth(), rect.GetHeight()},
        };
        return runtime.CopyTextures(surface, *image, copy);
    };
    if (depth) {
        // The depth is copied below, after the copy of the colour has ended the pass that drew
        // it: said now, while that pass is open, so that it stores what is copied
        // (RenderManager::DepthUse)
        Surface& depth_surface = res_cache.GetSurface(framebuffer->depth_id);
        // What a pass that has ended did not store of it is not there to keep: the list is
        // drawn again this time, and its depth is stored from here on (the read is noted)
        const vk::Rect2D kept_area = {
            .offset{.x = static_cast<s32>(rect.left), .y = static_cast<s32>(rect.bottom)},
            .extent{.width = rect.GetWidth(), .height = rect.GetHeight()},
        };
        if (renderpass_cache.DepthLeftUnstored(
                depth_surface.RawImage(), framebuffer->depth_level == 0 ? &kept_area : nullptr)) {
            renderpass_cache.AlwaysStoreDepth(depth_surface.RawImage());
            ReleaseListResult(slot);
            return cannot(7, "its depth was not stored by the pass that drew it");
        }
        runtime.NoteRead(depth_surface, framebuffer->depth_level == 0 ? &rect : nullptr,
                         "a list's result that is kept");
    }
    if (!keep(framebuffer->color_id, framebuffer->color_level, kept.color)) {
        ReleaseListResult(slot);
        return cannot(5, "the colour could not be copied");
    }
    if (depth) {
        if (!keep(framebuffer->depth_id, framebuffer->depth_level, kept.depth)) {
            ReleaseListResult(slot);
            return cannot(6, "the depth could not be copied");
        }
    } else {
        RetireListImage(kept.depth);
    }
    CITRA_FRAME_DUMP("  vk list result kept: {}x{} at {},{}", rect.GetWidth(), rect.GetHeight(),
                     rect.left, rect.bottom);
    return true;
}

bool RasterizerVulkan::RestoreListResult(u32 slot, const Common::Rectangle<s32>& area, bool depth) {
    if (slot >= kept_list_results.size()) {
        return false;
    }
    KeptListResult& kept = kept_list_results[slot];
    if (!kept.color || (depth && !kept.depth)) {
        return false;
    }
    auto fb_helper = res_cache.GetFramebufferSurfaces(true, depth);
    fb_helper.SetWrittenAttachments(false, false);
    const Framebuffer* framebuffer = fb_helper.Framebuffer();
    if (!framebuffer->color_id || (depth && !framebuffer->depth_id) || framebuffer->Samples() > 1) {
        return false;
    }
    const Common::Rectangle<u32> rect = fb_helper.RectOf(area);
    const auto fits = [&](const std::unique_ptr<Surface>& image, VideoCore::SurfaceId id) {
        const Surface& surface = res_cache.GetSurface(id);
        return image->pixel_format == surface.pixel_format && image->width == rect.GetWidth() &&
               image->height == rect.GetHeight();
    };
    if (!fits(kept.color, framebuffer->color_id) ||
        (depth && !fits(kept.depth, framebuffer->depth_id))) {
        return false;
    }
    const auto put_back = [&](VideoCore::SurfaceId id, u32 level, Surface& image) {
        const VideoCore::TextureCopy copy = {
            .src_level = 0,
            .dst_level = level,
            .src_layer = 0,
            .dst_layer = 0,
            .src_offset = {0, 0},
            .dst_offset = {rect.left, rect.bottom},
            .extent = {rect.GetWidth(), rect.GetHeight()},
        };
        return runtime.CopyTextures(image, res_cache.GetSurface(id), copy);
    };
    if (framebuffer->color_level == 0) {
        // All of the colour there is replaced: a target whose picture waits to be copied out
        // leaves its image to that copy (Surface::HandOver). Only the surfaces' numbers are
        // used of the framebuffer from here on.
        runtime.NoteAreaOverwritten(res_cache.GetSurface(framebuffer->color_id), rect);
    }
    if (!put_back(framebuffer->color_id, framebuffer->color_level, *kept.color)) {
        return false;
    }
    if (depth) {
        // The depth and stencil wait until something reads them: where the next list begins
        // by clearing them, nothing does (TextureRuntime::CopyWhenUsed)
        if (framebuffer->depth_level == 0) {
            runtime.CopyWhenUsed(*kept.depth, res_cache.GetSurface(framebuffer->depth_id),
                                 VideoCore::TextureCopy{
                                     .src_level = 0,
                                     .dst_level = 0,
                                     .src_layer = 0,
                                     .dst_layer = 0,
                                     .src_offset = {0, 0},
                                     .dst_offset = {rect.left, rect.bottom},
                                     .extent = {rect.GetWidth(), rect.GetHeight()},
                                 });
        } else if (!put_back(framebuffer->depth_id, framebuffer->depth_level, *kept.depth)) {
            return false;
        }
    }
    // The area counts as drawn to, as it would after the draws
    fb_helper.SetDrawRect(rect);
    fb_helper.SetWrittenAttachments(true, depth);
    CITRA_FRAME_DUMP("  vk list result put back: {}x{} at {},{}", rect.GetWidth(), rect.GetHeight(),
                     rect.left, rect.bottom);
    return true;
}

} // namespace Vulkan
