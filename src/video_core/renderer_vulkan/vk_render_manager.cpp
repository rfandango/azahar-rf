// Copyright 2024-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <limits>
#include <string>
#include <boost/container/static_vector.hpp>
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/trace_markers.h"
#include "video_core/frame_state_dump.h"
#include "video_core/rasterizer_cache/pixel_format.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_render_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_runtime.h"

namespace Vulkan {

constexpr u32 MinDrawsToFlush = 20;

using VideoCore::PixelFormat;
using VideoCore::SurfaceType;

namespace {

/// Whether passes and clears are written to the log (Common::TraceMarkers::PassLog)
bool PassLogOn() {
    return (Common::TraceMarkers::Experiments6() & Common::TraceMarkers::PassLog) != 0;
}

/// An image's handle as a number, for policy keys and the log
u64 ImageNumber(vk::Image image) {
    return reinterpret_cast<u64>(static_cast<VkImage>(image));
}

constexpr PassRect ToPassRect(const vk::Rect2D& rect) noexcept {
    return PassRect{rect.offset.x, rect.offset.y, rect.extent.width, rect.extent.height};
}

bool Contains(const vk::Rect2D& outer, const vk::Rect2D& inner) {
    return RectContains(ToPassRect(outer), ToPassRect(inner));
}

/// Whether an image is in both lists
template <typename First, typename Second>
bool Shares(const First& first, const Second& second) {
    for (const vk::Image image : first) {
        if (image && std::ranges::find(second, image) != second.end()) {
            return true;
        }
    }
    return false;
}

bool Intersects(const vk::Rect2D& a, const vk::Rect2D& b) {
    return RectIntersects(ToPassRect(a), ToPassRect(b));
}

} // Anonymous namespace

RenderManager::RenderManager(const Instance& instance, Scheduler& scheduler)
    : instance{instance}, scheduler{scheduler}, pass_meter{instance} {}

RenderManager::~RenderManager() = default;

void RenderManager::BeginRendering(const Framebuffer* framebuffer, Common::Rectangle<u32> draw_rect,
                                   bool overwrites_color, bool overwrites_depth) {
    // What the draw samples, if it said. A pass that was put aside is ended before a draw that
    // samples what it draws to (see SuspendedPass).
    const bool reads_known = std::exchange(next_reads_known, false);
    if (!reads_known) {
        next_reads.clear();
    }
    // (See NoteDrawTestsDepth)
    const bool tests_depth = std::exchange(next_tests_depth, false);
    // (The target, by its surfaces; never 0)
    const u64 target_key = (u64{framebuffer->color_id.index} << 32) |
                           u64{framebuffer->depth_id.index} | (u64{1} << 63);
    if (suspended.active && (!reads_known || Shares(next_reads, suspended.images))) {
        if (Shares(framebuffer->Images(), suspended.images)) {
            // (The pass that takes this draw may load what that one leaves: its depth as well)
            suspended.depth_read = true;
        }
        ReleaseSuspended(reads_known ? "a draw samples what it draws to"
                                     : "a draw does not say what it samples");
    }
    vk::Rect2D render_area = {
        .offset{
            .x = static_cast<s32>(draw_rect.left),
            .y = static_cast<s32>(draw_rect.bottom),
        },
        .extent{
            .width = draw_rect.GetWidth(),
            .height = draw_rect.GetHeight(),
        },
    };
    // Games draw into one part of a target and then into another: a quad that clears a few
    // pixels more than the scene after it covers, for one. Each draw is confined by its
    // scissor, so the pass that is open goes on as long as its area holds the draw. Ending it
    // has the GPU store everything and load it again. When it does have to be ended for a
    // wider area, the new one takes the old area along, for the draws that go back to it.
    const vk::Rect2D drawn_to = render_area;
    if (pass.render_pass && pass.framebuffer == framebuffer->Handle()) {
        const vk::Rect2D& open = pass.render_area;
        const s32 left = std::min(open.offset.x, render_area.offset.x);
        const s32 bottom = std::min(open.offset.y, render_area.offset.y);
        const s32 right =
            std::max(open.offset.x + static_cast<s32>(open.extent.width),
                     render_area.offset.x + static_cast<s32>(render_area.extent.width));
        const s32 top =
            std::max(open.offset.y + static_cast<s32>(open.extent.height),
                     render_area.offset.y + static_cast<s32>(render_area.extent.height));
        render_area = vk::Rect2D{
            .offset{.x = left, .y = bottom},
            .extent{.width = static_cast<u32>(right - left),
                    .height = static_cast<u32>(top - bottom)},
        };
        if (render_area == open) {
            // Whatever it loaded when it began, the pass that is open is the one to go on with
            if (!deferred_clears.empty() && PassLogOn()) [[unlikely]] {
                LOG_INFO(Render_Vulkan,
                         "PassLog: a draw goes on in the open pass fb={:X} with {} clears waiting",
                         reinterpret_cast<uintptr_t>(static_cast<VkFramebuffer>(pass.framebuffer)),
                         deferred_clears.size());
            }
            num_draws++;
            pass_draws++;
            NotePassReads(reads_known);
            if (tests_depth) {
                DepthTested(drawn_to);
            }
            return;
        }
        // (It ends to begin anew: what it leaves is loaded again)
        pass_goes_on = true;
    }

    // Clears that were held back for this pass. It can do them as it begins if they are all
    // for attachments of its framebuffer and have one area, which holds the draw: the pass
    // takes that area and starts those attachments from the clear value.
    const std::array<vk::Image, 4> attached = framebuffer->Images();
    std::array<bool, 2> cleared{};
    std::array<vk::ClearValue, 2> clear_values{};
    if (!deferred_clears.empty()) {
        const vk::Rect2D area = deferred_clears.front().area;
        const vk::Extent2D extent = framebuffer->Extent();
        const auto right = [](const vk::Rect2D& rect) {
            return rect.offset.x + static_cast<s32>(rect.extent.width);
        };
        const auto top = [](const vk::Rect2D& rect) {
            return rect.offset.y + static_cast<s32>(rect.extent.height);
        };
        bool usable = framebuffer->Samples() == 1 && framebuffer->color_level == 0 &&
                      !framebuffer->shadow_rendering && area.offset.x <= render_area.offset.x &&
                      area.offset.y <= render_area.offset.y && right(area) >= right(render_area) &&
                      top(area) >= top(render_area) &&
                      right(area) <= static_cast<s32>(extent.width) &&
                      top(area) <= static_cast<s32>(extent.height);
        for (const DeferredClear& clear : deferred_clears) {
            usable = usable && clear.area == area &&
                     (clear.image == attached[0] || clear.image == attached[1]);
        }
        if (usable) {
            // On a GPU whose tiled passes can lose the clear they begin with, the clear is
            // also carried out here, as a command of its own before the pass (where clears
            // that the pass cannot take are carried out): what the pass then fails to write
            // holds the cleared colour and depth already, and its tiles still begin from the
            // clear value and are not loaded. See Instance::LosesTileClears.
            const bool also_first = instance.LosesTileClears();
            for (const DeferredClear& clear : deferred_clears) {
                const u32 index = clear.image == attached[0] ? 0 : 1;
                cleared[index] = true;
                clear_values[index] = clear.value;
                if (also_first) {
                    clear.carry_out();
                }
            }
            deferred_clears.clear();
            render_area = area;
        } else {
            if (PassLogOn()) [[unlikely]] {
                for (const DeferredClear& clear : deferred_clears) {
                    LOG_INFO(Render_Vulkan,
                             "PassLog: a clear of image {:X} ({}x{} at {},{}) is not the pass's: fb={:X} "
                             "images {:X} {:X}, area {}x{} at {},{}",
                             ImageNumber(clear.image), clear.area.extent.width,
                             clear.area.extent.height, clear.area.offset.x, clear.area.offset.y,
                             reinterpret_cast<uintptr_t>(
                                 static_cast<VkFramebuffer>(framebuffer->Handle())),
                             ImageNumber(attached[0]), ImageNumber(attached[1]),
                             render_area.extent.width, render_area.extent.height,
                             render_area.offset.x, render_area.offset.y);
                }
            }
            CarryOutClears();
        }
    }

    if (suspended.active) {
        if (suspended.pass.framebuffer == framebuffer->Handle() && !cleared[0] && !cleared[1] &&
            Contains(suspended.pass.render_area, drawn_to)) {
            // The game is back at the pass that was put aside: the one that is open ends, and
            // that one goes on
            EndPass();
            if (suspended.active) {
                ResumePass();
                suspend_policy.NotePassWentOn(pass_key, true, passes_begun);
                num_draws++;
                pass_draws++;
                NotePassReads(reads_known);
                if (tests_depth) {
                    DepthTested(drawn_to);
                }
                return;
            }
        } else if (Shares(attached, suspended.images) || Shares(attached, suspended.reads)) {
            // (What it leaves is drawn over, or loaded: its depth as well)
            EndPass();
            if (suspended.active) {
                suspended.depth_read = true;
                ReleaseSuspended("a pass begins on what it draws to or sampled");
            }
        }
    }

    // (Ended here already: what it leaves is reckoned with below.) Or put aside, for a draw
    // into a target that has nothing to do with it: see SuspendedPass.
    const bool leaves =
        pass.render_pass && pass.framebuffer != framebuffer->Handle() && pass_key != 0;
    if (leaves) {
        suspend_policy.NotePassLeft(pass_key, passes_begun);
    }
    if (pass.render_pass && pass_depth && attached[1] == pass_depth && !cleared[1] &&
        !(overwrites_depth && render_area == drawn_to)) {
        // (The pass that begins here loads the depth this one leaves)
        pass_goes_on = true;
    }
    if (pass.render_pass && pass_depth && leaves && (!reads_known || Shares(next_reads, images))) {
        // The draw that ends the pass samples what it drew (or does not say what it samples):
        // a copy of the picture taken while the game is still at work on it, for what is seen
        // through it (water, hot air). What it draws after that may be tested against the
        // depth this pass leaves, whatever the frames before did: Monster Hunter 4 Ultimate
        // takes the copy every frame and draws something through it now and then. Stored.
        pass_goes_on = true;
        pass_ends_because = "a draw into another target that samples what it drew";
    }
    // Also a pass whose depth may be left unstored: whether it is, is then still open when
    // the game comes back to it or begins a pass on what it draws to
    const bool for_depth = pass_held && pass_without_depth_store && !pass_goes_on;
    if (leaves && pass_suspendable && pass_reads_known && reads_known && !suspended.active &&
        !Shares(next_reads, images) && !Shares(attached, images) && !Shares(attached, pass_reads) &&
        (suspend_policy.ComesBackTo(pass_key, passes_begun) || for_depth)) {
        const bool comes_back = suspend_policy.ComesBackTo(pass_key, passes_begun);
        SuspendPass();
        suspended.for_depth = !comes_back;
    } else {
        EndPass();
    }

    // Otherwise a pass first loads what its area holds, from memory into the GPU's tile
    // buffer: a copy of every pixel, which is for nothing if the first draw overwrites them
    // all. That is how games clear a buffer and how they run a full-screen effect.
    vk::RenderPass render_pass = framebuffer->RenderPass();
    const u32 experiments2 = Common::TraceMarkers::Experiments2();
    const bool never_load = (experiments2 & Common::TraceMarkers::NoAttachmentLoads) != 0;
    const bool never_store_depth = (experiments2 & Common::TraceMarkers::NoDepthStores) != 0;
    const VideoCore::PixelFormat color = framebuffer->Format(SurfaceType::Color);
    const VideoCore::PixelFormat depth = framebuffer->Format(SurfaceType::Depth);
    // (The framebuffer is for passes whose colour attachment is an input as well)
    const bool color_input = framebuffer->color_input;
    next_target.color = static_cast<u32>(color);
    next_target.depth = static_cast<u32>(depth);
    next_target.loads = 7;
    if (framebuffer->Samples() == 1) {
        const bool at_start = render_area == drawn_to;
        const auto load_op = [&](u32 index, VideoCore::PixelFormat format, bool overwritten) {
            if (format == PixelFormat::Invalid) {
                return vk::AttachmentLoadOp::eLoad;
            }
            if (cleared[index]) {
                return vk::AttachmentLoadOp::eClear;
            }
            return (overwritten && at_start) || never_load ? vk::AttachmentLoadOp::eDontCare
                                                           : vk::AttachmentLoadOp::eLoad;
        };
        const vk::AttachmentLoadOp color_load = load_op(0, color, overwrites_color);
        const vk::AttachmentLoadOp depth_load = load_op(1, depth, overwrites_depth);
        if (color != PixelFormat::Invalid && color_load == vk::AttachmentLoadOp::eLoad) {
            // (A pass on this target that was left a moment ago would have gone on here)
            suspend_policy.NotePassBeginsLoading(target_key, passes_begun);
        }
        const bool store_depth = !never_store_depth || depth == PixelFormat::Invalid;
        next_target.loads = (color_load == vk::AttachmentLoadOp::eLoad ? 1u : 0u) |
                            (depth_load == vk::AttachmentLoadOp::eLoad ? 2u : 0u) |
                            (store_depth ? 4u : 0u);
        if (color_load != vk::AttachmentLoadOp::eLoad ||
            depth_load != vk::AttachmentLoadOp::eLoad || !store_depth) {
            const auto is = [&](vk::AttachmentLoadOp op, const char* colour_text,
                                const char* depth_text) {
                return std::string{color_load == op ? colour_text : ""} +
                       (depth_load == op ? depth_text : "");
            };
            CITRA_FRAME_DUMP("  vk renderpass does not load:{} | clears:{}",
                             is(vk::AttachmentLoadOp::eDontCare, " colour", " depth"),
                             is(vk::AttachmentLoadOp::eClear, " colour", " depth"));
            render_pass = GetRenderpassBeginningWith(color, depth, color_load, depth_load,
                                                     store_depth, color_input);
        }
        if (depth != PixelFormat::Invalid && store_depth && attached[1]) {
            // Whether this pass's depth is likely to be read: see DepthStorePolicy
            next_depth = attached[1];
            const auto depth_res = depth_store_policy.BeginPass(
                ImageNumber(attached[1]), ToPassRect(render_area),
                depth_load == vk::AttachmentLoadOp::eLoad, passes_begun);
            next_depth_index = depth_res.pass_index;
            next_loads_dropped = next_loads_dropped || depth_res.loaded_dropped;
            if (depth_res.may_omit_store) {
                next_without_depth_store = GetRenderpassBeginningWith(
                    color, depth, color_load, depth_load, false, color_input);
            }
        }
    }
    RenderPass new_pass = {
        .framebuffer = framebuffer->Handle(),
        .render_pass = render_pass,
        .render_area = render_area,
        .clears = {},
        .do_clear = cleared[0] || cleared[1],
    };
    // Clear values go by attachment, and colour is the first one if there is colour
    u32 attachment = 0;
    if (color != PixelFormat::Invalid) {
        new_pass.clears[attachment++] = clear_values[0];
    }
    if (depth != PixelFormat::Invalid) {
        new_pass.clears[attachment++] = clear_values[1];
    }
    // What a pass makes visible as it ends is what it drew to.
    next_images = attached;
    next_aspects = framebuffer->Aspects();
    next_shadow_rendering = framebuffer->shadow_rendering;
    next_suspendable = framebuffer->Samples() == 1 && !framebuffer->shadow_rendering;
    next_key = target_key;
    begin_reads_known = reads_known;
    // (The pass that was open is ended or put aside, and no clear waits)
    const u32 marks = Common::TraceMarkers::Experiments6() &
                      (Common::TraceMarkers::MarkColourBeforePassClear |
                       Common::TraceMarkers::MarkDepthBeforePassClear);
    if (marks != 0 && new_pass.do_clear && !scheduler.IsHolding()) [[unlikely]] {
        // (A checking aid, see MarkColourBeforePassClear: what the pass's own clears leave
        // unseen where they are carried out)
        const bool colour = cleared[0] && attached[0] &&
                            (marks & Common::TraceMarkers::MarkColourBeforePassClear) != 0;
        const bool depth_too = cleared[1] && attached[1] &&
                               (marks & Common::TraceMarkers::MarkDepthBeforePassClear) != 0;
        scheduler.Record([colour, depth_too, color_image = attached[0], depth_image = attached[1],
                          depth_aspect = next_aspects[1]](vk::CommandBuffer cmdbuf) {
            if (colour) {
                const vk::ImageSubresourceRange range{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
                cmdbuf.clearColorImage(
                    color_image, vk::ImageLayout::eGeneral,
                    vk::ClearColorValue{std::array<float, 4>{1.0f, 0.0f, 1.0f, 1.0f}}, range);
            }
            if (depth_too) {
                const vk::ImageSubresourceRange range{depth_aspect, 0, 1, 0, 1};
                cmdbuf.clearDepthStencilImage(depth_image, vk::ImageLayout::eGeneral,
                                              vk::ClearDepthStencilValue{0.0f, 0}, range);
            }
        });
    }
    BeginPass(new_pass);
    // (The depth buffer its draws name, see NoteDrawGetsReady)
    pass_depth_addr = attached[1] ? coming_depth_addr : 0;
    if (tests_depth) {
        DepthTested(drawn_to);
    }
    next_suspendable = false;
    begin_reads_known = false;
    next_images = {};
    next_aspects = {};
    next_shadow_rendering = false;
    next_depth = nullptr;
    next_depth_index = -1;
    next_without_depth_store = nullptr;
}

void RenderManager::BeginRendering(const RenderPass& new_pass) {
    if (pass == new_pass) [[likely]] {
        num_draws++;
        pass_draws++;
        return;
    }

    EndRendering();
    BeginPass(new_pass);
}

void RenderManager::BeginPass(const RenderPass& new_pass) {
    CITRA_FRAME_DUMP_GPU_TIME(scheduler, "what came before this render pass");
    CITRA_FRAME_DUMP("vk renderpass begin fb={:X} area {},{} {}x{} clear={}",
                     reinterpret_cast<uintptr_t>(static_cast<VkFramebuffer>(new_pass.framebuffer)),
                     new_pass.render_area.offset.x, new_pass.render_area.offset.y,
                     new_pass.render_area.extent.width, new_pass.render_area.extent.height,
                     new_pass.do_clear);
    passes_begun++;
    if (PassLogOn()) [[unlikely]] {
        LOG_INFO(Render_Vulkan,
                 "PassLog: pass begins fb={:X} images {:X} {:X} area {}x{} at {},{} clears={} "
                 "loads={}",
                 reinterpret_cast<uintptr_t>(static_cast<VkFramebuffer>(new_pass.framebuffer)),
                 ImageNumber(next_images[0]), ImageNumber(next_images[1]),
                 new_pass.render_area.extent.width, new_pass.render_area.extent.height,
                 new_pass.render_area.offset.x, new_pass.render_area.offset.y,
                 new_pass.do_clear ? 1 : 0, next_target.loads);
    }
    if (suspended.active && suspended.for_depth &&
        (next_without_depth_store ||
         (next_suspendable && suspend_policy.ComesBackTo(next_key, passes_begun)))) {
        // A pass that was put aside only to leave open whether its depth is stored gives way
        // to one that is to be held itself
        ReleaseSuspended("a pass begins that is to be held itself");
    }
    // The commands of a pass of draws are held back: how it begins is recorded as it ends
    // (EndPass), when more is known of what follows it, for a pass whose depth may be left
    // unstored; and it can be put aside for passes on other targets (SuspendedPass). Not
    // while another pass is put aside: that one's commands are what is held then.
    const bool can_hold = !scheduler.IsHolding() && !scheduler.HasHeld();
    pass_suspendable = next_suspendable && can_hold;
    pass_held = (next_without_depth_store || pass_suspendable) && can_hold;
    if (pass_held) {
        CITRA_FRAME_DUMP("  vk the pass is held back until it ends{}",
                         next_without_depth_store ? ": its depth may be left unstored" : "");
        scheduler.BeginHolding();
    } else {
        RecordPassBegin(new_pass);
    }
    pass_reads.clear();
    pass_reads_known = false;
    pass_key = std::exchange(next_key, 0);
    if (pass_suspendable) {
        pass_reads_known = true;
        NotePassReads(begin_reads_known);
    }
    pass_depth = next_depth;
    pass_depth_index = next_depth_index;
    pass_without_depth_store = next_without_depth_store;
    pass_depth_read = false;
    pass_loaded_dropped = std::exchange(next_loads_dropped, false);
    pass_goes_on = false;
    next_depth = nullptr;
    next_depth_index = -1;
    next_without_depth_store = nullptr;

    pass = new_pass;
    // (None for a pass begun by its render pass alone: the blits see to their own)
    images = next_images;
    aspects = next_aspects;
    shadow_rendering = next_shadow_rendering;
    pass_draws = 1;
    pass_target = next_target;
    next_target = {};
    pass_target.framebuffer =
        reinterpret_cast<uintptr_t>(static_cast<VkFramebuffer>(new_pass.framebuffer));
    pass_target.width = new_pass.render_area.extent.width;
    pass_target.height = new_pass.render_area.extent.height;
}

void RenderManager::RecordPassBegin(const RenderPass& info) {
    scheduler.Record([this, info](vk::CommandBuffer cmdbuf) {
        pass_meter.Begin(cmdbuf);
        const vk::RenderPassBeginInfo renderpass_begin_info = {
            .renderPass = info.render_pass,
            .framebuffer = info.framebuffer,
            .renderArea = info.render_area,
            .clearValueCount = info.do_clear ? 2u : 0u,
            .pClearValues = info.clears.data(),
        };
        cmdbuf.beginRenderPass(renderpass_begin_info, vk::SubpassContents::eInline);
    });
}

void RenderManager::RecordColorInputBarrier() {
    if (!pass.render_pass || !images[0]) {
        return;
    }
    scheduler.Record([image = images[0]](vk::CommandBuffer cmdbuf) {
        // (As the dependency of the subpass on itself has it, see CreateRenderPass)
        const vk::ImageMemoryBarrier barrier = {
            .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
            .dstAccessMask = vk::AccessFlagBits::eInputAttachmentRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        };
        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput,
                               vk::PipelineStageFlagBits::eFragmentShader,
                               vk::DependencyFlagBits::eByRegion, 0, nullptr, 0, nullptr, 1,
                               &barrier);
    });
}

void RenderManager::EndRendering() {
    // While a draw is getting ready, this is for something the draw needs before it can begin
    // (a texture brought up, a copy made): the draw comes next, and the pass it begins or goes
    // on with loads the depth its target has. What is ended here with that depth buffer
    // stores it: the pass that is open, and the one that was put aside, which may be the very
    // pass the draw comes back to (it would have gone on in it, had nothing come between).
    ends_for_coming_draw = coming_depth_addr != 0 && !coming_overwrites_depth;
    if (pass.render_pass) {
        pass_ends_because = ends_for_coming_draw ? "something a draw needed before it began"
                                                 : "something that is not a draw";
    }
    // (The pass that is open, then the one that was put aside for it, then this)
    ReleaseSuspended(ends_for_coming_draw ? "something a draw needed before it began is recorded"
                                          : "something else is recorded");
    EndPass();
    ends_for_coming_draw = false;
    CarryOutClears();
    suspend_policy.NoteOtherWork();
}

void RenderManager::NoteDrawReads(std::span<const vk::Image> images) {
    next_reads.clear();
    next_reads_known = images.size() <= next_reads.capacity();
    if (next_reads_known) {
        next_reads.assign(images.begin(), images.end());
    }
}

void RenderManager::NotePassReads(bool known) {
    if (!pass_reads_known) {
        return;
    }
    pass_reads_known = known;
    for (const vk::Image image : next_reads) {
        if (!pass_reads_known) {
            break;
        }
        if (!image || std::ranges::find(pass_reads, image) != pass_reads.end()) {
            continue;
        }
        if (pass_reads.size() == pass_reads.capacity()) {
            pass_reads_known = false;
        } else {
            pass_reads.push_back(image);
        }
    }
}

void RenderManager::SuspendPass() {
    if (before_pass_ends) {
        // (Draws of this pass that were held back are recorded now, into it)
        before_pass_ends();
    }
    CITRA_FRAME_DUMP("vk renderpass put aside: what follows has nothing to do with it");
    scheduler.PauseHolding();
    suspended = SuspendedPass{
        .active = true,
        .pass = pass,
        .images = images,
        .aspects = aspects,
        .shadow_rendering = shadow_rendering,
        .target = pass_target,
        .draws = pass_draws,
        .depth = pass_depth,
        .depth_index = pass_depth_index,
        .without_depth_store = pass_without_depth_store,
        .depth_read = pass_depth_read,
        .depth_addr = pass_depth_addr,
        .loaded_dropped = pass_loaded_dropped,
        .reads = pass_reads,
        .key = pass_key,
    };
    pass_key = 0;
    pass_depth_addr = 0;
    pass_loaded_dropped = false;
    pass.render_pass = VK_NULL_HANDLE;
    images = {};
    aspects = {};
    shadow_rendering = false;
    pass_held = false;
    pass_suspendable = false;
    pass_depth = nullptr;
    pass_depth_index = -1;
    pass_without_depth_store = nullptr;
    pass_depth_read = false;
    pass_goes_on = false;
    pass_reads.clear();
    pass_reads_known = false;
}

void RenderManager::ResumePass() {
    ASSERT(suspended.active && !pass.render_pass);
    CITRA_FRAME_DUMP("vk renderpass that was put aside goes on");
    scheduler.ResumeHolding();
    pass = suspended.pass;
    images = suspended.images;
    aspects = suspended.aspects;
    shadow_rendering = suspended.shadow_rendering;
    pass_target = suspended.target;
    pass_draws = suspended.draws;
    pass_depth = suspended.depth;
    pass_depth_index = suspended.depth_index;
    pass_without_depth_store = suspended.without_depth_store;
    pass_depth_read = suspended.depth_read;
    pass_depth_addr = suspended.depth_addr;
    pass_loaded_dropped = suspended.loaded_dropped;
    pass_goes_on = false;
    pass_held = true;
    pass_suspendable = true;
    pass_reads = suspended.reads;
    pass_reads_known = true;
    pass_key = suspended.key;
    suspended.active = false;
}

void RenderManager::ReleaseSuspended(const char* why) {
    if (!suspended.active) {
        return;
    }
    EndPass();
    if (!suspended.active) {
        // (Ended with the other one, by a submission)
        return;
    }
    ResumePass();
    suspend_policy.NotePassWentOn(pass_key, false, passes_begun);
    CITRA_FRAME_DUMP("vk renderpass that was put aside is ended: {}", why);
    pass_ends_because = why;
    EndPass();
}

void RenderManager::DepthTested(const vk::Rect2D& where) {
    if (!pass.render_pass || !pass_depth || !pass_loaded_dropped) {
        return;
    }
    pass_loaded_dropped = depth_store_policy.NoteDepthTested(
        ImageNumber(pass_depth), ToPassRect(pass.render_area), ToPassRect(where), passes_begun);
}

void RenderManager::NoteDepthRead(vk::Image image, const vk::Rect2D* within, const char* by) {
    const auto reads = [within](const vk::Rect2D& area) {
        return !within || Intersects(area, *within);
    };
    if (pass.render_pass && pass_depth == image && reads(pass.render_area)) {
        pass_depth_read = true;
    }
    if (suspended.active && suspended.depth == image && reads(suspended.pass.render_area)) {
        suspended.depth_read = true;
    }
    const PassRect rect = within ? ToPassRect(*within) : PassRect{};
    depth_store_policy.NoteExternalRead(ImageNumber(image), within ? &rect : nullptr, by,
                                        passes_begun);
}

void RenderManager::SetClearDeferral(bool on) {
    defer_clears = on;
    if (!on) {
        draw_goes_on = false;
        coming_depth_addr = 0;
        coming_overwrites_depth = false;
    }
    if (!defer_clears) {
        CarryOutClears();
    }
}

void RenderManager::DeferClear(DeferredClear&& clear) {
    const auto has = [&clear](const auto& list) {
        return std::ranges::find(list, clear.image) != list.end();
    };
    if (suspended.active && (has(suspended.images) || has(suspended.reads))) {
        ReleaseSuspended("a clear of what it draws to or sampled");
    }
    // (The pass that is open is put aside for a clear of something else, as it is for a draw
    // into something else: the clear is either what a pass on its image begins with or
    // recorded ahead of this one)
    const bool leaves = pass.render_pass && !has(images) && pass_key != 0;
    if (leaves) {
        suspend_policy.NotePassLeft(pass_key, passes_begun);
    }
    // (Or because its depth may be left unstored, see BeginRendering)
    const bool for_depth = pass_held && pass_without_depth_store;
    if (leaves && pass_suspendable && pass_reads_known && !suspended.active && !has(pass_reads) &&
        (suspend_policy.ComesBackTo(pass_key, passes_begun) || for_depth)) {
        const bool comes_back = suspend_policy.ComesBackTo(pass_key, passes_begun);
        SuspendPass();
        suspended.for_depth = !comes_back;
    } else {
        if (pass.render_pass) {
            pass_ends_because = "a clear";
        }
        EndPass();
    }
    if (PassLogOn()) [[unlikely]] {
        LOG_INFO(Render_Vulkan, "PassLog: a clear of image {:X} ({}x{} at {},{}) waits for a pass",
                 ImageNumber(clear.image), clear.area.extent.width, clear.area.extent.height,
                 clear.area.offset.x, clear.area.offset.y);
    }
    // One clear an image, and no more than the two attachments a pass has
    const bool again = std::ranges::any_of(
        deferred_clears, [&clear](const DeferredClear& held) { return held.image == clear.image; });
    if (again || deferred_clears.size() == deferred_clears.capacity()) {
        CarryOutClears();
    }
    deferred_clears.push_back(std::move(clear));
}

void RenderManager::CarryOutClears() {
    if (deferred_clears.empty()) {
        return;
    }
    // Taken out first: recording may come back here
    boost::container::static_vector<DeferredClear, 2> clears;
    for (DeferredClear& clear : deferred_clears) {
        clears.push_back(std::move(clear));
    }
    deferred_clears.clear();
    for (const DeferredClear& clear : clears) {
        // (A clear that is not what a pass begins with overwrites what passes left of depth as
        // one that is: without this, depth a pass did not store counts as loaded by the next
        // pass after a clear of it)
        depth_store_policy.NoteCleared(ImageNumber(clear.image), ToPassRect(clear.area));
        if (PassLogOn()) [[unlikely]] {
            LOG_INFO(Render_Vulkan, "PassLog: a clear of image {:X} is carried out on its own{}",
                     ImageNumber(clear.image),
                     pass.render_pass ? " WITH A PASS OPEN" : "");
        }
        clear.carry_out();
    }
}

bool RenderManager::DepthLeftUnstored(vk::Image image, const vk::Rect2D* within) const {
    const PassRect rect = within ? ToPassRect(*within) : PassRect{};
    return depth_store_policy.HasLeftUnstored(ImageNumber(image), within ? &rect : nullptr);
}

void RenderManager::AlwaysStoreDepth(vk::Image image) {
    if (pass.render_pass && pass_depth == image) {
        pass_depth_read = true;
    }
    if (suspended.active && suspended.depth == image) {
        suspended.depth_read = true;
    }
    if (depth_store_policy.AlwaysStore(ImageNumber(image))) {
        LOG_INFO(Render_Vulkan, "Depth of an image is wanted by the results kept of command lists: "
                                "its passes store it from here on");
    }
}

void RenderManager::EndPass() {
    if (!pass.render_pass) {
        return;
    }
    if (before_pass_ends) {
        // (Draws of this pass that were held back are recorded now)
        before_pass_ends();
    }

    // Whether its depth is stored, for a pass that was held back to say so now: not if it is
    // the end of what is drawn there, as far as can be told (see DepthUse)
    const bool may_leave_depth = pass_held && pass_without_depth_store;
    // (See EndRendering)
    const bool draw_loads_it =
        ends_for_coming_draw && pass_depth_addr != 0 && pass_depth_addr == coming_depth_addr;
    const bool stores_depth =
        !may_leave_depth || draw_goes_on || draw_loads_it || pass_goes_on || pass_depth_read;
    if (!stores_depth) {
        pass_target.loads &= ~4u;
    }
    CITRA_FRAME_DUMP("vk renderpass end{}",
                     may_leave_depth ? stores_depth ? " (held back; its depth is stored)"
                                                    : " (held back; its depth is not stored)"
                                     : "");
    if (PassLogOn()) [[unlikely]] {
        LOG_INFO(Render_Vulkan, "PassLog: pass ends fb={:X} after {} draws{}{}",
                 reinterpret_cast<uintptr_t>(static_cast<VkFramebuffer>(pass.framebuffer)),
                 pass_draws, pass_held ? ", was held back" : "",
                 stores_depth ? "" : ", depth not stored");
    }
    scheduler.Record([this, images = images, aspects = aspects,
                      shadow_rendering = shadow_rendering, target = pass_target,
                      draws = pass_draws](vk::CommandBuffer cmdbuf) {
        u32 num_barriers = 0;
        vk::PipelineStageFlags pipeline_flags{};
        vk::AccessFlags src_access_flags{};
        std::array<vk::ImageMemoryBarrier, 4> barriers;
        for (u32 i = 0; i < images.size(); i++) {
            if (!images[i]) {
                continue;
            }
            const bool is_color = static_cast<bool>(aspects[i] & vk::ImageAspectFlagBits::eColor);
            if (is_color) {
                pipeline_flags |= shadow_rendering
                                      ? vk::PipelineStageFlagBits::eFragmentShader
                                      : vk::PipelineStageFlagBits::eColorAttachmentOutput;
                src_access_flags = shadow_rendering ? vk::AccessFlagBits::eShaderWrite
                                                    : vk::AccessFlagBits::eColorAttachmentWrite;
            } else {
                pipeline_flags |= vk::PipelineStageFlagBits::eEarlyFragmentTests |
                                  vk::PipelineStageFlagBits::eLateFragmentTests;
                src_access_flags = vk::AccessFlagBits::eDepthStencilAttachmentWrite;
            }
            barriers[num_barriers++] = vk::ImageMemoryBarrier{
                .srcAccessMask = src_access_flags,
                .dstAccessMask =
                    vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = images[i],
                .subresourceRange{
                    .aspectMask = aspects[i],
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            };
        }
        cmdbuf.endRenderPass();
        pass_meter.End(cmdbuf, target, draws);
        if (num_barriers == 0) {
            return;
        }
        cmdbuf.pipelineBarrier(pipeline_flags,
                               vk::PipelineStageFlagBits::eFragmentShader |
                                   vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, 0, nullptr, 0, nullptr,
                               num_barriers, barriers.data());
    });

    if (pass_held) {
        // Its beginning, and then all of it
        scheduler.PauseHolding();
        RenderPass begin = pass;
        if (!stores_depth) {
            begin.render_pass = pass_without_depth_store;
        }
        RecordPassBegin(begin);
        scheduler.ReleaseHeld();
        pass_held = false;
    }
    if (pass_depth) {
        // (A pass that loaded depth nobody had stored leaves that, for all that is known)
        depth_store_policy.EndPass(
            ImageNumber(pass_depth), pass_depth_index, ToPassRect(pass.render_area),
            stores_depth && !pass_loaded_dropped,
            pass_ends_because ? pass_ends_because : "a pass on another target", passes_begun);
        pass_depth = nullptr;
    }
    pass_loaded_dropped = false;
    pass_ends_because = nullptr;
    pass_depth_addr = 0;
    pass_goes_on = false;
    pass_suspendable = false;
    pass_reads.clear();
    pass_reads_known = false;
    pass_key = 0;

    // Reset state.
    pass.render_pass = VK_NULL_HANDLE;
    images = {};
    aspects = {};
    shadow_rendering = false;
    CITRA_FRAME_DUMP_GPU_TIME(scheduler, "render pass");

    // The Mali guide recommends flushing at the end of each major renderpass
    // Testing has shown this has a significant effect on rendering performance
    if (num_draws > MinDrawsToFlush && instance.ShouldFlush()) {
        // (Counted from here before the flush: it ends what is open or put aside, through here)
        num_draws = 0;
        scheduler.Flush();
    }
}

vk::RenderPass RenderManager::GetRenderpass(VideoCore::PixelFormat color,
                                            VideoCore::PixelFormat depth, bool is_clear,
                                            u8 sample_count, bool color_input) {
    std::scoped_lock lock{cache_mutex};

    const u32 color_index =
        color == VideoCore::PixelFormat::Invalid ? NumColorFormats : static_cast<u32>(color);
    const u32 depth_index =
        depth == VideoCore::PixelFormat::Invalid
            ? NumDepthFormats
            : (static_cast<u32>(depth - VideoCore::PixelFormat::NumColorFormat));

    ASSERT_MSG(color_index <= NumColorFormats && depth_index <= NumDepthFormats,
               "Invalid color index {} and/or depth_index {}", color_index, depth_index);

    ASSERT_MSG(sample_count && std::has_single_bit(sample_count) && sample_count <= MaxSamples,
               "Invalid sample count {}", static_cast<u32>(sample_count));

    const u32 samples_index = static_cast<u32>(std::bit_width(sample_count) - 1);

    if (color_input && sample_count == 1 && !is_clear && color != VideoCore::PixelFormat::Invalid) {
        vk::UniqueRenderPass& with_input = input_renderpasses[color_index][depth_index];
        if (!with_input) {
            with_input =
                CreateRenderPass(instance.GetTraits(color).native, instance.GetTraits(depth).native,
                                 vk::AttachmentLoadOp::eLoad, vk::AttachmentLoadOp::eLoad,
                                 vk::AttachmentStoreOp::eStore, true);
        }
        return *with_input;
    }

    vk::UniqueRenderPass& renderpass =
        cached_renderpasses[color_index][depth_index][samples_index][is_clear];
    if (!renderpass) {
        const vk::Format color_format = instance.GetTraits(color).native;
        const vk::Format depth_format = instance.GetTraits(depth).native;
        const vk::AttachmentLoadOp load_op =
            is_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;

        renderpass = (sample_count > 1)
                         ? CreateRenderPassMSAA(color_format, depth_format, load_op,
                                                static_cast<vk::SampleCountFlagBits>(sample_count))
                         : CreateRenderPass(color_format, depth_format, load_op, load_op,
                                            vk::AttachmentStoreOp::eStore);
    }

    return *renderpass;
}

vk::RenderPass RenderManager::GetRenderpassBeginningWith(VideoCore::PixelFormat color,
                                                         VideoCore::PixelFormat depth,
                                                         vk::AttachmentLoadOp color_load,
                                                         vk::AttachmentLoadOp depth_load,
                                                         bool store_depth, bool color_input) {
    static_assert(static_cast<u32>(vk::AttachmentLoadOp::eLoad) == 0 &&
                  static_cast<u32>(vk::AttachmentLoadOp::eClear) == 1 &&
                  static_cast<u32>(vk::AttachmentLoadOp::eDontCare) == 2);
    std::scoped_lock lock{cache_mutex};

    const u32 color_index =
        color == VideoCore::PixelFormat::Invalid ? NumColorFormats : static_cast<u32>(color);
    const u32 depth_index =
        depth == VideoCore::PixelFormat::Invalid
            ? NumDepthFormats
            : (static_cast<u32>(depth - VideoCore::PixelFormat::NumColorFormat));
    ASSERT_MSG(color_index <= NumColorFormats && depth_index <= NumDepthFormats,
               "Invalid color index {} and/or depth_index {}", color_index, depth_index);

    color_input = color_input && color != VideoCore::PixelFormat::Invalid;
    vk::UniqueRenderPass& renderpass =
        beginning_renderpasses[color_index][depth_index][color_input ? 1 : 0][store_depth ? 1 : 0]
                              [static_cast<u32>(color_load)][static_cast<u32>(depth_load)];
    if (!renderpass) {
        // Compatible with the pass that loads both (of those with the colour attachment as an
        // input or of those without, as this one is), so framebuffers and pipelines made for
        // that one go with this one as well
        renderpass = CreateRenderPass(instance.GetTraits(color).native,
                                      instance.GetTraits(depth).native, color_load, depth_load,
                                      store_depth ? vk::AttachmentStoreOp::eStore
                                                  : vk::AttachmentStoreOp::eDontCare,
                                      color_input);
    }
    return *renderpass;
}

vk::UniqueRenderPass RenderManager::CreateRenderPass(vk::Format color, vk::Format depth,
                                                     vk::AttachmentLoadOp color_load_op,
                                                     vk::AttachmentLoadOp depth_load_op,
                                                     vk::AttachmentStoreOp depth_store_op,
                                                     bool color_input) const {

    boost::container::static_vector<vk::AttachmentDescription, 2> attachments{};
    bool use_color = false;
    vk::AttachmentReference color_attachment_ref{};
    bool use_depth = false;
    vk::AttachmentReference depth_attachment_ref{};

    if (color != vk::Format::eUndefined) {
        attachments.emplace_back(vk::AttachmentDescription{
            .format = color,
            .samples = vk::SampleCountFlagBits::e1,
            .loadOp = color_load_op,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .stencilLoadOp = vk::AttachmentLoadOp::eDontCare,
            .stencilStoreOp = vk::AttachmentStoreOp::eDontCare,
            .initialLayout = vk::ImageLayout::eGeneral,
            .finalLayout = vk::ImageLayout::eGeneral,
        });

        color_attachment_ref = vk::AttachmentReference{
            .attachment = static_cast<u32>(attachments.size() - 1),
            .layout = vk::ImageLayout::eGeneral,
        };

        use_color = true;
    }

    if (depth != vk::Format::eUndefined) {
        attachments.emplace_back(vk::AttachmentDescription{
            .format = depth,
            .samples = vk::SampleCountFlagBits::e1,
            .loadOp = depth_load_op,
            .storeOp = depth_store_op,
            .stencilLoadOp = depth_load_op,
            .stencilStoreOp = depth_store_op,
            .initialLayout = vk::ImageLayout::eGeneral,
            .finalLayout = vk::ImageLayout::eGeneral,
        });

        depth_attachment_ref = vk::AttachmentReference{
            .attachment = static_cast<u32>(attachments.size() - 1),
            .layout = vk::ImageLayout::eGeneral,
        };

        use_depth = true;
    }

    // With color_input the colour attachment is an input of the subpass too: a shader reads
    // the pixel it is about to write from where the GPU has it at hand (the tile buffer of a
    // GPU that renders in tiles), with no second image for it to sample and no pass ended for
    // that. What was drawn before has to be there for the read, which is the dependency of the
    // subpass on itself and the barrier recorded before such a draw (RecordColorInputBarrier).
    const bool reads_color = color_input && use_color;
    const vk::SubpassDescription subpass = {
        .pipelineBindPoint = vk::PipelineBindPoint::eGraphics,
        .inputAttachmentCount = reads_color ? 1u : 0u,
        .pInputAttachments = reads_color ? &color_attachment_ref : nullptr,
        .colorAttachmentCount = use_color ? 1u : 0u,
        .pColorAttachments = &color_attachment_ref,
        .pDepthStencilAttachment = use_depth ? &depth_attachment_ref : nullptr,
    };
    const vk::SubpassDependency on_itself = {
        .srcSubpass = 0,
        .dstSubpass = 0,
        .srcStageMask = vk::PipelineStageFlagBits::eColorAttachmentOutput,
        .dstStageMask = vk::PipelineStageFlagBits::eFragmentShader,
        .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
        .dstAccessMask = vk::AccessFlagBits::eInputAttachmentRead,
        .dependencyFlags = vk::DependencyFlagBits::eByRegion,
    };

    const vk::RenderPassCreateInfo renderpass_info = {
        .attachmentCount = static_cast<u32>(attachments.size()),
        .pAttachments = attachments.data(),
        .subpassCount = 1,
        .pSubpasses = &subpass,
        .dependencyCount = reads_color ? 1u : 0u,
        .pDependencies = reads_color ? &on_itself : nullptr,
    };

    return instance.GetDevice().createRenderPassUnique(renderpass_info);
}

vk::UniqueRenderPass RenderManager::CreateRenderPassMSAA(
    vk::Format color, vk::Format depth, vk::AttachmentLoadOp load_op,
    vk::SampleCountFlagBits sample_count) const {
    boost::container::static_vector<vk::AttachmentDescription2, 4> attachments{};

    vk::AttachmentReference2 color_resolve_attachment = {.attachment = VK_ATTACHMENT_UNUSED};
    vk::AttachmentReference2 depth_resolve_attachment = {.attachment = VK_ATTACHMENT_UNUSED};

    bool use_color = false;
    vk::AttachmentReference2 color_attachment_ref{};
    bool use_depth = false;
    vk::AttachmentReference2 depth_attachment_ref{};

    // When sample_count > 1, the 1x attachments below are resolve-only targets written at
    // endRenderPass and never read by the subpass. Using eDontCare avoids loading full-screen
    // 1x color/depth buffers into tile memory on TBDR GPUs (e.g. Adreno) every MSAA renderpass,
    // while the multisampled attachments themselves preserve load_op (eLoad/eClear).
    const vk::AttachmentLoadOp resolve_load_op =
        (sample_count > vk::SampleCountFlagBits::e1) ? vk::AttachmentLoadOp::eDontCare : load_op;

    if (color != vk::Format::eUndefined) {
        attachments.emplace_back(vk::AttachmentDescription2{
            .format = color,
            .samples = vk::SampleCountFlagBits::e1,
            .loadOp = resolve_load_op,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .stencilLoadOp = vk::AttachmentLoadOp::eDontCare,
            .stencilStoreOp = vk::AttachmentStoreOp::eDontCare,
            .initialLayout = vk::ImageLayout::eGeneral,
            .finalLayout = vk::ImageLayout::eGeneral,
        });

        color_attachment_ref = vk::AttachmentReference2{
            .attachment = static_cast<u32>(attachments.size() - 1),
            .layout = vk::ImageLayout::eGeneral,
            .aspectMask = vk::ImageAspectFlagBits::eColor,
        };

        use_color = true;
    }

    if (depth != vk::Format::eUndefined) {
        attachments.emplace_back(vk::AttachmentDescription2{
            .format = depth,
            .samples = vk::SampleCountFlagBits::e1,
            .loadOp = resolve_load_op,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .stencilLoadOp = resolve_load_op,
            .stencilStoreOp = vk::AttachmentStoreOp::eStore,
            .initialLayout = vk::ImageLayout::eGeneral,
            .finalLayout = vk::ImageLayout::eGeneral,
        });

        depth_attachment_ref = vk::AttachmentReference2{
            .attachment = static_cast<u32>(attachments.size() - 1),
            .layout = vk::ImageLayout::eGeneral,
            .aspectMask = vk::ImageAspectFlagBits::eDepth,
        };

        use_depth = true;
    }

    // In the case of MSAA, each attachment gets an additional MSAA attachment that now becomes the
    // main attachment and the original attachments now get resolved into
    if (sample_count > vk::SampleCountFlagBits::e1) {
        if (color != vk::Format::eUndefined) {
            attachments.emplace_back(vk::AttachmentDescription2{
                .format = color,
                .samples = sample_count,
                .loadOp = load_op,
                .storeOp = vk::AttachmentStoreOp::eStore,
                .stencilLoadOp = vk::AttachmentLoadOp::eDontCare,
                .stencilStoreOp = vk::AttachmentStoreOp::eDontCare,
                .initialLayout = vk::ImageLayout::eGeneral,
                .finalLayout = vk::ImageLayout::eGeneral,
            });

            color_resolve_attachment = color_attachment_ref;

            color_attachment_ref = vk::AttachmentReference2{
                .attachment = static_cast<u32>(attachments.size() - 1),
                .layout = vk::ImageLayout::eGeneral,
            };
        }

        if (depth != vk::Format::eUndefined) {
            attachments.emplace_back(vk::AttachmentDescription2{
                .format = depth,
                .samples = sample_count,
                .loadOp = load_op,
                .storeOp = vk::AttachmentStoreOp::eStore,
                .stencilLoadOp = load_op,
                .stencilStoreOp = vk::AttachmentStoreOp::eStore,
                .initialLayout = vk::ImageLayout::eGeneral,
                .finalLayout = vk::ImageLayout::eGeneral,
            });

            depth_resolve_attachment = depth_attachment_ref;

            depth_attachment_ref = vk::AttachmentReference2{
                .attachment = static_cast<u32>(attachments.size() - 1),
                .layout = vk::ImageLayout::eGeneral,
            };
        }
    }

    const vk::StructureChain<vk::SubpassDescription2, vk::SubpassDescriptionDepthStencilResolve>
        subpass = {
            vk::SubpassDescription2{
                .pipelineBindPoint = vk::PipelineBindPoint::eGraphics,
                .inputAttachmentCount = 0,
                .pInputAttachments = nullptr,
                .colorAttachmentCount = use_color ? 1u : 0u,
                .pColorAttachments = &color_attachment_ref,
                .pResolveAttachments = &color_resolve_attachment,
                .pDepthStencilAttachment = use_depth ? &depth_attachment_ref : nullptr,
            },
            vk::SubpassDescriptionDepthStencilResolve{
                .depthResolveMode = vk::ResolveModeFlagBits::eSampleZero,
                .stencilResolveMode = vk::ResolveModeFlagBits::eSampleZero,
                .pDepthStencilResolveAttachment = &depth_resolve_attachment},
        };

    const vk::RenderPassCreateInfo2 renderpass_info = {
        .attachmentCount = static_cast<u32>(attachments.size()),
        .pAttachments = attachments.data(),
        .subpassCount = 1,
        .pSubpasses = &subpass.get(),
        .dependencyCount = 0,
        .pDependencies = nullptr,
    };

    return instance.GetDevice().createRenderPass2Unique(renderpass_info);
}

void RenderManager::ResetForStateLoad() {
    SetClearDeferral(false);
    EndRendering();
    depth_store_policy.Reset();
    suspend_policy.Reset();
}

} // namespace Vulkan
