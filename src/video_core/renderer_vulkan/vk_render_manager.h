// Copyright 2024-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <bit>
#include <functional>
#include <mutex>
#include <span>
#include <unordered_map>
#include <boost/container/static_vector.hpp>

#include "common/math_util.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/renderer_vulkan/vk_render_pass_policy.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace VideoCore {
enum class PixelFormat : u32;
}

namespace Vulkan {

class Instance;
class Framebuffer;

struct RenderPass {
    vk::Framebuffer framebuffer;
    vk::RenderPass render_pass;
    vk::Rect2D render_area;
    std::array<vk::ClearValue, 2> clears;
    u32 do_clear;

    bool operator==(const RenderPass& other) const noexcept {
        return std::tie(framebuffer, render_pass, render_area, do_clear) ==
                   std::tie(other.framebuffer, other.render_pass, other.render_area,
                            other.do_clear) &&
               std::memcmp(&clears, &other.clears, sizeof(clears)) == 0;
    }
};

/// A clear of a rectangle of an image that is held back, for the render pass that follows
/// to do as it begins if the image is one of its attachments
struct DeferredClear {
    vk::Image image;
    vk::Rect2D area;
    vk::ClearValue value;
    /// Records the clear by itself, as it is done when it is not held back
    std::function<void()> carry_out;
};

class RenderManager {
    static constexpr u32 NumColorFormats = static_cast<u32>(VideoCore::PixelFormat::NumColorFormat);
    static constexpr u32 NumDepthFormats = static_cast<u32>(VideoCore::PixelFormat::NumDepthFormat);
    static constexpr size_t MaxSamples = 16;
    static_assert(std::has_single_bit(MaxSamples));

public:
    explicit RenderManager(const Instance& instance, Scheduler& scheduler);
    ~RenderManager();

    /// Begins a new renderpass with the provided framebuffer as render target, unless the one
    /// that is open can go on. The draw that follows is confined to the rectangle; if it
    /// overwrites all the colour or all the depth and stencil in it, a pass that begins here
    /// does not load those.
    void BeginRendering(const Framebuffer* framebuffer, Common::Rectangle<u32> draw_rect,
                        bool overwrites_color = false, bool overwrites_depth = false);

    /// Begins a new renderpass with the provided render state.
    void BeginRendering(const RenderPass& new_pass);

    /// Exits from any currently active renderpass instance, and carries out the clears that
    /// were held back. Everything that records commands of its own calls this first.
    void EndRendering();

    /// How long the GPU took for the passes that were finished since this was last called
    [[nodiscard]] std::vector<GpuPassMeter::Sum> TakePassTimes() {
        return pass_meter.Take();
    }

    /// Has `hook` called before a render pass is ended, while commands can still be recorded
    /// into it: for whoever holds draws of the pass back (RasterizerVulkan::HeldDraw). The hook
    /// must not begin or end a pass.
    void SetBeforePassEnds(std::function<void()> hook) {
        before_pass_ends = std::move(hook);
    }
    /// Of the pass that is open, for the times of passes: see GpuPassMeter::Target::depth_first
    void NoteDepthFirst(u32 mode) {
        pass_target.depth_first |= mode;
    }
    /// The framebuffer of the pass that is open, as the times of passes name it
    [[nodiscard]] u64 OpenFramebuffer() const {
        return pass.render_pass ? pass_target.framebuffer : 0;
    }

    /// While this is on, clears given to DeferClear are held back. A render pass that begins
    /// on their images, with an area that can be theirs, clears as it begins: a GPU that
    /// renders in tiles then starts from the clear value, where it would have loaded from
    /// memory what a clear before the pass had put there. Whatever else is recorded first
    /// has them carried out before it, and so does turning this off.
    void SetClearDeferral(bool on);
    bool DefersClears() const noexcept {
        return defer_clears;
    }

    /// Ends the render pass that is open and holds the clear back
    void DeferClear(DeferredClear&& clear);

    /// Closes any open/suspended pass, flushes deferred clears, and resets depth/suspend tracking
    /// before clearing all cached surfaces (e.g. when reusing the Vulkan renderer across state load).
    void ResetForStateLoad();

    /// A draw is getting ready, into the target the draw before it went into or another. Should
    /// that end the pass that is open (a texture to bring up, a copy to make), a draw into the
    /// same target is what follows, and the pass that takes it loads what this one leaves.
    /// Over when the draw has begun or given up (SetClearDeferral(false)).
    /// depth_addr: the guest address of the depth buffer the draw's target has, 0 for none;
    /// overwrites_depth: the draw replaces all of it where it goes. What the draw needs first
    /// also ends a pass that was put aside (SuspendedPass), and that one may be for another
    /// colour target with the same depth buffer, or the very pass the draw comes back to: the
    /// passes ended like that which had this depth buffer store their depth, see EndRendering.
    void NoteDrawGetsReady(bool into_same_target, PAddr depth_addr = 0,
                           bool overwrites_depth = false) noexcept {
        draw_goes_on = into_same_target;
        coming_depth_addr = depth_addr;
        coming_overwrites_depth = overwrites_depth;
    }
    /// What a depth and stencil image holds is read otherwise than by a render pass that
    /// loads it as it begins: a copy, a blit, a conversion, a read back, new images made from it
    /// (within: the part of the image that is read, in its pixels, where the reader knows)
    void NoteDepthRead(vk::Image image, const vk::Rect2D* within = nullptr,
                       const char* by = nullptr);
    /// Whether a pass that has ended left depth unstored in that part of the image (all of it
    /// if none is given) that nothing has overwritten since: it is not there to be copied
    bool DepthLeftUnstored(vk::Image image, const vk::Rect2D* within = nullptr) const;
    /// The depth of this image is wanted after its passes have ended, as a rule (results of
    /// command lists are kept of it, depth included): none of it is left unstored any more
    void AlwaysStoreDepth(vk::Image image);
    /// Whether the draw BeginRendering is called for next tests against the depth or stencil
    /// its target holds (and does not just write them, or leave them alone): a pass that
    /// loads depth has read it only when one of its draws does
    void NoteDrawTestsDepth(bool tests) noexcept {
        next_tests_depth = tests;
    }
    /// The images the draw that BeginRendering is called for next samples, all of them. A draw
    /// that does not say is taken to read anything (see SuspendedPass).
    void NoteDrawReads(std::span<const vk::Image> images);

    /// What the pass that is open has drawn to its colour attachment so far is there for a
    /// draw that reads the attachment as an input (a pass for a target with color_input: see
    /// GetRenderpass). Recorded right before such a draw.
    void RecordColorInputBarrier();

    /// Returns the renderpass associated with the color-depth format pair. With color_input
    /// its colour attachment is an input of its subpass as well, for draws whose shader reads
    /// the pixel it writes to (VideoCore::FramebufferParams::color_input): such a pass is not
    /// compatible with one without, so a framebuffer and the pipelines drawn with in it have
    /// to be made for it. One sample and no clear only.
    vk::RenderPass GetRenderpass(VideoCore::PixelFormat color, VideoCore::PixelFormat depth,
                                 bool is_clear, u8 sample_count = 1, bool color_input = false);

    /// Returns a renderpass for the format pair that begins by doing this to each of its
    /// attachments: loading it, clearing it, or neither, which leaves its content in the
    /// render area undefined until it is drawn over. It may leave depth and stencil
    /// unstored when it ends.
    vk::RenderPass GetRenderpassBeginningWith(VideoCore::PixelFormat color,
                                              VideoCore::PixelFormat depth,
                                              vk::AttachmentLoadOp color_load,
                                              vk::AttachmentLoadOp depth_load,
                                              bool store_depth = true, bool color_input = false);

private:
    /// Creates a renderpass configured appropriately and stores it in cached_renderpasses
    vk::UniqueRenderPass CreateRenderPass(vk::Format color, vk::Format depth,
                                          vk::AttachmentLoadOp color_load_op,
                                          vk::AttachmentLoadOp depth_load_op,
                                          vk::AttachmentStoreOp depth_store_op,
                                          bool color_input = false) const;

    /// Creates an MSAA renderpass configured appropriately and stores it in cached_renderpasses
    vk::UniqueRenderPass CreateRenderPassMSAA(vk::Format color, vk::Format depth,
                                              vk::AttachmentLoadOp load_op,
                                              vk::SampleCountFlagBits sample_count) const;

private:
    const Instance& instance;
    Scheduler& scheduler;
    vk::UniqueRenderPass cached_renderpasses[NumColorFormats + 1][NumDepthFormats + 1]
                                            [std::bit_width(MaxSamples)][2];
    /// Ends the render pass that is open, if any
    void EndPass();
    void CarryOutClears();
    /// Records the command that begins a pass
    void RecordPassBegin(const RenderPass& info);
    /// Begins a pass, with none open
    void BeginPass(const RenderPass& new_pass);

    /// Those that begin otherwise than by loading both attachments, by what they do to
    /// colour and to depth, and those of them that do not store depth; all of them again with
    /// the colour attachment as an input
    vk::UniqueRenderPass beginning_renderpasses[NumColorFormats + 1][NumDepthFormats + 1][2][2][3]
                                               [3];
    /// Those with the colour attachment as an input that load both
    vk::UniqueRenderPass input_renderpasses[NumColorFormats + 1][NumDepthFormats + 1];
    boost::container::static_vector<DeferredClear, 2> deferred_clears;
    bool defer_clears{};
    std::mutex cache_mutex;
    std::array<vk::Image, 4> images;
    std::array<vk::ImageAspectFlags, 4> aspects;
    bool shadow_rendering{};
    /// Those of the pass about to begin, until the pass before it has ended with its own
    std::array<vk::Image, 4> next_images;
    std::array<vk::ImageAspectFlags, 4> next_aspects;
    bool next_shadow_rendering{};
    RenderPass pass{};
    u32 num_draws{};
    GpuPassMeter pass_meter;
    GpuPassMeter::Target pass_target, next_target;
    u32 pass_draws{};
    std::function<void()> before_pass_ends;

    /// Depth-store elision predictor (vk_render_pass_policy.h).
    DepthStorePolicy depth_store_policy;
    u64 passes_begun{};
    /// A draw of the pass that is open tests against depth or stencil within `where`: what the
    /// pass loaded there that had been left unstored is read now (a miss)
    void DepthTested(const vk::Rect2D& where);
    /// The pass about to begin, and the one that is open, loaded depth that had been left
    /// unstored and no draw has tested against it yet
    bool next_loads_dropped{};
    bool pass_loaded_dropped{};
    /// See NoteDrawTestsDepth
    bool next_tests_depth{};
    /// Of the pass that is open: its depth image and which of its passes it is (if followed),
    /// whether its commands are held back, the render pass it begins with if its depth is not
    /// stored, and whether something read its depth while it was open
    vk::Image pass_depth{};
    s32 pass_depth_index{-1};
    bool pass_held{};
    vk::RenderPass pass_without_depth_store{};
    bool pass_depth_read{};
    /// Those of the pass about to begin
    vk::Image next_depth{};
    s32 next_depth_index{-1};
    vk::RenderPass next_without_depth_store{};
    /// See NoteDrawGetsReady, and the same for a pass that is begun anew for a wider area
    bool draw_goes_on{};
    bool pass_goes_on{};
    /// See NoteDrawGetsReady: the depth buffer of the draw that is getting ready, the one the
    /// draws of the pass that is open had, and whether what ends a pass right now is something
    /// that draw needed first (EndRendering)
    PAddr coming_depth_addr{};
    bool coming_overwrites_depth{};
    PAddr pass_depth_addr{};
    bool ends_for_coming_draw{};
    /// What ends the pass that is open, where whoever ends it says (for the log of a miss)
    const char* pass_ends_because{};

    /// A pass the game leaves for other targets and comes back to. Games draw a picture, turn
    /// to small targets for an effect that is laid over it (a glow worked out in a chain of
    /// them) and then go on drawing into the picture. Each time a pass is ended a GPU that
    /// renders in tiles writes all it rendered to memory, and the pass that goes on reads all of
    /// it back (Monster Hunter 4 Ultimate at seven times the resolution: 4.7 million pixels
    /// stored and loaded again for ten passes of a few thousand pixels in between). So a pass
    /// is not ended for a draw into another target that has nothing to do with it: it is put
    /// aside, the passes that follow are recorded ahead of it, and it goes on when a draw comes
    /// for its framebuffer again, as one pass. That changes the order things are done in, which
    /// shows nowhere as long as, while it is put aside, nothing reads what it draws to, nothing
    /// writes what it draws to and nothing writes what it has read: every draw says what it
    /// samples (NoteDrawReads) and the pass is ended at once, before whatever comes, for a draw
    /// that does not say, for one that samples its attachments, for a pass on its attachments
    /// or on what it sampled, and for everything that is not a draw (a copy, a blit, an upload,
    /// a clear of something of its own, a submission: EndRendering). Its commands are kept apart
    /// from when it begins (Scheduler::BeginHolding), which is why every pass of draws is held.
    /// Only one pass is put aside at a time, and the passes recorded meanwhile are not held, so
    /// it has to be the right one: a pass is put aside only if the game was seen to come back
    /// to its framebuffer after leaving it, with nothing but draws in between (ComesBack).
    /// Off with `debug.azahar.experiment5` 524288.
    using ImageList = boost::container::static_vector<vk::Image, 12>;
    struct SuspendedPass {
        bool active{};
        RenderPass pass{};
        std::array<vk::Image, 4> images{};
        std::array<vk::ImageAspectFlags, 4> aspects{};
        bool shadow_rendering{};
        GpuPassMeter::Target target{};
        u32 draws{};
        vk::Image depth{};
        s32 depth_index{-1};
        vk::RenderPass without_depth_store{};
        bool depth_read{};
        PAddr depth_addr{};
        bool loaded_dropped{};
        ImageList reads;
        u64 key{};
        /// Put aside only because its depth may be left unstored (see DepthUse), not because
        /// the game comes back to it: it gives way to a pass that has more to gain from being held
        bool for_depth{};
    };
    SuspendedPass suspended;
    /// The target of the pass that is open, by its surfaces (ComesBack), and of the one about
    /// to begin; 0 for a pass that is not one of draws
    u64 pass_key{};
    u64 next_key{};
    /// What the draws of the pass that is open sample, if all of them said and it is not too much
    ImageList pass_reads;
    bool pass_reads_known{};
    /// Whether the pass that is open can be put aside: one of draws into a framebuffer whose
    /// commands are held
    bool pass_suspendable{};
    /// Of the draw BeginRendering is called for next, and of the pass about to begin
    ImageList next_reads;
    bool next_reads_known{};
    bool next_suspendable{};
    bool begin_reads_known{};
    void NotePassReads(bool known);
    void SuspendPass();
    void ResumePass();
    /// Ends the pass that is open and then the one that was put aside, in the stream after it
    void ReleaseSuspended(const char* why);

    /// Pass-suspension ("comes back") predictor (vk_render_pass_policy.h).
    PassSuspendPolicy suspend_policy;
};

} // namespace Vulkan
