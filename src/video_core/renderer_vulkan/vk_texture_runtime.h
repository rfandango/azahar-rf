// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <algorithm>
#include <bit>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>
#include <boost/container/static_vector.hpp>
#include "video_core/rasterizer_cache/framebuffer_base.h"
#include "video_core/rasterizer_cache/rasterizer_cache_base.h"
#include "video_core/rasterizer_cache/surface_base.h"
#include "video_core/renderer_vulkan/vk_blit_helper.h"
#include "video_core/renderer_vulkan/vk_image_memory.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_stream_buffer.h"

VK_DEFINE_HANDLE(VmaAllocation)

namespace VideoCore {
struct Material;
}

namespace Vulkan {

class Instance;
class RenderManager;
class Surface;
class DescriptorUpdateQueue;

enum Type {
    Current = -1,
    Base = 0,
    Scaled,
    MultiSampled,
    Custom,
    Copy,
    Num,
};

enum ViewType {
    Sample = 0,
    Mip0,
    Storage,
    Depth,
    Stencil,
    /// As Sample, with alpha given as one: see Surface::RawSampleView
    Opaque,
    Max,
};

struct Handle {
    explicit Handle(const Instance& _instance) : instance(_instance) {}

    ~Handle() {
        Destroy();
    }

    Handle(const Handle& other) = delete;

    Handle(Handle&& other) noexcept
        : instance(other.instance), allocation(std::exchange(other.allocation, VK_NULL_HANDLE)),
          place(std::exchange(other.place, {})), image(std::exchange(other.image, VK_NULL_HANDLE)),
          image_views(std::exchange(other.image_views, {})),
          framebuffer(std::exchange(other.framebuffer, VK_NULL_HANDLE)),
          width(std::exchange(other.width, 0)), height(std::exchange(other.height, 0)),
          levels(std::exchange(other.levels, 0)), layers(std::exchange(other.layers, 0)) {}

    Handle& operator=(const Handle& other) = delete;

    Handle& operator=(Handle&& other) noexcept {
        if (this == &other)
            return *this;

        allocation = std::exchange(other.allocation, VK_NULL_HANDLE);
        place = std::exchange(other.place, {});
        image = std::exchange(other.image, VK_NULL_HANDLE);
        image_views = std::exchange(other.image_views, {});
        framebuffer = std::exchange(other.framebuffer, VK_NULL_HANDLE);
        width = std::exchange(other.width, 0);
        height = std::exchange(other.height, 0);
        levels = std::exchange(other.levels, 0);
        layers = std::exchange(other.layers, 0);

        return *this;
    }

    /// stencil_sampled: whether the stencil of a depth and stencil image is declared as
    /// sampled where the usage of the image says sampled. Without, where the device can tell
    /// the two apart, only its depth is: see Surface::MakeStencilSampleable.
    void Create(u32 width, u32 height, u32 levels, VideoCore::TextureType type, vk::Format format,
                vk::SampleCountFlagBits samples, vk::ImageUsageFlags usage,
                vk::ImageCreateFlags flags, vk::ImageAspectFlags aspect, bool need_format_list,
                std::string_view debug_name = {}, bool stencil_sampled = true);

    void Destroy();

    operator bool() const {
        return allocation || place;
    }

    const Instance& instance;

    /// The image's memory: from the allocator, or (`place`) from the blocks asked for ahead
    VmaAllocation allocation{VK_NULL_HANDLE};
    ImagePlace place{};
    vk::Image image{VK_NULL_HANDLE};
    std::array<vk::ImageView, ViewType::Max> image_views{};
    vk::Framebuffer framebuffer{VK_NULL_HANDLE};
    u32 width{};
    u32 height{};
    u32 levels{};
    u32 layers{};
};

/// An image a surface was in and has left: to a blit that waits to read it, see
/// Surface::HandOver. The surface takes it back for another turn once nothing needs it.
struct HeldImage {
    explicit HeldImage(const Instance& instance) : handle{instance} {}
    Handle handle;
    /// The blits that wait to read it and the parts of the surface that are still in it only
    u32 users{};
    /// See VideoCore::SurfaceBase::image_slot
    u8 slot{};
};

/**
 * Provides texture manipulation functions to the rasterizer cache
 * Separating this into a class makes it easier to abstract graphics API code
 */
class TextureRuntime {
    friend class Surface;

public:
    explicit TextureRuntime(const Instance& instance, Scheduler& scheduler,
                            RenderManager& renderpass_cache, DescriptorUpdateQueue& update_queue,
                            u32 num_swapchain_images);
    ~TextureRuntime();

    const Instance& GetInstance() const {
        return instance;
    }

    bool SupportsCustomFormat(VideoCore::CustomPixelFormat pixel_format) const {
        return instance.GetTraits(pixel_format).transfer_support;
    }

    Scheduler& GetScheduler() const {
        return scheduler;
    }

    RenderManager& GetRenderpassCache() {
        return renderpass_cache;
    }

    /// Gets an opaque tick-value used to indicate to the garbage collector when a surface was made.
    u64 GetResourceTick();

    /// Gets an opaque tick-value used to indicate to the garbage collector what surfaces can be
    /// safely deleted.
    u64 GetResourceFreeTick();

    /// Submits and waits for current GPU work.
    void Finish();

    /// Takes an image that was replaced while commands that use it may still be on their way
    /// to the GPU. It is destroyed by FreeRetired once the GPU is past them.
    void Retire(Handle&& handle);

    /// Destroys the retired images the GPU is done with. Called once a frame.
    void FreeRetired();

    /// What a surface's images are asked for beyond being drawn to and sampled: nothing, to be
    /// written as storage images in their own format (the output of a conversion done in a
    /// compute shader), or that and to be viewed as R32 (a shadow map)
    enum class StorageNeed : u8 { None, Writes, R32View };

    /// Notes that the surface of these guest pixels had to be given storage usage
    /// (Surface::MakeStorageCapable), and whether with a view as R32. Games overwrite such a
    /// surface every frame (a shadow map is cleared with a memory fill, a depth buffer that is
    /// sampled as colour is rendered again), which makes the cache drop it and create it anew:
    /// a surface of pixels noted here is created with what it needed, so that it is not given
    /// new images every frame.
    void NoteStorageUse(PAddr addr, u32 width, u32 height, bool r32_view);

    /// What a surface of these guest pixels had to be given before
    StorageNeed HadStorageUse(PAddr addr, u32 width, u32 height) const;

    /// The same for a depth and stencil surface whose stencil had to be sampled
    /// (Surface::MakeStencilSampleable)
    void NoteStencilUse(PAddr addr, u32 width, u32 height);
    bool HadStencilUse(PAddr addr, u32 width, u32 height) const;

    /// The same for a surface of which changing places with its second image has cost
    /// (Surface::SwapsCost): one made anew of the same guest pixels reads in place at once
    void NoteCostlySwaps(PAddr addr, u32 width, u32 height);
    bool HadCostlySwaps(PAddr addr, u32 width, u32 height) const;

    /// Maps an internal staging buffer of the provided size for pixel uploads/downloads
    VideoCore::StagingData FindStaging(u32 size, bool upload);

    /// Makes what the GPU wrote into a download's staging memory visible to the processor, once
    /// the GPU is done with it: a step only where that memory is cached but not coherent
    void InvalidateStaging(const VideoCore::StagingData& staging);

    /// Attempts to reinterpret a rectangle of source to another rectangle of dest
    bool Reinterpret(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy);

    /// Returns true if RelayoutTextures can convert from source to dest
    bool CanRelayoutTextures(const Surface& source, const Surface& dest) const noexcept;

    /// Fills part of dest from source, which holds the same guest bytes with another layout
    bool RelayoutTextures(Surface& source, Surface& dest,
                          const VideoCore::TextureRelayout& relayout);

    /// Fills the rectangle of the texture with the clear value provided
    bool ClearTexture(Surface& surface, const VideoCore::TextureClear& clear);

    /// Copies a rectangle of src_tex to another rectange of dst_rect
    bool CopyTextures(Surface& source, Surface& dest,
                      std::span<const VideoCore::TextureCopy> copies);

    bool CopyTextures(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy) {
        return CopyTextures(source, dest, std::array{copy});
    }

    /// Blits a rectangle of src_tex to another rectange of dst_rect
    bool BlitTextures(Surface& surface, Surface& dest, const VideoCore::TextureBlit& blit);

    /// A blit that halves, with the pixels it merges averaged and, where the blit says so, the
    /// result brought down to the detail it names before it is written (TextureBlit::averages)
    void BlitAveraged(Surface& source, Surface& dest, const VideoCore::TextureBlit& blit);

    /// Halves a scaled colour surface through the averaging pyramid down to its native 1x guest
    /// dimensions and returns a sampleable view of the averaged image (for draws that shrink a
    /// scaled scene into a native-scale blur target without point-sampling aliasing).
    vk::ImageView AveragedSampleView(Surface& source, vk::Image& out_image);

    /// Generates mipmaps for all the available levels of the texture
    void GenerateMipmaps(Surface& surface);

    /// Returns true if the provided pixel format needs convertion
    bool NeedsConversion(const Surface& surface) const;

    /// The traits of the images of ETC1 textures kept in their blocks, or none where they are
    /// decoded (VideoCore::SurfaceBase::keeps_etc_blocks)
    const FormatTraits* EtcBlockTraits() const noexcept {
        return etc_block_traits;
    }

    /// Returns true if surfaces may have half the resolution scale along an axis
    bool SupportsHalfScaleTargets() const noexcept {
        return true;
    }

    /// A blit that fills all of a surface is not recorded at once. Games move an image
    /// through several buffers before it is shown (Luigi's Mansion: Dark Moon five times a
    /// frame, each the size of half its picture), and most of what that makes is read only
    /// by the next copy, and only in part, or not at all. The blit waits: it is carried out
    /// when its destination's image is used or its source's image is about to change, and
    /// given up when the destination is overwritten whole or taken out of use first. A copy
    /// or blit that reads a destination that waits reads the source of the waiting blit.
    bool HasPendingBlits() const noexcept {
        return !pending_blits.empty() || !pending_copies.empty();
    }
    /// A copy into a part of a depth and stencil surface that waits the same way. What a
    /// command list left in the depth of its target is put back when the list comes again
    /// unchanged (RasterizerVulkan::RestoreListResult), and where two screens are drawn into
    /// one target the next list begins by clearing that depth: nothing has read what was put
    /// back (Monster Hunter 4 Ultimate, at seven times the resolution 32 MB moved a frame for
    /// that). The copy is carried out when the destination's image is used or written in
    /// part, or the source's is about to change, and given up when the part is cleared over
    /// (ClearTexture, NoteAreaOverwritten), the destination overwritten whole or taken out of
    /// use. A draw uses its depth target without asking the surface for its image: it says so
    /// with CarryOutBlitsInto (RasterizerVulkan::Draw). Anything else is copied at once.
    void CopyWhenUsed(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy);
    /// Every pixel of this rectangle of the surface (in pixels of its image) is about to be
    /// overwritten, in pieces: a copy that waits to be put within it is given up
    void NoteAreaOverwritten(Surface& surface, const Common::Rectangle<u32>& rect);
    /// The image of the surface with this number is about to be used: what waits to be put
    /// there is put there
    void CarryOutBlitsInto(u64 serial);
    /// The image of the surface with this number is about to change: what waits to be read
    /// from it is carried out
    void CarryOutBlitsFrom(u64 serial);
    /// The images the surface with this number handed over (Surface::HandOver) are about to be
    /// let go of: the blits that wait to read them are carried out
    void CarryOutHeldBlits(u64 serial);
    /// What is shown for a rectangle of a surface that a blit waits to fill from pixels of the
    /// same size: the blit's source, with no blit. A game copies each finished picture into the
    /// buffer the screen shows, a copy of every pixel that at a resolution scale is as large
    /// as the picture is (Monster Hunter 4 Ultimate at seven times: 8.5 million pixels a
    /// frame for its two screens, converted to 16 bits on the way). That copy waits as any
    /// blit that fills a surface does, and whoever shows the buffer is given what the copy
    /// would have read instead: the rectangle of the image the picture was rendered into.
    struct ShownSource {
        vk::ImageView view;
        vk::Image image;
        u32 width;
        u32 height;
        vk::Format format;
        Common::Rectangle<u32> rect;
    };
    std::optional<ShownSource> ShownThroughBlit(const Surface& surface,
                                                const Common::Rectangle<u32>& rect) const;
    /// All of the surface with this number is about to be overwritten, or it is gone
    void DropBlitInto(u64 serial);
    /// The cache took the surface out of use: nothing reads it any more
    void NoteSurfaceRemoved(Surface& surface);
    /// The guest memory of the surface that last had parts left behind in an image it handed
    /// over (Surface::HandOver) and still has some, both zero if none has: a draw that samples
    /// it fetches them unless it says where its texels lie
    /// (VideoCore::RasterizerInterface::NoteDrawTexelBounds)
    std::pair<PAddr, PAddr> PartsLeftBehind() const noexcept {
        return parts_left_behind;
    }
    void NotePartsLeftBehind(PAddr first, PAddr last) noexcept {
        parts_left_behind = {first, last};
    }
    void NoteNoPartsLeftBehind(PAddr first) noexcept {
        if (parts_left_behind.first == first) {
            parts_left_behind = {0, 0};
        }
    }
    /// Whether the images of a surface the cache is done with are still read: by a blit that
    /// waits, or by one the GPU may not have finished
    bool StillNeeded(Surface& surface);
    /// Whether a surface the cache is done with may be used for another one although the GPU is
    /// not through with what it was used for. What comes next is recorded behind that, into the
    /// same queue and with the same barriers as for a target that is drawn to again without
    /// having been given up. Not while a blit that waits has yet to read from it.
    bool MayTakeOverNow(const Surface& surface) const;
    /// What the image of the surface holds is about to be read otherwise than by a render pass
    /// that draws into it: depth and stencil that a pass did not store is then missed
    /// (RenderManager::NoteDepthRead)
    void NoteRead(const Surface& surface, const Common::Rectangle<u32>* within = nullptr,
                  const char* by = nullptr);
    u64 NewSurfaceSerial() noexcept {
        return ++last_surface_serial;
    }

private:
    /// Clears a partial texture rect using a clear rectangle
    /// What records the clear of a part of a surface, with a render pass of its own
    std::function<void()> ClearWithRenderpass(Surface& surface,
                                              const VideoCore::TextureClear& clear);

    /// Copies from a surface that keeps its ETC1 blocks into one that does not (a cube's face):
    /// a blit that decodes them and turns the rows the right way up
    bool CopyFromEtcBlocks(Surface& source, Surface& dest,
                           std::span<const VideoCore::TextureCopy> copies);

private:
    const Instance& instance;
    Scheduler& scheduler;
    RenderManager& renderpass_cache;
    BlitHelper blit_helper;
    StreamBuffer upload_buffer;
    StreamBuffer download_buffer;
    u32 num_swapchain_images;
    const FormatTraits* etc_block_traits{};
    /// Replaced images and the tick they were last used in, see Retire
    std::vector<std::pair<Handle, u64>> retired;
    /// For BlitAveraged: an image with all its levels that a picture is halved down in, level
    /// by level, and the small images a picture gets its final size in, by that size (a few)
    Handle average_pyramid{instance};
    std::vector<std::pair<u64, Handle>> average_details;
    struct AveragedSample {
        u64 src_serial{};
        u64 src_tick{};
        Handle handle;
        explicit AveragedSample(const Instance& instance) : handle{instance} {}
    };
    std::vector<AveragedSample> averaged_sample_images;
    /// Guest surfaces that needed storage usage, oldest first, see NoteStorageUse
    struct StorageUse {
        PAddr addr;
        u32 width;
        u32 height;
        bool operator==(const StorageUse&) const = default;
    };
    std::vector<StorageUse> storage_uses;
    /// Those of them that needed a view as R32 too, in no order
    std::vector<StorageUse> r32_view_uses;
    /// Guest surfaces whose stencil had to be sampled, oldest first, see NoteStencilUse
    std::vector<StorageUse> stencil_uses;
    /// See NoteCostlySwaps
    std::vector<StorageUse> costly_swap_uses;
    /// The blits that wait, see HasPendingBlits. Surfaces are told apart by a number of
    /// their own (the cache moves them about); the images are those the surfaces were in
    /// when the blit was asked for, which is why every change of them carries it out first.
    struct PendingBlit {
        u64 dst_serial;
        u64 src_serial;
        vk::Image src_image;
        vk::Image dst_image;
        vk::ImageAspectFlags aspect;
        vk::PipelineStageFlags stages;
        vk::AccessFlags src_access;
        vk::AccessFlags dst_access;
        VideoCore::TextureBlit blit;
        /// The source image as whoever shows the destination samples it (ShownThroughBlit)
        vk::ImageView src_view{};
        u32 src_width{};
        u32 src_height{};
        vk::Format src_format{};
        /// Set once the source surface has left the image to this blit (Surface::HandOver):
        /// what the surface does from then on no longer concerns it
        std::shared_ptr<HeldImage> held{};
    };
    std::vector<PendingBlit> pending_blits;
    /// See PartsLeftBehind
    std::pair<PAddr, PAddr> parts_left_behind{};
    /// A blit that waited is done with or given up: the image it held is free for its surface
    void LetGoOf(std::shared_ptr<HeldImage>& held);
    /// The pixels the largest blit moves that waits to read the image the surface with this
    /// number is in, or 0 if none waits
    u64 PixelsOfBlitsReading(u64 serial) const;
    /// The surface has left that image: the blits that wait to read it keep it. Returns how many.
    u32 HoldBlitsReading(u64 serial, const std::shared_ptr<HeldImage>& held);
    /// Before a surface changes images to hand one over: everything else that waits to be read
    /// from its image or put into it is carried out
    void CarryOutForHandOver(u64 serial);
    /// The copies that wait, see CopyWhenUsed: held like the blits, by the surfaces' numbers
    /// and the images they were in
    struct PendingCopy {
        u64 dst_serial;
        u64 src_serial;
        vk::Image src_image;
        vk::Image dst_image;
        vk::ImageAspectFlags aspect;
        vk::PipelineStageFlags stages;
        vk::AccessFlags src_access;
        vk::AccessFlags dst_access;
        VideoCore::TextureCopy copy;
    };
    std::vector<PendingCopy> pending_copies;
    void RecordPendingCopy(const PendingCopy& pending);
    /// Gives up the copies that wait to be put into the surface with this number within the
    /// rectangle
    void DropCopiesWithin(u64 serial, const Common::Rectangle<u32>& rect);
    /// Surfaces a blit read from late, and the tick it was recorded in
    std::vector<std::pair<u64, u64>> late_uses;
    u64 last_surface_serial{};
    const PendingBlit* FindBlitInto(u64 serial) const;
    void RecordPendingBlit(const PendingBlit& pending);
    void NoteLateUse(u64 serial);
};

class Surface : public VideoCore::SurfaceBase {
    friend class TextureRuntime;

public:
    explicit Surface(TextureRuntime& runtime, const VideoCore::SurfaceParams& params,
                     const VideoCore::SurfaceFlagBits& initial_flag_bits = {});
    explicit Surface(TextureRuntime& runtime, const VideoCore::SurfaceBase& surface,
                     const VideoCore::Material* materal);

    Surface(const Surface&) = delete;
    Surface& operator=(const Surface&) = delete;

    Surface(Surface&& o) noexcept = default;
    Surface& operator=(Surface&& o) noexcept = default;

    vk::ImageAspectFlags Aspect() const noexcept {
        return traits.aspect;
    }

    /// Returns the image at index, otherwise the base image
    vk::Image Image(Type type = Type::Current) const noexcept {
        if (serial.value != 0 && runtime.HasPendingBlits()) [[unlikely]] {
            runtime.CarryOutBlitsInto(serial.value);
        }
        if (!lazy_parts.empty()) [[unlikely]] {
            // (Whoever asks for the image may read any of it)
            const_cast<Surface*>(this)->TakeLazyParts();
        }
        return handles[type == Type::Current ? current : type].image;
    }

    /// The image the surface is in, without carrying out a blit that waits to be put there
    /// and without the parts of the surface that are still in an image it left (HandOver)
    vk::Image RawImage() const noexcept {
        return handles[current].image;
    }

    /// The size of the image at index (of its first level)
    vk::Extent2D ImageExtent(Type type = Type::Current) const noexcept {
        const auto& handle = handles[type == Type::Current ? current : type];
        return vk::Extent2D{handle.width, handle.height};
    }

    /// A number of the surface's own, for what the runtime keeps about it (the cache moves
    /// surfaces about). Given out when first asked for.
    u64 Serial() noexcept {
        if (serial.value == 0) {
            serial.value = runtime.NewSurfaceSerial();
        }
        return serial.value;
    }
    /// That number, or zero if the surface was never asked for it
    u64 SerialIfAny() const noexcept {
        return serial.value;
    }

    /// Returns the image view at index, otherwise the base view. `sampled_within`: for a draw
    /// that samples the surface and can take texels only within that rectangle (in pixels of
    /// the image): of what is still in an image the surface left (HandOver) only the parts
    /// that reach into it are fetched, where all of them are otherwise.
    vk::ImageView ImageView(ViewType view_type = ViewType::Sample, Type type = Type::Current,
                            const Common::Rectangle<u32>* sampled_within = nullptr) noexcept;

    /// Whether parts of the surface are still in an image it left, see HandOver
    bool HasPartsLeftBehind() const noexcept {
        return !lazy_parts.empty();
    }

    /// Returns a framebuffer handle for rendering to this surface
    vk::Framebuffer Framebuffer(Type type = Type::Current) noexcept;

    /// Returns width of the surface
    u32 GetWidth() const noexcept {
        return width;
    }

    /// Returns height of the surface
    u32 GetHeight() const noexcept {
        return height;
    }

    /// Returns resolution scale of the surface
    Common::ResolutionScale GetResScale() const noexcept {
        return res_scale;
    }

    /// Returns a copy of the upscaled image handle, used for feedback loops.
    vk::ImageView CopyImageView() noexcept;

    /// Whether the surface can change places with its second image, see SwapForOverwrite
    bool CanSwapForOverwrite() const noexcept;

    /// Whether changing places costs: at three of the last eight times a sixteenth of the
    /// surface or more had to be copied across (what was written outside the rectangle since
    /// the time before). A draw that reads the surface at its own pixel is then better off
    /// reading it from the framebuffer (RasterizerVulkan::Draw). Remembered for the guest
    /// pixels: a surface made anew of them does not find out again.
    bool SwapsCost() const noexcept {
        return std::popcount(swap_history) >= 3 || runtime.HadCostlySwaps(addr, width, height);
    }

    /// For a draw that samples the surface it draws to and overwrites every pixel of the
    /// rectangle it is confined to: instead of copying the surface for the draw to sample, the
    /// surface moves to its second image. What is outside the rectangle is copied there, the
    /// rectangle is left for the draw to fill. Returns the view to sample, of the image the
    /// surface was in.
    vk::ImageView SwapForOverwrite(const Common::Rectangle<u32>& rect) noexcept;

    /// The surface's second image (see SwapForOverwrite and CopyImageView) is brought up to
    /// date only where it may differ from the image the surface is in. For that, everything
    /// that writes to that image has to say so: within which rectangle (in pixels of the
    /// image), or, where that is not known, all of it.
    void NoteWritten(const Common::Rectangle<u32>& rect) noexcept {
        if (serial.value != 0 && runtime.HasPendingBlits()) [[unlikely]] {
            // What waits to be read from the image is read before it changes; what waits
            // to be put there goes there first, the write covers only a part
            runtime.CarryOutBlitsFrom(serial.value);
            runtime.CarryOutBlitsInto(serial.value);
        }
        if (!lazy_parts.empty()) [[unlikely]] {
            // (What is written in part is there in full first)
            TakeLazyParts(&rect);
        }
        if (copy_differs_all) {
            return;
        }
        const u32 x0 = std::min(rect.left, rect.right);
        const u32 x1 = std::max(rect.left, rect.right);
        const u32 y0 = std::min(rect.bottom, rect.top);
        const u32 y1 = std::max(rect.bottom, rect.top);
        if (differs_x0 >= differs_x1 || differs_y0 >= differs_y1) {
            differs_x0 = x0;
            differs_x1 = x1;
            differs_y0 = y0;
            differs_y1 = y1;
        } else {
            differs_x0 = std::min(differs_x0, x0);
            differs_x1 = std::max(differs_x1, x1);
            differs_y0 = std::min(differs_y0, y0);
            differs_y1 = std::max(differs_y1, y1);
        }
    }
    void NoteAllWritten() noexcept {
        if (serial.value != 0 && runtime.HasPendingBlits()) [[unlikely]] {
            runtime.CarryOutBlitsFrom(serial.value);
            runtime.CarryOutBlitsInto(serial.value);
        }
        if (!lazy_parts.empty()) [[unlikely]] {
            TakeLazyParts();
        }
        copy_differs_all = true;
    }

    /// Every pixel of the rectangle (in pixels of the surface's image) is about to be
    /// overwritten, at once or in pieces that are each told of with NoteWritten: what of it is
    /// still in an image the surface left need not be fetched, and if blits wait to read the
    /// image the surface is in, the surface leaves it to them and goes on in another
    /// (HandOver). Views and framebuffers obtained before are then for the image it left.
    /// Returns whether it changed images.
    bool NoteOverwritten(const Common::Rectangle<u32>& rect);

    /// The surface leaves the image it is in to the blits that wait to read it, and goes on in
    /// another one of its own, of which every pixel of the rectangle is about to be
    /// overwritten. A game that copies each finished picture out of its render target (see
    /// TextureRuntime::ShownThroughBlit) draws the next one into the same target, which is when
    /// such a copy had to be carried out at the latest. Now the image stays as it is for
    /// whoever shows the picture, for as long as the copy would have been what is shown, and
    /// comes back to the surface for another turn when the copy is given up (the next picture
    /// is copied over it). What the surface holds outside the rectangle stays behind in the
    /// image it left and is fetched from there when it is first needed (LazyPart): read, drawn
    /// to in part, or asked for by whoever takes the surface's image; never, where it is
    /// overwritten first. False if it cannot (a surface of more than one level or sample, no
    /// blit waiting, every image it has in use by one). Off with `debug.azahar.experiment5`
    /// 1048576.
    bool HandOver(const Common::Rectangle<u32>& rect);

    /// Fetches the parts of the surface that are still in an image it left: those that touch
    /// the rectangle, or all of them. Ends the render pass if there are any.
    void TakeLazyParts(const Common::Rectangle<u32>* within = nullptr);
    /// Tells the runtime whether the surface has such parts (TextureRuntime::PartsLeftBehind)
    void PartsLeftChanged();

    /// The sample view of the image the surface is in, as ImageView gives it, without carrying
    /// out or fetching anything. With `opaque` one that gives alpha as one whatever the image
    /// holds: for showing the image in place of a copy of it in a format without alpha
    /// (TextureRuntime::ShownThroughBlit), which would have had alpha one throughout.
    vk::ImageView RawSampleView(bool opaque = false);
    /// Whether it makes a difference how small the rectangle given to NoteWritten is: not
    /// while the second image differs everywhere, or is not there
    bool TracksWritten() const noexcept {
        return !copy_differs_all;
    }

    /// Returns the framebuffer view of the surface image
    vk::ImageView FramebufferView() noexcept {
        is_framebuffer = true;
        return ImageView(ViewType::Mip0);
    }

    /// Returns the depth view of the surface image
    vk::ImageView DepthView() noexcept {
        return ImageView(ViewType::Depth);
    }

    /// Returns the stencil view of the surface image
    vk::ImageView StencilView() noexcept {
        return ImageView(ViewType::Stencil);
    }

    /// Whether the images of the surface can be bound as storage images
    bool HasStorageUsage() const noexcept {
        return has_image_params &&
               static_cast<bool>(image_usage & vk::ImageUsageFlagBits::eStorage);
    }

    /// Whether they can be viewed as R32 as well
    bool HasR32View() const noexcept {
        return HasStorageUsage() &&
               static_cast<bool>(image_flags & vk::ImageCreateFlagBits::eMutableFormat);
    }

    /// Gives the surface images that can be bound as storage images, with what the ones it had
    /// held, if it has none such yet: what the output of a conversion done in a compute shader
    /// needs. With r32_view they can be viewed as R32 as well, which is what a shadow map
    /// needs. Either costs framebuffer compression on some GPUs, so that surfaces are not
    /// created with it, and the second on more of them than the first (an Adreno 7xx keeps an
    /// image with storage usage compressed, but not one that has a view format of another
    /// kind): a surface is given no more than it is asked for. Ends the render pass. Views and
    /// framebuffers obtained before are for the old images. Returns whether images changed;
    /// a surface made from a texture pack stays as it is, see HasStorageUsage.
    bool MakeStorageCapable(bool r32_view);

    /// Gives a depth and stencil surface images whose stencil can be sampled, with what the
    /// ones it had held, if it has none such yet. Surfaces are not created that way where the
    /// device can declare the use of the stencil apart from that of the depth: an Adreno
    /// without the format for reading stencil as a number (the 610 among them) keeps a depth
    /// and stencil image whose stencil may be sampled uncompressed, and few surfaces ever
    /// have theirs sampled (by a conversion or a copy done in a shader). Ends the render
    /// pass. Views and framebuffers obtained before are for the old images. Returns whether
    /// images changed.
    bool MakeStencilSampleable();

    /// For a render target that draws into it read at their own pixel (VideoCore::SurfaceBase::
    /// read_in_place): gives the surface images that can be an input of a render pass, with what
    /// the ones it had held, if it has none such yet. Surfaces are not created that way, as
    /// what a driver makes of the usage is not known for all of them and few targets are ever
    /// read like this. Ends the render pass if images change; views and framebuffers obtained
    /// before are then for the old images. False for a surface that cannot be read so (more
    /// than one level or sample, no colour, not in its own image).
    bool MakeReadInPlace();

    /// Returns the R32 image view used for atomic load/store.
    vk::ImageView StorageView() noexcept {
        is_storage = true;
        return ImageView(ViewType::Storage);
    }

    /// Uploads pixel data in staging to a rectangle region of the surface texture
    void Upload(const VideoCore::BufferTextureCopy& upload, const VideoCore::StagingData& staging);

    /// Uploads the custom material to the surface allocation.
    void UploadCustom(const VideoCore::Material* material, u32 level);

    /// Downloads pixel data to staging from a rectangle region of the surface texture.
    /// Without `wait` the copy is only recorded: the data is there once the GPU has got past
    /// the tick it was recorded under.
    void Download(const VideoCore::BufferTextureCopy& download,
                  const VideoCore::StagingData& staging, bool wait = true);

    /// Scales up the surface to match the new resolution scale and sample-count.
    void ScaleUp(Common::ResolutionScale new_scale, u8 new_sample_count);

    void MarkMsaaDirty() noexcept {
        msaa_resolve_dirty = (sample_count > 1);
    }

    void ClearMsaaDirty() noexcept {
        msaa_resolve_dirty = false;
    }

    bool NeedsMsaaResolve() const noexcept {
        return sample_count > 1 && msaa_resolve_dirty;
    }

    /// Returns the bpp of the internal surface format
    u32 GetInternalBytesPerPixel() const;

    /// Returns the access flags indicative of the surface
    vk::AccessFlags AccessFlags() const noexcept;

    /// Returns the pipeline stage flags indicative of the surface
    vk::PipelineStageFlags PipelineStageFlags() const noexcept;

private:
    /// Makes sure there is a second image, like the one the surface is in. Returns whether it
    /// was made just now and has no layout yet: a new one is written once in full and is in
    /// the general layout, unless new images are left unwritten (see InitImages).
    bool EnsureCopyHandle();

    /// Performs blit between the scaled/unscaled images
    void BlitScale(const VideoCore::TextureBlit& blit, bool up_scale);

    /// Downloads scaled depth stencil data
    void DepthStencilDownload(const VideoCore::BufferTextureCopy& download,
                              const VideoCore::StagingData& staging);

public:
    TextureRuntime& runtime;
    const Instance& instance;
    Scheduler& scheduler;
    FormatTraits traits;
    std::array<Handle, Type::Num> handles;
    Type current{};
    vk::UniqueImageView depth_view;
    vk::UniqueImageView stencil_view;
    vk::UniqueImageView storage_view;
    bool is_framebuffer{};
    bool is_storage{};
    /// True when Type::MultiSampled holds unresolved writes not yet reflected in Type::Current.
    bool msaa_resolve_dirty{false};
    /// What the images of the surface were created with, for a second one of the same kind
    vk::ImageUsageFlags image_usage{};
    vk::ImageCreateFlags image_flags{};
    bool image_format_list{};
    bool has_image_params{};
    /// Whether the stencil of the images of the surface is declared as sampled
    bool image_stencil_sampled{true};

    /// Makes the images of the surface anew from image_usage, image_flags, image_format_list
    /// and image_stencil_sampled, with what they held copied over; the old ones are retired
    void RemakeImages();

    /// Leaves one of the surface's images, and the framebuffers made for it, to be destroyed
    /// once the GPU is done with what was recorded for them, so that another can take its place
    void RetireForNewImages(Type type);
    /// Where the second image may differ from the one the surface is in: all of it (also
    /// while there is no second image), or within a rectangle, which is empty while
    /// differs_x0 >= differs_x1. See NoteWritten.
    bool copy_differs_all{true};
    /// See SwapsCost: a bit for each of the last eight times, the latest lowest
    u8 swap_history{};
    /// See Serial. Not taken along by a copy of the object that is left behind when the
    /// cache moves the surface.
    struct MovedSerial {
        u64 value{};
        MovedSerial() = default;
        MovedSerial(MovedSerial&& other) noexcept : value{std::exchange(other.value, 0)} {}
        MovedSerial& operator=(MovedSerial&& other) noexcept {
            value = std::exchange(other.value, 0);
            return *this;
        }
    };
    MovedSerial serial;
    u32 differs_x0{};
    u32 differs_y0{};
    u32 differs_x1{};
    u32 differs_y1{};

    /// The images the surface left (HandOver) and those it has taken back and is free to go on
    /// in, no more than MAX_HELD_IMAGES
    static constexpr std::size_t MAX_HELD_IMAGES = 6;
    std::vector<std::shared_ptr<HeldImage>> held_images;
    /// A part of the surface (in pixels of its image, x0 < x1, y0 < y1) that is not in the image
    /// the surface is in yet but in one it left
    struct LazyPart {
        u32 x0;
        u32 y0;
        u32 x1;
        u32 y1;
        std::shared_ptr<HeldImage> from;
    };
    boost::container::static_vector<LazyPart, 8> lazy_parts;
    u8 next_image_slot{1};
    /// The slot of the second image, see SwapForOverwrite
    u8 copy_slot{255};
    /// Leaves out of the parts that wait what the rectangle covers of them
    void CutLazyParts(u32 x0, u32 y0, u32 x1, u32 y1);
    /// Lets go of every image the surface left or took back: before its images are made anew
    void DropHeldImages();
};

class Framebuffer : public VideoCore::FramebufferParams {
public:
    explicit Framebuffer(TextureRuntime& runtime, const VideoCore::FramebufferParams& params,
                         Surface* color, Surface* depth_stencil);
    ~Framebuffer();

    Framebuffer(const Framebuffer&) = delete;
    Framebuffer& operator=(const Framebuffer&) = delete;

    Framebuffer(Framebuffer&& other) noexcept
        : VideoCore::FramebufferParams(std::move(other)), instance(other.instance),
          images(std::exchange(other.images, {})),
          image_views(std::exchange(other.image_views, {})),
          framebuffer(std::exchange(other.framebuffer, VK_NULL_HANDLE)),
          render_pass(std::exchange(other.render_pass, VK_NULL_HANDLE)),
          framebuffer_views(std::move(other.framebuffer_views)),
          aspects(std::exchange(other.aspects, {})),
          formats(std::exchange(
              other.formats, {VideoCore::PixelFormat::Invalid, VideoCore::PixelFormat::Invalid})),
          width(std::exchange(other.width, 0)), height(std::exchange(other.height, 0)),
          scale(std::exchange(other.scale, {})),
          sample_count(std::exchange(other.sample_count, 1)) {}

    Framebuffer& operator=(Framebuffer&& other) noexcept {
        VideoCore::FramebufferParams::operator=(std::move(other));
        images = std::exchange(other.images, {});
        image_views = std::exchange(other.image_views, {});
        framebuffer = std::exchange(other.framebuffer, VK_NULL_HANDLE);
        render_pass = std::exchange(other.render_pass, VK_NULL_HANDLE);
        framebuffer_views = std::move(other.framebuffer_views);
        aspects = std::exchange(other.aspects, {});
        formats = std::exchange(other.formats,
                                {VideoCore::PixelFormat::Invalid, VideoCore::PixelFormat::Invalid});
        width = std::exchange(other.width, 0);
        height = std::exchange(other.height, 0);
        scale = std::exchange(other.scale, {});
        sample_count = std::exchange(other.sample_count, 1);

        return *this;
    }

    VideoCore::PixelFormat Format(VideoCore::SurfaceType type) const noexcept {
        return formats[Index(type)];
    }

    [[nodiscard]] vk::ImageView ImageView(VideoCore::SurfaceType type) const noexcept {
        return image_views[Index(type)];
    }

    [[nodiscard]] vk::Framebuffer Handle() const noexcept {
        return framebuffer;
    }

    [[nodiscard]] std::array<vk::Image, 4> Images() const noexcept {
        return images;
    }

    [[nodiscard]] std::array<vk::ImageAspectFlags, 4> Aspects() const noexcept {
        return aspects;
    }

    /// The size its attachments have in common
    [[nodiscard]] vk::Extent2D Extent() const noexcept {
        return {width, height};
    }

    [[nodiscard]] vk::RenderPass RenderPass() const noexcept {
        return render_pass;
    }

    Common::ResolutionScale Scale() const noexcept {
        return scale.res_scale;
    }

    /// Host pixels per guest pixel of the attachments, along each axis
    VideoCore::SurfaceScale Scaling() const noexcept {
        return scale;
    }

    u8 Samples() const noexcept {
        return sample_count;
    }

private:
    const Instance& instance;
    // Color, Depth, ColorMSAA, DepthMSAA
    std::array<vk::Image, 4> images{};
    std::array<vk::ImageView, 4> image_views{};
    vk::Framebuffer framebuffer{};
    vk::RenderPass render_pass{};
    std::vector<vk::UniqueImageView> framebuffer_views;
    std::array<vk::ImageAspectFlags, 4> aspects{};
    std::array<VideoCore::PixelFormat, 4> formats{
        VideoCore::PixelFormat::Invalid, VideoCore::PixelFormat::Invalid,
        VideoCore::PixelFormat::Invalid, VideoCore::PixelFormat::Invalid};
    u32 width{};
    u32 height{};
    VideoCore::SurfaceScale scale{};
    u8 sample_count{1};
};

class Sampler {
public:
    Sampler(TextureRuntime& runtime, const VideoCore::SamplerParams& params);
    ~Sampler();

    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

    Sampler(Sampler&& o) noexcept = default;
    Sampler& operator=(Sampler&& o) noexcept = default;

    [[nodiscard]] vk::Sampler Handle() const noexcept {
        return sampler.get();
    }

private:
    vk::UniqueSampler sampler;
};

class DebugScope {
public:
    template <typename... T>
    explicit DebugScope(TextureRuntime& runtime, Common::Vec4f color,
                        fmt::format_string<T...> format, T... args)
        : DebugScope{runtime, color, fmt::format(format, std::forward<T>(args)...)} {}
    explicit DebugScope(TextureRuntime& runtime, Common::Vec4f color, std::string_view label);
    ~DebugScope();

private:
    Scheduler& scheduler;
    bool has_debug_tool;
};

struct Traits {
    using Runtime = Vulkan::TextureRuntime;
    using Surface = Vulkan::Surface;
    using Sampler = Vulkan::Sampler;
    using Framebuffer = Vulkan::Framebuffer;
    using DebugScope = Vulkan::DebugScope;
};

using RasterizerCache = VideoCore::RasterizerCache<Traits>;

} // namespace Vulkan
