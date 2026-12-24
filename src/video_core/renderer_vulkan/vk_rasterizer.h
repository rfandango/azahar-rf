// Copyright 2022-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include "video_core/rasterizer_accelerated.h"
#include "video_core/renderer_vulkan/vk_descriptor_update_queue.h"
#include "video_core/renderer_vulkan/vk_draw_reuse_policy.h"
#include "video_core/renderer_vulkan/vk_guest_memory.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_render_manager.h"
#include "video_core/renderer_vulkan/vk_stand_in.h"
#include "video_core/renderer_vulkan/vk_stream_buffer.h"
#include "video_core/renderer_vulkan/vk_texture_runtime.h"
#include "video_core/shader/generator/pica_fs_config.h"

namespace Frontend {
class EmuWindow;
}

namespace VideoCore {
class CustomTexManager;
class RendererBase;
} // namespace VideoCore

namespace Pica {
struct DisplayTransferConfig;
struct MemoryFillConfig;
struct FramebufferConfig;
} // namespace Pica

namespace Vulkan {

struct ScreenInfo;

class Instance;
class Scheduler;
class RenderManager;

class RasterizerVulkan : public VideoCore::RasterizerAccelerated {
public:
    explicit RasterizerVulkan(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                              VideoCore::CustomTexManager& custom_tex_manager,
                              VideoCore::RendererBase& renderer, Frontend::EmuWindow& emu_window,
                              const Instance& instance, Scheduler& scheduler,
                              RenderManager& renderpass_cache, DescriptorUpdateQueue& update_queue,
                              u32 image_count);
    ~RasterizerVulkan() override;

    void TickFrame();
    void LoadDefaultDiskResources(const std::atomic_bool& stop_loading,
                                  const VideoCore::DiskResourceLoadCallback& callback) override;

    void DrawTriangles() override;
    void DrawTriangles(const VideoCore::DrawHints& hints) override;
    void FlushAll() override;
    void FlushRegion(PAddr addr, u32 size) override;
    void WriteBackForCheck(PAddr addr, u32 size) override;
    void InvalidateRegion(PAddr addr, u32 size) override;
    void FlushAndInvalidateRegion(PAddr addr, u32 size) override;
    void ClearAll(bool flush) override;
    void ResetHeuristics() override;
    void SetFrameLiveness(VideoCore::FrameLiveness* liveness) override {
        res_cache.SetFrameLiveness(liveness);
    }
    void SubmitPendingWork() override;
    bool AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateFill(const Pica::MemoryFillConfig& config) override;
    bool AccelerateDisplay(const Pica::FramebufferConfig& config, PAddr framebuffer_addr,
                           u32 pixel_stride, ScreenInfo& screen_info);
    bool AccelerateDrawBatch(bool is_indexed) override;
    bool AccelerateDrawBatch(bool is_indexed, const VideoCore::DrawHints& hints) override;
    bool IsUpscaled() const override {
        return res_cache.IsUpscaled();
    }
    bool WantsDepthResets(bool stencil_too) const override;
    std::pair<PAddr, PAddr> MemoryWithPartsLeftBehind() const override {
        return runtime.PartsLeftBehind();
    }
    bool HoldsNewer(PAddr addr, u32 size) const override {
        return res_cache.HoldsNewer(addr, size);
    }
    bool TakeLeftOutDraw(LeftOutDraw& draw) override {
        if (left_out_draw.why == 0) {
            return false;
        }
        draw = std::exchange(left_out_draw, LeftOutDraw{});
        return true;
    }
    u64 DrawsNotDrawn() const override {
        return draws_not_drawn;
    }
    bool KeepsListResults() const override;
    bool CaptureListResult(u32 slot, const Common::Rectangle<s32>& area, bool depth) override;
    bool RestoreListResult(u32 slot, const Common::Rectangle<s32>& area, bool depth) override;
    void ReleaseListResult(u32 slot) override;
    bool ListResultFits(u32 slot, const Common::Rectangle<s32>& area, bool depth) override;
    u32 VerifyListResult(u32 slot, const Common::Rectangle<s32>& area) override;

    /// Switches the disk resources to the specified title
    void SwitchDiskResources(u64 title_id) override;

    bool DiskResourcesLoadCrashed(u64 title_id) override;

private:
    /// Syncs pipeline state from PICA registers
    void SyncDrawState();

    /// Syncs and uploads the lighting, fog and proctex LUTs
    void SyncAndUploadLUTs();
    void SyncAndUploadLUTsLF();

    /// Syncs all enabled PICA texture units
    /// The surfaces of the framebuffer can change images: the colour surface moves to its other
    /// one for a draw that samples it and overwrites all of the rectangle it is confined to,
    /// and either is given new ones when a texture is made from it that its own do not do for.
    /// own_pixel_units: the units that take the colour target at the pixel each fragment is
    /// written to, for which the shader reads the framebuffer (the framebuffer is one for that
    /// then): nothing is bound for them, and the target stays in its image.
    void SyncTextureUnits(const Framebuffer* framebuffer, const Common::Rectangle<u32>& draw_rect,
                          bool overwrites_color, u32 own_pixel_units,
                          const VideoCore::DrawTexelBounds* texel_bounds);

    void NoteTexelSteppedUnits(u32 units);
    void NoteNativeBlurTarget(u32 units);

    /// Nearest Neighbor (UI Only): whether the texture at addr has been cut out by an alpha test
    /// whose threshold changed from one draw to another (an animated cutout, which stays smooth)
    bool AnimatedCutout(PAddr addr, bool alpha_cuts, u32 ref);
    /// The threshold each texture was last cut out with, and the textures whose threshold changed
    std::unordered_map<PAddr, u8> ui_alpha_refs;
    std::unordered_set<PAddr> ui_animated_cutouts;

    /// A bit for each texture unit of the draw whose surface has its rows from the top (an ETC1
    /// texture kept in its blocks), set by SyncTextureUnits for the fragment shader's choice
    u32 rows_from_top{};
    /// A bit for each texture unit of the draw that reads the colour target from the
    /// framebuffer, set by SyncTextureUnits for the fragment shader's choice
    u32 own_pixel{};
    /// See TakeLeftOutDraw
    LeftOutDraw left_out_draw{};
    /// See DrawsNotDrawn
    u64 draws_not_drawn{};
    /// The images the draw samples, gathered by SyncTextureUnits for the render manager (which
    /// puts a pass aside only for draws that have nothing to do with it:
    /// RenderManager::NoteDrawReads); not known for a draw with a cube in unit 0
    boost::container::static_vector<vk::Image, 12> draw_reads;
    bool draw_reads_known{};
    void TellDrawReads();
    /// A target is no longer drawn as one that is read in place (VideoCore::SurfaceBase::
    /// read_in_place) when no draw has read it so for this many frames
    static constexpr u32 READ_IN_PLACE_FRAMES = 300;

    /// Syncs all utility textures in the fragment shader.
    void SyncUtilityTextures(const Framebuffer* framebuffer);

    /// Binds the PICA shadow cube required for shadow mapping
    void BindShadowCube(const Pica::TexturingRegs::FullTextureConfig& texture,
                        vk::DescriptorSet texture_set);

    /// Binds a texture cube to texture unit 0
    void BindTextureCube(const Pica::TexturingRegs::FullTextureConfig& texture,
                         vk::DescriptorSet texture_set);

    /// Upload the uniform blocks to the uniform buffer object
    void UploadUniforms(bool accelerate_draw);

    /// Generic draw function for DrawTriangles and AccelerateDrawBatch
    bool Draw(bool accelerate, bool is_indexed, const VideoCore::DrawHints& hints);

    /// In place of a draw that fills `area` of the colour target with `colour`: the render pass
    /// for `draw_rect` goes on or begins as for the draw, and clears that area
    void DrawAsClear(const Framebuffer* framebuffer, const Common::Rectangle<u32>& draw_rect,
                     const Common::Rectangle<s32>& area, const std::array<u8, 4>& colour);

    /// In place of a draw that begins a render pass by filling `area` with one depth and
    /// stencil, and one colour or none: the pass begins with those clears (load operation
    /// CLEAR), so that a GPU that renders in tiles has the depth from the start and the quad is
    /// not drawn. The pass's area is kept to whole units of the device's render area
    /// granularity, as a tiled GPU stores fast only those; what `area` has beyond them is cleared
    /// on its own first. False where the draw has to be drawn after all.
    bool DrawAsDepthClear(const Framebuffer* framebuffer, const Common::Rectangle<s32>& area,
                          float depth, u8 stencil, const std::optional<std::array<u8, 4>>& colour);

    /// Internal implementation for AccelerateDrawBatch
    bool AccelerateDrawBatchInternal(bool is_indexed, u64 culled_triangle_mask = 0);
    u32 SetupFilteredIndexArray(bool is_indexed, u64 culled_triangle_mask);

    /// Setup index array for AccelerateDrawBatch: uploads the indices where that is needed and
    /// says where the draw finds them (index_binding)
    void SetupIndexArray();

    /**
     * Depth drawn first.
     *
     * A game draws the solid parts of its scene in an order of its own, and a pixel is shaded
     * for every one of them that is nearer than what was there, to be overwritten by the next
     * that is nearer still (Monster Hunter 4: 2.6 times a pixel for its solid draws). The GPU
     * rejects a hidden fragment before shading it only against what is drawn already. So for
     * a run of draws in one render pass the solid ones are drawn twice: first for their depth
     * alone, all of them, then in the game's order with the depth test at "equal" and depth
     * not written, which shades each pixel for the draw that is seen there and for no other.
     * For depth alone the order is free, so the last draw goes first: what is near tends to
     * come late, and the far draws are then turned away by the depth test in that pass too.
     *
     * That makes the same picture, exactly, where it is done: for a draw that is opaque
     * (replaces what is there in all four channels, no alpha test, no stencil), tests depth
     * with "less or equal" and writes it, has its depth from the rasterizer (not from its
     * fragment shader) and its vertices shaded on the GPU, by the same vertex shader both
     * times. (Its position is NOT declared invariant, except on Apple: the two pipelines differ
     * in their fragment shader only, and Turnip on the Adreno 650 gives both the same depths,
     * as the recordings show. A driver that compiles the vertex shader differently for the two
     * would leave holes at "equal"; before this is ever on for other drivers the position has
     * to be declared invariant, which means all vertex shaders anew.) With "less or equal" the
     * later of two draws of the very same depth wins, before and after; with "less" the earlier
     * one does, which "equal" cannot give: those are drawn as they are. The other draws of the run
     * (blended, alpha-tested, without depth) stay where they are in the order. What they
     * find differs only where a solid draw after them is nearer than they are, and there
     * that draw covers what they did, before and after. That holds as long as the solid draw
     * is seen: a draw that writes depth and lets the colour below it show (blended, or not
     * all four channels) can hide a solid draw that comes after it, whose depth, drawn first,
     * would still have turned away what was drawn before both and shows through. So such a
     * draw ends the run, as does one that writes depth otherwise than through "less" or
     * "less or equal", or that tests or writes stencil.
     *
     * So the draws of such a run are held back (HeldDraw: put together as always, uniforms
     * and vertices uploaded, pipeline found, but not recorded) until the pass ends or a draw
     * comes that ends the run, and are recorded then. They are held from the pass's first
     * draw, not from the first solid one: what a game draws before its solid draws (a sky, a
     * backdrop) is mostly covered by them, and is turned away where it is only once their
     * depth is there. In Monster Hunter 4 that is what makes it pay at all.
     *
     * Whether it pays is measured for each target: frames with and without take turns for a
     * while, the GPU's time for the pass is compared (RenderManager's times of passes), and
     * the better way is kept for some seconds, then tried again. Drawing depth first is not
     * cheap: the vertices of those draws twice, and a pass over their depth in which an
     * Adreno of the 6xx generation still runs a fragment shader for every pixel (it cannot
     * leave the stage out of a draw; an empty one is what it runs here). Monster Hunter 4 on
     * an Adreno 650 at 7x, scene pass 6.3 ms: the draws for depth alone about 1.5 ms, the
     * shading they save about as much, the draws before them another 0.5 ms, in all 5.8 ms.
     * A scene whose solid draws hardly hide each other (Luigi's Mansion: Dark Moon: a dozen
     * such draws over a seventh of the screen) is left as it is by the turns.
     *
     * ON only with the app's own Turnip from v21 on (Instance::OwnDriverVersion), where the
     * turns decide target by target; elsewhere only if asked for (DepthFirstByTurns in
     * debug.azahar.experiment5, or AlwaysDepthFirst to do it for every run without measuring).
     * With Mesa's Turnip on an Adreno 650 the GPU hung within seconds when both of Monster
     * Hunter 4's scene passes were drawn with it (the game draws its scene twice; TwinPassRule
     * usually leaves the second out): the driver's hang of the vertex stage (kernel: "GPU hang
     * detected", CP, PC, VFD, VPC, SP and HLSQ busy), rare otherwise. Drawing depth first makes
     * long runs of draws that share one program and differ in their descriptors, and the GPU
     * stops on two such draws in a row. Driver v21 gives every draw that keeps its program the
     * vertex shader's state group again, which cures it (tu6_draw_common in the driver's tree;
     * 480 s clean against a hang within 4 s, 2026-11-28). Any other Turnip still hangs, and
     * no other driver has been tried: hence the version. NoDepthFirst turns it off everywhere.
     * Variants and measuring aids: Common::TraceMarkers::Experiment5.
     *
     * Draws held back are recorded when their pass ends, and a submission ends it: that is why
     * Scheduler::SubmitExecution marks the state as unset only after its callbacks have run.
     */
    struct DepthFirst;
    struct HeldDraw;
    std::unique_ptr<DepthFirst> depth_first;
    /// Records the draws held back, if any: before anything else is recorded
    void FlushHeldDraws();
    /// The framebuffer and rectangle of the draw being prepared, and its pass opened again if
    /// something ended it meanwhile: an upload that has to wait for the GPU submits, and a
    /// submission ends the pass. The draw would be recorded outside a pass, or held into the
    /// next one.
    const Framebuffer* draw_framebuffer{};
    Common::Rectangle<u32> draw_area{};
    void KeepPassOpen();
    /// Before a render pass ends: what was held of it is recorded
    void PassEnds();
    /// The draw just put together: held back if a run is under way or begins with it, recorded
    /// otherwise (after what was held, if it ends a run)
    void HoldOrRecord(HeldDraw& draw);
    /// Has the draw's depth drawn first, if the two pipelines that takes are built
    bool MakeDepthFirst(HeldDraw& draw);
    /// Depth is drawn first without being asked for: the app's own driver, from the version on
    /// that does not hang with it
    bool depth_first_by_default{};
    /// Records a draw: for its depth alone, or as it is in the game's order
    void RecordHeld(const HeldDraw& draw, bool first);

    /// Setup vertex array for AccelerateDrawBatch
    void SetupVertexArray(bool is_indexed);

    /// Setup the fixed attribute emulation in vulkan
    void SetupFixedAttribs();

    /// The emulation is about to write the stretch: vertex and index data there is no longer
    /// read in place, and a draw that still is to read it there gets through the GPU first
    void WaitForDataInPlace(PAddr addr, u32 size);

    /// Whether the draw being set up may read the stretch of emulated memory where it is
    bool MayReadInPlace(PAddr addr, u32 size);

    /// Finds what is kept for the place the draw being set up is issued from, see DrawSite
    void LookUpDrawSite();

    /// Setup vertex shader for AccelerateDrawBatch
    bool SetupVertexShader();

    /// Setup geometry shader for AccelerateDrawBatch
    bool SetupGeometryShader();

    /// Creates the vertex layout struct used for software shader pipelines
    void MakeSoftwareVertexLayout();

private:
    const Instance& instance;
    Scheduler& scheduler;
    RenderManager& renderpass_cache;
    DescriptorUpdateQueue& update_queue;
    /// The fragment shader for draws whose own is not compiled yet, where that is asked for;
    /// none otherwise. (Before the pipelines made with it, which it has to outlive.)
    std::unique_ptr<StandIn> stand_in;
    PipelineCache pipeline_cache;

public:
    PipelineCache::SwitchCounts TakeSwitchCounts() {
        return pipeline_cache.TakeSwitchCounts();
    }

private:
    TextureRuntime runtime;
    RasterizerCache res_cache;

    VertexLayout software_layout;
    std::array<u32, 16> binding_offsets{};
    /// Where the draw being put together finds its indices
    struct IndexBinding {
        vk::Buffer buffer{};
        u32 offset{};
        vk::IndexType type{};
    };
    IndexBinding index_binding{};
    /// One bit a vertex binding: set if its data is taken from the emulated memory, where the
    /// game has it, and the offset is one into guest_memory; from stream_buffer otherwise
    u16 bindings_in_guest_memory{};
    std::array<bool, 16> enable_attributes{};
    std::array<vk::Buffer, 16> vertex_buffers;
    VertexArrayInfo vertex_info;
    PipelineInfo pipeline_info{};

    StreamBuffer stream_buffer;     ///< Vertex+Index buffer
    StreamBuffer uniform_buffer;    ///< Uniform buffer
    StreamBuffer texture_buffer;    ///< Texture buffer
    StreamBuffer texture_lf_buffer; ///< Texture Light-Fog buffer
    /// The emulated memory as a buffer, if the device takes it: vertex and index data are
    /// then used where they are instead of being copied to stream_buffer
    GuestMemory guest_memory;
    /// Which of that data may be used where it is: what the game leaves alone
    InPlaceData in_place_data;
    /// Set while a draw looks at its own vertex and index data, which is no read by the game
    bool reading_draw_data{false};

    /// Direct-mapped cache of resolved draw state & descriptor reuse (vk_draw_reuse_policy.h).
    std::vector<DrawSite> draw_sites;
    DrawSite* site{};
    bool site_matches{};
    LastTextureSet last_texture_set;
    /// Measuring only, see Common::TraceMarkers::MeasureVertexData
    GuestDataWatch data_watch;
    bool watch_data{false};
    vk::UniqueBufferView texture_lf_view;
    vk::UniqueBufferView texture_rg_view;
    vk::UniqueBufferView texture_rgba_view;
    vk::DeviceSize uniform_buffer_alignment;
    u32 uniform_size_aligned_vs_pica;
    u32 uniform_size_aligned_vs;
    u32 uniform_size_aligned_fs;
    bool async_shaders{false};

    /// What Draw found out about the fragment shader of the draw it is at, of which the
    /// stand-in's configuration is made (FindStandIn)
    struct StandInDraw {
        bool depth_from_viewport{};
        bool host_scissor{};
        bool color_unused{};
        u32 rows_from_top{};
        u32 own_pixel{};
        u64 flat_tables{};
    };
    StandInDraw stand_in_draw{};
    /// The stand-in's configuration for a fragment shader, by that shader's id: worked out
    /// once. Not known: the stand-in cannot draw what that shader draws.
    struct StandInEntry {
        bool known{};
        u32 variant{};
        StandInConfig config{};
    };
    std::unordered_map<u64, StandInEntry> stand_in_configs;
    Pica::Shader::Profile stand_in_profile{};
    /// As the buffer set of every draw, with the fragment stage's block as long as the
    /// stand-in reads it (StandInUniformData)
    vk::DescriptorSet stand_in_buffer_set{};
    u32 uniform_size_aligned_stand_in{};
    /// The (attachments, rate, wide) keys whose stand-in pipeline parts have been warmed in
    /// the current shader cache
    std::unordered_set<u64> stand_in_warmed;
    /// The shader cache the stand-in's pipeline parts were asked for in
    const void* stand_in_warmed_for{};
    /// For the log: draws drawn with the stand-in, draws left out because its pipeline was
    /// not there either, and draws it does not know, since the last line
    u32 stand_in_draws{};
    u32 stand_in_not_ready{};
    u32 stand_in_not_known{};
    u64 stand_in_logged_frame{};
    /// A draw can be left out for its vertex stage too: the source of its vertex shader is still
    /// being written, or the driver is not done with that stage, which the stand-in's pipeline
    /// needs as much as the draw's own. Such a draw has its vertices shaded on the CPU for
    /// those frames and is drawn with the pass-through vertex shader and the stand-in, within a
    /// per-frame CPU-time budget (8 ms, keeping fast CPUs covering cold bursts like Kirby: Planet
    /// Robobot frames 8-17 while protecting frame pacing on slower CPUs) and a 32,000-vertex
    /// ceiling so a single huge mesh never stalls a frame.
    static constexpr u32 STAND_IN_CPU_VERTICES_A_FRAME = 32000;
    static constexpr double STAND_IN_CPU_MS_A_FRAME = 8.0;
    /// Vertices shaded on the CPU that way in the frame so far, and draws since the last line of
    /// the log
    u32 stand_in_cpu_vertices{};
    u32 stand_in_cpu_draws{};
    /// For the log, since its last line: such draws and their vertices, the time each took from
    /// being handed over for shading to the next of its batch or to the batch's drawing (the
    /// shading), the longest of those, the most of one frame, the batches not drawn for want of
    /// their pipeline, and the time of drawing the triangles
    std::chrono::steady_clock::time_point stand_in_cpu_started{};
    u32 stand_in_cpu_taken{};
    u32 stand_in_cpu_logged_vertices{};
    u32 stand_in_cpu_not_drawn{};
    double stand_in_cpu_shading_ms{};
    double stand_in_cpu_longest_ms{};
    double stand_in_cpu_frame_ms{};
    double stand_in_cpu_worst_frame_ms{};
    double stand_in_cpu_drawing_ms{};
    /// The shading of the draw last taken ends here
    void EndStandInCpuShading();
    /// The triangles being gathered are of such a draw: they are drawn with the draw's own
    /// pipeline or the stand-in's if one is there at once, and left out if not, never waited
    /// for
    bool stand_in_cpu_draw{};

    /// The pipeline of the draw being put together with the stand-in in the place of its
    /// fragment shader, if the stand-in knows the draw and that pipeline is there at once;
    /// `info` and `bindings` are then what the draw is recorded with. The stand-in stays
    /// the fragment shader chosen; the caller puts back `own` when the draw is recorded.
    GraphicsPipeline* FindStandIn(PipelineInfo& info, PipelineCache::Bindings& bindings,
                                  PipelineCache::ChosenShader& own);
    /// What the stand-in reads for the draw being put together, shaded at `rate`; nothing if it
    /// does not know the draw
    StandInEntry* StandInEntryOfDraw(u32 rate);
    /// Whether a draw of so many vertices that is about to be left out for its vertex stage is
    /// shaded on the CPU instead (stand_in_cpu_draw is then set, and the caller has the draw
    /// shaded here): its triangles are drawn by its own fragment shader with the pass-through
    /// vertex shader, or by the stand-in where that is in use. Without the stand-in only if the
    /// first of those pipelines is there now (OwnPipelineForCpuVertices).
    bool StandInOnCpu(u32 vertices);
    /// Whether the pipeline of the draw being put together with the pass-through vertex shader
    /// in the place of its own, what its triangles are drawn with when they are shaded on the
    /// CPU, is there now. If not, its build is begun.
    bool OwnPipelineForCpuVertices();
    /// How coarsely the draw being put together is shaded if the stand-in draws it: by the
    /// scale and the samples of its target (StandInShaderId)
    u32 StandInRateOfDraw() const;
    /// Has the parts of pipelines with the stand-in built for the current target's attachments,
    /// shading rate, and wide-screen pass-through VS, in the shader cache now in use.
    void WarmStandIn(u32 rate, bool wide);
    /// Before a draw may be drawn with the stand-in: has WarmStandIn done where it is due, for
    /// the rate the draw would have
    void RefreshStandIn();
    /// The draw being put together has a vertex shader whose source a worker is still writing
    /// (SetupVertexShader): it has no pipeline to draw with yet
    bool vs_pending{false};
    /// A checking aid, see Common::TraceMarkers::VertexSourcesPendingByTurns: whether the draw
    /// being put together is to be treated as one whose vertex shader's source is being written
    bool PendingByTurn() const;
    /// With the property debug.azahar.left_out set, a line of the log for every draw that is not
    /// drawn with its own pipeline for the host's vertex shading: what it waits for and what is
    /// done with it, and a line for the triangles of such draws shaded on the CPU when they are
    /// drawn (or not)
    static bool WaitingDrawsLogged();
    void LogWaitingDraw(const char* waits_for, const char* outcome);
    /// The triangles being gathered are of such draws (for the log)
    bool waiting_cpu_batch{};
    /// Whether the draw being put together was recorded or held for recording (Draw): one that
    /// was not has left its target as it was
    bool draw_recorded{};

    /// Guest render target attachment retention and redrawn-target tracking (vk_draw_reuse_policy.h).
    BoundTarget bound_target{};
    std::unordered_map<PAddr, TargetUse> target_use;
    u64 frame_count{1};
    u64 target_use_frame{};
    bool target_redrawn{};

    /// Whether a draw of two triangles at the most has to wait for its pipeline: leaving
    /// it out until the pipeline is built would show, or last
    bool SmallDrawMustShow(bool is_indexed);
    /// The rectangle of its target, in the target's pixels, that the draw about to be made
    /// can write to: the box around its triangles where they are few, with a console pixel to
    /// spare, and the rectangle the draw is confined to otherwise
    Common::Rectangle<u32> WrittenBy(bool accelerate, bool is_indexed,
                                     const Common::Rectangle<u32>& draw_rect,
                                     const VideoCore::ViewportInfo& viewport,
                                     Common::ResolutionScale res_scale);
    /// The render area granularity of the device's render passes (DrawAsDepthClear), asked for
    /// once
    vk::Extent2D render_area_granularity{};

    /// What the draws of a command list left in an area of its target, kept to be put back
    /// when the list comes again unchanged (CaptureListResult): images of the area's size, not
    /// surfaces of the cache
    struct KeptListResult {
        std::unique_ptr<Surface> color;
        std::unique_ptr<Surface> depth;
    };
    /// One for each record of Pica::PicaCore's ListRepeat
    std::array<KeptListResult, 64> kept_list_results;
    /// Kept images let go of or replaced, destroyed once the GPU is past the commands that
    /// may use them (as the cache does with its surfaces)
    std::vector<std::pair<std::unique_ptr<Surface>, u64>> retired_list_images;
    void RetireListImage(std::unique_ptr<Surface>& image);
    /// What is kept of lists stays within a budget: at a high resolution scale one screen and
    /// its depth are tens of MiB
    static constexpr u64 KEPT_LIST_BUDGET = 96 * 1024 * 1024;
    /// The bytes kept with an image of `rect` under `slot` in place of what is there
    u64 KeptListBytes(u32 slot, const Common::Rectangle<u32>& rect, bool depth) const;
    /// What the draws left, copied for VerifyListResult
    std::unique_ptr<Surface> verify_image;
    /// Reasons a list's result could not be kept that were told (a bit each)
    u32 capture_failures_told{};
    /// That a backdrop depth-reset draw came was written to the log
    bool depth_reset_told{};
    /// The frame a draw last tested the stencil in, 0 for none yet. A game that does not test
    /// it has no use for what the stencil bits of its depth buffer hold.
    u64 stencil_tested_frame{};
    static constexpr u64 STENCIL_FORGOTTEN_AFTER = 600;

public:
    /// The lighting table lookups of the lit draws, each counted with the pixels of its draw's
    /// rectangle: all of them, those into a table that holds one value (flat), and those that
    /// a flat table of zeros makes needless (its own and those of the term it zeroes)
    struct LightingLookups {
        u32 lit_draws{};
        u64 lit_pixels{};
        u64 lookups{};
        u64 flat{};
        u64 needless{};
        std::array<u64, 8> by_table{}; // D0, D1, SP, FR, RB, RG, RR, DA
        std::array<u64, 8> flat_by_table{};
        std::array<u64, 8> by_input{}; // NH, VH, NV, LN, SP, CP, -, distance
        u64 repeated{};                // looked up by normal and view for an earlier light
        /// By how many straight pieces the table is made of (1 to 3; 0 for more, a curve):
        /// what arithmetic could stand in for
        std::array<u64, 4> by_pieces{};
    };
    LightingLookups TakeLightingLookups() {
        return std::exchange(lighting_lookups, {});
    }

    /// The GPU's time for passes that were finished, as RenderManager gives it: for deciding
    /// where depth is drawn first (DepthFirst). On the thread that draws.
    void NotePassTime(const GpuPassMeter::Sum& sum);

    /// Measuring: where the fragment shader changes, which parts of its key differ from the one
    /// before (framebuffer, texture bits, single-level units, rows from the top, borders and
    /// wraps, combiner stages, lighting, lights, lights' zero terms, procedural texture, level
    /// of detail), and how often each is the only one
    struct FragmentShaderChanges {
        static constexpr u32 PARTS = 11;
        u32 changes{};
        std::array<u32, PARTS> differs{};
        std::array<u32, PARTS> only{};
    };
    FragmentShaderChanges TakeFragmentShaderChanges() {
        return std::exchange(fs_changes, {});
    }

private:
    void CountLightingLookups(u64 pixels);
    void NoteFragmentShaderChange(const Pica::Shader::FSConfig& fs);
    FragmentShaderChanges fs_changes{};
    u64 census_fs_hash{};
    std::optional<Pica::Shader::FSConfig> census_fs_previous;
    LightingLookups lighting_lookups{};
    /// Per lighting table: its one value if all its entries hold it with no slope, else -1
    std::array<s32, 24> lut_flat_value{};
    /// Per lighting table, for the census: the straight pieces it is made of, 0 for over three
    std::array<u8, 24> lut_pieces{};
    /// The tables that hold 0, and those that hold 1, so: a bit for each
    u32 lut_flat_zero{};
    u32 lut_flat_one{};
};

} // namespace Vulkan
