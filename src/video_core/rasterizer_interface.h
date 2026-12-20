// Copyright 2015-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <optional>
#include <utility>
#include "common/common_types.h"
#include "common/math_util.h"

namespace Pica {
struct OutputVertex;
}

namespace Pica {
struct DisplayTransferConfig;
struct MemoryFillConfig;
} // namespace Pica

namespace VideoCore {

class FrameLiveness;

enum class LoadCallbackStage {
    Prepare,
    Preload,
    Decompile,
    Build,
    Complete,
};
using DiskResourceLoadCallback =
    std::function<void(LoadCallbackStage, std::size_t, std::size_t, const std::string&)>;

/// Where the texels lie that a draw can take from each of its texture units: a box in texels of
/// the unit's texture as the game sized it, x along its width and y along its rows. Known only
/// for a draw whose texture coordinates all lie within the texture.
struct DrawTexelBounds {
    std::array<bool, 3> known{};
    std::array<float, 3> x0{};
    std::array<float, 3> y0{};
    std::array<float, 3> x1{};
    std::array<float, 3> y1{};
};

/// Immutable per-draw heuristic hints computed on the stack by PicaCore::DrawArrays and passed
/// directly into AccelerateDrawBatch / DrawTriangles (zero per-draw virtual setter overhead,
/// impossible to leak stale hints across draws).
struct DrawHints {
    bool overwrites_color{};
    bool overwrites_depth{};
    bool resets_depth{};
    u32 own_pixel_units{};
    u32 texel_step_units{};
    bool native_blur_target{};
    bool subpixel_all_culled{};
    u64 subpixel_cull_mask{};
    std::optional<std::array<u8, 4>> vertex_colour;
    std::optional<float> vertex_depth;
    const DrawTexelBounds* texel_bounds{};
};

class RasterizerInterface {
public:
    virtual ~RasterizerInterface() = default;

    /// Queues the primitive formed by the given vertices for rendering
    virtual void AddTriangle(const Pica::OutputVertex& v0, const Pica::OutputVertex& v1,
                             const Pica::OutputVertex& v2) = 0;

    /// Draw the current batch of triangles
    virtual void DrawTriangles() = 0;

    /// Draw the current batch of triangles with immutable per-draw hints
    virtual void DrawTriangles([[maybe_unused]] const DrawHints& hints) {
        DrawTriangles();
    }

    /// Notify rasterizer that all caches should be flushed to 3DS memory
    virtual void FlushAll() = 0;

    /// Notify rasterizer that any caches of the specified region should be flushed to 3DS memory
    virtual void FlushRegion(PAddr addr, u32 size) = 0;

    /// For checking (VideoCore::RuleVerify): the same, without it counting as the game reading
    /// the region, which a rasterizer may keep books of
    virtual void WriteBackForCheck(PAddr addr, u32 size) {
        FlushRegion(addr, size);
    }

    /// Notify rasterizer that any caches of the specified region should be invalidated
    virtual void InvalidateRegion(PAddr addr, u32 size) = 0;

    /// Notify rasterizer that any caches of the specified region should be flushed to 3DS memory
    /// and invalidated
    virtual void FlushAndInvalidateRegion(PAddr addr, u32 size) = 0;

    /// Removes as much state as possible from the rasterizer in preparation for a save/load state
    virtual void ClearAll(bool flush) = 0;

    /// Returns true if the rasterizer is currently rendering above native 1x resolution.
    [[nodiscard]] virtual bool IsUpscaled() const {
        return false;
    }

    /// Resets learned renderer heuristics (depth-first trials, target-use history, draw sites)
    /// when loading state, switching titles, or recreating the renderer (Phase 2 A-2).
    virtual void ResetHeuristics() {}

    /// Binds the active FrameLiveness instance so FlushRegion reports guest reads without globals.
    virtual void SetFrameLiveness(FrameLiveness*) {}

    /// A command is done, and the copies of memory it was decoded from are about to go: forgets
    /// what was taken from them that the game has changed in the meantime
    virtual void InvalidateOutdatedUploads() {}

    /// Hands what has been drawn so far to the host GPU, for it to start on, where the
    /// rasterizer would otherwise keep it until the frame is composed
    virtual void SubmitPendingWork() {}

    /// Attempt to use a faster method to perform a display transfer with is_texture_copy = 0
    virtual bool AccelerateDisplayTransfer(const Pica::DisplayTransferConfig&) {
        return false;
    }

    /// Attempt to use a faster method to perform a display transfer with is_texture_copy = 1
    virtual bool AccelerateTextureCopy(const Pica::DisplayTransferConfig&) {
        return false;
    }

    /// Attempt to use a faster method to fill a region
    virtual bool AccelerateFill(const Pica::MemoryFillConfig&) {
        return false;
    }

    /// Attempt to draw using hardware shaders
    virtual bool AccelerateDrawBatch([[maybe_unused]] bool is_indexed) {
        return false;
    }

    /// Attempt to draw using hardware shaders with immutable per-draw hints
    virtual bool AccelerateDrawBatch(bool is_indexed, [[maybe_unused]] const DrawHints& hints) {
        return AccelerateDrawBatch(is_indexed);
    }

    /// Whether to be told of draws that give every pixel of their viewport a new depth
    /// (DrawHints::resets_depth): finding that out shades a mesh's vertices on the CPU.
    virtual bool WantsDepthResets([[maybe_unused]] bool stencil_too) const {
        return false;
    }

    /// The guest memory, from the first address up to the second, of a render target that the
    /// renderer does not have in one piece: parts of it are still to be fetched from elsewhere,
    /// which a draw that samples the target makes it do. Both zero if there is none.
    virtual std::pair<PAddr, PAddr> MemoryWithPartsLeftBehind() const {
        return {0, 0};
    }

    /// Whether the renderer holds a picture of the stretch newer than the guest memory: one the
    /// GPU drew or copied there, which has not been written back for the game to read
    virtual bool HoldsNewer([[maybe_unused]] PAddr addr, [[maybe_unused]] u32 size) const {
        return false;
    }

    /// A draw that AccelerateDrawBatch took and did not draw, because what it is drawn with was
    /// still being built in the background: why (1 its pipeline, 2 its vertex shader's source),
    /// a number for the pipeline it asked for, and the frame. For the log of what is missing
    /// from the picture meanwhile (profiling builds).
    struct LeftOutDraw {
        u32 why{};
        u64 pipeline{};
        u64 frame{};
    };
    /// The draw AccelerateDrawBatch was last called for, if it was left out like that. Asked
    /// once after each call.
    virtual bool TakeLeftOutDraw([[maybe_unused]] LeftOutDraw& draw) {
        return false;
    }

    /// How many draws the renderer was given so far and did not draw: left out while their
    /// pipeline or the source of their vertex shader was made in the background, or shaded on
    /// the CPU for that and then without a pipeline to be drawn with. While it counts up, a
    /// target does not hold all that the draws into it tell (Pica::PicaCore keeps no result of
    /// a command list's run in which it did).
    virtual u64 DrawsNotDrawn() const {
        return 0;
    }

    /// Whether the two below do anything: a command list sent again unchanged then need not
    /// be drawn again (Pica::PicaCore::ProcessCmdList)
    virtual bool KeepsListResults() const {
        return false;
    }
    /// Keeps under `slot` the colour and, with `depth`, the depth and stencil that the draws
    /// left in `area` of the target the registers name now. `area` is in the terms of the
    /// viewport (Pica::RasterizerRegs::GetViewportRect).
    virtual bool CaptureListResult([[maybe_unused]] u32 slot,
                                   [[maybe_unused]] const Common::Rectangle<s32>& area,
                                   [[maybe_unused]] bool depth) {
        return false;
    }
    /// Puts what was kept under `slot` back into `area` of the target the registers name now,
    /// as the draws would have left it there, and has the target count as drawn to there.
    /// False if it cannot (the target is no longer of that size or format).
    virtual bool RestoreListResult([[maybe_unused]] u32 slot,
                                   [[maybe_unused]] const Common::Rectangle<s32>& area,
                                   [[maybe_unused]] bool depth) {
        return false;
    }
    /// Lets go of what is kept under `slot`
    virtual void ReleaseListResult([[maybe_unused]] u32 slot) {}
    /// Whether what CaptureListResult would keep under `slot` fits the memory set aside for it
    virtual bool ListResultFits([[maybe_unused]] u32 slot,
                                [[maybe_unused]] const Common::Rectangle<s32>& area,
                                [[maybe_unused]] bool depth) {
        return true;
    }
    /// For checking: how many pixels of the colour in `area` of the target differ from what is
    /// kept under `slot`, ~0 if they cannot be compared. Waits for the GPU.
    virtual u32 VerifyListResult([[maybe_unused]] u32 slot,
                                 [[maybe_unused]] const Common::Rectangle<s32>& area) {
        return ~0u;
    }

    virtual void LoadDefaultDiskResources(
        [[maybe_unused]] const std::atomic_bool& stop_loading,
        [[maybe_unused]] const DiskResourceLoadCallback& callback) {}

    virtual void SwitchDiskResources([[maybe_unused]] u64 title_id) {}

#ifdef ENABLE_FREECAM
    virtual void SetFreeCam([[maybe_unused]] const std::array<f32, 16>& matrix,
                            [[maybe_unused]] bool skip_2d) {}
#endif

    /// Returns true when the emulator crashed the last time it loaded the disk resources of the
    /// title, so loading them again may crash it again.
    virtual bool DiskResourcesLoadCrashed([[maybe_unused]] u64 title_id) {
        return false;
    }

    static void SetSwitchDiskResourcesCallback(const DiskResourceLoadCallback& callback) {
        switch_disk_resources_callback = callback;
    }

    void SetAccurateMul(bool accurate_mul_) {
        accurate_mul = accurate_mul_;
    }

protected:
    bool accurate_mul = false;

    // Rasterizer gets destroyed on reboot, so make the callback
    // static until a better solution is found.
    static DiskResourceLoadCallback switch_disk_resources_callback;
};
} // namespace VideoCore
