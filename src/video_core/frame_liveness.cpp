// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <tuple>
#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/settings.h"
#include "common/trace_markers.h"
#include "video_core/frame_liveness.h"
#include "video_core/gpu.h"
#include "video_core/gpu_impl.h"
#include "video_core/pica/texture_usage_policy.h"
#include "video_core/pica_types.h"
#include "video_core/rasterizer_cache/utils.h"

namespace VideoCore {

namespace {

/// A frame with more steps than this is not looked at
constexpr std::size_t MAX_STEPS = 4096;
/// Cap on distinct display-target addresses retained in FrameLiveness's shown-places table.
constexpr std::size_t MAX_SHOWN_PLACES = 16;
/// Times the same copy, transfer or fill is told apart between two images put up for display
constexpr u32 MAX_OCCURRENCES = 255;

constexpr u64 Mix(u64 hash, u64 value) {
    return LivenessGraphSolver::MixHash(hash, value);
}

/// Bits a pixel of a texture takes
u32 TextureBitsPerPixel(Pica::TexturingRegs::TextureFormat format) {
    using Format = Pica::TexturingRegs::TextureFormat;
    switch (format) {
    case Format::RGB8:
        return 24;
    case Format::RGB5A1:
    case Format::RGB565:
    case Format::RGBA4:
    case Format::IA8:
    case Format::RG8:
        return 16;
    case Format::I8:
    case Format::A8:
    case Format::IA4:
    case Format::ETC1A4:
        return 8;
    case Format::I4:
    case Format::A4:
    case Format::ETC1:
        return 4;
    default:
        // RGBA8, and the most there can be for a format that is not known
        return 32;
    }
}

} // Anonymous namespace

FrameLiveness::FrameLiveness(GPU& gpu_) : gpu{gpu_} {}

FrameLiveness::~FrameLiveness() = default;

void FrameLiveness::UpdateActive() {
    // Only with one eye on display is there an image nobody sees for certain. The setting is
    // the one that used to leave out the right eye by the order things are rendered in.
    // When Run-Ahead is enabled, keep FrameLiveness active to feed RunAheadGpuSkipPolicy even if
    // right-eye omission is disabled or stereoscopic 3D is active.
    const bool stereo_shown =
        Settings::values.render_3d.GetValue() != Settings::StereoRenderOption::Off &&
        Settings::values.render_3d_which_display.GetValue() != Settings::StereoWhichDisplay::None;
    const bool prev_run_ahead = run_ahead_active;
    right_eye_active =
        allowed && Settings::values.disable_right_eye_render.GetValue() && !stereo_shown;
    run_ahead_active = Settings::values.run_ahead_frames.GetValue() > 0;
    const bool wanted = right_eye_active || run_ahead_active;
    if (wanted != active) {
        active = wanted;
        Forget();
    } else if (prev_run_ahead && !run_ahead_active) {
        ResetRunAheadSkip();
    }
}

void FrameLiveness::SetRunAheadSuppressed(bool suppressed) noexcept {
    if (run_ahead_suppressed != suppressed) {
        run_ahead_suppressed = suppressed;
        events++;
    }
}

void FrameLiveness::ResetRunAheadSkip() {
    replay_stale.Clear();
    replay_stale_before.Clear();
    just_left_out_replay = false;
    swapped_top_this_vblank = false;
    run_ahead_skip_policy.Reset();
    skip_suppressed_handover.store(false, std::memory_order_release);
}

void FrameLiveness::Forget() {
    current.clear();
    previous.clear();
#ifdef CITRA_ENABLE_TRACE_MARKERS
    current_left.clear();
    previous_left.clear();
#endif
    too_many_steps = false;
    anchor = 0;
    stretch = 0;
    stretch_began_in_frame = false;
    occurrences.clear();
    trust_policy.Forget();
    written.Clear();
    written_coarse.fill(0);
    stale.Clear();
    ResetRunAheadSkip();
    shown_places.clear();
    unseen_places.clear();
    column_use_tracker.Clear();
    depth_use_tracker.Clear();
    events++;
    draw_memo = DrawMemo{};
    solver.Reset();
    previous_hash = 0;
    seen.fill(0);
    left_out.fill(0);
    kept_for_later.fill(0);
}

bool FrameLiveness::IsShown(const MemoryRange& range) const {
    return !range.Empty() && std::ranges::any_of(shown_places, [&range](const ShownPlace& place) {
        return place.range.Overlaps(range);
    });
}

bool FrameLiveness::IsImage(Kind kind, const MemoryRange& range) const {
    if (range.Empty() || kind == Kind::Draw) {
        return false;
    }
    // A game need not say where the image of the other eye goes while it is not asked for
    if (kind == Kind::Transfer && std::ranges::any_of(shown_places, [&range](const auto& place) {
            return place.range.end - place.range.start == range.end - range.start;
        })) {
        return true;
    }
    return std::ranges::any_of(
        unseen_places, [&range](const ShownPlace& place) { return place.range.Overlaps(range); });
}

void FrameLiveness::AddRead(Step& step, const MemoryRange& range) const {
    AddRead(step, range, Link{});
}

void FrameLiveness::AddRead(Step& step, const MemoryRange& range, const Link& link) const {
    // Memory the GPU never wrote holds what the game put there, which is always as it should
    if (range.Empty() || !WrittenIntersects(range)) {
        return;
    }
    ASSERT(step.reads.size() < step.reads.capacity());
    step.reads.push_back(range);
    step.links.push_back(link);
}

bool FrameLiveness::FollowsRowsOfTransfers() {
    return true;
}

u64 FrameLiveness::NextOccurrence(u64 base) {
    const auto name = [this, base](u32 count) {
        return counts_from_display ? Mix(Mix(base, count), stretch) : Mix(base, count);
    };
    for (auto& [key, count] : occurrences) {
        if (key == base) {
            // Past this many they are no longer told apart, and count as needed if one of them is
            count = std::min(count + 1, MAX_OCCURRENCES);
            return name(count);
        }
    }
    occurrences.emplace_back(base, 0);
    return name(0);
}

void FrameLiveness::BeginStretch(u64 base) {
    if (!counts_from_display) {
        return;
    }
    stretch = base;
    stretch_began_in_frame = true;
    occurrences.clear();
}

bool FrameLiveness::MayReplaceTarget(const Pica::RegsInternal& regs) const {
    if (!active) {
        return false;
    }
    using Pica::FramebufferRegs;
    const auto& framebuffer = regs.framebuffer.framebuffer;
    const auto& merger = regs.framebuffer.output_merger;

    // Two triangles at the most. Whether they face the way that is drawn is looked at with
    // their vertices, by the caller.
    if (regs.pipeline.num_vertices > 6) {
        return false;
    }
    // No pixel is kept from being written
    if (merger.alpha_test.enable || merger.depth_test_enable || merger.stencil_test.enable ||
        merger.fragment_operation_mode != FramebufferRegs::FragmentOperationMode::Default) {
        return false;
    }
    // All of each pixel is written, and nothing of what it held goes into the result
    if (framebuffer.allow_color_write == 0 || !merger.red_enable || !merger.green_enable ||
        !merger.blue_enable || !merger.alpha_enable) {
        return false;
    }
    if (merger.alphablend_enable) {
        const auto& blending = merger.alpha_blending;
        if (blending.factor_source_rgb != FramebufferRegs::BlendFactor::One ||
            blending.factor_source_a != FramebufferRegs::BlendFactor::One ||
            blending.factor_dest_rgb != FramebufferRegs::BlendFactor::Zero ||
            blending.factor_dest_a != FramebufferRegs::BlendFactor::Zero ||
            blending.blend_equation_rgb != FramebufferRegs::BlendEquation::Add ||
            blending.blend_equation_a != FramebufferRegs::BlendEquation::Add) {
            return false;
        }
    } else if (merger.logic_op != FramebufferRegs::LogicOp::Copy) {
        return false;
    }
    // The viewport is all of the target
    const auto& rasterizer = regs.rasterizer;
    if (rasterizer.scissor_test.mode != Pica::RasterizerRegs::ScissorMode::Disabled ||
        rasterizer.viewport_corner.x > 0 || rasterizer.viewport_corner.y > 0) {
        return false;
    }
    const f32 width = Pica::f24::FromRaw(rasterizer.viewport_size_x).ToFloat32() * 2.f;
    const f32 height = Pica::f24::FromRaw(rasterizer.viewport_size_y).ToFloat32() * 2.f;
    return static_cast<f32>(rasterizer.viewport_corner.x) + width >=
               static_cast<f32>(framebuffer.GetWidth()) &&
           static_cast<f32>(rasterizer.viewport_corner.y) + height >=
               static_cast<f32>(framebuffer.GetHeight());
}

bool FrameLiveness::WantsTextureRows(const Pica::RegsInternal& regs) const {
    using Pica::TexturingRegs;
    if (!active || regs.pipeline.num_vertices > 6) {
        return false;
    }
    const u32 sampled_units = Pica::TextureUsagePolicy::SampledUnits(regs);
    if (sampled_units == 0) {
        return false;
    }
    const auto textures = regs.texturing.GetTextures();
    for (std::size_t unit = 0; unit < textures.size(); unit++) {
        const auto& texture = textures[unit];
        if (((sampled_units >> unit) & 1u) == 0 || texture.config.lod.max_level != 0 ||
            (unit == 0 && texture.config.type.Value() != TexturingRegs::TextureConfig::Texture2D)) {
            continue;
        }
        const PAddr address = texture.config.GetPhysicalAddress();
        const u32 size =
            texture.config.width * texture.config.height * TextureBitsPerPixel(texture.format) / 8;
        if (WrittenIntersects(MemoryRange{address, address + size})) {
            return true;
        }
    }
    return false;
}

void FrameLiveness::NoteWritten(const MemoryRange& range) {
    if (range.Empty()) {
        return;
    }
    written.Add(range);
    const u32 last = (range.end - 1) >> COARSE_SHIFT;
    for (u32 piece = range.start >> COARSE_SHIFT; piece <= last; piece++) {
        written_coarse[piece >> 6] |= u64{1} << (piece & 63);
    }
}

bool FrameLiveness::WrittenNear(PAddr start, PAddr end) const {
    if (start >= end) {
        return false;
    }
    const u32 last = (end - 1) >> COARSE_SHIFT;
    for (u32 piece = start >> COARSE_SHIFT; piece <= last; piece++) {
        if ((written_coarse[piece >> 6] >> (piece & 63)) & 1) {
            return true;
        }
    }
    return false;
}

bool FrameLiveness::SamplesWritten(const Pica::RegsInternal& regs) const {
    // The same textures, places and sizes as ShouldAllowDraw enters as reads
    using Pica::TexturingRegs;
    const auto& texturing = regs.texturing;
    const auto samples = [&](bool enabled, const TexturingRegs::TextureConfig& config,
                             TexturingRegs::TextureFormat format, bool first_unit) {
        if (!enabled) {
            return false;
        }
        const auto type =
            first_unit ? config.type.Value() : TexturingRegs::TextureConfig::Texture2D;
        if (type == TexturingRegs::TextureConfig::Disabled) {
            return false;
        }
        const u32 size = TextureByteSize(config.width, config.height, TextureBitsPerPixel(format),
                                         config.lod.max_level);
        if (type == TexturingRegs::TextureConfig::TextureCube ||
            type == TexturingRegs::TextureConfig::ShadowCube) {
            for (u32 face = 0; face < 6; face++) {
                const PAddr address =
                    texturing.GetCubePhysicalAddress(static_cast<TexturingRegs::CubeFace>(face));
                if (WrittenIntersects(MemoryRange{address, address + size})) {
                    return true;
                }
            }
            return false;
        }
        const PAddr address = config.GetPhysicalAddress();
        return WrittenIntersects(MemoryRange{address, address + size});
    };
    const u32 sampled_units = Pica::TextureUsagePolicy::SampledUnits(regs);
    if (sampled_units == 0) {
        return false;
    }
    return samples((sampled_units & (1u << 0)) != 0, texturing.texture0, texturing.texture0_format,
                   true) ||
           samples((sampled_units & (1u << 1)) != 0, texturing.texture1, texturing.texture1_format,
                   false) ||
           samples((sampled_units & (1u << 2)) != 0, texturing.texture2, texturing.texture2_format,
                   false);
}

FrameLiveness::DrawSignature FrameLiveness::SignatureOf(const Pica::RegsInternal& regs,
                                                        bool replaces_target, bool may_leave_out,
                                                        bool overwrites_colour,
                                                        bool overwrites_depth,
                                                        bool overwrites_stencil, bool by_rows) {
    // Everything ShouldAllowDraw reads that is not a texture. What is read there and missing
    // here would make two different draws one: the comparison that is made now and then (see
    // there) is what would show it.
    const auto& framebuffer = regs.framebuffer.framebuffer;
    const auto& merger = regs.framebuffer.output_merger;
    const auto& rasterizer = regs.rasterizer;
    DrawSignature signature;
    signature.colour = framebuffer.GetColorBufferPhysicalAddress();
    signature.depth = framebuffer.GetDepthBufferPhysicalAddress();
    signature.width = framebuffer.GetWidth();
    signature.height = framebuffer.GetHeight();
    signature.formats = (static_cast<u32>(framebuffer.color_format.Value()) << 8) |
                        static_cast<u32>(framebuffer.depth_format.Value());
    signature.viewport_corner_y = rasterizer.viewport_corner.y;
    signature.viewport_size_y = rasterizer.viewport_size_y;
    signature.scissor = (static_cast<u32>(rasterizer.scissor_test.mode.Value()) << 20) |
                        (rasterizer.scissor_test.y1 << 10) | rasterizer.scissor_test.y2;
    signature.flags = (framebuffer.allow_color_write != 0 ? 1u : 0u) |
                      (framebuffer.allow_depth_stencil_write != 0 ? 2u : 0u) |
                      (regs.framebuffer.IsShadowRendering() ? 4u : 0u) |
                      (merger.stencil_test.enable ? 8u : 0u) | (merger.red_enable ? 16u : 0u) |
                      (merger.green_enable ? 32u : 0u) | (merger.blue_enable ? 64u : 0u) |
                      (merger.alpha_enable ? 128u : 0u) | (merger.depth_write_enable ? 256u : 0u) |
                      (merger.depth_test_enable ? 512u : 0u) | (replaces_target ? 1024u : 0u) |
                      (may_leave_out ? 2048u : 0u) | (overwrites_colour ? 4096u : 0u) |
                      (overwrites_depth ? 8192u : 0u) | (by_rows ? 16384u : 0u) |
                      (overwrites_stencil ? 32768u : 0u);
    return signature;
}

void FrameLiveness::OnDone() {
    if (!active || (!just_left_out && !just_left_out_replay) || too_many_steps || current.empty()) {
        return;
    }
    if (just_left_out) {
        just_left_out = false;
        stale = stale_before;
    }
    if (just_left_out_replay) {
        just_left_out_replay = false;
        replay_stale = replay_stale_before;
    }
    last_carried_out = true;
    CarryOut(current.back());
}

Vote FrameLiveness::OnDraw(DrawFacts& facts) {
    just_left_out = false;
    just_left_out_replay = false;
    if (!active) {
        return Vote::Carry;
    }
    const Pica::RegsInternal& regs = facts.Regs();
    const bool shared_depth = NoteDepthUse(regs);
    NoteColumns(regs);
    if (facts.IsImmediate()) {
        // Its vertices are with the rasterizer already: carried out in any case
        ShouldAllowDraw(regs, false, false);
        return Vote::Carry;
    }
    // What the registers alone tell is asked first: whether the triangles cover the viewport
    // has their vertices shaded. Of a mesh that costs a few tenths of a millisecond, and has
    // made a difference only where two colour buffers take turns with one depth buffer, the
    // two eyes of a game, and a backdrop resets the depth before each: asked there only.
    // (Kirby: Planet Robobot draws its flat layers as meshes of a few hundred vertices with
    // the depth test off, twice a frame, for one eye.)
    const bool may_ask = !facts.CoverTestIsCostly() || shared_depth || facts.MayOverwriteColour();
    const auto covers = [&] { return may_ask && facts.CoversViewport(); };
    const bool replaces_target = MayReplaceTarget(regs) && covers();
    DrawTextureRows texture_rows;
    const bool rows_known = WantsTextureRows(regs) && facts.TextureRows(texture_rows);
    // A draw that covers its viewport writes every pixel of the rows it is confined to if
    // the viewport is as wide as the target, or as what is in use of it
    const bool overwrites_colour =
        facts.MayOverwriteColour() &&
        (facts.ViewportSpansTarget() || ViewportSpansColumnsInUse(regs)) && covers();
    // Depth and stencil are tracked as separate layouts (MemoryLayout::Depth and
    // MemoryLayout::Stencil) over the shared depth/stencil buffer. A draw that overwrites depth
    // values without touching stencil replaces only the Depth channel while preserving any live
    // Stencil (or raw Bytes/Texture) dependencies; a draw that overwrites both (or targets a
    // format without stencil) replaces the entire depth/stencil buffer.
    const bool depth_spans =
        facts.ViewportSpansTarget() || DepthViewportSpansColumnsInUse(regs);
    const bool overwrites_depth =
        (facts.MayOverwriteDepth() || facts.MayOverwriteDepthValues()) && depth_spans && covers();
    const bool overwrites_stencil = facts.MayOverwriteDepth() && depth_spans && covers();
#ifdef CITRA_ENABLE_TRACE_MARKERS
    // For the log of builds that say more: why a draw that gives every pixel it covers a new
    // depth is not taken to renew a depth buffer two targets share
    // (Only of a draw that was taken to renew it before, by its count of vertices)
    const u32 vertices = regs.pipeline.num_vertices;
    const bool renewed_before = std::ranges::find(renewers, vertices) != renewers.end();
    if (shared_depth && overwrites_depth && !renewed_before) {
        renewers[renewers_next++ % renewers.size()] = vertices;
    }
    if (shared_depth && !overwrites_depth && renewed_before &&
        facts.MayOverwriteDepthValues() && renews_told < 16) {
        renews_told++;
        LOG_INFO(HW_GPU,
                 "Unseen work: a draw of {} vertices that writes depth with the test at always "
                 "is not taken to renew the depth buffer at {:08X}: writes all of depth and "
                 "stencil {}, viewport spans the target {}, covers its viewport {}",
                 static_cast<u32>(regs.pipeline.num_vertices),
                 regs.framebuffer.framebuffer.GetDepthBufferPhysicalAddress(),
                 facts.MayOverwriteDepth(), facts.ViewportSpansTarget(), covers());
    }
#endif
    return ShouldAllowDraw(regs, replaces_target, true, rows_known ? &texture_rows : nullptr,
                           overwrites_colour, overwrites_depth, overwrites_stencil)
               ? Vote::Carry
               : Vote::Unseen;
}

void FrameLiveness::NoteColumns(const Pica::RegsInternal& regs) {
    const auto& framebuffer = regs.framebuffer.framebuffer;
    const auto& rasterizer = regs.rasterizer;
    const PAddr colour = framebuffer.GetColorBufferPhysicalAddress();
    f32 right = static_cast<f32>(rasterizer.viewport_corner.x) +
                Pica::f24::FromRaw(rasterizer.viewport_size_x).ToFloat32() * 2.f;
    if (rasterizer.scissor_test.mode == Pica::RasterizerRegs::ScissorMode::Include) {
        right = std::min(right, static_cast<f32>(rasterizer.scissor_test.x2) + 1.f);
    }
    const u32 width = framebuffer.GetWidth();
    const u32 columns =
        right > 0.f ? std::min(static_cast<u32>(std::min(std::ceil(right), 65535.f)), width) : 0;
    const auto& merger = regs.framebuffer.output_merger;
    const bool uses_depth =
        !regs.framebuffer.IsShadowRendering() &&
        (merger.depth_test_enable ||
         (framebuffer.allow_depth_stencil_write != 0 &&
          (merger.depth_write_enable ||
           (regs.framebuffer.HasStencil() && merger.stencil_test.enable))));
    const ColumnUseTracker::DrawKey draw{
        .colour = framebuffer.allow_color_write != 0 ? colour : 0,
        .depth = uses_depth ? framebuffer.GetDepthBufferPhysicalAddress() : 0,
        .size = (width << 16) | framebuffer.GetHeight(),
        .formats = (static_cast<u32>(framebuffer.color_format.Value()) << 8) |
                   static_cast<u32>(framebuffer.depth_format.Value()),
        .right = columns,
        .frame = frame,
    };
    const u32 pixels = width * framebuffer.GetHeight();
    MemoryRange depth_buffer{};
    if (draw.depth != 0) {
        const u32 bytes = Pica::FramebufferRegs::BytesPerDepthPixel(framebuffer.depth_format);
        depth_buffer = MemoryRange{draw.depth, draw.depth + pixels * bytes,
                                   MemoryLayout::Make(MemoryLayout::Depth, width, bytes * 8)};
    }
    MemoryRange colour_buffer{};
    if (draw.colour != 0) {
        const u32 bytes = Pica::FramebufferRegs::BytesPerColorPixel(framebuffer.color_format);
        colour_buffer = MemoryRange{colour, colour + pixels * bytes,
                                    MemoryLayout::Make(MemoryLayout::Colour, width, bytes * 8)};
    }
    column_use_tracker.NoteDraw(draw, colour_buffer, depth_buffer);
}

void FrameLiveness::NoteWholeWrite(const MemoryRange& range, PAddr but) {
    column_use_tracker.NoteWholeWrite(range, frame, but);
}

bool FrameLiveness::ViewportSpansColumnsInUse(const Pica::RegsInternal& regs) const {
    const auto& framebuffer = regs.framebuffer.framebuffer;
    const auto& rasterizer = regs.rasterizer;
    const PAddr colour = framebuffer.GetColorBufferPhysicalAddress();
    const u32 bytes = Pica::FramebufferRegs::BytesPerColorPixel(framebuffer.color_format);
    const u32 layout = MemoryLayout::Make(MemoryLayout::Colour, framebuffer.GetWidth(), bytes * 8);
    const f32 viewport_right = static_cast<f32>(rasterizer.viewport_corner.x) +
                               Pica::f24::FromRaw(rasterizer.viewport_size_x).ToFloat32() * 2.f;
    return column_use_tracker.ViewportSpansColumnsInUse(
        colour, layout, rasterizer.viewport_corner.x, viewport_right, frame);
}

bool FrameLiveness::DepthViewportSpansColumnsInUse(const Pica::RegsInternal& regs) const {
    const auto& framebuffer = regs.framebuffer.framebuffer;
    const auto& rasterizer = regs.rasterizer;
    const PAddr depth = framebuffer.GetDepthBufferPhysicalAddress();
    const u32 bytes = Pica::FramebufferRegs::BytesPerDepthPixel(framebuffer.depth_format);
    const u32 layout = MemoryLayout::Make(MemoryLayout::Depth, framebuffer.GetWidth(), bytes * 8);
    const f32 viewport_right = static_cast<f32>(rasterizer.viewport_corner.x) +
                               Pica::f24::FromRaw(rasterizer.viewport_size_x).ToFloat32() * 2.f;
    return column_use_tracker.ViewportSpansColumnsInUse(
        depth, layout, rasterizer.viewport_corner.x, viewport_right, frame);
}

bool FrameLiveness::NoteDepthUse(const Pica::RegsInternal& regs) {
    const auto& framebuffer = regs.framebuffer.framebuffer;
    return depth_use_tracker.NotePairing(framebuffer.GetDepthBufferPhysicalAddress(),
                                         framebuffer.GetColorBufferPhysicalAddress(), frame);
}

Vote FrameLiveness::OnFill(const FillFacts& facts) {
    return ShouldAllowFill(facts.config) ? Vote::Carry : Vote::Unseen;
}

Vote FrameLiveness::OnTransfer(const TransferFacts& facts) {
    return ShouldAllowTransfer(facts.config) ? Vote::Carry : Vote::Unseen;
}

void FrameLiveness::OnFrameEnd([[maybe_unused]] const FrameFacts& facts) {
    EndFrame();
}

bool FrameLiveness::ShouldAllowDraw(const Pica::RegsInternal& regs, bool replaces_target,
                                    bool may_leave_out, const DrawTextureRows* texture_rows,
                                    bool overwrites_colour, bool overwrites_depth,
                                    bool overwrites_stencil) {
    if (!active) {
        return true;
    }
    using Pica::FramebufferRegs;
    using Pica::TexturingRegs;
    const auto& framebuffer = regs.framebuffer.framebuffer;
    const auto& merger = regs.framebuffer.output_merger;
    const u32 width = framebuffer.GetWidth();
    const u32 height = framebuffer.GetHeight();
    const bool shadow = regs.framebuffer.IsShadowRendering();
    const bool stencil = regs.framebuffer.HasStencil() && merger.stencil_test.enable;
    constexpr bool by_rows = true;

    // The draw before once more, as far as anything here goes (see DrawMemo): the same answer
    const DrawSignature signature =
        SignatureOf(regs, replaces_target, may_leave_out, overwrites_colour, overwrites_depth,
                    overwrites_stencil, by_rows);
    const bool plain = !SamplesWritten(regs);
    draws_asked++;
    bool compare = false;
    if (plain && draw_memo.valid && draw_memo.events == events &&
        draw_memo.run_ahead_suppressed == run_ahead_suppressed &&
        draw_memo.signature == signature) {
        // One in 64 of them goes the long way all the same and is compared with the memo
        compare = (++memo_checks & 63) == 0;
        if (!compare) {
            draws_repeated++;
            seen[static_cast<std::size_t>(Kind::Draw)]++;
            if (!draw_memo.carried_out) {
                if (draw_memo.skipped_for_replay) {
                    run_ahead_skip_policy.NoteSkipped(Kind::Draw);
                } else {
                    left_out[static_cast<std::size_t>(Kind::Draw)]++;
                }
            } else if (draw_memo.kept_for_later) {
                kept_for_later[static_cast<std::size_t>(Kind::Draw)]++;
            }
            last_carried_out = draw_memo.carried_out;
            return draw_memo.carried_out;
        }
    }
    const DrawMemo memo_before = draw_memo;
#ifdef CITRA_ENABLE_TRACE_MARKERS
    if (!compare) {
        if (!plain) {
            memo_sampling++;
        } else if (!draw_memo.valid) {
            memo_after_sampling++;
        } else if (draw_memo.events != events) {
            memo_after_other++;
        } else {
            memo_other_signature++;
        }
    }
#endif

    Step step;
    step.kind = Kind::Draw;
    // What cannot be left out is carried out, and that is all: it is needed only if what it
    // writes is, as any draw. It used to count as on display, and with it everything it reads.
    // A game that draws both eyes and has one thing among them given vertex by vertex had the
    // eye nobody sees held needed by that one draw into it, which blends over the eye's
    // picture: Castlevania: Lords of Shadow - Mirror of Fate has such a draw in its HUD in some
    // scenes, into each eye, and where it is there none of the frame's 1,500 draws was left
    // out (52 for 60 VBlanks a second at 5x on an Adreno 722), after a wrong guess each time it
    // appeared ("a draw for display reads" the unseen eye's depth). Should such a draw read
    // what was left out and something shown read what it wrote, that is caught there, as with
    // any step carried out over stale memory (CarryOut). As before with
    // debug.azahar.experiment6 4096.
    step.always_carried_out = !may_leave_out;
    step.shown = false;

    // The rows the viewport and the scissor confine the draw to. They are counted from the
    // bottom, and the bottom row is the last one in memory.
    step.first_row = 0;
    step.last_row = height;
    // Whether those are the rows of the viewport exactly: only then does a draw that
    // overwrites its viewport overwrite all of the rows it is taken to write
    bool rows_exact = false;
    if (by_rows) {
        const auto& rasterizer = regs.rasterizer;
        f32 bottom = static_cast<f32>(rasterizer.viewport_corner.y);
        f32 top = bottom + Pica::f24::FromRaw(rasterizer.viewport_size_y).ToFloat32() * 2.f;
        const f32 viewport_bottom = bottom;
        const f32 viewport_top = top;
        if (rasterizer.scissor_test.mode == Pica::RasterizerRegs::ScissorMode::Include) {
            bottom = std::max(bottom, static_cast<f32>(rasterizer.scissor_test.y1));
            top = std::min(top, static_cast<f32>(rasterizer.scissor_test.y2) + 1.f);
        }
        // A draw of a few vertices reaches no further than they lie. A game that keeps the
        // images of both eyes in one buffer makes the smaller images its bloom is built from
        // with a draw for each eye, into a part of a buffer each, through a viewport of the
        // whole buffer: taken to write all of that, the draw for the eye that is not shown
        // counted as making what the other eye's image is read from.
        // (By a row at the least: a draw over all of its viewport has its vertices a part of
        // a pixel inside the edges or outside of them, and is one that writes all the rows)
        if (texture_rows != nullptr && texture_rows->span_known && FollowsRowsOfTransfers()) {
            if (texture_rows->bottom >= bottom + 1.f) {
                bottom = texture_rows->bottom;
            }
            if (texture_rows->top <= top - 1.f) {
                top = texture_rows->top;
            }
        }
        const bool whole_viewport = bottom == viewport_bottom && top == viewport_top;
        bottom = std::clamp(std::floor(bottom), 0.f, static_cast<f32>(height));
        top = std::clamp(std::ceil(top), 0.f, static_cast<f32>(height));
        if (top > bottom) {
            const u32 first = height - static_cast<u32>(top);
            const u32 last = height - static_cast<u32>(bottom);
            step.first_row = Common::AlignDown(first, LivenessGraphSolver::Thresholds::TILE_ROWS);
            step.last_row =
                std::min(height, Common::AlignUp(last, LivenessGraphSolver::Thresholds::TILE_ROWS));
            rows_exact = whole_viewport && step.first_row == first && step.last_row == last &&
                         viewport_bottom >= 0.f && viewport_top <= static_cast<f32>(height) &&
                         viewport_bottom == std::floor(viewport_bottom) &&
                         viewport_top == std::floor(viewport_top);
        }
    }
    overwrites_colour = overwrites_colour && rows_exact && !shadow;
    overwrites_depth = overwrites_depth && rows_exact && !shadow;
    overwrites_stencil = overwrites_stencil && rows_exact && !shadow;

    const PAddr colour = framebuffer.GetColorBufferPhysicalAddress();
    const bool writes_colour = colour != 0 && framebuffer.allow_color_write != 0 &&
                               (shadow || merger.red_enable || merger.green_enable ||
                                merger.blue_enable || merger.alpha_enable);
    MemoryRange colour_range;
    if (writes_colour) {
        const u32 bytes_per_pixel = FramebufferRegs::BytesPerColorPixel(framebuffer.color_format);
        step.buffer_start[0] = colour;
        step.row_bytes[0] = width * bytes_per_pixel;
        step.buffer_layout[0] =
            MemoryLayout::Make(MemoryLayout::Colour, width, bytes_per_pixel * 8);
        colour_range = LivenessGraphSolver::RowsOf(step, 0, step.first_row, step.last_row);
        step.writes[0] = colour_range;
        step.replaces = replaces_target || overwrites_colour;
        step.renews = step.replaces;
        NoteWritten(MemoryRange{colour_range.start, colour_range.end});
    }

    const PAddr depth = framebuffer.GetDepthBufferPhysicalAddress();
    const bool writes_depth =
        merger.depth_write_enable && framebuffer.allow_depth_stencil_write != 0;
    const bool uses_depth = depth != 0 && !shadow && (merger.depth_test_enable || writes_depth);
    const bool uses_stencil = depth != 0 && !shadow && stencil;
    const bool writes_stencil = uses_stencil && framebuffer.allow_depth_stencil_write != 0;
    const u32 depth_bytes_per_pixel =
        (uses_depth || uses_stencil) ? FramebufferRegs::BytesPerDepthPixel(framebuffer.depth_format)
                                     : 0;
    MemoryRange depth_range;
    if (uses_depth) {
        step.buffer_start[1] = depth;
        step.row_bytes[1] = width * depth_bytes_per_pixel;
        step.buffer_layout[1] =
            MemoryLayout::Make(MemoryLayout::Depth, width, depth_bytes_per_pixel * 8);
        depth_range = LivenessGraphSolver::RowsOf(step, 1, step.first_row, step.last_row);
        if (writes_depth) {
            step.writes[1] = depth_range;
            NoteWritten(MemoryRange{depth_range.start, depth_range.end});
            // A clear done by drawing: games whose two eyes share a depth buffer clear it
            // this way before each (Star Fox 64 3D, Nintendogs + Cats), and what the other eye
            // left in its depth channel is then no part of this one. When the format has no
            // stencil bits, overwriting depth overwrites the entire depth buffer.
            step.replaces_depth = overwrites_depth;
            if (!regs.framebuffer.HasStencil()) {
                step.replaces_stencil = overwrites_depth;
            }
        }
    }
    MemoryRange stencil_range;
    if (uses_stencil) {
        step.buffer_start[2] = depth;
        step.row_bytes[2] = width * depth_bytes_per_pixel;
        step.buffer_layout[2] =
            MemoryLayout::Make(MemoryLayout::Stencil, width, depth_bytes_per_pixel * 8);
        stencil_range = LivenessGraphSolver::RowsOf(step, 2, step.first_row, step.last_row);
        if (writes_stencil) {
            step.writes[2] = stencil_range;
            NoteWritten(MemoryRange{stencil_range.start, stencil_range.end});
            step.replaces_stencil = overwrites_stencil;
        }
    }

    // What the target holds goes into the result, unless all of it is replaced. That is what
    // was drawn there as a surface with rows of this length: the same memory is another
    // image as anything else, and no game shows that.
    if (writes_colour && !step.replaces) {
        AddRead(step, colour_range, Link{.how = Link::How::Rows, .buffer = 0});
    }
    if (uses_depth && !step.replaces_depth) {
        AddRead(step, depth_range, Link{.how = Link::How::Rows, .buffer = 1});
    }
    if (uses_stencil && !step.replaces_stencil) {
        AddRead(step, stencil_range, Link{.how = Link::How::Rows, .buffer = 2});
    }
    if (step.writes[0].Empty() && step.writes[1].Empty() && step.writes[2].Empty()) {
        // Nothing to go by rows with
        step.first_row = 0;
        step.last_row = 0;
    }

    const u32 sampled_units = Pica::TextureUsagePolicy::SampledUnits(regs);
    const auto textures = regs.texturing.GetTextures();
    for (std::size_t unit = 0; unit < textures.size(); unit++) {
        const auto& texture = textures[unit];
        if (((sampled_units >> unit) & 1u) == 0) {
            continue;
        }
        const auto type =
            unit == 0 ? texture.config.type.Value() : TexturingRegs::TextureConfig::Texture2D;
        if (type == TexturingRegs::TextureConfig::Disabled) {
            continue;
        }
        const u32 bits_per_pixel = TextureBitsPerPixel(texture.format);
        const u32 layout =
            MemoryLayout::Make(MemoryLayout::Texture, texture.config.width, bits_per_pixel);
        const u32 size = TextureByteSize(texture.config.width, texture.config.height,
                                         bits_per_pixel, texture.config.lod.max_level);
        if (type == TexturingRegs::TextureConfig::TextureCube ||
            type == TexturingRegs::TextureConfig::ShadowCube) {
            for (u32 face = 0; face < 6; face++) {
                const PAddr address = regs.texturing.GetCubePhysicalAddress(
                    static_cast<TexturingRegs::CubeFace>(face));
                AddRead(step, MemoryRange{address, address + size, layout});
            }
        } else {
            const PAddr address = texture.config.GetPhysicalAddress();
            // Which rows of the texture a row of the target takes from, where the
            // coordinates of this unit go with the rows in a straight line. As rows of
            // memory, which run from the top down in both.
            Link link;
            const std::size_t set =
                unit == 2 && regs.texturing.main_config.texture2_use_coord1 ? 1 : unit;
            const u32 row_bytes = texture.config.width * bits_per_pixel / 8;
            if (texture_rows != nullptr && texture_rows->known[set] && step.last_row != 0 &&
                texture.config.lod.max_level == 0 && row_bytes != 0 &&
                type == TexturingRegs::TextureConfig::Texture2D) {
                const f32 rows = static_cast<f32>(texture.config.height);
                const f32 scale = texture_rows->scale[set] * rows;
                const f32 offset =
                    rows - scale * static_cast<f32>(height) - texture_rows->offset[set] * rows;
                // Not one row for all of the target. Where the coordinates run past the
                // texture's edge within the draw, the rows of the target that stay inside it
                // still take from the rows they map to: a blur over a whole buffer takes
                // rows a row and a half up and down from each one, and counted as reading all
                // of its source, which made both eyes' parts of a buffer that holds both
                // needed for the part of one (Batman: Arkham Origins Blackgate).
                // Past the edge the row at the edge is taken, or none, or the rows come round
                // again, each followed as it is.
                using Config = TexturingRegs::TextureConfig;
                const auto wrap = texture.config.wrap_t.Value();
                const Link mapped{.how = Link::How::Mapped,
                                  .scale = scale,
                                  .offset = offset,
                                  .row_bytes = row_bytes,
                                  .rows = texture.config.height,
                                  .edge = wrap == Config::Repeat || wrap == Config::Repeat2 ||
                                                  wrap == Config::Repeat3
                                              ? Link::Edge::Repeats
                                              : wrap == Config::MirroredRepeat
                                                    ? Link::Edge::Mirrors
                                                    : Link::Edge::Stops};
                // (Not past the edge with the two ways that do one thing at one edge and
                // another at the other)
                const bool inside_only =
                    wrap == Config::ClampToEdge2 || wrap == Config::ClampToBorder2;
                const bool past_edge = mapped.PastEdge(step.first_row, step.last_row);
                if (std::abs(scale) > 1.f / 64.f && !(inside_only && past_edge)) {
                    link = mapped;
                    if (past_edge && !past_edge_told) {
                        past_edge_told = true;
                        LOG_INFO(HW_GPU,
                                 "Unseen work: a draw into {:08X} takes rows {:.2f} to {:.2f} of "
                                 "the {} rows of the texture at {:08X}, past its edge (where its "
                                 "rows {}); its rows are followed all the same",
                                 colour_range.start,
                                 scale * static_cast<f32>(step.first_row) + offset,
                                 scale * static_cast<f32>(step.last_row) + offset,
                                 texture.config.height.Value(), address,
                                 mapped.edge == Link::Edge::Stops
                                     ? "stop"
                                     : mapped.edge == Link::Edge::Repeats ? "repeat" : "mirror");
                    }
                }
            }
            AddRead(step, MemoryRange{address, address + size, layout}, link);
        }
    }

    u64 key = Mix(static_cast<u64>(Kind::Draw), anchor);
    key = Mix(key, (static_cast<u64>(colour_range.start) << 32) | colour_range.end);
    key = Mix(key, colour_range.layout);
    key = Mix(key, (static_cast<u64>(uses_depth ? depth_range.start : stencil_range.start) << 2) |
                       (writes_depth ? 1 : 0) | (writes_stencil ? 2 : 0));
    // (With the stencil test on it is another kind of work: it writes what a draw without
    // it does not, and what was learned of the one says nothing of the other)
    key = Mix(key, (step.replaces ? 1 : 0) | (may_leave_out ? 0 : 2) |
                       (step.replaces_depth ? 4 : 0) | (stencil ? 8 : 0) |
                       (step.replaces_stencil ? 16 : 0));
    for (const MemoryRange& read : step.reads) {
        key = Mix(key, read.start);
    }
    for (const Link& link : step.links) {
        if (link.how == Link::How::Mapped) {
            // The same draw with other texture coordinates takes from other rows
            key = Mix(key, static_cast<u64>(std::llround(link.scale * 256.f)));
            key = Mix(key, static_cast<u64>(std::llround(link.offset * 4.f)));
        }
    }
    step.key = key;
    const u32 kept_before = kept_for_later[static_cast<std::size_t>(Kind::Draw)];
    const bool carried_out = Submit(step);
    if (compare && (key != memo_before.key || carried_out != memo_before.carried_out)) {
        if (memo_differences++ == 0) {
            LOG_ERROR(HW_GPU,
                      "Unseen work: a draw taken for the one before it is another one (key "
                      "{:016X} against {:016X}, carried out {} against {})",
                      key, memo_before.key, carried_out, memo_before.carried_out);
        }
    }
    draw_memo.valid = plain;
    draw_memo.signature = signature;
    draw_memo.events = events;
    draw_memo.key = key;
    draw_memo.carried_out = carried_out;
    draw_memo.kept_for_later = kept_for_later[static_cast<std::size_t>(Kind::Draw)] != kept_before;
    draw_memo.run_ahead_suppressed = run_ahead_suppressed;
    draw_memo.skipped_for_replay = just_left_out_replay;
    return carried_out;
}

bool FrameLiveness::ShouldAllowTransfer(const Pica::DisplayTransferConfig& config) {
    just_left_out = false;
    just_left_out_replay = false;
    if (!active) {
        return true;
    }
    const PAddr input = config.GetPhysicalInputAddress();
    const PAddr output = config.GetPhysicalOutputAddress();

    Step step;
    MemoryRange source;
    MemoryRange destination;
    Link rows_link;
    if (config.is_texture_copy) {
        // Lines of bytes with gaps between them, on either side
        const u32 size = Common::AlignDown(config.texture_copy.size, 16);
        const auto span = [size](u32 line, u32 gap) -> u32 {
            if (gap == 0 || line == 0) {
                return size;
            }
            const u32 lines = (size + line - 1) / line;
            return lines * (line + gap) - gap;
        };
        source = {input, input + span(config.texture_copy.input_width * 16,
                                      config.texture_copy.input_gap * 16)};
        destination = {output, output + span(config.texture_copy.output_width * 16,
                                             config.texture_copy.output_gap * 16)};
        step.kind = Kind::Copy;
        step.replaces = config.texture_copy.output_gap == 0;
        // (Whole lines only: of a last line that is cut short the rest is not written)
        if (const u32 line = config.texture_copy.output_width * 16;
            !step.replaces && line != 0 && size % line == 0) {
            step.lines = {output, line, config.texture_copy.output_gap * 16};
        }
    } else {
        u32 width = config.output_width;
        u32 height = config.output_height;
        if (config.scaling != Pica::DisplayTransferConfig::NoScale) {
            width /= 2;
        }
        if (config.scaling == Pica::DisplayTransferConfig::ScaleXY) {
            height /= 2;
        }
        // A transfer reads rows of pixels, which is an image only as what was drawn with
        // rows of that length. It reads as many rows as it puts out (as many as its output
        // has before it is halved), not as many as the game says the source has: a game
        // takes a screen out of the upper part of a buffer by starting some rows in, and the
        // rows it says the source has then reach as far beyond the end of the buffer, into
        // what lies behind it. Taken as read, that made work on the buffer behind it needed
        // that was not, and where that work had been left out, it made a wrong guess of what
        // was none (Kid Icarus: Uprising in play, three times in ten minutes, each with all
        // work carried out for longer).
        const u32 bytes_per_pixel = Pica::BytesPerPixel(config.input_format);
        const u32 rows_read = config.output_height;
        const u32 last_row_read = std::min<u32>(config.output_width, config.input_width);
        const u32 pixels_read =
            rows_read == 0 ? 0 : (rows_read - 1) * config.input_width + last_row_read;
        source = {
            input, input + pixels_read * bytes_per_pixel,
            MemoryLayout::Make(MemoryLayout::Colour, config.input_width, bytes_per_pixel * 8)};
        destination = {output, output + width * height * Pica::BytesPerPixel(config.output_format)};
        step.kind = Kind::Transfer;
        step.replaces = true;
        // A row of what it puts out is made from a row of what it reads (from two, where it
        // halves the rows), so what is needed of it is followed by rows, as with a draw. A
        // game that keeps both eyes in one buffer sends both to the screen's memory with one
        // transfer, the image for the eye on display first and the other right behind it:
        // taken as shown whole, it made all of both eyes needed.
        const u32 out_row_bytes = width * Pica::BytesPerPixel(config.output_format);
        const u32 in_row_bytes = config.input_width * bytes_per_pixel;
        if (height != 0 && out_row_bytes != 0 && in_row_bytes != 0 && FollowsRowsOfTransfers()) {
            step.last_row = height;
            step.buffer_start[0] = output;
            step.row_bytes[0] = out_row_bytes;
            const f32 per_row =
                config.scaling == Pica::DisplayTransferConfig::ScaleXY ? 2.f : 1.f;
            rows_link = Link{.how = Link::How::Mapped,
                             .scale = config.flip_vertically ? -per_row : per_row,
                             .offset = config.flip_vertically
                                           ? per_row * static_cast<f32>(height)
                                           : 0.f,
                             .row_bytes = in_row_bytes,
                             .rows = rows_read};
        }
    }
    if (destination.Empty()) {
        return true;
    }
    step.writes[0] = destination;
    NoteWritten(destination);
    NoteWholeWrite(destination);
    AddRead(step, source, rows_link);
    if (step.reads.empty()) {
        // (Nothing the GPU wrote is read: nothing to go by rows with)
        step.last_row = 0;
    }

    u64 base = Mix(static_cast<u64>(step.kind), (static_cast<u64>(input) << 32) | output);
    base = Mix(base, (static_cast<u64>(destination.end) << 1) | (step.replaces ? 1 : 0));
    step.key = NextOccurrence(base);
    anchor = step.key;

    // A copy with gaps leaves alone what is between the lines of an image, which is no part
    // of the image
    step.renews = true;
    const bool carried_out = Submit(step);
    if (step.shown) {
        // An image, or a part of one, is where it gets displayed from: what follows is counted
        // from here
        BeginStretch(base);
    }
    return carried_out;
}

bool FrameLiveness::ShouldAllowFill(const Pica::MemoryFillConfig& config) {
    just_left_out = false;
    just_left_out_replay = false;
    if (!active) {
        return true;
    }
    Step step;
    step.kind = Kind::Fill;
    step.writes[0] = {config.GetStartAddress(), config.GetEndAddress()};
    step.replaces = true;
    step.renews = true;
    if (step.writes[0].Empty()) {
        return true;
    }
    NoteWritten(step.writes[0]);
    NoteWholeWrite(step.writes[0]);

    const u64 base = Mix(static_cast<u64>(Kind::Fill),
                         (static_cast<u64>(step.writes[0].start) << 32) | step.writes[0].end);
    step.key = NextOccurrence(base);
    anchor = step.key;
    return Submit(step);
}

bool FrameLiveness::Submit(Step& step) {
    events++;
    const auto kind = static_cast<std::size_t>(step.kind);
    step.shown = step.shown || IsShown(step.writes[0]);
    step.is_image = step.shown || IsImage(step.kind, step.writes[0]);

    bool leave_out_right_eye = false;
    bool leave_out_replay = false;
    if (right_eye_active && !step.shown && !step.always_carried_out) {
        bool kept = false;
        leave_out_right_eye = trust_policy.ShouldLeaveOut(step.key, kept);
        if (kept) {
            kept_for_later[kind]++;
        }
    }
    if (!leave_out_right_eye && run_ahead_suppressed &&
        run_ahead_skip_policy.ShouldSkipOnSuppressedFrame(step.key, step.always_carried_out)) {
        leave_out_replay = true;
    }
    const bool leave_out = leave_out_right_eye || leave_out_replay;

    seen[kind]++;
    if (leave_out_right_eye) {
        left_out[kind]++;
        stale_before = stale;
        just_left_out = true;
        for (const MemoryRange& write : step.writes) {
            stale.Add(write);
        }
#ifdef CITRA_ENABLE_TRACE_MARKERS
        if (left_out_steps.size() < 64 &&
            std::ranges::find(left_out_steps, step.key, &LeftOutStep::key) ==
                left_out_steps.end()) {
            left_out_steps.push_back(LeftOutStep{step.key, step.writes[0], step.kind,
                                                 step.first_row, step.last_row, frame,
                                                 static_cast<u32>(current.size()), {}});
        }
#endif
    } else if (leave_out_replay) {
        run_ahead_skip_policy.NoteSkipped(step.kind);
        skip_suppressed_handover.store(run_ahead_skip_policy.ShouldSkipSuppressedHandover(),
                                       std::memory_order_release);
        replay_stale_before = replay_stale;
        just_left_out_replay = true;
        for (const MemoryRange& write : step.writes) {
            replay_stale.Add(write);
        }
    } else {
        CarryOut(step);
    }
    last_carried_out = !leave_out;

    // The same step again changes nothing about what is needed
    if (!current.empty() && current.back().key == step.key && current.back().shown == step.shown) {
        return !leave_out;
    }
    if (current.size() < MAX_STEPS) {
        current.push_back(step);
#ifdef CITRA_ENABLE_TRACE_MARKERS
        current_left.push_back(leave_out);
#endif
    } else {
        too_many_steps = true;
    }
    return !leave_out;
}

void FrameLiveness::CarryOut(const Step& step) {
    UpdateReplayStaleOnCarryOut(step);
    if (stale.Empty()) {
        return;
    }
    static constexpr std::array<const char*, static_cast<std::size_t>(Kind::Count)> names{
        "a draw for display", "a texture copy for display", "a display transfer to a screen",
        "a memory fill", "the game"};
    const auto kind = static_cast<std::size_t>(step.kind);
    const auto renew = [this, &step] {
        if (step.renews) {
            stale.Remove(step.writes[0]);
        }
        if (step.last_row != 0) {
            if (step.replaces_depth && step.replaces_stencil) {
                stale.Remove(step.writes[1]);
            } else {
                if (step.replaces_depth) {
                    stale.RemoveLayout(step.writes[1]);
                }
                if (step.replaces_stencil) {
                    stale.RemoveLayout(step.writes[2]);
                }
            }
        }
    };
#ifdef CITRA_ENABLE_TRACE_MARKERS
    // (For the log at a wrong guess: this step made what it wrote stale by what it read)
    const auto note_made_stale = [this, &step](const MemoryRange& from) {
        if (left_out_steps.size() < 64 &&
            std::ranges::find(left_out_steps, step.key, &LeftOutStep::key) ==
                left_out_steps.end()) {
            left_out_steps.push_back(LeftOutStep{step.key, step.writes[0], step.kind,
                                                 step.first_row, step.last_row, frame,
                                                 static_cast<u32>(current.size()), from});
        }
    };
#endif
    if (step.last_row != 0) {
        // A draw: only the rows made from stale memory come out stale
        u32 first_stale = 0;
        u32 last_stale = 0;
        const MemoryRange* stale_for_rows = nullptr;
        // (Of a transfer, what is made from stale rows is on display only where those rows of
        // what it puts out lie in a place that is)
        if (!LivenessGraphSolver::StaleRows(step, stale, first_stale, last_stale, stale_for_rows)) {
            renew();
        } else if (step.shown &&
                   (step.kind != Kind::Transfer ||
                    IsShown(LivenessGraphSolver::RowsOf(step, 0, first_stale, last_stale)))) {
            Mispredicted(names[kind], *stale_for_rows);
        } else {
            renew();
            for (u32 buffer = 0; buffer < step.writes.size(); buffer++) {
                if (!step.writes[buffer].Empty()) {
                    stale.Add(LivenessGraphSolver::RowsOf(step, buffer, first_stale, last_stale));
                }
            }
#ifdef CITRA_ENABLE_TRACE_MARKERS
            note_made_stale(*stale_for_rows);
#endif
        }
        return;
    }
    const auto stale_read = std::ranges::find_if(
        step.reads, [this](const MemoryRange& read) { return stale.Intersects(read); });
    if (stale_read == step.reads.end()) {
        renew();
    } else if (step.shown) {
        Mispredicted(names[kind], *stale_read);
    } else {
        // What is made from stale memory is stale as well. New work for an image nobody
        // sees does this until it is found not to be needed either.
        for (const MemoryRange& write : step.writes) {
            stale.Add(write);
        }
#ifdef CITRA_ENABLE_TRACE_MARKERS
        note_made_stale(*stale_read);
#endif
    }
}

void FrameLiveness::NoteGuestRead(PAddr start, u32 size) {
    if (!active || size == 0) {
        return;
    }
    const u64 end = std::min<u64>(static_cast<u64>(start) + size, std::numeric_limits<u32>::max());
    GuestRead(MemoryRange{start, static_cast<PAddr>(end)});
}

void FrameLiveness::GuestRead(const MemoryRange& range) {
    if (!stale.Empty() && stale.Intersects(range)) {
        Mispredicted("the game", range);
    }
    if (!replay_stale.Empty() && replay_stale.Intersects(range)) {
        NoteReplayMispredicted("the game", range);
    }
    if (!WrittenIntersects(range)) {
        return;
    }
    if (!current.empty()) {
        const Step& last = current.back();
        // The same read again
        if (last.kind == Kind::GuestRead && last.reads[0] == range) {
            return;
        }
        // The step under way fetching what it reads, as a texture that is brought in from
        // guest memory: that read is noted with the step
        if (last_carried_out && last.kind != Kind::GuestRead &&
            std::ranges::any_of(
                last.reads, [&range](const MemoryRange& read) { return read.Overlaps(range); })) {
            return;
        }
    }
    Step step;
    step.kind = Kind::GuestRead;
    step.key = Mix(static_cast<u64>(Kind::GuestRead), 0);
    step.reads.push_back(range);
    step.shown = true;
    step.is_image = true;
    events++;
    seen[static_cast<std::size_t>(Kind::GuestRead)]++;
    if (current.size() < MAX_STEPS) {
        current.push_back(step);
    } else {
        too_many_steps = true;
    }
}

void FrameLiveness::NoteDisplay() {
    if (!active) {
        return;
    }
    events++;
    const auto& screens = gpu.impl->pica.regs.framebuffer_config;
    const bool right_eye =
        Settings::values.mono_render_option.GetValue() == Settings::MonoRenderOption::RightEye;
    for (u32 screen = 0; screen < 2; screen++) {
        const auto& framebuffer = screens[screen];
        const bool right = screen == 0 && right_eye && framebuffer.address_right1 != 0 &&
                           framebuffer.address_right2 != 0;
        const PAddr address =
            framebuffer.active_fb == 0
                ? (right ? framebuffer.address_right1 : framebuffer.address_left1)
                : (right ? framebuffer.address_right2 : framebuffer.address_left2);
        if (address == 0) {
            continue;
        }
        const MemoryRange place{address, address + framebuffer.stride * framebuffer.height};
        if (place.Empty()) {
            continue;
        }
        if (!stale.Empty() && stale.Intersects(place)) {
            Mispredicted("the display", place);
        }
        if (!replay_stale.Empty() && replay_stale.Intersects(place)) {
            NoteReplayMispredicted("the display", place);
        }
        // Games swap between a few framebuffers: what goes into any of them is for display
        NotePlace(shown_places, place);
        if (screen == 0) {
            // The image of the other eye goes elsewhere, if the game has one
            const PAddr other =
                framebuffer.active_fb == 0
                    ? (right ? framebuffer.address_left1 : framebuffer.address_right1)
                    : (right ? framebuffer.address_left2 : framebuffer.address_right2);
            if (other != 0 && other != address) {
                NotePlace(unseen_places,
                          MemoryRange{other, other + framebuffer.stride * framebuffer.height});
            }
        }
    }
    if (run_ahead_active) {
        run_ahead_skip_policy.NoteVBlank(swapped_top_this_vblank);
        skip_suppressed_handover.store(run_ahead_skip_policy.ShouldSkipSuppressedHandover(),
                                       std::memory_order_release);
    }
    swapped_top_this_vblank = false;
}

void FrameLiveness::NoteSuppressedVBlank() {
    if (!active) {
        return;
    }
    events++;
    const auto& screens = gpu.impl->pica.regs.framebuffer_config;
    const bool right_eye =
        Settings::values.mono_render_option.GetValue() == Settings::MonoRenderOption::RightEye;
    for (u32 screen = 0; screen < 2; screen++) {
        const auto& framebuffer = screens[screen];
        const bool right = screen == 0 && right_eye && framebuffer.address_right1 != 0 &&
                           framebuffer.address_right2 != 0;
        const PAddr address =
            framebuffer.active_fb == 0
                ? (right ? framebuffer.address_right1 : framebuffer.address_left1)
                : (right ? framebuffer.address_right2 : framebuffer.address_left2);
        if (address == 0) {
            continue;
        }
        const MemoryRange place{address, address + framebuffer.stride * framebuffer.height};
        if (place.Empty()) {
            continue;
        }
        NotePlace(shown_places, place);
        if (screen == 0) {
            const PAddr other =
                framebuffer.active_fb == 0
                    ? (right ? framebuffer.address_left1 : framebuffer.address_right1)
                    : (right ? framebuffer.address_left2 : framebuffer.address_right2);
            if (other != 0 && other != address) {
                NotePlace(unseen_places,
                          MemoryRange{other, other + framebuffer.stride * framebuffer.height});
            }
        }
    }
    if (run_ahead_active) {
        run_ahead_skip_policy.NoteVBlank(swapped_top_this_vblank);
        skip_suppressed_handover.store(run_ahead_skip_policy.ShouldSkipSuppressedHandover(),
                                       std::memory_order_release);
    }
    swapped_top_this_vblank = false;
}

void FrameLiveness::NotePlace(Places& places, const MemoryRange& place) const {
    const auto known = std::ranges::find_if(
        places, [&place](const ShownPlace& other) { return other.range == place; });
    if (known != places.end()) {
        known->last_frame = frame;
    } else if (places.size() < MAX_SHOWN_PLACES) {
        places.push_back(ShownPlace{place, frame});
    } else {
        *std::ranges::min_element(places, {}, &ShownPlace::last_frame) = ShownPlace{place, frame};
    }
}

void FrameLiveness::Mispredicted(const char* reader, const MemoryRange& range) {
    const u32 distrust_frames = trust_policy.NoteMispredicted();
    LOG_WARNING(HW_GPU,
                "Work that was left out turned out to be needed: {} reads {:08X}-{:08X}. "
                "Rendering everything for {} frames",
                reader, range.start, range.end, distrust_frames);
#ifdef CITRA_ENABLE_TRACE_MARKERS
    {
        // Which work that was left out wrote there, and what the frame was made of up to here
        static constexpr std::array<const char*, static_cast<std::size_t>(Kind::Count)> kinds{
            "draw", "copy", "transfer", "fill", "read by the game"};
        // (What was read, then what the steps that made that stale had read themselves)
        boost::container::small_vector<MemoryRange, 8> asked{range};
        std::vector<bool> told(left_out_steps.size());
        u32 lines = 0;
        for (std::size_t at = 0; at < asked.size() && lines < 10; at++) {
            for (std::size_t i = 0; i < left_out_steps.size() && lines < 10; i++) {
                const LeftOutStep& left = left_out_steps[i];
                if (told[i] || !left.write.Overlaps(asked[at])) {
                    continue;
                }
                told[i] = true;
                lines++;
                if (left.from.Empty()) {
                    LOG_INFO(HW_GPU,
                             "Unseen work: left out at {:08X}-{:08X}: a {} into {:08X}-{:08X} "
                             "rows {}-{}, step {} of its frame, first {} frames ago (kind {:016X})",
                             asked[at].start, asked[at].end,
                             kinds[static_cast<std::size_t>(left.kind)], left.write.start,
                             left.write.end, left.first_row, left.last_row, left.place,
                             frame - left.frame, left.key);
                } else {
                    LOG_INFO(HW_GPU,
                             "Unseen work: stale at {:08X}-{:08X}: a {} into {:08X}-{:08X} rows "
                             "{}-{}, step {} of its frame, carried out over stale memory at "
                             "{:08X}-{:08X}, first {} frames ago (kind {:016X})",
                             asked[at].start, asked[at].end,
                             kinds[static_cast<std::size_t>(left.kind)], left.write.start,
                             left.write.end, left.first_row, left.last_row, left.place,
                             left.from.start, left.from.end, frame - left.frame, left.key);
                    if (asked.size() < asked.capacity()) {
                        asked.push_back(left.from);
                    }
                }
            }
        }
        // (* on display, ~ left out)
        const auto list = [&](const char* which, const std::vector<Step>& steps,
                              const std::vector<bool>& left) {
            /// Steps printed per diagnostic log line in FrameLiveness::Explain.
            constexpr std::size_t A_LINE = 24;
            /// Maximum steps printed per frame in FrameLiveness::Explain to bound log spam.
            constexpr std::size_t MOST = 240;
            for (std::size_t from = 0; from < std::min(steps.size(), MOST); from += A_LINE) {
                std::string text;
                for (std::size_t i = from; i < std::min(steps.size(), from + A_LINE); i++) {
                    const Step& step = steps[i];
                    text += fmt::format(" #{} {}", i, kinds[static_cast<std::size_t>(step.kind)]);
                    if (!step.writes[0].Empty()) {
                        text += fmt::format(" {:08X}", step.writes[0].start);
                    }
                    if (step.last_row != 0) {
                        text += fmt::format(" r{}-{}", step.first_row, step.last_row);
                    }
                    if (step.shown) {
                        text += "*";
                    }
                    if (i < left.size() && left[i]) {
                        text += "~";
                    }
                }
                LOG_INFO(HW_GPU, "Unseen work: {}, {} steps:{}", which, steps.size(), text);
            }
        };
        list("the frame so far", current, current_left);
        list("the frame before", previous, previous_left);
        left_out_steps.clear();
    }
#endif
    stale.Clear();
    events++;
}

void FrameLiveness::NoteReplayMispredicted(const char* reader, const MemoryRange& range) {
    const u32 distrust_frames = run_ahead_skip_policy.NoteMispredicted();
    skip_suppressed_handover.store(false, std::memory_order_release);
    LOG_WARNING(HW_GPU,
                "[RUNAHEAD-GPU] Replay-skipped work was needed: {} reads {:08X}-{:08X}. "
                "Rendering suppressed frames in full for {} frames",
                reader, range.start, range.end, distrust_frames);
    replay_stale.Clear();
    events++;
}

void FrameLiveness::UpdateReplayStaleOnCarryOut(const Step& step) {
    if (replay_stale.Empty()) {
        return;
    }
    static constexpr std::array<const char*, static_cast<std::size_t>(Kind::Count)> names{
        "a draw for display", "a texture copy for display", "a display transfer to a screen",
        "a memory fill", "the game"};
    const auto kind = static_cast<std::size_t>(step.kind);
    const auto renew = [this, &step] {
        if (step.renews) {
            replay_stale.Remove(step.writes[0]);
        }
        if (step.last_row != 0) {
            if (step.replaces_depth && step.replaces_stencil) {
                replay_stale.Remove(step.writes[1]);
            } else {
                if (step.replaces_depth) {
                    replay_stale.RemoveLayout(step.writes[1]);
                }
                if (step.replaces_stencil) {
                    replay_stale.RemoveLayout(step.writes[2]);
                }
            }
        }
    };
    if (step.last_row != 0) {
        u32 first_stale = 0;
        u32 last_stale = 0;
        const MemoryRange* stale_for_rows = nullptr;
        if (!LivenessGraphSolver::StaleRows(step, replay_stale, first_stale, last_stale,
                                            stale_for_rows)) {
            renew();
        } else if (step.shown && !run_ahead_suppressed &&
                   (step.kind != Kind::Transfer ||
                    IsShown(LivenessGraphSolver::RowsOf(step, 0, first_stale, last_stale)))) {
            NoteReplayMispredicted(names[kind], *stale_for_rows);
        } else {
            renew();
            for (u32 buffer = 0; buffer < step.writes.size(); buffer++) {
                if (!step.writes[buffer].Empty()) {
                    replay_stale.Add(
                        LivenessGraphSolver::RowsOf(step, buffer, first_stale, last_stale));
                }
            }
        }
        return;
    }
    const auto stale_read = std::ranges::find_if(
        step.reads, [this](const MemoryRange& read) { return replay_stale.Intersects(read); });
    if (stale_read == step.reads.end()) {
        renew();
    } else if (step.shown && !run_ahead_suppressed) {
        NoteReplayMispredicted(names[kind], *stale_read);
    } else {
        for (const MemoryRange& write : step.writes) {
            replay_stale.Add(write);
        }
    }
}

void FrameLiveness::LookAtLastFrames() {
    if (too_many_steps || previous_too_many_steps) {
        trust_policy.ResetStreaks();
        run_ahead_skip_policy.ResetStreaks();
        return;
    }
    const std::size_t total = previous.size() + current.size();
    if (total == 0) {
        return;
    }
    if (run_ahead_active && !previous.empty() && !current.empty()) {
        const auto& screens = gpu.impl->pica.regs.framebuffer_config;
        const bool right_eye =
            Settings::values.mono_render_option.GetValue() == Settings::MonoRenderOption::RightEye;
        boost::container::static_vector<MemoryRange, 2> active_displayed;
        for (u32 screen = 0; screen < 2; screen++) {
            const auto& framebuffer = screens[screen];
            const bool right = screen == 0 && right_eye && framebuffer.address_right1 != 0 &&
                               framebuffer.address_right2 != 0;
            const PAddr address =
                framebuffer.active_fb == 0
                    ? (right ? framebuffer.address_right1 : framebuffer.address_left1)
                    : (right ? framebuffer.address_right2 : framebuffer.address_left2);
            if (address != 0) {
                const MemoryRange place{address, address + framebuffer.stride * framebuffer.height};
                if (!place.Empty()) {
                    active_displayed.push_back(place);
                }
            }
        }
        run_ahead_skip_policy.AnalyzeFrame(frame, previous, current, active_displayed);
    }
    if (!right_eye_active) {
        return;
    }
    if ((Common::TraceMarkers::Experiments6() & Common::TraceMarkers::ExplainUnseenWork) == 0) {
        explained = false;
    } else if (!explained && !previous.empty() && !current.empty()) {
        explained = true;
        Explain();
    }
    const u64 current_hash = LivenessGraphSolver::HashSteps(current);
    const auto result = solver.Solve(previous, previous_hash, current, current_hash, shown_places);
#ifdef CITRA_ENABLE_TRACE_MARKERS
    if (!result.from_cache && current != previous) {
        NoteDifference();
    }
#endif
    if (!result.converged) {
        trust_policy.ResetStreaks();
        return;
    }
    trust_policy.ApplyOutcomes(frame, result.outcomes);
}

void FrameLiveness::EndFrame() {
    UpdateActive();
    if (!active) {
        return;
    }
    swapped_top_this_vblank = true;
    frame++;
    events++;
    LookAtLastFrames();

    constexpr auto index = [](Kind kind) { return static_cast<std::size_t>(kind); };
    const u32 total_left_out = left_out[index(Kind::Draw)] + left_out[index(Kind::Copy)] +
                               left_out[index(Kind::Transfer)] + left_out[index(Kind::Fill)];
    const auto transition = trust_policy.NoteFrameOmissions(total_left_out != 0);
    if (transition == LivenessTrustPolicy::LeavingTransition::Started) {
        LOG_INFO(HW_GPU,
                 "Leaving out work nobody sees: {} of {} draws, {} of {} texture copies, "
                 "{} of {} display transfers and {} of {} memory fills in a frame",
                 left_out[index(Kind::Draw)], seen[index(Kind::Draw)],
                 left_out[index(Kind::Copy)], seen[index(Kind::Copy)],
                 left_out[index(Kind::Transfer)], seen[index(Kind::Transfer)],
                 left_out[index(Kind::Fill)], seen[index(Kind::Fill)]);
    } else if (transition == LivenessTrustPolicy::LeavingTransition::Stopped) {
        LOG_INFO(HW_GPU, "No work is left out any more");
    }
#ifdef CITRA_ENABLE_TRACE_MARKERS
    if (++frames_since_status >= 300) {
        frames_since_status = 0;
        LOG_INFO(HW_GPU,
                 "Unseen work: left out {} of {} draws, {} of {} copies, {} of {} transfers, "
                 "{} of {} fills; not left out though nothing reads it: {} draws, {} copies, {} "
                 "fills; {} reads by the game, {} kinds of work known, {} stale "
                 "places, {} frames of distrust left, {} wrong guesses; in the last 300 frames "
                 "{} of {} draws were the draw before again ({} compared, {} of them another "
                 "one after all), {} of {} looks at the last frames were the look before again",
                 left_out[index(Kind::Draw)], seen[index(Kind::Draw)], left_out[index(Kind::Copy)],
                 seen[index(Kind::Copy)], left_out[index(Kind::Transfer)],
                 seen[index(Kind::Transfer)], left_out[index(Kind::Fill)], seen[index(Kind::Fill)],
                 kept_for_later[index(Kind::Draw)], kept_for_later[index(Kind::Copy)],
                 kept_for_later[index(Kind::Fill)], seen[index(Kind::GuestRead)],
                 trust_policy.KnownCount(), stale.Size(), trust_policy.Distrust(),
                 trust_policy.WrongGuesses(), draws_repeated, draws_asked, memo_checks / 64,
                 memo_differences, solver.LooksRepeated(),
                 solver.LooksRepeated() + solver.LooksMade());
        static constexpr std::array<const char*, static_cast<std::size_t>(Kind::Count) + 1> kinds{
            "a draw", "a copy", "a transfer", "a fill", "a read by the game", "no step"};
        LOG_INFO(HW_GPU,
                 "Unseen work, draws not taken for the one before: {} sample what the GPU "
                 "wrote, {} follow one that does, {} follow other work, {} are other draws. "
                 "The last frame unlike the one before it: {} steps after {}, unlike from "
                 "step {} ({}) in {}",
                 memo_sampling, memo_after_sampling, memo_after_other, memo_other_signature,
                 difference_steps[1], difference_steps[0], difference_index,
                 kinds[static_cast<std::size_t>(difference_kind)], difference_what);
        memo_sampling = 0;
        memo_after_sampling = 0;
        memo_after_other = 0;
        memo_other_signature = 0;
        draws_repeated = 0;
        draws_asked = 0;
        solver.ResetStats();
    }
    const bool draws_kept = trust_policy.Distrust() == 0 && left_out[index(Kind::Transfer)] != 0 &&
                            left_out[index(Kind::Draw)] == 0 && seen[index(Kind::Draw)] >= 20;
    outline_streak = draws_kept ? outline_streak + 1 : std::min<s32>(outline_streak, 0);
    if (outline_streak >= 120 && outlines_logged < 2) {
        outlines_logged++;
        outline_streak = -3600;
        LogOutline();
    }
#endif

    trust_policy.TickFrame();
    if (run_ahead_active) {
        run_ahead_skip_policy.TickFrame();
        skip_suppressed_handover.store(run_ahead_skip_policy.ShouldSkipSuppressedHandover(),
                                       std::memory_order_release);
        if (frame % 300 == 0) {
            const auto rstats = run_ahead_skip_policy.GetStats();
            if (rstats.skipped_draws + rstats.skipped_fills + rstats.skipped_transfers +
                    rstats.mispredictions >
                0) {
                LOG_INFO(HW_GPU,
                         "[RUNAHEAD-GPU] replay skipped: {} draws, {} fills, {} transfers | "
                         "mispred={} full_rate={} distrust={} known={}",
                         rstats.skipped_draws, rstats.skipped_fills, rstats.skipped_transfers,
                         rstats.mispredictions, run_ahead_skip_policy.IsFullRate(),
                         run_ahead_skip_policy.Distrust(), run_ahead_skip_policy.KnownCount());
                run_ahead_skip_policy.ResetStats();
            }
        }
    }
    if (frame % 256 == 0) {
        trust_policy.EvictStale(frame);
        if (run_ahead_active) {
            run_ahead_skip_policy.EvictStale(frame);
        }
        for (Places* places : {&shown_places, &unseen_places}) {
            places->erase(std::remove_if(places->begin(), places->end(),
                                         [this](const ShownPlace& place) {
                                             return frame - place.last_frame >
                                                    LivenessTrustPolicy::Thresholds::FORGET_AFTER;
                                         }),
                          places->end());
        }
    }

    previous_hash = LivenessGraphSolver::HashSteps(current);
    previous.swap(current);
    current.clear();
#ifdef CITRA_ENABLE_TRACE_MARKERS
    previous_left.swap(current_left);
    current_left.clear();
#endif
    previous_too_many_steps = too_many_steps;
    too_many_steps = false;
    last_carried_out = false;
    // Where a frame ends in what a game does is not fixed: a swap is taken up at the VBlank,
    // and a game that is late for one, or that renders without waiting for them, is somewhere
    // else in its frame each time. Counting from here would name the same work differently
    // from one frame to the next (and the left eye as the right one was named the frame
    // before). Only a game that puts nothing in a place for display is counted from here.
    const bool counted_from_display = counts_from_display;
    counts_from_display = true;
    if (!stretch_began_in_frame || counted_from_display != counts_from_display) {
        anchor = 0;
        stretch = 0;
        occurrences.clear();
    }
    stretch_began_in_frame = false;
    seen.fill(0);
    left_out.fill(0);
    kept_for_later.fill(0);
}

} // namespace VideoCore
