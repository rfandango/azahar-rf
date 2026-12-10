// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <string>
#include <fmt/format.h>
#include "common/logging/log.h"
#include "common/trace_markers.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/used_of_light.h"
#include "video_core/work_rules/twin_pass_rule.h"

namespace VideoCore {

namespace {

/// The bytes a texture of the format takes for a pixel, in halves
u32 NibblesOf(Pica::TexturingRegs::TextureFormat format) {
    using Format = Pica::TexturingRegs::TextureFormat;
    switch (format) {
    case Format::ETC1:
        return 1;
    case Format::ETC1A4:
        return 2;
    default:
        return static_cast<u32>(format) <= static_cast<u32>(Format::A4)
                   ? Pica::TexturingRegs::NibblesPerPixel(format)
                   : 8;
    }
}

} // Anonymous namespace

void TwinPassRule::MeasureApart() {
    if (apart_pending) {
        apart_pending = false;
        verify->Apart(Name(), kept);
    }
}

Vote TwinPassRule::OnDraw(DrawFacts& facts) {
    MeasureApart();
    if (facts.IsImmediate()) {
        CarryOutCopy("a triangle given vertex by vertex is drawn");
        return Vote::Carry;
    }
    blending = false;
    const bool leaves_out = LeavesOut(facts);
    if (!leaves_out) {
        CarryOutCopy(blending ? "the blending is drawn" : "a draw that is no twin is drawn");
    }
    if (kept.rows != 0 && !blending) {
        WatchTextures(facts);
        // A draw into where the image is kept, other than the copy itself, draws over what is
        // there and may blend with it: those rows are copied at their place from then on
        const bool the_copy = phase == Phase::Copied && run_draws == 1;
        if (!the_copy && !leaves_out) {
            const auto& framebuffer = facts.Regs().framebuffer.framebuffer;
            const PAddr from = framebuffer.GetColorBufferPhysicalAddress();
            const PAddr to =
                from + framebuffer.GetWidth() * framebuffer.GetHeight() *
                           Pica::FramebufferRegs::BytesPerColorPixel(framebuffer.color_format);
            if (NewRowsRead(from, to) != 0) {
                NoteRead(from, to, "a draw into it");
            }
        }
    }
    return leaves_out ? Vote::Redundant : Vote::Carry;
}

Vote TwinPassRule::OnFill([[maybe_unused]] const FillFacts& facts) {
    MeasureApart();
    CarryOutCopy("a fill came");
    EndRuns();
    return Vote::Carry;
}

Vote TwinPassRule::OnTransfer(const TransferFacts& facts) {
    MeasureApart();
    CarryOutCopy("a transfer came");
    if (NewRowsRead(facts.source, facts.source_end) != 0) {
        NoteRead(facts.source, facts.source_end, "a transfer");
    }
    EndRuns();
    return Vote::Carry;
}

void TwinPassRule::OnOtherWork() {
    MeasureApart();
    CarryOutCopy("the result of a command list is put back");
}

void TwinPassRule::OnFrameEnd([[maybe_unused]] const FrameFacts& facts) {
    MeasureApart();
    CarryOutCopy("the frame ended");
}

void TwinPassRule::OnGameAccess(PAddr from, PAddr to, bool write) {
    MeasureApart();
    if (kept.rows == 0) {
        return;
    }
    // What the copy is still to be made from must not be written before it is made
    const PAddr source_end = kept.source + (kept.DestEnd() - kept.dest);
    if (write && pending && from < source_end && to > kept.source) {
        CarryOutCopy("the game writes what it is made from");
    }
    const u64 rows = RowsOf(from, to);
    if (rows == 0) {
        return;
    }
    // And the game finds, where the image is kept, what the GPU would have left there: the
    // rows are copied now if they still can be, and at their place in the frame from here on
    if (pending && (rows & rows_held) != 0) {
        CarryOutCopy(write ? "the game writes where it is kept"
                           : "the game reads where it is kept");
    }
    NoteRead(from, to, write ? "the game, writing" : "the game, reading");
}

void TwinPassRule::OnSettle() {
    MeasureApart();
    CarryOutCopy("what the GPU drew is written out");
    // Surfaces are made anew after this: the copy is looked at afresh
    kept = {};
    keep_frames = 0;
    rows_read = 0;
    rows_stale = 0;
    rows_held = 0;
}

void TwinPassRule::CopyRows(u64 rows) {
    for (u32 first = 0; first < kept.rows; first++) {
        if ((rows >> first & 1) == 0) {
            continue;
        }
        u32 last = first;
        while (last + 1 < kept.rows && (rows >> (last + 1) & 1) != 0) {
            last++;
        }
        host_copy(DrawPixelCopy{
            .source = kept.source + first * kept.stride_bytes,
            .dest = kept.dest + first * kept.stride_bytes,
            .row_bytes = kept.row_bytes,
            .stride_bytes = kept.stride_bytes,
            .rows = last - first + 1,
        });
        first = last;
    }
}

void TwinPassRule::CarryOutCopy(const char* why) {
    if (!pending) {
        return;
    }
    pending = false;
    CopyRows(rows_held);
    rows_stale &= ~rows_held;
    rows_held = 0;
    if (carried_out_late++ < 32) {
        LOG_INFO(HW_GPU,
                 "The scene drawn twice at {:08X}: the copy that keeps its first image at {:08X} "
                 "was put off and is carried out now, {}",
                 target, kept.dest, why);
    }
}

u64 TwinPassRule::RowsOf(PAddr from, PAddr to) const {
    if (kept.rows == 0 || from >= kept.DestEnd() || to <= kept.dest) {
        return 0;
    }
    const u32 first = from > kept.dest ? (from - kept.dest) / kept.stride_bytes : 0;
    const u32 last = std::min<u32>((to - 1 - kept.dest) / kept.stride_bytes, kept.rows - 1);
    u64 rows = 0;
    for (u32 row = first; row <= last; row++) {
        // (What lies between two rows is not of the image)
        const PAddr start = kept.dest + row * kept.stride_bytes;
        if (from < start + kept.row_bytes && to > start) {
            rows |= u64{1} << row;
        }
    }
    return rows;
}

u64 TwinPassRule::NewRowsRead(PAddr from, PAddr to) const {
    return RowsOf(from, to) & ~rows_read;
}

void TwinPassRule::NoteRead(PAddr from, PAddr to, const std::string& by) {
    const u64 rows = RowsOf(from, to);
    if ((rows & ~rows_read) == 0) {
        return;
    }
    if ((rows & rows_stale) != 0) {
        // What was read is the image of an earlier frame. Not to be seen where the copy was
        // carried out for some frames before, with nothing reading those rows.
        LOG_WARNING(HW_GPU,
                    "What the scene drawn twice at {:08X} keeps at {:08X} was read ({:08X} to "
                    "{:08X}) after the copy there was left out: an older image was read",
                    target, kept.dest, from, to);
    }
    rows_read |= rows;
    if (read_said++ < 8) {
        LOG_INFO(HW_GPU,
                 "The scene drawn twice at {:08X}: {} of the {} rows of tiles its first image is "
                 "kept in at {:08X} are read by more than the blending and are copied where the "
                 "game has it ({:08X} to {:08X} read by {})",
                 target, std::popcount(rows_read), kept.rows, kept.dest, from, to, by);
    }
    put_off_said = false;
}

void TwinPassRule::WatchTextures(DrawFacts& facts) {
    using Format = Pica::TexturingRegs::TextureFormat;
    const Pica::RegsInternal& regs = facts.Regs();
    const auto textures = regs.texturing.GetTextures();
    DrawTextureRows rows;
    bool rows_asked = false;
    bool rows_known = false;
    for (u32 unit = 0; unit < textures.size(); unit++) {
        const auto& texture = textures[unit];
        if (!texture.enabled) {
            continue;
        }
        const PAddr base = texture.config.GetPhysicalAddress();
        const u32 width = texture.config.width;
        const u32 height = texture.config.height;
        const u32 nibbles = NibblesOf(texture.format);
        PAddr from = base;
        PAddr to = base + width * height * nibbles / 2;
        if (NewRowsRead(from, to) == 0) {
            continue;
        }
        // Its memory reaches into where the image is kept, which need not mean that it is read:
        // a game gives its buffers as larger than they are, and then the scene's own, taken as
        // a texture, ends where the kept image begins. So the rows the draw reads are worked
        // out where that can be done: a draw of two triangles at the most whose coordinates go
        // in a straight line with its rows. (Rows of tiles of 8x8 pixels, the topmost first.)
        const bool in_tiles =
            texture.format != Format::ETC1 && texture.format != Format::ETC1A4 &&
            (unit != 0 || texture.config.type == Pica::TexturingRegs::TextureConfig::Texture2D) &&
            height % 8 == 0;
        bool rows_worked_out = false;
        float low_row = 0.f;
        float high_row = 0.f;
        if (in_tiles && regs.pipeline.num_vertices <= 6) {
            if (!rows_asked) {
                rows_asked = true;
                rows_known = facts.TextureRows(rows);
            }
            const u32 set = unit == 2 && regs.texturing.main_config.texture2_use_coord1 ? 1 : unit;
            if (rows_known && rows.known[set]) {
                rows_worked_out = true;
                const auto viewport = regs.rasterizer.GetViewportRect();
                const float tall = static_cast<float>(height);
                const float one =
                    rows.scale[set] * static_cast<float>(viewport.bottom) + rows.offset[set];
                const float other =
                    rows.scale[set] * static_cast<float>(viewport.top) + rows.offset[set];
                // Pixels take their texels from their middles, half a row of the target in from
                // its edges, and filtering reaches half a texel around that: beyond the rows the
                // edges come to only where a texel is spread over more than a row of the target
                const float texels_a_row = std::abs(rows.scale[set]) * tall;
                const float beyond = std::max(0.f, 0.5f * (1.f - texels_a_row)) + 1.f / 64.f;
                const float low = std::min(one, other) * tall - beyond;
                const float high = std::max(one, other) * tall + beyond;
                low_row = low;
                high_row = high;
                if (low >= -1.f && high <= tall + 1.f) {
                    // (Whole texels: a sixteenth of one is how far the arithmetic may be out)
                    const u32 first =
                        static_cast<u32>(std::clamp(std::floor(low + 1.f / 16.f), 0.f, tall));
                    const u32 last =
                        static_cast<u32>(std::clamp(std::ceil(high - 1.f / 16.f), 0.f, tall));
                    const u32 tile_row_bytes = width * 8 * nibbles / 2;
                    from = base + (height - last) / 8 * tile_row_bytes;
                    to = base + (height - first + 7) / 8 * tile_row_bytes;
                }
            }
        }
        if (NewRowsRead(from, to) != 0) {
            NoteRead(from, to,
                     fmt::format("texture {} ({:08X}, {}x{}, format {}, type {}) of a draw of {} "
                                 "vertices to {:08X}, its rows {}",
                                 unit, base, width, height, static_cast<u32>(texture.format),
                                 static_cast<u32>(texture.config.type.Value()),
                                 static_cast<u32>(regs.pipeline.num_vertices),
                                 regs.framebuffer.framebuffer.GetColorBufferPhysicalAddress(),
                                 rows_worked_out
                                     ? fmt::format("{:.2f} to {:.2f}", low_row, high_row)
                                     : std::string{"not known"}));
        }
    }
}

bool TwinPassRule::PutsOffCopy(DrawFacts& facts) {
    if (pending) {
        // (Not reached as frames go: a copy is carried out or dropped before the next one)
        CarryOutCopy("another copy comes");
    }
    DrawPixelCopy copy;
    if (!facts.CopiesPixels(copy) || copy.rows > 64) {
        kept = {};
        keep_frames = 0;
        rows_read = 0;
        rows_stale = 0;
        return false;
    }
    if (copy.source != kept.source || copy.dest != kept.dest || copy.row_bytes != kept.row_bytes ||
        copy.stride_bytes != kept.stride_bytes || copy.rows != kept.rows) {
        kept = copy;
        keep_frames = 0;
        rows_read = 0;
        rows_stale = 0;
    }
    keep_frames = std::min(keep_frames + 1, 1u << 20);
    // Only once the second pass is left out, and only the rows that nothing but the blending
    // has read in the frames it took to find that out
    const u64 all = copy.rows == 64 ? ~u64{0} : (u64{1} << copy.rows) - 1;
    const bool puts_off =
        compared && frames_alike >= FRAMES_ALIKE && keep_frames > FRAMES_ALIKE &&
        (rows_read & all) != all && !verifying &&
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::KeepSecondScenePass) == 0 &&
        (Common::TraceMarkers::Experiments4() & Common::TraceMarkers::KeepSceneCopy) == 0;
    if (!puts_off) {
        return false;
    }
    if (!put_off_said) {
        put_off_said = true;
        LOG_INFO(HW_GPU,
                 "The scene drawn twice at {:08X}: the copy that keeps its first image at "
                 "{:08X} is put off from here on for {} of its {} rows of tiles ({} bytes "
                 "each), which nothing but the blending reads",
                 target, copy.dest, std::popcount(all & ~rows_read), copy.rows, copy.row_bytes);
    }
    // What is read elsewhere is copied where the game has it
    CopyRows(rows_read & all);
    rows_stale &= ~rows_read;
    rows_held = all & ~rows_read;
    pending = true;
    return true;
}

void TwinPassRule::EndRuns() {
    if (phase == Phase::Copied || phase == Phase::Second) {
        // Not the pattern: nothing but draws lies between the copy and the blending
        if (frames_alike >= FRAMES_ALIKE) {
            LOG_INFO(HW_GPU,
                     "The scene drawn twice at {:08X} is no longer: a fill or a transfer "
                     "came within its second pass ({} draws of it were left out)",
                     target, left_out_now);
        }
        frames_alike = 0;
    }
    phase = Phase::Idle;
    verifying = false;
    run_target = 0;
    run_draws = 0;
}

TwinPassRule::FirstDraw::FirstDraw(DrawFacts& facts, bool clears) : draw{facts, clears} {
    if (!clears) {
        draw.state = facts.StateHashButLightVectors();
        num_lights = LightsOf(facts, lights);
    }
}

u32 TwinPassRule::LightsOf(DrawFacts& facts, std::array<std::array<float, 6>, 8>& lights) {
    const auto& lighting = facts.Regs().lighting;
    if (lighting.disable) {
        return 0;
    }
    const u32 count = lighting.max_light_index + 1;
    for (u32 index = 0; index < count; index++) {
        const auto& light = lighting.light[lighting.light_enable.GetNum(index)];
        const Pica::UsedOfLight used = Pica::UsedOf(lighting, index);
        lights[index] = {};
        if (used.vector) {
            lights[index][0] = Pica::f16::FromRaw(light.x).ToFloat32();
            lights[index][1] = Pica::f16::FromRaw(light.y).ToFloat32();
            lights[index][2] = Pica::f16::FromRaw(light.z).ToFloat32();
        }
        if (used.spot) {
            lights[index][3] = static_cast<float>(light.spot_x) / 2047.f;
            lights[index][4] = static_cast<float>(light.spot_y) / 2047.f;
            lights[index][5] = static_cast<float>(light.spot_z) / 2047.f;
        }
    }
    return count;
}

float TwinPassRule::LightShift(const FirstDraw& record, DrawFacts& facts) {
    std::array<std::array<float, 6>, 8> lights;
    const u32 count = LightsOf(facts, lights);
    if (count != record.num_lights) {
        return std::numeric_limits<float>::infinity();
    }
    float largest = 0.f;
    for (u32 index = 0; index < count; index++) {
        // Where it is, and where it points
        for (u32 part = 0; part < 6; part += 3) {
            float scale = 1e-4f;
            float apart = 0.f;
            for (u32 i = part; i < part + 3; i++) {
                scale = std::max(scale, std::abs(record.lights[index][i]));
                apart = std::max(apart, std::abs(lights[index][i] - record.lights[index][i]));
                if (!(lights[index][i] == lights[index][i]) ||
                    !(record.lights[index][i] == record.lights[index][i])) {
                    return std::numeric_limits<float>::infinity();
                }
            }
            largest = std::max(largest, apart / scale);
        }
    }
    return largest;
}

bool TwinPassRule::IsTwinOf(const FirstDraw& first_draw, bool clears, DrawFacts& facts) {
    const DrawRecord& record = first_draw.draw;
    if (record.clear != clears) {
        return false;
    }
    if (clears) {
        return record.state == facts.StateHash(true);
    }
    if (record.state != facts.StateHashButLightVectors() ||
        !(LightShift(first_draw, facts) <= MAX_SHIFT)) {
        return false;
    }
    const UniformDifference difference = CompareUniforms(record, facts, MAX_DIFFERING, MAX_SHIFT);
    if (difference.differing > MAX_DIFFERING || !(difference.largest_shift <= MAX_SHIFT)) {
        return false;
    }
    largest_shift = std::max(largest_shift, difference.largest_shift);
    most_differing = std::max(most_differing, difference.differing);
    return true;
}

void TwinPassRule::ExplainNoTwin(bool clears, DrawFacts& facts) {
    // One of them a second is enough
    const auto now_is = std::chrono::steady_clock::now();
    if (explained >= 300 || (explained != 0 && now_is - last_explained < std::chrono::seconds{1})) {
        return;
    }
    explained++;
    last_explained = now_is;
    const Pica::RegsInternal& regs = facts.Regs();
    std::string why;
    if (at >= first.size()) {
        why = fmt::format("the first pass has only {} draws on record", first.size());
    } else {
        const DrawRecord& record = first[at].draw;
        const u64 state = clears ? facts.StateHash(true) : facts.StateHashButLightVectors();
        if (record.clear != clears) {
            why = fmt::format("it {} all of its viewport, its counterpart {}",
                              clears ? "overwrites" : "does not overwrite",
                              record.clear ? "does" : "does not");
        } else if (record.state != state) {
            why = "registers differ:";
            u32 listed = 0;
            if (at < first_regs.size()) {
                const std::vector<u32>& before = first_regs[at];
                const auto& now = regs.reg_array;
                facts.ForStateRegisters(clears, [&](u32 from, u32 to) {
                    for (u32 i = from; i < to && i < before.size() && listed < 24; i++) {
                        if (before[i] != now[i]) {
                            why += fmt::format(" {:03X}: {:08X}->{:08X}", i, before[i], now[i]);
                            listed++;
                        }
                    }
                });
            }
            if (listed == 0) {
                why += " none of those that are compared now, so the vertex shader's program, the "
                       "fog table or which registers are in use";
            }
        } else if (const float shift = LightShift(first[at], facts); !(shift <= MAX_SHIFT)) {
            why = fmt::format("its lights are off by {:.4f}", shift);
            std::array<std::array<float, 6>, 8> now_lights;
            const u32 count = LightsOf(facts, now_lights);
            const auto& lighting = regs.lighting;
            why += fmt::format(" (configuration {:08X} {:08X}, inputs {:08X}, {} lights, {} before)",
                               regs.reg_array[0x1C3], lighting.config1.raw,
                               regs.reg_array[0x1D1], count, first[at].num_lights);
            for (u32 i = 0; i < std::min(count, first[at].num_lights); i++) {
                const u32 num = lighting.light_enable.GetNum(i);
                const auto& light = lighting.light[num];
                const auto& was = first[at].lights[i];
                const auto& is = now_lights[i];
                why += fmt::format(
                    "; light {} {}{} colours {:08X} {:08X} {:08X} {:08X}: ({:.4f} {:.4f} {:.4f}) "
                    "spot ({:.4f} {:.4f} {:.4f}) -> ({:.4f} {:.4f} {:.4f}) spot ({:.4f} {:.4f} "
                    "{:.4f})",
                    num, light.config.directional ? "directional" : "with a place",
                    lighting.IsSpotAttenDisabled(num) ? "" : ", a spot",
                    regs.reg_array[0x140 + num * 0x10], regs.reg_array[0x141 + num * 0x10],
                    regs.reg_array[0x142 + num * 0x10], regs.reg_array[0x143 + num * 0x10], was[0],
                    was[1], was[2], was[3], was[4], was[5], is[0], is[1], is[2], is[3], is[4],
                    is[5]);
            }
        } else {
            const UniformDifference difference =
                CompareUniforms(record, facts, 96, std::numeric_limits<float>::infinity());
            const DrawFacts::UniformSet& read = facts.UniformsRead();
            const DrawFacts::FloatUniforms& now = facts.Uniforms();
            std::string which;
            u32 listed = 0;
            for (u32 i = 0; i < now.size() && listed < 6; i++) {
                if ((read[i / 64] >> (i % 64) & 1) == 0 ||
                    std::memcmp(&now[i], &record.uniforms[i], sizeof(now[i])) == 0) {
                    continue;
                }
                listed++;
                which +=
                    fmt::format(" c{} ({:.4f} {:.4f} {:.4f} {:.4f} -> {:.4f} {:.4f} {:.4f} {:.4f})",
                                i, record.uniforms[i].x.ToFloat32(),
                                record.uniforms[i].y.ToFloat32(), record.uniforms[i].z.ToFloat32(),
                                record.uniforms[i].w.ToFloat32(), now[i].x.ToFloat32(),
                                now[i].y.ToFloat32(), now[i].z.ToFloat32(), now[i].w.ToFloat32());
            }
            why = fmt::format("of the {} float uniforms its shader reads {} differ, by {:.4f} "
                              "of what is around them at the most:{}",
                              std::popcount(read[0]) + std::popcount(read[1]), difference.differing,
                              difference.largest_shift, which);
        }
    }
    LOG_INFO(HW_GPU, "Second pass at {:08X}: draw {} of {} ({} vertices) is no twin: {}", target,
             at, first_draws, static_cast<u32>(regs.pipeline.num_vertices), why);
}

bool TwinPassRule::LeavesOut(DrawFacts& facts) {
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;
    const Pica::RegsInternal& regs = facts.Regs();
    const PAddr color = regs.framebuffer.framebuffer.GetColorBufferPhysicalAddress();
    const auto& pipeline = regs.pipeline;
    const auto& texturing = regs.texturing;
    const auto& merger = regs.framebuffer.output_merger;
    // A quad that samples one texture: what copies an image, or blends one over another
    const bool quad =
        pipeline.num_vertices == 4 && pipeline.use_gs == Pica::PipelineRegs::UseGS::No;
    const PAddr sampled =
        quad && texturing.main_config.texture0_enable ? texturing.texture0.GetPhysicalAddress() : 0;
    const bool replaces =
        !merger.alphablend_enable || (merger.alpha_blending.factor_source_rgb == BlendFactor::One &&
                                      merger.alpha_blending.factor_dest_rgb == BlendFactor::Zero);
    // Whether the draw overwrites all of its viewport (a clear done with a quad). Asked only
    // where a draw is recorded or compared: it may shade the vertices.
    const auto clears = [&facts] { return facts.MayOverwriteColour() && facts.CoversViewport(); };

    if (phase == Phase::Copied) {
        if (color == target) {
            phase = Phase::Second;
            at = 0;
            left_out_now = 0;
            twins = compared;
            leaving_out = compared && frames_alike >= FRAMES_ALIKE && !verifying &&
                          (Common::TraceMarkers::Experiments3() &
                           Common::TraceMarkers::KeepSecondScenePass) == 0;
        } else {
            phase = Phase::Idle;
        }
    }

    if (phase == Phase::Second) {
        if (color == target && quad && sampled == keep && sampled != 0 && !replaces) {
            // The quad that blends the first image over the second
            const bool whole = at == first_draws;
            const u32 apart = at > first_draws ? at - first_draws : first_draws - at;
            if (apart <= first_draws / 8) {
                // The bare pattern: worth comparing draw by draw from the next frame on
                if (watched_target != target) {
                    LOG_INFO(HW_GPU,
                             "A scene that may be drawn twice: runs of {} and {} draws to {:08X} "
                             "with a copy to {:08X} between them and a blend of it after",
                             first_draws, at, target, keep);
                }
                watched_target = target;
            }
            if (compared) {
                const bool alike = twins && whole;
                if (alike && ++frames_alike == FRAMES_ALIKE) {
                    LOG_INFO(HW_GPU,
                             "The game draws its scene twice at {:08X} and blends the two images "
                             "(kept at {:08X}): {} draws each, every one of the second pass like "
                             "the one at its place in the first but for {} float uniforms at "
                             "the most, off by {:.4f} of what is around them at the most. The "
                             "second pass is left out from here on.",
                             target, keep, first_draws, most_differing, largest_shift);
                } else if (!alike) {
                    if (frames_alike >= FRAMES_ALIKE) {
                        LOG_INFO(HW_GPU,
                                 "The scene drawn twice at {:08X}: the second pass was not like "
                                 "the first this time ({} draws against {}, {} left out)",
                                 target, at, first_draws, left_out_now);
                    }
                    frames_alike = 0;
                }
                frames_alike = std::min(frames_alike, 1u << 20);
            }
            const bool leave_out = leaving_out && whole && left_out_now == at;
            blending = true;
            if (verifying) {
                // Both passes were drawn and the blending is about to be: measured at the next
                // thing the rule is told of, where every draw of the second pass was a twin
                // (the frame is one the rule would have left the pass out of) and the copy
                // between the passes is nothing but a copy
                verifying = false;
                apart_pending = twins && whole && kept.rows != 0;
            }
            if (leave_out && pending) {
                // Nobody reads what the copy would have kept
                pending = false;
                rows_stale |= rows_held;
                rows_held = 0;
            }
            phase = Phase::Idle;
            run_target = color;
            run_draws = 1;
            return leave_out;
        }
        if (color == target) {
            // A draw of the second pass
            bool is_twin = false;
            const bool as_clear = twins ? clears() : false;
            if (twins && at < first.size()) {
                is_twin = IsTwinOf(first[at], as_clear, facts);
            }
            if (!is_twin) {
                // (Why a pass that was left out is not any more is always said)
                if (twins && (frames_alike >= FRAMES_ALIKE ||
                              (Common::TraceMarkers::Experiments3() &
                               Common::TraceMarkers::ExplainScenePasses) != 0)) {
                    ExplainNoTwin(as_clear, facts);
                }
                twins = false;
                leaving_out = false;
            }
            at++;
            if (is_twin && leaving_out) {
                left_out_now++;
                return true;
            }
            return false;
        }
        // The second run ended without the blending: not the pattern
        if (frames_alike >= FRAMES_ALIKE) {
            LOG_INFO(HW_GPU,
                     "The scene drawn twice at {:08X} is no longer: its second pass "
                     "ended without the blending ({} draws of it were left out)",
                     target, left_out_now);
        }
        frames_alike = 0;
        phase = Phase::Idle;
        run_target = 0;
    }

    if (color != run_target) {
        if (phase == Phase::First && quad && sampled == run_target && sampled != 0 && replaces &&
            run_draws >= MIN_DRAWS) {
            // The quad that copies what the run drew to somewhere else
            target = run_target;
            keep = color;
            first_draws = run_draws;
            compared = first.size() == run_draws;
            // Now and then, where the second pass would be left out: it and the blending are
            // drawn after all, the copy between the passes is not put off, and the two images
            // are measured against each other (RuleVerify::Apart)
            verifying = verify != nullptr && watched_target == target && compared &&
                        frames_alike >= FRAMES_ALIKE && verify->Due();
            const bool put_off = watched_target == target && PutsOffCopy(facts);
            if (verifying) {
                const u32 span =
                    kept.rows == 0 ? 0 : (kept.rows - 1) * kept.stride_bytes + kept.row_bytes;
                verifying = span != 0 && verify->Keep(kept.source, kept.source + span);
            }
            if (!put_off) {
                // The draw makes all of it anew
                rows_stale = 0;
            }
            phase = Phase::Copied;
            run_target = color;
            run_draws = 1;
            return put_off;
        }
        phase = Phase::First;
        run_target = color;
        run_draws = 0;
        first.clear();
        first_regs.clear();
    }
    if (phase == Phase::First) {
        if (color == watched_target && first.size() == run_draws && run_draws < MAX_DRAWS) {
            first.emplace_back(facts, clears());
            if (first_regs.size() < KEPT_REGISTERS ||
                (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::ExplainScenePasses) !=
                    0) {
                first_regs.emplace_back(regs.reg_array.begin(), regs.reg_array.end());
            }
        }
        run_draws++;
    }
    return false;
}

} // namespace VideoCore
