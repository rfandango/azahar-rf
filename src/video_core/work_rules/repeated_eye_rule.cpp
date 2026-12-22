// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <string>
#include <fmt/format.h>
#include "common/logging/log.h"
#include "common/trace_markers.h"
#include "video_core/frame_state_dump.h"
#include "video_core/pica/regs_external.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/work_rules/repeated_eye_rule.h"

namespace VideoCore {

Vote RepeatedEyeRule::OnDraw(DrawFacts& facts) {
    just_set_copied = false;
    if (!allowed) {
        return Vote::Carry;
    }
    if (facts.IsImmediate()) {
        // A triangle that is not on record and cannot be compared
        const PAddr color = facts.Regs().framebuffer.framebuffer.GetColorBufferPhysicalAddress();
        if (phase != Phase::Idle && color == target) {
            EndPass("a triangle given vertex by vertex was drawn to its target");
        }
        return Vote::Carry;
    }
    return LeavesOut(facts) ? Vote::Redundant : Vote::Carry;
}

void RepeatedEyeRule::EndPass(const char* why) {
    just_set_copied = false;
    verifying = false;
    if (phase == Phase::Closed || phase == Phase::Second) {
        if (frames_alike >= FRAMES_ALIKE) {
            LOG_INFO(HW_GPU,
                     "The image drawn twice at {:08X} is no longer: {} ({} draws of the second "
                     "run were left out)",
                     target, why, left_out_now);
        }
        frames_alike = 0;
    }
    phase = Phase::Idle;
}

std::string RepeatedEyeRule::DifferingRegister(DrawFacts& facts) const {
    return at < first_registers.size() ? DifferingRegisters(facts, first_registers[at])
                                       : std::string{"registers or the vertex shader differ"};
}

bool RepeatedEyeRule::LeavesOut(DrawFacts& facts) {
    const Pica::RegsInternal& regs = facts.Regs();
    const auto& framebuffer = regs.framebuffer.framebuffer;
    const PAddr color = framebuffer.GetColorBufferPhysicalAddress();
    // The size of the viewport both ways and its corner
    const auto& array = regs.reg_array;
    const std::array<u32, 3> draw_viewport{array[0x41], array[0x43], array[0x68]};
    const bool to_target = color == target && draw_viewport == viewport;
    // Runs with no clear (see the class): what is watched for, and whether this is the first
    // draw after an image was taken out of the target the game draws twice
    last_color = color;
    last_color_end = color + framebuffer.GetWidth() * framebuffer.GetHeight() *
                                 Pica::FramebufferRegs::BytesPerColorPixel(framebuffer.color_format);
    last_viewport = draw_viewport;
    if (watched_went_left && color == watched && draw_viewport == watched_viewport) {
        watched_again = true;
    }
    const bool to_twice = color != 0 && color == twice_target && frame_number < twice_until;
    // (A run to another target that is on record ends with this draw: a shadow map drawn
    // before the eye's image, from a clear of its own)
    const bool free_to_begin = phase == Phase::Idle || (phase == Phase::First && !to_target);
    const bool begins_unclear =
        free_to_begin && to_twice && draw_viewport == twice_viewport && taken_out;
    if (to_twice) {
        taken_out = false;
    }
    // Nothing is followed and this draw is no clear by its registers: nothing to do. (Whether
    // its triangles cover the viewport is asked only then, which may shade them.)
    const bool may_clear = facts.MayOverwriteColour() && facts.MayOverwriteDepth();
    if (phase == Phase::Idle && !may_clear && !begins_unclear) {
        return false;
    }
    bool clears = may_clear && color != 0 && facts.CoversViewportExactly();
    bool mesh_clears = false;
    if (!clears && may_clear && color != 0 && facts.CoverTestIsCostly()) {
        // A backdrop mesh may be the clear (see the class)
        if (phase == Phase::Closed) {
            // The first run's backdrop once more, by its registers: compared with it below
            // like every draw of a second run
            mesh_clears = to_target && first_is_mesh && !first.empty() &&
                          first.front().state == facts.StateHash(false);
        } else if (phase != Phase::Second &&
                   (frames_alike != 0 || frame_number % MESH_ASKED_EVERY == 0)) {
            // The backdrop that covered the viewport a few frames ago, by its registers, is
            // taken to cover it now (its matrix moves with the camera): asked afresh one
            // frame in MESH_TRUSTED_FOR
            const u64 state = facts.StateHash(false);
            if (state == backdrop_state && frame_number - backdrop_frame < MESH_TRUSTED_FOR) {
                mesh_clears = true;
            } else {
                mesh_clears = facts.CoversViewport();
                backdrop_state = mesh_clears ? state : 0;
                backdrop_frame = frame_number;
            }
        }
        clears = mesh_clears;
    }

    if (phase == Phase::Closed) {
        // (A run that began with no clear is begun again by any draw to its target)
        if ((clears || first_unclear) && to_target) {
            phase = Phase::Second;
            at = 0;
            left_out_now = 0;
            repeats = true;
            copied_at = NO_COPY;
            // (not while this run is drawn to be checked, nor for a while after a check failed)
            leaving_out = frames_alike >= FRAMES_ALIKE && alike_target == target && !verifying &&
                          frame_number >= held_until &&
                          (Common::TraceMarkers::Experiments3() &
                           Common::TraceMarkers::KeepRepeatedPass) == 0;
        } else {
            // Something else is drawn once the image was taken out: no second run of it. Not
            // a contradiction, a frame of one image goes this way.
            phase = Phase::Idle;
        }
    }

    if (phase == Phase::Second) {
        if (to_target) {
            if (copied_at != NO_COPY && repeats) {
                // A copy read the target before this draw of the run: what it would have found
                // there was not yet the image the first run made
                if (explained < 2) {
                    explained++;
                    LOG_INFO(HW_GPU,
                             "Second run at {:08X}: a copy read the target before draw {} of {}: "
                             "no repetition that can be left out",
                             target, at, first.size());
                }
                repeats = false;
                leaving_out = false;
            }
            const bool known = at < first.size();
            const bool same_state = repeats && known && first[at].state == facts.StateHash(false);
            UniformDifference uniforms;
            // A draw that was given other uniforms may put out the same for all that. The
            // first draw of a run does: its shader reads uniforms the game does not set for
            // it, and they hold what the draw before left, which is another draw before each
            // of the two runs (New Super Mario Bros. 2: the bottom screen's last draw before
            // the first run, the scene's last before the second).
            bool same_output = false;
            if (same_state) {
                uniforms = CompareUniforms(first[at], facts, 96, MAX_SAME_SHIFT);
                if (uniforms.differing != 0 && first[at].has_output) {
                    u64 output = 0;
                    same_output = facts.OutputHash(output) && output == first[at].output;
                }
            }
            // The clear a run begins with, a few vertices that are not lit: what its vertex
            // shader puts out and what its fragments go by say all there is to it, whatever
            // else the shader's registers hold. (The Legend of Zelda: A Link Between Worlds,
            // indoors: an int uniform of the shader, by which the clear's program counts no
            // loop, holds 2 before the first run, left by the bottom screen's last draw, and 1
            // before the second, left by the scene's.)
            bool same_clear = false;
            if (repeats && known && !same_state && at == 0 && clears && !mesh_clears &&
                first_clear_state != 0 && first[0].has_output && regs.lighting.disable &&
                first_clear_state == facts.StateHash(true)) {
                u64 output = 0;
                same_clear = facts.OutputHash(output) && output == first[0].output;
            }
            // Uniforms that differ by less than can show count as the same (MAX_SAME_SHIFT)
            const bool within_reach =
                uniforms.differing != 0 && uniforms.largest_shift <= MAX_SAME_SHIFT;
            const u32 differing = same_output || within_reach ? 0 : uniforms.differing;
            const bool same = (same_state && differing == 0) || same_clear;
            if (!same) {
                const u32 lines = (Common::TraceMarkers::Experiments3() &
                                   Common::TraceMarkers::ExplainScenePasses) != 0
                                      ? 12
                                      : 2;
                if (repeats && explained < lines) {
                    explained++;
                    LOG_INFO(HW_GPU,
                             "Second run at {:08X}: draw {} of {} ({} vertices) does not repeat "
                             "the first run: {}",
                             target, at, first.size(), static_cast<u32>(regs.pipeline.num_vertices),
                             !known ? std::string{"the first run had no more draws"}
                             : differing != 0
                                 ? fmt::format("float uniform {} of those its shader reads "
                                               "differs: {} {} {} {} in the first run, {} {} {} "
                                               "{} now, a shift of {:.3g} of its matrix{}",
                                               uniforms.first, uniforms.was[0], uniforms.was[1],
                                               uniforms.was[2], uniforms.was[3], uniforms.is[0],
                                               uniforms.is[1], uniforms.is[2], uniforms.is[3],
                                               uniforms.largest_shift,
                                               first[at].has_output
                                                   ? ", and it does not put out the same either"
                                                   : "")
                                 : DifferingRegister(facts));
                }
                repeats = false;
                leaving_out = false;
            }
            at++;
            if (same && leaving_out) {
                left_out_now++;
                return true;
            }
            return false;
        }
        EndPass("a draw to another target or viewport came within its second run");
    }

    const auto record = [&](bool with_output) {
        first.emplace_back(facts, false);
        if ((Common::TraceMarkers::Experiments3() & Common::TraceMarkers::ExplainScenePasses) !=
            0) {
            KeepStateRegisters(facts, first_registers.emplace_back());
        }
        if (with_output) {
            first.back().has_output = facts.OutputHash(first.back().output);
        }
        for (const auto& texture : regs.texturing.GetTextures()) {
            if (!texture.enabled) {
                continue;
            }
            const PAddr address = texture.config.GetPhysicalAddress();
            if (std::find(sampled.begin(), sampled.end(), address) != sampled.end()) {
                continue;
            }
            if (sampled.size() < MAX_SAMPLED) {
                sampled.push_back(address);
            } else {
                too_many_sampled = true;
            }
        }
    };
    // (A clear within a run that began with none is one more draw of that run)
    const bool within_unclear = phase == Phase::First && first_unclear && to_target;
    if ((clears && !within_unclear) || begins_unclear) {
        // A run begins
        phase = Phase::First;
        target = color;
        target_end =
            color + framebuffer.GetWidth() * framebuffer.GetHeight() *
                        Pica::FramebufferRegs::BytesPerColorPixel(framebuffer.color_format);
        viewport = draw_viewport;
        first.clear();
        first_registers.clear();
        first_is_mesh = mesh_clears;
        first_unclear = !clears;
        first_clear_state =
            clears && !mesh_clears && regs.lighting.disable ? facts.StateHash(true) : 0;
        sampled.clear();
        too_many_sampled = false;
        // (What the clear puts out is kept: see where the second run is compared)
        record(true);
        return false;
    }
    if (phase == Phase::First) {
        if (to_target && first.size() < MAX_DRAWS) {
            record(false);
        } else {
            phase = Phase::Idle;
        }
    }
    return false;
}

Vote RepeatedEyeRule::OnTransfer(const TransferFacts& facts) {
    just_set_copied = false;
    if (!allowed) {
        return Vote::Carry;
    }
    // Runs with no clear (see the class): an image is taken out of the target that is drawn
    // twice; and the watch for a game that draws one twice, once for each eye
    if (facts.source < twice_target_end && twice_target < facts.source_end) {
        taken_out = true;
    }
    if (last_color != 0 && facts.source < last_color_end && last_color < facts.source_end) {
        if (eyes.IsLeft(facts.dest, facts.dest_end)) {
            watched = last_color;
            watched_end = last_color_end;
            watched_viewport = last_viewport;
            watched_went_left = true;
            watched_again = false;
        } else if (watched_went_left && watched_again && last_color == watched &&
                   last_viewport == watched_viewport &&
                   eyes.IsRight(facts.dest, facts.dest_end)) {
            if (frame_number >= twice_until) {
                LOG_INFO(HW_GPU,
                         "The game draws to {:08X} for each eye in turn: runs to it are followed "
                         "from the first draw after its image is taken out",
                         watched);
            }
            twice_target = watched;
            twice_target_end = watched_end;
            twice_viewport = watched_viewport;
            twice_until = frame_number + TWICE_FOLLOWED_FOR;
            watched_went_left = false;
        }
    }
    if (phase == Phase::Idle) {
        return Vote::Carry;
    }
    if (facts.dest < target_end && target < facts.dest_end) {
        EndPass("a transfer wrote to its target");
        return Vote::Carry;
    }
    // What the draws sample has to be the same for both runs
    bool feeds = too_many_sampled;
    for (const PAddr address : sampled) {
        feeds = feeds || (address >= facts.dest && address < facts.dest_end);
    }
    if (feeds) {
        CITRA_FRAME_DUMP("  a run of {} draws from a clear is not followed: {}", first.size(),
                         too_many_sampled ? "it samples too many textures"
                                          : "this writes to a texture of its draws");
        EndPass("a transfer wrote to a texture of its draws");
        return Vote::Carry;
    }
    if (!(facts.source < target_end && target < facts.source_end)) {
        return Vote::Carry;
    }
    // The image is taken out of the target. The two runs that are the same image are those
    // of the two eyes: the first goes to a buffer the top screen shows to the left eye, the
    // second to one it shows to the right eye.
    const PAddr dest = facts.dest;
    const bool left_eyes = eyes.IsLeft(dest, facts.dest_end);
    const bool right_eyes = eyes.IsRight(dest, facts.dest_end);
    if ((Common::TraceMarkers::Experiments3() & Common::TraceMarkers::ExplainScenePasses) != 0 &&
        explained_eyes < 8 && !left_eyes && !right_eyes) {
        explained_eyes++;
        const auto list = [](const std::array<PAddr, 8>& shown) {
            std::string text;
            for (const PAddr address : shown) {
                if (address != 0) {
                    text += fmt::format(" {:08X}", address);
                }
            }
            return text.empty() ? std::string{" none"} : text;
        };
        LOG_INFO(HW_GPU,
                 "The image of a run of {} draws at {:08X} is taken to {:08X}-{:08X}, which is "
                 "no buffer of either eye as the rule knows them: left{}; right{}",
                 first.size(), target, facts.dest, facts.dest_end, list(eyes.left),
                 list(eyes.right));
    }
    switch (phase) {
    case Phase::First:
        if (left_eyes) {
            CITRA_FRAME_DUMP("  a run of {} draws from a clear made the left eye's image",
                             first.size());
            phase = Phase::Closed;
            first_went_to = dest;
            // Now and then, where the second run would be left out: it is drawn after all,
            // and the image it leaves held against the one the first run left, kept here
            verifying = verify != nullptr && frames_alike >= FRAMES_ALIKE &&
                        alike_target == target && frame_number >= held_until && verify->Due() &&
                        verify->Keep(target, target_end);
        } else {
            CITRA_FRAME_DUMP("  a run of {} draws from a clear, but not for a buffer of the "
                             "left eye",
                             first.size());
            phase = Phase::Idle;
        }
        break;
    case Phase::Second: {
        if (!left_eyes && !right_eyes) {
            // The image is taken elsewhere as well (a texture the bottom screen shows): it
            // stays a second run if no draw of it comes after this (see the class)
            if (copied_at == NO_COPY) {
                copied_at = at;
                just_set_copied = true;
            }
            break;
        }
        const bool to_right_eye = dest != first_went_to && right_eyes;
        const bool whole = repeats && at == first.size();
        CITRA_FRAME_DUMP("  the second run: {} draws against {}, {}, {} left out, {}for a buffer "
                         "of the right eye",
                         at, first.size(), repeats ? "all of them repeats" : "not all repeats",
                         left_out_now, to_right_eye ? "" : "not ");
        if (whole && to_right_eye && verifying) {
            verifying = false;
            if (verify->Differs(Name(), target, target_end)) {
                held_until = frame_number + HELD_AFTER_CHECK;
                EndPass("its second run, drawn to be checked, made another image than its first");
                break;
            }
        }
        if (whole && to_right_eye) {
            if (alike_target != target) {
                alike_target = target;
                frames_alike = 0;
            }
            completed = true;
            if (++frames_alike == FRAMES_ALIKE && frame_number >= held_until) {
                LOG_INFO(HW_GPU,
                         "The game draws the image of the top screen twice at {:08X}, once for "
                         "each eye, and the two are the same: {} draws {} each, every "
                         "one of the second run with the registers and the uniforms of the one "
                         "at its place in the first. The second run is left out from here on.",
                         target, first.size(),
                         first_unclear ? "from the first after its image was taken out"
                                       : "from a clear");
            }
            frames_alike = std::min(frames_alike, 1u << 20);
            phase = Phase::Idle;
        } else {
            EndPass(!to_right_eye ? "its second image did not go to the right eye's buffer"
                                  : "its second run was not like the first");
        }
        break;
    }
    default:
        // Closed: the same image is taken out once more
        break;
    }
    return Vote::Carry;
}

Vote RepeatedEyeRule::OnFill(const FillFacts& facts) {
    just_set_copied = false;
    if (!allowed) {
        return Vote::Carry;
    }
    if (phase != Phase::Idle && facts.start < target_end && target < facts.end) {
        EndPass("a fill of its target came between");
    }
    return Vote::Carry;
}

void RepeatedEyeRule::OnUnseen() {
    if (just_set_copied) {
        copied_at = NO_COPY;
        just_set_copied = false;
    }
}

void RepeatedEyeRule::OnFrameEnd(const FrameFacts& facts) {
    just_set_copied = false;
    if (!completed) {
        if (frames_alike >= FRAMES_ALIKE) {
            LOG_INFO(HW_GPU,
                     "The image drawn twice at {:08X} is no longer: a frame went by without it",
                     alike_target);
        }
        frames_alike = 0;
    }
    completed = false;
    frame_number++;
    // Runs are not paired across frames
    phase = Phase::Idle;
    verifying = false;
    watched_went_left = false;
    watched_again = false;
    eyes.Remember(facts.top_screen);
    // (While it may not leave anything out it follows nothing: a frame without a second run
    // that repeats has what was learned forgotten, above)
    allowed = facts.second_eye_rules;
}

} // namespace VideoCore
