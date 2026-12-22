// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <string>
#include <vector>
#include "video_core/work_rules/draw_record.h"
#include "video_core/work_rules/eye_buffers.h"

namespace VideoCore {

/**
 * The right eye's run of draws where it repeats the left eye's.
 *
 * A game in stereoscopic mode draws the top screen twice into one target, each time from a
 * clear, and has each image taken out of it by a display transfer. With the depth of the 3D
 * effect at nothing the two are the same image: the second run of draws repeats the first,
 * register for register and uniform for uniform. What a run of draws makes of a target it
 * has just cleared depends on nothing that was there before, so the second run leaves the
 * target as it finds it, and need not be made. (The Legend of Zelda: A Link Between Worlds:
 * 43 of the 138 draws of a frame, more than a fifth of its GPU time. Its bottom screen is
 * then drawn into the same buffer, blended over what is there, which is why following the
 * results to the screen cannot tell that this image is never seen: see FrameLiveness.)
 *
 * So this is watched for, within one frame: a draw that clears colour, depth and stencil in
 * all of the viewport, a run of draws to that target and viewport, a transfer that takes the
 * image to a buffer the top screen showed the left eye, and then the same again, ending in a
 * transfer to a buffer it showed the right eye. After some frames in which every draw of the
 * second run was the one at its place in the first, such draws are voted out as they come. A
 * draw that is not is drawn, and all after it. What is not compared is what the game's memory
 * holds at the addresses the draws name: their vertices and textures are taken not to change
 * between the two runs of one frame.
 *
 * The clear may be a backdrop: a mesh drawn with the depth test at always that covers the
 * viewport and resets colour, depth and stencil (Mario Kart 7 begins each eye with its sky,
 * 192 vertices, and has one buffer for both eyes and the bottom screen: 180 of its 450 draws
 * a frame are the right eye's). Whether a mesh covers the viewport takes shading its
 * vertices, so it is asked of the first run's backdrop only, in one frame of sixteen until a
 * frame has shown the two runs to be alike and in every frame from then on; the second run's
 * backdrop is known by having the registers of the first.
 *
 * A game need not begin an eye with a clear at all. Captain Toad: Treasure Tracker begins each
 * with a backdrop of two meshes that cover the viewport between them, New Super Mario Bros. 2
 * in its levels with a clear of the depth alone, and both go on to draw over all of the picture.
 * So a run is also followed from the first draw to a target after an image was taken out of
 * it, once the game has been seen to do this within a frame: draw to a target, have its image
 * taken to a buffer of the left eye, draw to it again through the same viewport, have it taken
 * to a buffer of the right eye. Such a second run is compared like any other. Why it leaves the
 * target as it finds it, with nothing cleared: it is one buffer for both eyes, and what one eye
 * left in it is nothing the other could use (with the 3D effect on it is the other eye's
 * picture), so a game draws all of an eye's image anew, and what the same draws make of that
 * is the same image. Captain Toad shows the second image on the bottom screen as well: a copy
 * takes it to a texture right after its last draw, before the transfer to the right eye's
 * buffer. A copy that reads the target after the second run's last draw finds the first run's
 * image there, which is the same; one that came before a draw of the run would not, so a
 * second run with such a copy is not taken for a repetition. (Captain Toad: 305 of its 693
 * draws a frame are the second eye's; New Super Mario Bros. 2: 30 of 91.)
 *
 * Runs that begin with a fill and not with a clear that is drawn, and that draw to several
 * targets, are those of RepeatedRunRule.
 *
 * Votes Redundant. Follows nothing while work for a second eye may not be left out
 * (FrameFacts::second_eye_rules). Off with KeepRepeatedPass; ExplainScenePasses has it say more
 * on why a second run was no repetition.
 */
class RepeatedEyeRule final : public WorkRule {
public:
    /// `verify`: who checks now and then that a second run this rule would leave out makes
    /// the image the first made (none: never checked)
    explicit RepeatedEyeRule(RuleVerify* verify_ = nullptr) : verify{verify_} {}

    const char* Name() const override {
        return "right eye repeats left";
    }
    const char* Why() const override {
        return "it repeats a draw of the run before, which made the same image for the other eye";
    }
    Vote OnDraw(DrawFacts& facts) override;
    Vote OnFill(const FillFacts& facts) override;
    Vote OnTransfer(const TransferFacts& facts) override;
    void OnUnseen() override;
    void OnFrameEnd(const FrameFacts& facts) override;

private:
    enum class Phase : u8 {
        Idle,
        /// A run of draws to a target, begun with a clear, is under way and on record
        First,
        /// A transfer that reads the target came after it
        Closed,
        /// A second run to the target, begun with the same clear, is under way
        Second,
    };
    /// Cap on draws recorded per eye pass so pathological scenes cannot boundlessly grow memory.
    static constexpr u32 MAX_DRAWS = 1024;
    /// Consecutive identical eye-pass frames required before skipping the second eye pass.
    static constexpr u32 FRAMES_ALIKE = 4;
    /// Frames between re-hashing vertex/index buffers of a trusted eye pass (ALBW / MK7).
    static constexpr u32 MESH_ASKED_EVERY = 16;
    /// Consecutive matching eye frames required before deferring per-frame mesh hashing.
    static constexpr u32 MESH_TRUSTED_FOR = 8;
    /// Two draws whose uniforms differ by no more than this share of their matrix make the
    /// same image: a millionth of a matrix that puts a vertex on a screen of a few thousand
    /// pixels moves it by a thousandth of a pixel. (Mario Kart 7 draws one quad of its right
    /// eye with terms of 0.0001 of its matrix at the other sign, a shift of 1.4e-7; the other
    /// 230 draws are the left eye's bit for bit.)
    static constexpr float MAX_SAME_SHIFT = 1e-6f;
    /// Cap on distinct sampled texture ranges tracked per pass to bound per-draw overlap scans.
    static constexpr std::size_t MAX_SAMPLED = 256;
    /// Frames for which runs with no clear are followed after a frame showed the game to draw
    /// a target twice, once for each eye
    static constexpr u32 TWICE_FOLLOWED_FOR = 128;
    /// Sentinel draw index meaning no copy-out transfer was recorded for the pass.
    static constexpr u32 NO_COPY = ~0u;
    /// Frames for which nothing is left out after a check found a second run, drawn after
    /// all, to make another image than the first
    static constexpr u32 HELD_AFTER_CHECK = 1800;

    bool LeavesOut(DrawFacts& facts);
    /// For the log: which registers the draw has differently from the one at its place in the
    /// first run
    std::string DifferingRegister(DrawFacts& facts) const;
    /// The pattern is contradicted: what was learned about it is forgotten
    void EndPass(const char* why);

    /// FrameFacts::second_eye_rules as the last frame's end had it
    bool allowed{true};
    /// The check (see the constructor); whether this frame's second run is drawn for it, its
    /// first run's image kept; the frame until which nothing is left out after one failed
    RuleVerify* verify{};
    bool verifying{};
    u32 held_until{};
    Phase phase{};
    /// The colour buffer of the run and where it ends; the viewport its clear set
    PAddr target{};
    PAddr target_end{};
    std::array<u32, 3> viewport{};
    /// The draws of the first run, and the textures they sample
    std::vector<DrawRecord> first;
    /// Whether the first run began with a backdrop mesh and not a clear of a few vertices
    bool first_is_mesh{};
    /// Whether it began with no clear at all: with the first draw to the target after an image
    /// was taken out of it
    bool first_unclear{};
    /// Where it began with a clear of a few vertices that is not lit: the hash over the
    /// registers a clear goes by (0: none), for a second run whose clear has other registers
    /// of the vertex shader and puts out the same
    u64 first_clear_state{};
    /// The target and viewport the game was seen to draw twice within a frame, once for each
    /// eye, and the frame until which runs to it are followed without a clear
    PAddr twice_target{};
    PAddr twice_target_end{};
    std::array<u32, 3> twice_viewport{};
    u32 twice_until{};
    /// Whether an image was taken out of that target since the last draw to it
    bool taken_out{true};
    /// Watching for such a game: the target and viewport of the draw before a transfer to a
    /// buffer of the left eye, and whether they were drawn to again after it
    PAddr watched{};
    PAddr watched_end{};
    std::array<u32, 3> watched_viewport{};
    bool watched_went_left{};
    bool watched_again{};
    /// The target and viewport of the draw before
    PAddr last_color{};
    PAddr last_color_end{};
    std::array<u32, 3> last_viewport{};
    /// The place in the second run at which a copy took the image elsewhere than to a buffer of
    /// an eye (NO_COPY: none did)
    u32 copied_at{NO_COPY};
    /// True only right after OnTransfer set `copied_at` so OnUnseen can undo it if another rule
    /// left that copy out
    bool just_set_copied{};
    /// With ExplainScenePasses: the registers each draw of the first run went by, to say which
    /// of them a draw of the second run has differently
    std::vector<std::vector<u32>> first_registers;
    /// Counts frames, for asking about backdrops now and then (see above)
    u32 frame_number{};
    /// The backdrop last found to cover its viewport, by its registers, and in which frame
    u64 backdrop_state{};
    u32 backdrop_frame{};
    std::vector<PAddr> sampled;
    bool too_many_sampled{};
    /// Where the first run's image was transferred to
    PAddr first_went_to{};
    EyeBuffers eyes;
    /// The place in the second run; whether every draw of it so far repeated the first;
    /// whether those that do are left out; how many were
    u32 at{};
    bool repeats{};
    bool leaving_out{};
    u32 left_out_now{};
    /// Frames in a row in which the whole second run repeated the first, and for which target
    u32 frames_alike{};
    PAddr alike_target{};
    /// Whether this frame had a second run that repeated the first
    bool completed{};
    /// Lines written to say why a second run was no repetition
    u32 explained{};
    /// And to say where an image went that is no buffer of an eye
    u32 explained_eyes{};
};

} // namespace VideoCore
