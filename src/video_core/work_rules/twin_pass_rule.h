// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <chrono>
#include <functional>
#include <string>
#include <utility>
#include <vector>
#include "video_core/work_rules/draw_record.h"

namespace VideoCore {

/**
 * The second pass of a scene that is drawn twice a part of a pixel apart.
 *
 * Some games smooth edges by drawing their scene twice into the same target, a part of a
 * pixel apart, and blending the two images (the "MT Framework" games do while the 3D effect
 * is off; in Monster Hunter 4 Ultimate it is a quarter of a frame's GPU time). Above the
 * console's resolution the host's pixels are smaller than that shift, and the second image
 * only costs. At the console's it smooths the edges, for the price of the scene once more: left
 * out there too, so that a slow GPU has the scene to draw once at every resolution. So this
 * pattern is watched for: a run of draws to a target, a quad that copies
 * the target elsewhere, a second run to the target, and a quad that blends the copy over it.
 * Where it is seen the draws of the second run are compared with those of the first, place by
 * place. A twin goes by the same registers, the same vertex shader and the same float
 * uniforms but for a slight difference in a few of them (the shifted projection). After some
 * frames in which every draw of the second run was a twin, twins are voted out as they come,
 * and if all of them were, the blending as well: the target then holds the first image, which
 * is what blending two images that are all but the same comes to. A draw that is no twin is
 * drawn, and all after it.
 *
 * With the second pass and the blending left out nobody reads the image the copy between the
 * passes keeps, and the copy is a pass over the whole target for nothing. So it is put off,
 * where it is nothing but a copy (DrawFacts::CopiesPixels): the target holds the first image
 * as long as only twins come, and the copy is carried out after all, giving what it would have
 * given, before the first thing that is not a twin left out: a draw that is drawn (one of the
 * second pass, the blending, any other), a fill, a transfer, the result of a list put back, the
 * end of the frame. If the blending is left out the copy is dropped, and what the game keeps
 * there is older than the game has it. What else reads it is watched at every draw and
 * transfer, with the copy carried out for some frames first, row of tiles by row of tiles: the
 * rows something else reads are copied where the game has it and only the others are put off.
 * (Monster Hunter 4 gives its buffers as 512 rows where they are 400, so that the scene's
 * buffer taken whole as a texture, which is how the game shrinks it for its glow, has the kept
 * image's last 112 rows in it.) Off with KeepSceneCopy.
 *
 * Votes Redundant, though the picture is not quite the same for it: so its check
 * (RuleVerify::Apart) gives no verdict. Now and then, where the second pass would be left out,
 * it and the blending are drawn after all, and how far the image they give is from the first
 * pass's alone is written to the log.
 *
 * Off with KeepSecondScenePass; ExplainScenePasses has it say why a draw of a second pass was
 * no twin.
 */
class TwinPassRule final : public WorkRule {
public:
    /// `copy` carries out at once what a draw that copies pixels would have done. `verify`:
    /// who measures now and then what leaving the second pass out changes (none: never)
    explicit TwinPassRule(std::function<void(const DrawPixelCopy&)> copy,
                          RuleVerify* verify_ = nullptr)
        : host_copy{std::move(copy)}, verify{verify_} {}

    const char* Name() const override {
        return "scene drawn twice";
    }
    const char* Why() const override {
        return "the twin of a draw of the scene's first pass";
    }
    Vote OnDraw(DrawFacts& facts) override;
    Vote OnFill(const FillFacts& facts) override;
    Vote OnTransfer(const TransferFacts& facts) override;
    void OnOtherWork() override;
    void OnFrameEnd(const FrameFacts& facts) override;
    void OnGameAccess(PAddr from, PAddr to, bool write) override;
    void OnSettle() override;

private:
    enum class Phase : u8 {
        Idle,
        /// A run of draws to one target is under way
        First,
        /// The quad that copies the target elsewhere came after it
        Copied,
        /// The second run to the target is under way
        Second,
    };
    /// Minimum draws in a twin pass (MH4U 2x AA sub-passes have ~50-200 draws; ignores tiny quads).
    static constexpr u32 MIN_DRAWS = 4;
    /// Cap on draws recorded per twin pass to bound memory and comparison cost.
    static constexpr u32 MAX_DRAWS = 1024;
    /// Consecutive matching frames required before omitting the second twin pass.
    static constexpr u32 FRAMES_ALIKE = 4;
    /// Max float uniforms allowed to shift slightly between twin AA passes (camera jitter / matrix).
    static constexpr u32 MAX_DIFFERING = 12;
    /// How far a float uniform may be off, as a share of the largest value in the registers
    /// around it (the rows of its matrix)
    static constexpr float MAX_SHIFT = 0.02f;

    bool LeavesOut(DrawFacts& facts);
    /// A draw of the first pass, with where the lights that are on are and where they point, as
    /// far as its fragments go by that (nothing else of the draw's is in the camera's space, which
    /// is not quite the same)
    struct FirstDraw {
        DrawRecord draw;
        u32 num_lights{};
        std::array<std::array<float, 6>, 8> lights{};

        FirstDraw(DrawFacts& facts, bool clears);
    };
    static u32 LightsOf(DrawFacts& facts, std::array<std::array<float, 6>, 8>& lights);
    /// How far the lights are off, as CompareUniforms tells it of the uniforms
    static float LightShift(const FirstDraw& first, DrawFacts& facts);
    bool IsTwinOf(const FirstDraw& first, bool clears, DrawFacts& facts);
    void ExplainNoTwin(bool clears, DrawFacts& facts);
    /// A fill, a transfer or a copy is carried out: what runs of draws were under way are over
    void EndRuns();
    /// The quad between the passes: whether it is put off, see above
    bool PutsOffCopy(DrawFacts& facts);
    /// The copy that was put off is carried out now, if there is one. `why` for the log.
    void CarryOutCopy(const char* why);
    /// Carries out the copy for the rows of tiles given, a bit each
    void CopyRows(u64 rows);
    /// The rows of the kept image that the stretch of memory has bytes of; those of them not yet
    /// known to be read by more than the blending
    u64 RowsOf(PAddr from, PAddr to) const;
    u64 NewRowsRead(PAddr from, PAddr to) const;
    /// Something read the stretch of memory, which is not the blending: the rows of the kept
    /// image it has bytes of are copied where the game has it from then on
    void NoteRead(PAddr from, PAddr to, const std::string& by);
    void WatchTextures(DrawFacts& facts);
    /// The blending of a frame that was drawn to be measured has been drawn: measured now
    void MeasureApart();

    Phase phase{};
    /// The colour buffer of the run of draws under way, and how many it has
    PAddr run_target{};
    u32 run_draws{};
    /// Of the two passes; where the first image is kept; the draws of the first pass
    PAddr target{};
    PAddr keep{};
    u32 first_draws{};
    /// The place in the second pass
    u32 at{};
    /// The target the bare pattern was seen at: runs to it are recorded
    PAddr watched_target{};
    /// The first pass of this frame was recorded; every draw of the second so far was a
    /// twin; twins are left out as they come; how many were
    bool compared{};
    bool twins{};
    bool leaving_out{};
    u32 left_out_now{};
    /// Frames in a row in which the whole second pass was twins
    u32 frames_alike{};
    std::vector<FirstDraw> first;
    /// The registers of the first few of them (of all with ExplainScenePasses), and how often and
    /// when last it was said why a draw was no twin
    static constexpr std::size_t KEPT_REGISTERS = 4;
    std::vector<std::vector<u32>> first_regs;
    u32 explained{};
    std::chrono::steady_clock::time_point last_explained{};
    /// For the log: the most float uniforms that differed, and by how much
    u32 most_differing{};
    float largest_shift{};

    std::function<void(const DrawPixelCopy&)> host_copy;
    /// The check (see the constructor); whether this frame's second pass and blending are
    /// drawn for it; whether the blending has been voted on, so that the two images are there
    /// to be measured at the next thing the rule is told of
    RuleVerify* verify{};
    bool verifying{};
    bool apart_pending{};
    /// The copy between the passes as the game last had it (where the first image is kept, as
    /// memory), and in how many frames in a row it was that. Of its rows of tiles, a bit each:
    /// those something other than the blending read; those put off for now, while they can
    /// still be copied (`pending`); those that hold an older image than the game has there
    /// (their copy was dropped)
    DrawPixelCopy kept{};
    u32 keep_frames{};
    u64 rows_read{};
    u64 rows_held{};
    u64 rows_stale{};
    bool pending{};
    /// The draw just looked at was the blending
    bool blending{};
    /// For the log
    bool put_off_said{};
    u32 read_said{};
    u32 carried_out_late{};
};

} // namespace VideoCore
