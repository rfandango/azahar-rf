// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <unordered_map>
#include <utility>
#include <vector>
#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include "common/common_types.h"
#include "video_core/heuristics/run_ahead_gpu_skip_policy.h"
#include "video_core/liveness/column_use.h"
#include "video_core/liveness/frame_graph.h"
#include "video_core/liveness/memory_ranges.h"
#include "video_core/liveness/trust_policy.h"
#include "video_core/work_rules.h"

namespace VideoCore {

class GPU;

/**
 * Leaves out GPU work whose result nobody gets to see. One of the rules of WorkRules, the one
 * that votes Unseen, and the one that keeps the watch over what was left out wrongly.
 *
 * A game in stereoscopic mode renders the top screen twice. With one eye on display, half of
 * that is for nothing, as is anything else a game renders and then does not use. Which work
 * that is cannot be told from the buffers it goes to: games pass the image of one eye through
 * the buffer of the other while processing it. It can be told from where the results end up.
 *
 * Every draw, copy, transfer and fill is noted with the memory it reads and the memory it
 * writes. When a frame ends, the last two frames are gone through backwards, starting from
 * what was put on display or read by the game: a piece of work was needed if something needed
 * reads what it wrote before that is replaced. Frames repeat, so what comes after the last
 * frame is taken to be those frames again.
 *
 * Not all that is not needed is work for an image nobody sees. A game draws a shadow map that
 * nothing in a menu samples, or one step more of a blur than this scene takes from: nothing
 * reads it, now. It is made for what may come, and that comes with the next scene, in the very
 * frame that would find it left out. Draws and fills of that kind are carried out. Left out
 * are those that go into an image that is not shown (as large as one that is, or put where
 * the image of the other eye goes) or are made from one, a fill that is filled over before
 * anything else is done, and the copies and transfers nothing reads, for what they cost, with
 * the draws that make one image of a whole screen from another.
 *
 * Work that was not needed for a while is left out from then on. It is recognized by what it
 * reads and writes and by which copy, transfer or fill came before it, not by its position in
 * the frame, so that a scene with more or fewer objects in it remains the same frame. Copies,
 * transfers and fills that come up more than once are told apart by counting them from the
 * last time an image was put in a place for display, not from where the frame began: a frame
 * ends at the VBlank that takes up the swap, which is not always at the same point of what
 * the game does. The
 * memory it would have written counts as stale, and so does what other work makes from it.
 * Should anything stale get on display or to the game, the guess was wrong: everything is
 * rendered again, for longer each time.
 *
 * A game may also keep both eyes in one buffer, one above the other, and process the two
 * with one draw over all of it. So a draw is taken to write the rows its viewport and
 * scissor confine it to, and what is needed of it is followed by rows: a row it writes is
 * made from the same row of what its target held, and, where its texture coordinates go
 * with the rows in a straight line (a rectangle on the screen), from the rows of the
 * texture that line gives. The reach of a filter beyond those is not followed: where two
 * images meet in a buffer, a game's filter takes in a row of the other one, and that row
 * is not kept as it was for it.
 */
class FrameLiveness final : public WorkRule {
public:
    explicit FrameLiveness(GPU& gpu);
    ~FrameLiveness() override;

    const char* Name() const override {
        return "unseen work";
    }
    const char* Why() const override {
        return "nobody sees its result";
    }
    /// As a rule it is told of every piece of work the game sends, also of what another rule
    /// leaves out as done already: memory is then as if that had been carried out, which is
    /// how it is entered here.
    Vote OnDraw(DrawFacts& facts) override;
    Vote OnFill(const FillFacts& facts) override;
    Vote OnTransfer(const TransferFacts& facts) override;
    void OnDone() override;
    void OnFrameEnd(const FrameFacts& facts) override;

    /// Titles that are known not to cope with a missing right eye are left alone
    void SetAllowed(bool allowed_) {
        allowed = allowed_;
    }

    /// Whether a draw with these registers replaces all its target holds, if its triangles
    /// cover the viewport. Cheap, to be asked before the triangles are looked at.
    bool MayReplaceTarget(const Pica::RegsInternal& regs) const;

    /// Whether a draw with these registers samples something the GPU drew in a way that
    /// makes it worth finding out how its texture coordinates go with the rows of its
    /// target. Cheap, to be asked before the vertices are looked at.
    bool WantsTextureRows(const Pica::RegsInternal& regs) const;

    /// Called for each draw. Returns false for the ones to leave out, which are none if the
    /// draw cannot be left out any more.
    /// overwrites_colour, overwrites_depth, overwrites_stencil: the draw writes every pixel of
    /// the rows it is confined to anew for colour, depth values, or stencil values respectively,
    /// whatever those held: its triangles cover its viewport, the viewport is as wide as the
    /// target (for the colour, as what is in use of it), and no test or blending lets through
    /// what was there (a clear done by drawing, also a backdrop that writes depth with the test
    /// at always without touching stencil).
    bool ShouldAllowDraw(const Pica::RegsInternal& regs, bool replaces_target,
                         bool may_leave_out = true, const DrawTextureRows* texture_rows = nullptr,
                         bool overwrites_colour = false, bool overwrites_depth = false,
                         bool overwrites_stencil = false);

    /// Called for each texture copy and display transfer. Returns false for the ones to leave
    /// out; the game is told they are done as usual.
    bool ShouldAllowTransfer(const Pica::DisplayTransferConfig& config);

    /// Called for each memory fill. Returns false for the ones to leave out.
    bool ShouldAllowFill(const Pica::MemoryFillConfig& config);

    /// Guest memory the GPU may have written is about to be read from outside the GPU
    void NoteGuestRead(PAddr start, u32 size);

    /// Called for each VBlank, before the screens are put together
    void NoteDisplay();

    /// Called for each suppressed Run-Ahead VBlank (no ComposeFrame / presentation occurs).
    void NoteSuppressedVBlank();

    /// Sets whether GPU commands currently being decoded belong to a suppressed Run-Ahead frame.
    void SetRunAheadSuppressed(bool suppressed) noexcept;

    /// Resets learned Run-Ahead replay skip state (title switch or non-Run-Ahead state load).
    void ResetRunAheadSkip();

    /// Lock-free query for the emulation thread: true when suppressed-frame GPU skipping is
    /// actively omitting display-only draws with zero distrust, allowing `GPU::Submit` to skip
    /// expensive `TakeCalledLists` scanning/copying on `run_ahead_suppressed` command lists.
    [[nodiscard]] bool ShouldSkipSuppressedHandover() const noexcept {
        return skip_suppressed_handover.load(std::memory_order_acquire);
    }

    /// Called when the game swaps the buffers of the top screen
    void EndFrame();

private:
    using Kind = LivenessKind;
    using Link = LivenessLink;
    using Step = LivenessStep;
    using ShownPlace = LivenessShownPlace;

    /// What the step of a draw is made from, short of its textures: the registers its target,
    /// its rows and what it writes are read from, and what the caller found out about it
    struct DrawSignature {
        PAddr colour{};
        PAddr depth{};
        u32 width{};
        u32 height{};
        u32 formats{};
        s32 viewport_corner_y{};
        u32 viewport_size_y{};
        u32 scissor{};
        u32 flags{};
        bool operator==(const DrawSignature&) const = default;
    };
    /// The last draw that went the long way, if it sampled nothing the GPU wrote: a draw with
    /// the same signature that samples nothing of that either, with nothing else noted in
    /// between (`events` as it was), is the same step once more. Noting the same step twice
    /// changes nothing but the counts (see Submit), so such a draw gets the same answer
    /// without being made into a step. Games draw dozens of things one after the other into
    /// one target with textures of their own, which is all that differs between them here.
    struct DrawMemo {
        DrawSignature signature;
        u64 events{};
        u64 key{};
        bool valid{};
        bool carried_out{};
        bool kept_for_later{};
        bool run_ahead_suppressed{};
        bool skipped_for_replay{};
    };

    void UpdateActive();
    void Forget();
    static DrawSignature SignatureOf(const Pica::RegsInternal& regs, bool replaces_target,
                                     bool may_leave_out, bool overwrites_colour,
                                     bool overwrites_depth, bool overwrites_stencil,
                                     bool by_rows);
    /// Enters memory the GPU writes
    void NoteWritten(const MemoryRange& range);
    /// Whether the GPU wrote anything in the 64 KiB pieces of memory the range touches (two
    /// words looked at for most textures); whether it wrote any of the range itself
    bool WrittenNear(PAddr start, PAddr end) const;
    bool WrittenIntersects(const MemoryRange& range) const {
        return WrittenNear(range.start, range.end) && written.Intersects(range);
    }
    /// Whether a draw with these registers samples memory the GPU wrote: exactly when its
    /// step gets a read for a texture
    bool SamplesWritten(const Pica::RegsInternal& regs) const;
    bool IsShown(const MemoryRange& range) const;
    /// Whether what is put there by a copy, transfer or fill is the image of a screen
    bool IsImage(Kind kind, const MemoryRange& range) const;
    /// Finishes a step, decides whether it is carried out and notes it
    bool Submit(Step& step);
    /// What a step that is carried out makes of what is stale
    void CarryOut(const Step& step);
    void AddRead(Step& step, const MemoryRange& range) const;
    void AddRead(Step& step, const MemoryRange& range, const Link& link) const;
    /// Whether display transfers, and draws of a few vertices, are followed by the rows they
    /// reach (see ShouldAllowTransfer)
    static bool FollowsRowsOfTransfers();
    /// The key of a copy, transfer or fill, which tells apart the times it comes up since an
    /// image was last put in a place for display
    u64 NextOccurrence(u64 base);
    /// A copy or transfer put an image in a place for display: counting starts over
    void BeginStretch(u64 base);
    void GuestRead(const MemoryRange& range);
    void Mispredicted(const char* reader, const MemoryRange& range);
    void NoteReplayMispredicted(const char* reader, const MemoryRange& range);
    void UpdateReplayStaleOnCarryOut(const Step& step);
    void LookAtLastFrames();
    const Step& StepAt(std::size_t index) const {
        return index < previous.size() ? previous[index] : current[index - previous.size()];
    }
    /// Writes to the log what the frame that just ended was made of, see EndFrame
    void LogOutline() const;

    /// What a look at the last frames found, for a step of a kind
    void Explain() const;
    /// Whether that was done since it was last asked for
    bool explained = false;
    /// Whether the log was told of a draw that takes rows of a texture from past its edge
    bool past_edge_told = false;
    /// Colour-buffer column-usage and shared-depth trackers (liveness/column_use.h).
    ColumnUseTracker column_use_tracker;
    DepthUseTracker depth_use_tracker;
    /// Notes how far a draw reaches into its colour buffer
    void NoteColumns(const Pica::RegsInternal& regs);
    /// Memory written by something other than draws into the colour buffer that begins there
    void NoteWholeWrite(const MemoryRange& range, PAddr but = 0);
    /// Whether the viewport of a draw is as wide as what is in use of its colour buffer
    bool ViewportSpansColumnsInUse(const Pica::RegsInternal& regs) const;
    /// Whether the viewport of a draw is as wide as what is in use of its depth buffer
    bool DepthViewportSpansColumnsInUse(const Pica::RegsInternal& regs) const;
    /// Notes which buffers the draw is made with, and tells whether its depth buffer has been
    /// drawn with more than one colour buffer lately (see OnDraw)
    bool NoteDepthUse(const Pica::RegsInternal& regs);
    /// Frames in a row with a transfer left out and every draw carried out, below zero
    /// while the outline was written lately; how often it was written
    s32 outline_streak = 0;
    u32 outlines_logged = 0;

    GPU& gpu;
    bool allowed = true;
    bool active = false;
    bool right_eye_active = false;
    bool run_ahead_active = false;
    bool run_ahead_suppressed = false;
    bool swapped_top_this_vblank = false;

    /// Counts frames, for ageing
    u32 frame = 0;

    /// The steps of the frame under way and of the one before
    std::vector<Step> current;
    std::vector<Step> previous;
    bool too_many_steps = false;
    bool previous_too_many_steps = false;
    /// Whether the last step noted was carried out
    bool last_carried_out = false;

    /// Isolated two-frame backward dataflow solver + look cache (liveness/frame_graph.h).
    LivenessGraphSolver solver;
    /// Isolated verdict streak, distrust backoff, and hysteresis policy (liveness/trust_policy.h).
    LivenessTrustPolicy trust_policy;
    /// Isolated Run-Ahead suppressed-frame GPU skip policy (heuristics/run_ahead_gpu_skip_policy.h).
    RunAheadGpuSkipPolicy run_ahead_skip_policy;

    /// The last copy, transfer or fill, which the draws after it go with
    u64 anchor = 0;
    /// The copy or transfer that last put an image in a place for display
    u64 stretch = 0;
    bool stretch_began_in_frame = false;
    /// Whether copies, transfers and fills are counted from there, not from where the frame
    /// began
    bool counts_from_display = true;
    /// How often each copy, transfer and fill came up since then already
    boost::container::small_vector<std::pair<u64, u32>, 32> occurrences;

    /// All memory the GPU was seen writing, and a bit for each 64 KiB of memory that any of
    /// it is in
    MemoryRanges written;
    /// Log2 byte granularity (64 KiB) for the coarse GPU-written memory bitset.
    static constexpr u32 COARSE_SHIFT = 16;
    std::array<u64, (u64{1} << (32 - COARSE_SHIFT)) / 64> written_coarse{};

    /// Counts everything that changes what a step is made into or what is made of it: a
    /// step noted, a frame ended, a display seen, a wrong guess
    u64 events = 0;
    DrawMemo draw_memo;
    /// Draws answered from the memo and draws in all since the last status line; how often
    /// a draw that the memo would have answered went the long way to compare, and how often
    /// that came out differently (never, unless something is missing from the signature)
    u32 draws_repeated = 0;
    u32 draws_asked = 0;
    u32 memo_checks = 0;
    u32 memo_differences = 0;
    /// Why the other draws were not, since the last status line: the draw samples something
    /// the GPU wrote; the draw before it did; something else was noted between the two;
    /// its signature is another
    u32 memo_sampling = 0;
    u32 memo_after_sampling = 0;
    u32 memo_after_other = 0;
    u32 memo_other_signature = 0;

    u64 previous_hash = 0;
    /// Where the last frame that was not made of the steps of the one before first differed
    /// from it (for the status line)
    void NoteDifference();
    std::array<u32, 2> difference_steps{};
    u32 difference_index = 0;
    Kind difference_kind{};
    const char* difference_what = "none yet";
    /// Memory that does not hold what it should: what work left out would have written, and
    /// what was made from that
    MemoryRanges stale;
    /// What it was before the step just left out, for the case that another rule finds its
    /// result to be there already (OnDone)
    MemoryRanges stale_before;
    bool just_left_out = false;
    /// Separate stale-memory watch for work skipped on suppressed Run-Ahead frames so replay
    /// mispredictions only distrust RunAheadGpuSkipPolicy without penalizing right-eye skipping.
    MemoryRanges replay_stale;
    MemoryRanges replay_stale_before;
    bool just_left_out_replay = false;
    /// Published from the decoder thread whenever RunAheadGpuSkipPolicy's handover eligibility
    /// changes so `GPU::Submit` on the emulation thread can read it lock-free.
    std::atomic<bool> skip_suppressed_handover{false};
#ifdef CITRA_ENABLE_TRACE_MARKERS
    /// For the log of builds that say more: the steps left out since the last wrong guess, one
    /// of each kind, so that a wrong guess can say which of them wrote what was then read
    struct LeftOutStep {
        u64 key{};
        MemoryRange write;
        Kind kind{};
        u32 first_row{};
        u32 last_row{};
        u32 frame{};
        u32 place{};
        /// Not left out but carried out over stale memory, which made what it wrote stale as
        /// well: the stale memory it read
        MemoryRange from;
    };
    std::vector<LeftOutStep> left_out_steps;
    /// Whether each step of `current` and of `previous` was left out
    std::vector<bool> current_left;
    std::vector<bool> previous_left;
    /// Lines written on why a draw was not taken to renew a shared depth buffer (see OnDraw),
    /// and the counts of vertices of the draws that were taken to
    u32 renews_told = 0;
    std::array<u32, 8> renewers{};
    u32 renewers_next = 0;
#endif
    /// Framebuffers that were on display lately, and those of the eye that is not
    using Places = boost::container::small_vector<ShownPlace, 8>;
    Places shown_places;
    Places unseen_places;
    void NotePlace(Places& places, const MemoryRange& place) const;

    /// Steps of this frame and how many of them were left out, by kind
    std::array<u32, static_cast<std::size_t>(Kind::Count)> seen{};
    std::array<u32, static_cast<std::size_t>(Kind::Count)> left_out{};
    /// Steps of this frame that nothing reads and that go into no image, carried out
    std::array<u32, static_cast<std::size_t>(Kind::Count)> kept_for_later{};
    u32 frames_since_status = 0;
};

} // namespace VideoCore
