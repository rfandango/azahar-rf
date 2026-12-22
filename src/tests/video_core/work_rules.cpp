// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <cstring>
#include <memory>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "video_core/pica/regs_external.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/work_rules.h"
#include "video_core/work_rules/repeated_eye_rule.h"
#include "video_core/work_rules/repeated_run_rule.h"
#include "video_core/work_rules/twin_pass_rule.h"

namespace {

using namespace VideoCore;

class MockDrawFacts final : public DrawFacts {
public:
    Pica::RegsInternal regs{};
    bool immediate{};
    bool overwrite_color{};
    bool overwrite_depth{};
    bool overwrite_depth_values{};
    bool covers_viewport{};
    bool covers_viewport_exact{};
    bool cover_costly{};
    bool viewport_spans{};
    bool copies_pixels{};
    DrawPixelCopy pixel_copy{};
    u64 state_hash{1};
    u64 clear_hash{1};
    u64 state_hash_no_lights{1};
    FloatUniforms uniforms{};
    UniformSet uniforms_read{};
    UniformSet uniforms_zero_sign{};
    bool has_output_hash{};
    u64 output_hash{};

    const Pica::RegsInternal& Regs() const override {
        return regs;
    }
    bool IsImmediate() const override {
        return immediate;
    }
    bool MayOverwriteColour() override {
        return overwrite_color;
    }
    bool MayOverwriteDepth() override {
        return overwrite_depth;
    }
    bool MayOverwriteDepthValues() override {
        return overwrite_depth_values;
    }
    bool CoversViewport() override {
        return covers_viewport;
    }
    bool CoversViewportExactly() override {
        return covers_viewport_exact;
    }
    bool CoverTestIsCostly() const override {
        return cover_costly;
    }
    bool ViewportSpansTarget() override {
        return viewport_spans;
    }
    bool TextureRows(DrawTextureRows&) override {
        return false;
    }
    bool CopiesPixels(DrawPixelCopy& copy) override {
        if (!copies_pixels) {
            return false;
        }
        copy = pixel_copy;
        return true;
    }
    u64 StateHash(bool as_clear) override {
        return as_clear ? clear_hash : state_hash;
    }
    u64 StateHashButLightVectors() override {
        return state_hash_no_lights;
    }
    void ForStateRegisters(bool, const std::function<void(u32, u32)>&) const override {}
    const FloatUniforms& Uniforms() const override {
        return uniforms;
    }
    const UniformSet& UniformsRead() override {
        return uniforms_read;
    }
    const UniformSet& UniformsZeroSign() override {
        return uniforms_zero_sign;
    }
    bool OutputHash(u64& hash) override {
        if (!has_output_hash) {
            return false;
        }
        hash = output_hash;
        return true;
    }
};

class MockRuleVerify final : public RuleVerify {
public:
    bool due_result{false};
    bool differs_result{false};
    u32 due_calls{};
    u32 keep_calls{};
    u32 differs_calls{};
    u32 apart_calls{};
    PAddr last_keep_start{};
    PAddr last_keep_end{};
    PAddr last_apart_source{};

    bool Due() override {
        due_calls++;
        return due_result;
    }
    bool Keep(PAddr start, PAddr end) override {
        keep_calls++;
        last_keep_start = start;
        last_keep_end = end;
        return true;
    }
    bool Differs(const char*, PAddr, PAddr) override {
        differs_calls++;
        return differs_result;
    }
    void Apart(const char*, const DrawPixelCopy& copy) override {
        apart_calls++;
        last_apart_source = copy.source;
    }
};

Pica::FramebufferConfig MakeTopEyes(PAddr left, PAddr right) {
    Pica::FramebufferConfig fb{};
    fb.address_left1 = left;
    fb.address_left2 = left;
    fb.address_right1 = right;
    fb.address_right2 = right;
    return fb;
}

void SetTarget(Pica::RegsInternal& regs, PAddr color, u32 w = 240, u32 h = 400) {
    regs.framebuffer.framebuffer.color_buffer_address.Assign(color >> 3);
    regs.framebuffer.framebuffer.color_format.Assign(Pica::FramebufferRegs::ColorFormat::RGBA8);
    regs.framebuffer.framebuffer.width.Assign(w);
    regs.framebuffer.framebuffer.height.Assign(h - 1);
    regs.reg_array[0x41] = w;
    regs.reg_array[0x43] = h;
    regs.reg_array[0x68] = 0;
}

MockDrawFacts MakeDraw(PAddr target, u64 hash, bool clear = false) {
    MockDrawFacts f;
    SetTarget(f.regs, target);
    f.regs.pipeline.num_vertices = clear ? 4 : 12;
    f.regs.lighting.disable.Assign(1);
    f.overwrite_color = clear;
    f.overwrite_depth = clear;
    f.covers_viewport = clear;
    f.covers_viewport_exact = clear;
    f.state_hash = hash;
    f.clear_hash = hash;
    f.state_hash_no_lights = hash;
    f.uniforms_read = {1ULL, 0ULL};
    f.uniforms[0] = {Pica::f24::FromFloat32(1.0f), Pica::f24::FromFloat32(0.0f),
                     Pica::f24::FromFloat32(0.0f), Pica::f24::FromFloat32(1.0f)};
    return f;
}

} // namespace

TEST_CASE("RepeatedEyeRule: learns, skips identical right eye, respects gate and verify",
          "[video_core][work_rules]") {
    MockRuleVerify verify;
    RepeatedEyeRule rule{&verify};

    constexpr PAddr TARGET = 0x180BB880;
    constexpr u32 TARGET_SIZE = 240 * 400 * 4;
    constexpr PAddr LEFT_EYE = 0x18200000;
    constexpr PAddr RIGHT_EYE = 0x18300000;
    const auto top_fb = MakeTopEyes(LEFT_EYE, RIGHT_EYE);
    Pica::DisplayTransferConfig xfer_cfg{};
    const TransferFacts to_left{TARGET, TARGET + TARGET_SIZE, LEFT_EYE, LEFT_EYE + TARGET_SIZE,
                                xfer_cfg};
    const TransferFacts to_right{TARGET, TARGET + TARGET_SIZE, RIGHT_EYE, RIGHT_EYE + TARGET_SIZE,
                                 xfer_cfg};

    // Seed eye buffers on frame 0
    rule.OnFrameEnd(FrameFacts{top_fb, true});

    auto run_frame = [&](bool second_eye_allowed, float right_shift = 0.0f) {
        int left_out = 0;
        auto clear1 = MakeDraw(TARGET, 100, true);
        auto draw1 = MakeDraw(TARGET, 200, false);
        CHECK(rule.OnDraw(clear1) == Vote::Carry);
        CHECK(rule.OnDraw(draw1) == Vote::Carry);
        CHECK(rule.OnTransfer(to_left) == Vote::Carry);

        auto clear2 = MakeDraw(TARGET, 100, true);
        auto draw2 = MakeDraw(TARGET, 200, false);
        draw2.uniforms[0].x = Pica::f24::FromFloat32(1.0f + right_shift);
        if (rule.OnDraw(clear2) == Vote::Redundant) {
            left_out++;
        }
        if (rule.OnDraw(draw2) == Vote::Redundant) {
            left_out++;
        }
        CHECK(rule.OnTransfer(to_right) == Vote::Carry);
        rule.OnFrameEnd(FrameFacts{top_fb, second_eye_allowed});
        return left_out;
    };

    // 4 learning frames -> none left out yet
    for (int i = 0; i < 4; ++i) {
        CHECK(run_frame(true) == 0);
    }

    // Frame 5+: second run is voted Redundant (2 draws)
    CHECK(run_frame(true) == 2);
    // Tiny uniform shift within MAX_SAME_SHIFT (1e-6) still counts as same
    CHECK(run_frame(true, 1e-7f) == 2);

    // Verify pass (matching): runs second pass instead of skipping, then resumes skipping
    verify.due_result = true;
    verify.differs_result = false;
    CHECK(run_frame(true) == 0);
    CHECK(verify.keep_calls == 1);
    CHECK(verify.differs_calls == 1);
    verify.due_result = false;
    CHECK(run_frame(true) == 2);

    // Verify failure: holds rule back (leaves nothing out on subsequent frames)
    verify.due_result = true;
    verify.differs_result = true;
    CHECK(run_frame(true) == 0);
    CHECK(verify.differs_calls == 2);
    verify.due_result = false;
    for (int i = 0; i < 6; ++i) {
        CHECK(run_frame(true) == 0);
    }

    // Separate instance: verify C6 right-eye gate disables rule immediately
    RepeatedEyeRule gated_rule;
    gated_rule.OnFrameEnd(FrameFacts{top_fb, false});
    for (int i = 0; i < 6; ++i) {
        auto c1 = MakeDraw(TARGET, 100, true);
        auto d1 = MakeDraw(TARGET, 200, false);
        CHECK(gated_rule.OnDraw(c1) == Vote::Carry);
        CHECK(gated_rule.OnDraw(d1) == Vote::Carry);
        CHECK(gated_rule.OnTransfer(to_left) == Vote::Carry);
        auto c2 = MakeDraw(TARGET, 100, true);
        auto d2 = MakeDraw(TARGET, 200, false);
        CHECK(gated_rule.OnDraw(c2) == Vote::Carry);
        CHECK(gated_rule.OnDraw(d2) == Vote::Carry);
        CHECK(gated_rule.OnTransfer(to_right) == Vote::Carry);
        gated_rule.OnFrameEnd(FrameFacts{top_fb, false});
    }
}

TEST_CASE("RepeatedRunRule: fill-started multi-target runs, gate, and verify",
          "[video_core][work_rules]") {
    MockRuleVerify verify;
    RepeatedRunRule rule{&verify};

    constexpr PAddr BUF = 0x1808CA00;
    constexpr u32 BUF_SIZE = 0x80000;
    constexpr PAddr LEFT_EYE = 0x18180000;
    constexpr PAddr RIGHT_EYE = 0x18280000;
    const auto top_fb = MakeTopEyes(LEFT_EYE, RIGHT_EYE);

    Pica::MemoryFillConfig fill_cfg{};
    fill_cfg.value_32bit = 0xFF000000;
    fill_cfg.control = 0x200;
    const FillFacts fill{BUF, BUF + BUF_SIZE, fill_cfg};

    Pica::DisplayTransferConfig xfer_cfg{};
    const TransferFacts to_left{BUF, BUF + BUF_SIZE, LEFT_EYE, LEFT_EYE + BUF_SIZE, xfer_cfg};
    const TransferFacts to_right{BUF, BUF + BUF_SIZE, RIGHT_EYE, RIGHT_EYE + BUF_SIZE, xfer_cfg};

    rule.OnFrameEnd(FrameFacts{top_fb, true});

    auto run_frame = [&](bool allow) {
        int skipped = 0;
        auto d1 = MakeDraw(BUF, 300, false);
        CHECK(rule.OnFill(fill) == Vote::Carry);
        CHECK(rule.OnDraw(d1) == Vote::Carry);
        CHECK(rule.OnTransfer(to_left) == Vote::Carry);

        auto d2 = MakeDraw(BUF, 300, false);
        if (rule.OnFill(fill) == Vote::Redundant) {
            skipped++;
        }
        if (rule.OnDraw(d2) == Vote::Redundant) {
            skipped++;
        }
        CHECK(rule.OnTransfer(to_right) == Vote::Carry);
        rule.OnFrameEnd(FrameFacts{top_fb, allow});
        return skipped;
    };

    // Frame 1 sets quick_alike, frames 2..5 record & reach FRAMES_ALIKE (4)
    for (int i = 0; i < 5; ++i) {
        CHECK(run_frame(true) == 0);
    }
    // Now skips both the fill and the draw of the second run
    CHECK(run_frame(true) == 2);

    // Verify mismatch triggers backoff
    verify.due_result = true;
    verify.differs_result = true;
    CHECK(run_frame(true) == 0);
    CHECK(verify.keep_calls == 1);
    CHECK(verify.differs_calls == 1);
    verify.due_result = false;
    for (int i = 0; i < 6; ++i) {
        CHECK(run_frame(true) == 0);
    }

    // Regression (MGS3D 1808CA00): a run that blends into an uncleared auxiliary buffer
    // carries state from Run 1 into Run 2 and must NOT be skipped as repeatable.
    RepeatedRunRule feedback_rule;
    feedback_rule.OnFrameEnd(FrameFacts{top_fb, true});
    constexpr PAddr AUX_BUF = 0x1810CA00;
    for (int i = 0; i < 8; ++i) {
        auto d1 = MakeDraw(BUF, 300, false);
        auto aux1 = MakeDraw(AUX_BUF, 301, false);
        aux1.regs.framebuffer.output_merger.alphablend_enable.Assign(1);
        CHECK(feedback_rule.OnFill(fill) == Vote::Carry);
        CHECK(feedback_rule.OnDraw(d1) == Vote::Carry);
        CHECK(feedback_rule.OnDraw(aux1) == Vote::Carry);
        CHECK(feedback_rule.OnTransfer(to_left) == Vote::Carry);

        auto d2 = MakeDraw(BUF, 300, false);
        auto aux2 = MakeDraw(AUX_BUF, 301, false);
        aux2.regs.framebuffer.output_merger.alphablend_enable.Assign(1);
        CHECK(feedback_rule.OnFill(fill) == Vote::Carry);
        CHECK(feedback_rule.OnDraw(d2) == Vote::Carry);
        CHECK(feedback_rule.OnDraw(aux2) == Vote::Carry);
        CHECK(feedback_rule.OnTransfer(to_right) == Vote::Carry);
        feedback_rule.OnFrameEnd(FrameFacts{top_fb, true});
    }
}

TEST_CASE("TwinPassRule: learns twin pass, defers copy, verifies before second pass",
          "[video_core][work_rules]") {
    std::vector<DrawPixelCopy> carried_copies;
    MockRuleVerify verify;
    TwinPassRule rule{[&](const DrawPixelCopy& copy) { carried_copies.push_back(copy); }, &verify};

    constexpr PAddr TARGET = 0x180D4800;
    constexpr PAddr KEEP = 0x18070800;
    constexpr PAddr COPY_SRC = 0x180F0800;
    constexpr PAddr COPY_DST = 0x1808C800;

    auto make_scene_draw = [&](u64 hash, float shift) {
        auto f = MakeDraw(TARGET, hash, false);
        f.uniforms[0].x = Pica::f24::FromFloat32(1.0f + shift);
        return f;
    };

    auto make_copy_quad = [&] {
        auto f = MakeDraw(KEEP, 900, false);
        f.regs.pipeline.num_vertices = 4;
        f.regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::No);
        f.regs.texturing.main_config.texture0_enable.Assign(1);
        f.regs.texturing.texture0.address.Assign(TARGET >> 3);
        f.regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        f.copies_pixels = true;
        f.pixel_copy = DrawPixelCopy{
            .source = COPY_SRC,
            .dest = COPY_DST,
            .row_bytes = 7680,
            .stride_bytes = 8192,
            .rows = 50,
        };
        return f;
    };

    auto make_blend_quad = [&] {
        auto f = MakeDraw(TARGET, 901, false);
        f.regs.pipeline.num_vertices = 4;
        f.regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::No);
        f.regs.texturing.main_config.texture0_enable.Assign(1);
        f.regs.texturing.texture0.address.Assign(KEEP >> 3);
        f.regs.framebuffer.output_merger.alphablend_enable.Assign(1);
        f.regs.framebuffer.output_merger.alpha_blending.factor_source_rgb.Assign(
            Pica::FramebufferRegs::BlendFactor::SourceAlpha);
        f.regs.framebuffer.output_merger.alpha_blending.factor_dest_rgb.Assign(
            Pica::FramebufferRegs::BlendFactor::OneMinusSourceAlpha);
        return f;
    };

    const Pica::FramebufferConfig fb{};
    Pica::DisplayTransferConfig xfer_cfg{};
    const TransferFacts end_xfer{TARGET, TARGET + 0x5DC00, 0x18200000, 0x1825DC00, xfer_cfg};
    auto run_frame = [&](int& skipped_second, bool& copy_deferred, bool& blend_skipped) {
        skipped_second = 0;
        // First pass: 4 draws into TARGET
        for (u64 i = 0; i < 4; ++i) {
            auto d = make_scene_draw(500 + i, 0.0f);
            CHECK(rule.OnDraw(d) == Vote::Carry);
        }
        // Copy quad: TARGET -> KEEP
        auto cp = make_copy_quad();
        copy_deferred = rule.OnDraw(cp) == Vote::Redundant;
        // Second pass: 4 twin draws shifted slightly (0.005 < MAX_SHIFT 0.02)
        for (u64 i = 0; i < 4; ++i) {
            auto d = make_scene_draw(500 + i, 0.005f);
            if (rule.OnDraw(d) == Vote::Redundant) {
                skipped_second++;
            }
        }
        // Blending quad: KEEP over TARGET
        auto bl = make_blend_quad();
        blend_skipped = rule.OnDraw(bl) == Vote::Redundant;
        CHECK(rule.OnTransfer(end_xfer) == Vote::Carry);
        rule.OnFrameEnd(FrameFacts{fb, true});
    };

    // Frame 1 watches TARGET, frames 2..5 learn (FRAMES_ALIKE = 4)
    for (int f = 0; f < 5; ++f) {
        int skipped = 0;
        bool deferred = false;
        bool blend = false;
        run_frame(skipped, deferred, blend);
        CHECK(skipped == 0);
    }

    // Frame 6: second pass + blending skipped, copy deferred
    {
        int skipped = 0;
        bool deferred = false;
        bool blend = false;
        run_frame(skipped, deferred, blend);
        CHECK(skipped == 4);
        CHECK(deferred);
        CHECK(blend);
    }

    // Verify frame: keeps COPY_SRC *before* second pass, draws second pass & blend, calls Apart
    verify.due_result = true;
    {
        int skipped = 0;
        bool deferred = false;
        bool blend = false;
        run_frame(skipped, deferred, blend);
        CHECK(skipped == 0);
        CHECK(!deferred);
        CHECK(!blend);
        CHECK(verify.keep_calls == 1);
        CHECK(verify.last_keep_start == COPY_SRC);
        CHECK(verify.apart_calls == 1);
        CHECK(verify.last_apart_source == COPY_SRC);
    }
}

TEST_CASE("WorkRules chain: Redundant notifies other rules via OnDone",
          "[video_core][work_rules]") {
    class RecordingRule final : public WorkRule {
    public:
        Vote vote;
        u32 done_calls{};
        explicit RecordingRule(Vote v) : vote{v} {}
        const char* Name() const override {
            return "test";
        }
        const char* Why() const override {
            return "test";
        }
        Vote OnDraw(DrawFacts&) override {
            return vote;
        }
        void OnDone() override {
            done_calls++;
        }
    };

    WorkRules rules;
    auto* unseen = rules.Add(std::make_unique<RecordingRule>(Vote::Unseen));
    auto* redundant = rules.Add(std::make_unique<RecordingRule>(Vote::Redundant));

    auto draw = MakeDraw(0x18000000, 1, false);
    CHECK(rules.LeavesOutDraw(draw));
    // Because one rule voted Redundant, OnDone must be called on all rules so Unseen does not
    // mark the target stale
    CHECK(unseen->done_calls == 1);
    CHECK(redundant->done_calls == 1);
}

TEST_CASE("WorkRules chain: unseen mid-run copy does not abort RepeatedEyeRule (order-independent)",
          "[video_core][work_rules]") {
    class CopyVoteRule final : public WorkRule {
    public:
        bool vote_unseen{true};
        const char* Name() const override {
            return "copy_voter";
        }
        const char* Why() const override {
            return "unseen copy";
        }
        Vote OnDraw(DrawFacts&) override {
            return Vote::Carry;
        }
        Vote OnTransfer(const TransferFacts& facts) override {
            return (vote_unseen && facts.dest == 0x181DED00) ? Vote::Unseen : Vote::Carry;
        }
    };

    constexpr PAddr TARGET = 0x180F8000;
    constexpr u32 TARGET_SIZE = 240 * 400 * 4;
    constexpr PAddr LEFT_EYE = 0x18200000;
    constexpr PAddr RIGHT_EYE = 0x18300000;
    constexpr PAddr COPY_DST = 0x181DED00;
    const auto top_fb = MakeTopEyes(LEFT_EYE, RIGHT_EYE);
    Pica::DisplayTransferConfig xfer_cfg{};
    const TransferFacts to_left{TARGET, TARGET + TARGET_SIZE, LEFT_EYE, LEFT_EYE + TARGET_SIZE,
                                xfer_cfg};
    const TransferFacts to_right{TARGET, TARGET + TARGET_SIZE, RIGHT_EYE, RIGHT_EYE + TARGET_SIZE,
                                 xfer_cfg};
    const TransferFacts mid_copy{TARGET + 0xAF80, TARGET + 0x2AF80, COPY_DST, COPY_DST + 0x20000,
                                 xfer_cfg};

    for (bool voter_first : {true, false}) {
        WorkRules rules;
        CopyVoteRule* voter = nullptr;
        if (voter_first) {
            voter = rules.Add(std::make_unique<CopyVoteRule>());
            rules.Add(std::make_unique<RepeatedEyeRule>());
        } else {
            rules.Add(std::make_unique<RepeatedEyeRule>());
            voter = rules.Add(std::make_unique<CopyVoteRule>());
        }
        rules.EndFrame(FrameFacts{top_fb, true});

        auto run_frame = [&] {
            int skipped_right = 0;
            auto c1 = MakeDraw(TARGET, 100, true);
            auto d1 = MakeDraw(TARGET, 200, false);
            auto hud1 = MakeDraw(TARGET, 300, false);
            CHECK_FALSE(rules.LeavesOutDraw(c1));
            CHECK_FALSE(rules.LeavesOutDraw(d1));
            CHECK_FALSE(rules.LeavesOutDraw(hud1));
            CHECK_FALSE(rules.LeavesOutTransfer(to_left));

            auto c2 = MakeDraw(TARGET, 100, true);
            auto d2 = MakeDraw(TARGET, 200, false);
            auto hud2 = MakeDraw(TARGET, 300, false);
            skipped_right += rules.LeavesOutDraw(c2) ? 1 : 0;
            skipped_right += rules.LeavesOutDraw(d2) ? 1 : 0;
            CHECK(rules.LeavesOutTransfer(mid_copy) == voter->vote_unseen);
            skipped_right += rules.LeavesOutDraw(hud2) ? 1 : 0;
            CHECK_FALSE(rules.LeavesOutTransfer(to_right));
            rules.EndFrame(FrameFacts{top_fb, true});
            return skipped_right;
        };

        // 4 learning frames with unseen mid-run copy -> RepeatedEyeRule learns cleanly.
        for (int i = 0; i < 4; ++i) {
            CHECK(run_frame() == 0);
        }
        // Frame 5: all 3 right-eye draws skipped despite mid-run unseen texcopy!
        CHECK(run_frame() == 3);

        // Once the mid-run copy becomes live (Vote::Carry), RepeatedEyeRule aborts at hud2
        // and stops skipping on subsequent frames.
        voter->vote_unseen = false;
        CHECK(run_frame() == 2); // c2, d2 before live copy; hud2 runs and resets frames_alike
        CHECK(run_frame() == 0);
    }
}
