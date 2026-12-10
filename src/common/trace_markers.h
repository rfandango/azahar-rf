// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

// Trace markers for system-wide profilers (Perfetto / systrace).
//
// When built with ENABLE_PROFILING on Android, these emit ATrace sections and counters for the
// app, which show up in Perfetto captures that enable app tracing for it (atrace_apps). In every
// other build they compile to nothing.
//
// The amount of detail is selected once, at first use, through the Android system property
// `debug.azahar.trace`:
//   0 - disabled
//   1 - (default) per-frame work: emulated frames, GPU command lists, command buffer
//       submission and GPU waits, shader and pipeline compilation, surface transfers,
//       presentation and frame limiting, plus per-frame event counters.
//   2 - additionally per-draw, per-SVC and per-HLE-service-call sections. This is high volume
//       and noticeably perturbs timings; use it to understand structure, not to measure.

#include <cstddef>
#include <cstdint>

namespace Common::TraceMarkers {

/// Experimental behaviours that can be switched while a game runs, to measure their effect:
/// `adb shell setprop debug.azahar.experiment <sum of values>`. Polled once per VBlank.
/// Always zero outside profiling builds.
enum Experiment : std::uint32_t {
    SkipEffectDraws = 2,           ///< Drop unlit draws that test depth without writing it (glows,
                                   ///< particles and other blended effects)
    SkipLitDraws = 4,              ///< Drop draws that use fragment lighting
    SkipFlatDraws = 8,             ///< Drop unlit draws without depth test (2D overlays)
    DumpShaders = 16,              ///< Save shaders generated from now on next to the frame dumps
    SkipUnlitSolidDraws = 32,      ///< Drop unlit draws that test and write depth
    GenericVertexShaders = 256,    ///< Vertex shaders test bool uniforms at run time, as before
    LogPresents = 8192,            ///< Log every image the display reports, for the hitch tracker
    NoPresentTimes = 65536,        ///< Do not ask the display for a time for each image
    NoDisplayRateLock = 131072,    ///< Do not keep emulated VBlanks in step with the display
    NoJitCodeCache = 262144,       ///< Do not keep recompiled code for reuse. Read when a title
                                   ///< starts or a save state is loaded.
    InjectHitches = 2097152,       ///< Hold the emulation up for 30 ms once a second, to see how
                                   ///< what depends on its pace copes with frames that come late
    RealtimeAudio = 4194304,       ///< As the "Enable Realtime Audio" setting: sound is produced in
                                   ///< step with real time, however slowly the game runs
    /// Vulkan: all the arithmetic of fragment shaders is marked as needing no more than half
    /// precision, to measure what that is worth. Renders incorrectly.
    RelaxedShaderPrecision = 134217728,
    /// Fragment shaders leave out fragment lighting and use a fixed colour in its place, to
    /// measure what the lighting of a lit fragment costs. Renders incorrectly.
    SkipLightingMath = 268435456,
};

/// More of the same, in a property of their own (`debug.azahar.experiment2`) now that the
/// first has no bits left.
enum Experiment2 : std::uint32_t {
    /// When the emulation is late with the sound, the device goes without until it comes, as
    /// before: no frames are mixed ahead of it
    NoAudioAhead = 8,
    /// Vulkan: a pipeline is built in one piece, its shader stages compiled together, as
    /// before, also where the driver can build the stages one by one and keep each. Read
    /// when a pipeline is first asked for.
    MonolithicPipelines = 32,
    /// Vulkan: a pipeline put together from separately built stages is built again in one
    /// piece in the background and that one drawn with from then on, and a pipeline the
    /// driver's cache holds in one piece is taken from there, as before. Read when a pipeline
    /// is built.
    RebuildPipelinesInOnePiece = 128,
    /// A title that asks for the New 3DS's 804 MHz processor clock gets all of that emulated
    /// CPU time whether the host can deliver it in real time or not, as before
    FixedProcessorClock = 512,
    /// With the decoder thread: the game gets the interrupt that says a command is done when
    /// the host is done with it, not when it hands the command over. As it is otherwise, the
    /// game is told at hand-over, with the delay the command at that place of its frame took
    /// the frame before, and the decoding goes on behind it: a game that waits for "done"
    /// before it goes on works on its next frame while the last is decoded. The bytes of a
    /// command list are copied at hand-over, and what the decoder reads or writes cannot be
    /// touched without waiting for it, or is copied as well where the game keeps writing it
    /// (Memory::MemorySystem::ArmGpuReferences). Read when the emulated GPU is set up.
    LateGpuCompletion = 2147483648,
    /// For measuring. Every command list, sent or called from one, is compared with what
    /// was at its address the time before, and every read and write the game makes on a
    /// cached page is looked up in the cache, for the lines "command lists", "lists called
    /// from them" and "of those" of the hitch summary. Costs a few percent of the emulation
    /// thread.
    MeasureCommandLists = 67108864,
    /// For measuring. Vulkan: counts how much of the vertex and index data of its draws
    /// the game writes anew from frame to frame, and how much of it before the host GPU has
    /// drawn with it, which is what a draw that takes it in place would get wrong
    /// (Vulkan::GuestDataWatch). A line in the log every ten seconds.
    MeasureVertexData = 1048576,
    /// Vulkan, with multisampling: the fragment shader runs once a pixel, not once a
    /// sample. Read when a pipeline is built.
    NoSampleShading = 32768,
    /// For measuring, the picture may be wrong. Vulkan: no render pass loads what its
    /// attachments hold, which tells what the loads cost a GPU that renders in tiles
    NoAttachmentLoads = 2048,
    /// For measuring, the picture may be wrong. Vulkan: no render pass stores depth and
    /// stencil
    NoDepthStores = 4096,
};

/// A third word of them (`debug.azahar.experiment3`): the first two are full.
enum Experiment3 : std::uint32_t {
    /// A game that draws its scene twice, a part of a pixel apart, and blends the two images
    /// (its own anti-aliasing) has both passes drawn. See VideoCore::TwinPassRule.
    KeepSecondScenePass = 1,
    /// For finding out why a scene drawn twice is not taken for one: the first draw of a
    /// second pass that is not like its counterpart in the first is described in the log
    /// (a dozen times).
    ExplainScenePasses = 2,
    /// For seeing that the game does not wait for its storage: every write of the recompiled
    /// code that is kept (Core::JitCodeCache) is held for five seconds first, as a storage
    /// that stalls would.
    SlowCodeStorage = 16,
    /// The depth buffer is made ready with what its memory holds, as before, also for a draw
    /// that overwrites depth and stencil in all of its viewport: read back from the GPU where
    /// another surface has the newest bytes (RasterizerCache::ValidateSurface).
    LoadOverwrittenDepth = 32,
    /// A title is never given less than the Old 3DS's processor clock, as before, also where
    /// the host cannot run it in real time at that (Core::Timing::GovernProcessorClock).
    ConsoleClockFloor = 64,
    /// Vulkan: every draw copies its vertex and index data, as LegacyVertexCopies, but looked
    /// at with every draw, so that it can be turned on and off while a game runs
    /// (RasterizerVulkan::MayReadInPlace).
    CopiedVertexData = 128,
    /// Vulkan: a draw of a few vertices counts as writing all of the rectangle it is confined
    /// to, as before, not just the box around its triangles, so that the second image of its
    /// target is brought up to date in all of that rectangle (RasterizerVulkan::WrittenBy).
    WholeAreaWritten = 256,
    /// For seeing whether the model of the console's GPU is what sets a game's frame rate
    /// (Pica::DelayGenerator): the time it lets pass before a command list is reported done
    /// is a quarter of what it is otherwise.
    FasterConsoleGpu = 512,
    /// The second of two runs of draws that make the same image of the top screen, one for
    /// each eye, is drawn as before (Pica::PicaCore::RepeatedPass). ExplainScenePasses also
    /// has more lines written on why a second run was no repetition.
    KeepRepeatedPass = 1024,
    /// For seeing that neither the game nor the system log waits for the storage the log
    /// file is on: every write of the file is held up as a storage that lets 12 KiB a second
    /// through would hold it (Common::Log, the file backend's writer).
    SlowLogStorage = 2048,
    /// The lists a command list jumps to are read by the decoder where they are in the
    /// emulated memory, as before, and not from the bytes taken along when the list was handed
    /// over (Pica::PicaCore::TakeCalledLists): a game that has been told the list is done may
    /// have rewritten them by then.
    LiveCalledLists = 4096,
    /// Two draws are compared by all the float uniforms their vertex shader can read, as
    /// before, and not only by those that can reach what it puts out or what it branches on
    /// (Pica::PicaCore::FloatUniformsThatMatter).
    AllUniformsRead = 8192,
    /// The recompiled code keeps the guest's r0 to r14 in the state in memory, as before: every
    /// block loads the ones it reads and stores the ones it writes. Without the switch they stay
    /// in registers of the host from block to block (Dynarmic::A32::UserConfig::
    /// pin_guest_registers; arm64 hosts).
    GuestRegistersInMemory = 16384,
    /// With the guest's registers in the host's: a value computed for a guest register is made
    /// in a register of its own and then moved, as in the first form of it, and not made in
    /// the guest register's host register (write_into_guest_registers).
    GuestRegisterMoves = 32768,
    /// A conditional branch of the guest is a block of recompiled code of its own, as before,
    /// and does not end the block of the instructions in front of it
    /// (Dynarmic::A32::UserConfig::fold_conditional_branches).
    LoneConditionalBranches = 65536,
    /// The recompiled code keeps the guest's N, Z, C and V in the state in memory, as before, and
    /// not in the host's own flags from block to block
    /// (Dynarmic::A32::UserConfig::guest_flags_in_host_flags).
    GuestFlagsInMemory = 131072,
    /// The recompiled code clears the host's floating point status before the floating point
    /// instructions of a block and merges it into the state in memory after them, as before,
    /// and does not keep the guest's cumulative flags in the host's register from block to
    /// block (Dynarmic::A32::UserConfig::fp_status_in_host).
    FpStatusInMemory = 262144,
    /// A value that only passes between a floating point register of the guest and memory or
    /// a core register goes through a floating point register of the host, as before
    /// (Dynarmic::A32::UserConfig::fp_registers_through_general).
    FpRegistersThroughFp = 524288,
    /// Calls of the guest note where they will return to in a small list and returns check it,
    /// as before, instead of a return looking its block up in the dispatcher's table where it
    /// stands (Dynarmic::A32::UserConfig::look_up_blocks_in_place).
    ReturnPredictionList = 1048576,
    /// The recompiled code keeps the guest's floating point registers in the state in memory,
    /// as before, and not S0 to S15 in registers of the host from block to block
    /// (Dynarmic::A32::UserConfig::pin_guest_fp_registers).
    GuestFpRegistersInMemory = 2097152,
    /// A conditional instruction of the guest ends the block of recompiled code before it, as
    /// before, and is not kept in that block with its code skipped where the condition does
    /// not hold (Dynarmic::A32::UserConfig::conditional_instructions_in_blocks).
    ConditionalInstructionsSplitBlocks = 4194304,
    /// For testing: the decoder thread waits three milliseconds before it carries out a fill,
    /// a transfer or a copy, so that the game, told it is done, is well ahead of it. Nothing
    /// the game does in that time may reach the command, and nothing the command does may
    /// come after what the game did later.
    SlowTransfers = 8388608,
    /// As before: what a fill, a transfer or a copy reads and writes is held for the decoder
    /// only from the first time the decoder has been at those pages, not from the hand-over of
    /// the command that names them; a copy done in software reads its source where it is, not
    /// the copy of a page that came with the command; and a copy between two places of the
    /// game's memory (DMA) does not wait for the commands handed over before it.
    UnheldCommandRanges = 16777216,
    /// Vulkan, as before: a new image is not written when it is made. What a render pass that
    /// neither loads nor clears then draws into is whatever the image's memory held, the
    /// GPU's side data for it included (Vulkan::InitImages; with a Turnip that leaves an
    /// Adreno's compression flags as it finds them, this reset a Retroid Pocket 5 in
    /// Shinobi 3D). Read when an image is made.
    UnwrittenImages = 67108864,
    // (33554432 and 67108864 switched longer blocks on until 2026-11-23: a conditional branch
    // ahead that leaves its block only where it is taken, and a block that goes on at the
    // target of a jump. Both ran fewer host instructions (2.84 to 2.79 to 2.68 for one of the
    // guest's in Xenoblade Chronicles) and took more time in recompiled code (Kid Icarus +8%
    // and +17%, Luigi's Mansion 2 +4% and +5%): the code behind a branch or inside a called
    // routine is then there once for every block that reaches it, and the host's branch
    // predictor and caches pay for the copies. The code was taken out.)
    /// For measuring: every instruction of the guest counts as one unit of emulated time, so
    /// that the time the emulated cores have run (GuestTicks) is the number of instructions
    /// they executed. Changes how fast the emulated processor is, and the recompiled code is
    /// neither taken from nor put into the store on disk.
    CountGuestInstructions = 134217728,
    /// Accesses of a block that go by the same value of a register at fixed distances (the
    /// fields of a structure, the slots of the stack) share the host address of that value
    /// and are one host instruction each (Dynarmic::A32::UserConfig::share_host_addresses):
    /// 0.07 host instructions fewer for each guest instruction, by the count of what runs.
    /// Built and checked for giving the same results (2026-11-23). Off unless asked for
    /// here: it runs fewer instructions and takes the same time, on the fast cores of the
    /// Retroid Pocket 5 (time in recompiled code with and without it: Kid Icarus 1.09 against
    /// 1.10 s, Xenoblade 3.52 against 3.55 s, Luigi's Mansion 2 2.30 against 2.29 s) and on
    /// its slow, in-order cores (Kid Icarus 2.78 against 2.77-2.79 s). Read when a game's
    /// recompiler is made: set before the game starts.
    ShareHostAddresses = 1073741824,
    /// For telling where a mesh goes wrong: the vertex shader of every draw runs on the CPU
    /// (as with hardware shaders off in the settings, but for this run only), so that the
    /// host GPU gets vertices that are shaded already. A mesh that is right with this and
    /// wrong without has its fault in the host's vertex shader or in what that is given.
    CpuVertexShading = 2147483648,
};

/// Yet more of them, read from the system property `debug.azahar.experiment4`: what is done to show
/// the picture that was drawn.
enum Experiment4 : std::uint32_t {
    /// Code is translated when it is asked for and no sooner (Core::AheadTranslation). Read, like
    /// the next one, when a game's recompiler is made: set before the game starts.
    NoAheadTranslation = 64,
    /// Five bits: parts of direct translation left out (UserConfig::direct_translation_without)
    TranslationWithout = 256 * 31,
    /// Vulkan: the combiners of fragment shaders work in full precision, as before
    /// (Pica::Shader::Generator::SPIRV::FragmentModule)
    FullPrecisionCombiners = 8192,
    /// Measurement only, the picture is wrong: draws sample an empty texture in place of every
    /// ETC1 and ETC1A4 one, which shows what sampling those costs the GPU at most (what keeping
    /// them compressed could save) (RasterizerVulkan::SyncTextureUnits)
    SkipEtcTextures = 65536,
    /// Checking aid: every fourth list found unchanged is drawn after all, and what it draws is
    /// compared with what would have been put back (differences in the log)
    VerifyListRepeat = 2097152,
    /// Measuring aid: textures of one or two channels (I8, A8, I4, A4, IA8, IA4, RG8) are not
    /// sampled, an empty one stands in: what all their memory traffic costs, the most storing
    /// them in fewer bytes could save (pictures wrong)
    SkipNarrowTextures = 4194304,
    /// A render target the game shrinks to half when it shows it is drawn at half the scale only
    /// from 2x up, as before: below that it is drawn at the full scale and half its pixels are
    /// thrown away (VideoCore::RasterizerCache::ApplyDownscaledTargetScale)
    HalfScaleFromDouble = 8388608,
    /// The copy that keeps the first image of a scene drawn twice is carried out where the game
    /// has it, as before, also while nothing reads what it keeps (VideoCore::TwinPassRule)
    KeepSceneCopy = 16777216,
    /// Measuring aid: only draws that write depth and neither blend nor test alpha are carried
    /// out where there is a depth buffer: how often a pixel is shaded by them alone, the part of
    /// the overdraw that drawing depth first could save (pictures wrong)
    OnlyOpaqueDraws = 33554432,
    /// Checking aid: every frame gets its image on the render thread, also when one is at hand
    AlwaysLateImage = 268435456,
    /// Vulkan: the draws of a render pass are recorded as they come, none of them first for its
    /// depth alone, whatever else is asked for (Vulkan::RasterizerVulkan::DepthFirst)
    NoDepthFirst = 536870912,
    /// Checking and measuring aid for the above: depth is drawn first in every run of draws it
    /// can be drawn first in, without the turns that find out whether it pays
    AlwaysDepthFirst = 1073741824,
};

/// More of the same, read from `debug.azahar.experiment5`.
enum Experiment5 : std::uint32_t {
    /// Depth drawn first (Vulkan::RasterizerVulkan::DepthFirst): a draw whose depth was drawn
    /// first is drawn in its place with the test and the depth write the game gave it, not with
    /// the test at "equal" and depth not written
    DepthFirstKeepsTest = 1,
    /// Checking aid, pictures wrong: a draw that writes depth and lets the colour below it show
    /// does not end a run of draws held back, as at first
    DepthFirstPastVeils = 2,
    /// Depth drawn first: draws are held back only from the first whose depth can be drawn
    /// first, as at first, not from the first draw of the pass
    DepthFirstFromFirstSuch = 4,
    /// Measuring aid: depth is drawn first with the draw's own fragment shader, its colour
    /// masked out, not with the one that leaves the colour out (what a GPU that cannot leave
    /// the fragment stage out of a draw pays for a shader whose result nobody uses)
    DepthFirstOwnShader = 8,
    /// Checking aid: the order of a pass's draws as depth first takes them, in the log every
    /// few seconds
    DepthFirstOrderLog = 16,
    /// Measuring aids: a draw whose depth was drawn first is drawn twice in its place, and the
    /// draws for depth alone are drawn twice: what each part costs, found by adding to the
    /// GPU's work (taking work away makes the GPU's clock drop, and times stop comparing)
    DepthFirstPlaceTwice = 32,
    DepthFirstTwice = 64,
    /// Depth drawn first: the draws for depth alone come in the game's order, as at first, not
    /// the last one first
    DepthFirstInGameOrder = 128,
    /// Depth is drawn first where turns of frames with and without find that it pays. It is
    /// NOT done unless this is set (or AlwaysDepthFirst): see the note on the driver's hang at
    /// Vulkan::RasterizerVulkan::DepthFirst.
    DepthFirstByTurns = 256,
    /// Checking aid: a watched write (`debug.azahar.watch`) stops the program at the end of the
    /// block of its store, not wherever the recompiler next looks: blocks are not linked. Read
    /// when a game's recompiler is made.
    PreciseMemoryHalts = 1024,
    /// Vulkan: the depth and stencil a command list left, put back when the list comes again
    /// unchanged, are copied into the target at once, as they were, not when something is about
    /// to read them: see Vulkan::TextureRuntime::CopyWhenUsed.
    EagerDepthPutBack = 4096,
    /// Android: the emulated program's code is not run natively (Core::ARM_Native) even where the
    /// setting asks for it and the host can: the JIT runs it, as before. Read when a game starts.
    NoNativeExecution = 8192,
    /// Vulkan: the source of a vertex shader new to the session is written on the thread that
    /// draws, as before, not by a worker with the draw left out meanwhile
    /// (Vulkan::ShaderDiskCache::UseProgrammableVertexShader)
    VertexSourcesWhileDrawing = 65536,
    /// Vulkan, checking aid: every draw the stand-in fragment shader knows is drawn with it,
    /// whether its own pipeline is there or not (Vulkan::StandIn): to compare the pictures of
    /// the two and to see what the stand-in costs
    StandInForAll = 2097152,
    /// Vulkan: a draw whose pipeline is not built yet is drawn with the stand-in fragment
    /// shader, as with the setting for it at "on" (Vulkan::StandIn). Read when a game starts.
    StandInShaders = 4194304,
    /// Vulkan, measuring aid: draws with the stand-in fragment shader are shaded pixel by
    /// pixel also where the GPU can shade them more coarsely (SetStandInShadingRate). Read
    /// when a game starts.
    StandInAtFullRate = 8388608,
    /// Vulkan, measuring aid: no draw is drawn with the stand-in fragment shader, as with the
    /// setting for it at "off". Read when a game starts.
    NoStandInShaders = 16777216,
    /// Vulkan, measuring aid: a draw left out for its vertex stage is left out, as before, also
    /// where the stand-in fragment shader could draw it with its vertices shaded on the CPU
    /// (Vulkan::RasterizerVulkan::StandInOnCpu)
    StandInNoCpuVertices = 33554432,
    /// Vulkan, comparing aid: a screen shown smaller than its image is drawn with one filtered
    /// sample a pixel, as with the setting for supersampling off
    /// (Vulkan::RendererVulkan::Supersamples). Looked at with every frame.
    NoSupersampling = 268435456,
};

/// Bits of `debug.azahar.experiment6`, as those of experiment5
enum Experiment6 : std::uint32_t {
    /// The look at which work is seen writes to the log, once each time this is set, what the
    /// last frame was made of: each kind of work once, whether it is needed, for which rows,
    /// and the step that reads what it makes (VideoCore::FrameLiveness::Explain).
    ExplainUnseenWork = 4,
    /// The recompiled code is given the timer's ticks left in a slice as its own to count, as
    /// before, also where the two differ (a title at the New 3DS's clock, a CPU clock setting
    /// other than 100%): at three times the clock each run then uses a third of its slice
    /// (Core::Timing::Timer::GetInstructionTicksLeft). Looked at with every run: for comparing
    /// the two in one session.
    LegacySliceTicks = 32,
    /// A checking aid: in two VBlanks of every 64 the draws the host would shade are treated as
    /// draws whose vertex shader's source is still being written, as the first draw with a new
    /// vertex shader is (RasterizerVulkan::SetupVertexShader): what a cold shader cache does to
    /// the picture, at known times and with the caches warm. With 128 only draws of up to six
    /// vertices, with 256 only larger ones, with 512 none of more than 24 (so 256 and 512: those
    /// of 7 to 24, the quads of a filter drawn several at a time). Looked at with every draw.
    VertexSourcesPendingByTurns = 64,
    PendingByTurnsSmallOnly = 128,
    PendingByTurnsLargeOnly = 256,
    PendingByTurnsUpTo24 = 512,
    /// Vulkan, a checking aid: every render pass is written to the log as it begins and ends
    /// (its framebuffer, the images it draws to, whether it clears or loads them), and with it
    /// every clear that is held back for a pass or carried out on its own, every image a surface
    /// leaves for another, and the image each screen is shown from: lines that begin "PassLog:"
    /// (Vulkan::RenderManager). For telling whether a wrong picture was asked for or was made
    /// of the right commands. Looked at with every pass.
    PassLog = 8192,
    /// Vulkan, checking aids for a clear that a render pass does as it begins: just before such
    /// a pass, its colour image is cleared to magenta (the first) and its depth image to the
    /// nearest depth (the second), each as a clear by itself. Where the pass's own clear is
    /// carried out neither is seen; where it is lost, the picture is magenta, or nothing of the
    /// scene is drawn (Vulkan::RenderManager::BeginRendering).
    MarkColourBeforePassClear = 65536,
    MarkDepthBeforePassClear = 131072,
};

/// A hold-up of the emulation asked for through `debug.azahar.stall`, as
/// "<milliseconds>/<every so many VBlanks>": "150/180" holds it up for 150 ms every three
/// seconds, "12/1" makes a game that runs slow all the time. For seeing how what depends on
/// the emulation's pace, the sound above all, copes with it. Zero when none is asked for.
struct InjectedStall {
    std::uint32_t milliseconds;
    std::uint32_t every;
};

#ifdef CITRA_ENABLE_TRACE_MARKERS
/// Currently active Experiment flags.
std::uint32_t Experiments();
/// Currently active Experiment2 flags.
std::uint32_t Experiments2();
/// Currently active Experiment3 flags.
std::uint32_t Experiments3();
/// Currently active Experiment4 flags.
std::uint32_t Experiments4();
/// Currently active Experiment5 flags.
std::uint32_t Experiments5();
/// Currently active Experiment6 flags.
std::uint32_t Experiments6();
/// How many times as often the emulated display refreshes, 1 to 4: `debug.azahar.vblank_mult`
/// (VideoCore::GPU::VBlankCallback)
std::uint32_t RefreshMultiplier();
/// Every image of a faster emulated display presented, paced at 60 Hz (the game then runs
/// slower in step), to see the images a frame-rate patch draws in between:
/// `debug.azahar.present_all`
bool PresentEveryImage();
/// The hold-up currently asked for.
InjectedStall Stall();
/// Emulated time the recompiled code has run for, all cores, since the start
void NoteGuestTicks(std::uint64_t ticks);
std::uint64_t GuestTicks();
#else
constexpr std::uint32_t Experiments() {
    return 0;
}
constexpr std::uint32_t Experiments2() {
    return 0;
}
constexpr std::uint32_t Experiments3() {
    return 0;
}
constexpr std::uint32_t Experiments4() {
    return 0;
}
constexpr std::uint32_t Experiments5() {
    return 0;
}
constexpr std::uint32_t Experiments6() {
    return 0;
}
constexpr std::uint32_t RefreshMultiplier() {
    return 1;
}
constexpr bool PresentEveryImage() {
    return false;
}
constexpr InjectedStall Stall() {
    return {};
}
constexpr void NoteGuestTicks(std::uint64_t) {}
constexpr std::uint64_t GuestTicks() {
    return 0;
}
#endif

} // namespace Common::TraceMarkers

#ifdef CITRA_ENABLE_TRACE_MARKERS

#include <type_traits>

namespace Common::TraceMarkers {

enum class Level : int {
    Off = 0,
    Frame = 1,
    Detail = 2,
};

/// Events counted per emulated frame and emitted as `azahar.*` counter tracks by EndFrame().
enum class Counter : std::size_t {
    HwDraws,           ///< Draw batches whose vertex shading runs on the host GPU
    SwDraws,           ///< Draw batches whose vertex shading runs on the CPU
    SwVertices,        ///< Vertices shaded on the CPU (shader JIT or interpreter)
    CommandLists,      ///< PICA command lists processed
    ShaderCompiles,    ///< Host shader modules generated and compiled
    ShaderJitCompiles, ///< PICA shaders compiled by the CPU shader JIT
    PipelineBuilds,    ///< Host graphics pipelines built by the driver
    SurfaceUploads,    ///< Guest memory -> host texture uploads
    SurfaceDownloads,  ///< Host texture -> guest memory readbacks
    SurfaceCopies,     ///< Host texture -> host texture copies
    Submits,           ///< Command buffer submissions
    GpuWaits,          ///< Times a thread blocked waiting for GPU completion
    Count,
};

/// Returns true when the app is being traced and the configured level includes `level`.
bool IsEnabled(Level level);

void BeginSection(const char* name);
void EndSection();

/// These check IsEnabled(Level::Frame) themselves.
void BeginAsyncSection(const char* name, std::int32_t cookie);
void EndAsyncSection(const char* name, std::int32_t cookie);
void SetCounterIfEnabled(const char* name, std::int64_t value);

/// Adds to a per-frame counter. Cheap no-op when not tracing.
void Increment(Counter counter, std::uint64_t amount = 1);

/// Marks the end of an emulated frame: emits and resets the per-frame counters.
void EndFrame();

/// Reads the experiment flags and the hold-up anew, as EndFrame() does: for what has changed
/// them before the first frame (Common::Diagnostics::LoadControlFile).
void RefreshSettings();

class [[nodiscard]] ScopedSection {
public:
    ScopedSection(Level level, const char* name) : active{IsEnabled(level)} {
        if (active) {
            BeginSection(name);
        }
    }

    /// Takes a callable returning the name (a std::string), invoked only while tracing.
    template <typename MakeName>
        requires std::is_invocable_v<MakeName>
    ScopedSection(Level level, MakeName&& make_name) : active{IsEnabled(level)} {
        if (active) {
            BeginSection(make_name().c_str());
        }
    }

    ~ScopedSection() {
        if (active) {
            EndSection();
        }
    }

    ScopedSection(const ScopedSection&) = delete;
    ScopedSection& operator=(const ScopedSection&) = delete;

private:
    bool active;
};

} // namespace Common::TraceMarkers

#define CITRA_TRACE_CONCAT_IMPL(a, b) a##b
#define CITRA_TRACE_CONCAT(a, b) CITRA_TRACE_CONCAT_IMPL(a, b)

/// Section covering the rest of the enclosing scope, recorded at the default (frame) level.
#define CITRA_TRACE_SCOPE(name)                                                                    \
    const ::Common::TraceMarkers::ScopedSection CITRA_TRACE_CONCAT(citra_trace_scope_, __LINE__) { \
        ::Common::TraceMarkers::Level::Frame, name                                                 \
    }

/// Section covering the rest of the enclosing scope, recorded only at the detail level.
#define CITRA_TRACE_SCOPE_DETAIL(name)                                                             \
    const ::Common::TraceMarkers::ScopedSection CITRA_TRACE_CONCAT(citra_trace_scope_, __LINE__) { \
        ::Common::TraceMarkers::Level::Detail, name                                                \
    }

/// Frame-level section whose name is built with fmt::format, only while tracing. The including
/// file must provide fmt.
#define CITRA_TRACE_SCOPE_FMT(...)                                                                 \
    const ::Common::TraceMarkers::ScopedSection CITRA_TRACE_CONCAT(citra_trace_scope_, __LINE__) { \
        ::Common::TraceMarkers::Level::Frame, [&] { return fmt::format(__VA_ARGS__); }             \
    }

#define CITRA_TRACE_COUNT(counter)                                                                 \
    ::Common::TraceMarkers::Increment(::Common::TraceMarkers::Counter::counter)

#define CITRA_TRACE_COUNT_N(counter, amount)                                                       \
    ::Common::TraceMarkers::Increment(::Common::TraceMarkers::Counter::counter,                    \
                                      static_cast<std::uint64_t>(amount))

#define CITRA_TRACE_END_FRAME() ::Common::TraceMarkers::EndFrame()

/// Asynchronous section: may begin and end in different scopes; shown on its own track.
#define CITRA_TRACE_ASYNC_BEGIN(name, cookie)                                                      \
    ::Common::TraceMarkers::BeginAsyncSection(name, static_cast<std::int32_t>(cookie))
#define CITRA_TRACE_ASYNC_END(name, cookie)                                                        \
    ::Common::TraceMarkers::EndAsyncSection(name, static_cast<std::int32_t>(cookie))

/// Sets a counter track to an absolute value.
#define CITRA_TRACE_SET_COUNTER(name, value)                                                       \
    ::Common::TraceMarkers::SetCounterIfEnabled(name, static_cast<std::int64_t>(value))

#else

#define CITRA_TRACE_SCOPE(name) static_cast<void>(0)
#define CITRA_TRACE_SCOPE_DETAIL(name) static_cast<void>(0)
#define CITRA_TRACE_SCOPE_FMT(...) static_cast<void>(0)
#define CITRA_TRACE_COUNT(counter) static_cast<void>(0)
#define CITRA_TRACE_COUNT_N(counter, amount) static_cast<void>(0)
#define CITRA_TRACE_END_FRAME() static_cast<void>(0)
#define CITRA_TRACE_ASYNC_BEGIN(name, cookie) static_cast<void>(0)
#define CITRA_TRACE_ASYNC_END(name, cookie) static_cast<void>(0)
#define CITRA_TRACE_SET_COUNTER(name, value) static_cast<void>(0)

#endif
