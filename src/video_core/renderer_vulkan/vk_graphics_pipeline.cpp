// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <atomic>
#include <boost/container/static_vector.hpp>
#ifdef __ANDROID__
#include <algorithm>
#include <array>
#include <cerrno>
#include <fstream>
#include <mutex>
#include <optional>
#include <vector>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include "common/alignment.h"
#include "common/hash.h"
#include "common/hitch_tracker.h"
#include "common/microprofile.h"
#include "common/trace_markers.h"
#include "video_core/renderer_vulkan/pica_to_vk.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_render_manager.h"
#include "video_core/renderer_vulkan/vk_shader_timing.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"

namespace Vulkan {

MICROPROFILE_DEFINE(Vulkan_Pipeline, "Vulkan", "Pipeline Building", MP_RGB(0, 192, 32));

vk::ShaderStageFlagBits MakeShaderStage(std::size_t index) {
    switch (index) {
    case 0:
        return vk::ShaderStageFlagBits::eVertex;
    case 1:
        return vk::ShaderStageFlagBits::eFragment;
    case 2:
        return vk::ShaderStageFlagBits::eGeometry;
    default:
        LOG_CRITICAL(Render_Vulkan, "Invalid shader stage index!");
        UNREACHABLE();
    }
    return vk::ShaderStageFlagBits::eVertex;
}

u64 StaticPipelineInfo::OptimizedHash(const Instance& instance) const {
    u64 info_hash = Common::HashCombine(
        shader_ids[0], shader_ids[1], shader_ids[2], Common::ComputeStructHash64(vertex_layout),
        Common::ComputeStructHash64(attachments), Common::ComputeStructHash64(blending));

    if (!instance.IsExtendedDynamicStateSupported()) {
        info_hash = Common::HashCombine(info_hash, Common::ComputeStructHash64(rasterization),
                                        Common::ComputeStructHash64(depth_stencil));
    }

    return info_hash;
}

u16 PipelineInfo::GetFinalColorWriteMask(const Instance& instance) {
    u16 color_write_mask = state.blending.color_write_mask;
    const bool is_logic_op_emulated =
        instance.NeedsLogicOpEmulation() && !state.blending.blend_enable;
    const bool is_logic_op_noop = state.blending.logic_op == Pica::FramebufferRegs::LogicOp::NoOp;
    if (is_logic_op_emulated && is_logic_op_noop) {
        // Color output is disabled by logic operation. We use color write mask to skip
        // color but allow depth write.
        color_write_mask = 0;
    }
    return color_write_mask;
}

Shader::Shader(const Instance& instance) : device{instance.GetDevice()} {}

Shader::Shader(const Instance& instance, vk::ShaderStageFlagBits stage, std::string code)
    : Shader{instance} {
    module = Compile(code, stage, instance.GetDevice());
    MarkDone();
}

Shader::Shader(const Instance& instance, std::span<const u32> spirv) : Shader{instance} {
    module = CompileSPV(spirv, instance.GetDevice());
    MarkDone();
}

Shader::~Shader() {
    if (device && module) {
        device.destroyShaderModule(module);
    }
}

GraphicsPipeline::GraphicsPipeline(const Instance& instance_, RenderManager& renderpass_cache_,
                                   const PipelineInfo& info_, vk::PipelineCache pipeline_cache_,
                                   vk::PipelineLayout layout_, std::array<Shader*, 3> stages_,
                                   Common::ThreadWorker* worker_, PipelineParts* parts_,
                                   Common::ThreadWorker* urgent_worker_)
    : instance{instance_}, renderpass_cache{renderpass_cache_}, worker{worker_},
      urgent_worker{urgent_worker_ ? urgent_worker_ : worker_}, parts{parts_},
      pipeline_layout{layout_}, pipeline_cache{pipeline_cache_}, info{info_}, stages{stages_} {}

GraphicsPipeline::~GraphicsPipeline() = default;

namespace {

/// Puts the calling worker thread ahead of threads of ordinary priority, once. It builds
/// what a draw is waiting for, while the other build workers, as many as there are fast
/// cores, are busy with a dozen pipelines the scene just brought: sharing the cores with
/// them a fragment stage of 4 ms was seen to take 15 to 39.
void RunAheadOfOtherBuilds() {
#ifdef __ANDROID__
    static thread_local bool done = false;
    if (!done) {
        done = true;
        // The level Android gives the threads that draw the display
        constexpr int AHEAD = -8;
        if (setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), AHEAD) != 0) {
            LOG_WARNING(Render_Vulkan, "Could not raise a build worker's priority: {}", errno);
        }
    }
#endif
}

std::atomic_bool background_builds_throttled{false};

#ifdef __ANDROID__
struct BuildCores {
    cpu_set_t all;
    cpu_set_t slowest;
    bool has_slowest;
};

/// All cores, and those of the slowest cluster where the cores are not all alike
BuildCores FindBuildCores() {
    std::vector<long> max_freqs;
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        std::ifstream file{
            fmt::format("/sys/devices/system/cpu/cpu{}/cpufreq/cpuinfo_max_freq", cpu)};
        long max_freq{};
        if (!(file >> max_freq)) {
            break;
        }
        max_freqs.push_back(max_freq);
    }
    BuildCores cores{};
    CPU_ZERO(&cores.all);
    CPU_ZERO(&cores.slowest);
    if (max_freqs.empty()) {
        return cores;
    }
    const long slowest = *std::ranges::min_element(max_freqs);
    for (std::size_t cpu = 0; cpu < max_freqs.size(); cpu++) {
        CPU_SET(cpu, &cores.all);
        if (max_freqs[cpu] == slowest) {
            CPU_SET(cpu, &cores.slowest);
        }
    }
    cores.has_slowest = CPU_COUNT(&cores.slowest) < CPU_COUNT(&cores.all);
    return cores;
}

const BuildCores& Cores() {
    static const BuildCores cores = FindBuildCores();
    return cores;
}

/// Where a build worker is: as it was made (the workers are made on the emulation thread and so
/// came to its cores, the fast ones, where every build then competed with it), on all cores, or
/// held back
enum class Placement { Unplaced, AsMade, AllCores, HeldBack };
thread_local Placement placement = Placement::Unplaced;

/// The build workers, each in a place of its own from its first job to its end, so that one a
/// draw comes to wait for can be let go by the thread that waits (LetBuilderGo). `held` and the
/// scheduling that goes with it change under the mutex, by the worker itself or by who lets it
/// go; `let_go` tells the worker at its next job that it is not held back any more.
struct WorkerPlace {
    std::atomic<pid_t> tid{0};
    std::atomic<bool> let_go{false};
    bool held{false};
};
std::array<WorkerPlace, 64> worker_places;
std::mutex worker_places_mutex;

struct OwnWorkerPlace {
    WorkerPlace* place{};
    ~OwnWorkerPlace() {
        if (place) {
            std::scoped_lock lock{worker_places_mutex};
            place->held = false;
            place->tid.store(0, std::memory_order_relaxed);
        }
    }
};
thread_local OwnWorkerPlace own_worker_place;

/// The calling worker's place, taken at its first call; null if all are taken (the worker is
/// then never held back)
WorkerPlace* OwnPlace() {
    if (!own_worker_place.place) {
        std::scoped_lock lock{worker_places_mutex};
        for (WorkerPlace& candidate : worker_places) {
            if (candidate.tid.load(std::memory_order_relaxed) == 0) {
                candidate.held = false;
                candidate.let_go.store(false, std::memory_order_relaxed);
                candidate.tid.store(gettid(), std::memory_order_relaxed);
                own_worker_place.place = &candidate;
                break;
            }
        }
    }
    return own_worker_place.place;
}
#endif

} // Anonymous namespace

int BuilderId() {
#ifdef __ANDROID__
    return static_cast<int>(gettid());
#else
    return 0;
#endif
}

namespace {
std::atomic<VkPipelineCache> stand_in_driver_cache{};
} // Anonymous namespace

void SetStandInDriverCache(vk::PipelineCache cache) {
    stand_in_driver_cache.store(static_cast<VkPipelineCache>(cache), std::memory_order_release);
}

bool Shader::CompileIfUnclaimed() {
    if (compile_claimed.test_and_set()) {
        return false;
    }
    // (Only the first caller comes here, so nothing else reads or resets `compile`)
    if (!compile) {
        return false;
    }
    builder.store(BuilderId(), std::memory_order_relaxed);
    compile();
    compile = {};
    builder.store(0, std::memory_order_relaxed);
    return true;
}

void SetBackgroundBuildsThrottled(bool throttled) {
    if (background_builds_throttled.exchange(throttled, std::memory_order_relaxed) == throttled) {
        return;
    }
#ifdef __ANDROID__
    LOG_INFO(Render_Vulkan, "Shader and pipeline builds nothing waits for: {}",
             throttled ? "held back (idle scheduling, the slowest cores where allowed)"
                       : "on all cores");
#endif
}

void PlaceBuildWorker(bool background, [[maybe_unused]] int normal_nice) {
#ifdef __ANDROID__
    // The niceness of the threads that are given way to
    constexpr int BELOW_OTHERS = 10;
    WorkerPlace* const place = OwnPlace();
    const Placement wanted =
        background && place && background_builds_throttled.load(std::memory_order_relaxed)
            ? Placement::HeldBack
            : Placement::AllCores;
    static thread_local cpu_set_t made_cores;
    static thread_local int made_nice = 0;
    if (placement == Placement::HeldBack && place &&
        place->let_go.exchange(false, std::memory_order_relaxed)) {
        // Let go while a draw waited for what it had in hand (LetBuilderGo): it has run as a
        // worker on all cores since
        placement = Placement::AllCores;
    }
    if (placement == wanted) {
        return;
    }
    const pid_t tid = gettid();
    if (placement == Placement::Unplaced) {
        CPU_ZERO(&made_cores);
        if (sched_getaffinity(0, sizeof(made_cores), &made_cores) != 0) {
            CPU_ZERO(&made_cores);
        }
        errno = 0;
        const int nice = getpriority(PRIO_PROCESS, static_cast<id_t>(tid));
        made_nice = errno == 0 ? nice : normal_nice;
    }
    const bool first = placement == Placement::Unplaced;
    placement = wanted;
    if (first && wanted == Placement::AsMade) {
        return;
    }

    // Under the lock, so that a thread that comes to wait for this worker finds it either held
    // back, scheduling and all, or not
    std::scoped_lock lock{worker_places_mutex};
    if (place) {
        place->held = wanted == Placement::HeldBack;
        place->let_go.store(false, std::memory_order_relaxed);
    }

    // The slowest cores only where the system lets the app's threads on them: some devices keep
    // the app in front to the fast cores (the Adreno 722 device: cores 3 to 7 of 8, cpuset
    // top-app), and there the whole app shares those. Once refused, not tried again.
    const BuildCores& cores = Cores();
    static std::atomic_bool slowest_refused{false};
    bool on_slowest = false;
    if (wanted == Placement::HeldBack && cores.has_slowest &&
        !slowest_refused.load(std::memory_order_relaxed)) {
        on_slowest = sched_setaffinity(0, sizeof(cores.slowest), &cores.slowest) == 0;
        if (!on_slowest && !slowest_refused.exchange(true, std::memory_order_relaxed)) {
            LOG_INFO(Render_Vulkan,
                     "The slowest cores are not the app's to use here ({}): builds held back "
                     "on the cores it has",
                     errno);
        }
    }
    if (!on_slowest) {
        // All cores as far as the system lets the app have them (it leaves out the others), or
        // the cores the thread was made with
        const cpu_set_t& set = wanted == Placement::AsMade ? made_cores : cores.all;
        if (CPU_COUNT(&set) != 0 && sched_setaffinity(0, sizeof(set), &set) != 0) {
            LOG_WARNING(Render_Vulkan, "Could not place a build worker: {}", errno);
        }
    }
    // Held back, a worker runs only on a core no ordinary thread wants (SCHED_IDLE): one that
    // wakes up, the emulation thread above all, takes the core from it at once. A lower nice
    // value alone still shares the core for a while.
    const sched_param param{};
    if (sched_setscheduler(0, wanted == Placement::HeldBack ? SCHED_IDLE : SCHED_OTHER, &param) !=
        0) {
        LOG_WARNING(Render_Vulkan, "Could not set a build worker's scheduling: {}", errno);
    }
    const int nice = wanted == Placement::AsMade     ? made_nice
                     : wanted == Placement::HeldBack ? std::max(normal_nice, BELOW_OTHERS)
                                                     : normal_nice;
    if (setpriority(PRIO_PROCESS, static_cast<id_t>(tid), nice) != 0) {
        LOG_WARNING(Render_Vulkan, "Could not set a build worker's priority: {}", errno);
    }
#endif
}

void LetBuilderGo([[maybe_unused]] int builder) {
#ifdef __ANDROID__
    if (builder == 0) {
        return;
    }
    // A held-back worker that waits for another is background work itself, unless it was let
    // go for a waiting draw and is on that draw's errand now
    if (placement == Placement::HeldBack &&
        !(own_worker_place.place &&
          own_worker_place.place->let_go.load(std::memory_order_relaxed))) {
        return;
    }
    std::scoped_lock lock{worker_places_mutex};
    for (WorkerPlace& place : worker_places) {
        if (place.tid.load(std::memory_order_relaxed) != builder) {
            continue;
        }
        if (!place.held) {
            return;
        }
        place.held = false;
        place.let_go.store(true, std::memory_order_relaxed);
        const pid_t tid = static_cast<pid_t>(builder);
        const sched_param param{};
        sched_setscheduler(tid, SCHED_OTHER, &param);
        setpriority(PRIO_PROCESS, static_cast<id_t>(tid), 0);
        const BuildCores& cores = Cores();
        if (CPU_COUNT(&cores.all) != 0) {
            sched_setaffinity(tid, sizeof(cores.all), &cores.all);
        }
        LOG_SHADER_TIMING("A held-back build worker let go: a draw waits for what it has in hand");
        return;
    }
#endif
}

bool GraphicsPipeline::TryBuild(bool wait_built, bool for_draw) {
    if (for_draw) {
        if (first_asked == ShaderTiming::Clock::time_point{}) {
            first_asked = ShaderTiming::Clock::now();
        }
        if (!wait_built) {
            draws_left_out.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // The pipeline is currently being compiled. We can either wait for it
    // or skip the draw.
    if (is_pending) {
        return wait_built;
    }

    // The shaders may still be on their way through the shader workers. The build is queued
    // all the same and waits for them there, which is a matter of milliseconds. It used to be
    // left for the next draw with this pipeline to queue: a frame later at the best, and at a
    // change of scene, when frames are long and everything is new, several hundred
    // milliseconds later (Monster Hunter 4 Ultimate after a save state: 474 ms median).
    const bool shaders_pending = std::any_of(
        stages.begin(), stages.end(), [](Shader* shader) { return shader && !shader->IsDone(); });

    // Ask the driver if it can give us the pipeline quickly.
    if (!shaders_pending && instance.IsPipelineCreationCacheControlSupported()) {
        [[maybe_unused]] const auto probe_start = ShaderTiming::Clock::now();
        const bool found = Build(true);
        if (for_draw) {
            LOG_SHADER_TIMING("Pipeline probe: {} in {:.2f} ms on the emulation thread, {:.1f} ms "
                              "after the first draw, {} draws left out before",
                              found ? "found" : "not found", ShaderTiming::MsSince(probe_start),
                              ShaderTiming::MsBetween(first_asked, probe_start),
                              draws_left_out.load(std::memory_order_relaxed) -
                                  (wait_built ? 0 : 1));
        }
        if (found) {
            return true;
        }
    }

    // Fallback to (a)synchronous compilation
    queued = ShaderTiming::Clock::now();
    // A draw that waits has the render thread stand still until this is built, and when the
    // scene has just changed the workers have dozens of other pipelines on their lists and
    // each of them is in the middle of one: such a build goes to workers kept for it, and
    // starts at once (measured: 5 and 16 ms before a worker was free, with fragment stages
    // of 14 and 16 ms to build after that)
    const bool waited_for = wait_built && urgent_worker != worker;
    (wait_built ? urgent_worker : worker)->QueueWork([this, waited_for, wait_built] {
        if (waited_for) {
            RunAheadOfOtherBuilds();
        } else {
            PlaceBuildWorker(!wait_built);
        }
        if (!build_claimed.test_and_set()) {
            Build();
        }
    });
    is_pending = true;
    return wait_built;
}

bool GraphicsPipeline::BuildNowOrWait() {
    if (IsDone()) {
        return false;
    }
    if (!build_claimed.test_and_set()) {
        Build(false, true);
        return true;
    }
    // A worker has the build: if it is one held back, it is let go for this
    LetBuilderGo(builder.load(std::memory_order_relaxed));
    WaitDone();
    return false;
}

bool GraphicsPipeline::Build(bool fail_on_compile_required, bool for_waiting_draw, bool optimize) {
    MICROPROFILE_SCOPE(Vulkan_Pipeline);
    CITRA_HITCH_SCOPE(ShaderCompile);
    // The fail_on_compile_required variant only asks the driver for an already-cached pipeline.
    CITRA_TRACE_SCOPE(fail_on_compile_required ? "Vulkan::BuildPipeline (cache probe)"
                                               : "Vulkan::BuildPipeline");
    if (!fail_on_compile_required) {
        CITRA_TRACE_COUNT(PipelineBuilds);
    }
    [[maybe_unused]] const auto build_start = ShaderTiming::Clock::now();
    [[maybe_unused]] double shader_wait_ms = 0.0;
    if (!fail_on_compile_required && !optimize) {
        // (For a draw that comes to wait for this build: BuildNowOrWait)
        builder.store(BuilderId(), std::memory_order_relaxed);
    }

    const u32 stride_alignment = instance.GetMinVertexStrideAlignment();
    std::array<vk::VertexInputBindingDescription, MAX_VERTEX_BINDINGS> bindings;
    for (u32 i = 0; i < info.state.vertex_layout.binding_count; i++) {
        const auto& binding = info.state.vertex_layout.bindings[i];
        bindings[i] = vk::VertexInputBindingDescription{
            .binding = binding.binding,
            .stride = Common::AlignUp(binding.byte_count.Value(), stride_alignment),
            .inputRate = binding.fixed.Value() ? vk::VertexInputRate::eInstance
                                               : vk::VertexInputRate::eVertex,
        };
    }

    std::array<vk::VertexInputAttributeDescription, MAX_VERTEX_ATTRIBUTES> attributes;
    for (u32 i = 0; i < info.state.vertex_layout.attribute_count; i++) {
        const auto& attr = info.state.vertex_layout.attributes[i];
        const FormatTraits& traits = instance.GetTraits(attr.type, attr.size);
        attributes[i] = vk::VertexInputAttributeDescription{
            .location = attr.location,
            .binding = attr.binding,
            .format = traits.native,
            .offset = attr.offset,
        };

        // At the end there's always the fixed binding which takes up
        // at least 16 bytes so we should always be able to alias.
        if (traits.needs_emulation) {
            const FormatTraits& comp_four_traits = instance.GetTraits(attr.type, 4);
            attributes[i].format = comp_four_traits.native;
        }
    }

    const vk::PipelineVertexInputStateCreateInfo vertex_input_info = {
        .vertexBindingDescriptionCount = info.state.vertex_layout.binding_count,
        .pVertexBindingDescriptions = bindings.data(),
        .vertexAttributeDescriptionCount = info.state.vertex_layout.attribute_count,
        .pVertexAttributeDescriptions = attributes.data(),
    };

    const vk::PipelineInputAssemblyStateCreateInfo input_assembly = {
        .topology = PicaToVK::PrimitiveTopology(info.state.rasterization.topology),
        .primitiveRestartEnable = false,
    };

    const vk::PipelineRasterizationStateCreateInfo raster_state = {
        .depthClampEnable = false,
        .rasterizerDiscardEnable = false,
        .cullMode = PicaToVK::CullMode(info.state.rasterization.cull_mode,
                                       info.state.rasterization.flip_viewport),
        .frontFace = PicaToVK::FrontFace(info.state.rasterization.cull_mode),
        .depthBiasEnable = false,
        .lineWidth = 1.0f,
    };

    // A pipeline with the stand-in fragment shader shades coarsely where that is set: one
    // fragment for a square of pixels
    const u32 rate_log2 = StandInShadingRateOf(info.state.shader_ids[1]);

    const vk::PipelineMultisampleStateCreateInfo multisampling = {
        .rasterizationSamples = vk::SampleCountFlagBits(info.state.attachments.sample_count),
        // (Not together with a coarser rate: shading by the sample is the opposite of that, and
        // the driver turns the coarser rate off for a shader made for it)
        .sampleShadingEnable = rate_log2 == 0 && (Common::TraceMarkers::Experiments2() &
                                                  Common::TraceMarkers::NoSampleShading) == 0,
        .minSampleShading = 1.0f,
    };

    const auto& blending = info.state.blending;
    auto src_color_factor = PicaToVK::BlendFunc(blending.src_color_blend_factor);
    auto dst_color_factor = PicaToVK::BlendFunc(blending.dst_color_blend_factor);
    auto color_op = PicaToVK::BlendEquation(blending.color_blend_eq);
    auto src_alpha_factor = PicaToVK::BlendFunc(blending.src_alpha_blend_factor);
    auto dst_alpha_factor = PicaToVK::BlendFunc(blending.dst_alpha_blend_factor);
    auto alpha_op = PicaToVK::BlendEquation(blending.alpha_blend_eq);

    // Blending with min/max equations is emulated in the fragment shader so
    // configure blending to not modify the incoming fragment color.
    if (blending.rgb_blend_emulation) {
        src_color_factor = vk::BlendFactor::eOne;
        dst_color_factor = vk::BlendFactor::eZero;
        color_op = vk::BlendOp::eAdd;
    }
    if (blending.alpha_blend_emulation) {
        src_alpha_factor = vk::BlendFactor::eOne;
        dst_alpha_factor = vk::BlendFactor::eZero;
        alpha_op = vk::BlendOp::eAdd;
    }

    // The PICA blends whenever logic operations are off, and games draw opaque geometry with
    // "source times one plus destination times zero". Passed on as blending it makes the GPU
    // fetch the destination of every fragment for nothing, and a driver gives up on what it
    // does for opaque geometry: Turnip stops updating its coarse depth buffer for the rest of
    // the render pass at the first draw that blends and writes depth, which is the first draw
    // of every scene. Copying the source is no blending, so it is not asked for.
    const bool blend_copies_source =
        color_op == vk::BlendOp::eAdd && alpha_op == vk::BlendOp::eAdd &&
        src_color_factor == vk::BlendFactor::eOne && dst_color_factor == vk::BlendFactor::eZero &&
        src_alpha_factor == vk::BlendFactor::eOne && dst_alpha_factor == vk::BlendFactor::eZero;

    const vk::PipelineColorBlendAttachmentState colorblend_attachment = {
        .blendEnable = blending.blend_enable && !blend_copies_source,
        .srcColorBlendFactor = src_color_factor,
        .dstColorBlendFactor = dst_color_factor,
        .colorBlendOp = color_op,
        .srcAlphaBlendFactor = src_alpha_factor,
        .dstAlphaBlendFactor = dst_alpha_factor,
        .alphaBlendOp = alpha_op,
        .colorWriteMask =
            static_cast<vk::ColorComponentFlags>(info.GetFinalColorWriteMask(instance)),
    };

    const vk::PipelineColorBlendStateCreateInfo color_blending = {
        .logicOpEnable = !info.state.blending.blend_enable && !instance.NeedsLogicOpEmulation(),
        .logicOp = PicaToVK::LogicOp(info.state.blending.logic_op),
        .attachmentCount = 1,
        .pAttachments = &colorblend_attachment,
        .blendConstants = std::array{1.0f, 1.0f, 1.0f, 1.0f},
    };

    const vk::Viewport viewport = {
        .x = 0.0f,
        .y = 0.0f,
        .width = 1.0f,
        .height = 1.0f,
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };

    const vk::Rect2D scissor = {
        .offset = {0, 0},
        .extent = {1, 1},
    };

    const vk::PipelineViewportStateCreateInfo viewport_info = {
        .viewportCount = 1,
        .pViewports = &viewport,
        .scissorCount = 1,
        .pScissors = &scissor,
    };

    boost::container::static_vector<vk::DynamicState, 14> dynamic_states = {
        vk::DynamicState::eViewport,           vk::DynamicState::eScissor,
        vk::DynamicState::eStencilCompareMask, vk::DynamicState::eStencilWriteMask,
        vk::DynamicState::eStencilReference,   vk::DynamicState::eBlendConstants,
    };

    if (instance.IsExtendedDynamicStateSupported()) {
        constexpr std::array extended = {
            vk::DynamicState::eCullModeEXT,        vk::DynamicState::eDepthCompareOpEXT,
            vk::DynamicState::eDepthTestEnableEXT, vk::DynamicState::eDepthWriteEnableEXT,
            vk::DynamicState::eFrontFaceEXT,       vk::DynamicState::ePrimitiveTopologyEXT,
            vk::DynamicState::eStencilOpEXT,       vk::DynamicState::eStencilTestEnableEXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended.begin(), extended.end());
    }

    const vk::PipelineDynamicStateCreateInfo dynamic_info = {
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };

    const vk::StencilOpState stencil_op_state = {
        .failOp = PicaToVK::StencilOp(info.state.depth_stencil.stencil_fail_op),
        .passOp = PicaToVK::StencilOp(info.state.depth_stencil.stencil_pass_op),
        .depthFailOp = PicaToVK::StencilOp(info.state.depth_stencil.stencil_depth_fail_op),
        .compareOp = PicaToVK::CompareFunc(info.state.depth_stencil.stencil_compare_op),
    };

    const vk::PipelineDepthStencilStateCreateInfo depth_info = {
        .depthTestEnable = static_cast<u32>(info.state.depth_stencil.depth_test_enable.Value()),
        .depthWriteEnable = static_cast<u32>(info.state.depth_stencil.depth_write_enable.Value()),
        .depthCompareOp = PicaToVK::CompareFunc(info.state.depth_stencil.depth_compare_op),
        .depthBoundsTestEnable = false,
        .stencilTestEnable = static_cast<u32>(info.state.depth_stencil.stencil_test_enable.Value()),
        .front = stencil_op_state,
        .back = stencil_op_state,
    };

    u32 shader_count = 0;
    std::array<vk::PipelineShaderStageCreateInfo, MAX_SHADER_STAGES> shader_stages;
    for (std::size_t i = 0; i < stages.size(); i++) {
        Shader* shader = stages[i];
        if (!shader) {
            continue;
        }

        if (!shader->IsDone()) {
            CITRA_TRACE_SCOPE("Vulkan::WaitShader");
            const auto wait_start = ShaderTiming::Clock::now();
            // A shader that no worker has begun on is compiled here, not waited for behind
            // what the workers have before it; one a held-back worker is at has that worker
            // let go, where this build is one that a draw waits for
            if (!shader->CompileIfUnclaimed()) {
                LetBuilderGo(shader->builder.load(std::memory_order_relaxed));
                shader->WaitDone();
            }
            shader_wait_ms += ShaderTiming::MsSince(wait_start);
        }
        shader_stages[shader_count++] = vk::PipelineShaderStageCreateInfo{
            .stage = MakeShaderStage(i),
            .module = shader->Handle(),
            .pName = "main",
        };
    }

    vk::GraphicsPipelineCreateInfo pipeline_info = {
        .stageCount = shader_count,
        .pStages = shader_stages.data(),
        .pVertexInputState = &vertex_input_info,
        .pInputAssemblyState = &input_assembly,
        .pViewportState = &viewport_info,
        .pRasterizationState = &raster_state,
        .pMultisampleState = &multisampling,
        .pDepthStencilState = &depth_info,
        .pColorBlendState = &color_blending,
        .pDynamicState = &dynamic_info,
        .layout = pipeline_layout,
        .renderPass = renderpass_cache.GetRenderpass(
            info.state.attachments.color, info.state.attachments.depth, false,
            info.state.attachments.sample_count, info.state.attachments.color_input != 0),
    };

    if (fail_on_compile_required) {
        pipeline_info.flags |= vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequiredEXT;
    }

    // The coarser rate belongs to the vertex part and to the fragment part of a pipeline alike,
    // and has to be the same in both
    vk::PipelineFragmentShadingRateStateCreateInfoKHR rate_info = {
        .fragmentSize = vk::Extent2D{1u << rate_log2, 1u << rate_log2},
    };
    rate_info.combinerOps[0] = vk::FragmentShadingRateCombinerOpKHR::eKeep;
    rate_info.combinerOps[1] = vk::FragmentShadingRateCombinerOpKHR::eKeep;

    // What the driver itself says it spent, in all and on each stage
    vk::PipelineCreationFeedbackEXT whole_feedback{};
    std::array<vk::PipelineCreationFeedbackEXT, MAX_SHADER_STAGES> stage_feedbacks{};
    const vk::PipelineCreationFeedbackCreateInfoEXT feedback_info = {
        .pPipelineCreationFeedback = &whole_feedback,
        .pipelineStageCreationFeedbackCount = shader_count,
        .pPipelineStageCreationFeedbacks = stage_feedbacks.data(),
    };
    if (instance.IsPipelineCreationFeedbackSupported() && !fail_on_compile_required &&
        (!parts || optimize)) {
        pipeline_info.pNext = &feedback_info;
    }
    if (rate_log2 != 0) {
        rate_info.pNext = pipeline_info.pNext;
        pipeline_info.pNext = &rate_info;
    }

    [[maybe_unused]] const auto create_start = ShaderTiming::Clock::now();
    // Where the driver builds the stages of a pipeline one by one and keeps each, a pipeline
    // that is new to it is put together from such parts: of a vertex and a fragment shader
    // usually only the latter has to be compiled then, a few milliseconds against twenty
    // and more for both. Its stages are not fitted to each other (the vertex shader works
    // out everything any fragment shader might read), and it used to be built again in one
    // piece in the background for that, to be drawn with from then on. That is no longer
    // done: the driver compiled the vertex shader anew for every fragment shader it was
    // paired with, a tenth of a second each for a skinned model's (Dead or Alive:
    // Dimensions started with empty caches on an Adreno 650: 13 to 18 seconds of that in
    // its first 75, most of the driver's vertex shader compiles), and the GPU's time with
    // the pipelines in one piece was the same as with them from parts in four games (Dead or
    // Alive 7.2 to 9.6 ms a VBlank against 7.3 to 9.0, Monster Hunter 4 Ultimate 11.6 against
    // 11.6, Luigi's Mansion 2 13.6 against 13.6, Xenoblade Chronicles 4.4 against 4.4).
    const bool rebuilds_whole = (Common::TraceMarkers::Experiments2() &
                                 Common::TraceMarkers::RebuildPipelinesInOnePiece) != 0;
    bool from_parts = false;
    bool found_whole = false;
    if (parts && !optimize && rebuilds_whole &&
        instance.IsPipelineCreationCacheControlSupported()) {
        vk::GraphicsPipelineCreateInfo whole_info = pipeline_info;
        whole_info.flags |= vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequiredEXT;
        auto whole = instance.GetDevice().createGraphicsPipelineUnique(pipeline_cache, whole_info);
        if (whole.result == vk::Result::eSuccess) {
            pipeline = std::move(whole.value);
            found_whole = true;
        }
    }
    if (found_whole) {
        // Nothing left to do
    } else if (parts && !optimize) {
        from_parts = true;
        // The four parts, each with the state that is its own and nothing else. What the
        // parts are told apart by: the shader modules themselves (several shader ids can
        // stand for one module), and of the rest only what is not set while drawing.
        const bool dynamic = instance.IsExtendedDynamicStateSupported();
        const u64 attachments_hash = Common::ComputeStructHash64(info.state.attachments);
        const u64 raster_hash = dynamic ? 0 : Common::ComputeStructHash64(info.state.rasterization);
        const u64 depth_hash = dynamic ? 0 : Common::ComputeStructHash64(info.state.depth_stencil);
        const auto module_id = [](const Shader* shader) {
            return static_cast<u64>(reinterpret_cast<std::uintptr_t>(shader));
        };
        using Subset = vk::GraphicsPipelineLibraryFlagBitsEXT;
        using States = boost::container::static_vector<vk::DynamicState, 8>;

        // Returns the part, built here unless it is there already; nothing if it would have
        // to be compiled, or is being compiled by another thread, and that is not wanted
        const auto get_part = [&](u64 key, Subset subset, vk::GraphicsPipelineCreateInfo part_info,
                                  const States& states, double& spent_ms) -> vk::Pipeline {
            PipelinePart& part = parts->Get(key);
            if (part.is_built.load(std::memory_order_acquire)) {
                return *part.pipeline;
            }
            const auto part_start = ShaderTiming::Clock::now();
            std::unique_lock lock{part.build_mutex, std::defer_lock};
            if (!fail_on_compile_required) {
                if (!lock.try_lock()) {
                    // Another thread builds the part: held back, perhaps
                    LetBuilderGo(part.builder.load(std::memory_order_relaxed));
                    lock.lock();
                }
            } else if (!lock.try_lock()) {
                return nullptr;
            }
            if (!part.is_built.load(std::memory_order_acquire)) {
                // (For a build that comes to wait for the part)
                part.builder.store(BuilderId(), std::memory_order_relaxed);
                const vk::PipelineDynamicStateCreateInfo part_dynamic = {
                    .dynamicStateCount = static_cast<u32>(states.size()),
                    .pDynamicStates = states.data(),
                };
                // (The two parts with shaders carry the shading rate)
                const bool with_rate =
                    rate_log2 != 0 && (subset == Subset::ePreRasterizationShaders ||
                                       subset == Subset::eFragmentShader);
                vk::PipelineFragmentShadingRateStateCreateInfoKHR part_rate = rate_info;
                part_rate.pNext = nullptr;
                const vk::GraphicsPipelineLibraryCreateInfoEXT library_info = {
                    .pNext = with_rate ? &part_rate : nullptr,
                    .flags = subset,
                };
                part_info.pNext = &library_info;
                part_info.pDynamicState = &part_dynamic;
                part_info.flags = vk::PipelineCreateFlagBits::eLibraryKHR;
                if (fail_on_compile_required) {
                    part_info.flags |=
                        vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequiredEXT;
                }
                // The stand-in's fragment stage and the pass-through vertex shaders (narrow/wide,
                // TRIVIAL_VERTEX_SHADER=0 / WIDE_TRIVIAL_VERTEX_SHADER=1 without a geometry shader)
                // are identical across every title: keeping both in the shared stand-in driver
                // cache lets WarmStandIn and StandInOnCpu hit the driver cache synchronously on
                // frame 0 of a cold title.
                vk::PipelineCache part_cache = pipeline_cache;
                const bool is_shared_trivial_vs =
                    subset == Subset::ePreRasterizationShaders && info.state.shader_ids[0] <= 1 &&
                    info.state.shader_ids[2] == 0;
                if ((subset == Subset::eFragmentShader &&
                     IsStandInShader(info.state.shader_ids[1])) ||
                    is_shared_trivial_vs) {
                    if (const VkPipelineCache own =
                            stand_in_driver_cache.load(std::memory_order_acquire)) {
                        part_cache = vk::PipelineCache{own};
                    }
                }
                auto part_result =
                    instance.GetDevice().createGraphicsPipelineUnique(part_cache, part_info);
                if (part_result.result == vk::Result::eErrorPipelineCompileRequiredEXT) {
                    return nullptr;
                }
                ASSERT_MSG(part_result.result == vk::Result::eSuccess,
                           "Pipeline part creation failed!");
                part.pipeline = std::move(part_result.value);
                part.is_built.store(true, std::memory_order_release);
            }
            spent_ms += ShaderTiming::MsSince(part_start);
            return *part.pipeline;
        };

        double layout_ms = 0.0;
        double vertex_ms = 0.0;
        double fragment_ms = 0.0;
        std::array<vk::Pipeline, 4> libraries;

        States layout_states;
        States vertex_states = {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
        States fragment_states = {vk::DynamicState::eStencilCompareMask,
                                  vk::DynamicState::eStencilWriteMask,
                                  vk::DynamicState::eStencilReference};
        const States blend_states = {vk::DynamicState::eBlendConstants};
        if (dynamic) {
            layout_states.push_back(vk::DynamicState::ePrimitiveTopologyEXT);
            vertex_states.push_back(vk::DynamicState::eCullModeEXT);
            vertex_states.push_back(vk::DynamicState::eFrontFaceEXT);
            fragment_states.push_back(vk::DynamicState::eDepthCompareOpEXT);
            fragment_states.push_back(vk::DynamicState::eDepthTestEnableEXT);
            fragment_states.push_back(vk::DynamicState::eDepthWriteEnableEXT);
            fragment_states.push_back(vk::DynamicState::eStencilOpEXT);
            fragment_states.push_back(vk::DynamicState::eStencilTestEnableEXT);
        }

        // The stages of the two parts that have shaders
        std::array<vk::PipelineShaderStageCreateInfo, 2> vertex_part_stages;
        u32 vertex_part_stage_count = 0;
        const vk::PipelineShaderStageCreateInfo* fragment_part_stage = nullptr;
        for (u32 i = 0; i < shader_count; i++) {
            if (shader_stages[i].stage == vk::ShaderStageFlagBits::eFragment) {
                fragment_part_stage = &shader_stages[i];
            } else {
                vertex_part_stages[vertex_part_stage_count++] = shader_stages[i];
            }
        }

        libraries[0] =
            get_part(Common::HashCombine(u64{1}, raster_hash,
                                         Common::ComputeStructHash64(info.state.vertex_layout)),
                     Subset::eVertexInputInterface,
                     vk::GraphicsPipelineCreateInfo{
                         .pVertexInputState = &vertex_input_info,
                         .pInputAssemblyState = &input_assembly,
                     },
                     layout_states, layout_ms);
        // (A part with a shading rate is another part than the one without)
        const u64 rate_key =
            rate_log2 != 0 ? Common::HashCombine(u64{0x52415445}, u64{rate_log2}) : u64{0};
        libraries[1] = get_part(Common::HashCombine(u64{2}, raster_hash, attachments_hash,
                                                    module_id(stages[0]), module_id(stages[2])) ^
                                    rate_key,
                                Subset::ePreRasterizationShaders,
                                vk::GraphicsPipelineCreateInfo{
                                    .stageCount = vertex_part_stage_count,
                                    .pStages = vertex_part_stages.data(),
                                    .pViewportState = &viewport_info,
                                    .pRasterizationState = &raster_state,
                                    .layout = pipeline_layout,
                                    .renderPass = pipeline_info.renderPass,
                                },
                                vertex_states, vertex_ms);
        libraries[2] = get_part(
            Common::HashCombine(u64{3}, depth_hash, attachments_hash, module_id(stages[1])) ^
                rate_key,
            Subset::eFragmentShader,
            vk::GraphicsPipelineCreateInfo{
                .stageCount = fragment_part_stage ? 1u : 0u,
                .pStages = fragment_part_stage,
                .pMultisampleState = &multisampling,
                .pDepthStencilState = &depth_info,
                .layout = pipeline_layout,
                .renderPass = pipeline_info.renderPass,
            },
            fragment_states, fragment_ms);
        libraries[3] =
            // (With its own for a coarser rate: the part says how samples are shaded as well)
            get_part(Common::HashCombine(
                         u64{4}, attachments_hash, Common::ComputeStructHash64(info.state.blending),
                         u64{colorblend_attachment.blendEnable},
                         u64{static_cast<u32>(colorblend_attachment.colorWriteMask)}) ^
                         rate_key,
                     Subset::eFragmentOutputInterface,
                     vk::GraphicsPipelineCreateInfo{
                         .pMultisampleState = &multisampling,
                         .pColorBlendState = &color_blending,
                         .renderPass = pipeline_info.renderPass,
                     },
                     blend_states, layout_ms);
        if (std::ranges::any_of(libraries, [](vk::Pipeline part) { return !part; })) {
            return false;
        }

        // Putting them together compiles nothing
        const vk::PipelineLibraryCreateInfoKHR library_list = {
            .libraryCount = static_cast<u32>(libraries.size()),
            .pLibraries = libraries.data(),
        };
        vk::GraphicsPipelineCreateInfo linked_info = {
            .pNext = &library_list,
            .layout = pipeline_layout,
            .renderPass = pipeline_info.renderPass,
        };
        if (fail_on_compile_required) {
            linked_info.flags |= vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequiredEXT;
        }
        auto result =
            instance.GetDevice().createGraphicsPipelineUnique(pipeline_cache, linked_info);
        if (result.result == vk::Result::eErrorPipelineCompileRequiredEXT) {
            return false;
        }
        ASSERT_MSG(result.result == vk::Result::eSuccess, "Putting a pipeline together failed!");
        pipeline = std::move(result.value);
        // In the places the log has for what the driver says of a pipeline built in one piece
        whole_feedback.duration = static_cast<u64>(ShaderTiming::MsSince(create_start) * 1e6);
        stage_feedbacks[0].duration = static_cast<u64>(vertex_ms * 1e6);
        stage_feedbacks[1].duration = static_cast<u64>(fragment_ms * 1e6);
    } else {
        auto result =
            instance.GetDevice().createGraphicsPipelineUnique(pipeline_cache, pipeline_info);
        if (result.result == vk::Result::eSuccess) {
            (optimize ? optimized : pipeline) = std::move(result.value);
        } else if (result.result == vk::Result::eErrorPipelineCompileRequiredEXT) {
            return false;
        } else {
            UNREACHABLE_MSG("Graphics pipeline creation failed!");
        }
    }
    current.store(optimize ? *optimized : *pipeline, std::memory_order_release);

    if (optimize) {
        LOG_SHADER_TIMING("Pipeline built in one piece after its parts: {:.1f} ms on core {}",
                          ShaderTiming::MsSince(create_start), ShaderTiming::CurrentCore());
        parts->last_optimized_ms.store(std::chrono::duration_cast<std::chrono::milliseconds>(
                                           ShaderTiming::Clock::now().time_since_epoch())
                                           .count(),
                                       std::memory_order_relaxed);
        parts->optimized_unsaved.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    if (!fail_on_compile_required) {
        // Pipelines of the disk cache are built before any draw asks for them
        [[maybe_unused]] const bool asked = first_asked != ShaderTiming::Clock::time_point{};
        LOG_SHADER_TIMING(
            "Pipeline built: driver {:.1f} ms, shaders awaited {:.1f} ms, {} on core {}, queued "
            "{:.1f} ms before, first draw {:.1f} ms before, {} draws left out, stages {}, driver "
            "says {:.1f} ms: {:.1f} {:.1f} {:.1f}{}",
            ShaderTiming::MsSince(create_start), shader_wait_ms,
            for_waiting_draw ? "by the waiting draw" : "by a worker", ShaderTiming::CurrentCore(),
            ShaderTiming::MsBetween(queued, build_start),
            asked ? ShaderTiming::MsBetween(first_asked, build_start) : -1.0,
            draws_left_out.load(std::memory_order_relaxed), shader_count,
            whole_feedback.duration / 1e6, stage_feedbacks[0].duration / 1e6,
            stage_feedbacks[1].duration / 1e6, stage_feedbacks[2].duration / 1e6,
            from_parts    ? " (from parts)"
            : found_whole ? " (found whole)"
                          : "");
    }

    MarkDone();
    // (Not one with the stand-in fragment shader: it is drawn with for a few frames, and the
    // driver would take as long over that shader again for every vertex shader it meets)
    if (from_parts && rebuilds_whole && parts->optimizer &&
        !IsStandInShader(info.state.shader_ids[1])) {
        parts->optimizer->QueueWork([this] {
            // The optimizer gives way to everything else at all times (PipelineCache)
            PlaceBuildWorker(true, 10);
            Build(false, false, true);
        });
    }
    return true;
}

} // namespace Vulkan
