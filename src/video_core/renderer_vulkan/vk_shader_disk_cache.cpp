// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include "common/common_paths.h"
#include "common/file_util.h"
#include "common/hash.h"
#include "common/hitch_tracker.h"
#include "common/scm_rev.h"
#include "common/settings.h"
#include "common/static_lru_cache.h"
#include "common/trace_markers.h"
#include "common/zstd_compression.h"
#include "video_core/frame_state_dump.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_shader_disk_cache.h"
#include "video_core/renderer_vulkan/vk_shader_timing.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/shader/generator/glsl_fs_shader_gen.h"
#include "video_core/shader/generator/glsl_shader_gen.h"
#include "video_core/shader/generator/shader_gen.h"
#include "video_core/shader/generator/spv_fs_shader_gen.h"
#include "video_core/shader/generator/spv_vs_shader_gen.h"

#define MALFORMED_DISK_CACHE                                                                       \
    do {                                                                                           \
        LOG_ERROR(Render_Vulkan, "Malformed disk shader cache");                                   \
        cleanup_on_error();                                                                        \
        return false;                                                                              \
    } while (0)

// Enable to debug when new cache objects are created.
// #define ENABLE_LOG_NEW_OBJECT

#ifdef ENABLE_LOG_NEW_OBJECT
#define LOG_NEW_OBJECT LOG_DEBUG
#else
#define LOG_NEW_OBJECT(...) ((void)0)
#endif

namespace Vulkan {

using namespace Pica::Shader::Generator;
using namespace Pica::Shader;

static VideoCore::DiskResourceLoadCallback MakeThrottledCallback(
    VideoCore::DiskResourceLoadCallback original) {

    if (!original)
        return nullptr;

    auto last_call = std::chrono::steady_clock::now() - std::chrono::milliseconds(10);

    return [original, last_call](VideoCore::LoadCallbackStage stage, std::size_t current,
                                 std::size_t total, const std::string& name) mutable {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_call >= std::chrono::milliseconds(10)) {
            last_call = now;
            original(stage, current, total, name);
        }
    };
}

void ShaderDiskCache::Init(const std::atomic_bool& stop_loading,
                           const VideoCore::DiskResourceLoadCallback& callback) {

    if (!Settings::values.use_disk_shader_cache)
        return;

    auto new_callback = MakeThrottledCallback(callback);

    if (!stop_loading && !InitVSCache(stop_loading, new_callback)) {
        RecreateCache(vs_cache, CacheFileType::VS_CACHE);
    }
    if (!stop_loading && !InitFSCache(stop_loading, new_callback)) {
        RecreateCache(fs_cache, CacheFileType::FS_CACHE);
    }
    if (!stop_loading && !InitGSCache(stop_loading, new_callback)) {
        RecreateCache(gs_cache, CacheFileType::GS_CACHE);
    }
    if (!stop_loading && !InitPLCache(stop_loading, new_callback)) {
        RecreateCache(pl_cache, CacheFileType::PL_CACHE);
    }
}

std::optional<std::pair<u64, Shader* const>> ShaderDiskCache::UseProgrammableVertexShader(
    const Pica::RegsInternal& regs, Pica::ShaderSetup& setup, const VertexLayout& layout,
    bool wide_top_screen, bool in_background, bool& pending) {
    pending = false;

    PicaVSConfig config{regs, setup};
    config.state.wide_top_screen = wide_top_screen;

    // Transfer vertex attributes to the VS config
    config.state.used_input_vertex_attributes = layout.attribute_count;
    for (u32 i = 0; i < layout.attribute_count; i++) {
        auto& dst = config.state.input_vertex_attributes[i];
        const auto& src = layout.attributes[i];

        dst.location = src.location;
        dst.type = static_cast<u8>(src.type.Value());
        dst.size = src.size;
    }

    auto config_hash = config.Hash();

    // Experimental variants get their own in-memory entries and never reach the disk cache.
    const u32 variant = Common::TraceMarkers::Experiments() & Common::TraceMarkers::DumpShaders;
    if (variant != 0) {
        config_hash = Common::HashCombine(config_hash, u64{variant});
    }

    if (in_background && !parent.profile.vk_use_spirv_generator &&
        (Common::TraceMarkers::Experiments5() & Common::TraceMarkers::VertexSourcesWhileDrawing) ==
            0) {
        if (const auto known = programmable_vertex_map.find(config_hash);
            known != programmable_vertex_map.end()) {
            Shader* const shader{known->second};
            if (!shader) {
                LOG_ERROR(Render_Vulkan, "Failed to retrieve programmable vertex shader");
                return {};
            }
            return std::make_pair(config_hash, shader);
        }
        if (failed_vertex_configs.contains(config_hash)) {
            return {};
        }
        const auto [iter_generation, started] = vertex_generations.try_emplace(config_hash);
        if (!started) {
            // The worker's result, taken when it is there
            const std::shared_ptr<VertexGeneration> generation = iter_generation->second;
            switch (generation->state.load(std::memory_order_acquire)) {
            case VertexGeneration::Running:
                pending = true;
                return {};
            case VertexGeneration::Failed:
                vertex_generations.erase(iter_generation);
                failed_vertex_configs.insert(config_hash);
                return {};
            default:
                break;
            }
            Shader* const shader{generation->shader};
            vertex_generations.erase(iter_generation);
            programmable_vertex_map.insert_or_assign(config_hash, shader);
            return std::make_pair(config_hash, shader);
        }

        LOG_NEW_OBJECT(Render_Vulkan, "New VS config {:016X}", config_hash);
        // The source is made from the program's code and operand descriptors and from the
        // configuration, nothing else of the setup: the worker gets a copy of those, as the game
        // goes on writing the setup
        auto generation = std::make_shared<VertexGeneration>();
        iter_generation->second = generation;
        auto program_copy = std::make_shared<Pica::ShaderSetup>();
        program_copy->UpdateProgramCode(setup.GetProgramCode(), setup.GetBiggestProgramSize());
        program_copy->UpdateSwizzleData(setup.GetSwizzleData(), setup.GetBiggestSwizzleSize());
        const ExtraVSConfig extra_config = parent.CalcExtraConfig(config);
        const bool use_spirv = parent.profile.vk_use_spirv_generator;
        const vk::Device device = parent.instance.GetDevice();
        parent.shader_workers.QueueWork([this, generation = std::move(generation),
                                         program_copy = std::move(program_copy), config,
                                         extra_config, config_hash, variant, use_spirv, device,
                                         queued = ShaderTiming::Clock::now()] {
            PlaceBuildWorker(true);
            CITRA_HITCH_SCOPE(ShaderCompile);
            Common::HashableString program;
            std::vector<u32> direct_spirv;
            u64 spirv_id{};
            [[maybe_unused]] const auto generate_start = ShaderTiming::Clock::now();
            if (use_spirv) {
                CITRA_TRACE_SCOPE("Vulkan::GenerateVS");
                direct_spirv = SPIRV::GenerateVertexShader(*program_copy, config, extra_config);
                if (direct_spirv.empty()) {
                    LOG_ERROR(Render_Vulkan, "Failed to retrieve programmable vertex shader");
                    generation->state.store(VertexGeneration::Failed, std::memory_order_release);
                    return;
                }
                spirv_id = Common::ComputeHash64(direct_spirv.data(),
                                                 direct_spirv.size() * sizeof(u32));
                LOG_SHADER_TIMING("VS generated as SPIR-V: {:.2f} ms by a worker on core {}, {} "
                                  "words, queued {:.1f} ms before",
                                  ShaderTiming::MsSince(generate_start),
                                  ShaderTiming::CurrentCore(), direct_spirv.size(),
                                  ShaderTiming::MsBetween(queued, generate_start));
            } else {
                CITRA_TRACE_SCOPE("Vulkan::GenerateVS");
                program = Common::HashableString(
                    GLSL::GenerateVertexShader(*program_copy, config, extra_config));
                LOG_SHADER_TIMING("VS generated: {:.2f} ms by a worker on core {}, {} characters, "
                                  "queued {:.1f} ms before",
                                  ShaderTiming::MsSince(generate_start),
                                  ShaderTiming::CurrentCore(), std::string_view{program}.size(),
                                  ShaderTiming::MsBetween(queued, generate_start));
                if (program.empty()) {
                    LOG_ERROR(Render_Vulkan, "Failed to retrieve programmable vertex shader");
                    generation->state.store(VertexGeneration::Failed, std::memory_order_release);
                    return;
                }
                spirv_id = program.Hash();
            }
            if (variant != 0) {
                spirv_id = Common::HashCombine(spirv_id, u64{variant});
            }
            Shader* shader{};
            bool new_program{};
            {
                // Another configuration may have given the same source, on another worker
                std::scoped_lock lock{vertex_program_mutex};
                const auto [iter_prog, inserted] =
                    programmable_vertex_cache.try_emplace(spirv_id, parent.instance);
                shader = &iter_prog->second;
                new_program = inserted;
                if (variant == 0) {
                    AppendVSConfigProgram(vs_cache, config, *program_copy, config_hash, spirv_id);
                }
            }
            // From here the drawing thread may take the shader, and this lets go of the record
            generation->shader = shader;
            generation->state.store(VertexGeneration::Done, std::memory_order_release);
            if (!new_program) {
                return;
            }

            LOG_NEW_OBJECT(Render_Vulkan, "New VS SPIRV {:016X}", spirv_id);
            // (For a build that comes to wait for the shader: LetBuilderGo)
            shader->builder.store(BuilderId(), std::memory_order_relaxed);
            CITRA_TRACE_SCOPE("Vulkan::CompileVS");
            CITRA_TRACE_COUNT(ShaderCompiles);
            [[maybe_unused]] const auto compile_start = ShaderTiming::Clock::now();
            auto spirv = use_spirv ? std::move(direct_spirv)
                                   : CompileGLSL(program, vk::ShaderStageFlagBits::eVertex);
            [[maybe_unused]] const auto module_start = ShaderTiming::Clock::now();
#ifdef CITRA_ENABLE_TRACE_MARKERS
            if (variant & Common::TraceMarkers::DumpShaders) {
                if (!program.empty()) {
                    const std::string_view source{program};
                    VideoCore::FrameStateDump::SaveFile(fmt::format("vs-{:016X}.glsl", spirv_id),
                                                        source.data(), source.size());
                }
                VideoCore::FrameStateDump::SaveFile(fmt::format("vs-{:016X}.spv", spirv_id),
                                                    spirv.data(), spirv.size() * sizeof(u32));
            }
#endif
            if (variant == 0) {
                AppendVSSPIRV(vs_cache, spirv, spirv_id);
            }
            shader->module = CompileSPV(spirv, device);
            LOG_SHADER_TIMING("VS compiled: {} {:.2f} ms, module {:.2f} ms, {} words, on core {}, "
                              "queued {:.1f} ms before",
                              use_spirv ? "SPIR-V" : "glslang",
                              use_spirv ? ShaderTiming::MsBetween(generate_start, module_start)
                                        : ShaderTiming::MsBetween(compile_start, module_start),
                              ShaderTiming::MsSince(module_start), spirv.size(),
                              ShaderTiming::CurrentCore(),
                              ShaderTiming::MsBetween(queued, compile_start));
            shader->MarkDone();
        });
        pending = true;
        return {};
    }

    const auto [iter_config, new_config] = programmable_vertex_map.try_emplace(config_hash);
    if (new_config) {
        CITRA_TRACE_SCOPE("Vulkan::GenerateVS");
        CITRA_HITCH_SCOPE(ShaderCompile);

        LOG_NEW_OBJECT(Render_Vulkan, "New VS config {:016X}", config_hash);

        ExtraVSConfig extra_config = parent.CalcExtraConfig(config);
        const bool use_spirv = parent.profile.vk_use_spirv_generator;

        [[maybe_unused]] const auto generate_start = ShaderTiming::Clock::now();
        Common::HashableString program;
        std::vector<u32> direct_spirv;
        u64 spirv_id{};
        if (use_spirv) {
            direct_spirv = SPIRV::GenerateVertexShader(setup, config, extra_config);
            LOG_SHADER_TIMING("VS generated as SPIR-V: {:.2f} ms on the emulation thread, {} words",
                              ShaderTiming::MsSince(generate_start), direct_spirv.size());
            if (direct_spirv.empty()) {
                LOG_ERROR(Render_Vulkan, "Failed to retrieve programmable vertex shader");
                programmable_vertex_map.erase(config_hash);
                return {};
            }
            spirv_id =
                Common::ComputeHash64(direct_spirv.data(), direct_spirv.size() * sizeof(u32));
        } else {
            program =
                Common::HashableString(GLSL::GenerateVertexShader(setup, config, extra_config));
            LOG_SHADER_TIMING("VS generated: {:.2f} ms on the emulation thread, {} characters",
                              ShaderTiming::MsSince(generate_start),
                              std::string_view{program}.size());
            if (program.empty()) {
                LOG_ERROR(Render_Vulkan, "Failed to retrieve programmable vertex shader");
                programmable_vertex_map.erase(config_hash);
                return {};
            }
            spirv_id = program.Hash();
        }
        if (variant != 0) {
            spirv_id = Common::HashCombine(spirv_id, u64{variant});
        }

        // (Workers that write sources may be at these too, if the way of doing it was changed
        // while a game runs)
        std::unique_lock program_lock{vertex_program_mutex};
        auto [iter_prog, new_program] =
            programmable_vertex_cache.try_emplace(spirv_id, parent.instance);
        auto& shader = iter_prog->second;

        if (new_program) {
            LOG_NEW_OBJECT(Render_Vulkan, "New VS SPIRV {:016X}", spirv_id);

            const vk::Device device = parent.instance.GetDevice();
            if (use_spirv) {
                // Direct SPIR-V VS generation (~0.15 ms) + vkCreateShaderModule (~0.05 ms) runs
                // inline so the draw starts building its driver pipeline immediately instead of
                // losing a frame to vs_pending; disk cache & shader dumps stay on the worker.
                [[maybe_unused]] const auto module_start = ShaderTiming::Clock::now();
                shader.module = CompileSPV(direct_spirv, device);
                LOG_SHADER_TIMING("VS compiled: SPIR-V {:.2f} ms, module {:.2f} ms, {} words, "
                                  "inline on the emulation thread",
                                  ShaderTiming::MsBetween(generate_start, module_start),
                                  ShaderTiming::MsSince(module_start), direct_spirv.size());
                shader.MarkDone();
                if (variant == 0 || (variant & Common::TraceMarkers::DumpShaders) != 0) {
                    parent.shader_workers.QueueWork([this, spirv_id, variant,
                                                     spirv = std::move(direct_spirv)]() mutable {
                        PlaceBuildWorker(true);
#ifdef CITRA_ENABLE_TRACE_MARKERS
                        if (variant & Common::TraceMarkers::DumpShaders) {
                            VideoCore::FrameStateDump::SaveFile(
                                fmt::format("vs-{:016X}.spv", spirv_id), spirv.data(),
                                spirv.size() * sizeof(u32));
                        }
#endif
                        if (variant == 0) {
                            AppendVSSPIRV(vs_cache, spirv, spirv_id);
                        }
                    });
                }
            } else {
                shader.program = std::move(program);
                parent.shader_workers.QueueWork([device, &shader, this, spirv_id, variant,
                                                 queued = ShaderTiming::Clock::now()] {
                    PlaceBuildWorker(true);
                    shader.builder.store(BuilderId(), std::memory_order_relaxed);
                    CITRA_TRACE_SCOPE("Vulkan::CompileVS");
                    CITRA_HITCH_SCOPE(ShaderCompile);
                    CITRA_TRACE_COUNT(ShaderCompiles);
                    [[maybe_unused]] const auto compile_start = ShaderTiming::Clock::now();
                    auto spirv = CompileGLSL(shader.program, vk::ShaderStageFlagBits::eVertex);
                    [[maybe_unused]] const auto module_start = ShaderTiming::Clock::now();
#ifdef CITRA_ENABLE_TRACE_MARKERS
                    if (variant & Common::TraceMarkers::DumpShaders) {
                        const std::string_view source{shader.program};
                        VideoCore::FrameStateDump::SaveFile(
                            fmt::format("vs-{:016X}.glsl", spirv_id), source.data(), source.size());
                        VideoCore::FrameStateDump::SaveFile(fmt::format("vs-{:016X}.spv", spirv_id),
                                                            spirv.data(),
                                                            spirv.size() * sizeof(u32));
                    }
#endif
                    if (variant == 0) {
                        AppendVSSPIRV(vs_cache, spirv, spirv_id);
                    }
                    shader.program.clear();
                    shader.module = CompileSPV(spirv, device);
                    LOG_SHADER_TIMING("VS compiled: glslang {:.2f} ms, module {:.2f} ms, {} words, "
                                      "on core {}, queued {:.1f} ms before",
                                      ShaderTiming::MsBetween(compile_start, module_start),
                                      ShaderTiming::MsSince(module_start), spirv.size(),
                                      ShaderTiming::CurrentCore(),
                                      ShaderTiming::MsBetween(queued, compile_start));
                    shader.MarkDone();
                });
            }
        }

        if (variant == 0) {
            AppendVSConfigProgram(vs_cache, config, setup, config_hash, spirv_id);
        }

        iter_config->second = &shader;
    }

    Shader* const shader{iter_config->second};
    if (!shader) {
        LOG_ERROR(Render_Vulkan, "Failed to retrieve programmable vertex shader");
        return {};
    }

    return std::make_pair(config_hash, shader);
}

#ifdef CITRA_ENABLE_TRACE_MARKERS
namespace {

/// Marks every floating point result of a SPIR-V module as needing only relaxed precision, a
/// measurement aid: it shows what a GPU makes of shaders that ask for less than full precision
/// throughout, coordinates and depth included.
std::vector<u32> RelaxPrecision(const std::vector<u32>& spirv) {
    constexpr std::size_t HEADER_WORDS = 5;
    constexpr u32 OP_EXT_INST = 12;
    constexpr u32 OP_TYPE_VOID = 19;
    constexpr u32 OP_TYPE_FLOAT = 22;
    constexpr u32 OP_TYPE_VECTOR = 23;
    constexpr u32 OP_FUNCTION_CALL = 57;
    constexpr u32 OP_LOAD = 61;
    constexpr u32 OP_DECORATE = 71;
    constexpr u32 DECORATION_RELAXED_PRECISION = 0;
    // Instructions whose first two operands are the type of their result and its id
    const auto has_typed_result = [](u32 opcode) {
        return opcode == OP_EXT_INST || opcode == OP_FUNCTION_CALL || opcode == OP_LOAD ||
               (opcode >= 79 && opcode <= 83) ||   // vector shuffles and composites
               (opcode >= 87 && opcode <= 95) ||   // image samples and fetches
               opcode == 111 || opcode == 112 ||   // conversions to float
               (opcode >= 127 && opcode <= 148) || // arithmetic
               opcode == 169 ||                    // select
               opcode == 207 || opcode == 208 ||   // derivatives
               opcode == 245;                      // phi
    };

    std::vector<u32> float_types;
    std::vector<u32> results;
    std::size_t first_type = 0;
    for (std::size_t at = HEADER_WORDS; at < spirv.size();) {
        const u32 opcode = spirv[at] & 0xFFFF;
        const u32 words = spirv[at] >> 16;
        if (words == 0 || at + words > spirv.size()) {
            return spirv;
        }
        if (first_type == 0 && opcode >= OP_TYPE_VOID && opcode < OP_FUNCTION_CALL - 3) {
            first_type = at;
        }
        const auto is_float = [&float_types](u32 type) {
            return std::ranges::find(float_types, type) != float_types.end();
        };
        if (opcode == OP_TYPE_FLOAT) {
            float_types.push_back(spirv[at + 1]);
        } else if (opcode == OP_TYPE_VECTOR && is_float(spirv[at + 2])) {
            float_types.push_back(spirv[at + 1]);
        } else if (words >= 3 && has_typed_result(opcode) && is_float(spirv[at + 1])) {
            results.push_back(spirv[at + 2]);
        }
        at += words;
    }
    if (first_type == 0) {
        return spirv;
    }

    std::vector<u32> relaxed;
    relaxed.reserve(spirv.size() + results.size() * 3);
    relaxed.insert(relaxed.end(), spirv.begin(), spirv.begin() + first_type);
    for (const u32 result : results) {
        relaxed.push_back((3u << 16) | OP_DECORATE);
        relaxed.push_back(result);
        relaxed.push_back(DECORATION_RELAXED_PRECISION);
    }
    relaxed.insert(relaxed.end(), spirv.begin() + first_type, spirv.end());
    return relaxed;
}

} // Anonymous namespace
#endif

std::optional<std::pair<u64, Shader* const>> ShaderDiskCache::UseFragmentShader(
    const Pica::RegsInternal& regs, const Pica::Shader::UserConfig& user, bool depth_from_viewport,
    bool host_scissor, bool color_unused, u32 rows_from_top, u32 flat_zero, u32 flat_one,
    u32 own_pixel) {

    FSConfig fs_config{regs};
    // Lighting tables that hold 0 or 1 throughout are known only from the tables themselves
    fs_config.lighting.FoldFlatTables(flat_zero, flat_one);
    fs_config.framebuffer.depth_from_viewport.Assign(depth_from_viewport);
    // Which units' textures have their rows from the top is known only from the surfaces bound
    fs_config.texture.rows_from_top.Assign(rows_from_top);
    fs_config.texture.nearest_for_ui.Assign((rows_from_top >> 3) & 7);
    fs_config.texture.nearest_for_ui_depth_tested.Assign((rows_from_top >> 6) & 1);
    // Which units read the colour target at the fragment's own pixel is known only from the draw
    fs_config.texture.own_pixel.Assign(own_pixel);
    // A scissor that keeps what is inside a rectangle is the host's own scissor test, which
    // the rasterizer sets for the draw. A shader that tests it has to be able to drop
    // fragments, and with such a shader the GPU tests depth only after shading: every hidden
    // fragment is shaded in full first. Games leave this scissor on for whole scenes.
    if (host_scissor &&
        fs_config.framebuffer.scissor_test_mode == Pica::RasterizerRegs::ScissorMode::Include) {
        fs_config.framebuffer.scissor_test_mode.Assign(Pica::RasterizerRegs::ScissorMode::Disabled);
    }
    if (color_unused) {
        fs_config.KeepDepthOnly();
    }
    auto fs_config_hash = fs_config.Hash();

    // Experimental variants get their own in-memory entries and never reach the disk cache.
    const u32 variant =
        Common::TraceMarkers::Experiments() &
        (Common::TraceMarkers::DumpShaders | Common::TraceMarkers::RelaxedShaderPrecision |
         Common::TraceMarkers::SkipLightingMath);
    const bool full_combiners =
        (Common::TraceMarkers::Experiments4() & Common::TraceMarkers::FullPrecisionCombiners) != 0;
    const auto named = [full_combiners](u64 hash, u32 with) {
        if (with != 0) {
            hash = Common::HashCombine(hash, u64{with});
        }
        if (full_combiners) {
            hash = Common::HashCombine(hash, u64{1} << 41);
        }
        return hash;
    };
    // Frame dumps name the fragment shader of a draw as a dump of the shaders names its file
    CITRA_FRAME_DUMP("  vk fs {:016X}",
                     named(fs_config_hash, variant | Common::TraceMarkers::DumpShaders));
    fs_config_hash = named(fs_config_hash, variant);

    const auto [it, new_shader] = fragment_shaders.try_emplace(fs_config_hash, parent.instance);
    auto& shader = it->second;

    if (new_shader) {
        LOG_NEW_OBJECT(Render_Vulkan, "New FS config {:016X}", fs_config_hash);

        // Compiled by a worker, or by the build of a pipeline that needs it before a worker has
        // come to it (Shader::CompileIfUnclaimed)
        shader.compile = [fs_config, user, this, &shader, fs_config_hash, variant, full_combiners,
                          queued = ShaderTiming::Clock::now()]() {
            CITRA_TRACE_SCOPE("Vulkan::CompileFS");
            CITRA_HITCH_SCOPE(ShaderCompile);
            CITRA_TRACE_COUNT(ShaderCompiles);
            [[maybe_unused]] const auto compile_start = ShaderTiming::Clock::now();
            std::vector<u32> spirv;
            const bool use_spirv = parent.profile.vk_use_spirv_generator;
            if (use_spirv && !fs_config.UsesSpirvIncompatibleConfig()) {
                // (The variant the shader is named for, whatever the switches say by now)
                spirv = SPIRV::GenerateFragmentShader(fs_config, parent.profile, !full_combiners,
                                                      true);
#ifdef CITRA_ENABLE_TRACE_MARKERS
                if (variant & Common::TraceMarkers::RelaxedShaderPrecision) {
                    spirv = RelaxPrecision(spirv);
                }
#endif
                shader.module = CompileSPV(spirv, parent.instance.GetDevice());
            } else {
                const std::string code =
                    GLSL::GenerateFragmentShader(fs_config, user, parent.profile);
                spirv = CompileGLSL(code, vk::ShaderStageFlagBits::eFragment);
                shader.module = CompileSPV(spirv, parent.instance.GetDevice());
            }
            LOG_SHADER_TIMING("FS compiled: {:.1f} ms ({}), {} words, on core {}, queued {:.1f} "
                              "ms before",
                              ShaderTiming::MsSince(compile_start),
                              use_spirv && !fs_config.UsesSpirvIncompatibleConfig()
                                  ? "generated as SPIR-V"
                                  : "through GLSL",
                              spirv.size(), ShaderTiming::CurrentCore(),
                              ShaderTiming::MsBetween(queued, compile_start));
            shader.MarkDone();

#ifdef CITRA_ENABLE_TRACE_MARKERS
            if (variant & Common::TraceMarkers::DumpShaders) {
                VideoCore::FrameStateDump::SaveFile(fmt::format("fs-{:016X}.spv", fs_config_hash),
                                                    spirv.data(), spirv.size() * sizeof(u32));
            }
#endif

            if (user.IsCacheable() && variant == 0 && !full_combiners) {
                // Only cache to disk if the user config is cacheable
                AppendFSSPIRV(fs_cache, spirv, fs_config_hash);
                FSConfigEntry entry{.version = FSConfigEntry::EXPECTED_VERSION,
                                    .fs_config = fs_config};
                AppendFSConfig(fs_cache, entry, fs_config_hash);
            }
        };
        parent.shader_workers.QueueWork([&shader] {
            PlaceBuildWorker(true);
            shader.CompileIfUnclaimed();
        });
    }

    return std::make_pair(fs_config_hash, &shader);
}

std::optional<std::pair<u64, Shader* const>> ShaderDiskCache::UseFixedGeometryShader(
    const Pica::RegsInternal& regs) {

    const PicaFixedGSConfig gs_config{regs};
    const auto gs_config_hash = gs_config.Hash();

    if (!parent.instance.UseGeometryShaders() ||
        parent.instance.IsFragmentShaderBarycentricSupported()) {
        // Even if we don't support geometry shaders, we still need to cache them
        // so that the shader cache is transferable. There is no need to cache
        // or build the SPIRV.

        if (known_geometry_shaders.emplace(gs_config_hash).second) {
            GSConfigEntry entry{
                .version = GSConfigEntry::EXPECTED_VERSION,
                .gs_config = gs_config,
            };
            AppendGSConfig(gs_cache, entry, gs_config_hash);
        }

        return std::make_pair(gs_config_hash, nullptr);
    } else {
        auto [it, new_shader] = fixed_geometry_shaders.try_emplace(gs_config_hash, parent.instance);
        auto& shader = it->second;

        if (new_shader) {
            LOG_NEW_OBJECT(Render_Vulkan, "New GS config {:016X}", gs_config_hash);

            ExtraFixedGSConfig extra;
            extra.use_clip_planes = parent.profile.has_clip_planes;
            extra.separable_shader = true;

            if (parent.profile.vk_use_spirv_generator) {
                [[maybe_unused]] const auto start = ShaderTiming::Clock::now();
                auto spirv = SPIRV::GenerateFixedGeometryShader(gs_config, extra);
                shader.module = CompileSPV(spirv, parent.instance.GetDevice());
                LOG_SHADER_TIMING("GS compiled: SPIR-V {:.2f} ms, {} words, inline",
                                  ShaderTiming::MsSince(start), spirv.size());
                shader.MarkDone();
                parent.shader_workers.QueueWork(
                    [gs_config, this, gs_config_hash, spirv = std::move(spirv)]() {
                        PlaceBuildWorker(true);
                        AppendGSSPIRV(gs_cache, spirv, gs_config_hash);
                        GSConfigEntry entry{
                            .version = GSConfigEntry::EXPECTED_VERSION,
                            .gs_config = gs_config,
                        };
                        AppendGSConfig(gs_cache, entry, gs_config_hash);
                    });
            } else {
                parent.shader_workers.QueueWork([gs_config, extra, this, &shader, gs_config_hash]() {
                    PlaceBuildWorker(true);
                    shader.builder.store(BuilderId(), std::memory_order_relaxed);
                    CITRA_TRACE_SCOPE("Vulkan::CompileGS");
                    CITRA_HITCH_SCOPE(ShaderCompile);
                    CITRA_TRACE_COUNT(ShaderCompiles);

                    const auto code = GLSL::GenerateFixedGeometryShader(gs_config, extra);
                    const auto spirv = CompileGLSL(code, vk::ShaderStageFlagBits::eGeometry);
                    shader.module = CompileSPV(spirv, parent.instance.GetDevice());
                    shader.MarkDone();

                    AppendGSSPIRV(gs_cache, spirv, gs_config_hash);
                    GSConfigEntry entry{
                        .version = GSConfigEntry::EXPECTED_VERSION,
                        .gs_config = gs_config,
                    };
                    AppendGSConfig(gs_cache, entry, gs_config_hash);
                });
            }
        }

        return std::make_pair(gs_config_hash, &shader);
    }
}

GraphicsPipeline* ShaderDiskCache::GetPipeline(const PipelineInfo& info) {

    u64 hash = info.Hash();
    u64 optimized_hash = info.state.OptimizedHash(parent.instance);

    auto [it, new_pipeline] = graphics_pipelines.try_emplace(optimized_hash);
    if (new_pipeline) {
        if (!parent.instance.UseGeometryShaders() ||
            parent.instance.IsFragmentShaderBarycentricSupported()) {
            // If we don't need geometry shaders disable
            // them before building the pipeline. It's done here
            // so that the shader ID could be hashed and saved with
            // the pipeline info so that it is transferable.
            parent.UseTrivialGeometryShader();
        }
        it.value() = std::make_unique<GraphicsPipeline>(
            parent.instance, parent.renderpass_cache, info, *parent.driver_pipeline_cache,
            *parent.pipeline_layout, parent.current_shaders, &parent.pipeline_workers, Parts(),
            &parent.urgent_pipeline_workers);
    }

    if (known_graphic_pipelines.emplace(hash).second) {
        LOG_NEW_OBJECT(Render_Vulkan, "New Pipeline {:016X}", hash);
        parent.NoteNewPipeline();

        PLConfigEntry entry{
            .version = PLConfigEntry::EXPECTED_VERSION,
            .pl_info = info.state,
        };

        AppendPLConfig(pl_cache, entry, hash);
    }

    return it.value().get();
}

PipelineParts* ShaderDiskCache::Parts() {
    const bool in_one_piece =
        (Common::TraceMarkers::Experiments2() & Common::TraceMarkers::MonolithicPipelines) != 0;
    pipeline_parts.optimizer = &parent.pipeline_optimizer;
    return parent.instance.IsGraphicsPipelineLibrarySupported() && !in_one_piece ? &pipeline_parts
                                                                                 : nullptr;
}

u32 ShaderDiskCache::TakeOptimizedPipelines(s64 quiet_ms, u32 many) {
    const u32 unsaved = pipeline_parts.optimized_unsaved.load(std::memory_order_relaxed);
    if (unsaved == 0) [[likely]] {
        return 0;
    }
    const s64 now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    if (unsaved < many &&
        now_ms - pipeline_parts.last_optimized_ms.load(std::memory_order_relaxed) < quiet_ms) {
        return 0;
    }
    return pipeline_parts.optimized_unsaved.exchange(0, std::memory_order_relaxed);
}

void ShaderDiskCache::WaitLoadCachedPipelines() {
    for (GraphicsPipeline* const pipeline : loaded_cached_pipelines) {
        pipeline->WaitDone();
    }
    loaded_cached_pipelines.clear();
}

ShaderDiskCache::SourceFileCacheVersionHash ShaderDiskCache::GetSourceFileCacheVersionHash() {
    SourceFileCacheVersionHash hash{};
    const std::size_t length = std::min(std::strlen(Common::g_shader_cache_version), hash.size());
    std::memcpy(hash.data(), Common::g_shader_cache_version, length);
    return hash;
}

ShaderDiskCache::CacheEntry ShaderDiskCache::CacheFile::ReadFirst() {
    return ReadAt(0);
}

ShaderDiskCache::CacheEntry ShaderDiskCache::CacheFile::ReadNext(const CacheEntry& previous) {
    if (!previous.valid)
        return CacheEntry();

    return ReadAt(previous.position + previous.header.entry_size);
}

std::pair<size_t, ShaderDiskCache::CacheEntry::CacheEntryHeader>
ShaderDiskCache::CacheFile::ReadNextHeader(
    const ShaderDiskCache::CacheEntry::CacheEntryHeader& previous, size_t previous_position) {

    size_t new_pos = previous_position + previous.entry_size;

    return {new_pos, ReadAtHeader(new_pos)};
}

ShaderDiskCache::CacheEntry::CacheEntryHeader ShaderDiskCache::CacheFile::ReadAtHeader(
    size_t position) {

    CacheEntry::CacheEntryHeader header;

    if (!ReadFromFileCached(&header, position, sizeof(header))) {
        return CacheEntry::CacheEntryHeader();
    }

    return header;
}

ShaderDiskCache::CacheEntry ShaderDiskCache::CacheFile::ReadAt(size_t position) {
    CacheEntry res{};
    res.position = position;

    constexpr u32 headers_size =
        sizeof(CacheEntry::CacheEntryHeader) + sizeof(CacheEntry::CacheEntryFooter);

    res.header = ReadAtHeader(position);

    if (res.header.Valid()) {

        // We have everything validated, read the data.
        u32 payload_size = res.header.entry_size - headers_size;
        std::vector<u8> payload(payload_size);

        if (ReadFromFileCached(payload.data(), (position + sizeof(CacheEntry::CacheEntryHeader)),
                               payload_size)) {
            // Decompress data if needed
            if (res.header.zstd_compressed) {
                if (Common::Compression::GetDecompressedSize(payload) <
                    CacheEntry::MAX_ENTRY_SIZE) {
                    res.data = Common::Compression::DecompressDataZSTD(payload);
                    res.valid = true;
                }
            } else {
                res.data = std::move(payload);
                res.valid = true;
            }
        }
    }
    return res;
}

size_t ShaderDiskCache::CacheFile::GetTotalEntries() {
    if (!file.IsGood()) {
        next_entry_id = SIZE_MAX;
        file_size = 0;
        return next_entry_id;
    }

    if (next_entry_id != SIZE_MAX) {
        return next_entry_id;
    }

    file_size = file.GetSize();
    if (file_size == 0) {
        next_entry_id = 0;
        return next_entry_id;
    }

    CacheEntry::CacheEntryFooter footer{};

    if (file.ReadAtArray(&footer, 1, file_size - sizeof(footer)) == sizeof(footer) &&
        footer.version == CacheEntry::CacheEntryFooter::ENTRY_VERSION) {
        next_entry_id = footer.entry_id + 1;
    } else {
        file_size = 0;
        return SIZE_MAX;
    }

    return next_entry_id;
}

void ShaderDiskCache::CacheFile::Append(CacheEntryType type, u64 id, std::span<const u8> data,
                                        bool compress) {
    if (curr_mode != CacheOpMode::APPEND) {
        return;
    }

    std::vector<u8> copy_data(data.begin(), data.end());

    append_worker.QueueWork([this, type, id, compress, data = std::move(copy_data)]() {
        if (next_entry_id == SIZE_MAX || !file.IsGood()) {
            return;
        }

        std::span<const u8> data_final;
        std::vector<u8> data_compress;

        CacheEntry::CacheEntryHeader header{};
        CacheEntry::CacheEntryFooter footer{};

        constexpr u32 headers_size =
            sizeof(CacheEntry::CacheEntryHeader) + sizeof(CacheEntry::CacheEntryFooter);

        if (compress) {
            data_compress = Common::Compression::CompressDataZSTDDefault(data);
            data_final = data_compress;
            header.zstd_compressed.Assign(true);
        } else {
            data_final = data;
        }
        header.entry_version = CacheEntry::CacheEntryHeader::ENTRY_VERSION;
        footer.version.Assign(CacheEntry::CacheEntryFooter::ENTRY_VERSION);
        header.entry_size = footer.entry_size = data_final.size() + headers_size;
        footer.entry_id.Assign(next_entry_id++);

        header.type = type;
        header.id = id;

        std::vector<u8> out_data(data_final.size() + headers_size);
        memcpy(out_data.data(), &header, sizeof(header));
        memcpy(out_data.data() + sizeof(header), data_final.data(), data_final.size());
        memcpy(out_data.data() + sizeof(header) + data_final.size(), &footer, sizeof(footer));

        file.WriteBytes(out_data.data(), out_data.size());
        if (file.IsGood()) {
            file.Flush();
        }
    });
}

void ShaderDiskCache::CacheFile::DropTornTail() {
    constexpr u32 headers_size =
        sizeof(CacheEntry::CacheEntryHeader) + sizeof(CacheEntry::CacheEntryFooter);
    u64 good_end = 0;
    u64 size = 0;
    {
        FileUtil::IOFile whole{filepath, "rb"};
        if (!whole.IsGood()) {
            return;
        }
        size = whole.GetSize();
        if (size < headers_size) {
            return;
        }
        // A file that ends in a footer is whole: nothing to look for. (ReadAtArray says how
        // many bytes it read.)
        CacheEntry::CacheEntryFooter last{};
        if (whole.ReadAtArray(&last, 1, size - sizeof(last)) == sizeof(last) &&
            last.version == CacheEntry::CacheEntryFooter::ENTRY_VERSION) {
            return;
        }
        // Entry by entry from the start, as far as they are complete
        while (good_end + headers_size <= size) {
            CacheEntry::CacheEntryHeader header{};
            if (whole.ReadAtArray(&header, 1, good_end) != sizeof(header) || !header.Valid() ||
                good_end + header.entry_size > size) {
                break;
            }
            CacheEntry::CacheEntryFooter footer{};
            if (whole.ReadAtArray(&footer, 1, good_end + header.entry_size - sizeof(footer)) !=
                    sizeof(footer) ||
                footer.version != CacheEntry::CacheEntryFooter::ENTRY_VERSION ||
                footer.entry_size != header.entry_size) {
                break;
            }
            good_end += header.entry_size;
        }
    }
    if (good_end == 0 || good_end >= size) {
        return;
    }
    LOG_WARNING(Render_Vulkan,
                "Shader cache {} ends in an entry that was not written out: {} bytes dropped, "
                "{} kept",
                filepath, size - good_end, good_end);
    FileUtil::IOFile whole{filepath, "r+b"};
    if (!whole.IsGood() || !whole.Resize(good_end)) {
        LOG_ERROR(Render_Vulkan, "Could not cut the shader cache {} back", filepath);
    }
}

bool ShaderDiskCache::CacheFile::SwitchMode(CacheOpMode mode) {
    if (curr_mode == mode) {
        return true;
    }
    if (curr_mode == CacheOpMode::APPEND) {
        append_worker.WaitForRequests();
    }

    switch (mode) {
    case CacheOpMode::READ: {
        next_entry_id = SIZE_MAX; // Force reading entries again
        cached_file_data_start = 0;
        cached_file_data.clear();
        file.Close();
        DropTornTail();
        file = FileUtil::IOFile(filepath, "rb");
        bool is_open = file.IsGood();
        if (is_open) {
            GetTotalEntries();
        }
        curr_mode = mode;
        return is_open;
    }
    case CacheOpMode::APPEND: {
        if (!SwitchMode(CacheOpMode::READ)) {
            curr_mode = mode;
            return false;
        }
        file.Close();
        cached_file_data_start = 0;
        cached_file_data.clear();
        curr_mode = mode;
        if (next_entry_id == SIZE_MAX) {
            // Cannot append if getting total items fails
            return false;
        }

        file = FileUtil::IOFile(filepath, "ab");
        return file.IsGood();
    }
    case CacheOpMode::DELETE: {
        next_entry_id = SIZE_MAX;
        cached_file_data_start = 0;
        cached_file_data.clear();
        file.Close();
        curr_mode = mode;
        return FileUtil::Delete(filepath);
    }
    case CacheOpMode::RECREATE: {
        if (!SwitchMode(CacheOpMode::DELETE)) {
            return false;
        }
        if (!FileUtil::CreateEmptyFile(filepath)) {
            return false;
        }
        return SwitchMode(CacheOpMode::APPEND);
    }
    default:
        UNREACHABLE();
    }
    return false;
}

bool ShaderDiskCache::CacheFile::ReadFromFileCached(void* dst, size_t position, size_t size) {
    if (!dst || position + size > file_size) {
        return false;
    }

    size_t offset = position - cached_file_data_start;
    if (position < cached_file_data_start || offset > cached_file_data.size() ||
        size > cached_file_data.size() - offset) {
        if (size > CacheEntry::MAX_ENTRY_SIZE) {
            return false;
        }

        size_t to_read = std::min<size_t>(CacheEntry::MAX_ENTRY_SIZE, file_size - position);

        cached_file_data_start = position;
        cached_file_data.resize(to_read);

        if (file.ReadAtBytes(cached_file_data.data(), to_read, position) != to_read) {
            return false;
        }

        offset = 0;
    }

    std::memcpy(dst, cached_file_data.data() + offset, size);
    return true;
}

std::string ShaderDiskCache::GetVSFile(u64 title_id, bool is_temp) const {
    return parent.GetTransferableDir() + DIR_SEP + fmt::format("{:016X}_vs", title_id) +
           (is_temp ? "_temp" : "") + ".vkch";
}

std::string ShaderDiskCache::GetFSFile(u64 title_id, bool is_temp) const {
    return parent.GetTransferableDir() + DIR_SEP + fmt::format("{:016X}_fs", title_id) +
           (is_temp ? "_temp" : "") + ".vkch";
}

std::string ShaderDiskCache::GetGSFile(u64 title_id, bool is_temp) const {
    return parent.GetTransferableDir() + DIR_SEP + fmt::format("{:016X}_gs", title_id) +
           (is_temp ? "_temp" : "") + ".vkch";
}

std::string ShaderDiskCache::GetPLFile(u64 title_id, bool is_temp) const {
    return parent.GetTransferableDir() + DIR_SEP + fmt::format("{:016X}_pl", title_id) +
           (is_temp ? "_temp" : "") + ".vkch";
}

void ShaderDiskCache::ReplaceCache(CacheFile& old_file, std::unique_ptr<CacheFile>& new_file,
                                   const std::string& new_path, const std::string& path) {
    // What is written to the new file is on its way to it on a thread of its own, entry by entry,
    // which can take seconds. The old file only goes once all of it is there: an app that is
    // closed meanwhile would otherwise be left with neither.
    new_file->SwitchMode(CacheFile::CacheOpMode::READ);
    new_file.reset();
    old_file.SwitchMode(CacheFile::CacheOpMode::DELETE);
    FileUtil::Rename(new_path, path);
}

void ShaderDiskCache::RecoverCache(const std::string& new_path, const std::string& path) {
    if (!FileUtil::Exists(path) && FileUtil::Exists(new_path)) {
        LOG_WARNING(Render_Vulkan, "Shader cache {} is gone, taking {}", path, new_path);
        FileUtil::Rename(new_path, path);
    }
}

bool ShaderDiskCache::RecreateCache(CacheFile& file, CacheFileType type) {
    file.SwitchMode(CacheFile::CacheOpMode::RECREATE);

    std::array<char, 0x20> build_name{};
    size_t name_len = std::strlen(Common::g_build_fullname);
    memcpy(build_name.data(), Common::g_build_fullname, std::min(name_len, build_name.size()));

    auto get_hash = [](CacheFileType type) {
        switch (type) {
        case CacheFileType::VS_CACHE:
            return PicaVSConfigState::StructHash();
        case CacheFileType::FS_CACHE:
            return FSConfig::StructHash();
        case CacheFileType::GS_CACHE:
            return PicaGSConfigState::StructHash();
        case CacheFileType::PL_CACHE:
            return StaticPipelineInfo::StructHash();
        default:
            UNREACHABLE();
            return u64{};
        };
    };

    FileInfoEntry entry{
        .cache_magic = FileInfoEntry::CACHE_FILE_MAGIC,
        .file_version = FileInfoEntry::CACHE_FILE_VERSION,
        .config_struct_hash = get_hash(type),
        .file_type = type,
        .source_hash = GetSourceFileCacheVersionHash(),
        .build_name = build_name,
        .profile = parent.profile,
    };

    file.Append(CacheEntryType::FILE_INFO, 0, entry, false);
    return true;
}

bool ShaderDiskCache::InitVSCache(const std::atomic_bool& stop_loading,
                                  const VideoCore::DiskResourceLoadCallback& callback) {
    std::vector<size_t> pending_configs;
    std::unordered_map<u64, size_t> pending_programs;
    std::unique_ptr<Pica::ShaderSetup> shader_setup;
    std::unique_ptr<CacheFile> regenerate_file;

    auto cleanup_on_error = [&]() {
        programmable_vertex_cache.clear();
        programmable_vertex_map.clear();
        known_vertex_programs.clear();
        if (regenerate_file) {
            regenerate_file->SwitchMode(CacheFile::CacheOpMode::DELETE);
        }
    };

    LOG_INFO(Render_Vulkan, "Loading VS disk shader cache for title {:016X}", title_id);

    RecoverCache(GetVSFile(title_id, true), GetVSFile(title_id, false));
    vs_cache.SetFilePath(GetVSFile(title_id, false));

    if (!vs_cache.SwitchMode(CacheFile::CacheOpMode::READ)) {
        LOG_INFO(Render_Vulkan, "Missing VS disk shader cache for title {:016X}", title_id);
        cleanup_on_error();
        return false;
    }

    u32 tot_entries = vs_cache.GetTotalEntries();
    auto curr = vs_cache.ReadFirst();
    if (!curr.Valid() || curr.Type() != CacheEntryType::FILE_INFO) {
        MALFORMED_DISK_CACHE;
    }

    const FileInfoEntry* file_info = curr.Payload<FileInfoEntry>();
    if (!file_info || file_info->cache_magic != FileInfoEntry::CACHE_FILE_MAGIC ||
        file_info->file_version != FileInfoEntry::CACHE_FILE_VERSION ||
        file_info->file_type != CacheFileType::VS_CACHE) {
        MALFORMED_DISK_CACHE;
    }

    if (file_info->config_struct_hash != PicaVSConfigState::StructHash()) {
        LOG_ERROR(Render_Vulkan,
                  "Cache was created for a different PicaVSConfigState, resetting...");
        cleanup_on_error();
        return false;
    }

    if (file_info->source_hash != GetSourceFileCacheVersionHash()) {
        LOG_INFO(Render_Vulkan, "Cache contains old vertex program, cache needs regeneration.");
        regenerate_file = std::make_unique<CacheFile>(GetVSFile(title_id, true));
    }

    if (file_info->profile != parent.profile && !regenerate_file) {
        LOG_INFO(Render_Vulkan,
                 "Cache has driver and user settings mismatch, cache needs regeneration.");
        regenerate_file = std::make_unique<CacheFile>(GetVSFile(title_id, true));
    }

    if (regenerate_file) {
        RecreateCache(*regenerate_file, CacheFileType::VS_CACHE);
    }

    CacheEntry::CacheEntryHeader curr_header = curr.Header();
    size_t curr_offset = curr.Position();

    size_t current_callback_index = 0;
    size_t tot_callback_index = tot_entries - 1;

    // Scan the entire file first, while keeping track of configs and programs.
    // SPIRV can be compiled directly and will be linked to the proper config entries
    // later.
    for (int i = 1; i < tot_entries; i++) {

        if (stop_loading) {
            cleanup_on_error();
            return true;
        }

        std::tie(curr_offset, curr_header) = vs_cache.ReadNextHeader(curr_header, curr_offset);

        if (!curr_header.Valid()) {
            MALFORMED_DISK_CACHE;
        }

        LOG_DEBUG(Render_Vulkan, "Processing ID: {:016X} (type {})", curr_header.Id(),
                  curr_header.Type());

        if (curr_header.Type() == CacheEntryType::VS_CONFIG) {
            pending_configs.push_back(curr_offset);
        } else if (curr_header.Type() == CacheEntryType::VS_PROGRAM) {
            pending_programs.try_emplace(curr_header.Id(), curr_offset);

            // We won't use this entry sequentially again, so report progress.
            if (callback) {
                callback(VideoCore::LoadCallbackStage::Build, current_callback_index++,
                         tot_callback_index, "Vertex Shader");
            }
        } else if (curr_header.Type() == CacheEntryType::VS_SPIRV) {

            // Only use SPIRV entries if we are not regenerating the cache, as the driver or
            // user settings do not match, which could lead to different SPIRV.
            // These will be re-created from the cached config and programs later.
            if (!regenerate_file) {
                LOG_DEBUG(Render_Vulkan, "    processing SPIRV.");

                curr = vs_cache.ReadAt(curr_offset);
                if (!curr.Valid() || curr.Type() != CacheEntryType::VS_SPIRV) {
                    MALFORMED_DISK_CACHE;
                }

                const u8* spirv_data = curr.Data().data();
                const size_t spirv_size = curr.Data().size();

                auto [iter_prog, new_program] =
                    programmable_vertex_cache.try_emplace(curr.Id(), parent.instance);
                if (new_program) {
                    LOG_DEBUG(Render_Vulkan, "    compiling SPIRV.");

                    const auto spirv = std::span<const u32>(
                        reinterpret_cast<const u32*>(spirv_data), spirv_size / sizeof(u32));

                    iter_prog->second.module = CompileSPV(spirv, parent.instance.GetDevice());
                    iter_prog->second.MarkDone();

                    if (!iter_prog->second.module) {
                        // Compilation failed for some reason, remove from cache to let it
                        // be re-generated at runtime or during config and program processing.
                        LOG_ERROR(Render_Vulkan, "Unexpected program compilation failure");
                        programmable_vertex_cache.erase(iter_prog);
                    }
                }
            }

            if (callback) {
                callback(VideoCore::LoadCallbackStage::Build, current_callback_index++,
                         tot_callback_index, "Vertex Shader");
            }
        } else {
            MALFORMED_DISK_CACHE;
        }
    }

    // Once we have all the shader instances created from SPIRV, we can link them to the VS configs.
    LOG_DEBUG(Render_Vulkan, "Linking with config entries.");

    // Mmultiple config entries may point to the same program entry. We could load all program
    // entries to memory to prevent having to read them from disk on every config entry, but program
    // entries are pretty big (around 50KB each). A LRU cache is a middle point between disk access
    // and memory usage.
    std::unique_ptr<Common::StaticLRUCache<u64, VSProgramEntry, 10>> program_lru =
        std::make_unique<Common::StaticLRUCache<u64, VSProgramEntry, 10>>();
    // (Stored configurations that were given the name they have now, and how many are left of
    // them: see below)
    u32 renamed_configs = 0;
    u32 kept_renamed_configs = 0;

    for (auto& offset : pending_configs) {
        if (stop_loading) {
            cleanup_on_error();
            return true;
        }

        if (callback) {
            callback(VideoCore::LoadCallbackStage::Build, current_callback_index++,
                     tot_callback_index, "Vertex Shader");
        }

        curr = vs_cache.ReadAt(offset);
        const VSConfigEntry* entry;

        if (!curr.Valid() || curr.Type() != CacheEntryType::VS_CONFIG ||
            !(entry = curr.Payload<VSConfigEntry>()) ||
            entry->version != VSConfigEntry::EXPECTED_VERSION) {
            MALFORMED_DISK_CACHE;
        }

        if (curr.Id() != entry->vs_config.Hash()) {
            LOG_ERROR(Render_Vulkan, "Unexpected PicaVSConfig hash mismatch");
            continue;
        }

        LOG_DEBUG(Render_Vulkan, "Linking {:016X}.", curr.Id());

        auto [iter_config, new_config] = programmable_vertex_map.try_emplace(curr.Id());
        if (new_config) {
            // New config entry, usually always taken unless there is duplicate entries on the cache
            // for some reason.

            // We cannot trust the SPIRV entry ID anymore if we are regenerating.
            auto shader_it = regenerate_file
                                 ? programmable_vertex_cache.end()
                                 : programmable_vertex_cache.find(entry->spirv_entry_id);
            if (shader_it != programmable_vertex_cache.end()) {
                // The config entry uses a SPIRV entry that was already compiled (this is the usual
                // path when the cache doesn't need to be re-generated).

                LOG_DEBUG(Render_Vulkan, "    linked with existing SPIRV {:016X}.",
                          entry->spirv_entry_id);

                iter_config->second = &shader_it->second;
                known_vertex_programs.emplace(entry->program_entry_id).second;
            } else {
                // Cached SPIRV not found, need to recompile.

                // Search program entry in a LRU first, to prevent having to read from the cache
                // file on each separate config entry.
                auto [found, program_lru_entry] = program_lru->request(entry->program_entry_id);
                if (!found) {
                    LOG_DEBUG(Render_Vulkan, "    reading program {:016X}.",
                              entry->program_entry_id);

                    // Program not on the LRU, need to read it from cache file
                    auto program_it = pending_programs.find(entry->program_entry_id);
                    if (program_it == pending_programs.end()) {
                        // Program code not in disk cache, should never happen.
                        LOG_ERROR(Render_Vulkan, "Missing program code for config entry");
                        programmable_vertex_map.erase(iter_config);
                        continue;
                    }

                    auto program_cache_entry = vs_cache.ReadAt(program_it->second);
                    const VSProgramEntry* program_entry;

                    if (!program_cache_entry.Valid() ||
                        program_cache_entry.Type() != CacheEntryType::VS_PROGRAM ||
                        !(program_entry = program_cache_entry.Payload<VSProgramEntry>()) ||
                        program_entry->version != VSProgramEntry::EXPECTED_VERSION) {
                        MALFORMED_DISK_CACHE;
                    }

                    program_lru_entry = *program_entry;
                }

                // Recompile SPIRV from config and program now.
                LOG_DEBUG(Render_Vulkan, "    using program {:016X}.", entry->program_entry_id);

                shader_setup = std::make_unique<Pica::ShaderSetup>();
                shader_setup->UpdateProgramCode(program_lru_entry.program_code,
                                                program_lru_entry.program_len);
                shader_setup->UpdateSwizzleData(program_lru_entry.swizzle_code,
                                                program_lru_entry.swizzle_len);
                shader_setup->DoProgramCodeFixup();

                // A configuration names its program by what a run from the entry point can come
                // to (Pica::ShaderSetup::GetReached). One stored before that named it by all
                // that the program's memory held: it is given the name it would have now, and
                // those that have become the same shader are kept once.
                PicaVSConfig config = entry->vs_config;
                u64 config_id = curr.Id();
                const auto reached = shader_setup->GetReached(config.state.main_offset);
                if (config.state.program_hash != reached.code_hash ||
                    config.state.swizzle_hash != reached.swizzle_hash) {
                    if (config.state.program_hash != shader_setup->GetProgramCodeHash() ||
                        config.state.swizzle_hash != shader_setup->GetSwizzleDataHash()) {
                        LOG_ERROR(Render_Vulkan, "Unexpected ShaderSetup hash mismatch");
                        programmable_vertex_map.erase(iter_config);
                        continue;
                    }
                    config.state.program_hash = reached.code_hash;
                    config.state.swizzle_hash = reached.swizzle_hash;
                    // (The bools it was specialized for, as far as the run tests them)
                    config.state.bool_uniform_mask &= reached.tested_bools;
                    config.state.bool_uniform_values &= config.state.bool_uniform_mask;
                    config_id = config.Hash();
                    renamed_configs++;
                    programmable_vertex_map.erase(iter_config);
                    const auto [iter_renamed, is_new] =
                        programmable_vertex_map.try_emplace(config_id);
                    if (!is_new) {
                        continue;
                    }
                    iter_config = iter_renamed;
                    kept_renamed_configs++;
                }
                const u64 program_id =
                    Common::HashCombine(config.state.program_hash, config.state.swizzle_hash);
                if (known_vertex_programs.emplace(program_id).second && regenerate_file) {
                    // When regenerating, only append if it's a new program entry not seen
                    // before.
                    AppendVSProgram(*regenerate_file, program_lru_entry, program_id);
                }

                ExtraVSConfig extra_config = parent.CalcExtraConfig(config);
                const bool use_spirv = parent.profile.vk_use_spirv_generator;

                Common::HashableString program_glsl;
                std::vector<u32> direct_spirv;
                u64 spirv_id{};
                if (use_spirv) {
                    direct_spirv =
                        SPIRV::GenerateVertexShader(*shader_setup, config, extra_config);
                    if (direct_spirv.empty()) {
                        LOG_ERROR(Render_Vulkan, "Failed to retrieve programmable vertex shader");
                        programmable_vertex_map.erase(iter_config);
                        continue;
                    }
                    spirv_id = Common::ComputeHash64(direct_spirv.data(),
                                                     direct_spirv.size() * sizeof(u32));
                } else {
                    program_glsl = Common::HashableString(
                        GLSL::GenerateVertexShader(*shader_setup, config, extra_config));
                    if (program_glsl.empty()) {
                        LOG_ERROR(Render_Vulkan, "Failed to retrieve programmable vertex shader");
                        programmable_vertex_map.erase(iter_config);
                        continue;
                    }
                    spirv_id = program_glsl.Hash();
                }

                auto [iter_prog, new_spirv] =
                    programmable_vertex_cache.try_emplace(spirv_id, parent.instance);

                LOG_DEBUG(Render_Vulkan, "    processing SPIRV.");

                if (new_spirv) {
                    LOG_DEBUG(Render_Vulkan, "    compiling SPIRV.");

                    auto spirv = use_spirv
                                     ? std::move(direct_spirv)
                                     : CompileGLSL(program_glsl, vk::ShaderStageFlagBits::eVertex);

                    iter_prog->second.module = CompileSPV(spirv, parent.instance.GetDevice());
                    iter_prog->second.MarkDone();

                    if (regenerate_file) {
                        // If we are regenerating, save the new spirv to disk.
                        AppendVSSPIRV(*regenerate_file, spirv, spirv_id);
                    }
                }

                if (regenerate_file) {
                    // If we are regenerating, save the config entry to the cache. We need to make a
                    // copy first because it's possible the SPIRV id has changed and we need to
                    // adjust it.
                    std::unique_ptr<VSConfigEntry> entry_copy =
                        std::make_unique<VSConfigEntry>(*entry);
                    entry_copy->vs_config = config;
                    entry_copy->program_entry_id = program_id;
                    entry_copy->spirv_entry_id = spirv_id;
                    AppendVSConfig(*regenerate_file, *entry_copy, config_id);
                }

                // Asign the SPIRV shader to the config
                iter_config->second = &iter_prog->second;

                LOG_DEBUG(Render_Vulkan, "    linked with SPIRV {:016X}.", entry->spirv_entry_id);
            }
        }
    }

    if (renamed_configs != 0) {
        LOG_INFO(Render_Vulkan,
                 "Vertex shaders stored by all that their program's memory held: {} "
                 "configurations, {} as told apart by what the program runs",
                 renamed_configs, kept_renamed_configs);
    }

    if (regenerate_file) {
        // If we are regenerating, replace the old file with the new one.
        ReplaceCache(vs_cache, regenerate_file, GetVSFile(title_id, true),
                     GetVSFile(title_id, false));
    }

    // Switch to append mode to receive new entries.
    return vs_cache.SwitchMode(CacheFile::CacheOpMode::APPEND);
}

bool ShaderDiskCache::InitFSCache(const std::atomic_bool& stop_loading,
                                  const VideoCore::DiskResourceLoadCallback& callback) {
    std::vector<std::pair<u64, size_t>> pending_configs;
    std::unique_ptr<CacheFile> regenerate_file;

    auto cleanup_on_error = [&]() {
        fragment_shaders.clear();
        if (regenerate_file) {
            regenerate_file->SwitchMode(CacheFile::CacheOpMode::DELETE);
        }
    };

    LOG_INFO(Render_Vulkan, "Loading FS disk shader cache for title {:016X}", title_id);

    RecoverCache(GetFSFile(title_id, true), GetFSFile(title_id, false));
    fs_cache.SetFilePath(GetFSFile(title_id, false));

    if (!fs_cache.SwitchMode(CacheFile::CacheOpMode::READ)) {
        LOG_INFO(Render_Vulkan, "Missing FS disk shader cache for title {:016X}", title_id);
        cleanup_on_error();
        return false;
    }

    u32 tot_entries = fs_cache.GetTotalEntries();
    auto curr = fs_cache.ReadFirst();
    if (!curr.Valid() || curr.Type() != CacheEntryType::FILE_INFO) {
        MALFORMED_DISK_CACHE;
    }

    const FileInfoEntry* file_info = curr.Payload<FileInfoEntry>();
    if (!file_info || file_info->cache_magic != FileInfoEntry::CACHE_FILE_MAGIC ||
        file_info->file_version != FileInfoEntry::CACHE_FILE_VERSION ||
        file_info->file_type != CacheFileType::FS_CACHE) {
        MALFORMED_DISK_CACHE;
    }

    if (file_info->config_struct_hash != FSConfig::StructHash()) {
        LOG_ERROR(Render_Vulkan, "Cache was created for a different FSConfig, resetting...");
        cleanup_on_error();
        return false;
    }

    if (file_info->source_hash != GetSourceFileCacheVersionHash()) {
        LOG_INFO(Render_Vulkan, "Cache contains old fragment program, cache needs regeneration.");
        regenerate_file = std::make_unique<CacheFile>(GetFSFile(title_id, true));
    }

    if (file_info->profile != parent.profile && !regenerate_file) {
        LOG_INFO(Render_Vulkan,
                 "Cache has driver and user settings mismatch, cache needs regeneration.");
        regenerate_file = std::make_unique<CacheFile>(GetFSFile(title_id, true));
    }

    if (regenerate_file) {
        RecreateCache(*regenerate_file, CacheFileType::FS_CACHE);
    }

    CacheEntry::CacheEntryHeader curr_header = curr.Header();
    size_t curr_offset = curr.Position();

    size_t current_callback_index = 0;
    size_t tot_callback_index = tot_entries - 1;

    // Scan the entire file first, while keeping track of configs.
    // SPIRV can be compiled directly, if a config has a missing
    // SPIRV entry it can be regenerated later.
    for (int i = 1; i < tot_entries; i++) {
        if (stop_loading) {
            cleanup_on_error();
            return true;
        }

        std::tie(curr_offset, curr_header) = fs_cache.ReadNextHeader(curr_header, curr_offset);

        if (!curr_header.Valid()) {
            MALFORMED_DISK_CACHE;
        }

        LOG_DEBUG(Render_Vulkan, "Processing ID: {:016X} (type {})", curr_header.Id(),
                  curr_header.Type());

        if (curr_header.Type() == CacheEntryType::FS_CONFIG) {
            pending_configs.push_back({curr_header.Id(), curr_offset});
        } else if (curr_header.Type() == CacheEntryType::FS_SPIRV) {

            // Only use SPIRV entries if we are not regenerating the cache, as the driver or
            // user settings do not match, which could lead to different SPIRV.
            // These will be regenerated from the cached config later.
            if (!regenerate_file) {
                LOG_DEBUG(Render_Vulkan, "    processing SPIRV.");

                curr = fs_cache.ReadAt(curr_offset);
                if (!curr.Valid() || curr.Type() != CacheEntryType::FS_SPIRV) {
                    MALFORMED_DISK_CACHE;
                }

                const u8* spirv_data = curr.Data().data();
                const size_t spirv_size = curr.Data().size();

                auto [iter_spirv, new_program] =
                    fragment_shaders.try_emplace(curr.Id(), parent.instance);
                if (new_program) {
                    LOG_DEBUG(Render_Vulkan, "    compiling SPIRV.");

                    const auto spirv = std::span<const u32>(
                        reinterpret_cast<const u32*>(spirv_data), spirv_size / sizeof(u32));

                    iter_spirv->second.module = CompileSPV(spirv, parent.instance.GetDevice());
                    iter_spirv->second.MarkDone();

                    if (!iter_spirv->second.module) {
                        // Compilation failed for some reason, remove from cache to let it
                        // be regenerated at runtime or during config processing.
                        LOG_ERROR(Render_Vulkan, "Unexpected program compilation failure");
                        fragment_shaders.erase(iter_spirv);
                    }
                }
            }

            if (callback) {
                callback(VideoCore::LoadCallbackStage::Build, current_callback_index++,
                         tot_callback_index, "Fragment Shader");
            }
        } else {
            MALFORMED_DISK_CACHE;
        }
    }

    // Once we have all the shader instances created from SPIRV, we can link them to the FS configs.
    LOG_DEBUG(Render_Vulkan, "Linking with config entries.");

    for (auto& offset : pending_configs) {
        if (stop_loading) {
            cleanup_on_error();
            return true;
        }

        if (callback) {
            callback(VideoCore::LoadCallbackStage::Build, current_callback_index++,
                     tot_callback_index, "Fragment Shader");
        }

        LOG_DEBUG(Render_Vulkan, "Linking {:016X}.", offset.first);

        if (fragment_shaders.find(offset.first) != fragment_shaders.end()) {
            // SPIRV of config was already compiled, no need to regenerate
            // it from the cache. This can only happen if we are not regenerating
            // the cache.
            LOG_DEBUG(Render_Vulkan, "    linked with existing SPIRV.");
            continue;
        }

        // Cached SPIRV not found, need to recompile. Should only happen if
        // we are regenerating the cache.

        curr = fs_cache.ReadAt(offset.second);
        const FSConfigEntry* entry;

        if (!curr.Valid() || curr.Type() != CacheEntryType::FS_CONFIG ||
            !(entry = curr.Payload<FSConfigEntry>()) ||
            entry->version != FSConfigEntry::EXPECTED_VERSION) {
            MALFORMED_DISK_CACHE;
        }

        const auto fs_config_hash = entry->fs_config.Hash();
        if (curr.Id() != fs_config_hash) {
            LOG_ERROR(Render_Vulkan, "Unexpected FSConfig hash mismatch");
            continue;
        }

        const auto [it, new_shader] = fragment_shaders.try_emplace(fs_config_hash, parent.instance);
        auto& shader = it->second;

        std::vector<u32> spirv;
        if (parent.profile.vk_use_spirv_generator &&
            !entry->fs_config.UsesSpirvIncompatibleConfig()) {
            // Use SPIRV generator directly

            spirv = SPIRV::GenerateFragmentShader(entry->fs_config, parent.profile, true);
            shader.module = CompileSPV(spirv, parent.instance.GetDevice());
        } else {
            // Use GLSL generator then convert to SPIRV

            UserConfig user{};
            const std::string code_glsl =
                GLSL::GenerateFragmentShader(entry->fs_config, user, parent.profile);

            if (code_glsl.empty()) {
                LOG_ERROR(Render_Vulkan, "Failed to retrieve programmable vertex shader");
                fragment_shaders.erase(it);
                continue;
            }

            spirv = CompileGLSL(code_glsl, vk::ShaderStageFlagBits::eFragment);
            shader.module = CompileSPV(spirv, parent.instance.GetDevice());
        }
        shader.MarkDone();

        if (regenerate_file) {
            // Append the config and SPIRV to the new file.
            AppendFSSPIRV(*regenerate_file, spirv, fs_config_hash);
            AppendFSConfig(*regenerate_file, *entry, fs_config_hash);
        }

        LOG_DEBUG(Render_Vulkan, "    linked with new SPIRV.");
    }

    if (regenerate_file) {
        // If we are regenerating, replace the old file with the new one.
        ReplaceCache(fs_cache, regenerate_file, GetFSFile(title_id, true),
                     GetFSFile(title_id, false));
    }

    // Switch to append mode to receive new entries.
    return fs_cache.SwitchMode(CacheFile::CacheOpMode::APPEND);
}

bool ShaderDiskCache::InitGSCache(const std::atomic_bool& stop_loading,
                                  const VideoCore::DiskResourceLoadCallback& callback) {
    std::vector<std::pair<u64, size_t>> pending_configs;
    std::unique_ptr<CacheFile> regenerate_file;

    auto cleanup_on_error = [&]() {
        fixed_geometry_shaders.clear();
        if (regenerate_file) {
            regenerate_file->SwitchMode(CacheFile::CacheOpMode::DELETE);
        }
    };

    LOG_INFO(Render_Vulkan, "Loading GS disk shader cache for title {:016X}", title_id);

    RecoverCache(GetGSFile(title_id, true), GetGSFile(title_id, false));
    gs_cache.SetFilePath(GetGSFile(title_id, false));

    if (!gs_cache.SwitchMode(CacheFile::CacheOpMode::READ)) {
        LOG_INFO(Render_Vulkan, "Missing GS disk shader cache for title {:016X}", title_id);
        cleanup_on_error();
        return false;
    }

    u32 tot_entries = gs_cache.GetTotalEntries();
    auto curr = gs_cache.ReadFirst();
    if (!curr.Valid() || curr.Type() != CacheEntryType::FILE_INFO) {
        MALFORMED_DISK_CACHE;
    }

    const FileInfoEntry* file_info = curr.Payload<FileInfoEntry>();
    if (!file_info || file_info->cache_magic != FileInfoEntry::CACHE_FILE_MAGIC ||
        file_info->file_version != FileInfoEntry::CACHE_FILE_VERSION ||
        file_info->file_type != CacheFileType::GS_CACHE) {
        MALFORMED_DISK_CACHE;
    }

    if (file_info->config_struct_hash != PicaGSConfigState::StructHash()) {
        LOG_ERROR(Render_Vulkan,
                  "Cache was created for a different PicaGSConfigState, resetting...");
        cleanup_on_error();
        return false;
    }

    // There is no need to load geometry shaders if we don't support them.
    // We can just load the known IDs and skip SPIRV and cache regeneration.
    const auto geo_shaders_needed = parent.instance.UseGeometryShaders() &&
                                    !parent.instance.IsFragmentShaderBarycentricSupported();

    if (geo_shaders_needed && file_info->source_hash != GetSourceFileCacheVersionHash()) {
        LOG_INFO(Render_Vulkan, "Cache contains old fragment program, cache needs regeneration.");
        regenerate_file = std::make_unique<CacheFile>(GetGSFile(title_id, true));
    }

    if (geo_shaders_needed && file_info->profile != parent.profile && !regenerate_file) {
        LOG_INFO(Render_Vulkan,
                 "Cache has driver and user settings mismatch, cache needs regeneration.");
        regenerate_file = std::make_unique<CacheFile>(GetGSFile(title_id, true));
    }

    if (regenerate_file) {
        RecreateCache(*regenerate_file, CacheFileType::GS_CACHE);
    }

    CacheEntry::CacheEntryHeader curr_header = curr.Header();
    size_t curr_offset = curr.Position();

    size_t current_callback_index = 0;
    size_t tot_callback_index = tot_entries - 1;

    // Scan the entire file first, while keeping track of configs.
    // SPIRV can be compiled directly, if a config has a missing
    // SPIRV entry it can be regenerated later.
    for (int i = 1; i < tot_entries; i++) {
        if (stop_loading) {
            cleanup_on_error();
            return true;
        }

        std::tie(curr_offset, curr_header) = gs_cache.ReadNextHeader(curr_header, curr_offset);

        if (!curr_header.Valid()) {
            MALFORMED_DISK_CACHE;
        }

        LOG_DEBUG(Render_Vulkan, "Processing ID: {:016X} (type {})", curr_header.Id(),
                  curr_header.Type());

        if (curr_header.Type() == CacheEntryType::GS_CONFIG) {
            if (geo_shaders_needed) {
                pending_configs.push_back({curr_header.Id(), curr_offset});
            } else {
                known_geometry_shaders.emplace(curr_header.Id());

                if (callback) {
                    callback(VideoCore::LoadCallbackStage::Build, current_callback_index++,
                             tot_callback_index, "Geometry Shader");
                }
            }
        } else if (curr_header.Type() == CacheEntryType::GS_SPIRV) {

            // Only use SPIRV entries if we are not regenerating the cache, as the driver or
            // user settings do not match, which could lead to different SPIRV.
            // These will be regenerated from the cached config later.
            // Also, only use SPIRV entries if we support geometry shaders on this device.
            if (geo_shaders_needed && !regenerate_file) {
                LOG_DEBUG(Render_Vulkan, "    processing SPIRV.");

                curr = gs_cache.ReadAt(curr_offset);
                if (!curr.Valid() || curr.Type() != CacheEntryType::GS_SPIRV) {
                    MALFORMED_DISK_CACHE;
                }

                const u8* spirv_data = curr.Data().data();
                const size_t spirv_size = curr.Data().size();

                auto [iter_spirv, new_program] =
                    fixed_geometry_shaders.try_emplace(curr.Id(), parent.instance);
                if (new_program) {
                    LOG_DEBUG(Render_Vulkan, "    compiling SPIRV.");

                    const auto spirv = std::span<const u32>(
                        reinterpret_cast<const u32*>(spirv_data), spirv_size / sizeof(u32));

                    iter_spirv->second.module = CompileSPV(spirv, parent.instance.GetDevice());
                    iter_spirv->second.MarkDone();

                    if (!iter_spirv->second.module) {
                        // Compilation failed for some reason, remove from cache to let it
                        // be regenerated at runtime or during config processing.
                        LOG_ERROR(Render_Vulkan, "Unexpected program compilation failure");
                        fixed_geometry_shaders.erase(iter_spirv);
                    }
                }
            }

            if (callback) {
                callback(VideoCore::LoadCallbackStage::Build, current_callback_index++,
                         tot_callback_index, "Geometry Shader");
            }
        } else {
            MALFORMED_DISK_CACHE;
        }
    }

    // Once we have all the shader instances created from SPIRV, we can link them to the FS configs.
    LOG_DEBUG(Render_Vulkan, "Linking with config entries.");

    for (auto& offset : pending_configs) {
        if (stop_loading) {
            cleanup_on_error();
            return true;
        }

        if (callback) {
            callback(VideoCore::LoadCallbackStage::Build, current_callback_index++,
                     tot_callback_index, "Geometry Shader");
        }

        LOG_DEBUG(Render_Vulkan, "Linking {:016X}.", offset.first);

        if (fixed_geometry_shaders.find(offset.first) != fixed_geometry_shaders.end()) {
            // SPIRV of config was already compiled, no need to regenerate
            // it from the cache. This can only happen if we are not regenerating
            // the cache.
            LOG_DEBUG(Render_Vulkan, "    linked with existing SPIRV.");
            continue;
        }

        // Cached SPIRV not found, need to recompile. Should only happen if
        // we are regenerating the cache.

        curr = gs_cache.ReadAt(offset.second);
        const GSConfigEntry* entry;

        if (!curr.Valid() || curr.Type() != CacheEntryType::GS_CONFIG ||
            !(entry = curr.Payload<GSConfigEntry>()) ||
            entry->version != GSConfigEntry::EXPECTED_VERSION) {
            MALFORMED_DISK_CACHE;
        }

        const auto gs_config_hash = entry->gs_config.Hash();
        if (curr.Id() != gs_config_hash) {
            LOG_ERROR(Render_Vulkan, "Unexpected PicaGSConfigState hash mismatch");
            continue;
        }

        const auto [it, new_shader] =
            fixed_geometry_shaders.try_emplace(gs_config_hash, parent.instance);
        auto& shader = it->second;

        std::vector<u32> spirv;
        ExtraFixedGSConfig extra;
        extra.use_clip_planes = parent.profile.has_clip_planes;
        extra.separable_shader = true;

        if (parent.profile.vk_use_spirv_generator) {
            spirv = SPIRV::GenerateFixedGeometryShader(entry->gs_config, extra);
        } else {
            const auto code_glsl = GLSL::GenerateFixedGeometryShader(entry->gs_config, extra);
            if (code_glsl.empty()) {
                LOG_ERROR(Render_Vulkan, "Failed to retrieve fixed geometry shader");
                fixed_geometry_shaders.erase(it);
                continue;
            }
            spirv = CompileGLSL(code_glsl, vk::ShaderStageFlagBits::eGeometry);
        }
        shader.module = CompileSPV(spirv, parent.instance.GetDevice());
        shader.MarkDone();

        if (regenerate_file) {
            // Append the config and SPIRV to the new file.
            AppendGSSPIRV(*regenerate_file, spirv, gs_config_hash);
            AppendGSConfig(*regenerate_file, *entry, gs_config_hash);
        }

        LOG_DEBUG(Render_Vulkan, "    linked with new SPIRV.");
    }

    if (regenerate_file) {
        // If we are regenerating, replace the old file with the new one.
        ReplaceCache(gs_cache, regenerate_file, GetGSFile(title_id, true),
                     GetGSFile(title_id, false));
    }

    // Switch to append mode to receive new entries.
    return gs_cache.SwitchMode(CacheFile::CacheOpMode::APPEND);
}

bool ShaderDiskCache::InitPLCache(const std::atomic_bool& stop_loading,
                                  const VideoCore::DiskResourceLoadCallback& callback) {

    auto cleanup_on_error = [&]() {
        // Those read so far may be on the workers' lists already
        parent.pipeline_workers.WaitForRequests();
        parent.urgent_pipeline_workers.WaitForRequests();
        parent.EndOptimizerWork();
        graphics_pipelines.clear();
        loaded_cached_pipelines.clear();
    };

    LOG_INFO(Render_Vulkan, "Loading PL disk shader cache for title {:016X}", title_id);

    pl_cache.SetFilePath(GetPLFile(title_id, false));

    if (!pl_cache.SwitchMode(CacheFile::CacheOpMode::READ)) {
        LOG_INFO(Render_Vulkan, "Missing PL disk shader cache for title {:016X}", title_id);
        cleanup_on_error();
        return false;
    }

    u32 tot_entries = pl_cache.GetTotalEntries();
    auto curr = pl_cache.ReadFirst();
    if (!curr.Valid() || curr.Type() != CacheEntryType::FILE_INFO) {
        MALFORMED_DISK_CACHE;
    }

    const FileInfoEntry* file_info = curr.Payload<FileInfoEntry>();
    if (!file_info || file_info->cache_magic != FileInfoEntry::CACHE_FILE_MAGIC ||
        file_info->file_version != FileInfoEntry::CACHE_FILE_VERSION ||
        file_info->file_type != CacheFileType::PL_CACHE) {
        MALFORMED_DISK_CACHE;
    }

    if (file_info->config_struct_hash != StaticPipelineInfo::StructHash()) {
        LOG_ERROR(Render_Vulkan,
                  "Cache was created for a different StaticPipelineInfo, resetting...");
        cleanup_on_error();
        return false;
    }

    size_t current_callback_index = 0;
    size_t tot_callback_index = tot_entries - 1;

    // For the log of profiling builds: how many of the pipelines are there only because of
    // state that a driver could be given while drawing
#ifdef CITRA_ENABLE_TRACE_MARKERS
    std::unordered_set<u64> vertex_ids, fragment_ids, by_shaders, by_targets, by_layout, by_blend;
#endif

    // Pipelines of the list whose shaders are not stored (any more): left out. Counted, not
    // logged one by one: there are thousands in a list that has seen the shaders change, the
    // logger writes every error line out to storage at once, and with storage slow that held
    // the load of a save state up for half a minute.
    u32 without_vertex_shader = 0;
    u32 without_fragment_shader = 0;
    u32 without_geometry_shader = 0;

    // There is only one entry type in the pipeline info cache,
    // no need to keep track of anything.
    for (int i = 1; i < tot_entries; i++) {
        if (stop_loading) {
            cleanup_on_error();
            return true;
        }

        curr = pl_cache.ReadNext(curr);

        if (!curr.Valid()) {
            MALFORMED_DISK_CACHE;
        }

        LOG_DEBUG(Render_Vulkan, "Processing ID: {:016X} (type {})", curr.Id(), curr.Type());

        if (curr.Type() == CacheEntryType::PL_CONFIG) {

            const PLConfigEntry* entry;

            if (!(entry = curr.Payload<PLConfigEntry>()) ||
                entry->version != PLConfigEntry::EXPECTED_VERSION) {
                MALFORMED_DISK_CACHE;
            }

            if (callback) {
                callback(VideoCore::LoadCallbackStage::Build, current_callback_index++,
                         tot_callback_index, "Pipeline");
            }

            known_graphic_pipelines.emplace(curr.Id());
            auto pl_hash_opt = entry->pl_info.OptimizedHash(parent.instance);
#ifdef CITRA_ENABLE_TRACE_MARKERS
            {
                const StaticPipelineInfo& state = entry->pl_info;
                const u64 shaders = Common::HashCombine(state.shader_ids[0], state.shader_ids[1],
                                                        state.shader_ids[2]);
                const u64 targets =
                    Common::HashCombine(shaders, Common::ComputeStructHash64(state.attachments));
                vertex_ids.insert(state.shader_ids[0]);
                fragment_ids.insert(state.shader_ids[1]);
                by_shaders.insert(shaders);
                by_targets.insert(targets);
                by_layout.insert(
                    Common::HashCombine(targets, Common::ComputeStructHash64(state.vertex_layout)));
                by_blend.insert(
                    Common::HashCombine(targets, Common::ComputeStructHash64(state.blending)));
            }
#endif

            if (graphics_pipelines.find(pl_hash_opt) != graphics_pipelines.end()) {
                // Multiple entries can have the same optimized hash. Skip if that's the case.
                LOG_DEBUG(Render_Vulkan, "    skipping.", curr.Id());
                continue;
            }

            // Fetch all the shaders used in the pipeline,
            // if any is missing we cannot build it.
            std::array<Shader*, MAX_SHADER_STAGES> shaders;

            LOG_DEBUG(Render_Vulkan, "    uses VS: {:016X}, FS: {:016X}, GS: {:016X}",
                      entry->pl_info.shader_ids[ProgramType::VS],
                      entry->pl_info.shader_ids[ProgramType::FS],
                      entry->pl_info.shader_ids[ProgramType::GS]);

            if (entry->pl_info.shader_ids[ProgramType::VS] ==
                PipelineCache::WIDE_TRIVIAL_VERTEX_SHADER) {
                shaders[ProgramType::VS] = &parent.wide_trivial_vertex_shader;
            } else if (entry->pl_info.shader_ids[ProgramType::VS] !=
                       PipelineCache::TRIVIAL_VERTEX_SHADER) {
                auto it_vs =
                    programmable_vertex_map.find(entry->pl_info.shader_ids[ProgramType::VS]);
                if (it_vs == programmable_vertex_map.end()) {
                    LOG_DEBUG(Render_Vulkan, "Missing vertex shader {:016X} for pipeline {:016X}",
                              entry->pl_info.shader_ids[ProgramType::VS], curr.Id());
                    without_vertex_shader++;
                    continue;
                }
                shaders[ProgramType::VS] = it_vs->second;
            } else {
                shaders[ProgramType::VS] = &parent.trivial_vertex_shader;
            }

            auto it_fs = fragment_shaders.find(entry->pl_info.shader_ids[ProgramType::FS]);
            if (it_fs == fragment_shaders.end()) {
                LOG_DEBUG(Render_Vulkan, "Missing fragment shader {:016X} for pipeline {:016X}",
                          entry->pl_info.shader_ids[ProgramType::FS], curr.Id());
                without_fragment_shader++;
                continue;
            }
            shaders[ProgramType::FS] = &it_fs->second;

            if (parent.instance.UseGeometryShaders() &&
                !parent.instance.IsFragmentShaderBarycentricSupported() &&
                entry->pl_info.shader_ids[ProgramType::GS]) {
                auto it_gs =
                    fixed_geometry_shaders.find(entry->pl_info.shader_ids[ProgramType::GS]);
                if (it_gs == fixed_geometry_shaders.end()) {
                    LOG_DEBUG(Render_Vulkan, "Missing geometry shader {:016X} for pipeline {:016X}",
                              entry->pl_info.shader_ids[ProgramType::GS], curr.Id());
                    without_geometry_shader++;
                    continue;
                }
                shaders[ProgramType::GS] = &it_gs->second;
            } else {
                shaders[ProgramType::GS] = nullptr;
            }

            // Build the pipeline using the cached pipeline info.
            // The dynamic state can be left default initialized.
            PipelineInfo info{};
            info.state = entry->pl_info;

            auto [it_pl, _] = graphics_pipelines.try_emplace(pl_hash_opt);
            it_pl.value() = std::make_unique<GraphicsPipeline>(
                parent.instance, parent.renderpass_cache, info, *parent.driver_pipeline_cache,
                *parent.pipeline_layout, shaders, &parent.pipeline_workers, Parts(),
                &parent.urgent_pipeline_workers);

            // The cached shaders are compiled above, so a pipeline that is not built yet was queued
            if (!it_pl.value()->TryBuild(false, false)) {
                loaded_cached_pipelines.push_back(it_pl.value().get());
            }

            LOG_DEBUG(Render_Vulkan, "    built.");

        } else {
            MALFORMED_DISK_CACHE;
        }
    }

    if (without_vertex_shader + without_fragment_shader + without_geometry_shader != 0) {
        LOG_INFO(Render_Vulkan,
                 "Stored pipelines left out because a shader of theirs is not stored: {} for the "
                 "vertex shader, {} for the fragment shader, {} for the geometry shader; {} "
                 "taken",
                 without_vertex_shader, without_fragment_shader, without_geometry_shader,
                 graphics_pipelines.size());
    }

    LOG_SHADER_TIMING("Cached pipelines: {} entries, {} pipelines, from {} vertex and {} "
                      "fragment shaders in {} combinations; {} with their render targets, {} "
                      "with the vertex layout as well, {} with the blending instead",
                      known_graphic_pipelines.size(), graphics_pipelines.size(), vertex_ids.size(),
                      fragment_ids.size(), by_shaders.size(), by_targets.size(), by_layout.size(),
                      by_blend.size());

    // Switch to append mode to receive new entries.
    return pl_cache.SwitchMode(CacheFile::CacheOpMode::APPEND);
}

void ShaderDiskCache::AppendVSConfigProgram(CacheFile& file,
                                            const Pica::Shader::Generator::PicaVSConfig& config,
                                            const Pica::ShaderSetup& setup, u64 config_id,
                                            u64 spirv_id) {

    VSConfigEntry entry;
    entry.version = VSConfigEntry::EXPECTED_VERSION;
    entry.vs_config = config;
    entry.spirv_entry_id = spirv_id;
    entry.program_entry_id =
        Common::HashCombine(config.state.program_hash, config.state.swizzle_hash);

    bool new_entry = known_vertex_programs.emplace(entry.program_entry_id).second;
    if (new_entry) {
        std::unique_ptr<VSProgramEntry> prog_entry = std::make_unique<VSProgramEntry>();
        prog_entry->version = VSProgramEntry::EXPECTED_VERSION;
        prog_entry->program_len = setup.GetBiggestProgramSize();
        prog_entry->program_code = setup.GetProgramCode();
        prog_entry->swizzle_len = setup.GetBiggestSwizzleSize();
        prog_entry->swizzle_code = setup.GetSwizzleData();

        AppendVSProgram(file, *prog_entry, entry.program_entry_id);
    }

    AppendVSConfig(file, entry, config_id);
}

void ShaderDiskCache::AppendVSProgram(CacheFile& file, const VSProgramEntry& entry,
                                      u64 program_id) {
    file.Append(CacheEntryType::VS_PROGRAM, program_id, entry, true);
}

void ShaderDiskCache::AppendVSConfig(CacheFile& file, const VSConfigEntry& entry, u64 config_id) {
    file.Append(CacheEntryType::VS_CONFIG, config_id, entry, true);
}

void ShaderDiskCache::AppendVSSPIRV(CacheFile& file, std::span<const u32> program, u64 program_id) {
    file.Append(CacheEntryType::VS_SPIRV, program_id,
                {reinterpret_cast<const u8*>(program.data()), program.size() * sizeof(u32)}, true);
}

void ShaderDiskCache::AppendFSConfig(CacheFile& file, const FSConfigEntry& entry, u64 config_id) {
    file.Append(CacheEntryType::FS_CONFIG, config_id, entry, true);
}

void ShaderDiskCache::AppendFSSPIRV(CacheFile& file, std::span<const u32> program, u64 program_id) {
    file.Append(CacheEntryType::FS_SPIRV, program_id,
                {reinterpret_cast<const u8*>(program.data()), program.size() * sizeof(u32)}, true);
}

void ShaderDiskCache::AppendGSConfig(CacheFile& file, const GSConfigEntry& entry, u64 config_id) {
    file.Append(CacheEntryType::GS_CONFIG, config_id, entry, true);
}

void ShaderDiskCache::AppendGSSPIRV(CacheFile& file, std::span<const u32> program, u64 program_id) {
    file.Append(CacheEntryType::GS_SPIRV, program_id,
                {reinterpret_cast<const u8*>(program.data()), program.size() * sizeof(u32)}, true);
}

void ShaderDiskCache::AppendPLConfig(CacheFile& file, const PLConfigEntry& entry, u64 config_id) {
    file.Append(CacheEntryType::PL_CONFIG, config_id, entry, true);
}

} // namespace Vulkan
