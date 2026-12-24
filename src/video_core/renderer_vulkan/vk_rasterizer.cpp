// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <cmath>
#include "common/alignment.h"
#include "common/checked.h"
#include "common/data_cache.h"
#include "common/diagnostics.h"
#include "common/hitch_tracker.h"
#include "common/literals.h"
#include "common/logging/log.h"
#include "common/math_util.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "common/trace_markers.h"
#include "core/core.h"
#include "core/loader/loader.h"
#include "core/memory.h"
#include "video_core/frame_state_dump.h"
#include "video_core/pica/pica_core.h"
#include "video_core/pica/texture_usage_policy.h"
#include "video_core/pica/used_of_light.h"
#include "video_core/renderer_vulkan/pica_to_vk.h"
#include "video_core/renderer_vulkan/renderer_vulkan.h"
#include "video_core/renderer_vulkan/vk_clear_substitution.h"
#include "video_core/renderer_vulkan/vk_depth_first.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_timing.h"
#include "video_core/shader/generator/pica_fs_config.h"
#include "video_core/texture/texture_decode.h"

namespace Vulkan {

namespace {

MICROPROFILE_DEFINE(Vulkan_VS, "Vulkan", "Vertex Shader Setup", MP_RGB(192, 128, 128));
MICROPROFILE_DEFINE(Vulkan_GS, "Vulkan", "Geometry Shader Setup", MP_RGB(128, 192, 128));
MICROPROFILE_DEFINE(Vulkan_Drawing, "Vulkan", "Drawing", MP_RGB(128, 128, 192));

using TriangleTopology = Pica::PipelineRegs::TriangleTopology;
using VideoCore::SurfaceType;

using namespace Common::Literals;
using namespace Pica::Shader::Generator;

constexpr u64 TEXTURE_BUFFER_SIZE = 2_MiB;

constexpr vk::BufferUsageFlags BUFFER_USAGE =
    vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eIndexBuffer;

/// How many states of draws are kept (DrawSite), each in the one slot its hash comes to.
constexpr u32 DRAW_SITE_BITS = DrawSite::SITE_BITS;

/// The emulated memory for the host GPU to use where it is
[[nodiscard]] std::span<u8> PoolForGpu(Memory::MemorySystem& memory) {
    return memory.GetHostPool();
}

[[nodiscard]] u64 TextureBufferSize(const Instance& instance) {
    // Use the smallest texel size from the texel views
    // which corresponds to eR32G32Sfloat
    const u64 max_size = instance.MaxTexelBufferElements() * 8;
    return std::min(max_size, TEXTURE_BUFFER_SIZE);
}

} // Anonymous namespace

RasterizerVulkan::RasterizerVulkan(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                                   VideoCore::CustomTexManager& custom_tex_manager,
                                   VideoCore::RendererBase& renderer,
                                   Frontend::EmuWindow& emu_window, const Instance& instance,
                                   Scheduler& scheduler, RenderManager& renderpass_cache,
                                   DescriptorUpdateQueue& update_queue_, u32 image_count)
    : RasterizerAccelerated{memory, pica}, instance{instance}, scheduler{scheduler},
      renderpass_cache{renderpass_cache}, update_queue{update_queue_},
      pipeline_cache{instance, scheduler, renderpass_cache, update_queue},
      runtime{memory, instance, scheduler, renderpass_cache, update_queue, image_count},
      res_cache{memory, custom_tex_manager, runtime, regs, renderer},
      stream_buffer{instance, scheduler, BUFFER_USAGE,
                    instance.GetMemoryBudget().stream_buffer_bytes},
      uniform_buffer{instance, scheduler, vk::BufferUsageFlagBits::eUniformBuffer,
                     instance.GetMemoryBudget().uniform_buffer_bytes},
      texture_buffer{instance, scheduler, vk::BufferUsageFlagBits::eUniformTexelBuffer,
                     TextureBufferSize(instance)},
      texture_lf_buffer{instance, scheduler, vk::BufferUsageFlagBits::eUniformTexelBuffer,
                        TextureBufferSize(instance)},
      guest_memory{instance, PoolForGpu(memory)},
      in_place_data{
          [this](PAddr addr, u32 size, bool watch) {
              this->memory.RasterizerMarkRegionWatched(addr, size, watch);
          },
          [this](PAddr addr, u32 size) {
              // A page is read in place from now on. Where the GPU does not see through the
              // processor's cache, what the cache holds of the page goes to memory first.
              if (guest_memory.IsCoherent()) {
                  return;
              }
              if (const u8* const data = this->memory.GetPhysicalPointer(addr)) {
                  Common::WriteOutDataCache(data, size);
              }
          },
          (Common::TraceMarkers::Experiments2() & Common::TraceMarkers::MeasureVertexData) != 0},
      watch_data{(Common::TraceMarkers::Experiments2() & Common::TraceMarkers::MeasureVertexData) !=
                 0},
      async_shaders{Settings::values.async_shader_compilation.GetValue()} {
    // (Which screen a picture is for is told by the display buffer it is copied into)
    res_cache.SetScreenBuffers(pica.regs.framebuffer_config);

    vertex_buffers.fill(stream_buffer.Handle());
    // What the cache writes back into the emulated memory may be vertex or index data that a
    // draw still on its way through the GPU reads there: a game can bring such data to where
    // it draws from with a GPU copy, which lands in a surface first
    res_cache.SetGuestWriteCallback(
        [this](PAddr addr, u32 size) { WaitForDataInPlace(addr, size); });

    // Query uniform buffer alignment.
    uniform_buffer_alignment = instance.UniformMinAlignment();
    uniform_size_aligned_vs_pica =
        Common::AlignUp<u32>(sizeof(VSPicaUniformData), uniform_buffer_alignment);
    uniform_size_aligned_vs = Common::AlignUp<u32>(sizeof(VSUniformData), uniform_buffer_alignment);
    uniform_size_aligned_fs = Common::AlignUp<u32>(sizeof(FSUniformData), uniform_buffer_alignment);

    // Define vertex layout for software shaders
    MakeSoftwareVertexLayout();
    pipeline_info.state.vertex_layout = software_layout;

    const vk::Device device = instance.GetDevice();
    texture_lf_view = device.createBufferViewUnique({
        .buffer = texture_lf_buffer.Handle(),
        .format = vk::Format::eR32G32Sfloat,
        .offset = 0,
        .range = VK_WHOLE_SIZE,
    });
    texture_rg_view = device.createBufferViewUnique({
        .buffer = texture_buffer.Handle(),
        .format = vk::Format::eR32G32Sfloat,
        .offset = 0,
        .range = VK_WHOLE_SIZE,
    });
    texture_rgba_view = device.createBufferViewUnique({
        .buffer = texture_buffer.Handle(),
        .format = vk::Format::eR32G32B32A32Sfloat,
        .offset = 0,
        .range = VK_WHOLE_SIZE,
    });

    scheduler.RegisterOnSubmit([this, &renderpass_cache] {
        renderpass_cache.EndRendering();
        if (watch_data) {
            data_watch.OnSubmit();
        }
    });
    depth_first = std::make_unique<DepthFirst>();
    // (Why from that version on, and only with that driver: the note at DepthFirst)
    depth_first_by_default = instance.OwnDriverVersion() >= 21;
    LOG_INFO(Render_Vulkan, "Depth drawn first by default: {} (the app's own driver: {})",
             depth_first_by_default ? "yes" : "no",
             instance.OwnDriverVersion() != 0 ? fmt::format("v{}", instance.OwnDriverVersion())
                                              : std::string{"not in use"});
    LOG_INFO(Render_Vulkan, "A target that draws read at their own pixel: {}",
             instance.OwnPixelReadsByPrimitive()
                 ? "always from its second image (the driver draws a pass that reads what it "
                   "writes one primitive at a time)"
                 : "from the framebuffer where its second image would have to copy");
    renderpass_cache.SetBeforePassEnds([this] { PassEnds(); });

    // The stand-in fragment shader, where it is asked for: as it comes, where the GPU can shade
    // it coarsely for the frames it is used, which then cost about what the game's own shaders
    // do (shaded pixel by pixel it takes several times as long, and is for whoever asks). It
    // is drawn with only where shaders are compiled in the background (waited for, there is
    // nothing to stand in for) and where the driver puts a pipeline together from stages built
    // one by one, asked whether it can without compiling: with any other a pipeline of the
    // stand-in would be as long in coming as the draw's own.
    const u32 stand_in_switches = Common::TraceMarkers::Experiments5();
    const Settings::StandInShaders stand_in_setting =
        (stand_in_switches & Common::TraceMarkers::NoStandInShaders) != 0
            ? Settings::StandInShaders::Off
        : (stand_in_switches & Common::TraceMarkers::StandInShaders) != 0
            ? Settings::StandInShaders::On
            : Settings::values.stand_in_shaders.GetValue();
    const bool stand_in_wanted = stand_in_setting == Settings::StandInShaders::On ||
                                 stand_in_setting == Settings::StandInShaders::Auto;
    const bool stand_in_fast =
        instance.MaxShadingRateLog2() == 0 &&
        (stand_in_switches & Common::TraceMarkers::StandInAtFullRate) == 0;
    if (stand_in_wanted && async_shaders && instance.IsGraphicsPipelineLibrarySupported() &&
        instance.IsPipelineCreationCacheControlSupported()) {
        stand_in = std::make_unique<StandIn>(instance, stand_in_fast);
        stand_in_profile.has_custom_border_color = instance.IsCustomBorderColorSupported();
        stand_in_profile.has_blend_minmax_factor = false;
        stand_in_profile.has_logic_op = !instance.NeedsLogicOpEmulation();
        stand_in_profile.is_vulkan = true;
        uniform_size_aligned_stand_in =
            Common::AlignUp<u32>(sizeof(StandInUniformData), uniform_buffer_alignment);
        // (Before the set of every draw, which stays the one acquired last)
        stand_in_buffer_set = pipeline_cache.Acquire(DescriptorHeapType::Buffer);
        update_queue.AddBuffer(stand_in_buffer_set, 0, uniform_buffer.Handle(), 0,
                               sizeof(VSPicaUniformData));
        update_queue.AddBuffer(stand_in_buffer_set, 1, uniform_buffer.Handle(), 0,
                               sizeof(VSUniformData));
        update_queue.AddBuffer(stand_in_buffer_set, 2, uniform_buffer.Handle(), 0,
                               sizeof(StandInUniformData));
        update_queue.AddTexelBuffer(stand_in_buffer_set, 3, *texture_lf_view);
        update_queue.AddTexelBuffer(stand_in_buffer_set, 4, *texture_rg_view);
        update_queue.AddTexelBuffer(stand_in_buffer_set, 5, *texture_rgba_view);
    }
    LOG_INFO(Render_Vulkan, "Stand-in fragment shader: {} (setting {}, the GPU shades up to {}x{})",
             stand_in          ? (stand_in->IsFast() ? "in use (fast-lit full-TEV)" : "in use")
             : stand_in_wanted ? "asked for, not possible here"
                               : "off",
             static_cast<u32>(stand_in_setting), 1u << instance.MaxShadingRateLog2(),
             1u << instance.MaxShadingRateLog2());

    // Prepare the static buffer descriptor set.
    const auto buffer_set = pipeline_cache.Acquire(DescriptorHeapType::Buffer);
    update_queue.AddBuffer(buffer_set, 0, uniform_buffer.Handle(), 0, sizeof(VSPicaUniformData));
    update_queue.AddBuffer(buffer_set, 1, uniform_buffer.Handle(), 0, sizeof(VSUniformData));
    update_queue.AddBuffer(buffer_set, 2, uniform_buffer.Handle(), 0, sizeof(FSUniformData));
    update_queue.AddTexelBuffer(buffer_set, 3, *texture_lf_view);
    update_queue.AddTexelBuffer(buffer_set, 4, *texture_rg_view);
    update_queue.AddTexelBuffer(buffer_set, 5, *texture_rgba_view);

    const auto texture_set = pipeline_cache.Acquire(DescriptorHeapType::Texture);
    Surface& null_surface = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID);
    Sampler& null_sampler = res_cache.GetSampler(VideoCore::NULL_SAMPLER_ID);

    const vk::ImageView null_surface_view =
        instance.IsNullDescriptorSupported() ? vk::ImageView{} : null_surface.ImageView();
    const vk::ImageView null_surface_storage_view =
        instance.IsNullDescriptorSupported() ? vk::ImageView{} : null_surface.StorageView();

    // Prepare texture and utility descriptor sets.
    for (u32 i = 0; i < 4; i++) {
        update_queue.AddImageSampler(texture_set, i, 0, null_surface_view, null_sampler.Handle());
    }

    const auto utility_set = pipeline_cache.Acquire(DescriptorHeapType::Utility);
    update_queue.AddStorageImage(utility_set, 0, null_surface_storage_view);
    update_queue.AddImageSampler(utility_set, 1, 0, null_surface_view, null_sampler.Handle());
    update_queue.Flush();
}

RasterizerVulkan::~RasterizerVulkan() {
    // (The render manager outlives this: a pass it ends from here on has nothing held)
    renderpass_cache.SetBeforePassEnds({});
}

void RasterizerVulkan::TickFrame() {
    CHECKED_GPU_SIDE("RasterizerVulkan::TickFrame");
    // The cache frees what the GPU is done with, going by how far its submissions got. That
    // is past anything the render thread still has to pass on, so there is nothing to wait
    // for here. With LibRetro the frontend owns the device and that progress is not known.
#ifdef HAVE_LIBRETRO
    scheduler.WaitWorker();
#endif
    res_cache.TickFrame();
    runtime.FreeRetired();
    ++frame_count;
    stand_in_cpu_vertices = 0;
    stand_in_cpu_worst_frame_ms = std::max(stand_in_cpu_worst_frame_ms, stand_in_cpu_frame_ms);
    stand_in_cpu_frame_ms = 0.0;
    if (stand_in &&
        (stand_in_draws | stand_in_not_ready | stand_in_not_known | stand_in_cpu_taken) != 0 &&
        frame_count - stand_in_logged_frame >= 30) {
        LOG_INFO(
            Render_Vulkan,
            "Stand-in fragment shader, frames {} to {}: {} draws drawn with it ({} of them "
            "batches with their vertices shaded on the CPU: {} draws, {} vertices, {:.1f} ms of "
            "shading, the longest draw {:.1f} ms, the most in a frame {:.1f} ms, {:.1f} ms of "
            "drawing, {} batches not drawn), {} left out with its pipeline not there either, {} "
            "left out that it does not know",
            stand_in_logged_frame, frame_count, stand_in_draws, stand_in_cpu_draws,
            stand_in_cpu_taken, stand_in_cpu_logged_vertices, stand_in_cpu_shading_ms,
            stand_in_cpu_longest_ms, stand_in_cpu_worst_frame_ms, stand_in_cpu_drawing_ms,
            stand_in_cpu_not_drawn, stand_in_not_ready, stand_in_not_known);
        stand_in_draws = 0;
        stand_in_cpu_draws = 0;
        stand_in_cpu_taken = 0;
        stand_in_cpu_logged_vertices = 0;
        stand_in_cpu_not_drawn = 0;
        stand_in_cpu_shading_ms = 0.0;
        stand_in_cpu_longest_ms = 0.0;
        stand_in_cpu_worst_frame_ms = 0.0;
        stand_in_cpu_drawing_ms = 0.0;
        stand_in_not_ready = 0;
        stand_in_not_known = 0;
        stand_in_logged_frame = frame_count;
    }
    if (stand_in && frame_count % 512 == 0) {
        stand_in->StoreDriverCacheWhenGrown();
    }
    in_place_data.OnFrame();
    if (watch_data) {
        MasterSemaphore* const semaphore = scheduler.GetMasterSemaphore();
        semaphore->Refresh();
        data_watch.OnFrame(semaphore->KnownGpuTick());
    }
}

void RasterizerVulkan::LoadDefaultDiskResources(
    const std::atomic_bool& stop_loading, const VideoCore::DiskResourceLoadCallback& callback) {

    u64 program_id;
    if (Core::System::GetInstance().GetAppLoader().ReadProgramId(program_id) !=
        Loader::ResultStatus::Success) {
        program_id = 0;
    }

    if (callback) {
        callback(VideoCore::LoadCallbackStage::Prepare, 0, 0, "");
    }

    pipeline_cache.SetAccurateMul(accurate_mul);
    if (pipeline_cache.LoadCacheCrashed(program_id)) {
        LOG_WARNING(Render_Vulkan,
                    "Last load of the shader cache of title_id={:016X} crashed, not loading it",
                    program_id);
    } else {
        pipeline_cache.SetProgramID(program_id);
        pipeline_cache.LoadCache(stop_loading, callback);
    }

    if (callback) {
        callback(VideoCore::LoadCallbackStage::Complete, 0, 0, "");
    }
}

void RasterizerVulkan::SyncDrawState() {
    SyncDrawUniforms();

    // SyncCullMode();
    pipeline_info.state.rasterization.cull_mode.Assign(regs.rasterizer.cull_mode);
    // If the framebuffer is flipped, request to also flip vulkan viewport
    const bool is_flipped = regs.framebuffer.framebuffer.IsFlipped();
    pipeline_info.state.rasterization.flip_viewport.Assign(is_flipped);
    // SyncBlendEnabled();
    pipeline_info.state.blending.blend_enable = regs.framebuffer.output_merger.alphablend_enable;
    // SyncBlendFuncs();
    pipeline_info.state.blending.color_blend_eq.Assign(
        regs.framebuffer.output_merger.alpha_blending.blend_equation_rgb);
    pipeline_info.state.blending.alpha_blend_eq.Assign(
        regs.framebuffer.output_merger.alpha_blending.blend_equation_a);
    pipeline_info.state.blending.src_color_blend_factor.Assign(
        regs.framebuffer.output_merger.alpha_blending.factor_source_rgb);
    pipeline_info.state.blending.dst_color_blend_factor.Assign(
        regs.framebuffer.output_merger.alpha_blending.factor_dest_rgb);
    pipeline_info.state.blending.src_alpha_blend_factor.Assign(
        regs.framebuffer.output_merger.alpha_blending.factor_source_a);
    pipeline_info.state.blending.dst_alpha_blend_factor.Assign(
        regs.framebuffer.output_merger.alpha_blending.factor_dest_a);
    // SyncBlendColor();
    const auto blend_color = PicaToVK::ColorRGBA8(regs.framebuffer.output_merger.blend_const.raw);
    if (fs_data.blend_color != blend_color) {
        fs_data.blend_color = blend_color;
        fs_data_dirty = true;
    }
    pipeline_info.dynamic_info.blend_color = regs.framebuffer.output_merger.blend_const.raw;
    // SyncLogicOp();
    // SyncColorWriteMask();
    pipeline_info.state.blending.logic_op = regs.framebuffer.output_merger.logic_op;

    const u32 color_mask = regs.framebuffer.framebuffer.allow_color_write != 0
                               ? (regs.framebuffer.output_merger.depth_color_mask >> 8) & 0xF
                               : 0;
    pipeline_info.state.blending.color_write_mask = color_mask;

    bool rgb_blend_emulation = false;
    bool alpha_blend_emulation = false;
    pipeline_cache.QueryBlendEmulation(regs, rgb_blend_emulation, alpha_blend_emulation);
    pipeline_info.state.blending.rgb_blend_emulation.Assign(rgb_blend_emulation);
    pipeline_info.state.blending.alpha_blend_emulation.Assign(alpha_blend_emulation);

    // SyncStencilTest();
    const auto& stencil_test = regs.framebuffer.output_merger.stencil_test;
    const bool test_enable = stencil_test.enable && regs.framebuffer.framebuffer.depth_format ==
                                                        Pica::FramebufferRegs::DepthFormat::D24S8;

    pipeline_info.state.depth_stencil.stencil_test_enable.Assign(test_enable);
    pipeline_info.state.depth_stencil.stencil_fail_op.Assign(stencil_test.action_stencil_fail);
    pipeline_info.state.depth_stencil.stencil_pass_op.Assign(stencil_test.action_depth_pass);
    pipeline_info.state.depth_stencil.stencil_depth_fail_op.Assign(stencil_test.action_depth_fail);
    pipeline_info.state.depth_stencil.stencil_compare_op.Assign(stencil_test.func);
    pipeline_info.dynamic_info.stencil_reference = stencil_test.reference_value;
    pipeline_info.dynamic_info.stencil_compare_mask = stencil_test.input_mask;
    // SyncStencilWriteMask();
    pipeline_info.dynamic_info.stencil_write_mask =
        (regs.framebuffer.framebuffer.allow_depth_stencil_write != 0)
            ? static_cast<u32>(regs.framebuffer.output_merger.stencil_test.write_mask)
            : 0;
    // SyncDepthTest();
    const bool test_enabled = regs.framebuffer.output_merger.depth_test_enable == 1 ||
                              regs.framebuffer.output_merger.depth_write_enable == 1;
    const auto compare_op = regs.framebuffer.output_merger.depth_test_enable == 1
                                ? regs.framebuffer.output_merger.depth_test_func.Value()
                                : Pica::FramebufferRegs::CompareFunc::Always;

    pipeline_info.state.depth_stencil.depth_test_enable.Assign(test_enabled);
    pipeline_info.state.depth_stencil.depth_compare_op.Assign(compare_op);
    // SyncDepthWriteMask();
    const bool write_enable = (regs.framebuffer.framebuffer.allow_depth_stencil_write != 0 &&
                               regs.framebuffer.output_merger.depth_write_enable);
    pipeline_info.state.depth_stencil.depth_write_enable.Assign(write_enable);
}

void RasterizerVulkan::SetupVertexArray(bool is_indexed) {
    const auto [vs_input_index_min, vs_input_index_max, vs_input_size] = vertex_info;
    auto [array_ptr, array_offset, invalidate] = stream_buffer.Map(vs_input_size, 16);

    /**
     * The Nintendo 3DS has 12 attribute loaders which are used to tell the GPU
     * how to interpret vertex data. The program firsts sets GPUREG_ATTR_BUF_BASE to the base
     * address containing the vertex array data. The data for each attribute loader (i) can be found
     * by adding GPUREG_ATTR_BUFi_OFFSET to the base address. Attribute loaders can be thought
     * as something analogous to Vulkan bindings. The user can store attributes in separate loaders
     * or interleave them in the same loader.
     **/
    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    const PAddr base_address = vertex_attributes.GetPhysicalBaseAddress(); // GPUREG_ATTR_BUF_BASE
    const u32 stride_alignment = instance.GetMinVertexStrideAlignment();

    VertexLayout& layout = pipeline_info.state.vertex_layout;
    layout.binding_count = 0;
    layout.attribute_count = 16;
    enable_attributes.fill(false);
    bindings_in_guest_memory = 0;
    if (watch_data) {
        data_watch.NoteDraw();
    }

    u32 buffer_offset = 0;
    for (const auto& loader : vertex_attributes.attribute_loaders) {
        if (loader.component_count == 0 || loader.byte_count == 0) {
            continue;
        }

        // Analyze the attribute loader by checking which attributes it provides
        u32 offset = 0;
        for (u32 comp = 0; comp < loader.component_count && comp < 12; comp++) {
            const u32 attribute_index = loader.GetComponent(comp);
            if (attribute_index >= 12) {
                // Attribute ids 12, to 15 signify 4, 8, 12 and 16-byte paddings respectively.
                offset = Common::AlignUp(offset, 4);
                offset += (attribute_index - 11) * 4;
                continue;
            }

            const u32 size = vertex_attributes.GetNumElements(attribute_index);
            if (size == 0) {
                continue;
            }

            offset =
                Common::AlignUp(offset, vertex_attributes.GetElementSizeInBytes(attribute_index));

            const u32 input_reg = regs.vs.GetRegisterForAttribute(attribute_index);
            const auto format = vertex_attributes.GetFormat(attribute_index);

            VertexAttribute& attribute = layout.attributes[input_reg];
            attribute.binding.Assign(layout.binding_count);
            attribute.location.Assign(input_reg);
            attribute.offset.Assign(offset);
            attribute.type.Assign(format);
            attribute.size.Assign(size);

            enable_attributes[input_reg] = true;
            offset += vertex_attributes.GetStride(attribute_index);
        }

        // Real PICA200 streams DrawArrays sequentially at the mapped attribute byte sum,
        // ignoring trailing loader.byte_count slack, while DrawElements steps by byte_count.
        const u32 stride =
            (!is_indexed && offset > 0) ? offset : static_cast<u32>(loader.byte_count);

        const PAddr data_addr =
            base_address + loader.data_offset + (vs_input_index_min * stride);
        const u32 vertex_num = vs_input_index_max - vs_input_index_min + 1;
        const u32 data_size = stride * vertex_num;
        memory.NoteGpuReference(data_addr, data_size, Memory::GpuReference::VertexData);
        res_cache.FlushRegion(data_addr, data_size);

        // A plain pointer: a reference would count the memory's users up and down, with
        // the bus locked, for every stream of every draw
        // (From the copy that came with the command, for a page the game keeps writing:
        // that is outside the emulated memory, and so not read in place below)
        const u8* src_ptr = memory.GpuRead(data_addr, data_size);
        u8* dst_ptr = array_ptr + buffer_offset;

        // Create the binding associated with this loader
        VertexBinding& binding = layout.bindings[layout.binding_count];
        binding.binding.Assign(layout.binding_count);
        binding.fixed.Assign(0);
        // Will be adjusted on pipeline build, to keep the info transferable.
        binding.byte_count.Assign(stride);

        // Align stride up if required by Vulkan implementation.
        const u32 aligned_stride = Common::AlignUp(stride, stride_alignment);
        const u32 tail_pad = (stride % 4 != 0) ? 4u : 0u;

        if (src_ptr == nullptr) {
            // Memory the game has not mapped (an array set up from stale state): zeros, not a
            // read through a null pointer
            std::memset(dst_ptr, 0, aligned_stride * vertex_num + tail_pad);
            binding_offsets[layout.binding_count++] = static_cast<u32>(array_offset + buffer_offset);
            buffer_offset += Common::AlignUp(aligned_stride * vertex_num + tail_pad, 4);
            continue;
        }

        // With the emulated memory a buffer of the host GPU, the data is used where the game
        // has it. Not if the device wants another stride than the game's, and not from an
        // address the copy below would not put it at either: one that is no multiple of four,
        // which a device may refuse for an attribute of that size.
        std::optional<u32> in_place;
        if (aligned_stride == stride && stride % 4 == 0) {
            in_place = guest_memory.Offset(src_ptr, data_size);
            // And only what the game leaves alone: the GPU reads it later than now
            if (in_place && (*in_place % 4 != 0 || !MayReadInPlace(data_addr, data_size))) {
                in_place.reset();
            }
        }
        if (watch_data) {
            data_watch.NoteUse(src_ptr, data_size, false, in_place.has_value(),
                               scheduler.CurrentTick());
        }
        if (in_place) {
            bindings_in_guest_memory |= static_cast<u16>(1u << layout.binding_count);
            binding_offsets[layout.binding_count++] = *in_place;
            continue;
        }

        if (aligned_stride == stride) {
            std::memcpy(dst_ptr, src_ptr, data_size);
        } else {
            for (std::size_t vertex = 0; vertex < vertex_num; vertex++) {
                std::memcpy(dst_ptr + vertex * aligned_stride, src_ptr + vertex * stride, stride);
            }
        }
        if (tail_pad != 0) {
            std::memset(dst_ptr + aligned_stride * vertex_num, 0, tail_pad);
        }

        // Keep track of the binding offsets so we can bind the vertex buffer later
        binding_offsets[layout.binding_count++] = static_cast<u32>(array_offset + buffer_offset);
        buffer_offset += Common::AlignUp(aligned_stride * vertex_num + tail_pad, 4);
    }

    stream_buffer.Commit(buffer_offset);

    // Assign the rest of the attributes to the last binding
    SetupFixedAttribs();
}

void RasterizerVulkan::SetupFixedAttribs() {
    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    VertexLayout& layout = pipeline_info.state.vertex_layout;

    auto [fixed_ptr, fixed_offset, _] = stream_buffer.Map(16 * sizeof(Common::Vec4f), 0);
    binding_offsets[layout.binding_count] = static_cast<u32>(fixed_offset);

    // Reserve the last binding for fixed and default attributes
    // Place the default attrib at offset zero for easy access
    static const Common::Vec4f default_attrib{0.f, 0.f, 0.f, 1.f};
    std::memcpy(fixed_ptr, default_attrib.AsArray(), sizeof(Common::Vec4f));

    // Find all fixed attributes and assign them to the last binding
    u32 offset = sizeof(Common::Vec4f);
    for (std::size_t i = 0; i < 16; i++) {
        if (vertex_attributes.IsDefaultAttribute(i)) {
            const u32 reg = regs.vs.GetRegisterForAttribute(i);
            if (!enable_attributes[reg]) {
                const auto& attr = pica.input_default_attributes[i];
                const std::array data = {attr.x.ToFloat32(), attr.y.ToFloat32(), attr.z.ToFloat32(),
                                         attr.w.ToFloat32()};

                const u32 data_size = sizeof(float) * static_cast<u32>(data.size());
                std::memcpy(fixed_ptr + offset, data.data(), data_size);

                VertexAttribute& attribute = layout.attributes[reg];
                attribute.binding.Assign(layout.binding_count);
                attribute.location.Assign(reg);
                attribute.offset.Assign(offset);
                attribute.type.Assign(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
                attribute.size.Assign(4);

                offset += data_size;
                enable_attributes[reg] = true;
            }
        }
    }

    // Loop one more time to find unused attributes and assign them to the default one
    // If the attribute is just disabled, shove the default attribute to avoid
    // errors if the shader ever decides to use it.
    for (u32 i = 0; i < 16; i++) {
        if (!enable_attributes[i]) {
            VertexAttribute& attribute = layout.attributes[i];
            attribute.binding.Assign(layout.binding_count);
            attribute.location.Assign(i);
            attribute.offset.Assign(0);
            attribute.type.Assign(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
            attribute.size.Assign(4);
        }
    }

    // Define the fixed+default binding
    VertexBinding& binding = layout.bindings[layout.binding_count];
    binding.binding.Assign(layout.binding_count++);
    binding.fixed.Assign(1);
    binding.byte_count.Assign(offset);

    stream_buffer.Commit(offset);
}

void RasterizerVulkan::LookUpDrawSite() {
    site = nullptr;
    site_matches = false;
    if (draw_sites.empty()) {
        draw_sites.resize(std::size_t{1} << DRAW_SITE_BITS);
    }
    const u64 shaping = ShapingHash();
    const u64 code_hash = pica.vs_setup.GetProgramCodeHash();
    const u64 swizzle_hash = pica.vs_setup.GetSwizzleDataHash();
    const void* const shader_cache = pipeline_cache.DiskCacheIdentity();
    const bool wide = pica.DrawsWide();
    const u32 light_zero_mask = Pica::LightColorZeroMask(regs.lighting);
    const u64 slot = (shaping ^ (code_hash * 0x9E3779B97F4A7C15ull) ^
                      (swizzle_hash * 0xC2B2AE3D27D4EB4Full) ^
                      (u64{light_zero_mask} * 0x94D049BB133111EBull)) *
                     0xD6E8FEB86659FD93ull;
    DrawSite& entry = draw_sites[slot >> (64 - DRAW_SITE_BITS)];
    site = &entry;

    if (entry.filled && entry.shaping == shaping && entry.vs_code_hash == code_hash &&
        entry.vs_swizzle_hash == swizzle_hash && entry.shader_cache == shader_cache &&
        entry.wide == wide && entry.light_zero_mask == light_zero_mask &&
        std::memcmp(&entry.user_config, &user_config, sizeof(user_config)) == 0) {
        site_matches = true;
        return;
    }
    entry = DrawSite{};
    entry.filled = true;
    entry.shaping = shaping;
    entry.vs_code_hash = code_hash;
    entry.vs_swizzle_hash = swizzle_hash;
    entry.shader_cache = shader_cache;
    entry.wide = wide;
    entry.light_zero_mask = light_zero_mask;
    entry.user_config = user_config;
}

bool RasterizerVulkan::SetupVertexShader() {
    MICROPROFILE_SCOPE(Vulkan_VS);
    vs_pending = false;
    if (site_matches && site->has_vs) {
        pipeline_cache.RestoreShader(ProgramType::VS, site->vs);
        vs_pending = PendingByTurn();
        return true;
    }
    // With shaders compiled in the background the source of a new vertex shader is written
    // there too. Until it is, the draw goes on to be put together (its fragment shader is asked
    // for meanwhile) and is then treated as one whose pipeline is not built: see
    // AccelerateDrawBatchInternal.
    using Use = PipelineCache::VertexShaderUse;
    const Use use = pipeline_cache.UseProgrammableVertexShader(
        regs, pica.vs_setup, pipeline_info.state.vertex_layout, pica.DrawsWide(), async_shaders);
    vs_pending = use == Use::Pending;
    const bool usable = use == Use::Usable;
    if (usable && site) {
        site->vs = pipeline_cache.ChosenFor(ProgramType::VS);
        site->has_vs = true;
    }
    if (vs_pending && WaitingDrawsLogged()) [[unlikely]] {
        const u16 bools = static_cast<u16>(regs.vs.bool_uniforms.Value());
        const u32 entry = regs.vs.main_offset;
        const auto reached = pica.vs_setup.GetReached(entry);
        LOG_INFO(Render_Vulkan,
                 "VS pending: frame {} program {:016X} of {} words, swizzle {:016X} of {} words, "
                 "entry {:03X}, bools {:04X} of which tested {:04X} with {:04X}, {} vertices; as "
                 "far as it is run: code {:016X}, descriptors {:016X}",
                 frame_count, pica.vs_setup.GetProgramCodeHash(),
                 pica.vs_setup.GetBiggestProgramSize(), pica.vs_setup.GetSwizzleDataHash(),
                 pica.vs_setup.GetBiggestSwizzleSize(), entry, bools, reached.tested_bools,
                 static_cast<u16>(bools & reached.tested_bools),
                 static_cast<u32>(regs.pipeline.num_vertices), reached.code_hash,
                 reached.swizzle_hash);
    }
    if (usable) {
        vs_pending = PendingByTurn();
    }
    return usable || vs_pending;
}

bool RasterizerVulkan::PendingByTurn() const {
    const u32 switches = Common::TraceMarkers::Experiments6();
    if ((switches & Common::TraceMarkers::VertexSourcesPendingByTurns) == 0) [[likely]] {
        return false;
    }
    if (frame_count % 64 >= 2) {
        return false;
    }
    const u32 vertices = regs.pipeline.num_vertices;
    const bool small = vertices <= 6;
    return ((switches & Common::TraceMarkers::PendingByTurnsSmallOnly) == 0 || small) &&
           ((switches & Common::TraceMarkers::PendingByTurnsLargeOnly) == 0 || !small) &&
           ((switches & Common::TraceMarkers::PendingByTurnsUpTo24) == 0 || vertices <= 24);
}

bool RasterizerVulkan::WaitingDrawsLogged() {
    static const bool wanted = [] {
        const auto value = Common::Diagnostics::Property("debug.azahar.left_out");
        return value && !value->empty() && *value != "0";
    }();
    return wanted;
}

void RasterizerVulkan::LogWaitingDraw(const char* waits_for, const char* outcome) {
    if (!WaitingDrawsLogged()) [[likely]] {
        return;
    }
    const auto& merger = regs.framebuffer.output_merger;
    LOG_INFO(Render_Vulkan,
             "Waiting draw: frame {} for {}: {} | {} vertices, target {:08X} {}x{}, blend {} "
             "({} {}), depth write {}, pipeline {:016X} fs {:016X}",
             frame_count, waits_for, outcome, static_cast<u32>(regs.pipeline.num_vertices),
             regs.framebuffer.framebuffer.GetColorBufferPhysicalAddress(),
             regs.framebuffer.framebuffer.GetWidth(), regs.framebuffer.framebuffer.GetHeight(),
             merger.alphablend_enable != 0 ? 1 : 0,
             static_cast<u32>(merger.alpha_blending.factor_source_rgb.Value()),
             static_cast<u32>(merger.alpha_blending.factor_dest_rgb.Value()),
             merger.depth_write_enable != 0 ? 1 : 0, pipeline_info.Hash(),
             pipeline_cache.ChosenFor(ProgramType::FS).hash);
}

bool RasterizerVulkan::SetupGeometryShader() {
    MICROPROFILE_SCOPE(Vulkan_GS);

    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::No) {
        LOG_ERROR(Render_Vulkan, "Accelerate draw doesn't support geometry shader");
        return false;
    }

    // Enable the quaternion fix-up geometry-shader only if we are actually doing per-fragment
    // lighting and care about proper quaternions. Otherwise just use standard vertex+fragment
    // shaders. We also don't need a geometry shader if the barycentric extension is supported,
    // but that will be decided later as the GS config needs to be cached anyways.
    if (regs.lighting.disable) {
        pipeline_cache.UseTrivialGeometryShader();
        return true;
    }

    if (site_matches && site->has_gs) {
        pipeline_cache.RestoreShader(ProgramType::GS, site->gs);
        return true;
    }
    const bool usable = pipeline_cache.UseFixedGeometryShader(regs);
    if (usable && site) {
        site->gs = pipeline_cache.ChosenFor(ProgramType::GS);
        site->has_gs = true;
    }
    return usable;
}

bool RasterizerVulkan::AccelerateDrawBatch(bool is_indexed) {
    return AccelerateDrawBatch(is_indexed, VideoCore::DrawHints{});
}

bool RasterizerVulkan::AccelerateDrawBatch(bool is_indexed, const VideoCore::DrawHints& hints) {
    if (hints.subpixel_all_culled) {
        CITRA_FRAME_DUMP("  vk draw culled: all flat 2D triangles miss 1x pixel centers");
        return true;
    }
    if (hints.texel_step_units != 0) {
        if (hints.native_blur_target) {
            NoteNativeBlurTarget(hints.texel_step_units);
        } else {
            NoteTexelSteppedUnits(hints.texel_step_units);
        }
    }
    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::No) {
        if (regs.pipeline.gs_config.mode != Pica::PipelineRegs::GSMode::Point) {
            return false;
        }
        if (regs.pipeline.triangle_topology != Pica::PipelineRegs::TriangleTopology::Shader) {
            return false;
        }
    }

    pipeline_info.state.rasterization.topology.Assign(regs.pipeline.triangle_topology);
    if (regs.pipeline.triangle_topology == TriangleTopology::Fan &&
        !instance.IsTriangleFanSupported()) {
        LOG_DEBUG(Render_Vulkan,
                  "Skipping accelerated draw with unsupported triangle fan topology");
        return false;
    }

    // Vertex data setup might involve scheduler flushes so perform it
    // early to avoid invalidating our state in the middle of the draw.
    LookUpDrawSite();

    // The range of the indices is worked out by reading them all. A draw in a state seen
    // before, whose indices were read in place then and have not been written since (the
    // cache's own writing back included: that ends their being read in place), has the range
    // it had.
    bool scan = true;
    if (is_indexed && site_matches && site->has_index_range) {
        const PAddr index_addr = regs.pipeline.vertex_attributes.GetPhysicalBaseAddress() +
                                 regs.pipeline.index_array.offset;
        const u32 index_size =
            regs.pipeline.num_vertices * (regs.pipeline.index_array.format != 0 ? 2 : 1);
        res_cache.FlushRegion(index_addr, index_size);
        if (site->index_generation == in_place_data.Generation()) {
            vertex_info = MakeVertexArrayInfo(site->index_min, site->index_max,
                                              instance.GetMinVertexStrideAlignment(), true);
            scan = false;
        }
    }
    if (scan) {
        reading_draw_data = true;
        vertex_info = AnalyzeVertexArray(is_indexed, instance.GetMinVertexStrideAlignment());
        reading_draw_data = false;
        if (site) {
            site->has_index_range = false;
            site->index_min = vertex_info.vs_input_index_min;
            site->index_max = vertex_info.vs_input_index_max;
        }
    }
    if (vertex_info.Invalid()) {
        // Do not draw anything if the vertex array is invalid.
        site = nullptr;
        site_matches = false;
        return true;
    }
    SetupVertexArray(is_indexed);

    if (!SetupVertexShader() || !SetupGeometryShader()) {
        site = nullptr;
        site_matches = false;
        return false;
    }

    const bool drawn = Draw(true, is_indexed, hints);
    site = nullptr;
    site_matches = false;
    return drawn;
}

bool RasterizerVulkan::AccelerateDrawBatchInternal(bool is_indexed, u64 culled_triangle_mask) {
    u32 draw_vertex_count = regs.pipeline.num_vertices;
    bool draw_indexed = is_indexed;
    s32 draw_vertex_offset = -static_cast<s32>(vertex_info.vs_input_index_min);
    if (culled_triangle_mask != 0) {
        draw_vertex_count = SetupFilteredIndexArray(is_indexed, culled_triangle_mask);
        if (draw_vertex_count == 0) {
            return true;
        }
        draw_indexed = true;
        if (!is_indexed) {
            draw_vertex_offset = 0;
        }
    } else if (is_indexed) {
        SetupIndexArray();
    }

    // With shaders compiled in the background a draw whose pipeline is not built yet is left
    // out, to turn up a frame or two later. Small draws used to wait instead, all of them,
    // since among them are the passes over the whole screen; now only those wait that would
    // be missed.
    const u32 vertices = regs.pipeline.num_vertices;
    if (vs_pending) {
        // A worker is still writing the source of the draw's vertex shader, so there is no
        // pipeline to ask for yet: left out for now like a draw whose pipeline is not built,
        // or, if it would be missed, shown with its vertices shaded on the CPU (the caller does
        // that when this fails)
        if (vertices > 6 || !SmallDrawMustShow(is_indexed)) {
            if (StandInOnCpu(vertices)) {
                LogWaitingDraw("its vertex source", "shaded on the CPU, not waited for");
                waiting_cpu_batch = true;
                return false;
            }
            LogWaitingDraw("its vertex source", "left out");
            left_out_draw = LeftOutDraw{2, pipeline_info.Hash(), frame_count};
            return true;
        }
        LOG_SHADER_TIMING("Small draw shown with its vertices shaded on the CPU");
        LogWaitingDraw("its vertex source", "small, shaded on the CPU and waited for");
        waiting_cpu_batch = true;
        return false;
    }
    GraphicsPipeline* pipeline = pipeline_cache.FindPipeline(pipeline_info, !async_shaders);
    const bool own_there = pipeline != nullptr;
    // Not built yet: drawn with the stand-in for its fragment shader, where that is asked for
    // and can be had at once
    PipelineInfo stand_in_info{};
    PipelineCache::Bindings stand_in_bindings{};
    PipelineCache::ChosenShader own_shader{};
    bool stood_in = false;
    const u32 not_ready_before = stand_in_not_ready;
    if (stand_in) {
        RefreshStandIn();
        const bool for_all =
            (Common::TraceMarkers::Experiments5() & Common::TraceMarkers::StandInForAll) != 0;
        if (!pipeline || for_all) {
            if (GraphicsPipeline* const other =
                    FindStandIn(stand_in_info, stand_in_bindings, own_shader)) {
                pipeline = other;
                stood_in = true;
            }
        }
    }
    if (!pipeline) {
        if (vertices > 6 || !SmallDrawMustShow(is_indexed)) {
            // (The stand-in's pipeline was not there either: its vertex stage is not built. The
            // draw was counted as left out for that, and is counted again where it is drawn.)
            if (StandInOnCpu(vertices)) {
                stand_in_not_ready = not_ready_before;
                LogWaitingDraw("its pipeline", "shaded on the CPU, not waited for");
                waiting_cpu_batch = true;
                return false;
            }
            LogWaitingDraw("its pipeline", "left out");
            left_out_draw = LeftOutDraw{1, pipeline_info.Hash(), frame_count};
            return true;
        }
        LogWaitingDraw("its pipeline", "small, shaded on the CPU and waited for");
        waiting_cpu_batch = true;
        // It has to be drawn now, but not with this pipeline: its vertex shader can take
        // the driver tens of milliseconds, and the render thread would stand still for
        // them. The caller shades the few vertices on the CPU when this fails and draws
        // them with the pass-through vertex shader, which is always there. What is left to
        // wait for is the fragment shader, a few milliseconds, if that is new as well. The
        // pipeline asked for here is built in the background for the frames to come.
        LOG_SHADER_TIMING("Small draw shown with its vertices shaded on the CPU");
        return false;
    }

    if (stood_in && !own_there) {
        LogWaitingDraw("its pipeline", "drawn with the stand-in");
    }

    HeldDraw draw{};
    draw.info = stood_in ? stand_in_info : pipeline_info;
    draw.pipeline = pipeline;
    draw.bindings = stood_in ? stand_in_bindings : pipeline_cache.CurrentBindings();
    draw.accelerated = true;
    draw.params = {
        .vertex_count = draw_vertex_count,
        .vertex_offset = draw_vertex_offset,
        .binding_count = pipeline_info.state.vertex_layout.binding_count,
        .bindings = binding_offsets,
        .in_guest_memory = bindings_in_guest_memory,
        .is_indexed = draw_indexed,
    };
    draw.index = index_binding;
    draw.reads_target = own_pixel != 0;
    KeepPassOpen();
    HoldOrRecord(draw);
    draw_recorded = true;
    if (stood_in) {
        pipeline_cache.RestoreShader(ProgramType::FS, own_shader);
    }
    return true;
}

void RasterizerVulkan::TellDrawReads() {
    if (draw_reads_known) {
        renderpass_cache.NoteDrawReads(
            std::span<const vk::Image>{draw_reads.data(), draw_reads.size()});
    }
}

void RasterizerVulkan::KeepPassOpen() {
    if (renderpass_cache.OpenFramebuffer() != 0 || !draw_framebuffer) {
        return;
    }
    TellDrawReads();
    // (With what is there: whatever the draw was going to overwrite at the pass's beginning,
    // the draws before it in the pass that has ended have drawn there since)
    renderpass_cache.BeginRendering(draw_framebuffer, draw_area, false, false);
    renderpass_cache.SetClearDeferral(false);
}

Common::Rectangle<u32> RasterizerVulkan::WrittenBy(bool accelerate, bool is_indexed,
                                                   const Common::Rectangle<u32>& draw_rect,
                                                   const VideoCore::ViewportInfo& viewport,
                                                   Common::ResolutionScale res_scale) {
    // A game that scales an image down step by step inside one target (the levels of a glow,
    // side by side) draws a small quad at each step that samples what the step before drew.
    // For each of them the target's second image is brought up to date where the target was
    // written since the last time: with every draw counted as writing all of the rectangle it
    // is confined to that was the whole screen each time, 25 times a frame in Metal Gear
    // Solid: Snake Eater 3D, more pixels copied than drawn.
    if (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::WholeAreaWritten) {
        return draw_rect;
    }
    // The box around the triangles, in the coordinates of the viewport
    Pica::PicaCore::DrawBox box{1.f, -1.f, 1.f, -1.f};
    if (accelerate) {
        if (!pica.SmallDrawBox(is_indexed, box)) {
            return draw_rect;
        }
    } else {
        // Shaded on the CPU, the vertices are here, of one draw or of several drawn together
        constexpr std::size_t MOST_VERTICES = 384;
        if (vertex_batch.empty() || vertex_batch.size() > MOST_VERTICES) {
            return draw_rect;
        }
        for (const HardwareVertex& vertex : vertex_batch) {
            const f32 w = vertex.position.w;
            const f32 x = vertex.position.x / w;
            const f32 y = vertex.position.y / w;
            if (!(w > 0.f) || !std::isfinite(x) || !std::isfinite(y)) {
                return draw_rect;
            }
            box.left = std::min(box.left, std::clamp(x, -1.f, 1.f));
            box.right = std::max(box.right, std::clamp(x, -1.f, 1.f));
            box.bottom = std::min(box.bottom, std::clamp(y, -1.f, 1.f));
            box.top = std::max(box.top, std::clamp(y, -1.f, 1.f));
        }
    }
    if (!(box.right >= box.left && box.top >= box.bottom)) {
        return draw_rect;
    }
    // The viewport of the host puts -1 at its x and y and 1 at the far side, as the console's
    // does. The host shades the vertices itself and may end up a fraction of a pixel away from
    // where they were found here: a pixel of the console on every side covers that.
    const auto along = [](f32 at, f32 start, f32 length) {
        return start + (at + 1.f) * 0.5f * length;
    };
    const s32 spare = static_cast<s32>(res_scale.RoundedUp()) + 1;
    const s32 x0 =
        static_cast<s32>(std::floor(along(box.left, viewport.x, viewport.width))) - spare;
    const s32 x1 =
        static_cast<s32>(std::ceil(along(box.right, viewport.x, viewport.width))) + spare;
    const s32 y0 =
        static_cast<s32>(std::floor(along(box.bottom, viewport.y, viewport.height))) - spare;
    const s32 y1 = static_cast<s32>(std::ceil(along(box.top, viewport.y, viewport.height))) + spare;

    const s32 rect_x0 = static_cast<s32>(std::min(draw_rect.left, draw_rect.right));
    const s32 rect_x1 = static_cast<s32>(std::max(draw_rect.left, draw_rect.right));
    const s32 rect_y0 = static_cast<s32>(std::min(draw_rect.bottom, draw_rect.top));
    const s32 rect_y1 = static_cast<s32>(std::max(draw_rect.bottom, draw_rect.top));
    const u32 left = static_cast<u32>(std::clamp(x0, rect_x0, rect_x1));
    const u32 right = static_cast<u32>(std::clamp(x1, rect_x0, rect_x1));
    const u32 bottom = static_cast<u32>(std::clamp(y0, rect_y0, rect_y1));
    const u32 top = static_cast<u32>(std::clamp(y1, rect_y0, rect_y1));
    if (right - left < draw_rect.GetWidth() || top - bottom < draw_rect.GetHeight()) {
        CITRA_FRAME_DUMP("  vk draw writes only {}x{} at {},{} of its rectangle", right - left,
                         top - bottom, left, bottom);
    }
    return Common::Rectangle<u32>{left, top, right, bottom};
}

void RasterizerVulkan::SetupIndexArray() {
    const bool index_u8 = regs.pipeline.index_array.format == 0;
    const bool native_u8 = index_u8 && instance.IsIndexTypeUint8Supported();
    const u32 index_buffer_size = regs.pipeline.num_vertices * (native_u8 ? 1 : 2);
    const vk::IndexType index_type = native_u8 ? vk::IndexType::eUint8EXT : vk::IndexType::eUint16;

    const PAddr index_addr =
        regs.pipeline.vertex_attributes.GetPhysicalBaseAddress() + regs.pipeline.index_array.offset;
    const u8* index_data =
        memory.GpuRead(index_addr, regs.pipeline.num_vertices * (index_u8 ? 1 : 2));
    memory.NoteGpuReference(index_addr, regs.pipeline.num_vertices * (index_u8 ? 1 : 2),
                            Memory::GpuReference::IndexData);

    // The indices as the game has them, if the device can read them there
    std::optional<u32> in_place;
    if (!index_u8 || native_u8) {
        in_place = guest_memory.Offset(index_data, index_buffer_size);
        if (in_place &&
            ((!index_u8 && *in_place % 2 != 0) || !MayReadInPlace(index_addr, index_buffer_size))) {
            in_place.reset();
        }
    }
    if (watch_data) {
        data_watch.NoteUse(index_data, regs.pipeline.num_vertices * (index_u8 ? 1 : 2), true,
                           in_place.has_value(), scheduler.CurrentTick());
    }
    // Read where they are, the indices cannot change without the watch hearing of it: from
    // here on the range that was worked out for this draw holds until it does
    if (site && !site->has_index_range) {
        site->has_index_range = in_place.has_value();
        site->index_generation = in_place_data.Generation();
    }
    if (in_place) {
        index_binding = {guest_memory.Handle(), *in_place, index_type};
        return;
    }

    auto [index_ptr, index_offset, _] = stream_buffer.Map(index_buffer_size, 2);

    if (index_u8 && !native_u8) {
        u16* index_ptr_u16 = reinterpret_cast<u16*>(index_ptr);
        for (u32 i = 0; i < regs.pipeline.num_vertices; i++) {
            index_ptr_u16[i] = index_data[i];
        }
    } else {
        std::memcpy(index_ptr, index_data, index_buffer_size);
    }

    stream_buffer.Commit(index_buffer_size);
    index_binding = {stream_buffer.Handle(), static_cast<u32>(index_offset), index_type};
}

u32 RasterizerVulkan::SetupFilteredIndexArray(bool is_indexed, u64 culled_triangle_mask) {
    const u32 num_triangles = regs.pipeline.num_vertices / 3;
    u32 kept_triangles = 0;
    for (u32 tri = 0; tri < num_triangles; ++tri) {
        if (((culled_triangle_mask >> tri) & 1) == 0) {
            kept_triangles++;
        }
    }
    if (kept_triangles == 0) {
        return 0;
    }

    const u32 kept_vertices = kept_triangles * 3;
    const u32 index_buffer_size = kept_vertices * sizeof(u16);
    auto [index_ptr, index_offset, _] = stream_buffer.Map(index_buffer_size, sizeof(u16));
    u16* out = reinterpret_cast<u16*>(index_ptr);

    if (is_indexed) {
        const bool index_u8 = regs.pipeline.index_array.format == 0;
        const u32 src_bytes = regs.pipeline.num_vertices * (index_u8 ? 1 : 2);
        const PAddr index_addr = regs.pipeline.vertex_attributes.GetPhysicalBaseAddress() +
                                 regs.pipeline.index_array.offset;
        const u8* index_data = memory.GpuRead(index_addr, src_bytes);
        memory.NoteGpuReference(index_addr, src_bytes, Memory::GpuReference::IndexData);
        const u16* index_data_16 = reinterpret_cast<const u16*>(index_data);
        for (u32 tri = 0; tri < num_triangles; ++tri) {
            if (((culled_triangle_mask >> tri) & 1) != 0) {
                continue;
            }
            const u32 base = tri * 3;
            for (u32 k = 0; k < 3; ++k) {
                *out++ = index_u8 ? static_cast<u16>(index_data[base + k]) : index_data_16[base + k];
            }
        }
    } else {
        const u32 base_offset = regs.pipeline.vertex_offset - vertex_info.vs_input_index_min;
        for (u32 tri = 0; tri < num_triangles; ++tri) {
            if (((culled_triangle_mask >> tri) & 1) != 0) {
                continue;
            }
            const u32 base = base_offset + tri * 3;
            for (u32 k = 0; k < 3; ++k) {
                *out++ = static_cast<u16>(base + k);
            }
        }
    }

    stream_buffer.Commit(index_buffer_size);
    index_binding = {stream_buffer.Handle(), static_cast<u32>(index_offset),
                     vk::IndexType::eUint16};
    CITRA_FRAME_DUMP("  vk sub-pixel flat cull: kept {}/{} triangles", kept_triangles,
                     num_triangles);
    return kept_vertices;
}

void RasterizerVulkan::DrawTriangles() {
    DrawTriangles(VideoCore::DrawHints{});
}

void RasterizerVulkan::DrawTriangles(const VideoCore::DrawHints& hints) {
    if (vertex_batch.empty()) {
        if (stand_in_cpu_draw) {
            // (Nothing of it was left to draw)
            EndStandInCpuShading();
            stand_in_cpu_draw = false;
        }
        if (waiting_cpu_batch && WaitingDrawsLogged()) [[unlikely]] {
            LOG_INFO(Render_Vulkan, "Waiting draws' triangles: frame {}, none left to draw",
                     frame_count);
        }
        waiting_cpu_batch = false;
        return;
    }

    pipeline_info.state.rasterization.topology.Assign(Pica::PipelineRegs::TriangleTopology::List);
    pipeline_info.state.vertex_layout = software_layout;

    pipeline_cache.UseTrivialVertexShader(pica.DrawsWide());
    pipeline_cache.UseTrivialGeometryShader();

    Draw(false, false, hints);
    stand_in_cpu_draw = false;
    waiting_cpu_batch = false;
}

void RasterizerVulkan::NoteTexelSteppedUnits(u32 units) {
    // The buffers such a filter reads are remembered where surfaces are made
    const auto textures = regs.texturing.GetTextures();
    for (u32 unit = 0; unit < textures.size(); unit++) {
        if (((units >> unit) & 1) != 0) {
            const auto& config = textures[unit].config;
            res_cache.NoteTexelStepped(config.GetPhysicalAddress(), config.width, config.height);
        }
    }
}

void RasterizerVulkan::NoteNativeBlurTarget(u32 units) {
    const auto& fb = regs.framebuffer.framebuffer;
    const PAddr dst_addr = fb.GetColorBufferPhysicalAddress();
    const u32 dst_w = fb.GetWidth();
    const u32 dst_h = fb.GetHeight();
    const auto textures = regs.texturing.GetTextures();
    for (u32 unit = 0; unit < textures.size(); unit++) {
        if (((units >> unit) & 1) != 0) {
            const auto& config = textures[unit].config;
            res_cache.NoteNativeBlurTarget(config.GetPhysicalAddress(), config.width, config.height,
                                           dst_addr, dst_w, dst_h);
        }
    }
}

bool RasterizerVulkan::WantsDepthResets(bool stencil_too) const {
    return stencil_too || stencil_tested_frame == 0 ||
           frame_count - stencil_tested_frame > STENCIL_FORGOTTEN_AFTER;
}

bool RasterizerVulkan::Draw(bool accelerate, bool is_indexed, const VideoCore::DrawHints& hints) {
    CHECKED_GPU_SIDE("RasterizerVulkan::Draw");
    MICROPROFILE_SCOPE(Vulkan_Drawing);
    SyncDrawState();

    const bool shadow_rendering = regs.framebuffer.IsShadowRendering();
    const bool has_stencil = regs.framebuffer.HasStencil();
    if (has_stencil && regs.framebuffer.output_merger.stencil_test.enable) {
        stencil_tested_frame = frame_count;
    }

    const bool write_color_fb = shadow_rendering || pipeline_info.GetFinalColorWriteMask(instance);
    const bool write_depth_fb = pipeline_info.IsDepthWriteEnabled();
    const bool needs_color_fb =
        regs.framebuffer.framebuffer.GetColorBufferPhysicalAddress() != 0 && write_color_fb;
    const bool needs_depth_fb =
        !shadow_rendering && regs.framebuffer.framebuffer.GetDepthBufferPhysicalAddress() != 0 &&
        (write_depth_fb || regs.framebuffer.output_merger.depth_test_enable != 0 ||
         (has_stencil && pipeline_info.state.depth_stencil.stencil_test_enable));

    // Games alternate between draws that only touch depth and draws that touch colour (depth
    // pre-passes, occluders for glows, 2D layers). Selecting a different attachment set for each
    // would end the render pass every time, which on tile-based GPUs means storing and reloading
    // the whole target. So an attachment stays bound for as long as consecutive draws render to
    // the same guest target; the write masks and depth state already keep it untouched.
    const auto& fb_regs = regs.framebuffer.framebuffer;
    const BoundTarget target{
        .color_addr = fb_regs.GetColorBufferPhysicalAddress(),
        .depth_addr = fb_regs.GetDepthBufferPhysicalAddress(),
        .width = fb_regs.GetWidth(),
        .height = fb_regs.GetHeight(),
        .color_format = static_cast<u32>(fb_regs.color_format.Value()),
        .depth_format = static_cast<u32>(fb_regs.depth_format.Value()),
    };
    const bool same_target =
        bound_target.valid && !shadow_rendering && bound_target.color_addr == target.color_addr &&
        bound_target.depth_addr == target.depth_addr && bound_target.width == target.width &&
        bound_target.height == target.height && bound_target.color_format == target.color_format &&
        bound_target.depth_format == target.depth_format;
    const bool using_color_fb = needs_color_fb || (same_target && bound_target.color);
    const bool using_depth_fb = needs_depth_fb || (same_target && bound_target.depth);
    if (!same_target || target_use_frame != frame_count) {
        TargetUse& use = target_use[target.color_addr != 0 ? target.color_addr : target.depth_addr];
        if (use.last != frame_count) {
            use.before = use.last;
            use.last = frame_count;
        }
        // Drawn to a few frames ago too: a game at 20 frames a second draws every third
        target_redrawn = use.before != 0 && frame_count - use.before <= 4;
        target_use_frame = frame_count;
    }
    bound_target = target;
    bound_target.color = using_color_fb;
    bound_target.depth = using_depth_fb;
    bound_target.valid = !shadow_rendering;

    // Getting the target ready brings to it what the game filled its memory with. That is
    // held back until the render pass begins, which can then clear instead of load.
    renderpass_cache.SetClearDeferral(true);
    // A draw that replaces depth and stencil in all of its viewport needs nothing of what the
    // depth buffer held there, which can be costly to bring (RasterizerCache::ValidateSurface)
    const bool depth_overwritten =
        hints.overwrites_depth && write_depth_fb && !shadow_rendering &&
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::LoadOverwrittenDepth) == 0;
    // The same goes for a backdrop: a mesh drawn with the depth test at always, which gives
    // every pixel of its viewport a new depth, and a new stencil or one the game does not
    // test. A game that draws its bloom and its bottom screen into the memory of its depth
    // buffer and begins each eye with such a backdrop had those pictures read back from the
    // GPU for depth at the start of every frame, each read waiting for the GPU to be done with
    // the frame before: the GPU's time and the emulation's came one after the other (Batman:
    // Arkham Origins Blackgate at 7x on an Adreno 722: a frame in 40 ms with the GPU at work
    // for 30 of them). Its triangles are known to cover the middle of every pixel, not every
    // pixel of the host's, so what is said of it ends here: the pass loads the depth image as
    // it is, and the pixels of the host the backdrop leaves at the viewport's edge keep the
    // depth the image had, as those beside a viewport narrower than its target do.
    const bool depth_values_reset =
        !depth_overwritten && hints.resets_depth && write_depth_fb && !shadow_rendering &&
        (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::LoadOverwrittenDepth) == 0;
    if (depth_values_reset && !depth_reset_told) {
        depth_reset_told = true;
        LOG_INFO(Render_Vulkan,
                 "A backdrop of {} vertices resets the depth of its viewport: what the depth "
                 "buffer at {:08X} held there is not brought to it",
                 static_cast<u32>(regs.pipeline.num_vertices), target.depth_addr);
    }
    // (Whatever of that ends the pass that is open: this draw goes on where that pass was.
    // And whatever it ends that had this draw's depth buffer leaves it for this draw.)
    renderpass_cache.NoteDrawGetsReady(same_target, shadow_rendering ? 0 : target.depth_addr,
                                       depth_overwritten);
    // And a draw that replaces the colour in all of its viewport needs nothing of what the
    // colour buffer held there, unless it reads the buffer it goes into: a texture unit that
    // takes its memory (a filter over the picture, done in place) reads it before it is
    // written. What the cache makes of that: GetFramebufferSurfaces.
    const u32 sampled_units = Pica::TextureUsagePolicy::SampledUnits(regs);
    const bool color_overwritten = hints.overwrites_color && needs_color_fb &&
                                   !shadow_rendering && [&] {
        if (sampled_units == 0) {
            return true;
        }
        const auto textures = regs.texturing.GetTextures();
        using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
        if (((sampled_units & 1u) != 0) && (textures[0].config.type == TextureType::ShadowCube ||
                                            textures[0].config.type == TextureType::TextureCube)) {
            return false;
        }
        // (At the most four bytes a pixel, of the buffer and of a texture)
        const u64 begin = target.color_addr;
        const u64 end = begin + u64{target.width} * target.height * 4;
        for (u32 unit = 0; unit < textures.size(); ++unit) {
            if (((sampled_units >> unit) & 1u) == 0) {
                continue;
            }
            const auto& texture = textures[unit];
            const u64 first = texture.config.GetPhysicalAddress();
            const u64 bytes = static_cast<u64>(texture.config.width.Value()) *
                              static_cast<u64>(texture.config.height.Value()) * 4;
            if (first < end && first + bytes > begin) {
                return false;
            }
        }
        return true;
    }();
    auto fb_helper = res_cache.GetFramebufferSurfaces(using_color_fb, using_depth_fb,
                                                      depth_overwritten || depth_values_reset,
                                                      color_overwritten);
    // A draw that only tests depth leaves the depth buffer as it was: it is not written, and
    // other surfaces of the same memory keep what they hold. (Dragon Quest VIII tests its
    // scene's depth, a buffer of 512x400, through a target of 512x512 at the same address
    // and then goes on with the scene: counted as written, the depth went back into the
    // scene's own image by a copy of all of it, every frame.)
    fb_helper.SetWrittenAttachments(needs_color_fb, needs_depth_fb && write_depth_fb);
    const Framebuffer* framebuffer = fb_helper.Framebuffer();
    if (!framebuffer->Handle()) {
        renderpass_cache.SetClearDeferral(false);
        return true;
    }

    const auto draw_rect = fb_helper.DrawRect();
    draw_framebuffer = framebuffer;
    draw_area = draw_rect;
    if (draw_rect.GetArea() == 0) {
        renderpass_cache.SetClearDeferral(false);
        return true;
    }

    // A draw that begins a render pass by filling all it covers with one depth and stencil, and
    // one colour or none: the quad a game clears its scene's target with before the scene
    // (Monster Hunter 4 Ultimate). Done as the clears the pass begins with (DrawAsDepthClear):
    // a GPU that renders in tiles then has the depth from the start, to cull hidden geometry
    // with, and does not draw the quad.
    if (hints.overwrites_depth && hints.vertex_depth && write_depth_fb && needs_depth_fb &&
        !shadow_rendering && framebuffer->Samples() == 1 && framebuffer->color_level == 0 &&
        framebuffer->depth_level == 0 && framebuffer->depth_id &&
        framebuffer->Format(SurfaceType::Depth) != VideoCore::PixelFormat::Invalid &&
        renderpass_cache.OpenFramebuffer() !=
            reinterpret_cast<uintptr_t>(static_cast<VkFramebuffer>(framebuffer->Handle()))) {
        using CompareFunc = Pica::FramebufferRegs::CompareFunc;
        const auto& merger = regs.framebuffer.output_merger;
        const auto& stencil = merger.stencil_test;
        // Every fragment of the draw is written: no test or scissor leaves any out
        const bool writes_all =
            merger.fragment_operation_mode ==
                Pica::FramebufferRegs::FragmentOperationMode::Default &&
            (!merger.alpha_test.enable || merger.alpha_test.func == CompareFunc::Always) &&
            (!merger.depth_test_enable || merger.depth_test_func == CompareFunc::Always) &&
            regs.rasterizer.scissor_test.mode != Pica::RasterizerRegs::ScissorMode::Exclude;
        // The stencil it leaves: the reference, where every fragment replaces all of its bits
        std::optional<u8> stencil_value;
        if (!has_stencil) {
            stencil_value = u8{0};
        } else if (stencil.enable && stencil.func == CompareFunc::Always &&
                   stencil.action_depth_pass == Pica::FramebufferRegs::StencilAction::Replace &&
                   stencil.write_mask == 0xFF) {
            stencil_value = static_cast<u8>(stencil.reference_value.Value());
        }
        // The colour it leaves: one colour, or none written
        std::optional<std::array<u8, 4>> colour;
        bool colour_known = !needs_color_fb;
        if (needs_color_fb && hints.overwrites_color &&
            framebuffer->Format(SurfaceType::Color) != VideoCore::PixelFormat::Invalid) {
            colour = ConstantDrawColour(regs, hints.vertex_colour, nullptr, true);
            colour_known = colour.has_value();
        }
        if (writes_all && stencil_value && colour_known) {
            Common::Rectangle<s32> area{static_cast<s32>(draw_rect.left),
                                        static_cast<s32>(draw_rect.top),
                                        static_cast<s32>(draw_rect.right),
                                        static_cast<s32>(draw_rect.bottom)};
            if (regs.rasterizer.scissor_test.mode == Pica::RasterizerRegs::ScissorMode::Include) {
                const auto scissor = fb_helper.Scissor();
                area.left = std::max(area.left, scissor.left);
                area.bottom = std::max(area.bottom, scissor.bottom);
                area.right = std::min(area.right, scissor.right);
                area.top = std::min(area.top, scissor.top);
            }
            if (area.right > area.left && area.top > area.bottom) {
                if (colour && framebuffer->color_id) {
                    // All of the colour there is replaced: a target whose picture waits to be
                    // copied out leaves its image to that copy and goes on in another
                    // (Surface::HandOver), before anything of the clear is recorded
                    runtime.NoteAreaOverwritten(
                        res_cache.GetSurface(framebuffer->color_id),
                        Common::Rectangle<u32>{
                            static_cast<u32>(area.left), static_cast<u32>(area.top),
                            static_cast<u32>(area.right), static_cast<u32>(area.bottom)});
                    framebuffer = fb_helper.Refresh();
                    draw_framebuffer = framebuffer;
                }
                if (DrawAsDepthClear(framebuffer, area, *hints.vertex_depth, *stencil_value,
                                     colour)) {
                    renderpass_cache.SetClearDeferral(false);
                    return true;
                }
            }
        }
    }

    // A draw that fills all it covers with one colour that the registers tell is a clear: a
    // quad most games clear a target with. The clear writes the same bytes without the draw's
    // shader, pipeline and textures (ConstantDrawColour says when that holds).
    if (hints.overwrites_color && needs_color_fb && !shadow_rendering &&
        framebuffer->Samples() == 1 && framebuffer->color_level == 0 &&
        framebuffer->Format(SurfaceType::Color) != VideoCore::PixelFormat::Invalid) {
        u32 why = 0;
        const auto colour = ConstantDrawColour(regs, hints.vertex_colour, &why);
        Common::Hitches::NoteFullAreaDraw(why);
        if (colour) {
            Common::Rectangle<s32> area{static_cast<s32>(draw_rect.left),
                                        static_cast<s32>(draw_rect.top),
                                        static_cast<s32>(draw_rect.right),
                                        static_cast<s32>(draw_rect.bottom)};
            if (regs.rasterizer.scissor_test.mode == Pica::RasterizerRegs::ScissorMode::Include) {
                const auto scissor = fb_helper.Scissor();
                area.left = std::max(area.left, scissor.left);
                area.bottom = std::max(area.bottom, scissor.bottom);
                area.right = std::min(area.right, scissor.right);
                area.top = std::min(area.top, scissor.top);
            }
            if (area.right > area.left && area.top > area.bottom) {
                if (framebuffer->color_id) {
                    Surface& color_target = res_cache.GetSurface(framebuffer->color_id);
                    const Common::Rectangle<u32> cleared{
                        static_cast<u32>(area.left), static_cast<u32>(area.top),
                        static_cast<u32>(area.right), static_cast<u32>(area.bottom)};
                    // (As above; and what still waits to be read from the target is read before
                    // the clear, which nothing said of this way of clearing)
                    runtime.NoteAreaOverwritten(color_target, cleared);
                    color_target.NoteWritten(cleared);
                    framebuffer = fb_helper.Refresh();
                    draw_framebuffer = framebuffer;
                }
                DrawAsClear(framebuffer, draw_rect, area, *colour);
                renderpass_cache.SetClearDeferral(false);
                return true;
            }
        }
    }

    // A draw tests and writes its depth target without asking the surface for its image: what
    // waits to be put there (a list's depth put back, TextureRuntime::CopyWhenUsed) goes there
    // first
    if (framebuffer->depth_id && runtime.HasPendingBlits()) [[unlikely]] {
        runtime.CarryOutBlitsInto(res_cache.GetSurface(framebuffer->depth_id).SerialIfAny());
    }

    // A draw that takes its colour target as a texture, at the pixel each fragment is written
    // to: a filter over the picture done in place (Monster Hunter 4 Ultimate runs three of them
    // a frame over the target both its screens are drawn into). Its shader reads the pixel
    // from the framebuffer, which a GPU that renders in tiles has at hand, and the draw stays
    // in the pass with what was drawn before it and what comes after. Otherwise the target
    // has to be in a second image for the draw to sample the first: the pass ends and is
    // stored, what the draw does not cover is copied across, and the next pass loads again.
    // The target is drawn as one that is read like this from here on (its passes have the
    // colour attachment as an input, and the pipelines of all draws into it are made for such
    // passes), until no draw has done so for a while. Off with `debug.azahar.experiment5`
    // 262144.
    // Not where the second image costs nothing: a draw that overwrites all of its area in a
    // target of which nothing else has changed since the draw before it of this kind (Kid
    // Icarus: Uprising runs one such filter a frame, as the first draw of its pass). The
    // target then changes places with its second image, nothing is copied, and no pass has
    // to read what it writes, which is not free everywhere: a GPU without coherent caches for
    // its framebuffer compression (an Adreno 6xx) draws the primitives of a reading draw one
    // at a time when it renders direct, and Mesa's driver for it renders every pass of such
    // a target in tiles instead (that game at 7x on an Adreno 650: 12.7 ms of GPU a VBlank
    // read in place against 11.3 with the second image; Monster Hunter 4 Ultimate, whose
    // filters leave parts of the target to copy, 14.3 against 15.2). So a target is read in
    // place once changing places has had to copy at three of its last eight times
    // (Surface::SwapsCost).
    // And never where the driver draws such a pass one primitive at a time whatever is drawn in
    // it, which the app's own driver says of itself where it renders every pass direct on such
    // a GPU (Instance::OwnPixelReadsByPrimitive; Monster Hunter 4 Ultimate at 7x on an Adreno
    // 650 with that driver: 28 to 36 ms of GPU a VBlank read in place, 13 to 14 with the
    // second image).
    u32 own_pixel_units = 0;
    if (framebuffer->color_id && !shadow_rendering) {
        Surface& color_target = res_cache.GetSurface(framebuffer->color_id);
        const u32 frame = static_cast<u32>(frame_count);
        const bool reads_own =
            hints.own_pixel_units != 0 && write_color_fb && framebuffer->Samples() == 1 &&
            framebuffer->color_level == 0 && !instance.OwnPixelReadsByPrimitive();
        // (As SyncTextureUnits takes the second image)
        const bool second_image_does =
            reads_own && !color_target.read_in_place && hints.overwrites_color &&
            !pipeline_info.state.blending.rgb_blend_emulation &&
            !pipeline_info.state.blending.alpha_blend_emulation &&
            color_target.CanSwapForOverwrite() && !color_target.SwapsCost();
        if (reads_own && !second_image_does && color_target.MakeReadInPlace()) {
            if (!color_target.read_in_place) {
                LOG_INFO(Render_Vulkan,
                         "Target {:08X} is read by draws into it at their own pixels: from the "
                         "framebuffer from here on",
                         color_target.addr);
            }
            color_target.read_in_place = true;
            color_target.read_in_place_frame = frame;
            own_pixel_units = hints.own_pixel_units;
        } else if (color_target.read_in_place &&
                   frame - color_target.read_in_place_frame > READ_IN_PLACE_FRAMES) {
            color_target.read_in_place = false;
        }
        // (For the target as it is now: other images, or passes of the other kind)
        framebuffer = fb_helper.Refresh();
        draw_framebuffer = framebuffer;
    }

    pipeline_info.state.attachments.color = framebuffer->Format(SurfaceType::Color);
    pipeline_info.state.attachments.depth = framebuffer->Format(SurfaceType::Depth);
    pipeline_info.state.attachments.sample_count = framebuffer->Samples();
    pipeline_info.state.attachments.color_input =
        framebuffer->color_input && framebuffer->Samples() == 1 &&
                framebuffer->Format(SurfaceType::Color) != VideoCore::PixelFormat::Invalid
            ? 1
            : 0;

    // Update scissor uniforms
    const auto [scissor_x1, scissor_y2, scissor_x2, scissor_y1] = fb_helper.Scissor();
    if (fs_data.scissor_x1 != scissor_x1 || fs_data.scissor_x2 != scissor_x2 ||
        fs_data.scissor_y1 != scissor_y1 || fs_data.scissor_y2 != scissor_y2) {

        fs_data.scissor_x1 = scissor_x1;
        fs_data.scissor_x2 = scissor_x2;
        fs_data.scissor_y1 = scissor_y1;
        fs_data.scissor_y2 = scissor_y2;
        fs_data_dirty = true;
    }

    // Sync and bind the texture surfaces
    bool overwrites_color = hints.overwrites_color && write_color_fb && !shadow_rendering;
    const bool overwrites_depth = hints.overwrites_depth && write_depth_fb && !shadow_rendering;
    SyncTextureUnits(framebuffer, draw_rect, overwrites_color, own_pixel_units, hints.texel_bounds);
    framebuffer = fb_helper.Refresh();
    draw_framebuffer = framebuffer;
    if (own_pixel != 0) {
        // (What it overwrites it reads first: a pass that begins with it loads the colour)
        overwrites_color = false;
    }
    SyncUtilityTextures(framebuffer);
    if (Common::Hitches::IsEnabled() && !regs.lighting.disable) [[unlikely]] {
        // Lights that add no colour, to see what leaving their lookups out would come to
        const u32 lights = regs.lighting.max_light_index + 1;
        u32 colourless = 0;
        for (u32 n = 0; n < lights; n++) {
            const auto& light = regs.lighting.light[regs.lighting.light_enable.GetNum(n)];
            const auto none = [](const Pica::LightingRegs::LightColor& colour) {
                return colour.r == 0 && colour.g == 0 && colour.b == 0;
            };
            if (none(light.ambient) && none(light.diffuse) && none(light.specular_0) &&
                none(light.specular_1)) {
                colourless++;
            }
        }
        Common::Hitches::NoteLitDraw(lights, colourless);
    }

    // Sync and bind the shader. With Z-buffering the viewport applies the PICA depth range, so
    // the shader does not write depth and the host GPU can reject hidden fragments early.
    const auto depth_range = Pica::Shader::GetViewportDepthRange(regs.rasterizer);
    // A scissor that keeps the inside of a rectangle is done with the scissor of the draw
    const bool host_scissor =
        regs.rasterizer.scissor_test.mode == Pica::RasterizerRegs::ScissorMode::Include;
    // A draw that writes no colour (a stencil mask, depth-only geometry) still has the scene's
    // lighting and combiner state set. Unless the alpha test can drop fragments by it, or the
    // shader writes a shadow map itself, what that state computes goes nowhere: such a draw
    // gets a shader without it. A GPU that cannot leave an unused fragment shader out runs it
    // for every pixel otherwise (an Adreno 6xx does: 1.9 ms for one mask of 1.2 million pixels
    // in Luigi's Mansion: Dark Moon at 5x).
    const auto& alpha_test = regs.framebuffer.output_merger.alpha_test;
    const bool color_unused =
        !write_color_fb && !shadow_rendering &&
        (alpha_test.enable == 0 || alpha_test.func == Pica::FramebufferRegs::CompareFunc::Always);
    // The lighting tables first: those that hold 0 or 1 throughout are put in the shader
    SyncAndUploadLUTsLF();
    const bool fold_tables = !regs.lighting.disable;
    const u64 flat_tables =
        fold_tables ? u64{lut_flat_zero} | (u64{lut_flat_one} << 32) : u64{0};
    stand_in_draw = StandInDraw{
        .depth_from_viewport = depth_range.has_value(),
        .host_scissor = host_scissor,
        .color_unused = color_unused,
        .rows_from_top = rows_from_top,
        .own_pixel = own_pixel,
        .flat_tables = flat_tables,
    };
    if (site_matches && site->has_fs && site->fs_depth_from_viewport == depth_range.has_value() &&
        site->fs_host_scissor == host_scissor && site->fs_color_unused == color_unused &&
        site->fs_rows_from_top == rows_from_top && site->fs_own_pixel == own_pixel &&
        site->fs_flat_tables == flat_tables) {
        pipeline_cache.RestoreShader(ProgramType::FS, site->fs);
    } else {
        pipeline_cache.UseFragmentShader(regs, user_config, depth_range.has_value(), host_scissor,
                                         color_unused, rows_from_top,
                                         static_cast<u32>(flat_tables),
                                         static_cast<u32>(flat_tables >> 32), own_pixel);
        if (site) {
            site->fs = pipeline_cache.ChosenFor(ProgramType::FS);
            site->has_fs = true;
            site->fs_depth_from_viewport = depth_range.has_value();
            site->fs_host_scissor = host_scissor;
            site->fs_color_unused = color_unused;
            site->fs_rows_from_top = static_cast<u8>(rows_from_top);
            site->fs_own_pixel = static_cast<u8>(own_pixel);
            site->fs_flat_tables = flat_tables;
        }
    }
    pipeline_info.dynamic_info.depth_min = depth_range ? depth_range->min_depth : 0.f;
    pipeline_info.dynamic_info.depth_max = depth_range ? depth_range->max_depth : 1.f;
    if (Common::Hitches::IsEnabled()) [[unlikely]] {
        // Measuring: what differs in the key of the fragment shader where it changes
        const u64 fs_hash = pipeline_cache.ChosenFor(ProgramType::FS).hash;
        if (fs_hash != census_fs_hash) {
            census_fs_hash = fs_hash;
            Pica::Shader::FSConfig fs{regs};
            fs.lighting.FoldFlatTables(static_cast<u32>(flat_tables),
                                       static_cast<u32>(flat_tables >> 32));
            fs.framebuffer.depth_from_viewport.Assign(depth_range.has_value());
            fs.texture.rows_from_top.Assign(rows_from_top);
            fs.texture.own_pixel.Assign(own_pixel);
            if (host_scissor && fs.framebuffer.scissor_test_mode ==
                                    Pica::RasterizerRegs::ScissorMode::Include) {
                fs.framebuffer.scissor_test_mode.Assign(
                    Pica::RasterizerRegs::ScissorMode::Disabled);
            }
            if (color_unused) {
                fs.KeepDepthOnly();
            }
            NoteFragmentShaderChange(fs);
        }
    }

    // Snap squeezed 16:9 flat-2D Y coordinates to whole host pixel boundaries so integer guest
    // quad edges cannot land on Vulkan half-integer pixel centers (N + 0.5).
    const auto draw_viewport = fb_helper.Viewport();
    const f32 flat_snap = Pica::WideScreenPolicy::FlatSnapHalfHeight(
        pica.GetWideScales(), draw_viewport.y, draw_viewport.height);
    if (vs_data.wide.w != flat_snap) {
        vs_data.wide.w = flat_snap;
        vs_data_dirty = true;
    }

    // Sync the LUTs within the texture buffer
    SyncAndUploadLUTs();
    UploadUniforms(accelerate);
    if (!regs.lighting.disable) {
        CountLightingLookups(static_cast<u64>(draw_rect.GetWidth()) * draw_rect.GetHeight());
    }

    // Begin rendering
    CITRA_FRAME_DUMP("  vk draw rect {},{} {}x{}", draw_rect.left, draw_rect.bottom,
                     draw_rect.GetWidth(), draw_rect.GetHeight());
#ifdef CITRA_ENABLE_TRACE_MARKERS
    if (VideoCore::FrameStateDump::IsActive() && !regs.lighting.disable) {
        // What the lighting tables of this draw hold: the range of their values, and whether
        // they are flat (one value, no slope), in which case a lookup tells nothing
        const auto describe = [&](std::string_view name, u32 index) {
            const auto& lut = pica.lighting.luts[index];
            f32 low = 1.f, high = 0.f;
            bool flat = true;
            for (const auto& entry : lut) {
                low = std::min(low, entry.ToFloat());
                high = std::max(high, entry.ToFloat());
                flat = flat && entry.DiffToFloat() == 0.f;
            }
            flat = flat && low == high;
            return fmt::format(" {}={:.3f}..{:.3f}{}", name, low, high, flat ? " flat" : "");
        };
        std::string text = "  luts:";
        text += describe("D0", 0) + describe("D1", 1) + describe("FR", 3) + describe("RB", 4) +
                describe("RG", 5) + describe("RR", 6);
        for (u32 i = 0; i <= regs.lighting.max_light_index; i++) {
            const u32 num = regs.lighting.light_enable.GetNum(i);
            text += describe(fmt::format("SP{}", num), 8 + num);
            text += describe(fmt::format("DA{}", num), 16 + num);
        }
        CITRA_FRAME_DUMP("{}", text);
    }
#endif
    if (framebuffer->color_id) {
        // Where the colour target is written: its second image is kept up with it only there
        Surface& color_target = res_cache.GetSurface(framebuffer->color_id);
        if (shadow_rendering) {
            color_target.NoteAllWritten();
        } else if (color_target.TracksWritten()) {
            color_target.NoteWritten(WrittenBy(accelerate, is_indexed, draw_rect,
                                               fb_helper.Viewport(), color_target.GetResScale()));
        } else {
            color_target.NoteWritten(draw_rect);
        }
    }
    // The draw is confined to that rectangle. If it overwrites all of it and a render pass
    // begins with it, there is nothing in the rectangle for the pass to load.
    TellDrawReads();
    {
        // Whether the draw's outcome depends on what its depth and stencil buffer holds: a
        // depth test that can fail, or a stencil test. (One that always passes only writes.)
        using CompareFunc = Pica::FramebufferRegs::CompareFunc;
        const auto& merger = regs.framebuffer.output_merger;
        const bool tests_depth =
            framebuffer->depth_id && !shadow_rendering &&
            ((merger.depth_test_enable != 0 &&
              merger.depth_test_func.Value() != CompareFunc::Always &&
              merger.depth_test_func.Value() != CompareFunc::Never) ||
             (has_stencil && pipeline_info.state.depth_stencil.stencil_test_enable));
        renderpass_cache.NoteDrawTestsDepth(tests_depth);
    }
    renderpass_cache.BeginRendering(framebuffer, draw_rect, overwrites_color, overwrites_depth);
    renderpass_cache.SetClearDeferral(false);

    // Configure viewport and scissor
    const auto viewport = fb_helper.Viewport();
    pipeline_info.dynamic_info.viewport = Common::Rectangle<f32>{
        viewport.x,
        viewport.y,
        viewport.x + viewport.width,
        viewport.y + viewport.height,
    };
    pipeline_info.dynamic_info.scissor = draw_rect;
    if (host_scissor) {
        // The same pixels the shader's test would keep: those from x1, y1 up to x2, y2
        const s32 left = std::max(static_cast<s32>(draw_rect.left), scissor_x1);
        const s32 right = std::max(left, std::min(static_cast<s32>(draw_rect.right), scissor_x2));
        const s32 bottom = std::max(static_cast<s32>(draw_rect.bottom), scissor_y1);
        const s32 top = std::max(bottom, std::min(static_cast<s32>(draw_rect.top), scissor_y2));
        pipeline_info.dynamic_info.scissor =
            Common::Rectangle<u32>{static_cast<u32>(left), static_cast<u32>(top),
                                   static_cast<u32>(right), static_cast<u32>(bottom)};
    }

    // Whether the draw's depth can be drawn first, and whether it ends a run of draws held back
    // for that: see DepthFirst for why these and no others
    {
        using Func = Pica::FramebufferRegs::CompareFunc;
        using Factor = Pica::FramebufferRegs::BlendFactor;
        using Equation = Pica::FramebufferRegs::BlendEquation;
        const auto& depth_stencil = pipeline_info.state.depth_stencil;
        const auto& blending = pipeline_info.state.blending;
        const Func func = depth_stencil.depth_compare_op;
        const bool writes_depth =
            depth_stencil.depth_test_enable && depth_stencil.depth_write_enable;
        const bool usual =
            !shadow_rendering && regs.framebuffer.output_merger.fragment_operation_mode ==
                                     Pica::FramebufferRegs::FragmentOperationMode::Default;
        const bool replaces = blending.blend_enable
                                  ? blending.src_color_blend_factor == Factor::One &&
                                        blending.dst_color_blend_factor == Factor::Zero &&
                                        blending.src_alpha_blend_factor == Factor::One &&
                                        blending.dst_alpha_blend_factor == Factor::Zero &&
                                        blending.color_blend_eq == Equation::Add &&
                                        blending.alpha_blend_eq == Equation::Add
                                  : blending.logic_op == Pica::FramebufferRegs::LogicOp::Copy;
        // Covers what is below it wherever it passes: all four channels, nothing mixed in
        const bool covers = replaces && !blending.rgb_blend_emulation &&
                            !blending.alpha_blend_emulation && blending.color_write_mask == 0xF &&
                            !color_unused;
        // A draw that writes depth where it lets what is below show (blended, or without all
        // the channels): a solid draw behind it that comes after it is not seen, and yet its
        // depth, drawn first, would turn away what was drawn before both and shows through
        depth_first->veils =
            writes_depth && !covers &&
            (Common::TraceMarkers::Experiments5() & Common::TraceMarkers::DepthFirstPastVeils) == 0;
        depth_first->ends_run = !usual || depth_stencil.stencil_test_enable || depth_first->veils ||
                                (writes_depth && func != Func::LessThan &&
                                 func != Func::LessThanOrEqual && func != Func::Never);
        const auto scissor_mode = regs.rasterizer.scissor_test.mode.Value();
        const bool scissor_outside_shader =
            scissor_mode == Pica::RasterizerRegs::ScissorMode::Disabled ||
            (scissor_mode == Pica::RasterizerRegs::ScissorMode::Include && host_scissor);
        depth_first->eligible = accelerate && !depth_first->ends_run && writes_depth &&
                                func == Func::LessThanOrEqual && needs_color_fb && needs_depth_fb &&
                                framebuffer->color_id && framebuffer->depth_id && covers &&
                                depth_range.has_value() &&
                                (alpha_test.enable == 0 || alpha_test.func == Func::Always) &&
                                scissor_outside_shader && !regs.rasterizer.clip_enable;
        depth_first->host_scissor = host_scissor;
    }

    // Draw the vertex batch
    bool succeeded = true;
    draw_recorded = false;
    if (accelerate) {
        succeeded = AccelerateDrawBatchInternal(is_indexed, hints.subpixel_cull_mask);
    } else {
        const u32 vertex_count = static_cast<u32>(vertex_batch.size());
        const u32 vertex_size = vertex_count * sizeof(HardwareVertex);
        const auto [buffer, offset, _] = stream_buffer.Map(vertex_size, sizeof(HardwareVertex));

        std::memcpy(buffer, vertex_batch.data(), vertex_size);
        stream_buffer.Commit(vertex_size);

        // (For the log: what shading a draw here for the stand-in took, and what drawing it takes)
        if (stand_in_cpu_draw) {
            EndStandInCpuShading();
        }
        const auto cpu_draw_start = std::chrono::steady_clock::now();

        HeldDraw draw{};
        // Such a draw waits for its pipeline. Where the stand-in is asked for it does not, if
        // the pipeline with that is there: its own is built behind it.
        PipelineCache::ChosenShader own_shader{};
        bool stood_in = false;
        if (stand_in) {
            RefreshStandIn();
        }
        if (stand_in || stand_in_cpu_draw) {
            draw.pipeline = pipeline_cache.FindPipeline(pipeline_info, false, false);
            if (!draw.pipeline && stand_in) {
                draw.pipeline = FindStandIn(draw.info, draw.bindings, own_shader);
                stood_in = draw.pipeline != nullptr;
            }
        }
        // (A draw shaded here only so as not to be left out is not waited for: StandInOnCpu)
        bool waited = false;
        if (!draw.pipeline && !stand_in_cpu_draw) {
            draw.pipeline = pipeline_cache.FindPipeline(pipeline_info, true);
            waited = true;
        }
        if (stand_in_cpu_draw && stood_in) {
            stand_in_cpu_draws++;
        } else if (stand_in_cpu_draw && !draw.pipeline) {
            // (Neither its own pipeline, built meanwhile, nor the stand-in's is there)
            stand_in_cpu_not_drawn++;
        }
        if (waiting_cpu_batch && WaitingDrawsLogged()) [[unlikely]] {
            LOG_INFO(Render_Vulkan,
                     "Waiting draws' triangles: frame {}, {} vertices, {} | target {:08X}, not "
                     "waited for {}, fs {:016X}",
                     frame_count, vertex_count,
                     stood_in         ? "drawn with the stand-in"
                     : !draw.pipeline ? "NOT DRAWN"
                     : waited         ? "drawn with their own pipeline, waited for"
                                      : "drawn with their own pipeline, there at once",
                     regs.framebuffer.framebuffer.GetColorBufferPhysicalAddress(),
                     stand_in_cpu_draw ? 1 : 0,
                     stood_in ? own_shader.hash : pipeline_cache.ChosenFor(ProgramType::FS).hash);
        }
        if (!stood_in) {
            draw.info = pipeline_info;
            draw.bindings = pipeline_cache.CurrentBindings();
        }
        draw.stream_offset = static_cast<u32>(offset);
        draw.stream_count = vertex_count;
        draw.reads_target = own_pixel != 0;
        if (draw.pipeline) {
            KeepPassOpen();
            HoldOrRecord(draw);
            draw_recorded = true;
        }
        if (stood_in) {
            pipeline_cache.RestoreShader(ProgramType::FS, own_shader);
        }
        if (stand_in_cpu_draw) {
            stand_in_cpu_drawing_ms += std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - cpu_draw_start)
                                           .count();
        }
    }
    // Nothing was drawn: the vertices go to be shaded on the CPU and come back as a draw of their
    // own, or the draw is left out while its pipeline is built. The target is then as it was, and
    // is not counted as written. Counted so, every other surface in the memory of the viewport
    // stopped being valid, with the target as the one to bring them back from, the pictures a
    // game keeps beside each other in one buffer among them: Fire Emblem Echoes: Shadows of
    // Valentia halves its scene twice into the buffer it draws its glow in and blurs each half
    // with quads of 18 vertices drawn into the same viewport, and every frame in which such a
    // draw came back from the CPU was shown without its glow, a quarter darker (with a cold
    // shader cache 8 to 16 frames in the first ten seconds of a battle; as before with
    // debug.azahar.experiment6 1024).
    if (!draw_recorded) {
        fb_helper.SetWrittenAttachments(false, false);
    }
    // (Taken and not drawn, and not coming back from the CPU either: the target lacks it)
    if (!draw_recorded && succeeded) {
        draws_not_drawn++;
    }

    vertex_batch.clear();
    CITRA_FRAME_DUMP_GPU_TIME_OF_DRAW(scheduler);
    return succeeded;
}

bool RasterizerVulkan::AnimatedCutout(PAddr addr, bool alpha_cuts, u32 ref) {
    if (alpha_cuts) {
        if (ui_alpha_refs.size() > 4096) {
            ui_alpha_refs.clear();
        }
        const auto [it, first] = ui_alpha_refs.try_emplace(addr, static_cast<u8>(ref));
        if (!first && it->second != ref) {
            it->second = static_cast<u8>(ref);
            if (ui_animated_cutouts.size() < 1024) {
                ui_animated_cutouts.insert(addr);
            }
        }
    }
    return ui_animated_cutouts.contains(addr);
}

void RasterizerVulkan::SyncTextureUnits(const Framebuffer* framebuffer,
                                        const Common::Rectangle<u32>& draw_rect,
                                        bool overwrites_color, u32 own_pixel_units,
                                        const VideoCore::DrawTexelBounds* texel_bounds) {
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
    // The view the colour surface is drawn to through, before and after it changed images
    const vk::ImageView color_view = framebuffer->ImageView(SurfaceType::Color);
    vk::ImageView swapped_color_view{};
    vk::ImageView swapped_sample_view{};
    const bool may_swap =
        overwrites_color && framebuffer->Samples() == 1 && framebuffer->color_level == 0 &&
        !pipeline_info.state.blending.rgb_blend_emulation &&
        !pipeline_info.state.blending.alpha_blend_emulation;

    const auto pica_textures = regs.texturing.GetTextures();
    // Nearest Neighbor (UI Only): a texture that an alpha test cuts a shape out of with a threshold
    // that changes from draw to draw (Captain Toad's squares and circle, Miitopia's transitions)
    // stays smooth, or the moving edge follows the console's pixels. A fixed threshold, as icons
    // and logos are cut out with (most often 0x80), is no reason.
    const auto& alpha_test = regs.framebuffer.output_merger.alpha_test;
    const bool alpha_cuts =
        alpha_test.enable &&
        alpha_test.func != Pica::FramebufferRegs::CompareFunc::Always &&
        alpha_test.func != Pica::FramebufferRegs::CompareFunc::Never && alpha_test.ref != 0;
    // A draw tested against the depth of the scene counts as UI only where its w is 1 (FSConfig's
    // nearest_for_ui_depth_tested)
    const auto& output_merger = regs.framebuffer.output_merger;
    const bool depth_tested =
        output_merger.depth_test_enable &&
        output_merger.depth_test_func != Pica::FramebufferRegs::CompareFunc::Always;
    rows_from_top = 0;
    own_pixel = 0;
    draw_reads.clear();
    // (The image a surface is in when the draw samples it; a cube's faces are not gathered)
    const auto reads_image = [this](vk::Image image) {
        if (draw_reads.size() == draw_reads.capacity()) {
            draw_reads_known = false;
        } else {
            draw_reads.push_back(image);
        }
    };
    const auto reads = [&reads_image](const Surface& surface) { reads_image(surface.RawImage()); };
    const bool native_blur_dst =
        framebuffer->color_id && [&] {
            const Surface& color_target = res_cache.GetSurface(framebuffer->color_id);
            return color_target.res_scale.IsNative() &&
                   res_cache.IsNativeScaleBlurTarget(color_target);
        }();

    // What each binding of the set is to hold is gathered first. Most draws ask for what the
    // draw before them had, and then that draw's set is used again instead of a new one being
    // taken and written; the writing alone was 2% of the emulation thread in one game. Not
    // with a cube in unit 0, which fills its bindings itself and needs the set for that.
    const u32 sampled_units = Pica::TextureUsagePolicy::SampledUnits(regs);
    const bool cube =
        ((sampled_units & 1u) != 0) && (pica_textures[0].config.type == TextureType::ShadowCube ||
                                        pica_textures[0].config.type == TextureType::TextureCube);
    std::array<TextureBinding, 4> wanted{};
    bool reusable = !cube;
    draw_reads_known = !cube;
    vk::DescriptorSet texture_set{};
    if (cube) {
        texture_set = pipeline_cache.Acquire(DescriptorHeapType::Texture);
    }
    const auto bind = [&](u32 binding, vk::ImageView view, vk::Sampler sampler) {
        if (cube) {
            update_queue.AddImageSampler(texture_set, binding, 0, view, sampler);
        } else {
            wanted[binding] = TextureBinding{view, sampler};
        }
    };

    for (u32 texture_index = 0; texture_index < pica_textures.size(); ++texture_index) {
        const auto& texture = pica_textures[texture_index];

        // If the texture unit is disabled or unreferenced by TEV/bump/shadow, bind a null surface
        // to it without touching the rasterizer cache. (With the null sampler: a surface id is no
        // sampler id, though both are slot ids. The cube's, 1, named a sampler a fresh cache has
        // not made yet, and what its slot held went to the driver as one, right after a save state
        // was loaded: Fire Emblem Awakening, which leaves a cube in a unit it switches off.)
        if (((sampled_units >> texture_index) & 1u) == 0) {
            const Sampler& null_sampler = res_cache.GetSampler(VideoCore::NULL_SAMPLER_ID);
            switch (texture.config.type.Value()) {
            case TextureType::TextureCube:
            case TextureType::ShadowCube: {
                if (instance.IsNullDescriptorSupported()) {
                    bind(texture_index, vk::ImageView{}, null_sampler.Handle());
                } else {
                    Surface& null_surface = res_cache.GetSurface(VideoCore::NULL_SURFACE_CUBE_ID);
                    bind(texture_index, null_surface.ImageView(), null_sampler.Handle());
                }
                break;
            }
            default: {
                if (instance.IsNullDescriptorSupported()) {
                    bind(texture_index, vk::ImageView{}, null_sampler.Handle());
                } else {
                    Surface& null_surface = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID);
                    bind(texture_index, null_surface.ImageView(), null_sampler.Handle());
                }
                break;
            }
            }
            continue;
        }

        // Handle special tex0 configurations
        if (texture_index == 0) {
            switch (texture.config.type.Value()) {
            case TextureType::Shadow2D: {
                Surface& surface = res_cache.GetTextureSurface(texture);
                // The shader looks the shadow map up by texel, and is told its size
                const auto shadow_extent = surface.RealExtent();
                const Common::Vec4f shadow_size{static_cast<f32>(shadow_extent.width),
                                                static_cast<f32>(shadow_extent.height),
                                                1.f / static_cast<f32>(shadow_extent.width),
                                                1.f / static_cast<f32>(shadow_extent.height)};
                if (fs_data.tex_size[texture_index] != shadow_size) {
                    fs_data.tex_size[texture_index] = shadow_size;
                    fs_data_dirty = true;
                }
                // The shader gathers the texels, which hold depths as integers: a sampler
                // that filters has no business with those
                Sampler& sampler = res_cache.GetSampler(texture.config, true);
                surface.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
                bind(texture_index, surface.StorageView(), sampler.Handle());
                reads(surface);
                continue;
            }
            case TextureType::ShadowCube: {
                BindShadowCube(texture, texture_set);
                continue;
            }
            case TextureType::TextureCube: {
                BindTextureCube(texture, texture_set);
                continue;
            }
            default:
                break;
            }
        }

        // Bind the texture provided by the rasterizer cache
        Surface& surface = res_cache.GetTextureSurface(texture);
        Sampler& sampler = res_cache.GetSampler(texture.config);
        if (Common::Hitches::IsEnabled()) [[unlikely]] {
            const u32 summary = Common::Hitches::SummaryNumber();
            const bool first = surface.sampled_in_summary != summary;
            surface.sampled_in_summary = summary;
            const u64 pixels = u64{surface.width} * surface.height;
            Common::Hitches::NoteTextureSampled(
                static_cast<u32>(surface.pixel_format),
                VideoCore::PixelFormatAsString(surface.pixel_format),
                surface.keeps_etc_blocks ? pixels / 2
                                         : u64{surface.GetScaledWidth()} *
                                               surface.GetScaledHeight() *
                                               surface.GetInternalBytesPerPixel(),
                pixels * VideoCore::GetFormatBpp(surface.pixel_format) / 8, first);
        }
        // The fragment shader works the level of detail out from the size of the host texture,
        // which it is told instead of asking the texture for it at every fragment
        const auto extent = surface.RealExtent();
        // (zw: its size on the console times the framebuffer's resolution factor, for Nearest
        // Neighbor (UI Only): a texel per pixel of the console is 1 in the shader)
        const f32 fb_scale = framebuffer ? framebuffer->Scale().Factor() : 1.f;
        const Common::Vec4f tex_size{static_cast<f32>(extent.width),
                                     static_cast<f32>(extent.height),
                                     static_cast<f32>(texture.config.width.Value()) * fb_scale,
                                     static_cast<f32>(texture.config.height.Value()) * fb_scale};
        if (fs_data.tex_size[texture_index] != tex_size) {
            fs_data.tex_size[texture_index] = tex_size;
            fs_data_dirty = true;
        }
        const vk::ImageView surface_view = surface.FramebufferView();
        vk::ImageView texture_view;
        if ((Common::TraceMarkers::Experiments4() & Common::TraceMarkers::SkipEtcTextures) &&
            (surface.pixel_format == VideoCore::PixelFormat::ETC1 ||
             surface.pixel_format == VideoCore::PixelFormat::ETC1A4)) [[unlikely]] {
            Surface& null_surface = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID);
            bind(texture_index, null_surface.ImageView(), sampler.Handle());
            continue;
        }
        if ((Common::TraceMarkers::Experiments4() & Common::TraceMarkers::SkipNarrowTextures) &&
            (surface.pixel_format == VideoCore::PixelFormat::IA8 ||
             surface.pixel_format == VideoCore::PixelFormat::RG8 ||
             surface.pixel_format == VideoCore::PixelFormat::I8 ||
             surface.pixel_format == VideoCore::PixelFormat::A8 ||
             surface.pixel_format == VideoCore::PixelFormat::IA4 ||
             surface.pixel_format == VideoCore::PixelFormat::I4 ||
             surface.pixel_format == VideoCore::PixelFormat::A4)) [[unlikely]] {
            Surface& null_surface = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID);
            bind(texture_index, null_surface.ImageView(), sampler.Handle());
            continue;
        }
        if (surface.keeps_etc_blocks) {
            // Its rows go from the top: the fragment shader chosen for the draw turns t over
            // for this unit (FSConfig's rows_from_top)
            rows_from_top |= 1u << texture_index;
        }
        if (Settings::values.texture_sampling.GetValue() ==
                Settings::TextureSampling::NearestNeighborUi &&
            False(surface.flags & VideoCore::SurfaceFlagBits::RenderTarget) &&
            surface.res_scale.IsNative() &&
            !AnimatedCutout(surface.addr, alpha_cuts, alpha_test.ref)) {
            // (From the game's data: what the GPU made, a render target or a copy of one, has
            // the resolution's scale. Full-screen effects drawn by the game stay smooth.)
            // Carried in bits 3 to 5 beside rows_from_top (FSConfig's nearest_for_ui)
            rows_from_top |= 8u << texture_index;
            if (depth_tested) {
                rows_from_top |= 64u;
            }
        }
        if (swapped_color_view && surface_view == swapped_color_view) {
            // Another unit samples the colour target as well
            texture_view = swapped_sample_view;
        } else if (surface_view != color_view) {
            using Filter = Pica::TexturingRegs::TextureConfig::TextureFilter;
            const bool wants_averaged =
                native_blur_dst && !surface.res_scale.IsNative() && surface.levels == 1 &&
                surface.type == VideoCore::SurfaceType::Color && surface.sample_count == 1 &&
                !surface.keeps_etc_blocks && texture.config.min_filter == Filter::Linear &&
                instance.GetTraits(surface.pixel_format).blit_support;
            if (wants_averaged) [[unlikely]] {
                (void)surface.ImageView();
                vk::Image averaged_image{};
                texture_view = runtime.AveragedSampleView(surface, averaged_image);
                const Common::Vec4f averaged_size{static_cast<f32>(surface.width),
                                                  static_cast<f32>(surface.height),
                                                  tex_size.z, tex_size.w};
                if (fs_data.tex_size[texture_index] != averaged_size) {
                    fs_data.tex_size[texture_index] = averaged_size;
                    fs_data_dirty = true;
                }
                bind(texture_index, texture_view, sampler.Handle());
                reads_image(averaged_image);
                continue;
            }
            if (surface.HasPartsLeftBehind() && texel_bounds != nullptr &&
                texel_bounds->known[texture_index] &&
                surface.addr == texture.config.GetPhysicalAddress() &&
                surface.width == texture.config.width && surface.height == texture.config.height)
                [[unlikely]] {
                // A target that left its image to whoever shows the picture (Surface::HandOver)
                // and has not fetched what was beside the picture: the draw has said where its
                // texels lie, and only the parts they can be in are fetched (Monster Hunter 4
                // Ultimate copies the scene out of its target with such a draw, which reads
                // the picture and none of the rows and columns beside it: 1.56 million pixels
                // a frame at 7x). A filtered sample takes in the texel next to it as well.
                using Filter = Pica::TexturingRegs::TextureConfig::TextureFilter;
                const VideoCore::DrawTexelBounds& bounds = *texel_bounds;
                const f32 scale_x =
                    static_cast<f32>(surface.GetScaledWidth()) / static_cast<f32>(surface.width);
                const f32 scale_y =
                    static_cast<f32>(surface.GetScaledHeight()) / static_cast<f32>(surface.height);
                const f32 margin = texture.config.mag_filter != Filter::Nearest ||
                                           texture.config.min_filter != Filter::Nearest
                                       ? 1.f
                                       : 0.f;
                const auto low = [margin](f32 texel, f32 scale) {
                    return static_cast<u32>(std::max(std::floor(texel * scale) - margin, 0.f));
                };
                const auto high = [margin](f32 texel, f32 scale) {
                    return static_cast<u32>(std::max(std::ceil(texel * scale) + margin, 0.f));
                };
                const Common::Rectangle<u32> within{low(bounds.x0[texture_index], scale_x),
                                                    high(bounds.y1[texture_index], scale_y),
                                                    high(bounds.x1[texture_index], scale_x),
                                                    low(bounds.y0[texture_index], scale_y)};
                texture_view = surface.ImageView(ViewType::Sample, Type::Current, &within);
            } else {
                texture_view = surface.ImageView();
            }
        } else if (((own_pixel_units >> texture_index) & 1) != 0) {
            // The draw takes what it draws to, at the pixel each fragment is written to: its
            // shader reads the framebuffer for this unit (FSConfig's own_pixel) and samples
            // nothing, so nothing of the target is bound
            CITRA_FRAME_DUMP("  vk tex{} is the colour target at the fragment's own pixel: read "
                             "from the framebuffer",
                             texture_index);
            own_pixel |= 1u << texture_index;
            if (instance.IsNullDescriptorSupported()) {
                bind(texture_index, vk::ImageView{}, sampler.Handle());
            } else {
                Surface& null_surface = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID);
                bind(texture_index, null_surface.ImageView(), sampler.Handle());
            }
            continue;
        } else if (may_swap && surface.CanSwapForOverwrite()) {
            // The draw samples what it draws to and leaves nothing of it in the rectangle it
            // is confined to: a full-screen effect done in place. Instead of copying all of
            // the target for it to sample, it draws to the target's second image.
            CITRA_FRAME_DUMP("  vk tex{} is the colour target, all overwritten: the target moves "
                             "to its other image",
                             texture_index);
            reusable = false;
            swapped_sample_view = surface.SwapForOverwrite(draw_rect);
            swapped_color_view = surface.FramebufferView();
            texture_view = swapped_sample_view;
        } else {
            CITRA_FRAME_DUMP("  vk tex{} is the colour target: sampling a copy", texture_index);
            reusable = false;
            texture_view = surface.CopyImageView();
        }
        bind(texture_index, texture_view, sampler.Handle());
        reads(surface);
    }

    if ((pipeline_info.state.blending.rgb_blend_emulation ||
         pipeline_info.state.blending.alpha_blend_emulation) &&
        framebuffer->color_id) {
        const Sampler& null_sampler = res_cache.GetSampler(VideoCore::NULL_SAMPLER_ID);
        Surface& color_surface = res_cache.GetSurface(framebuffer->color_id);
        reusable = false;
        CITRA_FRAME_DUMP("  vk blend emulation: shader reads a copy of the colour target");
        bind(3, color_surface.CopyImageView(), null_sampler.Handle());
    }
    if (cube) {
        last_texture_set.valid = false;
    } else {
        const u64 tick = scheduler.CurrentTick();
        const bool same =
            reusable && last_texture_set.valid && last_texture_set.tick == tick &&
            last_texture_set.bindings == wanted;
        if (!same) {
            texture_set = pipeline_cache.Acquire(DescriptorHeapType::Texture);
            for (u32 binding = 0; binding < 3; binding++) {
                update_queue.AddImageSampler(texture_set, binding, 0, wanted[binding].view,
                                             wanted[binding].sampler);
            }
            if (wanted[3].sampler) {
                update_queue.AddImageSampler(texture_set, 3, 0, wanted[3].view, wanted[3].sampler);
            }
            last_texture_set = LastTextureSet{wanted, tick, reusable};
        }
    }
}

void RasterizerVulkan::SyncUtilityTextures(const Framebuffer* framebuffer) {
    const bool shadow_writing = regs.framebuffer.IsShadowRendering();
    const auto utility_set = pipeline_cache.Acquire(DescriptorHeapType::Utility);

    // Only a shader that renders a shadow map declares this image. Lighting that reads a shadow
    // samples the texture unit the selector names, which is bound with the others: asking that
    // texture for a storage view here, as was done, gave its images storage usage for nothing
    // (an Adreno compresses none with it), and an ETC1 texture kept in its blocks has none to
    // give (Luigi's Mansion: Dark Moon's lighting reads its shadow from one).
    if (shadow_writing) {
        update_queue.AddStorageImage(utility_set, 0, framebuffer->ImageView(SurfaceType::Color));
    } else {
        if (instance.IsNullDescriptorSupported()) {
            update_queue.AddStorageImage(utility_set, 0, vk::ImageView{});
        } else {
            Surface& null_surface = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID);
            update_queue.AddStorageImage(utility_set, 0, null_surface.StorageView());
        }
    }
    if (own_pixel != 0) {
        // The colour attachment, for a shader that reads the pixel it writes to
        update_queue.AddInputAttachment(utility_set, 2, framebuffer->ImageView(SurfaceType::Color));
    }
}

void RasterizerVulkan::BindShadowCube(const Pica::TexturingRegs::FullTextureConfig& texture,
                                      vk::DescriptorSet texture_set) {
    using CubeFace = Pica::TexturingRegs::CubeFace;
    auto info = Pica::Texture::TextureInfo::FromPicaRegister(texture.config, texture.format);
    constexpr std::array faces = {
        CubeFace::PositiveX, CubeFace::NegativeX, CubeFace::PositiveY,
        CubeFace::NegativeY, CubeFace::PositiveZ, CubeFace::NegativeZ,
    };

    Sampler& sampler = res_cache.GetSampler(texture.config);

    for (CubeFace face : faces) {
        const u32 binding = static_cast<u32>(face);
        info.physical_address = regs.texturing.GetCubePhysicalAddress(face);

        const VideoCore::SurfaceId surface_id = res_cache.GetTextureSurface(info);
        Surface& surface = res_cache.GetSurface(surface_id);
        surface.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
        update_queue.AddImageSampler(texture_set, 0, binding, surface.StorageView(),
                                     sampler.Handle());
    }
}

void RasterizerVulkan::BindTextureCube(const Pica::TexturingRegs::FullTextureConfig& texture,
                                       vk::DescriptorSet texture_set) {
    using CubeFace = Pica::TexturingRegs::CubeFace;
    const VideoCore::TextureCubeConfig config = {
        .px = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveX),
        .nx = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeX),
        .py = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveY),
        .ny = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeY),
        .pz = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveZ),
        .nz = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeZ),
        .width = texture.config.width,
        .levels = texture.config.lod.max_level + 1,
        .format = texture.format,
    };

    Surface& surface = res_cache.GetTextureCube(config);
    Sampler& sampler = res_cache.GetSampler(texture.config);
    update_queue.AddImageSampler(texture_set, 0, 0, surface.ImageView(), sampler.Handle());
}

// Anything that can modify surfaces from outside a draw ends the run of consecutive draws that
// bound_target tracks, so the next draw selects exactly the attachments it needs. Flushes only
// read surfaces back (and run for every indexed draw's index buffer), so they do not.

void RasterizerVulkan::FlushAll() {
    CHECKED_GPU_SIDE("RasterizerVulkan::FlushAll");
    res_cache.FlushAll();
}

void RasterizerVulkan::SubmitPendingWork() {
    // For the GPU to have something to do early, and something more when that is done. While it
    // has both, what is recorded by now is kept, and what comes next for the same target goes on
    // in the render pass that is open. A submission ends the pass, and the one after it has to
    // load all that was stored. A game that draws its scene with a dozen command lists and more,
    // one after the other, paid that for each of them.
    if (!scheduler.HasUnsentWork() || !scheduler.IsGpuRunningOut()) {
        return;
    }
    scheduler.Flush();
}

void RasterizerVulkan::FlushRegion(PAddr addr, u32 size) {
    CHECKED_GPU_SIDE("RasterizerVulkan::FlushRegion");
    if (!reading_draw_data) {
        in_place_data.OnRead(addr, size);
        if ((Common::TraceMarkers::Experiments2() & Common::TraceMarkers::MeasureCommandLists) !=
                0 &&
            res_cache.HoldsNewer(addr, size)) [[unlikely]] {
            Common::Hitches::NoteGpuCall(Common::Hitches::GpuCall::MemoryReadNewer);
        }
        res_cache.NoteCpuRead(addr, size);
        res_cache.NoteReadbackForGame(addr, size);
        CITRA_FRAME_DUMP(
            "game reads {:08X}+{}: the GPU holds newer there {}, on its page {}", addr, size,
            res_cache.HoldsNewer(addr, size),
            res_cache.HoldsNewer(addr & ~Memory::CITRA_PAGE_MASK, Memory::CITRA_PAGE_SIZE));
    }
    res_cache.FlushRegion(addr, size);
}

bool RasterizerVulkan::MayReadInPlace(PAddr addr, u32 size) {
    if (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::CopiedVertexData)
        [[unlikely]] {
        return false;
    }
    return in_place_data.Use(addr, size, scheduler.CurrentTick());
}

void RasterizerVulkan::WaitForDataInPlace(PAddr addr, u32 size) {
    const u64 tick =
        in_place_data.OnWrite(addr, size, scheduler.GetMasterSemaphore()->KnownGpuTick());
    if (tick == 0) {
        return;
    }
    // A draw the GPU is not through with reads what is about to be written, where it is
    const auto start = std::chrono::steady_clock::now();
    scheduler.Wait(tick);
    in_place_data.NoteWait(std::chrono::steady_clock::now() - start);
}

void RasterizerVulkan::WriteBackForCheck(PAddr addr, u32 size) {
    CHECKED_GPU_SIDE("RasterizerVulkan::WriteBackForCheck");
    // (Not FlushRegion: the game reads nothing here, and what goes by its reads, the watch
    // over unseen work and the pages read in place, is to stay as it is)
    res_cache.WriteBack(addr, size);
}

void RasterizerVulkan::InvalidateRegion(PAddr addr, u32 size) {
    CHECKED_GPU_SIDE("RasterizerVulkan::InvalidateRegion");
    bound_target.valid = false;
    if ((Common::TraceMarkers::Experiments2() & Common::TraceMarkers::MeasureCommandLists) != 0 &&
        res_cache.TouchesSurface(addr, size)) [[unlikely]] {
        Common::Hitches::NoteGpuCall(Common::Hitches::GpuCall::MemoryWriteSurface);
    }
    WaitForDataInPlace(addr, size);
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerVulkan::FlushAndInvalidateRegion(PAddr addr, u32 size) {
    CHECKED_GPU_SIDE("RasterizerVulkan::FlushAndInvalidateRegion");
    bound_target.valid = false;
    WaitForDataInPlace(addr, size);
    res_cache.FlushRegion(addr, size);
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerVulkan::ClearAll(bool flush) {
    CHECKED_GPU_SIDE("RasterizerVulkan::ClearAll");
    renderpass_cache.ResetForStateLoad();
    bound_target.valid = false;
    res_cache.ClearAll(flush);
    in_place_data.Reset();
}

void RasterizerVulkan::ResetHeuristics() {
    CHECKED_GPU_SIDE("RasterizerVulkan::ResetHeuristics");
    if (depth_first) {
        depth_first->policy.Reset();
    }
    for (DrawSite& entry : draw_sites) {
        entry.filled = false;
    }
    last_texture_set = {};
    bound_target = {};
    target_use.clear();
    target_use_frame = 0;
    target_redrawn = false;
}

bool RasterizerVulkan::AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) {
    CHECKED_GPU_SIDE("RasterizerVulkan::AccelerateDisplayTransfer");
    bound_target.valid = false;
    CITRA_FRAME_DUMP_GPU_TIME(scheduler, "what came before this transfer");
    const bool done = res_cache.AccelerateDisplayTransfer(config);
    CITRA_FRAME_DUMP_GPU_TIME(scheduler, "transfer");
    return done;
}

bool RasterizerVulkan::AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) {
    CHECKED_GPU_SIDE("RasterizerVulkan::AccelerateTextureCopy");
    bound_target.valid = false;
    CITRA_FRAME_DUMP_GPU_TIME(scheduler, "what came before this texture copy");
    const bool done = res_cache.AccelerateTextureCopy(config);
    CITRA_FRAME_DUMP_GPU_TIME(scheduler, "texture copy");
    return done;
}

bool RasterizerVulkan::AccelerateFill(const Pica::MemoryFillConfig& config) {
    CHECKED_GPU_SIDE("RasterizerVulkan::AccelerateFill");
    bound_target.valid = false;
    CITRA_FRAME_DUMP_GPU_TIME(scheduler, "what came before this fill");
    const bool done = res_cache.AccelerateFill(config);
    CITRA_FRAME_DUMP_GPU_TIME(scheduler, "fill");
    return done;
}

bool RasterizerVulkan::AccelerateDisplay(const Pica::FramebufferConfig& config,
                                         PAddr framebuffer_addr, u32 pixel_stride,
                                         ScreenInfo& screen_info) {
    CHECKED_GPU_SIDE("RasterizerVulkan::AccelerateDisplay");
    if (framebuffer_addr == 0) [[unlikely]] {
        return false;
    }

    VideoCore::SurfaceParams src_params;
    src_params.addr = framebuffer_addr;
    src_params.width = std::min(config.width.Value(), pixel_stride);
    src_params.height = config.height;
    src_params.stride = pixel_stride;
    src_params.is_tiled = false;
    src_params.pixel_format = VideoCore::PixelFormatFromGPUPixelFormat(config.color_format);
    src_params.UpdateParams();

    const auto [src_surface_id, src_rect] =
        res_cache.GetSurfaceSubRect(src_params, VideoCore::ScaleMatch::Ignore, true);

    if (!src_surface_id) {
        return false;
    }

    Surface& src_surface = res_cache.GetSurface(src_surface_id);
    if (const auto shown = runtime.ShownThroughBlit(src_surface, src_rect)) {
        // The picture is still where it was rendered, and the copy of it into this buffer
        // still waits: shown from there (TextureRuntime::ShownThroughBlit)
        const auto& rect = shown->rect;
        const f32 width = static_cast<f32>(shown->width);
        const f32 height = static_cast<f32>(shown->height);
        screen_info.texcoords = Common::Rectangle<f32>(
            static_cast<f32>(rect.bottom) / height, static_cast<f32>(rect.left) / width,
            static_cast<f32>(rect.top) / height, static_cast<f32>(rect.right) / width);
        screen_info.image_view = shown->view;
        screen_info.image_width = shown->width;
        screen_info.image_height = shown->height;
        screen_info.image = shown->image;
        screen_info.format = shown->format;
        if ((Common::TraceMarkers::Experiments6() & Common::TraceMarkers::PassLog) != 0)
            [[unlikely]] {
            LOG_INFO(Render_Vulkan,
                     "PassLog: screen buffer @{:08X} shown from image {:X} (the picture's own, its "
                     "copy waits), frame {}",
                     framebuffer_addr,
                     reinterpret_cast<u64>(static_cast<VkImage>(shown->image)), frame_count);
        }
        return true;
    }
    const u32 scaled_width = src_surface.GetScaledWidth();
    const u32 scaled_height = src_surface.GetScaledHeight();

    screen_info.texcoords = Common::Rectangle<f32>(
        (float)src_rect.bottom / (float)scaled_height, (float)src_rect.left / (float)scaled_width,
        (float)src_rect.top / (float)scaled_height, (float)src_rect.right / (float)scaled_width);

    screen_info.image_view = src_surface.ImageView();
    screen_info.image_width = scaled_width;
    screen_info.image_height = scaled_height;
    screen_info.image = src_surface.Image();
    screen_info.format = src_surface.traits.native;
    if ((Common::TraceMarkers::Experiments6() & Common::TraceMarkers::PassLog) != 0) [[unlikely]] {
        LOG_INFO(Render_Vulkan,
                 "PassLog: screen buffer @{:08X} shown from image {:X} (its surface's), frame {}",
                 framebuffer_addr,
                 reinterpret_cast<u64>(static_cast<VkImage>(src_surface.Image())), frame_count);
    }

    return true;
}

void RasterizerVulkan::MakeSoftwareVertexLayout() {
    constexpr std::array sizes = {4, 4, 2, 2, 2, 1, 4, 3};

    software_layout = VertexLayout{
        .binding_count = 1,
        .attribute_count = 8,
    };

    for (u32 i = 0; i < software_layout.binding_count; i++) {
        VertexBinding& binding = software_layout.bindings[i];
        binding.binding.Assign(i);
        binding.fixed.Assign(0);
        binding.byte_count.Assign(sizeof(HardwareVertex));
    }

    u32 offset = 0;
    for (u32 i = 0; i < 8; i++) {
        VertexAttribute& attribute = software_layout.attributes[i];
        attribute.binding.Assign(0);
        attribute.location.Assign(i);
        attribute.offset.Assign(offset);
        attribute.type.Assign(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        attribute.size.Assign(sizes[i]);
        offset += sizes[i] * sizeof(float);
    }
}

void RasterizerVulkan::NoteFragmentShaderChange(const Pica::Shader::FSConfig& fs) {
    if (!census_fs_previous) {
        census_fs_previous.emplace(fs);
        return;
    }
    const Pica::Shader::FSConfig& before = *census_fs_previous;
    const auto same = [](const auto& a, const auto& b) {
        return std::memcmp(&a, &b, sizeof(a)) == 0;
    };
    // The parts of the key, as counted (FragmentShaderChanges)
    constexpr u32 SINGLE_LEVEL = 0x7u << 17;
    constexpr u32 ROWS_FROM_TOP = 0x7u << 21;
    constexpr u32 HARDWARE_LOD = 1u << 20;
    constexpr u16 ZERO_BITS = 0x7C00; // specular 0, specular 1, diffuse, ambient zero; spot one
    std::array<bool, FragmentShaderChanges::PARTS> differs{};
    differs[0] = !same(fs.framebuffer, before.framebuffer);
    differs[1] = ((fs.texture.raw ^ before.texture.raw) &
                  ~(SINGLE_LEVEL | ROWS_FROM_TOP | HARDWARE_LOD)) != 0;
    differs[2] = ((fs.texture.raw ^ before.texture.raw) & SINGLE_LEVEL) != 0;
    differs[3] = ((fs.texture.raw ^ before.texture.raw) & ROWS_FROM_TOP) != 0;
    differs[4] = !same(fs.texture.texture_border_color, before.texture.texture_border_color) ||
                 !same(fs.texture.requested_wrap, before.texture.requested_wrap);
    differs[5] = !same(fs.texture.tev_stages, before.texture.tev_stages);
    const auto& l = fs.lighting;
    const auto& lb = before.lighting;
    differs[6] = l.raw != lb.raw || !same(l.lut_d0, lb.lut_d0) || !same(l.lut_d1, lb.lut_d1) ||
                 !same(l.lut_sp, lb.lut_sp) || !same(l.lut_fr, lb.lut_fr) ||
                 !same(l.lut_rr, lb.lut_rr) || !same(l.lut_rg, lb.lut_rg) ||
                 !same(l.lut_rb, lb.lut_rb);
    for (u32 i = 0; i < l.lights.size(); i++) {
        differs[7] = differs[7] || ((l.lights[i].raw ^ lb.lights[i].raw) & ~ZERO_BITS) != 0;
        differs[8] = differs[8] || ((l.lights[i].raw ^ lb.lights[i].raw) & ZERO_BITS) != 0;
    }
    differs[9] = !same(fs.proctex, before.proctex);
    differs[10] = ((fs.texture.raw ^ before.texture.raw) & HARDWARE_LOD) != 0;
    const u32 count = static_cast<u32>(std::ranges::count(differs, true));
    fs_changes.changes++;
    for (u32 part = 0; part < differs.size(); part++) {
        if (differs[part]) {
            fs_changes.differs[part]++;
            if (count == 1) {
                fs_changes.only[part]++;
            }
        }
    }
    census_fs_previous.emplace(fs);
}

void RasterizerVulkan::CountLightingLookups(u64 pixels) {
    using Sampler = Pica::LightingRegs::LightingSampler;
    const auto& regs = pica.regs.internal.lighting;
    // The lookups the shader makes: what flat tables leave of them too
    Pica::Shader::LightConfig lighting{regs};
    lighting.FoldFlatTables(lut_flat_zero, lut_flat_one);
    using LutConfig = Pica::Shader::LutConfig;
    const auto supported = [&](Sampler sampler) {
        return Pica::LightingRegs::IsLightingSamplerSupported(lighting.config, sampler);
    };
    // The tables as counted: D0, D1, SP, FR, RB, RG, RR, DA
    enum Table : u32 { D0, D1, SP, FR, RB, RG, RR, DA };
    auto& counts = lighting_lookups;
    counts.lit_draws++;
    counts.lit_pixels += pixels;
    std::array<u32, 64> light_free;
    light_free.fill(~0u);
    u32 light_free_count = 0;
    for (u32 light_index = 0; light_index < lighting.src_num; ++light_index) {
        const auto& light = lighting.lights[light_index];
        const u32 num = light.num;
        const bool spec0 = !light.specular_0_zero;
        const bool spec1 = !light.specular_1_zero;
        const bool used = spec0 || spec1 || !light.diffuse_zero || !light.ambient_zero;
        struct Lookup {
            Table table;
            u32 lut;
            const LutConfig* config{};
        };
        std::array<Lookup, 8> lookups;
        u32 count = 0;
        const auto looked_up = [&](const LutConfig& lut, Sampler sampler) {
            return lut.enable && supported(sampler) && lut.flat == LutConfig::FlatNone;
        };
        const bool fresnel = light_index == lighting.src_num - 1 &&
                             looked_up(lighting.lut_fr, Sampler::Fresnel) &&
                             (lighting.enable_primary_alpha || lighting.enable_secondary_alpha);
        if (fresnel) {
            lookups[count++] = {FR, static_cast<u32>(Sampler::Fresnel), &lighting.lut_fr};
        }
        const u32 light_first = count;
        if (used && light.dist_atten_enable) {
            lookups[count++] = {
                DA, static_cast<u32>(Pica::LightingRegs::DistanceAttenuationSampler(num))};
        }
        if (used && light.spot_atten_enable && !light.spot_one &&
            supported(Sampler::SpotlightAttenuation)) {
            lookups[count++] = {
                SP, static_cast<u32>(Pica::LightingRegs::SpotlightAttenuationSampler(num)),
                &lighting.lut_sp};
        }
        const u32 spec0_first = count;
        if (spec0 && looked_up(lighting.lut_d0, Sampler::Distribution0)) {
            lookups[count++] = {D0, static_cast<u32>(Sampler::Distribution0), &lighting.lut_d0};
        }
        const u32 spec1_first = count;
        if (spec1 && looked_up(lighting.lut_rr, Sampler::ReflectRed)) {
            lookups[count++] = {RR, static_cast<u32>(Sampler::ReflectRed), &lighting.lut_rr};
        }
        if (spec1 && looked_up(lighting.lut_rg, Sampler::ReflectGreen)) {
            lookups[count++] = {RG, static_cast<u32>(Sampler::ReflectGreen), &lighting.lut_rg};
        }
        if (spec1 && looked_up(lighting.lut_rb, Sampler::ReflectBlue)) {
            lookups[count++] = {RB, static_cast<u32>(Sampler::ReflectBlue), &lighting.lut_rb};
        }
        if (spec1 && looked_up(lighting.lut_d1, Sampler::Distribution1)) {
            lookups[count++] = {D1, static_cast<u32>(Sampler::Distribution1), &lighting.lut_d1};
        }
        const auto zero = [&](u32 i) { return lut_flat_value[lookups[i].lut] == 0; };
        // A flat zero in an attenuation zeroes the whole light, in D0 the first specular
        // term, in D1 (or in the red reflection where green and blue take it) the second
        bool light_zero = false;
        for (u32 i = light_first; i < spec0_first; i++) {
            light_zero = light_zero || zero(i);
        }
        bool spec1_zero = false;
        for (u32 i = spec1_first; i < count; i++) {
            const Table table = lookups[i].table;
            spec1_zero = spec1_zero || (zero(i) && (table == D1 || (table == RR &&
                                                    !lighting.lut_rg.enable &&
                                                    !lighting.lut_rb.enable)));
        }
        for (u32 i = 0; i < count; i++) {
            const Lookup& lookup = lookups[i];
            counts.lookups += pixels;
            counts.by_table[lookup.table] += pixels;
            if (lut_flat_value[lookup.lut] >= 0) {
                counts.flat += pixels;
                counts.flat_by_table[lookup.table] += pixels;
            }
            counts.by_pieces[lut_pieces[lookup.lut] & 3] += pixels;
            const bool needless = (i >= light_first && light_zero) ||
                                  (i >= spec0_first && i < spec1_first && zero(i)) ||
                                  (i >= spec1_first && spec1_zero);
            if (needless) {
                counts.needless += pixels;
            }
            // By what the table is looked up; normal and view alone give every light the
            // same value of a shared table: a lookup made again for a later light is a repeat
            const u32 input =
                lookup.config ? static_cast<u32>(lookup.config->type.Value()) : 7;
            counts.by_input[std::min<u32>(input, 7)] += pixels;
            if (input == static_cast<u32>(Pica::LightingRegs::LightingLutInput::NV)) {
                const bool abs = lookup.config->abs_input != 0;
                const u32 key = lookup.lut | (abs ? 0x100 : 0) |
                                (abs && light.two_sided_diffuse ? 0x200 : 0);
                if (std::ranges::find(light_free, key) != light_free.end()) {
                    counts.repeated += pixels;
                } else if (light_free_count < light_free.size()) {
                    light_free[light_free_count++] = key;
                }
            }
        }
    }
}

void RasterizerVulkan::SyncAndUploadLUTsLF() {
    constexpr std::size_t max_size =
        sizeof(Common::Vec2f) * 256 * Pica::LightingRegs::NumLightingSampler +
        sizeof(Common::Vec2f) * 128; // fog

    if (!pica.lighting.lut_dirty && !pica.fog.lut_dirty) {
        return;
    }

    std::size_t bytes_used = 0;
    auto [buffer, offset, invalidate] = texture_lf_buffer.Map(max_size, sizeof(Common::Vec4f));

    if (invalidate) {
        pica.lighting.lut_dirty = pica.lighting.LutAllDirty;
        pica.fog.lut_dirty = true;
    }

    // Sync the lighting luts
    while (pica.lighting.lut_dirty) {
        u32 index = std::countr_zero(pica.lighting.lut_dirty);
        pica.lighting.lut_dirty &= ~(1 << index);

        Common::Vec2f* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        const auto& source_lut = pica.lighting.luts[index];
        bool flat = true;
        for (u32 i = 0; i < source_lut.size(); i++) {
            new_data[i] = {source_lut[i].ToFloat(), source_lut[i].DiffToFloat()};
            flat = flat && source_lut[i].difference == 0 &&
                   source_lut[i].value == source_lut[0].value;
        }
        lut_flat_value[index] = flat ? static_cast<s32>(source_lut[0].value.Value()) : -1;
        // (Census: an entry goes on the piece of the one before it where it has its slope and
        // begins where that one ends, to half a step of the table's values)
        // (From the table itself: what was written to the upload buffer is not read back)
        u32 pieces = 1;
        for (u32 i = 1; i < source_lut.size() && pieces <= 3; i++) {
            const float reached = source_lut[i - 1].ToFloat() + source_lut[i - 1].DiffToFloat();
            if (source_lut[i].DiffToFloat() != source_lut[i - 1].DiffToFloat() ||
                std::abs(source_lut[i].ToFloat() - reached) > 0.5f / 4095.f) {
                pieces++;
            }
        }
        lut_pieces[index] = static_cast<u8>(pieces <= 3 ? pieces : 0);
        const u32 bit = 1u << index;
        lut_flat_zero = flat && source_lut[0].value == 0 ? lut_flat_zero | bit
                                                         : lut_flat_zero & ~bit;
        lut_flat_one = flat && source_lut[0].value == 4095 ? lut_flat_one | bit
                                                           : lut_flat_one & ~bit;
        fs_data.lighting_lut_offset[index / 4][index % 4] =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        fs_data_dirty = true;
        bytes_used += source_lut.size() * sizeof(Common::Vec2f);
    }

    // Sync the fog lut
    if (pica.fog.lut_dirty) {
        Common::Vec2f* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        for (u32 i = 0; i < pica.fog.lut.size(); i++) {
            new_data[i] = {pica.fog.lut[i].ToFloat(), pica.fog.lut[i].DiffToFloat()};
        }
        fs_data.fog_lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        fs_data_dirty = true;
        bytes_used += pica.fog.lut.size() * sizeof(Common::Vec2f);
        pica.fog.lut_dirty = false;
    }

    texture_lf_buffer.Commit(static_cast<u32>(bytes_used));
}

void RasterizerVulkan::SyncAndUploadLUTs() {
    const auto& proctex = pica.proctex;
    constexpr std::size_t max_size =
        sizeof(Common::Vec2f) * 128 * 3 + // proctex: noise + color + alpha
        sizeof(Common::Vec4f) * 256 +     // proctex
        sizeof(Common::Vec4f) * 256;      // proctex diff

    if (!pica.proctex.table_dirty) {
        return;
    }

    std::size_t bytes_used = 0;
    auto [buffer, offset, invalidate] = texture_buffer.Map(max_size, sizeof(Common::Vec4f));

    if (invalidate) {
        pica.proctex.table_dirty = pica.proctex.TableAllDirty;
    }

    // helper function for SyncProcTexNoiseLUT/ColorMap/AlphaMap
    const auto sync_proctex_value_lut =
        [&](const std::array<Pica::PicaCore::ProcTex::ValueEntry, 128>& lut, int& lut_offset) {
            Common::Vec2f* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
            for (u32 i = 0; i < lut.size(); i++) {
                new_data[i] = {lut[i].ToFloat(), lut[i].DiffToFloat()};
            }
            lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
            fs_data_dirty = true;
            bytes_used += lut.size() * sizeof(Common::Vec2f);
        };

    // Sync the proctex noise lut
    if (pica.proctex.noise_lut_dirty) {
        sync_proctex_value_lut(proctex.noise_table, fs_data.proctex_noise_lut_offset);
    }

    // Sync the proctex color map
    if (pica.proctex.color_map_dirty) {
        sync_proctex_value_lut(proctex.color_map_table, fs_data.proctex_color_map_offset);
    }

    // Sync the proctex alpha map
    if (pica.proctex.alpha_map_dirty) {
        sync_proctex_value_lut(proctex.alpha_map_table, fs_data.proctex_alpha_map_offset);
    }

    // Sync the proctex lut
    if (pica.proctex.color_lut_dirty) {
        Common::Vec4f* new_data = reinterpret_cast<Common::Vec4f*>(buffer + bytes_used);
        for (u32 i = 0; i < proctex.color_table.size(); i++) {
            new_data[i] = proctex.color_table[i].ToVector() / 255.0f;
        }
        fs_data.proctex_lut_offset =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec4f));
        fs_data_dirty = true;
        bytes_used += proctex.color_table.size() * sizeof(Common::Vec4f);
    }

    // Sync the proctex difference lut
    if (pica.proctex.color_diff_lut_dirty) {
        Common::Vec4f* new_data = reinterpret_cast<Common::Vec4f*>(buffer + bytes_used);
        for (u32 i = 0; i < proctex.color_diff_table.size(); i++) {
            new_data[i] = proctex.color_diff_table[i].ToVector() / 255.0f;
        }
        fs_data.proctex_diff_lut_offset =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec4f));
        fs_data_dirty = true;
        bytes_used += proctex.color_diff_table.size() * sizeof(Common::Vec4f);
    }

    pica.proctex.table_dirty = 0;

    texture_buffer.Commit(static_cast<u32>(bytes_used));
}

void RasterizerVulkan::UploadUniforms(bool accelerate_draw) {
    const bool sync_vs_pica = accelerate_draw && pica.vs_setup.uniforms_dirty;
    if (!sync_vs_pica && !vs_data_dirty && !fs_data_dirty) {
        return;
    }

    const u32 uniform_size =
        uniform_size_aligned_vs_pica + uniform_size_aligned_vs + uniform_size_aligned_fs;
    auto [uniforms, offset, invalidate] =
        uniform_buffer.Map(uniform_size, uniform_buffer_alignment);

    u32 used_bytes = 0;

    if (vs_data_dirty || invalidate) {
        std::memcpy(uniforms + used_bytes, &vs_data, sizeof(vs_data));
        pipeline_cache.UpdateRange(1, offset + used_bytes);
        vs_data_dirty = false;
        used_bytes += uniform_size_aligned_vs;
    }

    if (fs_data_dirty || invalidate) {
        std::memcpy(uniforms + used_bytes, &fs_data, sizeof(fs_data));
        pipeline_cache.UpdateRange(2, offset + used_bytes);
        fs_data_dirty = false;
        used_bytes += uniform_size_aligned_fs;
    }

    if (sync_vs_pica || invalidate) {
        VSPicaUniformData vs_uniforms;
        vs_uniforms.SetFromRegs(pica.vs_setup);
        std::memcpy(uniforms + used_bytes, &vs_uniforms, sizeof(vs_uniforms));
        pipeline_cache.UpdateRange(0, offset + used_bytes);
        pica.vs_setup.uniforms_dirty = false;
        used_bytes += uniform_size_aligned_vs_pica;
    }

    uniform_buffer.Commit(used_bytes);
}

bool RasterizerVulkan::DiskResourcesLoadCrashed(u64 title_id) {
    return pipeline_cache.LoadCacheCrashed(title_id);
}

void RasterizerVulkan::SwitchDiskResources(u64 title_id) {
    std::atomic_bool stop_loading = false;

    if (switch_disk_resources_callback) {
        switch_disk_resources_callback(VideoCore::LoadCallbackStage::Prepare, 0, 0, "");
    }

    pipeline_cache.SetAccurateMul(accurate_mul);
    pipeline_cache.SwitchCache(title_id, stop_loading, switch_disk_resources_callback);

    if (switch_disk_resources_callback) {
        switch_disk_resources_callback(VideoCore::LoadCallbackStage::Complete, 0, 0, "");
    }
}

} // namespace Vulkan
