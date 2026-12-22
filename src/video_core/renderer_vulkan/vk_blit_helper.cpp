// Copyright 2022-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include "common/hash.h"
#include "common/settings.h"
#include "common/vector_math.h"
#include "video_core/renderer_vulkan/vk_blit_helper.h"
#include "video_core/renderer_vulkan/vk_descriptor_update_queue.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_render_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/vk_texture_runtime.h"

#include "video_core/host_shaders/format_reinterpreter/vulkan_d16_to_rg8_comp.h"
#include "video_core/host_shaders/format_reinterpreter/vulkan_d24s8_to_rgba8_comp.h"
#include "video_core/host_shaders/format_reinterpreter/vulkan_d24s8_to_rgba8_ms_comp.h"
#include "video_core/host_shaders/format_reinterpreter/vulkan_relayout_comp.h"
#include "video_core/host_shaders/format_reinterpreter/vulkan_rg8_to_d16_frag.h"
#include "video_core/host_shaders/format_reinterpreter/vulkan_rgba4_to_rgb5a1_frag.h"
#include "video_core/host_shaders/format_reinterpreter/vulkan_rgba8_to_d24s8_frag.h"
#include "video_core/host_shaders/full_screen_triangle_vert.h"
#include "video_core/host_shaders/vulkan_blit_depth_stencil_frag.h"
#include "video_core/host_shaders/vulkan_depth_to_buffer_comp.h"

// Texture filtering shader includes
#include "video_core/host_shaders/texture_filtering/bicubic_frag.h"
#include "video_core/host_shaders/texture_filtering/mmpx_frag.h"
#include "video_core/host_shaders/texture_filtering/refine_frag.h"
#include "video_core/host_shaders/texture_filtering/scale_force_frag.h"
#include "video_core/host_shaders/texture_filtering/x_gradient_frag.h"
#include "video_core/host_shaders/texture_filtering/xbrz_freescale_frag.h"
#include "video_core/host_shaders/texture_filtering/y_gradient_frag.h"
#include "vk_blit_helper.h"

namespace Vulkan {

using Settings::TextureFilter;
using VideoCore::PixelFormat;

namespace {
struct PushConstants {
    std::array<float, 2> tex_scale;
    std::array<float, 2> tex_offset;
    /// The depth blit's: where the stencil copy begins and its row length (CopyStencil)
    std::array<s32, 2> stencil_at;
};

struct ComputeInfo {
    Common::Vec2i src_offset;
    Common::Vec2i dst_offset;
    Common::Vec2i src_extent;
    /// Where the stencil copy begins and its row length (CopyStencil)
    Common::Vec2i stencil_at;
};

inline constexpr vk::PushConstantRange COMPUTE_PUSH_CONSTANT_RANGE{
    .stageFlags = vk::ShaderStageFlagBits::eCompute,
    .offset = 0,
    .size = sizeof(ComputeInfo),
};

/// Matches RelayoutInfo in vulkan_relayout.comp
struct RelayoutInfo {
    Common::Vec2i dst_offset;
    Common::Vec2i dst_extent;
    s32 dst_eighths;
    s32 src_eighths_x;
    s32 src_eighths_y;
    s32 dst_width;
    s32 dst_height;
    s32 dst_tiled;
    s32 src_width;
    s32 src_height;
    s32 src_tiled;
    s32 pixel_delta;
    s32 first_pixel;
    s32 end_pixel;
    /// A depth source's: where the stencil copy begins and its row length (CopyStencil)
    Common::Vec2i stencil_at;
};

inline constexpr vk::PushConstantRange RELAYOUT_PUSH_CONSTANT_RANGE{
    .stageFlags = vk::ShaderStageFlagBits::eCompute,
    .offset = 0,
    .size = sizeof(RelayoutInfo),
};

// (The last binding of the first three is the stencil copied into a buffer, see CopyStencil.
// The one before it stays for the multisampled conversion, which samples the stencil.)
constexpr std::array<vk::DescriptorSetLayoutBinding, 4> COMPUTE_BINDINGS = {{
    {0, vk::DescriptorType::eSampledImage, 1, vk::ShaderStageFlagBits::eCompute},
    {1, vk::DescriptorType::eSampledImage, 1, vk::ShaderStageFlagBits::eCompute},
    {2, vk::DescriptorType::eStorageImage, 1, vk::ShaderStageFlagBits::eCompute},
    {3, vk::DescriptorType::eUniformTexelBuffer, 1, vk::ShaderStageFlagBits::eCompute},
}};

constexpr std::array<vk::DescriptorSetLayoutBinding, 4> COMPUTE_BUFFER_BINDINGS = {{
    {0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eCompute},
    {1, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eCompute},
    {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
    {3, vk::DescriptorType::eUniformTexelBuffer, 1, vk::ShaderStageFlagBits::eCompute},
}};

constexpr std::array<vk::DescriptorSetLayoutBinding, 3> TWO_TEXTURES_BINDINGS = {{
    {0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment},
    {1, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment},
    {2, vk::DescriptorType::eUniformTexelBuffer, 1, vk::ShaderStageFlagBits::eFragment},
}};

/// The most bytes of stencil copied for the shaders that read it at once (CopyStencil): the
/// largest depth buffer at the highest scale (1024x1024 at 4x) fits twice
constexpr u64 STENCIL_BUFFER_SIZE = 32ull << 20;

// Texture filtering descriptor set bindings
constexpr std::array<vk::DescriptorSetLayoutBinding, 1> SINGLE_TEXTURE_BINDINGS = {{
    {0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment},
}};

constexpr std::array<vk::DescriptorSetLayoutBinding, 3> THREE_TEXTURES_BINDINGS = {{
    {0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment},
    {1, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment},
    {2, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment},
}};

// Note: Removed FILTER_UTILITY_BINDINGS as texture filtering doesn't need shadow buffers

// Push constant structure for texture filtering
struct FilterPushConstants {
    std::array<float, 2> tex_scale;
    std::array<float, 2> tex_offset;
    float res_scale; // For xBRZ filter
};

inline constexpr vk::PushConstantRange FILTER_PUSH_CONSTANT_RANGE{
    .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
    .offset = 0,
    .size = sizeof(FilterPushConstants),
};
inline constexpr vk::PushConstantRange PUSH_CONSTANT_RANGE{
    .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
    .offset = 0,
    .size = sizeof(PushConstants),
};
constexpr vk::PipelineVertexInputStateCreateInfo PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO{
    .vertexBindingDescriptionCount = 0,
    .pVertexBindingDescriptions = nullptr,
    .vertexAttributeDescriptionCount = 0,
    .pVertexAttributeDescriptions = nullptr,
};
constexpr vk::PipelineInputAssemblyStateCreateInfo PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO{
    .topology = vk::PrimitiveTopology::eTriangleList,
    .primitiveRestartEnable = VK_FALSE,
};
constexpr vk::PipelineViewportStateCreateInfo PIPELINE_VIEWPORT_STATE_CREATE_INFO{
    .viewportCount = 1,
    .pViewports = nullptr,
    .scissorCount = 1,
    .pScissors = nullptr,
};
constexpr vk::PipelineRasterizationStateCreateInfo PIPELINE_RASTERIZATION_STATE_CREATE_INFO{
    .depthClampEnable = VK_FALSE,
    .rasterizerDiscardEnable = VK_FALSE,
    .polygonMode = vk::PolygonMode::eFill,
    .cullMode = vk::CullModeFlagBits::eBack,
    .frontFace = vk::FrontFace::eClockwise,
    .depthBiasEnable = VK_FALSE,
    .depthBiasConstantFactor = 0.0f,
    .depthBiasClamp = 0.0f,
    .depthBiasSlopeFactor = 0.0f,
    .lineWidth = 1.0f,
};
constexpr vk::PipelineMultisampleStateCreateInfo PIPELINE_MULTISAMPLE_STATE_CREATE_INFO{
    .rasterizationSamples = vk::SampleCountFlagBits::e1,
    .sampleShadingEnable = VK_FALSE,
    .minSampleShading = 0.0f,
    .pSampleMask = nullptr,
    .alphaToCoverageEnable = VK_FALSE,
    .alphaToOneEnable = VK_FALSE,
};
constexpr std::array DYNAMIC_STATES{
    vk::DynamicState::eViewport,
    vk::DynamicState::eScissor,
};
constexpr vk::PipelineDynamicStateCreateInfo PIPELINE_DYNAMIC_STATE_CREATE_INFO{
    .dynamicStateCount = static_cast<u32>(DYNAMIC_STATES.size()),
    .pDynamicStates = DYNAMIC_STATES.data(),
};

constexpr vk::PipelineColorBlendAttachmentState COLOR_BLEND_ATTACHMENT{
    .blendEnable = VK_FALSE,
    .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                      vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
};

constexpr vk::PipelineColorBlendStateCreateInfo PIPELINE_COLOR_BLEND_STATE_CREATE_INFO{
    .logicOpEnable = VK_FALSE,
    .attachmentCount = 1,
    .pAttachments = &COLOR_BLEND_ATTACHMENT,
};
constexpr vk::PipelineDepthStencilStateCreateInfo PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO{
    .depthTestEnable = VK_TRUE,
    .depthWriteEnable = VK_TRUE,
    .depthCompareOp = vk::CompareOp::eAlways,
    .depthBoundsTestEnable = VK_FALSE,
    .stencilTestEnable = VK_FALSE,
    .front = vk::StencilOpState{},
    .back = vk::StencilOpState{},
    .minDepthBounds = 0.0f,
    .maxDepthBounds = 0.0f,
};

template <vk::Filter filter>
inline constexpr vk::SamplerCreateInfo SAMPLER_CREATE_INFO{
    .magFilter = filter,
    .minFilter = filter,
    .mipmapMode = vk::SamplerMipmapMode::eNearest,
    .addressModeU = vk::SamplerAddressMode::eClampToEdge,
    .addressModeV = vk::SamplerAddressMode::eClampToEdge,
    .addressModeW = vk::SamplerAddressMode::eClampToEdge,
    .mipLodBias = 0.0f,
    .anisotropyEnable = VK_FALSE,
    .maxAnisotropy = 0.0f,
    .compareEnable = VK_FALSE,
    .compareOp = vk::CompareOp::eNever,
    .minLod = 0.0f,
    .maxLod = 0.0f,
    .borderColor = vk::BorderColor::eFloatOpaqueWhite,
    .unnormalizedCoordinates = VK_FALSE,
};

constexpr vk::PipelineLayoutCreateInfo PipelineLayoutCreateInfo(
    const vk::DescriptorSetLayout* set_layout, bool compute = false, bool filter = false) {
    return vk::PipelineLayoutCreateInfo{
        .setLayoutCount = 1,
        .pSetLayouts = set_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges =
            (compute ? &COMPUTE_PUSH_CONSTANT_RANGE
                     : (filter ? &FILTER_PUSH_CONSTANT_RANGE : &PUSH_CONSTANT_RANGE)),
    };
}

constexpr std::array<vk::PipelineShaderStageCreateInfo, 2> MakeStages(
    vk::ShaderModule vertex_shader, vk::ShaderModule fragment_shader) {
    return std::array{
        vk::PipelineShaderStageCreateInfo{
            .stage = vk::ShaderStageFlagBits::eVertex,
            .module = vertex_shader,
            .pName = "main",
        },
        vk::PipelineShaderStageCreateInfo{
            .stage = vk::ShaderStageFlagBits::eFragment,
            .module = fragment_shader,
            .pName = "main",
        },
    };
}

constexpr vk::PipelineShaderStageCreateInfo MakeStages(vk::ShaderModule compute_shader) {
    return vk::PipelineShaderStageCreateInfo{
        .stage = vk::ShaderStageFlagBits::eCompute,
        .module = compute_shader,
        .pName = "main",
    };
}

} // Anonymous namespace

BlitHelper::BlitHelper(const Instance& instance_, Scheduler& scheduler_,
                       RenderManager& renderpass_cache_, DescriptorUpdateQueue& update_queue_)
    : instance{instance_}, scheduler{scheduler_}, renderpass_cache{renderpass_cache_},
      update_queue{update_queue_}, device{instance.GetDevice()},
      compute_provider{instance, scheduler.GetMasterSemaphore(), COMPUTE_BINDINGS},
      compute_buffer_provider{instance, scheduler.GetMasterSemaphore(), COMPUTE_BUFFER_BINDINGS},
      two_textures_provider{instance, scheduler.GetMasterSemaphore(), TWO_TEXTURES_BINDINGS, 16},
      single_texture_provider{instance, scheduler.GetMasterSemaphore(), SINGLE_TEXTURE_BINDINGS,
                              16},
      three_textures_provider{instance, scheduler.GetMasterSemaphore(), THREE_TEXTURES_BINDINGS,
                              16},
      compute_pipeline_layout{
          device.createPipelineLayout(PipelineLayoutCreateInfo(&compute_provider.Layout(), true))},
      relayout_pipeline_layout{device.createPipelineLayout(vk::PipelineLayoutCreateInfo{
          .setLayoutCount = 1,
          .pSetLayouts = &compute_provider.Layout(),
          .pushConstantRangeCount = 1,
          .pPushConstantRanges = &RELAYOUT_PUSH_CONSTANT_RANGE,
      })},
      compute_buffer_pipeline_layout{device.createPipelineLayout(
          PipelineLayoutCreateInfo(&compute_buffer_provider.Layout(), true))},
      two_textures_pipeline_layout{
          device.createPipelineLayout(PipelineLayoutCreateInfo(&two_textures_provider.Layout()))},
      single_texture_pipeline_layout{device.createPipelineLayout(
          PipelineLayoutCreateInfo(&single_texture_provider.Layout(), false, true))},
      three_textures_pipeline_layout{device.createPipelineLayout(
          PipelineLayoutCreateInfo(&three_textures_provider.Layout(), false, true))},
      full_screen_vert{Compile(HostShaders::FULL_SCREEN_TRIANGLE_VERT,
                               vk::ShaderStageFlagBits::eVertex, device)},
      d24s8_to_rgba8_comp{Compile(HostShaders::VULKAN_D24S8_TO_RGBA8_COMP,
                                  vk::ShaderStageFlagBits::eCompute, device)},
      d24s8_to_rgba8_ms_comp{instance_.IsMultiSampleSupported()
                                 ? Compile(HostShaders::VULKAN_D24S8_TO_RGBA8_MS_COMP,
                                           vk::ShaderStageFlagBits::eCompute, device)
                                 : VK_NULL_HANDLE},
      depth_to_buffer_comp{Compile(HostShaders::VULKAN_DEPTH_TO_BUFFER_COMP,
                                   vk::ShaderStageFlagBits::eCompute, device)},
      relayout_color_comp{
          Compile(HostShaders::VULKAN_RELAYOUT_COMP, vk::ShaderStageFlagBits::eCompute, device)},
      relayout_depth_comp{Compile(HostShaders::VULKAN_RELAYOUT_COMP,
                                  vk::ShaderStageFlagBits::eCompute, device,
                                  "#define DEPTH_SOURCE\n")},
      relayout_rgb_comp{Compile(HostShaders::VULKAN_RELAYOUT_COMP,
                                vk::ShaderStageFlagBits::eCompute, device,
                                "#define RGB8_SOURCE\n")},
      blit_depth_stencil_frag{VK_NULL_HANDLE},
      // Texture filtering shader modules
      bicubic_frag{Compile(HostShaders::BICUBIC_FRAG, vk::ShaderStageFlagBits::eFragment, device)},
      scale_force_frag{
          Compile(HostShaders::SCALE_FORCE_FRAG, vk::ShaderStageFlagBits::eFragment, device)},
      xbrz_frag{
          Compile(HostShaders::XBRZ_FREESCALE_FRAG, vk::ShaderStageFlagBits::eFragment, device)},
      mmpx_frag{Compile(HostShaders::MMPX_FRAG, vk::ShaderStageFlagBits::eFragment, device)},
      refine_frag{Compile(HostShaders::REFINE_FRAG, vk::ShaderStageFlagBits::eFragment, device)},
      d24s8_to_rgba8_pipeline{MakeComputePipeline(d24s8_to_rgba8_comp, compute_pipeline_layout)},
      d24s8_to_rgba8_ms_pipeline{
          instance_.IsMultiSampleSupported()
              ? MakeComputePipeline(d24s8_to_rgba8_ms_comp, compute_pipeline_layout)
              : VK_NULL_HANDLE},
      depth_to_buffer_pipeline{
          MakeComputePipeline(depth_to_buffer_comp, compute_buffer_pipeline_layout)},
      relayout_color_pipeline{MakeComputePipeline(relayout_color_comp, relayout_pipeline_layout)},
      relayout_depth_pipeline{MakeComputePipeline(relayout_depth_comp, relayout_pipeline_layout)},
      relayout_rgb_pipeline{MakeComputePipeline(relayout_rgb_comp, relayout_pipeline_layout)},
      depth_blit_pipeline{VK_NULL_HANDLE},
      linear_sampler{device.createSampler(SAMPLER_CREATE_INFO<vk::Filter::eLinear>)},
      nearest_sampler{device.createSampler(SAMPLER_CREATE_INFO<vk::Filter::eNearest>)} {

    if (instance.IsShaderStencilExportSupported()) {
        blit_depth_stencil_frag = Compile(HostShaders::VULKAN_BLIT_DEPTH_STENCIL_FRAG,
                                          vk::ShaderStageFlagBits::eFragment, device);
        depth_blit_pipeline = MakeDepthStencilBlitPipeline(blit_depth_stencil_frag);
    }

    // The stencil read from a copy of it, as bytes: an image whose stencil is sampled is not
    // compressed on GPUs that sample it from depth and stencil as one (the Adreno 610)
    const u64 stencil_size = std::min<u64>(
        STENCIL_BUFFER_SIZE,
        instance.GetPhysicalDevice().getProperties().limits.maxTexelBufferElements);
    stencil_buffer = std::make_unique<StreamBuffer>(
        instance, scheduler,
        vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eUniformTexelBuffer,
        stencil_size, BufferType::Stream);
    stencil_capacity = stencil_size;
    stencil_view = device.createBufferView({
        .buffer = stencil_buffer->Handle(),
        .format = vk::Format::eR8Uint,
        .offset = 0,
        .range = VK_WHOLE_SIZE,
    });
    constexpr const char* BYTES = "#define STENCIL_BYTES\n";
    d24s8_to_rgba8_bytes_comp = Compile(HostShaders::VULKAN_D24S8_TO_RGBA8_COMP,
                                        vk::ShaderStageFlagBits::eCompute, device, BYTES);
    depth_to_buffer_bytes_comp = Compile(HostShaders::VULKAN_DEPTH_TO_BUFFER_COMP,
                                         vk::ShaderStageFlagBits::eCompute, device, BYTES);
    relayout_depth_bytes_comp =
        Compile(HostShaders::VULKAN_RELAYOUT_COMP, vk::ShaderStageFlagBits::eCompute, device,
                "#define DEPTH_SOURCE\n#define STENCIL_BYTES\n");
    d24s8_to_rgba8_bytes_pipeline =
        MakeComputePipeline(d24s8_to_rgba8_bytes_comp, compute_pipeline_layout);
    depth_to_buffer_bytes_pipeline =
        MakeComputePipeline(depth_to_buffer_bytes_comp, compute_buffer_pipeline_layout);
    relayout_depth_bytes_pipeline =
        MakeComputePipeline(relayout_depth_bytes_comp, relayout_pipeline_layout);
    if (instance.IsShaderStencilExportSupported()) {
        blit_depth_stencil_bytes_frag = Compile(HostShaders::VULKAN_BLIT_DEPTH_STENCIL_FRAG,
                                                vk::ShaderStageFlagBits::eFragment, device, BYTES);
        depth_blit_bytes_pipeline = MakeDepthStencilBlitPipeline(blit_depth_stencil_bytes_frag);
    }

    d16_to_rg8_comp =
        Compile(HostShaders::VULKAN_D16_TO_RG8_COMP, vk::ShaderStageFlagBits::eCompute, device);
    d16_to_rg8_pipeline = MakeComputePipeline(d16_to_rg8_comp, compute_pipeline_layout);

    if (instance.HasDebuggingToolAttached()) {
        SetObjectName(device, compute_pipeline_layout, "BlitHelper: compute_pipeline_layout");
        SetObjectName(device, compute_buffer_pipeline_layout,
                      "BlitHelper: compute_buffer_pipeline_layout");
        SetObjectName(device, two_textures_pipeline_layout,
                      "BlitHelper: two_textures_pipeline_layout");
        SetObjectName(device, single_texture_pipeline_layout,
                      "BlitHelper: single_texture_pipeline_layout");
        SetObjectName(device, three_textures_pipeline_layout,
                      "BlitHelper: three_textures_pipeline_layout");
        SetObjectName(device, full_screen_vert, "BlitHelper: full_screen_vert");
        SetObjectName(device, d24s8_to_rgba8_comp, "BlitHelper: d24s8_to_rgba8_comp");
        if (d24s8_to_rgba8_ms_comp) {
            SetObjectName(device, d24s8_to_rgba8_ms_comp, "BlitHelper: d24s8_to_rgba8_ms_comp");
        }
        SetObjectName(device, depth_to_buffer_comp, "BlitHelper: depth_to_buffer_comp");
        if (blit_depth_stencil_frag) {
            SetObjectName(device, blit_depth_stencil_frag, "BlitHelper: blit_depth_stencil_frag");
        }
        SetObjectName(device, d24s8_to_rgba8_pipeline, "BlitHelper: d24s8_to_rgba8_pipeline");
        if (d24s8_to_rgba8_ms_pipeline) {
            SetObjectName(device, d24s8_to_rgba8_ms_pipeline,
                          "BlitHelper: d24s8_to_rgba8_ms_pipeline");
        }
        SetObjectName(device, depth_to_buffer_pipeline, "BlitHelper: depth_to_buffer_pipeline");
        if (depth_blit_pipeline) {
            SetObjectName(device, depth_blit_pipeline, "BlitHelper: depth_blit_pipeline");
        }
        SetObjectName(device, linear_sampler, "BlitHelper: linear_sampler");
        SetObjectName(device, nearest_sampler, "BlitHelper: nearest_sampler");
    }
}

BlitHelper::~BlitHelper() {
    for (const auto& [_, pipeline] : filter_pipeline_cache) {
        device.destroyPipeline(pipeline);
    }
    filter_pipeline_cache.clear();
    device.destroyPipelineLayout(compute_pipeline_layout);
    device.destroyPipelineLayout(relayout_pipeline_layout);
    device.destroyPipelineLayout(compute_buffer_pipeline_layout);
    device.destroyPipelineLayout(two_textures_pipeline_layout);
    device.destroyPipelineLayout(single_texture_pipeline_layout);
    device.destroyPipelineLayout(three_textures_pipeline_layout);
    device.destroyShaderModule(full_screen_vert);
    device.destroyShaderModule(d24s8_to_rgba8_comp);
    if (d24s8_to_rgba8_ms_comp) {
        device.destroyShaderModule(d24s8_to_rgba8_ms_comp);
    }
    device.destroyShaderModule(depth_to_buffer_comp);
    device.destroyShaderModule(relayout_color_comp);
    device.destroyShaderModule(relayout_depth_comp);
    device.destroyShaderModule(relayout_rgb_comp);
    if (blit_depth_stencil_frag) {
        device.destroyShaderModule(blit_depth_stencil_frag);
    }
    // Destroy texture filtering shader modules
    device.destroyShaderModule(bicubic_frag);
    device.destroyShaderModule(scale_force_frag);
    device.destroyShaderModule(xbrz_frag);
    device.destroyShaderModule(mmpx_frag);
    device.destroyShaderModule(refine_frag);
    device.destroyPipeline(depth_to_buffer_pipeline);
    device.destroyPipeline(relayout_color_pipeline);
    device.destroyPipeline(relayout_depth_pipeline);
    device.destroyPipeline(relayout_rgb_pipeline);
    device.destroyPipeline(d24s8_to_rgba8_pipeline);
    if (d24s8_to_rgba8_ms_pipeline) {
        device.destroyPipeline(d24s8_to_rgba8_ms_pipeline);
    }
    device.destroyPipeline(depth_blit_pipeline);
    device.destroySampler(linear_sampler);
    device.destroySampler(nearest_sampler);
    device.destroyBufferView(stencil_view);
    device.destroyPipeline(d16_to_rg8_pipeline);
    device.destroyShaderModule(d16_to_rg8_comp);
    for (const vk::Pipeline pipeline :
         {d24s8_to_rgba8_bytes_pipeline, depth_to_buffer_bytes_pipeline,
          relayout_depth_bytes_pipeline, depth_blit_bytes_pipeline, rg8_to_d16_pipeline,
          rgba8_to_d24s8_pipeline}) {
        if (pipeline) {
            device.destroyPipeline(pipeline);
        }
    }
    for (const vk::ShaderModule module :
         {d24s8_to_rgba8_bytes_comp, depth_to_buffer_bytes_comp, relayout_depth_bytes_comp,
          blit_depth_stencil_bytes_frag, rg8_to_d16_frag, rgba8_to_d24s8_frag,
          rgba4_to_rgb5a1_frag}) {
        if (module) {
            device.destroyShaderModule(module);
        }
    }
}

void BindBlitState(vk::CommandBuffer cmdbuf, vk::PipelineLayout layout,
                   const VideoCore::TextureBlit& blit, const Surface& dest,
                   Common::Vec2i stencil_at = {}) {
    const vk::Offset2D offset{
        .x = std::min<s32>(blit.dst_rect.left, blit.dst_rect.right),
        .y = std::min<s32>(blit.dst_rect.bottom, blit.dst_rect.top),
    };
    const vk::Extent2D extent{
        .width = blit.dst_rect.GetWidth(),
        .height = blit.dst_rect.GetHeight(),
    };
    const vk::Viewport viewport{
        .x = static_cast<float>(offset.x),
        .y = static_cast<float>(offset.y),
        .width = static_cast<float>(extent.width),
        .height = static_cast<float>(extent.height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    const vk::Rect2D scissor{
        .offset = offset,
        .extent = extent,
    };
    const float scale_x = static_cast<float>(blit.src_rect.GetWidth());
    const float scale_y = static_cast<float>(blit.src_rect.GetHeight());
    const PushConstants push_constants{
        .tex_scale = {scale_x, scale_y},
        .tex_offset = {static_cast<float>(blit.src_rect.left),
                       static_cast<float>(blit.src_rect.bottom)},
        .stencil_at = {stencil_at.x, stencil_at.y},
    };
    cmdbuf.setViewport(0, viewport);
    cmdbuf.setScissor(0, scissor);
    cmdbuf.pushConstants(layout,
                         vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0,
                         sizeof(push_constants), &push_constants);
}

std::optional<Common::Vec2i> BlitHelper::CopyStencil(Surface& source) {
    if (!stencil_buffer || source.sample_count > 1) {
        return std::nullopt;
    }
    const vk::Extent2D extent = source.ImageExtent();
    const u64 size = u64{extent.width} * extent.height;
    // (Half the buffer at most, so that one copy never waits for the one before it)
    if (size == 0 || size > stencil_capacity / 2) {
        return std::nullopt;
    }
    const vk::Image image = source.Image();
    // (A depth and stencil image's copy begins at a multiple of four bytes)
    const auto [data, offset, wrapped] = stencil_buffer->Map(static_cast<u32>(size), 4);
    stencil_buffer->Commit(static_cast<u32>(size));

    renderpass_cache.EndRendering();
    scheduler.Record([image, extent, offset, buffer = stencil_buffer->Handle(),
                      aspect = source.Aspect(), access = source.AccessFlags(),
                      stages = source.PipelineStageFlags()](vk::CommandBuffer cmdbuf) {
        const vk::ImageSubresourceRange range = {
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        };
        const vk::ImageMemoryBarrier pre_barrier = {
            .srcAccessMask = access,
            .dstAccessMask = vk::AccessFlagBits::eTransferRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = range,
        };
        cmdbuf.pipelineBarrier(stages, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barrier);

        const vk::BufferImageCopy copy = {
            .bufferOffset = offset,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource{
                .aspectMask = vk::ImageAspectFlagBits::eStencil,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {extent.width, extent.height, 1},
        };
        cmdbuf.copyImageToBuffer(image, vk::ImageLayout::eGeneral, buffer, copy);

        // The copy is read by the shader that follows; the image is written again after it
        const vk::BufferMemoryBarrier buffer_barrier = {
            .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
            .dstAccessMask = vk::AccessFlagBits::eShaderRead,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = buffer,
            .offset = offset,
            .size = u64{extent.width} * extent.height,
        };
        const vk::ImageMemoryBarrier post_barrier = {
            .srcAccessMask = vk::AccessFlagBits::eNone,
            .dstAccessMask = access,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = range,
        };
        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                               stages | vk::PipelineStageFlagBits::eComputeShader |
                                   vk::PipelineStageFlagBits::eFragmentShader,
                               vk::DependencyFlagBits::eByRegion, {}, buffer_barrier,
                               post_barrier);
    });
    return Common::Vec2i{static_cast<int>(offset), static_cast<int>(extent.width)};
}

bool BlitHelper::BlitDepthStencil(Surface& source, Surface& dest,
                                  const VideoCore::TextureBlit& blit) {
    if (!instance.IsShaderStencilExportSupported()) {
        LOG_ERROR(Render_Vulkan, "Unable to emulate depth stencil images");
        return false;
    }

    const vk::Rect2D dst_render_area = {
        .offset = {0, 0},
        .extent = {dest.GetScaledWidth(), dest.GetScaledHeight()},
    };

    const auto stencil_at = depth_blit_bytes_pipeline ? CopyStencil(source) : std::nullopt;
    const auto descriptor_set = two_textures_provider.Commit();
    update_queue.AddImageSampler(descriptor_set, 0, 0, source.DepthView(), nearest_sampler);
    if (stencil_at) {
        update_queue.AddTexelBuffer(descriptor_set, 2, stencil_view);
    } else {
        update_queue.AddImageSampler(descriptor_set, 1, 0, source.StencilView(), nearest_sampler);
    }

    const RenderPass depth_pass = {
        .framebuffer = dest.Framebuffer(),
        .render_pass =
            renderpass_cache.GetRenderpass(PixelFormat::Invalid, dest.pixel_format, false),
        .render_area = dst_render_area,
    };
    renderpass_cache.BeginRendering(depth_pass);

    scheduler.Record([blit, descriptor_set, &dest, this, stencil_at](vk::CommandBuffer cmdbuf) {
        const vk::PipelineLayout layout = two_textures_pipeline_layout;

        cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics,
                            stencil_at ? depth_blit_bytes_pipeline : depth_blit_pipeline);
        cmdbuf.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout, 0, descriptor_set, {});
        BindBlitState(cmdbuf, layout, blit, dest, stencil_at.value_or(Common::Vec2i{}));
        cmdbuf.draw(3, 1, 0, 0);
    });
    scheduler.MakeDirty(StateFlags::Pipeline);
    return true;
}

bool BlitHelper::ConvertDS24S8ToRGBA8(Surface& source, Surface& dest,
                                      const VideoCore::TextureCopy& copy) {

    const bool multisample = (source.sample_count > 1) && (dest.sample_count > 1);
    const Type src_type = multisample ? Type::MultiSampled : Type::Current;

    if (multisample && !instance.IsMultiSampleSupported()) {
        LOG_ERROR(Render_Vulkan,
                  "Multisampled DS24S8->RGBA8 conversion is not supported on this device");
        return false;
    }
    // (The multisampled image's stencil is sampled: CopyStencil takes single-sampled ones)
    const auto stencil_at = multisample ? std::nullopt : CopyStencil(source);
    const auto pipeline = multisample  ? d24s8_to_rgba8_ms_pipeline
                          : stencil_at ? d24s8_to_rgba8_bytes_pipeline
                                       : d24s8_to_rgba8_pipeline;

    const auto descriptor_set = compute_provider.Commit();
    update_queue.AddImageSampler(descriptor_set, 0, 0, source.ImageView(ViewType::Depth, src_type),
                                 VK_NULL_HANDLE, vk::ImageLayout::eDepthStencilReadOnlyOptimal);
    if (stencil_at) {
        update_queue.AddTexelBuffer(descriptor_set, 3, stencil_view);
    } else {
        update_queue.AddImageSampler(descriptor_set, 1, 0,
                                     source.ImageView(ViewType::Stencil, src_type), VK_NULL_HANDLE,
                                     vk::ImageLayout::eDepthStencilReadOnlyOptimal);
    }
    update_queue.AddStorageImage(descriptor_set, 2, dest.ImageView(ViewType::Sample, src_type));

    renderpass_cache.EndRendering();

    scheduler.Record([this, pipeline, descriptor_set, copy, src_image = source.Image(src_type),
                      dst_image = dest.Image(src_type),
                      stencil_at = stencil_at.value_or(Common::Vec2i{})](vk::CommandBuffer cmdbuf) {
        const std::array pre_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eDepthStencilAttachmentWrite,
                .dstAccessMask = vk::AccessFlagBits::eShaderRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eDepthStencilReadOnlyOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange{
                    .aspectMask =
                        vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eNone,
                .dstAccessMask = vk::AccessFlagBits::eShaderWrite,
                .oldLayout = vk::ImageLayout::eUndefined,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            },
        };
        const std::array post_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eShaderRead,
                .dstAccessMask = vk::AccessFlagBits::eDepthStencilAttachmentWrite |
                                 vk::AccessFlagBits::eDepthStencilAttachmentRead,
                .oldLayout = vk::ImageLayout::eDepthStencilReadOnlyOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange{
                    .aspectMask =
                        vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eShaderWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange{
                    .aspectMask = vk::ImageAspectFlagBits::eColor,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            }};
        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eEarlyFragmentTests |
                                   vk::PipelineStageFlagBits::eLateFragmentTests,
                               vk::PipelineStageFlagBits::eComputeShader,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barriers);

        cmdbuf.bindDescriptorSets(vk::PipelineBindPoint::eCompute, compute_pipeline_layout, 0,
                                  descriptor_set, {});
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);

        const ComputeInfo info = {
            .src_offset = Common::Vec2i{static_cast<int>(copy.src_offset.x),
                                        static_cast<int>(copy.src_offset.y)},
            .dst_offset = Common::Vec2i{static_cast<int>(copy.dst_offset.x),
                                        static_cast<int>(copy.dst_offset.y)},
            .src_extent = Common::Vec2i{static_cast<int>(copy.extent.width),
                                        static_cast<int>(copy.extent.height)},
            .stencil_at = stencil_at,
        };
        cmdbuf.pushConstants(compute_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                             sizeof(info), &info);

        // (The host pixels of a tile are not a multiple of eight at every scale)
        cmdbuf.dispatch((copy.extent.width + 7) / 8, (copy.extent.height + 7) / 8, 1);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                               vk::PipelineStageFlagBits::eEarlyFragmentTests |
                                   vk::PipelineStageFlagBits::eLateFragmentTests |
                                   vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barriers);
    });

    if (multisample) {
        dest.MarkMsaaDirty();
        // Resolve the destination image if needed
        ResolveTexture(dest);
    }
    return true;
}

bool BlitHelper::ConvertD16ToRG8(Surface& source, Surface& dest,
                                 const VideoCore::TextureCopy& copy) {
    if (source.sample_count > 1 || dest.sample_count > 1) {
        return false;
    }
    const auto src_layout = vk::ImageLayout::eDepthStencilReadOnlyOptimal;

    const auto descriptor_set = compute_provider.Commit();
    // (An image of depth alone: its one view is the depth's)
    update_queue.AddImageSampler(descriptor_set, 0, 0, source.ImageView(), VK_NULL_HANDLE,
                                 src_layout);
    update_queue.AddStorageImage(descriptor_set, 2, dest.ImageView());

    const ComputeInfo info = {
        .src_offset = Common::Vec2i{static_cast<int>(copy.src_offset.x),
                                    static_cast<int>(copy.src_offset.y)},
        .dst_offset = Common::Vec2i{static_cast<int>(copy.dst_offset.x),
                                    static_cast<int>(copy.dst_offset.y)},
        .src_extent = Common::Vec2i{static_cast<int>(copy.extent.width),
                                    static_cast<int>(copy.extent.height)},
        .stencil_at = Common::Vec2i{},
    };

    renderpass_cache.EndRendering();

    scheduler.Record([this, descriptor_set, info, src_layout, src_aspect = source.Aspect(),
                      src_access = source.AccessFlags(), src_stages = source.PipelineStageFlags(),
                      src_image = source.Image(), dst_access = dest.AccessFlags(),
                      dst_stages = dest.PipelineStageFlags(),
                      dst_image = dest.Image()](vk::CommandBuffer cmdbuf) {
        const auto barrier = [](vk::Image image, vk::ImageAspectFlags aspect,
                                vk::AccessFlags from_access, vk::AccessFlags to_access,
                                vk::ImageLayout from_layout, vk::ImageLayout to_layout) {
            return vk::ImageMemoryBarrier{
                .srcAccessMask = from_access,
                .dstAccessMask = to_access,
                .oldLayout = from_layout,
                .newLayout = to_layout,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange{
                    .aspectMask = aspect,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            };
        };
        // The destination keeps its contents: only part of it is written.
        const std::array pre_barriers = {
            barrier(src_image, src_aspect, src_access, vk::AccessFlagBits::eShaderRead,
                    vk::ImageLayout::eGeneral, src_layout),
            barrier(dst_image, vk::ImageAspectFlagBits::eColor, dst_access,
                    vk::AccessFlagBits::eShaderWrite, vk::ImageLayout::eGeneral,
                    vk::ImageLayout::eGeneral),
        };
        const std::array post_barriers = {
            barrier(src_image, src_aspect, vk::AccessFlagBits::eShaderRead, src_access, src_layout,
                    vk::ImageLayout::eGeneral),
            barrier(dst_image, vk::ImageAspectFlagBits::eColor, vk::AccessFlagBits::eShaderWrite,
                    dst_access, vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral),
        };
        cmdbuf.pipelineBarrier(src_stages | dst_stages, vk::PipelineStageFlagBits::eComputeShader,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barriers);

        cmdbuf.bindDescriptorSets(vk::PipelineBindPoint::eCompute, compute_pipeline_layout, 0,
                                  descriptor_set, {});
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, d16_to_rg8_pipeline);
        cmdbuf.pushConstants(compute_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                             sizeof(info), &info);
        // (The host pixels of a tile are not a multiple of eight at every scale)
        cmdbuf.dispatch((info.src_extent.x + 7) / 8, (info.src_extent.y + 7) / 8, 1);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, src_stages | dst_stages,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barriers);
    });
    return true;
}

bool BlitHelper::ReinterpretColorPass(Surface& source, Surface& dest,
                                      const VideoCore::TextureCopy& copy, vk::Pipeline pipeline,
                                      vk::RenderPass renderpass) {
    if (source.sample_count > 1 || dest.sample_count > 1 || copy.src_level != 0 ||
        copy.dst_level != 0 || copy.extent.width == 0 || copy.extent.height == 0) {
        return false;
    }

    renderpass_cache.EndRendering();

    scheduler.Record([src_image = source.Image(), src_aspect = source.Aspect(),
                      src_access = source.AccessFlags(),
                      src_stages = source.PipelineStageFlags()](vk::CommandBuffer cmdbuf) {
        const vk::ImageMemoryBarrier barrier{
            .srcAccessMask = src_access,
            .dstAccessMask = vk::AccessFlagBits::eShaderRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = src_image,
            .subresourceRange{
                .aspectMask = src_aspect,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        };
        cmdbuf.pipelineBarrier(src_stages, vk::PipelineStageFlagBits::eFragmentShader,
                               vk::DependencyFlagBits::eByRegion, {}, {}, barrier);
    });

    const auto descriptor_set = single_texture_provider.Commit();
    update_queue.AddImageSampler(descriptor_set, 0, 0, source.ImageView(), nearest_sampler,
                                 vk::ImageLayout::eGeneral);

    const RenderPass pass{
        .framebuffer = dest.Framebuffer(),
        .render_pass = renderpass,
        .render_area =
            {
                .offset = {0, 0},
                .extent = {dest.GetScaledWidth(), dest.GetScaledHeight()},
            },
    };
    renderpass_cache.BeginRendering(pass);

    const vk::PipelineLayout layout = single_texture_pipeline_layout;
    scheduler.Record([pipeline, layout, descriptor_set, copy](vk::CommandBuffer cmdbuf) {
        const FilterPushConstants push_constants{
            .tex_scale = {static_cast<float>(copy.extent.width),
                          static_cast<float>(copy.extent.height)},
            .tex_offset = {static_cast<float>(copy.src_offset.x),
                           static_cast<float>(copy.src_offset.y)},
            .res_scale = 1.0f,
        };
        const vk::Viewport viewport{
            .x = static_cast<float>(copy.dst_offset.x),
            .y = static_cast<float>(copy.dst_offset.y),
            .width = static_cast<float>(copy.extent.width),
            .height = static_cast<float>(copy.extent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        const vk::Rect2D scissor{
            .offset = {static_cast<s32>(copy.dst_offset.x), static_cast<s32>(copy.dst_offset.y)},
            .extent = {copy.extent.width, copy.extent.height},
        };
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
        cmdbuf.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout, 0, descriptor_set, {});
        cmdbuf.pushConstants(layout, FILTER_PUSH_CONSTANT_RANGE.stageFlags,
                             FILTER_PUSH_CONSTANT_RANGE.offset, FILTER_PUSH_CONSTANT_RANGE.size,
                             &push_constants);
        cmdbuf.setViewport(0, viewport);
        cmdbuf.setScissor(0, scissor);
        cmdbuf.draw(3, 1, 0, 0);
    });
    renderpass_cache.EndRendering();
    scheduler.MakeDirty(StateFlags::Pipeline);
    return true;
}

bool BlitHelper::ConvertRG8ToD16(Surface& source, Surface& dest,
                                 const VideoCore::TextureCopy& copy) {
    if (source.sample_count > 1 || dest.sample_count > 1 || copy.src_level != 0 ||
        copy.dst_level != 0) {
        return false;
    }
    if (!rg8_to_d16_pipeline) {
        rg8_to_d16_frag = Compile(HostShaders::VULKAN_RG8_TO_D16_FRAG,
                                  vk::ShaderStageFlagBits::eFragment, device);
        rg8_to_d16_pipeline =
            MakeDepthReinterpretPipeline(rg8_to_d16_frag, PixelFormat::D16, false);
    }
    const auto renderpass =
        renderpass_cache.GetRenderpass(PixelFormat::Invalid, PixelFormat::D16, false);
    return ReinterpretColorPass(source, dest, copy, rg8_to_d16_pipeline, renderpass);
}

bool BlitHelper::ConvertRGBA8ToDS24S8(Surface& source, Surface& dest,
                                      const VideoCore::TextureCopy& copy) {
    if (!instance.IsShaderStencilExportSupported() || source.sample_count > 1 ||
        dest.sample_count > 1 || copy.src_level != 0 || copy.dst_level != 0) {
        return false;
    }
    if (!rgba8_to_d24s8_pipeline) {
        rgba8_to_d24s8_frag = Compile(HostShaders::VULKAN_RGBA8_TO_D24S8_FRAG,
                                      vk::ShaderStageFlagBits::eFragment, device);
        rgba8_to_d24s8_pipeline =
            MakeDepthReinterpretPipeline(rgba8_to_d24s8_frag, PixelFormat::D24S8, true);
    }
    const auto renderpass =
        renderpass_cache.GetRenderpass(PixelFormat::Invalid, PixelFormat::D24S8, false);
    return ReinterpretColorPass(source, dest, copy, rgba8_to_d24s8_pipeline, renderpass);
}

bool BlitHelper::ConvertRGBA4ToRGB5A1(Surface& source, Surface& dest,
                                      const VideoCore::TextureCopy& copy) {
    if (source.sample_count > 1 || dest.sample_count > 1 || copy.src_level != 0 ||
        copy.dst_level != 0) {
        return false;
    }
    if (!rgba4_to_rgb5a1_frag) {
        rgba4_to_rgb5a1_frag = Compile(HostShaders::VULKAN_RGBA4_TO_RGB5A1_FRAG,
                                       vk::ShaderStageFlagBits::eFragment, device);
    }
    const auto pipeline = MakeFilterPipeline(rgba4_to_rgb5a1_frag, single_texture_pipeline_layout,
                                             PixelFormat::RGB5A1);
    const auto renderpass =
        renderpass_cache.GetRenderpass(PixelFormat::RGB5A1, PixelFormat::Invalid, false);
    return ReinterpretColorPass(source, dest, copy, pipeline, renderpass);
}

bool BlitHelper::Relayout(Surface& source, Surface& dest,
                          const VideoCore::TextureRelayout& relayout) {
    const bool depth_source = source.type == VideoCore::SurfaceType::DepthStencil;
    const auto stencil_at = depth_source ? CopyStencil(source) : std::nullopt;
    const auto pipeline = depth_source ? (stencil_at ? relayout_depth_bytes_pipeline
                                                     : relayout_depth_pipeline)
                          : source.pixel_format == VideoCore::PixelFormat::RGB8
                              ? relayout_rgb_pipeline
                              : relayout_color_pipeline;
    const auto src_layout =
        depth_source ? vk::ImageLayout::eDepthStencilReadOnlyOptimal : vk::ImageLayout::eGeneral;

    const auto descriptor_set = compute_provider.Commit();
    if (depth_source) {
        update_queue.AddImageSampler(descriptor_set, 0, 0, source.ImageView(ViewType::Depth),
                                     VK_NULL_HANDLE, src_layout);
        if (stencil_at) {
            update_queue.AddTexelBuffer(descriptor_set, 3, stencil_view);
        } else {
            update_queue.AddImageSampler(descriptor_set, 1, 0,
                                         source.ImageView(ViewType::Stencil), VK_NULL_HANDLE,
                                         src_layout);
        }
    } else {
        // The second texture is not used; give it something valid all the same.
        update_queue.AddImageSampler(descriptor_set, 0, 0, source.ImageView(), VK_NULL_HANDLE,
                                     src_layout);
        update_queue.AddImageSampler(descriptor_set, 1, 0, source.ImageView(), VK_NULL_HANDLE,
                                     src_layout);
    }
    update_queue.AddStorageImage(descriptor_set, 2, dest.ImageView());

    const RelayoutInfo info = {
        .dst_offset = Common::Vec2i{static_cast<int>(relayout.dst_rect.left),
                                    static_cast<int>(relayout.dst_rect.bottom)},
        .dst_extent = Common::Vec2i{static_cast<int>(relayout.dst_rect.GetWidth()),
                                    static_cast<int>(relayout.dst_rect.GetHeight())},
        .dst_eighths = static_cast<s32>(dest.Scaling().EighthsX()),
        .src_eighths_x = static_cast<s32>(source.Scaling().EighthsX()),
        .src_eighths_y = static_cast<s32>(source.Scaling().EighthsY()),
        .dst_width = static_cast<s32>(dest.width),
        .dst_height = static_cast<s32>(dest.height),
        .dst_tiled = dest.is_tiled,
        .src_width = static_cast<s32>(source.width),
        .src_height = static_cast<s32>(source.height),
        .src_tiled = source.is_tiled,
        .pixel_delta = relayout.pixel_delta,
        .first_pixel = static_cast<s32>(relayout.first_pixel),
        .end_pixel = static_cast<s32>(relayout.end_pixel),
        .stencil_at = stencil_at.value_or(Common::Vec2i{}),
    };

    renderpass_cache.EndRendering();

    scheduler.Record([this, pipeline, descriptor_set, info, src_layout,
                      src_aspect = source.Aspect(), src_access = source.AccessFlags(),
                      src_stages = source.PipelineStageFlags(), src_image = source.Image(),
                      dst_access = dest.AccessFlags(), dst_stages = dest.PipelineStageFlags(),
                      dst_image = dest.Image()](vk::CommandBuffer cmdbuf) {
        const auto barrier = [](vk::Image image, vk::ImageAspectFlags aspect,
                                vk::AccessFlags from_access, vk::AccessFlags to_access,
                                vk::ImageLayout from_layout, vk::ImageLayout to_layout) {
            return vk::ImageMemoryBarrier{
                .srcAccessMask = from_access,
                .dstAccessMask = to_access,
                .oldLayout = from_layout,
                .newLayout = to_layout,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange{
                    .aspectMask = aspect,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            };
        };
        // The destination keeps its contents: only part of it is written.
        const std::array pre_barriers = {
            barrier(src_image, src_aspect, src_access, vk::AccessFlagBits::eShaderRead,
                    vk::ImageLayout::eGeneral, src_layout),
            barrier(dst_image, vk::ImageAspectFlagBits::eColor, dst_access,
                    vk::AccessFlagBits::eShaderWrite, vk::ImageLayout::eGeneral,
                    vk::ImageLayout::eGeneral),
        };
        const std::array post_barriers = {
            barrier(src_image, src_aspect, vk::AccessFlagBits::eShaderRead, src_access, src_layout,
                    vk::ImageLayout::eGeneral),
            barrier(dst_image, vk::ImageAspectFlagBits::eColor, vk::AccessFlagBits::eShaderWrite,
                    dst_access, vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral),
        };
        cmdbuf.pipelineBarrier(src_stages | dst_stages, vk::PipelineStageFlagBits::eComputeShader,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barriers);

        cmdbuf.bindDescriptorSets(vk::PipelineBindPoint::eCompute, relayout_pipeline_layout, 0,
                                  descriptor_set, {});
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmdbuf.pushConstants(relayout_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                             sizeof(info), &info);
        cmdbuf.dispatch((info.dst_extent.x + 7) / 8, (info.dst_extent.y + 7) / 8, 1);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, src_stages | dst_stages,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barriers);
    });
    return true;
}

bool BlitHelper::DepthToBuffer(Surface& source, vk::Buffer buffer,
                               const VideoCore::BufferTextureCopy& copy) {
    const auto stencil_at = CopyStencil(source);
    const auto descriptor_set = compute_buffer_provider.Commit();
    update_queue.AddImageSampler(descriptor_set, 0, 0, source.DepthView(), nearest_sampler,
                                 vk::ImageLayout::eDepthStencilReadOnlyOptimal);
    if (stencil_at) {
        update_queue.AddTexelBuffer(descriptor_set, 3, stencil_view);
    } else {
        update_queue.AddImageSampler(descriptor_set, 1, 0, source.StencilView(), nearest_sampler,
                                     vk::ImageLayout::eDepthStencilReadOnlyOptimal);
    }
    update_queue.AddBuffer(descriptor_set, 2, buffer, copy.buffer_offset, copy.buffer_size,
                           vk::DescriptorType::eStorageBuffer);

    renderpass_cache.EndRendering();
    scheduler.Record([this, descriptor_set, copy, src_image = source.Image(),
                      extent = source.RealExtent(false),
                      pipeline = stencil_at ? depth_to_buffer_bytes_pipeline
                                            : depth_to_buffer_pipeline,
                      stencil_at = stencil_at.value_or(Common::Vec2i{})](vk::CommandBuffer cmdbuf) {
        const vk::ImageMemoryBarrier pre_barrier = {
            .srcAccessMask = vk::AccessFlagBits::eDepthStencilAttachmentWrite,
            .dstAccessMask = vk::AccessFlagBits::eShaderRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eDepthStencilReadOnlyOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = src_image,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil,
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        };
        const vk::ImageMemoryBarrier post_barrier = {
            .srcAccessMask = vk::AccessFlagBits::eShaderRead,
            .dstAccessMask = vk::AccessFlagBits::eDepthStencilAttachmentWrite |
                             vk::AccessFlagBits::eDepthStencilAttachmentRead,
            .oldLayout = vk::ImageLayout::eDepthStencilReadOnlyOptimal,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = src_image,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil,
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        };
        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eEarlyFragmentTests |
                                   vk::PipelineStageFlagBits::eLateFragmentTests,
                               vk::PipelineStageFlagBits::eComputeShader,
                               vk::DependencyFlagBits::eByRegion, {}, {}, pre_barrier);

        cmdbuf.bindDescriptorSets(vk::PipelineBindPoint::eCompute, compute_buffer_pipeline_layout,
                                  0, descriptor_set, {});
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);

        const ComputeInfo info = {
            .src_offset = Common::Vec2i{static_cast<int>(copy.texture_rect.left),
                                        static_cast<int>(copy.texture_rect.bottom)},
            .src_extent =
                Common::Vec2i{static_cast<int>(extent.width), static_cast<int>(extent.height)},
            .stencil_at = stencil_at,
        };
        cmdbuf.pushConstants(compute_buffer_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                             sizeof(ComputeInfo), &info);

        cmdbuf.dispatch(copy.texture_rect.GetWidth() / 8, copy.texture_rect.GetHeight() / 8, 1);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                               vk::PipelineStageFlagBits::eEarlyFragmentTests |
                                   vk::PipelineStageFlagBits::eLateFragmentTests |
                                   vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, post_barrier);
    });
    return true;
}

void BlitHelper::ResolveTexture(Surface& surface) {
    surface.ClearMsaaDirty();
    if (surface.Aspect() != vk::ImageAspectFlagBits::eColor) {
        return;
    }

    scheduler.Record([width = surface.GetScaledWidth(), height = surface.GetScaledHeight(),
                      aspect = surface.Aspect(), access_flags = surface.AccessFlags(),
                      pipeline_state_flags = surface.PipelineStageFlags(),
                      msaa_image = surface.Image(Type::MultiSampled),
                      dest_image = surface.Image()](vk::CommandBuffer cmdbuf) {
        const vk::ImageResolve resolve_area = {
            .srcSubresource{
                .aspectMask = aspect,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .srcOffset = {},
            .dstSubresource{
                .aspectMask = aspect,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .dstOffset = {},
            .extent{
                .width = width,
                .height = height,
                .depth = 1,
            },
        };

        const vk::ImageSubresourceRange subresource_range = vk::ImageSubresourceRange{
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        };

        const std::array read_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = access_flags,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = msaa_image,
                .subresourceRange = subresource_range,
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = access_flags,
                .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dest_image,
                .subresourceRange = subresource_range,
            },
        };
        const std::array write_barriers = {
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferRead,
                .dstAccessMask = access_flags,
                .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = msaa_image,
                .subresourceRange = subresource_range,
            },
            vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = access_flags,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dest_image,
                .subresourceRange = subresource_range,
            },
        };

        cmdbuf.pipelineBarrier(pipeline_state_flags, vk::PipelineStageFlagBits::eTransfer,
                               vk::DependencyFlagBits::eByRegion, {}, {}, read_barriers);

        cmdbuf.resolveImage(msaa_image, vk::ImageLayout::eTransferSrcOptimal, dest_image,
                            vk::ImageLayout::eTransferDstOptimal, resolve_area);

        cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, pipeline_state_flags,
                               vk::DependencyFlagBits::eByRegion, {}, {}, write_barriers);
    });
}

vk::Pipeline BlitHelper::MakeComputePipeline(vk::ShaderModule shader, vk::PipelineLayout layout) {
    const vk::ComputePipelineCreateInfo compute_info = {
        .stage = MakeStages(shader),
        .layout = layout,
    };

    if (const auto result = device.createComputePipeline({}, compute_info);
        result.result == vk::Result::eSuccess) {
        return result.value;
    } else {
        LOG_CRITICAL(Render_Vulkan, "Compute pipeline creation failed!");
        UNREACHABLE();
    }
}

vk::Pipeline BlitHelper::MakeDepthStencilBlitPipeline(vk::ShaderModule fragment_shader) {
    const std::array stages = MakeStages(full_screen_vert, fragment_shader);
    const auto renderpass = renderpass_cache.GetRenderpass(VideoCore::PixelFormat::Invalid,
                                                           VideoCore::PixelFormat::D24S8, false);
    vk::GraphicsPipelineCreateInfo depth_stencil_info = {
        .stageCount = static_cast<u32>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pInputAssemblyState = &PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pTessellationState = nullptr,
        .pViewportState = &PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pRasterizationState = &PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pMultisampleState = &PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pDepthStencilState = &PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .pColorBlendState = &PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pDynamicState = &PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .layout = two_textures_pipeline_layout,
        .renderPass = renderpass,
    };

    if (const auto result = device.createGraphicsPipeline({}, depth_stencil_info);
        result.result == vk::Result::eSuccess) {
        return result.value;
    } else {
        LOG_CRITICAL(Render_Vulkan, "Depth stencil blit pipeline creation failed!");
        UNREACHABLE();
    }
    return VK_NULL_HANDLE;
}

vk::Pipeline BlitHelper::MakeDepthReinterpretPipeline(vk::ShaderModule fragment_shader,
                                                      VideoCore::PixelFormat depth_format,
                                                      bool write_stencil) {
    const std::array stages = MakeStages(full_screen_vert, fragment_shader);
    const auto renderpass =
        renderpass_cache.GetRenderpass(VideoCore::PixelFormat::Invalid, depth_format, false);
    const vk::StencilOpState stencil_write_op{
        .failOp = vk::StencilOp::eReplace,
        .passOp = vk::StencilOp::eReplace,
        .depthFailOp = vk::StencilOp::eReplace,
        .compareOp = vk::CompareOp::eAlways,
        .compareMask = 0xFF,
        .writeMask = 0xFF,
        .reference = 0,
    };
    const vk::PipelineDepthStencilStateCreateInfo depth_stencil_state{
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = vk::CompareOp::eAlways,
        .depthBoundsTestEnable = VK_FALSE,
        .stencilTestEnable = write_stencil ? VK_TRUE : VK_FALSE,
        .front = write_stencil ? stencil_write_op : vk::StencilOpState{},
        .back = write_stencil ? stencil_write_op : vk::StencilOpState{},
        .minDepthBounds = 0.0f,
        .maxDepthBounds = 0.0f,
    };
    const vk::PipelineColorBlendStateCreateInfo no_color_blend{
        .logicOpEnable = VK_FALSE,
        .attachmentCount = 0,
        .pAttachments = nullptr,
    };
    const vk::GraphicsPipelineCreateInfo pipeline_info{
        .stageCount = static_cast<u32>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pInputAssemblyState = &PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pTessellationState = nullptr,
        .pViewportState = &PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pRasterizationState = &PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pMultisampleState = &PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pDepthStencilState = &depth_stencil_state,
        .pColorBlendState = &no_color_blend,
        .pDynamicState = &PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .layout = single_texture_pipeline_layout,
        .renderPass = renderpass,
    };

    if (const auto result = device.createGraphicsPipeline({}, pipeline_info);
        result.result == vk::Result::eSuccess) {
        return result.value;
    } else {
        LOG_CRITICAL(Render_Vulkan, "Depth reinterpret pipeline creation failed!");
        UNREACHABLE();
    }
    return VK_NULL_HANDLE;
}

bool BlitHelper::Filter(Surface& surface, const VideoCore::TextureBlit& blit) {
    const auto filter = Settings::values.texture_filter.GetValue();
    if (filter == Settings::TextureFilter::NoFilter) {
        return false;
    }
    if (blit.src_level != 0) {
        return true;
    }

    switch (filter) {
    case TextureFilter::Anime4K:
        FilterAnime4K(surface, blit);
        break;
    case TextureFilter::Bicubic:
        FilterBicubic(surface, blit);
        break;
    case TextureFilter::ScaleForce:
        FilterScaleForce(surface, blit);
        break;
    case TextureFilter::xBRZ:
        FilterXbrz(surface, blit);
        break;
    case TextureFilter::MMPX:
        FilterMMPX(surface, blit);
        break;
    default:
        LOG_ERROR(Render_Vulkan, "Unknown texture filter {}", filter);
        return false;
    }
    return true;
}

void BlitHelper::FilterAnime4K(Surface& surface, const VideoCore::TextureBlit& blit) {
    auto pipeline =
        MakeFilterPipeline(refine_frag, three_textures_pipeline_layout, surface.pixel_format);
    FilterPassThreeTextures(surface, pipeline, three_textures_pipeline_layout, blit);
}

void BlitHelper::FilterBicubic(Surface& surface, const VideoCore::TextureBlit& blit) {
    auto pipeline =
        MakeFilterPipeline(bicubic_frag, single_texture_pipeline_layout, surface.pixel_format);
    FilterPass(surface, pipeline, single_texture_pipeline_layout, blit);
}

void BlitHelper::FilterScaleForce(Surface& surface, const VideoCore::TextureBlit& blit) {
    auto pipeline =
        MakeFilterPipeline(scale_force_frag, single_texture_pipeline_layout, surface.pixel_format);
    FilterPass(surface, pipeline, single_texture_pipeline_layout, blit);
}

void BlitHelper::FilterXbrz(Surface& surface, const VideoCore::TextureBlit& blit) {
    auto pipeline =
        MakeFilterPipeline(xbrz_frag, single_texture_pipeline_layout, surface.pixel_format);
    FilterPass(surface, pipeline, single_texture_pipeline_layout, blit);
}

void BlitHelper::FilterMMPX(Surface& surface, const VideoCore::TextureBlit& blit) {
    auto pipeline =
        MakeFilterPipeline(mmpx_frag, single_texture_pipeline_layout, surface.pixel_format);
    FilterPass(surface, pipeline, single_texture_pipeline_layout, blit);
}

vk::Pipeline BlitHelper::MakeFilterPipeline(vk::ShaderModule fragment_shader,
                                            vk::PipelineLayout layout,
                                            VideoCore::PixelFormat color_format) {

    const VkShaderModule c_shader = static_cast<VkShaderModule>(fragment_shader);
    const VkPipelineLayout c_layout = static_cast<VkPipelineLayout>(layout);
    const u64 cache_key = Common::HashCombine(
        Common::HashCombine(static_cast<u64>(reinterpret_cast<uintptr_t>(c_shader)),
                            static_cast<u64>(reinterpret_cast<uintptr_t>(c_layout))),
        static_cast<u64>(color_format));

    if (const auto it = filter_pipeline_cache.find(cache_key); it != filter_pipeline_cache.end()) {
        return it->second;
    }

    const std::array stages = MakeStages(full_screen_vert, fragment_shader);
    // Use the provided color format for render pass compatibility
    const auto renderpass =
        renderpass_cache.GetRenderpass(color_format, VideoCore::PixelFormat::Invalid, false);

    vk::GraphicsPipelineCreateInfo pipeline_info = {
        .stageCount = static_cast<u32>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pInputAssemblyState = &PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pTessellationState = nullptr,
        .pViewportState = &PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pRasterizationState = &PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pMultisampleState = &PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pDepthStencilState = nullptr,
        .pColorBlendState = &PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pDynamicState = &PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .layout = layout,
        .renderPass = renderpass,
    };

    if (const auto result = device.createGraphicsPipeline({}, pipeline_info);
        result.result == vk::Result::eSuccess) {
        const vk::Pipeline pipeline = result.value;
        filter_pipeline_cache.emplace(cache_key, pipeline);
        return pipeline;
    } else {
        LOG_CRITICAL(Render_Vulkan, "Filter pipeline creation failed!");
        UNREACHABLE();
    }
}

void BlitHelper::FilterPass(Surface& surface, vk::Pipeline pipeline, vk::PipelineLayout layout,
                            const VideoCore::TextureBlit& blit) {
    const auto texture_descriptor_set = single_texture_provider.Commit();
    update_queue.AddImageSampler(texture_descriptor_set, 0, 0,
                                 surface.ImageView(ViewType::Sample, Type::Base), linear_sampler,
                                 vk::ImageLayout::eGeneral);

    const auto renderpass = renderpass_cache.GetRenderpass(surface.pixel_format,
                                                           VideoCore::PixelFormat::Invalid, false);

    const RenderPass render_pass = {
        .framebuffer = surface.Framebuffer(),
        .render_pass = renderpass,
        .render_area =
            {
                .offset = {0, 0},
                .extent = {surface.GetScaledWidth(), surface.GetScaledHeight()},
            },
    };
    renderpass_cache.BeginRendering(render_pass);
    const float src_scale = surface.GetResScale().Factor();
    // Calculate normalized texture coordinates like OpenGL does
    const auto src_extent = surface.RealExtent(false); // Get unscaled texture extent
    const float tex_scale_x =
        static_cast<float>(blit.src_rect.GetWidth()) / static_cast<float>(src_extent.width);
    const float tex_scale_y =
        static_cast<float>(blit.src_rect.GetHeight()) / static_cast<float>(src_extent.height);
    const float tex_offset_x =
        static_cast<float>(blit.src_rect.left) / static_cast<float>(src_extent.width);
    const float tex_offset_y =
        static_cast<float>(blit.src_rect.bottom) / static_cast<float>(src_extent.height);

    scheduler.Record([pipeline, layout, texture_descriptor_set, blit, tex_scale_x, tex_scale_y,
                      tex_offset_x, tex_offset_y, src_scale](vk::CommandBuffer cmdbuf) {
        const FilterPushConstants push_constants{.tex_scale = {tex_scale_x, tex_scale_y},
                                                 .tex_offset = {tex_offset_x, tex_offset_y},
                                                 .res_scale = src_scale};

        cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);

        // Bind single texture descriptor set
        cmdbuf.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout, 0,
                                  texture_descriptor_set, {});

        cmdbuf.pushConstants(layout, FILTER_PUSH_CONSTANT_RANGE.stageFlags,
                             FILTER_PUSH_CONSTANT_RANGE.offset, FILTER_PUSH_CONSTANT_RANGE.size,
                             &push_constants);

        // Set up viewport and scissor for filtering (don't use BindBlitState as it overwrites
        // push constants)
        const vk::Offset2D offset{
            .x = std::min<s32>(blit.dst_rect.left, blit.dst_rect.right),
            .y = std::min<s32>(blit.dst_rect.bottom, blit.dst_rect.top),
        };
        const vk::Extent2D extent{
            .width = blit.dst_rect.GetWidth(),
            .height = blit.dst_rect.GetHeight(),
        };
        const vk::Viewport viewport{
            .x = static_cast<float>(offset.x),
            .y = static_cast<float>(offset.y),
            .width = static_cast<float>(extent.width),
            .height = static_cast<float>(extent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        const vk::Rect2D scissor{
            .offset = offset,
            .extent = extent,
        };
        cmdbuf.setViewport(0, viewport);
        cmdbuf.setScissor(0, scissor);
        cmdbuf.draw(3, 1, 0, 0);
    });
    scheduler.MakeDirty(StateFlags::Pipeline);
}

void BlitHelper::FilterPassThreeTextures(Surface& surface, vk::Pipeline pipeline,
                                         vk::PipelineLayout layout,
                                         const VideoCore::TextureBlit& blit) {
    const auto texture_descriptor_set = three_textures_provider.Commit();

    update_queue.AddImageSampler(texture_descriptor_set, 0, 0,
                                 surface.ImageView(ViewType::Sample, Type::Base), linear_sampler,
                                 vk::ImageLayout::eGeneral);
    update_queue.AddImageSampler(texture_descriptor_set, 1, 0,
                                 surface.ImageView(ViewType::Sample, Type::Base), linear_sampler,
                                 vk::ImageLayout::eGeneral);
    update_queue.AddImageSampler(texture_descriptor_set, 2, 0,
                                 surface.ImageView(ViewType::Sample, Type::Base), linear_sampler,
                                 vk::ImageLayout::eGeneral);

    const auto renderpass = renderpass_cache.GetRenderpass(surface.pixel_format,
                                                           VideoCore::PixelFormat::Invalid, false);

    const RenderPass render_pass = {
        .framebuffer = surface.Framebuffer(),
        .render_pass = renderpass,
        .render_area =
            {
                .offset = {0, 0},
                .extent = {surface.GetScaledWidth(), surface.GetScaledHeight()},
            },
    };
    renderpass_cache.BeginRendering(render_pass);

    const float src_scale = surface.GetResScale().Factor();
    // Calculate normalized texture coordinates like OpenGL does
    const auto src_extent = surface.RealExtent(false); // Get unscaled texture extent
    const float tex_scale_x =
        static_cast<float>(blit.src_rect.GetWidth()) / static_cast<float>(src_extent.width);
    const float tex_scale_y =
        static_cast<float>(blit.src_rect.GetHeight()) / static_cast<float>(src_extent.height);
    const float tex_offset_x =
        static_cast<float>(blit.src_rect.left) / static_cast<float>(src_extent.width);
    const float tex_offset_y =
        static_cast<float>(blit.src_rect.bottom) / static_cast<float>(src_extent.height);

    scheduler.Record([pipeline, layout, texture_descriptor_set, blit, tex_scale_x, tex_scale_y,
                      tex_offset_x, tex_offset_y, src_scale](vk::CommandBuffer cmdbuf) {
        const FilterPushConstants push_constants{.tex_scale = {tex_scale_x, tex_scale_y},
                                                 .tex_offset = {tex_offset_x, tex_offset_y},
                                                 .res_scale = src_scale};

        cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);

        // Bind single texture descriptor set
        cmdbuf.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout, 0,
                                  texture_descriptor_set, {});

        cmdbuf.pushConstants(layout, FILTER_PUSH_CONSTANT_RANGE.stageFlags,
                             FILTER_PUSH_CONSTANT_RANGE.offset, FILTER_PUSH_CONSTANT_RANGE.size,
                             &push_constants);

        // Set up viewport and scissor using safe viewport like working filters
        const vk::Offset2D offset{
            .x = std::min<s32>(blit.dst_rect.left, blit.dst_rect.right),
            .y = std::min<s32>(blit.dst_rect.bottom, blit.dst_rect.top),
        };
        const vk::Extent2D extent{
            .width = blit.dst_rect.GetWidth(),
            .height = blit.dst_rect.GetHeight(),
        };
        const vk::Viewport viewport{
            .x = static_cast<float>(offset.x),
            .y = static_cast<float>(offset.y),
            .width = static_cast<float>(extent.width),
            .height = static_cast<float>(extent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        const vk::Rect2D scissor{
            .offset = offset,
            .extent = extent,
        };
        cmdbuf.setViewport(0, viewport);
        cmdbuf.setScissor(0, scissor);
        cmdbuf.draw(3, 1, 0, 0);
    });
    scheduler.MakeDirty(StateFlags::Pipeline);
}

} // namespace Vulkan
