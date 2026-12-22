// Copyright 2022-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <span>

#include "video_core/pica/regs_pipeline.h"
#include "video_core/rasterizer_cache/pixel_format.h"
#include "video_core/renderer_vulkan/vk_memory_budget_policy.h"
#include "video_core/renderer_vulkan/vk_platform.h"

namespace Frontend {
class EmuWindow;
}

namespace VideoCore {
enum class CustomPixelFormat : u32;
}

VK_DEFINE_HANDLE(VmaAllocator)

namespace Vulkan {

class ImageMemory;

struct FormatTraits {
    bool transfer_support = false;
    bool blit_support = false;
    bool attachment_support = false;
    bool storage_support = false;
    bool needs_conversion = false;
    bool needs_emulation = false;
    vk::ImageUsageFlags usage{};
    vk::ImageAspectFlags aspect{};
    vk::Format native = vk::Format::eUndefined;

    auto operator<=>(const FormatTraits&) const = default;
};

class Instance {
public:
    struct NoInit {};
    explicit Instance(bool validation = false, bool dump_command_buffers = false);
    explicit Instance(Frontend::EmuWindow& window, u32 physical_device_index);
    explicit Instance(NoInit) {} // For LibRetro inheritance - does minimal setup
    virtual ~Instance();

    /// Returns the FormatTraits struct for the provided pixel format
    const FormatTraits& GetTraits(VideoCore::PixelFormat pixel_format) const;
    const FormatTraits& GetTraits(VideoCore::CustomPixelFormat pixel_format) const;

    /// Returns the FormatTraits struct for the provided attribute format and count
    const FormatTraits& GetTraits(Pica::PipelineRegs::VertexAttributeFormat format,
                                  u32 count) const;

    const std::array<FormatTraits, 16>& GetAllTraits() const {
        return attrib_table;
    }

    /// Returns a formatted string for the driver version
    std::string GetDriverVersionName();

    /// Returns the Vulkan instance
    virtual vk::Instance GetInstance() const {
        return *instance;
    }

    /// Returns the current physical device
    vk::PhysicalDevice GetPhysicalDevice() const {
        return physical_device;
    }

    /// Returns the Vulkan device
    virtual vk::Device GetDevice() const {
        return *device;
    }

    /// Returns the VMA allocator handle
    VmaAllocator GetAllocator() const {
        return allocator;
    }

    /// Where the images of surfaces get their memory, or null: from the allocator
    ImageMemory* Images() const {
        return image_memory;
    }

    /// Returns a list of the available physical devices
    std::span<const vk::PhysicalDevice> GetPhysicalDevices() const {
        return physical_devices;
    }

    /// Retrieve queue information
    u32 GetGraphicsQueueFamilyIndex() const {
        return queue_family_index;
    }

    u32 GetPresentQueueFamilyIndex() const {
        return queue_family_index;
    }

    vk::Queue GetGraphicsQueue() const {
        return graphics_queue;
    }

    vk::Queue GetPresentQueue() const {
        return present_queue;
    }

    /// Whether images are handed to the display on another queue than rendering is submitted to
    bool HasSeparatePresentQueue() const {
        return separate_present_queue;
    }

    /// Returns true when a known debugging tool is attached.
    bool HasDebuggingToolAttached() const {
        return has_renderdoc || has_nsight_graphics;
    }

    /// Returns true when VK_EXT_debug_utils is supported.
    bool IsExtDebugUtilsSupported() const {
        return debug_utils_supported;
    }

    /// Returns true if logic operations need shader emulation
    bool NeedsLogicOpEmulation() const {
        return !features.logicOp;
    }

    bool UseGeometryShaders() const {
#ifdef __ANDROID__
        // Geometry shaders are extremely expensive on tilers to avoid them at all
        // cost even if it hurts accuracy somewhat. TODO: Make this an option
        return false;
#else
        return features.geometryShader;
#endif
    }

    /// Returns true if anisotropic filtering is supported
    bool IsAnisotropicFilteringSupported() const {
        return features.samplerAnisotropy;
    }

    /// Returns true when VK_KHR_timeline_semaphore is supported
    bool IsTimelineSemaphoreSupported() const {
        return timeline_semaphores;
    }

    /// Returns true when VK_EXT_extended_dynamic_state is supported
    bool IsExtendedDynamicStateSupported() const {
        return extended_dynamic_state;
    }

    /// Returns true when VK_EXT_custom_border_color is supported
    bool IsCustomBorderColorSupported() const {
        return custom_border_color;
    }

    /// Returns true when VK_EXT_index_type_uint8 is supported
    bool IsIndexTypeUint8Supported() const {
        return index_type_uint8;
    }

    /// Returns true when VK_EXT_robustness2 is supported
    bool IsNullDescriptorSupported() const {
        return null_descriptor;
    }

    /// Returns true when VK_EXT_fragment_shader_interlock is supported
    bool IsFragmentShaderInterlockSupported() const {
        return fragment_shader_interlock;
    }

    /// Returns true when VK_KHR_image_format_list is supported
    bool IsImageFormatListSupported() const {
        return image_format_list;
    }

    /// Returns true when VK_EXT_separate_stencil_usage is supported: the stencil of a depth
    /// image can then be declared for other uses than its depth
    bool IsSeparateStencilUsageSupported() const {
        return separate_stencil_usage;
    }

    /// The traits of an image that holds ETC1 blocks (ETC2 RGB8: sampled, copied, and a blit's
    /// source), or none where the device cannot (VideoCore::SurfaceBase::keeps_etc_blocks)
    const FormatTraits* GetEtcBlockTraits() const {
        return etc_block_traits.native != vk::Format::eUndefined ? &etc_block_traits : nullptr;
    }

    /// Returns true when VK_GOOGLE_display_timing is supported
    bool IsDisplayTimingSupported() const {
        return display_timing;
    }

    /// Returns true when pipelines can be put together from separately built parts without
    /// compiling anything again (VK_EXT_graphics_pipeline_library with fast linking)
    bool IsGraphicsPipelineLibrarySupported() const {
        return graphics_pipeline_library;
    }

    /// Returns true when VK_EXT_pipeline_creation_feedback is in use (profiling builds)
    bool IsPipelineCreationFeedbackSupported() const {
        return pipeline_creation_feedback;
    }

    /// How large a square of pixels a pipeline can have one fragment shade, as the logarithm of
    /// its side: 0 a pixel (no VK_KHR_fragment_shading_rate), 1 two by two, 2 four by four
    u32 MaxShadingRateLog2() const {
        return max_shading_rate_log2;
    }

    /// Returns true when VK_EXT_pipeline_creation_cache_control is supported
    bool IsPipelineCreationCacheControlSupported() const {
        return pipeline_creation_cache_control;
    }

    /// Returns true when VK_EXT_shader_stencil_export is supported
    bool IsShaderStencilExportSupported() const {
        return shader_stencil_export;
    }

    /// Returns true when VK_EXT_external_memory_host is supported
    bool IsExternalMemoryHostSupported() const {
        return external_memory_host;
    }

    /// Returns true when VK_KHR_fragment_shader_barycentric is supported
    bool IsFragmentShaderBarycentricSupported() const {
        return fragment_shader_barycentric;
    }

    /// Returns the vendor ID of the physical device
    u32 GetVendorID() const {
        return properties.vendorID;
    }

    /// Returns the device ID of the physical device
    u32 GetDeviceID() const {
        return properties.deviceID;
    }

    /// Returns the driver ID.
    vk::DriverId GetDriverID() const {
        return driver_id;
    }

    /// Which of the app's own Turnip drivers is in use, 0 if it is another driver: the number
    /// the driver gives in its info string (" azahar-vN"). From 21 on it has the cure for the
    /// Adreno 650's hang at runs of draws that share a program.
    u32 OwnDriverVersion() const {
        return own_driver_version;
    }

    /// Whether a render pass that this GPU draws in tiles can lose the clear it begins with:
    /// an Adreno 722 with Turnip. Where no draw of the pass goes, the target then keeps what it
    /// held (the picture and the depth of some frames before, in upright stripes four pixels
    /// wide or in coarse blocks), in some sessions and not in others. Seen where a scene's
    /// first pass clears and draws on little of its target: Dead or Alive: Dimensions (its
    /// character alone, 13 draws) and Hyrule Warriors Legends once its top screen had images
    /// of its own (41 draws; the spin attack shows it, where the picture changes most from one
    /// frame to the next). Not with every pass drawn direct, and not where the clear is a
    /// command of its own before the pass. A pass that begins with clears gets them twice
    /// there: as commands of their own first, so that memory holds the cleared colour and
    /// depth whatever the tiles then write, and as what its tiles begin from, so that they are
    /// not loaded (RenderManager::BeginRendering; `debug.azahar.experiment6` 524288 leaves the
    /// first of the two out, as before).
    bool LosesTileClears() const {
        return driver_id == vk::DriverIdKHR::eMesaTurnip && properties.vendorID == 0x5143 &&
               properties.deviceID == 0x43020100;
    }

    /// Whether the app's own driver says that it draws a pass that reads the target it writes
    /// one primitive at a time, every draw of it (it renders every pass direct, on a GPU
    /// without coherent caches for its framebuffer compression): draws then do not read their
    /// own target in the pass
    bool OwnPixelReadsByPrimitive() const {
        return own_pixel_reads_by_primitive;
    }

    /// Returns the current driver version provided in Vulkan-formatted version numbers.
    u32 GetDriverVersion() const {
        return properties.driverVersion;
    }

    /// Returns the current Vulkan API version provided in Vulkan-formatted version numbers.
    u32 ApiVersion() const {
        return properties.apiVersion;
    }

    /// Returns the vendor name reported from Vulkan.
    std::string_view GetVendorName() const {
        return vendor_name;
    }

    /// What the driver says of its own build (Mesa: its version and commit; Qualcomm: its build
    /// numbers), which tells apart builds that give the same version number
    std::string_view GetDriverInfo() const {
        return driver_info;
    }

    /// Returns the list of available extensions.
    std::span<const std::string> GetAvailableExtensions() const {
        return available_extensions;
    }

    /// Returns the device name.
    std::string_view GetModelName() const {
        return properties.deviceName;
    }

    /// Returns the pipeline cache unique identifier
    const auto GetPipelineCacheUUID() const {
        return properties.pipelineCacheUUID;
    }

    /// Returns the minimum required alignment for uniforms
    vk::DeviceSize UniformMinAlignment() const {
        return properties.limits.minUniformBufferOffsetAlignment;
    }

    /// Returns the minimum alignemt required for accessing host-mapped device memory
    vk::DeviceSize NonCoherentAtomSize() const {
        return properties.limits.nonCoherentAtomSize;
    }

    /// Returns the maximum supported elements in a texel buffer
    u64 MaxTexelBufferElements() const {
        return properties.limits.maxTexelBufferElements;
    }

    /// Returns true if shaders can declare the ClipDistance attribute
    bool IsShaderClipDistanceSupported() const {
        return features.shaderClipDistance;
    }

    /// Returns true if triangle fan is an accepted primitive topology
    bool IsTriangleFanSupported() const {
        return triangle_fan_supported;
    }

    // Returns true when shaderStorageImageMultisample, sampleRateShading,
    // VK_KHR_create_renderpass2, VK_KHR_depth_stencil_resolve
    bool IsMultiSampleSupported() const {
        return features.shaderStorageImageMultisample && features.sampleRateShading &&
               create_renderpass2 && depth_stencil_resolve;
    }

    /// Returns true if dynamic indices can be used inside shaders.
    bool IsImageArrayDynamicIndexSupported() const {
        return features.shaderSampledImageArrayDynamicIndexing;
    }

    /// Returns true if layered rendering (array attachments) is supported
    bool IsLayeredRenderingSupported() const {
        return layered_rendering_supported;
    }

    /// Returns the minimum vertex stride alignment
    u32 GetMinVertexStrideAlignment() const {
        return min_vertex_stride_alignment;
    }

    /// Returns the minimum imported host pointer alignment
    u64 GetMinImportedHostPointerAlignment() const {
        return min_imported_host_pointer_alignment;
    }

    /// Returns the memory-budget sizing decision for upfront Vulkan buffers and pools
    const VulkanMemoryBudgetPolicy::Decision& GetMemoryBudget() const {
        return memory_budget;
    }

    /// Returns true if commands should be flushed at the end of each major renderpass
    bool ShouldFlush() const {
        return (vk_without & 16) != 0 || driver_id == vk::DriverIdKHR::eArmProprietary ||
               driver_id == vk::DriverIdKHR::eQualcommProprietary;
    }

protected:
    /// Returns the optimal supported usage for the requested format
    [[nodiscard]] FormatTraits DetermineTraits(VideoCore::PixelFormat pixel_format,
                                               vk::Format format);

    /// Determines the best available vertex attribute format emulation
    void DetermineEmulation(Pica::PipelineRegs::VertexAttributeFormat format, bool& needs_cast);

    /// Creates the format compatibility table for the current device
    void CreateFormatTable();
    void CreateCustomFormatTable();

    /// Creates the attribute format table for the current device
    void CreateAttribTable();

    /// Creates the logical device opportunistically enabling extensions
    bool CreateDevice();

    /// Creates the VMA allocator handle
    void CreateAllocator();

    // Collects logging gpu info
    void CollectToolingInfo();

protected:
    std::shared_ptr<Common::DynamicLibrary> library;
    vk::UniqueInstance instance;
    vk::PhysicalDevice physical_device;
    vk::UniqueDevice device;
    vk::PhysicalDeviceProperties properties;
    vk::PhysicalDeviceFeatures features;
    vk::DriverIdKHR driver_id;
    u32 own_driver_version{};
    bool own_pixel_reads_by_primitive{};
    DebugCallback debug_callback;
    std::string vendor_name;
    std::string driver_info;
    VmaAllocator allocator{};
    VulkanMemoryBudgetPolicy::Decision memory_budget{};
    /// (Owned; a plain pointer for the constructor in this header)
    ImageMemory* image_memory{};
    vk::Queue present_queue;
    vk::Queue graphics_queue;
    std::vector<vk::PhysicalDevice> physical_devices;
    FormatTraits null_traits;
    std::array<FormatTraits, VideoCore::PIXEL_FORMAT_COUNT> format_table;
    std::array<FormatTraits, 10> custom_format_table;
    std::array<FormatTraits, 16> attrib_table;
    FormatTraits etc_block_traits{};
    std::vector<std::string> available_extensions;
    u32 queue_family_index{0};
    bool triangle_fan_supported{true};
    bool image_view_reinterpretation{true};
    u32 min_vertex_stride_alignment{1};
    bool timeline_semaphores{};
    bool extended_dynamic_state{};
    bool custom_border_color{};
    bool index_type_uint8{};
    bool null_descriptor{};
    bool fragment_shader_interlock{};
    bool image_format_list{};
    bool separate_stencil_usage{};
    bool display_timing{};
    bool create_renderpass2{};
    bool depth_stencil_resolve{};
    bool pipeline_creation_cache_control{};
    bool pipeline_creation_feedback{};
    bool graphics_pipeline_library{};
    u32 max_shading_rate_log2{};
    bool fragment_shader_barycentric{};
    bool shader_stencil_export{};
    bool external_memory_host{};
    /// Profiling builds: the value of debug.azahar.vk_without, see CreateDevice
    u32 vk_without{};
    u64 min_imported_host_pointer_alignment{};
    bool layered_rendering_supported{true};
    bool tooling_info{};
    bool separate_present_queue{};
    bool debug_utils_supported{};
    bool has_nsight_graphics{};
    bool has_renderdoc{};
};

} // namespace Vulkan
