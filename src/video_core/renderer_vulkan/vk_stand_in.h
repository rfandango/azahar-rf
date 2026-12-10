// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>

#include "common/common_types.h"
#include "common/thread_worker.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_stand_in_config.h"

namespace Vulkan {

class Instance;

/**
 * The fragment shader a draw is drawn with while its own is being compiled: an option
 * (Settings::values.stand_in_shaders), in use as it comes where the GPU can shade it coarsely.
 * Without it such a draw is left out, to turn up some frames later, when the driver has compiled
 * its shader (tens of milliseconds for one of a scene with many lights: Luigi's Mansion: Dark
 * Moon on an Adreno 722, 29 ms each for the 120 a new room brings). With it the draw is there
 * from the first frame: the stand-in is one shader that reads from uniforms what the draw's own
 * has built in, compiled once when a game starts, and a pipeline is put together of it and the
 * draw's vertex stage in no time where the driver builds the stages of a pipeline one by one.
 * The draw's own pipeline is built as before and takes over when it is there. The price is the
 * GPU's time: the stand-in takes several times as long for a pixel (ten times in that game). So
 * a pipeline with it shades one fragment for a square of pixels where the GPU can
 * (StandInShaderId), for the frames it is in use, which then cost what the game's own shaders
 * do; a GPU that cannot pays the price in full, and has the stand-in only if it is asked for.
 *
 * It does not know every configuration (Configure): a draw it cannot stand in for is left out as
 * before.
 */
class StandIn {
public:
    explicit StandIn(const Instance& instance, bool fast_mode = false);
    ~StandIn();

    /// True when using fast-lit + direct hardware texture sampling for non-FSR GPUs (keeps full
    /// 6-stage PICA TEV accuracy while halving registers and cutting texture stalls ~5x).
    [[nodiscard]] bool IsFast() const noexcept {
        return fast_mode;
    }

    /// Hot plain variants (0..11), procedural texture and custom normal variants (12..16),
    /// shadow-map target variants (17..19), own-pixel subpass variants (20..21), and min/max
    /// blend emulation variants (22..25) — see STAND_IN_* in vk_graphics_pipeline.h.
    static constexpr u32 NUM_VARIANTS = STAND_IN_TOTAL_VARIANTS;

    /// Fills in what the stand-in reads for a draw whose own shader would be made from `fs`
    /// (with everything the renderer adds to it, and the profile applied), and says which of the
    /// variants draws it. False if the stand-in does not know the configuration.
    /// `bound_to_unit_0`: the kind of texture the draw has in unit 0, which the variant has to
    /// declare whether the configuration still names it or not (FSConfig::KeepDepthOnly).
    /// `rate_log2`: how coarsely the draw is shaded if a plain variant draws it (StandInShaderId).
    static bool Configure(const Pica::Shader::FSConfig& fs, const Pica::Shader::UserConfig& user,
                          Pica::TexturingRegs::TextureConfig::TextureType bound_to_unit_0,
                          u32 rate_log2, StandInConfig& config, u32& variant);

    /// Why the stand-in does not know a configuration, for the log; nothing if it does
    static const char* WhyNotKnown(const Pica::Shader::FSConfig& fs,
                                   const Pica::Shader::UserConfig& user,
                                   Pica::TexturingRegs::TextureConfig::TextureType bound_to_unit_0);

    /// The shader of a variant and the id pipelines know it by. It may still be compiling: a
    /// pipeline that needs it waits for it like for any other.
    [[nodiscard]] Shader* ShaderOf(u32 variant) {
        return shaders[variant].get();
    }
    [[nodiscard]] static constexpr u64 IdOf(u32 variant, u32 rate_log2) {
        return StandInShaderId(variant, rate_log2);
    }

    /// Writes what the driver made of the shaders to their file if there is more of it than the
    /// file has, on the worker. Called now and then.
    void StoreDriverCacheWhenGrown();

private:
    const Instance& instance;
    const bool fast_mode;
    /// What the driver made of the shaders, apart from the caches of the titles
    /// (SetStandInDriverCache): from a file for this driver and this shader text, so that the
    /// shaders are there at once in every title and not compiled again for each
    vk::UniquePipelineCache driver_cache;
    std::string driver_cache_path;
    /// The size of the driver's data the file holds (the worker's, once it runs)
    std::size_t driver_cache_stored{};
    /// (By pointer: the parts of pipelines are told apart by where their shaders are)
    std::array<std::unique_ptr<Shader>, NUM_VARIANTS> shaders;
    Common::ThreadWorker worker;
};

} // namespace Vulkan
