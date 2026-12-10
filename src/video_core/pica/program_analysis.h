// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <span>
#include <utility>
#include <vector>
#include "common/common_types.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/shader_setup.h"

namespace Pica {

class ShaderEngine;

/**
 * Isolated zero-cost static & trace-guided shader program analysis cache.
 *
 * Computes reachable program hashes, float/int uniforms read, output-affecting uniform taint sets,
 * and geometry-shader temporaries read before written. Pure static entry points allow direct
 * unit testing over synthetic PICA shader bytecode without a PicaCore.
 */
class ProgramAnalysis {
public:
    using UniformSet = std::array<u64, 2>;

    struct Thresholds {
        /// Direct-mapped cache slots for reachable-instruction hashes.
        static constexpr std::size_t RUNNABLE_CACHE_SLOTS = 256;
        /// Cap on cached (program, entry, bools) -> UniformSet entries before clearing.
        static constexpr std::size_t UNIFORMS_READ_CAP = 256;
        /// Cap on cached UniformsThatMatter taint analyses before clearing.
        static constexpr std::size_t UNIFORMS_MATTER_CAP = 512;
        /// Cap on cached geometry-program uninitialized-temporary masks before clearing.
        static constexpr std::size_t GS_TEMPS_CACHE_CAP = 64;
        /// Max call/branch recursion depth when walking geometry-shader temporaries.
        static constexpr u32 MAX_TEMP_WALK_DEPTH = 8;
    };

    struct UniformsThatMatter {
        u64 key{};
        /// Uniforms that branches and indexed tables depend on, plus a hash of their values.
        UniformSet control{};
        u64 control_values{};
        bool known{};
        /// Uniforms that can affect any rasterizer-consumed output.
        UniformSet matter{};
        /// Uniforms whose zero sign can affect a reciprocal output.
        UniformSet zero_sign{};
    };

    /// Pure walk of PICA shader bytecode: records float uniforms read, whether any indexed table
    /// read occurred, and which int uniforms are used by reached LOOP instructions.
    static bool WalkUniformsRead(std::span<const u32> code, u32 main, u32 bools, bool by_bools,
                                 UniformSet& set, bool& indexed_read, u32& ints_read);

    /// Pure walk of PICA shader bytecode: bitmask of temporaries r0..r15 that may be read before
    /// all four components are written.
    static u32 ComputeTemporariesReadFirst(std::span<const u32> code, std::span<const u32> swizzles,
                                           u32 main);

    /// Hash over reachable instructions (and their swizzle patterns) from `main`.
    u64 RunnableHash(ShaderSetup& setup, u32 main);

    /// Float uniforms read by the vertex shader from `main` for its current bool uniforms.
    const UniformSet& FloatUniformsRead(ShaderSetup& vs_setup, u32 main);

    /// Int uniforms used by reached loops in the vertex shader (cached alongside FloatUniformsRead).
    u32 IntUniformsRead(ShaderSetup& vs_setup, u32 main);

    /// Taint-guided subset of float uniforms that can influence rasterizer-consumed VS outputs.
    const UniformsThatMatter* FloatUniformsThatMatter(const RegsInternal& regs,
                                                      ShaderSetup& vs_setup,
                                                      ShaderEngine& interpreter);

    const UniformSet& FloatUniformsCompared(const RegsInternal& regs, ShaderSetup& vs_setup,
                                            ShaderEngine& interpreter);

    const UniformSet& FloatUniformsZeroSign(const RegsInternal& regs, ShaderSetup& vs_setup,
                                            ShaderEngine& interpreter);

    /// Float uniforms a program can read from `main` (all bits set if indexed table read occurs).
    UniformSet ProgramUniformsRead(ShaderSetup& setup, u32 main);

    /// Temporaries a geometry program may read before writing all four components.
    u32 GsTemporariesReadFirst(ShaderSetup& gs_setup, u32 main);

    void Reset() {
        runnable_hashes = {};
        uniforms_read.clear();
        int_uniforms_read.clear();
        last_int_uniforms_read = 0xF;
        uniforms_that_matter.clear();
        program_uniforms_read.clear();
        gs_temporaries_read_first.clear();
    }

private:
    std::array<std::pair<u64, u64>, Thresholds::RUNNABLE_CACHE_SLOTS> runnable_hashes{};
    std::vector<std::pair<u64, UniformSet>> uniforms_read;
    std::vector<u8> int_uniforms_read;
    u8 last_int_uniforms_read{0xF};
    std::vector<UniformsThatMatter> uniforms_that_matter;
    std::vector<std::pair<u64, UniformSet>> program_uniforms_read;
    std::vector<std::pair<u64, u32>> gs_temporaries_read_first;
};

} // namespace Pica
