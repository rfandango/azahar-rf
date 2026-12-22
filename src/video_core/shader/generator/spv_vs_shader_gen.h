// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <vector>
#include "common/common_types.h"

namespace Pica {
struct ShaderSetup;
}

namespace Pica::Shader::Generator {
struct ExtraFixedGSConfig;
struct ExtraVSConfig;
struct PicaFixedGSConfig;
struct PicaVSConfig;
} // namespace Pica::Shader::Generator

namespace Pica::Shader::Generator::SPIRV {

/**
 * Emits a SPIR-V 1.3 vertex shader directly from PICA vertex shader bytecode using Sirit,
 * bypassing GLSL text generation and glslang compilation.
 * Returns an empty vector if the program cannot be decompiled (e.g. recursive or non-ending).
 */
std::vector<u32> GenerateVertexShader(const Pica::ShaderSetup& setup, const PicaVSConfig& config,
                                      const ExtraVSConfig& extra);

/**
 * Emits the SPIR-V 1.3 pass-through vertex shader used for CPU-shaded draws and stand-in warming.
 */
std::vector<u32> GenerateTrivialVertexShader(bool use_clip_planes, bool wide = false,
                                             bool use_tangent_basis = false);

/**
 * Emits the SPIR-V 1.3 fixed geometry shader used to align per-vertex normal quaternions on GPUs
 * without VK_KHR_fragment_shader_barycentric (e.g. Adreno 6xx / Turnip).
 */
std::vector<u32> GenerateFixedGeometryShader(const PicaFixedGSConfig& config,
                                             const ExtraFixedGSConfig& extra);

} // namespace Pica::Shader::Generator::SPIRV
