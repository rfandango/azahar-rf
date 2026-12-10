// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <optional>
#include "common/common_types.h"
#include "video_core/pica/regs_internal.h"

namespace Vulkan {

/**
 * Evaluates whether a PICA draw writes one constant colour to every pixel it covers, so a native
 * Vulkan attachment/texture clear can substitute for the full shader draw (Phase 2 C-3).
 *
 * Pure function of PICA registers and optional constant vertex colour — unit-testable headlessly.
 * `why` receives the first rejection reason (see `Common::Hitches::NoteFullAreaDraw`). With
 * `depth_stencil_cleared` (`DrawAsDepthClear`), depth writes and always-passing stencil tests are
 * allowed because depth and stencil are cleared alongside colour.
 */
[[nodiscard]] std::optional<std::array<u8, 4>> ConstantDrawColour(
    const Pica::RegsInternal& regs, const std::optional<std::array<u8, 4>>& vertex_colour,
    u32* why = nullptr, bool depth_stencil_cleared = false);

} // namespace Vulkan
