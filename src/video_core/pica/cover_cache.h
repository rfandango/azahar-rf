// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <vector>
#include "common/common_types.h"

namespace Pica {

/// Small per-PicaCore scratch buffer and miss backoff table for `LargeMeshCoversPixels`.
struct CoverCache {
    struct CoverMiss {
        u64 state{};
        u32 misses{};
        u32 rest{};
    };

    /// Pixel-coverage bitset reused across large-mesh cover tests.
    std::vector<u64> bits;
    /// Meshes that failed viewport coverage recently, with backoff before re-testing.
    std::array<CoverMiss, 8> misses{};
    u32 miss_next{};
};

} // namespace Pica
