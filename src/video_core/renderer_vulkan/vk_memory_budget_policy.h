// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include "common/common_types.h"

namespace Vulkan {

/**
 * Isolated memory-budget sizing policy for Vulkan upfront buffer and pool allocations.
 *
 * On low-RAM UMA mobile devices (e.g. 4 GB Android phones such as Redmi Note 8 / Adreno 610),
 * desktop-sized upfront Vulkan allocations (512 MiB upload ring + 64 MiB vertex stream +
 * 64 MiB pre-allocated image block + 32+ MiB VMA heap blocks ~= 696 MiB pinned kernel memory)
 * push total process RSS past Android's lmkd threshold immediately at game startup (Issue #10).
 *
 * Devices with ample physical RAM (> 6.5 GiB usable, covering all 8 GB+ phones, handhelds, and
 * desktops) stay on the Standard tier with bit-for-bit unchanged sizes.
 *
 * Pure C++ with no Vulkan handles so it can be unit-tested headlessly.
 */
class VulkanMemoryBudgetPolicy {
public:
    enum class Tier : u8 {
        /// Low-RAM devices (<= 4.5 GiB usable, e.g. 3-4 GB Android phones).
        Low,
        /// Mid-RAM devices (4.5-6.5 GiB usable, e.g. 6 GB Android phones).
        Mid,
        /// Standard devices (> 6.5 GiB usable or unknown: 8 GB+ phones, handhelds, desktops).
        Standard,
    };

    struct Thresholds {
        /// Usable physical RAM ceiling for the Low tier (4.5 GiB). Captures 3-4 GB devices
        /// whose kernels report ~3.4-4.0 GiB after modem/TZ carveouts while leaving 6 GB
        /// devices (~5.3-5.8 GiB reported) in the Mid tier.
        static constexpr u64 LOW_RAM_MAX_BYTES = 4608ull << 20;
        /// Usable physical RAM ceiling for the Mid tier (6.5 GiB). Captures 6 GB devices
        /// while leaving all 8 GB+ devices (~7.2+ GiB reported) completely untouched.
        static constexpr u64 MID_RAM_MAX_BYTES = 6656ull << 20;

        /// Standard-tier texture staging upload ring buffer (unchanged desktop/8 GB+ size).
        static constexpr u64 STANDARD_UPLOAD_BUFFER_BYTES = 512ull << 20;
        /// Mid-tier upload ring buffer (saves 384 MiB; still holds 32x max native 4 MiB textures).
        static constexpr u64 MID_UPLOAD_BUFFER_BYTES = 128ull << 20;
        /// Low-tier upload ring buffer (saves 448 MiB; still holds a full 4096x4096 RGBA8 texture
        /// so runtime custom-texture toggles cannot exceed StreamBuffer::Map capacity).
        static constexpr u64 LOW_UPLOAD_BUFFER_BYTES = 64ull << 20;

        /// Standard-tier texture readback download ring buffer (unchanged).
        static constexpr u64 STANDARD_DOWNLOAD_BUFFER_BYTES = 16ull << 20;
        /// Low-tier download ring buffer (holds 2x full 1024x1024 RGBA8 readbacks).
        static constexpr u64 LOW_DOWNLOAD_BUFFER_BYTES = 8ull << 20;

        /// Standard-tier vertex+index stream buffer (unchanged).
        static constexpr u64 STANDARD_STREAM_BUFFER_BYTES = 64ull << 20;
        /// Mid-tier vertex+index stream buffer (saves 32 MiB; ~60-300 frames of 3DS geometry).
        static constexpr u64 MID_STREAM_BUFFER_BYTES = 32ull << 20;
        /// Low-tier vertex+index stream buffer (saves 48 MiB; ~30-160 frames of 3DS geometry).
        static constexpr u64 LOW_STREAM_BUFFER_BYTES = 16ull << 20;

        /// Standard-tier uniform stream buffer (unchanged).
        static constexpr u64 STANDARD_UNIFORM_BUFFER_BYTES = 8ull << 20;
        /// Low-tier uniform stream buffer (saves 4 MiB; ~10+ frames of uniforms).
        static constexpr u64 LOW_UNIFORM_BUFFER_BYTES = 4ull << 20;

        /// Standard-tier ImageMemory pre-allocated device block size (unchanged; fits 3x 18 MiB
        /// high-res render targets).
        static constexpr u64 STANDARD_IMAGE_MEMORY_BLOCK_BYTES = 64ull << 20;
        /// Mid-tier ImageMemory block size (saves 32 MiB upfront, headroom 16 MiB).
        static constexpr u64 MID_IMAGE_MEMORY_BLOCK_BYTES = 32ull << 20;
        /// Low-tier ImageMemory block size (saves 48 MiB upfront, headroom 8 MiB; larger images
        /// transparently fall back to VMA).
        static constexpr u64 LOW_IMAGE_MEMORY_BLOCK_BYTES = 16ull << 20;

        /// Standard-tier VMA preferredLargeHeapBlockSize (0 = VMA default, unchanged).
        static constexpr u64 STANDARD_VMA_BLOCK_BYTES = 0;
        /// Mid-tier VMA preferredLargeHeapBlockSize cap (prevents 256 MiB VMA heap grabs).
        static constexpr u64 MID_VMA_BLOCK_BYTES = 32ull << 20;
        /// Low-tier VMA preferredLargeHeapBlockSize cap (bounds per-chunk VMA driver allocations).
        static constexpr u64 LOW_VMA_BLOCK_BYTES = 16ull << 20;
    };

    struct Input {
        /// Total usable host physical RAM in bytes (0 if unknown -> Standard tier).
        u64 total_physical_memory_bytes = 0;
    };

    struct Decision {
        Tier tier = Tier::Standard;
        u64 upload_buffer_bytes = Thresholds::STANDARD_UPLOAD_BUFFER_BYTES;
        u64 download_buffer_bytes = Thresholds::STANDARD_DOWNLOAD_BUFFER_BYTES;
        u64 stream_buffer_bytes = Thresholds::STANDARD_STREAM_BUFFER_BYTES;
        u64 uniform_buffer_bytes = Thresholds::STANDARD_UNIFORM_BUFFER_BYTES;
        u64 image_memory_block_bytes = Thresholds::STANDARD_IMAGE_MEMORY_BLOCK_BYTES;
        u64 vma_preferred_large_heap_block_bytes = Thresholds::STANDARD_VMA_BLOCK_BYTES;

        bool operator==(const Decision&) const = default;
    };

    [[nodiscard]] static constexpr Decision Evaluate(const Input& input) {
        if (input.total_physical_memory_bytes == 0 ||
            input.total_physical_memory_bytes > Thresholds::MID_RAM_MAX_BYTES) {
            return Decision{};
        }
        if (input.total_physical_memory_bytes <= Thresholds::LOW_RAM_MAX_BYTES) {
            return Decision{
                .tier = Tier::Low,
                .upload_buffer_bytes = Thresholds::LOW_UPLOAD_BUFFER_BYTES,
                .download_buffer_bytes = Thresholds::LOW_DOWNLOAD_BUFFER_BYTES,
                .stream_buffer_bytes = Thresholds::LOW_STREAM_BUFFER_BYTES,
                .uniform_buffer_bytes = Thresholds::LOW_UNIFORM_BUFFER_BYTES,
                .image_memory_block_bytes = Thresholds::LOW_IMAGE_MEMORY_BLOCK_BYTES,
                .vma_preferred_large_heap_block_bytes = Thresholds::LOW_VMA_BLOCK_BYTES,
            };
        }
        return Decision{
            .tier = Tier::Mid,
            .upload_buffer_bytes = Thresholds::MID_UPLOAD_BUFFER_BYTES,
            .download_buffer_bytes = Thresholds::STANDARD_DOWNLOAD_BUFFER_BYTES,
            .stream_buffer_bytes = Thresholds::MID_STREAM_BUFFER_BYTES,
            .uniform_buffer_bytes = Thresholds::STANDARD_UNIFORM_BUFFER_BYTES,
            .image_memory_block_bytes = Thresholds::MID_IMAGE_MEMORY_BLOCK_BYTES,
            .vma_preferred_large_heap_block_bytes = Thresholds::MID_VMA_BLOCK_BYTES,
        };
    }

    [[nodiscard]] static constexpr const char* TierName(Tier tier) {
        switch (tier) {
        case Tier::Low:
            return "low";
        case Tier::Mid:
            return "mid";
        case Tier::Standard:
            return "standard";
        }
        return "standard";
    }

    void Reset() {}
};

} // namespace Vulkan
