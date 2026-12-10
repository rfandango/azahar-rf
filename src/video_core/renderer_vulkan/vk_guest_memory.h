// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>
#include "common/common_types.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/renderer_vulkan/vk_in_place_policy.h"

namespace Vulkan {

class Instance;

/**
 * The emulated system's memory as a buffer of the host GPU. The console has one memory for its
 * processor and its GPU; this gives the host the same: the driver takes the pages the emulated
 * memory is kept in as memory of its own (VK_EXT_external_memory_host), and what the game
 * wrote there the GPU reads there, with no copy in between.
 *
 * The GPU reads when it gets to a command, which is later than the game issued it. What the
 * game writes anew in the meantime the GPU would see as it is then: InPlaceData says what may
 * be read this way.
 */
class GuestMemory {
public:
    /// `pool` is what Memory::MemorySystem::GetHostPool() gave, which is empty if the emulated
    /// memory is not kept in one piece. It has to outlive this.
    GuestMemory(const Instance& instance, std::span<u8> pool);
    ~GuestMemory();

    GuestMemory(const GuestMemory&) = delete;
    GuestMemory& operator=(const GuestMemory&) = delete;

    /// False if there is no pool or the device did not take it: nothing else may be used then
    [[nodiscard]] bool IsValid() const {
        return static_cast<bool>(buffer);
    }

    [[nodiscard]] vk::Buffer Handle() const {
        return *buffer;
    }

    /// Whether the GPU sees what the processor has written as soon as it is written. Where
    /// it does not (a system on a chip whose memory bus does not keep the two coherent, an
    /// Adreno 610's), it sees what is in memory itself: what the processor's cache still
    /// holds of a page has to be written out before the GPU reads the page
    /// (Common::WriteOutDataCache, at the moment InPlaceData lets it be read in place).
    [[nodiscard]] bool IsCoherent() const {
        return coherent;
    }

    /// Where in the buffer the `size` bytes at `data` are, if all of them are emulated memory
    /// the buffer covers
    [[nodiscard]] std::optional<u32> Offset(const u8* data, std::size_t size) const {
        if (!buffer || data < pool.data() || size > pool.size()) {
            return std::nullopt;
        }
        const std::size_t offset = static_cast<std::size_t>(data - pool.data());
        if (offset > pool.size() - size) {
            return std::nullopt;
        }
        return static_cast<u32>(offset);
    }

private:
    std::span<u8> pool;
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer buffer;
    bool coherent{true};
};

/**
 * For measuring only (Common::TraceMarkers::MeasureVertexData): what a draw that takes its
 * vertex and index data in place, from GuestMemory, has to reckon with. It hashes every
 * stretch of data a draw uses, when the draw is issued, again when its commands go to the
 * GPU, and once more when the GPU is known to be done with them, and counts
 *
 * - how much of the data is as it was when it was last drawn with (models, as a rule), written
 *   anew (what the game makes every frame), or at a place not drawn from before;
 * - how much the game wrote anew before the commands were even sent: a draw in place is
 *   certain to get that wrong;
 * - how much it wrote anew before the GPU was seen to be done, looked at once a frame, so up to
 *   a frame after the GPU really was: an upper bound of what a draw in place gets wrong.
 */
class GuestDataWatch {
public:
    void NoteDraw() {
        ++draws;
    }

    /// A draw uses the `size` bytes at `data`. `tick` is that of the commands being recorded.
    void NoteUse(const u8* data, u32 size, bool indices, bool in_place, u64 tick);

    /// The commands recorded so far go to the GPU
    void OnSubmit();

    /// Once a frame. `gpu_tick` is how far the GPU is known to have come.
    void OnFrame(u64 gpu_tick);

private:
    struct Use {
        const u8* data;
        u32 size;
        u64 hash;
        u64 tick;
        bool rewritten;
    };

    struct Count {
        u64 uses{};
        u64 bytes{};

        void Add(u32 size) {
            ++uses;
            bytes += size;
        }
    };

    void Report();

    std::vector<Use> recorded; ///< By commands that have not been sent yet
    std::vector<Use> sent;     ///< By commands the GPU is not known to be done with
    /// The hash of each stretch of data when it was last drawn with, by its place and length
    std::unordered_map<u64, u64> last_hash;

    u32 frames{};
    u64 draws{};
    Count all;
    Count indices;
    Count in_place;
    Count unchanged;         ///< As when last drawn with
    Count changed;           ///< Written anew since it was last drawn with
    Count fresh;             ///< Not drawn with before
    Count rewritten_unsent;  ///< Written anew before its commands were sent
    Count rewritten_pending; ///< Written anew after that, before the GPU was seen to be done
};

} // namespace Vulkan
