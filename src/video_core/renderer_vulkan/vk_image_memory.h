// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#pragma once

#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#include "common/common_types.h"
#include "video_core/renderer_vulkan/vk_common.h"

VK_DEFINE_HANDLE(VmaVirtualBlock)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VmaVirtualAllocation)

namespace Vulkan {

class Instance;

/// Where an image has its memory, if it has it from ImageMemory
struct ImagePlace {
    /// The memory of the block it is in
    VkDeviceMemory memory{};
    /// What the block's bookkeeping calls its part
    VmaVirtualAllocation part{};
    VkDeviceSize size{};

    explicit operator bool() const {
        return memory != VkDeviceMemory{};
    }
};

/**
 * Device memory for the images of surfaces, in blocks that a thread of its own asks the driver
 * for ahead of need.
 *
 * The kernel hands over memory at a few hundred megabytes a second (an Adreno 722 device: 100 ms
 * for the 256 MiB block the allocator asks for once its smaller ones are full), and it did that
 * on the thread that made the image that no longer fit: the thread that decodes the game's
 * commands, in the middle of a frame, with the game waiting for that frame. Here a block is
 * asked for when the free space falls under a mark, by a thread nothing waits for, and no lock
 * is held meanwhile: the thread that makes images finds room that is already there. Only when
 * images take up more at once than was kept ahead does it wait, for the block under way or for
 * one it asks for itself, as it used to for every block.
 *
 * Within a block the allocator's own bookkeeping is used (a virtual block). Images of more than
 * half a block, and those the driver wants to give memory of their own, are not made here.
 */
class ImageMemory {
public:
    explicit ImageMemory(const Instance& instance, VkDeviceSize block_size = 64ull << 20);
    ~ImageMemory();

    ImageMemory(const ImageMemory&) = delete;
    ImageMemory& operator=(const ImageMemory&) = delete;

    /// Makes the image, with its memory from a block. False if it is not one for here or there
    /// is no memory: nothing is made then, and the caller makes it as before.
    bool Create(const VkImageCreateInfo& info, VkImage& image, ImagePlace& place);

    /// Destroys an image made here and frees its part of the block
    void Destroy(VkImage image, ImagePlace& place);

private:
    struct Block {
        VkDeviceMemory memory{};
        VmaVirtualBlock book{};
        VkDeviceSize used{};
    };

    /// Asks the driver for a block; `how` says for the log who does
    bool MakeBlock(Block& block, const char* how);
    void FreeBlock(const Block& block);
    /// The thread that asks ahead, and gives back the blocks left empty
    void Work();

    const Instance& instance;
    VkDeviceSize block_size{};
    VkDeviceSize headroom{};
    u32 memory_type{};
    bool usable{};

    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable grown;
    std::vector<Block> blocks;
    /// Blocks left empty that are to be given back to the driver
    std::vector<VkDeviceMemory> retired;
    /// What is free in all the blocks together
    VkDeviceSize free_bytes{};
    /// A block is being asked for ahead
    bool growing{};
    /// The driver had no block to give
    bool failed{};
    bool stop{};
    /// For the log: images made here, images not for here, times the maker had to wait
    u32 made{};
    u32 not_here{};
    u32 waits{};
    std::thread worker;
};

} // namespace Vulkan
