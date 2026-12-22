// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#include <chrono>
#include "common/logging/log.h"
#include "common/thread.h"
#include "video_core/renderer_vulkan/vk_image_memory.h"
#include "video_core/renderer_vulkan/vk_instance.h"

#include <vk_mem_alloc.h>

namespace Vulkan {

namespace {

double MsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

} // Anonymous namespace

ImageMemory::ImageMemory(const Instance& instance_, VkDeviceSize block_size_)
    : instance{instance_}, block_size{block_size_}, headroom{block_size_ / 2} {
    // The kind of memory the allocator gives an image that is never mapped
    const VmaAllocationCreateInfo alloc_info = {
        .usage = VMA_MEMORY_USAGE_GPU_ONLY,
    };
    if (vmaFindMemoryTypeIndex(instance.GetAllocator(), ~0u, &alloc_info, &memory_type) !=
        VK_SUCCESS) {
        LOG_WARNING(Render_Vulkan, "Image memory: no kind of memory found for it, not in use");
        return;
    }
    usable = true;
    // The first block, while the game starts
    growing = true;
    worker = std::thread([this] { Work(); });
}

ImageMemory::~ImageMemory() {
    if (worker.joinable()) {
        {
            std::scoped_lock lock{mutex};
            stop = true;
        }
        wake.notify_all();
        worker.join();
    }
    const VkDevice device = instance.GetDevice();
    for (const VkDeviceMemory memory : retired) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkFreeMemory(device, memory, nullptr);
    }
    for (const Block& block : blocks) {
        // (Images that outlive this have lost their memory either way)
        vmaClearVirtualBlock(block.book);
        FreeBlock(block);
    }
    LOG_INFO(Render_Vulkan,
             "Image memory: {} images made in its blocks, {} not for it, {} times the maker "
             "waited for a block",
             made, not_here, waits);
}

bool ImageMemory::MakeBlock(Block& block, const char* how) {
    const VkDevice device = instance.GetDevice();
    const auto start = std::chrono::steady_clock::now();
    const VkMemoryAllocateInfo memory_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = block_size,
        .memoryTypeIndex = memory_type,
    };
    const VkResult result = VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateMemory(device, &memory_info,
                                                                           nullptr, &block.memory);
    if (result != VK_SUCCESS) {
        LOG_WARNING(Render_Vulkan, "Image memory: the driver gave no block ({})",
                    static_cast<int>(result));
        return false;
    }
    const VmaVirtualBlockCreateInfo book_info = {
        .size = block_size,
    };
    if (vmaCreateVirtualBlock(&book_info, &block.book) != VK_SUCCESS) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkFreeMemory(device, block.memory, nullptr);
        return false;
    }
    LOG_INFO(Render_Vulkan, "Image memory: a block of {} MiB from the driver in {:.1f} ms, {}",
             block_size >> 20, MsSince(start), how);
    return true;
}

void ImageMemory::FreeBlock(const Block& block) {
    vmaDestroyVirtualBlock(block.book);
    VULKAN_HPP_DEFAULT_DISPATCHER.vkFreeMemory(instance.GetDevice(), block.memory, nullptr);
}

void ImageMemory::Work() {
    Common::SetCurrentThreadName("ImageMemory");
    std::unique_lock lock{mutex};
    while (true) {
        wake.wait(lock, [this] { return stop || growing || !retired.empty(); });
        if (stop) {
            // (Whoever waits for a block is not left waiting)
            growing = false;
            failed = true;
            grown.notify_all();
            return;
        }
        if (!retired.empty()) {
            std::vector<VkDeviceMemory> gone;
            gone.swap(retired);
            lock.unlock();
            for (const VkDeviceMemory memory : gone) {
                VULKAN_HPP_DEFAULT_DISPATCHER.vkFreeMemory(instance.GetDevice(), memory, nullptr);
            }
            lock.lock();
            continue;
        }
        // The call into the kernel, with nothing locked
        lock.unlock();
        Block block{};
        const bool ok = MakeBlock(block, "ahead of need");
        lock.lock();
        if (ok) {
            blocks.push_back(block);
            free_bytes += block_size;
        } else {
            failed = true;
        }
        growing = false;
        grown.notify_all();
    }
}

bool ImageMemory::Create(const VkImageCreateInfo& info, VkImage& image, ImagePlace& place) {
    if (!usable) {
        return false;
    }
    const auto& calls = VULKAN_HPP_DEFAULT_DISPATCHER;
    const VkDevice device = instance.GetDevice();
    if (calls.vkCreateImage(device, &info, nullptr, &image) != VK_SUCCESS) {
        image = VkImage{};
        return false;
    }
    const auto give_up = [&] {
        calls.vkDestroyImage(device, image, nullptr);
        image = VkImage{};
        return false;
    };

    // What the image needs, and whether the driver would rather give it memory of its own
    VkMemoryRequirements need{};
    bool own_memory = false;
    if (calls.vkGetImageMemoryRequirements2) {
        VkMemoryDedicatedRequirements dedicated = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
        };
        VkMemoryRequirements2 requirements = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            .pNext = &dedicated,
        };
        const VkImageMemoryRequirementsInfo2 of_image = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
            .image = image,
        };
        calls.vkGetImageMemoryRequirements2(device, &of_image, &requirements);
        need = requirements.memoryRequirements;
        own_memory = dedicated.prefersDedicatedAllocation || dedicated.requiresDedicatedAllocation;
    } else {
        calls.vkGetImageMemoryRequirements(device, image, &need);
    }
    if (own_memory || need.size > block_size / 2 ||
        (need.memoryTypeBits & (1u << memory_type)) == 0) {
        std::scoped_lock lock{mutex};
        if (not_here++ == 0) {
            LOG_INFO(Render_Vulkan,
                     "Image memory: an image of {} KiB is not for the blocks ({}); such images "
                     "get their memory as before",
                     need.size >> 10,
                     own_memory                   ? "the driver wants memory of its own for it"
                     : need.size > block_size / 2 ? "more than half a block"
                                                  : "another kind of memory");
        }
        return give_up();
    }

    VkDeviceSize offset = 0;
    double waited_ms = -1.0;
    {
        std::unique_lock lock{mutex};
        std::chrono::steady_clock::time_point wait_start{};
        const VmaVirtualAllocationCreateInfo want = {
            .size = need.size,
            .alignment = need.alignment,
        };
        bool waited = false;
        while (true) {
            Block* in = nullptr;
            for (Block& block : blocks) {
                if (vmaVirtualAllocate(block.book, &want, &place.part, &offset) == VK_SUCCESS) {
                    in = &block;
                    break;
                }
            }
            if (in) {
                in->used += need.size;
                place.memory = in->memory;
                place.size = need.size;
                break;
            }
            if (failed) {
                place = {};
                lock.unlock();
                return give_up();
            }
            if (!waited) {
                waited = true;
                waits++;
                wait_start = std::chrono::steady_clock::now();
            }
            if (growing) {
                // More at once than was kept ahead: the block under way is waited for
                grown.wait(lock, [this] { return !growing; });
                continue;
            }
            // Nothing under way (what is free is in pieces too small): asked for here
            lock.unlock();
            Block block{};
            const bool ok = MakeBlock(block, "by the thread that needs it");
            lock.lock();
            if (!ok) {
                failed = true;
                continue;
            }
            blocks.push_back(block);
            free_bytes += block_size;
        }
        if (waited) {
            waited_ms = MsSince(wait_start);
        }
        free_bytes -= need.size;
        made++;
        if (free_bytes < headroom && !growing && !failed) {
            growing = true;
            wake.notify_one();
        }
    }

    if (waited_ms >= 0.0) {
        LOG_INFO(Render_Vulkan, "Image memory: an image of {} KiB waited {:.1f} ms for a block",
                 need.size >> 10, waited_ms);
    }

    if (calls.vkBindImageMemory(device, image, place.memory, offset) != VK_SUCCESS) {
        const VkImage bound = image;
        image = VkImage{};
        Destroy(bound, place);
        return false;
    }
    return true;
}

void ImageMemory::Destroy(VkImage image, ImagePlace& place) {
    VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyImage(instance.GetDevice(), image, nullptr);
    std::scoped_lock lock{mutex};
    for (auto it = blocks.begin(); it != blocks.end(); ++it) {
        if (it->memory != place.memory) {
            continue;
        }
        vmaVirtualFree(it->book, place.part);
        it->used -= place.size;
        free_bytes += place.size;
        // A block left empty goes back to the driver once there is a block's worth free beside
        // it and the headroom: given back sooner, it would be asked for again at the next image
        if (it->used == 0 && free_bytes >= 2 * block_size + headroom) {
            vmaDestroyVirtualBlock(it->book);
            retired.push_back(it->memory);
            blocks.erase(it);
            free_bytes -= block_size;
            wake.notify_one();
        }
        break;
    }
    place = {};
}

} // namespace Vulkan
