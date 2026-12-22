// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <span>
#include "common/common_types.h"
#include "core/memory.h"

namespace Memory {

/**
 * RAII scope for emulator writes into guest memory (plan D2).
 *
 * Announces the write to the rasterizer and GPU decoder guard on entry (before any bytes are
 * written) and invalidates again on exit (so the rasterizer cache observes the updated bytes).
 * Zero runtime cost: inline constructor/destructor only.
 */
class GuestWrite {
public:
    GuestWrite(MemorySystem& memory_, VAddr vaddr_, u32 size_,
               FlushMode mode_ = FlushMode::Invalidate)
        : memory{memory_}, vaddr{vaddr_}, size{size_}, mode{mode_} {
        if (size != 0) {
            ptr = memory.GetPointer(vaddr);
            if (ptr != nullptr) {
                memory.RecordRunAheadWritePtr(ptr, size);
                memory.RasterizerFlushVirtualRegion(vaddr, size, mode);
            }
        }
    }

    ~GuestWrite() {
        if (ptr != nullptr && size != 0) {
            memory.RasterizerFlushVirtualRegion(vaddr, size, mode);
        }
    }

    GuestWrite(const GuestWrite&) = delete;
    GuestWrite& operator=(const GuestWrite&) = delete;

    u8* Data() const noexcept {
        return ptr;
    }

    u32 Size() const noexcept {
        return ptr != nullptr ? size : 0;
    }

    std::span<u8> Span() const noexcept {
        return ptr != nullptr ? std::span<u8>{ptr, size} : std::span<u8>{};
    }

    explicit operator bool() const noexcept {
        return ptr != nullptr;
    }

private:
    MemorySystem& memory;
    VAddr vaddr{};
    u8* ptr{};
    u32 size{};
    FlushMode mode{FlushMode::Invalidate};
};

} // namespace Memory
