// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <cstddef>
#include <cstring>
#include <span>
#include <type_traits>
#include <vector>
#include "common/common_types.h"

namespace Core {

/// Zero-overhead flat binary writer for Run-Ahead in-place checkpoints.
/// Writes directly into a pre-reserved `std::vector<u8>` via `std::memcpy`, avoiding
/// Boost.Serialization virtual streambuf, pointer-tracking, and per-element archive overhead.
class RunAheadWriter {
public:
    explicit RunAheadWriter(std::vector<u8>& buffer_) noexcept : buffer(buffer_) {}

    void WriteBytes(const void* data, std::size_t size) {
        if (size == 0) {
            return;
        }
        const std::size_t old_size = buffer.size();
        buffer.resize(old_size + size);
        std::memcpy(buffer.data() + old_size, data, size);
    }

    [[nodiscard]] u8* ReserveBytes(std::size_t size) {
        const std::size_t old_size = buffer.size();
        buffer.resize(old_size + size);
        return buffer.data() + old_size;
    }

    template <typename T>
    void WritePod(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        WriteBytes(&value, sizeof(T));
    }

    template <typename T>
    void WriteVectorPod(const std::vector<T>& vec) {
        static_assert(std::is_trivially_copyable_v<T>);
        const u32 count = static_cast<u32>(vec.size());
        WritePod(count);
        if (count > 0) {
            WriteBytes(vec.data(), static_cast<std::size_t>(count) * sizeof(T));
        }
    }

    [[nodiscard]] std::size_t Size() const noexcept {
        return buffer.size();
    }

private:
    std::vector<u8>& buffer;
};

/// Zero-overhead flat binary reader matching `RunAheadWriter`.
class RunAheadReader {
public:
    explicit RunAheadReader(std::span<const u8> data_) noexcept : data(data_) {}

    bool ReadBytes(void* out, std::size_t size) {
        if (size == 0) {
            return true;
        }
        if (size > data.size() - offset) {
            failed = true;
            return false;
        }
        std::memcpy(out, data.data() + offset, size);
        offset += size;
        return true;
    }

    [[nodiscard]] const u8* ConsumeBytes(std::size_t size) {
        if (size > data.size() - offset) {
            failed = true;
            return nullptr;
        }
        const u8* const ptr = data.data() + offset;
        offset += size;
        return ptr;
    }

    template <typename T>
    bool ReadPod(T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        return ReadBytes(&value, sizeof(T));
    }

    template <typename T>
    bool ReadVectorPod(std::vector<T>& vec) {
        static_assert(std::is_trivially_copyable_v<T>);
        u32 count = 0;
        if (!ReadPod(count)) {
            return false;
        }
        if (count == 0) {
            vec.clear();
            return true;
        }
        const std::size_t byte_size = static_cast<std::size_t>(count) * sizeof(T);
        if (byte_size > data.size() - offset) {
            failed = true;
            return false;
        }
        vec.resize(count);
        return ReadBytes(vec.data(), byte_size);
    }

    [[nodiscard]] bool Failed() const noexcept {
        return failed;
    }

    [[nodiscard]] std::size_t Offset() const noexcept {
        return offset;
    }

    [[nodiscard]] std::size_t Remaining() const noexcept {
        return data.size() - offset;
    }

private:
    std::span<const u8> data;
    std::size_t offset = 0;
    bool failed = false;
};

} // namespace Core
