// Copyright 2023 Citra Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#define DDSKTX_IMPLEMENT
#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <dds-ktx.h>
#include <lodepng.h>
#include "common/file_util.h"
#include "common/logging/log.h"
#include "common/swap.h"
#include "core/frontend/image_interface.h"

namespace Frontend {

namespace {

constexpr std::array<u8, 12> KTX1_IDENTIFIER{0xAB, 0x4B, 0x54, 0x58, 0x20, 0x31,
                                             0x31, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A};

struct Ktx1Header {
    std::array<u8, 12> identifier;
    u32_le endianness;
    u32_le gl_type;
    u32_le gl_type_size;
    u32_le gl_format;
    u32_le gl_internal_format;
    u32_le gl_base_internal_format;
    u32_le width;
    u32_le height;
    u32_le depth;
    u32_le array_elements;
    u32_le faces;
    u32_le mip_levels;
    u32_le metadata_bytes;
};
static_assert(sizeof(Ktx1Header) == 64);

constexpr u32 GL_UNSIGNED_BYTE_FORMAT = 0x1401;
constexpr u32 GL_RGBA_FORMAT = 0x1908;
constexpr u32 GL_BGRA_FORMAT = 0x80E1;

struct BlockLayout {
    u32 width;
    u32 height;
    u32 bytes;
};

BlockLayout GetBlockLayout(ddsktx_format format) {
    switch (format) {
    case DDSKTX_FORMAT_RGBA8:
        return {1, 1, 4};
    case DDSKTX_FORMAT_BC1:
        return {4, 4, 8};
    case DDSKTX_FORMAT_BC3:
    case DDSKTX_FORMAT_BC5:
    case DDSKTX_FORMAT_BC7:
    case DDSKTX_FORMAT_ASTC4x4:
        return {4, 4, 16};
    case DDSKTX_FORMAT_ASTC6x6:
        return {6, 6, 16};
    case DDSKTX_FORMAT_ASTC8x6:
        return {8, 6, 16};
    default:
        return {};
    }
}

} // namespace

bool ImageInterface::DecodePNG(std::vector<u8>& dst, u32& width, u32& height,
                               std::span<const u8> src) {
    const u32 lodepng_ret = lodepng::decode(dst, width, height, src.data(), src.size());
    if (lodepng_ret) {
        LOG_ERROR(Frontend, "Failed to decode because {}", lodepng_error_text(lodepng_ret));
        return false;
    }
    return true;
}

bool ImageInterface::DecodeDDS(std::vector<u8>& dst, u32& width, u32& height, ddsktx_format& format,
                               std::span<const u8> src) {
    ddsktx_texture_info tc{};
    const int size = static_cast<int>(src.size());

    if (!ddsktx_parse(&tc, src.data(), size, nullptr)) {
        LOG_ERROR(Frontend, "Failed to decode");
        return false;
    }
    width = tc.width;
    height = tc.height;
    format = tc.format;

    ddsktx_sub_data sub_data{};
    ddsktx_get_sub(&tc, &sub_data, src.data(), size, 0, 0, 0);

    dst.resize(sub_data.size_bytes);
    std::memcpy(dst.data(), sub_data.buff, sub_data.size_bytes);

    return true;
}

bool ImageInterface::ReadKTX1Mip(std::vector<u8>& dst, u32& width, u32& height, ddsktx_format& format,
                                FileUtil::IOFile& file, u32 mip) {
    const u64 file_size = file.GetSize();
    Ktx1Header header{};
    if (file.ReadBytes(&header, sizeof(header)) != sizeof(header) ||
        header.identifier != KTX1_IDENTIFIER || header.endianness != 0x04030201 ||
        header.depth != 0 || header.array_elements != 0 || header.faces != 1 ||
        header.width == 0 || header.height == 0) {
        return false;
    }

    const u64 data_offset = sizeof(header) + static_cast<u64>(header.metadata_bytes);
    const u32 level_count = std::max(1u, static_cast<u32>(header.mip_levels));
    if (data_offset > file_size || data_offset > std::numeric_limits<int>::max() ||
        data_offset % 4 != 0 || mip >= level_count ||
        level_count > std::bit_width(std::max<u32>(header.width, header.height))) {
        return false;
    }

    ddsktx_texture_info info{};
    if (!ddsktx_parse(&info, &header, sizeof(header), nullptr) || info.width <= 0 || info.height <= 0) {
        return false;
    }
    const bool rgba = info.format == DDSKTX_FORMAT_RGBA8;
    const bool swizzle_bgra = rgba && header.gl_format == GL_BGRA_FORMAT;
    if (header.gl_type_size != 1) {
        return false;
    }
    if (rgba) {
        if (header.gl_type != GL_UNSIGNED_BYTE_FORMAT ||
            (header.gl_format != GL_RGBA_FORMAT && !swizzle_bgra)) {
            return false;
        }
    } else if (header.gl_type != 0 || header.gl_format != 0) {
        return false;
    }

    const auto block = GetBlockLayout(info.format);
    if (block.bytes == 0) {
        return false;
    }

    u64 offset = data_offset;
    for (u32 level = 0; level <= mip; ++level) {
        const u32 level_width = std::max(1u, static_cast<u32>(info.width) >> level);
        const u32 level_height = std::max(1u, static_cast<u32>(info.height) >> level);
        const u64 blocks_x = (static_cast<u64>(level_width) + block.width - 1) / block.width;
        const u64 blocks_y = (static_cast<u64>(level_height) + block.height - 1) / block.height;
        const u64 expected_size = blocks_x * blocks_y * block.bytes;

        constexpr u64 size_field_bytes = sizeof(u32_le);
        if (expected_size > std::numeric_limits<u32>::max() ||
            file_size - offset < size_field_bytes + expected_size) {
            return false;
        }
        if (level == mip) {
            u32_le image_size{};
            if (!file.Seek(offset, SEEK_SET) ||
                file.ReadBytes(&image_size, sizeof(image_size)) != sizeof(image_size) ||
                image_size != expected_size) {
                return false;
            }
            dst.resize(image_size);
            if (file.ReadBytes(dst.data(), dst.size()) != dst.size()) {
                dst.clear();
                return false;
            }
            if (swizzle_bgra) {
                for (std::size_t i = 0; i < dst.size(); i += 4) {
                    std::swap(dst[i], dst[i + 2]);
                }
            }
            width = level_width;
            height = level_height;
            format = info.format;
            return true;
        }
        // The supported layouts always occupy a multiple of four bytes.
        offset += size_field_bytes + expected_size;
    }
    return false;
}

bool ImageInterface::EncodePNG(const std::string& path, u32 width, u32 height,
                               std::span<const u8> src) {
    std::vector<u8> out;
    const u32 lodepng_ret = lodepng::encode(out, src.data(), width, height);
    if (lodepng_ret) {
        LOG_ERROR(Frontend, "Failed to encode {} because {}", path,
                  lodepng_error_text(lodepng_ret));
        return false;
    }

    FileUtil::IOFile file{path, "wb"};
    if (file.WriteBytes(out.data(), out.size()) != out.size()) {
        LOG_ERROR(Frontend, "Failed to save encode to path {}", path);
        return false;
    }

    return true;
}

} // namespace Frontend
