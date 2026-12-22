// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <span>
#include "common/math_util.h"
#include "common/vector_math.h"

namespace VideoCore {

struct Offset {
    u32 x = 0;
    u32 y = 0;
};

struct Extent {
    u32 width = 1;
    u32 height = 1;
};

union ClearValue {
    Common::Vec4f color;
    struct {
        float depth;
        u8 stencil;
    };
};

struct TextureClear {
    u32 texture_level;
    u32 texture_layer;
    Common::Rectangle<u32> texture_rect;
    ClearValue value;
};

struct TextureCopy {
    u32 src_level;
    u32 dst_level;
    u32 src_layer;
    u32 dst_layer;
    Offset src_offset;
    Offset dst_offset;
    Extent extent;
};

struct TextureBlit {
    u32 src_level;
    u32 dst_level;
    u32 src_layer;
    u32 dst_layer;
    Common::Rectangle<u32> src_rect;
    Common::Rectangle<u32> dst_rect;
    /// The blit halves a picture the way the console's display transfer does: the pixels that
    /// fall into one are averaged, not one of them taken
    bool averages{};
    /// And what it makes is to hold no more detail than a picture of this many pixels, however
    /// many pixels its rectangle has (zero: as many as that has). See
    /// RasterizerCache::AccelerateDisplayTransfer.
    u32 detail_width{};
    u32 detail_height{};
};

/// A conversion between two surfaces that hold the same guest bytes with different layouts
/// (width, tiled or linear, or format). Pixel indices count guest pixels in memory order.
struct TextureRelayout {
    Common::Rectangle<u32> dst_rect; ///< Host rectangle of the destination to go through
    /// Index of a pixel in the source minus its index in the destination. For a source whose
    /// pixels are of another size than the destination's: the address of the destination minus
    /// the address of the source, in bytes.
    s32 pixel_delta;
    u32 first_pixel; ///< Range of destination pixel indices to fill
    u32 end_pixel;
};

struct BufferTextureCopy {
    u32 buffer_offset;
    u32 buffer_size;
    Common::Rectangle<u32> texture_rect;
    u32 texture_level;
};

struct StagingData {
    u32 size;
    u32 offset;
    std::span<u8> mapped;
};

class SurfaceParams;
struct FramebufferParams;

u32 MipLevels(u32 width, u32 height, u32 max_level);

/// Returns the exact byte span of a PICA tiled texture including all mip levels up to `max_level`.
/// Matches PICA hardware and SurfaceParams::CalculateSurfaceSize (levels stop at 8x8 tiles).
[[nodiscard]] constexpr u32 TextureByteSize(u32 width, u32 height, u32 bits_per_pixel,
                                            u32 max_level) noexcept {
    u32 total = 0;
    u32 level_w = width;
    u32 level_h = height;
    for (u32 level = 0; level <= max_level; level++) {
        total += level_w * level_h * bits_per_pixel / 8;
        if (level_w <= 8 || level_h <= 8) {
            break;
        }
        level_w >>= 1;
        level_h >>= 1;
    }
    return total;
}

/**
 * Encodes a linear texture to the expected linear or tiled format.
 *
 * @param surface_info Structure used to query the surface information.
 * @param start_addr The start address of the dest data. Used if tiled.
 * @param end_addr The end address of the dest data. Used if tiled.
 * @param source_tiled The source linear texture data.
 * @param dest_linear The output buffer where the encoded linear or tiled data will be written to.
 * @param convert Whether the pixel format needs to be converted.
 */
void EncodeTexture(const SurfaceParams& surface_info, PAddr start_addr, PAddr end_addr,
                   std::span<u8> source, std::span<u8> dest, bool convert = false);

/**
 * Decodes a linear or tiled texture to the expected linear format.
 *
 * @param surface_info Structure used to query the surface information.
 * @param start_addr The start address of the source data. Used if tiled.
 * @param end_addr The end address of the source data. Used if tiled.
 * @param source_tiled The source linear or tiled texture data.
 * @param dest_linear The output buffer where the decoded linear data will be written to.
 * @param convert Whether the pixel format needs to be converted.
 */
void DecodeTexture(const SurfaceParams& surface_info, PAddr start_addr, PAddr end_addr,
                   std::span<u8> source, std::span<u8> dest, bool convert = false);

/**
 * Puts tiled ETC1 data into the blocks a GPU decodes (ETC2 RGB8, of which ETC1 is a part), in
 * rows from the top of the picture (see SurfaceBase::keeps_etc_blocks). Half a byte a pixel.
 *
 * @param surface_info The rectangle the data is of, whole tiles from its first.
 * @param source The tiled ETC1 data.
 * @param dest Where the blocks go, row by row.
 */
void TranscodeETC1(const SurfaceParams& surface_info, std::span<const u8> source,
                   std::span<u8> dest);

} // namespace VideoCore
