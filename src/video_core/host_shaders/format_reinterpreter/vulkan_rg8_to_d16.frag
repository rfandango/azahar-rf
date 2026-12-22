// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#version 450 core

// Inverse of vulkan_d16_to_rg8.comp: reinterprets a 2-byte RG8 (HILO8) color texture as a 16-bit
// depth buffer (Common::Color::EncodeRG8 -> Common::Color::DecodeD16).
// Byte 1 (high byte of D16) lives in R, byte 0 (low byte of D16) lives in G.

layout(binding = 0) uniform sampler2D color_tex;
layout(location = 0) in vec2 texcoord;

void main() {
    ivec2 max_coord = textureSize(color_tex, 0) - ivec2(1);
    ivec2 coord = clamp(ivec2(texcoord), ivec2(0), max_coord);
    uvec2 rg = uvec2(texelFetch(color_tex, coord, 0).rg * 255.0 + 0.5);
    highp uint depth16 = (rg.x << 8u) | rg.y;
    gl_FragDepth = float(depth16) / 65535.0;
}
