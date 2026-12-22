// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#version 450 core
#extension GL_ARB_shader_stencil_export : require

// Inverse of vulkan_d24s8_to_rgba8.comp: reinterprets an RGBA8 color texture as D24S8 depth and
// stencil (Common::Color::EncodeRGBA8 -> Common::Color::DecodeD24S8).
// Byte 3 (stencil) lives in R; bytes 2, 1, 0 (24-bit depth MSB..LSB) live in G, B, A.

layout(binding = 0) uniform sampler2D color_tex;
layout(location = 0) in vec2 texcoord;

void main() {
    ivec2 max_coord = textureSize(color_tex, 0) - ivec2(1);
    ivec2 coord = clamp(ivec2(texcoord), ivec2(0), max_coord);
    uvec4 rgba = uvec4(texelFetch(color_tex, coord, 0) * 255.0 + 0.5);
    highp uint depth24 = (rgba.g << 16u) | (rgba.b << 8u) | rgba.a;
    gl_FragDepth = float(depth24) / 16777215.0;
    gl_FragStencilRefARB = int(rgba.r);
}
