// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#version 450 core

// Reinterprets a 16-bit RGBA4 texture as RGB5A1 (Common::Color::EncodeRGBA4 -> DecodeRGB5A1).

layout(binding = 0) uniform lowp sampler2D color_tex;
layout(location = 0) in vec2 texcoord;
layout(location = 0) out lowp vec4 frag_color;

void main() {
    ivec2 max_coord = textureSize(color_tex, 0) - ivec2(1);
    ivec2 coord = clamp(ivec2(texcoord), ivec2(0), max_coord);
    lowp ivec4 rgba4 = ivec4(texelFetch(color_tex, coord, 0) * 15.0 + 0.5);
    lowp ivec3 rgb5 = ((rgba4.rgb << ivec3(1, 2, 3)) | (rgba4.gba >> ivec3(3, 2, 1))) & 0x1F;
    frag_color = vec4(vec3(rgb5) / 31.0, float(rgba4.a & 1));
}
