#version 450
#extension GL_GOOGLE_include_directive : require
#include "Common.glsl"

// The frontend's depth texture: the 24-bit depth in RGB, R highest, and the flags in A
layout(location = 0) out vec4 oColor;

void main()
{
    ivec2 coord = ivec2(gl_FragCoord.xy);
    // The DS's 24-bit depth, as OpenGL's resolve: D32's fractions are cut off, as AMD's OpenGL does when it stores D24.
    int depth = min(int(texelFetch(DepthBuffer, coord, 0).r * 16777216.0), 0xFFFFFF);

    // 4 W-buffer, 8 other camera, 16 sun shadow, 32 light, 64 UI; A has 8 bits, so the limits are halfway between the tags
    float tag = texelFetch(AttrBuffer, coord, 0).a;
    int flags = (uWBuffer != 0 ? 4 : 0) | (tag > 0.75 ? 8 : (tag > 0.375 ? 16 : (tag > 0.1875 ? 32 : (tag > 0.0625 ? 64 : 0))));
    oColor = vec4(ivec4(depth >> 16, (depth >> 8) & 0xFF, depth & 0xFF, flags)) / 255.0;
}
