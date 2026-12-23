#version 450
#extension GL_GOOGLE_include_directive : require
#include "Common.glsl"

// Fog, over the color image
layout(location = 0) out vec4 oColor;

// The density for a 24-bit depth, between two entries of the table
float FogDensity(int depth)
{
    if (depth < uFogOffset)
        return uFogDensity[0];

    // the shift drops high bits past 32, as in the software renderer
    uint pos = (uint(depth - uFogOffset) >> 2) << uint(uFogShift);
    int id = int(pos >> 17);
    if (id >= 32)
        return uFogDensity[32];

    return mix(uFogDensity[id], uFogDensity[id + 1], float(pos & 0x1FFFFu) / 131072.0);
}

void main()
{
    ivec2 coord = ivec2(gl_FragCoord.xy);

    oColor = vec4(0.0);
    if (texelFetch(AttrBuffer, coord, 0).b != 0.0)
    {
        // The DS's 24-bit depth: D24 reads back up to 0.5 more, D32 keeps fractions.
        float value = texelFetch(DepthBuffer, coord, 0).r * 16777216.0;
        oColor = vec4(FogDensity(int(value) + (fract(value) > 0.5 ? 1 : 0)));
    }
}
