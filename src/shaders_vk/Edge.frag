#version 450
#extension GL_GOOGLE_include_directive : require
#include "Common.glsl"

// Edge marking, over the color image
layout(location = 0) out vec4 oColor;

void main()
{
    ivec2 coord = ivec2(gl_FragCoord.xy);
    oColor = min(vec4(texelFetch(DepthBuffer, coord, 0).r) * texelFetch(AttrBuffer, coord, 0), 0.0);
}
