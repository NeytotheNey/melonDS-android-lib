#version 450
#extension GL_GOOGLE_include_directive : require
#include "Common.glsl"

// The clear plane from texture slots 2 and 3
layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oAttr;

void main()
{
    oColor = vec4(float(texelFetch(TexMem, ivec2(uOffsetX, uOffsetY), 0).r));
    oAttr = vec4(float(uPolyID) / 63.0, 0.0, 0.0, 0.0);
    gl_FragDepth = 0.0;
}
