#version 450
#extension GL_GOOGLE_include_directive : require
#include "Common.glsl"

// Edge marking, over the color image
layout(location = 0) out vec4 oColor;

// the attr target holds ID/63 in 8 bits, which truncating can read back one low (ID 1 as 0)
int PolyID(vec4 attr)
{
    return int(attr.r * 63.0 + 0.5);
}

// attr G (the scene's edge flag): (2 * edge flag + depth biased) / 3
int AttrG(vec4 attr)
{
    return int(attr.g * 3.0 + 0.5);
}

// The DS's 24-bit depth: D24 reads back up to 0.5 more, and D32's fractions would mark edges between surfaces of equal depth.
int Depth(ivec2 coord, vec4 attr)
{
    float value = texelFetch(DepthBuffer, coord, 0).r * 16777216.0;
    int depth = int(value) + (fract(value) > 0.5 ? 1 : 0);
    return ((AttrG(attr) & 1) != 0) ? depth + int(uDepthUnbias * 16777216.0) : depth;
}

bool isgood(ivec2 coord, int refPolyID, int refDepth)
{
    // texelFetch outside a texture is undefined, so outside neighbors read the clear plane's values.
    if (any(lessThan(coord, ivec2(0))) || any(greaterThanEqual(coord, ivec2(uScreenSize))))
        return uPolyID != refPolyID && refDepth < int(uClearDepth * 16777216.0);

    vec4 attr = texelFetch(AttrBuffer, coord, 0);
    return PolyID(attr) != refPolyID && refDepth < Depth(coord, attr);
}

void main()
{
    ivec2 coord = ivec2(gl_FragCoord.xy);
    vec4 attr = texelFetch(AttrBuffer, coord, 0);

    oColor = vec4(0.0);
    if ((AttrG(attr) & 2) == 0)
        return;

    int polyid = PolyID(attr);
    int z = Depth(coord, attr);
    if (isgood(coord + ivec2(0, -uScale), polyid, z) ||
        isgood(coord + ivec2(0, uScale), polyid, z) ||
        isgood(coord + ivec2(-uScale, 0), polyid, z) ||
        isgood(coord + ivec2(uScale, 0), polyid, z))
    {
        // with antialiasing half covers the pixel, which isn't quite accurate
        oColor = vec4(uEdgeColors[polyid >> 3].bgr, (uDispCnt & (1 << 4)) != 0 ? 0.5 : 1.0);
    }
}
