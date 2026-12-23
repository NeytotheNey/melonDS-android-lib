// The scene's vertex shader, with WBUFFER and EDGE_MARK from the file that includes it

#define RENDER_VARYING out
#include "Common.glsl"

#ifndef WBUFFER
// VulkanDepthRange: with all but ZeroToOne clip space z goes from -w to w as in OpenGL, not from 0 to w
layout(constant_id = 1) const int uDepthRange = 0;
const int kZeroToOne = 0;
const int kClipOff = 1;
#endif

layout(location = 0) in uvec4 vPosition;
layout(location = 1) in uvec4 vColor;
layout(location = 2) in ivec2 vTexcoord;
layout(location = 3) in ivec3 vPolygonAttr;
#ifdef EDGE_MARK
layout(location = 4) in uint vEdgeInfo;
#endif

void main()
{
    int attr = vPolygonAttr.x;

    // precise, so the four builds and OpenGL's shader round alike; without it NVIDIA moves some vertices by a subpixel
    precise vec4 fpos;
    // positions are in 1 / (1 << VkScene::PosFrac) target pixels, which uPosScale undoes
    fpos.xy = (((vec2(vPosition.xy) * uPosScale) * 2.0) / uScreenSize) - 1.0;
#ifdef WBUFFER
    // z is 0, the near plane, so only the fragment shader's depth counts
    int zshift = (attr >> 16) & 0x1F;
    fpos.z = 0.0;
    fZ = (float(vPosition.z << zshift) + uDepthBias) / 16777216.0;
#else
    // The shift is at most 8 here; it drops bits 0-3 and 20-23.
    int zshift = (attr >> 16) & 0xF;
    uint zlow = uint((attr & 0xF) | ((attr >> 16) & 0xF0));
    float depth = float((vPosition.z << zshift) | zlow) + uDepthBias;
    // nothing clips what the bias moves past the ends, and a float target would keep it
    if (uDepthRange == kClipOff)
        depth = clamp(depth, 0.0, 16777215.0);
    fpos.z = uDepthRange == kZeroToOne ? depth / 16777216.0 : (depth / 8388608.0) - 1.0;
#endif
    fpos.w = float(vPosition.w) / 65536.0;
    fpos.xyz *= fpos.w;

    fColor = vec4(vColor) / vec4(255.0, 255.0, 255.0, 31.0);
    fTexcoord = vec2(vTexcoord) / 16.0;
    fPolygonAttr = vPolygonAttr;
#ifdef EDGE_MARK
    fEdgeInfo = vEdgeInfo;
    int numEdges = int(vEdgeInfo >> 16);
    int firstEdge = int(vEdgeInfo & 0xFFFFu);
    for (int i = 0; i < 4; i++)
        fEdges[i] = i < numEdges && firstEdge + i < Edges.length() ? Edges[firstEdge + i].xyz : vec3(0.0);
#endif

    gl_Position = fpos;
}
