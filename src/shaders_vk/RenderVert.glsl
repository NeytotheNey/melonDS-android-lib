// The scene's vertex shader, with WBUFFER and EDGE_MARK from the file that includes it

#define RENDER_VARYING out
#include "Common.glsl"

layout(location = 0) in uvec4 vPosition;
layout(location = 1) in uvec4 vColor;
layout(location = 2) in ivec2 vTexcoord;
layout(location = 3) in ivec3 vPolygonAttr;
#ifdef EDGE_MARK
layout(location = 4) in uint vEdgeInfo;
#endif

void main()
{
    fColor = vec4(vColor);
    fTexcoord = vec2(vTexcoord);
    fPolygonAttr = vPolygonAttr;
#ifdef WBUFFER
    fZ = uDepthBias;
#endif
#ifdef EDGE_MARK
    fEdgeInfo = vEdgeInfo;
#endif
    gl_Position = vec4(vec2(vPosition.xy) * uPosScale, 0.0, 1.0);
}
