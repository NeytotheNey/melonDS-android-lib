// The scene's fragment shader, with WBUFFER and EDGE_MARK from the file that includes it

#define RENDER_VARYING in
#include "Common.glsl"

layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oAttr;

void main()
{
    oColor = uRenderMode == kShadowMask ? vec4(0.0) : fColor;
    oAttr = vec4(0.0);
#ifdef EDGE_MARK
    oAttr.g = fEdgeInfo == 0u ? 1.0 : Edges[fEdgeInfo & 0xFFFFu].x;
#endif
#ifdef WBUFFER
    gl_FragDepth = fZ;
#endif
}
