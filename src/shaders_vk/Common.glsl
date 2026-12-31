// What the Vulkan shaders share with GPU3D_Vulkan_Types.h and GPU3D_Vulkan_Pipelines.h; build_shaders.py compares the layouts

// set 0 binding 0, a uniform buffer: VkSceneConfig
layout(std140, set = 0, binding = 0) uniform uConfig
{
    vec2 uScreenSize;
    int uDispCnt;
    vec4 uToonColors[32];
    vec4 uEdgeColors[8];
    vec4 uFogColor;
    float uFogDensity[34];
    int uFogOffset;
    int uFogShift;
    float uPosScale;
};

// both stages: VkPush
layout(push_constant) uniform uPush
{
    float uDepthBias;
    int uScale;
    int uOffsetX;
    int uOffsetY;
    int uPolyID;
    float uDepthUnbias;
    float uClearDepth;
    int uWBuffer;
};

// set 0 bindings 1 and 2, combined image samplers for texelFetch: R8_UINT 1024 x 512 and the palette, 1024 x 48 as R, G, B, A
layout(set = 0, binding = 1) uniform usampler2D TexMem;
layout(set = 0, binding = 2) uniform sampler2D TexPalMem;
// set 0 bindings 4 and 5, the same: VkTexelHeap's records, R8G8B8A8_UINT 1024 x 4096, and its colors, as the palette
layout(set = 0, binding = 4) uniform usampler2D TexHeap;
layout(set = 0, binding = 5) uniform sampler2D TexColor;
// set 0 binding 6, the same: VkUpscaledTextures' image, R8G8B8A8_UINT 4096 x 4096, or TexHeap while there is none
layout(set = 0, binding = 6) uniform usampler2D TexUpscaled;
// set 0 binding 3, a storage buffer: VkSceneEdge
layout(std430, set = 0, binding = 3) readonly buffer uEdges
{
    vec4 Edges[];
};
// set 1 bindings 0 and 1, combined image samplers of the final pass for texelFetch: depth in r, and the attribute target
layout(set = 1, binding = 0) uniform sampler2D DepthBuffer;
layout(set = 1, binding = 1) uniform sampler2D AttrBuffer;

// VkRenderMode, for the scene's fragment shaders
layout(constant_id = 0) const int uRenderMode = 0;
const int kOpaque = 0;
const int kTranslucent = 1;
const int kShadowMask = 2;

// The scene's varyings; RenderVert.glsl defines RENDER_VARYING as out and RenderFrag.glsl as in.
#ifdef RENDER_VARYING
layout(location = 0) smooth RENDER_VARYING vec4 fColor;
layout(location = 1) smooth RENDER_VARYING vec2 fTexcoord;
layout(location = 2) flat RENDER_VARYING ivec3 fPolygonAttr;
#ifdef WBUFFER
layout(location = 3) smooth RENDER_VARYING float fZ;
#endif
#ifdef EDGE_MARK
layout(location = 4) flat RENDER_VARYING uint fEdgeInfo;
// the polygon's first four edges, 0 for those it doesn't have, as reading them for each pixel is slow
layout(location = 5) flat RENDER_VARYING vec3 fEdges[4];
#endif
#endif
