/*
    Copyright 2016-2025 melonDS team

    This file is part of melonDS.

    melonDS is free software: you can redistribute it and/or modify it under
    the terms of the GNU General Public License as published by the Free
    Software Foundation, either version 3 of the License, or (at your option)
    any later version.

    melonDS is distributed in the hope that it will be useful, but WITHOUT ANY
    WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
    FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

    You should have received a copy of the GNU General Public License along
    with melonDS. If not, see http://www.gnu.org/licenses/.
*/

// What the Vulkan renderer's parts hand each other; no Vulkan header, so the scene and the draw list build and test without one

#ifndef GPU3D_VULKAN_TYPES_H
#define GPU3D_VULKAN_TYPES_H

#include <cstddef>
#include <cstring>

#include "GPU3D.h"
#include "NonStupidBitfield.h"
#include "types.h"

namespace melonDS
{

// Frames in flight and shared color images: frame i always draws into image i, one after the other per drawn render.
constexpr u32 kVkFrames = 2;

// ---- GPU data, byte for byte what the OpenGL renderer uploads

// One vertex; the comments are its shader inputs (shaders_vk/RenderVert.glsl).
struct VkSceneVertex
{
    u16 Position[4];  // location 0, uvec4: x and y in 1 / (1 << VkScene::PosFrac) target pixels, z shifted into 16 bits, w
    u8 Color[4];      // location 1, uvec4: RGB of 0 to 255, the polygon's alpha of 0 to 31
    s16 TexCoord[2];  // location 2, ivec2
    u32 Attr;         // location 3, ivec3.x: polygon attributes, bit 8 facing, bit 9 W-buffer, and VkPackDepth's bits
    u32 TexWord;      // location 3, ivec3.y: TexParam's low 16 bits, the texture's address / 8, or kVkTexWordHeap's
    u32 TexAttr;      // location 3, ivec3.z: TexParam >> 16 | TexPalette << 16
};
static_assert(sizeof(VkSceneVertex) == 28);
static_assert(offsetof(VkSceneVertex, Color) == 8 && offsetof(VkSceneVertex, TexCoord) == 12 && offsetof(VkSceneVertex, Attr) == 16);

// VkSceneVertex::TexWord of a texture in the texel heap; the low 22 bits are its first texel there.
constexpr u32 kVkTexWordHeap = 0x40000000;
constexpr u32 kVkTexWordColor = 0x400000;  // in the color plane too
constexpr u32 kVkTexWordAlpha = 0x800000;  // whose alpha is in the records
// With VkPipelineKey::TexUpscaled it is the texture's first tile in VkUpscaledTextures' image instead.

// Bits of VkSceneVertex::Attr that POLYGON_ATTR leaves free, GLRenderer's VtxAttr_ ones: what the fragment shader writes to attribute A.
constexpr u32 kVkVtxAttrUi = 1u << 10;           // a UI texture's polygon
constexpr u32 kVkVtxAttrLight = 1u << 12;        // a light texture's
constexpr u32 kVkVtxAttrSunShadow = 1u << 13;    // a sun shadow's vertex
constexpr u32 kVkVtxAttrOtherCamera = 1u << 30;  // a polygon of another camera than VkSceneInput::TagCamera

// Set 0 binding 0, a std140 uniform buffer (uConfig in shaders_vk/Common.glsl); colors are v / 31 in R, G, B order.
struct VkSceneConfig
{
    float ScreenSize[2];      // the targets, in pixels
    u32 DispCnt;              // DISP3DCNT
    u32 Pad0;
    float ToonColors[32][4];  // a stays 0
    float EdgeColors[8][4];   // a stays 0
    float FogColor[4];        // R, G, B, A, but the fog's blend constant is B, G, R, A, like the color image
    float FogDensity[34][4];  // density / 127 in the first of each four
    u32 FogOffset;
    u32 FogShift;
    float PosScale;           // 1 / (1 << VkScene::PosFrac)
    u32 Pad1;
};
static_assert(sizeof(VkSceneConfig) == 1232);
static_assert(offsetof(VkSceneConfig, DispCnt) == 8 && offsetof(VkSceneConfig, ToonColors) == 16);
static_assert(offsetof(VkSceneConfig, EdgeColors) == 528 && offsetof(VkSceneConfig, FogColor) == 656);
static_assert(offsetof(VkSceneConfig, FogDensity) == 672 && offsetof(VkSceneConfig, FogOffset) == 1216);
static_assert(offsetof(VkSceneConfig, FogShift) == 1220 && offsetof(VkSceneConfig, PosScale) == 1224);

// Push constants of both stages (uPush in shaders_vk/Common.glsl); only DepthBias differs between a frame's draws.
struct VkPush
{
    float DepthBias;    // scene: added to the depth, in 24-bit depth units
    s32 Scale;          // clear bitmap, edge: target pixels per DS pixel
    s32 OffsetX;        // clear bitmap: its scroll less the target's columns left of native column 0, 0 to 255
    s32 OffsetY;        // clear bitmap: the same for the rows
    s32 PolyID;         // clear bitmap, edge: the clear plane's polygon ID
    float DepthUnbias;  // edge: what a depth-equal polygon was moved forward by, over 2^24
    float ClearDepth;   // edge: the clear plane's depth, over 2^24
    s32 WBuffer;        // depth resolve
};
static_assert(sizeof(VkPush) == 32 && offsetof(VkPush, PolyID) == 16 && offsetof(VkPush, WBuffer) == 28);

// ---- pipeline state; every number that names a Vulkan enum has its value, so it can be cast

// The shaders a pipeline runs; all but the scene draw one triangle over the whole target (Quad.vert).
enum VkProgram : u32
{
    VkProgram_Scene,         // RenderZ or RenderW, their Edge builds with VkPipelineKey::EdgeMark
    VkProgram_ClearBitmap,   // the clear plane from texture slots 2 and 3
    VkProgram_StencilClear,  // zeroes the shadow bit, as vkCmdClearAttachments ignores the write mask
    VkProgram_Edge,          // in the final pass
    VkProgram_Fog,           // in the final pass
    VkProgram_DepthResolve,  // in a pass of its own, while the frontend wants depth
};

// Specialization constant 0 of the scene's fragment shaders.
enum VkRenderMode : u32
{
    VkRenderMode_Opaque,
    VkRenderMode_Translucent,
    VkRenderMode_ShadowMask,
};

// VkCompareOp
enum VkCompare : u32
{
    VkCompare_Less = 1,
    VkCompare_Equal = 2,
    VkCompare_LessEqual = 3,
    VkCompare_Greater = 4,
    VkCompare_NotEqual = 5,
    VkCompare_Always = 7,
};

// VkStencilOp
enum VkStencilAction : u32
{
    VkStencilAction_Keep = 0,
    VkStencilAction_Zero = 1,
    VkStencilAction_Replace = 2,
    VkStencilAction_Invert = 5,
};

// What a draw does with the stencil: bit 7 no polygon yet or shadow, bit 6 translucent, bits 0 to 5 the polygon ID.
enum VkStencil : u32
{
    VkStencil_Off,           // no stencil test
    VkStencil_Opaque,
    VkStencil_Skirt,
    VkStencil_Clear0Mask,    // Clear0: against a clear plane with alpha 0
    VkStencil_Clear0Shadow,
    VkStencil_Clear0Trans,
    VkStencil_Mask,
    VkStencil_MaskEqual,     // both draws of a depth-equal mask
    VkStencil_ShadowCut,     // a shadow's first draw: none on its own polygon ID
    VkStencil_ShadowDraw,    // and the second
    VkStencil_Trans,
    VkStencil_MaskClear,     // VkProgram_StencilClear
    VkStencil_ClearBitmap,   // VkProgram_ClearBitmap
    VkStencil_Count,
};

struct VkStencilState
{
    VkCompare Compare;
    VkStencilAction Fail, DepthFail, Pass;
    u8 ReadMask;
};

// The part of a preset that is the same for each polygon; Compare, Fail, DepthFail and Pass are baked into the pipeline.
constexpr VkStencilState kVkStencilStates[VkStencil_Count] =
{
    {VkCompare_Always, VkStencilAction_Keep, VkStencilAction_Keep, VkStencilAction_Keep, 0},
    {VkCompare_Always, VkStencilAction_Keep, VkStencilAction_Keep, VkStencilAction_Replace, 0xFF},
    {VkCompare_Less, VkStencilAction_Keep, VkStencilAction_Keep, VkStencilAction_Replace, 0x80},
    {VkCompare_Equal, VkStencilAction_Keep, VkStencilAction_Invert, VkStencilAction_Keep, 0xFF},
    {VkCompare_Equal, VkStencilAction_Keep, VkStencilAction_Keep, VkStencilAction_Invert, 0xFF},
    {VkCompare_Equal, VkStencilAction_Keep, VkStencilAction_Keep, VkStencilAction_Invert, 0xFE},
    {VkCompare_Always, VkStencilAction_Keep, VkStencilAction_Replace, VkStencilAction_Keep, 0x80},
    {VkCompare_Always, VkStencilAction_Keep, VkStencilAction_Keep, VkStencilAction_Replace, 0x80},
    {VkCompare_Equal, VkStencilAction_Keep, VkStencilAction_Keep, VkStencilAction_Zero, 0x3F},
    {VkCompare_Equal, VkStencilAction_Keep, VkStencilAction_Keep, VkStencilAction_Replace, 0x80},
    {VkCompare_NotEqual, VkStencilAction_Keep, VkStencilAction_Keep, VkStencilAction_Replace, 0x7F},
    {VkCompare_Always, VkStencilAction_Replace, VkStencilAction_Replace, VkStencilAction_Replace, 0xFF},
    {VkCompare_Always, VkStencilAction_Replace, VkStencilAction_Replace, VkStencilAction_Replace, 0xFF},
};

// The clear plane's stencil.
constexpr u8 kVkClearStencil = 0xFF;

// The reference of a preset for a polygon ID of 0 to 63.
constexpr u8 VkStencilRef(VkStencil preset, u32 polyID)
{
    switch (preset)
    {
    case VkStencil_Opaque:
    case VkStencil_Skirt:
    case VkStencil_ShadowCut:    return (u8)polyID;
    case VkStencil_Clear0Mask:
    case VkStencil_Clear0Trans:  return 0xFF;
    case VkStencil_Clear0Shadow: return 0xFE;
    case VkStencil_Mask:
    case VkStencil_MaskEqual:    return 0x80;
    case VkStencil_ShadowDraw:   return (u8)(0xC0 | polyID);
    case VkStencil_Trans:        return (u8)(0x40 | polyID);
    case VkStencil_ClearBitmap:  return kVkClearStencil;
    default:                     return 0;
    }
}

// The write mask of a preset for a polygon ID of 0 to 63.
constexpr u8 VkStencilWriteMask(VkStencil preset, u32 polyID)
{
    switch (preset)
    {
    case VkStencil_Opaque:
    case VkStencil_Skirt:
    case VkStencil_ClearBitmap:  return 0xFF;
    case VkStencil_Clear0Mask:   return 0x01;
    case VkStencil_Clear0Shadow:
    case VkStencil_Clear0Trans:  return (u8)~(0x40 | polyID);
    case VkStencil_Mask:
    case VkStencil_MaskEqual:
    case VkStencil_ShadowCut:
    case VkStencil_MaskClear:    return 0x80;
    case VkStencil_ShadowDraw:
    case VkStencil_Trans:        return 0x7F;
    default:                     return 0;
    }
}

// The color target's blending; the attribute target never blends, which needs the independentBlend feature.
enum VkBlend : u32
{
    VkBlend_Off,
    VkBlend_Trans,     // translucent and shadow with DISP3DCNT bit 3
    VkBlend_TransOff,  // the same without it: the color replaces, the alpha is still the larger one
    VkBlend_Edge,
    VkBlend_Fog,
    VkBlend_FogAlpha,  // DISP3DCNT bit 6
    VkBlend_Count,
};

// VkBlendFactor and VkBlendOp numbers; the color's op is always VK_BLEND_OP_ADD.
struct VkBlendState
{
    u8 SrcColor, DstColor, SrcAlpha, DstAlpha, AlphaOp;
};

constexpr VkBlendState kVkBlendStates[VkBlend_Count] =
{
    {1, 0, 1, 0, 0},
    {6, 7, 1, 1, 4},
    {1, 0, 1, 1, 4},
    {6, 7, 0, 1, 0},
    {10, 7, 10, 7, 0},
    {0, 1, 10, 7, 0},
};

// Bits of VkPipelineKey::AttrMask, VkColorComponentFlags of the attribute target.
enum VkAttrMask : u32
{
    VkAttrMask_PolyID = 1 << 0,  // R, opaque polygon ID / 63
    VkAttrMask_Edge = 1 << 1,    // G, (2 * edge flag + depth biased) / 3
    VkAttrMask_Fog = 1 << 2,     // B, fog flag
    VkAttrMask_Tag = 1 << 3,     // A, the depth resolve's tags, only while the frontend wants depth
};

// All that picks a pipeline, 0 in fields its program doesn't use; stencil masks and reference, blend constants, viewport and scissor are dynamic.
struct VkPipelineKey
{
    u32 Program : 3;       // VkProgram
    u32 WBuffer : 1;       // scene: the build that writes the depth itself
    u32 Mode : 2;          // scene: VkRenderMode
    u32 EdgeMark : 1;      // scene: the build that writes attribute G, for VkRenderMode_Opaque only
    u32 NoDiscard : 1;     // scene, Z-buffered and opaque: no pixel can be see-through, so the depth test can come before the shader
    u32 Lines : 1;         // line list, else triangle list
    u32 DepthCompare : 3;  // VkCompare; VkCompare_Always without DepthWrite turns the test off
    u32 DepthWrite : 1;
    u32 Blend : 3;         // VkBlend
    u32 ColorWrite : 1;    // all four channels or none
    u32 AttrMask : 4;      // VkAttrMask
    u32 Stencil : 4;       // VkStencil
    u32 TexPlane : 1;      // scene, in the likeliest keys: every texel is in the heap's color plane, so the shader has no other way to get one
    u32 Sun : 1;           // scene: the sun shadows' draws, in their own pass and with the larger value in the attribute target
    u32 TexUpscaled : 1;   // scene: every texture is one of VkUpscaledTextures'
    u32 Unused : 4;        // 0

    [[nodiscard]] u32 Packed() const noexcept
    {
        u32 value;
        memcpy(&value, this, sizeof(value));
        return value;
    }
    bool operator==(const VkPipelineKey& other) const noexcept { return Packed() == other.Packed(); }
    bool operator!=(const VkPipelineKey& other) const noexcept { return Packed() != other.Packed(); }
};
static_assert(sizeof(VkPipelineKey) == 4 && VkStencil_Count <= 16 && VkBlend_Count <= 8);

// The final pass's edge marking pipeline, the same key for building it ahead and for drawing.
inline VkPipelineKey VkEdgeKey() noexcept
{
    VkPipelineKey key {};
    key.Program = VkProgram_Edge;
    key.DepthCompare = VkCompare_Always;
    key.Blend = VkBlend_Edge;
    key.ColorWrite = 1;
    return key;
}

// And its fog pipeline; alphaOnly is DISP3DCNT bit 6.
inline VkPipelineKey VkFogKey(bool alphaOnly) noexcept
{
    VkPipelineKey key {};
    key.Program = VkProgram_Fog;
    key.DepthCompare = VkCompare_Always;
    key.Blend = alphaOnly ? VkBlend_FogAlpha : VkBlend_Fog;
    key.ColorWrite = 1;
    return key;
}

// The depth resolve's pipeline.
inline VkPipelineKey VkDepthResolveKey() noexcept
{
    VkPipelineKey key {};
    key.Program = VkProgram_DepthResolve;
    key.DepthCompare = VkCompare_Always;
    key.ColorWrite = 1;
    return key;
}

// A scene draw's key in a frame with depth: as GLRenderer's tagmask and TransTagMask, the tag goes with the depth, where a draw writes it.
inline VkPipelineKey VkTagKey(VkPipelineKey key) noexcept
{
    if (key.Program == VkProgram_Scene && key.DepthWrite)
        key.AttrMask |= VkAttrMask_Tag;
    return key;
}

// The sun shadows' pipeline, for VkRenderMode_Opaque or VkRenderMode_Translucent.
inline VkPipelineKey VkSunKey(VkRenderMode mode) noexcept
{
    VkPipelineKey key {};
    key.Program = VkProgram_Scene;
    key.Mode = mode;
    key.DepthCompare = VkCompare_LessEqual;
    key.AttrMask = VkAttrMask_Tag;
    key.Sun = 1;
    return key;
}

// ---- a frame's input

// Texture memory changed since the last drawn frame, a bit per 512 bytes; the first frame's has every bit set.
struct VkTextureDirty
{
    NonStupidBitField<512*1024 / 512> Texture;
    NonStupidBitField<128*1024 / 512> Palette;  // only the first 96 KB is ever mapped
    bool TextureChanged = false;
    bool PaletteChanged = false;

    // Adds the chunks of a render that was left out.
    void Add(const VkTextureDirty& other) noexcept
    {
        Texture |= other.Texture;
        Palette |= other.Palette;
        TextureChanged |= other.TextureChanged;
        PaletteChanged |= other.PaletteChanged;
    }
};

class VkTextureScan;
class VkTexelHeap;
class VkUpscaledTextures;
class VkTextureSets;

// All that BuildVkScene reads, so a test can fill it without a GPU; pointers are the caller's and only read during the call.
struct VkSceneInput
{
    // GPU3D::RenderPolygonRAM and RenderNumPolygons, degenerate ones too
    const Polygon* const* Polygons = nullptr;
    u32 NumPolygons = 0;

    // GPU3D's latched registers of the same names with Render in front
    u32 DispCnt = 0;
    u32 ClearAttr1 = 0;
    u32 ClearAttr2 = 0;
    u32 FogColor = 0;
    u32 FogOffset = 0;
    u32 FogShift = 0;
    const u16* ToonTable = nullptr;       // 32 entries
    const u16* EdgeTable = nullptr;       // 8 entries
    const u8* FogDensityTable = nullptr;  // 34 entries

    // the view the polygons were built for, GPU3D's RenderView fields
    int RenderViewWidth = 256;
    int RenderViewMargin = 0;
    int RenderViewShiftX = 0;
    int RenderViewShiftY = 0;

    // the targets in DS pixels, and the scale: TargetWidth * Scale by (192 + 2 * TargetMargin) * Scale pixels
    int TargetWidth = 256;
    int TargetMargin = 0;
    int TargetShiftX = 0;
    int TargetShiftY = 0;
    int Scale = 1;

    // GPU::GLSeams (bit 0 keeps position fractions, bit 1 grows skirts), GPU::GLEdgeMark != 0 and GPU::GLEdgeSkip != 0
    int Seams = 0;
    bool EdgeMark = true;
    bool EdgeSkip = true;

    // GPU::GLNoDiscard: opaque polygons that can't be see-through draw without a discard; bit 1 finds more of them with Scan
    int NoDiscard = 0;
    // for bit 1 of NoDiscard and of TransSkip, which find less without it
    VkTextureScan* Scan = nullptr;

    // GPU::GLTexCache: decodes the textures ahead, null for none
    VkTexelHeap* Heap = nullptr;

    // GPU::TexUpscale: draws textures at 4 times their size, null for none
    VkUpscaledTextures* Upscaled = nullptr;

    // GPU::GLTransSkip bits 0 and 1: leaves out translucent polygons' draws that can't change a pixel
    int TransSkip = 0;

    // the frontend's hidden, light, UI and focus textures and the texture listing, null while it has none of them
    VkTextureSets* Sets = nullptr;

    // the picture gets depth: draws write attribute A, and polygons of a camera other than TagCamera are marked
    bool DepthWanted = false;
    u8 TagCamera = GPU3D::NoSceneCamera;

    // the frontend's sun shadows, null for none, and what else they need: GPU3D's RenderCamera and RenderCameras, GPU::VRAMFlat_Texture
    const SunShadows* Sun = nullptr;
    const GPU3D::SceneCamera* Camera = nullptr;
    const GPU3D::CameraTable* Cameras = nullptr;
    const u8* TextureMemory = nullptr;

    [[nodiscard]] int TargetLeft() const noexcept { return (TargetWidth - 256) / 2 + TargetShiftX; }
    [[nodiscard]] int TargetTop() const noexcept { return TargetMargin + TargetShiftY; }
};

// ---- a frame's scene, made by BuildVkScene

// The OpenGL renderer's capacities: a bank's vertices, three more per polygon and four skirt corners each.
constexpr u32 kVkMaxVertices = VertexRAMSize + 7 * PolygonRAMSize;
constexpr u32 kVkMaxSkirtIndices = PolygonRAMSize * 24;
constexpr u32 kVkMaxIndices = PolygonRAMSize * 30 + kVkMaxSkirtIndices;
constexpr u32 kVkMaxEdges = PolygonRAMSize * 10;
static_assert(kVkMaxVertices <= 65536 && kVkMaxEdges <= 65536);

// VkScenePolygon::RenderKey's bit for VkPipelineKey::NoDiscard.
constexpr u32 kVkRenderKeyNoDiscard = 0x8000;
// And the one for VkPipelineKey::TexPlane.
constexpr u32 kVkRenderKeyTexPlane = 0x40000;
// And for VkPipelineKey::TexUpscaled.
constexpr u32 kVkRenderKeyTexUpscaled = 0x80000;

// What a translucent polygon drawn as opaque too has: pixels of alpha 31, for its opaque draw, and of 1 to 30, for the translucent one.
enum VkAlphaClass : u8
{
    VkAlphaClass_Full = 1,
    VkAlphaClass_Partial = 2,
};

struct VkScenePolygon
{
    const Polygon* PolyData;  // the input's, gone when RenderFrame returns
    u32 FirstIndex;
    u32 NumIndices;
    u32 FirstSkirtIndex;
    u32 NumSkirtIndices;
    // SetupPolygon's: consecutive polygons with the same RenderKey and Lines draw together
    u32 RenderKey;
    u32 TexWord;
    bool Lines;  // not for a line polygon on one DS pixel, which is two triangles
    // its texture is one of the light or the UI textures
    bool Light;
    bool Ui;
    // VkAlphaClass bits, both unless VkSceneInput::TransSkip bit 1 found less
    u8 AlphaClass;
};

// Set 0 binding 3's element: inward normal and offset, in target pixels, less than 0 outside; w is 0.
struct VkSceneEdge
{
    float X, Y, Offset, Pad;
};
static_assert(sizeof(VkSceneEdge) == 16);

// Sun shadows that draw together, as VkRenderMode_Opaque or VkRenderMode_Translucent.
struct VkSunDraw
{
    u32 FirstIndex;
    u32 NumIndices;
    VkRenderMode Mode;
};
// What moves their depth forward, GLRenderer's SunShadowDepthBias.
constexpr float kVkSunDepthBias = 3.0f * 512.0f;

// About 3 MB, allocated once by its owner and filled again for each frame; only the Num parts are valid.
struct VkScene
{
    VkSceneConfig Config;
    // every member but DepthBias, which comes from the draws
    VkPush Push;

    // the clear plane, for the render pass: color as stored (B, G, R, A), polygon ID / 63, 0, fog flag, 0
    float ClearColor[4];
    float ClearAttr[4];
    float ClearDepth;

    int Width, Height;     // the targets, in pixels
    int Scale;
    bool HasPolygons;      // VkSceneInput::NumPolygons != 0; without them only the clear plane is drawn, no edge or fog
    bool WBuffer;          // of the input's first polygon, degenerate or not
    bool ClearBitmap;      // DISP3DCNT bit 14: VkProgram_ClearBitmap is the first draw
    bool Clear0;           // the clear attribute's alpha is 0, also when a clear bitmap covers it
    bool SkipRedrawn;      // VkSceneInput::TransSkip bit 0: no opaque draw again of what the clear alpha 0 pass drew
    bool EdgeMark;         // opaque draws write the edge flag: marking is on and a polygon is drawn opaque
    bool EdgePass;         // the final pass marks edges
    bool FogPass;          // and draws fog
    bool DepthTags;        // VkSceneInput::DepthWanted: draws tag attribute A, and the depth is resolved

    // vertex positions are in 1 / (1 << PosFrac) target pixels, PosGrow asks for skirts
    int PosFrac;
    bool PosGrow;
    // for a polygon line's row in the target (GLRenderer::TargetRow)
    bool WideFrameY;
    int FrameMargin, FrameTop, TargetTop;

    // the polygons to draw, in render order without the degenerate and hidden ones; FirstTranslucent is -1 when there is none
    u32 NumPolygons;
    int FirstTranslucent;
    VkScenePolygon Polygons[PolygonRAMSize];

    u32 NumVertices;
    VkSceneVertex Vertices[kVkMaxVertices];
    // one per vertex with EdgeMark: the polygon's first edge | their number << 16, 0 flags every fragment
    u32 EdgeInfo[kVkMaxVertices];
    u32 NumEdges;
    VkSceneEdge Edges[kVkMaxEdges];
    // the polygons', then the skirts' and the sun shadows'
    u32 NumIndices;
    u16 Indices[kVkMaxIndices];
    // the skirts' until BuildVkScene appends them to Indices
    u32 NumSkirtIndices;
    u16 SkirtIndices[kVkMaxSkirtIndices];
    // the opaque ones, then the translucent ones; at most one a shadow and mode
    u32 NumSunDraws;
    VkSunDraw SunDraws[2 * PolygonRAMSize];
};

// ---- a frame's draws, made by BuildVkDrawList

struct VkDraw
{
    VkPipelineKey Key;
    u32 FirstIndex;
    u32 IndexCount;  // 0 for the programs that draw one triangle over the target
    float DepthBias;
    s32 RowTop, RowBottom;  // the scissor, the target's full width by rows RowTop up to RowBottom
    u8 StencilRef, StencilReadMask, StencilWriteMask;
};

// All draws of the scene pass in order, the clear bitmap included; the final pass's edge and fog are not in it.
struct VkDrawList
{
    // room for five draws a polygon and the shadow bit's clears; what doesn't fit is left out
    static constexpr u32 MaxDraws = PolygonRAMSize * 8;
    u32 NumDraws = 0;
    VkDraw Draws[MaxDraws];
};

}

#endif
