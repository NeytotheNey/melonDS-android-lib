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

// The polygons' vertices, indices and render keys, and the frame's constants

#include "GPU3D_Vulkan_Scene.h"
#include "GPU3D_Vulkan_Sun.h"
#include "GPU3D_Vulkan_TexScan.h"
#include "GPU3D_Vulkan_TexSets.h"
#include "GPU3D_Vulkan_TexUpscale.h"
#include "GPU3D_Vulkan_TexelHeap.h"

#include <algorithm>
#include <iterator>

namespace melonDS
{

namespace
{

// A 5-bit DS color channel of c, from bit shift up; divided as a double, for the same bits as OpenGL's.
float ColorChannel5(u32 c, int shift)
{
    return (float)((c >> shift) & 0x1F) / 31.0;
}

void SetColor(float* out, u32 c)
{
    for (int i = 0; i < 3; i++)
        out[i] = ColorChannel5(c, i * 5);
}

// Whether a draw of the polygon is opaque, which is what can set the edge flag.
bool DrawsOpaque(const Polygon& polygon)
{
    return !polygon.IsShadowMask && (!polygon.Translucent || (polygon.Attr & 0x001F0000) == 0x001F0000);
}

VkPositionMap SetupView(const VkSceneInput& input, VkScene& scene)
{
    scene.Scale = input.Scale;
    scene.Width = input.TargetWidth * input.Scale;
    scene.Height = (192 + 2 * input.TargetMargin) * input.Scale;
    scene.WideFrameY = input.TargetMargin != 0 || input.RenderViewMargin != 0;
    scene.FrameMargin = input.RenderViewMargin;
    scene.FrameTop = input.RenderViewMargin + input.RenderViewShiftY;
    scene.TargetTop = input.TargetTop();

    VkPositionMap map;
    map.Scale = input.Scale;
    map.PosSub = (input.Seams & 1) != 0;
    map.WideX = input.TargetWidth != 256 || input.RenderViewWidth != 256;
    map.WideY = scene.WideFrameY;
    map.XAdjust = (input.TargetLeft() - ((input.RenderViewWidth - 256) / 2 + input.RenderViewShiftX)) * 16;
    map.YAdjust = (scene.TargetTop - scene.FrameTop) * 16;

    // the most fraction bits, up to 4, that keep the largest position within the vertex's 16 bits
    map.PosFrac = 0;
    if (input.Seams & 3)
    {
        const s64 maxHires = (map.WideX || map.WideY) ? 0x3FFF + std::max({map.XAdjust, map.YAdjust, 0}) : 0x1FFF;
        while (map.PosFrac < 4 && ((maxHires * input.Scale) << (map.PosFrac + 1)) >> 4 <= 0xFFFF)
            map.PosFrac++;
    }
    scene.PosFrac = map.PosFrac;
    scene.PosGrow = (input.Seams & 2) != 0;
    return map;
}

void FillConfig(const VkSceneInput& input, VkScene& scene)
{
    VkSceneConfig& config = scene.Config;
    config = {};
    config.ScreenSize[0] = (float)scene.Width;
    config.ScreenSize[1] = (float)scene.Height;
    config.DispCnt = input.DispCnt;
    for (int i = 0; i < 32; i++)
        SetColor(config.ToonColors[i], input.ToonTable[i]);
    for (int i = 0; i < 8; i++)
        SetColor(config.EdgeColors[i], input.EdgeTable[i]);
    SetColor(config.FogColor, input.FogColor);
    config.FogColor[3] = ColorChannel5(input.FogColor, 16);
    for (int i = 0; i < 34; i++)
        config.FogDensity[i][0] = (float)input.FogDensityTable[i] / 127.0;
    config.FogOffset = input.FogOffset;
    config.FogShift = input.FogShift;
    config.PosScale = 1.0f / (1 << scene.PosFrac);
}

// The clear plane, and the push constants, which are mostly about it.
void FillClear(const VkSceneInput& input, VkScene& scene)
{
    const u32 polyID = (input.ClearAttr1 >> 24) & 0x3F;
    scene.ClearColor[0] = ColorChannel5(input.ClearAttr1, 10);
    scene.ClearColor[1] = ColorChannel5(input.ClearAttr1, 5);
    scene.ClearColor[2] = ColorChannel5(input.ClearAttr1, 0);
    scene.ClearColor[3] = ColorChannel5(input.ClearAttr1, 16);
    scene.ClearAttr[0] = (float)polyID / 63.0f;
    scene.ClearAttr[1] = 0.0f;
    scene.ClearAttr[2] = (float)((input.ClearAttr1 >> 15) & 0x1);
    scene.ClearAttr[3] = 0.0f;
    scene.ClearDepth = (float)((input.ClearAttr2 & 0x7FFF) * 0x200 + 0x1FF) / 16777216.0f;
    scene.ClearBitmap = (input.DispCnt & (1<<14)) != 0;
    scene.Clear0 = (input.ClearAttr1 & 0x001F0000) == 0;
    scene.SkipRedrawn = (input.TransSkip & 1) != 0;

    scene.Push = {};
    scene.Push.Scale = input.Scale;
    // native x and y 0 are at the native 256 x 192 of a wide target
    scene.Push.OffsetX = ((int)((input.ClearAttr2 >> 16) & 0xFF) - input.TargetLeft()) & 0xFF;
    scene.Push.OffsetY = ((int)((input.ClearAttr2 >> 24) & 0xFF) - input.TargetTop()) & 0xFF;
    scene.Push.PolyID = (s32)polyID;
    scene.Push.DepthUnbias = (scene.WBuffer ? 255.0f : 512.0f) / 16777216.0f;
    scene.Push.ClearDepth = scene.ClearDepth;
    scene.Push.WBuffer = scene.WBuffer;
}

// What has to match for polygons to draw together: the depth compare, and by kind the depth write, fog, polygon ID and opaque part.
u32 RenderKey(const Polygon& polygon)
{
    u32 key = (polygon.Attr >> 14) & 0x1; // bit14 - depth func
    if (polygon.IsShadowMask)
        return key | 0x30000;

    key |= (polygon.Attr & 0x3F000000) >> 16; // polygon ID
    if (polygon.Translucent)
    {
        key |= polygon.IsShadow ? 0x20000 : 0x10000;
        key |= (polygon.Attr >> 10) & 0x2; // bit11 - depth write
        key |= (polygon.Attr >> 13) & 0x4; // bit15 - fog
        if ((polygon.Attr & 0x001F0000) == 0x001F0000) // need opaque
            key |= 0x4000;
    }
    else if ((polygon.Attr & 0x001F0000) == 0)
        key |= 0x2;
    return key;
}

// Whether all its pixels have alpha 31, as GLRenderer's NoDiscardClass.
bool CantDiscard(const VkSceneInput& input, const Polygon& polygon)
{
    if (polygon.Translucent || polygon.IsShadowMask || polygon.IsShadow || ((polygon.Attr >> 16) & 0x1F) != 31)
        return false;
    const u32 format = TextureFormat(polygon.TexParam);
    // untextured, or a decal, which keeps the polygon's alpha
    if (!(input.DispCnt & (1<<0)) || format == 0 || ((polygon.Attr >> 4) & 0x3) == 1)
        return true;
    // the formats with an alpha for each texel
    if (format == 1 || format == 6)
        return false;
    if (format <= 4 && !(polygon.TexParam & (1<<29)))
        return true;
    return (input.NoDiscard & 2) && input.Scan && input.Scan->IsOpaque(polygon.TexParam);
}

// VkScenePolygon::AlphaClass, as GLRenderer::ClassifyTransAlpha.
u8 AlphaClass(const VkSceneInput& input, const Polygon& polygon)
{
    constexpr u8 both = VkAlphaClass_Full | VkAlphaClass_Partial;
    if (!(input.TransSkip & 2) || !polygon.Translucent || !DrawsOpaque(polygon))
        return both;
    // untextured, or a decal or shadow, which keep the polygon's alpha
    if (!(input.DispCnt & (1<<0)) || TextureFormat(polygon.TexParam) == 0 || (polygon.Attr & (1<<4)))
        return VkAlphaClass_Full;
    return input.Scan ? input.Scan->AlphaClass(polygon.TexParam) : both;
}

// Points a polygon at its upscaled texture; false when it has to be drawn at its own size.
bool UseUpscaledTexture(const VkSceneInput& input, VkScenePolygon& out)
{
    const Polygon& polygon = *out.PolyData;
    if (!input.Upscaled || polygon.IsShadowMask)
        return false;
    const u32 format = TextureFormat(polygon.TexParam);
    if ((input.DispCnt & (1<<0)) && format != 0)
    {
        const int tile = input.Upscaled->Use(polygon.TexParam, polygon.TexPalette);
        if (tile < 0)
            return false;
        out.TexWord = (u32)tile;
        // between a solid and a clear texel the filter makes partial ones
        if ((format == 1 || format == 6) && (out.AlphaClass & VkAlphaClass_Full))
            out.AlphaClass |= VkAlphaClass_Partial;
    }
    out.RenderKey |= kVkRenderKeyTexUpscaled;
    return true;
}

// Points a polygon at its texture in the heap, where it decodes it if it isn't there yet.
void UseTexelHeap(const VkSceneInput& input, bool wbuffer, VkScenePolygon& out)
{
    const Polygon& polygon = *out.PolyData;
    if (!input.Heap || polygon.IsShadowMask)
        return;
    const bool textured = (input.DispCnt & (1<<0)) && TextureFormat(polygon.TexParam) != 0;
    const u32 word = textured ? input.Heap->Use(polygon.TexParam, polygon.TexPalette) : 0;
    if (word)
        out.TexWord = word;
    // W-buffered draws have no pipelines for it, and the bit would only split them
    if (!wbuffer && (!textured || (word & kVkTexWordColor)))
        out.RenderKey |= kVkRenderKeyTexPlane;
}

// The polygons to draw; false when none of them has an opaque draw.
bool CollectPolygons(const VkSceneInput& input, u32 numPolygons, VkScene& scene)
{
    bool anyOpaqueDraw = false;
    scene.NumPolygons = 0;
    scene.FirstTranslucent = -1;
    for (u32 i = 0; i < numPolygons; i++)
    {
        const Polygon* polygon = input.Polygons[i];
        if (polygon->Degenerate) continue;
        VkTextureSets::Marks marks {};
        if (input.Sets) [[unlikely]]
            marks = input.Sets->Use(*polygon, (input.DispCnt & (1<<0)) != 0);
        if (marks.Hidden) continue;

        if (scene.FirstTranslucent < 0 && polygon->Translucent)
            scene.FirstTranslucent = (int)scene.NumPolygons;
        anyOpaqueDraw |= DrawsOpaque(*polygon);

        VkScenePolygon& out = scene.Polygons[scene.NumPolygons++];
        out = {};
        out.PolyData = polygon;
        out.RenderKey = RenderKey(*polygon);
        // W-buffered shaders write the depth, so the test can't come first anyway
        if (input.NoDiscard && !scene.WBuffer && CantDiscard(input, *polygon))
            out.RenderKey |= kVkRenderKeyNoDiscard;
        out.TexWord = polygon->TexParam & 0xFFFF;
        out.Lines = polygon->Type == 1;
        out.Light = marks.Light;
        out.Ui = marks.Ui;
        out.AlphaClass = AlphaClass(input, *polygon);
        if (!UseUpscaledTexture(input, out))
            UseTexelHeap(input, scene.WBuffer, out);
    }
    return anyOpaqueDraw;
}

// from is the polygon's vertex j, or one like it at another position.
void AddVertex(VkScene& scene, const VkPositionMap& map, const VkScenePolygon& out, u32 j, const Vertex& from, u32 attr)
{
    const Polygon& polygon = *out.PolyData;
    VkSceneVertex& to = scene.Vertices[scene.NumVertices++];

    u32 z, zattr;
    VkPackDepth(polygon.FinalZ[j], polygon.PreciseDepth, z, zattr);

    to.Position[0] = (u16)std::min(map.Map(from.FinalPosition[0], from.HiresPosition[0], map.WideX, map.XAdjust), 0xFFFFu);
    to.Position[1] = (u16)std::min(map.Map(from.FinalPosition[1], from.HiresPosition[1], map.WideY, map.YAdjust), 0xFFFFu);
    to.Position[2] = (u16)z;
    to.Position[3] = (u16)polygon.FinalW[j];
    for (int c = 0; c < 3; c++)
        to.Color[c] = (u8)(from.FinalColor[c] >> 1);
    to.Color[3] = (polygon.Attr >> 16) & 0x1F;
    to.TexCoord[0] = from.TexCoords[0];
    to.TexCoord[1] = from.TexCoords[1];
    to.Attr = attr | zattr;
    to.TexWord = out.TexWord;
    to.TexAttr = (polygon.TexParam >> 16) | (polygon.TexPalette << 16);
}

// The rest of a line that is all on one DS pixel, which the DS fills: triangles, as a GPU's line there draws nothing or a neighbor.
void AddLinePixel(VkScene& scene, const VkPositionMap& map, VkScenePolygon& out, u32 attr)
{
    out.Lines = false;
    const u32 first = scene.NumVertices - 1;
    for (int j = 1; j < 4; j++)
    {
        Vertex corner = *out.PolyData->Vertices[0];
        const int right = j < 3, down = j > 1;
        corner.FinalPosition[0] += right;
        corner.FinalPosition[1] += down;
        corner.HiresPosition[0] += right * 16;
        corner.HiresPosition[1] += down * 16;
        AddVertex(scene, map, out, 0, corner, attr);
    }
    for (u32 j : {1, 2, 0, 2, 3})
        scene.Indices[scene.NumIndices++] = (u16)(first + j);
    out.NumIndices = 6;
}

// A line's first two vertices that aren't on the same DS pixel, or that pixel's square when there is only one.
void AddLine(VkScene& scene, const VkPositionMap& map, VkScenePolygon& out, u32 numVertices, u32 attr)
{
    const Polygon& polygon = *out.PolyData;
    const s32* last = nullptr;
    for (u32 j = 0; j < numVertices && out.NumIndices < 2; j++)
    {
        const s32* position = polygon.Vertices[j]->FinalPosition;
        if (last && last[0] == position[0] && last[1] == position[1]) continue;
        last = position;

        scene.Indices[scene.NumIndices++] = (u16)scene.NumVertices;
        out.NumIndices++;
        AddVertex(scene, map, out, j, *polygon.Vertices[j], attr);
    }
    if (out.NumIndices == 1)
        AddLinePixel(scene, map, out, attr);
}

// A fan around the first vertex.
void AddTriangles(VkScene& scene, const VkPositionMap& map, VkScenePolygon& out, u32 numVertices, u32 attr)
{
    const u32 first = scene.NumVertices;
    for (u32 j = 0; j < numVertices; j++)
    {
        if (j >= 2)
        {
            scene.Indices[scene.NumIndices++] = (u16)first;
            scene.Indices[scene.NumIndices++] = (u16)(scene.NumVertices - 1);
            scene.Indices[scene.NumIndices++] = (u16)scene.NumVertices;
            out.NumIndices += 3;
        }
        AddVertex(scene, map, out, j, *out.PolyData->Vertices[j], attr);
    }
}

void BuildPolygons(const VkSceneInput& input, VkScene& scene, const VkPositionMap& map)
{
    for (u32 i = 0; i < scene.NumPolygons; i++)
    {
        VkScenePolygon& out = scene.Polygons[i];
        const Polygon& polygon = *out.PolyData;
        const u32 numVertices = std::min<u32>(polygon.NumVertices, std::size(polygon.Vertices));
        out.FirstIndex = scene.NumIndices;
        out.FirstSkirtIndex = scene.NumSkirtIndices;
        // only skirts can fill the vertices early (the indices have room for every polygon); the polygon then draws nothing
        if (scene.NumVertices + (out.Lines ? 4u : numVertices) > kVkMaxVertices)
            continue;

        u32 attr = polygon.Attr & 0x1F00C8F0;
        if (polygon.FacingView) attr |= 1<<8;
        if (polygon.WBuffer)    attr |= 1<<9;
        if (input.TagCamera != GPU3D::NoSceneCamera && polygon.Camera != input.TagCamera) attr |= kVkVtxAttrOtherCamera;
        if (out.Light)          attr |= kVkVtxAttrLight;
        if (out.Ui)             attr |= kVkVtxAttrUi;

        const u32 firstVertex = scene.NumVertices;
        if (out.Lines)
            AddLine(scene, map, out, numVertices, attr);
        else
            AddTriangles(scene, map, out, numVertices, attr);

        if (scene.EdgeMark)
            BuildVkEdges(scene, out, firstVertex);
        if (scene.PosGrow)
            BuildVkSkirt(scene, out, firstVertex);
    }

    // the skirts' indices go after the polygons'
    for (u32 i = 0; i < scene.NumPolygons; i++)
        scene.Polygons[i].FirstSkirtIndex += scene.NumIndices;
    std::copy_n(scene.SkirtIndices, scene.NumSkirtIndices, &scene.Indices[scene.NumIndices]);
    scene.NumIndices += scene.NumSkirtIndices;
}

}

static_assert(sizeof(Polygon::Vertices) / sizeof(Vertex*) == 10 && kVkMaxVertices >= PolygonRAMSize * 10);
static_assert(kVkMaxIndices >= PolygonRAMSize * 8 * 3 + kVkMaxSkirtIndices);

void BuildVkScene(const VkSceneInput& input, VkScene& scene)
{
    const u32 numPolygons = std::min(input.NumPolygons, PolygonRAMSize);
    scene.HasPolygons = numPolygons != 0;
    scene.WBuffer = scene.HasPolygons && input.Polygons[0]->WBuffer;
    scene.NumVertices = scene.NumEdges = scene.NumIndices = scene.NumSkirtIndices = 0;

    const VkPositionMap map = SetupView(input, scene);
    FillConfig(input, scene);
    FillClear(input, scene);

    const bool edges = (input.DispCnt & (1<<5)) != 0;
    const bool anyOpaqueDraw = CollectPolygons(input, numPolygons, scene);
    scene.EdgeMark = edges && input.EdgeMark && anyOpaqueDraw;
    // EdgeSkip: marking can't change a pixel when nothing set the edge flag
    scene.EdgePass = scene.HasPolygons && edges && (scene.EdgeMark || !input.EdgeSkip);
    scene.FogPass = scene.HasPolygons && (input.DispCnt & (1<<7)) != 0;

    scene.DepthTags = input.DepthWanted;

    BuildPolygons(input, scene, map);
    BuildVkSunShadows(input, map, scene);
}

}
