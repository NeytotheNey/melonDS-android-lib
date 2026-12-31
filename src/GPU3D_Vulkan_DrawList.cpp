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

// The opaque, skirt, clear alpha 0 and translucent passes as a list of draws

#include <algorithm>

#include "GPU3D_Vulkan_DrawList.h"

namespace melonDS
{

namespace
{

// bits of Polygon::Attr
constexpr u32 kAttrDepthWrite = 1 << 11;  // of translucent pixels
constexpr u32 kAttrDepthEqual = 1 << 14;
constexpr u32 kAttrNoFog = 1 << 15;       // for translucent pixels, as they clear the fog flag

// What all keys of a frame share.
struct FrameKeys
{
    bool WBuffer;
    bool EdgeMark;
    bool Fog;
    bool Blends;  // DISP3DCNT bit 3
};

u32 PolygonID(u32 attr) { return (attr >> 24) & 0x3F; }

// Its opaque texels are drawn as opaque pixels first.
bool NeedsOpaque(u32 attr) { return (attr & 0x001F0000) == 0x001F0000; }

VkPipelineKey SceneKey(const FrameKeys& frame, bool lines, VkRenderMode mode, VkCompare compare, VkStencil stencil)
{
    VkPipelineKey key {};
    key.Program = VkProgram_Scene;
    key.WBuffer = frame.WBuffer;
    key.Mode = mode;
    key.Lines = lines;
    key.DepthCompare = compare;
    key.Stencil = stencil;
    return key;
}

// Depth-equal is less or equal, on a polygon moved forward by the DS's margin.
VkCompare PolygonCompare(u32 attr) { return attr & kAttrDepthEqual ? VkCompare_LessEqual : VkCompare_Less; }

VkPipelineKey OpaqueKey(const FrameKeys& frame, bool lines, u32 attr, VkStencil stencil)
{
    VkPipelineKey key = SceneKey(frame, lines, VkRenderMode_Opaque, PolygonCompare(attr), stencil);
    key.EdgeMark = frame.EdgeMark;
    key.DepthWrite = 1;
    key.ColorWrite = 1;
    key.AttrMask = VkAttrMask_PolyID | VkAttrMask_Edge | (frame.Fog ? (u32)VkAttrMask_Fog : 0);
    return key;
}

// Translucent and shadow pixels keep the opaque polygon ID and edge flag under them.
VkPipelineKey TransKey(const FrameKeys& frame, bool lines, u32 attr, VkStencil stencil, bool blend)
{
    VkPipelineKey key = SceneKey(frame, lines, VkRenderMode_Translucent, PolygonCompare(attr), stencil);
    key.DepthWrite = (attr & kAttrDepthWrite) != 0;
    if (blend)
        key.Blend = frame.Blends ? VkBlend_Trans : VkBlend_TransOff;
    key.ColorWrite = 1;
    key.AttrMask = frame.Fog && !(attr & kAttrNoFog) ? (u32)VkAttrMask_Fog : 0;
    return key;
}

// A shadow's first draw, which only touches the stencil.
VkPipelineKey ShadowCutKey(const FrameKeys& frame, bool lines, u32 attr)
{
    return SceneKey(frame, lines, VkRenderMode_Translucent, PolygonCompare(attr), VkStencil_ShadowCut);
}

VkPipelineKey MaskKey(const FrameKeys& frame, bool lines, VkCompare compare, VkStencil stencil)
{
    return SceneKey(frame, lines, VkRenderMode_ShadowMask, compare, stencil);
}

// How unlikely a key is to be needed, less than kRarities; W-buffering, edge marking and fog go by the game, so they don't count.
constexpr u32 kRarities = 16;
u32 KeyRarity(const VkPipelineKey& key)
{
    u32 rarity = 0;
    if (key.Lines) rarity += 2;
    if (key.DepthCompare == VkCompare_LessEqual || key.Stencil == VkStencil_MaskEqual) rarity += 2;
    if (key.Blend == VkBlend_TransOff) rarity += 2;
    if (key.Mode == VkRenderMode_Translucent && key.DepthWrite) rarity += 1;
    switch (key.Stencil)
    {
    case VkStencil_Skirt:
    case VkStencil_ClearBitmap:
    case VkStencil_Clear0Shadow: return rarity + 3;
    // blending only after a shadow on the clear plane
    case VkStencil_Clear0Trans:  return rarity + (key.Blend != VkBlend_Off ? 5 : 0);
    default:                     return rarity;
    }
}

// Only the likeliest keys come with a pipeline for the color plane too: each takes a while to make, and W-buffered draws gain nothing.
bool HasTexPlane(const VkPipelineKey& key) { return !key.WBuffer && key.Mode != VkRenderMode_ShadowMask && KeyRarity(key) == 0; }

// The faster shaders that give the polygon the same pixels.
VkPipelineKey WithShortcuts(VkPipelineKey key, const VkScenePolygon& polygon)
{
    key.NoDiscard = key.Mode == VkRenderMode_Opaque && (polygon.RenderKey & kVkRenderKeyNoDiscard);
    key.TexPlane = HasTexPlane(key) && (polygon.RenderKey & kVkRenderKeyTexPlane);
    key.TexUpscaled = (polygon.RenderKey & kVkRenderKeyTexUpscaled) != 0;
    return key;
}

VkPipelineKey MaskClearKey()
{
    VkPipelineKey key {};
    key.Program = VkProgram_StencilClear;
    key.DepthCompare = VkCompare_Always;
    key.Stencil = VkStencil_MaskClear;
    return key;
}

VkPipelineKey ClearBitmapKey()
{
    VkPipelineKey key {};
    key.Program = VkProgram_ClearBitmap;
    key.DepthCompare = VkCompare_Always;
    key.DepthWrite = 1;
    key.ColorWrite = 1;
    key.AttrMask = VkAttrMask_PolyID | VkAttrMask_Edge | VkAttrMask_Fog | VkAttrMask_Tag;
    key.Stencil = VkStencil_ClearBitmap;
    return key;
}

// One frame's passes, in GLRenderer::RenderSceneChunk's order.
class DrawListBuilder
{
public:
    DrawListBuilder(const VkScene& scene, VkDrawList& list);

    void ClearBitmap() { AddQuad(ClearBitmapKey(), 0, Scene.Height); }
    void OpaquePass();
    void SkirtPass();
    void Clear0Pass();
    void TranslucentPass();

private:
    void Add(const VkDraw& draw);
    void AddQuad(VkPipelineKey key, int top, int bottom);
    void AddIndexed(VkPipelineKey key, u32 polyID, float bias, u32 firstIndex, u32 numIndices);
    void AddPolygons(VkPipelineKey key, float bias, u32 first, u32 end);

    [[nodiscard]] u32 BatchEnd(u32 first) const;
    [[nodiscard]] float PolygonBias(u32 attr) const { return attr & kAttrDepthEqual ? -EqualMargin : 0.0f; }
    [[nodiscard]] int TargetRow(int line) const;

    void AddShadowMask(u32 index);
    void AddShadow(u32 index);
    void ClearMaskLines(u32 index);

    const VkScene& Scene;
    VkDrawList& List;
    const FrameKeys Frame;
    const float EqualMargin;  // the DS's depth-equal test passes within this

    // whether a line's last polygon before polygon LinesUpTo was a mask
    bool LastWasMask[192] {};
    u32 LinesUpTo = 0;
    bool MasksCleared = false;
};

FrameKeys SceneFrameKeys(const VkScene& scene)
{
    const u32 dispCnt = scene.Config.DispCnt;
    return {scene.WBuffer, scene.EdgeMark, (dispCnt & (1 << 7)) != 0, (dispCnt & (1 << 3)) != 0};
}

DrawListBuilder::DrawListBuilder(const VkScene& scene, VkDrawList& list)
    : Scene(scene), List(list), Frame(SceneFrameKeys(scene)), EqualMargin(scene.WBuffer ? 255.0f : 512.0f)
{
}

void DrawListBuilder::Add(const VkDraw& draw)
{
    if (List.NumDraws < VkDrawList::MaxDraws)
        List.Draws[List.NumDraws++] = draw;
}

void DrawListBuilder::AddQuad(VkPipelineKey key, int top, int bottom)
{
    if (bottom <= top) return;
    const VkStencil stencil = (VkStencil)key.Stencil;
    Add({key, 0, 0, 0.0f, top, bottom, VkStencilRef(stencil, 0), kVkStencilStates[stencil].ReadMask, VkStencilWriteMask(stencil, 0)});
}

void DrawListBuilder::AddIndexed(VkPipelineKey key, u32 polyID, float bias, u32 firstIndex, u32 numIndices)
{
    if (!numIndices) return;
    if (Scene.DepthTags)
        key = VkTagKey(key);
    const VkStencil stencil = (VkStencil)key.Stencil;
    Add({key, firstIndex, numIndices, bias, 0, Scene.Height,
        VkStencilRef(stencil, polyID), kVkStencilStates[stencil].ReadMask, VkStencilWriteMask(stencil, polyID)});
}

void DrawListBuilder::AddPolygons(VkPipelineKey key, float bias, u32 first, u32 end)
{
    u32 numIndices = 0;
    for (u32 i = first; i < end; i++)
        numIndices += Scene.Polygons[i].NumIndices;
    const VkScenePolygon& polygon = Scene.Polygons[first];
    AddIndexed(WithShortcuts(key, polygon), PolygonID(polygon.PolyData->Attr), bias, polygon.FirstIndex, numIndices);
}

// The end of the polygons that draw together with first: all state below comes from RenderKey, Lines and the frame.
u32 DrawListBuilder::BatchEnd(u32 first) const
{
    const VkScenePolygon& polygon = Scene.Polygons[first];
    u32 end = first + 1;
    while (end < Scene.NumPolygons && Scene.Polygons[end].RenderKey == polygon.RenderKey && Scene.Polygons[end].Lines == polygon.Lines)
        end++;
    return end;
}

void DrawListBuilder::OpaquePass()
{
    for (u32 i = 0; i < Scene.NumPolygons; )
    {
        const VkScenePolygon& polygon = Scene.Polygons[i];
        if (polygon.PolyData->IsShadowMask || polygon.PolyData->Translucent) { i++; continue; }

        const u32 attr = polygon.PolyData->Attr;
        const u32 end = BatchEnd(i);
        AddPolygons(OpaqueKey(Frame, polygon.Lines, attr, VkStencil_Opaque), PolygonBias(attr), i, end);
        i = end;
    }
}

// The skirts close the seams between opaque polygons, only over the clear plane.
void DrawListBuilder::SkirtPass()
{
    for (u32 i = 0; i < Scene.NumPolygons; )
    {
        const VkScenePolygon& polygon = Scene.Polygons[i];
        if (polygon.PolyData->IsShadowMask || polygon.PolyData->Translucent) { i++; continue; }

        const u32 attr = polygon.PolyData->Attr;
        const u32 end = BatchEnd(i);
        u32 numIndices = 0;
        for (u32 j = i; j < end; j++)
            numIndices += Scene.Polygons[j].NumSkirtIndices;
        AddIndexed(WithShortcuts(OpaqueKey(Frame, false, attr, VkStencil_Skirt), polygon), PolygonID(attr), PolygonBias(attr), polygon.FirstSkirtIndex, numIndices);
        i = end;
    }
}

// Translucent pixels over a clear plane with alpha 0, which don't blend with it.
void DrawListBuilder::Clear0Pass()
{
    // OpenGL's translucent draws here keep the blending that a shadow before them turned on
    bool blend = false;

    for (u32 i = 0; i < Scene.NumPolygons; )
    {
        const VkScenePolygon& polygon = Scene.Polygons[i];
        const u32 attr = polygon.PolyData->Attr;

        if (polygon.PolyData->IsShadowMask)
        {
            const u32 end = BatchEnd(i);
            blend = false;
            AddPolygons(MaskKey(Frame, polygon.Lines, VkCompare_Less, VkStencil_Clear0Mask), 0.0f, i, end);
            i = end;
            continue;
        }
        if (!polygon.PolyData->Translucent) { i++; continue; }

        const bool needsOpaque = NeedsOpaque(attr);
        const u32 end = needsOpaque ? i + 1 : BatchEnd(i);
        if (needsOpaque)
        {
            blend = false;
            if (polygon.AlphaClass & VkAlphaClass_Full)
                AddPolygons(OpaqueKey(Frame, polygon.Lines, attr, VkStencil_Opaque), PolygonBias(attr), i, end);
        }

        if (!polygon.PolyData->IsShadow)
        {
            if (!needsOpaque || (polygon.AlphaClass & VkAlphaClass_Partial))
                AddPolygons(TransKey(Frame, polygon.Lines, attr, VkStencil_Clear0Trans, blend), PolygonBias(attr), i, end);
        }
        else if ((s32)PolygonID(attr) == Scene.Push.PolyID)
        {
            // a shadow only falls on the clear plane if they have the same polygon ID
            blend = true;
            AddPolygons(TransKey(Frame, polygon.Lines, attr, VkStencil_Clear0Shadow, blend), PolygonBias(attr), i, end);
        }
        i = end;
    }
}

// Shadow masks, shadows and translucent polygons, in the DS's order.
void DrawListBuilder::TranslucentPass()
{
    for (u32 i = 0; i < Scene.NumPolygons; )
    {
        const VkScenePolygon& polygon = Scene.Polygons[i];
        const u32 attr = polygon.PolyData->Attr;

        if (polygon.PolyData->IsShadowMask)
        {
            AddShadowMask(i++);
            continue;
        }
        if (!polygon.PolyData->Translucent) { i++; continue; }

        const bool needsOpaque = NeedsOpaque(attr);
        // Clear0Pass drew the opaque part, so a test for less fails everywhere
        const bool redrawn = Scene.Clear0 && Scene.SkipRedrawn && !(attr & kAttrDepthEqual);
        if (needsOpaque && !redrawn && (polygon.AlphaClass & VkAlphaClass_Full))
            AddPolygons(OpaqueKey(Frame, polygon.Lines, attr, VkStencil_Opaque), PolygonBias(attr), i, i + 1);

        if (polygon.PolyData->IsShadow)
        {
            AddShadow(i++);
            continue;
        }
        const u32 end = needsOpaque ? i + 1 : BatchEnd(i);
        if (!needsOpaque || (polygon.AlphaClass & VkAlphaClass_Partial))
            AddPolygons(TransKey(Frame, polygon.Lines, attr, VkStencil_Trans, true), PolygonBias(attr), i, end);
        i = end;
    }
}

// Sets the shadow bit where the mask is behind what is drawn; one at a time, so each mask's clear comes right before it.
void DrawListBuilder::AddShadowMask(u32 index)
{
    const VkScenePolygon& polygon = Scene.Polygons[index];
    if (MasksCleared)
        ClearMaskLines(index);
    else
        // the first one's clears the whole target, as the clear plane and Clear0Pass leave bits everywhere
        AddQuad(MaskClearKey(), 0, Scene.Height);
    MasksCleared = true;

    if (polygon.PolyData->Attr & kAttrDepthEqual)
    {
        // the DS's test passes within the margin, so mark what is further in front, then what is further behind
        AddPolygons(MaskKey(Frame, polygon.Lines, VkCompare_Less, VkStencil_MaskEqual), EqualMargin, index, index + 1);
        AddPolygons(MaskKey(Frame, polygon.Lines, VkCompare_Greater, VkStencil_MaskEqual), -EqualMargin, index, index + 1);
    }
    else
        AddPolygons(MaskKey(Frame, polygon.Lines, VkCompare_Less, VkStencil_Mask), 0.0f, index, index + 1);
}

// One at a time: the first draw takes the shadow bit off the shadow's own polygon ID, the second darkens where it is left.
void DrawListBuilder::AddShadow(u32 index)
{
    const VkScenePolygon& polygon = Scene.Polygons[index];
    const u32 attr = polygon.PolyData->Attr;
    AddPolygons(ShadowCutKey(Frame, polygon.Lines, attr), PolygonBias(attr), index, index + 1);
    AddPolygons(TransKey(Frame, polygon.Lines, attr, VkStencil_ShadowDraw, true), PolygonBias(attr), index, index + 1);
}

// The lines the software renderer draws a polygon on.
void PolygonLines(const Polygon& polygon, int& top, int& bottom)
{
    top = std::max(polygon.YTop, 0);
    bottom = std::min(polygon.YBottom == polygon.YTop ? polygon.YTop + 1 : polygon.YBottom, 192);
}

// Clears the shadow bits on the mask's lines like software, but for those where the last polygon was a mask too.
void DrawListBuilder::ClearMaskLines(u32 index)
{
    int top, bottom;
    for (; LinesUpTo < index; LinesUpTo++)
    {
        const Polygon& polygon = *Scene.Polygons[LinesUpTo].PolyData;
        PolygonLines(polygon, top, bottom);
        for (int y = top; y < bottom; y++)
            LastWasMask[y] = polygon.IsShadowMask;
    }

    PolygonLines(*Scene.Polygons[index].PolyData, top, bottom);
    for (int y = top; y < bottom; )
    {
        if (LastWasMask[y]) { y++; continue; }

        int end = y + 1;
        while (end < bottom && !LastWasMask[end]) end++;
        AddQuad(MaskClearKey(), TargetRow(y), TargetRow(end));
        y = end;
    }
}

// The target row a line starts at: with rows above and below the 192, the lines are stretched over the whole view (GLRenderer::TargetRow).
int DrawListBuilder::TargetRow(int line) const
{
    if (!Scene.WideFrameY)
        return line * Scene.Scale;
    const int row = line * (192 + 2 * Scene.FrameMargin) * Scene.Scale / 192 + (Scene.TargetTop - Scene.FrameTop) * Scene.Scale;
    return std::clamp(row, 0, Scene.Height);
}

// Collects the keys of one rarity.
struct KeyList
{
    VkPipelineKey* Keys;
    u32 Max;
    u32 Rarity = 0;
    u32 Count = 0;

    // With what WithShortcuts makes of it.
    void Add(VkPipelineKey key)
    {
        if (KeyRarity(key) != Rarity) return;
        const bool scene = key.Program == VkProgram_Scene;
        const u32 noDiscards = scene && key.Mode == VkRenderMode_Opaque && !key.WBuffer ? 2 : 1, texPlanes = scene && HasTexPlane(key) ? 2 : 1;
        for (u32 i = 0; i < noDiscards * texPlanes; i++)
        {
            key.NoDiscard = i / texPlanes;
            key.TexPlane = i % texPlanes;
            if (Count < Max) Keys[Count] = key;
            Count++;
        }
    }
};

// Every key the passes above can make without upscaled textures, once: each key only for the choices it has.
void AddAllKeys(KeyList& list)
{
    list.Add(MaskClearKey());
    list.Add(ClearBitmapKey());

    for (u32 choice = 0; choice < 128; choice++)
    {
        const FrameKeys frame = {(choice & 1) != 0, (choice & 2) != 0, (choice & 4) != 0, (choice & 8) != 0};
        const bool lines = (choice & 16) != 0;
        const bool equal = (choice & 32) != 0;
        const bool write = (choice & 64) != 0;
        const u32 attr = (equal ? kAttrDepthEqual : 0) | (write ? kAttrDepthWrite : 0);

        if (!frame.Blends && !write)
        {
            list.Add(OpaqueKey(frame, lines, attr, VkStencil_Opaque));
            // BuildVkSkirt leaves out lines and depth-equal polygons
            if (!lines && !equal)
                list.Add(OpaqueKey(frame, lines, attr, VkStencil_Skirt));
        }
        if (frame.EdgeMark) continue;

        // a polygon's kAttrNoFog makes the keys of a frame without fog
        for (VkStencil stencil : {VkStencil_Trans, VkStencil_ShadowDraw, VkStencil_Clear0Trans, VkStencil_Clear0Shadow})
            list.Add(TransKey(frame, lines, attr, stencil, true));
        if (frame.Blends) continue;
        list.Add(TransKey(frame, lines, attr, VkStencil_Clear0Trans, false));

        if (frame.Fog || write) continue;
        list.Add(ShadowCutKey(frame, lines, attr));
        list.Add(MaskKey(frame, lines, equal ? VkCompare_Greater : VkCompare_Less, VkStencil_MaskEqual));
        if (!equal)
        {
            list.Add(MaskKey(frame, lines, VkCompare_Less, VkStencil_Mask));
            list.Add(MaskKey(frame, lines, VkCompare_Less, VkStencil_Clear0Mask));
        }
    }
}

}

void BuildVkDrawList(const VkScene& scene, VkDrawList& list)
{
    list.NumDraws = 0;
    DrawListBuilder builder(scene, list);

    if (scene.ClearBitmap)
        builder.ClearBitmap();
    builder.OpaquePass();
    if (scene.PosGrow)
        builder.SkirtPass();
    // as in OpenGL, a shadow mask is only drawn in a frame with a translucent polygon
    if (scene.FirstTranslucent < 0) return;
    if (scene.Clear0)
        builder.Clear0Pass();
    builder.TranslucentPass();
}

u32 ListVkPipelineKeys(VkPipelineKey* keys, u32 max)
{
    KeyList list {keys, max};
    for (; list.Rarity < kRarities; list.Rarity++)
        AddAllKeys(list);
    return list.Count;
}

}
