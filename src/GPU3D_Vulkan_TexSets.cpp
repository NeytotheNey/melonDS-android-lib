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

// The Vulkan renderer's texture sets from the frontend (hidden, light, UI and focus) and the texture listing

#include "GPU3D_Vulkan_TexSets.h"

#include <algorithm>

namespace melonDS
{

namespace
{

bool Has(const std::vector<u32>& set, u32 hash)
{
    return std::find(set.begin(), set.end(), hash) != set.end();
}

// Grows box, which is left, top, right and bottom, to the polygon's vertices.
void GrowBox(s32 (&box)[4], const Polygon& polygon)
{
    for (u32 v = 0; v < polygon.NumVertices; v++)
    {
        const s32* position = polygon.Vertices[v]->FinalPosition;
        box[0] = std::min(box[0], position[0]);
        box[1] = std::min(box[1], position[1]);
        box[2] = std::max(box[2], position[0]);
        box[3] = std::max(box[3], position[1]);
    }
}

}

void VkTextureSets::Set(std::vector<u32>& set, const u32* hashes, u32 count)
{
    if (std::equal(hashes, hashes + count, set.begin(), set.end()))
        return;
    set.assign(hashes, hashes + count);
    Changed = true;
}

void VkTextureSets::SetHidden(const u32* hashes, u32 count)
{
    Set(Hidden, hashes, std::min(count, MaxHiddenTextures));
}

void VkTextureSets::SetLight(const u32* hashes, u32 count)
{
    Set(Light, hashes, std::min(count, MaxLightTextures));
}

void VkTextureSets::SetUi(const u32* hashes, u32 count)
{
    Set(Ui, hashes, std::min(count, MaxUiTextures));
}

void VkTextureSets::SetFocus(const u32* hashes, u32 count)
{
    Set(Focus, hashes, std::min(count, MaxFocusTextures));
}

void VkTextureSets::SetListing(bool on)
{
    if (on && !List)
    {
        List = std::make_unique<TextureList>();
        List->Entries.reserve(TextureList::MaxEntries);
    }
    else if (!on)
        List.reset();
}

void VkTextureSets::BeginFrame(const u8* texture, const u8* palette, const VkTextureDirty& dirty)
{
    Texture = texture;
    Palette = palette;
    if (Hidden.empty() && Light.empty() && Ui.empty() && Focus.empty() && !List)
    {
        Hashes.reset();
        return;
    }
    if (!Hashes)
    {
        Hashes = std::make_unique<GLTexHashes>();
        return;
    }
    if (!dirty.TextureChanged && !dirty.PaletteChanged)
        return;

    TexDirtyPrefix changedTexture;
    TexPalDirtyPrefix changedPalette;
    if (dirty.TextureChanged)
        changedTexture.Build(dirty.Texture);
    if (dirty.PaletteChanged)
        changedPalette.Build(dirty.Palette);
    Hashes->Invalidate(dirty.TextureChanged ? &changedTexture : nullptr, dirty.PaletteChanged ? &changedPalette : nullptr);
}

void VkTextureSets::BeginScene()
{
    Changed = false;
    SceneFocus = {};
    SceneFocusArea = -1;
    if (List)
    {
        List->Entries.clear();
        List->Frames++;
    }
}

VkTextureSets::Marks VkTextureSets::Use(const Polygon& polygon, bool texturing)
{
    Marks marks {};
    const u32 hash = texturing ? Hashes->Hash(Texture, Palette, polygon.TexParam, polygon.TexPalette) : 0;
    if (!hash)
        return marks;

    marks.Hidden = Has(Hidden, hash);
    marks.Ui = !marks.Hidden && Has(Ui, hash);
    marks.Light = !marks.Hidden && !marks.Ui && Has(Light, hash);
    const bool focus = !marks.Hidden && !marks.Ui && Has(Focus, hash);
    if (focus)
        NoteFocus(polygon);
    if (List)
        ListTexture(polygon, hash, marks, focus);
    return marks;
}

// A polygon wins only if its box is bigger, so slivers and reflections do not take the focus.
void VkTextureSets::NoteFocus(const Polygon& polygon)
{
    if (polygon.NumVertices == 0)
        return;
    s32 box[4] = {INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN};
    GrowBox(box, polygon);
    const s64 area = (s64)(box[2] - box[0]) * (box[3] - box[1]);
    if (area <= SceneFocusArea)
        return;
    SceneFocusArea = area;
    SceneFocus.Found = true;
    SceneFocus.Depth = (u32)polygon.FinalZ[0];
}

// Counts the polygon with the others of its texture in this scene.
void VkTextureSets::ListTexture(const Polygon& polygon, u32 hash, const Marks& marks, bool focus)
{
    std::vector<TextureListEntry>& entries = List->Entries;
    const u32 texparam = polygon.TexParam & 0x3FF0FFFF;
    // polygons in a row mostly share a texture, so the search starts from the newest
    const auto it = std::find_if(entries.rbegin(), entries.rend(),
        [&](const TextureListEntry& e) { return e.TexParam == texparam && e.TexPalette == polygon.TexPalette; });
    TextureListEntry* entry;
    if (it != entries.rend())
        entry = &*it;
    else if (entries.size() < TextureList::MaxEntries)
    {
        entries.push_back({hash, texparam, polygon.TexPalette, 0, 0, {INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN},
            (u8)((polygon.Attr >> 16) & 0x1F), (u8)((polygon.Attr >> 24) & 0x3F), marks.Hidden, marks.Light, marks.Ui, focus});
        entry = &entries.back();
    }
    else
        return;

    entry->Polygons++;
    if (polygon.Translucent)
        entry->Translucent++;
    GrowBox(entry->Box, polygon);
}

}
