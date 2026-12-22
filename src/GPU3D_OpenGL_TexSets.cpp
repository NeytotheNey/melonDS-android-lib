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

// GLRenderer's texture sets from the frontend (hidden, light, UI and focus) and the texture listing

#include "GPU3D_OpenGL.h"

#include <algorithm>

#include "GPU.h"

namespace melonDS
{

void GLRenderer::SetHiddenTextures(const u32* hashes, u32 count)
{
    count = std::min(count, MaxHiddenTextures);
    if (count == NumHiddenTextures && std::equal(hashes, hashes + count, HiddenTextures.begin()))
        return;
    std::copy_n(hashes, count, HiddenTextures.begin());
    NumHiddenTextures = count;
    HiddenTexturesChanged = true;
}

void GLRenderer::SetLightTextures(const u32* hashes, u32 count)
{
    count = std::min(count, MaxLightTextures);
    if (count == NumLightTextures && std::equal(hashes, hashes + count, LightTextures.begin()))
        return;
    std::copy_n(hashes, count, LightTextures.begin());
    NumLightTextures = count;
    LightTexturesChanged = true;
}

void GLRenderer::SetUiTextures(const u32* hashes, u32 count)
{
    count = std::min(count, MaxUiTextures);
    if (count == NumUiTextures && std::equal(hashes, hashes + count, UiTextures.begin()))
        return;
    std::copy_n(hashes, count, UiTextures.begin());
    NumUiTextures = count;
    UiTexturesChanged = true;
}

void GLRenderer::SetFocusTextures(const u32* hashes, u32 count)
{
    count = std::min(count, MaxFocusTextures);
    if (count == NumFocusTextures && std::equal(hashes, hashes + count, FocusTextures.begin()))
        return;
    std::copy_n(hashes, count, FocusTextures.begin());
    NumFocusTextures = count;
    FocusTexturesChanged = true;
}

void GLRenderer::SetTextureListing(bool on)
{
    if (on && !TexList)
    {
        TexList = std::make_unique<TextureList>();
        TexList->Entries.reserve(TextureList::MaxEntries);
    }
    else if (!on)
        TexList.reset();
}

bool GLRenderer::HidesTexture(u32 hash) const
{
    return std::find(HiddenTextures.begin(), HiddenTextures.begin() + NumHiddenTextures, hash) != HiddenTextures.begin() + NumHiddenTextures;
}

bool GLRenderer::LightsTexture(u32 hash) const
{
    return std::find(LightTextures.begin(), LightTextures.begin() + NumLightTextures, hash) != LightTextures.begin() + NumLightTextures;
}

bool GLRenderer::UiTexture(u32 hash) const
{
    return std::find(UiTextures.begin(), UiTextures.begin() + NumUiTextures, hash) != UiTextures.begin() + NumUiTextures;
}

bool GLRenderer::FocusTexture(u32 hash) const
{
    return std::find(FocusTextures.begin(), FocusTextures.begin() + NumFocusTextures, hash) != FocusTextures.begin() + NumFocusTextures;
}

// SceneFocus: a focus-textured polygon wins only if its box is bigger, so slivers and reflections do not take it.
void GLRenderer::NoteFocus(const Polygon* polygon)
{
    if (polygon->NumVertices == 0)
        return;
    s32 box[4] = {INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN};
    for (u32 v = 0; v < polygon->NumVertices; v++)
    {
        const s32* position = polygon->Vertices[v]->FinalPosition;
        box[0] = std::min(box[0], position[0]);
        box[1] = std::min(box[1], position[1]);
        box[2] = std::max(box[2], position[0]);
        box[3] = std::max(box[3], position[1]);
    }
    const s64 area = (s64)(box[2] - box[0]) * (box[3] - box[1]);
    if (area <= SceneFocusArea)
        return;
    SceneFocusArea = area;
    SceneFocus.Found = true;
    SceneFocus.Depth = (u32)polygon->FinalZ[0];
}

// TexList: [polygon], whose texture's hash is [hash], counted with the others of its texture this frame
void GLRenderer::ListTexture(const Polygon* polygon, u32 hash, bool hidden, bool light, bool ui, bool focus)
{
    std::vector<TextureListEntry>& entries = TexList->Entries;
    const u32 texparam = polygon->TexParam & 0x3FF0FFFF;
    // polygons in a row mostly share a texture, so the search starts from the newest
    auto it = std::find_if(entries.rbegin(), entries.rend(),
                           [&](const TextureListEntry& e) { return e.TexParam == texparam && e.TexPalette == polygon->TexPalette; });
    TextureListEntry* entry;
    if (it != entries.rend())
        entry = &*it;
    else if (entries.size() < TextureList::MaxEntries)
    {
        entries.push_back({hash, texparam, polygon->TexPalette, 0, 0, {INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN},
                           (u8)((polygon->Attr >> 16) & 0x1F), (u8)((polygon->Attr >> 24) & 0x3F), hidden, light, ui, focus});
        entry = &entries.back();
    }
    else
        return;

    entry->Polygons++;
    if (polygon->Translucent)
        entry->Translucent++;
    for (u32 v = 0; v < polygon->NumVertices; v++)
    {
        const s32* position = polygon->Vertices[v]->FinalPosition;
        entry->Box[0] = std::min(entry->Box[0], position[0]);
        entry->Box[1] = std::min(entry->Box[1], position[1]);
        entry->Box[2] = std::max(entry->Box[2], position[0]);
        entry->Box[3] = std::max(entry->Box[3], position[1]);
    }
}

}
