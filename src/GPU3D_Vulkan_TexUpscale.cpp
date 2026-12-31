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
// Decodes, upscales and places the frame's textures

#include "GPU3D_Vulkan_TexUpscale.h"

#include <algorithm>

#include "GPU3D_Texcache.h"

namespace melonDS
{

namespace
{

// The bits that change the picture: all but the texture coordinates' mode, and what a format doesn't read.
u64 KeyOf(u32 texParam, u32 texPalette)
{
    const u32 format = TextureFormat(texParam);
    const u32 texture = texParam & (format == 5 || format == 7 ? 0x1FFFFFFF : 0x3FFFFFFF);
    return texture | (format == 7 ? 0 : (u64)texPalette << 32);
}

u32 NumTexels(u32 texParam) { return TextureWidth(texParam) * TextureHeight(texParam); }

// Of a texture's block of tiles, one for each 8 x 8 original texels.
u32 OrderOf(u32 texParam) { return ((texParam >> 20) & 0x7) + ((texParam >> 23) & 0x7); }

}

VkUpscaledTextures::VkUpscaledTextures(int filter) : Filter(filter)
{
    PrepareTexUpscale();
    FreeBlocks[kMaxOrder].insert(0);
}

void VkUpscaledTextures::BeginFrame(const u8* texture, const u8* palette, const VkTextureDirty& dirty, u32 frame)
{
    Texture = texture;
    Palette = palette;
    Frame = frame;
    FrameTexels = 0;
    OverBudget = NoRoom = false;
    Loads.clear();

    // The others are bounded by the tiles. A refused one stays until it would be upscaled anyway, as coming back anew makes its picture a repeat.
    for (auto it = Entries.begin(); it != Entries.end();)
    {
        const Entry& entry = it->second;
        const bool waits = entry.Refused && !Settled(entry, frame);
        it = entry.FirstTile < 0 && entry.LastUsed != Draw && !waits ? Entries.erase(it) : std::next(it);
    }
    Draw++;

    if (!dirty.TextureChanged && !dirty.PaletteChanged)
        return;
    TexDirtyPrefix textureChunks;
    TexPalDirtyPrefix paletteChunks;
    textureChunks.Build(dirty.Texture);
    paletteChunks.Build(dirty.Palette);
    Hashes.Invalidate(dirty.TextureChanged ? &textureChunks : nullptr, dirty.PaletteChanged ? &paletteChunks : nullptr);
}

int VkUpscaledTextures::Use(u32 texParam, u32 texPalette)
{
    if (NumTexels(texParam) > kMaxTexels)
        return -1;
    const u64 key = KeyOf(texParam, texPalette);
    const auto [found, added] = Entries.try_emplace(key, Entry {0, -1, 0, false, 0});
    Entry& entry = found->second;
    if (entry.LastUsed == Draw)
        return entry.FirstTile;
    entry.LastUsed = Draw;

    const u32 hash = Hashes.Hash(Texture, Palette, texParam, texPalette);
    const bool changed = added || entry.Hash != hash;
    entry.Hash = hash;
    if (changed || Settled(entry, Frame) || (entry.FirstTile < 0 && !entry.Refused))
        Fill(key, entry, texParam, texPalette);
    return entry.FirstTile;
}

bool VkUpscaledTextures::Settled(const Entry& entry, u32 frame)
{
    return entry.Refused && frame - entry.RefusedFrame > TexUpscaleGuard::SoonFrames;
}

// Upscales the texture into its tiles, or leaves it without any.
void VkUpscaledTextures::Fill(u64 key, Entry& entry, u32 texParam, u32 texPalette)
{
    const u32 order = OrderOf(texParam), texels = NumTexels(texParam);
    entry.Refused = false;
    if (FrameTexels + texels > kFrameTexels)
        OverBudget = true;
    else if (entry.FirstTile >= 0 || MakeRoom(order, entry.FirstTile))
    {
        DecodeTexture(texParam, texPalette, Decoded.data(), {Texture, Palette});
        if (UpscaledPictures::Picture picture = Pictures.Get(key, Frame, texParam, Decoded.data(), Filter))
        {
            FrameTexels += texels;
            Loads.push_back({(u32)entry.FirstTile, TextureWidth(texParam) * TexUpscaleFactor, TextureHeight(texParam) * TexUpscaleFactor,
                std::move(picture)});
            return;
        }
        entry.Refused = true;
        entry.RefusedFrame = Frame;
    }
    if (entry.FirstTile >= 0)
        Free(entry.FirstTile, order);
    entry.FirstTile = -1;
}

// Takes the tiles of the textures that went unused the longest, but not of any in the frame before, so that those don't push each other out.
bool VkUpscaledTextures::MakeRoom(u32 order, int& firstTile)
{
    while (!Allocate(order, firstTile))
    {
        auto oldest = Entries.end();
        for (auto it = Entries.begin(); it != Entries.end(); it++)
        {
            if (it->second.FirstTile >= 0 && it->second.LastUsed < Draw - 1
                && (oldest == Entries.end() || it->second.LastUsed < oldest->second.LastUsed))
                oldest = it;
        }
        if (oldest == Entries.end())
        {
            NoRoom = true;
            return false;
        }
        Free(oldest->second.FirstTile, OrderOf((u32)oldest->first));
        Entries.erase(oldest);
    }
    return true;
}

bool VkUpscaledTextures::Allocate(u32 order, int& firstTile)
{
    u32 from = order;
    while (from <= kMaxOrder && FreeBlocks[from].empty())
        from++;
    if (from > kMaxOrder)
        return false;
    const u32 block = *FreeBlocks[from].begin();
    FreeBlocks[from].erase(FreeBlocks[from].begin());
    // the halves that are left over
    while (from > order)
    {
        from--;
        FreeBlocks[from].insert(block + (1u << from));
    }
    firstTile = (int)block;
    return true;
}

void VkUpscaledTextures::Free(u32 firstTile, u32 order)
{
    // whole again with its other half, if that is free too
    for (; order < kMaxOrder && FreeBlocks[order].erase(firstTile ^ (1u << order)); order++)
        firstTile &= ~(1u << order);
    FreeBlocks[order].insert(firstTile);
}

bool VkUpscaledTextures::WantsRedraw(u32 frame) const
{
    return OverBudget || std::any_of(Entries.begin(), Entries.end(), [&](const auto& entry)
    {
        const Entry& e = entry.second;
        // tiles that the last frame didn't use are free for the next one
        if (e.LastUsed != Draw)
            return NoRoom && e.FirstTile >= 0;
        return Settled(e, frame);
    });
}

}
