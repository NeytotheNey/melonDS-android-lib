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
// GPU::TexUpscale for the Vulkan renderer: which textures are upscaled and where in one image they are; no Vulkan calls

#ifndef GPU3D_VULKAN_TEXUPSCALE_H
#define GPU3D_VULKAN_TEXUPSCALE_H

#include <set>
#include <unordered_map>
#include <vector>

#include "GPU3D_OpenGLTexHeap.h"
#include "GPU3D_TexUpscale.h"
#include "GPU3D_Vulkan_Types.h"

namespace melonDS
{

// Upscaled textures in an image of 32 x 32 tiles, each in a row of tiles that follow one another, with the oldest making room for new ones.
class VkUpscaledTextures
{
public:
    // every Vulkan GPU has images this large
    static constexpr u32 kWidth = 4096, kRows = 4096;
    // the smallest texture's size when upscaled
    static constexpr u32 kTile = 8 * TexUpscaleFactor;
    // of the original, as Compute's largest: 8 MB upscaled
    static constexpr u32 kMaxTexels = 128*1024;
    // of the originals upscaled in one frame at most; the next frame goes on
    static constexpr u32 kFrameTexels = 256*1024;
    static constexpr u32 kFrameBytes = kFrameTexels * TexUpscaleFactor * TexUpscaleFactor * sizeof(u32);

    // A picture for the tiles from FirstTile on, Width x Height upscaled texels as R, G, B of 0 to 63 and A of 0 to 31.
    struct Load
    {
        u32 FirstTile;
        u32 Width, Height;
        UpscaledPictures::Picture Texels;
    };

    // filter is a TexUpscale_ value but Off.
    explicit VkUpscaledTextures(int filter);

    // As VkTexelHeap's; frame counts all of the DS's frames, also the ones that aren't drawn.
    void BeginFrame(const u8* texture, const u8* palette, const VkTextureDirty& dirty, u32 frame);
    // The texture's first tile, or -1 when it is drawn at its own size: too large, new at almost every frame, or no room.
    int Use(u32 texParam, u32 texPalette);
    // Whether the last drawn frame has a texture at its own size that drawing it again at this frame would upscale.
    [[nodiscard]] bool WantsRedraw(u32 frame) const;

    // what Use upscaled since BeginFrame
    std::vector<Load> Loads;

private:
    static constexpr u32 kNumTiles = (kWidth / kTile) * (kRows / kTile);
    static constexpr u32 kMaxOrder = 14;
    static_assert(kNumTiles == 1 << kMaxOrder);

    struct Entry
    {
        u32 Hash;
        int FirstTile;     // -1 without room
        u32 LastUsed;      // the Draw it was used in
        bool Refused;      // by the guard, at RefusedFrame
        u32 RefusedFrame;
    };

    // Whether a refused picture stayed long enough to be upscaled after all.
    static bool Settled(const Entry& entry, u32 frame);
    void Fill(u64 key, Entry& entry, u32 texParam, u32 texPalette);
    bool MakeRoom(u32 order, int& firstTile);
    bool Allocate(u32 order, int& firstTile);
    void Free(u32 firstTile, u32 order);

    const int Filter;
    const u8* Texture = nullptr;
    const u8* Palette = nullptr;
    u32 Frame = 0;
    u32 Draw = 1;
    u32 FrameTexels = 0;
    // a texture of this frame stayed at its own size for one of these
    bool OverBudget = false, NoRoom = false;

    GLTexHashes Hashes;
    UpscaledPictures Pictures;
    std::vector<u32> Decoded = std::vector<u32>(kMaxTexels);
    // by the texture's place, size, format, wrap and palette
    std::unordered_map<u64, Entry> Entries;
    // the first tiles of the free blocks of 1 << order tiles, each at a multiple of its size
    std::set<u32> FreeBlocks[kMaxOrder + 1];
};

}

#endif
