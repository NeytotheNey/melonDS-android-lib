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

// Feeds GLTexHeap the frame's texture memory and collects what it decodes

#include "GPU3D_Vulkan_TexelHeap.h"

#include <algorithm>
#include <iterator>

namespace melonDS
{

namespace
{

// GPU::GLTexCache's bits for the heap: on, with a color plane
constexpr int kHeapMode = 1 | 128;
// of the palette memory in a bit of VkTextureDirty
constexpr u32 kChunkWords = 256;

}

VkTexelHeap::VkTexelHeap()
{
    Heap.Configure(kHeapMode, kRows, Palette);
}

void VkTexelHeap::BeginFrame(const u8* texture, const u8* palette, const VkTextureDirty& dirty)
{
    Texture = texture;
    Records.NumTexels = Colors.NumTexels = 0;
    Records.Rects.clear();
    Colors.Rects.clear();
    Heap.BeginFrame();

    if (dirty.TextureChanged)
    {
        TexDirtyPrefix changed;
        changed.Build(dirty.Texture);
        Heap.Invalidate(changed);
    }
    if (dirty.PaletteChanged)
    {
        const u16* words = (const u16*)palette;
        for (u32 i = 0; i < std::size(Palette); i++)
            if (dirty.Palette[i / kChunkWords])
                Palette[i] = (u16)((words[i] << 1) | (words[i] >> 15));
        TexPalDirtyPrefix changed;
        changed.Build(dirty.Palette);
        Heap.InvalidatePalette(changed);
    }
}

u32 VkTexelHeap::Use(u32 texParam, u32 texPalette)
{
    if (TextureWidth(texParam) * TextureHeight(texParam) > kFrameTexels)
        return 0;
    u32 offset = 0;
    GLTexHeap::Plane plane = GLTexHeap::PlaneNone;
    if (Heap.Use(Texture, texParam, texPalette, *this, offset, plane) >= GLTexHeap::NumServed)
        return 0;
    if (plane != GLTexHeap::PlaneOk)
        return kVkTexWordHeap | offset;
    const u32 format = TextureFormat(texParam);
    return kVkTexWordHeap | kVkTexWordColor | (format == 1 || format == 6 ? kVkTexWordAlpha : 0) | offset;
}

void VkTexelHeap::Upload(u32 x, u32 y, u32 w, u32 h, const u8* data)
{
    if (u32* to = Records.Add(x, y, w, h))
        memcpy(to, data, w * h * sizeof(u32));
}

void VkTexelHeap::UploadColor(u32 x, u32 y, u32 w, u32 h, const u16* data)
{
    if (u16* to = Colors.Add(x, y, w, h))
        std::transform(data, data + w * h, to, [](u16 word) { return (u16)((word >> 1) | (word << 15)); });
}

}
