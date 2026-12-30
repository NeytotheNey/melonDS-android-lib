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

// Finds which alphas a texture's texels have, so the Vulkan renderer can leave out discards and whole draws; no Vulkan calls

#ifndef GPU3D_VULKAN_TEXSCAN_H
#define GPU3D_VULKAN_TEXSCAN_H

#include "GPU3D_OpenGLTexHeap.h"
#include "GPU3D_Vulkan_Types.h"

namespace melonDS
{

// GLRenderer's scans (GLNoDiscard bit 1 and GLTransSkip bit 1), kept across frames.
class VkTextureScan
{
public:
    // Before each frame's calls of the other two, which read texture (GPU::VRAMFlat_Texture); dirty is what changed in it since the last call.
    void BeginFrame(const u8* texture, const VkTextureDirty& dirty);
    // Whether every texel the shader can return has alpha 31, for formats 2 to 5 and 7 and color 0 see-through; false when unsure.
    bool IsOpaque(u32 texParam);
    // The VkAlphaClass bits of its texels, for formats 1 and 6; both when unsure.
    u8 AlphaClass(u32 texParam);

private:
    struct Entry
    {
        u32 Key;
        // the 512-byte chunks it read: its texels, and slot 1's palette words of a 4x4 one (First1 > Last1 for none)
        u16 First0, Last0, First1, Last1;
        bool Opaque;
        u8 AlphaClass;
    };
    static constexpr u32 kMaxEntries = 1024;
    static constexpr u32 kSlots = 4096;

    const Entry& Find(u32 texParam);
    void Scan(Entry& entry, u32 texParam) const;
    void Clear();

    const u8* Texture = nullptr;
    Entry Entries[kMaxEntries];
    u32 NumEntries = 0;
    // Entries' numbers + 1 by their key's hash, 0 for none
    u16 Index[kSlots] {};
};

}

#endif
