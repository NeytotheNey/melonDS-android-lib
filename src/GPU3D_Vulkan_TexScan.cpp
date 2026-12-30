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

// Scans textures for the alphas of their texels and remembers the answers until the texture memory changes

#include "GPU3D_Vulkan_TexScan.h"

#include <algorithm>

namespace melonDS
{

namespace
{

constexpr u32 kTextureSize = 512*1024, kChunkSize = 512;

// what decides the texels' alphas: address, size and format
u32 KeyOf(u32 texParam) { return texParam & 0x1FF0FFFF; }
u32 SlotOf(u32 key) { return (key * 2654435761u) >> 20; }

// Of a 4x4 block's palette word, in texture slot 1.
u32 PaletteWordAddr(u32 blockAddr) { return 0x20000 + ((blockAddr & 0x1FFFC) >> 1) + (blockAddr >= 0x40000 ? 0x10000 : 0); }

u32 TextureBytes(u32 format, u32 texels)
{
    switch (format)
    {
    case 2:
    case 5:  return texels / 4;
    case 3:  return texels / 2;
    case 1:
    case 4:
    case 6:  return texels;
    case 7:  return texels * 2;
    default: return 0;
    }
}

// A texel has 2 bits, and the value 3 is see-through in blocks of mode 0 and 1
bool HasClearBlock(const u8* texture, u32 addr, u32 bytes)
{
    for (u32 i = addr; i < addr + bytes; i += 4)
    {
        // the mode's high bit
        if (texture[PaletteWordAddr(i) + 1] & 0x80)
            continue;
        for (u32 j = i; j < i + 4; j++)
            if (texture[j] & (texture[j] >> 1) & 0x55)
                return true;
    }
    return false;
}

bool HasClearTexel(const u8* texture, u32 format, u32 addr, u32 bytes)
{
    const u8* begin = texture + addr;
    const u8* end = begin + bytes;
    switch (format)
    {
    case 2:
        return std::any_of(begin, end, [](u8 b) { return ((b | (b >> 1)) & 0x55) != 0x55; });
    case 3:
        return std::any_of(begin, end, [](u8 b) { return !(b & 0x0F) || !(b & 0xF0); });
    case 4:
        return std::any_of(begin, end, [](u8 b) { return b == 0; });
    case 5:
        return HasClearBlock(texture, addr, bytes);
    default:
        // direct colors, whose alpha is the high byte's top bit
        for (u32 i = 1; i < bytes; i += 2)
            if (!(begin[i] & 0x80))
                return true;
        return false;
    }
}

// Formats 1 and 6, whose alpha is each byte's top 3 or 5 bits.
u8 FindAlphaClass(const u8* begin, const u8* end, u32 format)
{
    constexpr u8 both = VkAlphaClass_Full | VkAlphaClass_Partial;
    const u8 mask = format == 1 ? 0xE0 : 0xF8;
    u8 found = 0;
    // in blocks, so it can stop once both are found; the smallest texture has 64 texels
    for (; begin < end && found != both; begin += 64)
        for (u32 i = 0; i < 64; i++)
        {
            const u8 alpha = begin[i] & mask;
            found |= alpha == mask ? VkAlphaClass_Full : alpha ? VkAlphaClass_Partial : 0;
        }
    return found;
}

}

void VkTextureScan::Clear()
{
    NumEntries = 0;
    std::fill(std::begin(Index), std::end(Index), 0);
}

void VkTextureScan::BeginFrame(const u8* texture, const VkTextureDirty& dirty)
{
    Texture = texture;
    if (!dirty.TextureChanged || !NumEntries)
        return;

    TexDirtyPrefix changed;
    changed.Build(dirty.Texture);
    const u32 before = NumEntries;
    const Entry* end = std::remove_if(Entries, Entries + NumEntries,
        [&](const Entry& e) { return changed.Changed(e.First0, e.Last0) || changed.Changed(e.First1, e.Last1); });
    const u32 kept = (u32)(end - Entries);
    if (kept == before)
        return;
    Clear();
    for (; NumEntries < kept; NumEntries++)
    {
        u32 slot = SlotOf(Entries[NumEntries].Key);
        while (Index[slot])
            slot = (slot + 1) % kSlots;
        Index[slot] = (u16)(NumEntries + 1);
    }
}

void VkTextureScan::Scan(Entry& entry, u32 texParam) const
{
    const u32 format = TextureFormat(texParam), addr = TextureAddr(texParam);
    const u32 bytes = TextureBytes(format, TextureWidth(texParam) * TextureHeight(texParam));
    entry = {KeyOf(texParam), 1, 0, 1, 0, false, VkAlphaClass_Full | VkAlphaClass_Partial};
    // past the texture memory, or a 4x4 one across two slots, whose palette words aren't in a row
    if (!bytes || addr + bytes > kTextureSize || (format == 5 && (addr >> 17) != ((addr + bytes - 1) >> 17)))
        return;

    entry.First0 = (u16)(addr / kChunkSize);
    entry.Last0 = (u16)((addr + bytes - 1) / kChunkSize);
    if (format == 5)
    {
        entry.First1 = (u16)(PaletteWordAddr(addr) / kChunkSize);
        entry.Last1 = (u16)((PaletteWordAddr(addr + bytes - 4) + 1) / kChunkSize);
    }
    if (format == 1 || format == 6)
        entry.AlphaClass = FindAlphaClass(Texture + addr, Texture + addr + bytes, format);
    else
        entry.Opaque = !HasClearTexel(Texture, format, addr, bytes);
}

bool VkTextureScan::IsOpaque(u32 texParam)
{
    return Find(texParam).Opaque;
}

u8 VkTextureScan::AlphaClass(u32 texParam)
{
    return Find(texParam).AlphaClass;
}

const VkTextureScan::Entry& VkTextureScan::Find(u32 texParam)
{
    const u32 key = KeyOf(texParam);
    u32 slot = SlotOf(key);
    for (; Index[slot]; slot = (slot + 1) % kSlots)
        if (Entries[Index[slot] - 1].Key == key)
            return Entries[Index[slot] - 1];

    if (NumEntries == kMaxEntries)
    {
        // start over, what is still drawn gets scanned again
        Clear();
        slot = SlotOf(key);
    }
    Entry& entry = Entries[NumEntries++];
    Scan(entry, texParam);
    Index[slot] = (u16)NumEntries;
    return entry;
}

}
