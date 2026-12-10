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

#ifndef GPU3D_COMPUTEROOMS_H
#define GPU3D_COMPUTEROOMS_H

#include <string>

#include "types.h"

// Remembers the room each game grew to, per key, so the next start allocates it up front; a bad file means no rooms.
namespace melonDS::ComputeWorkRooms
{

// all u32 so the file entry has no padding and compares as bytes
struct Key
{
    // from the cart's header. 0 is no key: no cart, or homebrew without a game code
    u32 GameCode;
    u32 HeaderCRC;
    u32 Scale;
    u32 TileSize;
    u32 TileLayers;
    u32 TargetWidth;
    u32 MaxWorkTiles;
    u32 MaxSpans;
};

// the file, empty (the default) for none. read at the first Find or Remember
void SetPath(const std::string& path);

// Rooms remembered for key, whole steps no bigger than its most; stale stamps are written back.
bool Find(const Key& key, int& workTiles, int& spans);

// After a grow keep the larger of old and new rooms (0 means none) and write the file if it grew.
void Remember(const Key& key, int workTiles, int spans);

}

#endif
