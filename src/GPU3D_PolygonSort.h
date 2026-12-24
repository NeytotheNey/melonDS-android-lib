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

#ifndef GPU3D_POLYGONSORT_H
#define GPU3D_POLYGONSORT_H

#include <utility>
#include "types.h"

namespace melonDS
{

// Sorts by the top 32 bits of each entry, one byte at a time. Entries with equal keys keep their order.
// Takes room for count entries in scratch, and returns the array that holds the result: entries or scratch.
inline u64* SortPolygonEntries(u64* entries, u64* scratch, u32 count) noexcept
{
    u32 starts[4][256] = {};
    for (u32 i = 0; i < count; i++)
        for (int byte = 0; byte < 4; byte++)
            starts[byte][(entries[i] >> (32 + byte * 8)) & 0xFF]++;

    for (int byte = 0; byte < 4; byte++)
    {
        // all the same, nothing to move
        if (count == 0 || starts[byte][(entries[0] >> (32 + byte * 8)) & 0xFF] == count)
            continue;

        u32 start = 0;
        for (u32& slot : starts[byte])
            start += std::exchange(slot, start);

        for (u32 i = 0; i < count; i++)
            scratch[starts[byte][(entries[i] >> (32 + byte * 8)) & 0xFF]++] = entries[i];
        std::swap(entries, scratch);
    }
    return entries;
}

}

#endif
