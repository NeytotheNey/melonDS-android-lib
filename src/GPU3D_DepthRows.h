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

#ifndef GPU3D_DEPTHROWS_H
#define GPU3D_DEPTHROWS_H

#include <cstdlib>

#include "types.h"

namespace melonDS
{

// GPU::PreciseDepth: gives vertices at one height and distance one depth, as matrix rounding would pick the front model anew each frame.
class DepthRows
{
public:
    // How far apart rounding puts two vertices of a row: up to 7 seen in depth, where real offsets start at about 200.
    static constexpr s32 MaxDepthRounding = 32;
    static constexpr s32 MaxYRounding = 16;

    void Clear() noexcept
    {
        NumRows = 0;
        for (int& head : Heads) head = 0;
    }

    // The depth of the scene's first vertex at clip space height y and about this depth, which is this one's if there's none yet.
    s32 Take(s32 y, s32 depth) noexcept
    {
        int first = 0;
        for (s32 yCell = (y - MaxYRounding) >> YCellBits; yCell <= (y + MaxYRounding) >> YCellBits; yCell++)
        {
            for (s32 cell = (depth - MaxDepthRounding) >> DepthCellBits; cell <= (depth + MaxDepthRounding) >> DepthCellBits; cell++)
            {
                for (int i = Heads[HeadOf(yCell, cell)]; i; i = Rows[i - 1].Next)
                {
                    const Row& row = Rows[i - 1];
                    if ((!first || i < first) && std::abs(row.Y - y) <= MaxYRounding && std::abs(row.Depth - depth) <= MaxDepthRounding)
                        first = i;
                }
            }
        }
        if (first) return Rows[first - 1].Depth;

        if (NumRows < MaxRows)
        {
            int& head = Heads[HeadOf(y >> YCellBits, depth >> DepthCellBits)];
            Rows[NumRows] = {y, depth, head};
            head = ++NumRows;
        }
        return depth;
    }

private:
    static constexpr int MaxRows = 4096;
    static constexpr int NumHeads = 1024;
    static constexpr int YCellBits = 6;
    static constexpr int DepthCellBits = 8;

    static u32 HeadOf(s32 yCell, s32 depthCell) noexcept { return ((u32)yCell * 31 + (u32)depthCell) & (NumHeads - 1); }

    // Next, like Heads, is an index into Rows plus 1, 0 for none
    struct Row { s32 Y, Depth; int Next; };
    Row Rows[MaxRows];
    int Heads[NumHeads] = {};
    int NumRows = 0;
};

}

#endif // GPU3D_DEPTHROWS_H
