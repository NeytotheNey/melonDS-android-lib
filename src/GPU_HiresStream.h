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

#ifndef GPU_HIRESSTREAM_H
#define GPU_HIRESSTREAM_H

#include "types.h"

// Hi-res capture, regular display lines: pixel comparisons, with no GL, on a frame's accelerated-format lines.
namespace melonDS::HiresStream
{

constexpr int LineWords = 256*3 + 1;
constexpr int Rows = 192;

inline bool IsRegularDisplay(const u32* line) noexcept
{
    return ((line[256*3] >> 16) & 0x3) == 1;
}

// The color a captured word shows as: unpacked to 6 bits like native VRAM display, ignoring the alpha bit.
inline u32 WordColor(u16 word) noexcept
{
    return ((word & 0x001F) << 1) | ((word & 0x03E0) << 4) | ((word & 0x7C00) << 7);
}

// Whether a display line shows exactly this row of captured words; only pixels whose final color is plane 0's count.
inline bool LineMatchesRow(const u32* line, const u16* row) noexcept
{
    for (int x = 0; x < 256; x++)
    {
        if (((line[512 + x] >> 24) & 0xF) <= 4)
            return false;
        if ((line[x] & 0xFFFFFF) != WordColor(row[x]))
            return false;
    }
    return true;
}

// all one color: such a line says nothing about where it came from
inline bool LineIsUniform(const u32* line) noexcept
{
    u32 color = line[0] & 0xFFFFFF;
    for (int x = 1; x < 256; x++)
    {
        if ((line[x] & 0xFFFFFF) != color)
            return false;
    }
    return true;
}

// A hi-res image's native side: 256 words per bank row, rows from RowStart below 192; no Words means no image.
struct Source
{
    const u16* Words = nullptr;
    int RowStart = 0;
    int RowCount = 0;

    bool Covers(int row) const noexcept { return Words && row >= RowStart && row < RowStart + RowCount; }
    bool MatchesLine(const u32* line, int row) const noexcept
    {
        return Covers(row) && LineMatchesRow(line, &Words[row * 256]);
    }
};

// Whether the compositor shows plane 0 as is along the whole line, so the line can tell anything.
inline bool LineIsPlain(const u32* line) noexcept
{
    for (int x = 0; x < 256; x++)
    {
        if (((line[512 + x] >> 24) & 0xF) <= 4)
            return false;
    }
    return true;
}

constexpr int MaxSources = 8;
inline int FindSource(const u32* const screens[2], const Source* sources, int count, bool& anyDetail) noexcept
{
    anyDetail = false;

    bool anySource = false;
    for (int i = 0; i < count; i++)
        anySource = anySource || sources[i].Words;
    if (!anySource)
        return -1;

    int detail = 0;
    int matches[MaxSources] = {};
    for (int half = 0; half < 2; half++)
    {
        for (int row = 0; row < Rows; row++)
        {
            const u32* line = &screens[half][row * LineWords];
            if (!IsRegularDisplay(line) || LineIsUniform(line) || !LineIsPlain(line))
                continue;

            detail++;
            for (int i = 0; i < count; i++)
            {
                if (sources[i].MatchesLine(line, row))
                    matches[i]++;
            }
        }
    }
    anyDetail = detail > 0;

    int best = -1;
    int bestMatches = 0;
    for (int i = 0; i < count; i++)
    {
        if (matches[i] > bestMatches)
        {
            best = i;
            bestMatches = matches[i];
        }
    }

    return bestMatches * 2 >= detail ? best : -1;
}

}

#endif // GPU_HIRESSTREAM_H
