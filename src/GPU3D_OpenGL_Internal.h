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

// Helpers that more than one GPU3D_OpenGL_*.cpp file uses; GLRenderer's own files only.

#ifndef GPU3D_OPENGL_INTERNAL_H
#define GPU3D_OPENGL_INTERNAL_H

#include <chrono>
#include "GPU3D.h"
#include "types.h"

namespace melonDS
{

// GPU::GLPace's clock
static inline s64 PaceNowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// NoDiscard_Yes: opaque polygons whose fragments always have alpha 31; NoDiscard_Scan lets the texture decide.
enum
{
    NoDiscard_No,
    NoDiscard_Yes,
    NoDiscard_Scan,
};
static inline int NoDiscardClass(const Polygon* polygon, bool texturing)
{
    if (polygon->Translucent || polygon->IsShadowMask || polygon->IsShadow)
        return NoDiscard_No;
    u32 attr = polygon->Attr;
    if (((attr >> 16) & 0x1F) != 31)
        return NoDiscard_No;
    u32 format = TextureFormat(polygon->TexParam);
    if (!texturing || format == 0)
        return NoDiscard_Yes;
    if (((attr >> 4) & 0x3) == 1)
        return NoDiscard_Yes;
    if (format >= 2 && format <= 4)
        return (polygon->TexParam & (1u << 29)) ? NoDiscard_Scan : NoDiscard_Yes;
    if (format == 5 || format == 7)
        return NoDiscard_Scan;
    return NoDiscard_No;
}

// A vertex's 16-bit depth plus a shift back to 24; PreciseDepth puts the dropped bits in 0-3 and 20-23.
static inline void PackDepth(u32 depth, bool precise, u32& z, u32& zattr)
{
    z = depth;
    u32 zshift = 0;
    while (z > 0xFFFF) { z >>= 1; zshift++; }
    zattr = zshift << 16;
    if (precise && zshift <= 8)
    {
        u32 low = depth & ((1u << zshift) - 1);
        zattr |= (low & 0xF) | ((low & 0xF0) << 16);
    }
}

}

#endif // GPU3D_OPENGL_INTERNAL_H
