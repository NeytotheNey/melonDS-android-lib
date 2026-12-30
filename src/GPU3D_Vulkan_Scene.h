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

// The DS's polygons and registers as the vertices, edges and constants the Vulkan renderer draws; no Vulkan calls

#ifndef GPU3D_VULKAN_SCENE_H
#define GPU3D_VULKAN_SCENE_H

#include <algorithm>

#include "GPU3D_Vulkan_Types.h"

namespace melonDS
{

// How a polygon's positions become target pixels.
struct VkPositionMap
{
    int Scale;
    int PosFrac;
    bool PosSub;  // keeps the hi-res fraction
    bool WideX, WideY;
    int XAdjust, YAdjust;  // the target's columns and rows before native 0 less the polygons', in hi-res pixels

    // a hi-res position times scale in 1 / (1 << PosFrac) target pixels
    [[nodiscard]] u32 FromHires(s32 scaled) const noexcept
    {
        if (PosSub)
            return (((u32)scaled << PosFrac) + (8u >> PosFrac)) >> 4;
        return ((u32)scaled >> 4) << PosFrac;
    }

    // wide views always go through the hi-res position, which GPU3D already placed on the wide target
    [[nodiscard]] u32 MapHires(s32 hires, bool wide, int adjust) const noexcept
    {
        return FromHires((wide ? std::max(hires + adjust, 0) : hires) * Scale);
    }

    [[nodiscard]] u32 Map(s32 native, s32 hires, bool wide, int adjust) const noexcept
    {
        return wide || Scale > 1 ? MapHires(hires, wide, adjust) : (u32)native << PosFrac;
    }
};

// Fills all of scene but the unused array elements from input, and can't fail; calls the two below for each polygon.
void BuildVkScene(const VkSceneInput& input, VkScene& scene);

// With scene.EdgeMark, for vertices firstVertex up to NumVertices, just added for polygon: adds its outline and sets EdgeInfo.
void BuildVkEdges(VkScene& scene, const VkScenePolygon& polygon, u32 firstVertex);
// With scene.PosGrow, right after: adds the skirt's vertices and SkirtIndices and sets NumSkirtIndices, 0 for lines and others without.
// BuildVkScene sets FirstSkirtIndex, and NumSkirtIndices to 0 without scene.PosGrow.
void BuildVkSkirt(VkScene& scene, VkScenePolygon& polygon, u32 firstVertex);

// A 24-bit depth as VkSceneVertex's z and the bits for its Attr (shift in 16 to 20); precise keeps the dropped bits in 0-3 and 20-23.
inline void VkPackDepth(u32 depth, bool precise, u32& z, u32& attr)
{
    z = depth;
    u32 shift = 0;
    while (z > 0xFFFF) { z >>= 1; shift++; }
    attr = shift << 16;
    if (precise && shift <= 8)
    {
        u32 low = depth & ((1u << shift) - 1);
        attr |= (low & 0xF) | ((low & 0xF0) << 16);
    }
}

}

#endif
