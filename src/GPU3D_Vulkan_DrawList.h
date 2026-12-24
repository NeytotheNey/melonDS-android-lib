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

// The order and state of the Vulkan renderer's draws; no Vulkan calls

#ifndef GPU3D_VULKAN_DRAWLIST_H
#define GPU3D_VULKAN_DRAWLIST_H

#include "GPU3D_Vulkan_Types.h"

namespace melonDS
{

// Fills list from what BuildVkScene made of the frame, whose polygons are still there; can't fail.
void BuildVkDrawList(const VkScene& scene, VkDrawList& list);

// Writes up to max of the different keys BuildVkDrawList can make, the likely ones first, and returns how many there are.
// The final pass's are not among them: VulkanPipelines adds VkEdgeKey and both of VkFogKey.
u32 ListVkPipelineKeys(VkPipelineKey* keys, u32 max);

}

#endif
