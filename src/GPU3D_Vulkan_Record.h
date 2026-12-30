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

// The commands of a Vulkan renderer's frame

#ifndef GPU3D_VULKAN_RECORD_H
#define GPU3D_VULKAN_RECORD_H

#include "GPU3D_Vulkan_Frames.h"
#include "GPU3D_Vulkan_Pipelines.h"
#include "GPU3D_Vulkan_Targets.h"
#include "GPU3D_Vulkan_Types.h"
#include "VulkanDevice.h"

namespace melonDS
{

// Neither function adds barriers around the render passes, whose own dependencies cover the color, attribute and depth images.

// Records the scene, edge, fog and sun shadow passes into frame.Cmd, with scene uploaded to frame, for color view frame.Index; false after Fail.
// With VkScene::DepthTags and AddDepthOut also the depth resolve, for depth view frame.Index.
bool RecordVkScene(VulkanDevice& device, VulkanPipelines& pipelines, const VulkanTargets& targets, const VkFrame& frame,
                   const VkScene& scene, const VkDrawList& draws);

// Records a clear of the same color image to transparent, for a Blit that comes before the first render of new targets.
void RecordVkTransparent(VulkanDevice& device, const VulkanPipelines& pipelines, const VulkanTargets& targets, const VkFrame& frame);

}

#endif
