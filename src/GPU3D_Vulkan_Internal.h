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

// VulkanRenderer's state, for its own files only (GPU3D_Vulkan.cpp and GPU3D_Vulkan_Present.cpp)

#ifndef GPU3D_VULKAN_INTERNAL_H
#define GPU3D_VULKAN_INTERNAL_H

#include <optional>

#include "GPU3D_Vulkan.h"
#include "GPU3D_Vulkan_DrawList.h"
#include "GPU3D_Vulkan_Frames.h"
#include "GPU3D_Vulkan_Pipelines.h"
#include "GPU3D_Vulkan_Readback.h"
#include "GPU3D_Vulkan_Record.h"
#include "GPU3D_Vulkan_Scene.h"
#include "GPU3D_Vulkan_Targets.h"
#include "GPU3D_Vulkan_Textures.h"
#include "GPU_OpenGL.h"
#include "VulkanDevice.h"
#include "VulkanShared.h"

namespace melonDS
{

// Destroyed from the bottom up, so each part goes before what it was made from.
struct VulkanRenderer::State
{
    std::optional<GLCompositor> Compositor {GLCompositor::New()};
    std::unique_ptr<VulkanDevice> Device;
    std::unique_ptr<VulkanSharing> Sharing;
    std::unique_ptr<VulkanSharedImage> Images[kVkFrames];
    VulkanPipelines Pipelines;
    VulkanTextures Textures;
    VulkanFrames Frames;
    VulkanReadback Readback;
    VulkanTargets Targets;
    std::unique_ptr<VkScene> Scene = std::make_unique<VkScene>();
    std::unique_ptr<VkDrawList> Draws = std::make_unique<VkDrawList>();
};

}

#endif
