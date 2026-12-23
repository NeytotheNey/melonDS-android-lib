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

// Makes the attribute and depth images and the framebuffers

#include "GPU3D_Vulkan_Targets.h"

namespace melonDS
{

bool VulkanTargets::Resize(VulkanDevice& device, VulkanPipelines& pipelines, int width, int height,
                           const VkImageView (&colors)[kVkFrames], bool keep)
{
    Device = &device;
    return device.Fail(VulkanError::NotSupported, "VulkanTargets");
}

void VulkanTargets::Destroy()
{
    Device = nullptr;
}

}
