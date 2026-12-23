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

// Command buffers, fences and the geometry upload

#include "GPU3D_Vulkan_Frames.h"

namespace melonDS
{

bool VulkanFrames::Create(VulkanDevice& device, VulkanPipelines& pipelines, const VulkanTextures& textures)
{
    Device = &device;
    return device.Fail(VulkanError::NotSupported, "VulkanFrames");
}

void VulkanFrames::Destroy()
{
    Device = nullptr;
    Next = 0;
}

VkFrame* VulkanFrames::Begin()
{
    if (Device)
        Device->Fail(VulkanError::NotSupported, "VulkanFrames::Begin", (int)Next);
    return nullptr;
}

void VulkanFrames::Upload(VkFrame& frame, const VkScene& scene)
{
}

bool VulkanFrames::Submit(VkFrame& frame, VkSemaphore wait, VkSemaphore signal)
{
    return false;
}

bool VulkanFrames::WaitAll()
{
    return !Device || !Device->HasFailed();
}

}
