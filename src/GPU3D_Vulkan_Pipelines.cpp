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

// Pipelines by key, with the saved pipeline cache

#include "GPU3D_Vulkan_Pipelines.h"

namespace melonDS
{

struct VulkanPipelines::State
{
    VulkanDevice* Device = nullptr;
};

VulkanPipelines::VulkanPipelines() : S(std::make_unique<State>()) {}

VulkanPipelines::~VulkanPipelines()
{
    Destroy();
}

bool VulkanPipelines::Create(VulkanDevice& device, const std::string& cachePath)
{
    S->Device = &device;
    return device.Fail(VulkanError::NotSupported, "VulkanPipelines");
}

void VulkanPipelines::Destroy()
{
    S->Device = nullptr;
}

VkPipeline VulkanPipelines::Get(VkPipelineKey key)
{
    if (S->Device)
        S->Device->Fail(VulkanError::Pipeline, "VulkanPipelines::Get", (int)key.Packed());
    return VK_NULL_HANDLE;
}

bool VulkanPipelines::NeedsCompile() const noexcept
{
    return false;
}

void VulkanPipelines::CompileStep(int& current, int& count)
{
    current = count = 0;
}

VkDescriptorSet VulkanPipelines::AllocateSet(VkSet set)
{
    if (S->Device)
        S->Device->Fail(VulkanError::NotSupported, "VulkanPipelines::AllocateSet", (int)set);
    return VK_NULL_HANDLE;
}

}
