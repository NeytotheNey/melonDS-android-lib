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

// Uploads the changed rows of texture and palette memory

#include "GPU3D_Vulkan_Textures.h"

namespace melonDS
{

bool VulkanTextures::Create(VulkanDevice& device)
{
    Device = &device;
    return device.Fail(VulkanError::NotSupported, "VulkanTextures");
}

void VulkanTextures::Destroy()
{
    Device = nullptr;
    Fresh = true;
}

void VulkanTextures::Upload(VkCommandBuffer cmd, u32 frame, const u8* texture, const u8* palette, const VkTextureDirty& dirty)
{
}

}
