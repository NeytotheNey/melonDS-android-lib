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

// Scales each render down to the DS's own pixels and hands display capture its lines

#include "GPU3D_Vulkan_Readback.h"

namespace melonDS
{

bool VulkanReadback::Create(VulkanDevice& device)
{
    Device = &device;
    return device.Fail(VulkanError::NotSupported, "VulkanReadback");
}

void VulkanReadback::Destroy()
{
    Device = nullptr;
    Last = nullptr;
}

void VulkanReadback::Record(const VkFrame& frame, VkImage color, int left, int top, int scale)
{
}

u32* VulkanReadback::GetLine(int line)
{
    return &Framebuffer[256 * line];
}

}
