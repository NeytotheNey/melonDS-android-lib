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

// Picks the GPU, makes the device and its memory, and records the first failure

#include "VulkanDevice.h"

#include "Platform.h"
#include "VulkanShared.h"

namespace melonDS
{

using Platform::Log;
using Platform::LogLevel;

std::unique_ptr<VulkanDevice> VulkanDevice::New(const VulkanDeviceOptions& options)
{
    std::unique_ptr<VulkanDevice> device(new VulkanDevice());
    if (const char* missing = device->Vk.Open(options.Library))
    {
        device->Fail(VulkanError::NotSupported, missing);
        return nullptr;
    }
    return nullptr;
}

bool VulkanDevice::IsSupported()
{
    return false;
}

VulkanDevice::~VulkanDevice()
{
    Vk.Close();
}

bool VulkanDevice::Fail(VulkanError kind, const char* where, int code)
{
    TimedOut |= kind == VulkanError::Timeout;
    if (!HasFailed())
    {
        Error = kind;
        ErrorPlace = where;
        Log(LogLevel::Error, "Vulkan: %s failed (kind %d, code %d)\n", where, (int)kind, code);
    }
    return false;
}

bool VulkanDevice::Check(VkResult result, const char* where)
{
    return result == VK_SUCCESS || Fail(VulkanError::Other, where, result);
}

bool VulkanDevice::WaitFence(VkFence fence, const char* where)
{
    return Fail(VulkanError::NotSupported, where);
}

int VulkanDevice::FindMemoryType(u32 typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const noexcept
{
    return -1;
}

bool VulkanDevice::CreateImage(VulkanImage& image, u32 width, u32 height, VkFormat format, VkImageUsageFlags usage,
                               VkImageAspectFlags aspect, const VkComponentMapping& swizzle)
{
    image = {};
    return Fail(VulkanError::NotSupported, "CreateImage");
}

void VulkanDevice::DestroyImage(VulkanImage& image)
{
    image = {};
}

bool VulkanDevice::CreateBuffer(VulkanBuffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage, BufferKind kind)
{
    buffer = {};
    return Fail(VulkanError::NotSupported, "CreateBuffer");
}

void VulkanDevice::DestroyBuffer(VulkanBuffer& buffer)
{
    buffer = {};
}

bool VulkanDevice::InvalidateBuffer(const VulkanBuffer& buffer)
{
    return Fail(VulkanError::NotSupported, "InvalidateBuffer");
}

}
