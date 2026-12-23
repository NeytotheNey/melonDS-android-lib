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

// Windows handles, with a semaphore to OpenGL and a GL fence back

#include "VulkanShared.h"

namespace melonDS
{

struct VulkanSharedImage::Native
{
};

struct VulkanSharing::Native
{
};

VulkanSharedImage::VulkanSharedImage(VulkanSharing& sharing) : Sharing(sharing), N(std::make_unique<Native>()) {}

VulkanSharedImage::~VulkanSharedImage() = default;

void VulkanSharedImage::RecordAcquire(VkCommandBuffer cmd)
{
}

void VulkanSharedImage::RecordRelease(VkCommandBuffer cmd)
{
}

bool VulkanSharedImage::BeforeSubmit(VkSemaphore& wait, VkSemaphore& signal)
{
    wait = signal = VK_NULL_HANDLE;
    return Sharing.Device.Fail(VulkanError::NotSupported, "BeforeSubmit");
}

bool VulkanSharedImage::AfterSubmit()
{
    return Sharing.Device.Fail(VulkanError::NotSupported, "AfterSubmit");
}

bool VulkanSharedImage::BindForGL()
{
    glBindTexture(GL_TEXTURE_2D, Texture);
    return Sharing.Device.Fail(VulkanError::NotSupported, "BindForGL");
}

bool VulkanSharedImage::EndGLUse()
{
    return Sharing.Device.Fail(VulkanError::NotSupported, "EndGLUse");
}

const char* const* VulkanSharing::DeviceExtensions(u32& count)
{
    count = 0;
    return nullptr;
}

bool VulkanSharing::CheckDevice(const VulkanApi& vk, VkPhysicalDevice physical)
{
    return false;
}

bool VulkanSharing::MatchesGL(const VulkanApi& vk, VkPhysicalDevice physical)
{
    return false;
}

VulkanSharing::VulkanSharing(VulkanDevice& device) : Device(device), N(std::make_unique<Native>()) {}

VulkanSharing::~VulkanSharing() = default;

std::unique_ptr<VulkanSharing> VulkanSharing::New(VulkanDevice& device)
{
    device.Fail(VulkanError::NotSupported, "VulkanSharing");
    return nullptr;
}

std::unique_ptr<VulkanSharedImage> VulkanSharing::CreateImage(int width, int height)
{
    Device.Fail(VulkanError::NotSupported, "CreateImage");
    return nullptr;
}

}
