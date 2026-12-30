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

namespace
{

bool CreateDepthOnlyView(VulkanDevice& device, const VulkanImage& depth, VkImageView& view)
{
    const VkImageViewCreateInfo info {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, depth.Image, VK_IMAGE_VIEW_TYPE_2D, depth.Format,
        {}, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
    return device.CheckMade(device.Vk.vkCreateImageView(device.Device, &info, nullptr, &view), view, "the view of the depth");
}

template <u32 Count>
bool CreateFramebuffer(VulkanDevice& device, VkRenderPass pass, const VkImageView (&views)[Count], int width, int height,
                       VkFramebuffer& framebuffer)
{
    const VkFramebufferCreateInfo info {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, pass, Count, views, (u32)width, (u32)height, 1};
    return device.CheckMade(device.Vk.vkCreateFramebuffer(device.Device, &info, nullptr, &framebuffer), framebuffer, "vkCreateFramebuffer");
}

// The samplers are the layout's own.
void WriteFinalSet(const VulkanDevice& device, VkDescriptorSet set, VkImageView depth, VkImageView attr)
{
    const VkDescriptorImageInfo images[2] =
    {
        {VK_NULL_HANDLE, depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, attr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    const VkWriteDescriptorSet write {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &images[0]};
    VkWriteDescriptorSet writes[2] {write, write};
    writes[1].dstBinding = 1;
    writes[1].pImageInfo = &images[1];
    device.Vk.vkUpdateDescriptorSets(device.Device, 2, writes, 0, nullptr);
}

}

bool VulkanTargets::Resize(VulkanDevice& device, VulkanPipelines& pipelines, int width, int height,
                           const VkImageView (&colors)[kVkFrames], bool keep)
{
    Destroy();
    Device = &device;
    if (!FinalSet && !(FinalSet = pipelines.AllocateSet(VkSet_Final)))
        return false;

    const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | (keep ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
    if (!device.CreateImage(Attr, (u32)width, (u32)height, kVkAttrFormat, usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT)
        || !device.CreateImage(Depth, (u32)width, (u32)height, device.Caps.DepthFormat, usage | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
        || !CreateDepthOnlyView(device, Depth, DepthOnlyView))
        return false;
    for (u32 i = 0; i < kVkFrames; i++)
        if (!CreateFramebuffer(device, pipelines.ScenePass, {colors[i], Attr.View, Depth.View}, width, height, SceneFramebuffers[i])
            || !CreateFramebuffer(device, pipelines.FinalPass, {colors[i]}, width, height, FinalFramebuffers[i]))
            return false;
    if (!CreateFramebuffer(device, pipelines.SunPass, {Attr.View, Depth.View}, width, height, SunFramebuffer))
        return false;

    WriteFinalSet(device, FinalSet, DepthOnlyView, Attr.View);
    Width = width;
    Height = height;
    Keep = keep;
    return true;
}

bool VulkanTargets::AddDepthOut(const VulkanPipelines& pipelines, const VkImageView (&depths)[kVkFrames])
{
    for (u32 i = 0; i < kVkFrames; i++)
        if (!CreateFramebuffer(*Device, pipelines.DepthResolvePass, {depths[i]}, Width, Height, DepthOutFramebuffers[i]))
            return false;
    return true;
}

void VulkanTargets::RemoveDepthOut()
{
    for (VkFramebuffer& framebuffer : DepthOutFramebuffers)
    {
        if (framebuffer && Device->CanDestroy())
            Device->Vk.vkDestroyFramebuffer(Device->Device, framebuffer, nullptr);
        framebuffer = VK_NULL_HANDLE;
    }
}

void VulkanTargets::Destroy()
{
    if (!Device)
        return;
    RemoveDepthOut();
    const VulkanApi& vk = Device->Vk;
    for (u32 i = 0; i < kVkFrames; i++)
    {
        if (Device->CanDestroy())
        {
            vk.vkDestroyFramebuffer(Device->Device, SceneFramebuffers[i], nullptr);
            vk.vkDestroyFramebuffer(Device->Device, FinalFramebuffers[i], nullptr);
        }
        SceneFramebuffers[i] = FinalFramebuffers[i] = VK_NULL_HANDLE;
    }
    if (Device->CanDestroy())
        vk.vkDestroyFramebuffer(Device->Device, SunFramebuffer, nullptr);
    SunFramebuffer = VK_NULL_HANDLE;
    if (Device->CanDestroy())
        vk.vkDestroyImageView(Device->Device, DepthOnlyView, nullptr);
    DepthOnlyView = VK_NULL_HANDLE;
    Device->DestroyImage(Depth);
    Device->DestroyImage(Attr);
    Width = Height = 0;
    Keep = false;
    Device = nullptr;
}

}
