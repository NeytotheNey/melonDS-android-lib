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

// The Vulkan renderer's attribute and depth images and its framebuffers

#ifndef GPU3D_VULKAN_TARGETS_H
#define GPU3D_VULKAN_TARGETS_H

#include "GPU3D_Vulkan_Pipelines.h"
#include "GPU3D_Vulkan_Types.h"
#include "VulkanDevice.h"

namespace melonDS
{

class VulkanTargets
{
public:
    VulkanTargets() = default;
    ~VulkanTargets() { Destroy(); }
    VulkanTargets(const VulkanTargets&) = delete;
    VulkanTargets& operator=(const VulkanTargets&) = delete;

    // Replaces all, with the GPU done with it, around the caller's color views; keep is for tools that copy the others; false after Fail.
    bool Resize(VulkanDevice& device, VulkanPipelines& pipelines, int width, int height, const VkImageView (&colors)[kVkFrames],
                bool keep = false);
    // Adds the framebuffers for depth, with CreateDepth's passes, around the caller's views, until the next Resize; false after Fail.
    bool AddDepthOut(const VulkanPipelines& pipelines, const VkImageView (&depths)[kVkFrames]);
    // Only these, as Destroy; nothing without them.
    void RemoveDepthOut();
    // All but the caller's views and FinalSet, which needs the same pipelines for good; the GPU has to be done with them; nothing without Resize.
    void Destroy();

    int Width = 0, Height = 0;
    // attributes and depth are transfer sources and SceneKeepPass is always used
    bool Keep = false;
    VulkanImage Attr;    // kVkAttrFormat
    VulkanImage Depth;   // VulkanCaps::DepthFormat, its view has both aspects
    VkImageView DepthOnlyView = VK_NULL_HANDLE;
    VkFramebuffer SceneFramebuffers[kVkFrames] {};
    VkFramebuffer FinalFramebuffers[kVkFrames] {};
    // null without AddDepthOut
    VkFramebuffer DepthOutFramebuffers[kVkFrames] {};
    VkFramebuffer SunFramebuffer = VK_NULL_HANDLE;  // the same
    // VkSet_Final, allocated by the first Resize, written again by each, and kept by Destroy as sets can't be freed one by one
    VkDescriptorSet FinalSet = VK_NULL_HANDLE;

private:
    VulkanDevice* Device = nullptr;
};

}

#endif
