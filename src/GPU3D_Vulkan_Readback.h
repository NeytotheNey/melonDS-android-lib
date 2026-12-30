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

// The native 256x192 picture of the Vulkan renderer's color image on the CPU, for display capture

#ifndef GPU3D_VULKAN_READBACK_H
#define GPU3D_VULKAN_READBACK_H

#include "GPU3D_Vulkan_Frames.h"
#include "VulkanDevice.h"
#include "VulkanShared.h"

namespace melonDS
{

class VulkanReadback
{
public:
    VulkanReadback() = default;
    ~VulkanReadback() { Destroy(); }
    VulkanReadback(const VulkanReadback&) = delete;
    VulkanReadback& operator=(const VulkanReadback&) = delete;

    // A pipeline of its own and a buffer per frame; false after Fail. device outlives this.
    bool Create(VulkanDevice& device);
    // The GPU has to be done with them; nothing without Create.
    void Destroy();

    // Records each native pixel's texel at offset texel, from DS pixel (left, top) of color on; color is sampled and stays in COLOR_ATTACHMENT_OPTIMAL.
    void Record(const VkFrame& frame, VkImage color, VkImageView view, int left, int top, int scale, VkOffset2D texel);

    // For a render without Record: where its native picture starts, in DS pixels.
    void Skip(int left, int top, int scale);
    // Whether the last render went without a readback and ReadShown hasn't made up for it.
    [[nodiscard]] bool IsMissing() const { return Missing; }
    // Has OpenGL read that render from its image, for GetLine; GL thread, waits for the GPU, GL state as before.
    void ReadShown(VulkanSharedImage& image);

    // Renderer3D::GetLine, owned here and never null; line 0 waits for the last frame recorded; after a failure it keeps the picture before, at once.
    u32* GetLine(int line);

private:
    bool MakePipeline();
    bool MakeSets();

    VulkanDevice* Device = nullptr;
    VkDescriptorSetLayout SetLayout = VK_NULL_HANDLE;
    VkPipelineLayout Layout = VK_NULL_HANDLE;
    VkPipeline Pipeline = VK_NULL_HANDLE;
    VkDescriptorPool Pool = VK_NULL_HANDLE;
    // 0 the frame's color image, written by each Record, and 1 its buffer
    VkDescriptorSet Sets[kVkFrames] {};
    // the pixels as GetLine has them
    VulkanBuffer Buffers[kVkFrames];
    // the frame Record had last, which outlives this; null before the first and when the last render went without
    const VkFrame* Last = nullptr;
    bool Missing = false;
    int SkippedX = 0, SkippedY = 0, SkippedScale = 1;
    u32 Framebuffer[256*192] {};
};

}

#endif
