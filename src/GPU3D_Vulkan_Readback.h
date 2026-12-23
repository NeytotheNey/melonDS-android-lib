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

namespace melonDS
{

class VulkanReadback
{
public:
    VulkanReadback() = default;
    ~VulkanReadback() { Destroy(); }
    VulkanReadback(const VulkanReadback&) = delete;
    VulkanReadback& operator=(const VulkanReadback&) = delete;

    // A 256x192 image and a buffer per frame; false after Fail. device outlives this.
    bool Create(VulkanDevice& device);
    // The GPU has to be done with them; nothing without Create.
    void Destroy();

    // Records the nearest sample of each native pixel, from DS pixel (left, top) of color on; color stays in COLOR_ATTACHMENT_OPTIMAL.
    void Record(const VkFrame& frame, VkImage color, int left, int top, int scale);

    // Renderer3D::GetLine, owned here and never null; line 0 waits for the last frame recorded, but not after a failure, which keeps the picture before.
    u32* GetLine(int line);

private:
    VulkanDevice* Device = nullptr;
    VulkanImage Native;
    VulkanBuffer Buffers[kVkFrames];
    // the frame Record had last, which outlives this; null before the first
    const VkFrame* Last = nullptr;
    u32 Framebuffer[256*192] {};
};

}

#endif
