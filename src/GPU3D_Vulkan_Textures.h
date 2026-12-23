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

// Texture and palette memory as two images the Vulkan renderer's shaders read

#ifndef GPU3D_VULKAN_TEXTURES_H
#define GPU3D_VULKAN_TEXTURES_H

#include "GPU3D_Vulkan_Types.h"
#include "VulkanDevice.h"

namespace melonDS
{

class VulkanTextures
{
public:
    VulkanTextures() = default;
    ~VulkanTextures() { Destroy(); }
    VulkanTextures(const VulkanTextures&) = delete;
    VulkanTextures& operator=(const VulkanTextures&) = delete;

    // The images and a staging buffer per frame; false after Fail. device outlives this.
    bool Create(VulkanDevice& device);
    // The GPU has to be done with them; nothing without Create.
    void Destroy();

    // Copies the changed rows of GPU::VRAMFlat_Texture and VRAMFlat_TexPal and records their upload, outside a render pass.
    void Upload(VkCommandBuffer cmd, u32 frame, const u8* texture, const u8* palette, const VkTextureDirty& dirty);

    // R8_UINT 1024 x 512, a byte of texture memory a texel, SHADER_READ_ONLY_OPTIMAL
    VulkanImage Memory;
    // A1R5G5B5 1024 x 48, a palette word a texel, its view swaps red and blue to match the DS, SHADER_READ_ONLY_OPTIMAL
    VulkanImage Palette;

private:
    VulkanDevice* Device = nullptr;
    // the texture rows' part first, then the palette's
    VulkanBuffer Staging[kVkFrames];
    // no upload recorded yet, so the images' layouts are undefined
    bool Fresh = true;
};

}

#endif
