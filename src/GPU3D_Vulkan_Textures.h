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

// Texture and palette memory, and the texel heap, as images the Vulkan renderer's shaders read

#ifndef GPU3D_VULKAN_TEXTURES_H
#define GPU3D_VULKAN_TEXTURES_H

#include <vector>

#include "GPU3D_Vulkan_TexUpscale.h"
#include "GPU3D_Vulkan_TexelHeap.h"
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

    // Records the upload of what the heap decoded for this frame, after its Upload.
    void UploadHeap(VkCommandBuffer cmd, u32 frame, const VkTexelHeap& heap);

    // The image of the upscaled textures and its staging, about 100 MB; false after Fail.
    bool CreateUpscaled();
    // The GPU has to be done with them; nothing without CreateUpscaled.
    void DestroyUpscaled();
    // Records the upload of what was upscaled for this frame, after its Upload.
    void UploadUpscaled(VkCommandBuffer cmd, u32 frame, const VkUpscaledTextures& textures);

    // R8_UINT 1024 x 512, a byte of texture memory a texel, SHADER_READ_ONLY_OPTIMAL
    VulkanImage Memory;
    // A1R5G5B5 1024 x 48, a palette word a texel, its view swaps red and blue to match the DS, SHADER_READ_ONLY_OPTIMAL
    VulkanImage Palette;
    // VkTexelHeap's Records (R8G8B8A8_UINT) and Colors (as Palette), SHADER_READ_ONLY_OPTIMAL from the first Upload on
    VulkanImage HeapRecords, HeapColors;
    // VkUpscaledTextures' texels, R8G8B8A8_UINT, SHADER_READ_ONLY_OPTIMAL from the first UploadUpscaled on; empty without CreateUpscaled
    VulkanImage Upscaled;

private:
    VulkanDevice* Device = nullptr;
    // the texture rows' part first, then the palette's and the heap's two
    VulkanBuffer Staging[kVkFrames];
    VulkanBuffer UpscaledStaging[kVkFrames];
    // no upload recorded yet, so the images' layouts are undefined
    bool Fresh = true;
    bool UpscaledFresh = true;
    // kept for its memory
    std::vector<VkBufferImageCopy> HeapCopies, UpscaledCopies;
};

}

#endif
