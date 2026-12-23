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

namespace
{

// both images are 1024 texels wide, so a row is 1 KB of texture memory or 2 KB of palettes
constexpr u32 kWidth = 1024;
constexpr u32 kTextureRows = 512, kPaletteRows = 48;
constexpr u32 kTextureSize = kTextureRows * kWidth, kPaletteSize = kPaletteRows * kWidth * 2;
// what a bit of VkTextureDirty stands for
constexpr u32 kChunkSize = 512;

// Copies the rows with a changed chunk, or all, into staging from byte base on and lists each run of them; returns the number of runs.
template <u32 Size>
u32 StageRows(const NonStupidBitField<Size>& dirty, bool all, const u8* memory, u32 rowSize, u32 rows, const VulkanBuffer& staging, u32 base,
              VkBufferImageCopy* runs)
{
    const auto changed = [&](u32 row)
    {
        bool any = all;
        for (u32 offset = 0; offset < rowSize && !any; offset += kChunkSize)
            any = dirty[(row * rowSize + offset) / kChunkSize];
        return any;
    };

    u32 numRuns = 0;
    for (u32 row = 0; row < rows; row++)
    {
        const u32 start = row;
        while (row < rows && changed(row))
            row++;
        if (row == start)
            continue;
        const u32 offset = start * rowSize;
        memcpy((u8*)staging.Mapped + base + offset, memory + offset, (row - start) * rowSize);
        runs[numRuns++] = {base + offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, (s32)start, 0}, {kWidth, row - start, 1}};
    }
    return numRuns;
}

}

bool VulkanTextures::Create(VulkanDevice& device)
{
    Device = &device;
    Fresh = true;
    constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    // the format has blue in the DS's red bits
    constexpr VkComponentMapping swapped {VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_A};
    bool ok = device.CreateImage(Memory, kWidth, kTextureRows, VK_FORMAT_R8_UINT, usage, VK_IMAGE_ASPECT_COLOR_BIT)
        && device.CreateImage(Palette, kWidth, kPaletteRows, VK_FORMAT_A1R5G5B5_UNORM_PACK16, usage, VK_IMAGE_ASPECT_COLOR_BIT, swapped);
    for (VulkanBuffer& staging : Staging)
        ok = ok && device.CreateBuffer(staging, kTextureSize + kPaletteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VulkanDevice::BufferKind::Upload);
    return ok;
}

void VulkanTextures::Destroy()
{
    if (!Device)
        return;
    Device->DestroyImage(Memory);
    Device->DestroyImage(Palette);
    for (VulkanBuffer& staging : Staging)
        Device->DestroyBuffer(staging);
    Device = nullptr;
}

void VulkanTextures::Upload(VkCommandBuffer cmd, u32 frame, const u8* texture, const u8* palette, const VkTextureDirty& dirty)
{
    const VulkanBuffer& staging = Staging[frame];
    VkBufferImageCopy textureRuns[kTextureRows / 2], paletteRuns[kPaletteRows / 2];
    struct { VkImage Image; const VkBufferImageCopy* Runs; u32 NumRuns; } uploads[] {{Memory.Image, textureRuns, 0}, {Palette.Image, paletteRuns, 0}};
    if (Fresh || dirty.TextureChanged)
        uploads[0].NumRuns = StageRows(dirty.Texture, Fresh, texture, kWidth, kTextureRows, staging, 0, textureRuns);
    if (Fresh || dirty.PaletteChanged)
        uploads[1].NumRuns = StageRows(dirty.Palette, Fresh, palette, kWidth * 2, kPaletteRows, staging, kTextureSize, paletteRuns);

    // only fragment shaders read the images, so the first barrier waits for the earlier frames' and the second holds back this one's
    u32 numBarriers = 0;
    VkImageMemoryBarrier before[2], after[2];
    for (const auto& upload : uploads)
    {
        if (!upload.NumRuns)
            continue;
        before[numBarriers] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
            Fresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, upload.Image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        after[numBarriers++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, upload.Image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    }
    Fresh = false;
    if (!numBarriers)
        return;

    const VulkanApi& vk = Device->Vk;
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, numBarriers, before);
    for (const auto& upload : uploads)
        if (upload.NumRuns)
            vk.vkCmdCopyBufferToImage(cmd, staging.Buffer, upload.Image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, upload.NumRuns, upload.Runs);
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, numBarriers, after);
}

}
