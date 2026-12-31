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
constexpr u32 kRecordsStart = kTextureSize + kPaletteSize, kColorsStart = kRecordsStart + VkTexelHeap::kFrameTexels * sizeof(u32);
constexpr u32 kStagingSize = kColorsStart + VkTexelHeap::kFrameTexels * sizeof(u16);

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

// Copies what the heap decoded into staging from byte base on and lists the rectangles.
template <class Texel>
void StageTexels(const VkTexelHeap::Decoded<Texel>& decoded, const VulkanBuffer& staging, u32 base, std::vector<VkBufferImageCopy>& copies)
{
    memcpy((u8*)staging.Mapped + base, decoded.Texels.get(), decoded.NumTexels * sizeof(Texel));
    for (const VkTexelHeap::Rect& rect : decoded.Rects)
        copies.push_back({base + rect.First * sizeof(Texel), 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {(s32)rect.X, (s32)rect.Y, 0},
            {rect.Width, rect.Height, 1}});
}

VkImageMemoryBarrier Barrier(VkImage image, VkAccessFlags fromAccess, VkImageLayout from, VkAccessFlags toAccess, VkImageLayout to)
{
    return {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, fromAccess, toAccess, from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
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
        && device.CreateImage(Palette, kWidth, kPaletteRows, VK_FORMAT_A1R5G5B5_UNORM_PACK16, usage, VK_IMAGE_ASPECT_COLOR_BIT, swapped)
        && device.CreateImage(HeapRecords, VkTexelHeap::kWidth, VkTexelHeap::kRows, VK_FORMAT_R8G8B8A8_UINT, usage, VK_IMAGE_ASPECT_COLOR_BIT)
        && device.CreateImage(HeapColors, VkTexelHeap::kWidth, VkTexelHeap::kRows, VK_FORMAT_A1R5G5B5_UNORM_PACK16, usage, VK_IMAGE_ASPECT_COLOR_BIT, swapped);
    for (VulkanBuffer& staging : Staging)
        ok = ok && device.CreateBuffer(staging, kStagingSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VulkanDevice::BufferKind::Upload);
    return ok;
}

void VulkanTextures::Destroy()
{
    if (!Device)
        return;
    Device->DestroyImage(Memory);
    Device->DestroyImage(Palette);
    Device->DestroyImage(HeapRecords);
    Device->DestroyImage(HeapColors);
    DestroyUpscaled();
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
    VkImageMemoryBarrier before[2], after[4];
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
    if (!numBarriers)
        return;
    u32 numAfter = numBarriers;
    // the shaders can read the heap before it has anything
    if (Fresh)
        for (const VulkanImage* image : {&HeapRecords, &HeapColors})
            after[numAfter++] = Barrier(image->Image, 0, VK_IMAGE_LAYOUT_UNDEFINED, VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    Fresh = false;

    const VulkanApi& vk = Device->Vk;
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, numBarriers, before);
    for (const auto& upload : uploads)
        if (upload.NumRuns)
            vk.vkCmdCopyBufferToImage(cmd, staging.Buffer, upload.Image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, upload.NumRuns, upload.Runs);
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, numAfter, after);
}

void VulkanTextures::UploadHeap(VkCommandBuffer cmd, u32 frame, const VkTexelHeap& heap)
{
    const VulkanBuffer& staging = Staging[frame];
    HeapCopies.clear();
    StageTexels(heap.Records, staging, kRecordsStart, HeapCopies);
    const u32 numRecords = (u32)HeapCopies.size();
    StageTexels(heap.Colors, staging, kColorsStart, HeapCopies);
    const u32 numColors = (u32)HeapCopies.size() - numRecords;

    const VulkanApi& vk = Device->Vk;
    const struct { VkImage Image; const VkBufferImageCopy* Copies; u32 NumCopies; } uploads[]
        {{HeapRecords.Image, HeapCopies.data(), numRecords}, {HeapColors.Image, HeapCopies.data() + numRecords, numColors}};
    for (const auto& upload : uploads)
    {
        if (!upload.NumCopies)
            continue;
        constexpr VkImageLayout reading = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, writing = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        const VkImageMemoryBarrier before = Barrier(upload.Image, 0, reading, VK_ACCESS_TRANSFER_WRITE_BIT, writing);
        const VkImageMemoryBarrier after = Barrier(upload.Image, VK_ACCESS_TRANSFER_WRITE_BIT, writing, VK_ACCESS_SHADER_READ_BIT, reading);
        vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &before);
        vk.vkCmdCopyBufferToImage(cmd, staging.Buffer, upload.Image, writing, upload.NumCopies, upload.Copies);
        vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &after);
    }
}

bool VulkanTextures::CreateUpscaled()
{
    UpscaledFresh = true;
    bool ok = Device->CreateImage(Upscaled, VkUpscaledTextures::kWidth, VkUpscaledTextures::kRows, VK_FORMAT_R8G8B8A8_UINT,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    for (VulkanBuffer& staging : UpscaledStaging)
        ok = ok && Device->CreateBuffer(staging, VkUpscaledTextures::kFrameBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VulkanDevice::BufferKind::Upload);
    return ok;
}

void VulkanTextures::DestroyUpscaled()
{
    Device->DestroyImage(Upscaled);
    for (VulkanBuffer& staging : UpscaledStaging)
        Device->DestroyBuffer(staging);
}

void VulkanTextures::UploadUpscaled(VkCommandBuffer cmd, u32 frame, const VkUpscaledTextures& textures)
{
    if (textures.Loads.empty() && !UpscaledFresh)
        return;
    constexpr u32 tile = VkUpscaledTextures::kTile, tilesAcross = VkUpscaledTextures::kWidth / tile;
    UpscaledCopies.clear();
    VkDeviceSize offset = 0;
    for (const VkUpscaledTextures::Load& load : textures.Loads)
    {
        const size_t bytes = load.Texels->size() * sizeof(u32);
        memcpy((u8*)UpscaledStaging[frame].Mapped + offset, load.Texels->data(), bytes);
        // a texture's row of tiles never goes over the image's edge, as its first tile is a multiple of their number
        for (u32 y = 0; y < load.Height; y += tile)
        {
            const u32 first = load.FirstTile + y / tile * (load.Width / tile);
            UpscaledCopies.push_back({offset + y * load.Width * sizeof(u32), 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                {(s32)(first % tilesAcross * tile), (s32)(first / tilesAcross * tile), 0}, {load.Width, tile, 1}});
        }
        offset += bytes;
    }

    constexpr VkImageLayout reading = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, writing = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    // the frame in flight can still read tiles that are written here, so the first barrier waits for its fragment shaders
    const VkImageMemoryBarrier before = Barrier(Upscaled.Image, 0, UpscaledFresh ? VK_IMAGE_LAYOUT_UNDEFINED : reading, VK_ACCESS_TRANSFER_WRITE_BIT, writing);
    const VkImageMemoryBarrier after = Barrier(Upscaled.Image, VK_ACCESS_TRANSFER_WRITE_BIT, writing, VK_ACCESS_SHADER_READ_BIT, reading);
    UpscaledFresh = false;
    const VulkanApi& vk = Device->Vk;
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &before);
    if (!UpscaledCopies.empty())
        vk.vkCmdCopyBufferToImage(cmd, UpscaledStaging[frame].Buffer, Upscaled.Image, writing, (u32)UpscaledCopies.size(), UpscaledCopies.data());
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &after);
}

}
