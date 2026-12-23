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

// Scales each render down to the DS's own pixels and hands display capture its lines

#include "GPU3D_Vulkan_Readback.h"

namespace melonDS
{

namespace
{

constexpr int kWidth = 256, kHeight = 192;

VkImageMemoryBarrier Barrier(VkImage image, VkAccessFlags from, VkAccessFlags to, VkImageLayout before, VkImageLayout after)
{
    return {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, from, to, before, after, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
}

}

bool VulkanReadback::Create(VulkanDevice& device)
{
    Device = &device;
    // sampled only because an image with a view needs such a usage
    bool ok = device.CreateImage(Native, kWidth, kHeight, kVkColorFormat,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    for (VulkanBuffer& buffer : Buffers)
        ok = ok && device.CreateBuffer(buffer, sizeof(Framebuffer), VK_BUFFER_USAGE_TRANSFER_DST_BIT, VulkanDevice::BufferKind::Readback);
    return ok;
}

void VulkanReadback::Destroy()
{
    Last = nullptr;
    if (!Device)
        return;
    Device->DestroyImage(Native);
    for (VulkanBuffer& buffer : Buffers)
        Device->DestroyBuffer(buffer);
    Device = nullptr;
}

void VulkanReadback::Record(const VkFrame& frame, VkImage color, int left, int top, int scale)
{
    const VulkanApi& vk = Device->Vk;
    constexpr VkImageLayout drawn = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, source = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        target = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    constexpr VkImageSubresourceLayers layer {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};

    // the frame before may still copy from Native
    const VkImageMemoryBarrier before[] {
        Barrier(color, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, drawn, source),
        Barrier(Native.Image, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, target)};
    vk.vkCmdPipelineBarrier(frame.Cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, before);
    const int x = left * scale, y = top * scale;
    const VkImageBlit blit {layer, {{x, y, 0}, {x + kWidth * scale, y + kHeight * scale, 1}}, layer, {{0, 0, 0}, {kWidth, kHeight, 1}}};
    vk.vkCmdBlitImage(frame.Cmd, color, source, Native.Image, target, 1, &blit, VK_FILTER_NEAREST);

    const VkImageMemoryBarrier between[] {
        Barrier(color, 0, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, source, drawn),
        Barrier(Native.Image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, target, source)};
    vk.vkCmdPipelineBarrier(frame.Cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, between);
    const VkBuffer buffer = Buffers[frame.Index].Buffer;
    const VkBufferImageCopy copy {0, 0, 0, layer, {}, {kWidth, kHeight, 1}};
    vk.vkCmdCopyImageToBuffer(frame.Cmd, Native.Image, source, buffer, 1, &copy);
    const VkMemoryBarrier toCpu {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vk.vkCmdPipelineBarrier(frame.Cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &toCpu, 0, nullptr, 0, nullptr);
    Last = &frame;
}

u32* VulkanReadback::GetLine(int line)
{
    // after a failure the submit may never have come, so its fence isn't waited for
    if (line == 0 && Last && !Device->HasFailed() && Device->WaitFence(Last->Done, "the readback's render")
        && Device->InvalidateBuffer(Buffers[Last->Index]))
    {
        // all lines at once, so a picture kept after a failure isn't converted twice; red and blue are swapped in the image
        const u32* pixels = (const u32*)Buffers[Last->Index].Mapped;
        for (int i = 0; i < kWidth * kHeight; i++)
        {
            const u32 rgb = (pixels[i] & 0xFC) << 16 | (pixels[i] & 0xFC00) | (pixels[i] & 0xFC0000) >> 16;
            Framebuffer[i] = rgb >> 2 | (pixels[i] & 0xF8000000) >> 3;
        }
    }
    return &Framebuffer[kWidth * line];
}

}
