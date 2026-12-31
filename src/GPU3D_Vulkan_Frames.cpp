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

// Command buffers, fences and the geometry upload

#include "GPU3D_Vulkan_Frames.h"

#include <iterator>

namespace melonDS
{

namespace
{

bool MakeCommands(VulkanDevice& device, VkFrame& frame)
{
    const VulkanApi& vk = device.Vk;
    const VkCommandPoolCreateInfo poolInfo {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        device.QueueFamily};
    VkCommandPool pool = VK_NULL_HANDLE;
    if (!device.Check(vk.vkCreateCommandPool(device.Device, &poolInfo, nullptr, &pool), "vkCreateCommandPool"))
        return false;
    frame.Pool = pool;

    const VkCommandBufferAllocateInfo cmdInfo {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    if (!device.Check(vk.vkAllocateCommandBuffers(device.Device, &cmdInfo, &frame.Cmd), "vkAllocateCommandBuffers"))
        return false;

    const VkFenceCreateInfo fenceInfo {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    if (!device.Check(vk.vkCreateFence(device.Device, &fenceInfo, nullptr, &fence), "vkCreateFence"))
        return false;
    frame.Done = fence;
    return true;
}

bool MakeBuffers(VulkanDevice& device, VkFrame& frame)
{
    constexpr auto kind = VulkanDevice::BufferKind::Upload;
    return device.CreateBuffer(frame.Vertices, sizeof(VkScene::Vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, kind)
        && device.CreateBuffer(frame.EdgeInfo, sizeof(VkScene::EdgeInfo), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, kind)
        && device.CreateBuffer(frame.Indices, sizeof(VkScene::Indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, kind)
        && device.CreateBuffer(frame.Edges, sizeof(VkScene::Edges), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kind)
        && device.CreateBuffer(frame.Config, sizeof(VkSceneConfig), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, kind);
}

bool MakeSet(VulkanDevice& device, VulkanPipelines& pipelines, const VulkanTextures& textures, VkFrame& frame)
{
    frame.Set = pipelines.AllocateSet(VkSet_Scene);
    if (!frame.Set)
        return false;
    const VkDescriptorBufferInfo config {frame.Config.Buffer, 0, VK_WHOLE_SIZE}, edges {frame.Edges.Buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorImageInfo memory {VK_NULL_HANDLE, textures.Memory.View, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo palette {VK_NULL_HANDLE, textures.Palette.View, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo records {VK_NULL_HANDLE, textures.HeapRecords.View, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo colors {VK_NULL_HANDLE, textures.HeapColors.View, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    constexpr VkStructureType type = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    const VkWriteDescriptorSet writes[] =
    {
        {type, nullptr, frame.Set, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &config, nullptr},
        {type, nullptr, frame.Set, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &memory, nullptr, nullptr},
        {type, nullptr, frame.Set, 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &palette, nullptr, nullptr},
        {type, nullptr, frame.Set, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &edges, nullptr},
        {type, nullptr, frame.Set, 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &records, nullptr, nullptr},
        {type, nullptr, frame.Set, 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &colors, nullptr, nullptr},
        // until UseUpscaled, as a set needs an image there
        {type, nullptr, frame.Set, 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &records, nullptr, nullptr},
    };
    device.Vk.vkUpdateDescriptorSets(device.Device, std::size(writes), writes, 0, nullptr);
    return true;
}

}

bool VulkanFrames::Create(VulkanDevice& device, VulkanPipelines& pipelines, const VulkanTextures& textures)
{
    Device = &device;
    for (u32 i = 0; i < kVkFrames; i++)
    {
        VkFrame& frame = Frames[i];
        frame.Index = i;
        if (!MakeCommands(device, frame) || !MakeBuffers(device, frame) || !MakeSet(device, pipelines, textures, frame))
        {
            Destroy();
            return false;
        }
    }
    return true;
}

void VulkanFrames::UseUpscaled(const VulkanTextures& textures)
{
    const VkImageView view = textures.Upscaled.View ? textures.Upscaled.View : textures.HeapRecords.View;
    const VkDescriptorImageInfo image {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (const VkFrame& frame : Frames)
    {
        const VkWriteDescriptorSet write {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.Set, 6, 0, 1,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &image, nullptr, nullptr};
        Device->Vk.vkUpdateDescriptorSets(Device->Device, 1, &write, 0, nullptr);
    }
}

void VulkanFrames::Destroy()
{
    if (!Device)
        return;
    for (VkFrame& frame : Frames)
    {
        for (VulkanBuffer* buffer : {&frame.Vertices, &frame.EdgeInfo, &frame.Indices, &frame.Edges, &frame.Config})
            Device->DestroyBuffer(*buffer);
        if (Device->CanDestroy())
        {
            Device->Vk.vkDestroyFence(Device->Device, frame.Done, nullptr);
            // with its command buffer; the set goes with VulkanPipelines
            Device->Vk.vkDestroyCommandPool(Device->Device, frame.Pool, nullptr);
        }
        frame = {};
    }
    Device = nullptr;
    Next = 0;
}

VkFrame* VulkanFrames::Begin()
{
    if (!Device || Device->HasFailed())
        return nullptr;
    VkFrame& frame = Frames[Next];
    if (frame.Pending && !Device->WaitFence(frame.Done, "the wait for the render before the last"))
        return nullptr;
    frame.Pending = false;

    const VulkanApi& vk = Device->Vk;
    const VkCommandBufferBeginInfo begin {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    const bool ok = Device->Check(vk.vkResetFences(Device->Device, 1, &frame.Done), "vkResetFences")
        && Device->Check(vk.vkResetCommandPool(Device->Device, frame.Pool, 0), "vkResetCommandPool")
        && Device->Check(vk.vkBeginCommandBuffer(frame.Cmd, &begin), "vkBeginCommandBuffer");
    return ok ? &frame : nullptr;
}

void VulkanFrames::Upload(VkFrame& frame, const VkScene& scene)
{
    memcpy(frame.Vertices.Mapped, scene.Vertices, scene.NumVertices * sizeof(VkSceneVertex));
    if (scene.EdgeMark)
        memcpy(frame.EdgeInfo.Mapped, scene.EdgeInfo, scene.NumVertices * sizeof(u32));
    memcpy(frame.Edges.Mapped, scene.Edges, scene.NumEdges * sizeof(VkSceneEdge));
    memcpy(frame.Indices.Mapped, scene.Indices, scene.NumIndices * sizeof(u16));
    memcpy(frame.Config.Mapped, &scene.Config, sizeof(VkSceneConfig));
}

bool VulkanFrames::Submit(VkFrame& frame, VkSemaphore wait, VkSemaphore signal, VkSemaphore depthWait, VkSemaphore depthSignal)
{
    if (!Device->Check(Device->Vk.vkEndCommandBuffer(frame.Cmd), "vkEndCommandBuffer"))
        return false;
    VkSemaphore waits[2], signals[2];
    u32 numWaits = 0, numSignals = 0;
    for (const VkSemaphore semaphore : {wait, depthWait})
        if (semaphore)
            waits[numWaits++] = semaphore;
    for (const VkSemaphore semaphore : {signal, depthSignal})
        if (semaphore)
            signals[numSignals++] = semaphore;
    constexpr VkPipelineStageFlags waitStages[] = {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT};
    const VkSubmitInfo submit {VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, numWaits, waits, waitStages, 1, &frame.Cmd, numSignals, signals};
    if (!Device->Check(Device->Vk.vkQueueSubmit(Device->Queue, 1, &submit, frame.Done), "vkQueueSubmit"))
        return false;
    frame.Pending = true;
    // only here, as a frame that was begun but not submitted leaves the last picture in the other's image
    Next = (frame.Index + 1) % kVkFrames;
    return true;
}

bool VulkanFrames::WaitAll()
{
    bool ok = true;
    for (VkFrame& frame : Frames)
    {
        if (!frame.Pending)
            continue;
        // after a timeout nothing is destroyed anymore, so more waiting would only hold up the emulator
        ok = Device->CanDestroy() && Device->WaitFence(frame.Done, "the wait for all renders") && ok;
        // a lost device doesn't use anything either
        frame.Pending = !Device->CanDestroy();
    }
    return ok;
}

}
