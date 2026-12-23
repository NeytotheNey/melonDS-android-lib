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

// Takes a texel of each render for each of the DS's own pixels and hands display capture its lines

#include "GPU3D_Vulkan_Readback.h"
#include "shaders_vk/Readback.comp.h"

namespace melonDS
{

namespace
{

// the shader's group size is kGroup by kGroup
constexpr u32 kWidth = 256, kHeight = 192, kGroup = 8;

// Readback.comp's push constants
struct Push
{
    s32 First[2];
    s32 Scale;
};

template <class Handle>
bool Made(VulkanDevice& device, VkResult result, Handle& handle, const char* where)
{
    if (device.Check(result, where))
        return true;
    handle = VK_NULL_HANDLE;
    return false;
}

}

bool VulkanReadback::MakePipeline()
{
    const VulkanApi& vk = Device->Vk;
    const VkDescriptorSetLayoutBinding bindings[] {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    const VkDescriptorSetLayoutCreateInfo setInfo {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bindings};
    if (!Made(*Device, vk.vkCreateDescriptorSetLayout(Device->Device, &setInfo, nullptr, &SetLayout), SetLayout, "the readback's set layout"))
        return false;
    const VkPushConstantRange push {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    const VkPipelineLayoutCreateInfo layoutInfo {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &SetLayout, 1, &push};
    if (!Made(*Device, vk.vkCreatePipelineLayout(Device->Device, &layoutInfo, nullptr, &Layout), Layout, "the readback's pipeline layout"))
        return false;

    const VkShaderModuleCreateInfo shaderInfo {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(kReadbackComp), kReadbackComp};
    VkShaderModule shader = VK_NULL_HANDLE;
    if (!Made(*Device, vk.vkCreateShaderModule(Device->Device, &shaderInfo, nullptr, &shader), shader, "the readback's shader"))
        return false;
    const VkComputePipelineCreateInfo info {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, shader, "main"}, Layout};
    const VkResult result = vk.vkCreateComputePipelines(Device->Device, VK_NULL_HANDLE, 1, &info, nullptr, &Pipeline);
    vk.vkDestroyShaderModule(Device->Device, shader, nullptr);
    if (result == VK_SUCCESS)
        return true;
    Pipeline = VK_NULL_HANDLE;
    return Device->Fail(VulkanError::Pipeline, "the readback's pipeline", result);
}

bool VulkanReadback::MakeSets()
{
    const VulkanApi& vk = Device->Vk;
    const VkDescriptorPoolSize sizes[] {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kVkFrames}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kVkFrames}};
    const VkDescriptorPoolCreateInfo poolInfo {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, kVkFrames, 2, sizes};
    if (!Made(*Device, vk.vkCreateDescriptorPool(Device->Device, &poolInfo, nullptr, &Pool), Pool, "the readback's descriptor pool"))
        return false;
    for (u32 i = 0; i < kVkFrames; i++)
    {
        const VkDescriptorSetAllocateInfo info {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, Pool, 1, &SetLayout};
        if (!Made(*Device, vk.vkAllocateDescriptorSets(Device->Device, &info, &Sets[i]), Sets[i], "the readback's descriptor sets"))
            return false;
        const VkDescriptorBufferInfo buffer {Buffers[i].Buffer, 0, VK_WHOLE_SIZE};
        const VkWriteDescriptorSet write {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, Sets[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            nullptr, &buffer};
        vk.vkUpdateDescriptorSets(Device->Device, 1, &write, 0, nullptr);
    }
    return true;
}

bool VulkanReadback::Create(VulkanDevice& device)
{
    Device = &device;
    bool ok = true;
    for (VulkanBuffer& buffer : Buffers)
        ok = ok && device.CreateBuffer(buffer, sizeof(Framebuffer), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VulkanDevice::BufferKind::Readback);
    return ok && MakePipeline() && MakeSets();
}

void VulkanReadback::Destroy()
{
    Last = nullptr;
    if (!Device)
        return;
    if (Device->CanDestroy())
    {
        const VulkanApi& vk = Device->Vk;
        // with its sets
        vk.vkDestroyDescriptorPool(Device->Device, Pool, nullptr);
        vk.vkDestroyPipeline(Device->Device, Pipeline, nullptr);
        vk.vkDestroyPipelineLayout(Device->Device, Layout, nullptr);
        vk.vkDestroyDescriptorSetLayout(Device->Device, SetLayout, nullptr);
    }
    Pool = VK_NULL_HANDLE;
    Pipeline = VK_NULL_HANDLE;
    Layout = VK_NULL_HANDLE;
    SetLayout = VK_NULL_HANDLE;
    for (VulkanBuffer& buffer : Buffers)
        Device->DestroyBuffer(buffer);
    Device = nullptr;
}

void VulkanReadback::Record(const VkFrame& frame, VkImage color, VkImageView view, int left, int top, int scale)
{
    const VulkanApi& vk = Device->Vk;
    const VkDescriptorImageInfo image {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkWriteDescriptorSet write {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, Sets[frame.Index], 0, 0, 1,
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &image};
    vk.vkUpdateDescriptorSets(Device->Device, 1, &write, 0, nullptr);

    constexpr VkPipelineStageFlags drawing = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, computing = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkImageMemoryBarrier barrier {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        color, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vk.vkCmdPipelineBarrier(frame.Cmd, drawing, computing, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    // the texel OpenGL's nearest blit takes; vkCmdBlitImage doesn't always, as at even scales it samples between two
    const Push push {{left * scale + scale / 2, top * scale + scale / 2}, scale};
    vk.vkCmdBindPipeline(frame.Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, Pipeline);
    vk.vkCmdBindDescriptorSets(frame.Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, Layout, 0, 1, &Sets[frame.Index], 0, nullptr);
    vk.vkCmdPushConstants(frame.Cmd, Layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vk.vkCmdDispatch(frame.Cmd, kWidth / kGroup, kHeight / kGroup, 1);

    barrier.srcAccessMask = 0;
    barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    vk.vkCmdPipelineBarrier(frame.Cmd, computing, drawing, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    const VkMemoryBarrier toCpu {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vk.vkCmdPipelineBarrier(frame.Cmd, computing, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &toCpu, 0, nullptr, 0, nullptr);
    Last = &frame;
}

u32* VulkanReadback::GetLine(int line)
{
    // after a failure the submit may never have come, so its fence isn't waited for
    if (line == 0 && Last && !Device->HasFailed() && Device->WaitFence(Last->Done, "the readback's render")
        && Device->InvalidateBuffer(Buffers[Last->Index]))
        memcpy(Framebuffer, Buffers[Last->Index].Mapped, sizeof(Framebuffer));
    return &Framebuffer[kWidth * line];
}

}
