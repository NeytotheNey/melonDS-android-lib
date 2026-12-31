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

// The Vulkan renderer's frames in flight: a command buffer, a fence and the buffers its draws read

#ifndef GPU3D_VULKAN_FRAMES_H
#define GPU3D_VULKAN_FRAMES_H

#include "GPU3D_Vulkan_Pipelines.h"
#include "GPU3D_Vulkan_Textures.h"
#include "GPU3D_Vulkan_Types.h"
#include "VulkanDevice.h"

namespace melonDS
{

struct VkFrame
{
    u32 Index = 0;  // below kVkFrames, also of the shared image it draws into
    VkCommandPool Pool = VK_NULL_HANDLE;
    VkCommandBuffer Cmd = VK_NULL_HANDLE;
    // signaled by the frame's submit, reset by the next Begin of the same frame
    VkFence Done = VK_NULL_HANDLE;
    // submitted, and Done not seen signaled yet
    bool Pending = false;
    VulkanBuffer Vertices;  // vertex binding 0, VkSceneVertex
    VulkanBuffer EdgeInfo;  // vertex binding 1, a u32 a vertex, location 4
    VulkanBuffer Indices;   // u16
    VulkanBuffer Edges;     // set 0 binding 3, VkSceneEdge
    VulkanBuffer Config;    // set 0 binding 0, VkSceneConfig
    // VkSet_Scene, written once by Create
    VkDescriptorSet Set = VK_NULL_HANDLE;
};

class VulkanFrames
{
public:
    VulkanFrames() = default;
    ~VulkanFrames() { Destroy(); }
    VulkanFrames(const VulkanFrames&) = delete;
    VulkanFrames& operator=(const VulkanFrames&) = delete;

    // The buffers have the scene's full capacities; false after Fail. All three outlive this.
    bool Create(VulkanDevice& device, VulkanPipelines& pipelines, const VulkanTextures& textures);
    // The GPU has to be done with them (WaitAll); nothing without Create.
    void Destroy();
    // After each VulkanTextures::CreateUpscaled and DestroyUpscaled, the same.
    void UseUpscaled(const VulkanTextures& textures);

    // The other frame than the last, once its last submit is done (WaitFence), with its command buffer begun; null after Fail.
    VkFrame* Begin();
    // Copies the scene's valid vertices, edge info, edges, indices and config into the frame's buffers.
    void Upload(VkFrame& frame, const VkScene& scene);
    // Ends and submits the command buffer; false after Fail. The waits, at the color attachment stage, and the signals can be null.
    bool Submit(VkFrame& frame, VkSemaphore wait, VkSemaphore signal, VkSemaphore depthWait = VK_NULL_HANDLE, VkSemaphore depthSignal = VK_NULL_HANDLE);
    // Waits for every submit (WaitFence); false after Fail.
    bool WaitAll();

    VkFrame Frames[kVkFrames];

private:
    VulkanDevice* Device = nullptr;
    // the next Begin's
    u32 Next = 0;
};

}

#endif
