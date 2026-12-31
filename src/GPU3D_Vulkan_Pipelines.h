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

// The Vulkan renderer's pipelines, with the layouts and render passes they share

#ifndef GPU3D_VULKAN_PIPELINES_H
#define GPU3D_VULKAN_PIPELINES_H

#include <memory>
#include <string>

#include "GPU3D_Vulkan_Types.h"
#include "VulkanDevice.h"

namespace melonDS
{

// The attribute target's, whose channels are VkAttrMask's.
constexpr VkFormat kVkAttrFormat = VK_FORMAT_R8G8B8A8_UNORM;

// The descriptor sets of Layout; every shader has the same ones, see shaders_vk/Common.glsl.
enum VkSet : u32
{
    // 0 config (uniform buffer), 1 TexMem and 2 TexPalMem (combined image samplers), 3 edges (storage buffer), 4 and 5 the texel heap (as 1), 6 the upscaled textures (as 1)
    VkSet_Scene,
    // 0 depth and 1 attributes (combined image samplers), for the final pass and the depth resolve
    VkSet_Final,
    VkSet_Count,
};

enum class VkDepthStep { More, Ready, Failed };

class VulkanPipelines
{
public:
    VulkanPipelines();
    ~VulkanPipelines();
    VulkanPipelines(const VulkanPipelines&) = delete;
    VulkanPipelines& operator=(const VulkanPipelines&) = delete;

    // Makes all but the pipelines and what CreateDepth makes; cachePath is the saved pipeline cache, empty for none; false after Fail. device outlives this.
    bool Create(VulkanDevice& device, const std::string& cachePath);
    // Saves the cache if it grew and destroys everything, which the GPU has to be done with; nothing without Create.
    void Destroy();

    // The key's pipeline, made at its first use, which can take some ms; owned here, null after Fail.
    VkPipeline Get(VkPipelineKey key);

    // Whether the likely pipelines still have to be made, and one step of it with the steps done and their number.
    // Always false after a failure, as the frontend loops on it.
    [[nodiscard]] bool NeedsCompile() const noexcept;
    void CompileStep(int& current, int& count);
    // Called once a frame until Ready: two passes, then a thread makes the pipelines only frames with depth need, the resolve's, sun shadows' and likely tagged.
    VkDepthStep CreateDepth();
    // Writes the cache file if pipelines were made since the last time and it grew; a few ms.
    void Save();

    // A set of SetLayouts[set] for the caller to write, freed by Destroy; null after Fail; there is room for 8 in all.
    VkDescriptorSet AllocateSet(VkSet set);

    // Made by Create, or DepthResolvePass and SunPass by CreateDepth, only read after it.
    VkDescriptorSetLayout SetLayouts[VkSet_Count] {};
    // both sets, and VkPush for the vertex and fragment stages
    VkPipelineLayout Layout = VK_NULL_HANDLE;
    // nearest and clamped, in every combined image sampler of the layouts as an immutable sampler
    VkSampler NearestSampler = VK_NULL_HANDLE;

    // The passes carry every external dependency, also between two frames in flight; both scene passes have the same, so pipelines fit both.

    // 0 color (in COLOR_ATTACHMENT_OPTIMAL before and after), 1 attributes, 2 depth and stencil; clears all three and only keeps color.
    VkRenderPass ScenePass = VK_NULL_HANDLE;
    // Keeps the others too, for fragment shaders: attributes in SHADER_READ_ONLY_OPTIMAL, depth in DEPTH_STENCIL_READ_ONLY_OPTIMAL.
    VkRenderPass SceneKeepPass = VK_NULL_HANDLE;
    // Attachment 0 color, loaded and stored in COLOR_ATTACHMENT_OPTIMAL.
    VkRenderPass FinalPass = VK_NULL_HANDLE;
    // The same for the depth resolve's image, whose content from before isn't loaded.
    VkRenderPass DepthResolvePass = VK_NULL_HANDLE;
    // For VkPipelineKey::Sun: attachment 0 attributes, at color location 1, and 1 depth, which it only tests; both in SceneKeepPass's last
    // layouts before and after.
    VkRenderPass SunPass = VK_NULL_HANDLE;

private:
    // Get's part that any thread can do: it changes nothing here and doesn't Fail.
    VkResult Make(VkPipelineKey key, VkPipeline& pipeline) const;
    bool StartDepth();
    // Waits for the thread, if there is one, and takes over its pipelines; its result stays in the worker.
    void JoinDepth();

    struct State;
    std::unique_ptr<State> S;
};

}

#endif
