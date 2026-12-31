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

// Pipelines by key, with the saved pipeline cache

#include "GPU3D_Vulkan_Pipelines.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iterator>
#include <unordered_map>
#include <vector>

#include "GPU3D_Vulkan_DrawList.h"
#include "Platform.h"
#include "Utils.h"
#include "shaders_vk/ClearBitmap.frag.h"
#include "shaders_vk/DepthResolve.frag.h"
#include "shaders_vk/Edge.frag.h"
#include "shaders_vk/Fog.frag.h"
#include "shaders_vk/Quad.vert.h"
#include "shaders_vk/RenderW.frag.h"
#include "shaders_vk/RenderW.vert.h"
#include "shaders_vk/RenderWEdge.frag.h"
#include "shaders_vk/RenderWEdge.vert.h"
#include "shaders_vk/RenderZ.frag.h"
#include "shaders_vk/RenderZ.vert.h"
#include "shaders_vk/RenderZEdge.frag.h"
#include "shaders_vk/RenderZEdge.vert.h"
#include "shaders_vk/StencilClear.frag.h"
#include "xxhash/xxhash.h"

namespace melonDS
{

using Platform::Log;
using Platform::LogLevel;

namespace
{

constexpr u32 kMaxSets = 8;
// How many of the draw list's keys are made ahead: all that a wide set of games needed; one made late can cost a frame.
constexpr u32 kLikelyKeys = 146;

float MsSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// ---- the saved pipeline cache

constexpr u32 kCacheMagic = 0x4350564D;  // MVPC
constexpr u32 kCacheVersion = 1;
constexpr u64 kMaxCacheBytes = 32 << 20;

// In front of the driver's data, as drivers check whose data it is but not always whether it is whole.
struct CacheHeader
{
    u32 Magic, Version;
    u32 PointerSize;  // a driver's 32 and 64-bit builds can have the same UUID
    u32 VendorID, DeviceID, DriverVersion;
    u8 UUID[VK_UUID_SIZE];
    u64 Size;
    u64 Checksum;
};
static_assert(sizeof(CacheHeader) == 56);

CacheHeader HeaderFor(const VulkanCaps& caps, const u8* data, u64 size)
{
    CacheHeader header {kCacheMagic, kCacheVersion, (u32)sizeof(void*), caps.VendorID, caps.DeviceID, caps.DriverVersion, {}, size,
        XXH3_64bits(data, size)};
    memcpy(header.UUID, caps.PipelineCacheUUID, sizeof(header.UUID));
    return header;
}

// The driver's data in the file, empty when there is none for this driver.
std::vector<u8> ReadCache(const std::string& path, const VulkanCaps& caps)
{
    Platform::FileHandle* file = path.empty() ? nullptr : Platform::OpenFile(path, Platform::FileMode::Read);
    if (!file)
        return {};
    const u64 length = Platform::FileLength(file);
    std::vector<u8> bytes;
    if (length > sizeof(CacheHeader) && length <= kMaxCacheBytes)
    {
        bytes.resize(length);
        if (Platform::FileRead(bytes.data(), length, 1, file) != 1)
            bytes.clear();
    }
    Platform::CloseFile(file);

    if (!bytes.empty())
    {
        const std::vector<u8> data(bytes.begin() + sizeof(CacheHeader), bytes.end());
        const CacheHeader expected = HeaderFor(caps, data.data(), data.size());
        if (!memcmp(bytes.data(), &expected, sizeof(expected)))
            return data;
    }
    Log(LogLevel::Info, "Vulkan: the saved pipeline cache (%llu bytes) is broken or another driver's, starting a new one\n",
        (unsigned long long)length);
    return {};
}

// ---- layouts and passes

bool MakeSetLayout(VulkanDevice& device, const VkDescriptorSetLayoutBinding* bindings, u32 count, VkDescriptorSetLayout& layout)
{
    const VkDescriptorSetLayoutCreateInfo info {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, count, bindings};
    return device.CheckMade(device.Vk.vkCreateDescriptorSetLayout(device.Device, &info, nullptr, &layout), layout, "vkCreateDescriptorSetLayout");
}

bool MakeSetLayouts(VulkanDevice& device, const VkSampler& sampler, VkDescriptorSetLayout (&layouts)[VkSet_Count])
{
    constexpr VkShaderStageFlags fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
    const VkDescriptorSetLayoutBinding scene[] =
    {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | fragment, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, fragment, &sampler},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, fragment, &sampler},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | fragment, nullptr},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, fragment, &sampler},
        {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, fragment, &sampler},
        {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, fragment, &sampler},
    };
    const VkDescriptorSetLayoutBinding final[] =
    {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, fragment, &sampler},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, fragment, &sampler},
    };
    return MakeSetLayout(device, scene, std::size(scene), layouts[VkSet_Scene])
        && MakeSetLayout(device, final, std::size(final), layouts[VkSet_Final]);
}

bool MakeSampler(VulkanDevice& device, VkSampler& sampler)
{
    VkSamplerCreateInfo info {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = info.minFilter = VK_FILTER_NEAREST;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    return device.CheckMade(device.Vk.vkCreateSampler(device.Device, &info, nullptr, &sampler), sampler, "vkCreateSampler");
}

bool MakeLayout(VulkanDevice& device, const VkDescriptorSetLayout (&sets)[VkSet_Count], VkPipelineLayout& layout)
{
    const VkPushConstantRange push {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(VkPush)};
    const VkPipelineLayoutCreateInfo info {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, VkSet_Count, sets, 1, &push};
    return device.CheckMade(device.Vk.vkCreatePipelineLayout(device.Device, &info, nullptr, &layout), layout, "vkCreatePipelineLayout");
}

// Room for kMaxSets of either kind.
bool MakePool(VulkanDevice& device, VkDescriptorPool& pool)
{
    constexpr VkDescriptorPoolSize sizes[] =
    {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxSets},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5 * kMaxSets},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxSets},
    };
    const VkDescriptorPoolCreateInfo info {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, kMaxSets, std::size(sizes), sizes};
    return device.CheckMade(device.Vk.vkCreateDescriptorPool(device.Device, &info, nullptr, &pool), pool, "vkCreateDescriptorPool");
}

constexpr VkPipelineStageFlags kColorStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
constexpr VkPipelineStageFlags kDepthStages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
constexpr VkAccessFlags kColorWrite = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
constexpr VkAccessFlags kColorAccess = kColorWrite | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
constexpr VkAccessFlags kDepthWrite = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
constexpr VkAccessFlags kDepthAccess = kDepthWrite | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;

bool MakePass(VulkanDevice& device, const VkAttachmentDescription* attachments, u32 count, const VkSubpassDescription& subpass,
              const VkSubpassDependency (&dependencies)[2], VkRenderPass& pass)
{
    const VkRenderPassCreateInfo info {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, count, attachments, 1, &subpass, 2, dependencies};
    return device.CheckMade(device.Vk.vkCreateRenderPass(device.Device, &info, nullptr, &pass), pass, "vkCreateRenderPass");
}

// keep is SceneKeepPass; the dependencies can't differ, or a pipeline made for one pass wouldn't fit the other.
bool MakeScenePass(VulkanDevice& device, bool keep, VkRenderPass& pass)
{
    constexpr VkImageLayout colorLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, depthLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    constexpr VkAttachmentLoadOp clear = VK_ATTACHMENT_LOAD_OP_CLEAR;
    const VkAttachmentStoreOp store = keep ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
    const VkAttachmentDescription attachments[] =
    {
        {0, kVkColorFormat, VK_SAMPLE_COUNT_1_BIT, clear, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            VK_ATTACHMENT_STORE_OP_DONT_CARE, colorLayout, colorLayout},
        {0, kVkAttrFormat, VK_SAMPLE_COUNT_1_BIT, clear, store, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
            VK_IMAGE_LAYOUT_UNDEFINED, keep ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : colorLayout},
        {0, device.Caps.DepthFormat, VK_SAMPLE_COUNT_1_BIT, clear, store, clear, store,
            VK_IMAGE_LAYOUT_UNDEFINED, keep ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : depthLayout},
    };
    constexpr VkAttachmentReference colors[] = {{0, colorLayout}, {1, colorLayout}};
    constexpr VkAttachmentReference depth {2, depthLayout};
    VkSubpassDescription subpass {};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = std::size(colors);
    subpass.pColorAttachments = colors;
    subpass.pDepthStencilAttachment = &depth;
    constexpr VkSubpassDependency dependencies[] =
    {
        // the frame before can still be drawing into the same attributes and depth, or reading them in its final pass
        {VK_SUBPASS_EXTERNAL, 0, kColorStage | kDepthStages | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, kColorStage | kDepthStages,
            kColorWrite | kDepthWrite, kColorAccess | kDepthAccess, 0},
        // to the final pass, or a tool's copies; the readback has a barrier of its own
        {0, VK_SUBPASS_EXTERNAL, kColorStage | kDepthStages, kColorStage | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            kColorWrite | kDepthWrite, kColorAccess | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, 0},
    };
    return MakePass(device, attachments, std::size(attachments), subpass, dependencies, pass);
}

// Also the depth resolve's, which draws over all its image.
bool MakeFinalPass(VulkanDevice& device, VkAttachmentLoadOp load, VkRenderPass& pass)
{
    constexpr VkImageLayout layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    const VkAttachmentDescription attachment {0, kVkColorFormat, VK_SAMPLE_COUNT_1_BIT, load, VK_ATTACHMENT_STORE_OP_STORE,
        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, layout, layout};
    constexpr VkAttachmentReference color {0, layout};
    VkSubpassDescription subpass {};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color;
    constexpr VkSubpassDependency dependencies[] =
    {
        // only the color's, as the scene pass's own made attributes and depth readable
        {VK_SUBPASS_EXTERNAL, 0, kColorStage, kColorStage, kColorWrite, kColorAccess, 0},
        {0, VK_SUBPASS_EXTERNAL, kColorStage, kColorStage | VK_PIPELINE_STAGE_TRANSFER_BIT, kColorWrite,
            kColorAccess | VK_ACCESS_TRANSFER_READ_BIT, 0},
    };
    return MakePass(device, &attachment, 1, subpass, dependencies, pass);
}

// The attributes and depth of SceneKeepPass, which the final pass may have sampled.
bool MakeSunPass(VulkanDevice& device, VkRenderPass& pass)
{
    constexpr VkImageLayout attrLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, depthLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    constexpr VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_LOAD;
    constexpr VkAttachmentStoreOp store = VK_ATTACHMENT_STORE_OP_STORE;
    // the stencil is kept too, for the tools that copy it
    const VkAttachmentDescription attachments[] =
    {
        {0, kVkAttrFormat, VK_SAMPLE_COUNT_1_BIT, load, store, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
            attrLayout, attrLayout},
        {0, device.Caps.DepthFormat, VK_SAMPLE_COUNT_1_BIT, load, store, load, store, depthLayout, depthLayout},
    };
    // the scene's fragment shader writes the color to location 0
    constexpr VkAttachmentReference colors[] = {{VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED}, {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
    constexpr VkAttachmentReference depth {1, depthLayout};
    VkSubpassDescription subpass {};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = std::size(colors);
    subpass.pColorAttachments = colors;
    subpass.pDepthStencilAttachment = &depth;
    constexpr VkSubpassDependency dependencies[] =
    {
        // after the scene pass, whose own dependency ends at the first two stages, and the final pass's reads
        {VK_SUBPASS_EXTERNAL, 0, kColorStage | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, kColorStage | kDepthStages, kColorWrite,
            kColorAccess | kDepthAccess, 0},
        // to the depth resolve, or a tool's copies; storing the depth counts as a write
        {0, VK_SUBPASS_EXTERNAL, kColorStage | kDepthStages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            kColorWrite | kDepthWrite, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, 0},
    };
    return MakePass(device, attachments, std::size(attachments), subpass, dependencies, pass);
}

// ---- pipelines

struct Shader
{
    const u32* Code = nullptr;
    size_t Size = 0;
};

template <size_t N>
constexpr Shader Of(const u32 (&code)[N])
{
    return {code, sizeof(code)};
}

// Also for DepthResolvePass, which fits the same pipelines.
bool InFinalPass(VkPipelineKey key)
{
    return key.Program == VkProgram_Edge || key.Program == VkProgram_Fog || key.Program == VkProgram_DepthResolve;
}

// False for a key that no draw can have.
bool PickShaders(VkPipelineKey key, Shader& vertex, Shader& fragment)
{
    if (key.Mode > VkRenderMode_ShadowMask || key.Blend >= VkBlend_Count || key.Stencil >= VkStencil_Count)
        return false;
    vertex = Of(kQuadVert);
    switch (key.Program)
    {
    case VkProgram_Scene:
        if (key.EdgeMark)
        {
            vertex = key.WBuffer ? Of(kRenderWEdgeVert) : Of(kRenderZEdgeVert);
            fragment = key.WBuffer ? Of(kRenderWEdgeFrag) : Of(kRenderZEdgeFrag);
        }
        else
        {
            vertex = key.WBuffer ? Of(kRenderWVert) : Of(kRenderZVert);
            fragment = key.WBuffer ? Of(kRenderWFrag) : Of(kRenderZFrag);
        }
        return true;
    case VkProgram_ClearBitmap:
        fragment = Of(kClearBitmapFrag);
        return true;
    case VkProgram_StencilClear:
        fragment = Of(kStencilClearFrag);
        return true;
    case VkProgram_Edge:
        fragment = Of(kEdgeFrag);
        return true;
    case VkProgram_Fog:
        fragment = Of(kFogFrag);
        return true;
    case VkProgram_DepthResolve:
        fragment = Of(kDepthResolveFrag);
        return true;
    default:
        return false;
    }
}

VkPipelineVertexInputStateCreateInfo VertexInputOf(VkPipelineKey key)
{
    static constexpr VkVertexInputBindingDescription bindings[] =
    {
        {0, sizeof(VkSceneVertex), VK_VERTEX_INPUT_RATE_VERTEX},
        {1, sizeof(u32), VK_VERTEX_INPUT_RATE_VERTEX},
    };
    static constexpr VkVertexInputAttributeDescription attributes[] =
    {
        {0, 0, VK_FORMAT_R16G16B16A16_UINT, offsetof(VkSceneVertex, Position)},
        {1, 0, VK_FORMAT_R8G8B8A8_UINT, offsetof(VkSceneVertex, Color)},
        {2, 0, VK_FORMAT_R16G16_SINT, offsetof(VkSceneVertex, TexCoord)},
        {3, 0, VK_FORMAT_R32G32B32_SINT, offsetof(VkSceneVertex, Attr)},
        {4, 1, VK_FORMAT_R32_UINT, 0},
    };
    VkPipelineVertexInputStateCreateInfo info {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    if (key.Program == VkProgram_Scene)
    {
        info.vertexBindingDescriptionCount = key.EdgeMark ? 2 : 1;
        info.pVertexBindingDescriptions = bindings;
        info.vertexAttributeDescriptionCount = key.EdgeMark ? 5 : 4;
        info.pVertexAttributeDescriptions = attributes;
    }
    return info;
}

VkPipelineDepthStencilStateCreateInfo DepthStencilOf(VkPipelineKey key)
{
    const VkStencilState& state = kVkStencilStates[key.Stencil];
    VkPipelineDepthStencilStateCreateInfo info {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    info.depthTestEnable = key.DepthCompare != VkCompare_Always || key.DepthWrite;
    info.depthWriteEnable = key.DepthWrite;
    info.depthCompareOp = (VkCompareOp)key.DepthCompare;
    info.stencilTestEnable = key.Stencil != VkStencil_Off;
    info.front = {(VkStencilOp)state.Fail, (VkStencilOp)state.Pass, (VkStencilOp)state.DepthFail, (VkCompareOp)state.Compare, 0, 0, 0};
    info.back = info.front;
    return info;
}

// The color target's and the attribute target's.
void SetBlend(VkPipelineKey key, VkPipelineColorBlendAttachmentState (&targets)[2])
{
    const VkBlendState& state = kVkBlendStates[key.Blend];
    targets[0] = {key.Blend != VkBlend_Off, (VkBlendFactor)state.SrcColor, (VkBlendFactor)state.DstColor, VK_BLEND_OP_ADD,
        (VkBlendFactor)state.SrcAlpha, (VkBlendFactor)state.DstAlpha, (VkBlendOp)state.AlphaOp, key.ColorWrite ? 0xFu : 0u};
    targets[1] = {};
    targets[1].colorWriteMask = key.AttrMask;
    if (key.Sun)
    {
        // the larger tag stays; VK_BLEND_OP_MAX ignores the factors
        targets[1].blendEnable = VK_TRUE;
        targets[1].alphaBlendOp = VK_BLEND_OP_MAX;
    }
}

VkResult MakeModule(const VulkanDevice& device, const Shader& shader, VkShaderModule& module)
{
    const VkShaderModuleCreateInfo info {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, shader.Size, shader.Code};
    const VkResult result = device.Vk.vkCreateShaderModule(device.Device, &info, nullptr, &module);
    if (result != VK_SUCCESS)
        module = VK_NULL_HANDLE;
    return result;
}

// The key's stages with its shaders in modules, and the rest of its state.
VkResult MakePipeline(const VulkanDevice& device, VkPipelineKey key, const VkShaderModule (&modules)[2], VkPipelineLayout layout,
                      VkRenderPass pass, VkPipelineCache cache, VkPipeline& pipeline)
{
    const s32 fragment[] = {(s32)key.Mode, (s32)key.NoDiscard, (s32)key.TexPlane, (key.AttrMask & VkAttrMask_Tag) != 0, (s32)key.TexUpscaled};
    constexpr VkSpecializationMapEntry entries[] = {{0, 0, sizeof(s32)}, {2, sizeof(s32), sizeof(s32)}, {3, 2 * sizeof(s32), sizeof(s32)},
        {4, 3 * sizeof(s32), sizeof(s32)}, {5, 4 * sizeof(s32), sizeof(s32)}};
    const VkSpecializationInfo constants {std::size(entries), entries, sizeof(fragment), fragment};
    // W-buffered draws write their depth in the fragment shader, which no range changes
    const VulkanDepthRange range = key.Program == VkProgram_Scene && !key.WBuffer ? device.Caps.DepthRange : VulkanDepthRange::ZeroToOne;
    constexpr VkSpecializationMapEntry rangeEntry {1, 0, sizeof(range)};
    const VkSpecializationInfo rangeConstants {1, &rangeEntry, sizeof(range), &range};
    const VkPipelineShaderStageCreateInfo stages[] =
    {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, modules[0], "main",
            range != VulkanDepthRange::ZeroToOne ? &rangeConstants : nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, modules[1], "main",
            key.Program == VkProgram_Scene ? &constants : nullptr},
    };
    const VkPipelineVertexInputStateCreateInfo input = VertexInputOf(key);
    const VkPipelineInputAssemblyStateCreateInfo assembly {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0,
        key.Lines ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkPipelineViewportDepthClipControlCreateInfoEXT control {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
    control.negativeOneToOne = VK_TRUE;
    const VkPipelineViewportStateCreateInfo viewport {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        range == VulkanDepthRange::Control ? &control : nullptr, 0, 1, nullptr, 1, nullptr};

    VkPipelineRasterizationLineStateCreateInfoEXT lines {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT};
    lines.lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT;
    VkPipelineRasterizationStateCreateInfo raster {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.pNext = key.Lines && device.Caps.BresenhamLines ? &lines : nullptr;
    VkPipelineRasterizationDepthClipStateCreateInfoEXT clip {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
    clip.depthClipEnable = VK_FALSE;
    if (range == VulkanDepthRange::ClipOff)
    {
        clip.pNext = raster.pNext;
        raster.pNext = &clip;
    }
    raster.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo samples {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    const VkPipelineDepthStencilStateCreateInfo depth = DepthStencilOf(key);
    VkPipelineColorBlendAttachmentState targets[2];
    SetBlend(key, targets);
    VkPipelineColorBlendStateCreateInfo blend {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = InFinalPass(key) ? 1 : 2;
    blend.pAttachments = targets;
    // the same for all, so that no pipeline undoes what was set for the one before
    constexpr VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    const VkPipelineDynamicStateCreateInfo dynamic {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, std::size(states), states};

    const VkGraphicsPipelineCreateInfo info {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, std::size(stages), stages, &input,
        &assembly, nullptr, &viewport, &raster, &samples, &depth, &blend, &dynamic, layout, pass, 0, VK_NULL_HANDLE, -1};
    return device.Vk.vkCreateGraphicsPipelines(device.Device, cache, 1, &info, nullptr, &pipeline);
}

// CreateDepth's thread and what it hands back: Made, Result and Ms are the thread's until Done.
struct DepthWorker
{
    Platform::Thread* Thread = nullptr;
    std::vector<VkPipelineKey> Keys;
    std::vector<VkPipeline> Made;  // of the first of Keys, up to the one that failed
    VkResult Result = VK_SUCCESS;
    float Ms = 0;
    std::atomic<bool> Stop {false};
    std::atomic<bool> Done {false};
    int Frames = 1;  // that went by without depth
};

}

struct VulkanPipelines::State
{
    VulkanDevice* Device = nullptr;
    VkDescriptorPool Pool = VK_NULL_HANDLE;
    VkPipelineCache Cache = VK_NULL_HANDLE;
    std::string CachePath;
    size_t SavedSize = 0;  // of the driver's data in the file
    bool Unsaved = false;  // pipelines were made since the last SaveCache
    std::unordered_map<u32, VkPipeline> Pipelines;  // by VkPipelineKey::Packed
    std::vector<VkPipelineKey> Likely;
    size_t LikelyDone = 0;
    std::unique_ptr<DepthWorker> Worker;  // from CreateDepth's first call on
    bool HasDepth = false;  // CreateDepth was done

    bool OpenCache(const std::string& path);
    void SaveCache();
    void FailFor(VkPipelineKey key, VkResult result);
    void ListLikely();
    [[nodiscard]] std::vector<VkPipelineKey> ListDepth() const;
};

// A file that can't be used only costs time.
bool VulkanPipelines::State::OpenCache(const std::string& path)
{
    CachePath = path;
    const std::vector<u8> data = ReadCache(path, Device->Caps);
    SavedSize = data.size();
    VkPipelineCacheCreateInfo info {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, data.size(), data.data()};
    VkResult result = Device->Vk.vkCreatePipelineCache(Device->Device, &info, nullptr, &Cache);
    if (result != VK_SUCCESS && !data.empty())
    {
        info.initialDataSize = SavedSize = 0;
        info.pInitialData = nullptr;
        result = Device->Vk.vkCreatePipelineCache(Device->Device, &info, nullptr, &Cache);
    }
    return Device->CheckMade(result, Cache, "vkCreatePipelineCache");
}

// If it grew; a write that fails only costs time at the next start.
void VulkanPipelines::State::SaveCache()
{
    if (!Unsaved || !Cache || CachePath.empty() || Device->HasFailed())
        return;
    Unsaved = false;
    size_t size = 0;
    if (Device->Vk.vkGetPipelineCacheData(Device->Device, Cache, &size, nullptr) != VK_SUCCESS || size <= SavedSize
        || size > kMaxCacheBytes - sizeof(CacheHeader))
        return;
    std::vector<u8> file(sizeof(CacheHeader) + size);
    u8* data = file.data() + sizeof(CacheHeader);
    if (Device->Vk.vkGetPipelineCacheData(Device->Device, Cache, &size, data) != VK_SUCCESS)
        return;
    file.resize(sizeof(CacheHeader) + size);
    const CacheHeader header = HeaderFor(Device->Caps, data, size);
    memcpy(file.data(), &header, sizeof(header));
    if (ReplaceFile(CachePath, file.data(), file.size()))
        SavedSize = size;
    else
        Log(LogLevel::Warn, "Vulkan: couldn't write the pipeline cache (%zu bytes)\n", file.size());
}

void VulkanPipelines::State::FailFor(VkPipelineKey key, VkResult result)
{
    Log(LogLevel::Error, "Vulkan: no pipeline for key %07x\n", key.Packed());
    Device->Fail(VulkanError::Pipeline, "vkCreateGraphicsPipelines", result);
}

// The final pass's three and the first of the draw list's.
void VulkanPipelines::State::ListLikely()
{
    Likely.resize(kLikelyKeys);
    Likely.resize(std::min(ListVkPipelineKeys(Likely.data(), kLikelyKeys), kLikelyKeys));
    Likely.insert(Likely.begin(), {VkEdgeKey(), VkFogKey(false), VkFogKey(true)});
    LikelyDone = 0;
}

// The depth resolve's, the sun shadows' two and the likely ones that tag.
std::vector<VkPipelineKey> VulkanPipelines::State::ListDepth() const
{
    std::vector<VkPipelineKey> keys {VkDepthResolveKey(), VkSunKey(VkRenderMode_Opaque), VkSunKey(VkRenderMode_Translucent)};
    for (const VkPipelineKey key : Likely)
        if (VkTagKey(key) != key)
            keys.push_back(VkTagKey(key));
    return keys;
}

VulkanPipelines::VulkanPipelines() : S(std::make_unique<State>()) {}

VulkanPipelines::~VulkanPipelines()
{
    Destroy();
}

bool VulkanPipelines::Create(VulkanDevice& device, const std::string& cachePath)
{
    S->Device = &device;
    const bool ok = MakeSampler(device, NearestSampler) && MakeSetLayouts(device, NearestSampler, SetLayouts)
        && MakeLayout(device, SetLayouts, Layout) && MakePool(device, S->Pool) && MakeScenePass(device, false, ScenePass)
        && MakeScenePass(device, true, SceneKeepPass) && MakeFinalPass(device, VK_ATTACHMENT_LOAD_OP_LOAD, FinalPass)
        && S->OpenCache(cachePath);
    if (ok)
        S->ListLikely();
    else
        Destroy();
    return ok;
}

void VulkanPipelines::Destroy()
{
    if (S->Worker)
    {
        S->Worker->Stop.store(true, std::memory_order_relaxed);
        JoinDepth();
    }
    if (S->Device && S->Device->CanDestroy())
    {
        S->SaveCache();
        const VulkanApi& vk = S->Device->Vk;
        const VkDevice device = S->Device->Device;
        for (const auto& [key, pipeline] : S->Pipelines)
            vk.vkDestroyPipeline(device, pipeline, nullptr);
        vk.vkDestroyPipelineCache(device, S->Cache, nullptr);
        for (const VkRenderPass pass : {ScenePass, SceneKeepPass, FinalPass, DepthResolvePass, SunPass})
            vk.vkDestroyRenderPass(device, pass, nullptr);
        vk.vkDestroyDescriptorPool(device, S->Pool, nullptr);
        vk.vkDestroyPipelineLayout(device, Layout, nullptr);
        for (const VkDescriptorSetLayout layout : SetLayouts)
            vk.vkDestroyDescriptorSetLayout(device, layout, nullptr);
        vk.vkDestroySampler(device, NearestSampler, nullptr);
    }
    *S = {};
    for (VkDescriptorSetLayout& layout : SetLayouts)
        layout = VK_NULL_HANDLE;
    Layout = VK_NULL_HANDLE;
    NearestSampler = VK_NULL_HANDLE;
    ScenePass = SceneKeepPass = FinalPass = DepthResolvePass = SunPass = VK_NULL_HANDLE;
}

VkResult VulkanPipelines::Make(VkPipelineKey key, VkPipeline& pipeline) const
{
    const VulkanDevice& device = *S->Device;
    Shader shaders[2];
    if (!PickShaders(key, shaders[0], shaders[1]))
        return VK_ERROR_UNKNOWN;
    VkShaderModule modules[2] {};
    VkResult result = MakeModule(device, shaders[0], modules[0]);
    if (result == VK_SUCCESS)
        result = MakeModule(device, shaders[1], modules[1]);
    if (result == VK_SUCCESS)
        result = MakePipeline(device, key, modules, Layout, InFinalPass(key) ? FinalPass : key.Sun ? SunPass : ScenePass, S->Cache, pipeline);
    for (const VkShaderModule module : modules)
        device.Vk.vkDestroyShaderModule(device.Device, module, nullptr);
    return result;
}

VkPipeline VulkanPipelines::Get(VkPipelineKey key)
{
    const auto found = S->Pipelines.find(key.Packed());
    if (found != S->Pipelines.end())
        return found->second;
    if (!S->Device || S->Device->HasFailed())
        return VK_NULL_HANDLE;

    VkPipeline pipeline = VK_NULL_HANDLE;
    if (const VkResult result = Make(key, pipeline); result != VK_SUCCESS)
    {
        S->FailFor(key, result);
        return VK_NULL_HANDLE;
    }
    S->Pipelines.emplace(key.Packed(), pipeline);
    S->Unsaved = true;
    return pipeline;
}

bool VulkanPipelines::NeedsCompile() const noexcept
{
    return S->LikelyDone < S->Likely.size() && !S->Device->HasFailed();
}

void VulkanPipelines::CompileStep(int& current, int& count)
{
    if (NeedsCompile())
    {
        (void)Get(S->Likely[S->LikelyDone]);  // a failure ends NeedsCompile
        // saved here too, as an app that is killed never gets to Destroy
        if (++S->LikelyDone == S->Likely.size())
            S->SaveCache();
    }
    current = (int)S->LikelyDone;
    count = (int)S->Likely.size();
    // done after a failure too, as no later step would end the frontend's message
    Platform::ShaderCompileProgress(NeedsCompile() ? current : count, count);
}

VkDepthStep VulkanPipelines::CreateDepth()
{
    if (S->HasDepth)
        return VkDepthStep::Ready;
    if (!S->Worker)
        return StartDepth() ? VkDepthStep::More : VkDepthStep::Failed;
    DepthWorker& worker = *S->Worker;
    worker.Frames++;
    if (!worker.Done.load(std::memory_order_acquire))
        return VkDepthStep::More;

    JoinDepth();
    if (worker.Result != VK_SUCCESS)
    {
        S->FailFor(worker.Keys[worker.Made.size()], worker.Result);
        return VkDepthStep::Failed;
    }
    const auto start = std::chrono::steady_clock::now();
    S->SaveCache();
    Log(LogLevel::Info, "Vulkan: made %zu pipelines for depth in %.1f ms on a thread, ready after %d frames, saved the cache in %.1f ms\n",
        worker.Made.size(), worker.Ms, worker.Frames, MsSince(start));
    S->Worker.reset();
    S->HasDepth = true;
    // the images come in the next frame, as the save took some ms
    return VkDepthStep::More;
}

// The thread only reads what Create and the lines before it made, and Vulkan locks the pipeline cache itself.
bool VulkanPipelines::StartDepth()
{
    if (!MakeFinalPass(*S->Device, VK_ATTACHMENT_LOAD_OP_DONT_CARE, DepthResolvePass) || !MakeSunPass(*S->Device, SunPass))
        return false;
    S->Worker = std::make_unique<DepthWorker>();
    DepthWorker& worker = *S->Worker;
    worker.Keys = S->ListDepth();
    worker.Made.reserve(worker.Keys.size());
    worker.Thread = Platform::Thread_Create([this, &worker]() {
        Platform::Thread_LowerPriority();
        const auto start = std::chrono::steady_clock::now();
        for (const VkPipelineKey key : worker.Keys)
        {
            VkPipeline pipeline = VK_NULL_HANDLE;
            if (worker.Stop.load(std::memory_order_relaxed) || (worker.Result = Make(key, pipeline)) != VK_SUCCESS)
                break;
            worker.Made.push_back(pipeline);
        }
        worker.Ms = MsSince(start);
        worker.Done.store(true, std::memory_order_release);
    }, "VkDepthPipes");
    if (worker.Thread)
        return true;
    S->Worker.reset();
    return S->Device->Fail(VulkanError::Other, "the depth pipelines' thread");
}

void VulkanPipelines::JoinDepth()
{
    if (!S->Worker || !S->Worker->Thread)
        return;
    DepthWorker& worker = *S->Worker;
    Platform::Thread_Wait(worker.Thread);
    Platform::Thread_Free(worker.Thread);
    worker.Thread = nullptr;
    for (size_t i = 0; i < worker.Made.size(); i++)
    {
        S->Unsaved = true;
        // a frame needed the same one meanwhile
        if (!S->Pipelines.emplace(worker.Keys[i].Packed(), worker.Made[i]).second)
            S->Device->Vk.vkDestroyPipeline(S->Device->Device, worker.Made[i], nullptr);
    }
}

void VulkanPipelines::Save()
{
    S->SaveCache();
}

VkDescriptorSet VulkanPipelines::AllocateSet(VkSet set)
{
    if (!S->Device)
        return VK_NULL_HANDLE;
    const VkDescriptorSetAllocateInfo info {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, S->Pool, 1, &SetLayouts[set]};
    VkDescriptorSet made = VK_NULL_HANDLE;
    const VkResult result = S->Device->Vk.vkAllocateDescriptorSets(S->Device->Device, &info, &made);
    return S->Device->CheckMade(result, made, "vkAllocateDescriptorSets") ? made : VK_NULL_HANDLE;
}

}
