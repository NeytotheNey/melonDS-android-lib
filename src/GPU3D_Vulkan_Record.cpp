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

// The scene pass from the draw list, then edge marking and fog, then the sun shadows, then the depth resolve

#include "GPU3D_Vulkan_Record.h"

#include <algorithm>
#include <optional>

namespace melonDS
{

namespace
{

constexpr VkShaderStageFlags kPushStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

// clears has a value for each attachment, null for a pass that clears none.
void BeginPass(const VulkanDevice& device, VkCommandBuffer cmd, const VulkanTargets& targets, VkRenderPass pass, VkFramebuffer framebuffer,
               const VkClearValue (*clears)[3])
{
    const VkExtent2D size {(u32)targets.Width, (u32)targets.Height};
    const VkRenderPassBeginInfo info {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, pass, framebuffer, {{}, size}, clears ? 3u : 0u,
        clears ? *clears : nullptr};
    device.Vk.vkCmdBeginRenderPass(cmd, &info, VK_SUBPASS_CONTENTS_INLINE);
}

// Records draws, setting only the state that differs from the draw before.
class Recorder
{
public:
    Recorder(VulkanDevice& device, VulkanPipelines& pipelines, const VulkanTargets& targets, const VkFrame& frame)
        : Vk(device.Vk), Pipelines(pipelines), Targets(targets), Cmd(frame.Cmd),
          NearDepth(device.Caps.DepthRange == VulkanDepthRange::ClipOff ? 0.5f : 0.0f) {}

    // What stays for the whole frame.
    void SetFrameState(const VkFrame& frame, const VkScene& scene)
    {
        const VkViewport viewport {0, 0, (float)Targets.Width, (float)Targets.Height, NearDepth, 1};
        Vk.vkCmdSetViewport(Cmd, 0, 1, &viewport);
        // the color image has red and blue swapped
        const float* fog = scene.Config.FogColor;
        const float blend[4] = {fog[2], fog[1], fog[0], fog[3]};
        Vk.vkCmdSetBlendConstants(Cmd, blend);

        const VkBuffer vertices[2] = {frame.Vertices.Buffer, frame.EdgeInfo.Buffer};
        const VkDeviceSize offsets[2] {};
        Vk.vkCmdBindVertexBuffers(Cmd, 0, 2, vertices, offsets);
        Vk.vkCmdBindIndexBuffer(Cmd, frame.Indices.Buffer, 0, VK_INDEX_TYPE_UINT16);
        BindSet(VkSet_Scene, frame.Set);

        VkPush push = scene.Push;
        push.DepthBias = DepthBias;
        Vk.vkCmdPushConstants(Cmd, Pipelines.Layout, kPushStages, 0, sizeof(push), &push);
        SetStencil(0, 0, 0);
        SetRows(0, Targets.Height);
    }

    void BindSet(VkSet index, VkDescriptorSet set)
    {
        Vk.vkCmdBindDescriptorSets(Cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, Pipelines.Layout, index, 1, &set, 0, nullptr);
    }

    // False after Fail.
    bool Draw(const VkDraw& draw)
    {
        if (!UsePipeline(draw.Key))
            return false;
        SetStencil(draw.StencilRef, draw.StencilReadMask, draw.StencilWriteMask);
        SetRows(draw.RowTop, draw.RowBottom);
        if (draw.Key.Program != VkProgram_Scene)
        {
            Vk.vkCmdDraw(Cmd, 3, 1, 0, 0);
            return true;
        }
        if (draw.DepthBias != DepthBias)
        {
            DepthBias = draw.DepthBias;
            Vk.vkCmdPushConstants(Cmd, Pipelines.Layout, kPushStages, offsetof(VkPush, DepthBias), sizeof(DepthBias), &DepthBias);
        }
        Vk.vkCmdDrawIndexed(Cmd, draw.IndexCount, 1, draw.FirstIndex, 0, 0);
        return true;
    }

    // A program of the final pass over the whole target; false after Fail.
    bool DrawFinal(VkPipelineKey key)
    {
        if (!UsePipeline(key))
            return false;
        SetRows(0, Targets.Height);
        Vk.vkCmdDraw(Cmd, 3, 1, 0, 0);
        return true;
    }

private:
    bool UsePipeline(VkPipelineKey key)
    {
        if (Key == key)
            return true;
        const VkPipeline pipeline = Pipelines.Get(key);
        if (!pipeline)
            return false;
        Vk.vkCmdBindPipeline(Cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        Key = key;
        return true;
    }

    void SetStencil(int ref, int readMask, int writeMask)
    {
        if (ref != StencilRef)
            Vk.vkCmdSetStencilReference(Cmd, VK_STENCIL_FACE_FRONT_AND_BACK, (u32)ref);
        if (readMask != StencilReadMask)
            Vk.vkCmdSetStencilCompareMask(Cmd, VK_STENCIL_FACE_FRONT_AND_BACK, (u32)readMask);
        if (writeMask != StencilWriteMask)
            Vk.vkCmdSetStencilWriteMask(Cmd, VK_STENCIL_FACE_FRONT_AND_BACK, (u32)writeMask);
        StencilRef = ref;
        StencilReadMask = readMask;
        StencilWriteMask = writeMask;
    }

    void SetRows(int top, int bottom)
    {
        if (top == RowTop && bottom == RowBottom)
            return;
        const VkRect2D scissor {{0, top}, {(u32)Targets.Width, (u32)(bottom - top)}};
        Vk.vkCmdSetScissor(Cmd, 0, 1, &scissor);
        RowTop = top;
        RowBottom = bottom;
    }

    const VulkanApi& Vk;
    VulkanPipelines& Pipelines;
    const VulkanTargets& Targets;
    const VkCommandBuffer Cmd;
    // the viewport's; with ClipOff z from -w to 0 falls below it, down to depth 0
    const float NearDepth;

    // the command buffer's state, -1 before the first
    std::optional<VkPipelineKey> Key;
    int StencilRef = -1, StencilReadMask = -1, StencilWriteMask = -1;
    int RowTop = -1, RowBottom = -1;
    float DepthBias = 0;
};

// The sun shadows, into the attributes' alpha only; false after Fail.
bool RecordSunShadows(const VulkanDevice& device, const VulkanPipelines& pipelines, const VulkanTargets& targets, const VkFrame& frame,
                      const VkScene& scene, Recorder& recorder)
{
    BeginPass(device, frame.Cmd, targets, pipelines.SunPass, targets.SunFramebuffer, nullptr);
    bool ok = true;
    for (u32 i = 0; i < scene.NumSunDraws && ok; i++)
    {
        const VkSunDraw& draw = scene.SunDraws[i];
        ok = recorder.Draw({VkSunKey(draw.Mode), draw.FirstIndex, draw.NumIndices, -kVkSunDepthBias, 0, targets.Height, 0, 0, 0});
    }
    device.Vk.vkCmdEndRenderPass(frame.Cmd);
    return ok;
}

}

bool RecordVkScene(VulkanDevice& device, VulkanPipelines& pipelines, const VulkanTargets& targets, const VkFrame& frame,
                   const VkScene& scene, const VkDrawList& draws)
{
    const bool edge = scene.HasPolygons && scene.EdgePass, fog = scene.HasPolygons && scene.FogPass;
    const bool sun = scene.NumSunDraws != 0;
    // also without polygons, for the clear plane's depth
    const bool depthOut = scene.DepthTags && targets.DepthOutFramebuffers[frame.Index];
    VkClearValue clears[3] {};
    std::copy_n(scene.ClearColor, 4, clears[0].color.float32);
    std::copy_n(scene.ClearAttr, 4, clears[1].color.float32);
    clears[2].depthStencil = {scene.ClearDepth, kVkClearStencil};

    Recorder recorder(device, pipelines, targets, frame);
    const u32 numDraws = std::min(draws.NumDraws, VkDrawList::MaxDraws);
    // Adreno 640's driver 512.502 crashes in the readback's vkCmdDispatch after a viewport or scissor with no graphics pipeline bound
    if (numDraws > 0 || edge || fog || sun || depthOut)
        recorder.SetFrameState(frame, scene);
    BeginPass(device, frame.Cmd, targets, edge || fog || sun || depthOut || targets.Keep ? pipelines.SceneKeepPass : pipelines.ScenePass,
              targets.SceneFramebuffers[frame.Index], &clears);
    bool ok = true;
    for (u32 i = 0; i < numDraws && ok; i++)
        ok = recorder.Draw(draws.Draws[i]);
    // also after a failure, so that the command buffer can still be ended
    device.Vk.vkCmdEndRenderPass(frame.Cmd);
    if (ok && (edge || fog))
    {
        BeginPass(device, frame.Cmd, targets, pipelines.FinalPass, targets.FinalFramebuffers[frame.Index], nullptr);
        recorder.BindSet(VkSet_Final, targets.FinalSet);
        if (edge)
            ok = recorder.DrawFinal(VkEdgeKey());
        if (fog && ok)
            ok = recorder.DrawFinal(VkFogKey((scene.Config.DispCnt & (1<<6)) != 0));
        device.Vk.vkCmdEndRenderPass(frame.Cmd);
    }
    if (ok && sun)
        ok = RecordSunShadows(device, pipelines, targets, frame, scene, recorder);
    if (ok && depthOut)
    {
        BeginPass(device, frame.Cmd, targets, pipelines.DepthResolvePass, targets.DepthOutFramebuffers[frame.Index], nullptr);
        recorder.BindSet(VkSet_Final, targets.FinalSet);
        ok = recorder.DrawFinal(VkDepthResolveKey());
        device.Vk.vkCmdEndRenderPass(frame.Cmd);
    }
    return ok;
}

void RecordVkTransparent(VulkanDevice& device, const VulkanPipelines& pipelines, const VulkanTargets& targets, const VkFrame& frame)
{
    // the scene pass without draws, as only it clears
    const VkClearValue clears[3] {};
    BeginPass(device, frame.Cmd, targets, pipelines.ScenePass, targets.SceneFramebuffers[frame.Index], &clears);
    device.Vk.vkCmdEndRenderPass(frame.Cmd);
}

}
