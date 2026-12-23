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

// VulkanRenderer's setup, target sizes and the order of a frame

#include "GPU3D_Vulkan_Internal.h"

namespace melonDS
{

VulkanRenderer::VulkanRenderer(std::unique_ptr<State>&& state) noexcept : Renderer3D(true), S(std::move(state)) {}

VulkanRenderer::~VulkanRenderer() = default;

std::unique_ptr<VulkanRenderer> VulkanRenderer::New() noexcept
{
    // The device first, so that failing here has made no GL objects.
    std::unique_ptr<VulkanDevice> device = VulkanDevice::New({});
    if (!device)
        return nullptr;

    auto state = std::make_unique<State>();
    state->Device = std::move(device);
    if (!state->Compositor)
        return nullptr;
    return std::unique_ptr<VulkanRenderer>(new VulkanRenderer(std::move(state)));
}

bool VulkanRenderer::IsSupported() noexcept
{
    return VulkanDevice::IsSupported();
}

void VulkanRenderer::SetPipelineCachePath(const std::string& path)
{
}

bool VulkanRenderer::HasFailed() const noexcept
{
    return S->Device->HasFailed();
}

const char* VulkanRenderer::GetFailure() const noexcept
{
    return S->Device->GetErrorPlace();
}

void VulkanRenderer::SetRenderSettings(int scale) noexcept
{
}

int VulkanRenderer::GetScaleFactor() const noexcept
{
    return 1;
}

void VulkanRenderer::SetOutputNeed(const GPU& gpu, int frontendNeed) noexcept
{
}

int VulkanRenderer::GetOutputScale() const noexcept
{
    return 1;
}

void VulkanRenderer::SetViewWidth(int width) noexcept
{
}

void VulkanRenderer::SetViewMargin(int margin) noexcept
{
}

int VulkanRenderer::GetViewWidth() const noexcept
{
    return 256;
}

int VulkanRenderer::GetOutputWidth() const noexcept
{
    return 256;
}

int VulkanRenderer::GetViewMargin() const noexcept
{
    return 0;
}

int VulkanRenderer::GetOutputMargin() const noexcept
{
    return 0;
}

void VulkanRenderer::Reset(GPU& gpu)
{
}

void VulkanRenderer::RenderFrame(GPU& gpu)
{
}

bool VulkanRenderer::NeedsShaderCompile()
{
    return S->Pipelines.NeedsCompile();
}

void VulkanRenderer::ShaderCompileStep(int& current, int& count)
{
    S->Pipelines.CompileStep(current, count);
}

}
