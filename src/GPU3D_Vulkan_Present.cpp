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

// VulkanRenderer's frame hand-off: pacing, Blit, GetLine and the compositor's calls

#include "GPU3D_Vulkan_Internal.h"

namespace melonDS
{

void VulkanRenderer::Stop(const GPU& gpu)
{
    S->Compositor->Stop(gpu);
}

void VulkanRenderer::SavestateLoaded()
{
}

u32* VulkanRenderer::GetLine(int line)
{
    return S->Readback.GetLine(line);
}

void VulkanRenderer::FlushCommands()
{
    glFlush();
}

void VulkanRenderer::Blit(const GPU& gpu)
{
}

void VulkanRenderer::SetupAccelFrame()
{
}

void VulkanRenderer::SetOutputTexture(int buffer, u32 texture)
{
    S->Compositor->SetOutputTexture(buffer, (GLuint)texture);
}

bool VulkanRenderer::TakeOutputLayout(int buffer, OutputLayout& layout)
{
    return S->Compositor->TakeOutputLayout(buffer, layout);
}

bool VulkanRenderer::RunsHiresCapture(int debug) const noexcept
{
    return S->Compositor->RunsHiresCapture(debug);
}

}
