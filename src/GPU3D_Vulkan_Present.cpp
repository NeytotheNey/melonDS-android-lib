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

#include "GPU.h"
#include "Platform.h"

namespace melonDS
{

void VulkanRenderer::State::ResetCompositor() noexcept
{
    Compositor->ResetWingHold();
    Compositor->ResetHiresCapture();
    Compositor->ResetFilter2D();
    Compositor->ResetShadow2D();
}

// Reset or savestate load: nothing to redraw; the left-out changes stay for the next render's upload.
void VulkanRenderer::State::ResetAdaptive() noexcept
{
    AdaptiveStale = false;
    CapturedSinceRender = false;
    Cadence.Reset();
}

void VulkanRenderer::Stop(const GPU& gpu)
{
    S->Compositor->Stop(gpu);
}

void VulkanRenderer::SavestateLoaded()
{
    // The load ends in ResetVRAMCache, so every texture and palette chunk counts as changed.
    S->ResetCompositor();
    S->ResetAdaptive();
}

u32* VulkanRenderer::GetLine(int line)
{
    if (line != 0)
        return S->Readback.GetLine(line);
    VkCallTimer timer(S->Log.Readback);
    // the next renders get a readback until none was read for so many, a second or two
    S->CaptureRenders = 60;
    if (S->Readback.IsMissing() && S->Shown)
        S->Readback.ReadShown(*S->Shown->Color);
    return S->Readback.GetLine(0);
}

bool VulkanRenderer::TakeEarlyCaptureFrame(bool use)
{
    S->CapturedSinceRender |= use;
    return use && !S->Readback.IsMissing();
}

bool VulkanRenderer::NeedsCaptureRedraw() const noexcept
{
    return S->AdaptiveStale;
}

// A render adaptive 3D left out, drawn after all from the state latched at VBlank.
void VulkanRenderer::RedrawSkippedFrame(GPU& gpu)
{
    if (!S->AdaptiveStale)
        return;

    S->AdaptiveRedraw = true;
    RenderFrame(gpu);
    S->AdaptiveRedraw = false;
}

void VulkanRenderer::FlushCommands()
{
    // RenderFrame has submitted Vulkan's
    glFlush();
}

// GLPace drops finished fences in order; stale ones, from a paused or stuck GPU, hold nothing.
void VulkanRenderer::State::UpdatePace(const GPU& gpu) noexcept
{
    if (gpu.GLPace == 0)
    {
        PaceFences.Drop();
        return;
    }
    Log.Stale += PaceFences.PollDone(PaceFenceQueue::NowNs());
    Log.MaxPending = std::max(Log.MaxPending, PaceFences.Count);
}

// GLPace holds the emulator thread until at most one earlier frame is unfinished, 100 ms at most; GL's fences cover Vulkan's work too.
void VulkanRenderer::State::WaitForPace() noexcept
{
    VkCallTimer timer(Log.Pace);
    Log.Waits++;
    if (!PaceFences.WaitUntilOneLeft(PaceFenceQueue::NowNs() + 100000000, Log.Stale))
        Log.Timeouts++;
}

// Debug only (glpace), once a second and also with GLPace 0: where the emulator thread spent its time on the GPU, total and longest.
void VulkanRenderer::State::LogPace(const GPU& gpu) noexcept
{
    if (!gpu.GLPaceLog)
        return;
    const s64 now = PaceFenceQueue::NowNs();
    if (Log.StartNs != 0 && now - Log.StartNs < 1000000000)
        return;
    if (Log.StartNs != 0)
    {
        Platform::Log(Platform::LogLevel::Info, "VKPACE mode=%d blits=%u renders=%u same=%u waits=%u wait_ms=%.1f maxwait_ms=%.1f "
            "timeouts=%u stale=%u maxpending=%d begin_ms=%.1f/%.1f gldone_ms=%.1f/%.1f submit_ms=%.1f/%.1f handoff_ms=%.1f/%.1f "
            "readback_ms=%.1f/%.1f\n",
            gpu.GLPace, Log.Blits, Log.Renders, Log.Same, Log.Waits, Log.Pace.Ms(), Log.Pace.MaxMs(), Log.Timeouts, Log.Stale,
            Log.MaxPending, Log.Begin.Ms(), Log.Begin.MaxMs(), Log.GLDone.Ms(), Log.GLDone.MaxMs(), Log.Submit.Ms(), Log.Submit.MaxMs(),
            Log.Handoff.Ms(), Log.Handoff.MaxMs(), Log.Readback.Ms(), Log.Readback.MaxMs());
    }
    Log = {};
    Log.StartNs = now;
}

void VulkanRenderer::Blit(const GPU& gpu)
{
    // GLPace: the frame before the last must be done before this compositor is queued.
    S->UpdatePace(gpu);
    // GPU::Adaptive3D: an earlier frame still unfinished means the GPU is behind
    gpu.Adaptive3DCount.Late += S->PaceFences.Count >= 1;
    if (gpu.GLPace != 0 && S->PaceFences.Count >= 2)
        S->WaitForPace();

    S->Bound = S->DepthBound = false;
    S->Compositor->RenderFrame(gpu, *this);
    if (S->Bound)
    {
        VkCallTimer timer(S->Log.Handoff);
        // A failure is seen through HasFailed; this frame is drawn already.
        (void)S->BlitPicture()->Color->EndGLUse();
        if (S->DepthBound)
            (void)S->BlitPicture()->Depth->EndGLUse();
    }
    S->DepthPending = S->BlitPicture() && !S->BlitPicture()->HasDepth && !S->DepthFailed;
    S->Kept = nullptr;

    // Not flushed here, the frontend's frame-end flush sends it.
    if (gpu.GLPace != 0)
        S->PaceFences.Push();
    S->Log.Blits++;
    S->LogPace(gpu);
}

void VulkanRenderer::SetupAccelFrame()
{
    // no image only when making the first ones failed
    VkPicture* const picture = S->BlitPicture();
    if (!picture)
    {
        glBindTexture(GL_TEXTURE_2D, 0);
        return;
    }
    VkCallTimer timer(S->Log.Handoff);
    // It binds the texture after a failure too, which is seen through HasFailed.
    (void)picture->Color->BindForGL();
    S->Bound = true;
}

bool VulkanRenderer::SetupAccelDepth(DepthCamera& camera)
{
    VkPicture* const picture = S->BlitPicture();
    if (!picture || !picture->HasDepth)
        return false;
    VkCallTimer timer(S->Log.Handoff);
    if (!picture->Depth->BindForGL())
        return false;
    S->DepthBound = true;
    camera = picture->Camera;
    return true;
}

void VulkanRenderer::SetOutputTexture(int buffer, u32 texture)
{
    S->Compositor->SetOutputTexture(buffer, (GLuint)texture);
}

void VulkanRenderer::SetOutputDepthTexture(int buffer, u32 texture)
{
    S->DepthWanted = texture != 0;
    S->Compositor->SetOutputDepthTexture(buffer, (GLuint)texture);
}

// The depth's own pipelines are built on a thread once it's wanted (DepthPending).
bool VulkanRenderer::PrepareDepthEffects()
{
    return S->Compositor->PrepareDepthEffects();
}

bool VulkanRenderer::TakeOutputLayout(int buffer, OutputLayout& layout)
{
    layout.DepthPending = S->DepthPending;
    return S->Compositor->TakeOutputLayout(buffer, layout);
}

bool VulkanRenderer::RunsHiresCapture(int debug) const noexcept
{
    return S->Compositor->RunsHiresCapture(debug);
}

}
