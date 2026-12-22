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

// GLRenderer's frame hand-off: pacing, adaptive skip, capture readback, Blit and GetLine

#include "GPU3D_OpenGL.h"

#include <string.h>
#include <algorithm>

#include "GPU.h"
#include "GPU3D_ComputeStats.h"
#include "GPU3D_OpenGL_Internal.h"
#include "Platform.h"
#include "WideMelon.h"

namespace melonDS
{

void GLRenderer::Stop(const GPU& gpu)
{
    CurGLCompositor.Stop(gpu);
    EarlyCapture = false;
}

void GLRenderer::PrepareCaptureFrame()
{
    ReadBackCaptureFrame(PixelbufferID);
}

// The downscale target is only read back, so the early readback writing it changes nothing a capture sees.
void GLRenderer::ReadBackCaptureFrame(GLuint pixelBuffer) noexcept
{
#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
    {
        Timers->BeginSet(GLTimerStats::Set_Capture);
        Timers->Begin(GLPass::Capture);
    }
#endif
    glBindFramebuffer(GL_READ_FRAMEBUFFER, MainFramebuffer);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, DownscaleFramebuffer);
    GLenum bufferAttachment = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &bufferAttachment);
    // The game sees only the native 256, so capture and GetLine read back the native 256 and 192 rows.
    int captureX = TargetLeft() * ScaleFactor;
    int captureY = TargetTop() * ScaleFactor;
    glBlitFramebuffer(captureX, captureY, captureX + WideMelon::NativeWidth * ScaleFactor, captureY + 192 * ScaleFactor,
                      0, 0, 256, 192, GL_COLOR_BUFFER_BIT, GL_NEAREST);

    glBindBuffer(GL_PIXEL_PACK_BUFFER, pixelBuffer);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, DownscaleFramebuffer);
    glReadPixels(0, 0, 256, 192, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
        Timers->EndSet();
#endif
}

void GLRenderer::FlushCommands()
{
    glFlush();
}

void GLRenderer::DropPaceFences() noexcept
{
    for (int i = 0; i < PaceFenceCount; i++)
        glDeleteSync(PaceFences[i]);
    PaceFenceCount = 0;
}

// the oldest count fences are done with
void GLRenderer::PopPaceFences(int count) noexcept
{
    for (int i = 0; i < count; i++)
        glDeleteSync(PaceFences[i]);
    PaceFenceCount -= count;
    std::copy(PaceFences + count, PaceFences + count + PaceFenceCount, PaceFences);
    std::copy(PaceFenceNs + count, PaceFenceNs + count + PaceFenceCount, PaceFenceNs);
}

// A fence still unsignaled this long after it was made (paused or stuck GPU) holds nothing.
static constexpr s64 PaceStaleNs = 500000000;

// GLPace drops finished fences in order and logs once a second; a failed poll counts as done.
void GLRenderer::UpdatePace(const GPU& gpu) noexcept
{
    if (gpu.GLPace == 0)
    {
        DropPaceFences();
        return;
    }

    s64 now = PaceNowNs();
    int done = 0;
    while (done < PaceFenceCount)
    {
        bool signaled = glClientWaitSync(PaceFences[done], 0, 0) != GL_TIMEOUT_EXPIRED;
        if (!signaled && now - PaceFenceNs[done] < PaceStaleNs)
            break;
        PaceLog.Stale += !signaled;
        done++;
    }
    PopPaceFences(done);
    PaceLog.MaxPending = std::max(PaceLog.MaxPending, PaceFenceCount);

    // Debug only (glpace), once a second: frames, waits, wait_ms, maxwait_ms, timeouts, stale, maxpending.
    if (!gpu.GLPaceLog)
        return;
    if (PaceLog.StartNs == 0)
        PaceLog.StartNs = now;
    if (now - PaceLog.StartNs >= 1000000000)
    {
        Platform::Log(Platform::LogLevel::Info, "GLPACE mode=%d frames=%u waits=%u wait_ms=%.1f maxwait_ms=%.1f "
            "timeouts=%u stale=%u maxpending=%d\n",
            gpu.GLPace, PaceLog.Frames, PaceLog.Waits, PaceLog.WaitNs / 1e6, PaceLog.MaxWaitNs / 1e6,
            PaceLog.Timeouts, PaceLog.Stale, PaceLog.MaxPending);
        PaceLog = {};
        PaceLog.StartNs = now;
    }
}

// GLPace holds the emulator thread until at most one earlier frame is unfinished, 100 ms at most.
void GLRenderer::WaitForPace() noexcept
{
    s64 start = PaceNowNs();
    s64 deadline = start + 100000000;
    GLbitfield flags = GL_SYNC_FLUSH_COMMANDS_BIT;
    PaceLog.Waits++;
    while (PaceFenceCount > 1)
    {
        s64 now = PaceNowNs();
        s64 staleAt = PaceFenceNs[0] + PaceStaleNs;
        if (now >= staleAt)
        {
            PopPaceFences(1);
            PaceLog.Stale++;
            continue;
        }
        if (now >= deadline)
        {
            PaceLog.Timeouts++;
            break;
        }

        GLenum result = glClientWaitSync(PaceFences[0], flags, (GLuint64)(std::min(deadline, staleAt) - now));
        flags = 0;
        if (result != GL_TIMEOUT_EXPIRED)
            PopPaceFences(1);
    }
    s64 waited = PaceNowNs() - start;
    PaceLog.WaitNs += waited;
    PaceLog.MaxWaitNs = std::max(PaceLog.MaxWaitNs, waited);
}

// Returns each failing guard as an AdaptiveWhy_* bit, 0 when the render can be left out; mirrors ComputeRenderer::CanSkipForPace.
u32 GLRenderer::AdaptiveSkipGuards(const GPU& gpu, bool keep, bool captured, u32 drawWhy) const noexcept
{
    u32 captureCnt = gpu.GPU2D_A.CaptureCnt;
    bool captureArmed = (captureCnt & (1u << 31)) && ((captureCnt >> 29) & 0x3) != 1;
    u32 why = drawWhy;
    if (gpu.VCount != 215 || AdaptiveRedraw)
        why |= 1u << AdaptiveWhy_Line;
    if (DepthWanted)
        why |= 1u << AdaptiveWhy_DepthWanted;
    if (keep)
        why |= 1u << AdaptiveWhy_Keep;
    if (captured)
        why |= 1u << AdaptiveWhy_Captured;
    if (captureArmed)
        why |= 1u << AdaptiveWhy_CaptureArmed;
    if (!gpu.GPU3D.CanHalfCameraSkipRender())
        why |= 1u << AdaptiveWhy_HalfCam;
    if (PaceNowNs() - AdaptiveRenderNs >= 500000000)
        why |= 1u << AdaptiveWhy_Old;
    return why;
}

// A render adaptive 3D left out, drawn after all from the state latched at VBlank.
void GLRenderer::RedrawSkippedFrame(GPU& gpu)
{
    if (!AdaptiveStale)
        return;

    AdaptiveRedraw = true;
    RenderFrame(gpu);
    AdaptiveRedraw = false;
}

// Reset or savestate load: nothing to redraw; keep the left-out chunks for the next render's upload.
void GLRenderer::ResetAdaptive() noexcept
{
    AdaptiveStale = false;
    CapturedSinceRender = false;
    Cadence.Reset();
}

void GLRenderer::Blit(const GPU& gpu)
{
    // GLPace: the frame before the last must be done before this compositor is queued.
    if (gpu.GLPace != 0 || PaceFenceCount != 0)
        UpdatePace(gpu);
    // GPU::Adaptive3D: an earlier frame still unfinished means the GPU is behind
    gpu.Adaptive3DCount.Late += PaceFenceCount >= 1;
    if (gpu.GLPace != 0 && PaceFenceCount >= 2)
        WaitForPace();

#ifdef MELONADE_DEBUG_TOOLS
    // the compositor's GPU timers, which it starts through BeginGPUTimer
    if (Timers)
        Timers->BeginSet(GLTimerStats::Set_Blit);
#endif
    CurGLCompositor.RenderFrame(gpu, *this);
#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
        Timers->EndSet();
#endif

    // GLPace fence for this frame; not flushed here, the frontend's frame-end flush sends it.
    if (gpu.GLPace != 0)
    {
        if (PaceFenceCount == MaxPaceFences)
            PopPaceFences(1);
        PaceFences[PaceFenceCount] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        PaceFenceNs[PaceFenceCount++] = PaceNowNs();
        PaceLog.Frames++;
    }

    // The compositor and its hi-res capture pass were the last to read the kept frame; GL orders them before the next render.
    if (KeptColorTex)
    {
        SpareColorTex = KeptColorTex;
        KeptColorTex = 0;
    }
    if (KeptDepthOutTex)
    {
        SpareDepthOutTex = KeptDepthOutTex;
        KeptDepthOutTex = 0;
    }
    KeptDepthOutValid = false;
    KeptDepthOutCamera = {};
}

// BlitAfterReadback: line 0's readback into the early buffer, cleared by anything that changes the frame.
void GLRenderer::PrepareEarlyCaptureFrame()
{
    ReadBackCaptureFrame(EarlyPixelbufferID);
    EarlyCapture = true;
}

// At line 0 with use, the early buffer and GetLine's swap; otherwise GetLine's stays.
bool GLRenderer::TakeEarlyCaptureFrame(bool use)
{
    // this frame reads the 3D back, here or with the PrepareCaptureFrame that follows
    CapturedSinceRender |= use;

    bool early = use && EarlyCapture;
    EarlyCapture = false;
    if (early)
        std::swap(PixelbufferID, EarlyPixelbufferID);
    return early;
}

void GLRenderer::SetOutputTexture(int buffer, u32 texture)
{
    CurGLCompositor.SetOutputTexture(buffer, (GLuint) texture);
}

void GLRenderer::BindOutputTexture(int buffer)
{
    CurGLCompositor.BindOutputTexture(buffer);
}

void GLRenderer::SetOutputDepthTexture(int buffer, u32 texture)
{
    DepthWanted = texture != 0;
    CurGLCompositor.SetOutputDepthTexture(buffer, (GLuint) texture);
}

bool GLRenderer::SetupAccelDepth(DepthCamera& camera)
{
    // the depth of the frame SetupAccelFrame binds
    GLuint texture = KeptColorTex ? (KeptDepthOutValid ? KeptDepthOutTex : 0) : (DepthOutValid ? DepthOutTex : 0);
    if (!texture)
        return false;
    glBindTexture(GL_TEXTURE_2D, texture);
    camera = KeptColorTex ? KeptDepthOutCamera : DepthOutCamera;
    return true;
}

void GLRenderer::SavestateLoaded()
{
    CurGLCompositor.ResetWingHold();
    CurGLCompositor.ResetHiresCapture();
    CurGLCompositor.ResetFilter2D();
    CurGLCompositor.ResetShadow2D();
    // line 0 reads back MainFramebuffer again, as it did before the early readback
    EarlyCapture = false;
    ResetAdaptive();
    // Nothing to do: the load ends in ResetVRAMCache, so every texture and palette chunk counts as changed.
}

u32* GLRenderer::GetLine(int line)
{
    int stride = 256;

    if (line == 0)
    {
        glBindBuffer(GL_PIXEL_PACK_BUFFER, PixelbufferID);
        u8* data = (u8*)glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, 4 * stride * 192, GL_MAP_READ_BIT);
        if (data) memcpy(&Framebuffer[stride*0], data, 4*stride*192);
        glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
    }

    u64* ptr = (u64*)&Framebuffer[stride * line];
    for (int i = 0; i < stride; i+=2)
    {
        // Data is in BGRA format but we need to convert it to RGBA
        u64 redBits = (*ptr & 0x000000FC000000FC) << 16;
        u64 blueBits = (*ptr & 0x00FC000000FC0000) >> 16;

        u64 rgb = (*ptr & 0x0000FC000000FC00) | redBits | blueBits;
        u64 a = *ptr & 0xF8000000F8000000;

        *ptr++ = (rgb >> 2) | (a >> 3);
    }

    return &Framebuffer[stride * line];
}

void GLRenderer::SetupAccelFrame()
{
    // the 3D frame of the Blit's own frame, kept while the next one is drawn (see KeepFrameForBlit)
    glBindTexture(GL_TEXTURE_2D, KeptColorTex ? KeptColorTex : ColorBufferTex);
}

}
