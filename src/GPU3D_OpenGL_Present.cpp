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
#include "GPU_Threaded2D.h"
#include "GPU3D_ComputeStats.h"
#include "GPU3D_OpenGL_Internal.h"
#include "Platform.h"
#include "WideMelon.h"

namespace melonDS
{

void GLRenderer::Stop(const GPU& gpu)
{
    OnGLNow(GLThread::Reason_State, [&]() { CurGLCompositor.Stop(gpu); });
    EarlyCapture = false;
}

void GLRenderer::SetGLThread(const GPU& gpu, GLThread* thread)
{
    Worker = thread;
    WorkerRenderTicket = 0;
    // the lines the map job converted stay so
    WorkerMapTicket = 0;
    WorkerOutputNeed = {};
    GLFrameDone(gpu);
}

// Line 192: no job that writes these runs now.
void GLRenderer::GLFrameDone(const GPU& gpu)
{
    WorkerRunsHiresCapture = CurGLCompositor.RunsHiresCapture(gpu.HiresCaptureDebug);
    WorkerFailedBits = CurGLCompositor.GetFailedBits();
}

void GLRenderer::PrepareCaptureFrame()
{
    OnGL(GLThread::Kind_Readback, [this]() { ReadBackCaptureFrame(Readback.Line0); });
    QueueCaptureMap();
}

// With a GLThread the buffer is mapped at line 0, so the wait for the GPU is over when GetLine needs it.
void GLRenderer::QueueCaptureMap() noexcept
{
    if (!Worker)
        return;
    // into the other image, as lines can still ask for the last one when line 0 doesn't
    WorkerMapTicket = Worker->Post(GLThread::Kind_Map, [this, image = Framebuffer[CurFramebuffer ^ 1]]()
    {
        Readback.Read(Readback.Line0, image, 0);
        for (int line = 0; line < 192; line++)
            ConvertLine(image, line);
    });
}

// Leaves MainFramebuffer bound for reading and DownscaleFramebuffer for drawing, with the downscaled 256x192 in it.
void GLRenderer::BlitNativeToDownscale() noexcept
{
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
}

// The downscale target is only read back, so the early readback writing it changes nothing a capture sees.
void GLRenderer::ReadBackCaptureFrame(CaptureReadback::Buffer& buffer) noexcept
{
#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
    {
        Timers->BeginSet(GLTimerStats::Set_Capture);
        Timers->Begin(GLPass::Capture);
    }
#endif
    BlitNativeToDownscale();

    glBindBuffer(GL_PIXEL_PACK_BUFFER, buffer.ID);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, DownscaleFramebuffer);
    glReadPixels(0, 0, 256, 192, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    // the map call waits for the GPU, so only hardware buffers get a fence
    Readback.NoteReadback(buffer, false);
#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
        Timers->EndSet();
#endif
}

void GLRenderer::FlushCommands()
{
    OnGL(GLThread::Kind_Readback, []() { glFlush(); });
}

// GLPace drops finished fences in order and logs once a second; a failed poll counts as done.
void GLRenderer::UpdatePace(const GPU& gpu) noexcept
{
    if (gpu.GLPace == 0)
    {
        PaceFences.Drop();
        return;
    }

    // a paused or stuck GPU leaves stale fences, which hold nothing
    s64 now = PaceNowNs();
    PaceLog.Stale += PaceFences.PollDone(now);
    PaceLog.MaxPending = std::max(PaceLog.MaxPending, PaceFences.Count);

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

// GLPace holds the thread that draws until at most one earlier frame is unfinished, 100 ms at most.
void GLRenderer::WaitForPace() noexcept
{
    s64 start = PaceNowNs();
    s64 deadline = start + 100000000;
    PaceLog.Waits++;
    if (!PaceFences.WaitUntilOneLeft(deadline, PaceLog.Stale))
        PaceLog.Timeouts++;
    s64 waited = PaceNowNs() - start;
    PaceLog.WaitNs += waited;
    PaceLog.MaxWaitNs = std::max(PaceLog.MaxWaitNs, waited);
}

// Returns each failing guard as an AdaptiveWhy_* bit, 0 when the render can be left out: the shared guards, depth and drawWhy.
u32 GLRenderer::AdaptiveSkipGuards(const GPU& gpu, bool keep, bool captured, u32 drawWhy) const noexcept
{
    u32 why = drawWhy | AdaptiveSharedWhy(gpu.VCount, AdaptiveRedraw, keep, captured, gpu.GPU2D_A.CaptureCnt,
        gpu.GPU3D.CanHalfCameraSkipRender(), PaceNowNs() - AdaptiveRenderNs);
    if (DepthWanted)
        why |= 1u << AdaptiveWhy_DepthWanted;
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
    GLBlitInputs in(gpu);
    if (!Worker)
    {
        BlitFrame(gpu, in);
        return;
    }

    in.Shadow2D = CurGLCompositor.MayDrawShadow2D(gpu, in.BackBuf);
    u64 ticket = Worker->Post(GLThread::Kind_Blit, [this, &gpu, in]()
    {
        gpu.WaitDrawn2DJobs(in.Last2DJob, Spin2DBlitUs);
        BlitFrame(gpu, in);
    });
    // the shadow uploads live 2D memory and clears its recorder's dirty pages
    if (in.Shadow2D)
        Worker->WaitFor(GLThread::Reason_Shadow2D, ticket);
}

void GLRenderer::BlitFrame(const GPU& gpu, const GLBlitInputs& in) noexcept
{
    // GLPace: the frame before the last must be done before this compositor is queued.
    if (gpu.GLPace != 0 || PaceFences.Count != 0)
        UpdatePace(gpu);
    // GPU::Adaptive3D: an earlier frame still unfinished means the GPU is behind
    gpu.Adaptive3DCount.Late += PaceFences.Count >= 1;
    if (gpu.GLPace != 0 && PaceFences.Count >= 2)
        WaitForPace();

#ifdef MELONADE_DEBUG_TOOLS
    // the compositor's GPU timers, which it starts through BeginGPUTimer
    if (Timers)
        Timers->BeginSet(GLTimerStats::Set_Blit);
#endif
    CurGLCompositor.RenderFrame(gpu, *this, in);
#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
        Timers->EndSet();
#endif

    // GLPace fence for this frame; not flushed here, the frontend's frame-end flush sends it.
    if (gpu.GLPace != 0)
    {
        PaceFences.Push();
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
    OnGL(GLThread::Kind_Readback, [this]() { ReadBackCaptureFrame(Readback.Early); });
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
    {
        // in order with the readbacks, which write the buffers' fences
        OnGL(GLThread::Kind_Readback, [this]() { std::swap(Readback.Line0, Readback.Early); });
        QueueCaptureMap();
    }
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

bool GLRenderer::PrepareDepthEffects()
{
    bool built = CurGLCompositor.PrepareDepthEffects();
    if (!DepthResolveShader && !DepthResolveFailed)
        built |= BuildDepthResolve();
    return built;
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
    if (line == 0 && WorkerMapTicket)
    {
        Worker->WaitFor(GLThread::Reason_Readback, WorkerMapTicket);
        WorkerMapTicket = 0;
        CurFramebuffer ^= 1;
        WorkerLineReady.fill(true);
    }
    else if (line == 0)
    {
        OnGLNow(GLThread::Reason_Readback, [this]() { Readback.Read(Readback.Line0, Framebuffer[CurFramebuffer], 0); });
        WorkerLineReady.fill(false);
    }

    if (WorkerLineReady[line])
        WorkerLineReady[line] = false;
    else
        ConvertLine(Framebuffer[CurFramebuffer], line);
    return &Framebuffer[CurFramebuffer][256 * line];
}

void GLRenderer::ConvertLine(u32* image, int line) noexcept
{
    int stride = 256;
    u64* ptr = (u64*)&image[stride * line];
    for (int i = 0; i < stride; i+=2)
    {
        // Data is in BGRA format but we need to convert it to RGBA
        u64 redBits = (*ptr & 0x000000FC000000FC) << 16;
        u64 blueBits = (*ptr & 0x00FC000000FC0000) >> 16;

        u64 rgb = (*ptr & 0x0000FC000000FC00) | redBits | blueBits;
        u64 a = *ptr & 0xF8000000F8000000;

        *ptr++ = (rgb >> 2) | (a >> 3);
    }
}

void GLRenderer::SetupAccelFrame()
{
    // the 3D frame of the Blit's own frame, kept while the next one is drawn (see KeepFrameForBlit)
    glBindTexture(GL_TEXTURE_2D, KeptColorTex ? KeptColorTex : ColorBufferTex);
}

}
