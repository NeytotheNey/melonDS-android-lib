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


#include <string.h>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include "GLThread.h"
#include "NDS.h"
#include "GPU.h"
#include "GPU3D.h"
#include "GPU_CaptureReads.h"
#include "GPU_2DStats.h"
#include "GPU_Shadow2D.h"
#include "GPU_Threaded2D.h"

namespace melonDS
{
using Platform::Log;
using Platform::LogLevel;

// the GPU state the renderer reads during a line, which is the same for all of a job's draw calls
void GPU::Start2DJob(GPU2D::LineJob& job) noexcept
{
    job.DrawBG = false;
    job.DrawOBJ = false;
    job.Line3D = nullptr;

    job.VCount = VCount;
    job.Accelerated = GPU3D.UsesAccelLines();
    job.RenderXPos = GPU3D.GetRenderXPos();
    job.WideView = job.Accelerated && (GPU3D.GetCurrentRenderer().GetOutputWidth() != 256 || GPU3D.WideCheck > 256);
    // The field edge carry for this frame; the rule only reads unit A on the top screen (POWCNT1 bit 15).
    job.WideField = 0;
    if (job.WideView)
    {
        int mode = WideField & 3;
        if (mode == 2)
            job.WideField = 2;
        else if (ScreenSwap && (mode == 1 || (mode == 0 && WideFieldEdges)))
            job.WideField = 1;
    }
    job.Framebuffer[0] = GPU2D_Renderer->GetFramebuffer(0);
    job.Framebuffer[1] = GPU2D_Renderer->GetFramebuffer(1);
    // weather in the wings: only while unit A stays in the top screen's buffer all frame (WideWeatherFrame)
    if (job.Framebuffer[0] != Framebuffer[FrontBuffer ? 0 : 1][0].get())
        WideWeatherFrame = false;
    job.WideWeather = job.WideView && WideWeatherFrame;
    job.VRAMMap_LCDC = VRAMMap_LCDC;
    job.ScreensEnabled = ScreensEnabled;
    // Only when the compositor pass would run; at 1x it always skips, so the record copy would be wasted.
    job.HiresCapture = job.Accelerated && HiresCapture && GPU3D.GetCurrentRenderer().RunsHiresCapture(HiresCaptureDebug);
    job.EngineBNoHold = EngineBNoHold;

    // A queued job reads palette and OAM from a copy so CPU writes don't wait for the 2D thread.
    bool heldB = Is2DJobDeferred(job) && HeldEngineBQueued();
    if (!Is2DJobQueued(job) || (Is2DJobDeferred(job) && !heldB))
    {
        job.Palette = Palette;
        job.OAM = OAM;
        job.PaletteB = Palette;
        job.OAMB = OAM;
        return;
    }

    Threaded2DState::PalOAMCopy& copy = Threaded2D->PalOAM[Cur2DPalOAM()];
    job.Palette = heldB ? Palette : copy.Palette;
    job.OAM = heldB ? OAM : copy.OAM;
    job.PaletteB = copy.Palette;
    job.OAMB = copy.OAM;
}

// The palette and OAM copy for the next queued job, made now if written since the last one.
u32 GPU::Cur2DPalOAM() noexcept
{
    Threaded2DState& state = *Threaded2D;
    u32 queued = Jobs2DEnd;
    if (PalOAMWritten)
    {
        // Reuse the oldest copy once the jobs that read it are drawn.
        u32 next = (state.PalOAMCur + 1) % PalOAMCopies;
        u32 done = Jobs2DDone.load(std::memory_order_acquire);
        if (state.PalOAMUntil[next] - done - 1 < queued - done)
        {
            Wait2DJobs(state.PalOAMUntil[next]);
            // which can draw hidden jobs here and take them back (HeldTo2DThread bit 16)
            queued = Jobs2DEnd;
        }

        memcpy(state.PalOAM[next].Palette, Palette, sizeof(Palette));
        memcpy(state.PalOAM[next].OAM, OAM, sizeof(OAM));
        state.PalOAMCur = next;
        PalOAMWritten = false;
    }

    // A job taken back later leaves its count here; that only keeps the copy longer than needed.
    state.PalOAMUntil[state.PalOAMCur] = queued + 1;
    return state.PalOAMCur;
}

// for DrawScanline(line): call after PreDrawScanline, before PostDrawScanline
void GPU::Snapshot2DScanline(GPU2D::LineJob& job, u32 line) noexcept
{
    MakeVRAMFlat_2DBGCoherent(line);

    job.DrawBG = true;
    job.Line = line;
    job.BG[0] = GPU2D_A.State();
    job.BG[1] = GPU2D_B.State();

    // the GPU 2D shadow (Sharper rotated 2D setting or debug.melonade.gpu2d), see GPU_Shadow2D.h
    if (Shadow2D)
        Shadow2D->NoteLine(job, PaletteDirty, job.WideView || GPU3D.WideCheck);

    // debug only, see GPU_2DStats.h
    if (Stats2D)
        Stats2D->NoteLine(job);

    // debug only, see GPU_CaptureReads.h. counted here as the line may be drawn on the 2D thread
    if (CapReads && ((job.BG[0].DispCnt >> 16) & 0x3) == 2 && (job.VRAMMap_LCDC & (1 << ((job.BG[0].DispCnt >> 18) & 0x3))))
        CapReads->NoteDisplayLine((job.BG[0].DispCnt >> 18) & 0x3, job.VCount);

    // Unit A's 3D line: always with the software renderer, and for capture with the GL ones (GetLine maps a buffer).
    if (!job.Accelerated)
        job.Line3D = GPU3D.GetLine(line);
    else if (GPU2D_A.CaptureLatch && (((GPU2D_A.CaptureCnt >> 29) & 0x3) != 1))
    {
        if (Is2DJobDeferred(job))
        {
            job.Fetch3DLine = true;
            job.Abort3DLine = GPU3D.AbortFrame;
            CaptureHeldThisFrame = true;
        }
        else
        {
            job.Line3D = GPU3D.GetLine(line);
            // hi-res capture only reads it to tell whether this 3D line was blank
            job.Abort3DLine = GPU3D.AbortFrame;
        }
    }

    // the 3D renderer reuses its line buffer, so a queued job keeps a copy
    if (job.Line3D && Is2DJobQueued(job))
    {
        memcpy(job.Line3DBuffer, job.Line3D, sizeof(job.Line3DBuffer));
        job.Line3D = job.Line3DBuffer;
    }

    // VRAM display (mode 2, unit A only) reads LCDC banks when the line is drawn, so writes to them must wait.
    if (Is2DJobQueued(job) && ((job.BG[0].DispCnt >> 16) & 0x3) == 2)
        Queued2DReadsLCDC = true;

    // display mode 3 and capture source B can read the display FIFO
    if (GPU2D_A.UsesFIFO())
        memcpy(job.DispFIFOBuffer, GPU2D_A.DispFIFOBuffer, sizeof(job.DispFIFOBuffer));
}

// for DrawSprites(line): call after PostDrawScanline (or ResetOBJMosaicCounters for line 0)
void GPU::Snapshot2DSprites(GPU2D::LineJob& job, u32 line) noexcept
{
    MakeVRAMFlat_2DOBJCoherent(line);

    job.DrawOBJ = true;
    job.SpriteLine = line;
    job.OBJ[0] = GPU2D_A.State();
    job.OBJ[1] = GPU2D_B.State();

    // the GPU 2D shadow (Sharper rotated 2D setting or debug.melonade.gpu2d), see GPU_Shadow2D.h
    if (Shadow2D)
        Shadow2D->NoteSprites(job, OAMDirty);

    // debug only, see GPU_2DStats.h
    if (Stats2D)
        Stats2D->NoteSprites(job);
}


static inline void CPURelax() noexcept
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield");
#endif
}

// Spins until done() or the time is up, reading the clock every few rounds (on ARM a yield is cheaper).
template <typename F>
static bool SpinUntil(F done, u32 limitUs, bool readLess = false) noexcept
{
#if defined(__aarch64__) || defined(__arm__)
    const int rounds = readLess ? 512 : 64;
#else
    // pause takes 35-140 cycles, so fewer
    const int rounds = readLess ? 128 : 64;
#endif
    auto start = std::chrono::steady_clock::now();
    for (;;)
    {
        for (int i = 0; i < rounds; i++)
        {
            if (done()) return true;
            CPURelax();
        }

        if (std::chrono::steady_clock::now() - start >= std::chrono::microseconds(limitUs))
            return false;
    }
}

void GPU::SetThreaded2D(bool threaded) noexcept
{
    if (threaded == IsThreaded2D())
        return;

    if (threaded)
        Start2DThread();
    else
        Stop2DThread();
}

Platform::Thread* GPU::Get2DThread() const noexcept
{
    return Threaded2D ? Threaded2D->Thread : nullptr;
}

void GPU::Start2DThread() noexcept
{
    // the counts are equal here (nothing is queued while threaded 2D is off), so the thread starts idle
    Threaded2D = std::make_unique<Threaded2DState>();
    PalOAMWritten = true;
    Threaded2D->Thread = Platform::Thread_Create([this]() { Run2DThread(); }, "GPU2DThread");
    if (!Threaded2D->Thread)
    {
        // nothing would ever draw the queued lines, so stay with drawing them at HBlank
        Threaded2D.reset();
        Log(LogLevel::Error, "GPU2D: couldn't start the 2D thread, threaded 2D rendering stays off\n");
        return;
    }

    Log(LogLevel::Info, "GPU2D: threaded 2D rendering on\n");
}

void GPU::Stop2DThread() noexcept
{
    if (!Threaded2D)
        return;

    // the thread only ever waits for work, so it can always be woken to stop
    Sync2D();
    SyncGL();
    {
        std::lock_guard lock(Threaded2D->Mutex);
        Threaded2D->Stopping.store(true, std::memory_order_relaxed);
    }
    Threaded2D->WorkWake.notify_one();

    Platform::Thread_Wait(Threaded2D->Thread);
    Platform::Thread_Free(Threaded2D->Thread);
    Threaded2D.reset();

    Log(LogLevel::Info, "GPU2D: threaded 2D rendering off\n");
}

void GPU::Run2DThread() noexcept
{
    Threaded2DState& state = *Threaded2D;
    u32 done = Jobs2DDone.load(std::memory_order_relaxed);
    bool frameDone = true;
    bool spinLess = false;

    while (Wait2DWork(done, frameDone ? Spin2DWorkVBlankUs : Spin2DWorkFrameUs, spinLess))
    {
        // acquire: the jobs counted so far are fully written
        u32 queued = Jobs2DQueued.load(std::memory_order_acquire);
        while (done != queued)
        {
            const GPU2D::LineJob& job = *state.JobPtr[done % Ring2DSize];
            u32 engines = state.JobEngines[done % Ring2DSize];
            GPU2D_Renderer->RunJob(job, engines & (GPU2D::Renderer2D::EngineA | GPU2D::Renderer2D::EngineB));
            if (engines & Job2DKeepsCapture)
                KeepHiresCaptureDst();
            // After line 191 the next job is the next frame's line 0; not after a held engine B part, whose engine A part can follow.
            frameDone = (engines & Job2DBatched)
                || ((engines & GPU2D::Renderer2D::EngineA) && (!job.DrawBG || job.Line == 191));
            spinLess = (engines & Job2DSpinLess) != 0;
            done++;

            Jobs2DDone.store(done, std::memory_order_seq_cst);
            if (state.SyncSleepers.load(std::memory_order_seq_cst) > 0
                && (s32)(done - state.SyncTarget.load(std::memory_order_seq_cst)) >= 0)
            {
                std::lock_guard lock(state.Mutex);
                state.SyncWake.notify_all();
            }
        }
    }
}

// On the 2D thread: wait until more than done jobs are queued, spinning up to spinUs; false means stop.
bool GPU::Wait2DWork(u32 done, u32 spinUs, bool spinLess) noexcept
{
    Threaded2DState& state = *Threaded2D;
    auto ready = [&]()
    {
        return Jobs2DQueued.load(std::memory_order_acquire) != done || state.Stopping.load(std::memory_order_relaxed);
    };

    if (!SpinUntil(ready, spinUs, spinLess))
    {
        // seq_cst pairs with Publish2DJobs: either it sees WorkSleeping and wakes us, or we see its jobs
        std::unique_lock lock(state.Mutex);
        state.WorkSleeping.store(true, std::memory_order_seq_cst);
        while (Jobs2DQueued.load(std::memory_order_seq_cst) == done && !state.Stopping.load(std::memory_order_relaxed))
            state.WorkWake.wait(lock);
        state.WorkSleeping.store(false, std::memory_order_relaxed);
    }

    return !state.Stopping.load(std::memory_order_relaxed);
}

// waits until the 2D thread has drawn `count` jobs, where Sync2D waits for all the queued ones
void GPU::Wait2DJobs(u32 count) noexcept
{
    if (!Threaded2D)
        return;

    // Hidden jobs go first; if the 2D thread is done with the rest, draw them here, as waking it costs more.
    u32 published = Jobs2DQueued.load(std::memory_order_relaxed);
    if ((s32)(count - published) > 0)
    {
        // Only on the thread that queued them; another thread's barrier (a savestate) shows them instead.
        Threaded2DState& state = *Threaded2D;
        if (Jobs2DDone.load(std::memory_order_acquire) == published && state.HiddenBy == std::this_thread::get_id())
        {
            for (u32 i = published; i != Jobs2DEnd; i++)
                GPU2D_Renderer->RunJob(*state.JobPtr[i % Ring2DSize], state.JobEngines[i % Ring2DSize] & (GPU2D::Renderer2D::EngineA | GPU2D::Renderer2D::EngineB));
            Jobs2DEnd = published;
            return;
        }
        Publish2DJobs();
    }
    WaitDrawn2DJobs(count, Spin2DSyncUs);
}

// The wait of Wait2DJobs for jobs the 2D thread was shown, from any thread.
void GPU::WaitDrawn2DJobs(u32 count, u32 spinUs) const noexcept
{
    // the counts wrap, so this compares the distance
    auto reached = [&]() { return (s32)(Jobs2DDone.load(std::memory_order_acquire) - count) >= 0; };

    if (SpinUntil(reached, spinUs, (HeldTo2DThread & 16) != 0))
        return;

    Threaded2DState& state = *Threaded2D;
    std::unique_lock lock(state.Mutex);
    auto arm = [&]()
    {
        u32 target = state.SyncTarget.load(std::memory_order_relaxed);
        if (state.SyncSleepers.load(std::memory_order_relaxed) == 0
            || (s32)(count - target) < 0
            || (s32)(Jobs2DDone.load(std::memory_order_seq_cst) - target) >= 0)
            state.SyncTarget.store(count, std::memory_order_seq_cst);
    };

    arm();
    state.SyncSleepers.fetch_add(1, std::memory_order_seq_cst);
    for (;;)
    {
        // This load follows arm()'s store in the seq_cst order, so the 2D thread sees the target or we see its count.
        if ((s32)(Jobs2DDone.load(std::memory_order_seq_cst) - count) >= 0)
            break;

        state.SyncWake.wait(lock);
        arm();
    }
    state.SyncSleepers.fetch_sub(1, std::memory_order_relaxed);
}

GPU2D::LineJob& GPU::Begin2DJob() noexcept
{
    // A VCount write can bring back visible lines before line 215, so the late Blit reads this frame's lines first.
    if (BlitPending || BlitAfter3DPending)
        Sync2D(CapFlush_LateBlit);
    // A queued Blit still reads the buffers that such a line draws into.
    if (GLBlitTicket && VCount < 192) [[unlikely]]
        GLWorker->WaitFor(GLThread::Reason_Buffers, GLBlitTicket);

    GPU2D::LineJob* job = &Job2D;

    if (GPU2D_A.CaptureLatch && DeferCapture2D && GPU3D.IsRendererAccelerated())
    {
        // display capture with GL: held until line 192 (see above SetThreaded2D)
        job = BeginDeferred2DJob();
    }
    else
    {
        // held lines are drawn before any line that isn't
        if (Deferred2DPending)
            Flush2DDeferred(CapFlush_NotHeld);

        if (Threaded2D)
        {
            if (VCount == 262 && !Is2DRingBusy())
            {
                // Line 262's sprites: drawn here while the thread is idle, which saves FinishFrame's wait and a wake.
            }
            else if (!GPU2D_A.CaptureLatch)
            {
                // the next ring slot, once the thread is done with the job that used it last
                u32 queued = Jobs2DEnd;
                if (queued - Jobs2DDone.load(std::memory_order_acquire) >= Ring2DSize)
                {
                    Wait2DJobs(queued - Ring2DSize + 1);
                    queued = Jobs2DEnd;
                }

                job = &Threaded2D->Jobs[queued % Ring2DSize];
            }
            else
            {
                // display capture: drawn here, after the lines queued before it
                Sync2D(CapFlush_NotHeld);
            }
        }
    }

    Start2DJob(*job);
    return *job;
}

// A frame holds at most 192 lines; after a VCount skip, line 262's sprite job would be the 193rd.
static constexpr u32 Deferred2DSize = 192;

GPU2D::LineJob* GPU::BeginDeferred2DJob() noexcept
{
    // Lines queued at 192 are in the buffer this restarts; Begin2DJob has already synced, so this is a safeguard.
    if (Held2DQueued)
        Held2DDone();

    // Draw lines queued before it first; only the ring, so the held lines stay held.
    if (Is2DRingBusy() && (!Deferred2DPending || !HeldEngineBQueued()))
        Wait2DJobs(Jobs2DEnd);

    if (!Deferred2DJobs)
        Deferred2DJobs = std::make_unique<GPU2D::LineJob[]>(Deferred2DSize);

    // a flush waits for the ring, so no slot points at the buffer when it starts over
    if (Deferred2DEnd == Deferred2DSize)
        Flush2DDeferred(CapFlush_Full);
    if (!Deferred2DPending)
        Deferred2DEnd = 0;

    // DoCapture writes an LCDC bank and capture source B can read one, so LCDC writes must sync
    Queued2DReadsLCDC = true;

    GPU2D::LineJob* job = &Deferred2DJobs[Deferred2DEnd];
    job->Fetch3DLine = false;
    job->EngineBDrawn = false;
    return job;
}

// Draws the held display capture lines in order, as StartHBlank would have.
void GPU::Flush2DDeferred(u8 flushCause) noexcept
{
    if (Deferred2DPending && Is2DRingBusy())
        Wait2DJobs(Jobs2DEnd);

    // debug only, see GPU_CaptureReads.h
    if (CapReads && Deferred2DPending)
        NoteCaptureFlush(flushCause);

    for (u32 i = Deferred2DEnd - Deferred2DPending; i < Deferred2DEnd; i++)
    {
        GPU2D::LineJob& job = Deferred2DJobs[i];

        // The first line with a 3D line maps the GL readback buffer (GetLine(0)); the rest read the renderer's copy.
        if (job.Fetch3DLine)
        {
            bool timeMap = CapReads && job.Line == 0 && !job.Abort3DLine;
            if (timeMap)
                NoteCaptureMap(false);
            job.Line3D = GPU3D.GetLine(job.Line, job.RenderXPos, job.Abort3DLine);
            if (timeMap)
                NoteCaptureMap(true);
        }

        GPU2D_Renderer->RunJob(job, job.EngineBDrawn ? (u32)GPU2D::Renderer2D::EngineA : (GPU2D::Renderer2D::EngineA | GPU2D::Renderer2D::EngineB));
    }

    Deferred2DPending = 0;
}

void GPU::End2DJob(GPU2D::LineJob& job) noexcept
{
    if (!Is2DJobQueued(job))
    {
        GPU2D_Renderer->RunJob(job);
        return;
    }

    if (Is2DJobDeferred(job))
    {
        // Debug only, see GPU_CaptureReads.h; here, not at the BG snapshot, as the sprite snapshot can be a barrier too.
        if (CapReads && job.DrawBG)
            CapReads->NoteHeldLine(job.BG[0].CaptureCnt, job.BG[0].CaptureLatch, job.VCount, job.VRAMMap_LCDC);

        // Engine B's part draws when an unheld line would, so a held job only has engine A's part left.
        if (EngineBNoHold)
        {
            job.EngineBDrawn = true;
            if (HeldEngineBQueued())
            {
                // HeldTo2DThread bit 16: show the 2D thread jobs every Batch2DLines lines, so it sleeps between.
                bool batch = HeldTo2DThread & 16;
                Queue2DJob(job, GPU2D::Renderer2D::EngineB | (batch ? Job2DBatched : 0),
                           !batch || VCount >= 191 || Jobs2DEnd + 1 - Jobs2DQueued.load(std::memory_order_relaxed) >= Batch2DLines);
            }
            else
                GPU2D_Renderer->RunJob(job, GPU2D::Renderer2D::EngineB);
        }

        Deferred2DEnd++;
        Deferred2DPending++;
        return;
    }

    Queue2DJob(job, GPU2D::Renderer2D::EngineA | GPU2D::Renderer2D::EngineB);
}

// puts a job's draw in the next ring slot: a ring job, or with HeldTo2DThread a part of a held one
void GPU::Queue2DJob(const GPU2D::LineJob& job, u32 engines, bool publish) noexcept
{
    Threaded2DState& state = *Threaded2D;
    u32 queued = Jobs2DEnd;
    // ring jobs waited for their slot in Begin2DJob. the wait can take hidden jobs back
    if (queued - Jobs2DDone.load(std::memory_order_acquire) >= Ring2DSize)
    {
        Wait2DJobs(queued - Ring2DSize + 1);
        queued = Jobs2DEnd;
    }

    state.JobPtr[queued % Ring2DSize] = &job;
    state.JobEngines[queued % Ring2DSize] = engines | ((HeldTo2DThread & 16) ? Job2DSpinLess : 0);
    Jobs2DEnd = queued + 1;
    if (!publish)
        state.HiddenBy = std::this_thread::get_id();

    if (publish)
        Publish2DJobs();
}

// shows the 2D thread the jobs put in the ring so far
void GPU::Publish2DJobs() noexcept
{
    Threaded2DState& state = *Threaded2D;
    // Release (jobs written before the count) and seq_cst to pair with WorkSleeping, so a sleeper sees jobs or is woken.
    Jobs2DQueued.store(Jobs2DEnd, std::memory_order_seq_cst);
    if (state.WorkSleeping.load(std::memory_order_seq_cst))
    {
        std::lock_guard lock(state.Mutex);
        state.WorkWake.notify_one();
    }
}

// HeldTo2DThread bit 2: at line 192 queue the held lines for the 2D thread; 3D lines are fetched here (GL context).
bool GPU::Queue2DDeferred() noexcept
{
    // CAPREADS counts on the emulator thread, also in DoCapture
    if (!(HeldTo2DThread & 2) || !Threaded2D || !Deferred2DPending || CapReads)
        return false;

    // The Blit's kept bank must be written only by capture lines until Held2DDone: LCDC mode makes writes and remaps sync.
    u32 first = Deferred2DEnd - Deferred2DPending;
    if (HiresCapRecord && HiresCapRecord->DstMask && !(VRAMMap_LCDC & (1 << ((HiresCapRecord->Layout >> 16) & 0x3))))
        return false;
    bool recordsCapture = false;
    for (u32 i = first; i < Deferred2DEnd; i++)
    {
        const GPU2D::LineJob& job = Deferred2DJobs[i];
        if (!job.HiresCapture || !job.DrawBG || !job.BG[0].CaptureLatch)
            continue;
        recordsCapture = true;
        if (!(job.VRAMMap_LCDC & (1 << ((job.BG[0].CaptureCnt >> 16) & 0x3))))
            return false;
    }

    // bit 32: backing off, see Held2DDone
    if ((HeldTo2DThread & 32) && HeldBackoff)
    {
        HeldBackoff--;
        HeldBackedOff++;
        if (!HeldBackoff)
            Log(LogLevel::Debug, "GPU2D: held lines go to the 2D thread at line 192 again (%u frames queued, %u drawn here so far)\n",
                HeldQueuedFrames, HeldBackedOff);
        return false;
    }

    // The emulator thread looks for a record while these lines draw, so the 2D thread mustn't make the first one.
    if (recordsCapture && !HiresCapRecord)
    {
        HiresCapRecord = std::make_unique<HiresCaptureRecord>();
        HiresCapRecord->StaleMask = NativeCapturedSincePass;
    }

    // Held parts read live palette and OAM as when built, so one copy now serves them all until the last is drawn.
    Threaded2DState& state = *Threaded2D;
    u32 copy = Cur2DPalOAM();
    Held2DWrites = 0;
    for (u32 i = first; i < Deferred2DEnd; i++)
    {
        GPU2D::LineJob& job = Deferred2DJobs[i];
        if (job.DrawBG && job.BG[0].CaptureLatch)
            Held2DWrites |= job.VRAMMap_LCDC & (1 << ((job.BG[0].CaptureCnt >> 16) & 0x3));
        // The ring may still draw this job's engine B part, which never reads Line3D, Line3DBuffer or engine A's pointers.
        if (job.Fetch3DLine)
        {
            memcpy(job.Line3DBuffer, GPU3D.GetLine(job.Line, job.RenderXPos, job.Abort3DLine), sizeof(job.Line3DBuffer));
            job.Line3D = job.Line3DBuffer;
        }

        job.Palette = state.PalOAM[copy].Palette;
        job.OAM = state.PalOAM[copy].OAM;
        if (!job.EngineBDrawn)
        {
            job.PaletteB = state.PalOAM[copy].Palette;
            job.OAMB = state.PalOAM[copy].OAM;
        }

        u32 engines = job.EngineBDrawn ? (u32)GPU2D::Renderer2D::EngineA : (GPU2D::Renderer2D::EngineA | GPU2D::Renderer2D::EngineB);
        Queue2DJob(job, engines | (i == Deferred2DEnd - 1 ? Job2DKeepsCapture : 0));
    }
    state.PalOAMUntil[copy] = Jobs2DEnd;

    Deferred2DPending = 0;
    Held2DQueued = true;
    HeldQueuedFrames++;
    return true;
}

// HeldTo2DThread bit 32 starts over.
void GPU::ResetHeldBackoff() noexcept
{
    HeldEarlyHistory = 0;
    HeldBackoff = 0;
    HeldQueuedFrames = 0;
    HeldBackedOff = 0;
}

// planned: at line 215 or the Blit (or their stand-in after a VCount write), not at an earlier barrier.
void GPU::Held2DDone(bool planned) noexcept
{
    // Bit 32: an early barrier made the emulator thread wait for the 2D thread instead of drawing at line 192.
    if (HeldTo2DThread & 32)
    {
        bool early = !planned && !HeldBlitQueued && Is2DRingBusy();
        HeldEarlyHistory = (HeldEarlyHistory << 1) | (early ? 1 : 0);
    }
    if ((HeldTo2DThread & 32) && (u32)__builtin_popcount(HeldEarlyHistory) >= HeldEarlyWaits)
    {
        HeldEarlyHistory = 0;
        HeldBackoff = HeldBackoffFrames;
        Log(LogLevel::Debug, "GPU2D: held lines waited for early, drawn at line 192 for %u frames (%u frames queued, %u drawn here so far)\n",
            HeldBackoffFrames, HeldQueuedFrames, HeldBackedOff);
    }

    Wait2DJobs(Jobs2DEnd);
    Held2DQueued = false;
    if (HeldBlitQueued)
    {
        HeldBlitQueued = false;
        HiresCaptureBlitDone();
    }
}

// Whether a Blit can be queued while the held lines still draw, which needs all of them shown to the 2D thread.
bool GPU::CanQueueHeldBlit() const noexcept
{
    return GLWorker && Jobs2DEnd == Jobs2DQueued.load(std::memory_order_relaxed);
}

}
