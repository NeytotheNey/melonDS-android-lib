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
#include "NDS.h"
#include "GPU.h"

#include "ARMJIT.h"
#include "GLThread.h"

#include "GPU2D_Soft.h"
#include "GPU3D.h"
#include "GPU_CaptureReads.h"
#include "GPU_2DStats.h"
#include "GPU_Shadow2D.h"
#include "GPU_Threaded2D.h"

namespace melonDS
{
using Platform::Log;
using Platform::LogLevel;

#define LINE_CYCLES  (355*6)
#define HBLANK_CYCLES (48+(256*6))
#define FRAME_CYCLES  (LINE_CYCLES * 263)

enum
{
    LCD_StartHBlank = 0,
    LCD_StartScanline,
    LCD_FinishFrame,
};

GPU::GPU(melonDS::NDS& nds, std::unique_ptr<Renderer3D>&& renderer3d, std::unique_ptr<GPU2D::Renderer2D>&& renderer2d) noexcept :
    NDS(nds),
    GPU2D_A(0, *this),
    GPU2D_B(1, *this),
    GPU3D(nds, renderer3d ? std::move(renderer3d) : std::make_unique<SoftRenderer>()),
    GPU2D_Renderer(renderer2d ? std::move(renderer2d) : std::make_unique<GPU2D::SoftRenderer>(*this))
{
    NDS.RegisterEventFuncs(Event_LCD, this,
    {
            MakeEventThunk(GPU, StartHBlank),
            MakeEventThunk(GPU, StartScanline),
            MakeEventThunk(GPU, FinishFrame)
    });
    NDS.RegisterEventFuncs(Event_DisplayFIFO, this, {MakeEventThunk(GPU, DisplayFIFO)});

    InitFramebuffers();
}

GPU::~GPU() noexcept
{
    // All unique_ptr fields are automatically cleaned up, but the 2D thread must stop first
    Stop2DThread();

    NDS.UnregisterEventFuncs(Event_LCD);
    NDS.UnregisterEventFuncs(Event_DisplayFIFO);
}

void GPU::ResetVRAMCache() noexcept
{
    for (int i = 0; i < 9; i++)
        VRAMDirty[i] = NonStupidBitField<128*1024/VRAMDirtyGranularity>();

    VRAMDirty_ABG.Reset();
    VRAMDirty_BBG.Reset();
    VRAMDirty_AOBJ.Reset();
    VRAMDirty_BOBJ.Reset();
    VRAMDirty_ABGExtPal.Reset();
    VRAMDirty_BBGExtPal.Reset();
    VRAMDirty_AOBJExtPal.Reset();
    VRAMDirty_BOBJExtPal.Reset();
    VRAMDirty_Texture.Reset();
    VRAMDirty_TexPal.Reset();

    memset(VRAMFlat_ABG, 0, sizeof(VRAMFlat_ABG));
    memset(VRAMFlat_BBG, 0, sizeof(VRAMFlat_BBG));
    memset(VRAMFlat_AOBJ, 0, sizeof(VRAMFlat_AOBJ));
    memset(VRAMFlat_BOBJ, 0, sizeof(VRAMFlat_BOBJ));
    memset(VRAMFlat_ABGExtPal, 0, sizeof(VRAMFlat_ABGExtPal));
    memset(VRAMFlat_BBGExtPal, 0, sizeof(VRAMFlat_BBGExtPal));
    memset(VRAMFlat_AOBJExtPal, 0, sizeof(VRAMFlat_AOBJExtPal));
    memset(VRAMFlat_BOBJExtPal, 0, sizeof(VRAMFlat_BOBJExtPal));
    memset(VRAMFlat_Texture, 0, sizeof(VRAMFlat_Texture));
    memset(VRAMFlat_TexPal, 0, sizeof(VRAMFlat_TexPal));
}

void GPU::Reset() noexcept
{
    Sync2D();
    SyncGL();
    if (GPU2D_Renderer)
        GPU2D_Renderer->DropWeatherSprites();
    CaptureHeldThisFrame = false;

    VCount = 0;
    NextVCount = -1;
    TotalScanlines = 0;

    DispStat[0] = 0;
    DispStat[1] = 0;
    VMatch[0] = 0;
    VMatch[1] = 0;

    memset(Palette, 0, 2*1024);
    memset(OAM, 0, 2*1024);
    PalOAMWritten = true;

    memset(VRAM_A, 0, 128*1024);
    memset(VRAM_B, 0, 128*1024);
    memset(VRAM_C, 0, 128*1024);
    memset(VRAM_D, 0, 128*1024);
    memset(VRAM_E, 0,  64*1024);
    memset(VRAM_F, 0,  16*1024);
    memset(VRAM_G, 0,  16*1024);
    memset(VRAM_H, 0,  32*1024);
    memset(VRAM_I, 0,  16*1024);

    memset(VRAMCNT, 0, 9);
    VRAMSTAT = 0;

    VRAMMap_LCDC = 0;

    memset(VRAMMap_ABG, 0, sizeof(VRAMMap_ABG));
    memset(VRAMMap_AOBJ, 0, sizeof(VRAMMap_AOBJ));
    memset(VRAMMap_BBG, 0, sizeof(VRAMMap_BBG));
    memset(VRAMMap_BOBJ, 0, sizeof(VRAMMap_BOBJ));

    memset(VRAMMap_ABGExtPal, 0, sizeof(VRAMMap_ABGExtPal));
    VRAMMap_AOBJExtPal = 0;
    memset(VRAMMap_BBGExtPal, 0, sizeof(VRAMMap_BBGExtPal));
    VRAMMap_BOBJExtPal = 0;

    memset(VRAMMap_Texture, 0, sizeof(VRAMMap_Texture));
    memset(VRAMMap_TexPal, 0, sizeof(VRAMMap_TexPal));

    VRAMMap_ARM7[0] = 0;
    VRAMMap_ARM7[1] = 0;

    memset(VRAMPtr_ABG, 0, sizeof(VRAMPtr_ABG));
    memset(VRAMPtr_AOBJ, 0, sizeof(VRAMPtr_AOBJ));
    memset(VRAMPtr_BBG, 0, sizeof(VRAMPtr_BBG));
    memset(VRAMPtr_BOBJ, 0, sizeof(VRAMPtr_BOBJ));

    size_t fbsize;
    if (GPU3D.UsesAccelLines())
        fbsize = GPU2D::AccelFramebufferWords;
    else
        fbsize = 256 * 192;

    for (size_t i = 0; i < fbsize; i++)
    {
        Framebuffer[0][0][i] = 0xFFFFFFFF;
        Framebuffer[1][0][i] = 0xFFFFFFFF;
    }
    for (size_t i = 0; i < fbsize; i++)
    {
        Framebuffer[0][1][i] = 0xFFFFFFFF;
        Framebuffer[1][1][i] = 0xFFFFFFFF;
    }

    GPU2D_A.Reset();
    GPU2D_B.Reset();
    GPU3D.Reset();

    int backbuf = FrontBuffer ? 0 : 1;
    GPU2D_Renderer->SetFramebuffer(Framebuffer[backbuf][1].get(), Framebuffer[backbuf][0].get());

    ResetVRAMCache();
    ResetHiresCapture();
    ResetHeldBackoff();
    if (CapReads)
        CapReads->DropAll();
    if (Stats2D)
        Stats2D->Reset();
    if (Shadow2D)
    {
        Shadow2D->Reset();
        // the state blocks start out as no frame's (the fill above made them all ones)
        if (GPU3D.UsesAccelLines())
        {
            for (int buf = 0; buf < 2; buf++)
                for (int screen = 0; screen < 2; screen++)
                    memset(&Framebuffer[buf][screen][GPU2D::AccelShadowStateStart], 0, GPU2D::ShadowStateWords * 192 * 4);
        }
    }

    OAMDirty = 0x3;
    PaletteDirty = 0xF;

    Hash2DFrame = 0;
}

void GPU::Stop() noexcept
{
    Sync2D();
    SyncGL();

    int fbsize;
    if (GPU3D.UsesAccelLines())
        fbsize = GPU2D::AccelFramebufferWords;
    else
        fbsize = 256 * 192;

    memset(Framebuffer[0][0].get(), 0, fbsize*4);
    memset(Framebuffer[0][1].get(), 0, fbsize*4);
    memset(Framebuffer[1][0].get(), 0, fbsize*4);
    memset(Framebuffer[1][1].get(), 0, fbsize*4);

    GPU3D.Stop(*this);
}

void GPU::DoSavestate(Savestate* file) noexcept
{
    Sync2D(CapFlush_Savestate);
    SyncGL();
    if (!file->Saving && GPU2D_Renderer)
        GPU2D_Renderer->DropWeatherSprites();

    if (CapReads && file->Saving)
        CapReads->NoteSavestate();

    file->Section("GPUG");

    file->Var16(&VCount);
    file->Var32(&NextVCount);
    file->Var16(&TotalScanlines);

    file->Var16(&DispStat[0]);
    file->Var16(&DispStat[1]);
    file->Var16(&VMatch[0]);
    file->Var16(&VMatch[1]);

    file->VarArray(Palette, 2*1024);
    file->VarArray(OAM, 2*1024);

    file->VarArray(VRAM_A, 128*1024);
    file->VarArray(VRAM_B, 128*1024);
    file->VarArray(VRAM_C, 128*1024);
    file->VarArray(VRAM_D, 128*1024);
    file->VarArray(VRAM_E,  64*1024);
    file->VarArray(VRAM_F,  16*1024);
    file->VarArray(VRAM_G,  16*1024);
    file->VarArray(VRAM_H,  32*1024);
    file->VarArray(VRAM_I,  16*1024);

    file->VarArray(VRAMCNT, 9);
    file->Var8(&VRAMSTAT);

    file->Var32(&VRAMMap_LCDC);

    file->VarArray(VRAMMap_ABG, sizeof(VRAMMap_ABG));
    file->VarArray(VRAMMap_AOBJ, sizeof(VRAMMap_AOBJ));
    file->VarArray(VRAMMap_BBG, sizeof(VRAMMap_BBG));
    file->VarArray(VRAMMap_BOBJ, sizeof(VRAMMap_BOBJ));

    file->VarArray(VRAMMap_ABGExtPal, sizeof(VRAMMap_ABGExtPal));
    file->Var32(&VRAMMap_AOBJExtPal);
    file->VarArray(VRAMMap_BBGExtPal, sizeof(VRAMMap_BBGExtPal));
    file->Var32(&VRAMMap_BOBJExtPal);

    file->VarArray(VRAMMap_Texture, sizeof(VRAMMap_Texture));
    file->VarArray(VRAMMap_TexPal, sizeof(VRAMMap_TexPal));

    file->Var32(&VRAMMap_ARM7[0]);
    file->Var32(&VRAMMap_ARM7[1]);

    if (!file->Saving)
    {
        PalOAMWritten = true;

        for (int i = 0; i < 0x20; i++)
            VRAMPtr_ABG[i] = GetUniqueBankPtr(VRAMMap_ABG[i], i << 14);
        for (int i = 0; i < 0x10; i++)
            VRAMPtr_AOBJ[i] = GetUniqueBankPtr(VRAMMap_AOBJ[i], i << 14);
        for (int i = 0; i < 0x8; i++)
            VRAMPtr_BBG[i] = GetUniqueBankPtr(VRAMMap_BBG[i], i << 14);
        for (int i = 0; i < 0x8; i++)
            VRAMPtr_BOBJ[i] = GetUniqueBankPtr(VRAMMap_BOBJ[i], i << 14);
    }

    GPU2D_A.DoSavestate(file);
    GPU2D_B.DoSavestate(file);
    GPU3D.DoSavestate(file);

    if (!file->Saving)
    {
        ResetVRAMCache();
        // nothing hi-res is saved: the copies are dropped and rebuild from native source B
        ResetHiresCapture();
        ResetHeldBackoff();
        if (CapReads)
            CapReads->DropAll();
        if (Stats2D)
            Stats2D->Reset();
        if (Shadow2D)
            Shadow2D->Reset();
        GPU3D.GetCurrentRenderer().SavestateLoaded();
    }
}

void GPU::SetCaptureReadLogging(bool enable) noexcept
{
    // DoCapture counts in it, and the 2D thread may be running one (HeldTo2DThread)
    Sync2D();
    if (enable && !CapReads)
        CapReads = std::make_unique<CaptureReadCounter>();
    else if (!enable)
        CapReads.reset();
}

void GPU::Set2DStatsLogging(bool enable) noexcept
{
    if (enable && !Stats2D)
        Stats2D = std::make_unique<GPU2DStats>();
    else if (!enable)
        Stats2D.reset();
}

void GPU::SetShadow2D(int mode, bool log, bool check, int wide) noexcept
{
    // nothing it records may be half a frame's when it starts or stops
    Sync2D();
    SyncGL();
    if (mode <= 0)
    {
        Shadow2D.reset();
        return;
    }
    if (!Shadow2D)
        Shadow2D = std::make_unique<Shadow2DRecorder>();
    Shadow2D->Mode = mode >= 3 ? 3 : mode >= 2 ? 2 : 1;
    Shadow2D->Logging = log || check;
    Shadow2D->Check = check;
    Shadow2D->Wide = wide;
    Shadow2D->Reset();
}

void GPU::SetShadow2DWide(u32 modes, u32 left, u32 right) noexcept
{
    if (!Shadow2D)
        return;
    Shadow2D->WideModes = modes;
    Shadow2D->WideLeft = left;
    Shadow2D->WideRight = right;
    Shadow2D->WideUnit = 0;
    Shadow2D->WideWings = false;
    Shadow2D->WideMap.clear();
    Shadow2D->WideMapSet.clear();
}

void GPU::SetShadow2DWideMap(u32 unit, u32 modes, u32 left, u32 right, u32 mapStart, const std::vector<u16>& map, const std::vector<bool>& mapSet) noexcept
{
    if (!Shadow2D)
        return;
    Shadow2D->WideModes = modes;
    Shadow2D->WideLeft = left;
    Shadow2D->WideRight = right;
    Shadow2D->WideUnit = unit;
    Shadow2D->WideWings = true;
    Shadow2D->WideMapStart = mapStart;
    Shadow2D->WideMap = map;
    Shadow2D->WideMapSet = mapSet;
}

// Out of line because GPU.h can't see NDS; the CPU is stopped during ARM9 DMA, which tells DMA from CPU.
void GPU::NoteCaptureRead(u32 bank, u32 addr) noexcept
{
    CapReads->NoteRead(bank, addr, (NDS.CPUStop & CPUStop_DMA9) != 0, VCount);
}

void GPU::NoteCaptureWrite(u32 bank, u32 addr) noexcept
{
    CapReads->NoteWrite(bank, addr);
}

void GPU::NoteCaptureBarrier() noexcept
{
    CapReads->NoteBarrier();
}

void GPU::NoteCaptureDMA(u32 channel, bool ndma, u32 mode, u32 src, u32 dst, u32 words, u32 wordSize, bool repeat) noexcept
{
    CapReads->NoteDMA(channel, ndma, mode, src, dst, words, wordSize, repeat, VCount);
}

void GPU::NoteCaptureDMARun(u32 channel, bool ndma, u32 mode, u32 src, u32 dst, u32 words, u32 wordSize, bool repeat) noexcept
{
    CapReads->NoteDMARun(channel, ndma, mode, src, dst, words, wordSize, repeat);
}

// A CPU or DMA write to a flat copy's bank; with the JIT, R15 is only about where the block started.
void GPU::NoteCaptureFlatWrite(u32 tracker, u32 offset, u32 size, bool changed) noexcept
{
    CapReads->NoteFlatWrite(tracker, offset, size, changed, (NDS.CPUStop & CPUStop_DMA9) != 0, NDS.ARM9.R[15]);
}

// each check of the flat copies. the lines held right now are the ones the check's barrier draws
void GPU::NoteCaptureFlatCheck(const CaptureFlatDirty* dirty, u32 count) noexcept
{
    const GPU2D::LineJob* held = Deferred2DPending ? &Deferred2DJobs[Deferred2DEnd - Deferred2DPending] : nullptr;
    CapReads->NoteFlatCheck(*this, dirty, count, held, Deferred2DPending, EngineBNoHold);
}

// Before held lines are drawn: what asked, when, and whether the 3D readback line is among them.
void GPU::NoteCaptureFlush(u8 flushCause) noexcept
{
    if (flushCause == CapFlush_Read)
        flushCause = (NDS.CPUStop & CPUStop_DMA9) ? CapFlush_ReadDMA : CapFlush_ReadARM9;

    bool maps = false;
    for (u32 i = Deferred2DEnd - Deferred2DPending; i < Deferred2DEnd; i++)
    {
        const GPU2D::LineJob& job = Deferred2DJobs[i];
        maps = maps || (job.Fetch3DLine && job.Line == 0 && !job.Abort3DLine);
    }

    CapReads->NoteFlush(flushCause, VCount, Deferred2DPending, maps);
}

// Around the readback map: its time and, in compute debug builds, the wait and spin CAPWAIT sums.
void GPU::NoteCaptureMap(bool end) noexcept
{
    s64 waitNs = 0, spinNs = 0;
#ifdef MELONADE_DEBUG_TOOLS
    const Renderer3D& renderer = GPU3D.GetCurrentRenderer();
    waitNs = renderer.CaptureMapWaitNs;
    spinNs = renderer.CaptureSpinNs;
#endif
    if (end)
        CapReads->NoteMapEnd(waitNs, spinNs);
    else
        CapReads->NoteMapStart(waitNs, spinNs);
}

// Hi-res capture copies no longer match VRAM: all four banks count as written, dropping them at the next Blit.
void GPU::ResetHiresCapture() noexcept
{
    HiresCapWrites = 0xF;
    HiresCapWritesInCapture = 0;
    NativeCapturedSincePass = 0;
    if (HiresCapRecord)
    {
        HiresCapRecord->Clear();
        HiresCapRecord->StaleMask = 0;
    }
}

void GPU::SetHiresCapture(bool enable) noexcept
{
    if (enable == HiresCapture)
        return;

    // native capture went on without the record meanwhile (or will), so the copies are stale
    Sync2D();
    SyncGL();
    HiresCapture = enable;
    ResetHiresCapture();
}

HiresCaptureRecord& GPU::RecordHiresCaptureLine(u32 line, u32 captureCnt) noexcept
{
    if (!HiresCapRecord)
    {
        HiresCapRecord = std::make_unique<HiresCaptureRecord>();
        HiresCapRecord->StaleMask = NativeCapturedSincePass;
    }

    HiresCaptureRecord& record = *HiresCapRecord;
    u32 dstbank = (captureCnt >> 16) & 0x3;
    u32 layout = captureCnt & 0x3F0000;

    bool first = true;
    for (u32 mask : record.LineMask)
        first = first && !mask;
    if (first)
        record.Layout = layout;
    else if (layout != record.Layout)
        record.Skip |= HiresCapSkip_Layout;

    record.LineMask[line >> 5] |= 1u << (line & 31);
    record.DstMask |= 1 << dstbank;
    if (captureCnt & (0x3 << 18))
        record.OffsetMask |= 1 << dstbank;

    // Set even when nothing is written: that only keeps the bank native longer and keeps one rule.
    NativeCapturedSincePass |= 1 << dstbank;

    HiresCaptureRecord::Line& entry = record.Lines[line];
    entry = {};
    entry.CaptureCnt = captureCnt;
    return record;
}

// After the compositor read this frame's record: captured banks are redone or dropped.
void GPU::HiresCaptureBlitDone() noexcept
{
    if (HiresCapRecord)
    {
        NativeCapturedSincePass &= ~HiresCapRecord->DstMask;
        if (GLWorker)
        {
            // The queued Blit reads this record until it's done, so the next capture lines go into the other one.
            GLWorker->WaitFor(GLThread::Reason_Buffers, HiresCapQueuedTicket);
            std::swap(HiresCapRecord, HiresCapRecordQueued);
            HiresCapQueuedTicket = GLWorker->LastTicket();
            if (!HiresCapRecord)
                HiresCapRecord = std::make_unique<HiresCaptureRecord>();
        }
        HiresCapRecord->Clear();
        HiresCapRecord->StaleMask = NativeCapturedSincePass;
    }
}

void GPU::BlitFrame() noexcept
{
    // A queued Blit must not read VRAM, which the CPU goes on writing.
    if (GLWorker && !Held2DQueued && HiresCapRecord && !HiresCapRecord->DstNativeKept)
        KeepHiresCaptureDst();
    GPU3D.Blit(*this);
    if (GLWorker)
        GLBlitTicket = GLWorker->LastTicket();
    HiresCapWrites = 0;
    HiresCapWritesInCapture = 0;
    HeldBlitQueued = Held2DQueued;
    if (!HeldBlitQueued)
        HiresCaptureBlitDone();
}

void GPU::SyncGL() noexcept
{
    if (GLWorker)
        GLWorker->Wait(GLThread::Reason_State);
}

void GPU::SetGLThread(GLThread* thread) noexcept
{
    GLWorker = thread;
    HiresCapQueuedTicket = GLSceneTicket = GLBlitTicket = GLLastFrameTicket = 0;
    GPU3D.GetCurrentRenderer().SetGLThread(*this, thread);
}

// The Blit StartScanline(192) left for later, run from Sync2D or from HBlank at line 215.
void GPU::RunLateBlit() noexcept
{
    // The Blit reads the 2D back buffers and the hi-res capture record, so it or this waits for the held lines.
    if (Held2DQueued && !CanQueueHeldBlit())
        Held2DDone(true);

    BlitPending = false;
    BlitAfter3DPending = false;

    // The compositor gets the bank writes as of line 192; later ones wait for the next Blit.
    u8 writes = HiresCapWrites;
    u8 writesInCapture = HiresCapWritesInCapture;
    HiresCapWrites = LateBlitCapWrites;
    HiresCapWritesInCapture = LateBlitCapWritesInCapture;

    BlitFrame();

    HiresCapWrites = writes;
    HiresCapWritesInCapture = writesInCapture;
}

void GPU::AssignFramebuffers() noexcept
{
    int backbuf = FrontBuffer ? 0 : 1;
    if (NDS.PowerControl9 & (1<<15))
    {
        GPU2D_Renderer->SetFramebuffer(Framebuffer[backbuf][0].get(), Framebuffer[backbuf][1].get());
    }
    else
    {
        GPU2D_Renderer->SetFramebuffer(Framebuffer[backbuf][1].get(), Framebuffer[backbuf][0].get());
    }
}

void GPU::SetRenderer3D(std::unique_ptr<Renderer3D>&& renderer) noexcept
{
    Sync2D();

    if (renderer == nullptr)
        GPU3D.SetCurrentRenderer(std::make_unique<SoftRenderer>());
    else
        GPU3D.SetCurrentRenderer(std::move(renderer));

    InitFramebuffers();
}

void GPU::InitFramebuffers() noexcept
{
    // queued jobs point into the old framebuffers
    Sync2D();
    SyncGL();

    int fbsize;
    if (GPU3D.UsesAccelLines())
        fbsize = GPU2D::AccelFramebufferWords;
    else
        fbsize = 256 * 192;

    Framebuffer[0][0] = std::make_unique<u32[]>(fbsize);
    Framebuffer[1][0] = std::make_unique<u32[]>(fbsize);
    Framebuffer[0][1] = std::make_unique<u32[]>(fbsize);
    Framebuffer[1][1] = std::make_unique<u32[]>(fbsize);

    memset(Framebuffer[0][0].get(), 0, fbsize*4);
    memset(Framebuffer[1][0].get(), 0, fbsize*4);
    memset(Framebuffer[0][1].get(), 0, fbsize*4);
    memset(Framebuffer[1][1].get(), 0, fbsize*4);

    AssignFramebuffers();

    // the blocks are gone with the old buffers, and a new renderer has a new compositor
    if (Shadow2D)
        Shadow2D->Reset();
}


void GPU::SetPowerCnt(u32 val) noexcept
{
    // POWCNT1 effects:
    // * bit0: asplodes hardware??? not tested.
    // * bit1: disables engine A palette and OAM (zero-filled) (TODO: affects mem timings???)
    // * bit2: disables rendering engine, resets its internal state (polygons and registers)
    // * bit3: disables geometry engine
    // * bit9: disables engine B palette, OAM and rendering (screen turns white)
    // * bit15: screen swap

    // bit0 is the LCD enable: the screens show black while it is clear (see ScreensEnabled)
    if (!(val & (1<<0)))
    {
        if (!LCDPowerLogged) Log(LogLevel::Warn, "!!! CLEARING POWCNT BIT0. DANGER\n");
        LCDPowerLogged = true;
    }
    else
        LCDPowerLogged = false;

    // A late Blit and lines queued at 192 carry their own state, so AssignFramebuffers and 3D state changes don't affect them.
    if (!(Held2DQueued && (HeldTo2DThread & 8)))
        Sync2D(CapFlush_PowCnt, false);

    // A render skipped by ComputePace 2 or Adaptive3D can still be asked for at line 0, so draw it now.
    if (!(val & (1<<2)) && GPU3D.RenderingEnabled && GPU3D.GetCurrentRenderer().NeedsCaptureRedraw())
        GPU3D.GetCurrentRenderer().RedrawSkippedFrame(*this);

    GPU2D_A.SetEnabled(val & (1<<1));
    GPU2D_B.SetEnabled(val & (1<<9));
    GPU3D.SetEnabled(val & (1<<3), val & (1<<2));

    AssignFramebuffers();
}


void GPU::DisplayFIFO(u32 x) noexcept
{
    // sample the FIFO
    // as this starts 16 cycles (~3 pixels) before display start,
    // we aren't aligned to the 8-pixel grid
    if (x > 0)
    {
        if (x == 8)
            GPU2D_A.SampleFIFO(0, 5);
        else
            GPU2D_A.SampleFIFO(x-11, 8);
    }

    if (x < 256)
    {
        // transfer the next 8 pixels
        NDS.CheckDMAs(0, 0x04);
        NDS.ScheduleEvent(Event_DisplayFIFO, true, 6*8, 0, x+8);
    }
    else
        GPU2D_A.SampleFIFO(253, 3); // sample the remaining pixels
}

void GPU::StartFrame() noexcept
{
    ScreensEnabled = !!(NDS.PowerControl9 & (1<<0));
    ScreenSwap = !!(NDS.PowerControl9 & (1<<15));
    WideWeatherFrame = WideWeatherOn && ScreenSwap;

    // only run the display FIFO if needed:
    // * if it is used for display or capture
    // * if we have display FIFO DMA
    RunFIFO = GPU2D_A.UsesFIFO() || NDS.DMAsInMode(0, 0x04);

    TotalScanlines = 0;
    StartScanline(0);
}

void GPU::StartHBlank(u32 line) noexcept
{
    DispStat[0] |= (1<<1);
    DispStat[1] |= (1<<1);

    // The renderer draws from the job alone; PreDrawScanline latches DISPCNT enables and arms capture at line 0.
    GPU2D_A.PreDrawScanline(VCount);
    GPU2D_B.PreDrawScanline(VCount);

    if (VCount < 192)
    {
        // draw
        // note: this should start 48 cycles after the scanline start
        if (line < 192)
        {
            GPU2D::LineJob& job = Begin2DJob();
            Snapshot2DScanline(job, line);
            GPU2D_A.PostDrawScanline(VCount);
            GPU2D_B.PostDrawScanline(VCount);

            // sprites are pre-rendered one scanline in advance
            if (line < 191)
                Snapshot2DSprites(job, line+1);

            End2DJob(job);
        }

        NDS.CheckDMAs(0, 0x02);
    }
    else if (VCount == 215)
    {
        // The late barrier and Blit run before the 3D render replaces the frame the compositor reads.
        if (BlitPending)
            Sync2D(CapFlush_LateBlit);

        // Held capture lines read the GL readback buffer that the 3D render can reallocate, so draw them first.
        if (Held2DQueued && !(HeldTo2DThread & 4))
            Held2DDone(true);
        if (Deferred2DPending)
            Flush2DDeferred(CapFlush_Line215);

        // BlitAfterReadback: the render keeps the 3D frame the Blit reads, unless it will resize the targets.
        Renderer3D& renderer = GPU3D.GetCurrentRenderer();
        bool blitAfter = BlitAfter3DPending && renderer.KeepFrameForBlit(*this);
        if (BlitAfter3DPending && !blitAfter)
            RunLateBlit();

        GPU3D.VCount215(*this);

        // This frame held capture lines, so the next likely reads 3D back too: submit it now, not at frame end.
        if (CaptureHeldThisFrame)
        {
            CaptureHeldThisFrame = false;
            if (BlitAfterReadback && renderer.SupportsBlitAfterRender())
            {
                // Read it back now so line 0 skips it and the GPU has it before the compositor.
                renderer.PrepareEarlyCaptureFrame();
                renderer.FlushCommands();
                if (CapReads)
                    CapReads->NoteEarlyReadback();
            }
            else if (EarlyFlushCapture)
                renderer.FlushCommands();
        }

        // the Blit line 192 left, from the 3D frame the render kept, and submitted right away
        if (blitAfter)
        {
            RunLateBlit();
            renderer.FlushCommands();
            if (CapReads)
                CapReads->NoteBlitAfter3D();
        }
        if (GLWorker)
            GLSceneTicket = GLWorker->LastTicket();
    }
    else if (VCount == 262)
    {
        GPU2D_A.ResetOBJMosaicCounters();
        GPU2D_B.ResetOBJMosaicCounters();

        GPU2D::LineJob& job = Begin2DJob();
        Snapshot2DSprites(job, 0);
        End2DJob(job);
    }

    if (DispStat[0] & (1<<4)) NDS.SetIRQ(0, IRQ_HBlank);
    if (DispStat[1] & (1<<4)) NDS.SetIRQ(1, IRQ_HBlank);

    if (VCount < 262)
        NDS.ScheduleEvent(Event_LCD, true, (LINE_CYCLES - HBLANK_CYCLES), LCD_StartScanline, line+1);
    else
        NDS.ScheduleEvent(Event_LCD, true, (LINE_CYCLES - HBLANK_CYCLES), LCD_FinishFrame, line+1);
}

// BlitAfterReadback: the capture pass's destination bank as capture lines left it, as the CPU can write it.
void GPU::KeepHiresCaptureDst() noexcept
{
    if (HiresCapRecord && HiresCapRecord->DstMask)
    {
        HiresCapRecord->DstNativeKept = true;
        memcpy(HiresCapRecord->DstNative, VRAM[(HiresCapRecord->Layout >> 16) & 0x3],
               sizeof(HiresCapRecord->DstNative));
    }
}

void GPU::FinishFrame(u32 lines) noexcept
{
    // line 262 queued the next frame's first sprites. after this the 2D thread is idle until the next frame
    Sync2D(CapFlush_FrameEnd);

    if (CapReads)
        CapReads->EndFrame();
    if (Stats2D)
        Stats2D->EndFrame();

    if (Hash2DLogging)
        LogHash2D();
    else if (Hash3DLogging || Hash3DFullLogging)
        Hash2DFrame++; // what LogHash2D counts, so HASH3D lines are numbered the same without it

    if (GLWorker)
    {
        // The next frame's lines go into the buffers that the last frame's Blit read.
        GLWorker->WaitFor(GLThread::Reason_Buffers, GLLastFrameTicket);
        GLLastFrameTicket = GLWorker->LastTicket();
        GLBlitTicket = 0;
    }

    FrontBuffer = FrontBuffer ? 0 : 1;
    AssignFramebuffers();

    TotalScanlines = lines;

    if (GPU3D.AbortFrame)
    {
        GPU3D.RestartFrame(*this);
        GPU3D.AbortFrame = false;
    }
}

// Debug only: logs a FNV-1a checksum of what the 2D renderer drew, to diff two builds' output.
void GPU::LogHash2D() noexcept
{
    int backbuf = FrontBuffer ? 0 : 1;
    bool accel = GPU3D.UsesAccelLines();
    int stride = accel ? (256*3 + 1) : 256;

    u64 hash[2];
    for (int screen = 0; screen < 2; screen++)
    {
        const u32* fb = Framebuffer[backbuf][screen].get();
        if (!fb) return;

        u64 h = 0xCBF29CE484222325ULL;
        for (int line = 0; line < 192; line++)
        {
            const u32* src = &fb[stride * line];
            int count = 256;
            if (accel)
            {
                u32 ctrl = src[256*3];
                h = (h ^ ctrl) * 0x100000001B3ULL;
                if (((ctrl >> 16) & 0x3) == 1)
                    count = 256*3;
            }

            for (int i = 0; i < count; i++)
                h = (h ^ src[i]) * 0x100000001B3ULL;
        }
        hash[screen] = h;
    }

    // Two call sites in turn: the Android frontend passes 50 lines a second from one; different formats stop linker folding.
    u32 frame = Hash2DFrame++;
    if (frame & 1)
        Log(LogLevel::Info, "HASH2D frame=%u top=%016llX bottom=%016llX%.0s\n",
            frame, (unsigned long long)hash[0], (unsigned long long)hash[1], "");
    else
        Log(LogLevel::Info, "HASH2D frame=%u top=%016llX bottom=%016llX\n",
            frame, (unsigned long long)hash[0], (unsigned long long)hash[1]);
}

void GPU::BlankFrame() noexcept
{
    Sync2D();
    SyncGL();

    int backbuf = FrontBuffer ? 0 : 1;
    int fbsize;
    if (GPU3D.UsesAccelLines())
        fbsize = GPU2D::AccelFramebufferWords;
    else
        fbsize = 256 * 192;

    memset(Framebuffer[backbuf][0].get(), 0, fbsize*4);
    memset(Framebuffer[backbuf][1].get(), 0, fbsize*4);

    FrontBuffer = backbuf;
    AssignFramebuffers();

    TotalScanlines = 263;
}

void GPU::StartScanline(u32 line) noexcept
{
    if (line == 0)
        VCount = 0;
    else if (NextVCount != 0xFFFFFFFF)
        VCount = NextVCount;
    else
        VCount++;

    NextVCount = -1;

    DispStat[0] &= ~(1<<1);
    DispStat[1] &= ~(1<<1);

    if (VCount == VMatch[0])
    {
        DispStat[0] |= (1<<2);

        if (DispStat[0] & (1<<5)) NDS.SetIRQ(0, IRQ_VCount);
    }
    else
        DispStat[0] &= ~(1<<2);

    if (VCount == VMatch[1])
    {
        DispStat[1] |= (1<<2);

        if (DispStat[1] & (1<<5)) NDS.SetIRQ(1, IRQ_VCount);
    }
    else
        DispStat[1] &= ~(1<<2);

    GPU2D_A.CheckWindows(VCount);
    GPU2D_B.CheckWindows(VCount);

    if (VCount >= 2 && VCount < 194)
        NDS.CheckDMAs(0, 0x03);
    else if (VCount == 194)
        NDS.StopDMAs(0, 0x03);

    if (line < 192)
    {
        if (line == 0)
        {
            // Hi-res capture: a new frame's record; a stale one is dropped and its banks count as stale, so the pass is skipped.
            if (Deferred2DPending && HiresCapture && !HiresCapRecord)
                HiresCapRecord = std::make_unique<HiresCaptureRecord>();
            if (HiresCapRecord)
            {
                HiresCapRecord->Clear();
                HiresCapRecord->StaleMask = NativeCapturedSincePass;
                if (Deferred2DPending)
                {
                    HiresCapRecord->StaleMask = 0xF;
                    HiresCapRecord->Skip |= HiresCapSkip_VCount;
                }
            }

            // A capture armed since the line 215 render may follow HalfCamera's in-between scene; redraw as at line 215.
            if (GPU3D.NeedsRealSceneRedraw())
            {
                if (BlitPending || BlitAfter3DPending)
                    Sync2D(CapFlush_LateBlit);
                if (Deferred2DPending)
                    Flush2DDeferred(CapFlush_HalfCam);
                GPU3D.RedrawRealScene(*this);
            }

            // ComputePace 2 and Adaptive3D: the same for a capture armed after a skipped render; the test is VBlankEnd's.
            if ((GPU2D_A.CaptureCnt & (1u << 31)) && ((GPU2D_A.CaptureCnt >> 29) & 0x3) != 1
                && GPU3D.GetCurrentRenderer().NeedsCaptureRedraw())
            {
                if (BlitPending || BlitAfter3DPending)
                    Sync2D(CapFlush_LateBlit);
                if (Deferred2DPending)
                    Flush2DDeferred(CapFlush_HalfCam);
                GPU3D.GetCurrentRenderer().RedrawSkippedFrame(*this);
            }

            // not the capture readback's map job below, as it reads nothing that line 192 changes
            if (GLWorker)
                GLSceneTicket = GLWorker->LastTicket();
            GPU2D_Renderer->VBlankEnd(&GPU2D_A, &GPU2D_B);
            GPU2D_A.VBlankEnd();
            GPU2D_B.VBlankEnd();
        }

        if (RunFIFO)
            NDS.ScheduleEvent(Event_DisplayFIFO, false, 32, 0, 0);
    }

    if (VCount == 262)
    {
        // frame end

        DispStat[0] &= ~(1<<0);
        DispStat[1] &= ~(1<<0);
    }
    else
    {
        if (VCount == 192)
        {
            // debug only, see GPU_CaptureReads.h: the Sync2D below ends the frame's held lines
            if (CapReads)
                CapReads->NoteBarrier();

            // GPU 2D shadow: the frame's sprite runs are complete before the Blit (the swi-harness has none).
            if (Shadow2D)
            {
                Shadow2D->Finalize();
                if (Shadow2D->SelfCheck && GPU3D.UsesAccelLines())
                    Shadow2D->CountFrame(*this, FrontBuffer ? 0 : 1);
            }

            // The last lines are usually still drawing; nothing needs them until the compositor reads them, so wait at the Blit.

            // in reality rendering already finishes at line 144
            // and games might already start to modify texture memory.
            // That doesn't matter for us because we cache the entire
            // texture memory anyway and only update it before the start
            //of the next frame.
            // So we can give the rasteriser a bit more headroom
            GPU3D.VCount144(*this);

            // VBlank
            DispStat[0] |= (1<<0);
            DispStat[1] |= (1<<0);

            NDS.StopDMAs(0, 0x04);

            NDS.CheckDMAs(0, 0x01);
            NDS.CheckDMAs(1, 0x11);

            if (DispStat[0] & (1<<3)) NDS.SetIRQ(0, IRQ_VBlank);
            if (DispStat[1] & (1<<3)) NDS.SetIRQ(1, IRQ_VBlank);

            // before GPU2D_A.VBlank() ends the capture
            if (GPU2D_A.CaptureLatch)
                GPU3D.NoteDisplayCapture(GPU2D_A.CaptureCnt);

            GPU2D_A.VBlank();
            GPU2D_B.VBlank();
            if (GLWorker)
            {
                // The render reads the scene this replaces, and a Blit from before a VCount write sets what GLFrameDone reads.
                GLWorker->WaitFor(GLThread::Reason_VBlank, std::max(GLSceneTicket, GLBlitTicket));
                GPU3D.GetCurrentRenderer().GLFrameDone(*this);
            }
            GPU3D.VBlank();

            // a VCount write brought line 192 back after its Blit was queued
            if (HeldBlitQueued) [[unlikely]]
                Held2DDone();

            // Need a better way to identify the openGL renderer in particular
            if (GPU3D.IsRendererAccelerated() && Threaded2D && LateBlit && !BlitPending
                && !Deferred2DPending && !CaptureHeldThisFrame && !(HiresCapRecord && HiresCapRecord->DstMask))
            {
                // The late Blit waits until the line 215 render, so the 2D thread's last lines overlap VBlank emulation.
                LateBlitCapWrites = HiresCapWrites;
                LateBlitCapWritesInCapture = HiresCapWritesInCapture;
                HiresCapWrites = 0;
                HiresCapWritesInCapture = 0;
                BlitPending = true;
            }
            else if (GPU3D.IsRendererAccelerated())
            {
                // The compositor uploads this frame's 2D back buffers, so every line must be drawn; held capture lines usually draw here.
                bool blitAfter = BlitAfterReadback && CaptureHeldThisFrame && GPU3D.GetCurrentRenderer().SupportsBlitAfterRender();
                if (!blitAfter || !Queue2DDeferred())
                    Sync2D(CapFlush_Line192);

                if (blitAfter)
                {
                    // The Blit runs after the line 215 render; its inputs are kept as of now and the capture destination bank is copied.
                    LateBlitCapWrites = HiresCapWrites;
                    LateBlitCapWritesInCapture = HiresCapWritesInCapture;
                    HiresCapWrites = 0;
                    HiresCapWritesInCapture = 0;
                    if (!Held2DQueued)
                        KeepHiresCaptureDst();
                    BlitAfter3DPending = true;
                }
                else
                {
                    BlitFrame();

                    // Compute renderer: submit the compositor now, while the GPU is idle after the capture map.
                    if (BlitFlushCapture && CaptureHeldThisFrame && GPU3D.GetCurrentRenderer().FlushAfterCaptureBlit())
                        GPU3D.GetCurrentRenderer().FlushCommands();
                }
            }
        }
    }

    NDS.ScheduleEvent(Event_LCD, true, HBLANK_CYCLES, LCD_StartHBlank, line);
}


void GPU::SetDispStat(u32 cpu, u16 val, u16 mask) noexcept
{
    const u16 ro_mask = 0x0047;

    val &= (mask & ~ro_mask);
    DispStat[cpu] &= (~mask | ro_mask);
    DispStat[cpu] |= val;

    VMatch[cpu] = (DispStat[cpu] >> 8) | ((DispStat[cpu] & 0x80) << 1);
}

void GPU::SetVCount(u16 val, u16 mask) noexcept
{
    // the VCount register is 9 bits wide. a byte write merges with the value already
    // pending for the next scanline, or with the current VCount when there is none
    // (NextVCount is the no-write sentinel then, not a value to merge into)
    u16 base = (NextVCount != 0xFFFFFFFF) ? (u16)NextVCount : VCount;
    val = ((base & ~mask) | (val & mask)) & 0x1FF;

    // VCount write is delayed until the next scanline

    // TODO: how does the 3D engine react to VCount writes while it's rendering?
    // 3D engine seems to give up on the current frame in that situation, repeating the last two scanlines
    // TODO: also check the various DMA types that can be involved

    GPU3D.AbortFrame |= NextVCount != val;
    NextVCount = val;
}

}
