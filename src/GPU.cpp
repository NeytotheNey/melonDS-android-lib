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

#include "GPU2D_Soft.h"
#include "GPU3D.h"
#include "GPU_CaptureReads.h"
#include "GPU_2DStats.h"
#include "GPU_Shadow2D.h"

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

// threaded 2D (how it works is explained above GPU::SetThreaded2D)

static constexpr u32 Ring2DSize = 256;

// Per-slot engine flags for the 2D thread's spin; Job2DBatched marks a batched held engine B part.
static constexpr u32 Job2DBatched = 1 << 8;
static constexpr u32 Job2DSpinLess = 1 << 9;
static constexpr u32 Batch2DLines = 16;

// HeldTo2DThread bit 32: after HeldEarlyWaits early waits in the last 8 frames, draw held lines at line 192.
static constexpr u32 HeldEarlyWaits = 2;
static constexpr u32 HeldBackoffFrames = 120;

// Palette and OAM copies that queued jobs read; a new one is made only after a CPU write.
static constexpr u32 PalOAMCopies = 32;

// Spin before sleeping: lines arrive every few dozen microseconds and waking the 2D thread costs a syscall each.
static constexpr u32 Spin2DWorkFrameUs = 100;
static constexpr u32 Spin2DWorkVBlankUs = 10;
// Spin through the frame-end wait: sleeping there cut the emulator thread's clock; the value is untuned.
static constexpr u32 Spin2DSyncUs = 2000;

// only exists while threaded 2D is on
struct GPU::Threaded2DState
{
    std::unique_ptr<GPU2D::LineJob[]> Jobs = std::make_unique<GPU2D::LineJob[]>(Ring2DSize);
    // What each slot draws: its own job, or with HeldTo2DThread a part of a held job.
    const GPU2D::LineJob* JobPtr[Ring2DSize] {};
    u32 JobEngines[Ring2DSize] {};
    // The thread that last queued a hidden job (HeldTo2DThread bit 16); only it may take hidden jobs back.
    std::thread::id HiddenBy;
    Platform::Thread* Thread = nullptr;
    std::atomic<bool> Stopping {false};

    std::mutex Mutex;
    std::condition_variable WorkWake;   // a job was queued, or the thread should stop
    std::condition_variable SyncWake;   // the sleepers' target count of jobs was drawn

    // Each thread's flag has its own cache line, away from the mutex and condvars both threads write.
    alignas(64) std::atomic<bool> WorkSleeping {false};
    // a count, in case a barrier on another thread (a savestate) ever waits at the same time
    alignas(64) std::atomic<int> SyncSleepers {0};
    // Job count the sleepers wait for (the lowest); only written by sleepers under the mutex.
    std::atomic<u32> SyncTarget {0};

    // Emulator thread only: copies used in turn; PalOAMUntil is the Jobs2DDone count that frees one.
    struct PalOAMCopy
    {
        alignas(u64) u8 Palette[2*1024];
        alignas(u64) u8 OAM[2*1024];
    };
    PalOAMCopy PalOAM[PalOAMCopies];
    u32 PalOAMUntil[PalOAMCopies] {};
    u32 PalOAMCur = 0;
};


/*
    VRAM invalidation tracking

    - we want to know when a VRAM region used for graphics changed
    - for some regions unmapping is mandatory to modify them (Texture, TexPal and ExtPal) and
        we don't want to completely invalidate them every time they're unmapped and remapped

    For this reason we don't track the dirtyness per mapping region, but instead per VRAM bank
    with VRAMDirty.

    This is more or less a description of VRAMTrackingSet::DeriveState
        Each time before the memory is read two things could have happened
        to each 16kb piece (16kb is the smallest unit in which mappings can
        be made thus also the size VRAMMap_* use):
            - this piece was remapped compared to last time we checked,
                which means this location in memory is invalid.
            - this piece wasn't remapped, which means we need to check whether
                it was changed. This can be archived by checking VRAMDirty.
                VRAMDirty need to be reset for the respective VRAM bank.
*/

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
        HiresCapRecord->Clear();
        HiresCapRecord->StaleMask = NativeCapturedSincePass;
    }

    HiresCapWrites = 0;
    HiresCapWritesInCapture = 0;
}

// The Blit StartScanline(192) left for later, run from Sync2D or from HBlank at line 215.
void GPU::RunLateBlit() noexcept
{
    // The Blit reads the 2D back buffers and the hi-res capture record.
    if (Held2DQueued)
        Held2DDone(true);

    BlitPending = false;
    BlitAfter3DPending = false;

    // The compositor gets the bank writes as of line 192; later ones wait for the next Blit.
    u8 writes = HiresCapWrites;
    u8 writesInCapture = HiresCapWritesInCapture;
    HiresCapWrites = LateBlitCapWrites;
    HiresCapWritesInCapture = LateBlitCapWritesInCapture;

    GPU3D.Blit(*this);
    HiresCaptureBlitDone();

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


// VRAM mapping notes
//
// mirroring:
// unmapped range reads zero
// LCD is mirrored every 0x100000 bytes, the gap between each mirror reads zero
// ABG:
//   bank A,B,C,D,E mirror every 0x80000 bytes
//   bank F,G mirror at base+0x8000, mirror every 0x80000 bytes
// AOBJ:
//   bank A,B,E mirror every 0x40000 bytes
//   bank F,G mirror at base+0x8000, mirror every 0x40000 bytes
// BBG:
//   bank C mirrors every 0x20000 bytes
//   bank H mirrors every 0x10000 bytes
//   bank I mirrors at base+0x4000, mirrors every 0x10000 bytes
// BOBJ:
//   bank D mirrors every 0x20000 bytes
//   bank I mirrors every 0x4000 bytes
//
// untested:
//   ARM7 (TODO)
//   extended palette (mirroring doesn't apply)
//   texture/texpal (does mirroring apply?)
//   -> trying to use extpal/texture/texpal with no VRAM mapped.
//      would likely read all black, but has to be tested.
//
// overlap:
// when reading: values are read from each bank and ORed together
// when writing: value is written to each bank

u8* GPU::GetUniqueBankPtr(u32 mask, u32 offset) noexcept
{
    if (!mask || (mask & (mask - 1)) != 0) return NULL;
    int num = __builtin_ctz(mask);
    return &VRAM[num][offset & VRAMMask[num]];
}

const u8* GPU::GetUniqueBankPtr(u32 mask, u32 offset) const noexcept
{
    if (!mask || (mask & (mask - 1)) != 0) return NULL;
    int num = __builtin_ctz(mask);
    return &VRAM[num][offset & VRAMMask[num]];
}

// A mapping change syncs the 2D thread first, as queued lines may read a bank that was in LCDC mode.
#define MAP_RANGE(map, base, n)    for (int i = 0; i < n; i++) VRAMMap_##map[(base)+i] |= bankmask;
#define UNMAP_RANGE(map, base, n)  for (int i = 0; i < n; i++) VRAMMap_##map[(base)+i] &= ~bankmask;

#define MAP_RANGE_PTR(map, base, n) \
    for (int i = 0; i < n; i++) { VRAMMap_##map[(base)+i] |= bankmask; VRAMPtr_##map[(base)+i] = GetUniqueBankPtr(VRAMMap_##map[(base)+i], ((base)+i)<<14); }
#define UNMAP_RANGE_PTR(map, base, n) \
    for (int i = 0; i < n; i++) { VRAMMap_##map[(base)+i] &= ~bankmask; VRAMPtr_##map[(base)+i] = GetUniqueBankPtr(VRAMMap_##map[(base)+i], ((base)+i)<<14); }

void GPU::MapVRAM_AB(u32 bank, u8 cnt) noexcept
{
    cnt &= 0x9B;

    u8 oldcnt = VRAMCNT[bank];
    VRAMCNT[bank] = cnt;

    if (oldcnt == cnt) return;
    Sync2DForLCDC(CapFlush_VRAMCNT);

    // the bank may have been written while it was mapped elsewhere
    NoteHiresCaptureWrite(bank);
    if (CapReads)
        CapReads->NoteRemap(bank, cnt);

    u8 oldofs = (oldcnt >> 3) & 0x3;
    u8 ofs = (cnt >> 3) & 0x3;
    u32 bankmask = 1 << bank;

    if (oldcnt & (1<<7))
    {
        switch (oldcnt & 0x3)
        {
        case 0: // LCDC
            VRAMMap_LCDC &= ~bankmask;
            break;

        case 1: // ABG
            UNMAP_RANGE_PTR(ABG, oldofs<<3, 8);
            break;

        case 2: // AOBJ
            oldofs &= 0x1;
            UNMAP_RANGE_PTR(AOBJ, oldofs<<3, 8);
            break;

        case 3: // texture
            VRAMMap_Texture[oldofs] &= ~bankmask;
            break;
        }
    }

    if (cnt & (1<<7))
    {
        switch (cnt & 0x3)
        {
        case 0: // LCDC
            VRAMMap_LCDC |= bankmask;
            break;

        case 1: // ABG
            MAP_RANGE_PTR(ABG, ofs<<3, 8);
            break;

        case 2: // AOBJ
            ofs &= 0x1;
            MAP_RANGE_PTR(AOBJ, ofs<<3, 8);
            break;

        case 3: // texture
            VRAMMap_Texture[ofs] |= bankmask;
            break;
        }
    }
}

void GPU::MapVRAM_CD(u32 bank, u8 cnt) noexcept
{
    cnt &= 0x9F;

    u8 oldcnt = VRAMCNT[bank];
    VRAMCNT[bank] = cnt;

    VRAMSTAT &= ~(1 << (bank-2));

    if (oldcnt == cnt) return;
    Sync2DForLCDC(CapFlush_VRAMCNT);

    // the bank may have been written while it was mapped elsewhere
    NoteHiresCaptureWrite(bank);
    if (CapReads)
        CapReads->NoteRemap(bank, cnt);

    u8 oldofs = (oldcnt >> 3) & 0x7;
    u8 ofs = (cnt >> 3) & 0x7;
    u32 bankmask = 1 << bank;

    if (oldcnt & (1<<7))
    {
        switch (oldcnt & 0x7)
        {
        case 0: // LCDC
            VRAMMap_LCDC &= ~bankmask;
            break;

        case 1: // ABG
            UNMAP_RANGE_PTR(ABG, oldofs<<3, 8);
            break;

        case 2: // ARM7 VRAM
            oldofs &= 0x1;
            VRAMMap_ARM7[oldofs] &= ~bankmask;
            break;

        case 3: // texture
            VRAMMap_Texture[oldofs] &= ~bankmask;
            break;

        case 4: // BBG/BOBJ
            if (bank == 2)
            {
                UNMAP_RANGE_PTR(BBG, 0, 8);
            }
            else
            {
                UNMAP_RANGE_PTR(BOBJ, 0, 8);
            }
            break;
        }
    }

    if (cnt & (1<<7))
    {
        switch (cnt & 0x7)
        {
        case 0: // LCDC
            VRAMMap_LCDC |= bankmask;
            break;

        case 1: // ABG
            MAP_RANGE_PTR(ABG, ofs<<3, 8);
            break;

        case 2: // ARM7 VRAM
            ofs &= 0x1;
            VRAMMap_ARM7[ofs] |= bankmask;
            memset(VRAMDirty[bank].Data, 0xFF, sizeof(VRAMDirty[bank].Data));
            VRAMSTAT |= (1 << (bank-2));
            NDS.JIT.CheckAndInvalidateWVRAM(ofs);
            break;

        case 3: // texture
            VRAMMap_Texture[ofs] |= bankmask;
            break;

        case 4: // BBG/BOBJ
            if (bank == 2)
            {
                MAP_RANGE_PTR(BBG, 0, 8);
            }
            else
            {
                MAP_RANGE_PTR(BOBJ, 0, 8);
            }
            break;
        }
    }
}

void GPU::MapVRAM_E(u32 bank, u8 cnt) noexcept
{
    cnt &= 0x87;

    u8 oldcnt = VRAMCNT[bank];
    VRAMCNT[bank] = cnt;

    if (oldcnt == cnt) return;
    Sync2DForLCDC(CapFlush_VRAMCNT);

    u32 bankmask = 1 << bank;

    if (oldcnt & (1<<7))
    {
        switch (oldcnt & 0x7)
        {
        case 0: // LCDC
            VRAMMap_LCDC &= ~bankmask;
            break;

        case 1: // ABG
            UNMAP_RANGE_PTR(ABG, 0, 4);
            break;

        case 2: // AOBJ
            UNMAP_RANGE_PTR(AOBJ, 0, 4);
            break;

        case 3: // texture palette
            UNMAP_RANGE(TexPal, 0, 4);
            break;

        case 4: // ABG ext palette
            UNMAP_RANGE(ABGExtPal, 0, 4);
            break;
        }
    }

    if (cnt & (1<<7))
    {
        switch (cnt & 0x7)
        {
        case 0: // LCDC
            VRAMMap_LCDC |= bankmask;
            break;

        case 1: // ABG
            MAP_RANGE_PTR(ABG, 0, 4);
            break;

        case 2: // AOBJ
            MAP_RANGE_PTR(AOBJ, 0, 4);
            break;

        case 3: // texture palette
            MAP_RANGE(TexPal, 0, 4);
            break;

        case 4: // ABG ext palette
            MAP_RANGE(ABGExtPal, 0, 4);
            break;
        }
    }
}

void GPU::MapVRAM_FG(u32 bank, u8 cnt) noexcept
{
    cnt &= 0x9F;

    u8 oldcnt = VRAMCNT[bank];
    VRAMCNT[bank] = cnt;

    if (oldcnt == cnt) return;
    Sync2DForLCDC(CapFlush_VRAMCNT);

    u8 oldofs = (oldcnt >> 3) & 0x7;
    u8 ofs = (cnt >> 3) & 0x7;
    u32 bankmask = 1 << bank;

    if (oldcnt & (1<<7))
    {
        switch (oldcnt & 0x7)
        {
        case 0: // LCDC
            VRAMMap_LCDC &= ~bankmask;
            break;

        case 1: // ABG
            {
                u32 base = (oldofs & 0x1) + ((oldofs & 0x2) << 1);
                VRAMMap_ABG[base] &= ~bankmask;
                VRAMMap_ABG[base + 2] &= ~bankmask;
                VRAMPtr_ABG[base] = GetUniqueBankPtr(VRAMMap_ABG[base], base << 14);
                VRAMPtr_ABG[base + 2] = GetUniqueBankPtr(VRAMMap_ABG[base + 2], (base + 2) << 14);
            }
            break;

        case 2: // AOBJ
            {
                u32 base = (oldofs & 0x1) + ((oldofs & 0x2) << 1);
                VRAMMap_AOBJ[base] &= ~bankmask;
                VRAMMap_AOBJ[base + 2] &= ~bankmask;
                VRAMPtr_AOBJ[base] = GetUniqueBankPtr(VRAMMap_AOBJ[base], base << 14);
                VRAMPtr_AOBJ[base + 2] = GetUniqueBankPtr(VRAMMap_AOBJ[base + 2], (base + 2) << 14);
            }
            break;

        case 3: // texture palette
            VRAMMap_TexPal[(oldofs & 0x1) + ((oldofs & 0x2) << 1)] &= ~bankmask;
            break;

        case 4: // ABG ext palette
            VRAMMap_ABGExtPal[((oldofs & 0x1) << 1)] &= ~bankmask;
            VRAMMap_ABGExtPal[((oldofs & 0x1) << 1) + 1] &= ~bankmask;
            break;

        case 5: // AOBJ ext palette
            VRAMMap_AOBJExtPal &= ~bankmask;
            break;
        }
    }

    if (cnt & (1<<7))
    {
        switch (cnt & 0x7)
        {
        case 0: // LCDC
            VRAMMap_LCDC |= bankmask;
            break;

        case 1: // ABG
            {
                u32 base = (ofs & 0x1) + ((ofs & 0x2) << 1);
                VRAMMap_ABG[base] |= bankmask;
                VRAMMap_ABG[base + 2] |= bankmask;
                VRAMPtr_ABG[base] = GetUniqueBankPtr(VRAMMap_ABG[base], base << 14);
                VRAMPtr_ABG[base + 2] = GetUniqueBankPtr(VRAMMap_ABG[base + 2], (base + 2) << 14);
            }
            break;

        case 2: // AOBJ
            {
                u32 base = (ofs & 0x1) + ((ofs & 0x2) << 1);
                VRAMMap_AOBJ[base] |= bankmask;
                VRAMMap_AOBJ[base + 2] |= bankmask;
                VRAMPtr_AOBJ[base] = GetUniqueBankPtr(VRAMMap_AOBJ[base], base << 14);
                VRAMPtr_AOBJ[base + 2] = GetUniqueBankPtr(VRAMMap_AOBJ[base + 2], (base + 2) << 14);
            }
            break;

        case 3: // texture palette
            VRAMMap_TexPal[(ofs & 0x1) + ((ofs & 0x2) << 1)] |= bankmask;
            break;

        case 4: // ABG ext palette
            VRAMMap_ABGExtPal[((ofs & 0x1) << 1)] |= bankmask;
            VRAMMap_ABGExtPal[((ofs & 0x1) << 1) + 1] |= bankmask;
            break;

        case 5: // AOBJ ext palette
            VRAMMap_AOBJExtPal |= bankmask;
            break;
        }
    }
}

void GPU::MapVRAM_H(u32 bank, u8 cnt) noexcept
{
    cnt &= 0x83;

    u8 oldcnt = VRAMCNT[bank];
    VRAMCNT[bank] = cnt;

    if (oldcnt == cnt) return;
    Sync2DForLCDC(CapFlush_VRAMCNT);

    u32 bankmask = 1 << bank;

    if (oldcnt & (1<<7))
    {
        switch (oldcnt & 0x3)
        {
        case 0: // LCDC
            VRAMMap_LCDC &= ~bankmask;
            break;

        case 1: // BBG
            VRAMMap_BBG[0] &= ~bankmask;
            VRAMMap_BBG[1] &= ~bankmask;
            VRAMMap_BBG[4] &= ~bankmask;
            VRAMMap_BBG[5] &= ~bankmask;
            VRAMPtr_BBG[0] = GetUniqueBankPtr(VRAMMap_BBG[0], 0 << 14);
            VRAMPtr_BBG[1] = GetUniqueBankPtr(VRAMMap_BBG[1], 1 << 14);
            VRAMPtr_BBG[4] = GetUniqueBankPtr(VRAMMap_BBG[4], 4 << 14);
            VRAMPtr_BBG[5] = GetUniqueBankPtr(VRAMMap_BBG[5], 5 << 14);
            break;

        case 2: // BBG ext palette
            UNMAP_RANGE(BBGExtPal, 0, 4);
            break;
        }
    }

    if (cnt & (1<<7))
    {
        switch (cnt & 0x3)
        {
        case 0: // LCDC
            VRAMMap_LCDC |= bankmask;
            break;

        case 1: // BBG
            VRAMMap_BBG[0] |= bankmask;
            VRAMMap_BBG[1] |= bankmask;
            VRAMMap_BBG[4] |= bankmask;
            VRAMMap_BBG[5] |= bankmask;
            VRAMPtr_BBG[0] = GetUniqueBankPtr(VRAMMap_BBG[0], 0 << 14);
            VRAMPtr_BBG[1] = GetUniqueBankPtr(VRAMMap_BBG[1], 1 << 14);
            VRAMPtr_BBG[4] = GetUniqueBankPtr(VRAMMap_BBG[4], 4 << 14);
            VRAMPtr_BBG[5] = GetUniqueBankPtr(VRAMMap_BBG[5], 5 << 14);
            break;

        case 2: // BBG ext palette
            MAP_RANGE(BBGExtPal, 0, 4);
            break;
        }
    }
}

void GPU::MapVRAM_I(u32 bank, u8 cnt) noexcept
{
    cnt &= 0x83;

    u8 oldcnt = VRAMCNT[bank];
    VRAMCNT[bank] = cnt;

    if (oldcnt == cnt) return;
    Sync2DForLCDC(CapFlush_VRAMCNT);

    u32 bankmask = 1 << bank;

    if (oldcnt & (1<<7))
    {
        switch (oldcnt & 0x3)
        {
        case 0: // LCDC
            VRAMMap_LCDC &= ~bankmask;
            break;

        case 1: // BBG
            VRAMMap_BBG[2] &= ~bankmask;
            VRAMMap_BBG[3] &= ~bankmask;
            VRAMMap_BBG[6] &= ~bankmask;
            VRAMMap_BBG[7] &= ~bankmask;
            VRAMPtr_BBG[2] = GetUniqueBankPtr(VRAMMap_BBG[2], 2 << 14);
            VRAMPtr_BBG[3] = GetUniqueBankPtr(VRAMMap_BBG[3], 3 << 14);
            VRAMPtr_BBG[6] = GetUniqueBankPtr(VRAMMap_BBG[6], 6 << 14);
            VRAMPtr_BBG[7] = GetUniqueBankPtr(VRAMMap_BBG[7], 7 << 14);
            break;

        case 2: // BOBJ
            UNMAP_RANGE_PTR(BOBJ, 0, 8);
            break;

        case 3: // BOBJ ext palette
            VRAMMap_BOBJExtPal &= ~bankmask;
            break;
        }
    }

    if (cnt & (1<<7))
    {
        switch (cnt & 0x3)
        {
        case 0: // LCDC
            VRAMMap_LCDC |= bankmask;
            break;

        case 1: // BBG
            VRAMMap_BBG[2] |= bankmask;
            VRAMMap_BBG[3] |= bankmask;
            VRAMMap_BBG[6] |= bankmask;
            VRAMMap_BBG[7] |= bankmask;
            VRAMPtr_BBG[2] = GetUniqueBankPtr(VRAMMap_BBG[2], 2 << 14);
            VRAMPtr_BBG[3] = GetUniqueBankPtr(VRAMMap_BBG[3], 3 << 14);
            VRAMPtr_BBG[6] = GetUniqueBankPtr(VRAMMap_BBG[6], 6 << 14);
            VRAMPtr_BBG[7] = GetUniqueBankPtr(VRAMMap_BBG[7], 7 << 14);
            break;

        case 2: // BOBJ
            MAP_RANGE_PTR(BOBJ, 0, 8);
            break;

        case 3: // BOBJ ext palette
            VRAMMap_BOBJExtPal |= bankmask;
            break;
        }
    }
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

// The 2D renderer reads the flat VRAM copies; make them coherent here, before the job is built.
void GPU::MakeVRAMFlat_2DBGCoherent(u32 line) noexcept
{
    auto bgDirtyA = VRAMDirty_ABG.DeriveState(VRAMMap_ABG, *this);
    auto bgExtPalDirtyA = VRAMDirty_ABGExtPal.DeriveState(VRAMMap_ABGExtPal, *this);
    auto objExtPalDirtyA = VRAMDirty_AOBJExtPal.DeriveState(&VRAMMap_AOBJExtPal, *this);
    auto bgDirtyB = VRAMDirty_BBG.DeriveState(VRAMMap_BBG, *this);
    auto bgExtPalDirtyB = VRAMDirty_BBGExtPal.DeriveState(VRAMMap_BBGExtPal, *this);
    auto objExtPalDirtyB = VRAMDirty_BOBJExtPal.DeriveState(&VRAMMap_BOBJExtPal, *this);

    // debug only, see GPU_CaptureReads.h
    if (CapReads)
    {
        const CaptureFlatDirty dirty[] = {
            {CapTrack_ABG, bgDirtyA.Data, bgDirtyA.DataLength},
            {CapTrack_ABGExtPal, bgExtPalDirtyA.Data, bgExtPalDirtyA.DataLength},
            {CapTrack_AOBJExtPal, objExtPalDirtyA.Data, objExtPalDirtyA.DataLength},
            {CapTrack_BBG, bgDirtyB.Data, bgDirtyB.DataLength},
            {CapTrack_BBGExtPal, bgExtPalDirtyB.Data, bgExtPalDirtyB.DataLength},
            {CapTrack_BOBJExtPal, objExtPalDirtyB.Data, objExtPalDirtyB.DataLength},
        };
        NoteCaptureFlatCheck(dirty, 6);
    }

    // debug only, see GPU_2DStats.h
    if (Stats2D)
    {
        Stats2D->NoteBGDirty(0, bgDirtyA.Data, bgDirtyA.DataLength, bgExtPalDirtyA.Data, bgExtPalDirtyA.DataLength, objExtPalDirtyA.Data, objExtPalDirtyA.DataLength);
        Stats2D->NoteBGDirty(1, bgDirtyB.Data, bgDirtyB.DataLength, bgExtPalDirtyB.Data, bgExtPalDirtyB.DataLength, objExtPalDirtyB.Data, objExtPalDirtyB.DataLength);
    }

    // GPU 2D shadow: find which pages the compositor must upload, before the copies change.
    if (Shadow2D)
    {
        const u64* const bits[6] = {bgDirtyA.Data, bgExtPalDirtyA.Data, objExtPalDirtyA.Data, bgDirtyB.Data, bgExtPalDirtyB.Data, objExtPalDirtyB.Data};
        const u32 words[6] = {bgDirtyA.DataLength, bgExtPalDirtyA.DataLength, objExtPalDirtyA.DataLength, bgDirtyB.DataLength, bgExtPalDirtyB.DataLength, objExtPalDirtyB.DataLength};
        Shadow2D->NoteBGDirty(*this, line, bits, words);
    }

    // With EngineBNoHold only the ring is waited for here (no flush), as NoteCaptureFlatCheck already counts it.
    bool dirtyA = bgDirtyA || bgExtPalDirtyA || objExtPalDirtyA;
    bool dirtyB = bgDirtyB || bgExtPalDirtyB || objExtPalDirtyB;
    if (EngineBNoHold ? ((dirtyA && Is2DThreadBusy()) || (dirtyB && Is2DRingBusy())) : (Is2DThreadBusy() && (dirtyA || dirtyB)))
    {
        if (EngineBNoHold && !(dirtyA && Is2DThreadBusy()) && Deferred2DPending)
            Wait2DJobs(Jobs2DEnd);
        else
            Sync2D(CapFlush_FlatBG);
    }

    MakeVRAMFlat_ABGCoherent(bgDirtyA);
    MakeVRAMFlat_ABGExtPalCoherent(bgExtPalDirtyA);
    MakeVRAMFlat_AOBJExtPalCoherent(objExtPalDirtyA);
    MakeVRAMFlat_BBGCoherent(bgDirtyB);
    MakeVRAMFlat_BBGExtPalCoherent(bgExtPalDirtyB);
    MakeVRAMFlat_BOBJExtPalCoherent(objExtPalDirtyB);

    if (Shadow2D)
        Shadow2D->NoteBGCopied(*this);

    // debug only, see GPU_2DStats.h: which dirty pages really changed
    if (Stats2D)
    {
        Stats2D->NoteCopied(0, GPU2DStats::Flat_BG, VRAMFlat_ABG, bgDirtyA.Data, bgDirtyA.DataLength);
        Stats2D->NoteCopied(0, GPU2DStats::Flat_BGExtPal, VRAMFlat_ABGExtPal, bgExtPalDirtyA.Data, bgExtPalDirtyA.DataLength);
        Stats2D->NoteCopied(0, GPU2DStats::Flat_OBJExtPal, VRAMFlat_AOBJExtPal, objExtPalDirtyA.Data, objExtPalDirtyA.DataLength);
        Stats2D->NoteCopied(1, GPU2DStats::Flat_BG, VRAMFlat_BBG, bgDirtyB.Data, bgDirtyB.DataLength);
        Stats2D->NoteCopied(1, GPU2DStats::Flat_BGExtPal, VRAMFlat_BBGExtPal, bgExtPalDirtyB.Data, bgExtPalDirtyB.DataLength);
        Stats2D->NoteCopied(1, GPU2DStats::Flat_OBJExtPal, VRAMFlat_BOBJExtPal, objExtPalDirtyB.Data, objExtPalDirtyB.DataLength);
    }
}

void GPU::MakeVRAMFlat_2DOBJCoherent(u32 line) noexcept
{
    auto objDirtyA = VRAMDirty_AOBJ.DeriveState(VRAMMap_AOBJ, *this);
    auto objDirtyB = VRAMDirty_BOBJ.DeriveState(VRAMMap_BOBJ, *this);

    // debug only, see GPU_CaptureReads.h
    if (CapReads)
    {
        const CaptureFlatDirty dirty[] = {
            {CapTrack_AOBJ, objDirtyA.Data, objDirtyA.DataLength},
            {CapTrack_BOBJ, objDirtyB.Data, objDirtyB.DataLength},
        };
        NoteCaptureFlatCheck(dirty, 2);
    }

    // debug only, see GPU_2DStats.h
    if (Stats2D)
    {
        Stats2D->NoteOBJDirty(0, objDirtyA.Data, objDirtyA.DataLength);
        Stats2D->NoteOBJDirty(1, objDirtyB.Data, objDirtyB.DataLength);
    }

    // the GPU 2D shadow (Sharper rotated 2D setting or debug.melonade.gpu2d), see GPU_Shadow2D.h
    if (Shadow2D)
    {
        const u64* const bits[2] = {objDirtyA.Data, objDirtyB.Data};
        const u32 words[2] = {objDirtyA.DataLength, objDirtyB.DataLength};
        Shadow2D->NoteOBJDirty(*this, line, bits, words);
    }

    if (EngineBNoHold ? ((objDirtyA && Is2DThreadBusy()) || (objDirtyB && Is2DRingBusy())) : (Is2DThreadBusy() && (objDirtyA || objDirtyB)))
    {
        // as for the BG copies
        if (EngineBNoHold && !(objDirtyA && Is2DThreadBusy()) && Deferred2DPending)
            Wait2DJobs(Jobs2DEnd);
        else
            Sync2D(CapFlush_FlatOBJ);
    }

    MakeVRAMFlat_AOBJCoherent(objDirtyA);
    MakeVRAMFlat_BOBJCoherent(objDirtyB);

    if (Shadow2D)
        Shadow2D->NoteOBJCopied(*this);

    if (Stats2D)
    {
        Stats2D->NoteCopied(0, GPU2DStats::Flat_OBJ, VRAMFlat_AOBJ, objDirtyA.Data, objDirtyA.DataLength);
        Stats2D->NoteCopied(1, GPU2DStats::Flat_OBJ, VRAMFlat_BOBJ, objDirtyB.Data, objDirtyB.DataLength);
    }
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

    Threaded2DState& state = *Threaded2D;
    // Hidden jobs go first; if the 2D thread is done with the rest, draw them here, as waking it costs more.
    u32 published = Jobs2DQueued.load(std::memory_order_relaxed);
    if ((s32)(count - published) > 0)
    {
        // Only on the thread that queued them; another thread's barrier (a savestate) shows them instead.
        if (Jobs2DDone.load(std::memory_order_acquire) == published && state.HiddenBy == std::this_thread::get_id())
        {
            for (u32 i = published; i != Jobs2DEnd; i++)
                GPU2D_Renderer->RunJob(*state.JobPtr[i % Ring2DSize], state.JobEngines[i % Ring2DSize] & (GPU2D::Renderer2D::EngineA | GPU2D::Renderer2D::EngineB));
            Jobs2DEnd = published;
            return;
        }
        Publish2DJobs();
    }

    // the counts wrap, so this compares the distance
    auto reached = [&]() { return (s32)(Jobs2DDone.load(std::memory_order_acquire) - count) >= 0; };

    if (SpinUntil(reached, Spin2DSyncUs, (HeldTo2DThread & 16) != 0))
        return;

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
    for (u32 i = first; i < Deferred2DEnd; i++)
    {
        const GPU2D::LineJob& job = Deferred2DJobs[i];
        if (job.HiresCapture && job.DrawBG && job.BG[0].CaptureLatch && !(job.VRAMMap_LCDC & (1 << ((job.BG[0].CaptureCnt >> 16) & 0x3))))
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

        Queue2DJob(job, job.EngineBDrawn ? (u32)GPU2D::Renderer2D::EngineA : (GPU2D::Renderer2D::EngineA | GPU2D::Renderer2D::EngineB));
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
        bool early = !planned && Is2DRingBusy();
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
    KeepHiresCaptureDst();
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
            GPU3D.VBlank();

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
                    GPU3D.Blit(*this);
                    HiresCaptureBlitDone();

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

template <u32 Size, u32 MappingGranularity>
NonStupidBitField<Size/VRAMDirtyGranularity> VRAMTrackingSet<Size, MappingGranularity>::DeriveState(const u32* currentMappings, GPU& gpu)
{
    NonStupidBitField<Size/VRAMDirtyGranularity> result;
    u16 banksToBeZeroed = 0;
    for (u32 i = 0; i < Size / MappingGranularity; i++)
    {
        if (currentMappings[i] != Mapping[i])
        {
            result.SetRange(i*VRAMBitsPerMapping, VRAMBitsPerMapping);
            banksToBeZeroed |= currentMappings[i];
            Mapping[i] = currentMappings[i];
        }
        else
        {
            u32 mapping = Mapping[i];

            banksToBeZeroed |= mapping;

            while (mapping != 0)
            {
                u32 num = __builtin_ctz(mapping);
                mapping &= ~(1 << num);

                // hack for **speed**
                // this could probably be done less ugly but then we would rely
                // on the compiler for vectorisation
                static_assert(VRAMDirtyGranularity == 512, "");
                if (MappingGranularity == 16*1024)
                {
                    u32 dirty = ((u32*)gpu.VRAMDirty[num].Data)[i & (gpu.VRAMMask[num] >> 14)];
                    result.Data[i / 2] |= (u64)dirty << ((i&1)*32);
                }
                else if (MappingGranularity == 8*1024)
                {
                    u16 dirty = ((u16*)gpu.VRAMDirty[num].Data)[i & (gpu.VRAMMask[num] >> 13)];
                    result.Data[i / 4] |= (u64)dirty << ((i&3)*16);
                }
                else if (MappingGranularity == 128*1024)
                {
                    result.Data[i * 4 + 0] |= gpu.VRAMDirty[num].Data[0];
                    result.Data[i * 4 + 1] |= gpu.VRAMDirty[num].Data[1];
                    result.Data[i * 4 + 2] |= gpu.VRAMDirty[num].Data[2];
                    result.Data[i * 4 + 3] |= gpu.VRAMDirty[num].Data[3];
                }
                else
                {
                    // welp
                    abort();
                }
            }
        }
    }

    while (banksToBeZeroed != 0)
    {
        u32 num = __builtin_ctz(banksToBeZeroed);
        banksToBeZeroed &= ~(1 << num);
        gpu.VRAMDirty[num].Clear();
    }

    return result;
}

template NonStupidBitField<32*1024/VRAMDirtyGranularity> VRAMTrackingSet<32*1024, 8*1024>::DeriveState(const u32*, GPU& gpu);
template NonStupidBitField<8*1024/VRAMDirtyGranularity> VRAMTrackingSet<8*1024, 8*1024>::DeriveState(const u32*, GPU& gpu);
template NonStupidBitField<512*1024/VRAMDirtyGranularity> VRAMTrackingSet<512*1024, 128*1024>::DeriveState(const u32*, GPU& gpu);
template NonStupidBitField<128*1024/VRAMDirtyGranularity> VRAMTrackingSet<128*1024, 16*1024>::DeriveState(const u32*, GPU& gpu);
template NonStupidBitField<256*1024/VRAMDirtyGranularity> VRAMTrackingSet<256*1024, 16*1024>::DeriveState(const u32*, GPU& gpu);
template NonStupidBitField<512*1024/VRAMDirtyGranularity> VRAMTrackingSet<512*1024, 16*1024>::DeriveState(const u32*, GPU& gpu);



bool GPU::MakeVRAMFlat_TextureCoherent(NonStupidBitField<512*1024/VRAMDirtyGranularity>& dirty) noexcept
{
    return CopyLinearVRAM<128*1024>(VRAMFlat_Texture, VRAMMap_Texture, dirty, &GPU::ReadVRAM_Texture<u64>);
}
bool GPU::MakeVRAMFlat_TexPalCoherent(NonStupidBitField<128*1024/VRAMDirtyGranularity>& dirty) noexcept
{
    return CopyLinearVRAM<16*1024>(VRAMFlat_TexPal, VRAMMap_TexPal, dirty, &GPU::ReadVRAM_TexPal<u64>);
}

bool GPU::MakeVRAMFlat_ABGCoherent(NonStupidBitField<512*1024/VRAMDirtyGranularity>& dirty) noexcept
{
    return CopyLinearVRAM<16*1024>(VRAMFlat_ABG, VRAMMap_ABG, dirty, &GPU::ReadVRAM_ABG<u64>);
}
bool GPU::MakeVRAMFlat_BBGCoherent(NonStupidBitField<128*1024/VRAMDirtyGranularity>& dirty) noexcept
{
    return CopyLinearVRAM<16*1024>(VRAMFlat_BBG, VRAMMap_BBG, dirty, &GPU::ReadVRAM_BBG<u64>);
}

bool GPU::MakeVRAMFlat_AOBJCoherent(NonStupidBitField<256*1024/VRAMDirtyGranularity>& dirty) noexcept
{
    return CopyLinearVRAM<16*1024>(VRAMFlat_AOBJ, VRAMMap_AOBJ, dirty, &GPU::ReadVRAM_AOBJ<u64>);
}
bool GPU::MakeVRAMFlat_BOBJCoherent(NonStupidBitField<128*1024/VRAMDirtyGranularity>& dirty) noexcept
{
    return CopyLinearVRAM<16*1024>(VRAMFlat_BOBJ, VRAMMap_BOBJ, dirty, &GPU::ReadVRAM_BOBJ<u64>);
}

bool GPU::MakeVRAMFlat_ABGExtPalCoherent(NonStupidBitField<32*1024/VRAMDirtyGranularity>& dirty) noexcept
{
    return CopyLinearVRAM<8*1024>(VRAMFlat_ABGExtPal, VRAMMap_ABGExtPal, dirty, &GPU::ReadVRAM_ABGExtPal<u64>);
}
bool GPU::MakeVRAMFlat_BBGExtPalCoherent(NonStupidBitField<32*1024/VRAMDirtyGranularity>& dirty) noexcept
{
    return CopyLinearVRAM<8*1024>(VRAMFlat_BBGExtPal, VRAMMap_BBGExtPal, dirty, &GPU::ReadVRAM_BBGExtPal<u64>);
}

bool GPU::MakeVRAMFlat_AOBJExtPalCoherent(NonStupidBitField<8*1024/VRAMDirtyGranularity>& dirty) noexcept
{
    return CopyLinearVRAM<8*1024>(VRAMFlat_AOBJExtPal, &VRAMMap_AOBJExtPal, dirty, &GPU::ReadVRAM_AOBJExtPal<u64>);
}
bool GPU::MakeVRAMFlat_BOBJExtPalCoherent(NonStupidBitField<8*1024/VRAMDirtyGranularity>& dirty) noexcept
{
    return CopyLinearVRAM<8*1024>(VRAMFlat_BOBJExtPal, &VRAMMap_BOBJExtPal, dirty, &GPU::ReadVRAM_BOBJExtPal<u64>);
}
}
