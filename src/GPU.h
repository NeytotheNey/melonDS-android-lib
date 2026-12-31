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

#ifndef GPU_H
#define GPU_H

#include <atomic>
#include <memory>

#include "GPU2D.h"
#include "GPU3D.h"
#include "GPU3D_Adaptive.h"
#include "NonStupidBitfield.h"

namespace melonDS
{
class GPU3D;
class ARMJIT;
namespace Platform { struct Thread; }

static constexpr u32 VRAMDirtyGranularity = 512;
class GPU;
struct CaptureReadCounter;
struct CaptureFlatDirty;
struct GPU2DStats;
struct Shadow2DRecorder;
class GLThread;

// debug only (GPU_CaptureReads.h): the flat VRAM copies' trackers, as GPU::MakeVRAMFlat_2DBG/OBJCoherent check them
enum : u32
{
    CapTrack_ABG = 0,
    CapTrack_ABGExtPal,
    CapTrack_AOBJExtPal,
    CapTrack_BBG,
    CapTrack_BBGExtPal,
    CapTrack_BOBJExtPal,
    CapTrack_AOBJ,
    CapTrack_BOBJ,
    CapTrack_Count,
};

// Debug only (GPU_CaptureReads.h): what asked for held capture lines to be drawn; read only while counting.
enum : u8
{
    CapFlush_Other = 0,     // anything not named below
    CapFlush_Read,          // ReadVRAM_LCDC, split into the next two when it's counted
    CapFlush_ReadARM9,
    CapFlush_ReadDMA,
    CapFlush_Write,         // WriteVRAM_LCDC
    CapFlush_VRAMCNT,       // MapVRAM_*
    CapFlush_Palette,       // WritePalette
    CapFlush_OAM,           // WriteOAM
    CapFlush_FlatBG,        // a flat VRAM copy is about to change: BG or extended palettes (MakeVRAMFlat_2DBGCoherent)
    CapFlush_FlatOBJ,       // or OBJ (MakeVRAMFlat_2DOBJCoherent)
    CapFlush_Line192,       // the usual one: the frame-end barrier before the Blit
    CapFlush_Line215,       // lines still held at the 3D render (a VCount write skipped line 192)
    CapFlush_LateBlit,      // a late Blit is due (Sync2D with BlitPending)
    CapFlush_Savestate,     // GPU::DoSavestate
    CapFlush_NotHeld,       // a line that isn't held comes next (GPU::Begin2DJob)
    CapFlush_Full,          // the held line buffer is full (a VCount write)
    CapFlush_FrameEnd,      // GPU::FinishFrame (a VCount write skipped lines 192 and 215)
    CapFlush_PowCnt,        // GPU::SetPowerCnt
    CapFlush_HalfCam,       // HalfCamera's real scene redraw at line 0
    CapFlush_Count,
};

// Why a frame's hi-res capture isn't redone at the 3D scale; the 2D renderer sets the first four.
enum : u32
{
    HiresCapSkip_Layout   = 1 << 0, // the destination, its offset or the size changed between lines
    HiresCapSkip_VCount   = 1 << 1, // a VCount write: a captured line isn't the line it was drawn as,
                                    // or lines held from an earlier frame go into this record
    HiresCapSkip_Abort    = 1 << 2, // the 3D frame was aborted, so the capture read no 3D
    HiresCapSkip_NoLCDC   = 1 << 3, // the destination bank isn't in LCDC mode
    HiresCapSkip_Size     = 1 << 4, // 128x128 (two lines per bank row)
    HiresCapSkip_Wrap     = 1 << 5, // the rectangle wraps past row 255
    HiresCapSkip_Missing  = 1 << 6, // not every line of the rectangle was captured
    HiresCapSkip_Written  = 1 << 7, // the CPU wrote or remapped the destination during the capture
    HiresCapSkip_Native1x = 1 << 8, // at 1x the native capture is already what the pass would make
    HiresCapSkip_Shader   = 1 << 9, // the capture program didn't build
    HiresCapSkip_Count    = 10,
};

// What DoCapture saw on each capture line, for the compositor's capture pass; written on the emulator thread.
struct HiresCaptureRecord
{
    u32 Skip;               // HiresCapSkip_* bits
    u32 LineMask[6];        // the capture lines recorded
    u32 Layout;             // the first line's destination bank, offset and size (DISPCAPCNT bits 16-21)
    u8 DstMask;             // the banks this frame captured into (see GPU::NativeCapturedSincePass)
    u8 OffsetMask;          // the ones of them captured at a non-zero offset
    u8 StaleMask;           // GPU::NativeCapturedSincePass before this frame's lines: banks an earlier
                            // capture wrote that no pass redid

    struct Line
    {
        u32 CaptureCnt;
        u16 RenderXPos;     // the 3D X scroll the line's 3D was fetched with
        u8 SrcBBank;        // source B's LCDC bank and the row DoCapture read
        u8 SrcBRow;
        bool SrcBPresent;   // DoCapture's srcB != NULL: without it, it takes its A-only branch
        bool SrcBFIFO;      // source B is the display FIFO
    };
    Line Lines[192];

    // the three accelerated 2D planes (val1, val2, val3) before DoCapture composites plane 0
    u32 Planes[192][256*3];
    // source B as DoCapture read it
    u16 SrcB[192][256];
    // The destination bank as native capture left it at line 192, for when the Blit waits for line 215.
    bool DstNativeKept;
    u16 DstNative[256][256];

    void Clear() noexcept
    {
        Skip = 0;
        for (u32& mask : LineMask) mask = 0;
        Layout = 0;
        DstMask = 0;
        OffsetMask = 0;
        DstNativeKept = false;
    }

    bool HasLine(u32 line) const noexcept { return (LineMask[line >> 5] >> (line & 31)) & 1; }
};

template <u32 Size, u32 MappingGranularity>
struct VRAMTrackingSet
{
    u16 Mapping[Size / MappingGranularity];

    const u32 VRAMBitsPerMapping = MappingGranularity / VRAMDirtyGranularity;

    void Reset()
    {
        for (u32 i = 0; i < Size / MappingGranularity; i++)
        {
            // this is not a real VRAM bank
            // so it will always be a mismatch => the bank will be completely invalidated
            Mapping[i] = 0x8000;
        }
    }
    NonStupidBitField<Size/VRAMDirtyGranularity> DeriveState(const u32* currentMappings, GPU& gpu);
};

class GPU
{
public:
    explicit GPU(melonDS::NDS& nds, std::unique_ptr<Renderer3D>&& renderer3d = nullptr, std::unique_ptr<GPU2D::Renderer2D>&& renderer2d = nullptr) noexcept;
    ~GPU() noexcept;
    void Reset() noexcept;
    void Stop() noexcept;

    void DoSavestate(Savestate* file) noexcept;

    /// Sets the active renderer to the renderer given in the provided pointer.
    /// The pointer is moved-from, so it will be \c nullptr after this method is called.
    /// If the pointer is \c nullptr, the renderer is reset to the default renderer.
    void SetRenderer3D(std::unique_ptr<Renderer3D>&& renderer) noexcept;
    [[nodiscard]] const Renderer3D& GetRenderer3D() const noexcept { return GPU3D.GetCurrentRenderer(); }
    [[nodiscard]] Renderer3D& GetRenderer3D() noexcept { return GPU3D.GetCurrentRenderer(); }

    u8* GetUniqueBankPtr(u32 mask, u32 offset) noexcept;
    const u8* GetUniqueBankPtr(u32 mask, u32 offset) const noexcept;

    void SetRenderer2D(std::unique_ptr<GPU2D::Renderer2D>&& renderer) noexcept { Sync2D(); GPU2D_Renderer = std::move(renderer); }
    [[nodiscard]] const GPU2D::Renderer2D& GetRenderer2D() const noexcept { return *GPU2D_Renderer; }
    [[nodiscard]] GPU2D::Renderer2D& GetRenderer2D() noexcept { return *GPU2D_Renderer; }

    /// Draws the 2D layers on their own thread when true; call between frames; off by default.
    void SetThreaded2D(bool threaded) noexcept;
    [[nodiscard]] bool IsThreaded2D() const noexcept { return Threaded2D != nullptr; }
    /// The 2D thread while threaded 2D is on, otherwise null (so the frontend can find it, e.g. for CPU hints)
    [[nodiscard]] Platform::Thread* Get2DThread() const noexcept;

    /// The 2D barrier: call before changing anything a queued line reads (LCDC banks, mappings, flat copies, framebuffers).
    void Sync2D(u8 flushCause = CapFlush_Other, bool blitAfter3D = true) noexcept
    {
        // Lines queued at 192 first: Held2DDone waits for the ring, and bit 32 needs to see if the 2D thread still drew them.
        if (Held2DQueued)
            Held2DDone(flushCause == CapFlush_FrameEnd || flushCause == CapFlush_LateBlit);
        if (Is2DRingBusy())
            Wait2DJobs(Jobs2DEnd);
        if (Deferred2DPending)
            Flush2DDeferred(flushCause);
        if (BlitPending || (BlitAfter3DPending && blitAfter3D))
            RunLateBlit();
    }

    /// Barrier for LCDC bank writes; it only syncs while a held or queued line may still read or write one.
    void Sync2DForLCDC(u8 flushCause) noexcept
    {
        if (Queued2DReadsLCDC)
        {
            // debug only, see GPU_CaptureReads.h
            if (CapReads)
                NoteCaptureBarrier();

            // a Blit left for after the 3D render stays: it reads no LCDC bank (see BlitAfter3DPending)
            Sync2D(flushCause, false);
            Queued2DReadsLCDC = false;
        }
    }

    void MapVRAM_AB(u32 bank, u8 cnt) noexcept;
    void MapVRAM_CD(u32 bank, u8 cnt) noexcept;
    void MapVRAM_E(u32 bank, u8 cnt) noexcept;
    void MapVRAM_FG(u32 bank, u8 cnt) noexcept;
    void MapVRAM_H(u32 bank, u8 cnt) noexcept;
    void MapVRAM_I(u32 bank, u8 cnt) noexcept;

    template<typename T>
    T ReadVRAM_LCDC(u32 addr) noexcept
    {
        // Display capture writes an LCDC bank, so draw the held lines first and wait for those queued at 192.
        if (Deferred2DPending)
            Flush2DDeferred(CapFlush_Read);
        if (Held2DQueued && !(HeldTo2DThread & 8))
            Held2DDone();

        int bank;

        switch (addr & 0xFF8FC000)
        {
        case 0x06800000: case 0x06804000: case 0x06808000: case 0x0680C000:
        case 0x06810000: case 0x06814000: case 0x06818000: case 0x0681C000:
            bank = 0;
            addr &= 0x1FFFF;
            break;

        case 0x06820000: case 0x06824000: case 0x06828000: case 0x0682C000:
        case 0x06830000: case 0x06834000: case 0x06838000: case 0x0683C000:
            bank = 1;
            addr &= 0x1FFFF;
            break;

        case 0x06840000: case 0x06844000: case 0x06848000: case 0x0684C000:
        case 0x06850000: case 0x06854000: case 0x06858000: case 0x0685C000:
            bank = 2;
            addr &= 0x1FFFF;
            break;

        case 0x06860000: case 0x06864000: case 0x06868000: case 0x0686C000:
        case 0x06870000: case 0x06874000: case 0x06878000: case 0x0687C000:
            bank = 3;
            addr &= 0x1FFFF;
            break;

        case 0x06880000: case 0x06884000: case 0x06888000: case 0x0688C000:
            bank = 4;
            addr &= 0xFFFF;
            break;

        case 0x06890000:
            bank = 5;
            addr &= 0x3FFF;
            break;

        case 0x06894000:
            bank = 6;
            addr &= 0x3FFF;
            break;

        case 0x06898000:
        case 0x0689C000:
            bank = 7;
            addr &= 0x7FFF;
            break;

        case 0x068A0000:
            bank = 8;
            addr &= 0x3FFF;
            break;

        default: return 0;
        }

        if (Held2DQueued && (Held2DWrites & (1 << bank)))
            Held2DDone();

        if (VRAMMap_LCDC & (1<<bank))
        {
            // debug only, see GPU_CaptureReads.h
            if (CapReads && bank < 4)
                NoteCaptureRead(bank, addr);

            return *(T*)&VRAM[bank][addr];
        }

        return 0;
    }

    template<typename T>
    void WriteVRAM_LCDC(u32 addr, T val)
    {
        // VRAM display reads LCDC banks directly; BG/OBJ writers below need no barrier (they use the flat copies).
        Sync2DForLCDC(CapFlush_Write);

        int bank;

        switch (addr & 0xFF8FC000)
        {
        case 0x06800000: case 0x06804000: case 0x06808000: case 0x0680C000:
        case 0x06810000: case 0x06814000: case 0x06818000: case 0x0681C000:
            bank = 0;
            addr &= 0x1FFFF;
            break;

        case 0x06820000: case 0x06824000: case 0x06828000: case 0x0682C000:
        case 0x06830000: case 0x06834000: case 0x06838000: case 0x0683C000:
            bank = 1;
            addr &= 0x1FFFF;
            break;

        case 0x06840000: case 0x06844000: case 0x06848000: case 0x0684C000:
        case 0x06850000: case 0x06854000: case 0x06858000: case 0x0685C000:
            bank = 2;
            addr &= 0x1FFFF;
            break;

        case 0x06860000: case 0x06864000: case 0x06868000: case 0x0686C000:
        case 0x06870000: case 0x06874000: case 0x06878000: case 0x0687C000:
            bank = 3;
            addr &= 0x1FFFF;
            break;

        case 0x06880000: case 0x06884000: case 0x06888000: case 0x0688C000:
            bank = 4;
            addr &= 0xFFFF;
            break;

        case 0x06890000:
            bank = 5;
            addr &= 0x3FFF;
            break;

        case 0x06894000:
            bank = 6;
            addr &= 0x3FFF;
            break;

        case 0x06898000:
        case 0x0689C000:
            bank = 7;
            addr &= 0x7FFF;
            break;

        case 0x068A0000:
            bank = 8;
            addr &= 0x3FFF;
            break;

        default: return;
        }

        if (VRAMMap_LCDC & (1<<bank))
        {
            *(T*)&VRAM[bank][addr] = val;
            VRAMDirty[bank][addr / VRAMDirtyGranularity] = true;

            // banks A-D can hold a hi-res capture copy, which this write makes stale
            if (bank < 4)
            {
                NoteHiresCaptureWrite(bank);

                // debug only, see GPU_CaptureReads.h
                if (CapReads)
                    NoteCaptureWrite(bank, addr);
            }
        }
    }


    template<typename T>
    T ReadVRAM_ABG(u32 addr) const noexcept
    {
        u8* ptr = VRAMPtr_ABG[(addr >> 14) & 0x1F];
        if (ptr) return *(T*)&ptr[addr & 0x3FFF];

        T ret = 0;
        u32 mask = VRAMMap_ABG[(addr >> 14) & 0x1F];

        if (mask & (1<<0)) ret |= *(T*)&VRAM_A[addr & 0x1FFFF];
        if (mask & (1<<1)) ret |= *(T*)&VRAM_B[addr & 0x1FFFF];
        if (mask & (1<<2)) ret |= *(T*)&VRAM_C[addr & 0x1FFFF];
        if (mask & (1<<3)) ret |= *(T*)&VRAM_D[addr & 0x1FFFF];
        if (mask & (1<<4)) ret |= *(T*)&VRAM_E[addr & 0xFFFF];
        if (mask & (1<<5)) ret |= *(T*)&VRAM_F[addr & 0x3FFF];
        if (mask & (1<<6)) ret |= *(T*)&VRAM_G[addr & 0x3FFF];

        return ret;
    }

    template<typename T>
    void WriteVRAM_ABG(u32 addr, T val)
    {
        u32 mask = VRAMMap_ABG[(addr >> 14) & 0x1F];

        // debug only, see GPU_CaptureReads.h. what's there now, before this write replaces it
        if (CapReads && mask)
            NoteCaptureFlatWrite(CapTrack_ABG, addr & 0x7FFFF, sizeof(T), ReadVRAM_ABG<T>(addr) != val);

        if (mask & (1<<0))
        {
            VRAMDirty[0][(addr & 0x1FFFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_A[addr & 0x1FFFF] = val;
        }
        if (mask & (1<<1))
        {
            VRAMDirty[1][(addr & 0x1FFFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_B[addr & 0x1FFFF] = val;
        }
        if (mask & (1<<2))
        {
            VRAMDirty[2][(addr & 0x1FFFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_C[addr & 0x1FFFF] = val;
        }
        if (mask & (1<<3))
        {
            VRAMDirty[3][(addr & 0x1FFFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_D[addr & 0x1FFFF] = val;
        }
        if (mask & (1<<4))
        {
            VRAMDirty[4][(addr & 0xFFFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_E[addr & 0xFFFF] = val;
        }
        if (mask & (1<<5))
        {
            VRAMDirty[5][(addr & 0x3FFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_F[addr & 0x3FFF] = val;
        }
        if (mask & (1<<6))
        {
            VRAMDirty[6][(addr & 0x3FFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_G[addr & 0x3FFF] = val;
        }
    }


    template<typename T>
    T ReadVRAM_AOBJ(u32 addr) const noexcept
    {
        u8* ptr = VRAMPtr_AOBJ[(addr >> 14) & 0xF];
        if (ptr) return *(T*)&ptr[addr & 0x3FFF];

        T ret = 0;
        u32 mask = VRAMMap_AOBJ[(addr >> 14) & 0xF];

        if (mask & (1<<0)) ret |= *(T*)&VRAM_A[addr & 0x1FFFF];
        if (mask & (1<<1)) ret |= *(T*)&VRAM_B[addr & 0x1FFFF];
        if (mask & (1<<4)) ret |= *(T*)&VRAM_E[addr & 0xFFFF];
        if (mask & (1<<5)) ret |= *(T*)&VRAM_F[addr & 0x3FFF];
        if (mask & (1<<6)) ret |= *(T*)&VRAM_G[addr & 0x3FFF];

        return ret;
    }

    template<typename T>
    void WriteVRAM_AOBJ(u32 addr, T val)
    {
        u32 mask = VRAMMap_AOBJ[(addr >> 14) & 0xF];

        // debug only, see GPU_CaptureReads.h. what's there now, before this write replaces it
        if (CapReads && mask)
            NoteCaptureFlatWrite(CapTrack_AOBJ, addr & 0x3FFFF, sizeof(T), ReadVRAM_AOBJ<T>(addr) != val);

        if (mask & (1<<0))
        {
            VRAMDirty[0][(addr & 0x1FFFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_A[addr & 0x1FFFF] = val;
        }
        if (mask & (1<<1))
        {
            VRAMDirty[1][(addr & 0x1FFFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_B[addr & 0x1FFFF] = val;
        }
        if (mask & (1<<4))
        {
            VRAMDirty[4][(addr & 0xFFFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_E[addr & 0xFFFF] = val;
        }
        if (mask & (1<<5))
        {
            VRAMDirty[5][(addr & 0x3FFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_F[addr & 0x3FFF] = val;
        }
        if (mask & (1<<6))
        {
            VRAMDirty[6][(addr & 0x3FFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_G[addr & 0x3FFF] = val;
        }
    }


    template<typename T>
    T ReadVRAM_BBG(u32 addr) const noexcept
    {
        u8* ptr = VRAMPtr_BBG[(addr >> 14) & 0x7];
        if (ptr) return *(T*)&ptr[addr & 0x3FFF];

        T ret = 0;
        u32 mask = VRAMMap_BBG[(addr >> 14) & 0x7];

        if (mask & (1<<2)) ret |= *(T*)&VRAM_C[addr & 0x1FFFF];
        if (mask & (1<<7)) ret |= *(T*)&VRAM_H[addr & 0x7FFF];
        if (mask & (1<<8)) ret |= *(T*)&VRAM_I[addr & 0x3FFF];

        return ret;
    }

    template<typename T>
    void WriteVRAM_BBG(u32 addr, T val)
    {
        u32 mask = VRAMMap_BBG[(addr >> 14) & 0x7];

        // debug only, see GPU_CaptureReads.h. what's there now, before this write replaces it
        if (CapReads && mask)
            NoteCaptureFlatWrite(CapTrack_BBG, addr & 0x1FFFF, sizeof(T), ReadVRAM_BBG<T>(addr) != val);

        if (mask & (1<<2))
        {
            VRAMDirty[2][(addr & 0x1FFFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_C[addr & 0x1FFFF] = val;
        }
        if (mask & (1<<7))
        {
            VRAMDirty[7][(addr & 0x7FFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_H[addr & 0x7FFF] = val;
        }
        if (mask & (1<<8))
        {
            VRAMDirty[8][(addr & 0x3FFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_I[addr & 0x3FFF] = val;
        }
    }


    template<typename T>
    T ReadVRAM_BOBJ(u32 addr) const noexcept
    {
        u8* ptr = VRAMPtr_BOBJ[(addr >> 14) & 0x7];
        if (ptr) return *(T*)&ptr[addr & 0x3FFF];

        T ret = 0;
        u32 mask = VRAMMap_BOBJ[(addr >> 14) & 0x7];

        if (mask & (1<<3)) ret |= *(T*)&VRAM_D[addr & 0x1FFFF];
        if (mask & (1<<8)) ret |= *(T*)&VRAM_I[addr & 0x3FFF];

        return ret;
    }

    template<typename T>
    void WriteVRAM_BOBJ(u32 addr, T val)
    {
        u32 mask = VRAMMap_BOBJ[(addr >> 14) & 0x7];

        // debug only, see GPU_CaptureReads.h. what's there now, before this write replaces it
        if (CapReads && mask)
            NoteCaptureFlatWrite(CapTrack_BOBJ, addr & 0x1FFFF, sizeof(T), ReadVRAM_BOBJ<T>(addr) != val);

        if (mask & (1<<3))
        {
            VRAMDirty[3][(addr & 0x1FFFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_D[addr & 0x1FFFF] = val;
        }
        if (mask & (1<<8))
        {
            VRAMDirty[8][(addr & 0x3FFF) / VRAMDirtyGranularity] = true;
            *(T*)&VRAM_I[addr & 0x3FFF] = val;
        }
    }

    template<typename T>
    T ReadVRAM_ARM7(u32 addr) const noexcept
    {
        T ret = 0;
        u32 mask = VRAMMap_ARM7[(addr >> 17) & 0x1];

        if (mask & (1<<2)) ret |= *(T*)&VRAM_C[addr & 0x1FFFF];
        if (mask & (1<<3)) ret |= *(T*)&VRAM_D[addr & 0x1FFFF];

        return ret;
    }

    template<typename T>
    void WriteVRAM_ARM7(u32 addr, T val)
    {
        u32 mask = VRAMMap_ARM7[(addr >> 17) & 0x1];

        if (mask & (1<<2)) *(T*)&VRAM_C[addr & 0x1FFFF] = val;
        if (mask & (1<<3)) *(T*)&VRAM_D[addr & 0x1FFFF] = val;
    }


    template<typename T>
    T ReadVRAM_BG(u32 addr) const noexcept
    {
        if ((addr & 0xFFE00000) == 0x06000000)
            return ReadVRAM_ABG<T>(addr);
        else
            return ReadVRAM_BBG<T>(addr);
    }

    template<typename T>
    T ReadVRAM_OBJ(u32 addr) const noexcept
    {
        if ((addr & 0xFFE00000) == 0x06400000)
            return ReadVRAM_AOBJ<T>(addr);
        else
            return ReadVRAM_BOBJ<T>(addr);
    }


    template<typename T>
    T ReadVRAM_Texture(u32 addr) const noexcept
    {
        T ret = 0;
        u32 mask = VRAMMap_Texture[(addr >> 17) & 0x3];

        if (mask & (1<<0)) ret |= *(T*)&VRAM_A[addr & 0x1FFFF];
        if (mask & (1<<1)) ret |= *(T*)&VRAM_B[addr & 0x1FFFF];
        if (mask & (1<<2)) ret |= *(T*)&VRAM_C[addr & 0x1FFFF];
        if (mask & (1<<3)) ret |= *(T*)&VRAM_D[addr & 0x1FFFF];

        return ret;
    }

    template<typename T>
    T ReadVRAM_TexPal(u32 addr) const noexcept
    {
        T ret = 0;
        u32 mask = VRAMMap_TexPal[(addr >> 14) & 0x7];

        if (mask & (1<<4)) ret |= *(T*)&VRAM_E[addr & 0xFFFF];
        if (mask & (1<<5)) ret |= *(T*)&VRAM_F[addr & 0x3FFF];
        if (mask & (1<<6)) ret |= *(T*)&VRAM_G[addr & 0x3FFF];

        return ret;
    }

    template<typename T>
    T ReadPalette(u32 addr) const noexcept
    {
        return *(T*)&Palette[addr & 0x7FF];
    }

    template<typename T>
    void WritePalette(u32 addr, T val)
    {
        // Queued lines read a copy, so only held ones draw first; with EngineBNoHold they don't read engine B's half.
        if (!(EngineBNoHold && (addr & 0x400)))
        {
            if (CapReads)
                NoteCaptureBarrier();
            if (Deferred2DPending)
                Flush2DDeferred(CapFlush_Palette);
        }
        addr &= 0x7FF;

        *(T*)&Palette[addr] = val;
        PaletteDirty |= 1 << (addr / VRAMDirtyGranularity);
        PalOAMWritten = true;
    }

    template<typename T>
    T ReadOAM(u32 addr) const noexcept
    {
        return *(T*)&OAM[addr & 0x7FF];
    }

    template<typename T>
    void WriteOAM(u32 addr, T val)
    {
        // as WritePalette
        if (!(EngineBNoHold && (addr & 0x400)))
        {
            if (CapReads)
                NoteCaptureBarrier();
            if (Deferred2DPending)
                Flush2DDeferred(CapFlush_OAM);
        }
        addr &= 0x7FF;

        *(T*)&OAM[addr] = val;
        OAMDirty |= 1 << (addr / 1024);
        PalOAMWritten = true;
    }

    template <typename T>
    inline T ReadVRAMFlat_Texture(u32 addr) const
    {
        return *(T*)&VRAMFlat_Texture[addr & 0x7FFFF];
    }
    template <typename T>
    inline T ReadVRAMFlat_TexPal(u32 addr) const
    {
        return *(T*)&VRAMFlat_TexPal[addr & 0x1FFFF];
    }

    void SetPowerCnt(u32 val) noexcept;

    void StartFrame() noexcept;
    void FinishFrame(u32 lines) noexcept;
    void BlankFrame() noexcept;
    void StartScanline(u32 line) noexcept;
    void StartHBlank(u32 line) noexcept;

    void DisplayFIFO(u32 x) noexcept;

    void SetDispStat(u32 cpu, u16 val, u16 mask = 0xFFFF) noexcept;

    void SetVCount(u16 val, u16 mask = 0xFFFF) noexcept;
    bool MakeVRAMFlat_ABGCoherent(NonStupidBitField<512*1024/VRAMDirtyGranularity>& dirty) noexcept;
    bool MakeVRAMFlat_BBGCoherent(NonStupidBitField<128*1024/VRAMDirtyGranularity>& dirty) noexcept;

    bool MakeVRAMFlat_AOBJCoherent(NonStupidBitField<256*1024/VRAMDirtyGranularity>& dirty) noexcept;
    bool MakeVRAMFlat_BOBJCoherent(NonStupidBitField<128*1024/VRAMDirtyGranularity>& dirty) noexcept;

    bool MakeVRAMFlat_ABGExtPalCoherent(NonStupidBitField<32*1024/VRAMDirtyGranularity>& dirty) noexcept;
    bool MakeVRAMFlat_BBGExtPalCoherent(NonStupidBitField<32*1024/VRAMDirtyGranularity>& dirty) noexcept;

    bool MakeVRAMFlat_AOBJExtPalCoherent(NonStupidBitField<8*1024/VRAMDirtyGranularity>& dirty) noexcept;
    bool MakeVRAMFlat_BOBJExtPalCoherent(NonStupidBitField<8*1024/VRAMDirtyGranularity>& dirty) noexcept;

    bool MakeVRAMFlat_TextureCoherent(NonStupidBitField<512*1024/VRAMDirtyGranularity>& dirty) noexcept;
    bool MakeVRAMFlat_TexPalCoherent(NonStupidBitField<128*1024/VRAMDirtyGranularity>& dirty) noexcept;

    void SyncDirtyFlags() noexcept;

    melonDS::NDS& NDS;
    u16 VCount = 0;
    u16 TotalScanlines = 0;
    u16 DispStat[2] {};
    u8 VRAMCNT[9] {};
    u8 VRAMSTAT = 0;

    alignas(u64) u8 Palette[2*1024] {};
    alignas(u64) u8 OAM[2*1024] {};

    alignas(u64) u8 VRAM_A[128*1024] {};
    alignas(u64) u8 VRAM_B[128*1024] {};
    alignas(u64) u8 VRAM_C[128*1024] {};
    alignas(u64) u8 VRAM_D[128*1024] {};
    alignas(u64) u8 VRAM_E[ 64*1024] {};
    alignas(u64) u8 VRAM_F[ 16*1024] {};
    alignas(u64) u8 VRAM_G[ 16*1024] {};
    alignas(u64) u8 VRAM_H[ 32*1024] {};
    alignas(u64) u8 VRAM_I[ 16*1024] {};

    u8* const VRAM[9]     = {VRAM_A,  VRAM_B,  VRAM_C,  VRAM_D,  VRAM_E, VRAM_F, VRAM_G, VRAM_H, VRAM_I};
    u32 const VRAMMask[9] = {0x1FFFF, 0x1FFFF, 0x1FFFF, 0x1FFFF, 0xFFFF, 0x3FFF, 0x3FFF, 0x7FFF, 0x3FFF};

    u32 VRAMMap_LCDC = 0;
    u32 VRAMMap_ABG[0x20] {};
    u32 VRAMMap_AOBJ[0x10] {};
    u32 VRAMMap_BBG[0x8] {};
    u32 VRAMMap_BOBJ[0x8] {};
    u32 VRAMMap_ABGExtPal[4] {};
    u32 VRAMMap_AOBJExtPal {};
    u32 VRAMMap_BBGExtPal[4] {};
    u32 VRAMMap_BOBJExtPal {};
    u32 VRAMMap_Texture[4] {};
    u32 VRAMMap_TexPal[8] {};
    u32 VRAMMap_ARM7[2] {};

    u8* VRAMPtr_ABG[0x20] {};
    u8* VRAMPtr_AOBJ[0x10] {};
    u8* VRAMPtr_BBG[0x8] {};
    u8* VRAMPtr_BOBJ[0x8] {};

    int FrontBuffer = 0;
    // [buffer][screen]: 256 x 192 BGRA, or the accelerated line format GPU2D::AccelFramebufferWords.
    std::unique_ptr<u32[]> Framebuffer[2][2] {};

    // debug only: log a checksum of both 2D framebuffers at the end of every frame (see LogHash2D)
    bool Hash2DLogging = false;
    // Hold display capture lines until line 192 with an accelerated 3D renderer; a debug switch turns it off.
    bool DeferCapture2D = true;
    // Draw engine B's part of held lines at once and hold only engine A's; set between games.
    bool EngineBNoHold = true;
    // Held capture lines on the 2D thread, a sum of bits (see code-notes.md); 0 is the old path.
    int HeldTo2DThread = 63;
    // With DeferCapture2D, submit the GPU work held lines wait for right away; a debug switch turns it off.
    bool EarlyFlushCapture = true;
    // OpenGL: clear the shadow mask per scanline like the software renderer; a debug switch turns it off.
    bool ShadowMaskLineClear = true;
    // OpenGL: depth-equal shadow masks and shadows (attr bit 14) get the DS margin; a debug switch turns it off.
    bool ShadowMaskDepthTest = true;
    // OpenGL: other depth-equal polygons get the far side of the DS margin too; a debug switch turns it off.
    bool EqualDepthMargin = true;
    // OpenGL, and Vulkan for bits 0 and 1: skip translucent-pass draws that can't change a pixel, a bit each; 0 draws as before.
    int GLTransSkip = 3;
    // OpenGL: skip the edge pass in frames where nothing set the edge flag (exact); 0 draws as before.
    int GLEdgeSkip = 1;
    // OpenGL edge marking: 0 off, 1 outline rule at any scale, 2 every opaque fragment; the frontend sets it.
    int GLEdgeMark = 1;
    // OpenGL edge speedups, a bit each: bit 0 early discard (off), bit 1 flat edge varyings (on).
    int GLEdgeFast = 2;
    // OpenGL D1, a bit each: plain clear by glClearBuffer, and invalidate the attr and depth targets after the frame.
    int GLClearFast = 3;
    // OpenGL: opaque polygons that can't discard use a no-discard program for early depth test; bit 1 adds scanned textures.
    int GLNoDiscard = 3;
    // OpenGL renderer: orphan ShaderConfigUBO before mapping each frame so drivers don't stall on the last frame's draws; 0 is the old map.
    int GLBufOrphan = 1;
    // OpenGL renderer floor seams, a sum of bits: 1 keeps hi-res vertex fractions, 2 adds skirts to opaque polygons; 0 draws as before.
    int GLSeams = 0;
    // OpenGL measurement probe, renders wrong on purpose: bounds what a decoded texture cache could save; 0 is off.
    int GLTexProbe = 0;
    // OpenGL: decode textures once into a heap texture that the render programs look up; a sum of bits, 0 is off.
    int GLTexCache = 449;
    // OpenGL and compute K2a: start the compositor's main draw without the output's old contents; 0 draws as before.
    int CompClear = 0;
    // OpenGL and compute K2c: draw a screen the scale adds nothing to at 1x and let the frontend upscale it.
    int Comp1x = 1;
    // Set by the frontend each frame: whether everything that shows the output can show a half drawn at 1x.
    bool Comp1xFrontend = false;
    // GLCompositor: skip compositing DS halves that no active display surface shows (CompShownHalves); 0 draws both.
    int CompSkipHidden = 1;
    // GLCompositor: DS halves the active display surfaces show (bit 0 top, bit 1 bottom), set by the frontend each frame; 3 when unknown.
    int CompShownHalves = 3;
    // GLCompositor: give a plain half that didn't change its last picture id (OutputLayout::PictureIds); 0 gives none.
    int SkipScreen = 1;
    // OpenGL and compute wide view: the field edge carry copies a side's last two columns into its wing, by PokeDaisy's rule.
    void SetWideFieldEdges(bool enable) noexcept { WideFieldEdges = enable; }
    bool WideFieldEdges = false;
    // Debug switch for the field edge carry: low 2 bits pick the mode (0 the frontend's choice), +4 logs wing mismatches.
    int WideField = 0;
    // Wide view weather in the wings: the compositor shows the weather layer's sprites there; the frontend sets it per frame.
    void SetWideWeather(bool enable) noexcept { WideWeatherOn = enable; }
    bool WideWeatherOn = false;
    // The frame's weather: WideWeatherOn with unit A on top, latched at StartFrame, cleared if unit A moves mid-frame.
    bool WideWeatherFrame = false;
    // Debug switch for the frontend's weather gate: -1 the gate, 0 off, 1 on without its check; the core ignores it.
    int WideWeather = -1;
    int OutputCap = 1;
    // Set by the frontend each frame: whether anything that shows the output debands it, so OutputCap may use non-whole ratios.
    bool OutputCapDeband = false;
    // With OutputCap 1: above 0 caps by this need instead of the frontend's, for A/Bs and the desktop build.
    int OutputCapNeed = 0;
    // How the capped draw turns the ratio x ratio 3D pixels under an output pixel into one: 0 exact, 1 and 2 cheaper, 3 gather-checked.
    int OutputCap3D = 3;
    // debug only: the OpenGL renderer logs the masks and shadows of this many frames (that have any)
    int ShadowLogFrames = 0;
    // Compute: size the SortWork and Rasterise dispatches on the CPU, as Adreno's driver waits on indirect arguments.
    bool ComputeDirectDispatch = true;
    // Compute: start the tile and span buffers small and grow them before a frame that needs more.
    bool ComputeGrow = true;
    // Compute: start the work buffers at the room the game grew to last time, so the grow happens at the first frame.
    bool ComputeRooms = true;
    // Compute: write every byte of the work buffers once on the GPU, so the driver commits memory before the first heavy render.
    bool ComputeWarm = true;
    // Compute: load programs from cached binaries (needs OpenGL::SetShaderCachePath) instead of compiling at each change.
    bool ShaderCache = true;
    // Debug only, compute: logs COMPTIME once a second with each pass's GPU time from GL timer queries.
    bool ComputeTimers = false;
    // Debug only, compute: logs COMPPEAK with the most work buffer a frame used; it waits for the GPU, so not for speed tests.
    bool ComputePeaks = false;
    // Debug only, compute: logs COMPSYNC with each pass timed between glFinish calls; very slow, turns the other timers off.
    bool ComputeSync = false;
    // Debug only, OpenGL and compute: logs CAPREAD once a second with the time of each part of the capture readback.
    bool CaptureReadTiming = false;
    // Compute: stop the emulator thread queueing renders faster than the GPU finishes (0 off, 1 wait, 2 skip when safe).
    int ComputePace = 2;
    bool ComputePaceLog = false;
    // OpenGL: the same pacing, by a fence after each Blit's compositor draws (0 off, 1 wait); no skipping.
    int GLPace = 1;
    bool GLPaceLog = false;
    // Debug only, Vulkan: a new renderer asks for a queue the GPU prefers over other programs' work, the screens' included.
    bool VKPriority = false;
    // OpenGL, Vulkan and compute: the adaptive 3D scene divisor, 1 to 3; the frontend sets it between frames.
    int Adaptive3D = 1;
    // What adaptive 3D did at line 215, read and zeroed by the frontend; mutable as the OpenGL Blit gets a const GPU.
    mutable Adaptive3DStats Adaptive3DCount;
    // Debug only, compute: 8, 16 or 32 forces that tile size where it can work; 0 is the scale's pick.
    int ComputeTileSize = 0;
    // Compute: shader changes that cut GPU work without changing a pixel, a bit each; 0 is the old shaders.
    int ComputeOpt = 0xDF;
    // Debug only, compute: logs COMPWHY with frames drawn, frames left out as identical, and what kept drawn ones from it.
    bool ComputeWhy = false;
    // Mali diagnostics for the compute renderer, all off by default; ComputeCheck N logs COMPCHECK on inconsistent buffers.
    int ComputeCheck = 0;
    int ComputeBin = 0;
    bool ComputeSSBO = false;
    int ComputeCalc = 0;
    int ComputeFlat = 1;
    // SporkGL: 0 Compute's passes, 1 SporkGL, 2 check both, 3 alternate with Compute, 4 fail on purpose.
    int SporkGL = 0;
    // computefuse, compute: 0 Compute's passes, 1 fused per-tile pass, 2 check against Compute, +4 a chunk every 128 polygons, -1 by GPU.
    int ComputeFuse = -1;
    // SporkGL: 1 draws a run of polygons of one program kind in one draw, 0 one variant per run, -1 picks by GPU.
    int SporkBatchDraws = -1;
    // SporkGL: 1 writes each X span row's bin-passing x range in a pass that the fragment shader reads; -1 is 1 everywhere.
    int SporkRowBin = -1;
    // Debug only: 1 logs GLTIME with each pass's GPU time from timer queries, 2 times them on the CPU between glFinish calls.
    int GLTimers = 0;
    // 1 logs SCENESTATS once a second from the CPU's polygon data; 2 also counts fragments in the OpenGL renderer (slower).
    int SceneStats = 0;
    // compute renderer: logs a COMPDEPTH line once a second on what DepthBlend does per pixel
    bool ComputeDepthStats = false;
    bool WidePolys = true;
    // Precise depth (off by default): full-precision Z-buffered vertex depth, not the DS's 0x200 steps; latched at a polygon RAM swap.
    bool PreciseDepth = false;
    // Compute and Vulkan above internal resolution 1x: draw 3D textures at 4 times their size; 0 off, 1 xBRZ, 2 xBRZ with the original cut-out edges.
    int TexUpscale = 0;
    // WideMelon camera stage 2: false treats the renderers' vertical margin as 0, for A/Bs.
    bool WideY = true;
    // Logs a HASH3D line per frame with a checksum of the 3D image at native resolution.
    bool Hash3DLogging = false;
    // Logs HASH3DF, the same for the compute renderer's full resolution 3D image.
    bool Hash3DFullLogging = false;
    // The frame HASH2D numbers: the one running now, from its line 0 to the end of line 262.
    [[nodiscard]] u32 GetHashFrame() const noexcept { return Hash2DFrame; }
    // Compute: in frames that hold capture lines, flush right after the line 192 Blit so the GPU runs the compositor while idle.
    bool BlitFlushCapture = true;
    // Threaded 2D with accelerated 3D: move the frame-end barrier and Blit to just before the line 215 render.
    bool LateBlit = true;
    // In capture-line frames the Blit waits until right after the line 215 render, which draws into the other 3D buffer.
    bool BlitAfterReadback = true;
    // Compute: µs to poll a fence before mapping the capture readback; -1 picks by GPU, 0 skips the poll, only a debug switch changes it.
    int CaptureSpinUs = -1;
    // OpenGL and compute: capture readbacks go through 0 the driver's buffers, 1 Android hardware buffers, -1 the faster ones here.
    int CaptureBuffer = -1;

    // Hi-res display capture: the GL compositor keeps an upscaled shadow copy of banks A-D; native capture is unchanged.
    bool HiresCapture = false;
    // Debug only: 1 logs HIRESCAP once a second, 2 also compares the copy with native capture every 30 passes.
    int HiresCaptureDebug = 0;
    // Filtered 2D at 3D scale 2 and up: the compositor smooths 2D edges with MMPX; 0 off, 1 on, debug adds 2 and 3.
    int Filter2D = 0;
    // debug only: logs a FILTER2D line once a second
    bool Filter2DLogging = false;
    // Filtered 2D: redraw only the map rows changed lines can reach; 0 redraws all, 2 checks the partial redraw.
    int Filter2DRows = 1;
    // Banks A-D written since the last Blit, and those written while capture was armed; cleared at each Blit.
    u8 HiresCapWrites = 0;
    u8 HiresCapWritesInCapture = 0;
    // Banks native capture wrote that no capture pass has redone; only clearing them consumes a record.
    u8 NativeCapturedSincePass = 0;
    // this frame's capture lines, made the first time one is recorded (~680 KB)
    std::unique_ptr<HiresCaptureRecord> HiresCapRecord;
    // with GLWorker: the last Blit job's record, and the ticket that frees it
    std::unique_ptr<HiresCaptureRecord> HiresCapRecordQueued;
    u64 HiresCapQueuedTicket = 0;
    // POWCNT1 bit 15 (screen swap), latched each frame; not savestated, as the compositor starts over after a load.
    bool ScreenSwap = false;

    // Debug only: counts reads of what display capture wrote (GPU_CaptureReads.h); null when off, emulator thread only.
    std::unique_ptr<CaptureReadCounter> CapReads;
    void SetCaptureReadLogging(bool enable) noexcept;
    void NoteCaptureRead(u32 bank, u32 addr) noexcept;
    void NoteCaptureWrite(u32 bank, u32 addr) noexcept;
    void NoteCaptureBarrier() noexcept;
    void NoteCaptureDMA(u32 channel, bool ndma, u32 mode, u32 src, u32 dst, u32 words, u32 wordSize, bool repeat) noexcept;
    void NoteCaptureDMARun(u32 channel, bool ndma, u32 mode, u32 src, u32 dst, u32 words, u32 wordSize, bool repeat) noexcept;
    void NoteCaptureFlatWrite(u32 tracker, u32 offset, u32 size, bool changed) noexcept;

    // Debug only: counts what a GPU 2D renderer would face (GPU_2DStats.h); null when off, emulator thread only.
    std::unique_ptr<GPU2DStats> Stats2D;
    void Set2DStatsLogging(bool enable) noexcept;

    // The GPU 2D shadow renderer (GPU_Shadow2D.h); mode 1 is the app's Sharper rotated 2D setting; null when off.
    std::unique_ptr<Shadow2DRecorder> Shadow2D;
    void SetShadow2D(int mode, bool log, bool check, int wide) noexcept;
    // Unit A's per-layer wide modes and how far each BG may draw past the edges; the frontend sets them between frames.
    void SetShadow2DWide(u32 modes, u32 left, u32 right) noexcept;
    // The same for a unit (0 A, 1 B) whose wide lines draw only their wings, with map entries for the columns past the screen
    // (Shadow2DRecorder::WideMap); after SetShadow2DWide.
    void SetShadow2DWideMap(u32 unit, u32 modes, u32 left, u32 right, u32 mapStart, const std::vector<u16>& map, const std::vector<bool>& mapSet) noexcept;

    void SetHiresCapture(bool enable) noexcept;

    // For a Blit on a GLThread: the 2D jobs queued so far, and the wait until the 2D thread has drawn them.
    [[nodiscard]] u32 GetLast2DJob() const noexcept { return Jobs2DEnd; }
    void WaitDrawn2DJobs(u32 count, u32 spinUs) const noexcept;

    // The thread GLRenderer queues its GL work on, null for direct calls; set between frames with no job queued.
    GLThread* GLWorker = nullptr;
    void SetGLThread(GLThread* thread) noexcept;
    // DoCapture, on every capture line it draws with HiresCapture on: the line's record entry
    HiresCaptureRecord& RecordHiresCaptureLine(u32 line, u32 captureCnt) noexcept;

    void NoteHiresCaptureWrite(u32 bank) noexcept
    {
        HiresCapWrites |= 1 << bank;
        if (GPU2D_A.CaptureLatch)
            HiresCapWritesInCapture |= 1 << bank;
    }

    GPU2D::Unit GPU2D_A;
    GPU2D::Unit GPU2D_B;
    melonDS::GPU3D GPU3D;

    NonStupidBitField<128*1024/VRAMDirtyGranularity> VRAMDirty[9] {};
    VRAMTrackingSet<512*1024, 16*1024> VRAMDirty_ABG {};
    VRAMTrackingSet<256*1024, 16*1024> VRAMDirty_AOBJ {};
    VRAMTrackingSet<128*1024, 16*1024> VRAMDirty_BBG {};
    VRAMTrackingSet<128*1024, 16*1024> VRAMDirty_BOBJ {};

    VRAMTrackingSet<32*1024, 8*1024> VRAMDirty_ABGExtPal {};
    VRAMTrackingSet<32*1024, 8*1024> VRAMDirty_BBGExtPal {};
    VRAMTrackingSet<8*1024, 8*1024> VRAMDirty_AOBJExtPal {};
    VRAMTrackingSet<8*1024, 8*1024> VRAMDirty_BOBJExtPal {};

    VRAMTrackingSet<512*1024, 128*1024> VRAMDirty_Texture {};
    VRAMTrackingSet<128*1024, 16*1024> VRAMDirty_TexPal {};

    u8 VRAMFlat_ABG[512*1024] {};
    u8 VRAMFlat_BBG[128*1024] {};
    u8 VRAMFlat_AOBJ[256*1024] {};
    u8 VRAMFlat_BOBJ[128*1024] {};

    alignas(u16) u8 VRAMFlat_ABGExtPal[32*1024] {};
    alignas(u16) u8 VRAMFlat_BBGExtPal[32*1024] {};

    alignas(u16) u8 VRAMFlat_AOBJExtPal[8*1024] {};
    alignas(u16) u8 VRAMFlat_BOBJExtPal[8*1024] {};

    alignas(u64) u8 VRAMFlat_Texture[512*1024] {};
    alignas(u64) u8 VRAMFlat_TexPal[128*1024] {};
private:
    void ResetVRAMCache() noexcept;
    void ResetHiresCapture() noexcept;
    void HiresCaptureBlitDone() noexcept;
    void RunLateBlit() noexcept;
    void AssignFramebuffers() noexcept;
    void InitFramebuffers() noexcept;
    void LogHash2D() noexcept;

    // building the 2D renderer's line jobs (see GPU2D::LineJob), on the emulator thread
    void Start2DJob(GPU2D::LineJob& job) noexcept;
    void Snapshot2DScanline(GPU2D::LineJob& job, u32 line) noexcept;
    void Snapshot2DSprites(GPU2D::LineJob& job, u32 line) noexcept;
    void MakeVRAMFlat_2DBGCoherent(u32 line) noexcept;
    void MakeVRAMFlat_2DOBJCoherent(u32 line) noexcept;

    // A job is queued for the 2D thread, held for display capture (Deferred2DJobs) or drawn right away (Job2D).
    GPU2D::LineJob& Begin2DJob() noexcept;
    void End2DJob(GPU2D::LineJob& job) noexcept;
    bool Is2DJobQueued(const GPU2D::LineJob& job) const noexcept { return &job != &Job2D; }
    // only true for the job being built, between Begin2DJob and End2DJob
    bool Is2DJobDeferred(const GPU2D::LineJob& job) const noexcept
    {
        const GPU2D::LineJob* deferred = Deferred2DJobs.get();
        return deferred && &job == deferred + Deferred2DEnd;
    }
    GPU2D::LineJob* BeginDeferred2DJob() noexcept;
    void Flush2DDeferred(u8 flushCause = CapFlush_Other) noexcept;
    // HeldTo2DThread: bit 1 is on, so the ring can hold held lines' engine B parts while they're held
    bool HeldEngineBQueued() const noexcept { return (HeldTo2DThread & 1) && EngineBNoHold && Threaded2D; }
    bool Queue2DDeferred() noexcept;
    u32 Cur2DPalOAM() noexcept;
    void Held2DDone(bool planned = false) noexcept;
    bool CanQueueHeldBlit() const noexcept;
    void ResetHeldBackoff() noexcept;
    void KeepHiresCaptureDst() noexcept;
    // the compositor's Blit and what follows it; with GLWorker the Blit is queued
    void BlitFrame() noexcept;
    // waits for every job of GLWorker, before anything the jobs read changes outside a frame
    void SyncGL() noexcept;
    // GLWorker's tickets, emulator thread only: the last job that reads the 3D scene
    u64 GLSceneTicket = 0;
    // the Blit that reads this frame's 2D buffers, 0 before it's queued
    u64 GLBlitTicket = 0;
    // the last job of the frame before this one
    u64 GLLastFrameTicket = 0;
    void Queue2DJob(const GPU2D::LineJob& job, u32 engines, bool publish = true) noexcept;
    void Publish2DJobs() noexcept;
    void NoteCaptureFlush(u8 flushCause) noexcept;
    void NoteCaptureMap(bool end) noexcept;
    void NoteCaptureFlatCheck(const CaptureFlatDirty* dirty, u32 count) noexcept;

    // true while some line isn't drawn yet: queued for the 2D thread or held for display capture
    bool Is2DThreadBusy() const noexcept
    {
        return Deferred2DPending || Is2DRingBusy();
    }
    // threaded 2D, see SetThreaded2D in GPU_Threaded2D.cpp
    bool Is2DRingBusy() const noexcept
    {
        return Jobs2DEnd != Jobs2DDone.load(std::memory_order_acquire);
    }
    void Wait2DJobs(u32 count) noexcept;
    void Start2DThread() noexcept;
    void Stop2DThread() noexcept;
    void Run2DThread() noexcept;
    bool Wait2DWork(u32 done, u32 spinUs, bool spinLess) noexcept;

    template<typename T>
    T ReadVRAM_ABGExtPal(u32 addr) const noexcept
    {
        u32 mask = VRAMMap_ABGExtPal[(addr >> 13) & 0x3];

        T ret = 0;
        if (mask & (1<<4)) ret |= *(T*)&VRAM_E[addr & 0x7FFF];
        if (mask & (1<<5)) ret |= *(T*)&VRAM_F[addr & 0x3FFF];
        if (mask & (1<<6)) ret |= *(T*)&VRAM_G[addr & 0x3FFF];

        return ret;
    }

    template<typename T>
    T ReadVRAM_BBGExtPal(u32 addr) const noexcept
    {
        u32 mask = VRAMMap_BBGExtPal[(addr >> 13) & 0x3];

        T ret = 0;
        if (mask & (1<<7)) ret |= *(T*)&VRAM_H[addr & 0x7FFF];

        return ret;
    }

    template<typename T>
    T ReadVRAM_AOBJExtPal(u32 addr) const noexcept
    {
        u32 mask = VRAMMap_AOBJExtPal;

        T ret = 0;
        if (mask & (1<<4)) ret |= *(T*)&VRAM_F[addr & 0x1FFF];
        if (mask & (1<<5)) ret |= *(T*)&VRAM_G[addr & 0x1FFF];

        return ret;
    }

    template<typename T>
    T ReadVRAM_BOBJExtPal(u32 addr) const noexcept
    {
        u32 mask = VRAMMap_BOBJExtPal;

        T ret = 0;
        if (mask & (1<<8)) ret |= *(T*)&VRAM_I[addr & 0x1FFF];

        return ret;
    }

    template <u32 MappingGranularity, u32 Size>
    constexpr bool CopyLinearVRAM(u8* flat, const u32* mappings, NonStupidBitField<Size>& dirty, u64 (GPU::* const slowAccess)(u32) const noexcept) noexcept
    {
        const u32 VRAMBitsPerMapping = MappingGranularity / VRAMDirtyGranularity;

        bool change = false;

        typename NonStupidBitField<Size>::Iterator it = dirty.Begin();
        while (it != dirty.End())
        {
            u32 offset = *it * VRAMDirtyGranularity;
            u8* dst = flat + offset;
            u8* fastAccess = GetUniqueBankPtr(mappings[*it / VRAMBitsPerMapping], offset);
            if (fastAccess)
            {
                memcpy(dst, fastAccess, VRAMDirtyGranularity);
            }
            else
            {
                for (u32 i = 0; i < VRAMDirtyGranularity; i += 8)
                    *(u64*)&dst[i] = (this->*slowAccess)(offset + i);
            }
            change = true;
            it++;
        }
        return change;
    }

    u32 NextVCount = 0;

    bool RunFIFO = false;

    // POWCNT1 bit 0 (LCD enable), latched each frame; not savestated, as a wrong frame after a load is fine.
    bool ScreensEnabled = true;
    bool LCDPowerLogged = false;

    u16 VMatch[2] {};

    // only lives for one HBlank, so it isn't savestated
    GPU2D::LineJob Job2D {};

    // Emulator thread only: set when a queued job uses VRAM display or a job is held; cleared by Sync2DForLCDC.
    bool Queued2DReadsLCDC = false;

    // Capture lines held until line 192, emulator thread only; jobs [Deferred2DEnd - Deferred2DPending, Deferred2DEnd) wait to draw.
    std::unique_ptr<GPU2D::LineJob[]> Deferred2DJobs;
    u32 Deferred2DEnd = 0;
    u32 Deferred2DPending = 0;
    // Emulator thread only: jobs put in the ring, ahead of Jobs2DQueued by those not shown to the 2D thread yet.
    u32 Jobs2DEnd = 0;
    // Set when this frame holds a line that reads 3D (Snapshot2DScanline); cleared at line 215.
    bool CaptureHeldThisFrame = false;
    // HeldTo2DThread bit 2: line 192 queued the held lines and Held2DDone hasn't waited for them yet.
    bool Held2DQueued = false;
    // The queued Blit waits for those lines itself, and Held2DDone gives it the capture record they still write.
    bool HeldBlitQueued = false;
    // the banks the held lines' display capture writes (in LCDC mode, the only VRAM a 2D line writes)
    u8 Held2DWrites = 0;
    // HeldTo2DThread bit 32: the last 8 queuing frames (a bit per early wait) and frames left drawing at line 192.
    u8 HeldEarlyHistory = 0;
    u32 HeldBackoff = 0;
    u32 HeldQueuedFrames = 0;
    u32 HeldBackedOff = 0;
    // The Blit left for line 215 (see LateBlit); Sync2D runs it first, before anything reads or changes the 2D output.
    bool BlitPending = false;
    // The Blit left for right after the line 215 render (BlitAfterReadback); never set with BlitPending.
    bool BlitAfter3DPending = false;
    // HiresCapWrites and HiresCapWritesInCapture as of line 192, for the late Blit (see RunLateBlit)
    u8 LateBlitCapWrites = 0;
    u8 LateBlitCapWritesInCapture = 0;
    // palette or OAM written since queued jobs last got a copy of them (see Start2DJob)
    bool PalOAMWritten = true;

    u32 OAMDirty = 0;
    u32 PaletteDirty = 0;

    u32 Hash2DFrame = 0;

    // Threaded 2D job counts (wrapping); equal means idle; each has its own cache line; never reset or savestated.
    alignas(64) std::atomic<u32> Jobs2DQueued {0};
    alignas(64) std::atomic<u32> Jobs2DDone {0};
    // Read by both threads and only written while the thread is idle, so they share a line away from the counters.
    struct Threaded2DState;
    alignas(64) std::unique_ptr<Threaded2DState> Threaded2D;
    std::unique_ptr<GPU2D::Renderer2D> GPU2D_Renderer = nullptr;
};
}

#endif
