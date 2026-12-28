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

#ifndef GPU_SHADOW2D_H
#define GPU_SHADOW2D_H

#include <vector>

#include "types.h"
#include "GPU2D.h"

namespace melonDS
{
class GPU;

namespace Shadow2D
{
// the words of a line's state block
enum : u32
{
    W_Flags = 0,    // F_* below
    W_Frame,        // Shadow2DRecorder::Frame when the line was noted
    W_DispCnt,
    W_BGCnt01,      // BGCnt[0] | BGCnt[1] << 16
    W_BGCnt23,
    W_BGPos0,       // BGXPos[n] | BGYPos[n] << 16
    W_BGPos1,
    W_BGPos2,
    W_BGPos3,
    W_RefX2,        // BGXRefInternal[0] (BG2)
    W_RefY2,
    W_RefX3,
    W_RefY3,
    W_RotAB2,       // BGRotA[0] | BGRotB[0] << 16
    W_RotCD2,
    W_RotAB3,
    W_RotCD3,
    W_Win0,         // Win0Coords[0-3], a byte each
    W_Win1,
    W_WinCnt,       // WinCnt[0-3]
    W_WinActive,    // Win0Active | Win1Active << 16
    W_Mosaic,       // BGMosaicSize[0-1], OBJMosaicSize[0-1]
    W_MosaicLines,  // BGMosaicLine | OBJMosaicY << 16
    W_Blend,        // BlendCnt | EVA << 16 | EVB << 24
    W_EVYBackdrop,  // EVY | the backdrop color as of the line (palette entry 0 of the unit) << 16
    W_Lines,        // VCount | Line << 16
    W_Wide,         // 2 bits per layer: BG0-3 in bits 0-7, OBJ in bits 8-9 (Wide_* below)
    W_WideLeft,     // per BG, a byte each: how many columns it may draw past the left edge
    W_WideRight,    // and the right one
    W_OBJDispCnt,   // the sprite pass's DispCnt
    W_OBJState,     // the sprite pass's Enabled, OBJEnable (bits 0-1), OBJMosaicSize (8-15, 16-23)
    W_Version,      // band and page log version indices, for increment 1b. 0 for now
    W_Count,
    // Only in the compositor's copy, over words the GL side doesn't read: the left and right wings' box carry (WorkOutCarry).
    W_CarryLeft = W_Frame,
    W_CarryRight = W_Version,
};
static_assert(W_Count == GPU2D::ShadowStateWords, "the state block's words");

enum : u32
{
    F_UnitB       = 1u << 0,
    F_Enabled     = 1u << 1,
    F_ForcedBlank = 1u << 2,
    F_LayerShift  = 3,          // LayerEnable (BG0-3, OBJ), 5 bits
    F_OBJEnable   = 1u << 8,    // the sprite pass's OBJEnable and Enabled
    F_VCountLine  = 1u << 9,    // VCount == Line
    F_PageLog     = 1u << 10,   // reads the page log (increment 1b). never set yet
    F_BG0Is3D     = 1u << 11,   // unit A shows the 3D layer on BG0 (enabled, DISPCNT bit 3)
    F_TextShift   = 12,         // the BGs drawn as text BGs on this line, 4 bits
    F_Wide        = 1u << 16,   // some layer is allowed past the edge (W_Wide)
    F_WinEdge     = 1u << 17,   // the window mask's edge columns take their neighbour's (WideView or
                                // WideCheck, see SoftRenderer::DrawScanline_BGOBJ)
    F_HiresShift  = 18,         // only in the compositor's copy: BG2 and BG3 (2 bits) sampled at the
                                // output's sub-pixels (HiresBGs)
    F_ReasonShift = 20,         // why the line isn't feature-eligible, 5 bits (R_*), 0 if it is
    F_AffineShift = 25,         // BG2 and BG3 (2 bits) drawn as affine BGs (DrawBG_Affine) on this line
    F_ExtShift    = 27,         // and as tiled extended BGs (DrawBG_Extended's 16-bit tilemap mode)
    F_WingsOnly   = 1u << 29,   // only in the compositor's copy: the shadow draws only this line's
                                // Only in the compositor's copy: draw only this line's wings.
    F_Eligible    = 1u << 30,
    F_Drawn       = 1u << 31,   // only in the compositor's copy: the shadow draws this line
};

enum : u32
{
    Wide_Off = 0,       // transparent past the edge, the default
    Wide_Draw = 1,      // drawn past the edge as the layer goes on (gpu2dwide 1)
    // A text BG only: where it shows a pixel at the edge column the wing repeats the last two columns; kept only over every Wide_Draw BG.
    Wide_Repeat = 2,
    // Sprites only: past the edge, just those behind the 3D layer (a Gen 4 battle's platforms and trainers, not its HP boxes).
    Wide_Behind3D = 3,
};

// Boxes at the screen's sides (a Gen 4 battle's HP boxes) carried a few pixels past it and closed there (WorkOutCarry).
constexpr u32 Wide_CarryBoxes = 1u << 10;

// With WideWings only: the screen's outer 8 columns are drawn like the wings, for a game that covers them with a black strip.
constexpr u32 Wide_TrimEdges = 1u << 11;
constexpr int TrimColumns = 8;

// A wing's carry word in the compositor's copy: columns 1..FillEnd show row Row's edge column, then to CapEnd row CapRow's.
enum : u32
{
    Carry_On = 1u << 31,
    Carry_RowShift = 0,         // 8 bits each
    Carry_CapRowShift = 8,
    Carry_FillEndShift = 16,    // 4 bits each
    Carry_CapEndShift = 20,
};

// the modes for unit A's BG0-3 and sprites as W_Wide packs them
constexpr u32 WideModes(u32 bg0, u32 bg1, u32 bg2, u32 bg3, u32 obj) noexcept
{
    return bg0 | (bg1 << 2) | (bg2 << 4) | (bg3 << 6) | (obj << 8);
}

// Why a line stays on the CPU: feature reasons from the recorder, the others from the frame or the compositor.
enum : u32
{
    R_None = 0,
    R_ScreensOff,   // POWCNT1 bit 0
    R_Disabled,     // the unit is off (POWCNT1)
    R_DispMode,     // display mode isn't 1
    R_ForcedBlank,
    R_VCount,       // a VCount write: the line isn't the line it's drawn as
    R_Capture,      // unit A, display capture armed
    R_BGType,       // an enabled BG that isn't a text, affine or tiled extended BG (bitmap, large)
    R_Window,       // windows on with window X/Y state the block's 16-bit fields don't hold (a savestate's)
    R_Blend,        // unit B, no EngineBNoHold: a backdrop alpha blend that would read engine A's leftover plane
    R_Mosaic,       // BG or sprite mosaic
    R_RotSprite,    // an affine sprite on the line, or an affine OBJ window sprite with the OBJ window on
    R_FeatureCount,
    R_MemChanged = R_FeatureCount, // before the frame's last real mid-frame change of its unit's memory
    R_Frame,        // not this frame's block, or the frame's lines were noted out of order
    R_InstanceCap,  // the frame ran out of sprite instances
    R_Hires,        // shows a hi-res capture image
    R_Held,         // a held WideMelon wing line
    R_Policy,       // mode 1: the line gains nothing at this scale and view
    R_Failed,       // the GL side couldn't be set up
    R_Count
};
const char* ReasonName(u32 reason) noexcept;

// Highest output scale at which rotated BGs are sampled at sub-pixels; above it they use native pixels (gpu2daffine -1 lifts it).
constexpr int MaxSharpAffineScale = 6;

// Which of BG2 and BG3 a line draws with a real rotation or scale (B or C nonzero, A or D not 256); 1:1 layers stay native.
inline u32 HiresBGs(const u32* block) noexcept
{
    u32 flags = block[W_Flags];
    u32 rot = ((flags >> F_AffineShift) | (flags >> F_ExtShift)) & 0x3;
    u32 hires = 0;
    for (u32 i = 0; i < 2; i++)
    {
        if (!(rot & (1u << i)))
            continue;
        u32 ab = block[W_RotAB2 + i * 2], cd = block[W_RotCD2 + i * 2];
        if ((ab & 0xFFFF) != 0x100 || (ab >> 16) != 0 || (cd & 0xFFFF) != 0 || (cd >> 16) != 0x100)
            hires |= 1u << i;
    }
    return hires;
}

// The affine composite's constants for a line: BG2 and BG3's reference points, A-B and C-D words, flags, DISPCNT bits, BGCNT, BLDCNT.
constexpr u32 AffineWords = 12;
inline void PackAffineLine(const u32* block, u32 flags, u32* out) noexcept
{
    out[0] = block[W_RefX2];
    out[1] = block[W_RefY2];
    out[2] = block[W_RefX3];
    out[3] = block[W_RefY3];
    out[4] = block[W_RotAB2];
    out[5] = block[W_RotCD2];
    out[6] = block[W_RotAB3];
    out[7] = block[W_RotCD3];
    out[8] = flags;
    out[9] = (block[W_DispCnt] & 0x7F000000) | (block[W_EVYBackdrop] & 0xFF);
    out[10] = block[W_BGCnt23];
    out[11] = block[W_Blend];
}

// A run of lines shares its first line's constants when all else matches and the reference points moved by exactly one line's B and D.
inline bool AffineRunContinues(const u32* prev, const u32* next) noexcept
{
    // the flags the composite reads: unit B, the affine BGs and the ones sampled at sub-pixels
    const u32 flagMask = F_UnitB | (0x3u << F_AffineShift) | (0x3u << F_HiresShift);
    for (u32 i = 4; i < AffineWords; i++)
    {
        u32 mask = i == 8 ? flagMask : ~0u;
        if ((prev[i] & mask) != (next[i] & mask))
            return false;
    }
    // only the BGs it samples: another rotation/scaling BG's points are in the stack already
    for (u32 i = 0; i < 2; i++)
    {
        if (!((prev[8] >> F_HiresShift) & (1u << i)))
            continue;
        u32 b = (u32)(s32)(s16)(prev[4 + i * 2] >> 16);
        u32 d = (u32)(s32)(s16)(prev[5 + i * 2] >> 16);
        if (next[i * 2] != prev[i * 2] + b || next[i * 2 + 1] != prev[i * 2 + 1] + d)
            return false;
    }
    return true;
}

// A sprite instance as the compositor uploads it: one sprite over one run of lines; Geom is signed (X, ObjTex row, width, lines).
struct Instance
{
    s32 X;
    u32 Row, Width, Lines;
    u32 FirstRow, Attr0, Attr1, Attr2;  // the sprite's row on the first line (before Y flip)
    u32 Index, DispCnt, Flags, Height;  // Flags: unit B (bit 0), OBJ window (bit 1)
};
static_assert(sizeof(Instance) == 48, "three uvec4");

// ObjTex's rows: the OBJ line pixels of both units' 192 lines, then their OBJ window
constexpr u32 ObjWindowRow = 384;
constexpr u32 ObjRows = 768;

// Where the flats, extended palettes and palette are in MemTex (R32UI, 256 texels a row), in pages.
enum : u32
{
    Page_ABG = 0,
    Page_BBG = Page_ABG + 1024,
    Page_AOBJ = Page_BBG + 256,
    Page_BOBJ = Page_AOBJ + 512,
    Page_ABGExtPal = Page_BOBJ + 256,
    Page_BBGExtPal = Page_ABGExtPal + 64,
    Page_AOBJExtPal = Page_BBGExtPal + 64,
    Page_BOBJExtPal = Page_AOBJExtPal + 16,
    Page_Palette = Page_BOBJExtPal + 16,
    Page_Count = Page_Palette + 4,
    MemRows = Page_Count / 2,
};
constexpr u32 MaxInstances = 2048;
}

struct Shadow2DRecorder
{
    // Set by GPU::SetShadow2D: 1 draws lines that gain something, 2 every eligible line, 3 only lines with a layer past the edge.
    int Mode = 1;
    bool Logging = false;       // the GPU2D log line (log, check)
    bool Check = false;         // the 1x readback every 30 frames (check)
    int Wide = 0;               // debug.melonade.gpu2dwide: 1 = every layer draws past the edge
    // WideUnit's wide modes and extents for the lines to come, set by the frontend between frames; gpu2dwide 1 wins over them.
    u32 WideModes = 0, WideLeft = 0, WideRight = 0;
    // The unit the wide modes are for: 0 A, 1 B.
    u32 WideUnit = 0;
    // Set by GPU::SetShadow2DWideMap: the unit's wide lines draw only their wings, so the middle is the CPU's (but Wide_TrimEdges).
    bool WideWings = false;
    // Map entries the shadow draws in place of the unit's BG VRAM from WideMapStart on (1 KB aligned), where WideMapSet is set.
    // They are for ring columns outside the screen, which the game only fills when it scrolls there. Set between frames.
    u32 WideMapStart = 0;
    std::vector<u16> WideMap;
    std::vector<bool> WideMapSet;
    // Whether the shadow can draw a line in the frames to come, for OutputNeed: not in mode 3 with no layer past the edge.
    bool MayDraw() const noexcept { return Mode != 3 || WideModes != 0 || Wide == 1; }
    // debug.melonade.gpu2daffine: 1 draws rotated BGs with the plain composite, 2 also drops StackTex, -1 lifts the scale cap.
    int AffineDebug = 0;
    bool SelfCheck = false;     // the swi-harness: decode every block written and compare it

    // The frame stamp: a new frame starts with the line 0 sprite snapshot, after the last frame's Blit; never 0.
    u32 Frame = 1;
    // Bumped when the flats or palette can't be trusted to match the compositor's upload; process-wide, so values never repeat.
    u32 Generation = 0;
    // This frame's lines weren't all noted once and in order (reset, load, VCount repeat): none is drawn.
    bool Broken = true;

    struct Engine
    {
        u64 BGNoted[3], SpriteNoted[3];     // the lines noted this frame, as BG and sprite lines
        u64 SpriteRot[3], SpriteMosaic[3];  // sprite lines with an affine or a mosaic sprite
        u64 SpriteWinRot[3];                // and with an affine OBJ window sprite
        u64 Overflow[3];                    // sprite lines whose instances didn't fit
        // The last line > 0 where the unit's memory really changed: BG VRAM, extended palettes, palette but the backdrop, or OBJ VRAM.
        u32 LastChangeBG, LastChangeOBJ;

        // the sprite run being built: lines [RunStart, the next change) with this OAM and RunKey
        int RunStart;
        u32 RunKey;                         // the OBJ state that matters, 0 while no sprite is drawn
        u32 RunDispCnt;
        u64 RunRot[3], RunMosaic[3];        // the lines the run's affine and mosaic sprites cover
        u64 RunWinRot[3];                   // and its affine OBJ window sprites
        alignas(u64) u8 OAM[0x400];

        // The last sprite snapshot, for the next BG line's block (sprite line L is snapshotted at the HBlank before BG line L).
        u32 PendingLine;
        u32 PendingOBJDispCnt, PendingOBJState;
    };
    Engine Engines[2] {};
    bool OAMSynced = false;
    alignas(u64) u8 Palette[0x800] {};      // as of the frame's last BG line
    bool PaletteSynced = false;

    // MemTex pages changed since the compositor's last upload, Shadow2D::Page_* order
    u64 Dirty[(Shadow2D::Page_Count + 63) / 64] {};

    // The frame's normal and OBJ window sprites (OBJ window ones go in ObjTex's lower rows); both count towards MaxInstances.
    std::vector<Shadow2D::Instance> Sprites;
    std::vector<Shadow2D::Instance> WindowSprites;

    // for the GPU2D log, emulator thread time in the hooks (only measured while Logging)
    s64 RecorderNs = 0;

    // the swi-harness's self-check: block fields that didn't decode back, and lines seen per reason
    u32 SelfCheckErrors = 0;
    u32 ReasonCounts[Shadow2D::R_Count] {};
    u64 CountedInstances = 0;
    // and its replay of the shaders, called from CountFrame
    void (*FrameHook)(const GPU& gpu, int backbuf, void* user) = nullptr;
    void* FrameHookUser = nullptr;

    Shadow2DRecorder() noexcept { Reset(); }

    // GPU::Reset, a savestate load and new framebuffers
    void Reset() noexcept;

    // GPU::MakeVRAMFlat_2DBGCoherent's dirty sets, noted before the flat copies and right after; line is the BG line.
    void NoteBGDirty(const GPU& gpu, u32 line, const u64* const* bits, const u32* words) noexcept;
    void NoteBGCopied(const GPU& gpu) noexcept;
    // GPU::MakeVRAMFlat_2DOBJCoherent, the same for the sprite line
    void NoteOBJDirty(const GPU& gpu, u32 line, const u64* const* bits, const u32* words) noexcept;
    void NoteOBJCopied(const GPU& gpu) noexcept;

    // GPU::Snapshot2DScanline: the palette, then each unit's block; winEdge gives the window mask's edge columns their neighbor's.
    void NoteLine(GPU2D::LineJob& job, u32& paletteDirty, bool winEdge) noexcept;
    // GPU::Snapshot2DSprites: OAM and the OBJ state, then the sprite runs. consumes OAMDirty
    void NoteSprites(const GPU2D::LineJob& job, u32& oamDirty) noexcept;
    // closes the frame's sprite runs (GPU::StartScanline at line 192 and the compositor, either first)
    void Finalize() noexcept;

    // Whether the line can be drawn as far as the recorder knows; pastMemChange and pastRotSprite skip those reasons.
    u32 LineReason(const u32* block, bool pastMemChange = false, bool pastRotSprite = false) const noexcept;

    // the source of a MemTex page (the flats, or the palette copy)
    const u8* PageSource(const GPU& gpu, u32 page) const noexcept;

    // The MemTex uploads that bring a copy up to date, in whole rows or half rows, shared by the compositor and swi-harness replay.
    template <typename F>
    void ForEachUpload(const GPU& gpu, bool full, F upload) const noexcept
    {
        using namespace Shadow2D;
        static constexpr u32 regionStarts[] = {Page_ABG, Page_BBG, Page_AOBJ, Page_BOBJ, Page_ABGExtPal, Page_BBGExtPal,
                                               Page_AOBJExtPal, Page_BOBJExtPal, Page_Palette, Page_Count};
        if (full)
        {
            // each region is one array, so one upload each
            for (u32 r = 0; r + 1 < sizeof(regionStarts) / sizeof(regionStarts[0]); r++)
                upload(0u, regionStarts[r] / 2, 256u, (regionStarts[r + 1] - regionStarts[r]) / 2, PageSource(gpu, regionStarts[r]));
            return;
        }

        auto dirty = [&](u32 page) { return (Dirty[page >> 6] >> (page & 63)) & 1; };
        u32 region = 0;
        for (u32 row = 0; row < MemRows; )
        {
            while (regionStarts[region + 1] <= row * 2)
                region++;
            bool lo = dirty(row * 2), hi = dirty(row * 2 + 1);
            if (lo && hi)
            {
                u32 end = row + 1;
                while (end * 2 < regionStarts[region + 1] && dirty(end * 2) && dirty(end * 2 + 1))
                    end++;
                upload(0u, row, 256u, end - row, PageSource(gpu, row * 2));
                row = end;
                continue;
            }
            if (lo || hi)
                upload(lo ? 0u : 128u, row, 128u, 1u, PageSource(gpu, row * 2 + (lo ? 0 : 1)));
            row++;
        }
    }

    // swi-harness: counts every line of the finished frame by LineReason (call at line 192, before the Blit).
    void CountFrame(const GPU& gpu, int backbuf) noexcept;

    // The compositor, once its copy has F_Drawn: works out which rows' boxes go on past the edge, writing W_CarryLeft and W_CarryRight.
    void WorkOutCarry(const u32* fb, u32* copy) noexcept;

private:
    // WorkOutCarry's memory of the last frames: the frame it last ran, each row's edge pixel and frames held, and held sprites.
    u32 CarryFrame = 0;
    u32 EdgeSeen[2][192] {};
    u8 EdgeHeld[2][192] {};
    std::vector<std::pair<u64, u8>> ObjHeld, ObjHeldNext;

    struct OldPage
    {
        u32 Page;
        u32 Unit;
        alignas(u64) u8 Bytes[512];
    };
    std::vector<OldPage> OldPages;
    u32 OldLine = 0;
    bool OldOBJ = false;

    void NoteDirty(const GPU& gpu, u32 line, bool obj, const u64* const* bits, const u32* words) noexcept;
    void NoteCopied(const GPU& gpu) noexcept;
    void WriteBlock(const GPU2D::LineJob& job, u32 num, bool winEdge) noexcept;
    void ScanRun(Engine& e) noexcept;
    void FlushRun(u32 num, u32 end) noexcept;
    // the sprites' wide mode for a unit's lines (Wide_*)
    u32 ObjWideMode(u32 num) const noexcept;
    // one instance per stretch of [start, end) the sprite covers; false when MaxInstances ran out
    bool AddInstances(u32 num, u32 start, u32 end, u32 index, u16 attr0, u16 attr1, u16 attr2, s32 xpos, bool window) noexcept;
    // with unit A's sprites wide: the pieces wholly off the screen that go on flush from a drawn one
    void AddOffscreenNeighbors(u32 start, u32 end) noexcept;
    void CheckBlock(const u32* block, const GPU2D::UnitState& u, const GPU2D::LineJob& job) noexcept;
};

}

#endif
