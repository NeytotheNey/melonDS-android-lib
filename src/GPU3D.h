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

#ifndef GPU3D_H
#define GPU3D_H

#include <array>
#include <chrono>
#include <memory>
#include <vector>

#include "Savestate.h"
#include "WideMelon.h"
#include "FIFO.h"
#include "GPU3D_DepthRows.h"
#include "GPU3D_VertexId.h"
#include "GPU3D_HalfCamera.h"
#include "GPU3D_SceneStats.h"

namespace melonDS
{
class GPU;
class GLThread;

struct Vertex
{
    s32 Position[4];
    s32 Color[3];
    s16 TexCoords[2];

    bool Clipped;

    // final vertex attributes.
    // allows them to be reused in polygon strips.

    s32 FinalPosition[2];
    s32 FinalColor[3];

    // hi-res position (4-bit fractional part)
    // TODO maybe: hi-res color? (that survives clipping)
    s32 HiresPosition[2];

    void DoSavestate(Savestate* file) noexcept;
};

// a vertex with only what clipping looks at, for WideMelon's native view (see GPU3D::NativeClipVertices)
struct ClipPosition
{
    s32 Position[4];
    bool Clipped;
};

struct Polygon
{
    Vertex* Vertices[10];
    u32 NumVertices;

    s32 FinalZ[10];
    s32 FinalW[10];
    bool WBuffer;
    // FinalZ is GPU::PreciseDepth's (Z-buffer only), for the OpenGL vertex packing; not in savestates.
    bool PreciseDepth;

    u32 Attr;
    u32 TexParam;
    u32 TexPalette;

    bool Degenerate;

    bool FacingView;
    bool Translucent;

    bool IsShadowMask;
    bool IsShadow;

    int Type; // 0=regular 1=line

    u32 VTop, VBottom; // vertex indices
    s32 YTop, YBottom; // Y coords
    s32 XTop, XBottom; // associated X coords

    u32 SortKey;

    // The scene camera this polygon was built under, NoSceneCamera if the table was full or it came from a savestate.
    u8 Camera;

    void DoSavestate(Savestate* file) noexcept;
};

// A polygon's TexParam fields: the texture's VRAM address in bytes, its size in texels and its format (0 for none).
inline u32 TextureAddr(u32 texparam)
{
    return (texparam & 0xFFFF) << 3;
}

inline u32 TextureWidth(u32 texparam)
{
    return 8 << ((texparam >> 20) & 0x7);
}

inline u32 TextureHeight(u32 texparam)
{
    return 8 << ((texparam >> 23) & 0x7);
}

inline u32 TextureFormat(u32 texparam)
{
    return (texparam >> 26) & 0x7;
}

class Renderer3D;
class NDS;

class GPU3D
{
public:
    GPU3D(melonDS::NDS& nds, std::unique_ptr<Renderer3D>&& renderer = nullptr) noexcept;
    // a GPU3D that only runs replayed commands for HalfCamera: no renderer, and nothing reaches the NDS
    struct ShadowTag {};
    GPU3D(melonDS::NDS& nds, ShadowTag) noexcept;
    ~GPU3D() noexcept = default;
    void Reset() noexcept;

    void DoSavestate(Savestate* file) noexcept;

    void SetEnabled(bool geometry, bool rendering) noexcept;
    [[nodiscard]] bool IsGeometryEnabled() const noexcept { return GeometryEnabled; }

    s32 CyclesToRunFor() const noexcept;
    void Run() noexcept;
    // Whether Run has nothing to do but set the timestamp; RunBusy is the rest of it.
    [[nodiscard]] bool IsIdle() const noexcept
    {
        return !GeometryEnabled || FlushRequest || (CmdPIPE.IsEmpty() && !(GXStat & (1<<27)));
    }
    void RunBusy() noexcept;
    void CheckFIFOIRQ() noexcept;
    void CheckFIFODMA() noexcept;

    void VCount144(GPU& gpu) noexcept;
    void VBlank() noexcept;
    void VCount215(GPU& gpu) noexcept;

    void RestartFrame(GPU& gpu) noexcept;
    void Stop(const GPU& gpu) noexcept;

    void SetRenderXPos(u16 xpos) noexcept;
    [[nodiscard]] u16 GetRenderXPos() const noexcept { return RenderXPos; }

    // Width of the 3D view in native pixels (256 = stock DS), latched at the polygon RAM swap.
    [[nodiscard]] int GetViewWidth() const noexcept { return ViewWidth; }
    // The vertical margin, 3D rows above and below the 192, latched with the width.
    [[nodiscard]] int GetViewMargin() const noexcept { return ViewMargin; }
    // and the view shift, latched with them (see ViewShiftX)
    [[nodiscard]] int GetViewShiftX() const noexcept { return ViewShiftX; }
    [[nodiscard]] int GetViewShiftY() const noexcept { return ViewShiftY; }
    u32* GetLine(int line) noexcept { return GetLine(line, RenderXPos, AbortFrame); }
    // The X scroll and abort state a line had when built, for a display capture line drawn later.
    u32* GetLine(int line, u16 xpos, bool abort) noexcept;

    void WriteToGXFIFO(u32 val) noexcept;
    u32 WriteToGXFIFOBurst(const u8* mainRAM, u32 mainRAMMask, u32 curSrc, u32 maxWords, bool& stalled) noexcept;

    [[nodiscard]] bool IsRendererAccelerated() const noexcept;
    // the accelerated 2D line format (planes + control word): the GL renderers, or the wide check
    [[nodiscard]] bool UsesAccelLines() const noexcept { return IsRendererAccelerated() || WideCheck; }

    // The PC wide check (tools/swi-harness --wide-check): 0 is off; set it before SetRenderer3D.
    int WideCheck = 0;
    bool WideCheckSqueezeBoxTest = false;
    // false: polygons timed as WideMelon times them (by the native view), not alike in both runs
    bool WideCheckEqualTiming = true;
    u32 WideCheckBoxTests = 0, WideCheckBoxHits = 0, WideCheckCountReads = 0;
    u32 WideCheckBoxRetryHits = 0; // box tests that missed natively and hit on the wide retry
    u32 WideCheckCountHash = 0; // of the values the polygon RAM count reads returned, in order
    void NoteWideCheckCount(u32 addr, u32 value) noexcept
    {
        WideCheckCountReads++;
        WideCheckCountHash = (WideCheckCountHash ^ value ^ (addr << 24)) * 16777619u;
    }

    [[nodiscard]] Renderer3D& GetCurrentRenderer() noexcept { return *CurrentRenderer; }
    [[nodiscard]] const Renderer3D& GetCurrentRenderer() const noexcept { return *CurrentRenderer; }
    void SetCurrentRenderer(std::unique_ptr<Renderer3D>&& renderer) noexcept;

    u8 Read8(u32 addr) noexcept;
    u16 Read16(u32 addr) noexcept;
    u32 Read32(u32 addr) noexcept;
    void Write8(u32 addr, u8 val) noexcept;
    void Write16(u32 addr, u16 val) noexcept;
    void Write32(u32 addr, u32 val) noexcept;
    void Blit(const GPU& gpu) noexcept;

    // Debug only: logs VERTEXID lines; 0 off, 1 a line per second, 2 per scene too; set before the game runs.
    void SetVertexIdLogging(int mode) noexcept;
    [[nodiscard]] int GetVertexIdLogging() const noexcept { return VertexIdLog ? VertexIdLog->GetMode() : 0; }

    // A scene's cameras: each projection and viewport its polygons were built under, with counts; a polygon's Camera indexes it.
    static constexpr u32 MaxSceneCameras = 16;
    static constexpr u8 NoSceneCamera = 0xFF;
    struct CameraCount
    {
        s32 Proj[16];
        u32 Viewport[6];
        u32 Polygons;
    };
    // the camera picked for a scene at the swap (PickSceneCamera): the one with the most polygons, raw as the DS has it
    struct SceneCamera
    {
        s32 Proj[16] {};
        u32 Viewport[6] {};
        // its index in the scene's cameras (Polygon::Camera), NoSceneCamera for a scene with none
        u8 Index = NoSceneCamera;
        // Whether positions can be rebuilt from the depth: Z-buffered, perspective, at least half the polygons, all counted.
        bool Valid = false;
    };
    // The render list's camera, picked at latch time, or HalfCamera's in-between scene's while shown.
    SceneCamera RenderCamera {};
    // A scene's counted cameras, so a renderer can look up a polygon's projection by its Camera.
    struct CameraTable
    {
        std::array<CameraCount, MaxSceneCameras> Cameras {};
        u32 Count = 0;
    };
    CameraTable RenderCameras {};

    // debug only: each scene's cameras as they were counted, for the desktop's --camera-dump. costs a null check per swap while off
    struct CameraLog
    {
        std::array<CameraCount, MaxSceneCameras> Cameras {};
        u32 NumCameras = 0;
        // polygons built while the table was full, and the scene's polygons
        u32 Other = 0, Polygons = 0;
        // what the swap picked from them (RenderCamera then)
        SceneCamera Pick {};
        // swaps latched since the logging went on, so a reader can tell a new scene
        u32 Swaps = 0;
    };
    // set before the game runs
    void SetCameraLogging(bool enable) noexcept { CameraLogData = enable ? std::make_unique<CameraLog>() : nullptr; }
    [[nodiscard]] const CameraLog* GetCameraLog() const noexcept { return CameraLogData.get(); }

    // Polygons dropped for full polygon or vertex RAM since reset, split into wide-view cost and wing; not serialized.
    u32 DroppedPolygons = 0, DroppedNativeFit = 0, DroppedWing = 0;
    // the polygon and vertex RAM counts the native view would have so far, with WideMelon on (for the wide check)
    [[nodiscard]] u32 GetNativeNumPolygons() const noexcept { return NativeNumPolygons; }
    [[nodiscard]] u32 GetNativeNumVertices() const noexcept { return NativeNumVertices; }
    // debug only: logs a WIDEDROPS line once a second on those. set before the game runs
    void SetWideDropLogging(bool enable) noexcept { WideDrops = {}; WideDrops.Enabled = enable; }
    [[nodiscard]] bool GetWideDropLogging() const noexcept { return WideDrops.Enabled; }

    // Debug switch for HalfCamera in-between scenes: 0 off, 1 camera, 2 characters, 3 logs, 4 billboards, 5 pairs.
    void SetHalfCamera(int mode) noexcept;
    // The setting: mode 4 without logging, changeable between frames; nothing is allocated until first on.
    void SetHalfCameraSmoothing(bool isEnabled) noexcept;
    [[nodiscard]] int GetHalfCamera() const noexcept { return HalfCam ? HalfCam->GetMode() : 0; }
    // from GPU::StartScanline
    void NoteDisplayCapture(u32 captureCnt) noexcept { if (HalfCam) HalfCam->NoteCapture(captureCnt); }
    [[nodiscard]] bool NeedsRealSceneRedraw() const noexcept { return HalfCam && HalfCam->NeedsRedraw(); }
    void RedrawRealScene(GPU& gpu) noexcept { HalfCam->Redraw(gpu); }
    // ComputePace 2: whether leaving this frame's render out cannot disturb HalfCamera; true without one.
    [[nodiscard]] bool CanHalfCameraSkipRender() const noexcept { return !HalfCam || HalfCam->CanSkipRender(); }
private:
    friend class HalfCamera;

    melonDS::NDS& NDS;
    typedef union
    {
        u64 _contents;
        struct
        {
            u32 Param;
            u8 Command;
        };

    } CmdFIFOEntry;

    void UpdateClipMatrix() noexcept;
    void ResetRenderingState() noexcept;
    // The latched state was replaced outside VBlank, so the frame is not identical until one VBlank has passed.
    void MarkRenderStateReplaced() noexcept;
    bool RenderStateReplaced = true;
    // Line 215 ran since the last VBlank; not serialized, a wrong value costs one render or match.
    bool RenderedSinceVBlank = false;
    // MatchRenderScene's copy of the last swap's scene; SceneCopy only grows, SceneCopyWords is what is used.
    std::vector<u32> SceneCopy;
    size_t SceneCopyWords = 0;
    bool SceneCopyValid = false;
    void AddCycles(s32 num) noexcept;
    void NextVertexSlot() noexcept;
    void StallPolygonPipeline(s32 delay, s32 nonstalldelay) noexcept;
    void SubmitPolygon(const u8* order) noexcept;
    void StretchHiresPosition(const s32* pos, u32 w, s32* hires) const noexcept;
    void SubmitVertex() noexcept;
    void SqueezeVertex(u32 index) noexcept;
    void CopyTempVertex(int to, int from) noexcept;
    void FillTempVertexNative() noexcept;
    void CalculateLighting() noexcept;
    void BoxTest(const u32* params) noexcept;
    void PosTest() noexcept;
    void VecTest(u32 param) noexcept;
    template<typename TFIFO, typename TPIPE>
    bool CmdFIFOWriteTo(TFIFO& fifo, TPIPE& pipe, u32& gxStat, u32& numPushPop, u32& numTest, const CmdFIFOEntry& entry) noexcept;
    bool CmdFIFOWriteInline(const CmdFIFOEntry& entry) noexcept;
    void CmdFIFOWrite(const CmdFIFOEntry& entry) noexcept;
    CmdFIFOEntry CmdFIFORead() noexcept;
    void RunCommand(CmdFIFOEntry entry) noexcept;
    void RunOtherCommand(u8 command, u32 param) noexcept;
    void RunLongCommand(u8 command) noexcept;
    // one FIFO word of a replayed scene. only for the shadow, it does what Run does without the FIFO
    void ReplayEntry(u8 command, u32 param) noexcept;
    [[nodiscard]] static u32 NumCommandParams(u8 command) noexcept;
    void FinishWork(s32 cycles) noexcept;
    void VertexPipelineSubmitCmd() noexcept
    {
        // vertex commands 0x24, 0x25, 0x26, 0x27, 0x28
        if (!(VertexSlotsFree & 0x1)) NextVertexSlot();
        else                          AddCycles(1);
        NormalPipeline = 0;
    }

    void VertexPipelineCmdDelayed6() noexcept
    {
        // commands 0x20, 0x30, 0x31, 0x72 that can run 6 cycles after a vertex
        if (VertexPipeline > 2) AddCycles((VertexPipeline - 2) + 1);
        else                    AddCycles(NormalPipeline + 1);
        NormalPipeline = 0;
    }

    void VertexPipelineCmdDelayed8() noexcept
    {
        // commands 0x29, 0x2A, 0x2B, 0x33, 0x34, 0x41, 0x60, 0x71 that can run 8 cycles after a vertex
        if (VertexPipeline > 0) AddCycles(VertexPipeline + 1);
        else                    AddCycles(NormalPipeline + 1);
        NormalPipeline = 0;
    }

    void VertexPipelineCmdDelayed4() noexcept
    {
        // all other commands can run 4 cycles after a vertex
        // no need to do much here since that is the minimum
        AddCycles(NormalPipeline + 1);
        NormalPipeline = 0;
    }

    std::unique_ptr<Renderer3D> CurrentRenderer = nullptr;

    u16 RenderXPos = 0;
    int ViewWidth = 256;
    int RendererViewWidth() const noexcept;
    // WideMelon camera stage 2: the margin, 0..128 rows above and below, so the view is 192 + 2 * ViewMargin tall.
    int ViewMargin = 0;
    int RendererViewMargin() const noexcept;
    [[nodiscard]] int ViewHeight() const noexcept { return 192 + 2 * ViewMargin; }
    // The view shift: where native column 0 and line 0 sit in the view, latched with the width.
    int ViewShiftX = 0;
    int ViewShiftY = 0;
    int RendererViewShiftX() const noexcept;
    int RendererViewShiftY() const noexcept;
    // WideMelon's wide list: banks hold PolygonRAMSize polygons and the native view's counts keep the DS limits.
    bool WideListOn = false;
    // GPU::PreciseDepth for the scene being built, latched with ViewWidth (LatchViewWidth)
    bool PreciseDepthOn = false;
    void LatchViewWidth() noexcept;

    // GPU::PreciseDepth: the depths of the scene being built, so models side by side keep their draw order
    DepthRows SceneDepthRows;

    // The polygon and vertex RAM counts the native view would have; derived on a state load.
    u32 NativeNumPolygons = 0, NativeNumVertices = 0;
    // The native view's last strip polygon: vertex count and clipped-vertex bits, for strip sharing.
    u32 NativeStripVerts = 0, NativeStripClipped = 0;
    int NativeClipVertices(const u8* order, int sentverts, int wideverts, const Vertex* const* wideclipped, u32& clippedmask) noexcept;
    void NativeClipPolygon(const u8* order, int sentverts) noexcept;
    bool NativeZeroDot(const u8* order, int sentverts) noexcept;
    // Whether the last NativeClipVertices matched the squeezed view's clip, else the polygon it clipped.
    bool NativeClipSame = false;
    ClipPosition NativeClipped[10];
    int NativeClippedCount = 0;
    // Wide-list polygons and vertices the native view does not keep; in the GP3W section.
    u32 WingNumPolygons = 0, WingNumVertices = 0;
    // A polygon was dropped for a full wide list or wing budget, which bit 13 does not show; not serialized.
    bool WideListOverflow = false;
    // the GP3W section: what GP3D's upstream layout can't hold (see DoSavestate)
    void DoWideSavestate(Savestate* file, const RenderList* renderList, u32 renderNumPolygons) noexcept;
    void WideSavestateHighWater(const RenderList* renderList, u32 renderNumPolygons, u32 polygons[2], u32 vertices[2]) const noexcept;
    [[nodiscard]] bool WideSavestateExtra(const RenderList* renderList, u32 renderNumPolygons) const noexcept;

    // the WIDEDROPS line, per scene (polygon RAM swap) and once a second
    struct WideDropStats
    {
        bool Enabled = false;
        std::chrono::steady_clock::time_point LastLog {};
        u32 Scenes = 0, DropScenes = 0, MaxSceneDrops = 0, PeakPolygons = 0, PeakVertices = 0;
        u32 PeakNativePolygons = 0, PeakNativeVertices = 0, PeakWingPolygons = 0;
        u32 SceneStartDrops = 0, SecondStartDrops = 0, SecondStartNativeFit = 0, SecondStartWing = 0;
    } WideDrops;
    void WideDropsOnSwap() noexcept;
    void WideDropsOnVBlank() noexcept;

    // the SCENESTATS line (GPU::SceneStats), at each line 215 and once a second
    SceneStatsCounters SceneStatsSec {};
    void NoteSceneStats(const GPU& gpu) noexcept;

    // The scene being built's cameras; not serialized, CurSceneCamera is refreshed when SceneCameraDirty is set.
    std::array<CameraCount, MaxSceneCameras> SceneCameras {};
    u32 NumSceneCameras = 0;
    u32 OtherCameraPolygons = 0;
    u8 CurSceneCamera = NoSceneCamera;
    bool SceneCameraDirty = true;
    void NoteSceneCamera() noexcept;
    void ResetSceneCameras() noexcept;
    [[nodiscard]] SceneCamera PickSceneCamera() const noexcept;
    [[nodiscard]] CameraTable SceneCameraTable() const noexcept;
    // HalfCamera's copy of the real scene's RenderCamera and RenderCameras while its in-between scene is shown.
    SceneCamera RealRenderCamera {};
    CameraTable RealRenderCameras {};

    // only allocated while the logging is on, not serialized
    std::unique_ptr<VertexIdLogger> VertexIdLog;
    std::unique_ptr<CameraLog> CameraLogData;
    std::unique_ptr<HalfCamera> HalfCam;

public:
    FIFO<CmdFIFOEntry, 256> CmdFIFO {};
    FIFO<CmdFIFOEntry, 4> CmdPIPE {};

    // these are together because every call of Run or every command uses them
    u32 GXStat = 0;
    bool GeometryEnabled = false;
    bool RenderingEnabled = false;
    u32 FlushRequest = 0;
    u64 Timestamp = 0;

    s32 CycleCount = 0;
    s32 VertexPipeline = 0;
    s32 NormalPipeline = 0;
    s32 PolygonPipeline = 0;
    s32 VertexSlotCounter = 0;
    u32 VertexSlotsFree = 0;

    u32 NumPushPopCommands = 0;
    u32 NumTestCommands = 0;

    u32 ExecParamCount = 0;
    u32 ExecParams[32] {};

    FIFO<CmdFIFOEntry, 64> CmdStallQueue {};

    u32 ZeroDotWLimit = 0xFFFFFF;

    u32 MatrixMode = 0;

    s32 ProjMatrix[16] {};
    s32 PosMatrix[16] {};
    s32 VecMatrix[16] {};
    s32 TexMatrix[16] {};

    s32 ClipMatrix[16] {};
    bool ClipMatrixDirty = false;

    u32 Viewport[6] {};

    s32 ProjMatrixStack[16] {};
    s32 PosMatrixStack[32][16] {};
    s32 VecMatrixStack[32][16] {};
    s32 TexMatrixStack[16] {};
    s32 ProjMatrixStackPointer = 0;
    s32 PosMatrixStackPointer = 0;
    s32 TexMatrixStackPointer = 0;

    u32 NumCommands = 0;
    u32 CurCommand = 0;
    u32 ParamCount = 0;
    u32 TotalParams = 0;

    u32 DispCnt = 0;
    u8 AlphaRefVal = 0;
    u8 AlphaRef = 0;

    u16 ToonTable[32] {};
    u16 EdgeTable[8] {};

    u32 FogColor = 0;
    u32 FogOffset = 0;
    u8 FogDensityTable[32] {};

    u32 ClearAttr1 = 0;
    u32 ClearAttr2 = 0;

    u32 RenderDispCnt = 0;
    u8 RenderAlphaRef = 0;

    u16 RenderToonTable[32] {};
    u16 RenderEdgeTable[8] {};

    u32 RenderFogColor = 0;
    u32 RenderFogOffset = 0;
    u32 RenderFogShift = 0;
    u8 RenderFogDensityTable[34] {};

    u32 RenderClearAttr1 = 0;
    u32 RenderClearAttr2 = 0;

    bool RenderFrameIdentical = false; // not part of the hardware state, don't serialize
    // Debug only, for COMPWHY: what the last VBlank found; FrameChange_FlushSame marks a repeated scene.
    enum : u8
    {
        FrameChange_Flush = 1 << 0,
        FrameChange_FlushSame = 1 << 1,
        FrameChange_Regs = 1 << 2,
        FrameChange_HalfCam = 1 << 3,
    };
    u8 RenderFrameChange = 0;
    bool SceneHashLogging = false;
    u64 RenderSceneHash = 0;
    [[nodiscard]] bool RenderRegsSame() const noexcept;
    [[nodiscard]] u64 HashRenderScene() const noexcept;

    // SceneRepeatCheck (ComputeOpt bit 5): RenderSceneRepeated means what RenderFrameIdentical does; not serialized.
    bool SceneRepeatCheck = false;
    bool RenderSceneRepeated = false;
    // For COMPWHY: HalfCamera in-between scenes that matched the real one and were not shown.
    u32 MidScenesSame = 0;
    void MarkRenderFrameChanged() noexcept
    {
        RenderFrameIdentical = false;
        RenderSceneRepeated = false;
    }
    // Whether RenderPolygonRAM and RenderViewWidth match the copy; with save the copy becomes this scene.
    bool MatchRenderScene(bool save) noexcept;
    int RenderViewWidth = 256; // the view width RenderPolygonRAM was built for, not serialized either
    int RenderViewMargin = 0;  // and its margin
    int RenderViewShiftX = 0;  // and its shift
    int RenderViewShiftY = 0;
    [[nodiscard]] WideMelon::ViewPlace RenderView() const noexcept { return {RenderViewWidth, RenderViewMargin, RenderViewShiftX, RenderViewShiftY}; }
    // Whether the scene was built into the wide list, for the renderers' list sizes; derived on a state load.
    bool RenderWideList = false;

    bool AbortFrame = false;

    u32 PolygonMode = 0;
    s16 CurVertex[3] {};
    u8 VertexColor[3] {};
    s16 TexCoords[2] {};
    s16 RawTexCoords[2] {};
    s16 Normal[3] {};

    s16 LightDirection[4][3] {};
    s32 SpecRecip[4] {};
    u8 LightColor[4][3] {};
    u8 MatDiffuse[3] {};
    u8 MatAmbient[3] {};
    u8 MatSpecular[3] {};
    u8 MatEmission[3] {};

    bool UseShininessTable = false;
    u8 ShininessTable[128] {};

    u32 PolygonAttr = 0;
    u32 CurPolygonAttr = 0;

    u32 TexParam = 0;
    u32 TexPalette = 0;

    s32 PosTestResult[4] {};
    s16 VecTestResult[3] {};

    Vertex TempVertexBuffer[4] {};
    // Clip space X and Y before WideMelon's squeeze; derived on a state load or from GP3W.
    s32 TempVertexNativeX[4] {};
    s32 TempVertexNativeY[4] {};
    // They are TempVertexBuffer's own X and Y and not kept up to date, so call FillTempVertexNative before reading them.
    bool TempVertexNativeSame = true;
    u32 VertexNum = 0;
    u32 VertexNumInPoly = 0;
    u32 NumConsecutivePolygons = 0;
    Polygon* LastStripPolygon = nullptr;
    u32 NumOpaquePolygons = 0;

    // two banks of VertexRAMSize and PolygonRAMSize, the DS's sizes but for WideMelon's wide list
    Vertex VertexRAM[VertexRAMSize * 2] {};
    Polygon PolygonRAM[PolygonRAMSize * 2] {};

    Vertex* CurVertexRAM = nullptr;
    Polygon* CurPolygonRAM = nullptr;
    u32 NumVertices = 0;
    u32 NumPolygons = 0;
    u32 CurRAMBank = 0;

    RenderList RenderPolygonRAM {};
    u32 RenderNumPolygons = 0;

    u32 FlushAttributes = 0;
    u32 ScrolledLine[256]; // not part of the hardware state, don't serialize
};

struct DepthFocus
{
    bool Found = false;
    bool WBuffer = false;
    u32 Depth = 0;
    u32 Scene = 0;
};

struct DepthCamera
{
    // The projection most polygons were built under, in OpenGL's column-major order, as real numbers.
    std::array<float, 16> Proj {};
    // its viewport: left, top, width and height in DS pixels
    std::array<float, 4> Viewport {};
    // False when W-buffered, orthographic, under half the polygons use it, or no depth; Proj and Viewport still hold the pick.
    bool Valid = false;
    // the scene's focus, which goes with its camera whether or not that's Valid (only the OpenGL and Vulkan renderers find one)
    DepthFocus Focus {};
};
// A scene camera as the frontend gets it: 20.12 as exact floats, viewport as left, top, width, height.
DepthCamera ToDepthCamera(const GPU3D::SceneCamera& camera) noexcept;

// Sun shadows: while On, the renderer draws each polygon a second time flattened away from the sun.
struct SunShadows
{
    bool On = false;
    std::array<float, 3> Direction {};
    std::array<float, 3> Up {};

    bool operator==(const SunShadows& other) const noexcept
    {
        return On == other.On && Direction == other.Direction && Up == other.Up;
    }
    bool operator!=(const SunShadows& other) const noexcept { return !(*this == other); }
};

// a frontend's hidden textures (Renderer3D::SetHiddenTextures) hold at most this many hashes
constexpr u32 MaxHiddenTextures = 64;
// and its light textures (Renderer3D::SetLightTextures) as many
constexpr u32 MaxLightTextures = 64;
// and its UI textures (Renderer3D::SetUiTextures) as many
constexpr u32 MaxUiTextures = 64;
// and its focus textures (Renderer3D::SetFocusTextures) as many
constexpr u32 MaxFocusTextures = 64;

// Debug: the textures of the last frame, one entry per TexParam and TexPalette, with hash, box and flags.
struct TextureListEntry
{
    u32 Hash;
    u32 TexParam;
    u32 TexPalette;
    u32 Polygons;
    u32 Translucent;
    s32 Box[4];
    u8 Alpha;
    u8 PolygonId;
    bool Hidden;
    bool Light;
    bool Ui;
    bool Focus;
};
struct TextureList
{
    // the frames listed so far, so a frontend can tell a new listing
    u32 Frames = 0;
    std::vector<TextureListEntry> Entries;
    // the textures past this many in a frame aren't listed
    static constexpr size_t MaxEntries = 1024;
};

struct OutputLayout
{
    int HalvesAt1x = 0;
    // bit 0 top, bit 1 bottom: which halves the compositor drew in this frame
    int DrawnHalves = 3;
    // GPU::SkipScreen: top and bottom half; the same id means the same pixels, 0 means unknown
    std::array<u64, 2> PictureIds {};
    int Scale = 1;
    int HalfScale = 1;
    // WideMelon camera: the top screen's lines with 3D wings, own or held from an earlier frame.
    int TopWingLines = 0;
    int TopMargin = 0;
    // Whether the depth texture holds this draw's top-half depth, and the camera it was drawn with.
    bool HasDepth = false;
    DepthCamera Camera {};
    // There is none in this draw, but later ones get it while the frontend wants depth.
    bool DepthPending = false;
};

class Renderer3D
{
public:
    virtual ~Renderer3D() = default;

    Renderer3D(const Renderer3D&) = delete;
    Renderer3D& operator=(const Renderer3D&) = delete;

    virtual void Reset(GPU& gpu) = 0;

    // This "Accelerated" flag currently communicates if the framebuffer should
    // be allocated differently and other little misc handlers. Ideally there
    // are more detailed "traits" that we can ask of the Renderer3D type
    const bool Accelerated;

    virtual void VCount144(GPU& gpu) {};
    virtual void Stop(const GPU& gpu) {}
    virtual void RenderFrame(GPU& gpu) = 0;
    virtual void RestartFrame(GPU& gpu) {};
    virtual u32* GetLine(int line) = 0;
    virtual void Blit(const GPU& gpu) {};

    virtual void SetupAccelFrame() {}
    virtual void PrepareCaptureFrame() {}
    // Submits queued GPU work without waiting, so the GPU starts on what display capture will read back.
    virtual void FlushCommands() {}
    // Whether RenderFrame can take polygons from HalfCamera's buffers, which it reads only during the call.
    [[nodiscard]] virtual bool CanDrawReplayedScene() const noexcept { return false; }
    // Whether BlitFlushCapture flushes after the line-192 Blit; only the compute renderer gains from it.
    virtual bool FlushAfterCaptureBlit() const { return false; }
    // BlitAfterReadback: true when the render can keep the 3D frame it replaces for the Blit after it.
    [[nodiscard]] virtual bool SupportsBlitAfterRender() const noexcept { return false; }
    virtual bool KeepFrameForBlit(const GPU& gpu) { return false; }
    // Early capture readback after the line-215 render, taken at line 0 if nothing drew into the 3D frame since.
    virtual void PrepareEarlyCaptureFrame() {}
    virtual bool TakeEarlyCaptureFrame(bool use) { return false; }
    virtual void SetOutputTexture(int buffer, u32 texture) {}
    virtual void BindOutputTexture(int buffer) {}
    // A frontend post-effect depth texture for output buffer [buffer], or 0 for none; only OpenGL and Vulkan have one.
    virtual void SetOutputDepthTexture(int buffer, u32 texture) {}
    // Binds the 3D depth for the compositor's depth pass with its camera in [camera]; false if none.
    virtual bool SetupAccelDepth(DepthCamera& camera) { return false; }
    // Builds the programs of the first frame with a depth effect ahead of it, those not tried yet; true if it built any.
    virtual bool PrepareDepthEffects() { return false; }
    // the frontend's sun shadows (see SunShadows), given before each frame like the depth texture. OpenGL and Vulkan draw them
    virtual void SetSunShadows(const SunShadows& sun) {}
    // Hidden textures by content hash: the OpenGL and Vulkan renderers skip their polygons; 0 shows all.
    virtual void SetHiddenTextures(const u32* hashes, u32 count) {}
    // Light textures by content hash: their pixels get flag 32 in the depth's flags; only OpenGL and Vulkan mark them.
    virtual void SetLightTextures(const u32* hashes, u32 count) {}
    // UI textures by content hash: the depth hands their pixels over as 2D on top; only OpenGL and Vulkan mark them.
    virtual void SetUiTextures(const u32* hashes, u32 count) {}
    // Focus textures by content hash: the biggest such polygon per scene goes out as the depth's focus.
    virtual void SetFocusTextures(const u32* hashes, u32 count) {}
    // debug: while on, the OpenGL and Vulkan renderers list each frame's textures they draw (TextureList), nullptr from the others or while off
    virtual void SetTextureListing(bool on) {}
    [[nodiscard]] virtual const TextureList* GetTextureList() const { return nullptr; }
    // Comp1x (K2c): how the compositor last drew into output buffer [buffer]; false if nothing drew since.
    virtual bool TakeOutputLayout(int buffer, OutputLayout& layout) { return false; }
    // after a savestate is loaded, for what the renderer keeps from earlier frames' output
    virtual void SavestateLoaded() {}

    // WideMelon, in native pixels: the width new geometry is built for and the output's current width.
    [[nodiscard]] virtual int GetViewWidth() const noexcept { return 256; }
    [[nodiscard]] virtual int GetOutputWidth() const noexcept { return 256; }
    // The vertical margin new geometry is built for and the output's current margin; 0 unless wide.
    [[nodiscard]] virtual int GetViewMargin() const noexcept { return 0; }
    [[nodiscard]] virtual int GetOutputMargin() const noexcept { return 0; }
    // The view shift for new geometry and the output; always 0 on the software renderer.
    [[nodiscard]] virtual int GetViewShiftX() const noexcept { return 0; }
    [[nodiscard]] virtual int GetViewShiftY() const noexcept { return 0; }
    [[nodiscard]] virtual int GetOutputShiftX() const noexcept { return 0; }
    [[nodiscard]] virtual int GetOutputShiftY() const noexcept { return 0; }

    // Whether the GL compositor's hi-res capture pass would run with this frame's capture; off without one.
    [[nodiscard]] virtual bool RunsHiresCapture(int debug) const noexcept { return false; }

    // Debug only: the GL compositor times its passes through these; a begin ends the previous pass.
    virtual void BeginGPUTimer(int pass) {}
    virtual void EndGPUTimer() {}

    // Debug only (Hash3DLogging): after RenderFrame at line 215, log a HASH3D checksum of the 3D image, never waiting.
    virtual void QueueHash3D(GPU& gpu, u32 frame) {}
    // and GPU::Hash3DFullLogging's HASH3DF line, of the image at full resolution (compute only)
    virtual void QueueHash3DFull(GPU& gpu, u32 frame) {}

    // The last render was left out, so GPU has it redrawn at line 0 before a display capture reads it.
    [[nodiscard]] virtual bool NeedsCaptureRedraw() const noexcept { return false; }
    virtual void RedrawSkippedFrame(GPU& gpu) {}

    // GPU::SetGLThread; only the OpenGL renderer uses a thread.
    virtual void SetGLThread(const GPU& gpu, GLThread* thread) {}
    // Line 192 with a GLThread, once the last frame's jobs are done.
    virtual void GLFrameDone(const GPU& gpu) {}

#ifdef MELONADE_DEBUG_TOOLS
    // Debug builds only: capture readback map waits summed for the CAPWAIT log (wait, spin, span).
    s64 CaptureMapCount = 0;
    s64 CaptureMapWaitNs = 0;
    s64 CaptureSpinNs = 0;
    s64 CaptureSpanNs = 0;
#endif

    virtual bool NeedsShaderCompile() { return false; }
    virtual void ShaderCompileStep(int& current, int& count) {}

protected:
    Renderer3D(bool Accelerated);
};

}

#endif
