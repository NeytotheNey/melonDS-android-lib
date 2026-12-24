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

#ifndef GPU3D_HALFCAMERA_H
#define GPU3D_HALFCAMERA_H

#include <array>
#include <chrono>
#include <memory>
#include <vector>

#include "types.h"

namespace melonDS
{
class GPU;
class GPU3D;
struct Polygon;

// A bank of polygon and vertex RAM as the DS has it; WideMelon's wide list can hold twice that.
constexpr u32 NativePolygonRAMSize = 2048, NativeVertexRAMSize = 6144;
constexpr u32 PolygonRAMSize = 4096, VertexRAMSize = 12288;
// a bank's sorted polygons (GPU3D::RenderPolygonRAM)
using RenderList = std::array<Polygon*, PolygonRAMSize>;

class HalfCamera
{
public:
    HalfCamera(GPU3D& gpu, int mode, bool isQuiet);
    ~HalfCamera();

    [[nodiscard]] int GetMode() const noexcept { return Mode; }

    // Scenes last 2 VBlanks, or 3 now and then where a game slips; a game at 60 FPS swaps on neighboring ones.
    static constexpr u32 LockVBlanks = 8;
    static constexpr u32 MaxSwapVBlanks = 3;
    [[nodiscard]] static constexpr bool IsSwapRhythmSteady(u32 history, u32 numVBlanks) noexcept
    {
        const u32 mask = (1u << numVBlanks) - 1;
        const u32 swaps = history & mask;
        const u32 gaps = ~history & mask;
        return (swaps & (swaps >> 1)) == 0 && (gaps & (gaps >> 1) & (gaps >> 2)) == 0;
    }

    // a FIFO word as it starts executing
    void Record(u8 command, u32 param) noexcept
    {
        if (IsPaused)
            return;
        if (NumRecords < MaxRecords)
            Records[NumRecords++] = { param, command };
        else
            IsOverflowed = true;
    }

    // First thing at VBlank: go back to the real scene's list; returns whether the last frame was in-between.
    bool OnVBlank();
    // with a finished scene in the stream, just before the polygon RAM banks swap
    void OnSwap();
    // just after the swap, the next scene's commands start here
    void OnSceneStart();

    // display capture ran (GPU::StartScanline) or is armed. capturing only source B doesn't count
    void NoteCapture(u32 captureCnt) noexcept;
    // before the render at line 215: a capture armed by now gets the real scene instead
    void BeforeRender();
    // At the start of line 0: redraw without the in-between scene for a late capture or an interrupted frame.
    [[nodiscard]] bool NeedsRedraw() const noexcept;
    void Redraw(GPU& gpu);
    // at line 215: whether the renderer can leave this render out to let the GPU catch up
    [[nodiscard]] bool CanSkipRender() const noexcept;

    // a reset or a state load: nothing recorded so far can be trusted
    void Invalidate();
    // While paused nothing is recorded and only real scenes show; pausing goes through Invalidate.
    void SetPaused(bool isPaused);
    // what a savestate has to contain: never the in-between scene
    void GetRealRenderList(const RenderList*& list, u32& numPolygons) const noexcept;

private:
    using Clock = std::chrono::steady_clock;

    static constexpr u32 MaxRecords = 1u << 18;

    // VBlanks after a capture with no in-between scenes, as a game that captures will likely do it again
    static constexpr u32 CaptureHoldFrames = 16;

    // Mode 4: a load of a skinned model's matrix, which is part of its object.
    enum class SkinLoad : u8
    {
        None,
        // another load replaces it before it's stored, so only its 3x3 is used, for normals
        Normals,
        Position,
    };

    struct RecordEntry
    {
        u32 Param;
        u8 Command;
        SkinLoad Skin = SkinLoad::None;
    };

    enum Reason : u32
    {
        Reason_None,
        Reason_NotLocked,
        Reason_Renderer,
        Reason_Capture,
        Reason_Stream,
        Reason_Share,
        Reason_Far,
        Reason_Still,
        Reason_Empty,
        Reason_Full,
        Reason_Count,
    };

    struct GeometryState;
    struct SceneInfo;

    // Mode 4: a moving object being replayed and where its partner's next command is in the last scene's records.
    struct ObjectPair
    {
        u32 Index = 0;
        u32 EndIndex = 0;
        u32 PlaceIndex = 0;
        u32 PartnerStart = 0;
        u32 PartnerIndex = 0;
        u32 PartnerEnd = 0;
        bool IsPartnerPositionMode = true;
    };

    struct Totals
    {
        u32 VBlanks, Scenes, Replays, Interpolated;
        std::array<u32, Reason_Count> Skipped;
        u32 CaptureAborted, CaptureRedrawn, LoadRedrawn, RecordOverflows, BatchOverflows;
        u64 Vertices, TopVertices;
        float MinShare;
        u32 NearLoads, NearStatic, Paired, Unpaired, PairRotation;
        s64 AnalysisNs, ReplayNs, MaxReplayNs;
        u64 ReplayVertices, ReplayPolygons;
        u32 TopGroups, SameLoadGroups, SameLoadVertices, ChangedLoadGroups, ChangedLoadVertices, NoLoadVerticesTotal;
        u32 PairedVertices, UnpairedVertices;
        u32 ReadbackLoads, ReadbackWithCamera, ReadbackStill, ReadbackOther, ReadbackFixed, ReadbackUnpaired, ReadbackRejected, ReadbackFlushPath, ReadbackOverflows;
        s64 ReadbackMaxDistance;
        u32 PairedByIdentity, PairedByPosition, PairTooFar;
        s64 PairMaxDistance;
    };

    void Analyze(SceneInfo& scene);
    void FindObjects(SceneInfo& scene);
    [[nodiscard]] bool IsMultiplyNext(u32 index) const noexcept;
    [[nodiscard]] SkinLoad FindSkinLoad(u32 index, u32 matrixMode) const noexcept;
    void FindMoving(const SceneInfo& current, const SceneInfo& previous);
    [[nodiscard]] bool CanUseScene() const noexcept;
    [[nodiscard]] Reason Decide(const SceneInfo& current, const SceneInfo& previous) const;
    bool Replay(const SceneInfo& current, const SceneInfo& previous);
    void PatchCamera(const SceneInfo& current, const SceneInfo& previous);
    u32 FindExtraBatches(const SceneInfo& scene, const SceneInfo& other, u16* moving);
    void ResetShadow();
    void CaptureBatchClips(const SceneInfo& current);
    void LogPairs(const SceneInfo& current, const SceneInfo& previous) const;
    void MatchMoving(const SceneInfo& current, const SceneInfo& previous);
    bool PairBatch(u32 movingIndex, const SceneInfo& current, const SceneInfo& previous);
    bool StartObjectPair(u32 movingIndex, const SceneInfo& current, const SceneInfo& previous, ObjectPair& pair);
    bool MoveObjectMatrix(u32 recordIndex, ObjectPair& pair, std::array<u32, 16>& words);
    void FixReadbackLoad(u32 recordIndex);
    void CountDiagnostics(const SceneInfo& current, const SceneInfo& previous);
    [[nodiscard]] bool IsNearOnScreen(const s32* clip, const s32* translationA, const s32* translationB, double maxX, double maxY) const;
    bool ShowReplayedScene();
    void RestoreRealScene();
    void LogScene(const SceneInfo& current, const SceneInfo& previous, Reason reason) const;
    void LogSecond(Clock::time_point now);

    GPU3D& Main;
    int Mode;
    // Quiet mode: no logging, timers or CountDiagnostics; the plain counters still run and nothing reads them.
    bool IsQuiet;
    bool IsPaused = false;

    // Emulator thread only; freed at emulator exit or a switch change before a game, never from VBlank.
    std::unique_ptr<GPU3D> Shadow;

    std::unique_ptr<RecordEntry[]> Records;
    // the last scene's, whose object matrices are still what the game sent
    std::unique_ptr<RecordEntry[]> PreviousRecords;
    u32 NumRecords = 0;
    bool IsOverflowed = false;

    std::unique_ptr<GeometryState> Start;
    bool HasStart = false;

    // the scene being finished and the last one, by [Bank] and [Bank ^ 1]
    std::array<std::unique_ptr<SceneInfo>, 2> Scenes;
    u32 Bank = 0;
    // Moving batches as indices into the scene's batches; the previous scene's are only moving relative to this one.
    std::unique_ptr<u16[]> MovingCurrent;
    std::unique_ptr<u16[]> MovingPrevious;
    u32 NumMovingCurrent = 0;
    u32 NumMovingPrevious = 0;
    u32 PairCursor = 0;
    // Mode 4: per moving batch, its partner or -1, the tier, and whether distance alone excluded a candidate.
    struct PairCandidate
    {
        s64 Distance;
        u16 Current;
        u16 Previous;
    };
    std::unique_ptr<s16[]> PartnerCurrent;
    std::unique_ptr<u8[]> PartnerTier;
    std::unique_ptr<bool[]> PartnerTooFar;
    std::unique_ptr<std::array<s32, 16>[]> BatchClips;
    struct KeyEntry
    {
        u64 Key;
        u16 Index;
    };
    std::vector<KeyEntry> KeyOrder;
    std::unique_ptr<bool[]> IsExtra;
    std::unique_ptr<bool[]> IsPartnerUsed;
    std::vector<PairCandidate> PairCandidates;
    s64 ReadbackBound = 0;

    u32 History = 0;
    u32 FramesSinceCapture = 0;

    // RenderPolygonRAM holds the in-between scene, RealList what it had
    bool IsMidActive = false;
    // Invalidate ended an in-between frame, and the renderer's output can still be that picture
    bool IsMidPictureStale = false;
    // what the last OnVBlank returned: this frame's render replaces an in-between picture
    bool IsAfterMid = false;
    u32 MidNumPolygons = 0;
    u32 RealNumPolygons = 0;
    RenderList RealList {};

    u32 SceneNumber = 0;
    Totals Total {};
    Clock::time_point LastLog;
};

}

#endif
