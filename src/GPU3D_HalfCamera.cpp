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

#include "GPU3D_HalfCamera.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include "GPU.h"
#include "GPU3D.h"
#include "NDS.h"
#include "Platform.h"

namespace melonDS
{
using Platform::Log;
using Platform::LogLevel;

static constexpr u32 MaxLoads = 64;
static constexpr u32 MaxLoadUses = 4096;
static constexpr u32 MaxBatches = 1024;
static constexpr u32 MaxReadbackLoads = 256;
// Modes 2 and 3: a character is one quad, this leaves room for a sprite made of a few.
static constexpr u32 MaxBatchVertices = 32;

// Cameras must be close for a lerp: a rotation word moving 1/8 (about 7 degrees) or a translation word moving 64 is a cut.
static constexpr s32 MaxRotationStep = 0x200;
static constexpr s32 MaxTranslationStep = 0x40000;

// Readback load tolerance: half the camera step plus half the object step plus a unit spare.
static constexpr s32 MaxReadbackObjectStep = 6 * 0x1000;
// words of rounding allowed when checking that a readback load moved exactly like the camera did
static constexpr s32 MaxReadbackRounding = 8;

// a load counts as the camera too if its rotation is this close to the camera's
static constexpr s32 MaxNearRotation = 0x200;

static constexpr u32 PairWindow = 8;
// Modes 2 and 3: how far a character can move on screen between two scenes, in native pixels.
static constexpr double MaxPairX = 24.0 / 128.0;
static constexpr double MaxPairY = 24.0 / 96.0;

// Mode 4: what a walking object can do in one scene in native pixels; about a pixel per unit is assumed, not measured.
static constexpr double MaxWalkX = 10.0 / 128.0;
static constexpr double MaxWalkY = 8.0 / 96.0;
// words a still load can be off by after CameraStep, as the camera's own words are rounded too
static constexpr s64 MaxPlaceRounding = 8;
// mode 4: pairs to consider per scene, as all of a scene's moving batches against the last one's
static constexpr u32 MaxPairCandidates = 1u << 14;

// 90% of the scene's vertices have to be under one load
static constexpr u32 MinSharePercent = 90;

static constexpr u64 HashSeed = 0x243F6A8885A308D3ULL;

static u64 Mix(u64 hash, u64 value)
{
    hash = (hash ^ value) * 0x9E3779B97F4A7C15ULL;
    return hash ^ (hash >> 29);
}

// the words can be anything a game sends, so these don't fit in 32 bits for sure
static s64 WordDistance(s32 a, s32 b)
{
    return std::abs((s64)a - b);
}

static s32 HalfWayFromTo(s32 from, s32 to)
{
    return (s32)(((s64)to - from) >> 1);
}

static u32 NextReadbackStep(u32 step, u8 command, u32 param)
{
    if (command == 0x00)
        return step;

    u32 matrixMode = param & 0x3;
    if (step == 1 && command == 0x11)
        return 2;
    if (step == 2 && command == 0x15)
        return 3;
    if (step == 3 && command == 0x12)
        return 4;
    if (step == 4 && command == 0x10 && (matrixMode == 1 || matrixMode == 2))
        return 5;
    return command == 0x10 && matrixMode == 0 ? 1 : 0;
}

static bool IsMultiply(u8 command)
{
    return command >= 0x18 && command <= 0x1C;
}

// where a matrix command's translation starts in its words, or -1
static s32 TranslationOffset(u8 command)
{
    switch (command)
    {
    case 0x17:
    case 0x19: return 9;
    case 0x18: return 12;
    case 0x1C: return 0;
    default: return -1;
    }
}

static bool IsCameraLike(const s32* words, const s32* camera)
{
    for (u32 i = 0; i < 12; i++)
    {
        if (WordDistance(words[i], camera[i]) > (i < 9 ? MaxNearRotation : MaxTranslationStep))
            return false;
    }
    return true;
}

// Takes a view position from one scene's camera to where the other scene's camera sees the same place.
struct CameraStep
{
    double Rotation[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    const s32* From;
    const s32* To;

    CameraStep(const s32* from, const s32* to) : From(from), To(to)
    {
        const s32* m = from;
        double inverse[9];
        for (u32 i = 0; i < 3; i++)
        {
            for (u32 j = 0; j < 3; j++)
            {
                const u32 a = (j + 1) % 3, b = (j + 2) % 3, p = (i + 1) % 3, q = (i + 2) % 3;
                inverse[i * 3 + j] = (double)m[a * 3 + p] * m[b * 3 + q] - (double)m[a * 3 + q] * m[b * 3 + p];
            }
        }
        const double determinant = m[0] * inverse[0] + m[1] * inverse[3] + m[2] * inverse[6];
        if (determinant == 0.0)
            return;

        for (u32 i = 0; i < 3; i++)
        {
            for (u32 j = 0; j < 3; j++)
                Rotation[i * 3 + j] = (inverse[i * 3] * to[j] + inverse[i * 3 + 1] * to[3 + j] + inverse[i * 3 + 2] * to[6 + j]) / determinant;
        }
    }

    void Apply(const s32* position, s32* result) const
    {
        for (u32 j = 0; j < 3; j++)
        {
            double sum = To[9 + j];
            for (u32 i = 0; i < 3; i++)
                sum += ((double)position[i] - From[9 + i]) * Rotation[i * 3 + j];
            result[j] = (s32)std::clamp(sum, -2147483648.0, 2147483647.0);
        }
    }
};

// what replay needs from the GPU3D at the start of a scene. the same names as there, for CopyGeometry
struct HalfCamera::GeometryState
{
    u32 MatrixMode;
    s32 ProjMatrix[16], PosMatrix[16], VecMatrix[16], TexMatrix[16];
    u32 Viewport[6];
    s32 ProjMatrixStack[16], PosMatrixStack[32][16], VecMatrixStack[32][16], TexMatrixStack[16];
    s32 ProjMatrixStackPointer, PosMatrixStackPointer, TexMatrixStackPointer;

    u32 PolygonMode;
    s16 CurVertex[3];
    u8 VertexColor[3];
    s16 TexCoords[2], RawTexCoords[2], Normal[3];

    s16 LightDirection[4][3];
    s32 SpecRecip[4];
    u8 LightColor[4][3];
    u8 MatDiffuse[3], MatAmbient[3], MatSpecular[3], MatEmission[3];

    bool UseShininessTable;
    u8 ShininessTable[128];

    u32 PolygonAttr, CurPolygonAttr, TexParam, TexPalette;

    Vertex TempVertexBuffer[4];
    s32 TempVertexNativeX[4];
    s32 TempVertexNativeY[4];
    bool TempVertexNativeSame;
    u32 VertexNum, VertexNumInPoly, NumConsecutivePolygons;
    u32 ExecParams[32];
    u32 ExecParamCount;
    // what the polygons of a scene are built with is the attributes of the last flush, not its own
    u32 FlushAttributes;
};

template <typename Dst, typename Src>
static void CopyGeometry(Dst& dst, const Src& src)
{
#define COPY_FIELD(name) \
    static_assert(sizeof(dst.name) == sizeof(src.name)); \
    memcpy(&dst.name, &src.name, sizeof(dst.name))

    COPY_FIELD(MatrixMode);
    COPY_FIELD(ProjMatrix); COPY_FIELD(PosMatrix); COPY_FIELD(VecMatrix); COPY_FIELD(TexMatrix);
    COPY_FIELD(Viewport);
    COPY_FIELD(ProjMatrixStack); COPY_FIELD(PosMatrixStack); COPY_FIELD(VecMatrixStack); COPY_FIELD(TexMatrixStack);
    COPY_FIELD(ProjMatrixStackPointer); COPY_FIELD(PosMatrixStackPointer); COPY_FIELD(TexMatrixStackPointer);
    COPY_FIELD(PolygonMode);
    COPY_FIELD(CurVertex); COPY_FIELD(VertexColor); COPY_FIELD(TexCoords); COPY_FIELD(RawTexCoords); COPY_FIELD(Normal);
    COPY_FIELD(LightDirection); COPY_FIELD(SpecRecip); COPY_FIELD(LightColor);
    COPY_FIELD(MatDiffuse); COPY_FIELD(MatAmbient); COPY_FIELD(MatSpecular); COPY_FIELD(MatEmission);
    COPY_FIELD(UseShininessTable); COPY_FIELD(ShininessTable);
    COPY_FIELD(PolygonAttr); COPY_FIELD(CurPolygonAttr); COPY_FIELD(TexParam); COPY_FIELD(TexPalette);
    COPY_FIELD(TempVertexBuffer); COPY_FIELD(TempVertexNativeX); COPY_FIELD(TempVertexNativeY);
    COPY_FIELD(TempVertexNativeSame);
    COPY_FIELD(VertexNum); COPY_FIELD(VertexNumInPoly); COPY_FIELD(NumConsecutivePolygons);
    COPY_FIELD(ExecParams); COPY_FIELD(ExecParamCount);
    COPY_FIELD(FlushAttributes);

#undef COPY_FIELD
}

struct HalfCamera::SceneInfo
{
    struct Load
    {
        u64 Hash;
        u32 Vertices;
        u32 Groups; // runs of vertices under it, for the diagnostics
        s32 Words[12];
        bool Is4x3;
        bool IsCameraLike;
        bool IsReadback;
    };

    struct ReadbackLoad
    {
        u32 Index; // into the records
        s32 Translation[3];
    };

    struct LoadUse
    {
        u32 Index; // into the records
        u32 Load;
    };

    // Modes 2 and 3: the few vertices after an MTX_MULT_4x3. Mode 4: a whole object, see FindObjects.
    struct Batch
    {
        u64 Key; // the words and the shape
        u64 Shape;
        u32 Index; // of its first matrix command's first word in the records
        u32 EndIndex; // of the record that closed it
        s32 Words[12];
        s32 Load;
        u32 Vertices;
        // Mode 4: the command that places it, whose translation is in Words.
        u32 PlaceIndex;
        bool IsLoad;
        // Mode 4: hashes of all it is drawn with; attributes omit alpha and polygon ID, texture omits its VRAM address.
        u64 Attr;
        u64 TexFormat;
        u64 TexAddress;
        u64 Palette;
        u32 ReadbackLoads;
    };

    bool IsValid = false;
    u32 NumVertices = 0;
    s32 TopLoad = -1;
    u32 NumLoads = 0;
    u32 NumLoadUses = 0;
    u32 NumBatches = 0;
    u32 NumReadbackLoads = 0;
    u32 NoLoadVertices = 0;
    std::array<ReadbackLoad, MaxReadbackLoads> ReadbackLoads {};
    std::array<Load, MaxLoads> Loads {};
    std::array<LoadUse, MaxLoadUses> LoadUses {};
    std::array<Batch, MaxBatches> Batches {};
    // sorted
    std::array<u64, MaxBatches> BatchKeys {};

    [[nodiscard]] const Load* Top() const noexcept { return TopLoad >= 0 ? &Loads[TopLoad] : nullptr; }
    [[nodiscard]] bool HasLoad(u64 hash) const noexcept
    {
        for (u32 i = 0; i < NumLoads; i++)
        {
            if (Loads[i].Hash == hash)
                return true;
        }
        return false;
    }
    [[nodiscard]] bool IsShareEnough() const noexcept
    {
        const Load* top = Top();
        return top && top->Is4x3 && (u64)top->Vertices * 100 >= (u64)NumVertices * MinSharePercent;
    }
};

HalfCamera::HalfCamera(GPU3D& gpu, int mode, bool isQuiet) :
    Main(gpu),
    Mode(mode),
    IsQuiet(isQuiet),
    Shadow(new GPU3D(gpu.NDS, GPU3D::ShadowTag {})),
    Records(new RecordEntry[MaxRecords]),
    PreviousRecords(new RecordEntry[MaxRecords]),
    Start(new GeometryState),
    MovingCurrent(new u16[MaxBatches]),
    MovingPrevious(new u16[MaxBatches]),
    PartnerCurrent(new s16[MaxBatches]),
    PartnerTier(new u8[MaxBatches]),
    PartnerTooFar(new bool[MaxBatches]),
    BatchClips(new std::array<s32, 16>[MaxBatches]),
    IsExtra(new bool[MaxBatches]),
    IsPartnerUsed(new bool[MaxBatches]),
    LastLog(Clock::now())
{
    Scenes[0] = std::make_unique<SceneInfo>();
    Scenes[1] = std::make_unique<SceneInfo>();
    Total.MinShare = 100.0f;
}

HalfCamera::~HalfCamera() = default;

void HalfCamera::NoteCapture(u32 captureCnt) noexcept
{
    if (((captureCnt >> 29) & 0x3) != 1)
        FramesSinceCapture = 0;
}

bool HalfCamera::OnVBlank()
{
    bool wasMid = IsMidActive || IsMidPictureStale;
    IsAfterMid = wasMid;
    if (IsMidActive)
        RestoreRealScene();

    if (Main.GeometryEnabled && Main.RenderingEnabled)
    {
        History = (History << 1) | (Main.FlushRequest ? 1 : 0);

        // a capture already armed for the next frame (GPU::StartScanline reports the ones that ran)
        u32 captureCnt = Main.NDS.GPU.GPU2D_A.CaptureCnt;
        if (captureCnt & (1u << 31))
            NoteCapture(captureCnt);
        if (FramesSinceCapture < CaptureHoldFrames)
            FramesSinceCapture++;
    }
    else
        History = 0;

    Total.VBlanks++;
    if (!IsQuiet)
    {
        Clock::time_point now = Clock::now();
        if (now - LastLog >= std::chrono::seconds(1))
            LogSecond(now);
    }

    return wasMid;
}

void HalfCamera::OnSwap()
{
    if (IsPaused)
        return;

    // the timers are only for the HALFCAM sec line
    Clock::time_point start {};
    if (!IsQuiet)
        start = Clock::now();
    SceneInfo& current = *Scenes[Bank];
    const SceneInfo& previous = *Scenes[Bank ^ 1];

    SceneNumber++;
    Total.Scenes++;

    if (IsQuiet && !CanUseScene())
        current.IsValid = false;
    else
        Analyze(current);
    if (Mode >= 2 && current.IsValid && previous.IsValid)
        FindMoving(current, previous);
    else
        NumMovingCurrent = NumMovingPrevious = 0;

    if (current.IsValid && current.NumVertices)
    {
        Total.Vertices += current.NumVertices;
        const SceneInfo::Load* top = current.Top();
        u32 topVertices = top ? top->Vertices : 0;
        Total.TopVertices += topVertices;
        Total.MinShare = std::min(Total.MinShare, topVertices * 100.0f / current.NumVertices);
    }

    Clock::time_point replayStart {};
    if (!IsQuiet)
    {
        replayStart = Clock::now();
        Total.AnalysisNs += std::chrono::duration_cast<std::chrono::nanoseconds>(replayStart - start).count();
    }

    Reason reason = Decide(current, previous);
    if (reason == Reason_None)
    {
        Total.Replays++;
        if (!Replay(current, previous))
            reason = Reason_Full;
        else if (ShowReplayedScene())
            Total.Interpolated++;
        else
            reason = Reason_Still;

        if (!IsQuiet)
        {
            s64 ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - replayStart).count();
            Total.ReplayNs += ns;
            Total.MaxReplayNs = std::max(Total.MaxReplayNs, ns);
        }
    }

    if (reason != Reason_None)
        Total.Skipped[reason]++;

    if (!IsQuiet && Mode >= 3)
    {
        CountDiagnostics(current, previous);
        LogScene(current, previous, reason);
    }
    if (!IsQuiet && Mode >= 5 && Total.Replays != 0 && (reason == Reason_None || reason == Reason_Full))
        LogPairs(current, previous);

    Bank ^= 1;
    std::swap(Records, PreviousRecords);
}

void HalfCamera::OnSceneStart()
{
    if (IsPaused)
        return;

    CopyGeometry(*Start, Main);
    HasStart = true;
    NumRecords = 0;
    IsOverflowed = false;
}

// A load sent before the scene is not in the stream, so it cannot be replaced and counts against the share.
void HalfCamera::Analyze(SceneInfo& scene)
{
    scene.IsValid = false;
    scene.NumVertices = 0;
    scene.TopLoad = -1;
    scene.NumLoads = 0;
    scene.NumLoadUses = 0;
    scene.NumBatches = 0;
    scene.NumReadbackLoads = 0;
    scene.NoLoadVertices = 0;

    if (IsOverflowed)
        Total.RecordOverflows++;
    if (!HasStart || IsOverflowed || Start->ExecParamCount != 0)
        return;

    constexpr s32 NoLoad = -1;
    s32 currentLoad = NoLoad;
    s32 lastLoad = NoLoad;
    std::array<s32, 32> stack;
    stack.fill(NoLoad);
    u32 matrixMode = Start->MatrixMode;
    s32 stackPointer = Start->PosMatrixStackPointer;

    u32 readbackStep = 0;
    bool isGroupOpen = false;
    // the load just seen looks like a readback, which the command after it decides
    bool isReadbackPending = false;
    bool isPendingListed = false;
    s32 pendingLoad = NoLoad;

    u32 i = 0;

    bool isBatchOpen = false;
    SceneInfo::Batch batch {};

    auto closeBatch = [&]()
    {
        if (isBatchOpen && batch.Vertices > 0 && batch.Vertices <= MaxBatchVertices)
        {
            if (scene.NumBatches < MaxBatches)
            {
                batch.Shape = Mix(batch.Shape, batch.Vertices);
                batch.EndIndex = i;
                batch.Key = batch.Shape;
                for (s32 word : batch.Words)
                    batch.Key = Mix(batch.Key, (u32)word);
                scene.Batches[scene.NumBatches++] = batch;
            }
            else
                Total.BatchOverflows++;
        }
        isBatchOpen = false;
    };

    auto confirmReadback = [&]()
    {
        if (isReadbackPending && pendingLoad != NoLoad)
            scene.Loads[pendingLoad].IsReadback = true;
        isReadbackPending = false;
    };

    while (i < NumRecords)
    {
        u8 command = Records[i].Command;
        u32 numWords = std::max<u32>(GPU3D::NumCommandParams(command), 1);
        if (i + numWords > NumRecords)
            return;
        // the words of a command are together in the FIFO, unless the game wrote something odd
        for (u32 j = 1; j < numWords; j++)
        {
            if (Records[i + j].Command != command)
                return;
        }

        bool isPositionMode = matrixMode == 1 || matrixMode == 2;
        u32 param = Records[i].Param;

        bool isReadbackLoad = readbackStep == 5 && command == 0x17;
        readbackStep = NextReadbackStep(readbackStep, command, param);

        // The billboard's other flush paths (Platinum 0x020b0f44) send another matrix and are only counted.
        if (isReadbackPending && command != 0x00)
        {
            if (command == 0x19 && isPositionMode)
            {
                isReadbackPending = false;
                if (isPendingListed)
                    scene.NumReadbackLoads--;
                Total.ReadbackFlushPath++;
            }
            else
                confirmReadback();
        }

        // anything that can change which load the matrix comes from starts a new run of vertices
        if (command == 0x12 || command == 0x14 || command == 0x15 || command == 0x16 || command == 0x17)
            isGroupOpen = false;

        switch (command)
        {
        case 0x10:
            matrixMode = param & 0x3;
            break;

        case 0x11:
            if (isPositionMode)
            {
                stack[stackPointer & 0x1F] = currentLoad;
                stackPointer = (stackPointer + 1) & 0x3F;
            }
            break;

        case 0x12:
            if (isPositionMode)
            {
                closeBatch();
                stackPointer = (stackPointer - ((s32)(param << 26) >> 26)) & 0x3F;
                currentLoad = stack[stackPointer & 0x1F];
            }
            break;

        case 0x13:
            if (isPositionMode)
                stack[param & 0x1F] = currentLoad;
            break;

        case 0x14:
            if (isPositionMode)
            {
                closeBatch();
                currentLoad = stack[param & 0x1F];
            }
            break;

        case 0x15:
            if (isPositionMode)
            {
                closeBatch();
                currentLoad = NoLoad;
            }
            break;

        case 0x16:
        case 0x17:
            if (isPositionMode)
            {
                closeBatch();

                isPendingListed = isReadbackLoad && scene.NumReadbackLoads < MaxReadbackLoads;
                if (isPendingListed)
                {
                    SceneInfo::ReadbackLoad& readback = scene.ReadbackLoads[scene.NumReadbackLoads++];
                    readback.Index = i;
                    for (u32 j = 0; j < 3; j++)
                        readback.Translation[j] = (s32)Records[i + 9 + j].Param;
                }
                else if (isReadbackLoad)
                    Total.ReadbackOverflows++;

                u64 hash = HashSeed + command;
                for (u32 j = 0; j < numWords; j++)
                    hash = Mix(hash, Records[i + j].Param);

                // the same load comes over and over, and only a few differ
                s32 found = NoLoad;
                if (lastLoad != NoLoad && scene.Loads[lastLoad].Hash == hash)
                    found = lastLoad;
                for (u32 j = 0; found == NoLoad && j < scene.NumLoads; j++)
                {
                    if (scene.Loads[j].Hash == hash)
                        found = (s32)j;
                }
                if (found == NoLoad && scene.NumLoads < MaxLoads)
                {
                    found = (s32)scene.NumLoads++;
                    SceneInfo::Load& load = scene.Loads[found];
                    load.Hash = hash;
                    load.Vertices = 0;
                    load.Groups = 0;
                    load.Is4x3 = command == 0x17;
                    load.IsCameraLike = false;
                    load.IsReadback = false;
                    if (command == 0x17)
                    {
                        for (u32 j = 0; j < 12; j++)
                            load.Words[j] = (s32)Records[i + j].Param;
                    }
                }

                currentLoad = found;
                lastLoad = found;
                if (isReadbackLoad)
                {
                    isReadbackPending = true;
                    pendingLoad = found;
                }

                if (found != NoLoad && command == 0x17)
                {
                    // too many to replace them all, so it can't be interpolated
                    if (scene.NumLoadUses >= MaxLoadUses)
                        return;
                    scene.LoadUses[scene.NumLoadUses++] = { i, (u32)found };
                }
            }
            break;

        case 0x19:
            if (isPositionMode && (Mode == 2 || Mode == 3))
            {
                closeBatch();
                isBatchOpen = true;
                batch = {};
                batch.Index = i;
                batch.Load = currentLoad;
                batch.Shape = HashSeed;
                for (u32 j = 0; j < 12; j++)
                    batch.Words[j] = (s32)Records[i + j].Param;
            }
            break;

        case 0x40:
            if (isBatchOpen)
                batch.Shape = Mix(batch.Shape, param);
            break;

        case 0x23:
        case 0x24:
        case 0x25:
        case 0x26:
        case 0x27:
        case 0x28:
            scene.NumVertices++;
            if (currentLoad != NoLoad)
            {
                scene.Loads[currentLoad].Vertices++;
                if (!isGroupOpen)
                    scene.Loads[currentLoad].Groups++;
                isGroupOpen = true;
            }
            else
                scene.NoLoadVertices++;
            // The shape is primitive type and vertex count, not scale or vertex words, which animation frames change.
            if (isBatchOpen)
                batch.Vertices++;
            break;

        default:
            break;
        }

        i += numWords;
    }
    closeBatch();
    confirmReadback();

    for (u32 j = 0; j < scene.NumLoads; j++)
    {
        if (scene.TopLoad < 0 || scene.Loads[j].Vertices > scene.Loads[scene.TopLoad].Vertices)
            scene.TopLoad = (s32)j;
    }

    if (const SceneInfo::Load* top = scene.Top(); top && top->Is4x3)
    {
        for (u32 j = 0; j < scene.NumLoads; j++)
        {
            SceneInfo::Load& load = scene.Loads[j];
            load.IsCameraLike = load.Is4x3 && IsCameraLike(load.Words, top->Words);
        }
    }

    scene.IsValid = true;

    if (Mode >= 4)
        FindObjects(scene);
    else if (Mode >= 2)
    {
        // only batches over the camera can be characters
        u32 kept = 0;
        for (u32 j = 0; j < scene.NumBatches; j++)
        {
            const SceneInfo::Batch& candidate = scene.Batches[j];
            if (candidate.Load != NoLoad && scene.Loads[candidate.Load].IsCameraLike)
            {
                scene.Batches[kept] = candidate;
                scene.BatchKeys[kept] = candidate.Key;
                kept++;
            }
        }
        scene.NumBatches = kept;
        std::sort(scene.BatchKeys.begin(), scene.BatchKeys.begin() + kept);
    }
}

// Whether the command after the one ending at index is an MTX_MULT_4x3, past the NOPs of a packed write.
bool HalfCamera::IsMultiplyNext(u32 index) const noexcept
{
    while (index < NumRecords && Records[index].Command == 0x00)
        index++;
    return index < NumRecords && Records[index].Command == 0x19;
}

// What a load ending at index is, given that NitroSystem sends all of a skin matrix's loads, then the projection's return, then the STORE.
HalfCamera::SkinLoad HalfCamera::FindSkinLoad(u32 index, u32 matrixMode) const noexcept
{
    SkinLoad skin = SkinLoad::Position;
    bool isProjectionBack = false;
    while (index < NumRecords)
    {
        const u8 command = Records[index].Command;
        const bool isPositionMode = matrixMode == 1 || matrixMode == 2;
        if (command == 0x10)
            matrixMode = Records[index].Param & 0x3;
        else if (command == 0x13 && isPositionMode)
            return skin;
        else if (command == 0x17 && isPositionMode && !isProjectionBack)
            skin = SkinLoad::Normals;
        else if (matrixMode == 0 && (command == 0x12 || command == 0x14))
            isProjectionBack = true;
        else if (command != 0x00)
            return SkinLoad::None;
        index += std::max<u32>(GPU3D::NumCommandParams(command), 1);
    }
    return SkinLoad::None;
}

// Mode 4: an object lasts from the first multiply on the bare camera, or a load of its own, until the camera is back.
void HalfCamera::FindObjects(SceneInfo& scene)
{
    scene.NumBatches = 0;
    const SceneInfo::Load* camera = scene.Top();
    if (!camera || !camera->Is4x3)
        return;

    std::array<bool, 32> isBareStack {};
    bool isBareCamera = false;
    // NitroSystem reads a skin matrix back under an identity projection and loads it before the real one returns
    bool isProjectionIdentity = false;
    s32 stackPointer = Start->PosMatrixStackPointer;
    u32 matrixMode = Start->MatrixMode;
    u32 readbackStep = 0;

    u32 currentAttr = Start->PolygonAttr;
    u32 currentTexParam = Start->TexParam;
    u32 currentPalette = Start->TexPalette;
    bool isStateNew = true;

    bool isOpen = false;
    bool hasPlace = false;
    SceneInfo::Batch object {};

    auto close = [&](u32 index)
    {
        if (isOpen && object.Vertices > 0)
        {
            if (scene.NumBatches < MaxBatches)
            {
                object.EndIndex = index;
                object.Shape = Mix(object.Shape, object.Vertices);
                // what's drawn counts too, so a character on the exact spot of a tuft isn't taken for it
                for (u64 part : { object.Shape, object.Attr, object.TexFormat, object.TexAddress, object.Palette })
                    object.Key = Mix(object.Key, part);
                scene.BatchKeys[scene.NumBatches] = object.Key;
                scene.Batches[scene.NumBatches++] = object;
            }
            else
                Total.BatchOverflows++;
        }
        isOpen = false;
    };

    auto open = [&](u32 index, bool isLoad)
    {
        close(index);
        isOpen = true;
        hasPlace = false;
        isStateNew = true;
        object = {};
        object.Index = index;
        object.PlaceIndex = index;
        object.IsLoad = isLoad;
        object.Key = HashSeed;
        object.Shape = HashSeed;
    };

    // The shape is the matrix commands, the primitives and the vertex counts between them, not what animation changes.
    auto addToShape = [&](u8 command, u32 value)
    {
        if (isOpen)
            object.Shape = Mix(Mix(object.Shape, command | ((u64)object.Vertices << 8)), value);
    };

    auto addMatrix = [&](u32 index, u8 command, u32 numWords)
    {
        if (!isOpen)
            return;

        addToShape(command, 0);
        for (u32 j = 0; j < numWords; j++)
            object.Key = Mix(object.Key, Records[index + j].Param);

        // a node at the origin places nothing, and NitroSystem often starts with one
        const s32 offset = TranslationOffset(command);
        if (hasPlace || offset < 0 || object.Vertices > 0 || Records[index].Skin != SkinLoad::None)
            return;
        for (u32 j = 0; j < 3; j++)
        {
            object.Words[9 + j] = (s32)Records[index + offset + j].Param;
            hasPlace = hasPlace || object.Words[9 + j] != 0;
        }
        hasPlace = hasPlace || object.IsLoad;
        if (hasPlace)
            object.PlaceIndex = index;
    };

    auto takeFromStack = [&](u32 index, u8 command, u32 slot)
    {
        isBareCamera = isBareStack[slot];
        if (isBareCamera)
            close(index);
        else
            addToShape(command, slot);
    };

    u32 i = 0;
    while (i < NumRecords)
    {
        const u8 command = Records[i].Command;
        const u32 numWords = std::max<u32>(GPU3D::NumCommandParams(command), 1);
        const u32 param = Records[i].Param;
        const bool isPositionMode = matrixMode == 1 || matrixMode == 2;
        const bool isReadbackLoad = readbackStep == 5 && command == 0x17 && !IsMultiplyNext(i + numWords);
        readbackStep = NextReadbackStep(readbackStep, command, param);
        if (matrixMode == 0 && command >= 0x12 && command <= 0x1C && command != 0x13)
            isProjectionIdentity = command == 0x15;

        switch (command)
        {
        case 0x10:
            matrixMode = param & 0x3;
            break;

        case 0x11:
            if (isPositionMode)
            {
                isBareStack[stackPointer & 0x1F] = isBareCamera;
                stackPointer = (stackPointer + 1) & 0x3F;
                addToShape(command, 0);
            }
            break;

        case 0x12:
            if (isPositionMode)
            {
                stackPointer = (stackPointer - ((s32)(param << 26) >> 26)) & 0x3F;
                takeFromStack(i, command, stackPointer & 0x1F);
            }
            break;

        case 0x13:
            if (isPositionMode)
            {
                isBareStack[param & 0x1F] = isBareCamera;
                addToShape(command, param & 0x1F);
            }
            break;

        case 0x14:
            if (isPositionMode)
                takeFromStack(i, command, param & 0x1F);
            break;

        case 0x15:
        case 0x16:
            if (isPositionMode)
            {
                close(i);
                isBareCamera = false;
            }
            break;

        case 0x17:
            if (isPositionMode && isOpen && isProjectionIdentity && !isReadbackLoad)
                Records[i].Skin = FindSkinLoad(i + numWords, matrixMode);

            // a billboard's load is what was read back of the object's own matrix, so it stays part of it
            if (isPositionMode && isReadbackLoad)
                object.ReadbackLoads++;
            else if (Records[i].Skin != SkinLoad::None)
            {
                isBareCamera = false;
                addMatrix(i, command, numWords);
            }
            else if (isPositionMode)
            {
                s32 words[12];
                for (u32 j = 0; j < 12; j++)
                    words[j] = (s32)Records[i + j].Param;
                close(i);
                isBareCamera = IsCameraLike(words, camera->Words);
                if (!isBareCamera)
                {
                    open(i, true);
                    addMatrix(i, command, numWords);
                }
            }
            break;

        case 0x18:
        case 0x19:
        case 0x1A:
        case 0x1B:
        case 0x1C:
            // a scale alone only sets the units (White has one before all of its sprites)
            if (isPositionMode && isBareCamera && command != 0x1B)
            {
                open(i, false);
                isBareCamera = false;
            }
            if (isPositionMode)
                addMatrix(i, command, numWords);
            break;

        case 0x29:
            currentAttr = param;
            isStateNew = true;
            break;

        case 0x2A:
            currentTexParam = param;
            isStateNew = true;
            break;

        case 0x2B:
            currentPalette = param;
            isStateNew = true;
            break;

        case 0x40:
            addToShape(command, param);
            break;

        case 0x23:
        case 0x24:
        case 0x25:
        case 0x26:
        case 0x27:
        case 0x28:
            if (isOpen && isStateNew)
            {
                // Phantom Hourglass swaps the polygon IDs of translucent objects every scene
                object.Attr = Mix(object.Attr, currentAttr & ~0x3F1F0000u);
                object.TexFormat = Mix(object.TexFormat, currentTexParam & 0xFFFF0000u);
                object.TexAddress = Mix(object.TexAddress, currentTexParam & 0xFFFFu);
                object.Palette = Mix(object.Palette, currentPalette);
                isStateNew = false;
            }
            object.Vertices++;
            break;

        default:
            break;
        }

        i += numWords;
    }
    close(i);

    std::sort(scene.BatchKeys.begin(), scene.BatchKeys.begin() + scene.NumBatches);
}

// A batch with the same words and shape in the other scene did not move; pairing it could shift a static prop.
void HalfCamera::FindMoving(const SceneInfo& current, const SceneInfo& previous)
{
    if (Mode >= 4)
    {
        NumMovingCurrent = FindExtraBatches(current, previous, MovingCurrent.get());
        NumMovingPrevious = FindExtraBatches(previous, current, MovingPrevious.get());
        return;
    }

    auto findIn = [](const SceneInfo& scene, u64 key)
    {
        return std::binary_search(scene.BatchKeys.begin(), scene.BatchKeys.begin() + scene.NumBatches, key);
    };

    NumMovingCurrent = 0;
    for (u32 i = 0; i < current.NumBatches; i++)
    {
        if (!findIn(previous, current.Batches[i].Key))
            MovingCurrent[NumMovingCurrent++] = (u16)i;
    }

    NumMovingPrevious = 0;
    for (u32 i = 0; i < previous.NumBatches; i++)
    {
        if (!findIn(current, previous.Batches[i].Key))
            MovingPrevious[NumMovingPrevious++] = (u16)i;
    }
}

// Mode 4 matches by counts: batches beyond how many the other scene has are moving, the earliest stayed.
u32 HalfCamera::FindExtraBatches(const SceneInfo& scene, const SceneInfo& other, u16* moving)
{
    KeyOrder.resize(scene.NumBatches);
    for (u32 i = 0; i < scene.NumBatches; i++)
    {
        KeyOrder[i] = { scene.Batches[i].Key, (u16)i };
        IsExtra[i] = false;
    }
    std::sort(KeyOrder.begin(), KeyOrder.end(), [](const KeyEntry& a, const KeyEntry& b)
    {
        return a.Key != b.Key ? a.Key < b.Key : a.Index < b.Index;
    });

    const u64* otherBegin = other.BatchKeys.data();
    const u64* otherEnd = otherBegin + other.NumBatches;
    for (u32 i = 0; i < scene.NumBatches;)
    {
        u32 end = i;
        while (end < scene.NumBatches && KeyOrder[end].Key == KeyOrder[i].Key)
            end++;

        auto range = std::equal_range(otherBegin, otherEnd, KeyOrder[i].Key);
        u32 inOther = (u32)(range.second - range.first);
        for (u32 j = i + inOther; j < end; j++)
            IsExtra[KeyOrder[j].Index] = true;
        i = end;
    }

    u32 count = 0;
    for (u32 i = 0; i < scene.NumBatches; i++)
    {
        if (IsExtra[i])
            moving[count++] = (u16)i;
    }
    return count;
}

// Whether Decide could still show an in-between scene at this swap or the next one, which is at most MaxSwapVBlanks away
bool HalfCamera::CanUseScene() const noexcept
{
    return IsSwapRhythmSteady(History, LockVBlanks - MaxSwapVBlanks) && FramesSinceCapture + MaxSwapVBlanks >= CaptureHoldFrames;
}

HalfCamera::Reason HalfCamera::Decide(const SceneInfo& current, const SceneInfo& previous) const
{
    if (!IsSwapRhythmSteady(History, LockVBlanks))
        return Reason_NotLocked;
    if (!Main.CurrentRenderer->CanDrawReplayedScene())
        return Reason_Renderer;
    // The next frame could capture 3D into VRAM, which is emulated state the game can read back.
    if (FramesSinceCapture < CaptureHoldFrames)
        return Reason_Capture;
    if (!current.IsValid || !previous.IsValid)
        return Reason_Stream;
    if (Main.NumPolygons == 0)
        return Reason_Empty;
    if (!current.IsShareEnough() || !previous.IsShareEnough())
        return Reason_Share;

    const SceneInfo::Load& a = *previous.Top();
    const SceneInfo::Load& b = *current.Top();
    if (a.Hash == b.Hash)
    {
        // nothing would come out differently
        if (NumMovingCurrent == 0)
            return Reason_Still;
    }
    else
    {
        for (u32 i = 0; i < 12; i++)
        {
            if (WordDistance(a.Words[i], b.Words[i]) > (i < 9 ? MaxRotationStep : MaxTranslationStep))
                return Reason_Far;
        }
    }

    return Reason_None;
}

void HalfCamera::PatchCamera(const SceneInfo& current, const SceneInfo& previous)
{
    const SceneInfo::Load& a = *previous.Top();
    const SceneInfo::Load& b = *current.Top();
    if (a.Hash == b.Hash)
        return;

    // half of the way from B to A. for the camera itself it's the average of the two
    s32 delta[12];
    for (u32 i = 0; i < 12; i++)
        delta[i] = HalfWayFromTo(b.Words[i], a.Words[i]);

    u32 topIndex = (u32)current.TopLoad;
    for (u32 i = 0; i < current.NumLoadUses; i++)
    {
        const SceneInfo::LoadUse& use = current.LoadUses[i];
        const SceneInfo::Load& load = current.Loads[use.Load];
        if (!load.IsCameraLike || Records[use.Index].Skin != SkinLoad::None)
            continue;

        if (use.Load != topIndex)
        {
            // A camera-like rotation is not another camera load: FixReadbackLoad has the real translation.
            if (Mode >= 4 && load.IsReadback)
                continue;

            // Identical words in both scenes are not following the camera (HUD or effect), except last scene's camera itself.
            if (load.Hash != a.Hash && previous.HasLoad(load.Hash))
            {
                Total.NearStatic++;
                continue;
            }
            Total.NearLoads++;
        }

        for (u32 j = 0; j < 12; j++)
            Records[use.Index + j].Param = (u32)load.Words[j] + (u32)delta[j];
    }
}

bool HalfCamera::IsNearOnScreen(const s32* clip, const s32* translationA, const s32* translationB, double maxX, double maxY) const
{
    // Batch origins in clip space: the multiply's translation on top of the current clip matrix.
    auto project = [clip](const s32* translation, double& x, double& y)
    {
        double px = translation[0], py = translation[1], pz = translation[2];
        double clipX = px * clip[0] + py * clip[4] + pz * clip[8] + 4096.0 * clip[12];
        double clipY = px * clip[1] + py * clip[5] + pz * clip[9] + 4096.0 * clip[13];
        double clipW = px * clip[3] + py * clip[7] + pz * clip[11] + 4096.0 * clip[15];
        if (clipW <= 0.0)
            return false;
        x = clipX / clipW;
        y = clipY / clipW;
        return true;
    };

    double ax, ay, bx, by;
    if (!project(translationA, ax, ay) || !project(translationB, bx, by))
        return false;

    return std::abs(ax - bx) <= maxX && std::abs(ay - by) <= maxY;
}

// Mode 4: run only the matrix commands to get the matrix each moving object is placed by; the replay then restarts.
void HalfCamera::CaptureBatchClips(const SceneInfo& current)
{
    GPU3D& shadow = *Shadow;
    u32 nextMoving = 0;
    u32 i = 0;
    while (i < NumRecords && nextMoving < NumMovingCurrent)
    {
        u8 command = Records[i].Command;
        u32 numWords = std::max<u32>(GPU3D::NumCommandParams(command), 1);

        const SceneInfo::Batch& object = current.Batches[MovingCurrent[nextMoving]];
        if (i == object.PlaceIndex)
        {
            shadow.UpdateClipMatrix();
            // a load replaces the position matrix, so only the projection is left of it
            memcpy(BatchClips[nextMoving].data(), object.IsLoad ? shadow.ProjMatrix : shadow.ClipMatrix, sizeof(shadow.ClipMatrix));
            nextMoving++;
        }

        if (command >= 0x10 && command <= 0x1C)
        {
            for (u32 j = 0; j < numWords; j++)
                shadow.ReplayEntry(command, Records[i + j].Param);
        }

        i += numWords;
    }
}

// Pair the closest first among same palette and texture, then same palette, then the rest; too-far ones never pair.
void HalfCamera::MatchMoving(const SceneInfo& current, const SceneInfo& previous)
{
    for (u32 i = 0; i < NumMovingCurrent; i++)
    {
        PartnerCurrent[i] = -1;
        PartnerTooFar[i] = false;
    }
    for (u32 i = 0; i < NumMovingPrevious; i++)
        IsPartnerUsed[i] = false;

    if ((u64)NumMovingCurrent * NumMovingPrevious > MaxPairCandidates)
    {
        Total.BatchOverflows++;
        return;
    }

    const CameraStep cameraStep(previous.Top()->Words, current.Top()->Words);
    for (u32 tier = 0; tier < 3; tier++)
    {
        PairCandidates.clear();
        for (u32 i = 0; i < NumMovingCurrent; i++)
        {
            if (PartnerCurrent[i] >= 0)
                continue;

            const SceneInfo::Batch& b = current.Batches[MovingCurrent[i]];
            for (u32 k = 0; k < NumMovingPrevious; k++)
            {
                if (IsPartnerUsed[k])
                    continue;

                const SceneInfo::Batch& a = previous.Batches[MovingPrevious[k]];
                if (a.Shape != b.Shape || a.Attr != b.Attr || a.TexFormat != b.TexFormat)
                    continue;
                if (tier == 0 && a.TexAddress != b.TexAddress)
                    continue;
                if (tier <= 1 && a.Palette != b.Palette)
                    continue;

                // a load is in view space, where standing still means moving with the camera
                s32 place[3] = { a.Words[9], a.Words[10], a.Words[11] };
                if (a.IsLoad)
                    cameraStep.Apply(&a.Words[9], place);

                s64 distance = 0;
                for (u32 j = 0; j < 3; j++)
                    distance = std::max(distance, WordDistance(place[j], b.Words[9 + j]));

                // a large model's root can be behind the camera, where only standing still can be told
                if (distance > MaxPlaceRounding && !IsNearOnScreen(BatchClips[i].data(), place, &b.Words[9], MaxWalkX, MaxWalkY))
                {
                    PartnerTooFar[i] = true;
                    continue;
                }

                PairCandidates.push_back({ distance, (u16)i, (u16)k });
            }
        }

        std::sort(PairCandidates.begin(), PairCandidates.end(), [](const PairCandidate& x, const PairCandidate& y)
        {
            if (x.Distance != y.Distance)
                return x.Distance < y.Distance;
            return x.Current != y.Current ? x.Current < y.Current : x.Previous < y.Previous;
        });

        for (const PairCandidate& candidate : PairCandidates)
        {
            if (PartnerCurrent[candidate.Current] >= 0 || IsPartnerUsed[candidate.Previous])
                continue;

            PartnerCurrent[candidate.Current] = (s16)candidate.Previous;
            PartnerTier[candidate.Current] = (u8)tier;
            IsPartnerUsed[candidate.Previous] = true;
            Total.PairMaxDistance = std::max(Total.PairMaxDistance, candidate.Distance);
        }
    }
}

// Mode 4: returns whether the object has a partner, whose commands then move with it.
bool HalfCamera::StartObjectPair(u32 movingIndex, const SceneInfo& current, const SceneInfo& previous, ObjectPair& pair)
{
    const SceneInfo::Batch& b = current.Batches[MovingCurrent[movingIndex]];
    const s32 partner = PartnerCurrent[movingIndex];
    if (partner < 0)
    {
        Total.Unpaired++;
        Total.UnpairedVertices += b.Vertices;
        if (PartnerTooFar[movingIndex])
            Total.PairTooFar++;
        return false;
    }

    const SceneInfo::Batch& a = previous.Batches[MovingPrevious[partner]];
    pair = { b.Index, b.EndIndex, b.PlaceIndex, a.Index, a.Index, a.EndIndex, true };

    Total.Paired++;
    Total.PairedVertices += b.Vertices;
    if (PartnerTier[movingIndex] <= 1)
        Total.PairedByIdentity++;
    else
        Total.PairedByPosition++;
    return true;
}

// Mode 4: the halfway words for a matrix command of a paired object; false when it isn't one or its partner ran out.
bool HalfCamera::MoveObjectMatrix(u32 recordIndex, ObjectPair& pair, std::array<u32, 16>& words)
{
    const u8 command = Records[recordIndex].Command;
    const SkinLoad skin = Records[recordIndex].Skin;
    if (recordIndex >= pair.EndIndex || !(IsMultiply(command) || skin != SkinLoad::None || recordIndex == pair.Index) || (Shadow->MatrixMode != 1 && Shadow->MatrixMode != 2))
        return false;

    const RecordEntry* partner = nullptr;
    while (!partner && pair.PartnerIndex < pair.PartnerEnd)
    {
        const RecordEntry& entry = PreviousRecords[pair.PartnerIndex];
        if (entry.Command == 0x10)
            pair.IsPartnerPositionMode = (entry.Param & 0x3) == 1 || (entry.Param & 0x3) == 2;
        else if (pair.IsPartnerPositionMode && (IsMultiply(entry.Command) || entry.Skin != SkinLoad::None || pair.PartnerIndex == pair.PartnerStart))
            partner = &entry;
        pair.PartnerIndex += std::max<u32>(GPU3D::NumCommandParams(entry.Command), 1);
    }
    // the shapes match, so this takes a hash collision
    if (!partner || partner->Command != command)
    {
        pair.EndIndex = 0;
        return false;
    }

    const u32 numWords = GPU3D::NumCommandParams(command);
    std::array<s32, 16> a {}, b {};
    for (u32 j = 0; j < numWords; j++)
    {
        a[j] = (s32)partner[j].Param;
        b[j] = (s32)Records[recordIndex + j].Param;
    }

    const s32 offset = TranslationOffset(command);
    const u32 numLinear = offset < 0 ? numWords : (u32)offset;
    s64 largest = 0, step = 0;
    for (u32 j = 0; j < numLinear; j++)
    {
        largest = std::max({ largest, WordDistance(a[j], 0), WordDistance(b[j], 0) });
        step = std::max(step, WordDistance(a[j], b[j]));
    }
    // A mirrored or sharply turned part would be flat halfway; a small scale in the matrix makes its words small too.
    // The average of two skin matrices puts each vertex halfway, so a swinging arm is fine and only a flip is not.
    const s64 maxStep = skin != SkinLoad::None ? largest * 3 / 4 : std::min<s64>(MaxRotationStep, largest / 4);
    // a skin matrix's translation holds its joint's offset turned by the 3x3, so half of only one pulls the limb off
    if (step > maxStep)
        std::copy_n(b.begin(), skin == SkinLoad::Position ? numWords : numLinear, a.begin());

    // a skin matrix's translation is where the model's origin would go, which can be far from the limb it draws
    if (skin == SkinLoad::None && offset >= 0 && recordIndex != pair.PlaceIndex && !std::equal(a.begin() + offset, a.begin() + offset + 3, b.begin() + offset))
    {
        Shadow->UpdateClipMatrix();
        if (!IsNearOnScreen(Shadow->ClipMatrix, &a[offset], &b[offset], MaxWalkX, MaxWalkY))
            std::copy_n(b.begin() + offset, 3, a.begin() + offset);
    }

    for (u32 j = 0; j < numWords; j++)
        words[j] = (u32)b[j] + (u32)HalfWayFromTo(b[j], a[j]);
    return true;
}

// Modes 2 and 3: the clip matrix is the halfway camera plus the scene's own transforms; returns whether a partner was found.
bool HalfCamera::PairBatch(u32 movingIndex, const SceneInfo& current, const SceneInfo& previous)
{
    const SceneInfo::Batch& b = current.Batches[MovingCurrent[movingIndex]];

    Shadow->UpdateClipMatrix();

    bool isRotationTooFar = false;
    u32 end = std::min(PairCursor + PairWindow, NumMovingPrevious);
    for (u32 k = PairCursor; k < end; k++)
    {
        const SceneInfo::Batch& a = previous.Batches[MovingPrevious[k]];
        if (a.Shape != b.Shape || !IsNearOnScreen(Shadow->ClipMatrix, &a.Words[9], &b.Words[9], MaxPairX, MaxPairY))
            continue;

        // a sprite mirrored by its matrix goes from 1 to -1 in a word, which lerps to a flat quad
        bool isRotationClose = true;
        for (u32 j = 0; j < 9; j++)
            isRotationClose = isRotationClose && WordDistance(a.Words[j], b.Words[j]) <= MaxRotationStep;
        if (!isRotationClose)
        {
            isRotationTooFar = true;
            continue;
        }

        for (u32 j = 0; j < 12; j++)
            Records[b.Index + j].Param = (u32)b.Words[j] + (u32)HalfWayFromTo(b.Words[j], a.Words[j]);

        PairCursor = k + 1;
        Total.Paired++;
        Total.PairedVertices += b.Vertices;
        return true;
    }

    Total.Unpaired++;
    Total.UnpairedVertices += b.Vertices;
    if (isRotationTooFar)
        Total.PairRotation++;
    return false;
}

// Mode 4: read the translation from the shadow matrix, which has the halfway camera and the paired placement.
void HalfCamera::FixReadbackLoad(u32 recordIndex)
{
    const s32* matrix = Shadow->PosMatrix;
    const u32 wordIndex = recordIndex + 9;

    s64 distance = 0;
    for (u32 j = 0; j < 3; j++)
        distance = std::max(distance, WordDistance((s32)Records[wordIndex + j].Param, matrix[12 + j]));

    if (distance > ReadbackBound)
    {
        Total.ReadbackRejected++;
        return;
    }

    for (u32 j = 0; j < 3; j++)
        Records[wordIndex + j].Param = (u32)matrix[12 + j];
    Total.ReadbackFixed++;
    Total.ReadbackMaxDistance = std::max(Total.ReadbackMaxDistance, distance);
}

void HalfCamera::CountDiagnostics(const SceneInfo& current, const SceneInfo& previous)
{
    if (!current.IsValid)
        return;

    Total.NoLoadVerticesTotal += current.NoLoadVertices;
    for (u32 i = 0; i < current.NumLoads; i++)
    {
        const SceneInfo::Load& load = current.Loads[i];
        if ((s32)i == current.TopLoad)
        {
            Total.TopGroups += load.Groups;
        }
        else if (previous.IsValid && previous.HasLoad(load.Hash))
        {
            Total.SameLoadGroups += load.Groups;
            Total.SameLoadVertices += load.Vertices;
        }
        else
        {
            Total.ChangedLoadGroups += load.Groups;
            Total.ChangedLoadVertices += load.Vertices;
        }
    }

    Total.ReadbackLoads += current.NumReadbackLoads;

    // A readback load that moves exactly as the camera did is a world position seen from B's camera.
    const SceneInfo::Load* a = previous.IsValid ? previous.Top() : nullptr;
    const SceneInfo::Load* b = current.Top();
    if (!a || !b || !a->Is4x3 || !b->Is4x3 || a->Hash == b->Hash)
        return;

    u32 count = std::min(current.NumReadbackLoads, previous.NumReadbackLoads);
    for (u32 i = 0; i < count; i++)
    {
        const SceneInfo::ReadbackLoad& oldLoad = previous.ReadbackLoads[i];
        const SceneInfo::ReadbackLoad& newLoad = current.ReadbackLoads[i];

        bool isSameAsCamera = true;
        bool isStill = true;
        for (u32 j = 0; j < 3; j++)
        {
            s64 moved = (s64)newLoad.Translation[j] - oldLoad.Translation[j];
            s64 cameraMoved = (s64)b->Words[9 + j] - a->Words[9 + j];
            isSameAsCamera = isSameAsCamera && std::abs(moved - cameraMoved) <= MaxReadbackRounding;
            isStill = isStill && std::abs(moved) <= MaxReadbackRounding;
        }

        if (isSameAsCamera)
            Total.ReadbackWithCamera++;
        else if (isStill)
            Total.ReadbackStill++;
        else
            Total.ReadbackOther++;
    }
}

void HalfCamera::ResetShadow()
{
    GPU3D& shadow = *Shadow;

    CopyGeometry(shadow, *Start);
    // what the scene was built for: it's only updated after this, at the swap
    shadow.ViewWidth = Main.ViewWidth;
    shadow.ViewMargin = Main.ViewMargin;
    shadow.ViewShiftX = Main.ViewShiftX;
    shadow.ViewShiftY = Main.ViewShiftY;
    shadow.WideListOn = Main.WideListOn;
    shadow.PreciseDepthOn = Main.PreciseDepthOn;
    shadow.ZeroDotWLimit = Main.ZeroDotWLimit;
    shadow.ClipMatrixDirty = true;
    shadow.LastStripPolygon = nullptr;
    shadow.DispCnt = 0;

    // the same as a flush leaves them, there's no timing to keep here
    shadow.CycleCount = 0;
    shadow.VertexPipeline = 0;
    shadow.NormalPipeline = 0;
    shadow.PolygonPipeline = 0;
    shadow.VertexSlotCounter = 0;
    shadow.VertexSlotsFree = 1;

    shadow.CurVertexRAM = &shadow.VertexRAM[shadow.CurRAMBank ? VertexRAMSize : 0];
    shadow.CurPolygonRAM = &shadow.PolygonRAM[shadow.CurRAMBank ? PolygonRAMSize : 0];
    shadow.NumVertices = 0;
    shadow.NumPolygons = 0;
    shadow.NumOpaquePolygons = 0;
    shadow.NativeNumVertices = 0;
    shadow.NativeNumPolygons = 0;
    shadow.NativeStripVerts = 0;
    shadow.WingNumPolygons = 0;
    shadow.WingNumVertices = 0;
    shadow.WideListOverflow = false;
    shadow.ResetSceneCameras();
}

bool HalfCamera::Replay(const SceneInfo& current, const SceneInfo& previous)
{
    GPU3D& shadow = *Shadow;

    // the other bank each time, like the real thing, so a picture being read is never the one written
    shadow.CurRAMBank ^= 1;
    ResetShadow();

    PatchCamera(current, previous);

    if (Mode >= 4)
    {
        if (NumMovingCurrent)
        {
            CaptureBatchClips(current);
            ResetShadow();
        }
        MatchMoving(current, previous);

        s64 halfCameraStep = 0;
        for (u32 i = 9; i < 12; i++)
            halfCameraStep = std::max(halfCameraStep, WordDistance(previous.Top()->Words[i], current.Top()->Words[i]) / 2);
        ReadbackBound = halfCameraStep + MaxReadbackObjectStep;
    }

    PairCursor = 0;
    u32 nextMoving = 0;
    u32 nextBatchIndex = NumMovingCurrent ? current.Batches[MovingCurrent[0]].Index : UINT32_MAX;
    u32 nextReadback = 0;
    u32 nextReadbackIndex = Mode >= 4 && current.NumReadbackLoads ? current.ReadbackLoads[0].Index : UINT32_MAX;
    u32 submitted = 0;
    // An unpaired moving billboard keeps B's placement, as the halfway camera would offset a followed object.
    u32 keepReadbackUntil = 0;
    ObjectPair pair;
    std::array<u32, 16> movedWords;

    u32 i = 0;
    while (i < NumRecords)
    {
        u8 command = Records[i].Command;
        u32 numWords = std::max<u32>(GPU3D::NumCommandParams(command), 1);

        if (i == nextBatchIndex)
        {
            if (!(Mode >= 4 ? StartObjectPair(nextMoving, current, previous, pair) : PairBatch(nextMoving, current, previous)))
                keepReadbackUntil = current.Batches[MovingCurrent[nextMoving]].EndIndex;
            nextMoving++;
            nextBatchIndex = nextMoving < NumMovingCurrent ? current.Batches[MovingCurrent[nextMoving]].Index : UINT32_MAX;
        }

        if (i == nextReadbackIndex)
        {
            if (i < keepReadbackUntil)
                Total.ReadbackUnpaired++;
            else
                FixReadbackLoad(i);
            nextReadback++;
            nextReadbackIndex = nextReadback < current.NumReadbackLoads ? current.ReadbackLoads[nextReadback].Index : UINT32_MAX;
        }

        switch (command)
        {
        case 0x50: // the shadow never swaps
        case 0x70: // box test, and the vector test. their results are the game's, it already has them
        case 0x72:
            break;

        case 0x71: // position test: its result is the game's too, but it does set the vertex
            shadow.CurVertex[0] = (s16)(Records[i].Param & 0xFFFF);
            shadow.CurVertex[1] = (s16)(Records[i].Param >> 16);
            shadow.CurVertex[2] = (s16)(Records[i + 1].Param & 0xFFFF);
            break;

        default:
        {
            if (command >= 0x23 && command <= 0x28)
                submitted++;
            const bool isMoved = MoveObjectMatrix(i, pair, movedWords);
            for (u32 j = 0; j < numWords; j++)
                shadow.ReplayEntry(command, isMoved ? movedWords[j] : Records[i + j].Param);
            break;
        }
        }

        i += numWords;
    }

    Total.ReplayVertices += submitted;
    Total.ReplayPolygons += shadow.NumPolygons;

    // A hole in the in-between scene is worse than none: bit 13 and WideListOverflow block it.
    return shadow.NumPolygons > 0 && !(shadow.DispCnt & (1 << 13)) && !shadow.WideListOverflow;
}

// false when the in-between scene came out as the real one, polygon for polygon, which then stays
bool HalfCamera::ShowReplayedScene()
{
    GPU3D& shadow = *Shadow;

    RealList = Main.RenderPolygonRAM;
    RealNumPolygons = Main.RenderNumPolygons;
    Main.RealRenderCamera = Main.RenderCamera;
    Main.RealRenderCameras = Main.RenderCameras;

    // the same steps as GPU3D::VBlank: translucent polygons after the opaque ones, then Y-sorting
    auto& list = Main.RenderPolygonRAM;
    u32 io = 0, it = shadow.NumOpaquePolygons;
    for (u32 i = 0; i < shadow.NumPolygons; i++)
    {
        Polygon* poly = &shadow.CurPolygonRAM[i];
        if (poly->Translucent)
            list[it++] = poly;
        else
            list[io++] = poly;
    }
    std::stable_sort(list.begin(), list.begin() + ((Main.FlushAttributes & 0x1) ? shadow.NumOpaquePolygons : shadow.NumPolygons),
        [](const Polygon* a, const Polygon* b) { return a->SortKey < b->SortKey; });

    Main.RenderNumPolygons = shadow.NumPolygons;
    // its polygons' Camera are the shadow's, and index its cameras
    Main.RenderCamera = shadow.PickSceneCamera();
    Main.RenderCameras = shadow.SceneCameraTable();

    // With ComputeOpt bit 5, an in-between scene equal to the copied swap scene shows the real one; only compute keeps the copy.
    if (Main.MatchRenderScene(false))
    {
        Main.MidScenesSame++;
        Main.RenderPolygonRAM = RealList;
        Main.RenderNumPolygons = RealNumPolygons;
        Main.RenderCamera = Main.RealRenderCamera;
        Main.RenderCameras = Main.RealRenderCameras;
        return false;
    }

    // the list is no longer the swap's
    Main.RenderSceneRepeated = false;
    MidNumPolygons = shadow.NumPolygons;
    IsMidActive = true;
    return true;
}

void HalfCamera::RestoreRealScene()
{
    Main.RenderPolygonRAM = RealList;
    // unless something else set the count since (SetEnabled turning rendering off clears it, and the camera)
    if (Main.RenderNumPolygons == MidNumPolygons)
    {
        Main.RenderNumPolygons = RealNumPolygons;
        Main.RenderCamera = Main.RealRenderCamera;
        Main.RenderCameras = Main.RealRenderCameras;
    }
    IsMidActive = false;
}

void HalfCamera::BeforeRender()
{
    // this render replaces the picture, OnVBlank made sure it isn't skipped
    IsMidPictureStale = false;

    u32 captureCnt = Main.NDS.GPU.GPU2D_A.CaptureCnt;
    if (!IsMidActive || !(captureCnt & (1u << 31)) || ((captureCnt >> 29) & 0x3) == 1)
        return;

    RestoreRealScene();
    Main.MarkRenderFrameChanged();
    FramesSinceCapture = 0;
    Total.CaptureAborted++;
    if (Total.Interpolated)
        Total.Interpolated--;
    Total.Skipped[Reason_Capture]++;
}

bool HalfCamera::CanSkipRender() const noexcept
{
    if (IsMidActive || IsAfterMid || IsMidPictureStale)
        return false;
    if (IsPaused)
        return true;

    // a swap on the next VBlank could lock, and its in-between scene starts from this one
    return !IsSwapRhythmSteady(History, LockVBlanks - 1);
}

bool HalfCamera::NeedsRedraw() const noexcept
{
    if (IsMidPictureStale)
        return true;

    u32 captureCnt = Main.NDS.GPU.GPU2D_A.CaptureCnt;
    return IsMidActive && (captureCnt & (1u << 31)) && ((captureCnt >> 29) & 0x3) != 1;
}

void HalfCamera::Redraw(GPU& gpu)
{
    if (IsMidPictureStale)
    {
        // what's left after a load. a renderer switched since has no such picture
        IsMidPictureStale = false;
        Total.LoadRedrawn++;
        Main.MarkRenderFrameChanged();
        if (Main.CurrentRenderer->CanDrawReplayedScene())
            Main.CurrentRenderer->RenderFrame(gpu);
        return;
    }

    RestoreRealScene();
    Main.MarkRenderFrameChanged();
    FramesSinceCapture = 0;
    Total.CaptureRedrawn++;
    if (Total.Interpolated)
        Total.Interpolated--;
    Total.Skipped[Reason_Capture]++;

    Main.CurrentRenderer->RenderFrame(gpu);
}

void HalfCamera::Invalidate()
{
    if (IsMidActive)
    {
        RestoreRealScene();
        Main.MarkRenderFrameChanged();
        // The renderer's output may still be the in-between picture; it is not redrawn here as GL may be unusable.
        IsMidPictureStale = true;
    }

    History = 0;
    HasStart = false;
    NumRecords = 0;
    IsOverflowed = false;
    Scenes[0]->IsValid = false;
    Scenes[1]->IsValid = false;
    NumMovingCurrent = 0;
    NumMovingPrevious = 0;
    // a game that was capturing before may well be again
    FramesSinceCapture = 0;
}

void HalfCamera::SetPaused(bool isPaused)
{
    if (isPaused && !IsPaused)
        Invalidate();
    IsPaused = isPaused;
}

void HalfCamera::GetRealRenderList(const RenderList*& list, u32& numPolygons) const noexcept
{
    if (!IsMidActive)
        return;

    list = &RealList;
    if (numPolygons == MidNumPolygons)
        numPolygons = RealNumPolygons;
}

void HalfCamera::LogScene(const SceneInfo& current, const SceneInfo& previous, Reason reason) const
{
    static const char* const ReasonNames[Reason_Count] = { "mid", "nolock", "render", "cap", "stream", "share", "far", "still", "empty", "full" };

    const SceneInfo::Load* top = current.IsValid ? current.Top() : nullptr;
    if (!top || !top->Is4x3)
    {
        Log(LogLevel::Info, "HALFCAM cam n=%u nocam res=%s\n", SceneNumber, ReasonNames[reason]);
        return;
    }

    float share = current.NumVertices ? top->Vertices * 100.0f / current.NumVertices : 0.0f;
    const SceneInfo::Load* last = previous.IsValid ? previous.Top() : nullptr;
    bool hasDelta = last && last->Is4x3;

    s32 maxRotation = 0;
    float dx = 0, dy = 0, dz = 0;
    if (hasDelta)
    {
        for (u32 i = 0; i < 9; i++)
            maxRotation = std::max(maxRotation, std::abs(top->Words[i] - last->Words[i]));
        dx = (top->Words[9] - last->Words[9]) / 4096.0f;
        dy = (top->Words[10] - last->Words[10]) / 4096.0f;
        dz = (top->Words[11] - last->Words[11]) / 4096.0f;
    }

    Log(LogLevel::Info, "HALFCAM cam n=%u t=%.3f,%.3f,%.3f dt=%.3f,%.3f,%.3f drot=%d delta=%d hash=%08X share=%.1f res=%s\n",
        SceneNumber, top->Words[9] / 4096.0f, top->Words[10] / 4096.0f, top->Words[11] / 4096.0f, dx, dy, dz, maxRotation, hasDelta ? 1 : 0,
        (u32)top->Hash, share, ReasonNames[reason]);
}

// Mode 5: one line per in-between scene with anything moving, to fit the log budgets.
void HalfCamera::LogPairs(const SceneInfo& current, const SceneInfo& previous) const
{
    if (NumMovingCurrent == 0 && NumMovingPrevious == 0)
        return;

    char line[512];
    int length = snprintf(line, sizeof(line), "n=%u m=%u/%u", SceneNumber, NumMovingCurrent, NumMovingPrevious);

#define HALFCAM_ADD(...) \
    do { if (length >= 0 && (size_t)length < sizeof(line)) length += snprintf(line + length, sizeof(line) - length, __VA_ARGS__); } while (0)

    constexpr u32 MaxTraceCurrent = 8;
    constexpr u32 MaxTracePrevious = 4;
    for (u32 i = 0; i < std::min(NumMovingCurrent, MaxTraceCurrent); i++)
    {
        const SceneInfo::Batch& b = current.Batches[MovingCurrent[i]];
        s32 partner = PartnerCurrent[i];
        HALFCAM_ADD(" v%ug%u@%.2f,%.2f,%.2f", b.Vertices, b.ReadbackLoads, b.Words[9] / 4096.0, b.Words[10] / 4096.0, b.Words[11] / 4096.0);
        if (partner >= 0)
        {
            const SceneInfo::Batch& a = previous.Batches[MovingPrevious[partner]];
            s64 distance = 0;
            for (u32 j = 9; j < 12; j++)
                distance = std::max(distance, WordDistance(a.Words[j], b.Words[j]));
            HALFCAM_ADD(":%c%d,d%.2f", "api"[PartnerTier[i]], partner, distance / 4096.0);
        }
        else
            HALFCAM_ADD(":%s", PartnerTooFar[i] ? "far" : "none");
    }
    if (NumMovingCurrent > MaxTraceCurrent)
        HALFCAM_ADD(" +%u", NumMovingCurrent - MaxTraceCurrent);

    HALFCAM_ADD(" |");
    u32 shown = 0, vanished = 0;
    for (u32 k = 0; k < NumMovingPrevious; k++)
    {
        if (IsPartnerUsed[k])
            continue;
        vanished++;
        if (shown < MaxTracePrevious)
        {
            const SceneInfo::Batch& a = previous.Batches[MovingPrevious[k]];
            HALFCAM_ADD(" %uv%ug%u@%.2f,%.2f,%.2f", k, a.Vertices, a.ReadbackLoads, a.Words[9] / 4096.0, a.Words[10] / 4096.0, a.Words[11] / 4096.0);
            shown++;
        }
    }
    if (vanished > shown)
        HALFCAM_ADD(" +%u", vanished - shown);

#undef HALFCAM_ADD

    Log(LogLevel::Info, "HALFCAM pair %s\n", line);
}

void HalfCamera::LogSecond(Clock::time_point now)
{
    double replayDiv = Total.Replays ? Total.Replays : 1;
    double sceneDiv = Total.Scenes ? Total.Scenes : 1;
    double share = Total.Vertices ? Total.TopVertices * 100.0 / Total.Vertices : 0.0;

    Log(LogLevel::Info, "HALFCAM sec mode=%d vb=%u scenes=%u interp=%u nolock=%u render=%u cap=%u capab=%u capre=%u loadre=%u stream=%u recovf=%u share=%u far=%u still=%u empty=%u full=%u "
        "sharepct=%.1f minshare=%.1f near=%u nearstatic=%u paired=%u unpaired=%u pairrot=%u batchovf=%u anaus=%.0f replayus=%.0f maxus=%.0f subv=%.0f poly=%.0f\n",
        Mode, Total.VBlanks, Total.Scenes, Total.Interpolated,
        Total.Skipped[Reason_NotLocked], Total.Skipped[Reason_Renderer], Total.Skipped[Reason_Capture], Total.CaptureAborted, Total.CaptureRedrawn, Total.LoadRedrawn,
        Total.Skipped[Reason_Stream], Total.RecordOverflows, Total.Skipped[Reason_Share], Total.Skipped[Reason_Far], Total.Skipped[Reason_Still],
        Total.Skipped[Reason_Empty], Total.Skipped[Reason_Full],
        share, (double)Total.MinShare, Total.NearLoads, Total.NearStatic, Total.Paired, Total.Unpaired, Total.PairRotation, Total.BatchOverflows,
        Total.AnalysisNs / sceneDiv / 1000.0, Total.ReplayNs / replayDiv / 1000.0, Total.MaxReplayNs / 1000.0,
        Total.ReplayVertices / replayDiv, Total.ReplayPolygons / replayDiv);

    if (Mode >= 3)
    {
        Log(LogLevel::Info, "HALFCAM diag dom=%u/%llu same=%u/%u chg=%u/%u noload=%u pair=%u/%u unp=%u/%u pairid=%u pairpos=%u pairfar=%u pairmax=%.3f "
            "bb=%u bbcam=%u bbstill=%u bbother=%u bbfix=%u bbmax=%.3f bbunp=%u bbrej=%u bbflush=%u bbovf=%u\n",
            Total.TopGroups, (unsigned long long)Total.TopVertices, Total.SameLoadGroups, Total.SameLoadVertices, Total.ChangedLoadGroups, Total.ChangedLoadVertices,
            Total.NoLoadVerticesTotal, Total.Paired, Total.PairedVertices, Total.Unpaired, Total.UnpairedVertices,
            Total.PairedByIdentity, Total.PairedByPosition, Total.PairTooFar, Total.PairMaxDistance / 4096.0,
            Total.ReadbackLoads, Total.ReadbackWithCamera, Total.ReadbackStill, Total.ReadbackOther, Total.ReadbackFixed, Total.ReadbackMaxDistance / 4096.0,
            Total.ReadbackUnpaired, Total.ReadbackRejected, Total.ReadbackFlushPath, Total.ReadbackOverflows);
    }

    Total = {};
    Total.MinShare = 100.0f;
    LastLog = Clock::now();
}

}
