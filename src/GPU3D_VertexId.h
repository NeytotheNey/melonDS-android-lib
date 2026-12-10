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

#ifndef GPU3D_VERTEXID_H
#define GPU3D_VERTEXID_H

#include <array>
#include <chrono>

#include "types.h"

namespace melonDS
{
class GPU3D;
struct Polygon;

class VertexIdLogger
{
public:
    // [mode] 1 for the line per second, 2 for the line per scene as well
    explicit VertexIdLogger(int mode);

    [[nodiscard]] int GetMode() const noexcept { return Mode; }

    // before the command runs, so the stack pointer is still the old one. ignores other commands
    void OnMatrixCommand(u32 command, const u32* params, const GPU3D& gpu);
    // when a vertex is submitted, before the polygon it may complete
    void OnVertex(const GPU3D& gpu);
    // when a polygon is added to CurPolygonRAM at [index]
    void OnPolygon(u32 index, const GPU3D& gpu);
    // when a polygon doesn't fit in the polygon or vertex RAM
    void OnPolygonRejected();
    void OnBoxTest(bool passed);
    void OnVBlank();
    // just before the polygon RAM banks swap
    void OnSwap(const GPU3D& gpu);
    // after a reset or a state load: the scene in progress can't be trusted
    void Invalidate();

private:
    using Clock = std::chrono::steady_clock;

    // A scene can submit more than the 6144 vertex RAM holds, as culled polygons take none and strips share them.
    static constexpr u32 MaxVertices = 32768;
    // WideMelon's wide list (PolygonRAMSize in GPU3D_HalfCamera.h, which comes after this)
    static constexpr u32 MaxPolygons = 4096;
    static constexpr u32 NumMatrixStackEntries = 32;

    // open addressing, cleared in constant time. the sizes below keep them at most half full
    template <u32 Bits>
    struct HashSlots
    {
        struct Slot
        {
            u64 Key;
            u32 Value;
            u32 Generation;
        };

        std::array<Slot, 1u << Bits> Slots {};
        u32 Generation = 1;
        u32 Count = 0;

        void Clear() noexcept
        {
            Generation++;
            Count = 0;
        }

        [[nodiscard]] static u32 IndexOf(u64 key) noexcept
        {
            return (u32)((key * 0x9E3779B97F4A7C15ULL) >> (64 - Bits));
        }

        [[nodiscard]] const Slot* Find(u64 key) const noexcept
        {
            u32 index = IndexOf(key);
            while (Slots[index].Generation == Generation)
            {
                if (Slots[index].Key == key)
                    return &Slots[index];
                index = (index + 1) & ((1u << Bits) - 1);
            }
            return nullptr;
        }

        Slot& FindOrAdd(u64 key, bool& isNew) noexcept
        {
            u32 index = IndexOf(key);
            while (Slots[index].Generation == Generation)
            {
                if (Slots[index].Key == key)
                {
                    isNew = false;
                    return Slots[index];
                }
                index = (index + 1) & ((1u << Bits) - 1);
            }

            Slot& slot = Slots[index];
            slot.Key = key;
            slot.Value = 0;
            slot.Generation = Generation;
            Count++;
            isNew = true;
            return slot;
        }
    };

    using VertexSlots = HashSlots<16>;
    using PolygonSlots = HashSlots<13>;

    // what the position matrix is made of, with a copy per matrix stack entry
    struct MatrixId
    {
        u64 Placement;
        u64 Load;
        u32 LoadScene;
    };

    struct VertexRecord
    {
        u64 Placement;
        u64 Hash;
        u64 Load;
        bool HasLoad;
    };

    struct PolygonSource
    {
        u32 End; // the side table index after its last submitted vertex
        u32 NumVertices;
    };

    struct PolygonRecord
    {
        u64 Signature;
        u64 Key; // 0 if it has none
        s32 X, Y;
        u16 ClipMask;
        u16 NumVertices;
    };

    struct CellEntry
    {
        u64 Key;
        u32 Index;
    };

    // u32s only, added up as an array for the line per second
    struct SceneCounts
    {
        u32 Submitted, Attempted, Polygons, RamRejected, ClippedPolygons, ClippedVertices, RamVertices, Overflow, Unmapped;
        u32 Matched, MatchedByOccurrence, MatchedOtherLoad, UnmatchedNew, UnmatchedOld, Duplicates;
        u32 Agree, AgreeNone, Wrong, SignatureOnly, KeyOnly, ClipDifferent;
        u32 PolygonsCompared, PolygonsMatched, PolygonsOldOnly;
        u32 Cameras, DominantVertices, IdentityVertices, NoLoad, UnknownVertices, LoadsEarly, LoadsLate, Identity;
        u32 Placements, PlacementsNew, PlacementsGone, BoxTests, BoxPassed;
    };

    template <typename Body>
    void Sampled(Body&& body);

    void AnalyzeScene(const GPU3D& gpu);
    void AnalyzeVertices();
    void AnalyzePolygons(const GPU3D& gpu);
    void CompareWithSignatures();
    void EstimateShift(const PolygonRecord* oldScene, u32 numOld, const PolygonRecord* newScene, u32 numNew, s32& shiftX, s32& shiftY) const;
    s32 FindBeyondWindow(const PolygonRecord* oldScene, const PolygonRecord& polygon, u32 start, u32 numOld, s32 shiftX, s32 shiftY);
    void LogScene(bool isPair);
    void LogSecond(Clock::time_point now);

    int Mode;

    bool IsSceneValid = false;
    u32 SceneNumber = 1;
    u32 VBlanksInScene = 0;

    MatrixId Matrix;
    std::array<MatrixId, NumMatrixStackEntries> MatrixStack;

    u32 NumRecords = 0;
    std::array<VertexRecord, MaxVertices> Records {};
    std::array<PolygonSource, MaxPolygons> PolygonSources {};
    std::array<u64, MaxVertices> VertexKeys {};

    // the scene being built and the previous one, by [Bank] and [Bank ^ 1]
    u32 Bank = 0;
    bool HasPrevious = false;
    std::array<VertexSlots, 2> KeySets {};
    std::array<VertexSlots, 2> PlacementSets {};
    std::array<PolygonSlots, 2> PolygonKeySets {};
    std::array<std::array<PolygonRecord, MaxPolygons>, 2> PolygonRecords {};
    std::array<u32, 2> NumPolygonRecords {};

    VertexSlots PairCounts {};
    // the record of each pair's occurrence 0, by the index of its slot in PairCounts
    std::array<u32, 1u << 16> PairFirstRecords {};
    VertexSlots LoadCounts {};

    std::array<CellEntry, MaxPolygons> OldCells {};
    bool IsOldCellsValid = false;

    SceneCounts Scene {};
    u64 DominantLoad = 0, PreviousDominantLoad = 0;
    u64 OrderHash = 0, PreviousOrderHash = 0;
    u32 PreviousLoadsEarly = 0, PreviousLoadsLate = 0;
    u64 ProjectionLoadHash = 0, PreviousProjectionLoadHash = 0;
    u64 ProjectionMultHash = 0, PreviousProjectionMultHash = 0;

    SceneCounts Total {};
    u32 TotalScenes = 0, TotalPairs = 0, TotalDropped = 0, TotalVBlanks = 0;
    u32 TotalDominantChanged = 0, TotalOrderChanged = 0, TotalReordered = 0, TotalSplitChanged = 0;
    u32 TotalProjectionLoadChanged = 0, TotalProjectionMultChanged = 0;

    Clock::time_point LastLog;
    s64 TimedNs = 0;
    u32 HookCalls = 0;
    u32 SampledCalls = 0;
    s64 SampledNs = 0;
};

}

#endif
