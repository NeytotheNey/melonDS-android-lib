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

#ifndef GPU3D_OPENGLTEXHEAP_H
#define GPU3D_OPENGLTEXHEAP_H

#include <memory>
#include <vector>
#include "types.h"

namespace melonDS
{

// Count of changed 512-byte texture VRAM chunks below each chunk, so a range check is one subtraction.
template <u32 Chunks>
struct DirtyPrefix
{
    static constexpr u32 NumChunks = Chunks;
    u16 Before[NumChunks + 1];

    template <class Bits>
    void Build(const Bits& dirty)
    {
        Before[0] = 0;
        for (u32 c = 0; c < NumChunks; c++)
            Before[c + 1] = Before[c] + (dirty[c] ? 1 : 0);
    }
    u32 Count() const { return Before[NumChunks]; }
    bool Changed(u32 first, u32 last) const { return first <= last && Before[last + 1] != Before[first]; }
};
using TexDirtyPrefix = DirtyPrefix<512*1024 / 512>;
// one chunk is 256 palette entries, one TexPalLinear row
using TexPalDirtyPrefix = DirtyPrefix<96*1024 / 512>;

class GLTexHeap
{
public:
    // Where decoded records go: a rectangle x, y, w, h of the heap texture, w x h 4-byte records.
    struct UploadSink
    {
        virtual void Upload(u32 x, u32 y, u32 w, u32 h, const u8* data) = 0;
        // The same rectangle of the color plane, as w x h RGB5_A1 palette words.
        virtual void UploadColor(u32 x, u32 y, u32 w, u32 h, const u16* data) = 0;
    };

    // what Use did with a polygon's texture: served from the heap (the first four), or why not
    enum Result
    {
        Hit,        // already decoded and current
        Kept,       // VRAM under it changed, but its bytes hash the same
        Decoded,    // decoded now (new, or after an eviction or a volatile spell)
        Redecoded,  // its bytes changed and it was decoded again into its block
        NumServed,
        FallRange = NumServed, // reads past TexMem or the palette's 48 rows (by TexParam)
        FallPalette, // a 4x4 block's palette reaches past the 48 rows (by its data, retried when it changes)
        FallVolatile, // changed too often lately (GPU::GLTexCache 8 and 2 turn the rule off)
        FallBudget, // this frame's decode budget is spent
        FallFull,   // no room in the heap or the entry table, even after evicting
        NumResults
    };

    // GPU::GLTexCache 128: what a served polygon's color plane is (Use's plane)
    enum Plane
    {
        PlaneNone,     // no plane for this format (4x4, direct) or without 128
        PlaneOk,       // its block's color plane holds this frame's palette words
        PlaneVolatile, // its palette changed too often lately: records only for a while (4b)
        PlaneBudget,   // its palette changed and this frame's budget is spent: records only for now
    };

    // mode is GPU::GLTexCache's value; rows is the heap's 1024-texel row count; drops everything.
    void Configure(int mode, u32 rows, const u16* palette);
    void Clear();
    // at the start of every frame AssignTexCache runs
    void BeginFrame();
    // Returns the polygon texture's block offset (for fPolygonAttr.y) when served, and its color plane.
    Result Use(const u8* vram, u32 texparam, u32 texpal, UploadSink& sink, u32& offset, Plane& plane);
    // Texture VRAM changed in these chunks; what was decoded from them is checked at its next use.
    void Invalidate(const TexDirtyPrefix& dirty);
    // Palette RAM changed in these chunks; affected color planes rehash their palette words at next use.
    void InvalidatePalette(const TexPalDirtyPrefix& dirty);

    // Whether a format gets a color plane (I2, I4, I8, A3I5, A5I3); 4x4 and direct are records only.
    bool ColorPlane() const { return (Mode & 128) != 0; }
    static bool ColorFormat(u32 format) { return format == 1 || format == 2 || format == 3 || format == 4 || format == 6; }

    int NumEntries() const { return (int)Entries.size(); }
    u32 UsedTexels() const { return Used; }
    // the entries in a palette-volatile spell now (debug stats)
    int NumPalVolatile() const;

    // Counted always; the ns timings are only measured in debug builds while stats run.
    struct Counters
    {
        u64 Texels = 0, Uploads = 0, UploadBytes = 0, HashBytes = 0;
        u64 Evictions = 0, Volatiles = 0, Removed = 0;
        s64 DecodeNs = 0, UploadNs = 0, HashNs = 0;
        // Palette rehashes, color plane re-resolves and palette-volatile entries.
        u64 PalRehashes = 0, PalKept = 0, Resolves = 0, ResolveTexels = 0, PalVolatiles = 0;
    };
    Counters Sec;
    bool Timing = false;

    static constexpr u32 DefaultBudget = 256*1024; // decoded texels per frame
    static constexpr u32 TinyBudget = 4*1024;      // GPU::GLTexCache 4
    static constexpr u32 TinyRows = 128;           // GPU::GLTexCache 4's heap, 128K texels
    static constexpr u32 StagingTexels = 64*1024;  // decoded and uploaded in strips of this many

private:
    enum State : u8
    {
        Valid,          // its block holds what VRAM decodes to now
        Stale,          // VRAM under it changed: hash it at the next use
        Changed,        // its bytes did change: decode again into its block
        Pending,        // no block: allocate and decode at the next use
        Uncacheable,    // FallRange, for good
        UncacheablePal, // FallPalette, until VRAM under it changes
        Volatile,       // FallVolatile until VolatileUntil, no block
    };

    struct Entry
    {
        u64 Key;
        u32 TexParam, TexPal;
        u32 Offset;
        u32 LastUsed;
        u32 VolatileUntil;
        u64 SrcHash;
        // Bytes the decode reads, first to last inclusive (Lo1 > Hi1 for none): texels and 4x4 slot 1 indices.
        u32 Lo0, Hi0, Lo1, Hi1;
        u16 First0, Last0, First1, Last1;
        u16 Slot;    // its Index slot
        u8 Order;    // log2 of its texel count
        u8 State;
        u8 History;  // the last 8 frames it was used in, bit set where its bytes had changed
        bool HasBlock;
        // Color plane state: valid, stale after a palette change, or volatile (records only until PalVolatileUntil).
        bool PlaneValid, PalStale, PalVolatile;
        u8 PalHistory;
        u16 PalLo, PalHi;
        u8 PalFirst, PalLast;
        u32 PalVolatileUntil;
        u64 PalHash;
    };

    // the entries, in no order, and an open-addressed index by key (-1 empty, half full at most)
    static constexpr int MaxEntries = 4096;
    static constexpr int IndexSlots = 8192;
    std::vector<Entry> Entries;
    s16 Index[IndexSlots];

    // Buddy allocator: power-of-two blocks from 64 texels to 1M; Free[k] has a bit per free block of order k.
    static constexpr u32 MinOrder = 6, MaxOrder = 20;
    std::vector<u64> Free[MaxOrder + 1];
    u32 FreeCount[MaxOrder + 1] {};
    u32 TopOrder = 0;
    u32 Used = 0;
    // Smallest order that failed to allocate this frame even after eviction, so later polygons skip it.
    u32 FullOrder = MaxOrder + 1;

    int Mode = 0;
    u32 Rows = 0;
    const u16* Palette = nullptr;
    u32 Frame = 0;
    u32 BudgetUsed = 0;
    std::unique_ptr<u8[]> Staging;
    std::unique_ptr<u16[]> StagingColor; // GPU::GLTexCache 128

    static u32 HashSlot(u64 key) { return (u32)((key * 0x9E3779B97F4A7C15ull) >> 51); } // IndexSlots = 8192
    void RemoveEntry(int e);
    bool MakeRoomForEntry();
    bool AllocBlock(u32 order, u32& offset);
    void FreeBlock(u32 offset, u32 order);
    bool Evict(u32 order, u32& offset);
    void DropBlock(Entry& e);
    u64 HashSource(const u8* vram, const Entry& e);
    u64 HashPalette(const Entry& e);
    void Decode(const u8* vram, Entry& e, UploadSink& sink, bool records, bool color);
    Plane UsePlane(const u8* vram, Entry& e, UploadSink& sink, bool limits);
};

class GLTexHashes
{
public:
    // Hash of a polygon's texture, from the flat texture and palette VRAM (512 KB and 128 KB).
    u32 Hash(const u8* texVram, const u8* palVram, u32 texparam, u32 texpal);
    // Texture or palette VRAM changed in these chunks; what was hashed from them is rehashed at next use.
    void Invalidate(const TexDirtyPrefix* tex, const TexPalDirtyPrefix* pal);
    void Clear();

    // the table's room: past it everything is dropped and hashed again, which a frame needs more distinct textures than this for
    static constexpr int MaxEntries = 2048;

private:
    static constexpr int IndexSlots = 4096;
    struct Entry
    {
        u64 Key;
        u32 Hash;
        // 512-byte chunks hashed, first to last inclusive: texels, 4x4 slot 1 indices, palette.
        u16 First0, Last0, First1, Last1, PalFirst, PalLast;
        bool Stale;
    };
    std::vector<Entry> Entries;
    std::vector<s16> Index;

    static u32 HashSlot(u64 key) { return (u32)((key * 0x9E3779B97F4A7C15ull) >> 52); } // IndexSlots = 4096
    static void Compute(const u8* texVram, const u8* palVram, u32 texparam, u32 texpal, Entry& e);
};

}

#endif
