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

// The compute renderer's work buffers: their sizes, the tile memory and X span allocations, growth, the rooms and Warm

#include "GPU3D_Compute.h"

#include <algorithm>
#include <cstdint>

#include "Platform.h"
#include "OpenGLSupport.h"

#include "GPU3D_Compute_Internal.h"

namespace melonDS
{

ComputeWorkRooms::Key ComputeRenderer::RoomKey() const noexcept
{
    // the margin in the width's upper bits, so a target without one has the key it always had
    return { RoomGameCode, RoomHeaderCRC, (u32)ScaleFactor, (u32)TileSize, (u32)TileLayers, (u32)TargetWidth | ((u32)TargetMargin << 16),
        (u32)MaxWorkTiles, (u32)YSpanIndices.size() };
}

// Tile memory layouts for ComputeOpt bits 7 and 8: three layers, PackAttr, or OneTileBuffer when it fits a storage block.
int ComputeRenderer::TileLayersFor(int optMask) const noexcept
{
    if (!(optMask & ComputeOpt_PackAttr))
        return tilememoryLayer_Num;

    s64 oneBuffer = (s64)MaxWorkTiles * TileSize * TileSize * 8;
    bool fits = oneBuffer <= INT32_MAX && (MaxBufferSize <= 0 || oneBuffer <= MaxBufferSize);
    return ((optMask & ComputeOpt_OneTileBuffer) && fits) ? 1 : 2;
}

// glBufferData for the growing work buffers; drain GL errors first and check GL_BUFFER_SIZE after OUT_OF_MEMORY.
static bool WorkBufferData(GLenum target, GLsizeiptr size, const char* what)
{
    // a lost context can keep returning errors, so this stops somewhere
    for (int i = 0; i < 16; i++)
    {
        GLenum old = glGetError();
        if (old == GL_NO_ERROR)
            break;
#ifdef MELONADE_DEBUG_TOOLS
        Platform::Log(Platform::LogLevel::Warn, "COMPGLERR 0x%04x before the %s allocation\n", old, what);
#endif
    }

    glBufferData(target, size, nullptr, GL_DYNAMIC_DRAW);
    GLenum err = glGetError();
    GLint64 real = -1;
    glGetBufferParameteri64v(target, GL_BUFFER_SIZE, &real);
    if (err == GL_NO_ERROR && real == (GLint64)size)
        return true;

#ifdef MELONADE_DEBUG_TOOLS
    Platform::Log(Platform::LogLevel::Warn, "COMPGROW %s failed: %lld bytes, buffer has %lld, error 0x%04x\n",
        what, (long long)size, (long long)real, err);
#else
    // the 1st, 2nd, 4th, 8th... failure, which the backoff in GrowWorkBuffers spaces out anyway
    static u32 failures = 0;
    failures++;
    if ((failures & (failures - 1)) == 0)
        Platform::Log(Platform::LogLevel::Warn, "Compute renderer: no GPU memory for the %s (%lld bytes), 3D frames that need it are skipped (%u failures)\n",
            what, (long long)size, failures);
#endif
    return false;
}

// Give the tile layers and X span buffers 4 bytes, which frees their storage on Adreno, until allocated.
void ComputeRenderer::ShrinkWorkBuffers() noexcept
{
    ShrinkTileMemory();
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, XSpanSetupMemory);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_TEXTURE_BUFFER, YSpanIndicesTextureMemory);
    glBufferData(GL_TEXTURE_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
    // SporkGL's row ranges (GPU::SporkRowBin) go with the X spans
    if (SporkRowBinBuffer)
    {
        glBindBuffer(GL_TEXTURE_BUFFER, SporkRowBinBuffer);
        glBufferData(GL_TEXTURE_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
    }
    XSpanRoom = 0;
}

void ComputeRenderer::ShrinkTileMemory() noexcept
{
    for (int i = 0; i < TileLayersAlloc; i++)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, TileMemory[i]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
    }
    TileLayersAlloc = 0;
    WorkTileRoom = 0;
}

ComputeRenderer::ComputeWorkSizes ComputeRenderer::ComputeWorkBytes() const noexcept
{
    const s64 tiles = (s64)TilesPerLine*TileLines;
    ComputeWorkSizes sizes;
    // DepthBlend's 6 words a pixel (ResultValue)
    sizes.FinalTile = (s64)4*3*2*ScreenWidth*ScreenHeight;
    sizes.BinResult = sizeof(BinResultHeader)
        + tiles*CoarseBinStride*4 // BinnedMaskCoarse
        + tiles*BinStride*4 // BinnedMask
        + tiles*BinStride*4; // WorkOffsets
    // the unsorted and the sorted ones, a uvec2 each
    sizes.WorkDesc = (s64)MaxWorkTiles*2*4*2;
    return sizes;
}

// Allocate the final tile memory, bin results and work descriptions that are too small.
bool ComputeRenderer::AllocComputeBuffers()
{
    const ComputeWorkSizes sizes = ComputeWorkBytes();
    auto data = [this](GLuint buffer, s64 size, s64& room, const char* what)
    {
        if (room >= size)
            return true;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        room = 0;
        if (!WorkBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)size, what))
            return false;
        room = size;
        WarmBuffers.push_back(buffer);
        return true;
    };
    bool ok = data(FinalTileMemory, sizes.FinalTile, ComputeWorkRoom.FinalTile, "final tile memory");
    ok = data(BinResultMemory, sizes.BinResult, ComputeWorkRoom.BinResult, "bin results") && ok;
    ok = data(WorkDescMemory, sizes.WorkDesc, ComputeWorkRoom.WorkDesc, "work descriptions") && ok;
    return ok;
}

// Tile memory at the starting room: the remembered one when bigger and allocated, else 6 work tiles a tile. One with that room stays.
void ComputeRenderer::AllocStartTileMemory()
{
    const int startTiles = TilesPerLine*TileLines*6;
    const int wantedTiles = std::max(startTiles, std::min(RememberedWorkTiles, MaxWorkTiles));
    if (WorkTileRoom >= wantedTiles)
        return;
    // the old storage first, so it isn't there twice
    ShrinkTileMemory();
    if (wantedTiles == startTiles || !AllocTileMemory(wantedTiles))
        AllocTileMemory(startTiles);
    if (WorkTileRoom > 0)
        WarmBuffers.insert(WarmBuffers.end(), TileMemory, TileMemory + TileLayers);
}

// First Compute render after SporkGL or a failed allocation: allocate the work buffers as ResizeTargets would; retry later on failure.
void ComputeRenderer::AllocComputeWork()
{
    ComputeWorkAlloc = AllocComputeBuffers();
    if (WorkTileRoom == 0 && !FuseSkipsTileMemory())
        AllocStartTileMemory();
    else if (WorkTileRoom == 0)
        StubTileMemory();
    AllocRetryWait = ComputeWorkAlloc ? 0 : std::clamp(AllocRetryWait * 2, 16, 512);
    AllocRetryIn = AllocRetryWait;
}

// Give the work buffers 4 bytes to free their storage on Adreno, the tile memory first.
void ComputeRenderer::FreeComputeWork() noexcept
{
    ShrinkTileMemory();
    for (GLuint buffer : { FinalTileMemory, BinResultMemory, WorkDescMemory })
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
    }
    ComputeWorkRoom = {};
    ComputeWorkAlloc = false;
}

// Tile memory layers sized for this many work tiles; unused layers get no storage and old ones are shrunk.
bool ComputeRenderer::AllocTileMemory(int workTiles)
{
    WorkTileRoom = workTiles;
    for (int i = TileLayers; i < TileLayersAlloc; i++)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, TileMemory[i]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
    }
    TileLayersAlloc = TileLayers;

    GLsizeiptr size = (GLsizeiptr)TileLayerBytes(workTiles);
    for (int i = 0; i < TileLayers; i++)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, TileMemory[i]);
        if (!WorkBufferData(GL_SHADER_STORAGE_BUFFER, size, "tile memory"))
        {
            WorkTileRoom = 0;
            return false;
        }
    }
    return true;
}

// X spans and the setup indices they come from, one each per span; the room is 0 if either fails.
bool ComputeRenderer::AllocXSpans(int spans)
{
    XSpanRoom = spans;
    glBindBuffer(GL_TEXTURE_BUFFER, YSpanIndicesTextureMemory);
    bool ok = WorkBufferData(GL_TEXTURE_BUFFER, (GLsizeiptr)spans*2*4, "setup indices");

    if (ok)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, XSpanSetupMemory);
        ok = WorkBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)sizeof(SpanSetupX)*spans, "x spans");
    }
    // SporkGL's row ranges, a word per span, made only with the path on.
    if (ok && SporkRowBinBuffer)
    {
        glBindBuffer(GL_TEXTURE_BUFFER, SporkRowBinBuffer);
        ok = WorkBufferData(GL_TEXTURE_BUFFER, (GLsizeiptr)spans*4, "row bins");
        glBindTexture(GL_TEXTURE_BUFFER, SporkRowBinTex);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_R32UI, SporkRowBinBuffer);
    }

    glBindTexture(GL_TEXTURE_BUFFER, YSpanIndicesTexture);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA16UI, YSpanIndicesTextureMemory);
    if (!ok)
        XSpanRoom = 0;
    return ok;
}

void ComputeRenderer::GrowWorkBuffers(u32 workTiles, u32 spans)
{
    auto roomFor = [](u32 need, int step, int max, bool headroom)
    {
        s64 room = (s64)need + (headroom ? need / 4 : 0);
        room = (room + step - 1) / step * step;
        return (int)std::min(room, (s64)max);
    };
    auto grow = [this](bool (ComputeRenderer::*alloc)(int), int oldRoom, int room, int exact)
    {
        if ((this->*alloc)(room))
            return true;
        if (exact < room && (this->*alloc)(exact))
            return true;
        if (oldRoom > 0)
            (this->*alloc)(oldRoom);
        return false;
    };

    // binning stops at MaxWorkTiles, the most there is room for
    u32 workNeed = std::min(workTiles, (u32)MaxWorkTiles);
    int maxSpans = (int)YSpanIndices.size();
    spans = std::min(spans, (u32)maxSpans);
    if (workNeed <= (u32)WorkTileRoom && spans <= (u32)XSpanRoom)
        return;
    if (GrowRetryIn > 0)
    {
        GrowRetryIn--;
        return;
    }

    bool failed = false;
    // The rooms made here, 0 for none, as the storage kept from bigger targets has room these didn't need.
    int grownTiles = 0, grownSpans = 0;
    if (workNeed > (u32)WorkTileRoom)
    {
        // a step is a layer: one work tile for every tile
        int step = TilesPerLine*TileLines;
        int room = roomFor(workNeed, step, MaxWorkTiles, true);
        int oldRoom = WorkTileRoom;
        [[maybe_unused]] s64 start = SteadyNowNs();
        failed |= !grow(&ComputeRenderer::AllocTileMemory, oldRoom, room, roomFor(workNeed, step, MaxWorkTiles, false));
        if (WorkTileRoom > oldRoom)
            grownTiles = WorkTileRoom;
        // Wall-clock time of the allocation calls, then the new storage is written once (ComputeWarm).
        [[maybe_unused]] double allocMs = (SteadyNowNs() - start) / 1e6;
        [[maybe_unused]] double touchMs = -1;
        u64 touchBytes = 0;
        if (WarmEnabled && WorkTileRoom > oldRoom)
            touchMs = TouchBuffers({ TileMemory[0], TileMemory[1], TileMemory[2] }, touchBytes);
#ifdef MELONADE_DEBUG_TOOLS
        Platform::Log(Platform::LogLevel::Info, "COMPGROW worktiles %d->%d of %d bound=%u scale=%d tile=%d ms=%.1f touch=%.1f bytes=%llu\n",
            oldRoom, room, MaxWorkTiles, workTiles, ScaleFactor, TileSize, allocMs, touchMs, (unsigned long long)touchBytes);
        if (WorkTileRoom != room)
            Platform::Log(Platform::LogLevel::Warn, "COMPGROW worktiles wanted %d, has %d (was %d)\n",
                room, WorkTileRoom, oldRoom);
#endif
    }

    if (spans > (u32)XSpanRoom)
    {
        // a 64th of the most, a multiple of 32
        int step = maxSpans / 64;
        int room = roomFor(spans, step, maxSpans, true);
        int oldRoom = XSpanRoom;
        [[maybe_unused]] s64 start = SteadyNowNs();
        failed |= !grow(&ComputeRenderer::AllocXSpans, oldRoom, room, roomFor(spans, step, maxSpans, false));
        if (XSpanRoom > oldRoom)
            grownSpans = XSpanRoom;
        [[maybe_unused]] double allocMs = (SteadyNowNs() - start) / 1e6;
        [[maybe_unused]] double touchMs = -1;
        u64 touchBytes = 0;
        if (WarmEnabled && XSpanRoom > oldRoom)
            touchMs = TouchBuffers({ XSpanSetupMemory, YSpanIndicesTextureMemory }, touchBytes);
#ifdef MELONADE_DEBUG_TOOLS
        Platform::Log(Platform::LogLevel::Info, "COMPGROW xspans %d->%d of %d need=%u scale=%d ms=%.1f touch=%.1f bytes=%llu\n",
            oldRoom, room, maxSpans, spans, ScaleFactor, allocMs, touchMs, (unsigned long long)touchBytes);
        if (XSpanRoom != room)
            Platform::Log(Platform::LogLevel::Warn, "COMPGROW xspans wanted %d, has %d (was %d)\n",
                room, XSpanRoom, oldRoom);
#endif
    }

    // from 16 grows (a quarter second while every frame tries) up to 512
    GrowRetryWait = failed ? std::clamp(GrowRetryWait * 2, 16, 512) : 0;
    GrowRetryIn = GrowRetryWait;

    // Remember the rooms that were allocated so the next start of this game begins there.
    if (UseRooms && !RoomsKeyChanged)
    {
        ComputeWorkRooms::Remember(RoomKey(), grownTiles, grownSpans);
        // and AllocComputeWork starts at it too, as Remember keeps the bigger room
        RememberedWorkTiles = std::max(RememberedWorkTiles, grownTiles);
    }
}

// A program that writes 0 to every word of binding 0; compiled once per renderer, not one of the 33.
bool ComputeRenderer::WarmZeroReady(OpenGL::ShaderCacheStats* cache)
{
    if (ShaderWarmZero == 0 && !WarmZeroFailed)
    {
        static const char* const source = R"(#version 320 es
layout (local_size_x = 64) in;
layout (std430, binding = 0) writeonly buffer ZeroBuffer
{
    uint Words[];
};
layout (location = 0) uniform uint WordCount;
void main()
{
    uint i = (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 64u + gl_LocalInvocationIndex;
    if (i < WordCount)
        Words[i] = 0u;
}
)";
        WarmZeroFailed = !OpenGL::CompileComputeProgram(ShaderWarmZero, source, "WarmZero", cache);
        static bool warned = false;
        if (WarmZeroFailed && !warned)
        {
            warned = true;
            Platform::Log(Platform::LogLevel::Warn, "Compute renderer: the zero program didn't compile, so the work buffers aren't written ahead of the first renders\n");
        }
    }
    return ShaderWarmZero != 0;
}

// Queue the zero program over a buffer's storage and return its size, or 0 if none or over a storage block.
u64 ComputeRenderer::ZeroBuffer(GLuint buffer) noexcept
{
    if (buffer == 0)
        return 0;
    GLint64 size = 0;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    glGetBufferParameteri64v(GL_SHADER_STORAGE_BUFFER, GL_BUFFER_SIZE, &size);
    if (size < 4 || (MaxBufferSize > 0 && size > MaxBufferSize))
        return 0;
    u64 groups = ((u64)size / 4 + 63) / 64;
    u64 x = std::min<u64>(groups, 65535);
    u64 y = (groups + x - 1) / x;
    if (y > 65535)
        return 0;
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);
    // the last row of groups goes past the end, so the program stops at the buffer's words
    glUniform1ui(0, (GLuint)((u64)size / 4));
    glDispatchCompute((GLuint)x, (GLuint)y, 1);
    return (u64)size;
}

// Write every byte of these buffers once on the GPU so page commits happen before the first render.
double ComputeRenderer::TouchBuffers(const std::vector<GLuint>& buffers, u64& bytes) noexcept
{
    bytes = 0;
    if (!WarmZeroReady(nullptr))
        return -1;
#ifdef MELONADE_DEBUG_TOOLS
    glFinish();
    s64 start = SteadyNowNs();
#endif
    glUseProgram(ShaderWarmZero);
    for (GLuint buffer : buffers)
        bytes += ZeroBuffer(buffer);
    // Later renders read and write them as storage and upload the setup indices with glBufferSubData.
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    // RenderFrame binds its own before every dispatch, this is what it leaves there
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, RenderPolygonMemory);
#ifdef MELONADE_DEBUG_TOOLS
    glFinish();
    return (SteadyNowNs() - start) / 1e6;
#else
    return 0;
#endif
}

// ComputeWarm writes every new work buffer once; none holds data a render reads before writing it.
void ComputeRenderer::Warm()
{
    u64 bytes = 0;
    [[maybe_unused]] double memoryMs = TouchBuffers(WarmBuffers, bytes);

#ifdef MELONADE_DEBUG_TOOLS
    Platform::Log(Platform::LogLevel::Info, "COMPWARM memory=%.1f bytes=%llu scale=%d width=%d tile=%d worktiles=%d xspans=%d\n",
        memoryMs, (unsigned long long)bytes, ScaleFactor, TargetWidth, TileSize, WorkTileRoom, XSpanRoom);
#endif
}

}
