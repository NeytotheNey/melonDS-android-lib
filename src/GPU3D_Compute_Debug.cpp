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

// The compute renderer's debug counters, logs and checks: COMPSLOW, the stats, HASH3D, COMPWHY and COMPCHECK

#include "GPU3D_Compute.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "GPU.h"
#include "Platform.h"
#include "OpenGLSupport.h"

#include "GPU3D_Compute_Internal.h"
#include "GPU3D_Compute_shaders.h"

namespace melonDS
{

#ifdef MELONADE_DEBUG_TOOLS
void ComputeRenderer::SlowLap(s64& phase) noexcept
{
    s64 now = SteadyNowNs();
    phase += now - SlowLast;
    SlowLast = now;
}

void ComputeRenderer::NoteProgram(GLuint program)
{
    if (std::find(DispatchedPrograms.begin(), DispatchedPrograms.end(), program) != DispatchedPrograms.end())
        return;
    DispatchedPrograms.push_back(program);
    SlowFirsts++;
}

// Log one line for a RenderFrame over 30 ms, 20 at most per run.
void ComputeRenderer::LogSlow(int numPolygons, u32 numVariants, u32 tileBound, int setupIndices) noexcept
{
    static int logged = 0;
    s64 total = SteadyNowNs() - RenderFrameStartNs;
    if (total <= 30000000 || logged >= 20)
        return;
    logged++;
    auto ms = [](s64 ns) { return ns / 1e6; };
    Platform::Log(Platform::LogLevel::Info, "COMPSLOW ms=%.1f pace=%.1f resize=%.1f warm=%.1f texcache=%.1f clearbmp=%.1f setup=%.1f texget=%.1f grow=%.1f upload=%.1f bin=%.1f rast=%.1f final=%.1f end=%.1f polys=%d variants=%u firsts=%d worktiles=%u/%d spans=%d/%d scale=%d tile=%d computewarm=%d\n",
        ms(total), ms(Slow.Pace), ms(Slow.Resize), ms(Slow.Warm), ms(Slow.Texcache), ms(Slow.ClearBitmap), ms(Slow.Setup - Slow.TexGet), ms(Slow.TexGet),
        ms(Slow.Grow), ms(Slow.Upload), ms(Slow.Bin), ms(Slow.Rast), ms(Slow.Final), ms(Slow.End), numPolygons, numVariants, SlowFirsts,
        tileBound, WorkTileRoom, setupIndices, XSpanRoom, ScaleFactor, TileSize, WarmEnabled ? 1 : 0);
}

#endif

#ifdef MELONADE_DEBUG_TOOLS
// Manage the computetimers, computepeaks and computesync stats at each RenderFrame start.
void ComputeRenderer::UpdateStats(const GPU& gpu)
{
    bool sync = gpu.ComputeSync;
    bool timers = gpu.ComputeTimers && !sync;
    bool peaks = gpu.ComputePeaks && !sync;
    if (!Stats || Stats->WantTimers != timers || Stats->WantPeaks != peaks || Stats->Sync != sync)
    {
        Stats.reset();
        if (!timers && !peaks && !sync)
            return;
        Stats = std::make_unique<ComputeStats>(timers, peaks, sync);
    }

    Stats->FrameStart(RenderFrameStartNs, ScaleFactor, TileSize, (u32)MaxWorkTiles, (u32)WorkTileRoom,
        (u32)YSpanIndices.size(), (u32)XSpanRoom, (u32)YSpanSetupLimit, (u32)MaxVariants);
}

// computedepth: rebuild the two DepthBlend programs with or without counters when it toggles.
void ComputeRenderer::UpdateDepthStats(const GPU& gpu)
{
    bool want = gpu.ComputeDepthStats && !DepthStatsFailed;
    if (want != DepthStatsOn)
    {
        if (want)
        {
            // the counters take the SSBO binding after the ones the passes use (0 to 7)
            GLint bindings = 0, computeBlocks = 0;
            glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &bindings);
            glGetIntegerv(GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, &computeBlocks);
            if (bindings <= (GLint)ComputeDepthCounter::Binding)
            {
                Platform::Log(Platform::LogLevel::Warn, "COMPDEPTH: no free SSBO binding (GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS=%d), staying off\n", bindings);
                DepthStatsFailed = true;
                return;
            }
            Platform::Log(Platform::LogLevel::Info, "COMPDEPTH: DepthBlend counts its work (bindings=%d computeblocks=%d)\n", bindings, computeBlocks);
        }

        // both builds first, and only both replace the ones there are
        DepthStatsOn = want;
        bool cache = UseShaderCache;
        UseShaderCache = false;
        GLuint programs[2] {};
        bool built = CompileShader(programs[0], ComputeRendererShaders::DepthBlend, {"DepthBlend", "ZBuffer"})
            && CompileShader(programs[1], ComputeRendererShaders::DepthBlend, {"DepthBlend", "WBuffer"});
        UseShaderCache = cache;
        // CompileShader turns DepthStatsOn off when the source didn't take the counters
        if (built && DepthStatsOn == want)
        {
            for (int i = 0; i < 2; i++)
            {
                glDeleteProgram(ShaderDepthBlend[i]);
                ShaderDepthBlend[i] = programs[i];
            }
        }
        else
        {
            // a failed build leaves 0, which glDeleteProgram ignores
            glDeleteProgram(programs[0]);
            glDeleteProgram(programs[1]);
            if (want)
            {
                if (!built)
                    Platform::Log(Platform::LogLevel::Warn, "COMPDEPTH: DepthBlend with the counters didn't build, staying off\n");
                DepthStatsFailed = true;
            }
            // the programs there are stay, built the way DepthStatsOn was before
            DepthStatsOn = !want;
        }

        // DepthBlend is rebuilt outside a batch, so the missing count is kept up to date here too.
        int missing = CountMissingPrograms();
        if (missing != MissingPrograms)
        {
            MissingPrograms = missing;
            MissingLogged = false;
        }
    }

    if (DepthStatsOn && !DepthCounter)
        DepthCounter = std::make_unique<ComputeDepthCounter>();
    else if (!DepthStatsOn)
        DepthCounter.reset();
    if (DepthCounter)
        DepthCounter->FrameStart(SteadyNowNs(), ScaleFactor);
}

// Hash3DLogging hashes the low-res image display capture reads back.
void ComputeRenderer::QueueHash3D(GPU& gpu, u32 frame)
{
    if (!Hash3D)
        Hash3D = std::make_unique<Hash3DReadback>(false);

    GLint readFB = 0;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &readFB);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, CaptureFrameBuffer);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, LowResFramebuffer, 0);
    Hash3D->Queue(frame);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)readFB);
}

// Hash3DFullLogging hashes the final pass's full-resolution RGBA8 image without tile rounding.
void ComputeRenderer::QueueHash3DFull(GPU& gpu, u32 frame)
{
    int width = TargetWidth * ScaleFactor, height = OutputHeight;
    if (width <= 0 || height <= 0 || !Framebuffer || Hash3DFullFailed)
        return;
    if (!Hash3DFull || Hash3DFull->Width != width || Hash3DFull->Height != height)
    {
        if (Hash3DFull)
            Hash3DFull->DropPending("resize");
        Hash3DFull = std::make_unique<Hash3DReadback>(false, width, height);
        if (!Hash3DFull->Allocated)
        {
            // off for the session: a ring that doesn't fit now wouldn't later either
            Platform::Log(Platform::LogLevel::Warn, "HASH3DF alloc_failed size=%dx%d slots=%d, off until the renderer is made again\n",
                width, height, Hash3DFull->Slots);
            Hash3DFull->DropPending("allocfailed");
            Hash3DFull.reset();
            Hash3DFullFailed = true;
            return;
        }
    }

    GLint readFB = 0;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &readFB);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, CaptureFrameBuffer);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, Framebuffer, 0);
    Hash3DFull->Queue(frame);
    // the capture readback and HASH3D read the low res image through it
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, LowResFramebuffer, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)readFB);
}
#endif

void ComputeRenderer::LogWhy(const GPU& gpu) noexcept
{
    s64 now = SteadyNowNs();
    if (WhyLog.StartNs == 0)
        WhyLog.StartNs = now;
    if (now - WhyLog.StartNs < 1000000000)
        return;

    static const char* const names[Why_Count] = {"flush", "regs", "halfcam", "other", "texinval", "texdirty", "clrbmp", "force", "stale"};
    char causes[256];
    int length = 0;
    for (int i = 0; i < Why_Count; i++)
    {
        length += snprintf(causes + length, sizeof(causes) - length, " %s=%u/%u", names[i], WhyLog.Cause[i], WhyLog.Sole[i]);
        if (i == Why_Flush)
            length += snprintf(causes + length, sizeof(causes) - length, " flushsame=%u", WhyLog.FlushSame);
    }
    Platform::Log(Platform::LogLevel::Info, "COMPWHY frames=%u extra=%u renders=%u same=%u paced=%u texsaved=%u swapsaved=%u midsame=%u%s captured=%u opt=%d\n",
        WhyLog.Frames, WhyLog.Extra, WhyLog.Renders, WhyLog.Same, WhyLog.Paced, WhyLog.TexSaved, WhyLog.SwapSaved,
        gpu.GPU3D.MidScenesSame - WhyMidSameSeen, causes, WhyLog.Captured, OptMask);
    WhyMidSameSeen = gpu.GPU3D.MidScenesSame;
    WhyLog = {};
    WhyLog.StartNs = now;
}

// One count of the COMPCHECK line plus the first few cases it counted.
namespace
{
struct CheckCount
{
    const char* Name;
    u32 Count = 0;
    std::vector<std::string> Examples;

    explicit CheckCount(const char* name) : Name(name) {}

    __attribute__((format(printf, 2, 3))) void Fail(const char* fmt, ...)
    {
        Count++;
        if (Examples.size() >= 3)
            return;
        char text[256];
        va_list args;
        va_start(args, fmt);
        vsnprintf(text, sizeof(text), fmt, args);
        va_end(args);
        Examples.emplace_back(text);
    }
};

// Copy a buffer range out through glMapBufferRange, as GLES has no glGetBufferSubData.
bool CheckRead(GLuint buffer, size_t offset, size_t size, void* out)
{
    if (size == 0)
        return true;
    glBindBuffer(GL_COPY_READ_BUFFER, buffer);
    const void* mapped = glMapBufferRange(GL_COPY_READ_BUFFER, (GLintptr)offset, (GLsizeiptr)size, GL_MAP_READ_BIT);
    if (mapped)
    {
        memcpy(out, mapped, size);
        glUnmapBuffer(GL_COPY_READ_BUFFER);
    }
    glBindBuffer(GL_COPY_READ_BUFFER, 0);
    return mapped != nullptr;
}
}

void ComputeRenderer::RunCheck(int numPolygons, u32 numVariants, int numSetupIndices, u32 totalTileBound)
{
    static_assert(sizeof(BinResultHeader) == 6160, "BinResultHeader must match the std430 BinResultBuffer header");
    static_assert(sizeof(SpanSetupX) == 96, "SpanSetupX must match the std430 XSpanSetup");
    static_assert(sizeof(SetupIndices) == 8, "SetupIndices must be 4 u16s, like the RGBA16UI texels");

    s64 start = SteadyNowNs();
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glFinish();

    const int tiles = TilesPerLine * TileLines;
    const int groups = (numPolygons + 31) / 32;
    const int polyBits = PolyIdxBits();
    const u32 polyMask = (1u << polyBits) - 1;

    std::vector<u32> bin(sizeof(BinResultHeader) / 4 + (size_t)tiles * (CoarseBinStride + 2 * BinStride));
    bool binOk = CheckRead(BinResultMemory, 0, bin.size() * 4, bin.data());
    BinResultHeader header;
    memcpy(&header, bin.data(), sizeof(header));
    const u32* coarseMask = bin.data() + sizeof(BinResultHeader) / 4;
    const u32* fineMask = coarseMask + (size_t)tiles * CoarseBinStride;
    const u32* workOffset = fineMask + (size_t)tiles * BinStride;

    u32 total = binOk ? header.VariantWorkCount[0*4+3] : 0;
    u32 written = std::min(total, (u32)MaxWorkTiles);
    std::vector<u32> unsorted((size_t)written * 2), sorted((size_t)written * 2);
    bool workOk = binOk && CheckRead(WorkDescMemory, 0, unsorted.size() * 4, unsorted.data())
        && CheckRead(WorkDescMemory, (size_t)MaxWorkTiles * 8, sorted.size() * 4, sorted.data());
    std::vector<SpanSetupX> xspans(numSetupIndices);
    bool xspanOk = CheckRead(XSpanSetupMemory, 0, xspans.size() * sizeof(SpanSetupX), xspans.data());

    // The header check: total binning against the CPU's bound, fine mask bits, variant counts, sorted offsets.
    u32 maskBits = 0, realSum = 0;
    u32 offsetSum = binOk ? header.VariantWorkCount[1*4+3] : 0;
    CheckCount coarseC("coarsemask"), offsetsC("offsetgaps"), countC("countmismatch");
    if (binOk)
    {
        for (int t = 0; t < tiles; t++)
        {
            for (int g = 0; g < BinStride; g++)
            {
                u32 mask = g < groups ? fineMask[(size_t)t * BinStride + g] : 0;
                maskBits += (u32)__builtin_popcount(mask);
                bool coarse = (coarseMask[(size_t)t * CoarseBinStride + (g >> 5)] >> (g & 31)) & 1;
                if (coarse != (mask != 0))
                    coarseC.Fail("tile=%d,%d group=%d coarsebit=%d finemask=%08x",
                        t % TilesPerLine, t / TilesPerLine, g, coarse ? 1 : 0, mask);
            }
        }

        std::vector<std::pair<u32, u32>> spans;
        for (u32 v = 0; v < numVariants; v++)
        {
            u32 real = header.VariantWorkRealCount[v];
            realSum += real;
            if (real != 0)
                spans.emplace_back(header.SortedWorkOffset[v], v);
        }
        std::sort(spans.begin(), spans.end());
        u32 next = 0;
        for (const auto& [offset, v] : spans)
        {
            if (offset != next)
                offsetsC.Fail("variant=%u offset=%u count=%u expected offset=%u", v, offset, header.VariantWorkRealCount[v], next);
            next = offset + header.VariantWorkRealCount[v];
        }

        // the totals that should all be the same: one count for each of the three that isn't
        if (maskBits != written)
            countC.Fail("maskbits=%u written=%u", maskBits, written);
        if (realSum != written)
            countC.Fail("realsum=%u written=%u", realSum, written);
        if (offsetSum != realSum)
            countC.Fail("offsetsum=%u realsum=%u", offsetSum, realSum);
    }

    // b. every unsorted WorkDesc that was written
    CheckCount badPolyC("badpoly"), offscreenC("offscreen"), outsideBoxC("outsidebox"), varOffsetC("badvaroffset"), dupesC("dupes");
    std::vector<u64> keys;
    keys.reserve(written);
    for (u32 i = 0; workOk && i < written; i++)
    {
        u32 pos = unsorted[i*2], desc = unsorted[i*2+1];
        int px = (int)(pos & 0xFFFF), py = (int)(pos >> 16);
        int poly = (int)(desc & polyMask);
        u32 inVariant = desc >> polyBits;
        bool onScreen = px < ScreenWidth && py < ScreenHeight && px % TileSize == 0 && py % TileSize == 0;
        if (!onScreen)
            offscreenC.Fail("work=%u x=%d y=%d poly=%d screen=%dx%d", i, px, py, poly, ScreenWidth, ScreenHeight);
        if (poly >= numPolygons)
        {
            badPolyC.Fail("work=%u x=%d y=%d poly=%d polys=%d", i, px, py, poly, numPolygons);
            continue;
        }
        // the CPU bound's box: a pixel wider on each side, bottom exclusive
        const RenderPolygon& rp = RenderPolygons[poly];
        if (px > rp.XMax + 1 || px + TileSize - 1 < rp.XMin - 1 || py > rp.YBot - 1 || py + TileSize - 1 < rp.YTop)
            outsideBoxC.Fail("work=%u tile=%d,%d poly=%d box x=%d..%d y=%d..%d", i, px, py, poly, rp.XMin, rp.XMax, rp.YTop, rp.YBot - 1);
        if (rp.Variant >= numVariants || inVariant >= header.VariantWorkRealCount[rp.Variant])
            varOffsetC.Fail("work=%u poly=%d variant=%u offset=%u count=%u", i, poly, rp.Variant, inVariant,
                rp.Variant < numVariants ? header.VariantWorkRealCount[rp.Variant] : 0);
        if (onScreen)
            keys.push_back(((u64)((py / TileSize) * TilesPerLine + px / TileSize) << polyBits) | (u64)poly);
    }
    std::sort(keys.begin(), keys.end());
    for (size_t i = 1; i < keys.size(); i++)
    {
        if (keys[i] == keys[i-1])
            dupesC.Fail("tile=%d,%d poly=%d", (int)((keys[i] >> polyBits) % TilesPerLine), (int)((keys[i] >> polyBits) / TilesPerLine), (int)(keys[i] & polyMask));
    }

    // c. each tile and group's fine mask against the WorkDescs at its work offset
    CheckCount maskC("maskmismatch");
    for (int t = 0; binOk && workOk && t < tiles; t++)
    {
        u32 expectPos = (u32)((t % TilesPerLine) * TileSize) | ((u32)((t / TilesPerLine) * TileSize) << 16);
        for (int g = 0; g < groups; g++)
        {
            u32 mask = fineMask[(size_t)t * BinStride + g];
            u32 offset = workOffset[(size_t)t * BinStride + g];
            for (u32 k = 0; mask != 0; k++)
            {
                int bit = __builtin_ctz(mask);
                mask &= mask - 1;
                u32 idx = offset + k;
                if (idx >= written)
                {
                    maskC.Fail("tile=%d,%d group=%d bit=%d work=%u past written=%u", t % TilesPerLine, t / TilesPerLine, g, bit, idx, written);
                    continue;
                }
                u32 pos = unsorted[idx*2], poly = unsorted[idx*2+1] & polyMask;
                if (pos != expectPos || poly != (u32)(g * 32 + bit))
                    maskC.Fail("tile=%d,%d group=%d bit=%d work=%u has tile=%u,%u poly=%u", t % TilesPerLine, t / TilesPerLine, g, bit,
                        idx, pos & 0xFFFF, pos >> 16, poly);
            }
        }
    }

    // the sorted list: each unsorted index once, with its own WorkDesc, inside its variant's range
    CheckCount sortC("sortbad"), sortDupesC("sortdupes");
    std::vector<u8> seen(written);
    for (u32 j = 0; workOk && j < written; j++)
    {
        u32 pos = sorted[j*2], desc = sorted[j*2+1];
        u32 poly = desc & polyMask, idx = desc >> polyBits;
        if (idx >= written)
        {
            sortC.Fail("sorted=%u unsorted=%u past written=%u", j, idx, written);
            continue;
        }
        if (seen[idx]++)
            sortDupesC.Fail("sorted=%u unsorted=%u", j, idx);
        u32 variant = poly < (u32)numPolygons ? RenderPolygons[poly].Variant : MaxVariants;
        bool inRange = variant < numVariants && j >= header.SortedWorkOffset[variant]
            && j - header.SortedWorkOffset[variant] < header.VariantWorkRealCount[variant];
        if (unsorted[idx*2] != pos || (unsorted[idx*2+1] & polyMask) != poly || !inRange)
            sortC.Fail("sorted=%u unsorted=%u tile=%u,%u poly=%u, unsorted has tile=%u,%u poly=%u, in variant range=%d", j, idx,
                pos & 0xFFFF, pos >> 16, poly, unsorted[idx*2] & 0xFFFF, unsorted[idx*2] >> 16, unsorted[idx*2+1] & polyMask, inRange ? 1 : 0);
    }

    // d. each polygon's X spans, one a row, inside its box (X1 is exclusive)
    CheckCount xspanC("xspanbad");
    for (int p = 0; xspanOk && p < numPolygons; p++)
    {
        const RenderPolygon& rp = RenderPolygons[p];
        for (int r = 0; r < rp.YBot - rp.YTop; r++)
        {
            u32 idx = rp.FirstXSpan + (u32)r;
            if (idx >= (u32)numSetupIndices)
            {
                xspanC.Fail("poly=%d row=%d span=%u past setups=%d", p, r, idx, numSetupIndices);
                break;
            }
            const SpanSetupX& xs = xspans[idx];
            if (xs.X0 < rp.XMin || xs.X1 > rp.XMax + 1 || xs.X0 >= xs.X1)
                xspanC.Fail("poly=%d y=%d span=%u X0=%d X1=%d box x=%d..%d", p, rp.YTop + r, idx, xs.X0, xs.X1, rp.XMin, rp.XMax);
        }
    }

    // e. the setup indices read back through the texture buffer, both ways, against the CPU's
    CheckCount imgC("imgmismatch"), texC("texmismatch");
    u32 wraps = 0;
    bool texChecked = false;
    if (!ShaderCheckSetup && !CheckSetupFailed)
    {
        if (!OpenGL::CompileComputeProgram(ShaderCheckSetup, ComputeRendererShaders::CheckSetupIndices, "CheckSetupIndices", nullptr))
        {
            CheckSetupFailed = true;
            ShaderCheckSetup = 0;
            Platform::Log(Platform::LogLevel::Warn, "COMPCHECK: the setup index readback program didn't compile, check e is off\n");
        }
    }
    if (ShaderCheckSetup && numSetupIndices > 0)
    {
        GLsizeiptr need = (GLsizeiptr)numSetupIndices * 2 * 16;
        if (!CheckScratch)
            glGenBuffers(1, &CheckScratch);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, CheckScratch);
        if (need > CheckScratchSize)
        {
            glBufferData(GL_SHADER_STORAGE_BUFFER, need, nullptr, GL_DYNAMIC_READ);
            CheckScratchSize = need;
        }
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, CheckScratch);
        glBindImageTexture(0, YSpanIndicesTexture, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA16UI);
        glActiveTexture(GL_TEXTURE7);
        glBindTexture(GL_TEXTURE_BUFFER, YSpanIndicesTexture);
        glActiveTexture(GL_TEXTURE0);
        glUseProgram(ShaderCheckSetup);
        glUniform1ui(0, (GLuint)numSetupIndices);
        glDispatchCompute((numSetupIndices + 31) / 32, 1, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        glFinish();

        std::vector<u32> fetched((size_t)numSetupIndices * 8);
        texChecked = CheckRead(CheckScratch, 0, fetched.size() * 4, fetched.data());
        for (int i = 0; texChecked && i < numSetupIndices; i++)
        {
            const SetupIndices& cpu = YSpanIndices[i];
            u32 want[4] = { cpu.PolyIdx, cpu.SpanIdxL, cpu.SpanIdxR, cpu.Y };
            for (int way = 0; way < 2; way++)
            {
                const u32* got = &fetched[(size_t)i * 8 + way * 4];
                if (memcmp(got, want, sizeof(want)) == 0)
                    continue;
                // the wrap at 65536 texels older Mali drivers are said to have
                if (way == 0 && i >= 65536)
                {
                    const SetupIndices& w = YSpanIndices[i % 65536];
                    if (got[0] == w.PolyIdx && got[1] == w.SpanIdxL && got[2] == w.SpanIdxR && got[3] == w.Y)
                        wraps++;
                }
                (way == 0 ? imgC : texC).Fail("index=%d cpu=%u,%u,%u,%u gpu=%u,%u,%u,%u", i, want[0], want[1], want[2], want[3],
                    got[0], got[1], got[2], got[3]);
            }
        }

        // what the rest of the frame had bound there
        glActiveTexture(GL_TEXTURE7);
        glBindTexture(GL_TEXTURE_BUFFER, 0);
        glActiveTexture(GL_TEXTURE0);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, RenderPolygonMemory);
        glBindImageTexture(0, Framebuffer, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
    }

    std::string imgCount = texChecked ? std::to_string(imgC.Count) : "na";
    std::string texCount = texChecked ? std::to_string(texC.Count) : "na";
    Platform::Log(Platform::LogLevel::Info, "COMPCHECK render=%u polys=%d groups=%d variants=%u setups=%d screen=%dx%d tile=%d maxwork=%d "
        "xroom=%d texbufmax=%d read=%s total=%u bound=%u pastbound=%d written=%u maskbits=%u realsum=%u offsetsum=%u "
        "countmismatch=%u coarsemask=%u offsetgaps=%u badpoly=%u offscreen=%u outsidebox=%u badvaroffset=%u dupes=%u maskmismatch=%u "
        "sortbad=%u sortdupes=%u xspanbad=%u imgmismatch=%s texmismatch=%s wrap65536=%u binmode=%d ssbo=%d calc=%d flat=%d ms=%.1f\n",
        CheckRenders - 1, numPolygons, groups, numVariants, numSetupIndices, ScreenWidth, ScreenHeight, TileSize, MaxWorkTiles,
        XSpanRoom, MaxTexBufferSize, binOk && workOk && xspanOk ? "ok" : "mapfailed", total, totalTileBound, total > totalTileBound ? 1 : 0,
        written, maskBits, realSum, offsetSum, countC.Count, coarseC.Count, offsetsC.Count, badPolyC.Count, offscreenC.Count, outsideBoxC.Count,
        varOffsetC.Count, dupesC.Count, maskC.Count, sortC.Count, sortDupesC.Count, xspanC.Count,
        imgCount.c_str(), texCount.c_str(), wraps, BinMode, SetupSSBO ? 1 : 0, CalcMode, FlatMode, (SteadyNowNs() - start) / 1e6);
    const CheckCount* checks[] = { &countC, &coarseC, &offsetsC, &badPolyC, &offscreenC, &outsideBoxC, &varOffsetC, &dupesC, &maskC,
        &sortC, &sortDupesC, &xspanC, &imgC, &texC };
    for (const CheckCount* check : checks)
    {
        for (const std::string& example : check->Examples)
            Platform::Log(Platform::LogLevel::Info, "COMPCHECK %s %s\n", check->Name, example.c_str());
    }
}

}
