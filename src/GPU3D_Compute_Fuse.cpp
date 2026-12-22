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

// computefuse, a mode of the compute renderer (GPU::ComputeFuse): FusedTile runs Rasterise's body inside DepthBlend's walk

#include "GPU3D_Compute.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#include "GPU.h"
#include "Platform.h"
#include "OpenGLSupport.h"

#include "GPU3D_Compute_Internal.h"
#include "GPU3D_Compute_shaders.h"
#ifdef __ANDROID__
// computefuse's build worker makes its context from the emulator thread's
#include <EGL/egl.h>
#include <pthread.h>
#endif

namespace melonDS
{

// FuseBin and one FusedTile variant while they build, shared by the renderer and the worker thread.
struct FuseBuildJob
{
    // FuseBin, then FusedTile [wbuffer][highlight] at 1 + 2 * wbuffer + highlight
    static constexpr int Programs = 5;
    enum { Building, Done, Abandoned };
    // Leaves Building once: Done by the worker (release), or Abandoned by the renderer, and then the worker deletes its programs.
    std::atomic<int> State { Building };
    // set by the renderer before the worker starts; InJob: the variant's programs that weren't ready
    bool InJob[Programs] {};
    std::string Sources[Programs], ShaderNames[Programs];
    const char* Names[Programs] {};
    const char* Variant = "";
    bool Cached[Programs] {};
    s64 StartNs = 0;
    // the builder's results for the programs the cache didn't have; the renderer reads them once State is Done
    GLuint Results[Programs] {};
    bool Tried[Programs] {}, Ok[Programs] {};
    double Ms[Programs] {};
    std::string Errors[Programs];
    // whether the worker built them in its own context (false: it couldn't make one current)
    bool OnWorker = false;
    // the worker's eglMakeCurrent error when OnWorker is false (Android)
    int WorkerError = 0;
    // emulator thread only: renders Compute's passes drew while it built
    u32 Renders = 0;
    // emulator thread only: whether its worker started; false while it waits for a dropped job's worker
    bool Started = false;
};

// Builds the programs the cache didn't have in turn, stopping at a failure or a dropped job; touches nothing but the job.
static void RunFuseJob(FuseBuildJob& job)
{
    for (int i = 0; i < FuseBuildJob::Programs; i++)
    {
        if (!job.InJob[i] || job.Cached[i])
            continue;
        if (job.State.load(std::memory_order_relaxed) == FuseBuildJob::Abandoned)
            return;
        const s64 start = SteadyNowNs();
        job.Tried[i] = true;
        job.Ok[i] = OpenGL::BuildRetrievableComputeProgram(job.Results[i], job.Sources[i], job.ShaderNames[i], job.Errors[i]);
        job.Ms[i] = (SteadyNowNs() - start) / 1e6;
        if (!job.Ok[i])
            return;
    }
}

#ifdef __ANDROID__
// The worker thread: builds in its own context, then marks the job done or, if the renderer dropped it, deletes its programs.
static void RunFuseWorker(FuseBuildJob& job, EGLDisplay display, EGLSurface surface, EGLContext context)
{
    // perf logs count its time apart from the emulator thread's
    (void)pthread_setname_np(pthread_self(), "FuseBuild");
    job.OnWorker = eglMakeCurrent(display, surface, surface, context) == EGL_TRUE;
    if (!job.OnWorker)
        job.WorkerError = eglGetError();
    if (job.OnWorker)
    {
        RunFuseJob(job);
        // the programs are complete before the renderer's context uses them
        glFinish();
    }
    int expected = FuseBuildJob::Building;
    if (!job.State.compare_exchange_strong(expected, FuseBuildJob::Done, std::memory_order_acq_rel) && job.OnWorker)
    {
        for (GLuint program : job.Results)
        {
            if (program)
                glDeleteProgram(program);
        }
    }
    eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display, context);
    eglDestroySurface(display, surface);
    // the thread ends here, so EGL and the driver can free what they keep for it
    eglReleaseThread();
}

// Starts a worker with a context in the current one's share group (the app's pbuffer config); false if none could be made.
static bool StartFuseWorker(const std::shared_ptr<FuseBuildJob>& job)
{
    // the error is read before any cleanup call, which would reset it
    auto fail = [](const char* what, EGLint error = eglGetError())
    {
        Platform::Log(Platform::LogLevel::Warn, "FUSE no worker context (%s, EGL 0x%x), building on the emulator thread\n",
            what, error);
        return false;
    };
    EGLDisplay display = eglGetCurrentDisplay();
    EGLContext shared = eglGetCurrentContext();
    EGLint configId = 0;
    if (display == EGL_NO_DISPLAY || shared == EGL_NO_CONTEXT || !eglQueryContext(display, shared, EGL_CONFIG_ID, &configId))
        return fail("current context");
    const EGLint configAttribs[] = { EGL_CONFIG_ID, configId, EGL_NONE };
    EGLConfig config {};
    EGLint numConfigs = 0;
    if (!eglChooseConfig(display, configAttribs, &config, 1, &numConfigs) || numConfigs < 1)
        return fail("config");
    const EGLint surfaceAttribs[] = { EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE };
    EGLSurface surface = eglCreatePbufferSurface(display, config, surfaceAttribs);
    if (surface == EGL_NO_SURFACE)
        return fail("surface");
    const EGLint contextAttribs[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
    EGLContext context = eglCreateContext(display, config, shared, contextAttribs);
    if (context == EGL_NO_CONTEXT)
    {
        const EGLint error = eglGetError();
        eglDestroySurface(display, surface);
        return fail("context", error);
    }
    try
    {
        std::thread([job, display, surface, context] { RunFuseWorker(*job, display, surface, context); }).detach();
    }
    catch (const std::system_error&)
    {
        eglDestroyContext(display, context);
        eglDestroySurface(display, surface);
        return fail("thread");
    }
    return true;
}
#else
// the desktop builds on the emulator thread, as before
static bool StartFuseWorker(const std::shared_ptr<FuseBuildJob>&)
{
    return false;
}
#endif

// GPU::ComputeFuse 0 (or 4, off with forced cuts) drops the programs and the session fallback, as GPU::SporkGL 0 does SporkGL's; -1 is 1 or 0 by FuseAuto.
void ComputeRenderer::UpdateFuseMode(const GPU& gpu) noexcept
{
    FuseWanted = gpu.ComputeFuse < 0 ? (FuseAuto ? 1 : 0) : std::min(gpu.ComputeFuse, 7);
    if ((FuseWanted & 3) == 0 && (ShaderFuseBin || FuseJob || FuseFailed))
    {
        DeleteFusePrograms();
        FuseFailed = false;
    }
}

void ComputeRenderer::StubTileMemory() noexcept
{
    for (GLuint buffer : TileMemory)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
    }
    TileLayersAlloc = 0;
    WorkTileRoom = 0;
}

void ComputeRenderer::DeleteFusePrograms() noexcept
{
    // An open build is dropped without waiting: the worker deletes its programs, or they are here if it was already done.
    if (FuseJob && FuseJob->Started)
    {
        int expected = FuseBuildJob::Building;
        if (!FuseJob->State.compare_exchange_strong(expected, FuseBuildJob::Abandoned, std::memory_order_acq_rel))
        {
            for (GLuint program : FuseJob->Results)
            {
                if (program)
                    glDeleteProgram(program);
            }
        }
        else
            AbandonedFuseJob = FuseJob;
    }
    FuseJob.reset();
    for (GLuint* program : { &ShaderFuseBin, &ShaderFused[0][0], &ShaderFused[0][1], &ShaderFused[1][0], &ShaderFused[1][1],
        &ShaderFuseCheck })
    {
        if (*program)
            glDeleteProgram(*program);
        *program = 0;
    }
    FuseCheckFailed = false;
}

// The variant's programs not ready yet: cache hits load here, a worker builds the rest (Android), else this thread does.
void ComputeRenderer::BuildFusePrograms(bool wbuffer, bool highlight)
{
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &FuseOffsetAlign);
    // a chunk's variant range starts at a multiple of 4096 bytes
    if (FuseUnits < 1 || FuseOffsetAlign <= 0 || (int)sizeof(FuseVariantData[0]) % FuseOffsetAlign != 0)
    {
        Platform::Log(Platform::LogLevel::Warn, "FUSE unavailable: units=%d ssbo alignment=%d. Drawing with Compute\n",
            FuseUnits, FuseOffsetAlign);
        FuseFailed = true;
        return;
    }
    auto job = std::make_shared<FuseBuildJob>();
    job->StartNs = SteadyNowNs();
    static const char* const variantNames[2][2] = { { "Z_toon", "Z_highlight" }, { "W_toon", "W_highlight" } };
    job->Variant = variantNames[wbuffer][highlight];
    job->InJob[0] = !ShaderFuseBin;
    job->InJob[1 + 2 * wbuffer + highlight] = !ShaderFused[wbuffer][highlight];
    const std::string units = "FuseUnits " + std::to_string(FuseUnits);
    int count = 0;
    auto add = [this, &job, &count](const std::string& source, std::initializer_list<const char*> defines, const char* name)
    {
        if (job->InJob[count])
            job->Sources[count] = FullShaderSource(source, defines, job->ShaderNames[count]);
        job->Names[count] = name;
        count++;
    };
    using ComputeRendererShaders::FusedTile;
    add(ComputeRendererShaders::BinCombined, {"BinCombined", "FuseBin"}, "FuseBin");
    add(FusedTile, {"FusedTile", "Rasterise", "ZBuffer", units.c_str()}, "FusedTile_Z_toon");
    add(FusedTile, {"FusedTile", "Rasterise", "ZBuffer", units.c_str(), "FuseHighlight"}, "FusedTile_Z_highlight");
    add(FusedTile, {"FusedTile", "Rasterise", "WBuffer", units.c_str()}, "FusedTile_W_toon");
    add(FusedTile, {"FusedTile", "Rasterise", "WBuffer", units.c_str(), "FuseHighlight"}, "FusedTile_W_highlight");

    GLuint* programs[] = { &ShaderFuseBin, &ShaderFused[0][0], &ShaderFused[0][1], &ShaderFused[1][0], &ShaderFused[1][1] };
    OpenGL::ShaderCacheStats cache;
    bool missing = false;
    for (int i = 0; i < FuseBuildJob::Programs; i++)
    {
        if (!job->InJob[i])
            continue;
        const s64 start = SteadyNowNs();
        job->Cached[i] = UseShaderCache
            && OpenGL::LoadCachedComputeProgram(*programs[i], job->Sources[i], job->ShaderNames[i], cache);
        job->Ms[i] = (SteadyNowNs() - start) / 1e6;
        missing |= !job->Cached[i];
    }
    FuseJob = job;
    if (missing)
        StartFuseBuild();
    else
        FinishFuseBuild(false);
    // the binaries don't stay in memory through the build: pickup reads the file again to store the new ones
    if (FuseJob && UseShaderCache)
    {
        OpenGL::SaveShaderCache(cache);
        OpenGL::ReleaseShaderCache();
    }
}

// Starts the open job's worker, or builds here if there can be none; the job stays open and waits while a dropped one's worker runs.
void ComputeRenderer::StartFuseBuild()
{
    if (!AbandonedFuseJob.expired())
        return;
    FuseJob->Started = StartFuseWorker(FuseJob);
    if (FuseJob->Started)
        return;
    RunFuseJob(*FuseJob);
    FinishFuseBuild(false);
}

// Puts the built programs in place, or turns fused mode off if one didn't build; then caches the new binaries and logs.
void ComputeRenderer::FinishFuseBuild(bool background)
{
    std::shared_ptr<FuseBuildJob> job = std::move(FuseJob);
    // a worker that couldn't make its context current built nothing, so build here as without one
    if (background && !job->OnWorker)
    {
        Platform::Log(Platform::LogLevel::Warn, "FUSE no worker context (make current, EGL 0x%x), building on the emulator thread\n",
            job->WorkerError);
        RunFuseJob(*job);
    }
    GLuint* programs[] = { &ShaderFuseBin, &ShaderFused[0][0], &ShaderFused[0][1], &ShaderFused[1][0], &ShaderFused[1][1] };
    OpenGL::ShaderCacheStats cache;
    bool ok = true;
    for (int i = 0; i < FuseBuildJob::Programs; i++)
    {
        // not in this job, or not tried after an earlier one failed
        if (!job->InJob[i] || (!job->Cached[i] && !job->Tried[i]))
            continue;
        if (!job->Cached[i])
        {
            *programs[i] = job->Results[i];
            if (job->Ok[i] && UseShaderCache)
                OpenGL::StoreComputeProgram(job->Results[i], job->Sources[i], job->ShaderNames[i], cache);
        }
        const bool built = job->Cached[i] || job->Ok[i];
        Platform::Log(built ? Platform::LogLevel::Info : Platform::LogLevel::Warn,
            "FUSEPROG %s ok=%d ms=%.1f cached=%d bg=%d scale=%d tile=%d units=%d\n", job->Names[i], built ? 1 : 0, job->Ms[i],
            job->Cached[i] ? 1 : 0, !job->Cached[i] && job->OnWorker ? 1 : 0, ScaleFactor, TileSize, FuseUnits);
        if (!built)
        {
            std::string error = job->Errors[i];
            for (char& ch : error)
                if (ch == '\n' || ch == '\r')
                    ch = ' ';
            Platform::Log(Platform::LogLevel::Warn, "FUSE unavailable: %s didn't build: %s. Drawing with Compute\n",
                job->Names[i], error.c_str());
            ok = false;
        }
    }
    // one cache write for the programs that were compiled, then the binaries leave memory, as after Compute's batch
    if (UseShaderCache)
    {
        OpenGL::SaveShaderCache(cache);
        OpenGL::ReleaseShaderCache();
    }
    if (background)
        Platform::Log(Platform::LogLevel::Info, "FUSEREADY variant=%s ms=%.1f renders=%u bg=%d\n", job->Variant,
            (SteadyNowNs() - job->StartNs) / 1e6, job->Renders, job->OnWorker ? 1 : 0);
    if (!ok)
    {
        DeleteFusePrograms();
        FuseFailed = true;
        return;
    }
    // mode 1: the tile memory Compute's passes grew (while waiting, or for an earlier fallback) goes back to the placeholder
    if (FuseSkipsTileMemory() && WorkTileRoom > 0)
        StubTileMemory();
}

// Whether FusedTile can draw (or check) this render, else why Compute's passes draw it; counted for the FUSE line.
int ComputeRenderer::FuseFallback(const GPU& gpu, u32 totalTileBound, int numPolygons, int numYSpans, u32 numVariants,
    const Variant* variants)
{
    // the worker's build, without waiting: acquire, so its programs and results are complete once it is done
    if (FuseJob && !FuseJob->Started)
        StartFuseBuild();
    else if (FuseJob && FuseJob->State.load(std::memory_order_acquire) == FuseBuildJob::Done)
        FinishFuseBuild(true);
    bool debug = gpu.ComputeCheck > 0 || gpu.ComputeDepthStats;
#ifdef MELONADE_DEBUG_TOOLS
    debug = debug || DepthStatsOn;
#endif
    // the FusedTile variant this render needs, as DrawFused and DrawCompute choose it
    const bool wbuffer = numYSpans > 0 && gpu.GPU3D.RenderPolygonRAM[0]->WBuffer;
    const bool highlight = gpu.GPU3D.RenderDispCnt & (1<<1);
    int why = FuseWhy_Draw;
    if (FuseFailed)
        why = FuseWhy_Unavailable;
    else if (gpu.GPU3D.RenderDispCnt & (1<<14))
        why = FuseWhy_ClearBitmap;
    else if (debug)
        why = FuseWhy_Debug;
    // Chunks are planned before a build, so a render that can't draw fused never starts one; only drawn renders count.
    const bool ready = ShaderFuseBin && ShaderFused[wbuffer][highlight];
    if (why == FuseWhy_Draw && !PlanFuseChunks(numPolygons, numVariants, variants, highlight, ready))
        why = FuseWhy_Chunks;
    else if (why == FuseWhy_Draw && !ready)
    {
        // a render without polygons would always ask for the Z variant
        if (!FuseJob && numYSpans > 0)
            BuildFusePrograms(wbuffer, highlight);
        else if (!FuseJob)
            why = FuseWhy_Building;
        if (FuseFailed)
            why = FuseWhy_Unavailable;
        else if (FuseJob)
            why = FuseWhy_Building;
        // built at once (cache hits, or no worker): this render draws, so its plan counts
        else if (why == FuseWhy_Draw)
            PlanFuseChunks(numPolygons, numVariants, variants, highlight, true);
    }
    if (FuseJob && why != FuseWhy_Draw)
        FuseJob->Renders++;
    FuseLog.Renders[why]++;
    // Past the bound Compute's binning may cut polygons at MaxWorkTiles (BinCombined); FuseBin doesn't, so all are drawn.
    if (why == FuseWhy_Draw && totalTileBound > (u32)MaxWorkTiles)
        FuseLog.Overbound++;
    return why;
}

// Polygons must stay in order, so a new chunk starts where the texture and sampler pairs run out of units.
bool ComputeRenderer::PlanFuseChunks(int numPolygons, u32 numVariants, const Variant* variants, bool highlight, bool count)
{
    const bool forcedCuts = (FuseWanted & 4) != 0;
    // InvTextureSize as DrawCompute sets it
    const float texcoordScale = (OptMask & ComputeOpt_Small) ? 1.f / 16.f : 1.f;
    u32 base[MaxVariants][4];
    int pairs = 0;
    for (u32 v = 0; v < numVariants; v++)
    {
        const int kind = SporkKindOf(variants[v].Texture, variants[v].BlendMode, highlight);
        const float invWidth = texcoordScale / variants[v].Width, invHeight = texcoordScale / variants[v].Height;
        base[v][0] = (u32)kind;
        base[v][1] = 0;
        memcpy(&base[v][2], &invWidth, 4);
        memcpy(&base[v][3], &invHeight, 4);
        // the render's distinct pairs, for the FUSE line
        if (SporkKindTextured(kind))
        {
            bool seen = false;
            for (u32 w = 0; w < v && !seen; w++)
                seen = SporkKindTextured((int)base[w][0]) && variants[w].Texture == variants[v].Texture
                    && variants[w].Sampler == variants[v].Sampler;
            pairs += !seen;
        }
    }

    int chunks = 0, unitChunks = 1;
    u32 kinds = 0;
    auto startChunk = [&](int first)
    {
        FuseChunkFirst[chunks] = (u16)first;
        FuseChunkUnits[chunks] = 0;
        memcpy(FuseVariantData[chunks], base, numVariants * sizeof(base[0]));
        chunks++;
    };
    startChunk(0);
    for (int p = 0; p < numPolygons; p++)
    {
        if (forcedCuts && p > 0 && p % FuseCutEvery == 0)
            startChunk(p);
        const u32 v = RenderPolygons[p].Variant;
        const int kind = (int)base[v][0];
        kinds |= 1u << kind;
        if (!SporkKindTextured(kind))
            continue;
        int c = chunks - 1;
        int used = FuseChunkUnits[c], unit = 0;
        while (unit < used && (FuseChunkPairs[c][unit][0] != variants[v].Texture || FuseChunkPairs[c][unit][1] != variants[v].Sampler))
            unit++;
        if (unit == used)
        {
            if (used == FuseUnits)
            {
                if (++unitChunks > MaxFuseUnitChunks || chunks == MaxFuseChunks)
                    return false;
                startChunk(p);
                c = chunks - 1;
                unit = 0;
            }
            FuseChunkPairs[c][unit][0] = variants[v].Texture;
            FuseChunkPairs[c][unit][1] = variants[v].Sampler;
            FuseChunkUnits[c] = (u8)(unit + 1);
        }
        FuseVariantData[c][v][1] = (u32)unit;
    }
    FuseChunkFirst[chunks] = (u16)numPolygons;
    FuseChunks = chunks;
    if (!count)
        return true;

    FuseLog.Chunks += chunks;
    FuseLog.MaxChunks = std::max(FuseLog.MaxChunks, chunks);
    FuseLog.MaxPairs = std::max(FuseLog.MaxPairs, pairs);
    FuseLog.Kinds |= kinds;
    return true;
}

// Mode 1's passes in place of DrawCompute's: the coarse mask clear, InterpSpans, FuseBin, then the chunks.
bool ComputeRenderer::DrawFused(GPU& gpu, int numPolygons, int numSetupIndices, int numYSpans)
{
    BeginGPUTimer(ComputePass::Clear);
    UseProgram(ShaderClearCoarseBinMask);
    glDispatchCompute(TilesPerLine*TileLines/ClearCoarseBinMaskLocalSize, 1, 1);

    bool wbuffer = false;
    if (numYSpans > 0)
    {
        wbuffer = gpu.GPU3D.RenderPolygonRAM[0]->WBuffer;

        BeginGPUTimer(ComputePass::Interp);
        glBindImageTexture(0, YSpanIndicesTexture, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA16UI);
        if (SetupSSBO)
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, YSpanIndicesTextureMemory);
        UseProgram(ShaderInterpXSpans[wbuffer]);
        glDispatchCompute((numSetupIndices + 31) / 32, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        BeginGPUTimer(ComputePass::Bin);
        UseProgram(ShaderFuseBin);
        glDispatchCompute(((numPolygons + 31) / 32), ScreenWidth/CoarseTileW, ScreenHeight/CoarseTileH);
    }
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    SLOW_LAP(Bin);

    BeginGPUTimer(ComputePass::Depth);
    RunFuseChunks(wbuffer, gpu.GPU3D.RenderDispCnt & (1<<1), FinalTileMemory);
    SLOW_LAP(Rast);
    return wbuffer;
}

// One FusedTile dispatch per chunk into [result] at binding 5, with the chunk's variant range and texture units.
void ComputeRenderer::RunFuseChunks(bool wbuffer, bool highlight, GLuint result)
{
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, result);
    if (FuseChunks > 1)
    {
        // the state a chunk leaves the next, made at the first render with two chunks
        const s64 need = (s64)ScreenWidth * ScreenHeight * 4;
        if (!FuseStateBuffer)
            glGenBuffers(1, &FuseStateBuffer);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, FuseStateBuffer);
        if (FuseStateBytes != need)
        {
            glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)need, nullptr, GL_DYNAMIC_DRAW);
            FuseStateBytes = need;
        }
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, FuseStateBuffer);
    }
    if (!FuseVariantBuffer)
        glGenBuffers(1, &FuseVariantBuffer);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, FuseVariantBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(FuseChunks * sizeof(FuseVariantData[0])), FuseVariantData, GL_STREAM_DRAW);

    UseProgram(ShaderFused[wbuffer][highlight]);
    glUniform1ui(3, ColorDither ? 1 : 0);
    // the texture and sampler on each unit so far this render
    GLuint bound[32][2] {};
    int unitsUsed = 0;
    for (int c = 0; c < FuseChunks; c++)
    {
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 3, FuseVariantBuffer, (GLintptr)(c * sizeof(FuseVariantData[0])),
            (GLsizeiptr)sizeof(FuseVariantData[0]));
        for (int unit = 0; unit < FuseChunkUnits[c]; unit++)
        {
            const GLuint texture = FuseChunkPairs[c][unit][0], sampler = FuseChunkPairs[c][unit][1];
            if (bound[unit][0] != texture)
            {
                glActiveTexture(GL_TEXTURE0 + unit);
                glBindTexture(GL_TEXTURE_2D_ARRAY, texture);
                bound[unit][0] = texture;
            }
            if (bound[unit][1] != sampler)
            {
                glBindSampler(unit, sampler);
                bound[unit][1] = sampler;
            }
        }
        unitsUsed = std::max(unitsUsed, (int)FuseChunkUnits[c]);
        glUniform1ui(0, FuseChunkFirst[c]);
        glUniform1ui(1, FuseChunkFirst[c + 1]);
        glUniform1ui(2, (c == 0 ? 1u : 0u) | (c == FuseChunks - 1 ? 2u : 0u));
        glDispatchCompute(ScreenWidth/TileSize, ScreenHeight/TileSize, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
    for (int unit = 0; unit < unitsUsed; unit++)
        glBindSampler(unit, 0);
    glActiveTexture(GL_TEXTURE0);
}

// Check mode: after Compute's passes, the masks and the chunks again into a copy of ResultValue, compared word by word.
void ComputeRenderer::CheckFused(const GPU& gpu, int numPolygons, int numYSpans, bool wbuffer)
{
    // FuseCheckOut: 6 counts, the first pixel, the pixels counted, 8 slots of 13
    constexpr int maxSlots = 8, slotWords = 13, headWords = 8;
    if (!ShaderFuseCheck && !FuseCheckFailed)
    {
        const char* defines[] = {"FuseCheck"};
        std::string fileName = "shader_", name;
        std::string source = ShaderPrelude(ComputeRendererShaders::FuseCheck, defines, 1, false, false, fileName, name)
            + ComputeRendererShaders::FuseCheck;
        if (!OpenGL::CompileComputeProgram(ShaderFuseCheck, source, name, nullptr))
        {
            FuseCheckFailed = true;
            Platform::Log(Platform::LogLevel::Warn, "FUSECHECK: the compare program didn't build, nothing is compared\n");
        }
    }
    if (!ShaderFuseCheck)
        return;
    const s64 need = ComputeWorkBytes().FinalTile;
    if (!FuseCheckBuffer)
        glGenBuffers(1, &FuseCheckBuffer);
    if (FuseCheckBytes != need)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, FuseCheckBuffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)need, nullptr, GL_DYNAMIC_DRAW);
        FuseCheckBytes = need;
    }
    if (!FuseCheckOut)
    {
        glGenBuffers(1, &FuseCheckOut);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, FuseCheckOut);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (headWords + maxSlots * slotWords) * sizeof(u32), nullptr, GL_DYNAMIC_READ);
    }

    // the masks again without the cut, as mode 1 makes them
    UseProgram(ShaderClearCoarseBinMask);
    glDispatchCompute(TilesPerLine*TileLines/ClearCoarseBinMaskLocalSize, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    if (numYSpans > 0)
    {
        UseProgram(ShaderFuseBin);
        glDispatchCompute(((numPolygons + 31) / 32), ScreenWidth/CoarseTileW, ScreenHeight/CoarseTileH);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
    const u32 dispCnt = gpu.GPU3D.RenderDispCnt;
    RunFuseChunks(wbuffer, dispCnt & (1<<1), FuseCheckBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, FinalTileMemory);

    // the slots are only read as far as the count says, so they aren't cleared
    const u32 start[headWords] = {0, 0, 0, 0, 0, 0, 0xFFFFFFFF, 0};
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, FuseCheckOut);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(start), start);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, FuseCheckBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, FuseCheckOut);
    // the words the final pass reads: CheckSpork's mask
    bool secondAlways = !(OptMask & (1 << 2));
    bool antiAliasing = dispCnt & (1<<4), fog = dispCnt & (1<<7);
    u32 words = 0x7 | ((secondAlways || antiAliasing) ? 0x8 : 0) | ((secondAlways || (antiAliasing && fog)) ? 0x30 : 0);
    UseProgram(ShaderFuseCheck);
    glUniform1ui(0, words);
    glDispatchCompute(ScreenWidth/32, ScreenHeight, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    FuseCheckLog.Renders++;
    u32 result[headWords + maxSlots * slotWords];
    glBindBuffer(GL_COPY_READ_BUFFER, FuseCheckOut);
    const void* mapped = glMapBufferRange(GL_COPY_READ_BUFFER, 0, sizeof(result), GL_MAP_READ_BIT);
    if (mapped)
    {
        memcpy(result, mapped, sizeof(result));
        glUnmapBuffer(GL_COPY_READ_BUFFER);
    }
    // past MaxWorkTiles Compute's binning dropped polygons, and without polygons VariantWorkCount[0].w is the last render's count
    u32 wanted = 0;
    if (mapped && numYSpans > 0)
    {
        glBindBuffer(GL_COPY_READ_BUFFER, BinResultMemory);
        const u32* counts = (const u32*)glMapBufferRange(GL_COPY_READ_BUFFER, offsetof(BinResultHeader, VariantWorkCount),
            4 * sizeof(u32), GL_MAP_READ_BIT);
        if (counts)
        {
            wanted = counts[3];
            glUnmapBuffer(GL_COPY_READ_BUFFER);
        }
    }
    glBindBuffer(GL_COPY_READ_BUFFER, 0);
    if (!mapped)
    {
        FuseCheckLog.ReadFailed++;
        return;
    }
    const bool cut = wanted > (u32)MaxWorkTiles;
    FuseCheckLog.Cut += cut ? 1 : 0;

    bool mismatch = false;
    for (int i = 0; i < 6; i++)
        mismatch = mismatch || result[i] != 0;
    if (!mismatch)
        return;
    // Compute drew fewer polygons than the fused pass, so the words differ by design: counted apart, no FUSEDIFF
    if (cut)
    {
        FuseCheckLog.CutMismatched++;
        return;
    }
    for (int i = 0; i < 6; i++)
        FuseCheckLog.Words[i] += result[i];
    FuseCheckLog.Mismatched++;
    if (FuseCheckLog.FirstX < 0)
    {
        FuseCheckLog.FirstX = (s32)(result[6] % (u32)ScreenWidth);
        FuseCheckLog.FirstY = (s32)(result[6] / (u32)ScreenWidth);
    }
    // numbered like HASH3DF (GPU3D::VCount215); attr holds the DS polygon ID (bits 24-29)
    const u32 frame = gpu.GetHashFrame() + 1;
    int slots = (int)std::min(result[7], (u32)maxSlots);
    for (int k = 0; k < slots; k++)
    {
        const u32* slot = &result[headWords + k * slotWords];
        const u32* fusedWords = slot + 1;
        const u32* compute = slot + 7;
        Platform::Log(Platform::LogLevel::Info, "FUSEDIFF frame=%u x=%u y=%u pixels=%u chunks=%d "
            "fused=%08x,%08x,%08x,%08x,%08x,%08x compute=%08x,%08x,%08x,%08x,%08x,%08x polyid=%u,%u/%u,%u\n",
            frame, slot[0] % (u32)ScreenWidth, slot[0] / (u32)ScreenWidth, result[7], FuseChunks,
            fusedWords[0], fusedWords[1], fusedWords[2], fusedWords[3], fusedWords[4], fusedWords[5],
            compute[0], compute[1], compute[2], compute[3], compute[4], compute[5],
            (fusedWords[2] >> 24) & 0x3F, (fusedWords[5] >> 24) & 0x3F, (compute[2] >> 24) & 0x3F, (compute[5] >> 24) & 0x3F);
    }
}

// The FUSE line once a second (every build), and FUSECHECK in check mode; [now] logs what there is at once.
void ComputeRenderer::LogFuse(bool now) noexcept
{
    const s64 nowNs = SteadyNowNs();
    if (FuseLog.StartNs == 0)
        FuseLog.StartNs = nowNs;
    if (!now && nowNs - FuseLog.StartNs < 1000000000)
        return;

    const u32* n = FuseLog.Renders;
    u32 fallback = 0;
    for (int i = FuseWhy_Draw + 1; i < FuseWhy_Count; i++)
        fallback += n[i];
    if (now && n[FuseWhy_Draw] + fallback == 0)
        return;
    const s64 tileBytes = WorkTileRoom > 0 ? TileLayerBytes(WorkTileRoom) * TileLayersAlloc : 0;
    Platform::Log(Platform::LogLevel::Info, "FUSE mode=%d renders=%u overbound=%u fallback=%u clearbitmap=%u chunks=%u debug=%u "
        "unavailable=%u building=%u rchunks=%.2f maxchunks=%d pairs=%d units=%d kinds=0x%02x tilemem=%lld\n", FuseWanted,
        n[FuseWhy_Draw], FuseLog.Overbound, fallback, n[FuseWhy_ClearBitmap], n[FuseWhy_Chunks], n[FuseWhy_Debug],
        n[FuseWhy_Unavailable], n[FuseWhy_Building], n[FuseWhy_Draw] ? (double)FuseLog.Chunks / n[FuseWhy_Draw] : 0.0,
        FuseLog.MaxChunks, FuseLog.MaxPairs, FuseUnits, FuseLog.Kinds, (long long)tileBytes);
    if (FuseMode() == 2)
    {
        const auto& c = FuseCheckLog;
        Platform::Log(Platform::LogLevel::Info, "FUSECHECK renders=%u mismatched=%u color0=%u depth0=%u attr0=%u color1=%u depth1=%u "
            "attr1=%u first=%d,%d readfailed=%u cut=%u cutmismatched=%u\n", c.Renders, c.Mismatched, c.Words[0], c.Words[1],
            c.Words[2], c.Words[3], c.Words[4], c.Words[5], c.FirstX, c.FirstY, c.ReadFailed, c.Cut, c.CutMismatched);
    }
    FuseLog = {};
    FuseLog.StartNs = nowNs;
    FuseCheckLog = {};
}

}
