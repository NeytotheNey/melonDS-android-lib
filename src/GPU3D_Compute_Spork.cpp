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

// SporkGL, a mode of the compute renderer (GPU::SporkGL; GPU3D_Compute.h has the overview)

#include "GPU3D_Compute.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "GPU.h"
#include "Platform.h"

#include "GPU3D_Compute_SporkShaders.h"

namespace melonDS
{

static s64 SporkNowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Greg: SporkGL's per-frame sequencer, InterpSpans, the hull draws, the final pass and the barriers between them
void ComputeRenderer::Greg::RunFrame(ComputeRenderer& r, GPU& gpu, int numPolygons, int numSetupIndices, int numYSpans,
    const Variant* variants, const MetaUniform& meta)
{
    bool wbuffer = false;
    if (numYSpans > 0)
    {
        wbuffer = gpu.GPU3D.RenderPolygonRAM[0]->WBuffer;
        // Compute's InterpSpans, with its bindings (RenderFrame's GPU::ComputeSSBO comment)
        r.BeginGPUTimer(ComputePass::Interp);
        glBindImageTexture(0, r.YSpanIndicesTexture, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA16UI);
        if (r.SetupSSBO)
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, r.YSpanIndicesTextureMemory);
        r.UseProgram(r.ShaderInterpXSpans[wbuffer]);
        glDispatchCompute((numSetupIndices + 31) / 32, 1, 1);
        // the fragment shader reads the X spans as storage
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        // computesync and computetimers count it as bin, the pass it stands in for
        if (r.SporkRowBinned)
            r.BeginGPUTimer(ComputePass::Bin);
        r.RunSporkRowBin(numSetupIndices);
    }

    // a render without polygons is the clear and the final pass, without Compute's work buffers
    r.BeginGPUTimer(ComputePass::Rast);
    r.DrawSpork(numPolygons, variants, wbuffer, meta);
#ifdef MELONADE_DEBUG_TOOLS
    r.SlowLap(r.Slow.Rast);
#endif
    // The final pass reads targets with texelFetch, which needs no barrier for draw writes.
    r.RunFinalPass(gpu, true);
}

// Greg's employee record, kept on purpose: nothing reads it.
class GregEmployeeRecord
{
public:
    static constexpr const char* Lines[] =
    {
        "melonadeDS Employee Directory",
        "Name: Greg",
        "Position: Sequencer",
        "Department: Rendering",
        "Employee ID: 001",
        "Salary: 0 bytes",
        "Benefits: Access to shared memory",
        "Probation period: Until the benchmarks come back",
        "Employment status: Active",
        "Performance reviews will be measured exclusively in milliseconds.",
    };
};

// GPU::SporkGL turned on adds SporkGL's steps to the batch; turned off, its programs and targets go.
void ComputeRenderer::UpdateSporkMode(const GPU& gpu) noexcept
{
    const bool deferred = DefersComputeWork();
    const bool wasOn = SporkWanted != 0;
    SporkWanted = std::clamp(gpu.SporkGL, 0, 4);
    if (SporkWanted == 0)
    {
        if (wasOn)
        {
            DeleteSporkObjects();
            // a failed allocation in SporkGL mode doesn't leave Compute without its work buffers
            AllocRetryIn = AllocRetryWait = 0;
        }
        SporkFailed = false;
        return;
    }
    // the first SPORK line after it's turned on again counts only its own renders
    if (!wasOn)
        SporkLog = {};
    const bool everyRender = SporkWanted == 2 || gpu.ComputeCheck > 0;
    if (!deferred && DefersComputeWork() && !everyRender)
        ComputeWorkFreeAsked = true;
    // the batch's first step decides by itself
    if (SporkFailed || ShaderStepIdx == 0)
        return;
    if (!SporkBatch)
        SporkBatch = true;
    else if (!SporkReady && ShaderStepIdx >= ShaderStepCount())
        ShaderStepIdx = 33;
    else
        return;
    // a finished batch resumes at SporkGL's first step, whose COMPSHADER line counts only them
    if (ShaderStepIdx == 33)
    {
        ShaderBatch = {};
        ShaderBatchNs = 0;
        BatchFailures = 0;
    }
}

// Session fallback: one Warn line, then Compute's passes draw until GPU::SporkGL goes to 0.
void ComputeRenderer::FailSpork(const char* why)
{
    Platform::Log(Platform::LogLevel::Warn, "SporkGL unavailable: %s. Drawing with Compute\n", why);
    SporkFailed = true;
    DeleteSporkObjects();
}

// Delete only what exists, and clear shared program names after deleting (DeleteShaders).
static void DeleteProgram(GLuint& program) noexcept
{
    if (program)
        glDeleteProgram(program);
    program = 0;
}

void ComputeRenderer::DeleteSporkPrograms() noexcept
{
    for (auto& programs : ShaderSpork)
    {
        for (GLuint& program : programs)
            DeleteProgram(program);
    }
    for (GLuint& program : ShaderSporkFinal)
        DeleteProgram(program);
    DeleteProgram(ShaderSporkCheck);
    SporkCheckFailed = false;
    SporkReady = false;
#ifdef MELONADE_DEBUG_TOOLS
    // a new program can get a deleted one's name, and its first dispatch counts again (COMPSLOW)
    DispatchedPrograms.clear();
#endif
}

void ComputeRenderer::DeleteSporkObjects() noexcept
{
    DeleteSporkPrograms();
    if (SporkTex[0])
        glDeleteTextures(4, SporkTex);
    std::fill(std::begin(SporkTex), std::end(SporkTex), 0);
    if (SporkFramebuffer)
        glDeleteFramebuffers(1, &SporkFramebuffer);
    if (SporkVertexArray)
    {
        glDeleteVertexArrays(1, &SporkVertexArray);
        glDeleteBuffers(1, &SporkVertexBuffer);
        glDeleteBuffers(1, &SporkIndexBuffer);
    }
    if (SporkPolygonTex)
    {
        glDeleteTextures(1, &SporkPolygonTex);
        glDeleteBuffers(1, &SporkVariantBuffer);
    }
    if (SporkCheckBuffer)
        glDeleteBuffers(1, &SporkCheckBuffer);
    DeleteSporkRowBin();
    SporkFramebuffer = SporkVertexArray = SporkVertexBuffer = SporkIndexBuffer = SporkPolygonTex = SporkVariantBuffer = SporkCheckBuffer = 0;
}

// Row bin pass and ranges, deleted separately from DeleteSporkPrograms; nothing exists with the path off.
void ComputeRenderer::DeleteSporkRowBin() noexcept
{
    DeleteProgram(ShaderSporkRowBin);
    if (SporkRowBinTex)
    {
        glDeleteTextures(1, &SporkRowBinTex);
        glDeleteBuffers(1, &SporkRowBinBuffer);
    }
    SporkRowBinTex = SporkRowBinBuffer = 0;
}

// FinalPass reading SporkGL's targets for ResultValue; false if a read is missing, so a changed FinalPass fails closed.
static bool MakeFinalFromTextures(std::string& out)
{
    using namespace ComputeRendererShaders;
    if (FinalPass.compare(0, ResultBuffer.size(), ResultBuffer) != 0)
        return false;
    std::string body = FinalPass.substr(ResultBuffer.size());
    static const char* const reads[][2] =
    {
        {"uvec2(ResultValue[resultOffset+int(ResultColorStart)], ResultValue[resultOffset+FramebufferStride+int(ResultColorStart)])",
            "texelFetch(ResultColorTex, ivec2(gl_GlobalInvocationID.xy), 0).xy"},
        {"uvec2(ResultValue[resultOffset+int(ResultDepthStart)], ResultValue[resultOffset+FramebufferStride+int(ResultDepthStart)])",
            "texelFetch(ResultDepthTex, ivec2(gl_GlobalInvocationID.xy), 0).xy"},
        {"uvec2(ResultValue[resultOffset+int(ResultAttrStart)], ResultValue[resultOffset+FramebufferStride+int(ResultAttrStart)])",
            "texelFetch(ResultAttrTex, ivec2(gl_GlobalInvocationID.xy), 0).xy"},
        {"ResultValue[resultOffset-1+int(ResultAttrStart)]", "texelFetch(ResultAttrTex, ivec2(gl_GlobalInvocationID.xy) + ivec2(-1, 0), 0).x"},
        {"ResultValue[resultOffset-1+int(ResultDepthStart)]", "texelFetch(ResultDepthTex, ivec2(gl_GlobalInvocationID.xy) + ivec2(-1, 0), 0).x"},
        {"ResultValue[resultOffset+1+int(ResultAttrStart)]", "texelFetch(ResultAttrTex, ivec2(gl_GlobalInvocationID.xy) + ivec2(1, 0), 0).x"},
        {"ResultValue[resultOffset+1+int(ResultDepthStart)]", "texelFetch(ResultDepthTex, ivec2(gl_GlobalInvocationID.xy) + ivec2(1, 0), 0).x"},
        {"ResultValue[resultOffset-ScreenWidth+int(ResultAttrStart)]", "texelFetch(ResultAttrTex, ivec2(gl_GlobalInvocationID.xy) + ivec2(0, -1), 0).x"},
        {"ResultValue[resultOffset-ScreenWidth+int(ResultDepthStart)]", "texelFetch(ResultDepthTex, ivec2(gl_GlobalInvocationID.xy) + ivec2(0, -1), 0).x"},
        {"ResultValue[resultOffset+ScreenWidth+int(ResultAttrStart)]", "texelFetch(ResultAttrTex, ivec2(gl_GlobalInvocationID.xy) + ivec2(0, 1), 0).x"},
        {"ResultValue[resultOffset+ScreenWidth+int(ResultDepthStart)]", "texelFetch(ResultDepthTex, ivec2(gl_GlobalInvocationID.xy) + ivec2(0, 1), 0).x"},
    };
    for (const auto& read : reads)
    {
        size_t pos = body.find(read[0]);
        if (pos == std::string::npos || body.find(read[0], pos + 1) != std::string::npos)
            return false;
        body.replace(pos, strlen(read[0]), read[1]);
    }
    if (body.find("ResultValue") != std::string::npos)
        return false;
    out = FinalFromTexturesHead + body;
    return true;
}

// One SporkGL batch step: a program per Rasterise program, then the 8 final variants; failure is the fallback.
void ComputeRenderer::CompileSporkStep(int step)
{
    if (SporkFailed)
        return;
    if (step == 0)
    {
        if (!HasFramebufferFetch)
        {
            FailSpork("no GL_EXT_shader_framebuffer_fetch");
            return;
        }
        if (MaxFragmentSSBOs < 1)
        {
            char why[96];
            snprintf(why, sizeof(why), "GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS is %d, it needs 1", MaxFragmentSSBOs);
            FailSpork(why);
            return;
        }
        // GPU::SporkBatchDraws: set, it decides; -1 batches on Adreno only
        if (SporkBatchDrawsWanted >= 0)
        {
            SporkBatched = SporkBatchDrawsWanted == 1;
            SporkBatchWhy = SporkBatched ? "1:switch" : "0:switch";
        }
        else
        {
            SporkBatched = IsAdreno;
            SporkBatchWhy = IsAdreno ? "1:gpu" : "0:gpu";
        }
        PickSporkRowBin();
        if (SporkFailed)
            return;
    }

    if (step < SporkKind_Count * 2)
    {
        if (!CompileSporkProgram(step) && !UnbatchSporkPrograms(step))
        {
            FailSpork("a program didn't build (the error before this has its log)");
            return;
        }
    }
    else if (!CompileSporkFinal(step - SporkKind_Count * 2))
        return;

    if (step == SporkSteps - 1)
    {
        if (MakeSporkTargets())
        {
            SporkReady = true;
            // the SPORKMEM line for the new targets
            SporkMemPending = true;
        }
    }
}

// Decide row binning at the programs' first step; a texel per X span must fit the texture buffer limit.
void ComputeRenderer::PickSporkRowBin()
{
    const bool byDefault = SporkRowBinWanted < 0;
    SporkRowBinned = byDefault || SporkRowBinWanted == 1;
    SporkRowBinWhy = byDefault ? "1:default" : SporkRowBinned ? "1:switch" : "0:switch";
    if (SporkRowBinned && (s64)YSpanIndices.size() > (s64)MaxTexBufferSize)
    {
        Platform::Log(Platform::LogLevel::Warn, "SporkGL row bins unavailable: %d X spans can pass GL_MAX_TEXTURE_BUFFER_SIZE %d. "
            "SporkGL bins per fragment\n", (int)YSpanIndices.size(), (int)MaxTexBufferSize);
        SporkRowBinned = false;
        SporkRowBinWhy = "0:limit";
    }
    // a new batch builds the pass again, and with the path off nothing of it is kept
    DeleteSporkRowBin();
    if (!SporkRowBinned)
        return;
    const char* defines[] = {"SporkRowBin"};
    std::string fileName = "shader_", name;
    std::string source = ShaderPrelude(ComputeRendererShaders::SporkRowBin, defines, 1, false, false, fileName, name)
        + ComputeRendererShaders::SporkRowBin;
    if (OpenGL::CompileComputeProgram(ShaderSporkRowBin, source, name, UseShaderCache ? &ShaderBatch : nullptr))
        return;
    if (!byDefault)
    {
        FailSpork("the row bin program didn't build (the error before this has its log)");
        return;
    }
    Platform::Log(Platform::LogLevel::Warn,
        "SporkGL row bins unavailable: its pass didn't build (the error before this has its log). SporkGL bins per fragment\n");
    SporkRowBinned = false;
    SporkRowBinWhy = "0:fallback";
}

// the program of step (CompileSporkStep), batched or not by SporkBatched. false if it didn't build
bool ComputeRenderer::CompileSporkProgram(int step)
{
    // the Rasterise programs' defines (CompileShaderStep 5 to 20), in SporkKind order
    static const char* const kinds[SporkKind_Count][2] =
    {
        {"NoTexture", nullptr}, {"NoTexture", "Toon"}, {"NoTexture", "Highlight"},
        {"UseTexture", "Decal"}, {"UseTexture", "Modulate"}, {"UseTexture", "Toon"}, {"UseTexture", "Highlight"},
        {"ShadowMask", nullptr},
    };
    int kind = step / 2, w = step % 2;
    const char* defines[7] = {"SporkGL", "Rasterise", w ? "WBuffer" : "ZBuffer", kinds[kind][0], kinds[kind][1]};
    size_t numDefines = kinds[kind][1] ? 5 : 4;
    // batched draws: the programs have their own source, so the shader cache keeps them apart
    if (SporkBatched)
        defines[numDefines++] = "SporkBatchDraws";
    if (SporkRowBinned)
        defines[numDefines++] = "SporkRowBin";
    std::string fileName = "shader_", name;
    std::string fragment = ShaderPrelude(ComputeRendererShaders::SporkFragment, defines, numDefines, true, true, fileName, name)
        + ComputeRendererShaders::SporkFragment;
    // GPU::SporkGL 4: the first program fails to build, which tests the session fallback
    if (SporkWanted == 4 && step == 0)
        fragment += "\n#error sporkgl=4 makes this program fail on purpose\n";
    std::string vertex = "#version 320 es\nprecision highp float;\nprecision highp int;\n#define ScreenWidth "
        + std::to_string(ScreenWidth) + "\n#define ScreenHeight " + std::to_string(ScreenHeight) + "\n#define MaxVariants "
        + std::to_string(MaxVariants) + "\n" + (SporkBatched ? "#define SporkBatchDraws\n" : "")
        + ComputeRendererShaders::SporkVertex;
    OpenGL::ShaderCacheStats* cache = UseShaderCache ? &ShaderBatch : nullptr;
    if (!OpenGL::CompileVertexFragmentProgram(ShaderSpork[kind][w], vertex, fragment, name, {}, {}, cache))
        return false;
    // -1 in a program without the uniform, which glUniform leaves alone
    SporkColorDitherLoc[kind][w] = glGetUniformLocation(ShaderSpork[kind][w], "ColorDither");
    SporkColorDitherSet[kind][w] = -1;
    return true;
}

// A batched program failed: rebuild per variant with one Warn line; false if batching was forced.
bool ComputeRenderer::UnbatchSporkPrograms(int step)
{
    if (!SporkBatched || SporkBatchDrawsWanted >= 0)
        return false;
    Platform::Log(Platform::LogLevel::Warn,
        "SporkGL batched draws unavailable: a batched program didn't build (the error before this has its log). SporkGL draws per variant\n");
    DeleteSporkPrograms();
    SporkBatched = false;
    SporkBatchWhy = "0:fallback";
    for (int s = 0; s <= step; s++)
    {
        if (!CompileSporkProgram(s))
            return false;
    }
    return true;
}

// The final pass variant (bit 2 AA, bit 1 fog, bit 0 edge marking) that reads SporkGL's targets.
bool ComputeRenderer::CompileSporkFinal(int variant)
{
    std::string body;
    if (!MakeFinalFromTextures(body))
    {
        FailSpork("FinalPass's ResultValue reads aren't where FinalFromTextures expects them");
        return false;
    }
    const char* defines[5];
    size_t numDefines = 0;
    defines[numDefines++] = "FinalPass";
    if (variant & 4)
        defines[numDefines++] = "AntiAliasing";
    if (variant & 1)
        defines[numDefines++] = "EdgeMarking";
    if (variant & 2)
        defines[numDefines++] = "Fog";
    defines[numDefines++] = "FinalFromTextures";
    std::string fileName = "shader_", name;
    std::string source = ShaderPrelude(body, defines, numDefines, false, false, fileName, name) + body;
    if (!OpenGL::CompileComputeProgram(ShaderSporkFinal[variant], source, name, UseShaderCache ? &ShaderBatch : nullptr))
    {
        FailSpork("a final pass program didn't build (the error before this has its log)");
        return false;
    }
    return true;
}

// The targets, their framebuffer, the hull vertex array and the vertex shader's views.
bool ComputeRenderer::MakeSporkTargets()
{
    // the errors checked below are these allocations', not an older call's
    for (int i = 0; i < 16 && glGetError() != GL_NO_ERROR; i++) {}

    glDeleteTextures(4, SporkTex);
    glGenTextures(4, SporkTex);
    for (int i = 0; i < 4; i++)
    {
        glBindTexture(GL_TEXTURE_2D, SporkTex[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, i < 3 ? GL_RG32UI : GL_R32UI, ScreenWidth, ScreenHeight);
        // an integer texture is only complete with NEAREST, and the final pass reads three of them
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }

    if (!SporkVertexArray)
    {
        GLint prevVertexArray = 0, prevArrayBuffer = 0;
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVertexArray);
        glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevArrayBuffer);
        glGenVertexArrays(1, &SporkVertexArray);
        glGenBuffers(1, &SporkVertexBuffer);
        glGenBuffers(1, &SporkIndexBuffer);
        glBindVertexArray(SporkVertexArray);
        glBindBuffer(GL_ARRAY_BUFFER, SporkVertexBuffer);
        glEnableVertexAttribArray(0);
        glVertexAttribIPointer(0, 3, GL_INT, 3 * sizeof(s32), nullptr);
        // the index buffer's binding is the vertex array's
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, SporkIndexBuffer);
        glBindVertexArray((GLuint)prevVertexArray);
        glBindBuffer(GL_ARRAY_BUFFER, (GLuint)prevArrayBuffer);
    }
    // At most 4096 polygons of 10 texels fit every GLES 3.2 texture buffer, and the 4 KiB table fits a uniform block.
    if (!SporkPolygonTex)
    {
        glGenTextures(1, &SporkPolygonTex);
        glGenBuffers(1, &SporkVariantBuffer);
        glBindBuffer(GL_UNIFORM_BUFFER, SporkVariantBuffer);
        glBufferData(GL_UNIFORM_BUFFER, MaxVariants * 4 * sizeof(float), nullptr, GL_STREAM_DRAW);
    }
    // for every batch, as ResizeTargets can give RenderPolygonMemory new storage before one
    glBindTexture(GL_TEXTURE_BUFFER, SporkPolygonTex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_R32UI, RenderPolygonMemory);
    // GPU::SporkRowBin's ranges, at the X spans' room; AllocXSpans keeps them at it after this
    if (SporkRowBinned)
    {
        if (!SporkRowBinTex)
        {
            glGenTextures(1, &SporkRowBinTex);
            glGenBuffers(1, &SporkRowBinBuffer);
        }
        glBindBuffer(GL_TEXTURE_BUFFER, SporkRowBinBuffer);
        glBufferData(GL_TEXTURE_BUFFER, (GLsizeiptr)std::max(XSpanRoom, 1) * 4, nullptr, GL_DYNAMIC_DRAW);
        glBindTexture(GL_TEXTURE_BUFFER, SporkRowBinTex);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_R32UI, SporkRowBinBuffer);
    }
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    if (glGetError() != GL_NO_ERROR)
    {
        FailSpork("its targets or vertex buffers couldn't be allocated");
        return false;
    }

    if (!SporkFramebuffer)
        glGenFramebuffers(1, &SporkFramebuffer);
    GLint prevFramebuffer = 0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevFramebuffer);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, SporkFramebuffer);
    static const GLenum attachments[4] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3};
    for (int i = 0; i < 4; i++)
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, attachments[i], GL_TEXTURE_2D, SporkTex[i], 0);
    // framebuffer state, so once here rather than at every render
    glDrawBuffers(4, attachments);
    GLenum status = glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)prevFramebuffer);
    if (status != GL_FRAMEBUFFER_COMPLETE)
    {
        char why[96];
        snprintf(why, sizeof(why), "its targets' framebuffer is incomplete (0x%04x) at %dx%d", status, ScreenWidth, ScreenHeight);
        FailSpork(why);
        return false;
    }
    return true;
}

// The box: x from XMin - 1 to XMax + 2, rows YTop to YBot, two triangles with the old diagonal.
static int SetSporkBox(int polygon, s32 xmin, s32 xmax, s32 ytop, s32 ybot, s32* vertex) noexcept
{
    s32 x0 = xmin - 1, x1 = std::max(xmax + 2, x0);
    const s32 corners[4][2] = {{x1, ytop}, {x1, ybot}, {x0, ybot}, {x0, ytop}};
    for (int v = 0; v < 4; v++)
    {
        vertex[v * 3] = corners[v][0];
        vertex[v * 3 + 1] = corners[v][1];
        vertex[v * 3 + 2] = polygon;
    }
    return 4;
}

// A polygon's corners after the setup loop: its hull if usable, else its box, then its triangles.
void ComputeRenderer::SetSporkGeometry(int polygon, const Polygon& poly) noexcept
{
    const s32 (*positions)[2] = SporkPositions[polygon];
    // the rows as the setup loop finds them, before a flat polygon's YBot++
    s32 ytop = ScreenHeight, ybot = 0;
    for (u32 k = 0; k < poly.NumVertices; k++)
    {
        ytop = std::min(positions[k][1], ytop);
        ybot = std::max(positions[k][1], ybot);
    }
    SporkFirstIndex[polygon] = SporkIndexCount;
    SporkFirstVertex[polygon] = SporkVertexCount;
    s32* vertex = &SporkVertices[SporkVertexCount * 3];
    int count = SetSporkHull(polygon, poly, positions, ytop, ybot, vertex);
    if (count == 0)
    {
        const RenderPolygon& rp = RenderPolygons[polygon];
        count = SetSporkBox(polygon, rp.XMin, rp.XMax, rp.YTop, rp.YBot, vertex);
    }
    u16* index = &SporkIndices[SporkIndexCount];
    for (int k = 1; k + 1 < count; k++)
    {
        *index++ = (u16)SporkVertexCount;
        *index++ = (u16)(SporkVertexCount + (u32)k);
        *index++ = (u16)(SporkVertexCount + (u32)k + 1);
    }
    SporkVertexCount += (u32)count;
    SporkIndexCount += 3 * (u32)(count - 2);
}

static s64 HullCross(const s32* o, const s32* a, const s32* b) noexcept
{
    return (s64)(a[0] - o[0]) * (b[1] - o[1]) - (s64)(a[1] - o[1]) * (b[0] - o[0]);
}

int ComputeRenderer::SetSporkHull(int polygon, const Polygon& poly, const s32 (*positions)[2], s32 ytop, s32 ybot,
    s32* vertex) noexcept
{
    const int n = (int)poly.NumVertices;
    if (ybot == ytop || positions[poly.VTop][1] != ytop || positions[poly.VBottom][1] != ybot)
        return 0;
    s32 xmin = positions[0][0], xmax = positions[0][0];
    s64 lag = 0; // the largest |dX| * ylen of an edge, L * 2^18 above
    for (int k = 0; k < n; k++)
    {
        const s32* a = positions[k];
        const s32* b = positions[(k + 1) % n];
        xmin = std::min(xmin, a[0]);
        xmax = std::max(xmax, a[0]);
        lag = std::max(lag, (s64)std::abs(b[0] - a[0]) * std::abs(b[1] - a[1]));
    }
    if (xmax - xmin >= 4096 || ybot - ytop >= 4096)
        return 0;
    const s32 growX = 2 + (s32)((lag + (1 << 16) + (1 << 18) - 1) >> 18), growY = 1;

    // the hull, Andrew's monotone chain: counter-clockwise (a positive cross), no collinear corners
    s32 sorted[10][2];
    for (int k = 0; k < n; k++)
    {
        int at = k;
        while (at > 0 && (sorted[at - 1][0] > positions[k][0]
            || (sorted[at - 1][0] == positions[k][0] && sorted[at - 1][1] > positions[k][1])))
        {
            sorted[at][0] = sorted[at - 1][0];
            sorted[at][1] = sorted[at - 1][1];
            at--;
        }
        sorted[at][0] = positions[k][0];
        sorted[at][1] = positions[k][1];
    }
    s32 hull[20][2];
    int h = 0;
    for (int k = 0; k < n; k++)
    {
        while (h >= 2 && HullCross(hull[h - 2], hull[h - 1], sorted[k]) <= 0)
            h--;
        hull[h][0] = sorted[k][0];
        hull[h][1] = sorted[k][1];
        h++;
    }
    for (int k = n - 2, lower = h + 1; k >= 0; k--)
    {
        while (h >= lower && HullCross(hull[h - 2], hull[h - 1], sorted[k]) <= 0)
            h--;
        hull[h][0] = sorted[k][0];
        hull[h][1] = sorted[k][1];
        h++;
    }
    h--; // the first corner again

    // Grown hull: Minkowski sum with the box, edges merged by angle; a 2-corner hull works the same.
    int start = 0;
    for (int k = 1; k < h; k++)
        if (hull[k][1] < hull[start][1] || (hull[k][1] == hull[start][1] && hull[k][0] < hull[start][0]))
            start = k;
    const s32 box[4][2] = {{-growX, -growY}, {growX, -growY}, {growX, growY}, {-growX, growY}};
    s32 grown[14][2];
    int m = 0;
    for (int i = 0, j = 0; i < h || j < 4;)
    {
        const s32* p = hull[(start + i) % h];
        const s32* pNext = hull[(start + i + 1) % h];
        grown[m][0] = p[0] + box[j % 4][0];
        grown[m][1] = p[1] + box[j % 4][1];
        m++;
        if (i == h)
        {
            j++;
            continue;
        }
        if (j == 4)
        {
            i++;
            continue;
        }
        const s32* q = box[j];
        const s32* qNext = box[(j + 1) % 4];
        s64 cross = (s64)(pNext[0] - p[0]) * (qNext[1] - q[1]) - (s64)(pNext[1] - p[1]) * (qNext[0] - q[0]);
        if (cross >= 0)
            i++;
        if (cross <= 0)
            j++;
    }

    // the box when it's no bigger
    s64 area2 = 0;
    for (int k = 0; k < m; k++)
        area2 += (s64)grown[k][0] * grown[(k + 1) % m][1] - (s64)grown[(k + 1) % m][0] * grown[k][1];
    const RenderPolygon& rp = RenderPolygons[polygon];
    s64 boxArea = (s64)(std::max(rp.XMax + 2, rp.XMin - 1) - (rp.XMin - 1)) * (rp.YBot - rp.YTop);
    if (area2 >= 2 * boxArea)
        return 0;

    // Triangles from the first corner do not overlap, so each pixel is drawn once; under 3 corners use the box.
    if (m < 3)
        return 0;
    for (int k = 0; k < m; k++)
    {
        vertex[k * 3] = grown[k][0];
        vertex[k * 3 + 1] = grown[k][1];
        vertex[k * 3 + 2] = polygon;
    }
    return m;
}

// Whether SporkGL draws this render, else why Compute does: no clear bitmap, no work tile cut, 32-tile bin test, no computecheck.
int ComputeRenderer::SporkFallback(const GPU& gpu, u32 totalTileBound) noexcept
{
    int why = SporkWhy_Draw;
    if (!SporkReady)
        why = SporkWhy_Unavailable;
    else if (gpu.GPU3D.RenderDispCnt & (1<<14))
        why = SporkWhy_ClearBitmap;
    else if (totalTileBound > (u32)MaxWorkTiles)
        why = SporkWhy_Tiles;
    else if (BinMode >= 2 || CoarseTileArea != 32)
        why = SporkWhy_Bin;
    else if (gpu.ComputeCheck > 0)
        why = SporkWhy_Check;
    // GPU::SporkGL 3: every other render
    else if (SporkWanted == 3 && (SporkRenders++ & 1) != 0)
        why = SporkWhy_Forced;
    SporkLog.Renders[why]++;
    return why;
}

// The program kind of a variant by blend mode, with highlight shading for toon.
int ComputeRenderer::SporkKindOf(u32 texture, u8 blendMode, bool highlight) noexcept
{
    const int toon = highlight ? SporkKind_NoTextureHighlight : SporkKind_NoTextureToon;
    const int textureToon = highlight ? SporkKind_UseTextureHighlight : SporkKind_UseTextureToon;
    const int kindNoTexture[5] = {SporkKind_NoTexture, SporkKind_NoTexture, toon, SporkKind_NoTexture, SporkKind_ShadowMask};
    const int kindUseTexture[5] = {SporkKind_UseTextureModulate, SporkKind_UseTextureDecal, textureToon, SporkKind_UseTextureDecal,
        SporkKind_ShadowMask};
    return texture == 0 ? kindNoTexture[blendMode] : kindUseTexture[blendMode];
}

// the kinds whose program samples the texture (UseTexture)
bool ComputeRenderer::SporkKindTextured(int kind) noexcept
{
    return kind >= SporkKind_UseTextureDecal && kind <= SporkKind_UseTextureHighlight;
}

// SporkRowBin: after InterpSpans and its barrier, each X span's range for the draws' texelFetch.
void ComputeRenderer::RunSporkRowBin(int numSetupIndices) noexcept
{
    if (!SporkRowBinned)
        return;
    glBindImageTexture(0, YSpanIndicesTexture, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA16UI);
    glBindImageTexture(2, SporkRowBinTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);
    UseProgram(ShaderSporkRowBin);
    glUniform1i(0, numSetupIndices);
    glDispatchCompute((numSetupIndices + 31) / 32, 1, 1);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
}

// The render's draws: targets start as DepthBlend starts a pixel, polygons draw in order; GL state is restored.
void ComputeRenderer::DrawSpork(int numPolygons, const Variant* variants, bool wbuffer, const MetaUniform& meta)
{
#ifdef MELONADE_DEBUG_TOOLS
    const s64 startNs = SporkNowNs();
    s64 uploadNs = 0;
#endif
    GLint prevFramebuffer = 0, prevVertexArray = 0, prevArrayBuffer = 0, prevViewport[4] = {};
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevFramebuffer);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVertexArray);
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevArrayBuffer);
    glGetIntegerv(GL_VIEWPORT, prevViewport);

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, SporkFramebuffer);
    glViewport(0, 0, ScreenWidth, ScreenHeight);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DITHER);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    const GLuint clear[4][4] = {{meta.ClearColor, 0, 0, 0}, {meta.ClearDepth, 0, 0, 0}, {meta.ClearAttr, 0, 0, 0}, {0, 0, 0, 0}};
    for (int i = 0; i < 4; i++)
        glClearBufferuiv(GL_COLOR, i, clear[i]);

    if (numPolygons > 0)
    {
        const bool highlight = meta.DispCnt & (1<<1);
        // batched draws: the units go in the corners before they're uploaded
        const int numDraws = SporkBatched ? PlanSporkBatches(numPolygons, variants, highlight) : 0;
#ifdef MELONADE_DEBUG_TOOLS
        const s64 uploadStartNs = SporkNowNs();
#endif
        glBindVertexArray(SporkVertexArray);
        glBindBuffer(GL_ARRAY_BUFFER, SporkVertexBuffer);
        // Orphan with new storage so the driver need not wait for the last render's draws to finish reading.
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)SporkVertexCount * 3 * sizeof(s32), SporkVertices, GL_STREAM_DRAW);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)SporkIndexCount * sizeof(u16), SporkIndices, GL_STREAM_DRAW);

        // Each variant's InvTextureSize as Rasterise sets it, with new storage as for the vertices.
        float texcoordScale = (OptMask & ComputeOpt_Small) ? 1.f / 16.f : 1.f;
        float invTextureSize[MaxVariants][4];
        for (u32 v = 0; v < meta.NumVariants; v++)
        {
            invTextureSize[v][0] = texcoordScale / variants[v].Width;
            invTextureSize[v][1] = texcoordScale / variants[v].Height;
            invTextureSize[v][2] = invTextureSize[v][3] = 0.f;
        }
        glBindBuffer(GL_UNIFORM_BUFFER, SporkVariantBuffer);
        glBufferData(GL_UNIFORM_BUFFER, sizeof(invTextureSize), nullptr, GL_STREAM_DRAW);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, (GLsizeiptr)meta.NumVariants * sizeof(invTextureSize[0]), invTextureSize);
        glBindBufferBase(GL_UNIFORM_BUFFER, 1, SporkVariantBuffer);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_BUFFER, SporkPolygonTex);
        if (SporkRowBinned)
        {
            glActiveTexture(GL_TEXTURE2);
            glBindTexture(GL_TEXTURE_BUFFER, SporkRowBinTex);
        }
#ifdef MELONADE_DEBUG_TOOLS
        uploadNs = SporkNowNs() - uploadStartNs;
#endif

        glActiveTexture(GL_TEXTURE0);
        if (SporkBatched)
            DrawSporkBatches(numDraws, variants, wbuffer, highlight);
        else
        {
            const int colorDither = ColorDither ? 1 : 0;
            GLuint prevProgram = 0, prevTexture = 0, prevSampler = 0;
            for (int first = 0; first < numPolygons;)
            {
                u32 v = RenderPolygons[first].Variant;
                int end = first + 1;
                while (end < numPolygons && RenderPolygons[end].Variant == v)
                    end++;

                const Variant& variant = variants[v];
                int kind = SporkKindOf(variant.Texture, variant.BlendMode, highlight);
                GLuint program = ShaderSpork[kind][wbuffer];
                if (variant.Texture != 0)
                {
                    if (variant.Texture != prevTexture)
                    {
                        glBindTexture(GL_TEXTURE_2D_ARRAY, variant.Texture);
                        prevTexture = variant.Texture;
                    }
                    if (variant.Sampler != prevSampler)
                    {
                        glBindSampler(0, variant.Sampler);
                        prevSampler = variant.Sampler;
                    }
                }
                if (program != prevProgram)
                {
                    UseProgram(program);
                    prevProgram = program;
                }
                if (SporkColorDitherSet[kind][wbuffer] != colorDither)
                {
                    glUniform1ui(SporkColorDitherLoc[kind][wbuffer], (GLuint)colorDither);
                    SporkColorDitherSet[kind][wbuffer] = colorDither;
                }
                glDrawElements(GL_TRIANGLES, (GLsizei)(SporkFirstIndex[end] - SporkFirstIndex[first]), GL_UNSIGNED_SHORT,
                    (const void*)(uintptr_t)(SporkFirstIndex[first] * sizeof(u16)));
                SporkLog.Draws++;
                first = end;
            }
            glBindSampler(0, 0);
        }
    }

    // the stencil and prevIsShadowMask aren't read after the render
    const GLenum stencilTarget = GL_COLOR_ATTACHMENT3;
    glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &stencilTarget);

    glBindVertexArray((GLuint)prevVertexArray);
    glBindBuffer(GL_ARRAY_BUFFER, (GLuint)prevArrayBuffer);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)prevFramebuffer);
    glViewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);
#ifdef MELONADE_DEBUG_TOOLS
    SporkLog.UploadNs += uploadNs;
    SporkLog.DrawNs += SporkNowNs() - startNs - uploadNs;
    SporkLog.Vertices += SporkVertexCount;
#endif
}

// a corner's z: the polygon's index in bits 0 to 15, its texture unit in a batched draw above them
static_assert(PolygonRAMSize <= 0x10000, "a polygon's index wouldn't fit in a corner's bits 0 to 15");

// Batched draws: one per run of one program kind, ended when a texture pair needs a unit past the limit.
int ComputeRenderer::PlanSporkBatches(int numPolygons, const Variant* variants, bool highlight) noexcept
{
    static_assert(SporkMaxBatchUnits == 8, "SporkTexel (GPU3D_Compute_SporkShaders.h) has a case for each of 8 units");
    int numDraws = 0, drawKind = -1, used = 0;
    GLuint pairs[SporkMaxBatchUnits][2] {};
    for (int p = 0; p < numPolygons; p++)
    {
        const Variant& variant = variants[RenderPolygons[p].Variant];
        const int kind = SporkKindOf(variant.Texture, variant.BlendMode, highlight);
        if (kind != drawKind)
        {
            SporkDrawFirst[numDraws++] = (u16)p;
            drawKind = kind;
            used = 0;
        }
        int unit = 0;
        if (SporkKindTextured(kind))
        {
            while (unit < used && (pairs[unit][0] != variant.Texture || pairs[unit][1] != variant.Sampler))
                unit++;
            if (unit == used)
            {
                if (used == SporkMaxBatchUnits)
                {
                    SporkDrawFirst[numDraws++] = (u16)p;
                    unit = used = 0;
                }
                pairs[unit][0] = variant.Texture;
                pairs[unit][1] = variant.Sampler;
                used++;
            }
        }
        SporkUnit[p] = (u8)unit;
        // unit 0's z is the polygon's index already: SetSporkGeometry writes it at every render
        if (unit != 0)
        {
            for (u32 k = SporkFirstVertex[p]; k < SporkFirstVertex[p + 1]; k++)
                SporkVertices[k * 3 + 2] = p | (unit << 16);
        }
    }
    SporkDrawFirst[numDraws] = (u16)numPolygons;
    return numDraws;
}

// Draw each batch with its kind's program and texture pairs on units from SporkFirstBatchUnit.
void ComputeRenderer::DrawSporkBatches(int numDraws, const Variant* variants, bool wbuffer, bool highlight)
{
    const int colorDither = ColorDither ? 1 : 0;
    GLuint prevProgram = 0;
    // the texture and sampler this render put on each unit, 0 for none yet
    GLuint bound[SporkMaxBatchUnits][2] {};
    int unitsUsed = 0;
    for (int d = 0; d < numDraws; d++)
    {
        const int first = SporkDrawFirst[d], end = SporkDrawFirst[d + 1];
        const Variant& firstVariant = variants[RenderPolygons[first].Variant];
        const int kind = SporkKindOf(firstVariant.Texture, firstVariant.BlendMode, highlight);
        for (int p = first; p < end && SporkKindTextured(kind); p++)
        {
            const Variant& variant = variants[RenderPolygons[p].Variant];
            const int unit = SporkUnit[p];
            if (bound[unit][0] != variant.Texture)
            {
                glActiveTexture(GL_TEXTURE0 + SporkFirstBatchUnit + unit);
                glBindTexture(GL_TEXTURE_2D_ARRAY, variant.Texture);
                bound[unit][0] = variant.Texture;
            }
            if (bound[unit][1] != variant.Sampler)
            {
                glBindSampler(SporkFirstBatchUnit + unit, variant.Sampler);
                bound[unit][1] = variant.Sampler;
            }
            unitsUsed = std::max(unitsUsed, unit + 1);
        }
        const GLuint program = ShaderSpork[kind][wbuffer];
        if (program != prevProgram)
        {
            UseProgram(program);
            prevProgram = program;
        }
        if (SporkColorDitherSet[kind][wbuffer] != colorDither)
        {
            glUniform1ui(SporkColorDitherLoc[kind][wbuffer], (GLuint)colorDither);
            SporkColorDitherSet[kind][wbuffer] = colorDither;
        }
        glDrawElements(GL_TRIANGLES, (GLsizei)(SporkFirstIndex[end] - SporkFirstIndex[first]), GL_UNSIGNED_SHORT,
            (const void*)(uintptr_t)(SporkFirstIndex[first] * sizeof(u16)));
        SporkLog.Draws++;
    }
    for (int unit = 0; unit < unitsUsed; unit++)
        glBindSampler(SporkFirstBatchUnit + unit, 0);
    glActiveTexture(GL_TEXTURE0);
}

// the color, depth and attr targets on texture units 0 to 2
void ComputeRenderer::BindSporkTextures() noexcept
{
    for (int i = 0; i < 3; i++)
    {
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, SporkTex[i]);
    }
    glActiveTexture(GL_TEXTURE0);
}

// Check mode: compare SporkGL's targets with ResultValue word by word and log the first 8 mismatches.
void ComputeRenderer::CheckSpork(u32 dispCnt, u32 frame)
{
    // SporkCheckBuffer in the shader: 6 counts, the first pixel, the pixels counted, 8 slots of 13
    constexpr int maxSlots = 8, slotWords = 13, headWords = 8;
    if (!ShaderSporkCheck && !SporkCheckFailed)
    {
        const char* defines[] = {"SporkCheck"};
        std::string fileName = "shader_", name;
        std::string source = ShaderPrelude(ComputeRendererShaders::SporkCheck, defines, 1, false, false, fileName, name)
            + ComputeRendererShaders::SporkCheck;
        if (!OpenGL::CompileComputeProgram(ShaderSporkCheck, source, name, nullptr))
        {
            SporkCheckFailed = true;
            Platform::Log(Platform::LogLevel::Warn, "SPORKCHECK: the compare program didn't build, nothing is compared\n");
        }
    }
    if (!ShaderSporkCheck)
        return;
    if (!SporkCheckBuffer)
    {
        glGenBuffers(1, &SporkCheckBuffer);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, SporkCheckBuffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (headWords + maxSlots * slotWords) * sizeof(u32), nullptr, GL_DYNAMIC_READ);
    }
    // the slots are only read as far as the count says, so they aren't cleared
    const u32 start[headWords] = {0, 0, 0, 0, 0, 0, 0xFFFFFFFF, 0};
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, SporkCheckBuffer);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(start), start);
    // binding 4 is the attribute tile layer's when there is one, which every render binds again
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, SporkCheckBuffer);
    BindSporkTextures();

    // GPU::ComputeOpt bit 2, OptSecondLayer in the shaders
    bool secondAlways = !(OptMask & (1 << 2));
    bool antiAliasing = dispCnt & (1<<4), fog = dispCnt & (1<<7);
    u32 words = 0x7 | ((secondAlways || antiAliasing) ? 0x8 : 0) | ((secondAlways || (antiAliasing && fog)) ? 0x30 : 0);
    UseProgram(ShaderSporkCheck);
    glUniform1ui(0, words);
    glDispatchCompute(ScreenWidth/32, ScreenHeight, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    SporkCheckLog.Renders++;
    u32 result[headWords + maxSlots * slotWords];
    glBindBuffer(GL_COPY_READ_BUFFER, SporkCheckBuffer);
    const void* mapped = glMapBufferRange(GL_COPY_READ_BUFFER, 0, sizeof(result), GL_MAP_READ_BIT);
    if (mapped)
    {
        memcpy(result, mapped, sizeof(result));
        glUnmapBuffer(GL_COPY_READ_BUFFER);
    }
    glBindBuffer(GL_COPY_READ_BUFFER, 0);
    if (!mapped)
    {
        SporkCheckLog.ReadFailed++;
        return;
    }

    bool mismatch = false;
    for (int i = 0; i < 6; i++)
    {
        SporkCheckLog.Words[i] += result[i];
        mismatch = mismatch || result[i] != 0;
    }
    if (!mismatch)
        return;
    SporkCheckLog.Mismatched++;
    if (SporkCheckLog.FirstX < 0)
    {
        SporkCheckLog.FirstX = (s32)(result[6] % (u32)ScreenWidth);
        SporkCheckLog.FirstY = (s32)(result[6] / (u32)ScreenWidth);
    }
    // One line per pixel that got a slot; attr holds the DS polygon ID (bits 24-29), not the polygon index.
    int slots = (int)std::min(result[7], (u32)maxSlots);
    for (int k = 0; k < slots; k++)
    {
        const u32* slot = &result[headWords + k * slotWords];
        const u32* spork = slot + 1;
        const u32* compute = slot + 7;
        Platform::Log(Platform::LogLevel::Info, "SPORKDIFF frame=%u x=%u y=%u pixels=%u "
            "spork=%08x,%08x,%08x,%08x,%08x,%08x compute=%08x,%08x,%08x,%08x,%08x,%08x polyid=%u,%u/%u,%u\n",
            frame, slot[0] % (u32)ScreenWidth, slot[0] / (u32)ScreenWidth, result[7],
            spork[0], spork[1], spork[2], spork[3], spork[4], spork[5],
            compute[0], compute[1], compute[2], compute[3], compute[4], compute[5],
            (spork[2] >> 24) & 0x3F, (spork[5] >> 24) & 0x3F, (compute[2] >> 24) & 0x3F, (compute[5] >> 24) & 0x3F);
    }
}

// Debug only: the SPORK line once a second, and the SPORKCHECK line in check mode.
void ComputeRenderer::LogSpork() noexcept
{
    s64 now = SporkNowNs();
    if (SporkLog.StartNs == 0)
        SporkLog.StartNs = now;
    if (now - SporkLog.StartNs < 1000000000)
        return;

    const u32* n = SporkLog.Renders;
    u32 fallback = 0;
    for (int i = SporkWhy_Draw + 1; i < SporkWhy_Count; i++)
        fallback += n[i];
    // SPORK line fields: batch why, work buffer state, allocs and allocms, then per-render ms and vertices.
    const double renders = std::max(n[SporkWhy_Draw], 1u);
    auto perRender = [renders](s64 ns) { return ns / 1e6 / renders; };
    Platform::Log(Platform::LogLevel::Info, "SPORK mode=%d renders=%u fallback=%u unavailable=%u clearbitmap=%u tiles=%u bin=%u "
        "check=%u forced=%u draws=%llu rdraws=%.1f batch=%s rowbin=%s work=%d allocs=%u allocms=%.1f setupms=%.3f hullms=%.3f upms=%.3f "
        "drawms=%.3f pacems=%.3f capms=%.3f renderms=%.3f rverts=%.0f\n", SporkWanted, n[SporkWhy_Draw], fallback,
        n[SporkWhy_Unavailable], n[SporkWhy_ClearBitmap], n[SporkWhy_Tiles], n[SporkWhy_Bin], n[SporkWhy_Check], n[SporkWhy_Forced],
        (unsigned long long)SporkLog.Draws, SporkLog.Draws / renders, SporkBatchWhy, SporkRowBinWhy, ComputeWorkAlloc ? 1 : 0, SporkLog.Allocs,
        SporkLog.AllocMs, perRender(SporkLog.SetupNs), perRender(SporkLog.HullNs), perRender(SporkLog.UploadNs),
        perRender(SporkLog.DrawNs), perRender(SporkLog.PaceNs), perRender(SporkLog.CaptureNs), perRender(SporkLog.RenderNs),
        SporkLog.Vertices / renders);
    if (SporkWanted == 2)
    {
        const auto& c = SporkCheckLog;
        Platform::Log(Platform::LogLevel::Info, "SPORKCHECK renders=%u mismatched=%u color0=%u depth0=%u attr0=%u color1=%u depth1=%u "
            "attr1=%u first=%d,%d readfailed=%u\n", c.Renders, c.Mismatched, c.Words[0], c.Words[1], c.Words[2], c.Words[3],
            c.Words[4], c.Words[5], c.FirstX, c.FirstY, c.ReadFailed);
    }
    SporkLog = {};
    SporkLog.StartNs = now;
    SporkCheckLog = {};
}

// Debug only: the SPORKMEM line, to compare with dumpsys, once after targets and on each Compute allocation.
void ComputeRenderer::LogSporkMemory(const char* why, double allocMs) noexcept
{
    // three RG32UI targets and an R32UI one
    const u64 targets = (u64)ScreenWidth * ScreenHeight * (3 * 8 + 4);
    const u64 vertices = sizeof(SporkVertices) + sizeof(SporkIndices);
    // GPU::SporkRowBin's ranges, a word for each span of the X spans' room (4 bytes without one)
    const u64 rowBins = SporkRowBinBuffer ? (u64)std::max(XSpanRoom, 1) * 4 : 0;
    const ComputeWorkSizes work = ComputeWorkBytes();
    const int startTiles = TilesPerLine * TileLines * 6;
    int room = RememberedWorkTiles > startTiles ? std::min(RememberedWorkTiles, MaxWorkTiles) : startTiles;
    if (WorkTileRoom > 0)
        room = WorkTileRoom;
    const u64 tiles = (u64)TileLayerBytes(room) * TileLayers;
    const u64 compute = (u64)(work.FinalTile + work.BinResult + work.WorkDesc) + tiles;
    Platform::Log(Platform::LogLevel::Info, "SPORKMEM why=%s mode=%d ms=%.1f scale=%d screen=%dx%d spork=%llu targets=%llu "
        "vertices=%llu rowbins=%llu compute=%llu final=%llu bin=%llu workdesc=%llu tiles=%llu worktiles=%d layers=%d allocated=%d\n",
        why, SporkWanted, allocMs, ScaleFactor, ScreenWidth, ScreenHeight, (unsigned long long)(targets + vertices + rowBins),
        (unsigned long long)targets, (unsigned long long)vertices, (unsigned long long)rowBins, (unsigned long long)compute, (unsigned long long)work.FinalTile,
        (unsigned long long)work.BinResult, (unsigned long long)work.WorkDesc, (unsigned long long)tiles, room, TileLayers,
        ComputeWorkAlloc ? 1 : 0);
}

}
