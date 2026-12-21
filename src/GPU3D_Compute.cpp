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

#include "GPU3D_Compute.h"

#include <assert.h>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iterator>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#include "Utils.h"
#include "Platform.h"
#include "WideMelon.h"

#include "OpenGLSupport.h"
#include "NDS.h"
#include "NDSCart.h"

#include "GPU3D_Compute_shaders.h"
#ifdef __ANDROID__
// computefuse's build worker makes its context from the emulator thread's
#include <EGL/egl.h>
#include <pthread.h>
#endif

namespace melonDS
{

static s64 SteadyNowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// debug builds: adds the time since the last lap to one of RenderFrame's COMPSLOW phases
#ifdef MELONADE_DEBUG_TOOLS
#define SLOW_LAP(phase) SlowLap(Slow.phase)
#else
#define SLOW_LAP(phase) ((void)0)
#endif

ComputeRenderer::ComputeRenderer(GLCompositor&& compositor)
    : Renderer3D(true), Texcache(TexcacheOpenGLLoader()), CurGLCompositor(std::move(compositor))
{}

// GPU::ComputeFuse -1: fused mode where it measured faster than Compute's passes (docs/plan-compute-fused.md,
// "Adreno summary"): any Mali, Tegra, and Adreno 800 and up. Adreno 7xx and older, other GPUs and unknown ones stay off.
static bool FuseAutoFor(const char* renderer, bool tegra)
{
    if (!renderer)
        return false;
    if (tegra || strstr(renderer, "Mali"))
        return true;
    // "Adreno (TM) 840": the first number after the name
    const char* model = strstr(renderer, "Adreno");
    if (!model)
        return false;
    while (*model && (*model < '0' || *model > '9'))
        model++;
    return *model && strtol(model, nullptr, 10) >= 800;
}

#ifdef MELONADE_DEBUG_TOOLS
// Debug only: DepthBlend with counters inserted at its lines; false when a line it looks for is missing.
static bool AddDepthStats(std::string& src)
{
    size_t start = src.find("void ProcessCoarseMask(");
    if (start == std::string::npos)
        return false;
    auto insertAt = [&](const char* anchor, const char* text, bool after) -> bool
    {
        size_t pos = src.find(anchor, start);
        if (pos == std::string::npos)
            return false;
        src.insert(after ? pos + strlen(anchor) : pos, text);
        return true;
    };

    if (!insertAt("workIdx++;", " DepthStatsVisited++;", true)) return false;
    {
        size_t pos = src.find("if (tileColor != 0U)", start);
        size_t brace = pos == std::string::npos ? std::string::npos : src.find('{', pos);
        if (brace == std::string::npos) return false;
        src.insert(brace + 1, " DepthStatsColored++;");
    }
    if (!insertAt("if ((dstattr & 0x3U) == 0U || writeSecondLayer)", "DepthStatsFailed++; ", false)) return false;
    {
        const char* anchor = "stencil = 0x1U;";
        size_t pos = src.find(anchor, start);
        if (pos == std::string::npos) return false;
        src.replace(pos, strlen(anchor), "{ stencil = 0x1U; DepthStatsFailed++; }");
    }
    {
        const char* anchor = "void main()";
        size_t pos = src.find(anchor, start);
        if (pos == std::string::npos) return false;
        src.replace(pos, strlen(anchor), "void DepthBlendMain()");
    }

    // the counters, declared before the functions that count, and a main that sums them per work group
    size_t decl = src.find("void PlotTranslucent(");
    if (decl == std::string::npos || decl > start)
        return false;
    src.insert(decl,
        "layout (std430, binding = 8) buffer DepthStatsBuffer { uint DepthStatsCount[]; };\n"
        "shared uint DepthStatsShared[3];\n"
        "uint DepthStatsVisited = 0U, DepthStatsColored = 0U, DepthStatsFailed = 0U;\n\n");
    src +=
        "\nvoid main()\n"
        "{\n"
        "    if (gl_LocalInvocationIndex == 0U)\n"
        "    {\n"
        "        DepthStatsShared[0] = 0U; DepthStatsShared[1] = 0U; DepthStatsShared[2] = 0U;\n"
        "    }\n"
        "    memoryBarrierShared();\n"
        "    barrier();\n"
        "    DepthBlendMain();\n"
        "    atomicAdd(DepthStatsShared[0], DepthStatsVisited);\n"
        "    atomicAdd(DepthStatsShared[1], DepthStatsColored);\n"
        "    atomicAdd(DepthStatsShared[2], DepthStatsFailed);\n"
        "    memoryBarrierShared();\n"
        "    barrier();\n"
        "    if (gl_LocalInvocationIndex == 0U)\n"
        "    {\n"
        "        atomicAdd(DepthStatsCount[0], DepthStatsShared[0]);\n"
        "        atomicAdd(DepthStatsCount[1], DepthStatsShared[1]);\n"
        "        atomicAdd(DepthStatsCount[2], DepthStatsShared[2]);\n"
        "    }\n"
        "}\n";
    return true;
}
#endif

// Start of every program's source: version, precisions, defines, Common, and PreciseDepthZ when needed.
std::string ComputeRenderer::ShaderPrelude(const std::string& source, const char* const* defines, size_t numDefines, bool fetch,
    bool zSource, std::string& shaderFileName, std::string& shaderName) const
{
    std::string shaderSource;
    shaderSource += "#version 320 es\n";
    if (fetch)
        shaderSource += "#extension GL_EXT_shader_framebuffer_fetch : require\n";
    shaderSource += "precision highp float;\n";
    shaderSource += "precision highp int;\n";
    shaderSource += "precision highp usampler2DArray;\n";
    shaderSource += "precision highp usampler2D;\n";
    shaderSource += "precision highp image2D;\n";
    shaderSource += "precision highp uimage2D;\n";
    for (size_t i = 0; i < numDefines; i++)
    {
        if (i > 0) shaderFileName += '_';
        shaderFileName += defines[i];

        shaderSource += "#define ";
        shaderSource += defines[i];
        shaderSource += '\n';
        shaderName += defines[i];
        shaderName += ',';
    }
    // GPU::ComputeBin and ComputeSSBO, Mali diagnostics: defines in the two programs they change
    if (&source == &ComputeRendererShaders::BinCombined && BinMode != 0)
    {
        shaderSource += BinMode == 1 ? "#define BinFirstPass32\n" : "#define BinNoShared\n";
        if (BinMode == 3)
            shaderSource += "#define BinPlainPack\n";
    }
    if (&source == &ComputeRendererShaders::InterpSpans && SetupSSBO)
        shaderSource += "#define SetupIndicesSSBO\n";
    // GPU::ComputeCalc 1: CalcOffsets with the old atomic offsets
    if (&source == &ComputeRendererShaders::CalcOffsets && CalcMode != 0)
        shaderSource += "#define CalcAtomic\n";
    // GPU::ComputeFlat 0: VariantWorkCount as uvec4s again, in every program with the binning buffer
    if (FlatMode == 0 && source.find("BinResultBuffer") != std::string::npos)
        shaderSource += "#define VariantCountVec4\n";
    // GPU::ComputeOpt: a define for each bit. with none of them the source is what it was
    static const char* const optDefines[] = {"OptLinearNoDivide", "OptFieldLoads", "OptSecondLayer", "OptSmall"};
    for (int bit = 0; bit < 4; bit++)
    {
        if (OptMask & (1 << bit))
        {
            shaderSource += "#define ";
            shaderSource += optDefines[bit];
            shaderSource += '\n';
        }
    }
    // Bits 7 and 8 go by the tile memory layout, as one buffer can fall back to two (TileLayersFor).
    if (TileLayers < tilememoryLayer_Num)
        shaderSource += "#define OptPackAttr\n";
    if (TileLayers == 1)
        shaderSource += "#define OptOneTileBuffer\n";
    shaderSource += "#define ScreenWidth ";
    shaderSource += std::to_string(ScreenWidth);
    shaderSource += "\n#define ScreenHeight ";
    shaderSource += std::to_string(ScreenHeight);
    shaderSource += "\n#define MaxWorkTiles ";
    shaderSource += std::to_string(MaxWorkTiles);
    shaderSource += "\n#define MaxPolygons ";
    shaderSource += std::to_string(MaxPolygons);
    shaderSource += "\n#define PolyIdxBits ";
    shaderSource += std::to_string(PolyIdxBits());
    shaderSource += "\n#define TileSize ";
    shaderSource += std::to_string(TileSize);
    shaderSource += "\nconst int CoarseTileCountY = ";
    shaderSource += std::to_string(CoarseTileCountY) + ";";
    shaderSource += "\n#define CoarseTileArea ";
    shaderSource += std::to_string(CoarseTileArea);
    shaderSource += "\n#define ClearCoarseBinMaskLocalSize ";
    shaderSource += std::to_string(ClearCoarseBinMaskLocalSize);
    if (TargetWidth != WideMelon::NativeWidth)
    {
        // WideMelon: the target's real width in pixels and where its centre 256 starts, for capture.
        shaderSource += "\n#define WideOutputWidth ";
        shaderSource += std::to_string(TargetWidth * ScaleFactor);
        shaderSource += "\n#define WideLowResOffset ";
        shaderSource += std::to_string((TargetWidth - WideMelon::NativeWidth) / 2);
        if (TargetMargin != 0)
        {
            // Camera stage 2: the real height and the rows above DS line 0 in native pixels, for capture.
            shaderSource += "\n#define ScreenScale ";
            shaderSource += std::to_string(ScaleFactor);
            shaderSource += "\n#define WideOutputHeight ";
            shaderSource += std::to_string(OutputHeight);
            shaderSource += "\n#define WideLowResMargin ";
            shaderSource += std::to_string(TargetMargin);
        }
    }

    shaderSource += ComputeRendererShaders::Common;
    // GPU::PreciseDepth: exact depth interpolation; off adds nothing.
    if (PreciseZ && zSource
        && std::find_if(defines, defines + numDefines, [](const char* d) { return strcmp(d, "ZBuffer") == 0; }) != defines + numDefines)
    {
        shaderSource += ComputeRendererShaders::PreciseDepthZ;
        shaderName += "PreciseDepth,";
    }
    return shaderSource;
}

bool ComputeRenderer::CompileShader(GLuint& shader, const std::string& source, const std::initializer_list<const char*>& defines)
{
    std::string shaderName;
    std::string shaderSource = FullShaderSource(source, defines, shaderName);
    return OpenGL::CompileComputeProgram(shader, shaderSource.c_str(), shaderName.c_str(), UseShaderCache ? &ShaderBatch : nullptr);
}

std::string ComputeRenderer::FullShaderSource(const std::string& source, const std::initializer_list<const char*>& defines,
    std::string& shaderName)
{
    std::string shaderFileName = "shader_";
    bool zSource = &source == &ComputeRendererShaders::InterpSpans || &source == &ComputeRendererShaders::Rasterise
        || &source == &ComputeRendererShaders::FusedTile;
    std::string shaderSource = ShaderPrelude(source, defines.begin(), defines.size(), false, zSource, shaderFileName, shaderName);
#ifdef MELONADE_DEBUG_TOOLS
    // debug only: DepthBlend with the COMPDEPTH counters (GPU::ComputeDepthStats)
    if (DepthStatsOn && &source == &ComputeRendererShaders::DepthBlend)
    {
        std::string counted = source;
        if (AddDepthStats(counted))
        {
            shaderSource += counted;
            shaderName += "DepthStats,";
        }
        else
        {
            Platform::Log(Platform::LogLevel::Warn, "COMPDEPTH: DepthBlend's source isn't what the counters expect, staying off\n");
            DepthStatsOn = false;
            DepthStatsFailed = true;
            shaderSource += source;
        }
    }
    else
#endif
    shaderSource += source;

#ifdef MELONADE_DEBUG_TOOLS
    DumpShaderSource(shaderFileName, shaderSource);
    // MELONADE_SHADER_BREAK fails the program named like its dump (shader_FinalPass), or only in configs starting so (shader_FinalPass_s8).
    static const char* breakName = getenv("MELONADE_SHADER_BREAK");
    if (breakName)
    {
        std::string full = shaderFileName + ShaderConfigSuffix();
        std::string name = breakName;
        bool qualified = name.size() > shaderFileName.size() + 2 && name.compare(0, shaderFileName.size() + 2, shaderFileName + "_s") == 0;
        qualified = qualified && full.compare(0, name.size(), name) == 0 && (full.size() == name.size() || full[name.size()] == '_');
        if (name == shaderFileName || qualified)
            shaderSource.insert(shaderSource.find('\n') + 1, "#error MELONADE_SHADER_BREAK\n");
    }
#endif
    return shaderSource;
}

#ifdef MELONADE_DEBUG_TOOLS
std::string ComputeRenderer::ShaderConfigSuffix() const
{
    return "_s" + std::to_string(ScaleFactor) + "_t" + std::to_string(TileSize) + "_o" + std::to_string(OptMask)
        + "_w" + std::to_string(TargetWidth) + "_m" + std::to_string(TargetMargin) + "_b" + std::to_string(BinMode)
        + "_c" + std::to_string(CalcMode) + "_f" + std::to_string(FlatMode) + "_x" + std::to_string(SetupSSBO ? 1 : 0)
        + "_p" + std::to_string(PreciseZ ? 1 : 0) + "_n" + std::to_string(MaxPolygons) + "_d" + std::to_string(DepthStatsOn ? 1 : 0);
}

// MELONADE_SHADER_DUMP names a directory, read once; each file is named by its defines and ShaderConfigSuffix.
void ComputeRenderer::DumpShaderSource(const std::string& name, const std::string& source)
{
    static const char* dir = getenv("MELONADE_SHADER_DUMP");
    if (!dir || !*dir)
        return;
    std::string path = std::string(dir) + "/" + name + ShaderConfigSuffix() + ".glsl";
    if (FILE* f = fopen(path.c_str(), "wb"))
    {
        fwrite(source.data(), 1, source.size(), f);
        fclose(f);
    }
}
#endif

void ComputeRenderer::ShaderCompileStep(int& current, int& count)
{
    current = ShaderStepIdx;
    ShaderStepIdx++;

    // A batch is the 33 programs of one configuration plus SporkGL's; Android compiles them at once, Qt per frame.
    if (current == 0)
    {
        ShaderBatch = {};
        ShaderBatchNs = 0;
        BatchFailures = 0;
        // the whole batch is compiled for one setting
        PreciseZ = PreciseZWanted;
        SporkBatch = SporkWanted != 0 && !SporkFailed;
        // a batch without SporkGL doesn't keep its targets
        if (!SporkBatch)
            DeleteSporkObjects();
    }
    count = ShaderStepCount();
    s64 start = SteadyNowNs();
    if (current >= 33)
        CompileSporkStep(current - 33);
    else if (!CompileShaderStep(current))
    {
        // Every build logs a Compute program that didn't build; SporkGL's failures have FailSpork's line instead.
        BatchFailures++;
        std::string error = OpenGL::LastShaderError();
        for (char& ch : error)
            if (ch == '\n' || ch == '\r')
                ch = ' ';
        Platform::Log(Platform::LogLevel::Error, "COMPFAIL step=%d of 33 scale=%d tile=%d opt=%d: %s\n",
            current, ScaleFactor, TileSize, OptMask, error.c_str());
    }
    // The zero program for Warm goes through the program cache with the batch.
    if (current == count - 1 && WarmEnabled)
        WarmZeroReady(UseShaderCache ? &ShaderBatch : nullptr);
    // One cache write per batch, then the binaries leave memory until the next batch.
    if (current == count - 1 && UseShaderCache)
    {
        OpenGL::SaveShaderCache(ShaderBatch);
        OpenGL::ReleaseShaderCache();
    }
    ShaderBatchNs += SteadyNowNs() - start;

#ifdef MELONADE_DEBUG_TOOLS
    if (current == count - 1)
    {
        Platform::Log(Platform::LogLevel::Info, "COMPSHADER programs=%d hits=%u misses=%u rejected=%u uncached=%u ms=%.1f loaded=%llu saved=%llu cache=%d scale=%d width=%d tile=%d opt=%d failed=%d\n",
            count, ShaderBatch.Hits, ShaderBatch.Misses, ShaderBatch.Rejected, ShaderBatch.Uncached,
            ShaderBatchNs / 1e6, (unsigned long long)ShaderBatch.BytesLoaded, (unsigned long long)ShaderBatch.BytesSaved,
            UseShaderCache ? 1 : 0, ScaleFactor, TargetWidth, TileSize, OptMask, BatchFailures);
    }
#endif

    // After the last of the 33 (not a SporkGL-only batch): RenderFrame draws nothing while one of them is missing.
    if (current == 32)
    {
        MissingPrograms = CountMissingPrograms();
        MissingLogged = false;
    }
    Platform::ShaderCompileProgress(current + 1, count);
}

void ComputeRenderer::ClearImages() noexcept
{
    // glClearBuffer goes by the scissor test and the color mask, which the compositor sets
    GLint drawFB = 0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &drawFB);
    GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
    GLboolean colorMask[4] = {};
    glGetBooleanv(GL_COLOR_WRITEMASK, colorMask);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CaptureFrameBuffer);
    if (Framebuffer != 0)
    {
        // RGBA8
        const GLfloat zero[4] = {0.f, 0.f, 0.f, 0.f};
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, Framebuffer, 0);
        glClearBufferfv(GL_COLOR, 0, zero);
    }
    // RGBA8UI, and the attachment the capture readback and HASH3D read through
    const GLuint zeroUI[4] = {0, 0, 0, 0};
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, LowResFramebuffer, 0);
    glClearBufferuiv(GL_COLOR, 0, zeroUI);

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)drawFB);
    if (scissor)
        glEnable(GL_SCISSOR_TEST);
    glColorMask(colorMask[0], colorMask[1], colorMask[2], colorMask[3]);
    // the capture readback and the compositor read them next
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);
}

// the 33 programs that are 0 (didn't build, or aren't compiled yet)
int ComputeRenderer::CountMissingPrograms() const noexcept
{
    const GLuint programs[] =
    {
        ShaderInterpXSpans[0], ShaderInterpXSpans[1], ShaderBinCombined, ShaderDepthBlend[0], ShaderDepthBlend[1],
        ShaderRasteriseNoTexture[0], ShaderRasteriseNoTexture[1], ShaderRasteriseNoTextureToon[0], ShaderRasteriseNoTextureToon[1],
        ShaderRasteriseNoTextureHighlight[0], ShaderRasteriseNoTextureHighlight[1], ShaderRasteriseUseTextureDecal[0],
        ShaderRasteriseUseTextureDecal[1], ShaderRasteriseUseTextureModulate[0], ShaderRasteriseUseTextureModulate[1],
        ShaderRasteriseUseTextureToon[0], ShaderRasteriseUseTextureToon[1], ShaderRasteriseUseTextureHighlight[0],
        ShaderRasteriseUseTextureHighlight[1], ShaderRasteriseShadowMask[0], ShaderRasteriseShadowMask[1],
        ShaderClearCoarseBinMask, ShaderClearIndirectWorkCount, ShaderCalculateWorkListOffset, ShaderSortWork,
        ShaderFinalPass[0], ShaderFinalPass[1], ShaderFinalPass[2], ShaderFinalPass[3],
        ShaderFinalPass[4], ShaderFinalPass[5], ShaderFinalPass[6], ShaderFinalPass[7],
    };
    static_assert(std::size(programs) == 33);
    int missing = 0;
    for (GLuint program : programs)
        missing += program == 0;
    return missing;
}

bool ComputeRenderer::CompileShaderStep(int current)
{
    switch (current)
    {
    case 0:
        return CompileShader(ShaderInterpXSpans[0], ComputeRendererShaders::InterpSpans, {"InterpSpans", "ZBuffer"});
    case 1:
        return CompileShader(ShaderInterpXSpans[1], ComputeRendererShaders::InterpSpans, {"InterpSpans", "WBuffer"});
    case 2:
        return CompileShader(ShaderBinCombined, ComputeRendererShaders::BinCombined, {"BinCombined"});
    case 3:
        return CompileShader(ShaderDepthBlend[0], ComputeRendererShaders::DepthBlend, {"DepthBlend", "ZBuffer"});
    case 4:
        return CompileShader(ShaderDepthBlend[1], ComputeRendererShaders::DepthBlend, {"DepthBlend", "WBuffer"});
    case 5:
        return CompileShader(ShaderRasteriseNoTexture[0], ComputeRendererShaders::Rasterise, {"Rasterise", "ZBuffer", "NoTexture"});
    case 6:
        return CompileShader(ShaderRasteriseNoTexture[1], ComputeRendererShaders::Rasterise, {"Rasterise", "WBuffer", "NoTexture"});
    case 7:
        return CompileShader(ShaderRasteriseNoTextureToon[0], ComputeRendererShaders::Rasterise, {"Rasterise", "ZBuffer", "NoTexture", "Toon"});
    case 8:
        return CompileShader(ShaderRasteriseNoTextureToon[1], ComputeRendererShaders::Rasterise, {"Rasterise", "WBuffer", "NoTexture", "Toon"});
    case 9:
        return CompileShader(ShaderRasteriseNoTextureHighlight[0], ComputeRendererShaders::Rasterise, {"Rasterise", "ZBuffer", "NoTexture", "Highlight"});
    case 10:
        return CompileShader(ShaderRasteriseNoTextureHighlight[1], ComputeRendererShaders::Rasterise, {"Rasterise", "WBuffer", "NoTexture", "Highlight"});
    case 11:
        return CompileShader(ShaderRasteriseUseTextureDecal[0], ComputeRendererShaders::Rasterise, {"Rasterise", "ZBuffer", "UseTexture", "Decal"});
    case 12:
        return CompileShader(ShaderRasteriseUseTextureDecal[1], ComputeRendererShaders::Rasterise, {"Rasterise", "WBuffer", "UseTexture", "Decal"});
    case 13:
        return CompileShader(ShaderRasteriseUseTextureModulate[0], ComputeRendererShaders::Rasterise, {"Rasterise", "ZBuffer", "UseTexture", "Modulate"});
    case 14:
        return CompileShader(ShaderRasteriseUseTextureModulate[1], ComputeRendererShaders::Rasterise, {"Rasterise", "WBuffer", "UseTexture", "Modulate"});
    case 15:
        return CompileShader(ShaderRasteriseUseTextureToon[0], ComputeRendererShaders::Rasterise, {"Rasterise", "ZBuffer", "UseTexture", "Toon"});
    case 16:
        return CompileShader(ShaderRasteriseUseTextureToon[1], ComputeRendererShaders::Rasterise, {"Rasterise", "WBuffer", "UseTexture", "Toon"});
    case 17:
        return CompileShader(ShaderRasteriseUseTextureHighlight[0], ComputeRendererShaders::Rasterise, {"Rasterise", "ZBuffer", "UseTexture", "Highlight"});
    case 18:
        return CompileShader(ShaderRasteriseUseTextureHighlight[1], ComputeRendererShaders::Rasterise, {"Rasterise", "WBuffer", "UseTexture", "Highlight"});
    case 19:
        return CompileShader(ShaderRasteriseShadowMask[0], ComputeRendererShaders::Rasterise, {"Rasterise", "ZBuffer", "ShadowMask"});
    case 20:
        return CompileShader(ShaderRasteriseShadowMask[1], ComputeRendererShaders::Rasterise, {"Rasterise", "WBuffer", "ShadowMask"});
    case 21:
        return CompileShader(ShaderClearCoarseBinMask, ComputeRendererShaders::ClearCoarseBinMask, {"ClearCoarseBinMask"});
    case 22:
        return CompileShader(ShaderClearIndirectWorkCount, ComputeRendererShaders::ClearIndirectWorkCount, {"ClearIndirectWorkCount"});
    case 23:
        return CompileShader(ShaderCalculateWorkListOffset, ComputeRendererShaders::CalcOffsets, {"CalculateWorkOffsets"});
    case 24:
        return CompileShader(ShaderSortWork, ComputeRendererShaders::SortWork, {"SortWork"});
    case 25:
        return CompileShader(ShaderFinalPass[0], ComputeRendererShaders::FinalPass, {"FinalPass"});
    case 26:
        return CompileShader(ShaderFinalPass[1], ComputeRendererShaders::FinalPass, {"FinalPass", "EdgeMarking"});
    case 27:
        return CompileShader(ShaderFinalPass[2], ComputeRendererShaders::FinalPass, {"FinalPass", "Fog"});
    case 28:
        return CompileShader(ShaderFinalPass[3], ComputeRendererShaders::FinalPass, {"FinalPass", "EdgeMarking", "Fog"});
    case 29:
        return CompileShader(ShaderFinalPass[4], ComputeRendererShaders::FinalPass, {"FinalPass", "AntiAliasing"});
    case 30:
        return CompileShader(ShaderFinalPass[5], ComputeRendererShaders::FinalPass, {"FinalPass", "AntiAliasing", "EdgeMarking"});
    case 31:
        return CompileShader(ShaderFinalPass[6], ComputeRendererShaders::FinalPass, {"FinalPass", "AntiAliasing", "Fog"});
    case 32:
        return CompileShader(ShaderFinalPass[7], ComputeRendererShaders::FinalPass, {"FinalPass", "AntiAliasing", "EdgeMarking", "Fog"});
    default:
        __builtin_unreachable();
        return false;
    }
}

void blah(GLenum source, GLenum type, GLuint id, GLenum severity, GLsizei length, const GLchar *message, const void *userParam)
{
    printf("%s\n", message);
}

std::unique_ptr<ComputeRenderer> ComputeRenderer::New()
{
    std::optional<GLCompositor> compositor =  GLCompositor::New();
    if (!compositor)
        return nullptr;

    std::unique_ptr<ComputeRenderer> result = std::unique_ptr<ComputeRenderer>(new ComputeRenderer(std::move(*compositor)));

    // the 3D image is a texture, and the compositor draws a viewport as wide
    GLint maxTextureSize = 0;
    GLint maxViewportDims[2] = {};
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTextureSize);
    glGetIntegerv(GL_MAX_VIEWPORT_DIMS, maxViewportDims);
    result->MaxTargetWidth = std::min(maxTextureSize, maxViewportDims[0]);
    result->MaxTargetHeight = std::min(maxTextureSize, maxViewportDims[1]);
    // and the work buffers grow with the width
    GLint64 maxBufferSize = 0;
    glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxBufferSize);
    result->MaxBufferSize = maxBufferSize;
    // for a forced tile size (TileSizeFor)
    GLint maxGroupThreads = 0;
    glGetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &maxGroupThreads);
    result->MaxGroupThreads = maxGroupThreads;
    // Log the driver once, and the texture buffer limit the setup indices are read under.
    GLint maxTexBuffer = 0;
    glGetIntegerv(GL_MAX_TEXTURE_BUFFER_SIZE, &maxTexBuffer);
    result->MaxTexBufferSize = maxTexBuffer;
    // What SporkGL needs: coherent framebuffer fetch and a storage block in a fragment shader.
    glGetIntegerv(GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS, &result->MaxFragmentSSBOs);
    // computefuse: FusedTile's sampler array
    GLint computeUnits = 0;
    glGetIntegerv(GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS, &computeUnits);
    result->FuseUnits = std::min(32, (int)computeUnits);
    {
        GLint extensions = 0;
        glGetIntegerv(GL_NUM_EXTENSIONS, &extensions);
        for (GLint i = 0; i < extensions && !result->HasFramebufferFetch; i++)
        {
            const char* name = (const char*)glGetStringi(GL_EXTENSIONS, (GLuint)i);
            result->HasFramebufferFetch = name && strcmp(name, "GL_EXT_shader_framebuffer_fetch") == 0;
        }
    }
    {
        const char* vendor = (const char*)glGetString(GL_VENDOR);
        const char* renderer = (const char*)glGetString(GL_RENDERER);
        const char* version = (const char*)glGetString(GL_VERSION);
        const char* glsl = (const char*)glGetString(GL_SHADING_LANGUAGE_VERSION);
        result->IsAdreno = renderer && strstr(renderer, "Adreno");
        result->IsTegra = renderer && strstr(renderer, "Tegra") != nullptr;
        result->FuseAuto = FuseAutoFor(renderer, result->IsTegra);
        // fuseauto: what GPU::ComputeFuse -1 (unset, the default) does on this GPU
        Platform::Log(Platform::LogLevel::Info, "COMPGL vendor=\"%s\" renderer=\"%s\" version=\"%s\" glsl=\"%s\" maxtexbuffer=%d "
            "fetch=%d maxfragssbo=%d fuseauto=%d\n", vendor ? vendor : "?", renderer ? renderer : "?", version ? version : "?",
            glsl ? glsl : "?", maxTexBuffer, result->HasFramebufferFetch ? 1 : 0, result->MaxFragmentSSBOs, result->FuseAuto ? 1 : 0);
        result->CaptureSpinUs = result->ResolveCaptureSpinUs(-1);
    }

    //glDebugMessageCallback(blah, NULL);
    //glEnable(GL_DEBUG_OUTPUT);
    glGenBuffers(1, &result->YSpanSetupMemory);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, result->YSpanSetupMemory);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(SpanSetupY)*result->YSpanSetupCapacity, nullptr, GL_DYNAMIC_DRAW);
    
    glGenBuffers(1, &result->RenderPolygonMemory);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, result->RenderPolygonMemory);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(RenderPolygon)*result->RenderPolygonCapacity, nullptr, GL_DYNAMIC_DRAW);

    glGenBuffers(1, &result->XSpanSetupMemory);
    glGenBuffers(1, &result->BinResultMemory);
    glGenBuffers(1, &result->FinalTileMemory);
    glGenBuffers(1, &result->YSpanIndicesTextureMemory);
    glGenBuffers(tilememoryLayer_Num, result->TileMemory);
    glGenBuffers(1, &result->WorkDescMemory);

    glGenTextures(1, &result->YSpanIndicesTexture);
    glGenTextures(1, &result->LowResFramebuffer);
    glBindTexture(GL_TEXTURE_2D, result->LowResFramebuffer);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8UI, 256, 192);

    glGenBuffers(1, &result->MetaUniformMemory);
    glBindBuffer(GL_UNIFORM_BUFFER, result->MetaUniformMemory);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(MetaUniform), nullptr, GL_DYNAMIC_DRAW);

    glGenSamplers(9, result->Samplers);
    for (u32 j = 0; j < 3; j++)
    {
        for (u32 i = 0; i < 3; i++)
        {
            const GLenum translateWrapMode[3] = {GL_CLAMP_TO_EDGE, GL_REPEAT, GL_MIRRORED_REPEAT};
            glSamplerParameteri(result->Samplers[i+j*3], GL_TEXTURE_WRAP_S, translateWrapMode[i]);
            glSamplerParameteri(result->Samplers[i+j*3], GL_TEXTURE_WRAP_T, translateWrapMode[j]);
            glSamplerParameteri(result->Samplers[i+j*3], GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glSamplerParameteri(result->Samplers[i+j*3], GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        }
    }

    // init textures for the clear bitmap
    glGenTextures(2, result->ClearBitmapTex);
    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_2D, result->ClearBitmapTex[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32UI, 256, 256, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, nullptr);
    }

    glGenBuffers(1, &result->PixelBuffer);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, result->PixelBuffer);
    glBufferData(GL_PIXEL_PACK_BUFFER, 256*192*4, NULL, GL_DYNAMIC_READ);
    glGenBuffers(1, &result->EarlyPixelBuffer);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, result->EarlyPixelBuffer);
    glBufferData(GL_PIXEL_PACK_BUFFER, 256*192*4, NULL, GL_DYNAMIC_READ);

    glGenFramebuffers(1, &result->CaptureFrameBuffer);

    return result;
}

ComputeRenderer::~ComputeRenderer()
{
    // the renders since the last FUSE line, when Stop didn't log them
    if (FuseMode() != 0)
        LogFuse(true);
#ifdef MELONADE_DEBUG_TOOLS
    // its queries, while the context is still current
    Stats.reset();
    Hash3D.reset();
    Hash3DFull.reset();
    DepthCounter.reset();
#endif
    DropPaceFences();
    Texcache.Reset();

    std::pair<GLint64, GLuint> buffers[] = {
        { 0, TileMemory[0] }, { 0, TileMemory[1] }, { 0, TileMemory[2] }, { 0, XSpanSetupMemory },
        { 0, FinalTileMemory }, { 0, WorkDescMemory }, { 0, BinResultMemory },
        { 0, YSpanIndicesTextureMemory }, { 0, YSpanSetupMemory }, { 0, RenderPolygonMemory },
        { 0, PixelBuffer }, { 0, EarlyPixelBuffer }, { 0, MetaUniformMemory } };
    for (auto& [size, buffer] : buffers)
    {
        if (buffer == 0)
            continue;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glGetBufferParameteri64v(GL_SHADER_STORAGE_BUFFER, GL_BUFFER_SIZE, &size);
    }
    std::stable_sort(std::begin(buffers), std::end(buffers),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& [size, buffer] : buffers)
    {
        if (buffer == 0)
            continue;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
    }
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    glFinish();

    glDeleteBuffers(1, &YSpanSetupMemory);
    glDeleteBuffers(1, &RenderPolygonMemory);
    glDeleteBuffers(1, &XSpanSetupMemory);
    glDeleteBuffers(1, &BinResultMemory);
    glDeleteBuffers(tilememoryLayer_Num, TileMemory);
    glDeleteBuffers(1, &WorkDescMemory);
    glDeleteBuffers(1, &FinalTileMemory);
    glDeleteBuffers(1, &YSpanIndicesTextureMemory);
    glDeleteTextures(1, &YSpanIndicesTexture);
    // GPU::ComputeCheck's, if a check ran
    if (CheckScratch)
        glDeleteBuffers(1, &CheckScratch);
    if (ShaderCheckSetup)
        glDeleteProgram(ShaderCheckSetup);
    glDeleteTextures(1, &Framebuffer);
    glDeleteTextures(1, &KeptFramebuffer);
    glDeleteTextures(1, &SpareFramebuffer);
    glDeleteTextures(1, &LowResFramebuffer);
    glDeleteBuffers(1, &MetaUniformMemory);

    glDeleteSamplers(9, Samplers);
    glDeleteTextures(2, ClearBitmapTex);
    glDeleteBuffers(1, &PixelBuffer);
    glDeleteBuffers(1, &EarlyPixelBuffer);
    glDeleteFramebuffers(1, &CaptureFrameBuffer);
    if (CaptureFence)
        glDeleteSync(CaptureFence);
    if (EarlyCaptureFence)
        glDeleteSync(EarlyCaptureFence);

    DeleteShaders();
    DeleteSporkObjects();
    glDeleteProgram(ShaderWarmZero);
    for (GLuint buffer : { FuseStateBuffer, FuseCheckBuffer, FuseVariantBuffer, FuseCheckOut })
    {
        if (buffer)
            glDeleteBuffers(1, &buffer);
    }
    // the binaries in memory are only for compiles, and the file has every one a batch added
    OpenGL::ReleaseShaderCache();
}

void ComputeRenderer::DeleteShaders()
{
    std::initializer_list<GLuint*> allPrograms =
    {
        &ShaderInterpXSpans[0],
        &ShaderInterpXSpans[1],
        &ShaderBinCombined,
        &ShaderDepthBlend[0],
        &ShaderDepthBlend[1],
        &ShaderRasteriseNoTexture[0],
        &ShaderRasteriseNoTexture[1],
        &ShaderRasteriseNoTextureToon[0],
        &ShaderRasteriseNoTextureToon[1],
        &ShaderRasteriseNoTextureHighlight[0],
        &ShaderRasteriseNoTextureHighlight[1],
        &ShaderRasteriseUseTextureDecal[0],
        &ShaderRasteriseUseTextureDecal[1],
        &ShaderRasteriseUseTextureModulate[0],
        &ShaderRasteriseUseTextureModulate[1],
        &ShaderRasteriseUseTextureToon[0],
        &ShaderRasteriseUseTextureToon[1],
        &ShaderRasteriseUseTextureHighlight[0],
        &ShaderRasteriseUseTextureHighlight[1],
        &ShaderRasteriseShadowMask[0],
        &ShaderRasteriseShadowMask[1],
        &ShaderClearCoarseBinMask,
        &ShaderClearIndirectWorkCount,
        &ShaderCalculateWorkListOffset,
        &ShaderSortWork,
        &ShaderFinalPass[0],
        &ShaderFinalPass[1],
        &ShaderFinalPass[2],
        &ShaderFinalPass[3],
        &ShaderFinalPass[4],
        &ShaderFinalPass[5],
        &ShaderFinalPass[6],
        &ShaderFinalPass[7],
    };
    // Clear program names after deleting: they are shared with the frontend, and a stale name could free a reused program.
    for (GLuint* program : allPrograms)
    {
        glDeleteProgram(*program);
        *program = 0;
    }
    // SporkGL's, which the next batch builds again with its targets
    DeleteSporkPrograms();
    // computefuse's, built again at their next use
    DeleteFusePrograms();
#ifdef MELONADE_DEBUG_TOOLS
    // the next programs' first dispatches count again (COMPSLOW)
    DispatchedPrograms.clear();
#endif
}

int ComputeRenderer::ResolveCaptureSpinUs(int requested) const noexcept
{
    return requested >= 0 ? std::min(requested, 20000) : (IsTegra ? 0 : 6000);
}

void ComputeRenderer::Reset(GPU& gpu)
{
    // set before the first compile, which comes before the first RenderFrame
    UseShaderCache = gpu.ShaderCache;
    PreciseZWanted = gpu.PreciseDepth;
    SporkBatchDrawsWanted = gpu.SporkBatchDraws;
    SporkRowBinWanted = gpu.SporkRowBin;
    CaptureSpinUs = ResolveCaptureSpinUs(gpu.CaptureSpinUs);
    UpdateSporkMode(gpu);
    UpdateFuseMode(gpu);
    // Homebrew and no-cart have no rooms; DSiWare loads as a cart (MelonInstance::loadRom) so it has them.
    UseRooms = gpu.ComputeGrow && gpu.ComputeRooms;
    WarmEnabled = gpu.ComputeWarm;
    u32 gameCode = 0, headerCRC = 0;
    if (const NDSCart::CartCommon* cart = gpu.NDS.GetNDSCart())
    {
        const NDSHeader& header = cart->GetHeader();
        if (header.GameCodeAsU32() != 0 && memcmp(header.GameCode, "####", 4) != 0)
        {
            gameCode = header.GameCodeAsU32();
            headerCRC = header.HeaderCRC16;
        }
    }
    // With another cart and the renderer kept, the rooms in use are the last game's, so do not remember them.
    if ((gameCode != RoomGameCode || headerCRC != RoomHeaderCRC) && ScaleFactor != -1)
        RoomsKeyChanged = true;
    RoomGameCode = gameCode;
    RoomHeaderCRC = headerCRC;
    Texcache.Reset();
    TexcacheEmptied = true;
    // What the image was drawn with is gone, so draw the next frame whatever GPU3D says.
    ForceRender = true;
    // Held wings, hi-res capture copies and the filtered 2D map belong to the old scene.
    CurGLCompositor.ResetWingHold();
    CurGLCompositor.ResetHiresCapture();
    CurGLCompositor.ResetFilter2D();
    CurGLCompositor.ResetShadow2D();
    ClearBitmapDirty = 0x3;
    DropEarlyCapture();
    DropPaceFences();
    ResetPace();
}

void ComputeRenderer::SavestateLoaded()
{
    CurGLCompositor.ResetWingHold();
    CurGLCompositor.ResetHiresCapture();
    CurGLCompositor.ResetFilter2D();
    CurGLCompositor.ResetShadow2D();
    // line 0 reads the low res image back again, as it did before the early readback
    DropEarlyCapture();
    ResetPace();
}

// the tile size for a scale: starting at 4.5x it doubles every time the scale doubles
static int TileSizeForScale(int scale)
{
    u8 TileScale = 2 * scale / 9;
    TileScale = GetMSBit(TileScale);
    TileScale <<= 1;
    TileScale += TileScale == 0;
    return std::min(8 * TileScale, 32);
}

// Binning covers whole coarse tile rows, so round a margined target up; the extra rows are not stored.
static int InternalHeightFor(int margin, int scale, int tileSize)
{
    int coarseTileH = (tileSize < 32 ? 4 : 6) * tileSize; // CoarseTileCountY tiles
    int height = 192 + 2 * margin;
    while ((height * scale) % coarseTileH != 0)
        height++;
    return height;
}

// Binning and the bin mask clear need whole tile groups, so round a wide target up; extra columns are not stored.
static int InternalWidthFor(int width, int margin, int scale, int tileSize)
{
    int coarseTileW = 8 * tileSize; // CoarseTileCountX tiles
    int clearLocalSize = tileSize < 32 ? 64 : 48; // ClearCoarseBinMaskLocalSize
    int tileLines = InternalHeightFor(margin, scale, tileSize) * scale / tileSize;
    while ((width * scale) % coarseTileW != 0 ||
           ((width * scale / tileSize) * tileLines) % clearLocalSize != 0)
        width++;
    return width;
}

// debug.melonade.computetile: the size it forces, 0 for none
static int ForcedTileSizeOf(const GPU& gpu)
{
    int size = gpu.ComputeTileSize;
    return (size == 8 || size == 16 || size == 32) ? size : 0;
}

// Tile size: the scale's pick or the forced one, with the work tiles fitting SortWork and the WorkDescs.
int ComputeRenderer::TileSizeFor(int width, int margin, int scale, int forced) const noexcept
{
    int tileSize = TileSizeForScale(scale);
    if (forced == 0 || forced == tileSize)
        return tileSize;
    if (MaxGroupThreads > 0 && forced * forced > MaxGroupThreads)
        return tileSize;

    s64 screenW = (s64)InternalWidthFor(width, margin, scale, forced) * scale;
    s64 maxWorkTiles = (screenW / forced) * (InternalHeightFor(margin, scale, forced) * scale / forced) * 16;
    return maxWorkTiles <= WorkTileLimitFor(MaxPolygonsFor(width, WideList)) ? forced : tileSize;
}

// a native target always fits here: the scale was already fitted to it (FitScale)
bool ComputeRenderer::TargetFits(int width, int scale) const noexcept
{
    return width == WideMelon::NativeWidth || BuffersFit(width, 0, scale);
}

// A margin on a wide target must fit the texture and viewport limits and BuffersFit's taller buffers.
bool ComputeRenderer::MarginFits(int width, int margin, int scale) const noexcept
{
    if (margin == 0)
        return true;
    if (MaxTargetHeight > 0 && (384 + 2 + 2 * margin) * scale > MaxTargetHeight)
        return false;
    return BuffersFit(width, margin, scale);
}

bool ComputeRenderer::ScaleFits(int scale) const noexcept
{
    if (MaxTargetHeight > 0 && (384 + 2) * scale > MaxTargetHeight)
        return false;
    int tileSize = TileSizeFor(WideMelon::NativeWidth, 0, scale, ForcedTileSize);
    if (MaxGroupThreads > 0 && tileSize * tileSize > MaxGroupThreads)
        return false;
    return BuffersFit(WideMelon::NativeWidth, 0, scale);
}

// as GLRenderer::FitScale
int ComputeRenderer::FitScale(int scale) const noexcept
{
    int fit = std::max(scale, 1);
    while (fit > 1 && !ScaleFits(fit))
        fit--;
    if (fit < scale)
        Platform::Log(Platform::LogLevel::Warn, "Compute renderer: %dx doesn't fit the GPU's limits (%dx%d textures, %d threads a group, %lld byte buffers), using %dx\n",
            scale, MaxTargetWidth, MaxTargetHeight, MaxGroupThreads, (long long)MaxBufferSize, fit);
    return fit;
}

bool ComputeRenderer::BuffersFit(int width, int margin, int scale) const noexcept
{
    if (MaxTargetWidth > 0 && width * scale > MaxTargetWidth)
        return false;

    // The biggest work buffer is a tile memory layer: 64 bytes per rounded-up pixel, twice that for OneTileBuffer.
    int tileSize = TileSizeFor(width, margin, scale, ForcedTileSize);
    s64 screenW = (s64)InternalWidthFor(width, margin, scale, tileSize) * scale;
    s64 screenH = (s64)InternalHeightFor(margin, scale, tileSize) * scale;
    s64 largestBuffer = 64 * screenW * screenH;

    // WorkDescs keep a work tile index in 21 bits (20 with wide lists); SortWork groups cap at 65535 on X.
    s64 maxWorkTiles = (screenW / tileSize) * (screenH / tileSize) * 16;
    if (maxWorkTiles > WorkTileLimitFor(MaxPolygonsFor(width, WideList)))
        return false;
    // the sizes are passed to glBufferData as int
    if (largestBuffer > INT32_MAX)
        return false;
    return MaxBufferSize <= 0 || largestBuffer <= MaxBufferSize;
}

int ComputeRenderer::ResolveViewWidth(int width, int scale) noexcept
{
    if (width == WideMelon::NativeWidth)
        return width;

    if (!TargetFits(width, scale))
    {
        Platform::Log(Platform::LogLevel::Warn, "WideMelon: %dx%d does not fit in %d or its buffers in %lld bytes, using native width\n",
            width, scale, MaxTargetWidth, (long long)MaxBufferSize);
        return WideMelon::NativeWidth;
    }

    if (!CurGLCompositor.PrepareWide())
        return WideMelon::NativeWidth;

    return width;
}

int ComputeRenderer::ResolveViewMargin(int margin, int width, int scale) noexcept
{
    margin = WideMelon::SanitizeMargin(margin, width);
    if (!MarginFits(width, margin, scale))
    {
        Platform::Log(Platform::LogLevel::Warn, "WideMelon: a margin of %d at %dx%d does not fit in %d rows or its buffers in %lld bytes, using none\n",
            margin, width, scale, MaxTargetHeight, (long long)MaxBufferSize);
        return 0;
    }
    return margin;
}

void ComputeRenderer::SetViewWidth(int width) noexcept
{
    RequestedViewWidth = WideMelon::SanitizeWidth(width);

    // The scale decides whether it fits; otherwise the first SetRenderSettings resolves it, margin with the width.
    if (ScaleFactor > 0)
    {
        ViewWidth = ResolveViewWidth(RequestedViewWidth, ScaleFactor);
        ViewMargin = ResolveViewMargin(RequestedViewMargin, ViewWidth, ScaleFactor);
    }
}

void ComputeRenderer::SetViewMargin(int margin) noexcept
{
    RequestedViewMargin = std::clamp(margin, 0, WideMelon::MaxMargin);
    if (ScaleFactor > 0)
        ViewMargin = ResolveViewMargin(RequestedViewMargin, ViewWidth, ScaleFactor);
}

void ComputeRenderer::SetRenderSettings(const GPU& gpu, int scale, bool highResolutionCoordinates)
{
    scale = FitScale(scale);
    ViewWidth = ResolveViewWidth(RequestedViewWidth, scale);
    ViewMargin = ResolveViewMargin(RequestedViewMargin, ViewWidth, scale);

    // A new renderer has no polygons yet, so it starts at the view width and compiles its shaders once.
    int targetWidth = ScaleFactor == -1 ? ViewWidth : TargetWidth;
    if (!TargetFits(targetWidth, scale))
        targetWidth = ViewWidth;
    int targetMargin = WideMelon::SanitizeMargin(ScaleFactor == -1 ? ViewMargin : TargetMargin, targetWidth);
    if (!MarginFits(targetWidth, targetMargin, scale))
        targetMargin = MarginFits(targetWidth, ViewMargin, scale) ? WideMelon::SanitizeMargin(ViewMargin, targetWidth) : 0;

    // Shaders and work buffers depend only on the scale and target width, not on every settings change.
    if (scale == ScaleFactor && targetWidth == TargetWidth && targetMargin == TargetMargin)
    {
        if (highResolutionCoordinates != HiresCoordinates)
        {
            HiresCoordinates = highResolutionCoordinates;
            ForceRender = true;
        }
        return;
    }

    // A SporkGL change goes through here, since without new targets its steps compile in RenderFrame.
    UpdateSporkMode(gpu);
    // and a computefuse change, which decides whether ResizeTargets allocates tile memory
    UpdateFuseMode(gpu);
    ResizeTargets(scale, highResolutionCoordinates, targetWidth, targetMargin);
}

// GPU::OutputCap: the targets stay as they are, only the compositor's output follows the need
void ComputeRenderer::SetOutputNeed(const GPU& gpu, int frontendNeed) noexcept
{
    // first, so a cap that starts here builds GPU::OutputCap3D's programs (and the capture pass's) along with the exact one
    CurGLCompositor.SetOutputCap3D(gpu);

    int need = CurGLCompositor.OutputNeed(gpu, frontendNeed);
    bool anyRatio = CurGLCompositor.OutputAnyRatio(gpu);
    if (need != OutputNeed || anyRatio != OutputAnyRatio)
    {
        OutputNeed = need;
        OutputAnyRatio = anyRatio;
        // before the targets' first setup, that one caps it
        if (ScaleFactor > 0)
            CurGLCompositor.SetRenderSettings(GLCompositor::CappedScale(ScaleFactor, need, anyRatio), ScaleFactor, TargetWidth, TargetMargin);
    }

    // debug: a line when the cap's outcome or its reason changes
    CurGLCompositor.LogOutputCap(gpu, frontendNeed);
}

void ComputeRenderer::SetColorDither(bool dither) noexcept
{
    if (dither != ColorDither)
    {
        ColorDither = dither;
        ForceRender = true;
    }
}

void ComputeRenderer::ResizeTargets(int scale, bool highResolutionCoordinates, int targetWidth, int targetMargin)
{
#ifdef MELONADE_DEBUG_TOOLS
    // HASH3DF's ring is a few full images, so it doesn't stay once the switch is off
    if (!Hash3DFullOn && Hash3DFull)
    {
        Hash3DFull->DropPending("off");
        Hash3DFull.reset();
    }
#endif
    CurGLCompositor.SetRenderSettings(GLCompositor::CappedScale(scale, OutputNeed, OutputAnyRatio), scale, targetWidth, targetMargin);

    if (ScaleFactor != -1)
    {
        DeleteShaders();
    }

    ShaderStepIdx = 0;

    ScaleFactor = scale;
    TargetWidth = targetWidth;
    TargetMargin = targetMargin;
    OutputHeight = (192 + 2 * TargetMargin) * ScaleFactor;

    TileSize = TileSizeFor(TargetWidth, TargetMargin, ScaleFactor, ForcedTileSize);
    if (ForcedTileSize != 0 && TileSize != ForcedTileSize && !TileFallbackLogged)
    {
        TileFallbackLogged = true;
        Platform::Log(Platform::LogLevel::Warn, "Compute: %d px tiles can't work at %dx%d (%d threads a group at most), using %d px\n",
            ForcedTileSize, TargetWidth, ScaleFactor, MaxGroupThreads, TileSize);
    }

    std::printf("Scale: %d\n", ScaleFactor);
    std::printf("TileSize: %d\n", TileSize);

    CoarseTileCountY = TileSize < 32 ? 4 : 6;
    ClearCoarseBinMaskLocalSize = TileSize < 32 ? 64 : 48;
    CoarseTileArea = CoarseTileCountX * CoarseTileCountY;
    CoarseTileW = CoarseTileCountX * TileSize;
    CoarseTileH = CoarseTileCountY * TileSize;

    ScreenWidth = InternalWidthFor(TargetWidth, TargetMargin, ScaleFactor, TileSize) * ScaleFactor;
    // 192 x scale without a margin
    ScreenHeight = InternalHeightFor(TargetMargin, ScaleFactor, TileSize) * ScaleFactor;

    TilesPerLine = ScreenWidth/TileSize;
    TileLines = ScreenHeight/TileSize;

    HiresCoordinates = highResolutionCoordinates;

    // WideMelon's wide list doubles the polygons, so bin masks and Y spans double and the work tile index is 20 bits.
    MaxPolygons = MaxPolygonsFor(TargetWidth, WideList);
    BinStride = MaxPolygons/32;
    CoarseBinStride = BinStride/32;
    YSpanSetupLimit = MaxPolygons == (int)PolygonRAMSize ? MaxYSpanSetups : (int)NativeVertexRAMSize*2;
    if (YSpanSetupLimit != YSpanSetupCapacity)
    {
        YSpanSetupCapacity = YSpanSetupLimit;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, YSpanSetupMemory);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(SpanSetupY)*YSpanSetupCapacity, nullptr, GL_DYNAMIC_DRAW);
    }
    if (MaxPolygons != RenderPolygonCapacity)
    {
        RenderPolygonCapacity = MaxPolygons;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, RenderPolygonMemory);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(RenderPolygon)*RenderPolygonCapacity, nullptr, GL_DYNAMIC_DRAW);
    }

    MaxWorkTiles = (int)std::min<s64>((s64)TilesPerLine*TileLines*16, WorkTileLimit());

    // the tile memory's layout, which the shaders compiled after this are built for
    TileLayers = TileLayersFor(OptMask);
#ifdef MELONADE_DEBUG_TOOLS
    // the only way to tell that one buffer fell back to two
    Platform::Log(Platform::LogLevel::Info, "COMPTILES buffers=%d opt=%d scale=%d tile=%d maxblock=%lld\n",
        TileLayers, OptMask, ScaleFactor, TileSize, (long long)MaxBufferSize);
#endif

    // Tile memory starts at 6 of 16 layers per tile and grows in GrowWorkBuffers, or at a remembered room if the game grew past it.
    GrowRetryIn = GrowRetryWait = 0;
    AllocRetryIn = AllocRetryWait = 0;
    int maxYSpanIndices = 64*MaxPolygons * ScaleFactor;
    YSpanIndices.resize(maxYSpanIndices);
    int startSpans = maxYSpanIndices / 16;
    int roomTiles = 0, roomSpans = 0;
    bool roomsFound = UseRooms && ComputeWorkRooms::Find(RoomKey(), roomTiles, roomSpans);
    RememberedWorkTiles = roomsFound ? roomTiles : 0;
    // Allocate the rooms last, as the biggest, so a remembered room never starves the other buffers.
    ShrinkWorkBuffers();

    // SporkGL mode: the work buffers get storage at the first render its passes draw; Compute mode does not check.
    const bool deferWork = DefersComputeWork();
    if (deferWork)
        FreeComputeWork();
    else
        ComputeWorkAlloc = AllocComputeBuffers(false);

    // Keep nothing here: a kept frame lives only until the Blit, and KeepFrameForBlit refuses a resizing render.
    glDeleteTextures(1, &KeptFramebuffer);
    glDeleteTextures(1, &SpareFramebuffer);
    KeptFramebuffer = SpareFramebuffer = 0;
    DropEarlyCapture();
    DropPaceFences();

    if (Framebuffer != 0)
        glDeleteTextures(1, &Framebuffer);
    glGenTextures(1, &Framebuffer);
    glBindTexture(GL_TEXTURE_2D, Framebuffer);
    // only the real width and height, the wide compositor clips its 3D reads to the texture's size
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, TargetWidth * ScaleFactor, OutputHeight);
    // it's empty, so the next frame has to fill it even if it's the same
    ForceRender = true;

    s64 allocStart = SteadyNowNs();
    if (!deferWork && !FuseSkipsTileMemory())
        AllocStartTileMemory();
    else if (FuseSkipsTileMemory())
        StubTileMemory();
    s64 tileAllocNs = SteadyNowNs() - allocStart;

    // GPU span indices start at a 16th (33k spans at 4x) or the remembered room; polygon setup still stops at maxYSpanIndices.
    allocStart = SteadyNowNs();
    if (!(roomsFound && roomSpans > startSpans && AllocXSpans(std::min(roomSpans, maxYSpanIndices))))
        AllocXSpans(startSpans);
    s64 spanAllocNs = SteadyNowNs() - allocStart;
    // the rooms are this key's from here on (see Reset)
    RoomsKeyChanged = false;
    // Programs for these targets compile after this, so the buffers are written at the next RenderFrame (Warm).
    WarmPending = true;
    SporkMemPending = true;

#ifdef MELONADE_DEBUG_TOOLS
    char code[5] = {};
    memcpy(code, &RoomGameCode, 4);
    Platform::Log(Platform::LogLevel::Info, "COMPROOMS game=%s crc=%04x scale=%d width=%d tile=%d layers=%d use=%d found=%d remembered=%d/%d start worktiles=%d xspans=%d of %d/%d ms=%.1f/%.1f\n",
        RoomGameCode ? code : "none", RoomHeaderCRC, ScaleFactor, TargetWidth, TileSize, TileLayers, UseRooms ? 1 : 0, roomsFound ? 1 : 0,
        roomTiles, roomSpans, WorkTileRoom, XSpanRoom, MaxWorkTiles, maxYSpanIndices, tileAllocNs / 1e6, spanAllocNs / 1e6);
#else
    (void)tileAllocNs;
    (void)spanAllocNs;
#endif
}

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

// Allocate the final tile memory, bin results and work descriptions; checked in SporkGL, plain in Compute.
bool ComputeRenderer::AllocComputeBuffers(bool checked)
{
    const ComputeWorkSizes sizes = ComputeWorkBytes();
    auto data = [checked](GLuint buffer, s64 size, const char* what)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        if (checked)
            return WorkBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)size, what);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)size, nullptr, GL_DYNAMIC_DRAW);
        return true;
    };
    bool ok = data(FinalTileMemory, sizes.FinalTile, "final tile memory");
    ok = data(BinResultMemory, sizes.BinResult, "bin results") && ok;
    ok = data(WorkDescMemory, sizes.WorkDesc, "work descriptions") && ok;
    return ok;
}

// Tile memory at the starting room: the remembered one when bigger and allocated, else 6 work tiles a tile.
void ComputeRenderer::AllocStartTileMemory()
{
    int startTiles = TilesPerLine*TileLines*6;
    if (!(RememberedWorkTiles > startTiles && AllocTileMemory(std::min(RememberedWorkTiles, MaxWorkTiles))))
        AllocTileMemory(startTiles);
}

// First Compute render after SporkGL: allocate the work buffers as ResizeTargets would; retry later on failure.
void ComputeRenderer::AllocComputeWork()
{
    ComputeWorkAlloc = AllocComputeBuffers(true);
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
    if (workNeed > (u32)WorkTileRoom)
    {
        // a step is a layer: one work tile for every tile
        int step = TilesPerLine*TileLines;
        int room = roomFor(workNeed, step, MaxWorkTiles, true);
        int oldRoom = WorkTileRoom;
        [[maybe_unused]] s64 start = SteadyNowNs();
        failed |= !grow(&ComputeRenderer::AllocTileMemory, oldRoom, room, roomFor(workNeed, step, MaxWorkTiles, false));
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

    // Remember the rooms that were all allocated so the next start of this game begins there.
    if (UseRooms && !RoomsKeyChanged)
    {
        ComputeWorkRooms::Remember(RoomKey(), WorkTileRoom, XSpanRoom);
        // and AllocComputeWork starts at it too, as Remember keeps the bigger room
        RememberedWorkTiles = std::max(RememberedWorkTiles, WorkTileRoom);
    }
}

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
double ComputeRenderer::TouchBuffers(std::initializer_list<GLuint> buffers, u64& bytes) noexcept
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

// ComputeWarm writes every work buffer once; none holds data a render reads before writing it.
void ComputeRenderer::Warm()
{
    u64 bytes = 0;
    // Skip rooms of 0 (failed allocations), unused tile layers and buffers without storage.
    auto layer = [this](int i) { return WorkTileRoom > 0 && i < TileLayers ? TileMemory[i] : 0; };
    GLuint xspans = XSpanRoom > 0 ? XSpanSetupMemory : 0;
    GLuint setupIndices = XSpanRoom > 0 ? YSpanIndicesTextureMemory : 0;
    auto work = [this](GLuint buffer) { return ComputeWorkAlloc ? buffer : 0; };
    [[maybe_unused]] double memoryMs = TouchBuffers({ layer(0), layer(1), layer(2), xspans, setupIndices,
        work(FinalTileMemory), work(BinResultMemory), work(WorkDescMemory) }, bytes);

#ifdef MELONADE_DEBUG_TOOLS
    Platform::Log(Platform::LogLevel::Info, "COMPWARM memory=%.1f bytes=%llu scale=%d width=%d tile=%d worktiles=%d xspans=%d\n",
        memoryMs, (unsigned long long)bytes, ScaleFactor, TargetWidth, TileSize, WorkTileRoom, XSpanRoom);
#endif
}

void ComputeRenderer::VCount144(GPU& gpu)
{

}

void ComputeRenderer::SetupAttrs(SpanSetupY* span, Polygon* poly, int from, int to)
{
    span->Z0 = poly->FinalZ[from];
    span->W0 = poly->FinalW[from];
    span->Z1 = poly->FinalZ[to];
    span->W1 = poly->FinalW[to];
    span->ColorR0 = poly->Vertices[from]->FinalColor[0];
    span->ColorG0 = poly->Vertices[from]->FinalColor[1];
    span->ColorB0 = poly->Vertices[from]->FinalColor[2];
    span->ColorR1 = poly->Vertices[to]->FinalColor[0];
    span->ColorG1 = poly->Vertices[to]->FinalColor[1];
    span->ColorB1 = poly->Vertices[to]->FinalColor[2];
    span->TexcoordU0 = poly->Vertices[from]->TexCoords[0];
    span->TexcoordV0 = poly->Vertices[from]->TexCoords[1];
    span->TexcoordU1 = poly->Vertices[to]->TexCoords[0];
    span->TexcoordV1 = poly->Vertices[to]->TexCoords[1];
}

void ComputeRenderer::SetupYSpanDummy(RenderPolygon* rp, SpanSetupY* span, Polygon* poly, int vertex, int side, s32 positions[10][2])
{
    s32 x0 = positions[vertex][0];
    if (side)
    {
        span->DxInitial = -0x40000;
        x0--;
    }
    else
    {
        span->DxInitial = 0;
    }

    span->X0 = span->X1 = x0;
    span->XMin = x0;
    span->XMax = x0;
    span->Y0 = span->Y1 = positions[vertex][1];

    if (span->XMin < rp->XMin)
    {
        rp->XMin = span->XMin;
        rp->XMinY = span->Y0;
    }
    if (span->XMax > rp->XMax)
    {
        rp->XMax = span->XMax;
        rp->XMaxY = span->Y0;
    }

    span->Increment = 0;

    span->I0 = span->I1 = span->IRecip = 0;
    span->Linear = true;

    span->XCovIncr = 0;

    span->IsDummy = true;

    SetupAttrs(span, poly, vertex, vertex);
}

void ComputeRenderer::SetupYSpan(RenderPolygon* rp, SpanSetupY* span, Polygon* poly, int from, int to, int side, s32 positions[10][2])
{
    span->X0 = positions[from][0];
    span->X1 = positions[to][0];
    span->Y0 = positions[from][1];
    span->Y1 = positions[to][1];

    SetupAttrs(span, poly, from, to);

    s32 minXY, maxXY;
    bool negative = false;
    if (span->X1 > span->X0)
    {
        span->XMin = span->X0;
        span->XMax = span->X1-1;

        minXY = span->Y0;
        maxXY = span->Y1;
    }
    else if (span->X1 < span->X0)
    {
        span->XMin = span->X1;
        span->XMax = span->X0-1;
        negative = true;

        minXY = span->Y1;
        maxXY = span->Y0;
    }
    else
    {
        span->XMin = span->X0;
        if (side) span->XMin--;
        span->XMax = span->XMin;

        // doesn't matter for completely vertical slope
        minXY = span->Y0;
        maxXY = span->Y0;
    }

    if (span->XMin < rp->XMin)
    {
        rp->XMin = span->XMin;
        rp->XMinY = minXY;
    }
    if (span->XMax > rp->XMax)
    {
        rp->XMax = span->XMax;
        rp->XMaxY = maxXY;
    }

    span->IsDummy = false;

    s32 xlen = span->XMax+1 - span->XMin;
    s32 ylen = span->Y1 - span->Y0;

    // slope increment has a 18-bit fractional part
    // note: for some reason, x/y isn't calculated directly,
    // instead, 1/y is calculated and then multiplied by x
    // TODO: this is still not perfect (see for example x=169 y=33)
    if (ylen == 0)
    {
        span->Increment = 0;
    }
    else if (ylen == xlen)
    {
        span->Increment = 0x40000;
    }
    else
    {
        s32 yrecip = (1<<18) / ylen;
        span->Increment = (span->X1-span->X0) * yrecip;
        if (span->Increment < 0) span->Increment = -span->Increment;
    }

    bool xMajor = (span->Increment > 0x40000);

    if (side)
    {
        // right

        if (xMajor)
            span->DxInitial = negative ? (0x20000 + 0x40000) : (span->Increment - 0x20000);
        else if (span->Increment != 0)
            span->DxInitial = negative ? 0x40000 : 0;
        else
            span->DxInitial = -0x40000;
    }
    else
    {
        // left

        if (xMajor)
            span->DxInitial = negative ? ((span->Increment - 0x20000) + 0x40000) : 0x20000;
        else if (span->Increment != 0)
            span->DxInitial = negative ? 0x40000 : 0;
        else
            span->DxInitial = 0;
    }

    if (xMajor)
    {
        if (side)
        {
            span->I0 = span->X0 - 1;
            span->I1 = span->X1 - 1;
        }
        else
        {
            span->I0 = span->X0;
            span->I1 = span->X1;
        }

        // used for calculating AA coverage
        span->XCovIncr = (ylen << 10) / xlen;
    }
    else
    {
        span->I0 = span->Y0;
        span->I1 = span->Y1;
    }

    if (span->I0 != span->I1)
        span->IRecip = (1<<30) / (span->I1 - span->I0);
    else
        span->IRecip = 0;

    span->Linear = (span->W0 == span->W1) && !(span->W0 & 0x7E) && !(span->W1 & 0x7E);

    if ((span->W0 & 0x1) && !(span->W1 & 0x1))
    {
        span->W0n = (span->W0 - 1) >> 1;
        span->W0d = (span->W0 + 1) >> 1;
        span->W1d = span->W1 >> 1;
    }
    else
    {
        span->W0n = span->W0 >> 1;
        span->W0d = span->W0 >> 1;
        span->W1d = span->W1 >> 1;
    }
}

/*
    Antialiasing
    W-Buffer
    With Texture
    0
    1, 3
    2
    without Texture
    2
    0, 1, 3

    => 20 Shader + 1x Shadow Mask
*/

// wide views always go through the hi-res position, which GPU3D already placed on the wide target
s32 ComputeRenderer::WideVertexX(s32 hiresx) const
{
    s32 x = std::max(hiresx + WideXAdjust, 0);
    return HiresCoordinates ? (x * ScaleFactor) >> 4 : (x >> 4) * ScaleFactor;
}

// and Y with a margin, on the target's rows, which start TargetMargin rows above DS line 0
s32 ComputeRenderer::WideVertexY(s32 hiresy) const
{
    s32 y = std::max(hiresy + WideYAdjust, 0);
    return HiresCoordinates ? (y * ScaleFactor) >> 4 : (y >> 4) * ScaleFactor;
}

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

void ComputeRenderer::DropPaceFences() noexcept
{
    for (int i = 0; i < PaceFenceCount; i++)
        glDeleteSync(PaceFences[i]);
    PaceFenceCount = 0;
}

// the oldest count fences are done with
void ComputeRenderer::PopPaceFences(int count) noexcept
{
    for (int i = 0; i < count; i++)
        glDeleteSync(PaceFences[i]);
    PaceFenceCount -= count;
    std::copy(PaceFences + count, PaceFences + count + PaceFenceCount, PaceFences);
}

// ComputePace drops finished fences in order and logs once a second; a failed poll counts as done.
void ComputeRenderer::UpdatePace(const GPU& gpu) noexcept
{
    if (gpu.ComputePace == 0)
    {
        DropPaceFences();
        return;
    }

    int done = 0;
    while (done < PaceFenceCount && glClientWaitSync(PaceFences[done], 0, 0) != GL_TIMEOUT_EXPIRED)
        done++;
    PopPaceFences(done);
    PaceLog.MaxPending = std::max(PaceLog.MaxPending, PaceFenceCount);

    // Debug only (computepace): once a second, renders submitted, skipped, kept, redraws, waits and timeouts.
    if (!gpu.ComputePaceLog)
        return;
    s64 now = SteadyNowNs();
    if (PaceLog.StartNs == 0)
        PaceLog.StartNs = now;
    if (now - PaceLog.StartNs >= 1000000000)
    {
        Platform::Log(Platform::LogLevel::Info, "COMPPACE mode=%d renders=%u skipped=%u kept=%u redraws=%u waits=%u "
            "wait_ms=%.1f timeouts=%u maxpending=%d\n",
            gpu.ComputePace, PaceLog.Renders, PaceLog.Skipped, PaceLog.Kept, PaceLog.Redraws, PaceLog.Waits,
            PaceLog.WaitNs / 1e6, PaceLog.Timeouts, PaceLog.MaxPending);
        PaceLog = {};
        PaceLog.StartNs = now;
    }
}

// GPU::ComputePace: holds the emulator thread until at most one earlier render is unfinished, sleeping 100 ms at most.
void ComputeRenderer::WaitForPace() noexcept
{
    s64 start = SteadyNowNs();
    s64 deadline = start + 100000000;
    PaceLog.Waits++;
    while (PaceFenceCount > 1)
    {
        s64 now = SteadyNowNs();
        if (now >= deadline)
        {
            PaceLog.Timeouts++;
            break;
        }

        if (glClientWaitSync(PaceFences[0], 0, (GLuint64)(deadline - now)) != GL_TIMEOUT_EXPIRED)
            PopPaceFences(1);
    }
    PaceLog.WaitNs += SteadyNowNs() - start;
}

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

// A render cannot be left out if a capture may read it, targets or settings changed, HalfCamera needs it, or it is 0.5 s old.
bool ComputeRenderer::CanSkipForPace(const GPU& gpu, bool keep, bool captured) const noexcept
{
    u32 captureCnt = gpu.GPU2D_A.CaptureCnt;
    bool captureArmed = (captureCnt & (1u << 31)) && ((captureCnt >> 29) & 0x3) != 1;
    bool halfCamIdle = gpu.GPU3D.GetHalfCamera() == 0
        || ((OptMask & ComputeOpt_HalfCamPace) && gpu.GPU3D.CanHalfCameraSkipRender());
    return gpu.VCount == 215 && !PaceRedraw && !ForceRender && !keep && !captured && !captureArmed
        && halfCamIdle && SteadyNowNs() - PaceRenderNs < 500000000;
}

// Adaptive3DCount guard bits; this mirrors CanSkipForPace term for term and must stay in step.
u32 ComputeRenderer::AdaptiveSkipWhy(const GPU& gpu, bool keep, bool captured) const noexcept
{
    u32 captureCnt = gpu.GPU2D_A.CaptureCnt;
    bool captureArmed = (captureCnt & (1u << 31)) && ((captureCnt >> 29) & 0x3) != 1;
    bool halfCamIdle = gpu.GPU3D.GetHalfCamera() == 0
        || ((OptMask & ComputeOpt_HalfCamPace) && gpu.GPU3D.CanHalfCameraSkipRender());
    u32 why = 0;
    if (gpu.VCount != 215 || PaceRedraw)
        why |= 1u << AdaptiveWhy_Line;
    if (ForceRender)
        why |= 1u << AdaptiveWhy_Force;
    if (keep)
        why |= 1u << AdaptiveWhy_Keep;
    if (captured)
        why |= 1u << AdaptiveWhy_Captured;
    if (captureArmed)
        why |= 1u << AdaptiveWhy_CaptureArmed;
    if (!halfCamIdle)
        why |= 1u << AdaptiveWhy_HalfCam;
    if (SteadyNowNs() - PaceRenderNs >= 500000000)
        why |= 1u << AdaptiveWhy_Old;
    return why;
}

// Draw a left-out render after all, from the 3D state latched at VBlank and line 215's textures.
void ComputeRenderer::RedrawSkippedFrame(GPU& gpu)
{
    if (!PaceStale)
        return;

    PaceRedraw = true;
    RenderFrame(gpu);
    PaceRedraw = false;
}

// Reset or savestate load: no scene to redraw, so the next render is drawn.
void ComputeRenderer::ResetPace() noexcept
{
    if (PaceStale)
        ForceRender = true;
    PaceStale = false;
    CapturedSinceRender = false;
    Cadence.Reset();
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

// Compute's passes from the clears to DepthBlend; returns whether the render is W-buffered.
bool ComputeRenderer::DrawCompute(GPU& gpu, int numPolygons, u32 numVariants, int numSetupIndices, int numYSpans,
    const Variant* variants, const u32* variantTileBound, u32 totalTileBound)
{
    // the GPU timers (GPU::ComputeTimers): each pass runs up to the next BeginGPUTimer
    BeginGPUTimer(ComputePass::Clear);
    UseProgram(ShaderClearCoarseBinMask);
    glDispatchCompute(TilesPerLine*TileLines/ClearCoarseBinMaskLocalSize, 1, 1);

    bool wbuffer = false;
    if (numYSpans > 0)
    {
        wbuffer = gpu.GPU3D.RenderPolygonRAM[0]->WBuffer;

        const bool directDispatch = gpu.ComputeDirectDispatch;
        const GLbitfield commandBarrier = directDispatch ? 0 : GL_COMMAND_BARRIER_BIT;

        UseProgram(ShaderClearIndirectWorkCount);
        glDispatchCompute((numVariants+31)/32, 1, 1);

        // calculate x-spans
        BeginGPUTimer(ComputePass::Interp);
        glBindImageTexture(0, YSpanIndicesTexture, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA16UI);
        // ComputeSSBO: the same buffer as a storage buffer; binding 3 is rebound before Rasterise.
        if (SetupSSBO)
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, YSpanIndicesTextureMemory);
        UseProgram(ShaderInterpXSpans[wbuffer]);
        glDispatchCompute((numSetupIndices + 31) / 32, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | commandBarrier);

        // bin polygons
        BeginGPUTimer(ComputePass::Bin);
        UseProgram(ShaderBinCombined);
        glDispatchCompute(((numPolygons + 31) / 32), ScreenWidth/CoarseTileW, ScreenHeight/CoarseTileH);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | commandBarrier);

        // calculate list offsets
        BeginGPUTimer(ComputePass::Offs);
        UseProgram(ShaderCalculateWorkListOffset);
        glDispatchCompute((numVariants + 31) / 32, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | commandBarrier);

        // sort shader work
        BeginGPUTimer(ComputePass::Sort);
        UseProgram(ShaderSortWork);
        if (directDispatch)
        {
            // A thread per work tile; binning stops at MaxWorkTiles (TargetFits caps it at 65535 groups).
            u32 sortCount = std::min(totalTileBound, (u32)MaxWorkTiles);
            glDispatchCompute(std::max((sortCount + 31) / 32, 1u), 1, 1);
        }
        else
        {
            glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, BinResultMemory);
            glDispatchComputeIndirect(offsetof(BinResultHeader, SortWorkWorkCount));
        }
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | commandBarrier);

        SLOW_LAP(Bin);
        // one timer over every variant's dispatch
        BeginGPUTimer(ComputePass::Rast);
        glActiveTexture(GL_TEXTURE0);

        for (int i = 0; i < TileLayers; i++)
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2+i, TileMemory[i]);

        // rasterise
        {
            bool highLightMode = gpu.GPU3D.RenderDispCnt & (1<<1);

            GLuint shadersNoTexture[] =
            {
                ShaderRasteriseNoTexture[wbuffer],
                ShaderRasteriseNoTexture[wbuffer],
                highLightMode
                    ? ShaderRasteriseNoTextureHighlight[wbuffer]
                    : ShaderRasteriseNoTextureToon[wbuffer],
                ShaderRasteriseNoTexture[wbuffer],
                ShaderRasteriseShadowMask[wbuffer]
            };
            GLuint shadersUseTexture[] =
            {
                ShaderRasteriseUseTextureModulate[wbuffer],
                ShaderRasteriseUseTextureDecal[wbuffer],
                highLightMode
                    ? ShaderRasteriseUseTextureHighlight[wbuffer]
                    : ShaderRasteriseUseTextureToon[wbuffer],
                ShaderRasteriseUseTextureDecal[wbuffer],
                ShaderRasteriseShadowMask[wbuffer]
            };

            GLuint prevShader = 0;
            s32 prevTexture = 0, prevSampler = 0;
            for (int i = 0; i < numVariants; i++)
            {
                GLuint shader = 0;
                if (variants[i].Texture == 0)
                {
                    shader = shadersNoTexture[variants[i].BlendMode];
                }
                else
                {
                    shader = shadersUseTexture[variants[i].BlendMode];
                    if (variants[i].Texture != prevTexture)
                    {
                        glBindTexture(GL_TEXTURE_2D_ARRAY, variants[i].Texture);
                        prevTexture = variants[i].Texture;
                    }
                    if (variants[i].Sampler != prevSampler)
                    {
                        glBindSampler(0, variants[i].Sampler);
                        prevSampler = variants[i].Sampler;
                    }
                }
                assert(shader != 0);
                if (shader != prevShader)
                {
                    UseProgram(shader);
                    prevShader = shader;
                }

                glUniform1ui(UniformIdxCurVariant, i);
                glUniform1ui(UniformIdxColorDither, ColorDither ? 1 : 0);
                // OptSmall: drop the texcoords' 4 fraction bits here, not in the shader; sizes are powers of two.
                float texcoordScale = (OptMask & ComputeOpt_Small) ? 1.f / 16.f : 1.f;
                glUniform2f(UniformIdxTextureSize, texcoordScale / variants[i].Width, texcoordScale / variants[i].Height);
                if (directDispatch)
                {
                    // A group per work tile, split across Y and Z; at least one so the shader loop covers the variant.
                    u32 groups = std::clamp(variantTileBound[i], 1u, (u32)MaxWorkTiles);
                    u32 chunks = (groups + 65534) / 65535;
                    glDispatchCompute(1, chunks, (groups + chunks - 1) / chunks);
                }
                else
                {
                    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, BinResultMemory);
                    glDispatchComputeIndirect(offsetof(BinResultHeader, VariantWorkCount) + i*4*4);
                }
            }
        }
    }
    else
    {
        for (int i = 0; i < TileLayers; i++)
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2+i, TileMemory[i]);
    }
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    SLOW_LAP(Rast);

    BeginGPUTimer(ComputePass::Depth);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, ClearBitmapTex[0]);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, ClearBitmapTex[1]);
    glActiveTexture(GL_TEXTURE0);

    // compose final image
#ifdef MELONADE_DEBUG_TOOLS
    if (DepthCounter)
        DepthCounter->Ring.BeginFrame(ComputeDepthCounter::Binding, ScreenWidth * ScreenHeight);
#endif
    UseProgram(ShaderDepthBlend[wbuffer]);
    glDispatchCompute(ScreenWidth/TileSize, ScreenHeight/TileSize, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
#ifdef MELONADE_DEBUG_TOOLS
    if (DepthCounter)
        DepthCounter->Ring.EndFrame();
#endif
    return wbuffer;
}

// The final pass into the image and the low-res one, from ResultValue or SporkGL's targets.
void ComputeRenderer::RunFinalPass(const GPU& gpu, bool spork)
{
    BeginGPUTimer(ComputePass::Final);
    glBindImageTexture(0, Framebuffer, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
    glBindImageTexture(1, LowResFramebuffer, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8UI);
    u32 finalPassShader = 0;
    if (gpu.GPU3D.RenderDispCnt & (1<<4))
        finalPassShader |= 0x4;
    if (gpu.GPU3D.RenderDispCnt & (1<<7))
        finalPassShader |= 0x2;
    // GPU::GLEdgeMark 0 (the app's "Edge marking" setting off) leaves edge marking out here too
    if ((gpu.GPU3D.RenderDispCnt & (1<<5)) && gpu.GLEdgeMark != 0)
        finalPassShader |= 0x1;
    
    if (spork)
    {
        // the same final pass, reading SporkGL's targets instead of ResultValue
        BindSporkTextures();
        UseProgram(ShaderSporkFinal[finalPassShader]);
    }
    else
        UseProgram(ShaderFinalPass[finalPassShader]);
    glDispatchCompute(ScreenWidth/32, ScreenHeight, 1);
    // the compositor reads the 3D image with texelFetch, and capture reads the low res one with glReadPixels
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);
    SLOW_LAP(Final);
}

void ComputeRenderer::RenderFrame(GPU& gpu)
{
#ifdef MELONADE_DEBUG_TOOLS
    RenderFrameStartNs = SteadyNowNs();
    Slow = {};
    SlowLast = RenderFrameStartNs;
    SlowFirsts = 0;
    // the SPORK line's pace wait, for a render SporkGL draws
    s64 paceWaitNs = 0;
    // a render that returns early draws nothing, so GetLine's capture wait isn't SporkGL's
    SporkLastDrawn = false;
    if (gpu.ComputeTimers || gpu.ComputePeaks || gpu.ComputeSync || Stats)
        UpdateStats(gpu);
    Hash3DFullOn = gpu.Hash3DFullLogging;
#endif
    CaptureSpinUs = ResolveCaptureSpinUs(gpu.CaptureSpinUs);
    // the COMPWHY log tells a swap with the same scene from one with a new scene
    gpu.GPU3D.SceneHashLogging = gpu.ComputeWhy;

    // GPU::ComputePace: leaves a fence for each earlier render the GPU hasn't finished
    if (gpu.ComputePace != 0 || PaceFenceCount != 0)
        UpdatePace(gpu);
    // An earlier unfinished render means the GPU is behind; counted once per frame, not for redraws.
    if (gpu.VCount == 215 && !PaceRedraw)
        gpu.Adaptive3DCount.Late += PaceFenceCount >= 1;
    SLOW_LAP(Pace);
    // whether line 0 of this frame read the 3D back, for CanSkipForPace
    bool captured = CapturedSinceRender;
    if (gpu.VCount == 215)
        CapturedSinceRender = false;

    bool keep = KeepRequested;
    KeepRequested = false;
    // an earlier readback is of the frame this replaces (a skipped one too, to keep it simple)
    DropEarlyCapture();

    // Targets match the polygons drawn here; shaders for a new width compile right here.
    ForcedTileSize = ForcedTileSizeOf(gpu);
    // ComputeOpt bits are shader defines, so a change recompiles like a new target; bit 8 needs bit 7.
    int optMask = gpu.ComputeOpt & ComputeOpt_All;
    if (!(optMask & ComputeOpt_PackAttr))
        optMask &= ~ComputeOpt_OneTileBuffer;
    bool optChanged = ((optMask ^ OptMask) & ComputeOpt_Shaders) != 0 || TileLayersFor(optMask) != TileLayers;
    OptMask = optMask;
    // ComputeBin, ComputeSSBO, ComputeCalc and ComputeFlat are shader defines and recompile the same way.
    int binMode = std::clamp(gpu.ComputeBin, 0, 3);
    int calcMode = std::clamp(gpu.ComputeCalc, 0, 1);
    int flatMode = std::clamp(gpu.ComputeFlat, 0, 1);
    if (binMode != BinMode || gpu.ComputeSSBO != SetupSSBO || calcMode != CalcMode || flatMode != FlatMode)
    {
        BinMode = binMode;
        SetupSSBO = gpu.ComputeSSBO;
        CalcMode = calcMode;
        FlatMode = flatMode;
        optChanged = true;
    }
    // PreciseDepth is read here, not from the polygons, so a loaded state does not compile twice.
    PreciseZWanted = gpu.PreciseDepth;
    if (PreciseZWanted != PreciseZ)
        optChanged = true;
    // ComputeOpt_SwapSkip: GPU3D compares each swap's scene with the last one from the next VBlank on.
    gpu.GPU3D.SceneRepeatCheck = (OptMask & ComputeOpt_SwapSkip) != 0;
    bool identical = gpu.GPU3D.RenderFrameIdentical
        || ((OptMask & ComputeOpt_SwapSkip) && gpu.GPU3D.RenderSceneRepeated);
    // Polygon list size goes by the target and the latched scene's wide list, not WidePolys, which reaches a scene at its swap.
    WideList = gpu.GPU3D.RenderWideList;
    // Read GPU::SporkGL first: the resize and the batch's first step go by it.
    UpdateSporkMode(gpu);
    UpdateFuseMode(gpu);
    // SporkGL on: drop Compute's work buffers before SporkGL's targets exist so both are not held at once.
    if (ComputeWorkFreeAsked)
    {
        ComputeWorkFreeAsked = false;
        if (DefersComputeWork() && ComputeWorkAlloc)
            FreeComputeWork();
    }
    int targetWidth = FrameTargetWidth(gpu);
    int targetMargin = FrameTargetMargin(gpu, targetWidth);
    if (targetWidth != TargetWidth || targetMargin != TargetMargin
        || TileSizeFor(targetWidth, targetMargin, ScaleFactor, ForcedTileSize) != TileSize || optChanged
        || MaxPolygonsFor(targetWidth, WideList) != MaxPolygons)
    {
        keep = false;
        ResizeTargets(ScaleFactor, HiresCoordinates, targetWidth, targetMargin);
        int current, count;
        while (NeedsShaderCompile())
            ShaderCompileStep(current, count);
    }
    if (NeedsShaderCompile())
    {
        int current, count;
        while (NeedsShaderCompile())
            ShaderCompileStep(current, count);
    }
    SLOW_LAP(Resize);
#ifdef MELONADE_DEBUG_TOOLS
    // after the compile above, which builds DepthBlend with the counters too while they're on
    if (gpu.ComputeDepthStats || DepthStatsOn || DepthCounter)
        UpdateDepthStats(gpu);
#endif
    // Runs after setup and compile, before anything else this frame, which is the game's first frame.
    if (WarmPending)
    {
        WarmPending = false;
        if (WarmEnabled)
            Warm();
    }
    SLOW_LAP(Warm);

    // A missing program (COMPFAIL) draws nothing, and both images are cleared once since neither has this config's frame.
    if (MissingPrograms != 0)
    {
        if (!MissingLogged)
        {
            MissingLogged = true;
            ClearImages();
            Platform::Log(Platform::LogLevel::Error, "COMPFAIL %d of the 33 programs didn't build, the 3D isn't drawn\n", MissingPrograms);
        }
        // The blank image has nothing stale to redraw, and the first render after the programs return must draw.
        PaceStale = false;
        ForceRender = true;
        return;
    }

    WideFrame = TargetWidth != WideMelon::NativeWidth || gpu.GPU3D.RenderViewWidth != WideMelon::NativeWidth;
    WideXAdjust = (TargetWidth - gpu.GPU3D.RenderViewWidth) << 3;
    WideFrameY = TargetMargin != 0 || gpu.GPU3D.RenderViewMargin != 0;
    WideYAdjust = (TargetMargin - gpu.GPU3D.RenderViewMargin) << 4;

    assert(!NeedsShaderCompile());
    // New targets are empty and a frame after a paced skip is never the same; a redraw leaves the texture cache alone.
    bool redraw = PaceRedraw && PaceStale;
    u8 clrBitmapDirty = 0;
    bool texInvalidated = false;
    bool vramDirty = !redraw && Texcache.Update(gpu, clrBitmapDirty, texInvalidated);
    SLOW_LAP(Texcache);
    // TexSkip: a VRAM write counts only if cached textures or the clear bitmap could change the output.
    bool clearBitmapChanged = (gpu.GPU3D.RenderDispCnt & (1<<14)) && (ClearBitmapDirty | clrBitmapDirty) != 0;
    bool texChanged = vramDirty;
    if (OptMask & ComputeOpt_TexSkip)
        texChanged = vramDirty && (texInvalidated || TexcacheEmptied || clearBitmapChanged);

    // debug only: what keeps this frame from being left out as identical, a bit per Why_ cause
    u32 why = 0;
    if (gpu.ComputeWhy)
    {
        LogWhy(gpu);
        if (gpu.VCount == 215 && !PaceRedraw)
            WhyLog.Frames++;
        else
            WhyLog.Extra++;

        u8 change = gpu.GPU3D.RenderFrameChange;
        if (!identical)
        {
            if (change & GPU3D::FrameChange_Flush) why |= 1 << Why_Flush;
            if (change & GPU3D::FrameChange_Regs) why |= 1 << Why_Regs;
            if (change & GPU3D::FrameChange_HalfCam) why |= 1 << Why_HalfCam;
            // HalfCamera outside VBlank, or the latched state was replaced (state load, reset, engine off).
            if (change == 0) why |= 1 << Why_Other;
        }
        if (texChanged)
        {
            if (texInvalidated || TexcacheEmptied) why |= 1 << Why_TexInval;
            else if (clearBitmapChanged) why |= 1 << Why_ClearBitmap;
            else why |= 1 << Why_TexDirty;
        }
        if (ForceRender) why |= 1 << Why_Force;
        if (PaceStale) why |= 1 << Why_Stale;
    }

    // Identical: the same latched state, textures, settings and targets, so a render writes the same pixels.
    if (!redraw && !texChanged && identical && !ForceRender && !PaceStale)
    {
        // With TexSkip the clear bitmap VRAM can be written while the mode is off; its bits wait for the mode.
        ClearBitmapDirty |= clrBitmapDirty;
        if (gpu.ComputeWhy)
        {
            WhyLog.Same++;
            WhyLog.TexSaved += vramDirty;
            WhyLog.SwapSaved += !gpu.GPU3D.RenderFrameIdentical;
        }
#ifdef MELONADE_DEBUG_TOOLS
        if (Stats)
            Stats->Sec.Skipped++;
#endif
        if (gpu.VCount == 215)
            Cadence.NoteIdentical();
        return;
    }

    // Adaptive3D: a changed or left-out-scene frame is drawn when the cadence says so; divisor 1 always draws.
    bool adaptiveAsked = gpu.VCount == 215 && !PaceRedraw;
    if (adaptiveAsked)
    {
        int divisor = std::clamp(gpu.Adaptive3D, 1, AdaptiveCadence::MaxDivisor);
        bool changed = texChanged || !identical || ForceRender;
        bool canSkip = divisor > 1 && CanSkipForPace(gpu, keep, captured);
        u32 refusedBefore = gpu.Adaptive3DCount.Refused;
        bool draw = Cadence.Decide(divisor, changed, PaceStale, canSkip, gpu.Adaptive3DCount);
        if (gpu.Adaptive3DCount.Refused != refusedBefore)
            gpu.Adaptive3DCount.CountWhy(AdaptiveSkipWhy(gpu, keep, captured));
        if (!draw)
        {
            ClearBitmapDirty |= clrBitmapDirty;
            PaceStale = true;
            return;
        }
    }

    if (gpu.ComputePace != 0 && PaceFenceCount >= 2)
    {
        if (gpu.ComputePace == 2 && CanSkipForPace(gpu, keep, captured))
        {
            // Left out like an identical frame, but the scene changed, so keep the clear bitmap bits for the next render.
            ClearBitmapDirty |= clrBitmapDirty;
            PaceStale = true;
            PaceLog.Skipped++;
            WhyLog.Paced += gpu.ComputeWhy;
            // the cadence's scenes since its last draw stand, as this one wasn't drawn either
            if (adaptiveAsked)
                Cadence.UndoDraw(gpu.Adaptive3DCount);
            return;
        }

        // it has to be drawn, so the queue is kept short by waiting
        if (gpu.ComputePace == 2)
            PaceLog.Kept++;
#ifdef MELONADE_DEBUG_TOOLS
        s64 waitedBefore = PaceLog.WaitNs;
#endif
        WaitForPace();
#ifdef MELONADE_DEBUG_TOOLS
        paceWaitNs = PaceLog.WaitNs - waitedBefore;
#endif
    }
    SLOW_LAP(Pace);

    if (gpu.ComputeWhy)
    {
        WhyLog.Renders++;
        WhyLog.Captured += captured;
        WhyLog.FlushSame += (why & (1 << Why_Flush)) && (gpu.GPU3D.RenderFrameChange & GPU3D::FrameChange_FlushSame);
        for (int i = 0; i < Why_Count; i++)
        {
            WhyLog.Cause[i] += (why >> i) & 1;
            WhyLog.Sole[i] += why == (1u << i);
        }
    }

    if (redraw)
        PaceLog.Redraws++;
    PaceStale = false;
    ForceRender = false;
    TexcacheEmptied = false;

    // the final pass writes every texel of the image, so the spare one needs nothing else
    if (keep)
        KeepFramebuffer();

    // if we're using a clear bitmap, set that up
    ClearBitmapDirty |= clrBitmapDirty;
    if (gpu.GPU3D.RenderDispCnt & (1<<14))
    {
        if (ClearBitmapDirty & (1<<0))
        {
            u16* vram = (u16*)&gpu.VRAMFlat_Texture[0x40000];
            for (int i = 0; i < 256*256; i++)
            {
                u16 color = vram[i];
                u32 r = (color << 1) & 0x3E; if (r) r++;
                u32 g = (color >> 4) & 0x3E; if (g) g++;
                u32 b = (color >> 9) & 0x3E; if (b) b++;
                u32 a = (color & 0x8000) ? 31 : 0;

                ClearBitmap[0][i] = r | (g << 8) | (b << 16) | (a << 24);
            }

            glBindTexture(GL_TEXTURE_2D, ClearBitmapTex[0]);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 256, GL_RED_INTEGER, GL_UNSIGNED_INT, ClearBitmap[0]);
        }

        if (ClearBitmapDirty & (1<<1))
        {
            u16* vram = (u16*)&gpu.VRAMFlat_Texture[0x60000];
            for (int i = 0; i < 256*256; i++)
            {
                u16 val = vram[i];
                u32 depth = ((val & 0x7FFF) * 0x200) + 0x1FF;
                u32 fog = (val & 0x8000) << 9;

                ClearBitmap[1][i] = depth | fog;
            }

            glBindTexture(GL_TEXTURE_2D, ClearBitmapTex[1]);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 256, GL_RED_INTEGER, GL_UNSIGNED_INT, ClearBitmap[1]);
        }

        ClearBitmapDirty = 0;
    }
    SLOW_LAP(ClearBitmap);

    int numYSpans = 0;
    int numSetupIndices = 0;
    // Only polygons that fit the span buffers are kept; WideMelon's wide list can exceed MaxPolygons.
    int numPolygons = std::min((int)gpu.GPU3D.RenderNumPolygons, MaxPolygons);
    const int maxSetupIndices = (int)YSpanIndices.size();

    /*
        Some games really like to spam small textures, often
        to store the data like PPU tiles. E.g. Shantae
        or some Mega Man game. Fortunately they are usually kind
        enough to not vary the texture size all too often (usually
        they just use 8x8 or 16x for everything).

        This is the reason we have this whole mess where textures of
        the same size are put into array textures. This allows
        to increase the batch size.
        Less variance between each Variant hah!
    */
    u32 numVariants = 0, prevVariant, prevTexLayer;
    Variant variants[MaxVariants];
    // Upper bound of tiles each variant's polygons could bin to, from bounding boxes; sizes the work groups.
    u32 variantTileBound[MaxVariants];
    u32 totalTileBound = 0;

    bool enableTextureMaps = gpu.GPU3D.RenderDispCnt & (1<<0);
    // the positions SporkGL's hulls are made from, after the loop, while it could draw this render
    const bool sporkPositions = SporkWanted != 0 && SporkReady;

    for (int i = 0; i < numPolygons; i++)
    {
        Polygon* polygon = gpu.GPU3D.RenderPolygonRAM[i];

        u32 nverts = polygon->NumVertices;
        u32 vtop = polygon->VTop, vbot = polygon->VBottom;

        u32 curVL = vtop, curVR = vtop;
        u32 nextVL, nextVR;

        RenderPolygons[i].FirstXSpan = numSetupIndices;
        RenderPolygons[i].Attr = polygon->Attr;

        bool foundVariant = false;
        if (i > 0)
        {
            // if the whole texture attribute matches
            // the texture layer will also match
            Polygon* prevPolygon = gpu.GPU3D.RenderPolygonRAM[i - 1];
            foundVariant = prevPolygon->TexParam == polygon->TexParam
                && prevPolygon->TexPalette == polygon->TexPalette
                && (prevPolygon->Attr & 0x30) == (polygon->Attr & 0x30)
                && prevPolygon->IsShadowMask == polygon->IsShadowMask;
        }

        if (!foundVariant)
        {
            Variant variant;
            variant.BlendMode = polygon->IsShadowMask ? 4 : ((polygon->Attr >> 4) & 0x3);
            variant.Texture = 0;
            variant.Sampler = 0;
            u32* textureLastVariant = nullptr;
            // we always need to look up the texture to get the layer of the array texture
            if (enableTextureMaps && (polygon->TexParam >> 26) & 0x7)
            {
#ifdef MELONADE_DEBUG_TOOLS
                // a texture the cache doesn't have yet is decoded and uploaded here
                s64 texStart = SteadyNowNs();
#endif
                Texcache.GetTexture(gpu, polygon->TexParam, polygon->TexPalette, variant.Texture, prevTexLayer, textureLastVariant);
#ifdef MELONADE_DEBUG_TOOLS
                Slow.TexGet += SteadyNowNs() - texStart;
#endif
                bool wrapS = (polygon->TexParam >> 16) & 1;
                bool wrapT = (polygon->TexParam >> 17) & 1;
                bool mirrorS = (polygon->TexParam >> 18) & 1;
                bool mirrorT = (polygon->TexParam >> 19) & 1;
                variant.Sampler = Samplers[(wrapS ? (mirrorS ? 2 : 1) : 0) + (wrapT ? (mirrorT ? 2 : 1) : 0) * 3];

                if (*textureLastVariant < numVariants && variants[*textureLastVariant] == variant)
                {
                    foundVariant = true;
                    prevVariant = *textureLastVariant;
                }
            }

            if (!foundVariant)
            {
                for (int j = numVariants - 1; j >= 0; j--)
                {
                    if (variants[j] == variant)
                    {
                        foundVariant = true;
                        prevVariant = j;
                        goto foundVariant;
                    }
                }

                if (numVariants == MaxVariants)
                {
                    // out of variants, drop this polygon and the rest of the frame
                    numPolygons = i;
                    break;
                }
                prevVariant = numVariants;
                variantTileBound[numVariants] = 0;
                variants[numVariants] = variant;
                variants[numVariants].Width = TextureWidth(polygon->TexParam);
                variants[numVariants].Height = TextureHeight(polygon->TexParam);
                numVariants++;
            foundVariant:;

                if (textureLastVariant)
                    *textureLastVariant = prevVariant;
            }
        }
        RenderPolygons[i].Variant = prevVariant;
        RenderPolygons[i].TextureLayer = (float)prevTexLayer;

        if (polygon->FacingView)
        {
            nextVL = curVL + 1;
            if (nextVL >= nverts) nextVL = 0;
            nextVR = curVR - 1;
            if ((s32)nextVR < 0) nextVR = nverts - 1;
        }
        else
        {
            nextVL = curVL - 1;
            if ((s32)nextVL < 0) nextVL = nverts - 1;
            nextVR = curVR + 1;
            if (nextVR >= nverts) nextVR = 0;
        }

        s32 scaledPositions[10][2];
        s32 ytop = ScreenHeight, ybot = 0;
        for (int i = 0; i < polygon->NumVertices; i++)
        {
            if (HiresCoordinates)
            {
                scaledPositions[i][0] = (polygon->Vertices[i]->HiresPosition[0] * ScaleFactor) >> 4;
                scaledPositions[i][1] = (polygon->Vertices[i]->HiresPosition[1] * ScaleFactor) >> 4;
            }
            else
            {
                scaledPositions[i][0] = polygon->Vertices[i]->FinalPosition[0] * ScaleFactor;
                scaledPositions[i][1] = polygon->Vertices[i]->FinalPosition[1] * ScaleFactor;
            }
            if (WideFrame)
                scaledPositions[i][0] = WideVertexX(polygon->Vertices[i]->HiresPosition[0]);
            if (WideFrameY)
                scaledPositions[i][1] = WideVertexY(polygon->Vertices[i]->HiresPosition[1]);
            ytop = std::min(scaledPositions[i][1], ytop);
            ybot = std::max(scaledPositions[i][1], ybot);
        }

        // The span buffers are sized by guesses: one y-span per vertex side and one setup index per line.
        if (numYSpans + 2 * (int)nverts > YSpanSetupLimit
            || numSetupIndices + std::max(ybot - ytop, 1) > maxSetupIndices)
        {
            numPolygons = i;
            break;
        }

        RenderPolygons[i].YTop = ytop;
        RenderPolygons[i].YBot = ybot;
        RenderPolygons[i].XMin = ScreenWidth;
        RenderPolygons[i].XMax = 0;

        if (ybot == ytop)
        {
            vtop = 0; vbot = 0;

            RenderPolygons[i].YBot++;

            int j = 1;
            if (scaledPositions[j][0] < scaledPositions[vtop][0]) vtop = j;
            if (scaledPositions[j][0] > scaledPositions[vbot][0]) vbot = j;

            j = nverts - 1;
            if (scaledPositions[j][0] < scaledPositions[vtop][0]) vtop = j;
            if (scaledPositions[j][0] > scaledPositions[vbot][0]) vbot = j;

            assert(numYSpans < MaxYSpanSetups);
            u32 curSpanL = numYSpans;
            SetupYSpanDummy(&RenderPolygons[i], &YSpanSetups[numYSpans++], polygon, vtop, 0, scaledPositions);
            assert(numYSpans < MaxYSpanSetups);
            u32 curSpanR = numYSpans;
            SetupYSpanDummy(&RenderPolygons[i], &YSpanSetups[numYSpans++], polygon, vbot, 1, scaledPositions);

            YSpanIndices[numSetupIndices].PolyIdx = i;
            YSpanIndices[numSetupIndices].SpanIdxL = curSpanL;
            YSpanIndices[numSetupIndices].SpanIdxR = curSpanR;
            YSpanIndices[numSetupIndices].Y = ytop;
            numSetupIndices++;
        }
        else
        {
            u32 curSpanL = numYSpans;
            assert(numYSpans < MaxYSpanSetups);
            SetupYSpan(&RenderPolygons[i], &YSpanSetups[numYSpans++], polygon, curVL, nextVL, 0, scaledPositions);
            u32 curSpanR = numYSpans;
            assert(numYSpans < MaxYSpanSetups);
            SetupYSpan(&RenderPolygons[i], &YSpanSetups[numYSpans++], polygon, curVR, nextVR, 1, scaledPositions);

            for (u32 y = ytop; y < ybot; y++)
            {
                if (y >= scaledPositions[nextVL][1] && curVL != polygon->VBottom)
                {
                    while (y >= scaledPositions[nextVL][1] && curVL != polygon->VBottom)
                    {
                        curVL = nextVL;
                        if (polygon->FacingView)
                        {
                            nextVL = curVL + 1;
                            if (nextVL >= nverts)
                                nextVL = 0;
                        }
                        else
                        {
                            nextVL = curVL - 1;
                            if ((s32)nextVL < 0)
                                nextVL = nverts - 1;
                        }
                    }


                    assert(numYSpans < MaxYSpanSetups);
                    curSpanL = numYSpans;
                    SetupYSpan(&RenderPolygons[i], &YSpanSetups[numYSpans++], polygon, curVL, nextVL, 0, scaledPositions);
                }
                if (y >= scaledPositions[nextVR][1] && curVR != polygon->VBottom)
                {
                    while (y >= scaledPositions[nextVR][1] && curVR != polygon->VBottom)
                    {
                        curVR = nextVR;
                        if (polygon->FacingView)
                        {
                            nextVR = curVR - 1;
                            if ((s32)nextVR < 0)
                                nextVR = nverts - 1;
                        }
                        else
                        {
                            nextVR = curVR + 1;
                            if (nextVR >= nverts)
                                nextVR = 0;
                        }
                    }

                    assert(numYSpans < MaxYSpanSetups);
                    curSpanR = numYSpans;
                    SetupYSpan(&RenderPolygons[i] ,&YSpanSetups[numYSpans++], polygon, curVR, nextVR, 1, scaledPositions);
                }

                YSpanIndices[numSetupIndices].PolyIdx = i;
                YSpanIndices[numSetupIndices].SpanIdxL = curSpanL;
                YSpanIndices[numSetupIndices].SpanIdxR = curSpanR;
                YSpanIndices[numSetupIndices].Y = y;
                numSetupIndices++;
            }
        }

        {
            // Tiles the bounding box touches, a pixel wider each side for edge rounding; bottom Y is exclusive.
            const RenderPolygon& rp = RenderPolygons[i];
            s32 tileX0 = std::max(rp.XMin - 1, 0) / TileSize;
            s32 tileX1 = std::min(rp.XMax + 1, ScreenWidth - 1) / TileSize;
            s32 tileY0 = std::max(rp.YTop, 0) / TileSize;
            s32 tileY1 = (std::min(rp.YBot, ScreenHeight) - 1) / TileSize;
            if (tileX1 >= tileX0 && tileY1 >= tileY0 && rp.YBot > 0)
            {
                u32 tiles = (u32)((tileX1 - tileX0 + 1) * (tileY1 - tileY0 + 1));
                variantTileBound[prevVariant] += tiles;
                totalTileBound += tiles;
            }
        }
        if (sporkPositions)
            memcpy(SporkPositions[i], scaledPositions, nverts * sizeof(scaledPositions[0]));

        //printf("polygon min max %d %d | %d %d\n", RenderPolygons[i].XMin, RenderPolygons[i].XMinY, RenderPolygons[i].XMax, RenderPolygons[i].XMaxY);
    }

    /*for (u32 i = 0; i < RenderNumPolygons; i++)
    {
        if (RenderPolygons[i].Variant >= numVariants)
        {
            printf("blarb2 %d %d %d\n", RenderPolygons[i].Variant, i, RenderNumPolygons);
        }
        //assert(RenderPolygons[i].Variant < numVariants);
    }*/

#ifdef MELONADE_DEBUG_TOOLS
    // before this render is counted, so each line has whole renders
    if (SporkWanted != 0)
    {
        if (SporkMemPending)
        {
            SporkMemPending = false;
            LogSporkMemory("targets", -1);
        }
        LogSpork();
    }
#endif
    // whether SporkGL draws this render, else why not (counted for the SPORK line)
    const bool spork = SporkWanted != 0 && SporkFallback(gpu, totalTileBound) == SporkWhy_Draw;
    // computefuse: FusedTile draws this render (mode 1) or runs after Compute's passes to compare (mode 2), else why not
    const int fuseMode = FuseMode();
    if (fuseMode != 0)
        LogFuse();
    const int fuseWhy = fuseMode != 0 ? FuseFallback(gpu, totalTileBound, numPolygons, numYSpans, numVariants, variants)
        : FuseWhy_Count;
    const bool fused = fuseMode == 1 && fuseWhy == FuseWhy_Draw;
    const bool fuseCheck = fuseMode == 2 && fuseWhy == FuseWhy_Draw;
#ifdef MELONADE_DEBUG_TOOLS
    // SPORK line times before the hulls and of the hulls, counted once the render is sure to be drawn.
    s64 setupNs = 0, hullNs = 0;
#endif
    if (spork)
    {
        // its hulls, in a loop of their own so the SPORK line times it with two clock reads
#ifdef MELONADE_DEBUG_TOOLS
        const s64 hullStart = SteadyNowNs();
        setupNs = hullStart - RenderFrameStartNs - paceWaitNs;
#endif
        SporkVertexCount = SporkIndexCount = 0;
        for (int i = 0; i < numPolygons; i++)
            SetSporkGeometry(i, *gpu.GPU3D.RenderPolygonRAM[i]);
        SporkFirstIndex[numPolygons] = SporkIndexCount;
        SporkFirstVertex[numPolygons] = SporkVertexCount;
#ifdef MELONADE_DEBUG_TOOLS
        hullNs = SteadyNowNs() - hullStart;
#endif
    }
    SLOW_LAP(Setup);
    // Compute's passes draw this render: all in Compute mode, as a fallback in SporkGL, or both in check mode.
    const bool computePasses = (!spork || SporkWanted == 2) && !fused;
    // Fused renders use Compute's work buffers too (final tile memory, bins), so SporkGL's empty ones are allocated for them.
    const bool needsWork = computePasses || fused;
    // Give Compute's work buffers storage if SporkGL left them empty, unless retries are paused (AllocRetryIn).
    if (needsWork && !ComputeWorkAlloc)
    {
        if (AllocRetryIn > 0)
            AllocRetryIn--;
        else
        {
            s64 start = SteadyNowNs();
            AllocComputeWork();
            double allocMs = (SteadyNowNs() - start) / 1e6;
            if (SporkWanted != 0)
            {
                SporkLog.Allocs++;
                SporkLog.AllocMs += allocMs;
            }
#ifdef MELONADE_DEBUG_TOOLS
            LogSporkMemory("alloc", allocMs);
#endif
            SLOW_LAP(Grow);
        }
    }
    // the frame isn't drawn then (below), so nothing grows for it
    const bool workMissing = needsWork && !ComputeWorkAlloc;
    // SporkGL's draws only use the X spans of what grows
    const u32 tileBound = computePasses ? totalTileBound : 0;
    if (numYSpans > 0 && !workMissing)
    {
        // Make room in the tile memory and X spans for this frame; with ComputeGrow off take the most at first use.
        if (gpu.ComputeGrow)
            GrowWorkBuffers(tileBound, (u32)numSetupIndices);
        else
            GrowWorkBuffers(computePasses ? (u32)MaxWorkTiles : 0, (u32)maxSetupIndices);
        SLOW_LAP(Grow);
    }

    // After a failed grow the frame is not drawn and the image stays as the last render left it.
    if (workMissing
        || (numYSpans > 0 && (std::min(tileBound, (u32)MaxWorkTiles) > (u32)WorkTileRoom || numSetupIndices > XSpanRoom)))
    {
        if (keep)
        {
            SpareFramebuffer = Framebuffer;
            Framebuffer = KeptFramebuffer;
            KeptFramebuffer = 0;
        }
        ForceRender = true;
        // Not counted as SporkGL's in the SPORK line (check mode, or an X span room too small).
        if (spork)
            SporkLog.Renders[SporkWhy_Draw]--;
        if (fuseWhy == FuseWhy_Draw)
        {
            FuseLog.Renders[FuseWhy_Draw]--;
            FuseLog.Chunks -= (u64)FuseChunks;
            if (totalTileBound > (u32)MaxWorkTiles)
                FuseLog.Overbound--;
        }
#ifdef MELONADE_DEBUG_TOOLS
        LogSlow(numPolygons, numVariants, totalTileBound, numSetupIndices);
#endif
        return;
    }
#ifdef MELONADE_DEBUG_TOOLS
    if (spork)
    {
        SporkLog.SetupNs += setupNs;
        SporkLog.HullNs += hullNs;
        SporkLog.PaceNs += paceWaitNs;
    }
    SporkLastDrawn = spork;
#endif

    if (numYSpans > 0)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, YSpanSetupMemory);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(SpanSetupY)*numYSpans, YSpanSetups);

        glBindBuffer(GL_TEXTURE_BUFFER, YSpanIndicesTextureMemory);
        glBufferSubData(GL_TEXTURE_BUFFER, 0, numSetupIndices*4*2, YSpanIndices.data());

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, RenderPolygonMemory);
        // new storage, else Adreno lets this overwrite what the last render's SporkGL draws still read (code-notes.md)
        if (SporkReady)
            glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(RenderPolygon)*RenderPolygonCapacity, nullptr, GL_DYNAMIC_DRAW);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, numPolygons*sizeof(RenderPolygon), RenderPolygons);
        if (SporkReady)
        {
            glBindTexture(GL_TEXTURE_BUFFER, SporkPolygonTex);
            glTexBuffer(GL_TEXTURE_BUFFER, GL_R32UI, RenderPolygonMemory);
            glBindTexture(GL_TEXTURE_BUFFER, 0);
        }
        // we haven't accessed image data yet, so we don't need to invalidate anything
    }

    //printf("found via %d %d %d of %d\n", foundviatexcache, foundviaprev, numslow, RenderNumPolygons);

    // bind everything
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, RenderPolygonMemory);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, XSpanSetupMemory);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, YSpanSetupMemory);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, FinalTileMemory);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, BinResultMemory);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, WorkDescMemory);

    MetaUniform meta;
    meta.DispCnt = gpu.GPU3D.RenderDispCnt;
    meta.NumPolygons = numPolygons;
    meta.NumVariants = numVariants;
    meta.AlphaRef = gpu.GPU3D.RenderAlphaRef;
    {
        u32 r = (gpu.GPU3D.RenderClearAttr1 << 1) & 0x3E; if (r) r++;
        u32 g = (gpu.GPU3D.RenderClearAttr1 >> 4) & 0x3E; if (g) g++;
        u32 b = (gpu.GPU3D.RenderClearAttr1 >> 9) & 0x3E; if (b) b++;
        u32 a = (gpu.GPU3D.RenderClearAttr1 >> 16) & 0x1F;
        meta.ClearColor = r | (g << 8) | (b << 16) | (a << 24);
        meta.ClearDepth = ((gpu.GPU3D.RenderClearAttr2 & 0x7FFF) * 0x200) + 0x1FF;
        meta.ClearAttr = gpu.GPU3D.RenderClearAttr1 & 0x3F008000;

        // Native pixels wrapping at 256 across the target, x=0 at the centre 256 columns of a wide one.
        int xorigin = (TargetWidth - WideMelon::NativeWidth) / 2;
        meta.ClearBitmapOffset[0] = ((int)((gpu.GPU3D.RenderClearAttr2 >> 16) & 0xFF) - xorigin) & 0xFF;
        meta.ClearBitmapOffset[1] = ((int)((gpu.GPU3D.RenderClearAttr2 >> 24) & 0xFF) - TargetMargin) & 0xFF;
    }
    for (u32 i = 0; i < 32; i++)
    {
        u32 color = gpu.GPU3D.RenderToonTable[i];
        u32 r = (color << 1) & 0x3E;
        u32 g = (color >> 4) & 0x3E;
        u32 b = (color >> 9) & 0x3E;
        if (r) r++;
        if (g) g++;
        if (b) b++;

        meta.ToonTable[i*4+0] = r | (g << 8) | (b << 16);
    }
    for (u32 i = 0; i < 34; i++)
    {
        meta.ToonTable[i*4+1] = gpu.GPU3D.RenderFogDensityTable[i];
    }
    for (u32 i = 0; i < 8; i++)
    {
        u32 color = gpu.GPU3D.RenderEdgeTable[i];
        u32 r = (color << 1) & 0x3E;
        u32 g = (color >> 4) & 0x3E;
        u32 b = (color >> 9) & 0x3E;
        if (r) r++;
        if (g) g++;
        if (b) b++;

        meta.ToonTable[i*4+2] = r | (g << 8) | (b << 16);
    }
    meta.FogOffset = gpu.GPU3D.RenderFogOffset;
    meta.FogShift = gpu.GPU3D.RenderFogShift;
    {
        u32 fogR = (gpu.GPU3D.RenderFogColor << 1) & 0x3E; if (fogR) fogR++;
        u32 fogG = (gpu.GPU3D.RenderFogColor >> 4) & 0x3E; if (fogG) fogG++;
        u32 fogB = (gpu.GPU3D.RenderFogColor >> 9) & 0x3E; if (fogB) fogB++;
        u32 fogA = (gpu.GPU3D.RenderFogColor >> 16) & 0x1F;
        meta.FogColor = fogR | (fogG << 8) | (fogB << 16) | (fogA << 24);
    }

    glBindBuffer(GL_UNIFORM_BUFFER, MetaUniformMemory);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(MetaUniform), &meta);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, MetaUniformMemory);
    SLOW_LAP(Upload);

#ifdef MELONADE_DEBUG_TOOLS
    if (Stats)
    {
        Stats->NoteFrame((u32)numPolygons, numVariants, numYSpans > 0 ? numVariants : 0, (u32)numSetupIndices, (u32)numYSpans, totalTileBound,
            numPolygons < (int)gpu.GPU3D.RenderNumPolygons);
        Stats->BeginSet(false);
    }
#endif

    // SporkGL draws the render, else Compute's passes do; check mode (2) compares SporkGL's targets with DepthBlend's.
    if (spork && SporkWanted != 2)
        Greg::RunFrame(*this, gpu, numPolygons, numSetupIndices, numYSpans, variants, meta);
    else if (fused)
    {
        DrawFused(gpu, numPolygons, numSetupIndices, numYSpans);
        RunFinalPass(gpu, false);
    }
    else
    {
        bool wbuffer = DrawCompute(gpu, numPolygons, numVariants, numSetupIndices, numYSpans, variants, variantTileBound,
            totalTileBound);
        if (spork)
        {
            if (numYSpans > 0)
                RunSporkRowBin(numSetupIndices);
            DrawSpork(numPolygons, variants, wbuffer, meta);
            // numbered like HASH3DF (GPU3D::VCount215)
            CheckSpork(meta.DispCnt, gpu.GetHashFrame() + 1);
        }
        if (fuseCheck)
            CheckFused(gpu, numPolygons, numYSpans, wbuffer);
        RunFinalPass(gpu, false);
    }

#ifdef MELONADE_DEBUG_TOOLS
    if (Stats)
    {
        Stats->EndSet();
        if (Stats->WantPeaks)
        {
            // VariantWorkCount[0].w is known only to the GPU, so mapping it waits; without polygons it is stale.
            u32 wanted = 0;
            if (numYSpans > 0 && computePasses)
            {
                glBindBuffer(GL_COPY_READ_BUFFER, BinResultMemory);
                const u32* counts = (const u32*)glMapBufferRange(GL_COPY_READ_BUFFER,
                    offsetof(BinResultHeader, VariantWorkCount), 4 * sizeof(u32), GL_MAP_READ_BIT);
                if (counts)
                {
                    wanted = counts[3];
                    glUnmapBuffer(GL_COPY_READ_BUFFER);
                }
                glBindBuffer(GL_COPY_READ_BUFFER, 0);
            }
            Stats->NoteWorkTiles(wanted, (u32)MaxWorkTiles, (u32)WorkTileRoom, totalTileBound);
        }
    }
#endif

    // ComputePace fence, flushed at once because the frontend's frame-end flush does not run while the DS sleeps.
    if (gpu.ComputePace != 0)
    {
        if (PaceFenceCount == MaxPaceFences)
            PopPaceFences(1);
        PaceFences[PaceFenceCount++] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        glFlush();
        PaceLog.Renders++;
    }
    // for CanSkipForPace, which adaptive 3D asks without pacing too
    PaceRenderNs = SteadyNowNs();

    glBindSampler(0, 0);
#ifdef MELONADE_DEBUG_TOOLS
    SLOW_LAP(End);
    LogSlow(numPolygons, numVariants, totalTileBound, numSetupIndices);
    if (spork)
        SporkLog.RenderNs += SteadyNowNs() - RenderFrameStartNs;
#endif

    // ComputeCheck runs every Nth render with polygons, after all dispatches and COMPSLOW's lap.
    if (gpu.ComputeCheck > 0 && numYSpans > 0 && computePasses)
    {
        if (CheckRenders++ % (u32)gpu.ComputeCheck == 0)
            RunCheck(numPolygons, numVariants, numSetupIndices, totalTileBound);
    }

    /*u64 starttime = armGetSystemTick();
    EmuQueue.waitIdle();
    printf("total time %f\n", armTicksToNs(armGetSystemTick()-starttime)*0.000001f);*/

    /*for (u32 i = 0; i < RenderNumPolygons; i++)
    {
        if (RenderPolygons[i].Variant >= numVariants)
        {
            printf("blarb %d %d %d\n", RenderPolygons[i].Variant, i, RenderNumPolygons);
        }
        //assert(RenderPolygons[i].Variant < numVariants);
    }*/

    /*for (int i = 0; i < binresult->SortWorkWorkCount[0]*32; i++)
    {
        printf("sorted %x %x\n", binresult->SortedWork[i*2+0], binresult->SortedWork[i*2+1]);
    }*/
/*    if (polygonvisible != -1)
    {
        SpanSetupX* xspans = Gfx::DataHeap->CpuAddr<SpanSetupX>(XSpanSetupMemory);
        printf("span result\n");
        Polygon* poly = RenderPolygonRAM[polygonvisible];
        u32 xspanoffset = RenderPolygons[polygonvisible].FirstXSpan;
        for (u32 i = 0; i < (poly->YBottom - poly->YTop); i++)
        {
            printf("%d: %d - %d | %d %d | %d %d\n", i + poly->YTop, xspans[xspanoffset + i].X0, xspans[xspanoffset + i].X1, xspans[xspanoffset + i].__pad0, xspans[xspanoffset + i].__pad1, RenderPolygons[polygonvisible].YTop, RenderPolygons[polygonvisible].YBot);
        }
    }*/
/*
    printf("xspans: %d\n", numSetupIndices);
    SpanSetupX* xspans = Gfx::DataHeap->CpuAddr<SpanSetupX>(XSpanSetupMemory[curSlice]);
    for (int i = 0; i < numSetupIndices; i++)
    {
        printf("poly %d %d %d | line %d | %d to %d\n", YSpanIndices[i].PolyIdx, YSpanIndices[i].SpanIdxL, YSpanIndices[i].SpanIdxR, YSpanIndices[i].Y, xspans[i].X0, xspans[i].X1);
    }
    printf("bin result\n");
    BinResult* binresult = Gfx::DataHeap->CpuAddr<BinResult>(BinResultMemory);
    for (u32 y = 0; y < 192/8; y++)
    {
        for (u32 x = 0; x < 256/8; x++)
        {
            printf("%08x ", binresult->BinnedMaskCoarse[(x + y * (256/8)) * 2]);
        }
        printf("\n");
    }*/
}

void ComputeRenderer::RestartFrame(GPU& gpu)
{

}

u32* ComputeRenderer::GetLine(int line)
{
    int stride = 256;

    if (line == 0)
    {
#ifdef MELONADE_DEBUG_TOOLS
        s64 start = SteadyNowNs();
#endif
        if (CaptureFence)
        {
            // wait for the readback on the CPU, polling up to CaptureSpinUs so the emulator thread's clock doesn't drop in the map.
            s64 deadline = SteadyNowNs() + (s64)CaptureSpinUs * 1000;
            GLbitfield flags = GL_SYNC_FLUSH_COMMANDS_BIT;
            while (glClientWaitSync(CaptureFence, flags, 0) == GL_TIMEOUT_EXPIRED && SteadyNowNs() < deadline)
            {
                flags = 0;
                std::this_thread::yield();
            }
            glDeleteSync(CaptureFence);
            CaptureFence = nullptr;
        }
#ifdef MELONADE_DEBUG_TOOLS
        s64 mapStart = SteadyNowNs();
#endif

        glBindBuffer(GL_PIXEL_PACK_BUFFER, PixelBuffer);
        u8* data = (u8*)glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, 4 * stride * 192, GL_MAP_READ_BIT);
        if (data) memcpy(&FramebufferCPU[0], data, 4*stride*192);
        glUnmapBuffer(GL_PIXEL_PACK_BUFFER);

#ifdef MELONADE_DEBUG_TOOLS
        s64 end = SteadyNowNs();
        CaptureMapCount++;
        CaptureSpinNs += mapStart - start;
        CaptureMapWaitNs += end - mapStart;
        // the SPORK line's capture wait: the poll and the map
        if (SporkLastDrawn)
            SporkLog.CaptureNs += end - start;
        if (RenderFrameStartNs != 0 && end - RenderFrameStartNs < 100000000)
            CaptureSpanNs += end - RenderFrameStartNs;
#endif
    }

    return &FramebufferCPU[stride * line];
}

void ComputeRenderer::SetupAccelFrame()
{
    // the 3D image of the Blit's own frame, kept while the next one is drawn (see KeepFrameForBlit)
    glBindTexture(GL_TEXTURE_2D, KeptFramebuffer ? KeptFramebuffer : Framebuffer);
}

void ComputeRenderer::PrepareCaptureFrame()
{
    ReadBackCaptureFrame(PixelBuffer, CaptureFence);
}

void ComputeRenderer::ReadBackCaptureFrame(GLuint pixelBuffer, GLsync& fence) noexcept
{
    glBindBuffer(GL_PIXEL_PACK_BUFFER, pixelBuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, CaptureFrameBuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, LowResFramebuffer, 0);
    glReadPixels(0, 0, 256, 192, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, nullptr);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // GetLine(0) polls this before it maps the readback; CaptureSpinUs 0 skips the fence and lets the map sleep.
    if (fence)
    {
        glDeleteSync(fence);
        fence = nullptr;
    }
    if (CaptureSpinUs > 0)
        fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
}

// The target width RenderFrame sizes for; targets shrink only once the game builds geometry at the new width.
int ComputeRenderer::FrameTargetWidth(const GPU& gpu) noexcept
{
    int targetWidth = std::max(ViewWidth, gpu.GPU3D.RenderViewWidth);
    if (!TargetFits(targetWidth, ScaleFactor) ||
        (targetWidth != WideMelon::NativeWidth && !CurGLCompositor.PrepareWide()))
        targetWidth = ViewWidth;
    return targetWidth;
}

// and the margin, as in GLRenderer
int ComputeRenderer::FrameTargetMargin(const GPU& gpu, int targetWidth) const noexcept
{
    if (targetWidth == WideMelon::NativeWidth)
        return 0;
    int viewMargin = gpu.WideY ? WideMelon::SanitizeMargin(ViewMargin, targetWidth) : 0;
    int targetMargin = std::max(viewMargin, gpu.GPU3D.RenderViewMargin);
    if (!MarginFits(targetWidth, targetMargin, ScaleFactor))
        targetMargin = MarginFits(targetWidth, viewMargin, ScaleFactor) ? viewMargin : 0;
    return targetMargin;
}

// The compositor's size follows the targets, so a resizing render gets the Blit first; else the spare image is kept for it.
bool ComputeRenderer::KeepFrameForBlit(const GPU& gpu)
{
    // as RenderFrame will see it, which TileSizeFor goes by too
    WideList = gpu.GPU3D.RenderWideList;
    int targetWidth = FrameTargetWidth(gpu);
    int targetMargin = FrameTargetMargin(gpu, targetWidth);
    if (targetWidth != TargetWidth || targetMargin != TargetMargin
        || TileSizeFor(targetWidth, targetMargin, ScaleFactor, ForcedTileSizeOf(gpu)) != TileSize
        || MaxPolygonsFor(targetWidth, WideList) != MaxPolygons)
        return false;

    KeepRequested = true;
    return true;
}

// This render writes the spare 3D image and the one it replaces is kept for the Blit.
void ComputeRenderer::KeepFramebuffer() noexcept
{
    if (!SpareFramebuffer)
    {
        glGenTextures(1, &SpareFramebuffer);
        glBindTexture(GL_TEXTURE_2D, SpareFramebuffer);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, TargetWidth * ScaleFactor, OutputHeight);
    }

    KeptFramebuffer = Framebuffer;
    Framebuffer = SpareFramebuffer;
    SpareFramebuffer = 0;
}

// BlitAfterReadback: line 0's readback into an early buffer with its own fence, dropped if anything changes the image.
void ComputeRenderer::PrepareEarlyCaptureFrame()
{
    ReadBackCaptureFrame(EarlyPixelBuffer, EarlyCaptureFence);
    EarlyCapture = true;
}

// At line 0 with use, the early buffer and fence swap in for GetLine's; otherwise GetLine's stay.
bool ComputeRenderer::TakeEarlyCaptureFrame(bool use)
{
    // this frame reads the 3D back, here or with the PrepareCaptureFrame that follows
    CapturedSinceRender |= use;

    if (!use || !EarlyCapture)
    {
        DropEarlyCapture();
        return false;
    }

    std::swap(PixelBuffer, EarlyPixelBuffer);
    if (CaptureFence)
        glDeleteSync(CaptureFence);
    CaptureFence = EarlyCaptureFence;
    EarlyCaptureFence = nullptr;
    EarlyCapture = false;
    return true;
}

void ComputeRenderer::DropEarlyCapture() noexcept
{
    EarlyCapture = false;
    if (EarlyCaptureFence)
    {
        glDeleteSync(EarlyCaptureFence);
        EarlyCaptureFence = nullptr;
    }
}

void ComputeRenderer::FlushCommands()
{
    glFlush();
}

void ComputeRenderer::SetOutputTexture(int buffer, u32 texture)
{
    CurGLCompositor.SetOutputTexture(buffer, (GLuint) texture);
}

void ComputeRenderer::BindOutputTexture(int buffer)
{
    CurGLCompositor.BindOutputTexture(buffer);
}

void ComputeRenderer::Blit(const GPU &gpu)
{
#ifdef MELONADE_DEBUG_TOOLS
    // the compositor's GPU timers, which it starts through BeginGPUTimer
    if (Stats)
        Stats->BeginSet(true);
#endif
    CurGLCompositor.RenderFrame(gpu, *this);
#ifdef MELONADE_DEBUG_TOOLS
    if (Stats)
        Stats->EndSet();
#endif

    // The next final pass writes the kept image after the compositor's reads in command order.
    if (KeptFramebuffer)
    {
        SpareFramebuffer = KeptFramebuffer;
        KeptFramebuffer = 0;
    }
}

void ComputeRenderer::Stop(const GPU &gpu)
{
    CurGLCompositor.Stop(gpu);
    DropEarlyCapture();
    // the renders since the last FUSE line
    if (FuseMode() != 0)
        LogFuse(true);
}

/* computefuse (docs/plan-compute-fused.md) */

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
    if (FuseJob)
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
        FuseJob.reset();
    }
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
    if (missing && StartFuseWorker(job))
    {
        // the binaries don't stay in memory through the build: pickup reads the file again to store the new ones
        if (UseShaderCache)
        {
            OpenGL::SaveShaderCache(cache);
            OpenGL::ReleaseShaderCache();
        }
        return;
    }
    RunFuseJob(*job);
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
    if (FuseJob && FuseJob->State.load(std::memory_order_acquire) == FuseBuildJob::Done)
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
        // One job at a time: while another variant's is open, a render after it starts this one. A render without
        // polygons starts none (it would always ask for the Z variant); Compute draws it. A worker of a dropped job
        // (a resize during its build) ends first, so resizes don't stack workers.
        if (!FuseJob && numYSpans > 0 && AbandonedFuseJob.expired())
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

// Chunks of polygons in order: each texture and sampler pair gets a unit, a new chunk starts when they run out
// (or every 128 polygons with +4). Each chunk has its variants' kind, unit and InvTextureSize; false past 8 unit chunks.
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
    // the work tiles Compute's binning wanted (VariantWorkCount[0].w); past MaxWorkTiles it dropped polygons.
    // Without polygons nothing was binned and the count is the last render's.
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
