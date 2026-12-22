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

// The compute renderer's program sources and its compile batch: the prelude, the 33 programs and the steps that build them

#include "GPU3D_Compute.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>

#include "Platform.h"
#include "WideMelon.h"
#include "OpenGLSupport.h"

#include "GPU3D_Compute_Internal.h"
#include "GPU3D_Compute_shaders.h"

namespace melonDS
{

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

}
